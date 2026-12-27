# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""GPU lowering handlers for linear projections, matmul, MXFP8 linear, embedding, and Split-K dW planning."""
from __future__ import annotations

import math
import os
from typing import Any

from ...ptx import is_sm10x_target, resolve_sm_count, resolve_target
from .._fast_norms import (
    compile_colsum_part_cubin,
    compile_partial_dw_reduce_cubin,
    compile_partial_dw_reduce_v4_cubin,
    fast_colsum_gx,
    get_fast_colsum_kernels,
    get_partial_dw_reduce_v4_kernel,
    launch_fast_colsum_2d,
    launch_partial_dw_reduce_v4,
)
from .._gpu_kernels import (
    _make_cast_2d,
    _make_colsum_2d,
    _make_dense_dw_splitk,
    _make_dense_gemm,
    _make_dual_quantize,
    _make_embed_bwd,
    _make_embed_fwd,
    _make_mxfp8_dw_splitk,
    _make_mxfp8_gemm,
    _make_qcols,
    _make_qrows,
)
from ._common import _GpuLowerState, _plan_noop


def _get_lowp_scratch(st: _GpuLowerState, src_name: str, target_dt: str) -> str:
    """Resolve the transient low-precision cast scratch name for ``src_name`` matching ``_ensure_lowp_scratch``."""
    if st.sg.specs[src_name].dtype == target_dt:
        return src_name
    if target_dt == "float16":
        return st.scratch_casts.get(f"f16:{src_name}", src_name)
    return st.scratch_casts.get(src_name, src_name)


def _dw_splitk_tile_config(kind: str, target: str | None) -> tuple[int, int, int, int]:
    """Return ``(tile_m, tile_n, tile_k, cta_group)`` for Split-K ``dW`` on ``target``.

    - On ``sm_100*`` / ``sm_103*`` / ``sm_107*`` / ``sm_110*`` (datacenter ``tcgen05``): 2-CTA clusters
      (``256x256x64`` BF16, ``256x128x128`` MXFP8).
    - On ``sm_120*`` / ``sm_121*`` (workstation Blackwell): 1-CTA tiles (``128x128x64`` BF16,
      ``128x128x128`` MXFP8).
    """
    eff_target = str(resolve_target(target) or "").strip().lower()
    is_mx8 = kind == "mxfp8_linear"
    tile_k = 128 if is_mx8 else 64
    if is_sm10x_target(eff_target):
        return (256, 128 if is_mx8 else 256, tile_k, 2)
    return (128, 128, tile_k, 1)


def _choose_dw_split_k(
    m_out: int,
    n_out: int,
    k_red: int,
    *,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    target: str | None,
    cta_group: int = 1,
    num_sms: int | None = None,
) -> int:
    """Return wave-optimal Split-K slice count ``S in [1, 8]`` for MN-major ``dW`` GEMMs.

    Sizes against ``target_clusters = num_sms // cta_group`` using ``sleek.ptx.resolve_sm_count``
    (e.g., 74 2-CTA clusters on B200, 80 on B300/sm_107, 64 on sm_110, 70 1-CTA tiles on RTX 5070 Ti)
    so every selected split-K stays within 1 wave with zero tail-wave quantization penalty and exact
    parity between ``Trainer.plan_memory()`` and ``compile_step_gpu()``.
    """
    env_flag = os.environ.get("SLEEK_AUTOGRAD_DW_SPLITK", os.environ.get("SLEEK_AUTOGRAD_SPLIT_K", "")).strip().lower()
    if env_flag in ("0", "1", "false", "off", "no", "disabled"):
        return 1
    if m_out <= 0 or n_out <= 0 or k_red < 8 * tile_k:
        return 1
    eff_sms = resolve_sm_count(target=target, num_sms=num_sms)
    cg = max(1, int(cta_group))
    target_clusters = max(1, int(eff_sms) // cg)
    clusters_mn = math.ceil(int(m_out) / int(tile_m)) * math.ceil(int(n_out) / int(tile_n))
    k_tiles = math.ceil(int(k_red) / int(tile_k))
    # Require >= 4 K-tiles per Split-K slice so pipeline fill/drain and partial-reduction HBM traffic are amortized
    # and tiny M <= 256 graphs do not bloat static slab VRAM.
    max_sk_from_k = k_tiles // 4
    if clusters_mn < target_clusters and max_sk_from_k >= 2:
        sk = max(1, min(max_sk_from_k, target_clusters // clusters_mn, 8))
        return sk if sk >= 2 else 1
    return 1


def _get_dw_splitk_reducer(st: _GpuLowerState):
    use_pdl = bool(st.enable_pdl)
    tgt = str(resolve_target(st.cache.target))
    if st.enqueue_ptx_task(
        ("partial_dw_reduce_v4", tgt, False, use_pdl, st.cache.allow_spill),
        lambda _t=tgt, _p=use_pdl, _sp=st.cache.allow_spill: compile_partial_dw_reduce_v4_cubin(
            _t, accum=False, pdl=_p, allow_spill=_sp
        ),
    ):
        nk_red = None
    elif st.precompile_only:
        compile_partial_dw_reduce_v4_cubin(tgt, accum=False, pdl=use_pdl, allow_spill=st.cache.allow_spill)
        nk_red = None
    else:
        nk_red = get_partial_dw_reduce_v4_kernel(
            st.cache.target, accum=False, pdl=use_pdl, allow_spill=st.cache.allow_spill
        )
    st.set_cache_entry(("partial_dw_reduce_v4", False, use_pdl), nk_red)
    return nk_red


def _prepare_fast_colsum(
    st: _GpuLowerState,
    m: int,
    n: int,
    dt_in: str,
    dt_out: str,
    pdl: bool,
) -> tuple[int, Any, Any]:
    use_pdl = bool(pdl)
    gx = fast_colsum_gx(m, n, target=st.cache.target, num_sms=st.num_sms)
    tgt = str(resolve_target(st.cache.target))
    if st.enqueue_ptx_task(
        ("colsum_part", tgt, dt_in, use_pdl, st.cache.allow_spill),
        lambda _t=tgt, _di=dt_in, _p=use_pdl, _sp=st.cache.allow_spill: compile_colsum_part_cubin(
            _t, _di, pdl=_p, allow_spill=_sp
        ),
    ):
        if dt_out == "float32":
            st.enqueue_ptx_task(
                ("partial_dw_reduce_v4", tgt, False, use_pdl, st.cache.allow_spill),
                lambda _t=tgt, _p=use_pdl, _sp=st.cache.allow_spill: compile_partial_dw_reduce_v4_cubin(
                    _t, accum=False, pdl=_p, allow_spill=_sp
                ),
            )
        else:
            st.enqueue_ptx_task(
                ("partial_dw_reduce", tgt, dt_out, st.cache.allow_spill),
                lambda _t=tgt, _do=dt_out, _sp=st.cache.allow_spill: compile_partial_dw_reduce_cubin(
                    _t, _do, allow_spill=_sp
                ),
            )
        nk_part = nk_red = None
    elif st.precompile_only:
        compile_colsum_part_cubin(tgt, dt_in, pdl=use_pdl, allow_spill=st.cache.allow_spill)
        if dt_out == "float32":
            compile_partial_dw_reduce_v4_cubin(tgt, accum=False, pdl=use_pdl, allow_spill=st.cache.allow_spill)
        else:
            compile_partial_dw_reduce_cubin(tgt, dt_out, allow_spill=st.cache.allow_spill)
        nk_part = nk_red = None
    else:
        nk_part, nk_red = get_fast_colsum_kernels(
            st.cache.target, dt_in, dt_out, allow_spill=st.cache.allow_spill, pdl=use_pdl
        )
    st.set_cache_entry(("fast_colsum", dt_in, dt_out, use_pdl), (nk_part, nk_red))
    return gx, nk_part, nk_red


def _lower_embedding(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta["attrs"]
    has_fwd = phase_mode != "bwd_only"
    dt_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    has_bwd = bool(bwd_outs and dt_n is not None)
    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], [], []

    st_sp, sid_sp = st.sg.specs[ins[0]], st.sg.specs[ins[1]]
    v_dim, d_dim = int(st_sp.shape[0]), int(st_sp.shape[1])
    m_dim = int(sid_sp.shape[0])
    use_pdl = bool(st.enable_pdl)

    fwd_fn = None
    if has_fwd:
        fk = _make_embed_fwd(st.cache, st_sp.dtype, sid_sp.dtype, v_dim, m_dim, d_dim, pdl=use_pdl)

        def _femb(ctx, _t=ins[0], _ids=ins[1], _y=outs[0], _k=fk):
            _k(table=ctx[_t], ids=ctx[_ids], y=ctx[_y])

        fwd_fn = _femb

    bwd_fn = None
    if has_bwd:
        assert dt_n is not None
        if not attrs.get("has_segments") or len(ins) < 4:
            raise NotImplementedError(
                "GPU embedding backward requires deterministic CSR segments: pass offsets=... and pos=... "
                "from sleek.autograd.prepare_embedding_segments(indices, vocab_size)"
            )
        dy_n = bwd_ins[0]
        off_n, pos_n = ins[2], ins[3]
        bk = _make_embed_bwd(
            st.cache, st.sg.specs[dy_n].dtype, st.sg.specs[dt_n].dtype, v_dim, m_dim, d_dim, pdl=use_pdl
        )

        def _bemb(ctx, _dy=dy_n, _off=off_n, _pos=pos_n, _dt=dt_n, _k=bk):
            _k(dy=ctx[_dy], offsets=ctx[_off], pos=ctx[_pos], d_table=ctx[_dt])

        bwd_fn = _bemb
    return fwd_fn, bwd_fn, meta["saved"], [], []


def _lower_matmul(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    sa, sb, so = st.sg.specs[ins[0]], st.sg.specs[ins[1]], st.sg.specs[outs[0]]
    m, k_dim = int(sa.shape[0]), int(sa.shape[1])
    n_dim = int(sb.shape[1])
    has_fwd = phase_mode != "bwd_only"

    extra_bwd_writes: list[str] = []
    dy_n = bwd_ins[0] if bwd_outs else None
    da_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    db_n = bwd_targets[1] if (bwd_outs and len(bwd_targets) > 1) else None
    dt_in = sa.dtype if sa.dtype in ("bfloat16", "float16") else "bfloat16"
    dy_lowp = _get_lowp_scratch(st, dy_n, dt_in) if dy_n is not None else None
    sk_info = st.dw_splitk_scratches.get(bname) if (bwd_outs and db_n) else None
    if bwd_outs:
        if dy_lowp is not None and dy_lowp != dy_n:
            extra_bwd_writes.append(dy_lowp)
        if sk_info is not None:
            extra_bwd_writes.append(sk_info[0])

    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if bwd_outs else None), meta["saved"], [], extra_bwd_writes

    if sa.dtype not in ("bfloat16", "float16") or sb.dtype != sa.dtype:
        raise TypeError(f"GPU matmul expects matching bfloat16 or float16 inputs, got {sa.dtype}, {sb.dtype}")
    use_pdl = bool(st.enable_pdl)

    fwd_fn = None
    if has_fwd:
        fk = _make_dense_gemm(st.cache, dt_in, so.dtype, "K", "N", m, n_dim, k_dim, name_tag="mm_fwd", pdl=use_pdl)

        def _fmm(ctx, _a=ins[0], _b=ins[1], _y=outs[0], _k=fk):
            _k(a=ctx[_a], b=ctx[_b].T, c=ctx[_y])

        fwd_fn = _fmm

    bwd_fn = None
    if bwd_outs:
        assert dy_n is not None and dy_lowp is not None
        cast_k = None
        if dy_lowp != dy_n:
            cast_k = _make_cast_2d(st.cache, st.sg.specs[dy_n].dtype, dt_in, m, n_dim, pdl=use_pdl)
        k_da = (
            _make_dense_gemm(
                st.cache, dt_in, st.sg.specs[da_n].dtype, "K", "K", m, k_dim, n_dim, name_tag="mm_da", pdl=use_pdl
            )
            if da_n
            else None
        )
        if sk_info is not None:
            dwsk_n, sk = sk_info
            _, _, _, sk_cg = _dw_splitk_tile_config("matmul", st.cache.target)
            k_db_sk = _make_dense_dw_splitk(st.cache, dt_in, k_dim, n_dim, m, pdl=use_pdl, cta_group=sk_cg)
            nk_red = _get_dw_splitk_reducer(st)
            k_db = None
        else:
            dwsk_n, sk = None, 1
            k_db_sk = nk_red = None
            k_db = (
                _make_dense_gemm(
                    st.cache, dt_in, st.sg.specs[db_n].dtype, "M", "N", k_dim, n_dim, m, name_tag="mm_db", pdl=use_pdl
                )
                if db_n
                else None
            )

        def _bmm(
            ctx,
            _a=ins[0],
            _b=ins[1],
            _dy=dy_n,
            _dy16=dy_lowp,
            _ck=cast_k,
            _da=da_n,
            _db=db_n,
            _kda=k_da,
            _kdb=k_db,
            _kdbsk=k_db_sk,
            _dwsk=dwsk_n,
            _sk=sk,
            _db_numel=(int(k_dim) * int(n_dim)),
            _nkred=nk_red,
            _pdl=use_pdl,
        ):
            if _ck is not None:
                _ck(x=ctx[_dy], y=ctx[_dy16])
            dy_src = ctx[_dy16]
            if _da is not None:
                _kda(a=dy_src, b=ctx[_b], c=ctx[_da])
            if _db is not None:
                if _kdbsk is not None:
                    _kdbsk(a=ctx[_a].T, b=dy_src.T, c=ctx[_dwsk])
                    launch_partial_dw_reduce_v4(
                        ctx[_dwsk], ctx[_db], _sk, _db_numel, accum=False, nk=_nkred, pdl=_pdl
                    )
                else:
                    _kdb(a=ctx[_a].T, b=dy_src.T, c=ctx[_db])

        bwd_fn = _bmm
    return fwd_fn, bwd_fn, meta["saved"], [], extra_bwd_writes


def _lower_linear(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    has_bias = bool(meta["attrs"].get("has_bias"))
    sx, sw, so = st.sg.specs[ins[0]], st.sg.specs[ins[1]], st.sg.specs[outs[0]]
    m, k_dim = int(sx.shape[0]), int(sx.shape[1])
    n_dim = int(sw.shape[0])
    has_fwd = phase_mode != "bwd_only"

    extra_bwd_writes: list[str] = []
    dy_n = bwd_ins[0] if bwd_outs else None
    dx_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    dw_n = bwd_targets[1] if (bwd_outs and len(bwd_targets) > 1) else None
    db_n = bwd_targets[2] if (bwd_outs and has_bias and len(bwd_targets) > 2) else None
    dt_in = sx.dtype if sx.dtype in ("bfloat16", "float16") else "bfloat16"
    dy_lowp = _get_lowp_scratch(st, dy_n, dt_in) if dy_n is not None else None
    sk_info = st.dw_splitk_scratches.get(bname) if (bwd_outs and dw_n) else None
    cspart_n = st.colsum_part_scratches.get(bname) if bwd_outs else None
    if bwd_outs:
        if dy_lowp is not None and dy_lowp != dy_n:
            extra_bwd_writes.append(dy_lowp)
        if sk_info is not None:
            extra_bwd_writes.append(sk_info[0])
        if cspart_n is not None:
            extra_bwd_writes.append(cspart_n)

    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if bwd_outs else None), meta["saved"], [], extra_bwd_writes

    if sx.dtype not in ("bfloat16", "float16") or sw.dtype != sx.dtype:
        raise TypeError(f"GPU linear expects matching bfloat16 or float16 inputs, got {sx.dtype}, {sw.dtype}")
    use_pdl = bool(st.enable_pdl)
    bias_n = ins[2] if has_bias else None
    dt_bias = st.sg.specs[bias_n].dtype if bias_n is not None else None

    fwd_fn = None
    if has_fwd:
        fk = _make_dense_gemm(
            st.cache, dt_in, so.dtype, "K", "K", m, n_dim, k_dim, name_tag="lin_fwd", dt_bias=dt_bias, pdl=use_pdl
        )
        if bias_n is not None:

            def _flin(ctx, _x=ins[0], _w=ins[1], _b=bias_n, _y=outs[0], _k=fk):
                _k(a=ctx[_x], b=ctx[_w], bias=ctx[_b], c=ctx[_y])
        else:

            def _flin(ctx, _x=ins[0], _w=ins[1], _y=outs[0], _k=fk):
                _k(a=ctx[_x], b=ctx[_w], c=ctx[_y])
        fwd_fn = _flin

    bwd_fn = None
    if bwd_outs:
        assert dy_n is not None and dy_lowp is not None
        cast_k = None
        if dy_lowp != dy_n:
            cast_k = _make_cast_2d(st.cache, st.sg.specs[dy_n].dtype, dt_in, m, n_dim, pdl=use_pdl)
        k_dx = (
            _make_dense_gemm(
                st.cache, dt_in, st.sg.specs[dx_n].dtype, "K", "N", m, k_dim, n_dim, name_tag="lin_dx", pdl=use_pdl
            )
            if dx_n
            else None
        )
        if sk_info is not None:
            dwsk_n, sk = sk_info
            _, _, _, sk_cg = _dw_splitk_tile_config("linear", st.cache.target)
            k_dw_sk = _make_dense_dw_splitk(st.cache, dt_in, n_dim, k_dim, m, pdl=use_pdl, cta_group=sk_cg)
            nk_red = _get_dw_splitk_reducer(st)
            k_dw = None
        else:
            dwsk_n, sk = None, 1
            k_dw_sk = nk_red = None
            k_dw = (
                _make_dense_gemm(
                    st.cache, dt_in, st.sg.specs[dw_n].dtype, "M", "N", n_dim, k_dim, m, name_tag="lin_dw", pdl=use_pdl
                )
                if dw_n
                else None
            )
        k_db = None
        cs_gx = 0
        nk_csp = nk_csr = None
        dt_dy_cs = st.sg.specs[dy_n].dtype
        dt_db_cs = st.sg.specs[db_n].dtype if db_n is not None else ""
        if db_n is not None:
            if dt_dy_cs in ("bfloat16", "float32") and dt_db_cs in ("bfloat16", "float32"):
                cs_gx, nk_csp, nk_csr = _prepare_fast_colsum(st, m, n_dim, dt_dy_cs, dt_db_cs, use_pdl)
            else:
                k_db = _make_colsum_2d(st.cache, dt_dy_cs, dt_db_cs, m, n_dim)

        def _blin(
            ctx,
            _x=ins[0],
            _w=ins[1],
            _dy=dy_n,
            _dy16=dy_lowp,
            _ck=cast_k,
            _dx=dx_n,
            _dw=dw_n,
            _db=db_n,
            _sp=cspart_n,
            _kdx=k_dx,
            _kdw=k_dw,
            _kdwsk=k_dw_sk,
            _dwsk=dwsk_n,
            _sk=sk,
            _dw_numel=(int(n_dim) * int(k_dim)),
            _nkred=nk_red,
            _pdl=use_pdl,
            _kdb=k_db,
            _m=int(m),
            _n=int(n_dim),
            _csgx=cs_gx,
            _nkcsp=nk_csp,
            _nkcsr=nk_csr,
            _dtdy=dt_dy_cs,
            _dtdb=dt_db_cs,
        ):
            if _ck is not None:
                _ck(x=ctx[_dy], y=ctx[_dy16])
            dy_src = ctx[_dy16]
            if _dx is not None:
                _kdx(a=dy_src, b=ctx[_w].T, c=ctx[_dx])
            if _dw is not None:
                if _kdwsk is not None:
                    _kdwsk(a=dy_src.T, b=ctx[_x].T, c=ctx[_dwsk])
                    launch_partial_dw_reduce_v4(
                        ctx[_dwsk], ctx[_dw], _sk, _dw_numel, accum=False, nk=_nkred, pdl=_pdl
                    )
                else:
                    _kdw(a=dy_src.T, b=ctx[_x].T, c=ctx[_dw])
            if _db is not None:
                if _nkcsp is not None:
                    launch_fast_colsum_2d(
                        ctx[_dy],
                        ctx[_db],
                        ctx[_sp],
                        m=_m,
                        n=_n,
                        gx=_csgx,
                        nk_part=_nkcsp,
                        nk_red=_nkcsr,
                        dt_in=_dtdy,
                        dt_out=_dtdb,
                        pdl=_pdl,
                    )
                else:
                    _kdb(x=ctx[_dy], s=ctx[_db], s_part=ctx[_sp])

        bwd_fn = _blin
    return fwd_fn, bwd_fn, meta["saved"], [], extra_bwd_writes


def _lower_mxfp8_linear(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    """Lower ``mxfp8_linear`` with hoisted weights, fused norm/act->MX8 / shared-input dedup, Split-K dW, and native PDL."""
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    has_bias = bool(meta["attrs"].get("has_bias"))
    x_n, w_n = ins[0], ins[1]
    sx, sw, so = st.sg.specs[x_n], st.sg.specs[w_n], st.sg.specs[outs[0]]
    m, k_dim = int(sx.shape[0]), int(sx.shape[1])
    n_dim = int(sw.shape[0])
    has_fwd = phase_mode != "bwd_only"
    hoisted_w = st.hoisted_weights.get(w_n)

    extra_fwd_writes: list[str] = []
    x_qr = x_sr = w_qr = w_sr = None
    do_q_x = False
    if has_fwd:
        x_qr, x_sr, do_q_x = st.mx8_fwd_x_plan[bname]
        if do_q_x:
            extra_fwd_writes.extend([x_qr, x_sr])
        else:
            st.extra_fwd_reads.setdefault(bname, []).extend([x_qr, x_sr])
        if hoisted_w is not None:
            w_qr, w_sr = hoisted_w["qr"], hoisted_w["sr"]
            st.extra_fwd_reads.setdefault(bname, []).extend([w_qr, w_sr])
        else:
            lw = st.mx8_local_w_scratches[bname]
            w_qr, w_sr = lw["qr"], lw["sr"]
            extra_fwd_writes.extend([w_qr, w_sr])

    saved = meta["saved"]
    extra_bwd_writes: list[str] = []
    dy_n = bwd_ins[0] if bwd_outs else None
    dx_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    dw_n = bwd_targets[1] if (bwd_outs and len(bwd_targets) > 1) else None
    db_n = bwd_targets[2] if (bwd_outs and has_bias and len(bwd_targets) > 2) else None
    if dy_n is not None and st.sg.specs[dy_n].dtype in ("bfloat16", "float16"):
        dy_lowp: str | None = dy_n
    elif dy_n is not None:
        target_dy_dt = sx.dtype if sx.dtype in ("bfloat16", "float16") else "bfloat16"
        dy_lowp = _get_lowp_scratch(st, dy_n, target_dy_dt)
    else:
        dy_lowp = None
    dy_sc = st.mx8_dy_scratches.get(bname, {}) if bwd_outs else {}
    dy_qr = dy_sc.get("qr")
    dy_sr = dy_sc.get("sr")
    dy_qc = dy_sc.get("qc")
    dy_sc_n = dy_sc.get("sc")
    dy_cs_n = st.mx8_dualq_cs_scratches.get(bname) if bwd_outs else None
    w_qc = w_sc = x_qc = x_sc = None
    do_q_xc = False
    sk_info = st.dw_splitk_scratches.get(bname) if (bwd_outs and dw_n is not None) else None
    cspart_n = st.colsum_part_scratches.get(bname) if bwd_outs else None
    if bwd_outs:
        if dy_lowp is not None and dy_lowp != dy_n and (dx_n is not None or dw_n is not None):
            extra_bwd_writes.append(dy_lowp)
        for sn in (dy_qr, dy_sr, dy_qc, dy_sc_n):
            if sn is not None:
                extra_bwd_writes.append(sn)
        if dy_cs_n is not None:
            extra_bwd_writes.append(dy_cs_n)
        if dx_n is not None:
            if hoisted_w is not None:
                w_qc, w_sc = hoisted_w["qc"], hoisted_w["sc"]
                saved = tuple(dict.fromkeys((*saved, w_qc, w_sc)))
            else:
                lw = st.mx8_local_w_scratches[bname]
                w_qc, w_sc = lw["qc"], lw["sc"]
                extra_bwd_writes.extend([w_qc, w_sc])
        if dw_n is not None:
            x_qc, x_sc, do_q_xc = st.mx8_bwd_x_plan[bname]
            if do_q_xc:
                extra_bwd_writes.extend([x_qc, x_sc])
            else:
                st.extra_bwd_reads.setdefault(bname, []).extend([x_qc, x_sc])
            if sk_info is not None:
                extra_bwd_writes.append(sk_info[0])
        if cspart_n is not None:
            extra_bwd_writes.append(cspart_n)

    if plan_only:
        return (
            (_plan_noop if has_fwd else None),
            (_plan_noop if bwd_outs else None),
            saved,
            extra_fwd_writes,
            extra_bwd_writes,
        )

    if sx.dtype not in ("bfloat16", "float16") or sw.dtype not in ("bfloat16", "float16"):
        raise TypeError(f"GPU mxfp8_linear expects bfloat16 or float16 inputs, got {sx.dtype}, {sw.dtype}")
    use_pdl = bool(st.enable_pdl)
    bias_n = ins[2] if has_bias else None
    dt_bias = st.sg.specs[bias_n].dtype if bias_n is not None else None

    fwd_fn = None
    if has_fwd:
        assert x_qr is not None and x_sr is not None and w_qr is not None and w_sr is not None
        if do_q_x:
            k_qx_r = _make_qrows(st.cache, m, k_dim, dt_in=sx.dtype, pdl=use_pdl)
            zero_x_sr = (k_dim % 128) != 0
        else:
            k_qx_r = None
            zero_x_sr = False

        if hoisted_w is not None:
            k_qw_r = None
            zero_w_sr = False
        else:
            k_qw_r = _make_qrows(st.cache, n_dim, k_dim, dt_in=sw.dtype, pdl=use_pdl)
            zero_w_sr = (k_dim % 128) != 0

        fk = _make_mxfp8_gemm(
            st.cache, "fwd", so.dtype, "K", "K", m, n_dim, k_dim, dt_bias=dt_bias, pdl=use_pdl
        )

        def _fmx8(
            ctx,
            _x=x_n,
            _w=w_n,
            _b=bias_n,
            _y=outs[0],
            _xqr=x_qr,
            _xsr=x_sr,
            _wqr=w_qr,
            _wsr=w_sr,
            _kqx=k_qx_r,
            _zxsr=zero_x_sr,
            _kqw=k_qw_r,
            _zwsr=zero_w_sr,
            _k=fk,
        ):
            if _kqx is not None:
                if _zxsr:
                    ctx[_xsr].fill_(0)
                _kqx(x=ctx[_x], q=ctx[_xqr], q_sf=ctx[_xsr])
            if _kqw is not None:
                if _zwsr:
                    ctx[_wsr].fill_(0)
                _kqw(x=ctx[_w], q=ctx[_wqr], q_sf=ctx[_wsr])
            if _b is not None:
                _k(a=ctx[_xqr], b=ctx[_wqr], a_sf=ctx[_xsr], b_sf=ctx[_wsr], bias=ctx[_b], c=ctx[_y])
            else:
                _k(a=ctx[_xqr], b=ctx[_wqr], a_sf=ctx[_xsr], b_sf=ctx[_wsr], c=ctx[_y])

        fwd_fn = _fmx8

    bwd_fn = None
    if bwd_outs:
        assert dy_n is not None and dy_lowp is not None
        dt_dy_q = st.sg.specs[dy_lowp].dtype
        cast_k = None
        if dy_lowp != dy_n and (dx_n is not None or dw_n is not None):
            cast_k = _make_cast_2d(st.cache, st.sg.specs[dy_n].dtype, dt_dy_q, m, n_dim, pdl=use_pdl)

        k_qdy_dual = k_qdy_r = k_qdy_c = None
        if dx_n is not None and dw_n is not None:
            k_qdy_dual = _make_dual_quantize(
                st.cache, m, n_dim, dt_in=dt_dy_q, pdl=use_pdl, with_colsum=(dy_cs_n is not None)
            )
        elif dx_n is not None:
            k_qdy_r = _make_qrows(st.cache, m, n_dim, dt_in=dt_dy_q, pdl=use_pdl)
        elif dw_n is not None:
            k_qdy_c = _make_qcols(st.cache, m, n_dim, dt_in=dt_dy_q, pdl=use_pdl)
        zero_dy_sr = (n_dim % 128) != 0
        zero_dy_sc = (m % 128) != 0

        k_qw_c = None
        zero_w_sc = False
        k_dx = None
        if dx_n is not None:
            if hoisted_w is None:
                k_qw_c = _make_qcols(st.cache, n_dim, k_dim, dt_in=sw.dtype, pdl=use_pdl)
                zero_w_sc = (n_dim % 128) != 0
            k_dx = _make_mxfp8_gemm(
                st.cache, "dx", st.sg.specs[dx_n].dtype, "K", "N", m, k_dim, n_dim, pdl=use_pdl
            )

        k_qx_c = None
        zero_x_sc = False
        k_dw = k_dw_sk = nk_red = None
        dwsk_n, sk = None, 1
        if dw_n is not None:
            if do_q_xc:
                k_qx_c = _make_qcols(st.cache, m, k_dim, dt_in=sx.dtype, pdl=use_pdl)
                zero_x_sc = (m % 128) != 0
            if sk_info is not None:
                dwsk_n, sk = sk_info
                _, _, _, sk_cg = _dw_splitk_tile_config("mxfp8_linear", st.cache.target)
                k_dw_sk = _make_mxfp8_dw_splitk(st.cache, n_dim, k_dim, m, pdl=use_pdl, cta_group=sk_cg)
                nk_red = _get_dw_splitk_reducer(st)
            else:
                k_dw = _make_mxfp8_gemm(
                    st.cache, "dw", st.sg.specs[dw_n].dtype, "M", "N", n_dim, k_dim, m, pdl=use_pdl
                )

        k_db = None
        cs_gx = 0
        nk_csp = nk_csr = None
        dt_dy_cs = "float32" if dy_cs_n is not None else st.sg.specs[dy_n].dtype
        cs_m = (m // 32) if dy_cs_n is not None else m
        dt_db_cs = st.sg.specs[db_n].dtype if db_n is not None else ""
        if db_n is not None:
            if dt_dy_cs in ("bfloat16", "float32") and dt_db_cs in ("bfloat16", "float32"):
                cs_gx, nk_csp, nk_csr = _prepare_fast_colsum(st, cs_m, n_dim, dt_dy_cs, dt_db_cs, use_pdl)
            else:
                k_db = _make_colsum_2d(st.cache, dt_dy_cs, dt_db_cs, m, n_dim)

        def _bmx8(
            ctx,
            _x=x_n,
            _w=w_n,
            _dy=dy_n,
            _dy16=dy_lowp,
            _ck=cast_k,
            _dx=dx_n,
            _dw=dw_n,
            _db=db_n,
            _dyqr=dy_qr,
            _dysr=dy_sr,
            _dyqc=dy_qc,
            _dysc=dy_sc_n,
            _dycs=dy_cs_n,
            _kqdy_d=k_qdy_dual,
            _kqdy_r=k_qdy_r,
            _kqdy_c=k_qdy_c,
            _zdysr=zero_dy_sr,
            _zdysc=zero_dy_sc,
            _wqc=w_qc,
            _wsc=w_sc,
            _kqwc=k_qw_c,
            _zwsc=zero_w_sc,
            _kdx=k_dx,
            _xqc=x_qc,
            _xsc=x_sc,
            _kqxc=k_qx_c,
            _zxsc=zero_x_sc,
            _kdw=k_dw,
            _kdwsk=k_dw_sk,
            _dwsk=dwsk_n,
            _sk=sk,
            _dw_numel=(int(n_dim) * int(k_dim)),
            _nkred=nk_red,
            _pdl=use_pdl,
            _kdb=k_db,
            _sp=cspart_n,
            _csm=int(cs_m),
            _n=int(n_dim),
            _csgx=cs_gx,
            _nkcsp=nk_csp,
            _nkcsr=nk_csr,
            _dtdy=dt_dy_cs,
            _dtdb=dt_db_cs,
        ):
            if _dx is not None or _dw is not None:
                if _ck is not None:
                    _ck(x=ctx[_dy], y=ctx[_dy16])
                dy_src = ctx[_dy16]
                if _kqdy_d is not None:
                    if _zdysr:
                        ctx[_dysr].fill_(0)
                    if _zdysc:
                        ctx[_dysc].fill_(0)
                    if _dycs is not None:
                        _kqdy_d(
                            x=dy_src,
                            qr=ctx[_dyqr],
                            qr_sf=ctx[_dysr],
                            qc=ctx[_dyqc],
                            qc_sf=ctx[_dysc],
                            cs=ctx[_dycs],
                        )
                    else:
                        _kqdy_d(x=dy_src, qr=ctx[_dyqr], qr_sf=ctx[_dysr], qc=ctx[_dyqc], qc_sf=ctx[_dysc])
                elif _kqdy_r is not None:
                    if _zdysr:
                        ctx[_dysr].fill_(0)
                    _kqdy_r(x=dy_src, q=ctx[_dyqr], q_sf=ctx[_dysr])
                elif _kqdy_c is not None:
                    if _zdysc:
                        ctx[_dysc].fill_(0)
                    _kqdy_c(x=dy_src, q=ctx[_dyqc], q_sf=ctx[_dysc])
            if _dx is not None:
                if _kqwc is not None:
                    if _zwsc:
                        ctx[_wsc].fill_(0)
                    _kqwc(x=ctx[_w], q=ctx[_wqc], q_sf=ctx[_wsc])
                _kdx(a=ctx[_dyqr], b=ctx[_wqc].T, a_sf=ctx[_dysr], b_sf=ctx[_wsc], c=ctx[_dx])
            if _dw is not None:
                if _kqxc is not None:
                    if _zxsc:
                        ctx[_xsc].fill_(0)
                    _kqxc(x=ctx[_x], q=ctx[_xqc], q_sf=ctx[_xsc])
                if _kdwsk is not None:
                    _kdwsk(a=ctx[_dyqc].T, b=ctx[_xqc].T, a_sf=ctx[_dysc], b_sf=ctx[_xsc], c=ctx[_dwsk])
                    launch_partial_dw_reduce_v4(
                        ctx[_dwsk], ctx[_dw], _sk, _dw_numel, accum=False, nk=_nkred, pdl=_pdl
                    )
                else:
                    _kdw(a=ctx[_dyqc].T, b=ctx[_xqc].T, a_sf=ctx[_dysc], b_sf=ctx[_xsc], c=ctx[_dw])
            if _db is not None:
                if _nkcsp is not None:
                    cs_src = ctx[_dycs] if _dycs is not None else ctx[_dy]
                    launch_fast_colsum_2d(
                        cs_src,
                        ctx[_db],
                        ctx[_sp],
                        m=_csm,
                        n=_n,
                        gx=_csgx,
                        nk_part=_nkcsp,
                        nk_red=_nkcsr,
                        dt_in=_dtdy,
                        dt_out=_dtdb,
                        pdl=_pdl,
                    )
                else:
                    _kdb(x=ctx[_dy], s=ctx[_db], s_part=ctx[_sp])

        bwd_fn = _bmx8

    return fwd_fn, bwd_fn, saved, extra_fwd_writes, extra_bwd_writes


__all__ = [
    "_choose_dw_split_k",
    "_dw_splitk_tile_config",
    "_get_dw_splitk_reducer",
    "_lower_embedding",
    "_lower_linear",
    "_lower_matmul",
    "_lower_mxfp8_linear",
    "_prepare_fast_colsum",
]
