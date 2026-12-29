# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Autograd GPU lowering and static scratch planner for Blackwell ``ag.nvfp4_linear``."""

from collections.abc import Sequence
from typing import Any

from ...dsl._core.graph.slabs import Block
from ...ptx import is_sm10x_target, resolve_stream, resolve_target, supports_pdl
from .._fast_norms import (
    compile_partial_dw_reduce_cubin,
    compile_partial_dw_reduce_v4_cubin,
    fast_colsum_gx,
    get_partial_dw_reduce_v4_kernel,
    launch_fast_colsum_2d,
    launch_partial_dw_reduce_v4,
)
from .._gpu_kernels import _dsl_type, _KernelCache, _make_colsum_2d, _round_out
from .._kernels._common import load_native_kernel
from .._kernels._nvfp4 import (
    NVFP4_DEFAULT_SIGN_MASK,
    compile_nvfp4_amax_dual_finalize_cubin,
    compile_nvfp4_amax_dual_part_cubin,
    compile_nvfp4_amax_finalize_cubin,
    compile_nvfp4_amax_part_cubin,
    compile_nvfp4_quant_col_cubin,
    compile_nvfp4_quant_row_cubin,
    compile_nvfp4_quant_weight_2d_cubin,
    compile_nvfp4_splitk_reduce_cubin,
    get_nvfp4_amax_dual_kernels,
    get_nvfp4_amax_kernels,
    get_nvfp4_quant_col_kernel,
    get_nvfp4_quant_row_kernel,
    get_nvfp4_quant_weight_2d_kernel,
    get_nvfp4_splitk_reduce_kernel,
    launch_nvfp4_amax,
    launch_nvfp4_amax_dual,
    launch_nvfp4_quant_col_1x16,
    launch_nvfp4_quant_row_1x16,
    launch_nvfp4_quant_weight_2d_16x16,
    launch_nvfp4_splitk_reduce,
    nvfp4_amax_dual_grid,
    nvfp4_scale_buffer_bytes,
    supports_hw_e2m1_sr,
)
from .._nvfp4_ops import NVFP4_SEED_SALT_DY_COL, NVFP4_SEED_SALT_DY_ROW
from ._common import _bwd_gid_of, _GpuLowerState, _plan_noop, _recomp_gid_of
from .linear import _choose_dw_split_k, _prepare_fast_colsum


def _nvfp4_dw_splitk_tile_config(target: str | None) -> tuple[int, int, int, int]:
    """Return ``(tile_m, tile_n, tile_k, cta_group)`` for NVFP4 Split-K ``dW`` on ``target``.

    - Datacenter Blackwell ``sm_10x`` (``tcgen05``): 2-CTA ``256x128x256``.
    - Workstation Blackwell ``sm_12x``: 1-CTA ``128x128x128``.
    """
    eff_target = str(resolve_target(target) or "").strip().lower()
    if is_sm10x_target(eff_target):
        return (256, 128, 256, 2)
    return (128, 128, 128, 1)


def _get_nvfp4_state(st: _GpuLowerState) -> dict[str, Any]:
    state = getattr(st, "_nvfp4_state", None)
    if state is None:
        state = {
            "predeclared": set(),
            "fwd_x_plan": {},      # bname -> (x_q, x_sf, x_sbuf, do_q_x)
            "bwd_x_plan": {},      # bname -> (x_qc, x_sc, x_csbuf, do_q_xc)
            "w_fwd_plan": {},      # bname -> dict(q, sf, sbuf, qt, sft, do_q, emit_col, w2d[, hoist_key])
            "w_bwd_plan": {},      # bname -> dict(qt, sft, sbuf, do_q, from_saved, w2d[, hoist_key])
            "hoisted_weights": {}, # (w_n, w2d) -> dict(w_n, n, k, w2d, need_fwd, need_dx, q, sf, qt, sft, sbuf, ap, block_name)
            "hoisted_emitted": set(),  # set of (w_n, w2d) keys emitted by emit_hoisted_nvfp4_weight_blocks
            "dy_scratches": {},    # bname -> dict(qr, sr, rsbuf, qc, sc, csbuf, share_sbuf)
            "dy_dual": {},         # bname -> dict(use_dual, with_colsum, gx_m, gy_k, n_ctas)
            "amax_part_f": {},     # bname -> scratch name
            "amax_part_b": {},     # bname -> scratch name
            "dw_splitk": {},       # bname -> (dwsk_name, sk)
            "colsum_part": {},     # bname -> cspart_name
        }
        st._nvfp4_state = state  # type: ignore[attr-defined]
    return state


def _make_nvfp4_gemm(
    cache: _KernelCache,
    name_tag: str,
    dt_out: str,
    m: int,
    n: int,
    k: int,
    *,
    dt_bias: str | None = None,
    pdl: bool = False,
):
    """Dynamic K/K Blackwell NVFP4 GEMM fusing ``* (sa * sb) [+ f32(bias)]`` via ``F32.device_scalar``."""
    raster_regime = "N" if int(n) <= int(m) else "M"
    use_pdl = bool(pdl)

    def _build():
        from ...dsl import F32, NVFP4, dims, f32, kernel

        M, N, K = dims(M=int(m), N=int(n), K=int(k))
        TC = _dsl_type(dt_out)
        pins = [({"pdl": True}, "native PDL")] if use_pdl else ()
        pdl_tag = "_pdl" if use_pdl else ""

        if dt_bias is not None:
            TBIAS = _dsl_type(dt_bias)

            @kernel(
                name=f"ag_nvfp4_{name_tag}_{raster_regime}_bias_{dt_bias}_{dt_out}{pdl_tag}",
                pins=pins,
            )
            def fn_b(
                a: NVFP4[M, K],
                b: NVFP4[N, K],
                sa: F32.device_scalar,
                sb: F32.device_scalar,
                bias: TBIAS[N],
            ):
                acc = (a @ b.T) * (sa * sb) + f32(bias)
                return {"c": _round_out(acc, dt_out, TC)}

            return fn_b

        @kernel(name=f"ag_nvfp4_{name_tag}_{raster_regime}_{dt_out}{pdl_tag}", pins=pins)
        def fn(
            a: NVFP4[M, K],
            b: NVFP4[N, K],
            sa: F32.device_scalar,
            sb: F32.device_scalar,
        ):
            acc = (a @ b.T) * (sa * sb)
            return {"c": _round_out(acc, dt_out, TC)}

        return fn

    return cache.get_or_compile(
        ("nvfp4_gemm", dt_out, dt_bias, use_pdl, raster_regime),
        _build,
    )


def _make_nvfp4_dw_splitk(
    cache: _KernelCache,
    m: int,
    n: int,
    k: int,
    *,
    pdl: bool = False,
    cta_group: int | None = None,
):
    """Dynamic Split-K K/K NVFP4 ``dW`` GEMM writing FP32 partials ``c: F32[S, M, N]``."""
    use_pdl = bool(pdl)
    is_sm10x = is_sm10x_target(cache._target_key)
    eff_cg = (2 if cta_group is None else int(cta_group)) if is_sm10x else 1

    def _build():
        from ...dsl import F32, NVFP4, dims, kernel

        M, N, K, S = dims(M=max(256, int(m)), N=max(256, int(n)), K=max(256, int(k)), S=4)
        pin_dict: dict[str, Any] = {"pdl": use_pdl}
        if is_sm10x:
            pin_dict["tcgen05.cta_group"] = eff_cg
        pdl_tag = "_pdl" if use_pdl else ""
        cg_tag = f"_{eff_cg}cta" if is_sm10x else ""

        @kernel(name=f"ag_nvfp4_dw_splitk{cg_tag}{pdl_tag}", pins=[(pin_dict, "wave-optimal split-K dW")])
        def fn(a: NVFP4[M, K], b: NVFP4[N, K]):
            return {"c": F32[S, M, N](a @ b.T)}

        return fn

    return cache.get_or_compile(("nvfp4_dw_splitk", use_pdl, eff_cg), _build)


def _prepare_amax(st: _GpuLowerState, dt_in: str, rht_mode: str, pdl: bool) -> tuple[Any, Any]:
    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(pdl) and supports_pdl(tgt)
    sp = st.cache.allow_spill
    enq = st.enqueue_ptx_task(
        ("nvfp4_amax_part", tgt, dt_in, rht_mode, use_pdl, sp),
        lambda _t=tgt, _dt=dt_in, _rm=rht_mode, _p=use_pdl, _sp=sp: compile_nvfp4_amax_part_cubin(
            _t, _dt, _rm, pdl=_p, allow_spill=_sp
        ),
    )
    if enq:
        st.enqueue_ptx_task(
            ("nvfp4_amax_finalize", tgt, use_pdl, sp),
            lambda _t=tgt, _p=use_pdl, _sp=sp: compile_nvfp4_amax_finalize_cubin(_t, pdl=_p, allow_spill=_sp),
        )
        nk_p = nk_f = None
    elif st.precompile_only:
        compile_nvfp4_amax_part_cubin(tgt, dt_in, rht_mode, pdl=use_pdl, allow_spill=sp)
        compile_nvfp4_amax_finalize_cubin(tgt, pdl=use_pdl, allow_spill=sp)
        nk_p = nk_f = None
    else:
        nk_p, nk_f = get_nvfp4_amax_kernels(
            st.cache.target, in_dtype=dt_in, rht_mode=rht_mode, pdl=use_pdl, allow_spill=sp
        )
    st.set_cache_entry(("nvfp4_amax", dt_in, rht_mode, use_pdl), (nk_p, nk_f))
    return nk_p, nk_f


def _prepare_amax_dual(st: _GpuLowerState, dt_in: str, with_colsum: bool, pdl: bool) -> tuple[Any, Any]:
    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(pdl) and supports_pdl(tgt)
    cs = bool(with_colsum)
    sp = st.cache.allow_spill
    enq = st.enqueue_ptx_task(
        ("nvfp4_amax_dual_part", tgt, dt_in, cs, use_pdl, sp),
        lambda _t=tgt, _dt=dt_in, _cs=cs, _p=use_pdl, _sp=sp: compile_nvfp4_amax_dual_part_cubin(
            _t, _dt, with_colsum=_cs, pdl=_p, allow_spill=_sp
        ),
    )
    if enq:
        st.enqueue_ptx_task(
            ("nvfp4_amax_dual_finalize", tgt, use_pdl, sp),
            lambda _t=tgt, _p=use_pdl, _sp=sp: compile_nvfp4_amax_dual_finalize_cubin(_t, pdl=_p, allow_spill=_sp),
        )
        nk_p = nk_f = None
    elif st.precompile_only:
        compile_nvfp4_amax_dual_part_cubin(tgt, dt_in, with_colsum=cs, pdl=use_pdl, allow_spill=sp)
        compile_nvfp4_amax_dual_finalize_cubin(tgt, pdl=use_pdl, allow_spill=sp)
        nk_p = nk_f = None
    else:
        nk_p, nk_f = get_nvfp4_amax_dual_kernels(
            st.cache.target, in_dtype=dt_in, with_colsum=cs, pdl=use_pdl, allow_spill=sp
        )
    st.set_cache_entry(("nvfp4_amax_dual", dt_in, cs, use_pdl), (nk_p, nk_f))
    return nk_p, nk_f


def _prepare_colsum_reducer(st: _GpuLowerState, dt_out: str, pdl: bool) -> Any:
    """Prepare ONLY Stage-2 colsum reducer (``partial_dw_reduce[_v4]``) for fused dual-amax+colsum."""
    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(pdl) and supports_pdl(tgt)
    sp = st.cache.allow_spill
    if dt_out == "float32":
        if st.enqueue_ptx_task(
            ("partial_dw_reduce_v4", tgt, False, use_pdl, sp),
            lambda _t=tgt, _p=use_pdl, _sp=sp: compile_partial_dw_reduce_v4_cubin(
                _t, accum=False, pdl=_p, allow_spill=_sp
            ),
        ):
            nk_red = None
        elif st.precompile_only:
            compile_partial_dw_reduce_v4_cubin(tgt, accum=False, pdl=use_pdl, allow_spill=sp)
            nk_red = None
        else:
            nk_red = get_partial_dw_reduce_v4_kernel(tgt, accum=False, pdl=use_pdl, allow_spill=sp)
        st.set_cache_entry(("partial_dw_reduce_v4", False, use_pdl), nk_red)
        return nk_red

    if st.enqueue_ptx_task(
        ("partial_dw_reduce", tgt, dt_out, sp),
        lambda _t=tgt, _do=dt_out, _sp=sp: compile_partial_dw_reduce_cubin(_t, _do, allow_spill=_sp),
    ):
        nk_red = None
    elif st.precompile_only:
        compile_partial_dw_reduce_cubin(tgt, dt_out, allow_spill=sp)
        nk_red = None
    else:
        nk_red = load_native_kernel(
            ("partial_dw_reduce", tgt, dt_out),
            compile_partial_dw_reduce_cubin,
            tgt,
            dt_out,
            allow_spill=bool(sp),
            lint=True,
        )
    st.set_cache_entry(("partial_dw_reduce", dt_out), nk_red)
    return nk_red


def _prepare_qrow(st: _GpuLowerState, dt_in: str, use_rht: bool, use_sr: bool, pdl: bool) -> Any:
    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(pdl) and supports_pdl(tgt)
    eff_hw = supports_hw_e2m1_sr(tgt) if use_sr else False
    sp = st.cache.allow_spill
    if st.enqueue_ptx_task(
        ("nvfp4_qrow", tgt, dt_in, bool(use_rht), bool(use_sr), eff_hw, use_pdl, sp),
        lambda _t=tgt, _dt=dt_in, _r=bool(use_rht), _sr=bool(use_sr), _hw=eff_hw, _p=use_pdl, _sp=sp: (
            compile_nvfp4_quant_row_cubin(_t, _dt, _r, _sr, _hw, pdl=_p, allow_spill=_sp)
        ),
    ):
        nk = None
    elif st.precompile_only:
        compile_nvfp4_quant_row_cubin(tgt, dt_in, bool(use_rht), bool(use_sr), eff_hw, pdl=use_pdl, allow_spill=sp)
        nk = None
    else:
        nk = get_nvfp4_quant_row_kernel(
            st.cache.target,
            in_dtype=dt_in,
            use_rht=bool(use_rht),
            use_sr=bool(use_sr),
            hw_sr=eff_hw,
            pdl=use_pdl,
            allow_spill=sp,
        )
    st.set_cache_entry(("nvfp4_qrow", dt_in, bool(use_rht), bool(use_sr), eff_hw, use_pdl), nk)
    return nk


def _prepare_qcol(st: _GpuLowerState, dt_in: str, use_rht: bool, use_sr: bool, pdl: bool) -> Any:
    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(pdl) and supports_pdl(tgt)
    eff_hw = supports_hw_e2m1_sr(tgt) if use_sr else False
    sp = st.cache.allow_spill
    if st.enqueue_ptx_task(
        ("nvfp4_qcol", tgt, dt_in, bool(use_rht), bool(use_sr), eff_hw, use_pdl, sp),
        lambda _t=tgt, _dt=dt_in, _r=bool(use_rht), _sr=bool(use_sr), _hw=eff_hw, _p=use_pdl, _sp=sp: (
            compile_nvfp4_quant_col_cubin(_t, _dt, _r, _sr, _hw, pdl=_p, allow_spill=_sp)
        ),
    ):
        nk = None
    elif st.precompile_only:
        compile_nvfp4_quant_col_cubin(tgt, dt_in, bool(use_rht), bool(use_sr), eff_hw, pdl=use_pdl, allow_spill=sp)
        nk = None
    else:
        nk = get_nvfp4_quant_col_kernel(
            st.cache.target,
            in_dtype=dt_in,
            use_rht=bool(use_rht),
            use_sr=bool(use_sr),
            hw_sr=eff_hw,
            pdl=use_pdl,
            allow_spill=sp,
        )
    st.set_cache_entry(("nvfp4_qcol", dt_in, bool(use_rht), bool(use_sr), eff_hw, use_pdl), nk)
    return nk


def _prepare_qw2d(st: _GpuLowerState, dt_in: str, emit_row: bool, emit_col: bool, pdl: bool) -> Any:
    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(pdl) and supports_pdl(tgt)
    sp = st.cache.allow_spill
    if st.enqueue_ptx_task(
        ("nvfp4_qw2d", tgt, dt_in, bool(emit_row), bool(emit_col), use_pdl, sp),
        lambda _t=tgt, _dt=dt_in, _er=bool(emit_row), _ec=bool(emit_col), _p=use_pdl, _sp=sp: (
            compile_nvfp4_quant_weight_2d_cubin(_t, _dt, _er, _ec, pdl=_p, allow_spill=_sp)
        ),
    ):
        nk = None
    elif st.precompile_only:
        compile_nvfp4_quant_weight_2d_cubin(tgt, dt_in, bool(emit_row), bool(emit_col), pdl=use_pdl, allow_spill=sp)
        nk = None
    else:
        nk = get_nvfp4_quant_weight_2d_kernel(
            st.cache.target,
            in_dtype=dt_in,
            emit_row=bool(emit_row),
            emit_col=bool(emit_col),
            pdl=use_pdl,
            allow_spill=sp,
        )
    st.set_cache_entry(("nvfp4_qw2d", dt_in, bool(emit_row), bool(emit_col), use_pdl), nk)
    return nk


def _prepare_splitk_reduce(st: _GpuLowerState, dt_out: str, pdl: bool) -> Any:
    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(pdl) and supports_pdl(tgt)
    sp = st.cache.allow_spill
    if st.enqueue_ptx_task(
        ("nvfp4_splitk_reduce", tgt, dt_out, False, use_pdl, sp),
        lambda _t=tgt, _do=dt_out, _p=use_pdl, _sp=sp: compile_nvfp4_splitk_reduce_cubin(
            _t, _do, accum=False, pdl=_p, allow_spill=_sp
        ),
    ):
        nk = None
    elif st.precompile_only:
        compile_nvfp4_splitk_reduce_cubin(tgt, dt_out, accum=False, pdl=use_pdl, allow_spill=sp)
        nk = None
    else:
        nk = get_nvfp4_splitk_reduce_kernel(
            st.cache.target, dt_out=dt_out, accum=False, pdl=use_pdl, allow_spill=sp
        )
    st.set_cache_entry(("nvfp4_splitk_reduce", dt_out, False, use_pdl), nk)
    return nk


def predeclare_nvfp4_scratches(
    st: _GpuLowerState,
    block_meta: dict[str, Any] | Sequence[dict[str, Any]],
) -> None:
    """Declare packed ``float4_e2m1fn_x2`` codes, ``UE4M3`` scales, amax/scale scalars, Split-K & colsum scratches.

    Idempotent across ``plan_step_gpu_slabs`` (``Trainer.plan_memory``), parallel precompilation,
    and ``compile_step_gpu``, ensuring byte-exact memory plan parity.
    """
    metas: Sequence[dict[str, Any]] = (block_meta,) if isinstance(block_meta, dict) else block_meta
    nv_metas = [m for m in metas if m.get("kind") == "nvfp4_linear"]
    if not nv_metas:
        return

    sg = st.sg
    ns = _get_nvfp4_state(st)
    all_fwd_outputs: set[str] = {
        o for m in metas if m.get("phase_mode", "both") != "bwd_only" for o in m.get("outputs", ())
    }

    fwd_x_groups: dict[tuple[Any, ...], list[tuple[str, int, int]]] = {}
    bwd_x_groups: dict[tuple[Any, ...], list[tuple[str, int, int]]] = {}
    hoist_groups: dict[tuple[str, bool], dict[str, Any]] = {}
    w_both_groups: dict[tuple[Any, ...], list[tuple[str, int, int, bool, bool]]] = {}
    w_fwd_only_groups: dict[tuple[Any, ...], list[tuple[str, int, int, bool]]] = {}
    w_recomp_groups: dict[tuple[Any, ...], list[tuple[str, int, int, bool]]] = {}
    w_bwd_only_groups: dict[tuple[Any, ...], list[tuple[str, int, int, bool]]] = {}
    w_bwd_1d_groups: dict[tuple[Any, ...], list[tuple[str, int, int]]] = {}

    for meta in nv_metas:
        bname = str(meta["block_name"])
        if bname in ns["predeclared"]:
            continue
        ns["predeclared"].add(bname)
        phase_mode = str(meta.get("phase_mode", "both"))
        attrs = meta.get("attrs") or {}
        ins = meta["inputs"]
        x_n, w_n = ins[0], ins[1]
        sx, sw = sg.specs[x_n], sg.specs[w_n]
        m_dim, k_dim = int(sx.shape[0]), int(sx.shape[1])
        n_dim = int(sw.shape[0])
        use_rht = bool(attrs.get("use_rht", True))
        w2d = bool(attrs.get("weight_2d_block", True))
        has_bias = bool(attrs.get("has_bias", False))
        idx_bias = attrs.get("idx_bias", 2 if has_bias else None)

        bwd_outs = meta.get("bwd_outputs", ())
        bt = meta.get("bwd_targets", ())
        dx_n = bt[0] if (bwd_outs and len(bt) > 0) else None
        dw_n = bt[1] if (bwd_outs and len(bt) > 1) else None
        db_n = (
            bt[idx_bias]
            if (bwd_outs and has_bias and idx_bias is not None and len(bt) > idx_bias)
            else None
        )

        # Forward / recompute input X sharing
        if phase_mode != "bwd_only":
            fkey: tuple[Any, ...] = (
                ("rc", _recomp_gid_of(bname), x_n) if phase_mode == "recompute" else ("fwd", x_n)
            )
            fwd_x_groups.setdefault(fkey, []).append((bname, m_dim, k_dim))

        # Persistent weights that are not forward outputs are hoistable into dedicated weight pools
        # (disjoint from transient activation pools so multi-microstep execution never aliases them).
        is_hoistable_w = bool(sw.persistent) and (w_n not in all_fwd_outputs)
        if is_hoistable_w:
            hkey = (w_n, w2d)
            hg = hoist_groups.setdefault(
                hkey,
                {
                    "w_n": w_n,
                    "n": n_dim,
                    "k": k_dim,
                    "w2d": w2d,
                    "need_fwd": False,
                    "need_dx": False,
                    "fwd_consumers": [],
                    "rc_consumers": [],
                    "bwd_consumers": [],
                },
            )
            if phase_mode != "bwd_only":
                hg["need_fwd"] = True
                if phase_mode == "recompute":
                    hg["rc_consumers"].append(bname)
                else:
                    hg["fwd_consumers"].append(bname)
            if dx_n is not None:
                hg["need_dx"] = True
                hg["bwd_consumers"].append(bname)
        else:
            # Non-hoistable (dynamic / non-persistent) weight grouping per phase_mode
            if phase_mode == "both":
                w_both_groups.setdefault(("both", w_n, w2d), []).append((bname, n_dim, k_dim, dx_n is not None, w2d))
                if not w2d and dx_n is not None:
                    w_bwd_1d_groups.setdefault(("bwd_1d", meta.get("region"), w_n), []).append((bname, n_dim, k_dim))
            elif phase_mode == "fwd_only":
                w_fwd_only_groups.setdefault(("fwd_only", w_n, w2d), []).append((bname, n_dim, k_dim, w2d))
            elif phase_mode == "recompute":
                w_recomp_groups.setdefault(("rc", _recomp_gid_of(bname), w_n, w2d), []).append((bname, n_dim, k_dim, w2d))
            elif phase_mode == "bwd_only" and dx_n is not None:
                w_bwd_only_groups.setdefault(("bwd_only", _bwd_gid_of(bname), w_n, w2d), []).append(
                    (bname, n_dim, k_dim, w2d)
                )

        # Backward X_qc sharing (for dW)
        if dw_n is not None:
            bkey: tuple[Any, ...] = (
                ("bwd_rc", _bwd_gid_of(bname), x_n, use_rht)
                if phase_mode == "bwd_only"
                else ("bwd", meta.get("region"), x_n, use_rht)
            )
            bwd_x_groups.setdefault(bkey, []).append((bname, m_dim, k_dim))

            # Wave-optimal Split-K dW partial scratch
            if sg.specs[dw_n].dtype in ("float32", "bfloat16", "float16"):
                tm, tn, tk, cg = _nvfp4_dw_splitk_tile_config(st.cache.target)
                sk = _choose_dw_split_k(
                    n_dim,
                    k_dim,
                    m_dim,
                    tile_m=tm,
                    tile_n=tn,
                    tile_k=tk,
                    target=st.cache.target,
                    cta_group=cg,
                    num_sms=st.num_sms,
                )
                if sk >= 2:
                    sk_n = st.decl(f"_nv4_dwsk_{bname}", (sk, n_dim, k_dim), "float32")
                    ns["dw_splitk"][bname] = (sk_n, sk)

        # Backward dY scratches + fused single-read dual amax (+ optional db colsum)
        use_dual_dy = (dx_n is not None) and (dw_n is not None) and use_rht
        dy_n_bwd = meta["bwd_inputs"][0] if (bwd_outs and meta.get("bwd_inputs")) else None
        dt_dy_bwd = sg.specs[dy_n_bwd].dtype if dy_n_bwd is not None else ""
        dt_db_bwd = sg.specs[db_n].dtype if db_n is not None else ""
        fuse_dual_colsum = (
            use_dual_dy
            and (db_n is not None)
            and (dy_n_bwd is not None)
            and (dt_dy_bwd in ("bfloat16", "float16", "float32"))
            and (dt_db_bwd in ("bfloat16", "float16", "float32"))
        )

        if dx_n is not None or dw_n is not None:
            dy_sc: dict[str, Any] = {}
            share_sbuf = (dx_n is not None) and (dw_n is not None) and (not use_rht)
            dy_sc["share_sbuf"] = share_sbuf
            if dx_n is not None:
                dy_sc["qr"] = st.decl(f"_nv4_dy_qr_{bname}", (m_dim, n_dim // 2), "float4_e2m1fn_x2", pool="mx_codes")
                dy_sc["sr"] = st.decl(
                    f"_nv4_dy_sr_{bname}", (nvfp4_scale_buffer_bytes(m_dim, n_dim),), "uint8", pool="mx_scales"
                )
                dy_sc["rsbuf"] = st.decl(f"_nv4_dy_rs_{bname}", (2,), "float32")
            if dw_n is not None:
                dy_sc["qc"] = st.decl(f"_nv4_dy_qc_{bname}", (n_dim, m_dim // 2), "float4_e2m1fn_x2", pool="mx_codes")
                dy_sc["sc"] = st.decl(
                    f"_nv4_dy_sc_{bname}", (nvfp4_scale_buffer_bytes(n_dim, m_dim),), "uint8", pool="mx_scales"
                )
                dy_sc["csbuf"] = dy_sc["rsbuf"] if share_sbuf else st.decl(f"_nv4_dy_cs_{bname}", (2,), "float32")
            ns["dy_scratches"][bname] = dy_sc
            if use_dual_dy:
                dual_gxm, dual_gyk = nvfp4_amax_dual_grid(m_dim, n_dim)
                dual_nctas = dual_gxm * dual_gyk
                apb_cols = max(256, dual_nctas)
                ns["amax_part_b"][bname] = st.decl(f"_nv4_apb_{bname}", (2, apb_cols), "float32")
                ns["dy_dual"][bname] = {
                    "use_dual": True,
                    "with_colsum": fuse_dual_colsum,
                    "gx_m": dual_gxm,
                    "gy_k": dual_gyk,
                    "n_ctas": dual_nctas,
                }
            else:
                ns["amax_part_b"][bname] = st.decl(f"_nv4_apb_{bname}", (256,), "float32")

        # Backward bias colsum partial scratch
        if db_n is not None and dy_n_bwd is not None:
            if fuse_dual_colsum:
                cs_rows = int(ns["dy_dual"][bname]["gx_m"])
            elif dt_dy_bwd in ("bfloat16", "float16", "float32") and dt_db_bwd in ("bfloat16", "float16", "float32"):
                cs_rows = fast_colsum_gx(m_dim, n_dim, target=st.cache.target, num_sms=st.num_sms)
            else:
                cs_rows = (m_dim + 3) // 4
            ns["colsum_part"][bname] = st.decl(f"_nv4_cspart_{bname}", (cs_rows, n_dim), "float32")

    # Materialize hoisted persistent NVFP4 weight buffers in dedicated disjoint weight pools.
    # All hoisted blocks run sequentially at the start of the step sharing one 1 KiB `_nv4_w_amax_part`
    # in `nv4_w_meta`; every hoisted output stays live across the last hoisted block so G3 slab packing
    # guarantees zero byte overlap across all hoisted buffers and zero aliasing with transient activations.
    if hoist_groups:
        w_ap_n = st.decl("_nv4_w_amax_part", (256,), "float32", pool="nv4_w_meta")
        w_w2d_modes: dict[str, set[bool]] = {}
        for w_n, w2d in hoist_groups:
            w_w2d_modes.setdefault(w_n, set()).add(w2d)
        for hkey, hg in hoist_groups.items():
            w_n = str(hg["w_n"])
            n_dim, k_dim = int(hg["n"]), int(hg["k"])
            w2d = bool(hg["w2d"])
            need_fwd = bool(hg["need_fwd"])
            need_dx = bool(hg["need_dx"])
            if not need_fwd and not need_dx:
                continue
            tag = f"{w_n}_1d" if (len(w_w2d_modes[w_n]) > 1 and not w2d) else w_n
            blk_name = f"_quant_nv4_w_{tag}"
            wq = (
                st.decl(f"_nv4_hw_q_{tag}", (n_dim, k_dim // 2), "float4_e2m1fn_x2", pool="nv4_w_codes")
                if need_fwd
                else None
            )
            wsf = (
                st.decl(f"_nv4_hw_sf_{tag}", (nvfp4_scale_buffer_bytes(n_dim, k_dim),), "uint8", pool="nv4_w_scales")
                if need_fwd
                else None
            )
            wqt = (
                st.decl(f"_nv4_hw_qt_{tag}", (k_dim, n_dim // 2), "float4_e2m1fn_x2", pool="nv4_w_codes")
                if need_dx
                else None
            )
            wsft = (
                st.decl(f"_nv4_hw_sft_{tag}", (nvfp4_scale_buffer_bytes(k_dim, n_dim),), "uint8", pool="nv4_w_scales")
                if need_dx
                else None
            )
            wsb = st.decl(f"_nv4_hw_s_{tag}", (2,), "float32", pool="nv4_w_meta")
            ns["hoisted_weights"][hkey] = {
                "w_n": w_n,
                "n": n_dim,
                "k": k_dim,
                "w2d": w2d,
                "need_fwd": need_fwd,
                "need_dx": need_dx,
                "q": wq,
                "sf": wsf,
                "qt": wqt,
                "sft": wsft,
                "sbuf": wsb,
                "ap": w_ap_n,
                "block_name": blk_name,
            }

            fwd_cons: list[str] = hg["fwd_consumers"]
            rc_cons: list[str] = hg["rc_consumers"]
            bwd_cons: list[str] = hg["bwd_consumers"]
            # Inline fallback producer (used ONLY when emit_hoisted_nvfp4_weight_blocks is not invoked)
            prod_fwd_bn = fwd_cons[0] if fwd_cons else (rc_cons[-1] if rc_cons else None)
            fb_emit_col = bool(w2d and need_dx and prod_fwd_bn is not None)
            for cb in (*fwd_cons, *rc_cons):
                is_prod = cb == prod_fwd_bn
                ns["w_fwd_plan"][cb] = {
                    "q": wq,
                    "sf": wsf,
                    "sbuf": wsb,
                    "qt": wqt if fb_emit_col else None,
                    "sft": wsft if fb_emit_col else None,
                    "do_q": is_prod,
                    "emit_col": fb_emit_col,
                    "w2d": w2d,
                    "hoist_key": hkey,
                }
                if is_prod:
                    ns["amax_part_f"].setdefault(cb, st.decl(f"_nv4_apf_{cb}", (256,), "float32"))

            if bwd_cons:
                prod_bwd_bn = bwd_cons[-1]
                for cb in bwd_cons:
                    ns["w_bwd_plan"][cb] = {
                        "qt": wqt,
                        "sft": wsft,
                        "sbuf": wsb,
                        "do_q": (False if fb_emit_col else (cb == prod_bwd_bn)),
                        "from_saved": fb_emit_col,
                        "w2d": w2d,
                        "hoist_key": hkey,
                    }

    # Materialize shared forward X buffers
    for grp_i, (fkey, consumers) in enumerate(fwd_x_groups.items()):
        m_dim, k_dim = consumers[0][1], consumers[0][2]
        xq = st.decl(f"_nv4_fx_q_{grp_i}", (m_dim, k_dim // 2), "float4_e2m1fn_x2", pool="mx_codes")
        xsf = st.decl(f"_nv4_fx_sf_{grp_i}", (nvfp4_scale_buffer_bytes(m_dim, k_dim),), "uint8", pool="mx_scales")
        xsb = st.decl(f"_nv4_fx_s_{grp_i}", (2,), "float32")
        prod_bn = consumers[-1][0] if fkey[0] == "rc" else consumers[0][0]
        for cb, _, _ in consumers:
            ns["fwd_x_plan"][cb] = (xq, xsf, xsb, cb == prod_bn)
            if cb == prod_bn:
                ns["amax_part_f"].setdefault(cb, st.decl(f"_nv4_apf_{cb}", (256,), "float32"))

    # Materialize shared backward X_qc buffers
    for grp_i, (_bkey, consumers) in enumerate(bwd_x_groups.items()):
        m_dim, k_dim = consumers[0][1], consumers[0][2]
        xqc = st.decl(f"_nv4_bx_qc_{grp_i}", (k_dim, m_dim // 2), "float4_e2m1fn_x2", pool="mx_codes")
        xsc = st.decl(f"_nv4_bx_sc_{grp_i}", (nvfp4_scale_buffer_bytes(k_dim, m_dim),), "uint8", pool="mx_scales")
        xsb = st.decl(f"_nv4_bx_s_{grp_i}", (2,), "float32")
        prod_bn = consumers[-1][0]
        for cb, _, _ in consumers:
            ns["bwd_x_plan"][cb] = (xqc, xsc, xsb, cb == prod_bn)

    # Materialize weight groups for phase_mode == "both"
    for grp_i, (_wkey, consumers) in enumerate(w_both_groups.items()):
        n_dim, k_dim, _, w2d = consumers[0][1], consumers[0][2], consumers[0][3], consumers[0][4]
        group_need_dx = any(need_dx for _, _, _, need_dx, _ in consumers)
        emit_col = bool(w2d and group_need_dx)
        wq = st.decl(f"_nv4_wb_q_{grp_i}", (n_dim, k_dim // 2), "float4_e2m1fn_x2", pool="mx_codes")
        wsf = st.decl(f"_nv4_wb_sf_{grp_i}", (nvfp4_scale_buffer_bytes(n_dim, k_dim),), "uint8", pool="mx_scales")
        wsb = st.decl(f"_nv4_wb_s_{grp_i}", (2,), "float32")
        wqt = (
            st.decl(f"_nv4_wb_qt_{grp_i}", (k_dim, n_dim // 2), "float4_e2m1fn_x2", pool="mx_codes")
            if emit_col
            else None
        )
        wsft = (
            st.decl(f"_nv4_wb_sft_{grp_i}", (nvfp4_scale_buffer_bytes(k_dim, n_dim),), "uint8", pool="mx_scales")
            if emit_col
            else None
        )
        prod_bn = consumers[0][0]
        for cb, _, _, need_dx, _ in consumers:
            is_prod = cb == prod_bn
            ns["w_fwd_plan"][cb] = {
                "q": wq,
                "sf": wsf,
                "sbuf": wsb,
                "qt": wqt,
                "sft": wsft,
                "do_q": is_prod,
                "emit_col": emit_col,
                "w2d": w2d,
            }
            if is_prod:
                ns["amax_part_f"].setdefault(cb, st.decl(f"_nv4_apf_{cb}", (256,), "float32"))
            if need_dx and w2d:
                ns["w_bwd_plan"][cb] = {
                    "qt": wqt,
                    "sft": wsft,
                    "sbuf": wsb,
                    "do_q": False,
                    "from_saved": True,
                    "w2d": True,
                }

    # Materialize backward 1D weight groups (when weight_2d_block=False)
    for grp_i, (_wkey, consumers) in enumerate(w_bwd_1d_groups.items()):
        n_dim, k_dim = consumers[0][1], consumers[0][2]
        wqt = st.decl(f"_nv4_w1d_qt_{grp_i}", (k_dim, n_dim // 2), "float4_e2m1fn_x2", pool="mx_codes")
        wsft = st.decl(f"_nv4_w1d_sft_{grp_i}", (nvfp4_scale_buffer_bytes(k_dim, n_dim),), "uint8", pool="mx_scales")
        wsb = st.decl(f"_nv4_w1d_s_{grp_i}", (2,), "float32")
        prod_bn = consumers[-1][0]
        for cb, _, _ in consumers:
            ns["w_bwd_plan"][cb] = {
                "qt": wqt,
                "sft": wsft,
                "sbuf": wsb,
                "do_q": cb == prod_bn,
                "from_saved": False,
                "w2d": False,
            }

    # Materialize fwd_only, recompute, and bwd_only weight groups
    for tag, grp_map, rev in (("fo", w_fwd_only_groups, False), ("rc", w_recomp_groups, True)):
        for grp_i, (_wkey, consumers) in enumerate(grp_map.items()):
            n_dim, k_dim, w2d = consumers[0][1], consumers[0][2], consumers[0][3]
            wq = st.decl(f"_nv4_w{tag}_q_{grp_i}", (n_dim, k_dim // 2), "float4_e2m1fn_x2", pool="mx_codes")
            wsf = st.decl(
                f"_nv4_w{tag}_sf_{grp_i}", (nvfp4_scale_buffer_bytes(n_dim, k_dim),), "uint8", pool="mx_scales"
            )
            wsb = st.decl(f"_nv4_w{tag}_s_{grp_i}", (2,), "float32")
            prod_bn = consumers[-1][0] if rev else consumers[0][0]
            for cb, _, _, _ in consumers:
                is_prod = cb == prod_bn
                ns["w_fwd_plan"][cb] = {
                    "q": wq,
                    "sf": wsf,
                    "sbuf": wsb,
                    "qt": None,
                    "sft": None,
                    "do_q": is_prod,
                    "emit_col": False,
                    "w2d": w2d,
                }
                if is_prod:
                    ns["amax_part_f"].setdefault(cb, st.decl(f"_nv4_apf_{cb}", (256,), "float32"))

    for grp_i, (_wkey, consumers) in enumerate(w_bwd_only_groups.items()):
        n_dim, k_dim, w2d = consumers[0][1], consumers[0][2], consumers[0][3]
        wqt = st.decl(f"_nv4_wbo_qt_{grp_i}", (k_dim, n_dim // 2), "float4_e2m1fn_x2", pool="mx_codes")
        wsft = st.decl(f"_nv4_wbo_sft_{grp_i}", (nvfp4_scale_buffer_bytes(k_dim, n_dim),), "uint8", pool="mx_scales")
        wsb = st.decl(f"_nv4_wbo_s_{grp_i}", (2,), "float32")
        prod_bn = consumers[-1][0]
        for cb, _, _, _ in consumers:
            ns["w_bwd_plan"][cb] = {
                "qt": wqt,
                "sft": wsft,
                "sbuf": wsb,
                "do_q": cb == prod_bn,
                "from_saved": False,
                "w2d": w2d,
            }


def emit_hoisted_nvfp4_weight_blocks(st: _GpuLowerState, *, plan_only: bool = False) -> None:
    """Emit ONE leading ``_quant_nv4_w_<w>`` block per hoisted persistent weight before the op loop.

    Quantizes each persistent NVFP4 weight ONCE per optimizer step (outside the ``micro_steps`` loop)
    into dedicated ``nv4_w_codes`` / ``nv4_w_scales`` / ``nv4_w_meta`` pools, marking those weights
    so forward and backward ``nvfp4_linear`` blocks read the hoisted buffers directly.
    """
    ns = _get_nvfp4_state(st)
    hoisted = ns["hoisted_weights"]
    if not hoisted:
        return
    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(st.enable_pdl) and supports_pdl(tgt)
    for hkey, info in hoisted.items():
        if hkey in ns["hoisted_emitted"]:
            continue
        w_n = str(info["w_n"])
        n_dim, k_dim = int(info["n"]), int(info["k"])
        w2d = bool(info["w2d"])
        need_fwd = bool(info["need_fwd"])
        need_dx = bool(info["need_dx"])
        if not need_fwd and not need_dx:
            continue
        dt_w = st.sg.specs[w_n].dtype
        wq_n, wsf_n = info["q"], info["sf"]
        wqt_n, wsft_n = info["qt"], info["sft"]
        wsb_n, wap_n = info["sbuf"], info["ap"]

        outs_list: list[str] = []
        if need_fwd:
            outs_list.extend([wq_n, wsf_n])
        if need_dx:
            outs_list.extend([wqt_n, wsft_n])
        outs_list.extend([wsb_n, wap_n])
        outs = tuple(outs_list)

        if plan_only:
            fn: Any = _plan_noop
        else:
            if dt_w not in ("bfloat16", "float16"):
                raise TypeError(f"GPU nvfp4_linear expects bfloat16 or float16 weight {w_n!r}, got {dt_w}")
            nk_aw_p, nk_aw_f = _prepare_amax(st, dt_w, "none", use_pdl)
            if w2d:
                nk_qw = _prepare_qw2d(st, dt_w, need_fwd, need_dx, use_pdl)

                def _qw_2d(
                    ctx,
                    _w=w_n,
                    _ap=wap_n,
                    _sb=wsb_n,
                    _wq=wq_n,
                    _wsf=wsf_n,
                    _wqt=wqt_n,
                    _wsft=wsft_n,
                    _n=n_dim,
                    _k=k_dim,
                    _dtw=dt_w,
                    _er=need_fwd,
                    _ec=need_dx,
                    _nk_ap=nk_aw_p,
                    _nk_af=nk_aw_f,
                    _nk_qw=nk_qw,
                    _pdl=use_pdl,
                ):
                    launch_nvfp4_amax(
                        ctx[_w], ctx[_ap], ctx[_sb],
                        rows=_n, cols=_k, in_dtype=_dtw, rht_mode="none",
                        nk_part=_nk_ap, nk_fin=_nk_af, pdl=_pdl,
                    )
                    launch_nvfp4_quant_weight_2d_16x16(
                        ctx[_w],
                        ctx[_wq] if _er else None,
                        ctx[_wsf] if _er else None,
                        ctx[_wqt] if _ec else None,
                        ctx[_wsft] if _ec else None,
                        ctx[_sb],
                        n=_n, k=_k, in_dtype=_dtw, emit_row=_er, emit_col=_ec,
                        nk=_nk_qw, pdl=_pdl,
                    )

                fn = _qw_2d
            else:
                nk_qr = _prepare_qrow(st, dt_w, False, False, use_pdl) if need_fwd else None
                nk_qc = _prepare_qcol(st, dt_w, False, False, use_pdl) if need_dx else None

                def _qw_1d(
                    ctx,
                    _w=w_n,
                    _ap=wap_n,
                    _sb=wsb_n,
                    _wq=wq_n,
                    _wsf=wsf_n,
                    _wqt=wqt_n,
                    _wsft=wsft_n,
                    _n=n_dim,
                    _k=k_dim,
                    _dtw=dt_w,
                    _er=need_fwd,
                    _ec=need_dx,
                    _nk_ap=nk_aw_p,
                    _nk_af=nk_aw_f,
                    _nk_qr=nk_qr,
                    _nk_qc=nk_qc,
                    _pdl=use_pdl,
                ):
                    launch_nvfp4_amax(
                        ctx[_w], ctx[_ap], ctx[_sb],
                        rows=_n, cols=_k, in_dtype=_dtw, rht_mode="none",
                        nk_part=_nk_ap, nk_fin=_nk_af, pdl=_pdl,
                    )
                    if _er:
                        launch_nvfp4_quant_row_1x16(
                            ctx[_w], ctx[_wq], ctx[_wsf], ctx[_sb],
                            m=_n, k=_k, in_dtype=_dtw, use_rht=False, use_sr=False,
                            nk=_nk_qr, pdl=_pdl,
                        )
                    if _ec:
                        launch_nvfp4_quant_col_1x16(
                            ctx[_w], ctx[_wqt], ctx[_wsft], ctx[_sb],
                            m=_n, k=_k, in_dtype=_dtw, use_rht=False, use_sr=False,
                            nk=_nk_qc, pdl=_pdl,
                        )

                fn = _qw_1d

        st.sg.add_block(
            Block(
                name=str(info["block_name"]),
                inputs=(w_n,),
                outputs=outs,
                saved=(),
                bwd_inputs=(),
                bwd_outputs=(),
                forward_fn=fn,
                backward_fn=None,
                kind="nvfp4_quant_w",
                region="nvfp4_weight_quant",
            )
        )
        ns["hoisted_emitted"].add(hkey)


def _lower_nvfp4_linear(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    """Lower ``nvfp4_linear`` onto CuTe DSL Layer-2 AOT Blackwell NVFP4 quantizers & K/K ``dscalar`` NVFP4 GEMMs."""
    bname = str(meta["block_name"])
    phase_mode = str(meta.get("phase_mode", "both"))
    attrs = meta.get("attrs") or {}
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())

    has_bias = bool(attrs.get("has_bias", False))
    idx_bias = attrs.get("idx_bias", 2 if has_bias else None)
    has_sr_seed = bool(attrs.get("has_sr_seed", False))
    idx_sr_seed = attrs.get("idx_sr_seed")
    use_rht = bool(attrs.get("use_rht", True))
    use_sr_grad = bool(attrs.get("use_sr_grad", True))
    base_seed = int(attrs.get("seed", 0)) & 0xFFFFFFFF
    seed_dy_row = (base_seed ^ NVFP4_SEED_SALT_DY_ROW) & 0xFFFFFFFF
    seed_dy_col = (base_seed ^ NVFP4_SEED_SALT_DY_COL) & 0xFFFFFFFF

    x_n, w_n = ins[0], ins[1]
    bias_n = ins[idx_bias] if (has_bias and idx_bias is not None) else None
    sr_seed_n = ins[idx_sr_seed] if (has_sr_seed and idx_sr_seed is not None) else None
    sx, sw, so = st.sg.specs[x_n], st.sg.specs[w_n], st.sg.specs[outs[0]]
    m_dim, k_dim = int(sx.shape[0]), int(sx.shape[1])
    n_dim = int(sw.shape[0])
    has_fwd = phase_mode != "bwd_only"

    # Defensive fallback if called directly without predeclare_nvfp4_scratches
    ns = _get_nvfp4_state(st)
    if bname not in ns["predeclared"]:
        predeclare_nvfp4_scratches(st, (meta,))

    extra_fwd_writes: list[str] = []
    x_q = x_sf = x_sbuf = None
    do_q_x = False
    wf_info: dict[str, Any] | None = None
    wf_do_q = False
    wf_emit_col = False
    apf_n = ns["amax_part_f"].get(bname)
    if has_fwd:
        x_q, x_sf, x_sbuf, do_q_x = ns["fwd_x_plan"][bname]
        if do_q_x:
            extra_fwd_writes.extend([x_q, x_sf, x_sbuf])
        else:
            st.extra_fwd_reads.setdefault(bname, []).extend([x_q, x_sf, x_sbuf])
        wf_info = ns["w_fwd_plan"][bname]
        wf_hkey = wf_info.get("hoist_key")
        wf_hoisted = (wf_hkey is not None) and (wf_hkey in ns["hoisted_emitted"])
        wf_do_q = False if wf_hoisted else bool(wf_info["do_q"])
        wf_emit_col = False if wf_hoisted else bool(wf_info["emit_col"])
        if wf_do_q:
            extra_fwd_writes.extend([wf_info["q"], wf_info["sf"], wf_info["sbuf"]])
            if wf_emit_col:
                extra_fwd_writes.extend([wf_info["qt"], wf_info["sft"]])
        else:
            st.extra_fwd_reads.setdefault(bname, []).extend([wf_info["q"], wf_info["sf"], wf_info["sbuf"]])
        if apf_n is not None and (do_q_x or wf_do_q):
            extra_fwd_writes.append(apf_n)

    saved: tuple[str, ...] = tuple(meta["saved"])
    extra_bwd_writes: list[str] = []
    dy_n = bwd_ins[0] if bwd_outs else None
    dx_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    dw_n = bwd_targets[1] if (bwd_outs and len(bwd_targets) > 1) else None
    db_n = (
        bwd_targets[idx_bias]
        if (bwd_outs and has_bias and idx_bias is not None and len(bwd_targets) > idx_bias)
        else None
    )

    dy_sc = ns["dy_scratches"].get(bname, {}) if bwd_outs else {}
    dy_dual_info = ns["dy_dual"].get(bname, {}) if bwd_outs else {}
    use_dual_dy = bool(dy_dual_info.get("use_dual", False))
    fuse_dual_cs = bool(dy_dual_info.get("with_colsum", False))
    dual_gxm = int(dy_dual_info.get("gx_m", 0))
    wb_info = ns["w_bwd_plan"].get(bname) if (bwd_outs and dx_n is not None) else None
    wb_do_q = False
    wb_from_saved = False
    if wb_info is not None:
        wb_hkey = wb_info.get("hoist_key")
        wb_hoisted = (wb_hkey is not None) and (wb_hkey in ns["hoisted_emitted"])
        wb_do_q = False if wb_hoisted else bool(wb_info["do_q"])
        wb_from_saved = True if wb_hoisted else bool(wb_info["from_saved"])
    bx_info = ns["bwd_x_plan"].get(bname) if (bwd_outs and dw_n is not None) else None
    apb_n = ns["amax_part_b"].get(bname) if bwd_outs else None
    sk_info = ns["dw_splitk"].get(bname) if (bwd_outs and dw_n is not None) else None
    cspart_n = ns["colsum_part"].get(bname) if (bwd_outs and db_n is not None) else None

    if bwd_outs:
        if dx_n is not None:
            extra_bwd_writes.extend([dy_sc["qr"], dy_sc["sr"], dy_sc["rsbuf"]])
            assert wb_info is not None
            if wb_from_saved:
                saved = tuple(dict.fromkeys((*saved, wb_info["qt"], wb_info["sft"], wb_info["sbuf"])))
            elif wb_do_q:
                extra_bwd_writes.extend([wb_info["qt"], wb_info["sft"], wb_info["sbuf"]])
            else:
                st.extra_bwd_reads.setdefault(bname, []).extend([wb_info["qt"], wb_info["sft"], wb_info["sbuf"]])
        if dw_n is not None:
            extra_bwd_writes.extend([dy_sc["qc"], dy_sc["sc"]])
            if not dy_sc.get("share_sbuf", False):
                extra_bwd_writes.append(dy_sc["csbuf"])
            assert bx_info is not None
            x_qc, x_sc, x_csbuf, do_q_xc = bx_info
            if do_q_xc:
                extra_bwd_writes.extend([x_qc, x_sc, x_csbuf])
            else:
                st.extra_bwd_reads.setdefault(bname, []).extend([x_qc, x_sc, x_csbuf])
            if sk_info is not None:
                extra_bwd_writes.append(sk_info[0])
        if apb_n is not None and (dx_n is not None or dw_n is not None):
            extra_bwd_writes.append(apb_n)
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
        raise TypeError(f"GPU nvfp4_linear expects bfloat16 or float16 inputs, got {sx.dtype}, {sw.dtype}")

    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(st.enable_pdl) and supports_pdl(tgt)
    dt_bias = st.sg.specs[bias_n].dtype if bias_n is not None else None

    fwd_fn = None
    if has_fwd:
        assert x_q is not None and x_sf is not None and x_sbuf is not None and wf_info is not None
        nk_ax_p = nk_ax_f = nk_qx = None
        if do_q_x:
            nk_ax_p, nk_ax_f = _prepare_amax(st, sx.dtype, "none", use_pdl)
            nk_qx = _prepare_qrow(st, sx.dtype, False, False, use_pdl)

        nk_aw_p = nk_aw_f = nk_qw = None
        w_is_2d = bool(wf_info["w2d"])
        w_emit_col = bool(wf_emit_col)
        if wf_do_q:
            nk_aw_p, nk_aw_f = _prepare_amax(st, sw.dtype, "none", use_pdl)
            if w_is_2d:
                nk_qw = _prepare_qw2d(st, sw.dtype, True, w_emit_col, use_pdl)
            else:
                nk_qw = _prepare_qrow(st, sw.dtype, False, False, use_pdl)

        fk = _make_nvfp4_gemm(
            st.cache, "fwd", so.dtype, m_dim, n_dim, k_dim, dt_bias=dt_bias, pdl=use_pdl
        )

        wf_q = wf_info["q"]
        wf_sf = wf_info["sf"]
        wf_sbuf = wf_info["sbuf"]
        wf_qt = wf_info["qt"]
        wf_sft = wf_info["sft"]

        def _fnv4(
            ctx,
            _x=x_n,
            _w=w_n,
            _b=bias_n,
            _y=outs[0],
            _m=m_dim,
            _n=n_dim,
            _k=k_dim,
            _dtx=sx.dtype,
            _dtw=sw.dtype,
            _apf=apf_n,
            _xq=x_q,
            _xsf=x_sf,
            _xsb=x_sbuf,
            _do_qx=do_q_x,
            _nk_axp=nk_ax_p,
            _nk_axf=nk_ax_f,
            _nk_qx=nk_qx,
            _wq=wf_q,
            _wsf=wf_sf,
            _wsb=wf_sbuf,
            _wqt=wf_qt,
            _wsft=wf_sft,
            _do_qw=wf_do_q,
            _w2d=w_is_2d,
            _wec=w_emit_col,
            _nk_awp=nk_aw_p,
            _nk_awf=nk_aw_f,
            _nk_qw=nk_qw,
            _gemm=fk,
            _pdl=use_pdl,
        ):
            if _do_qx:
                launch_nvfp4_amax(
                    ctx[_x], ctx[_apf], ctx[_xsb],
                    rows=_m, cols=_k, in_dtype=_dtx, rht_mode="none",
                    nk_part=_nk_axp, nk_fin=_nk_axf, pdl=_pdl,
                )
                launch_nvfp4_quant_row_1x16(
                    ctx[_x], ctx[_xq], ctx[_xsf], ctx[_xsb],
                    m=_m, k=_k, in_dtype=_dtx, use_rht=False, use_sr=False,
                    nk=_nk_qx, pdl=_pdl,
                )
            if _do_qw:
                launch_nvfp4_amax(
                    ctx[_w], ctx[_apf], ctx[_wsb],
                    rows=_n, cols=_k, in_dtype=_dtw, rht_mode="none",
                    nk_part=_nk_awp, nk_fin=_nk_awf, pdl=_pdl,
                )
                if _w2d:
                    launch_nvfp4_quant_weight_2d_16x16(
                        ctx[_w], ctx[_wq], ctx[_wsf],
                        ctx[_wqt] if _wec else None,
                        ctx[_wsft] if _wec else None,
                        ctx[_wsb],
                        n=_n, k=_k, in_dtype=_dtw, emit_row=True, emit_col=_wec,
                        nk=_nk_qw, pdl=_pdl,
                    )
                else:
                    launch_nvfp4_quant_row_1x16(
                        ctx[_w], ctx[_wq], ctx[_wsf], ctx[_wsb],
                        m=_n, k=_k, in_dtype=_dtw, use_rht=False, use_sr=False,
                        nk=_nk_qw, pdl=_pdl,
                    )
            if _b is not None:
                _gemm(
                    a=ctx[_xq], b=ctx[_wq],
                    a_sf=ctx[_xsf], b_sf=ctx[_wsf],
                    sa=ctx[_xsb][:1], sb=ctx[_wsb][:1],
                    bias=ctx[_b], c=ctx[_y],
                )
            else:
                _gemm(
                    a=ctx[_xq], b=ctx[_wq],
                    a_sf=ctx[_xsf], b_sf=ctx[_wsf],
                    sa=ctx[_xsb][:1], sb=ctx[_wsb][:1],
                    c=ctx[_y],
                )

        fwd_fn = _fnv4

    bwd_fn = None
    if bwd_outs:
        assert dy_n is not None
        dt_dy = st.sg.specs[dy_n].dtype

        # Fused single-read dual amax (raw + col-H16-RHT) + optional zero-atomic db colsum_part
        nk_ady_dp = nk_ady_df = None
        if use_dual_dy:
            nk_ady_dp, nk_ady_df = _prepare_amax_dual(st, dt_dy, fuse_dual_cs, use_pdl)

        # dX kernels
        nk_adyr_p = nk_adyr_f = nk_qdyr = None
        nk_awb_p = nk_awb_f = nk_qwb = None
        k_dx = None
        wqt_n = wsft_n = wsb_b_n = None
        do_q_wb = wb_is_2d = False
        if dx_n is not None:
            assert wb_info is not None
            wqt_n, wsft_n, wsb_b_n = wb_info["qt"], wb_info["sft"], wb_info["sbuf"]
            do_q_wb = bool(wb_do_q)
            wb_is_2d = bool(wb_info["w2d"])
            if not use_dual_dy:
                nk_adyr_p, nk_adyr_f = _prepare_amax(st, dt_dy, "none", use_pdl)
            nk_qdyr = _prepare_qrow(st, dt_dy, False, use_sr_grad, use_pdl)
            if do_q_wb:
                nk_awb_p, nk_awb_f = _prepare_amax(st, sw.dtype, "none", use_pdl)
                if wb_is_2d:
                    nk_qwb = _prepare_qw2d(st, sw.dtype, False, True, use_pdl)
                else:
                    nk_qwb = _prepare_qcol(st, sw.dtype, False, False, use_pdl)
            k_dx = _make_nvfp4_gemm(
                st.cache, "dx", st.sg.specs[dx_n].dtype, m_dim, k_dim, n_dim, pdl=use_pdl
            )

        # dW kernels
        nk_adyc_p = nk_adyc_f = nk_qdyc = None
        nk_axc_p = nk_axc_f = nk_qxc = None
        k_dw = k_dw_sk = nk_skred = None
        dwsk_n, sk = None, 1
        x_qc = x_sc = x_csbuf = None
        do_q_xc = False
        dt_dw = st.sg.specs[dw_n].dtype if dw_n is not None else "float32"
        rht_amax_mode = "col" if use_rht else "none"
        share_dy_sbuf = bool(dy_sc.get("share_sbuf", False))
        if dw_n is not None:
            assert bx_info is not None
            x_qc, x_sc, x_csbuf, do_q_xc = bx_info
            if not use_dual_dy and not share_dy_sbuf:
                nk_adyc_p, nk_adyc_f = _prepare_amax(st, dt_dy, rht_amax_mode, use_pdl)
            nk_qdyc = _prepare_qcol(st, dt_dy, use_rht, use_sr_grad, use_pdl)
            if do_q_xc:
                nk_axc_p, nk_axc_f = _prepare_amax(st, sx.dtype, rht_amax_mode, use_pdl)
                nk_qxc = _prepare_qcol(st, sx.dtype, use_rht, False, use_pdl)
            if sk_info is not None:
                dwsk_n, sk = sk_info
                _, _, _, sk_cg = _nvfp4_dw_splitk_tile_config(st.cache.target)
                k_dw_sk = _make_nvfp4_dw_splitk(st.cache, n_dim, k_dim, m_dim, pdl=use_pdl, cta_group=sk_cg)
                nk_skred = _prepare_splitk_reduce(st, dt_dw, use_pdl)
            else:
                k_dw = _make_nvfp4_gemm(st.cache, "dw", dt_dw, n_dim, k_dim, m_dim, pdl=use_pdl)

        # db kernels: Stage-2 reducer only when fused into dual amax, else 2-stage fast_colsum_2d
        k_db = None
        cs_gx = 0
        nk_csp = nk_csr = None
        dt_db = st.sg.specs[db_n].dtype if db_n is not None else ""
        if db_n is not None:
            if fuse_dual_cs:
                cs_gx = dual_gxm
                nk_csr = _prepare_colsum_reducer(st, dt_db, use_pdl)
            elif dt_dy in ("bfloat16", "float16", "float32") and dt_db in ("bfloat16", "float16", "float32"):
                cs_gx, nk_csp, nk_csr = _prepare_fast_colsum(st, m_dim, n_dim, dt_dy, dt_db, use_pdl)
            else:
                k_db = _make_colsum_2d(st.cache, dt_dy, dt_db, m_dim, n_dim)

        dy_qr_n = dy_sc.get("qr")
        dy_sr_n = dy_sc.get("sr")
        dy_rs_n = dy_sc.get("rsbuf")
        dy_qc_n = dy_sc.get("qc")
        dy_sc_n = dy_sc.get("sc")
        dy_cs_n = dy_sc.get("csbuf")

        def _bnv4(
            ctx,
            _x=x_n,
            _w=w_n,
            _dy=dy_n,
            _dx=dx_n,
            _dw=dw_n,
            _db=db_n,
            _srn=sr_seed_n,
            _m=m_dim,
            _n=n_dim,
            _k=k_dim,
            _dtx=sx.dtype,
            _dtw=sw.dtype,
            _dtdy=dt_dy,
            _dtdw=dt_dw,
            _dtdb=dt_db,
            _rht=use_rht,
            _rht_mode=rht_amax_mode,
            _srg=use_sr_grad,
            _srow=seed_dy_row,
            _scol=seed_dy_col,
            _apb=apb_n,
            _use_dual=use_dual_dy,
            _fuse_dcs=fuse_dual_cs,
            _dual_gxm=dual_gxm,
            _nk_adydp=nk_ady_dp,
            _nk_adydf=nk_ady_df,
            _dyqr=dy_qr_n,
            _dysr=dy_sr_n,
            _dyrs=dy_rs_n,
            _dyqc=dy_qc_n,
            _dysc=dy_sc_n,
            _dycs=dy_cs_n,
            _share_dys=share_dy_sbuf,
            _nk_adyrp=nk_adyr_p,
            _nk_adyrf=nk_adyr_f,
            _nk_qdyr=nk_qdyr,
            _wqt=wqt_n,
            _wsft=wsft_n,
            _wsbb=wsb_b_n,
            _do_qwb=do_q_wb,
            _wb2d=wb_is_2d,
            _nk_awbp=nk_awb_p,
            _nk_awbf=nk_awb_f,
            _nk_qwb=nk_qwb,
            _kdx=k_dx,
            _nk_adycp=nk_adyc_p,
            _nk_adycf=nk_adyc_f,
            _nk_qdyc=nk_qdyc,
            _xqc=x_qc,
            _xsc=x_sc,
            _xcsb=x_csbuf,
            _do_qxc=do_q_xc,
            _nk_axcp=nk_axc_p,
            _nk_axcf=nk_axc_f,
            _nk_qxc=nk_qxc,
            _kdw=k_dw,
            _kdwsk=k_dw_sk,
            _dwsk=dwsk_n,
            _sk=sk,
            _dw_numel=(n_dim * k_dim),
            _nk_skred=nk_skred,
            _kdb=k_db,
            _csp=cspart_n,
            _csgx=cs_gx,
            _nkcsp=nk_csp,
            _nkcsr=nk_csr,
            _pdl=use_pdl,
        ):
            sr_t = ctx[_srn] if _srn is not None else None
            apb_s = (ctx[_apb][0] if _use_dual else ctx[_apb]) if _apb is not None else None
            if _use_dual:
                launch_nvfp4_amax_dual(
                    ctx[_dy], ctx[_apb][0], ctx[_apb][1], ctx[_dyrs], ctx[_dycs],
                    rows=_m, cols=_n, in_dtype=_dtdy,
                    colsum_part=(ctx[_csp] if _fuse_dcs else None),
                    sign_mask=NVFP4_DEFAULT_SIGN_MASK,
                    gx_m=_dual_gxm,
                    nk_part=_nk_adydp, nk_fin=_nk_adydf, pdl=_pdl,
                )
            if _dx is not None:
                if not _use_dual:
                    launch_nvfp4_amax(
                        ctx[_dy], apb_s, ctx[_dyrs],
                        rows=_m, cols=_n, in_dtype=_dtdy, rht_mode="none",
                        nk_part=_nk_adyrp, nk_fin=_nk_adyrf, pdl=_pdl,
                    )
                launch_nvfp4_quant_row_1x16(
                    ctx[_dy], ctx[_dyqr], ctx[_dysr], ctx[_dyrs],
                    m=_m, k=_n, in_dtype=_dtdy, use_rht=False, use_sr=_srg,
                    seed=_srow, seed_tensor=sr_t, nk=_nk_qdyr, pdl=_pdl,
                )
                if _do_qwb:
                    launch_nvfp4_amax(
                        ctx[_w], apb_s, ctx[_wsbb],
                        rows=_n, cols=_k, in_dtype=_dtw, rht_mode="none",
                        nk_part=_nk_awbp, nk_fin=_nk_awbf, pdl=_pdl,
                    )
                    if _wb2d:
                        launch_nvfp4_quant_weight_2d_16x16(
                            ctx[_w], None, None, ctx[_wqt], ctx[_wsft], ctx[_wsbb],
                            n=_n, k=_k, in_dtype=_dtw, emit_row=False, emit_col=True,
                            nk=_nk_qwb, pdl=_pdl,
                        )
                    else:
                        launch_nvfp4_quant_col_1x16(
                            ctx[_w], ctx[_wqt], ctx[_wsft], ctx[_wsbb],
                            m=_n, k=_k, in_dtype=_dtw, use_rht=False, use_sr=False,
                            nk=_nk_qwb, pdl=_pdl,
                        )
                _kdx(
                    a=ctx[_dyqr], b=ctx[_wqt],
                    a_sf=ctx[_dysr], b_sf=ctx[_wsft],
                    sa=ctx[_dyrs][:1], sb=ctx[_wsbb][:1],
                    c=ctx[_dx],
                )

            if _dw is not None:
                if not _use_dual and not _share_dys:
                    launch_nvfp4_amax(
                        ctx[_dy], apb_s, ctx[_dycs],
                        rows=_m, cols=_n, in_dtype=_dtdy, rht_mode=_rht_mode,
                        sign_mask=NVFP4_DEFAULT_SIGN_MASK,
                        nk_part=_nk_adycp, nk_fin=_nk_adycf, pdl=_pdl,
                    )
                launch_nvfp4_quant_col_1x16(
                    ctx[_dy], ctx[_dyqc], ctx[_dysc], ctx[_dycs],
                    m=_m, k=_n, in_dtype=_dtdy, use_rht=_rht, use_sr=_srg,
                    sign_mask=NVFP4_DEFAULT_SIGN_MASK,
                    seed=_scol, seed_tensor=sr_t, nk=_nk_qdyc, pdl=_pdl,
                )
                if _do_qxc:
                    launch_nvfp4_amax(
                        ctx[_x], apb_s, ctx[_xcsb],
                        rows=_m, cols=_k, in_dtype=_dtx, rht_mode=_rht_mode,
                        sign_mask=NVFP4_DEFAULT_SIGN_MASK,
                        nk_part=_nk_axcp, nk_fin=_nk_axcf, pdl=_pdl,
                    )
                    launch_nvfp4_quant_col_1x16(
                        ctx[_x], ctx[_xqc], ctx[_xsc], ctx[_xcsb],
                        m=_m, k=_k, in_dtype=_dtx, use_rht=_rht, use_sr=False,
                        sign_mask=NVFP4_DEFAULT_SIGN_MASK,
                        nk=_nk_qxc, pdl=_pdl,
                    )
                if _kdwsk is not None:
                    _kdwsk(
                        a=ctx[_dyqc], b=ctx[_xqc],
                        a_sf=ctx[_dysc], b_sf=ctx[_xsc],
                        c=ctx[_dwsk],
                    )
                    launch_nvfp4_splitk_reduce(
                        ctx[_dwsk], ctx[_dw], ctx[_dycs][:1], ctx[_xcsb][:1],
                        _sk, _dw_numel, dt_out=_dtdw, accum=False, nk=_nk_skred, pdl=_pdl,
                    )
                else:
                    _kdw(
                        a=ctx[_dyqc], b=ctx[_xqc],
                        a_sf=ctx[_dysc], b_sf=ctx[_xsc],
                        sa=ctx[_dycs][:1], sb=ctx[_xcsb][:1],
                        c=ctx[_dw],
                    )

            if _db is not None:
                if _fuse_dcs:
                    if _dtdb == "float32":
                        launch_partial_dw_reduce_v4(
                            ctx[_csp], ctx[_db], _csgx, _n, accum=False, nk=_nkcsr, pdl=_pdl,
                        )
                    else:
                        _nkcsr.launch(
                            ((_n + 255) // 256, 1, 1),
                            (256, 1, 1),
                            [ctx[_csp], ctx[_db], ("u32", _csgx), ("u32", _n)],
                            stream=resolve_stream(ref=ctx[_csp]),
                            pdl=_pdl,
                        )
                elif _nkcsp is not None:
                    launch_fast_colsum_2d(
                        ctx[_dy],
                        ctx[_db],
                        ctx[_csp],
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
                    _kdb(x=ctx[_dy], s=ctx[_db], s_part=ctx[_csp])

        bwd_fn = _bnv4

    return fwd_fn, bwd_fn, saved, extra_fwd_writes, extra_bwd_writes


LOWER_NVFP4_DISPATCH: dict[str, Any] = {
    "nvfp4_linear": _lower_nvfp4_linear,
}

__all__ = [
    "LOWER_NVFP4_DISPATCH",
    "_lower_nvfp4_linear",
    "_make_nvfp4_dw_splitk",
    "_make_nvfp4_gemm",
    "_nvfp4_dw_splitk_tile_config",
    "emit_hoisted_nvfp4_weight_blocks",
    "predeclare_nvfp4_scratches",
]
