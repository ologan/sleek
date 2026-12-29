# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""GPU lowering handlers for norms (RMSNorm, LayerNorm, Gated RMSNorm + Row-MX8) with activation re-exports."""
from __future__ import annotations

import math
from typing import Any

from ...dsl._core.graph.slabs import StepGraph
from ...ptx import resolve_target
from .._fast_norms import (
    compile_add_rmsnorm_fwd_cubin,
    compile_layernorm_bwd_fused_cubin,
    compile_layernorm_fwd_cubin,
    compile_layernorm_fwd_mx8_cubin,
    compile_partial_dw_reduce_cubin,
    compile_rmsnorm_bwd_fused_cubin,
    compile_rmsnorm_fwd_cubin,
    compile_rmsnorm_fwd_mx8_cubin,
    fast_norm_max_ctas,
    get_fast_add_rmsnorm_fwd_kernel,
    get_fast_layernorm_bwd_kernels,
    get_fast_layernorm_fwd_kernel,
    get_fast_layernorm_fwd_mx8_kernel,
    get_fast_rmsnorm_bwd_kernels,
    get_fast_rmsnorm_fwd_kernel,
    get_fast_rmsnorm_fwd_mx8_kernel,
    launch_fast_add_rmsnorm_fwd,
    launch_fast_layernorm_bwd,
    launch_fast_layernorm_fwd,
    launch_fast_layernorm_fwd_mx8,
    launch_fast_rmsnorm_bwd,
    launch_fast_rmsnorm_fwd,
    launch_fast_rmsnorm_fwd_mx8,
    layernorm_bwd_mode,
    layernorm_fwd_mode,
    rmsnorm_bwd_mode,
    rmsnorm_fwd_mode,
)
from .._gpu_kernels import (
    _make_add_rmsnorm_bwd_fused,
    _make_add_rmsnorm_fwd,
    _make_cast_2d,
    _make_colsum_2d,
    _make_layernorm_bwd_row,
    _make_layernorm_fwd,
    _make_map_binary,
    _make_rmsnorm_dx,
    _make_rmsnorm_fwd,
)
from .._kernels._rmsnorm_gated import (
    compile_rms_norm_gated_bwd_cubin,
    compile_rms_norm_gated_fwd_cubin,
    get_rms_norm_gated_bwd_kernels,
    get_rms_norm_gated_fwd_kernel,
    launch_rms_norm_gated_bwd,
    launch_rms_norm_gated_fwd,
    rms_norm_gated_bwd_mode,
    rms_norm_gated_fwd_mode,
)
from ._common import _GpuLowerState, _orig_name, _plan_noop
from .activations import (
    _can_use_fast_geglu_fwd_mx8,
    _can_use_fast_geglu_packed_fwd_mx8,
    _can_use_fast_gelu_tanh_fwd_mx8,
    _can_use_fast_swiglu_fwd_mx8,
    _can_use_fast_swiglu_packed_fwd_mx8,
    _lower_geglu,
    _lower_geglu_packed,
    _lower_swiglu,
    _lower_swiglu_packed,
    _lower_unary,
)


def _can_use_fast_rmsnorm_fwd_mx8(sx, sw, so, *, sr=None, sh=None) -> bool:
    """Return True iff fused ``[Add+]RMSNorm -> BF16 + Row-MX8`` PTX kernel applies (supports arbitrary ``D >= 32``)."""
    m, d = int(sx.shape[0]), int(sx.shape[1])
    if not (
        m >= 1
        and d >= 32
        and (d % 32) == 0
        and sx.dtype == "bfloat16"
        and so.dtype == "bfloat16"
        and sw.dtype in ("bfloat16", "float32")
    ):
        return False
    if sr is not None and sr.dtype != "bfloat16":
        return False
    if sh is not None and sh.dtype != "bfloat16":
        return False
    return True


def _can_use_fast_rmsnorm_fwd(sx, sw, so, *, sr=None, sh=None) -> bool:
    m, d = int(sx.shape[0]), int(sx.shape[1])
    if not (
        m >= 1
        and 4 <= d <= 4096
        and (d % 4) == 0
        and sx.dtype in ("bfloat16", "float16")
        and so.dtype == sx.dtype
        and sw.dtype in ("bfloat16", "float16", "float32")
    ):
        return False
    if sr is not None and sr.dtype != sx.dtype:
        return False
    if sh is not None and sh.dtype != sx.dtype:
        return False
    return True


def _can_use_fast_rmsnorm_bwd(sg: StepGraph, meta: dict[str, Any], has_rstd: bool) -> bool:
    """Return True iff the vectorized R110 ``_fast_norms`` RMSNorm backward PTX kernel applies.

    Supports ``need_dw=False`` (frozen weight) and mixed ``dt_grad`` / ``dt_dx`` in
    ``{"bfloat16", "float16", "float32"}`` for BF16 and FP16 activations.
    """
    if not has_rstd or not meta.get("bwd_outputs"):
        return False
    kind = meta["kind"]
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins = meta["bwd_inputs"]
    bwd_targets = meta.get("bwd_targets", ())
    if kind == "rms_norm":
        sx, sw = sg.specs[ins[0]], sg.specs[ins[1]]
        dy_n = bwd_ins[0]
        dx_n = bwd_targets[0] if len(bwd_targets) > 0 else None
        dw_n = bwd_targets[1] if len(bwd_targets) > 1 else None
        if dx_n is None:
            return False
        m, d = int(sx.shape[0]), int(sx.shape[1])
        dt_g = sg.specs[dy_n].dtype
        if not (
            m >= 1
            and 4 <= d <= 4096
            and (d % 4) == 0
            and sx.dtype in ("bfloat16", "float16")
            and sw.dtype in ("bfloat16", "float16", "float32")
            and dt_g in ("bfloat16", "float16", "float32")
            and sg.specs[dx_n].dtype in ("bfloat16", "float16", "float32")
        ):
            return False
        if dw_n is not None and sg.specs[dw_n].dtype not in ("bfloat16", "float16", "float32"):
            return False
        return True
    if kind == "add_rms_norm":
        sh, sw = sg.specs[outs[1]], sg.specs[ins[2]]
        dy_key = f"d_{_orig_name(outs[0])}"
        dh_key = f"d_{_orig_name(outs[1])}"
        dy_n = dy_key if dy_key in bwd_ins else None
        dh_in_n = dh_key if dh_key in bwd_ins else None
        dx_n = bwd_targets[0] if len(bwd_targets) > 0 else None
        dres_n = bwd_targets[1] if len(bwd_targets) > 1 else None
        dw_n = bwd_targets[2] if len(bwd_targets) > 2 else None
        if dy_n is None or (dx_n is None and dres_n is None):
            return False
        m, d = int(sh.shape[0]), int(sh.shape[1])
        dt_g = sg.specs[dy_n].dtype
        if not (
            m >= 1
            and 4 <= d <= 4096
            and (d % 4) == 0
            and sh.dtype in ("bfloat16", "float16")
            and sw.dtype in ("bfloat16", "float16", "float32")
            and dt_g in ("bfloat16", "float16", "float32")
        ):
            return False
        if dh_in_n is not None and sg.specs[dh_in_n].dtype != dt_g:
            return False
        primary_dx = dx_n if dx_n is not None else dres_n
        assert primary_dx is not None
        dt_dx = sg.specs[primary_dx].dtype
        if dt_dx not in ("bfloat16", "float16", "float32"):
            return False
        if dx_n is not None and dres_n is not None and sg.specs[dx_n].dtype != sg.specs[dres_n].dtype:
            return False
        if dw_n is not None and sg.specs[dw_n].dtype not in ("bfloat16", "float16", "float32"):
            return False
        return True
    return False


def _can_use_fast_layernorm_fwd_mx8(sx, sw, so, *, sb=None, sr=None, sh=None) -> bool:
    """Return True iff fused ``[Add+]LayerNorm -> BF16 + Row-MX8`` PTX kernel applies (supports arbitrary ``D >= 32``)."""
    m, d = int(sx.shape[0]), int(sx.shape[1])
    if not (
        m >= 1
        and d >= 32
        and (d % 32) == 0
        and sx.dtype == "bfloat16"
        and so.dtype == "bfloat16"
        and sw.dtype in ("bfloat16", "float32")
    ):
        return False
    if sb is not None and sb.dtype not in ("bfloat16", "float32"):
        return False
    if sr is not None and sr.dtype != "bfloat16":
        return False
    if sh is not None and sh.dtype != "bfloat16":
        return False
    return True


def _can_use_fast_layernorm_fwd(sx, sw, so, *, sb=None, sr=None, sh=None) -> bool:
    """Return True iff CuTe DSL Layer-2 AOT ``[Add+]LayerNorm`` forward kernel applies."""
    m, d = int(sx.shape[0]), int(sx.shape[1])
    if not (
        m >= 1
        and 4 <= d <= 4096
        and (d % 4) == 0
        and sx.dtype in ("bfloat16", "float16")
        and so.dtype == sx.dtype
        and sw.dtype in ("bfloat16", "float16", "float32")
    ):
        return False
    if sb is not None and sb.dtype not in ("bfloat16", "float16", "float32"):
        return False
    if sr is not None and sr.dtype != sx.dtype:
        return False
    if sh is not None and sh.dtype != sx.dtype:
        return False
    return True


def _can_use_fast_layernorm_bwd(sg: StepGraph, meta: dict[str, Any], has_stats: bool) -> bool:
    """Return True iff the 2-stage zero-``_dgrow`` ``_fast_norms`` LayerNorm backward PTX kernel applies."""
    if not has_stats or not meta.get("bwd_outputs"):
        return False
    kind = meta["kind"]
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins = meta["bwd_inputs"]
    bwd_targets = meta.get("bwd_targets", ())
    has_bias = bool(meta["attrs"].get("has_bias"))
    if kind == "layer_norm":
        sx, sw = sg.specs[ins[0]], sg.specs[ins[1]]
        dy_n = bwd_ins[0]
        dx_n = bwd_targets[0] if len(bwd_targets) > 0 else None
        dw_n = bwd_targets[1] if len(bwd_targets) > 1 else None
        db_n = bwd_targets[2] if (has_bias and len(bwd_targets) > 2) else None
        if dx_n is None:
            return False
        m, d = int(sx.shape[0]), int(sx.shape[1])
        dt_g = sg.specs[dy_n].dtype
        if not (
            m >= 1
            and 4 <= d <= 4096
            and (d % 4) == 0
            and sx.dtype in ("bfloat16", "float16")
            and sw.dtype in ("bfloat16", "float16", "float32")
            and dt_g in ("bfloat16", "float16", "float32")
            and sg.specs[dx_n].dtype in ("bfloat16", "float16", "float32")
        ):
            return False
        if dw_n is not None and sg.specs[dw_n].dtype not in ("bfloat16", "float16", "float32"):
            return False
        if db_n is not None and sg.specs[db_n].dtype not in ("bfloat16", "float16", "float32"):
            return False
        return True
    if kind == "add_layer_norm":
        sh, sw = sg.specs[outs[1]], sg.specs[ins[2]]
        dy_key = f"d_{_orig_name(outs[0])}"
        dh_key = f"d_{_orig_name(outs[1])}"
        dy_n = dy_key if dy_key in bwd_ins else None
        dh_in_n = dh_key if dh_key in bwd_ins else None
        dx_n = bwd_targets[0] if len(bwd_targets) > 0 else None
        dres_n = bwd_targets[1] if len(bwd_targets) > 1 else None
        dw_n = bwd_targets[2] if len(bwd_targets) > 2 else None
        db_n = bwd_targets[3] if (has_bias and len(bwd_targets) > 3) else None
        if dy_n is None or (dx_n is None and dres_n is None):
            return False
        m, d = int(sh.shape[0]), int(sh.shape[1])
        dt_g = sg.specs[dy_n].dtype
        if not (
            m >= 1
            and 4 <= d <= 4096
            and (d % 4) == 0
            and sh.dtype in ("bfloat16", "float16")
            and sw.dtype in ("bfloat16", "float16", "float32")
            and dt_g in ("bfloat16", "float16", "float32")
        ):
            return False
        if dh_in_n is not None and sg.specs[dh_in_n].dtype != dt_g:
            return False
        primary_dx = dx_n if dx_n is not None else dres_n
        assert primary_dx is not None
        dt_dx = sg.specs[primary_dx].dtype
        if dt_dx not in ("bfloat16", "float16", "float32"):
            return False
        if dx_n is not None and dres_n is not None and sg.specs[dx_n].dtype != sg.specs[dres_n].dtype:
            return False
        if dw_n is not None and sg.specs[dw_n].dtype not in ("bfloat16", "float16", "float32"):
            return False
        if db_n is not None and sg.specs[db_n].dtype not in ("bfloat16", "float16", "float32"):
            return False
        return True
    return False


def _lower_rms_norm(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    sx, sw, so = st.sg.specs[ins[0]], st.sg.specs[ins[1]], st.sg.specs[outs[0]]
    m, d = int(sx.shape[0]), int(sx.shape[1])
    attrs = meta.get("attrs") or {}
    eps = float(attrs["eps"])
    unit_offset = bool(attrs.get("unit_offset", False))
    uo_key = ("uo1",) if unit_offset else ()
    rstd_n = st.rms_rstd_scratches.get(bname)
    has_fwd = phase_mode != "bwd_only"
    save_rstd = (rstd_n is not None) and has_fwd
    use_pdl = bool(st.enable_pdl)

    extra_fwd_writes: list[str] = []
    mx8_out = st.norm_mx8_outputs.get(bname) if has_fwd else None
    if has_fwd:
        if save_rstd and rstd_n is not None:
            extra_fwd_writes.append(rstd_n)
        if mx8_out is not None:
            extra_fwd_writes.extend([mx8_out[0], mx8_out[1]])

    saved = meta["saved"]
    extra_bwd_writes: list[str] = []
    use_rstd = rstd_n is not None
    use_fast_bwd = False
    dw_n = bwd_targets[1] if (bwd_outs and len(bwd_targets) > 1) else None
    dwpart_n: str | None = None
    dgrow_n: str | None = None
    cspart_n: str | None = None
    if bwd_outs:
        if use_rstd and rstd_n is not None:
            saved = tuple(dict.fromkeys((*saved, rstd_n)))
        use_fast_bwd = _can_use_fast_rmsnorm_bwd(st.sg, meta, use_rstd)
        if use_fast_bwd:
            dwpart_n = st.dwpart_scratches.get(bname) if dw_n is not None else None
            if dwpart_n is not None:
                extra_bwd_writes.append(dwpart_n)
        else:
            dgrow_n = st.dgrow_scratches.get(bname)
            cspart_n = st.colsum_part_scratches.get(bname)
            if dgrow_n is not None:
                extra_bwd_writes.append(dgrow_n)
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

    fwd_fn = None
    if has_fwd:
        if mx8_out is not None:
            qr_n, sr_n = mx8_out
            tgt = str(resolve_target(st.cache.target))
            if st.enqueue_ptx_task(
                ("rmsnorm_fwd_mx8", tgt, False, d, use_pdl, sw.dtype, save_rstd, st.cache.allow_spill, *uo_key),
                lambda _t=tgt, _d=d, _p=use_pdl, _dw=sw.dtype, _sr=save_rstd, _sp=st.cache.allow_spill, _uo=unit_offset: (
                    compile_rmsnorm_fwd_mx8_cubin(
                        _t, _d, fused_add=False, pdl=_p, dt_w=_dw, save_rstd=_sr, allow_spill=_sp, unit_offset=_uo
                    )
                ),
            ):
                nk_mx8 = None
            elif st.precompile_only:
                compile_rmsnorm_fwd_mx8_cubin(
                    tgt,
                    d,
                    fused_add=False,
                    pdl=use_pdl,
                    dt_w=sw.dtype,
                    save_rstd=save_rstd,
                    allow_spill=st.cache.allow_spill,
                    unit_offset=unit_offset,
                )
                nk_mx8 = None
            else:
                nk_mx8 = get_fast_rmsnorm_fwd_mx8_kernel(
                    st.cache.target,
                    d,
                    fused_add=False,
                    pdl=use_pdl,
                    dt_w=sw.dtype,
                    save_rstd=save_rstd,
                    allow_spill=st.cache.allow_spill,
                    unit_offset=unit_offset,
                )
            st.set_cache_entry(("fast_rmsnorm_fwd_mx8", False, d, sw.dtype, save_rstd, use_pdl, *uo_key), nk_mx8)

            def _fr_fast_mx8(
                ctx,
                _x=ins[0],
                _w=ins[1],
                _y=outs[0],
                _qr=qr_n,
                _sr=sr_n,
                _rs=(rstd_n if save_rstd else None),
                _m=m,
                _d=d,
                _eps=eps,
                _nk=nk_mx8,
                _pdl=use_pdl,
                _uo=unit_offset,
            ):
                launch_fast_rmsnorm_fwd_mx8(
                    ctx[_x],
                    ctx[_w],
                    ctx[_y],
                    ctx[_qr],
                    ctx[_sr],
                    m=_m,
                    d=_d,
                    eps=_eps,
                    rstd=(ctx[_rs] if _rs is not None else None),
                    nk=_nk,
                    pdl=_pdl,
                    unit_offset=_uo,
                )

            fwd_fn = _fr_fast_mx8
        elif _can_use_fast_rmsnorm_fwd(sx, sw, so):
            fmode = rmsnorm_fwd_mode(d)
            tgt = str(resolve_target(st.cache.target))
            if st.enqueue_ptx_task(
                ("rmsnorm_fwd", tgt, False, sx.dtype, sw.dtype, save_rstd, fmode, st.cache.allow_spill, *uo_key),
                lambda _t=tgt, _dx=sx.dtype, _dw=sw.dtype, _sr=save_rstd, _fm=fmode, _sp=st.cache.allow_spill, _uo=unit_offset: (
                    compile_rmsnorm_fwd_cubin(_t, False, _dw, _sr, _fm, _sp, dt_x=_dx, unit_offset=_uo)
                ),
            ):
                nk_fwd = None
            elif st.precompile_only:
                compile_rmsnorm_fwd_cubin(
                    tgt, False, sw.dtype, save_rstd, fmode, st.cache.allow_spill, dt_x=sx.dtype, unit_offset=unit_offset
                )
                nk_fwd = None
            else:
                nk_fwd = get_fast_rmsnorm_fwd_kernel(
                    st.cache.target,
                    with_residual=False,
                    dt_x=sx.dtype,
                    dt_w=sw.dtype,
                    save_rstd=save_rstd,
                    mode=fmode,
                    allow_spill=st.cache.allow_spill,
                    unit_offset=unit_offset,
                )
            st.set_cache_entry(("rmsnorm_fwd", "fast", sx.dtype, sw.dtype, fmode, *uo_key, save_rstd), nk_fwd)

            def _fr_fast(
                ctx,
                _x=ins[0],
                _w=ins[1],
                _y=outs[0],
                _rs=(rstd_n if save_rstd else None),
                _m=m,
                _d=d,
                _eps=eps,
                _fm=fmode,
                _nk=nk_fwd,
                _pdl=use_pdl,
            ):
                launch_fast_rmsnorm_fwd(
                    _nk,
                    ctx[_x],
                    ctx[_w],
                    ctx[_y],
                    m=_m,
                    d=_d,
                    eps=_eps,
                    rstd=(ctx[_rs] if _rs is not None else None),
                    mode=_fm,
                    pdl=_pdl,
                )

            fwd_fn = _fr_fast
        else:
            fk = _make_rmsnorm_fwd(
                st.cache, sx.dtype, sw.dtype, so.dtype, m, d, eps, save_rstd=save_rstd, unit_offset=unit_offset
            )
            if save_rstd:

                def _fr(ctx, _x=ins[0], _w=ins[1], _y=outs[0], _rs=rstd_n, _k=fk):
                    _k(x=ctx[_x], w=ctx[_w], y=ctx[_y], rstd=ctx[_rs])
            else:

                def _fr(ctx, _x=ins[0], _w=ins[1], _y=outs[0], _k=fk):
                    _k(x=ctx[_x], w=ctx[_w], y=ctx[_y])
            fwd_fn = _fr

    bwd_fn = None
    if bwd_outs:
        dy_n = bwd_ins[0]
        dx_n = bwd_targets[0]
        if use_fast_bwd:
            assert dx_n is not None and rstd_n is not None
            gx = fast_norm_max_ctas(m, target=st.cache.target, num_sms=st.num_sms)
            bmode = rmsnorm_bwd_mode(d)
            need_dw = dw_n is not None
            dt_dw = st.sg.specs[dw_n].dtype if dw_n is not None else None
            dt_grad = st.sg.specs[dy_n].dtype
            dt_dx = st.sg.specs[dx_n].dtype
            tgt = str(resolve_target(st.cache.target))
            if st.enqueue_ptx_task(
                (
                    "rmsnorm_bwd_fused",
                    tgt,
                    False,
                    sx.dtype,
                    sw.dtype,
                    False,
                    bmode,
                    dt_grad,
                    dt_dx,
                    dt_dw,
                    need_dw,
                    st.cache.allow_spill,
                    *uo_key,
                ),
                lambda _t=tgt, _dtx=sx.dtype, _dw=sw.dtype, _bm=bmode, _sp=st.cache.allow_spill, _dg=dt_grad, _ndw=need_dw, _ddx=dt_dx, _ddw=dt_dw, _uo=unit_offset: (
                    compile_rmsnorm_bwd_fused_cubin(
                        _t, False, _dw, False, _bm, _sp, _dg, dt_x=_dtx, need_dw=_ndw, dt_dx=_ddx, dt_dw=_ddw, unit_offset=_uo
                    )
                ),
            ):
                if dt_dw is not None:
                    st.enqueue_ptx_task(
                        ("partial_dw_reduce", tgt, dt_dw, st.cache.allow_spill),
                        lambda _t=tgt, _ddw=dt_dw, _sp=st.cache.allow_spill: compile_partial_dw_reduce_cubin(
                            _t, _ddw, _sp
                        ),
                    )
                nk_bwd = nk_red = None
            elif st.precompile_only:
                compile_rmsnorm_bwd_fused_cubin(
                    tgt,
                    False,
                    sw.dtype,
                    False,
                    bmode,
                    st.cache.allow_spill,
                    dt_grad,
                    dt_x=sx.dtype,
                    need_dw=need_dw,
                    dt_dx=dt_dx,
                    dt_dw=dt_dw,
                    unit_offset=unit_offset,
                )
                if dt_dw is not None:
                    compile_partial_dw_reduce_cubin(tgt, dt_dw, st.cache.allow_spill)
                nk_bwd = nk_red = None
            else:
                nk_bwd, nk_red = get_fast_rmsnorm_bwd_kernels(
                    st.cache.target,
                    False,
                    sw.dtype,
                    False,
                    bmode,
                    st.cache.allow_spill,
                    dt_x=sx.dtype,
                    dt_dw=dt_dw,
                    dt_grad=dt_grad,
                    need_dw=need_dw,
                    dt_dx=dt_dx,
                    unit_offset=unit_offset,
                )
            st.set_cache_entry(
                ("fast_rmsnorm_bwd", sx.dtype, sw.dtype, False, dt_dw, dt_grad, dt_dx, bmode, *uo_key),
                (nk_bwd, nk_red),
            )

            def _br_fast(
                ctx,
                _x=ins[0],
                _w=ins[1],
                _dy=dy_n,
                _rs=rstd_n,
                _dx=dx_n,
                _dwp=dwpart_n,
                _dw=dw_n,
                _m=m,
                _d=d,
                _gx=gx,
                _nkb=nk_bwd,
                _nkr=nk_red,
                _pdl=use_pdl,
            ):
                launch_fast_rmsnorm_bwd(
                    _nkb,
                    _nkr,
                    ctx[_x],
                    ctx[_w],
                    ctx[_dy],
                    ctx[_rs],
                    ctx[_dx],
                    (ctx[_dwp] if _dwp is not None else None),
                    (ctx[_dw] if _dw is not None else None),
                    m=_m,
                    d=_d,
                    gx=_gx,
                    pdl=_pdl,
                )

            return fwd_fn, _br_fast, saved, extra_fwd_writes, extra_bwd_writes

        bk_row = _make_rmsnorm_dx(
            st.cache,
            sx.dtype,
            sw.dtype,
            st.sg.specs[dy_n].dtype,
            st.sg.specs[dx_n].dtype if dx_n is not None else None,
            m,
            d,
            eps,
            need_dg_row=(dw_n is not None),
            use_saved_rstd=use_rstd,
            unit_offset=unit_offset,
        )
        bk_col = _make_colsum_2d(st.cache, "float32", st.sg.specs[dw_n].dtype, m, d) if dw_n is not None else None

        if use_rstd:

            def _br(
                ctx,
                _x=ins[0],
                _w=ins[1],
                _dy=dy_n,
                _rs=rstd_n,
                _dx=dx_n,
                _dw=dw_n,
                _dg=dgrow_n,
                _sp=cspart_n,
                _kr=bk_row,
                _kc=bk_col,
            ):
                if _dx is not None and _dw is not None:
                    _kr(x=ctx[_x], w=ctx[_w], dy=ctx[_dy], rstd=ctx[_rs], dx=ctx[_dx], dg_row=ctx[_dg])
                    _kc(x=ctx[_dg], s=ctx[_dw], s_part=ctx[_sp])
                elif _dx is not None:
                    _kr(x=ctx[_x], w=ctx[_w], dy=ctx[_dy], rstd=ctx[_rs], dx=ctx[_dx])
                elif _dw is not None:
                    _kr(x=ctx[_x], dy=ctx[_dy], rstd=ctx[_rs], dg_row=ctx[_dg])
                    _kc(x=ctx[_dg], s=ctx[_dw], s_part=ctx[_sp])

        else:

            def _br(ctx, _x=ins[0], _w=ins[1], _dy=dy_n, _dx=dx_n, _dw=dw_n, _dg=dgrow_n, _sp=cspart_n, _kr=bk_row, _kc=bk_col):
                if _dx is not None and _dw is not None:
                    _kr(x=ctx[_x], w=ctx[_w], dy=ctx[_dy], dx=ctx[_dx], dg_row=ctx[_dg])
                    _kc(x=ctx[_dg], s=ctx[_dw], s_part=ctx[_sp])
                elif _dx is not None:
                    _kr(x=ctx[_x], w=ctx[_w], dy=ctx[_dy], dx=ctx[_dx])
                elif _dw is not None:
                    _kr(x=ctx[_x], dy=ctx[_dy], dg_row=ctx[_dg])
                    _kc(x=ctx[_dg], s=ctx[_dw], s_part=ctx[_sp])

        bwd_fn = _br
    return fwd_fn, bwd_fn, saved, extra_fwd_writes, extra_bwd_writes


def _lower_add_rms_norm(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    sx, sr, sw = st.sg.specs[ins[0]], st.sg.specs[ins[1]], st.sg.specs[ins[2]]
    sy, sh = st.sg.specs[outs[0]], st.sg.specs[outs[1]]
    m, d = int(sx.shape[0]), int(sx.shape[1])
    attrs = meta.get("attrs") or {}
    eps = float(attrs["eps"])
    unit_offset = bool(attrs.get("unit_offset", False))
    uo_key = ("uo1",) if unit_offset else ()
    rstd_n = st.rms_rstd_scratches.get(bname)
    has_fwd = phase_mode != "bwd_only"
    save_rstd = (rstd_n is not None) and has_fwd
    use_pdl = bool(st.enable_pdl)

    extra_fwd_writes: list[str] = []
    mx8_out = st.norm_mx8_outputs.get(bname) if has_fwd else None
    if has_fwd:
        if save_rstd and rstd_n is not None:
            extra_fwd_writes.append(rstd_n)
        if mx8_out is not None:
            extra_fwd_writes.extend([mx8_out[0], mx8_out[1]])

    saved = meta["saved"]
    extra_bwd_writes: list[str] = []
    use_rstd = rstd_n is not None
    use_fast_bwd = False
    dw_n = bwd_targets[2] if (bwd_outs and len(bwd_targets) > 2) else None
    dwpart_n: str | None = None
    dgrow_n: str | None = None
    cspart_n: str | None = None
    if bwd_outs:
        if use_rstd and rstd_n is not None:
            saved = tuple(dict.fromkeys((*saved, rstd_n)))
        use_fast_bwd = _can_use_fast_rmsnorm_bwd(st.sg, meta, use_rstd)
        if use_fast_bwd:
            dwpart_n = st.dwpart_scratches.get(bname) if dw_n is not None else None
            if dwpart_n is not None:
                extra_bwd_writes.append(dwpart_n)
        else:
            dgrow_n = st.dgrow_scratches.get(bname)
            cspart_n = st.colsum_part_scratches.get(bname)
            if dgrow_n is not None:
                extra_bwd_writes.append(dgrow_n)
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

    fwd_fn = None
    if has_fwd:
        if mx8_out is not None:
            qr_n, sr_n = mx8_out
            tgt = str(resolve_target(st.cache.target))
            if st.enqueue_ptx_task(
                ("rmsnorm_fwd_mx8", tgt, True, d, use_pdl, sw.dtype, save_rstd, st.cache.allow_spill, *uo_key),
                lambda _t=tgt, _d=d, _p=use_pdl, _dw=sw.dtype, _sr=save_rstd, _sp=st.cache.allow_spill, _uo=unit_offset: (
                    compile_rmsnorm_fwd_mx8_cubin(
                        _t, _d, fused_add=True, pdl=_p, dt_w=_dw, save_rstd=_sr, allow_spill=_sp, unit_offset=_uo
                    )
                ),
            ):
                nk_mx8 = None
            elif st.precompile_only:
                compile_rmsnorm_fwd_mx8_cubin(
                    tgt,
                    d,
                    fused_add=True,
                    pdl=use_pdl,
                    dt_w=sw.dtype,
                    save_rstd=save_rstd,
                    allow_spill=st.cache.allow_spill,
                    unit_offset=unit_offset,
                )
                nk_mx8 = None
            else:
                nk_mx8 = get_fast_rmsnorm_fwd_mx8_kernel(
                    st.cache.target,
                    d,
                    fused_add=True,
                    pdl=use_pdl,
                    dt_w=sw.dtype,
                    save_rstd=save_rstd,
                    allow_spill=st.cache.allow_spill,
                    unit_offset=unit_offset,
                )
            st.set_cache_entry(("fast_rmsnorm_fwd_mx8", True, d, sw.dtype, save_rstd, use_pdl, *uo_key), nk_mx8)

            def _far_fast_mx8(
                ctx,
                _x=ins[0],
                _r=ins[1],
                _w=ins[2],
                _y=outs[0],
                _h=outs[1],
                _qr=qr_n,
                _sr=sr_n,
                _rs=(rstd_n if save_rstd else None),
                _m=m,
                _d=d,
                _eps=eps,
                _nk=nk_mx8,
                _pdl=use_pdl,
                _uo=unit_offset,
            ):
                launch_fast_rmsnorm_fwd_mx8(
                    ctx[_x],
                    ctx[_w],
                    ctx[_y],
                    ctx[_qr],
                    ctx[_sr],
                    m=_m,
                    d=_d,
                    eps=_eps,
                    res=ctx[_r],
                    h_bf16=ctx[_h],
                    rstd=(ctx[_rs] if _rs is not None else None),
                    nk=_nk,
                    pdl=_pdl,
                    unit_offset=_uo,
                )

            fwd_fn = _far_fast_mx8
        elif _can_use_fast_rmsnorm_fwd(sx, sw, sy, sr=sr, sh=sh):
            fmode = rmsnorm_fwd_mode(d)
            tgt = str(resolve_target(st.cache.target))
            if st.enqueue_ptx_task(
                ("rmsnorm_fwd", tgt, True, sx.dtype, sw.dtype, save_rstd, fmode, st.cache.allow_spill, *uo_key),
                lambda _t=tgt, _dx=sx.dtype, _dw=sw.dtype, _sr=save_rstd, _fm=fmode, _sp=st.cache.allow_spill, _uo=unit_offset: (
                    compile_add_rmsnorm_fwd_cubin(_t, _dw, _sr, _fm, _sp, dt_x=_dx, unit_offset=_uo)
                ),
            ):
                nk_fwd = None
            elif st.precompile_only:
                compile_add_rmsnorm_fwd_cubin(
                    tgt, sw.dtype, save_rstd, fmode, st.cache.allow_spill, dt_x=sx.dtype, unit_offset=unit_offset
                )
                nk_fwd = None
            else:
                nk_fwd = get_fast_add_rmsnorm_fwd_kernel(
                    st.cache.target,
                    dt_x=sx.dtype,
                    dt_w=sw.dtype,
                    save_rstd=save_rstd,
                    mode=fmode,
                    allow_spill=st.cache.allow_spill,
                    unit_offset=unit_offset,
                )
            st.set_cache_entry(("add_rmsnorm_fwd", "fast", sx.dtype, sw.dtype, fmode, *uo_key, save_rstd), nk_fwd)

            def _far_fast(
                ctx,
                _x=ins[0],
                _r=ins[1],
                _w=ins[2],
                _y=outs[0],
                _h=outs[1],
                _rs=(rstd_n if save_rstd else None),
                _m=m,
                _d=d,
                _eps=eps,
                _fm=fmode,
                _nk=nk_fwd,
                _pdl=use_pdl,
            ):
                launch_fast_add_rmsnorm_fwd(
                    _nk,
                    ctx[_x],
                    ctx[_r],
                    ctx[_w],
                    ctx[_y],
                    ctx[_h],
                    m=_m,
                    d=_d,
                    eps=_eps,
                    rstd=(ctx[_rs] if _rs is not None else None),
                    mode=_fm,
                    pdl=_pdl,
                )

            fwd_fn = _far_fast
        else:
            fk = _make_add_rmsnorm_fwd(
                st.cache, sx.dtype, sr.dtype, sw.dtype, sy.dtype, m, d, eps, save_rstd=save_rstd, unit_offset=unit_offset
            )
            if save_rstd:

                def _far(ctx, _x=ins[0], _r=ins[1], _w=ins[2], _y=outs[0], _h=outs[1], _rs=rstd_n, _k=fk):
                    _k(x=ctx[_x], res=ctx[_r], w=ctx[_w], y=ctx[_y], h=ctx[_h], rstd=ctx[_rs])
            else:

                def _far(ctx, _x=ins[0], _r=ins[1], _w=ins[2], _y=outs[0], _h=outs[1], _k=fk):
                    _k(x=ctx[_x], res=ctx[_r], w=ctx[_w], y=ctx[_y], h=ctx[_h])
            fwd_fn = _far

    bwd_fn = None
    if bwd_outs:
        dy_key = f"d_{_orig_name(outs[0])}"
        dh_key = f"d_{_orig_name(outs[1])}"
        dy_n = dy_key if dy_key in bwd_ins else None
        dh_in_n = dh_key if dh_key in bwd_ins else None
        dx_n = bwd_targets[0] if len(bwd_targets) > 0 else None
        dres_n = bwd_targets[1] if len(bwd_targets) > 1 else None
        if use_fast_bwd:
            assert dy_n is not None and rstd_n is not None
            primary_dx = dx_n if dx_n is not None else dres_n
            assert primary_dx is not None
            both_out = bool(dx_n is not None and dres_n is not None)
            has_dhi = dh_in_n is not None
            gx = fast_norm_max_ctas(m, target=st.cache.target, num_sms=st.num_sms)
            bmode = rmsnorm_bwd_mode(d)
            need_dw = dw_n is not None
            dt_dw = st.sg.specs[dw_n].dtype if dw_n is not None else None
            dt_grad = st.sg.specs[dy_n].dtype
            dt_dx = st.sg.specs[primary_dx].dtype
            tgt = str(resolve_target(st.cache.target))
            if st.enqueue_ptx_task(
                (
                    "rmsnorm_bwd_fused",
                    tgt,
                    has_dhi,
                    sh.dtype,
                    sw.dtype,
                    both_out,
                    bmode,
                    dt_grad,
                    dt_dx,
                    dt_dw,
                    need_dw,
                    st.cache.allow_spill,
                    *uo_key,
                ),
                lambda _t=tgt, _hi=has_dhi, _dtx=sh.dtype, _dw=sw.dtype, _bo=both_out, _bm=bmode, _sp=st.cache.allow_spill, _dg=dt_grad, _ndw=need_dw, _ddx=dt_dx, _ddw=dt_dw, _uo=unit_offset: (
                    compile_rmsnorm_bwd_fused_cubin(
                        _t, _hi, _dw, _bo, _bm, _sp, _dg, dt_x=_dtx, need_dw=_ndw, dt_dx=_ddx, dt_dw=_ddw, unit_offset=_uo
                    )
                ),
            ):
                if dt_dw is not None:
                    st.enqueue_ptx_task(
                        ("partial_dw_reduce", tgt, dt_dw, st.cache.allow_spill),
                        lambda _t=tgt, _ddw=dt_dw, _sp=st.cache.allow_spill: compile_partial_dw_reduce_cubin(
                            _t, _ddw, _sp
                        ),
                    )
                nk_bwd = nk_red = None
            elif st.precompile_only:
                compile_rmsnorm_bwd_fused_cubin(
                    tgt,
                    has_dhi,
                    sw.dtype,
                    both_out,
                    bmode,
                    st.cache.allow_spill,
                    dt_grad,
                    dt_x=sh.dtype,
                    need_dw=need_dw,
                    dt_dx=dt_dx,
                    dt_dw=dt_dw,
                    unit_offset=unit_offset,
                )
                if dt_dw is not None:
                    compile_partial_dw_reduce_cubin(tgt, dt_dw, st.cache.allow_spill)
                nk_bwd = nk_red = None
            else:
                nk_bwd, nk_red = get_fast_rmsnorm_bwd_kernels(
                    st.cache.target,
                    has_dhi,
                    sw.dtype,
                    both_out,
                    bmode,
                    st.cache.allow_spill,
                    dt_x=sh.dtype,
                    dt_dw=dt_dw,
                    dt_grad=dt_grad,
                    need_dw=need_dw,
                    dt_dx=dt_dx,
                    unit_offset=unit_offset,
                )
            st.set_cache_entry(
                ("fast_add_rmsnorm_bwd", sh.dtype, sw.dtype, has_dhi, both_out, dt_dw, dt_grad, dt_dx, bmode, *uo_key),
                (nk_bwd, nk_red),
            )

            def _bar_fast(
                ctx,
                _h=outs[1],
                _w=ins[2],
                _dy=dy_n,
                _dhi=dh_in_n,
                _rs=rstd_n,
                _p=primary_dx,
                _dr=dres_n,
                _both=both_out,
                _dwp=dwpart_n,
                _dw=dw_n,
                _m=m,
                _d=d,
                _gx=gx,
                _nkb=nk_bwd,
                _nkr=nk_red,
                _pdl=use_pdl,
            ):
                launch_fast_rmsnorm_bwd(
                    _nkb,
                    _nkr,
                    ctx[_h],
                    ctx[_w],
                    ctx[_dy],
                    ctx[_rs],
                    ctx[_p],
                    (ctx[_dwp] if _dwp is not None else None),
                    (ctx[_dw] if _dw is not None else None),
                    m=_m,
                    d=_d,
                    gx=_gx,
                    dh_in=(ctx[_dhi] if _dhi is not None else None),
                    dres=(ctx[_dr] if _both else None),
                    pdl=_pdl,
                )

            return fwd_fn, _bar_fast, saved, extra_fwd_writes, extra_bwd_writes

        primary_dx = dx_n if dx_n is not None else dres_n
        copy_second = (dx_n is not None) and (dres_n is not None)
        cast_second = None
        if copy_second and st.sg.specs[dx_n].dtype != st.sg.specs[dres_n].dtype:
            cast_second = _make_cast_2d(st.cache, st.sg.specs[dx_n].dtype, st.sg.specs[dres_n].dtype, m, d)
        bk_col = _make_colsum_2d(st.cache, "float32", st.sg.specs[dw_n].dtype, m, d) if dw_n is not None else None

        if dy_n is None:
            c_dh = (
                _make_cast_2d(st.cache, st.sg.specs[dh_in_n].dtype, st.sg.specs[primary_dx].dtype, m, d)
                if (primary_dx is not None and dh_in_n is not None and st.sg.specs[dh_in_n].dtype != st.sg.specs[primary_dx].dtype)
                else None
            )

            def _bar_only_h(
                ctx,
                _dhi=dh_in_n,
                _p=primary_dx,
                _dx=dx_n,
                _dr=dres_n,
                _dw=dw_n,
                _cdh=c_dh,
                _cs2=cast_second,
                _cp2=copy_second,
            ):
                if _dw is not None:
                    ctx[_dw].fill_(0.0)
                if _p is not None and _dhi is not None:
                    if _cdh is not None:
                        _cdh(x=ctx[_dhi], y=ctx[_p])
                    else:
                        ctx[_p].copy_(ctx[_dhi])
                    if _cp2:
                        if _cs2 is not None:
                            _cs2(x=ctx[_dx], y=ctx[_dr])
                        else:
                            ctx[_dr].copy_(ctx[_dx])

            bwd_fn = _bar_only_h
        elif dh_in_n is not None and primary_dx is not None:
            bk_fused = _make_add_rmsnorm_bwd_fused(
                st.cache,
                sh.dtype,
                sw.dtype,
                st.sg.specs[dy_n].dtype,
                st.sg.specs[dh_in_n].dtype,
                st.sg.specs[primary_dx].dtype,
                m,
                d,
                eps,
                need_dg_row=(dw_n is not None),
                use_saved_rstd=use_rstd,
                unit_offset=unit_offset,
            )

            def _bar_fused(
                ctx,
                _h=outs[1],
                _w=ins[2],
                _dy=dy_n,
                _dhi=dh_in_n,
                _rs=rstd_n,
                _ur=use_rstd,
                _p=primary_dx,
                _dx=dx_n,
                _dr=dres_n,
                _dw=dw_n,
                _dg=dgrow_n,
                _sp=cspart_n,
                _kf=bk_fused,
                _kc=bk_col,
                _cs2=cast_second,
                _cp2=copy_second,
            ):
                kw = {"h": ctx[_h], "w": ctx[_w], "dy": ctx[_dy], "dh_in": ctx[_dhi], "dx": ctx[_p]}
                if _ur:
                    kw["rstd"] = ctx[_rs]
                if _dw is not None:
                    kw["dg_row"] = ctx[_dg]
                _kf(**kw)
                if _dw is not None:
                    _kc(x=ctx[_dg], s=ctx[_dw], s_part=ctx[_sp])
                if _cp2:
                    if _cs2 is not None:
                        _cs2(x=ctx[_dx], y=ctx[_dr])
                    else:
                        ctx[_dr].copy_(ctx[_dx])

            bwd_fn = _bar_fused
        else:
            bk_row = _make_rmsnorm_dx(
                st.cache,
                sh.dtype,
                sw.dtype,
                st.sg.specs[dy_n].dtype,
                st.sg.specs[primary_dx].dtype if primary_dx is not None else None,
                m,
                d,
                eps,
                need_dg_row=(dw_n is not None),
                use_saved_rstd=use_rstd,
                unit_offset=unit_offset,
            )

            def _bar_yonly(
                ctx,
                _h=outs[1],
                _w=ins[2],
                _dy=dy_n,
                _rs=rstd_n,
                _ur=use_rstd,
                _p=primary_dx,
                _dx=dx_n,
                _dr=dres_n,
                _dw=dw_n,
                _dg=dgrow_n,
                _sp=cspart_n,
                _kr=bk_row,
                _kc=bk_col,
                _cs2=cast_second,
                _cp2=copy_second,
            ):
                if _p is not None and _dw is not None:
                    kw = {"x": ctx[_h], "w": ctx[_w], "dy": ctx[_dy], "dx": ctx[_p], "dg_row": ctx[_dg]}
                    if _ur:
                        kw["rstd"] = ctx[_rs]
                    _kr(**kw)
                    _kc(x=ctx[_dg], s=ctx[_dw], s_part=ctx[_sp])
                elif _p is not None:
                    kw = {"x": ctx[_h], "w": ctx[_w], "dy": ctx[_dy], "dx": ctx[_p]}
                    if _ur:
                        kw["rstd"] = ctx[_rs]
                    _kr(**kw)
                elif _dw is not None:
                    kw = {"x": ctx[_h], "dy": ctx[_dy], "dg_row": ctx[_dg]}
                    if _ur:
                        kw["rstd"] = ctx[_rs]
                    _kr(**kw)
                    _kc(x=ctx[_dg], s=ctx[_dw], s_part=ctx[_sp])
                if _cp2:
                    if _cs2 is not None:
                        _cs2(x=ctx[_dx], y=ctx[_dr])
                    else:
                        ctx[_dr].copy_(ctx[_dx])

            bwd_fn = _bar_yonly

    return fwd_fn, bwd_fn, saved, extra_fwd_writes, extra_bwd_writes


def _lower_layer_norm(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta["attrs"]
    has_bias = bool(attrs.get("has_bias"))
    sx, sw, so = st.sg.specs[ins[0]], st.sg.specs[ins[1]], st.sg.specs[outs[0]]
    m, d = int(sx.shape[0]), int(sx.shape[1])
    eps = float(attrs["eps"])
    bias_n = ins[2] if has_bias else None
    sb = st.sg.specs[bias_n] if bias_n is not None else None
    dt_b = sb.dtype if sb is not None else None
    stats_pair = st.ln_stats_scratches.get(bname)
    has_fwd = phase_mode != "bwd_only"
    save_stats = (stats_pair is not None) and has_fwd
    use_pdl = bool(st.enable_pdl)

    extra_fwd_writes: list[str] = []
    mn_n = rs_n = None
    mx8_out = st.norm_mx8_outputs.get(bname) if has_fwd else None
    if has_fwd:
        if save_stats and stats_pair is not None:
            mn_n, rs_n = stats_pair
            extra_fwd_writes.extend([mn_n, rs_n])
        if mx8_out is not None:
            extra_fwd_writes.extend([mx8_out[0], mx8_out[1]])

    saved = meta["saved"]
    extra_bwd_writes: list[str] = []
    use_stats = stats_pair is not None
    use_fast_bwd = False
    dw_n = bwd_targets[1] if (bwd_outs and len(bwd_targets) > 1) else None
    db_n = bwd_targets[2] if (bwd_outs and has_bias and len(bwd_targets) > 2) else None
    dwpart_n: str | None = None
    dbpart_n: str | None = None
    dwrow_n: str | None = None
    cspart_n: str | None = None
    if bwd_outs:
        if use_stats and stats_pair is not None:
            saved = tuple(dict.fromkeys((*saved, stats_pair[0], stats_pair[1])))
        use_fast_bwd = _can_use_fast_layernorm_bwd(st.sg, meta, use_stats)
        if use_fast_bwd:
            dwpart_n = st.dwpart_scratches.get(bname) if dw_n is not None else None
            dbpart_n = st.dbpart_scratches.get(bname) if db_n is not None else None
            if dwpart_n is not None:
                extra_bwd_writes.append(dwpart_n)
            if dbpart_n is not None:
                extra_bwd_writes.append(dbpart_n)
        else:
            dwrow_n = st.dgrow_scratches.get(bname)
            cspart_n = st.colsum_part_scratches.get(bname)
            if dwrow_n is not None:
                extra_bwd_writes.append(dwrow_n)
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

    fwd_fn = None
    if has_fwd:
        if mx8_out is not None:
            qr_n, sr_n = mx8_out
            tgt = str(resolve_target(st.cache.target))
            if st.enqueue_ptx_task(
                ("layernorm_fwd_mx8", tgt, False, d, sw.dtype, dt_b, save_stats, st.cache.allow_spill),
                lambda _t=tgt, _d=d, _dw=sw.dtype, _db=dt_b, _ss=save_stats, _sp=st.cache.allow_spill: (
                    compile_layernorm_fwd_mx8_cubin(
                        _t, _d, fused_add=False, pdl=True, dt_w=_dw, dt_b=_db, save_stats=_ss, allow_spill=_sp
                    )
                ),
            ):
                nk_mx8 = None
            elif st.precompile_only:
                compile_layernorm_fwd_mx8_cubin(
                    tgt,
                    d,
                    fused_add=False,
                    pdl=True,
                    dt_w=sw.dtype,
                    dt_b=dt_b,
                    save_stats=save_stats,
                    allow_spill=st.cache.allow_spill,
                )
                nk_mx8 = None
            else:
                nk_mx8 = get_fast_layernorm_fwd_mx8_kernel(
                    st.cache.target,
                    d,
                    fused_add=False,
                    pdl=True,
                    dt_w=sw.dtype,
                    dt_b=dt_b,
                    save_stats=save_stats,
                    allow_spill=st.cache.allow_spill,
                )
            st.set_cache_entry(("ln_fwd", "fast_mx8", d, sw.dtype, dt_b, use_pdl, save_stats), nk_mx8)

            def _fln_mx8(
                ctx,
                _x=ins[0],
                _w=ins[1],
                _b=bias_n,
                _y=outs[0],
                _qr=qr_n,
                _sr=sr_n,
                _mn=mn_n,
                _rs=rs_n,
                _m=m,
                _d=d,
                _eps=eps,
                _nk=nk_mx8,
                _pdl=use_pdl,
            ):
                launch_fast_layernorm_fwd_mx8(
                    ctx[_x],
                    ctx[_w],
                    ctx[_y],
                    ctx[_qr],
                    ctx[_sr],
                    m=_m,
                    d=_d,
                    eps=_eps,
                    b=(ctx[_b] if _b is not None else None),
                    mean=(ctx[_mn] if _mn is not None else None),
                    rstd=(ctx[_rs] if _rs is not None else None),
                    nk=_nk,
                    pdl=_pdl,
                )

            fwd_fn = _fln_mx8
        elif _can_use_fast_layernorm_fwd(sx, sw, so, sb=sb):
            fmode = layernorm_fwd_mode(d)
            tgt = str(resolve_target(st.cache.target))
            if st.enqueue_ptx_task(
                ("layernorm_fwd", tgt, False, sx.dtype, sw.dtype, dt_b, save_stats, fmode, st.cache.allow_spill),
                lambda _t=tgt, _dtx=sx.dtype, _dw=sw.dtype, _db=dt_b, _ss=save_stats, _fm=fmode, _sp=st.cache.allow_spill: (
                    compile_layernorm_fwd_cubin(
                        _t, fused_add=False, dt_x=_dtx, dt_w=_dw, dt_b=_db, save_stats=_ss, mode=_fm, allow_spill=_sp
                    )
                ),
            ):
                nk_fwd = None
            elif st.precompile_only:
                compile_layernorm_fwd_cubin(
                    tgt,
                    fused_add=False,
                    dt_x=sx.dtype,
                    dt_w=sw.dtype,
                    dt_b=dt_b,
                    save_stats=save_stats,
                    mode=fmode,
                    allow_spill=st.cache.allow_spill,
                )
                nk_fwd = None
            else:
                nk_fwd = get_fast_layernorm_fwd_kernel(
                    st.cache.target,
                    fused_add=False,
                    dt_x=sx.dtype,
                    dt_w=sw.dtype,
                    dt_b=dt_b,
                    save_stats=save_stats,
                    mode=fmode,
                    allow_spill=st.cache.allow_spill,
                )
            st.set_cache_entry(("ln_fwd", "fast", sx.dtype, sw.dtype, dt_b, fmode, save_stats), nk_fwd)

            def _fln_fast(
                ctx,
                _x=ins[0],
                _w=ins[1],
                _b=bias_n,
                _y=outs[0],
                _mn=mn_n,
                _rs=rs_n,
                _m=m,
                _d=d,
                _eps=eps,
                _fm=fmode,
                _nk=nk_fwd,
                _pdl=use_pdl,
            ):
                launch_fast_layernorm_fwd(
                    _nk,
                    ctx[_x],
                    ctx[_w],
                    ctx[_y],
                    m=_m,
                    d=_d,
                    eps=_eps,
                    b=(ctx[_b] if _b is not None else None),
                    mean=(ctx[_mn] if _mn is not None else None),
                    rstd=(ctx[_rs] if _rs is not None else None),
                    mode=_fm,
                    pdl=_pdl,
                )

            fwd_fn = _fln_fast
        else:
            fk = _make_layernorm_fwd(st.cache, sx.dtype, sw.dtype, dt_b, so.dtype, m, d, eps, save_stats=save_stats)
            if save_stats:
                assert mn_n is not None and rs_n is not None
                if bias_n is not None:

                    def _fln(ctx, _x=ins[0], _w=ins[1], _b=bias_n, _y=outs[0], _mn=mn_n, _rs=rs_n, _k=fk):
                        _k(x=ctx[_x], w=ctx[_w], b=ctx[_b], y=ctx[_y], mean=ctx[_mn], rstd=ctx[_rs])
                else:

                    def _fln(ctx, _x=ins[0], _w=ins[1], _y=outs[0], _mn=mn_n, _rs=rs_n, _k=fk):
                        _k(x=ctx[_x], w=ctx[_w], y=ctx[_y], mean=ctx[_mn], rstd=ctx[_rs])
            elif bias_n is not None:

                def _fln(ctx, _x=ins[0], _w=ins[1], _b=bias_n, _y=outs[0], _k=fk):
                    _k(x=ctx[_x], w=ctx[_w], b=ctx[_b], y=ctx[_y])
            else:

                def _fln(ctx, _x=ins[0], _w=ins[1], _y=outs[0], _k=fk):
                    _k(x=ctx[_x], w=ctx[_w], y=ctx[_y])
            fwd_fn = _fln

    bwd_fn = None
    if bwd_outs:
        dy_n = bwd_ins[0]
        dx_n = bwd_targets[0]
        if use_fast_bwd:
            assert dx_n is not None and stats_pair is not None
            mn_b, rs_b = stats_pair
            gx = fast_norm_max_ctas(m, target=st.cache.target, num_sms=st.num_sms)
            bmode = layernorm_bwd_mode(d)
            dt_grad = st.sg.specs[dy_n].dtype
            dt_dx = st.sg.specs[dx_n].dtype
            dt_dw = st.sg.specs[dw_n].dtype if dw_n is not None else None
            dt_db = st.sg.specs[db_n].dtype if db_n is not None else None
            tgt = str(resolve_target(st.cache.target))
            if st.enqueue_ptx_task(
                (
                    "layernorm_bwd_fused",
                    tgt,
                    False,
                    sx.dtype,
                    sw.dtype,
                    False,
                    dw_n is not None,
                    db_n is not None,
                    bmode,
                    dt_grad,
                    dt_dx,
                    st.cache.allow_spill,
                ),
                lambda _t=tgt, _dtx=sx.dtype, _dw=sw.dtype, _ndw=(dw_n is not None), _ndb=(db_n is not None), _bm=bmode, _sp=st.cache.allow_spill, _dg=dt_grad, _ddx=dt_dx: (
                    compile_layernorm_bwd_fused_cubin(
                        _t,
                        with_dh_in=False,
                        dt_x=_dtx,
                        dt_w=_dw,
                        two_dx_out=False,
                        need_dw=_ndw,
                        need_db=_ndb,
                        mode=_bm,
                        allow_spill=_sp,
                        dt_grad=_dg,
                        dt_dx=_ddx,
                    )
                ),
            ):
                if dt_dw is not None:
                    st.enqueue_ptx_task(
                        ("partial_dw_reduce", tgt, dt_dw, st.cache.allow_spill),
                        lambda _t=tgt, _ddw=dt_dw, _sp=st.cache.allow_spill: compile_partial_dw_reduce_cubin(
                            _t, _ddw, _sp
                        ),
                    )
                if dt_db is not None:
                    st.enqueue_ptx_task(
                        ("partial_dw_reduce", tgt, dt_db, st.cache.allow_spill),
                        lambda _t=tgt, _ddb=dt_db, _sp=st.cache.allow_spill: compile_partial_dw_reduce_cubin(
                            _t, _ddb, _sp
                        ),
                    )
                nk_bwd = nk_rw = nk_rb = None
            elif st.precompile_only:
                compile_layernorm_bwd_fused_cubin(
                    tgt,
                    with_dh_in=False,
                    dt_x=sx.dtype,
                    dt_w=sw.dtype,
                    two_dx_out=False,
                    need_dw=(dw_n is not None),
                    need_db=(db_n is not None),
                    mode=bmode,
                    allow_spill=st.cache.allow_spill,
                    dt_grad=dt_grad,
                    dt_dx=dt_dx,
                )
                if dt_dw is not None:
                    compile_partial_dw_reduce_cubin(tgt, dt_dw, st.cache.allow_spill)
                if dt_db is not None:
                    compile_partial_dw_reduce_cubin(tgt, dt_db, st.cache.allow_spill)
                nk_bwd = nk_rw = nk_rb = None
            else:
                nk_bwd, nk_rw, nk_rb = get_fast_layernorm_bwd_kernels(
                    st.cache.target,
                    with_dh_in=False,
                    dt_x=sx.dtype,
                    dt_w=sw.dtype,
                    two_dx_out=False,
                    need_dw=(dw_n is not None),
                    need_db=(db_n is not None),
                    mode=bmode,
                    allow_spill=st.cache.allow_spill,
                    dt_dw=dt_dw,
                    dt_db=dt_db,
                    dt_grad=dt_grad,
                    dt_dx=dt_dx,
                )
            st.set_cache_entry(
                ("fast_ln_bwd", sx.dtype, sw.dtype, False, False, dt_dw, dt_db, dt_grad, dt_dx, bmode),
                (nk_bwd, nk_rw, nk_rb),
            )

            def _bln_fast(
                ctx,
                _x=ins[0],
                _w=ins[1],
                _dy=dy_n,
                _mn=mn_b,
                _rs=rs_b,
                _dx=dx_n,
                _dwp=dwpart_n,
                _dw=dw_n,
                _dbp=dbpart_n,
                _db=db_n,
                _m=m,
                _d=d,
                _gx=gx,
                _nkb=nk_bwd,
                _nkrw=nk_rw,
                _nkrb=nk_rb,
                _pdl=use_pdl,
            ):
                launch_fast_layernorm_bwd(
                    _nkb,
                    _nkrw,
                    _nkrb,
                    ctx[_x],
                    ctx[_w],
                    ctx[_dy],
                    ctx[_mn],
                    ctx[_rs],
                    ctx[_dx],
                    m=_m,
                    d=_d,
                    gx=_gx,
                    dw_part=(ctx[_dwp] if _dwp is not None else None),
                    dw=(ctx[_dw] if _dw is not None else None),
                    db_part=(ctx[_dbp] if _dbp is not None else None),
                    db=(ctx[_db] if _db is not None else None),
                    pdl=_pdl,
                )

            return fwd_fn, _bln_fast, saved, extra_fwd_writes, extra_bwd_writes

        bk_row = (
            _make_layernorm_bwd_row(
                st.cache,
                sx.dtype,
                sw.dtype,
                st.sg.specs[dy_n].dtype,
                st.sg.specs[dx_n].dtype if dx_n is not None else None,
                m,
                d,
                eps,
                need_dw_row=(dw_n is not None),
                use_saved_stats=use_stats,
            )
            if (dx_n is not None or dw_n is not None)
            else None
        )
        bk_dw = _make_colsum_2d(st.cache, "float32", st.sg.specs[dw_n].dtype, m, d) if dw_n is not None else None
        bk_db = _make_colsum_2d(st.cache, st.sg.specs[dy_n].dtype, st.sg.specs[db_n].dtype, m, d) if db_n is not None else None

        if use_stats:
            assert stats_pair is not None
            mn_b, rs_b = stats_pair

            def _bln(
                ctx,
                _x=ins[0],
                _w=ins[1],
                _dy=dy_n,
                _mn=mn_b,
                _rs=rs_b,
                _dx=dx_n,
                _dw=dw_n,
                _db=db_n,
                _dwr=dwrow_n,
                _sp=cspart_n,
                _kr=bk_row,
                _kdw=bk_dw,
                _kdb=bk_db,
            ):
                if _dx is not None and _dw is not None:
                    _kr(x=ctx[_x], w=ctx[_w], dy=ctx[_dy], mean=ctx[_mn], rstd=ctx[_rs], dx=ctx[_dx], dw_row=ctx[_dwr])
                    _kdw(x=ctx[_dwr], s=ctx[_dw], s_part=ctx[_sp])
                elif _dx is not None:
                    _kr(x=ctx[_x], w=ctx[_w], dy=ctx[_dy], mean=ctx[_mn], rstd=ctx[_rs], dx=ctx[_dx])
                elif _dw is not None:
                    _kr(x=ctx[_x], dy=ctx[_dy], mean=ctx[_mn], rstd=ctx[_rs], dw_row=ctx[_dwr])
                    _kdw(x=ctx[_dwr], s=ctx[_dw], s_part=ctx[_sp])
                if _db is not None:
                    _kdb(x=ctx[_dy], s=ctx[_db], s_part=ctx[_sp])

        else:

            def _bln(
                ctx,
                _x=ins[0],
                _w=ins[1],
                _dy=dy_n,
                _dx=dx_n,
                _dw=dw_n,
                _db=db_n,
                _dwr=dwrow_n,
                _sp=cspart_n,
                _kr=bk_row,
                _kdw=bk_dw,
                _kdb=bk_db,
            ):
                if _dx is not None and _dw is not None:
                    _kr(x=ctx[_x], w=ctx[_w], dy=ctx[_dy], dx=ctx[_dx], dw_row=ctx[_dwr])
                    _kdw(x=ctx[_dwr], s=ctx[_dw], s_part=ctx[_sp])
                elif _dx is not None:
                    _kr(x=ctx[_x], w=ctx[_w], dy=ctx[_dy], dx=ctx[_dx])
                elif _dw is not None:
                    _kr(x=ctx[_x], dy=ctx[_dy], dw_row=ctx[_dwr])
                    _kdw(x=ctx[_dwr], s=ctx[_dw], s_part=ctx[_sp])
                if _db is not None:
                    _kdb(x=ctx[_dy], s=ctx[_db], s_part=ctx[_sp])

        bwd_fn = _bln
    return fwd_fn, bwd_fn, saved, extra_fwd_writes, extra_bwd_writes


def _lower_add_layer_norm(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta["attrs"]
    has_bias = bool(attrs.get("has_bias"))
    sx, sr, sw = st.sg.specs[ins[0]], st.sg.specs[ins[1]], st.sg.specs[ins[2]]
    sy, sh = st.sg.specs[outs[0]], st.sg.specs[outs[1]]
    m, d = int(sx.shape[0]), int(sx.shape[1])
    eps = float(attrs["eps"])
    bias_n = ins[3] if has_bias else None
    sb = st.sg.specs[bias_n] if bias_n is not None else None
    dt_b = sb.dtype if sb is not None else None
    stats_pair = st.ln_stats_scratches.get(bname)
    has_fwd = phase_mode != "bwd_only"
    save_stats = (stats_pair is not None) and has_fwd
    use_pdl = bool(st.enable_pdl)

    extra_fwd_writes: list[str] = []
    mn_n = rs_n = None
    mx8_out = st.norm_mx8_outputs.get(bname) if has_fwd else None
    if has_fwd:
        if save_stats and stats_pair is not None:
            mn_n, rs_n = stats_pair
            extra_fwd_writes.extend([mn_n, rs_n])
        if mx8_out is not None:
            extra_fwd_writes.extend([mx8_out[0], mx8_out[1]])

    saved = meta["saved"]
    extra_bwd_writes: list[str] = []
    use_stats = stats_pair is not None
    use_fast_bwd = False
    dw_n = bwd_targets[2] if (bwd_outs and len(bwd_targets) > 2) else None
    db_n = bwd_targets[3] if (bwd_outs and has_bias and len(bwd_targets) > 3) else None
    dwpart_n: str | None = None
    dbpart_n: str | None = None
    dwrow_n: str | None = None
    cspart_n: str | None = None
    if bwd_outs:
        if use_stats and stats_pair is not None:
            saved = tuple(dict.fromkeys((*saved, stats_pair[0], stats_pair[1])))
        use_fast_bwd = _can_use_fast_layernorm_bwd(st.sg, meta, use_stats)
        if use_fast_bwd:
            dwpart_n = st.dwpart_scratches.get(bname) if dw_n is not None else None
            dbpart_n = st.dbpart_scratches.get(bname) if db_n is not None else None
            if dwpart_n is not None:
                extra_bwd_writes.append(dwpart_n)
            if dbpart_n is not None:
                extra_bwd_writes.append(dbpart_n)
        else:
            dwrow_n = st.dgrow_scratches.get(bname)
            cspart_n = st.colsum_part_scratches.get(bname)
            if dwrow_n is not None:
                extra_bwd_writes.append(dwrow_n)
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

    fwd_fn = None
    if has_fwd:
        if mx8_out is not None:
            qr_n, sr_n = mx8_out
            tgt = str(resolve_target(st.cache.target))
            if st.enqueue_ptx_task(
                ("layernorm_fwd_mx8", tgt, True, d, sw.dtype, dt_b, save_stats, st.cache.allow_spill),
                lambda _t=tgt, _d=d, _dw=sw.dtype, _db=dt_b, _ss=save_stats, _sp=st.cache.allow_spill: (
                    compile_layernorm_fwd_mx8_cubin(
                        _t, _d, fused_add=True, pdl=True, dt_w=_dw, dt_b=_db, save_stats=_ss, allow_spill=_sp
                    )
                ),
            ):
                nk_mx8 = None
            elif st.precompile_only:
                compile_layernorm_fwd_mx8_cubin(
                    tgt,
                    d,
                    fused_add=True,
                    pdl=True,
                    dt_w=sw.dtype,
                    dt_b=dt_b,
                    save_stats=save_stats,
                    allow_spill=st.cache.allow_spill,
                )
                nk_mx8 = None
            else:
                nk_mx8 = get_fast_layernorm_fwd_mx8_kernel(
                    st.cache.target,
                    d,
                    fused_add=True,
                    pdl=True,
                    dt_w=sw.dtype,
                    dt_b=dt_b,
                    save_stats=save_stats,
                    allow_spill=st.cache.allow_spill,
                )
            st.set_cache_entry(("add_ln_fwd", "fast_mx8", d, sw.dtype, dt_b, use_pdl, save_stats), nk_mx8)

            def _faln_mx8(
                ctx,
                _x=ins[0],
                _r=ins[1],
                _w=ins[2],
                _b=bias_n,
                _y=outs[0],
                _h=outs[1],
                _qr=qr_n,
                _sr=sr_n,
                _mn=mn_n,
                _rs=rs_n,
                _m=m,
                _d=d,
                _eps=eps,
                _nk=nk_mx8,
                _pdl=use_pdl,
            ):
                launch_fast_layernorm_fwd_mx8(
                    ctx[_x],
                    ctx[_w],
                    ctx[_y],
                    ctx[_qr],
                    ctx[_sr],
                    m=_m,
                    d=_d,
                    eps=_eps,
                    res=ctx[_r],
                    h_bf16=ctx[_h],
                    b=(ctx[_b] if _b is not None else None),
                    mean=(ctx[_mn] if _mn is not None else None),
                    rstd=(ctx[_rs] if _rs is not None else None),
                    nk=_nk,
                    pdl=_pdl,
                )

            fwd_fn = _faln_mx8
        elif _can_use_fast_layernorm_fwd(sx, sw, sy, sb=sb, sr=sr, sh=sh):
            fmode = layernorm_fwd_mode(d)
            tgt = str(resolve_target(st.cache.target))
            if st.enqueue_ptx_task(
                ("layernorm_fwd", tgt, True, sx.dtype, sw.dtype, dt_b, save_stats, fmode, st.cache.allow_spill),
                lambda _t=tgt, _dtx=sx.dtype, _dw=sw.dtype, _db=dt_b, _ss=save_stats, _fm=fmode, _sp=st.cache.allow_spill: (
                    compile_layernorm_fwd_cubin(
                        _t, fused_add=True, dt_x=_dtx, dt_w=_dw, dt_b=_db, save_stats=_ss, mode=_fm, allow_spill=_sp
                    )
                ),
            ):
                nk_fwd = None
            elif st.precompile_only:
                compile_layernorm_fwd_cubin(
                    tgt,
                    fused_add=True,
                    dt_x=sx.dtype,
                    dt_w=sw.dtype,
                    dt_b=dt_b,
                    save_stats=save_stats,
                    mode=fmode,
                    allow_spill=st.cache.allow_spill,
                )
                nk_fwd = None
            else:
                nk_fwd = get_fast_layernorm_fwd_kernel(
                    st.cache.target,
                    fused_add=True,
                    dt_x=sx.dtype,
                    dt_w=sw.dtype,
                    dt_b=dt_b,
                    save_stats=save_stats,
                    mode=fmode,
                    allow_spill=st.cache.allow_spill,
                )
            st.set_cache_entry(("add_ln_fwd", "fast", sx.dtype, sw.dtype, dt_b, fmode, save_stats), nk_fwd)

            def _faln_fast(
                ctx,
                _x=ins[0],
                _r=ins[1],
                _w=ins[2],
                _b=bias_n,
                _y=outs[0],
                _h=outs[1],
                _mn=mn_n,
                _rs=rs_n,
                _m=m,
                _d=d,
                _eps=eps,
                _fm=fmode,
                _nk=nk_fwd,
                _pdl=use_pdl,
            ):
                launch_fast_layernorm_fwd(
                    _nk,
                    ctx[_x],
                    ctx[_w],
                    ctx[_y],
                    m=_m,
                    d=_d,
                    eps=_eps,
                    res=ctx[_r],
                    h=ctx[_h],
                    b=(ctx[_b] if _b is not None else None),
                    mean=(ctx[_mn] if _mn is not None else None),
                    rstd=(ctx[_rs] if _rs is not None else None),
                    mode=_fm,
                    pdl=_pdl,
                )

            fwd_fn = _faln_fast
        else:
            k_add = _make_map_binary(st.cache, "add", sx.dtype, sr.dtype, sh.dtype, m, d, pdl=use_pdl)
            k_ln = _make_layernorm_fwd(st.cache, sh.dtype, sw.dtype, dt_b, sy.dtype, m, d, eps, save_stats=save_stats)

            def _faln_dsl(
                ctx,
                _x=ins[0],
                _r=ins[1],
                _w=ins[2],
                _b=bias_n,
                _y=outs[0],
                _h=outs[1],
                _mn=mn_n,
                _rs=rs_n,
                _ka=k_add,
                _kl=k_ln,
            ):
                _ka(a=ctx[_x], b=ctx[_r], y=ctx[_h])
                kw = {"x": ctx[_h], "w": ctx[_w], "y": ctx[_y]}
                if _b is not None:
                    kw["b"] = ctx[_b]
                if _mn is not None and _rs is not None:
                    kw["mean"] = ctx[_mn]
                    kw["rstd"] = ctx[_rs]
                _kl(**kw)

            fwd_fn = _faln_dsl

    bwd_fn = None
    if bwd_outs:
        dy_key = f"d_{_orig_name(outs[0])}"
        dh_key = f"d_{_orig_name(outs[1])}"
        dy_n = dy_key if dy_key in bwd_ins else None
        dh_in_n = dh_key if dh_key in bwd_ins else None
        dx_n = bwd_targets[0] if len(bwd_targets) > 0 else None
        dres_n = bwd_targets[1] if len(bwd_targets) > 1 else None
        if use_fast_bwd:
            assert dy_n is not None and stats_pair is not None
            primary_dx = dx_n if dx_n is not None else dres_n
            assert primary_dx is not None
            both_out = bool(dx_n is not None and dres_n is not None)
            has_dhi = dh_in_n is not None
            mn_b, rs_b = stats_pair
            gx = fast_norm_max_ctas(m, target=st.cache.target, num_sms=st.num_sms)
            bmode = layernorm_bwd_mode(d)
            dt_grad = st.sg.specs[dy_n].dtype
            dt_dx = st.sg.specs[primary_dx].dtype
            dt_dw = st.sg.specs[dw_n].dtype if dw_n is not None else None
            dt_db = st.sg.specs[db_n].dtype if db_n is not None else None
            tgt = str(resolve_target(st.cache.target))
            if st.enqueue_ptx_task(
                (
                    "layernorm_bwd_fused",
                    tgt,
                    has_dhi,
                    sh.dtype,
                    sw.dtype,
                    both_out,
                    dw_n is not None,
                    db_n is not None,
                    bmode,
                    dt_grad,
                    dt_dx,
                    st.cache.allow_spill,
                ),
                lambda _t=tgt, _hi=has_dhi, _dtx=sh.dtype, _dw=sw.dtype, _bo=both_out, _ndw=(dw_n is not None), _ndb=(db_n is not None), _bm=bmode, _sp=st.cache.allow_spill, _dg=dt_grad, _ddx=dt_dx: (
                    compile_layernorm_bwd_fused_cubin(
                        _t,
                        with_dh_in=_hi,
                        dt_x=_dtx,
                        dt_w=_dw,
                        two_dx_out=_bo,
                        need_dw=_ndw,
                        need_db=_ndb,
                        mode=_bm,
                        allow_spill=_sp,
                        dt_grad=_dg,
                        dt_dx=_ddx,
                    )
                ),
            ):
                if dt_dw is not None:
                    st.enqueue_ptx_task(
                        ("partial_dw_reduce", tgt, dt_dw, st.cache.allow_spill),
                        lambda _t=tgt, _ddw=dt_dw, _sp=st.cache.allow_spill: compile_partial_dw_reduce_cubin(
                            _t, _ddw, _sp
                        ),
                    )
                if dt_db is not None:
                    st.enqueue_ptx_task(
                        ("partial_dw_reduce", tgt, dt_db, st.cache.allow_spill),
                        lambda _t=tgt, _ddb=dt_db, _sp=st.cache.allow_spill: compile_partial_dw_reduce_cubin(
                            _t, _ddb, _sp
                        ),
                    )
                nk_bwd = nk_rw = nk_rb = None
            elif st.precompile_only:
                compile_layernorm_bwd_fused_cubin(
                    tgt,
                    with_dh_in=has_dhi,
                    dt_x=sh.dtype,
                    dt_w=sw.dtype,
                    two_dx_out=both_out,
                    need_dw=(dw_n is not None),
                    need_db=(db_n is not None),
                    mode=bmode,
                    allow_spill=st.cache.allow_spill,
                    dt_grad=dt_grad,
                    dt_dx=dt_dx,
                )
                if dt_dw is not None:
                    compile_partial_dw_reduce_cubin(tgt, dt_dw, st.cache.allow_spill)
                if dt_db is not None:
                    compile_partial_dw_reduce_cubin(tgt, dt_db, st.cache.allow_spill)
                nk_bwd = nk_rw = nk_rb = None
            else:
                nk_bwd, nk_rw, nk_rb = get_fast_layernorm_bwd_kernels(
                    st.cache.target,
                    with_dh_in=has_dhi,
                    dt_x=sh.dtype,
                    dt_w=sw.dtype,
                    two_dx_out=both_out,
                    need_dw=(dw_n is not None),
                    need_db=(db_n is not None),
                    mode=bmode,
                    allow_spill=st.cache.allow_spill,
                    dt_dw=dt_dw,
                    dt_db=dt_db,
                    dt_grad=dt_grad,
                    dt_dx=dt_dx,
                )
            st.set_cache_entry(
                ("fast_add_ln_bwd", sh.dtype, sw.dtype, has_dhi, both_out, dt_dw, dt_db, dt_grad, dt_dx, bmode),
                (nk_bwd, nk_rw, nk_rb),
            )

            def _baln_fast(
                ctx,
                _h=outs[1],
                _w=ins[2],
                _dy=dy_n,
                _dhi=dh_in_n,
                _mn=mn_b,
                _rs=rs_b,
                _p=primary_dx,
                _dr=dres_n,
                _both=both_out,
                _dwp=dwpart_n,
                _dw=dw_n,
                _dbp=dbpart_n,
                _db=db_n,
                _m=m,
                _d=d,
                _gx=gx,
                _nkb=nk_bwd,
                _nkrw=nk_rw,
                _nkrb=nk_rb,
                _pdl=use_pdl,
            ):
                launch_fast_layernorm_bwd(
                    _nkb,
                    _nkrw,
                    _nkrb,
                    ctx[_h],
                    ctx[_w],
                    ctx[_dy],
                    ctx[_mn],
                    ctx[_rs],
                    ctx[_p],
                    m=_m,
                    d=_d,
                    gx=_gx,
                    dh_in=(ctx[_dhi] if _dhi is not None else None),
                    dres=(ctx[_dr] if _both else None),
                    dw_part=(ctx[_dwp] if _dwp is not None else None),
                    dw=(ctx[_dw] if _dw is not None else None),
                    db_part=(ctx[_dbp] if _dbp is not None else None),
                    db=(ctx[_db] if _db is not None else None),
                    pdl=_pdl,
                )

            return fwd_fn, _baln_fast, saved, extra_fwd_writes, extra_bwd_writes

        primary_dx = dx_n if dx_n is not None else dres_n
        copy_second = (dx_n is not None) and (dres_n is not None)
        cast_second = None
        if copy_second and st.sg.specs[dx_n].dtype != st.sg.specs[dres_n].dtype:
            cast_second = _make_cast_2d(st.cache, st.sg.specs[dx_n].dtype, st.sg.specs[dres_n].dtype, m, d)

        if dy_n is None:
            c_dh = (
                _make_cast_2d(st.cache, st.sg.specs[dh_in_n].dtype, st.sg.specs[primary_dx].dtype, m, d)
                if (primary_dx is not None and dh_in_n is not None and st.sg.specs[dh_in_n].dtype != st.sg.specs[primary_dx].dtype)
                else None
            )

            def _baln_only_h(
                ctx,
                _dhi=dh_in_n,
                _p=primary_dx,
                _dx=dx_n,
                _dr=dres_n,
                _dw=dw_n,
                _db=db_n,
                _cdh=c_dh,
                _cs2=cast_second,
                _cp2=copy_second,
            ):
                if _dw is not None:
                    ctx[_dw].fill_(0.0)
                if _db is not None:
                    ctx[_db].fill_(0.0)
                if _p is not None and _dhi is not None:
                    if _cdh is not None:
                        _cdh(x=ctx[_dhi], y=ctx[_p])
                    else:
                        ctx[_p].copy_(ctx[_dhi])
                    if _cp2:
                        if _cs2 is not None:
                            _cs2(x=ctx[_dx], y=ctx[_dr])
                        else:
                            ctx[_dr].copy_(ctx[_dx])

            bwd_fn = _baln_only_h
        else:
            bk_row = (
                _make_layernorm_bwd_row(
                    st.cache,
                    sh.dtype,
                    sw.dtype,
                    st.sg.specs[dy_n].dtype,
                    st.sg.specs[primary_dx].dtype if primary_dx is not None else None,
                    m,
                    d,
                    eps,
                    need_dw_row=(dw_n is not None),
                    use_saved_stats=use_stats,
                )
                if (primary_dx is not None or dw_n is not None)
                else None
            )
            k_add_dh = (
                _make_map_binary(
                    st.cache,
                    "add",
                    st.sg.specs[primary_dx].dtype,
                    st.sg.specs[dh_in_n].dtype,
                    st.sg.specs[primary_dx].dtype,
                    m,
                    d,
                    pdl=use_pdl,
                )
                if (primary_dx is not None and dh_in_n is not None)
                else None
            )
            bk_dw = _make_colsum_2d(st.cache, "float32", st.sg.specs[dw_n].dtype, m, d) if dw_n is not None else None
            bk_db = _make_colsum_2d(st.cache, st.sg.specs[dy_n].dtype, st.sg.specs[db_n].dtype, m, d) if db_n is not None else None
            mn_b, rs_b = stats_pair if use_stats else (None, None)

            def _baln_dsl(
                ctx,
                _h=outs[1],
                _w=ins[2],
                _dy=dy_n,
                _dhi=dh_in_n,
                _mn=mn_b,
                _rs=rs_b,
                _p=primary_dx,
                _dx=dx_n,
                _dr=dres_n,
                _dw=dw_n,
                _db=db_n,
                _dwr=dwrow_n,
                _sp=cspart_n,
                _kr=bk_row,
                _kadd=k_add_dh,
                _kdw=bk_dw,
                _kdb=bk_db,
                _cs2=cast_second,
                _cp2=copy_second,
            ):
                if _kr is not None:
                    kw: dict[str, Any] = {"x": ctx[_h], "dy": ctx[_dy]}
                    if _p is not None:
                        kw["w"] = ctx[_w]
                        kw["dx"] = ctx[_p]
                    if _dw is not None:
                        kw["dw_row"] = ctx[_dwr]
                    if _mn is not None and _rs is not None:
                        kw["mean"] = ctx[_mn]
                        kw["rstd"] = ctx[_rs]
                    _kr(**kw)
                if _p is not None and _kadd is not None and _dhi is not None:
                    _kadd(a=ctx[_p], b=ctx[_dhi], y=ctx[_p])
                if _dw is not None and _kdw is not None:
                    _kdw(x=ctx[_dwr], s=ctx[_dw], s_part=ctx[_sp])
                if _db is not None and _kdb is not None:
                    _kdb(x=ctx[_dy], s=ctx[_db], s_part=ctx[_sp])
                if _cp2:
                    if _cs2 is not None:
                        _cs2(x=ctx[_dx], y=ctx[_dr])
                    else:
                        ctx[_dr].copy_(ctx[_dx])

            bwd_fn = _baln_dsl

    return fwd_fn, bwd_fn, saved, extra_fwd_writes, extra_bwd_writes


def _lower_rms_norm_gated(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    sx, sz, sw, so = st.sg.specs[ins[0]], st.sg.specs[ins[1]], st.sg.specs[ins[2]], st.sg.specs[outs[0]]
    rows = int(math.prod(sx.shape[:-1])) if len(sx.shape) > 1 else 1
    cols = int(sx.shape[-1])
    attrs = meta.get("attrs") or {}
    eps = float(attrs.get("eps", 1e-6))
    unit_offset = bool(attrs.get("unit_offset", False))
    has_fwd = phase_mode != "bwd_only"
    dx_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    dz_n = bwd_targets[1] if (bwd_outs and len(bwd_targets) > 1) else None
    dw_n = bwd_targets[2] if (bwd_outs and len(bwd_targets) > 2) else None
    has_bwd = bool(bwd_outs and (dx_n is not None or dz_n is not None or dw_n is not None))

    extra_bwd_writes: list[str] = []
    dwpart_n: str | None = None
    gx = 0
    if has_bwd:
        gx = fast_norm_max_ctas(rows, target=st.cache.target, num_sms=st.num_sms)
        if dw_n is not None:
            dwpart_n = st.dwpart_scratches.get(bname)
            if dwpart_n is None:
                dwpart_n = f"{bname}__dwpart"
                st.decl(dwpart_n, (gx, cols), "float32")
            extra_bwd_writes.append(dwpart_n)

    if plan_only:
        return (
            (_plan_noop if has_fwd else None),
            (_plan_noop if has_bwd else None),
            meta["saved"],
            [],
            extra_bwd_writes,
        )

    use_pdl = bool(st.enable_pdl)
    tgt = str(resolve_target(st.cache.target))
    valid_dts = ("bfloat16", "float16", "float32")

    fwd_fn = None
    if has_fwd:
        if sx.dtype not in valid_dts or sz.dtype != sx.dtype or sw.dtype not in valid_dts or so.dtype not in valid_dts:
            raise TypeError(
                "GPU rms_norm_gated forward expects bfloat16/float16/float32 with matching x/z dtypes, "
                f"got {(sx.dtype, sz.dtype, sw.dtype, so.dtype)!r}"
            )
        fmode = rms_norm_gated_fwd_mode(cols)
        if st.enqueue_ptx_task(
            ("rms_norm_gated_fwd", tgt, sx.dtype, sw.dtype, so.dtype, unit_offset, fmode, use_pdl, st.cache.allow_spill),
            lambda _t=tgt, _dx=sx.dtype, _dw=sw.dtype, _do=so.dtype, _uo=unit_offset, _fm=fmode, _p=use_pdl, _sp=st.cache.allow_spill: (
                compile_rms_norm_gated_fwd_cubin(
                    _t, _dx, _dw, _do, unit_offset=_uo, mode=_fm, pdl=_p, allow_spill=_sp
                )
            ),
        ):
            nk_fwd = None
        elif st.precompile_only:
            compile_rms_norm_gated_fwd_cubin(
                tgt, sx.dtype, sw.dtype, so.dtype, unit_offset=unit_offset, mode=fmode, pdl=use_pdl, allow_spill=st.cache.allow_spill
            )
            nk_fwd = None
        else:
            nk_fwd = get_rms_norm_gated_fwd_kernel(
                st.cache.target,
                dt_x=sx.dtype,
                dt_w=sw.dtype,
                dt_out=so.dtype,
                unit_offset=unit_offset,
                mode=fmode,
                pdl=use_pdl,
                allow_spill=st.cache.allow_spill,
            )
        st.set_cache_entry(("rms_norm_gated_fwd", sx.dtype, sw.dtype, so.dtype, unit_offset, fmode, use_pdl), nk_fwd)

        def _frng(
            ctx,
            _x=ins[0],
            _z=ins[1],
            _w=ins[2],
            _y=outs[0],
            _m=rows,
            _d=cols,
            _eps=eps,
            _fm=fmode,
            _nk=nk_fwd,
            _pdl=use_pdl,
        ):
            launch_rms_norm_gated_fwd(
                _nk, ctx[_x], ctx[_z], ctx[_w], ctx[_y], m=_m, d=_d, eps=_eps, mode=_fm, pdl=_pdl
            )

        fwd_fn = _frng

    bwd_fn = None
    if has_bwd:
        dy_n = bwd_ins[0]
        dt_dy = st.sg.specs[dy_n].dtype
        dt_dx = st.sg.specs[dx_n].dtype if dx_n is not None else sx.dtype
        dt_dz = st.sg.specs[dz_n].dtype if dz_n is not None else sz.dtype
        dt_dw = st.sg.specs[dw_n].dtype if dw_n is not None else None
        if (
            sx.dtype not in valid_dts
            or sz.dtype != sx.dtype
            or sw.dtype not in valid_dts
            or dt_dy not in valid_dts
            or dt_dx not in valid_dts
            or dt_dz not in valid_dts
            or (dt_dw is not None and dt_dw not in valid_dts)
        ):
            raise TypeError(
                "GPU rms_norm_gated backward expects bfloat16/float16/float32, "
                f"got {(sx.dtype, sz.dtype, sw.dtype, dt_dy, dt_dx, dt_dz, dt_dw)!r}"
            )
        bmode = rms_norm_gated_bwd_mode(cols)
        need_dx = dx_n is not None
        need_dz = dz_n is not None
        need_dw = dw_n is not None
        if st.enqueue_ptx_task(
            (
                "rms_norm_gated_bwd",
                tgt,
                sx.dtype,
                sw.dtype,
                dt_dy,
                dt_dx,
                dt_dz,
                dt_dw,
                need_dx,
                need_dz,
                need_dw,
                unit_offset,
                bmode,
                use_pdl,
                st.cache.allow_spill,
            ),
            lambda _t=tgt, _dtx=sx.dtype, _dw=sw.dtype, _ddy=dt_dy, _ddx=dt_dx, _ddz=dt_dz, _ddw=dt_dw, _ndx=need_dx, _ndz=need_dz, _ndw=need_dw, _uo=unit_offset, _bm=bmode, _p=use_pdl, _sp=st.cache.allow_spill: (
                compile_rms_norm_gated_bwd_cubin(
                    _t,
                    _dtx,
                    _dw,
                    _ddy,
                    _ddx,
                    _ddz,
                    dt_dw=_ddw,
                    need_dx=_ndx,
                    need_dz=_ndz,
                    need_dw=_ndw,
                    unit_offset=_uo,
                    mode=_bm,
                    pdl=_p,
                    allow_spill=_sp,
                )
            ),
        ):
            if dt_dw is not None:
                st.enqueue_ptx_task(
                    ("partial_dw_reduce", tgt, dt_dw, st.cache.allow_spill),
                    lambda _t=tgt, _ddw=dt_dw, _sp=st.cache.allow_spill: compile_partial_dw_reduce_cubin(_t, _ddw, _sp),
                )
            nk_bwd = nk_red = None
        elif st.precompile_only:
            compile_rms_norm_gated_bwd_cubin(
                tgt,
                sx.dtype,
                sw.dtype,
                dt_dy,
                dt_dx,
                dt_dz,
                dt_dw=dt_dw,
                need_dx=need_dx,
                need_dz=need_dz,
                need_dw=need_dw,
                unit_offset=unit_offset,
                mode=bmode,
                pdl=use_pdl,
                allow_spill=st.cache.allow_spill,
            )
            if dt_dw is not None:
                compile_partial_dw_reduce_cubin(tgt, dt_dw, st.cache.allow_spill)
            nk_bwd = nk_red = None
        else:
            nk_bwd, nk_red = get_rms_norm_gated_bwd_kernels(
                st.cache.target,
                dt_x=sx.dtype,
                dt_w=sw.dtype,
                dt_dy=dt_dy,
                dt_dx=dt_dx,
                dt_dz=dt_dz,
                dt_dw=dt_dw,
                need_dx=need_dx,
                need_dz=need_dz,
                need_dw=need_dw,
                unit_offset=unit_offset,
                mode=bmode,
                pdl=use_pdl,
                allow_spill=st.cache.allow_spill,
            )
        st.set_cache_entry(
            (
                "rms_norm_gated_bwd",
                sx.dtype,
                sw.dtype,
                dt_dy,
                dt_dx,
                dt_dz,
                dt_dw,
                need_dx,
                need_dz,
                need_dw,
                unit_offset,
                bmode,
                use_pdl,
            ),
            (nk_bwd, nk_red),
        )

        def _brng(
            ctx,
            _x=ins[0],
            _z=ins[1],
            _w=ins[2],
            _dy=dy_n,
            _dx=dx_n,
            _dz=dz_n,
            _dwp=dwpart_n,
            _dw=dw_n,
            _m=rows,
            _d=cols,
            _gx=gx,
            _eps=eps,
            _nkb=nk_bwd,
            _nkr=nk_red,
            _pdl=use_pdl,
        ):
            launch_rms_norm_gated_bwd(
                _nkb,
                _nkr,
                ctx[_x],
                ctx[_z],
                ctx[_w],
                ctx[_dy],
                dx=(ctx[_dx] if _dx is not None else None),
                dz=(ctx[_dz] if _dz is not None else None),
                dw_part=(ctx[_dwp] if _dwp is not None else None),
                dw=(ctx[_dw] if _dw is not None else None),
                m=_m,
                d=_d,
                gx=_gx,
                eps=_eps,
                pdl=_pdl,
            )

        bwd_fn = _brng

    return fwd_fn, bwd_fn, meta["saved"], [], extra_bwd_writes


LOWER_HF2026_DISPATCH: dict[str, Any] = {
    "rms_norm_gated": _lower_rms_norm_gated,
    "geglu": _lower_geglu,
    "geglu_packed": _lower_geglu_packed,
}


__all__ = [
    "LOWER_HF2026_DISPATCH",
    "_can_use_fast_geglu_fwd_mx8",
    "_can_use_fast_geglu_packed_fwd_mx8",
    "_can_use_fast_gelu_tanh_fwd_mx8",
    "_can_use_fast_layernorm_bwd",
    "_can_use_fast_layernorm_fwd",
    "_can_use_fast_layernorm_fwd_mx8",
    "_can_use_fast_rmsnorm_bwd",
    "_can_use_fast_rmsnorm_fwd",
    "_can_use_fast_rmsnorm_fwd_mx8",
    "_can_use_fast_swiglu_fwd_mx8",
    "_can_use_fast_swiglu_packed_fwd_mx8",
    "_lower_add_layer_norm",
    "_lower_add_rms_norm",
    "_lower_geglu",
    "_lower_geglu_packed",
    "_lower_layer_norm",
    "_lower_rms_norm",
    "_lower_rms_norm_gated",
    "_lower_swiglu",
    "_lower_swiglu_packed",
    "_lower_unary",
]
