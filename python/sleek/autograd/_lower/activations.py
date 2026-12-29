# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""GPU lowering handlers for activation ops (unary, GELU-tanh, SwiGLU, GeGLU + fused Row-MX8)."""
from __future__ import annotations

import math
from typing import Any

from ...ptx import resolve_target
from .._gpu_kernels import (
    _make_swiglu_bwd,
    _make_swiglu_fwd,
    _make_unary_bwd,
    _make_unary_fwd,
    _to_2d,
)
from .._kernels._gated_act import (
    compile_geglu_bwd_cubin,
    compile_geglu_fwd_cubin,
    compile_geglu_fwd_mx8,
    compile_geglu_packed_bwd_cubin,
    compile_geglu_packed_fwd_cubin,
    compile_geglu_packed_fwd_mx8,
    compile_swiglu_fwd_mx8,
    compile_swiglu_packed_bwd_cubin,
    compile_swiglu_packed_fwd_cubin,
    compile_swiglu_packed_fwd_mx8,
    get_geglu_bwd_kernel,
    get_geglu_fwd_kernel,
    get_geglu_fwd_mx8,
    get_geglu_packed_bwd_kernel,
    get_geglu_packed_fwd_kernel,
    get_geglu_packed_fwd_mx8,
    get_swiglu_fwd_mx8,
    get_swiglu_packed_bwd_kernel,
    get_swiglu_packed_fwd_kernel,
    get_swiglu_packed_fwd_mx8,
    launch_geglu_bwd,
    launch_geglu_fwd,
    launch_geglu_fwd_mx8,
    launch_geglu_packed_bwd,
    launch_geglu_packed_fwd,
    launch_geglu_packed_fwd_mx8,
    launch_swiglu_fwd_mx8,
    launch_swiglu_packed_bwd,
    launch_swiglu_packed_fwd,
    launch_swiglu_packed_fwd_mx8,
)
from .._kernels._gelu import (
    compile_gelu_tanh_bwd_cubin,
    compile_gelu_tanh_fwd_cubin,
    compile_gelu_tanh_fwd_mx8_cubin,
    get_gelu_tanh_bwd_kernel,
    get_gelu_tanh_fwd_kernel,
    get_gelu_tanh_fwd_mx8_kernel,
    launch_gelu_tanh_bwd,
    launch_gelu_tanh_fwd,
    launch_gelu_tanh_fwd_mx8,
)
from ._common import _GpuLowerState, _plan_noop

_ACT_VALID_DTS = ("bfloat16", "float16", "float32")


def _can_use_fast_gelu_tanh_fwd_mx8(sx, so) -> bool:
    """Return True iff fused ``gelu(approximate='tanh') -> BF16 + Row-MX8`` PTX kernel applies (arbitrary ``D >= 32``)."""
    if len(sx.shape) != 2 or len(so.shape) != 2:
        return False
    m, d = int(sx.shape[0]), int(sx.shape[1])
    return m >= 1 and d >= 32 and (d % 32) == 0 and sx.dtype == "bfloat16" and so.dtype == "bfloat16"


def _can_use_fast_swiglu_fwd_mx8(sg_sp, su_sp, so_sp) -> bool:
    """Return True iff fused ``swiglu(gate, up) -> BF16 + Row-MX8`` PTX kernel applies (arbitrary ``D >= 32``)."""
    if len(sg_sp.shape) != 2 or len(su_sp.shape) != 2 or len(so_sp.shape) != 2:
        return False
    if sg_sp.shape != su_sp.shape or sg_sp.shape != so_sp.shape:
        return False
    m, d = int(sg_sp.shape[0]), int(sg_sp.shape[1])
    return (
        m >= 1
        and d >= 32
        and (d % 32) == 0
        and sg_sp.dtype == "bfloat16"
        and su_sp.dtype == "bfloat16"
        and so_sp.dtype == "bfloat16"
    )


def _can_use_fast_swiglu_packed_fwd_mx8(sgu_sp, so_sp) -> bool:
    """Return True iff fused ``swiglu_packed(gate_up) -> BF16 + Row-MX8`` PTX kernel applies (arbitrary ``D >= 32``)."""
    if len(sgu_sp.shape) != 2 or len(so_sp.shape) != 2:
        return False
    m, two_d = int(sgu_sp.shape[0]), int(sgu_sp.shape[1])
    om, d = int(so_sp.shape[0]), int(so_sp.shape[1])
    return (
        m >= 1
        and m == om
        and two_d == 2 * d
        and d >= 32
        and (d % 32) == 0
        and sgu_sp.dtype == "bfloat16"
        and so_sp.dtype == "bfloat16"
    )


def _can_use_fast_geglu_fwd_mx8(sg_sp, su_sp, so_sp) -> bool:
    """Return True iff fused ``geglu(gate, up) -> BF16 + Row-MX8`` PTX kernel applies (arbitrary ``D >= 32``)."""
    return _can_use_fast_swiglu_fwd_mx8(sg_sp, su_sp, so_sp)


def _can_use_fast_geglu_packed_fwd_mx8(sgu_sp, so_sp) -> bool:
    """Return True iff fused ``geglu_packed(gate_up) -> BF16 + Row-MX8`` PTX kernel applies (arbitrary ``D >= 32``)."""
    return _can_use_fast_swiglu_packed_fwd_mx8(sgu_sp, so_sp)


def _lower_unary(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    kind = meta["kind"]
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    attrs = meta.get("attrs") or {}
    sx, so = st.sg.specs[ins[0]], st.sg.specs[outs[0]]
    rows = int(math.prod(so.shape[:-1])) if len(so.shape) > 1 else 1
    cols = int(so.shape[-1])
    numel = rows * cols
    fac = float(attrs.get("factor", 1.0))
    has_fwd = phase_mode != "bwd_only"
    has_bwd = bool(bwd_outs)

    extra_fwd_writes: list[str] = []
    is_gelu_tanh = kind == "gelu" and str(attrs.get("approximate", "tanh")) == "tanh"
    mx8_out = st.gelu_mx8_outputs.get(bname) if (is_gelu_tanh and has_fwd) else None
    if mx8_out is not None:
        extra_fwd_writes.extend([mx8_out[0], mx8_out[1]])

    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], extra_fwd_writes, []

    use_pdl = bool(st.enable_pdl)
    if is_gelu_tanh:
        fwd_fn = None
        if has_fwd:
            if mx8_out is not None:
                qr_n, sr_n = mx8_out
                tgt = str(resolve_target(st.cache.target))
                if st.enqueue_ptx_task(
                    ("gelu_tanh_fwd_mx8", tgt, cols, use_pdl, st.cache.allow_spill),
                    lambda _t=tgt, _c=cols, _p=use_pdl, _sp=st.cache.allow_spill: compile_gelu_tanh_fwd_mx8_cubin(
                        _t, _c, pdl=_p, allow_spill=_sp
                    ),
                ):
                    nk_gmx8 = None
                elif st.precompile_only:
                    compile_gelu_tanh_fwd_mx8_cubin(tgt, cols, pdl=use_pdl, allow_spill=st.cache.allow_spill)
                    nk_gmx8 = None
                else:
                    nk_gmx8 = get_gelu_tanh_fwd_mx8_kernel(
                        st.cache.target, cols, pdl=use_pdl, allow_spill=st.cache.allow_spill
                    )
                st.set_cache_entry(("gelu_tanh_fwd_mx8", cols, use_pdl), nk_gmx8)

                def _fu_mx8(
                    ctx,
                    _x=ins[0],
                    _y=outs[0],
                    _qr=qr_n,
                    _sr=sr_n,
                    _m=rows,
                    _d=cols,
                    _nk=nk_gmx8,
                    _pdl=use_pdl,
                ):
                    launch_gelu_tanh_fwd_mx8(
                        ctx[_x], ctx[_y], ctx[_qr], ctx[_sr], m=_m, d=_d, nk=_nk, pdl=_pdl
                    )

                fwd_fn = _fu_mx8
            elif sx.dtype in _ACT_VALID_DTS and so.dtype in _ACT_VALID_DTS:
                tgt = str(resolve_target(st.cache.target))
                if st.enqueue_ptx_task(
                    ("gelu_tanh_fwd", tgt, sx.dtype, so.dtype, st.cache.allow_spill),
                    lambda _t=tgt, _di=sx.dtype, _do=so.dtype, _sp=st.cache.allow_spill: compile_gelu_tanh_fwd_cubin(
                        _t, _di, _do, _sp
                    ),
                ):
                    nk_gf = None
                elif st.precompile_only:
                    compile_gelu_tanh_fwd_cubin(tgt, sx.dtype, so.dtype, st.cache.allow_spill)
                    nk_gf = None
                else:
                    nk_gf = get_gelu_tanh_fwd_kernel(st.cache.target, sx.dtype, so.dtype, st.cache.allow_spill)
                st.set_cache_entry(("gelu_tanh_fwd", sx.dtype, so.dtype), nk_gf)

                def _fu(ctx, _x=ins[0], _y=outs[0], _n=numel, _di=sx.dtype, _do=so.dtype, _nk=nk_gf, _pdl=use_pdl):
                    launch_gelu_tanh_fwd(_nk, ctx[_x], ctx[_y], numel=_n, dt_in=_di, dt_out=_do, pdl=_pdl)

                fwd_fn = _fu
            else:
                fk = _make_unary_fwd(st.cache, "gelu_tanh", sx.dtype, so.dtype, rows, cols, factor=fac, pdl=use_pdl)

                def _fu(ctx, _x=ins[0], _y=outs[0], _k=fk):
                    _k(x=_to_2d(ctx[_x]), y=_to_2d(ctx[_y]))

                fwd_fn = _fu

        bwd_fn = None
        if has_bwd:
            dy_n, dx_n = bwd_ins[0], bwd_outs[0]
            dt_dy, dt_dx = st.sg.specs[dy_n].dtype, st.sg.specs[dx_n].dtype
            if sx.dtype in _ACT_VALID_DTS and dt_dy in _ACT_VALID_DTS and dt_dx in _ACT_VALID_DTS:
                tgt = str(resolve_target(st.cache.target))
                if st.enqueue_ptx_task(
                    ("gelu_tanh_bwd", tgt, sx.dtype, dt_dy, dt_dx, st.cache.allow_spill),
                    lambda _t=tgt, _dx=sx.dtype, _ddy=dt_dy, _ddx=dt_dx, _sp=st.cache.allow_spill: (
                        compile_gelu_tanh_bwd_cubin(_t, _dx, _ddy, _ddx, _sp)
                    ),
                ):
                    nk_gb = None
                elif st.precompile_only:
                    compile_gelu_tanh_bwd_cubin(tgt, sx.dtype, dt_dy, dt_dx, st.cache.allow_spill)
                    nk_gb = None
                else:
                    nk_gb = get_gelu_tanh_bwd_kernel(st.cache.target, sx.dtype, dt_dy, dt_dx, st.cache.allow_spill)
                st.set_cache_entry(("gelu_tanh_bwd", sx.dtype, dt_dy, dt_dx), nk_gb)

                def _bu(
                    ctx,
                    _x=ins[0],
                    _dy=dy_n,
                    _dx=dx_n,
                    _n=numel,
                    _dx_t=sx.dtype,
                    _ddy=dt_dy,
                    _ddx=dt_dx,
                    _nk=nk_gb,
                    _pdl=use_pdl,
                ):
                    launch_gelu_tanh_bwd(
                        _nk, ctx[_x], ctx[_dy], ctx[_dx], numel=_n, dt_x=_dx_t, dt_dy=_ddy, dt_dx=_ddx, pdl=_pdl
                    )
            else:
                bk = _make_unary_bwd(
                    st.cache, "gelu_tanh", sx.dtype, dt_dy, dt_dx, rows, cols, factor=fac, pdl=use_pdl
                )

                def _bu(ctx, _x=ins[0], _dy=dy_n, _dx=dx_n, _k=bk):
                    _k(x=_to_2d(ctx[_x]), dy=_to_2d(ctx[_dy]), dx=_to_2d(ctx[_dx]))

            bwd_fn = _bu
        return fwd_fn, bwd_fn, meta["saved"], extra_fwd_writes, []

    fwd_fn = None
    if has_fwd:
        fk = _make_unary_fwd(st.cache, kind, sx.dtype, so.dtype, rows, cols, factor=fac, pdl=use_pdl)

        def _fu(ctx, _x=ins[0], _y=outs[0], _k=fk):
            _k(x=_to_2d(ctx[_x]), y=_to_2d(ctx[_y]))

        fwd_fn = _fu

    bwd_fn = None
    if has_bwd:
        dy_n, dx_n = bwd_ins[0], bwd_outs[0]
        if kind == "scale":
            bk = _make_unary_fwd(
                st.cache, "scale", st.sg.specs[dy_n].dtype, st.sg.specs[dx_n].dtype, rows, cols, factor=fac, pdl=use_pdl
            )

            def _bu_sc(ctx, _dy=dy_n, _dx=dx_n, _k=bk):
                _k(x=_to_2d(ctx[_dy]), y=_to_2d(ctx[_dx]))

            bwd_fn = _bu_sc
        else:
            bk = _make_unary_bwd(
                st.cache, kind, sx.dtype, st.sg.specs[dy_n].dtype, st.sg.specs[dx_n].dtype, rows, cols, factor=fac, pdl=use_pdl
            )

            def _bu(ctx, _x=ins[0], _dy=dy_n, _dx=dx_n, _k=bk):
                _k(x=_to_2d(ctx[_x]), dy=_to_2d(ctx[_dy]), dx=_to_2d(ctx[_dx]))

            bwd_fn = _bu
    return fwd_fn, bwd_fn, meta["saved"], [], []


def _lower_swiglu(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    sg_sp, su_sp, so_sp = st.sg.specs[ins[0]], st.sg.specs[ins[1]], st.sg.specs[outs[0]]
    rows = int(math.prod(so_sp.shape[:-1])) if len(so_sp.shape) > 1 else 1
    cols = int(so_sp.shape[-1])
    has_fwd = phase_mode != "bwd_only"
    has_bwd = bool(bwd_outs)

    extra_fwd_writes: list[str] = []
    mx8_out = st.swiglu_mx8_outputs.get(bname) if has_fwd else None
    if mx8_out is not None:
        extra_fwd_writes.extend([mx8_out[0], mx8_out[1]])

    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], extra_fwd_writes, []

    use_pdl = bool(st.enable_pdl)
    fwd_fn = None
    if has_fwd:
        if mx8_out is not None:
            qr_n, sr_n = mx8_out
            tgt = str(resolve_target(st.cache.target))
            if st.enqueue_ptx_task(
                ("swiglu_fwd_mx8", tgt, cols, use_pdl, st.cache.allow_spill),
                lambda _t=tgt, _c=cols, _p=use_pdl, _sp=st.cache.allow_spill: compile_swiglu_fwd_mx8(
                    _t, _c, pdl=_p, allow_spill=_sp
                ),
            ):
                nk_swmx8 = None
            elif st.precompile_only:
                compile_swiglu_fwd_mx8(tgt, cols, pdl=use_pdl, allow_spill=st.cache.allow_spill)
                nk_swmx8 = None
            else:
                nk_swmx8 = get_swiglu_fwd_mx8(
                    st.cache.target, cols, pdl=use_pdl, allow_spill=st.cache.allow_spill
                )
            st.set_cache_entry(("swiglu_fwd_mx8", cols, use_pdl), nk_swmx8)

            def _fsw_mx8(
                ctx,
                _g=ins[0],
                _u=ins[1],
                _y=outs[0],
                _qr=qr_n,
                _sr=sr_n,
                _m=rows,
                _d=cols,
                _nk=nk_swmx8,
                _pdl=use_pdl,
            ):
                launch_swiglu_fwd_mx8(
                    ctx[_g], ctx[_u], ctx[_y], ctx[_qr], ctx[_sr], m=_m, d=_d, nk=_nk, pdl=_pdl
                )

            fwd_fn = _fsw_mx8
        else:
            fk = _make_swiglu_fwd(st.cache, sg_sp.dtype, su_sp.dtype, so_sp.dtype, rows, cols, pdl=use_pdl)

            def _fsw(ctx, _g=ins[0], _u=ins[1], _y=outs[0], _k=fk):
                _k(gate=_to_2d(ctx[_g]), up=_to_2d(ctx[_u]), y=_to_2d(ctx[_y]))

            fwd_fn = _fsw

    bwd_fn = None
    if has_bwd:
        dy_n = bwd_ins[0]
        dg_n, du_n = bwd_targets[0], bwd_targets[1]
        if dg_n is None or du_n is None:
            raise NotImplementedError("GPU swiglu backward requires both gate and up gradients")
        bk = _make_swiglu_bwd(
            st.cache,
            sg_sp.dtype,
            su_sp.dtype,
            st.sg.specs[dy_n].dtype,
            st.sg.specs[dg_n].dtype,
            st.sg.specs[du_n].dtype,
            rows,
            cols,
            pdl=use_pdl,
        )

        def _bsw(ctx, _g=ins[0], _u=ins[1], _dy=dy_n, _dg=dg_n, _du=du_n, _k=bk):
            _k(gate=_to_2d(ctx[_g]), up=_to_2d(ctx[_u]), dy=_to_2d(ctx[_dy]), dg=_to_2d(ctx[_dg]), du=_to_2d(ctx[_du]))

        bwd_fn = _bsw
    return fwd_fn, bwd_fn, meta["saved"], extra_fwd_writes, []


def _lower_gated_act_packed(
    st: _GpuLowerState,
    meta: dict[str, Any],
    *,
    prefix: str,
    mx8_attr: str,
    compile_mx8_fn: Any,
    get_mx8_fn: Any,
    launch_mx8_fn: Any,
    compile_fwd_fn: Any,
    get_fwd_fn: Any,
    launch_fwd_fn: Any,
    compile_bwd_fn: Any,
    get_bwd_fn: Any,
    launch_bwd_fn: Any,
    plan_only: bool = False,
):
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    sgu_sp, so_sp = st.sg.specs[ins[0]], st.sg.specs[outs[0]]
    rows = int(math.prod(so_sp.shape[:-1])) if len(so_sp.shape) > 1 else 1
    cols = int(so_sp.shape[-1])
    has_fwd = phase_mode != "bwd_only"
    dgu_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else (bwd_outs[0] if bwd_outs else None)
    has_bwd = bool(bwd_outs and dgu_n is not None)

    extra_fwd_writes: list[str] = []
    mx8_map = getattr(st, mx8_attr, {})
    mx8_out = mx8_map.get(bname) if has_fwd else None
    if mx8_out is not None:
        extra_fwd_writes.extend([mx8_out[0], mx8_out[1]])

    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], extra_fwd_writes, []

    use_pdl = bool(st.enable_pdl)
    tgt = str(resolve_target(st.cache.target))

    fwd_fn = None
    if has_fwd:
        if mx8_out is not None:
            qr_n, sr_n = mx8_out
            key_mx8 = f"{prefix}_packed_fwd_mx8"
            if st.enqueue_ptx_task(
                (key_mx8, tgt, cols, use_pdl, st.cache.allow_spill),
                lambda _t=tgt, _c=cols, _p=use_pdl, _sp=st.cache.allow_spill, _fn=compile_mx8_fn: _fn(
                    _t, _c, pdl=_p, allow_spill=_sp
                ),
            ):
                nk_mx8 = None
            elif st.precompile_only:
                compile_mx8_fn(tgt, cols, pdl=use_pdl, allow_spill=st.cache.allow_spill)
                nk_mx8 = None
            else:
                nk_mx8 = get_mx8_fn(st.cache.target, cols, pdl=use_pdl, allow_spill=st.cache.allow_spill)
            st.set_cache_entry((key_mx8, cols, use_pdl), nk_mx8)

            def _fp_mx8(
                ctx,
                _gu=ins[0],
                _y=outs[0],
                _qr=qr_n,
                _sr=sr_n,
                _m=rows,
                _d=cols,
                _nk=nk_mx8,
                _pdl=use_pdl,
                _lfn=launch_mx8_fn,
            ):
                _lfn(ctx[_gu], ctx[_y], ctx[_qr], ctx[_sr], m=_m, d=_d, nk=_nk, pdl=_pdl)

            fwd_fn = _fp_mx8
        else:
            if sgu_sp.dtype not in _ACT_VALID_DTS or so_sp.dtype not in _ACT_VALID_DTS:
                raise TypeError(
                    f"GPU {prefix}_packed forward expects bfloat16/float16/float32, got {sgu_sp.dtype!r} -> {so_sp.dtype!r}"
                )
            key_fwd = f"{prefix}_packed_fwd"
            if st.enqueue_ptx_task(
                (key_fwd, tgt, sgu_sp.dtype, so_sp.dtype, use_pdl, st.cache.allow_spill),
                lambda _t=tgt, _di=sgu_sp.dtype, _do=so_sp.dtype, _p=use_pdl, _sp=st.cache.allow_spill, _fn=compile_fwd_fn: (
                    _fn(_t, _di, _do, pdl=_p, allow_spill=_sp)
                ),
            ):
                nk_f = None
            elif st.precompile_only:
                compile_fwd_fn(tgt, sgu_sp.dtype, so_sp.dtype, pdl=use_pdl, allow_spill=st.cache.allow_spill)
                nk_f = None
            else:
                nk_f = get_fwd_fn(
                    st.cache.target, sgu_sp.dtype, so_sp.dtype, pdl=use_pdl, allow_spill=st.cache.allow_spill
                )
            st.set_cache_entry((key_fwd, sgu_sp.dtype, so_sp.dtype, use_pdl), nk_f)

            def _fp(
                ctx,
                _gu=ins[0],
                _y=outs[0],
                _m=rows,
                _d=cols,
                _di=sgu_sp.dtype,
                _do=so_sp.dtype,
                _nk=nk_f,
                _pdl=use_pdl,
                _lfn=launch_fwd_fn,
            ):
                _lfn(_nk, ctx[_gu], ctx[_y], m=_m, d=_d, dt_in=_di, dt_out=_do, pdl=_pdl)

            fwd_fn = _fp

    bwd_fn = None
    if has_bwd:
        assert dgu_n is not None
        dy_n = bwd_ins[0]
        dt_dy = st.sg.specs[dy_n].dtype
        dt_dx = st.sg.specs[dgu_n].dtype
        if sgu_sp.dtype not in _ACT_VALID_DTS or dt_dy not in _ACT_VALID_DTS or dt_dx not in _ACT_VALID_DTS:
            raise TypeError(
                f"GPU {prefix}_packed backward expects bfloat16/float16/float32, got {(sgu_sp.dtype, dt_dy, dt_dx)!r}"
            )
        key_bwd = f"{prefix}_packed_bwd"
        if st.enqueue_ptx_task(
            (key_bwd, tgt, sgu_sp.dtype, dt_dy, dt_dx, use_pdl, st.cache.allow_spill),
            lambda _t=tgt, _di=sgu_sp.dtype, _ddy=dt_dy, _ddx=dt_dx, _p=use_pdl, _sp=st.cache.allow_spill, _fn=compile_bwd_fn: (
                _fn(_t, _di, _ddy, _ddx, pdl=_p, allow_spill=_sp)
            ),
        ):
            nk_b = None
        elif st.precompile_only:
            compile_bwd_fn(tgt, sgu_sp.dtype, dt_dy, dt_dx, pdl=use_pdl, allow_spill=st.cache.allow_spill)
            nk_b = None
        else:
            nk_b = get_bwd_fn(
                st.cache.target, sgu_sp.dtype, dt_dy, dt_dx, pdl=use_pdl, allow_spill=st.cache.allow_spill
            )
        st.set_cache_entry((key_bwd, sgu_sp.dtype, dt_dy, dt_dx, use_pdl), nk_b)

        def _bp(
            ctx,
            _gu=ins[0],
            _dy=dy_n,
            _dgu=dgu_n,
            _m=rows,
            _d=cols,
            _di=sgu_sp.dtype,
            _ddy=dt_dy,
            _ddx=dt_dx,
            _nk=nk_b,
            _pdl=use_pdl,
            _lfn=launch_bwd_fn,
        ):
            _lfn(_nk, ctx[_gu], ctx[_dy], ctx[_dgu], m=_m, d=_d, dt_in=_di, dt_dy=_ddy, dt_dx=_ddx, pdl=_pdl)

        bwd_fn = _bp

    return fwd_fn, bwd_fn, meta["saved"], extra_fwd_writes, []


def _lower_swiglu_packed(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    return _lower_gated_act_packed(
        st,
        meta,
        prefix="swiglu",
        mx8_attr="swiglu_mx8_outputs",
        compile_mx8_fn=compile_swiglu_packed_fwd_mx8,
        get_mx8_fn=get_swiglu_packed_fwd_mx8,
        launch_mx8_fn=launch_swiglu_packed_fwd_mx8,
        compile_fwd_fn=compile_swiglu_packed_fwd_cubin,
        get_fwd_fn=get_swiglu_packed_fwd_kernel,
        launch_fwd_fn=launch_swiglu_packed_fwd,
        compile_bwd_fn=compile_swiglu_packed_bwd_cubin,
        get_bwd_fn=get_swiglu_packed_bwd_kernel,
        launch_bwd_fn=launch_swiglu_packed_bwd,
        plan_only=plan_only,
    )


def _lower_geglu(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    sg_sp, su_sp, so_sp = st.sg.specs[ins[0]], st.sg.specs[ins[1]], st.sg.specs[outs[0]]
    rows = int(math.prod(so_sp.shape[:-1])) if len(so_sp.shape) > 1 else 1
    cols = int(so_sp.shape[-1])
    numel = rows * cols
    has_fwd = phase_mode != "bwd_only"
    dg_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    du_n = bwd_targets[1] if (bwd_outs and len(bwd_targets) > 1) else None
    has_bwd = bool(bwd_outs and (dg_n is not None or du_n is not None))

    extra_fwd_writes: list[str] = []
    geglu_mx8_map = getattr(st, "geglu_mx8_outputs", {})
    mx8_out = geglu_mx8_map.get(bname) if has_fwd else None
    if mx8_out is not None:
        extra_fwd_writes.extend([mx8_out[0], mx8_out[1]])

    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], extra_fwd_writes, []

    use_pdl = bool(st.enable_pdl)
    tgt = str(resolve_target(st.cache.target))

    fwd_fn = None
    if has_fwd:
        if mx8_out is not None:
            qr_n, sr_n = mx8_out
            if st.enqueue_ptx_task(
                ("geglu_fwd_mx8", tgt, cols, use_pdl, st.cache.allow_spill),
                lambda _t=tgt, _c=cols, _p=use_pdl, _sp=st.cache.allow_spill: compile_geglu_fwd_mx8(
                    _t, _c, pdl=_p, allow_spill=_sp
                ),
            ):
                nk_gemx8 = None
            elif st.precompile_only:
                compile_geglu_fwd_mx8(tgt, cols, pdl=use_pdl, allow_spill=st.cache.allow_spill)
                nk_gemx8 = None
            else:
                nk_gemx8 = get_geglu_fwd_mx8(st.cache.target, cols, pdl=use_pdl, allow_spill=st.cache.allow_spill)
            st.set_cache_entry(("geglu_fwd_mx8", cols, use_pdl), nk_gemx8)

            def _fge_mx8(
                ctx,
                _g=ins[0],
                _u=ins[1],
                _y=outs[0],
                _qr=qr_n,
                _sr=sr_n,
                _m=rows,
                _d=cols,
                _nk=nk_gemx8,
                _pdl=use_pdl,
            ):
                launch_geglu_fwd_mx8(ctx[_g], ctx[_u], ctx[_y], ctx[_qr], ctx[_sr], m=_m, d=_d, nk=_nk, pdl=_pdl)

            fwd_fn = _fge_mx8
        else:
            if sg_sp.dtype not in _ACT_VALID_DTS or su_sp.dtype != sg_sp.dtype or so_sp.dtype not in _ACT_VALID_DTS:
                raise TypeError(
                    "GPU geglu forward expects bfloat16/float16/float32 with matching gate/up dtypes, "
                    f"got {(sg_sp.dtype, su_sp.dtype, so_sp.dtype)!r}"
                )
            if st.enqueue_ptx_task(
                ("geglu_fwd", tgt, sg_sp.dtype, so_sp.dtype, use_pdl, st.cache.allow_spill),
                lambda _t=tgt, _di=sg_sp.dtype, _do=so_sp.dtype, _p=use_pdl, _sp=st.cache.allow_spill: (
                    compile_geglu_fwd_cubin(_t, _di, _di, _do, pdl=_p, allow_spill=_sp)
                ),
            ):
                nk_gef = None
            elif st.precompile_only:
                compile_geglu_fwd_cubin(
                    tgt, sg_sp.dtype, su_sp.dtype, so_sp.dtype, pdl=use_pdl, allow_spill=st.cache.allow_spill
                )
                nk_gef = None
            else:
                nk_gef = get_geglu_fwd_kernel(
                    st.cache.target, sg_sp.dtype, su_sp.dtype, so_sp.dtype, pdl=use_pdl, allow_spill=st.cache.allow_spill
                )
            st.set_cache_entry(("geglu_fwd", sg_sp.dtype, so_sp.dtype, use_pdl), nk_gef)

            def _fge(
                ctx,
                _g=ins[0],
                _u=ins[1],
                _y=outs[0],
                _n=numel,
                _di=sg_sp.dtype,
                _do=so_sp.dtype,
                _nk=nk_gef,
                _pdl=use_pdl,
            ):
                launch_geglu_fwd(_nk, ctx[_g], ctx[_u], ctx[_y], numel=_n, dt_g=_di, dt_u=_di, dt_out=_do, pdl=_pdl)

            fwd_fn = _fge

    bwd_fn = None
    if has_bwd:
        dy_n = bwd_ins[0]
        dt_dy = st.sg.specs[dy_n].dtype
        dt_dg = st.sg.specs[dg_n].dtype if dg_n is not None else sg_sp.dtype
        dt_du = st.sg.specs[du_n].dtype if du_n is not None else su_sp.dtype
        if (
            sg_sp.dtype not in _ACT_VALID_DTS
            or su_sp.dtype != sg_sp.dtype
            or dt_dy not in _ACT_VALID_DTS
            or dt_dg not in _ACT_VALID_DTS
            or dt_du not in _ACT_VALID_DTS
        ):
            raise TypeError(
                f"GPU geglu backward expects bfloat16/float16/float32, got {(sg_sp.dtype, su_sp.dtype, dt_dy, dt_dg, dt_du)!r}"
            )
        need_dg = dg_n is not None
        need_du = du_n is not None
        if st.enqueue_ptx_task(
            ("geglu_bwd", tgt, sg_sp.dtype, dt_dy, dt_dg, dt_du, need_dg, need_du, use_pdl, st.cache.allow_spill),
            lambda _t=tgt, _di=sg_sp.dtype, _ddy=dt_dy, _ddg=dt_dg, _ddu=dt_du, _ndg=need_dg, _ndu=need_du, _p=use_pdl, _sp=st.cache.allow_spill: (
                compile_geglu_bwd_cubin(
                    _t, _di, _di, _ddy, _ddg, _ddu, need_dg=_ndg, need_du=_ndu, pdl=_p, allow_spill=_sp
                )
            ),
        ):
            nk_geb = None
        elif st.precompile_only:
            compile_geglu_bwd_cubin(
                tgt,
                sg_sp.dtype,
                su_sp.dtype,
                dt_dy,
                dt_dg,
                dt_du,
                need_dg=need_dg,
                need_du=need_du,
                pdl=use_pdl,
                allow_spill=st.cache.allow_spill,
            )
            nk_geb = None
        else:
            nk_geb = get_geglu_bwd_kernel(
                st.cache.target,
                sg_sp.dtype,
                su_sp.dtype,
                dt_dy,
                dt_dg,
                dt_du,
                need_dg=need_dg,
                need_du=need_du,
                pdl=use_pdl,
                allow_spill=st.cache.allow_spill,
            )
        st.set_cache_entry(("geglu_bwd", sg_sp.dtype, dt_dy, dt_dg, dt_du, need_dg, need_du, use_pdl), nk_geb)

        def _bge(
            ctx,
            _g=ins[0],
            _u=ins[1],
            _dy=dy_n,
            _dg=dg_n,
            _du=du_n,
            _n=numel,
            _di=sg_sp.dtype,
            _ddy=dt_dy,
            _ddg=dt_dg,
            _ddu=dt_du,
            _nk=nk_geb,
            _pdl=use_pdl,
        ):
            launch_geglu_bwd(
                _nk,
                ctx[_g],
                ctx[_u],
                ctx[_dy],
                dg=(ctx[_dg] if _dg is not None else None),
                du=(ctx[_du] if _du is not None else None),
                numel=_n,
                dt_g=_di,
                dt_u=_di,
                dt_dy=_ddy,
                dt_dg=_ddg,
                dt_du=_ddu,
                pdl=_pdl,
            )

        bwd_fn = _bge

    return fwd_fn, bwd_fn, meta["saved"], extra_fwd_writes, []


def _lower_geglu_packed(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    return _lower_gated_act_packed(
        st,
        meta,
        prefix="geglu",
        mx8_attr="geglu_mx8_outputs",
        compile_mx8_fn=compile_geglu_packed_fwd_mx8,
        get_mx8_fn=get_geglu_packed_fwd_mx8,
        launch_mx8_fn=launch_geglu_packed_fwd_mx8,
        compile_fwd_fn=compile_geglu_packed_fwd_cubin,
        get_fwd_fn=get_geglu_packed_fwd_kernel,
        launch_fwd_fn=launch_geglu_packed_fwd,
        compile_bwd_fn=compile_geglu_packed_bwd_cubin,
        get_bwd_fn=get_geglu_packed_bwd_kernel,
        launch_bwd_fn=launch_geglu_packed_bwd,
        plan_only=plan_only,
    )


__all__ = [
    "_can_use_fast_geglu_fwd_mx8",
    "_can_use_fast_geglu_packed_fwd_mx8",
    "_can_use_fast_gelu_tanh_fwd_mx8",
    "_can_use_fast_swiglu_fwd_mx8",
    "_can_use_fast_swiglu_packed_fwd_mx8",
    "_lower_geglu",
    "_lower_geglu_packed",
    "_lower_swiglu",
    "_lower_swiglu_packed",
    "_lower_unary",
]
