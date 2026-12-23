# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Per-operator GPU lowering handlers for ``sleek.autograd`` (dispatched from ``_gpu.py``)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .._compile import compile as _sleek_compile
from ..dsl._core.graph.slabs import StepGraph
from ..ptx import (
    compile_ptx_to_cubin,
    emit_cta_reduce_sum_256,
    emit_ld_elem,
    emit_st_elem,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)
from ._fast_norms import (
    FAST_NORM_MAX_CTAS,
    compile_partial_dw_reduce_cubin,
    compile_rmsnorm_bwd_fused_cubin,
    compile_xent_bwd_vec4_cubin,
    get_fast_rmsnorm_bwd_kernels,
    get_fast_xent_bwd_vec4_kernel,
    launch_fast_rmsnorm_bwd,
    launch_fast_xent_bwd_vec4,
    norm_bwd_v4_chunks,
)
from ._gpu_kernels import (
    _KernelCache,
    _make_add_rmsnorm_bwd_fused,
    _make_add_rmsnorm_fwd,
    _make_bf16_gemm,
    _make_broadcast_scalar,
    _make_cast_2d,
    _make_colsum_2d,
    _make_div_bwd_db,
    _make_embed_bwd,
    _make_embed_fwd,
    _make_layernorm_bwd_row,
    _make_layernorm_fwd,
    _make_map_binary,
    _make_mse_bwd,
    _make_mse_fwd_row,
    _make_rmsnorm_dx,
    _make_rmsnorm_fwd,
    _make_rope_kernel,
    _make_softmax_bwd,
    _make_softmax_fwd,
    _make_sum_row_1d,
    _make_swiglu_bwd,
    _make_swiglu_fwd,
    _make_unary_bwd,
    _make_unary_fwd,
    _make_xent_bwd,
    _make_xent_fwd,
    _to_2d,
)


def _orig_name(tname: str) -> str:
    idx = tname.find("__rc")
    return tname[:idx] if idx >= 0 else tname


@dataclass
class _GpuLowerState:
    """Shared lowering state across operators in one ``compile_step_gpu`` pass."""

    sg: StepGraph
    cache: _KernelCache
    device: str
    precompile_only: bool
    scratch_casts: dict[str, str] = field(default_factory=dict)
    dgrow_scratches: dict[str, str] = field(default_factory=dict)
    dwpart_scratches: dict[str, str] = field(default_factory=dict)
    colsum_part_scratches: dict[str, str] = field(default_factory=dict)
    sum_col_scratches: dict[str, str] = field(default_factory=dict)
    xent_row_scratches: dict[str, str] = field(default_factory=dict)
    xent_lse_scratches: dict[str, str] = field(default_factory=dict)
    rms_rstd_scratches: dict[str, str] = field(default_factory=dict)
    ln_stats_scratches: dict[str, tuple[str, str]] = field(default_factory=dict)
    attn_scratches: dict[str, dict[str, str]] = field(default_factory=dict)

    def ensure_bf16_scratch(self, src_name: str) -> str:
        if src_name in self.scratch_casts:
            return self.scratch_casts[src_name]
        sp = self.sg.specs[src_name]
        sname = f"_bf16_{src_name}"
        self.sg.declare(sname, sp.shape, "bfloat16", persistent=False)
        self.scratch_casts[src_name] = sname
        return sname


def _can_use_fast_rmsnorm_bwd(sg: StepGraph, meta: dict[str, Any], has_rstd: bool) -> bool:
    """Return True iff the vectorized 4-wide single-pass ``_fast_norms`` backward PTX kernel applies."""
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
        if dx_n is None or dw_n is None:
            return False
        m, d = int(sx.shape[0]), int(sx.shape[1])
        dt_g = sg.specs[dy_n].dtype
        return (
            m >= 1
            and d <= 4096
            and (d % 4) == 0
            and sx.dtype == "bfloat16"
            and sw.dtype in ("bfloat16", "float32")
            and dt_g in ("bfloat16", "float32")
            and sg.specs[dx_n].dtype == dt_g
            and sg.specs[dw_n].dtype in ("bfloat16", "float32")
        )
    if kind == "add_rms_norm":
        sh, sw = sg.specs[outs[1]], sg.specs[ins[2]]
        dy_key = f"d_{_orig_name(outs[0])}"
        dh_key = f"d_{_orig_name(outs[1])}"
        dy_n = dy_key if dy_key in bwd_ins else None
        dh_in_n = dh_key if dh_key in bwd_ins else None
        dx_n = bwd_targets[0] if len(bwd_targets) > 0 else None
        dres_n = bwd_targets[1] if len(bwd_targets) > 1 else None
        dw_n = bwd_targets[2] if len(bwd_targets) > 2 else None
        if dy_n is None or dw_n is None or (dx_n is None and dres_n is None):
            return False
        m, d = int(sh.shape[0]), int(sh.shape[1])
        dt_g = sg.specs[dy_n].dtype
        if not (
            m >= 1
            and d <= 4096
            and (d % 4) == 0
            and sh.dtype == "bfloat16"
            and sw.dtype in ("bfloat16", "float32")
            and dt_g in ("bfloat16", "float32")
            and sg.specs[dw_n].dtype in ("bfloat16", "float32")
        ):
            return False
        if dh_in_n is not None and sg.specs[dh_in_n].dtype != dt_g:
            return False
        if dx_n is not None and sg.specs[dx_n].dtype != dt_g:
            return False
        if dres_n is not None and sg.specs[dres_n].dtype != dt_g:
            return False
        return True
    return False


def _lower_loss_seed(st: _GpuLowerState, meta: dict[str, Any]):
    attrs = meta["attrs"]
    seed_g = attrs["seed_grad"]
    unused = attrs["unused_grads"]

    def _seed_gpu(ctx, _sg=seed_g, _un=unused):
        ctx[_sg].fill_(1.0)
        for u in _un:
            ctx[u].fill_(0.0)

    return None, _seed_gpu, meta["saved"], [], []


def _lower_grad_accum(st: _GpuLowerState, meta: dict[str, Any]):
    bwd_ins = meta["bwd_inputs"]
    dst = meta["bwd_outputs"][0]
    sp = st.sg.specs[dst]
    rows = int(math.prod(sp.shape[:-1])) if len(sp.shape) > 1 else 1
    cols = int(sp.shape[-1])
    add_k = _make_map_binary(st.cache, "add", sp.dtype, sp.dtype, sp.dtype, rows, cols)

    def _acc_gpu(ctx, _pins=bwd_ins, _dst=dst, _k=add_k):
        _k(a=_to_2d(ctx[_pins[0]]), b=_to_2d(ctx[_pins[1]]), y=_to_2d(ctx[_dst]))
        for extra in _pins[2:]:
            _k(a=_to_2d(ctx[_dst]), b=_to_2d(ctx[extra]), y=_to_2d(ctx[_dst]))

    return None, _acc_gpu, meta["saved"], [], []


def _lower_binary(st: _GpuLowerState, meta: dict[str, Any]):
    kind = meta["kind"]
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    sa, sb, so = st.sg.specs[ins[0]], st.sg.specs[ins[1]], st.sg.specs[outs[0]]
    if sa.shape != sb.shape:
        raise NotImplementedError(f"GPU {kind}: broadcasted shapes {sa.shape} vs {sb.shape} not yet supported")
    rows = int(math.prod(so.shape[:-1])) if len(so.shape) > 1 else 1
    cols = int(so.shape[-1])
    fk = _make_map_binary(st.cache, kind, sa.dtype, sb.dtype, so.dtype, rows, cols)

    def _f2(ctx, _a=ins[0], _b=ins[1], _y=outs[0], _k=fk):
        _k(a=_to_2d(ctx[_a]), b=_to_2d(ctx[_b]), y=_to_2d(ctx[_y]))

    bwd_fn = None
    if bwd_outs:
        dy_n = bwd_ins[0]
        dy_dt = st.sg.specs[dy_n].dtype
        if kind == "add":
            c0 = _make_cast_2d(st.cache, dy_dt, st.sg.specs[bwd_targets[0]].dtype, rows, cols) if bwd_targets[0] else None
            c1 = _make_cast_2d(st.cache, dy_dt, st.sg.specs[bwd_targets[1]].dtype, rows, cols) if bwd_targets[1] else None

            def _b_add(ctx, _dy=dy_n, _t0=bwd_targets[0], _t1=bwd_targets[1], _c0=c0, _c1=c1):
                if _t0 is not None:
                    _c0(x=_to_2d(ctx[_dy]), y=_to_2d(ctx[_t0]))
                if _t1 is not None:
                    _c1(x=_to_2d(ctx[_dy]), y=_to_2d(ctx[_t1]))

            bwd_fn = _b_add
        elif kind == "sub":
            c0 = _make_cast_2d(st.cache, dy_dt, st.sg.specs[bwd_targets[0]].dtype, rows, cols) if bwd_targets[0] else None
            c1 = (
                _make_unary_fwd(st.cache, "scale", dy_dt, st.sg.specs[bwd_targets[1]].dtype, rows, cols, factor=-1.0)
                if bwd_targets[1]
                else None
            )

            def _b_sub(ctx, _dy=dy_n, _t0=bwd_targets[0], _t1=bwd_targets[1], _c0=c0, _c1=c1):
                if _t0 is not None:
                    _c0(x=_to_2d(ctx[_dy]), y=_to_2d(ctx[_t0]))
                if _t1 is not None:
                    _c1(x=_to_2d(ctx[_dy]), y=_to_2d(ctx[_t1]))

            bwd_fn = _b_sub
        elif kind == "mul":
            k0 = _make_map_binary(st.cache, "mul", dy_dt, sb.dtype, st.sg.specs[bwd_targets[0]].dtype, rows, cols) if bwd_targets[0] else None
            k1 = _make_map_binary(st.cache, "mul", dy_dt, sa.dtype, st.sg.specs[bwd_targets[1]].dtype, rows, cols) if bwd_targets[1] else None

            def _b_mul(ctx, _dy=dy_n, _a=ins[0], _b=ins[1], _t0=bwd_targets[0], _t1=bwd_targets[1], _k0=k0, _k1=k1):
                if _t0 is not None:
                    _k0(a=_to_2d(ctx[_dy]), b=_to_2d(ctx[_b]), y=_to_2d(ctx[_t0]))
                if _t1 is not None:
                    _k1(a=_to_2d(ctx[_dy]), b=_to_2d(ctx[_a]), y=_to_2d(ctx[_t1]))

            bwd_fn = _b_mul
        elif kind == "div":
            k0 = _make_map_binary(st.cache, "div", dy_dt, sb.dtype, st.sg.specs[bwd_targets[0]].dtype, rows, cols) if bwd_targets[0] else None
            k1 = (
                _make_div_bwd_db(st.cache, dy_dt, sa.dtype, sb.dtype, st.sg.specs[bwd_targets[1]].dtype, rows, cols)
                if bwd_targets[1]
                else None
            )

            def _b_div(ctx, _dy=dy_n, _a=ins[0], _b=ins[1], _t0=bwd_targets[0], _t1=bwd_targets[1], _k0=k0, _k1=k1):
                if _t0 is not None:
                    _k0(a=_to_2d(ctx[_dy]), b=_to_2d(ctx[_b]), y=_to_2d(ctx[_t0]))
                if _t1 is not None:
                    _k1(dy=_to_2d(ctx[_dy]), a=_to_2d(ctx[_a]), b=_to_2d(ctx[_b]), db=_to_2d(ctx[_t1]))

            bwd_fn = _b_div
        else:
            raise NotImplementedError(f"GPU backward for {kind!r} not yet wired")
    return _f2, bwd_fn, meta["saved"], [], []


def _lower_unary(st: _GpuLowerState, meta: dict[str, Any]):
    kind = meta["kind"]
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    sx, so = st.sg.specs[ins[0]], st.sg.specs[outs[0]]
    rows = int(math.prod(so.shape[:-1])) if len(so.shape) > 1 else 1
    cols = int(so.shape[-1])
    fac = float(meta["attrs"].get("factor", 1.0))
    fk = _make_unary_fwd(st.cache, kind, sx.dtype, so.dtype, rows, cols, factor=fac)

    def _fu(ctx, _x=ins[0], _y=outs[0], _k=fk):
        _k(x=_to_2d(ctx[_x]), y=_to_2d(ctx[_y]))

    bwd_fn = None
    if bwd_outs:
        dy_n, dx_n = bwd_ins[0], bwd_outs[0]
        if kind == "scale":
            bk = _make_unary_fwd(st.cache, "scale", st.sg.specs[dy_n].dtype, st.sg.specs[dx_n].dtype, rows, cols, factor=fac)

            def _bu_sc(ctx, _dy=dy_n, _dx=dx_n, _k=bk):
                _k(x=_to_2d(ctx[_dy]), y=_to_2d(ctx[_dx]))

            bwd_fn = _bu_sc
        else:
            bk = _make_unary_bwd(st.cache, kind, sx.dtype, st.sg.specs[dy_n].dtype, st.sg.specs[dx_n].dtype, rows, cols, factor=fac)

            def _bu(ctx, _x=ins[0], _dy=dy_n, _dx=dx_n, _k=bk):
                _k(x=_to_2d(ctx[_x]), dy=_to_2d(ctx[_dy]), dx=_to_2d(ctx[_dx]))

            bwd_fn = _bu
    return _fu, bwd_fn, meta["saved"], [], []


def _lower_swiglu(st: _GpuLowerState, meta: dict[str, Any]):
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    sg_sp, su_sp, so_sp = st.sg.specs[ins[0]], st.sg.specs[ins[1]], st.sg.specs[outs[0]]
    rows = int(math.prod(so_sp.shape[:-1])) if len(so_sp.shape) > 1 else 1
    cols = int(so_sp.shape[-1])
    fk = _make_swiglu_fwd(st.cache, sg_sp.dtype, su_sp.dtype, so_sp.dtype, rows, cols)

    def _fsw(ctx, _g=ins[0], _u=ins[1], _y=outs[0], _k=fk):
        _k(gate=_to_2d(ctx[_g]), up=_to_2d(ctx[_u]), y=_to_2d(ctx[_y]))

    bwd_fn = None
    if bwd_outs:
        dy_n = bwd_ins[0]
        dg_n, du_n = bwd_targets[0], bwd_targets[1]
        if dg_n is None or du_n is None:
            raise NotImplementedError("GPU swiglu backward requires both gate and up gradients")
        bk = _make_swiglu_bwd(
            st.cache, sg_sp.dtype, su_sp.dtype, st.sg.specs[dy_n].dtype, st.sg.specs[dg_n].dtype, st.sg.specs[du_n].dtype, rows, cols
        )

        def _bsw(ctx, _g=ins[0], _u=ins[1], _dy=dy_n, _dg=dg_n, _du=du_n, _k=bk):
            _k(gate=_to_2d(ctx[_g]), up=_to_2d(ctx[_u]), dy=_to_2d(ctx[_dy]), dg=_to_2d(ctx[_dg]), du=_to_2d(ctx[_du]))

        bwd_fn = _bsw
    return _fsw, bwd_fn, meta["saved"], [], []


def _lower_rms_norm(st: _GpuLowerState, meta: dict[str, Any]):
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    sx, sw, so = st.sg.specs[ins[0]], st.sg.specs[ins[1]], st.sg.specs[outs[0]]
    m, d = sx.shape
    eps = float(meta["attrs"]["eps"])
    rstd_n = st.rms_rstd_scratches.get(bname)
    save_rstd = (rstd_n is not None) and (phase_mode != "bwd_only")

    fwd_fn = None
    extra_fwd_writes: list[str] = []
    if phase_mode != "bwd_only":
        fk = _make_rmsnorm_fwd(st.cache, sx.dtype, sw.dtype, so.dtype, m, d, eps, save_rstd=save_rstd)
        if save_rstd:
            extra_fwd_writes.append(rstd_n)

            def _fr(ctx, _x=ins[0], _w=ins[1], _y=outs[0], _rs=rstd_n, _k=fk):
                _k(x=ctx[_x], w=ctx[_w], y=ctx[_y], rstd=ctx[_rs])
        else:
            def _fr(ctx, _x=ins[0], _w=ins[1], _y=outs[0], _k=fk):
                _k(x=ctx[_x], w=ctx[_w], y=ctx[_y])
        fwd_fn = _fr

    saved = meta["saved"]
    bwd_fn = None
    extra_bwd_writes: list[str] = []
    if bwd_outs:
        dy_n = bwd_ins[0]
        dx_n = bwd_targets[0]
        dw_n = bwd_targets[1] if len(bwd_targets) > 1 else None
        use_rstd = rstd_n is not None
        if use_rstd:
            saved = tuple(dict.fromkeys((*saved, rstd_n)))
        dwpart_n = st.dwpart_scratches.get(bname)
        if dwpart_n is not None and _can_use_fast_rmsnorm_bwd(st.sg, meta, use_rstd):
            assert dx_n is not None and dw_n is not None and rstd_n is not None
            extra_bwd_writes.append(dwpart_n)
            gx = min(m, FAST_NORM_MAX_CTAS)
            chunks = norm_bwd_v4_chunks(d)
            dt_dw = st.sg.specs[dw_n].dtype
            dt_grad = st.sg.specs[dy_n].dtype
            if st.precompile_only:
                tgt = str(resolve_target(st.cache.target))
                compile_rmsnorm_bwd_fused_cubin(
                    tgt, False, sw.dtype, False, chunks, st.cache.allow_spill, dt_grad
                )
                compile_partial_dw_reduce_cubin(tgt, dt_dw, st.cache.allow_spill)
                nk_bwd = nk_red = None
            else:
                nk_bwd, nk_red = get_fast_rmsnorm_bwd_kernels(
                    st.cache.target,
                    False,
                    sw.dtype,
                    False,
                    chunks,
                    st.cache.allow_spill,
                    dt_dw=dt_dw,
                    dt_grad=dt_grad,
                )
            st.cache._cache[("fast_rmsnorm_bwd", sw.dtype, False, dt_dw, dt_grad, chunks)] = (nk_bwd, nk_red)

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
            ):
                launch_fast_rmsnorm_bwd(
                    _nkb, _nkr, ctx[_x], ctx[_w], ctx[_dy], ctx[_rs], ctx[_dx], ctx[_dwp], ctx[_dw], m=_m, d=_d, gx=_gx
                )

            return fwd_fn, _br_fast, saved, extra_fwd_writes, extra_bwd_writes

        dgrow_n = st.dgrow_scratches.get(bname)
        cspart_n = st.colsum_part_scratches.get(bname)
        if dgrow_n is not None:
            extra_bwd_writes.append(dgrow_n)
        if cspart_n is not None:
            extra_bwd_writes.append(cspart_n)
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


def _lower_add_rms_norm(st: _GpuLowerState, meta: dict[str, Any]):
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    sx, sr, sw = st.sg.specs[ins[0]], st.sg.specs[ins[1]], st.sg.specs[ins[2]]
    sy, sh = st.sg.specs[outs[0]], st.sg.specs[outs[1]]
    m, d = int(sx.shape[0]), int(sx.shape[1])
    eps = float(meta["attrs"]["eps"])
    rstd_n = st.rms_rstd_scratches.get(bname)
    save_rstd = (rstd_n is not None) and (phase_mode != "bwd_only")

    fwd_fn = None
    extra_fwd_writes: list[str] = []
    if phase_mode != "bwd_only":
        fk = _make_add_rmsnorm_fwd(st.cache, sx.dtype, sr.dtype, sw.dtype, sy.dtype, m, d, eps, save_rstd=save_rstd)
        if save_rstd:
            extra_fwd_writes.append(rstd_n)

            def _far(ctx, _x=ins[0], _r=ins[1], _w=ins[2], _y=outs[0], _h=outs[1], _rs=rstd_n, _k=fk):
                _k(x=ctx[_x], res=ctx[_r], w=ctx[_w], y=ctx[_y], h=ctx[_h], rstd=ctx[_rs])
        else:
            def _far(ctx, _x=ins[0], _r=ins[1], _w=ins[2], _y=outs[0], _h=outs[1], _k=fk):
                _k(x=ctx[_x], res=ctx[_r], w=ctx[_w], y=ctx[_y], h=ctx[_h])
        fwd_fn = _far

    saved = meta["saved"]
    bwd_fn = None
    extra_bwd_writes: list[str] = []
    if bwd_outs:
        dy_key = f"d_{_orig_name(outs[0])}"
        dh_key = f"d_{_orig_name(outs[1])}"
        dy_n = dy_key if dy_key in bwd_ins else None
        dh_in_n = dh_key if dh_key in bwd_ins else None
        dx_n = bwd_targets[0] if len(bwd_targets) > 0 else None
        dres_n = bwd_targets[1] if len(bwd_targets) > 1 else None
        dw_n = bwd_targets[2] if len(bwd_targets) > 2 else None
        use_rstd = rstd_n is not None
        if use_rstd:
            saved = tuple(dict.fromkeys((*saved, rstd_n)))
        dwpart_n = st.dwpart_scratches.get(bname)
        if dwpart_n is not None and _can_use_fast_rmsnorm_bwd(st.sg, meta, use_rstd):
            assert dy_n is not None and dw_n is not None and rstd_n is not None
            primary_dx = dx_n if dx_n is not None else dres_n
            assert primary_dx is not None
            both_out = bool(dx_n is not None and dres_n is not None)
            has_dhi = dh_in_n is not None
            extra_bwd_writes.append(dwpart_n)
            gx = min(m, FAST_NORM_MAX_CTAS)
            chunks = norm_bwd_v4_chunks(d)
            dt_dw = st.sg.specs[dw_n].dtype
            dt_grad = st.sg.specs[dy_n].dtype
            if st.precompile_only:
                tgt = str(resolve_target(st.cache.target))
                compile_rmsnorm_bwd_fused_cubin(
                    tgt, has_dhi, sw.dtype, both_out, chunks, st.cache.allow_spill, dt_grad
                )
                compile_partial_dw_reduce_cubin(tgt, dt_dw, st.cache.allow_spill)
                nk_bwd = nk_red = None
            else:
                nk_bwd, nk_red = get_fast_rmsnorm_bwd_kernels(
                    st.cache.target,
                    has_dhi,
                    sw.dtype,
                    both_out,
                    chunks,
                    st.cache.allow_spill,
                    dt_dw=dt_dw,
                    dt_grad=dt_grad,
                )
            st.cache._cache[("fast_add_rmsnorm_bwd", sw.dtype, has_dhi, both_out, dt_dw, dt_grad, chunks)] = (
                nk_bwd,
                nk_red,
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
            ):
                launch_fast_rmsnorm_bwd(
                    _nkb,
                    _nkr,
                    ctx[_h],
                    ctx[_w],
                    ctx[_dy],
                    ctx[_rs],
                    ctx[_p],
                    ctx[_dwp],
                    ctx[_dw],
                    m=_m,
                    d=_d,
                    gx=_gx,
                    dh_in=(ctx[_dhi] if _dhi is not None else None),
                    dres=(ctx[_dr] if _both else None),
                )

            return fwd_fn, _bar_fast, saved, extra_fwd_writes, extra_bwd_writes

        dgrow_n = st.dgrow_scratches.get(bname)
        cspart_n = st.colsum_part_scratches.get(bname)
        if dgrow_n is not None:
            extra_bwd_writes.append(dgrow_n)
        if cspart_n is not None:
            extra_bwd_writes.append(cspart_n)

        primary_dx = dx_n if dx_n is not None else dres_n
        copy_second = (dx_n is not None) and (dres_n is not None)
        cast_second = None
        if copy_second and st.sg.specs[dx_n].dtype != st.sg.specs[dres_n].dtype:
            cast_second = _make_cast_2d(st.cache, st.sg.specs[dx_n].dtype, st.sg.specs[dres_n].dtype, m, d)
        bk_col = _make_colsum_2d(st.cache, "float32", st.sg.specs[dw_n].dtype, m, d) if dw_n is not None else None

        if dy_n is None:
            # Only h (residual sum) reached loss; y was unused.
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


def _lower_layer_norm(st: _GpuLowerState, meta: dict[str, Any]):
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
    dt_b = st.sg.specs[bias_n].dtype if bias_n is not None else None
    stats_pair = st.ln_stats_scratches.get(bname)
    save_stats = (stats_pair is not None) and (phase_mode != "bwd_only")

    fwd_fn = None
    extra_fwd_writes: list[str] = []
    if phase_mode != "bwd_only":
        fk = _make_layernorm_fwd(st.cache, sx.dtype, sw.dtype, dt_b, so.dtype, m, d, eps, save_stats=save_stats)
        if save_stats:
            mn_n, rs_n = stats_pair
            extra_fwd_writes.extend([mn_n, rs_n])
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

    saved = meta["saved"]
    bwd_fn = None
    extra_bwd_writes: list[str] = []
    if bwd_outs:
        dy_n = bwd_ins[0]
        dx_n = bwd_targets[0]
        dw_n = bwd_targets[1] if len(bwd_targets) > 1 else None
        db_n = bwd_targets[2] if (has_bias and len(bwd_targets) > 2) else None
        use_stats = stats_pair is not None
        if use_stats:
            saved = tuple(dict.fromkeys((*saved, stats_pair[0], stats_pair[1])))
        dwrow_n = st.dgrow_scratches.get(bname)
        cspart_n = st.colsum_part_scratches.get(bname)
        if dwrow_n is not None:
            extra_bwd_writes.append(dwrow_n)
        if cspart_n is not None:
            extra_bwd_writes.append(cspart_n)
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
            mn_n, rs_n = stats_pair

            def _bln(
                ctx,
                _x=ins[0],
                _w=ins[1],
                _dy=dy_n,
                _mn=mn_n,
                _rs=rs_n,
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


def _lower_embedding(st: _GpuLowerState, meta: dict[str, Any]):
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta["attrs"]
    st_sp, sid_sp = st.sg.specs[ins[0]], st.sg.specs[ins[1]]
    v_dim, d_dim = int(st_sp.shape[0]), int(st_sp.shape[1])
    m_dim = int(sid_sp.shape[0])
    fk = _make_embed_fwd(st.cache, st_sp.dtype, sid_sp.dtype, v_dim, m_dim, d_dim)

    def _femb(ctx, _t=ins[0], _ids=ins[1], _y=outs[0], _k=fk):
        _k(table=ctx[_t], ids=ctx[_ids], y=ctx[_y])

    bwd_fn = None
    if bwd_outs:
        dt_n = bwd_targets[0]
        if dt_n is not None:
            if not attrs.get("has_segments") or len(ins) < 4:
                raise NotImplementedError(
                    "GPU embedding backward requires deterministic CSR segments: pass offsets=... and pos=... "
                    "from sleek.autograd.prepare_embedding_segments(indices, vocab_size)"
                )
            dy_n = bwd_ins[0]
            off_n, pos_n = ins[2], ins[3]
            bk = _make_embed_bwd(st.cache, st.sg.specs[dy_n].dtype, st.sg.specs[dt_n].dtype, v_dim, m_dim, d_dim)

            def _bemb(ctx, _dy=dy_n, _off=off_n, _pos=pos_n, _dt=dt_n, _k=bk):
                _k(dy=ctx[_dy], offsets=ctx[_off], pos=ctx[_pos], d_table=ctx[_dt])

            bwd_fn = _bemb
    return _femb, bwd_fn, meta["saved"], [], []


def _lower_matmul(st: _GpuLowerState, meta: dict[str, Any]):
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    sa, sb, so = st.sg.specs[ins[0]], st.sg.specs[ins[1]], st.sg.specs[outs[0]]
    m, k_dim = sa.shape
    n_dim = sb.shape[1]
    if sa.dtype != "bfloat16" or sb.dtype != "bfloat16":
        raise TypeError(f"GPU matmul expects bfloat16 inputs, got {sa.dtype}, {sb.dtype}")
    fk = _make_bf16_gemm(st.cache, "mm_fwd", so.dtype, "K", "N", m, n_dim, k_dim)

    def _fmm(ctx, _a=ins[0], _b=ins[1], _y=outs[0], _k=fk):
        _k(a=ctx[_a], b=ctx[_b].T, c=ctx[_y])

    bwd_fn = None
    extra_bwd_writes: list[str] = []
    if bwd_outs:
        dy_n = bwd_ins[0]
        da_n, db_n = bwd_targets[0], bwd_targets[1]
        dy_bf16 = st.scratch_casts.get(dy_n, dy_n)
        cast_k = None
        if dy_bf16 != dy_n:
            extra_bwd_writes.append(dy_bf16)
            cast_k = _make_cast_2d(st.cache, st.sg.specs[dy_n].dtype, "bfloat16", m, n_dim)
        k_da = _make_bf16_gemm(st.cache, "mm_da", st.sg.specs[da_n].dtype, "K", "K", m, k_dim, n_dim) if da_n else None
        k_db = _make_bf16_gemm(st.cache, "mm_db", st.sg.specs[db_n].dtype, "M", "N", k_dim, n_dim, m) if db_n else None

        def _bmm(ctx, _a=ins[0], _b=ins[1], _dy=dy_n, _dy16=dy_bf16, _ck=cast_k, _da=da_n, _db=db_n, _kda=k_da, _kdb=k_db):
            if _ck is not None:
                _ck(x=ctx[_dy], y=ctx[_dy16])
            dy_src = ctx[_dy16]
            if _da is not None:
                _kda(a=dy_src, b=ctx[_b], c=ctx[_da])
            if _db is not None:
                _kdb(a=ctx[_a].T, b=dy_src.T, c=ctx[_db])

        bwd_fn = _bmm
    return _fmm, bwd_fn, meta["saved"], [], extra_bwd_writes


def _lower_linear(st: _GpuLowerState, meta: dict[str, Any]):
    bname = meta["block_name"]
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    has_bias = bool(meta["attrs"].get("has_bias"))
    sx, sw, so = st.sg.specs[ins[0]], st.sg.specs[ins[1]], st.sg.specs[outs[0]]
    m, k_dim = sx.shape
    n_dim = sw.shape[0]
    if sx.dtype != "bfloat16" or sw.dtype != "bfloat16":
        raise TypeError(f"GPU linear expects bfloat16 inputs, got {sx.dtype}, {sw.dtype}")
    bias_n = ins[2] if has_bias else None
    dt_bias = st.sg.specs[bias_n].dtype if bias_n is not None else None
    fk = _make_bf16_gemm(st.cache, "lin_fwd", so.dtype, "K", "K", m, n_dim, k_dim, dt_bias=dt_bias)

    if bias_n is not None:
        def _flin(ctx, _x=ins[0], _w=ins[1], _b=bias_n, _y=outs[0], _k=fk):
            _k(a=ctx[_x], b=ctx[_w], bias=ctx[_b], c=ctx[_y])
    else:
        def _flin(ctx, _x=ins[0], _w=ins[1], _y=outs[0], _k=fk):
            _k(a=ctx[_x], b=ctx[_w], c=ctx[_y])

    bwd_fn = None
    extra_bwd_writes: list[str] = []
    if bwd_outs:
        dy_n = bwd_ins[0]
        dx_n, dw_n = bwd_targets[0], bwd_targets[1]
        db_n = bwd_targets[2] if (has_bias and len(bwd_targets) > 2) else None
        dy_bf16 = st.scratch_casts.get(dy_n, dy_n)
        cast_k = None
        if dy_bf16 != dy_n:
            extra_bwd_writes.append(dy_bf16)
            cast_k = _make_cast_2d(st.cache, st.sg.specs[dy_n].dtype, "bfloat16", m, n_dim)
        k_dx = _make_bf16_gemm(st.cache, "lin_dx", st.sg.specs[dx_n].dtype, "K", "N", m, k_dim, n_dim) if dx_n else None
        k_dw = _make_bf16_gemm(st.cache, "lin_dw", st.sg.specs[dw_n].dtype, "M", "N", n_dim, k_dim, m) if dw_n else None
        k_db = _make_colsum_2d(st.cache, st.sg.specs[dy_n].dtype, st.sg.specs[db_n].dtype, m, n_dim) if db_n else None
        cspart_n = st.colsum_part_scratches.get(bname)
        if cspart_n is not None:
            extra_bwd_writes.append(cspart_n)

        def _blin(
            ctx,
            _x=ins[0],
            _w=ins[1],
            _dy=dy_n,
            _dy16=dy_bf16,
            _ck=cast_k,
            _dx=dx_n,
            _dw=dw_n,
            _db=db_n,
            _sp=cspart_n,
            _kdx=k_dx,
            _kdw=k_dw,
            _kdb=k_db,
        ):
            if _ck is not None:
                _ck(x=ctx[_dy], y=ctx[_dy16])
            dy_src = ctx[_dy16]
            if _dx is not None:
                _kdx(a=dy_src, b=ctx[_w].T, c=ctx[_dx])
            if _dw is not None:
                _kdw(a=dy_src.T, b=ctx[_x].T, c=ctx[_dw])
            if _db is not None:
                _kdb(x=ctx[_dy], s=ctx[_db], s_part=ctx[_sp])

        bwd_fn = _blin
    return _flin, bwd_fn, meta["saved"], [], extra_bwd_writes


def _lower_reshape(st: _GpuLowerState, meta: dict[str, Any]):
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]

    def _frsh(ctx, _x=ins[0], _y=outs[0]):
        ctx[_y].copy_(ctx[_x].view(*ctx[_y].shape))

    bwd_fn = None
    if bwd_outs:
        dy_n, dx_n = bwd_ins[0], bwd_outs[0]

        def _brsh(ctx, _dy=dy_n, _dx=dx_n):
            ctx[_dx].copy_(ctx[_dy].view(*ctx[_dx].shape))

        bwd_fn = _brsh
    return _frsh, bwd_fn, meta["saved"], [], []


def _lower_sum_all(st: _GpuLowerState, meta: dict[str, Any]):
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    sx = st.sg.specs[ins[0]]
    rows = int(math.prod(sx.shape[:-1])) if len(sx.shape) > 1 else 1
    cols = int(sx.shape[-1])

    fwd_fn = None
    extra_fwd_writes: list[str] = []
    if phase_mode != "bwd_only":
        if rows > 1:
            cname = st.sum_col_scratches[bname]
            pname = st.colsum_part_scratches[bname]
            extra_fwd_writes.extend([cname, pname])
            k_col = _make_colsum_2d(st.cache, sx.dtype, "float32", rows, cols)
            k_row = _make_sum_row_1d(st.cache, "float32", cols, scale_fac=1.0)

            def _fsum(ctx, _x=ins[0], _c=cname, _p=pname, _o=outs[0], _kc=k_col, _kr=k_row):
                _kc(x=_to_2d(ctx[_x]), s=ctx[_c], s_part=ctx[_p])
                _kr(x=_to_2d(ctx[_c]), y=ctx[_o])

            fwd_fn = _fsum
        else:
            k_row = _make_sum_row_1d(st.cache, sx.dtype, cols, scale_fac=1.0)

            def _fsum1(ctx, _x=ins[0], _o=outs[0], _kr=k_row):
                _kr(x=_to_2d(ctx[_x]), y=ctx[_o])

            fwd_fn = _fsum1

    bwd_fn = None
    if bwd_outs:
        dy_n, dx_n = bwd_ins[0], bwd_targets[0]
        k_bc = _make_broadcast_scalar(st.cache, st.sg.specs[dx_n].dtype, rows, cols)

        def _bsum(ctx, _dy=dy_n, _dx=dx_n, _k=k_bc):
            d2 = _to_2d(ctx[_dx])
            _k(ref=d2, s=ctx[_dy], dx=d2)

        bwd_fn = _bsum
    return fwd_fn, bwd_fn, meta["saved"], extra_fwd_writes, []


def _lower_softmax(st: _GpuLowerState, meta: dict[str, Any]):
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    xn = ins[0]
    sp_x, sp_o = st.sg.specs[xn], st.sg.specs[outs[0]]
    ax = int(meta["attrs"].get("axis", len(sp_x.shape) - 1))
    if ax != len(sp_x.shape) - 1:
        raise NotImplementedError(f"GPU softmax requires last axis ({len(sp_x.shape) - 1}), got axis={ax}")
    rows = int(math.prod(sp_x.shape[:-1])) if len(sp_x.shape) > 1 else 1
    cols = int(sp_x.shape[-1])
    k_sf = _make_softmax_fwd(st.cache, sp_x.dtype, sp_o.dtype, rows, cols)

    def _fsm(ctx, _x=xn, _o=outs[0], _k=k_sf):
        _k(x=_to_2d(ctx[_x]), y=_to_2d(ctx[_o]))

    saved = meta["saved"]
    bwd_fn = None
    if bwd_outs:
        saved = (outs[0],)
        dx_n = bwd_targets[0]
        if dx_n is not None:
            dy_n = bwd_ins[0]
            k_sb = _make_softmax_bwd(st.cache, sp_o.dtype, st.sg.specs[dy_n].dtype, st.sg.specs[dx_n].dtype, rows, cols)

            def _bsm(ctx, _y=outs[0], _dy=dy_n, _dx=dx_n, _k=k_sb):
                _k(y=_to_2d(ctx[_y]), dy=_to_2d(ctx[_dy]), dx=_to_2d(ctx[_dx]))

            bwd_fn = _bsm
    return _fsm, bwd_fn, saved, [], []


def _lower_cross_entropy(st: _GpuLowerState, meta: dict[str, Any]):
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    sl, st_t = st.sg.specs[ins[0]], st.sg.specs[ins[1]]
    m, v = int(sl.shape[0]), int(sl.shape[1])
    inv_m = 1.0 / float(m)
    lse_n = st.xent_lse_scratches.get(bname)
    save_lse = (lse_n is not None) and (phase_mode != "bwd_only")

    fwd_fn = None
    extra_fwd_writes: list[str] = []
    if phase_mode != "bwd_only":
        rname = st.xent_row_scratches[bname]
        extra_fwd_writes.append(rname)
        k_xfwd = _make_xent_fwd(st.cache, sl.dtype, st_t.dtype, m, v, save_lse=save_lse)
        k_xmean = _make_sum_row_1d(st.cache, "float32", m, scale_fac=inv_m)
        if save_lse:
            extra_fwd_writes.append(lse_n)

            def _fxent(ctx, _lg=ins[0], _tg=ins[1], _rl=rname, _lse=lse_n, _o=outs[0], _kf=k_xfwd, _km=k_xmean):
                _kf(logits=ctx[_lg], targets=ctx[_tg], row_loss=ctx[_rl], lse=ctx[_lse])
                _km(x=_to_2d(ctx[_rl]), y=ctx[_o])
        else:

            def _fxent(ctx, _lg=ins[0], _tg=ins[1], _rl=rname, _o=outs[0], _kf=k_xfwd, _km=k_xmean):
                _kf(logits=ctx[_lg], targets=ctx[_tg], row_loss=ctx[_rl])
                _km(x=_to_2d(ctx[_rl]), y=ctx[_o])

        fwd_fn = _fxent

    saved = meta["saved"]
    bwd_fn = None
    if bwd_outs:
        dy_n, dx_n = bwd_ins[0], bwd_targets[0]
        if dx_n is None:
            raise NotImplementedError("GPU cross_entropy backward expects wrt logits")
        use_lse = lse_n is not None
        if use_lse:
            saved = tuple(dict.fromkeys((*saved, lse_n)))
        dt_dx = st.sg.specs[dx_n].dtype
        if (
            use_lse
            and sl.dtype == "bfloat16"
            and dt_dx in ("bfloat16", "float32")
            and st_t.dtype in ("int32", "int64")
            and (v % 4) == 0
        ):
            assert lse_n is not None
            if st.precompile_only:
                tgt = str(resolve_target(st.cache.target))
                compile_xent_bwd_vec4_cubin(tgt, st_t.dtype, st.cache.allow_spill, dt_dx)
                nk_xbwd = None
            else:
                nk_xbwd = get_fast_xent_bwd_vec4_kernel(
                    st.cache.target, st_t.dtype, st.cache.allow_spill, dt_dx=dt_dx
                )
            st.cache._cache[("xent_bwd_lse", "fast_vec4", st_t.dtype, dt_dx)] = nk_xbwd

            def _bxent_fast(
                ctx,
                _lg=ins[0],
                _tg=ins[1],
                _lse=lse_n,
                _dy=dy_n,
                _dx=dx_n,
                _m=m,
                _v=v,
                _im=inv_m,
                _nk=nk_xbwd,
            ):
                launch_fast_xent_bwd_vec4(_nk, ctx[_lg], ctx[_tg], ctx[_lse], ctx[_dy], ctx[_dx], m=_m, v=_v, inv_m=_im)

            bwd_fn = _bxent_fast
            return fwd_fn, bwd_fn, saved, extra_fwd_writes, []
        k_xbwd = _make_xent_bwd(
            st.cache, sl.dtype, st_t.dtype, st.sg.specs[dx_n].dtype, m, v, use_saved_lse=use_lse
        )
        if use_lse:

            def _bxent(ctx, _lg=ins[0], _tg=ins[1], _lse=lse_n, _dy=dy_n, _dx=dx_n, _im=inv_m, _k=k_xbwd):
                _k(logits=ctx[_lg], targets=ctx[_tg], lse=ctx[_lse], d_loss=ctx[_dy], inv_m=_im, dx=ctx[_dx])
        else:

            def _bxent(ctx, _lg=ins[0], _tg=ins[1], _dy=dy_n, _dx=dx_n, _im=inv_m, _k=k_xbwd):
                _k(logits=ctx[_lg], targets=ctx[_tg], d_loss=ctx[_dy], inv_m=_im, dx=ctx[_dx])

        bwd_fn = _bxent
    return fwd_fn, bwd_fn, saved, extra_fwd_writes, []


def _lower_linear_cross_entropy(st: _GpuLowerState, meta: dict[str, Any]):
    from ._linear_xent import (
        choose_chunk_size,
        chunk_spans,
        get_chunk_xent_kernels,
        run_linear_cross_entropy_bwd,
        run_linear_cross_entropy_fwd,
    )

    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta.get("attrs") or {}

    hn, wn, tn = ins[0], ins[1], ins[2]
    sh, sw, stg = st.sg.specs[hn], st.sg.specs[wn], st.sg.specs[tn]
    if sh.dtype != "bfloat16" or sw.dtype != "bfloat16":
        raise TypeError(f"GPU linear_cross_entropy expects bfloat16 hidden/weight, got {sh.dtype}, {sw.dtype}")
    m, d = int(sh.shape[0]), int(sh.shape[1])
    v = int(sw.shape[0])
    bc = choose_chunk_size(m, v, attrs.get("chunk_size", "auto"))
    spans = chunk_spans(m, bc)
    ign = int(attrs.get("ignore_index", -100))
    eps_ls = float(attrs.get("label_smoothing", 0.0))
    zl = float(attrs.get("z_loss", 0.0))
    sc = float(attrs.get("softcap", 0.0))

    # Static-slab scratch declarations (reused across chunks; 0 [M, V] allocation)
    if phase_mode == "bwd_only":
        src_bn = meta.get("recompute_block_name") or meta.get("fwd_block_name") or bname
    else:
        src_bn = bname
    lse_n = f"_lce_lse_{src_bn}"
    iv_n = f"_lce_iv_{src_bn}"
    buf_n = f"_lce_buf_{bname}"
    rl_n = f"_lce_rl_{bname}"
    val_n = f"_lce_val_{bname}"
    if buf_n not in st.sg.specs:
        st.sg.declare(buf_n, (bc, v), "bfloat16", persistent=False)
    if phase_mode != "bwd_only":
        if rl_n not in st.sg.specs:
            st.sg.declare(rl_n, (m,), "float32", persistent=False)
        if val_n not in st.sg.specs:
            st.sg.declare(val_n, (m,), "float32", persistent=False)
        if lse_n not in st.sg.specs:
            st.sg.declare(lse_n, (m,), "float32", persistent=False)
        if iv_n not in st.sg.specs:
            st.sg.declare(iv_n, (1,), "float32", persistent=False)

    k_fwd_gemm = _make_bf16_gemm(st.cache, "lce_fwd", "bfloat16", "K", "K", bc, v, d)
    if st.precompile_only:
        from ._linear_xent import (
            compile_chunk_xent_bwd_cubin,
            compile_chunk_xent_fwd_cubin,
            compile_xent_reduce_mean_cubin,
        )

        tgt = str(resolve_target(st.cache.target))
        compile_chunk_xent_fwd_cubin(tgt, stg.dtype, st.cache.allow_spill)
        compile_xent_reduce_mean_cubin(tgt, st.cache.allow_spill)
        compile_chunk_xent_bwd_cubin(tgt, stg.dtype, st.cache.allow_spill)
        nk_fwd = nk_red = nk_bwd = None
    else:
        nk_fwd, nk_red, nk_bwd = get_chunk_xent_kernels(st.cache.target, stg.dtype, st.cache.allow_spill)

    fwd_fn = None
    extra_fwd_writes: list[str] = []
    if phase_mode != "bwd_only":
        extra_fwd_writes.extend([buf_n, rl_n, val_n, lse_n, iv_n])

        def _flce(
            ctx,
            _h=hn,
            _w=wn,
            _tg=tn,
            _buf=buf_n,
            _rl=rl_n,
            _val=val_n,
            _lse=lse_n,
            _iv=iv_n,
            _o=outs[0],
            _spans=spans,
            _v=v,
            _ign=ign,
            _ls=eps_ls,
            _zl=zl,
            _sc=sc,
            _kg=k_fwd_gemm,
            _nkf=nk_fwd,
            _nkr=nk_red,
        ):
            run_linear_cross_entropy_fwd(
                ctx[_h],
                ctx[_w],
                ctx[_tg],
                buf=ctx[_buf],
                row_loss=ctx[_rl],
                valid=ctx[_val],
                lse=ctx[_lse],
                loss_out=ctx[_o],
                inv_valid=ctx[_iv],
                k_fwd_gemm=_kg,
                nk_fwd=_nkf,
                nk_red=_nkr,
                spans=_spans,
                vocab_size=_v,
                ignore_index=_ign,
                label_smoothing=_ls,
                z_loss=_zl,
                softcap=_sc,
            )

        fwd_fn = _flce

    saved = tuple(dict.fromkeys((*meta["saved"], lse_n, iv_n)))
    bwd_fn = None
    extra_bwd_writes: list[str] = []
    if bwd_outs:
        dy_n = bwd_ins[0]
        dh_n = bwd_targets[0] if len(bwd_targets) > 0 else None
        dw_n = bwd_targets[1] if len(bwd_targets) > 1 else None
        extra_bwd_writes.append(buf_n)
        k_dh = (
            _make_bf16_gemm(st.cache, "lce_dh", st.sg.specs[dh_n].dtype, "K", "N", bc, d, v)
            if dh_n is not None
            else None
        )
        k_dw = (
            _make_bf16_gemm(st.cache, "lce_dw", st.sg.specs[dw_n].dtype, "M", "N", v, d, bc, accum=False)
            if dw_n is not None
            else None
        )
        k_dw_acc = (
            _make_bf16_gemm(st.cache, "lce_dw", st.sg.specs[dw_n].dtype, "M", "N", v, d, bc, accum=True)
            if (dw_n is not None and len(spans) > 1)
            else None
        )

        def _blce(
            ctx,
            _h=hn,
            _w=wn,
            _tg=tn,
            _buf=buf_n,
            _lse=lse_n,
            _iv=iv_n,
            _dy=dy_n,
            _dh=dh_n,
            _dw=dw_n,
            _spans=spans,
            _v=v,
            _ign=ign,
            _ls=eps_ls,
            _zl=zl,
            _sc=sc,
            _kg=k_fwd_gemm,
            _nkb=nk_bwd,
            _kdh=k_dh,
            _kdw=k_dw,
            _kdw_acc=k_dw_acc,
        ):
            run_linear_cross_entropy_bwd(
                ctx[_h],
                ctx[_w],
                ctx[_tg],
                buf=ctx[_buf],
                lse=ctx[_lse],
                inv_valid=ctx[_iv],
                d_loss=ctx[_dy],
                d_hidden=(ctx[_dh] if _dh is not None else None),
                d_weight=(ctx[_dw] if _dw is not None else None),
                k_fwd_gemm=_kg,
                nk_bwd=_nkb,
                k_dh=_kdh,
                k_dw=_kdw,
                k_dw_acc=_kdw_acc,
                spans=_spans,
                vocab_size=_v,
                ignore_index=_ign,
                label_smoothing=_ls,
                z_loss=_zl,
                softcap=_sc,
            )

        bwd_fn = _blce

    return fwd_fn, bwd_fn, saved, extra_fwd_writes, extra_bwd_writes


def _lower_attention(st: _GpuLowerState, meta: dict[str, Any]):
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    saved = meta["saved"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta["attrs"]

    sq, sk, sv = st.sg.specs[ins[0]], st.sg.specs[ins[1]], st.sg.specs[ins[2]]
    if sq.dtype != "bfloat16" or sk.dtype != "bfloat16" or sv.dtype != "bfloat16":
        raise TypeError(f"GPU attention expects bfloat16 q/k/v, got {sq.dtype}, {sk.dtype}, {sv.dtype}")
    b_dim, hq_dim, t_dim, d_dim = (int(x) for x in sq.shape)
    causal_f = bool(attrs.get("causal", False))
    win_v = int(attrs.get("window", 0) or 0)
    softcap_v = float(attrs.get("softcap", 0.0) or 0.0)
    alibi_f = bool(attrs.get("alibi", False))
    alibi_sc = float(attrs.get("alibi_scale", 1.0) or 1.0)
    sink_v = attrs.get("sink_logit", None)
    sm_json = attrs.get("score_mod", None)
    mm_json = attrs.get("mask_mod", None)
    bm_obj = attrs.get("block_mask", None)
    use_bm = (bm_obj is not None) or (mm_json is not None)
    use_doc = bool(bm_obj is not None and getattr(bm_obj, "doc_id", None) is not None)
    eff_causal_v = bool(getattr(bm_obj, "doc_causal", causal_f)) if use_doc else causal_f
    eff_win_v = int(getattr(bm_obj, "doc_window", 0) or win_v) if use_doc else win_v
    eff_scale = float(attrs.get("scale", 1.0 / math.sqrt(float(d_dim))))
    asc = st.attn_scratches[bname]
    lse_n = asc["lse"]
    extra_fwd_writes: list[str] = []
    if phase_mode != "bwd_only":
        extra_fwd_writes.append(lse_n)
    if bwd_outs:
        saved = tuple(dict.fromkeys((*saved, outs[0], lse_n)))

    from ..dsl.attention import AttentionVariant

    var_key = (
        "attn", d_dim, eff_causal_v, eff_win_v, round(softcap_v, 6),
        alibi_f, round(alibi_sc, 6), sink_v, sm_json, mm_json, use_bm, use_doc,
    )
    if var_key not in st.cache._cache:
        import hashlib as _hl

        tag = _hl.sha256(repr(var_key).encode("utf-8")).hexdigest()[:10]
        vname = f"ag_attn_d{d_dim}_{'c' if eff_causal_v else 'f'}_{tag}"
        variant = AttentionVariant(
            name=vname,
            head_dim=d_dim,
            causal=eff_causal_v,
            window=eff_win_v,
            softcap=softcap_v,
            alibi=alibi_f,
            alibi_scale=alibi_sc,
            sink_logit=sink_v,
            score_mod=sm_json,
            mask_mod=mm_json,
            block_mask=use_bm,
            doc_mask=use_doc,
            batched=True,
        )
        st.cache._cache[var_key] = _sleek_compile(variant, target=st.cache.target, allow_spill=st.cache.allow_spill)
    attn_fn = st.cache._cache[var_key]

    # Pre-build CSR BlockMask once at lowering time when mask_mod is used without an explicit block_mask
    # so forward/backward warmup populates device caches and CUDAGraph capture performs 0 allocations.
    if bm_obj is None and attn_fn.variant.mask_mod is not None:
        from ..dsl._core.score_mod import uses_vars as _uses_vars
        from ..dsl.block_mask import create_block_mask as _create_bm

        mv = _uses_vars(attn_fn.variant.mask_mod)
        bm_obj = _create_bm(
            attn_fn.variant.mask_mod,
            B=(b_dim if "batch" in mv else None),
            H=(hq_dim if ("head" in mv or "h_q" in mv) else None),
            Q_LEN=t_dim,
            KV_LEN=t_dim,
            q_block_size=attn_fn.q_block_size,
            kv_block_size=attn_fn.kv_block_size,
        )

    fwd_fn = None
    if phase_mode != "bwd_only":
        def _fattn(
            ctx,
            _q=ins[0],
            _k=ins[1],
            _v=ins[2],
            _o=outs[0],
            _lse=lse_n,
            _sc=eff_scale,
            _win=eff_win_v,
            _bm=bm_obj,
            _use_doc=use_doc,
            _fn=attn_fn,
        ):
            _fn(
                ctx[_q],
                ctx[_k],
                ctx[_v],
                scale=_sc,
                window=_win,
                block_mask=_bm,
                doc_id=(_bm.doc_id if _use_doc else None),
                out=ctx[_o],
                lse=ctx[_lse],
            )

        fwd_fn = _fattn

    bwd_fn = None
    extra_bwd_writes: list[str] = []
    if bwd_outs:
        do_n = bwd_ins[0]
        dq_n, dk_n, dv_n = bwd_targets[0], bwd_targets[1], bwd_targets[2]
        if dq_n is None or dk_n is None or dv_n is None:
            raise NotImplementedError("GPU attention backward requires all three gradients (dq, dk, dv)")
        bwd_art, _ = attn_fn._ensure_bwd(nondet_dq=False, load_objects=(not st.precompile_only))
        eff_cg = int(bwd_art.cta_group)
        bwd_q_blk = int(getattr(bwd_art, "q_block_size", 128))
        qb = (t_dim + bwd_q_blk - 1) // bwd_q_blk
        sem_n = f"_attn_sem_{bname}"
        sem_shape = (b_dim, hq_dim, qb, 2) if eff_cg == 2 else (b_dim, hq_dim, qb)
        st.sg.declare(sem_n, sem_shape, "int32", persistent=False)
        lse2_n, delta_n, dqa_n = asc["lse_log2"], asc["delta"], asc["dq_accum"]
        dq16_n = asc.get("dq16")
        dk16_n = asc.get("dk16")
        dv16_n = asc.get("dv16")
        extra_bwd_writes.extend([lse2_n, delta_n, dqa_n, sem_n])
        for opt_n in (dq16_n, dk16_n, dv16_n):
            if opt_n is not None:
                extra_bwd_writes.append(opt_n)
        do_bf16 = st.scratch_casts.get(do_n, do_n)
        cast_do = None
        if st.sg.specs[do_n].dtype != "bfloat16":
            do_bf16 = st.ensure_bf16_scratch(do_n)
            extra_bwd_writes.append(do_bf16)
            cast_do = _make_cast_2d(st.cache, st.sg.specs[do_n].dtype, "bfloat16", b_dim * hq_dim * t_dim, d_dim)
        cast_q = _make_cast_2d(st.cache, "bfloat16", st.sg.specs[dq_n].dtype, b_dim * hq_dim * t_dim, d_dim) if dq16_n is not None else None
        hkv_dim = int(sk.shape[1])
        cast_k = _make_cast_2d(st.cache, "bfloat16", st.sg.specs[dk_n].dtype, b_dim * hkv_dim * t_dim, d_dim) if dk16_n is not None else None
        cast_v = _make_cast_2d(st.cache, "bfloat16", st.sg.specs[dv_n].dtype, b_dim * hkv_dim * t_dim, d_dim) if dv16_n is not None else None

        def _battn(
            ctx,
            _q=ins[0],
            _k=ins[1],
            _v=ins[2],
            _o=outs[0],
            _lse=lse_n,
            _do=do_n,
            _do16=do_bf16,
            _cdo=cast_do,
            _dq=dq_n,
            _dk=dk_n,
            _dv=dv_n,
            _dq16=dq16_n,
            _dk16=dk16_n,
            _dv16=dv16_n,
            _cq=cast_q,
            _ck=cast_k,
            _cv=cast_v,
            _l2=lse2_n,
            _dl=delta_n,
            _dqa=dqa_n,
            _sm=sem_n,
            _sc=eff_scale,
            _bm=bm_obj,
            _use_doc=use_doc,
            _cg=eff_cg,
            _fn=attn_fn,
        ):
            if _cdo is not None:
                _cdo(x=_to_2d(ctx[_do]), y=_to_2d(ctx[_do16]))
            out_dq = ctx[_dq16] if _cq is not None else ctx[_dq]
            out_dk = ctx[_dk16] if _ck is not None else ctx[_dk]
            out_dv = ctx[_dv16] if _cv is not None else ctx[_dv]
            _fn.backward(
                ctx[_q],
                ctx[_k],
                ctx[_v],
                ctx[_o],
                ctx[_lse],
                ctx[_do16],
                scale=_sc,
                block_mask=_bm,
                doc_id=(_bm.doc_id if _use_doc else None),
                cta_group=_cg,
                out=(out_dq, out_dk, out_dv),
                scratch=(ctx[_l2], ctx[_dl], ctx[_dqa], ctx[_sm]),
            )
            if _cq is not None:
                _cq(x=_to_2d(out_dq), y=_to_2d(ctx[_dq]))
            if _ck is not None:
                _ck(x=_to_2d(out_dk), y=_to_2d(ctx[_dk]))
            if _cv is not None:
                _cv(x=_to_2d(out_dv), y=_to_2d(ctx[_dv]))

        bwd_fn = _battn
    return fwd_fn, bwd_fn, saved, extra_fwd_writes, extra_bwd_writes


def _lower_rope(st: _GpuLowerState, meta: dict[str, Any]):
    bname = meta["block_name"]
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    xn, cn, sn = ins[0], ins[1], ins[2]
    sp_x, sp_c, sp_o = st.sg.specs[xn], st.sg.specs[cn], st.sg.specs[outs[0]]
    m_r = int(math.prod(sp_x.shape[:-1]))
    c_r = int(sp_x.shape[-1])
    k_rope = _make_rope_kernel(st.cache, sp_x.dtype, sp_o.dtype, m_r, c_r)

    def _frope(ctx, _x=xn, _c=cn, _s=sn, _o=outs[0], _k=k_rope):
        _k(x=_to_2d(ctx[_x]), cos=ctx[_c], sin=ctx[_s], out=_to_2d(ctx[_o]))

    bwd_fn = None
    extra_bwd_writes: list[str] = []
    if bwd_outs:
        dx_n = bwd_targets[0]
        if (len(bwd_targets) > 1 and bwd_targets[1] is not None) or (
            len(bwd_targets) > 2 and bwd_targets[2] is not None
        ):
            raise NotImplementedError("GPU rope backward currently supports wrt x only (cos/sin are positional tables)")
        if dx_n is not None:
            sp_dy, sp_dx = st.sg.specs[bwd_ins[0]], st.sg.specs[dx_n]
            nsin_n = f"{bname}__nsin"
            t_r, h_r = int(sp_c.shape[0]), int(sp_c.shape[1])
            st.sg.declare(nsin_n, sp_c.shape, "float32", persistent=False)
            extra_bwd_writes.append(nsin_n)
            k_neg = _make_unary_fwd(st.cache, "neg", "float32", "float32", t_r, h_r)
            k_rope_b = _make_rope_kernel(st.cache, sp_dy.dtype, sp_dx.dtype, m_r, c_r)

            def _brope(ctx, _dy=bwd_ins[0], _c=cn, _s=sn, _ns=nsin_n, _dx=dx_n, _kn=k_neg, _kr=k_rope_b):
                _kn(x=ctx[_s], y=ctx[_ns])
                _kr(x=_to_2d(ctx[_dy]), cos=ctx[_c], sin=ctx[_ns], out=_to_2d(ctx[_dx]))

            bwd_fn = _brope
    return _frope, bwd_fn, meta["saved"], [], extra_bwd_writes


def _lower_transpose(st: _GpuLowerState, meta: dict[str, Any]):
    import numpy as np

    import sleek

    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta["attrs"]

    xn = ins[0]
    sp_x, sp_o = st.sg.specs[xn], st.sg.specs[outs[0]]
    d0, d1 = int(attrs["dim0"]), int(attrs["dim1"])
    ndim = len(sp_x.shape)
    fwd_fn = None
    bwd_fn = None
    extra_bwd_writes: list[str] = []

    if d0 == d1:
        def _ft_id(ctx, _x=xn, _o=outs[0]):
            ctx[_o].copy_(ctx[_x])

        fwd_fn = _ft_id
        if bwd_outs and bwd_targets[0] is not None:
            dx_n = bwd_targets[0]
            if st.sg.specs[bwd_ins[0]].dtype == st.sg.specs[dx_n].dtype:
                def _bt_id(ctx, _dy=bwd_ins[0], _dx=dx_n):
                    ctx[_dx].copy_(ctx[_dy])
            else:
                rows = int(math.prod(sp_x.shape[:-1])) if ndim > 1 else 1
                cols = int(sp_x.shape[-1])
                k_tc = _make_cast_2d(st.cache, st.sg.specs[bwd_ins[0]].dtype, st.sg.specs[dx_n].dtype, rows, cols)

                def _bt_id(ctx, _dy=bwd_ins[0], _dx=dx_n, _k=k_tc):
                    _k(x=_to_2d(ctx[_dy]), y=_to_2d(ctx[_dx]))
            bwd_fn = _bt_id
        return fwd_fn, bwd_fn, meta["saved"], [], extra_bwd_writes

    if d0 == ndim - 1 or d1 == ndim - 1:
        raise NotImplementedError(
            f"GPU transpose currently requires dim0/dim1 not to swap the innermost contiguous dim "
            f"(shape={sp_x.shape}, dims=({d0}, {d1}))"
        )
    outer_in, outer_out = sp_x.shape[:-1], sp_o.shape[:-1]
    rows = int(math.prod(outer_in))
    d_inner = int(sp_x.shape[-1])
    if phase_mode != "bwd_only":
        fwd_perm_np = np.ascontiguousarray(
            np.swapaxes(np.arange(rows, dtype=np.int32).reshape(outer_in), d0, d1).reshape(-1),
            dtype=np.int32,
        )
        fwd_perm_g = None if st.precompile_only else sleek.from_numpy(fwd_perm_np).to(st.device)
        k_tf = _make_embed_fwd(st.cache, sp_x.dtype, "int32", rows, rows, d_inner)

        def _ftrans(ctx, _x=xn, _o=outs[0], _fp=fwd_perm_g, _k=k_tf):
            _k(table=_to_2d(ctx[_x]), ids=_fp, y=_to_2d(ctx[_o]))

        fwd_fn = _ftrans
    if bwd_outs and bwd_targets[0] is not None:
        dx_n = bwd_targets[0]
        sp_dy, sp_dx = st.sg.specs[bwd_ins[0]], st.sg.specs[dx_n]
        bwd_perm_np = np.ascontiguousarray(
            np.swapaxes(np.arange(rows, dtype=np.int32).reshape(outer_out), d0, d1).reshape(-1),
            dtype=np.int32,
        )
        bwd_perm_g = None if st.precompile_only else sleek.from_numpy(bwd_perm_np).to(st.device)
        k_tb = _make_embed_fwd(st.cache, sp_dy.dtype, "int32", rows, rows, d_inner)
        if sp_dy.dtype == sp_dx.dtype:
            def _btrans(ctx, _dy=bwd_ins[0], _dx=dx_n, _bp=bwd_perm_g, _k=k_tb):
                _k(table=_to_2d(ctx[_dy]), ids=_bp, y=_to_2d(ctx[_dx]))
        else:
            tmp_n = f"{bname}__tcast"
            st.sg.declare(tmp_n, sp_dx.shape, sp_dy.dtype, persistent=False)
            extra_bwd_writes.append(tmp_n)
            k_tc = _make_cast_2d(st.cache, sp_dy.dtype, sp_dx.dtype, rows, d_inner)

            def _btrans(ctx, _dy=bwd_ins[0], _tmp=tmp_n, _dx=dx_n, _bp=bwd_perm_g, _k=k_tb, _kc=k_tc):
                _k(table=_to_2d(ctx[_dy]), ids=_bp, y=_to_2d(ctx[_tmp]))
                _kc(x=_to_2d(ctx[_tmp]), y=_to_2d(ctx[_dx]))

        bwd_fn = _btrans
    return fwd_fn, bwd_fn, meta["saved"], [], extra_bwd_writes


def _lower_mse_loss(st: _GpuLowerState, meta: dict[str, Any]):
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_outs = meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    sp_p, sp_t = st.sg.specs[ins[0]], st.sg.specs[ins[1]]
    rows = int(math.prod(sp_p.shape[:-1])) if len(sp_p.shape) > 1 else 1
    cols = int(sp_p.shape[-1])

    fwd_fn = None
    extra_fwd_writes: list[str] = []
    if phase_mode != "bwd_only":
        rname = f"{bname}__mse_row"
        st.sg.declare(rname, (rows,), "float32", persistent=False)
        extra_fwd_writes.append(rname)
        k_row = _make_mse_fwd_row(st.cache, sp_p.dtype, sp_t.dtype, rows, cols)
        k_sum = _make_sum_row_1d(st.cache, "float32", rows, scale_fac=1.0 / float(rows * cols))

        def _fmse(ctx, _p=ins[0], _t=ins[1], _r=rname, _out=outs[0], _kr=k_row, _ks=k_sum):
            _kr(p_in=_to_2d(ctx[_p]), t_in=_to_2d(ctx[_t]), row_sq=ctx[_r])
            _ks(x=ctx[_r].view(1, rows), y=ctx[_out])

        fwd_fn = _fmse

    bwd_fn = None
    if bwd_outs:
        dp_n = bwd_targets[0]
        if dp_n is None or (len(bwd_targets) > 1 and bwd_targets[1] is not None):
            raise NotImplementedError("GPU mse_loss backward expects wrt pred only (not target)")
        bk = _make_mse_bwd(st.cache, sp_p.dtype, sp_t.dtype, st.sg.specs[dp_n].dtype, rows, cols)

        def _bmse(ctx, _p=ins[0], _t=ins[1], _dp=dp_n, _k=bk):
            _k(p_in=_to_2d(ctx[_p]), t_in=_to_2d(ctx[_t]), dp=_to_2d(ctx[_dp]))

        bwd_fn = _bmse
    return fwd_fn, bwd_fn, meta["saved"], extra_fwd_writes, []


def _lower_stop_gradient(st: _GpuLowerState, meta: dict[str, Any]):
    ins, outs = meta["inputs"], meta["outputs"]

    def _fsg(ctx, _x=ins[0], _y=outs[0]):
        ctx[_y].copy_(ctx[_x])

    return _fsg, None, (), [], []


def _lower_linear_logprobs(st: _GpuLowerState, meta: dict[str, Any]):
    from ._linear_xent import (
        choose_chunk_size,
        chunk_spans,
        compile_chunk_logprobs_bwd_cubin,
        compile_chunk_logprobs_fwd_cubin,
        get_chunk_logprobs_kernels,
        run_linear_logprobs_bwd,
        run_linear_logprobs_fwd,
    )

    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta.get("attrs") or {}

    hn, wn, tn = ins[0], ins[1], ins[2]
    sh, sw, stg = st.sg.specs[hn], st.sg.specs[wn], st.sg.specs[tn]
    if sh.dtype != "bfloat16" or sw.dtype != "bfloat16":
        raise TypeError(f"GPU linear_logprobs expects bfloat16 hidden/weight, got {sh.dtype}, {sw.dtype}")
    m, d = int(sh.shape[0]), int(sh.shape[1])
    v = int(sw.shape[0])
    bc = choose_chunk_size(m, v, attrs.get("chunk_size", "auto"))
    spans = chunk_spans(m, bc)
    ign = int(attrs.get("ignore_index", -100))
    temperature = float(attrs.get("temperature", 1.0))
    softcap = float(attrs.get("softcap", 0.0))
    ret_ent = bool(attrs.get("return_entropy", False))

    src_bn = (
        (meta.get("recompute_block_name") or meta.get("fwd_block_name") or bname)
        if phase_mode == "bwd_only"
        else bname
    )
    lse_n = f"_llp_lse_{src_bn}"
    buf_n = f"_llp_buf_{bname}"
    if buf_n not in st.sg.specs:
        st.sg.declare(buf_n, (bc, v), "bfloat16", persistent=False)
    if phase_mode != "bwd_only" and lse_n not in st.sg.specs:
        st.sg.declare(lse_n, (m,), "float32", persistent=False)

    k_fwd_gemm = _make_bf16_gemm(st.cache, "llp_fwd", "bfloat16", "K", "K", bc, v, d)
    if st.precompile_only:
        tgt = str(resolve_target(st.cache.target))
        compile_chunk_logprobs_fwd_cubin(tgt, stg.dtype, st.cache.allow_spill)
        compile_chunk_logprobs_bwd_cubin(tgt, stg.dtype, st.cache.allow_spill)
        nk_fwd = nk_bwd = None
    else:
        nk_fwd, nk_bwd = get_chunk_logprobs_kernels(st.cache.target, stg.dtype, st.cache.allow_spill)

    lp_out = outs[0]
    ent_out = outs[1] if ret_ent else None

    fwd_fn = None
    extra_fwd_writes: list[str] = []
    if phase_mode != "bwd_only":
        extra_fwd_writes.extend([buf_n, lse_n])

        def _fllp(
            ctx,
            _h=hn,
            _w=wn,
            _tg=tn,
            _buf=buf_n,
            _lp=lp_out,
            _lse=lse_n,
            _ent=ent_out,
            _spans=spans,
            _v=v,
            _ign=ign,
            _temp=temperature,
            _sc=softcap,
            _kg=k_fwd_gemm,
            _nkf=nk_fwd,
        ):
            run_linear_logprobs_fwd(
                ctx[_h],
                ctx[_w],
                ctx[_tg],
                buf=ctx[_buf],
                logp=ctx[_lp],
                lse=ctx[_lse],
                entropy=(ctx[_ent] if _ent is not None else None),
                k_fwd_gemm=_kg,
                nk_fwd=_nkf,
                spans=_spans,
                vocab_size=_v,
                ignore_index=_ign,
                temperature=_temp,
                softcap=_sc,
            )

        fwd_fn = _fllp

    saved = tuple(dict.fromkeys((*meta["saved"], lse_n)))
    bwd_fn = None
    extra_bwd_writes: list[str] = []
    if bwd_outs:
        dlp_key = f"d_{_orig_name(lp_out)}"
        dent_key = f"d_{_orig_name(ent_out)}" if ent_out is not None else None
        dlp_n = dlp_key if dlp_key in bwd_ins else None
        dent_n = dent_key if (dent_key is not None and dent_key in bwd_ins) else None
        dh_n = bwd_targets[0] if len(bwd_targets) > 0 else None
        dw_n = bwd_targets[1] if len(bwd_targets) > 1 else None
        extra_bwd_writes.append(buf_n)
        k_dh = (
            _make_bf16_gemm(st.cache, "llp_dh", st.sg.specs[dh_n].dtype, "K", "N", bc, d, v)
            if dh_n is not None
            else None
        )
        k_dw = (
            _make_bf16_gemm(st.cache, "llp_dw", st.sg.specs[dw_n].dtype, "M", "N", v, d, bc, accum=False)
            if dw_n is not None
            else None
        )
        k_dw_acc = (
            _make_bf16_gemm(st.cache, "llp_dw", st.sg.specs[dw_n].dtype, "M", "N", v, d, bc, accum=True)
            if (dw_n is not None and len(spans) > 1)
            else None
        )

        def _bllp(
            ctx,
            _h=hn,
            _w=wn,
            _tg=tn,
            _buf=buf_n,
            _lse=lse_n,
            _ent=ent_out,
            _dlp=dlp_n,
            _dent=dent_n,
            _dh=dh_n,
            _dw=dw_n,
            _spans=spans,
            _v=v,
            _ign=ign,
            _temp=temperature,
            _sc=softcap,
            _kg=k_fwd_gemm,
            _nkb=nk_bwd,
            _kdh=k_dh,
            _kdw=k_dw,
            _kdw_acc=k_dw_acc,
        ):
            run_linear_logprobs_bwd(
                ctx[_h],
                ctx[_w],
                ctx[_tg],
                buf=ctx[_buf],
                lse=ctx[_lse],
                entropy=(ctx[_ent] if (_ent is not None and _dent is not None) else None),
                d_logp=(ctx[_dlp] if _dlp is not None else None),
                d_entropy=(ctx[_dent] if _dent is not None else None),
                d_hidden=(ctx[_dh] if _dh is not None else None),
                d_weight=(ctx[_dw] if _dw is not None else None),
                k_fwd_gemm=_kg,
                nk_bwd=_nkb,
                k_dh=_kdh,
                k_dw=_kdw,
                k_dw_acc=_kdw_acc,
                spans=_spans,
                vocab_size=_v,
                ignore_index=_ign,
                temperature=_temp,
                softcap=_sc,
            )

        bwd_fn = _bllp

    return fwd_fn, bwd_fn, saved, extra_fwd_writes, extra_bwd_writes


def _lower_mamba2_ssd_chunk_scan(st: _GpuLowerState, meta: dict[str, Any]):
    from ..ptx import compile_ptx_to_cubin
    from ..ssm import (
        SSDBwdWorkspace,
        SSDWorkspace,
        mamba2_ssd_chunk_scan as _ssd_fwd,
        mamba2_ssd_chunk_scan_bwd as _ssd_bwd,
        ssd_bwd_db_ptx,
        ssd_bwd_dc_ptx,
        ssd_bwd_dcb_ptx,
        ssd_bwd_ddt_dA_ptx,
        ssd_bwd_dh_local_ptx,
        ssd_bwd_dx_ptx,
        ssd_bwd_reduce_head_ptx,
        ssd_bwd_state_passing_ptx,
        ssd_bwd_z_gate_ptx,
        ssd_chunk_cb_ptx,
        ssd_chunk_cumsum_ptx,
        ssd_chunk_scan_output_ptx,
        ssd_chunk_state_ptx,
        ssd_state_passing_ptx,
    )
    from ..ssm._fwd import _validate_f32_or_bf16, _validate_ssd_dims

    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta.get("attrs") or {}

    xn, dtn, an, bn, cn = ins[0], ins[1], ins[2], ins[3], ins[4]
    idx_D = attrs.get("idx_D")
    idx_z = attrs.get("idx_z")
    idx_db = attrs.get("idx_dt_bias")
    idx_init = attrs.get("idx_init")
    dn = ins[idx_D] if idx_D is not None else None
    zn = ins[idx_z] if idx_z is not None else None
    dbn = ins[idx_db] if idx_db is not None else None
    initn = ins[idx_init] if idx_init is not None else None

    sx, sdt, sa, sb, sc = (
        st.sg.specs[xn],
        st.sg.specs[dtn],
        st.sg.specs[an],
        st.sg.specs[bn],
        st.sg.specs[cn],
    )
    B, T, H, P = (int(v) for v in sx.shape)
    G, N = int(sb.shape[2]), int(sb.shape[3])
    Q = int(attrs.get("chunk_size", 64))
    B, T, H, G, P, N, Q, nchunks = _validate_ssd_dims(B, T, H, G, P, N, Q, "GPU mamba2_ssd_chunk_scan")
    if sx.dtype != "bfloat16" or sb.dtype != "bfloat16" or sc.dtype != "bfloat16":
        raise TypeError(
            f"GPU mamba2_ssd_chunk_scan expects bfloat16 x/B/C, got {sx.dtype}/{sb.dtype}/{sc.dtype}"
        )
    if sa.dtype != "float32":
        raise TypeError(f"GPU mamba2_ssd_chunk_scan expects float32 A, got {sa.dtype}")
    _validate_f32_or_bf16(sdt.dtype, "dt", "GPU mamba2_ssd_chunk_scan")
    if zn is not None and st.sg.specs[zn].dtype != "bfloat16":
        raise TypeError(f"GPU mamba2_ssd_chunk_scan expects bfloat16 z, got {st.sg.specs[zn].dtype}")
    if dn is not None:
        _validate_f32_or_bf16(st.sg.specs[dn].dtype, "D", "GPU mamba2_ssd_chunk_scan")
    if dbn is not None:
        _validate_f32_or_bf16(st.sg.specs[dbn].dtype, "dt_bias", "GPU mamba2_ssd_chunk_scan")
    if initn is not None and st.sg.specs[initn].dtype != "float32":
        raise TypeError(
            f"GPU mamba2_ssd_chunk_scan expects float32 initial_states, got {st.sg.specs[initn].dtype}"
        )
    dt_softplus = bool(attrs.get("dt_softplus", False))
    dt_limit = tuple(float(v) for v in attrs.get("dt_limit", (0.0, float("inf"))))
    has_D = dn is not None
    has_z = zn is not None
    has_db = dbn is not None
    has_init = initn is not None
    d_dt = st.sg.specs[dn].dtype if dn is not None else "float32"
    db_dt = st.sg.specs[dbn].dtype if dbn is not None else "float32"
    has_dt_lim = dt_limit != (0.0, float("inf"))

    def _decl(nm: str, shp: tuple[int, ...], dt: str) -> str:
        if nm not in st.sg.specs:
            st.sg.declare(nm, shp, dt, persistent=False)
        return nm

    fwd_fn = None
    extra_fwd_writes: list[str] = []
    if phase_mode != "bwd_only":
        f_dt = _decl(f"_ssd_f_dt_{bname}", (B, nchunks, H, Q), "float32")
        f_da = _decl(f"_ssd_f_da_{bname}", (B, nchunks, H, Q), "float32")
        f_cs = _decl(f"_ssd_f_cs_{bname}", (B, nchunks, H, P, N), "float32")
        f_cb = _decl(f"_ssd_f_cb_{bname}", (B, nchunks, G, Q, Q), "float32")
        extra_fwd_writes.extend([f_dt, f_da, f_cs, f_cb])

        if st.precompile_only:
            tgt = str(resolve_target(st.cache.target))
            for ptx_src in (
                ssd_chunk_cumsum_ptx(
                    tgt,
                    chunk_size=Q,
                    dt_dtype=sdt.dtype,
                    has_dt_bias=has_db,
                    dt_bias_dtype=db_dt,
                    dt_softplus=dt_softplus,
                    has_dt_limit=has_dt_lim,
                ),
                ssd_chunk_state_ptx(tgt, chunk_size=Q, headdim=P, dstate=N),
                ssd_state_passing_ptx(tgt),
                ssd_chunk_cb_ptx(tgt, chunk_size=Q, dstate=N),
                ssd_chunk_scan_output_ptx(
                    tgt,
                    chunk_size=Q,
                    headdim=P,
                    dstate=N,
                    has_D=has_D,
                    d_dtype=d_dt,
                    has_z=has_z,
                ),
            ):
                compile_ptx_to_cubin(ptx_src, target=tgt, allow_spill=st.cache.allow_spill, lint=True)

        def _fssd(
            ctx,
            _x=xn,
            _dt=dtn,
            _A=an,
            _B=bn,
            _C=cn,
            _D=dn,
            _z=zn,
            _db=dbn,
            _init=initn,
            _out=outs[0],
            _w_dt=f_dt,
            _w_da=f_da,
            _w_cs=f_cs,
            _w_cb=f_cb,
            _dims=(B, T, H, G, P, N, Q),
            _sp=dt_softplus,
            _lim=dt_limit,
            _tgt=st.cache.target,
        ):
            ws = SSDWorkspace(
                batch_size=_dims[0],
                seq_len=_dims[1],
                nheads=_dims[2],
                ngroups=_dims[3],
                headdim=_dims[4],
                dstate=_dims[5],
                chunk_size=_dims[6],
                dt_eff=ctx[_w_dt],
                dA_cumsum=ctx[_w_da],
                chunk_states=ctx[_w_cs],
                cb=ctx[_w_cb],
            )
            _ssd_fwd(
                ctx[_x],
                ctx[_dt],
                ctx[_A],
                ctx[_B],
                ctx[_C],
                chunk_size=_dims[6],
                D=(ctx[_D] if _D is not None else None),
                z=(ctx[_z] if _z is not None else None),
                dt_bias=(ctx[_db] if _db is not None else None),
                dt_softplus=_sp,
                dt_limit=_lim,
                initial_states=(ctx[_init] if _init is not None else None),
                out=ctx[_out],
                workspace=ws,
                target=_tgt,
            )

        fwd_fn = _fssd

    bwd_fn = None
    extra_bwd_writes: list[str] = []
    if bwd_outs:
        do_n = bwd_ins[0]
        do_bf16 = do_n
        cast_do = None
        if st.sg.specs[do_n].dtype != "bfloat16":
            do_bf16 = st.ensure_bf16_scratch(do_n)
            extra_bwd_writes.append(do_bf16)
            cast_do = _make_cast_2d(st.cache, st.sg.specs[do_n].dtype, "bfloat16", B * T * H, P)

        # Forward intermediates recomputed inside bwd workspace
        bf_dt = _decl(f"_ssd_bf_dt_{bname}", (B, nchunks, H, Q), "float32")
        bf_da = _decl(f"_ssd_bf_da_{bname}", (B, nchunks, H, Q), "float32")
        bf_cs = _decl(f"_ssd_bf_cs_{bname}", (B, nchunks, H, P, N), "float32")
        bf_cb = _decl(f"_ssd_bf_cb_{bname}", (B, nchunks, G, Q, Q), "float32")
        extra_bwd_writes.extend([bf_dt, bf_da, bf_cs, bf_cb])

        pn_blocks = (P * N) // 512
        n_tiles = N // min(N, 64)
        d_tiles = (Q // 32) * (P // min(P, 64))
        bw_map: dict[str, str | None] = {
            "dstates": _decl(f"_ssd_bw_dst_{bname}", (B, nchunks, H, P, N), "float32"),
            "dcb": _decl(f"_ssd_bw_dcb_{bname}", (B, nchunks, G, Q, Q), "float32"),
            "ddA_sp_partials": _decl(f"_ssd_bw_dasp_{bname}", (B, nchunks, H, pn_blocks), "float32"),
            "ddA_intra_0": _decl(f"_ssd_bw_dai0_{bname}", (B, nchunks, H, Q), "float32"),
            "ddA_intra_1": _decl(f"_ssd_bw_dai1_{bname}", (B, nchunks, H, Q), "float32") if Q == 64 else None,
            "ddt_intra_0": _decl(f"_ssd_bw_dti0_{bname}", (B, nchunks, H, Q), "float32"),
            "ddt_intra_1": _decl(f"_ssd_bw_dti1_{bname}", (B, nchunks, H, 32), "float32") if Q == 64 else None,
            "ddA_inter_partials": _decl(f"_ssd_bw_daip_{bname}", (B, nchunks, H, n_tiles, Q), "float32"),
            "ddt_state_partials": _decl(f"_ssd_bw_dtsp_{bname}", (B, nchunks, H, n_tiles, Q), "float32"),
            "dA_chunk_partials": _decl(f"_ssd_bw_dacp_{bname}", (B, nchunks, H), "float32"),
            "ddt_bias_chunk_partials": _decl(f"_ssd_bw_dbcp_{bname}", (B, nchunks, H), "float32"),
            "dx": _decl(f"_ssd_bw_dx_{bname}", (B, T, H, P), "bfloat16"),
            "ddt": _decl(f"_ssd_bw_ddt_{bname}", (B, T, H), sdt.dtype),
            "dA": _decl(f"_ssd_bw_dA_{bname}", (H,), "float32"),
            "dB": _decl(f"_ssd_bw_dB_{bname}", (B, T, G, N), "bfloat16"),
            "dC": _decl(f"_ssd_bw_dC_{bname}", (B, T, G, N), "bfloat16"),
            "ddt_bias": _decl(f"_ssd_bw_ddb_{bname}", (H,), "float32"),
            "dinitial_states": _decl(f"_ssd_bw_dinit_{bname}", (B, H, P, N), "float32") if has_init else None,
            "dD_partials": _decl(f"_ssd_bw_dDp_{bname}", (B, nchunks, H, d_tiles), "float32") if has_D else None,
            "dD": _decl(f"_ssd_bw_dD_{bname}", (H,), "float32") if has_D else None,
            "y_pre": _decl(f"_ssd_bw_ypre_{bname}", (B, T, H, P), "bfloat16") if has_z else None,
            "dy_pre": _decl(f"_ssd_bw_dypre_{bname}", (B, T, H, P), "bfloat16") if has_z else None,
            "dz": _decl(f"_ssd_bw_dz_{bname}", (B, T, H, P), "bfloat16") if has_z else None,
        }
        extra_bwd_writes.extend(nm for nm in bw_map.values() if nm is not None)

        if st.precompile_only:
            tgt = str(resolve_target(st.cache.target))
            bwd_ptxs = [
                ssd_bwd_dh_local_ptx(tgt, chunk_size=Q, headdim=P, dstate=N),
                ssd_bwd_state_passing_ptx(tgt),
                ssd_bwd_dcb_ptx(tgt, chunk_size=Q, headdim=P),
                ssd_bwd_dx_ptx(tgt, chunk_size=Q, headdim=P, dstate=N, has_D=has_D, d_dtype=d_dt),
                ssd_bwd_dc_ptx(tgt, chunk_size=Q, headdim=P, dstate=N),
                ssd_bwd_db_ptx(tgt, chunk_size=Q, headdim=P, dstate=N),
                ssd_bwd_ddt_dA_ptx(
                    tgt,
                    chunk_size=Q,
                    dt_dtype=sdt.dtype,
                    has_dt_bias=has_db,
                    dt_bias_dtype=db_dt,
                    dt_softplus=dt_softplus,
                    has_dt_limit=has_dt_lim,
                    n_tiles=n_tiles,
                ),
                ssd_bwd_reduce_head_ptx(tgt, has_dt_bias=has_db, has_D=has_D),
            ]
            if phase_mode == "bwd_only":
                bwd_ptxs.extend(
                    [
                        ssd_chunk_cumsum_ptx(
                            tgt,
                            chunk_size=Q,
                            dt_dtype=sdt.dtype,
                            has_dt_bias=has_db,
                            dt_bias_dtype=db_dt,
                            dt_softplus=dt_softplus,
                            has_dt_limit=has_dt_lim,
                        ),
                        ssd_chunk_state_ptx(tgt, chunk_size=Q, headdim=P, dstate=N),
                        ssd_state_passing_ptx(tgt),
                        ssd_chunk_cb_ptx(tgt, chunk_size=Q, dstate=N),
                    ]
                )
            if has_z:
                bwd_ptxs.append(
                    ssd_chunk_scan_output_ptx(
                        tgt,
                        chunk_size=Q,
                        headdim=P,
                        dstate=N,
                        has_D=has_D,
                        d_dtype=d_dt,
                        has_z=False,
                    )
                )
                bwd_ptxs.append(ssd_bwd_z_gate_ptx(tgt))
            for ptx_src in bwd_ptxs:
                compile_ptx_to_cubin(ptx_src, target=tgt, allow_spill=st.cache.allow_spill, lint=True)

        # Build copy/cast actions from SSDBwdWorkspace outputs into autograd gradient targets
        slot_pairs: list[tuple[int | None, str]] = [
            (0, "dx"),
            (1, "ddt"),
            (2, "dA"),
            (3, "dB"),
            (4, "dC"),
            (idx_D, "dD"),
            (idx_z, "dz"),
            (idx_db, "ddt_bias"),
            (idx_init, "dinitial_states"),
        ]
        copy_actions: list[tuple[str, str, Any]] = []
        for slot, wkey in slot_pairs:
            if slot is None or slot >= len(bwd_targets) or bwd_targets[slot] is None:
                continue
            dst_n = bwd_targets[slot]
            src_n = bw_map[wkey]
            assert src_n is not None and dst_n is not None
            sp_src, sp_dst = st.sg.specs[src_n], st.sg.specs[dst_n]
            if sp_src.dtype == sp_dst.dtype:
                copy_actions.append((src_n, dst_n, None))
            else:
                rows = int(math.prod(sp_dst.shape[:-1])) if len(sp_dst.shape) > 1 else 1
                cols = int(sp_dst.shape[-1])
                ck = _make_cast_2d(st.cache, sp_src.dtype, sp_dst.dtype, rows, cols)
                copy_actions.append((src_n, dst_n, ck))

        def _bssd(
            ctx,
            _x=xn,
            _dt=dtn,
            _A=an,
            _B=bn,
            _C=cn,
            _D=dn,
            _z=zn,
            _db=dbn,
            _init=initn,
            _do=do_n,
            _do16=do_bf16,
            _cdo=cast_do,
            _bf=(bf_dt, bf_da, bf_cs, bf_cb),
            _bw=bw_map,
            _acts=tuple(copy_actions),
            _dims=(B, T, H, G, P, N, Q),
            _dt_dt=sdt.dtype,
            _flags=(has_D, has_z, dt_softplus),
            _lim=dt_limit,
            _tgt=st.cache.target,
        ):
            if _cdo is not None:
                _cdo(x=_to_2d(ctx[_do]), y=_to_2d(ctx[_do16]))
            ws = SSDWorkspace(
                batch_size=_dims[0],
                seq_len=_dims[1],
                nheads=_dims[2],
                ngroups=_dims[3],
                headdim=_dims[4],
                dstate=_dims[5],
                chunk_size=_dims[6],
                dt_eff=ctx[_bf[0]],
                dA_cumsum=ctx[_bf[1]],
                chunk_states=ctx[_bf[2]],
                cb=ctx[_bf[3]],
            )
            bws = SSDBwdWorkspace(
                batch_size=_dims[0],
                seq_len=_dims[1],
                nheads=_dims[2],
                ngroups=_dims[3],
                headdim=_dims[4],
                dstate=_dims[5],
                chunk_size=_dims[6],
                dt_dtype=_dt_dt,
                has_D=_flags[0],
                has_z=_flags[1],
                **{k: (ctx[v] if v is not None else None) for k, v in _bw.items()},
            )
            _ssd_bwd(
                ctx[_do16],
                ctx[_x],
                ctx[_dt],
                ctx[_A],
                ctx[_B],
                ctx[_C],
                chunk_size=_dims[6],
                D=(ctx[_D] if _D is not None else None),
                z=(ctx[_z] if _z is not None else None),
                dt_bias=(ctx[_db] if _db is not None else None),
                dt_softplus=_flags[2],
                dt_limit=_lim,
                initial_states=(ctx[_init] if _init is not None else None),
                workspace=ws,
                bwd_workspace=bws,
                target=_tgt,
            )
            for src_n, dst_n, ck in _acts:
                if ck is not None:
                    ck(x=_to_2d(ctx[src_n]), y=_to_2d(ctx[dst_n]))
                else:
                    ctx[dst_n].copy_(ctx[src_n])

        bwd_fn = _bssd

    return fwd_fn, bwd_fn, meta["saved"], extra_fwd_writes, extra_bwd_writes


# ---------------------------------------------------------------------------
# Pure-PTX 8.8 / 9.5 Zero-Spill Sequence & Channel Helpers (0 atomics, 0 allocs)
# ---------------------------------------------------------------------------

_SEQ_FP32_OR_BF16 = ("float32", "bfloat16")


def _seq_ptx_version(target: str) -> str:
    tgt = str(target).strip()
    if not tgt:
        raise ValueError("target must be a non-empty SM architecture string")
    return "9.5" if tgt.startswith(("sm_107", "sm_110")) else "8.8"


def _seq_elem_shift(dt: str) -> int:
    if dt == "float32":
        return 2
    if dt == "bfloat16":
        return 1
    raise TypeError(f"sleek.autograd GPU sequence op: unsupported dtype {dt!r} (expected float32 or bfloat16)")


def _seq_check_dt(dt: str, name: str, op_name: str) -> str:
    if dt not in _SEQ_FP32_OR_BF16:
        raise TypeError(f"GPU {op_name} expects {name} in {_SEQ_FP32_OR_BF16}, got {dt!r}")
    return dt


def _seq_raw_copy_or_cvt(in_dt: str, out_dt: str, sptr: str, dptr: str) -> tuple[list[str], list[str], list[str]]:
    """Return ``(reg_decls, copy_lines, zero_lines)`` for element copy/cast and zero fill."""
    if in_dt == out_dt:
        if in_dt == "float32":
            return (
                ["    .reg .b32 %r_val;"],
                [
                    f"    ld.global.b32 %r_val, [{sptr}];",
                    f"    st.global.b32 [{dptr}], %r_val;",
                ],
                [
                    "    mov.b32 %r_val, 0;",
                    f"    st.global.b32 [{dptr}], %r_val;",
                ],
            )
        return (
            ["    .reg .u16 %h_val;"],
            [
                f"    ld.global.u16 %h_val, [{sptr}];",
                f"    st.global.u16 [{dptr}], %h_val;",
            ],
            [
                "    mov.u16 %h_val, 0;",
                f"    st.global.u16 [{dptr}], %h_val;",
            ],
        )
    return (
        ["    .reg .f32 %f_val;", "    .reg .b16 %h0;"],
        [*emit_ld_elem(in_dt, "%f_val", sptr, "%h0"), *emit_st_elem(out_dt, "%f_val", dptr, "%h0")],
        ["    mov.f32 %f_val, 0f00000000;", *emit_st_elem(out_dt, "%f_val", dptr, "%h0")],
    )


def _resize_last_dim_ptx(target: str, *, in_dtype: str, out_dtype: str) -> tuple[str, str]:
    """Emit pure-PTX 8.8/9.5 zero-spill last-axis zero-pad or slice kernel."""
    ptx_ver = _seq_ptx_version(target)
    in_sh = _seq_elem_shift(in_dtype)
    out_sh = _seq_elem_shift(out_dtype)
    kname = f"sleek_resize_last_dim_{in_dtype}_{out_dtype}"
    val_decls, copy_lines, zero_lines = _seq_raw_copy_or_cvt(in_dtype, out_dtype, "%rd_sptr", "%rd_dptr")
    lines = [
        f".version {ptx_ver}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_in,",
        "    .param .u64 p_out,",
        "    .param .u32 p_d_in,",
        "    .param .u32 p_d_out",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_zero;",
        "    .reg .u32 %r_row, %r_bx, %r_tid, %r_col, %r_din, %r_dout;",
        "    .reg .u64 %rd_col, %rd_off, %rd_in, %rd_out, %rd_sptr, %rd_dptr;",
        *val_decls,
        "",
        "    mov.u32 %r_row, %ctaid.x;",
        "    mov.u32 %r_bx, %ctaid.y;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_col, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_dout, [p_d_out];",
        "    setp.ge.u32 %p_oob, %r_col, %r_dout;",
        "    @%p_oob bra DONE;",
        "",
        "    cvt.u64.u32 %rd_col, %r_col;",
        "    mul.wide.u32 %rd_off, %r_row, %r_dout;",
        "    add.u64 %rd_off, %rd_off, %rd_col;",
        f"    shl.b64 %rd_off, %rd_off, {out_sh};",
        "    ld.param.u64 %rd_out, [p_out];",
        "    add.u64 %rd_dptr, %rd_out, %rd_off;",
        "",
        "    ld.param.u32 %r_din, [p_d_in];",
        "    setp.ge.u32 %p_zero, %r_col, %r_din;",
        "    @%p_zero bra WRITE_ZERO;",
        "",
        "    mul.wide.u32 %rd_off, %r_row, %r_din;",
        "    add.u64 %rd_off, %rd_off, %rd_col;",
        f"    shl.b64 %rd_off, %rd_off, {in_sh};",
        "    ld.param.u64 %rd_in, [p_in];",
        "    add.u64 %rd_sptr, %rd_in, %rd_off;",
        *copy_lines,
        "    bra DONE;",
        "",
        "WRITE_ZERO:",
        *zero_lines,
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _l2_normalize_fwd_ptx(target: str, *, in_dtype: str, out_dtype: str) -> tuple[str, str]:
    """Emit pure-PTX 8.8/9.5 zero-spill 256-thread CTA-per-row L2 normalization forward kernel."""
    ptx_ver = _seq_ptx_version(target)
    in_sh = _seq_elem_shift(in_dtype)
    out_sh = _seq_elem_shift(out_dtype)
    need_h16 = "bfloat16" in (in_dtype, out_dtype)
    kname = f"sleek_l2_norm_fwd_{in_dtype}_{out_dtype}"
    lines = [
        f".version {ptx_ver}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_y,",
        "    .param .u32 p_D,",
        "    .param .f32 p_eps",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_x2[8];",
        "    .reg .pred %p_done, %p_l0;",
        "    .reg .u32 %r_row, %r_tid, %r_D, %r_d, %lane, %warp;",
        "    .reg .u64 %rd_x, %rd_y, %rd_base, %rd_x_row, %rd_y_row, %rd_d64, %rd_off, %rd_ptr, %tmp_rd0, %p_off;",
        "    .reg .f32 %f_eps, %f_acc, %f_x, %f_nrm, %f_invn, %f_y, %sh;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    mov.u32 %r_row, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %r_D, [p_D];",
        "    ld.param.f32 %f_eps, [p_eps];",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_y, [p_y];",
        "",
        "    mul.wide.u32 %rd_base, %r_row, %r_D;",
        f"    shl.b64 %rd_off, %rd_base, {in_sh};",
        "    add.u64 %rd_x_row, %rd_x, %rd_off;",
        f"    shl.b64 %rd_off, %rd_base, {out_sh};",
        "    add.u64 %rd_y_row, %rd_y, %rd_off;",
        "",
        "    mov.f32 %f_acc, 0f00000000;",
        "    mov.u32 %r_d, %r_tid;",
        "LOOP_NORM:",
        "    setp.ge.u32 %p_done, %r_d, %r_D;",
        "    @%p_done bra END_NORM;",
        "    cvt.u64.u32 %rd_d64, %r_d;",
        f"    shl.b64 %rd_off, %rd_d64, {in_sh};",
        "    add.u64 %rd_ptr, %rd_x_row, %rd_off;",
        *emit_ld_elem(in_dtype, "%f_x", "%rd_ptr", "%h0"),
        "    fma.rn.f32 %f_acc, %f_x, %f_x, %f_acc;",
        "    add.u32 %r_d, %r_d, 256;",
        "    bra LOOP_NORM;",
        "END_NORM:",
        *emit_cta_reduce_sum_256("%f_acc", "sm_x2", label="AFTER_L2_FWD_RED"),
        "    add.f32 %f_acc, %f_acc, %f_eps;",
        "    sqrt.rn.f32 %f_nrm, %f_acc;",
        "    div.rn.f32 %f_invn, 0f3F800000, %f_nrm;",
        "",
        "    mov.u32 %r_d, %r_tid;",
        "LOOP_OUT:",
        "    setp.ge.u32 %p_done, %r_d, %r_D;",
        "    @%p_done bra DONE;",
        "    cvt.u64.u32 %rd_d64, %r_d;",
        f"    shl.b64 %rd_off, %rd_d64, {in_sh};",
        "    add.u64 %rd_ptr, %rd_x_row, %rd_off;",
        *emit_ld_elem(in_dtype, "%f_x", "%rd_ptr", "%h0"),
        "    mul.f32 %f_y, %f_x, %f_invn;",
        f"    shl.b64 %rd_off, %rd_d64, {out_sh};",
        "    add.u64 %rd_ptr, %rd_y_row, %rd_off;",
        *emit_st_elem(out_dtype, "%f_y", "%rd_ptr", "%h0"),
        "    add.u32 %r_d, %r_d, 256;",
        "    bra LOOP_OUT;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _l2_normalize_bwd_ptx(target: str, *, x_dtype: str, dy_dtype: str, dx_dtype: str) -> tuple[str, str]:
    """Emit pure-PTX 8.8/9.5 zero-spill 256-thread CTA-per-row L2 normalization backward kernel."""
    ptx_ver = _seq_ptx_version(target)
    x_sh = _seq_elem_shift(x_dtype)
    dy_sh = _seq_elem_shift(dy_dtype)
    dx_sh = _seq_elem_shift(dx_dtype)
    need_h16 = "bfloat16" in (x_dtype, dy_dtype, dx_dtype)
    kname = f"sleek_l2_norm_bwd_{x_dtype}_{dy_dtype}_{dx_dtype}"
    lines = [
        f".version {ptx_ver}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_dy,",
        "    .param .u64 p_dx,",
        "    .param .u32 p_D,",
        "    .param .f32 p_eps",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_x2[8];",
        "    .shared .align 4 .f32 sm_dyx[8];",
        "    .reg .pred %p_done, %p_l0;",
        "    .reg .u32 %r_row, %r_tid, %r_D, %r_d, %lane, %warp;",
        "    .reg .u64 %rd_x, %rd_dy, %rd_dx, %rd_base, %rd_x_row, %rd_dy_row, %rd_dx_row;",
        "    .reg .u64 %rd_d64, %rd_off, %rd_ptr, %tmp_rd0, %p_off;",
        "    .reg .f32 %f_eps, %f_x2, %f_dyx, %f_x, %f_dy, %f_nrm, %f_invn, %f_dot, %f_y, %f_ny, %f_t, %f_dx, %sh;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    mov.u32 %r_row, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %r_D, [p_D];",
        "    ld.param.f32 %f_eps, [p_eps];",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_dy, [p_dy];",
        "    ld.param.u64 %rd_dx, [p_dx];",
        "",
        "    mul.wide.u32 %rd_base, %r_row, %r_D;",
        f"    shl.b64 %rd_off, %rd_base, {x_sh};",
        "    add.u64 %rd_x_row, %rd_x, %rd_off;",
        f"    shl.b64 %rd_off, %rd_base, {dy_sh};",
        "    add.u64 %rd_dy_row, %rd_dy, %rd_off;",
        f"    shl.b64 %rd_off, %rd_base, {dx_sh};",
        "    add.u64 %rd_dx_row, %rd_dx, %rd_off;",
        "",
        "    mov.f32 %f_x2, 0f00000000;",
        "    mov.f32 %f_dyx, 0f00000000;",
        "    mov.u32 %r_d, %r_tid;",
        "LOOP_PASS1:",
        "    setp.ge.u32 %p_done, %r_d, %r_D;",
        "    @%p_done bra END_PASS1;",
        "    cvt.u64.u32 %rd_d64, %r_d;",
        f"    shl.b64 %rd_off, %rd_d64, {x_sh};",
        "    add.u64 %rd_ptr, %rd_x_row, %rd_off;",
        *emit_ld_elem(x_dtype, "%f_x", "%rd_ptr", "%h0"),
        f"    shl.b64 %rd_off, %rd_d64, {dy_sh};",
        "    add.u64 %rd_ptr, %rd_dy_row, %rd_off;",
        *emit_ld_elem(dy_dtype, "%f_dy", "%rd_ptr", "%h0"),
        "    fma.rn.f32 %f_x2, %f_x, %f_x, %f_x2;",
        "    fma.rn.f32 %f_dyx, %f_dy, %f_x, %f_dyx;",
        "    add.u32 %r_d, %r_d, 256;",
        "    bra LOOP_PASS1;",
        "END_PASS1:",
        *emit_cta_reduce_sum_256("%f_x2", "sm_x2", label="AFTER_L2_BWD_X2"),
        *emit_cta_reduce_sum_256("%f_dyx", "sm_dyx", label="AFTER_L2_BWD_DYX"),
        "    add.f32 %f_x2, %f_x2, %f_eps;",
        "    sqrt.rn.f32 %f_nrm, %f_x2;",
        "    div.rn.f32 %f_invn, 0f3F800000, %f_nrm;",
        "    mul.f32 %f_dot, %f_dyx, %f_invn;",
        "",
        "    mov.u32 %r_d, %r_tid;",
        "LOOP_PASS2:",
        "    setp.ge.u32 %p_done, %r_d, %r_D;",
        "    @%p_done bra DONE;",
        "    cvt.u64.u32 %rd_d64, %r_d;",
        f"    shl.b64 %rd_off, %rd_d64, {x_sh};",
        "    add.u64 %rd_ptr, %rd_x_row, %rd_off;",
        *emit_ld_elem(x_dtype, "%f_x", "%rd_ptr", "%h0"),
        f"    shl.b64 %rd_off, %rd_d64, {dy_sh};",
        "    add.u64 %rd_ptr, %rd_dy_row, %rd_off;",
        *emit_ld_elem(dy_dtype, "%f_dy", "%rd_ptr", "%h0"),
        "    mul.f32 %f_y, %f_x, %f_invn;",
        "    neg.f32 %f_ny, %f_y;",
        "    fma.rn.f32 %f_t, %f_ny, %f_dot, %f_dy;",
        "    mul.f32 %f_dx, %f_t, %f_invn;",
        f"    shl.b64 %rd_off, %rd_d64, {dx_sh};",
        "    add.u64 %rd_ptr, %rd_dx_row, %rd_off;",
        *emit_st_elem(dx_dtype, "%f_dx", "%rd_ptr", "%h0"),
        "    add.u32 %r_d, %r_d, 256;",
        "    bra LOOP_PASS2;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _causal_shift_ptx(
    target: str,
    *,
    direction: str,
    in_dtype: str,
    out_dtype: str,
    has_doc_id: bool,
) -> tuple[str, str]:
    """Emit pure-PTX 8.8/9.5 zero-spill lag-1 right-shift (fwd) or left-shift (bwd) kernel."""
    ptx_ver = _seq_ptx_version(target)
    in_sh = _seq_elem_shift(in_dtype)
    out_sh = _seq_elem_shift(out_dtype)
    doc_tag = "_doc" if has_doc_id else ""
    kname = f"sleek_causal_shift_{direction}_{in_dtype}_{out_dtype}{doc_tag}"
    val_decls, copy_lines, zero_lines = _seq_raw_copy_or_cvt(in_dtype, out_dtype, "%rd_sptr", "%rd_dptr")
    doc_decls = (
        ["    .reg .pred %p_dneg, %p_dne;", "    .reg .s32 %r_doc0, %r_doc1;", "    .reg .u64 %rd_doc, %rd_tmp;"]
        if has_doc_id
        else []
    )

    if direction == "fwd":
        bound_lines = [
            "    setp.eq.u32 %p_zero, %r_t, 0;",
            "    @%p_zero bra WRITE_ZERO;",
        ]
        doc_lines = (
            [
                "    ld.param.u64 %rd_doc, [p_doc_id];",
                "    cvt.u64.u32 %rd_tmp, %r_bt;",
                "    shl.b64 %rd_tmp, %rd_tmp, 2;",
                "    add.u64 %rd_doc, %rd_doc, %rd_tmp;",
                "    ld.global.s32 %r_doc0, [%rd_doc];",
                "    setp.lt.s32 %p_dneg, %r_doc0, 0;",
                "    @%p_dneg bra WRITE_ZERO;",
                "    sub.u64 %rd_tmp, %rd_doc, 4;",
                "    ld.global.s32 %r_doc1, [%rd_tmp];",
                "    setp.ne.s32 %p_dne, %r_doc1, %r_doc0;",
                "    @%p_dne bra WRITE_ZERO;",
            ]
            if has_doc_id
            else []
        )
        src_bt_line = "    sub.u32 %r_src_bt, %r_bt, 1;"
    else:
        bound_lines = [
            "    add.u32 %r_tmp, %r_t, 1;",
            "    setp.ge.u32 %p_zero, %r_tmp, %r_T;",
            "    @%p_zero bra WRITE_ZERO;",
        ]
        doc_lines = (
            [
                "    ld.param.u64 %rd_doc, [p_doc_id];",
                "    cvt.u64.u32 %rd_tmp, %r_bt;",
                "    shl.b64 %rd_tmp, %rd_tmp, 2;",
                "    add.u64 %rd_doc, %rd_doc, %rd_tmp;",
                "    add.u64 %rd_tmp, %rd_doc, 4;",
                "    ld.global.s32 %r_doc1, [%rd_tmp];",
                "    setp.lt.s32 %p_dneg, %r_doc1, 0;",
                "    @%p_dneg bra WRITE_ZERO;",
                "    ld.global.s32 %r_doc0, [%rd_doc];",
                "    setp.ne.s32 %p_dne, %r_doc0, %r_doc1;",
                "    @%p_dne bra WRITE_ZERO;",
            ]
            if has_doc_id
            else []
        )
        src_bt_line = "    add.u32 %r_src_bt, %r_bt, 1;"

    lines = [
        f".version {ptx_ver}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_in,",
        "    .param .u64 p_doc_id,",
        "    .param .u64 p_out,",
        "    .param .u32 p_T,",
        "    .param .u32 p_D",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_zero;",
        "    .reg .u32 %r_bt, %r_db, %r_tid, %r_d, %r_T, %r_D, %r_b, %r_t, %r_tmp, %r_src_bt;",
        "    .reg .u64 %rd_d, %rd_off, %rd_in, %rd_out, %rd_sptr, %rd_dptr;",
        *val_decls,
        *doc_decls,
        "",
        "    mov.u32 %r_bt, %ctaid.x;",
        "    mov.u32 %r_db, %ctaid.y;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_d, %r_db, 256, %r_tid;",
        "    ld.param.u32 %r_D, [p_D];",
        "    setp.ge.u32 %p_oob, %r_d, %r_D;",
        "    @%p_oob bra DONE;",
        "",
        "    cvt.u64.u32 %rd_d, %r_d;",
        "    mul.wide.u32 %rd_off, %r_bt, %r_D;",
        "    add.u64 %rd_off, %rd_off, %rd_d;",
        f"    shl.b64 %rd_off, %rd_off, {out_sh};",
        "    ld.param.u64 %rd_out, [p_out];",
        "    add.u64 %rd_dptr, %rd_out, %rd_off;",
        "",
        "    ld.param.u32 %r_T, [p_T];",
        "    div.u32 %r_b, %r_bt, %r_T;",
        "    mul.lo.u32 %r_tmp, %r_b, %r_T;",
        "    sub.u32 %r_t, %r_bt, %r_tmp;",
        *bound_lines,
        *doc_lines,
        src_bt_line,
        "    mul.wide.u32 %rd_off, %r_src_bt, %r_D;",
        "    add.u64 %rd_off, %rd_off, %rd_d;",
        f"    shl.b64 %rd_off, %rd_off, {in_sh};",
        "    ld.param.u64 %rd_in, [p_in];",
        "    add.u64 %rd_sptr, %rd_in, %rd_off;",
        *copy_lines,
        "    bra DONE;",
        "",
        "WRITE_ZERO:",
        *zero_lines,
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _reduce_last_ptx(target: str, *, in_dtype: str, out_dtype: str) -> tuple[str, str]:
    """Emit pure-PTX 8.8/9.5 zero-spill 256-thread CTA-per-row scaled last-axis reduction kernel."""
    ptx_ver = _seq_ptx_version(target)
    in_sh = _seq_elem_shift(in_dtype)
    out_sh = _seq_elem_shift(out_dtype)
    need_h16 = "bfloat16" in (in_dtype, out_dtype)
    kname = f"sleek_reduce_last_{in_dtype}_{out_dtype}"
    lines = [
        f".version {ptx_ver}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_in,",
        "    .param .u64 p_out,",
        "    .param .u32 p_D,",
        "    .param .f32 p_scale",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_red[8];",
        "    .reg .pred %p_done, %p_l0, %p_t0;",
        "    .reg .u32 %r_row, %r_tid, %r_D, %r_d, %lane, %warp;",
        "    .reg .u64 %rd_in, %rd_out, %rd_row_base, %rd_off, %rd_ptr, %tmp_rd0, %p_off;",
        "    .reg .f32 %f_acc, %f_v, %f_sc, %sh;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    mov.u32 %r_row, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %r_D, [p_D];",
        "    ld.param.u64 %rd_in, [p_in];",
        "    mul.wide.u32 %rd_row_base, %r_row, %r_D;",
        f"    shl.b64 %rd_row_base, %rd_row_base, {in_sh};",
        "    add.u64 %rd_row_base, %rd_in, %rd_row_base;",
        "",
        "    mov.f32 %f_acc, 0f00000000;",
        "    mov.u32 %r_d, %r_tid;",
        "LOOP_D:",
        "    setp.ge.u32 %p_done, %r_d, %r_D;",
        "    @%p_done bra END_D;",
        "    cvt.u64.u32 %rd_off, %r_d;",
        f"    shl.b64 %rd_off, %rd_off, {in_sh};",
        "    add.u64 %rd_ptr, %rd_row_base, %rd_off;",
        *emit_ld_elem(in_dtype, "%f_v", "%rd_ptr", "%h0"),
        "    add.f32 %f_acc, %f_acc, %f_v;",
        "    add.u32 %r_d, %r_d, 256;",
        "    bra LOOP_D;",
        "END_D:",
        *emit_cta_reduce_sum_256("%f_acc", "sm_red", label="AFTER_RED_LAST"),
        "    setp.eq.u32 %p_t0, %r_tid, 0;",
        "    @!%p_t0 bra DONE;",
        "    ld.param.f32 %f_sc, [p_scale];",
        "    mul.f32 %f_acc, %f_acc, %f_sc;",
        "    ld.param.u64 %rd_out, [p_out];",
        "    cvt.u64.u32 %rd_off, %r_row;",
        f"    shl.b64 %rd_off, %rd_off, {out_sh};",
        "    add.u64 %rd_ptr, %rd_out, %rd_off;",
        *emit_st_elem(out_dtype, "%f_acc", "%rd_ptr", "%h0"),
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _broadcast_last_ptx(target: str, *, in_dtype: str, out_dtype: str) -> tuple[str, str]:
    """Emit pure-PTX 8.8/9.5 zero-spill row-broadcast scaled backward kernel for ``sum_last``/``mean_last``."""
    ptx_ver = _seq_ptx_version(target)
    in_sh = _seq_elem_shift(in_dtype)
    out_sh = _seq_elem_shift(out_dtype)
    need_h16 = "bfloat16" in (in_dtype, out_dtype)
    kname = f"sleek_broadcast_last_{in_dtype}_{out_dtype}"
    lines = [
        f".version {ptx_ver}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_dy,",
        "    .param .u64 p_dx,",
        "    .param .u32 p_D,",
        "    .param .f32 p_scale",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob;",
        "    .reg .u32 %r_row, %r_bx, %r_tid, %r_col, %r_D;",
        "    .reg .u64 %rd_col, %rd_off, %rd_dy, %rd_dx, %rd_sptr, %rd_dptr;",
        "    .reg .f32 %f_v, %f_sc;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    mov.u32 %r_row, %ctaid.x;",
        "    mov.u32 %r_bx, %ctaid.y;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_col, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_D, [p_D];",
        "    setp.ge.u32 %p_oob, %r_col, %r_D;",
        "    @%p_oob bra DONE;",
        "",
        "    ld.param.u64 %rd_dy, [p_dy];",
        "    cvt.u64.u32 %rd_off, %r_row;",
        f"    shl.b64 %rd_off, %rd_off, {in_sh};",
        "    add.u64 %rd_sptr, %rd_dy, %rd_off;",
        *emit_ld_elem(in_dtype, "%f_v", "%rd_sptr", "%h0"),
        "    ld.param.f32 %f_sc, [p_scale];",
        "    mul.f32 %f_v, %f_v, %f_sc;",
        "",
        "    cvt.u64.u32 %rd_col, %r_col;",
        "    mul.wide.u32 %rd_off, %r_row, %r_D;",
        "    add.u64 %rd_off, %rd_off, %rd_col;",
        f"    shl.b64 %rd_off, %rd_off, {out_sh};",
        "    ld.param.u64 %rd_dx, [p_dx];",
        "    add.u64 %rd_dptr, %rd_dx, %rd_off;",
        *emit_st_elem(out_dtype, "%f_v", "%rd_dptr", "%h0"),
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _compile_or_load_seq_kernel(st: _GpuLowerState, key: tuple[Any, ...], ptx_fn):
    tgt = str(resolve_target(st.cache.target))
    kname, ptx_src = ptx_fn(tgt)
    cache_key = ("seq_ptx", *key, tgt)
    if st.precompile_only:
        compile_ptx_to_cubin(ptx_src, target=tgt, allow_spill=st.cache.allow_spill, lint=True)
        st.cache._cache[cache_key] = None
        return None

    def _compile() -> bytes:
        cubin, _ = compile_ptx_to_cubin(ptx_src, target=tgt, allow_spill=st.cache.allow_spill, lint=True)
        return cubin

    nk = get_native_kernel("autograd_seq", (*key, tgt), kname, _compile)
    st.cache._cache[cache_key] = nk
    return nk


# ---------------------------------------------------------------------------
# GPU Lowering Handlers for Track-1 Sequence / Segment / Channel Autograd Ops
# ---------------------------------------------------------------------------


def _lower_gated_ema_scan(st: _GpuLowerState, meta: dict[str, Any]):
    from ..algorithms._ema import (
        EMABwdWorkspace,
        _classify_p_shape,
        _get_dp_reduce_kernel,
        _get_scan_bwd_kernel,
        _get_scan_fwd_kernel,
        gated_ema_dp_reduce_ptx,
        gated_ema_scan as _ema_fwd,
        gated_ema_scan_bwd as _ema_bwd,
        gated_ema_scan_bwd_ptx,
        gated_ema_scan_ptx,
    )

    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta.get("attrs") or {}

    xn, pn = ins[0], ins[1]
    idx_seg = attrs.get("idx_seg")
    idx_doc = attrs.get("idx_doc")
    idx_cnt = attrs.get("idx_cnt")
    idx_init = attrs.get("idx_init")
    segn = ins[idx_seg] if idx_seg is not None else None
    docn = ins[idx_doc] if idx_doc is not None else None
    cntn = ins[idx_cnt] if idx_cnt is not None else None
    initn = ins[idx_init] if idx_init is not None else None

    sx, sp, so = st.sg.specs[xn], st.sg.specs[pn], st.sg.specs[outs[0]]
    _seq_check_dt(sx.dtype, "x", "gated_ema_scan")
    _seq_check_dt(sp.dtype, "p", "gated_ema_scan")
    _seq_check_dt(so.dtype, "out", "gated_ema_scan")
    B, T, D = (int(v) for v in sx.shape)
    scalar_p = _classify_p_shape(tuple(int(v) for v in sp.shape), B, T, D, "gated_ema_scan (GPU)")
    for opt_name, opt_k in (("seg_starts", segn), ("doc_id", docn), ("count", cntn)):
        if opt_k is not None and st.sg.specs[opt_k].dtype != "int32":
            raise TypeError(f"gated_ema_scan (GPU) expects int32 {opt_name}, got {st.sg.specs[opt_k].dtype}")
    if initn is not None and st.sg.specs[initn].dtype != "float32":
        raise TypeError(f"gated_ema_scan (GPU) expects float32 initial_state, got {st.sg.specs[initn].dtype}")

    def _decl(nm: str, shp: tuple[int, ...], dt: str) -> str:
        if nm not in st.sg.specs:
            st.sg.declare(nm, shp, dt, persistent=False)
        return nm

    tgt = str(resolve_target(st.cache.target))
    fwd_fn = None
    if phase_mode != "bwd_only":
        if st.precompile_only:
            ptx_f = gated_ema_scan_ptx(
                tgt, x_dtype=sx.dtype, p_dtype=sp.dtype, out_dtype=so.dtype, scalar_p=scalar_p
            )
            compile_ptx_to_cubin(ptx_f, target=tgt, allow_spill=st.cache.allow_spill, lint=True)
        else:
            _get_scan_fwd_kernel(tgt, sx.dtype, sp.dtype, so.dtype, scalar_p)

        def _fema(
            ctx,
            _x=xn,
            _p=pn,
            _seg=segn,
            _doc=docn,
            _cnt=cntn,
            _init=initn,
            _out=outs[0],
            _tgt=st.cache.target,
        ):
            _ema_fwd(
                ctx[_x],
                ctx[_p],
                seg_starts=(ctx[_seg] if _seg is not None else None),
                doc_id=(ctx[_doc] if _doc is not None else None),
                count=(ctx[_cnt] if _cnt is not None else None),
                initial_state=(ctx[_init] if _init is not None else None),
                out=ctx[_out],
                target=_tgt,
            )

        fwd_fn = _fema

    bwd_fn = None
    extra_bwd_writes: list[str] = []
    if bwd_outs:
        dx_n = bwd_targets[0] if len(bwd_targets) > 0 else None
        dp_n = bwd_targets[1] if len(bwd_targets) > 1 else None
        dinit_n = bwd_targets[idx_init] if (idx_init is not None and idx_init < len(bwd_targets)) else None
        if dx_n is not None or dp_n is not None or dinit_n is not None:
            dh_n = bwd_ins[0]
            sdh = st.sg.specs[dh_n]
            _seq_check_dt(sdh.dtype, "dh", "gated_ema_scan")
            dx_dst = dx_n
            if dx_dst is None:
                dx_dst = _decl(f"_ema_dx_sink_{bname}", (B, T, D), sx.dtype)
                extra_bwd_writes.append(dx_dst)
            dp_dst = dp_n
            if dp_dst is None:
                dp_dst = _decl(f"_ema_dp_sink_{bname}", sp.shape, sp.dtype)
                extra_bwd_writes.append(dp_dst)
            dinit_dst = dinit_n
            if initn is not None and dinit_dst is None:
                dinit_dst = _decl(f"_ema_dinit_sink_{bname}", (B, D), "float32")
                extra_bwd_writes.append(dinit_dst)
            dp_scr: str | None = None
            if scalar_p:
                n_d_tiles = (D + 127) // 128
                dp_scr = _decl(f"_ema_dpscr_{bname}", (B, T, n_d_tiles), "float32")
                extra_bwd_writes.append(dp_scr)

            dx_dt = _seq_check_dt(st.sg.specs[dx_dst].dtype, "dx", "gated_ema_scan")
            dp_dt = _seq_check_dt(st.sg.specs[dp_dst].dtype, "dp", "gated_ema_scan")
            if dinit_dst is not None and st.sg.specs[dinit_dst].dtype != "float32":
                raise TypeError(
                    f"gated_ema_scan (GPU) expects float32 d_initial_state, got {st.sg.specs[dinit_dst].dtype}"
                )

            if st.precompile_only:
                ptx_b = gated_ema_scan_bwd_ptx(
                    tgt,
                    x_dtype=sx.dtype,
                    p_dtype=sp.dtype,
                    h_dtype=so.dtype,
                    dh_dtype=sdh.dtype,
                    dx_dtype=dx_dt,
                    dp_dtype=dp_dt,
                    scalar_p=scalar_p,
                )
                compile_ptx_to_cubin(ptx_b, target=tgt, allow_spill=st.cache.allow_spill, lint=True)
                if scalar_p:
                    ptx_r = gated_ema_dp_reduce_ptx(tgt, out_dtype=dp_dt)
                    compile_ptx_to_cubin(ptx_r, target=tgt, allow_spill=st.cache.allow_spill, lint=True)
            else:
                _get_scan_bwd_kernel(tgt, sx.dtype, sp.dtype, so.dtype, sdh.dtype, dx_dt, dp_dt, scalar_p)
                if scalar_p:
                    _get_dp_reduce_kernel(tgt, dp_dt)

            def _bema(
                ctx,
                _dh=dh_n,
                _x=xn,
                _p=pn,
                _h=outs[0],
                _seg=segn,
                _doc=docn,
                _cnt=cntn,
                _init=initn,
                _dx=dx_dst,
                _dp=dp_dst,
                _dinit=dinit_dst,
                _scr=dp_scr,
                _dims=(B, T, D),
                _tgt=st.cache.target,
            ):
                ws = (
                    EMABwdWorkspace(
                        batch_size=_dims[0],
                        seq_len=_dims[1],
                        hidden_dim=_dims[2],
                        dp_scratch=ctx[_scr],
                    )
                    if _scr is not None
                    else None
                )
                _ema_bwd(
                    ctx[_dh],
                    ctx[_x],
                    ctx[_p],
                    ctx[_h],
                    seg_starts=(ctx[_seg] if _seg is not None else None),
                    doc_id=(ctx[_doc] if _doc is not None else None),
                    count=(ctx[_cnt] if _cnt is not None else None),
                    initial_state=(ctx[_init] if _init is not None else None),
                    dx=ctx[_dx],
                    dp=ctx[_dp],
                    d_initial_state=(ctx[_dinit] if _dinit is not None else None),
                    workspace=ws,
                    target=_tgt,
                )

            bwd_fn = _bema

    return fwd_fn, bwd_fn, meta["saved"], [], extra_bwd_writes


def _lower_causal_conv1d(st: _GpuLowerState, meta: dict[str, Any]):
    from ..ssm._conv1d import (
        Conv1dBwdWorkspace,
        _get_bwd_dw_kernel,
        _get_bwd_dx_kernel,
        _get_fwd_kernel,
        causal_conv1d as _conv1d_fwd,
        causal_conv1d_bwd as _conv1d_bwd,
        causal_conv1d_bwd_dw_ptx,
        causal_conv1d_bwd_dx_ptx,
        causal_conv1d_fwd_ptx,
    )

    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta.get("attrs") or {}

    xn, wn = ins[0], ins[1]
    idx_bias = attrs.get("idx_bias")
    idx_doc = attrs.get("idx_doc")
    bn = ins[idx_bias] if idx_bias is not None else None
    docn = ins[idx_doc] if idx_doc is not None else None
    silu_f = bool(attrs.get("silu", True))

    sx, sw = st.sg.specs[xn], st.sg.specs[wn]
    x_dt = _seq_check_dt(sx.dtype, "x", "causal_conv1d")
    w_dt = _seq_check_dt(sw.dtype, "weight", "causal_conv1d")
    B, T, D = (int(v) for v in sx.shape)
    K = int(sw.shape[1])
    has_bias = bn is not None
    b_dt = _seq_check_dt(st.sg.specs[bn].dtype, "bias", "causal_conv1d") if bn is not None else w_dt
    has_doc = docn is not None
    if has_doc and st.sg.specs[docn].dtype != "int32":
        raise TypeError(f"GPU causal_conv1d expects int32 doc_id, got {st.sg.specs[docn].dtype}")

    def _decl(nm: str, shp: tuple[int, ...], dt: str) -> str:
        if nm not in st.sg.specs:
            st.sg.declare(nm, shp, dt, persistent=False)
        return nm

    tgt = str(resolve_target(st.cache.target))
    fwd_fn = None
    if phase_mode != "bwd_only":
        if st.precompile_only:
            ptx_f = causal_conv1d_fwd_ptx(
                tgt,
                kernel_size=K,
                dtype=x_dt,
                weight_dtype=w_dt,
                has_bias=has_bias,
                bias_dtype=b_dt,
                silu=silu_f,
                has_doc_id=has_doc,
            )
            compile_ptx_to_cubin(ptx_f, target=tgt, allow_spill=st.cache.allow_spill, lint=True)
        else:
            _get_fwd_kernel(tgt, K, x_dt, w_dt, has_bias, b_dt, silu_f, has_doc)

        def _fconv(
            ctx,
            _x=xn,
            _w=wn,
            _b=bn,
            _doc=docn,
            _out=outs[0],
            _silu=silu_f,
            _tgt=st.cache.target,
        ):
            _conv1d_fwd(
                ctx[_x],
                ctx[_w],
                (ctx[_b] if _b is not None else None),
                silu=_silu,
                doc_id=(ctx[_doc] if _doc is not None else None),
                out=ctx[_out],
                target=_tgt,
            )

        fwd_fn = _fconv

    bwd_fn = None
    extra_bwd_writes: list[str] = []
    if bwd_outs:
        dx_n = bwd_targets[0] if len(bwd_targets) > 0 else None
        dw_n = bwd_targets[1] if len(bwd_targets) > 1 else None
        db_n = bwd_targets[idx_bias] if (idx_bias is not None and idx_bias < len(bwd_targets)) else None
        if dx_n is not None or dw_n is not None or db_n is not None:
            dy_n = bwd_ins[0]
            sdy = st.sg.specs[dy_n]
            dy_src = dy_n
            cast_dy = None
            if sdy.dtype != x_dt:
                dy_src = _decl(f"_conv1d_dy_{bname}", (B, T, D), x_dt)
                extra_bwd_writes.append(dy_src)
                cast_dy = _make_cast_2d(st.cache, sdy.dtype, x_dt, B * T, D)

            ws_dx = dx_n
            cast_dx = None
            if dx_n is None or st.sg.specs[dx_n].dtype != x_dt:
                ws_dx = _decl(f"_conv1d_dx_{bname}", (B, T, D), x_dt)
                extra_bwd_writes.append(ws_dx)
                if dx_n is not None:
                    cast_dx = _make_cast_2d(st.cache, x_dt, st.sg.specs[dx_n].dtype, B * T, D)

            ws_dw = dw_n
            if ws_dw is None:
                ws_dw = _decl(f"_conv1d_dw_sink_{bname}", (D, K), "float32")
                extra_bwd_writes.append(ws_dw)
            ws_db = db_n
            if has_bias and ws_db is None:
                ws_db = _decl(f"_conv1d_db_sink_{bname}", (D,), "float32")
                extra_bwd_writes.append(ws_db)

            dw_dt = _seq_check_dt(st.sg.specs[ws_dw].dtype, "dw", "causal_conv1d")
            db_dt = _seq_check_dt(st.sg.specs[ws_db].dtype, "dbias", "causal_conv1d") if ws_db is not None else "float32"

            if st.precompile_only:
                eff_dx_bias = has_bias and silu_f
                eff_dx_b_dt = b_dt if eff_dx_bias else w_dt
                eff_dw_w_dt = w_dt if silu_f else x_dt
                eff_dw_b_dt = b_dt if (has_bias and silu_f) else eff_dw_w_dt
                for ptx_src in (
                    causal_conv1d_bwd_dx_ptx(
                        tgt,
                        kernel_size=K,
                        dtype=x_dt,
                        weight_dtype=w_dt,
                        has_bias=eff_dx_bias,
                        bias_dtype=eff_dx_b_dt,
                        silu=silu_f,
                        has_doc_id=has_doc,
                    ),
                    causal_conv1d_bwd_dw_ptx(
                        tgt,
                        kernel_size=K,
                        dtype=x_dt,
                        weight_dtype=eff_dw_w_dt,
                        has_bias=has_bias,
                        bias_dtype=eff_dw_b_dt,
                        silu=silu_f,
                        has_doc_id=has_doc,
                        dw_dtype=dw_dt,
                        dbias_dtype=db_dt,
                    ),
                ):
                    compile_ptx_to_cubin(ptx_src, target=tgt, allow_spill=st.cache.allow_spill, lint=True)
            else:
                _get_bwd_dx_kernel(tgt, K, x_dt, w_dt, has_bias, b_dt, silu_f, has_doc)
                _get_bwd_dw_kernel(tgt, K, x_dt, w_dt, has_bias, b_dt, silu_f, has_doc, dw_dt, db_dt)

            def _bconv(
                ctx,
                _dy=dy_n,
                _dy_s=dy_src,
                _cdy=cast_dy,
                _x=xn,
                _w=wn,
                _b=bn,
                _doc=docn,
                _ws_dx=ws_dx,
                _ws_dw=ws_dw,
                _ws_db=ws_db,
                _dx_out=dx_n,
                _cdx=cast_dx,
                _dims=(B, T, D, K),
                _dts=(x_dt, dw_dt, db_dt),
                _has_b=has_bias,
                _silu=silu_f,
                _tgt=st.cache.target,
            ):
                if _cdy is not None:
                    _cdy(x=_to_2d(ctx[_dy]), y=_to_2d(ctx[_dy_s]))
                bws = Conv1dBwdWorkspace(
                    batch_size=_dims[0],
                    seq_len=_dims[1],
                    channels=_dims[2],
                    kernel_size=_dims[3],
                    x_dtype=_dts[0],
                    has_bias=_has_b,
                    dw_dtype=_dts[1],
                    dbias_dtype=_dts[2],
                    dx=ctx[_ws_dx],
                    dw=ctx[_ws_dw],
                    dbias=(ctx[_ws_db] if _ws_db is not None else None),
                )
                _conv1d_bwd(
                    ctx[_dy_s],
                    ctx[_x],
                    ctx[_w],
                    (ctx[_b] if _b is not None else None),
                    silu=_silu,
                    doc_id=(ctx[_doc] if _doc is not None else None),
                    bwd_workspace=bws,
                    target=_tgt,
                )
                if _cdx is not None and _dx_out is not None:
                    _cdx(x=_to_2d(ctx[_ws_dx]), y=_to_2d(ctx[_dx_out]))

            bwd_fn = _bconv

    return fwd_fn, bwd_fn, meta["saved"], [], extra_bwd_writes


def _lower_gather_rows(st: _GpuLowerState, meta: dict[str, Any]):
    import numpy as np

    import sleek

    from ..algorithms._segment import (
        _get_gather_batched_kernel,
        _get_scatter_batched_kernel,
        gather_rows_batched as _gather_fwd,
        gather_rows_batched_ptx,
        scatter_rows_batched as _scatter_bwd,
        scatter_rows_batched_ptx,
    )

    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta.get("attrs") or {}

    xn, posn = ins[0], ins[1]
    idx_cnt = attrs.get("idx_cnt")
    cntn = ins[idx_cnt] if idx_cnt is not None else None

    sx, spos = st.sg.specs[xn], st.sg.specs[posn]
    x_dt = _seq_check_dt(sx.dtype, "x", "gather_rows")
    if spos.dtype != "int32":
        raise TypeError(f"GPU gather_rows expects int32 positions, got {spos.dtype}")
    if cntn is not None and st.sg.specs[cntn].dtype != "int32":
        raise TypeError(f"GPU gather_rows expects int32 count, got {st.sg.specs[cntn].dtype}")
    B, L, D = (int(v) for v in sx.shape)
    M_cap = int(spos.shape[1])

    default_cnt_g = (
        None
        if (cntn is not None or st.precompile_only)
        else sleek.from_numpy(np.full((B,), M_cap, dtype=np.int32)).to(st.device)
    )
    tgt = str(resolve_target(st.cache.target))

    fwd_fn = None
    if phase_mode != "bwd_only":
        if st.precompile_only:
            compile_ptx_to_cubin(
                gather_rows_batched_ptx(tgt, dtype=x_dt),
                target=tgt,
                allow_spill=st.cache.allow_spill,
                lint=True,
            )
        else:
            _get_gather_batched_kernel(tgt, x_dt)

        def _fgather(
            ctx,
            _x=xn,
            _pos=posn,
            _cnt=cntn,
            _dcnt=default_cnt_g,
            _out=outs[0],
            _tgt=st.cache.target,
        ):
            _gather_fwd(
                ctx[_x],
                ctx[_pos],
                (ctx[_cnt] if _cnt is not None else _dcnt),
                out=ctx[_out],
                target=_tgt,
            )

        fwd_fn = _fgather

    bwd_fn = None
    extra_bwd_writes: list[str] = []
    if bwd_outs:
        dx_n = bwd_targets[0] if len(bwd_targets) > 0 else None
        if dx_n is not None:
            dy_n = bwd_ins[0]
            dy_dt = _seq_check_dt(st.sg.specs[dy_n].dtype, "dy", "gather_rows")
            dx_dt = _seq_check_dt(st.sg.specs[dx_n].dtype, "dx", "gather_rows")
            sc_dst = dx_n
            cast_dx = None
            if dy_dt != dx_dt:
                sc_dst = f"_gather_dx_{bname}"
                if sc_dst not in st.sg.specs:
                    st.sg.declare(sc_dst, (B, L, D), dy_dt, persistent=False)
                extra_bwd_writes.append(sc_dst)
                cast_dx = _make_cast_2d(st.cache, dy_dt, dx_dt, B * L, D)

            if st.precompile_only:
                compile_ptx_to_cubin(
                    scatter_rows_batched_ptx(tgt, dtype=dy_dt, accumulate=False),
                    target=tgt,
                    allow_spill=st.cache.allow_spill,
                    lint=True,
                )
            else:
                _get_scatter_batched_kernel(tgt, dy_dt, False)

            def _bgather(
                ctx,
                _dy=dy_n,
                _pos=posn,
                _cnt=cntn,
                _dcnt=default_cnt_g,
                _L=L,
                _dst=sc_dst,
                _dx=dx_n,
                _cdx=cast_dx,
                _tgt=st.cache.target,
            ):
                _scatter_bwd(
                    ctx[_dy],
                    ctx[_pos],
                    (ctx[_cnt] if _cnt is not None else _dcnt),
                    _L,
                    out=ctx[_dst],
                    zero_dst=True,
                    accumulate=False,
                    target=_tgt,
                )
                if _cdx is not None:
                    _cdx(x=_to_2d(ctx[_dst]), y=_to_2d(ctx[_dx]))

            bwd_fn = _bgather

    return fwd_fn, bwd_fn, meta["saved"], [], extra_bwd_writes


def _lower_segment_broadcast(st: _GpuLowerState, meta: dict[str, Any]):
    import numpy as np

    import sleek

    from ..algorithms._segment import (
        _get_segment_broadcast_kernel,
        _get_segment_reduce_add_kernel,
        segment_broadcast as _seg_bcast_fwd,
        segment_broadcast_ptx,
        segment_reduce_add as _seg_red_bwd,
        segment_reduce_add_ptx,
    )

    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta.get("attrs") or {}

    srcn, idxn, csn, cen = ins[0], ins[1], ins[2], ins[3]
    idx_cnt = attrs.get("idx_cnt")
    cntn = ins[idx_cnt] if idx_cnt is not None else None

    ssrc = st.sg.specs[srcn]
    src_dt = _seq_check_dt(ssrc.dtype, "src", "segment_broadcast")
    for m_name, m_k in (("chunk_idx", idxn), ("chunk_starts", csn), ("chunk_ends", cen), ("chunk_counts", cntn)):
        if m_k is not None and st.sg.specs[m_k].dtype != "int32":
            raise TypeError(f"GPU segment_broadcast expects int32 {m_name}, got {st.sg.specs[m_k].dtype}")
    B, M_cap, _D = (int(v) for v in ssrc.shape)

    default_cnt_g = (
        None
        if (cntn is not None or st.precompile_only)
        else sleek.from_numpy(np.full((B,), M_cap, dtype=np.int32)).to(st.device)
    )
    tgt = str(resolve_target(st.cache.target))

    fwd_fn = None
    if phase_mode != "bwd_only":
        if st.precompile_only:
            compile_ptx_to_cubin(
                segment_broadcast_ptx(tgt, dtype=src_dt),
                target=tgt,
                allow_spill=st.cache.allow_spill,
                lint=True,
            )
        else:
            _get_segment_broadcast_kernel(tgt, src_dt)

        def _fsb(ctx, _src=srcn, _idx=idxn, _out=outs[0], _tgt=st.cache.target):
            _seg_bcast_fwd(ctx[_src], ctx[_idx], out=ctx[_out], target=_tgt)

        fwd_fn = _fsb

    bwd_fn = None
    if bwd_outs:
        dsrc_n = bwd_targets[0] if len(bwd_targets) > 0 else None
        if dsrc_n is not None:
            dy_n = bwd_ins[0]
            dy_dt = _seq_check_dt(st.sg.specs[dy_n].dtype, "dy", "segment_broadcast")
            dsrc_dt = _seq_check_dt(st.sg.specs[dsrc_n].dtype, "dsrc", "segment_broadcast")
            if st.precompile_only:
                compile_ptx_to_cubin(
                    segment_reduce_add_ptx(tgt, dtype=dy_dt, out_dtype=dsrc_dt),
                    target=tgt,
                    allow_spill=st.cache.allow_spill,
                    lint=True,
                )
            else:
                _get_segment_reduce_add_kernel(tgt, dy_dt, dsrc_dt)

            def _bsb(
                ctx,
                _dy=dy_n,
                _cs=csn,
                _ce=cen,
                _cnt=cntn,
                _dcnt=default_cnt_g,
                _dsrc=dsrc_n,
                _tgt=st.cache.target,
            ):
                _seg_red_bwd(
                    ctx[_dy],
                    ctx[_cs],
                    ctx[_ce],
                    (ctx[_cnt] if _cnt is not None else _dcnt),
                    out=ctx[_dsrc],
                    target=_tgt,
                )

            bwd_fn = _bsb

    return fwd_fn, bwd_fn, meta["saved"], [], []


def _lower_resize_channels(st: _GpuLowerState, meta: dict[str, Any]):
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    kind = meta["kind"]

    xn, on = ins[0], outs[0]
    sx, so = st.sg.specs[xn], st.sg.specs[on]
    x_dt = _seq_check_dt(sx.dtype, "x", kind)
    o_dt = _seq_check_dt(so.dtype, "out", kind)
    rows = int(math.prod(sx.shape[:-1]))
    d_in = int(sx.shape[-1])
    d_out = int(so.shape[-1])

    fwd_fn = None
    if phase_mode != "bwd_only":
        nk_f = _compile_or_load_seq_kernel(
            st,
            ("resize_last_dim", x_dt, o_dt),
            lambda t: _resize_last_dim_ptx(t, in_dtype=x_dt, out_dtype=o_dt),
        )
        gy_f = (d_out + 255) // 256

        def _fres(ctx, _x=xn, _o=on, _rows=rows, _gy=gy_f, _di=d_in, _do=d_out, _nk=nk_f):
            _nk.launch(
                grid=(_rows, _gy, 1),
                block=(256, 1, 1),
                args=[ctx[_x], ctx[_o], ("u32", _di), ("u32", _do)],
                stream=resolve_stream(ref=ctx[_x]),
            )

        fwd_fn = _fres

    bwd_fn = None
    if bwd_outs:
        dx_n = bwd_targets[0] if len(bwd_targets) > 0 else None
        if dx_n is not None:
            dy_n = bwd_ins[0]
            dy_dt = _seq_check_dt(st.sg.specs[dy_n].dtype, "dy", kind)
            dx_dt = _seq_check_dt(st.sg.specs[dx_n].dtype, "dx", kind)
            nk_b = _compile_or_load_seq_kernel(
                st,
                ("resize_last_dim", dy_dt, dx_dt),
                lambda t: _resize_last_dim_ptx(t, in_dtype=dy_dt, out_dtype=dx_dt),
            )
            gy_b = (d_in + 255) // 256

            def _bres(ctx, _dy=dy_n, _dx=dx_n, _rows=rows, _gy=gy_b, _di=d_out, _do=d_in, _nk=nk_b):
                _nk.launch(
                    grid=(_rows, _gy, 1),
                    block=(256, 1, 1),
                    args=[ctx[_dy], ctx[_dx], ("u32", _di), ("u32", _do)],
                    stream=resolve_stream(ref=ctx[_dy]),
                )

            bwd_fn = _bres

    return fwd_fn, bwd_fn, meta["saved"], [], []


def _lower_l2_normalize(st: _GpuLowerState, meta: dict[str, Any]):
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    eps_f = float((meta.get("attrs") or {}).get("eps", 1e-6))

    xn, on = ins[0], outs[0]
    sx, so = st.sg.specs[xn], st.sg.specs[on]
    x_dt = _seq_check_dt(sx.dtype, "x", "l2_normalize")
    o_dt = _seq_check_dt(so.dtype, "out", "l2_normalize")
    rows = int(math.prod(sx.shape[:-1]))
    d_dim = int(sx.shape[-1])

    fwd_fn = None
    if phase_mode != "bwd_only":
        nk_f = _compile_or_load_seq_kernel(
            st,
            ("l2_norm_fwd", x_dt, o_dt),
            lambda t: _l2_normalize_fwd_ptx(t, in_dtype=x_dt, out_dtype=o_dt),
        )

        def _fl2(ctx, _x=xn, _o=on, _rows=rows, _d=d_dim, _eps=eps_f, _nk=nk_f):
            _nk.launch(
                grid=(_rows, 1, 1),
                block=(256, 1, 1),
                args=[ctx[_x], ctx[_o], ("u32", _d), ("f32", _eps)],
                stream=resolve_stream(ref=ctx[_x]),
            )

        fwd_fn = _fl2

    bwd_fn = None
    if bwd_outs:
        dx_n = bwd_targets[0] if len(bwd_targets) > 0 else None
        if dx_n is not None:
            dy_n = bwd_ins[0]
            dy_dt = _seq_check_dt(st.sg.specs[dy_n].dtype, "dy", "l2_normalize")
            dx_dt = _seq_check_dt(st.sg.specs[dx_n].dtype, "dx", "l2_normalize")
            nk_b = _compile_or_load_seq_kernel(
                st,
                ("l2_norm_bwd", x_dt, dy_dt, dx_dt),
                lambda t: _l2_normalize_bwd_ptx(t, x_dtype=x_dt, dy_dtype=dy_dt, dx_dtype=dx_dt),
            )

            def _bl2(ctx, _x=xn, _dy=dy_n, _dx=dx_n, _rows=rows, _d=d_dim, _eps=eps_f, _nk=nk_b):
                _nk.launch(
                    grid=(_rows, 1, 1),
                    block=(256, 1, 1),
                    args=[ctx[_x], ctx[_dy], ctx[_dx], ("u32", _d), ("f32", _eps)],
                    stream=resolve_stream(ref=ctx[_x]),
                )

            bwd_fn = _bl2

    return fwd_fn, bwd_fn, meta["saved"], [], []


def _lower_causal_shift(st: _GpuLowerState, meta: dict[str, Any]):
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    has_doc = bool((meta.get("attrs") or {}).get("has_doc_id", False))

    xn, on = ins[0], outs[0]
    docn = ins[1] if has_doc else None
    sx, so = st.sg.specs[xn], st.sg.specs[on]
    x_dt = _seq_check_dt(sx.dtype, "x", "causal_shift")
    o_dt = _seq_check_dt(so.dtype, "out", "causal_shift")
    if docn is not None and st.sg.specs[docn].dtype != "int32":
        raise TypeError(f"GPU causal_shift expects int32 doc_id, got {st.sg.specs[docn].dtype}")
    B, T, D = (int(v) for v in sx.shape)
    gx = B * T
    gy = (D + 255) // 256

    fwd_fn = None
    if phase_mode != "bwd_only":
        nk_f = _compile_or_load_seq_kernel(
            st,
            ("causal_shift_fwd", x_dt, o_dt, has_doc),
            lambda t: _causal_shift_ptx(t, direction="fwd", in_dtype=x_dt, out_dtype=o_dt, has_doc_id=has_doc),
        )

        def _fcs(ctx, _x=xn, _doc=docn, _o=on, _gx=gx, _gy=gy, _T=T, _D=D, _nk=nk_f):
            _nk.launch(
                grid=(_gx, _gy, 1),
                block=(256, 1, 1),
                args=[
                    ctx[_x],
                    ctx[_doc] if _doc is not None else ("u64", 0),
                    ctx[_o],
                    ("u32", _T),
                    ("u32", _D),
                ],
                stream=resolve_stream(ref=ctx[_x]),
            )

        fwd_fn = _fcs

    bwd_fn = None
    if bwd_outs:
        dx_n = bwd_targets[0] if len(bwd_targets) > 0 else None
        if dx_n is not None:
            dy_n = bwd_ins[0]
            dy_dt = _seq_check_dt(st.sg.specs[dy_n].dtype, "dy", "causal_shift")
            dx_dt = _seq_check_dt(st.sg.specs[dx_n].dtype, "dx", "causal_shift")
            nk_b = _compile_or_load_seq_kernel(
                st,
                ("causal_shift_bwd", dy_dt, dx_dt, has_doc),
                lambda t: _causal_shift_ptx(t, direction="bwd", in_dtype=dy_dt, out_dtype=dx_dt, has_doc_id=has_doc),
            )

            def _bcs(ctx, _dy=dy_n, _doc=docn, _dx=dx_n, _gx=gx, _gy=gy, _T=T, _D=D, _nk=nk_b):
                _nk.launch(
                    grid=(_gx, _gy, 1),
                    block=(256, 1, 1),
                    args=[
                        ctx[_dy],
                        ctx[_doc] if _doc is not None else ("u64", 0),
                        ctx[_dx],
                        ("u32", _T),
                        ("u32", _D),
                    ],
                    stream=resolve_stream(ref=ctx[_dy]),
                )

            bwd_fn = _bcs

    return fwd_fn, bwd_fn, meta["saved"], [], []


def _lower_reduce_last(st: _GpuLowerState, meta: dict[str, Any]):
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    kind = meta["kind"]

    xn, on = ins[0], outs[0]
    sx, so = st.sg.specs[xn], st.sg.specs[on]
    x_dt = _seq_check_dt(sx.dtype, "x", kind)
    o_dt = _seq_check_dt(so.dtype, "out", kind)
    rows = int(math.prod(sx.shape[:-1])) if len(sx.shape) > 1 else 1
    d_dim = int(sx.shape[-1])
    sc_fac = (1.0 / float(d_dim)) if kind == "mean_last" else 1.0

    fwd_fn = None
    if phase_mode != "bwd_only":
        nk_f = _compile_or_load_seq_kernel(
            st,
            ("reduce_last", x_dt, o_dt),
            lambda t: _reduce_last_ptx(t, in_dtype=x_dt, out_dtype=o_dt),
        )

        def _fred(ctx, _x=xn, _o=on, _rows=rows, _d=d_dim, _sc=sc_fac, _nk=nk_f):
            _nk.launch(
                grid=(_rows, 1, 1),
                block=(256, 1, 1),
                args=[ctx[_x], ctx[_o], ("u32", _d), ("f32", _sc)],
                stream=resolve_stream(ref=ctx[_x]),
            )

        fwd_fn = _fred

    bwd_fn = None
    if bwd_outs:
        dx_n = bwd_targets[0] if len(bwd_targets) > 0 else None
        if dx_n is not None:
            dy_n = bwd_ins[0]
            dy_dt = _seq_check_dt(st.sg.specs[dy_n].dtype, "dy", kind)
            dx_dt = _seq_check_dt(st.sg.specs[dx_n].dtype, "dx", kind)
            nk_b = _compile_or_load_seq_kernel(
                st,
                ("broadcast_last", dy_dt, dx_dt),
                lambda t: _broadcast_last_ptx(t, in_dtype=dy_dt, out_dtype=dx_dt),
            )
            gy = (d_dim + 255) // 256

            def _bred(ctx, _dy=dy_n, _dx=dx_n, _rows=rows, _gy=gy, _d=d_dim, _sc=sc_fac, _nk=nk_b):
                _nk.launch(
                    grid=(_rows, _gy, 1),
                    block=(256, 1, 1),
                    args=[ctx[_dy], ctx[_dx], ("u32", _d), ("f32", _sc)],
                    stream=resolve_stream(ref=ctx[_dy]),
                )

            bwd_fn = _bred

    return fwd_fn, bwd_fn, meta["saved"], [], []


_OP_HANDLERS = {
    "_loss_seed": _lower_loss_seed,
    "grad_accum": _lower_grad_accum,
    "stop_gradient": _lower_stop_gradient,
    "add": _lower_binary,
    "sub": _lower_binary,
    "mul": _lower_binary,
    "div": _lower_binary,
    "relu": _lower_unary,
    "relu2": _lower_unary,
    "silu": _lower_unary,
    "gelu": _lower_unary,
    "sigmoid": _lower_unary,
    "tanh": _lower_unary,
    "exp": _lower_unary,
    "log": _lower_unary,
    "scale": _lower_unary,
    "swiglu": _lower_swiglu,
    "rms_norm": _lower_rms_norm,
    "add_rms_norm": _lower_add_rms_norm,
    "layer_norm": _lower_layer_norm,
    "embedding": _lower_embedding,
    "matmul": _lower_matmul,
    "linear": _lower_linear,
    "reshape": _lower_reshape,
    "sum_all": _lower_sum_all,
    "sum_last": _lower_reduce_last,
    "mean_last": _lower_reduce_last,
    "softmax": _lower_softmax,
    "cross_entropy": _lower_cross_entropy,
    "linear_cross_entropy": _lower_linear_cross_entropy,
    "linear_logprobs": _lower_linear_logprobs,
    "mamba2_ssd_chunk_scan": _lower_mamba2_ssd_chunk_scan,
    "gated_ema_scan": _lower_gated_ema_scan,
    "causal_conv1d": _lower_causal_conv1d,
    "gather_rows": _lower_gather_rows,
    "segment_broadcast": _lower_segment_broadcast,
    "pad_channels": _lower_resize_channels,
    "slice_channels": _lower_resize_channels,
    "l2_normalize": _lower_l2_normalize,
    "causal_shift": _lower_causal_shift,
    "attention": _lower_attention,
    "rope": _lower_rope,
    "transpose": _lower_transpose,
    "mse_loss": _lower_mse_loss,
}


def _lower_custom_vjp(st: _GpuLowerState, meta: dict[str, Any]):
    attrs = meta.get("attrs") or {}
    fwd_cb = attrs.get("_fwd_gpu")
    bwd_cb = attrs.get("_bwd_gpu")
    if fwd_cb is None:
        raise NotImplementedError(
            f"sleek.autograd GPU backend: custom_vjp {meta['kind']!r} requires fwd_gpu=... (and bwd_gpu=... for backward)"
        )
    ins = tuple(meta["inputs"])
    outs = tuple(meta["outputs"])
    douts = tuple(meta["bwd_inputs"])
    dins = tuple(meta["bwd_targets"])
    has_bwd = any(d is not None for d in dins)

    def _fwd(ctx, _cb=fwd_cb, _ins=ins, _outs=outs):
        _cb(ctx, _ins, _outs)

    if has_bwd:
        if bwd_cb is None:
            raise NotImplementedError(
                f"sleek.autograd GPU backend: custom_vjp {meta['kind']!r} needs bwd_gpu=... to differentiate"
            )

        def _bwd(ctx, _cb=bwd_cb, _ins=ins, _outs=outs, _douts=douts, _dins=dins):
            _cb(ctx, _ins, _outs, _douts, _dins)
    else:
        _bwd = None

    return _fwd, _bwd, meta["saved"], [], []


def lower_op_to_gpu(st: _GpuLowerState, meta: dict[str, Any]):
    """Dispatch one ``AutogradStep`` op metadata record to its GPU forward/backward lowering handler."""
    kind = meta["kind"]
    if kind.startswith("custom:"):
        return _lower_custom_vjp(st, meta)
    handler = _OP_HANDLERS.get(kind)
    if handler is None:
        raise NotImplementedError(f"sleek.autograd GPU backend does not yet support op kind {kind!r}")
    return handler(st, meta)
