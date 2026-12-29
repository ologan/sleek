# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared lowering state, compile-task batcher, and core primitive op lowerers for ``sleek.autograd._lower``."""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ...dsl._core.graph.slabs import StepGraph
from ...ptx import (
    CompilePtxSpec,
    compile_ptx_to_cubin,
    get_native_kernel,
    resolve_stream,
    resolve_target,
    supports_pdl,
)
from .._gpu_kernels import (
    _KernelCache,
    _make_cast_2d,
    _make_div_bwd_db,
    _make_map_binary,
    _make_unary_fwd,
    _to_2d,
)
from .._kernels._misc import _seed_loss_scale_f32_ptx, _seq_check_dt, _shift_ptx


def _plan_noop(_ctx: Any) -> None:
    return None


def _orig_name(tname: str) -> str:
    idx = tname.find("__rc")
    return tname[:idx] if idx >= 0 else tname


def _recomp_gid_of(bname: str) -> str:
    idx = bname.rfind("__recomp_")
    return bname[idx + len("__recomp_") :] if idx >= 0 else ""


def _bwd_gid_of(bname: str) -> str:
    idx = bname.rfind("__bwd_")
    return bname[idx + len("__bwd_") :] if idx >= 0 else ""


@dataclass
class _CompileQueue:
    """Collects deduplicated CPU compile work across all ops in a step for parallel execution."""

    ptx_specs: list[CompilePtxSpec] = field(default_factory=list)
    ptx_tasks: dict[tuple[Any, ...], Callable[[], Any]] = field(default_factory=dict)
    attn_fwd_tasks: dict[tuple[Any, ...], Callable[[], Any]] = field(default_factory=dict)
    attn_bwd_tasks: dict[tuple[Any, ...], tuple[tuple[Any, ...], dict[str, Any]]] = field(default_factory=dict)

    def add_ptx_spec(
        self,
        ptx_src: str,
        target: str,
        *,
        allow_spill: bool = False,
        lint: bool = True,
    ) -> None:
        self.ptx_specs.append(
            CompilePtxSpec(
                ptx_src=str(ptx_src),
                target=str(target),
                allow_spill=bool(allow_spill),
                lint=bool(lint),
            )
        )

    def add_ptx_task(self, key: tuple[Any, ...], fn: Callable[[], Any]) -> None:
        if key not in self.ptx_tasks:
            self.ptx_tasks[key] = fn

    def add_attn_fwd(self, var_key: tuple[Any, ...], fn: Callable[[], Any]) -> None:
        if var_key not in self.attn_fwd_tasks:
            self.attn_fwd_tasks[var_key] = fn

    def add_attn_bwd(
        self,
        bwd_key: tuple[Any, ...],
        var_key: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        if bwd_key not in self.attn_bwd_tasks:
            self.attn_bwd_tasks[bwd_key] = (var_key, dict(kwargs))


@dataclass
class _GpuLowerState:
    """Shared lowering state across operators in one ``compile_step_gpu`` or ``plan_step_gpu_slabs`` pass."""

    sg: StepGraph
    cache: _KernelCache
    device: str
    precompile_only: bool
    enable_pdl: bool = False
    num_sms: int | None = None
    attn_nondet_dq: bool = False
    attn_fwd_cta_group: int | None = None
    attn_bwd_persistent: bool | None = None
    plan_only: bool = False
    compile_queue: _CompileQueue | None = None
    precompiled_attn: dict[tuple[Any, ...], Any] = field(default_factory=dict)
    scratch_casts: dict[str, str] = field(default_factory=dict)
    dgrow_scratches: dict[str, str] = field(default_factory=dict)
    dwpart_scratches: dict[str, str] = field(default_factory=dict)
    dbpart_scratches: dict[str, str] = field(default_factory=dict)
    dw_splitk_scratches: dict[str, tuple[str, int]] = field(default_factory=dict)
    colsum_part_scratches: dict[str, str] = field(default_factory=dict)
    sum_col_scratches: dict[str, str] = field(default_factory=dict)
    xent_row_scratches: dict[str, str] = field(default_factory=dict)
    xent_lse_scratches: dict[str, str] = field(default_factory=dict)
    rms_rstd_scratches: dict[str, str] = field(default_factory=dict)
    ln_stats_scratches: dict[str, tuple[str, str]] = field(default_factory=dict)
    attn_scratches: dict[str, dict[str, str]] = field(default_factory=dict)
    hoisted_weights: dict[str, dict[str, Any]] = field(default_factory=dict)
    norm_mx8_outputs: dict[str, tuple[str, str]] = field(default_factory=dict)
    gelu_mx8_outputs: dict[str, tuple[str, str]] = field(default_factory=dict)
    swiglu_mx8_outputs: dict[str, tuple[str, str]] = field(default_factory=dict)
    geglu_mx8_outputs: dict[str, tuple[str, str]] = field(default_factory=dict)
    mx8_fwd_x_plan: dict[str, tuple[str, str, bool]] = field(default_factory=dict)
    mx8_bwd_x_plan: dict[str, tuple[str, str, bool]] = field(default_factory=dict)
    mx8_dy_scratches: dict[str, dict[str, str]] = field(default_factory=dict)
    mx8_dualq_cs_scratches: dict[str, str] = field(default_factory=dict)
    mx8_local_w_scratches: dict[str, dict[str, str]] = field(default_factory=dict)
    extra_fwd_reads: dict[str, list[str]] = field(default_factory=dict)
    extra_bwd_reads: dict[str, list[str]] = field(default_factory=dict)

    def ensure_bf16_scratch(self, src_name: str) -> str:
        if src_name in self.scratch_casts:
            return self.scratch_casts[src_name]
        sp = self.sg.specs[src_name]
        sname = f"_bf16_{src_name}"
        if sname not in self.sg.specs:
            self.sg.declare(sname, sp.shape, "bfloat16", persistent=False)
        self.scratch_casts[src_name] = sname
        return sname

    def decl(
        self,
        name: str,
        shape: tuple[int, ...],
        dtype: str,
        *,
        persistent: bool = False,
        align: int = 256,
        pool: str = "default",
    ) -> str:
        if name not in self.sg.specs:
            self.sg.declare(name, shape, dtype, persistent=persistent, align=align, pool=pool)
        return name

    def set_cache_entry(self, key: tuple[Any, ...], val: Any) -> None:
        lock = getattr(self.cache, "_lock", None)
        if lock is not None:
            with lock:
                self.cache._cache[key] = val
        else:
            self.cache._cache[key] = val

    def enqueue_ptx_task(self, key: tuple[Any, ...], fn: Callable[[], Any]) -> bool:
        if self.compile_queue is not None:
            self.compile_queue.add_ptx_task(key, fn)
            return True
        return False

    def enqueue_ptx_spec(
        self,
        ptx_src: str,
        target: str,
        *,
        allow_spill: bool | None = None,
        lint: bool = True,
    ) -> bool:
        if self.compile_queue is not None:
            self.compile_queue.add_ptx_spec(
                ptx_src,
                target,
                allow_spill=(self.cache.allow_spill if allow_spill is None else allow_spill),
                lint=lint,
            )
            return True
        return False


def _compile_or_load_common_ptx(st: _GpuLowerState, key: tuple[Any, ...], ptx_fn):
    tgt = str(resolve_target(st.cache.target))
    kname, ptx_src = ptx_fn(tgt)
    cache_key = ("common_ptx", *key, tgt)
    if st.enqueue_ptx_spec(ptx_src, tgt, lint=True):
        st.set_cache_entry(cache_key, None)
        return None
    if st.precompile_only:
        compile_ptx_to_cubin(ptx_src, target=tgt, allow_spill=st.cache.allow_spill, lint=True)
        st.set_cache_entry(cache_key, None)
        return None

    def _compile() -> bytes:
        cubin, _ = compile_ptx_to_cubin(ptx_src, target=tgt, allow_spill=st.cache.allow_spill, lint=True)
        return cubin

    nk = get_native_kernel("autograd_common", (*key, tgt), kname, _compile)
    st.set_cache_entry(cache_key, nk)
    return nk


def _lower_loss_seed(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    from .._tracer import apply_reshape_view_aliases

    attrs = meta["attrs"]
    seed_g = attrs["seed_grad"]
    unused = attrs["unused_grads"]
    loss_scale_name = meta.get("loss_scale_name") or attrs.get("loss_scale_name")
    found_inf_name = meta.get("found_inf_name") or attrs.get("found_inf_name")
    bname = meta["block_name"]

    if loss_scale_name is not None and loss_scale_name in st.sg.specs:
        st.extra_bwd_reads.setdefault(bname, []).append(loss_scale_name)
    if found_inf_name is not None and found_inf_name in st.sg.specs:
        st.extra_bwd_reads.setdefault(bname, []).append(found_inf_name)

    # `_loss_seed` is always the final block emitted into `st.sg`; finalize zero-copy reshape,
    # cast, and stop_gradient view aliasing across all preceding blocks right before `sg.plan_slabs()`.
    # Skip during parallel compile collection pass (blocks are not added to the collector StepGraph).
    if st.compile_queue is None:
        aliases, elim_count = apply_reshape_view_aliases(
            st.sg,
            backend="gpu",
            extra_bwd_init_writes=(seed_g, *unused),
        )
        st.sg._reshape_aliases = aliases
        st.sg._eliminated_reshape_copies = elim_count

    if plan_only:
        return None, _plan_noop, meta["saved"], [], []

    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(st.enable_pdl) and supports_pdl(tgt)
    nk_seed = None
    if loss_scale_name is not None:
        nk_seed = _compile_or_load_common_ptx(
            st,
            ("seed_loss_scale_f32", use_pdl),
            lambda t, _pdl=use_pdl: _seed_loss_scale_f32_ptx(t, pdl=_pdl),
        )
        st.set_cache_entry(("seed_loss_scale_f32", use_pdl), nk_seed)

    def _get_seed_nk():
        if nk_seed is not None:
            return nk_seed

        kn, ptx_src = _seed_loss_scale_f32_ptx(tgt, pdl=use_pdl)

        def _compile() -> bytes:
            cubin, _ = compile_ptx_to_cubin(ptx_src, target=tgt, allow_spill=st.cache.allow_spill, lint=True)
            return cubin

        return get_native_kernel(
            "autograd_common",
            ("seed_loss_scale_f32", use_pdl, tgt),
            kn,
            _compile,
        )

    def _seed_gpu(
        ctx,
        _sg=seed_g,
        _un=unused,
        _ls=loss_scale_name,
        _fi=found_inf_name,
        _pdl=use_pdl,
        _get_nk=_get_seed_nk,
    ):
        scale_t = ctx[_ls] if (_ls is not None and _ls in ctx) else ctx.get("__loss_scale__")
        if scale_t is not None:
            fi_t = ctx[_fi] if (_fi is not None and _fi in ctx) else ctx.get("__found_inf__")
            fi_ptr = int(fi_t.data_ptr()) if fi_t is not None else 0
            _get_nk().launch(
                grid=(1, 1, 1),
                block=(1, 1, 1),
                args=[ctx[_sg], scale_t, ("u64", fi_ptr), ("u32", 0)],
                stream=resolve_stream(ref=ctx[_sg]),
                pdl=_pdl,
            )
        else:
            ctx[_sg].fill_(1.0)
        for u in _un:
            ctx[u].fill_(0.0)

    return None, _seed_gpu, meta["saved"], [], []


def _lower_grad_accum(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    if plan_only:
        return None, _plan_noop, meta["saved"], [], []

    bwd_ins = meta["bwd_inputs"]
    dst = meta["bwd_outputs"][0]
    sp = st.sg.specs[dst]
    rows = int(math.prod(sp.shape[:-1])) if len(sp.shape) > 1 else 1
    cols = int(sp.shape[-1])
    use_pdl = bool(st.enable_pdl)
    add_k = _make_map_binary(st.cache, "add", sp.dtype, sp.dtype, sp.dtype, rows, cols, pdl=use_pdl)

    def _acc_gpu(ctx, _pins=bwd_ins, _dst=dst, _k=add_k):
        _k(a=_to_2d(ctx[_pins[0]]), b=_to_2d(ctx[_pins[1]]), y=_to_2d(ctx[_dst]))
        for extra in _pins[2:]:
            _k(a=_to_2d(ctx[_dst]), b=_to_2d(ctx[extra]), y=_to_2d(ctx[_dst]))

    return None, _acc_gpu, meta["saved"], [], []


def _lower_binary(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    kind = meta["kind"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    sa, sb, so = st.sg.specs[ins[0]], st.sg.specs[ins[1]], st.sg.specs[outs[0]]
    has_fwd = phase_mode != "bwd_only"
    has_bwd = bool(bwd_outs)
    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], [], []
    if sa.shape != sb.shape:
        raise NotImplementedError(f"GPU {kind}: broadcasted shapes {sa.shape} vs {sb.shape} not yet supported")

    rows = int(math.prod(so.shape[:-1])) if len(so.shape) > 1 else 1
    cols = int(so.shape[-1])
    use_pdl = bool(st.enable_pdl)

    fwd_fn = None
    if has_fwd:
        fk = _make_map_binary(st.cache, kind, sa.dtype, sb.dtype, so.dtype, rows, cols, pdl=use_pdl)

        def _f2(ctx, _a=ins[0], _b=ins[1], _y=outs[0], _k=fk):
            _k(a=_to_2d(ctx[_a]), b=_to_2d(ctx[_b]), y=_to_2d(ctx[_y]))

        fwd_fn = _f2

    bwd_fn = None
    if has_bwd:
        dy_n = bwd_ins[0]
        dy_dt = st.sg.specs[dy_n].dtype
        if kind == "add":
            c0 = (
                _make_cast_2d(st.cache, dy_dt, st.sg.specs[bwd_targets[0]].dtype, rows, cols, pdl=use_pdl)
                if bwd_targets[0]
                else None
            )
            c1 = (
                _make_cast_2d(st.cache, dy_dt, st.sg.specs[bwd_targets[1]].dtype, rows, cols, pdl=use_pdl)
                if bwd_targets[1]
                else None
            )

            def _b_add(ctx, _dy=dy_n, _t0=bwd_targets[0], _t1=bwd_targets[1], _c0=c0, _c1=c1):
                if _t0 is not None:
                    _c0(x=_to_2d(ctx[_dy]), y=_to_2d(ctx[_t0]))
                if _t1 is not None:
                    _c1(x=_to_2d(ctx[_dy]), y=_to_2d(ctx[_t1]))

            bwd_fn = _b_add
        elif kind == "sub":
            c0 = (
                _make_cast_2d(st.cache, dy_dt, st.sg.specs[bwd_targets[0]].dtype, rows, cols, pdl=use_pdl)
                if bwd_targets[0]
                else None
            )
            c1 = (
                _make_unary_fwd(
                    st.cache, "scale", dy_dt, st.sg.specs[bwd_targets[1]].dtype, rows, cols, factor=-1.0, pdl=use_pdl
                )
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
            k0 = (
                _make_map_binary(
                    st.cache, "mul", dy_dt, sb.dtype, st.sg.specs[bwd_targets[0]].dtype, rows, cols, pdl=use_pdl
                )
                if bwd_targets[0]
                else None
            )
            k1 = (
                _make_map_binary(
                    st.cache, "mul", dy_dt, sa.dtype, st.sg.specs[bwd_targets[1]].dtype, rows, cols, pdl=use_pdl
                )
                if bwd_targets[1]
                else None
            )

            def _b_mul(ctx, _dy=dy_n, _a=ins[0], _b=ins[1], _t0=bwd_targets[0], _t1=bwd_targets[1], _k0=k0, _k1=k1):
                if _t0 is not None:
                    _k0(a=_to_2d(ctx[_dy]), b=_to_2d(ctx[_b]), y=_to_2d(ctx[_t0]))
                if _t1 is not None:
                    _k1(a=_to_2d(ctx[_dy]), b=_to_2d(ctx[_a]), y=_to_2d(ctx[_t1]))

            bwd_fn = _b_mul
        elif kind == "div":
            k0 = (
                _make_map_binary(
                    st.cache, "div", dy_dt, sb.dtype, st.sg.specs[bwd_targets[0]].dtype, rows, cols, pdl=use_pdl
                )
                if bwd_targets[0]
                else None
            )
            k1 = (
                _make_div_bwd_db(
                    st.cache, dy_dt, sa.dtype, sb.dtype, st.sg.specs[bwd_targets[1]].dtype, rows, cols, pdl=use_pdl
                )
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
    return fwd_fn, bwd_fn, meta["saved"], [], []


def _lower_shift(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    has_fwd = phase_mode != "bwd_only"
    has_bwd = bool(bwd_outs)
    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], [], []

    sx, so = st.sg.specs[ins[0]], st.sg.specs[outs[0]]
    _seq_check_dt(sx.dtype, "x", "shift")
    _seq_check_dt(so.dtype, "y", "shift")
    c = float(meta["attrs"]["c"])
    numel = int(math.prod(so.shape))
    rows = int(math.prod(so.shape[:-1])) if len(so.shape) > 1 else 1
    cols = int(so.shape[-1])
    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(st.enable_pdl) and supports_pdl(tgt)

    fwd_fn = None
    if has_fwd:
        nk_fwd = _compile_or_load_common_ptx(
            st,
            ("shift", sx.dtype, so.dtype, use_pdl),
            lambda t, _in=sx.dtype, _out=so.dtype, _pdl=use_pdl: _shift_ptx(
                t, in_dtype=_in, out_dtype=_out, pdl=_pdl
            ),
        )
        gx = (numel + 255) // 256

        def _fshift(ctx, _x=ins[0], _y=outs[0], _nk=nk_fwd, _gx=gx, _n=numel, _c=c, _pdl=use_pdl):
            _nk.launch(
                grid=(_gx, 1, 1),
                block=(256, 1, 1),
                args=[ctx[_x], ctx[_y], ("u64", _n), ("f32", _c)],
                stream=resolve_stream(ref=ctx[_x]),
                pdl=_pdl,
            )

        fwd_fn = _fshift

    bwd_fn = None
    if has_bwd:
        dy_n, dx_n = bwd_ins[0], bwd_outs[0]
        sp_dy, sp_dx = st.sg.specs[dy_n], st.sg.specs[dx_n]
        ck = _make_cast_2d(st.cache, sp_dy.dtype, sp_dx.dtype, rows, cols, pdl=bool(st.enable_pdl))

        def _bshift(ctx, _dy=dy_n, _dx=dx_n, _k=ck):
            _k(x=_to_2d(ctx[_dy]), y=_to_2d(ctx[_dx]))

        bwd_fn = _bshift

    return fwd_fn, bwd_fn, meta["saved"], [], []


def _lower_cast(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    has_fwd = phase_mode != "bwd_only"
    has_bwd = bool(bwd_outs)
    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], [], []

    sx, so = st.sg.specs[ins[0]], st.sg.specs[outs[0]]
    rows = int(math.prod(so.shape[:-1])) if len(so.shape) > 1 else 1
    cols = int(so.shape[-1])
    use_pdl = bool(st.enable_pdl)

    fwd_fn = None
    if has_fwd:
        if sx.dtype == so.dtype:

            def _fcast(ctx, _x=ins[0], _y=outs[0]):
                if ctx[_y] is not ctx[_x]:
                    ctx[_y].copy_(ctx[_x])

        else:
            fk = _make_cast_2d(st.cache, sx.dtype, so.dtype, rows, cols, pdl=use_pdl)

            def _fcast(ctx, _x=ins[0], _y=outs[0], _k=fk):
                _k(x=_to_2d(ctx[_x]), y=_to_2d(ctx[_y]))

        fwd_fn = _fcast

    bwd_fn = None
    if has_bwd:
        dy_n, dx_n = bwd_ins[0], bwd_outs[0]
        sp_dy, sp_dx = st.sg.specs[dy_n], st.sg.specs[dx_n]
        if sp_dy.dtype == sp_dx.dtype:

            def _bcast(ctx, _dy=dy_n, _dx=dx_n):
                if ctx[_dx] is not ctx[_dy]:
                    ctx[_dx].copy_(ctx[_dy])

        else:
            bk = _make_cast_2d(st.cache, sp_dy.dtype, sp_dx.dtype, rows, cols, pdl=use_pdl)

            def _bcast(ctx, _dy=dy_n, _dx=dx_n, _k=bk):
                _k(x=_to_2d(ctx[_dy]), y=_to_2d(ctx[_dx]))

        bwd_fn = _bcast

    return fwd_fn, bwd_fn, meta["saved"], [], []


def _lower_reshape(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    has_fwd = phase_mode != "bwd_only"
    has_bwd = bool(bwd_outs)
    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], [], []

    fwd_fn = None
    if has_fwd:

        def _frsh(ctx, _x=ins[0], _y=outs[0]):
            if ctx[_y] is not ctx[_x]:
                ctx[_y].copy_(ctx[_x].view(*ctx[_y].shape))

        fwd_fn = _frsh

    bwd_fn = None
    if has_bwd:
        dy_n, dx_n = bwd_ins[0], bwd_outs[0]
        sp_dy, sp_dx = st.sg.specs[dy_n], st.sg.specs[dx_n]
        if sp_dy.dtype == sp_dx.dtype:

            def _brsh(ctx, _dy=dy_n, _dx=dx_n):
                if ctx[_dx] is not ctx[_dy]:
                    ctx[_dx].copy_(ctx[_dy].view(*ctx[_dx].shape))

        else:
            rows = int(math.prod(sp_dx.shape[:-1])) if len(sp_dx.shape) > 1 else 1
            cols = int(sp_dx.shape[-1])
            cast_k = _make_cast_2d(st.cache, sp_dy.dtype, sp_dx.dtype, rows, cols, pdl=bool(st.enable_pdl))

            def _brsh(ctx, _dy=dy_n, _dx=dx_n, _k=cast_k):
                _k(x=_to_2d(ctx[_dy].view(*ctx[_dx].shape)), y=_to_2d(ctx[_dx]))

        bwd_fn = _brsh
    return fwd_fn, bwd_fn, meta["saved"], [], []


def _lower_stop_gradient(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    has_fwd = phase_mode != "bwd_only"
    if plan_only:
        return (_plan_noop if has_fwd else None), None, (), [], []

    fwd_fn = None
    if has_fwd:
        # Pure-transient ``stop_gradient`` outputs are eliminated via zero-copy view aliasing in
        # ``apply_reshape_view_aliases`` (0 GPU DtoD memcpys / 0 kernels). This fallback copy only
        # runs when ``outs[0]`` is a persistent output/aux buffer that must keep separate storage.
        def _fsg(ctx, _x=ins[0], _y=outs[0]):
            if ctx[_y] is not ctx[_x]:
                ctx[_y].copy_(ctx[_x])

        fwd_fn = _fsg

    return fwd_fn, None, (), [], []


def _lower_custom_vjp(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    phase_mode = meta.get("phase_mode", "both")
    attrs = meta.get("attrs") or {}
    ins = tuple(meta["inputs"])
    outs = tuple(meta["outputs"])
    douts = tuple(meta["bwd_inputs"])
    dins = tuple(meta.get("bwd_targets", ()))
    has_fwd = phase_mode != "bwd_only"
    has_bwd = bool(meta["bwd_outputs"]) and (not dins or any(d is not None for d in dins))
    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], [], []

    fwd_cb = attrs.get("_fwd_gpu")
    bwd_cb = attrs.get("_bwd_gpu")
    if has_fwd and fwd_cb is None:
        raise NotImplementedError(
            f"sleek.autograd GPU backend: custom_vjp {meta['kind']!r} requires fwd_gpu=... (and bwd_gpu=... for backward)"
        )

    fwd_fn = None
    if has_fwd:

        def _fwd(ctx, _cb=fwd_cb, _ins=ins, _outs=outs):
            _cb(ctx, _ins, _outs)

        fwd_fn = _fwd

    if has_bwd:
        if bwd_cb is None:
            raise NotImplementedError(
                f"sleek.autograd GPU backend: custom_vjp {meta['kind']!r} needs bwd_gpu=... to differentiate"
            )

        def _bwd(ctx, _cb=bwd_cb, _ins=ins, _outs=outs, _douts=douts, _dins=dins):
            _cb(ctx, _ins, _outs, _douts, _dins)
    else:
        _bwd = None

    return fwd_fn, _bwd, meta["saved"], [], []


__all__ = [
    "_CompileQueue",
    "_GpuLowerState",
    "_bwd_gid_of",
    "_lower_binary",
    "_lower_cast",
    "_lower_custom_vjp",
    "_lower_grad_accum",
    "_lower_loss_seed",
    "_lower_reshape",
    "_lower_shift",
    "_lower_stop_gradient",
    "_orig_name",
    "_plan_noop",
    "_recomp_gid_of",
]
