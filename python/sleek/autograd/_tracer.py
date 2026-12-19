# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-functional static reverse-mode tracer lowering directly into ``StepGraph`` + ``SlabPlan``.

Zero hidden global tape, zero ``requires_grad`` flags on ``sleek.Tensor``, zero PyTorch imports.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ..dsl._core.graph.slabs import Block, StepGraph, TensorSpec

_TLS = threading.local()


def _active_trace() -> "_TraceBuilder":
    stack = getattr(_TLS, "stack", None)
    if not stack:
        raise RuntimeError(
            "sleek.autograd ops can only be called inside sleek.autograd.value_and_grad / grad / trace"
        )
    return stack[-1]


def _normalize_dtype(dtype: Any) -> str:
    if isinstance(dtype, str):
        return dtype
    nm = getattr(dtype, "name", None)
    if nm is not None:
        return str(nm)
    return str(dtype)


def _broadcast_shape(s1: tuple[int, ...], s2: tuple[int, ...]) -> tuple[int, ...]:
    n1, n2 = len(s1), len(s2)
    n = max(n1, n2)
    out: list[int] = []
    for i in range(1, n + 1):
        d1 = s1[-i] if i <= n1 else 1
        d2 = s2[-i] if i <= n2 else 1
        if d1 != d2 and d1 != 1 and d2 != 1:
            raise ValueError(f"sleek.autograd: incompatible broadcast shapes {s1} and {s2}")
        out.append(max(d1, d2))
    return tuple(reversed(out))


@dataclass(frozen=True)
class _OpNode:
    """One forward op recorded during pure-CPU tracing."""

    name: str
    kind: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    saved: tuple[str, ...]
    attrs: dict[str, Any]
    fwd_numpy: Callable[[dict[str, np.ndarray]], None]
    bwd_numpy: Callable[[dict[str, np.ndarray], tuple[str, ...], tuple[str | None, ...]], None] | None


class Var:
    """Traced tensor handle inside ``sleek.autograd`` (no storage, pure static shape/dtype)."""

    __slots__ = ("name", "shape", "dtype", "_builder")

    def __init__(self, name: str, shape: tuple[int, ...], dtype: str, builder: "_TraceBuilder") -> None:
        self.name = name
        self.shape = tuple(int(d) for d in shape)
        self.dtype = _normalize_dtype(dtype)
        self._builder = builder

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def __repr__(self) -> str:
        return f"Var({self.name!r}, shape={self.shape}, dtype={self.dtype!r})"

    def __add__(self, other: Any) -> "Var":
        from ._ops import add

        if isinstance(other, (int, float)):
            return self._builder._emit_scalar_shift(self, float(other))
        if isinstance(other, Var):
            return add(self, other)
        return NotImplemented

    def __radd__(self, other: Any) -> "Var":
        return self.__add__(other)

    def __sub__(self, other: Any) -> "Var":
        from ._ops import sub

        if isinstance(other, (int, float)):
            return self._builder._emit_scalar_shift(self, -float(other))
        if isinstance(other, Var):
            return sub(self, other)
        return NotImplemented

    def __rsub__(self, other: Any) -> "Var":
        from ._ops import neg

        if isinstance(other, (int, float)):
            return self._builder._emit_scalar_shift(neg(self), float(other))
        return NotImplemented

    def __mul__(self, other: Any) -> "Var":
        from ._ops import mul, scale

        if isinstance(other, (int, float)):
            return scale(self, float(other))
        if isinstance(other, Var):
            return mul(self, other)
        return NotImplemented

    def __rmul__(self, other: Any) -> "Var":
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> "Var":
        from ._ops import div, scale

        if isinstance(other, (int, float)):
            return scale(self, 1.0 / float(other))
        if isinstance(other, Var):
            return div(self, other)
        return NotImplemented

    def __neg__(self) -> "Var":
        from ._ops import neg

        return neg(self)

    def __matmul__(self, other: Any) -> "Var":
        from ._ops import matmul

        if isinstance(other, Var):
            return matmul(self, other)
        return NotImplemented

    def sum(self) -> "Var":
        from ._ops import sum_all

        return sum_all(self)

    def mean(self) -> "Var":
        from ._ops import mean_all

        return mean_all(self)


class _TraceBuilder:
    """Records a pure-functional forward DAG of ``_OpNode``s on CPU."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.specs: dict[str, tuple[tuple[int, ...], str]] = {}
        self.persistent_inputs: list[str] = []
        self.ops: list[_OpNode] = []
        self.checkpoints: list[tuple[int, int]] = []
        self._in_checkpoint = False
        self._counter = 0

    def _fresh(self, prefix: str) -> str:
        idx = self._counter
        self._counter += 1
        return f"{prefix}_{idx}"

    def add_input(self, name: str, shape: tuple[int, ...], dtype: str) -> Var:
        dt = _normalize_dtype(dtype)
        sh = tuple(int(d) for d in shape)
        if name in self.specs:
            raise ValueError(f"sleek.autograd: duplicate input name {name!r}")
        self.specs[name] = (sh, dt)
        self.persistent_inputs.append(name)
        return Var(name, sh, dt, self)

    def emit(
        self,
        kind: str,
        *,
        inputs: tuple[Var, ...],
        out_specs: tuple[tuple[str, tuple[int, ...], str], ...],
        saved: tuple[str, ...] | None = None,
        attrs: dict[str, Any] | None = None,
        fwd_numpy: Callable[[dict[str, np.ndarray]], None],
        bwd_numpy: Callable[[dict[str, np.ndarray], tuple[str, ...], tuple[str | None, ...]], None] | None,
    ) -> tuple[Var, ...]:
        op_name = self._fresh(kind)
        in_names = tuple(v.name for v in inputs)
        out_vars: list[Var] = []
        out_names: list[str] = []
        for prefix, sh, dt in out_specs:
            oname = self._fresh(prefix)
            sh_t = tuple(int(d) for d in sh)
            dt_s = _normalize_dtype(dt)
            self.specs[oname] = (sh_t, dt_s)
            out_names.append(oname)
            out_vars.append(Var(oname, sh_t, dt_s, self))
        saved_names = in_names if saved is None else tuple(saved)
        self.ops.append(
            _OpNode(
                name=op_name,
                kind=kind,
                inputs=in_names,
                outputs=tuple(out_names),
                saved=saved_names,
                attrs=dict(attrs or {}),
                fwd_numpy=fwd_numpy,
                bwd_numpy=bwd_numpy,
            )
        )
        return tuple(out_vars)

    def _emit_scalar_shift(self, x: Var, c: float) -> Var:
        x_name = x.name

        def _fwd(ctx: dict[str, np.ndarray], out_name: str = "") -> None:
            ctx[out_name][...] = (ctx[x_name].astype(np.float64) + c).astype(ctx[out_name].dtype)

        def _bwd(
            ctx: dict[str, np.ndarray],
            douts: tuple[str, ...],
            dins: tuple[str | None, ...],
        ) -> None:
            if dins[0] is not None:
                ctx[dins[0]][...] = ctx[douts[0]].astype(ctx[dins[0]].dtype)

        # Bind output name cleanly after emission
        out_name = self._fresh("shift")
        self.specs[out_name] = (x.shape, x.dtype)

        def _fwd_bound(ctx: dict[str, np.ndarray]) -> None:
            ctx[out_name][...] = (ctx[x_name].astype(np.float64) + c).astype(ctx[out_name].dtype)

        self.ops.append(
            _OpNode(
                name=self._fresh("shift_op"),
                kind="shift",
                inputs=(x_name,),
                outputs=(out_name,),
                saved=(),
                attrs={"c": float(c)},
                fwd_numpy=_fwd_bound,
                bwd_numpy=_bwd,
            )
        )
        return Var(out_name, x.shape, x.dtype, self)


def custom_vjp(
    name: str,
    *,
    inputs: tuple[Var, ...],
    out_specs: tuple[tuple[str, tuple[int, ...], str], ...],
    fwd_numpy: Callable[[dict[str, np.ndarray], tuple[str, ...]], None],
    bwd_numpy: Callable[[dict[str, np.ndarray], tuple[str, ...], tuple[str | None, ...]], None],
    saved_input_indices: tuple[int, ...] | None = None,
    saved_output_indices: tuple[int, ...] = (),
    attrs: dict[str, Any] | None = None,
) -> tuple[Var, ...]:
    """Register any custom differentiable kernel inside a traced ``sleek.autograd`` function."""
    builder = _active_trace()
    in_names = tuple(v.name for v in inputs)
    out_names: list[str] = []
    out_vars: list[Var] = []
    for prefix, sh, dt in out_specs:
        oname = builder._fresh(prefix)
        sh_t = tuple(int(d) for d in sh)
        dt_s = _normalize_dtype(dt)
        builder.specs[oname] = (sh_t, dt_s)
        out_names.append(oname)
        out_vars.append(Var(oname, sh_t, dt_s, builder))
    out_names_t = tuple(out_names)

    s_in = tuple(in_names[i] for i in (range(len(in_names)) if saved_input_indices is None else saved_input_indices))
    s_out = tuple(out_names_t[i] for i in saved_output_indices)
    saved = tuple(dict.fromkeys((*s_in, *s_out)))

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        fwd_numpy(ctx, out_names_t)

    builder.ops.append(
        _OpNode(
            name=builder._fresh(name),
            kind=f"custom:{name}",
            inputs=in_names,
            outputs=out_names_t,
            saved=saved,
            attrs=dict(attrs or {}),
            fwd_numpy=_fwd,
            bwd_numpy=bwd_numpy,
        )
    )
    return tuple(out_vars)


def checkpoint(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Static-graph activation checkpointing (rematerialization) for ``sleek.autograd``.

    Drops intermediate activations produced inside ``fn(*args, **kwargs)`` at the end of the
    region's forward pass (immediately releasing their transient slab bytes for subsequent layers)
    and rematerializes only the activations needed by backward right before the region's backward
    blocks execute — inside the exact same static ``StepGraph``, ``SlabPlan``, and ``CUDAGraph``.
    """
    builder = _active_trace()
    if builder._in_checkpoint:
        raise ValueError("sleek.autograd.checkpoint: nested checkpoints are not supported")
    start_idx = len(builder.ops)
    builder._in_checkpoint = True
    try:
        result = fn(*args, **kwargs)
    finally:
        builder._in_checkpoint = False
    end_idx = len(builder.ops)
    if end_idx > start_idx:
        builder.checkpoints.append((start_idx, end_idx))
    return result


def _wrap_remapped_fn(
    fn: Callable[[dict[str, np.ndarray]], None],
    orig_keys: tuple[str, ...],
    remap: dict[str, str],
) -> Callable[[dict[str, np.ndarray]], None]:
    """Adapt a CPU forward/backward closure so original tensor names read/write remapped buffers."""
    pairs = tuple((orig, remap.get(orig, orig)) for orig in dict.fromkeys(orig_keys))

    def _wrapped(ctx: dict[str, np.ndarray]) -> None:
        sub = {orig: ctx[mapped] for orig, mapped in pairs}
        fn(sub)

    return _wrapped


def build_autograd_step(
    fn: Callable[..., Var],
    *,
    specs: dict[str, tuple[tuple[int, ...], str]] | list[tuple[str, tuple[int, ...], str]],
    argnums: tuple[int, ...] | list[int] | None = None,
    name: str = "autograd_step",
):
    """Trace ``fn`` purely on CPU and lower forward + reverse-mode backward into a ``StepGraph`` + ``SlabPlan``."""
    from ._compiled import AutogradStep

    if isinstance(specs, dict):
        spec_list = [(k, tuple(int(d) for d in v[0]), _normalize_dtype(v[1])) for k, v in specs.items()]
    else:
        spec_list = [(str(k), tuple(int(d) for d in sh), _normalize_dtype(dt)) for k, sh, dt in specs]

    if not spec_list:
        raise ValueError("sleek.autograd: specs must declare at least one input tensor")

    if argnums is None:
        wrt_indices = tuple(range(len(spec_list)))
    else:
        wrt_indices = tuple(int(i) for i in argnums)
        for idx in wrt_indices:
            if idx < 0 or idx >= len(spec_list):
                raise ValueError(f"sleek.autograd: argnum {idx} out of range for {len(spec_list)} inputs")

    builder = _TraceBuilder(name)
    in_vars = [builder.add_input(k, sh, dt) for k, sh, dt in spec_list]

    stack = getattr(_TLS, "stack", None)
    if stack is None:
        stack = []
        _TLS.stack = stack
    stack.append(builder)
    try:
        out_var = fn(*in_vars)
    finally:
        stack.pop()

    if not isinstance(out_var, Var):
        raise TypeError(f"sleek.autograd: forward function must return a traced Var, got {type(out_var).__name__}")
    out_numel = 1
    for d in out_var.shape:
        out_numel *= d
    if out_numel != 1:
        raise ValueError(
            f"sleek.autograd: value_and_grad expects a scalar (1-element) loss output, got shape {out_var.shape}"
        )

    wrt_names = tuple(spec_list[i][0] for i in wrt_indices)
    wrt_set = set(wrt_names)

    # 1. Forward dependency analysis: which tensors depend on at least one wrt input?
    active: set[str] = set(wrt_set)
    for op in builder.ops:
        if op.bwd_numpy is not None and any(inp in active for inp in op.inputs):
            active.update(op.outputs)

    # 2. Backward reachability: which tensors actually contribute to out_var?
    needed: set[str] = {out_var.name} if out_var.name in active else set()
    for op in reversed(builder.ops):
        if any(o in needed for o in op.outputs):
            for inp in op.inputs:
                if inp in active:
                    needed.add(inp)

    # 3. Count how many backward consumers write a gradient for each needed tensor (fan-out)
    grad_writers: dict[str, int] = {}
    for op in reversed(builder.ops):
        if op.bwd_numpy is None or not any(o in needed for o in op.outputs):
            continue
        for inp in op.inputs:
            if inp in needed:
                grad_writers[inp] = grad_writers.get(inp, 0) + 1

    # 4. Build StepGraph: declare all persistent inputs, loss output, and transient tensors
    sg = StepGraph(name=name)
    loss_name = out_var.name
    for tname, (sh, dt) in builder.specs.items():
        is_pers = (tname in builder.persistent_inputs) or (tname == loss_name)
        sg.declare(tname, sh, dt, persistent=is_pers)

    # Declare upstream seed gradient buffer for loss (always 1.0, transient)
    seed_grad_name = f"d_{loss_name}"
    loss_sh, loss_dt = builder.specs[loss_name]
    sg.declare(seed_grad_name, loss_sh, "float32", persistent=False)

    # Declare gradient tensors (final d_<t> and any fan-out partial buffers d_<t>__p<i>)
    grad_dtype_of: dict[str, str] = {loss_name: "float32"}
    partial_names: dict[str, list[str]] = {}
    for tname, count in grad_writers.items():
        sh, dt = builder.specs[tname]
        # Accumulate gradients in float32 for precision on BF16/F16 weights & activations
        gdt = "float32" if dt in ("bfloat16", "float16", "float32") else dt
        grad_dtype_of[tname] = gdt
        sg.declare(f"d_{tname}", sh, gdt, persistent=(tname in wrt_set))
        if count > 1:
            plist: list[str] = []
            for p_idx in range(count):
                pname = f"d_{tname}__p{p_idx}"
                sg.declare(pname, sh, gdt, persistent=False)
                plist.append(pname)
            partial_names[tname] = plist

    # Declare zero-grad persistent buffers for any wrt input that did not affect loss
    for wn in wrt_names:
        gname = f"d_{wn}"
        if gname not in sg.specs:
            sh, dt = builder.specs[wn]
            gdt = "float32" if dt in ("bfloat16", "float16", "float32") else dt
            sg.declare(gname, sh, gdt, persistent=True)

    # 5. Wire reverse-mode backward ops + explicit fan-out accumulation blocks
    # StepGraph runs forward blocks in order [0..N-1], then backward blocks in reverse [N-1..0].
    # We map each forward op to its own Block (with its forward_fn and its paired backward_fn),
    # and insert a trailing seed-init block (loss seed = 1.0) plus fan-out accum blocks as needed.
    # To handle fan-out cleanly inside StepGraph's reverse-order schedule:
    # A tensor `t` written by forward op `i` and read by forward ops `j1 < j2 < ... < jk`:
    # During reverse pass, `jk` runs first (writing `d_t__p0`), ..., `j1` runs last (writing `d_t__p{k-1}`),
    # and immediately after `j1`'s backward (i.e. inside a zero-op-forward helper block placed just BEFORE `j1`),
    # the `grad_accum` backward op sums `[d_t__p0, ..., d_t__p{k-1}] -> d_t` BEFORE `i`'s backward reads `d_t`!

    # Track for each fan-out tensor which forward op index is its EARLIEST consumer `j1`
    earliest_consumer: dict[str, int] = {}
    for idx, op in enumerate(builder.ops):
        if op.bwd_numpy is None or not any(o in needed for o in op.outputs):
            continue
        for inp in op.inputs:
            if inp in partial_names and inp not in earliest_consumer:
                earliest_consumer[inp] = idx

    # Group fan-out accumulators by the earliest consumer index (so they run right AFTER that consumer in bwd)
    accum_before_fwd_idx: dict[int, list[str]] = {}
    for tname, fidx in earliest_consumer.items():
        accum_before_fwd_idx.setdefault(fidx, []).append(tname)

    # Pre-assign partial write slots in reverse order of op execution
    next_partial_idx: dict[str, int] = {t: 0 for t in partial_names}
    op_bwd_targets: dict[int, tuple[str | None, ...]] = {}
    for idx in range(len(builder.ops) - 1, -1, -1):
        op = builder.ops[idx]
        if op.bwd_numpy is None or not any(o in needed for o in op.outputs):
            op_bwd_targets[idx] = tuple(None for _ in op.inputs)
            continue
        targets: list[str | None] = []
        for inp in op.inputs:
            if inp not in needed:
                targets.append(None)
            elif inp in partial_names:
                pidx = next_partial_idx[inp]
                next_partial_idx[inp] = pidx + 1
                targets.append(partial_names[inp][pidx])
            else:
                targets.append(f"d_{inp}")
        op_bwd_targets[idx] = tuple(targets)

    # Record block metadata for GPU compilation later
    block_meta: list[dict[str, Any]] = []

    def _emit_grad_accum_before(op_idx: int) -> None:
        for tname in accum_before_fwd_idx.get(op_idx, ()):
            p_in = tuple(partial_names[tname])
            g_out = f"d_{tname}"

            def _make_accum(partials: tuple[str, ...], dst: str):
                def _bwd(ctx: dict[str, np.ndarray]) -> None:
                    acc = np.zeros_like(ctx[dst], dtype=np.float64)
                    for pn in partials:
                        acc += ctx[pn].astype(np.float64)
                    ctx[dst][...] = acc.astype(ctx[dst].dtype)

                return _bwd

            acc_blk_name = f"grad_accum_{tname}"
            sg.add_block(
                Block(
                    name=acc_blk_name,
                    inputs=(),
                    outputs=(),
                    saved=(),
                    bwd_inputs=p_in,
                    bwd_outputs=(g_out,),
                    forward_fn=None,
                    backward_fn=_make_accum(p_in, g_out),
                    kind="grad_accum",
                )
            )
            block_meta.append(
                {
                    "block_name": acc_blk_name,
                    "kind": "grad_accum",
                    "inputs": (),
                    "outputs": (),
                    "saved": (),
                    "bwd_inputs": p_in,
                    "bwd_outputs": (g_out,),
                    "attrs": {},
                }
            )

    def _make_bwd(fn_bwd, douts_t, dins_t):
        def _b(ctx: dict[str, np.ndarray]) -> None:
            fn_bwd(ctx, douts_t, dins_t)

        return _b

    ckpt_by_start: dict[int, tuple[int, int]] = {
        start: (gid, end) for gid, (start, end) in enumerate(builder.checkpoints)
    }

    # Emit blocks in forward order (lowering checkpoint regions into fwd_only + bwd_only + recompute)
    idx = 0
    n_ops = len(builder.ops)
    while idx < n_ops:
        if idx in ckpt_by_start:
            gid, end = ckpt_by_start[idx]
            region_indices = range(idx, end)
            internal_tensors: set[str] = {
                o for r_idx in region_indices for o in builder.ops[r_idx].outputs
            }

            # Dead-recomputation pruning: seed with internal tensors needed by backward ops in this region.
            # GPU attention & softmax backward read their own output (and attention's lse), so always seed those.
            needed_recomp: set[str] = set()
            for r_idx in region_indices:
                r_op = builder.ops[r_idx]
                r_dins = op_bwd_targets[r_idx]
                r_has_bwd = (r_op.bwd_numpy is not None) and any(d is not None for d in r_dins)
                if not r_has_bwd:
                    continue
                for s in r_op.saved:
                    if s in internal_tensors:
                        needed_recomp.add(s)
                if r_op.kind in ("attention", "softmax"):
                    for o in r_op.outputs:
                        if o in internal_tensors:
                            needed_recomp.add(o)

            recomp_indices: set[int] = set()
            for r_idx in range(end - 1, idx - 1, -1):
                r_op = builder.ops[r_idx]
                if any(o in needed_recomp for o in r_op.outputs):
                    recomp_indices.add(r_idx)
                    for inp in r_op.inputs:
                        if inp in internal_tensors:
                            needed_recomp.add(inp)

            # Declare fresh transient buffers for rematerialized internal tensors
            remap: dict[str, str] = {}
            for r_idx in region_indices:
                if r_idx not in recomp_indices:
                    continue
                for o in builder.ops[r_idx].outputs:
                    sh_o, dt_o = builder.specs[o]
                    rc_name = f"{o}__rc{gid}"
                    sg.declare(rc_name, sh_o, dt_o, persistent=False)
                    remap[o] = rc_name

            # 1. Forward-only blocks: execute forward and immediately drop internal activations
            for r_idx in region_indices:
                r_op = builder.ops[r_idx]
                sg.add_block(
                    Block(
                        name=r_op.name,
                        inputs=r_op.inputs,
                        outputs=r_op.outputs,
                        saved=(),
                        bwd_inputs=(),
                        bwd_outputs=(),
                        forward_fn=r_op.fwd_numpy,
                        backward_fn=None,
                        kind=r_op.kind,
                    )
                )
                block_meta.append(
                    {
                        "block_name": r_op.name,
                        "kind": r_op.kind,
                        "phase_mode": "fwd_only",
                        "inputs": r_op.inputs,
                        "outputs": r_op.outputs,
                        "saved": (),
                        "bwd_inputs": (),
                        "bwd_outputs": (),
                        "bwd_targets": (),
                        "attrs": r_op.attrs,
                    }
                )

            # 2. Backward-only blocks (with fan-out grad_accum right before each earliest consumer)
            for r_idx in region_indices:
                _emit_grad_accum_before(r_idx)
                r_op = builder.ops[r_idx]
                r_dins = op_bwd_targets[r_idx]
                r_has_bwd = (r_op.bwd_numpy is not None) and any(d is not None for d in r_dins)
                if not r_has_bwd:
                    continue
                bwd_inputs = tuple(f"d_{o}" for o in r_op.outputs if o in needed)
                bwd_outputs = tuple(d for d in r_dins if d is not None)
                mapped_ins = tuple(remap.get(t, t) for t in r_op.inputs)
                mapped_outs = tuple(remap.get(t, t) for t in r_op.outputs)
                mapped_saved = tuple(remap.get(t, t) for t in r_op.saved)
                bwd_blk_name = f"{r_op.name}__bwd_{gid}"
                recomp_blk_name = f"{r_op.name}__recomp_{gid}" if r_idx in recomp_indices else None
                raw_bwd = _make_bwd(r_op.bwd_numpy, bwd_inputs, r_dins)
                wrapped_bwd = _wrap_remapped_fn(raw_bwd, (*r_op.saved, *bwd_inputs, *bwd_outputs), remap)
                sg.add_block(
                    Block(
                        name=bwd_blk_name,
                        inputs=(),
                        outputs=(),
                        saved=mapped_saved,
                        bwd_inputs=bwd_inputs,
                        bwd_outputs=bwd_outputs,
                        forward_fn=None,
                        backward_fn=wrapped_bwd,
                        kind=r_op.kind,
                    )
                )
                block_meta.append(
                    {
                        "block_name": bwd_blk_name,
                        "kind": r_op.kind,
                        "phase_mode": "bwd_only",
                        "recompute_block_name": recomp_blk_name,
                        "inputs": mapped_ins,
                        "outputs": mapped_outs,
                        "saved": mapped_saved,
                        "bwd_inputs": bwd_inputs,
                        "bwd_outputs": bwd_outputs,
                        "bwd_targets": r_dins,
                        "attrs": r_op.attrs,
                    }
                )

            # 3. Rematerialization blocks in REVERSE list order so reverse-pass executes them in FORWARD order!
            for r_idx in range(end - 1, idx - 1, -1):
                if r_idx not in recomp_indices:
                    continue
                r_op = builder.ops[r_idx]
                mapped_ins = tuple(remap.get(t, t) for t in r_op.inputs)
                mapped_outs = tuple(remap[t] for t in r_op.outputs)
                recomp_blk_name = f"{r_op.name}__recomp_{gid}"
                wrapped_fwd = _wrap_remapped_fn(r_op.fwd_numpy, (*r_op.inputs, *r_op.outputs), remap)
                sg.add_block(
                    Block(
                        name=recomp_blk_name,
                        inputs=(),
                        outputs=(),
                        saved=(),
                        bwd_inputs=mapped_ins,
                        bwd_outputs=mapped_outs,
                        forward_fn=None,
                        backward_fn=wrapped_fwd,
                        kind=r_op.kind,
                    )
                )
                block_meta.append(
                    {
                        "block_name": recomp_blk_name,
                        "kind": r_op.kind,
                        "phase_mode": "recompute",
                        "inputs": mapped_ins,
                        "outputs": mapped_outs,
                        "saved": (),
                        "bwd_inputs": (),
                        "bwd_outputs": (),
                        "bwd_targets": (),
                        "attrs": r_op.attrs,
                    }
                )

            idx = end
            continue

        # Un-checkpointed op: standard forward + paired backward block
        _emit_grad_accum_before(idx)
        op = builder.ops[idx]
        dins = op_bwd_targets[idx]
        has_bwd = (op.bwd_numpy is not None) and any(d is not None for d in dins)
        bwd_inputs = tuple(f"d_{o}" for o in op.outputs if o in needed) if has_bwd else ()
        bwd_outputs = tuple(d for d in dins if d is not None) if has_bwd else ()
        saved = op.saved if has_bwd else ()

        sg.add_block(
            Block(
                name=op.name,
                inputs=op.inputs,
                outputs=op.outputs,
                saved=saved,
                bwd_inputs=bwd_inputs,
                bwd_outputs=bwd_outputs,
                forward_fn=op.fwd_numpy,
                backward_fn=_make_bwd(op.bwd_numpy, bwd_inputs, dins) if has_bwd else None,
                kind=op.kind,
            )
        )
        block_meta.append(
            {
                "block_name": op.name,
                "kind": op.kind,
                "inputs": op.inputs,
                "outputs": op.outputs,
                "saved": saved,
                "bwd_inputs": bwd_inputs,
                "bwd_outputs": bwd_outputs,
                "bwd_targets": dins,
                "attrs": op.attrs,
            }
        )
        idx += 1

    # Final block: initializes upstream loss seed d_<loss> = 1.0 (and zeros any unused wrt grads)
    unused_wrt_grads = tuple(f"d_{wn}" for wn in wrt_names if wn not in grad_writers)

    def _seed_bwd(ctx: dict[str, np.ndarray]) -> None:
        ctx[seed_grad_name].fill(1.0)
        for ug in unused_wrt_grads:
            ctx[ug].fill(0.0)

    sg.add_block(
        Block(
            name="_loss_seed",
            inputs=(),
            outputs=(),
            saved=(),
            bwd_inputs=(),
            bwd_outputs=(seed_grad_name, *unused_wrt_grads),
            forward_fn=None,
            backward_fn=_seed_bwd,
            kind="_loss_seed",
        )
    )
    block_meta.append(
        {
            "block_name": "_loss_seed",
            "kind": "_loss_seed",
            "inputs": (),
            "outputs": (),
            "saved": (),
            "bwd_inputs": (),
            "bwd_outputs": (seed_grad_name, *unused_wrt_grads),
            "attrs": {"seed_grad": seed_grad_name, "unused_grads": unused_wrt_grads},
        }
    )

    slab_plan = sg.plan_slabs()
    return AutogradStep(
        name=name,
        input_specs=tuple(TensorSpec(k, sh, dt, persistent=True) for k, sh, dt in spec_list),
        wrt_names=wrt_names,
        loss_name=loss_name,
        step_graph=sg,
        slab_plan=slab_plan,
        block_meta=tuple(block_meta),
    )
