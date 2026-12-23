# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-functional static reverse-mode tracer lowering directly into ``StepGraph`` + ``SlabPlan``.

Zero hidden global tape, zero ``requires_grad`` flags on ``sleek.Tensor``, zero PyTorch imports.
"""
from __future__ import annotations

import contextlib
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ..dsl._core.graph.slabs import (
    Block,
    CheckpointRegionSummary,
    StepGraph,
    TensorSpec,
    is_recomputing as is_recomputing,
)

_TLS = threading.local()
_MASK64 = (1 << 64) - 1


def _splitmix64(x: int) -> int:
    z = (int(x) + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def rng_key(seed: int, *coords: int) -> int:
    """Derive a stateless 64-bit counter RNG key from ``seed`` and optional coordinates.

    Counter-based keys never mutate global RNG state, so skipping a ``recompute=False`` region
    or replaying a ``recompute=True`` checkpoint region never desynchronizes downstream randomness.
    """
    k = _splitmix64(int(seed) & _MASK64)
    for c in coords:
        k = fold_in(k, int(c))
    return k


def fold_in(key: int, value: int) -> int:
    """Statelessly mix an integer coordinate (step, layer, micro-batch) into a 64-bit RNG key."""
    return _splitmix64((int(key) ^ _splitmix64(int(value) & _MASK64)) & _MASK64)


def split_key(key: int, n: int = 2) -> tuple[int, ...]:
    """Split one stateless 64-bit RNG key into ``n`` independent child keys."""
    cnt = int(n)
    if cnt < 1:
        raise ValueError(f"sleek.autograd.split_key: n must be >= 1, got {n}")
    return tuple(fold_in(key, i) for i in range(cnt))


def current_region() -> str | None:
    """Return the active hierarchical ``ag.region`` / ``ag.checkpoint`` name during tracing, or ``None``."""
    stack = getattr(_TLS, "stack", None)
    if not stack:
        return None
    return stack[-1].current_region()


def in_checkpoint_region() -> bool:
    """Return ``True`` while tracing inside an active ``recompute=True`` checkpoint region."""
    stack = getattr(_TLS, "stack", None)
    if not stack:
        return False
    return stack[-1].in_recompute_region()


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
    out_t = tuple(reversed(out))
    if out_t != s1 and out_t != s2:
        raise ValueError(
            f"sleek.autograd: refusing implicit outer-product broadcast of shapes {s1} and {s2} -> {out_t}; "
            "call sleek.autograd.reshape(...) explicitly to match operand shapes"
        )
    return out_t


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
    region: str | None = None
    saved_override: bool = False


class Var:
    """Traced tensor handle inside ``sleek.autograd`` (no storage, pure static shape/dtype)."""

    __slots__ = ("name", "shape", "dtype", "_builder", "_producer_op")

    def __init__(
        self,
        name: str,
        shape: tuple[int, ...],
        dtype: str,
        builder: "_TraceBuilder",
        producer_op: str | None = None,
    ) -> None:
        self.name = name
        self.shape = tuple(int(d) for d in shape)
        self.dtype = _normalize_dtype(dtype)
        self._builder = builder
        self._producer_op = producer_op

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
        self.checkpoints: list[tuple[int, int, str]] = []
        self.saved_regions: list[tuple[int, int, str]] = []
        self._region_stack: list[str] = []
        self._recompute_depth = 0
        self._saved_subregion_depth = 0
        self._counter = 0

    def current_region(self) -> str | None:
        return "/".join(self._region_stack) if self._region_stack else None

    def in_recompute_region(self) -> bool:
        return self._recompute_depth > 0 and self._saved_subregion_depth == 0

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
        saved_output_indices: tuple[int, ...] = (),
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
            out_vars.append(Var(oname, sh_t, dt_s, self, producer_op=kind))
        base_saved = in_names if saved is None else tuple(saved)
        out_saved = tuple(out_names[i] for i in saved_output_indices)
        saved_names = tuple(dict.fromkeys((*base_saved, *out_saved)))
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
                region=self.current_region(),
                saved_override=self._saved_subregion_depth > 0,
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
                region=self.current_region(),
                saved_override=self._saved_subregion_depth > 0,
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
    fwd_gpu: Callable[[dict[str, Any], tuple[str, ...], tuple[str, ...]], None] | None = None,
    bwd_gpu: Callable[[dict[str, Any], tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str | None, ...]], None] | None = None,
    saved_input_indices: tuple[int, ...] | None = None,
    saved_output_indices: tuple[int, ...] = (),
    attrs: dict[str, Any] | None = None,
    deterministic: bool = True,
) -> tuple[Var, ...]:
    """Register any custom differentiable kernel inside a traced ``sleek.autograd`` function.

    Pass optional ``fwd_gpu(ctx, ins, outs)`` and ``bwd_gpu(ctx, ins, outs, douts, dins)``
    callbacks to execute custom Sleek ``@kernel`` ops directly on GPU inside the static
    ``StepGraph`` and single-``CUDAGraph`` capture (including across ``ag.checkpoint`` remaps).
    Pass ``deterministic=False`` for non-deterministic ops (e.g., stochastic routing / unseeded
    sampling); Sleek will then refuse to place the op inside a ``recompute=True`` checkpoint
    region at CPU trace time so forward and backward replay can never silently diverge.
    """
    builder = _active_trace()
    if not deterministic and builder.in_recompute_region():
        reg = builder.current_region() or "<checkpoint>"
        raise ValueError(
            f"sleek.autograd.custom_vjp({name!r}): non-deterministic op (deterministic=False) "
            f"cannot run inside recomputed region {reg!r} because replay can diverge from forward; "
            "wrap it in ag.region(..., recompute=False), move it outside the checkpoint, or stash its discrete outputs"
        )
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

    op_attrs = dict(attrs or {})
    op_attrs["deterministic"] = bool(deterministic)
    if fwd_gpu is not None:
        op_attrs["_fwd_gpu"] = fwd_gpu
    if bwd_gpu is not None:
        op_attrs["_bwd_gpu"] = bwd_gpu
    builder.ops.append(
        _OpNode(
            name=builder._fresh(name),
            kind=f"custom:{name}",
            inputs=in_names,
            outputs=out_names_t,
            saved=saved,
            attrs=op_attrs,
            fwd_numpy=_fwd,
            bwd_numpy=bwd_numpy,
            region=builder.current_region(),
            saved_override=builder._saved_subregion_depth > 0,
        )
    )
    return tuple(out_vars)


@contextlib.contextmanager
def region(name: str, *, recompute: bool | None = None):
    """Label a source-aligned region inside ``sleek.autograd`` with optional static recomputation.

    * ``recompute=None`` (default): purely names the region (inheriting any enclosing recompute policy).
    * ``recompute=True``: drops internal activations after forward and rematerializes only the tensors
      needed by backward (with automatic dead-recomputation pruning) inside the same static ``StepGraph``.
    * ``recompute=False``: explicitly saves activations produced in this region — including as an
      explicit save sub-region nested inside an enclosing ``recompute=True`` region (e.g. save
      attention, recompute MLP).
    """
    builder = _active_trace()
    clean = str(name).strip()
    if not clean:
        raise ValueError("sleek.autograd.region: name must be a non-empty string")
    if recompute is True and builder._recompute_depth > 0:
        raise ValueError("sleek.autograd.checkpoint: nested checkpoints (recompute=True) are not supported")

    builder._region_stack.append(clean)
    full_name = builder.current_region() or clean
    start_idx = len(builder.ops)
    pushed_recomp = recompute is True
    pushed_saved_sub = recompute is False and builder._recompute_depth > 0
    if pushed_recomp:
        builder._recompute_depth += 1
    if pushed_saved_sub:
        builder._saved_subregion_depth += 1
    try:
        yield full_name
    finally:
        if pushed_saved_sub:
            builder._saved_subregion_depth -= 1
        if pushed_recomp:
            builder._recompute_depth -= 1
        builder._region_stack.pop()

    end_idx = len(builder.ops)
    if end_idx > start_idx:
        if pushed_recomp:
            builder.checkpoints.append((start_idx, end_idx, full_name))
        elif recompute is False and builder._recompute_depth == 0:
            builder.saved_regions.append((start_idx, end_idx, full_name))


def checkpoint(
    fn: Callable[..., Any],
    *args: Any,
    name: str | None = None,
    recompute: bool = True,
    **kwargs: Any,
) -> Any:
    """Static-graph region activation checkpointing for ``sleek.autograd``.

    Drops intermediate activations produced inside ``fn(*args, **kwargs)`` at the end of the
    region's forward pass (immediately releasing their transient slab bytes for subsequent layers)
    and rematerializes only the activations needed by backward right before the region's backward
    blocks execute — inside the exact same static ``StepGraph``, ``SlabPlan``, and ``CUDAGraph``.
    Pass ``recompute=False`` to keep the region explicitly saved while still annotating it in
    ``liveness_report()`` and captured ``CUDAGraph`` regions.
    """
    builder = _active_trace()
    raw_name = name if name is not None else getattr(fn, "__name__", None)
    if not raw_name or raw_name == "<lambda>":
        raw_name = f"ckpt_{len(builder.checkpoints) + len(builder.saved_regions)}"
    with region(raw_name, recompute=bool(recompute)):
        return fn(*args, **kwargs)


def _effective_saved(op: _OpNode, dins: tuple[str | None, ...]) -> tuple[str, ...]:
    """Prune saved inputs provably unread by backward (e.g. rope x when cos/sin are fixed)."""
    if op.kind == "rope" and len(dins) >= 3 and dins[1] is None and dins[2] is None:
        return tuple(s for s in op.saved if s != op.inputs[0])
    if op.kind in ("linear", "matmul", "mul") and len(dins) >= 2:
        drop: set[str] = set()
        if dins[0] is None:
            drop.add(op.inputs[1])
        if dins[1] is None:
            drop.add(op.inputs[0])
        if drop:
            return tuple(s for s in op.saved if s not in drop)
    if op.kind in ("rms_norm", "layer_norm") and len(dins) >= 2 and dins[0] is None:
        return tuple(s for s in op.saved if s != op.inputs[1])
    if op.kind == "add_rms_norm" and len(dins) >= 3 and dins[0] is None and dins[1] is None:
        return tuple(s for s in op.saved if s != op.inputs[2])
    return op.saved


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
    fn: Callable[..., Var | tuple[Var, Mapping[str, Var]]],
    *,
    specs: dict[str, tuple[tuple[int, ...], str]] | list[tuple[str, tuple[int, ...], str]],
    argnums: tuple[int, ...] | list[int] | None = None,
    name: str = "autograd_step",
    optimize: bool = True,
):
    """Trace ``fn`` purely on CPU and lower forward + reverse-mode backward into a ``StepGraph`` + ``SlabPlan``."""
    from ._compiled import AutogradStep
    from ._opt import optimize_traced_ops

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
        raw_out = fn(*in_vars)
    finally:
        stack.pop()

    aux_names: dict[str, str] = {}
    if isinstance(raw_out, tuple):
        if len(raw_out) != 2:
            raise TypeError(
                "sleek.autograd: forward function returning a tuple must return (loss, aux_dict), "
                f"got tuple of length {len(raw_out)}"
            )
        out_var, aux_raw = raw_out
        if not isinstance(aux_raw, Mapping):
            raise TypeError(
                f"sleek.autograd: auxiliary outputs must be a Mapping[str, Var], got {type(aux_raw).__name__}"
            )
        for k, v in aux_raw.items():
            if not isinstance(k, str) or not k.strip():
                raise ValueError(f"sleek.autograd: auxiliary output key must be a non-empty str, got {k!r}")
            if not isinstance(v, Var):
                raise TypeError(
                    f"sleek.autograd: auxiliary output {k!r} must be a traced Var, got {type(v).__name__}"
                )
            if v._builder is not builder:
                raise ValueError(
                    f"sleek.autograd: auxiliary output {k!r} ({v.name!r}) does not belong to the active trace"
                )
            aux_names[str(k)] = v.name
    else:
        out_var = raw_out

    if not isinstance(out_var, Var):
        raise TypeError(f"sleek.autograd: forward function must return a traced Var, got {type(out_var).__name__}")
    if out_var._builder is not builder:
        raise ValueError(f"sleek.autograd: loss output ({out_var.name!r}) does not belong to the active trace")
    out_numel = 1
    for d in out_var.shape:
        out_numel *= d
    if out_numel != 1:
        raise ValueError(
            f"sleek.autograd: value_and_grad expects a scalar (1-element) loss output, got shape {out_var.shape}"
        )

    wrt_names = tuple(spec_list[i][0] for i in wrt_indices)
    wrt_set = set(wrt_names)
    aux_tensor_names = set(aux_names.values())

    optimizations = (
        optimize_traced_ops(
            builder,
            loss_name=out_var.name,
            wrt_set=wrt_set,
            protected_outputs=aux_tensor_names,
        )
        if optimize
        else ()
    )

    # 1. Forward dependency analysis: which tensors depend on at least one wrt input?
    active: set[str] = set(wrt_set)
    for op in builder.ops:
        if op.bwd_numpy is not None and any(inp in active for inp in op.inputs):
            active.update(op.outputs)

    # 2. Backward reachability: which tensors actually contribute to out_var?
    needed: set[str] = {out_var.name} if out_var.name in active else set()
    for op in reversed(builder.ops):
        if op.bwd_numpy is not None and any(o in needed for o in op.outputs):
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

    # 4. Build StepGraph: declare all persistent inputs, loss output, aux outputs, and transient tensors
    sg = StepGraph(name=name)
    loss_name = out_var.name
    for tname, (sh, dt) in builder.specs.items():
        is_pers = (tname in builder.persistent_inputs) or (tname == loss_name) or (tname in aux_tensor_names)
        sg.declare(tname, sh, dt, persistent=is_pers)

    # Declare upstream seed gradient buffer for loss (always 1.0, transient)
    seed_grad_name = f"d_{loss_name}"
    loss_sh, loss_dt = builder.specs[loss_name]
    sg.declare(seed_grad_name, loss_sh, "float32", persistent=False)

    # Declare final gradient tensors d_<t> (in-place running accumulation avoids O(K) live partials)
    grad_dtype_of: dict[str, str] = {loss_name: "float32"}
    for tname in grad_writers:
        sh, dt = builder.specs[tname]
        # Accumulate gradients in float32 for precision on BF16/F16 weights & activations
        gdt = "float32" if dt in ("bfloat16", "float16", "float32") else dt
        grad_dtype_of[tname] = gdt
        sg.declare(f"d_{tname}", sh, gdt, persistent=(tname in wrt_set))

    # Declare zero-grad persistent buffers for any wrt input that did not affect loss
    for wn in wrt_names:
        gname = f"d_{wn}"
        if gname not in sg.specs:
            sh, dt = builder.specs[wn]
            gdt = "float32" if dt in ("bfloat16", "float16", "float32") else dt
            sg.declare(gname, sh, gdt, persistent=True)

    # 5. Wire reverse-mode backward ops + in-place running fan-out accumulation blocks
    # StepGraph runs forward blocks in order [0..N-1], then backward blocks in reverse [N-1..0].
    # For a tensor `t` with K > 1 backward writes (e.g. tied weights across K loop iterations or
    # residual fan-out):
    #   - The FIRST reverse-order writer initializes `d_<t>` directly (0 extra transient buffer).
    #   - Every SUBSEQUENT write (including additional occurrences within the same op, e.g. `x * x`)
    #     writes into a short-lived transient `d_<t>__tmp{s}` which is immediately summed into
    #     `d_<t>` by a `grad_accum` block placed right before that op (so it executes right AFTER
    #     that op in reverse order), releasing `d_<t>__tmp{s}` immediately for O(1) slab packing!
    initialized_grad: set[str] = set()
    tmp_counter: dict[str, int] = {}
    accum_before_fwd_idx: dict[int, list[tuple[str, tuple[str, ...]]]] = {}
    op_bwd_targets: dict[int, tuple[str | None, ...]] = {}
    for idx in range(len(builder.ops) - 1, -1, -1):
        op = builder.ops[idx]
        if op.bwd_numpy is None or not any(o in needed for o in op.outputs):
            op_bwd_targets[idx] = tuple(None for _ in op.inputs)
            continue
        targets: list[str | None] = []
        op_extras: dict[str, list[str]] = {}
        for inp in op.inputs:
            if inp not in needed:
                targets.append(None)
            elif inp not in initialized_grad:
                initialized_grad.add(inp)
                targets.append(f"d_{inp}")
            else:
                k_tmp = tmp_counter.get(inp, 0)
                tmp_counter[inp] = k_tmp + 1
                tmp_name = f"d_{inp}__tmp{k_tmp}"
                sh, _ = builder.specs[inp]
                sg.declare(tmp_name, sh, grad_dtype_of[inp], persistent=False)
                targets.append(tmp_name)
                op_extras.setdefault(inp, []).append(tmp_name)
        op_bwd_targets[idx] = tuple(targets)
        if op_extras:
            accum_before_fwd_idx[idx] = [(tn, tuple(bufs)) for tn, bufs in op_extras.items()]

    # Record block metadata for GPU compilation later
    block_meta: list[dict[str, Any]] = []
    accum_seq_counter: dict[str, int] = {}

    def _emit_grad_accum_before(op_idx: int) -> None:
        for tname, tmp_bufs in accum_before_fwd_idx.get(op_idx, ()):
            g_out = f"d_{tname}"
            p_in = (g_out, *tmp_bufs)

            def _make_accum(partials: tuple[str, ...], dst: str):
                def _bwd(ctx: dict[str, np.ndarray]) -> None:
                    acc = ctx[partials[0]].astype(np.float64)
                    for pn in partials[1:]:
                        acc = acc + ctx[pn].astype(np.float64)
                    ctx[dst][...] = acc.astype(ctx[dst].dtype)

                return _bwd

            seq_i = accum_seq_counter.get(tname, 0)
            accum_seq_counter[tname] = seq_i + 1
            acc_blk_name = f"grad_accum_{tname}_{seq_i}"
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
                    region=builder.ops[op_idx].region,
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
                    "region": builder.ops[op_idx].region,
                }
            )

    def _make_bwd(fn_bwd, douts_t, dins_t):
        def _b(ctx: dict[str, np.ndarray]) -> None:
            fn_bwd(ctx, douts_t, dins_t)

        return _b

    ckpt_by_start: dict[int, tuple[int, int, str]] = {
        start: (gid, end, rname) for gid, (start, end, rname) in enumerate(builder.checkpoints)
    }
    persistent_set: set[str] = {k for k, sp in sg.specs.items() if sp.persistent}
    region_summaries: list[CheckpointRegionSummary] = []

    def _nbytes_of(tname: str) -> int:
        sp = sg.specs.get(tname)
        return sp.nbytes if sp is not None else 0

    # Emit blocks in forward order (lowering checkpoint regions into fwd_only + bwd_only + recompute)
    idx = 0
    n_ops = len(builder.ops)
    while idx < n_ops:
        if idx in ckpt_by_start:
            gid, end, ckpt_name = ckpt_by_start[idx]
            region_indices = range(idx, end)
            saved_sub_indices: set[int] = {
                r_idx for r_idx in region_indices if builder.ops[r_idx].saved_override
            }
            droppable_tensors: set[str] = {
                o
                for r_idx in region_indices
                if r_idx not in saved_sub_indices
                for o in builder.ops[r_idx].outputs
            }

            # Dead-recomputation pruning: seed with droppable internal tensors needed by backward ops in this region.
            # Ops inside explicit recompute=False sub-regions keep their outputs saved directly from forward.
            needed_recomp: set[str] = set()
            for r_idx in region_indices:
                r_op = builder.ops[r_idx]
                r_dins = op_bwd_targets[r_idx]
                r_has_bwd = (r_op.bwd_numpy is not None) and any(d is not None for d in r_dins)
                if not r_has_bwd:
                    continue
                for s in _effective_saved(r_op, r_dins):
                    if s in droppable_tensors:
                        needed_recomp.add(s)
                if r_op.kind in ("attention", "softmax") and r_idx not in saved_sub_indices:
                    for o in r_op.outputs:
                        if o in droppable_tensors:
                            needed_recomp.add(o)

            recomp_indices: set[int] = set()
            for r_idx in range(end - 1, idx - 1, -1):
                if r_idx in saved_sub_indices:
                    continue
                r_op = builder.ops[r_idx]
                if any(o in needed_recomp for o in r_op.outputs):
                    recomp_indices.add(r_idx)
                    for inp in r_op.inputs:
                        if inp in droppable_tensors:
                            needed_recomp.add(inp)

            # Compute region stats & bloat warning (boundary transient inputs retained vs internal saved bytes freed)
            freed_internal: set[str] = set()
            for r_idx in region_indices:
                if r_idx in saved_sub_indices:
                    continue
                r_op = builder.ops[r_idx]
                r_dins = op_bwd_targets[r_idx]
                if r_op.bwd_numpy is not None and any(d is not None for d in r_dins):
                    for s in _effective_saved(r_op, r_dins):
                        if s in droppable_tensors and s not in persistent_set:
                            freed_internal.add(s)
                    if r_op.kind in ("attention", "softmax"):
                        for o in r_op.outputs:
                            if o in droppable_tensors and o not in persistent_set:
                                freed_internal.add(o)
            boundary_inputs: set[str] = set()
            for r_idx in recomp_indices:
                for inp in builder.ops[r_idx].inputs:
                    if inp not in droppable_tensors and inp not in persistent_set:
                        boundary_inputs.add(inp)
            internal_freed_b = sum(_nbytes_of(t) for t in freed_internal)
            boundary_in_b = sum(_nbytes_of(t) for t in boundary_inputs)
            ops_total = end - idx
            ops_recomp = len(recomp_indices)
            ops_saved_sub = len(saved_sub_indices)
            ops_pruned = ops_total - ops_saved_sub - ops_recomp
            bloat_warn: str | None = None
            if ops_recomp > 0 and boundary_in_b > internal_freed_b:
                bloat_warn = (
                    f"checkpoint region {ckpt_name!r} retains {boundary_in_b:,} B of boundary transient inputs "
                    f"to free only {internal_freed_b:,} B of internal activations "
                    "(consider recompute=False or widening the region)"
                )
            elif ops_recomp == 0 and ops_saved_sub == 0 and internal_freed_b == 0:
                bloat_warn = (
                    f"checkpoint region {ckpt_name!r} frees 0 B of internal activations "
                    "(no internal intermediates needed by backward)"
                )
            region_summaries.append(
                CheckpointRegionSummary(
                    name=ckpt_name,
                    recompute=True,
                    ops_total=ops_total,
                    ops_recomputed=ops_recomp,
                    ops_pruned=ops_pruned,
                    ops_saved_subregion=ops_saved_sub,
                    boundary_input_bytes=boundary_in_b,
                    internal_freed_bytes=internal_freed_b,
                    bloat_warning=bloat_warn,
                )
            )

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

            # 1. Forward-only blocks: execute forward and immediately drop droppable internal activations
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
                        region=r_op.region or ckpt_name,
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
                        "region": r_op.region or ckpt_name,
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
                eff_saved = _effective_saved(r_op, r_dins)
                mapped_ins = tuple(remap.get(t, t) for t in r_op.inputs)
                mapped_outs = tuple(remap.get(t, t) for t in r_op.outputs)
                mapped_saved = tuple(remap.get(t, t) for t in eff_saved)
                bwd_blk_name = f"{r_op.name}__bwd_{gid}"
                recomp_blk_name = f"{r_op.name}__recomp_{gid}" if r_idx in recomp_indices else None
                raw_bwd = _make_bwd(r_op.bwd_numpy, bwd_inputs, r_dins)
                wrapped_bwd = _wrap_remapped_fn(raw_bwd, (*eff_saved, *bwd_inputs, *bwd_outputs), remap)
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
                        region=r_op.region or ckpt_name,
                    )
                )
                block_meta.append(
                    {
                        "block_name": bwd_blk_name,
                        "fwd_block_name": r_op.name,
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
                        "region": r_op.region or ckpt_name,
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
                        region=r_op.region or ckpt_name,
                        is_recompute=True,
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
                        "region": r_op.region or ckpt_name,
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
        saved = _effective_saved(op, dins) if has_bwd else ()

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
                region=op.region,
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
                "region": op.region,
            }
        )
        idx += 1

    # Record summaries for explicit recompute=False saved regions (outside checkpoints)
    for start, end, sname in builder.saved_regions:
        region_summaries.append(
            CheckpointRegionSummary(
                name=sname,
                recompute=False,
                ops_total=end - start,
                ops_recomputed=0,
                ops_pruned=0,
                ops_saved_subregion=0,
                boundary_input_bytes=0,
                internal_freed_bytes=0,
                bloat_warning=None,
            )
        )

    # Final block: initializes upstream loss seed d_<loss> = 1.0 (and zeros any unused wrt grads)
    unused_wrt_names = tuple(wn for wn in wrt_names if wn not in grad_writers and wn != loss_name)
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

    # Compile-time footgun diagnostics (e.g. unfused large-vocab materialized logits)
    step_warnings: list[str] = []
    prod_kind = {o_nm: op.kind for op in builder.ops for o_nm in op.outputs}
    for op in builder.ops:
        if op.kind == "cross_entropy" and op.inputs:
            logits_nm = op.inputs[0]
            lsp = sg.specs.get(logits_nm)
            if lsp is not None and len(lsp.shape) >= 2 and int(lsp.shape[-1]) >= 16384:
                mib = float(lsp.nbytes) / float(1 << 20)
                if prod_kind.get(logits_nm) in ("matmul", "linear") and not optimize:
                    step_warnings.append(
                        f"Materialized cross-entropy logits {logits_nm}:{list(lsp.shape)}[{lsp.dtype}] "
                        f"({mib:.1f} MiB) with optimize=False — large-vocab logits dominate activation VRAM. "
                        "Pass optimize=True (auto-fuses matmul+cross_entropy) or call ag.linear_cross_entropy(...) directly."
                    )
                else:
                    step_warnings.append(
                        f"Large-vocab materialized cross-entropy logits {logits_nm}:{list(lsp.shape)}[{lsp.dtype}] "
                        f"({mib:.1f} MiB) — consider ag.linear_cross_entropy(hidden, lm_head, targets) to avoid "
                        "materializing [N, V] logits."
                    )

    return AutogradStep(
        name=name,
        input_specs=tuple(TensorSpec(k, sh, dt, persistent=True) for k, sh, dt in spec_list),
        wrt_names=wrt_names,
        loss_name=loss_name,
        step_graph=sg,
        slab_plan=slab_plan,
        block_meta=tuple(block_meta),
        unused_wrt_names=unused_wrt_names,
        checkpoint_regions=tuple(region_summaries),
        optimizations=optimizations,
        warnings=tuple(step_warnings),
        aux_names=aux_names,
    )
