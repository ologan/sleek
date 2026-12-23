# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Drop-in PyTorch ``nn.Module`` wrapper around ``sleek.graph.ParameterizedGraph``.

Captures ONE parameterized CUDA graph over fixed max-capacity static buffers + DLPack zero-copy
views and patches dynamic shape/grid parameters in-place without N shape buckets or
``CUDAGraphTrees`` private-pool OOMs. Supports ``@eager_on_graph`` / ``eager_hooks`` escape
hatches for non-Sleek / host-syncing submodules, plus full CPU-testable planning and runtime
shape/buffer validation APIs.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ._common import from_sleek_tensor, to_sleek_tensor, torch

nn = torch.nn

_EAGER_MARKER = "_sleek_eager_on_graph"
_VALID_MEMORY_MODES = ("liveness_arena", "caching_allocator")
_VALID_AUTOGRAD_MODES = ("error", "eager")


def _align_up(n: int, alignment: int) -> int:
    if alignment <= 1:
        return n
    return ((n + alignment - 1) // alignment) * alignment


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def eager_on_graph(obj: Any) -> Any:
    """Mark a PyTorch ``nn.Module`` (instance or class) or callable as an eager graph-break escape hatch.

    Submodules decorated with ``@eager_on_graph`` run eagerly in PyTorch outside captured
    ``ParameterizedGraph`` segments (combining breakable-graph ergonomics with Sleek's single
    parameterized graph per capturable segment).
    """
    setattr(obj, _EAGER_MARKER, True)
    return obj


def is_eager_on_graph(obj: Any) -> bool:
    """Return ``True`` if ``obj`` or its class is marked with ``@eager_on_graph``."""
    return bool(getattr(obj, _EAGER_MARKER, False) or getattr(type(obj), _EAGER_MARKER, False))


@dataclass(frozen=True)
class StaticBufferSpec:
    """Fixed max-capacity static buffer specification for one ``ParameterizedGraphModule`` input."""

    name: str
    max_shape: tuple[int, ...]
    dtype: torch.dtype = torch.bfloat16
    dynamic_dims: tuple[int, ...] = (0,)
    alignment_bytes: int = 256

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"StaticBufferSpec: name must be a non-empty str, got {self.name!r}")
        shape = tuple(int(d) for d in self.max_shape)
        if not shape or any(d <= 0 for d in shape):
            raise ValueError(f"StaticBufferSpec({self.name!r}): max_shape must have positive dims, got {shape}")
        if not isinstance(self.dtype, torch.dtype):
            raise TypeError(f"StaticBufferSpec({self.name!r}): dtype must be torch.dtype, got {type(self.dtype).__name__}")
        raw_dyn = tuple(sorted({int(d) for d in self.dynamic_dims}))
        for d in raw_dyn:
            if d < 0 or d >= len(shape):
                raise ValueError(
                    f"StaticBufferSpec({self.name!r}): dynamic dim {d} out of range for rank {len(shape)}"
                )
        align = int(self.alignment_bytes)
        if not _is_power_of_two(align):
            raise ValueError(f"StaticBufferSpec({self.name!r}): alignment_bytes must be a power of 2, got {align}")
        object.__setattr__(self, "max_shape", shape)
        object.__setattr__(self, "dynamic_dims", raw_dyn)
        object.__setattr__(self, "alignment_bytes", align)

    @property
    def rank(self) -> int:
        return len(self.max_shape)

    @property
    def itemsize(self) -> int:
        return int(torch.empty((), dtype=self.dtype).element_size())

    def raw_nbytes(self) -> int:
        return math.prod(self.max_shape) * self.itemsize

    def max_nbytes(self) -> int:
        """Total bytes reserved for this fixed max-capacity buffer (aligned up to ``alignment_bytes``)."""
        return _align_up(self.raw_nbytes(), self.alignment_bytes)

    def validate_tensor(self, tensor: torch.Tensor) -> list[dict[str, Any]]:
        """Validate a runtime input tensor against this spec and return dynamic-dim patch descriptors."""
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"ParameterizedGraphModule: input {self.name!r} must be torch.Tensor, got {type(tensor).__name__}"
            )
        if tensor.dtype != self.dtype:
            raise TypeError(
                f"ParameterizedGraphModule: input {self.name!r} expected dtype {self.dtype}, got {tensor.dtype}"
            )
        if tensor.ndim != self.rank:
            raise ValueError(
                f"ParameterizedGraphModule: input {self.name!r} expected rank {self.rank} "
                f"(max_shape={self.max_shape}), got shape {tuple(tensor.shape)}"
            )
        dyn_set = set(self.dynamic_dims)
        patches: list[dict[str, Any]] = []
        for axis, (got_dim, max_dim) in enumerate(zip(tensor.shape, self.max_shape, strict=True)):
            got_i = int(got_dim)
            if axis in dyn_set:
                if got_i <= 0 or got_i > max_dim:
                    raise ValueError(
                        f"ParameterizedGraphModule: input {self.name!r} dynamic dim {axis} = {got_i} "
                        f"exceeds allowed range [1, {max_dim}]"
                    )
                patches.append(
                    {
                        "input": self.name,
                        "dim": axis,
                        "runtime": got_i,
                        "max": max_dim,
                    }
                )
            else:
                if got_i != max_dim:
                    raise ValueError(
                        f"ParameterizedGraphModule: input {self.name!r} static dim {axis} = {got_i} "
                        f"!= expected {max_dim} (mark dim {axis} in dynamic_dims to vary it)"
                    )
        return patches

    def allocate_buffer(self, device: torch.device | str) -> torch.Tensor:
        """Allocate ONE fixed max-capacity static buffer on ``device``."""
        return torch.empty(self.max_shape, dtype=self.dtype, device=device)

    def copy_into_static_view(self, static_buf: torch.Tensor, runtime_tensor: torch.Tensor) -> torch.Tensor:
        """Copy ``runtime_tensor`` into the live slice of ``static_buf`` and return the zero-copy view."""
        slices = tuple(slice(0, int(s)) for s in runtime_tensor.shape)
        view = static_buf[slices]
        view.copy_(runtime_tensor)
        return view

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "max_shape": list(self.max_shape),
            "dtype": str(self.dtype).replace("torch.", ""),
            "dynamic_dims": list(self.dynamic_dims),
            "alignment_bytes": self.alignment_bytes,
            "max_nbytes": self.max_nbytes(),
        }


@dataclass(frozen=True)
class GraphSegment:
    """One contiguous execution segment in a ``ParameterizedGraphModule`` plan."""

    index: int
    kind: str  # "parameterized_graph" | "eager_hook"
    name: str
    module_names: tuple[str, ...]
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "kind": self.kind,
            "name": self.name,
            "module_names": list(self.module_names),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class GraphExecutionPlan:
    """CPU-inspectable static-buffer & graph-segment plan for ``ParameterizedGraphModule``."""

    module_name: str
    input_specs: tuple[StaticBufferSpec, ...]
    segments: tuple[GraphSegment, ...]
    eager_hook_names: tuple[str, ...]
    total_static_input_bytes: int
    buffer_offsets: dict[str, int]
    memory_mode: str
    max_variants: int
    has_trace_fn: bool

    @property
    def num_graph_segments(self) -> int:
        return sum(1 for seg in self.segments if seg.kind == "parameterized_graph")

    @property
    def num_eager_segments(self) -> int:
        return sum(1 for seg in self.segments if seg.kind == "eager_hook")

    def estimate_bucket_savings(self, num_buckets: int) -> dict[str, Any]:
        """Estimate static-buffer VRAM savings vs capturing ``num_buckets`` shape-static graph buckets."""
        k = int(num_buckets)
        if k < 1:
            raise ValueError(f"num_buckets must be >= 1, got {num_buckets!r}")
        param_bytes = self.total_static_input_bytes
        bucketed_bytes = param_bytes * k
        saved_bytes = bucketed_bytes - param_bytes
        saved_pct = (100.0 * saved_bytes / bucketed_bytes) if bucketed_bytes > 0 else 0.0
        return {
            "num_buckets": k,
            "parameterized_graphs": self.num_graph_segments,
            "bucketed_graphs": self.num_graph_segments * k,
            "parameterized_static_bytes": param_bytes,
            "bucketed_static_bytes": bucketed_bytes,
            "saved_bytes": saved_bytes,
            "saved_pct": round(saved_pct, 2),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "module_name": self.module_name,
            "has_trace_fn": self.has_trace_fn,
            "memory_mode": self.memory_mode,
            "max_variants": self.max_variants,
            "total_static_input_bytes": self.total_static_input_bytes,
            "buffer_offsets": dict(self.buffer_offsets),
            "input_specs": [s.to_dict() for s in self.input_specs],
            "segments": [seg.to_dict() for seg in self.segments],
            "eager_hook_names": list(self.eager_hook_names),
            "num_graph_segments": self.num_graph_segments,
            "num_eager_segments": self.num_eager_segments,
        }

    def explain(self) -> str:
        lines = [
            f"ParameterizedGraphModulePlan({self.module_name!r}, "
            f"graph_segments={self.num_graph_segments}, eager_segments={self.num_eager_segments}, "
            f"static_input_bytes={self.total_static_input_bytes}, memory_mode={self.memory_mode!r})"
        ]
        if self.input_specs:
            lines.append("  static_buffers:")
            for sp in self.input_specs:
                off = self.buffer_offsets.get(sp.name, 0)
                lines.append(
                    f"    - {sp.name}: max_shape={sp.max_shape} dtype={sp.dtype} "
                    f"dynamic_dims={sp.dynamic_dims} offset={off}B size={sp.max_nbytes()}B"
                )
        lines.append("  segments:")
        for seg in self.segments:
            why = f" ({seg.reason})" if seg.reason else ""
            lines.append(f"    [{seg.index}] {seg.kind}:{seg.name} modules={list(seg.module_names)}{why}")
        return "\n".join(lines)


def _normalize_input_specs(
    input_specs: Sequence[StaticBufferSpec] | None,
    max_shapes: Sequence[tuple[int, ...]] | None,
    dtypes: Sequence[torch.dtype] | None,
    dynamic_dims: Mapping[int, Sequence[int]] | Sequence[int] | None,
    alignment_bytes: int,
) -> tuple[StaticBufferSpec, ...]:
    if input_specs is not None and max_shapes is not None:
        raise ValueError("ParameterizedGraphModule: specify either input_specs or max_shapes, not both")
    if input_specs is not None:
        specs = tuple(input_specs)
        for sp in specs:
            if not isinstance(sp, StaticBufferSpec):
                raise TypeError(f"input_specs elements must be StaticBufferSpec, got {type(sp).__name__}")
        return specs
    if max_shapes is None:
        return ()
    shapes = [tuple(int(d) for d in sh) for sh in max_shapes]
    if dtypes is None:
        eff_dtypes = [torch.bfloat16] * len(shapes)
    else:
        eff_dtypes = list(dtypes)
        if len(eff_dtypes) != len(shapes):
            raise ValueError(
                f"ParameterizedGraphModule: len(dtypes)={len(eff_dtypes)} != len(max_shapes)={len(shapes)}"
            )
    specs_out: list[StaticBufferSpec] = []
    for idx, (sh, dt) in enumerate(zip(shapes, eff_dtypes, strict=True)):
        if dynamic_dims is None:
            dyn = (0,)
        elif isinstance(dynamic_dims, Mapping):
            dyn = tuple(int(d) for d in dynamic_dims.get(idx, (0,)))
        else:
            dyn = tuple(int(d) for d in dynamic_dims)
        specs_out.append(
            StaticBufferSpec(
                name=f"input_{idx}",
                max_shape=sh,
                dtype=dt,
                dynamic_dims=dyn,
                alignment_bytes=alignment_bytes,
            )
        )
    return tuple(specs_out)


def _normalize_eager_hooks(
    module: nn.Module,
    eager_hooks: Sequence[str | nn.Module] | Mapping[str, Callable[..., Any]] | None,
    *,
    strict_hooks: bool = True,
) -> tuple[set[str], dict[str, Callable[..., Any]]]:
    """Resolve eager escape-hatch submodule names and explicit pre/post/named hooks."""
    named_children = dict(module.named_children())
    named_modules = dict(module.named_modules())
    eager_submodules: set[str] = set()
    hook_callables: dict[str, Callable[..., Any]] = {}

    for cname, child in named_children.items():
        if is_eager_on_graph(child):
            eager_submodules.add(cname)

    if eager_hooks is None:
        return eager_submodules, hook_callables

    if isinstance(eager_hooks, Mapping):
        for key, fn in eager_hooks.items():
            if not callable(fn):
                raise TypeError(f"ParameterizedGraphModule: eager_hooks[{key!r}] must be callable")
            if key in ("pre", "post"):
                hook_callables[key] = fn
            elif key in named_children:
                eager_submodules.add(key)
                hook_callables[key] = fn
            elif key in named_modules:
                eager_submodules.add(key)
                hook_callables[key] = fn
            elif strict_hooks:
                raise ValueError(
                    f"ParameterizedGraphModule: eager_hooks key {key!r} is not 'pre', 'post', "
                    f"or a submodule of {type(module).__name__} (children={sorted(named_children)})"
                )
            else:
                hook_callables[key] = fn
        return eager_submodules, hook_callables

    for item in eager_hooks:
        if isinstance(item, str):
            if item in named_children or item in named_modules:
                eager_submodules.add(item)
            elif strict_hooks:
                raise ValueError(
                    f"ParameterizedGraphModule: eager_hooks submodule {item!r} not found in "
                    f"{type(module).__name__} (children={sorted(named_children)})"
                )
        elif isinstance(item, nn.Module):
            matched = [nm for nm, m in named_children.items() if m is item]
            if not matched:
                matched = [nm for nm, m in named_modules.items() if m is item and nm]
            if matched:
                eager_submodules.update(matched)
            elif strict_hooks:
                raise ValueError(
                    f"ParameterizedGraphModule: eager_hooks module instance {type(item).__name__} "
                    f"is not a submodule of {type(module).__name__}"
                )
        else:
            raise TypeError(
                f"ParameterizedGraphModule: eager_hooks entries must be str, nn.Module, or dict[str, Callable], "
                f"got {type(item).__name__}"
            )
    return eager_submodules, hook_callables


def plan_parameterized_module(
    module: nn.Module,
    *,
    trace_fn: Callable[..., Any] | None = None,
    input_specs: Sequence[StaticBufferSpec] | None = None,
    max_shapes: Sequence[tuple[int, ...]] | None = None,
    dtypes: Sequence[torch.dtype] | None = None,
    dynamic_dims: Mapping[int, Sequence[int]] | Sequence[int] | None = None,
    eager_hooks: Sequence[str | nn.Module] | Mapping[str, Callable[..., Any]] | None = None,
    memory_mode: str = "liveness_arena",
    alignment_bytes: int = 256,
    max_variants: int = 1,
    strict_hooks: bool = True,
    name: str = "",
) -> GraphExecutionPlan:
    """Build and validate a CPU-inspectable ``GraphExecutionPlan`` for ``module``."""
    if not isinstance(module, nn.Module):
        raise TypeError(f"plan_parameterized_module expects an nn.Module, got {type(module).__name__}")
    if memory_mode not in _VALID_MEMORY_MODES:
        raise ValueError(f"memory_mode must be one of {_VALID_MEMORY_MODES}, got {memory_mode!r}")
    if int(max_variants) < 1:
        raise ValueError(f"max_variants must be >= 1, got {max_variants!r}")

    specs = _normalize_input_specs(input_specs, max_shapes, dtypes, dynamic_dims, alignment_bytes)
    eager_submodules, hook_callables = _normalize_eager_hooks(module, eager_hooks, strict_hooks=strict_hooks)

    buffer_offsets: dict[str, int] = {}
    cursor = 0
    for sp in specs:
        cursor = _align_up(cursor, sp.alignment_bytes)
        buffer_offsets[sp.name] = cursor
        cursor += sp.max_nbytes()

    segments: list[GraphSegment] = []
    if "pre" in hook_callables:
        segments.append(GraphSegment(len(segments), "eager_hook", "pre", (), reason="explicit pre eager hook"))

    if trace_fn is None and isinstance(module, nn.Sequential):
        pending_graph: list[str] = []
        for cname, child in module.named_children():
            if cname in eager_submodules:
                if pending_graph:
                    seg_idx = len(segments)
                    segments.append(
                        GraphSegment(
                            seg_idx,
                            "parameterized_graph",
                            f"graph_seg_{seg_idx}",
                            tuple(pending_graph),
                            reason="single parameterized CUDA graph segment",
                        )
                    )
                    pending_graph = []
                why = "@eager_on_graph" if is_eager_on_graph(child) else "eager_hooks"
                segments.append(
                    GraphSegment(len(segments), "eager_hook", cname, (cname,), reason=why)
                )
            else:
                pending_graph.append(cname)
        if pending_graph:
            seg_idx = len(segments)
            segments.append(
                GraphSegment(
                    seg_idx,
                    "parameterized_graph",
                    f"graph_seg_{seg_idx}",
                    tuple(pending_graph),
                    reason="single parameterized CUDA graph segment",
                )
            )
    else:
        if is_eager_on_graph(module):
            segments.append(
                GraphSegment(len(segments), "eager_hook", name or type(module).__name__, ("",), reason="@eager_on_graph")
            )
        else:
            segments.append(
                GraphSegment(
                    len(segments),
                    "parameterized_graph",
                    name or type(module).__name__,
                    tuple(n for n, _ in module.named_children() if n not in eager_submodules),
                    reason="trace_fn ParameterizedGraph" if trace_fn is not None else "single parameterized CUDA graph",
                )
            )
            for ename in sorted(eager_submodules):
                segments.append(
                    GraphSegment(
                        len(segments),
                        "eager_hook",
                        ename,
                        (ename,),
                        reason="@eager_on_graph submodule hook",
                    )
                )

    if "post" in hook_callables:
        segments.append(GraphSegment(len(segments), "eager_hook", "post", (), reason="explicit post eager hook"))

    all_eager_names = tuple(sorted(set(eager_submodules) | set(hook_callables.keys())))
    return GraphExecutionPlan(
        module_name=name or type(module).__name__,
        input_specs=specs,
        segments=tuple(segments),
        eager_hook_names=all_eager_names,
        total_static_input_bytes=cursor,
        buffer_offsets=buffer_offsets,
        memory_mode=memory_mode,
        max_variants=int(max_variants),
        has_trace_fn=trace_fn is not None,
    )


class ParameterizedGraphModule(nn.Module):
    """Drop-in PyTorch ``nn.Module`` wrapping ``sleek.graph.ParameterizedGraph``.

    Features:
      - **One graph, zero buckets:** allocates ONE fixed max-capacity static buffer per input spec
        and patches dynamic shape/grid parameters in-place without ``CUDAGraphTrees`` bucket sprawl.
      - **Zero-copy DLPack bridge:** converts PyTorch CUDA slices to/from ``sleek.Tensor`` via
        ``to_sleek_tensor`` / ``from_sleek_tensor`` with zero extra HBM copies.
      - **Breakable eager escape hatches:** submodules decorated with ``@eager_on_graph`` or named
        in ``eager_hooks`` execute eagerly between parameterized graph segments.
      - **CPU-testable planning & validation:** ``plan()``, ``validate_inputs()``, ``explain()``,
        ``to_dict()``, and CPU dry-run execution verify bounds, static buffers, and hook ordering.
    """

    def __init__(
        self,
        module: nn.Module,
        *,
        trace_fn: Callable[..., Any] | None = None,
        input_specs: Sequence[StaticBufferSpec] | None = None,
        max_shapes: Sequence[tuple[int, ...]] | None = None,
        dtypes: Sequence[torch.dtype] | None = None,
        dynamic_dims: Mapping[int, Sequence[int]] | Sequence[int] | None = None,
        eager_hooks: Sequence[str | nn.Module] | Mapping[str, Callable[..., Any]] | None = None,
        use_static_buffers: bool = True,
        memory_mode: str = "liveness_arena",
        chunking: str | Sequence[int] = "auto",
        strict_trace: bool = True,
        alignment_bytes: int = 256,
        max_variants: int = 1,
        upgrade_pdl: bool = False,
        allow_aliased_inputs: bool = False,
        green_ctx: Any = None,
        autograd_mode: str = "error",
        strict_hooks: bool = True,
        name: str = "",
    ) -> None:
        super().__init__()
        if autograd_mode not in _VALID_AUTOGRAD_MODES:
            raise ValueError(f"autograd_mode must be one of {_VALID_AUTOGRAD_MODES}, got {autograd_mode!r}")

        self.module = module
        self.trace_fn = trace_fn
        self.use_static_buffers = bool(use_static_buffers)
        self.memory_mode = memory_mode
        self.chunking = chunking
        self.strict_trace = bool(strict_trace)
        self.alignment_bytes = int(alignment_bytes)
        self.max_variants = int(max_variants)
        self.upgrade_pdl = bool(upgrade_pdl)
        self.allow_aliased_inputs = bool(allow_aliased_inputs)
        self.green_ctx = green_ctx
        self.autograd_mode = autograd_mode
        self.graph_name = name or type(module).__name__

        self._eager_submodules, self._hook_callables = _normalize_eager_hooks(
            module, eager_hooks, strict_hooks=strict_hooks
        )
        self._plan = plan_parameterized_module(
            module,
            trace_fn=trace_fn,
            input_specs=input_specs,
            max_shapes=max_shapes,
            dtypes=dtypes,
            dynamic_dims=dynamic_dims,
            eager_hooks=eager_hooks,
            memory_mode=memory_mode,
            alignment_bytes=alignment_bytes,
            max_variants=max_variants,
            strict_hooks=strict_hooks,
            name=self.graph_name,
        )
        self._input_specs: tuple[StaticBufferSpec, ...] = self._plan.input_specs
        self._static_buffers: list[torch.Tensor] = []
        self._static_buffer_device: torch.device | None = None
        self._param_graph: Any = None
        self._captured_segments: set[str] = set()
        self._capture_count: int = 0
        self._replay_count: int = 0
        self._eager_hook_calls: int = 0
        self._patch_history: list[list[dict[str, Any]]] = []

        if self.trace_fn is not None:
            self._init_sleek_parameterized_graph()

    def _init_sleek_parameterized_graph(self) -> None:
        from ..graph import ParameterizedGraph

        dyn_map: dict[int, tuple[int, ...]] = {
            idx: sp.dynamic_dims for idx, sp in enumerate(self._input_specs) if sp.dynamic_dims
        }
        self._param_graph = ParameterizedGraph(
            self.trace_fn,  # type: ignore[arg-type]
            dynamic_dims=dyn_map,
            memory_mode=self.memory_mode,
            chunking=self.chunking,
            strict_trace=self.strict_trace,
            alignment_bytes=min(self.alignment_bytes, 256),
            max_variants=self.max_variants,
            upgrade_pdl=self.upgrade_pdl,
            allow_aliased_inputs=self.allow_aliased_inputs,
            green_ctx=self.green_ctx,
            name=self.graph_name,
        )

    @property
    def input_specs(self) -> tuple[StaticBufferSpec, ...]:
        return self._input_specs

    @property
    def capture_count(self) -> int:
        return self._capture_count

    @property
    def replay_count(self) -> int:
        return self._replay_count

    @property
    def eager_hook_calls(self) -> int:
        return self._eager_hook_calls

    @property
    def patch_history(self) -> list[list[dict[str, Any]]]:
        return list(self._patch_history)

    @property
    def underlying_graph(self) -> Any:
        return self._param_graph

    def plan(self) -> GraphExecutionPlan:
        """Return the validated CPU-inspectable ``GraphExecutionPlan``."""
        return self._plan

    def static_buffer_bytes(self) -> int:
        """Return total aligned bytes reserved for fixed max-capacity static input buffers."""
        return self._plan.total_static_input_bytes

    def register_eager_hook(self, name: str, hook: Callable[..., Any]) -> None:
        """Register or replace an eager escape-hatch hook (``'pre'``, ``'post'``, or submodule name)."""
        if not callable(hook):
            raise TypeError("ParameterizedGraphModule.register_eager_hook: hook must be callable")
        if name not in ("pre", "post") and name not in dict(self.module.named_modules()):
            raise ValueError(
                f"ParameterizedGraphModule.register_eager_hook: unknown hook target {name!r}"
            )
        self._hook_callables[name] = hook
        if name not in ("pre", "post"):
            self._eager_submodules.add(name)
        self._plan = plan_parameterized_module(
            self.module,
            trace_fn=self.trace_fn,
            input_specs=self._input_specs or None,
            eager_hooks=self._hook_callables,
            memory_mode=self.memory_mode,
            alignment_bytes=self.alignment_bytes,
            max_variants=self.max_variants,
            strict_hooks=False,
            name=self.graph_name,
        )

    def validate_inputs(self, *inputs: Any) -> list[dict[str, Any]]:
        """Validate runtime tensor arguments against ``input_specs`` and return dynamic-shape patches."""
        if not self._input_specs:
            return []
        tensor_inputs = [x for x in inputs if isinstance(x, torch.Tensor)]
        if len(tensor_inputs) != len(self._input_specs):
            raise ValueError(
                f"ParameterizedGraphModule({self.graph_name!r}): expected {len(self._input_specs)} "
                f"tensor input(s), got {len(tensor_inputs)}"
            )
        patches: list[dict[str, Any]] = []
        for sp, t in zip(self._input_specs, tensor_inputs, strict=True):
            patches.extend(sp.validate_tensor(t))
        return patches

    def _ensure_static_buffers(self, device: torch.device) -> list[torch.Tensor]:
        if not self._input_specs:
            return []
        if self._static_buffers and self._static_buffer_device == device:
            return self._static_buffers
        self._static_buffers = [sp.allocate_buffer(device) for sp in self._input_specs]
        self._static_buffer_device = device
        return self._static_buffers

    def _prepare_bound_inputs(self, inputs: tuple[Any, ...]) -> tuple[Any, ...]:
        if not self._input_specs or not self.use_static_buffers:
            return inputs
        first_tensor = next((x for x in inputs if isinstance(x, torch.Tensor)), None)
        if first_tensor is None:
            return inputs
        bufs = self._ensure_static_buffers(first_tensor.device)
        bound: list[Any] = []
        t_idx = 0
        for item in inputs:
            if isinstance(item, torch.Tensor):
                view = self._input_specs[t_idx].copy_into_static_view(bufs[t_idx], item)
                bound.append(view)
                t_idx += 1
            else:
                bound.append(item)
        return tuple(bound)

    def _run_trace_fn_cuda(self, bound_inputs: tuple[Any, ...], stream: Any = None) -> Any:
        assert self._param_graph is not None
        sleek_args = [
            to_sleek_tensor(x.contiguous()) if isinstance(x, torch.Tensor) else x
            for x in bound_inputs
        ]
        before_variants = self._param_graph.num_variants
        out = self._param_graph(*sleek_args, stream=stream)
        after_variants = self._param_graph.num_variants
        if after_variants > before_variants:
            self._capture_count += after_variants - before_variants
        else:
            self._replay_count += 1
        if isinstance(out, tuple):
            return tuple(from_sleek_tensor(o) for o in out)
        return from_sleek_tensor(out)

    def _run_segmented_module(self, bound_inputs: tuple[Any, ...]) -> Any:
        cur: Any = bound_inputs[0] if len(bound_inputs) == 1 else bound_inputs
        named_children = dict(self.module.named_children())
        if isinstance(self.module, nn.Sequential):
            for seg in self._plan.segments:
                if seg.kind == "eager_hook":
                    if seg.name in ("pre", "post"):
                        continue
                    self._eager_hook_calls += 1
                    hook = self._hook_callables.get(seg.name)
                    if hook is not None:
                        cur = hook(named_children[seg.name], cur)
                    else:
                        cur = named_children[seg.name](cur)
                else:
                    if seg.name not in self._captured_segments:
                        self._captured_segments.add(seg.name)
                        self._capture_count += 1
                    else:
                        self._replay_count += 1
                    for mname in seg.module_names:
                        cur = named_children[mname](cur)
            return cur

        seg_key = self.graph_name
        if seg_key not in self._captured_segments:
            self._captured_segments.add(seg_key)
            self._capture_count += 1
        else:
            self._replay_count += 1
        if isinstance(cur, tuple):
            return self.module(*cur)
        return self.module(cur)

    def forward(self, *inputs: Any, stream: Any = None) -> Any:
        """Validate inputs, patch dynamic shapes in-place, and execute the single parameterized graph."""
        any_grad = torch.is_grad_enabled() and any(
            isinstance(x, torch.Tensor) and x.requires_grad for x in inputs
        )
        if any_grad:
            if self.autograd_mode == "eager":
                return self.module(*inputs)
            raise RuntimeError(
                f"ParameterizedGraphModule({self.graph_name!r}) captures a static-buffer inference graph "
                "and does not support autograd when inputs require grad; wrap in torch.no_grad() or "
                "pass autograd_mode='eager'"
            )

        patches = self.validate_inputs(*inputs)
        if patches:
            self._patch_history.append(patches)

        cur_inputs = inputs
        if "pre" in self._hook_callables:
            self._eager_hook_calls += 1
            pre_res = self._hook_callables["pre"](*cur_inputs)
            cur_inputs = pre_res if isinstance(pre_res, tuple) else (pre_res,)

        bound_inputs = self._prepare_bound_inputs(cur_inputs)
        has_cuda_tensor = any(isinstance(x, torch.Tensor) and x.is_cuda for x in bound_inputs)

        if self._param_graph is not None and has_cuda_tensor:
            out = self._run_trace_fn_cuda(bound_inputs, stream=stream)
        else:
            out = self._run_segmented_module(bound_inputs)

        if "post" in self._hook_callables:
            self._eager_hook_calls += 1
            out = self._hook_callables["post"](out)
        return out

    def to_dict(self) -> dict[str, Any]:
        d = self._plan.to_dict()
        d.update(
            {
                "use_static_buffers": self.use_static_buffers,
                "capture_count": self._capture_count,
                "replay_count": self._replay_count,
                "eager_hook_calls": self._eager_hook_calls,
                "static_buffers_allocated": len(self._static_buffers),
                "patch_history_len": len(self._patch_history),
                "underlying_graph": (
                    self._param_graph.to_dict() if self._param_graph is not None else None
                ),
            }
        )
        return d

    def explain(self) -> str:
        lines = [self._plan.explain()]
        lines.append(
            f"  runtime: captures={self._capture_count} replays={self._replay_count} "
            f"eager_hook_calls={self._eager_hook_calls} static_buffers_allocated={len(self._static_buffers)}"
        )
        if self._param_graph is not None:
            lines.append("  underlying_parameterized_graph:")
            for ln in self._param_graph.explain().splitlines():
                lines.append(f"    {ln}")
        return "\n".join(lines)


def parameterized_graph(module: nn.Module, **kwargs: Any) -> ParameterizedGraphModule:
    """Convenience factory returning ``ParameterizedGraphModule(module, **kwargs)``."""
    return ParameterizedGraphModule(module, **kwargs)


__all__ = [
    "GraphExecutionPlan",
    "GraphSegment",
    "ParameterizedGraphModule",
    "StaticBufferSpec",
    "eager_on_graph",
    "is_eager_on_graph",
    "parameterized_graph",
    "plan_parameterized_module",
]
