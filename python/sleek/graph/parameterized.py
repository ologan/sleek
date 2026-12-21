# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Parameterized Dynamic-Shape CUDA Graphs (Phases 1–3) for Sleek (CUDA 13.5).

First-class runtime primitive solving BOTH dynamic memory pointers and symbolic dynamic shapes
without private-pool VRAM fragmentation, input copies, or static bucket padding:
  - Symbolic tracing via ``SymInt`` / ``SymPtr`` / ``SymTensor`` with strict unsafe-concretization checks.
  - Meta-function isolation via ``LocalDispatchScope`` (per-node function swap without cache explosion).
  - Three-tier kernel integration:
      * Tier 1: ``NativeKernel`` (direct PTX/cubin), ``copy``, ``fill``, CUDA 13.5 ``memcpy_batch``.
      * Tier 2: Sleek ``@kernel`` / CuTe-DSL ``CompiledKernel`` (manifest guards + ``cuFuncGetParamInfo`` +
                ``cuTensorMapReplaceAddress`` for TMA) + extensible ``register_kernel_parameterizer`` hook.
      * Tier 3: Opt-in ``opaque_call`` dual-capture byte-diffing fallback (cuBLAS/cuDNN/FlashInfer).
  - Fast per-invocation Rust pipeline (``NativePatchExecutor``): guards -> SymExpr VM -> liveness-planned
    contiguous arena (or caching allocator) with zero intermediate Python ``Tensor``s -> progressive
    runtime graph chunking (``4 -> 8 -> 16 -> ...``) -> ``cuGraphLaunch`` -> post-launch ``Tensor`` wrapping.
  - Alignment invariants & ``StaticAddress`` (``address_pinned=True``) safety for NCCL/NVSHMEM/RDMA buffers.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .. import _native, cuda
from .._tensor import Tensor, _bits, _contig_strides, empty
from .sym import (
    GUARD_EQ,
    ParameterizationError,
    SymExprCompiler,
    SymFloat,
    SymGuard,
    SymInt,
    SymPtr,
    SymTensor,
    SymTraceContext,
    UnsafeConcretizationError,
    _as_sym_int,
    align_up,
    sym_max,
)

# ------------------------------------------------------------------------------------------- Tier 1 NativeKernel


class NativeKernel:
    """Direct PTX/cubin CUDA kernel (Tier 1) that integrates natively with ``ParameterizedGraph``."""

    def __init__(self, image: str | bytes, name: str) -> None:
        self._nk = _native.NativeKernel(image, str(name))
        self.name = str(name)

    @property
    def func(self) -> int:
        return int(self._nk.func)

    def param_layout(self) -> list[tuple[int, int]]:
        """Exact ``[(offset, size), ...]`` from ``cuFuncGetParamInfo``."""
        return [(int(o), int(s)) for o, s in self._nk.param_layout()]

    def launch(
        self,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: Sequence[Any],
        *,
        smem: int = 0,
        stream: cuda.Stream | None = None,
        pdl: bool = False,
    ) -> None:
        """Launch eagerly on ``stream`` (or current stream) with concrete tensors/scalars."""
        specs: list[tuple[str, Any]] = []
        keep: list[Any] = []
        for a in args:
            if isinstance(a, tuple) and len(a) == 2 and isinstance(a[0], str):
                k, v = a
                if hasattr(v, "data_ptr"):
                    keep.append(v)
                    specs.append((k, int(v.data_ptr())))
                else:
                    specs.append((k, v))
            elif hasattr(a, "data_ptr"):
                keep.append(a)
                specs.append(("u64", int(a.data_ptr())))
            elif isinstance(a, bool):
                specs.append(("i32", int(a)))
            elif isinstance(a, int):
                specs.append(("i32", int(a)))
            elif isinstance(a, float):
                specs.append(("f32", float(a)))
            elif isinstance(a, (bytes, bytearray)):
                specs.append(("bytes", bytes(a)))
            else:
                raise TypeError(f"Unsupported NativeKernel argument type: {type(a).__name__}")
        from .. import _capture

        if _capture.depth and keep:
            _capture.keep(*keep)
        raw_s = None if stream is None else stream._s
        self._nk.launch(
            (int(grid[0]), int(grid[1]), int(grid[2])),
            (int(block[0]), int(block[1]), int(block[2])),
            specs,
            int(smem),
            raw_s,
            bool(pdl),
        )

    def __repr__(self) -> str:
        return repr(self._nk)


# ------------------------------------------------------------------------------------------- Tier 2 Extensible Registry

_EXTERNAL_PARAMETERIZERS: list[tuple[Callable[[Any], bool], Callable[..., Any]]] = []


def register_kernel_parameterizer(
    predicate: Callable[[Any], bool],
    handler: Callable[..., Any],
) -> None:
    """Register a Tier-2 JIT kernel parameterizer (e.g. Triton) without coupling core Sleek to that JIT."""
    _EXTERNAL_PARAMETERIZERS.append((predicate, handler))


# ------------------------------------------------------------------------------------------- Pure-Python Planners


@dataclass(frozen=True)
class ArenaLayout:
    """Symbolic liveness-planned single contiguous arena layout for pure intermediates."""

    slot_offsets: dict[int, SymInt]
    total_bytes: SymInt
    naive_hint_bytes: int
    packed_hint_bytes: int
    color_count: int

    @property
    def saved_pct(self) -> float:
        if self.naive_hint_bytes <= 0:
            return 0.0
        return max(0.0, 100.0 * (1.0 - self.packed_hint_bytes / float(self.naive_hint_bytes)))


def plan_liveness_arena(
    intermediates: Sequence[tuple[int, SymInt, int, int]],
    *,
    align_bytes: int = 512,
) -> ArenaLayout:
    """Pack pure-intermediate slots ``(slot_id, size_sym, first_op, last_op)`` into disjoint symbolic colors.

    Two intermediates whose ``[first_op, last_op]`` intervals do not overlap share the same arena
    region, whose symbolic size is ``align_up(max(size_sym in color), align_bytes)``.
    """
    if not intermediates:
        return ArenaLayout(
            slot_offsets={},
            total_bytes=SymInt.const(0),
            naive_hint_bytes=0,
            packed_hint_bytes=0,
            color_count=0,
        )
    # Sort by interval start, then largest concrete size first (classic greedy interval coloring)
    ordered = sorted(intermediates, key=lambda x: (x[2], -x[1].hint, x[0]))
    colors: list[dict[str, Any]] = []
    for slot_id, size_sym, first_op, last_op in ordered:
        aligned = align_up(size_sym, align_bytes)
        placed = False
        for c in colors:
            # Disjoint iff all intervals in color end strictly before first_op
            if c["end"] < first_op:
                c["slots"].append(slot_id)
                c["size"] = sym_max(c["size"], aligned)
                c["end"] = max(c["end"], last_op)
                placed = True
                break
        if not placed:
            colors.append({"slots": [slot_id], "size": aligned, "end": last_op})

    slot_offsets: dict[int, SymInt] = {}
    cur_offset = SymInt.const(0)
    for c in colors:
        for sid in c["slots"]:
            slot_offsets[sid] = cur_offset
        cur_offset = cur_offset + c["size"]

    naive_bytes = sum(align_up(sz, align_bytes).hint for _, sz, _, _ in intermediates)
    return ArenaLayout(
        slot_offsets=slot_offsets,
        total_bytes=cur_offset,
        naive_hint_bytes=naive_bytes,
        packed_hint_bytes=cur_offset.hint,
        color_count=len(colors),
    )


def plan_progressive_chunks(num_ops: int, chunking: str | Sequence[int] = "auto") -> list[tuple[int, int]]:
    """Split ``num_ops`` operations into progressive ``[start, end)`` chunk spans for cold-stream overlap.

    - ``"none"``: single monolithic chunk ``[(0, num_ops)]``.
    - ``"auto"``: monolithic when ``num_ops < 12``; otherwise progressive ``4 -> 8 -> 16 -> 32 -> ...``.
    - Explicit sequence ``[c0, c1, ...]``: exact chunk sizes (trailing remainder appended if needed).
    """
    if num_ops <= 0:
        return []
    if chunking == "none":
        return [(0, num_ops)]
    if chunking == "auto":
        if num_ops < 12:
            return [(0, num_ops)]
        sizes: list[int] = []
        cur = 4
        rem = num_ops
        while rem > 0:
            take = min(cur, rem)
            sizes.append(take)
            rem -= take
            cur *= 2
    else:
        sizes = [int(x) for x in chunking]
        if not sizes or any(x <= 0 for x in sizes):
            raise ValueError(f"chunking sizes must be positive ints, got {chunking!r}")

    spans: list[tuple[int, int]] = []
    pos = 0
    for sz in sizes:
        if pos >= num_ops:
            break
        end = min(num_ops, pos + sz)
        spans.append((pos, end))
        pos = end
    if pos < num_ops:
        spans.append((pos, num_ops))
    return spans


# ------------------------------------------------------------------------------------------- Recorded Operations

@dataclass
class _SlotAlloc:
    slot_id: int
    name: str
    shape: tuple[SymInt, ...]
    strides: tuple[SymInt, ...]
    dtype: Any
    size_bytes: SymInt
    probe: Tensor
    first_op: int = 10**9
    last_op: int = -1
    is_output: bool = False


@dataclass
class _RecordedOp:
    op_index: int
    tier: str  # "tier1_kernel" | "tier1_copy" | "tier1_fill" | "tier1_memcpy_batch" | "tier2_compiled" | "tier3_opaque"
    name: str
    capture_fn: Callable[[], None]
    patch_builder: Callable[[int, SymExprCompiler], list[dict[str, Any]]]
    used_slots: list[int] = field(default_factory=list)
    tma_sites: int = 0
    local_dispatch_count: int = 0
    summary: str = ""


class GraphTrace:
    """Recording builder handed to user functions during ``ParameterizedGraph`` capture."""

    def __init__(
        self,
        trace_ctx: SymTraceContext,
        inputs: list[SymTensor],
        scalar_f32_map: dict[int, float],
    ) -> None:
        self.ctx = trace_ctx
        self.inputs = inputs
        self._scalar_f32_map = scalar_f32_map
        self.slots: list[_SlotAlloc] = []
        self.ops: list[_RecordedOp] = []
        self._keep_objects: list[Any] = []
        self._tma_total: int = 0
        self._local_dispatch_total: int = 0

    @property
    def guards(self) -> list[SymGuard]:
        return self.ctx.guards

    def guard_int(self, sym: int | SymInt, *, reason: str = "explicit_specialize") -> int:
        return self.ctx.guard_int(sym, reason=reason)

    def guard_divisible(self, sym: int | SymInt, divisor: int, *, reason: str = "divisibility") -> None:
        self.ctx.guard_divisible(sym, divisor, reason=reason)

    def guard_ptr_aligned(self, t: SymTensor, align_bytes: int, *, reason: str = "alignment") -> None:
        self.ctx.guard_ptr_aligned(t.sym_ptr, align_bytes, reason=reason)

    def local_dispatch(self, name: str):
        return self.ctx.local_dispatch(name)

    def _touch_slot(self, t: Any, op_idx: int) -> None:
        if isinstance(t, SymTensor) and t.slot_id is not None:
            sl = self.slots[t.slot_id]
            sl.first_op = min(sl.first_op, op_idx)
            sl.last_op = max(sl.last_op, op_idx)

    def alloc(self, shape: Sequence[int | SymInt], dtype: Any, *, name: str = "") -> SymTensor:
        """Allocate a symbolic intermediate/output CUDA buffer (zero host Tensor overhead at replay)."""
        sym_shape = tuple(_as_sym_int(s) for s in shape)
        sym_strides: list[SymInt] = []
        acc = SymInt.const(1)
        for s in reversed(sym_shape):
            sym_strides.append(acc)
            acc = acc * s
        sym_strides.reverse()
        size_bytes = acc * int(dtype.itemsize)
        concrete_shape = tuple(s.hint for s in sym_shape)
        probe = empty(concrete_shape, dtype=dtype, device="cuda")
        slot_id = len(self.slots)
        sname = name or f"slot_{slot_id}"
        self.slots.append(
            _SlotAlloc(
                slot_id=slot_id,
                name=sname,
                shape=sym_shape,
                strides=tuple(sym_strides),
                dtype=dtype,
                size_bytes=size_bytes,
                probe=probe,
            )
        )
        ptr = SymPtr(
            base_kind="slot",
            index=slot_id,
            offset_bytes=SymInt.const(0),
            probe_ptr=int(probe.data_ptr()),
            alignment=256,
            address_pinned=False,
            name=sname,
        )
        return SymTensor(ptr, sym_shape, tuple(sym_strides), dtype, probe=probe, slot_id=slot_id, name=sname)

    # ------------------------------------------------------------------ Tier 1: NativeKernel
    def launch(
        self,
        kernel: NativeKernel,
        *,
        grid: tuple[int | SymInt, int | SymInt, int | SymInt],
        block: tuple[int | SymInt, int | SymInt, int | SymInt],
        args: Sequence[Any],
        smem: int | SymInt = 0,
        pdl: bool = False,
        local_dispatch: Sequence[tuple[Sequence[SymGuard], NativeKernel]] | None = None,
    ) -> None:
        """Record a Tier-1 ``NativeKernel`` launch directly with symbolic grid/block/smem/args."""
        op_idx = len(self.ops)
        g_sym = tuple(_as_sym_int(x) for x in grid)
        b_sym = tuple(_as_sym_int(x) for x in block)
        smem_sym = _as_sym_int(smem)

        concrete_args: list[Any] = []
        # Each entry: (param_idx, patch_kind, SymInt_or_f32_idx)
        sym_arg_patches: list[tuple[int, str, Any]] = []
        used_slots: list[int] = []

        for p_idx, a in enumerate(args):
            if isinstance(a, tuple) and len(a) == 2 and isinstance(a[0], str):
                kind, val = a
                if isinstance(val, SymTensor):
                    self._touch_slot(val, op_idx)
                    if val.slot_id is not None:
                        used_slots.append(val.slot_id)
                    concrete_args.append(("u64", val.probe))
                    if not val.address_pinned:
                        sym_arg_patches.append((p_idx, "u64", val.sym_ptr.expr))
                elif isinstance(val, SymInt):
                    if kind == "i32":
                        self.ctx.guard_int32(val, reason=f"{kernel.name}.arg{p_idx}")
                    concrete_args.append((kind, val.hint))
                    if not val.is_const:
                        sym_arg_patches.append((p_idx, kind, val))
                else:
                    if isinstance(val, Tensor):
                        self._keep_objects.append(val)
                    concrete_args.append((kind, val))
            elif isinstance(a, SymTensor):
                self._touch_slot(a, op_idx)
                if a.slot_id is not None:
                    used_slots.append(a.slot_id)
                concrete_args.append(("u64", a.probe))
                if not a.address_pinned:
                    sym_arg_patches.append((p_idx, "u64", a.sym_ptr.expr))
            elif isinstance(a, SymInt):
                self.ctx.guard_int32(a, reason=f"{kernel.name}.arg{p_idx}")
                concrete_args.append(("i32", a.hint))
                if not a.is_const:
                    sym_arg_patches.append((p_idx, "i32", a))
            elif isinstance(a, SymFloat):
                concrete_args.append(("f32", a.hint))
                sym_arg_patches.append((p_idx, "f32", a.index))
            elif isinstance(a, Tensor):
                self._keep_objects.append(a)
                concrete_args.append(("u64", a))
            else:
                concrete_args.append(a)

        g_hint = (g_sym[0].hint, g_sym[1].hint, g_sym[2].hint)
        b_hint = (b_sym[0].hint, b_sym[1].hint, b_sym[2].hint)
        sm_hint = smem_sym.hint
        local_list = list(local_dispatch or ())
        if local_list:
            self._local_dispatch_total += len(local_list)
        self._keep_objects.append(kernel)
        for _lg, alt_k in local_list:
            self._keep_objects.append(alt_k)

        def _capture() -> None:
            kernel.launch(g_hint, b_hint, concrete_args, smem=sm_hint, pdl=pdl)

        def _build_patch(node_start: int, compiler: SymExprCompiler) -> list[dict[str, Any]]:
            g_refs = [None if x.is_const else compiler.emit_phase_b(x) for x in g_sym]
            b_refs = [None if x.is_const else compiler.emit_phase_b(x) for x in b_sym]
            sm_ref = None if smem_sym.is_const else compiler.emit_phase_b(smem_sym)
            f_refs = [
                (kind, p_idx, 0, expr if kind == "f32" else compiler.emit_phase_b(expr))
                for p_idx, kind, expr in sym_arg_patches
            ]
            lv_compiled = [
                ([compiler.compile_guard(g) for g in lg], int(alt_k.func))
                for lg, alt_k in local_list
            ]
            return [
                {
                    "kind": "kernel",
                    "node_index": node_start,
                    "_grid_refs": g_refs,
                    "_block_refs": b_refs,
                    "_smem_ref": sm_ref,
                    "_field_refs": f_refs,
                    "local_variants": lv_compiled,
                }
            ]

        self.ops.append(
            _RecordedOp(
                op_index=op_idx,
                tier="tier1_kernel",
                name=kernel.name,
                capture_fn=_capture,
                patch_builder=_build_patch,
                used_slots=used_slots,
                local_dispatch_count=len(local_list),
                summary=(
                    f"grid=({g_sym[0].format_expr()}, {g_sym[1].format_expr()}, {g_sym[2].format_expr()}) "
                    f"patched_args={len(sym_arg_patches)}"
                    + (f" local_variants={len(local_list)}" if local_list else "")
                ),
            )
        )

    # ------------------------------------------------------------------ Tier 1: Copy / Fill / CUDA 13.5 Batch Copy
    def copy(self, dst: SymTensor, src: SymTensor, nbytes: int | SymInt | None = None) -> None:
        """Record a symbolic 1D device-to-device copy node."""
        op_idx = len(self.ops)
        self._touch_slot(dst, op_idx)
        self._touch_slot(src, op_idx)
        nb_sym = _as_sym_int(nbytes) if nbytes is not None else dst.nbytes()
        nb_hint = nb_sym.hint

        def _capture() -> None:
            _native.memcpy(int(dst.probe.data_ptr()), int(src.probe.data_ptr()), nb_hint, False)

        def _build_patch(node_start: int, compiler: SymExprCompiler) -> list[dict[str, Any]]:
            return [
                {
                    "kind": "memcpy_1d",
                    "node_index": node_start,
                    "_dst_ref": compiler.emit_phase_b(dst.sym_ptr.expr),
                    "_src_ref": compiler.emit_phase_b(src.sym_ptr.expr),
                    "_nbytes_ref": compiler.emit_phase_b(nb_sym),
                }
            ]

        self.ops.append(
            _RecordedOp(
                op_index=op_idx,
                tier="tier1_copy",
                name="memcpy_1d",
                capture_fn=_capture,
                patch_builder=_build_patch,
                used_slots=[s for s in (dst.slot_id, src.slot_id) if s is not None],
                summary=f"nbytes={nb_sym.format_expr()}",
            )
        )

    def fill(self, dst: SymTensor, value: int | float, count: int | SymInt | None = None) -> None:
        """Record a symbolic 1D device memset node."""
        op_idx = len(self.ops)
        self._touch_slot(dst, op_idx)
        cnt_sym = _as_sym_int(count) if count is not None else dst.numel()
        bits = _bits(value, dst.dtype)
        elem_size = int(dst.dtype.itemsize)
        cnt_hint = cnt_sym.hint

        def _capture() -> None:
            _native.memset(int(dst.probe.data_ptr()), int(bits), elem_size, cnt_hint)

        def _build_patch(node_start: int, compiler: SymExprCompiler) -> list[dict[str, Any]]:
            return [
                {
                    "kind": "memset_1d",
                    "node_index": node_start,
                    "_dst_ref": compiler.emit_phase_b(dst.sym_ptr.expr),
                    "value": int(bits),
                    "elem_size": elem_size,
                    "_width_ref": compiler.emit_phase_b(cnt_sym),
                }
            ]

        self.ops.append(
            _RecordedOp(
                op_index=op_idx,
                tier="tier1_fill",
                name="memset_1d",
                capture_fn=_capture,
                patch_builder=_build_patch,
                used_slots=[s for s in (dst.slot_id,) if s is not None],
                summary=f"value={value!r} width={cnt_sym.format_expr()}",
            )
        )

    def memcpy_batch(
        self,
        dsts: Sequence[SymTensor],
        srcs: Sequence[SymTensor],
        sizes: Sequence[int | SymInt],
    ) -> None:
        """Record a CUDA 13.5 Batched 1D Copy Node (``CU_GRAPH_NODE_TYPE_MEMCPY_BATCH = 14``).

        Individual copy sizes can dynamically evaluate to ``0`` at replay to disable copies without
        altering graph topology.
        """
        if not (len(dsts) == len(srcs) == len(sizes)) or not dsts:
            raise ValueError("memcpy_batch requires non-empty equal-length (dsts, srcs, sizes)")
        op_idx = len(self.ops)
        sz_syms = [_as_sym_int(x) for x in sizes]
        used: list[int] = []
        for d, s in zip(dsts, srcs, strict=True):
            self._touch_slot(d, op_idx)
            self._touch_slot(s, op_idx)
            if d.slot_id is not None:
                used.append(d.slot_id)
            if s.slot_id is not None:
                used.append(s.slot_id)
        d_probes = [d.probe for d in dsts]
        s_probes = [s.probe for s in srcs]
        sz_hints = [x.hint for x in sz_syms]

        def _capture() -> None:
            cuda.memcpy_batch(d_probes, s_probes, sz_hints)

        def _build_patch(node_start: int, compiler: SymExprCompiler) -> list[dict[str, Any]]:
            return [
                {
                    "kind": "memcpy_batch",
                    "node_index": node_start,
                    "_dst_refs": [compiler.emit_phase_b(d.sym_ptr.expr) for d in dsts],
                    "_src_refs": [compiler.emit_phase_b(s.sym_ptr.expr) for s in srcs],
                    "_size_refs": [compiler.emit_phase_b(sz) for sz in sz_syms],
                }
            ]

        self.ops.append(
            _RecordedOp(
                op_index=op_idx,
                tier="tier1_memcpy_batch",
                name=f"memcpy_batch[{len(dsts)}]",
                capture_fn=_capture,
                patch_builder=_build_patch,
                used_slots=used,
                summary=f"count={len(dsts)} sizes=[{', '.join(x.format_expr() for x in sz_syms)}]",
            )
        )

    # ------------------------------------------------------------------ Tier 2: Sleek @kernel / CompiledKernel / JIT
    def call_kernel(self, kernel: Any, **kwargs: Any) -> None:
        """Record a Tier-2 JIT kernel (Sleek ``CompiledKernel`` / CuTe-DSL or registered external JIT).

        Automatically extracts alignment & divisibility guards from ``kernel.manifest``, runs verified
        dual-capture parameter introspection (including 128-byte TMA ``CUtensorMap`` via
        ``cuTensorMapReplaceAddress``), and refuses any unattributed byte diffs loudly.
        """
        for pred, handler in _EXTERNAL_PARAMETERIZERS:
            if pred(kernel):
                handler(self, kernel, **kwargs)
                return

        manifest = getattr(kernel, "manifest", None)
        if manifest is None:
            raise ParameterizationError(
                f"call_kernel expects a Sleek CompiledKernel or registered JIT kernel, got {type(kernel).__name__}"
            )

        # 1. Emit manifest alignment & extent divisibility guards automatically
        arg_specs = {a["name"]: a for a in manifest.get("arguments", ())}
        dim_map: dict[str, SymInt] = {}
        sym_tensors: dict[str, SymTensor] = {}
        concrete_scalars: dict[str, Any] = {}
        for nm, val in kwargs.items():
            if isinstance(val, SymTensor):
                sym_tensors[nm] = val
                spec = arg_specs.get(nm, {})
                req_align = max(int(spec.get("align", 16)), 16)
                self.ctx.guard_ptr_aligned(val.sym_ptr, req_align, reason=f"{kernel.name}.{nm}")
                spec_dims = spec.get("dims", ())
                for d_name, d_sym in zip(spec_dims, val.shape, strict=False):
                    if isinstance(d_name, str):
                        dim_map.setdefault(d_name, d_sym)
            elif isinstance(val, SymInt):
                concrete_scalars[nm] = self.ctx.guard_int(val, reason=f"{kernel.name}.{nm}")
            elif isinstance(val, SymFloat):
                concrete_scalars[nm] = float(val.hint)
            elif isinstance(val, Tensor):
                self._keep_objects.append(val)

        for ext in manifest.get("extents", ()):
            d_name = ext.get("dim")
            if d_name in dim_map:
                if "equal" in ext:
                    self.ctx.guard_int(dim_map[d_name], reason=f"{kernel.name}.equal({d_name})")
                elif int(ext.get("multiple", 1)) > 1:
                    self.ctx.guard_divisible(
                        dim_map[d_name],
                        int(ext["multiple"]),
                        reason=f"{kernel.name}.multiple({d_name})",
                    )

        # Specialize non-constant dims for CuTe-DSL C-export kernels whose internal grid/TMA shape is baked
        # on host side inside `libcute_dsl_runtime.so` (pointer parameterization remains 100% dynamic!).
        for nm, st in sym_tensors.items():
            for d_idx, d_sym in enumerate(st.shape):
                if not d_sym.is_const:
                    self.ctx.guard_int(d_sym, reason=f"{kernel.name}.{nm}.shape[{d_idx}]")
            for s_idx, s_sym in enumerate(st.stride()):
                if not s_sym.is_const:
                    self.ctx.guard_int(s_sym, reason=f"{kernel.name}.{nm}.stride[{s_idx}]")

        # Capture with dual-probe verification (detecting both raw u64 pointers & 128B CUtensorMap TMA!)
        tensor_names = list(sym_tensors.keys())
        tensor_list = [sym_tensors[nm] for nm in tensor_names]

        def _invoke(bound_tensors: list[Tensor]) -> None:
            call_kw = dict(kwargs)
            call_kw.update(concrete_scalars)
            for nm, t in zip(tensor_names, bound_tensors, strict=True):
                call_kw[nm] = t
            kernel(**call_kw)

        self._keep_objects.append(kernel)
        self._record_dual_capture_op(
            tier="tier2_compiled",
            name=str(getattr(kernel, "name", "compiled_kernel")),
            invoke_fn=_invoke,
            sym_tensors=tensor_list,
        )

    def call_attention(
        self,
        compiled_attn: Any,
        q: SymTensor,
        k: SymTensor,
        v: SymTensor,
        *,
        out: SymTensor | None = None,
        lse: SymTensor | None = None,
        score_bias: SymTensor | Tensor | None = None,
        key_mask: SymTensor | Tensor | None = None,
        head_bias: SymTensor | Tensor | None = None,
        doc_id: SymTensor | Tensor | None = None,
        block_mask: Any = None,
        scale: float | None = None,
        window: int = 0,
        q_offset: int = 0,
        return_lse: bool = False,
    ) -> SymTensor | tuple[SymTensor, SymTensor]:
        """Record a Tier-2 ``CompiledAttention`` call (e.g. ``sleek.attention`` / Triangle Attention).

        Zero-copy pointer-parameterizes ``q, k, v, out[, lse, score_bias, key_mask, head_bias, doc_id]``
        (including 128-byte TMA ``CUtensorMap`` descriptors via ``cuTensorMapReplaceAddress``) while
        backing intermediate outputs inside the symbolic ``liveness_arena``.
        """
        fwd_kernel = getattr(compiled_attn, "fwd_kernel", None)
        if fwd_kernel is None or getattr(fwd_kernel, "manifest", None) is None:
            raise ParameterizationError(
                f"call_attention expects a sleek CompiledAttention, got {type(compiled_attn).__name__}"
            )
        if not (isinstance(q, SymTensor) and isinstance(k, SymTensor) and isinstance(v, SymTensor)):
            raise ParameterizationError("call_attention expects SymTensor inputs for q, k, v")

        from .._dtype import float32 as _f32

        attn_name = str(getattr(compiled_attn, "name", "compiled_attention"))
        out_t = out if out is not None else self.alloc(q.shape, q.dtype, name=f"{attn_name}_out")
        lse_t: SymTensor | None = lse
        if lse_t is None:
            lse_shape = q.shape[:-1]
            lse_t = self.alloc(lse_shape, _f32, name=f"{attn_name}_lse")

        dyn_slots: list[tuple[str, SymTensor]] = [
            ("q", q),
            ("k", k),
            ("v", v),
            ("out", out_t),
            ("lse", lse_t),
        ]
        static_kw: dict[str, Any] = {}
        for kw_name, val in (
            ("score_bias", score_bias),
            ("key_mask", key_mask),
            ("head_bias", head_bias),
            ("doc_id", doc_id),
        ):
            if isinstance(val, SymTensor):
                dyn_slots.append((kw_name, val))
            elif val is not None:
                if isinstance(val, Tensor):
                    self._keep_objects.append(val)
                static_kw[kw_name] = val

        for nm, st in dyn_slots:
            req_al = 16 if nm in ("q", "k", "v", "out") else 4
            self.ctx.guard_ptr_aligned(st.sym_ptr, req_al, reason=f"{attn_name}.{nm}")
            for d_idx, d_sym in enumerate(st.shape):
                if not d_sym.is_const:
                    self.ctx.guard_int(d_sym, reason=f"{attn_name}.{nm}.shape[{d_idx}]")
            for s_idx, s_sym in enumerate(st.stride()):
                if not s_sym.is_const:
                    self.ctx.guard_int(s_sym, reason=f"{attn_name}.{nm}.stride[{s_idx}]")

        if block_mask is not None:
            self._keep_objects.append(block_mask)
        self._keep_objects.append(compiled_attn)

        slot_names = [nm for nm, _ in dyn_slots]
        slot_syms = [st for _, st in dyn_slots]
        eff_window = int(self.ctx.guard_int(window, reason=f"{attn_name}.window")) if isinstance(window, SymInt) else int(window)
        eff_qoff = int(self.ctx.guard_int(q_offset, reason=f"{attn_name}.q_offset")) if isinstance(q_offset, SymInt) else int(q_offset)
        eff_scale = float(scale.hint) if isinstance(scale, SymFloat) else scale

        def _invoke(bound_tensors: list[Tensor]) -> None:
            bmap = dict(zip(slot_names, bound_tensors, strict=True))
            kw: dict[str, Any] = dict(static_kw)
            for opt_nm in ("score_bias", "key_mask", "head_bias", "doc_id"):
                if opt_nm in bmap:
                    kw[opt_nm] = bmap[opt_nm]
            if block_mask is not None:
                kw["block_mask"] = block_mask
            if eff_scale is not None:
                kw["scale"] = eff_scale
            compiled_attn(
                bmap["q"],
                bmap["k"],
                bmap["v"],
                out=bmap["out"],
                lse=bmap["lse"],
                window=eff_window,
                q_offset=eff_qoff,
                return_lse=True,
                **kw,
            )

        self._record_dual_capture_op(
            tier="tier2_attention",
            name=attn_name,
            invoke_fn=_invoke,
            sym_tensors=slot_syms,
        )
        return (out_t, lse_t) if return_lse else out_t

    # ------------------------------------------------------------------ Tier 3: Opaque Library Fallback
    def opaque_call(
        self,
        fn: Callable[..., Any],
        *,
        inputs: Sequence[SymTensor],
        outputs: Sequence[SymTensor],
        name: str = "opaque_library",
    ) -> None:
        """Opt-in Tier-3 closed-source fallback (cuBLAS, cuDNN, FlashInfer) via dual-capture byte-diffing.

        Specializes guards on ``(sizes, strides, alignment)``, excludes ``address_pinned=True`` buffers,
        captures twice with disjoint probe allocations, verifies every changed byte in Rust, and raises
        ``ParameterizationError`` if any unexplained byte differs.
        """
        all_tensors = list(inputs) + list(outputs)
        for idx, t in enumerate(all_tensors):
            self.ctx.guard_ptr_aligned(t.sym_ptr, self.ctx.alignment_bytes, reason=f"{name}.arg{idx}")
            for d_idx, d in enumerate(t.shape):
                if not d.is_const:
                    self.ctx.guard_int(d, reason=f"{name}.arg{idx}.shape[{d_idx}]")
            for s_idx, s in enumerate(t.stride()):
                if not s.is_const:
                    self.ctx.guard_int(s, reason=f"{name}.arg{idx}.stride[{s_idx}]")

        n_in = len(inputs)

        def _invoke(bound: list[Tensor]) -> None:
            fn(bound[:n_in], bound[n_in:])

        self._keep_objects.append(fn)
        self._record_dual_capture_op(
            tier="tier3_opaque",
            name=str(name),
            invoke_fn=_invoke,
            sym_tensors=all_tensors,
        )

    def _record_dual_capture_op(
        self,
        *,
        tier: str,
        name: str,
        invoke_fn: Callable[[list[Tensor]], None],
        sym_tensors: list[SymTensor],
    ) -> None:
        op_idx = len(self.ops)
        used_slots: list[int] = []
        for t in sym_tensors:
            self._touch_slot(t, op_idx)
            if t.slot_id is not None:
                used_slots.append(t.slot_id)
            if t.address_pinned:
                self.ctx.guard_pinned_ptr(t.sym_ptr, reason=f"{name}.StaticAddress")

        probes_a = [t.probe for t in sym_tensors]
        # Allocate disjoint probe B buffers ONLY for non-pinned tensors; pinned buffers stay fixed!
        probes_b: list[Tensor] = []
        probe_pairs: list[tuple[int, int]] = []
        pair_to_sym: list[SymTensor] = []
        for t in sym_tensors:
            if t.address_pinned:
                probes_b.append(t.probe)
            else:
                alt = empty(t.concrete_shape(), dtype=t.dtype, device="cuda")
                probes_b.append(alt)
                probe_pairs.append((int(t.probe.data_ptr()), int(alt.data_ptr())))
                pair_to_sym.append(t)

        # Warmup + paired dual-capture probes (A1, B1, A2, B2) on a dedicated side stream.
        # Comparing A2 vs B2 with same-pointer controls (A1, B1) empirically isolates uninitialized
        # C/LLVM struct tail padding or reserved CUtensorMap bytes [64..128] while still failing loud
        # on ANY deterministic unexplained byte diff.
        cap_s = cuda.Stream()
        with cuda.stream(cap_s):
            invoke_fn(probes_a)
            invoke_fn(probes_b)
        cap_s.synchronize()

        g_a1 = cuda.CUDAGraph()
        with cuda.graph(g_a1, stream=cap_s):
            invoke_fn(probes_a)
        g_b1 = cuda.CUDAGraph()
        with cuda.graph(g_b1, stream=cap_s):
            invoke_fn(probes_b)
        g_a2 = cuda.CUDAGraph()
        with cuda.graph(g_a2, stream=cap_s):
            invoke_fn(probes_a)
        g_b2 = cuda.CUDAGraph()
        with cuda.graph(g_b2, stream=cap_s):
            invoke_fn(probes_b)

        try:
            diff_nodes = _native.dual_capture_diff(
                g_a2._g,
                g_b2._g,
                probe_pairs,
                ctrl_a=g_a1._g,
                ctrl_b=g_b1._g,
            )
        except Exception as exc:
            raise ParameterizationError(f"{name}: dual-capture verification failed: {exc}") from exc

        tma_cnt = sum(
            1
            for dn in diff_nodes
            if dn["type"] == "kernel"
            for p in dn.get("patches", ())
            if p[0] == "tma_addr"
        )
        ptr_cnt = sum(
            1
            for dn in diff_nodes
            if dn["type"] == "kernel"
            for p in dn.get("patches", ())
            if p[0] == "ptr_u64"
        )
        self._tma_total += tma_cnt

        def _capture() -> None:
            invoke_fn(probes_a)

        def _build_patch(node_start: int, compiler: SymExprCompiler) -> list[dict[str, Any]]:
            specs: list[dict[str, Any]] = []
            for dn in diff_nodes:
                n_idx = node_start + int(dn["node_index"])
                ty = dn["type"]
                if ty == "kernel":
                    f_refs = []
                    for p_kind, param_idx, byte_off, probe_i in dn.get("patches", ()):
                        sym_t = pair_to_sym[int(probe_i)]
                        rk = "tma_addr" if p_kind == "tma_addr" else "u64"
                        f_refs.append((rk, int(param_idx), int(byte_off), compiler.emit_phase_b(sym_t.sym_ptr.expr)))
                    if f_refs:
                        specs.append(
                            {
                                "kind": "kernel",
                                "node_index": n_idx,
                                "_grid_refs": [None, None, None],
                                "_block_refs": [None, None, None],
                                "_smem_ref": None,
                                "_field_refs": f_refs,
                                "local_variants": [],
                            }
                        )
                elif ty == "memcpy":
                    dp = dn.get("dst_probe")
                    sp = dn.get("src_probe")
                    if dp is not None or sp is not None:
                        if not dn.get("is_1d_device"):
                            raise ParameterizationError(
                                f"{name}: dual-capture memcpy node {n_idx} is not a 1D device-to-device copy "
                                "and cannot be safely pointer-patched"
                            )
                        dst_e = (
                            pair_to_sym[int(dp)].sym_ptr.expr
                            if dp is not None
                            else SymInt.const(int(dn["dst_ptr"]))
                        )
                        src_e = (
                            pair_to_sym[int(sp)].sym_ptr.expr
                            if sp is not None
                            else SymInt.const(int(dn["src_ptr"]))
                        )
                        specs.append(
                            {
                                "kind": "memcpy_1d",
                                "node_index": n_idx,
                                "_dst_ref": compiler.emit_phase_b(dst_e),
                                "_src_ref": compiler.emit_phase_b(src_e),
                                "_nbytes_ref": compiler.emit_phase_b(SymInt.const(int(dn["width_bytes"]))),
                            }
                        )
                elif ty == "memcpy_batch":
                    dps = dn.get("dst_probes", ())
                    sps = dn.get("src_probes", ())
                    if any(x is not None for x in dps) or any(x is not None for x in sps):
                        d_ptrs = dn["dst_ptrs"]
                        s_ptrs = dn["src_ptrs"]
                        sizes = dn["sizes"]
                        specs.append(
                            {
                                "kind": "memcpy_batch",
                                "node_index": n_idx,
                                "_dst_refs": [
                                    compiler.emit_phase_b(
                                        pair_to_sym[int(dp)].sym_ptr.expr
                                        if dp is not None
                                        else SymInt.const(int(d_ptrs[k]))
                                    )
                                    for k, dp in enumerate(dps)
                                ],
                                "_src_refs": [
                                    compiler.emit_phase_b(
                                        pair_to_sym[int(sp)].sym_ptr.expr
                                        if sp is not None
                                        else SymInt.const(int(s_ptrs[k]))
                                    )
                                    for k, sp in enumerate(sps)
                                ],
                                "_size_refs": [
                                    compiler.emit_phase_b(SymInt.const(int(sz)))
                                    for sz in sizes
                                ],
                            }
                        )
                elif ty == "memset" and dn.get("dst_probe") is not None:
                    sym_t = pair_to_sym[int(dn["dst_probe"])]
                    specs.append(
                        {
                            "kind": "memset_1d",
                            "node_index": n_idx,
                            "_dst_ref": compiler.emit_phase_b(sym_t.sym_ptr.expr),
                            "value": int(dn["value"]),
                            "elem_size": int(dn["elem_size"]),
                            "_width_ref": compiler.emit_phase_b(SymInt.const(int(dn["width"]))),
                        }
                    )
            return specs

        self.ops.append(
            _RecordedOp(
                op_index=op_idx,
                tier=tier,
                name=name,
                capture_fn=_capture,
                patch_builder=_build_patch,
                used_slots=used_slots,
                tma_sites=tma_cnt,
                summary=f"nodes={len(diff_nodes)} ptr_patches={ptr_cnt} tma_patches={tma_cnt}",
            )
        )


# ------------------------------------------------------------------------------------------- Compiled Variant

@dataclass
class _OutputDesc:
    slot_id: int
    dtype: Any
    shape_eval: Callable[[list[int], list[int], list[int]], tuple[int, ...]]
    stride_eval: Callable[[list[int], list[int], list[int]], tuple[int, ...]]
    shape_exprs: tuple[str, ...]


def _make_sym_eval(sym: SymInt) -> Callable[[list[int], list[int], list[int]], int]:
    """Compile a Phase-A ``SymInt`` into a tiny fast Python evaluator for post-launch output wrapping."""
    from .sym import (
        OP_CONST,
        OP_INPUT_DIM,
        OP_INPUT_SCALAR_I64,
        OP_INPUT_STRIDE,
        _eval_binop,
    )

    op = sym.op
    if op == OP_CONST:
        c = sym.hint
        return lambda _d, _st, _sc, _c=c: _c
    if op == OP_INPUT_DIM:
        idx = int(sym.arg0)
        return lambda d, _st, _sc, _i=idx: d[_i]
    if op == OP_INPUT_STRIDE:
        idx = int(sym.arg0)
        return lambda _d, st, _sc, _i=idx: st[_i]
    if op == OP_INPUT_SCALAR_I64:
        idx = int(sym.arg0)
        return lambda _d, _st, sc, _i=idx: sc[_i]
    fa = _make_sym_eval(sym.arg0)
    fb = _make_sym_eval(sym.arg1)
    return lambda d, st, sc, _op=op, _fa=fa, _fb=fb: _eval_binop(_op, _fa(d, st, sc), _fb(d, st, sc))


@dataclass
class _CompiledVariant:
    variant_id: int
    executor: Any  # _native.NativePatchExecutor
    outputs: list[_OutputDesc]
    output_return_indices: list[int]
    return_single: bool
    guards: list[SymGuard]
    warnings: list[str]
    arena_layout: ArenaLayout
    chunk_spans: list[tuple[int, int]]
    op_summaries: list[dict[str, Any]]
    total_nodes: int
    tma_sites: int
    local_dispatch_sites: int
    pinned_inputs: list[int]


# ------------------------------------------------------------------------------------------- ParameterizedGraph


class ParameterizedGraph:
    """First-class Parameterized Dynamic-Shape CUDA Graph backed by Rust ``NativePatchExecutor``.

    Captures a single symbolic graph covering dynamic memory pointers AND dynamic shapes/grids,
    avoiding input copies, private-pool VRAM fragmentation, and static bucket padding.
    """

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        dynamic_dims: dict[int, Sequence[int]] | None = None,
        memory_mode: str = "liveness_arena",
        chunking: str | Sequence[int] = "auto",
        strict_trace: bool = True,
        alignment_bytes: int = 32,
        max_variants: int = 32,
        name: str = "",
    ) -> None:
        if memory_mode not in ("liveness_arena", "caching_allocator"):
            raise ValueError(
                f"memory_mode must be 'liveness_arena' or 'caching_allocator', got {memory_mode!r}"
            )
        self.fn = fn
        self.dynamic_dims = {int(k): tuple(int(d) for d in v) for k, v in (dynamic_dims or {}).items()}
        self.memory_mode = memory_mode
        self.chunking = chunking
        self.strict_trace = bool(strict_trace)
        self.alignment_bytes = int(alignment_bytes)
        self.max_variants = max(1, int(max_variants))
        self.name = name or getattr(fn, "__name__", "parameterized_graph")
        self._variants: OrderedDict[int, _CompiledVariant] = OrderedDict()
        self._next_vid: int = 0
        self._cache_hits: int = 0
        self._cache_misses: int = 0

    def _extract_runtime_inputs(
        self, args: tuple[Any, ...]
    ) -> tuple[list[int], list[int], list[int], list[int], list[float]]:
        dims: list[int] = []
        strides: list[int] = []
        ptrs: list[int] = []
        scalars_i64: list[int] = []
        scalars_f32: list[float] = []
        for a in args:
            if hasattr(a, "data_ptr") and hasattr(a, "shape"):
                ptrs.append(int(a.data_ptr()))
                for d in a.shape:
                    dims.append(int(d))
                for s in a.stride():
                    strides.append(int(s))
            elif isinstance(a, bool):
                scalars_i64.append(int(a))
            elif isinstance(a, int):
                scalars_i64.append(int(a))
            elif isinstance(a, float):
                scalars_f32.append(float(a))
            else:
                raise TypeError(f"Unsupported ParameterizedGraph input type: {type(a).__name__}")
        return dims, strides, ptrs, scalars_i64, scalars_f32

    def _trace_and_compile(self, args: tuple[Any, ...]) -> _CompiledVariant:
        trace_ctx = SymTraceContext(strict=self.strict_trace, alignment_bytes=self.alignment_bytes)
        sym_args: list[Any] = []
        sym_inputs: list[SymTensor] = []
        pinned_inputs: list[int] = []
        scalar_f32_map: dict[int, float] = {}

        dim_cursor = 0
        stride_cursor = 0
        ptr_cursor = 0
        si64_cursor = 0
        sf32_cursor = 0

        for arg_idx, a in enumerate(args):
            if hasattr(a, "data_ptr") and hasattr(a, "shape"):
                dyn_set = set(self.dynamic_dims.get(arg_idx, ()))
                is_pinned = bool(getattr(a, "address_pinned", False))
                if is_pinned:
                    pinned_inputs.append(ptr_cursor)
                t_dims: list[SymInt] = []
                for d_i, d_val in enumerate(a.shape):
                    if d_i in dyn_set:
                        t_dims.append(SymInt.input_dim(dim_cursor, int(d_val), name=f"arg{arg_idx}.dim{d_i}"))
                    else:
                        sym_d = SymInt.input_dim(dim_cursor, int(d_val), name=f"arg{arg_idx}.dim{d_i}")
                        trace_ctx.record_guard(
                            SymGuard(kind=GUARD_EQ, lhs=sym_d, rhs=SymInt.const(int(d_val)), reason="static_dim")
                        )
                        t_dims.append(SymInt.const(int(d_val)))
                    dim_cursor += 1
                t_strides: list[SymInt] = []
                for s_i, s_val in enumerate(a.stride()):
                    sym_s = SymInt.input_stride(stride_cursor, int(s_val), name=f"arg{arg_idx}.stride{s_i}")
                    if dyn_set:
                        t_strides.append(sym_s)
                    else:
                        trace_ctx.record_guard(
                            SymGuard(kind=GUARD_EQ, lhs=sym_s, rhs=SymInt.const(int(s_val)), reason="static_stride")
                        )
                        t_strides.append(SymInt.const(int(s_val)))
                    stride_cursor += 1

                p_val = int(a.data_ptr())
                sptr = SymPtr(
                    base_kind="input",
                    index=ptr_cursor,
                    offset_bytes=SymInt.const(0),
                    probe_ptr=p_val,
                    alignment=256 if (p_val % 256 == 0) else (32 if p_val % 32 == 0 else (16 if p_val % 16 == 0 else 1)),
                    address_pinned=is_pinned,
                    name=f"in{arg_idx}",
                )
                if is_pinned:
                    trace_ctx.guard_pinned_ptr(sptr, reason=f"arg{arg_idx}.StaticAddress")
                elif self.alignment_bytes > 1 and (p_val % self.alignment_bytes == 0):
                    trace_ctx.guard_ptr_aligned(sptr, self.alignment_bytes, reason=f"arg{arg_idx}.align")
                st = SymTensor(sptr, tuple(t_dims), tuple(t_strides), a.dtype, probe=a, name=f"arg{arg_idx}")
                sym_args.append(st)
                sym_inputs.append(st)
                ptr_cursor += 1
            elif isinstance(a, (int, bool)):
                s_val = int(a)
                sym_sc = SymInt.input_scalar(si64_cursor, s_val, name=f"scalar_i{arg_idx}")
                sym_args.append(sym_sc)
                si64_cursor += 1
            elif isinstance(a, float):
                scalar_f32_map[sf32_cursor] = float(a)
                sym_args.append(SymFloat(sf32_cursor, float(a), name=f"scalar_f{arg_idx}"))
                sf32_cursor += 1
            else:
                raise TypeError(f"Unsupported ParameterizedGraph input type: {type(a).__name__}")

        trace = GraphTrace(trace_ctx, sym_inputs, scalar_f32_map)
        with trace_ctx:
            raw_out = self.fn(trace, *sym_args)

        if isinstance(raw_out, SymTensor):
            out_syms = [raw_out]
            return_single = True
        elif isinstance(raw_out, (tuple, list)) and all(isinstance(x, SymTensor) for x in raw_out):
            out_syms = list(raw_out)
            return_single = False
        else:
            raise ParameterizationError(
                "ParameterizedGraph traced function must return a SymTensor or tuple/list of SymTensors"
            )

        for ot in out_syms:
            if ot.slot_id is None:
                raise ParameterizationError(
                    f"Output {ot.name!r} was not allocated via trace.alloc(...); allocate outputs explicitly"
                )
            trace.slots[ot.slot_id].is_output = True

        # Plan liveness arena over pure intermediates
        pure_interms = [
            (sl.slot_id, sl.size_bytes, sl.first_op, sl.last_op)
            for sl in trace.slots
            if not sl.is_output and sl.last_op >= sl.first_op
        ]
        arena_layout = plan_liveness_arena(pure_interms, align_bytes=512)
        use_arena = self.memory_mode == "liveness_arena"

        # Plan progressive chunks & capture each chunk into a CUDA Graph
        chunk_spans = plan_progressive_chunks(len(trace.ops), self.chunking)
        if not chunk_spans:
            raise ParameterizationError("ParameterizedGraph traced function recorded zero GPU operations")

        compiler = SymExprCompiler()
        compiled_guards = [compiler.compile_guard(g) for g in trace_ctx.guards]

        interm_arena_reg = compiler.emit_phase_a(arena_layout.total_bytes) if use_arena else None
        slot_specs_native: list[tuple[bool, int, int | None]] = []
        for sl in trace.slots:
            sz_reg = compiler.emit_phase_a(sl.size_bytes)
            off_reg = (
                compiler.emit_phase_a(arena_layout.slot_offsets[sl.slot_id])
                if (use_arena and not sl.is_output and sl.slot_id in arena_layout.slot_offsets)
                else None
            )
            slot_specs_native.append((sl.is_output, sz_reg, off_reg))

        # Warmup once on side stream before chunk capture
        cap_stream = cuda.Stream()
        with cuda.stream(cap_stream):
            for op in trace.ops:
                op.capture_fn()
        cap_stream.synchronize()

        chunk_graphs: list[cuda.CUDAGraph] = []
        chunk_raw_patches: list[list[dict[str, Any]]] = []
        total_nodes = 0

        for lo, hi in chunk_spans:
            g = cuda.CUDAGraph()
            raw_patches: list[dict[str, Any]] = []
            with cuda.graph(g, stream=cap_stream):
                for op in trace.ops[lo:hi]:
                    n_before = int(_native.capturing_node_count() or 0)
                    op.capture_fn()
                    raw_patches.extend(op.patch_builder(n_before, compiler))
            chunk_graphs.append(g)
            chunk_raw_patches.append(raw_patches)
            total_nodes += int(g.nodes)

        # Finalize flat Rust SymExprProgram and resolve all Phase-B register references
        sym_ops, split_idx = compiler.finalize()
        chunk_patch_specs: list[list[dict[str, Any]]] = []
        for raw_list in chunk_raw_patches:
            resolved_list: list[dict[str, Any]] = []
            for p in raw_list:
                k = p["kind"]
                if k == "kernel":
                    resolved_list.append(
                        {
                            "kind": "kernel",
                            "node_index": p["node_index"],
                            "grid_regs": [None if r is None else compiler.resolve(r) for r in p["_grid_refs"]],
                            "block_regs": [None if r is None else compiler.resolve(r) for r in p["_block_refs"]],
                            "smem_reg": None if p["_smem_ref"] is None else compiler.resolve(p["_smem_ref"]),
                            "fields": [
                                (fk, pi, bo, int(ref) if fk == "f32" else compiler.resolve(ref))
                                for fk, pi, bo, ref in p["_field_refs"]
                            ],
                            "local_variants": p["local_variants"],
                        }
                    )
                elif k == "memcpy_1d":
                    resolved_list.append(
                        {
                            "kind": "memcpy_1d",
                            "node_index": p["node_index"],
                            "dst_reg": compiler.resolve(p["_dst_ref"]),
                            "src_reg": compiler.resolve(p["_src_ref"]),
                            "nbytes_reg": compiler.resolve(p["_nbytes_ref"]),
                        }
                    )
                elif k == "memset_1d":
                    resolved_list.append(
                        {
                            "kind": "memset_1d",
                            "node_index": p["node_index"],
                            "dst_reg": compiler.resolve(p["_dst_ref"]),
                            "value": p["value"],
                            "elem_size": p["elem_size"],
                            "width_reg": compiler.resolve(p["_width_ref"]),
                        }
                    )
                elif k == "memcpy_batch":
                    resolved_list.append(
                        {
                            "kind": "memcpy_batch",
                            "node_index": p["node_index"],
                            "dst_regs": [compiler.resolve(r) for r in p["_dst_refs"]],
                            "src_regs": [compiler.resolve(r) for r in p["_src_refs"]],
                            "size_regs": [compiler.resolve(r) for r in p["_size_refs"]],
                        }
                    )
            chunk_patch_specs.append(resolved_list)

        keep_objs: list[Any] = list(trace._keep_objects)
        for st_in in trace.inputs:
            if st_in.address_pinned and st_in.probe is not None:
                keep_objs.append(st_in.probe)

        executor = _native.NativePatchExecutor(
            [g._g for g in chunk_graphs],
            chunk_patch_specs,
            sym_ops,
            split_idx,
            compiled_guards,
            slot_specs_native,
            use_arena,
            interm_arena_reg,
            keep_objs,
            True,
        )
        executor.upload(cap_stream._s)
        # Release all transient capture probe buffers immediately (zero pinned probe VRAM!)
        for sl in trace.slots:
            sl.probe = None  # type: ignore[assignment]

        # Build fast post-launch output descriptors (ordered to match Rust output_storages order,
        # plus `output_return_indices` to preserve exact caller return tuple order!)
        slot_to_out_sym = {ot.slot_id: ot for ot in out_syms}
        output_descs: list[_OutputDesc] = []
        slot_id_to_out_pos: dict[int, int] = {}
        for sl in trace.slots:
            if sl.is_output:
                ot = slot_to_out_sym[sl.slot_id]
                sh_fns = tuple(_make_sym_eval(s) for s in ot.shape)
                st_fns = tuple(_make_sym_eval(s) for s in ot.stride())
                slot_id_to_out_pos[sl.slot_id] = len(output_descs)
                output_descs.append(
                    _OutputDesc(
                        slot_id=sl.slot_id,
                        dtype=ot.dtype,
                        shape_eval=lambda d, st, sc, _fns=sh_fns: tuple(f(d, st, sc) for f in _fns),
                        stride_eval=lambda d, st, sc, _fns=st_fns: tuple(f(d, st, sc) for f in _fns),
                        shape_exprs=tuple(s.format_expr() for s in ot.shape),
                    )
                )
        output_return_indices = [slot_id_to_out_pos[ot.slot_id] for ot in out_syms]

        vid = self._next_vid
        self._next_vid += 1
        return _CompiledVariant(
            variant_id=vid,
            executor=executor,
            outputs=output_descs,
            output_return_indices=output_return_indices,
            return_single=return_single,
            guards=list(trace_ctx.guards),
            warnings=list(trace_ctx.warnings),
            arena_layout=arena_layout,
            chunk_spans=chunk_spans,
            op_summaries=[
                {"index": op.op_index, "tier": op.tier, "name": op.name, "summary": op.summary}
                for op in trace.ops
            ],
            total_nodes=total_nodes,
            tma_sites=trace._tma_total,
            local_dispatch_sites=trace._local_dispatch_total,
            pinned_inputs=pinned_inputs,
        )

    def __call__(self, *args: Any, stream: cuda.Stream | None = None) -> Any:
        dims, strides, ptrs, scalars_i64, scalars_f32 = self._extract_runtime_inputs(args)
        raw_stream = None if stream is None else stream._s

        # 1. Fast path: check cached variants in MRU order inside Rust
        matched_variant: _CompiledVariant | None = None
        out_storages = None
        for vid in reversed(list(self._variants.keys())):
            v = self._variants[vid]
            res = v.executor.execute(dims, strides, ptrs, scalars_i64, scalars_f32, raw_stream)
            if res is not None:
                matched_variant = v
                out_storages = res
                self._variants.move_to_end(vid)
                self._cache_hits += 1
                break

        # 2. Miss: trace & compile a new variant, cache it, and execute
        if matched_variant is None:
            self._cache_misses += 1
            v = self._trace_and_compile(args)
            self._variants[v.variant_id] = v
            while len(self._variants) > self.max_variants:
                self._variants.popitem(last=False)
            out_storages = v.executor.execute(dims, strides, ptrs, scalars_i64, scalars_f32, raw_stream)
            if out_storages is None:
                raise ParameterizationError("Newly traced ParameterizedGraph variant failed its own guards")
            matched_variant = v

        # 3. Post-launch Tensor wrapping (CPU object creation hidden behind GPU execution!)
        wrapped_by_pos: list[Tensor] = []
        for desc, storage in zip(matched_variant.outputs, out_storages, strict=True):
            sh = desc.shape_eval(dims, strides, scalars_i64)
            st = _contig_strides(sh)
            wrapped_by_pos.append(Tensor._from_storage(storage, sh, st, desc.dtype))
        ordered = [wrapped_by_pos[i] for i in matched_variant.output_return_indices]
        return ordered[0] if matched_variant.return_single else tuple(ordered)

    @property
    def num_variants(self) -> int:
        return len(self._variants)

    def to_dict(self) -> dict[str, Any]:
        variants_info = []
        for v in self._variants.values():
            st = dict(v.executor.stats())
            variants_info.append(
                {
                    "variant_id": v.variant_id,
                    "nodes": v.total_nodes,
                    "chunks": [list(sp) for sp in v.chunk_spans],
                    "guards": [g.describe() for g in v.guards],
                    "warnings": list(v.warnings),
                    "arena_naive_bytes": v.arena_layout.naive_hint_bytes,
                    "arena_packed_bytes": v.arena_layout.packed_hint_bytes,
                    "arena_saved_pct": round(v.arena_layout.saved_pct, 1),
                    "arena_colors": v.arena_layout.color_count,
                    "tma_sites": v.tma_sites,
                    "local_dispatch_sites": v.local_dispatch_sites,
                    "pinned_inputs": v.pinned_inputs,
                    "ops": v.op_summaries,
                    "stats": st,
                }
            )
        return {
            "name": self.name,
            "memory_mode": self.memory_mode,
            "chunking": self.chunking if isinstance(self.chunking, str) else list(self.chunking),
            "strict_trace": self.strict_trace,
            "alignment_bytes": self.alignment_bytes,
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "variants": variants_info,
        }

    def explain(self) -> str:
        d = self.to_dict()
        lines = [
            f"ParameterizedGraph({self.name!r}, variants={len(self._variants)}, "
            f"memory_mode={self.memory_mode!r}, chunking={self.chunking!r}, "
            f"hits={self._cache_hits}, misses={self._cache_misses})"
        ]
        if not self._variants:
            lines.append("  (not yet traced — call with concrete CUDA tensors to capture first variant)")
            return "\n".join(lines)
        for v in d["variants"]:
            st = v["stats"]
            lines.append(
                f"  variant #{v['variant_id']}: nodes={v['nodes']} chunks={len(v['chunks'])} "
                f"({v['chunks']}) patched={st['patched_nodes']} launches={st['launches']} "
                f"avg_patch={st['avg_patch_us']:.2f} us avg_launch={st['avg_launch_us']:.2f} us"
            )
            if v["arena_naive_bytes"] > 0:
                lines.append(
                    f"    liveness_arena: {v['arena_packed_bytes']} B packed vs {v['arena_naive_bytes']} B naive "
                    f"({v['arena_saved_pct']:.1f}% saved, {v['arena_colors']} colors)"
                )
            if v["tma_sites"] or v["local_dispatch_sites"] or v["pinned_inputs"]:
                lines.append(
                    f"    special: tma_patches={v['tma_sites']} local_dispatch={v['local_dispatch_sites']} "
                    f"pinned_static_inputs={v['pinned_inputs']}"
                )
            lines.append(f"    guards ({len(v['guards'])}):")
            for g in v["guards"]:
                lines.append(f"      - {g}")
            lines.append(f"    ops ({len(v['ops'])}):")
            for op in v["ops"]:
                lines.append(f"      [{op['index']}] {op['tier']}:{op['name']}  {op['summary']}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.explain()


__all__ = [
    "ArenaLayout",
    "GraphTrace",
    "NativeKernel",
    "ParameterizedGraph",
    "ParameterizationError",
    "UnsafeConcretizationError",
    "plan_liveness_arena",
    "plan_progressive_chunks",
    "register_kernel_parameterizer",
]
