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
from pathlib import Path
from typing import Any

from .. import _native, cuda
from .._cuda_trace import ChromeTraceBuilder
from .._tensor import Tensor, _bits, _contig_strides, empty
from ..ptx import NativeKernel, resolve_stream
from ._planners import ArenaLayout, plan_liveness_arena, plan_progressive_chunks
from .conditional import (
    CONDITIONAL_OVERHEAD_THRESHOLD_US,
    advise_conditional_body_latency,
    validate_conditional_graph_spec,
)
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
)

# ------------------------------------------------------------------------------------------- Tier 2 Extensible Registry

_EXTERNAL_PARAMETERIZERS: list[tuple[Callable[[Any], bool], Callable[..., Any]]] = []


def register_kernel_parameterizer(
    predicate: Callable[[Any], bool],
    handler: Callable[..., Any],
) -> None:
    """Register a Tier-2 JIT kernel parameterizer (e.g. Triton) without coupling core Sleek to that JIT."""
    _EXTERNAL_PARAMETERIZERS.append((predicate, handler))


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
    pdl_verified: bool | None = None
    pdl_reason: str = ""


def _strip_ptx_comments(text: str) -> str:
    import re

    no_block = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", no_block)


def verify_pdl_safe_ptx(ptx_text: str) -> tuple[bool, str]:
    """Statically verify that every kernel entry in ``ptx_text`` is PDL-safe via ``sleek_ptx``.

    Fail-closed contract:
      - Requires at least one ``.entry`` function in ``ptx_text``.
      - EVERY ``.entry`` function must be PDL-active, pass ``entry_wait_ok`` (SLK-PDL-001/002),
        and have zero ``SLK-PDL-003`` drain violations (never skips mixed inactive entries).
      - Any active helper ``.func`` must also have zero violations and zero drain violations.
    """
    import re

    if not isinstance(ptx_text, str) or not ptx_text.strip():
        return False, "empty PTX text"
    try:
        import sleek_ptx
        from sleek_ptx import fence_lint as _fl
    except Exception as exc:
        return False, f"sleek_ptx unavailable: {exc}"

    cleaned = _strip_ptx_comments(ptx_text)
    entry_names = re.findall(r"(?m)^\s*(?:\.visible\s+)?\.entry\s+([A-Za-z_$][\w$]*)\b", cleaned)
    if not entry_names:
        return False, "no .entry functions found in PTX text"

    rep = sleek_ptx.pdl_lint_text(ptx_text)
    verdict = rep.get("verdict")
    if verdict != "pass":
        viols = list(rep.get("violations") or ()) + list(rep.get("drain_violations") or ())
        if viols:
            first_v = viols[0]
            reason = (
                first_v.get("reason") or first_v.get("missing") or ""
                if isinstance(first_v, dict)
                else str(first_v)
            )
            detail = f" ({reason})" if reason else ""
        else:
            inactive = list(rep.get("inactive_entries") or ())
            detail = f" (inactive entries: {', '.join(str(x) for x in inactive)})" if inactive else ""
        return False, f"pdl_lint verdict={verdict!r}{detail}"
    if rep.get("entry_wait_ok") is not True:
        return False, "pdl_lint entry_wait_ok is not True"

    fn_map = dict(_fl.functions(ptx_text))
    entry_set = set(entry_names)
    for ename in entry_names:
        body = fn_map.get(ename)
        if body is None:
            return False, f"entry {ename!r} could not be parsed by sleek_ptx"
        ins = _fl.instructions(body)
        blocks, _bid, preds = _fl.blocks_of(ins)
        fn_pdl = _fl.lint_pdl(ins, blocks, preds)
        if not fn_pdl.get("active"):
            return False, f"entry {ename!r} is PDL-inactive (lacks griddepcontrol)"
        if fn_pdl.get("entry_wait_ok") is not True:
            viols = fn_pdl.get("violations") or ()
            detail = viols[0].get("missing", "SLK-PDL-001/002") if viols else "missing entry wait"
            return False, f"entry {ename!r}: {detail}"
        if fn_pdl.get("drain_violations"):
            return False, f"entry {ename!r}: {fn_pdl['drain_violations'][0].get('missing', 'SLK-PDL-003')}"

    for fn_name, body in fn_map.items():
        if fn_name in entry_set:
            continue
        ins = _fl.instructions(body)
        blocks, _bid, preds = _fl.blocks_of(ins)
        fn_pdl = _fl.lint_pdl(ins, blocks, preds)
        if not fn_pdl.get("active"):
            continue
        if fn_pdl.get("violations"):
            return False, f"function {fn_name!r}: {fn_pdl['violations'][0].get('missing', 'SLK-PDL-001/002')}"
        if fn_pdl.get("drain_violations"):
            return False, f"function {fn_name!r}: {fn_pdl['drain_violations'][0].get('missing', 'SLK-PDL-003')}"
    return True, "pdl_lint=pass (all entries active, entry_wait_ok, 0 drain violations)"


def _inspect_kernel_pdl_safety(kernel: Any, *, pdl_hint: bool | None = None) -> tuple[bool, str]:
    """Fail-closed static PDL safety check on a Tier-1/Tier-2 kernel object."""
    if pdl_hint is False:
        return False, "launched with pdl=False"
    # 1. Raw PTX text attribute (strongest evidence: run sleek_ptx directly)
    for attr in ("ptx", "ptx_src", "_ptx"):
        val = getattr(kernel, attr, None)
        if isinstance(val, str) and val.strip():
            return verify_pdl_safe_ptx(val)
    # 2. Structured lint dictionary attached by AOT / verification metadata (strict fail-closed).
    for container in (kernel, getattr(kernel, "manifest", None), getattr(kernel, "metadata", None)):
        if container is None:
            continue
        lint = container.get("lint") if isinstance(container, dict) else getattr(container, "lint", None)
        if isinstance(lint, dict) and "pdl_lint" in lint:
            verdict = lint.get("pdl_lint")
            if verdict != "pass":
                return False, f"lint.pdl_lint={verdict!r}"
            if lint.get("pdl_entry_wait_ok") is not True:
                return False, "lint missing pdl_entry_wait_ok=True"
            if lint.get("pdl_violations") or lint.get("violations"):
                return False, "lint reports PDL entry violations"
            if lint.get("inactive_entries"):
                return False, "lint reports PDL-inactive entries"
            has_drain_proof = (
                ("drain_violations" in lint and isinstance(lint["drain_violations"], (list, tuple)) and len(lint["drain_violations"]) == 0)
                or (lint.get("pdl_drain_ok") is True)
            )
            if not has_drain_proof:
                return False, "lint missing explicit SLK-PDL-003 drain-check proof"
            return True, "lint.pdl_lint=pass (entry_wait_ok=True, drain_ok)"
        pdl_flag = container.get("pdl_safe") if isinstance(container, dict) else getattr(container, "pdl_safe", None)
        if pdl_flag is False:
            return False, "pdl_safe=False"
    return False, f"no static PDL verification metadata on {type(kernel).__name__}"


def verify_pdl_safe_ops(ops: Sequence[Any]) -> tuple[bool, list[str]]:
    """Return ``(all_safe, reasons)`` for a sequence of recorded graph ops (fail-closed)."""
    if not ops:
        return False, ["empty op sequence"]
    reasons: list[str] = []
    for op in ops:
        tier = getattr(op, "tier", "unknown")
        name = getattr(op, "name", "op")
        verified = getattr(op, "pdl_verified", None)
        reason = getattr(op, "pdl_reason", "")
        if verified is True:
            continue
        if verified is False:
            reasons.append(f"{name} ({tier}): {reason or 'failed PDL verification'}")
        else:
            reasons.append(f"{name} ({tier}): unverified PDL safety")
    return (len(reasons) == 0), reasons


class GraphTrace:
    """Recording builder handed to user functions during ``ParameterizedGraph`` capture."""

    def __init__(
        self,
        trace_ctx: SymTraceContext,
        inputs: list[SymTensor],
        scalar_f32_map: dict[int, float],
        *,
        green_ctx: cuda.GreenContext | None = None,
    ) -> None:
        self.ctx = trace_ctx
        self.inputs = inputs
        self._scalar_f32_map = scalar_f32_map
        self.green_ctx = green_ctx
        self.slots: list[_SlotAlloc] = []
        self.ops: list[_RecordedOp] = []
        self._keep_objects: list[Any] = []
        self._tma_total: int = 0
        self._local_dispatch_total: int = 0

    def _effective_locality_domain(self) -> int | None:
        if self.green_ctx is None:
            return None
        dom = getattr(self.green_ctx, "locality_domain", None)
        if dom is not None and int(dom) >= 0:
            return int(dom)
        return None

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

    def validate_conditional_node(
        self,
        *,
        body_graph: Any = None,
        body_summary: dict[str, int] | None = None,
        green_ctx: Any = None,
        expected_body_us: float | None = None,
        unroll_k: int = 1,
        allow_nested_conditional: bool = False,
        context: str = "GraphTrace.conditional",
    ) -> list[str]:
        """Static CUDA 13.5 ``GraphBuilder`` validation for conditional nodes inside a trace.

        Rejects attaching a Runtime ``GreenContext`` handle directly to a ``CONDITIONAL`` node
        (``cudaErrorInvalidValue``), refuses nested conditional child graphs under
        ``cudaGraphAddChildGraphNode`` (unless ``allow_nested_conditional=True``), and records
        an advisory whenever expected loop-body latency is below ``50 us`` (suggesting
        ``unroll_k >= 2``).
        """
        eff_gc = green_ctx if green_ctx is not None else self.green_ctx
        try:
            advisories = validate_conditional_graph_spec(
                body_graph=body_graph,
                body_summary=body_summary,
                green_ctx=eff_gc,
                expected_body_us=expected_body_us,
                unroll_k=unroll_k,
                allow_nested_conditional=allow_nested_conditional,
                context=context,
            )
        except (ValueError, RuntimeError) as exc:
            raise ParameterizationError(str(exc)) from exc
        self.ctx.warnings.extend(advisories)
        return advisories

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
        probe = empty(concrete_shape, dtype=dtype, device="cuda", locality_domain=self._effective_locality_domain())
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

        k_pdl_ok, k_pdl_reason = _inspect_kernel_pdl_safety(kernel, pdl_hint=bool(pdl))
        if k_pdl_ok and local_list:
            for _lg, alt_k in local_list:
                alt_ok, alt_reason = _inspect_kernel_pdl_safety(alt_k, pdl_hint=bool(pdl))
                if not alt_ok:
                    k_pdl_ok = False
                    k_pdl_reason = f"local variant {getattr(alt_k, 'name', 'alt')}: {alt_reason}"
                    break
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
                pdl_verified=k_pdl_ok,
                pdl_reason=k_pdl_reason,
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
        k_pdl_ok, k_pdl_reason = _inspect_kernel_pdl_safety(kernel)
        self._record_dual_capture_op(
            tier="tier2_compiled",
            name=str(getattr(kernel, "name", "compiled_kernel")),
            invoke_fn=_invoke,
            sym_tensors=tensor_list,
            pdl_verified=k_pdl_ok,
            pdl_reason=k_pdl_reason,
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

        attn_pdl_ok, attn_pdl_reason = _inspect_kernel_pdl_safety(fwd_kernel)
        self._record_dual_capture_op(
            tier="tier2_attention",
            name=attn_name,
            invoke_fn=_invoke,
            sym_tensors=slot_syms,
            pdl_verified=attn_pdl_ok,
            pdl_reason=attn_pdl_reason,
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
            pdl_verified=False,
            pdl_reason="opaque Tier-3 call has no static PTX/PDL proof",
        )

    def _record_dual_capture_op(
        self,
        *,
        tier: str,
        name: str,
        invoke_fn: Callable[[list[Tensor]], None],
        sym_tensors: list[SymTensor],
        pdl_verified: bool | None = False,
        pdl_reason: str = "unverified dual-capture op",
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
        loc_dom = self._effective_locality_domain()
        for t in sym_tensors:
            if t.address_pinned:
                probes_b.append(t.probe)
            else:
                t_dom = loc_dom if loc_dom is not None else getattr(t.probe, "locality_domain", None)
                alt = empty(t.concrete_shape(), dtype=t.dtype, device="cuda", locality_domain=t_dom)
                probes_b.append(alt)
                probe_pairs.append((int(t.probe.data_ptr()), int(alt.data_ptr())))
                pair_to_sym.append(t)

        # Warmup + paired dual-capture probes (A1, B1, A2, B2) on a dedicated side stream.
        # Comparing A2 vs B2 with same-pointer controls (A1, B1) empirically isolates uninitialized
        # C/LLVM struct tail padding or reserved CUtensorMap bytes [64..128] while still failing loud
        # on ANY deterministic unexplained byte diff.
        cap_s = self.green_ctx.stream() if self.green_ctx is not None else cuda.Stream()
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
                pdl_verified=pdl_verified,
                pdl_reason=pdl_reason,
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
    pdl_edges: int = 0
    pdl_auto_upgraded: bool = False
    pdl_skip_reasons: tuple[str, ...] = ()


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
        upgrade_pdl: bool | str = False,
        allow_aliased_inputs: bool = False,
        green_ctx: cuda.GreenContext | None = None,
        check_locality: bool = False,
        name: str = "",
    ) -> None:
        if memory_mode not in ("liveness_arena", "caching_allocator"):
            raise ValueError(
                f"memory_mode must be 'liveness_arena' or 'caching_allocator', got {memory_mode!r}"
            )
        if not isinstance(upgrade_pdl, bool) and upgrade_pdl != "auto":
            raise ValueError(
                f"upgrade_pdl must be a bool or 'auto', got {upgrade_pdl!r}"
            )
        self.fn = fn
        self.dynamic_dims = {int(k): tuple(int(d) for d in v) for k, v in (dynamic_dims or {}).items()}
        self.memory_mode = memory_mode
        self.chunking = chunking
        self.strict_trace = bool(strict_trace)
        self.alignment_bytes = int(alignment_bytes)
        self.max_variants = max(1, int(max_variants))
        self.upgrade_pdl: bool | str = upgrade_pdl
        self.allow_aliased_inputs = bool(allow_aliased_inputs)
        self.green_ctx = green_ctx
        self.check_locality = bool(check_locality)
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
                if dyn_set and hasattr(a, "is_contiguous") and not a.is_contiguous():
                    raise ParameterizationError(
                        f"ParameterizedGraph({self.name!r}): dynamic input arg{arg_idx} is non-contiguous "
                        f"(shape={tuple(a.shape)}, stride={tuple(a.stride())}). "
                        f"Pass arg{arg_idx}.contiguous() before invoking ParameterizedGraph."
                    )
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
                # Guard row-major contiguity on dynamic tensors so a later transposed/strided view triggers re-check
                if dyn_set and len(t_dims) > 0:
                    exp_s = SymInt.const(1)
                    for d_i in range(len(t_dims) - 1, -1, -1):
                        if int(a.shape[d_i]) > 1:
                            trace_ctx.record_guard(
                                SymGuard(kind=GUARD_EQ, lhs=t_strides[d_i], rhs=exp_s, reason=f"arg{arg_idx}.contiguous")
                            )
                        exp_s = exp_s * t_dims[d_i]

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

        if not self.allow_aliased_inputs:
            # Guard against overlapping storage ranges between distinct tensor inputs
            spans: list[tuple[int, int, int]] = []
            for arg_idx, a in enumerate(args):
                if hasattr(a, "data_ptr") and hasattr(a, "shape"):
                    p = int(a.data_ptr())
                    nb = int(getattr(a, "nbytes", 0))
                    if nb <= 0 and hasattr(a, "numel") and hasattr(a, "element_size"):
                        nb = int(a.numel()) * int(a.element_size())
                    if p > 0 and nb > 0:
                        spans.append((arg_idx, p, p + nb))
            for i in range(len(spans)):
                ai, lo_i, hi_i = spans[i]
                for j in range(i + 1, len(spans)):
                    aj, lo_j, hi_j = spans[j]
                    if lo_i < hi_j and lo_j < hi_i:
                        raise ParameterizationError(
                            f"ParameterizedGraph({self.name!r}): inputs arg{ai} and arg{aj} share overlapping "
                            f"device storage ([0x{lo_i:x}..0x{hi_i:x}) vs [0x{lo_j:x}..0x{hi_j:x})). "
                            "Aliased views can corrupt dynamic pointer patching; pass disjoint buffers "
                            "(e.g. .contiguous()/.clone()) or allow_aliased_inputs=True for intentional read-only aliasing."
                        )

        trace = GraphTrace(trace_ctx, sym_inputs, scalar_f32_map, green_ctx=self.green_ctx)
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

        # Warmup once on side stream (or bound GreenContext stream for retained SM locality!) before chunk capture
        cap_stream = self.green_ctx.stream() if self.green_ctx is not None else cuda.Stream()
        with cuda.stream(cap_stream):
            for op in trace.ops:
                op.capture_fn()
        cap_stream.synchronize()

        chunk_graphs: list[cuda.CUDAGraph] = []
        chunk_raw_patches: list[list[dict[str, Any]]] = []
        total_nodes = 0
        total_pdl_edges = 0
        pdl_auto_upgraded = False
        pdl_skip_reasons: list[str] = []

        for lo, hi in chunk_spans:
            chunk_ops = trace.ops[lo:hi]
            g = cuda.CUDAGraph()
            raw_patches: list[dict[str, Any]] = []
            with cuda.graph(g, stream=cap_stream):
                for op in chunk_ops:
                    n_before = int(_native.capturing_node_count() or 0)
                    op.capture_fn()
                    raw_patches.extend(op.patch_builder(n_before, compiler))
            if self.upgrade_pdl is True:
                g.upgrade_pdl_edges()
            elif self.upgrade_pdl == "auto":
                all_safe, reasons = verify_pdl_safe_ops(chunk_ops)
                audit_ok, audit_reasons = g.pdl_audit()
                if all_safe and audit_ok:
                    g.upgrade_pdl_edges(verify="auto")
                    pdl_auto_upgraded = True
                else:
                    # Fail closed: keep standard dependency edges (zero silent PDL race).
                    combined = list(reasons) if not all_safe else []
                    if not audit_ok:
                        for r in audit_reasons:
                            if r not in combined:
                                combined.append(r)
                    pdl_skip_reasons.extend(combined)
                    trace_ctx.warnings.append(
                        f"ParameterizedGraph({self.name!r}): upgrade_pdl='auto' kept standard edges "
                        f"for chunk [{lo}..{hi}): {'; '.join(combined)}"
                    )
            try:
                g_summary = g.node_summary() if int(g.nodes) > 0 else {}
            except Exception:
                g_summary = {}
            if int(g_summary.get("conditional", 0)) > 0:
                if self.green_ctx is not None:
                    raise ParameterizationError(
                        f"ParameterizedGraph({self.name!r}): captured chunk contains a CUDA CONDITIONAL "
                        f"node while bound to a Runtime GreenContext (triggers cudaErrorInvalidValue on "
                        f"CUDA 12.4–13.5); bind child kernel nodes to the GreenContext stream instead."
                    )
                if int(g_summary.get("child_graph", 0)) > 0:
                    trace_ctx.warnings.append(
                        f"ParameterizedGraph({self.name!r}): captured chunk combines conditional and "
                        f"child_graph nodes; ensure no child graph embeds nested conditional nodes "
                        f"(cudaGraphAddChildGraphNode restriction)."
                    )
            try:
                total_pdl_edges += sum(1 for e in g.edges() if e["pdl"])
            except Exception:
                pass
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
        if self.green_ctx is not None:
            keep_objs.append(self.green_ctx)
            keep_objs.append(cap_stream)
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
            pdl_edges=total_pdl_edges,
            pdl_auto_upgraded=pdl_auto_upgraded,
            pdl_skip_reasons=tuple(pdl_skip_reasons),
        )

    def __call__(self, *args: Any, stream: cuda.Stream | int | None = None) -> Any:
        eff_stream = resolve_stream(stream=stream)
        if self.check_locality:
            loc_target = self.green_ctx if self.green_ctx is not None else eff_stream
            if loc_target is not None:
                cuda.audit_locality(loc_target, [a for a in args if hasattr(a, "data_ptr")], strict=True)
        dims, strides, ptrs, scalars_i64, scalars_f32 = self._extract_runtime_inputs(args)
        raw_stream = None if eff_stream is None else eff_stream._s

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
                    "pdl_edges": v.pdl_edges,
                    "pdl_auto_upgraded": v.pdl_auto_upgraded,
                    "pdl_skip_reasons": list(v.pdl_skip_reasons),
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
            "upgrade_pdl": self.upgrade_pdl,
            "green_ctx": None if self.green_ctx is None else self.green_ctx.to_dict(),
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "variants": variants_info,
        }

    def explain(self) -> str:
        d = self.to_dict()
        gc_s = ""
        if self.green_ctx is not None:
            gc_s = f", green_ctx={self.green_ctx.id}({self.green_ctx.sm_count}SM)"
        lines = [
            f"ParameterizedGraph({self.name!r}, variants={len(self._variants)}, "
            f"memory_mode={self.memory_mode!r}, chunking={self.chunking!r}{gc_s}, "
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
            if v["tma_sites"] or v["local_dispatch_sites"] or v["pinned_inputs"] or v["pdl_edges"]:
                lines.append(
                    f"    special: tma_patches={v['tma_sites']} local_dispatch={v['local_dispatch_sites']} "
                    f"pdl_edges={v['pdl_edges']} pinned_static_inputs={v['pinned_inputs']}"
                )
            lines.append(f"    guards ({len(v['guards'])}):")
            for g in v["guards"]:
                lines.append(f"      - {g}")
            lines.append(f"    ops ({len(v['ops'])}):")
            for op in v["ops"]:
                lines.append(f"      [{op['index']}] {op['tier']}:{op['name']}  {op['summary']}")
        return "\n".join(lines)

    def export_chrome_trace(self, path: str | Path) -> Path:
        """Export traced variants, progressive chunks, op tiers, PDL/TMA counts, and liveness-arena
        bytes to a Perfetto / ``chrome://tracing`` JSON file (100% PyTorch-free)."""
        d = self.to_dict()
        tb = ChromeTraceBuilder(f"Sleek ParameterizedGraph({self.name})")
        for v in d["variants"]:
            vid = int(v["variant_id"])
            st = v["stats"]
            tid_chunks = 10 * vid + 1
            tid_ops = 10 * vid + 2
            tid_mem = 10 * vid + 3
            tb.add_thread(tid_chunks, f"Variant #{vid} Chunks & Replay")
            tb.add_thread(tid_ops, f"Variant #{vid} Traced Ops")
            avg_patch = float(st.get("avg_patch_us", 0.0))
            avg_launch = float(st.get("avg_launch_us", 0.0))
            t_cur = 0.0
            if avg_patch > 0.0:
                tb.add_duration(
                    "rust_sym_patch",
                    cat="patch",
                    tid=tid_chunks,
                    ts_us=t_cur,
                    dur_us=avg_patch,
                    args={"patched_nodes": st.get("patched_nodes", 0), "launches": st.get("launches", 0)},
                )
                t_cur += avg_patch
            n_ops = max(1, len(v["ops"]))
            total_span = max(avg_launch, float(n_ops) * 2.0)
            for ci, (lo, hi) in enumerate(v["chunks"]):
                c_dur = total_span * float(max(1, hi - lo)) / float(n_ops)
                tb.add_duration(
                    f"chunk_{ci}[{lo}..{hi})",
                    cat="graph_chunk",
                    tid=tid_chunks,
                    ts_us=t_cur,
                    dur_us=c_dur,
                    args={
                        "chunk_index": ci,
                        "op_start": lo,
                        "op_end": hi,
                        "pdl_edges": v["pdl_edges"],
                        "tma_sites": v["tma_sites"],
                    },
                )
                t_cur += c_dur
            op_cur = avg_patch
            op_step = total_span / float(n_ops)
            for op in v["ops"]:
                tb.add_duration(
                    f"[{op['index']}] {op['name']}",
                    cat=op["tier"],
                    tid=tid_ops,
                    ts_us=op_cur,
                    dur_us=op_step,
                    args={
                        "index": op["index"],
                        "tier": op["tier"],
                        "summary": op["summary"],
                        "arena_packed_bytes": v["arena_packed_bytes"],
                        "arena_saved_pct": v["arena_saved_pct"],
                    },
                )
                op_cur += op_step
            if v["arena_naive_bytes"] > 0:
                tb.add_thread(tid_mem, f"Variant #{vid} Liveness Arena")
                tb.add_counter(
                    "Liveness Arena VRAM (MiB)",
                    tid=tid_mem,
                    ts_us=avg_patch,
                    args={
                        "packed_mib": round(float(v["arena_packed_bytes"]) / float(1 << 20), 4),
                        "naive_mib": round(float(v["arena_naive_bytes"]) / float(1 << 20), 4),
                        "saved_pct": v["arena_saved_pct"],
                    },
                )
        tb.set_other_data("parameterized_graph", d)
        return tb.write(path)

    def __str__(self) -> str:
        return self.explain()


__all__ = [
    "ArenaLayout",
    "CONDITIONAL_OVERHEAD_THRESHOLD_US",
    "GraphTrace",
    "NativeKernel",
    "ParameterizedGraph",
    "ParameterizationError",
    "UnsafeConcretizationError",
    "advise_conditional_body_latency",
    "plan_liveness_arena",
    "plan_progressive_chunks",
    "register_kernel_parameterizer",
    "validate_conditional_graph_spec",
    "verify_pdl_safe_ops",
    "verify_pdl_safe_ptx",
]
