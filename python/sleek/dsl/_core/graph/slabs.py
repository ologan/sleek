# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarative ``Block`` / ``StepGraph`` IR with reverse-mode scheduling and automatic G3 static slab planning.

Designed for Sleek G5 ("the training step as blocks with their own backward rules, captured in one graph,
with memory planned by G3").  Pure Python at plan time: zero CUDA / CuTe DSL imports required to compute
exact liveness intervals, pack disjoint transient buffers into shared byte slabs, and prove zero aliasing.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable

_RUN_TLS = threading.local()


def is_recomputing() -> bool:
    """Return ``True`` while executing a rematerialization block inside ``StepGraph.run``."""
    return bool(getattr(_RUN_TLS, "recomputing", False))


_DTYPE_BYTES = {
    "float32": 4, "f32": 4, "int32": 4, "i32": 4, "uint32": 4, "u32": 4,
    "float16": 2, "f16": 2, "bfloat16": 2, "bf16": 2, "int16": 2, "i16": 2, "uint16": 2, "u16": 2,
    "float64": 8, "f64": 8, "int64": 8, "i64": 8, "uint64": 8, "u64": 8,
    "float8_e4m3fn": 1, "e4m3": 1, "float8_e5m2": 1, "e5m2": 1,
    "float8_e8m0fnu": 1, "e8m0": 1, "float4_e2m1fn_x2": 1, "uint8": 1, "u8": 1, "int8": 1, "i8": 1,
}


def _round_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


@dataclass(frozen=True)
class TensorSpec:
    """Logical tensor declaration for a ``StepGraph``."""
    name: str
    shape: tuple[int, ...]
    dtype: str
    persistent: bool = False
    align: int = 256
    pool: str = "default"  # optional grouping tag (e.g. "default", "mx_codes", "mx_scales")

    @property
    def value_type(self):
        """Pure mathematical ValueType shared with ProgramGraph (storage facts stay on TensorSpec)."""
        from ..types import ValueType
        return ValueType.from_dtype_name(self.dtype, self.shape)

    @classmethod
    def from_value_type(
        cls,
        name: str,
        vtype,
        *,
        persistent: bool = False,
        align: int = 256,
        pool: str = "default",
    ) -> "TensorSpec":
        return cls(
            name=name,
            shape=tuple(int(d) for d in vtype.shape),
            dtype=vtype.dtype.name,
            persistent=persistent,
            align=align,
            pool=pool,
        )

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= int(d)
        return n

    @property
    def itemsize(self) -> int:
        key = self.dtype if isinstance(self.dtype, str) else getattr(self.dtype, "name", str(self.dtype))
        if key not in _DTYPE_BYTES:
            raise ValueError(f"TensorSpec({self.name!r}): unknown dtype {self.dtype!r}")
        return _DTYPE_BYTES[key]

    @property
    def nbytes(self) -> int:
        return self.numel * self.itemsize


@dataclass(frozen=True)
class Block:
    """One training-step block with forward and backward rules and explicit tensor I/O.

    * ``inputs`` / ``outputs``: names of forward input and output tensors.
    * ``saved``: forward inputs/outputs kept alive until this block's backward finishes.
    * ``bwd_inputs`` / ``bwd_outputs``: gradient tensors consumed/produced by ``backward_fn``
      (in addition to ``saved``).
    * ``bwd_side_reads``: tensors read asynchronously by a side-stream wgrad launched during
      this block's backward; their lifetime is extended until ``bwd_side_wait`` (the name of the
      later backward op that synchronizes that side stream, or end-of-step if ``None``).
    """
    name: str
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    saved: tuple[str, ...] = ()
    bwd_inputs: tuple[str, ...] = ()
    bwd_outputs: tuple[str, ...] = ()
    bwd_side_reads: tuple[str, ...] = ()
    bwd_side_release_after: str | None = None
    forward_fn: Callable[[dict[str, Any]], None] | None = None
    backward_fn: Callable[[dict[str, Any]], None] | None = None
    kind: str = ""
    contracts: tuple[str, ...] = ()
    comm_collective: str | None = None
    dtype: str | None = None
    region: str | None = None
    is_recompute: bool = False


@dataclass(frozen=True)
class ScheduledOp:
    """One forward or backward op in the linearized execution schedule."""
    index: int
    phase: str  # "fwd" or "bwd"
    block: Block
    reads: tuple[str, ...]
    writes: tuple[str, ...]


@dataclass(frozen=True)
class BufferPlacement:
    """Static G3 placement of one transient tensor inside a shared byte slab."""
    name: str
    pool: str
    slab_offset: int
    nbytes: int
    birth: int
    death: int

    @property
    def end_offset(self) -> int:
        return self.slab_offset + self.nbytes


@dataclass(frozen=True)
class TensorLivenessEntry:
    """Why one transient tensor occupies static slab bytes across ``[birth, death]``."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    nbytes: int
    pool: str
    slab_offset: int
    birth: int
    death: int
    region: str | None
    reason: str
    kept_alive_by: str
    live_at_peak: bool


@dataclass(frozen=True)
class CheckpointRegionSummary:
    """Summary of one named checkpoint/save region (rematerialized vs saved vs early-stop pruned)."""

    name: str
    recompute: bool
    ops_total: int
    ops_recomputed: int
    ops_pruned: int
    ops_saved_subregion: int
    boundary_input_bytes: int
    internal_freed_bytes: int
    bloat_warning: str | None = None


@dataclass(frozen=True)
class LivenessReport:
    """Plan-time answer to 'why is this tensor alive?' and 'what drives peak VRAM?'."""

    peak_step_index: int
    peak_op_name: str
    peak_phase: str
    peak_live_bytes: int
    slab_peak_bytes: int
    naive_transient_bytes: int
    persistent_bytes: int
    fragmentation_bytes: int
    entries: tuple[TensorLivenessEntry, ...]
    peak_entries: tuple[TensorLivenessEntry, ...]
    bytes_by_reason: dict[str, int]
    regions: tuple[CheckpointRegionSummary, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "peak_step_index": self.peak_step_index,
            "peak_op_name": self.peak_op_name,
            "peak_phase": self.peak_phase,
            "peak_live_bytes": self.peak_live_bytes,
            "slab_peak_bytes": self.slab_peak_bytes,
            "naive_transient_bytes": self.naive_transient_bytes,
            "persistent_bytes": self.persistent_bytes,
            "fragmentation_bytes": self.fragmentation_bytes,
            "bytes_by_reason": dict(self.bytes_by_reason),
            "regions": [
                {
                    "name": r.name,
                    "recompute": r.recompute,
                    "ops_total": r.ops_total,
                    "ops_recomputed": r.ops_recomputed,
                    "ops_pruned": r.ops_pruned,
                    "ops_saved_subregion": r.ops_saved_subregion,
                    "boundary_input_bytes": r.boundary_input_bytes,
                    "internal_freed_bytes": r.internal_freed_bytes,
                    "bloat_warning": r.bloat_warning,
                }
                for r in self.regions
            ],
            "peak_tensors": [
                {
                    "name": e.name,
                    "shape": list(e.shape),
                    "dtype": e.dtype,
                    "nbytes": e.nbytes,
                    "pool": e.pool,
                    "slab_offset": e.slab_offset,
                    "birth": e.birth,
                    "death": e.death,
                    "region": e.region,
                    "reason": e.reason,
                    "kept_alive_by": e.kept_alive_by,
                }
                for e in self.peak_entries
            ],
            "warnings": list(self.warnings),
        }

    def explain(self, *, top: int = 12) -> str:
        """Human- and agent-readable explanation of peak-watermark tensors, regions, and bloat warnings."""
        lines = [
            f"LivenessReport(peak_step=[{self.peak_step_index:02d}] {self.peak_phase} {self.peak_op_name})",
            f"  peak live   : {self.peak_live_bytes:,} B ({self.peak_live_bytes / (1 << 20):.3f} MiB) "
            f"| slab={self.slab_peak_bytes:,} B (frag={self.fragmentation_bytes:,} B) "
            f"| naive={self.naive_transient_bytes:,} B",
        ]
        if self.bytes_by_reason:
            parts = ", ".join(f"{k}={v:,} B" for k, v in sorted(self.bytes_by_reason.items(), key=lambda kv: -kv[1]))
            lines.append(f"  at peak by reason: {parts}")
        if self.regions:
            lines.append("  regions:")
            for r in self.regions:
                mode = "recompute" if r.recompute else "save"
                sub = f", saved_sub={r.ops_saved_subregion}" if r.ops_saved_subregion else ""
                lines.append(
                    f"    - {r.name:<22s} [{mode:<9s}] ops={r.ops_total} "
                    f"(recomp={r.ops_recomputed}, pruned={r.ops_pruned}{sub}) "
                    f"boundary_in={r.boundary_input_bytes:,} B, freed={r.internal_freed_bytes:,} B"
                )
        if self.peak_entries:
            lines.append(f"  live at peak (top {min(top, len(self.peak_entries))} of {len(self.peak_entries)}):")
            for e in self.peak_entries[: max(0, int(top))]:
                reg = f" region={e.region}" if e.region else ""
                pool_s = f" pool={e.pool}" if e.pool != "default" else ""
                lines.append(
                    f"    - {e.name:<20s} {e.nbytes:>10,} B [{e.reason:<18s}] "
                    f"[{e.birth:02d}..{e.death:02d}] kept_by={e.kept_alive_by}{reg}{pool_s}"
                )
        for w in self.warnings:
            lines.append(f"  WARNING: {w}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.explain()


@dataclass(frozen=True)
class SlabPlan:
    """Result of automatic G3 liveness-based slab packing over a ``StepGraph``."""
    schedule: tuple[ScheduledOp, ...]
    placements: dict[str, BufferPlacement]
    slab_bytes: dict[str, int]
    persistent_bytes: int
    naive_transient_bytes: int

    @property
    def planned_transient_bytes(self) -> int:
        return sum(self.slab_bytes.values())

    @property
    def saved_bytes(self) -> int:
        return self.naive_transient_bytes - self.planned_transient_bytes

    @property
    def total_bytes(self) -> int:
        return self.persistent_bytes + self.planned_transient_bytes

    def verify_no_overlap(self) -> None:
        """Exhaustively prove zero live byte-range overlap across all transient placements."""
        by_pool: dict[str, list[BufferPlacement]] = {}
        for pl in self.placements.values():
            by_pool.setdefault(pl.pool, []).append(pl)
        for pool, items in by_pool.items():
            for i, a in enumerate(items):
                if a.end_offset > self.slab_bytes[pool]:
                    raise AssertionError(f"pool {pool!r}: {a.name} exceeds slab ({a.end_offset} > {self.slab_bytes[pool]})")
                for b in items[i + 1:]:
                    # Inclusive interval intersection: [birth, death]
                    if a.birth <= b.death and b.birth <= a.death:
                        if a.slab_offset < b.end_offset and b.slab_offset < a.end_offset:
                            raise AssertionError(
                                f"G3 overlap in pool {pool!r}: {a.name} [{a.birth}..{a.death}] "
                                f"@[{a.slab_offset},{a.end_offset}) overlaps {b.name} [{b.birth}..{b.death}] "
                                f"@[{b.slab_offset},{b.end_offset})"
                            )

    def summary(self) -> dict[str, Any]:
        return {
            "ops": len(self.schedule),
            "transient_buffers": len(self.placements),
            "slabs": dict(self.slab_bytes),
            "persistent_bytes": self.persistent_bytes,
            "naive_transient_bytes": self.naive_transient_bytes,
            "planned_transient_bytes": self.planned_transient_bytes,
            "saved_bytes": self.saved_bytes,
            "total_bytes": self.total_bytes,
        }

    def liveness_report(
        self,
        *,
        specs: dict[str, TensorSpec] | None = None,
        checkpoint_regions: tuple[CheckpointRegionSummary, ...] = (),
    ) -> LivenessReport:
        """Compute exact peak-watermark live tensors and classify why each transient tensor is alive."""
        n_ops = len(self.schedule)
        peak_idx = 0
        peak_live = 0
        for idx in range(n_ops):
            live_b = sum(pl.nbytes for pl in self.placements.values() if pl.birth <= idx <= pl.death)
            if live_b > peak_live:
                peak_live = live_b
                peak_idx = idx

        # Pre-index which tensors are read by any recompute block
        read_by_recompute: set[str] = set()
        for op in self.schedule:
            if op.block.is_recompute:
                read_by_recompute.update(op.reads)

        entries: list[TensorLivenessEntry] = []
        bytes_by_reason: dict[str, int] = {}
        for pl in self.placements.values():
            prod = self.schedule[pl.birth] if pl.birth < n_ops else None
            last = self.schedule[pl.death] if pl.death < n_ops else None
            prod_phase = prod.phase if prod is not None else "fwd"
            prod_recomp = bool(prod.block.is_recompute) if prod is not None else False
            last_phase = last.phase if last is not None else prod_phase
            last_recomp = bool(last.block.is_recompute) if last is not None else False
            if prod_phase == "fwd" and pl.name in read_by_recompute:
                reason = "CHECKPOINT_INPUT"
            elif prod_recomp:
                reason = "RECOMPUTE_TEMP"
            elif prod_phase == "bwd":
                reason = "BACKWARD_GRAD"
            elif prod_phase == "fwd" and last_phase == "bwd":
                reason = "SAVED_FOR_BACKWARD"
            else:
                reason = "FWD_TEMP"

            if last is not None:
                ltag = "recompute" if last_recomp else last_phase
                kept_by = f"{ltag} {last.block.name}"
            else:
                kept_by = "?"

            sp = specs.get(pl.name) if specs else None
            is_peak = pl.birth <= peak_idx <= pl.death
            if is_peak:
                bytes_by_reason[reason] = bytes_by_reason.get(reason, 0) + pl.nbytes
            entries.append(
                TensorLivenessEntry(
                    name=pl.name,
                    shape=sp.shape if sp is not None else (),
                    dtype=sp.dtype if sp is not None else "unknown",
                    nbytes=pl.nbytes,
                    pool=pl.pool,
                    slab_offset=pl.slab_offset,
                    birth=pl.birth,
                    death=pl.death,
                    region=prod.block.region if prod is not None else None,
                    reason=reason,
                    kept_alive_by=kept_by,
                    live_at_peak=is_peak,
                )
            )

        entries.sort(key=lambda e: (-e.nbytes, e.birth, e.name))
        peak_entries = tuple(e for e in entries if e.live_at_peak)
        peak_op = self.schedule[peak_idx] if n_ops else None
        peak_phase = (
            ("recompute" if peak_op.block.is_recompute else peak_op.phase) if peak_op is not None else "none"
        )
        peak_name = peak_op.block.name if peak_op is not None else "empty"
        warnings = tuple(r.bloat_warning for r in checkpoint_regions if r.bloat_warning)

        return LivenessReport(
            peak_step_index=peak_idx,
            peak_op_name=peak_name,
            peak_phase=peak_phase,
            peak_live_bytes=peak_live,
            slab_peak_bytes=self.planned_transient_bytes,
            naive_transient_bytes=self.naive_transient_bytes,
            persistent_bytes=self.persistent_bytes,
            fragmentation_bytes=max(0, self.planned_transient_bytes - peak_live),
            entries=tuple(entries),
            peak_entries=peak_entries,
            bytes_by_reason=bytes_by_reason,
            regions=tuple(checkpoint_regions),
            warnings=warnings,
        )


class StepGraph:
    """Declarative sequence of ``Block``s with automatic reverse-mode schedule & G3 slab packing."""

    def __init__(self, name: str = "step", *, contracts: tuple[str, ...] = ()):
        self.name = name
        self.contracts: tuple[str, ...] = tuple(contracts)
        self.specs: dict[str, TensorSpec] = {}
        self.blocks: list[Block] = []

    def apply_pass(self, pass_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Apply an external graph rewrite pass (keeps ``_core/graph.py`` layer-clean)."""
        return pass_fn(self, *args, **kwargs)

    def declare(self, name: str, shape: tuple[int, ...], dtype: str, *,
                persistent: bool = False, align: int = 256, pool: str = "default") -> TensorSpec:
        spec = TensorSpec(name=name, shape=tuple(shape), dtype=dtype, persistent=persistent, align=align, pool=pool)
        if name in self.specs:
            raise ValueError(f"StepGraph({self.name!r}): duplicate tensor {name!r}")
        self.specs[name] = spec
        return spec

    def add_block(self, block: Block) -> Block:
        for t in (*block.inputs, *block.outputs, *block.saved, *block.bwd_inputs, *block.bwd_outputs, *block.bwd_side_reads):
            if t not in self.specs:
                raise KeyError(f"Block({block.name!r}): undeclared tensor {t!r}")
        self.blocks.append(block)
        return block

    def compile_schedule(self) -> tuple[ScheduledOp, ...]:
        """Linearize forward blocks followed by backward blocks in reverse order."""
        ops: list[ScheduledOp] = []
        for blk in self.blocks:
            ops.append(ScheduledOp(
                index=len(ops), phase="fwd", block=blk,
                reads=blk.inputs, writes=blk.outputs,
            ))
        for blk in reversed(self.blocks):
            if blk.backward_fn is not None or blk.bwd_inputs or blk.bwd_outputs or blk.saved or blk.bwd_side_reads:
                ops.append(ScheduledOp(
                    index=len(ops), phase="bwd", block=blk,
                    reads=tuple(dict.fromkeys((*blk.saved, *blk.bwd_inputs, *blk.bwd_side_reads))),
                    writes=blk.bwd_outputs,
                ))
        return tuple(ops)

    def plan_slabs(self) -> SlabPlan:
        """Compute exact [birth, death] intervals and pack disjoint transient buffers into byte slabs.

        Uses largest-first greedy strip packing (2D rectangle packing in time x bytes) per pool,
        guaranteeing zero byte overlap for any concurrently live buffers (including cross-stream
        ``bwd_side_reads`` extended to their release sync point).
        """
        schedule = self.compile_schedule()
        bwd_index = {op.block.name: op.index for op in schedule if op.phase == "bwd"}
        last_op = max(0, len(schedule) - 1)

        birth: dict[str, int] = {}
        death: dict[str, int] = {}

        def _touch(name: str, idx: int) -> None:
            if name not in birth:
                birth[name] = idx
            death[name] = max(death.get(name, idx), idx)

        for op in schedule:
            for t in op.writes:
                _touch(t, op.index)
            for t in op.reads:
                _touch(t, op.index)
            if op.phase == "bwd" and op.block.bwd_side_reads:
                rel_name = op.block.bwd_side_release_after
                rel_idx = bwd_index[rel_name] if (rel_name is not None and rel_name in bwd_index) else last_op
                for t in op.block.bwd_side_reads:
                    _touch(t, max(op.index, rel_idx))

        persistent_bytes = sum(s.nbytes for s in self.specs.values() if s.persistent)
        transient_specs = [s for s in self.specs.values() if not s.persistent and s.name in birth]
        naive_transient_bytes = sum(s.nbytes for s in transient_specs)

        # Group by pool and pack largest-size first (best-fit lowest valid aligned byte offset)
        by_pool: dict[str, list[TensorSpec]] = {}
        for s in transient_specs:
            by_pool.setdefault(s.pool, []).append(s)

        placements: dict[str, BufferPlacement] = {}
        slab_bytes: dict[str, int] = {}

        for pool, specs in by_pool.items():
            # Sort by descending byte size, then earliest birth for deterministic tight packing
            specs_sorted = sorted(specs, key=lambda s: (-s.nbytes, birth[s.name], s.name))
            placed: list[BufferPlacement] = []
            max_end = 0
            for s in specs_sorted:
                b, d = birth[s.name], death[s.name]
                # Collect byte intervals of already-placed buffers whose lifetime intersects [b, d]
                busy = sorted(
                    (p.slab_offset, p.end_offset)
                    for p in placed
                    if p.birth <= d and b <= p.death
                )
                offset = 0
                for lo, hi in busy:
                    if offset + s.nbytes <= lo:
                        break
                    if hi > offset:
                        offset = _round_up(hi, s.align)
                pl = BufferPlacement(
                    name=s.name, pool=pool, slab_offset=offset, nbytes=s.nbytes, birth=b, death=d,
                )
                placed.append(pl)
                placements[s.name] = pl
                if pl.end_offset > max_end:
                    max_end = pl.end_offset
            slab_bytes[pool] = _round_up(max_end, 256) if max_end else 0

        plan = SlabPlan(
            schedule=schedule,
            placements=placements,
            slab_bytes=slab_bytes,
            persistent_bytes=persistent_bytes,
            naive_transient_bytes=naive_transient_bytes,
        )
        plan.verify_no_overlap()
        return plan

    def allocate_views(self, plan: SlabPlan, alloc_u8: Callable[[int], Any],
                       view_fn: Callable[[Any, int, tuple[int, ...], str], Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Allocate one contiguous uint8 slab per pool and materialize typed views for every transient buffer."""
        slabs = {pool: alloc_u8(nbytes) for pool, nbytes in plan.slab_bytes.items() if nbytes > 0}
        views = {}
        for name, pl in plan.placements.items():
            spec = self.specs[name]
            views[name] = view_fn(slabs[pl.pool], pl.slab_offset, spec.shape, spec.dtype)
        return slabs, views

    def bind(self, block_name: str, *, forward_fn=None, backward_fn=None) -> Block:
        """Replace ``forward_fn`` and/or ``backward_fn`` on an already-added block by name."""
        for idx, blk in enumerate(self.blocks):
            if blk.name == block_name:
                updated = Block(
                    name=blk.name,
                    inputs=blk.inputs,
                    outputs=blk.outputs,
                    saved=blk.saved,
                    bwd_inputs=blk.bwd_inputs,
                    bwd_outputs=blk.bwd_outputs,
                    bwd_side_reads=blk.bwd_side_reads,
                    bwd_side_release_after=blk.bwd_side_release_after,
                    forward_fn=blk.forward_fn if forward_fn is None else forward_fn,
                    backward_fn=blk.backward_fn if backward_fn is None else backward_fn,
                    kind=blk.kind,
                    contracts=blk.contracts,
                    comm_collective=blk.comm_collective,
                    dtype=blk.dtype,
                    region=blk.region,
                    is_recompute=blk.is_recompute,
                )
                self.blocks[idx] = updated
                return updated
        raise KeyError(f"StepGraph({self.name!r}): unknown block {block_name!r}")

    def run(
        self,
        plan: SlabPlan,
        ctx: dict[str, Any],
        *,
        strict_ctx: bool = False,
        poison_fn: Callable[[ScheduledOp, tuple[BufferPlacement, ...]], None] | None = None,
        region_hook: Callable[[str], Any] | None = None,
        forward_only: bool = False,
    ) -> None:
        """Execute the compiled forward + backward schedule in order against ``ctx``.

        * ``strict_ctx=True`` passes each block a dict containing ONLY its declared ``reads`` and
          ``writes`` for that phase so any undeclared tensor access raises ``KeyError`` by name.
        * ``poison_fn`` (when set) is invoked right after each op with all transient placements
          whose ``death == op.index`` so debug runners can overwrite freed slab bytes with NaN/0xFF.
        * ``region_hook`` (when set) is a context-manager factory called once per contiguous run
          of executable ops sharing the same ``(phase_tag, block.region)`` label.
        * ``forward_only=True`` executes only ``op.phase == "fwd"`` schedule entries (skipping
          backward/recompute ops and any ``poison_fn`` events whose death occurs in backward).
        """
        ops_to_run = tuple(op for op in plan.schedule if op.phase == "fwd") if forward_only else plan.schedule
        dying_at: dict[int, list[BufferPlacement]] = {}
        if poison_fn is not None:
            valid_indices = {op.index for op in ops_to_run} if forward_only else None
            for pl in plan.placements.values():
                if valid_indices is None or pl.death in valid_indices:
                    dying_at.setdefault(pl.death, []).append(pl)
        blocks_by_name = {b.name: b for b in self.blocks}

        def _exec_one(op: ScheduledOp, blk: Block, fn: Callable[[dict[str, Any]], None] | None) -> None:
            if fn is not None:
                prev_rc = bool(getattr(_RUN_TLS, "recomputing", False))
                if blk.is_recompute:
                    _RUN_TLS.recomputing = True
                try:
                    if strict_ctx:
                        allowed = dict.fromkeys((*op.reads, *op.writes))
                        op_ctx = {k: ctx[k] for k in allowed if k in ctx}
                        fn(op_ctx)
                    else:
                        fn(ctx)
                finally:
                    if blk.is_recompute:
                        _RUN_TLS.recomputing = prev_rc
            if poison_fn is not None:
                dead = dying_at.get(op.index)
                if dead:
                    poison_fn(op, tuple(dead))

        if region_hook is None:
            for op in ops_to_run:
                blk = blocks_by_name.get(op.block.name, op.block)
                fn = blk.forward_fn if op.phase == "fwd" else blk.backward_fn
                _exec_one(op, blk, fn)
            return

        # Group contiguous executable ops sharing (phase_tag, block.region)
        active_label: str | None = None
        active_cm: Any = None
        try:
            for op in ops_to_run:
                blk = blocks_by_name.get(op.block.name, op.block)
                fn = blk.forward_fn if op.phase == "fwd" else blk.backward_fn
                if fn is not None:
                    ptag = "recompute" if blk.is_recompute else op.phase
                    label = f"{ptag}/{blk.region}" if blk.region else ptag
                    if label != active_label:
                        if active_cm is not None:
                            active_cm.__exit__(None, None, None)
                            active_cm = None
                        active_cm = region_hook(label)
                        active_cm.__enter__()
                        active_label = label
                _exec_one(op, blk, fn)
        finally:
            if active_cm is not None:
                active_cm.__exit__(None, None, None)


