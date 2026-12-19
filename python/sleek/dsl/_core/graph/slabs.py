# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarative ``Block`` / ``StepGraph`` IR with reverse-mode scheduling and automatic G3 static slab planning.

Designed for Sleek G5 ("the training step as blocks with their own backward rules, captured in one graph,
with memory planned by G3").  Pure Python at plan time: zero CUDA / CuTe DSL imports required to compute
exact liveness intervals, pack disjoint transient buffers into shared byte slabs, and prove zero aliasing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


_DTYPE_BYTES = {
    "float32": 4, "f32": 4, "int32": 4, "i32": 4, "uint32": 4, "u32": 4,
    "float16": 2, "f16": 2, "bfloat16": 2, "bf16": 2, "int16": 2, "i16": 2, "uint16": 2, "u16": 2,
    "float64": 8, "f64": 8, "int64": 8, "i64": 8, "uint64": 8, "u64": 8,
    "float8_e4m3fn": 1, "e4m3": 1, "float8_e5m2": 1, "e5m2": 1,
    "float8_e8m0fnu": 1, "e8m0": 1, "uint8": 1, "u8": 1, "int8": 1, "i8": 1,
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
    ) -> None:
        """Execute the compiled forward + backward schedule in order against ``ctx``.

        * ``strict_ctx=True`` passes each block a dict containing ONLY its declared ``reads`` and
          ``writes`` for that phase so any undeclared tensor access raises ``KeyError`` by name.
        * ``poison_fn`` (when set) is invoked right after each op with all transient placements
          whose ``death == op.index`` so debug runners can overwrite freed slab bytes with NaN/0xFF.
        """
        dying_at: dict[int, list[BufferPlacement]] = {}
        if poison_fn is not None:
            for pl in plan.placements.values():
                dying_at.setdefault(pl.death, []).append(pl)
        blocks_by_name = {b.name: b for b in self.blocks}
        for op in plan.schedule:
            blk = blocks_by_name.get(op.block.name, op.block)
            fn = blk.forward_fn if op.phase == "fwd" else blk.backward_fn
            if fn is not None:
                if strict_ctx:
                    allowed = dict.fromkeys((*op.reads, *op.writes))
                    op_ctx = {k: ctx[k] for k in allowed if k in ctx}
                    fn(op_ctx)
                else:
                    fn(ctx)
            if poison_fn is not None:
                dead = dying_at.get(op.index)
                if dead:
                    poison_fn(op, tuple(dead))


