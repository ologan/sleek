# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-Python symbolic arena and progressive chunk planners for ``sleek.graph``."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .sym import SymInt, align_up, sym_max

__all__ = [
    "ArenaLayout",
    "plan_liveness_arena",
    "plan_progressive_chunks",
]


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
