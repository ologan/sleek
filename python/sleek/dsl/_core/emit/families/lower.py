# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Read-only helpers for non-GEMM ``ProgramGraph`` analysis."""
from __future__ import annotations

from ... import expr as _expr
from ...plan.families import _widest
from ...selection import _is_colimg as _colimg, _is_dual_mx as _dual_mx


def reductions(prog):
    """The program's row reductions, each once, in evaluation order."""
    from ...graph.nodes import MapOp, StoreOp

    out, seen = [], set()
    free_bodies = {}
    for op in prog.ops:
        if isinstance(op, MapOp) and not op.is_epilogue:
            free_bodies.update(op.bodies)
    for op in prog.ops:
        if isinstance(op, StoreOp) and op.source in free_bodies:
            for n in _expr.nodes_of(free_bodies[op.source]):
                if n.op in _expr.ROWRED and id(n) not in seen:
                    seen.add(id(n))
                    out.append(n)
    return out
