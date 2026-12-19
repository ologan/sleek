# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Declaration of the batched_dual_quantize family: its operators, the graph flags and its lowering into the program graph."""

from __future__ import annotations

from ..base import dt
from .registry import FamilyDecl, declare

def _lower_batched_dual(p, ir, gt):
    from ..base import dt
    from ..lang import Dim
    ir.dim_map["D"] = Dim("D", None)
    meta = ir.input("meta", dt.i32, ("D",), "D")
    meta.where = p.where
    gt["meta"] = meta
    ir.dim_map["T"] = Dim("T", None)
    tmap = ir.input("tile_map", dt.i32, ("T",), "T")
    tmap.where = p.where
    gt["tile_map"] = tmap
    ir.dim_map["S"] = Dim("S", None)
    sf = ir.output("sf", dt.u8, ("S",), "S")
    sf.where = p.where
    gt["sf"] = sf
BATCHED_DUAL_QUANTIZE_DECL = declare(FamilyDecl(
    name="batched_dual_quantize",
    ops=("batched_dual_quantize",),
    allow_inplace=False,
    lower_fn=_lower_batched_dual,
))
