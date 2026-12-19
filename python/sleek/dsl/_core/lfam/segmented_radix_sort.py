# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Declaration of the segmented_radix_sort family: its operators, the graph flags and its lowering into the program graph."""

from __future__ import annotations

from ..base import dt
from .registry import FamilyDecl, declare

def _lower_segmented_radix_sort(p, ir, gt):
    from ..base import dt
    from ..lang import Dim
    ir.dim_map["S"] = Dim("S", None)
    seg_beg = ir.input("seg_beg", dt.i32, ("S",), "S")
    seg_beg.where = p.where
    gt["seg_beg"] = seg_beg
    seg_end = ir.input("seg_end", dt.i32, ("S",), "S")
    seg_end.where = p.where
    gt["seg_end"] = seg_end
    k_in = next(g for g in ir.inputs if g.role == "input" and g.dims == ("R", "C"))
    tmp_k = ir.output("tmp_k", k_in.dtype, ("R", "C"), "C")
    tmp_k.where = p.where
    gt["tmp_k"] = tmp_k
    val_ins = [g for g in ir.inputs if g.role == "input" and g.dims == ("R", "C") and g is not k_in]
    if val_ins:
        tmp_v = ir.output("tmp_v", val_ins[0].dtype, ("R", "C"), "C")
        tmp_v.where = p.where
        gt["tmp_v"] = tmp_v
    ir.dim_map["WS"] = Dim("WS", None)
    seg_ws = ir.output("seg_ws", dt.i32, ("WS",), "WS")
    seg_ws.where = p.where
    gt["seg_ws"] = seg_ws
SEGMENTED_RADIX_SORT_DECL = declare(FamilyDecl(
    name="segmented_radix_sort",
    ops=("segmented_radix_sort",),
    allow_inplace=False,
    lower_fn=_lower_segmented_radix_sort,
))
