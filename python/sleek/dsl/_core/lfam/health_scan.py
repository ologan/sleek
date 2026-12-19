# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Declaration of the health_scan, health_merge family: its operators, the graph flags and its lowering into the program graph."""

from __future__ import annotations

from .registry import FamilyDecl, declare

def _lower_health_scan(p, ir, gt):
    from ..base import dt
    from ..lang import Dim
    ir.dim_map["Q"] = Dim("Q", 4)
    ir.size_hints["Q"] = 4
    for g in ir.inputs:
        if g.role == "output" and g.dims == ("R", "C"):
            g.dims = ("R", "Q")
            g.major = "Q"
    ir.dim_map["P"] = Dim("P", None)
    ptrs_g = ir.input("ptrs", dt.i64, ("P",), "P")
    ptrs_g.where = p.where
    gt["ptrs"] = ptrs_g
    ir.dim_map["RM"] = Dim("RM", None)
    rm_g = ir.input("region_meta", dt.i32, ("RM",), "RM")
    rm_g.where = p.where
    gt["region_meta"] = rm_g
    ir.dim_map["ST"] = Dim("ST", None)
    st_g = ir.input("span_table", dt.i32, ("ST",), "ST")
    st_g.where = p.where
    gt["span_table"] = st_g
def _lower_health_merge(p, ir, gt):
    from ..base import dt
    from ..lang import Dim
    ir.dim_map["Q"] = Dim("Q", 4)
    ir.size_hints["Q"] = 4
    for g in ir.inputs:
        if g.role == "output" and g.dims == ("R", "C"):
            g.dims = ("R", "Q")
            g.major = "Q"
    ir.dim_map["P"] = Dim("P", None)
    part_g = ir.input("partials", dt.i32, ("P", "Q"), "Q")
    part_g.where = p.where
    gt["partials"] = part_g
HEALTH_SCAN_DECL = declare(FamilyDecl(
    name="health_scan",
    ops=("health_scan",),
    lower_fn=_lower_health_scan,
))
HEALTH_MERGE_DECL = declare(FamilyDecl(
    name="health_merge",
    ops=("health_merge",),
    lower_fn=_lower_health_merge,
))
