# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Declaration of the radix_sort family: its operators, the graph flags and its lowering into the program graph."""

from __future__ import annotations

from ..base import dt
from .registry import FamilyDecl, declare

RS_WS_WORDS = 1664            # 4*256 bins + 2*256 portion package + 80 tickets + padding
def _lower_radix_sort(p, ir, gt):
    from ..base import dt
    from ..lang import Dim
    # Key ping-pong scratch + optional value ping-pong scratch + Onesweep workspace & ping-pong look-back buffers
    k_in = next(g for g in ir.inputs if g.role == "input" and g.dims == ("R", "C"))
    tmp_k = ir.output("tmp_k", k_in.dtype, ("R", "C"), "C")
    tmp_k.where = p.where
    gt["tmp_k"] = tmp_k
    val_ins = [g for g in ir.inputs if g.role == "input" and g.dims == ("R", "C") and g is not k_in]
    if val_ins:
        tmp_v = ir.output("tmp_v", val_ins[0].dtype, ("R", "C"), "C")
        tmp_v.where = p.where
        gt["tmp_v"] = tmp_v
    ir.dim_map["WS"] = Dim("WS", RS_WS_WORDS)
    rs_ws = ir.output("rs_ws", dt.i32, ("WS",), "WS")
    rs_ws.where = p.where
    gt["rs_ws"] = rs_ws
    ir.dim_map["LB"] = Dim("LB", None)
    rs_lb0 = ir.output("rs_lb0", dt.i32, ("LB",), "LB")
    rs_lb0.where = p.where
    gt["rs_lb0"] = rs_lb0
    rs_lb1 = ir.output("rs_lb1", dt.i32, ("LB",), "LB")
    rs_lb1.where = p.where
    gt["rs_lb1"] = rs_lb1
RADIX_SORT_DECL = declare(FamilyDecl(
    name="radix_sort",
    ops=("radix_sort",),
    allow_inplace=False,
    lower_fn=_lower_radix_sort,
))
