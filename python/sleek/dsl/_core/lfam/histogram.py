# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Declaration of the histogram family: its operators, the graph flags and its lowering into the program graph."""

from __future__ import annotations

from ..base import dt
from .registry import FamilyDecl, declare

def _lower_histogram(p, ir, gt):
    if p.pins.get("hist.mode", (None,))[0] == "global":
        from ..base import dt
        from ..lang import Dim
        ir.dim_map["W"] = Dim("W", None)
        priv = ir.output("priv", dt.i32, ("W",), "W")
        priv.where = p.where
        gt["priv"] = priv
HISTOGRAM_DECL = declare(FamilyDecl(
    name="histogram",
    ops=("histogram",),
    state_workspace=False,
    allow_inplace=False,
    lower_fn=_lower_histogram,
))
