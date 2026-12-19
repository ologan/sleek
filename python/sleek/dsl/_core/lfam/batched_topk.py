# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Declaration of the batched_topk family: its operators, the graph flags and its lowering into the program graph."""

from __future__ import annotations

from .registry import FamilyDecl, declare

def _lower_batched_topk(p, ir, gt):
    from ..lang import Dim
    ir.dim_map["K"] = Dim("K", None)
    for g in ir.inputs:
        if g.role == "output" and g.dims == ("R", "C"):
            g.dims = ("R", "K")
            g.major = "K"
BATCHED_TOPK_DECL = declare(FamilyDecl(
    name="batched_topk",
    ops=("batched_topk",),
    allow_inplace=False,
    lower_fn=_lower_batched_topk,
))
