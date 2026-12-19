# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Declaration of the dion_bank family: its operators, the graph flags and its lowering into the program graph."""

from __future__ import annotations

from ..base import EmitError, dt
from ..lang import Dim
from .registry import FamilyDecl, declare

DION_OPS = ("accumulate", "select", "gather", "energy", "ratio", "candidate", "latch", "commit", "fallback_copy")
def _op_of(prog) -> str:
    for v, _, _, _ in getattr(prog, "free_stores", ()):
        if v.node.op == "dion_bank":
            return v.node.attr
    for v in getattr(prog, "values", {}).values():
        if v.node.op == "dion_bank":
            return v.node.attr
    raise AssertionError("dion_bank family without a dion_bank node")
from ._common import add_dim as _add_dim, add_scalar as _add_s, add_tensor as _add_t
def _lower_dion_bank(p, ir, gt):
    op = _op_of(p)
    if op not in DION_OPS:
        raise EmitError("E-FAMILY", f"unknown dion_bank op {op!r}", p.where, f"one of {DION_OPS}")
    ir.inputs.clear()
    ir.dim_map.clear()
    ir.size_hints.clear()
    w = p.where
    _add_dim(ir, "R")
    _add_dim(ir, "C")
    if op == "accumulate":
        _add_t(ir, gt, "g", dt.bf16, ("TG",), "input", w)
        _add_t(ir, gt, "m", dt.f32, ("TM",), "input", w)
        _add_t(ir, gt, "a", dt.f32, ("R", "CR"), "output", w)
        _add_t(ir, gt, "partial", dt.f32, ("R", "RP"), "output", w)
        _add_t(ir, gt, "desc", dt.i64, ("R", "D4"), "input", w)
        _add_dim(ir, "D4", 4)
        _add_s(ir, gt, "rows", dt.i32, w)
        _add_s(ir, gt, "cols", dt.i32, w)
    elif op == "select":
        _add_t(ir, gt, "partial", dt.f32, ("R", "RP"), "input", w)
        _add_t(ir, gt, "scores", dt.f32, ("R", "MR"), "output", w)
        _add_t(ir, gt, "indices", dt.i32, ("R", "MK"), "output", w)
        _add_t(ir, gt, "rank", dt.i32, ("R", "MR"), "output", w)
        _add_s(ir, gt, "rows", dt.i32, w)
        _add_s(ir, gt, "parts", dt.i32, w)
        _add_s(ir, gt, "k", dt.i32, w)
        _add_s(ir, gt, "levels", dt.i32, w)
    elif op == "gather":
        _add_t(ir, gt, "a", dt.f32, ("R", "CR"), "input", w)
        _add_t(ir, gt, "indices", dt.i32, ("R", "MK"), "input", w)
        _add_t(ir, gt, "x", dt.bf16, ("R", "KC"), "output", w)
        _add_s(ir, gt, "rows", dt.i32, w)
        _add_s(ir, gt, "cols", dt.i32, w)
        _add_s(ir, gt, "k", dt.i32, w)
    elif op == "energy":
        _add_t(ir, gt, "o", dt.bf16, ("R", "KC"), "input", w)
        _add_t(ir, gt, "v", dt.f32, ("TV",), "input", w)
        _add_t(ir, gt, "indices", dt.i32, ("R", "MK"), "input", w)
        _add_t(ir, gt, "desc", dt.i64, ("R", "D4"), "input", w)
        _add_t(ir, gt, "vn", dt.f32, ("R", "MK"), "output", w)
        _add_t(ir, gt, "u0", dt.f32, ("R", "KC"), "output", w)
        _add_t(ir, gt, "stats", dt.f32, ("R", "K2"), "output", w)
        _add_dim(ir, "D4", 4)
        _add_s(ir, gt, "cols", dt.i32, w)
        _add_s(ir, gt, "k", dt.i32, w)
    elif op == "ratio":
        _add_t(ir, gt, "stats", dt.f32, ("R", "K2"), "input", w)
        _add_t(ir, gt, "ratio", dt.f32, ("R",), "output", w)
        _add_s(ir, gt, "k", dt.i32, w)
    elif op == "candidate":
        _add_t(ir, gt, "w", dt.f32, ("TW",), "input", w)
        _add_t(ir, gt, "p", dt.bf16, ("TW",), "input", w)
        _add_t(ir, gt, "a", dt.f32, ("R", "CR"), "output", w)
        _add_t(ir, gt, "rank", dt.i32, ("R", "MR"), "input", w)
        _add_t(ir, gt, "u0", dt.f32, ("R", "KC"), "input", w)
        _add_t(ir, gt, "ratio", dt.f32, ("R",), "input", w)
        _add_t(ir, gt, "wn", dt.f32, ("R", "CR"), "output", w)
        _add_t(ir, gt, "pn", dt.bf16, ("R", "CR"), "output", w)
        _add_t(ir, gt, "desc", dt.i64, ("R", "D4"), "input", w)
        _add_t(ir, gt, "s", dt.f32, ("S1",), "input", w)
        _add_t(ir, gt, "delta", dt.f32, ("R", "DB4"), "output", w)
        _add_dim(ir, "D4", 4)
        _add_s(ir, gt, "rows", dt.i32, w)
        _add_s(ir, gt, "cols", dt.i32, w)
        _add_s(ir, gt, "multiplier", dt.f32, w)
        _add_s(ir, gt, "factor", dt.f32, w)
        _add_s(ir, gt, "direction_scale", dt.f32, w)
    elif op == "latch":
        _add_t(ir, gt, "checks", dt.i32, ("RG", "C2"), "input", w)
        _add_t(ir, gt, "fault", dt.f32, ("F1",), "output", w)
        _add_s(ir, gt, "regions", dt.i32, w)
    elif op == "commit":
        _add_t(ir, gt, "w", dt.f32, ("TW",), "output", w)
        _add_t(ir, gt, "p", dt.bf16, ("TW",), "output", w)
        _add_t(ir, gt, "m", dt.f32, ("TM",), "output", w)
        _add_t(ir, gt, "v", dt.f32, ("TV",), "output", w)
        _add_t(ir, gt, "wn", dt.f32, ("R", "CR"), "input", w)
        _add_t(ir, gt, "pn", dt.bf16, ("R", "CR"), "input", w)
        _add_t(ir, gt, "a", dt.f32, ("R", "CR"), "input", w)
        _add_t(ir, gt, "vn", dt.f32, ("R", "MK"), "input", w)
        _add_t(ir, gt, "rank", dt.i32, ("R", "MR"), "input", w)
        _add_t(ir, gt, "desc", dt.i64, ("R", "D4"), "input", w)
        _add_t(ir, gt, "checks", dt.i32, ("RG", "C2"), "input", w)
        _add_t(ir, gt, "fault", dt.f32, ("F1",), "input", w)
        _add_t(ir, gt, "age", dt.i32, ("R", "MR"), "output", w)
        _add_t(ir, gt, "count", dt.i32, ("R", "MR"), "output", w)
        _add_dim(ir, "D4", 4)
        _add_s(ir, gt, "rows", dt.i32, w)
        _add_s(ir, gt, "cols", dt.i32, w)
        _add_s(ir, gt, "regions", dt.i32, w)
    elif op == "fallback_copy":
        _add_t(ir, gt, "w", dt.f32, ("TW",), "output", w)
        _add_t(ir, gt, "p", dt.bf16, ("TW",), "output", w)
        _add_t(ir, gt, "m", dt.f32, ("TW",), "output", w)
        _add_t(ir, gt, "v", dt.f32, ("TW",), "output", w)
        _add_t(ir, gt, "fw", dt.f32, ("FN",), "output", w)
        _add_t(ir, gt, "fp", dt.bf16, ("FN",), "input", w)
        _add_t(ir, gt, "fm", dt.f32, ("FN",), "output", w)
        _add_t(ir, gt, "fv", dt.f32, ("FN",), "output", w)
        _add_t(ir, gt, "spans", dt.i32, ("SP", "S2"), "input", w)
        _add_t(ir, gt, "checks", dt.i32, ("RG", "C4"), "input", w)
        _add_t(ir, gt, "fault", dt.f32, ("F1",), "input", w)
        _add_s(ir, gt, "total_n", dt.i32, w)
        _add_s(ir, gt, "num_spans", dt.i32, w)
        _add_s(ir, gt, "commit", dt.i32, w)
        _add_s(ir, gt, "regions", dt.i32, w)
DION_BANK_DECL = declare(FamilyDecl(
    name="dion_bank",
    ops=("dion_bank",),
    lower_fn=_lower_dion_bank,
))
