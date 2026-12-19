# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Declaration of the anvil_bank family: its operators, the graph flags and its lowering into the program graph."""

from __future__ import annotations

from ..base import EmitError, dt
from ..lang import Dim
from .registry import FamilyDecl, declare

ANVIL_OPS = ("gather_rails", "mirror", "trace", "normalize", "axpy", "lanes", "ratio", "apply")
def _op_of(prog) -> str:
    for v, _, _, _ in getattr(prog, "free_stores", ()):
        if v.node.op == "anvil_bank":
            return v.node.attr
    for v in getattr(prog, "values", {}).values():
        if v.node.op == "anvil_bank":
            return v.node.attr
    raise AssertionError("anvil_bank family without an anvil_bank node")
from ._common import add_dim as _add_dim, add_scalar as _add_s, add_tensor as _add_t
def _lower_anvil_bank(p, ir, gt):
    op = _op_of(p)
    if op not in ANVIL_OPS:
        raise EmitError("E-FAMILY", f"unknown anvil_bank op {op!r}", p.where, f"one of {ANVIL_OPS}")
    ir.inputs.clear()
    ir.dim_map.clear()
    ir.size_hints.clear()
    w = p.where
    _add_dim(ir, "R")
    _add_dim(ir, "C")
    if op == "gather_rails":
        _add_t(ir, gt, "g", dt.bf16, ("TG",), "input", w)
        _add_t(ir, gt, "f_state", dt.f32, ("TS",), "output", w)
        _add_t(ir, gt, "s_state", dt.f32, ("TS",), "output", w)
        _add_t(ir, gt, "x", dt.bf16, ("R", "MN"), "output", w)
        _add_t(ir, gt, "desc", dt.i64, ("R", "D5"), "input", w)
        _add_t(ir, gt, "cfg", dt.f32, ("CFG",), "input", w)
        _add_dim(ir, "D5", 5)
        _add_s(ir, gt, "m", dt.i32, w)
        _add_s(ir, gt, "n", dt.i32, w)
    elif op == "mirror":
        _add_t(ir, gt, "a", dt.bf16, ("R", "DD"), "output", w)
        _add_s(ir, gt, "d", dt.i32, w)
    elif op == "trace":
        _add_t(ir, gt, "a", dt.bf16, ("R", "DD"), "input", w)
        _add_t(ir, gt, "out_d", dt.f32, ("R",), "output", w)
        _add_s(ir, gt, "d", dt.i32, w)
    elif op == "normalize":
        _add_t(ir, gt, "t", dt.bf16, ("R", "MN"), "output", w)
        _add_t(ir, gt, "den", dt.f32, ("R",), "input", w)
        _add_s(ir, gt, "squared", dt.i32, w)
    elif op == "axpy":
        _add_t(ir, gt, "x", dt.bf16, ("R", "MN"), "input", w)
        _add_t(ir, gt, "y", dt.bf16, ("R", "MN"), "output", w)
        _add_s(ir, gt, "alpha", dt.f32, w)
    elif op == "lanes":
        _add_t(ir, gt, "x", dt.bf16, ("R", "MN"), "input", w)
        _add_t(ir, gt, "e", dt.f32, ("R", "L"), "output", w)
        _add_t(ir, gt, "p", dt.f32, ("R", "L"), "output", w)
        _add_t(ir, gt, "h", dt.f32, ("R", "L"), "output", w)
        _add_t(ir, gt, "cfg", dt.f32, ("CFG",), "input", w)
        _add_s(ir, gt, "m", dt.i32, w)
        _add_s(ir, gt, "n", dt.i32, w)
    elif op == "ratio":
        _add_t(ir, gt, "p", dt.f32, ("R", "L"), "input", w)
        _add_t(ir, gt, "h", dt.f32, ("R", "L"), "input", w)
        _add_t(ir, gt, "r", dt.f32, ("R",), "output", w)
        _add_s(ir, gt, "lane_length", dt.i32, w)
    elif op == "apply":
        _add_t(ir, gt, "wbits", dt.u16, ("TW",), "output", w)
        _add_t(ir, gt, "wmaster", dt.f32, ("TW",), "output", w)
        _add_t(ir, gt, "s_state", dt.f32, ("TS",), "input", w)
        _add_t(ir, gt, "x", dt.bf16, ("R", "MN"), "input", w)
        _add_t(ir, gt, "h", dt.f32, ("R", "L"), "input", w)
        _add_t(ir, gt, "r", dt.f32, ("R",), "input", w)
        _add_t(ir, gt, "desc", dt.i64, ("R", "D5"), "input", w)
        _add_t(ir, gt, "cfg", dt.f32, ("CFG",), "input", w)
        _add_dim(ir, "D5", 5)
        _add_s(ir, gt, "m", dt.i32, w)
        _add_s(ir, gt, "n", dt.i32, w)
        _add_s(ir, gt, "highword", dt.i32, w)
        _add_s(ir, gt, "physical_walk", dt.i32, w)
ANVIL_BANK_DECL = declare(FamilyDecl(
    name="anvil_bank",
    ops=("anvil_bank",),
    lower_fn=_lower_anvil_bank,
))
