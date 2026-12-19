# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Declaration of the muon_arena family: its operators, the graph flags and its lowering into the program graph."""

from __future__ import annotations

from ..base import EmitError, dt
from ..lang import Dim
from .registry import FamilyDecl, declare

MUON_OPS = (
    "elem_ema_partial",
    "elem_tentative_partial",
    "elem_tentative_norm",
    "elem_publish",
    "elem_publish_recompute",
    "norm_first",
    "norm_last",
    "tiled_tentative_norm",
    "tiled_publish_recompute",
    "pack",
    "neuron_norm_first",
    "neuron_norm_last",
    "diagonal_add",
)
def _op_of(prog) -> str:
    for v, _, _, _ in getattr(prog, "free_stores", ()):
        if v.node.op == "muon_arena":
            return v.node.attr
    for v in getattr(prog, "values", {}).values():
        if v.node.op == "muon_arena":
            return v.node.attr
    raise AssertionError("muon_arena family without a muon_arena node")
from ._common import add_dim as _add_dim, add_scalar as _add_s, add_tensor as _add_t
def _lower_muon_arena(p, ir, gt):
    op = _op_of(p)
    if op not in MUON_OPS:
        raise EmitError("E-FAMILY", f"unknown muon_arena op {op!r}", p.where, f"one of {MUON_OPS}")
    ir.inputs.clear()
    ir.dim_map.clear()
    ir.size_hints.clear()
    w = p.where
    _add_dim(ir, "R")
    _add_dim(ir, "C")
    if op == "elem_ema_partial":
        _add_t(ir, gt, "g", dt.bf16, ("T",), "input", w)
        _add_t(ir, gt, "m", dt.f32, ("T",), "output", w)
        _add_t(ir, gt, "partial", dt.f32, ("R", "P"), "output", w)
        _add_t(ir, gt, "desc", dt.i64, ("R", "D4"), "input", w)
        _add_dim(ir, "D4", 4)
        _add_s(ir, gt, "small", dt.i32, w)
        _add_s(ir, gt, "large", dt.i32, w)
        _add_s(ir, gt, "beta", dt.f32, w)
        _add_s(ir, gt, "omb", dt.f32, w)
        _add_s(ir, gt, "nesterov", dt.i32, w)
    elif op == "elem_tentative_partial":
        _add_t(ir, gt, "w", dt.f32, ("T",), "input", w)
        _add_t(ir, gt, "x", dt.bf16, ("R", "N"), "input", w)
        _add_t(ir, gt, "temp", dt.f32, ("R", "N"), "output", w)
        _add_t(ir, gt, "partial", dt.f32, ("R", "P"), "output", w)
        _add_t(ir, gt, "norms", dt.f32, ("R", "K3"), "input", w)
        _add_t(ir, gt, "radii", dt.f32, ("NR",), "input", w)
        _add_t(ir, gt, "scalars", dt.f32, ("K3",), "input", w)
        _add_t(ir, gt, "desc", dt.i64, ("R", "D4"), "input", w)
        _add_dim(ir, "K3", 3)
        _add_dim(ir, "D4", 4)
        _add_s(ir, gt, "small", dt.i32, w)
        _add_s(ir, gt, "large", dt.i32, w)
        _add_s(ir, gt, "multiplier", dt.f32, w)
        _add_s(ir, gt, "spectral", dt.f32, w)
    elif op in ("elem_tentative_norm", "tiled_tentative_norm"):
        _add_t(ir, gt, "w", dt.f32, ("T",), "input", w)
        _add_t(ir, gt, "x", dt.bf16, ("R", "N"), "input", w)
        _add_t(ir, gt, "partial", dt.f32, ("R", "P"), "output", w)
        _add_t(ir, gt, "norms", dt.f32, ("R", "K3"), "input", w)
        _add_t(ir, gt, "radii", dt.f32, ("NR",), "input", w)
        _add_t(ir, gt, "scalars", dt.f32, ("K3",), "input", w)
        _add_t(ir, gt, "desc", dt.i64, ("R", "D4"), "input", w)
        _add_dim(ir, "K3", 3)
        _add_dim(ir, "D4", 4)
        _add_s(ir, gt, "small", dt.i32, w)
        _add_s(ir, gt, "large", dt.i32, w)
        _add_s(ir, gt, "multiplier", dt.f32, w)
        _add_s(ir, gt, "spectral", dt.f32, w)
    elif op == "elem_publish":
        _add_t(ir, gt, "w", dt.f32, ("T",), "output", w)
        _add_t(ir, gt, "p", dt.bf16, ("T",), "output", w)
        _add_t(ir, gt, "temp", dt.f32, ("R", "N"), "input", w)
        _add_t(ir, gt, "norms", dt.f32, ("R", "K3"), "input", w)
        _add_t(ir, gt, "radii", dt.f32, ("NR",), "input", w)
        _add_t(ir, gt, "desc", dt.i64, ("R", "D4"), "input", w)
        _add_dim(ir, "K3", 3)
        _add_dim(ir, "D4", 4)
        _add_s(ir, gt, "small", dt.i32, w)
        _add_s(ir, gt, "large", dt.i32, w)
    elif op in ("elem_publish_recompute", "tiled_publish_recompute"):
        _add_t(ir, gt, "w", dt.f32, ("T",), "output", w)
        _add_t(ir, gt, "p", dt.bf16, ("T",), "output", w)
        _add_t(ir, gt, "x", dt.bf16, ("R", "N"), "input", w)
        _add_t(ir, gt, "norms", dt.f32, ("R", "K3"), "input", w)
        _add_t(ir, gt, "radii", dt.f32, ("NR",), "input", w)
        _add_t(ir, gt, "scalars", dt.f32, ("K3",), "input", w)
        _add_t(ir, gt, "desc", dt.i64, ("R", "D4"), "input", w)
        _add_dim(ir, "K3", 3)
        _add_dim(ir, "D4", 4)
        _add_s(ir, gt, "small", dt.i32, w)
        _add_s(ir, gt, "large", dt.i32, w)
        _add_s(ir, gt, "multiplier", dt.f32, w)
        _add_s(ir, gt, "spectral", dt.f32, w)
    elif op == "norm_first":
        _add_t(ir, gt, "x", dt.bf16, ("R", "N"), "input", w)
        _add_t(ir, gt, "partial", dt.f32, ("R", "P"), "output", w)
    elif op == "norm_last":
        _add_t(ir, gt, "partial", dt.f32, ("R", "P"), "input", w)
        _add_t(ir, gt, "norms", dt.f32, ("R", "K3"), "output", w)
        _add_dim(ir, "K3", 3)
        _add_s(ir, gt, "index", dt.i32, w)
    elif op == "pack":
        _add_t(ir, gt, "m", dt.f32, ("T",), "input", w)
        _add_t(ir, gt, "g", dt.bf16, ("T",), "input", w)
        _add_t(ir, gt, "x", dt.bf16, ("R", "N"), "output", w)
        _add_t(ir, gt, "norms", dt.f32, ("R", "K3"), "input", w)
        _add_t(ir, gt, "desc", dt.i64, ("R", "D4"), "input", w)
        _add_t(ir, gt, "neuron", dt.f32, ("RB", "LB"), "input", w)
        _add_dim(ir, "K3", 3)
        _add_dim(ir, "D4", 4)
        _add_s(ir, gt, "small", dt.i32, w)
        _add_s(ir, gt, "large", dt.i32, w)
        _add_s(ir, gt, "beta", dt.f32, w)
        _add_s(ir, gt, "omb", dt.f32, w)
        _add_s(ir, gt, "nesterov", dt.i32, w)
        _add_s(ir, gt, "use_neuron", dt.i32, w)
    elif op == "neuron_norm_first":
        _add_t(ir, gt, "m", dt.f32, ("T",), "input", w)
        _add_t(ir, gt, "g", dt.bf16, ("T",), "input", w)
        _add_t(ir, gt, "neuron", dt.f32, ("R", "L"), "output", w)
        _add_t(ir, gt, "desc", dt.i64, ("R", "D4"), "input", w)
        _add_dim(ir, "D4", 4)
        _add_s(ir, gt, "small", dt.i32, w)
        _add_s(ir, gt, "large", dt.i32, w)
        _add_s(ir, gt, "beta", dt.f32, w)
        _add_s(ir, gt, "omb", dt.f32, w)
        _add_s(ir, gt, "nesterov", dt.i32, w)
    elif op == "neuron_norm_last":
        _add_t(ir, gt, "neuron", dt.f32, ("R", "L"), "input", w)
        _add_t(ir, gt, "norms", dt.f32, ("R", "K3"), "output", w)
        _add_dim(ir, "K3", 3)
    elif op == "diagonal_add":
        _add_t(ir, gt, "x", dt.bf16, ("R", "N"), "output", w)
        _add_s(ir, gt, "n", dt.i32, w)
        _add_s(ir, gt, "alpha", dt.f32, w)
MUON_ARENA_DECL = declare(FamilyDecl(
    name="muon_arena",
    ops=("muon_arena",),
    lower_fn=_lower_muon_arena,
))
