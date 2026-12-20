# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared IR builder helpers for family lowering modules (Layer 3)."""
from __future__ import annotations

from ..lang import Dim


def add_dim(ir, name: str, typical=None) -> None:
    if name not in ir.dim_map:
        ir.dim_map[name] = Dim(name, typical)
    if typical is not None:
        ir.size_hints[name] = typical


def add_tensor(ir, gt, name: str, dtype, dims, role: str, where):
    for d in dims:
        add_dim(ir, d)
    g = (ir.input if role == "input" else ir.output)(name, dtype, dims, dims[-1])
    g.where = where
    gt[name] = g
    return g


def add_scalar(ir, gt, name: str, dtype, where):
    g = ir.scalar_input(name, dtype)
    g.where = where
    gt[name] = g
    return g


def op_of(prog, kind: str) -> str:
    """Return the operator attribute string of the first node matching ``kind`` in ``prog``."""
    for v, _, _, _ in getattr(prog, "free_stores", ()):
        if v.node.op == kind:
            return v.node.attr
    for v in getattr(prog, "values", {}).values():
        if v.node.op == kind:
            return v.node.attr
    raise AssertionError(f"{kind} family without a {kind} node")
