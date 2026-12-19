# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Declaration of the grouped_gemm family: its operators, the graph flags and its lowering into the program graph."""

from __future__ import annotations

from ..base import dt
from .registry import FamilyDecl, declare

def grouped_precision(raw) -> str:
    """Decode ``grouped_matmul`` precision attribute (legacy ``bool`` or ``'mxfp4'``/``'nvfp4'``)."""
    if isinstance(raw, str):
        return raw
    return "mxfp8" if raw else "bf16"


def _lower_grouped_gemm(p, ir, gt):
    from .. import expr as _expr
    from ..base import dt
    from ..lang import Dim
    gg_node = next(n for v in p.values.values() for n in _expr.nodes_of(v.node) if n.op == "grouped_matmul")
    gg_mode, _, gg_raw = gg_node.attr
    gg_prec = grouped_precision(gg_raw)
    gg_bs = gg_prec in ("mxfp8", "mxfp4", "nvfp4")
    gg_b_dt = dt.e2m1 if gg_prec in ("mxfp4", "nvfp4") else (dt.e4m3 if gg_prec == "mxfp8" else dt.bf16)
    # Re-order ir.inputs to match k_grouped: a, [a_sf,] b, [b_sf,] offsets, [pre,] y
    a_g = next(g for g in ir.inputs if g.role == "input")
    out_gs = [g for g in ir.inputs if g.role == "output"]
    ir.inputs.clear()
    ir.inputs.append(a_g)
    ir.dim_map["N"] = Dim("N", None)
    ir.dim_map["E1"] = Dim("E1", None)
    if gg_mode in ("var_m", "var_m_nn"):
        if gg_mode == "var_m":
            ir.dim_map["EN"] = Dim("EN", None)
            if gg_bs:
                ir.dim_map["KS"] = Dim("KS", None)
                a_sf = ir.input("a_sf", dt.u8, ("R", "KS"), "KS")
                a_sf.where = p.where
                gt["a_sf"] = a_sf
            b_g = ir.input("b", gg_b_dt, ("EN", "C"), "C")
            b_g.where = p.where
            gt["b"] = b_g
            if gg_bs:
                b_sf = ir.input("b_sf", dt.u8, ("EN", "KS"), "KS")
                b_sf.where = p.where
                gt["b_sf"] = b_sf
        else:
            ir.dim_map["EK"] = Dim("EK", None)
            b_g = ir.input("b", dt.bf16, ("EK", "N"), "N")
            b_g.where = p.where
            gt["b"] = b_g
        off_g = ir.input("offsets", dt.i32, ("E1",), "E1")
        off_g.where = p.where
        gt["offsets"] = off_g
        for og in out_gs:
            og.dims = ("R", "N")
            og.major = "N"
            ir.inputs.append(og)
    else:
        ir.dim_map["EM"] = Dim("EM", None)
        if gg_bs:
            ir.dim_map["RS"] = Dim("RS", None)
            a_sf = ir.input("a_sf", dt.u8, ("RS", "C"), "C")
            a_sf.where = p.where
            gt["a_sf"] = a_sf
        b_g = ir.input("b", gg_b_dt, ("R", "N"), "N")
        b_g.where = p.where
        gt["b"] = b_g
        if gg_bs:
            b_sf = ir.input("b_sf", dt.u8, ("RS", "N"), "N")
            b_sf.where = p.where
            gt["b_sf"] = b_sf
        off_g = ir.input("offsets", dt.i32, ("E1",), "E1")
        off_g.where = p.where
        gt["offsets"] = off_g
        for og in out_gs:
            og.dims = ("EM", "N")
            og.major = "N"
            ir.inputs.append(og)
GROUPED_GEMM_DECL = declare(FamilyDecl(
    name="grouped_gemm",
    ops=("grouped_matmul",),
    allow_inplace=False,
    lower_fn=_lower_grouped_gemm,
))
