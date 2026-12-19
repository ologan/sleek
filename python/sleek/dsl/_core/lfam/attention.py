# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Declaration of the attention family: its operators, the graph flags and its lowering into the program graph."""

from __future__ import annotations

from ..base import EmitError, dt
from ..lang import Dim
from ..softmax_order import default_softmax_order_for_op
from .attention_lowp import LOWP_SPECS
from .registry import FamilyDecl, declare

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..softmax_order import SoftmaxOrder

ATTN_OPS = (
    "decode_gqa_split", "decode_gqa_merge",
    *LOWP_SPECS.keys(),
)
def _op_and_order_of(prog) -> tuple[str, SoftmaxOrder | None]:
    oop = getattr(prog, "opaque_op", None)
    if oop is not None and hasattr(oop, "op_name"):
        return str(oop.op_name), getattr(oop, "softmax_order", None)
    for v, _, _, _ in getattr(prog, "free_stores", ()):
        if v.node.op == "attention":
            if isinstance(v.node.attr, tuple):
                return str(v.node.attr[0]), v.node.attr[1]
            return str(v.node.attr), default_softmax_order_for_op(str(v.node.attr))
    for v in getattr(prog, "values", {}).values():
        if v.node.op == "attention":
            if isinstance(v.node.attr, tuple):
                return str(v.node.attr[0]), v.node.attr[1]
            return str(v.node.attr), default_softmax_order_for_op(str(v.node.attr))
    raise AssertionError("attention family without an attention node")
def _op_of(prog) -> str:
    return _op_and_order_of(prog)[0]
from ._common import add_dim as _add_dim, add_scalar as _add_s, add_tensor as _add_t
def _lower_attention(p, ir, gt):
    from ..graph.program import opaque_lowp_spec
    op = _op_of(p)
    spec = opaque_lowp_spec(p)
    if op not in ATTN_OPS and spec is None:
        raise EmitError("E-FAMILY", f"unknown attention op {op!r}", p.where, f"one of {ATTN_OPS}")
    ir.inputs.clear()
    ir.dim_map.clear()
    ir.size_hints.clear()
    w = p.where
    _add_dim(ir, "R")
    _add_dim(ir, "C")
    if op == "decode_gqa_split":
        _add_t(ir, gt, "q", dt.bf16, ("R1", "HQD"), "input", w)
        _add_t(ir, gt, "k_cache", dt.bf16, ("MS", "HKVD"), "input", w)
        _add_t(ir, gt, "v_cache", dt.bf16, ("MS", "HKVD"), "input", w)
        _add_t(ir, gt, "pos_dev", dt.i32, ("P1",), "input", w)
        _add_t(ir, gt, "part_o", dt.f32, ("HQS", "HD"), "output", w)
        _add_t(ir, gt, "part_ml", dt.f32, ("HQS", "C2"), "output", w)
        _add_dim(ir, "C2", 2)
        _add_s(ir, gt, "h_q", dt.i32, w)
        _add_s(ir, gt, "h_kv", dt.i32, w)
        _add_s(ir, gt, "head_dim", dt.i32, w)
        _add_s(ir, gt, "n_splits", dt.i32, w)
        _add_s(ir, gt, "scale", dt.f32, w)
    elif op == "decode_gqa_merge":
        _add_t(ir, gt, "part_o", dt.f32, ("HQS", "HD"), "input", w)
        _add_t(ir, gt, "part_ml", dt.f32, ("HQS", "C2"), "input", w)
        _add_t(ir, gt, "o", dt.bf16, ("R1", "HQD"), "output", w)
        _add_dim(ir, "C2", 2)
        _add_s(ir, gt, "h_q", dt.i32, w)
        _add_s(ir, gt, "head_dim", dt.i32, w)
        _add_s(ir, gt, "n_splits", dt.i32, w)
    elif spec is not None:
        mode = spec["mode"]
        _add_t(ir, gt, "q", spec["q_dt"], ("BT", "HD"), "input", w)
        _add_t(ir, gt, "k", spec["k_dt"], ("BT", "HD"), "input", w)
        _add_t(ir, gt, "v", spec["v_dt"], ("BT", "HD"), "input", w)
        if mode == "forward":
            _add_t(ir, gt, "out", spec["out_dt"], ("BT", "HD"), "output", w)
            _add_t(ir, gt, "lse", dt.f32, ("BH", "T"), "output", w)
            if spec.get("has_mx_row"):
                _add_t(ir, gt, "mx_qr", dt.e4m3, ("BT", "HD"), "output", w)
                _add_t(ir, gt, "mx_sfr", dt.u8, ("SFR",), "output", w)
        elif mode == "dq_saved":
            _add_t(ir, gt, "out", spec["out_dt"], ("BT", "HD"), "input", w)
            _add_t(ir, gt, "lse", dt.f32, ("BH", "T"), "input", w)
            _add_t(ir, gt, "do", spec["do_dt"], ("BT", "HD"), "input", w)
            _add_t(ir, gt, "delta", dt.f32, ("BH", "T"), "output", w)
            if spec.get("has_dq"):
                _add_t(ir, gt, "dq", spec["dq_dt"], ("BT", "HD"), "output", w)
            if spec.get("has_rope"):
                _add_t(ir, gt, "cos", dt.f32, ("T", "D32"), "input", w)
                _add_t(ir, gt, "sin", dt.f32, ("T", "D32"), "input", w)
                _add_dim(ir, "D32", 32)
            if spec.get("has_mx"):
                _add_t(ir, gt, "mx_qr", dt.e4m3, ("BT", "HD3"), "output", w)
                _add_t(ir, gt, "mx_sfr", dt.u8, ("SFR",), "output", w)
                _add_t(ir, gt, "mx_qc", dt.e4m3, ("BT", "HD3"), "output", w)
                _add_t(ir, gt, "mx_sfc", dt.u8, ("SFC",), "output", w)
            if spec.get("has_o_col"):
                _add_t(ir, gt, "o_qc", dt.e4m3, ("BT", "HD"), "output", w)
                _add_t(ir, gt, "o_sc", dt.u8, ("OSC",), "output", w)
            if spec.get("has_qk_rstd"):
                _add_t(ir, gt, "qk_rstd", dt.f32, ("BT", "H2"), "input", w)
        elif mode == "dkdv":
            _add_t(ir, gt, "lse", dt.f32, ("BH", "T"), "input", w)
            _add_t(ir, gt, "do", spec["do_dt"], ("BT", "HD"), "input", w)
            _add_t(ir, gt, "delta", dt.f32, ("BH", "T"), "input", w)
            if spec.get("has_dkdv"):
                _add_t(ir, gt, "dk", spec["dk_dt"], ("BT", "HD"), "output", w)
                _add_t(ir, gt, "dv", spec["dv_dt"], ("BT", "HD"), "output", w)
            if spec.get("has_rope"):
                _add_t(ir, gt, "cos", dt.f32, ("T", "D32"), "input", w)
                _add_t(ir, gt, "sin", dt.f32, ("T", "D32"), "input", w)
                _add_dim(ir, "D32", 32)
            if spec.get("has_mx"):
                _add_t(ir, gt, "mx_qr", dt.e4m3, ("BT", "HD3"), "output", w)
                _add_t(ir, gt, "mx_sfr", dt.u8, ("SFR",), "output", w)
                _add_t(ir, gt, "mx_qc", dt.e4m3, ("BT", "HD3"), "output", w)
                _add_t(ir, gt, "mx_sfc", dt.u8, ("SFC",), "output", w)
            if spec.get("has_dv_gain"):
                _add_t(ir, gt, "dv_gain", dt.f32, ("K1",), "input", w)
                _add_dim(ir, "K1", 1)
            if spec.get("has_qk_rstd"):
                _add_t(ir, gt, "qk_rstd", dt.f32, ("BT", "H2"), "input", w)
        if spec.get("has_bounds"):
            _add_t(ir, gt, "bounds", dt.i32, ("BT", "C2"), "input", w)
            _add_dim(ir, "C2", 2)
        _add_s(ir, gt, "batch_size", dt.i32, w)
        _add_s(ir, gt, "t_len", dt.i32, w)
        _add_s(ir, gt, "h_q", dt.i32, w)
        _add_s(ir, gt, "scale", dt.f32, w)
        if mode != "forward":
            _add_s(ir, gt, "grad_factor", dt.f32, w)
        if spec.get("has_window_scalar"):
            _add_s(ir, gt, "window", dt.i32, w)
ATTENTION_DECL = declare(FamilyDecl(
    name="attention",
    ops=("attention",),
    lower_fn=_lower_attention,
))
