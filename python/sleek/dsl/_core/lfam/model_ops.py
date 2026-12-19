# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Declaration of the model_ops family: its operators, the graph flags and its lowering into the program graph."""

from __future__ import annotations

from ..base import EmitError, dt
from ..lang import Dim
from .registry import FamilyDecl, declare

MODEL_OPS = (
    "embed_gather",
    "rms_norm",
    "rope_kv_write",
    "swiglu",
    "residual_add",
    "bf16_gemv",
    "rms_gemv",
    "rms_swiglu_gemv",
    "gemv_residual",
    "argmax_step",
)
def _op_of(prog) -> str:
    nm = getattr(prog, "model_op_name", None)
    if nm is not None:
        return str(nm)
    oop = getattr(prog, "opaque_op", None)
    if oop is not None and hasattr(oop, "op_name"):
        return str(oop.op_name)
    for v, _, _, _ in getattr(prog, "free_stores", ()):
        if v.node.op == "model_op":
            return v.node.attr
    for v in getattr(prog, "values", {}).values():
        if v.node.op == "model_op":
            return v.node.attr
    raise AssertionError("model_ops family without a model_op node")
from ._common import add_dim as _add_dim, add_scalar as _add_s, add_tensor as _add_t
def _lower_model_ops(p, ir, gt):
    op = _op_of(p)
    if op not in MODEL_OPS:
        raise EmitError("E-FAMILY", f"unknown model_op {op!r}", p.where, f"one of {MODEL_OPS}")
    ir.inputs.clear()
    ir.dim_map.clear()
    ir.size_hints.clear()
    w = p.where
    _add_dim(ir, "R")
    _add_dim(ir, "C")
    if op == "embed_gather":
        _add_t(ir, gt, "tokens", dt.i32, ("R",), "input", w)
        _add_t(ir, gt, "table", dt.bf16, ("V", "C"), "input", w)
        _add_t(ir, gt, "out", dt.bf16, ("R", "C"), "output", w)
        _add_s(ir, gt, "t_len", dt.i32, w)
        _add_s(ir, gt, "cols", dt.i32, w)
    elif op == "rms_norm":
        _add_t(ir, gt, "x", dt.bf16, ("R", "C"), "input", w)
        _add_t(ir, gt, "weight", dt.bf16, ("C",), "input", w)
        _add_t(ir, gt, "out", dt.bf16, ("R", "C"), "output", w)
        _add_s(ir, gt, "t_len", dt.i32, w)
        _add_s(ir, gt, "cols", dt.i32, w)
        _add_s(ir, gt, "eps", dt.f32, w)
    elif op == "rope_kv_write":
        _add_t(ir, gt, "q_in", dt.bf16, ("R", "HQD"), "input", w)
        _add_t(ir, gt, "k_in", dt.bf16, ("R", "HKVD"), "input", w)
        _add_t(ir, gt, "v_in", dt.bf16, ("R", "HKVD"), "input", w)
        _add_t(ir, gt, "cos_sin", dt.f32, ("MS", "HD"), "input", w)
        _add_t(ir, gt, "pos_dev", dt.i32, ("P1",), "input", w)
        _add_t(ir, gt, "q_out", dt.bf16, ("R", "HQD"), "output", w)
        _add_t(ir, gt, "k_cache", dt.bf16, ("MS", "HKVD"), "output", w)
        _add_t(ir, gt, "v_cache", dt.bf16, ("MS", "HKVD"), "output", w)
        _add_s(ir, gt, "t_len", dt.i32, w)
        _add_s(ir, gt, "h_q", dt.i32, w)
        _add_s(ir, gt, "h_kv", dt.i32, w)
        _add_s(ir, gt, "head_dim", dt.i32, w)
        _add_s(ir, gt, "interleaved", dt.i32, w)
    elif op == "swiglu":
        _add_t(ir, gt, "gate", dt.bf16, ("R", "C"), "input", w)
        _add_t(ir, gt, "up", dt.bf16, ("R", "C"), "input", w)
        _add_t(ir, gt, "out", dt.bf16, ("R", "C"), "output", w)
        _add_s(ir, gt, "t_len", dt.i32, w)
        _add_s(ir, gt, "cols", dt.i32, w)
    elif op == "residual_add":
        _add_t(ir, gt, "a", dt.bf16, ("R", "C"), "input", w)
        _add_t(ir, gt, "b", dt.bf16, ("R", "C"), "input", w)
        _add_t(ir, gt, "out", dt.bf16, ("R", "C"), "output", w)
        _add_s(ir, gt, "t_len", dt.i32, w)
        _add_s(ir, gt, "cols", dt.i32, w)
    elif op == "bf16_gemv":
        _add_t(ir, gt, "x", dt.bf16, ("R1", "K"), "input", w)
        _add_t(ir, gt, "w", dt.bf16, ("N", "K"), "input", w)
        _add_t(ir, gt, "y", dt.bf16, ("R1", "N"), "output", w)
        _add_s(ir, gt, "n_dim", dt.i32, w)
        _add_s(ir, gt, "k_dim", dt.i32, w)
    elif op == "rms_gemv":
        _add_t(ir, gt, "x", dt.bf16, ("R1", "K"), "input", w)
        _add_t(ir, gt, "rms_w", dt.bf16, ("K",), "input", w)
        _add_t(ir, gt, "w", dt.bf16, ("N", "K"), "input", w)
        _add_t(ir, gt, "y", dt.bf16, ("R1", "N"), "output", w)
        _add_s(ir, gt, "n_dim", dt.i32, w)
        _add_s(ir, gt, "k_dim", dt.i32, w)
        _add_s(ir, gt, "eps", dt.f32, w)
    elif op == "rms_swiglu_gemv":
        _add_t(ir, gt, "x", dt.bf16, ("R1", "K"), "input", w)
        _add_t(ir, gt, "rms_w", dt.bf16, ("K",), "input", w)
        _add_t(ir, gt, "w_gu", dt.bf16, ("N2", "K"), "input", w)
        _add_t(ir, gt, "y", dt.bf16, ("R1", "N"), "output", w)
        _add_s(ir, gt, "inter_dim", dt.i32, w)
        _add_s(ir, gt, "k_dim", dt.i32, w)
        _add_s(ir, gt, "eps", dt.f32, w)
    elif op == "gemv_residual":
        _add_t(ir, gt, "x", dt.bf16, ("R1", "K"), "input", w)
        _add_t(ir, gt, "w", dt.bf16, ("N", "K"), "input", w)
        _add_t(ir, gt, "residual", dt.bf16, ("R1", "N"), "input", w)
        _add_t(ir, gt, "y", dt.bf16, ("R1", "N"), "output", w)
        _add_s(ir, gt, "n_dim", dt.i32, w)
        _add_s(ir, gt, "k_dim", dt.i32, w)
    elif op == "argmax_step":
        _add_t(ir, gt, "logits", dt.bf16, ("R1", "V"), "input", w)
        _add_t(ir, gt, "cur_tok", dt.i32, ("P1",), "output", w)
        _add_t(ir, gt, "pos_dev", dt.i32, ("P1",), "output", w)
        _add_t(ir, gt, "out_tokens", dt.i32, ("MO",), "output", w)
        _add_s(ir, gt, "vocab_size", dt.i32, w)
        _add_s(ir, gt, "max_out", dt.i32, w)
MODEL_OPS_DECL = declare(FamilyDecl(
    name="model_ops",
    ops=("model_op",),
    lower_fn=_lower_model_ops,
))
