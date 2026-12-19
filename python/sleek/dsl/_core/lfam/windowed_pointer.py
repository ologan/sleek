# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Declaration of the windowed_pointer family: its operators, the graph flags and its lowering into the program graph."""

from __future__ import annotations

from ..base import EmitError, dt
from ..lang import Dim
from .registry import FamilyDecl, declare

POINTER_OPS = ("forward", "query", "key", "merge", "tiled_forward", "tiled_query", "tiled_key")
_VALID_TILES = ((16, 32), (32, 32), (16, 64), (32, 64), (64, 64))
_VALID_DELTAS = ("bf16_pair", "bf16")
def is_tiled_op(op: str) -> bool:
    return op.startswith("tiled_")
def parse_tiled_op(op: str) -> tuple[str, int, int, str, bool]:
    """Parse ``tiled_<mode>[:<bq>x<bk>:<delta>]`` -> ``(mode, bq, bk, delta, is_dyn)``."""
    if op in ("tiled_forward", "tiled_query", "tiled_key"):
        return op[len("tiled_"):], 32, 32, "bf16_pair", False
    if not op.startswith("tiled_") or ":" not in op:
        raise EmitError("E-FAMILY", f"unknown windowed_pointer op {op!r}", None, f"one of {POINTER_OPS}")
    head, dims, delta = op.split(":", 2)
    mode = head[len("tiled_"):]
    bq_s, bk_s = dims.split("x", 1)
    bq, bk = int(bq_s), int(bk_s)
    if mode not in ("forward", "query", "key") or (bq, bk) not in _VALID_TILES or delta not in _VALID_DELTAS:
        raise EmitError("E-FAMILY", f"invalid tiled windowed_pointer op {op!r}", None, "valid mode/tile/delta")
    return mode, bq, bk, delta, True


def encode_tiled_op(mode: str, bq: int, bk: int, delta: str) -> str:
    """Return the static catalog op name for default ``(32, 32, 'bf16_pair')`` or canonical dynamic op string."""
    if mode not in ("forward", "query", "key"):
        raise ValueError(f"unsupported tiled pointer mode {mode!r}")
    if (int(bq), int(bk)) not in _VALID_TILES:
        raise ValueError(f"unsupported tiled pointer tile {(bq, bk)!r}; expected one of {_VALID_TILES}")
    if delta not in _VALID_DELTAS:
        raise ValueError(f"unsupported tiled pointer delta {delta!r}; expected one of {_VALID_DELTAS}")
    if (int(bq), int(bk)) == (32, 32) and delta == "bf16_pair":
        return f"tiled_{mode}"
    return f"tiled_{mode}:{int(bq)}x{int(bk)}:{delta}"
def _op_of(prog) -> str:
    for v, _, _, _ in getattr(prog, "free_stores", ()):
        if v.node.op == "windowed_pointer":
            return v.node.attr
    for v in getattr(prog, "values", {}).values():
        if v.node.op == "windowed_pointer":
            return v.node.attr
    raise AssertionError("windowed_pointer family without a windowed_pointer node")
from ._common import add_dim as _add_dim, add_scalar as _add_s, add_tensor as _add_t
def _lower_windowed_pointer(p, ir, gt):
    op = _op_of(p)
    if op not in POINTER_OPS and not is_tiled_op(op):
        raise EmitError("E-FAMILY", f"unknown windowed_pointer op {op!r}", p.where, f"one of {POINTER_OPS}")
    mode_base = parse_tiled_op(op)[0] if is_tiled_op(op) else op
    ir.inputs.clear()
    ir.dim_map.clear()
    ir.size_hints.clear()
    w = p.where
    _add_dim(ir, "R")
    _add_dim(ir, "C")
    if mode_base == "forward":
        _add_t(ir, gt, "qk", dt.bf16, ("R", "D256"), "input", w)
        _add_t(ir, gt, "sink", dt.f32, ("D128",), "input", w)
        _add_t(ir, gt, "ids", dt.i64, ("R",), "input", w)
        _add_t(ir, gt, "targets", dt.i64, ("R",), "input", w)
        _add_t(ir, gt, "segments", dt.i32, ("R",), "input", w)
        _add_t(ir, gt, "stats", dt.f32, ("R", "K4"), "output", w)
        _add_dim(ir, "D256", 256)
        _add_dim(ir, "D128", 128)
        _add_dim(ir, "K4", 4)
        _add_s(ir, gt, "seq_len", dt.i32, w)
        _add_s(ir, gt, "window", dt.i32, w)
        _add_s(ir, gt, "eos", dt.i64, w)
    elif mode_base == "query":
        _add_t(ir, gt, "qk", dt.bf16, ("R", "D256"), "input", w)
        _add_t(ir, gt, "sink", dt.f32, ("D128",), "input", w)
        _add_t(ir, gt, "ids", dt.i64, ("R",), "input", w)
        _add_t(ir, gt, "targets", dt.i64, ("R",), "input", w)
        _add_t(ir, gt, "segments", dt.i32, ("R",), "input", w)
        _add_t(ir, gt, "stats", dt.f32, ("R", "K4"), "input", w)
        _add_t(ir, gt, "post", dt.f32, ("R", "K2"), "input", w)
        _add_t(ir, gt, "dnorm", dt.f32, ("R", "D256"), "output", w)
        _add_t(ir, gt, "part", dt.f32, ("R", "D128"), "output", w)
        _add_dim(ir, "D256", 256)
        _add_dim(ir, "D128", 128)
        _add_dim(ir, "K4", 4)
        _add_dim(ir, "K2", 2)
        _add_s(ir, gt, "inv_m", dt.f32, w)
        _add_s(ir, gt, "seq_len", dt.i32, w)
        _add_s(ir, gt, "window", dt.i32, w)
        _add_s(ir, gt, "eos", dt.i64, w)
    elif mode_base == "key":
        _add_t(ir, gt, "qk", dt.bf16, ("R", "D256"), "input", w)
        _add_t(ir, gt, "ids", dt.i64, ("R",), "input", w)
        _add_t(ir, gt, "targets", dt.i64, ("R",), "input", w)
        _add_t(ir, gt, "segments", dt.i32, ("R",), "input", w)
        _add_t(ir, gt, "stats", dt.f32, ("R", "K4"), "input", w)
        _add_t(ir, gt, "post", dt.f32, ("R", "K2"), "input", w)
        _add_t(ir, gt, "dnorm", dt.f32, ("R", "D256"), "output", w)
        _add_dim(ir, "D256", 256)
        _add_dim(ir, "K4", 4)
        _add_dim(ir, "K2", 2)
        _add_s(ir, gt, "inv_m", dt.f32, w)
        _add_s(ir, gt, "seq_len", dt.i32, w)
        _add_s(ir, gt, "window", dt.i32, w)
        _add_s(ir, gt, "eos", dt.i64, w)
    elif op == "merge":
        _add_t(ir, gt, "part", dt.f32, ("R", "D128"), "input", w)
        _add_t(ir, gt, "dsink", dt.f32, ("D128",), "output", w)
        _add_dim(ir, "D128", 128)
WINDOWED_POINTER_DECL = declare(FamilyDecl(
    name="windowed_pointer",
    ops=("windowed_pointer",),
    lower_fn=_lower_windowed_pointer,
))
