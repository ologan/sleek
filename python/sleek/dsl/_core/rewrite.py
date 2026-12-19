# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Four-licence declarative expression/program rewriter.

Licences:
  1. EXACT           - mathematically bit-identical under IEEE-754 for all bit patterns (including NaN/-0.0).
  2. PLAN_ORDER      - controlled by a plan field (bits-affecting lowerings are non-removable).
  3. BIT_EXACT_PROOF - proved bit-neutral by the exact interpreter (``prove_bit_exact``).
  4. OPT_CONTRACT    - permitted ONLY when the program text explicitly declares the named contract.

Guardrails (Owner + Plan Review):
  - Default ``rewrite.rules`` is ``()`` on existing catalogs so zero existing modules move.
  - Contracts come ONLY from program text (``prog.contracts``), never from defaults or selection rules.
  - A declared contract with no rule fired is an ``EmitError("E-CONTRACT", ...)``.
  - Every rewrite run produces a trace surfaced in ``explain()``.

Pure Python (Layer L0).
"""
from __future__ import annotations

import copy
import enum
import math
import struct
from dataclasses import dataclass, field
from typing import Any, Callable

from . import expr as _expr
from .base import EmitError, Where, dt
from .graph.nodes import expr_key, intern_expr
from .graph.program import ProgramGraph


class Licence(str, enum.Enum):
    EXACT = "EXACT"
    PLAN_ORDER = "PLAN_ORDER"
    BIT_EXACT_PROOF = "BIT_EXACT_PROOF"
    OPT_CONTRACT = "OPT_CONTRACT"


@dataclass(frozen=True)
class RewriteRule:
    name: str
    licence: Licence
    apply_node: Callable[[_expr.Node], _expr.Node | None]
    doc: str
    contract_name: str | None = None
    domain: dict[str, Any] | None = None  # structured contract domain metadata (BR)


@dataclass(frozen=True)
class RewriteTraceEntry:
    rule: str
    licence: str
    contract: str | None
    fired: int
    before_hash: str
    after_hash: str


@dataclass(frozen=True)
class RewriteResult:
    traces: tuple[RewriteTraceEntry, ...]
    contracts_declared: tuple[str, ...]
    contracts_fired: tuple[str, ...]
    rewritten_count: int


# --------------------------------------------------------------------------- Bit helpers
def _is_f32_lit(node: _expr.Node, target_val: float) -> bool:
    if node.op != "lit" or not isinstance(node.attr, (int, float)):
        return False
    # Exact FP32 value comparison (sign-sensitive for 0.0)
    b_node = struct.unpack("<I", struct.pack("<f", float(node.attr)))[0]
    b_tgt = struct.unpack("<I", struct.pack("<f", float(target_val)))[0]
    return b_node == b_tgt


def _is_any_zero_lit(node: _expr.Node) -> bool:
    return _is_f32_lit(node, 0.0) or _is_f32_lit(node, -0.0)


# --------------------------------------------------------------------------- Built-in rules
def _rule_where_same_branch(n: _expr.Node) -> _expr.Node | None:
    """EXACT: where(c, x, x) -> x (identical bit pattern for every c, x including NaN and -0.0)."""
    if n.op == "where" and len(n.args) == 3 and expr_key(n.args[1]) == expr_key(n.args[2]):
        return n.args[1]
    return None


def _rule_neg_neg(n: _expr.Node) -> _expr.Node | None:
    """EXACT: neg(neg(x)) -> x (IEEE-754 sign-bit flip is an exact involution, even on NaN and -0.0)."""
    if n.op == "neg" and len(n.args) == 1 and n.args[0].op == "neg" and len(n.args[0].args) == 1:
        return n.args[0].args[0]
    return None


def _rule_finite_algebra(n: _expr.Node) -> _expr.Node | None:
    """OPT_CONTRACT('finite_algebra'): x * 1.0 -> x, 1.0 * x -> x, x + 0.0 -> x, 0.0 + x -> x, x * 0.0 -> 0.0.

    Not IEEE-754 exact in general: fails on NaN (NaN * 0 -> NaN vs 0), +/-inf (inf * 0 -> NaN vs 0),
    and -0.0 (-0.0 + 0.0 -> +0.0 vs -0.0). Legal ONLY under explicit 'finite_algebra' contract!
    """
    if n.op == "mul" and len(n.args) == 2:
        a, b = n.args
        if _is_f32_lit(b, 1.0):
            return a
        if _is_f32_lit(a, 1.0):
            return b
        if _is_any_zero_lit(b):
            return _expr.Node("lit", [], n.dtype, "scalar", 0.0, n.where)
        if _is_any_zero_lit(a):
            return _expr.Node("lit", [], n.dtype, "scalar", 0.0, n.where)
    if n.op == "add" and len(n.args) == 2:
        a, b = n.args
        if _is_any_zero_lit(b):
            return a
        if _is_any_zero_lit(a):
            return b
    if n.op == "sub" and len(n.args) == 2:
        a, b = n.args
        if _is_any_zero_lit(b):
            return a
    return None


# Clean endpoint-pinned Remez cubic for 2^f on f in [0, 1] fitted via scripts/fit_exp2_poly.py.
# Coefficients (IEEE-754 f32 hex): c0=0x3f800000 (1.0), c1=0x3f320755, c2=0x3e67bd33, c3=0x3da04af5.
# P(0)=1.0, P(1)=2.0 exactly in FP32 Horner FMA; max relative error = 1.031e-4 across [0, 1].
EXP2_POLY_COEFFS_HEX: tuple[str, str, str, str] = (
    "0x3f800000",  # c0 = 1.0
    "0x3f320755",  # c1 = 0.695424378
    "0x3e67bd33",  # c2 = 0.226307675
    "0x3da04af5",  # c3 = 0.0782679692
)
EXP2_POLY_COEFFS: tuple[float, float, float, float] = tuple(
    struct.unpack("<f", struct.pack("<I", int(h, 16)))[0] for h in EXP2_POLY_COEFFS_HEX
)


def _lit_f32(val: float, where: Where | None) -> _expr.Node:
    return _expr.Node("lit", [], dt.f32, "scalar", float(val), where)


def _rule_fast_exp(n: _expr.Node) -> _expr.Node | None:
    """OPT_CONTRACT('fast_exp'): rewrite exp(x) / exp2(x) via Sleek's endpoint-pinned Remez cubic exp2_poly(x).

    Domain: finite x in [-80.0, 80.0] (rel_err <= 2e-4 vs f64 exp/exp2).
    Uses pure expression-DAG nodes (``exp2_poly`` is expanded cleanly via Horner FMA on [0, 1] or
    dedicated ``exp2_poly`` node for emitter/interpreter).
    """
    if n.op == "exp" and len(n.args) == 1:
        x = n.args[0]
        # Guard against re-rewriting already expanded nodes
        if n.attr == "fast_exp_done":
            return None
        log2e = _lit_f32(1.4426950408889634, n.where)
        scaled = _expr.Node("mul", [x, log2e], dt.f32, x.kind, None, n.where)
        return _expr.Node("exp2_poly", [scaled], dt.f32, n.kind, EXP2_POLY_COEFFS_HEX, n.where)
    if n.op == "exp2" and len(n.args) == 1:
        x = n.args[0]
        return _expr.Node("exp2_poly", [x], dt.f32, n.kind, EXP2_POLY_COEFFS_HEX, n.where)
    return None


def _rule_fast_rcp(n: _expr.Node) -> _expr.Node | None:
    """OPT_CONTRACT('fast_rcp'): rewrite div(1.0, b) -> rcp_approx(b) and div(a, b) -> mul(a, rcp_approx(b)).

    Domain: finite b with 2^-125 <= |b| <= 2^125 (rcp.approx.ftz.f32 has max rel err <= 2^-22
    and flushes subnormals to signed zero; not IEEE-754 exact in general).
    """
    if n.op == "div" and len(n.args) == 2:
        a, b = n.args
        rcp_b = _expr.Node("rcp_approx", [b], dt.f32, b.kind, None, n.where)
        if _is_f32_lit(a, 1.0):
            return rcp_b
        return _expr.Node("mul", [a, rcp_b], dt.f32, n.kind, None, n.where)
    return None


BUILTIN_RULES: dict[str, RewriteRule] = {
    "where_same_branch": RewriteRule(
        name="where_same_branch",
        licence=Licence.EXACT,
        apply_node=_rule_where_same_branch,
        doc="EXACT: where(c, x, x) -> x (bit-identical for all bit patterns including NaN and -0.0)",
    ),
    "neg_neg": RewriteRule(
        name="neg_neg",
        licence=Licence.EXACT,
        apply_node=_rule_neg_neg,
        doc="EXACT: neg(neg(x)) -> x (exact IEEE-754 sign-bit involution)",
    ),
    "cse_intern": RewriteRule(
        name="cse_intern",
        licence=Licence.BIT_EXACT_PROOF,
        apply_node=lambda _n: None,  # handled at DAG level by intern_expr
        doc="BIT_EXACT_PROOF: hash-consed subexpression sharing with source spans kept outside identity",
    ),
    "finite_algebra": RewriteRule(
        name="finite_algebra",
        licence=Licence.OPT_CONTRACT,
        apply_node=_rule_finite_algebra,
        contract_name="finite_algebra",
        doc="OPT_CONTRACT('finite_algebra'): x*1->x, x+0->x, x-0->x, x*0->0 (assumes finite non-signed-zero inputs)",
        domain={"kind": "finite_no_neg_zero", "finite_only": True, "signed_zero_exact": False, "max_abs_err": 0.0},
    ),
    "fast_exp": RewriteRule(
        name="fast_exp",
        licence=Licence.OPT_CONTRACT,
        apply_node=_rule_fast_exp,
        contract_name="fast_exp",
        doc="OPT_CONTRACT('fast_exp'): exp/exp2 -> endpoint-pinned Remez cubic exp2_poly (rel_err <= 2e-4 on [-80, 80])",
        domain={"kind": "bounded_interval", "lo": -80.0, "hi": 80.0, "max_rel_err": 2.0e-4},
    ),
    "fast_rcp": RewriteRule(
        name="fast_rcp",
        licence=Licence.OPT_CONTRACT,
        apply_node=_rule_fast_rcp,
        contract_name="fast_rcp",
        doc="OPT_CONTRACT('fast_rcp'): div(1,b)->rcp_approx(b), div(a,b)->mul(a,rcp_approx(b)) via rcp.approx.ftz.f32 (rel_err <= 2^-22)",
        domain={"kind": "bounded_nonzero", "min_abs": 2.0 ** -125, "max_abs": 2.0 ** 125, "max_rel_err": 2.0 ** -22},
    ),
    "attn_rescale_skip": RewriteRule(
        name="attn_rescale_skip",
        licence=Licence.OPT_CONTRACT,
        apply_node=lambda _n: None,  # handled at ReduceOp(reduce_op='softmax') level
        contract_name="attn_rescale_skip",
        doc="OPT_CONTRACT('attn_rescale_skip'): online-softmax skips O/d rescale when tile_max <= m_cur + 8.0 (log2 units)",
        domain={
            "kind": "attn_rescale_skip",
            "delta_log2": 8.0,
            "finite_only": True,
            "max_v_abs": 1.0e30,
            "max_o_err": 5.0e-3,
            "max_lse_err": 1.0e-4,
        },
    ),
    "attn_ex2_emu": RewriteRule(
        name="attn_ex2_emu",
        licence=Licence.OPT_CONTRACT,
        apply_node=lambda _n: None,  # handled at ReduceOp(reduce_op='softmax') level
        contract_name="attn_ex2_emu",
        doc="OPT_CONTRACT('attn_ex2_emu'): online-softmax offloads 25% of exp2 lanes (c % 4 == 0) to degree-4 FMA polynomial (max rel err <= 5e-6 on [-126, 127])",
        domain={
            "kind": "attn_ex2_emu",
            "exp_mode": "fma_emu_4",
            "emu_stride": 4,
            "lo_log2": -126.0,
            "hi_log2": 127.0,
            "max_ex2_rel_err": 5.0e-6,
            "finite_only": True,
            "max_v_abs": 1.0e3,
            "max_o_err": 5.0e-3,
            "max_lse_err": 1.0e-5,
        },
    ),
    "attn_ex2_emu_f32x2": RewriteRule(
        name="attn_ex2_emu_f32x2",
        licence=Licence.OPT_CONTRACT,
        apply_node=lambda _n: None,  # handled at ReduceOp(reduce_op='softmax') level
        contract_name="attn_ex2_emu",
        doc="OPT_CONTRACT('attn_ex2_emu'): online-softmax offloads 12.5% of exp2 lanes (4 per 16 on interior chunks) to packed f32x2 degree-3 FMA polynomial (max rel err <= 1.2e-4 on [-126, 127])",
        domain={
            "kind": "attn_ex2_emu",
            "exp_mode": "fma_emu_f32x2",
            "emu_frac": 0.125,
            "lo_log2": -126.0,
            "hi_log2": 127.0,
            "max_ex2_rel_err": 1.2e-4,
            "finite_only": True,
            "max_v_abs": 1.0e3,
            "max_o_err": 5.0e-3,
            "max_lse_err": 1.0e-4,
        },
    ),
    "attn_ex2_emu_f32x2_25": RewriteRule(
        name="attn_ex2_emu_f32x2_25",
        licence=Licence.OPT_CONTRACT,
        apply_node=lambda _n: None,  # handled at ReduceOp(reduce_op='softmax') level
        contract_name="attn_ex2_emu",
        doc="OPT_CONTRACT('attn_ex2_emu'): online-softmax offloads 25% of exp2 lanes (4 per 16 on all chunks) to packed f32x2 degree-3 FMA polynomial (max rel err <= 1.2e-4 on [-126, 127])",
        domain={
            "kind": "attn_ex2_emu",
            "exp_mode": "fma_emu_f32x2_25",
            "emu_frac": 0.25,
            "lo_log2": -126.0,
            "hi_log2": 127.0,
            "max_ex2_rel_err": 1.2e-4,
            "finite_only": True,
            "max_v_abs": 1.0e3,
            "max_o_err": 5.0e-3,
            "max_lse_err": 1.0e-4,
        },
    ),
    "attn_ex2_emu_f32x2_fast": RewriteRule(
        name="attn_ex2_emu_f32x2_fast",
        licence=Licence.OPT_CONTRACT,
        apply_node=lambda _n: None,  # handled at ReduceOp(reduce_op='softmax') level
        contract_name="attn_ex2_emu",
        doc="OPT_CONTRACT('attn_ex2_emu'): online-softmax offloads 12.5% of exp2 lanes (chunks 1 & 2, 16/128 cols) to [0,1) add.rm.ftz.f32x2 + deg-3 minimax Horner + shl/add exponent shift (zero setp/selp/FMUL2; max rel err <= 1.2e-4 on [-126, 127])",
        domain={
            "kind": "attn_ex2_emu",
            "exp_mode": "fma_emu_f32x2_fast",
            "emu_frac": 0.125,
            "lo_log2": -126.0,
            "hi_log2": 127.0,
            "max_ex2_rel_err": 1.2e-4,
            "finite_only": True,
            "max_v_abs": 1.0e3,
            "max_o_err": 5.0e-3,
            "max_lse_err": 1.0e-4,
        },
    ),
    "attn_fast_softmax": RewriteRule(
        name="attn_fast_softmax",
        licence=Licence.OPT_CONTRACT,
        apply_node=lambda _n: None,  # handled at ReduceOp(reduce_op='softmax') level
        contract_name="attn_fast_softmax",
        doc="OPT_CONTRACT('attn_fast_softmax'): raw row_max + fused fma.rn.f32x2(s, scale_log2, -m*scale_log2) + packed f32x2_quad row_sum + reverse causal KV order + rcp.approx.ftz.f32 final 1/d",
        domain={
            "kind": "attn_fast_softmax",
            "fused_scale_sub_fma": True,
            "f32x2_quad_rowsum": True,
            "reverse_causal_kv": True,
            "rcp_approx_inv_d": True,
            "finite_only": True,
            "max_o_err": 5.0e-3,
            "max_lse_err": 1.0e-4,
        },
    ),
    "attn_fixed_shift": RewriteRule(
        name="attn_fixed_shift",
        licence=Licence.OPT_CONTRACT,
        apply_node=lambda _n: None,  # handled at ReduceOp(reduce_op='softmax') level
        contract_name="attn_fixed_shift",
        doc="OPT_CONTRACT('attn_fixed_shift'): fixed-shift streaming softmax skipping running-max sRho sync and all interior tO rescaling (assumes bounded pre-softmax logits)",
        domain={
            "kind": "attn_fixed_shift",
            "fixed_shift_streaming": True,
            "finite_only": True,
            "max_logit_abs": 80.0,
        },
    ),
}

CONTRACT_TO_RULES: dict[str, tuple[str, ...]] = {
    "finite_algebra": ("finite_algebra",),
    "fast_exp": ("fast_exp",),
    "fast_rcp": ("fast_rcp",),
    "attn_rescale_skip": ("attn_rescale_skip",),
    "attn_ex2_emu": ("attn_ex2_emu",),
    "attn_fast_softmax": ("attn_fast_softmax",),
    "attn_fixed_shift": ("attn_fixed_shift",),
}


# --------------------------------------------------------------------------- Bottom-up DAG rewriter
def rewrite_expr(node: _expr.Node, rule: RewriteRule) -> tuple[_expr.Node, int]:
    """Apply ``rule`` bottom-up across an ``expr.Node`` DAG, returning ``(new_node, fire_count)``."""
    if rule.name == "cse_intern":
        tbl: dict[tuple[Any, ...], _expr.Node] = {}
        wmap: dict[tuple[Any, ...], Where | None] = {}
        before_ids: set[int] = set()
        for sub in _expr.nodes_of(node):
            before_ids.add(id(sub))
        new_root, _ = intern_expr(node, table=tbl, where_map=wmap)
        after_ids = {id(sub) for sub in _expr.nodes_of(new_root)}
        saved = max(0, len(before_ids) - len(after_ids))
        return new_root, saved

    fired = 0

    def _go(n: _expr.Node) -> _expr.Node:
        nonlocal fired
        new_args = [_go(a) for a in n.args]
        cur = n if all(a is b for a, b in zip(new_args, n.args)) else _expr.Node(
            n.op, new_args, n.dtype, n.kind, n.attr, n.where,
        )
        rep = rule.apply_node(cur)
        if rep is not None:
            fired += 1
            return rep
        return cur

    return _go(node), fired


def rewrite_program(
    prog: Any,
    *,
    rules: tuple[str, ...] = (),
    contracts: tuple[str, ...] | None = None,
) -> tuple[Any, RewriteResult]:
    """Run the 4-licence rewriter over ``prog`` (pre-selection stage).

    Enforces ALL 4 OPT_CONTRACT guardrails:
      1. Contracts come ONLY from program text (``prog.contracts``).
      2. Requesting an OPT_CONTRACT rule whose contract is not declared raises E-CONTRACT.
      3. Declaring a contract in program text when no rule for that contract fires raises E-CONTRACT.
      4. When ``rules == ()`` and ``prog.contracts == ()``, returns ``prog`` untouched with zero diffs.
    """
    declared = tuple(getattr(prog, "contracts", ()) or ()) if contracts is None else tuple(contracts)
    where = getattr(prog, "where", None)

    # Validate unknown contract names
    for c in declared:
        if c not in CONTRACT_TO_RULES:
            raise EmitError(
                "E-CONTRACT",
                f"unknown contract {c!r} declared on {getattr(prog, 'name', '?')}",
                where,
                f"supported contracts: {sorted(CONTRACT_TO_RULES)}",
            )

    # Assemble active rule list: explicit rewrite.rules + rules authorised by declared contracts
    active_names: list[str] = []
    for rn in rules:
        if rn not in BUILTIN_RULES:
            raise EmitError(
                "E-REWRITE",
                f"unknown rewrite rule {rn!r}",
                where,
                f"supported rules: {sorted(BUILTIN_RULES)}",
            )
        rule = BUILTIN_RULES[rn]
        if rule.licence == Licence.OPT_CONTRACT and rule.contract_name not in declared:
            raise EmitError(
                "E-CONTRACT",
                f"OPT_CONTRACT rule {rn!r} requires program text to declare contract {rule.contract_name!r}",
                where,
                f"declare @kernel(..., contracts=({rule.contract_name!r},)) on the program",
            )
        if rn not in active_names:
            active_names.append(rn)
    for c in declared:
        for rn in CONTRACT_TO_RULES[c]:
            if rn not in active_names:
                active_names.append(rn)

    if not active_names:
        return prog, RewriteResult((), declared, (), 0)

    import dataclasses as _dc
    from .graph.nodes import MapOp, ReduceOp, _restore_spans
    from .softmax_order import SoftmaxOrder

    if isinstance(prog, ProgramGraph):
        cur_g = prog
    elif hasattr(prog, "graph"):
        cur_g = prog.graph
    else:
        cur_g = prog.core

    traces: list[RewriteTraceEntry] = []
    contracts_fired_set: set[str] = set()
    total_fired = 0

    for rn in active_names:
        rule = BUILTIN_RULES[rn]
        before_h = cur_g.structural_hash()
        fired = 0
        span_built: dict[int, _expr.Node] = {}
        new_epi: dict[str, _expr.Node] | None = None
        new_free: dict[str, _expr.Node] | None = None
        new_reduce_orders: dict[str, SoftmaxOrder] | None = None

        if rn == "attn_rescale_skip":
            for op in cur_g.ops:
                if isinstance(op, ReduceOp) and op.reduce_op == "softmax" and op.softmax_order is not None:
                    if new_reduce_orders is None:
                        new_reduce_orders = {}
                    new_reduce_orders[op.op_id] = _dc.replace(op.softmax_order, rescale="rescale_skip")
                    fired += 1
        elif rn == "attn_ex2_emu":
            for op in cur_g.ops:
                if isinstance(op, ReduceOp) and op.reduce_op == "softmax" and op.softmax_order is not None:
                    if op.softmax_order.exp == "hardware":
                        if new_reduce_orders is None:
                            new_reduce_orders = {}
                        new_reduce_orders[op.op_id] = _dc.replace(op.softmax_order, exp="fma_emu_4")
                        fired += 1
                    elif op.softmax_order.exp in ("fma_emu_f32x2", "fma_emu_f32x2_25", "fma_emu_f32x2_fast", "fma_emu_4", "fma_emu_3"):
                        fired += 1
        elif rn in ("attn_ex2_emu_f32x2", "attn_ex2_emu_f32x2_25", "attn_ex2_emu_f32x2_fast"):
            tgt_exp = {
                "attn_ex2_emu_f32x2": "fma_emu_f32x2",
                "attn_ex2_emu_f32x2_25": "fma_emu_f32x2_25",
                "attn_ex2_emu_f32x2_fast": "fma_emu_f32x2_fast",
            }[rn]
            for op in cur_g.ops:
                if isinstance(op, ReduceOp) and op.reduce_op == "softmax" and op.softmax_order is not None:
                    if new_reduce_orders is None:
                        new_reduce_orders = {}
                    new_reduce_orders[op.op_id] = _dc.replace(op.softmax_order, exp=tgt_exp)
                    fired += 1
        elif rn == "attn_fast_softmax":
            for op in cur_g.ops:
                if isinstance(op, ReduceOp) and op.reduce_op == "softmax" and op.softmax_order is not None:
                    if new_reduce_orders is None:
                        new_reduce_orders = {}
                    new_reduce_orders[op.op_id] = _dc.replace(
                        op.softmax_order,
                        row_sum="f32x2_quad",
                        scale="fused_fma",
                        finish="rcp_approx_mul",
                    )
                    fired += 1
        elif rn == "attn_fixed_shift":
            for op in cur_g.ops:
                if isinstance(op, ReduceOp) and op.reduce_op == "softmax" and op.softmax_order is not None:
                    fired += 1
        else:
            for op in cur_g.ops:
                if isinstance(op, MapOp) and op.is_epilogue:
                    if new_epi is None:
                        new_epi = {}
                    for vid, body_n in op.bodies.items():
                        restored = _restore_spans(body_n, cur_g.expr_spans[f"epi:{op.op_id}:{vid}"], span_built)
                        nn, f_cnt = rewrite_expr(restored, rule)
                        new_epi[vid] = nn
                        fired += f_cnt
                elif isinstance(op, MapOp) and not op.is_epilogue:
                    if new_free is None:
                        new_free = {}
                    for vid, body_n in op.bodies.items():
                        restored = _restore_spans(body_n, cur_g.expr_spans[f"free:{vid}"], span_built)
                        nn, f_cnt = rewrite_expr(restored, rule)
                        new_free[vid] = nn
                        fired += f_cnt

        cur_g = cur_g.with_rewritten_bodies(
            new_epi_bodies=new_epi,
            new_free_bodies=new_free,
            new_reduce_orders=new_reduce_orders,
        )
        after_h = cur_g.structural_hash()
        if fired > 0 and rule.contract_name is not None:
            contracts_fired_set.add(rule.contract_name)
        total_fired += fired
        traces.append(RewriteTraceEntry(
            rule=rule.name, licence=rule.licence.value, contract=rule.contract_name,
            fired=fired, before_hash=before_h, after_hash=after_h,
        ))

    # Guardrail #2: every declared contract MUST have at least one rule fire!
    unfired = [c for c in declared if c not in contracts_fired_set]
    if unfired:
        raise EmitError(
            "E-CONTRACT",
            f"declared contract(s) {unfired} on {cur_g.name} had no rewrite rule fire",
            where,
            "remove unused contract(s) or write an expression matching the contract's rewrite rules",
        )

    res = RewriteResult(
        traces=tuple(traces),
        contracts_declared=declared,
        contracts_fired=tuple(sorted(contracts_fired_set)),
        rewritten_count=total_fired,
    )
    # If pre-selection rewrites eliminated all row reductions, refresh family -> "map" before planning/selection!
    if cur_g.family == "row" and not cur_g.reduce_ops():
        cur_g = _dc.replace(cur_g, family="map")
    return cur_g, res
