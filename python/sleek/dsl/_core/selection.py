# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unambiguous Kernel Selection Table.

Every ``KernelRule`` carries a predicate ``match(graph, target) -> bool`` with **no priority
field**.  ``select_kernel(graph, target)`` evaluates ALL rules and asserts that **exactly one**
rule matches, raising ``EmitError("E-SELECT", ...)`` on either zero matches (unsupported) or
multiple matches (ambiguity bug in the rule table).

Pure Python (Layer L0).
"""
from __future__ import annotations

from dataclasses import dataclass, replace as _dc_replace
import math
from typing import Any, Callable

from .base import TARGETS, EmitError, Target, dt
from . import expr as _expr
from .graph.lower import ModelOpBinding, PrefillAttnMatch
from .graph.nodes import AttentionOp, FamilyOp, MapOp, ModelMacroOp, ProductOp, ReduceOp, ScanOp, StoreOp
from .graph.program import ProgramGraph


@dataclass(frozen=True)
class KernelRule:
    """One mutually exclusive kernel-selection rule (no priority field by construction)."""

    name: str
    skeleton: str
    plan_schema: str
    match: Callable[[ProgramGraph, Target], bool]
    required_features: tuple[str, ...] = ()
    families: tuple[str, ...] = ()
    doc: str = ""
    binding: Any = None


def _match_prefill_attention_detailed(g: ProgramGraph) -> tuple[PrefillAttnMatch | None, str | None]:
    """Strict complete structural matcher for causal GQA prefill attention.

    Every decl, dtype, parameter order, tensor name, ProductOp operand/gqa/contract,
    MapOp expression tree (where/causal_mask/mul/-inf), ReduceOp(softmax), optional
    round_to(p, bf16), and StoreOp is checked against the kernel's exact template.
    Returns ``(PrefillAttnMatch, None)`` on an exact match, or ``(None, reason)`` naming
    the first differing node/field.
    """
    prods = [op for op in g.ops if isinstance(op, ProductOp) and op.gqa]
    if len(prods) != 2:
        return None, None  # not a two-product GQA graph at all

    p1, p2 = prods
    smax_ops = [op for op in g.ops if isinstance(op, ReduceOp) and op.reduce_op == "softmax"]
    if len(smax_ops) != 1:
        return None, f"expected 1 row_softmax ReduceOp, found {len(smax_ops)}"
    red = smax_ops[0]
    if red.kind != "row":
        return None, f"{red.op_id}: expected row softmax ReduceOp, got kind={red.kind!r}"

    # Decide whether this graph targets TC prefill (has SoftmaxOrder or lse output/store or 3 scalars) or scalar prefill
    decl_by = {d.name: d for d in g.decls}
    tensor_ins = [d for d in g.decls if d.role == "input" and d.kind != "scalar"]
    scalar_ins = [d for d in g.decls if d.role in ("input", "scalar_in") and d.kind == "scalar"]
    outs = [d for d in g.decls if d.role == "output"]
    stores = [op for op in g.ops if isinstance(op, StoreOp)]
    maps = [op for op in g.ops if isinstance(op, MapOp)]

    is_tc = bool(
        red.softmax_order is not None
        or red.lse_out is not None
        or len(outs) >= 2
        or len(scalar_ins) >= 3
    )

    # 1. Exact input tensor declarations: 3 core inputs (Q, K, V) + optional FlexAttention inputs
    _FLEX_TENSORS = frozenset({"kv_num_blocks", "kv_indices", "doc_id", "key_mask", "head_bias", "score_bias"})
    _FLEX_SCALARS = frozenset({
        "batch_size", "bm_b_stride", "bm_h_stride", "n_q_blocks",
        "sb_b_div", "sb_b_stride", "sb_h_stride", "sb_q_stride",
    })
    core_tensor_ins = [d for d in tensor_ins if d.name not in _FLEX_TENSORS]
    flex_tensor_names = {d.name for d in tensor_ins if d.name in _FLEX_TENSORS}
    core_scalar_ins = [s for s in scalar_ins if s.name not in _FLEX_SCALARS]
    flex_scalar_names = {s.name for s in scalar_ins if s.name in _FLEX_SCALARS}

    if len(core_tensor_ins) != 3:
        return None, f"decls: expected 3 tensor inputs (Q, K, V), got {[d.name for d in core_tensor_ins]}"
    dq, dk, dv = core_tensor_ins
    qkv_dt = dq.dtype
    if qkv_dt not in (dt.bf16, dt.f16):
        return None, f"decl {dq.name!r} (Q): expected dtype bfloat16 or float16, got {dq.dtype.name}"
    for role_lbl, td in (("Q", dq), ("K", dk), ("V", dv)):
        if td.dtype != qkv_dt:
            return None, f"decl {td.name!r} ({role_lbl}): expected dtype {qkv_dt.name}, got {td.dtype.name}"
        if len(td.dims) != 3:
            return None, f"decl {td.name!r} ({role_lbl}): expected 3-D tensor, got dims={td.dims!r}"
    t_dim, hq_dim, d_dim = dq.dims
    tkv_dim, hkv_dim, d_k = dk.dims
    tkv_v, hkv_v, d_v = dv.dims
    if d_k != d_dim or d_v != d_dim or tkv_v != tkv_dim or hkv_v != hkv_dim:
        return None, f"decls: incompatible Q/K/V dims ({dq.dims}, {dk.dims}, {dv.dims})"
    for td in (dq, dk, dv):
        if td.contiguous != d_dim:
            return None, f"decl {td.name!r}: must be contiguous along {d_dim!r}, got {td.contiguous!r}"

    has_batched = "batch_size" in flex_scalar_names
    has_block_mask = {"kv_num_blocks", "kv_indices"}.issubset(flex_tensor_names)
    has_doc_mask = "doc_id" in flex_tensor_names
    has_key_mask = "key_mask" in flex_tensor_names
    has_head_bias = "head_bias" in flex_tensor_names
    has_score_bias = "score_bias" in flex_tensor_names
    if (flex_tensor_names & {"kv_num_blocks", "kv_indices"}) and not has_block_mask:
        return None, "decls: block_mask requires both kv_num_blocks and kv_indices"

    # 2. Exact scalar declarations & positional parameter order
    want_scalars = (("q_offset", dt.i32), ("window", dt.i32), ("scale", dt.f32)) if is_tc else (("q_offset", dt.i32), ("scale", dt.f32))
    if len(core_scalar_ins) != len(want_scalars):
        return None, f"decls: expected {len(want_scalars)} scalar inputs {[w[1].name for w in want_scalars]}, got {[s.name for s in core_scalar_ins]}"
    for idx, ((w_role, w_dt), sd) in enumerate(zip(want_scalars, core_scalar_ins)):
        if sd.dtype != w_dt:
            return None, f"decl scalar[{idx}] {sd.name!r} ({w_role}): expected dtype {w_dt.name}, got {sd.dtype.name}"
    if tuple(s.name for s in scalar_ins) != tuple(g.epi_input_order):
        if not (flex_tensor_names or flex_scalar_names):
            return None, f"epi_input_order {g.epi_input_order!r} disagrees with scalar decl order"
    s_qo = core_scalar_ins[0]
    s_win = core_scalar_ins[1] if is_tc else None
    s_scale = core_scalar_ins[2] if is_tc else core_scalar_ins[1]

    # 3. Exact output declarations & dtypes
    if is_tc:
        if len(outs) != 2:
            return None, f"decls: TC prefill requires 2 outputs (o, lse), got {[o.name for o in outs]}"
        do, dlse = outs
        if do.dtype != qkv_dt or do.dims != (t_dim, hq_dim, d_dim):
            return None, f"decl {do.name!r}: expected {qkv_dt.name}[{(t_dim, hq_dim, d_dim)}], got {do.dtype.name}{do.dims}"
        if dlse.dtype != dt.f32 or dlse.dims != (t_dim, hq_dim):
            return None, f"decl {dlse.name!r}: expected F32[{(t_dim, hq_dim)}], got {dlse.dtype.name}{dlse.dims}"
    else:
        if len(outs) != 1:
            return None, f"decls: scalar prefill requires 1 output (o), got {[o.name for o in outs]}"
        do = outs[0]
        dlse = None
        if do.dtype != qkv_dt or do.dims != (t_dim, hq_dim, d_dim):
            return None, f"decl {do.name!r}: expected {qkv_dt.name}[{(t_dim, hq_dim, d_dim)}], got {do.dtype.name}{do.dims}"

    # 4. Validate ProductOp 1 (Q @ K.T)
    if p1.a != dq.name or p1.b != dk.name:
        return None, f"{p1.op_id}: expected matmul({dq.name!r}, {dk.name!r}), got matmul({p1.a!r}, {p1.b!r})"
    if p1.gqa != (hq_dim, hkv_dim) or p1.contract != d_dim:
        return None, f"{p1.op_id}: expected gqa={(hq_dim, hkv_dim)} contract={d_dim!r}, got gqa={p1.gqa} contract={p1.contract!r}"

    # 5. Validate score MapOp: exact `where(causal_mask(s, q_offset[, window]), s * scale, -inf)`
    score_map = next((m for m in maps if red.source in m.bodies), None)
    if score_map is None:
        return None, f"{red.op_id}: missing score MapOp producing {red.source!r}"
    if set(score_map.bodies.keys()) != {red.source}:
        return None, f"{score_map.op_id}: unexpected extra map outputs {sorted(score_map.bodies)}"
    score_body = score_map.bodies[red.source]

    def _is_s_ref(nd: _expr.Node) -> bool:
        return nd.op == "in" and nd.attr in ((0, p1.out), (0, "acc"))

    def _is_param_idx(nd: _expr.Node, want_idx: int) -> bool:
        return nd.op == "param" and nd.attr == want_idx

    if score_body.op != "where" or len(score_body.args) != 3:
        return None, f"{score_map.op_id}:{red.source}: expected where(causal_mask(...), s * scale, -inf), got root op {score_body.op!r} (causal_mask required)"
    cond, then_n, else_n = score_body.args
    if cond.op != "causal_mask":
        return None, f"{score_map.op_id}:{red.source}: expected causal_mask condition in where(...), got {cond.op!r}"
    want_cm_args = 3 if is_tc else 2
    if len(cond.args) != want_cm_args or bool(cond.attr) != is_tc:
        return None, f"{score_map.op_id}:causal_mask: expected {want_cm_args} args (window={'required' if is_tc else 'absent'}), got {len(cond.args)} args"
    if not _is_s_ref(cond.args[0]):
        return None, f"{score_map.op_id}:causal_mask arg 0: expected score input {p1.out!r}, got {cond.args[0].op!r}"
    if not _is_param_idx(cond.args[1], 0):
        return None, f"{score_map.op_id}:causal_mask arg 1: expected scalar param 'q_offset' (slot 0), got {cond.args[1].op}({cond.args[1].attr!r})"
    if is_tc and not _is_param_idx(cond.args[2], 1):
        return None, f"{score_map.op_id}:causal_mask arg 2: expected scalar param 'window' (slot 1), got {cond.args[2].op}({cond.args[2].attr!r})"

    scale_slot = 2 if is_tc else 1
    if then_n.op != "mul" or len(then_n.args) != 2:
        return None, f"{score_map.op_id}:where then-branch: expected s * scale (mul), got {then_n.op!r}"
    t0, t1 = then_n.args
    if not ((_is_s_ref(t0) and _is_param_idx(t1, scale_slot)) or (_is_s_ref(t1) and _is_param_idx(t0, scale_slot))):
        return None, f"{score_map.op_id}:where then-branch: expected exact s * scale, got mul({t0.op}({t0.attr!r}), {t1.op}({t1.attr!r}))"

    if else_n.op != "lit" or not (isinstance(else_n.attr, (int, float)) and math.isinf(else_n.attr) and else_n.attr < 0):
        return None, f"{score_map.op_id}:where else-branch: expected literal -inf, got {else_n.op}({else_n.attr!r})"

    # 6. Validate softmax ReduceOp + optional BF16 round MapOp
    expected_ops = 7 if is_tc else 5
    if is_tc:
        if red.softmax_order is None or red.lse_out is None:
            return None, f"{red.op_id}: TC prefill requires SoftmaxOrder and return_lse=True"
        rmap = next((m for m in maps if m is not score_map and p2.a in m.bodies), None)
        if rmap is None:
            return None, f"{p2.op_id}: TC prefill requires round_to(p, dt.bf16) before P @ V (got input {p2.a!r})"
        if set(rmap.bodies.keys()) != {p2.a}:
            return None, f"{rmap.op_id}: unexpected extra round map outputs {sorted(rmap.bodies)}"
        rbody = rmap.bodies[p2.a]
        if (
            rbody.op != "round"
            or rbody.dtype != qkv_dt
            or len(rbody.args) != 1
            or rbody.args[0].op != "in"
            or rbody.args[0].attr != (0, red.out)
        ):
            return None, f"{rmap.op_id}: expected exact round_to({red.out}, {qkv_dt}), got {rbody.op}({rbody.dtype})"
        p_round_bf16 = True
    else:
        if red.softmax_order is not None or red.lse_out is not None:
            return None, f"{red.op_id}: scalar prefill forbids SoftmaxOrder / return_lse"
        if p2.a != red.out:
            return None, f"{p2.op_id}: scalar prefill expects unrounded {red.out!r} into P @ V, got {p2.a!r}"
        p_round_bf16 = False

    # 7. Validate ProductOp 2 (P @ V)
    if p2.b != dv.name:
        return None, f"{p2.op_id}: expected matmul(p, {dv.name!r}), got matmul({p2.a!r}, {p2.b!r})"
    if p2.gqa != (hq_dim, hkv_dim) or p2.contract != tkv_dim:
        return None, f"{p2.op_id}: expected gqa={(hq_dim, hkv_dim)} contract={tkv_dim!r}, got gqa={p2.gqa} contract={p2.contract!r}"

    # 8. Validate StoreOps and exact total op count (no extra/missing ops)
    o_st = next((st for st in stores if st.dest == do.name), None)
    if o_st is None or o_st.source != p2.out:
        return None, f"stores: expected StoreOp({p2.out!r} -> {do.name!r})"
    lse_st = next((st for st in stores if dlse is not None and st.dest == dlse.name), None)
    if is_tc:
        if lse_st is None or lse_st.source != red.lse_out:
            return None, f"stores: TC prefill requires StoreOp({red.lse_out!r} -> {dlse.name!r})"
        if len(stores) != 2:
            return None, f"stores: expected 2 StoreOps ({do.name}, {dlse.name}), got {len(stores)}"
    else:
        if lse_st is not None or len(stores) != 1:
            return None, f"stores: scalar prefill requires exactly 1 StoreOp ({do.name}), got {len(stores)}"

    if len(g.ops) != expected_ops:
        return None, f"ops: expected exactly {expected_ops} ops, got {len(g.ops)} ({g.op_kinds})"

    # Ensure every referenced value in decls & ops exists in g.values with matching dtype
    for td in g.decls:
        gv = g.values.get(td.name)
        if gv is None or gv.vtype.dtype != td.dtype:
            return None, f"value {td.name!r}: GraphValue missing or dtype mismatch with decl"

    head_dim = g.dim_typ_map().get(d_dim)
    slot_pairs = [
        ("q", dq.name),
        ("k", dk.name),
        ("v", dv.name),
        ("o", do.name),
        ("q_offset", s_qo.name),
        ("scale", s_scale.name),
    ]
    if is_tc:
        slot_pairs.append(("lse", dlse.name))
        slot_pairs.append(("window", s_win.name))
    return (
        PrefillAttnMatch(
            q=dq.name,
            k=dk.name,
            v=dv.name,
            o=do.name,
            lse=dlse.name if is_tc else None,
            gqa=(hq_dim, hkv_dim),
            t_dim=t_dim,
            tkv_dim=tkv_dim,
            d_dim=d_dim,
            head_dim=head_dim,
            softmax_order=red.softmax_order,
            has_causal_mask=True,
            has_window=is_tc,
            p_round_bf16=p_round_bf16,
            is_tc=is_tc,
            scale_param=s_scale.name,
            q_offset_param=s_qo.name,
            window_param=s_win.name if is_tc else None,
            slot_map=tuple(slot_pairs),
            batched=has_batched,
            has_block_mask=has_block_mask,
            has_doc_mask=has_doc_mask,
            has_key_mask=has_key_mask,
            has_head_bias=has_head_bias,
            has_score_bias=has_score_bias,
        ),
        None,
    )


def match_prefill_attention(g: ProgramGraph) -> PrefillAttnMatch | None:
    """Return ``PrefillAttnMatch`` iff ``g`` matches the exact causal GQA prefill template."""
    pm, _ = _match_prefill_attention_detailed(g)
    return pm


def _is_f32_cast_of(nd, name: str, op_kind: str = "in") -> bool:
    return (
        nd.op == "cast"
        and len(nd.args) == 1
        and nd.args[0].op == op_kind
        and isinstance(nd.args[0].attr, tuple)
        and len(nd.args[0].attr) == 2
        and nd.args[0].attr[1] == name
    )


def _is_rms_norm_expr(nd, x_name: str, w_name: str, eps_slot: int) -> bool:
    """Exact match for ``(f32(x) * ex.rsqrt(ex.mean(f32(x) * f32(x), axis=-1) + eps)) * f32(w)``."""
    if nd.op != "mul" or len(nd.args) != 2:
        return False
    lhs, rhs = nd.args
    if not _is_f32_cast_of(rhs, w_name, "col"):
        return False
    if lhs.op != "mul" or len(lhs.args) != 2:
        return False
    xf, rstd = lhs.args
    if not _is_f32_cast_of(xf, x_name, "in"):
        return False
    if rstd.op != "rsqrt" or len(rstd.args) != 1:
        return False
    add_n = rstd.args[0]
    if add_n.op != "add" or len(add_n.args) != 2:
        return False
    rmean_n, eps_n = add_n.args
    if eps_n.op != "param" or eps_n.attr != eps_slot:
        return False
    if rmean_n.op != "rmean" or len(rmean_n.args) != 1:
        return False
    sq = rmean_n.args[0]
    return (
        sq.op == "mul"
        and len(sq.args) == 2
        and _is_f32_cast_of(sq.args[0], x_name, "in")
        and _is_f32_cast_of(sq.args[1], x_name, "in")
    )


def _is_swiglu_expr(nd, g_check, u_check) -> bool:
    """Exact match for ``(g / (1.0 + ex.exp(-g))) * u``."""
    if nd.op != "mul" or len(nd.args) != 2:
        return False
    silu, up = nd.args
    if not u_check(up):
        return False
    if silu.op != "div" or len(silu.args) != 2:
        return False
    g_num, denom = silu.args
    if not g_check(g_num):
        return False
    if denom.op != "add" or len(denom.args) != 2:
        return False
    one_n, exp_n = denom.args
    if one_n.op != "lit" or one_n.attr != 1.0:
        return False
    if exp_n.op != "exp" or len(exp_n.args) != 1:
        return False
    neg_n = exp_n.args[0]
    return neg_n.op == "neg" and len(neg_n.args) == 1 and g_check(neg_n.args[0])


def match_model_op_dataflow(g: ProgramGraph) -> ModelOpBinding | None:
    """Strict structural template matcher for the 8 pure data-flow ``model_ops`` primitives (Step 5b, S5.10b/S5.11b).

    Called EXCLUSIVELY from ``selection.py``; verifies every tensor name, dtype, shape/typical extent,
    op sequence, rounding, and expression tree node.
    """
    from .base import dt
    from .graph.nodes import GatherOp, QuantiseOp, TapOp

    if g.contracts or g.symmetric or g.batch or g.inplace or g.domains:
        return None
    if any(
        k == "schedule"
        or k.startswith(("gemv.", "row.", "reduce.", "map."))
        or k in ("elems_per_thread", "rows_per_cta", "pdl")
        for k in g.pins
    ):
        return None
    if any(isinstance(op, (AttentionOp, ModelMacroOp, ScanOp, FamilyOp, TapOp, QuantiseOp)) for op in g.ops):
        return None

    decls = list(g.decls)
    ins = [d for d in decls if d.role in ("input", "scalar_in")]
    outs = [d for d in decls if d.role == "output"]
    data_ins = [d for d in ins if d.kind == "data"]
    scal_ins = [d for d in ins if d.kind == "scalar"]
    if len(outs) != 1 or outs[0].kind != "data" or outs[0].dtype != dt.bf16 or len(outs[0].dims) != 2:
        return None
    out_d = outs[0]
    dim_typ = g.dim_typ_map()

    # ---- Case A: Multi-stage pre-mapped 2-D products (rms_gemv, rms_swiglu_gemv) — name-invariant
    if _is_pre_mapped_product(g):
        prods = [op for op in g.ops if isinstance(op, ProductOp)]
        maps = [op for op in g.ops if isinstance(op, MapOp)]
        stores = [op for op in g.ops if isinstance(op, StoreOp)]
        if len(prods) != 1 or len(stores) != 1 or len(prods) + len(maps) + len(stores) != len(g.ops):
            return None
        prod, st = prods[0], stores[0]
        if prod.gqa or prod.batched or prod.symmetric or prod.scales:
            return None
        if len(data_ins) != 3 or len(scal_ins) != 1:
            return None
        d_eps = scal_ins[0]
        if d_eps.dtype != dt.f32:
            return None
        if st.dest != out_d.name:
            return None
        d_x, d_rw, d_w = data_ins
        if d_x.dtype != dt.bf16 or d_rw.dtype != dt.bf16 or d_w.dtype != dt.bf16:
            return None
        if len(d_x.dims) != 2 or len(d_rw.dims) != 1 or len(d_w.dims) != 2:
            return None
        r1_dim, k_dim = d_x.dims
        if dim_typ.get(r1_dim) != 1 or d_rw.dims[0] != k_dim or d_w.dims[1] != k_dim:
            return None
        if out_d.dims[0] != r1_dim:
            return None
        pre_map = maps[0]
        if len(pre_map.outputs) != 1:
            return None
        pre_vid = pre_map.outputs[0]
        if prod.a != pre_vid or prod.b != d_w.name:
            return None
        pre_nd = pre_map.bodies[pre_vid]
        if pre_nd.op != "round" or pre_nd.dtype != dt.bf16 or len(pre_nd.args) != 1:
            return None
        if not _is_rms_norm_expr(pre_nd.args[0], d_x.name, d_rw.name, 0):
            return None

        # A1: rms_gemv
        if len(maps) == 1 and out_d.dims[1] == d_w.dims[0] and st.source == prod.out:
            return ModelOpBinding(
                "rms_gemv",
                (d_x.name, d_rw.name, d_w.name, d_eps.name),
                (out_d.name,),
                slot_map=(("x", d_x.name), ("rms_w", d_rw.name), ("w", d_w.name), ("y", out_d.name), ("eps", d_eps.name)),
            )

        # A2: rms_swiglu_gemv
        if len(maps) == 2:
            post_map = maps[1]
            if post_map.inputs != (prod.out,) or len(post_map.outputs) != 1 or st.source != post_map.outputs[0]:
                return None
            post_nd = post_map.bodies[st.source]

            def _is_half_bf16(nd, half_op: str) -> bool:
                return (
                    nd.op == "cast"
                    and len(nd.args) == 1
                    and nd.args[0].op == "round"
                    and nd.args[0].dtype == dt.bf16
                    and len(nd.args[0].args) == 1
                    and nd.args[0].args[0].op == half_op
                    and len(nd.args[0].args[0].args) == 1
                    and nd.args[0].args[0].args[0].op == "in"
                    and nd.args[0].args[0].args[0].attr == (0, prod.out)
                )

            if _is_swiglu_expr(post_nd, lambda n: _is_half_bf16(n, "half_lo"), lambda n: _is_half_bf16(n, "half_hi")):
                return ModelOpBinding(
                    "rms_swiglu_gemv",
                    (d_x.name, d_rw.name, d_w.name, d_eps.name),
                    (out_d.name,),
                    slot_map=(("x", d_x.name), ("rms_w", d_rw.name), ("w_gu", d_w.name), ("y", out_d.name), ("eps", d_eps.name)),
                )
        return None

    # ---- Case B: 2-D single-product GEMVs (bf16_gemv, gemv_residual) — name-invariant
    if g.has_product:
        prods = [op for op in g.ops if isinstance(op, ProductOp)]
        maps = [op for op in g.ops if isinstance(op, MapOp) and op.is_epilogue]
        stores = [op for op in g.ops if isinstance(op, StoreOp)]
        if len(prods) != 1 or len(maps) != 1 or len(stores) != 1 or len(prods) + len(maps) + len(stores) != len(g.ops):
            return None
        if scal_ins or stores[0].dest != out_d.name or len(data_ins) not in (2, 3):
            return None
        prod = prods[0]
        if prod.batched or prod.symmetric or prod.scales or prod.chain_v is not None:
            return None
        dx, dw = data_ins[0], data_ins[1]
        if prod.a != dx.name or prod.b != dw.name:
            return None
        if dx.dtype != dt.bf16 or dw.dtype != dt.bf16 or len(dx.dims) != 2 or len(dw.dims) != 2:
            return None
        r1_dim, k_dim = dx.dims
        n_dim, k_dim2 = dw.dims
        if dim_typ.get(r1_dim) != 1 or k_dim != k_dim2 or out_d.dims != (r1_dim, n_dim):
            return None
        epi_nd = maps[0].bodies[stores[0].source]
        # B1: bf16_gemv
        if len(data_ins) == 2 and epi_nd.op == "in" and epi_nd.attr == (0, "acc"):
            return ModelOpBinding(
                "bf16_gemv",
                (dx.name, dw.name),
                (out_d.name,),
                slot_map=(("x", dx.name), ("w", dw.name), ("y", out_d.name)),
            )
        # B2: gemv_residual: f32(residual) + f32(round_to(acc, bf16))
        if len(data_ins) == 3:
            dres = data_ins[2]
            if dres.dtype == dt.bf16 and dres.dims == (r1_dim, n_dim) and epi_nd.op == "add" and len(epi_nd.args) == 2:
                a0, a1 = epi_nd.args
                def _is_acc_bf16(nd):
                    return (
                        nd.op == "cast"
                        and len(nd.args) == 1
                        and nd.args[0].op == "round"
                        and nd.args[0].dtype == dt.bf16
                        and len(nd.args[0].args) == 1
                        and nd.args[0].args[0].op == "in"
                        and nd.args[0].args[0].attr == (0, "acc")
                    )
                if (_is_f32_cast_of(a0, dres.name, "in") and _is_acc_bf16(a1)) or (
                    _is_f32_cast_of(a1, dres.name, "in") and _is_acc_bf16(a0)
                ):
                    return ModelOpBinding(
                        "gemv_residual",
                        (dx.name, dw.name, dres.name),
                        (out_d.name,),
                        slot_map=(("x", dx.name), ("w", dw.name), ("residual", dres.name), ("y", out_d.name)),
                    )
        return None

    # ---- Case C: Free-family pure data-flow model ops (embed_gather, rms_norm, swiglu, residual_add) — name-invariant
    if any(isinstance(op, GatherOp) for op in g.ops):
        return None
    maps = [op for op in g.ops if isinstance(op, MapOp) and not op.is_epilogue]
    stores = [op for op in g.ops if isinstance(op, StoreOp)]
    reds = [op for op in g.ops if isinstance(op, ReduceOp)]
    if len(maps) != 1 or len(stores) != 1 or len(maps) + len(stores) + len(reds) != len(g.ops):
        return None
    if stores[0].dest != out_d.name:
        return None
    body = maps[0].bodies[stores[0].source]
    r_dim, c_dim = out_d.dims
    if dim_typ.get(r_dim) is not None or dim_typ.get(c_dim) is not None:
        return None

    # C1: embed_gather: I32[R], BF16[V, C].by(tokens) -> BF16[R, C] (disambiguated from map_plain gather solely by explicit model.pdl schedule pin)
    if "model.pdl" in g.pins and not reds and not scal_ins and len(data_ins) == 2:
        dtok, dtbl = data_ins
        if (
            dtok.dtype == dt.i32 and dtok.dims == (r_dim,)
            and dtbl.dtype == dt.bf16 and len(dtbl.dims) == 2
            and dtbl.dims[1] == c_dim and dtbl.gather == dtok.name
            and body.op == "in" and isinstance(body.attr, tuple) and body.attr[1] == dtbl.name
        ):
            return ModelOpBinding(
                "embed_gather",
                (dtok.name, dtbl.name),
                (out_d.name,),
                slot_map=(("tokens", dtok.name), ("table", dtbl.name), ("out", out_d.name)),
            )

    # C2: rms_norm: BF16[R, C], BF16[C], F32.scalar -> BF16[R, C]
    if len(reds) == 1 and len(scal_ins) == 1 and len(data_ins) == 2:
        dx, dw = data_ins
        deps = scal_ins[0]
        if (
            dx.dtype == dt.bf16 and dx.dims == (r_dim, c_dim) and not dx.gather and not dx.seg
            and dw.dtype == dt.bf16 and dw.dims == (c_dim,)
            and deps.dtype == dt.f32
            and _is_rms_norm_expr(body, dx.name, dw.name, 0)
        ):
            return ModelOpBinding(
                "rms_norm",
                (dx.name, dw.name, deps.name),
                (out_d.name,),
                slot_map=(("x", dx.name), ("weight", dw.name), ("out", out_d.name), ("eps", deps.name)),
            )

    # C3: swiglu: BF16[R, C], BF16[R, C] -> BF16[R, C] (positional: first input is gate, second is up)
    if not reds and not scal_ins and len(data_ins) == 2:
        d0, d1 = data_ins
        if (
            d0.dtype == dt.bf16 and d1.dtype == dt.bf16
            and d0.dims == (r_dim, c_dim) and d1.dims == (r_dim, c_dim)
            and not d0.gather and not d1.gather and not d0.seg and not d1.seg
            and _is_swiglu_expr(body, lambda n: _is_f32_cast_of(n, d0.name, "in"), lambda n: _is_f32_cast_of(n, d1.name, "in"))
        ):
            return ModelOpBinding(
                "swiglu",
                (d0.name, d1.name),
                (out_d.name,),
                slot_map=(("gate", d0.name), ("up", d1.name), ("out", out_d.name)),
            )

    # C4: residual_add: BF16[R, C], BF16[R, C] -> BF16[R, C]
    if not reds and not scal_ins and len(data_ins) == 2:
        d0, d1 = data_ins
        if (
            d0.dtype == dt.bf16 and d1.dtype == dt.bf16
            and d0.dims == (r_dim, c_dim) and d1.dims == (r_dim, c_dim)
            and not d0.gather and not d1.gather and not d0.seg and not d1.seg
            and body.op == "add" and len(body.args) == 2
            and (
                (_is_f32_cast_of(body.args[0], d0.name, "in") and _is_f32_cast_of(body.args[1], d1.name, "in"))
                or (_is_f32_cast_of(body.args[1], d0.name, "in") and _is_f32_cast_of(body.args[0], d1.name, "in"))
            )
        ):
            return ModelOpBinding(
                "residual_add",
                (d0.name, d1.name),
                (out_d.name,),
                slot_map=(("a", d0.name), ("b", d1.name), ("out", out_d.name)),
            )

    return None


@dataclass(frozen=True)
class GemvBinding:
    """Data-flow match binding for declarative small-batch BF16 GEMV + epilogue programs."""

    x: str
    w: str
    y: str
    bias: str | None = None
    epilogue: str = "none"      # "none" | "relu2" | "row_mul" | "res_add"
    evec: str | None = None     # col vector (row_mul) or 2-D tensor (res_add)


def _unwrap_f32_cast(nd) -> tuple[Any, bool]:
    """Strip an optional widening ``cast(f32, x)`` around a BF16 leaf."""
    if nd.op == "cast" and len(nd.args) == 1 and nd.dtype == dt.f32:
        return nd.args[0], True
    return nd, False


def _is_gemv_acc(nd) -> bool:
    return nd.op == "in" and nd.attr == (0, "acc")


def _leaf_col_name(nd, col_names: set[str]) -> str | None:
    inner, _ = _unwrap_f32_cast(nd)
    if inner.op == "col" and isinstance(inner.attr, tuple) and len(inner.attr) == 2 and inner.attr[1] in col_names:
        return inner.attr[1]
    return None


def _leaf_full_name(nd, full_names: set[str]) -> str | None:
    inner, _ = _unwrap_f32_cast(nd)
    if inner.op == "in" and isinstance(inner.attr, tuple) and len(inner.attr) == 2 and inner.attr[1] in full_names:
        return inner.attr[1]
    return None


def _is_zero_lit(nd) -> bool:
    return nd.op == "lit" and nd.attr == 0.0


def _match_acc_plus_opt_bias(nd, col_names: set[str]) -> tuple[bool, str | None]:
    """Match ``acc`` or ``acc + f32(bias)`` (either operand order)."""
    if _is_gemv_acc(nd):
        return True, None
    if nd.op == "add" and len(nd.args) == 2:
        a0, a1 = nd.args
        if _is_gemv_acc(a0):
            bn = _leaf_col_name(a1, col_names)
            if bn is not None:
                return True, bn
        if _is_gemv_acc(a1):
            bn = _leaf_col_name(a0, col_names)
            if bn is not None:
                return True, bn
    return False, None


def _nodes_struct_eq(a, b) -> bool:
    if a is b:
        return True
    if a.op != b.op or a.dtype != b.dtype or a.kind != b.kind or a.attr != b.attr or len(a.args) != len(b.args):
        return False
    return all(_nodes_struct_eq(x, y) for x, y in zip(a.args, b.args))


def _match_relu2_base(nd):
    """Match ``stdlib.relu2(base)`` (``(0.5 * (base + abs(base))) * base``) or ``max(base, 0)^2``."""
    if nd.op != "mul" or len(nd.args) != 2:
        return None
    a0, a1 = nd.args
    # Form A: max(base, 0) * max(base, 0) or max(base, 0) * base
    def _max_zero_base(m):
        if m.op == "max" and len(m.args) == 2:
            if _is_zero_lit(m.args[1]):
                return m.args[0]
            if _is_zero_lit(m.args[0]):
                return m.args[1]
        return None

    # Form B: stdlib.relu(base) = 0.5 * (base + abs(base))
    def _stdlib_relu_base(r):
        if r.op != "mul" or len(r.args) != 2:
            return None
        c0, c1 = r.args
        s = c1 if (c0.op == "lit" and c0.attr == 0.5) else (c0 if (c1.op == "lit" and c1.attr == 0.5) else None)
        if s is None or s.op != "add" or len(s.args) != 2:
            return None
        s0, s1 = s.args
        if s1.op == "abs" and len(s1.args) == 1 and _nodes_struct_eq(s0, s1.args[0]):
            return s0
        if s0.op == "abs" and len(s0.args) == 1 and _nodes_struct_eq(s1, s0.args[0]):
            return s1
        return None

    m0, m1 = _max_zero_base(a0), _max_zero_base(a1)
    if m0 is not None and m1 is not None and _nodes_struct_eq(m0, m1):
        return m0
    if m0 is not None and _nodes_struct_eq(m0, a1):
        return m0
    if m1 is not None and _nodes_struct_eq(m1, a0):
        return m1
    r0, r1 = _stdlib_relu_base(a0), _stdlib_relu_base(a1)
    if r0 is not None and _nodes_struct_eq(r0, a1):
        return r0
    if r1 is not None and _nodes_struct_eq(r1, a0):
        return r1
    if r0 is not None and r1 is not None and _nodes_struct_eq(r0, r1):
        return r0
    return None


def match_gemv_dataflow(g: ProgramGraph) -> GemvBinding | None:
    """Match declarative BF16 small-batch GEMV ``Y[M, N] = epilogue(X[M, K] @ W[N, K].T [+ bias])``.

    Matches when pinned with ``schedule="gemv"`` or any ``gemv.*`` pin (for dynamic ``M`` or ``R1=1``),
    or when unpinned with ``M`` typical extent ``1`` and not claimed by ``match_model_op_dataflow``.
    """
    if g.contracts or g.symmetric or g.batch or g.domains or not g.has_product:
        return None
    if _is_pre_mapped_product(g) or _has_chain(g):
        return None
    from .graph.nodes import QuantiseOp, TapOp
    if any(isinstance(op, (AttentionOp, ModelMacroOp, ScanOp, FamilyOp, TapOp, QuantiseOp)) for op in g.ops):
        return None

    prods = [op for op in g.ops if isinstance(op, ProductOp)]
    maps = [op for op in g.ops if isinstance(op, MapOp) and op.is_epilogue]
    stores = [op for op in g.ops if isinstance(op, StoreOp)]
    if len(prods) != 1 or len(maps) != 1 or len(stores) != 1 or len(prods) + len(maps) + len(stores) != len(g.ops):
        return None
    prod, epi_map, st = prods[0], maps[0], stores[0]
    if prod.batched or prod.symmetric or prod.scales or prod.chain_v is not None or prod.gqa:
        return None
    if st.scale_dest is not None:
        return None

    decls = list(g.decls)
    outs = [d for d in decls if d.role == "output"]
    ins = [d for d in decls if d.role in ("input", "scalar_in")]
    if len(outs) != 1 or any(d.kind != "data" for d in ins) or outs[0].kind != "data":
        return None
    out_d = outs[0]
    if out_d.dtype != dt.bf16 or len(out_d.dims) != 2 or st.dest != out_d.name:
        return None
    decl_by_name = {d.name: d for d in decls}
    dx, dw = decl_by_name.get(prod.a), decl_by_name.get(prod.b)
    if dx is None or dw is None or dx.dtype != dt.bf16 or dw.dtype != dt.bf16:
        return None
    if len(dx.dims) != 2 or len(dw.dims) != 2:
        return None
    m_dim, k_dim = dx.dims
    n_dim, k_dim2 = dw.dims
    if k_dim != k_dim2 or out_d.dims != (m_dim, n_dim):
        return None
    if (dx.contiguous and dx.contiguous != k_dim) or (dw.contiguous and dw.contiguous != k_dim):
        return None

    has_gemv_pin = (g.pins.get("schedule") == "gemv") or any(k.startswith("gemv.") for k in g.pins)
    dim_typ = g.dim_typ_map()
    if not has_gemv_pin:
        if dim_typ.get(m_dim) != 1 or match_model_op_dataflow(g) is not None:
            return None

    extra_ins = [d for d in ins if d.name not in (dx.name, dw.name)]
    col_names: set[str] = set()
    full_names: set[str] = set()
    for d in extra_ins:
        if d.dtype != dt.bf16:
            return None
        if d.dims == (n_dim,):
            col_names.add(d.name)
        elif d.dims == (m_dim, n_dim):
            full_names.add(d.name)
        else:
            return None

    epi_nd = epi_map.bodies[st.source]
    bias_name: str | None = None
    epi_kind = "none"
    evec_name: str | None = None

    # 1. relu2: stdlib.relu2(base) or max(base, 0)^2
    r2_base = _match_relu2_base(epi_nd)
    if r2_base is not None:
        ok, bn = _match_acc_plus_opt_bias(r2_base, col_names)
        if ok:
            epi_kind, bias_name = "relu2", bn
    # 2. row_mul: mul(base, f32(scale)) or mul(f32(scale), base)
    if epi_kind == "none" and epi_nd.op == "mul" and len(epi_nd.args) == 2:
        a0, a1 = epi_nd.args
        s1 = _leaf_col_name(a1, col_names)
        s0 = _leaf_col_name(a0, col_names)
        if s1 is not None:
            ok, bn = _match_acc_plus_opt_bias(a0, col_names - {s1})
            if ok:
                epi_kind, bias_name, evec_name = "row_mul", bn, s1
        if epi_kind == "none" and s0 is not None:
            ok, bn = _match_acc_plus_opt_bias(a1, col_names - {s0})
            if ok:
                epi_kind, bias_name, evec_name = "row_mul", bn, s0
    # 3. res_add: add(base, f32(res)) or add(f32(res), base), also allowing ((acc + res) + bias)
    if epi_kind == "none" and epi_nd.op == "add" and len(epi_nd.args) == 2:
        a0, a1 = epi_nd.args
        r1 = _leaf_full_name(a1, full_names)
        r0 = _leaf_full_name(a0, full_names)
        if r1 is not None:
            ok, bn = _match_acc_plus_opt_bias(a0, col_names)
            if ok:
                epi_kind, bias_name, evec_name = "res_add", bn, r1
        elif r0 is not None:
            ok, bn = _match_acc_plus_opt_bias(a1, col_names)
            if ok:
                epi_kind, bias_name, evec_name = "res_add", bn, r0
        else:
            b1 = _leaf_col_name(a1, col_names)
            b0 = _leaf_col_name(a0, col_names)
            inner = a0 if b1 is not None else (a1 if b0 is not None else None)
            bn = b1 if b1 is not None else b0
            if inner is not None and inner.op == "add" and len(inner.args) == 2:
                ia0, ia1 = inner.args
                if _is_gemv_acc(ia0) and (rn := _leaf_full_name(ia1, full_names)) is not None:
                    epi_kind, bias_name, evec_name = "res_add", bn, rn
                elif _is_gemv_acc(ia1) and (rn := _leaf_full_name(ia0, full_names)) is not None:
                    epi_kind, bias_name, evec_name = "res_add", bn, rn
    # 4. plain or bias-only
    if epi_kind == "none":
        ok, bn = _match_acc_plus_opt_bias(epi_nd, col_names)
        if not ok:
            return None
        bias_name = bn

    used_extras = {n for n in (bias_name, evec_name) if n is not None}
    if used_extras != {d.name for d in extra_ins}:
        return None
    return GemvBinding(x=dx.name, w=dw.name, y=out_d.name, bias=bias_name, epilogue=epi_kind, evec=evec_name)


def _is_pre_mapped_product(g: ProgramGraph) -> bool:
    return any(
        isinstance(op, ProductOp)
        and not op.gqa
        and any(x in g.values and g.values[x].role == "value" for x in (op.a, op.b))
        for op in g.ops
    )


def _has_chain(g: ProgramGraph) -> bool:
    return any(isinstance(op, ProductOp) and op.chain_v is not None for op in g.ops)


def _is_tcgen05_target(t: Target) -> bool:
    return t.has("tcgen05")


def _uses_tcgen05_product(g: ProgramGraph, t: Target) -> bool:
    """True when ``(g, t)`` lowers its product to tcgen05 UMMA rather than warp MMA."""
    if not t.has("tcgen05"):
        return False
    pinned_mma = g.active_pins_for(t.arch).get("mma_op")
    if isinstance(pinned_mma, str) and pinned_mma and not pinned_mma.startswith("tcgen05"):
        return False
    prod = next((op for op in g.ops if isinstance(op, ProductOp)), None)
    if prod is not None and prod.scales:
        return not t.has("warp_mma_blockscaled")
    return True


def _has_special_op(g: ProgramGraph) -> bool:
    return (
        any(isinstance(op, (ProductOp, ScanOp, AttentionOp, ModelMacroOp, FamilyOp)) for op in g.ops)
        or match_model_op_dataflow(g) is not None
    )


def _is_dual_mx(g: ProgramGraph) -> bool:
    from . import expr as _expr
    from .base import dt
    from .graph.nodes import StoreOp
    if g.family != "map":
        return False
    free_map = next((op for op in g.ops if isinstance(op, MapOp) and not op.is_epilogue), None)
    if free_map is None:
        return False
    mx_stores = [op for op in g.ops if isinstance(op, StoreOp) and op.scale_dest is not None]
    plain_stores = [op for op in g.ops if isinstance(op, StoreOp) and op.scale_dest is None]
    if len(mx_stores) != 2 or len(plain_stores) > 1:
        return False
    if {g.values[op.scale_dest].along for op in mx_stores} != {"C", "R"}:
        return False
    d0 = g.values[mx_stores[0].dest].vtype.dtype
    d1 = g.values[mx_stores[1].dest].vtype.dtype
    if d0 != d1 or d0 not in (dt.e4m3, dt.e5m2):
        return False
    nodes = [free_map.bodies[op.source] for op in mx_stores] + [free_map.bodies[op.source] for op in plain_stores]
    if any(n.dtype not in (dt.bf16, dt.f16) or n.kind != "full" for n in nodes):
        return False
    in_dt = nodes[0].dtype
    if any(n.dtype != in_dt for n in nodes[1:]):
        return False
    if plain_stores and g.values[plain_stores[0].dest].vtype.dtype != in_dt:
        return False
    c0 = _expr.canonical(nodes[0])
    if not all(_expr.canonical(n) == c0 for n in nodes[1:]):
        return False
    col_blocks = [op for op in g.ops if isinstance(op, ReduceOp) and op.kind == "col_block"]
    if len(col_blocks) > 1:
        return False
    if col_blocks:
        cb = col_blocks[0]
        if cb.reduce_op != "colsum" or cb.out not in g.values:
            return False
        gv_cb = g.values[cb.out]
        if gv_cb.kind != "col_blocks" or int(gv_cb.vtype.vec) != 32 or cb.source not in free_map.bodies:
            return False
        cb_nd = free_map.bodies[cb.source]
        if cb_nd.op == "cast" and cb_nd.dtype == dt.f32 and len(cb_nd.args) == 1:
            cb_nd = cb_nd.args[0]
        if _expr.canonical(cb_nd) != c0:
            return False
    return True


def _is_colimg(g: ProgramGraph) -> bool:
    from .graph.nodes import StoreOp
    return any(
        op.scale_dest is not None and g.values[op.scale_dest].along == "R"
        for op in g.ops
        if isinstance(op, StoreOp)
    )


def _has_reduce_or_colred(g: ProgramGraph) -> bool:
    return any(isinstance(op, ReduceOp) and op.kind != "col_block" for op in g.ops)


def _has_col_block(g: ProgramGraph) -> bool:
    return any(isinstance(op, ReduceOp) and op.kind == "col_block" for op in g.ops)


def _is_grouped_3d(g: ProgramGraph) -> bool:
    return len(g.shape_dims) == 3


def _pin_true(g: ProgramGraph, key: str) -> bool:
    return bool(g.pins.get(key))


def _pin_present(g: ProgramGraph, key: str) -> bool:
    return key in g.pins


def _family_op_is(g: ProgramGraph, op_name: str) -> bool:
    return any(isinstance(op, FamilyOp) and op.op_name == op_name for op in g.ops)


def _is_tiled_windowed_pointer(g: ProgramGraph) -> bool:
    return any(
        isinstance(op, FamilyOp)
        and op.op_name == "windowed_pointer"
        and isinstance(op.attr, str)
        and op.attr.startswith("tiled_")
        for op in g.ops
    )


def _attn_op(g: ProgramGraph) -> AttentionOp | None:
    for op in g.ops:
        if isinstance(op, AttentionOp):
            return op
    return None


def _build_kernel_rules() -> tuple[KernelRule, ...]:
    rules: list[KernelRule] = [
        # ---- Product (GEMM / Chained GEMM) rules
        KernelRule(
            name="tcgen05_chain",
            skeleton="tcgen05_chain",
            plan_schema="tcgen05_chain",
            match=lambda g, t: g.has_product and (not _is_pre_mapped_product(g)) and _has_chain(g) and _uses_tcgen05_product(g, t) and match_model_op_dataflow(g) is None,
            required_features=("tcgen05",),
            doc="Stateless two-product chained tcgen05 (Q@K.T -> mid -> @V) on SM100/SM103",
        ),
        KernelRule(
            name="bf16_gemv",
            skeleton="gemv",
            plan_schema="family:gemv",
            match=lambda g, _t: match_gemv_dataflow(g) is not None,
            doc="Small-batch BF16 GEMV + fused FP32 epilogue (b_tile 1/4/8, multi-warp, sub-warp, SM10x v8_256b, PDL)",
        ),
        KernelRule(
            name="tcgen05_gemm",
            skeleton="tcgen05_gemm",
            plan_schema="tcgen05_gemm",
            match=lambda g, t: g.has_product and (not _is_pre_mapped_product(g)) and (not _has_chain(g)) and _uses_tcgen05_product(g, t) and match_model_op_dataflow(g) is None and match_gemv_dataflow(g) is None,
            required_features=("tcgen05",),
            doc="Blackwell datacenter tcgen05 UMMA GEMM (dense BF16 & MX8/MXFP4/NVFP4)",
        ),
        KernelRule(
            name="sm120_gemm",
            skeleton="sm120_gemm",
            plan_schema="sm120_gemm",
            match=lambda g, t: g.has_product and (not _is_pre_mapped_product(g)) and (not _uses_tcgen05_product(g, t)) and match_model_op_dataflow(g) is None and match_gemv_dataflow(g) is None,
            required_features=("warp_mma_f16bf16",),
            doc="Warp-MMA GEMM (SM120/SM121 pingpong & cooperative schedules)",
        ),
        # ---- Map rules (mutually exclusive: dual_mx vs colimg vs plain)
        KernelRule(
            name="map_dual_mx",
            skeleton="map_dual",
            plan_schema="family:map",
            match=lambda g, _t: (not _has_special_op(g)) and (not _has_reduce_or_colred(g)) and _is_dual_mx(g),
            doc="32x128 DualTile CTA producing both row & column MX8 images in one pass",
        ),
        KernelRule(
            name="map_colimg",
            skeleton="map_cols",
            plan_schema="family:map",
            match=lambda g, _t: (not _has_special_op(g)) and (not _has_reduce_or_colred(g)) and (not _has_col_block(g)) and _is_colimg(g) and (not _is_dual_mx(g)),
            doc="Column-image MX8 map (4 lanes x 8 columns per 32-row scale block)",
        ),
        KernelRule(
            name="map_plain",
            skeleton="map",
            plan_schema="family:map",
            match=lambda g, _t: (not _has_special_op(g)) and (not _has_reduce_or_colred(g)) and (not _has_col_block(g)) and (not _is_colimg(g)) and (not _is_dual_mx(g)),
            doc="Elementwise / row-image MX8 1-D vector map kernel",
        ),
        # ---- Row / Reduction rules (mutually exclusive by CTA tile / stream / rows / warp)
        KernelRule(
            name="row_cta_tile",
            skeleton="cta_tile",
            plan_schema="family:row_reduce",
            match=lambda g, _t: (not _has_special_op(g)) and _has_reduce_or_colred(g) and _pin_present(g, "reduce.tile"),
            doc="Single-CTA / multi-CTA tiled reduction (CUB DeviceReduce strip-mining)",
        ),
        KernelRule(
            name="row_cta_stream",
            skeleton="cta_stream",
            plan_schema="family:row_reduce",
            match=lambda g, _t: (not _has_special_op(g)) and _has_reduce_or_colred(g) and (not _pin_present(g, "reduce.tile")) and _pin_true(g, "row.stream"),
            doc="CTA-per-row streamed reduction (arbitrary row length)",
        ),
        KernelRule(
            name="row_cta_rows",
            skeleton="cta_rows",
            plan_schema="family:row_reduce",
            match=lambda g, _t: (not _has_special_op(g)) and _has_reduce_or_colred(g) and (not _pin_present(g, "reduce.tile")) and (not _pin_true(g, "row.stream")) and (_pin_present(g, "row.threads") or _is_grouped_3d(g)),
            doc="CTA-per-row shared-memory warp-order reduction (fixed-D, dynamic-D 1-pass reg-cached, or grouped 3-D)",
        ),
        KernelRule(
            name="row_warp",
            skeleton="rows",
            plan_schema="family:row_reduce",
            match=lambda g, _t: (not _has_special_op(g)) and _has_reduce_or_colred(g) and (not _pin_present(g, "reduce.tile")) and (not _pin_true(g, "row.stream")) and (not _pin_present(g, "row.threads")) and (not _is_grouped_3d(g)),
            families=("row", "reduction"),
            doc="Warp-per-row reduction / row-map / column-sum kernel (serves both 'row' and 'reduction' families)",
        ),
        # ---- Scan rule
        KernelRule(
            name="scan_lookback",
            skeleton="scan",
            plan_schema="family:scan",
            match=lambda g, _t: any(isinstance(op, ScanOp) for op in g.ops),
            doc="Single-pass epoch-tagged decoupled look-back scan (classic or warpspeed)",
        ),
        # ---- Structured Attention rules (prefill: pure data-flow structural match; decode/lowp: AttentionOp)
        KernelRule(
            name="attention_prefill_tc_tcgen05",
            skeleton="attn_tcgen05",
            plan_schema="attention",
            match=lambda g, t: (
                (pm := match_prefill_attention(g)) is not None
                and pm.has_causal_mask
                and pm.is_tc
                and _is_tcgen05_target(t)
            ),
            required_features=("tcgen05",),
            doc="Blackwell tcgen05 warp-specialized FlashAttention prefill (data-flow match: GQA Q@K.T -> causal mask -> SoftmaxOrder -> BF16 P@V -> (o, lse))",
        ),
        KernelRule(
            name="attention_prefill_tc_warp",
            skeleton="attn_warp_tc",
            plan_schema="attention",
            match=lambda g, t: (
                (pm := match_prefill_attention(g)) is not None
                and pm.has_causal_mask
                and pm.is_tc
                and (not _is_tcgen05_target(t))
            ),
            required_features=("warp_mma_f16bf16",),
            doc="Warp-MMA FlashAttention prefill on SM120/SM121 (data-flow match: GQA Q@K.T -> causal mask -> SoftmaxOrder -> BF16 P@V -> (o, lse))",
        ),
        KernelRule(
            name="attention_prefill_scalar",
            skeleton="attn_scalar_prefill",
            plan_schema="attention",
            match=lambda g, _t: (
                (pm := match_prefill_attention(g)) is not None
                and pm.has_causal_mask
                and (not pm.is_tc)
            ),
            doc="Scalar causal GQA FlashAttention prefill (data-flow match: GQA Q@K.T -> causal mask -> row_softmax -> P@V -> o)",
        ),
        KernelRule(
            name="attention_decode",
            skeleton="attn_decode",
            plan_schema="attention",
            match=lambda g, _t: (a := _attn_op(g)) is not None and a.role in ("decode_split", "decode_merge"),
            doc="Split-KV GQA decode attention (split and merge phases)",
        ),
        KernelRule(
            name="attention_bwd_tc_tcgen05",
            skeleton="attn_bwd_tcgen05",
            plan_schema="attention",
            match=lambda g, t: (a := _attn_op(g)) is not None and a.op_name == "bwd_tc_gqa" and _is_tcgen05_target(t),
            required_features=("tcgen05", "tma", "mbarrier"),
            doc="Blackwell datacenter 5-MMA KV-outer tcgen05 causal GQA attention backward (D=64, D=128)",
        ),
        KernelRule(
            name="attention_lowp_tcgen05",
            skeleton="attn_lowp_tcgen05",
            plan_schema="attention",
            match=lambda g, t: (a := _attn_op(g)) is not None and a.is_lowp and _is_tcgen05_target(t),
            required_features=("tcgen05",),
            doc="Blackwell datacenter tcgen05 low-precision training/eval attention (fwd / dq / dkdv)",
        ),
        KernelRule(
            name="attention_lowp",
            skeleton="attn_lowp",
            plan_schema="attention",
            match=lambda g, t: (a := _attn_op(g)) is not None and a.is_lowp and (not _is_tcgen05_target(t)),
            required_features=("warp_mma_f16bf16",),
            doc="Low-precision training attention (fwd / dq / dkdv)",
        ),
        # ---- Structured ModelOps rules (data-flow: 8 primitives; opaque: rope_kv_write, argmax_step)
        KernelRule(
            name="model_op",
            skeleton="model_ops",
            plan_schema="family:model_ops",
            match=lambda g, _t: any(isinstance(op, ModelMacroOp) for op in g.ops) or (match_model_op_dataflow(g) is not None),
            doc="BF16 transformer primitive (data-flow: embed, rms, swiglu, residual, gemv; opaque: rope_kv_write, argmax_step)",
        ),
        # ---- Persistent MoE Grouped GEMM rules (tcgen05 vs SM120 warp-MMA)
        KernelRule(
            name="family_grouped_gemm_tcgen05",
            skeleton="grouped_gemm_tcgen05",
            plan_schema="family:grouped_gemm",
            match=lambda g, t: _family_op_is(g, "grouped_matmul") and _is_tcgen05_target(t),
            required_features=("tcgen05",),
            doc="Blackwell datacenter tcgen05 persistent MoE grouped GEMM (BF16 and MXFP8)",
        ),
        KernelRule(
            name="family_grouped_gemm",
            skeleton="grouped_gemm",
            plan_schema="family:grouped_gemm",
            match=lambda g, t: _family_op_is(g, "grouped_matmul") and (not _is_tcgen05_target(t)),
            doc="Warp-MMA persistent MoE grouped GEMM (SM120/SM121)",
        ),
        # ---- Windowed causal segmented pointer rules (tiled tcgen05 vs SM120 warp-MMA / scalar SIMT)
        KernelRule(
            name="family_windowed_pointer_tcgen05",
            skeleton="windowed_pointer",
            plan_schema="family:windowed_pointer",
            match=lambda g, t: _is_tiled_windowed_pointer(g) and _is_tcgen05_target(t),
            required_features=("tcgen05",),
            doc="Blackwell datacenter tcgen05 tiled windowed causal segmented pointer (forward / query / key)",
        ),
        KernelRule(
            name="family_windowed_pointer",
            skeleton="windowed_pointer",
            plan_schema="family:windowed_pointer",
            match=lambda g, t: _family_op_is(g, "windowed_pointer") and not (_is_tiled_windowed_pointer(g) and _is_tcgen05_target(t)),
            doc="Windowed causal segmented pointer (SM120 warp-MMA tiled or scalar SIMT)",
        ),
    ]

    # ---- Remaining specialized family ops (each matches its unique FamilyOp.op_name)
    for op_name, skel in (
        ("select", "select"),
        ("doc_bounds", "doc_bounds"),
        ("eos_segments", "eos_segments"),
        ("rle", "rle"),
        ("ntr", "ntr"),
        ("rbk", "rbk"),
        ("sbk", "sbk"),
        ("ubk", "ubk"),
        ("three_way", "three_way"),
        ("histogram", "histogram"),
        ("radix_sort", "radix_sort"),
        ("batched_topk", "batched_topk"),
        ("segmented_radix_sort", "segmented_radix_sort"),
        ("batched_dual_quantize", "batched_dual_quantize"),
        ("rope", "rope"),
        ("batched_transpose", "batched_transpose"),
        ("health_scan", "health_scan"),
        ("health_merge", "health_merge"),
        ("muon_arena", "muon_arena"),
        ("anvil_bank", "anvil_bank"),
        ("dion_bank", "dion_bank"),
    ):
        rules.append(KernelRule(
            name=f"family_{skel}",
            skeleton=skel,
            plan_schema=f"family:{skel}",
            match=lambda g, _t, _op=op_name: _family_op_is(g, _op),
            doc=f"Specialized {skel} family kernel",
        ))
    return tuple(rules)


KERNEL_RULES: tuple[KernelRule, ...] = _build_kernel_rules()


def select_kernel(graph: ProgramGraph, target: Target | str | None = None) -> KernelRule:
    """Select the unique ``KernelRule`` matching ``(graph, target)``.

    Evaluates EVERY rule in ``KERNEL_RULES`` (no priority order!) and raises ``EmitError('E-SELECT')``
    on zero matches or any ambiguity (> 1 matches).
    """
    t_key = graph.target if target is None else (target.arch if isinstance(target, Target) else str(target))
    tgt = TARGETS.get(t_key)
    if tgt is None:
        raise EmitError("E-TARGET", f"unknown target {t_key!r}", graph.where, f"one of {sorted(TARGETS)}")
    matched = [r for r in KERNEL_RULES if r.match(graph, tgt)]
    if len(matched) == 0:
        pm, diag = _match_prefill_attention_detailed(graph)
        if diag is not None:
            is_tc_hint = any(
                isinstance(op, ReduceOp) and (op.softmax_order is not None or op.lse_out is not None)
                for op in graph.ops
            ) or len([d for d in graph.decls if d.role == "output"]) >= 2
            if is_tc_hint:
                nearest = "attention_prefill_tc_tcgen05" if _is_tcgen05_target(tgt) else "attention_prefill_tc_warp"
            else:
                nearest = "attention_prefill_scalar"
            raise EmitError(
                "E-SELECT",
                f"{graph.name}: no kernel rule matched on target={tgt.arch}; nearest rule {nearest!r} failed: {diag}",
                graph.where,
                "match the exact causal GQA prefill template: s=q@k.T; sm=ex.where(ex.causal_mask(s, q_offset[, window]), s*scale, -math.inf); row_softmax -> @v",
            )
        raise EmitError(
            "E-SELECT",
            f"{graph.name}: no kernel rule matched ops={graph.op_kinds} on target={tgt.arch}",
            graph.where,
            "add a mutually exclusive KernelRule in _core/selection.py",
        )
    if len(matched) > 1:
        names = [r.name for r in matched]
        raise EmitError(
            "E-SELECT",
            f"{graph.name}: ambiguous kernel selection on {tgt.arch}: matched {names}",
            graph.where,
            "make KernelRule predicates in _core/selection.py mutually exclusive (no priority field)",
        )
    rule = matched[0]
    if rule.name.startswith("attention_prefill_"):
        pm, _ = _match_prefill_attention_detailed(graph)
        return _dc_replace(rule, binding=pm)
    if rule.name == "model_op":
        mb = match_model_op_dataflow(graph)
        if mb is not None:
            return _dc_replace(rule, binding=mb)
    return rule


def verify_catalog_selection_unique(programs: list[Any], target: str = "sm_120a") -> dict[str, str]:
    """Assert that every program in ``programs`` matches EXACTLY ONE ``KernelRule`` on ``target``."""
    selected: dict[str, str] = {}
    for p in programs:
        g = p.graph if hasattr(p, "graph") else p
        rule = select_kernel(g, target=target)
        selected[p.name] = rule.name
    return selected
