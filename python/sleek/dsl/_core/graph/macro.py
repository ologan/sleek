# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Macro-op (attention and opaque op) program graph builders."""

from __future__ import annotations

from .. import expr as _expr
from ..base import DType, dt
from ..types import ValueType
from .nodes import (
    AttentionOp,
    GraphValue,
    MapOp,
    ModelMacroOp,
    ProductOp,
    ReduceOp,
    StoreOp,
    _capture_spans,
    intern_expr,
)
from .program import ProgramGraph, _spec_to_decl

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..base import Where
    from .nodes import MacroOp, TensorDecl
    from typing import Any

def build_prefill_attention_graph(
    *,
    name: str,
    target: str,
    where: Where | None,
    dim_list: list[Any],
    q_tensor: Any,
    k_tensor: Any,
    v_tensor: Any,
    scalar_tensors: list[Any],
    o_tensor: Any,
    lse_tensor: Any | None,
    score_body: _expr.Node,
    softmax_order: Any,
    p_round_bf16: bool,
    pins_list: list[tuple[dict[str, Any], str, Where | None]],
    sugar: str | None = None,
    extra_tensors: tuple[Any, ...] = (),
) -> ProgramGraph:
    """Build a pure data-flow ``ProgramGraph`` for causal GQA prefill attention (no driver x, no AttentionOp)."""
    t_dim, hq_dim, d_dim = q_tensor.spec.dims
    tkv_dim, hkv_dim, _d2 = k_tensor.spec.dims
    gqa = (hq_dim.name, hkv_dim.name)

    dims = tuple((d.name, d.typical) for d in dim_list)
    dim_names = tuple((d.name, d.name) for d in dim_list)
    dim_decls = tuple((d.name, d.typical) for d in dim_list)
    dim_meta = {d.name: (d.where, d.seq) for d in dim_list}
    size_hints = tuple((d.name, d.typical) for d in dim_list if d.typical is not None)

    decls_list: list[TensorDecl] = []
    values: dict[str, GraphValue] = {}
    node_where: dict[str, Where | None] = {}
    ir_in_order: list[str] = []

    def _add_decl_val(t_obj, role: str):
        sp = t_obj.spec
        if sp.kind == "block":
            sp.bs.realisable(t_obj.where or where, "output" if role == "output" else "input")
        decls_list.append(_spec_to_decl(t_obj.name, role, sp))
        if sp.kind == "scalar":
            vt = ValueType(sp.dtype, (), None, 1)
            gv = GraphValue(t_obj.name, vt, "scalar_in", None, "data", in_ir_inputs=True)
            ir_in_order.append(t_obj.name)
        else:
            vt = ValueType(sp.dtype, tuple(d.name for d in sp.dims), sp.contiguous.name, 1)
            gv = GraphValue(t_obj.name, vt, role, None, "data", in_ir_inputs=(role == "input"))
            if role == "input":
                ir_in_order.append(t_obj.name)
        values[t_obj.name] = gv
        node_where[f"val:{t_obj.name}"] = t_obj.where or where
        node_where[f"decl:{t_obj.name}"] = t_obj.where or where

    for inp in (q_tensor, k_tensor, v_tensor):
        _add_decl_val(inp, "input")
    for et in extra_tensors:
        _add_decl_val(et, "input")
    for sc in scalar_tensors:
        _add_decl_val(sc, "scalar_in")
    _add_decl_val(o_tensor, "output")
    if lse_tensor is not None:
        _add_decl_val(lse_tensor, "output")

    # Intermediate typed values
    s_vt = ValueType(dt.f32, (t_dim.name, hq_dim.name, tkv_dim.name), tkv_dim.name, 1)
    values["s"] = GraphValue("s", s_vt, "value", "prod0")
    values["sm"] = GraphValue("sm", s_vt, "value", "map0")
    values["p"] = GraphValue("p", s_vt, "value", "red0")
    p_dt = q_tensor.spec.dtype
    if p_round_bf16:
        values["p_bf16"] = GraphValue("p_bf16", ValueType(p_dt, (t_dim.name, hq_dim.name, tkv_dim.name), tkv_dim.name, 1), "value", "map1")
    if lse_tensor is not None:
        values["lse_val"] = GraphValue("lse_val", ValueType(dt.f32, (t_dim.name, hq_dim.name), hq_dim.name, 1), "value", "red0")
    o_acc_vt = ValueType(dt.f32, (t_dim.name, hq_dim.name, d_dim.name), d_dim.name, 1)
    values["o_acc"] = GraphValue("o_acc", o_acc_vt, "value", "prod1")

    wmap: dict[tuple[Any, ...], Where] = {}
    interned_score, _ = intern_expr(score_body, where_map=wmap)
    expr_spans = {"map0:sm": _capture_spans(score_body)}

    sc_names = tuple(sc.name for sc in scalar_tensors)
    ops: list[MacroOp] = [
        ProductOp(
            op_id="prod0",
            a=q_tensor.name,
            b=k_tensor.name,
            out="s",
            gqa=gqa,
            contract=d_dim.name,
        ),
        MapOp(
            op_id="map0",
            inputs=("s", *sc_names),
            outputs=("sm",),
            bodies={"sm": interned_score},
            is_epilogue=False,
        ),
        ReduceOp(
            op_id="red0",
            kind="row",
            reduce_op="softmax",
            source="sm",
            out="p",
            order="softmax_order" if softmax_order is not None else "scalar",
            lse_out="lse_val" if lse_tensor is not None else None,
            softmax_order=softmax_order,
        ),
    ]
    p_src = "p"
    if p_round_bf16:
        p_in_node = _expr.Node("in", (), dt.f32, "full", (0, "p"), where)
        r_node = _expr.Node("round", (p_in_node,), p_dt, "full", p_dt.cutlass, where)
        r_interned, _ = intern_expr(r_node, where_map=wmap)
        ops.append(
            MapOp(
                op_id="map1",
                inputs=("p",),
                outputs=("p_bf16",),
                bodies={"p_bf16": r_interned},
                is_epilogue=False,
            )
        )
        expr_spans["map1:p_bf16"] = _capture_spans(r_node)
        p_src = "p_bf16"
    ops.append(
        ProductOp(
            op_id="prod1",
            a=p_src,
            b=v_tensor.name,
            out="o_acc",
            gqa=gqa,
            contract=tkv_dim.name,
        )
    )
    ops.append(StoreOp(op_id="st0", source="o_acc", dest=o_tensor.name, val_name="o_acc"))
    if lse_tensor is not None:
        ops.append(StoreOp(op_id="st1", source="lse_val", dest=lse_tensor.name, val_name="lse_val"))
    for op_item in ops:
        node_where[f"op:{op_item.op_id}"] = where

    pins: dict[str, Any] = {}
    pin_why: dict[str, str] = {}
    pin_where: dict[str, Where | None] = {}
    for fields, why, pw in pins_list:
        for k, v in fields.items():
            pins[k] = v
            pin_why[k] = why
            pin_where[k] = pw

    return ProgramGraph(
        name=name,
        target=target,
        dims=dims,
        values=values,
        ops=tuple(ops),
        contracts=(),
        symmetric=False,
        pins=pins,
        where=where,
        expr_where=wmap,
        dim_names=dim_names,
        dim_decls=dim_decls,
        size_hints=size_hints,
        batch=False,
        family="attention",
        inplace=(),
        colmean=(),
        ir_input_order=tuple(ir_in_order),
        free_tensor_order=(),
        decls=tuple(decls_list),
        epi_input_order=sc_names,
        domains=(),
        shape_dims=(t_dim.name, d_dim.name),
        batch_dim_name="",
        block_nodes=(),
        pick_nodes=(),
        value_order=(),
        pin_why=pin_why,
        pin_where=pin_where,
        dim_meta=dim_meta,
        node_where=node_where,
        expr_spans=expr_spans,
        sugar=sugar,
    )
def build_opaque_op_graph(
    *,
    name: str,
    target: str,
    where: Where | None,
    dim_list: list[Any],
    in_tensors: list[Any],
    out_tensors: list[Any],
    call: _expr.OpaqueCall,
    pins_list: list[tuple[dict[str, Any], str, Where | None]],
    sugar: str | None = None,
    extra_tensors: tuple[Any, ...] = (),
) -> ProgramGraph:
    """Build a primary typed opaque AttentionOp / ModelMacroOp ProgramGraph (zero driver x, zero dummy MapOp/StoreOp)."""
    dims = tuple((d.name, d.typical) for d in dim_list)
    dim_names = tuple((d.name, d.name) for d in dim_list)
    dim_decls = tuple((d.name, d.typical) for d in dim_list)
    dim_meta = {d.name: (d.where, d.seq) for d in dim_list}
    size_hints = tuple((d.name, d.typical) for d in dim_list if d.typical is not None)

    decls_list: list[TensorDecl] = []
    values: dict[str, GraphValue] = {}
    node_where: dict[str, Where | None] = {}
    ir_in_order: list[str] = []
    sc_names: list[str] = []

    def _add_decl(t_obj, role: str):
        sp = t_obj.spec
        if sp.kind == "block":
            sp.bs.realisable(t_obj.where or where, "output" if role == "output" else "input")
        r_decl = "scalar_in" if sp.kind == "scalar" else role
        decls_list.append(_spec_to_decl(t_obj.name, r_decl, sp))
        if sp.kind == "scalar":
            vt = ValueType(sp.dtype, (), None, 1)
            gv = GraphValue(t_obj.name, vt, "scalar_in", None, "data", in_ir_inputs=True)
            ir_in_order.append(t_obj.name)
            sc_names.append(t_obj.name)
        else:
            vt = ValueType(sp.dtype, tuple(d.name for d in sp.dims), sp.contiguous.name, 1)
            gv = GraphValue(t_obj.name, vt, role, None, "data", in_ir_inputs=True)
            ir_in_order.append(t_obj.name)
        values[t_obj.name] = gv
        node_where[f"val:{t_obj.name}"] = t_obj.where or where
        node_where[f"decl:{t_obj.name}"] = t_obj.where or where

    for t_in in in_tensors:
        _add_decl(t_in, "input")
    for t_out in out_tensors:
        _add_decl(t_out, "output")

    in_names = tuple(t.name for t in in_tensors)
    out_names = tuple(t.name for t in out_tensors)

    if call.kind == "attention":
        lowp_dict = call.attrs.get("lowp_spec") or {}
        lowp_items = tuple(
            (str(k), v.name if isinstance(v, DType) else v)
            for k, v in sorted(lowp_dict.items())
        )
        op_node: MacroOp = AttentionOp(
            op_id="attn0",
            op_name=call.op_name,
            role=call.role,
            head_dim=64 if call.attrs.get("is_lowp") else 0,
            block_m=int(lowp_dict.get("br", 0)) if lowp_dict else 0,
            block_n=64 if call.attrs.get("is_lowp") else 0,
            is_tensor_core=bool(call.attrs.get("is_tensor_core", False)),
            is_lowp=bool(call.attrs.get("is_lowp", False)),
            causal=bool(call.attrs.get("causal", False)),
            softmax_order=None,
            inputs=in_names,
            outputs=out_names,
            lowp_spec=lowp_items,
        )
        fam = "attention"
    else:
        op_node = ModelMacroOp(
            op_id="mop0",
            op_name=call.op_name,
            is_gemv=False,
            fused_rms=False,
            fused_swiglu=False,
            fused_residual=False,
            inputs=in_names,
            outputs=out_names,
        )
        fam = "model_ops"

    node_where[f"op:{op_node.op_id}"] = call.where or where
    pins: dict[str, Any] = {}
    pin_why: dict[str, str] = {}
    pin_where: dict[str, Where | None] = {}
    for fields, why, pw in pins_list:
        for k, v in fields.items():
            pins[k] = v
            pin_why[k] = why
            pin_where[k] = pw

    first_2d = next((t for t in in_tensors if t.spec.kind == "data" and len(t.spec.dims) == 2), None)
    shape_dims = (first_2d.spec.dims[0].name, first_2d.spec.dims[1].name) if first_2d is not None else ("", "")

    return ProgramGraph(
        name=name,
        target=target,
        dims=dims,
        values=values,
        ops=(op_node,),
        contracts=(),
        symmetric=False,
        pins=pins,
        where=where,
        expr_where={},
        dim_names=dim_names,
        dim_decls=dim_decls,
        size_hints=size_hints,
        batch=False,
        family=fam,
        inplace=(),
        colmean=(),
        ir_input_order=tuple(ir_in_order),
        free_tensor_order=(),
        decls=tuple(decls_list),
        epi_input_order=tuple(sc_names),
        domains=(),
        shape_dims=shape_dims,
        batch_dim_name="",
        block_nodes=(),
        pick_nodes=(),
        value_order=(),
        pin_why=pin_why,
        pin_where=pin_where,
        dim_meta=dim_meta,
        node_where=node_where,
        expr_spans={},
        sugar=sugar,
    )
