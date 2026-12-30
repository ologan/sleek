# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared ProgramGraph views, emitter helpers, example_args, and explain sections for non-product programs."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

from ... import expr as _expr
from ...base import EmitError, dt
from . import registry


@dataclass
class _GraphArg:
    """Lightweight host tensor/scalar descriptor read directly from ``ProgramGraph``."""

    name: str
    dtype: Any
    dims: tuple[str, ...]
    major: str
    role: str              # "input" | "output" | "scalar_in" | "scalar_out"
    kind: str = "data"     # "data" | "scale" | "blocks" | "dscalar"
    of: _GraphArg | None = None
    vec: int = 0
    along: str = ""
    sf_layout: str = "cutlass_128x4"
    batch: str = ""
    seg: tuple[str, ...] = ()
    gather: str = ""
    cta: bool = False
    total: bool = False
    parity: int = -1
    column: int = -1


@dataclass(frozen=True)
class _StoreView:
    """Read-only view of one free-graph ``StoreOp`` and its expression root."""

    node: _expr.Node
    out: _GraphArg
    sf: _GraphArg | None
    where: Any


@dataclass(frozen=True)
class _ColRedView:
    """Read-only view of one column-reduction ``ReduceOp(kind='col')``."""

    node: _expr.Node
    out: _GraphArg
    part: _GraphArg
    where: Any


def _slot_map(prog, plan=None) -> dict[str, str]:
    """Return canonical-to-user tensor/scalar slot mapping for data-flow bindings."""
    rule = getattr(plan, "_selected_rule", None) if plan is not None else None
    if rule is None:
        from ...selection import select_kernel
        try:
            rule = select_kernel(prog, prog.target)
        except EmitError:
            rule = None
    binding = getattr(rule, "binding", None) if rule is not None else None
    if binding is not None and hasattr(binding, "slot_map"):
        return dict(binding.slot_map)
    return {}


def _graph_inputs(prog, plan=None) -> tuple[list[_GraphArg], dict[str, _GraphArg]]:
    """Build host argument descriptors directly from ``ProgramGraph`` (and ``plan``)."""
    from ...graph.lower import _validate_opaque_op
    from ...graph.nodes import AttentionOp, ModelMacroOp

    if len(prog.ops) == 1 and isinstance(prog.ops[0], (AttentionOp, ModelMacroOp)):
        op = prog.ops[0]
        _validate_opaque_op(prog, op)
        decls_by_name = {td.name: td for td in prog.decls}
        ordered = []
        if isinstance(op, AttentionOp) and op.is_lowp:
            abi_order = (
                "q", "k", "v", "out", "lse", "do", "delta", "dq", "dk", "dv",
                "cos", "sin", "mx_qr", "mx_sfr", "mx_qc", "mx_sfc", "o_qc", "o_sc",
                "dv_gain", "qk_rstd", "bounds",
                "batch_size", "t_len", "h_q", "scale", "grad_factor", "window",
            )
            seen = set()
            for nm in abi_order:
                if nm in decls_by_name:
                    ordered.append(decls_by_name[nm])
                    seen.add(nm)
            for td in prog.decls:
                if td.name not in seen:
                    ordered.append(td)
        else:
            ordered.extend(td for td in prog.decls if td.role == "input" and td.kind != "scalar")
            ordered.extend(td for td in prog.decls if td.role == "output")
            ordered.extend(td for td in prog.decls if td.kind == "scalar")
        inputs = [
            _GraphArg(td.name, td.dtype, (), "", "scalar_in", "data")
            if td.kind == "scalar"
            else _GraphArg(
                td.name,
                td.dtype,
                td.dims,
                td.contiguous or td.dims[-1],
                "input" if td.role == "input" else "output",
                "data",
            )
            for td in ordered
        ]
        return inputs, {g.name: g for g in inputs}

    fam = plan["family"] if plan is not None else prog.family
    if fam == "attention":
        sm = _slot_map(prog, plan)
        def _s(canon: str) -> str:
            return sm.get(canon, canon)
        is_tc = plan.get("attn.op") == "prefill_tc" if plan is not None else False
        decl_names = {td.name for td in getattr(prog, "decls", ())}
        is_batched = bool(plan.get("attn.batched_4d", False)) if plan is not None else ("batch_size" in decl_names)
        has_bm = bool(plan.get("attn.block_mask", False)) if plan is not None else ("kv_num_blocks" in decl_names)
        has_doc = bool(plan.get("attn.doc_mask", False)) if plan is not None else ("doc_id" in decl_names)
        has_km = bool(plan.get("attn.key_mask", False)) if plan is not None else ("key_mask" in decl_names)
        has_hb = bool(plan.get("attn.head_bias", False)) if plan is not None else ("head_bias" in decl_names)
        has_sb = bool(plan.get("attn.score_bias", False)) if plan is not None else ("score_bias" in decl_names)
        if is_tc and is_batched:
            inputs = [
                _GraphArg(_s("q"), dt.bf16, ("BHT", "D"), "D", "input"),
                _GraphArg(_s("k"), dt.bf16, ("BHKV", "D"), "D", "input"),
                _GraphArg(_s("v"), dt.bf16, ("BHKV", "D"), "D", "input"),
                _GraphArg(_s("o"), dt.bf16, ("BHT", "D"), "D", "output"),
                _GraphArg(_s("lse"), dt.f32, ("BH", "T"), "T", "output"),
            ]
            if has_bm:
                inputs.append(_GraphArg("kv_num_blocks", dt.i32, ("BMQ",), "BMQ", "input"))
                inputs.append(_GraphArg("kv_indices", dt.i32, ("BMQ", "MKV"), "MKV", "input"))
            if has_doc:
                inputs.append(_GraphArg("doc_id", dt.i32, ("BDOC", "TDOC"), "TDOC", "input"))
            if has_km:
                inputs.append(_GraphArg("key_mask", dt.u8, ("BKM", "TKM"), "TKM", "input"))
            if has_hb:
                inputs.append(_GraphArg("head_bias", dt.f32, ("HQ",), "HQ", "input"))
            if has_sb:
                inputs.append(_GraphArg("score_bias", dt.f32, ("SB_LEN",), "SB_LEN", "input"))
            inputs.extend([
                _GraphArg("t_len", dt.i32, (), "", "scalar_in"),
                _GraphArg("tkv", dt.i32, (), "", "scalar_in"),
                _GraphArg("h_q", dt.i32, (), "", "scalar_in"),
                _GraphArg("h_kv", dt.i32, (), "", "scalar_in"),
                _GraphArg(_s("q_offset"), dt.i32, (), "", "scalar_in"),
                _GraphArg(_s("window"), dt.i32, (), "", "scalar_in"),
                _GraphArg(_s("scale"), dt.f32, (), "", "scalar_in"),
                _GraphArg("batch_size", dt.i32, (), "", "scalar_in"),
            ])
            if has_bm:
                inputs.extend([
                    _GraphArg("bm_b_stride", dt.i32, (), "", "scalar_in"),
                    _GraphArg("bm_h_stride", dt.i32, (), "", "scalar_in"),
                    _GraphArg("n_q_blocks", dt.i32, (), "", "scalar_in"),
                ])
            if has_sb:
                inputs.extend([
                    _GraphArg("sb_b_div", dt.i32, (), "", "scalar_in"),
                    _GraphArg("sb_b_stride", dt.i32, (), "", "scalar_in"),
                    _GraphArg("sb_h_stride", dt.i32, (), "", "scalar_in"),
                    _GraphArg("sb_q_stride", dt.i32, (), "", "scalar_in"),
                ])
            return inputs, {g.name: g for g in inputs}
        inputs = [
            _GraphArg(_s("q"), dt.bf16, ("R", "HQD"), "HQD", "input"),
            _GraphArg(_s("k"), dt.bf16, ("TKV", "HKVD"), "HKVD", "input"),
            _GraphArg(_s("v"), dt.bf16, ("TKV", "HKVD"), "HKVD", "input"),
            _GraphArg(_s("o"), dt.bf16, ("R", "HQD"), "HQD", "output"),
        ]
        if is_tc:
            inputs.append(_GraphArg(_s("lse"), dt.f32, ("R", "HQ"), "HQ", "output"))
            if has_bm:
                inputs.append(_GraphArg("kv_num_blocks", dt.i32, ("BMQ",), "BMQ", "input"))
                inputs.append(_GraphArg("kv_indices", dt.i32, ("BMQ", "MKV"), "MKV", "input"))
            if has_doc:
                inputs.append(_GraphArg("doc_id", dt.i32, ("BDOC", "TDOC"), "TDOC", "input"))
            if has_km:
                inputs.append(_GraphArg("key_mask", dt.u8, ("BKM", "TKM"), "TKM", "input"))
            if has_hb:
                inputs.append(_GraphArg("head_bias", dt.f32, ("HQ",), "HQ", "input"))
            if has_sb:
                inputs.append(_GraphArg("score_bias", dt.f32, ("SB_LEN",), "SB_LEN", "input"))
            inputs.extend([
                _GraphArg("t_len", dt.i32, (), "", "scalar_in"),
                _GraphArg("tkv", dt.i32, (), "", "scalar_in"),
                _GraphArg("h_q", dt.i32, (), "", "scalar_in"),
                _GraphArg("h_kv", dt.i32, (), "", "scalar_in"),
                _GraphArg(_s("q_offset"), dt.i32, (), "", "scalar_in"),
                _GraphArg(_s("window"), dt.i32, (), "", "scalar_in"),
                _GraphArg(_s("scale"), dt.f32, (), "", "scalar_in"),
            ])
            if has_bm:
                inputs.extend([
                    _GraphArg("bm_b_stride", dt.i32, (), "", "scalar_in"),
                    _GraphArg("bm_h_stride", dt.i32, (), "", "scalar_in"),
                    _GraphArg("n_q_blocks", dt.i32, (), "", "scalar_in"),
                ])
            if has_sb:
                inputs.extend([
                    _GraphArg("sb_b_div", dt.i32, (), "", "scalar_in"),
                    _GraphArg("sb_b_stride", dt.i32, (), "", "scalar_in"),
                    _GraphArg("sb_h_stride", dt.i32, (), "", "scalar_in"),
                    _GraphArg("sb_q_stride", dt.i32, (), "", "scalar_in"),
                ])
        else:
            inputs.extend([
                _GraphArg("t_len", dt.i32, (), "", "scalar_in"),
                _GraphArg("tkv", dt.i32, (), "", "scalar_in"),
                _GraphArg("h_q", dt.i32, (), "", "scalar_in"),
                _GraphArg("h_kv", dt.i32, (), "", "scalar_in"),
                _GraphArg("head_dim", dt.i32, (), "", "scalar_in"),
                _GraphArg(_s("q_offset"), dt.i32, (), "", "scalar_in"),
                _GraphArg(_s("scale"), dt.f32, (), "", "scalar_in"),
            ])
        return inputs, {g.name: g for g in inputs}

    if fam == "model_ops":
        sm = _slot_map(prog, plan)
        def _s(canon: str) -> str:
            return sm.get(canon, canon)
        op = plan["model.op"]
        if op == "embed_gather":
            inputs = [
                _GraphArg(_s("tokens"), dt.i32, ("R",), "R", "input"),
                _GraphArg(_s("table"), dt.bf16, ("V", "C"), "C", "input"),
                _GraphArg(_s("out"), dt.bf16, ("R", "C"), "C", "output"),
                _GraphArg("t_len", dt.i32, (), "", "scalar_in"),
                _GraphArg("cols", dt.i32, (), "", "scalar_in"),
            ]
        elif op == "rms_norm":
            inputs = [
                _GraphArg(_s("x"), dt.bf16, ("R", "C"), "C", "input"),
                _GraphArg(_s("weight"), dt.bf16, ("C",), "C", "input"),
                _GraphArg(_s("out"), dt.bf16, ("R", "C"), "C", "output"),
                _GraphArg("t_len", dt.i32, (), "", "scalar_in"),
                _GraphArg("cols", dt.i32, (), "", "scalar_in"),
                _GraphArg(_s("eps"), dt.f32, (), "", "scalar_in"),
            ]
        elif op == "swiglu":
            inputs = [
                _GraphArg(_s("gate"), dt.bf16, ("R", "C"), "C", "input"),
                _GraphArg(_s("up"), dt.bf16, ("R", "C"), "C", "input"),
                _GraphArg(_s("out"), dt.bf16, ("R", "C"), "C", "output"),
                _GraphArg("t_len", dt.i32, (), "", "scalar_in"),
                _GraphArg("cols", dt.i32, (), "", "scalar_in"),
            ]
        elif op == "residual_add":
            inputs = [
                _GraphArg(_s("a"), dt.bf16, ("R", "C"), "C", "input"),
                _GraphArg(_s("b"), dt.bf16, ("R", "C"), "C", "input"),
                _GraphArg(_s("out"), dt.bf16, ("R", "C"), "C", "output"),
                _GraphArg("t_len", dt.i32, (), "", "scalar_in"),
                _GraphArg("cols", dt.i32, (), "", "scalar_in"),
            ]
        elif op == "bf16_gemv":
            inputs = [
                _GraphArg(_s("x"), dt.bf16, ("R1", "K"), "K", "input"),
                _GraphArg(_s("w"), dt.bf16, ("N", "K"), "K", "input"),
                _GraphArg(_s("y"), dt.bf16, ("R1", "N"), "N", "output"),
                _GraphArg("n_dim", dt.i32, (), "", "scalar_in"),
                _GraphArg("k_dim", dt.i32, (), "", "scalar_in"),
            ]
        elif op == "rms_gemv":
            inputs = [
                _GraphArg(_s("x"), dt.bf16, ("R1", "K"), "K", "input"),
                _GraphArg(_s("rms_w"), dt.bf16, ("K",), "K", "input"),
                _GraphArg(_s("w"), dt.bf16, ("N", "K"), "K", "input"),
                _GraphArg(_s("y"), dt.bf16, ("R1", "N"), "N", "output"),
                _GraphArg("n_dim", dt.i32, (), "", "scalar_in"),
                _GraphArg("k_dim", dt.i32, (), "", "scalar_in"),
                _GraphArg(_s("eps"), dt.f32, (), "", "scalar_in"),
            ]
        elif op == "rms_swiglu_gemv":
            inputs = [
                _GraphArg(_s("x"), dt.bf16, ("R1", "K"), "K", "input"),
                _GraphArg(_s("rms_w"), dt.bf16, ("K",), "K", "input"),
                _GraphArg(_s("w_gu"), dt.bf16, ("N2", "K"), "K", "input"),
                _GraphArg(_s("y"), dt.bf16, ("R1", "N"), "N", "output"),
                _GraphArg("inter_dim", dt.i32, (), "", "scalar_in"),
                _GraphArg("k_dim", dt.i32, (), "", "scalar_in"),
                _GraphArg(_s("eps"), dt.f32, (), "", "scalar_in"),
            ]
        elif op == "gemv_residual":
            inputs = [
                _GraphArg(_s("x"), dt.bf16, ("R1", "K"), "K", "input"),
                _GraphArg(_s("w"), dt.bf16, ("N", "K"), "K", "input"),
                _GraphArg(_s("residual"), dt.bf16, ("R1", "N"), "N", "input"),
                _GraphArg(_s("y"), dt.bf16, ("R1", "N"), "N", "output"),
                _GraphArg("n_dim", dt.i32, (), "", "scalar_in"),
                _GraphArg("k_dim", dt.i32, (), "", "scalar_in"),
            ]
        else:
            raise EmitError("E-FAMILY", f"unsupported data-flow model_op {op!r}", prog.where, "a supported model_ops primitive")
        return inputs, {g.name: g for g in inputs}

    arg_by_name: dict[str, _GraphArg] = {}
    for vid, gv in prog.values.items():
        if gv.role == "value":
            continue
        arg_by_name[vid] = _GraphArg(
            name=gv.vid,
            dtype=gv.vtype.dtype,
            dims=tuple(gv.vtype.shape),
            major="" if gv.vtype.major is None else gv.vtype.major,
            role=gv.role,
            kind=gv.kind,
            vec=gv.vtype.vec,
            along=gv.along,
            sf_layout=gv.sf_layout,
            batch=gv.batch,
            seg=gv.seg,
            gather=gv.gather,
            cta=gv.cta,
            total=gv.total,
            parity=gv.parity,
            column=gv.column,
        )
    for vid, gv in prog.values.items():
        if gv.role == "value":
            continue
        if gv.of is not None:
            arg_by_name[vid].of = arg_by_name[gv.of]

    inputs = [arg_by_name[nm] for nm in prog.ir_input_order]
    spec = registry.get(fam) if fam is not None else None
    if spec is not None and spec.state_workspace:
        wk = f"{fam}.watchdog"
        has_wd = bool(plan.get(wk)) if plan is not None else bool(prog.pins.get(wk))
        if has_wd and "state_err" not in arg_by_name:
            err_g = _GraphArg("state_err", dt.i32, ("E",), "E", "output", "data")
            arg_by_name["state_err"] = err_g
            ins_at = len(inputs)
            while ins_at > 0 and inputs[ins_at - 1].role == "scalar_in":
                ins_at -= 1
            inputs.insert(ins_at, err_g)
    return inputs, arg_by_name


def _graph_stores(prog, plan=None) -> tuple[list[_GraphArg], list[_StoreView], list[_ColRedView], list[_expr.Node]]:
    """Return ``(inputs, stores, colreds, reds)`` directly from ``ProgramGraph`` with consistent expression node identity."""
    from ...graph.nodes import AttentionOp, MapOp, ModelMacroOp, ReduceOp, StoreOp, _restore_spans

    inputs, arg_by_name = _graph_inputs(prog, plan)
    fam = plan["family"] if plan is not None else prog.family
    if (len(prog.ops) == 1 and isinstance(prog.ops[0], (AttentionOp, ModelMacroOp))) or fam in ("attention", "model_ops"):
        return inputs, [], [], []

    free_bodies: dict[str, _expr.Node] = {}
    for op in prog.ops:
        if isinstance(op, MapOp) and not op.is_epilogue:
            free_bodies.update(op.bodies)

    span_built: dict[int, _expr.Node] = {}
    node_by_src: dict[str, _expr.Node] = {}
    stores: list[_StoreView] = []
    colreds: list[_ColRedView] = []
    for op in prog.ops:
        if isinstance(op, StoreOp) and op.source in free_bodies:
            node = node_by_src.get(op.source)
            if node is None:
                sp = prog.expr_spans.get(f"free:{op.source}")
                node = _restore_spans(free_bodies[op.source], sp, span_built) if sp is not None else free_bodies[op.source]
                node_by_src[op.source] = node
            out_g = arg_by_name[op.dest]
            if (
                op.dest_total != out_g.total
                or op.dest_cta != out_g.cta
                or op.dest_parity != out_g.parity
                or op.dest_column != out_g.column
            ):
                out_g = dataclasses.replace(
                    out_g,
                    total=op.dest_total,
                    cta=op.dest_cta,
                    parity=op.dest_parity,
                    column=op.dest_column,
                )
            sf_g = arg_by_name[op.scale_dest] if op.scale_dest is not None else None
            stores.append(_StoreView(node, out_g, sf_g, prog.node_where.get(f"op:{op.op_id}")))
        elif isinstance(op, ReduceOp) and op.kind == "col":
            sp = prog.expr_spans.get(f"colred:{op.op_id}")
            node = _restore_spans(op.body, sp, span_built) if sp is not None else op.body
            colreds.append(_ColRedView(node, arg_by_name[op.out], arg_by_name[op.part], prog.node_where.get(f"op:{op.op_id}")))

    reds: list[_expr.Node] = []
    seen_reds: set[int] = set()
    for st in stores:
        for n in _expr.nodes_of(st.node):
            if n.op in _expr.ROWRED and id(n) not in seen_reds:
                seen_reds.add(id(n))
                reds.append(n)
    return inputs, stores, colreds, reds


def _free_stores(prog, plan=None) -> list[_StoreView]:
    """Return ``StoreView`` list directly from ``ProgramGraph``."""
    return _graph_stores(prog, plan)[1]


def _names(prog, plan=None):
    inputs, _ = _graph_inputs(prog, plan)
    return [g for g in inputs if g.role != "scalar_in"], [g for g in inputs if g.role == "scalar_in"]


def _params(tensors, scalars):
    return ", ".join([f"{g.name}: cute.Tensor" for g in tensors] +
                     [f"{g.name}: cute.Tensor" if g.kind == "dscalar" else f"{g.name}: cutlass.{g.dtype.cutlass}" for g in scalars])


def _args(tensors, scalars):
    return ", ".join([g.name for g in tensors] + [g.name for g in scalars])


def _size_hints_map(prog) -> dict[str, int]:
    """Return ``prog.size_hints`` as a ``dict[str, int]``."""
    raw = getattr(prog, "size_hints", ())
    return dict(raw) if raw else {}


def _is_row_broadcast_2d(g: _GraphArg, size_hints: dict[str, int]) -> bool:
    """True for an auxiliary 2-D input ``(R, K*)`` (never primary ``(R, C)`` / ``(R, G)``) whose trailing dim is 1."""
    return _is_aux_2d_input(g) and size_hints.get(g.dims[1]) == 1


def _is_aux_2d_input(g: _GraphArg) -> bool:
    """True for a 2-D auxiliary input ``(R, K*)`` outside the primary ``(R, C)`` / grouped ``(R, G)`` dims."""
    return len(g.dims) == 2 and g.dims[0] == "R" and g.dims[1] not in ("C", "G")


def _row_read_expr(g: _GraphArg, size_hints: dict[str, int]) -> str:
    """Return CuTe indexing expression reading row ``row`` from a 1-D row input or ``[R, 1]`` broadcast input."""
    return f"{g.name}[row, 0]" if _is_row_broadcast_2d(g, size_hints) else f"{g.name}[row]"


def _direct_leaf_names(roots) -> set[str]:
    """Collect input leaf names read directly as elementwise operands (skipping ``ex.at`` / ``ex.segsum`` targets)."""
    out: set[str] = set()
    seen: set[int] = set()
    stack = list(roots)
    while stack:
        n = stack.pop()
        if id(n) in seen:
            continue
        seen.add(id(n))
        if n.op in ("in", "row", "col") and isinstance(n.attr, tuple) and len(n.attr) == 2:
            out.add(n.attr[1])
            continue
        if n.op in ("rat", "segsum"):
            stack.extend(n.args[1:])
            continue
        stack.extend(n.args)
    return out


def _check_unhandled_aux_2d(inputs, roots, size_hints: dict[str, int], where) -> None:
    """Fail closed with ``EmitError`` if an expression directly reads a 2-D auxiliary input with extent != 1."""
    used = _direct_leaf_names(roots)
    for g in inputs:
        if g.role != "input" or g.kind != "data":
            continue
        if _is_aux_2d_input(g) and not _is_row_broadcast_2d(g, size_hints) and g.name in used:
            raise EmitError(
                "E-FAMILY",
                f"2-D auxiliary input {g.name}{list(g.dims)} cannot be read directly as an elementwise operand "
                f"(trailing dim {g.dims[1]!r} has extent {size_hints.get(g.dims[1])!r}, not 1)",
                where,
                f"read individual columns with ex.at({g.name}, col), or declare a [M, 1] broadcast / 1-D [M] input",
            )


def _leaf_names(prog, kind, at, inputs=None):
    """Printer names of the leaves: full and column inputs by ``at`` (their loaded chunk), row operands by
    their value at the row, run-time scalars by their parameter."""
    if inputs is None:
        inputs, _ = _graph_inputs(prog)
    size_hints = _size_hints_map(prog)
    names = {}
    for g in inputs:
        if g.role != "input" or g.kind != "data":
            continue
        if g.dims == ("R",) or _is_row_broadcast_2d(g, size_hints):
            names[g.name] = f"rv_{g.name}"
        elif _is_aux_2d_input(g):
            # K > 1 auxiliary 2-D tables are only valid via ex.at(tbl, col); never bind an undefined ld_<name>.
            continue
        else:
            names[g.name] = at(g)
    for g in inputs:                                     # W2: a segmented source: ex.segsum's loop reads it
        if g.seg:
            names[f"%seg:{g.name}"] = (g.seg[0], g.seg[1], g.name, f"{g.name}.element_type")
    dev = {g.name for g in inputs if g.kind == "dscalar"}
    for slot, name in enumerate(scalar_slots(prog)):
        names[f"%param{slot}"] = f"{name}_dv" if name in dev else name      # a device scalar: read once per thread
    return names


def scalar_slots(prog):
    """The run-time scalars' names by slot: a ``param`` leaf's number counts the scalars among the epilogue's
    inputs, in their order."""
    return prog.scalar_epi_input_names()


class _ForLoop:
    """A ``with`` that writes ``for <var> in cutlass.range_constexpr(<bound>):`` and indents what follows."""

    def __init__(self, w, var, bound, dynamic=0):
        self.w, self.var, self.bound, self.dynamic = w, var, bound, dynamic

    def __enter__(self):
        self.w(f"for {self.var} in cutlass.range({self.bound}, unroll={self.dynamic}):" if self.dynamic
               else f"for {self.var} in cutlass.range_constexpr({self.bound}):")
        self.cm = self.w.block()
        return self.cm.__enter__()

    def __exit__(self, *a):
        return self.cm.__exit__(*a)


class _Same:
    """A ``with`` that adds no indentation (the unconditional form of a bounds test)."""

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _emit_example_args(w, prog, plan):
    inputs, _ = _graph_inputs(prog, plan)
    fam = plan["family"]
    w("def example_args(rows, cols):")
    with w.block():
        w('"""CPU tensors (zeros) for every host parameter, in order: data as 2-D row-major tensors or 1-D vectors,')
        w('E8M0 scales as flat blocked buffers, run-time scalars as Python floats."""')
        w("import torch")
        w("from cutlass.cute.runtime import from_dlpack")
        spec = registry.get(fam)
        if plan.get("colred.rows_per_warp"):
            n = plan["colred.rows_per_warp"] if plan.get("colred.partial") in ("warp", "cols") else plan["rows_per_cta"] * plan["colred.rows_per_warp"]
            w(f'ext = {{"R": rows, "C": cols, "G": -(-rows // {n})}}')
        elif spec is not None and spec.state_workspace:
            tile = plan[spec.tile_field]
            mult = f" * {spec.state_words_per_tile}" if spec.state_words_per_tile > 1 else ""
            w(f'ext = {{"R": rows, "C": cols, "H": 4, "W": max(1, -(-cols // {tile})){mult}, "E": 8}}')
        elif spec is not None and spec.example_ext_fn is not None:
            w(f"ext = {spec.example_ext_fn(prog, plan)}")
        else:
            w('ext = {"R": rows, "C": cols}')
        sh_map = _size_hints_map(prog)
        row_bcast_dims = sorted({
            g.dims[1] for g in inputs
            if g.role == "input" and g.kind == "data" and _is_row_broadcast_2d(g, sh_map)
        })
        rb_set = set(row_bcast_dims)
        extra = sorted({d for g in inputs for d in g.dims} - {"R", "C", "G"} - rb_set) if any(g.gather or g.seg for g in inputs) else []
        if extra:                                  # W2: a table's rows V, a segmented source's rows S, the segments + 1
            w("ext.update({" + ", ".join(f'"{d}": ' + ("rows + 1" if d == "R1" else "rows") for d in extra) + "})")
        if row_bcast_dims:
            w("ext.update({" + ", ".join(f'"{d}": 1' for d in row_bcast_dims) + "})")
        if any(g.kind == "col_blocks" for g in inputs):
            cb_exts = ", ".join(f'"R_blk{g.vec}": rows // {g.vec}' for g in inputs if g.kind == "col_blocks")
            w(f"ext.update({{{cb_exts}}})")
        w("")
        w("def data(dims, dtype, cute_dtype=None, align=16):")
        w("    x = torch.zeros(*[ext[d] for d in dims], dtype=dtype)")
        w("    ct = from_dlpack(x, assumed_align=align).mark_layout_dynamic(leading_dim=len(dims) - 1)")
        w("    if cute_dtype is not None:")
        w("        ct.element_type = cute_dtype")
        w("    return ct")
        w("")
        w("def blocked(rows, groups, vec=32):")
        w("    x = torch.zeros(-(-ext[rows] // 128) * -(-ext[groups] // (4 * vec)) * 512, dtype=torch.uint8)")
        w("    return from_dlpack(x, assumed_align=16).mark_layout_dynamic()")
        w("")
        w("return [")
        with w.block():
            for g in inputs:
                if g.role == "scalar_in" and g.kind == "dscalar":
                    tdt = "torch.int32" if g.dtype == dt.i32 else "torch.float32"
                    lbl = "int32" if g.dtype == dt.i32 else "FP32"
                    w(f"data(('R',), {tdt})[:1],  # {g.name}: a device scalar (one {lbl} element)")
                elif g.role == "scalar_in":
                    w(f"{0 if g.dtype.is_int else 0.0},  # {g.name}: a run-time scalar")
                elif g.kind == "col_blocks":
                    w(f"data(('R_blk{g.vec}', 'C'), torch.float32),  # {g.name}: {g.vec}-row partial column sums")
                elif g.kind == "scale":
                    rd = g.of.dims[0] if g.along == g.of.dims[1] else g.of.dims[1]    # the dim the blocks do not run along
                    w(f'blocked("{rd}", "{g.along}", {g.vec}),  # {g.name}: scales of {g.of.name}')
                elif g.dtype.width <= 8:
                    al = ", align=4" if g.name in ("a_sf", "b_sf") else ""
                    w(f"data({g.dims!r}, torch.uint8, cutlass.{g.dtype.cutlass}{al}),  # {g.name}")
                else:
                    tdt = {"bfloat16": "torch.bfloat16", "float16": "torch.float16", "float32": "torch.float32",
                           "int32": "torch.int32", "uint32": "torch.uint32", "uint16": "torch.uint16", "int64": "torch.int64"}
                    if fam in ("muon_arena", "anvil_bank", "dion_bank", "attention", "model_ops"):
                        al = f", align={g.dtype.width // 8}"
                    elif fam == "windowed_pointer":
                        al = ", align=16" if g.name in ("qk", "dnorm", "part", "sink") else f", align={g.dtype.width // 8}"
                    elif g.name == "ptrs" and fam == "health_scan":
                        al = ", align=8"
                    else:
                        al = ", align=4" if (g.name in ("seg_beg", "seg_end", "region_meta", "span_table", "partials") or g.dims in (("E1",), ("T", "H")) or fam in ("rope", "health_scan", "health_merge") or (fam == "batched_transpose" and g.dtype == dt.f32)) else (", align=2" if fam == "batched_transpose" else "")
                    w(f"data({g.dims!r}, {tdt[g.dtype.name]}{al}),  # {g.name}")
        w("]")
    w("")
    w("")


def explain_sections(p, plan, prog, pins, plan_lines):
    """explain()'s sections for a program without a product (04-families.md section 5): the same sections, in the
    same order, as a GEMM program's."""
    fam = plan["family"]
    if getattr(p, "shape", None) is not None:
        rows, cols = p.shape
        rows_name, cols_name = rows.name, cols.name
        ext = {"R": rows.typical, "C": cols.typical}
    elif getattr(p, "shape_dims", ()):
        rows_name, cols_name = p.shape_dims[0], p.shape_dims[1]
        dtyp = p.dim_typ_map()
        ext = {"R": dtyp.get(rows_name), "C": dtyp.get(cols_name)}
    else:
        rows_name = cols_name = None
        ext = {"R": None, "C": None}
    inputs, free_stores, _, reds = _graph_stores(prog, plan)
    role = {"in": "full", "row": "row operand (one value per row)", "col": "column vector (one value per column, "
            "broadcast along the rows)"}
    core = []
    if p.sugar:
        core.append("source (math form; this core program is what it desugars to):")
        core += ["| " + ln for ln in p.sugar.rstrip().splitlines()]
    core += p.core_text().splitlines()
    if rows_name is not None and cols_name is not None:
        core.append(f"family (derived): {fam} -- rows {rows_name}, columns {cols_name} (the first 2-D input's dims)")
    else:
        core.append(f"family (derived): {fam}")
    for o, i in getattr(prog, "inplace", ()):
        core.append(f"in place (declared): {o} is stored over {i}: one tensor for both; each thread reads its elements of {i} "
                    "before it stores them, so nothing else reads them")
    for g in inputs:
        if g.role == "scalar_in" and g.kind == "dscalar":
            core.append(f"  {g.name}: device scalar (one float32 in device memory, read when the kernel runs)")
        elif g.role == "scalar_in":
            core.append(f"  {g.name}: run-time scalar (float32, a host argument)")
        elif g.role == "input":
            sh_map = _size_hints_map(prog)
            kind = "in" if g.dims == ("R", "C") else "row" if (g.dims == ("R",) or _is_row_broadcast_2d(g, sh_map)) else "col"
            core.append(f"  {g.name}: {role[kind]}, {g.dtype}")
    flow, rnd = [], []
    vec = plan.get("reduce.vec")
    spec = registry.get(fam)
    if spec is not None:
        flow.append(spec.explain_flow_fn(plan))
    elif fam == "map" and plan.get("dual.tile_r"):
        has_cb = any(g.kind == "col_blocks" for g in inputs)
        cb_note = " + fused 32-row FP32 partial column sums (STG.128, zero extra global reads)" if has_cb else ""
        flow.append(f"each 128-thread CTA owns a {plan['dual.tile_r']}x{plan['dual.tile_c']} DualTile: loads BF16 once, "
                    "emits row MX8 codes/scales, transposes BF16 through 8 KiB smem + 2 KiB warp-max smem, and emits "
                    f"column MX8 codes/scales{cb_note}")
    elif fam == "map":
        e = plan["elems_per_thread"]
        flow.append(f"each thread owns {e} contiguous elements of one row: it loads them from global memory into "
                    "registers (vector copies), computes, and stores its outputs; no TMA, no shared memory")
    else:
        flow.append(f"one warp per row, {plan['rows_per_cta']} rows per CTA; lane l loads the row's {vec}-element "
                    "chunks l, l + 32, ... into registers; no TMA, no shared memory")
        if fam == "row":
            flow.append("the row stays in registers between its reductions and its map (row.kept)" if plan["row.kept"]
                        else "the row is read again for the map (row.kept false: its length is a launch extent)")
        flow.append("lane 0 stores each row value")
    names = scalar_slots(prog)
    for st in free_stores:
        rnd.append(f"{st.out.name} <- {_expr.infix(st.node, names)}")
    for r in reds:
        offs = "16 -> 1" if plan["reduce.butterfly"] == "down" else "1 -> 16"
        how = ("by fma.rn.f32 (a product into the lane's sum, one rounding)" if vec == 1 and plan["reduce.contract"]
               == "fma" and r.args[0].op == "mul" else "one add.rn.f32 each" if vec == 1 else
               f"{vec}-element chunks, each reduced by the DSL's TensorSSA.reduce (its order; the contraction is the "
               "compiler's), then added")
        rnd.append(f"{r.op[1:]}: lane l combines elements l, l + 32, ... in order, {how}; then a butterfly over the "
                   f"lanes, offsets {offs}" + ("; the mean divides by the row length once (an FP32 division)"
                                                if r.op == "rmean" else ""))
    for st in free_stores:
        if st.sf is not None:
            rnd.append(f"{st.out.name}: MX8 (E8M0 = cvt.rp.ue8m0(fl32(amax * fl32(1/448))), codes = "
                       "cvt.rn.satfinite.e4m3(v * 2^(127 - e))), one block per thread")
        else:
            rnd.append(f"{st.out.name}: one rounding to {st.out.dtype}" if st.out.dtype != dt.f32 else f"{st.out.name}: stored as float32")
    tr = []
    per_row = 0
    for g in inputs:
        if g.role == "scalar_in" or g.kind == "scale":
            continue
        sh_map = _size_hints_map(prog)
        n = 1 if _is_row_broadcast_2d(g, sh_map) else {("R", "C"): ext["C"], ("R",): 1, ("C",): 0}.get(g.dims) if None not in ext.values() else None
        if n is None:
            continue
        reads = 2 if (g.role == "input" and g.dims == ("R", "C") and fam == "row" and not plan["row.kept"]) else 1
        b = n * g.dtype.width // 8 * (reads if g.role == "input" else 1)
        per_row += b
        if b:
            tr.append(f"{g.name}: {b} B per row" + (" (read twice)" if reads == 2 else ""))
        elif g.dims == ("C",):
            tr.append(f"{g.name}: {ext['C'] * g.dtype.width // 8} B, read by every row (from L2/L1 after the first)")
    for st in free_stores:
        if st.sf is not None and None not in ext.values():
            per_row += ext["C"] // 32
            tr.append(f"{st.sf.name}: {ext['C'] // 32} B per row")
    if None not in ext.values():
        tr.append(f"total at {rows_name}={ext['R']}, {cols_name}={ext['C']}: {per_row * ext['R']} B "
                  f"({per_row} B per row)")
    launch = [f"grid = {plan['grid']}, threads = {plan['threads']}" +
              (spec.explain_launch_fn(plan) if spec is not None else
               f", DualTile {plan['dual.tile_r']}x{plan['dual.tile_c']}" if plan.get("dual.tile_r") else
               f", rows per CTA = {plan['rows_per_cta']}" if fam != "map" else f", {plan['elems_per_thread']} "
               "elements per thread")]
    for r in plan["extents"]:
        launch.append(f"{r[1]}: a multiple of {r[2]}" + (f", at most {r[4]}" if len(r) > 4 and r[4] is not None else "") + f" -- {r[3]}")
    has_dual_cb = bool(plan.get("dual.tile_r")) and any(g.kind == "col_blocks" for g in inputs)
    smem = ["12 KiB: 8 KiB BF16 transpose tile (32x128) + 2 KiB warp-max tile + 2 KiB FP32 partial colsum tile (4x128)"
            if has_dual_cb else
            "10 KiB: 8 KiB BF16 transpose tile (32x128) + 2 KiB FP32 warp-max tile (4x128)"
            if plan.get("dual.tile_r") else "none: no shared memory, no TMA, no barriers (a warp's shuffles only)"]
    return {"core": core, "data flow": flow, "roundings": rnd, "memory traffic": tr,
            "shared memory": smem,
            "launch": launch, "pins": pins, "plan": plan_lines}
