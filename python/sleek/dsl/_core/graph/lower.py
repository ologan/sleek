# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Lowering helpers from program graph nodes to the internal representation."""

from __future__ import annotations

from dataclasses import dataclass

from ..base import EmitError, dt
from .nodes import AttentionOp, MapOp, ModelMacroOp, ProductOp, ReduceOp, StoreOp

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..base import DType
    from .nodes import TensorDecl
    from .program import ProgramGraph
    from typing import Any

# --------------------------------------------------------------------------- Step 5a: Data-flow Causal GQA Prefill Attention
@dataclass(frozen=True)
class PrefillAttnMatch:
    """Structural pattern match of a data-flow GQA prefill attention graph."""

    q: str
    k: str
    v: str
    o: str
    lse: str | None
    gqa: tuple[str, str]
    t_dim: str
    tkv_dim: str
    d_dim: str
    head_dim: int | None
    softmax_order: Any
    has_causal_mask: bool
    has_window: bool
    p_round_bf16: bool
    is_tc: bool
    scale_param: str | None
    q_offset_param: str | None
    window_param: str | None
    slot_map: tuple[tuple[str, str], ...] = ()
    batched: bool = False
    has_block_mask: bool = False
    has_doc_mask: bool = False
    has_key_mask: bool = False
    has_head_bias: bool = False
    has_score_bias: bool = False
def _lower_prefill_attention_to_ir(g: ProgramGraph, pm: PrefillAttnMatch, ir):
    """Lower a data-flow causal GQA prefill graph to the physical 2-D packed attention host ABI (0 PTX diffs)."""
    from .. import lang as _lang

    # Single-source validation: every referenced value in ops & epi_input_order must exist in g.values.
    for nm in g.epi_input_order:
        if nm not in g.values:
            raise KeyError(f"epi_input_order references unknown value {nm!r}")
    for op in g.ops:
        if isinstance(op, ProductOp):
            for nm in (op.a, op.b, op.out):
                if nm not in g.values:
                    raise KeyError(f"ProductOp {op.op_id} references unknown value {nm!r}")
        elif isinstance(op, MapOp):
            for nm in op.inputs:
                if nm not in g.values:
                    raise KeyError(f"MapOp {op.op_id} references unknown input {nm!r}")
        elif isinstance(op, ReduceOp):
            if op.source not in g.values:
                raise KeyError(f"ReduceOp {op.op_id} references unknown source {op.source!r}")
        elif isinstance(op, StoreOp):
            for nm in (op.source, op.dest):
                if nm not in g.values:
                    raise KeyError(f"StoreOp {op.op_id} references unknown value {nm!r}")

    ir.family = "attention"
    ir.slot_map = pm.slot_map
    ir.acc = None
    ir.inputs.clear()
    ir.dim_map.clear()
    ir.size_hints.clear()
    ir.free_stores = []
    ir.free_colreds = []
    ir.free_tensors = []
    ir.values = {}
    ir.domains = {}
    w = g.where

    sm = dict(pm.slot_map)
    def _s(canon: str) -> str:
        return sm.get(canon, canon)

    def _add_dim(nm: str, typ: int | None = None):
        if nm not in ir.dim_map:
            ir.dim_map[nm] = _lang.Dim(nm, typ)
        if typ is not None:
            ir.size_hints[nm] = typ

    def _add_t(nm: str, dtype: DType, dims_t: tuple[str, ...], role: str):
        for dm in dims_t:
            _add_dim(dm)
        gt = (ir.input if role == "input" else ir.output)(nm, dtype, dims_t, dims_t[-1])
        gt.where = w
        return gt

    def _add_s(nm: str, dtype: DType):
        gt = ir.scalar_input(nm, dtype)
        gt.where = w
        return gt

    _add_dim("R")
    _add_dim("C")
    if pm.batched:
        _add_t(_s("q"), dt.bf16, ("BHT", "D"), "input")
        _add_t(_s("k"), dt.bf16, ("BHKV", "D"), "input")
        _add_t(_s("v"), dt.bf16, ("BHKV", "D"), "input")
        _add_t(_s("o"), dt.bf16, ("BHT", "D"), "output")
    else:
        _add_t(_s("q"), dt.bf16, ("R", "HQD"), "input")
        _add_t(_s("k"), dt.bf16, ("TKV", "HKVD"), "input")
        _add_t(_s("v"), dt.bf16, ("TKV", "HKVD"), "input")
        _add_t(_s("o"), dt.bf16, ("R", "HQD"), "output")
    if pm.is_tc:
        if pm.batched:
            _add_t(_s("lse"), dt.f32, ("BH", "T"), "output")
        else:
            _add_t(_s("lse"), dt.f32, ("R", "HQ"), "output")
        if pm.has_block_mask:
            _add_t("kv_num_blocks", dt.i32, ("BMQ",), "input")
            _add_t("kv_indices", dt.i32, ("BMQ", "MKV"), "input")
        if pm.has_doc_mask:
            _add_t("doc_id", dt.i32, ("BDOC", "TDOC"), "input")
        if pm.has_key_mask:
            _add_t("key_mask", dt.u8, ("BKM", "TKM"), "input")
        if pm.has_head_bias:
            _add_t("head_bias", dt.f32, ("HQ",), "input")
        if pm.has_score_bias:
            _add_t("score_bias", dt.f32, ("SB_LEN",), "input")
        _add_s("t_len", dt.i32)
        _add_s("tkv", dt.i32)
        _add_s("h_q", dt.i32)
        _add_s("h_kv", dt.i32)
        _add_s(_s("q_offset"), dt.i32)
        _add_s(_s("window"), dt.i32)
        _add_s(_s("scale"), dt.f32)
        if pm.batched:
            _add_s("batch_size", dt.i32)
        if pm.has_block_mask:
            _add_s("bm_b_stride", dt.i32)
            _add_s("bm_h_stride", dt.i32)
            _add_s("n_q_blocks", dt.i32)
        if pm.has_score_bias:
            _add_s("sb_b_div", dt.i32)
            _add_s("sb_b_stride", dt.i32)
            _add_s("sb_h_stride", dt.i32)
            _add_s("sb_q_stride", dt.i32)
    else:
        _add_s("t_len", dt.i32)
        _add_s("tkv", dt.i32)
        _add_s("h_q", dt.i32)
        _add_s("h_kv", dt.i32)
        _add_s("head_dim", dt.i32)
        _add_s(_s("q_offset"), dt.i32)
        _add_s(_s("scale"), dt.f32)
    return ir
@dataclass(frozen=True)
class ModelOpBinding:
    """Typed structural match result returned exclusively by ``selection.py`` for the 8 data-flow model ops (Step 5b)."""

    op_name: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    slot_map: tuple[tuple[str, str], ...] = ()
def _lower_dataflow_model_op_to_ir(g: ProgramGraph, binding: ModelOpBinding, ir):
    """Lower a data-flow model-op graph matched by ``selection.py`` to the physical ``model_ops`` ABI (0 PTX diffs)."""
    from .. import lang as _lang

    # validate every data-flow op reference against g.values (plus product/map outs) before lowering
    valid_vids = (
        set(g.values)
        | {op_i.out for op_i in g.ops if isinstance(op_i, ProductOp)}
        | {o for op_i in g.ops if isinstance(op_i, MapOp) for o in op_i.outputs}
    )
    for op_i in g.ops:
        if isinstance(op_i, MapOp):
            for nm in op_i.inputs:
                if nm not in valid_vids:
                    raise KeyError(nm)
        elif isinstance(op_i, ProductOp):
            if op_i.a not in valid_vids:
                raise KeyError(op_i.a)
            if op_i.b not in valid_vids:
                raise KeyError(op_i.b)
        elif isinstance(op_i, StoreOp):
            if op_i.source not in valid_vids:
                raise KeyError(op_i.source)
            if op_i.dest not in valid_vids:
                raise KeyError(op_i.dest)

    ir.family = "model_ops"
    ir.model_op_name = binding.op_name
    ir.slot_map = binding.slot_map
    ir.acc = None
    ir.inputs.clear()
    ir.dim_map.clear()
    ir.size_hints.clear()
    ir.free_stores = []
    ir.free_colreds = []
    ir.free_tensors = []
    ir.values = {}
    ir.domains = {}
    w = g.where
    dim_typ = g.dim_typ_map()
    sm = dict(binding.slot_map)

    def _s(canon: str) -> str:
        return sm.get(canon, canon)

    def _add_dim(nm: str, typ: int | None = None):
        eff = typ if typ is not None else dim_typ.get(nm)
        if nm not in ir.dim_map:
            ir.dim_map[nm] = _lang.Dim(nm, eff)
        if eff is not None:
            ir.size_hints[nm] = eff

    def _add_t(nm: str, dtype: DType, dims_t: tuple[str, ...], role: str):
        for dm in dims_t:
            _add_dim(dm)
        gt = (ir.input if role == "input" else ir.output)(nm, dtype, dims_t, dims_t[-1])
        gt.where = w
        return gt

    def _add_s(nm: str, dtype: DType):
        gt = ir.scalar_input(nm, dtype)
        gt.where = w
        return gt

    _add_dim("R")
    _add_dim("C")
    op = binding.op_name
    if op == "embed_gather":
        _add_t(_s("tokens"), dt.i32, ("R",), "input")
        _add_t(_s("table"), dt.bf16, ("V", "C"), "input")
        _add_t(_s("out"), dt.bf16, ("R", "C"), "output")
        _add_s("t_len", dt.i32)
        _add_s("cols", dt.i32)
    elif op == "rms_norm":
        _add_t(_s("x"), dt.bf16, ("R", "C"), "input")
        _add_t(_s("weight"), dt.bf16, ("C",), "input")
        _add_t(_s("out"), dt.bf16, ("R", "C"), "output")
        _add_s("t_len", dt.i32)
        _add_s("cols", dt.i32)
        _add_s(_s("eps"), dt.f32)
    elif op == "swiglu":
        _add_t(_s("gate"), dt.bf16, ("R", "C"), "input")
        _add_t(_s("up"), dt.bf16, ("R", "C"), "input")
        _add_t(_s("out"), dt.bf16, ("R", "C"), "output")
        _add_s("t_len", dt.i32)
        _add_s("cols", dt.i32)
    elif op == "residual_add":
        _add_t(_s("a"), dt.bf16, ("R", "C"), "input")
        _add_t(_s("b"), dt.bf16, ("R", "C"), "input")
        _add_t(_s("out"), dt.bf16, ("R", "C"), "output")
        _add_s("t_len", dt.i32)
        _add_s("cols", dt.i32)
    elif op == "bf16_gemv":
        _add_t(_s("x"), dt.bf16, ("R1", "K"), "input")
        _add_t(_s("w"), dt.bf16, ("N", "K"), "input")
        _add_t(_s("y"), dt.bf16, ("R1", "N"), "output")
        _add_s("n_dim", dt.i32)
        _add_s("k_dim", dt.i32)
    elif op == "rms_gemv":
        _add_t(_s("x"), dt.bf16, ("R1", "K"), "input")
        _add_t(_s("rms_w"), dt.bf16, ("K",), "input")
        _add_t(_s("w"), dt.bf16, ("N", "K"), "input")
        _add_t(_s("y"), dt.bf16, ("R1", "N"), "output")
        _add_s("n_dim", dt.i32)
        _add_s("k_dim", dt.i32)
        _add_s(_s("eps"), dt.f32)
    elif op == "rms_swiglu_gemv":
        _add_t(_s("x"), dt.bf16, ("R1", "K"), "input")
        _add_t(_s("rms_w"), dt.bf16, ("K",), "input")
        _add_t(_s("w_gu"), dt.bf16, ("N2", "K"), "input")
        _add_t(_s("y"), dt.bf16, ("R1", "N"), "output")
        _add_s("inter_dim", dt.i32)
        _add_s("k_dim", dt.i32)
        _add_s(_s("eps"), dt.f32)
    elif op == "gemv_residual":
        _add_t(_s("x"), dt.bf16, ("R1", "K"), "input")
        _add_t(_s("w"), dt.bf16, ("N", "K"), "input")
        _add_t(_s("residual"), dt.bf16, ("R1", "N"), "input")
        _add_t(_s("y"), dt.bf16, ("R1", "N"), "output")
        _add_s("n_dim", dt.i32)
        _add_s("k_dim", dt.i32)
    else:
        raise EmitError("E-FAMILY", f"unsupported data-flow model_op {op!r}", g.where, "a supported model_ops primitive")
    return ir
def lowp_spec_from_op(op: AttentionOp) -> dict[str, Any]:
    """Reconstruct the typed lowp spec dict directly from ``AttentionOp.lowp_spec``."""
    from ..base import dt as _dt
    dt_by_name = {
        "bfloat16": _dt.bf16, "float16": _dt.f16, "float32": _dt.f32,
        "int32": _dt.i32, "uint8": _dt.u8, "float8_e4m3fn": _dt.e4m3,
    }
    raw = dict(op.lowp_spec)
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k.endswith("_dt") and isinstance(v, str) and v in dt_by_name:
            out[k] = dt_by_name[v]
        else:
            out[k] = v
    return out
def _validate_opaque_op(g: ProgramGraph, op: AttentionOp | ModelMacroOp) -> dict[str, Any] | None:
    """Strictly validate every field of an opaque AttentionOp/ModelMacroOp against ``g.decls``."""
    w = g.where
    decl_in = tuple(td.name for td in g.decls if td.role in ("input", "scalar_in"))
    decl_out = tuple(td.name for td in g.decls if td.role == "output")
    if tuple(op.inputs) != decl_in:
        raise EmitError(
            "E-FAMILY",
            f"opaque op {op.op_name!r}: node inputs {op.inputs} disagree with declared inputs {decl_in}",
            w,
            "keep opaque op inputs in exact declaration order",
        )
    if tuple(op.outputs) != decl_out:
        raise EmitError(
            "E-FAMILY",
            f"opaque op {op.op_name!r}: node outputs {op.outputs} disagree with declared outputs {decl_out}",
            w,
            "keep opaque op outputs in exact declaration order",
        )
    decl_names = set(decl_in) | set(decl_out)

    if isinstance(op, ModelMacroOp):
        if op.fused_rms or op.fused_swiglu or op.fused_residual or op.is_gemv:
            raise EmitError(
                "E-FAMILY",
                f"opaque ModelMacroOp {op.op_name!r}: unsupported fusion/gemv flag "
                f"(fused_rms={op.fused_rms}, fused_swiglu={op.fused_swiglu}, "
                f"fused_residual={op.fused_residual}, is_gemv={op.is_gemv})",
                w,
                "use pure data-flow @kernel for fused/GEMV primitives",
            )
        if op.op_name not in ("rope_kv_write", "argmax_step"):
            raise EmitError("E-FAMILY", f"unsupported opaque ModelMacroOp {op.op_name!r}", w, "rope_kv_write or argmax_step")
        return None

    # AttentionOp validation
    if op.role in ("decode_split", "decode_merge"):
        if op.is_lowp or op.lowp_spec:
            raise EmitError("E-FAMILY", f"decode AttentionOp {op.role!r} cannot set is_lowp/lowp_spec", w, "is_lowp=False")
        want_causal = (op.role == "decode_split")
        if op.causal != want_causal:
            raise EmitError("E-FAMILY", f"decode AttentionOp {op.role!r} requires causal={want_causal}", w, f"causal={want_causal}")
        if op.head_dim != 0:
            raise EmitError("E-FAMILY", f"decode AttentionOp {op.role!r} uses dynamic head_dim=0, got {op.head_dim}", w, "head_dim=0")
        want_op = "decode_gqa_split" if op.role == "decode_split" else "decode_gqa_merge"
        if op.op_name != want_op:
            raise EmitError("E-FAMILY", f"AttentionOp role {op.role!r} disagrees with op_name {op.op_name!r}", w, f"role matching {op.op_name!r}")
        if op.role == "decode_split" and not {"q", "k_cache", "v_cache", "part_o", "part_ml"}.issubset(decl_names):
            raise EmitError("E-FAMILY", "decode_split requires q/k_cache/v_cache/part_o/part_ml decls", w, "declare decode_split tensors")
        if op.role == "decode_merge" and not {"part_o", "part_ml", "o"}.issubset(decl_names):
            raise EmitError("E-FAMILY", "decode_merge requires part_o/part_ml/o decls", w, "declare decode_merge tensors")
        return None

    if op.role in ("lowp_fwd", "lowp_dq", "lowp_dkdv"):
        if not op.is_lowp:
            raise EmitError("E-FAMILY", f"lowp AttentionOp role {op.role!r} requires is_lowp=True", w, "is_lowp=True")
        if not op.causal:
            raise EmitError("E-FAMILY", f"lowp AttentionOp {op.role!r} requires causal=True", w, "causal=True")
        if op.head_dim != 64:
            raise EmitError("E-FAMILY", f"lowp AttentionOp {op.role!r} only supports head_dim=64, got {op.head_dim}", w, "head_dim=64")
        if not op.lowp_spec:
            raise EmitError("E-FAMILY", f"lowp AttentionOp {op.role!r} requires a non-empty lowp_spec", w, "populate lowp_spec")
        spec = lowp_spec_from_op(op)
        want_mode = {"lowp_fwd": "forward", "lowp_dq": "dq_saved", "lowp_dkdv": "dkdv"}[op.role]
        if spec.get("mode") != want_mode:
            raise EmitError("E-FAMILY", f"AttentionOp role {op.role!r} disagrees with lowp_spec mode {spec.get('mode')!r}", w, f"mode={want_mode!r}")
        if spec.get("br") != 64:
            raise EmitError("E-FAMILY", f"lowp AttentionOp {op.role!r} requires br=64, got {spec.get('br')!r}", w, "br=64")
        flag_checks = [
            ("has_bounds", "bounds" in decl_names),
            ("has_window_scalar", "window" in decl_names),
            ("has_rope", "cos" in decl_names),
            ("has_mx", "mx_qc" in decl_names),
            ("has_o_col", "o_qc" in decl_names),
            ("has_dv_gain", "dv_gain" in decl_names),
            ("has_qk_rstd", "qk_rstd" in decl_names),
            ("has_mx_row", want_mode == "forward" and "mx_qr" in decl_names),
            ("has_dq", want_mode == "dq_saved" and "dq" in decl_names),
            ("has_dkdv", want_mode == "dkdv" and "dk" in decl_names),
        ]
        for fkey, expected in flag_checks:
            if fkey in spec and bool(spec[fkey]) != expected:
                raise EmitError(
                    "E-FAMILY",
                    f"lowp AttentionOp {op.op_name!r}: lowp_spec[{fkey!r}]={spec[fkey]!r} disagrees with mode {want_mode!r} / declarations",
                    w,
                    f"keep lowp_spec[{fkey!r}] consistent with mode and declarations",
                )
        return spec

    raise EmitError("E-FAMILY", f"unsupported AttentionOp role {op.role!r}", w, "decode_split, decode_merge, lowp_fwd, lowp_dq, or lowp_dkdv")
def _lower_opaque_op_to_ir(g: ProgramGraph, op: AttentionOp | ModelMacroOp, ir):
    """Lower a primary typed opaque AttentionOp / ModelMacroOp graph directly from its declared tensors/scalars (0 PTX diffs)."""
    from .. import lang as _lang

    lowp_spec = _validate_opaque_op(g, op)
    ir.family = "attention" if isinstance(op, AttentionOp) else "model_ops"
    ir.opaque_op = op
    ir.lowp_spec = lowp_spec
    if isinstance(op, ModelMacroOp):
        ir.model_op_name = op.op_name
    ir.acc = None
    ir.inputs.clear()
    ir.dim_map.clear()
    ir.size_hints.clear()
    ir.free_stores = []
    ir.free_colreds = []
    ir.free_tensors = []
    ir.values = {}
    ir.domains = {}
    w = g.where
    dim_typ = g.dim_typ_map()

    def _add_dim(nm: str, typ: int | None = None):
        eff = typ if typ is not None else dim_typ.get(nm)
        if nm not in ir.dim_map:
            ir.dim_map[nm] = _lang.Dim(nm, eff)
        if eff is not None:
            ir.size_hints[nm] = eff

    def _add_td(td: TensorDecl):
        if td.kind == "scalar":
            gt = ir.scalar_input(td.name, td.dtype)
            gt.where = w
            return gt
        for dm in td.dims:
            _add_dim(dm)
        role = "input" if td.role == "input" else "output"
        gt = (ir.input if role == "input" else ir.output)(td.name, td.dtype, td.dims, td.contiguous or td.dims[-1])
        gt.where = w
        return gt

    _add_dim("R")
    _add_dim("C")
    decls_by_name = {td.name: td for td in g.decls}
    if isinstance(op, AttentionOp) and op.is_lowp:
        abi_order = [
            "q", "k", "v", "out", "lse", "do", "delta", "dq", "dk", "dv",
            "cos", "sin", "mx_qr", "mx_sfr", "mx_qc", "mx_sfc", "o_qc", "o_sc",
            "dv_gain", "qk_rstd", "bounds",
            "batch_size", "t_len", "h_q", "scale", "grad_factor", "window",
        ]
        seen = set()
        for nm in abi_order:
            if nm in decls_by_name:
                _add_td(decls_by_name[nm])
                seen.add(nm)
        for td in g.decls:
            if td.name not in seen:
                _add_td(td)
        return ir

    for td in g.decls:
        if td.role == "input" and td.kind != "scalar":
            _add_td(td)
    for td in g.decls:
        if td.role == "output":
            _add_td(td)
    for td in g.decls:
        if td.kind == "scalar":
            _add_td(td)
    return ir
