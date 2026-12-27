# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Product-kernel program graph builders."""

from __future__ import annotations

from ..base import EmitError, dt
from ..types import ValueType
from .nodes import (
    GatherOp,
    GraphValue,
    MapOp,
    ProductOp,
    QuantiseOp,
    ReduceOp,
    StoreOp,
    TapOp,
    _capture_spans,
    intern_expr,
)
from .program import ProgramGraph, _select_product_mma_op, _spec_to_decl

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .. import expr as _expr
    from ..base import Where
    from .nodes import MacroOp, TensorDecl
    from typing import Any

# --------------------------------------------------------------------------- Direct Graph Constructors (Step 3)
def _check_over_product(t, acc_m, acc_n, acc_l, chain_spec, w: Where | None, what: str):
    dims = tuple(t.spec.dims)
    if chain_spec is not None:
        cm, _cs, cd = chain_spec
        if set(dims) != {cm, cd} or len(dims) != 2:
            raise EmitError(
                "E-EXTENT",
                f"{what} {t.name}{list(dims)} is not shaped like the chained product [{cm}, {cd}]",
                w,
                f"declare {t.name} over ({cm}, {cd})",
            )
        return
    if acc_l is not None:
        if len(dims) != 3 or dims[0] != acc_l or set(dims[1:]) != {acc_m, acc_n}:
            raise EmitError(
                "E-EXTENT",
                f"{what} {t.name}{list(dims)} is not shaped like the batched product [{acc_l}, {acc_m}, {acc_n}]",
                w,
                f"declare {t.name} over ({acc_l}, {acc_m}, {acc_n}): the batch dim leads, and is in every operand, input and output",
            )
        if t.spec.contiguous == acc_l:
            raise EmitError(
                "E-LAYOUT",
                f"{what} {t.name} is contiguous along its batch dim {acc_l}",
                w,
                f"declare {t.name} contiguous along {acc_m} or {acc_n}",
            )
    elif set(dims) != {acc_m, acc_n} or len(dims) != 2:
        raise EmitError(
            "E-EXTENT",
            f"{what} {t.name}{list(dims)} is not shaped like the product [{acc_m}, {acc_n}]",
            w,
            f"declare {t.name} over ({acc_m}, {acc_n})",
        )
def _check_vector_kind(t, acc_m, acc_n, acc_l, w: Where | None) -> str | None:
    dims = tuple(t.spec.dims)
    if len(dims) != 1 or dims[0] not in (acc_m, acc_n):
        return None
    if acc_l is not None:
        raise EmitError(
            "E-FAMILY",
            f"vector input {t.name}{list(dims)} in a batched product: not built (L2 is the plain product)",
            w,
            "one product per batch entry, or a full-size input",
        )
    if t.spec.dtype not in (dt.bf16, dt.f16, dt.f32, dt.i32, dt.i64):
        raise EmitError(
            "E-DTYPE",
            f"vector input {t.name}: {t.spec.dtype.name}",
            t.where,
            "BF16, F16, F32, or an int32 / int64 index",
        )
    return "row" if dims[0] == acc_m else "col"
def build_product_graph(
    *,
    name: str,
    target: str,
    where: Where | None,
    dim_list: list[Any],
    tensors: list[Any],
    a_tensor: Any,
    b_tensor: Any,
    matmul_where: Where | None,
    chain: tuple[Any, Any, Where | None] | None,
    epi_inputs: tuple[Any, ...],
    values_dict: dict[str, Any],
    stores: list[tuple[Any, Any, Where | None]],
    taps: list[tuple[Any, str, Any, Where | None]],
    blockreds: list[tuple[Any, str, Any, Where | None, float | None]],
    picks: list[tuple[Any, Any, Any, Where | None]],
    inplace_pairs: list[tuple[Any, Any, Where | None]],
    pins_list: list[tuple[dict[str, Any], str, Where | None]],
    symmetric: bool = False,
    contracts: tuple[str, ...] = (),
    block_nodes: tuple[_expr.Node, ...] = (),
    pick_nodes: tuple[_expr.Node, ...] = (),
    sugar: str | None = None,
    norm_consts: dict[str, str] | None = None,
) -> ProgramGraph:
    """Validate and construct a product (GEMM / chained GEMM) ``ProgramGraph`` directly."""
    # Validate matmul operands
    for t in (a_tensor, b_tensor):
        if t.role != "input":
            raise EmitError("E-TYPE", f"matmul operand {t!r} is not an input tensor", matmul_where, "declare operands as inputs")
        if len(t.spec.dims) not in (2, 3):
            raise EmitError("E-DIM", f"operand {t.name} has {len(t.spec.dims)} dims", matmul_where, "operands are 2-D, or 3-D with a leading batch dim")
    acc_l = None
    da, db = tuple(a_tensor.spec.dims), tuple(b_tensor.spec.dims)
    if len(da) == 3 or len(db) == 3:
        if len(da) != len(db):
            raise EmitError("E-EXTENT", f"operand {a_tensor.name}{list(da)} and {b_tensor.name}{list(db)}: a batched product has the batch dim in both operands", matmul_where, "give both operands the leading batch dim")
        if da[0] != db[0]:
            raise EmitError("E-EXTENT", f"operands {a_tensor.name}{list(da)} and {b_tensor.name}{list(db)} have different leading (batch) dims {da[0]} and {db[0]}", matmul_where, "one batch dim, leading in both")
        acc_l, da, db = da[0], da[1:], db[1:]
        for t in (a_tensor, b_tensor):
            if t.spec.contiguous == acc_l:
                raise EmitError("E-LAYOUT", f"operand {t.name} is contiguous along its batch dim {acc_l}", matmul_where, "the batch dim is the slowest dim: declare the operand contiguous along another dim")
    shared = [d for d in da if d in db]
    if len(shared) != 1:
        raise EmitError("E-EXTENT", f"operands {a_tensor.name}{list(a_tensor.spec.dims)} and {b_tensor.name}{list(b_tensor.spec.dims)} share {len(shared)} dims; a product reduces over exactly one", matmul_where, "give them one common dim (the reduction)")
    acc_k = shared[0]
    acc_m = next(d for d in da if d != acc_k)
    acc_n = next(d for d in db if d != acc_k)
    _seen_blk: set[int] = set()
    for t in (a_tensor, b_tensor, *tensors, *(out_t for _, out_t, _ in stores)):
        if id(t) in _seen_blk:
            continue
        _seen_blk.add(id(t))
        if t.spec.kind == "block":
            t.spec.bs.realisable(t.where or matmul_where or where, t.role)
    _mxf8f6f4_ok = (
        a_tensor.spec.kind == "block"
        and b_tensor.spec.kind == "block"
        and a_tensor.spec.bs.scale == dt.e8m0
        and b_tensor.spec.bs.scale == dt.e8m0
        and a_tensor.spec.bs.block == 32
        and b_tensor.spec.bs.block == 32
        and a_tensor.spec.bs.elem in (dt.e4m3, dt.e5m2, dt.e2m1)
        and b_tensor.spec.bs.elem in (dt.e4m3, dt.e5m2, dt.e2m1)
    )
    if a_tensor.spec.kind != b_tensor.spec.kind or (a_tensor.spec.dtype != b_tensor.spec.dtype and not _mxf8f6f4_ok):
        raise EmitError("E-DTYPE", f"operands {a_tensor.name}: {a_tensor.spec} and {b_tensor.name}: {b_tensor.spec}: no implicit conversion", matmul_where, "give both operands the same type (or a valid E8M0/32 MXF8F6F4 pair)")
    for t in (a_tensor, b_tensor):
        if t.spec.kind == "block" and t.spec.along != acc_k:
            raise EmitError(
                "E-LAYOUT",
                f"block-scaled product operand {t.name} has blocks along {t.spec.along}, not reduction dim {acc_k}",
                t.where or matmul_where,
                f"declare {t.name} with .along({acc_k.name}) or .major({acc_k.name})",
            )
    _seen_dim_typ: dict[str, int | None] = {}
    for d in dim_list:
        if d.name in _seen_dim_typ and _seen_dim_typ[d.name] != d.typical:
            raise EmitError(
                "E-DIM",
                f"dim {d.name!r} declared twice with different extents ({_seen_dim_typ[d.name]} vs {d.typical})",
                d.where or where,
                f"use one Dim object for {d.name} or give distinct names",
            )
        _seen_dim_typ[d.name] = d.typical

    # Validate optional chained second product
    chain_spec = None
    if chain is not None:
        mid_node, v_tensor, cw = chain
        if v_tensor.role != "input" or v_tensor.spec.kind != "data" or len(v_tensor.spec.dims) != 2:
            raise EmitError("E-TYPE", f"chained operand {v_tensor!r} must be a 2-D dense input tensor", cw, "BF16[S, D]")
        if acc_l is not None:
            raise EmitError("E-FAMILY", "batched chained products are not yet supported", cw, "use 2-D Q[M, D], K[S, D], V[S, D]")
        if a_tensor.spec.dtype != dt.bf16 or v_tensor.spec.dtype != dt.bf16:
            raise EmitError("E-DTYPE", "chained two-product fusion currently supports BF16 operands only", cw, "declare Q, K, V as BF16")
        if v_tensor.spec.dims[0] != acc_n or v_tensor.spec.dims[1] != acc_k:
            raise EmitError("E-EXTENT", f"chained operand {v_tensor.name}{list(v_tensor.spec.dims)} must have dims [{acc_n}, {acc_k}]", cw, f"BF16[{acc_n}, {acc_k}]")
        if v_tensor.spec.contiguous != v_tensor.spec.dims[1]:
            raise EmitError("E-LAYOUT", f"chained operand {v_tensor.name} must be contiguous along {v_tensor.spec.dims[1]}", cw, f"BF16[{acc_n}, {acc_k}]")
        chain_spec = (acc_m, acc_n, acc_k)

    # Detect Split-K: 2-D operands with a single 3-D FP32 partial output F32[S, M, N](a @ b.T)
    split_k = False
    if acc_l is None and chain is None and any(len(out_t.spec.dims) == 3 for _, out_t, _ in stores):
        if taps or blockreds or picks or inplace_pairs or symmetric:
            raise EmitError(
                "E-FAMILY",
                f"program {name!r}: split-K output does not support taps, block reductions, picks, in-place, or symmetric mode",
                stores[0][2] or where,
                "return a single FP32 partial output F32[S, M, N](a @ b.T)",
            )
        if len(stores) != 1:
            raise EmitError(
                "E-FAMILY",
                f"program {name!r}: split-K requires a single FP32 partial output",
                stores[0][2] or where,
                'return {"c": F32[S, M, N](a @ b.T)}',
            )
        if epi_inputs:
            raise EmitError(
                "E-FAMILY",
                f"program {name!r}: split-K output does not support epilogue inputs (apply epilogue after reducing partials)",
                stores[0][2] or where,
                'return {"c": F32[S, M, N](a @ b.T)} and fuse any epilogue in the reduction kernel',
            )
        val0, out0, sw0 = stores[0]
        dims0 = tuple(out0.spec.dims)
        if out0.spec.kind != "data" or out0.spec.dtype != dt.f32:
            raise EmitError(
                "E-DTYPE",
                f"split-K output {out0.name}: expected dense float32 partial output, got {out0.spec}",
                sw0,
                "use F32[S, M, N](a @ b.T)",
            )
        if len(dims0) != 3 or dims0[1:] != (acc_m, acc_n) or dims0[0] in (acc_m, acc_n, acc_k):
            raise EmitError(
                "E-EXTENT",
                f"split-K output {out0.name}{list(dims0)} must have shape [S, {acc_m}, {acc_n}] with a fresh split dim S",
                sw0,
                f"declare {out0.name} as F32[S, {acc_m}, {acc_n}](a @ b.T)",
            )
        if out0.spec.contiguous == dims0[0]:
            raise EmitError(
                "E-LAYOUT",
                f"split-K output {out0.name} is contiguous along its split dim {dims0[0]}",
                sw0,
                f"declare {out0.name} contiguous along {acc_m} or {acc_n}",
            )
        if not (val0.node.op == "in" and val0.node.attr == (0, "acc")):
            raise EmitError(
                "E-FAMILY",
                f"split-K output {out0.name} must store the accumulator directly (apply elementwise epilogue after reducing slices)",
                sw0,
                'return {"c": F32[S, M, N](a @ b.T)}',
            )
        split_k = True
        acc_l = dims0[0]

    # Validate epilogue inputs (scalar, 1-D row/col vector, or full product dims)
    for t in epi_inputs:
        if t.spec.kind == "scalar":
            if t.spec.device and t.spec.dtype != dt.f32:
                raise EmitError(
                    "E-DTYPE",
                    f"GEMM device scalar input {t.name}: {t.spec.dtype.name}",
                    t.where,
                    "F32.device_scalar",
                )
            continue
        if len(t.spec.dims) == 1:
            if _check_vector_kind(t, acc_m, acc_n, acc_l, t.where) is None:
                raise EmitError(
                    "E-EXTENT",
                    f"epilogue input {t.name}{list(t.spec.dims)} is over neither the product's rows nor its columns",
                    t.where,
                    f"declare {t.name} over ({acc_m},) or ({acc_n},)",
                )
        else:
            _check_over_product(t, acc_m, acc_n, acc_l, chain_spec, t.where, "epilogue input")

    # Validate stores, taps, blockreds, picks, inplace
    if not stores and not taps and not blockreds and not picks:
        raise EmitError("E-FAMILY", f"program {name!r} stores no output", where, "return at least one output tensor")
    for val, out_t, sw in stores:
        if out_t.role != "output" or out_t.spec.kind == "scalar":
            raise EmitError("E-TYPE", f"store into {out_t!r}: not a tensor output", sw, "declare a tensor output")
        _check_over_product(out_t, acc_m, acc_n, acc_l, chain_spec, sw, "output")
        vd = val.dtype
        if out_t.spec.kind == "data" and vd != dt.f32 and vd != out_t.spec.dtype:
            raise EmitError("E-ROUND2", f"storing a {vd} value into a {out_t.spec.dtype} output rounds twice", sw, f"round_to(x, {out_t.spec.dtype}) once, or store the float32 value")

    for val, red, into_t, tw in taps:
        if red != "absmax":
            raise EmitError("E-TAP", f"tap reduce {red!r}", tw, "reduce='absmax'")
        if into_t.spec.kind != "scalar" or into_t.spec.dtype != dt.f32:
            raise EmitError("E-TAP", f"tap target {into_t!r} must be a float32 scalar output", tw, "F32.scalar")

    for val, bop, out_t, bw, _eps in blockreds:
        if bop not in ("sum", "max", "lse", "rstd", "colsum"):
            raise EmitError("E-BLOCK", f"block reduction {bop!r}", bw, "'sum', 'max', 'lse', 'rstd' or 'colsum'")
        expected_kind = "col_blocks" if bop == "colsum" else "blocks"
        if out_t.role != "output" or out_t.spec.kind != expected_kind:
            raise EmitError("E-BLOCK", f"block reduction target {out_t!r}: expected {expected_kind}", bw,
                            "F32.col_blocks(128)[M, N]" if bop == "colsum" else "F32.blocks(128)[M, N]")

    for val, idx_t, out_t, pkw in picks:
        if acc_l is not None:
            raise EmitError("E-PICK", "a pick is a plain product's epilogue sink", pkw, "declare the product first (not batched)")
        if idx_t.role != "input" or idx_t.spec.kind != "data" or tuple(idx_t.spec.dims) != (acc_m,) or idx_t.spec.dtype not in (dt.i32, dt.i64):
            raise EmitError("E-PICK", f"pick index {idx_t!r}: an int32 / int64 input over the product's rows", pkw, f"I64[{acc_m}]")
        if out_t.role != "output" or out_t.spec.kind != "data" or tuple(out_t.spec.dims) != (acc_m,) or out_t.spec.dtype != dt.f32:
            raise EmitError("E-PICK", f"pick target {out_t!r}: an FP32 output over the product's rows", pkw, f"F32[{acc_m}]")

    seen_ip_o, seen_ip_i = set(), set()
    for o_t, i_t, ipw in inplace_pairs:
        for t, role in ((o_t, "output"), (i_t, "input")):
            if t.role != role or t.spec.kind != "data":
                raise EmitError("E-INPLACE", f"in-place {role} {t!r}: not a dense {role} tensor", ipw, "inplace={output: input}")
        if (o_t.spec.dtype, o_t.spec.dims, o_t.spec.contiguous) != (i_t.spec.dtype, i_t.spec.dims, i_t.spec.contiguous):
            raise EmitError("E-INPLACE", f"output {o_t.name}: {o_t.spec} and input {i_t.name}: {i_t.spec} are not one tensor: an in-place pair has one dtype, dims and contiguous dim", ipw, f"declare {i_t.name} as the same type as {o_t.name}")
        if o_t.name in seen_ip_o or i_t.name in seen_ip_i:
            raise EmitError("E-INPLACE", f"{o_t.name} / {i_t.name}: already in an in-place pair", ipw, "one input per in-place output, one output per input")
        seen_ip_o.add(o_t.name)
        seen_ip_i.add(i_t.name)
        if i_t not in epi_inputs or not any(i_t in v.inputs for v in values_dict.values()):
            raise EmitError("E-INPLACE", f"in-place input {i_t.name} is not read by the epilogue: there is nothing to accumulate", ipw, f"read {i_t.name} in the epilogue (acc + {i_t.name}), or store into a plain output")
        if not any(s_o is o_t for _, s_o, _ in stores):
            raise EmitError("E-INPLACE", f"in-place output {o_t.name} is never stored", ipw, f"store value into {o_t.name}")

    # Dim role mapping
    ren = {acc_m: "M", acc_n: "N", acc_k: "K"}
    dim_map_list: list[tuple[str, Any]] = [("M", acc_m), ("N", acc_n), ("K", acc_k)]
    if acc_l is not None:
        ren[acc_l] = "L"
        dim_map_list.append(("L", acc_l))
    dims = tuple((k, d.typical) for k, d in dim_map_list)
    dim_names = tuple((k, d.name) for k, d in dim_map_list)
    dim_meta = {k: (d.where, d.seq) for k, d in dim_map_list}
    for d in dim_list:
        dim_meta[f"decl:{d.name}"] = (d.where, d.seq)
    dim_decls = tuple((d.name, d.typical) for d in dim_list)
    size_hints = tuple((k, d.typical) for k, d in dim_map_list if d.typical is not None)

    def _dims_of(t):
        try:
            return tuple(ren[d] for d in t.spec.dims if d is not acc_l and d != acc_l)
        except KeyError as e:
            raise EmitError("E-DIM", f"{t.name} uses dim {e.args[0]}, which the product does not have", t.where, f"declare it over the product's dims ({acc_m}, {acc_n}, {acc_k})")

    def _batch_of(t):
        return "L" if acc_l is not None and acc_l in t.spec.dims else ""

    # Build declared TensorDecls and IR-ordered GraphValues (matching lang._lower argument order)
    decls = tuple(_spec_to_decl(t.name, t.role, t.spec) for t in tensors)
    node_where: dict[str, Where | None] = {f"decl:{t.name}": t.where for t in tensors}
    values: dict[str, GraphValue] = {}
    ir_input_order: list[str] = []

    later = max(tensors.index(a_tensor), tensors.index(b_tensor))
    for i, t in enumerate(tensors):
        if t.role == "input":
            if t.spec.kind == "block" and t not in (a_tensor, b_tensor):
                raise EmitError("E-TYPE", f"block-scaled input {t.name} is not a product operand", t.where, "a block-scaled input feeds the product")
            if t.spec.kind == "scalar":
                gv = GraphValue(
                    t.name,
                    ValueType(t.spec.dtype, (), major=None),
                    "scalar_in",
                    kind="dscalar" if t.spec.device else "data",
                    in_ir_inputs=True,
                )
            else:
                gv = GraphValue(t.name, ValueType(t.spec.dtype, _dims_of(t), major=ren[t.spec.contiguous]), "input", batch=_batch_of(t), in_ir_inputs=True, pair_mode=str(t.spec.pair_mode or ""))
        elif t.spec.kind == "scalar":
            gv = GraphValue(t.name, ValueType(t.spec.dtype, (), major=None), "scalar_out", in_ir_inputs=True)
        elif t.spec.kind == "blocks":
            r, c = _dims_of(t)
            if (r, c) != ("M", "N"):
                raise EmitError("E-BLOCK", f"{t.name}: blocks of {t.spec.dims[1]} along rows {t.spec.dims[0]}: a block reduction runs along the product's N ({acc_n}), one value per row of M ({acc_m})", t.where, f"F32.blocks({t.spec.per})[{acc_m}, {acc_n}]")
            gv = GraphValue(t.name, ValueType(dt.f32, (r, c), major=c, vec=int(t.spec.per)), "output", kind="blocks", along=c, in_ir_inputs=True)
        elif t.spec.kind == "col_blocks":
            r, c = _dims_of(t)
            if (r, c) != ("M", "N"):
                raise EmitError("E-BLOCK", f"{t.name}: col_blocks must be over ({acc_m}, {acc_n})", t.where, f"F32.col_blocks({t.spec.per})[{acc_m}, {acc_n}]")
            gv = GraphValue(t.name, ValueType(dt.f32, (r, c), major=c, vec=int(t.spec.per)), "output", kind="col_blocks", along=r, in_ir_inputs=True)
        else:
            gv = GraphValue(t.name, ValueType(t.spec.dtype, _dims_of(t), major=ren[t.spec.contiguous]), "output", batch=_batch_of(t), in_ir_inputs=True, pair_mode=str(t.spec.pair_mode or ""))
        values[t.name] = gv
        node_where[f"val:{t.name}"] = t.where
        ir_input_order.append(t.name)

        if t.role == "output" and t.spec.kind == "block":
            sf_name = f"{t.name}_sf"
            sf_gv = GraphValue(
                sf_name,
                ValueType(t.spec.bs.scale, gv.vtype.shape, major=gv.vtype.major, vec=int(t.spec.bs.block)),
                "output",
                kind="scale",
                of=t.name,
                along=ren[t.spec.along],
                sf_layout=t.spec.bs.layout,
                batch=gv.batch,
                in_ir_inputs=True,
                pair_mode=gv.pair_mode,
            )
            values[sf_name] = sf_gv
            node_where[f"val:{sf_name}"] = t.where
            ir_input_order.append(sf_name)

        if i == later and a_tensor.spec.kind == "block":
            for o in (a_tensor, b_tensor):
                og = values[o.name]
                sf_name = f"{o.name}_sf"
                sf_gv = GraphValue(
                    sf_name,
                    ValueType(o.spec.bs.scale, og.vtype.shape, major=og.vtype.major, vec=int(o.spec.bs.block)),
                    "input",
                    kind="scale",
                    of=o.name,
                    along=og.vtype.major if og.vtype.major is not None else "",
                    sf_layout=o.spec.bs.layout,
                    batch=og.batch,
                    in_ir_inputs=True,
                )
                values[sf_name] = sf_gv
                node_where[f"val:{sf_name}"] = o.where
                ir_input_order.append(sf_name)

    # Operand layout & MMA op validation
    for t in (a_tensor, b_tensor):
        g = values[t.name]
        if g.vtype.major != "K" and not (
            t.spec.dtype.width == 16 and t.spec.kind != "block"
            or t.spec.kind == "block" and t.spec.bs.elem == dt.e4m3
        ):
            raise EmitError(
                "E-LAYOUT",
                f"operand {t.name} is contiguous along {t.spec.contiguous}, not along the reduction dim {acc_k}: "
                "only a 16-bit operand, or an MX8 (E4M3) one, may be (the shared-memory tile is read "
                "by a transposing ldmatrix); another 8-bit format is written K-major by its producer",
                t.where,
                f"declare {t.name} with .major({acc_k})",
            )

    if a_tensor.spec.kind == "block":
        fa, fb = a_tensor.spec.bs, b_tensor.spec.bs
        if (fa.elem, fa.scale, fa.block) != (fb.elem, fb.scale, fb.block):
            if not (fa.scale == dt.e8m0 and fb.scale == dt.e8m0 and fa.block == 32 and fb.block == 32
                    and fa.elem in (dt.e4m3, dt.e5m2, dt.e2m1) and fb.elem in (dt.e4m3, dt.e5m2, dt.e2m1)):
                raise EmitError("E-BLOCK", f"operands of incompatible block-scaled formats ({fa.name} x {fb.name}): mixed products require E8M0/32 MXF8F6F4 operands", matmul_where, "use matching formats (MX8, MXFP4, NVFP4) or an E8M0/32 mixed pair (e.g. MX8 x MXFP4, MX8 x MX8_E5M2)")

    pins: dict[str, Any] = {}
    pin_why: dict[str, str] = {}
    pin_where: dict[str, Where | None] = {}
    for pfields, pwhy, pw in pins_list:
        for pk, pv in pfields.items():
            pins[pk] = pv
            pin_why[pk] = pwhy
            pin_where[pk] = pw

    decl_a = next(d for d in decls if d.name == a_tensor.name)
    decl_b = next(d for d in decls if d.name == b_tensor.name)
    mma_op = _select_product_mma_op(
        decl_a, target, matmul_where, decl_b=decl_b, k_extent=acc_k.typical, k_dim=acc_k.name,
    )
    mma_where = matmul_where

    tbl: dict[tuple[Any, ...], _expr.Node] = {}
    wmap: dict[tuple[Any, ...], Where | None] = {}
    expr_spans: dict[str, Any] = {}
    span_seen: dict[int, int] = {}
    ops: list[MacroOp] = []
    op_seq = 0

    def _oid(pfx: str) -> str:
        nonlocal op_seq
        op_seq += 1
        return f"{pfx}{op_seq}"

    # 1. ProductOp
    prod_id = _oid("prod")
    values[f"$val:{prod_id}:acc"] = GraphValue(vid="acc", vtype=ValueType(dt.f32, ("M", "N")), role="value", producer=prod_id)
    tile_blocks: list[tuple[str, tuple[str, ...]]] = [(a_tensor.name, ("bM", "bK")), (b_tensor.name, ("bN", "bK"))]
    scales: tuple[tuple[str, str], ...] = ()
    if a_tensor.spec.kind == "block":
        sfa_n, sfb_n = f"{a_tensor.name}_sf", f"{b_tensor.name}_sf"
        tile_blocks.extend([(sfa_n, ("bM", "bK")), (sfb_n, ("bN", "bK"))])
        scales = ((values[sfa_n].along, sfa_n), (values[sfb_n].along, sfb_n))
    for ti in range(len(tile_blocks)):
        node_where[f"tile:{prod_id}:{ti}"] = matmul_where
    node_where[f"chan:{prod_id}"] = matmul_where
    node_where[f"reg:{prod_id}"] = mma_where
    node_where[f"op:{prod_id}"] = mma_where

    chain_mid = None
    chain_v = None
    if chain is not None:
        mid_node, v_tensor, cw = chain
        chain_mid, _ = intern_expr(mid_node, table=tbl, where_map=wmap)
        chain_v = v_tensor.name
        expr_spans[f"chain:{prod_id}"] = _capture_spans(mid_node, span_seen)
        node_where[f"chain:{prod_id}"] = cw

    ops.append(
        ProductOp(
            op_id=prod_id,
            a=a_tensor.name,
            b=b_tensor.name,
            out="acc",
            scales=scales,
            batched=(acc_l is not None and not split_k),
            split_k=split_k,
            symmetric=bool(symmetric),
            mma_op=mma_op,
            atom=None,
            channel_name="SmemAB",
            tile_blocks=tuple(tile_blocks),
            channel_fill="tma",
            channel_drain="ldmatrix",
            channel_producer="load",
            channel_consumer="compute",
            channel_stages=None,
            channel_space="smem",
            acc_layout="mma_accumulator",
            acc_owner="compute",
            chain_mid=chain_mid,
            chain_v=chain_v,
        )
    )

    # 2. Epilogue MapOps in order of first use by sinks (matching lang._lower)
    use_order: list[Any] = []
    for v, _, _ in stores:
        if v not in use_order:
            use_order.append(v)
    for v, _, _, _ in taps:
        if v not in use_order:
            use_order.append(v)
    for v, _, _, _, _ in blockreds:
        if v not in use_order:
            use_order.append(v)
    for v, _, _, _ in picks:
        if v not in use_order:
            use_order.append(v)

    for v in use_order:
        eid = _oid("epi")
        ins = ("acc",) + tuple(t.name for t in v.inputs)
        node_in, _ = intern_expr(v.node, table=tbl, where_map=wmap)
        expr_spans[f"epi:{eid}:{v.name}"] = _capture_spans(v.node, span_seen)
        node_where[f"op:{eid}"] = v.where
        values[f"$val:{eid}:{v.name}"] = GraphValue(vid=v.name, vtype=ValueType(v.node.dtype, ("M", "N")), role="value", producer=eid)
        ops.append(MapOp(op_id=eid, inputs=ins, outputs=(v.name,), bodies={v.name: node_in}, is_epilogue=True, acc_name="acc"))

    # 3. Stores & Quantizes
    nc_map = norm_consts or {}
    block_out_names = {o.name for _v, o, _sw in stores if o.spec.kind == "block"}
    for bad_k, bad_nc in nc_map.items():
        if bad_nc and bad_k not in block_out_names:
            raise EmitError(
                "E-TYPE",
                f"output {bad_k!r}: norm_const={bad_nc!r} requires a block-scaled NVFP4_RNE output",
                where,
                "use NVFP4_RNE(..., norm_const=...)",
            )
    for v, o, sw in stores:
        if o.spec.kind == "block":
            qid = _oid("q")
            node_where[f"op:{qid}"] = sw
            sf_gv = values[f"{o.name}_sf"]
            nc_name = nc_map.get(o.name, "")
            if nc_name:
                if chain is not None:
                    raise EmitError(
                        "E-TYPE",
                        f"output {o.name!r}: norm_const={nc_name!r} is not supported on a chained GEMM",
                        sw,
                        "use NVFP4_RNE(..., norm_const=...) on a single GEMM product",
                    )
                if o.spec.pair_mode:
                    raise EmitError(
                        "E-TYPE",
                        f"output {o.name!r}: norm_const={nc_name!r} is not supported with pair_mode={o.spec.pair_mode!r}",
                        sw,
                        "use NVFP4_RNE(..., norm_const=...) without .compact_pairs/.paired",
                    )
                if o.spec.bs.rule != "nv_rne":
                    raise EmitError(
                        "E-TYPE",
                        f"output {o.name!r}: norm_const={nc_name!r} requires NVFP4_RNE (rule 'nv_rne'), got rule {o.spec.bs.rule!r}",
                        sw,
                        "use NVFP4_RNE(..., norm_const=...)",
                    )
                nc_gv = values.get(nc_name)
                if nc_gv is None or nc_gv.role != "scalar_in" or nc_gv.kind != "dscalar" or nc_gv.vtype.dtype != dt.f32:
                    raise EmitError(
                        "E-TYPE",
                        f"output {o.name!r}: norm_const={nc_name!r} must name an F32.device_scalar input parameter",
                        sw,
                        f"declare {nc_name}: F32.device_scalar in the kernel signature",
                    )
            ops.append(
                QuantiseOp(
                    op_id=qid,
                    source=v.name,
                    out_codes=o.name,
                    out_scales=sf_gv.vid,
                    axis=sf_gv.along,
                    vec=int(sf_gv.vtype.vec),
                    via=None,
                    round_to=v.dtype if v.dtype != dt.f32 else None,
                    role="compute",
                    is_gemm_sink=True,
                    pair_mode=str(o.spec.pair_mode or ""),
                    rule=o.spec.bs.rule,
                    norm_const=nc_name,
                )
            )
        else:
            sid = _oid("st")
            node_where[f"op:{sid}"] = sw
            ops.append(StoreOp(op_id=sid, source=v.name, dest=o.name, pair_mode=str(o.spec.pair_mode or "")))
            if symmetric:
                orig = values[o.name]
                mname = f"{o.name}_mirror"
                mmaj = "M" if orig.vtype.major == "N" else "N"
                values[mname] = GraphValue(
                    vid=mname,
                    vtype=orig.vtype.with_major(mmaj),
                    role="output",
                    kind="data",
                    batch=orig.batch,
                    mirror_of=o.name,
                    in_ir_inputs=False,
                )
                node_where[f"val:{mname}"] = sw
                msid = _oid("st")
                node_where[f"op:{msid}"] = sw
                ops.append(StoreOp(op_id=msid, source=v.name, dest=mname))

    # 4. Block reductions, Picks, Taps
    for v, bop, o, bw, eps in blockreds:
        bid = _oid("bred")
        node_where[f"op:{bid}"] = bw
        eps_f = (1e-6 if eps is None else float(eps)) if bop == "rstd" else 0.0
        rkind = "col_block" if bop == "colsum" else "block"
        ops.append(ReduceOp(op_id=bid, kind=rkind, reduce_op=bop, source=v.name, out=o.name, eps=eps_f))

    for v, idx_t, o, pkw in picks:
        pid = _oid("pick")
        node_where[f"op:{pid}"] = pkw
        ops.append(GatherOp(op_id=pid, kind="pick", source=v.name, index=idx_t.name, out=o.name, is_gemm_sink=True))

    for v, red, o, tw in taps:
        tid = _oid("tap")
        node_where[f"op:{tid}"] = tw
        ops.append(TapOp(op_id=tid, kind=red, source=v.name, dest=o.name, via="shuffle"))

    # Intern block_nodes and pick_nodes for canonical_text
    bn_interned = tuple(intern_expr(n, table=tbl, where_map=wmap)[0] for n in block_nodes)
    pn_interned = tuple(intern_expr(n, table=tbl, where_map=wmap)[0] for n in pick_nodes)

    return ProgramGraph(
        name=name,
        target=target,
        dims=dims,
        values=values,
        ops=tuple(ops),
        contracts=tuple(contracts),
        symmetric=bool(symmetric),
        pins=pins,
        where=where,
        expr_where=wmap,
        dim_names=dim_names,
        dim_decls=dim_decls,
        size_hints=size_hints,
        batch=(acc_l is not None),
        family=None,
        inplace=tuple((o.name, i.name) for o, i, _ in inplace_pairs),
        colmean=(),
        ir_input_order=tuple(ir_input_order),
        free_tensor_order=(),
        decls=decls,
        epi_input_order=tuple(t.name for t in epi_inputs),
        domains=(),
        shape_dims=(),
        batch_dim_name="",
        block_nodes=bn_interned,
        pick_nodes=pn_interned,
        value_order=tuple(values_dict.keys()),
        pin_why=pin_why,
        pin_where=pin_where,
        dim_meta=dim_meta,
        node_where=node_where,
        expr_spans=expr_spans,
        sugar=sugar,
    )
def build_pre_mapped_product_graph(
    *,
    name: str,
    target: str,
    where: Where | None,
    dim_list: list[Any],
    in_tensors: list[Any],
    w_name: str,
    x_name: str,
    out_tensor: Any,
    pre_node: _expr.Node,
    post_node: _expr.Node,
    pins_list: list[tuple[dict[str, Any], str, Where | None]],
    sugar: str | None = None,
) -> ProgramGraph:
    """Build a pure data-flow multi-stage graph ``MapOp(pre) -> ProductOp(pre @ w.T) -> [MapOp(post)] -> StoreOp``."""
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

    for t_in in in_tensors:
        sp = t_in.spec
        if sp.kind == "block":
            sp.bs.realisable(t_in.where or where, "input")
        r_decl = "scalar_in" if sp.kind == "scalar" else "input"
        decls_list.append(_spec_to_decl(t_in.name, r_decl, sp))
        if sp.kind == "scalar":
            vt = ValueType(sp.dtype, (), None, 1)
            gv = GraphValue(
                t_in.name,
                vt,
                "scalar_in",
                None,
                "dscalar" if sp.device else "data",
                in_ir_inputs=True,
            )
            sc_names.append(t_in.name)
        else:
            vt = ValueType(sp.dtype, tuple(d.name for d in sp.dims), sp.contiguous.name, 1)
            gv = GraphValue(t_in.name, vt, "input", None, "data", in_ir_inputs=True)
        ir_in_order.append(t_in.name)
        values[t_in.name] = gv
        node_where[f"val:{t_in.name}"] = t_in.where or where
        node_where[f"decl:{t_in.name}"] = t_in.where or where

    osp = out_tensor.spec
    if osp.kind == "block":
        osp.bs.realisable(out_tensor.where or where, "output")
    decls_list.append(_spec_to_decl(out_tensor.name, "output", osp))
    ovt = ValueType(osp.dtype, tuple(d.name for d in osp.dims), osp.contiguous.name, 1)
    values[out_tensor.name] = GraphValue(out_tensor.name, ovt, "output", None, "data", in_ir_inputs=False)
    node_where[f"val:{out_tensor.name}"] = out_tensor.where or where
    node_where[f"decl:{out_tensor.name}"] = out_tensor.where or where

    x_t = next(t for t in in_tensors if t.name == x_name)
    w_t = next(t for t in in_tensors if t.name == w_name)
    m_d, k_d = x_t.spec.dims[0].name, x_t.spec.dims[1].name
    n_d = w_t.spec.dims[0].name

    values["pre_act"] = GraphValue("pre_act", ValueType(dt.bf16, (m_d, k_d), k_d, 1), "value", "map0")
    values["prod_acc"] = GraphValue("prod_acc", ValueType(dt.f32, (m_d, n_d), n_d, 1), "value", "prod0")

    wmap: dict[tuple[Any, ...], Where] = {}
    int_pre, _ = intern_expr(pre_node, where_map=wmap)
    expr_spans: dict[str, tuple[Where | None, ...]] = {"pre:pre_act": _capture_spans(pre_node)}
    pre_in_names = tuple(t.name for t in in_tensors if t.name != w_name)

    ops: list[MacroOp] = [
        MapOp(op_id="map0", inputs=pre_in_names, outputs=("pre_act",), bodies={"pre_act": int_pre}, is_epilogue=False),
        ProductOp(op_id="prod0", a="pre_act", b=w_name, out="prod_acc", contract=k_d),
    ]
    is_passthrough = (post_node.op == "in" and post_node.attr == (0, "prod_acc"))
    if is_passthrough:
        ops.append(StoreOp(op_id="st0", source="prod_acc", dest=out_tensor.name, val_name="prod_acc"))
    else:
        int_post, _ = intern_expr(post_node, where_map=wmap)
        expr_spans["free:post_val"] = _capture_spans(post_node)
        node_where["free_val:post_val"] = where
        values["post_val"] = GraphValue("post_val", ValueType(dt.f32, tuple(d.name for d in osp.dims), osp.contiguous.name, 1), "value", "map1")
        ops.append(MapOp(op_id="map1", inputs=("prod_acc",), outputs=("post_val",), bodies={"post_val": int_post}, is_epilogue=False))
        ops.append(StoreOp(op_id="st0", source="post_val", dest=out_tensor.name, val_name="post_val"))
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
        family="model_ops",
        inplace=(),
        colmean=(),
        ir_input_order=tuple(ir_in_order),
        free_tensor_order=(),
        decls=tuple(decls_list),
        epi_input_order=tuple(sc_names),
        domains=(),
        shape_dims=(m_d, k_d),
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
