# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Free-form and specialized-family program graph builders."""

from __future__ import annotations

from .. import expr as _expr
from ..base import EmitError, Where, dt
from .nodes import GraphValue, MapOp, ReduceOp, StoreOp, _capture_spans, derive_macro_ops, intern_expr
from .program import ProgramGraph, _gtensor_to_gv, _gtensor_to_vtype, _spec_to_decl

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .nodes import MacroOp
    from typing import Any

from dataclasses import dataclass

@dataclass
class _SinkTensor:
    """Lightweight tensor record used during ``build_free_graph`` construction."""
    name: str
    dtype: Any
    dims: tuple
    major: str
    role: str
    where: Where | None
    kind: str = "data"
    of: Any = None
    vec: int = 0
    along: str = ""
    sf_layout: str = "cutlass_128x4"
    batch: str = ""
    seg: tuple = ()
    gather: str = ""
    cta: bool = False
    total: bool = False
    parity: int = -1
    column: int = -1
    mirror_of: Any = None


class _FamilyLowerSink:
    """Minimal sink passed to family ``spec.lower_fn`` inside ``build_free_graph`` (zero ``ir.Program`` built)."""

    def __init__(self, target: str, where: Where | None, dim_map: dict[str, Any], size_hints: dict[str, int], inputs: list[Any]):
        self.target = target
        self.where = where
        self.dim_map = dim_map
        self.size_hints = size_hints
        self.inputs = inputs

    def input(self, name, dtype, dims, major):
        t = _SinkTensor(name, dtype, tuple(dims), major, "input", Where.here())
        self.inputs.append(t)
        return t

    def output(self, name, dtype, dims, major):
        t = _SinkTensor(name, dtype, tuple(dims), major, "output", Where.here())
        self.inputs.append(t)
        return t

    def scalar_input(self, name, dtype):
        t = _SinkTensor(name, dtype, (), "", "scalar_in", Where.here())
        self.inputs.append(t)
        return t

    def scalar_output(self, name, dtype):
        t = _SinkTensor(name, dtype, (), "", "scalar_out", Where.here())
        self.inputs.append(t)
        return t
def _infer_free_roles(inputs: list[Any], all_tensors: list[Any], w: Where | None):
    """Determine (shape, kinds, batch_dim) for a non-product program (matches legacy lang.Program.roles)."""
    gathered = {t.name: t for t in inputs if t.spec.kind == "data" and t.spec.gather is not None}
    index_of = {t.name: t for t in all_tensors}
    for g in gathered.values():
        ix = index_of.get(g.spec.gather)
        if ix is None or len(ix.spec.dims) != 1 or ix.spec.dtype not in (dt.i32, dt.i64) or ix.spec.kind != "data":
            raise EmitError("E-EXTENT", f"{g.name}.by({g.spec.gather!r}): no int32 / int64 vector input of that name", g.where, f"declare {g.spec.gather}: I64[M]")
    segd = {t.name: t for t in inputs if t.spec.kind == "data" and t.spec.seg is not None}
    for g in segd.values():
        for nm in g.spec.seg[:2]:
            ix = index_of.get(nm)
            if ix is None or len(ix.spec.dims) != 1 or ix.spec.dtype != dt.i32 or ix.spec.kind != "data":
                raise EmitError("E-EXTENT", f"{g.name}.segments(...): no int32 vector input named {nm!r}", g.where, f"declare {nm}: I32[...]")
    bds = {t.spec.batch for t in inputs if t.spec.kind != "scalar" and t.spec.batch is not None}
    batch_dim = None
    if bds:
        if len(bds) > 1 or any(t.spec.batch is None for t in inputs if t.spec.kind != "scalar"):
            raise EmitError("E-EXTENT", "batched rows: every tensor of the program is batched over the one dim", w, "F16[M, D].batched(G) for each data input")
        if gathered or segd:
            raise EmitError("E-FAMILY", "batched rows with a gathered or segmented input: not built", w, "one program per batch entry")
        batch_dim = next(iter(bds))
    three = [t for t in inputs if t.spec.kind != "scalar" and len(t.spec.dims) == 3 and t.name not in gathered and t.name not in segd]
    two = [t for t in inputs if t.spec.kind != "scalar" and len(t.spec.dims) == 2 and t.name not in gathered and t.name not in segd]
    if three:
        if gathered or segd or batch_dim is not None:
            raise EmitError("E-FAMILY", "3-D grouped rows with gathered, segmented, or batched inputs: not built", w, "plain 3-D grouped tensors BF16[R, G, GS]")
        shape = tuple(three[0].spec.dims)
    elif not two and segd:
        g = next(iter(segd.values()))
        shape = (g.spec.seg[2], g.spec.dims[1])
    elif not two and gathered:
        g = next(iter(gathered.values()))
        shape = (index_of[g.spec.gather].spec.dims[0], g.spec.dims[1])
    elif two:
        shape = tuple(two[0].spec.dims)
    else:
        raise EmitError("E-EXTENT", "a program without a product has no 2-D input: nothing sets its rows and columns", w, "pass the 2-D input it maps or reduces, e.g. x: BF16[M, C]")

    is_3d = len(shape) == 3
    cols_dim = shape[-1]
    kinds: list[str] = []
    for t in inputs:
        sp = t.spec
        if sp.kind == "scalar":
            if sp.device and sp.dtype not in (dt.f32, dt.i32):
                raise EmitError("E-DTYPE", f"device scalar input {t.name}: {sp.dtype.name}", t.where, "F32.device_scalar or I32.device_scalar")
            if sp.dtype not in (dt.f32, dt.i32, dt.u32, dt.i64):
                raise EmitError("E-DTYPE", f"scalar input {t.name}: {sp.dtype.name}", t.where, "F32.scalar, I32.scalar, U32.scalar or I64.scalar")
            kinds.append("param")
        elif sp.kind == "block":
            raise EmitError("E-TYPE", f"block-scaled input {t.name} without a product", t.where, "a block-scaled input feeds a product; pass the BF16 values")
        elif sp.kind == "data" and sp.gather is not None:
            if tuple(sp.dims[1:]) != shape[1:] or index_of[sp.gather].spec.dims[0] != shape[0]:
                raise EmitError("E-EXTENT", f"{t.name}: a table of {sp.dims[1]} columns gathered by a vector over {index_of[sp.gather].spec.dims[0]} does not fit the program's {list(shape)}", t.where, "the table's columns are the program's, the index vector is over its rows")
            kinds.append("in")
        elif sp.kind == "data" and sp.seg is not None:
            if sp.dims[1] != shape[1] or sp.seg[2] != shape[0]:
                raise EmitError("E-EXTENT", f"{t.name}: segments over {sp.seg[2]} with {sp.dims[1]} columns do not fit the program's {list(shape)}", t.where, "the source's columns are the program's, the rows are its segments'")
            kinds.append("in")
        elif sp.kind == "data" and sp.dtype in (dt.i32, dt.i64) and (
            any(g.spec.gather == t.name for g in gathered.values()) or any(t.name in g.spec.seg[:2] for g in segd.values())
        ):
            kinds.append("row")
        elif sp.kind == "data" and sp.dtype in (dt.i32, dt.i64) and tuple(sp.dims) == shape[:1]:
            kinds.append("row")
        elif sp.dtype not in (dt.bf16, dt.f16, dt.f32, dt.e4m3, dt.e2m1, dt.i32, dt.u32, dt.u16, dt.u8, dt.i64):
            raise EmitError("E-DTYPE", f"input {t.name}: {sp.dtype.name} data; a program without a product reads BF16, F16, F32, I32, U32, U16, I64 or U8 (8-bit float inputs are not built)", t.where, f"declare {t.name} as BF16, F16, F32, I32, U32, U16, I64 or U8")
        elif tuple(sp.dims) == shape:
            if sp.contiguous != cols_dim:
                raise EmitError("E-LAYOUT", f"input {t.name} is contiguous along {sp.contiguous}, not along the columns dim {cols_dim}", t.where, f"declare {t.name} contiguous along {cols_dim}")
            kinds.append("in")
        elif is_3d and tuple(sp.dims) == shape[1:]:
            if sp.contiguous != cols_dim:
                raise EmitError("E-LAYOUT", f"input {t.name} is contiguous along {sp.contiguous}, not along the columns dim {cols_dim}", t.where, f"declare {t.name} contiguous along {cols_dim}")
            kinds.append("col")
        elif is_3d and tuple(sp.dims) == shape[:2]:
            kinds.append("row")
        elif tuple(sp.dims) == shape[:1]:
            kinds.append("row")
        elif not is_3d and len(sp.dims) == 2 and sp.dims[0] == shape[0] and sp.dims[1].typical is not None and sp.dims[1] != shape[1]:
            kinds.append("row" if sp.dims[1].typical == 1 else "in")
        elif tuple(sp.dims) == (cols_dim,):
            kinds.append("col")
        else:
            raise EmitError("E-EXTENT", f"input {t.name}{list(sp.dims)} is not over the program's rows and columns {list(shape)}, its rows {shape[0]} or its columns {cols_dim}", t.where, f"declare it over {list(shape)}, ({shape[0]},) or ({cols_dim},)")
    return shape, kinds, batch_dim
def build_free_graph(
    *,
    name: str,
    target: str,
    where: Where | None,
    dim_list: list[Any],
    tensors: list[Any],
    shape: tuple[Any, Any],
    batch_dim: Any,
    epi_inputs: tuple[Any, ...],
    values_dict: dict[str, Any],
    store_items: list[tuple[Any, Any, Where | None, dict[str, Any]]],
    inplace_pairs: list[tuple[Any, Any, Where | None]],
    domains_dict: dict[str, Any],
    pins_list: list[tuple[dict[str, Any], str, Where | None]],
    contracts: tuple[str, ...] = (),
    sugar: str | None = None,
    col_block_items: list[tuple[Any, Any, Where | None]] = (),
) -> ProgramGraph:
    """Validate and construct a non-product (map/row/reduction/family) ``ProgramGraph`` directly."""
    _seen_dim_typ: dict[str, int | None] = {}
    for d in list(dim_list) + [dm for t in tensors for dm in t.spec.dims]:
        if d.name in _seen_dim_typ and _seen_dim_typ[d.name] != d.typical:
            raise EmitError(
                "E-DIM",
                f"dim {d.name!r} declared twice with different extents ({_seen_dim_typ[d.name]} vs {d.typical})",
                d.where or where,
                f"use one Dim object for {d.name} or give distinct names",
            )
        _seen_dim_typ[d.name] = d.typical
    from ..lfam import registry
    from ..lang import BinsOf, ColumnOf, CtaOf, Dim, ParityOf, TotalOf

    if len(shape) == 3:
        rows, grp_dim, cols = shape
        full_want = (rows, grp_dim, cols)
        row_want = (rows, grp_dim)
    else:
        rows, cols = shape
        grp_dim = None
        full_want = (rows, cols)
        row_want = (rows,)
    stores: list[tuple[Any, Any, Where | None]] = []
    colreds: list[tuple[Any, Any, Where | None]] = []
    colmean: set[str] = set()

    for val, out_t, sw, flags in store_items:
        if out_t.role != "output" or out_t.spec.kind == "scalar":
            raise EmitError("E-TYPE", f"store into {out_t!r}: not a tensor output", sw, "declare a tensor output")
        col_idx = flags["column"]
        par_idx = flags["parity"]
        is_total = flags["total"]
        is_cta = flags["cta"]
        is_bins = flags["bins"]
        is_mean = flags["mean"]
        wrapped = out_t
        if col_idx is not None:
            odims = tuple(out_t.spec.dims)
            q = odims[1] if len(odims) == 2 else None
            if (out_t.spec.kind != "data" or q is None or q.typical is None or odims[0] != rows or q in shape
                    or val.node.kind != "row" or not isinstance(col_idx, int) or not 0 <= col_idx < q.typical):
                raise EmitError("E-EXTENT", f"store of a row value into column {col_idx!r} of {out_t.name}{[d.name for d in odims]}: an output over (rows, Q) with a fixed extent Q, a row value, a column below Q", sw, f"F32[{rows.name}, Q] with Q=<extent>")
            if any(isinstance(o, ColumnOf) and o.base is out_t and o.column == col_idx for _, o, _ in stores):
                raise EmitError("E-EXTENT", f"column {col_idx} of {out_t.name} is stored twice", sw, "one value per column")
            wrapped = ColumnOf(out_t.name, out_t.spec, out_t.role, out_t.where, out_t, col_idx)
        if par_idx is not None:
            odims = tuple(out_t.spec.dims)
            if out_t.spec.kind != "data" or len(odims) != 1 or odims[0] in shape or val.node.kind != "row" or par_idx not in (0, 1):
                raise EmitError("E-EXTENT", f"store of a row value into {out_t.name}{[d.name for d in odims]} by parity {par_idx!r}: an output over a dim of its own, a row value, parity 0 (even rows) or 1 (odd)", sw, "F32[H]")
            wrapped = ParityOf(out_t.name, out_t.spec, out_t.role, out_t.where, out_t, par_idx)
        if is_total:
            odims = tuple(out_t.spec.dims)
            if out_t.spec.kind != "data" or out_t.spec.dtype is not dt.f32 or len(odims) != 1 or odims[0] in shape or odims[0].typical != 1 or val.node.kind != "row":
                raise EmitError("E-EXTENT", f"total store of {val.name} into {out_t.name}{[d.name for d in odims]}: an FP32 output over a dim of extent 1, a row value", sw, "F32[T] with T=1")
            wrapped = TotalOf(out_t.name, out_t.spec, out_t.role, out_t.where, out_t)
        if is_cta:
            odims = tuple(out_t.spec.dims)
            if out_t.spec.kind != "data" or out_t.spec.dtype not in (dt.f32, dt.i32, dt.u32) or len(odims) != 1 or odims[0] in shape or val.node.kind != "row":
                raise EmitError("E-EXTENT", f"per-CTA store of {val.name} into {out_t.name}{[d.name for d in odims]}: an F32 / I32 / U32 vector over a dim of its own, a row value", sw, "F32[G], I32[G] or U32[G]")
            wrapped = CtaOf(out_t.name, out_t.spec, out_t.role, out_t.where, out_t)
        if is_bins:
            odims = tuple(out_t.spec.dims)
            if out_t.spec.kind != "data" or out_t.spec.dtype != dt.i32 or len(odims) != 1 or odims[0] in shape or val.node.op != "histogram":
                raise EmitError("E-EXTENT", f"histogram bin store of {val.name} into {out_t.name}{[d.name for d in odims]}: an I32 vector over a dim of its own, from ex.histogram_even", sw, "I32[B].bins(ex.histogram_even(x, lower, upper))")
            wrapped = BinsOf(out_t.name, out_t.spec, out_t.role, out_t.where, out_t)

        kind = val.node.kind
        if kind == "full" and tuple(wrapped.spec.dims) == (cols,) and wrapped.spec.kind == "data" and wrapped.spec.dtype in (dt.f32, dt.bf16, dt.f16):
            colreds.append((val, wrapped, sw))
            if is_mean:
                if wrapped.spec.dtype is not dt.f32:
                    raise EmitError("E-TYPE", "mean=True: a full-size value into an FP32 vector over the columns", sw, "F32[C]")
                colmean.add(wrapped.name)
            continue
        if is_mean:
            raise EmitError("E-TYPE", "mean=True: a full-size value into an FP32 vector over the columns", sw, "F32[C]")

        want = tuple(wrapped.spec.dims) if isinstance(wrapped, (ColumnOf, ParityOf, TotalOf, CtaOf, BinsOf)) else (full_want if kind == "full" else row_want if kind == "row" else None)
        if want is None:
            raise EmitError("E-EXTENT", f"store of a scalar value {val.name}: a reduction over everything is two programs", sw, "reduce each row (axis=-1), then the row values in a second program")
        if tuple(wrapped.spec.dims) != want:
            raise EmitError("E-EXTENT", f"output {wrapped.name}{list(wrapped.spec.dims)} does not hold a {kind} value: it is over {list(want)}", sw, f"declare {wrapped.name} over ({', '.join(d.name for d in want)},)")
        if wrapped.spec.kind == "block":
            if wrapped.spec.bs.is_2d_block:
                raise EmitError(
                    "E-BLOCK",
                    f"block-scaled output {wrapped.name}: 2-D block_shape {wrapped.spec.bs.block_shape} is not built without a product",
                    sw,
                    f"MX8.along({cols.name})",
                )
            wrapped.spec.bs.realisable(sw or where, "output")
            if wrapped.spec.along not in (cols, rows):
                raise EmitError("E-BLOCK", f"block-scaled output {wrapped.name} along {wrapped.spec.along}: without a product the row image (blocks along the columns dim {cols}) and the column image (along the rows dim {rows}) are built", sw, f"MX8.along({cols.name}) or MX8.along({rows.name})")
            if wrapped.spec.along == rows and kind != "full":
                raise EmitError("E-BLOCK", f"block-scaled output {wrapped.name} along {rows}: a column image of a {kind} value", sw, "a full-size value")
            if wrapped.spec.bs.elem not in (dt.e4m3, dt.e5m2):
                raise EmitError("E-BLOCK", f"block-scaled output {wrapped.name}: an {wrapped.spec.bs.name} output without a product is not built (the map's quantiser writes MX8: E4M3/E5M2 codes)", sw, f"MX8.along({cols.name}), or an {wrapped.spec.bs.name} output of a product (its epilogue)")
            ad = wrapped.spec.along
            if ad.typical is not None and ad.typical % wrapped.spec.bs.block:
                raise EmitError("E-EXTENT", f"block-scaled output {wrapped.name}: its dim {ad.name} = {ad.typical} is not a multiple of the {wrapped.spec.bs.block}-element block", sw, f"a {ad.name} that is a multiple of {wrapped.spec.bs.block}, or a BF16 output")
        vd = val.dtype
        if kind == "full" and val.node.op not in registry.full_ops() and val.node.op != "out_slot":
            for t in epi_inputs:
                is_small_row_tbl = len(t.spec.dims) == 2 and t.spec.dims[1] != cols and t.spec.dims[1].typical is not None
                if t.spec.kind == "data" and len(t.spec.dims) == 2 and t.spec.gather is None and t.spec.seg is None and not t.spec.dtype.is_float and not is_small_row_tbl:
                    raise EmitError("E-DTYPE", f"input {t.name}: {t.spec.dtype.name} data in a map/row program; integer 2-D inputs are built for reductions, scans and selects only", t.where, f"declare {t.name} as BF16, F16 or F32")
        if wrapped.spec.kind == "data":
            if not wrapped.spec.dtype.is_float:
                if vd != wrapped.spec.dtype:
                    raise EmitError("E-DTYPE", f"storing a {vd} value into a {wrapped.spec.dtype} output: integer outputs take values of the same dtype", sw, f"match the value and output dtypes ({wrapped.spec.dtype})")
            elif vd != dt.f32 and vd != wrapped.spec.dtype:
                raise EmitError("E-ROUND2", f"storing a {vd} value into a {wrapped.spec.dtype} output rounds twice", sw, f"round_to(x, {wrapped.spec.dtype}) once, or store the float32 value")
        stores.append((val, wrapped, sw))

    # Determine family
    fam = registry.detect_family(values_dict)
    if fam is None:
        reduces = any(n.op in _expr.ROWRED for v in values_dict.values() for n in _expr.nodes_of(v.node))
        if colreds:
            fam = "row"
        elif not reduces:
            fam = "map"
        else:
            fam = "row" if any(o.spec.kind == "block" or len(o.spec.dims) == len(full_want) for _, o, _ in stores) else "reduction"

    # Validate domains & inplace
    for k, dv in domains_dict.items():
        t_in = next((t for t in tensors if t.name == k and t.role == "input"), None)
        if t_in is None:
            raise EmitError("E-DOMAIN", f"domain of {k!r}: not an input tensor", where, "domains={input: 'nonneg'}")
        is_sc = t_in.spec.kind == "scalar"
        if (is_sc and (isinstance(dv, bool) or not isinstance(dv, (int, float)))) or (not is_sc and dv not in ("nonneg", "pos")):
            raise EmitError("E-DOMAIN", f"domain of {t_in.name}: {dv!r}", where, "'nonneg' or 'pos' for a tensor, a number for a run-time scalar")

    seen_ip_o, seen_ip_i = set(), set()
    spec = registry.get(fam)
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
        if fam == "reduction":
            raise EmitError("E-INPLACE", f"in-place {o_t.name} over {i_t.name}: a reduction stores no full-size output", ipw, "a map or row program, or a separate output")
        if spec is not None and not spec.allow_inplace:
            raise EmitError("E-INPLACE", f"in-place {o_t.name} over {i_t.name}: a {fam} cannot run in place", ipw, "a map, row or scan program, or a separate output")
        if not any(s_o is o_t for _, s_o, _ in stores):
            raise EmitError("E-INPLACE", f"in-place output {o_t.name} is never stored", ipw, f"store value into {o_t.name}")
        if not any(i_t in v.inputs for v in values_dict.values()):
            raise EmitError("E-INPLACE", f"in-place input {i_t.name} is not read by the epilogue", ipw, f"read {i_t.name} in the epilogue, or store into a plain output")

    # Collect pins
    pins: dict[str, Any] = {}
    pin_why: dict[str, str] = {}
    pin_where: dict[str, Where | None] = {}
    for pfields, pwhy, pw in pins_list:
        for pk, pv in pfields.items():
            pins[pk] = pv
            pin_why[pk] = pwhy
            pin_where[pk] = pw

    # Build _SinkTensor table & host input order (matching legacy families/lower.py without constructing ir.Program)
    ren = {rows: "R", grp_dim: "G", cols: "C"} if grp_dim is not None else {rows: "R", cols: "C"}
    dim_map: dict[str, Any] = {"R": rows, "G": grp_dim, "C": cols} if grp_dim is not None else {"R": rows, "C": cols}
    size_hints_d: dict[str, int] = {ren[d]: d.typical for d in shape if d.typical is not None}
    ir_inputs_gt: list[_SinkTensor] = []
    gt: dict[str, _SinkTensor] = {}
    scalars: list[_SinkTensor] = []
    segs = {t.spec.seg[0]: ("R1", t) for t in tensors if t.spec.kind == "data" and t.spec.seg is not None}
    segs.update({t.spec.seg[1]: ("S", t) for t in tensors if t.spec.kind == "data" and t.spec.seg is not None})

    for t in tensors:
        if t.spec.kind == "block":
            t.spec.bs.realisable(t.where or where, t.role)
        if t.spec.kind == "scalar":
            g = _SinkTensor(t.name, t.spec.dtype, (), "", "scalar_in", t.where, "dscalar" if t.spec.device else "data")
            scalars.append(g)
            gt[t.name] = g
            continue
        try:
            if t.spec.kind == "data" and t.spec.gather is not None:
                dim_map["V"] = t.spec.dims[0]
                if t.spec.dims[0].typical is not None:
                    size_hints_d["V"] = t.spec.dims[0].typical
                tdims = ("V", ren[t.spec.dims[1]])
            elif t.spec.kind == "data" and t.spec.seg is not None:
                dim_map["S"] = t.spec.dims[0]
                if t.spec.dims[0].typical is not None:
                    size_hints_d["S"] = t.spec.dims[0].typical
                tdims = ("S", ren[t.spec.dims[1]])
            elif t.name in segs:
                tdims = (segs[t.name][0],)
                dim_map.setdefault(tdims[0], t.spec.dims[0])
            elif (t.role == "output" and t.spec.kind == "data" and len(t.spec.dims) == 2 and t.spec.dims[1] not in ren
                  and t.spec.dims[0] in ren and t.spec.dims[1].typical is not None):
                qkey = next((k for k, d in dim_map.items() if k.startswith("Q") and d is t.spec.dims[1]), None)
                if qkey is None:
                    qkey = "Q" if "Q" not in dim_map else f"Q{sum(1 for k in dim_map if k.startswith('Q'))}"
                    dim_map[qkey] = t.spec.dims[1]
                    size_hints_d[qkey] = t.spec.dims[1].typical
                tdims = (ren[t.spec.dims[0]], qkey)
            elif (t.role == "input" and t.spec.kind == "data" and len(t.spec.dims) == 2 and t.spec.dims[1] not in ren
                  and t.spec.dims[0] in ren and t.spec.dims[1].typical is not None):
                kkey = next((k for k, d in dim_map.items() if k.startswith("K") and d is t.spec.dims[1]), None)
                if kkey is None:
                    kkey = "K" if "K" not in dim_map else f"K{sum(1 for k in dim_map if k.startswith('K'))}"
                    dim_map[kkey] = t.spec.dims[1]
                    size_hints_d[kkey] = t.spec.dims[1].typical
                tdims = (ren[t.spec.dims[0]], kkey)
            elif t.role == "output" and t.spec.kind == "data" and len(t.spec.dims) == 1 and t.spec.dims[0] not in ren:
                if any(isinstance(o, CtaOf) and o.base is t for _, o, _ in stores):
                    dim_map["G"] = t.spec.dims[0]
                    tdims = ("G",)
                elif any(isinstance(o, BinsOf) and o.base is t for _, o, _ in stores):
                    dim_map["B"] = t.spec.dims[0]
                    tdims = ("B",)
                elif t.spec.dims[0].typical == 1:
                    dim_map["T"] = t.spec.dims[0]
                    tdims = ("T",)
                else:
                    dim_map["H"] = t.spec.dims[0]
                    tdims = ("H",)
            else:
                tdims = tuple(ren[d] for d in t.spec.dims)
        except KeyError as e:
            raise EmitError("E-DIM", f"{t.name} uses dim {e.args[0]}, which is not the program's rows or columns", t.where, f"declare it over ({rows}, {cols}), ({rows},) or ({cols},)")
        major = ren[t.spec.contiguous] if t.spec.contiguous in ren else tdims[-1]
        if t.role == "output" and t.spec.kind == "col_blocks":
            g = _SinkTensor(t.name, dt.f32, tdims, major, t.role, t.where, kind="col_blocks", vec=int(t.spec.per), along="R")
        else:
            g = _SinkTensor(t.name, t.spec.dtype, tdims, major, t.role, t.where)
        ir_inputs_gt.append(g)
        if t.spec.kind == "data" and t.spec.gather is not None:
            g.gather = t.spec.gather
        if t.spec.kind == "data" and t.spec.seg is not None:
            g.seg = t.spec.seg[:2]
        gt[t.name] = g
        if t.role == "output" and any(isinstance(o, TotalOf) and o.base is t for _, o, _ in stores):
            part = _SinkTensor(f"{t.name}_part", dt.f32, ("G",), "G", "output", t.where)
            ir_inputs_gt.append(part)
            gt[f"{t.name}_part"] = part
        if t.role == "output" and any(o is t for _, o, _ in colreds):
            part = _SinkTensor(f"{t.name}_part", dt.f32, ("G", "C"), "C", "output", t.where)
            ir_inputs_gt.append(part)
            gt[f"{t.name}_part"] = part
        if t.role == "output" and t.spec.kind == "block":
            sf = _SinkTensor(f"{t.name}_sf", t.spec.bs.scale, g.dims, g.major, "output", t.where, "scale", g, t.spec.bs.block, ren[t.spec.along], t.spec.bs.layout, g.batch)
            ir_inputs_gt.append(sf)
            gt[f"{t.name}_sf"] = sf

    if batch_dim is not None:
        if fam != "row" or colreds or any(isinstance(o, (ColumnOf, ParityOf, TotalOf)) for _, o, _ in stores):
            raise EmitError("E-FAMILY", "batched rows: a row program with full-size and row outputs only", where, "one program per batch entry")
        dim_map["L"] = batch_dim
        if batch_dim.typical is not None:
            size_hints_d["L"] = batch_dim.typical
        for t in tensors:
            if t.spec.batch is not None and t.name in gt:
                gt[t.name].batch = "L"

    if spec is not None and spec.state_workspace:
        dim_map["H"] = Dim("H", 4)
        hdr = _SinkTensor("state_hdr", dt.i32, ("H",), "H", "output", where)
        ir_inputs_gt.append(hdr)
        gt["state_hdr"] = hdr
        dim_map["W"] = Dim("W", None)
        tiles = _SinkTensor("state_tiles", dt.i64, ("W",), "W", "output", where)
        ir_inputs_gt.append(tiles)
        gt["state_tiles"] = tiles

    if spec is not None and spec.lower_fn is not None:
        # Lightweight context carrying ONLY where, values, pins (no lang.Program, no ir.Program!)
        p_ctx = type("_Ctx", (), {"where": where, "values": values_dict, "pins": {k: (v, pin_why[k]) for k, v in pins.items()}})()
        sink = _FamilyLowerSink(target, where, dim_map, size_hints_d, ir_inputs_gt)
        spec.lower_fn(p_ctx, sink, gt)

    if fam == "rope":
        x_g = next(g for g in ir_inputs_gt if g.role == "input")
        out_gs = [g for g in ir_inputs_gt if g.role == "output"]
        ir_inputs_gt.clear()
        ir_inputs_gt.append(x_g)
        dim_map["T"] = Dim("T", None)
        dim_map["H"] = Dim("H", None)
        cos_g = _SinkTensor("cos", dt.f32, ("T", "H"), "H", "input", where)
        sin_g = _SinkTensor("sin", dt.f32, ("T", "H"), "H", "input", where)
        ir_inputs_gt.extend([cos_g, sin_g])
        gt["cos"] = cos_g
        gt["sin"] = sin_g
        ir_inputs_gt.extend(out_gs)

    ir_inputs_gt.extend(scalars)

    if (fam == "reduction" or (spec is not None and not spec.allow_dscalar)) and any(g.kind == "dscalar" for g in scalars):
        raise EmitError("E-FAMILY", f"a device scalar in a {fam} program: not built", where, "F32.scalar")

    # Family-level store checks (matching legacy families/lower.py:181-193)
    if fam == "map" and any(v.node.kind != "full" for v, _, _ in stores):
        raise EmitError("E-FAMILY", "a map stores a row value: a row value without a reduction is a row operand's", where, "store it from a row or reduction program, or broadcast it: value * ones")
    if fam == "reduction" and any(o.spec.kind == "block" for _, o, _ in stores):
        raise EmitError("E-FAMILY", "an MX8 output of a reduction program", where, "a row or map program")
    if fam == "row":
        for _, o, sw in stores:
            if o.spec.kind == "block":
                if o.spec.bs.elem == dt.e5m2:
                    raise EmitError(
                        "E-BLOCK",
                        f"row program block-scaled output {o.name}: MX8_E5M2 is not built for row programs",
                        sw or where,
                        "use MX8 (E4M3) in a row program, or quantise MX8_E5M2 in a map or GEMM program",
                    )
                sf = gt[f"{o.name}_sf"]
                if sf.sf_layout != "cutlass_128x4":
                    raise EmitError(
                        "E-BLOCK",
                        f"row program block-scaled output {o.name}: scale layout {sf.sf_layout!r} is not built for row programs ('cutlass_128x4' only)",
                        sw or where,
                        "use cutlass_128x4 scales for row programs, or flat_2d on a single-orientation row-blocked map program",
                    )
    if fam == "row" and any(o.spec.kind == "block" and (v.node.dtype != dt.bf16 or v.node.kind != "full") for v, o, _ in stores):
        raise EmitError("E-BLOCK", "an MX8 output of a row program quantises a BF16-rounded full-size value (both images are coded from the value as published)", where, "MX8.along(C)(round_to(y, BF16)), and BF16(...) of the same value")
    if fam != "map":
        for _, o, sw in stores:
            if o.spec.kind == "block":
                sf = gt[f"{o.name}_sf"]
                if sf.sf_layout != "cutlass_128x4":
                    raise EmitError(
                        "E-BLOCK",
                        f"{fam} program block-scaled output {o.name}: scale layout {sf.sf_layout!r} is not built ('cutlass_128x4' only)",
                        sw or where,
                        "use cutlass_128x4 scales, or flat_2d on a single-orientation row-blocked map program",
                    )
    if col_block_items and fam != "map":
        raise EmitError(
            "E-BLOCK",
            f"col_blocks output in a {fam} program: only dual MX8 map programs support fused 32-row col_blocks",
            col_block_items[0][2] or where,
            "use ex.sum(ex.col_blocks(x, 32), axis=0) alongside MX8.along(C)(x) and MX8.along(R)(x)",
        )
    if fam == "map":
        mx_st = [(v, gt[o.name], gt[f"{o.name}_sf"]) for v, o, _ in stores if o.spec.kind == "block"]
        pl_st = [(v, gt[o.name]) for v, o, _ in stores if o.spec.kind != "block"]
        has_colimg = any(sf.along == "R" for _, _, sf in mx_st)
        is_dual = (
            len(mx_st) == 2 and len(pl_st) <= 1
            and {sf.along for _, _, sf in mx_st} == {"C", "R"}
            and mx_st[0][1].dtype == mx_st[1][1].dtype and mx_st[0][1].dtype in (dt.e4m3, dt.e5m2)
            and all(v.node.dtype in (dt.bf16, dt.f16) and v.node.kind == "full" for v, _, _ in mx_st)
            and len({v.node.dtype for v, _, _ in mx_st}) == 1
            and (
                not pl_st
                or (
                    pl_st[0][1].dtype == mx_st[0][0].node.dtype
                    and pl_st[0][0].node.dtype == mx_st[0][0].node.dtype
                    and pl_st[0][0].node.kind == "full"
                )
            )
            and len({_expr.canonical(v.node) for v, _, _ in mx_st} | {_expr.canonical(v.node) for v, _ in pl_st}) == 1
        )
        if col_block_items:
            if not is_dual or len(col_block_items) != 1:
                raise EmitError(
                    "E-BLOCK",
                    "free-map col_blocks requires a single 32-row column block sum on a dual MX8 map program",
                    col_block_items[0][2] or where,
                    "return {'qr': MX8.along(C)(x), 'qc': MX8.along(R)(x), 'cs': ex.sum(ex.col_blocks(x, 32), axis=0)}",
                )
            cb_val, cb_out, cb_w = col_block_items[0]
            if int(cb_out.spec.per) != 32:
                raise EmitError(
                    "E-BLOCK",
                    f"dual MX8 col_blocks block size {cb_out.spec.per}: DualTile owns 32-row blocks",
                    cb_w or where,
                    "use ex.sum(ex.col_blocks(x, 32), axis=0)",
                )
            cb_inner = cb_val.node.args[0] if (cb_val.node.op == "cast" and cb_val.node.dtype == dt.f32 and len(cb_val.node.args) == 1) else cb_val.node
            if _expr.canonical(cb_inner) != _expr.canonical(mx_st[0][0].node):
                raise EmitError(
                    "E-BLOCK",
                    f"dual MX8 col_blocks output {cb_out.name!r} must sum the same BF16 value being dual-quantized",
                    cb_w or where,
                    "pass the same BF16 value to MX8.along(C), MX8.along(R), and ex.col_blocks(..., 32)",
                )
        for _, _, sf in mx_st:
            if sf.sf_layout not in ("cutlass_128x4", "flat_2d"):
                raise EmitError(
                    "E-BLOCK",
                    f"block-scaled map output {sf.of.name}: scale layout {sf.sf_layout!r} is not built ('cutlass_128x4' or 'flat_2d' only)",
                    sf.where or where,
                    "use cutlass_128x4 or flat_2d scales on a single-orientation row-blocked map program",
                )
        if (has_colimg or is_dual or any(sf.along != "C" for _, _, sf in mx_st)) and any(sf.sf_layout != "cutlass_128x4" for _, _, sf in mx_st):
            bad_sf = next(sf for _, _, sf in mx_st if sf.sf_layout != "cutlass_128x4")
            raise EmitError(
                "E-BLOCK",
                f"block-scaled map output {bad_sf.of.name}: scale layout {bad_sf.sf_layout!r} is only built for single-orientation row-blocked (along {cols.name}) map outputs",
                bad_sf.where or where,
                "use cutlass_128x4 scales for column-blocked or dual MX8 map outputs",
            )
        if has_colimg and not is_dual and any(o.spec.kind != "block" or gt[f"{o.name}_sf"].along != "R" for _, o, _ in stores):
            raise EmitError("E-BLOCK", "a column image (MX8 along the rows) shares a program with an output of another kind: its threads cover 8 columns of 32 rows each", where, "one program per orientation (a row image, a column image, BF16 outputs)")

    # Assemble ProgramGraph values, primary ops, and derived ops
    decls = tuple(_spec_to_decl(t.name, t.role, t.spec) for t in tensors)
    node_where: dict[str, Where | None] = {f"decl:{t.name}": t.where for t in tensors}
    ir_input_order = tuple(g.name for g in ir_inputs_gt)
    ir_input_set = set(ir_input_order)
    free_tensor_order = tuple(gt.keys())

    values: dict[str, GraphValue] = {}
    for g in ir_inputs_gt:
        values[g.name] = _gtensor_to_gv(g, in_ir_inputs=True)
        node_where[f"val:{g.name}"] = g.where
    for nm, g in gt.items():
        if nm not in values:
            values[nm] = _gtensor_to_gv(g, in_ir_inputs=(nm in ir_input_set))
            node_where[f"val:{nm}"] = g.where

    tbl: dict[tuple[Any, ...], _expr.Node] = {}
    wmap: dict[tuple[Any, ...], Where | None] = {}
    expr_spans: dict[str, Any] = {}
    span_seen: dict[int, int] = {}
    primary_ops: list[MacroOp] = []
    op_seq = 0

    def _oid(pfx: str) -> str:
        nonlocal op_seq
        op_seq += 1
        return f"{pfx}{op_seq}"

    if stores:
        bodies_free: dict[str, _expr.Node] = {}
        free_outs: list[str] = []
        vid_by_val_id: dict[int, str] = {}
        store_ops: list[StoreOp] = []
        for idx, (val, out_t, sw) in enumerate(stores):
            vid = vid_by_val_id.get(id(val))
            if vid is None:
                vid = f"free_{idx}"
                vid_by_val_id[id(val)] = vid
                node_in, _ = intern_expr(val.node, table=tbl, where_map=wmap)
                bodies_free[vid] = node_in
                free_outs.append(vid)
                expr_spans[f"free:{vid}"] = _capture_spans(val.node, span_seen)
                node_where[f"free_val:{vid}"] = val.where
                values[f"$val:{vid}"] = GraphValue(vid=vid, vtype=_gtensor_to_vtype(gt[out_t.name]), role="value")
            sf_g = gt.get(f"{out_t.name}_sf") if out_t.spec.kind == "block" else None
            st_oid = _oid("st")
            node_where[f"op:{st_oid}"] = sw
            store_ops.append(
                StoreOp(
                    op_id=st_oid,
                    source=vid,
                    dest=out_t.name,
                    scale_dest=sf_g.name if sf_g is not None else None,
                    scale_axis=sf_g.along if sf_g is not None else None,
                    dest_total=isinstance(out_t, TotalOf),
                    dest_cta=isinstance(out_t, CtaOf),
                    dest_bins=isinstance(out_t, BinsOf),
                    dest_parity=out_t.parity if isinstance(out_t, ParityOf) else -1,
                    dest_column=out_t.column if isinstance(out_t, ColumnOf) else -1,
                    val_name=val.name,
                    val_inputs=tuple(t.name for t in val.inputs),
                )
            )
        col_block_ops: list[ReduceOp] = []
        for bidx, (val, out_t, bw) in enumerate(col_block_items):
            vid = vid_by_val_id.get(id(val))
            if vid is None:
                vid = f"free_bcs_{bidx}"
                vid_by_val_id[id(val)] = vid
                node_in, _ = intern_expr(val.node, table=tbl, where_map=wmap)
                bodies_free[vid] = node_in
                free_outs.append(vid)
                expr_spans[f"free:{vid}"] = _capture_spans(val.node, span_seen)
                node_where[f"free_val:{vid}"] = val.where
                values[f"$val:{vid}"] = GraphValue(vid=vid, vtype=_gtensor_to_vtype(gt[out_t.name]), role="value")
            else:
                node_in = bodies_free[vid]
            boid = _oid("bcs")
            node_where[f"op:{boid}"] = bw
            col_block_ops.append(
                ReduceOp(
                    op_id=boid,
                    kind="col_block",
                    reduce_op="colsum",
                    source=vid,
                    out=out_t.name,
                    order="dual_tile_32",
                    body=node_in,
                    part=val.name,
                    val_inputs=tuple(t.name for t in val.inputs),
                )
            )
        primary_ops.append(
            MapOp(
                op_id=_oid("map"),
                inputs=ir_input_order,
                outputs=tuple(free_outs),
                bodies=bodies_free,
                is_epilogue=False,
            )
        )
        primary_ops.extend(store_ops)
        primary_ops.extend(col_block_ops)

    for val, out_t, cw in colreds:
        node_in, _ = intern_expr(val.node, table=tbl, where_map=wmap)
        coid = _oid("cred")
        expr_spans[f"colred:{coid}"] = _capture_spans(val.node, span_seen)
        node_where[f"colred_val:{coid}"] = val.where
        node_where[f"op:{coid}"] = cw
        primary_ops.append(
            ReduceOp(
                op_id=coid,
                kind="col",
                reduce_op="colmean" if out_t.name in colmean else "colsum",
                source=val.name,
                out=out_t.name,
                order="warp_tree",
                body=node_in,
                part=f"{out_t.name}_part",
                val_inputs=tuple(t.name for t in val.inputs),
            )
        )

    derived_ops = derive_macro_ops(tuple(primary_ops), values)

    decl_typ = {d.name: d.typical for d in dim_list if d.typical is not None}
    dims = tuple((k, d.typical if d.typical is not None else decl_typ.get(d.name)) for k, d in dim_map.items())
    dim_names = tuple((k, d.name) for k, d in dim_map.items())
    dim_meta = {k: (d.where, d.seq) for k, d in dim_map.items()}
    for d in dim_list:
        dim_meta[f"decl:{d.name}"] = (d.where, d.seq)
    dim_decls = tuple((d.name, d.typical) for d in dim_list)
    size_hints = tuple((k, v) for k, v in size_hints_d.items())

    return ProgramGraph(
        name=name,
        target=target,
        dims=dims,
        values=values,
        ops=tuple(primary_ops) + derived_ops,
        contracts=tuple(contracts),
        symmetric=False,
        pins=pins,
        where=where,
        expr_where=wmap,
        dim_names=dim_names,
        dim_decls=dim_decls,
        size_hints=size_hints,
        batch=(batch_dim is not None),
        family=fam,
        inplace=tuple((o.name, i.name) for o, i, _ in inplace_pairs),
        colmean=tuple(sorted(colmean)),
        ir_input_order=ir_input_order,
        free_tensor_order=free_tensor_order,
        decls=decls,
        epi_input_order=tuple(t.name for t in epi_inputs),
        domains=tuple(sorted(domains_dict.items())),
        shape_dims=tuple(d.name for d in shape),
        batch_dim_name=batch_dim.name if batch_dim is not None else "",
        block_nodes=(),
        pick_nodes=(),
        value_order=tuple(values_dict.keys()),
        pin_why=pin_why,
        pin_where=pin_where,
        dim_meta=dim_meta,
        node_where=node_where,
        expr_spans=expr_spans,
        sugar=sugar,
    )
