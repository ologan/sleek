# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Program graph node types, expression interning and macro-op derivation."""

from __future__ import annotations

import struct
from dataclasses import dataclass

from .. import expr as _expr
from ..base import DType

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..base import Where
    from ..types import ValueType
    from typing import Any

# Fields excluded from ProgramGraph.canonical_text: pins,
# source line/span metadata (kept strictly outside structural identity), and display-only math-form source.
CANONICAL_EXCLUDED_FIELDS: frozenset[str] = frozenset({
    "pins",
    "pin_why",
    "pin_where",
    "pin_targets",
    "where",
    "dim_meta",
    "node_where",
    "expr_where",
    "expr_spans",
    "sugar",
})
# --------------------------------------------------------------------------- Level 2: Structural Expr Key & Interning
def _attr_key(op: str, attr: Any) -> Any:
    if op == "lit" and isinstance(attr, (int, float)):
        return ("f32bits", struct.unpack("<I", struct.pack("<f", float(attr)))[0])
    if isinstance(attr, list):
        return tuple(_attr_key("", x) for x in attr)
    if isinstance(attr, tuple):
        return tuple(_attr_key("", x) for x in attr)
    if isinstance(attr, DType):
        return ("dtype", attr.name)
    return attr
def expr_key(node: _expr.Node, _memo: dict[int, tuple[Any, ...]] | None = None) -> tuple[Any, ...]:
    """Structural identity key of an ``expr.Node`` DAG, strictly excluding ``node.where`` (memoized O(|DAG|))."""
    memo = {} if _memo is None else _memo
    nid = id(node)
    hit = memo.get(nid)
    if hit is not None:
        return hit
    res = (
        node.op,
        node.dtype.name if isinstance(node.dtype, DType) else str(node.dtype),
        node.kind,
        _attr_key(node.op, node.attr),
        tuple(expr_key(a, memo) for a in node.args),
    )
    memo[nid] = res
    return res
def intern_expr(
    node: _expr.Node,
    *,
    table: dict[tuple[Any, ...], _expr.Node] | None = None,
    where_map: dict[tuple[Any, ...], Where | None] | None = None,
) -> tuple[_expr.Node, dict[tuple[Any, ...], Where | None]]:
    """Hash-cons an ``expr.Node`` DAG in O(|DAG|) while keeping source spans in ``where_map`` outside identity."""
    tbl = {} if table is None else table
    wmap = {} if where_map is None else where_map
    visited: dict[int, tuple[_expr.Node, tuple[Any, ...]]] = {}

    def _go(n: _expr.Node) -> tuple[_expr.Node, tuple[Any, ...]]:
        nid = id(n)
        seen = visited.get(nid)
        if seen is not None:
            return seen
        arg_res = [_go(a) for a in n.args]
        new_args = [ar[0] for ar in arg_res]
        arg_keys = tuple(ar[1] for ar in arg_res)
        k = (
            n.op,
            n.dtype.name if isinstance(n.dtype, DType) else str(n.dtype),
            n.kind,
            _attr_key(n.op, n.attr),
            arg_keys,
        )
        if k not in wmap and n.where is not None:
            wmap[k] = n.where
        hit = tbl.get(k)
        if hit is None:
            hit = _expr.Node(n.op, new_args, n.dtype, n.kind, n.attr, None)
            tbl[k] = hit
        visited[nid] = (hit, k)
        return hit, k

    root, _ = _go(node)
    return root, wmap
def _capture_spans(node: _expr.Node, seen: dict[int, int] | None = None) -> tuple[Any, ...]:
    """Capture per-node ``Where`` spans and exact DAG identity sharing outside interned expression identity."""
    memo = {} if seen is None else seen

    def _go(n: _expr.Node) -> tuple[Any, ...]:
        nid = id(n)
        hit = memo.get(nid)
        if hit is not None:
            return ("ref", hit)
        idx = len(memo)
        memo[nid] = idx
        return ("node", idx, n.where, tuple(_go(a) for a in n.args))

    return _go(node)
def _restore_spans(node: _expr.Node, spans: tuple[Any, ...], built: dict[int, _expr.Node] | None = None) -> _expr.Node:
    """Restore exact DAG identity sharing and per-node ``Where`` spans onto an interned ``expr.Node``."""
    memo = {} if built is None else built

    def _go(n: _expr.Node, sp: tuple[Any, ...]) -> _expr.Node:
        if sp[0] == "ref":
            return memo[sp[1]]
        _, idx, w, child_spans = sp
        res = _expr.Node(
            n.op,
            [_go(a, cs) for a, cs in zip(n.args, child_spans)],
            n.dtype,
            n.kind,
            n.attr,
            w,
        )
        memo[idx] = res
        return res

    return _go(node, spans)
def _fmt_vtype(vt: ValueType) -> str:
    dims = ", ".join(str(d) for d in vt.shape)
    return f"{vt.dtype.name}[{dims}] major={vt.major!r} vec={vt.vec}"
def _fmt_expr_opt(node: _expr.Node | None) -> str:
    return _expr.canonical(node) if node is not None else "None"
# --------------------------------------------------------------------------- User-Declared Tensor Signature
@dataclass(frozen=True)
class TensorDecl:
    """Declared user input/output tensor signature (drives ``core_text()`` and read-only views)."""

    name: str
    role: str                    # "input" | "output"
    kind: str                    # "data" | "block" | "scalar" | "blocks"
    dtype: DType
    dims: tuple[str, ...] = ()
    contiguous: str = ""
    along: str = ""
    per: int = 0
    device: bool = False
    bs_name: str = ""
    bs_elem: DType | None = None
    bs_scale: DType | None = None
    bs_block: int = 0
    bs_rule: str = ""
    bs_rounding: str = ""
    bs_layout: str = ""
    seg: tuple[str, ...] = ()
    gather: str = ""
    batch: str = ""
    pair_mode: str = ""          # R29b CODA: "" | "compact" | "expand"

    def format_core_line(self) -> str:
        dims_s = ", ".join(self.dims)
        pm_s = f" {self.pair_mode}_pairs" if self.pair_mode else ""
        if self.kind == "scalar":
            return f"{self.role} {self.name}: {self.dtype.name} scalar" + (
                " in device memory" if self.device else ""
            )
        if self.kind == "block":
            return (
                f"{self.role} {self.name}: {self.bs_name}[{dims_s}]{pm_s} contiguous {self.contiguous}; "
                f"blocks of {self.bs_block} along {self.along}: {self.bs_elem.name} x {self.bs_scale.name}, "
                f"rule {self.bs_rule}, {self.bs_rounding}, scales {self.bs_layout}"
            )
        if self.kind == "blocks":
            return f"{self.role} {self.name}: {self.dtype.name}[{dims_s}] blocks of {self.per} along {self.contiguous}"
        if self.kind == "col_blocks":
            return f"{self.role} {self.name}: {self.dtype.name}[{dims_s}] col_blocks of {self.per} along {self.dims[0]}"
        return f"{self.role} {self.name}: {self.dtype.name}[{dims_s}]{pm_s} contiguous {self.contiguous}"
# --------------------------------------------------------------------------- Level 1: Typed Graph Values & Macro Ops
@dataclass(frozen=True)
class GraphValue:
    vid: str
    vtype: ValueType
    role: str                    # "input" | "output" | "scalar_in" | "scalar_out" | "value"
    producer: str | None = None  # op id, or None for inputs/outputs
    kind: str = "data"           # "data" | "scale" | "blocks" | "dscalar"
    of: str | None = None        # parent GTensor name (for scale tensors)
    along: str = ""              # scale/block axis
    sf_layout: str = "cutlass_128x4"
    batch: str = ""              # "" | "L"
    seg: tuple[str, ...] = ()
    gather: str = ""
    cta: bool = False
    total: bool = False
    parity: int = -1
    column: int = -1
    mirror_of: str | None = None
    in_ir_inputs: bool = False
    pair_mode: str = ""          # R29b CODA: "" | "compact" | "expand"
@dataclass(frozen=True)
class ProductOp:
    op_id: str
    a: str
    b: str
    out: str
    scales: tuple[tuple[str, str], ...] = ()  # ((along, vid), ...)
    batched: bool = False
    split_k: bool = False
    symmetric: bool = False
    mma_op: str = "MmaF16BF16Op"
    atom: tuple[int, ...] | None = None
    channel_name: str = "SmemAB"
    tile_blocks: tuple[tuple[str, tuple[str, ...]], ...] = ()
    channel_fill: str = "tma"
    channel_drain: str = "ldmatrix"
    channel_producer: str = "load"
    channel_consumer: str = "compute"
    channel_stages: int | None = None
    channel_space: str = "smem"
    acc_layout: str = "mma_accumulator"
    acc_owner: str = "compute"
    acc_dtype: str = "f32"
    chain_mid: _expr.Node | None = None
    chain_v: str | None = None
    gqa: tuple[str, str] = ()
    contract: str = ""
@dataclass(frozen=True)
class MapOp:
    op_id: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    bodies: dict[str, _expr.Node]  # out_vid -> interned expr.Node
    is_epilogue: bool = False
    acc_name: str | None = None
@dataclass(frozen=True)
class ReduceOp:
    op_id: str
    kind: str  # "row" | "col" | "block" | "all"
    reduce_op: str  # "rsum" | "rmax" | "rmin" | "rmean" | "sum" | "max" | "lse" | "rstd" | "colsum" | "colmean"
    source: str
    out: str
    order: str = "lane_stride_32"
    body: _expr.Node | None = None
    eps: float = 0.0
    part: str = ""
    val_inputs: tuple[str, ...] = ()
    lse_out: str | None = None
    softmax_order: Any = None
@dataclass(frozen=True)
class ScanOp:
    op_id: str
    scan_op: str  # "add" | "min" | "max"
    inclusive: bool
    source: str
    out: str
@dataclass(frozen=True)
class GatherOp:
    op_id: str
    kind: str  # "pick" | "rat" | "rowsel" | "gather"
    source: str
    index: str
    out: str
    is_gemm_sink: bool = False
@dataclass(frozen=True)
class QuantiseOp:
    op_id: str
    source: str
    out_codes: str
    out_scales: str
    axis: str  # "row" | "col" | "dual" | dim name
    vec: int = 32
    via: str | None = None
    round_to: DType | None = None
    role: str = "compute"
    is_gemm_sink: bool = False
    pair_mode: str = ""          # R29b CODA: "" | "compact" | "expand"
    rule: str = ""               # block-scaled scale rule ("mx" | "nv" | "nv_rne" | "")
    norm_const: str = ""         # optional F32.device_scalar parameter name for NVFP4_RNE 2-level scaling
@dataclass(frozen=True)
class StoreOp:
    op_id: str
    source: str
    dest: str
    scale_dest: str | None = None
    col_scale_dest: str | None = None
    scale_axis: str | None = None
    via: str = "tma"
    layout_from: str = "mma_accumulator"
    staging: str = "smem_epilogue"
    role: str = "compute"
    dest_total: bool = False
    dest_cta: bool = False
    dest_bins: bool = False
    dest_parity: int = -1
    dest_column: int = -1
    val_name: str = ""
    val_inputs: tuple[str, ...] = ()
    pair_mode: str = ""          # R29b CODA: "" | "compact" | "expand"
@dataclass(frozen=True)
class TapOp:
    op_id: str
    kind: str  # "absmax"
    source: str
    dest: str
    via: str = "shuffle"
OPAQUE_REASONS: dict[str, str] = {
    "decode_split": (
        "Language lacks a dynamic-grid split-KV reduction node and a cross-block online-softmax "
        "partial-state (part_o, part_ml) lowering rule (needed for split-KV decode attention)."
    ),
    "decode_merge": (
        "Language lacks an inter-split logsumexp-weighted reduction node and a merge-across-splits "
        "lowering rule combining (part_o, part_ml) into final output."
    ),
    "lowp_fwd": (
        "Language lacks a mixed-precision FP16-acc MMA product node (acc_s/acc_o in FP16 promoted "
        "per tile), document-bounds tile-skipping rule, and fused row-MX8 epilogue quantise rule "
        "(FA4 / lowp training forward work list)."
    ),
    "lowp_dq": (
        "Language lacks a backward recompute-P double-product node, fused QK-rstd/RoPE-transpose "
        "VJP node, and dual row/col MX8 quantise sink rule (FA4 backward dQ work list)."
    ),
    "lowp_dkdv": (
        "Language lacks a transposed K/V-stationary double-product accumulation node, fused "
        "QK-rstd/RoPE/dv_gain VJP node, and dual MX8 quantise sink rule (FA4 backward dK/dV work list)."
    ),
    "rope_kv_write": (
        "Language lacks a GPU-resident device-scalar offset scatter node (writing into k_cache/v_cache "
        "at pos_dev[0]) and a runtime-flag interleaved/split RoPE pairing rule."
    ),
    "argmax_step": (
        "Language lacks a lowest-index tie-breaking argmax reduction node coupled with a stateful "
        "device-scalar increment/scatter rule (pos_dev[0] += 1; out_tokens[pos] = cur_tok)."
    ),
}
@dataclass(frozen=True)
class AttentionOp:
    """Structured typed opaque attention op with real inputs/outputs and data attributes."""

    op_id: str
    op_name: str
    role: str
    head_dim: int
    block_m: int
    block_n: int
    is_tensor_core: bool
    is_lowp: bool
    causal: bool
    softmax_order: Any
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    lowp_spec: tuple[tuple[str, Any], ...] = ()
@dataclass(frozen=True)
class ModelMacroOp:
    """Structured typed opaque BF16 transformer primitive with real inputs/outputs."""

    op_id: str
    op_name: str
    is_gemv: bool
    fused_rms: bool
    fused_swiglu: bool
    fused_residual: bool
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
@dataclass(frozen=True)
class FamilyOp:
    """Specialized family op (derived from primary free MapOp/StoreOp)."""

    op_id: str
    op_name: str
    attr: Any
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
MacroOp = (
    ProductOp | MapOp | ReduceOp | ScanOp | GatherOp | QuantiseOp
    | StoreOp | TapOp | AttentionOp | ModelMacroOp | FamilyOp
)
# --------------------------------------------------------------------------- One-description derived op rules
def is_derived_op(op: MacroOp) -> bool:
    """True iff ``op`` is deterministically derived from primary ops by ``derive_macro_ops`` (not read by ``to_ir``)."""
    if isinstance(op, (ScanOp, FamilyOp)):
        return True
    if isinstance(op, ReduceOp):
        return op.kind in ("row", "all") and op.reduce_op != "softmax"
    if isinstance(op, GatherOp):
        return not op.is_gemm_sink
    if isinstance(op, QuantiseOp):
        return not op.is_gemm_sink
    return False
def derive_macro_ops(primary_ops: tuple[MacroOp, ...], values: dict[str, GraphValue]) -> tuple[MacroOp, ...]:
    """Deterministically derive macro classification ops from primary ops + values."""
    if any(isinstance(op, ProductOp) for op in primary_ops):
        return ()
    free_map = next((op for op in primary_ops if isinstance(op, MapOp) and not op.is_epilogue), None)
    if free_map is None:
        return ()

    from ..lfam import registry as _freg
    fam_ops_set = _freg.full_ops()
    free_ins = free_map.inputs
    derived: list[MacroOp] = []
    dseq = 0

    def _doid(pfx: str) -> str:
        nonlocal dseq
        dseq += 1
        return f"d_{pfx}{dseq}"

    stores = [op for op in primary_ops if isinstance(op, StoreOp)]
    for idx, st in enumerate(stores):
        node_in = free_map.bodies[st.source]
        all_nodes = _expr.nodes_of(node_in)
        spec_nodes = [n for n in all_nodes if n.op in fam_ops_set]
        if spec_nodes:
            sn = spec_nodes[0]
            if sn.op == "scan":
                op_name, incl = sn.attr
                derived.append(
                    ScanOp(
                        op_id=_doid("scan"),
                        scan_op=op_name,
                        inclusive=bool(incl),
                        source=free_ins[0] if free_ins else "",
                        out=st.dest,
                    )
                )
            else:
                derived.append(
                    FamilyOp(
                        op_id=_doid("fam"),
                        op_name=sn.op,
                        attr=sn.attr,
                        inputs=free_ins,
                        outputs=(st.dest,),
                    )
                )
        else:
            for n in all_nodes:
                if n.op in _expr.ROWRED or n.op in _expr.ALLRED:
                    derived.append(
                        ReduceOp(
                            op_id=_doid("red"),
                            kind="row" if n.op in _expr.ROWRED else "all",
                            reduce_op=n.op,
                            source=free_ins[0] if free_ins else "",
                            out=f"red_{idx}",
                            body=n,
                        )
                    )
                elif n.op in ("pick", "rat", "rowsel"):
                    derived.append(
                        GatherOp(
                            op_id=_doid("gath"),
                            kind=n.op,
                            source=free_ins[0] if free_ins else "",
                            index=str(n.attr),
                            out=f"gath_{idx}",
                            is_gemm_sink=False,
                        )
                    )
            if st.scale_dest is not None:
                sf_gv = values[st.scale_dest]
                axis = "col" if sf_gv.along == "R" else "row"
                derived.append(
                    QuantiseOp(
                        op_id=_doid("q"),
                        source=st.source,
                        out_codes=st.dest,
                        out_scales=st.scale_dest,
                        axis=axis,
                        vec=int(sf_gv.vtype.vec),
                        is_gemm_sink=False,
                    )
                )
    return tuple(derived)
