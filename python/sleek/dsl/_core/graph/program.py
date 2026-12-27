# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""ProgramGraph container, canonical core text formatting and lowering entry points."""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass, field

from .. import expr as _expr
from ..base import DType, EmitError, TARGETS, Where, dt
from ..softmax_order import SoftmaxOrder
from ..types import ValueType
from .nodes import (
    AttentionOp,
    FamilyOp,
    GatherOp,
    GraphValue,
    MapOp,
    ModelMacroOp,
    ProductOp,
    QuantiseOp,
    ReduceOp,
    ScanOp,
    StoreOp,
    TapOp,
    TensorDecl,
    _capture_spans,
    _fmt_expr_opt,
    _fmt_vtype,
    _restore_spans,
    derive_macro_ops,
    intern_expr,
    is_derived_op,
)
from .lower import (
    ModelOpBinding,
    PrefillAttnMatch,
    _lower_dataflow_model_op_to_ir,
    _lower_opaque_op_to_ir,
    _lower_prefill_attention_to_ir,
    lowp_spec_from_op,
)

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .nodes import MacroOp
    from typing import Any

def _gtensor_to_vtype(g) -> ValueType:
    return ValueType(
        dtype=g.dtype,
        shape=tuple(g.dims),
        major=g.major if g.major != "" else None,
        vec=int(g.vec),
    )
def _gtensor_to_gv(g, *, in_ir_inputs: bool) -> GraphValue:
    return GraphValue(
        vid=g.name,
        vtype=_gtensor_to_vtype(g),
        role=g.role,
        producer=None,
        kind=g.kind,
        of=g.of.name if g.of is not None else None,
        along=g.along,
        sf_layout=g.sf_layout,
        batch=g.batch,
        seg=tuple(g.seg),
        gather=g.gather,
        cta=bool(g.cta),
        total=bool(g.total),
        parity=int(g.parity),
        column=int(g.column),
        mirror_of=g.mirror_of.name if g.mirror_of is not None else None,
        in_ir_inputs=in_ir_inputs,
    )
def _spec_to_decl(name: str, role: str, sp) -> TensorDecl:
    bs = sp.bs
    if sp.kind == "block" and bs is not None:
        bs.realisable(sp.where, "output" if role == "output" else "input")
    return TensorDecl(
        name=name,
        role=role,
        kind=sp.kind,
        dtype=sp.dtype,
        dims=tuple(d.name for d in sp.dims),
        contiguous=sp.contiguous.name if sp.contiguous is not None else "",
        along=sp.along.name if sp.along is not None else "",
        per=int(sp.per),
        device=bool(sp.device),
        bs_name=bs.name if bs is not None else "",
        bs_elem=bs.elem if bs is not None else None,
        bs_scale=bs.scale if bs is not None else None,
        bs_block=int(bs.block) if bs is not None else 0,
        bs_rule=bs.rule if bs is not None else "",
        bs_rounding=bs.rounding if bs is not None else "",
        bs_layout=bs.layout if bs is not None else "",
        seg=(sp.seg[0], sp.seg[1], sp.seg[2].name) if sp.seg is not None else (),
        gather=sp.gather if sp.gather is not None else "",
        batch=sp.batch.name if sp.batch is not None else "",
        pair_mode=str(sp.pair_mode or ""),
    )
def _decl_to_lang_tensor(decl: TensorDecl, dim_by_name: dict[str, Any], where: Where | None):
    from ..lang import BlockScaled, Spec, Tensor

    dims = tuple(dim_by_name[dn] for dn in decl.dims)
    cont = dim_by_name[decl.contiguous] if decl.contiguous else None
    along = dim_by_name[decl.along] if decl.along else None
    bs = (
        BlockScaled(
            decl.bs_elem,
            scale=decl.bs_scale,
            block=decl.bs_block,
            rule=decl.bs_rule,
            rounding=decl.bs_rounding,
            layout=decl.bs_layout,
            blocked=along,
            name=decl.bs_name,
        )
        if decl.kind == "block"
        else None
    )
    seg = (decl.seg[0], decl.seg[1], dim_by_name[decl.seg[2]]) if decl.seg else None
    gather = decl.gather if decl.gather else None
    batch = dim_by_name[decl.batch] if decl.batch else None
    sp = Spec(
        decl.kind,
        decl.dtype,
        dims,
        cont,
        along,
        bs,
        where,
        decl.per,
        decl.device,
        seg,
        gather,
        batch,
        decl.pair_mode,
    )
    return Tensor(decl.name, sp, decl.role, where)
def _select_product_mma_op(
    decl_a: TensorDecl,
    target: str,
    where: Where | None,
    *,
    decl_b: TensorDecl | None = None,
    k_extent: int | None = None,
    k_dim: str | None = None,
) -> str:
    tgt = TARGETS.get(target)
    if decl_a.kind == "block":
        ea = decl_a.bs_elem
        eb = decl_b.bs_elem if decl_b is not None else ea
        both_fp4 = (ea == dt.e2m1 and eb == dt.e2m1)
        if tgt is not None and tgt.has("tcgen05") and not tgt.has("warp_mma_blockscaled"):
            if not both_fp4:
                return "tcgen05.MmaMXF8F6F4Op"
            if decl_a.bs_scale == dt.e8m0:
                return "tcgen05.MmaMXF4Op"
            eff_k_dim = k_dim if k_dim else (decl_a.dims[-1] if decl_a.dims else "")
            a_k_major = (decl_a.contiguous == eff_k_dim) if eff_k_dim else True
            b_k_major = True if decl_b is None else ((decl_b.contiguous == eff_k_dim) if eff_k_dim else True)
            explicit_sm103_layout = (
                decl_a.bs_layout == "sm103_8x4x4"
                or (decl_b is not None and decl_b.bs_layout == "sm103_8x4x4")
            )
            static_k_mult96 = (k_extent is not None and k_extent > 0 and (k_extent % 96) == 0)
            if (
                tgt.has("tcgen05_mma_sm103_mxf4nvf4_k96_1cta")
                and decl_a.bs_scale == dt.e4m3
                and decl_a.bs_block == 16
                and a_k_major
                and b_k_major
                and (explicit_sm103_layout or static_k_mult96)
            ):
                return "tcgen05.SM103MmaMXF4NVF4Op"
            return "tcgen05.MmaMXF4NVF4Op"
        if both_fp4:
            return "MmaMXF4Op" if decl_a.bs_scale == dt.e8m0 else "MmaMXF4NVF4Op"
        if ea == eb and ea in (dt.e4m3, dt.e5m2):
            return "MmaMXF8Op"
        if (ea in (dt.e4m3, dt.e5m2) and eb == dt.e2m1) or (ea == dt.e2m1 and eb in (dt.e4m3, dt.e5m2)):
            return "MmaMXF8F6F4Op"
        raise EmitError(
            "E-TARGET",
            f"mixed FP8 block-scaled product ({ea.name} x {eb.name}) is not supported by SM120 warp MMA on {target}",
            where,
            "target sm_100f / sm_103a (tcgen05.MmaMXF8F6F4Op) or use matching FP8 dtypes / an F8 x E2M1 pair on sm_120a",
        )
    if decl_a.dtype in (dt.bf16, dt.f16):
        if tgt is not None and tgt.has("tcgen05"):
            return "tcgen05.MmaF16BF16Op"
        return "MmaF16BF16Op"
    raise EmitError(
        "E-DTYPE",
        f"no MMA for {decl_a.dtype.name} operands on {target}",
        where,
        "BF16 / F16 dense operands, or MX8 block-scaled ones (MX8[M, K])",
    )
@dataclass(frozen=True)
class ProgramGraph:
    """Unified two-level primary program graph (sole source of ``ir.Program`` and ``core_text()``)."""

    name: str
    target: str
    dims: tuple[tuple[str, int | None], ...]
    values: dict[str, GraphValue]
    ops: tuple[MacroOp, ...]
    contracts: tuple[str, ...] = ()
    symmetric: bool = False
    pins: dict[str, Any] = field(default_factory=dict)
    where: Where | None = None
    expr_where: dict[tuple[Any, ...], Where | None] = field(default_factory=dict)
    dim_names: tuple[tuple[str, str], ...] = ()
    dim_decls: tuple[tuple[str, int | None], ...] = ()
    size_hints: tuple[tuple[str, int], ...] = ()
    batch: bool = False
    family: str | None = None
    inplace: tuple[tuple[str, str], ...] = ()
    colmean: tuple[str, ...] = ()
    ir_input_order: tuple[str, ...] = ()
    free_tensor_order: tuple[str, ...] = ()
    decls: tuple[TensorDecl, ...] = ()
    epi_input_order: tuple[str, ...] = ()
    domains: tuple[tuple[str, Any], ...] = ()
    shape_dims: tuple[str, ...] = ()
    batch_dim_name: str = ""
    block_nodes: tuple[_expr.Node, ...] = ()
    pick_nodes: tuple[_expr.Node, ...] = ()
    value_order: tuple[str, ...] = ()
    pin_why: dict[str, str] = field(default_factory=dict)
    pin_where: dict[str, Where | None] = field(default_factory=dict)
    pin_targets: dict[str, tuple[str, ...]] = field(default_factory=dict)
    dim_meta: dict[str, tuple[Where | None, int]] = field(default_factory=dict)
    node_where: dict[str, Where | None] = field(default_factory=dict)
    expr_spans: dict[str, Any] = field(default_factory=dict)
    sugar: str | None = None

    @property
    def has_product(self) -> bool:
        return any(
            isinstance(op, ProductOp)
            and not op.gqa
            and not any(x in self.values and self.values[x].role == "value" for x in (op.a, op.b))
            for op in self.ops
        )

    @property
    def op_kinds(self) -> tuple[str, ...]:
        return tuple(type(op).__name__ for op in self.ops)

    def family_ops(self) -> tuple[FamilyOp, ...]:
        return tuple(op for op in self.ops if isinstance(op, FamilyOp))

    def reduce_ops(self) -> tuple[ReduceOp, ...]:
        return tuple(op for op in self.ops if isinstance(op, ReduceOp))

    def map_ops(self) -> tuple[MapOp, ...]:
        return tuple(op for op in self.ops if isinstance(op, MapOp))

    def dim_typ_map(self) -> dict[str, int | None]:
        """Unified user-name -> typical-extent map merging ``dims`` and ``dim_decls`` (one source of truth)."""
        dnames = dict(self.dim_names)
        out: dict[str, int | None] = {dnames.get(k, k): v for k, v in self.dims}
        for dn, typ in self.dim_decls:
            if typ is not None and (dn not in out or out[dn] is None):
                out[dn] = typ
        return out

    def with_derived_ops(self) -> "ProgramGraph":
        """Strip any derived ops and recompute them deterministically from primary ops + values."""
        primary = tuple(op for op in self.ops if not is_derived_op(op))
        derived = derive_macro_ops(primary, self.values)
        return dataclasses.replace(self, ops=primary + derived)

    def validate_derived_ops(self) -> None:
        """Refuse any graph whose derived ops or tensor/value references are inconsistent."""
        primary = tuple(op for op in self.ops if not is_derived_op(op))
        actual_derived = tuple(op for op in self.ops if is_derived_op(op))
        expected_derived = derive_macro_ops(primary, self.values)
        if actual_derived != expected_derived:
            raise ValueError(
                f"ProgramGraph {self.name!r}: derived ops disagree with with_derived_ops() "
                f"(got {len(actual_derived)} derived ops, expected {len(expected_derived)})"
            )
        # Validate primary tensor/value references (every graph reference must resolve)
        decl_names = {d.name for d in self.decls}
        val_names = set(self.values.keys())
        for nm in self.epi_input_order:
            if nm not in decl_names and nm not in val_names:
                raise KeyError(nm)
        for o_nm, i_nm in self.inplace:
            if o_nm not in decl_names and o_nm not in val_names:
                raise KeyError(o_nm)
            if i_nm not in decl_names and i_nm not in val_names:
                raise KeyError(i_nm)
        shared_store_inputs: dict[str, tuple[str, ...]] = {}
        for op in primary:
            if isinstance(op, ProductOp):
                if op.a not in val_names and op.a not in decl_names:
                    raise KeyError(op.a)
                if op.b not in val_names and op.b not in decl_names:
                    raise KeyError(op.b)
            elif isinstance(op, MapOp):
                for inp in op.inputs:
                    if inp != op.acc_name and inp not in val_names and inp not in decl_names:
                        raise KeyError(inp)
            elif isinstance(op, StoreOp):
                if op.dest not in val_names and op.dest not in decl_names:
                    raise KeyError(op.dest)
                for vi in op.val_inputs:
                    if vi not in decl_names and vi not in val_names:
                        raise KeyError(vi)
                if op.val_inputs:
                    prev = shared_store_inputs.get(op.source)
                    if prev is not None and prev != op.val_inputs:
                        raise ValueError(
                            f"ProgramGraph {self.name!r}: StoreOp source {op.source!r} has inconsistent val_inputs "
                            f"({prev!r} vs {op.val_inputs!r})"
                        )
                    shared_store_inputs[op.source] = op.val_inputs

    def scalar_epi_input_names(self) -> list[str]:
        """Names of scalar epilogue inputs in declaration order (replaces ``ir.core.epi_inputs`` reads)."""
        by_name = {d.name: d for d in self.decls}
        return [nm for nm in self.epi_input_order if by_name[nm].kind == "scalar"]

    def dim_name(self, role: str, default: str | None = None) -> str:
        """User-declared dimension name for canonical ``role`` (e.g. 'M', 'N', 'K', 'R', 'C', 'L', 'G')."""
        for k, v in self.dim_names:
            if k == role:
                return v
        return role if default is None else default

    def dim_typical(self, role: str) -> int | None:
        """Typical extent declared for canonical ``role``, or None."""
        for k, v in self.dims:
            if k == role and v is not None:
                return v
        uname = self.dim_name(role)
        for dn, typ in self.dim_decls:
            if dn == uname and typ is not None:
                return typ
        return None

    def decl(self, name: str) -> TensorDecl | None:
        """Look up a declared input/output ``TensorDecl`` by name."""
        for d in self.decls:
            if d.name == name:
                return d
        return None

    def product_op(self) -> ProductOp | None:
        """Return the primary ``ProductOp`` if this is a GEMM/product graph, else None."""
        if not self.has_product:
            return None
        for op in self.ops:
            if isinstance(op, ProductOp):
                return op
        return None

    def effective_family(self, target: str | None = None) -> str:
        """Effective family name, resolving data-flow prefill attention and model_ops via selection."""
        from ..selection import select_kernel
        tgt = TARGETS.get(target or self.target)
        if tgt is not None:
            try:
                sel = select_kernel(self, target=tgt)
            except EmitError:
                sel = None
            if sel is not None:
                if sel.name.startswith("attention_"):
                    return "attention"
                if sel.name == "model_op":
                    return "model_ops"
        if self.family is not None:
            return self.family
        if self.has_product:
            return "gemm"
        return ""

    def zero_at_zero(self) -> bool:
        """True when every stored/tapped/reduced/picked value evaluates to 0 at acc=0 with no epilogue inputs."""
        if self.epi_input_order:
            return False
        bodies: dict[str, _expr.Node] = {}
        for op in self.ops:
            if isinstance(op, MapOp) and op.is_epilogue:
                bodies.update(op.bodies)
        memo: dict[Any, Any] = {}
        env = {"acc": 0.0}
        for op in self.ops:
            if isinstance(op, StoreOp):
                if self.values[op.dest].mirror_of is not None:
                    continue
                if _expr.scalar_value(bodies[op.source], env, memo) != 0:
                    return False
            elif isinstance(op, QuantiseOp) and op.is_gemm_sink:
                if _expr.scalar_value(bodies[op.source], env, memo) != 0:
                    return False
            elif isinstance(op, TapOp):
                if _expr.scalar_value(bodies[op.source], env, memo) != 0:
                    return False
            elif isinstance(op, ReduceOp) and op.kind == "block":
                if op.reduce_op in ("lse", "rstd") or _expr.scalar_value(bodies[op.source], env, memo) != 0:
                    return False
            elif isinstance(op, GatherOp) and op.is_gemm_sink:
                if _expr.scalar_value(bodies[op.source], env, memo) != 0:
                    return False
        return True

    def core_text(self, canonical: bool = False) -> str:
        """Print the canonical core text directly from this ``ProgramGraph`` (byte-identical to Step 0 snapshots)."""
        # Primary typed opaque AttentionOp / ModelMacroOp graphs
        if len(self.ops) == 1 and isinstance(self.ops[0], (AttentionOp, ModelMacroOp)):
            op = self.ops[0]
            lines = ["program _" if canonical else f"program {self.name} target {self.target}"]
            lines.append("dims " + ", ".join(nm + (f"={typ}" if typ else "") for nm, typ in self.dim_decls))
            for d in self.decls:
                lines.append(d.format_core_line())
            if isinstance(op, AttentionOp):
                ls_s = f" spec={op.lowp_spec!r}" if op.lowp_spec else ""
                lines.append(
                    f"opaque attention.{op.role}[{op.op_name!r}]"
                    f"(causal={op.causal}, lowp={op.is_lowp}{ls_s})({', '.join(op.inputs)}) -> ({', '.join(op.outputs)})"
                )
            else:
                lines.append(
                    f"opaque model.{op.op_name}({', '.join(op.inputs)}) -> ({', '.join(op.outputs)})"
                )
            for k, v in sorted(self.pins.items()):
                tgts = self.pin_targets.get(k, ())
                t_pfx = f"[{', '.join(tgts)}] " if (tgts and not canonical) else ""
                lines.append(f"pin {t_pfx}{k} = {v!r}  # {self.pin_why[k]}")
            return "\n".join(lines)

        # General multi-op data-flow graphs (no epilogue block, sequenced ops directly in self.ops)
        if not self.has_product and any(isinstance(op, ProductOp) for op in self.ops):
            lines = ["program _" if canonical else f"program {self.name} target {self.target}"]
            lines.append("dims " + ", ".join(nm + (f"={typ}" if typ else "") for nm, typ in self.dim_decls))
            for d in self.decls:
                lines.append(d.format_core_line())
            scalars = self.scalar_epi_input_names()
            for op in self.ops:
                if isinstance(op, ProductOp):
                    gqa_part = f" gqa=({op.gqa[0]}, {op.gqa[1]})" if op.gqa else ""
                    lines.append(f"{op.out} = matmul({op.a}, {op.b}) over {op.contract}{gqa_part}")
                elif isinstance(op, MapOp):
                    for k, body in op.bodies.items():
                        lines.append(f"{k} = {_expr.infix(body, scalars)}")
                elif isinstance(op, ReduceOp):
                    so = f" softmax_order=SoftmaxOrder({op.softmax_order.canonical_text()})" if op.softmax_order is not None else ""
                    outs = f"({op.out}, {op.lse_out})" if op.lse_out is not None else op.out
                    lines.append(f"{outs} = row_{op.reduce_op}({op.source}){so}")
                elif isinstance(op, StoreOp):
                    lines.append(f"store {op.source} -> {op.dest}")
            if self.contracts:
                lines.append("contracts " + ", ".join(self.contracts))
            for k, v in sorted(self.pins.items()):
                tgts = self.pin_targets.get(k, ())
                t_pfx = f"[{', '.join(tgts)}] " if (tgts and not canonical) else ""
                lines.append(f"pin {t_pfx}{k} = {v!r}  # {self.pin_why[k]}")
            return "\n".join(lines)

        lines = [f"program {self.name}" if canonical else f"program {self.name} target {self.target}"]
        lines.append(
            "dims " + ", ".join(nm + (f"={typ}" if typ else "") for nm, typ in self.dim_decls)
        )
        for d in self.decls:
            lines.append(d.format_core_line())

        dnames = dict(self.dim_names)
        if self.has_product:
            pop = next(op for op in self.ops if isinstance(op, ProductOp))
            free = ([dnames["L"]] if (pop.batched or pop.split_k) else []) + [dnames["M"], dnames["N"]]
            sk_s = f" split_k {dnames['L']}" if pop.split_k else ""
            lines.append(f"acc[{', '.join(free)}] = matmul({pop.a}, {pop.b}) over {dnames['K']}{sk_s}")
            if pop.chain_v is not None and pop.chain_mid is not None:
                lines.append(
                    f"acc2[{dnames['M']}, {dnames['K']}] = "
                    f"matmul({_expr.infix(pop.chain_mid, [])}, {pop.chain_v}) over {dnames['N']}"
                )

        # Collect named value expression bodies in author declaration order
        val_bodies: dict[str, _expr.Node] = {}
        if self.has_product:
            for op in self.ops:
                if isinstance(op, MapOp) and op.is_epilogue:
                    val_bodies.update(op.bodies)
        else:
            free_bodies: dict[str, _expr.Node] = {}
            for op in self.ops:
                if isinstance(op, MapOp) and not op.is_epilogue:
                    free_bodies.update(op.bodies)
            for op in self.ops:
                if isinstance(op, StoreOp):
                    val_bodies[op.val_name] = free_bodies[op.source]
                elif isinstance(op, ReduceOp) and op.kind == "col":
                    val_bodies[op.source] = op.body
                elif isinstance(op, ReduceOp) and op.kind == "col_block":
                    val_bodies[op.part or op.source] = op.body

        order = self.value_order if self.value_order else tuple(val_bodies.keys())
        vn = {k: (f"v{i}" if canonical else k) for i, k in enumerate(order)}
        if order:
            first = ["acc"] if self.has_product else []
            lines.append("epilogue(" + ", ".join(first + list(self.epi_input_order)) + ")")
            scalars = self.scalar_epi_input_names()
            for k in order:
                lines.append(f"  {vn[k]} = {_expr.infix(val_bodies[k], scalars)}")

        if self.has_product:
            for op in self.ops:
                if isinstance(op, StoreOp):
                    if self.values[op.dest].mirror_of is not None:
                        continue
                    lines.append(f"store {vn[op.source]} -> {op.dest}")
                elif isinstance(op, QuantiseOp) and op.is_gemm_sink:
                    nc_s = f" norm_const={op.norm_const}" if op.norm_const else ""
                    lines.append(f"store {vn[op.source]} -> {op.out_codes}{nc_s}")
            for op in self.ops:
                if isinstance(op, TapOp):
                    lines.append(f"tap {op.kind} {vn[op.source]} -> {op.dest}")
            for op in self.ops:
                if isinstance(op, ReduceOp) and op.kind == "block":
                    if op.reduce_op == "rstd":
                        lines.append(f"blocks rstd(eps={op.eps!r}) {vn[op.source]} -> {op.out}")
                    else:
                        lines.append(f"blocks {op.reduce_op} {vn[op.source]} -> {op.out}")
            for op in self.ops:
                if isinstance(op, GatherOp) and op.is_gemm_sink:
                    lines.append(f"pick {vn[op.source]} at {op.index} -> {op.out}")
        else:
            for op in self.ops:
                if isinstance(op, StoreOp):
                    lines.append(f"store {vn[op.val_name]} -> {op.dest}")
            for op in self.ops:
                if isinstance(op, ReduceOp) and op.kind == "col":
                    lines.append(f"{op.reduce_op} {vn[op.source]} -> {op.out}")
                elif isinstance(op, ReduceOp) and op.kind == "col_block":
                    lines.append(f"col_blocks {op.reduce_op} {vn[op.part or op.source]} -> {op.out}")

        for o, i in self.inplace:
            lines.append(f"inplace {o} over {i}")
        for k, v in sorted(self.domains):
            lines.append(f"domain {k} = {v!r}")
        if self.symmetric:
            lines.append("symmetric true")
        if self.contracts:
            lines.append("contracts " + ", ".join(self.contracts))
        for k, v in sorted(self.pins.items()):
            tgts = self.pin_targets.get(k, ())
            t_pfx = f"[{', '.join(tgts)}] " if (tgts and not canonical) else ""
            lines.append(f"pin {t_pfx}{k} = {v!r}  # {self.pin_why[k]}")
        return "\n".join(lines)

    def core_hash(self) -> str:
        """Target-independent 16-hex SHA-256 of canonical ``core_text(canonical=True)``."""
        return hashlib.sha256(self.core_text(canonical=True).encode("utf-8")).hexdigest()[:16]

    def with_target(self, target: str) -> "ProgramGraph":
        """Return a new ``ProgramGraph`` retargeted to ``target`` (recomputing unpinned product MMA op)."""
        if target == self.target:
            return self
        new_ops = self.ops
        if self.has_product:
            decl_by_name = {d.name: d for d in self.decls}
            updated: list[MacroOp] = []
            k_ext = self.dim_typical("K")
            k_dn = self.dim_name("K")
            for op in self.ops:
                if isinstance(op, ProductOp) and op.a in decl_by_name:
                    new_mma = _select_product_mma_op(
                        decl_by_name[op.a], target, self.node_where[f"op:{op.op_id}"],
                        decl_b=decl_by_name[op.b],
                        k_extent=k_ext,
                        k_dim=k_dn,
                    )
                    updated.append(dataclasses.replace(op, mma_op=new_mma))
                else:
                    updated.append(op)
            new_ops = tuple(updated)
        return dataclasses.replace(self, target=target, ops=new_ops)

    def active_pins_for(self, target: str) -> dict[str, Any]:
        """Return only the pinned field values active on ``target``."""
        return {
            k: v for k, v in self.pins.items()
            if not self.pin_targets.get(k) or target in self.pin_targets[k]
        }

    def active_pin_items_for(self, target: str) -> dict[str, tuple[Any, str]]:
        """Return ``{key: (value, why)}`` for pins active on ``target``."""
        return {
            k: (v, self.pin_why[k]) for k, v in self.pins.items()
            if not self.pin_targets.get(k) or target in self.pin_targets[k]
        }

    def with_pins(
        self,
        fields: dict[str, Any],
        why: str,
        where: Where | None = None,
        targets: str | tuple[str, ...] | list[str] | set[str] | None = None,
    ) -> "ProgramGraph":
        """Return a new ``ProgramGraph`` with ``fields`` pinned as pure data (never mutating ops/values/dims).

        When ``targets`` is given, the pins apply only on those target architectures. Write-time checks
        refuse unknown targets (``E-TARGET``), target-scoped ``bits`` fields (``E-PIN``), and target-scoped
        fields absent from a named target's schema (``E-PIN``).
        """
        import re as _re

        w = where if where is not None else Where.here()
        norm_targets: tuple[str, ...] = ()
        if targets is not None:
            raw_t = (targets,) if isinstance(targets, str) else tuple(targets)
            if not raw_t:
                raise EmitError("E-TARGET", "targets must name at least one target architecture", w, f"one of {sorted(TARGETS)}")
            for t in raw_t:
                if t not in TARGETS:
                    raise EmitError("E-TARGET", f"unknown target {t!r} in pin scope", w, f"one of {sorted(TARGETS)}")
            norm_targets = tuple(sorted(set(raw_t)))

            # Write-time validation for target-scoped pins (Layer-3 pure, zero Layer-4 imports):
            _bits_exact = frozenset({
                "reduce.vec", "reduce.serial", "reduce.butterfly", "reduce.contract",
                "row.contract", "row.threads", "scan.threads", "rbk.threads", "sbk.threads",
                "map.contract", "compile.fmad", "contracts",
            })
            _sm120_only = frozenset({
                "shape", "tile_schedule", "tile_order", "epi_stage",
                "l2_swizzle", "mainloop_order", "pdl.release", "recipe.mainloop",
            })
            for k in fields:
                if (
                    k in _bits_exact
                    or _re.fullmatch(r"epilogue\.\d+\.contract", k)
                    or _re.fullmatch(r"sink\.[^.]+\.order", k)
                ):
                    raise EmitError(
                        "E-PIN",
                        f"target-scoped pin on numeric ('bits') field {k!r} is forbidden (targets={norm_targets})",
                        w,
                        f"drop targets= when pinning {k!r}: one program has one numeric plan across targets",
                    )
                is_desk_only = (
                    k in _sm120_only
                    or (k.startswith("values.") and k.endswith((".load", ".read", ".stage", ".tma")))
                    or (k.startswith("sink.") and k.endswith((".epi_tile", ".epi_stage", ".via", ".v_rows", ".v_pitch", ".xch_floats")))
                )
                is_tc5_only = k.startswith("tcgen05.")
                for t in norm_targets:
                    t_obj = TARGETS[t]
                    if is_desk_only and t_obj.has("tcgen05") and not t_obj.has("warp_mma_f16bf16"):
                        raise EmitError(
                            "E-PIN",
                            f"pin {k!r} scoped to {t!r}: desk-only field does not exist on {t!r}",
                            w,
                            f"scope {k!r} to desk targets (e.g. targets=('sm_120a',)) or drop it",
                        )
                    if is_tc5_only and not t_obj.has("tcgen05"):
                        raise EmitError(
                            "E-PIN",
                            f"pin {k!r} scoped to {t!r}: tcgen05 field does not exist on {t!r}",
                            w,
                            f"scope {k!r} to tcgen05 targets (e.g. targets=('sm_100f',)) or drop it",
                        )

        pins = dict(self.pins)
        pin_why = dict(self.pin_why)
        pin_where = dict(self.pin_where)
        pin_targets = dict(self.pin_targets)
        for k, v in fields.items():
            pins[k] = v
            pin_why[k] = why
            pin_where[k] = w
            if norm_targets:
                pin_targets[k] = norm_targets
            else:
                pin_targets.pop(k, None)
        return dataclasses.replace(self, pins=pins, pin_why=pin_why, pin_where=pin_where, pin_targets=pin_targets)

    def without_pin(self, key: str) -> "ProgramGraph":
        """Return a new ``ProgramGraph`` with pin ``key`` removed (if present)."""
        pins = dict(self.pins)
        pin_why = dict(self.pin_why)
        pin_where = dict(self.pin_where)
        pin_targets = dict(self.pin_targets)
        pins.pop(key, None)
        pin_why.pop(key, None)
        pin_where.pop(key, None)
        pin_targets.pop(key, None)
        return dataclasses.replace(self, pins=pins, pin_why=pin_why, pin_where=pin_where, pin_targets=pin_targets)

    def with_rewritten_bodies(
        self,
        new_epi_bodies: dict[str, _expr.Node] | None = None,
        new_free_bodies: dict[str, _expr.Node] | None = None,
        new_reduce_orders: dict[str, SoftmaxOrder] | None = None,
    ) -> "ProgramGraph":
        """Return a new ``ProgramGraph`` with rewritten expression bodies / softmax orders and refreshed spans/derived ops."""
        tbl: dict[tuple[Any, ...], _expr.Node] = {}
        wmap: dict[tuple[Any, ...], Where | None] = dict(self.expr_where)
        expr_spans = dict(self.expr_spans)
        span_seen: dict[int, int] = {}
        primary = [op for op in self.ops if not is_derived_op(op)]
        new_primary: list[MacroOp] = []
        for op in primary:
            if isinstance(op, MapOp) and op.is_epilogue and new_epi_bodies is not None:
                nb = {}
                for vid, old_n in op.bodies.items():
                    raw_n = new_epi_bodies[vid] if vid in new_epi_bodies else old_n
                    interned, _ = intern_expr(raw_n, table=tbl, where_map=wmap)
                    nb[vid] = interned
                    expr_spans[f"epi:{op.op_id}:{vid}"] = _capture_spans(raw_n, span_seen)
                new_primary.append(dataclasses.replace(op, bodies=nb))
            elif isinstance(op, MapOp) and not op.is_epilogue and new_free_bodies is not None:
                nb = {}
                for vid, old_n in op.bodies.items():
                    raw_n = new_free_bodies[vid] if vid in new_free_bodies else old_n
                    interned, _ = intern_expr(raw_n, table=tbl, where_map=wmap)
                    nb[vid] = interned
                    expr_spans[f"free:{vid}"] = _capture_spans(raw_n, span_seen)
                new_primary.append(dataclasses.replace(op, bodies=nb))
            elif isinstance(op, ReduceOp) and new_reduce_orders is not None and op.op_id in new_reduce_orders:
                new_primary.append(dataclasses.replace(op, softmax_order=new_reduce_orders[op.op_id]))
            else:
                new_primary.append(op)
        derived = derive_macro_ops(tuple(new_primary), self.values)
        return dataclasses.replace(
            self,
            ops=tuple(new_primary) + derived,
            expr_where=wmap,
            expr_spans=expr_spans,
        )

    def canonical_text(self) -> str:
        lines = [
            f"graph {self.name} target={self.target} sym={self.symmetric} "
            f"batch={self.batch} family={self.family!r} "
            f"shape={self.shape_dims!r} bdim={self.batch_dim_name!r}"
        ]
        if self.contracts:
            lines.append("  contracts: " + ", ".join(self.contracts))
        dnames = dict(self.dim_names)
        lines.append(
            "  dims: "
            + ", ".join(f"{k}({dnames[k] if k in dnames else k})={v!r}" for k, v in self.dims)
        )
        if self.dim_names:
            lines.append("  dim_names: " + ", ".join(f"{k}:{v}" for k, v in self.dim_names))
        if self.dim_decls:
            lines.append("  dim_decls: " + ", ".join(f"{k}={v!r}" for k, v in self.dim_decls))
        if self.size_hints:
            lines.append("  size_hints: " + ", ".join(f"{k}={v}" for k, v in self.size_hints))
        if self.ir_input_order:
            lines.append("  ir_inputs: " + ", ".join(self.ir_input_order))
        if self.free_tensor_order:
            lines.append("  free_tensors: " + ", ".join(self.free_tensor_order))
        if self.epi_input_order:
            lines.append("  epi_inputs: " + ", ".join(self.epi_input_order))
        if self.value_order:
            lines.append("  value_order: " + ", ".join(self.value_order))
        if self.inplace:
            lines.append("  inplace: " + ", ".join(f"{o}->{i}" for o, i in self.inplace))
        if self.colmean:
            lines.append("  colmean: " + ", ".join(self.colmean))
        if self.domains:
            lines.append("  domains: " + ", ".join(f"{k}={v!r}" for k, v in self.domains))
        if self.block_nodes:
            lines.append("  block_nodes: " + "; ".join(_expr.canonical(n) if isinstance(n, _expr.Node) else repr(n) for n in self.block_nodes))
        if self.pick_nodes:
            lines.append("  pick_nodes: " + "; ".join(_expr.canonical(n) if isinstance(n, _expr.Node) else repr(n) for n in self.pick_nodes))
        for td in self.decls:
            pm_s = f" pair_mode={td.pair_mode!r}" if td.pair_mode else ""
            rule_s = f",rule={td.bs_rule!r}" if td.bs_rule not in ("", "mx", "nv") else ""
            lines.append(
                f"  decl {td.role} {td.name}: kind={td.kind} dtype={td.dtype.name} dims={td.dims!r} "
                f"cont={td.contiguous!r} along={td.along!r} per={td.per} dev={td.device} "
                f"bs=({td.bs_name!r},{td.bs_layout!r},{td.bs_block}{rule_s}) seg={td.seg!r} "
                f"gather={td.gather!r} batch={td.batch!r}{pm_s}"
            )
        for key, gv in self.values.items():
            pm_s = f" pair_mode={gv.pair_mode!r}" if gv.pair_mode else ""
            lines.append(
                f"  val {key}[vid={gv.vid!r}]: role={gv.role} prod={gv.producer!r} "
                f"type=({_fmt_vtype(gv.vtype)}) kind={gv.kind} of={gv.of!r} along={gv.along!r} "
                f"sf_layout={gv.sf_layout!r} batch={gv.batch!r} seg={gv.seg!r} gather={gv.gather!r} "
                f"cta={gv.cta} total={gv.total} parity={gv.parity} col={gv.column} "
                f"mirror_of={gv.mirror_of!r} in_inputs={gv.in_ir_inputs}{pm_s}"
            )
        for op in self.ops:
            if isinstance(op, ProductOp):
                gqa_s = f" gqa={op.gqa!r}" if op.gqa else ""
                con_s = f" contract={op.contract!r}" if op.contract else ""
                sk_s = f" split_k={op.split_k}" if op.split_k else ""
                acc_s = f" acc_dtype={op.acc_dtype!r}" if op.acc_dtype != "f32" else ""
                lines.append(
                    f"  {op.op_id}: product({op.a}, {op.b}) -> {op.out} "
                    f"scales={op.scales!r} batched={op.batched} sym={op.symmetric} "
                    f"mma_op={op.mma_op!r} atom={op.atom!r} chan={op.channel_name!r} "
                    f"tiles={op.tile_blocks!r} fill={op.channel_fill!r} drain={op.channel_drain!r} "
                    f"prod={op.channel_producer!r} cons={op.channel_consumer!r} "
                    f"stages={op.channel_stages!r} space={op.channel_space!r} "
                    f"acc_layout={op.acc_layout!r} acc_owner={op.acc_owner!r} "
                    f"chain_v={op.chain_v!r} chain_mid=[{_fmt_expr_opt(op.chain_mid)}]{gqa_s}{con_s}{sk_s}{acc_s}"
                )
            elif isinstance(op, MapOp):
                btxt = "; ".join(f"{k}={_expr.canonical(n)}" for k, n in sorted(op.bodies.items()))
                lines.append(
                    f"  {op.op_id}: map({', '.join(op.inputs)}) -> ({', '.join(op.outputs)}) "
                    f"epi={op.is_epilogue} acc={op.acc_name!r} [{btxt}]"
                )
            elif isinstance(op, ReduceOp):
                lse_s = f" lse={op.lse_out!r}" if op.lse_out is not None else ""
                if op.softmax_order is not None:
                    so_txt = (
                        op.softmax_order.canonical_text()
                        if hasattr(op.softmax_order, "canonical_text")
                        else op.softmax_order
                    )
                    so_s = f" so={so_txt!r}"
                else:
                    so_s = ""
                lines.append(
                    f"  {op.op_id}: reduce.{op.kind}.{op.reduce_op}({op.source}, order={op.order!r}) -> {op.out} "
                    f"eps={op.eps!r} part={op.part!r} vin={op.val_inputs!r}{lse_s}{so_s} body=[{_fmt_expr_opt(op.body)}]"
                )
            elif isinstance(op, ScanOp):
                lines.append(
                    f"  {op.op_id}: scan.{op.scan_op}(incl={op.inclusive}, {op.source}) -> {op.out}"
                )
            elif isinstance(op, GatherOp):
                lines.append(
                    f"  {op.op_id}: gather.{op.kind}({op.source}, {op.index}) -> {op.out} "
                    f"gemm_sink={op.is_gemm_sink}"
                )
            elif isinstance(op, QuantiseOp):
                rto = op.round_to.name if isinstance(op.round_to, DType) else repr(op.round_to)
                pm_s = f" pair_mode={op.pair_mode!r}" if op.pair_mode else ""
                rule_s = f" rule={op.rule!r}" if op.rule not in ("", "mx", "nv") else ""
                nc_s = f" norm_const={op.norm_const}" if op.norm_const else ""
                lines.append(
                    f"  {op.op_id}: quantise.{op.axis}(vec={op.vec}, {op.source}) -> ({op.out_codes}, {op.out_scales}) "
                    f"via={op.via!r} round_to={rto} role={op.role!r} gemm_sink={op.is_gemm_sink}{pm_s}{rule_s}{nc_s}"
                )
            elif isinstance(op, StoreOp):
                pm_s = f", pair_mode={op.pair_mode!r}" if op.pair_mode else ""
                lines.append(
                    f"  {op.op_id}: store({op.source} -> {op.dest}, sf={op.scale_dest!r}, "
                    f"csf={op.col_scale_dest!r}, saxis={op.scale_axis!r}, via={op.via!r}, "
                    f"lfrom={op.layout_from!r}, stg={op.staging!r}, role={op.role!r}, "
                    f"dtot={op.dest_total}, dcta={op.dest_cta}, dbins={op.dest_bins}, dpar={op.dest_parity}, "
                    f"dcol={op.dest_column}, vname={op.val_name!r}, vin={op.val_inputs!r}{pm_s})"
                )
            elif isinstance(op, TapOp):
                lines.append(
                    f"  {op.op_id}: tap.{op.kind}({op.source} -> {op.dest}, via={op.via!r})"
                )
            elif isinstance(op, AttentionOp):
                so = (
                    op.softmax_order.canonical_text()
                    if isinstance(op.softmax_order, SoftmaxOrder)
                    else repr(op.softmax_order)
                )
                ls_s = f", lowp_spec={op.lowp_spec!r}" if op.lowp_spec else ""
                lines.append(
                    f"  {op.op_id}: attention.{op.role}[{op.op_name!r}]"
                    f"(d={op.head_dim}, bm={op.block_m}, bn={op.block_n}, "
                    f"tc={op.is_tensor_core}, lowp={op.is_lowp}, causal={op.causal}, "
                    f"so={so}{ls_s}, in={op.inputs!r}) -> ({', '.join(op.outputs)})"
                )
            elif isinstance(op, ModelMacroOp):
                lines.append(
                    f"  {op.op_id}: model.{op.op_name}"
                    f"(gemv={op.is_gemv}, rms={op.fused_rms}, swiglu={op.fused_swiglu}, "
                    f"res={op.fused_residual}, in={op.inputs!r}) -> ({', '.join(op.outputs)})"
                )
            elif isinstance(op, FamilyOp):
                lines.append(
                    f"  {op.op_id}: family.{op.op_name}[{op.attr!r}]({', '.join(op.inputs)}) -> ({', '.join(op.outputs)})"
                )
        return "\n".join(lines)

    def structural_hash(self) -> str:
        return hashlib.sha256(self.canonical_text().encode("utf-8")).hexdigest()[:16]


def as_program_graph(obj: Any, *, optional: bool = False) -> ProgramGraph | None:
    """Extract the underlying ``ProgramGraph`` from a ``ProgramGraph``, ``Program``, or wrapper."""
    if isinstance(obj, ProgramGraph):
        return obj
    if hasattr(obj, "graph") and isinstance(obj.graph, ProgramGraph):
        return obj.graph
    if hasattr(obj, "core") and isinstance(obj.core, ProgramGraph):
        return obj.core
    if optional:
        return None
    raise TypeError(f"expected ProgramGraph or Program wrapper, got {type(obj).__name__}")


def opaque_lowp_spec(obj: Any) -> dict[str, Any] | None:
    """Return the typed lowp spec dict if ``obj`` (Program or ProgramGraph) carries a lowp AttentionOp."""
    g = as_program_graph(obj, optional=True)
    if isinstance(g, ProgramGraph):
        for o in g.ops:
            if isinstance(o, AttentionOp) and o.is_lowp:
                return lowp_spec_from_op(o)
    return None
