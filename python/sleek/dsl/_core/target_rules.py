# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Single authoritative target-support and multi-reason refusal rules over ``ProgramGraph`` facts.

Lives in internal ``_core`` Layer 4 (plan and emit).
Every target-support check evaluates to a list of ``RefusalReason`` records so callers
(``make_plan``, ``explain``, ``check``, and target-table generation) share one source of truth.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .base import MMA_OPS, TARGETS, EmitError, Target, Where
from .graph.nodes import (
    AttentionOp,
    FamilyOp,
    GatherOp,
    MapOp,
    ProductOp,
    QuantiseOp,
    ReduceOp,
    StoreOp,
    TapOp,
)
from .graph.program import ProgramGraph
from .selection import KernelRule, select_kernel

# Desk-only GEMM schedule fields that do not exist in tcgen05_gemm schemas.
# Used for immediate write-time validation of target-scoped pins.
_SM120_ONLY_GEMM_PIN_EXACT: frozenset[str] = frozenset({
    "shape",
    "tile_schedule",
    "tile_order",
    "epi_stage",
    "l2_swizzle",
    "mainloop_order",
    "pdl.release",
    "recipe.mainloop",
})


def is_sm120_only_gemm_field(key: str) -> bool:
    """Return True when ``key`` is an SM120 warp-MMA GEMM field absent from tcgen05 schemas."""
    if key in _SM120_ONLY_GEMM_PIN_EXACT:
        return True
    if key.startswith("values.") and key.endswith((".load", ".read", ".stage", ".tma")):
        return True
    if key.startswith("sink.") and key.endswith((".epi_tile", ".epi_stage", ".via", ".v_rows", ".v_pitch", ".xch_floats")):
        return True
    return False


def is_tcgen05_only_field(key: str) -> bool:
    """Return True when ``key`` is a tcgen05-only field absent from SM120 warp-MMA schemas."""
    return key.startswith("tcgen05.")


def require_target_form(tgt: Target, form_key: str, where: Where | None = None) -> None:
    """Refuse any plan requiring a probed instruction form that does not assemble on ``tgt``."""
    if not tgt.has(form_key):
        raise EmitError(
            "E-ARCH",
            f"instruction form {form_key!r} does not assemble on target {tgt.arch}",
            where,
            f"choose an architecture that supports {form_key!r} (see sleek.dsl._core.target_caps)",
        )


@dataclass(frozen=True)
class RefusalReason:
    """One structured target-support refusal reason."""

    rule: str
    code: str
    message: str
    fix: str
    fact: str
    where: Where | None = None

    def to_emit_error(self) -> EmitError:
        if self.code == "E-TARGET":
            return EmitError("E-TARGET", self.message, self.where, self.fix)
        return EmitError("E-ARCH", self.message, self.where, self.fix)


@dataclass(frozen=True)
class TargetFacts:
    """Target-relevant facts extracted directly from ``ProgramGraph`` and ``select_kernel``."""

    name: str
    where: Where | None
    selected_rule: str
    has_product: bool
    is_blockscaled: bool
    mma_op: str | None
    mma_where: Where | None
    a_width: int
    b_width: int
    a_major: str
    b_major: str
    has_chain: bool
    chain_where: Where | None
    has_quantise_sink: bool
    has_blockred: bool
    has_col_block: bool
    has_pick: bool
    has_pairs: bool
    c_major: str
    bad_blockreds: tuple[tuple[str, str, int], ...]
    bad_col_blocks: tuple[tuple[str, str, int], ...]
    main_store_count: int
    bad_epi_inputs: tuple[tuple[str, tuple[str, ...]], ...]
    grouped_mode: str | None          # "mx" | "dense" | None
    attn_tc_info: tuple[str, int, int] | None   # (op_name, block, head_dim)
    attn_lowp_op: str | None
    windowed_pointer_tiled_op: str | None
    has_tap_redux: bool
    tap_redux_where: Where | None


@dataclass(frozen=True)
class TargetRefusalRule:
    """One declarative target-support rule evaluated over ``(TargetFacts, Target)``."""

    name: str
    description: str
    evaluate: Callable[[TargetFacts, Target], list[RefusalReason]]


def _resolve_target(prog: Any, target: str | Target | None) -> Target:
    if isinstance(target, Target):
        return target
    t_name = str(target) if target is not None else str(getattr(prog, "target", "sm_120a"))
    if t_name not in TARGETS:
        raise EmitError("E-TARGET", f"unknown target {t_name!r}", getattr(prog, "where", None), f"one of {sorted(TARGETS)}")
    return TARGETS[t_name]


def _graph_of(prog: Any) -> ProgramGraph:
    return prog if isinstance(prog, ProgramGraph) else prog.graph


def _canonical_role_dims(dims: tuple[str, ...], inv_dim_names: dict[str, str]) -> tuple[str, ...]:
    return tuple(inv_dim_names.get(d, d) for d in dims)


def extract_target_facts(prog: Any, tgt: Target, *, rule: KernelRule | None = None) -> TargetFacts:
    """Extract all target-support facts purely from ``ProgramGraph`` (no ``to_ir()``)."""
    g = _graph_of(prog)
    if g.target != tgt.arch:
        g = g.with_target(tgt.arch)
    sel = rule if rule is not None else select_kernel(g, tgt)
    decls = {d.name: d for d in g.decls}
    inv_dnames = {v: k for k, v in g.dim_names}

    is_blockscaled = False
    mma_op: str | None = None
    mma_where: Where | None = g.where
    a_width = b_width = 0
    a_major = b_major = ""
    has_chain = False
    chain_where: Where | None = g.where
    has_quantise_sink = False
    has_blockred = False
    has_col_block = False
    has_pick = False
    has_pairs = False
    c_major = ""
    bad_blockreds: list[tuple[str, str, int]] = []
    bad_col_blocks: list[tuple[str, str, int]] = []
    main_store_count = 0
    bad_epi_inputs: list[tuple[str, tuple[str, ...]]] = []
    grouped_mode: str | None = None
    attn_tc_info: tuple[str, int, int] | None = None
    attn_lowp_op: str | None = None
    windowed_pointer_tiled_op: str | None = None
    has_tap_redux = False
    tap_redux_where: Where | None = g.where

    # Check pinned mma_op override (active on this target)
    active_pins = g.active_pins_for(tgt.arch)
    pinned_mma = active_pins.get("mma_op")

    if g.has_product:
        for op in g.ops:
            if isinstance(op, ProductOp):
                mma_op = str(pinned_mma) if pinned_mma is not None else op.mma_op
                op_where = g.node_where.get(f"op:{op.op_id}", g.where)
                mma_where = g.pin_where.get("mma_op", op_where) if pinned_mma is not None else op_where
                is_blockscaled = bool(op.scales)
                da = decls.get(op.a)
                db = decls.get(op.b)
                if da is not None:
                    a_width = da.bs_elem.width if da.kind == "block" and da.bs_elem is not None else da.dtype.width
                    a_major = inv_dnames.get(da.contiguous, da.contiguous)
                if db is not None:
                    b_width = db.bs_elem.width if db.kind == "block" and db.bs_elem is not None else db.dtype.width
                    b_major = inv_dnames.get(db.contiguous, db.contiguous)
                if op.chain_v is not None:
                    has_chain = True
                    chain_where = g.node_where.get(f"op:{op.op_id}", g.where)
            elif isinstance(op, QuantiseOp) and op.is_gemm_sink:
                has_quantise_sink = True
            elif isinstance(op, StoreOp):
                if not op.dest.endswith("_mirror"):
                    main_store_count += 1
                    dc = decls.get(op.dest)
                    if dc is not None and not c_major:
                        c_major = inv_dnames.get(dc.contiguous, dc.contiguous)
            elif isinstance(op, ReduceOp) and op.kind == "block":
                has_blockred = True
                per = int(g.values[op.out].vtype.vec) if op.out in g.values else 0
                if op.reduce_op not in ("sum", "max", "lse", "rstd") or per < 32 or per > 256 or per % 32 != 0:
                    bad_blockreds.append((op.out, op.reduce_op, per))
            elif isinstance(op, ReduceOp) and op.kind == "col_block":
                has_col_block = True
                per = int(g.values[op.out].vtype.vec) if op.out in g.values else 0
                if op.reduce_op != "colsum" or per != 128:
                    bad_col_blocks.append((op.out, op.reduce_op, per))
            elif isinstance(op, GatherOp) and op.kind == "pick":
                has_pick = True
            elif isinstance(op, MapOp) and op.is_epilogue:
                from . import expr as _expr
                for body in op.bodies.values():
                    if body is not None and any(nd.op in _expr.PAIRS for nd in _expr.nodes_of(body)):
                        has_pairs = True
                for vid in op.inputs:
                    if vid == op.acc_name:
                        continue
                    d = decls.get(vid)
                    gv = g.values.get(vid)
                    if d is None or (gv is not None and gv.role == "scalar_in") or (d.kind == "scalar" and not d.device) or d.kind == "scale":
                        continue
                    cdims = _canonical_role_dims(d.dims, inv_dnames)
                    if tuple(cdims[-2:]) != ("M", "N") and cdims not in (("M",), ("N",)):
                        bad_epi_inputs.append((vid, cdims))
            elif isinstance(op, TapOp):
                via_pin = active_pins.get(f"tap.{op.dest}.via")
                via = str(via_pin) if via_pin is not None else op.via
                if via == "redux":
                    has_tap_redux = True
                    tap_op_w = g.node_where.get(f"op:{op.op_id}", g.where)
                    tap_redux_where = g.pin_where.get(f"tap.{op.dest}.via", tap_op_w) if via_pin is not None else tap_op_w

    # Attention (data-flow prefill matched via KernelRule binding, or opaque AttentionOp)
    if sel.name in ("attention_prefill_tc_warp", "attention_prefill_tc_tcgen05"):
        pm = sel.binding
        if pm is not None and getattr(pm, "is_tc", False):
            d_val = int(pm.head_dim) if pm.head_dim is not None else 0
            blk = int(pm.softmax_order.block) if getattr(pm, "softmax_order", None) is not None else 0
            attn_tc_info = ("prefill_tc", blk, d_val)
    for op in g.ops:
        if isinstance(op, AttentionOp) and op.is_lowp:
            attn_lowp_op = op.op_name
        elif isinstance(op, FamilyOp):
            if op.op_name == "grouped_matmul":
                _mode, _act, raw_prec = op.attr
                if isinstance(raw_prec, str):
                    grouped_mode = raw_prec
                else:
                    grouped_mode = "mx" if raw_prec else "dense"
            elif op.op_name == "windowed_pointer":
                wop = str(op.attr)
                if wop.startswith("tiled_"):
                    windowed_pointer_tiled_op = wop

    return TargetFacts(
        name=g.name,
        where=g.where,
        selected_rule=sel.name,
        has_product=g.has_product,
        is_blockscaled=is_blockscaled,
        mma_op=mma_op,
        mma_where=mma_where,
        a_width=a_width,
        b_width=b_width,
        a_major=a_major,
        b_major=b_major,
        has_chain=has_chain,
        chain_where=chain_where,
        has_quantise_sink=has_quantise_sink,
        has_blockred=has_blockred,
        has_col_block=has_col_block,
        has_pick=has_pick,
        has_pairs=has_pairs,
        c_major=c_major,
        bad_blockreds=tuple(bad_blockreds),
        bad_col_blocks=tuple(bad_col_blocks),
        main_store_count=main_store_count,
        bad_epi_inputs=tuple(bad_epi_inputs),
        grouped_mode=grouped_mode,
        attn_tc_info=attn_tc_info,
        attn_lowp_op=attn_lowp_op,
        windowed_pointer_tiled_op=windowed_pointer_tiled_op,
        has_tap_redux=has_tap_redux,
        tap_redux_where=tap_redux_where,
    )


# --------------------------------------------------------------------------- Declarative Target-Support Rules
def _r_mma_op_feature(f: TargetFacts, tgt: Target) -> list[RefusalReason]:
    if not f.has_product or not f.mma_op or f.mma_op not in MMA_OPS:
        return []
    _, _, _, feat = MMA_OPS[f.mma_op]
    if not tgt.has(feat):
        return [RefusalReason(
            rule="mma_op_feature",
            code="E-ARCH",
            message=f"{f.mma_op} needs '{feat}', which {tgt.arch} does not have",
            fix="drop the mma_op pin: the op follows from the operand types",
            fact=f"mma_op={f.mma_op}, missing={feat}",
            where=f.mma_where,
        )]
    return []


def _r_tcgen05_chain_feature(f: TargetFacts, tgt: Target) -> list[RefusalReason]:
    if f.has_chain and not tgt.has("tcgen05"):
        return [RefusalReason(
            rule="tcgen05_chain_feature",
            code="E-ARCH",
            message=f"chained two-product fusion needs 'tcgen05', which {tgt.arch} does not have",
            fix="chained two-product fusion (OperandSource.TMEM) requires sm_100a / sm_103a / sm_100f",
            fact="has_chain=True, missing=tcgen05",
            where=f.chain_where,
        )]
    return []


def _r_tcgen05_fused_sink(f: TargetFacts, tgt: Target) -> list[RefusalReason]:
    if f.selected_rule != "tcgen05_gemm":
        return []
    if f.bad_blockreds:
        o, rop, per = f.bad_blockreds[0]
        return [RefusalReason(
            rule="tcgen05_fused_sink",
            code="E-ARCH",
            message=f"tcgen05 {'block-scaled' if f.is_blockscaled else 'dense'} path does not support blockred {o!r} ({rop}, per={per}) on {f.name}",
            fix="use sm_120a or block width in {32, 64, 128, 256}",
            fact=f"rule=tcgen05_gemm, bad_blockred=({o},{rop},{per})",
            where=f.where,
        )]
    if f.bad_col_blocks:
        o, rop, per = f.bad_col_blocks[0]
        return [RefusalReason(
            rule="tcgen05_fused_sink",
            code="E-ARCH",
            message=f"tcgen05 {'block-scaled' if f.is_blockscaled else 'dense'} path does not support col_block {o!r} ({rop}, per={per}) on {f.name}",
            fix="use sm_120a or col_blocks width 128",
            fact=f"rule=tcgen05_gemm, bad_col_block=({o},{rop},{per})",
            where=f.where,
        )]
    if (f.has_blockred or f.has_col_block or f.has_pick or f.has_pairs) and f.c_major == "M":
        return [RefusalReason(
            rule="tcgen05_fused_sink",
            code="E-ARCH",
            message=f"tcgen05 register-resident blockred/pick/pairs requires N-major output on {f.name} (got C major={f.c_major})",
            fix="use N-major output or sm_120a",
            fact=f"rule=tcgen05_gemm, c_major={f.c_major}, blockred={f.has_blockred}, pick={f.has_pick}, pairs={f.has_pairs}",
            where=f.where,
        )]
    return []


def _r_tcgen05_fp4_kmajor(f: TargetFacts, tgt: Target) -> list[RefusalReason]:
    if f.selected_rule != "tcgen05_gemm" or not f.is_blockscaled:
        return []
    if (f.a_width < 8 or f.b_width < 8) and (f.a_major != "K" or f.b_major != "K"):
        return [RefusalReason(
            rule="tcgen05_fp4_kmajor",
            code="E-ARCH",
            message=f"tcgen05 FP4 block-scaled MMA requires K-major A and B on {f.name} (got A={f.a_major}, B={f.b_major})",
            fix="use K-major FP4 operands",
            fact=f"a_major={f.a_major}, b_major={f.b_major}",
            where=f.mma_where,
        )]
    return []


def _r_tcgen05_bs_single_store(f: TargetFacts, tgt: Target) -> list[RefusalReason]:
    if f.selected_rule != "tcgen05_gemm" or not f.is_blockscaled:
        return []
    if f.has_quantise_sink or f.has_blockred or f.has_pick or f.has_col_block:
        if f.main_store_count > 1:
            return [RefusalReason(
                rule="tcgen05_bs_single_store",
                code="E-ARCH",
                message=f"tcgen05 block-scaled path supports at most one dense store alongside fused sinks on {f.name} (got {f.main_store_count})",
                fix="use sm_120a",
                fact=f"main_store_count={f.main_store_count}",
                where=f.where,
            )]
        return []
    if f.main_store_count != 1:
        return [RefusalReason(
            rule="tcgen05_bs_single_store",
            code="E-ARCH",
            message=f"tcgen05 block-scaled path supports single dense store on {f.name} (got {f.main_store_count})",
            fix="use sm_120a",
            fact=f"main_store_count={f.main_store_count}",
            where=f.where,
        )]
    return []


def _r_tcgen05_epi_input_dims(f: TargetFacts, tgt: Target) -> list[RefusalReason]:
    if f.selected_rule != "tcgen05_gemm" or not f.bad_epi_inputs:
        return []
    en, cdims = f.bad_epi_inputs[0]
    names = ", ".join(x for x, _ in f.bad_epi_inputs)
    return [RefusalReason(
        rule="tcgen05_epi_input_dims",
        code="E-ARCH",
        message=f"tcgen05 epilogue input {en!r} has dims {cdims} (only (M,), (N,), (M, N), or (L, M, N) epilogue tensors are supported on {f.name})",
        fix="use sm_120a",
        fact=f"non_mn_epi_inputs=[{names}]",
        where=f.where,
    )]


def _r_attn_prefill_tc_warp(f: TargetFacts, tgt: Target) -> list[RefusalReason]:
    if f.selected_rule != "attention_prefill_tc_warp" or f.attn_tc_info is None:
        return []
    op, blk, d_val = f.attn_tc_info
    out: list[RefusalReason] = []
    if not tgt.has("warp_mma_f16bf16"):
        out.append(RefusalReason(
            rule="attn_prefill_tc_warp_feature",
            code="E-ARCH",
            message=f"attention({op}) needs 'warp_mma_f16bf16', which {tgt.arch} does not have",
            fix="requires SM120 warp-MMA or SM100/SM103 tcgen05 target",
            fact="missing=warp_mma_f16bf16",
            where=f.where,
        ))
    if d_val == 256:
        out.append(RefusalReason(
            rule="attn_prefill_tc_warp_d256",
            code="E-TARGET",
            message=f"attention({op}) with head_dim=256 requires datacenter Blackwell 'tcgen05', exceeding {tgt.arch}'s SMEM/register budget",
            fix="use sm_100f or sm_103f (tcgen05 attention) for head_dim=256",
            fact="head_dim=256, missing=tcgen05",
            where=f.where,
        ))
    if d_val == 128 and blk == 128:
        out.append(RefusalReason(
            rule="attn_prefill_tc_warp_smem",
            code="E-ARCH",
            message=f"attention({op}) with block=128, D=128 requires 128 KiB SMEM for double-buffered K/V tiles, exceeding {tgt.arch}'s SMEM budget",
            fix="use sm_100f (tcgen05 attention) or block=64 on sm_120a",
            fact="block=128, head_dim=128, smem_need=128KiB",
            where=f.where,
        ))
    return out


def _r_attn_lowp_feature(f: TargetFacts, tgt: Target) -> list[RefusalReason]:
    if f.attn_lowp_op is not None and not (tgt.has("warp_mma_f16bf16") or tgt.has("tcgen05")):
        return [RefusalReason(
            rule="attention_lowp_feature",
            code="E-ARCH",
            message=f"attention({f.attn_lowp_op}) needs 'warp_mma_f16bf16' or 'tcgen05', which {tgt.arch} does not have",
            fix="choose an SM120 (warp_mma_f16bf16) or SM100/SM103 (tcgen05) target",
            fact=f"attn_lowp={f.attn_lowp_op}, missing=warp_mma_f16bf16|tcgen05",
            where=f.where,
        )]
    return []


def _r_grouped_gemm_feature(f: TargetFacts, tgt: Target) -> list[RefusalReason]:
    if f.grouped_mode in ("mxfp4", "nvfp4") and not tgt.has("tcgen05"):
        return [RefusalReason(
            rule="grouped_gemm_fp4_feature",
            code="E-TARGET",
            message=f"grouped_gemm({f.grouped_mode}) requires datacenter Blackwell 'tcgen05', which {tgt.arch} does not have",
            fix="target sm_100f or sm_103f/sm_103a for MXFP4/NVFP4 grouped GEMM",
            fact=f"grouped_mode={f.grouped_mode}, missing=tcgen05",
            where=f.where,
        )]
    if f.grouped_mode == "mx" and not (tgt.has("warp_mma_blockscaled") or tgt.has("tcgen05")):
        return [RefusalReason(
            rule="grouped_gemm_mx8_feature",
            code="E-ARCH",
            message=f"grouped_gemm(mxfp8) needs 'warp_mma_blockscaled' or 'tcgen05', which {tgt.arch} does not have",
            fix="choose an SM120 (warp_mma_blockscaled) or SM100/SM103 (tcgen05) target",
            fact="grouped_mode=mx, missing=warp_mma_blockscaled|tcgen05",
            where=f.where,
        )]
    if f.grouped_mode == "dense" and not (tgt.has("warp_mma_f16bf16") or tgt.has("tcgen05")):
        return [RefusalReason(
            rule="grouped_gemm_bf16_feature",
            code="E-ARCH",
            message=f"grouped_gemm(bf16) needs 'warp_mma_f16bf16' or 'tcgen05', which {tgt.arch} does not have",
            fix="drop the mma_op pin or choose a target supporting this instruction",
            fact="grouped_mode=dense, missing=warp_mma_f16bf16|tcgen05",
            where=f.where,
        )]
    return []


def _r_windowed_pointer_tiled(f: TargetFacts, tgt: Target) -> list[RefusalReason]:
    if f.windowed_pointer_tiled_op is not None and not (tgt.has("warp_mma_f16bf16") or tgt.has("tcgen05")):
        return [RefusalReason(
            rule="windowed_pointer_tiled_feature",
            code="E-ARCH",
            message=f"windowed_pointer({f.windowed_pointer_tiled_op}) needs 'warp_mma_f16bf16' or 'tcgen05', which {tgt.arch} does not have",
            fix="choose an SM120 (warp_mma_f16bf16) or SM100/SM103 (tcgen05) target",
            fact=f"pointer_op={f.windowed_pointer_tiled_op}, missing=warp_mma_f16bf16|tcgen05",
            where=f.where,
        )]
    return []


def _r_tap_redux_feature(f: TargetFacts, tgt: Target) -> list[RefusalReason]:
    if f.has_tap_redux and not tgt.has("redux_f32"):
        return [RefusalReason(
            rule="tap_redux_feature",
            code="E-ARCH",
            message=f"float redux.sync (max) is not supported on {tgt.arch} (NVVM: 'unsupported operation', [ev:redux-f32])",
            fix="drop the tap via pin (the shfl.sync butterfly is the default)",
            fact="tap.via=redux, missing=redux_f32",
            where=f.tap_redux_where,
        )]
    return []


TARGET_REFUSAL_RULES: tuple[TargetRefusalRule, ...] = (
    TargetRefusalRule("mma_op_feature", "product MMA op requires target instruction feature", _r_mma_op_feature),
    TargetRefusalRule("tcgen05_chain_feature", "chained two-product fusion requires tcgen05", _r_tcgen05_chain_feature),
    TargetRefusalRule("tcgen05_fused_sink", "tcgen05 GEMM fused blockred/pick sinks", _r_tcgen05_fused_sink),
    TargetRefusalRule("tcgen05_fp4_kmajor", "tcgen05 FP4 block-scaled operands must be K-major", _r_tcgen05_fp4_kmajor),
    TargetRefusalRule("tcgen05_bs_single_store", "tcgen05 block-scaled supports single dense store", _r_tcgen05_bs_single_store),
    TargetRefusalRule("tcgen05_epi_input_dims", "tcgen05 GEMM epilogue tensor inputs must be (M,N) or (L,M,N)", _r_tcgen05_epi_input_dims),
    TargetRefusalRule("attn_prefill_tc_warp", "SM120 warp-MMA prefill attention feature and 128 KiB SMEM limit", _r_attn_prefill_tc_warp),
    TargetRefusalRule("attention_lowp_feature", "lowp attention requires warp_mma_f16bf16 or tcgen05", _r_attn_lowp_feature),
    TargetRefusalRule("grouped_gemm_feature", "grouped_gemm requires warp_mma_f16bf16 / warp_mma_blockscaled or tcgen05", _r_grouped_gemm_feature),
    TargetRefusalRule("windowed_pointer_tiled_feature", "tiled windowed_pointer requires warp_mma_f16bf16 or tcgen05", _r_windowed_pointer_tiled),
    TargetRefusalRule("tap_redux_feature", "float redux.sync tap requires redux_f32", _r_tap_redux_feature),
)


def evaluate_target_rules(prog: Any, target: str | Target | None = None, *, rule: KernelRule | None = None) -> list[RefusalReason]:
    """Run every rule in ``TARGET_REFUSAL_RULES`` to completion and return all refusal reasons."""
    tgt = _resolve_target(prog, target)
    facts = extract_target_facts(prog, tgt, rule=rule)
    reasons: list[RefusalReason] = []
    for r in TARGET_REFUSAL_RULES:
        reasons.extend(r.evaluate(facts, tgt))
    return reasons


def check_target_support(prog: Any, target: str | Target | None = None, *, rule: KernelRule | None = None) -> None:
    """Enforce ``TARGET_REFUSAL_RULES``; raises the first refusal's ``EmitError``."""
    reasons = evaluate_target_rules(prog, target, rule=rule)
    if reasons:
        raise reasons[0].to_emit_error()


def target_refusals(prog: Any, target: str | Target | None = None) -> list[RefusalReason]:
    """Return EVERY target refusal reason for ``(prog, target)``.

    Starts with all declarative ``TARGET_REFUSAL_RULES`` reasons. If those are empty, also checks
    whether planning raises a target/pin/schema ``EmitError`` (such as an un-scoped pin for a
    field absent on ``target``) so ``target_refusals`` is always consistent with ``make_plan``.
    """
    tgt = _resolve_target(prog, target)
    reasons = evaluate_target_rules(prog, tgt)
    if reasons:
        return reasons
    # Check if planning still refuses (e.g. E-PIN or schema-level constraint)
    from .plan.core import make_plan

    g = _graph_of(prog)
    p_chk = prog
    if hasattr(prog, "graph") and prog.target != tgt.arch:
        from .lang import Program
        p_chk = Program(g.with_target(tgt.arch))
    elif isinstance(prog, ProgramGraph):
        from .lang import Program
        p_chk = Program(g.with_target(tgt.arch))
    try:
        make_plan(p_chk)
    except EmitError as e:
        return [RefusalReason(
            rule=f"plan_{e.code.lower().replace('-', '_')}",
            code=e.code,
            message=e.message,
            fix=e.fix or "",
            fact=f"plan_error={e.code}",
            where=e.where,
        )]
    return []


def build_target_support_table(catalogs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build the machine-readable target-support table across all catalogs and targets."""
    target_names = sorted(TARGETS)
    programs_out: dict[str, dict[str, dict[str, Any]]] = {}
    unlock_counts: dict[str, dict[str, int]] = {t: {} for t in target_names}
    total_refused_by_rule: dict[str, dict[str, int]] = {t: {} for t in target_names}
    planned_by_target: dict[str, int] = {t: 0 for t in target_names}
    refused_by_target: dict[str, int] = {t: 0 for t in target_names}
    total_pairs = 0

    for cat_lbl, mod in catalogs:
        cat_map: dict[str, dict[str, Any]] = {}
        for nm in sorted(mod.names()):
            tgt_map: dict[str, Any] = {}
            for t_name in target_names:
                total_pairs += 1
                p = mod.program(nm)
                p.target = t_name
                rs = target_refusals(p, t_name)
                if not rs:
                    planned_by_target[t_name] += 1
                    tgt_map[t_name] = {"status": "planned", "reasons": []}
                else:
                    refused_by_target[t_name] += 1
                    rule_ids = [r.rule for r in rs]
                    for rid in rule_ids:
                        total_refused_by_rule[t_name][rid] = total_refused_by_rule[t_name].get(rid, 0) + 1
                    if len(rule_ids) == 1:
                        only = rule_ids[0]
                        unlock_counts[t_name][only] = unlock_counts[t_name].get(only, 0) + 1
                    tgt_map[t_name] = {
                        "status": "refused",
                        "reasons": [{"rule": r.rule, "code": r.code, "fact": r.fact} for r in rs],
                    }
            cat_map[nm] = tgt_map
        programs_out[cat_lbl] = cat_map

    # Sort dicts deterministically
    unlock_sorted = {t: dict(sorted(m.items(), key=lambda kv: (-kv[1], kv[0]))) for t, m in unlock_counts.items()}
    by_rule_sorted = {t: dict(sorted(m.items(), key=lambda kv: (-kv[1], kv[0]))) for t, m in total_refused_by_rule.items()}

    return {
        "targets": target_names,
        "summary": {
            "total_pairs": total_pairs,
            "planned_by_target": planned_by_target,
            "refused_by_target": refused_by_target,
            "refused_by_rule": by_rule_sorted,
        },
        "unlock_counts": unlock_sorted,
        "programs": programs_out,
    }


def format_target_support_md(table: dict[str, Any]) -> str:
    """Render ``docs/dsl/TARGET_SUPPORT.md`` from ``build_target_support_table``."""
    targets = table["targets"]
    summ = table["summary"]
    lines = [
        "# Target Support Table",
        "",
        "Generated from `sleek.dsl._core.target_rules.build_target_support_table`",
        "(machine-readable data in `tests/dsl/target_support_table.json`).",
        "",
        "## Summary by Target",
        "",
        "| Target | Planned | Refused |",
        "|---|---:|---:|",
    ]
    for t in targets:
        lines.append(f"| `{t}` | {summ['planned_by_target'][t]} | {summ['refused_by_target'][t]} |")

    lines.extend([
        "",
        "## What One Fix Unlocks",
        "",
        "Count of programs per target whose **sole** refusal reason is the given rule (fixing that one rule unlocks them immediately):",
        "",
        "| Target | Rule | Sole-Reason Unlocks | Total Refused by Rule |",
        "|---|---|---:|---:|",
    ])
    for t in targets:
        by_r = summ["refused_by_rule"].get(t, {})
        unl = table["unlock_counts"].get(t, {})
        for rid, tot in by_r.items():
            lines.append(f"| `{t}` | `{rid}` | {unl.get(rid, 0)} | {tot} |")

    lines.extend([
        "",
        "## Refused Programs (Every Reason)",
        "",
        "| Catalog | Program | Target | Reasons |",
        "|---|---|---|---|",
    ])
    for cat_lbl, pmap in sorted(table["programs"].items()):
        for nm, tmap in sorted(pmap.items()):
            for t in targets:
                cell = tmap[t]
                if cell["status"] == "refused":
                    rs = ", ".join(f"`{r['rule']}` ({r['code']})" for r in cell["reasons"])
                    lines.append(f"| {cat_lbl} | `{nm}` | `{t}` | {rs} |")
    lines.append("")
    return "\n".join(lines)
