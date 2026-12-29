# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarative PlanField schemas for SM100/SM103 ``tcgen05`` GEMM and ``tcgen05_chain`` (Layer 4).

Pure Python (standard library only).
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

from .. import expr as _expr
from ..base import CARDS, EmitError, InternalScheduleError
from .schema import (
    AnyOf,
    BoolDomain,
    ChoiceSet,
    DefaultRule,
    IntRange,
    PlanField,
    PlanSchema,
    ResourceConstraint,
    TupleDomain,
    Unbounded,
    common_gemm_plan_fields,
    cta_reg_pool_ceiling,
)


# --------------------------------------------------------------------------- Shared Facts container
@dataclass
class GemmFacts:
    prog: Any
    core: Any
    mma: Any
    mma_op: str
    mma_where: Any
    epilogues: list[Any]
    tgt: Any
    card_key: str
    card_name: str
    is_blockscaled: bool
    kop: str
    inst: tuple[int, int, int]
    sf_vec: int
    c_out_bytes: int
    hints: dict[str, int]
    card_l2: int
    core_hash: str | None
    vias: dict[str, str]
    value_inputs: dict[str, Any]
    staged: dict[str, Any]
    pre_items: list[dict[str, Any]]
    pre_fused: set[str]
    tbytes: list[int]
    stage_bytes: int
    # Mutable scratch populated by derived fields that share intermediate structures (smem parts/layout)
    aux: dict[str, Any]


# --------------------------------------------------------------------------- 1. tcgen05 GEMM Schema
def _is_plain_bs_bf16_gemm(f: GemmFacts) -> bool:
    """True for non-batched BF16/FP16-output block-scaled GEMMs eligible for 256x256 (acc_stages=1).

    Covers plain K/K block-scaled GEMMs (MX8/MXFP4/NVFP4) plus MXFP8 forward (optional 1D N-bias
    and/or explicit ``round_to(..., dt.bf16|dt.f16)``) and MXFP8 dX (``a_major='K', b_major='N'``
    with optional BF16/FP16 round). Keeps FP32-output ``dW``, ``a_major='M'``, batched, tapped,
    reduced, and quantized-sink GEMMs on ``256x128 (acc_stages=2)``.
    """
    from ..graph.nodes import QuantiseOp, ReduceOp, StoreOp, TapOp
    if not f.is_blockscaled or f.prog.batch:
        return False
    is_mx8 = f.mma_op == "tcgen05.MmaMXF8F6F4Op"
    a_maj = f.prog.values[f.mma.a].vtype.major
    b_maj = f.prog.values[f.mma.b].vtype.major
    if a_maj != "K":
        return False
    if b_maj != "K" and not (b_maj == "N" and is_mx8):
        return False
    if f.c_out_bytes != 2 or f.pre_items:
        return False
    if any(isinstance(op, (TapOp, ReduceOp)) for op in f.prog.ops):
        return False
    if any(isinstance(op, QuantiseOp) and op.is_gemm_sink for op in f.prog.ops):
        return False
    stores = [op for op in f.prog.ops if isinstance(op, StoreOp) and not op.dest.endswith("_mirror")]
    if len(stores) != 1 or stores[0].pair_mode:
        return False
    if len(f.epilogues) != 1:
        return False
    _vid, root, extra, _w = f.epilogues[0]
    node = root.args[0] if (root.op == "round" and root.dtype.name in ("bfloat16", "float16")) else root

    def _is_acc(nd) -> bool:
        return nd.op == "in" and nd.attr == (0, "acc")

    def _is_1d_col_bias(nd) -> bool:
        inner = nd.args[0] if (nd.op == "cast" and nd.dtype.name == "float32") else nd
        if inner.op != "col" or not isinstance(inner.attr, tuple) or len(inner.attr) < 2:
            return False
        gv = extra.get(inner.attr[1])
        return gv is not None and gv.role == "input" and gv.vtype.shape == ("N",)

    if not extra:
        return _is_acc(node)
    if is_mx8 and len(extra) == 1 and node.op == "add":
        return (
            (_is_acc(node.args[0]) and _is_1d_col_bias(node.args[1]))
            or (_is_acc(node.args[1]) and _is_1d_col_bias(node.args[0]))
        )
    return False


def _is_sm103_k96_op(op_s: str) -> bool:
    return op_s == "tcgen05.SM103MmaMXF4NVF4Op"


def _tcgen05_default_tile_k(facts: GemmFacts, mma_op: str | None = None) -> int:
    if not facts.is_blockscaled:
        return 64
    op_s = facts.mma_op if mma_op is None else str(mma_op)
    if op_s == "tcgen05.MmaMXF8F6F4Op":
        return 128
    if op_s in ("tcgen05.MmaMXF4Op", "tcgen05.MmaMXF4NVF4Op"):
        return 256
    if _is_sm103_k96_op(op_s):
        return 768
    raise InternalScheduleError(f"unsupported block-scaled tcgen05 op {op_s!r}", where=facts.mma_where)


def _tcgen05_fast_axis(facts: GemmFacts, mma_mn: tuple[int, int]) -> str:
    from .core import order_model
    model = order_model(facts.prog, int(mma_mn[0]), int(mma_mn[1]), facts.card_l2)
    if model is not None:
        (n_b, _), (m_b, _) = model["N"], model["M"]
        return "N" if (n_b < m_b or (n_b == m_b and facts.hints["N"] <= facts.hints["M"])) else "M"
    if "M" in facts.hints and "N" in facts.hints:
        return "N" if facts.hints["N"] <= facts.hints["M"] else "M"
    return "N"


def _tcgen05_extents(facts: GemmFacts, split_k_val: Any = None, mma_op: str | None = None) -> tuple:
    from ..graph.nodes import QuantiseOp, ReduceOp, StoreOp
    g = facts.prog
    is_sm103_k96 = _is_sm103_k96_op(facts.mma_op if mma_op is None else str(mma_op))
    ext = []
    stores = [op for op in g.ops if isinstance(op, StoreOp)]
    quants = [op for op in g.ops if isinstance(op, QuantiseOp) and op.is_gemm_sink]
    blockreds = [op for op in g.ops if isinstance(op, ReduceOp) and op.kind == "block"]
    bcolsums = [op for op in g.ops if isinstance(op, ReduceOp) and op.kind == "col_block"]
    has_compact = any(op.pair_mode == "compact" for op in stores) or any(op.pair_mode == "compact" for op in quants)
    blk_pers = [int(g.values[b.out].vtype.vec) for b in blockreds] + [int(p["per"]) for p in facts.pre_items]
    for d in ("M", "N", "K"):
        mult = facts.sf_vec if (facts.is_blockscaled and d == "K") else 1
        for nm in g.ir_input_order:
            gv = g.values[nm]
            if gv.role in ("scalar_in", "scalar_out") or gv.kind in ("scale", "blocks") or len(gv.vtype.shape) < 2:
                continue
            if gv.vtype.major == d:
                r = max(1, 128 // max(1, gv.vtype.dtype.width))
                mult = mult * r // math.gcd(mult, r)
        for s in stores:
            out_gv = g.values[s.dest]
            if out_gv.vtype.major == d:
                r = max(1, 128 // max(1, out_gv.vtype.dtype.width))
                if s.pair_mode == "compact" and d == "N":
                    r = r * 2
                mult = mult * r // math.gcd(mult, r)
        q_vecs = [g.values[q.out_scales].vtype.vec * (2 if q.pair_mode == "compact" and d == "N" else 1)
                  for q in quants if g.values[q.out_scales].along == d]
        for qv in q_vecs:
            mult = mult * qv // math.gcd(mult, qv)
        if d == "N":
            for bp in blk_pers:
                mult = mult * bp // math.gcd(mult, bp)
        if d == "M" and bcolsums:
            for b in bcolsums:
                bv = int(g.values[b.out].vtype.vec)
                mult = mult * bv // math.gcd(mult, bv)
        if d == "N" and has_compact:
            mult = mult * 2 // math.gcd(mult, 2)
        if is_sm103_k96 and d == "K":
            mult = math.lcm(mult, 96)
        dname = g.dim_name(d)
        if is_sm103_k96 and d == "K":
            ext.append((d, dname, mult, "16-byte TMA alignment and SM103 Ultra FP4 K=96 MMA"))
        elif facts.is_blockscaled and d == "K":
            ext.append((d, dname, mult, f"16-byte TMA alignment and scale block length ({facts.sf_vec})"))
        elif q_vecs:
            ext.append((d, dname, mult, f"16-byte TMA alignment and quantize block length ({max(q_vecs)})"))
        elif d == "N" and blk_pers:
            ext.append((d, dname, mult, f"16-byte TMA alignment and block reduction width ({max(blk_pers)})"))
        else:
            ext.append((d, dname, mult, "16-byte TMA alignment" if mult > 1 else "any extent"))
    if g.batch:
        if facts.mma.split_k:
            if isinstance(split_k_val, int) and not isinstance(split_k_val, bool):
                ext.append(("L", g.dim_name("L"), 1, f"pinned split_k={split_k_val}: K-split partial output slices", split_k_val))
            else:
                ext.append(("L", g.dim_name("L"), 1, "any extent >= 1: dynamic split-K partial output slices (S = c.shape[0])"))
        else:
            ext.append(("L", g.dim_name("L"), 1, "any batch extent"))
    return tuple(ext)


def _tcgen05_stage_bytes_cta(facts: GemmFacts, res: dict[str, Any]) -> int:
    cta_group = int(res["tcgen05.cta_group"])
    mma_mn = res["tcgen05.mma_tiler_mn"]
    tile_k = int(res["tcgen05.tile_k"])
    op_s = str(res.get("mma_op", facts.mma_op))
    if _is_sm103_k96_op(op_s):
        # SM103 circular AB buffer: one 256-K FP4 (0.5 B/elem = 128 B/row) box per CTA
        cta_m = int(mma_mn[0]) // cta_group
        b_rows = int(mma_mn[1]) // cta_group
        return (cta_m + b_rows) * 128
    if facts.is_blockscaled:
        a_bits = facts.prog.values[facts.mma.a].vtype.dtype.width
        b_bits = facts.prog.values[facts.mma.b].vtype.dtype.width
        # kind::mxf8f6f4 unpacks sub-byte (e2m1) operands to 8-bit b4x16_p64 containers in SMEM.
        if op_s == "tcgen05.MmaMXF8F6F4Op":
            a_bits = max(a_bits, 8)
            b_bits = max(b_bits, 8)
        per_cta_a = ((int(mma_mn[0]) // cta_group) * tile_k * a_bits) // 8
        per_cta_b = ((int(mma_mn[1]) // cta_group) * tile_k * b_bits) // 8
        per_cta_sfa = (int(mma_mn[0]) // cta_group) * (tile_k // facts.sf_vec)
        per_cta_sfb = int(mma_mn[1]) * (tile_k // facts.sf_vec)
        return per_cta_a + per_cta_b + per_cta_sfa + per_cta_sfb
    return ((int(mma_mn[0]) // cta_group) * tile_k * 2) + ((int(mma_mn[1]) // cta_group) * tile_k * 2)


def _tcgen05_tmem_cols(facts: GemmFacts, res: dict[str, Any]) -> int:
    acc_stages = int(res["tcgen05.acc_stages"])
    n_tile = int(res["tcgen05.mma_tiler_mn"][1])
    if facts.is_blockscaled:
        needed = acc_stages * n_tile + int(res["tcgen05.sfa_tmem_cols"]) + int(res["tcgen05.sfb_tmem_cols"])
    else:
        needed = acc_stages * n_tile
    return min(512, max(32, 1 << (needed - 1).bit_length()))


def _tcgen05_reg_pool_check(facts: GemmFacts, res: dict[str, Any]) -> str | None:
    repi = int(res.get("tcgen05.regs_epi", 0) or 0)
    rmma = int(res.get("tcgen05.regs_mma", 0) or 0)
    rload = int(res.get("tcgen05.regs_load", 0) or 0)
    if repi == 0 and rmma == 0 and rload == 0:
        return None
    n_thr = int(res["threads"])
    n_warps = n_thr // 32
    wg_thr, _, pool = cta_reg_pool_ceiling(n_warps)
    launch_r = (min(255, int(facts.tgt.regs_per_sm) // n_thr) // 8) * 8
    eff_pool = min(pool, n_thr * launch_r)
    # 4 epi warps (1 WG) + 1 mma + 1..2 load + optional 1 clc (1 WG)
    other_r = max(rmma, rload)
    total = 128 * repi + (wg_thr - 128) * other_r
    if total > eff_pool:
        return (
            f"[tcgen05_reg_pool_ceiling] tcgen05 register split ({repi}/{other_r}) uses {total} regs > "
            f"CTAPOOL {eff_pool} ({n_thr} threads; excess +{total - eff_pool} regs)"
        )
    return None


def _build_tcgen05_gemm_schema(facts: GemmFacts) -> PlanSchema:
    from ..graph.nodes import QuantiseOp, ReduceOp, StoreOp
    from .core import require_target_form
    from ..ws import tcgen05_sf_tmem_cols

    normal_stores = [
        op for op in facts.prog.ops
        if isinstance(op, StoreOp) and not op.dest.endswith("_mirror") and not op.pair_mode
    ]
    has_main_store = bool(normal_stores)
    has_bcolsum = any(
        isinstance(op, ReduceOp) and op.kind == "col_block" and op.reduce_op == "colsum"
        for op in facts.prog.ops
    )
    pair_stores = [
        op for op in facts.prog.ops
        if isinstance(op, StoreOp) and not op.dest.endswith("_mirror") and op.pair_mode
    ]
    expand_pair_stores = [op for op in pair_stores if op.pair_mode == "expand"]
    has_expand_pair_tma = bool(expand_pair_stores)
    compact_pair_stores = [op for op in pair_stores if op.pair_mode == "compact"]
    normal_quants = [
        op for op in facts.prog.ops
        if isinstance(op, QuantiseOp) and op.is_gemm_sink and not op.pair_mode
    ]
    compact_quants = [
        op for op in facts.prog.ops
        if isinstance(op, QuantiseOp) and op.is_gemm_sink and op.pair_mode == "compact"
    ]
    has_compact_quant = bool(compact_quants)
    tma_eligible_quants = [
        op for op in facts.prog.ops
        if isinstance(op, QuantiseOp) and op.is_gemm_sink and not op.pair_mode
        and facts.prog.values[op.out_codes].vtype.major == facts.prog.values[op.out_codes].vtype.shape[1]
        and facts.prog.values[op.out_codes].vtype.dtype.width == 8
        and facts.prog.values[op.out_scales].vtype.vec == 32
    ]
    epi_2d_load_items: tuple[tuple[str, int], ...] = tuple(dict.fromkeys(
        (f"tcgen05.values.{en}.load", max(1, eg.vtype.dtype.width // 8))
        for _vid, _root, extra, _w in facts.epilogues
        for en, eg in extra.items()
        if eg.role != "scalar_in" and len(eg.vtype.shape) == 2 and not eg.pair_mode
    ))
    all_2d_epi_load_fields: tuple[str, ...] = tuple(fn for fn, _ in epi_2d_load_items)
    f32_epi_load_fields: tuple[str, ...] = tuple(fn for fn, eb in epi_2d_load_items if eb == 4)
    from ..graph.nodes import TapOp as _TapOp
    has_m_major_bf16_quant_only = (
        (not has_main_store)
        and bool(tma_eligible_quants)
        and (not any(isinstance(op, _TapOp) for op in facts.prog.ops))
        and len(epi_2d_load_items) == 1
        and all(
            eg.vtype.dtype.name == "bfloat16" and eg.vtype.major == "M"
            for _vid, _rt, extra, _w in facts.epilogues
            for _en, eg in extra.items()
            if eg.role != "scalar_in" and len(eg.vtype.shape) == 2 and not eg.pair_mode
        )
    )

    has_single_row_quant_tma_store = (
        facts.is_blockscaled
        and len(normal_stores) == 1
        and len(tma_eligible_quants) == 1
        and not has_bcolsum
        and facts.prog.values[tma_eligible_quants[0].out_scales].along == facts.prog.values[tma_eligible_quants[0].out_codes].vtype.shape[1]
        and facts.prog.values[normal_stores[0].dest].vtype.dtype.cutlass == "BFloat16"
    )
    has_single_row_quant_with_epi_in = has_single_row_quant_tma_store and bool(epi_2d_load_items)

    def _tcgen05_col_tmp_bytes(res: dict[str, Any]) -> int:
        cta_m = int(res["tcgen05.mma_tiler_mn"][0]) // int(res["tcgen05.cta_group"])
        return (
            8192
            if cta_m == 128
            and res.get("tcgen05.quant_tma_store")
            and any(
                facts.prog.values[q.out_scales].along != facts.prog.values[q.out_codes].vtype.shape[1]
                and facts.prog.values[q.out_codes].vtype.dtype.cutlass == "Float8E4M3FN"
                and q.round_to is not None
                and q.round_to.cutlass == "BFloat16"
                for q in tma_eligible_quants
            )
            else 0
        )

    def _tcgen05_epi_reserve(res: dict[str, Any]) -> int:
        q_tma_bytes = len(tma_eligible_quants) * 2 * 128 * 32 if res.get("tcgen05.quant_tma_store") else 0
        if not res["tcgen05.use_tma_store"]:
            if has_expand_pair_tma:
                return 66 * 1024
            epi_in_bytes = sum(2 * 128 * 32 * eb for fn, eb in epi_2d_load_items if res.get(fn) == "tma")
            return 4 * 1024 + epi_in_bytes + q_tma_bytes
        extra_f32 = sum(30 * 1024 for fn in f32_epi_load_fields if res.get(fn) == "tma")
        extra_bf16_q = (
            sum(16 * 1024 for fn, eb in epi_2d_load_items if eb == 2 and res.get(fn) == "tma")
            if res.get("tcgen05.quant_tma_store") else 0
        )
        c_save = (
            16 * 1024
            if (res.get("tcgen05.quant_tma_store") and facts.c_out_bytes <= 2 and int(res.get("tcgen05.epi_stages", 4)) <= 2)
            else 0
        )
        return 36 * 1024 - c_save + extra_f32 + extra_bf16_q + q_tma_bytes

    def _tcgen05_sm103_epi_bytes(f: GemmFacts, res: dict[str, Any]) -> int:
        cta_group = int(res["tcgen05.cta_group"])
        mma_m, mma_n = int(res["tcgen05.mma_tiler_mn"][0]), int(res["tcgen05.mma_tiler_mn"][1])
        cta_m = mma_m // cta_group
        cta_n = mma_n
        epi_st = int(res["tcgen05.epi_stages"])
        use_tma_store = bool(res["tcgen05.use_tma_store"])
        use_compact_pair_tma = (
            not use_tma_store
            and not normal_stores
            and bool(compact_pair_stores)
            and not expand_pair_stores
            and all(op.pair_mode == "compact" for op in pair_stores)
            and bool(compact_quants)
            and not normal_quants
            and cta_m == 128
            and cta_n % 64 == 0
        )
        if use_tma_store:
            epi_b = epi_st * min(64, cta_m) * min(64, cta_n) * f.c_out_bytes
        elif use_compact_pair_tma:
            epi_b = (
                sum(2 * 128 * 32 * max(2, f.prog.values[op.dest].vtype.dtype.width // 8) for op in compact_pair_stores)
                + len(compact_quants) * 2 * 128 * 32 * 1
            )
        else:
            epi_b = 0
        epi_in_b = sum(2 * 128 * 32 * eb for fn, eb in epi_2d_load_items if res.get(fn) == "tma")
        q_tma_b = len(tma_eligible_quants) * 2 * 128 * 32 if (res.get("tcgen05.quant_tma_store") and cta_m == 128) else 0
        return epi_b + epi_in_b + q_tma_b

    def _tcgen05_sm103_smem_used(f: GemmFacts, res: dict[str, Any], ab_st: int, sf_st: int) -> int:
        cta_group = int(res["tcgen05.cta_group"])
        mma_m, mma_n = int(res["tcgen05.mma_tiler_mn"][0]), int(res["tcgen05.mma_tiler_mn"][1])
        cta_m = mma_m // cta_group
        ab_box = (cta_m + mma_n // cta_group) * 128
        sf_stage = (cta_m + mma_n) * 12
        return (
            ab_st * ab_box
            + sf_st * sf_stage
            + _tcgen05_sm103_epi_bytes(f, res)
            + _tcgen05_col_tmp_bytes(res)
            + 2048
        )

    def _sm103_default_ab_stages(f: GemmFacts, res: dict[str, Any]) -> int:
        hw_cap = int(f.tgt.smem_capacity)
        cap = min(int(res["tcgen05.smem_cap"]), hw_cap) // int(res.get("tcgen05.ctas_per_sm", 1) or 1)
        if _tcgen05_sm103_smem_used(f, res, 6, 3) <= cap:
            return 6
        return 3

    def _sm103_default_sf_stages(f: GemmFacts, res: dict[str, Any]) -> int:
        hw_cap = int(f.tgt.smem_capacity)
        cap = min(int(res["tcgen05.smem_cap"]), hw_cap) // int(res.get("tcgen05.ctas_per_sm", 1) or 1)
        ab_st = int(res["tcgen05.ab_stages"])
        for sf_st in (4, 3, 2):
            if _tcgen05_sm103_smem_used(f, res, ab_st, sf_st) <= cap:
                return sf_st
        return 2

    def _check_target_forms(f: GemmFacts, res: dict[str, Any]) -> str | None:
        cta_group = int(res["tcgen05.cta_group"])
        if f.is_blockscaled:
            op_s = str(res.get("mma_op", f.mma_op))
            if op_s == "tcgen05.MmaMXF8F6F4Op":
                bs_form = f"tcgen05_mma_mxf8f6f4_block32_{cta_group}cta"
            elif op_s == "tcgen05.MmaMXF4Op":
                bs_form = f"tcgen05_mma_mxf4nvf4_block32_{cta_group}cta"
            elif op_s == "tcgen05.MmaMXF4NVF4Op":
                bs_form = f"tcgen05_mma_mxf4nvf4_block16_{cta_group}cta"
            elif _is_sm103_k96_op(op_s):
                a_maj = f.prog.values[f.mma.a].vtype.major
                b_maj = f.prog.values[f.mma.b].vtype.major
                if a_maj != "K" or b_maj != "K":
                    return (
                        f"tcgen05.SM103MmaMXF4NVF4Op requires K-major A and B "
                        f"(got A={a_maj}, B={b_maj})"
                    )
                bs_form = f"tcgen05_mma_sm103_mxf4nvf4_k96_{cta_group}cta"
            else:
                return f"unsupported block-scaled tcgen05 op {op_s!r}"
            require_target_form(f.tgt, bs_form, f.mma_where)
            require_target_form(f.tgt, f"tcgen05_cp_32x128b_warpx4_{cta_group}cta", f.mma_where)
        else:
            require_target_form(f.tgt, "tcgen05_mma_bf16_2cta" if cta_group == 2 else "tcgen05_mma_bf16_1cta", f.mma_where)
        require_target_form(f.tgt, "tcgen05_ld_plain", f.mma_where)
        require_target_form(f.tgt, "tcgen05_wait_ld", f.mma_where)
        require_target_form(f.tgt, "tma_load_2d", f.mma_where)
        return None

    is_split_k = bool(facts.mma.split_k)
    is_sm103_k96 = _is_sm103_k96_op(facts.mma_op)
    is_nvfp4_pair = (
        facts.is_blockscaled
        and facts.sf_vec == 16
        and facts.prog.values[facts.mma.a].vtype.dtype.name == "float4_e2m1fn"
        and facts.prog.values[facts.mma.b].vtype.dtype.name == "float4_e2m1fn"
        and facts.prog.values[facts.mma.tile_blocks[2][0]].vtype.dtype.name == "float8_e4m3fn"
    )
    mma_op_legal = (
        ChoiceSet(("tcgen05.MmaMXF4NVF4Op", "tcgen05.SM103MmaMXF4NVF4Op"))
        if (is_nvfp4_pair and facts.tgt.has("tcgen05_mma_sm103_mxf4nvf4_k96_1cta"))
        else None
    )
    fields: list[PlanField] = common_gemm_plan_fields(
        facts.core_hash, facts.tgt, facts.mma_op, card_name=facts.card_name, mma_op_legal=mma_op_legal,
    )
    fields.extend([
        PlanField(
            "split_k",
            legal=AnyOf((ChoiceSet(("dynamic",)), IntRange(1, 64))) if is_split_k else ChoiceSet((1,)),
            omit_when_unpinned=not is_split_k,
            error_code="E-PIN",
            legal_hint=(
                "'dynamic' or positive integer in [1, 64]"
                if is_split_k
                else "1 (split_k > 1 requires a 3-D partial output F32[S, M, N](a @ b.T))"
            ),
            rules=(
                DefaultRule(
                    "tcgen05_split_k_dynamic", lambda f: bool(f.mma.split_k), "dynamic", "derived",
                    "runtime split-K slice count S = c.shape[0] (pin an integer >= 1 to specialize and lock S)",
                ),
                DefaultRule(
                    "tcgen05_split_k_default", lambda f: not f.mma.split_k, 1, "derived",
                    "no K-splitting (2-D output)",
                ),
            ),
        ),
        # Update §5.5: shape is target-fixed ("tcgen05") on sm_100f; never clobbered by SM120 desk pins!
        PlanField("shape", legal=ChoiceSet(("tcgen05",)), pinnable=False, rules=(
            DefaultRule("tcgen05_fixed_shape", lambda _f: True, "tcgen05", "derived",
                        "SM100/SM103 warp-specialized tcgen05/TMEM persistent skeleton"),
        )),
        PlanField(
            "tcgen05.cta_group",
            legal=ChoiceSet((1, 2)),
            error_code="E-SHAPE",
            legal_hint="1 or 2",
            rules=(
                DefaultRule(
                    "tcgen05_bs_cta_group_default", lambda f: f.is_blockscaled, 2, "arbitrary",
                    "block-scaled tcgen05 default 2CTA cluster (1CTA overridable for Call V parity comparison; untimed on B200)",
                ),
                DefaultRule(
                    "tcgen05_dense_cta_group_measured", lambda f: not f.is_blockscaled, 2, "measured",
                    "2CTA cluster beats 1CTA by +15.5%..+23.7% on B200/B300 BF16 across 4 shapes "
                    "(1786 vs 1546 TFLOP/s at 4096^3, 970 vs 784 at 32768x768x3072; results/modal/goldens/r24_p1.json)",
                    evidence_card="b200",
                    evidence_ref="r24_p1.json: 2CTA vs 1CTA +15.5%..+23.7%",
                ),
            ),
        ),
        PlanField(
            "tcgen05.cluster_shape_mn",
            inputs=("mma_op", "tcgen05.cta_group"),
            legal=ChoiceSet(((1, 1), (2, 1))) if is_sm103_k96 else ChoiceSet(((1, 1), (1, 2), (1, 4), (2, 1), (2, 2), (2, 4), (4, 2), (4, 4))),
            extra_check=lambda v, f, r: (
                f"tcgen05.SM103MmaMXF4NVF4Op requires tcgen05.cluster_shape_mn == ({int(r['tcgen05.cta_group'])}, 1) "
                f"(got cluster_shape_mn={tuple(v)} with cta_group={int(r['tcgen05.cta_group'])})"
                if (
                    _is_sm103_k96_op(str(r.get("mma_op", f.mma_op)))
                    and tuple(int(x) for x in v) != (int(r["tcgen05.cta_group"]), 1)
                )
                else None
            ),
            legal_hint=(
                "(1, 1) for cta_group=1; (2, 1) for cta_group=2"
                if is_sm103_k96
                else ""
            ),
            rules=(DefaultRule(
                "tcgen05_cluster_from_cta_group", lambda _f: True,
                lambda _f, r: (2, 1) if int(r["tcgen05.cta_group"]) == 2 else (1, 1),
                "derived", "cluster shape matching tcgen05.cta_group (2x1 for 2CTA, 1x1 for 1CTA; multicast clusters opt-in)",
            ),),
        ),
        PlanField(
            "tcgen05.mma_tiler_mn",
            inputs=("mma_op", "tcgen05.cta_group"),
            legal=TupleDomain((ChoiceSet((128, 256)), ChoiceSet((128, 256)))) if is_sm103_k96 else TupleDomain((ChoiceSet((128, 256)), ChoiceSet((64, 128, 256)))),
            extra_check=lambda v, f, r: (
                f"tcgen05.SM103MmaMXF4NVF4Op requires tcgen05.mma_tiler_mn[0] == 128 * tcgen05.cta_group "
                f"(got mma_tiler_mn={tuple(v)} with cta_group={int(r['tcgen05.cta_group'])})"
                if (
                    _is_sm103_k96_op(str(r.get("mma_op", f.mma_op)))
                    and int(v[0]) != 128 * int(r["tcgen05.cta_group"])
                )
                else (
                    f"tcgen05.SM103MmaMXF4NVF4Op requires tcgen05.mma_tiler_mn[1] in (128, 256) (got {tuple(v)})"
                    if (
                        _is_sm103_k96_op(str(r.get("mma_op", f.mma_op)))
                        and int(v[1]) not in (128, 256)
                    )
                    else None
                )
            ),
            legal_hint=(
                "(128, 128) or (128, 256) for cta_group=1; (256, 128) or (256, 256) for cta_group=2"
                if is_sm103_k96
                else ""
            ),
            rules=(
                DefaultRule(
                    "tcgen05_bs_fp4_mma_tiler_measured",
                    lambda f: _is_plain_bs_bf16_gemm(f) and f.mma_op in ("tcgen05.MmaMXF4Op", "tcgen05.MmaMXF4NVF4Op", "tcgen05.SM103MmaMXF4NVF4Op"),
                    lambda _f, r: (256, 256) if int(r["tcgen05.cta_group"]) == 2 else (128, 128),
                    "measured",
                    "2CTA 256x256 (acc_stages=1) beats 256x128 (acc_stages=2) on B200 8192^3 random quantised FP4: "
                    "MXFP4 +11.6% (5,003.4 vs 4,481.8 TF/s, 7% fewer cycles), NVFP4 +17.0% (4,759.5 vs 4,067.3, 18% fewer cycles), "
                    "0 bit diffs vs SM120 desk; power-capped 1 kW blocks unsettled (10-25% clock spread) ([ev:r27-sm100-promotions]; B200)",
                    evidence_card="b200",
                    evidence_ref="r27_launch_s1_b200.json: 256x256(acc1) +11.6% MXFP4, +17.0% NVFP4",
                ),
                DefaultRule(
                    "tcgen05_bs_mx8_mma_tiler_measured",
                    lambda f: _is_plain_bs_bf16_gemm(f) and f.mma_op == "tcgen05.MmaMXF8F6F4Op",
                    lambda _f, r: (256, 256) if int(r["tcgen05.cta_group"]) == 2 else (128, 128),
                    "measured",
                    "2CTA 256x256 (acc_stages=1) beats 256x128 (acc_stages=2) on B200 8192^3 random quantised MX8: "
                    "+6.63% interleaved (2,329.9 vs 2,185.0 TF/s, 0.82% max repeat spread, 1.7% fewer cycles, 949 vs 977 W, "
                    "0 bit diffs vs SM120 desk; results/modal/goldens/r28_launch_l1_b200.json; B200)",
                    evidence_card="b200",
                    evidence_ref="r28_launch_l1_b200.json: MX8 256x256(acc1) +6.63% (0.82% spread, 1.7% fewer cycles)",
                ),
                DefaultRule(
                    "tcgen05_bs_mma_tiler_default", lambda f: f.is_blockscaled and not _is_plain_bs_bf16_gemm(f),
                    lambda _f, r: (256, 128) if int(r["tcgen05.cta_group"]) == 2 else (128, 128),
                    "arbitrary",
                    "block-scaled tcgen05 cluster tile (N=128 leaves TMEM [256..512) for scale factors alongside 2x128 acc stages)",
                ),
                DefaultRule(
                    "tcgen05_dense_mma_tiler_measured", lambda f: not f.is_blockscaled,
                    lambda _f, r: (256, 256) if int(r["tcgen05.cta_group"]) == 2 else (128, 128),
                    "measured",
                    "2CTA 256x256 (tmem_cols=512, SMEM/TC 0.50) achieves 1.0257x geomean / 1.0387x worst vs cuBLAS_best "
                    "across 5 B200 shapes (+21.1% at 8192^3, +7.3% at 8192x3072x768; results/modal/goldens/r25_call_c_b200.json)",
                    evidence_card="b200",
                    evidence_ref="r25_call_c_b200.json: 256x256 vs 256x128 +21.1% at 8192^3",
                ),
            ),
        ),
        PlanField(
            "tcgen05.tile_k",
            inputs=("mma_op",),
            legal=ChoiceSet((768,)) if is_sm103_k96 else ChoiceSet((64, 128, 256, 768)),
            extra_check=lambda v, f, r: (
                f"tcgen05.SM103MmaMXF4NVF4Op requires tcgen05.tile_k=768 (got {v})"
                if (_is_sm103_k96_op(str(r.get("mma_op", f.mma_op))) and int(v) != 768)
                else (
                    f"tcgen05.tile_k=768 is only valid for tcgen05.SM103MmaMXF4NVF4Op (got {r.get('mma_op', f.mma_op)})"
                    if ((not _is_sm103_k96_op(str(r.get("mma_op", f.mma_op)))) and int(v) == 768)
                    else None
                )
            ),
            rules=(
                DefaultRule(
                    "tcgen05_bs_tile_k_default", lambda f: f.is_blockscaled,
                    lambda f, r: _tcgen05_default_tile_k(f, r.get("mma_op")), "arbitrary",
                    lambda f, v, r: (
                        "SM103 Ultra FP4 768-K super-tile (3x256 AB boxes, 4x192 SF chunks, 8x96 MMAs)"
                        if _is_sm103_k96_op(str(r.get("mma_op", f.mma_op)))
                        else f"4 K-blocks per stage ({v} elements = 128 B/row for {f.prog.values[f.mma.a].vtype.dtype.name}; untimed on B200)"
                    ),
                ),
                DefaultRule(
                    "tcgen05_dense_tile_k_measured", lambda f: not f.is_blockscaled, 64, "measured",
                    "tile_k=64 beats tile_k=128 by +10%..+29% across all 6 B200 shapes because k=128 starves ab_stages "
                    "(results/modal/goldens/r25_call_b_b200.json)",
                    evidence_card="b200",
                    evidence_ref="r25_call_b_b200.json: tile_k=64 vs 128 +10%..+29%",
                ),
            ),
        ),
        PlanField(
            "sf_vec",
            applies_to=lambda f: f.is_blockscaled,
            legal=ChoiceSet((16, 32)),
            pinnable=False,
            rules=(DefaultRule("tcgen05_sf_vec", lambda _f: True, lambda f, _r: f.sf_vec, "derived",
                               "elements per scale of the block-scaled operands"),),
        ),
        PlanField(
            "tile_mnk",
            inputs=("mma_op", "tcgen05.cta_group", "tcgen05.mma_tiler_mn", "tcgen05.tile_k"),
            legal=TupleDomain((IntRange(64, 256, 64), IntRange(64, 256, 64), ChoiceSet((64, 128, 256, 768)))),
            extra_check=lambda v, f, r: (
                f"tcgen05.SM103MmaMXF4NVF4Op requires K tile 768 (got {v})"
                if (_is_sm103_k96_op(str(r.get("mma_op", f.mma_op))) and int(v[2]) != 768)
                else (
                    f"tcgen05.SM103MmaMXF4NVF4Op requires M tile == 128 * tcgen05.cta_group "
                    f"(got tile_mnk={tuple(v)} with cta_group={int(r['tcgen05.cta_group'])})"
                    if (
                        _is_sm103_k96_op(str(r.get("mma_op", f.mma_op)))
                        and int(v[0]) != 128 * int(r["tcgen05.cta_group"])
                    )
                    else (
                        f"tcgen05.SM103MmaMXF4NVF4Op requires N tile in (128, 256) (got {tuple(v)})"
                        if (
                            _is_sm103_k96_op(str(r.get("mma_op", f.mma_op)))
                            and int(v[1]) not in (128, 256)
                        )
                        else (
                            f"K tile 768 is only valid for tcgen05.SM103MmaMXF4NVF4Op (got {r.get('mma_op', f.mma_op)})"
                            if ((not _is_sm103_k96_op(str(r.get("mma_op", f.mma_op)))) and int(v[2]) == 768)
                            else None
                        )
                    )
                )
            ),
            rules=(DefaultRule(
                "tcgen05_tile_mnk_derived", lambda _f: True,
                lambda _f, r: (int(r["tcgen05.mma_tiler_mn"][0]), int(r["tcgen05.mma_tiler_mn"][1]), int(r["tcgen05.tile_k"])),
                "derived", "cluster MMA tile (M, N, K)",
            ),),
        ),
        PlanField(
            "tcgen05.acc_stages",
            inputs=("tcgen05.mma_tiler_mn", "tcgen05.ctas_per_sm"),
            legal=IntRange(1, 2),
            rules=(
                DefaultRule(
                    "tcgen05_bs_fp4_256n_acc_stages_measured",
                    lambda f: _is_plain_bs_bf16_gemm(f) and f.mma_op in ("tcgen05.MmaMXF4Op", "tcgen05.MmaMXF4NVF4Op", "tcgen05.SM103MmaMXF4NVF4Op"),
                    lambda _f, r: 1 if (int(r["tcgen05.mma_tiler_mn"][1]) == 256 or int(r.get("tcgen05.ctas_per_sm", 1) or 1) >= 2) else 2,
                    "measured",
                    lambda _f, v, r: (
                        "single-buffered TMEM accumulator (1 * 256 + sfa + sfb <= 512 cols) for 2CTA 256x256 FP4 block-scaled GEMM "
                        "(+11.6% MXFP4, +17.0% NVFP4 at 8192^3; [ev:r27-sm100-promotions]; B200)"
                        if v == 1 else
                        "double-buffered TMEM accumulator (2 * N_tile <= 512 cols) so MMA overlaps next tile with epilogue ([ev:r27-sm100-promotions]; B200)"
                    ),
                    evidence_card="b200",
                    evidence_ref="r27_launch_s1_b200.json: 256x256(acc1) +11.6% MXFP4, +17.0% NVFP4",
                ),
                DefaultRule(
                    "tcgen05_bs_mx8_256n_acc_stages_measured",
                    lambda f: _is_plain_bs_bf16_gemm(f) and f.mma_op == "tcgen05.MmaMXF8F6F4Op",
                    lambda _f, r: 1 if (int(r["tcgen05.mma_tiler_mn"][1]) == 256 or int(r.get("tcgen05.ctas_per_sm", 1) or 1) >= 2) else 2,
                    "measured",
                    "single-buffered TMEM accumulator (1 * 256 + sfa + sfb <= 512 cols) for 2CTA 256x256 MX8 "
                    "(+6.63% interleaved vs 256x128 acc_stages=2, 0.82% spread, 1.7% fewer cycles; results/modal/goldens/r28_launch_l1_b200.json; B200)",
                    evidence_card="b200",
                    evidence_ref="r28_launch_l1_b200.json: MX8 256x256(acc1) +6.63% (0.82% spread)",
                ),
                DefaultRule(
                    "tcgen05_bs_quant_tma_2cta_sm_acc_stages_measured",
                    lambda f: (not _is_plain_bs_bf16_gemm(f)) and has_m_major_bf16_quant_only,
                    lambda _f, r: 1 if int(r.get("tcgen05.ctas_per_sm", 1) or 1) >= 2 else 2,
                    "measured",
                    lambda _f, v, _r: (
                        "single-buffered TMEM accumulator (1 * 128 + sfa + sfb = 136 -> 256 TMEM cols) enabling 2 CTAs/SM "
                        "on quantize-only M-major BF16 epilogue GEMMs (1.512x vs 1-CTA/SM: 0.2568 -> 0.1698 ms "
                        "on mlp_backward at F=3072 T=32768 C=768, 4/4 canonical probes 0 bit diffs; B200)"
                        if v == 1 else
                        "double-buffered TMEM accumulator (2 * N_tile <= 512 cols) for 1-CTA/SM mode (B200)"
                    ),
                    evidence_card="b200",
                    evidence_ref="b200_2cta_quant_tma: mlp_backward 2-CTA/SM 0.1698 vs 0.2568 ms 1-CTA/SM (1.512x, 0 bit diffs)",
                ),
                DefaultRule(
                    "tcgen05_acc_stages_default",
                    lambda f: (not _is_plain_bs_bf16_gemm(f)) and (not has_m_major_bf16_quant_only),
                    lambda f, r: 1 if (int(r.get("tcgen05.ctas_per_sm", 1) or 1) >= 2 or (f.is_blockscaled and int(r["tcgen05.mma_tiler_mn"][1]) == 256)) else 2,
                    "derived",
                    lambda f, v, r: (
                        "single-buffered TMEM accumulator (1 * 256 + sfa + sfb <= 512 cols) for 256-col block-scaled tile"
                        if (v == 1 and f.is_blockscaled and int(r["tcgen05.mma_tiler_mn"][1]) == 256 and int(r.get("tcgen05.ctas_per_sm", 1) or 1) < 2) else (
                            "single-buffered TMEM accumulator (tmem_cols <= 256) for 2-CTA/SM occupancy"
                            if v == 1 else
                            "double-buffered TMEM accumulator (2 * N_tile <= 512 cols) so MMA overlaps next tile with epilogue"
                        )
                    ),
                ),
            ),
        ),
        PlanField(
            "tcgen05.sfa_tmem_cols",
            applies_to=lambda f: f.is_blockscaled,
            inputs=("tcgen05.cta_group", "tcgen05.mma_tiler_mn", "tcgen05.tile_k"),
            legal=IntRange(1, 256),
            rules=(DefaultRule(
                "tcgen05_sfa_cols_derived", lambda _f: True,
                lambda f, r: tcgen05_sf_tmem_cols(
                    int(r["tcgen05.mma_tiler_mn"][0]) // int(r["tcgen05.cta_group"]),
                    int(r["tcgen05.mma_tiler_mn"][1]), int(r["tcgen05.tile_k"]), f.sf_vec,
                )[0],
                "derived", "per-CTA TMEM columns for A scale factors (matches make_tmem_layout_sfa)",
            ),),
        ),
        PlanField(
            "tcgen05.sfb_tmem_cols",
            applies_to=lambda f: f.is_blockscaled,
            inputs=("tcgen05.cta_group", "tcgen05.mma_tiler_mn", "tcgen05.tile_k"),
            legal=IntRange(1, 256),
            rules=(DefaultRule(
                "tcgen05_sfb_cols_derived", lambda _f: True,
                lambda f, r: tcgen05_sf_tmem_cols(
                    int(r["tcgen05.mma_tiler_mn"][0]) // int(r["tcgen05.cta_group"]),
                    int(r["tcgen05.mma_tiler_mn"][1]), int(r["tcgen05.tile_k"]), f.sf_vec,
                )[1],
                "derived", "per-CTA TMEM columns for B scale factors (matches make_tmem_layout_sfb)",
            ),),
        ),
        PlanField(
            "tcgen05.tmem_cols",
            inputs=("tcgen05.acc_stages", "tcgen05.mma_tiler_mn", "tcgen05.sfa_tmem_cols", "tcgen05.sfb_tmem_cols"),
            legal=ChoiceSet((32, 64, 128, 256, 512)),
            rules=(
                DefaultRule(
                    "tcgen05_bs_tmem_cols", lambda f: f.is_blockscaled, _tcgen05_tmem_cols, "derived",
                    lambda _f, _v, r: (
                        f"TMEM columns allocated per CTA (power of 2 covering {int(r['tcgen05.acc_stages'])}*"
                        f"{int(r['tcgen05.mma_tiler_mn'][1])} acc + {int(r['tcgen05.sfa_tmem_cols'])} sfa + "
                        f"{int(r['tcgen05.sfb_tmem_cols'])} sfb = "
                        f"{int(r['tcgen05.acc_stages']) * int(r['tcgen05.mma_tiler_mn'][1]) + int(r['tcgen05.sfa_tmem_cols']) + int(r['tcgen05.sfb_tmem_cols'])} <= 512)"
                    ),
                ),
                DefaultRule(
                    "tcgen05_dense_tmem_cols", lambda f: not f.is_blockscaled, _tcgen05_tmem_cols, "derived",
                    "TMEM columns allocated per CTA (power of 2 covering acc_stages * N_tile <= 512)",
                ),
            ),
        ),
        PlanField(
            "tcgen05.epi_stages",
            inputs=("mma_op", "tcgen05.cta_group", "tcgen05.mma_tiler_mn"),
            legal=IntRange(1, 8),
            rules=(
                DefaultRule(
                    "tcgen05_sm103_epi_stages_derived",
                    lambda f: _is_sm103_k96_op(f.mma_op),
                    lambda f, r: (
                        2
                        if (
                            f.c_out_bytes > 2
                            or (
                                int(r["tcgen05.mma_tiler_mn"][0]) // int(r["tcgen05.cta_group"])
                                + int(r["tcgen05.mma_tiler_mn"][1]) // int(r["tcgen05.cta_group"])
                            ) == 256
                        )
                        else 4
                    ),
                    "derived",
                    lambda f, v, _r: (
                        f"{v}-stage epilogue SMEM staging ({f.c_out_bytes} B/elem) sized for SM103 Ultra FP4 "
                        f"circular AB/SF buffers"
                    ),
                ),
                DefaultRule(
                    "tcgen05_epi_stages_quant_epi_in_derived",
                    lambda f: (not _is_sm103_k96_op(f.mma_op)) and has_single_row_quant_with_epi_in,
                    2,
                    "derived",
                    "2-stage epilogue SMEM staging matching 2-stage TMA quantize & 2-stage TMA epilogue input so ab_stages fits 7",
                ),
                DefaultRule(
                    "tcgen05_epi_stages_derived", lambda f: (not _is_sm103_k96_op(f.mma_op)) and (not has_single_row_quant_with_epi_in),
                    lambda f, _r: 4 if f.c_out_bytes <= 2 else 2, "derived",
                    lambda f, v, _r: f"{v}-stage epilogue SMEM staging ({f.c_out_bytes} B/elem) fitting <= 32 KiB reserve",
                ),
            ),
        ),
        PlanField(
            "tcgen05.use_tma_store",
            legal=BoolDomain() if has_main_store else ChoiceSet((False,)),
            legal_hint="False (no dense store output)" if not has_main_store else None,
            rules=(
                DefaultRule(
                    "tcgen05_use_tma_store_no_dense", lambda _f: not has_main_store, False, "derived",
                    "no dense store output (fused quantize-only epilogue writes codes/scales directly from registers)",
                ),
                DefaultRule(
                    "tcgen05_use_tma_store_measured", lambda _f: has_main_store, True, "measured",
                    "SMEM-staged TMA store beats direct predicated register stores by 2.5x..10x across all 5 B200 shapes "
                    "(results/modal/goldens/r25_call_c_b200.json)",
                    evidence_card="b200",
                    evidence_ref="r25_call_c_b200.json: TMA store vs register store 2.5x..10x",
                ),
            ),
        ),
        PlanField(
            "tcgen05.quant_tma_store",
            applies_to=lambda _f: bool(tma_eligible_quants),
            legal=BoolDomain(),
            omit_when_unpinned=not (has_m_major_bf16_quant_only or has_single_row_quant_tma_store),
            rules=(
                DefaultRule(
                    "tcgen05_quant_tma_store_mlp_bwd_measured",
                    lambda _f: has_m_major_bf16_quant_only,
                    True,
                    "measured",
                    "SMEM-staged 2D TMA S2G store for N-major FP8 quantized outputs + warp-parallel column scales on "
                    "quantize-only M-major BF16 epilogue GEMMs (3.6475x / +264.75% settled on nl_mlp_backward at l6-1800 "
                    "F=3072 T=32768 C=768: 1.705 -> 0.468 ms/call saving 14.85 ms/step; 255->183 regs, 256B->0B stack, "
                    "0 bit diffs across all 6 outputs vs sm_120a on nl_mlp_backward/mlp_backward/mlp_backward_vjp; "
                    "[ev:r33-velocity-fa4-b200]; results/modal/r33_launch_l4a_mlp_bwd_and_stamps_b200.json; B200)",
                    evidence_card="b200",
                    evidence_ref="r33_launch_l4a_mlp_bwd_and_stamps_b200.json: 3.6475x settled speedup & 0 B stack (0 bit diffs)",
                ),
                DefaultRule(
                    "tcgen05_quant_tma_store_row_bf16_measured",
                    lambda _f: (not has_m_major_bf16_quant_only) and has_single_row_quant_tma_store,
                    True,
                    "measured",
                    "SMEM-staged 2D TMA S2G store fused with dense BF16 TMA store + single-barrier epilogue on "
                    "single-row-quant BF16 GEMMs (1.1759x standalone: 0.1190 -> 0.1012 ms/call, -0.584 ms/step live "
                    "at 989,279 tok/s, 4/4 canonical probes 0 bit diffs, 63 regs, 0 B stack, 0 AB stages lost; B200)",
                    evidence_card="b200",
                    evidence_ref="b200_up_tmaq: nl_up_projection 1.1759x (0.1190 -> 0.1012 ms/call, -0.584 ms/step live, 0 bit diffs)",
                ),
                DefaultRule(
                    "tcgen05_quant_tma_store_default", lambda _f: True, False, "derived",
                    "SMEM-staged 2D TMA S2G store for N-major FP8 quantized outputs + warp-parallel column scales (opt-in)",
                ),
            ),
        ),
        PlanField(
            "tcgen05.smem_cap",
            legal=IntRange(65536, 262144),
            omit_when_unpinned=True,
            rules=(DefaultRule(
                "tcgen05_smem_cap_default", lambda _f: True, lambda f, _r: f.tgt.smem_capacity,
                "derived", "per-CTA SMEM cap for AB stage sizing",
            ),),
        ),
        PlanField(
            "tcgen05.ab_stages",
            inputs=("mma_op", "tcgen05.cta_group", "tcgen05.mma_tiler_mn", "tcgen05.tile_k", "tcgen05.epi_stages", "tcgen05.use_tma_store", "tcgen05.quant_tma_store", "tcgen05.smem_cap", "tcgen05.ctas_per_sm") + all_2d_epi_load_fields,
            legal=ChoiceSet((3, 6)) if is_sm103_k96 else IntRange(1, 9),
            rules=(
                DefaultRule(
                    "tcgen05_sm103_ab_stages_derived",
                    lambda f: _is_sm103_k96_op(f.mma_op),
                    _sm103_default_ab_stages,
                    "derived",
                    lambda f, v, r: (
                        f"SM103 circular AB 256-K boxes ({v} boxes = {v // 3} x 3-box half-ring(s), "
                        f"{_tcgen05_stage_bytes_cta(f, r) // 1024} KiB/box in {int(r['tcgen05.smem_cap'])} B SMEM)"
                    ),
                ),
                # Update §5.1: reproduce today's 36 KiB / 4 KiB epi_reserve on existing builds so 0 records move;
                # add 30 KiB per active float32 TMA epilogue input (2-stage 128x32x4B = 32 KiB) so block-scaled
                # FP32-acc GEMMs stay within SM100 227 KiB SMEM.
                DefaultRule(
                    "tcgen05_bs_ab_stages_derived", lambda f: f.is_blockscaled and not _is_sm103_k96_op(f.mma_op),
                    lambda f, r: max(2, min(
                        7 if r["tcgen05.use_tma_store"] else 9,
                        (
                            (
                                int(r["tcgen05.smem_cap"]) // int(r.get("tcgen05.ctas_per_sm", 1) or 1)
                                - (_tcgen05_col_tmp_bytes(r) if int(r.get("tcgen05.ctas_per_sm", 1) or 1) >= 2 else 0)
                            )
                            - _tcgen05_epi_reserve(r)
                        )
                        // max(1, _tcgen05_stage_bytes_cta(f, r)),
                    )),
                    "derived",
                    lambda f, _v, r: (
                        f"maximum SMEM-fitting A/B/SFA/SFB pipeline stages "
                        f"({_tcgen05_stage_bytes_cta(f, r) // 1024} KiB/stage in {int(r['tcgen05.smem_cap']) // int(r.get('tcgen05.ctas_per_sm', 1) or 1)} B SMEM"
                        f"{' per CTA (2 CTAs/SM)' if int(r.get('tcgen05.ctas_per_sm', 1) or 1) >= 2 else ''})"
                    ),
                ),
                DefaultRule(
                    "tcgen05_dense_ab_stages_measured", lambda f: not f.is_blockscaled,
                    lambda f, r: max(2, min(
                        7 if r["tcgen05.use_tma_store"] else 9,
                        (int(r["tcgen05.smem_cap"]) // int(r.get("tcgen05.ctas_per_sm", 1) or 1) - _tcgen05_epi_reserve(r))
                        // max(1, _tcgen05_stage_bytes_cta(f, r)),
                    )),
                    "measured",
                    lambda f, _v, r: (
                        f"maximum SMEM-fitting A/B pipeline stages ({_tcgen05_stage_bytes_cta(f, r) // 1024} KiB/stage in "
                        f"{int(r['tcgen05.smem_cap'])} B SMEM); max stages beats reduced ab4 by +29%..+50% across all 6 B200 shapes "
                        "(results/modal/goldens/r25_call_b_b200.json)"
                    ),
                    evidence_card="b200",
                    evidence_ref="r25_call_b_b200.json: max ab_stages vs ab4 +29%..+50%",
                ),
            ),
        ),
        PlanField(
            "tcgen05.sf_stages",
            applies_to=lambda f: _is_sm103_k96_op(f.mma_op),
            inputs=("tcgen05.cta_group", "tcgen05.mma_tiler_mn", "tcgen05.ab_stages", "tcgen05.epi_stages", "tcgen05.use_tma_store", "tcgen05.quant_tma_store", "tcgen05.smem_cap", "tcgen05.ctas_per_sm") + all_2d_epi_load_fields,
            legal=IntRange(2, 4),
            rules=(
                DefaultRule(
                    "tcgen05_sm103_sf_stages_derived",
                    lambda f: _is_sm103_k96_op(f.mma_op),
                    _sm103_default_sf_stages,
                    "derived",
                    lambda f, v, r: (
                        f"SM103 independent 192-K SF pipeline stages ({v} stages, total SMEM "
                        f"{_tcgen05_sm103_smem_used(f, r, int(r['tcgen05.ab_stages']), v)} B <= "
                        f"{min(int(r['tcgen05.smem_cap']), int(f.tgt.smem_capacity))} B)"
                    ),
                ),
            ),
        ),
        PlanField(
            "tcgen05.epi_elect",
            legal=BoolDomain(),
            rules=(
                DefaultRule(
                    "tcgen05_dense_epi_elect_r25", lambda f: not f.is_blockscaled, True, "arbitrary",
                    "kept because the 23 dense BF16 records were verified with it; "
                    "not shown to be faster (within ±0.7% noise, unsettled)",
                ),
                DefaultRule(
                    "tcgen05_bs_epi_elect_off", lambda f: f.is_blockscaled, False, "arbitrary",
                    "off because timing gain is unproven (within ±0.7% noise); verified on B200 for block-scaled",
                ),
            ),
        ),
        PlanField(
            "tcgen05.epi_1bar",
            legal=BoolDomain(),
            rules=(
                DefaultRule(
                    "tcgen05_dense_epi_1bar_r25", lambda f: not f.is_blockscaled, True, "arbitrary",
                    "kept because the 23 dense BF16 records were verified with it; "
                    "not shown to be faster (within ±0.7% noise, unsettled)",
                ),
                DefaultRule(
                    "tcgen05_bs_row_quant_epi_1bar_measured",
                    lambda f: f.is_blockscaled and has_single_row_quant_tma_store,
                    True,
                    "measured",
                    "pipelined single-barrier epilogue paired with fused dense+quant 2D TMA S2G store on "
                    "single-row-quant BF16 GEMMs (1.1759x standalone: 0.1190 -> 0.1012 ms/call, -0.584 ms/step live, "
                    "4/4 canonical probes 0 bit diffs, 63 regs, 0 B stack; B200)",
                    evidence_card="b200",
                    evidence_ref="b200_up_tmaq: nl_up_projection 1.1759x (0.1190 -> 0.1012 ms/call, -0.584 ms/step live, 0 bit diffs)",
                ),
                DefaultRule(
                    "tcgen05_bs_epi_1bar_off",
                    lambda f: f.is_blockscaled and not has_single_row_quant_tma_store,
                    False, "arbitrary",
                    "off because timing gain is unproven (within ±0.7% noise); verified on B200 for block-scaled",
                ),
            ),
        ),
        PlanField(
            "tcgen05.early_acc_release",
            inputs=("tcgen05.ctas_per_sm",),
            legal=BoolDomain(),
            rules=(
                DefaultRule(
                    "tcgen05_dense_early_acc_r25", lambda f: not f.is_blockscaled, True, "arbitrary",
                    "kept because the 23 dense BF16 records were verified with it; "
                    "not shown to be faster (within ±0.7% noise, unsettled)",
                ),
                DefaultRule(
                    "tcgen05_bs_compact_quant_early_acc", lambda f: f.is_blockscaled and has_compact_quant, True, "derived",
                    "release TMEM accumulator immediately after final tmem_load on heavy compact-pair SwiGLU+MX8 epilogue",
                ),
                DefaultRule(
                    "tcgen05_bs_quant_tma_2cta_sm_early_acc_measured",
                    lambda f: f.is_blockscaled and (not has_compact_quant) and has_m_major_bf16_quant_only,
                    lambda _f, r: int(r.get("tcgen05.ctas_per_sm", 1) or 1) >= 2,
                    "measured",
                    lambda _f, v, _r: (
                        "release single-buffered TMEM accumulator immediately after final tmem_load in 2-CTA/SM mode "
                        "so next tile MMA overlaps with final subtile quantize (1.512x vs 1-CTA/SM: "
                        "0.2568 -> 0.1698 ms on mlp_backward, 4/4 canonical probes 0 bit diffs; B200)"
                        if v else
                        "off in 1-CTA/SM mode (double-buffered TMEM accumulator; B200)"
                    ),
                    evidence_card="b200",
                    evidence_ref="b200_2cta_quant_tma: mlp_backward 2-CTA/SM 0.1698 vs 0.2568 ms 1-CTA/SM (1.512x, 0 bit diffs)",
                ),
                DefaultRule(
                    "tcgen05_bs_early_acc_off",
                    lambda f: f.is_blockscaled and (not has_compact_quant) and (not has_m_major_bf16_quant_only),
                    False, "arbitrary",
                    "off because timing gain is unproven (within ±0.7% noise); verified on B200 for block-scaled",
                ),
            ),
        ),
        PlanField(
            "tcgen05.split_ab",
            inputs=("mma_op",),
            legal=ChoiceSet((False,)) if is_sm103_k96 else BoolDomain(),
            extra_check=lambda v, f, r: (
                "tcgen05.SM103MmaMXF4NVF4Op requires tcgen05.split_ab=False"
                if (_is_sm103_k96_op(str(r.get("mma_op", f.mma_op))) and bool(v))
                else None
            ),
            omit_when_unpinned=True,
            rules=(DefaultRule("tcgen05_split_ab_default", lambda _f: True, False, "derived",
                               "separate A and B TMA loader warps/channels"),),
        ),
        PlanField(
            "tcgen05.tile_schedule",
            legal=ChoiceSet(("static", "clc")),
            omit_when_unpinned=True,
            rules=(DefaultRule("tcgen05_tile_sched_default", lambda _f: True, "static", "derived",
                               "tcgen05 tile scheduler ('static' or 'clc')"),),
        ),
        PlanField(
            "tcgen05.regs_epi",
            legal=AnyOf((ChoiceSet((0,)), IntRange(24, 256, 8))),
            omit_when_unpinned=True,
            rules=(DefaultRule("tcgen05_regs_epi_default", lambda _f: True, 0, "derived",
                               "explicit per-role setmaxnreg budget (tcgen05.regs_epi)"),),
        ),
        PlanField(
            "tcgen05.regs_mma",
            legal=AnyOf((ChoiceSet((0,)), IntRange(24, 256, 8))),
            omit_when_unpinned=True,
            rules=(DefaultRule("tcgen05_regs_mma_default", lambda _f: True, 0, "derived",
                               "explicit per-role setmaxnreg budget (tcgen05.regs_mma)"),),
        ),
        PlanField(
            "tcgen05.regs_load",
            legal=AnyOf((ChoiceSet((0,)), IntRange(24, 256, 8))),
            omit_when_unpinned=True,
            rules=(DefaultRule("tcgen05_regs_load_default", lambda _f: True, 0, "derived",
                               "explicit per-role setmaxnreg budget (tcgen05.regs_load)"),),
        ),
        PlanField(
            "threads",
            inputs=("tcgen05.split_ab", "tcgen05.tile_schedule"),
            legal=IntRange(192, 512, 32),
            pinnable=False,
            rules=(DefaultRule(
                "tcgen05_threads_from_roles", lambda _f: True,
                lambda _f, r: (6 + (1 if r.get("tcgen05.split_ab") else 0) + (1 if r.get("tcgen05.tile_schedule") == "clc" else 0)) * 32,
                "derived",
                lambda _f, v, r: (
                    "6 warps: 4 epilogue (128 threads) + 1 MMA/TMEM + 1 TMA loader" if v == 192 else
                    f"{v // 32} warps (4 epilogue + 1 MMA/TMEM + {2 if r.get('tcgen05.split_ab') else 1} TMA loader"
                    f"{' + 1 CLC scheduler' if r.get('tcgen05.tile_schedule') == 'clc' else ''})"
                ),
            ),),
        ),
        PlanField(
            "tcgen05.ctas_per_sm",
            inputs=("tcgen05.cta_group", "tcgen05.mma_tiler_mn") + (("tcgen05.quant_tma_store",) if tma_eligible_quants else ()),
            legal=ChoiceSet((1, 2)),
            omit_when_unpinned=not has_m_major_bf16_quant_only,
            rules=(
                DefaultRule(
                    "tcgen05_ctas_per_sm_quant_tma_measured",
                    lambda _f: has_m_major_bf16_quant_only,
                    lambda _f, r: (
                        2
                        if (
                            r.get("tcgen05.quant_tma_store")
                            and int(r["tcgen05.cta_group"]) == 2
                            and int(r["tcgen05.mma_tiler_mn"][1]) == 128
                        )
                        else 1
                    ),
                    "measured",
                    lambda _f, v, _r: (
                        "2 CTAs/SM occupancy (tmem_cols=256, smem=98.5 KiB <= 113.5 KiB, regs<=102, 256 epilogue threads/SM) "
                        "for epilogue-bound quantize-only M-major BF16 GEMMs (1.512x vs 1-CTA/SM, 1.668x vs prior baseline: "
                        "0.2832 -> 0.1698 ms/call on mlp_backward at "
                        "F=3072 T=32768 C=768, 4/4 canonical probes 0 bit diffs; B200)"
                        if v == 2 else
                        "1 CTA/SM occupancy when quant_tma_store is disabled or tile/cluster does not match 2CTA N=128 (B200)"
                    ),
                    evidence_card="b200",
                    evidence_ref="b200_2cta_quant_tma: mlp_backward 2-CTA/SM 0.1698 vs 0.2568 ms 1-CTA/SM (1.512x, 0 bit diffs)",
                ),
                DefaultRule(
                    "tcgen05_ctas_per_sm_default",
                    lambda _f: not has_m_major_bf16_quant_only,
                    1,
                    "derived",
                    "target resident CTAs per SM for persistent cluster grid sizing (pin 2 when TMEM <= 256 and SMEM <= cap/2)",
                ),
            ),
        ),
        PlanField(
            "max_active_clusters",
            legal=AnyOf((ChoiceSet(("launch",)), IntRange(1, 256))),
            rules=(DefaultRule("tcgen05_max_clusters_launch", lambda _f: True, "launch", "derived",
                               "persistent cluster cap passed at launch (never compiled in)"),),
        ),
        PlanField(
            "tcgen05.raster",
            inputs=("tcgen05.mma_tiler_mn",),
            legal=ChoiceSet(("N", "M")),
            omit_when_unpinned=True,
            rules=(DefaultRule(
                "tcgen05_raster_from_model", lambda _f: True,
                lambda f, r: _tcgen05_fast_axis(f, r["tcgen05.mma_tiler_mn"]),
                "derived", "explicit tcgen05 raster fast axis ('N' or 'M')",
            ),),
        ),
        PlanField(
            "tcgen05.l2_group_size",
            legal=AnyOf((ChoiceSet(("auto",)), IntRange(1, 32))),
            rules=(
                DefaultRule(
                    "tcgen05_dense_l2_group_r25", lambda f: not f.is_blockscaled, 4, "arbitrary",
                    "value (4) kept because the 23 dense BF16 records were verified with it; "
                    "not shown to be faster (unsettled; pending steady-state A/B timing)",
                ),
                DefaultRule(
                    "tcgen05_bs_l2_group_auto", lambda f: f.is_blockscaled, "auto", "arbitrary",
                    "in-kernel 64-bit l2_group_auto_expr (1 when reuse_bytes <= L2, else 4); arbitrary until confirmed",
                ),
            ),
        ),
        PlanField(
            "tcgen05.l2_bytes",
            applies_to=lambda _f: True,
            inputs=("tcgen05.l2_group_size",),
            legal=AnyOf((ChoiceSet((None,)), Unbounded("pos_int"))),
            pinnable=False,
            rules=(DefaultRule(
                "tcgen05_l2_bytes_from_card", lambda _f: True,
                lambda f, r: f.card_l2 if r["tcgen05.l2_group_size"] == "auto" else None,
                "derived",
                lambda f, _v, _r: f"card-table L2 capacity ({f.card_l2} B for {f.card_name}) used by in-kernel 64-bit l2_group_auto_expr",
            ),),
        ),
        PlanField(
            "tcgen05.fallback_cluster_shape_mn",
            inputs=("tcgen05.cluster_shape_mn", "tcgen05.cta_group"),
            omit_when_unpinned=True,
            legal=AnyOf((ChoiceSet((None,)), ChoiceSet(((1, 1), (2, 1), (1, 2), (2, 2), (2, 4), (4, 2))))),
            legal_hint="pin tcgen05.fallback_cluster_shape_mn to a smaller cluster dividing preferred cluster (e.g. (2, 1) or (1, 1))",
            extra_check=lambda v, _f, r: (
                None if v is None else (
                    f"tcgen05.fallback_cluster_shape_mn {v} must divide preferred cluster {r['tcgen05.cluster_shape_mn']}"
                    if (
                        int(r["tcgen05.cluster_shape_mn"][0]) % int(v[0]) != 0
                        or int(r["tcgen05.cluster_shape_mn"][1]) % int(v[1]) != 0
                        or int(v[0]) > int(r["tcgen05.cluster_shape_mn"][0])
                        or int(v[1]) > int(r["tcgen05.cluster_shape_mn"][1])
                    ) else (
                        f"tcgen05.fallback_cluster_shape_mn[0]={v[0]} must be divisible by tcgen05.cta_group={r['tcgen05.cta_group']}"
                        if int(v[0]) % int(r["tcgen05.cta_group"]) != 0 else (
                            f"tcgen05.fallback_cluster_shape_mn={v} cannot differ from multicast cluster "
                            f"{r['tcgen05.cluster_shape_mn']} (cta_group={r['tcgen05.cta_group']}, "
                            f"mcast_m={int(r['tcgen05.cluster_shape_mn'][0]) // int(r['tcgen05.cta_group'])}, "
                            f"mcast_n={int(r['tcgen05.cluster_shape_mn'][1])}): kernel bakes preferred cluster mcast mask and tile coords"
                            if (
                                tuple(int(x) for x in v) != tuple(int(x) for x in r["tcgen05.cluster_shape_mn"])
                                and (
                                    (int(r["tcgen05.cluster_shape_mn"][0]) // int(r["tcgen05.cta_group"])) > 1
                                    or int(r["tcgen05.cluster_shape_mn"][1]) > 1
                                )
                            ) else None
                        )
                    )
                )
            ),
            rules=(DefaultRule(
                "tcgen05_fallback_cluster_none", lambda _f: True, None, "derived",
                "optional preferred/fallback cluster shape resolved via cute.experimental.resolve_fallback_cluster_shape",
            ),),
        ),
        PlanField(
            "tcgen05.tma_cache_policy",
            omit_when_unpinned=True,
            legal=ChoiceSet((None, "evict_first", "evict_last")),
            legal_hint="pin tcgen05.tma_cache_policy to 'evict_first' or 'evict_last'",
            rules=(DefaultRule(
                "tcgen05_tma_cache_policy_none", lambda _f: True, None, "derived",
                "optional L2 TMA eviction hint (cpasync.CacheEvictionPriority_) passed to A/B TMA loads",
            ),),
        ),
        PlanField(
            "tcgen05.tma_prefetch",
            omit_when_unpinned=True,
            legal=BoolDomain(),
            legal_hint="pin tcgen05.tma_prefetch to True/False",
            rules=(DefaultRule(
                "tcgen05_tma_prefetch_default", lambda _f: True, False, "derived",
                "optional lookahead cute.prefetch on A/B TMA tiles inside the producer K-loop",
            ),),
        ),
        PlanField(
            "tile_order",
            inputs=("tcgen05.raster",),
            legal=TupleDomain((ChoiceSet(("raster",)), ChoiceSet(("N", "M")))),
            pinnable=False,
            rules=(DefaultRule(
                "tcgen05_tile_order_derived", lambda _f: True,
                lambda _f, r: ("raster", str(r["tcgen05.raster"])),
                "derived", lambda _f, v, _r: f"traffic-model raster order ({v[1]}-fast)",
            ),),
        ),
        PlanField(
            "tile_schedule",
            legal=ChoiceSet(("static",)),
            pinnable=False,
            rules=(DefaultRule("tcgen05_static_sched", lambda _f: True, "static", "derived",
                               "Sleek-native persistent cluster raster loop"),),
        ),
        PlanField(
            "recipe.release_fence",
            legal=BoolDomain(),
            rules=(DefaultRule("tcgen05_release_fence", lambda _f: True, True, "derived",
                               "fence.proxy.async.shared::cta before epilogue TMA store (False = unfenced control)"),),
        ),
    ])

    from ..graph.nodes import QuantiseOp, ReduceOp, TapOp
    has_quant_sink = any(isinstance(op, QuantiseOp) and op.is_gemm_sink for op in facts.prog.ops)
    has_tap = any(isinstance(op, TapOp) for op in facts.prog.ops)
    blockreds = [op for op in facts.prog.ops if isinstance(op, ReduceOp) and op.kind == "block"]
    blk_run = 16 if facts.is_blockscaled else 8
    is_batched = (len(facts.prog.values[facts.mma.a].vtype.shape) == 3)
    a_major_k = (facts.prog.values[facts.mma.a].vtype.major == "K")
    b_major_k = (facts.prog.values[facts.mma.b].vtype.major == "K")
    all_2d_epi = {
        _en for _vid, _rt, _ex, _w in facts.epilogues
        for _en, _eg in _ex.items()
        if _eg.role != "scalar_in" and len(_eg.vtype.shape) == 2 and not _eg.pair_mode
    }
    all_1d_epi = {
        _en for _vid, _rt, _ex, _w in facts.epilogues
        for _en, _eg in _ex.items()
        if _eg.role != "scalar_in" and len(_eg.vtype.shape) == 1
    }
    seen_epi_loads: set[str] = set()
    for i, (_vid, root, extra, _w) in enumerate(facts.epilogues):
        if _expr.contractions(root):
            fields.append(PlanField(
                f"epilogue.{i}.contract",
                legal=ChoiceSet(tuple(_expr.CONTRACT)),
                rules=(DefaultRule(
                    "tcgen05_epi_contract_left", lambda _f: True, "left", "derived",
                    "FMA contraction rule matching SM120 epilogue arithmetic",
                ),),
            ))
        for en, eg in extra.items():
            if eg.role != "scalar_in" and len(eg.vtype.shape) == 2 and not eg.pair_mode and en not in seen_epi_loads:
                seen_epi_loads.add(en)
                _single_plain_tma = (
                    has_main_store
                    and not has_quant_sink
                    and not has_tap
                    and len(facts.epilogues) == 1
                    and sum(1 for _eg in extra.values() if _eg.role != "scalar_in") == 1
                    and eg.vtype.dtype.name in ("bfloat16", "float32")
                    and eg.vtype.major == "N"
                )
                _single_2d_with_1d_tma = (
                    has_main_store
                    and not has_tap
                    and len(all_2d_epi) == 1
                    and bool(all_1d_epi)
                    and eg.vtype.dtype.name in ("bfloat16", "float32")
                    and eg.vtype.major == "N"
                )
                _dual_2d_bf16_with_1d_tma = (
                    has_main_store
                    and not has_tap
                    and not facts.is_blockscaled
                    and len(all_2d_epi) == 2
                    and bool(all_1d_epi)
                    and eg.vtype.dtype.name == "bfloat16"
                    and eg.vtype.major == "N"
                )
                _quant_only_m_major_tma = (
                    (not has_main_store)
                    and bool(tma_eligible_quants)
                    and not has_tap
                    and len(all_2d_epi) == 1
                    and eg.vtype.dtype.name == "bfloat16"
                    and eg.vtype.major == "M"
                )
                _use_tma_epi_default = _single_plain_tma or _single_2d_with_1d_tma or _dual_2d_bf16_with_1d_tma
                if _quant_only_m_major_tma:
                    fields.append(PlanField(
                        f"tcgen05.values.{en}.load",
                        legal=ChoiceSet(("scalar", "tma")),
                        rules=(DefaultRule(
                            f"tcgen05_epi_load_{en}_tma_quant_m_major_measured", lambda _f: True, "tma", "measured",
                            "SMEM-staged CTA-local TMA G2S load for M-major BF16 epilogue input on quantize-only GEMMs "
                            "(paired with tcgen05.quant_tma_store: 3.6475x / +264.75% settled on nl_mlp_backward at l6-1800, "
                            "128->0 scalar ld.global.b16, 0 B stack, 0 bit diffs vs sm_120a; "
                            "[ev:r33-velocity-fa4-b200]; results/modal/r33_launch_l4a_mlp_bwd_and_stamps_b200.json; B200)",
                            evidence_card="b200",
                            evidence_ref="r33_launch_l4a_mlp_bwd_and_stamps_b200.json: 3.6475x settled speedup (0 bit diffs)",
                        ),),
                    ))
                elif _use_tma_epi_default:
                    fields.append(PlanField(
                        f"tcgen05.values.{en}.load",
                        legal=ChoiceSet(("scalar", "tma")),
                        rules=(DefaultRule(
                            f"tcgen05_epi_load_{en}_tma_measured", lambda _f: True, "tma", "measured",
                            "SMEM-staged CTA-local TMA G2S epilogue input load on single-input N-major BF16/FP32 GEMMs "
                            "(+49.7% down_projection, +40.8% attn_out_projection, +19.4% gemm_add_bf16_rr, +22.6% bf16_gemm_f32_acc, "
                            "+25.8% bf16_compare_code, +53.0% batched_bf16_affine, +57.0% batched_bf16_beta, +107.6% batched_mx_affine; "
                            "0 bit diffs vs sm_120a; [ev:r30-sm100-promotions]; results/modal/goldens/r30_launch_l1_b200.json; B200)",
                            evidence_card="b200",
                            evidence_ref="r30_launch_l1_b200.json & r29_launch_l1b_g1_b200.json: +19.4%..+107.6% TMA epilogue loads (0 bit diffs)",
                        ),),
                    ))
                else:
                    fields.append(PlanField(
                        f"tcgen05.values.{en}.load",
                        legal=ChoiceSet(("scalar", "tma")),
                        omit_when_unpinned=True,
                        rules=(DefaultRule(
                            f"tcgen05_epi_load_{en}_scalar", lambda _f: True, "scalar", "derived",
                            "direct predicated global epilogue input load (pin 'tma' for SMEM-staged TMA G2S load)",
                        ),),
                    ))

    for b in blockreds:
        o = b.out
        fields.append(PlanField(
            f"sink.{o}.order",
            legal=Unbounded("tuple"),
            pinnable=False,
            rules=(DefaultRule(
                f"tcgen05_blk_order_{o}", lambda _f: True, ("warp_runs", 2, blk_run), "derived",
                f"per-thread register replay of SM120 warp_runs(2, {blk_run}) reduction order (bit-identical to sm_120a)",
            ),),
        ))

    fields.append(PlanField(
        "extents",
        inputs=("mma_op", "split_k") if is_split_k else ("mma_op",),
        legal=Unbounded("tuple"),
        pinnable=False,
        rules=(DefaultRule("tcgen05_tma_extents", lambda _f: True, lambda f, r: _tcgen05_extents(f, r.get("split_k"), r.get("mma_op")), "derived",
                           "TMA alignment rules for tcgen05 operands and output"),),
    ))

    if facts.prog.symmetric:
        fields.append(PlanField(
            "symmetric_contract",
            legal=ChoiceSet((True,)),
            pinnable=False,
            rules=(DefaultRule(
                "tcgen05_symmetric_contract", lambda _f: True, True, "derived",
                "program symmetric=True contract: caller guarantees M = N and symmetric inputs; tcgen05 computes full tiles",
            ),),
        ))

    fields.append(PlanField(
        "pdl",
        legal=BoolDomain(),
        omit_when_unpinned=True,
        rules=(DefaultRule(
            "tcgen05_pdl_default", lambda _f: True, False, "derived",
            "Blackwell Programmatic Dependent Launch (use_pdl=True, griddepcontrol_wait before role global reads, "
            "griddepcontrol_launch_dependents after exit sync)",
        ),),
    ))

    fields.append(PlanField(
        "partial_tiles",
        legal=BoolDomain(),
        omit_when_unpinned=True,
        rules=(DefaultRule(
            "tcgen05_partial_tiles_default", lambda _f: True, False, "derived",
            "partial M/N/K edge tiles on tcgen05 GEMMs (hardware TMA G2S zero-padding and S2G clipping, "
            "plus predicated scalar epilogue loads/stores, subject only to 16-byte TMA alignment)",
        ),),
    ))

    def _tcgen05_tmem_cols_check(f: GemmFacts, res: dict[str, Any]) -> str | None:
        acc_stages = int(res["tcgen05.acc_stages"])
        n_tile = int(res["tcgen05.mma_tiler_mn"][1])
        tmem_max = f.tgt.tmem_cols if f.tgt.tmem_cols > 0 else 512
        if f.is_blockscaled:
            needed = acc_stages * n_tile + int(res["tcgen05.sfa_tmem_cols"]) + int(res["tcgen05.sfb_tmem_cols"])
        else:
            needed = acc_stages * n_tile
        if needed > tmem_max:
            return (
                f"[tcgen05_tmem_cols_limit] TMEM columns {needed} > {tmem_max} "
                f"(excess +{needed - tmem_max} TMEM columns)"
            )
        alloc = int(res["tcgen05.tmem_cols"])
        if needed > alloc:
            return (
                f"[tcgen05_tmem_cols_limit] TMEM columns {needed} > allocated {alloc} "
                f"(excess +{needed - alloc} TMEM columns)"
            )
        if alloc > tmem_max:
            return (
                f"[tcgen05_tmem_cols_limit] TMEM columns {alloc} > {tmem_max} "
                f"(excess +{alloc - tmem_max} TMEM columns)"
            )
        return None

    def _tcgen05_smem_check(f: GemmFacts, res: dict[str, Any]) -> str | None:
        hw_cap = int(f.tgt.smem_capacity)
        req_cap = int(res.get("tcgen05.smem_cap", hw_cap))
        if req_cap > hw_cap:
            return (
                f"[tcgen05_smem_limit] tcgen05.smem_cap {req_cap} B exceeds target {hw_cap} B "
                f"(excess +{req_cap - hw_cap} bytes)"
            )
        cap = min(req_cap, hw_cap)
        ab_stages = int(res["tcgen05.ab_stages"])
        if _is_sm103_k96_op(str(res.get("mma_op", f.mma_op))):
            sf_stages = int(res.get("tcgen05.sf_stages", 3))
            used = _tcgen05_sm103_smem_used(f, res, ab_stages, sf_stages)
        else:
            epi_reserve = _tcgen05_epi_reserve(res)
            stage_b = _tcgen05_stage_bytes_cta(f, res)
            used = ab_stages * stage_b + epi_reserve
        if used > cap:
            return (
                f"[tcgen05_smem_limit] shared memory {used} B exceeds {cap} B "
                f"(excess +{used - cap} bytes)"
            )
        return None

    def _tcgen05_ab_stages_check(f: GemmFacts, res: dict[str, Any]) -> str | None:
        hw_cap = int(f.tgt.smem_capacity)
        cap = min(int(res.get("tcgen05.smem_cap", hw_cap)), hw_cap)
        ab_stages = int(res["tcgen05.ab_stages"])
        if _is_sm103_k96_op(str(res.get("mma_op", f.mma_op))):
            if ab_stages not in (3, 6):
                return f"[tcgen05_ab_stages_limit] SM103 ab_stages must be 3 or 6 (got {ab_stages})"
            sf_stages = int(res.get("tcgen05.sf_stages", 3))
            used = _tcgen05_sm103_smem_used(f, res, ab_stages, sf_stages)
            if used > cap:
                return (
                    f"[tcgen05_ab_stages_limit] SM103 ab_stages={ab_stages}, sf_stages={sf_stages} "
                    f"uses {used} B > {cap} B"
                )
            return None
        epi_reserve = _tcgen05_epi_reserve(res)
        stage_b = _tcgen05_stage_bytes_cta(f, res)
        max_cap = 7 if res["tcgen05.use_tma_store"] else 9
        max_st = min(max_cap, max(1, (cap - epi_reserve) // max(1, stage_b)))
        if ab_stages < 1:
            return f"[tcgen05_ab_stages_limit] ab_stages={ab_stages} < 1"
        if ab_stages > max_st:
            return (
                f"[tcgen05_ab_stages_limit] ab_stages={ab_stages} exceeds max {max_st} "
                f"(excess +{ab_stages - max_st} stages)"
            )
        return None

    def _tcgen05_blockred_tile_check(f: GemmFacts, res: dict[str, Any]) -> str | None:
        if not blockreds and not f.pre_items:
            return None
        n_tile = int(res["tcgen05.mma_tiler_mn"][1])
        for b in blockreds:
            per = int(f.prog.values[b.out].vtype.vec)
            if per < 32 or per % 32 != 0 or n_tile % per != 0:
                return (
                    f"[tcgen05_blockred_tile] block reduction {b.out!r} width {per} must be a multiple of 32 "
                    f"dividing tile N={n_tile}"
                )
        for p_item in f.pre_items:
            per = int(p_item["per"])
            if per < 32 or per % 32 != 0 or n_tile % per != 0:
                return (
                    f"[tcgen05_blockred_tile] prepass block_rstd width {per} must be a multiple of 32 "
                    f"dividing tile N={n_tile}"
                )
        return None

    def _tcgen05_cluster_shape_check(f: GemmFacts, res: dict[str, Any]) -> str | None:
        cg = int(res["tcgen05.cta_group"])
        cm, cn = tuple(int(x) for x in res["tcgen05.cluster_shape_mn"])
        if _is_sm103_k96_op(str(res.get("mma_op", f.mma_op))) and (cm, cn) != (cg, 1):
            return (
                f"[tcgen05_cluster_shape_compat] tcgen05.SM103MmaMXF4NVF4Op requires "
                f"cluster_shape_mn=({cg}, 1) for cta_group={cg} (got ({cm}, {cn}))"
            )
        if cm < cg or (cm % cg) != 0:
            return (
                f"[tcgen05_cluster_shape_compat] cluster_shape_mn=({cm}, {cn}) incompatible with "
                f"cta_group={cg} (cluster M={cm} must be a positive multiple of cta_group={cg})"
            )
        if cm * cn > 16:
            return (
                f"[tcgen05_cluster_shape_compat] cluster_shape_mn=({cm}, {cn}) has {cm * cn} CTAs > 16 hardware cluster limit"
            )
        return None

    def _tcgen05_ctas_per_sm_check(f: GemmFacts, res: dict[str, Any]) -> str | None:
        cps = int(res.get("tcgen05.ctas_per_sm", 1) or 1)
        if cps <= 1:
            return None
        tmem_max = f.tgt.tmem_cols if f.tgt.tmem_cols > 0 else 512
        alloc = int(res["tcgen05.tmem_cols"])
        if alloc * cps > tmem_max:
            return (
                f"[tcgen05_ctas_per_sm_limit] {cps} CTAs/SM requires {alloc * cps} TMEM cols > {tmem_max} "
                f"(reduce tcgen05.acc_stages or tile N so tcgen05.tmem_cols <= {tmem_max // cps})"
            )
        hw_cap = int(f.tgt.smem_capacity)
        cap = min(int(res.get("tcgen05.smem_cap", hw_cap)), hw_cap)
        if _is_sm103_k96_op(str(res.get("mma_op", f.mma_op))):
            used = _tcgen05_sm103_smem_used(
                f, res, int(res["tcgen05.ab_stages"]), int(res.get("tcgen05.sf_stages", 3)),
            )
        else:
            used = int(res["tcgen05.ab_stages"]) * _tcgen05_stage_bytes_cta(f, res) + _tcgen05_epi_reserve(res) + _tcgen05_col_tmp_bytes(res)
        if used * cps > cap:
            return (
                f"[tcgen05_ctas_per_sm_limit] {cps} CTAs/SM requires {used * cps} B SMEM > {cap} B "
                f"(reduce tcgen05.ab_stages so per-CTA SMEM <= {cap // cps} B)"
            )
        return None

    constraints = (
        ResourceConstraint(
            "tcgen05_target_forms", "E-ARCH", ("tcgen05.cta_group",),
            _check_target_forms, resource="rule",
        ),
        ResourceConstraint(
            "tcgen05_blockred_tile", "E-SHAPE", ("tcgen05.mma_tiler_mn",),
            _tcgen05_blockred_tile_check,
            "choose tcgen05.mma_tiler_mn N divisible by every block reduction width",
            resource="shape",
        ),
        ResourceConstraint(
            "tcgen05_reg_pool_ceiling", "E-WS",
            ("threads", "tcgen05.regs_epi", "tcgen05.regs_mma", "tcgen05.regs_load"),
            _tcgen05_reg_pool_check,
            "reduce per-role setmaxnreg budgets so warpgroup total <= CTAPOOL",
            resource="regs",
        ),
        ResourceConstraint(
            "tcgen05_tmem_cols_limit", "E-WS",
            ("tcgen05.acc_stages", "tcgen05.mma_tiler_mn", "tcgen05.tmem_cols"),
            _tcgen05_tmem_cols_check,
            "reduce tcgen05.acc_stages or tcgen05.mma_tiler_mn so TMEM columns <= 512",
            resource="tmem_cols",
        ),
        ResourceConstraint(
            "tcgen05_smem_limit", "E-SMEM",
            ("tcgen05.ab_stages", "tcgen05.epi_stages", "tcgen05.smem_cap", "tcgen05.mma_tiler_mn", "tcgen05.tile_k", "tcgen05.use_tma_store")
            + (("tcgen05.sf_stages",) if is_sm103_k96 else ()),
            _tcgen05_smem_check,
            "reduce tcgen05.ab_stages or tile size to fit shared memory capacity",
            resource="bytes",
        ),
        ResourceConstraint(
            "tcgen05_ab_stages_limit", "E-SMEM",
            ("tcgen05.ab_stages", "tcgen05.smem_cap") + (("tcgen05.sf_stages",) if is_sm103_k96 else ()),
            _tcgen05_ab_stages_check,
            "reduce tcgen05.ab_stages to fit the stage budget",
            resource="stages",
        ),
        ResourceConstraint(
            "tcgen05_cluster_shape_compat", "E-PIN",
            ("mma_op", "tcgen05.cta_group", "tcgen05.cluster_shape_mn"),
            _tcgen05_cluster_shape_check,
            "choose tcgen05.cluster_shape_mn with cluster_m % cta_group == 0 and cluster_m * cluster_n <= 16",
            resource="cluster",
        ),
        ResourceConstraint(
            "tcgen05_ctas_per_sm_limit", "E-WS",
            ("tcgen05.ctas_per_sm", "tcgen05.tmem_cols", "tcgen05.ab_stages", "tcgen05.epi_stages", "tcgen05.smem_cap")
            + (("tcgen05.sf_stages",) if is_sm103_k96 else ()),
            _tcgen05_ctas_per_sm_check,
            "reduce tcgen05.acc_stages / tcgen05.ab_stages or pin tcgen05.ctas_per_sm=1",
            resource="occupancy",
        ),
    )
    return PlanSchema("tcgen05_gemm", fields, constraints=constraints)


def plan_tcgen05_gemm(g, core, pop, tgt, pins, card_key, card_name):
    """Evaluate a tcgen05 GEMM plan via ``PlanSchema`` (B1a)."""
    from ..graph.nodes import StoreOp
    from .core import Plan, _active_pin_where, _effective_mma_op, _graph_epilogues

    is_blockscaled = bool(pop.scales)
    pin_where = _active_pin_where(g, tgt.arch)
    if "tile_domain" in pins:
        raise EmitError(
            "E-PIN",
            "tile_domain is no longer a plan pin; symmetric output is a program contract",
            pin_where.get("tile_domain", g.where),
            "declare @kernel(..., symmetric=True)",
        )

    mma_op, mma_where = _effective_mma_op(g, pop, tgt.arch)
    if "mma_op" in pins:
        mma_op = str(pins["mma_op"][0])
        mma_where = pin_where.get("mma_op", mma_where)
    epilogues = _graph_epilogues(g)
    core_hash = hashlib.sha256(core.core_text(canonical=True).encode()).hexdigest()[:16] if core is not None else None
    c_out_bytes = max(
        (g.values[op.dest].vtype.dtype.width // 8 for op in g.ops if isinstance(op, StoreOp) and not op.dest.endswith("_mirror")),
        default=2,
    )
    sf_vec = g.values[pop.tile_blocks[2][0]].vtype.vec if is_blockscaled else 0
    facts = GemmFacts(
        prog=g, core=core, mma=pop, mma_op=mma_op, mma_where=mma_where, epilogues=epilogues,
        tgt=tgt, card_key=card_key, card_name=card_name,
        is_blockscaled=is_blockscaled, kop=mma_op,
        inst=(128, 128, 96) if _is_sm103_k96_op(mma_op) else (128, 256, 16),
        sf_vec=sf_vec,
        c_out_bytes=c_out_bytes, hints=dict(g.size_hints), card_l2=CARDS[card_key].l2_bytes,
        core_hash=core_hash, vias={}, value_inputs={}, staged={}, pre_items=[], pre_fused=set(),
        tbytes=[], stage_bytes=0, aux={},
    )
    schema = _build_tcgen05_gemm_schema(facts)
    entries, resolved = schema.evaluate(
        facts, prog=g, pins=pins, card_key=card_key, card_name=card_name,
    )
    feasible = schema.compute_feasible(facts, resolved)
    # Omit tcgen05.l2_bytes when l2_group_size != "auto" (matching existing lock schema)
    entries = [(k, f) for k, f in entries if not (k == "tcgen05.l2_bytes" and f.value is None)]
    return Plan(tuple(entries)).with_meta((schema,), feasible)


# --------------------------------------------------------------------------- 2. tcgen05_chain Schema
def plan_tcgen05_chain(g, core, pop, tgt, pins, card_key, card_name):
    """Evaluate a tcgen05_chain (FA4 pathfinder) plan via ``PlanSchema`` (B1a)."""
    from .core import Plan, _effective_mma_op, require_target_form

    mma_op, mma_where = _effective_mma_op(g, pop, tgt.arch)
    for form in ("tcgen05_mma_bf16_1cta", "tcgen05_ld_plain", "tcgen05_st_plain",
                 "tcgen05_wait_ld", "tcgen05_wait_st", "tma_load_2d", "tma_store_2d"):
        require_target_form(tgt, form, mma_where)

    core_hash = hashlib.sha256(core.core_text(canonical=True).encode()).hexdigest()[:16] if core is not None else None
    bM, bS, bD = 128, 128, 128
    d_m = g.dim_name("M", "M")
    d_s = g.dim_name("N", "S")
    d_d = g.dim_name("K", "D")

    fields: list[PlanField] = common_gemm_plan_fields(
        core_hash, tgt, mma_op, card_name=card_name,
    )
    fields.extend([
        PlanField("shape", legal=ChoiceSet(("tcgen05_chain",)), pinnable=False, rules=(
            DefaultRule("chain_shape", lambda _f: True, "tcgen05_chain", "derived",
                        "SM100/SM103 warp-specialized two-product TMEM-operand (FA4 pathfinder) skeleton"),
        )),
        PlanField("tcgen05.cta_group", legal=ChoiceSet((1,)), error_code="E-SHAPE", rules=(
            DefaultRule("chain_cta_group", lambda _f: True, 1, "derived", "1CTA FA4 pathfinder (Step 1 & Step 2)"),
        )),
        PlanField("tcgen05.cluster_shape_mn", legal=ChoiceSet(((1, 1),)), rules=(
            DefaultRule("chain_cluster_mn", lambda _f: True, (1, 1), "derived", "1x1 cluster for 1CTA FA4 pathfinder"),
        )),
        PlanField("tcgen05.q_tiles_per_cta", legal=ChoiceSet((1, 2)), rules=(
            DefaultRule("chain_q_tiles", lambda _f: True, 1, "derived",
                        "query tiles resident per CTA (1 = 256 TMEM cols Step 1; 2 = 512 TMEM cols Step 2 FA4 ping-pong)"),
        )),
        PlanField("tcgen05.mma_tiler_mn", legal=ChoiceSet(((bM, bS),)), rules=(
            DefaultRule("chain_mma_tiler", lambda _f: True, (bM, bS), "derived", "1CTA tcgen05 MMA1/MMA2 tile (128x128 for D=128)"),
        )),
        PlanField("tcgen05.tile_k", legal=ChoiceSet((bD,)), rules=(
            DefaultRule("chain_tile_k", lambda _f: True, bD, "derived", "full head-dim D=128 loaded in a single Q/K/V TMA tile"),
        )),
        PlanField("tile_mnk", inputs=("tcgen05.q_tiles_per_cta",), legal=Unbounded("tuple"), rules=(
            DefaultRule("chain_tile_mnk", lambda _f: True, lambda _f, r: (bM * int(r["tcgen05.q_tiles_per_cta"]), bS, bD),
                        "derived", "CTA tile (M_cta, S_block, D)"),
        )),
        PlanField("tcgen05.kv_stages", legal=IntRange(2, 4), rules=(
            DefaultRule("chain_kv_stages", lambda _f: True, 2, "derived", "double-buffered K and V SMEM stages (64 KiB K + 64 KiB V)"),
        )),
        PlanField("tcgen05.epi_stages", legal=IntRange(1, 4), rules=(
            DefaultRule("chain_epi_stages", lambda _f: True, 2, "derived", "2-stage epilogue SMEM staging (128x32 BF16 = 16 KiB)"),
        )),
        PlanField("tcgen05.tmem_cols", inputs=("tcgen05.q_tiles_per_cta",), legal=ChoiceSet((256, 512)), rules=(
            DefaultRule("chain_tmem_cols", lambda _f: True, lambda _f, r: 256 * int(r["tcgen05.q_tiles_per_cta"]), "derived",
                        lambda _f, v, r: f"{v} TMEM cols ({int(r['tcgen05.q_tiles_per_cta'])}x128 S/P aliased + {int(r['tcgen05.q_tiles_per_cta'])}x128 O accumulators)"),
        )),
        PlanField("tcgen05.ab_stages", legal=IntRange(2, 4), rules=(
            DefaultRule("chain_ab_stages", lambda _f: True, 2, "derived", "double-buffered KV TMA pipeline stages"),
        )),
        PlanField("tcgen05.acc_stages", inputs=("tcgen05.q_tiles_per_cta",), legal=ChoiceSet((1, 2)), rules=(
            DefaultRule("chain_acc_stages", lambda _f: True, lambda _f, r: int(r["tcgen05.q_tiles_per_cta"]),
                        "derived", "per-query-tile accumulator count in TMEM"),
        )),
        PlanField("tcgen05.use_tma_store", legal=BoolDomain(), rules=(
            DefaultRule("chain_tma_store", lambda _f: True, True, "derived", "SMEM-staged TMA store for O"),
        )),
        PlanField("tcgen05.epi_elect", legal=BoolDomain(), rules=(
            DefaultRule("chain_epi_elect", lambda _f: True, True, "derived", "elect_one() in epilogue TMA store"),
        )),
        PlanField("threads", legal=ChoiceSet((192,)), pinnable=False, rules=(
            DefaultRule("chain_threads", lambda _f: True, 192, "derived",
                        "6 warps: 4 elementwise/epilogue warps + 1 MMA/TMEM warp + 1 TMA loader warp"),
        )),
        PlanField("max_active_clusters", legal=ChoiceSet(("launch",)), rules=(
            DefaultRule("chain_max_clusters", lambda _f: True, "launch", "derived", "persistent CTA cap passed at launch"),
        )),
        PlanField("tile_order", legal=ChoiceSet((("raster", "M"),)), rules=(
            DefaultRule("chain_tile_order", lambda _f: True, ("raster", "M"), "derived", "query-tile grid over M"),
        )),
        PlanField("tile_schedule", legal=ChoiceSet(("static",)), rules=(
            DefaultRule("chain_tile_sched", lambda _f: True, "static", "derived", "persistent query-tile loop across M"),
        )),
        PlanField("recipe.release_fence", legal=BoolDomain(), rules=(
            DefaultRule("chain_release_fence", lambda _f: True, True, "derived",
                        "fence.proxy.async.shared::cta + tcgen05.wait::ld + tcgen05.wait::st (False = racy control)"),
        )),
        PlanField("extents", legal=Unbounded("tuple"), pinnable=False, rules=(
            DefaultRule("chain_extents", lambda _f: True, (
                ("M", d_m, 8, "16-byte TMA alignment"),
                ("N", d_s, 8, "16-byte TMA alignment"),
                ("K", d_d, 128, "fixed head dimension D=128 for FA4 pathfinder"),
            ), "derived", "TMA alignment and head-dim rules for tcgen05_chain"),
        )),
    ])
    def _chain_tmem_check(_f: Any, r: dict[str, Any]) -> str | None:
        tmem_max = tgt.tmem_cols if tgt.tmem_cols > 0 else 512
        need = 256 * int(r["tcgen05.q_tiles_per_cta"])
        alloc = int(r["tcgen05.tmem_cols"])
        if need > tmem_max:
            return (
                f"[tcgen05_chain_tmem_limit] TMEM columns {need} > {tmem_max} "
                f"(excess +{need - tmem_max} TMEM columns)"
            )
        if need > alloc:
            return (
                f"[tcgen05_chain_tmem_limit] TMEM columns {need} > allocated {alloc} "
                f"(excess +{need - alloc} TMEM columns)"
            )
        if alloc > tmem_max:
            return (
                f"[tcgen05_chain_tmem_limit] TMEM columns {alloc} > {tmem_max} "
                f"(excess +{alloc - tmem_max} TMEM columns)"
            )
        return None

    def _chain_smem_check(_f: Any, r: dict[str, Any]) -> str | None:
        q_tiles = int(r["tcgen05.q_tiles_per_cta"])
        kv_stages = int(r["tcgen05.kv_stages"])
        epi_stages = int(r["tcgen05.epi_stages"])
        tile_bytes = bM * bD * 2
        epi_bytes = bM * 32 * 2 * epi_stages
        used = tile_bytes * (q_tiles + 2 * kv_stages) + epi_bytes + 4096
        cap = int(tgt.smem_capacity)
        if used > cap:
            return (
                f"[tcgen05_chain_smem_limit] shared memory {used} B exceeds {cap} B "
                f"(excess +{used - cap} bytes)"
            )
        return None

    constraints = (
        ResourceConstraint(
            "tcgen05_chain_tmem_limit", "E-WS",
            ("tcgen05.q_tiles_per_cta", "tcgen05.tmem_cols"),
            _chain_tmem_check,
            "reduce tcgen05.q_tiles_per_cta so TMEM columns <= 512",
            resource="tmem_cols",
        ),
        ResourceConstraint(
            "tcgen05_chain_smem_limit", "E-SMEM",
            ("tcgen05.q_tiles_per_cta", "tcgen05.kv_stages", "tcgen05.epi_stages"),
            _chain_smem_check,
            "reduce tcgen05.kv_stages, tcgen05.q_tiles_per_cta, or tcgen05.epi_stages to fit SMEM",
            resource="bytes",
        ),
    )
    schema = PlanSchema("tcgen05_chain", fields, constraints=constraints)
    entries, resolved = schema.evaluate(None, prog=g, pins=pins, card_key=card_key, card_name=card_name)
    feasible = schema.compute_feasible(None, resolved)
    return Plan(tuple(entries)).with_meta((schema,), feasible)
