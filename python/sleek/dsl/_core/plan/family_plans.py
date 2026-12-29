# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Plan-side registry for specialized non-GEMM program families (Layer 4).

Holds each registered family's ``FamilyPlanSpec(name, schema_fields_fn, extents_fn, row_stride_bytes)``
plus shared pure graph-reading helpers and planning constants, keeping planning (Layer 4)
completely independent of code emission (Layer 5).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ..base import DEFAULT_CARD, dt
from ..lfam.radix_sort import RS_WS_WORDS
from ..lfam.windowed_pointer import is_tiled_op, parse_tiled_op


@dataclass(frozen=True)
class FamilyPlanSpec:
    name: str
    schema_fields_fn: Callable | None
    extents_fn: Callable
    row_stride_bytes: int | None = 0


PLAN_REGISTRY: dict[str, FamilyPlanSpec] = {}


def register_plan(spec: FamilyPlanSpec) -> FamilyPlanSpec:
    PLAN_REGISTRY[spec.name] = spec
    return spec


def get(name: str | None) -> FamilyPlanSpec | None:
    if name is None:
        return None
    return PLAN_REGISTRY.get(name)


def is_registered(name: str | None) -> bool:
    return name in PLAN_REGISTRY


def registered_names() -> tuple[str, ...]:
    return tuple(PLAN_REGISTRY)


# --------------------------------------------------------------------------- Shared constants & helpers
MAX_GROUPS = 256
SEG_T = 256
SEG_I = 8

_DEFAULT_SMEM_BINS = {"raw": 256, "priv": 256, "smem": 4096, "global": 0}
_DEFAULT_CTAS_PER_SM = {"raw": 1, "priv": 3, "smem": 3, "global": 3}


def _dim_name(prog, role: str, default: str | None = None) -> str:
    """User-declared dimension name for canonical ``role`` on ``ProgramGraph``."""
    return prog.dim_name(role, default)


def _family_op_attr(prog, op_name: str):
    """Return ``attr`` of the matching specialized op node directly from ``ProgramGraph``."""
    from ..graph.nodes import FamilyOp, MapOp, StoreOp

    for op in prog.ops:
        if isinstance(op, FamilyOp) and op.op_name == op_name:
            return op.attr
    free_bodies = {}
    for op in prog.ops:
        if isinstance(op, MapOp) and not op.is_epilogue:
            free_bodies.update(op.bodies)
    for op in prog.ops:
        if isinstance(op, StoreOp) and op.source in free_bodies:
            nd = free_bodies[op.source]
            if nd.op == op_name:
                return nd.attr
    raise AssertionError(f"{op_name} family without a {op_name} node")


def lookback_extent_rules(prefix: str, prog, fields, *, row_desc: str, words_per_tile: int = 1):
    """Standard extent rules for a 1-D epoch-tagged decoupled look-back family."""
    rows, cols = _dim_name(prog, "R"), _dim_name(prog, "C")
    mult = f"{words_per_tile} * " if words_per_tile > 1 else ""
    out = [
        ("R", rows, 1, row_desc, 1),
        ("C", cols, 1, "any length: whole tiles are read by 128-bit vectors, the tail one element at a time"),
        ("H", "H", 1, "the epoch header: 4 int32 words {counter, done, layout_id, reserved}", 4),
        ("W", "W", 1, f"the tile-state workspace: at least {mult}ceil({cols} / {fields[f'{prefix}.tile']}) 8-byte words"),
    ]
    if fields.get(f"{prefix}.watchdog"):
        out.append(("E", "E", 1, "the watchdog error buffer: 8 int32 words {flag, tile, kind, my_tile, ...}", 8))
    return tuple(out)


# --------------------------------------------------------------------------- anvil_bank
def _schema_fields_anvil_bank(facts):
    from .schema import DefaultRule, IntRange, PlanField, Unbounded
    op = _family_op_attr(facts.prog, "anvil_bank")
    if op in ("trace", "lanes", "ratio"):
        t_def, t_why = 32, "one warp per matrix/lane with exact XOR butterfly reduction (shifts 0..4)"
        g_def, g_why = "(units, 1, 1)", "one warp CTA per bank matrix or lane"
    else:
        t_def, t_why = 256, "256 threads per CTA over flattened logical bank elements"
        g_def, g_why = "(ceil(numel / 256), 1, 1)", "1-D grid covering bank elements"
    return (
        PlanField("anvil.op", legal=Unbounded("str"), rules=(DefaultRule("anvil_op", lambda _f: True, op, "derived", "ANVIL-II batched bank primitive"),)),
        PlanField("threads", legal=IntRange(32, 1024, step=32), rules=(DefaultRule("anvil_threads", lambda _f: True, t_def, "derived", t_why),)),
        PlanField("grid", legal=Unbounded("str"), rules=(DefaultRule("anvil_grid", lambda _f: True, g_def, "derived", g_why),)),
    )


def _extents_anvil_bank(prog, fields):
    op = fields["anvil.op"]
    out = [("M", "R", 1, "any bank batch count")]
    if op in ("gather_rails", "apply"):
        out.append(("D5", "D5", 1, "5-word int64 ANVIL descriptor [phys_off, stride, transpose, state_off, energy_off]", 5))
    return tuple(out)


# --------------------------------------------------------------------------- attention
def _extents_attention(prog, fields):
    from ..graph.program import opaque_lowp_spec
    op = fields["attn.op"]
    if op in ("prefill_gqa", "prefill_tc"):
        return (("M", "R", 1, "any prompt length"),)
    spec = opaque_lowp_spec(prog)
    if spec is not None:
        out = [("BT", "BT", 1, "B*T token rows")]
        if spec.get("has_bounds"):
            out.append(("C2", "C2", 1, "2-column int32 document [docstart, docend] bounds", 2))
        if spec.get("has_rope"):
            out.append(("D32", "D32", 1, "32-pair RoPE cos/sin table width (D=64)", 32))
        if spec.get("has_dv_gain"):
            out.append(("K1", "K1", 1, "1-element runtime dV gain scalar", 1))
        return tuple(out)
    return (("C2", "C2", 1, "2-element [m, l] softmax state per split", 2),)


# --------------------------------------------------------------------------- batched_dual_quantize
def _schema_fields_batched_dual(facts):
    from .schema import ChoiceSet, DefaultRule, PlanField, Unbounded
    return (
        PlanField("dual.tile_r", legal=ChoiceSet((32,)), rules=(DefaultRule(
            "batched_dual_tile_r", lambda _f: True, 32, "derived",
            "rows per 32x128 DualTile CTA (one column MX scale block)",
        ),)),
        PlanField("dual.tile_c", legal=ChoiceSet((128,)), rules=(DefaultRule(
            "batched_dual_tile_c", lambda _f: True, 128, "derived",
            "columns per 32x128 DualTile CTA (four 32-element row MX scale blocks)",
        ),)),
        PlanField("threads", legal=ChoiceSet((128,)), pinnable=False, rules=(DefaultRule(
            "batched_dual_threads", lambda _f: True, 128, "derived",
            "128 threads (4 warps) per 32x128 DualTile CTA",
        ),)),
        PlanField("grid", legal=Unbounded("str"), rules=(DefaultRule(
            "batched_dual_grid", lambda _f: True, "T", "derived",
            "one CTA per 32x128 tile across all batched regions (tile_map length T)",
        ),)),
    )


def _extents_batched_dual(prog, fields):
    rows, cols = _dim_name(prog, "R"), _dim_name(prog, "C")
    return (
        ("R", rows, 1, "flat arena viewed as 1 x N", 1),
        ("C", cols, 16, "flat BF16/E4M3 arena length (16-element aligned)"),
        ("D", "D", 8, "flattened region descriptors: 8 int32 words per region (off, r, c, sr0, sc0, col_kmajor, tile_start, col_tiles)"),
        ("T", "T", 1, "tile-to-region lookup table: one int32 region index per 32x128 tile"),
        ("S", "S", 16, "flat E8M0 scale arena length in bytes (16-byte aligned)"),
    )


# --------------------------------------------------------------------------- batched_topk
def _schema_fields_batched_topk(facts):
    from .core import CARD
    from .schema import DefaultRule, IntRange, PlanField, Unbounded
    return (
        PlanField("batched_topk.threads", legal=IntRange(32, 1024, step=32), rules=(DefaultRule(
            "batched_topk_threads", lambda _f: True, 256, "measured",
            f"max CTA threads for BatchedTopK worker tiers (128x1..256x32; [ev:cub-families]; {CARD})",
            evidence_card=DEFAULT_CARD,
        ),)),
        PlanField("batched_topk.max_reg_segment", legal=Unbounded("pos_int"), rules=(DefaultRule(
            "batched_topk_max_reg", lambda _f: True, 8192, "derived",
            "largest register-resident segment (256x32; streaming fallback above 8192)",
        ),)),
        PlanField("threads", inputs=("batched_topk.threads",), legal=IntRange(32, 1024, step=32), rules=(DefaultRule(
            "batched_topk_threads_alias", lambda _f: True, lambda _f, r: r["batched_topk.threads"], "derived", "batched_topk.threads",
        ),)),
        PlanField("grid", legal=Unbounded("str"), rules=(DefaultRule(
            "batched_topk_grid", lambda _f: True, "R", "derived", "one CTA per segment (nseg = R)",
        ),)),
    )


def _extents_batched_topk(prog, fields):
    rows, cols = _dim_name(prog, "R"), _dim_name(prog, "C")
    return (
        ("R", rows, 1, "number of equal-sized segments (0..2^31-1)"),
        ("C", cols, 1, "segment length L (register tiers <= 8192, streaming fallback above)"),
        ("K", "K", 1, "output top-k width (>= min(k, L))"),
    )


# --------------------------------------------------------------------------- batched_transpose
def _schema_fields_batched_transpose(facts):
    from .schema import DefaultRule, IntRange, PlanField, Unbounded
    return (
        PlanField("threads", legal=IntRange(32, 1024, step=32), rules=(DefaultRule(
            "transpose_threads", lambda _f: True, 256, "derived",
            "32 x 8 threads per 32 x 32 bank-conflict-free shared-memory transpose tile",
        ),)),
        PlanField("grid", legal=Unbounded("str"), rules=(DefaultRule(
            "transpose_grid", lambda _f: True, "(ceil(cols/32), ceil(rows/32), B)", "derived",
            "one CTA per 32 x 32 tile per batch entry",
        ),)),
    )


def _extents_batched_transpose(prog, fields):
    rows, cols = _dim_name(prog, "R"), _dim_name(prog, "C")
    return (
        ("M", rows, 1, "any batch count"),
        ("K", cols, 1, "flat matrix length R * C (checked against rows * cols by caller)"),
    )


# --------------------------------------------------------------------------- dion_bank
def _schema_fields_dion_bank(facts):
    from .schema import DefaultRule, IntRange, PlanField, Unbounded
    op = _family_op_attr(facts.prog, "dion_bank")
    if op in ("energy", "ratio", "latch"):
        t_def, t_why = 32, "one warp per unit (energy row, batch ratio, or fault latch)"
        g_def, g_why = "(units, B, 1)", "warp-per-unit grid"
    else:
        t_def, t_why = 256, "256 threads per CTA (bitonic sort / 32x64 tile / elementwise)"
        g_def, g_why = "(blocks, B, 1)", "per-batch CTA grid"
    return (
        PlanField("dion.op", legal=Unbounded("str"), rules=(DefaultRule("dion_op", lambda _f: True, op, "derived", "Dion3 batched bank primitive"),)),
        PlanField("threads", legal=IntRange(32, 1024, step=32), rules=(DefaultRule("dion_threads", lambda _f: True, t_def, "derived", t_why),)),
        PlanField("grid", legal=Unbounded("str"), rules=(DefaultRule("dion_grid", lambda _f: True, g_def, "derived", g_why),)),
    )


def _extents_dion_bank(prog, fields):
    op = fields["dion.op"]
    out = [("M", "R", 1, "any batch count")]
    if op in ("accumulate", "energy", "candidate", "commit"):
        out.append(("D4", "D4", 1, "4-word int64 Dion3 descriptor [phys_off, stride, resid_off, energy_off]", 4))
    return tuple(out)


# --------------------------------------------------------------------------- doc_bounds & eos_segments
def _schema_fields_doc_bounds(facts):
    from .schema import DefaultRule, IntRange, PlanField, Unbounded
    return (
        PlanField("doc_bounds.max_seq", legal=IntRange(32, 1024, step=32), rules=(DefaultRule(
            "doc_bounds_max_seq", lambda _f: True, 1024, "arbitrary",
            "maximum sequence length per CTA (up to 32 warps = 1024 threads)",
        ),)),
        PlanField("threads", inputs=("doc_bounds.max_seq",), legal=IntRange(32, 1024, step=32), rules=(DefaultRule(
            "doc_bounds_threads", lambda _f: True, lambda _f, r: r["doc_bounds.max_seq"], "derived",
            "launch block is ceil(T / 32) * 32 up to doc_bounds.max_seq",
        ),)),
        PlanField("grid", legal=Unbounded("str"), rules=(DefaultRule(
            "doc_bounds_grid", lambda _f: True, "R", "derived", "one CTA per physical sequence",
        ),)),
    )


def _extents_doc_bounds(prog, fields):
    rows, cols = _dim_name(prog, "R"), _dim_name(prog, "C")
    return (
        ("R", rows, 1, "any number of sequences: one CTA per sequence"),
        ("C", cols, 1, f"sequence length T (1..{fields['doc_bounds.max_seq']}): block is ceil(T / 32) * 32"),
    )


def _schema_fields_eos_segments(facts):
    from .schema import ChoiceSet, DefaultRule, PlanField, Unbounded
    return (
        PlanField("threads", legal=ChoiceSet((128,)), pinnable=False, rules=(DefaultRule(
            "eos_segments_threads", lambda _f: True, 128, "derived",
            "128 threads (4 warps) per sequence walking 128-token tiles",
        ),)),
        PlanField("grid", legal=Unbounded("str"), rules=(DefaultRule(
            "eos_segments_grid", lambda _f: True, "R", "derived", "one CTA per physical sequence",
        ),)),
    )


def _extents_eos_segments(prog, fields):
    rows, cols = _dim_name(prog, "R"), _dim_name(prog, "C")
    return (
        ("R", rows, 1, "any number of sequences: one CTA per sequence"),
        ("C", cols, 1, "any sequence length T: 128-token tiles with warp-up scan + 4-warp smem carry"),
    )


# --------------------------------------------------------------------------- grouped_gemm
def _gg_precision(raw) -> str:
    if isinstance(raw, str):
        return raw
    return "mxfp8" if raw else "bf16"


def _gg_tmem_cols(acc_stages: int, prec: str, bN: int = 128, bK: int = 128, bM: int = 128, cta_group: int = 1) -> int:
    from ..ws.spec import tcgen05_sf_tmem_cols
    if prec in ("mxfp8", "mxfp4", "nvfp4"):
        sf_vec = 16 if prec == "nvfp4" else 32
        cta_m = bM // max(1, cta_group)
        sfa_c, sfb_c = tcgen05_sf_tmem_cols(cta_m, bN, bK, sf_vec)
        sf_cols = sfa_c + sfb_c
    else:
        sf_cols = 0
    need = acc_stages * bN + sf_cols
    for cols in (128, 256, 512):
        if cols >= need:
            return cols
    return 512


def _schema_fields_grouped_gemm(facts):
    from .schema import BoolDomain, ChoiceSet, DefaultRule, PlanField, Unbounded
    prog = facts.prog
    mode, act, raw_prec = _family_op_attr(prog, "grouped_matmul")
    prec = _gg_precision(raw_prec)
    mx8 = (prec == "mxfp8")
    is_fp4 = prec in ("mxfp4", "nvfp4")
    wide_tile = (prec == "bf16" and act is None) or (mx8 and mode == "var_k")
    if is_fp4:
        tile = (128, 256, 256)
        tile_2cta = (256, 256, 256)
    elif facts.tgt.has("tcgen05") and wide_tile:
        tile = (128, 256, 128) if mx8 else (128, 256, 64)
        tile_2cta = (256, 256, 128) if mx8 else (256, 256, 64)
    else:
        tile = (128, 128, 128) if mx8 else (128, 128, 64)
        tile_2cta = (256, 256, 128) if mx8 else (256, 256, 64)
    if facts.tgt.has("tcgen05"):
        mma_op = {
            "bf16": "tcgen05.MmaF16BF16Op",
            "mxfp8": "tcgen05.MmaMXF8Op",
            "mxfp4": "tcgen05.MmaMXF4Op",
            "nvfp4": "tcgen05.MmaMXF4NVF4Op",
        }[prec]
        default_acc_stages = 1 if (wide_tile or is_fp4) else 2
        default_stages = 3 if prec == "nvfp4" else 4
        tile_prov = "measured" if (wide_tile or is_fp4) else "derived"
        tile_why = (
            "wide 128x256 tcgen05 tile with acc_stages=1 (+16.8% to +24.4% settled on B200, "
            "998-1,042 TF/s BF16 / 502 TF/s MX8 wgrad, 0 bit diffs; [ev:r32-b200-promotions]; B200)"
            if wide_tile else
            ("wide 128x256x256 tcgen05 FP4 tile with acc_stages=1 (+20-31% NVFP4 / +5-6% MXFP4 over 128x128 on B200, "
             "3,311 TF/s NVFP4 & 3,502 TF/s MXFP4; cta_group=2 uses 256x256x256; [ev:r58-2cta-fp4-grouped-gemm]; B200)"
             if is_fp4 else
             "cta_group=1 tcgen05 tile: 128x128x128 for MXFP8 or 128x128x64 for BF16 (avoids E=64 regression; [ev:r32-b200-promotions])")
        )
        acc_why = (
            "acc_stages=1 fits 128x256 tile cleanly in <=512 TMEM cols (+16.8% to +24.4% settled on B200; [ev:r32-b200-promotions]; B200)"
            if wide_tile else
            ("acc_stages=1 fits wide 128x256x256 FP4 tile + scale cols in 512 TMEM cols ([ev:r58-2cta-fp4-grouped-gemm]; B200)"
             if is_fp4 else
             "PipelineUmmaAsync TMEM accumulator ring depth overlapping epilogue stores with next tile MMA (1 for 2-CTA 256x256)")
        )
        if is_fp4 and mode == "var_k":
            from ..base import EmitError
            raise EmitError(
                "E-LAYOUT",
                f"grouped_gemm precision={prec!r} does not support mode='var_k' on tcgen05 "
                "(hardware MmaMXF4Op/MmaMXF4NVF4Op require K-major operands; transpose inputs or use bf16/mxfp8)",
                None,
                "use bf16 or mxfp8 precision for mode='var_k', or transpose inputs to var_m",
            )
        cta_group_legal = ChoiceSet((1, 2)) if mode in ("var_m", "var_m_nn") else ChoiceSet((1,))
        threads_legal = ChoiceSet((256, 288)) if (prec in ("mxfp8", "mxfp4", "nvfp4")) else ChoiceSet((192, 288))
        return (
            PlanField("mma_op", legal=ChoiceSet((mma_op,)), pinnable=False, rules=(DefaultRule(
                "gg_tcgen05_mma_op", lambda _f: True, mma_op, "derived",
                "Blackwell datacenter tcgen05 UMMA instruction for grouped GEMM",
            ),)),
            PlanField("grouped_gemm.mode", legal=ChoiceSet(("var_m", "var_m_nn", "var_k")), rules=(DefaultRule(
                "gg_mode", lambda _f: True, mode, "derived", "var_m (packed token forward/dgrad) or var_k (packed token wgrad)",
            ),)),
            PlanField("grouped_gemm.precision", legal=ChoiceSet(("bf16", "mxfp8", "mxfp4", "nvfp4")), rules=(DefaultRule(
                "gg_prec", lambda _f: True, prec, "derived",
                "hardware tcgen05 MmaF16BF16Op, MmaMXF8Op (E4M3 x E8M0), MmaMXF4Op (E2M1 x E8M0), or MmaMXF4NVF4Op (E2M1 x E4M3)",
            ),)),
            PlanField(
                "grouped_gemm.cta_group",
                legal=cta_group_legal,
                legal_hint="pin grouped_gemm.cta_group to 1 (default) or 2 (256x256 cluster=(2,1,1) for var_m)",
                rules=(DefaultRule(
                    "gg_tcgen05_cta_group", lambda _f: True, 1, "derived",
                    "tcgen05 CTA group size: 1 (128x{128,256}, zero small-expert padding waste) or 2 (256x256 2-CTA cluster for high-token MoE)",
                ),),
            ),
            PlanField(
                "grouped_gemm.tile_mnk",
                inputs=("grouped_gemm.cta_group",),
                legal=Unbounded("tuple"),
                rules=(DefaultRule(
                    "gg_tile_wide_measured" if (wide_tile or is_fp4) else "gg_tile", lambda _f: True,
                    lambda _f, r, _t1=tile, _t2=tile_2cta: _t2 if int(r["grouped_gemm.cta_group"]) == 2 else _t1,
                    tile_prov, tile_why,
                    evidence_card="b200" if (wide_tile or is_fp4) else "",
                    evidence_ref=(
                        "r32_launch_l1_verify_b200.json / r31_launch_l3_speed_b200.json: 128x256 settled win (0 bit diffs)"
                        if wide_tile else
                        ("r58_b200_2cta_gg.json / r58_b300_2cta_gg.json: 128x256x256 FP4 wide tile settled win" if is_fp4 else "")
                    ),
                ),),
            ),
            PlanField(
                "grouped_gemm.stages",
                inputs=("grouped_gemm.cta_group",),
                legal=ChoiceSet((2, 3, 4, 5, 6)),
                legal_hint="pin grouped_gemm.stages to 2, 3, 4, 5, or 6 on tcgen05 targets",
                rules=(DefaultRule(
                    "gg_tcgen05_stages", lambda _f: True,
                    lambda _f, r, _d=default_stages, _fp4=is_fp4: (5 if _fp4 else 4) if int(r["grouped_gemm.cta_group"]) == 2 else _d,
                    "derived",
                    "PipelineTmaUmma SMEM ring depth for TMA loader -> tcgen05 MMA (3 for 1-CTA 128x256 NVFP4, 5 for 2-CTA FP4, 4 otherwise)",
                ),),
            ),
            PlanField(
                "grouped_gemm.acc_stages",
                inputs=("grouped_gemm.cta_group",),
                legal=ChoiceSet((1, 2)),
                legal_hint="pin grouped_gemm.acc_stages to 1 or 2",
                rules=(DefaultRule(
                    "gg_tcgen05_acc_stages_wide_measured" if (wide_tile or is_fp4) else "gg_tcgen05_acc_stages",
                    lambda _f: True,
                    lambda _f, r, _d=default_acc_stages: 1 if int(r["grouped_gemm.cta_group"]) == 2 else _d,
                    tile_prov, acc_why,
                    evidence_card="b200" if (wide_tile or is_fp4) else "",
                    evidence_ref=(
                        "r32_launch_l1_verify_b200.json / r31_launch_l3_speed_b200.json: 128x256 acc1 (0 bit diffs)"
                        if wide_tile else
                        ("r58_b200_2cta_gg.json / r58_b300_2cta_gg.json: 128x256x256 FP4 acc1" if is_fp4 else "")
                    ),
                ),),
            ),
            PlanField(
                "grouped_gemm.tmem_cols",
                inputs=("grouped_gemm.acc_stages", "grouped_gemm.tile_mnk", "grouped_gemm.cta_group"),
                legal=ChoiceSet((128, 256, 512)),
                pinnable=False,
                rules=(DefaultRule(
                    "gg_tcgen05_tmem_cols", lambda _f: True,
                    lambda _f, r, _prec=prec: _gg_tmem_cols(
                        int(r["grouped_gemm.acc_stages"]),
                        _prec,
                        int(r["grouped_gemm.tile_mnk"][1]),
                        int(r["grouped_gemm.tile_mnk"][2]),
                        int(r["grouped_gemm.tile_mnk"][0]),
                        int(r["grouped_gemm.cta_group"]),
                    ),
                    "derived",
                    "power-of-2 TMEM column allocation covering acc_stages x bN (+ scale cols for block-scaled grouped GEMM)",
                ),),
            ),
            PlanField(
                "grouped_gemm.swizzle",
                legal=ChoiceSet((1, 2, 4, 8)),
                legal_hint="pin grouped_gemm.swizzle to 1, 2, 4, or 8",
                rules=(DefaultRule(
                    "gg_swizzle", lambda _f: True, 4, "derived",
                    "group-local L2 tile swizzle width (1|2|4|8) keeping expert weights hot in L2",
                ),),
            ),
            PlanField("grouped_gemm.pdl", legal=BoolDomain(), rules=(DefaultRule(
                "gg_pdl", lambda _f: True, False, "derived",
                "Blackwell Programmatic Dependent Launch (PDL); opt-in via pin",
            ),)),
            PlanField(
                "grouped_gemm.tile_schedule",
                inputs=("grouped_gemm.cta_group",),
                omit_when_unpinned=True,
                legal=ChoiceSet(("static", "clc")),
                legal_hint="pin grouped_gemm.tile_schedule to 'static' (default) or 'clc' (hardware Cluster Launch Control, cta_group=1, threads=288)",
                extra_check=lambda v, _f, r: (
                    "grouped_gemm.tile_schedule='clc' currently requires grouped_gemm.cta_group=1"
                    if (v == "clc" and int(r["grouped_gemm.cta_group"]) != 1) else None
                ),
                rules=(DefaultRule(
                    "gg_tile_schedule_static", lambda _f: True, "static", "derived",
                    "static persistent SM-resident loop or opt-in hardware Cluster Launch Control ('clc', warp 8 scheduler)",
                ),),
            ),
            PlanField(
                "grouped_gemm.online_tma_desc",
                inputs=("grouped_gemm.tile_schedule", "grouped_gemm.cta_group"),
                omit_when_unpinned=True,
                legal=BoolDomain(),
                legal_hint="pin grouped_gemm.online_tma_desc to True/False (requires tile_schedule='static' and cta_group=1)",
                extra_check=lambda v, _f, r: (
                    "grouped_gemm.online_tma_desc=True is incompatible with tile_schedule='clc' "
                    "(tma_desc_ws has [max_ctas, 16] i64 capacity, but CLC launches grid=[max_tiles,1,1] causing OOB)"
                    if (v and r.get("grouped_gemm.tile_schedule") == "clc") else (
                        "grouped_gemm.online_tma_desc=True is incompatible with cta_group=2 "
                        "(tma_desc_ws has [max_ctas, 16] i64 capacity, but cta_group=2 launches grid=[2*n_ctas,1,1] causing OOB)"
                        if (v and int(r.get("grouped_gemm.cta_group", 1)) == 2) else None
                    )
                ),
                rules=(DefaultRule(
                    "gg_online_tma_desc_off", lambda _f: True, False, "derived",
                    "opt-in device-side tensormap.replace + cp_fenceproxy + acquire (adds tma_desc_ws: [max_ctas, 16] i64; "
                    "note: CuTe 4.9.0 atom_set_value rejects Python Pointer for tma_desc_ptr=, so cute.copy still reads .param descriptor)",
                ),),
            ),
            PlanField(
                "grouped_gemm.threads",
                inputs=("grouped_gemm.tile_schedule",),
                legal=threads_legal,
                pinnable=True,
                extra_check=lambda v, _f, r: (
                    "grouped_gemm.tile_schedule='clc' requires grouped_gemm.threads=288 (warp 8 = CLC scheduler)"
                    if (r.get("grouped_gemm.tile_schedule") == "clc" and int(v) != 288) else None
                ),
                rules=(DefaultRule(
                    "gg_tcgen05_threads", lambda _f: True, 288, "derived",
                    "9 warps default (288); opt-in zero-padding 192 (BF16: 6 warps) or 256 (block-scaled: 8 warps) when tile_schedule='static'",
                ),),
            ),
            PlanField("grouped_gemm.max_groups", legal=Unbounded("pos_int"), rules=(DefaultRule(
                "gg_max_groups", lambda _f: True, MAX_GROUPS, "derived",
                "SMEM offsets/tile-prefix-sum capacity (up to 256 experts)",
            ),)),
            PlanField("grouped_gemm.max_ctas", legal=Unbounded("str"), rules=(DefaultRule(
                "gg_max_ctas", lambda _f: True, "launch", "derived",
                "persistent SM-resident CTAs = launch-time max_active_clusters (device SM count, never compiled in)",
            ),)),
            PlanField("threads", inputs=("grouped_gemm.threads",), legal=threads_legal, pinnable=False, rules=(DefaultRule(
                "gg_threads_alias", lambda _f: True, lambda _f, r: r["grouped_gemm.threads"], "derived", "grouped_gemm.threads",
            ),)),
            PlanField("grid", legal=Unbounded("str"), rules=(DefaultRule(
                "gg_grid", lambda _f: True, "min(max_tiles, max_active_clusters)", "derived",
                "persistent SM-resident CTAs over device-side offsets[E+1]",
            ),)),
        )
    default_stages = 1 if (mx8 and mode == "var_k") else (2 if (mx8 or mode == "var_k") else 3)
    legal_stages = (1,) if (mx8 and mode == "var_k") else ((2,) if mx8 else (2, 3))
    default_threads = 128 if mx8 else 256
    return (
        PlanField("grouped_gemm.mode", legal=ChoiceSet(("var_m", "var_m_nn", "var_k")), rules=(DefaultRule(
            "gg_mode", lambda _f: True, mode, "derived", "var_m (packed token forward/dgrad) or var_k (packed token wgrad)",
        ),)),
        PlanField("grouped_gemm.precision", legal=ChoiceSet(("mxfp8", "bf16")), rules=(DefaultRule(
            "gg_prec", lambda _f: True, "mxfp8" if mx8 else "bf16", "derived",
            "hardware SM120 MmaMXF8Op (E4M3 x E8M0) or MmaF16BF16Op",
        ),)),
        PlanField("grouped_gemm.tile_mnk", legal=Unbounded("tuple"), rules=(DefaultRule(
            "gg_tile", lambda _f: True, tile, "derived",
            "SM120 MMA tile: 128x128x128 4-warp (2,2,1) for MmaMXF8Op or 128x128x64 8-warp (4,2,1) for MmaF16BF16Op",
        ),)),
        PlanField(
            "grouped_gemm.stages",
            legal=ChoiceSet(legal_stages),
            legal_hint="pin grouped_gemm.stages to 3 (BF16), 2 (MXFP8 var_m), or 1 (MXFP8 var_k)",
            rules=(DefaultRule(
                "gg_stages", lambda _f: True, default_stages, "derived",
                "statically unrolled cp.async SMEM pipeline depth (3 for BF16 98KiB, 2 for MXFP8 var_m 66KiB, 1 for MXFP8 var_k)",
            ),),
        ),
        PlanField(
            "grouped_gemm.swizzle",
            legal=ChoiceSet((1, 2, 4, 8)),
            legal_hint="pin grouped_gemm.swizzle to 1, 2, 4, or 8",
            rules=(DefaultRule(
                "gg_swizzle", lambda _f: True, 4, "derived",
                "group-local L2 tile swizzle width (1|2|4|8) keeping expert weights hot in L2",
            ),),
        ),
        PlanField("grouped_gemm.pdl", legal=BoolDomain(), rules=(DefaultRule(
            "gg_pdl", lambda _f: True, False, "derived",
            "Blackwell Programmatic Dependent Launch (PDL); opt-in via pin",
        ),)),
        PlanField("grouped_gemm.threads", legal=ChoiceSet((default_threads,)), pinnable=False, rules=(DefaultRule(
            "gg_threads", lambda _f: True, default_threads, "derived",
            "4 warps (2x2x1 MMA) for MXFP8 or 8 warps (4x2x1 MMA) for BF16",
        ),)),
        PlanField("grouped_gemm.max_groups", legal=Unbounded("pos_int"), rules=(DefaultRule(
            "gg_max_groups", lambda _f: True, MAX_GROUPS, "derived",
            "SMEM offsets/tile-prefix-sum capacity (up to 256 experts)",
        ),)),
        PlanField("grouped_gemm.max_ctas", legal=Unbounded("str"), rules=(DefaultRule(
            "gg_max_ctas", lambda _f: True, "launch", "derived",
            "persistent SM-resident CTAs = launch-time max_active_clusters (device SM count, never compiled in)",
        ),)),
        PlanField("threads", inputs=("grouped_gemm.threads",), legal=ChoiceSet((default_threads,)), pinnable=False, rules=(DefaultRule(
            "gg_threads_alias", lambda _f: True, lambda _f, r: r["grouped_gemm.threads"], "derived", "grouped_gemm.threads",
        ),)),
        PlanField("grid", legal=Unbounded("str"), rules=(DefaultRule(
            "gg_grid", lambda _f: True, "min(max_tiles, max_active_clusters)", "derived",
            "persistent SM-resident CTAs over device-side offsets[E+1]",
        ),)),
    )


def _extents_grouped_gemm(prog, fields):
    mode = fields["grouped_gemm.mode"]
    prec = str(fields["grouped_gemm.precision"])
    is_bs = prec in ("mxfp8", "mxfp4", "nvfp4")
    sf_vec = 16 if prec == "nvfp4" else 32
    rows, cols = _dim_name(prog, "R"), _dim_name(prog, "C")
    if mode in ("var_m", "var_m_nn"):
        k_mult = 32 if is_bs else 8
        k_reason = (
            "contraction dim K (multiple of 32 for FP4 16-byte TMA alignment)"
            if prec in ("mxfp4", "nvfp4")
            else "contraction dim K (multiple of 32 for MXFP8 blocks, 8 for BF16 128-bit loads)"
        )
        out = [
            ("R", rows, 1, "total packed tokens TK across all experts (any >= 0; partial tiles predicated)"),
            ("C", cols, k_mult, k_reason),
            ("N", "N", 8, "output dim N per expert (multiple of 8 for aligned 128-bit epilogue stores)"),
            ("EN" if mode == "var_m" else "EK", "EN" if mode == "var_m" else "EK", 8,
             "stacked expert weight rows E * N" if mode == "var_m" else "stacked expert weight rows E * K"),
            ("E1", "E1", 1, "device offsets vector length E + 1 (1 <= E <= 256)"),
        ]
        if is_bs:
            out.append(("KS", "KS", 1, f"{prec.upper()} scale blocks along K (K // {sf_vec})"))
    else:
        r_mult = 32 if is_bs else 1
        out = [
            ("R", rows, r_mult, "total packed tokens TK (multiple of 32 for MXFP8 var_k column blocks; any for BF16)"),
            ("C", cols, 16 if is_bs else 8, "output dim M per expert"),
            ("N", "N", 16 if is_bs else 8, "output dim N per expert"),
            ("EM", "EM", 16 if is_bs else 8, "stacked expert output rows E * M"),
            ("E1", "E1", 1, "device offsets vector length E + 1 (1 <= E <= 256)"),
        ]
        if is_bs:
            out.append(("RS", "RS", 1, "MXFP8 scale blocks along TK (TK // 32)"))
    return tuple(out)


# --------------------------------------------------------------------------- health_scan & health_merge
def _schema_fields_health_scan(facts):
    from .schema import DefaultRule, IntRange, PlanField, Unbounded
    return (
        PlanField("threads", legal=IntRange(32, 1024, step=32), rules=(DefaultRule(
            "health_scan_threads", lambda _f: True, 256, "derived",
            "one 256-thread CTA per 8192-element chunk with warp_redux_sync + 8-warp smem merge",
        ),)),
        PlanField("grid", legal=Unbounded("str"), rules=(DefaultRule(
            "health_scan_grid", lambda _f: True, "B", "derived", "one CTA per block entry in block_meta[B, 2]",
        ),)),
    )


def _extents_health_scan(prog, fields):
    rows, cols = _dim_name(prog, "R"), _dim_name(prog, "C")
    return (
        ("M", rows, 1, "any number of scan blocks"),
        ("K", cols, 2, "2 ints per block entry: (region_id, block_in_region)", 2),
    )


def _schema_fields_health_merge(facts):
    from .schema import DefaultRule, IntRange, PlanField, Unbounded
    return (
        PlanField("threads", legal=IntRange(32, 1024, step=32), rules=(DefaultRule(
            "health_merge_threads", lambda _f: True, 32, "derived",
            "one 32-thread warp per region merging CTA partials via warp_redux_sync",
        ),)),
        PlanField("grid", legal=Unbounded("str"), rules=(DefaultRule(
            "health_merge_grid", lambda _f: True, "R", "derived", "one warp CTA per region in block_ranges[R, 2]",
        ),)),
    )


def _extents_health_merge(prog, fields):
    rows, cols = _dim_name(prog, "R"), _dim_name(prog, "C")
    return (
        ("M", rows, 1, "any number of regions"),
        ("K", cols, 2, "2 ints per region: (blk_lo, blk_hi)", 2),
    )


# --------------------------------------------------------------------------- histogram
def _hist_sample_dtype(prog):
    from ..graph.nodes import MapOp, StoreOp

    free_bodies = {}
    for op in prog.ops:
        if isinstance(op, MapOp) and not op.is_epilogue:
            free_bodies.update(op.bodies)
    for op in prog.ops:
        if isinstance(op, StoreOp) and op.source in free_bodies:
            nd = free_bodies[op.source]
            if nd.op == "histogram":
                return nd.args[0].dtype
    raise AssertionError("histogram family without histogram store")


def _schema_fields_histogram(facts):
    from .core import CARD
    from .schema import ChoiceSet, DefaultRule, IntRange, PlanField, Unbounded
    x_dt = _hist_sample_dtype(facts.prog)
    default_mode = "raw" if x_dt == dt.u8 else "priv"
    return (
        PlanField(
            "hist.mode",
            legal=ChoiceSet(tuple(_DEFAULT_SMEM_BINS)),
            extra_check=lambda v, _f, _r: (
                f"hist.mode = 'raw' requires u8 samples; got {x_dt}" if (v == "raw" and x_dt != dt.u8) else None
            ),
            legal_hint="hist.mode 'priv'",
            rules=(DefaultRule(
                "hist_mode_default", lambda _f: True, default_mode, "measured",
                f"privatization mode: 'raw' (u8 256 byte counters), 'priv' (<=256 smem), 'smem' (<=4096 smem), or 'global' ([ev:cub-families]; {CARD})",
                evidence_card=DEFAULT_CARD,
            ),),
        ),
        PlanField(
            "hist.threads",
            legal=IntRange(256, 1024, step=32),
            legal_hint="hist.threads 512",
            rules=(DefaultRule(
                "hist_threads_default", lambda _f: True, 512, "measured",
                f"threads per CTA of the histogram sweep (multiple of 32, 256..1024; [ev:cub-families]; {CARD})",
                evidence_card=DEFAULT_CARD,
            ),),
        ),
        PlanField(
            "hist.smem_bins",
            inputs=("hist.mode",),
            legal=Unbounded("int"),
            rules=(DefaultRule(
                "hist_smem_bins_derived", lambda _f: True, lambda _f, r: _DEFAULT_SMEM_BINS[r["hist.mode"]], "derived",
                "shared-memory bin capacity per CTA (0 for global workspace mode)",
            ),),
        ),
        PlanField(
            "hist.ctas_per_sm",
            inputs=("hist.mode",),
            legal=Unbounded("pos_int"),
            rules=(DefaultRule(
                "hist_cps_default", lambda _f: True, lambda _f, r: _DEFAULT_CTAS_PER_SM[r["hist.mode"]], "measured",
                f"maximum persistent sweep CTAs per SM (1 for u8 raw to minimise merge atomics, 3 otherwise; [ev:cub-families]; {CARD})",
                evidence_card=DEFAULT_CARD,
            ),),
        ),
        PlanField(
            "hist.max_ctas",
            inputs=("hist.ctas_per_sm",),
            legal=Unbounded("str"),
            rules=(DefaultRule(
                "hist_max_ctas", lambda _f: True, "launch", "derived",
                lambda _f, _v, r: f"launch-time max_active_clusters (device SM count) x {r['hist.ctas_per_sm']} CTAs/SM, capped by global workspace capacity",
            ),),
        ),
        PlanField("threads", inputs=("hist.threads",), legal=IntRange(256, 1024, step=32), rules=(DefaultRule(
            "hist_threads_alias", lambda _f: True, lambda _f, r: r["hist.threads"], "derived", "hist.threads",
        ),)),
        PlanField("grid", inputs=("hist.ctas_per_sm", "hist.threads"), legal=Unbounded("str"), rules=(DefaultRule(
            "hist_grid", lambda _f: True,
            lambda _f, r: f"min(max_active_clusters * {r['hist.ctas_per_sm']}, ceil(nvec / ({r['hist.threads']} * rounds)))",
            "derived", "grid-stride histogram sweep capped by launch-time SM count x hist.ctas_per_sm",
        ),)),
    )


def _extents_histogram(prog, fields):
    rows, cols = _dim_name(prog, "R"), _dim_name(prog, "C")
    bname = _dim_name(prog, "B")
    out = [
        ("R", rows, 1, "one vector: the program is CUB's DeviceHistogram::HistogramEven (a 1-D sample array)", 1),
        ("C", cols, 1, "any length: aligned body read by 128-bit vector loads, scalar head and tail"),
        ("B", bname, 1, "number of output bins (num_levels - 1)"),
    ]
    if fields["hist.mode"] == "global":
        out.append(("W", "W", 1, f"private per-CTA workspace: at least nctas * {bname} int32 counters"))
    return tuple(out)


# --------------------------------------------------------------------------- model_ops
def _model_op_name(facts) -> str:
    if facts.binding is not None and hasattr(facts.binding, "op_name"):
        return str(facts.binding.op_name)
    prog = facts.prog
    from ..graph.nodes import FamilyOp, ModelMacroOp

    for op in prog.ops:
        if isinstance(op, ModelMacroOp):
            return str(op.op_name)
        if isinstance(op, FamilyOp) and op.op_name == "model_op":
            return str(op.attr)
    from ..selection import select_kernel
    sel = select_kernel(prog, target=facts.tgt)
    if sel.binding is not None and hasattr(sel.binding, "op_name"):
        return str(sel.binding.op_name)
    raise AssertionError("model_ops family without a model_op node or binding")


def _schema_fields_model_ops(facts):
    from .schema import BoolDomain, DefaultRule, IntRange, PlanField, Unbounded
    op = _model_op_name(facts)
    if op in ("bf16_gemv", "gemv_residual"):
        threads = 32
        why_t = "1 warp (1 row/CTA, direct L1-cached x, 128-bit vectorized loads, 0 SMEM, 0 barrier) for non-RMS GEMV"
    elif op in ("rms_gemv", "rms_swiglu_gemv"):
        threads = 128
        why_t = "4 warps (4 rows/CTA, 128-bit vectorized loads + SMEM x) for fused-RMS GEMV"
    else:
        threads = 256
        why_t = "256 threads for element/row ops"
    return (
        PlanField("model.op", legal=Unbounded("str"), rules=(DefaultRule("model_op", lambda _f: True, op, "derived", "sleek.models BF16 transformer primitive"),)),
        PlanField("threads", legal=IntRange(32, 1024, step=32), rules=(DefaultRule("model_threads", lambda _f: True, threads, "derived", why_t),)),
        PlanField("grid", legal=Unbounded("str"), rules=(DefaultRule("model_grid", lambda _f: True, "(units, blocks_c, 1)", "derived", "dynamic runtime grid over tokens/rows and feature tiles"),)),
        PlanField("model.pdl", legal=BoolDomain(), omit_when_unpinned=True, rules=(DefaultRule(
            "model_pdl", lambda _f: True, False, "derived",
            "Blackwell Programmatic Dependent Launch (griddepcontrol wait + launch_dependents + use_pdl=True)",
        ),)),
    )


def _extents_model_ops(prog, fields):
    op = fields["model.op"]
    if op in ("bf16_gemv", "rms_gemv", "rms_swiglu_gemv", "gemv_residual"):
        return (("N", "N", 1, "any output feature dimension"),)
    if op == "argmax_step":
        return (("V", "V", 1, "any vocabulary size"),)
    return (("M", "R", 1, "any runtime token count"),)


# --------------------------------------------------------------------------- muon_arena
def _schema_fields_muon_arena(facts):
    from .schema import DefaultRule, IntRange, PlanField, Unbounded
    op = _family_op_attr(facts.prog, "muon_arena")
    if op in ("norm_last", "neuron_norm_last"):
        t_def, t_why = 32, "one warp per batch entry (stride-32 serial + XOR butterfly 1..16)"
        g_def, g_why = "(B, 1, 1)", "one warp CTA per batch entry"
    else:
        t_def, t_why = 256, "256 threads (8 warps) per CTA, exact 256-element chunk warp reduction order"
        g_def, g_why = "(blocks, B, 1)", "per-batch tile grid over arena elements"
    return (
        PlanField("muon.op", legal=Unbounded("str"), rules=(DefaultRule("muon_op", lambda _f: True, op, "derived", "Muon-H batched arena primitive mode"),)),
        PlanField("threads", legal=IntRange(32, 1024, step=32), rules=(DefaultRule("muon_threads", lambda _f: True, t_def, "derived", t_why),)),
        PlanField("grid", legal=Unbounded("str"), rules=(DefaultRule("muon_grid", lambda _f: True, g_def, "derived", g_why),)),
    )


def _extents_muon_arena(prog, fields):
    op = fields["muon.op"]
    out = [("M", "R", 1, "any batch size")]
    if op in ("elem_ema_partial", "elem_tentative_partial", "elem_tentative_norm", "elem_publish",
              "elem_publish_recompute", "tiled_tentative_norm", "tiled_publish_recompute",
              "pack", "neuron_norm_first"):
        out.append(("D4", "D4", 1, "4-word int64 arena descriptor [offset, stride, ri, transpose]", 4))
    if op in ("elem_tentative_partial", "elem_tentative_norm", "elem_publish", "elem_publish_recompute",
              "tiled_tentative_norm", "tiled_publish_recompute", "norm_last", "pack", "neuron_norm_last"):
        out.append(("K3", "K3", 1, "3-column norm/scalar buffer", 3))
    return tuple(out)


# --------------------------------------------------------------------------- radix_sort
def _schema_fields_radix_sort(facts):
    from ..graph.nodes import MapOp, StoreOp
    from .core import CARD
    from .schema import DefaultRule, IntRange, PlanField, Unbounded
    prog = facts.prog
    free_bodies = {}
    for op in prog.ops:
        if isinstance(op, MapOp) and not op.is_epilogue:
            free_bodies.update(op.bodies)
    stores = [op for op in prog.ops if isinstance(op, StoreOp)]
    has_vals = any(
        free_bodies[st.source].op == "out_slot" and free_bodies[st.source].attr == "values"
        for st in stores
    )
    if has_vals:
        key_name = free_bodies[stores[0].source].args[0].attr[1]
        v_width = next(
            (
                prog.values[nm].vtype.dtype.width
                for nm in prog.ir_input_order
                if prog.values[nm].role == "input"
                and prog.values[nm].vtype.shape == ("R", "C")
                and prog.values[nm].vid != key_name
            ),
            0,
        )
    else:
        v_width = 0
    default_i = 14 if v_width == 64 else (17 if v_width == 32 else 20)
    return (
        PlanField("radix_sort.threads", legal=IntRange(32, 1024, step=32), rules=(DefaultRule(
            "radix_sort_threads", lambda _f: True, 384, "measured",
            f"Onesweep pass threads per CTA (CUB SM120 default: 384; [ev:cub-families]; {CARD})",
            evidence_card=DEFAULT_CARD,
        ),)),
        PlanField("radix_sort.items", legal=Unbounded("pos_int"), rules=(DefaultRule(
            "radix_sort_items", lambda _f: True, default_i, "measured",
            f"items per thread for large-n Onesweep pass ({default_i}; [ev:cub-families]; {CARD})",
            evidence_card=DEFAULT_CARD,
        ),)),
        PlanField("radix_sort.tile", inputs=("radix_sort.threads", "radix_sort.items"), legal=Unbounded("pos_int"), rules=(DefaultRule(
            "radix_sort_tile", lambda _f: True, lambda _f, r: r["radix_sort.threads"] * r["radix_sort.items"],
            "derived", "elements per large-n Onesweep CTA tile",
        ),)),
        PlanField("threads", inputs=("radix_sort.threads",), legal=IntRange(32, 1024, step=32), rules=(DefaultRule(
            "radix_sort_threads_alias", lambda _f: True, lambda _f, r: r["radix_sort.threads"], "derived", "radix_sort.threads",
        ),)),
        PlanField("grid", inputs=("radix_sort.tile",), legal=Unbounded("str"), rules=(DefaultRule(
            "radix_sort_grid", lambda _f: True, lambda _f, r: f"ceil(C / {r['radix_sort.tile']})",
            "derived", "multi-kernel Onesweep PDL pipeline (single-tile <= 4096, 256x8 <= 2^18, 384xI above)",
        ),)),
    )


def _extents_radix_sort(prog, fields):
    rows, cols = _dim_name(prog, "R"), _dim_name(prog, "C")
    out = [
        ("R", rows, 1, "one 1-D vector to sort", 1),
        ("C", cols, 1, "any length (0..2^31-1): single-tile <= 4096, Onesweep PDL pipeline above"),
        ("WS", "WS", 1, f"Onesweep histogram/handoff/ticket workspace ({RS_WS_WORDS} int32 words)", RS_WS_WORDS),
        ("LB", "LB", 1, "Onesweep look-back word buffer: at least ceil(min(C, 2^28) / tile) * 256 int32 words"),
    ]
    return tuple(out)


# --------------------------------------------------------------------------- rope
def _schema_fields_rope(facts):
    from .schema import DefaultRule, IntRange, PlanField, Unbounded
    return (
        PlanField("rope.threads", legal=IntRange(32, 1024, step=32), rules=(DefaultRule(
            "rope_threads", lambda _f: True, 256, "derived", "one thread per interleaved (even, odd) pair",
        ),)),
        PlanField("threads", inputs=("rope.threads",), legal=IntRange(32, 1024, step=32), rules=(DefaultRule(
            "rope_threads_alias", lambda _f: True, lambda _f, r: r["rope.threads"], "derived", "rope.threads",
        ),)),
        PlanField("grid", legal=Unbounded("str"), rules=(DefaultRule(
            "rope_grid", lambda _f: True, "ceil(R * (C / 2) / 256)", "derived",
            "one thread per interleaved pair across M * (C / 2)",
        ),)),
    )


def _extents_rope(prog, fields):
    rows, cols = _dim_name(prog, "R"), _dim_name(prog, "C")
    return (
        ("R", rows, 1, "number of rows M = B * T (any >= 0; M % T == 0)"),
        ("C", cols, 2, "rotated column width ncols (even; multiple of head width D = 2 * H)"),
        ("T", "T", 1, "sequence length T of cos/sin tables"),
        ("H", "H", 1, "half head width D / 2 of cos/sin tables"),
    )


# --------------------------------------------------------------------------- scan
def _scan_op_of(prog):
    from ..graph.nodes import ScanOp

    for op in prog.ops:
        if isinstance(op, ScanOp):
            return op.scan_op
    return "add"


def _schema_fields_scan(facts):
    from .families import lookback_field_group
    from .schema import BoolDomain, ChoiceSet, DefaultRule, IntRange, PlanField
    return lookback_field_group(
        "scan",
        threads_desc="threads per CTA of the look-back scan (multiple of 32)",
        items_desc="items per thread per tile (16 gives zero bank conflicts on all 4 smem passes)",
        load_desc="128-bit vector loads/stores on full tiles when scan.items is a multiple of 4, else scalar",
        default_threads=lambda f: 128 if _scan_op_of(f.prog) in ("min", "max") else 256,
        default_delay_grid=256,
        extra_fields=(
            PlanField("scan.schedule", legal=ChoiceSet(("classic", "warpspeed")), omit_when_unpinned=True, rules=(DefaultRule(
                "scan_schedule_default", lambda _f: True, "classic", "derived",
                "scan schedule ('classic' or 'warpspeed' 1-D TMA bulk)",
            ),)),
            PlanField("scan.ws_stages", legal=IntRange(1, 8), omit_when_unpinned=True, rules=(DefaultRule(
                "scan_ws_stages_default", lambda _f: True, 2, "derived",
                "SMEM ring stages for warpspeed 1-D TMA bulk scan",
            ),)),
            PlanField("scan.pdl", legal=BoolDomain(), omit_when_unpinned=True, rules=(DefaultRule(
                "scan_pdl_default", lambda _f: True, False, "derived",
                "Blackwell PDL for warpspeed scan",
            ),)),
        ),
    )


# --------------------------------------------------------------------------- segmented_radix_sort
def _schema_fields_segmented_radix_sort(facts):
    from .core import CARD
    from .schema import DefaultRule, IntRange, PlanField, Unbounded
    return (
        PlanField("seg_radix_sort.threads", legal=IntRange(32, 1024, step=32), rules=(DefaultRule(
            "seg_radix_sort_threads", lambda _f: True, SEG_T, "measured",
            f"threads per CTA for SegmentedRadixSort ({SEG_T}; [ev:cub-families]; {CARD})",
            evidence_card=DEFAULT_CARD,
        ),)),
        PlanField("seg_radix_sort.items", legal=Unbounded("pos_int"), rules=(DefaultRule(
            "seg_radix_sort_items", lambda _f: True, SEG_I, "measured",
            f"items per thread for in-smem/staged tile ({SEG_I}; [ev:cub-families]; {CARD})",
            evidence_card=DEFAULT_CARD,
        ),)),
        PlanField("seg_radix_sort.tile", inputs=("seg_radix_sort.threads", "seg_radix_sort.items"), legal=Unbounded("pos_int"), rules=(DefaultRule(
            "seg_radix_sort_tile", lambda _f: True, lambda _f, r: r["seg_radix_sort.threads"] * r["seg_radix_sort.items"],
            "derived", "elements per in-smem/staged CTA tile (2048)",
        ),)),
        PlanField("threads", inputs=("seg_radix_sort.threads",), legal=IntRange(32, 1024, step=32), rules=(DefaultRule(
            "seg_radix_sort_threads_alias", lambda _f: True, lambda _f, r: r["seg_radix_sort.threads"], "derived", "seg_radix_sort.threads",
        ),)),
        PlanField("grid", legal=Unbounded("str"), rules=(DefaultRule(
            "seg_radix_sort_grid", lambda _f: True, "adaptive(S)", "derived",
            "warp-per-segment (mean<=32), Per-Segment Onesweep PDL (S<=2048, mean>=8192), or CTA-per-segment",
        ),)),
    )


def _extents_segmented_radix_sort(prog, fields):
    rows, cols = _dim_name(prog, "R"), _dim_name(prog, "C")
    return (
        ("R", rows, 1, "one 1-D concatenated key buffer", 1),
        ("C", cols, 1, "total elements across segments (0..2^31-1)"),
        ("S", "S", 1, "number of segments (len(seg_beg) == len(seg_end))"),
        ("WS", "WS", 1, "scratch workspace (overflow list or Per-Segment Onesweep bins/look-back)"),
    )


# --------------------------------------------------------------------------- windowed_pointer
def _schema_fields_windowed_pointer(facts):
    from .schema import ChoiceSet, DefaultRule, IntRange, PlanField, Unbounded
    op = _family_op_attr(facts.prog, "windowed_pointer")
    fields = [
        PlanField("pointer.op", legal=Unbounded("str"), rules=(DefaultRule(
            "pointer_op", lambda _f: True, op, "derived", "windowed causal pointer primitive",
        ),)),
    ]
    if is_tiled_op(op):
        mode, bq, bk, delta, is_dyn = parse_tiled_op(op)
        if facts.tgt.has("tcgen05"):
            tmem_cols = 64 if mode == "forward" else 256
            fields.extend([
                PlanField("mma_op", legal=ChoiceSet(("tcgen05.mma.cta_group::1.kind::f16",)), pinnable=False, rules=(DefaultRule(
                    "pointer_tcgen05_mma", lambda _f: True, "tcgen05.mma.cta_group::1.kind::f16", "derived",
                    "Blackwell datacenter tcgen05 cta_group=1 BF16/FP32 UMMA for tiled windowed pointer",
                ),)),
                PlanField("pointer.tile", legal=Unbounded("tuple"), rules=(DefaultRule(
                    "pointer_tile_tcgen05", lambda _f: True, (128, 64), "derived",
                    f"128x64x128 BF16/FP32 tcgen05 UMMA tile (9 warps, {delta} score adjoint)",
                ),)),
                PlanField("pointer.delta", legal=ChoiceSet(("bf16_pair", "bf16")), pinnable=False, rules=(DefaultRule(
                    "pointer_delta_tcgen05", lambda _f: True, delta, "derived",
                    "score adjoint precision (bf16_pair residual split or single bf16)",
                ),)),
                PlanField("tcgen05.tmem_cols", legal=ChoiceSet((64, 256)), pinnable=False, rules=(DefaultRule(
                    "pointer_tcgen05_tmem_cols", lambda _f: True, tmem_cols, "derived",
                    "TMEM columns: 64 for forward (tS); 256 for query/key (tS + tDS + tDQ/tDK)",
                ),)),
                PlanField("tcgen05.kv_stages", legal=ChoiceSet((2,)), pinnable=False, rules=(DefaultRule(
                    "pointer_tcgen05_kv_stages", lambda _f: True, 2, "derived",
                    "double-buffered PipelineAsyncUmma SMEM ring for streamed key/query tiles",
                ),)),
                PlanField("threads", legal=ChoiceSet((288,)), pinnable=False, rules=(DefaultRule(
                    "pointer_threads_288", lambda _f: True, 288, "derived",
                    "9 warps (4 epilogue + 1 tcgen05 MMA + 4 cp.async loader)",
                ),)),
                PlanField("grid", legal=Unbounded("str"), rules=(DefaultRule(
                    "pointer_grid_tcgen05", lambda _f: True, "(ceil(seq_len / 128), M // seq_len, 1)", "derived",
                    "2-D grid over 128-row tiles per sequence",
                ),)),
            ])
            return tuple(fields)
        threads = (bq // 16) * 32
        owned_rows = bk if mode == "key" else bq
        if not is_dyn:
            fields.extend([
                PlanField("pointer.tile", legal=Unbounded("tuple"), rules=(DefaultRule(
                    "pointer_tile_32", lambda _f: True, (32, 32), "derived",
                    "32x32 BF16/FP32 warp-MMA tile (2 warps, bf16_pair score adjoint)",
                ),)),
                PlanField("threads", legal=IntRange(32, 1024, step=32), rules=(DefaultRule(
                    "pointer_threads_64", lambda _f: True, 64, "derived",
                    "2 warps (64 threads) per CTA for 32x32 warp-MMA tiled pointer",
                ),)),
                PlanField("grid", legal=Unbounded("str"), rules=(DefaultRule(
                    "pointer_grid_32", lambda _f: True, "(ceil(seq_len / 32), M // seq_len, 1)", "derived",
                    "2-D grid over 32-row tiles per sequence",
                ),)),
            ])
        else:
            fields.extend([
                PlanField("pointer.tile", legal=Unbounded("tuple"), rules=(DefaultRule(
                    "pointer_tile_dyn", lambda _f: True, (bq, bk), "derived",
                    f"{bq}x{bk} BF16/FP32 warp-MMA tile ({bq // 16} warps, {delta} score adjoint)",
                ),)),
                PlanField("threads", legal=IntRange(32, 1024, step=32), rules=(DefaultRule(
                    "pointer_threads_dyn", lambda _f: True, threads, "derived",
                    f"{bq // 16} warps ({threads} threads) per CTA for {bq}x{bk} warp-MMA tiled pointer",
                ),)),
                PlanField("grid", legal=Unbounded("str"), rules=(DefaultRule(
                    "pointer_grid_dyn", lambda _f: True, f"(ceil(seq_len / {owned_rows}), M // seq_len, 1)", "derived",
                    f"2-D grid over {owned_rows}-row tiles per sequence",
                ),)),
            ])
    else:
        fields.extend([
            PlanField("threads", legal=IntRange(32, 1024, step=32), rules=(DefaultRule(
                "pointer_threads_128", lambda _f: True, 128, "derived",
                "4 warps (128 threads) per CTA: one warp per row or 128 cols for sink merge",
            ),)),
            PlanField("grid", legal=Unbounded("str"), rules=(DefaultRule(
                "pointer_grid_scalar", lambda _f: True,
                "(1, 1, 1)" if op == "merge" else "(ceil(M / 4), 1, 1)", "derived",
                "single CTA column reduction for merge; 4 rows per CTA for forward/query/key",
            ),)),
        ])
    return tuple(fields)


def _extents_windowed_pointer(prog, fields):
    op = fields["pointer.op"]
    mode_base = parse_tiled_op(op)[0] if is_tiled_op(op) else op
    out = [("M", "R", 1, "any token count M")]
    if mode_base in ("forward", "query", "key"):
        out.append(("D256", "D256", 1, "concatenated Q||K width 256 (d=128)", 256))
        out.append(("K4", "K4", 1, "4-column pointer statistics [lse, mlse, sink_score, eligible]", 4))
    if mode_base in ("forward", "query", "merge"):
        out.append(("D128", "D128", 1, "d=128 sink/partial width", 128))
    if mode_base in ("query", "key"):
        out.append(("K2", "K2", 1, "2-column posterior [u, v]", 2))
    return tuple(out)


# --------------------------------------------------------------------------- Look-back family plan helpers
def _lookback_schema_fn(prefix: str, **kwargs):
    def _fn(_facts):
        from .families import lookback_field_group
        return lookback_field_group(prefix, **kwargs)
    return _fn


def _register_bykey_plan(name: str, row_desc: str, *, default_threads: int = 256, default_items: int = 16) -> None:
    register_plan(FamilyPlanSpec(
        name=name,
        schema_fields_fn=_lookback_schema_fn(
            name,
            threads_desc=f"threads per CTA of the look-back {name} (multiple of 32)",
            items_desc="items per thread per tile (multiple of 4 gives 128-bit vector loads)",
            load_desc=f"128-bit vector loads on full tiles when {name}.items is a multiple of 4, else scalar",
            default_threads=default_threads,
            default_items=default_items,
            default_first_ns=70,
            default_spin_ns=64,
            default_delay_grid=256,
        ),
        extents_fn=lambda prog, fields, nm=name, rd=row_desc: lookback_extent_rules(
            nm, prog, fields, row_desc=rd, words_per_tile=2,
        ),
        row_stride_bytes=0,
    ))


# --------------------------------------------------------------------------- Register all 26 families
register_plan(FamilyPlanSpec("anvil_bank", _schema_fields_anvil_bank, _extents_anvil_bank, 0))
register_plan(FamilyPlanSpec("attention", None, _extents_attention, 0))
register_plan(FamilyPlanSpec("batched_dual_quantize", _schema_fields_batched_dual, _extents_batched_dual, 0))
register_plan(FamilyPlanSpec("batched_topk", _schema_fields_batched_topk, _extents_batched_topk, 0))
register_plan(FamilyPlanSpec("batched_transpose", _schema_fields_batched_transpose, _extents_batched_transpose, 0))
register_plan(FamilyPlanSpec("dion_bank", _schema_fields_dion_bank, _extents_dion_bank, 0))
register_plan(FamilyPlanSpec("doc_bounds", _schema_fields_doc_bounds, _extents_doc_bounds, 0))
register_plan(FamilyPlanSpec("eos_segments", _schema_fields_eos_segments, _extents_eos_segments, 0))
register_plan(FamilyPlanSpec("grouped_gemm", _schema_fields_grouped_gemm, _extents_grouped_gemm, 0))
register_plan(FamilyPlanSpec("health_merge", _schema_fields_health_merge, _extents_health_merge, 0))
register_plan(FamilyPlanSpec("health_scan", _schema_fields_health_scan, _extents_health_scan, 0))
register_plan(FamilyPlanSpec("histogram", _schema_fields_histogram, _extents_histogram, 0))
register_plan(FamilyPlanSpec("model_ops", _schema_fields_model_ops, _extents_model_ops, 0))
register_plan(FamilyPlanSpec("muon_arena", _schema_fields_muon_arena, _extents_muon_arena, 0))
register_plan(FamilyPlanSpec("radix_sort", _schema_fields_radix_sort, _extents_radix_sort, 0))
register_plan(FamilyPlanSpec("rope", _schema_fields_rope, _extents_rope, 0))
register_plan(FamilyPlanSpec(
    "scan",
    _schema_fields_scan,
    lambda prog, fields: lookback_extent_rules(
        "scan", prog, fields,
        row_desc="one vector: the program is CUB's device scan (a row of any length)",
    ),
    0,
))
register_plan(FamilyPlanSpec("segmented_radix_sort", _schema_fields_segmented_radix_sort, _extents_segmented_radix_sort, 0))
register_plan(FamilyPlanSpec(
    "select",
    _lookback_schema_fn(
        "select",
        threads_desc="threads per CTA of the look-back select/partition (multiple of 32)",
        items_desc="items per thread per tile (16 gives zero bank conflicts on smem load/transpose)",
        load_desc="128-bit vector loads on full tiles when select.items is a multiple of 4, else scalar",
    ),
    lambda prog, fields: lookback_extent_rules(
        "select", prog, fields,
        row_desc="one vector: the program is CUB's device select / partition (a row of any length)",
    ),
    0,
))
register_plan(FamilyPlanSpec(
    "ubk",
    _lookback_schema_fn(
        "ubk",
        threads_desc="threads per CTA of the look-back unique_by_key (multiple of 32)",
        items_desc="items per thread per tile (16 gives zero bank conflicts on smem transpose)",
        load_desc="128-bit vector loads on full tiles when ubk.items is a multiple of 4, else scalar",
    ),
    lambda prog, fields: lookback_extent_rules(
        "ubk", prog, fields,
        row_desc="one vector: the program is CUB's DeviceSelect::UniqueByKey (a row of any length)",
        words_per_tile=1,
    ),
    0,
))
register_plan(FamilyPlanSpec(
    "three_way",
    _lookback_schema_fn(
        "three_way",
        threads_desc="threads per CTA of the look-back three-way partition (multiple of 32)",
        items_desc="items per thread per tile (16 gives zero bank conflicts on smem transpose)",
        load_desc="128-bit vector loads on full tiles when three_way.items is a multiple of 4, else scalar",
        default_first_ns=70,
        default_spin_ns=64,
        default_delay_grid=256,
    ),
    lambda prog, fields: lookback_extent_rules(
        "three_way", prog, fields,
        row_desc="one vector: the program is CUB's DevicePartition::If 3-way (a row of any length)",
        words_per_tile=2,
    ),
    0,
))
_register_bykey_plan(
    "rle",
    "one vector: the program is CUB's DeviceRunLengthEncode::Encode (a row of any length)",
    default_threads=128,
    default_items=16,
)
_register_bykey_plan(
    "ntr",
    "one vector: the program is CUB's DeviceRunLengthEncode::NonTrivialRuns (a row of any length)",
    default_items=16,
)
_register_bykey_plan(
    "rbk",
    "one vector: the program is CUB's DeviceReduce::ReduceByKey (a row of any length)",
    default_items=16,
)
_register_bykey_plan(
    "sbk",
    "one vector: the program is CUB's DeviceScan::ScanByKey (a row of any length)",
    default_items=16,
)
register_plan(FamilyPlanSpec("windowed_pointer", _schema_fields_windowed_pointer, _extents_windowed_pointer, 0))
