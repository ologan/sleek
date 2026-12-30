# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarative PlanSchema for all non-GEMM families (map, row, reduction, and registered families).

Replaces ``families/plan.py`` and all imperative ``put()`` calls across the 25 non-GEMM families
. Pure Python (Layer L0).
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

from .. import expr as _expr
from ..base import CARDS, DEFAULT_CARD, TARGETS, EmitError, default_card_for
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
)


@dataclass(frozen=True)
class FamilyFacts:
    prog: Any
    core: Any
    tgt: Any
    card_key: str
    card_name: str
    fam: str
    core_hash: str | None
    mx: bool
    is_dual_mx: bool
    is_colimg: bool
    widest: int
    has_colreds: bool
    has_cta_store: bool
    has_row_threads: bool
    spec: Any  # FamilySpec | None
    binding: Any = None
    is_dyn_colcols: bool = False


# --------------------------------------------------------------------------- Shared look-back field group
def lookback_field_group(
    prefix: str,
    *,
    threads_desc: str,
    items_desc: str,
    load_desc: str,
    default_threads: int | Any = 256,
    default_items: int | Any = 16,
    default_first_ns: int = 450,
    default_spin_ns: int = 128,
    default_delay_grid: int = 128,
    extra_fields: tuple[PlanField, ...] = (),
) -> tuple[PlanField, ...]:
    """Declarative PlanField tuple for decoupled look-back families (scan, select, bykey, partition3)."""
    from .core import CARD

    def _d_thr(f: FamilyFacts, _r: dict[str, Any]) -> int:
        return int(default_threads(f)) if callable(default_threads) else int(default_threads)

    def _d_items(f: FamilyFacts, _r: dict[str, Any]) -> int:
        return int(default_items(f)) if callable(default_items) else int(default_items)

    return (
        PlanField(
            f"{prefix}.threads",
            legal=IntRange(64, 1024, step=32),
            legal_hint=f"{prefix}.threads {default_threads if not callable(default_threads) else 256}",
            rules=(DefaultRule(
                f"{prefix}_threads_default", lambda _f: True, _d_thr, "measured",
                f"{threads_desc} ([ev:cub-families]; {CARD})", evidence_card=DEFAULT_CARD,
            ),),
        ),
        PlanField(
            f"{prefix}.items",
            legal=Unbounded("pos_int"),
            legal_hint=f"{prefix}.items {default_items if not callable(default_items) else 16}",
            rules=(DefaultRule(
                f"{prefix}_items_default", lambda _f: True, _d_items, "measured",
                f"{items_desc} ([ev:cub-families]; {CARD})", evidence_card=DEFAULT_CARD,
            ),),
        ),
        PlanField(
            f"{prefix}.vec",
            inputs=(f"{prefix}.items",),
            legal=ChoiceSet((1, 4)),
            rules=(DefaultRule(
                f"{prefix}_vec_derived", lambda _f: True,
                lambda _f, r: 4 if r[f"{prefix}.items"] % 4 == 0 else 1,
                "derived", load_desc,
            ),),
        ),
        PlanField(
            f"{prefix}.tile",
            inputs=(f"{prefix}.threads", f"{prefix}.items"),
            legal=Unbounded("pos_int"),
            rules=(DefaultRule(
                f"{prefix}_tile_derived", lambda _f: True,
                lambda _f, r: r[f"{prefix}.threads"] * r[f"{prefix}.items"],
                "derived", f"elements per CTA tile ({prefix}.threads * {prefix}.items)",
            ),),
        ),
        PlanField(
            f"{prefix}.first_ns",
            legal=Unbounded("int"),
            rules=(DefaultRule(
                f"{prefix}_first_ns_default", lambda _f: True, default_first_ns, "measured",
                f"nanosleep before the first look-back window (SM120 L2 write latency; [ev:cub-families]; {CARD})",
                evidence_card=DEFAULT_CARD,
            ),),
        ),
        PlanField(
            f"{prefix}.spin_ns",
            legal=Unbounded("int"),
            rules=(DefaultRule(
                f"{prefix}_spin_ns_default", lambda _f: True, default_spin_ns, "measured",
                f"nanosleep after each not-ready look-back poll ([ev:cub-families]; {CARD})",
                evidence_card=DEFAULT_CARD,
            ),),
        ),
        PlanField(
            f"{prefix}.delay_grid",
            legal=Unbounded("int"),
            rules=(DefaultRule(
                f"{prefix}_delay_grid_default", lambda _f: True, default_delay_grid, "measured",
                f"minimum tile count at which look-back sleeps run ({default_delay_grid}: skips nanosleep on small grids; [ev:cub-families]; {CARD})",
                evidence_card=DEFAULT_CARD,
            ),),
        ),
        PlanField(
            f"{prefix}.watchdog",
            legal=BoolDomain(),
            omit_when_unpinned=True,
            rules=(DefaultRule(f"{prefix}_watchdog_default", lambda _f: True, False, "derived", ""),),
        ),
        PlanField(
            f"{prefix}.watchdog_cycles",
            legal=Unbounded("pos_int"),
            omit_when_unpinned=True,
            rules=(DefaultRule(f"{prefix}_watchdog_cycles_default", lambda _f: True, 500_000_000, "derived", ""),),
        ),
        PlanField(
            f"{prefix}.withhold_tile",
            legal=Unbounded("int"),
            omit_when_unpinned=True,
            rules=(DefaultRule(f"{prefix}_withhold_tile_default", lambda _f: True, 0, "derived", ""),),
        ),
        PlanField(
            "threads",
            inputs=(f"{prefix}.threads",),
            legal=IntRange(32, 1024, step=32),
            rules=(DefaultRule(
                f"{prefix}_threads_alias", lambda _f: True, lambda _f, r: r[f"{prefix}.threads"],
                "derived", f"{prefix}.threads",
            ),),
        ),
        PlanField(
            "grid",
            inputs=(f"{prefix}.tile",),
            legal=Unbounded("str"),
            rules=(DefaultRule(
                f"{prefix}_grid_derived", lambda _f: True, lambda _f, r: f"ceil(C / {r[f'{prefix}.tile']})",
                "derived", "one CTA per tile in blockIdx order (decoupled look-back)",
            ),),
        ),
    ) + tuple(extra_fields)


# --------------------------------------------------------------------------- Contract rule validation helper
def _check_contract_rule(v: Any, _f: Any, _r: dict[str, Any]) -> str | None:
    parts = str(v).split("+")
    if parts[0] not in _expr.CONTRACT or parts[1:] not in ([], ["sub"]):
        return f"contract = {v!r}"
    return None


# --------------------------------------------------------------------------- Core family field groups
def _map_fields(facts: FamilyFacts) -> tuple[PlanField, ...]:
    if facts.is_dual_mx:
        return (
            PlanField("dual.tile_r", legal=ChoiceSet((32,)), rules=(DefaultRule(
                "dual_tile_r", lambda _f: True, 32, "derived", "rows per 32x128 DualTile CTA (one column MX8 scale block)",
            ),)),
            PlanField("dual.tile_c", legal=ChoiceSet((128,)), rules=(DefaultRule(
                "dual_tile_c", lambda _f: True, 128, "derived", "columns per 32x128 DualTile CTA (four 32-element row MX8 scale blocks)",
            ),)),
            PlanField("threads", legal=ChoiceSet((128,)), rules=(DefaultRule(
                "dual_threads", lambda _f: True, 128, "derived", "128 threads (4 warps) per 32x128 DualTile CTA",
            ),)),
            PlanField("grid", legal=Unbounded("str"), rules=(DefaultRule(
                "dual_grid", lambda _f: True, "R / 32 * ceil(C / 128)", "derived",
                "one 128-thread CTA per 32x128 tile (8 KiB BF16 smem transpose)",
            ),)),
        )
    if facts.is_colimg:
        return (
            PlanField("elems_per_thread", legal=ChoiceSet((8,)), rules=(DefaultRule(
                "colimg_ept", lambda _f: True, 8, "derived", "8 adjacent columns per thread: one 16-byte load per input row",
            ),)),
            PlanField("threads", legal=IntRange(32, 1024, step=32), rules=(DefaultRule(
                "colimg_threads", lambda _f: True, 256, "arbitrary", "any multiple of 32 computes the same bits",
            ),)),
            PlanField("col.lanes", legal=ChoiceSet((4,)), rules=(DefaultRule(
                "colimg_lanes", lambda _f: True, 4, "derived",
                "four lanes share a 32-row block of 8 columns: each reads 8 rows, the maxima meet in "
                "two butterfly steps (offsets 1, 2: NaN-propagating, so any order)",
            ),)),
            PlanField("grid", inputs=("threads",), legal=Unbounded("str"), rules=(DefaultRule(
                "colimg_grid", lambda _f: True, lambda _f, r: f"ceil(R / 32 * C / 8 * 4 / {r['threads']})",
                "derived", "four lanes per (32-row block, 8 columns)",
            ),)),
            PlanField(
                "map.cols",
                legal=Unbounded("pos_int"),
                omit_when_unpinned=True,
                extra_check=lambda v, _f, _r: (
                    None if isinstance(v, int) and not isinstance(v, bool) and v > 0 and v % 8 == 0
                    else f"map.cols = {v!r}: a positive multiple of 8"
                ),
                legal_hint="map.cols a multiple of 8",
                rules=(DefaultRule("colimg_map_cols", lambda _f: True, None, "derived", ""),),
            ),
        )
    e_def = 32 if facts.mx else 128 // facts.widest
    e_why = (
        "one 32-element MX8 block per thread (its maximum, scale and codes in one thread)"
        if facts.mx else "16 bytes of the widest input per thread: one vector load per input"
    )
    return (
        PlanField("elems_per_thread", legal=Unbounded("pos_int"), rules=(DefaultRule(
            "map_ept", lambda _f: True, e_def, "derived", e_why,
        ),)),
        PlanField("threads", legal=IntRange(32, 1024, step=32), rules=(DefaultRule(
            "map_threads", lambda _f: True, 256, "arbitrary",
            "fuse's MapKernel block (any multiple of 32 computes the same bits)",
        ),)),
        PlanField("grid", inputs=("elems_per_thread", "threads"), legal=Unbounded("str"), rules=(DefaultRule(
            "map_grid", lambda _f: True,
            lambda _f, r: f"ceil(R * C / ({r['elems_per_thread']} * {r['threads']}))",
            "derived", "one thread per element group of every row",
        ),)),
        PlanField(
            "map.cols",
            inputs=("elems_per_thread",),
            legal=Unbounded("pos_int"),
            omit_when_unpinned=True,
            extra_check=lambda v, _f, r: (
                None if isinstance(v, int) and not isinstance(v, bool) and v > 0 and v % r["elems_per_thread"] == 0
                else f"map.cols = {v!r}: a positive multiple of elems_per_thread ({r['elems_per_thread']})"
            ),
            legal_hint=f"map.cols a multiple of {e_def}",
            rules=(DefaultRule("map_cols", lambda _f: True, None, "derived", ""),),
        ),
        PlanField(
            "map.contract",
            legal=Unbounded("str"),
            omit_when_unpinned=True,
            extra_check=_check_contract_rule,
            legal_hint=f"one of {_expr.CONTRACT}, each also as 'left+sub' / 'right+sub' (a subtraction of a product too)",
            rules=(DefaultRule("map_contract", lambda _f: True, None, "derived", ""),),
        ),
        PlanField(
            "map.tail",
            legal=Unbounded("bool"),
            omit_when_unpinned=True,
            extra_check=lambda v, _f, _r: None if isinstance(v, bool) else f"map.tail = {v!r}: True or False",
            legal_hint="map.tail True (predicated tail + strided-view alignment fallback)",
            rules=(DefaultRule("map_tail", lambda _f: True, False, "derived", ""),),
        ),
        PlanField(
            "map.clamp_index",
            legal=Unbounded("bool"),
            omit_when_unpinned=True,
            extra_check=lambda v, _f, _r: None if isinstance(v, bool) else f"map.clamp_index = {v!r}: True or False",
            legal_hint="map.clamp_index True (clamp gather indices into [0, V))",
            rules=(DefaultRule("map_clamp_index", lambda _f: True, False, "derived", ""),),
        ),
    )


def _gemv_fields(facts: FamilyFacts) -> tuple[PlanField, ...]:
    """Declarative PlanField schema for the first-class CuTe BF16 ``gemv`` family."""
    return (
        PlanField(
            "schedule",
            legal=ChoiceSet(("gemv",)),
            omit_when_unpinned=True,
            rules=(DefaultRule("gemv_schedule_default", lambda _f: True, "gemv", "derived", ""),),
        ),
        PlanField(
            "gemv.b_tile",
            legal=ChoiceSet((1, 4, 8)),
            legal_hint="gemv.b_tile in {1, 4, 8}",
            rules=(DefaultRule(
                "gemv_b_tile_default", lambda _f: True, 1, "derived",
                "tokens per row-group tile (1 for single-token decode; 4 or 8 for multi-token weight reuse)",
            ),),
        ),
        PlanField(
            "gemv.warps_per_row",
            legal=ChoiceSet((1, 2, 4)),
            legal_hint="gemv.warps_per_row in {1, 2, 4}",
            rules=(DefaultRule(
                "gemv_wpr_default", lambda _f: True, 1, "derived",
                "warps collaborating on one output row within a 128-thread CTA (deterministic SMEM warp-order merge when > 1)",
            ),),
        ),
        PlanField(
            "gemv.lanes_per_row",
            inputs=("gemv.warps_per_row",),
            legal=ChoiceSet((8, 16, 32)),
            extra_check=lambda v, _f, r: (
                None if (v == 32 or r["gemv.warps_per_row"] == 1)
                else f"gemv.lanes_per_row = {v!r} requires gemv.warps_per_row == 1 (got {r['gemv.warps_per_row']})"
            ),
            legal_hint="gemv.lanes_per_row in {8, 16, 32} (sub-warp < 32 requires warps_per_row == 1)",
            rules=(DefaultRule(
                "gemv_lpr_default", lambda _f: True, 32, "derived",
                "lanes per output row (32 full-warp or 8/16 sub-warp butterfly for small-K rows)",
            ),),
        ),
        PlanField(
            "gemv.v8_256b",
            inputs=("gemv.b_tile", "gemv.warps_per_row", "gemv.lanes_per_row"),
            legal=BoolDomain(),
            extra_check=lambda v, f, r: (
                None if (not v or (f.tgt.is_sm10x and r["gemv.b_tile"] == 1 and r["gemv.warps_per_row"] == 1 and r["gemv.lanes_per_row"] == 32))
                else "gemv.v8_256b=True requires an SM10x target with b_tile=1, warps_per_row=1, lanes_per_row=32"
            ),
            legal_hint="gemv.v8_256b True on SM10x with b_tile=1, warps_per_row=1, lanes_per_row=32",
            rules=(DefaultRule(
                "gemv_v8_256b_default",
                lambda _f: True,
                lambda f, r: bool(
                    f.tgt.is_sm10x
                    and r["gemv.b_tile"] == 1
                    and r["gemv.warps_per_row"] == 1
                    and r["gemv.lanes_per_row"] == 32
                ),
                "derived",
                "SM10x 256-bit ld.global.nc.L2::256B.v8.b32 fast path when K % 16 == 0 and 32B-aligned",
            ),),
        ),
        PlanField(
            "gemv.pdl",
            legal=BoolDomain(),
            rules=(DefaultRule(
                "gemv_pdl_default", lambda _f: True, lambda f, _r: bool(f.tgt.has("pdl")), "derived",
                "Programmatic Dependent Launch (unconditional entry griddepcontrol.wait + post-store launch_dependents)",
            ),),
        ),
        PlanField(
            "threads",
            legal=ChoiceSet((128,)),
            pinnable=False,
            rules=(DefaultRule("gemv_threads_derived", lambda _f: True, 128, "derived", "4 warps (128 threads) per CTA"),),
        ),
        PlanField(
            "grid",
            inputs=("gemv.b_tile", "gemv.warps_per_row", "gemv.lanes_per_row"),
            legal=Unbounded("str"),
            pinnable=False,
            rules=(DefaultRule(
                "gemv_grid_derived", lambda _f: True,
                lambda _f, r: f"(ceil(N / {128 // (r['gemv.warps_per_row'] * r['gemv.lanes_per_row'])}), ceil(M / {r['gemv.b_tile']}), 1)",
                "derived", "output-row blocks along X, token-tile blocks along Y",
            ),),
        ),
    )


def _row_or_reduction_fields(facts: FamilyFacts) -> tuple[PlanField, ...]:
    out: list[PlanField] = []
    if facts.has_row_threads:
        out.extend([
            PlanField(
                "row.threads",
                legal=IntRange(64, 1024, step=32),
                legal_hint="row.threads 256",
                rules=(
                    DefaultRule("row_threads_grouped", lambda f: len(f.prog.shape_dims) == 3, 256, "derived", "256 threads per CTA for grouped 3-D row norm"),
                    DefaultRule("row_threads_default", lambda _f: True, 128, "derived", ""),
                ),
            ),
            PlanField("rows_per_cta", legal=ChoiceSet((1,)), rules=(DefaultRule(
                "row_rpc_cta", lambda _f: True, 1, "derived", "one CTA per row",
            ),)),
            PlanField("threads", inputs=("row.threads",), legal=IntRange(64, 1024, step=32), rules=(DefaultRule(
                "row_threads_alias", lambda _f: True, lambda _f, r: r["row.threads"],
                "derived", "row.threads: the CTA's threads share the row",
            ),)),
            PlanField("row.stream", legal=BoolDomain(), omit_when_unpinned=True, rules=(DefaultRule(
                "row_stream_default", lambda _f: True, False, "derived", "",
            ),)),
            PlanField("reduce.slots", legal=BoolDomain(), omit_when_unpinned=True, rules=(DefaultRule(
                "reduce_slots_default", lambda _f: True, False, "derived", "",
            ),)),
            PlanField(
                "reduce.tile",
                inputs=("row.stream",),
                legal=Unbounded("pos_int"),
                omit_when_unpinned=True,
                extra_check=lambda v, _f, r: (
                    None if isinstance(v, int) and not isinstance(v, bool) and v >= 2 and (v & (v - 1)) == 0 and r.get("row.stream")
                    else f"reduce.tile = {v!r}: a power of two, with row.stream"
                ),
                legal_hint="reduce.tile 16, row.stream True",
                rules=(DefaultRule("reduce_tile_default", lambda _f: True, None, "derived", ""),),
            ),
            PlanField(
                "reduce.ctas",
                inputs=("reduce.tile",),
                applies_to=lambda f: f.has_cta_store,
                legal=BoolDomain(),
                rules=(DefaultRule(
                    "reduce_ctas_derived", lambda _f: True, True, "derived",
                    "a per-CTA store: the launch has as many CTAs as the output has elements; CTA b folds the "
                    "tiles b, b + G, b + 2G, ... (the strip-mining of CUB's DeviceReduce)",
                ),),
            ),
        ])
    else:
        out.extend([
            PlanField("rows_per_cta", legal=Unbounded("pos_int"), rules=(DefaultRule(
                "row_rpc_default", lambda _f: True, 4, "arbitrary",
                "fuse's RowKernel: four warps, one row each (sets no bits: a warp owns its row)",
            ),)),
            PlanField("threads", inputs=("rows_per_cta",), legal=IntRange(32, 1024, step=32), pinnable=False, rules=(DefaultRule(
                "row_threads_derived", lambda _f: True, lambda _f, r: 32 * r["rows_per_cta"],
                "derived", "one warp per row",
            ),)),
        ])

    out.extend([
        PlanField("reduce.vec", legal=Unbounded("pos_int"), rules=(DefaultRule(
            "reduce_vec_default", lambda _f: True, 1, "derived",
            "lane l takes the row's elements l, l + 32, ... one at a time (fuse's order, modelled exactly by the interpreter)",
        ),)),
        PlanField("reduce.butterfly", legal=ChoiceSet(("down", "up", "xor")), rules=(DefaultRule(
            "reduce_butterfly_default", lambda _f: True, "down", "arbitrary",
            "the lanes combine at offsets 16, 8, 4, 2, 1 (fuse's)",
        ),)),
        PlanField(
            "reduce.contract",
            inputs=("reduce.vec",),
            legal=ChoiceSet(("fma", "dsl")),
            rules=(DefaultRule(
                "reduce_contract_derived", lambda _f: True,
                lambda _f, r: "fma" if r["reduce.vec"] == 1 else "dsl",
                "derived",
                lambda _f, _v, r: (
                    "a product feeding a row sum is one fma.rn.f32 (cute.math.fma): one rounding, emitted, not left to the compiler"
                    if r["reduce.vec"] == 1 else
                    "a chunk's products are reduced by the DSL's TensorSSA.reduce: their contraction is left to the compiler"
                ),
            ),),
        ),
        PlanField(
            "reduce.serial",
            inputs=("reduce.vec",),
            legal=BoolDomain(),
            omit_when_unpinned=True,
            extra_check=lambda v, _f, r: (
                None if (v is True and r["reduce.vec"] > 1)
                else "reduce.serial needs reduce.vec > 1 and the value True"
            ),
            legal_hint="reduce.vec 8 with reduce.serial True",
            rules=(DefaultRule("reduce_serial_default", lambda _f: True, False, "derived", ""),),
        ),
        PlanField(
            "row.contract",
            legal=Unbounded("str"),
            omit_when_unpinned=True,
            extra_check=_check_contract_rule,
            legal_hint=f"one of {_expr.CONTRACT}, each also as 'left+sub' / 'right+sub'",
            rules=(DefaultRule("row_contract_default", lambda _f: True, None, "derived", ""),),
        ),
        PlanField("row.rows_per_warp", legal=Unbounded("pos_int"), omit_when_unpinned=True, rules=(DefaultRule(
            "row_rpw_default", lambda _f: True, 1, "derived", "",
        ),)),
    ])
    if facts.is_colimg:
        out.append(PlanField("row.mx", legal=Unbounded("str"), rules=(DefaultRule(
            "row_mx_derived", lambda _f: True, "CTA of 32 rows", "derived",
            "the column image is coded from the CTA's 32 staged rows (shared memory, "
            "16-byte groups XOR-swizzled by eight-row groups); the row image by the four lanes holding a 32-element block",
        ),)))
    if facts.has_colreds:
        out.extend([
            PlanField("colred.rows_per_warp", legal=Unbounded("pos_int"), rules=(DefaultRule(
                "colred_rpw_default", lambda _f: True, 1, "arbitrary",
                "each warp walks this many rows in turn, adding the value of each chunk into its lane's column accumulators (the order of the sum over rows)",
            ),)),
            PlanField(
                "colred.partial",
                legal=ChoiceSet(("cta", "warp", "cols")),
                omit_when_unpinned=True,
                legal_hint="colred.partial 'warp': one partial row per warp, merged in groups of 8 warps; 'cols': the CTA's warps split the columns, one partial row per CTA",
                rules=(DefaultRule("colred_partial_default", lambda _f: True, "cta", "derived", ""),),
            ),
            PlanField("colred.unroll", legal=Unbounded("int"), omit_when_unpinned=True, rules=(DefaultRule(
                "colred_unroll_default", lambda _f: True, 0, "derived", "",
            ),)),
            PlanField("colred.merge_cols", legal=Unbounded("pos_int"), rules=(
                DefaultRule(
                    "colred_merge_cols_sm100f",
                    lambda f: f.tgt.is_sm10x and not f.is_dyn_colcols,
                    8, "arbitrary",
                    "the second launch on sm_100f: 8 columns per CTA (4x grid width across 148 SMs; 0 bit diffs)",
                ),
                DefaultRule(
                    "colred_merge_cols", lambda _f: True, 32, "arbitrary",
                    "the second launch: columns per CTA (one per lane)",
                ),
            )),
            PlanField("colred.merge_slices", legal=Unbounded("pos_int"), rules=(DefaultRule(
                "colred_merge_slices", lambda _f: True, 8, "arbitrary",
                "the second launch: row slices per CTA: slice s sums partials s, s + 8, ... in turn, the slices then add in order",
            ),)),
            PlanField(
                "colred.col_tile",
                inputs=("colred.partial", "row.cols", "threads"),
                legal=Unbounded("int"),
                omit_when_unpinned=not (facts.tgt.is_sm10x and facts.is_dyn_colcols),
                extra_check=lambda v, _f, r: (
                    None if isinstance(v, int) and not isinstance(v, bool) and (
                        v == 0
                        or (v > 0 and v % r["threads"] == 0 and r.get("colred.partial") == "cols" and r.get("row.cols") is None)
                    )
                    else f"colred.col_tile = {v!r}: 0 or a positive multiple of threads ({r['threads']}) with colred.partial 'cols' and dynamic row.cols"
                ),
                legal_hint="colred.col_tile 0 or a positive multiple of threads (e.g. 128) with colred.partial 'cols' and dynamic row.cols",
                rules=(
                    DefaultRule(
                        "colred_col_tile_sm100f",
                        lambda f: f.tgt.is_sm10x,
                        lambda _f, r: (
                            ((128 + r["threads"] - 1) // r["threads"]) * r["threads"]
                            if (r.get("colred.partial") == "cols" and r.get("row.cols") is None)
                            else 0
                        ),
                        "derived",
                        "columns per CTA tile in stage-1 dynamic-width column reduction on sm_100f (parallelises across SMs along N)",
                    ),
                    DefaultRule(
                        "colred_col_tile_default",
                        lambda _f: True,
                        0,
                        "derived",
                        "",
                    ),
                ),
            ),
        ])

    out.append(PlanField(
        "row.cols",
        inputs=("reduce.vec",),
        legal=AnyOf((ChoiceSet((None,)), Unbounded("pos_int"))),
        extra_check=lambda v, _f, r: (
            None if v is None or (isinstance(v, int) and not isinstance(v, bool) and v > 0 and v % r["reduce.vec"] == 0)
            else f"row.cols = {v!r}: a positive multiple of reduce.vec ({r['reduce.vec']})"
        ),
        legal_hint="row.cols a multiple of reduce.vec",
        rules=(DefaultRule(
            "row_cols_default", lambda _f: True, None, "derived",
            "the row length is a launch extent: each lane loops over its chunks",
        ),),
    ))
    if facts.fam == "row":
        out.append(PlanField(
            "row.kept",
            inputs=("row.cols",),
            legal=BoolDomain(),
            rules=(DefaultRule(
                "row_kept_derived", lambda _f: True, lambda _f, r: r["row.cols"] is not None, "derived",
                "the row stays in registers between its reductions and its map when row.cols fixes its length, else it is read again",
            ),),
        ))
    out.append(PlanField(
        "grid",
        inputs=("rows_per_cta",),
        legal=Unbounded("str"),
        rules=(DefaultRule(
            "row_grid_derived", lambda _f: True, lambda _f, r: f"ceil(R / {r['rows_per_cta']})",
            "derived", "one warp per row",
        ),),
    ))
    return tuple(out)


# --------------------------------------------------------------------------- Declarative family resource constraints
def _scan_elem_bytes(facts: FamilyFacts) -> int:
    """Element byte width for a scan family program (defaults to 4 bytes)."""
    from ..graph.nodes import ScanOp

    prog = facts.prog
    if prog is not None:
        for op in getattr(prog, "ops", ()):
            if isinstance(op, ScanOp):
                val = getattr(prog, "values", {}).get(op.out)
                if val is not None and hasattr(val, "vtype") and hasattr(val.vtype, "dtype"):
                    return max(1, int(val.vtype.dtype.width) // 8)
    return 4


def _family_smem_usage(facts: FamilyFacts, resolved: dict[str, Any]) -> tuple[int, int, int, str | None]:
    """Return ``(used_bytes, per_stage_bytes, extra_bytes, active_stage_field)`` for a family plan."""
    if "smem_bytes" in resolved:
        sb = resolved["smem_bytes"]
        if isinstance(sb, int) and not isinstance(sb, bool):
            return sb, 0, sb, None

    if "grouped_gemm.tile_mnk" in resolved:
        tile = resolved["grouped_gemm.tile_mnk"]
        if isinstance(tile, (tuple, list)) and len(tile) == 3:
            bM, bN, bK = int(tile[0]), int(tile[1]), int(tile[2])
            cta_group = int(resolved.get("grouped_gemm.cta_group", 1))
            cta_bM = bM // max(1, cta_group)
            cta_bN = bN // max(1, cta_group)
            prec = str(resolved.get("grouped_gemm.precision", "bf16"))
            is_bs = prec in ("mxfp8", "mxfp4", "nvfp4")
            is_fp4 = prec in ("mxfp4", "nvfp4")
            stages = int(resolved.get("grouped_gemm.stages", 1))
            elem_bits = 4 if is_fp4 else (8 if is_bs else 16)
            is_tcgen05 = str(resolved.get("mma_op", "")).startswith("tcgen05.")
            if is_bs:
                sf_vec = 16 if prec == "nvfp4" else 32
                k_sf = bK // sf_vec
                sf_bytes = (((cta_bM + 127) // 128) + ((bN + 127) // 128)) * k_sf * 128
            else:
                sf_bytes = 0
            bar_per_stage = 32 if (is_tcgen05 and is_bs) else 16
            per_stage = ((cta_bM * bK + cta_bN * bK) * elem_bits) // 8 + sf_bytes + bar_per_stage
            max_groups = int(resolved.get("grouped_gemm.max_groups", 256))
            mode = resolved.get("grouped_gemm.mode", "var_m")
            extra = (max_groups + 1) * 4 * (2 if mode in ("var_m", "var_m_nn") else 1)
            if is_tcgen05:
                extra += 18432 + 512 + (8 if cta_group == 2 else 0)
            return stages * per_stage + extra, per_stage, extra, "grouped_gemm.stages"

    if resolved.get("scan.schedule") == "warpspeed":
        tile = int(resolved.get("scan.tile", 0))
        thr = int(resolved.get("scan.threads", resolved.get("threads", 256)))
        warps = max(1, thr // 32)
        stages = int(resolved.get("scan.ws_stages", 2))
        elem_bytes = _scan_elem_bytes(facts)
        per_stage = tile * elem_bytes + 16
        extra = (warps + 16) * elem_bytes + 512
        return stages * per_stage + extra, per_stage, extra, "scan.ws_stages"

    for st_key in ("warpspeed.stages", "stages"):
        if st_key in resolved and isinstance(resolved[st_key], int) and not isinstance(resolved[st_key], bool):
            stages = int(resolved[st_key])
            sb = resolved.get("stage_bytes", resolved.get("tile_bytes", 0))
            if isinstance(sb, int) and not isinstance(sb, bool) and sb > 0:
                extra = int(resolved.get("extra_smem_bytes", 0))
                return stages * sb + extra, sb, extra, st_key

    if "hist.smem_bins" in resolved:
        bins = resolved["hist.smem_bins"]
        if isinstance(bins, int) and not isinstance(bins, bool) and bins > 0:
            used = bins * 4
            return used, 0, used, None

    if "dual.tile_r" in resolved and "dual.tile_c" in resolved:
        tr, tc = resolved["dual.tile_r"], resolved["dual.tile_c"]
        if (
            isinstance(tr, int) and not isinstance(tr, bool)
            and isinstance(tc, int) and not isinstance(tc, bool)
        ):
            used = tr * tc * 2 + 4 * tc * 4
            return used, 0, used, None

    if "doc_bounds.max_seq" in resolved:
        return 256, 0, 256, None

    return 0, 0, 0, None


def _family_constraints(fields: list[PlanField]) -> tuple[ResourceConstraint, ...]:
    """Build declared ResourceConstraints (threads, SMEM, and optional stages) for a family PlanSchema."""
    field_names = {pf.name for pf in fields}
    thread_fields = tuple(
        pf.name for pf in fields
        if pf.name == "threads" or pf.name.endswith(".threads") or pf.name == "rows_per_cta"
    )
    if "scan.schedule" in field_names:
        thread_fields = thread_fields + ("scan.schedule",)

    smem_keys = (
        "smem_bytes",
        "mma_op",
        "grouped_gemm.tile_mnk",
        "grouped_gemm.cta_group",
        "grouped_gemm.precision",
        "grouped_gemm.stages",
        "grouped_gemm.max_groups",
        "grouped_gemm.mode",
        "scan.tile",
        "scan.threads",
        "scan.ws_stages",
        "scan.schedule",
        "warpspeed.stages",
        "stages",
        "hist.smem_bins",
        "dual.tile_r",
        "dual.tile_c",
        "doc_bounds.max_seq",
    )
    smem_fields = tuple(k for k in smem_keys if k in field_names)

    stage_fields = tuple(
        pf.name for pf in fields
        if pf.name == "stages" or pf.name.endswith(".stages") or pf.name.endswith(".ws_stages")
    )

    def _check_threads(facts: FamilyFacts, resolved: dict[str, Any]) -> str | None:
        max_thr = int(getattr(facts.tgt, "max_threads", 1024))
        for k, v in resolved.items():
            if k != "threads" and not k.endswith(".threads"):
                continue
            if v is None:
                continue
            if isinstance(v, bool) or not isinstance(v, int):
                return f"[family_threads_limit] {k}={v!r} must be an integer multiple of 32 in [32, {max_thr}]"
            if v > max_thr:
                return f"[family_threads_limit] threads={v} exceeds CTA limit {max_thr} (excess +{v - max_thr} threads)"
            if v < 32:
                return f"[family_threads_limit] threads={v} is below warp size 32"
            if v % 32 != 0:
                return f"[family_threads_limit] threads={v} is not a multiple of 32"
        if resolved.get("scan.schedule") == "warpspeed":
            comp = resolved.get("scan.threads", resolved.get("threads", 256))
            if isinstance(comp, int) and not isinstance(comp, bool):
                total = comp + 32
                if total > max_thr:
                    return f"[family_threads_limit] threads={total} exceeds CTA limit {max_thr} (excess +{total - max_thr} threads)"
        return None

    def _check_smem(facts: FamilyFacts, resolved: dict[str, Any]) -> str | None:
        used, _per_stage, _extra, _st_field = _family_smem_usage(facts, resolved)
        cap = int(facts.tgt.smem_capacity)
        if used > cap:
            return f"[family_smem_limit] shared memory {used} B exceeds {cap} B (excess +{used - cap} bytes)"
        return None

    constraints: list[ResourceConstraint] = [
        ResourceConstraint(
            name="family_threads_limit",
            code="E-PIN",
            fields=thread_fields,
            check=_check_threads,
            fix="set CTA thread count to a multiple of 32 in [32, 1024]",
            resource="threads",
        ),
        ResourceConstraint(
            name="family_smem_limit",
            code="E-SMEM",
            fields=smem_fields,
            check=_check_smem,
            fix="reduce pipeline stages, tile size, or shared-memory buffer capacity",
            resource="bytes",
        ),
    ]

    if stage_fields:
        st_check_fields = stage_fields + (("scan.schedule",) if "scan.schedule" in field_names else ())

        def _check_stages(facts: FamilyFacts, resolved: dict[str, Any]) -> str | None:
            _used, per_stage, extra, active_st = _family_smem_usage(facts, resolved)
            cap = int(facts.tgt.smem_capacity)
            for st_key in stage_fields:
                if st_key not in resolved or resolved[st_key] is None:
                    continue
                val = resolved[st_key]
                if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                    return f"[family_stages_limit] {st_key}={val!r} must be >= 1"
                if active_st == st_key and per_stage > 0:
                    max_st = max(0, (cap - extra) // per_stage)
                    if val > max_st:
                        return (
                            f"[family_stages_limit] {st_key}={val} exceeds SMEM stage cap {max_st} "
                            f"(excess +{val - max_st} stages)"
                        )
            return None

        constraints.append(
            ResourceConstraint(
                name="family_stages_limit",
                code="E-SMEM",
                fields=st_check_fields,
                check=_check_stages,
                fix="reduce pipeline stages to fit within target shared-memory capacity",
                resource="stages",
            )
        )

    return tuple(constraints)


def _widest(prog):
    return max(
        [
            prog.values[nm].vtype.dtype.width
            for nm in prog.ir_input_order
            if prog.values[nm].role == "input"
            and prog.values[nm].kind == "data"
            and prog.values[nm].vtype.dtype.name not in ("int32", "int64")
        ]
        + [16]
    )


# --------------------------------------------------------------------------- Unified non-GEMM PlanSchema evaluator
def plan_family_schema(prog, core, overrides=None, *, plan_schema: str | None = None, binding: Any = None):
    """Evaluate the declarative PlanSchema selected by ``plan_schema`` (from ``KernelRule.plan_schema``)."""
    from . import family_plans as _family_plans
    from ..graph.nodes import ReduceOp, StoreOp
    from ..graph.program import ProgramGraph
    from .core import CARD, Field, Plan
    from ..selection import _is_colimg as _colimg, _is_dual_mx as _dual_mx

    g = prog if isinstance(prog, ProgramGraph) else prog.core
    tgt = TARGETS.get(g.target)
    if tgt is None:
        raise EmitError("E-TARGET", f"unknown target {g.target!r}", g.where, f"one of {sorted(TARGETS)}")
    ov = dict(g.active_pin_items_for(tgt.arch))
    ov.update({k: (v, "pinned by the caller") for k, v in (overrides or {}).items()})
    card_key = default_card_for(g.target)
    card_name = CARDS[card_key].name

    if plan_schema is None:
        from ..base import InternalScheduleError
        raise InternalScheduleError("plan_family_schema requires an explicit plan_schema from KernelRule")
    schema_key = plan_schema.removeprefix("family:")
    if schema_key == "attention":
        from .attn import plan_attention_schema
        return plan_attention_schema(prog, core, tgt, ov, card_key, card_name, binding=binding)

    fam = (
        "model_ops"
        if schema_key == "model_ops"
        else "gemv"
        if schema_key == "gemv"
        else (g.family if g.family is not None else (g.effective_family(tgt.arch) or schema_key))
    )
    spec = _family_plans.get(schema_key) if schema_key not in ("map", "row_reduce", "row", "reduction", "gemv") else None
    core_hash = hashlib.sha256(core.core_text(canonical=True).encode()).hexdigest()[:16] if core is not None else None
    mx = any(isinstance(op, StoreOp) and op.scale_dest is not None for op in g.ops)
    has_cta = any(isinstance(op, StoreOp) and op.dest_cta for op in g.ops)
    has_colreds = any(isinstance(op, ReduceOp) and op.kind == "col" for op in g.ops)
    is_dyn_colcols = (
        has_colreds
        and ov.get("colred.partial", (None,))[0] == "cols"
        and ov.get("row.cols", (None,))[0] is None
    )
    facts = FamilyFacts(
        prog=g, core=core, tgt=tgt, card_key=card_key, card_name=card_name,
        fam=fam, core_hash=core_hash, mx=mx,
        is_dual_mx=(schema_key == "map" and _dual_mx(g)),
        is_colimg=_colimg(g),
        widest=_widest(g) if schema_key == "map" else 16,
        has_colreds=has_colreds,
        has_cta_store=has_cta and ("reduce.tile" in ov),
        has_row_threads=("row.threads" in ov) or (len(g.shape_dims) == 3),
        spec=spec,
        binding=binding,
        is_dyn_colcols=is_dyn_colcols,
    )

    fields: list[PlanField] = []
    if core_hash is not None:
        fields.append(PlanField("program.core", legal=Unbounded("str"), pinnable=True, rules=(DefaultRule(
            "fam_program_core", lambda _f: True, core_hash, "derived",
            "the core program's canonical text (the math form desugars to it; the plan hashes it), values renamed in order",
        ),)))
    fields.append(PlanField("target", legal=Unbounded("str"), rules=(DefaultRule(
        "fam_target", lambda _f: True, tgt.arch, "derived", "the program's target",
    ),)))
    fields.append(PlanField("family", legal=Unbounded("str"), rules=(DefaultRule(
        "fam_family", lambda _f: True, fam, "derived",
        "from the tree: no reduction is a map; a row reduction and a full-size output a row program; only row-shaped outputs a reduction",
    ),)))

    if schema_key == "map":
        fields.extend(_map_fields(facts))
    elif schema_key == "gemv":
        fields.extend(_gemv_fields(facts))
    elif schema_key in ("row_reduce", "row", "reduction"):
        fields.extend(_row_or_reduction_fields(facts))
    elif spec is not None:
        if spec.schema_fields_fn is None:
            raise EmitError("E-SCHEMA", f"registered family {schema_key!r} has no schema_fields_fn", g.where,
                            "define schema_fields_fn on FamilySpec")
        fields.extend(spec.schema_fields_fn(facts))
    else:
        raise EmitError("E-SCHEMA", f"unknown plan_schema {plan_schema!r} for family {fam!r}", g.where,
                        "declare a matching FamilySpec or schema_key")

    card_prov = "derived" if card_key == DEFAULT_CARD else "inherited"
    card_desc = CARD if card_key == DEFAULT_CARD else CARDS[card_key].name

    fields.extend([
        PlanField("compile_route", legal=Unbounded("str"), rules=(DefaultRule(
            "fam_compile_route", lambda _f: True,
            "FrontendNext; extension compiler default; exported object", "derived",
            "the DSL's FrontendNext compile, the extension compiler's defaults, exported as an object file",
        ),)),
        PlanField("compile.fmad", legal=BoolDomain(), omit_when_unpinned=True, rules=(DefaultRule(
            "fam_compile_fmad", lambda _f: True, True, "derived", "",
        ),)),
        PlanField(
            "compile.max_regs",
            legal=AnyOf((ChoiceSet((None,)), IntRange(16, 255))),
            omit_when_unpinned=True,
            legal_hint="compile.max_regs None or int in [16, 255]",
            rules=(DefaultRule("fam_compile_max_regs", lambda _f: True, None, "derived", ""),),
        ),
        PlanField(
            "compile.min_blocks_per_mp",
            legal=AnyOf((ChoiceSet((None,)), IntRange(1, 32))),
            omit_when_unpinned=True,
            legal_hint="compile.min_blocks_per_mp None or int in [1, 32]",
            rules=(DefaultRule("fam_compile_min_blocks_per_mp", lambda _f: True, None, "derived", ""),),
        ),
    ])
    if not any(f.name == "pdl" for f in fields):
        fields.append(PlanField(
            "pdl",
            legal=BoolDomain(),
            omit_when_unpinned=True,
            rules=(DefaultRule("fam_pdl_default", lambda _f: True, False, "derived", "Programmatic Dependent Launch (griddepcontrol.wait / launch_dependents)"),),
        ))
    fields.extend([
        PlanField(
            "colred.whole",
            legal=BoolDomain(),
            omit_when_unpinned=True,
            extra_check=lambda v, _f, r: (
                None if (v is True and r.get("colred.partial") == "cols")
                else "colred.whole: True, with colred.partial 'cols'"
            ),
            legal_hint="colred.partial 'cols' and colred.whole True",
            rules=(DefaultRule("fam_colred_whole", lambda _f: True, False, "derived", ""),),
        ),
        PlanField(
            "compile.static_stride",
            legal=BoolDomain(),
            omit_when_unpinned=True,
            extra_check=lambda v, _f, r: (
                None if (v is True and r.get("row.cols") is not None)
                else "compile.static_stride: True, and row.cols fixed"
            ),
            legal_hint="pin row.cols and compile.static_stride True",
            rules=(DefaultRule("fam_static_stride", lambda _f: True, False, "derived", ""),),
        ),
        PlanField("card", legal=Unbounded("str"), rules=(DefaultRule(
            "fam_card", lambda _f: True, card_key, "derived",
            f"target hardware descriptor for measured/device parameters ({card_desc})",
        ),)),
    ])

    constraints = _family_constraints(fields)
    schema = PlanSchema(f"family:{fam}", tuple(fields), constraints=constraints)
    entries, resolved = schema.evaluate(
        facts, prog=g, pins=ov, card_key=card_key, card_name=card_name,
    )
    # Preserve exact card provenance ("inherited" on non-default cards)
    if card_prov == "inherited":
        entries = [
            (k, Field(f.value, "inherited", f.why, f.reads, f.evidence_card, f.rule_name) if k == "card" else f)
            for k, f in entries
        ]
    # Append extents (identical to former families/plan.py)
    fmap = {n: f.value for n, f in entries}
    entries.append((
        "extents",
        Field(extent_rules(g, fmap), "derived",
              "the emitted accesses: each rule's reason names the access that binds it; checked before launch",
              (), None, "fam_extents"),
    ))
    feasible = schema.compute_feasible(facts, resolved)
    return Plan(tuple(entries)).with_meta((schema,), feasible)


# --------------------------------------------------------------------------- Helpers formerly in families/plan.py
def fields_cols(F):
    """The row length compiled in (``row.cols``) among the plan fields so far, or None."""
    return next((f.value for n, f in F if n == "row.cols"), None)


def row_stride_bytes(fields):
    """The alignment (bytes) the compile declares for a 2-D tensor's row stride, and the manifest's ``stride_bytes``."""
    from . import family_plans as _family_plans
    if fields.get("reduce.tile") or fields.get("family") == "gemv":
        return 0
    if fields.get("row.threads") and fields.get("row.cols") is None and not fields.get("row.stream"):
        return 0
    if fields.get("family") == "map" and fields.get("map.tail"):
        return 0
    spec = _family_plans.get(fields.get("family"))
    if spec is not None and spec.row_stride_bytes is not None:
        return spec.row_stride_bytes
    return 16 if (fields["family"] == "map" and fields.get("elems_per_thread", 8) > 1) or fields.get("reduce.vec", 1) > 1 else 0


def extent_rules(prog, fields):
    """(role, program dim, multiple, why[, max]) per dim: the launch extents the object takes."""
    from . import family_plans as _family_plans
    from ..graph.nodes import StoreOp
    from ..graph.program import ProgramGraph

    g = prog if isinstance(prog, ProgramGraph) else prog.core
    if fields["family"] == "gemv":
        m_name, n_name, k_name = g.dim_name("M"), g.dim_name("N"), g.dim_name("K")
        dim_typ = g.dim_typ_map()
        m_rule = (
            ("M", m_name, 1, "single-token decode GEMV (M fixed to 1)", 1)
            if dim_typ.get(m_name) == 1
            else ("M", m_name, 1, "any small batch M (multi-token b_tile with bounds guard)")
        )
        return (
            m_rule,
            ("N", n_name, 1, "any number of output rows N (per-row bounds guard)"),
            ("K", k_name, 1, "any inner K (vectorized v4/v8 fast path with alignment-checked scalar fallback)"),
        )
    rows, cols = g.dim_name("R"), g.dim_name("C")
    out = [("R", rows, 1, "any number of rows: a thread or warp past the last row does nothing")]
    if fields.get("reduce.tile"):
        out = [("R", rows, 1, "one vector: the program is CUB's single reduction (one CTA, a row of any length)", 1)]
        if fields.get("reduce.ctas"):
            out.append(("G", g.dim_name("G"), 1, "one partial per CTA: any count (the caller's grid: CUB's min(tiles, occupancy x SMs x 5))"))
    spec = _family_plans.get(fields["family"])
    if spec is not None:
        return spec.extents_fn(g, fields)
    if fields["family"] == "map" and fields.get("dual.tile_r"):
        out = [
            ("R", rows, 32, "dual MX8 producer: a 32-row block per column scale, whole blocks only"),
            ("C", cols, 32, "dual MX8 producer: a 32-column block per row scale, whole blocks only"),
        ]
    elif fields["family"] == "map" and fields.get("col.lanes"):
        out = [("R", rows, 32, "the column image: a 32-row block per scale, whole blocks only")]
        mc = fields.get("map.cols")
        if mc is not None:
            out.append(("C", cols, mc, f"map.cols: the row length is compiled in ({mc}): equal to it", mc))
        else:
            out.append(("C", cols, 8, "each thread reads 8 adjacent columns (16-byte accesses)"))
    elif fields["family"] == "map":
        e = fields["elems_per_thread"]
        mx = any(isinstance(op, StoreOp) and op.scale_dest is not None for op in g.ops)
        mc = fields.get("map.cols")
        if mc is not None:
            out.append(("C", cols, mc, f"map.cols: the row length is compiled in ({mc}): equal to it", mc))
        elif fields.get("map.tail"):
            out.append(("C", cols, 1, "any row length (128-bit vectorized full groups with predicated scalar tail and strided-view fallback)"))
        else:
            out.append(("C", cols, e, "the MX8 block: each thread quantises one 32-element block of a row" if mx else
                        f"each thread reads and writes {e} contiguous elements of one row (16-byte accesses)"))
    else:
        vec, fixed = fields["reduce.vec"], fields["row.cols"]
        if fields.get("row.mx"):
            out[0] = ("R", rows, 32, "the column image: a CTA owns 32 rows (one scale block): whole blocks only")
        if fields.get("colred.partial") == "warp":
            k = 8 * fields["colred.rows_per_warp"]
            m = max(out[0][2], k) if k % out[0][2] == 0 or out[0][2] % k == 0 else out[0][2] * k
            out[0] = ("R", rows, m, "the dgamma merge adds 8 warp partials at a time: whole groups of 8 warps" +
                      ("; the column image's 32-row blocks" if fields.get("row.mx") else ""))
        if fields.get("colred.whole"):
            k = fields["colred.rows_per_warp"]
            out[0] = ("R", rows, math.lcm(out[0][2], k), f"colred.whole: the rows are whole groups of {k} (no row guard in the kernel)")
        if "colred.rows_per_warp" in fields:
            warp = fields.get("colred.partial") == "warp"
            n = fields["colred.rows_per_warp"] if warp or fields.get("colred.partial") == "cols" else fields["rows_per_cta"] * fields["colred.rows_per_warp"]
            out.append(("G", "G", 1, f"the column sum's partials: one row per {'warp' if warp else 'CTA'} of {n} rows: "
                        f"ceil({rows} / {n})", None, {"ceil_of": rows, "by": n}))
        if len(g.shape_dims) == 3:
            out.append(("G", g.dim_name("G"), 1, "any number of groups G (1 CTA per (group, row))"))
        if fixed is not None:
            out.append(("C", cols, fixed, f"row.cols: the row length is compiled in ({fixed}): equal to it", fixed))
        elif fields.get("reduce.tile"):
            out.append(("C", cols, 1, "any length: whole tiles are read by vectors, the tail one element at a time"))
        elif fields.get("row.threads") and not fields.get("row.stream"):
            out.append(("C", cols, 1, "any row length (1-pass register-cached fast path with alignment-checked scalar fallback)"))
        else:
            out.append(("C", cols, vec, f"lane l reads the row's {vec}-element chunks l, l + 32, ..." if vec > 1 else
                        "any row length: lane l reads elements l, l + 32, ..."))
    sh_map = dict(g.size_hints) if g.size_hints else {}
    seen_rb: set[str] = set()
    for vid in g.ir_input_order:
        gv = g.values.get(vid)
        if gv is None or gv.role != "input" or gv.kind != "data":
            continue
        vdims = tuple(gv.vtype.shape)
        if len(vdims) == 2 and vdims[0] == "R" and vdims[1] not in ("C", "G") and sh_map.get(vdims[1]) == 1:
            d = vdims[1]
            if d not in seen_rb:
                seen_rb.add(d)
                dname = g.dim_name(d)
                out.append((d, dname, 1, f"row-broadcast 2-D input: trailing dim {dname} is fixed to 1", 1))
    return tuple(out)
