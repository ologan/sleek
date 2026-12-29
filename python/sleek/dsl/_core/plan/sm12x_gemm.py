# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarative PlanField schema for SM120 warp-MMA GEMM programs (Layer 4).

Pure Python (standard library only).
"""
from __future__ import annotations

import hashlib
from typing import Any

from .. import expr as _expr
from ..base import CARDS, DEFAULT_CARD, EmitError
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
)
from .sm10x_gemm import GemmFacts
from ..reference import ref


# --------------------------------------------------------------------------- 4. SM120 GEMM Schema
def plan_sm120_gemm(g, core, pop, tgt, pins, card_key, card_name):
    """Evaluate an SM120 warp-MMA GEMM plan via ``PlanSchema`` (B1a; zero imperative ``put`` calls)."""
    from ..base import MMA_OPS, mma_legal_acc_dtypes
    from ..graph.nodes import ProductOp, QuantiseOp, ReduceOp, StoreOp, TapOp
    from .core import (
        ATOM_REJECTED,
        CARD,
        CLC_RING,
        EPI_EV,
        Field,
        LOAD_COST,
        MEASURED,
        OP_FAMILY,
        Plan,
        REG_EV,
        REG_NEEDS,
        REG_UNIT,
        REL_EV,
        SCHEDULE_IN_CONTEXT,
        SCHEDULES,
        SETMAXNREG_MAX,
        SETMAXNREG_MIN,
        SHAPE_DEFAULT,
        TIES,
        _active_pin_where,
        _atom_candidates,
        _effective_mma_op,
        _epi_tile,
        _graph_epilogues,
        _mx_tile,
        _refuse_schedule,
        _smem_layout,
        _symmetric_checks,
        _v_pitch,
        _xch_floats,
        extent_rules,
        order_model,
        prepass_specs,
        quant_via,
        regs_rule,
        sink_out,
        tile_bytes,
        v_rows,
        value_held,
    )

    mma_op, mma_where = _effective_mma_op(g, pop, tgt.arch)
    _, _, inst, _ = MMA_OPS[mma_op]
    kop = OP_FAMILY.get(mma_op, mma_op)
    if kop not in SHAPE_DEFAULT:
        raise EmitError("E-SHAPE", f"no schedule shape measured for {mma_op}", mma_where,
                        'p.pin({"shape": "cooperative"}, why)')
    pin_where = _active_pin_where(g, tgt.arch)
    if "tile_domain" in pins:
        raise EmitError(
            "E-PIN",
            "tile_domain is no longer a plan pin; symmetric output is a program contract",
            pin_where.get("tile_domain", g.where),
            "declare @kernel(..., symmetric=True)",
        )
    if "fp16_accum" in pins:
        fa_val, fa_why = pins["fp16_accum"]
        if not isinstance(fa_val, bool):
            raise EmitError(
                "E-PIN",
                f"fp16_accum = {fa_val!r}: expected bool",
                pin_where.get("fp16_accum", g.where),
                "True or False",
            )
        pins = dict(pins)
        pins.pop("fp16_accum")
        if "mma.acc_dtype" not in pins:
            pins["mma.acc_dtype"] = ("f16" if fa_val else "f32", fa_why)

    core_hash = hashlib.sha256(core.core_text(canonical=True).encode()).hexdigest()[:16] if core is not None else None
    ch_name = pop.channel_name
    ch_stages = pop.channel_stages
    ch_where = g.node_where.get(f"chan:{pop.op_id}", g.where)
    tile_names = [tname for tname, _blk in pop.tile_blocks]
    n_channels = sum(1 for op in g.ops if isinstance(op, ProductOp))
    backend = "classic"
    card_l2 = CARDS[card_key].l2_bytes
    hints = dict(g.size_hints)
    is_blockscaled = bool(pop.scales)
    is_split_k = bool(pop.split_k)
    sf_vec = g.values[pop.tile_blocks[2][0]].vtype.vec if is_blockscaled else 0
    a_dt = g.values[pop.a].vtype.dtype
    b_dt = g.values[pop.b].vtype.dtype
    legal_acc = mma_legal_acc_dtypes(mma_op, a_dt, b_dt)
    a_bits = 8 if mma_op == "MmaMXF8F6F4Op" else a_dt.width
    sf_bits = g.values[pop.tile_blocks[2][0]].vtype.dtype.width if is_blockscaled else 0

    # Pre-compute epilogue sharing & value inputs metadata (pure facts from ProgramGraph)
    epilogues = _graph_epilogues(g)
    epi_by_vid = {vid: (vid, root, extra, w) for vid, root, extra, w in epilogues}
    sinks = [op for op in g.ops if isinstance(op, StoreOp) or (isinstance(op, QuantiseOp) and op.is_gemm_sink)]
    quants = [op for op in sinks if isinstance(op, QuantiseOp)]
    blockreds = [op for op in g.ops if isinstance(op, ReduceOp) and op.kind == "block"]
    col_blockreds = [op for op in g.ops if isinstance(op, ReduceOp) and op.kind == "col_block"]
    taps = [op for op in g.ops if isinstance(op, TapOp)]

    pre_items, pre_fused = prepass_specs(g)
    uses: dict[str, int] = {}
    for snk in sinks:
        uses[snk.source] = uses.get(snk.source, 0) + 1
    staged: dict[str, Any] = {}
    for snk in quants:
        _, _, extra, _ = epi_by_vid[snk.source]
        if extra or uses[snk.source] > 1:
            for nm, gv in extra.items():
                if gv.role != "scalar_in" and gv.vtype.major == gv.vtype.shape[0]:
                    staged[nm] = gv
    value_inputs: dict[str, Any] = {}
    for _, _, extra, _ in epilogues:
        for nm, gv in extra.items():
            if gv.role != "scalar_in":
                value_inputs.setdefault(nm, gv)

    facts = GemmFacts(
        prog=g, core=core, mma=pop, mma_op=mma_op, mma_where=mma_where, epilogues=epilogues,
        tgt=tgt, card_key=card_key, card_name=card_name,
        is_blockscaled=is_blockscaled, kop=kop, inst=inst, sf_vec=sf_vec,
        c_out_bytes=2, hints=hints, card_l2=card_l2, core_hash=core_hash,
        vias={}, value_inputs=value_inputs, staged=staged, pre_items=pre_items,
        pre_fused=pre_fused, tbytes=[], stage_bytes=0, aux={"parts": [], "in_bars": 0, "done_q": set()},
    )

    # Helper to compute traffic-model tile_order default
    def _tile_order_default(f: GemmFacts) -> tuple[tuple[str, str], str]:
        model = order_model(f.prog, 128, 128, f.card_l2)
        if model is not None:
            (n_b, n_d), (m_b, m_d) = model["N"], model["M"]
            if n_b != m_b:
                fast = "N" if n_b < m_b else "M"
                how = "fewer modelled DRAM bytes"
            else:
                fast = "N" if f.hints["N"] <= f.hints["M"] else "M"
                how = "a tie, broken by the measured rule: the shorter output axis fastest"
            mib = lambda x: f"{x / 2 ** 20:.1f} MiB"
            why = (f"traffic model, every global stream: a raster re-reads the swept operand from "
                   f"DRAM once per row of tiles when its L2 reuse distance exceeds the L2 "
                   f"({mib(f.card_l2)}); N fastest {mib(n_b)} (reuse distance {mib(n_d)}), M "
                   f"fastest {mib(m_b)} ({mib(m_d)}): {how}; agrees with the measured order at five shapes, and "
                   f"at the backward site by its tie-break ([ev:tile-order-model]; {CARD}); here M = {f.hints['M']}, N = {f.hints['N']}")
        elif "M" in f.hints and "N" in f.hints:
            fast = "N" if f.hints["N"] <= f.hints["M"] else "M"
            why = (f"sweep the shorter output axis fastest (best within noise at down, up, "
                   f"qkv, wgrad, 4096^3; [ev:tile-order]; {CARD}); here M = {f.hints['M']}, N = {f.hints['N']} "
                   "(no typical K: the traffic model needs the operand bytes)")
        else:
            fast = "N"
            why = ("N fastest is best or within noise at the token-major shapes swept (down, up, qkv; M = "
                   "tokens >= N); its worst cost over five shapes is 1.3 % (wgrad, M < N); M fastest costs 1.8x at the down "
                   f"projection ([ev:tile-order]; {CARD})")
        return ("raster", fast), why

    order_val_def, order_why_def = _tile_order_default(facts)
    shape_val_def, shape_why_def = SHAPE_DEFAULT[kop]
    _has_2d_and_1d_vi = (
        any(len(gv.vtype.shape) == 2 and not gv.pair_mode for gv in value_inputs.values())
        and any(len(gv.vtype.shape) == 1 for gv in value_inputs.values())
    )
    _has_only_1d_m_float = (
        len(value_inputs) == 1
        and next(iter(value_inputs.values())).vtype.shape == ("M",)
        and next(iter(value_inputs.values())).vtype.dtype.is_float
    )
    _is_coda_bf16 = (
        kop == "MmaF16BF16Op"
        and (
            any(getattr(op, "pair_mode", "") for op in sinks)
            or bool(col_blockreds)
            or _has_2d_and_1d_vi
            or _has_only_1d_m_float
        )
    )
    if _is_coda_bf16:
        shape_val_def = "pingpong"
        shape_why_def = (
            "ping-pong (2 math warp groups overlapping MMA and epilogue) for BF16 fused epilogues "
            f"with 1-D vector / multi-store / paired / col-block sinks (matches gemm_add_bf16_rr; "
            f"[ev:schedule-shape-bf16]; {CARD})"
        )
    in_ctx = core_hash in SCHEDULE_IN_CONTEXT

    fields: list[PlanField] = common_gemm_plan_fields(core_hash, tgt, mma_op)
    if kop != mma_op:
        fields.append(PlanField("recipe.op_family", legal=Unbounded("str"), rules=(
            DefaultRule(
                "sm120_fp4_op_family", lambda _f: True, kop, "measured",
                f"{mma_op} shares {kop}'s block-scaled ping-pong structure (ping-pong beats cooperative on "
                f"mxfp4_gemm 286.5 vs 297.1 us and nvfp4_gemm 290.8 vs 293.8 us; 0B register spills across "
                f"main-loop, epilogue-stage, and L2-swizzle sweeps; [ev:fp4-sm120-sweeps]; {CARD})",
                evidence_card=DEFAULT_CARD,
            ),
        )))
    fields.extend([
        PlanField(
            "mma.acc_dtype",
            legal=ChoiceSet(legal_acc),
            omit_when_unpinned=True,
            error_code="E-PIN",
            legal_hint=(
                "'f32' (default) or 'f16' (opt-in FP16 MMA accumulation; float16 x float16 MmaF16BF16Op only)"
                if len(legal_acc) > 1
                else "'f32' (FP16 accumulation is legal only for float16 x float16 MmaF16BF16Op)"
            ),
            extra_check=lambda v, f, _r: (
                "mma.acc_dtype='f16' is forbidden on Split-K partial-sum GEMMs (must accumulate in FP32)"
                if v == "f16" and f.mma.split_k else None
            ),
            rules=(
                DefaultRule(
                    "sm120_mma_acc_dtype_default",
                    lambda _f: True,
                    "f32",
                    "derived",
                    "FP32 MMA accumulation (default; pin mma.acc_dtype='f16' on float16 x float16 MmaF16BF16Op)",
                ),
            ),
        ),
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
                    "sm120_split_k_dynamic", lambda f: bool(f.mma.split_k), "dynamic", "derived",
                    "runtime split-K slice count S = c.shape[0] (pin an integer >= 1 to specialize and lock S)",
                ),
                DefaultRule(
                    "sm120_split_k_default", lambda f: not f.mma.split_k, 1, "derived",
                    "no K-splitting (2-D output)",
                ),
            ),
        ),
        PlanField("shape", legal=ChoiceSet(("pingpong", "cooperative")), error_code="E-SHAPE",
                  legal_hint="'pingpong' or 'cooperative'",
                  extra_check=lambda v, f, _r: (
                      "split-K requires shape='cooperative' (ping-pong skip_tile corrupts ab_pipe phase when k_tiles % split_k != 0)"
                      if f.mma.split_k and v != "cooperative" else None
                  ),
                  rules=(
            DefaultRule(
                "sm120_shape_split_k_coop", lambda f: bool(f.mma.split_k), "cooperative", "derived",
                "split-K requires cooperative (1 math group, no skip_tile pipeline phase corruption when k_tiles % split_k != 0)",
            ),
            DefaultRule("sm120_shape_measured", lambda f: not f.mma.split_k, shape_val_def, "measured", shape_why_def,
                        evidence_card=DEFAULT_CARD),
        )),
        PlanField(
            "tile_order",
            inputs=("shape",),
            legal=Unbounded("tuple"),
            error_code="E-SHAPE",
            extra_check=lambda v, f, r: (_refuse_schedule(f.prog, f.mma_op, r["shape"], v), None)[1],
            rules=(DefaultRule("sm120_tile_order_model", lambda _f: True, order_val_def, "measured", order_why_def,
                               evidence_card=DEFAULT_CARD),),
        ),
        PlanField(
            "tile_schedule",
            inputs=("tile_order",),
            legal=Unbounded("str"),
            error_code="E-SCHEDULE",
            legal_hint=f"one of {SCHEDULES}",
            extra_check=lambda v, f, r: (
                f"unknown tile schedule {v!r}" if v not in SCHEDULES else (
                    "split-K requires tile_schedule='direct' (1 CTA per (tm, tn, ks) tile; prevents persistent-loop phase skew)"
                    if f.mma.split_k and v != "direct" else (
                        "the clc schedule takes a compiled tile order, not one chosen at launch"
                        if v == "clc" and r["tile_order"] == ("raster", "launch") else None
                    )
                )
            ),
            rules=(
                DefaultRule(
                    "sm120_sched_split_k_direct", lambda f: bool(f.mma.split_k), "direct", "derived",
                    "1 CTA per (tm, tn, split_k_slice) tile; exposes full M*N*split_k parallelism without persistent-loop phase skew",
                ),
                DefaultRule(
                    "sm120_sched_in_context", lambda f: (not f.mma.split_k) and in_ctx,
                    SCHEDULE_IN_CONTEXT[core_hash][0] if in_ctx else "static",
                    "measured",
                    SCHEDULE_IN_CONTEXT[core_hash][1] if in_ctx else "",
                    evidence_card=DEFAULT_CARD,
                ),
                DefaultRule(
                    "sm120_sched_static_default", lambda f: (not f.mma.split_k) and (not in_ctx), "static", "arbitrary",
                    "statically persistent, as the reference examples: each CTA of min(tiles, max_active_clusters) "
                    "takes every grid-th tile; not measured in context (the dynamic schedule, clc, is chosen only "
                    "for a program measured beside the kernels it runs with: SCHEDULE_IN_CONTEXT)",
                ),
            ),
        ),
        PlanField(
            "tile_schedule.ring",
            inputs=("shape", "tile_schedule"),
            applies_to=lambda _f: True,
            legal=AnyOf((ChoiceSet((None,)), IntRange(1, 8))),
            extra_check=lambda v, _f, r: (
                None if r["tile_schedule"] != "clc" else (
                    f"tile_schedule.ring = {v!r}"
                    if (not isinstance(v, int) or isinstance(v, bool)
                        or v < (3 if r["shape"] == "pingpong" else 1) or v > 8)
                    else None
                )
            ),
            rules=(DefaultRule(
                "sm120_clc_ring_measured", lambda _f: True,
                lambda _f, r: CLC_RING if r["tile_schedule"] == "clc" else None,
                "measured",
                f"entries of the tile ring between the scheduler warp and the other roles (ring=4 on ping-pong; "
                f"ring=1 eliminates CTA hoarding on small cooperative grids; [ev:clc-ring-pdl]; {CARD})",
                evidence_card=DEFAULT_CARD,
            ),),
        ),
        PlanField(
            "recipe.ref",
            inputs=("shape",),
            legal=Unbounded("str"),
            rules=(DefaultRule("sm120_recipe_ref", lambda _f: True,
                               lambda f, r: ref((f.kop, r["shape"]), "ref"), "arbitrary",
                               "the hand-written kernel this (op, shape)'s choices reproduce"),),
        ),
        PlanField(
            "tile_mnk",
            inputs=("shape",),
            legal=TupleDomain((IntRange(64, 256, 64), IntRange(64, 256, 64), IntRange(32, 256, 32))),
            extra_check=lambda v, f, _r: (
                f"tile_mnk = {tuple(v)}: a block-scaled K tile below 128 (measured wrong for NVFP4 at 64; "
                "rejected by the scale smem layout for 32 per scale: [ev:block-scaled-k-tile])"
                if f.is_blockscaled and v[2] < 128 else None
            ),
            rules=(
                DefaultRule(
                    "sm120_mx_tile_derived", lambda f: f.is_blockscaled,
                    lambda f, _r: _mx_tile(f.tgt, f.sf_vec, a_bits, sf_bits),
                    "derived",
                    "bK = 128: whole 128 x 4 scale atoms per stage (at 32 per scale bK 64 is rejected by the scale "
                    "smem layout; at 16 per scale -- NVFP4 -- bK 64 compiles and is wrong: 783 313 of "
                    "786 432 outputs, bK 128 bitwise equal to the SM120 example; [ev:block-scaled-k-tile]); bM, bN = the largest multiples of the atom's "
                    "128 rows whose two operand stages fit (MXFP8 256 x 128: 2 x 50 688 B + mbarriers do not) and "
                    "whose accumulator one 4-warp math group holds in at most 128 FP32 registers per thread",
                ),
                DefaultRule(
                    "sm120_bf16_tile_ref", lambda f: not f.is_blockscaled,
                    lambda f, r: ref((f.kop, r["shape"]), "tile_mnk"), "arbitrary",
                    "the reference kernel's tile; BF16 is throttled on this card ([ev:bf16-throttling]) and not "
                    "the primary path (not swept)",
                ),
            ),
        ),
        PlanField("mma_inst_mnk", legal=Unbounded("tuple"), pinnable=False, rules=(
            DefaultRule("sm120_mma_inst", lambda _f: True, inst, "derived", "the op's instruction shape"),
        )),
        PlanField("warps.groups", inputs=("shape",), legal=ChoiceSet((1, 2)), pinnable=False, rules=(
            DefaultRule("sm120_warp_groups", lambda _f: True,
                        lambda _f, r: 2 if r["shape"] == "pingpong" else 1, "derived",
                        lambda _f, v, _r: "ping-pong: two math groups alternate tiles" if v == 2 else "one math group"),
        )),
        PlanField(
            "atom_layout",
            inputs=("shape", "tile_mnk"),
            legal=TupleDomain((IntRange(1, 8), IntRange(1, 8), ChoiceSet((1,)))),
            extra_check=lambda v, f, r: (
                None if tuple(v) in [
                    a for a in _atom_candidates(r["tile_mnk"], f.inst, 4 if r["shape"] == "pingpong" else 8)
                    if (f.kop, a) not in ATOM_REJECTED
                ] else (
                    f"atom_layout {tuple(v)} is not a valid {4 if r['shape'] == 'pingpong' else 8}-warp tiling "
                    f"of {r['tile_mnk']} (valid: {[a for a in _atom_candidates(r['tile_mnk'], f.inst, 4 if r['shape'] == 'pingpong' else 8) if (f.kop, a) not in ATOM_REJECTED]})"
                )
            ),
            rules=(
                DefaultRule("sm120_atom_from_mma", lambda f: bool(f.mma.atom),
                            lambda f, _r: f.mma.atom, "arbitrary", "the program's atom layout"),
                DefaultRule(
                    "sm120_atom_unique_or_ref", lambda _f: True,
                    lambda f, r: (
                        [a for a in _atom_candidates(r["tile_mnk"], f.inst, 4 if r["shape"] == "pingpong" else 8)
                         if (f.kop, a) not in ATOM_REJECTED][0]
                        if len([a for a in _atom_candidates(r["tile_mnk"], f.inst, 4 if r["shape"] == "pingpong" else 8)
                                if (f.kop, a) not in ATOM_REJECTED]) == 1
                        else ref((f.kop, r["shape"]), "atom_layout")
                    ),
                    "arbitrary",
                    lambda f, _v, r: (
                        (lambda _cands: f"the reference's; {len(_cands)} {4 if r['shape'] == 'pingpong' else 8}-warp layouts tile the block ({_cands}), not measured against each other")(
                            [a for a in _atom_candidates(r["tile_mnk"], f.inst, 4 if r["shape"] == "pingpong" else 8) if (f.kop, a) not in ATOM_REJECTED]
                        )
                    ),
                ),
            ),
        ),
        PlanField(
            "permutation_mnk",
            inputs=("atom_layout",),
            legal=Unbounded("any"),
            pinnable=False,
            rules=(
                DefaultRule(
                    "sm120_mx_perm", lambda f: f.is_blockscaled,
                    lambda f, _r: f"sm120_utils.get_permutation_mnk(TILE_MNK, SF_VEC, {f.mma_op in ('MmaMXF8Op', 'MmaMXF8F6F4Op')})",
                    "derived",
                    "block-scaled warp MMA: the library's permutation (use_mxf8f6f4 for kind::mxf8f6f4, as the SM120 examples)",
                ),
                DefaultRule(
                    "sm120_bf16_perm", lambda f: not f.is_blockscaled,
                    lambda f, r: (r["atom_layout"][0] * f.inst[0], r["atom_layout"][1] * f.inst[1] * 2, r["atom_layout"][2] * f.inst[2]),
                    "derived", "ldmatrix.x4 on B covers two n8 MMA tiles per warp",
                ),
            ),
        ),
        PlanField("sf_vec", applies_to=lambda f: f.is_blockscaled, legal=ChoiceSet((16, 32)), pinnable=False, rules=(
            DefaultRule("sm120_sf_vec", lambda _f: True, sf_vec, "derived", "elements per scale of the operand scales"),
        )),
        PlanField("warps.compute", inputs=("atom_layout", "warps.groups"), legal=IntRange(4, 16), pinnable=False, rules=(
            DefaultRule("sm120_warps_compute", lambda _f: True,
                        lambda _f, r: r["atom_layout"][0] * r["atom_layout"][1] * r["atom_layout"][2] * r["warps.groups"],
                        "derived", "one warp per MMA atom, per math group"),
        )),
        PlanField("warps.load", legal=IntRange(1, 4), pinnable=False, rules=(
            DefaultRule("sm120_warps_load", lambda _f: True, n_channels, "derived",
                        "one producer per channel: one elected thread arms the stage's transaction barrier with "
                        "the stage's bytes and issues every tile's copy into it, so a channel's copies cannot be "
                        "split across warps without a second barrier"),
        )),
        PlanField(
            "warps.padding",
            inputs=("warps.compute", "warps.load", "tile_schedule"),
            legal=IntRange(0, 3),
            error_code="E-SCHEDULE",
            extra_check=lambda v, _f, r: (
                f"the clc schedule's scheduler warp is the load warp group's first padding warp, "
                f"and this program pads none ({r['warps.compute']} math + {r['warps.load']} load warps)"
                if r["tile_schedule"] == "clc" and v < 1 else None
            ),
            pinnable=False,
            rules=(DefaultRule("sm120_warps_padding", lambda _f: True,
                               lambda _f, r: (-(r["warps.compute"] + r["warps.load"])) % 4,
                               "derived", "setmaxnreg covers whole warp groups: pad the load warp's group"),),
        ),
        PlanField("threads", inputs=("warps.compute", "warps.load", "warps.padding"), legal=IntRange(128, 1024, 32), pinnable=False, rules=(
            DefaultRule("sm120_threads", lambda _f: True,
                        lambda _f, r: (r["warps.compute"] + r["warps.load"] + r["warps.padding"]) * 32,
                        "derived", "all warps"),
        )),
        PlanField("threads.epilogue", inputs=("atom_layout",), legal=IntRange(128, 512, 32), pinnable=False, rules=(
            DefaultRule("sm120_threads_epi", lambda _f: True,
                        lambda _f, r: r["atom_layout"][0] * r["atom_layout"][1] * r["atom_layout"][2] * 32,
                        "derived", "the threads of one math group: one group runs an epilogue at a time"),
        )),
        PlanField("regs.launch", inputs=("threads", "warps.compute", "warps.load", "warps.padding"), legal=IntRange(24, 256, 8), pinnable=False, rules=(
            DefaultRule("sm120_regs_launch", lambda _f: True,
                        lambda f, r: regs_rule(f.tgt, r["threads"], r["warps.compute"] // 4, (r["warps.load"] + r["warps.padding"]) // 4)[0],
                        "derived",
                        lambda f, _v, r: f"floor({f.tgt.regs_per_sm} registers per SM / {r['threads']} threads) to the {REG_UNIT}-register unit "
                                         f"(one CTA per SM); compiled kernels report it (REG 168, {REG_EV})"),
        )),
        PlanField(
            "regs.compute",
            inputs=("threads", "warps.compute", "warps.load", "warps.padding", "shape", "regs.launch"),
            legal=IntRange(24, 256, 8),
            error_code="E-REGS",
            extra_check=lambda v, f, r: (
                f"regs.compute = {v} is below what this (op, shape)'s math role needs "
                f"({REG_NEEDS[('compute', f.kop, r['shape'])][0]}: {REG_NEEDS[('compute', f.kop, r['shape'])][1]})"
                if ("compute", f.kop, r["shape"]) in REG_NEEDS and v < REG_NEEDS[("compute", f.kop, r["shape"])][0] else None
            ),
            pinnable=False,
            rules=(DefaultRule(
                "sm120_regs_compute", lambda _f: True,
                lambda f, r: regs_rule(f.tgt, r["threads"], r["warps.compute"] // 4, (r["warps.load"] + r["warps.padding"]) // 4)[2],
                "derived",
                lambda _f, _v, r: (
                    f"the launch pool {r['regs.launch']} x {r['threads']} less the load group's, shared by the "
                    f"{r['warps.compute'] // 4} math warp group(s), in units of {REG_UNIT}, at most {SETMAXNREG_MAX}"
                ),
            ),),
        ),
        PlanField("regs.load", inputs=("threads", "warps.compute", "warps.load", "warps.padding"), legal=IntRange(24, 256, 8), pinnable=False, rules=(
            DefaultRule("sm120_regs_load", lambda _f: True,
                        lambda f, r: regs_rule(f.tgt, r["threads"], r["warps.compute"] // 4, (r["warps.load"] + r["warps.padding"]) // 4)[1],
                        "derived",
                        f"the setmaxnreg floor ({SETMAXNREG_MIN}; PTX ISA), which is also the load role's measured need"),
        )),
        PlanField(
            "recipe.mainloop",
            inputs=("shape",),
            legal=ChoiceSet(("ldmatrix_first", "gemm_first")),
            rules=(DefaultRule(
                "sm120_mainloop_order", lambda _f: True,
                lambda f, r: MEASURED[("mainloop", f.kop, r["shape"], backend)][0]
                if ("mainloop", f.kop, r["shape"], backend) in MEASURED else ref((f.kop, r["shape"]), "mainloop"),
                "measured",  # downgraded dynamically below if unmeasured
                lambda f, _v, r: MEASURED[("mainloop", f.kop, r["shape"], backend)][1]
                if ("mainloop", f.kop, r["shape"], backend) in MEASURED else "the reference's main-loop order; not measured",
                evidence_card=DEFAULT_CARD,
            ),),
        ),
        PlanField(
            "recipe.release_fence",
            legal=ChoiceSet((True, "fence", False)),
            legal_hint='True (fence + warp sync), "fence" (the fence only) or False (racy)',
            rules=(DefaultRule(
                "sm120_release_fence_measured", lambda _f: True, True, "measured",
                "fence.proxy.async in every lane, then a warp sync, then the one-lane release: without the "
                f"fence TMA refills the stage under reads still in flight ({REL_EV}: 0 of 1024 gated runs "
                "bad with it, with or without the sync; up to 128 of 128 without it, and the sync alone "
                f"changes nothing; {CARD}); the sync is the memory model's order between the lanes' "
                "reads and lane 0's arrive (bar.warp.sync; it compiles to NOP in converged code)",
                evidence_card=DEFAULT_CARD,
            ),),
        ),
    ])

    # Run Phase-A of SM120 schema (core schedule, tile, atom, warps, regs) so dynamic per-input / per-sink /
    # per-epilogue PlanFields can be instantiated cleanly and evaluated by the same PlanSchema engine.
    # Split pins between Phase-A static fields and Phase-B dynamic fields.
    phase_a_names = {pf.name for pf in fields}
    pins_a = {k: v for k, v in pins.items() if k in phase_a_names}
    pins_b = {k: v for k, v in pins.items() if k not in phase_a_names}
    if pop.acc_dtype != "f32" and "mma.acc_dtype" not in pins_a:
        pins_a["mma.acc_dtype"] = (pop.acc_dtype, "the program's accumulator dtype")

    # Fix provenance for atom_layout (unique derived vs ref arbitrary) and recipe.mainloop (measured vs arbitrary)
    # after shape/tile are resolved: evaluate Phase-A via PlanSchema!
    # Handle mma.atom pinned vs unique derived cleanly by checking after shape is known.
    # For 100% provenance parity with, evaluate shape first if needed.
    shape_resolved = pins_a["shape"][0] if "shape" in pins_a else ("cooperative" if is_split_k else shape_val_def)
    if ("mainloop", kop, shape_resolved, backend) not in MEASURED:
        for idx, pf in enumerate(fields):
            if pf.name == "recipe.mainloop":
                fields[idx] = PlanField(
                    "recipe.mainloop", inputs=("shape",), legal=ChoiceSet(("ldmatrix_first", "gemm_first")),
                    rules=(DefaultRule("sm120_mainloop_ref", lambda _f: True,
                                       lambda f, r: ref((f.kop, r["shape"]), "mainloop"),
                                       "arbitrary", "the reference's main-loop order; not measured"),),
                )
    # Resolve atom_layout provenance (pinned if pop.atom, derived if 1 cand, else arbitrary)
    tile_preview = (
        pins_a["tile_mnk"][0] if "tile_mnk" in pins_a else
        (_mx_tile(tgt, sf_vec, a_bits, sf_bits) if is_blockscaled
         else ref((kop, shape_resolved), "tile_mnk"))
    )
    gw_preview = 4 if shape_resolved == "pingpong" else 8
    cands_preview = [a for a in _atom_candidates(tile_preview, inst, gw_preview) if (kop, a) not in ATOM_REJECTED]
    for idx, pf in enumerate(fields):
        if pf.name == "atom_layout":
            if pop.atom:
                if "atom_layout" not in pins_a:
                    pins_a["atom_layout"] = (pop.atom, "the program's atom layout")
            elif len(cands_preview) == 1:
                fields[idx] = PlanField(
                    "atom_layout", inputs=("shape", "tile_mnk"),
                    legal=TupleDomain((IntRange(1, 8), IntRange(1, 8), ChoiceSet((1,)))),
                    rules=(DefaultRule(
                        "sm120_atom_unique_derived", lambda _f: True, cands_preview[0], "derived",
                        f"the only {gw_preview}-warp layout that tiles the block and that the library's block-scaled "
                        f"partitioning accepts (rejected: {', '.join(str(a) for o, a in ATOM_REJECTED if o == kop)}; [ev:atom-layout])",
                    ),),
                )

    def _sm120_reg_pool_check(f: GemmFacts, r: dict[str, Any]) -> str | None:
        n_thr = int(r["threads"])
        math_wgs = int(r["warps.compute"]) // 4
        load_wgs = (int(r["warps.load"]) + int(r["warps.padding"])) // 4
        used = 128 * math_wgs * int(r["regs.compute"]) + 128 * load_wgs * int(r["regs.load"])
        cap = min(int(f.tgt.regs_per_sm), n_thr * int(r["regs.launch"]))
        if used > cap:
            return (
                f"[sm120_gemm_reg_pool] CTA register pool {used} regs exceeds {cap} regs "
                f"(excess +{used - cap} regs)"
            )
        return None

    def _sm120_threads_check(_f: GemmFacts, r: dict[str, Any]) -> str | None:
        thr = int(r["threads"])
        if thr > 1024:
            return (
                f"[sm120_gemm_threads_limit] CTA threads {thr} exceeds 1024 "
                f"(excess +{thr - 1024} threads)"
            )
        return None

    constraints_a = (
        ResourceConstraint(
            "sm120_gemm_reg_pool", "E-REGS",
            ("threads", "regs.launch", "regs.compute", "regs.load", "warps.compute", "warps.load", "warps.padding"),
            _sm120_reg_pool_check,
            "reduce math warp count or choose a smaller schedule shape to fit CTA registers",
            resource="regs",
        ),
        ResourceConstraint(
            "sm120_gemm_threads_limit", "E-SHAPE",
            ("threads", "warps.compute", "warps.load", "warps.padding"),
            _sm120_threads_check,
            "reduce warp count so total CTA threads <= 1024",
            resource="threads",
        ),
    )
    schema_a = PlanSchema("sm120_gemm_core", fields, constraints=constraints_a)
    entries_a, res_a = schema_a.evaluate(facts, prog=g, pins=pins_a, card_key=card_key, card_name=card_name)
    feasible_a = schema_a.compute_feasible(facts, res_a)
    # Remove tile_schedule.ring when tile_schedule != "clc" and preserve RACY tag
    entries_a = [(k, f) for k, f in entries_a if not (k == "tile_schedule.ring" and f.value is None)]
    if res_a["recipe.release_fence"] is False:
        entries_a = [
            (k, Field(f.value, f.provenance,
                      "RACY -- releases stages unfenced; a PTX regression test only, never a kernel to run (the emitted make_kernel refuses without allow_racy)",
                      f.reads, f.evidence_card, f.rule_name))
            if k == "recipe.release_fence" else (k, f)
            for k, f in entries_a
        ]

    # ---- Phase-B: dynamic per-input, per-sink, SMEM layout, epilogue, blockred, tap, symmetric, pdl, extents
    shape = res_a["shape"]
    tile = res_a["tile_mnk"]
    atom = res_a["atom_layout"]
    groups = res_a["warps.groups"]
    group_warps = atom[0] * atom[1] * atom[2]
    epi_threads = res_a["threads.epilogue"]
    sched = res_a["tile_schedule"]
    ring = int(res_a["tile_schedule.ring"]) if sched == "clc" else 0
    sched_bars = (1 + 2 * ring) * 8 if sched == "clc" else 0
    sched_prefix = [("smem_clc_response", 16, 16), ("smem_tile_ring", 16 * ring, 16)] if sched == "clc" else []

    # Validate quantiser vias
    vias: dict[str, str] = {}
    for snk in quants:
        v, _, _, _ = quant_via(g, snk, atom, backend, pins_b)
        snk_where = g.node_where.get(f"op:{snk.op_id}", g.where)
        codes_gv = g.values[snk.out_codes]
        scales_gv = g.values[snk.out_scales]
        w_ = pin_where.get(f"sink.{snk.out_codes}.via", snk_where)
        if v not in ("shuffle", "smem"):
            raise EmitError("E-QUANT-VIA", f"block maxima via {v!r}", w_,
                            f'p.pin({{"sink.{snk.out_codes}.via": "smem"}}, why) or "shuffle"')
        if v == "shuffle" and tuple(atom) != (4, 2, 1) and not (tuple(atom) == (2, 2, 1) and codes_gv.vtype.dtype.width == 8):
            raise EmitError("E-SHAPE", f"the shuffle quantiser's block -> (warp, lane) map is written for "
                            f"(4, 2, 1) and 8-bit (2, 2, 1); this {shape} group uses {tuple(atom)}", w_,
                            f'p.pin({{"sink.{snk.out_codes}.via": "smem"}}, why), or p.pin({{"shape": "cooperative"}}, why)')
        if codes_gv.vtype.dtype.width == 4 and (
            v != "smem"
            or scales_gv.along != codes_gv.vtype.shape[1]
            or codes_gv.vtype.major != codes_gv.vtype.shape[1]
        ):
            raise EmitError("E-QUANT-VIA", f"4-bit codes via {v!r} along {scales_gv.along} (major={codes_gv.vtype.major}): only the smem "
                            f"quantiser with row-major codes and blocks along {codes_gv.vtype.shape[1]} is built for FP4 (one thread stores a "
                            f"whole {scales_gv.vtype.vec}-code block, {scales_gv.vtype.vec // 2} bytes; per-element stores would "
                            "race on shared bytes, and the shuffle quantiser's 4-bit staging is not built)", w_,
                            f'p.pin({{"sink.{snk.out_codes}.via": "smem"}}, why) and blocks along {codes_gv.vtype.shape[1]}')
        vias[snk.op_id] = v

    tbytes = [tile_bytes(g, tname, blk, tile, mma_op=mma_op) for tname, blk in pop.tile_blocks]
    stage_bytes = sum(tbytes)
    qparts: dict[str, list] = {}
    smem_v_cfg = None
    for snk in quants:
        scales_gv = g.values[snk.out_scales]
        snk_where = g.node_where.get(f"op:{snk.op_id}", g.where)
        if getattr(snk, "pair_mode", "") == "compact":
            codes_gv = g.values[snk.out_codes]
            if tuple(atom) in ((2, 2, 1), (4, 2, 1)) and tile[1] == 128 and scales_gv.vtype.vec == 32 and codes_gv.vtype.dtype.width == 8:
                qparts[snk.op_id] = [(f"smem_pq_{snk.out_codes}", tile[0] * (tile[1] // 64) * 2 * 4, 16)]
            else:
                qparts[snk.op_id] = [(f"smem_pq_{snk.out_codes}", tile[0] * (tile[1] // 2) * 4, 16)]
            continue
        if vias[snk.op_id] == "shuffle":
            if tuple(atom) == (2, 2, 1):
                qparts[snk.op_id] = [("smem_q", tile[0] * tile[1], 1024)]
            else:
                xf = _xch_floats(tile, scales_gv.vtype.vec)
                qparts[snk.op_id] = [("smem_" + snk.out_codes, tile[0] * tile[1], 1024), ("smem_xch", xf * 4, 16)]
        else:
            sbits = 32 if snk.round_to is None else 16
            vr_q = v_rows(epi_threads, tile[1])
            vp_q = _v_pitch(tile[1], sbits)
            cfg = (vr_q, vp_q, sbits)
            if smem_v_cfg is not None and smem_v_cfg != cfg:
                raise EmitError("E-QUANT-VIA", f"multiple smem quantisers in one program must share one "
                                f"staging layout (got {smem_v_cfg} vs {cfg})", snk_where,
                                "match block size and staging dtype across smem quantisers")
            smem_v_cfg = cfg
            qparts[snk.op_id] = [("smem_v", vr_q * vp_q * (sbits // 8), 128)]

    parts: list = []
    done: set[str] = set()
    for item in pre_items:
        parts.append((f"smem_pre_{item['idx']}", tile[0] * (tile[1] // item["per"]) * 2 * 4, 16))
    for b in blockreds:
        if b.op_id in pre_fused:
            continue
        b_vec = g.values[b.out].vtype.vec
        cnt = tile[0] * (tile[1] // b_vec) * 2 if b.reduce_op == "rstd" else tile[0] * (2 if b.reduce_op == "lse" else 1)
        parts.append((f"smem_blk_{b.out}", cnt * 4, 16))
    for cb in col_blockreds:
        parts.append((f"smem_cblk_{cb.out}", tile[1] * 2 * 4, 16))

    in_bars = 0
    fields_b: list[PlanField] = []
    pp = shape == "pingpong"
    where = g.where
    _vi_2d_n_major = [
        nm for nm, gv in value_inputs.items()
        if len(gv.vtype.shape) == 2 and not gv.pair_mode and gv.vtype.dtype.width == 16 and gv.vtype.major == "N"
    ]
    _vi_has_1d = any(len(gv.vtype.shape) == 1 for gv in value_inputs.values())
    _mixed_tma_nm = _vi_2d_n_major[0] if (pp and len(_vi_2d_n_major) == 1 and _vi_has_1d) else None
    for nm, gv in value_inputs.items():
        k = f"values.{nm}.load"
        default_load = ("tma" if pp else "staged") if nm in staged else "direct"
        why_load = (
            "an input contiguous along M read with shared values: on ping-pong its own TMA channel, read by "
            "ldmatrix.trans, the next epilogue's first quarters issued early (868 us at the backward "
            "site, 1.039x baseline, against 1 291 staged / 1 183 staged + ldmatrix / 1 167 TMA / 885 TMA + ldmatrix; "
            "[ev:epilogue-input-forms]); on cooperative staged by the math threads (1 009 us, its best: TMA 1 165, "
            "staged + ldmatrix 1 024)"
            if nm in staged else
            "read in the accumulator layout where the values are computed (no shared values, or an input "
            "contiguous along N: at the down site direct 496 us, TMA 506 us with or without ldmatrix, "
            "[ev:epilogue-input-forms])"
        )
        if nm == _mixed_tma_nm:
            default_load = "tma"
            why_load = (
                "mixed 2-D N-major residual alongside 1-D vector inputs on ping-pong: TMA channel + ldmatrix "
                "for the 2-D residual while 1-D vectors hoist into per-thread registers"
            )
        if len(gv.vtype.shape) == 1:
            default_load = "direct"
            why_load = ("a row or column vector: each thread loads its elements' values in the accumulator layout, guarded at "
                        "the vector's extent (L2; one 4- or 8-byte load per element, no shared values)")
        form = pins_b[k][0] if k in pins_b else default_load
        where = pin_where.get(k, g.where)
        if form not in LOAD_COST:
            raise EmitError("E-PIN", f"{k} = {form!r}", where, f"one of {sorted(LOAD_COST)}")
        if len(gv.vtype.shape) == 1 and form != "direct":
            raise EmitError("E-PIN", f"{k} = {form!r}: a row or column vector is loaded 'direct' (L2)", where, "'direct'")
        if form == "staged" and gv.vtype.major != gv.vtype.shape[0]:
            raise EmitError("E-PIN", f"{k} = 'staged': the staged pass copies columns of an input contiguous "
                            f"along M; {nm} is contiguous along {gv.vtype.major}", where, "'direct' or 'tma'")
        fields_b.append(PlanField(k, legal=ChoiceSet(tuple(sorted(LOAD_COST))), rules=(
            DefaultRule(f"sm120_load_{nm}", lambda _f: True, default_load, "derived",
                        f"{why_load}; cost class: {LOAD_COST[default_load]}"),
        )))
        kr = f"values.{nm}.read"
        if form == "direct":
            if kr in pins_b:
                raise EmitError("E-PIN", f"{kr}: {nm} is read directly from global memory in the accumulator "
                                "layout; there is no shared-memory read to choose", pin_where.get(kr, where),
                                f'p.pin({{"values.{nm}.load": "staged"}}, why) (or "tma") first')
        else:
            rd_val = pins_b[kr][0] if kr in pins_b else ("ldmatrix" if pp else "scalar")
            if rd_val not in ("scalar", "ldmatrix"):
                raise EmitError("E-PIN", f"{kr} = {rd_val!r}", pin_where.get(kr, where), "'scalar' or 'ldmatrix'")
            if rd_val == "ldmatrix" and gv.vtype.dtype.width != 16:
                raise EmitError("E-PIN", f"{kr} = 'ldmatrix' reads 16-bit elements; {nm} is {gv.vtype.dtype}",
                                pin_where.get(kr, where), "'scalar'")
            fields_b.append(PlanField(kr, legal=ChoiceSet(("scalar", "ldmatrix")), rules=(
                DefaultRule(
                    f"sm120_read_{nm}", lambda _f: True, "ldmatrix" if pp else "scalar", "measured",
                    "at the backward site: ldmatrix (16-byte rows, transposed for an input contiguous "
                    "along M) on ping-pong -- staged 1 291 -> 1 183 us, TMA 1 167 -> 885 us, spills 328 -> 64 B; "
                    "per-thread loads ('scalar') on cooperative -- staged 1 015 vs 1 024 us, TMA 1 165 both "
                    f"([ev:epilogue-input-forms]; {CARD})", evidence_card=DEFAULT_CARD,
                ),
            )))
            if form == "staged":
                cols_s, pitch_s = tile[1] // 4, tile[0] + 128 // gv.vtype.dtype.width
                fields_b.append(PlanField(f"values.{nm}.stage", legal=Unbounded("tuple"), rules=(
                    DefaultRule(f"sm120_stage_{nm}", lambda _f: True, (cols_s, pitch_s), "derived",
                                "a quarter of the tile's columns (bN / 4) of an input contiguous along M, staged by coalesced "
                                "16-byte loads; pitch bM + one 16-byte vector"),
                )))
                parts.append((f"smem_in_{nm}", cols_s * pitch_s * gv.vtype.dtype.width // 8, 128))
            elif form == "tma":
                cols_t = tile[1] // 4
                nst = 2 if gv.vtype.dtype.width == 16 else 1
                if nm == _mixed_tma_nm and f"values.{nm}.tma" not in pins_b:
                    # Ensure 2 AB stages + quantizer + store + TMA input all fit in smem_capacity
                    _other_q = [q for qs in qparts.values() for q in qs]
                    _min_st = [(f"smem_min_{i}", 4096, 1024) for i, s_ in enumerate(sinks) if isinstance(s_, StoreOp) and not s_.pair_mode]
                    _, _d32, _b32 = _smem_layout(
                        tile_names, tbytes, 2,
                        parts + _other_q + _min_st + [(f"smem_in_{nm}", nst * tile[0] * cols_t * gv.vtype.dtype.width // 8, 1024)],
                        groups, in_bars + 2 * nst * 8 + sched_bars, sched_prefix,
                    )
                    if _d32 + _b32 > tgt.smem_capacity and nst > 1:
                        nst = 1
                if gv.vtype.dtype.width not in (16, 32) or cols_t < 1 or tile[1] % cols_t or (tile[1] // cols_t) % nst:
                    raise EmitError("E-PIN", f"{k} = 'tma' needs a 16- or 32-bit input and whole stage cycles per tile",
                                    where, "'staged' or 'direct'")
                kt = f"values.{nm}.tma"
                if kt in pins_b and (len(pins_b[kt][0]) != 3 or pins_b[kt][0][2] not in ("epilogue", "next")):
                    raise EmitError("E-PIN", f"{kt} = {pins_b[kt][0]!r}", pin_where.get(kt, where),
                                    "(columns, stages, 'epilogue' | 'next')")
                nxt = pp and rd_val == "ldmatrix"
                fields_b.append(PlanField(kt, legal=Unbounded("tuple"), rules=(
                    DefaultRule(
                        f"sm120_tma_{nm}", lambda _f: True, (cols_t, nst, "next" if nxt else "epilogue"), "measured",
                        "a quarter of the tile's columns per TMA box (bN / 4), two stages, a whole number of stage cycles "
                        "per tile; with ldmatrix on ping-pong the next epilogue's first quarters are issued at the end of "
                        "this one's value node ('next': 868 vs 880 us, spills 40 vs 64 B); otherwise each epilogue issues "
                        "its own ('epilogue': 'next' was slower with per-thread reads, 1 371 vs 1 172 us) "
                        f"([ev:epilogue-input-forms]; {CARD})", evidence_card=DEFAULT_CARD,
                    ),
                )))
                parts.append((f"smem_in_{nm}", nst * tile[0] * cols_t * gv.vtype.dtype.width // 8, 1024))
                in_bars += 2 * nst * 8

    active_pin_items = g.active_pin_items_for(tgt.arch)
    store_count = sum(1 for s_ in sinks if isinstance(s_, StoreOp))
    store_epi_bytes: list[tuple[str, str, int]] = []
    for snk in sinks:
        o = sink_out(snk)
        if isinstance(snk, StoreOp):
            out_gv = g.values[snk.dest]
            out_width = out_gv.vtype.dtype.width
            ek = ("epi_tile", kop, shape, backend)
            if ek in MEASURED and out_width == 16:
                v_et, w_et = MEASURED[ek]
                et_def = (min(v_et[0], tile[0]), min(v_et[1], tile[1]))
                et_prov, et_why, et_card = "measured", w_et, DEFAULT_CARD
            elif out_width == 32 and ek in MEASURED:
                et_def = (min(64, tile[0]), min(32, tile[1]))
                et_prov = "measured"
                et_why = f"FP32 output 8 KiB/stage: (64, 32) ties (32, 32) on MXFP8 (153.2 vs 153.5 us) and fits 2 AB stages ({EPI_EV}; {CARD})"
                et_card = DEFAULT_CARD
            else:
                et_def = _epi_tile(tile[:2], out_width)
                et_prov = "arbitrary"
                et_why = ("the SM90 helper's non-cooperative 16-bit tile (64, 32), clipped to the tile" if out_width == 16 else
                          "the 16-bit tile (64, 32) of the SM90 helper, clipped to the tile, for an FP32 output too (8 KiB a stage; not measured)")
                et_card = None
            et_val = pins_b[f"sink.{o}.epi_tile"][0] if f"sink.{o}.epi_tile" in pins_b else et_def
            perm_val = res_a["permutation_mnk"]
            if (not is_blockscaled) and isinstance(perm_val, tuple) and perm_val[1] > et_val[1]:
                raise EmitError(
                    "E-PIN",
                    f"atom_layout {atom} yields permutation_mnk N={perm_val[1]} > sink.{o}.epi_tile N={et_val[1]}",
                    pin_where.get("atom_layout", where),
                    f"choose an atom_layout with N-warps <= {et_val[1] // (inst[1] * 2)} or widen sink.{o}.epi_tile",
                )
            fields_b.append(PlanField(f"sink.{o}.epi_tile", legal=Unbounded("tuple"), rules=(
                DefaultRule(f"sm120_epi_tile_{o}", lambda _f: True, et_def, et_prov, et_why, evidence_card=et_card),
            )))
            c_bytes = et_val[0] * et_val[1] * out_width // 8
            esk = ("epi_stage", kop, shape, backend)
            es_def = MEASURED[esk][0] if esk in MEASURED else ref("epi_stage")
            others = parts + [q for sid, qs in qparts.items() if sid not in done for q in qs if q[0] not in [x[0] for x in parts]]
            if _mixed_tma_nm is not None and not getattr(snk, "pair_mode", ""):
                rem_st = [s_ for s_ in sinks if isinstance(s_, StoreOp) and s_ is not snk and not getattr(s_, "pair_mode", "") and ("smem_" + s_.dest) not in [x[0] for x in parts]]
                others = others + [(f"smem_rem_{ri}", c_bytes * 2, 1024) for ri, _rs in enumerate(rem_st)]
            _, d4, b4 = _smem_layout(tile_names, tbytes, 2, others + [("x", c_bytes * es_def, 1024)], groups, in_bars + sched_bars, sched_prefix)
            if d4 + b4 > tgt.smem_capacity:
                es_def = 2
                if _mixed_tma_nm is not None:
                    _, d2, b2 = _smem_layout(tile_names, tbytes, 2, others + [("x", c_bytes * 2, 1024)], groups, in_bars + sched_bars, sched_prefix)
                    if d2 + b2 > tgt.smem_capacity:
                        es_def = 1
            if (kop == "MmaMXF8Op" and out_width == 16 and store_count == 1
                    and f"sink.{o}.epi_stage" not in pins_b and not ch_stages):
                epi_tiles = (tile[0] * tile[1]) // (et_val[0] * et_val[1])
                ab_base = max((s_ for s_ in range(1, 16)
                               if sum(_smem_layout(tile_names, tbytes, s_, others + [("x", c_bytes * es_def, 1024)],
                                                   groups, in_bars + sched_bars, sched_prefix)[1:]) <= tgt.smem_capacity),
                              default=2)
                for cand in range(min(epi_tiles, 7), es_def, -1):
                    _, dc, bc = _smem_layout(tile_names, tbytes, ab_base, others + [("x", c_bytes * cand, 1024)],
                                             groups, in_bars + sched_bars, sched_prefix)
                    if dc + bc + (1024 if sched != "clc" else 0) <= tgt.smem_capacity:
                        es_def = cand
                        break
            es_val = pins_b[f"sink.{o}.epi_stage"][0] if f"sink.{o}.epi_stage" in pins_b else es_def
            tk = (kop, shape, backend)
            if esk in MEASURED:
                es_prov, es_why, es_card = "measured", MEASURED[esk][1], DEFAULT_CARD
            else:
                es_prov = "arbitrary"
                es_why = "the references' 4, or 2 where 4 leaves fewer than 2 operand stages" + (
                    f"; measured: {TIES[('epi_stage',) + tk]}" if ("epi_stage",) + tk in TIES else "")
                es_card = None
            fields_b.append(PlanField(f"sink.{o}.epi_stage", legal=IntRange(1, 16), rules=(
                DefaultRule(f"sm120_epi_stage_{o}", lambda _f: True, es_def, es_prov, es_why, evidence_card=es_card),
            )))
            sak = ("store_atom", kop, shape, backend)
            if sak in MEASURED:
                sa_def, sa_prov, sa_why, sa_card = MEASURED[sak][0], "measured", MEASURED[sak][1], DEFAULT_CARD
            else:
                sa_def = ref((kop, shape), "store_atom")
                sa_prov = "arbitrary"
                sa_why = "the reference's smem store atom" + (
                    f"; measured: {TIES[('store_atom',) + tk]}" if ("store_atom",) + tk in TIES
                    else "; not measured against the other StMatrix width")
                sa_card = None
            fields_b.append(PlanField(f"sink.{o}.store_atom", legal=Unbounded("tuple"), rules=(
                DefaultRule(f"sm120_store_atom_{o}", lambda _f: True, sa_def, sa_prov, sa_why, evidence_card=sa_card),
            )))
            if getattr(snk, "pair_mode", ""):
                tr_p = 16 if snk.pair_mode == "compact" else 8
                ve_p = max(1, 128 // out_width)
                cols_p = (tile[1] // 2) if snk.pair_mode == "compact" else (tile[1] * 2)
                parts.append((f"smem_ps_{o}", tr_p * (cols_p + ve_p) * out_width // 8, 128))
            else:
                store_epi_bytes.append((f"sink.{o}.epi_stage", "smem_" + o, c_bytes))
                parts.append(("smem_" + o, c_bytes * es_val, 1024))
        else:
            codes_gv = g.values[snk.out_codes]
            scales_gv = g.values[snk.out_scales]
            along = "rows" if scales_gv.along == codes_gv.vtype.shape[1] else "columns"
            fields_b.append(PlanField(f"sink.{o}.blocks", legal=Unbounded("str"), pinnable=False, rules=(
                DefaultRule(f"sm120_qblocks_{o}", lambda _f: True, f"{scales_gv.vtype.vec} along {scales_gv.along} ({along})",
                            "derived", "the scale output's declaration"),
            )))
            v_, prov_, why_, cost_ = quant_via(g, snk, atom, backend, active_pin_items)
            fields_b.append(PlanField(f"sink.{o}.via", legal=ChoiceSet(("shuffle", "smem")), rules=(
                DefaultRule(f"sm120_qvia_{o}", lambda _f: True, v_, prov_, f"{why_}; cost class: {cost_}",
                            evidence_card=DEFAULT_CARD if prov_ == "measured" else None),
            )))
            if getattr(snk, "pair_mode", "") == "compact":
                qsize = qparts[snk.op_id][0][1]
            elif vias[snk.op_id] == "shuffle":
                xf = _xch_floats(tile, scales_gv.vtype.vec)
                fields_b.append(PlanField(f"sink.{o}.xch_floats", legal=Unbounded("pos_int"), pinnable=False, rules=(
                    DefaultRule(f"sm120_qxch_{o}", lambda _f: True, xf, "derived",
                                "one f32 partial maximum per (32-element block, sharing warp): bM x bN / 32 x 2"),
                )))
                qsize = tile[0] * tile[1] if tuple(atom) == (2, 2, 1) else tile[0] * tile[1] + xf * 4
            else:
                sbits = 32 if snk.round_to is None else 16
                stype = "FP32" if sbits == 32 else "BF16"
                vr_q = v_rows(epi_threads, tile[1])
                vp = _v_pitch(tile[1], sbits)
                fields_b.append(PlanField(f"sink.{o}.v_pitch", legal=Unbounded("pos_int"), pinnable=False, rules=(
                    DefaultRule(f"sm120_qvpitch_{o}", lambda _f: True,
                                lambda _f, _r, _n=tile[1], _sb=sbits: _v_pitch(_n, _sb), "derived",
                                f"staging row pitch: bN {stype} + one 16-byte vector (rows 4 banks apart)"),
                )))
                fields_b.append(PlanField(f"sink.{o}.v_rows", legal=Unbounded("pos_int"), pinnable=False, rules=(
                    DefaultRule(f"sm120_qvrows_{o}", lambda _f: True, vr_q, "derived",
                                "one 32-element block per epilogue thread: 32 x threads.epilogue / bN rows per pass"),
                )))
                qsize = vr_q * vp * (sbits // 8)
            parts += [q for q in qparts[snk.op_id] if q[0] not in [x[0] for x in parts]]
            done.add(snk.op_id)
            stype_smem = "FP32" if (vias[snk.op_id] == "smem" and snk.round_to is None) else "BF16"
            fields_b.append(PlanField(f"sink.{o}.smem", legal=Unbounded("pos_int"), pinnable=False, rules=(
                DefaultRule(f"sm120_qsmem_{o}", lambda _f: True, qsize, "derived",
                            f"codes tile + exchange (shuffle), or one staging pass of v_rows x v_pitch {stype_smem} (smem)"),
            )))

    def _effective_parts(r: dict[str, Any]) -> list:
        if not store_epi_bytes:
            return parts
        by_part = {pname: (es_k, cb) for es_k, pname, cb in store_epi_bytes}
        out_p = []
        for p_item in parts:
            info = by_part.get(p_item[0])
            if info is not None and info[0] in r:
                out_p.append((p_item[0], info[1] * int(r[info[0]]), p_item[2]))
            else:
                out_p.append(p_item)
        return out_p

    fit = 0
    for s_ in range(1, 64):
        _, d, b = _smem_layout(tile_names, tbytes, s_, parts, groups, in_bars + sched_bars, sched_prefix)
        if d + b > tgt.smem_capacity:
            break
        fit = s_
    st_key = f"stages.{ch_name}"
    if "stages" in pins_b and st_key not in pins_b:
        pins_b[st_key] = pins_b.pop("stages")
    if ch_stages and st_key not in pins_b:
        pins_b[st_key] = (ch_stages, "pinned by the program")

    epi_stage_keys = tuple(es_k for es_k, _, _ in store_epi_bytes)
    smem_inputs = (st_key,) + epi_stage_keys
    fields_b.extend([
        PlanField(st_key, legal=IntRange(1, 64), rules=(
            DefaultRule("sm120_stages_fit", lambda _f: True, max(1, fit), "derived",
                        "the most stages whose allocator walk (1024-aligned tiles, the sinks' buffers) plus "
                        "mbarriers (2 per stage" + (", 4 order" if groups == 2 else "") + " x 8 B) fits "
                        "smem_capacity" + ("; the ring is shared by the two math groups" if groups == 2 else "")),
        )),
        PlanField(f"tma_bytes.{ch_name}", legal=Unbounded("pos_int"), pinnable=False, rules=(
            DefaultRule("sm120_tma_bytes", lambda _f: True, stage_bytes, "derived",
                        "sum over the channel's tiles of extent x dtype width (scale tiles: / vec)"),
        )),
        PlanField("smem_map", inputs=smem_inputs, legal=Unbounded("tuple"), pinnable=False, rules=(
            DefaultRule("sm120_smem_map", lambda _f: True,
                        lambda _f, r: tuple(_smem_layout(tile_names, tbytes, int(r[st_key]), _effective_parts(r), groups, in_bars + sched_bars, sched_prefix)[0]),
                        "derived",
                        "allocator order: channel tiles, then the sinks' buffers; the mbarriers first (the Storage struct)"),
        )),
        PlanField("smem_bytes", inputs=smem_inputs, legal=Unbounded("tuple"), pinnable=False, rules=(
            DefaultRule("sm120_smem_bytes", lambda _f: True,
                        lambda _f, r: _smem_layout(tile_names, tbytes, int(r[st_key]), _effective_parts(r), groups, in_bars + sched_bars, sched_prefix)[1:],
                        "derived",
                        "data + mbarriers (2 per stage x 8 B" + (", + 4 order barriers" if groups == 2 else "")
                        + (f", + the clc schedule's 1 + 2 x {ring}" if sched == "clc" else "") + ")"),
        )),
        PlanField(f"arrivals.{ch_name}.producer", legal=Unbounded("tuple"), pinnable=False, rules=(
            DefaultRule("sm120_arr_prod", lambda _f: True, (1, "thread: one elected thread arms the transaction"),
                        "derived", "TMA producer"),
        )),
        PlanField(f"arrivals.{ch_name}.consumer", legal=Unbounded("tuple"), pinnable=False, rules=(
            DefaultRule("sm120_arr_cons", lambda _f: True,
                        (group_warps, "one per MMA warp" + (" of the consuming math group" if groups == 2 else "")),
                        "derived", "release unit warp -> lane 0 of each consuming warp arrives, as the reference"),
        )),
    ])
    if groups == 2:
        fields_b.append(PlanField("arrivals.order", legal=Unbounded("tuple"), pinnable=False, rules=(
            DefaultRule("sm120_arr_order", lambda _f: True, (group_warps * 32, "thread: every thread of a math group"),
                        "derived", "PipelineOrder (depth 2: main loop, epilogue) between the two math groups, as the example"),
        )))
    card_prov = "derived" if card_key == DEFAULT_CARD else "inherited"
    card_desc = CARD if card_key == DEFAULT_CARD else CARDS[card_key].name
    fields_b.extend([
        PlanField("compile_route", legal=Unbounded("str"), pinnable=False, rules=(
            DefaultRule("sm120_compile_route", lambda _f: True,
                        "FrontendNext; extension compiler default; exported object", "derived",
                        "the DSL's FrontendNext compile, the extension compiler's defaults, exported as an object file"),
        )),
        PlanField("card", legal=Unbounded("str"), pinnable=False, rules=(
            DefaultRule("sm120_card", lambda _f: True, card_key, card_prov,
                        f"target hardware descriptor for measured/device parameters ({card_desc})"),
        )),
        PlanField("max_active_clusters", legal=AnyOf((ChoiceSet(("launch",)), IntRange(1, 256))), rules=(
            DefaultRule("sm120_max_clusters_measured", lambda _f: True, "launch", "measured",
                        "a launch argument (cutlass.Int32): the persistent grid is min(tiles, the device's SMs) read when the "
                        "kernel is launched, so the SM count is not compiled in -- one object ran bitwise-equal with 70, 35 "
                        f"and 1 ([ev:launch-sm-count]; {CARD})", evidence_card=DEFAULT_CARD),
        )),
    ])

    for i, (vid, root, extra, _w) in enumerate(epilogues):
        fields_b.append(PlanField(f"epilogue.{i}.expr", legal=Unbounded("str"), pinnable=False, rules=(
            DefaultRule(f"sm120_epi_expr_{i}", lambda _f: True, _expr.canonical(root), "derived", "the traced epilogue"),
        )))
        fields_b.append(PlanField(f"epilogue.{i}.inputs", legal=Unbounded("tuple"), pinnable=False, rules=(
            DefaultRule(f"sm120_epi_inputs_{i}", lambda _f: True, tuple(f"{k}:{v.vtype.dtype}" for k, v in extra.items()),
                        "derived", "the epilogue's extra inputs"),
        )))
        if _expr.contractions(root):
            fields_b.append(PlanField(f"epilogue.{i}.contract", legal=ChoiceSet(tuple(_expr.CONTRACT)), rules=(
                DefaultRule(
                    f"sm120_epi_contract_{i}", lambda _f: True, "left", "derived",
                    "each addition with a product operand is one fma.rn.f32 (cute.math.fma: one rounding), emitted, not "
                    "left to the compiler: its left product operand fused (the right when only the right is one), the "
                    "other operand rounded on its own -- the contraction ptxas made of the separate multiply and add "
                    "(alpha * acc + beta * addend: fma(alpha, acc, rn(beta * addend)); acc + beta * addend: "
                    "fma(beta, addend, acc); [ev:epilogue-contraction]); the interpreter's exact mode models it",
                ),
            )))
        fields_b.append(PlanField(f"epilogue.{i}.held", legal=Unbounded("str"), pinnable=False, rules=(
            DefaultRule(
                f"sm120_epi_held_{i}", lambda _f: True, value_held(g, vid, root, extra, vias, pre_fused), "derived",
                "every epilogue value is computed once per tile into its own registers -- an "
                "identity read only by stores is the accumulator re-viewed (free); a value with a tap or a "
                "shuffle quantiser is held in FP32, already rounded to its consumers' dtype; otherwise in "
                "that dtype (every consumer rounds to it, so rounding once here changes no bit)",
            ),
        )))

    fields_b.append(PlanField("taps", legal=Unbounded("tuple"), pinnable=False, rules=(
        DefaultRule("sm120_taps", lambda _f: True, tuple(f"{t.kind}->{t.dest}" for t in taps),
                    "derived", "the program's taps"),
    )))

    run = 16 if is_blockscaled else 8
    for item in pre_items:
        n = item["per"]
        if tile[1] % n != 0 or n % (run * atom[1]) != 0:
            raise EmitError("E-SHAPE", f"prepass block_rstd: blocks of {n} columns with tile_mnk N = {tile[1]} "
                            f"(subtile {run * atom[1]}): block width must divide N and be a multiple of {run * atom[1]}",
                            item["where"], f"blocks of 64 or {tile[1]} columns")
        if atom[1] != 2 or atom[2] != 1 or inst[1] != 8:
            raise EmitError("E-SHAPE", f"prepass block_rstd: atom_layout {tuple(atom)} with instruction N {inst[1]}: "
                            "built for two warps along N over m16n8 atoms", pin_where.get("atom_layout", item["where"]),
                            "atom_layout (2, 2, 1)")
        extra = {nd.attr[1] for nd in _expr.nodes_of(item["inner"]) if nd.op in ("in", "row", "col") and nd.attr[1] != "acc"}
        if extra:
            raise EmitError("E-EXPR-BLOCK", f"prepass block_rstd reads epilogue inputs {sorted(extra)}: only functions "
                            "of the accumulator are built", item["where"], "ex.block_rstd(ex.blocks(acc * acc, 64))")

    for b in blockreds:
        o, n = b.out, g.values[b.out].vtype.vec
        b_where = g.node_where.get(f"op:{b.op_id}", g.where)
        if b.reduce_op == "rstd":
            if tile[1] % n != 0 or n % (run * atom[1]) != 0:
                raise EmitError("E-SHAPE", f"block reduction {o}: blocks of {n} columns with tile_mnk N = {tile[1]}: "
                                f"rstd block width must divide tile N and be a multiple of {run * atom[1]}",
                                b_where, f"blocks of 64 or {tile[1]} columns")
        elif tile[1] != n:
            raise EmitError("E-SHAPE", f"block reduction {o}: blocks of {n} columns with tile_mnk N = {tile[1]}: one block "
                            "is one tile's columns (one value per row and tile)",
                            b_where, f"blocks of {tile[1]} columns, or pin tile_mnk with N = {n}")
        if atom[1] != 2 or atom[2] != 1 or inst[1] != 8:
            raise EmitError("E-SHAPE", f"block reduction {o}: atom_layout {tuple(atom)} with instruction N {inst[1]}: the "
                            "warp exchange is built for two warps along N over m16n8 atoms (atom_layout (x, 2, 1))",
                            pin_where.get("atom_layout", b_where), "atom_layout (2, 2, 1) (ping-pong's)")
        if b.reduce_op == "rstd":
            sub = run * atom[1]
            fields_b.append(PlanField(f"sink.{o}.fold", legal=Unbounded("tuple"), pinnable=False, rules=(
                DefaultRule(f"sm120_blk_rstd_{o}", lambda _f: True, ("grouped_subtile", sub, n), "derived",
                            f"grouped column stats + rstd on subtile N = {sub}, group {n}: per subtile of the group, fold "
                            "from +0.0, add into the group accumulator, butterfly across 4 N-lanes (offsets 2, 1), warp 0 + warp 1 "
                            "through shared memory, then fast rsqrt(total / n + eps)"),
            )))
        if b.reduce_op == "lse":
            sub = run * atom[1]
            fields_b.append(PlanField(f"sink.{o}.fold", legal=Unbounded("tuple"), pinnable=False, rules=(
                DefaultRule(f"sm120_blk_lse_{o}", lambda _f: True, ("two_pass", sub, 64), "derived",
                            f"online two-pass LSE reduction on epilogue tile (64, {sub}) (N = the warp run x the warps along N, "
                            "M = 64): per subtile of the row, the thread's elements' max first, then one rescale of the running sum and "
                            "one exp per element in fragment order; exp and log are the device's fast ones (cute.math fastmath), so "
                            "exact mode cannot model them"),
            )))
            fields_b.append(PlanField(f"sink.{o}.slots", legal=Unbounded("tuple"), rules=(
                DefaultRule(f"sm120_blk_lse_slots_{o}", lambda _f: True, (1, 0, 3, 2), "arbitrary",
                            "the lane merge is a swap shuffle over a thread's four row slots in a 64-row stripe (lane g of a row's "
                            "four ends owning slot g: merge(merge(t_g, t_g^2), merge(t_g^1, t_g^3)), its own value first; the merge is "
                            "not commutative once contracted into fma); the field gives the slot of the row v1 + 2 fm (v1 the row half "
                            "of the m16n8 atom, fm the atom of the stripe): slot = (v1 xor 1) + 2 fm, bit-verified "
                            "((0, 1, 2, 3) and (1, 0, 2, 3) differ)"),
            )))
        fields_b.append(PlanField(f"sink.{o}.order", legal=Unbounded("tuple"), pinnable=False, rules=(
            DefaultRule(
                f"sm120_blk_order_{o}", lambda _f: True, ("warp_runs", atom[1], run),
                "derived" if is_blockscaled else "arbitrary",
                (f"the tiled MMA's columns: the block-scaled permutation (8, 2, 2):(1, 16, 8) deals runs of 16 consecutive columns to the "
                 f"{atom[1]} warps along N in turn; each thread folds its own columns of the row in increasing order from +0.0, the "
                 "four lanes by butterfly (offsets 2, 1), warp 0 + warp 1 -- bit-verified column-reduction order on "
                 "this tile and atom layout") if is_blockscaled else
                (f"the tiled MMA's columns: the plain permutation (tile {atom[1] * inst[1] * 2}) deals runs of 8 columns to the "
                 f"{atom[1]} warps along N in turn; the same fold, butterfly and warp order as the block-scaled case (derived "
                 "from the layout, not measured against a library)"),
            ),
        )))

    active_pins_map = g.active_pins_for(tgt.arch)
    for t in taps:
        t_via = active_pins_map.get(f"tap.{t.dest}.via", t.via)
        fields_b.append(PlanField(f"tap.{t.dest}.via", legal=ChoiceSet(("shuffle", "redux")), pinnable=False, rules=(
            DefaultRule(f"sm120_tap_{t.dest}", lambda _f: True, t_via, "derived",
                        "cost class: a shfl.sync butterfly per warp, then one atomic max per warp (float redux.sync is not on sm_120: [ev:redux-f32])"),
        )))

    if g.symmetric:
        _symmetric_checks(g, pop, tile, "symmetric", sched, g.where)
        fields_b.append(PlanField("tile_domain", legal=ChoiceSet(("symmetric",)), pinnable=False, rules=(
            DefaultRule("sm120_symmetric_domain", lambda _f: True, "symmetric", "derived",
                        "program symmetric=True: lower-triangle tiles (diagonal included, in groups of tile_domain.group tile rows) "
                        "with their mirror: each tile's registers are "
                        "stored a second time through the transposed view of the output, except on the diagonal; M = N at launch"),
        )))
        td_grp = pins_b.pop("tile_domain.group", (8,))[0]
        fields_b.append(PlanField("tile_domain.group", legal=IntRange(1, 32), rules=(
            DefaultRule("sm120_symmetric_group", lambda _f: True, td_grp, "arbitrary",
                        "default symmetric tile-row swizzle group; the group only orders the tiles, it sets no bit"),
        )))

    fields_b.extend([
        PlanField("pdl", legal=BoolDomain(), omit_when_unpinned=True, rules=(
            DefaultRule("sm120_pdl_default", lambda _f: True, False, "derived",
                        "Blackwell Programmatic Dependent Launch (use_pdl=True, griddepcontrol_wait before TMA/epilogue global "
                        "reads, griddepcontrol_launch_dependents after the persistent tile loop)"),
        )),
        PlanField("tma_cache_policy", legal=ChoiceSet((None, "evict_first", "evict_last")), omit_when_unpinned=True, rules=(
            DefaultRule("sm120_tma_cache_policy_none", lambda _f: True, None, "derived",
                        "optional L2 TMA eviction hint (cpasync.CacheEvictionPriority_) passed to A/B TMA loads"),
        )),
        PlanField("tma_prefetch", legal=BoolDomain(), omit_when_unpinned=True, rules=(
            DefaultRule("sm120_tma_prefetch_default", lambda _f: True, False, "derived",
                        "optional lookahead cute.prefetch on A/B TMA tiles inside the producer K-loop"),
        )),
        PlanField(
            "partial_tiles",
            legal=BoolDomain(),
            omit_when_unpinned=True,
            extra_check=lambda v, f, r: (
                next((f"partial_tiles=True cannot be combined with staged load on {k}"
                      for _vid, _root, extra, _w in f.epilogues for k, gv in extra.items()
                      if gv.role != "scalar_in" and len(gv.vtype.shape) == 2 and r.get(f"values.{k}.load") == "staged"), None)
                if v else None
            ),
            rules=(DefaultRule("sm120_partial_tiles_default", lambda _f: True, False, "derived",
                               "predicated 2-D direct epilogue input loads (row < M and col < N) allowing partial M/N edge tiles "
                               "subject only to TMA 16-byte row alignment"),),
        ),
        PlanField(
            "pdl.release",
            inputs=("pdl",),
            legal=ChoiceSet(("epilogue", "load")),
            omit_when_unpinned=True,
            extra_check=lambda _v, _f, r: ("pdl.release requires pdl=True" if not r.get("pdl") else None),
            rules=(DefaultRule(
                "sm120_pdl_release_measured", lambda _f: True, "epilogue", "measured",
                "where griddepcontrol_launch_dependents() fires: 'load' signals from LOAD_WARP right after "
                "ab_pipe.producer_tail so the dependent kernel's prologue overlaps the final epilogue; 'epilogue' "
                f"signals after the math group tile loop ([ev:clc-ring-pdl]; {CARD})", evidence_card=DEFAULT_CARD,
            ),),
        ),
    ])

    def _sm120_smem_check(_f: GemmFacts, r: dict[str, Any]) -> str | None:
        eff_parts = _effective_parts(r)
        st = int(r[st_key])
        _, d, b = _smem_layout(tile_names, tbytes, st, eff_parts, groups, in_bars + sched_bars, sched_prefix)
        used = d + b
        if used > tgt.smem_capacity:
            eff_sink_b = sum(p[1] for p in eff_parts)
            return (
                f"[sm120_gemm_smem_limit] shared memory {used} B exceeds the target's "
                f"{tgt.smem_capacity} B ({st} stages x {stage_bytes} B + epilogue buffers "
                f"{eff_sink_b} B; excess +{used - tgt.smem_capacity} bytes)"
            )
        return None

    def _sm120_stages_check(_f: GemmFacts, r: dict[str, Any]) -> str | None:
        eff_parts = _effective_parts(r)
        max_st = 0
        for s_ in range(1, 64):
            _, d, b = _smem_layout(tile_names, tbytes, s_, eff_parts, groups, in_bars + sched_bars, sched_prefix)
            if d + b > tgt.smem_capacity:
                break
            max_st = s_
        st = int(r[st_key])
        if st < 1:
            return f"[sm120_gemm_stages_limit] {st_key}={st} < 1"
        if st > max_st:
            return (
                f"[sm120_gemm_stages_limit] {st_key}={st} exceeds max {max_st} "
                f"(excess +{st - max_st} stages)"
            )
        return None

    smem_fix = (
        f'p.pin({{"stages.{ch_name}": {max(1, fit)}}}, why), or fewer epilogue buffers '
        "(fewer stores or quantisers in one program)"
    )
    constraints_b = (
        ResourceConstraint(
            "sm120_gemm_smem_limit", "E-SMEM",
            (st_key,) + epi_stage_keys,
            _sm120_smem_check,
            smem_fix,
            resource="bytes",
        ),
        ResourceConstraint(
            "sm120_gemm_stages_limit", "E-SMEM",
            (st_key,),
            _sm120_stages_check,
            f'p.pin({{"stages.{ch_name}": {max(1, fit)}}}, why)',
            resource="stages",
        ),
    )
    schema_b = PlanSchema("sm120_gemm_sinks", fields_b, constraints=constraints_b)
    entries_b, res_b = schema_b.evaluate(facts, prog=g, pins=pins_b, card_key=card_key, card_name=card_name)
    feasible_b = schema_b.compute_feasible(facts, res_b)
    feasible = {**feasible_a, **feasible_b}
    all_entries = list(entries_a) + list(entries_b)
    ext = extent_rules(g, tile, {n: f.value for n, f in all_entries})
    all_entries.append((
        "extents",
        Field(ext, "measured" if card_key == DEFAULT_CARD else "inherited",
              "every program ran at M, N not multiples of the tile and K not a multiple of bK, guards around every output, against the interpreter; each "
              f"dim's reason says which rule binds; checked before launch from the host extents ([ev:extents]; {CARD})",
              (), DEFAULT_CARD, "sm120_extents_measured"),
    ))
    return Plan(tuple(all_entries)).with_meta((schema_a, schema_b), feasible)
