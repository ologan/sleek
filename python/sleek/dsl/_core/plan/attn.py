# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarative PlanField schema for attention-family programs (Layer 4).

Pure Python (standard library only).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from ..base import DEFAULT_CARD, EmitError, dt
from .schema import (
    AnyOf,
    BoolDomain,
    ChoiceSet,
    DefaultRule,
    IntRange,
    PlanField,
    PlanSchema,
    ResourceConstraint,
    Unbounded,
    cta_reg_pool_ceiling,
)


@dataclass
class AttnFacts:
    prog: Any
    core: Any
    tgt: Any
    card_key: str
    card_name: str
    op: str
    order: Any
    is_tc: bool
    is_tcgen05: bool
    is_lowp: bool
    d_val: int
    lowp_spec: dict[str, Any] | None
    has_diag_pin: bool = False
    is_lowp_tcgen05: bool = False
    has_variant_pin: bool = False
    has_pdl_pin: bool = False



# --------------------------------------------------------------------------- 3. Attention Schema
def plan_attention_schema(prog, core, tgt, pins, card_key, card_name, *, binding=None):
    """Evaluate an attention-family plan via ``PlanSchema`` (B1a)."""
    from .family_plans import _extents_attention
    from ..graph.lower import PrefillAttnMatch
    from ..graph.nodes import AttentionOp
    from ..graph.program import ProgramGraph, opaque_lowp_spec
    from ..lfam.attention import _op_and_order_of
    from .core import Field, Plan
    from ..softmax_order import (
        validate_emitter_support,
        validate_softmax_contracts,
        validate_tcgen05_attn_order,
    )

    g = prog if isinstance(prog, ProgramGraph) else (prog.graph if hasattr(prog, "graph") else prog.core)
    pm = binding if isinstance(binding, PrefillAttnMatch) else None
    if pm is not None:
        is_tc = pm.is_tc
        op = "prefill_tc" if is_tc else "prefill_gqa"
        order = pm.softmax_order
        is_tcgen05 = is_tc and tgt.has("tcgen05")
        is_lowp = False
        is_lowp_tcgen05 = False
        d_val = int(pm.head_dim) if (is_tc and pm.head_dim is not None) else 0
        lowp_spec = None
    else:
        aop = next((o for o in g.ops if isinstance(o, AttentionOp)), None)
        if aop is not None:
            op, order = str(aop.op_name), aop.softmax_order
        else:
            op, order = _op_and_order_of(prog)
        if op == "bwd_tc_gqa":
            from .attn_bwd import plan_attn_bwd_schema
            return plan_attn_bwd_schema(prog, core, tgt, pins, card_key, card_name, binding=binding)
        is_tc = False
        is_tcgen05 = False
        lowp_spec = opaque_lowp_spec(g)
        if lowp_spec is None and core is not None:
            lowp_spec = opaque_lowp_spec(core)
        is_lowp = lowp_spec is not None
        is_lowp_tcgen05 = is_lowp and tgt.has("tcgen05")
        d_val = 64 if is_lowp else 0

    if is_tc:
        assert order is not None
        if order.rescale == "rescale_skip" and "attn_rescale_skip" not in (g.contracts or ()):
            raise EmitError(
                "E-CONTRACT",
                "SoftmaxOrder.rescale='rescale_skip' requires program text to declare contract 'attn_rescale_skip'",
                g.where,
                "declare @kernel(..., contracts=('attn_rescale_skip',)) on the program",
            )
        validate_softmax_contracts(order, g.contracts, where=g.where)
        if is_tcgen05:
            validate_tcgen05_attn_order(order, where=g.where)
        else:
            validate_emitter_support(
                order,
                emitter=f"sm_120a warp-MMA attention({op})",
                supported_blocks=(32, 64, 128) if d_val == 64 else (32, 64),
                where=g.where,
            )

    _active_pins = dict(g.active_pins_for(tgt.arch))
    for _pk, (_pv, _pwhy) in pins.items():
        _active_pins[_pk] = _pv
    _pdl_pin_active = bool(_active_pins.get("attn.pdl", False))
    _sc_pin = _active_pins.get("attn.softcap", 0.0)
    _has_softcap_pin = (
        isinstance(_sc_pin, (int, float)) and not isinstance(_sc_pin, bool) and float(_sc_pin) > 0.0
    )
    _variant_pin_active = (
        _has_softcap_pin
        or bool(_active_pins.get("attn.alibi", False))
        or (_active_pins.get("attn.sink_logit", None) is not None)
        or (_active_pins.get("attn.score_mod", None) is not None)
        or bool(_active_pins.get("attn.batched_4d", False))
        or bool(_active_pins.get("attn.block_mask", False))
        or (_active_pins.get("attn.mask_mod", None) is not None)
        or bool(_active_pins.get("attn.doc_mask", False))
        or bool(_active_pins.get("attn.key_mask", False))
        or bool(_active_pins.get("attn.head_bias", False))
        or bool(_active_pins.get("attn.score_bias", False))
        or ("attn.causal" in _active_pins and not bool(_active_pins["attn.causal"]))
    )
    facts = AttnFacts(
        prog=g, core=core, tgt=tgt, card_key=card_key, card_name=card_name,
        op=op, order=order, is_tc=is_tc, is_tcgen05=is_tcgen05, is_lowp=is_lowp,
        d_val=d_val, lowp_spec=lowp_spec,
        has_diag_pin=("attn.diag_mode" in _active_pins),
        is_lowp_tcgen05=is_lowp_tcgen05,
        has_variant_pin=_variant_pin_active,
        has_pdl_pin=_pdl_pin_active,
    )

    core_hash = hashlib.sha256(core.core_text(canonical=True).encode()).hexdigest()[:16] if core is not None else None
    fields: list[PlanField] = []
    if core_hash is not None:
        fields.append(PlanField("program.core", legal=Unbounded("str"), pinnable=False, rules=(
            DefaultRule("core_canonical_hash", lambda _f: True, core_hash, "derived",
                        "the core program's canonical text (the math form desugars to it; the plan hashes it), values renamed in order"),
        )))
    fields.extend([
        PlanField("target", legal=Unbounded("str"), pinnable=False, rules=(
            DefaultRule("target_arch", lambda _f: True, tgt.arch, "derived", "the program's target"),
        )),
        PlanField("family", legal=ChoiceSet(("attention",)), pinnable=False, rules=(
            DefaultRule("attn_family", lambda _f: True, "attention", "derived",
                        "from the tree: no reduction is a map; a row reduction and a full-size output a "
                        "row program; only row-shaped outputs a reduction"),
        )),
        PlanField("attn.op", legal=Unbounded("str"), pinnable=False, rules=(
            DefaultRule("attn_op", lambda _f: True, op, "derived", "causal GQA attention primitive"),
        )),
    ])

    if is_tc:
        fields.append(PlanField("attn.softmax_order", legal=Unbounded("dict"), pinnable=False, rules=(
            DefaultRule("attn_softmax_order", lambda _f: True, order.to_dict(), "derived",
                        f"declared SoftmaxOrder: {order.canonical_text()}"),
        )))
        if is_tcgen05:
            bc = order.block
            fields.extend([
                PlanField("mma_op", legal=ChoiceSet(("tcgen05.MmaF16BF16Op",)), pinnable=False, rules=(
                    DefaultRule("attn_tcgen05_mma_op", lambda _f: True, "tcgen05.MmaF16BF16Op", "derived",
                                "SM100/SM103 tcgen05 online-softmax causal GQA prefill attention"),
                )),
                PlanField("attn.head_dim", legal=ChoiceSet((64, 128, 256)), pinnable=False, rules=(
                    DefaultRule("attn_tcgen05_head_dim", lambda _f: True, d_val, "derived",
                                lambda _f, _v, r: f"compiled head dimension for {128 * int(r['tcgen05.q_stage'])}x{bc} tcgen05 Tensor-Core prefill"),
                ), inputs=("tcgen05.q_stage",)),
                PlanField("attn.tile_qkv", inputs=("tcgen05.q_stage", "tcgen05.attn_cta_group"), legal=Unbounded("tuple"), pinnable=False, rules=(
                    DefaultRule("attn_tcgen05_tile_qkv", lambda _f: True,
                                lambda _f, r: (128 * int(r["tcgen05.q_stage"]) * int(r.get("tcgen05.attn_cta_group", 1)), bc, d_val), "derived",
                                lambda _f, v, _r: f"Br={v[0]}, Bc={v[1]}, D={v[2]} TMA + tcgen05 TMEM tiles"),
                )),
                PlanField("tcgen05.attn_cta_group", inputs=("tcgen05.q_stage", "tcgen05.correction_wg", "tcgen05.pack_gqa"), legal=ChoiceSet((1, 2)), rules=(
                    DefaultRule(
                        "attn_tcgen05_cta_group_2cta_measured",
                        lambda f: not f.has_diag_pin and not f.has_variant_pin and not (f.d_val == 128 and f.order.block == 128),
                        lambda _f, r: 2 if (int(r["tcgen05.q_stage"]) == 2 and bool(r["tcgen05.correction_wg"]) and not bool(r.get("tcgen05.pack_gqa", False))) else 1,
                        "measured",
                        "2-CTA cluster=(2,1,1) split-N K/V TMA attention (+23.5% on d128 to 811.2 TF/s, +32.06% on d64 to 375.1 TF/s, "
                        "+67.85% on b128_d64 to 394.9 TF/s, 0 B stack, 0 bit diffs vs sm_120a; [ev:r30-sm100-promotions]; "
                        "results/modal/goldens/r30_launch_l2_attn_b200.json; B200)",
                        evidence_card="b200",
                        evidence_ref="r30_launch_l2_attn_b200.json: 2-CTA+LPT wins on d128 (+23.5%), d64 (+32.1%), b128_d64 (+67.9%) (0 bit diffs)",
                    ),
                    DefaultRule(
                        "attn_tcgen05_cta_group_b128_d128_measured",
                        lambda f: not f.has_diag_pin and (f.has_variant_pin or (f.d_val == 128 and f.order.block == 128)),
                        1,
                        "measured",
                        "1-CTA rolled BS=128 + LPT edges 2-CTA on b128_d128 at B200 TDP ceiling (842.06 vs 834.59 TF/s, +47.96% vs prior v2, "
                        "68.4% of FA4, 0 B stack, 0 bit diffs; [ev:r30-sm100-promotions]; results/modal/goldens/r30_launch_l2_attn_b200.json; B200)",
                        evidence_card="b200",
                        evidence_ref="r30_launch_l2_attn_b200.json: b128_d128 1-CTA+LPT 842.06 TF/s vs 2-CTA 834.59 TF/s (0 bit diffs)",
                    ),
                    DefaultRule("attn_tcgen05_cta_group_diag", lambda _f: True, 1, "derived",
                                "1-CTA required for diagnostic tap mode"),
                )),
                PlanField("tcgen05.attn_lpt", inputs=("tcgen05.q_stage", "tcgen05.correction_wg"), legal=BoolDomain(), rules=(
                    DefaultRule(
                        "attn_tcgen05_lpt_measured",
                        lambda f: not f.has_diag_pin,
                        lambda _f, r: (int(r["tcgen05.q_stage"]) == 2 and bool(r["tcgen05.correction_wg"])),
                        "measured",
                        "LPT wave-aligned grid order (heads along X, longest causal Q-tiles along Y; eliminates 20.7% SM tail idle "
                        "from B200 ncu profile: +19.97% pure LPT on d128, +47.96% rolled+LPT on b128_d128 to 842.1 TF/s, "
                        "+32.06% on d64, +67.85% on b128_d64; 0 bit diffs; [ev:r30-sm100-promotions]; "
                        "results/modal/goldens/r30_launch_l2_attn_b200.json; B200)",
                        evidence_card="b200",
                        evidence_ref="r30_launch_l2_attn_b200.json: LPT +19.97%..+67.85% across all 4 attention programs (0 bit diffs)",
                    ),
                    DefaultRule("attn_tcgen05_lpt_diag", lambda _f: True, False, "derived",
                                "LPT disabled in diagnostic tap mode"),
                )),
                PlanField(
                    "tcgen05.q_stage",
                    legal=ChoiceSet((1, 2)),
                    extra_check=lambda v, f, _r: (
                        "head_dim=256 requires tcgen05.q_stage=1 (2-q-stage needs 2x256=512 O columns, leaving 0 columns for S/P in 512-col TMEM)"
                        if f.d_val >= 256 and int(v) != 1 else None
                    ),
                    rules=(
                    DefaultRule(
                        "attn_tcgen05_q_stage_d256", lambda f: f.d_val >= 256, 1, "derived",
                        "single-q-stage required for head_dim=256 (tS [0..Bc) + tO [128..384) = 384 <= 512 TMEM columns)",
                    ),
                    DefaultRule(
                        "attn_tcgen05_q_stage_diag", lambda f: f.has_diag_pin, 1, "derived",
                        "single-q-stage required for Call V diagnostic tap mode",
                    ),
                    DefaultRule(
                        "attn_tcgen05_q_stage_d64_measured",
                        lambda f: not f.has_diag_pin and f.d_val == 64 and f.order.block == 64, 2, "measured",
                        "2-q-stage 512-col ping-pong on d64 beats q_stage=1 by +18.84% interleaved on B200 T=8192 D=64 GQA 32/8 "
                        "(236.5 vs 199.0 TF/s, 1965 MHz locked, 0.22% max repeat spread, 0 bit diffs; results/modal/goldens/r28_launch_l1_b200.json; B200)",
                        evidence_card="b200",
                        evidence_ref="r28_launch_l1_b200.json: d64 default +18.84% vs q1 (0.22% spread, 1965 MHz)",
                    ),
                    DefaultRule(
                        "attn_tcgen05_q_stage_measured",
                        lambda f: not f.has_diag_pin and not (f.d_val == 64 and f.order.block == 64), 2, "measured",
                        "2-q-stage 512-col ping-pong required by T1-T3 (default-vs-default gain +29.4% on d128 325.8->421.7 TF/s, "
                        "+34.8% on b128_d128 282.0->380.1 TF/s on B200 T=8192 D=128 GQA 32/8; [ev:r27-sm100-promotions]; B200)",
                        evidence_card="b200",
                        evidence_ref="r27_launch_s2_b200.json: default-vs-default +29.4% d128, +34.8% b128_d128",
                    ),
                )),
                PlanField("tcgen05.attn_sched", inputs=("tcgen05.q_stage",), legal=ChoiceSet(("static", "clc")), rules=(
                    DefaultRule(
                        "attn_tcgen05_sched_d64_measured", lambda f: f.d_val == 64 and f.order.block == 64,
                        lambda _f, r: "clc" if int(r["tcgen05.q_stage"]) == 2 else "static", "measured",
                        "dynamic persistent CLC scheduler on d64 (+18.84% bundled default vs q1, 236.5 vs 199.0 TF/s, 1965 MHz, 0.22% spread; "
                        "results/modal/goldens/r28_launch_l1_b200.json; B200)",
                        evidence_card="b200",
                        evidence_ref="r28_launch_l1_b200.json: d64 default +18.84% vs q1 (0.22% spread, 1965 MHz)",
                    ),
                    DefaultRule(
                        "attn_tcgen05_sched_measured", lambda f: not (f.d_val == 64 and f.order.block == 64),
                        lambda _f, r: "clc" if int(r["tcgen05.q_stage"]) == 2 else "static", "measured",
                        lambda _f, v, _r: (
                            "dynamic persistent CLC scheduler beats static reverse-causal by +7.6% "
                            "(380.1 vs 353.1 TF/s, settled 0.00% spread, 0 bit diffs; [ev:r27-sm100-promotions]; B200)"
                            if v == "clc" else
                            "static reverse-causal scheduler for single-q-stage ([ev:r27-sm100-promotions]; B200)"
                        ),
                        evidence_card="b200",
                        evidence_ref="r27_launch_s2_b200.json: T3a CLC +7.6% (0 bit diffs)",
                    ),
                )),
                PlanField("tcgen05.warp_skip_unit_o", legal=BoolDomain(), omit_when_unpinned=True, rules=(
                    DefaultRule("attn_tcgen05_skip_unit_o_default", lambda _f: True, False, "derived",
                                "bit-neutral warp-uniform skip of tO rescale when all 32 lanes have rho == 1.0"),
                )),
                PlanField("tcgen05.attn_ptx_softmax", inputs=("tcgen05.q_stage",), legal=BoolDomain(), rules=(
                    DefaultRule(
                        "attn_tcgen05_softmax_v2_d64_measured", lambda f: f.d_val == 64 and f.order.block == 64,
                        lambda _f, r: int(r["tcgen05.q_stage"]) == 2, "measured",
                        "branchless softmax v2 on d64 (+18.84% bundled default vs q1, 236.5 vs 199.0 TF/s, 1965 MHz, 0.22% spread; "
                        "results/modal/goldens/r28_launch_l1_b200.json; B200)",
                        evidence_card="b200",
                        evidence_ref="r28_launch_l1_b200.json: d64 default +18.84% vs q1 (0.22% spread, 1965 MHz)",
                    ),
                    DefaultRule(
                        "attn_tcgen05_softmax_v2_measured", lambda f: not (f.d_val == 64 and f.order.block == 64),
                        lambda _f, r: int(r["tcgen05.q_stage"]) == 2, "measured",
                        "bit-exact pure-PTX branchless softmax + unmasked interior fast path + cvt.rn.bf16x2 "
                        "(+23.9%: 319.9 vs 258.1 TF/s, settled 0.00% spread, 0 bit diffs; [ev:r27-sm100-promotions]; B200)",
                        evidence_card="b200",
                        evidence_ref="r27_launch_s2_b200.json: T0 +23.9% (0 bit diffs)",
                    ),
                )),
                PlanField("tcgen05.correction_wg", inputs=("tcgen05.q_stage",), legal=BoolDomain(), rules=(
                    DefaultRule(
                        "attn_tcgen05_correction_wg_d64_measured", lambda f: f.d_val == 64 and f.order.block == 64,
                        lambda _f, r: int(r["tcgen05.q_stage"]) == 2, "measured",
                        "512-thread Correction WG on d64 (+18.84% bundled default vs q1, 236.5 vs 199.0 TF/s, 1965 MHz, 0.22% spread; "
                        "results/modal/goldens/r28_launch_l1_b200.json; B200)",
                        evidence_card="b200",
                        evidence_ref="r28_launch_l1_b200.json: d64 default +18.84% vs q1 (0.22% spread, 1965 MHz)",
                    ),
                    DefaultRule(
                        "attn_tcgen05_correction_wg_measured", lambda f: not (f.d_val == 64 and f.order.block == 64),
                        lambda _f, r: int(r["tcgen05.q_stage"]) == 2, "measured",
                        "512-thread 4-warpgroup split (192/192/72/56 = 65,536 regs; 136-152 B compiler stack) "
                        "(+5.5%: 337.4 vs 319.9 TF/s, settled 0.00% spread, 0 bit diffs; [ev:r27-sm100-promotions]; B200)",
                        evidence_card="b200",
                        evidence_ref="r27_launch_s2_b200.json: T1 +5.5% (0 bit diffs)",
                    ),
                )),
                PlanField("tcgen05.pack_gqa", legal=BoolDomain(), omit_when_unpinned=True, rules=(
                    DefaultRule("attn_tcgen05_pack_gqa_default", lambda _f: True, False, "derived",
                                "pack GQA query heads per KV head (measured -4.0% on B200; kept off by default)"),
                )),
                PlanField("tcgen05.attn_opt", inputs=("tcgen05.q_stage", "tcgen05.correction_wg", "tcgen05.attn_ptx_softmax"), legal=ChoiceSet(("v1", "v2")), rules=(
                    DefaultRule(
                        "attn_tcgen05_opt_d128_measured", lambda f: f.d_val == 128 and f.order.block == 64,
                        lambda _f, r: "v2" if (int(r["tcgen05.q_stage"]) == 2 and bool(r["tcgen05.correction_wg"]) and bool(r["tcgen05.attn_ptx_softmax"])) else "v1",
                        "measured",
                        "zero-spill in-place BF16 softmax + early rho overlap + packed f32x2 + x32 Correction WG "
                        "(+55.81%: 655.66 vs 420.82 TF/s, 1965 MHz, 0.172% spread, 0 B stack, 0 bit diffs vs sm_120a; "
                        "[ev:r29-sm100-promotions]; results/modal/goldens/r29_launch_l1_b200.json; B200)",
                        evidence_card="b200",
                        evidence_ref="r29_launch_l1_b200.json: d128 v2 +55.81% vs v1 (0.172% spread, 0 bit diffs)",
                    ),
                    DefaultRule(
                        "attn_tcgen05_opt_b128_d128_measured", lambda f: f.d_val == 128 and f.order.block == 128,
                        lambda _f, r: "v2" if (int(r["tcgen05.q_stage"]) == 2 and bool(r["tcgen05.correction_wg"]) and bool(r["tcgen05.attn_ptx_softmax"])) else "v1",
                        "measured",
                        "zero-spill in-place BF16 softmax + early rho overlap + packed f32x2 + x32 Correction WG "
                        "(+49.93%: 569.23 vs 379.65 TF/s, 1965 MHz, 0.312% spread, 0 B stack, 0 bit diffs vs v1; "
                        "[ev:r29-sm100-promotions]; results/modal/goldens/r29_launch_l1_b200.json; B200)",
                        evidence_card="b200",
                        evidence_ref="r29_launch_l1_b200.json: b128_d128 v2 +49.93% vs v1 (0.312% spread, 0 bit diffs)",
                    ),
                    DefaultRule(
                        "attn_tcgen05_opt_d64_measured", lambda f: f.d_val == 64 and f.order.block == 64,
                        lambda _f, r: "v2" if (int(r["tcgen05.q_stage"]) == 2 and bool(r["tcgen05.correction_wg"]) and bool(r["tcgen05.attn_ptx_softmax"])) else "v1",
                        "measured",
                        "zero-spill in-place BF16 softmax + early rho overlap + packed f32x2 + x32 Correction WG "
                        "(+53.29%: 284.73 vs 185.75 TF/s, 1965 MHz, 0.095% spread, 0 B stack, 0 bit diffs vs sm_120a; "
                        "[ev:r29-sm100-promotions]; results/modal/goldens/r29_launch_l1_b200.json; B200)",
                        evidence_card="b200",
                        evidence_ref="r29_launch_l1_b200.json: d64 v2 +53.29% vs v1 (0.095% spread, 0 bit diffs)",
                    ),
                    DefaultRule(
                        "attn_tcgen05_opt_b128_d64_measured", lambda _f: True,
                        lambda _f, r: "v2" if (int(r["tcgen05.q_stage"]) == 2 and bool(r["tcgen05.correction_wg"]) and bool(r["tcgen05.attn_ptx_softmax"])) else "v1",
                        "measured",
                        "zero-spill in-place BF16 softmax + early rho overlap + packed f32x2 + x32 Correction WG "
                        "(measured on B200 with 2-CTA+LPT: +67.85% to 394.93 TF/s, 1965 MHz, 0.05% spread, 0 B stack, 0 bit diffs vs sm_120a; "
                        "[ev:r30-sm100-promotions]; results/modal/goldens/r30_launch_l2_attn_b200.json; B200)",
                        evidence_card="b200",
                        evidence_ref="r30_launch_l2_attn_b200.json: b128_d64 2-CTA+LPT +67.85% to 394.93 TF/s (0 bit diffs)",
                    ),
                )),
                PlanField("tcgen05.use_tma_o", inputs=("tcgen05.correction_wg", "tcgen05.pack_gqa"), legal=BoolDomain(), rules=(
                    DefaultRule(
                        "attn_tcgen05_use_tma_o_d64_measured", lambda f: f.d_val == 64 and f.order.block == 64,
                        lambda _f, r: bool(r["tcgen05.correction_wg"]) and not bool(r["tcgen05.pack_gqa"]), "measured",
                        "TMA sO store on d64 (+18.84% bundled default vs q1, 236.5 vs 199.0 TF/s, 1965 MHz, 0.22% spread; "
                        "results/modal/goldens/r28_launch_l1_b200.json; B200)",
                        evidence_card="b200",
                        evidence_ref="r28_launch_l1_b200.json: d64 default +18.84% vs q1 (0.22% spread, 1965 MHz)",
                    ),
                    DefaultRule(
                        "attn_tcgen05_use_tma_o_measured", lambda f: not (f.d_val == 64 and f.order.block == 64),
                        lambda _f, r: bool(r["tcgen05.correction_wg"]) and not bool(r["tcgen05.pack_gqa"]), "measured",
                        "SMEM-staged 128x64 TMA sO epilogue store inside Correction warpgroup "
                        "(+4.6%: 353.1 vs 337.4 TF/s, settled 0.00% spread, 0 bit diffs; [ev:r27-sm100-promotions]; B200)",
                        evidence_card="b200",
                        evidence_ref="r27_launch_s2_b200.json: T2 +4.6% (0 bit diffs)",
                    ),
                )),
                PlanField(
                    "tcgen05.attn_so_stages",
                    inputs=("tcgen05.use_tma_o", "tcgen05.attn_opt"),
                    legal=ChoiceSet((1, 2)),
                    omit_when_unpinned=not ((d_val == 128 and bc == 128) or (d_val == 64 and bc == 64)),
                    rules=(
                        DefaultRule(
                            "attn_tcgen05_so_stages_v3_measured",
                            lambda f: (f.d_val == 128 and f.order.block == 128) or (f.d_val == 64 and f.order.block == 64),
                            lambda _f, r: 2 if (bool(r["tcgen05.use_tma_o"]) and str(r.get("tcgen05.attn_opt", "v2")) == "v2") else 1,
                            "measured",
                            "2-stage async TMA sO epilogue + early o_pipe release "
                            "(+1.17% settled exact / +3.66% settled 870.6 TF/s skip on b128_d128, "
                            "+1.88% settled 450.2 TF/s on d64, 0 bit diffs; [ev:r32-b200-promotions]; B200)",
                            evidence_card="b200",
                            evidence_ref="r32_launch_l2_perf_b200.json: so2+prefetch settled win (0 bit diffs)",
                        ),
                        DefaultRule(
                            "attn_tcgen05_so_stages_default", lambda _f: True, 1, "derived",
                            "sO TMA epilogue SMEM staging ring depth (2 = double-buffered async TMA store + early o_pipe release)",
                        ),
                    ),
                ),
                PlanField(
                    "tcgen05.attn_rescale_pipe",
                    inputs=("tcgen05.correction_wg", "tcgen05.attn_opt"),
                    legal=ChoiceSet(("none", "prefetch", "x64")),
                    omit_when_unpinned=not ((d_val == 128 and bc == 128) or (d_val == 64 and bc == 64)),
                    rules=(
                        DefaultRule(
                            "attn_tcgen05_rescale_pipe_v3_measured",
                            lambda f: (f.d_val == 128 and f.order.block == 128) or (f.d_val == 64 and f.order.block == 64),
                            lambda _f, r: "prefetch" if (bool(r["tcgen05.correction_wg"]) and str(r.get("tcgen05.attn_opt", "v2")) == "v2") else "none",
                            "measured",
                            "overlapped x16 TMEM Ld/mul/St rescale in Correction WG "
                            "(+1.17% settled exact / +3.66% settled 870.6 TF/s skip on b128_d128, "
                            "+1.88% settled 450.2 TF/s on d64, 0 B stack, 0 bit diffs; [ev:r32-b200-promotions]; B200)",
                            evidence_card="b200",
                            evidence_ref="r32_launch_l2_perf_b200.json: so2+prefetch settled win (0 bit diffs)",
                        ),
                        DefaultRule(
                            "attn_tcgen05_rescale_pipe_default", lambda _f: True, "none", "derived",
                            "Correction WG TMEM O-rescale pipelining ('prefetch' = overlapped x16 Ld/mul/St, 'x64' = wide x64 Ld/St)",
                        ),
                    ),
                ),
                PlanField(
                    "tcgen05.attn_unified_softmax",
                    inputs=("tcgen05.correction_wg", "tcgen05.attn_opt", "tcgen05.attn_cta_group"),
                    legal=BoolDomain(),
                    omit_when_unpinned=not (d_val == 128 and bc == 128),
                    rules=(
                        DefaultRule(
                            "attn_tcgen05_unified_softmax_v4_measured",
                            lambda f: (f.d_val == 128 and f.order.block == 128 and not f.has_diag_pin),
                            lambda _f, r: (
                                bool(r["tcgen05.correction_wg"])
                                and str(r.get("tcgen05.attn_opt", "v2")) == "v2"
                                and int(r.get("tcgen05.attn_cta_group", 1)) == 1
                            ),
                            "measured",
                            "unified WG0/WG1 softmax body + hoisted TMA sO partition on 1-CTA b128_d128 "
                            "(+0.68% settled 842.24 TF/s @ 8K GQA, +0.97% 842.22 TF/s @ 16K MHA, -20.6% PTX lines, "
                            "0 B stack, 0 bit diffs; [ev:r33-velocity-fa4-b200]; results/modal/r33_launch_l2_fa4_fwd_b200.json; B200)",
                            evidence_card="b200",
                            evidence_ref="r33_launch_l2_fa4_fwd_b200.json: v4_u_clc2 settled win on b128_d128 (0 bit diffs)",
                        ),
                        DefaultRule(
                            "attn_tcgen05_unified_softmax_default", lambda _f: True, False, "derived",
                            "unify WG0 & WG1 softmax code body on 1-CTA (halving softmax I-cache footprint) and hoist TMA sO partitioning",
                        ),
                    ),
                ),
                PlanField(
                    "tcgen05.attn_clc_stages",
                    inputs=("tcgen05.correction_wg", "tcgen05.attn_opt", "tcgen05.attn_cta_group", "tcgen05.attn_sched"),
                    legal=ChoiceSet((1, 2)),
                    omit_when_unpinned=not (d_val == 128 and bc == 128),
                    rules=(
                        DefaultRule(
                            "attn_tcgen05_clc_stages_v4_measured",
                            lambda f: (f.d_val == 128 and f.order.block == 128 and not f.has_diag_pin),
                            lambda _f, r: 2 if (
                                bool(r["tcgen05.correction_wg"])
                                and str(r.get("tcgen05.attn_opt", "v2")) == "v2"
                                and int(r.get("tcgen05.attn_cta_group", 1)) == 1
                                and str(r.get("tcgen05.attn_sched", "clc")) == "clc"
                            ) else 1,
                            "measured",
                            "2-stage CLC ring + early Q release on 1-CTA b128_d128 "
                            "(+0.68% settled 842.24 TF/s @ 8K GQA, +0.97% 842.22 TF/s @ 16K MHA, "
                            "0 B stack, 0 bit diffs; [ev:r33-velocity-fa4-b200]; results/modal/r33_launch_l2_fa4_fwd_b200.json; B200)",
                            evidence_card="b200",
                            evidence_ref="r33_launch_l2_fa4_fwd_b200.json: v4_u_clc2 settled win on b128_d128 (0 bit diffs)",
                        ),
                        DefaultRule(
                            "attn_tcgen05_clc_stages_default", lambda _f: True, 1, "derived",
                            "CLC tile-scheduler ring depth (2 = decouple Correction WG sO epilogue from next-tile Q/K prefetch + early Q release)",
                        ),
                    ),
                ),
                PlanField(
                    "tcgen05.attn_so_alias_sq",
                    legal=BoolDomain(),
                    omit_when_unpinned=True,
                    rules=(
                        DefaultRule(
                            "attn_tcgen05_so_alias_sq_default", lambda _f: True, False, "derived",
                            "alias TMA sO epilogue staging over sQ0 SMEM (reclaiming 32 KiB on 1-CTA b128_d128 so kv_stages=3 fits)",
                        ),
                    ),
                ),
                PlanField(
                    "tcgen05.attn_o_interior_skip",
                    legal=BoolDomain(),
                    omit_when_unpinned=True,
                    rules=(
                        DefaultRule(
                            "attn_tcgen05_o_interior_skip_default", lambda _f: True, False, "derived",
                            "skip redundant interior o_pipe tcgen05.commit on non-final KV steps (ordered via s_pipe->corr_pipe + o_res_pipe)",
                        ),
                    ),
                ),
                PlanField(
                    "tcgen05.attn_ring_pipeline",
                    inputs=(
                        "tcgen05.q_stage",
                        "tcgen05.correction_wg",
                        "tcgen05.use_tma_o",
                        "tcgen05.attn_opt",
                        "tcgen05.attn_cta_group",
                        "tcgen05.pack_gqa",
                        "tcgen05.attn_so_alias_sq",
                        "tcgen05.attn_o_interior_skip",
                    ),
                    legal=BoolDomain(),
                    omit_when_unpinned=not ((d_val == 128 and bc == 128) or ((_variant_pin_active or _pdl_pin_active) and d_val <= 128)),
                    rules=(
                        DefaultRule(
                            "attn_tcgen05_v5_pipeline_b128_d128_measured",
                            lambda f: ((f.d_val == 128 and f.order.block == 128) or ((f.has_variant_pin or f.has_pdl_pin) and f.d_val <= 128)) and not f.has_diag_pin,
                            lambda f, r: (
                                (
                                    int(r.get("tcgen05.attn_cta_group", 1)) in (1, 2)
                                    if (f.has_variant_pin or f.has_pdl_pin)
                                    else int(r.get("tcgen05.attn_cta_group", 1)) == 1
                                )
                                and int(r.get("tcgen05.q_stage", 1)) == 2
                                and bool(r.get("tcgen05.correction_wg", False))
                                and bool(r.get("tcgen05.use_tma_o", False))
                                and str(r.get("tcgen05.attn_opt", "v2")) == "v2"
                                and not bool(r.get("tcgen05.pack_gqa", False))
                                and not bool(r.get("tcgen05.attn_so_alias_sq", False))
                                and not bool(r.get("tcgen05.attn_o_interior_skip", False))
                            ),
                            "measured",
                            "FA4-style v5.1 exact pipeline on 1-CTA b128_d128 (+30.85% settled 1069.1 vs 817.06 TF/s @ 8K GQA, "
                            "+33.83% settled 1078.22 vs 805.68 TF/s @ 16K MHA, unified sKV[3] ring, full-width sO[2] + w13 epilogue warp, "
                            "peeled unrolled 4x32 softmax + deferred row_sum, 0 B stack, 0 bit diffs; "
                            "[ev:r34-fa4-parity-b200]; results/modal/r34_launch_l3_fa4_final_b200.json; B200)",
                            evidence_card="b200",
                            evidence_ref="r34_launch_l3_fa4_final_b200.json: v51_exact +30.85% 8K GQA / +33.83% 16K MHA vs v4_u_clc2 (0 bit diffs)",
                        ),
                        DefaultRule(
                            "attn_tcgen05_v5_pipeline_default", lambda _f: True, False, "derived",
                            "FA4-style v5 pipeline: 192/192/72/56 regs, unified sKV[3] ring, full-width sO[2] + w13 epilogue warp, fused s_p_o/p_lastsplit/o_acc_done, peeled unrolled 4x32 softmax + deferred row_sum",
                        ),
                    ),
                ),
                PlanField(
                    "tcgen05.attn_pack_gqa_4d",
                    legal=BoolDomain(),
                    omit_when_unpinned=True,
                    rules=(
                        DefaultRule(
                            "attn_tcgen05_pack_gqa_4d_default", lambda _f: True, False, "derived",
                            "TMA-native 4D pack_gqa folding (gqa, T) into mode 0 for hardware UTMALDG.4D (Q) and UTMASTG.4D (O) on v5",
                        ),
                    ),
                ),
                PlanField(
                    "tcgen05.attn_pack_gqa_group",
                    legal=ChoiceSet((2, 4, 8, 16)),
                    omit_when_unpinned=True,
                    rules=(
                        DefaultRule(
                            "attn_tcgen05_pack_gqa_group_default", lambda _f: True, 4, "derived",
                            "GQA head-group divisor of BM=128 compiled into 4D TMA descriptors when tcgen05.attn_pack_gqa_4d=True",
                        ),
                    ),
                ),
                PlanField(
                    "tcgen05.attn_clc_late_claim",
                    legal=BoolDomain(),
                    omit_when_unpinned=True,
                    rules=(
                        DefaultRule(
                            "attn_tcgen05_clc_late_claim_default", lambda _f: True, False, "derived",
                            "prefetch next CLC tile in fused w14 TMA+CLC warp after issuing current tile K/V TMA loads",
                        ),
                    ),
                ),
                PlanField(
                    "tcgen05.attn_p_release_cols",
                    legal=ChoiceSet((32, 64, 96)),
                    omit_when_unpinned=True,
                    rules=(
                        DefaultRule(
                            "attn_tcgen05_p_release_cols_default", lambda _f: True, 96, "derived",
                            "number of P columns written before releasing s_p_o.empty to start PV MMA early (32, 64, or 96)",
                        ),
                    ),
                ),
                PlanField(
                    "tcgen05.attn_split_qk",
                    legal=BoolDomain(),
                    omit_when_unpinned=True,
                    rules=(
                        DefaultRule(
                            "attn_tcgen05_split_qk_default", lambda _f: True, False, "derived",
                            "split next-tile QK^T GEMM into two 64-K halves around PV MMA on v5",
                        ),
                    ),
                ),
                PlanField(
                    "tcgen05.attn_l2_group",
                    legal=ChoiceSet((1, 2, 4, 8)),
                    omit_when_unpinned=True,
                    rules=(
                        DefaultRule(
                            "attn_tcgen05_l2_group_default", lambda _f: True, 1, "derived",
                            "L2-locality tile swizzle group size along Q-tile axis for CLC LPT scheduler (1 = pure head-fastest)",
                        ),
                    ),
                ),
                PlanField(
                    "attn.ex2_checkerboard",
                    legal=BoolDomain(),
                    omit_when_unpinned=True,
                    error_code="E-CONTRACT",
                    extra_check=lambda v, f, _r: (
                        "attn.ex2_checkerboard=True requires program text to declare contract 'attn_ex2_emu'"
                        if bool(v) and "attn_ex2_emu" not in (f.prog.contracts or ())
                        else None
                    ),
                    rules=(
                        DefaultRule(
                            "attn_ex2_checkerboard_default", lambda _f: True, False, "derived",
                            "opt-in sub-partition checkerboard MUFU/FMA exp2 split (1 MUFU warp + 1 FMA warp per SMSP 0..3)",
                        ),
                    ),
                ),
                PlanField(
                    "attn.causal",
                    legal=BoolDomain(),
                    omit_when_unpinned=True,
                    rules=(
                        DefaultRule(
                            "attn_causal_default", lambda _f: True, True, "derived",
                            "causal lower-triangular mask (False = dense full-sequence attention)",
                        ),
                    ),
                ),
                PlanField(
                    "attn.softcap",
                    legal=Unbounded("nonneg_float"),
                    omit_when_unpinned=True,
                    rules=(
                        DefaultRule(
                            "attn_softcap_default", lambda _f: True, 0.0, "derived",
                            "logit softcap value (> 0 applies cap * tanh(score / cap) before masking/softmax)",
                        ),
                    ),
                ),
                PlanField(
                    "attn.alibi",
                    legal=BoolDomain(),
                    omit_when_unpinned=True,
                    rules=(
                        DefaultRule(
                            "attn_alibi_default", lambda _f: True, False, "derived",
                            "enable ALiBi geometric per-head linear distance bias (-slope_h * |q_pos - k_pos|)",
                        ),
                    ),
                ),
                PlanField(
                    "attn.alibi_scale",
                    legal=Unbounded("pos_float"),
                    omit_when_unpinned=True,
                    rules=(
                        DefaultRule(
                            "attn_alibi_scale_default", lambda _f: True, 1.0, "derived",
                            "multiplier applied to ALiBi per-head slopes when attn.alibi=True",
                        ),
                    ),
                ),
                PlanField(
                    "attn.sink_logit",
                    legal=Unbounded("opt_float"),
                    omit_when_unpinned=True,
                    rules=(
                        DefaultRule(
                            "attn_sink_logit_default", lambda _f: True, None, "derived",
                            "virtual attention-sink logit folded into online softmax denominator (zero extra KV tiles)",
                        ),
                    ),
                ),
                PlanField(
                    "attn.score_mod",
                    legal=Unbounded("opt_str"),
                    omit_when_unpinned=True,
                    rules=(
                        DefaultRule(
                            "attn_score_mod_default", lambda _f: True, None, "derived",
                            "canonical JSON of declarative ScoreExpr applied to scaled logits before masking/softmax",
                        ),
                    ),
                ),
                PlanField(
                    "attn.batched_4d",
                    legal=BoolDomain(),
                    omit_when_unpinned=True,
                    rules=(
                        DefaultRule(
                            "attn_batched_4d_default", lambda _f: True, False, "derived",
                            "4-D (B, H, T, D) batched attention physical layout (flattened zero-copy to 2-D Schema-8 ABI)",
                        ),
                    ),
                ),
                PlanField(
                    "attn.block_mask",
                    legal=BoolDomain(),
                    omit_when_unpinned=True,
                    rules=(
                        DefaultRule(
                            "attn_block_mask_default", lambda _f: True, False, "derived",
                            "enable CSR BlockMask (kv_num_blocks, kv_indices) O(1) sparse KV block skipping",
                        ),
                    ),
                ),
                PlanField(
                    "attn.mask_mod",
                    legal=Unbounded("opt_str"),
                    omit_when_unpinned=True,
                    rules=(
                        DefaultRule(
                            "attn_mask_mod_default", lambda _f: True, None, "derived",
                            "canonical JSON of declarative ScoreCond elementwise mask applied on partial BlockMask tiles",
                        ),
                    ),
                ),
                PlanField(
                    "attn.doc_mask",
                    legal=BoolDomain(),
                    omit_when_unpinned=True,
                    rules=(
                        DefaultRule(
                            "attn_doc_mask_default", lambda _f: True, False, "derived",
                            "enable exact unaligned multi-document doc_id[b, q] == doc_id[b, k] masking on partial blocks",
                        ),
                    ),
                ),
                PlanField(
                    "attn.key_mask",
                    legal=BoolDomain(),
                    omit_when_unpinned=True,
                    rules=(
                        DefaultRule(
                            "attn_key_mask_default", lambda _f: True, False, "derived",
                            "enable zero-copy per-batch boolean/uint8 key_mask[B, TKV] key padding mask",
                        ),
                    ),
                ),
                PlanField(
                    "attn.head_bias",
                    legal=BoolDomain(),
                    omit_when_unpinned=True,
                    rules=(
                        DefaultRule(
                            "attn_head_bias_default", lambda _f: True, False, "derived",
                            "enable 1-D per-head float32 bias tensor head_bias[H_q] readable via score_mod",
                        ),
                    ),
                ),
                PlanField(
                    "attn.score_bias",
                    legal=BoolDomain(),
                    omit_when_unpinned=True,
                    rules=(
                        DefaultRule(
                            "attn_score_bias_default", lambda _f: True, False, "derived",
                            "enable broadcastable float32 additive score_bias tensor (relative bias / triangle_attention)",
                        ),
                    ),
                ),
                PlanField(
                    "attn.fixed_shift",
                    legal=BoolDomain(),
                    omit_when_unpinned=("attn_fixed_shift" not in (g.contracts or ())),
                    error_code="E-CONTRACT",
                    extra_check=lambda v, f, _r: (
                        "attn.fixed_shift=True requires program text to declare contract 'attn_fixed_shift'"
                        if bool(v) and "attn_fixed_shift" not in (f.prog.contracts or ())
                        else None
                    ),
                    rules=(
                        DefaultRule(
                            "attn_fixed_shift_contract",
                            lambda f: "attn_fixed_shift" in (f.prog.contracts or ()),
                            True,
                            "derived",
                            "opt-in OPT_CONTRACT('attn_fixed_shift'): fixed-shift streaming softmax skipping running-max sRho sync and all interior tO rescaling",
                        ),
                        DefaultRule(
                            "attn_fixed_shift_default", lambda _f: True, False, "derived",
                            "standard online softmax with running-max rescaling",
                        ),
                    ),
                ),
                PlanField(
                    "attn.fixed_shift_val",
                    legal=Unbounded("float"),
                    omit_when_unpinned=True,
                    error_code="E-CONTRACT",
                    extra_check=lambda v, f, _r: (
                        "attn.fixed_shift_val requires program text to declare contract 'attn_fixed_shift'"
                        if float(v) != 0.0 and "attn_fixed_shift" not in (f.prog.contracts or ())
                        else None
                    ),
                    rules=(
                        DefaultRule(
                            "attn_fixed_shift_val_default", lambda _f: True, 0.0, "derived",
                            "constant shift value (natural log units) subtracted from scaled scores in fixed-shift streaming softmax",
                        ),
                    ),
                ),
                PlanField(
                    "attn.fast_softmax",
                    legal=BoolDomain(),
                    omit_when_unpinned=("attn_fast_softmax" not in (g.contracts or ())),
                    error_code="E-CONTRACT",
                    extra_check=lambda v, f, _r: (
                        "attn.fast_softmax=True requires program text to declare contract 'attn_fast_softmax'"
                        if bool(v) and "attn_fast_softmax" not in (f.prog.contracts or ())
                        else None
                    ),
                    rules=(
                        DefaultRule(
                            "attn_fast_softmax_contract",
                            lambda f: "attn_fast_softmax" in (f.prog.contracts or ()),
                            True,
                            "derived",
                            "opt-in OPT_CONTRACT('attn_fast_softmax'): fused FMA scale-sub, packed f32x2_quad row_sum, reverse causal KV order, rcp.approx.ftz.f32 final 1/d",
                        ),
                        DefaultRule(
                            "attn_fast_softmax_default", lambda _f: True, False, "derived",
                            "bit-exact default online softmax (no OPT_CONTRACT('attn_fast_softmax'))",
                        ),
                    ),
                ),
                PlanField(
                    "tcgen05.kv_stages",
                    inputs=("tcgen05.q_stage", "tcgen05.attn_cta_group", "tcgen05.attn_ring_pipeline"),
                    legal=IntRange(2, 6),
                    extra_check=lambda v, _f, r: (
                        "tcgen05.kv_stages > 4 requires tcgen05.attn_ring_pipeline=True and tcgen05.attn_cta_group=2"
                        if int(v) > 4
                        and not (
                            bool(r.get("tcgen05.attn_ring_pipeline", False))
                            and int(r.get("tcgen05.attn_cta_group", 1)) == 2
                        )
                        else None
                    ),
                    rules=(
                    DefaultRule(
                        "attn_tcgen05_kv_stages_d128_measured", lambda f: f.d_val == 128 and f.order.block == 64,
                        lambda _f, r: 3 if bool(r.get("tcgen05.attn_ring_pipeline", False)) else 2,
                        "measured",
                        "2-stage K/V TMA pipeline ring on d128 (+0.25% on v2: 658.29 vs 656.63 TF/s, 1965 MHz, "
                        "0.114% vs 0.176% spread, -101.8 W power, 0 bit diffs vs sm_120a; also +1.39% on v1; "
                        "[ev:r29-sm100-promotions]; results/modal/goldens/r29_launch_l1_b200.json; B200)",
                        evidence_card="b200",
                        evidence_ref="r29_launch_l1_b200.json: d128 v2 kv2 +0.25% & -101.8 W vs kv3 (0 bit diffs)",
                    ),
                    DefaultRule(
                        "attn_tcgen05_kv_stages_arbitrary", lambda _f: True,
                        lambda _f, r: (
                            3 if (
                                bool(r.get("tcgen05.attn_ring_pipeline", False))
                                or (
                                    int(r["tcgen05.q_stage"]) == 2
                                    and (bc == 64 or d_val == 64 or int(r.get("tcgen05.attn_cta_group", 1)) == 2)
                                )
                            ) else 2
                        ),
                        "arbitrary",
                        lambda _f, v, r: (
                            "3-stage unified sKV ring (96 KiB, K/V aliased) fitting 232 KiB SMEM alongside sQ[2] and full-width sO[2]"
                            if bool(r.get("tcgen05.attn_ring_pipeline", False)) else (
                                "3-stage K/V TMA pipeline ring for 2-CTA split-N K/V tiles (halved 16 KiB/tile SMEM)"
                                if (v == 3 and int(r.get("tcgen05.attn_cta_group", 1)) == 2 and bc > 64 and d_val > 64) else (
                                    "3-stage K/V TMA pipeline ring for D=64 tiles (bit-verified on B200)"
                                    if v == 3 else
                                    "2-stage K/V TMA pipeline ring fitting 232 KiB SMEM for 128x128 tiles"
                                )
                            )
                        ),
                    ),
                )),
                PlanField("tcgen05.tmem_cols", inputs=("tcgen05.q_stage",), legal=ChoiceSet((256, 512)), pinnable=False, rules=(
                    DefaultRule("attn_tcgen05_tmem_cols", lambda _f: True,
                                lambda f, r: 512 if (int(r["tcgen05.q_stage"]) == 2 or f.d_val >= 256) else 256, "derived",
                                lambda f, _v, r: (
                                    "single-q-stage D=256 TMEM allocation (S/P [0..128), O [128..384) <= 512)" if (int(r["tcgen05.q_stage"]) == 1 and f.d_val >= 256) else
                                    "Step 1 single-q-stage TMEM allocation (S/P [0..128), O [128..256))" if int(r["tcgen05.q_stage"]) == 1 else
                                    "Stage 5 FA4 2-q-stage ping-pong TMEM allocation (S0/P0 [0..128), S1/P1 [128..256), O0 [256..384), O1 [384..512))"
                                )),
                )),
                PlanField("smem_capacity", legal=Unbounded("pos_int"), pinnable=False, rules=(
                    DefaultRule("attn_tcgen05_smem_cap", lambda _f: True, tgt.smem_capacity, "derived",
                                "target per-block shared memory budget"),
                )),
                PlanField("threads", inputs=("tcgen05.q_stage", "tcgen05.attn_sched", "tcgen05.correction_wg"), legal=ChoiceSet((192, 384, 512)), pinnable=False, rules=(
                    DefaultRule("attn_tcgen05_threads", lambda _f: True,
                                lambda _f, r: (
                                    512 if r.get("tcgen05.correction_wg")
                                    else (192 if int(r["tcgen05.q_stage"]) == 1 else 384)
                                ), "derived",
                                lambda _f, _v, r: (
                                    f"16 warps (4 warpgroups, 65,536-reg CTAPOOL): 4 softmax0 (192r) + 4 softmax1 (192r) + "
                                    f"4 correction (72r) + 1 MMA + 1 TMA + {'1 CLC + 1 pad' if r['tcgen05.attn_sched'] == 'clc' else '2 pad'} (56r)"
                                    if r.get("tcgen05.correction_wg") else (
                                        "6 warps: 4 softmax+rescale (128 threads, 1 row/thread) + 1 MMA/TMEM + 1 TMA loader"
                                        if int(r["tcgen05.q_stage"]) == 1 else
                                        f"12 warps (3 warpgroups): 4 softmax0 + 4 softmax1 + 1 MMA + 1 TMA + "
                                        f"{'1 CLC scheduler + 1 pad' if r['tcgen05.attn_sched'] == 'clc' else '2 pad'}"
                                    )
                                )),
                )),
                PlanField("grid", inputs=("tcgen05.q_stage", "tcgen05.attn_cta_group", "tcgen05.attn_lpt"), legal=Unbounded("str"), pinnable=False, rules=(
                    DefaultRule("attn_tcgen05_grid", lambda _f: True,
                                lambda _f, r: (
                                    (
                                        f"(h_q * 2, ceil(t_len / {256 * int(r['tcgen05.q_stage'])}), 1)"
                                        if bool(r.get("tcgen05.attn_lpt", False))
                                        else f"(ceil(t_len / {256 * int(r['tcgen05.q_stage'])}) * 2, h_q, 1)"
                                    )
                                    if int(r.get("tcgen05.attn_cta_group", 1)) == 2 else (
                                        f"(h_q, ceil(t_len / {128 * int(r['tcgen05.q_stage'])}), 1)"
                                        if bool(r.get("tcgen05.attn_lpt", False))
                                        else f"(ceil(t_len / {128 * int(r['tcgen05.q_stage'])}), h_q, 1)"
                                    )
                                ), "derived",
                                lambda _f, _v, r: (
                                    f"2-CTA cluster=(2,1,1) LPT grid over heads (X) and {256 * int(r['tcgen05.q_stage'])}-row query tiles (Y, long causal first)"
                                    if (int(r.get("tcgen05.attn_cta_group", 1)) == 2 and bool(r.get("tcgen05.attn_lpt", False))) else (
                                        f"2-CTA cluster=(2,1,1) grid over {256 * int(r['tcgen05.q_stage'])}-row query tiles (long causal first) and query heads"
                                        if int(r.get("tcgen05.attn_cta_group", 1)) == 2 else (
                                            f"2-D LPT grid over query heads (X) and {128 * int(r['tcgen05.q_stage'])}-row query tiles (Y, long causal first)"
                                            if bool(r.get("tcgen05.attn_lpt", False)) else
                                            f"2-D grid over {128 * int(r['tcgen05.q_stage'])}-row query tiles (long causal first) and query heads"
                                        )
                                    )
                                )),
                )),
                PlanField("attn.diag_mode", legal=ChoiceSet(("scores_only", "post_block0_p")), omit_when_unpinned=True, rules=(
                    DefaultRule("attn_diag_none", lambda _f: True, "scores_only", "derived",
                                "Call V mismatch diagnostic tap mode (scores_only / post_block0_p)"),
                )),
            ])
        else:
            bc = order.block
            fields.extend([
                PlanField("attn.head_dim", legal=ChoiceSet((64, 128)), pinnable=False, rules=(
                    DefaultRule("attn_sm120_head_dim", lambda _f: True, d_val, "derived",
                                f"compiled head dimension for 64x{bc} warp-MMA Tensor-Core prefill"),
                )),
                PlanField("attn.tile_qkv", legal=Unbounded("tuple"), pinnable=False, rules=(
                    DefaultRule("attn_sm120_tile_qkv", lambda _f: True, (64, bc, d_val), "derived",
                                f"Br=64, Bc={bc}, D=head_dim swizzled SMEM + warp MMA tiles"),
                )),
                PlanField("threads", legal=ChoiceSet((128,)), pinnable=False, rules=(
                    DefaultRule("attn_sm120_threads", lambda _f: True, 128, "derived",
                                "4 warps (4x1x1 MMA layout, 16 query rows/warp)"),
                )),
                PlanField("grid", legal=Unbounded("str"), pinnable=False, rules=(
                    DefaultRule("attn_sm120_grid", lambda _f: True, "(ceil(t_len / 64), h_q, 1)", "derived",
                                "2-D grid over 64-row query tiles (long causal first) and query heads"),
                )),
                PlanField("attn.causal", legal=BoolDomain(), omit_when_unpinned=True, rules=(
                    DefaultRule("attn_sm120_causal_default", lambda _f: True, True, "derived",
                                "causal lower-triangular mask (False = dense full-sequence attention)"),
                )),
                PlanField("attn.softcap", legal=Unbounded("nonneg_float"), omit_when_unpinned=True, rules=(
                    DefaultRule("attn_sm120_softcap_default", lambda _f: True, 0.0, "derived",
                                "logit softcap value (> 0 applies cap * tanh(score / cap) before masking/softmax)"),
                )),
                PlanField("attn.alibi", legal=BoolDomain(), omit_when_unpinned=True, rules=(
                    DefaultRule("attn_sm120_alibi_default", lambda _f: True, False, "derived",
                                "enable ALiBi geometric per-head linear distance bias (-slope_h * |q_pos - k_pos|)"),
                )),
                PlanField("attn.alibi_scale", legal=Unbounded("pos_float"), omit_when_unpinned=True, rules=(
                    DefaultRule("attn_sm120_alibi_scale_default", lambda _f: True, 1.0, "derived",
                                "multiplier applied to ALiBi per-head slopes when attn.alibi=True"),
                )),
                PlanField("attn.sink_logit", legal=Unbounded("opt_float"), omit_when_unpinned=True, rules=(
                    DefaultRule("attn_sm120_sink_logit_default", lambda _f: True, None, "derived",
                                "virtual attention-sink logit folded into online softmax denominator (zero extra KV tiles)"),
                )),
                PlanField("attn.score_mod", legal=Unbounded("opt_str"), omit_when_unpinned=True, rules=(
                    DefaultRule("attn_sm120_score_mod_default", lambda _f: True, None, "derived",
                                "canonical JSON of declarative ScoreExpr applied to scaled logits before masking/softmax"),
                )),
                PlanField("attn.batched_4d", legal=BoolDomain(), omit_when_unpinned=True, rules=(
                    DefaultRule("attn_sm120_batched_4d_default", lambda _f: True, False, "derived",
                                "4-D (B, H, T, D) batched attention layout"),
                )),
                PlanField("attn.block_mask", legal=BoolDomain(), omit_when_unpinned=True, rules=(
                    DefaultRule("attn_sm120_block_mask_default", lambda _f: True, False, "derived",
                                "CSR BlockMask O(1) sparse KV block skipping"),
                )),
                PlanField("attn.mask_mod", legal=Unbounded("opt_str"), omit_when_unpinned=True, rules=(
                    DefaultRule("attn_sm120_mask_mod_default", lambda _f: True, None, "derived",
                                "canonical JSON of declarative ScoreCond elementwise mask"),
                )),
                PlanField("attn.doc_mask", legal=BoolDomain(), omit_when_unpinned=True, rules=(
                    DefaultRule("attn_sm120_doc_mask_default", lambda _f: True, False, "derived",
                                "exact unaligned multi-document doc_id masking on partial blocks"),
                )),
                PlanField("attn.key_mask", legal=BoolDomain(), omit_when_unpinned=True, rules=(
                    DefaultRule("attn_sm120_key_mask_default", lambda _f: True, False, "derived",
                                "zero-copy per-batch boolean/uint8 key_mask[B, TKV] key padding mask"),
                )),
                PlanField("attn.head_bias", legal=BoolDomain(), omit_when_unpinned=True, rules=(
                    DefaultRule("attn_sm120_head_bias_default", lambda _f: True, False, "derived",
                                "1-D per-head float32 bias tensor head_bias[H_q]"),
                )),
                PlanField("attn.score_bias", legal=BoolDomain(), omit_when_unpinned=True, rules=(
                    DefaultRule("attn_sm120_score_bias_default", lambda _f: True, False, "derived",
                                "broadcastable float32 additive score_bias tensor (relative bias / triangle_attention)"),
                )),
            ])
    elif is_lowp:
        assert lowp_spec is not None
        _req = ("br", "acc_s", "acc_o")
        _miss = [k for k in _req if k not in lowp_spec]
        if _miss:
            raise EmitError(
                "E-SELECT",
                f"lowp AttentionOp missing required lowp_spec field(s) {_miss} on {prog.name}",
                prog.where,
                "provide a complete lowp_spec dict (br, acc_s, acc_o, mode, dtypes)",
            )
        if is_lowp_tcgen05:
            lowp_tmem_cols = 128 if lowp_spec["mode"] == "forward" else 256
            lowp_pure_tma_fwd = (
                lowp_spec["mode"] == "forward"
                and lowp_spec.get("q_dt") == dt.f16
                and lowp_spec.get("k_dt") == dt.f16
                and lowp_spec.get("v_dt") == dt.f16
            )
            lowp_threads = 192 if lowp_pure_tma_fwd else 288
            fields.extend([
                PlanField("mma_op", legal=ChoiceSet(("tcgen05.mma.cta_group::1.kind::f16",)), pinnable=False, rules=(
                    DefaultRule("attn_lowp_tcgen05_mma", lambda _f: True, "tcgen05.mma.cta_group::1.kind::f16", "derived",
                                "Blackwell datacenter tcgen05 1-CTA FP16->FP32 UMMA"),
                )),
                PlanField("attn.head_dim", legal=ChoiceSet((64,)), pinnable=False, rules=(
                    DefaultRule("attn_lowp_head_dim", lambda _f: True, 64, "derived",
                                "D=64 low-precision FP16-MMA training/eval attention"),
                )),
                PlanField("attn.tile_qkv", legal=Unbounded("tuple"), pinnable=False, rules=(
                    DefaultRule("attn_lowp_tcgen05_tile_qkv", lambda _f: True, (128, 64, 64), "derived",
                                "BM=128, BN=64, BD=64 swizzled FP16 SMEM + tcgen05 TMEM tiles"),
                )),
                PlanField("tcgen05.tmem_cols", legal=ChoiceSet((128, 256)), pinnable=False, rules=(
                    DefaultRule("attn_lowp_tcgen05_tmem_cols", lambda _f: True, lowp_tmem_cols, "derived",
                                f"{lowp_tmem_cols} TMEM columns for tcgen05 lowp attention ({lowp_spec['mode']})"),
                )),
                PlanField("tcgen05.kv_stages", legal=IntRange(2, 4), rules=(
                    DefaultRule("attn_lowp_tcgen05_kv_stages", lambda _f: True, 4, "derived",
                                "4-stage 64x64 Float16 SMEM pipeline ring (~80-97 KiB of 227 KiB SMEM)"),
                )),
                PlanField("threads", legal=ChoiceSet((192, 288)), pinnable=False, rules=(
                    DefaultRule("attn_lowp_tcgen05_threads", lambda _f: True, lowp_threads, "derived",
                                "6 warps (4 epilogue + 1 MMA/TMEM + 1 TMA loader)"
                                if lowp_pure_tma_fwd else
                                "9 warps (4 epilogue + 1 MMA/TMEM + 4 loader: warp 5 TMA + 4-warp async scaled/BF16)"),
                )),
                PlanField("grid", legal=Unbounded("str"), pinnable=False, rules=(
                    DefaultRule("attn_lowp_tcgen05_grid", lambda _f: True, "(ceil(t_len / 128), batch_size, h_q)", "derived",
                                "3-D grid over 128-row tiles, batch, and heads"),
                )),
            ])
        else:
            fields.extend([
                PlanField("attn.head_dim", legal=ChoiceSet((64,)), pinnable=False, rules=(
                    DefaultRule("attn_lowp_head_dim", lambda _f: True, 64, "derived", "D=64 low-precision FP16-MMA training/eval attention"),
                )),
                PlanField("attn.tile_qkv", legal=Unbounded("tuple"), pinnable=False, rules=(
                    DefaultRule("attn_lowp_tile_qkv", lambda _f: True, (lowp_spec["br"], 64, 64), "derived",
                                "Br=64, Bc=64, D=64 swizzled FP16 SMEM + FP16-acc warp MMA tiles"),
                )),
                PlanField("attn.acc_s", legal=AnyOf((BoolDomain(), Unbounded("str"))), pinnable=False, rules=(
                    DefaultRule("attn_lowp_acc_s", lambda _f: True, lowp_spec["acc_s"], "derived",
                                "score/dP product MMA accumulator in FP16 (2x peak rate on SM120)"),
                )),
                PlanField("attn.acc_o", legal=AnyOf((BoolDomain(), Unbounded("str"))), pinnable=False, rules=(
                    DefaultRule("attn_lowp_acc_o", lambda _f: True, lowp_spec["acc_o"], "derived",
                                "output/grad per-tile MMA accumulator in FP16 promoted to FP32 per tile"),
                )),
                PlanField("threads", legal=ChoiceSet((128,)), pinnable=False, rules=(
                    DefaultRule("attn_lowp_threads", lambda _f: True, 128, "derived", "4 warps (4x1x1 MMA layout, 16 rows/warp)"),
                )),
                PlanField("grid", legal=Unbounded("str"), pinnable=False, rules=(
                    DefaultRule("attn_lowp_grid", lambda _f: True, "(ceil(t_len / 64), batch_size, h_q)", "derived",
                                "3-D grid over 64-row tiles, batch, and heads"),
                )),
            ])
    else:
        fields.extend([
            PlanField("threads", legal=ChoiceSet((32,)), pinnable=False, rules=(
                DefaultRule("attn_scalar_threads", lambda _f: True, 32, "derived",
                            "one warp per (row, head) or (split, head) with register-resident head vector (D<=128)"),
            )),
            PlanField("grid", legal=Unbounded("str"), pinnable=False, rules=(
                DefaultRule("attn_scalar_grid", lambda _f: True, "(units, heads, 1)", "derived",
                            "2-D grid over query rows or KV splits and query heads"),
            )),
        ])

    fields.extend([
        PlanField("attn.pdl", legal=BoolDomain(), omit_when_unpinned=True, rules=(
            DefaultRule("attn_pdl_default", lambda _f: True, False, "derived",
                        "Blackwell Programmatic Dependent Launch (griddepcontrol wait + launch_dependents + use_pdl=True)"),
        )),
        PlanField("compile_route", legal=Unbounded("str"), pinnable=False, rules=(
            DefaultRule("compile_route_default", lambda _f: True,
                        "FrontendNext; extension compiler default; exported object", "derived",
                        "the DSL's FrontendNext compile, the extension compiler's defaults, exported as an object file"),
        )),
        PlanField("card", legal=Unbounded("str"), pinnable=False, rules=(
            DefaultRule("attn_card", lambda _f: True, card_key,
                        "derived" if card_key == DEFAULT_CARD else "inherited",
                        f"target hardware descriptor for measured/device parameters ({'RTX 5070 Ti (SM120, 70 SMs, 48 MiB L2)' if card_key == DEFAULT_CARD else card_name})"),
        )),
    ])

    def _clc_requires_q2(f: AttnFacts, r: dict[str, Any]) -> str | None:
        if r.get("tcgen05.attn_sched") == "clc" and int(r.get("tcgen05.q_stage", 1)) != 2:
            return "[attn_clc_requires_q2] tcgen05.attn_sched='clc' requires tcgen05.q_stage=2"
        if r.get("tcgen05.correction_wg") and int(r.get("tcgen05.q_stage", 1)) != 2:
            return "[attn_clc_requires_q2] tcgen05.correction_wg=True requires tcgen05.q_stage=2"
        if r.get("tcgen05.use_tma_o") and not r.get("tcgen05.correction_wg"):
            return "[attn_clc_requires_q2] tcgen05.use_tma_o=True requires tcgen05.correction_wg=True"
        if r.get("tcgen05.pack_gqa") and not r.get("tcgen05.correction_wg"):
            return "[attn_clc_requires_q2] tcgen05.pack_gqa=True requires tcgen05.correction_wg=True"
        if r.get("tcgen05.pack_gqa") and r.get("tcgen05.use_tma_o"):
            return "[attn_clc_requires_q2] tcgen05.pack_gqa=True packs multiple heads per 128-row tile and uses vectorized direct stores instead of 2-D TMA sO"
        if int(r.get("tcgen05.attn_so_stages", 1)) == 2 and not r.get("tcgen05.use_tma_o"):
            return "[attn_clc_requires_q2] tcgen05.attn_so_stages=2 requires tcgen05.use_tma_o=True"
        if str(r.get("tcgen05.attn_rescale_pipe", "none")) != "none":
            if not r.get("tcgen05.correction_wg") or str(r.get("tcgen05.attn_opt", "v1")) != "v2":
                return "[attn_clc_requires_q2] tcgen05.attn_rescale_pipe requires tcgen05.correction_wg=True and tcgen05.attn_opt='v2'"
        if int(r.get("tcgen05.attn_cta_group", 1)) == 2:
            if int(r.get("tcgen05.q_stage", 1)) != 2 or not r.get("tcgen05.correction_wg"):
                return "[attn_clc_requires_q2] tcgen05.attn_cta_group=2 requires tcgen05.q_stage=2 and tcgen05.correction_wg=True"
            if r.get("tcgen05.pack_gqa"):
                return "[attn_clc_requires_q2] tcgen05.attn_cta_group=2 does not combine with tcgen05.pack_gqa=True"
            if f.has_diag_pin:
                return "[attn_clc_requires_q2] tcgen05.attn_cta_group=2 does not combine with attn.diag_mode"
        if r.get("tcgen05.attn_unified_softmax"):
            if not r.get("tcgen05.correction_wg") or str(r.get("tcgen05.attn_opt", "v1")) != "v2":
                return "[attn_clc_requires_q2] tcgen05.attn_unified_softmax=True requires tcgen05.correction_wg=True and tcgen05.attn_opt='v2'"
            if r.get("tcgen05.pack_gqa"):
                return "[attn_clc_requires_q2] tcgen05.attn_unified_softmax=True does not combine with tcgen05.pack_gqa=True"
        if int(r.get("tcgen05.attn_clc_stages", 1)) == 2:
            if r.get("tcgen05.attn_sched") != "clc" or not r.get("tcgen05.correction_wg") or str(r.get("tcgen05.attn_opt", "v1")) != "v2":
                return "[attn_clc_requires_q2] tcgen05.attn_clc_stages=2 requires tcgen05.attn_sched='clc', tcgen05.correction_wg=True, and tcgen05.attn_opt='v2'"
            if r.get("tcgen05.pack_gqa"):
                return "[attn_clc_requires_q2] tcgen05.attn_clc_stages=2 does not combine with tcgen05.pack_gqa=True"
        if r.get("tcgen05.attn_so_alias_sq"):
            if not r.get("tcgen05.use_tma_o") or not r.get("tcgen05.correction_wg") or str(r.get("tcgen05.attn_opt", "v1")) != "v2":
                return "[attn_clc_requires_q2] tcgen05.attn_so_alias_sq=True requires tcgen05.use_tma_o=True, tcgen05.correction_wg=True, and tcgen05.attn_opt='v2'"
            if r.get("tcgen05.pack_gqa"):
                return "[attn_clc_requires_q2] tcgen05.attn_so_alias_sq=True does not combine with tcgen05.pack_gqa=True"
            if 64 * int(r.get("tcgen05.attn_so_stages", 1)) > int(f.d_val):
                return f"[attn_clc_requires_q2] tcgen05.attn_so_alias_sq=True requires sO ({64 * int(r.get('tcgen05.attn_so_stages', 1))} cols) <= sQ0 ({f.d_val} cols)"
        if r.get("tcgen05.attn_o_interior_skip"):
            if int(r.get("tcgen05.attn_cta_group", 1)) != 1 or not r.get("tcgen05.correction_wg") or str(r.get("tcgen05.attn_opt", "v1")) != "v2":
                return "[attn_clc_requires_q2] tcgen05.attn_o_interior_skip=True requires 1-CTA tcgen05.correction_wg=True and tcgen05.attn_opt='v2'"
            if r.get("tcgen05.pack_gqa"):
                return "[attn_clc_requires_q2] tcgen05.attn_o_interior_skip=True does not combine with tcgen05.pack_gqa=True"
        if r.get("tcgen05.attn_ring_pipeline"):
            if int(r.get("tcgen05.attn_cta_group", 1)) not in (1, 2) or int(r.get("tcgen05.q_stage", 1)) != 2:
                return "[attn_clc_requires_q2] tcgen05.attn_ring_pipeline=True requires cta_group in {1, 2} and tcgen05.q_stage=2"
            if not r.get("tcgen05.correction_wg") or not r.get("tcgen05.use_tma_o") or str(r.get("tcgen05.attn_opt", "v1")) != "v2":
                return "[attn_clc_requires_q2] tcgen05.attn_ring_pipeline=True requires tcgen05.correction_wg=True, tcgen05.use_tma_o=True, and tcgen05.attn_opt='v2'"
            if r.get("tcgen05.pack_gqa"):
                return "[attn_clc_requires_q2] tcgen05.attn_ring_pipeline=True uses tcgen05.attn_pack_gqa_4d instead of software tcgen05.pack_gqa"
            if f.has_diag_pin:
                return "[attn_clc_requires_q2] tcgen05.attn_ring_pipeline=True does not combine with attn.diag_mode"
        if r.get("tcgen05.attn_pack_gqa_4d"):
            if not r.get("tcgen05.attn_ring_pipeline") or int(r.get("tcgen05.attn_cta_group", 1)) != 1:
                return "[attn_clc_requires_q2] tcgen05.attn_pack_gqa_4d=True requires 1-CTA tcgen05.attn_ring_pipeline=True"
            if r.get("tcgen05.pack_gqa"):
                return "[attn_clc_requires_q2] tcgen05.attn_pack_gqa_4d=True does not combine with software tcgen05.pack_gqa=True"
        if r.get("tcgen05.attn_clc_late_claim"):
            if not r.get("tcgen05.attn_ring_pipeline") or r.get("tcgen05.attn_sched") != "clc":
                return "[attn_clc_requires_q2] tcgen05.attn_clc_late_claim=True requires tcgen05.attn_ring_pipeline=True and tcgen05.attn_sched='clc'"
        has_var = (
            float(r.get("attn.softcap", 0.0) or 0.0) > 0.0
            or bool(r.get("attn.alibi", False))
            or (r.get("attn.sink_logit", None) is not None)
            or (r.get("attn.score_mod", None) is not None)
            or bool(r.get("attn.batched_4d", False))
            or bool(r.get("attn.block_mask", False))
            or (r.get("attn.mask_mod", None) is not None)
            or bool(r.get("attn.doc_mask", False))
            or bool(r.get("attn.key_mask", False))
            or bool(r.get("attn.head_bias", False))
            or bool(r.get("attn.score_bias", False))
            or ("attn.causal" in r and not bool(r["attn.causal"]))
        )
        if is_tcgen05 and has_var and not (r.get("tcgen05.attn_ring_pipeline") or int(r.get("tcgen05.q_stage", 1)) == 1):
            return "[attn_clc_requires_q2] Tier-1 attention variant fields (softcap/alibi/sink_logit/score_mod/causal=False) require tcgen05.attn_ring_pipeline=True or tcgen05.q_stage=1 on SM10x"
        if is_tcgen05 and bool(r.get("attn.pdl", False)) and not bool(r.get("tcgen05.attn_ring_pipeline", False)):
            return "[attn_clc_requires_q2] attn.pdl=True on SM10x requires tcgen05.attn_ring_pipeline=True"
        return None

    def _attn_pool_check(_f: AttnFacts, r: dict[str, Any]) -> str | None:
        if not is_tcgen05:
            return None
        n_warps = int(r["threads"]) // 32
        wg_thr, _, pool = cta_reg_pool_ceiling(n_warps)
        if r.get("tcgen05.correction_wg"):
            used = 128 * (192 + 192 + 72 + 56)
        elif int(r.get("tcgen05.q_stage", 1)) == 2:
            used = 128 * (240 + 240 + 24)
        else:
            used = 0
        if used > pool:
            return (
                f"[attn_cta_reg_pool] CTA register pool {used} regs exceeds {pool} regs "
                f"({wg_thr} wg threads; excess +{used - pool} regs)"
            )
        return None

    def _attn_tmem_check(f: AttnFacts, r: dict[str, Any]) -> str | None:
        if not f.is_tcgen05:
            return None
        tmem_max = f.tgt.tmem_cols if f.tgt.tmem_cols > 0 else 512
        need = int(r["tcgen05.q_stage"]) * 256
        if need > tmem_max:
            return (
                f"[attn_tcgen05_tmem_limit] TMEM columns {need} > {tmem_max} "
                f"(excess +{need - tmem_max} TMEM columns)"
            )
        alloc = int(r.get("tcgen05.tmem_cols", need))
        if alloc > tmem_max:
            return (
                f"[attn_tcgen05_tmem_limit] TMEM columns {alloc} > {tmem_max} "
                f"(excess +{alloc - tmem_max} TMEM columns)"
            )
        return None

    def _attn_tcgen05_smem_usage(f: AttnFacts, r: dict[str, Any]) -> tuple[int, int, int]:
        bm = 128
        bc_i = int(f.order.block)
        bd_i = int(f.d_val)
        q_stage = int(r["tcgen05.q_stage"])
        kv_stages = int(r["tcgen05.kv_stages"])
        cta_group = int(r.get("tcgen05.attn_cta_group", 1))
        use_corr_wg = bool(r.get("tcgen05.correction_wg", False))
        use_tma_o = bool(r.get("tcgen05.use_tma_o", False))
        so_stages = int(r.get("tcgen05.attn_so_stages", 1))
        so_alias_sq = bool(r.get("tcgen05.attn_so_alias_sq", False)) and use_tma_o
        v5_pipe = bool(r.get("tcgen05.attn_ring_pipeline", False))
        q_bytes = bm * bd_i * 2
        kv_bytes = (bc_i * bd_i * 2) // cta_group
        if v5_pipe:
            # v5: sQ[2] (64 KiB) + full-width sO[2] (64 KiB) + unified sKV[kv_stages] (32 KiB/stage) + 3 KiB stats/mbarriers
            so_bytes = 2 * bm * bd_i * 2
            fixed = q_stage * q_bytes + so_bytes + 3072
            used = fixed + kv_stages * kv_bytes
            return used, fixed, kv_bytes
        so_bytes = 0 if so_alias_sq else ((bm * 64 * 2 * so_stages) if use_tma_o else 0)
        corr_bytes = (2 * bm * 4) if use_corr_wg else 0
        overhead = 2048 if use_corr_wg else 4096
        fixed = q_stage * q_bytes + so_bytes + corr_bytes + overhead
        cap = int(f.tgt.smem_capacity)
        if (
            so_alias_sq
            and kv_stages >= 3
            and (fixed + 2 * kv_stages * kv_bytes > cap)
            and (fixed + (2 * kv_stages - 1) * kv_bytes <= cap)
        ):
            used = fixed + (2 * kv_stages - 1) * kv_bytes
        else:
            used = fixed + 2 * kv_stages * kv_bytes
        return used, fixed, 2 * kv_bytes

    def _attn_tcgen05_smem_check(f: AttnFacts, r: dict[str, Any]) -> str | None:
        if not f.is_tcgen05:
            return None
        used, _, _ = _attn_tcgen05_smem_usage(f, r)
        cap = int(f.tgt.smem_capacity)
        if used > cap:
            return (
                f"[attn_tcgen05_smem_limit] shared memory {used} B exceeds {cap} B "
                f"(excess +{used - cap} bytes)"
            )
        return None

    def _attn_tcgen05_kv_stages_check(f: AttnFacts, r: dict[str, Any]) -> str | None:
        if not f.is_tcgen05:
            return None
        _, fixed, per_stage = _attn_tcgen05_smem_usage(f, r)
        cap = int(f.tgt.smem_capacity)
        v5_pipe = bool(r.get("tcgen05.attn_ring_pipeline", False))
        so_alias_sq = (not v5_pipe) and bool(r.get("tcgen05.attn_so_alias_sq", False)) and bool(r.get("tcgen05.use_tma_o", False))
        kv_bytes = per_stage if v5_pipe else (per_stage // 2)
        max_smem_st = max(1, (cap - fixed) // max(1, per_stage))
        if so_alias_sq and max_smem_st >= 2 and (fixed + (2 * (max_smem_st + 1) - 1) * kv_bytes <= cap):
            max_smem_st += 1
        cta_group = int(r.get("tcgen05.attn_cta_group", 1))
        max_kv = min(6 if (cta_group == 2 and v5_pipe) else (4 if (cta_group == 2 or v5_pipe) else 3), max_smem_st)
        kv_stages = int(r["tcgen05.kv_stages"])
        if kv_stages < 2:
            return f"[attn_tcgen05_kv_stages_limit] tcgen05.kv_stages={kv_stages} < 2"
        if kv_stages > max_kv:
            return (
                f"[attn_tcgen05_kv_stages_limit] tcgen05.kv_stages={kv_stages} exceeds max {max_kv} "
                f"(excess +{kv_stages - max_kv} stages)"
            )
        return None

    def _attn_sm120_smem_check(f: AttnFacts, r: dict[str, Any]) -> str | None:
        if f.is_tcgen05 or f.is_lowp_tcgen05 or not (f.is_tc or f.is_lowp):
            return None
        br_i, bc_i, bd_i = tuple(int(x) for x in r["attn.tile_qkv"])
        used = 4 * bc_i * bd_i * 2 + (br_i * bd_i * 2 if bc_i < 64 else 0)
        cap = int(f.tgt.smem_capacity)
        if used > cap:
            return (
                f"[attn_sm120_smem_limit] shared memory {used} B exceeds {cap} B "
                f"(excess +{used - cap} bytes)"
            )
        return None

    constraints = (
        ResourceConstraint(
            "attn_clc_requires_q2", "E-PIN",
            ("tcgen05.attn_sched", "tcgen05.q_stage", "tcgen05.correction_wg", "tcgen05.use_tma_o",
             "tcgen05.pack_gqa", "tcgen05.attn_cta_group", "tcgen05.attn_so_stages", "tcgen05.attn_rescale_pipe",
             "tcgen05.attn_unified_softmax", "tcgen05.attn_clc_stages", "tcgen05.attn_so_alias_sq",
             "tcgen05.attn_o_interior_skip", "tcgen05.attn_ring_pipeline", "tcgen05.attn_pack_gqa_4d",
             "tcgen05.attn_clc_late_claim", "attn.pdl"),
            _clc_requires_q2, resource="rule",
        ),
        ResourceConstraint(
            "attn_cta_reg_pool", "E-WS",
            ("threads", "tcgen05.q_stage", "tcgen05.correction_wg"),
            _attn_pool_check,
            "use a legal tcgen05 attention warpgroup configuration within CTAPOOL",
            resource="regs",
        ),
        ResourceConstraint(
            "attn_tcgen05_tmem_limit", "E-WS",
            ("tcgen05.q_stage", "tcgen05.tmem_cols"),
            _attn_tmem_check,
            "reduce tcgen05.q_stage so TMEM columns <= 512",
            resource="tmem_cols",
        ),
        ResourceConstraint(
            "attn_tcgen05_smem_limit", "E-SMEM",
            ("tcgen05.q_stage", "tcgen05.kv_stages", "tcgen05.correction_wg", "tcgen05.use_tma_o",
             "tcgen05.attn_cta_group", "tcgen05.attn_so_stages", "tcgen05.attn_so_alias_sq",
             "tcgen05.attn_ring_pipeline"),
            _attn_tcgen05_smem_check,
            "reduce tcgen05.kv_stages, tcgen05.attn_so_stages, or disable tcgen05.use_tma_o to fit SMEM",
            resource="bytes",
        ),
        ResourceConstraint(
            "attn_tcgen05_kv_stages_limit", "E-SMEM",
            ("tcgen05.kv_stages", "tcgen05.q_stage", "tcgen05.attn_cta_group", "tcgen05.attn_so_stages",
             "tcgen05.attn_so_alias_sq", "tcgen05.attn_ring_pipeline"),
            _attn_tcgen05_kv_stages_check,
            "pin tcgen05.kv_stages within the supported SMEM-fitting stage range",
            resource="stages",
        ),
        ResourceConstraint(
            "attn_sm120_smem_limit", "E-SMEM",
            ("attn.tile_qkv",),
            _attn_sm120_smem_check,
            "reduce attention tile dimensions to fit target shared memory",
            resource="bytes",
        ),
    )
    schema = PlanSchema("attention", fields, constraints=constraints)
    entries, resolved = schema.evaluate(facts, prog=g, pins=pins, card_key=card_key, card_name=card_name)
    if (
        is_tcgen05
        and int(resolved.get("tcgen05.q_stage", 1)) == 2
        and not bool(resolved.get("tcgen05.correction_wg", False))
        and int(resolved.get("tcgen05.attn_cta_group", 1)) == 1
        and not bool(resolved.get("tcgen05.attn_ring_pipeline", False))
    ):
        raise EmitError(
            "E-PIN",
            "[attn_q2_requires_correction_wg] tcgen05.q_stage=2 requires tcgen05.correction_wg=True "
            "(384-thread q2 path without a correction warpgroup is retired)",
            g.where,
            "pin tcgen05.correction_wg=True (512-thread) or tcgen05.q_stage=1 (192-thread)",
        )
    feasible = schema.compute_feasible(facts, resolved)
    # Append extents (identical to families/plan.py)
    fmap = {k: f.value for k, f in entries}
    ext = _extents_attention(g, fmap)
    entries.append(("extents", Field(
        ext, "derived",
        "the emitted accesses: each rule's reason names the access that binds it; checked before launch",
        (), None, "attn_extents",
    )))
    return Plan(tuple(entries)).with_meta((schema,), feasible)
