# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarative PlanField schema, ``FIELD_EFFECT_DECLS`` additions, and resource constraints
for SM100/SM103 5-MMA KV-outer ``tcgen05`` causal GQA attention backward
(``attn_bwd_tc_gqa_d64`` and ``attn_bwd_tc_gqa_d128``).

Pure Python standard library only (Layer 4; zero upward imports).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any

from ..base import CARDS, DEFAULT_CARD, TARGETS, EmitError, default_card_for
from .schema import (
    BoolDomain,
    ChoiceSet,
    DefaultRule,
    FieldEffectDecl,
    IntRange,
    PlanField,
    PlanSchema,
    ResourceConstraint,
    Unbounded,
)
from ..ws.tcgen05_attn_bwd import (
    ATTN_BWD_DQ_FP16_CONTRACT,
    ATTN_BWD_FAST_EXP2_CONTRACT,
    ATTN_BWD_FIXED_SHIFT_CONTRACT,
    ATTN_BWD_NONDET_CONTRACT,
    ATTN_BWD_THREADS,
    ATTN_BWD_TMEM_COLS,
    ATTN_BWD_TMEM_USED_COLS,
    ATTN_BWD_VALID_HEAD_DIMS,
    attn_bwd_default_stages,
    attn_bwd_smem_bytes,
    attn_bwd_tile_shape,
)


# --------------------------------------------------------------------------- FIELD_EFFECT_DECLS additions
# Insert ahead of the generic `attn.` / `tcgen05.` prefix rules in plan/schema.py::FIELD_EFFECT_DECLS
# so bit-affecting dQ accumulation mode fields participate in numeric_hash().
ATTN_BWD_FIELD_EFFECT_DECLS: tuple[FieldEffectDecl, ...] = (
    FieldEffectDecl("attn.bwd_nondet_dq", "bits"),
    FieldEffectDecl("attn.bwd_dq_mode", "bits"),
    FieldEffectDecl("attn.causal", "bits"),
    FieldEffectDecl("attn.softcap", "bits"),
    FieldEffectDecl("attn.alibi", "bits"),
    FieldEffectDecl("attn.alibi_scale", "bits"),
    FieldEffectDecl("attn.sink_logit", "bits"),
    FieldEffectDecl("attn.score_mod", "bits"),
    FieldEffectDecl("attn.block_mask", "bits"),
    FieldEffectDecl("attn.mask_mod", "bits"),
    FieldEffectDecl("attn.doc_mask", "bits"),
    FieldEffectDecl("attn.key_mask", "bits"),
    FieldEffectDecl("attn.head_bias", "bits"),
    FieldEffectDecl("attn.score_bias", "bits"),
    FieldEffectDecl("attn.score_bias_grad", "bits"),
    FieldEffectDecl("attn.bwd_dq_transposed", "code"),
    FieldEffectDecl("attn.bwd_lse_base", "code"),
    FieldEffectDecl("attn.bwd_pack_factor", "code"),
    FieldEffectDecl("attn.bwd_spt", "code"),
    FieldEffectDecl("tcgen05.bwd_cta_group", "code"),
    FieldEffectDecl("tcgen05.q_stages", "code"),
    FieldEffectDecl("tcgen05.tmem_used_cols", "code"),
)


@dataclass(frozen=True)
class AttnBwdFacts:
    """Immutable fact record evaluated by ``build_attn_bwd_schema``."""

    prog: Any
    core: Any
    tgt: Any
    card_key: str
    card_name: str
    head_dim: int
    contracts: tuple[str, ...]


def _extract_contracts(prog: Any) -> tuple[str, ...]:
    raw = getattr(prog, "contracts", ()) or ()
    return tuple(str(c) for c in raw)


def _extract_head_dim(prog: Any, head_dim: int | None, binding: Any = None) -> int:
    if head_dim is not None:
        return int(head_dim)
    if binding is not None and getattr(binding, "head_dim", None) is not None:
        return int(binding.head_dim)
    for attr in ("head_dim", "attn_head_dim"):
        val = getattr(prog, attr, None)
        if val is not None:
            return int(val)
    nm = str(getattr(prog, "name", ""))
    if "_d256" in nm:
        return 256
    if "_d128" in nm:
        return 128
    if "_d64" in nm:
        return 64
    raise EmitError(
        "E-SHAPE",
        f"cannot infer head_dim for attention backward program {nm!r}",
        getattr(prog, "where", None),
        "pass head_dim=64, head_dim=128, or head_dim=256 (or name program *_d64 / *_d128 / *_d256)",
    )


def _max_fitting_q_stages(
    head_dim: int,
    smem_capacity: int,
    *,
    cta_group: int = 1,
) -> int:
    best = 0
    for qs in range(1, 5):
        if attn_bwd_smem_bytes(head_dim, qs, cta_group=cta_group) <= smem_capacity:
            best = qs
        else:
            break
    return best


def build_attn_bwd_schema(facts: AttnBwdFacts) -> PlanSchema:
    """Construct the ``PlanSchema`` (fields + SMEM/TMEM/thread/2-CTA ResourceConstraints) for
    ``attn_bwd_tc_gqa_{d64,d128}``."""
    d_val = facts.head_dim
    tgt = facts.tgt

    core_hash = (
        hashlib.sha256(facts.core.core_text(canonical=True).encode()).hexdigest()[:16]
        if (facts.core is not None and hasattr(facts.core, "core_text"))
        else None
    )

    fields: list[PlanField] = []
    if core_hash is not None:
        fields.append(PlanField(
            "program.core",
            legal=Unbounded("str"),
            pinnable=False,
            rules=(DefaultRule(
                "attn_bwd_core_hash", lambda _f: True, core_hash, "derived",
                "canonical hash of the attention backward core graph",
            ),),
        ))

    def _check_nondet_contract(val: Any, f: AttnBwdFacts, _res: dict[str, Any]) -> str | None:
        if bool(val) and ATTN_BWD_NONDET_CONTRACT not in f.contracts:
            return (
                f"attn.bwd_nondet_dq=True requires program text to declare "
                f"OPT_CONTRACT({ATTN_BWD_NONDET_CONTRACT!r})"
            )
        return None

    def _check_cta_group(val: Any, f: AttnBwdFacts, _res: dict[str, Any]) -> str | None:
        cg = int(val)
        if cg == 2 and f.head_dim != 128:
            return f"tcgen05.bwd_cta_group=2 requires head_dim=128, got head_dim={f.head_dim}"
        return None

    def _default_q_stages(f: AttnBwdFacts, r: dict[str, Any]) -> int:
        cg = int(r["tcgen05.bwd_cta_group"])
        def_qs, _ = attn_bwd_default_stages(f.head_dim, cta_group=cg)
        fit = _max_fitting_q_stages(f.head_dim, int(f.tgt.smem_capacity), cta_group=cg)
        return min(def_qs, max(1, fit))

    fields.extend([
        PlanField("target", legal=Unbounded("str"), pinnable=False, rules=(
            DefaultRule("attn_bwd_target", lambda _f: True, tgt.arch, "derived", "the program's target"),
        )),
        PlanField("family", legal=ChoiceSet(("attention",)), pinnable=False, rules=(
            DefaultRule("attn_bwd_family", lambda _f: True, "attention", "derived",
                        "5-MMA KV-outer tcgen05 causal GQA attention backward"),
        )),
        PlanField("attn.op", legal=ChoiceSet(("bwd_tc_gqa",)), pinnable=False, rules=(
            DefaultRule("attn_bwd_op", lambda _f: True, "bwd_tc_gqa", "derived",
                        "5-MMA KV-outer causal GQA attention backward primitive"),
        )),
        PlanField("attn.head_dim", legal=ChoiceSet((64, 128, 256)), pinnable=False, rules=(
            DefaultRule("attn_bwd_head_dim", lambda _f: True, d_val, "derived",
                        f"compiled head dimension D={d_val} for 5-MMA tcgen05 backward"),
        )),
        PlanField(
            "tcgen05.bwd_cta_group",
            legal=ChoiceSet((1, 2)),
            extra_check=_check_cta_group,
            error_code="E-SHAPE",
            rules=(
                DefaultRule(
                    "attn_bwd_cta_group_default",
                    lambda _f: True,
                    lambda f, _r: 2 if f.head_dim == 128 else 1,
                    "derived",
                    lambda f, v, _r: (
                        "2-CTA 256x128 cluster tcgen05 backward for D=128 (halves Q/dO TMA traffic per CTA)"
                        if int(v) == 2 else
                        ("1-CTA 128x64 tcgen05 backward for D=256" if f.head_dim == 256 else "1-CTA 128x128 tcgen05 backward")
                    ),
                ),
            ),
        ),
        PlanField(
            "mma_op",
            inputs=("tcgen05.bwd_cta_group",),
            legal=ChoiceSet(("tcgen05.MmaF16BF16Op",)),
            pinnable=False,
            rules=(
                DefaultRule(
                    "attn_bwd_mma_op",
                    lambda _f: True,
                    "tcgen05.MmaF16BF16Op",
                    "derived",
                    lambda _f, _v, r: f"SM100/SM103 {int(r['tcgen05.bwd_cta_group'])}-CTA BF16->FP32 tcgen05 UMMA",
                ),
            ),
        ),
        PlanField(
            "attn.tile_qkv",
            inputs=("tcgen05.bwd_cta_group",),
            legal=Unbounded("tuple"),
            pinnable=False,
            rules=(
                DefaultRule(
                    "attn_bwd_tile_qkv",
                    lambda _f: True,
                    lambda f, r: attn_bwd_tile_shape(
                        f.head_dim,
                        cta_group=int(r["tcgen05.bwd_cta_group"]),
                    ),
                    "derived",
                    "KV-outer (BM_KV_CLUSTER, BN_Q, BD) TMA + tcgen05 TMEM tile geometry",
                ),
            ),
        ),
        PlanField(
            "attn.bwd_dq_transposed",
            legal=BoolDomain(),
            pinnable=False,
            rules=(
                DefaultRule(
                    "attn_bwd_dq_transposed",
                    lambda _f: True,
                    False,
                    "derived",
                    "computes dQ = dS @ K directly in TMEM fragment order for both D=64 and D=128",
                ),
            ),
        ),
        PlanField(
            "attn.bwd_lse_base",
            legal=ChoiceSet(("ln", "log2")),
            pinnable=False,
            rules=(
                DefaultRule(
                    "attn_bwd_lse_base",
                    lambda _f: True,
                    "log2",
                    "derived",
                    "consumes pre-scaled lse_log2 = lse * log2(e) from fused preprocess",
                ),
            ),
        ),
        PlanField(
            "attn.bwd_nondet_dq",
            legal=BoolDomain(),
            extra_check=_check_nondet_contract,
            error_code="E-CONTRACT",
            rules=(
                DefaultRule(
                    "attn_bwd_nondet_dq_opt_in",
                    lambda f: ATTN_BWD_NONDET_CONTRACT in f.contracts,
                    True,
                    "derived",
                    f"OPT_CONTRACT({ATTN_BWD_NONDET_CONTRACT!r}) declared on program: "
                    "fire-and-forget hardware TMA bulk f32 reduce-add dQ accumulation (zero semaphore waits)",
                ),
                DefaultRule(
                    "attn_bwd_nondet_dq_default",
                    lambda _f: True,
                    False,
                    "derived",
                    "deterministic SPT semaphore-ordered hardware TMA bulk f32 reduce-add dQ accumulation (bit-reproducible default)",
                ),
            ),
        ),
        PlanField(
            "attn.bwd_dq_mode",
            inputs=("attn.bwd_nondet_dq",),
            legal=ChoiceSet(("deterministic", "nondet_red")),
            pinnable=False,
            rules=(
                DefaultRule(
                    "attn_bwd_dq_mode",
                    lambda _f: True,
                    lambda _f, r: "nondet_red" if bool(r["attn.bwd_nondet_dq"]) else "deterministic",
                    "derived",
                    lambda _f, v, _r: (
                        "hardware cp.reduce.async.bulk.add.f32 accumulation into fp32 dq_accum (no semaphore)"
                        if v == "nondet_red" else
                        "SPT descending-work_n acquire + delayed red.async.release.gpu semaphore-ordered TMA bulk f32 accumulation"
                    ),
                ),
            ),
        ),
        PlanField(
            "attn.bwd_spt",
            inputs=("attn.bwd_nondet_dq",),
            legal=BoolDomain(),
            rules=(
                DefaultRule(
                    "attn_bwd_spt_default",
                    lambda _f: True,
                    True,
                    "derived",
                    "Shortest-Processing-Time descending work_n + L2 head-swizzle tile mapping (lock_value starts at 0)",
                ),
            ),
        ),
        PlanField(
            "attn.bwd_pack_factor",
            legal=ChoiceSet((0, 1, 2)),
            rules=(
                DefaultRule(
                    "attn_bwd_pack_factor_default",
                    lambda _f: True,
                    0,
                    "derived",
                    "0 = full GQA head loop (zero dK/dV atomics & postprocess); 1 or 2 = GQA grid expansion into fp32 dK/dV accum",
                ),
            ),
        ),
        PlanField(
            "tcgen05.q_stages",
            inputs=("tcgen05.bwd_cta_group",),
            legal=IntRange(1, 4),
            rules=(
                DefaultRule(
                    "attn_bwd_q_stages_default",
                    lambda _f: True,
                    _default_q_stages,
                    "derived",
                    "Q TMA pipeline stage depth fitting SM100 232,448 B SMEM with upper-half stats/sdQaccum",
                ),
            ),
        ),
        PlanField("tcgen05.tmem_cols", legal=ChoiceSet((ATTN_BWD_TMEM_COLS,)), pinnable=False, rules=(
            DefaultRule(
                "attn_bwd_tmem_cols",
                lambda _f: True,
                ATTN_BWD_TMEM_COLS,
                "derived",
                "512-col power-of-2 tcgen05.alloc",
            ),
        )),
        PlanField(
            "tcgen05.tmem_used_cols",
            legal=ChoiceSet((ATTN_BWD_TMEM_USED_COLS,)),
            pinnable=False,
            rules=(
                DefaultRule(
                    "attn_bwd_tmem_used_cols",
                    lambda _f: True,
                    ATTN_BWD_TMEM_USED_COLS,
                    "derived",
                    "512/512 active TMEM columns",
                ),
            ),
        ),
        PlanField(
            "smem_bytes",
            inputs=("tcgen05.q_stages", "tcgen05.bwd_cta_group"),
            legal=Unbounded("pos_int"),
            pinnable=False,
            rules=(
                DefaultRule(
                    "attn_bwd_smem_bytes",
                    lambda _f: True,
                    lambda f, r: attn_bwd_smem_bytes(
                        f.head_dim,
                        int(r["tcgen05.q_stages"]),
                        cta_group=int(r["tcgen05.bwd_cta_group"]),
                    ),
                    "derived",
                    "per-CTA SMEM bytes including lower MMA buffers + upper-128 KiB sLSE/sdPsum/sdQaccum + mbarriers",
                ),
            ),
        ),
        PlanField("smem_capacity", legal=Unbounded("pos_int"), pinnable=False, rules=(
            DefaultRule("attn_bwd_smem_cap", lambda _f: True, tgt.smem_capacity, "derived",
                        "target per-CTA shared memory capacity"),
        )),
        PlanField(
            "threads",
            legal=ChoiceSet((ATTN_BWD_THREADS,)),
            pinnable=False,
            rules=(
                DefaultRule(
                    "attn_bwd_threads",
                    lambda _f: True,
                    ATTN_BWD_THREADS,
                    "derived",
                    "16 warps (512 threads) with setmaxnreg",
                ),
            ),
        ),
        PlanField(
            "grid",
            inputs=("tcgen05.bwd_cta_group", "attn.bwd_pack_factor"),
            legal=Unbounded("str"),
            pinnable=False,
            rules=(
                DefaultRule(
                    "attn_bwd_grid",
                    lambda _f: True,
                    lambda f, r: (
                        f"(ceil(t_len / {attn_bwd_tile_shape(f.head_dim, cta_group=int(r['tcgen05.bwd_cta_group']))[0]}) * {int(r['tcgen05.bwd_cta_group'])}, "
                        f"h_kv * n_packs, batch_size)"
                    ),
                    "derived",
                    "SPT descending-work_n L2 head-swizzled grid (deadlock-free topological order for deterministic dQ semaphore)",
                ),
            ),
        ),
        PlanField("contracts", legal=Unbounded("tuple"), pinnable=False, rules=(
            DefaultRule("attn_bwd_contracts", lambda _f: True, facts.contracts, "derived",
                        "explicit OPT_CONTRACT declarations active on this backward program"),
        )),
        PlanField("compile_route", legal=Unbounded("str"), pinnable=False, rules=(
            DefaultRule("attn_bwd_compile_route", lambda _f: True,
                        "FrontendNext; extension compiler default; exported object", "derived",
                        "CuTe DSL FrontendNext compile, exported object"),
        )),
        PlanField("card", legal=Unbounded("str"), pinnable=False, rules=(
            DefaultRule(
                "attn_bwd_card",
                lambda _f: True,
                facts.card_key,
                "derived" if facts.card_key == DEFAULT_CARD else "inherited",
                f"target hardware descriptor ({facts.card_name})",
            ),
        )),
        PlanField("attn.causal", legal=BoolDomain(), omit_when_unpinned=True, rules=(
            DefaultRule("attn_bwd_causal_default", lambda _f: True, True, "derived",
                        "causal lower-triangular mask (False = bidirectional full-sequence backward)"),
        )),
        PlanField("attn.softcap", legal=Unbounded("nonneg_float"), omit_when_unpinned=True, rules=(
            DefaultRule("attn_bwd_softcap_default", lambda _f: True, 0.0, "derived",
                        "logit softcap value (> 0 folds 1 - tanh^2(s/cap) chain-rule derivative in Phase 1)"),
        )),
        PlanField("attn.alibi", legal=BoolDomain(), omit_when_unpinned=True, rules=(
            DefaultRule("attn_bwd_alibi_default", lambda _f: True, False, "derived",
                        "enable ALiBi geometric per-head linear distance bias in backward score reconstruction"),
        )),
        PlanField("attn.alibi_scale", legal=Unbounded("pos_float"), omit_when_unpinned=True, rules=(
            DefaultRule("attn_bwd_alibi_scale_default", lambda _f: True, 1.0, "derived",
                        "multiplier applied to ALiBi per-head slopes when attn.alibi=True"),
        )),
        PlanField("attn.sink_logit", legal=Unbounded("opt_float"), omit_when_unpinned=True, rules=(
            DefaultRule("attn_bwd_sink_logit_default", lambda _f: True, None, "derived",
                        "virtual attention-sink logit (exact via forward LSE/O since V_sink = 0)"),
        )),
        PlanField("attn.score_mod", legal=Unbounded("opt_str"), omit_when_unpinned=True, rules=(
            DefaultRule("attn_bwd_score_mod_default", lambda _f: True, None, "derived",
                        "canonical JSON of declarative ScoreExpr (differentiated symbolically via diff_score())"),
        )),
        PlanField("attn.block_mask", legal=BoolDomain(), omit_when_unpinned=True, rules=(
            DefaultRule("attn_bwd_block_mask_default", lambda _f: True, False, "derived",
                        "enable CSR BlockMask (q_num_blocks, q_indices, q_sem_ranks) O(1) sparse Q-block skipping"),
        )),
        PlanField("attn.mask_mod", legal=Unbounded("opt_str"), omit_when_unpinned=True, rules=(
            DefaultRule("attn_bwd_mask_mod_default", lambda _f: True, None, "derived",
                        "canonical JSON of declarative ScoreCond elementwise mask applied on partial blocks"),
        )),
        PlanField("attn.doc_mask", legal=BoolDomain(), omit_when_unpinned=True, rules=(
            DefaultRule("attn_bwd_doc_mask_default", lambda _f: True, False, "derived",
                        "enable exact unaligned multi-document doc_id[b, q] == doc_id[b, k] masking in backward"),
        )),
        PlanField("attn.key_mask", legal=BoolDomain(), omit_when_unpinned=True, rules=(
            DefaultRule("attn_bwd_key_mask_default", lambda _f: True, False, "derived",
                        "enable zero-copy per-batch boolean/uint8 key_mask[B, T] key padding mask in backward"),
        )),
        PlanField("attn.head_bias", legal=BoolDomain(), omit_when_unpinned=True, rules=(
            DefaultRule("attn_bwd_head_bias_default", lambda _f: True, False, "derived",
                        "enable 1-D per-head float32 bias tensor head_bias[H_q] in backward score reconstruction"),
        )),
        PlanField("attn.score_bias", legal=BoolDomain(), omit_when_unpinned=True, rules=(
            DefaultRule("attn_bwd_score_bias_default", lambda _f: True, False, "derived",
                        "enable broadcastable float32 additive score_bias tensor in backward score reconstruction"),
        )),
        PlanField("attn.score_bias_grad", legal=BoolDomain(), omit_when_unpinned=True, rules=(
            DefaultRule("attn_bwd_score_bias_grad_default", lambda _f: True, False, "derived",
                        "enable fused zero-copy FP32 L2 reduction of dL/d(score_bias) in main_bwd"),
        )),
    ])

    # ---- Resource constraints: SMEM, q_stages, TMEM, threads
    def _smem_check(f: AttnBwdFacts, r: dict[str, Any]) -> str | None:
        cg = int(r["tcgen05.bwd_cta_group"])
        used = attn_bwd_smem_bytes(f.head_dim, int(r["tcgen05.q_stages"]), cta_group=cg)
        cap = int(f.tgt.smem_capacity)
        if used > cap:
            return (
                f"[attn_bwd_smem_limit] shared memory {used} B exceeds target {f.tgt.arch} "
                f"capacity {cap} B (cta_group={cg}, q_stages={r['tcgen05.q_stages']}; excess +{used - cap} B)"
            )
        return None

    def _q_stages_check(f: AttnBwdFacts, r: dict[str, Any]) -> str | None:
        cg = int(r["tcgen05.bwd_cta_group"])
        qs = int(r["tcgen05.q_stages"])
        fit = _max_fitting_q_stages(f.head_dim, int(f.tgt.smem_capacity), cta_group=cg)
        if qs > fit:
            return (
                f"[attn_bwd_q_stages_limit] tcgen05.q_stages={qs} exceeds max fitting stages {fit} "
                f"for D={f.head_dim}, cta_group={cg} on {f.tgt.arch} ({f.tgt.smem_capacity} B SMEM)"
            )
        return None

    def _tmem_check(f: AttnBwdFacts, r: dict[str, Any]) -> str | None:
        alloc = int(r["tcgen05.tmem_cols"])
        used = int(r["tcgen05.tmem_used_cols"])
        tmem_cap = int(getattr(f.tgt, "tmem_cols", 0) or 0)
        if used > alloc:
            return f"[attn_bwd_tmem_limit] active TMEM {used} cols > allocated {alloc} cols"
        if tmem_cap <= 0 or alloc > tmem_cap:
            return (
                f"[attn_bwd_tmem_limit] TMEM allocation {alloc} cols exceeds target {f.tgt.arch} "
                f"TMEM capacity {tmem_cap} cols"
            )
        return None

    def _threads_check(f: AttnBwdFacts, r: dict[str, Any]) -> str | None:
        n_thr = int(r["threads"])
        if n_thr > int(f.tgt.max_threads):
            return (
                f"[attn_bwd_threads_limit] CTA threads {n_thr} exceeds target {f.tgt.arch} "
                f"max_threads {f.tgt.max_threads}"
            )
        return None

    constraints = (
        ResourceConstraint(
            "attn_bwd_smem_limit",
            "E-SMEM",
            ("tcgen05.q_stages", "tcgen05.bwd_cta_group"),
            _smem_check,
            "reduce tcgen05.q_stages to fit target SMEM capacity",
            resource="bytes",
        ),
        ResourceConstraint(
            "attn_bwd_q_stages_limit",
            "E-SMEM",
            ("tcgen05.q_stages", "tcgen05.bwd_cta_group"),
            _q_stages_check,
            "pin tcgen05.q_stages within SMEM capacity",
            resource="stages",
        ),
        ResourceConstraint(
            "attn_bwd_tmem_limit",
            "E-TMEM",
            ("tcgen05.tmem_cols", "tcgen05.tmem_used_cols"),
            _tmem_check,
            "target an SM100/SM103 architecture with 512 TMEM columns",
            resource="tmem_cols",
        ),
        ResourceConstraint(
            "attn_bwd_threads_limit",
            "E-THREADS",
            ("threads",),
            _threads_check,
            "reduce CTA warp count",
            resource="threads",
        ),
    )
    return PlanSchema(f"attn_bwd_tc_gqa_d{d_val}", fields, constraints=constraints)


def plan_attn_bwd_schema(
    prog: Any,
    core: Any,
    tgt: Any,
    pins: dict[str, tuple[Any, str]],
    card_key: str,
    card_name: str,
    *,
    head_dim: int | None = None,
    binding: Any = None,
):
    """Evaluate a 5-MMA ``tcgen05`` causal GQA attention backward plan via ``PlanSchema``."""
    from .core import Field, Plan

    if not tgt.has("tcgen05"):
        raise EmitError(
            "E-TARGET",
            f"tcgen05 attention backward requires a target with 'tcgen05', got {tgt.arch!r}",
            getattr(prog, "where", None),
            "target sm_100f, sm_103f, sm_100a, or sm_103a",
        )

    d_val = _extract_head_dim(prog, head_dim, binding=binding)
    if d_val not in ATTN_BWD_VALID_HEAD_DIMS:
        raise EmitError(
            "E-SHAPE",
            f"tcgen05 attention backward supports head_dim in {sorted(ATTN_BWD_VALID_HEAD_DIMS)}, got {d_val}",
            getattr(prog, "where", None),
            "use head_dim=64, head_dim=128, or head_dim=256",
        )
    facts = AttnBwdFacts(
        prog=prog,
        core=core,
        tgt=tgt,
        card_key=card_key,
        card_name=card_name,
        head_dim=d_val,
        contracts=_extract_contracts(prog),
    )

    schema = build_attn_bwd_schema(facts)
    entries, resolved = schema.evaluate(
        facts,
        prog=prog,
        pins=dict(pins or {}),
        card_key=card_key,
        card_name=card_name,
    )
    feasible = schema.compute_feasible(facts, resolved)

    ext = (
        ("B", "batch_size", 1, "any positive batch extent"),
        ("Hq", "h_q", 1, "positive multiple of h_kv (GQA or MHA)"),
        ("Hkv", "h_kv", 1, "any positive KV head count dividing h_q"),
        ("T", "t_len", 1, "any positive sequence length (predicated edge Q/KV tiles)"),
        ("D", "head_dim", d_val, f"fixed compiled head dimension D={d_val}"),
    )
    entries.append((
        "extents",
        Field(ext, "derived", "5-MMA KV-outer tcgen05 causal GQA backward extent rules", (), None, "attn_bwd_extents"),
    ))
    return Plan(tuple(entries)).with_meta((schema,), feasible)


@dataclass(frozen=True)
class _StandaloneProg:
    name: str
    target: str
    head_dim: int
    contracts: tuple[str, ...] = ()
    where: Any = None
    pin_where: dict[str, Any] | None = None
    pin_targets: dict[str, Any] | None = None


def plan_attn_bwd(
    head_dim: int,
    *,
    target: str = "sm_100f",
    cta_group: int | None = None,
    q_stages: int | None = None,
    nondet_dq: bool | None = None,
    pack_factor: int | None = None,
    use_spt: bool | None = None,
    causal: bool | None = None,
    softcap: float | None = None,
    alibi: bool | None = None,
    alibi_scale: float | None = None,
    sink_logit: float | None = None,
    score_mod: Any = None,
    block_mask: bool = False,
    mask_mod: Any = None,
    doc_mask: bool = False,
    key_mask: bool = False,
    head_bias: bool = False,
    score_bias: bool = False,
    score_bias_grad: bool = False,
    contracts: tuple[str, ...] = (),
    pins: dict[str, tuple[Any, str]] | None = None,
    name: str | None = None,
):
    """Standalone convenience planner for ``attn_bwd_tc_gqa_{d64,d128}``."""
    from ..score_mod import trace_mask_mod, trace_score_mod

    tgt = TARGETS[target]
    card_key = default_card_for(target)
    card_name = CARDS[card_key].name if card_key in CARDS else target
    prog = _StandaloneProg(
        name=name or f"attn_bwd_tc_gqa_d{int(head_dim)}",
        target=target,
        head_dim=int(head_dim),
        contracts=tuple(contracts),
    )
    ov: dict[str, tuple[Any, str]] = dict(pins or {})
    if cta_group is not None:
        ov["tcgen05.bwd_cta_group"] = (int(cta_group), "caller override")
    if q_stages is not None:
        ov["tcgen05.q_stages"] = (int(q_stages), "caller override")
    if nondet_dq is not None:
        ov["attn.bwd_nondet_dq"] = (bool(nondet_dq), "caller override")
    if pack_factor is not None:
        ov["attn.bwd_pack_factor"] = (int(pack_factor), "caller override")
    if use_spt is not None:
        ov["attn.bwd_spt"] = (bool(use_spt), "caller override")
    if causal is not None and not bool(causal):
        ov["attn.causal"] = (False, "caller override")
    if softcap is not None and float(softcap) > 0.0:
        ov["attn.softcap"] = (float(softcap), "caller override")
    if alibi:
        ov["attn.alibi"] = (True, "caller override")
        if alibi_scale is not None and float(alibi_scale) != 1.0:
            ov["attn.alibi_scale"] = (float(alibi_scale), "caller override")
    if sink_logit is not None:
        ov["attn.sink_logit"] = (float(sink_logit), "caller override")
    if score_mod is not None:
        sm_expr = trace_score_mod(score_mod)
        if sm_expr is not None:
            ov["attn.score_mod"] = (sm_expr.to_canonical_json(), "caller override")
    if block_mask:
        ov["attn.block_mask"] = (True, "caller override")
    if mask_mod is not None:
        mm_cond = trace_mask_mod(mask_mod)
        if mm_cond is not None:
            ov["attn.mask_mod"] = (mm_cond.to_canonical_json(), "caller override")
    if doc_mask:
        ov["attn.doc_mask"] = (True, "caller override")
    if key_mask:
        ov["attn.key_mask"] = (True, "caller override")
    if head_bias:
        ov["attn.head_bias"] = (True, "caller override")
    if score_bias:
        ov["attn.score_bias"] = (True, "caller override")
    if score_bias_grad:
        ov["attn.score_bias_grad"] = (True, "caller override")
    return plan_attn_bwd_schema(prog, None, tgt, ov, card_key, card_name, head_dim=head_dim)
