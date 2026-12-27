# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Clean-room SM100/SM103 ``tcgen05`` 5-MMA KV-outer causal GQA attention backward emitter
for ``D=64`` and ``D=128`` (Layer 5).

Driven directly from the Peled-POR-verified ``Tcgen05Spec`` in ``ws/tcgen05_attn_bwd.py``
and the declarative ``PlanSchema`` in ``plan/attn_bwd.py``.

Architecture highlights (v2 default, 16 warps = 512 threads with ``setmaxnreg``):
  - **Stage A (1-CTA ``128x128``, ``D=64`` & ``D=128``):**
      * 1-step software-pipelined 5-MMA loop decoupling ``S(t)`` from ``dP(t)``
        (``split_P_dS=True`` dedicated ``tPT``/``tDST`` for ``D=64``; ``tST/tPT`` and
        ``tDPT/tDST/tDQ`` aliasing for ``D=128`` with 512/512 TMEM occupancy).
      * Dual compute warpgroups (``compute_0`` w4..7 on ``q=0..63``, ``compute_1`` w8..11
        on ``q=64..127``) using packed ``f32x2`` math (``fma/sub/mul_packed_f32x2``,
        ``cvt.rn.bf16x2.f32``), hoisted ``if need_mask:`` loops, and async 1-D TMA bulk
        ``sLSE``/``sdPsum`` loads from warp 13 into upper-128 KiB SMEM.
      * Dedicated ``dq_reduce`` warpgroup (w0..3): ``Ld32x32b.x32`` -> 16B R->S into
        2-stage upper-SMEM ``sdQaccum`` (TMEM fragment order) -> ``fence.proxy.async.shared::cta``
        -> ``bar.sync`` -> warp 0 lane 0 fires ``cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32``.
      * Deterministic default (``nondet_dq=False``): SPT descending-``work_n`` L2 head-swizzled
        grid + pre-wait ``ld.global.acquire.gpu`` polling + 1-Q-block delayed
        ``red.async.release.gpu.global.add.s32`` (zero ``MEMBAR.GL`` stall; immediate release on
        short tiles ``< 16`` Q-blocks).
      * GQA ``pack_factor`` grid expansion (``0`` = full head loop with zero ``dK``/``dV``
        atomics/postprocess; ``1`` or ``2`` = split-pack/TMA-reduce FP32 ``dk_accum``/``dv_accum``).
  - **Stage B (2-CTA ``256x128``, ``D=128``, ``cta_group=2, cluster=(2,1,1)``):**
      * 2-CTA TMA loads (``sK``/``sV``/``sKt``/``sQ``/``sQt``/``sDO``/``sDOt``),
        ``TWO_CTA_PIPELINED`` 5-MMA schedule (``S(t+1) -> dK(t) -> dP(t+1) -> dQ(t) -> dV(t+1)``),
        warp 14 ``relay`` performing 16 KiB ``cp.async.bulk.shared::cluster`` ``sdS_xchg`` peer
        exchange, ``tDQ[64..128)`` ``TMEM_FRAG_2CTA`` layout, and per-CTA-rank ``dq_sem[..., 2]``.
  - **Companion kernels:**
      * Fused PDL-enabled ``attn_bwd_preprocess_v2`` (``delta``, ``lse_log2``, zero ``dq_accum``
        + optional ``dq_sem`` / ``dkv_accum``).
      * Fragment-order ``attn_bwd_dq_postprocess_v2`` (``TMEM_FRAG_1CTA`` and ``TMEM_FRAG_2CTA``).
      * ``attn_bwd_dkv_postprocess_v2`` (for ``pack_factor < gqa``).
  - **Clean-room technique attribution:**
      Warp specialization, 512/512 TMEM packing, upper-SMEM stats/``sdQaccum`` placement,
      SPT descending-KV scheduling with delayed ``red.async.release.gpu``, TMA bulk ``dQ``
      reduce-add, and 2-CTA ``sdS_xchg`` cluster relay are clean-room Sleek implementations
      inspired by FlashAttention-4 SM100 backward techniques.

Pure Python standard library only (Layer 5; zero third-party imports).
"""
from contextlib import nullcontext
from typing import Any

from ....base import TARGETS, EmitError
from ...sm12x.gemm import HEADER, _W
from ....lang import BF16, F32, ex, f32
from ....mathform import dims, kernel
from ....plan.attn_bwd import plan_attn_bwd
from ....ws import Tcgen05Spec
from ....ws.tcgen05_attn_bwd import (
    ATTN_BWD_DEFAULT_Q_STAGES,
    ATTN_BWD_DQ_FP16_CONTRACT,
    ATTN_BWD_FAST_EXP2_CONTRACT,
    ATTN_BWD_FIXED_SHIFT_CONTRACT,
    ATTN_BWD_NONDET_CONTRACT,
    ATTN_BWD_VALID_FAST_EXP2_MODES,
    ATTN_BWD_VALID_HEAD_DIMS,
    attn_bwd_default_stages,
    attn_bwd_smem_layout_bytes,
    attn_bwd_tile_shape,
    attn_bwd_reg_budget,
    build_tcgen05_attn_bwd_spec,
)

GEN = "sleek.dsl.tcgen05_attn_bwd v2"
LOG2_E_F32 = 1.4426950408889634


# Re-export companion kernels and role helpers.
from .companions import (
    attn_bwd_dq_postprocess_program,
    attn_bwd_preprocess_program,
    emit_attn_bwd_dkv_postprocess_module,
    emit_attn_bwd_dq_postprocess_module,
    emit_attn_bwd_preprocess_module,
)

from .roles import (
    _SMEM_DESC_HI_SW128,
    emit_bwd_mma_ptx_helpers,
    emit_bwd_ptx_helpers,
    emit_compute_wg,
    emit_dq_reduce_wg,
    _tcgen05_idesc_bf16,
)


from .d256 import emit_bwd_d256_kernel
from .kernel import emit_bwd_kernel


def emit_tcgen05_attn_bwd(
    w: _W,
    prog: Any = None,
    plan: Any = None,
    params_str: str | None = None,
    args_str: str | None = None,
    *,
    head_dim: int | None = None,
    cta_group: int | None = None,
    q_stages: int | None = None,
    nondet_dq: bool | None = None,
    pack_factor: int | None = None,
    pack_gqa_5d: bool = False,
    use_spt: bool | None = None,
    fast_exp2_mode: str = "none",
    dq_fp16: bool = False,
    dq_fp16_prescale: float = 32.0,
    fixed_shift_bwd: bool = False,
    causal: bool | None = None,
    softcap: float | None = None,
    alibi: bool | None = None,
    alibi_scale: float | None = None,
    sink_logit: float | None = None,
    score_mod: Any = None,
    block_mask: bool | None = None,
    mask_mod: Any = None,
    doc_mask: bool | None = None,
    key_mask: bool | None = None,
    head_bias: bool | None = None,
    score_bias: bool | None = None,
    score_bias_grad: bool | None = None,
    persistent: bool | None = None,
    dq_chunk_cols: int = 16,
    nondet_grid_mode: str = "auto",
    use_pdl: bool = False,
    contracts: tuple[str, ...] = (),
    target: str | None = None,
    allow_racy: bool = False,
    spec: Tcgen05Spec | None = None,
) -> Tcgen05Spec:
    """Emit the 5-MMA KV-outer ``tcgen05`` causal GQA backward CuTe DSL module body into ``w``.

    Accepts BOTH:
      1. Family-dispatcher adapter signature ``emit_tcgen05_attn_bwd(w, prog, plan, params_str, args_str, allow_racy=...)``
         (invoked from ``families/attention.py``), and
      2. Direct keyword signature ``emit_tcgen05_attn_bwd(w, head_dim=128, cta_group=2, ...)``.

    Enforces ``OPT_CONTRACT("attn_bwd_nondet_dq")`` when ``nondet_dq=True`` and runs
    uncapped Peled-POR ``spec.verify(stage_cap=None)`` before emitting any device code.
    """
    _ = (params_str, args_str)  # host C-ABI parameters are derived from plan & mode
    if plan is not None:
        if head_dim is None:
            head_dim = int(plan["attn.head_dim"])
        if cta_group is None:
            cta_group = int(plan.get("tcgen05.bwd_cta_group", 2 if head_dim == 128 else 1))
        if q_stages is None:
            q_stages = int(plan.get("tcgen05.q_stages", attn_bwd_default_stages(head_dim, cta_group=cta_group)[0]))
        if nondet_dq is None:
            nondet_dq = bool(plan.get("attn.bwd_nondet_dq", False))
        if pack_factor is None:
            pack_factor = int(plan.get("attn.bwd_pack_factor", 0))
        if use_spt is None:
            use_spt = bool(plan.get("attn.bwd_spt", True))
        if causal is None:
            causal = bool(plan.get("attn.causal", True))
        if softcap is None:
            softcap = float(plan.get("attn.softcap", 0.0) or 0.0)
        if alibi is None:
            alibi = bool(plan.get("attn.alibi", False))
        if alibi_scale is None:
            alibi_scale = float(plan.get("attn.alibi_scale", 1.0))
        if sink_logit is None:
            sink_logit = plan.get("attn.sink_logit", None)
        if score_mod is None:
            score_mod = plan.get("attn.score_mod", None)
        if block_mask is None:
            block_mask = bool(plan.get("attn.block_mask", False))
        if mask_mod is None:
            mask_mod = plan.get("attn.mask_mod", None)
        if doc_mask is None:
            doc_mask = bool(plan.get("attn.doc_mask", False))
        if key_mask is None:
            key_mask = bool(plan.get("attn.key_mask", False))
        if head_bias is None:
            head_bias = bool(plan.get("attn.head_bias", False))
        if score_bias is None:
            score_bias = bool(plan.get("attn.score_bias", False))
        if score_bias_grad is None:
            score_bias_grad = bool(plan.get("attn.score_bias_grad", False))
        if target is None:
            target = str(plan.get("target", "sm_100f"))
        if not contracts:
            contracts = tuple(plan.get("contracts", ()) or getattr(prog, "contracts", ()) or ())
    else:
        if head_dim is None:
            raise EmitError("E-SHAPE", "emit_tcgen05_attn_bwd requires head_dim or plan", None, "pass head_dim=64, head_dim=128, or head_dim=256")
        cta_group = 1 if cta_group is None else int(cta_group)
        if q_stages is None:
            q_stages = attn_bwd_default_stages(int(head_dim), cta_group=cta_group)[0]
        nondet_dq = False if nondet_dq is None else bool(nondet_dq)
        pack_factor = 0 if pack_factor is None else int(pack_factor)
        use_spt = True if use_spt is None else bool(use_spt)
        causal = True if causal is None else bool(causal)
        softcap = 0.0 if softcap is None else float(softcap)
        alibi = False if alibi is None else bool(alibi)
        alibi_scale = 1.0 if alibi_scale is None else float(alibi_scale)
        block_mask = False if block_mask is None else bool(block_mask)
        doc_mask = False if doc_mask is None else bool(doc_mask)
        key_mask = False if key_mask is None else bool(key_mask)
        head_bias = False if head_bias is None else bool(head_bias)
        score_bias = False if score_bias is None else bool(score_bias)
        score_bias_grad = False if score_bias_grad is None else bool(score_bias_grad)
        target = "sm_100f" if target is None else str(target)

    d_val = int(head_dim)
    cg = int(cta_group)
    if d_val not in ATTN_BWD_VALID_HEAD_DIMS:
        raise EmitError(
            "E-SHAPE",
            f"emit_tcgen05_attn_bwd supports head_dim in {sorted(ATTN_BWD_VALID_HEAD_DIMS)}, got {head_dim}",
            None,
            "use head_dim=64, head_dim=128, or head_dim=256",
        )
    if nondet_dq and ATTN_BWD_NONDET_CONTRACT not in tuple(contracts):
        raise EmitError(
            "E-CONTRACT",
            f"nondet_dq=True requires explicit OPT_CONTRACT({ATTN_BWD_NONDET_CONTRACT!r})",
            None,
            f"declare contracts=({ATTN_BWD_NONDET_CONTRACT!r},) on the backward program",
        )
    if fast_exp2_mode not in ATTN_BWD_VALID_FAST_EXP2_MODES:
        raise EmitError(
            "E-SHAPE",
            f"unsupported fast_exp2_mode={fast_exp2_mode!r}; expected one of {ATTN_BWD_VALID_FAST_EXP2_MODES}",
            None,
            f"use one of {ATTN_BWD_VALID_FAST_EXP2_MODES}",
        )
    if fast_exp2_mode != "none" and ATTN_BWD_FAST_EXP2_CONTRACT not in tuple(contracts):
        raise EmitError(
            "E-CONTRACT",
            f"fast_exp2_mode={fast_exp2_mode!r} requires explicit OPT_CONTRACT({ATTN_BWD_FAST_EXP2_CONTRACT!r})",
            None,
            f"declare contracts=({ATTN_BWD_FAST_EXP2_CONTRACT!r},) on the backward program",
        )
    if dq_fp16 and ATTN_BWD_DQ_FP16_CONTRACT not in tuple(contracts):
        raise EmitError(
            "E-CONTRACT",
            f"dq_fp16=True requires explicit OPT_CONTRACT({ATTN_BWD_DQ_FP16_CONTRACT!r})",
            None,
            f"declare contracts=({ATTN_BWD_DQ_FP16_CONTRACT!r},) on the backward program",
        )
    if fixed_shift_bwd and ATTN_BWD_FIXED_SHIFT_CONTRACT not in tuple(contracts):
        raise EmitError(
            "E-CONTRACT",
            f"fixed_shift_bwd=True requires explicit OPT_CONTRACT({ATTN_BWD_FIXED_SHIFT_CONTRACT!r})",
            None,
            f"declare contracts=({ATTN_BWD_FIXED_SHIFT_CONTRACT!r},) on the backward program",
        )
    tgt = TARGETS.get(target)
    if tgt is None or not tgt.has("tcgen05"):
        raise EmitError(
            "E-TARGET",
            f"emit_tcgen05_attn_bwd requires a tcgen05 target, got {target!r}",
            None,
            "target sm_100f, sm_100a, or sm_103a",
        )

    if pack_gqa_5d and int(pack_factor) not in (0, 2):
        raise EmitError(
            "E-SHAPE",
            f"pack_gqa_5d=True requires pack_factor in (0, 2), got pack_factor={pack_factor}",
            None,
            "use pack_factor=2 (or 0) for 5D PACK_GQA",
        )
    if pack_gqa_5d and (bool(alibi) or (score_mod is not None) or bool(score_bias) or bool(key_mask)):
        raise EmitError(
            "E-SHAPE",
            "pack_gqa_5d=True does not combine with alibi, custom score_mod, score_bias, or key_mask in tcgen05 backward",
            None,
            "use standard 4D layout (pack_gqa_5d=False) for these attention variants",
        )
    if bool(score_bias_grad) and not bool(score_bias):
        raise EmitError(
            "E-SHAPE",
            "score_bias_grad=True requires score_bias=True in tcgen05 backward",
            None,
            "pass score_bias=True alongside score_bias_grad=True",
        )
    from ....score_mod import trace_mask_mod, trace_score_mod

    sm_expr = trace_score_mod(score_mod) if score_mod is not None else None
    mm_cond = trace_mask_mod(mask_mod) if mask_mod is not None else None
    use_bm = bool(block_mask or (mm_cond is not None) or doc_mask)
    if use_bm and (not nondet_dq):
        use_spt = False  # ascending work_n matches BlockMask q_sem_ranks strictly (zero deadlock)
    has_sb = bool(score_bias) or bool(score_bias_grad)
    has_sm = (
        (float(softcap or 0.0) > 0.0) or bool(alibi) or (sm_expr is not None)
        or (mm_cond is not None) or bool(key_mask) or bool(head_bias) or has_sb
    )
    _ = sink_logit  # Exact via forward LSE & O (V_sink = 0 -> delta = O.dO = sum P dP)
    tc_spec = spec or build_tcgen05_attn_bwd_spec(
        head_dim=d_val,
        cta_group=cg,
        q_stages=int(q_stages),
        nondet_dq=bool(nondet_dq),
        has_score_mod=has_sm,
        has_score_bias=has_sb,
        persistent=bool(False if persistent is None else persistent),
        target=target,
    )
    tc_spec.verify(allow_racy=allow_racy, stage_cap=None)

    if d_val == 256:
        return emit_bwd_d256_kernel(
            w,
            nondet_dq=bool(nondet_dq),
            use_spt=bool(use_spt),
            allow_racy=allow_racy,
            tc_spec=tc_spec,
            pack_factor=int(pack_factor),
            pack_gqa_5d=bool(pack_gqa_5d),
            fast_exp2_mode=str(fast_exp2_mode),
            dq_fp16=bool(dq_fp16),
            fixed_shift_bwd=bool(fixed_shift_bwd),
            causal=bool(causal),
            softcap=float(softcap or 0.0),
            alibi=bool(alibi),
            alibi_scale=float(alibi_scale),
            score_mod=sm_expr,
            block_mask=use_bm,
            mask_mod=mm_cond,
            doc_mask=bool(doc_mask),
            key_mask=bool(key_mask),
            head_bias=bool(head_bias),
            score_bias=bool(score_bias),
            score_bias_grad=bool(score_bias_grad),
        )

    return emit_bwd_kernel(
        w,
        head_dim=d_val,
        cta_group=cg,
        q_stages=int(q_stages),
        nondet_dq=bool(nondet_dq),
        pack_factor=int(pack_factor),
        pack_gqa_5d=bool(pack_gqa_5d),
        use_spt=bool(use_spt),
        allow_racy=allow_racy,
        tc_spec=tc_spec,
        fast_exp2_mode=str(fast_exp2_mode),
        dq_fp16=bool(dq_fp16),
        dq_fp16_prescale=float(dq_fp16_prescale),
        fixed_shift_bwd=bool(fixed_shift_bwd),
        causal=bool(causal),
        softcap=float(softcap or 0.0),
        alibi=bool(alibi),
        alibi_scale=float(alibi_scale),
        score_mod=sm_expr,
        block_mask=use_bm,
        mask_mod=mm_cond,
        doc_mask=bool(doc_mask),
        key_mask=bool(key_mask),
        head_bias=bool(head_bias),
        score_bias=bool(score_bias),
        score_bias_grad=bool(score_bias_grad),
        persistent=bool(False if persistent is None else persistent),
        dq_chunk_cols=int(dq_chunk_cols),
        nondet_grid_mode=str(nondet_grid_mode),
        use_pdl=bool(use_pdl),
    )


def emit_tcgen05_attn_bwd_module(
    *,
    head_dim: int,
    cta_group: int | None = None,
    q_stages: int | None = None,
    nondet_dq: bool = False,
    pack_factor: int = 0,
    pack_gqa_5d: bool = False,
    use_spt: bool | None = None,
    fast_exp2_mode: str = "none",
    dq_fp16: bool = False,
    dq_fp16_prescale: float = 32.0,
    fixed_shift_bwd: bool = False,
    causal: bool = True,
    softcap: float = 0.0,
    alibi: bool = False,
    alibi_scale: float = 1.0,
    sink_logit: float | None = None,
    score_mod: Any = None,
    block_mask: bool = False,
    mask_mod: Any = None,
    doc_mask: bool = False,
    key_mask: bool = False,
    head_bias: bool = False,
    score_bias: bool = False,
    score_bias_grad: bool = False,
    persistent: bool | None = None,
    dq_chunk_cols: int = 16,
    nondet_grid_mode: str = "auto",
    use_pdl: bool = False,
    contracts: tuple[str, ...] = (),
    target: str = "sm_100f",
    allow_racy: bool = False,
    name: str | None = None,
) -> tuple[str, Tcgen05Spec, Any]:
    """Emit a complete, self-contained CuTe DSL Python module string for ``attn_bwd_tc_gqa_{d64,d128}``.

    Returns ``(module_source, tcgen05_spec, plan)``.
    """
    d_val = int(head_dim)
    eff_cg = (2 if d_val == 128 else 1) if cta_group is None else int(cta_group)
    kname = name or (f"attn_bwd_tc_gqa_d{d_val}_{eff_cg}cta" + ("_nondet" if nondet_dq else "_det"))
    eff_contracts = tuple(contracts)
    plan = plan_attn_bwd(
        d_val,
        target=target,
        cta_group=eff_cg,
        q_stages=q_stages,
        nondet_dq=nondet_dq,
        pack_factor=pack_factor,
        use_spt=use_spt,
        causal=causal,
        softcap=softcap,
        alibi=alibi,
        alibi_scale=alibi_scale,
        sink_logit=sink_logit,
        score_mod=score_mod,
        block_mask=block_mask,
        mask_mod=mask_mod,
        doc_mask=doc_mask,
        key_mask=key_mask,
        head_bias=head_bias,
        score_bias=score_bias,
        score_bias_grad=score_bias_grad,
        contracts=eff_contracts,
        name=kname,
    )
    w = _W()
    w(HEADER.format(
        gen=GEN,
        name=kname,
        phash=plan.hash(),
        nhash=plan.numeric_hash(),
    ).rstrip())
    w("import cutlass")
    w("import cutlass.cute as cute")
    w("import cuda.bindings.driver as cuda")
    w("")
    tc_spec = emit_tcgen05_attn_bwd(
        w,
        plan=plan,
        pack_gqa_5d=pack_gqa_5d,
        fast_exp2_mode=fast_exp2_mode,
        dq_fp16=dq_fp16,
        dq_fp16_prescale=dq_fp16_prescale,
        fixed_shift_bwd=fixed_shift_bwd,
        causal=causal,
        softcap=softcap,
        alibi=alibi,
        alibi_scale=alibi_scale,
        sink_logit=sink_logit,
        score_mod=score_mod,
        block_mask=block_mask,
        mask_mod=mask_mod,
        doc_mask=doc_mask,
        key_mask=key_mask,
        head_bias=head_bias,
        score_bias=score_bias,
        score_bias_grad=score_bias_grad,
        persistent=persistent,
        dq_chunk_cols=dq_chunk_cols,
        nondet_grid_mode=nondet_grid_mode,
        use_pdl=bool(use_pdl),
        contracts=eff_contracts,
        allow_racy=allow_racy,
    )
    return w.text(), tc_spec, plan
