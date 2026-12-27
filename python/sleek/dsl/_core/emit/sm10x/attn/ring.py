# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SM100/SM103 ``tcgen05`` forward causal GQA attention ``v5`` emitter (Layer 5).

Contains ``emit_ring_attn`` and its v5-specific emission logic for the
1-CTA / 2-CTA 512-thread unified-ring pipeline. Dispatched from ``emit/sm10x/attn/__init__.py``.
"""
from __future__ import annotations

from ....base import TARGETS
from ....graph.program import ProgramGraph
from ....softmax_order import (
    LN2_F32,
    LOG2_E_F32,
    RESCALE_SKIP_DELTA,
    THRESHOLD_RESCALE_DELTA,
    SoftmaxOrder,
)
from ...arch import arch_for_target
from ...softmax_helpers import (
    emit_ptx_float_helpers,
    emit_softmax_max_rescale_body,
    emit_ring_row_softmax_helpers,
)
from ....ws import Tcgen05Spec
from .common import emit_tcgen05_attn_imports, slot_map as _slot_map


def emit_ring_attn(
    w,
    g: ProgramGraph,
    plan,
    spec: Tcgen05Spec,
    order: SoftmaxOrder,
    params_str: str,
    args_str: str,
    *,
    allow_racy: bool = False,
) -> None:
    """FA4-inspired SM100/SM103 ``v5`` 1-CTA 512-thread forward attention emitter (Tier-1 clean-room).

    Technique credit: FA4 SM100 forward warp/pipeline architecture (192/192/72/56 regs, 1024B-aligned
    sQ[2] + unified sKV[3] ring + full-width sO[2] + dedicated w13 epilogue TMA S2G warp with
    read-only bulk wait, unified 2-stage s_p_o consumer_count=256 with spo-folded tO release +
    one-way p_lastsplit cols 96..127 + tile-end o_acc_done, per-warp 64-thread NamedBarriers,
    superblock-peeled branchless unrolled 4x32 register-resident softmax with deferred row_sum,
    precomputed MMA descriptors with peeled K-loop and single elect.sync per GEMM, late-claim CLC,
    and 4D TMA pack_gqa).

    Bit-exact by default (0 bit diffs vs r32_exact / sm_120a); opt-in OPT_CONTRACT('attn_fast_softmax')
    enables fused FMA scale-sub, packed f32x2_quad row_sum, reverse causal KV order, and rcp.approx.ftz.f32.
    """
    from . import _slot_map
    BM = 128
    CTA_GROUP = int(plan.get("tcgen05.attn_cta_group", 1))
    IS_2CTA = (CTA_GROUP == 2)
    BM_CL = BM * CTA_GROUP
    BS = order.block
    BD = int(plan["attn.head_dim"])
    KV_STAGES = int(plan.get("tcgen05.kv_stages", 3))
    TMEM_COLS = spec.tmem_cols
    USE_CLC = spec.use_clc
    CLC_STAGES = int(plan.get("tcgen05.attn_clc_stages", 2)) if USE_CLC else 1
    CLC_LATE_CLAIM = bool(plan.get("tcgen05.attn_clc_late_claim", False)) and USE_CLC
    PACK_GQA_4D = bool(plan.get("tcgen05.attn_pack_gqa_4d", False)) and (not IS_2CTA)
    GQA_PACK = int(plan.get("tcgen05.attn_pack_gqa_group", 4)) if PACK_GQA_4D else 1
    FAST_SOFTMAX = bool(plan.get("attn.fast_softmax", False))
    ATTN_LPT = bool(plan.get("tcgen05.attn_lpt", True))
    L2_GROUP = int(plan.get("tcgen05.attn_l2_group", 1))
    CAUSAL = bool(plan.get("attn.causal", True))
    SOFTCAP = float(plan.get("attn.softcap", 0.0) or 0.0)
    ALIBI = bool(plan.get("attn.alibi", False))
    ALIBI_SCALE = float(plan.get("attn.alibi_scale", 1.0))
    SINK_LOGIT_RAW = plan.get("attn.sink_logit", None)
    SINK_LOGIT = float(SINK_LOGIT_RAW) if SINK_LOGIT_RAW is not None else None
    SCORE_MOD_RAW = plan.get("attn.score_mod", None)
    if SCORE_MOD_RAW is not None:
        from ....score_mod import trace_score_mod, uses_ops

        SCORE_MOD = trace_score_mod(SCORE_MOD_RAW)
        SM_OPS = uses_ops(SCORE_MOD)
    else:
        SCORE_MOD = None
        SM_OPS = frozenset()
    BATCHED_4D = bool(plan.get("attn.batched_4d", False))
    BLOCK_MASK = bool(plan.get("attn.block_mask", False))
    MASK_MOD_RAW = plan.get("attn.mask_mod", None)
    if MASK_MOD_RAW is not None:
        from ....score_mod import trace_mask_mod, uses_ops as _mm_uses_ops

        MASK_MOD = trace_mask_mod(MASK_MOD_RAW)
        MM_OPS = _mm_uses_ops(MASK_MOD)
    else:
        MASK_MOD = None
        MM_OPS = frozenset()
    DOC_MASK = bool(plan.get("attn.doc_mask", False))
    KEY_MASK = bool(plan.get("attn.key_mask", False))
    HEAD_BIAS = bool(plan.get("attn.head_bias", False))
    SCORE_BIAS = bool(plan.get("attn.score_bias", False))
    if BATCHED_4D or BLOCK_MASK or DOC_MASK or KEY_MASK or HEAD_BIAS or SCORE_BIAS:
        PACK_GQA_4D = False
        GQA_PACK = 1
    HAS_SCORE_MOD = (SOFTCAP > 0.0) or ALIBI or (SCORE_MOD is not None) or SCORE_BIAS
    HAS_SINK = SINK_LOGIT is not None
    OVERRIDE_LOG2 = HAS_SCORE_MOD or HAS_SINK
    FIXED_SHIFT = bool(plan.get("attn.fixed_shift", False))
    FIXED_SHIFT_VAL = float(plan.get("attn.fixed_shift_val", 0.0))
    arch = arch_for_target(spec.target)
    # On SM103, tcgen05.ld.red speeds up plain attention (1.014x at T=2048) by replacing the FPU FMNMX3 tree,
    # whereas MUFU-bound softcap (256 MUFU ops/tile) hides FMNMX3 completely and regressed under ld.red + extra
    # serialized MUFU.TANH(tile_max_hw) (ev:r45-sm103-softcap-and-remote-bwd). Gate ld.red off when SOFTCAP > 0.
    USE_LD_RED = (
        arch.has_ld_red_max
        and (not FIXED_SHIFT)
        and (SOFTCAP == 0.0)
        and (not ALIBI)
        and (SCORE_MOD is None)
        and (not SCORE_BIAS)
        and (not HAS_SINK)
        and (not BLOCK_MASK)
        and (not KEY_MASK)
        and (BS in (64, 128))
    )
    EX2_CHECKERBOARD = bool(plan.get("attn.ex2_checkerboard", False)) and (order.exp in ("fma_emu_f32x2", "fma_emu_f32x2_25", "fma_emu_f32x2_fast"))
    P_REL_COLS = int(plan.get("tcgen05.attn_p_release_cols", 96 if BS >= 128 else 32))
    if P_REL_COLS >= BS:
        P_REL_COLS = BS - 32
    SPLIT_QK = bool(plan.get("tcgen05.attn_split_qk", False)) and (BD >= 64)
    USE_PDL = bool(plan.get("attn.pdl", False))
    THREADS = 512
    ACTIVE_WARPS = 16 if IS_2CTA else 15  # 1-CTA: w15 early-exits; 2-CTA: w15 stays alive for cluster sync
    scale_in_exp = False if OVERRIDE_LOG2 else (order.scale == "exponent")
    fused_fma = False if OVERRIDE_LOG2 else (order.scale == "fused_fma")
    clc_st_sym = "CLC_STAGES" if CLC_STAGES > 1 else "1"
    clc_resp_expr = "clc_resp_ptr + clc_cons.index" if CLC_STAGES > 1 else "clc_resp_ptr"

    # Detect FP16 Q/K/V/O precision (keeping FP32 accumulators & online softmax)
    _sm_pre = _slot_map(g, plan)
    _dom_map = dict(getattr(g, "domains", ()) or ())
    _q_decl_f16 = any(
        getattr(d, "name", None) == _sm_pre.get("q", "q")
        and str(getattr(d, "dtype", "")) in ("f16", "float16")
        for d in (getattr(g, "decls", ()) or ())
    )
    IS_F16 = (
        _dom_map.get("attn.qkv_dtype") == "float16"
        or str(plan.get("attn.precision", "") or "") == "f16"
        or _q_decl_f16
    )
    _qkv_cutlass = "cutlass.Float16" if IS_F16 else "cutlass.BFloat16"
    # UMMA instruction descriptors (PTX ISA tcgen05.mma.kind::f16: D=f32, A/B=f16 (0x0010) or bf16 (0x0490))
    _idesc_dt = 0x00000010 if IS_F16 else 0x00000490
    idesc_qk = ((BM_CL >> 4) << 24) | ((BS >> 3) << 17) | _idesc_dt
    idesc_pv = ((BM_CL >> 4) << 24) | ((BD >> 3) << 17) | 0x00010000 | _idesc_dt
    q_desc_stride = (BM * BD * 2) >> 4
    kv_desc_stride = ((BS // CTA_GROUP) * BD * 2) >> 4
    k_outer_desc_stride = ((BS // CTA_GROUP) * 64 * 2) >> 4  # 1024 for 1-CTA BS=128, 512 for 2-CTA BS=128 / 1-CTA BS=64
    v_k_desc_stride = 2 * min(BD // CTA_GROUP, 64)  # 64 for 2-CTA BD=64 (SW64 atom), 128 otherwise (SW128 atom)
    mma_cg = "cta_group::2" if IS_2CTA else "cta_group::1"
    mbar_arrive_fn = "_v5_mbar_arrive_cluster_pred" if IS_2CTA else "_v5_mbar_arrive_pred"
    k_qk_blocks = BD // 16
    k_pv_blocks = BS // 16
    pv_split_k = P_REL_COLS // 16
    n_sm_chunks = BS // 32
    n_first_chunks = P_REL_COLS // 32

    rmap = spec.res_map()
    role_map = spec.role_map()
    regs_sm = role_map["softmax0"].regs
    regs_corr = role_map["correction"].regs
    regs_other = role_map["mma"].regs
    tmem_bar = next(nb for nb in spec.named_barriers if nb.barrier_id == 9)

    emit_tcgen05_attn_imports(w, use_clc=USE_CLC)
    w(f"LOG2_E = {LOG2_E_F32!r}")
    w(f"LN2 = {LN2_F32!r}")
    w(f"BM = {BM}")
    if IS_2CTA:
        w(f"BM_CL = {BM_CL}")
    w(f"BS = {BS}")
    w(f"BD = {BD}")
    w(f"KV_STAGES = {KV_STAGES}")
    if CLC_STAGES > 1:
        w(f"CLC_STAGES = {CLC_STAGES}")
    w(f"TMEM_COLS = {TMEM_COLS}")
    w(f"THREADS = {THREADS}")
    w(f"ACTIVE_WARPS = {ACTIVE_WARPS}")
    w(f"REGS_SOFTMAX = {regs_sm}")
    w(f"REGS_CORR = {regs_corr}")
    w(f"REGS_OTHER = {regs_other}")
    w(f"S0_TMEM_COL = {rmap['tS0'].col_start}")
    w(f"P0_TMEM_COL = {rmap['tP0_lo'].col_start}")
    w(f"S1_TMEM_COL = {rmap['tS1'].col_start}")
    w(f"P1_TMEM_COL = {rmap['tP1_lo'].col_start}")
    w(f"O0_TMEM_COL = {rmap['tO0'].col_start}")
    w(f"O1_TMEM_COL = {rmap['tO1'].col_start}")
    w(f"TMEM_BAR_ID = {tmem_bar.barrier_id}")
    w(f"TMEM_BAR_THREADS = {tmem_bar.threads}")
    w(f"IDESC_QK = {idesc_qk}")
    w(f"IDESC_PV = {idesc_pv}")
    w(f"Q_DESC_STRIDE = {q_desc_stride}")
    w(f"KV_DESC_STRIDE = {kv_desc_stride}")
    w(f"PACK_GQA_4D = {PACK_GQA_4D}")
    if PACK_GQA_4D:
        w(f"GQA_PACK = {GQA_PACK}")
        w(f"TOK_HALF = {BM // GQA_PACK}")
        w(f"TOK_CTA = {(2 * BM) // GQA_PACK}")
    w(f"FAST_SOFTMAX = {FAST_SOFTMAX}")
    w(f"CLC_LATE_CLAIM = {CLC_LATE_CLAIM}")
    w("")

    emit_ptx_float_helpers(
        w,
        pure=True,
        emit_ex2_emu=(order.exp in ("fma_emu_4", "fma_emu_3")),
        emit_ex2_emu_f32x2=(order.exp in ("fma_emu_f32x2", "fma_emu_f32x2_25")),
        emit_ex2_emu_f32x2_fast=(order.exp == "fma_emu_f32x2_fast"),
        emit_v5_helpers=True,
        emit_tanh=(SOFTCAP > 0.0 or ("tanh" in SM_OPS) or ("tanh" in MM_OPS)),
    )
    if IS_F16:
        w("@cute.jit")
        w("def _cvt_bf16x2(lo: cutlass.Float32, hi: cutlass.Float32) -> cutlass.Uint32:")
        with w.block():
            # PTX ISA: cvt.rn.f16x2.f32 d, a, b -> d[31:16] = f16(a), d[15:0] = f16(b)
            w("return cute.arch.inline_ptx('cvt.rn.f16x2.f32 {$w0}, {$r1}, {$r0};', write_only_types=[cutlass.Uint32], read_only_args=[lo, hi], has_side_effects=False)")
        w("")
    emit_ring_row_softmax_helpers(
        w,
        order,
        emit_all_emu=EX2_CHECKERBOARD,
        override_log2_scores=OVERRIDE_LOG2,
    )

    w("@cute.jit")
    w("def _v5_warp_exit():")
    with w.block():
        w("cute.arch.inline_ptx('exit;', write_only_types=[], read_only_args=[])")
    w("")

    # v5.1/v5.2 clean-room superblock helper (FA4 technique credit: hoisted warp-leader predicated
    # one-way mbarrier.arrive without ELECT/BSSY/BRA/BSYNC).
    w("@cute.jit")
    w("def _v5_mbar_arrive_pred(smem_addr: cutlass.Int32, lane_row: cutlass.Int32):")
    with w.block():
        w(
            "cute.arch.inline_ptx("
            "'{ .reg .b32 m; .reg .pred p; and.b32 m, {$r1}, 31; setp.eq.u32 p, m, 0; @p mbarrier.arrive.shared::cta.b64 _, [{$r0}]; }', "
            "read_only_args=[smem_addr, lane_row])"
        )
    w("")
    if IS_2CTA:
        w("@cute.jit")
        w("def _v5_mbar_arrive_cluster_pred(smem_addr: cutlass.Int32, lane_row: cutlass.Int32):")
        with w.block():
            w(
                "cute.arch.inline_ptx("
                "'{ .reg .b32 m, rem; .reg .pred p; and.b32 m, {$r1}, 31; setp.eq.u32 p, m, 0; "
                "mapa.shared::cluster.u32 rem, {$r0}, 0; @p mbarrier.arrive.shared::cluster.b64 _, [rem]; }', "
                "read_only_args=[smem_addr, lane_row])"
            )
        w("")
    # First-step (m_cur == -inf) row-max helper: identical 4-way _fmax3 reduction as _v5_row_max_rho
    # without the dead rho = ex2(-inf) MUFU.EX2 (-1 MUFU.EX2 -> 338 exact, 0 bit diffs).
    w("@cute.jit")
    w("def _v5_row_max_first(row_s: cute.Tensor, log2_scale: cutlass.Float32):")
    with w.block():
        w("F32 = cutlass.Float32")
        w("m0 = cute.arch.fmax(row_s[0], row_s[4])")
        w("m1 = cute.arch.fmax(row_s[1], row_s[5])")
        w("m2 = cute.arch.fmax(row_s[2], row_s[6])")
        w("m3 = cute.arch.fmax(row_s[3], row_s[7])")
        w(f"for c in cutlass.range_constexpr(8, {BS}, 8):")
        with w.block():
            w("m0 = _fmax3(m0, row_s[c + 0], row_s[c + 4])")
            w("m1 = _fmax3(m1, row_s[c + 1], row_s[c + 5])")
            w("m2 = _fmax3(m2, row_s[c + 2], row_s[c + 6])")
            w("m3 = _fmax3(m3, row_s[c + 3], row_s[c + 7])")
        w("tile_max = _fmax3(m0, m1, cute.arch.fmax(m2, m3))")
        w("has_valid = tile_max > -F32.inf")
        w("eff_max = tile_max if has_valid else F32(0.0)")
        if fused_fma:
            w("neg_m_scaled = _mul_rn(-eff_max, log2_scale)")
        else:
            w("neg_m_scaled = F32(0.0)")
        w("m_next = tile_max if has_valid else F32(-F32.inf)")
        w("return m_next, eff_max, neg_m_scaled, has_valid")
    w("")
    if USE_LD_RED:
        # SM103 hardware tcgen05.ld.red row-max helpers (skip 4-way 128-elem FMNMX tree on unmasked interior tiles)
        w("@cute.jit")
        w("def _v5_row_max_first_from_max(tile_max: cutlass.Float32, log2_scale: cutlass.Float32):")
        with w.block():
            w("F32 = cutlass.Float32")
            w("has_valid = tile_max > -F32.inf")
            w("eff_max = tile_max if has_valid else F32(0.0)")
            if fused_fma:
                w("neg_m_scaled = _mul_rn(-eff_max, log2_scale)")
            else:
                w("neg_m_scaled = F32(0.0)")
            w("m_next = tile_max if has_valid else F32(-F32.inf)")
            w("return m_next, eff_max, neg_m_scaled, has_valid")
        w("")
        w("@cute.jit")
        w("def _v5_row_max_rho_from_max(tile_max: cutlass.Float32, m_cur: cutlass.Float32, log2_scale: cutlass.Float32):")
        with w.block():
            w("F32 = cutlass.Float32")
            emit_softmax_max_rescale_body(w, order, scale_in_exp=scale_in_exp, fused_fma=fused_fma, return_neg_m_scaled=True)
        w("")

    # Single-elect-friendly tcgen05.mma inline PTX helpers (avoids per-K-block elect.sync overhead).
    # Tie qa to the loop-variant k_base (always non-zero since descriptor swizzle/stride high bits != 0)
    # so ptxas cannot LICM-hoist all 14x64-bit q_desc offsets out of the KV loop into the 56-reg MMA warp!
    _qk_ptx_lines = [
        "{ .reg .b64 qa, da, db; .reg .pred p0, p1, pz; setp.ne.s32 p0, 0, 0; setp.eq.s32 p1, 0, 0; "
        "setp.eq.u64 pz, {$r2}, 0; selp.b64 qa, {$r2}, {$r1}, pz;",
    ]
    for _kb_i in range(k_qk_blocks):
        _q_off = (_kb_i % 4) * 2 + (_kb_i // 4) * 1024
        _k_off = (_kb_i % 4) * 2 + (_kb_i // 4) * k_outer_desc_stride
        _p_reg = "p0" if _kb_i == 0 else "p1"
        _qk_ptx_lines.append(
            f"add.u64 da, qa, {_q_off}; add.u64 db, {{$r2}}, {_k_off}; "
            f"tcgen05.mma.{mma_cg}.kind::f16 [{{$r0}}], da, db, {{$r3}}, {_p_reg};"
        )
    _qk_ptx_lines.append("}")
    _qk_ptx_str = " ".join(_qk_ptx_lines)

    _pv_lo_ptx_lines = [
        "{ .reg .b32 ta; .reg .b64 db; .reg .pred p0, p1; setp.ne.s32 p0, {$r4}, 0; setp.eq.s32 p1, 0, 0;",
    ]
    for _kb_i in range(pv_split_k):
        _p_off = _kb_i * 8
        _v_off = _kb_i * v_k_desc_stride
        _p_reg = "p0" if _kb_i == 0 else "p1"
        _pv_lo_ptx_lines.append(
            f"add.u32 ta, {{$r1}}, {_p_off}; add.u64 db, {{$r2}}, {_v_off}; "
            f"tcgen05.mma.{mma_cg}.kind::f16 [{{$r0}}], [ta], db, {{$r3}}, {_p_reg};"
        )
    _pv_lo_ptx_lines.append("}")
    _pv_lo_ptx_str = " ".join(_pv_lo_ptx_lines)

    _pv_hi_ptx_lines = [
        "{ .reg .b32 ta; .reg .b64 db; .reg .pred p1; setp.eq.s32 p1, 0, 0;",
    ]
    for _kb_i in range(pv_split_k, k_pv_blocks):
        _p_off = _kb_i * 8
        _v_off = _kb_i * v_k_desc_stride
        _pv_hi_ptx_lines.append(
            f"add.u32 ta, {{$r1}}, {_p_off}; add.u64 db, {{$r2}}, {_v_off}; "
            f"tcgen05.mma.{mma_cg}.kind::f16 [{{$r0}}], [ta], db, {{$r3}}, p1;"
        )
    _pv_hi_ptx_lines.append("}")
    _pv_hi_ptx_str = " ".join(_pv_hi_ptx_lines)

    w("@cute.jit")
    w("def _v5_mma_qk_all(tmem_d: cutlass.Int32, desc_a: cutlass.Int64, desc_b: cutlass.Int64, idesc: cutlass.Uint32):")
    with w.block():
        w(f"cute.arch.inline_ptx({_qk_ptx_str!r}, read_only_args=[tmem_d, desc_a, desc_b, idesc])")
    w("")
    if SPLIT_QK:
        qk_mid = k_qk_blocks // 2
        _qk_lo_lines = [
            "{ .reg .b64 qa, da, db; .reg .pred p0, p1, pz; setp.ne.s32 p0, 0, 0; setp.eq.s32 p1, 0, 0; "
            "setp.eq.u64 pz, {$r2}, 0; selp.b64 qa, {$r2}, {$r1}, pz;",
        ]
        for _kb_i in range(qk_mid):
            _q_off = (_kb_i % 4) * 2 + (_kb_i // 4) * 1024
            _k_off = (_kb_i % 4) * 2 + (_kb_i // 4) * k_outer_desc_stride
            _p_reg = "p0" if _kb_i == 0 else "p1"
            _qk_lo_lines.append(
                f"add.u64 da, qa, {_q_off}; add.u64 db, {{$r2}}, {_k_off}; "
                f"tcgen05.mma.{mma_cg}.kind::f16 [{{$r0}}], da, db, {{$r3}}, {_p_reg};"
            )
        _qk_lo_lines.append("}")
        _qk_hi_lines = [
            "{ .reg .b64 qa, da, db; .reg .pred p1, pz; setp.eq.s32 p1, 0, 0; "
            "setp.eq.u64 pz, {$r2}, 0; selp.b64 qa, {$r2}, {$r1}, pz;",
        ]
        for _kb_i in range(qk_mid, k_qk_blocks):
            _q_off = (_kb_i % 4) * 2 + (_kb_i // 4) * 1024
            _k_off = (_kb_i % 4) * 2 + (_kb_i // 4) * k_outer_desc_stride
            _qk_hi_lines.append(
                f"add.u64 da, qa, {_q_off}; add.u64 db, {{$r2}}, {_k_off}; "
                f"tcgen05.mma.{mma_cg}.kind::f16 [{{$r0}}], da, db, {{$r3}}, p1;"
            )
        _qk_hi_lines.append("}")
        w("@cute.jit")
        w("def _v5_mma_qk_lo(tmem_d: cutlass.Int32, desc_a: cutlass.Int64, desc_b: cutlass.Int64, idesc: cutlass.Uint32):")
        with w.block():
            w(f"cute.arch.inline_ptx({' '.join(_qk_lo_lines)!r}, read_only_args=[tmem_d, desc_a, desc_b, idesc])")
        w("")
        w("@cute.jit")
        w("def _v5_mma_qk_hi(tmem_d: cutlass.Int32, desc_a: cutlass.Int64, desc_b: cutlass.Int64, idesc: cutlass.Uint32):")
        with w.block():
            w(f"cute.arch.inline_ptx({' '.join(_qk_hi_lines)!r}, read_only_args=[tmem_d, desc_a, desc_b, idesc])")
        w("")
    w("@cute.jit")
    w("def _v5_mma_pv_lo(tmem_d: cutlass.Int32, tmem_a: cutlass.Int32, desc_b: cutlass.Int64, idesc: cutlass.Uint32, acc0: cutlass.Int32):")
    with w.block():
        w(f"cute.arch.inline_ptx({_pv_lo_ptx_str!r}, read_only_args=[tmem_d, tmem_a, desc_b, idesc, acc0])")
    w("")
    w("@cute.jit")
    w("def _v5_mma_pv_hi(tmem_d: cutlass.Int32, tmem_a: cutlass.Int32, desc_b: cutlass.Int64, idesc: cutlass.Uint32):")
    with w.block():
        w(f"cute.arch.inline_ptx({_pv_hi_ptx_str!r}, read_only_args=[tmem_d, tmem_a, desc_b, idesc])")
    w("")

    from .ring_roles import RingCfg, make_ring_role_emitters
    _roles = make_ring_role_emitters(RingCfg(
        BM=BM, CTA_GROUP=CTA_GROUP, IS_2CTA=IS_2CTA, BM_CL=BM_CL, BS=BS, BD=BD,
        KV_STAGES=KV_STAGES, USE_CLC=USE_CLC, CLC_STAGES=CLC_STAGES,
        CLC_LATE_CLAIM=CLC_LATE_CLAIM, PACK_GQA_4D=PACK_GQA_4D, GQA_PACK=GQA_PACK,
        FAST_SOFTMAX=FAST_SOFTMAX, ATTN_LPT=ATTN_LPT, L2_GROUP=L2_GROUP,
        CAUSAL=CAUSAL, FIXED_SHIFT=FIXED_SHIFT, FIXED_SHIFT_VAL=FIXED_SHIFT_VAL,
        USE_LD_RED=USE_LD_RED, EX2_CHECKERBOARD=EX2_CHECKERBOARD,
        P_REL_COLS=P_REL_COLS, SPLIT_QK=SPLIT_QK,
        scale_in_exp=scale_in_exp, fused_fma=fused_fma,
        clc_st_sym=clc_st_sym, clc_resp_expr=clc_resp_expr,
        n_sm_chunks=n_sm_chunks, n_first_chunks=n_first_chunks,
        mbar_arrive_fn=mbar_arrive_fn, order=order,
        SOFTCAP=SOFTCAP, ALIBI=ALIBI, ALIBI_SCALE=ALIBI_SCALE, SINK_LOGIT=SINK_LOGIT, SCORE_MOD=SCORE_MOD,
        BATCHED_4D=BATCHED_4D, BLOCK_MASK=BLOCK_MASK, MASK_MOD=MASK_MOD, DOC_MASK=DOC_MASK,
        KEY_MASK=KEY_MASK, HEAD_BIAS=HEAD_BIAS, SCORE_BIAS=SCORE_BIAS,
    ))
    _emit_tile_decode_v5 = _roles["tile_decode"]
    _emit_unified_softmax_wgs_v5 = _roles["unified_softmax_wgs"]
    _emit_correction_wg_v5 = _roles["correction_wg"]
    _emit_mma_qk_v5 = _roles["mma_qk"]
    _emit_mma_pv_v5 = _roles["mma_pv"]

    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w("def kernel(")
        with w.block():
            w("tma_q: cute.CopyAtom, mQ: cute.Tensor,")
            w("tma_k: cute.CopyAtom, mK: cute.Tensor,")
            w("tma_v: cute.CopyAtom, mV: cute.Tensor,")
            w("tma_o: cute.CopyAtom, mO: cute.Tensor,")
            w("lse: cute.Tensor,")
            if BLOCK_MASK:
                w("kv_num_blocks: cute.Tensor,")
                w("kv_indices: cute.Tensor,")
            if DOC_MASK:
                w("doc_id: cute.Tensor,")
            if KEY_MASK:
                w("key_mask: cute.Tensor,")
            if HEAD_BIAS:
                w("head_bias: cute.Tensor,")
            if SCORE_BIAS:
                w("score_bias: cute.Tensor,")
            w("lay_q: cute.ComposedLayout,")
            w("lay_k: cute.ComposedLayout,")
            w("lay_v: cute.ComposedLayout,")
            w("lay_o: cute.ComposedLayout,")
            w("mma_qk: cute.TiledMma,")
            w("mma_pv: cute.TiledMma,")
            w("t_len: cutlass.Int32, tkv: cutlass.Int32,")
            w("h_q: cutlass.Int32, h_kv: cutlass.Int32,")
            w("q_offset: cutlass.Int32, window: cutlass.Int32,")
            w("scale: cutlass.Float32,")
            if BATCHED_4D:
                w("batch_size: cutlass.Int32,")
            if BLOCK_MASK:
                w("bm_b_stride: cutlass.Int32, bm_h_stride: cutlass.Int32, n_q_blocks: cutlass.Int32,")
            if SCORE_BIAS:
                w("sb_b_div: cutlass.Int32, sb_b_stride: cutlass.Int32, sb_h_stride: cutlass.Int32, sb_q_stride: cutlass.Int32,")
            if USE_CLC:
                w("tile_sched_params: TileGrid,")
        w("):")
        with w.block():
            w("F32 = cutlass.Float32")
            w(f"BF16 = {_qkv_cutlass}")
            w("I32 = cutlass.Int32")
            w("tidx, _, _ = cute.arch.thread_idx()")
            w("bidx, bidy, _ = cute.arch.block_idx()")
            w("warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())")
            if IS_2CTA:
                w("cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())")
                w("is_leader = (cta_rank == I32(0))")
            w("")
            w("if warp_idx == 14:")
            with w.block():
                w("cpasync.prefetch_descriptor(tma_q)")
                w("cpasync.prefetch_descriptor(tma_k)")
                w("cpasync.prefetch_descriptor(tma_v)")
            w("if warp_idx == 13:")
            with w.block():
                w("cpasync.prefetch_descriptor(tma_o)")
            w("")
            w("@cute.struct")
            w("class SharedStorage:")
            with w.block():
                w("q_bars: cute.struct.MemRange[cutlass.Int64, 4]")
                w("kv_bars: cute.struct.MemRange[cutlass.Int64, KV_STAGES * 2]")
                w("spo_bars: cute.struct.MemRange[cutlass.Int64, 4]")
                w("pls_bars: cute.struct.MemRange[cutlass.Int64, 2]")
                w("oad_bars: cute.struct.MemRange[cutlass.Int64, 2]")
                if FIXED_SHIFT:
                    w("ofree_bars: cute.struct.MemRange[cutlass.Int64, 2]")
                w("oepi_bars: cute.struct.MemRange[cutlass.Int64, 4]")
                w("stat_bars: cute.struct.MemRange[cutlass.Int64, 4]")
                if not FIXED_SHIFT:
                    w("sRho: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 256], 16]")
                w("sDfin: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 256], 16]")
                if USE_CLC:
                    if CLC_STAGES > 1:
                        w("clc_mbar: cute.struct.MemRange[cutlass.Int64, CLC_STAGES * 2]")
                        w("clc_resp: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, CLC_STAGES * 4], 16]")
                    else:
                        w("clc_mbar: cute.struct.MemRange[cutlass.Int64, 2]")
                        w("clc_resp: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]")
                if IS_2CTA:
                    w("tmem_dealloc_mbar: cute.struct.MemRange[cutlass.Int64, 1]")
                    w("tmem_buf: cute.struct.MemRange[cutlass.Int32, 1]")
                else:
                    w("tmem_buf: cutlass.Int32")
            w("")
            w("smem = utils.SmemAllocator()")
            w("storage = smem.allocate(SharedStorage)")
            # 1024B-aligned sQ[2] (64 KiB) + unified sKV[3] ring (96 KiB, K/V aliased) + full-width sO[2] (64 KiB)
            w("sQ = smem.allocate_tensor(BF16, lay_q.outer, 1024, swizzle=lay_q.inner)")
            w("kv_smem_ptr = smem.allocate(cute.size_in_bytes(BF16, lay_k.outer), 1024)")
            w("sK = cute.make_tensor(cute.recast_ptr(kv_smem_ptr, lay_k.inner, dtype=BF16), lay_k.outer)")
            w("sV = cute.make_tensor(cute.recast_ptr(kv_smem_ptr, lay_v.inner, dtype=BF16), lay_v.outer)")
            w("sO = smem.allocate_tensor(BF16, lay_o.outer, 1024, swizzle=lay_o.inner)")
            if not FIXED_SHIFT:
                w("sRho = cute.make_tensor(storage.sRho.data_ptr(), cute.make_layout((256,)))")
            w("sDfin = cute.make_tensor(storage.sDfin.data_ptr(), cute.make_layout((256,)))")
            w("")
            if IS_2CTA:
                w("cta_layout = cute.tiled_divide(cute.make_layout((2, 1, 1)), (mma_qk.thr_id.shape,))")
                w("tx_q = cute.size_in_bytes(BF16, cute.slice_(lay_q, (None, None, None, 0))) * 2")
                w("tx_kv = cute.size_in_bytes(BF16, cute.slice_(lay_k, (None, None, None, 0))) * 2")
            else:
                w("cta_layout = cute.make_layout((1, 1, 1, 1))")
                w("tx_q = cute.size_in_bytes(BF16, cute.slice_(lay_q, (None, None, None, 0)))")
                w("tx_kv = cute.size_in_bytes(BF16, cute.slice_(lay_k, (None, None, None, 0)))")
            spo_cons = (4 if FIXED_SHIFT else 8) * CTA_GROUP
            pls_init = 4 * CTA_GROUP
            w("q_pipe = pipeline.PipelineTmaUmma.create(barrier_storage=storage.q_bars.data_ptr(), num_stages=2, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread), consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1), tx_count=tx_q, cta_layout_vmnk=cta_layout, defer_sync=True)")
            w("kv_pipe = pipeline.PipelineTmaUmma.create(barrier_storage=storage.kv_bars.data_ptr(), num_stages=KV_STAGES, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread), consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1), tx_count=tx_kv, cta_layout_vmnk=cta_layout, defer_sync=True)")
            w(f"spo_pipe = pipeline.PipelineUmmaAsync.create(barrier_storage=storage.spo_bars.data_ptr(), num_stages=2, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread), consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {spo_cons}), cta_layout_vmnk=cta_layout, defer_sync=True)")
            w("stat_pipe = pipeline.PipelineAsync.create(barrier_storage=storage.stat_bars.data_ptr(), num_stages=2, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4), consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4), defer_sync=True)")
            w("oepi_pipe = pipeline.PipelineAsync.create(barrier_storage=storage.oepi_bars.data_ptr(), num_stages=2, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4), consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1), defer_sync=True)")
            w("if warp_idx == 0:")
            with w.block():
                w("with cute.arch.elect_one():")
                with w.block():
                    w(f"cute.arch.mbarrier_init(storage.pls_bars.data_ptr(), I32({pls_init}))")
                    w(f"cute.arch.mbarrier_init(storage.pls_bars.data_ptr() + I32(1), I32({pls_init}))")
                    w("cute.arch.mbarrier_init(storage.oad_bars.data_ptr(), I32(1))")
                    w("cute.arch.mbarrier_init(storage.oad_bars.data_ptr() + I32(1), I32(1))")
                    if FIXED_SHIFT:
                        w(f"cute.arch.mbarrier_init(storage.ofree_bars.data_ptr(), I32({pls_init}))")
                        w(f"cute.arch.mbarrier_init(storage.ofree_bars.data_ptr() + I32(1), I32({pls_init}))")
            if USE_CLC:
                clc_cons_cnt = ACTIVE_WARPS * CTA_GROUP
                w(f"clc_pipe = pipeline.PipelineClcFetchAsync.create(num_stages={clc_st_sym}, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread), consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {clc_cons_cnt}), tx_count=16, barrier_storage=storage.clc_mbar.data_ptr(), cta_layout_vmnk=cta_layout, defer_sync=True)")
                if CLC_STAGES > 1:
                    w("clc_resp_ptr = cute.recast_ptr(storage.clc_resp.data_ptr(), dtype=cutlass.Int128)")
                else:
                    w("clc_resp_ptr = storage.clc_resp.data_ptr()")
                w("tile_sched = TileScheduler.create(tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim(), clc_resp_ptr)")
            if IS_2CTA:
                w("tmem_bar = pipeline.NamedBarrier(barrier_id=TMEM_BAR_ID, num_threads=TMEM_BAR_THREADS)")
                w("tmem = utils.TmemAllocator(storage.tmem_buf.data_ptr(), barrier_for_retrieve=tmem_bar, allocator_warp_id=12, is_two_cta=True, two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.data_ptr())")
                w("cute.arch.mbarrier_init_fence()")
                w("cute.arch.cluster_arrive_relaxed()")
                w("cute.arch.cluster_wait()")
                w("")
                w("tmem.allocate(TMEM_COLS)")
                w("tmem.relinquish_alloc_permit()")
                w("if warp_idx < I32(15):")
                with w.block():
                    w("tmem.wait_for_alloc()")
                w("cute.arch.barrier()")
                w("tmem_ptr = tmem.retrieve_ptr(F32)")
                w("")
                w("thr_mma_qk = mma_qk.get_slice(cta_rank)")
                w("thr_mma_pv = mma_pv.get_slice(cta_rank)")
                w("acc_s_shape = mma_qk.partition_shape_C((BM_CL, BS))")
                w("tStS_fake = mma_qk.make_fragment_C(acc_s_shape)")
                w("tStS0 = cute.make_tensor(tmem_ptr + S0_TMEM_COL, tStS_fake.layout)")
                w("acc_o_shape = mma_pv.partition_shape_C((BM_CL, BD))")
                w("tOtO_fake = mma_pv.make_fragment_C(acc_o_shape)")
                w("tOtO0 = cute.make_tensor(tmem_ptr + O0_TMEM_COL, tOtO_fake.layout)")
                w("tOtO1 = cute.make_tensor(tmem_ptr + O1_TMEM_COL, tOtO_fake.layout)")
            else:
                w("cute.arch.mbarrier_init_fence()")
                w("cute.arch.barrier()")
                w("if warp_idx == 15:")
                with w.block():
                    w("cute.arch.setmaxregister_decrease(REGS_OTHER)")
                    w("_v5_warp_exit()")
                w("")
                w("bar_active = pipeline.NamedBarrier(barrier_id=10, num_threads=480)")
                w("tmem_bar = pipeline.NamedBarrier(barrier_id=TMEM_BAR_ID, num_threads=TMEM_BAR_THREADS)")
                w("tmem = utils.TmemAllocator(storage.tmem_buf, barrier_for_retrieve=tmem_bar, allocator_warp_id=12)")
                w("tmem.allocate(TMEM_COLS)")
                w("tmem.relinquish_alloc_permit()")
                w("tmem.wait_for_alloc()")
                w("bar_active.arrive_and_wait()")
                w("tmem_ptr = tmem.retrieve_ptr(F32)")
                w("")
                w("thr_mma_qk = mma_qk.get_slice(0)")
                w("thr_mma_pv = mma_pv.get_slice(0)")
                w("acc_s_shape = mma_qk.partition_shape_C((BM, BS))")
                w("tStS_fake = mma_qk.make_fragment_C(acc_s_shape)")
                w("tStS0 = cute.make_tensor(tmem_ptr + S0_TMEM_COL, tStS_fake.layout)")
                w("acc_o_shape = mma_pv.partition_shape_C((BM, BD))")
                w("tOtO_fake = mma_pv.make_fragment_C(acc_o_shape)")
                w("tOtO0 = cute.make_tensor(tmem_ptr + O0_TMEM_COL, tOtO_fake.layout)")
                w("tOtO1 = cute.make_tensor(tmem_ptr + O1_TMEM_COL, tOtO_fake.layout)")
            w("")
            if USE_PDL:
                w("cute.arch.griddepcontrol_wait()")
                w("")

            # ---- Warpgroup 3 (warps 12..15, 56 regs): w12 MMA, w13 Epilogue TMA S2G, w14 TMA Load + CLC, w15 pad
            w("if warp_idx >= 12:")
            with w.block():
                w("cute.arch.setmaxregister_decrease(REGS_OTHER)")
                if PACK_GQA_4D:
                    w("n_q_cta = cute.arch.make_warp_uniform((t_len + I32(TOK_CTA - 1)) // I32(TOK_CTA))")
                    w("grid_h = cute.arch.make_warp_uniform(h_kv)")
                elif IS_2CTA:
                    w("n_q_cta = cute.arch.make_warp_uniform((t_len + I32(511)) // I32(512))")
                    w("grid_h = cute.arch.make_warp_uniform(batch_size * h_q)" if BATCHED_4D else "grid_h = cute.arch.make_warp_uniform(h_q)")
                else:
                    w("n_q_cta = cute.arch.make_warp_uniform((t_len + I32(255)) // I32(256))")
                    w("grid_h = cute.arch.make_warp_uniform(batch_size * h_q)" if BATCHED_4D else "grid_h = cute.arch.make_warp_uniform(h_q)")

                # ---- Warp 14: Fused TMA Load (Q/K/V) + CLC Scheduler
                w("if warp_idx == 14:")
                with w.block():
                    q_tile_m = "BM_CL" if IS_2CTA else "BM"
                    w(f"gQ_all = cute.local_tile(mQ, ({q_tile_m}, BD), (None, None, None))")
                    w("tCgQ = thr_mma_qk.partition_A(gQ_all)")
                    w("tQs, tQg_all = cpasync.tma_partition(tma_q, I32(0), cute.make_layout(1), cute.group_modes(sQ, 0, 3), cute.group_modes(tCgQ, 0, 3))")
                    w("gK_all = cute.local_tile(mK, (BS, BD), (None, None, None))")
                    w("gV_all = cute.local_tile(mV, (BD, BS), (None, None, None))")
                    w("tCgK = thr_mma_qk.partition_B(gK_all)")
                    w("tCgV = thr_mma_pv.partition_B(gV_all)")
                    w("tKs, tKg_all = cpasync.tma_partition(tma_k, I32(0), cute.make_layout(1), cute.group_modes(sK, 0, 3), cute.group_modes(tCgK, 0, 3))")
                    w("tVs, tVg_all = cpasync.tma_partition(tma_v, I32(0), cute.make_layout(1), cute.group_modes(sV, 0, 3), cute.group_modes(tCgV, 0, 3))")
                    w("q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)")
                    w("kv_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, KV_STAGES)")
                    if USE_CLC:
                        w(f"clc_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, {clc_st_sym})")
                        w(f"clc_self = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, {clc_st_sym})")
                        w("work_tile = tile_sched.first_tile()")
                        w("while work_tile.valid:")
                    else:
                        w("for _tile_once in cutlass.range_constexpr(1):")
                    with w.block():
                        _emit_tile_decode_v5(w)
                        if USE_CLC and not CLC_LATE_CLAIM:
                            if IS_2CTA:
                                w("if is_leader:")
                                with w.block():
                                    w("clc_pipe.producer_acquire(clc_prod)")
                                    w("mbar_clc = clc_pipe.producer_get_barrier(clc_prod)")
                                    if CLC_STAGES > 1:
                                        w("tile_sched.request_next_at(mbar_clc, clc_resp_ptr + clc_prod.index)")
                                    else:
                                        w("tile_sched.request_next(mbar_clc)")
                            else:
                                w("clc_pipe.producer_acquire(clc_prod)")
                                w("mbar_clc = clc_pipe.producer_get_barrier(clc_prod)")
                                if CLC_STAGES > 1:
                                    w("tile_sched.request_next_at(mbar_clc, clc_resp_ptr + clc_prod.index)")
                                else:
                                    w("tile_sched.request_next(mbar_clc)")
                        w("if n_it > I32(0):")
                        with w.block():
                            if BLOCK_MASK:
                                w("kb0_tma = cute.arch.make_warp_uniform(kv_indices[bm_row, I32(0)] & I32(0x7FFFFFFF))")
                                kb0_expr = "kb0_tma"
                            else:
                                kb0_expr = "(kb_end - I32(1))" if FAST_SOFTMAX else "kb_start"
                            w("q_pipe.producer_acquire(q_prod)")
                            w("cute.copy(tma_q, tQg_all[(None, q0_tile, 0, h)], tQs[(None, 0)], tma_bar_ptr=q_pipe.producer_get_barrier(q_prod))")
                            w("q_pipe.producer_commit(q_prod)")
                            w("q_prod.advance()")
                            w("kv_pipe.producer_acquire(kv_prod)")
                            w(f"cute.copy(tma_k, tKg_all[(None, {kb0_expr}, 0, kv_h)], tKs[(None, kv_prod.index)], tma_bar_ptr=kv_pipe.producer_get_barrier(kv_prod))")
                            w("kv_pipe.producer_commit(kv_prod)")
                            w("kv_prod.advance()")
                            w("q_pipe.producer_acquire(q_prod)")
                            w("cute.copy(tma_q, tQg_all[(None, q1_tile, 0, h)], tQs[(None, 1)], tma_bar_ptr=q_pipe.producer_get_barrier(q_prod))")
                            w("q_pipe.producer_commit(q_prod)")
                            w("q_prod.advance()")
                            w("kv_pipe.producer_acquire(kv_prod)")
                            w(f"cute.copy(tma_v, tVg_all[(None, 0, {kb0_expr}, kv_h)], tVs[(None, kv_prod.index)], tma_bar_ptr=kv_pipe.producer_get_barrier(kv_prod))")
                            w("kv_pipe.producer_commit(kv_prod)")
                            w("kv_prod.advance()")
                            w("for step in range(1, n_it, 1, unroll=1):")
                            with w.block():
                                if BLOCK_MASK:
                                    w("kb = cute.arch.make_warp_uniform(kv_indices[bm_row, step] & I32(0x7FFFFFFF))")
                                elif FAST_SOFTMAX:
                                    w("kb = kb_end - I32(1) - step")
                                else:
                                    w("kb = kb_start + step")
                                w("kv_pipe.producer_acquire(kv_prod)")
                                w("cute.copy(tma_k, tKg_all[(None, kb, 0, kv_h)], tKs[(None, kv_prod.index)], tma_bar_ptr=kv_pipe.producer_get_barrier(kv_prod))")
                                w("kv_pipe.producer_commit(kv_prod)")
                                w("kv_prod.advance()")
                                w("kv_pipe.producer_acquire(kv_prod)")
                                w("cute.copy(tma_v, tVg_all[(None, 0, kb, kv_h)], tVs[(None, kv_prod.index)], tma_bar_ptr=kv_pipe.producer_get_barrier(kv_prod))")
                                w("kv_pipe.producer_commit(kv_prod)")
                                w("kv_prod.advance()")
                        if USE_CLC and CLC_LATE_CLAIM:
                            # Late-claim CLC: prefetch next work tile AFTER issuing current tile K/V TMA loads!
                            if IS_2CTA:
                                w("if is_leader:")
                                with w.block():
                                    w("clc_pipe.producer_acquire(clc_prod)")
                                    w("mbar_clc = clc_pipe.producer_get_barrier(clc_prod)")
                                    if CLC_STAGES > 1:
                                        w("tile_sched.request_next_at(mbar_clc, clc_resp_ptr + clc_prod.index)")
                                    else:
                                        w("tile_sched.request_next(mbar_clc)")
                            else:
                                w("clc_pipe.producer_acquire(clc_prod)")
                                w("mbar_clc = clc_pipe.producer_get_barrier(clc_prod)")
                                if CLC_STAGES > 1:
                                    w("tile_sched.request_next_at(mbar_clc, clc_resp_ptr + clc_prod.index)")
                                else:
                                    w("tile_sched.request_next(mbar_clc)")
                        if USE_CLC:
                            w("clc_pipe.consumer_wait(clc_self)")
                            if CLC_STAGES > 1:
                                w("work_tile = tile_sched.tile_from_response(clc_resp_ptr + clc_self.index)")
                            else:
                                w("work_tile = tile_sched.tile_from_response(clc_resp_ptr)")
                            w("cute.arch.sync_warp()")
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w("clc_pipe.consumer_release(clc_self)")
                            w("clc_prod.advance()")
                            w("clc_self.advance()")
                    if USE_CLC:
                        if IS_2CTA:
                            w("if is_leader:")
                            with w.block():
                                w("clc_pipe.producer_tail(clc_prod)")
                        else:
                            w("clc_pipe.producer_tail(clc_prod)")
                    w("q_pipe.producer_tail(q_prod)")
                    w("kv_pipe.producer_tail(kv_prod)")

                # ---- Warp 13: Dedicated Epilogue TMA S2G Warp (full-width 128xBD sO[2], 2 stores/tile!)
                w("elif warp_idx == 13:")
                with w.block():
                    w("gO_all = cute.local_tile(mO, (BM, BD), (None, None, None))")
                    w("bSG_sO, bSG_gO = cpasync.tma_partition(tma_o, I32(0), cute.make_layout(1), cute.group_modes(sO, 0, 2), cute.group_modes(gO_all, 0, 2))")
                    w("oepi_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)")
                    if USE_CLC:
                        w(f"clc_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, {clc_st_sym})")
                        w("work_tile = tile_sched.first_tile()")
                        w("while work_tile.valid:")
                    else:
                        w("for _tile_once in cutlass.range_constexpr(1):")
                    with w.block():
                        _emit_tile_decode_v5(w)
                        w("if is_in_bounds:")
                        with w.block():
                            w("for q_half in cutlass.range_constexpr(2):")
                            with w.block():
                                w("oepi_pipe.consumer_wait(oepi_cons)")
                                w("with cute.arch.elect_one():")
                                with w.block():
                                    o_tile_expr = "(q0_tile + I32(q_half)) * I32(2) + cta_rank" if IS_2CTA else "q0_tile + I32(q_half)"
                                    w(f"cute.copy(tma_o, bSG_sO[(None, oepi_cons.index)], bSG_gO[(None, {o_tile_expr}, 0, h)])")
                                    w("cute.arch.cp_async_bulk_commit_group()")
                                    w("cute.arch.cp_async_bulk_wait_group(1, read=True)")
                                    w("oepi_pipe.consumer_release(oepi_cons)")
                                w("oepi_cons.advance()")
                        if USE_CLC:
                            w("clc_pipe.consumer_wait(clc_cons)")
                            w(f"work_tile = tile_sched.tile_from_response({clc_resp_expr})")
                            w("cute.arch.sync_warp()")
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w("clc_pipe.consumer_release(clc_cons)")
                            w("clc_cons.advance()")
                    w("with cute.arch.elect_one():")
                    with w.block():
                        w("cute.arch.cp_async_bulk_wait_group(0, read=True)")

                # ---- Warp 12: MMA Warp (precomputed descriptors + single elect.sync per GEMM + p_lastsplit)
                if IS_2CTA:
                    w("elif warp_idx == 12 and is_leader:")
                else:
                    w("elif warp_idx == 12:")
                with w.block():
                    if IS_2CTA:
                        w("tSrQ = mma_qk.make_fragment_A(sQ)")
                        w("tSrK = mma_qk.make_fragment_B(sK)")
                        w("tOrV = mma_pv.make_fragment_B(sV)")
                    else:
                        w("tSrQ = thr_mma_qk.make_fragment_A(sQ)")
                        w("tSrK = thr_mma_qk.make_fragment_B(sK)")
                        w("tOrV = thr_mma_pv.make_fragment_B(sV)")
                    # Precompute 3 base 64-bit SMEM descriptors ONCE (6 regs total; flip sQ0<->sQ1 via +Q_DESC_STRIDE)
                    w("q0_desc_base = tcgen05.smem_descriptor_to_int(tSrQ[None, None, 0, 0].iterator)")
                    w("k0_desc_base = tcgen05.smem_descriptor_to_int(tSrK[None, None, 0, 0].iterator)")
                    w("v0_desc_base = tcgen05.smem_descriptor_to_int(tOrV[None, None, 0, 0].iterator)")
                    w("tmem_addr = cute.arch.make_warp_uniform(I32(tmem_ptr.toint()))")
                    w("q_phase = I32(0)")
                    w("kv_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, KV_STAGES)")
                    w("spo_phase = I32(0)")
                    w("pls0_mbar_ptr = storage.pls_bars.data_ptr()")
                    w("pls1_mbar_ptr = storage.pls_bars.data_ptr() + I32(1)")
                    w("pls0_phase = I32(0)")
                    w("pls1_phase = I32(0)")
                    w("oad0_mbar_ptr = storage.oad_bars.data_ptr()")
                    w("oad1_mbar_ptr = storage.oad_bars.data_ptr() + I32(1)")
                    if FIXED_SHIFT:
                        w("ofree0_mbar_ptr = storage.ofree_bars.data_ptr()")
                        w("ofree1_mbar_ptr = storage.ofree_bars.data_ptr() + I32(1)")
                        w("ofree_phase = I32(0)")
                    if USE_CLC:
                        w(f"clc_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, {clc_st_sym})")
                        w("work_tile = tile_sched.first_tile()")
                        w("while work_tile.valid:")
                    else:
                        w("for _tile_once in cutlass.range_constexpr(1):")
                    with w.block():
                        _emit_tile_decode_v5(w)
                        w("if n_it > I32(0):")
                        with w.block():
                            # Prologue: Q0 @ K[0] -> tS0, Q1 @ K[0] -> tS1 (tS0/tS1 already empty after prev tile PV!)
                            if FIXED_SHIFT:
                                w("cute.arch.mbarrier_wait(ofree0_mbar_ptr, ofree_phase)")
                            w("q_pipe.consumer_wait(pipeline.PipelineState(2, I32(0), I32(0), q_phase))")
                            w("kv_pipe.consumer_wait(kv_cons)")
                            w("k_d_pro = k0_desc_base + cutlass.Int64(kv_cons.index) * cutlass.Int64(KV_DESC_STRIDE)")
                            _emit_mma_qk_v5(w, "tmem_addr + I32(S0_TMEM_COL)", "q0_desc_base", "k_d_pro")
                            w("spo_pipe.producer_commit(pipeline.PipelineState(2, I32(0), I32(0), I32(0)))")
                            if FIXED_SHIFT:
                                w("cute.arch.mbarrier_wait(ofree1_mbar_ptr, ofree_phase)")
                                w("ofree_phase = ofree_phase ^ I32(1)")
                            w("q_pipe.consumer_wait(pipeline.PipelineState(2, I32(0), I32(1), q_phase))")
                            _emit_mma_qk_v5(w, "tmem_addr + I32(S1_TMEM_COL)", "q0_desc_base + cutlass.Int64(Q_DESC_STRIDE)", "k_d_pro")
                            w("spo_pipe.producer_commit(pipeline.PipelineState(2, I32(0), I32(1), I32(0)))")
                            w("kv_pipe.consumer_release(kv_cons)")
                            w("kv_cons.advance()")
                            # Peeled steady ping-pong loop: steps 0 .. n_it - 2 (ZERO tile-end branches in hot K-loop!)
                            w("for step in range(0, n_it - I32(1), 1, unroll=1):")
                            with w.block():
                                w("acc0_flag = I32(1) if step > I32(0) else I32(0)")
                                w("kv_pipe.consumer_wait(kv_cons)")
                                w("v_rel_st = kv_cons.clone()")
                                w("v_d_cur = v0_desc_base + cutlass.Int64(v_rel_st.index) * cutlass.Int64(KV_DESC_STRIDE)")
                                w("spo_pipe.producer_acquire(pipeline.PipelineState(2, I32(0), I32(0), spo_phase))")
                                _emit_mma_pv_v5(w, "tmem_addr + I32(O0_TMEM_COL)", "tmem_addr + I32(P0_TMEM_COL)", "v_d_cur", 0, "acc0_flag")
                                w("kv_cons.advance()")
                                w("kv_pipe.consumer_wait(kv_cons)")
                                w("k_d_nxt = k0_desc_base + cutlass.Int64(kv_cons.index) * cutlass.Int64(KV_DESC_STRIDE)")
                                if SPLIT_QK:
                                    # Split QK0(step+1) around PV1_lo so PV1_lo launches earlier and QK0_hi hides pls1 wait!
                                    w("with cute.arch.elect_one():")
                                    with w.block():
                                        w("_v5_mma_qk_lo(tmem_addr + I32(S0_TMEM_COL), q0_desc_base, k_d_nxt, cutlass.Uint32(IDESC_QK))")
                                    w("spo_pipe.producer_acquire(pipeline.PipelineState(2, I32(0), I32(1), spo_phase))")
                                    w("with cute.arch.elect_one():")
                                    with w.block():
                                        w("_v5_mma_pv_lo(tmem_addr + I32(O1_TMEM_COL), tmem_addr + I32(P1_TMEM_COL), v_d_cur, cutlass.Uint32(IDESC_PV), acc0_flag)")
                                        w("_v5_mma_qk_hi(tmem_addr + I32(S0_TMEM_COL), q0_desc_base, k_d_nxt, cutlass.Uint32(IDESC_QK))")
                                    w("spo_pipe.producer_commit(pipeline.PipelineState(2, I32(0), I32(0), I32(0)))")
                                    w("cute.arch.mbarrier_wait(pls1_mbar_ptr, pls1_phase)")
                                    w("pls1_phase = pls1_phase ^ I32(1)")
                                    w("with cute.arch.elect_one():")
                                    with w.block():
                                        w("_v5_mma_pv_hi(tmem_addr + I32(O1_TMEM_COL), tmem_addr + I32(P1_TMEM_COL), v_d_cur, cutlass.Uint32(IDESC_PV))")
                                else:
                                    _emit_mma_qk_v5(w, "tmem_addr + I32(S0_TMEM_COL)", "q0_desc_base", "k_d_nxt")
                                    w("spo_pipe.producer_commit(pipeline.PipelineState(2, I32(0), I32(0), I32(0)))")
                                    w("spo_pipe.producer_acquire(pipeline.PipelineState(2, I32(0), I32(1), spo_phase))")
                                    _emit_mma_pv_v5(w, "tmem_addr + I32(O1_TMEM_COL)", "tmem_addr + I32(P1_TMEM_COL)", "v_d_cur", 1, "acc0_flag")
                                w("kv_pipe.consumer_release(v_rel_st)")
                                _emit_mma_qk_v5(w, "tmem_addr + I32(S1_TMEM_COL)", "q0_desc_base + cutlass.Int64(Q_DESC_STRIDE)", "k_d_nxt")
                                w("spo_pipe.producer_commit(pipeline.PipelineState(2, I32(0), I32(1), I32(0)))")
                                w("spo_phase = spo_phase ^ I32(1)")
                                w("kv_pipe.consumer_release(kv_cons)")
                                w("kv_cons.advance()")
                            # All QK GEMMs for this tile are issued -> release sQ0/sQ1 immediately before final PV!
                            w("q_pipe.consumer_release(pipeline.PipelineState(2, I32(0), I32(0), q_phase))")
                            w("q_pipe.consumer_release(pipeline.PipelineState(2, I32(0), I32(1), q_phase))")
                            w("q_phase = q_phase ^ I32(1)")
                            # Peeled tile epilogue: PV0(last) + oad0 commit, PV1(last) + oad1 commit, release V(last)
                            w("acc0_last = I32(1) if n_it > I32(1) else I32(0)")
                            w("kv_pipe.consumer_wait(kv_cons)")
                            w("v_d_last = v0_desc_base + cutlass.Int64(kv_cons.index) * cutlass.Int64(KV_DESC_STRIDE)")
                            w("spo_pipe.producer_acquire(pipeline.PipelineState(2, I32(0), I32(0), spo_phase))")
                            _emit_mma_pv_v5(w, "tmem_addr + I32(O0_TMEM_COL)", "tmem_addr + I32(P0_TMEM_COL)", "v_d_last", 0, "acc0_last")
                            w("with cute.arch.elect_one():")
                            with w.block():
                                if IS_2CTA:
                                    w("tcgen05.commit(oad0_mbar_ptr, mask=cutlass.Uint16(0x3), cta_group=tcgen05.CtaGroup.TWO)")
                                else:
                                    w("tcgen05.commit(oad0_mbar_ptr)")
                            w("spo_pipe.producer_acquire(pipeline.PipelineState(2, I32(0), I32(1), spo_phase))")
                            _emit_mma_pv_v5(w, "tmem_addr + I32(O1_TMEM_COL)", "tmem_addr + I32(P1_TMEM_COL)", "v_d_last", 1, "acc0_last")
                            w("with cute.arch.elect_one():")
                            with w.block():
                                if IS_2CTA:
                                    w("tcgen05.commit(oad1_mbar_ptr, mask=cutlass.Uint16(0x3), cta_group=tcgen05.CtaGroup.TWO)")
                                else:
                                    w("tcgen05.commit(oad1_mbar_ptr)")
                            w("spo_phase = spo_phase ^ I32(1)")
                            w("kv_pipe.consumer_release(kv_cons)")
                            w("kv_cons.advance()")
                        if USE_CLC:
                            w("clc_pipe.consumer_wait(clc_cons)")
                            w(f"work_tile = tile_sched.tile_from_response({clc_resp_expr})")
                            w("cute.arch.sync_warp()")
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w("clc_pipe.consumer_release(clc_cons)")
                            w("clc_cons.advance()")
                if IS_2CTA:
                    w("elif warp_idx == 12:")
                    with w.block():
                        if USE_CLC:
                            w(f"clc_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, {clc_st_sym})")
                            w("work_tile = tile_sched.first_tile()")
                            w("while work_tile.valid:")
                            with w.block():
                                w("clc_pipe.consumer_wait(clc_cons)")
                                w(f"work_tile = tile_sched.tile_from_response({clc_resp_expr})")
                                w("cute.arch.sync_warp()")
                                w("with cute.arch.elect_one():")
                                with w.block():
                                    w("clc_pipe.consumer_release(clc_cons)")
                                w("clc_cons.advance()")
                        else:
                            w("pass")
                    if USE_CLC:
                        w("elif warp_idx == 15:")
                        with w.block():
                            w(f"clc_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, {clc_st_sym})")
                            w("work_tile = tile_sched.first_tile()")
                            w("while work_tile.valid:")
                            with w.block():
                                w("clc_pipe.consumer_wait(clc_cons)")
                                w(f"work_tile = tile_sched.tile_from_response({clc_resp_expr})")
                                w("cute.arch.sync_warp()")
                                w("with cute.arch.elect_one():")
                                with w.block():
                                    w("clc_pipe.consumer_release(clc_cons)")
                                w("clc_cons.advance()")
                    w("cute.arch.barrier()")
                else:
                    w("bar_active.arrive_and_wait()")
                w("if warp_idx == 12:")
                with w.block():
                    w("tmem.free(tmem_ptr)")
            w("elif warp_idx >= 8:")
            with w.block():
                w("cute.arch.setmaxregister_decrease(REGS_CORR)")
                if PACK_GQA_4D:
                    w("n_q_cta = cute.arch.make_warp_uniform((t_len + I32(TOK_CTA - 1)) // I32(TOK_CTA))")
                    w("grid_h = cute.arch.make_warp_uniform(h_kv)")
                elif IS_2CTA:
                    w("n_q_cta = cute.arch.make_warp_uniform((t_len + I32(511)) // I32(512))")
                    w("grid_h = cute.arch.make_warp_uniform(batch_size * h_q)" if BATCHED_4D else "grid_h = cute.arch.make_warp_uniform(h_q)")
                else:
                    w("n_q_cta = cute.arch.make_warp_uniform((t_len + I32(255)) // I32(256))")
                    w("grid_h = cute.arch.make_warp_uniform(batch_size * h_q)" if BATCHED_4D else "grid_h = cute.arch.make_warp_uniform(h_q)")
                _emit_correction_wg_v5(w)
                if IS_2CTA:
                    w("cute.arch.barrier()")
                else:
                    w("bar_active.arrive_and_wait()")
            w("else:")
            with w.block():
                w("cute.arch.setmaxregister_increase(REGS_SOFTMAX)")
                if PACK_GQA_4D:
                    w("n_q_cta = cute.arch.make_warp_uniform((t_len + I32(TOK_CTA - 1)) // I32(TOK_CTA))")
                    w("grid_h = cute.arch.make_warp_uniform(h_kv)")
                elif IS_2CTA:
                    w("n_q_cta = cute.arch.make_warp_uniform((t_len + I32(511)) // I32(512))")
                    w("grid_h = cute.arch.make_warp_uniform(batch_size * h_q)" if BATCHED_4D else "grid_h = cute.arch.make_warp_uniform(h_q)")
                else:
                    w("n_q_cta = cute.arch.make_warp_uniform((t_len + I32(255)) // I32(256))")
                    w("grid_h = cute.arch.make_warp_uniform(batch_size * h_q)" if BATCHED_4D else "grid_h = cute.arch.make_warp_uniform(h_q)")
                _emit_unified_softmax_wgs_v5(w)
                if IS_2CTA:
                    w("cute.arch.barrier()")
                else:
                    w("bar_active.arrive_and_wait()")
            if IS_2CTA:
                w("cute.arch.cluster_arrive_relaxed()")
                w("cute.arch.cluster_wait()")
            if USE_PDL:
                w("cute.arch.cp_async_bulk_wait_group(0, read=False)")
                w("cute.arch.griddepcontrol_launch_dependents()")
        w("")
        w("@cute.jit")
        w(f"def host({params_str}, stream: cuda.CUstream):")
        with w.block():
            w("I32 = cutlass.Int32")
            cg_sym = "tcgen05.CtaGroup.TWO" if IS_2CTA else "tcgen05.CtaGroup.ONE"
            bm_mma = "BM_CL" if IS_2CTA else "BM"
            w("mma_qk = sm100_utils.make_trivial_tiled_mma(")
            w(f"    {_qkv_cutlass}, {_qkv_cutlass},")
            w("    cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,")
            w(f"    cutlass.Float32, {cg_sym}, ({bm_mma}, BS),")
            w(")")
            w("mma_pv = sm100_utils.make_trivial_tiled_mma(")
            w(f"    {_qkv_cutlass}, {_qkv_cutlass},")
            w("    cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.MN,")
            w(f"    cutlass.Float32, {cg_sym}, ({bm_mma}, BD),")
            w("    a_source=tcgen05.OperandSource.TMEM,")
            w(")")
            if IS_2CTA:
                w("cta_layout_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (mma_qk.thr_id.shape,))")
            w(f"sQ_layout = sm100_utils.make_smem_layout_a(mma_qk, ({bm_mma}, BS, BD), {_qkv_cutlass}, 2)")
            w(f"sK_layout = sm100_utils.make_smem_layout_b(mma_qk, ({bm_mma}, BS, BD), {_qkv_cutlass}, KV_STAGES)")
            w(f"sV_layout = sm100_utils.make_smem_layout_b(mma_pv, ({bm_mma}, BD, BS), {_qkv_cutlass}, KV_STAGES)")
            w(f"sO_layout = sm100_utils.make_smem_layout_epi({_qkv_cutlass}, utils.LayoutEnum.ROW_MAJOR, (BM, BD), 2)")
            _sm = _slot_map(g, plan)
            q_n, k_n, v_n, o_n, lse_n = _sm.get("q", "q"), _sm.get("k", "k"), _sm.get("v", "v"), _sm.get("o", "o"), _sm.get("lse", "lse")
            qo_n, win_n, sc_n = _sm.get("q_offset", "q_offset"), _sm.get("window", "window"), _sm.get("scale", "scale")
            q_it = f"cute.recast_ptr({q_n}.iterator, dtype=cutlass.Float16)" if IS_F16 else f"{q_n}.iterator"
            k_it = f"cute.recast_ptr({k_n}.iterator, dtype=cutlass.Float16)" if IS_F16 else f"{k_n}.iterator"
            v_it = f"cute.recast_ptr({v_n}.iterator, dtype=cutlass.Float16)" if IS_F16 else f"{v_n}.iterator"
            o_it = f"cute.recast_ptr({o_n}.iterator, dtype=cutlass.Float16)" if IS_F16 else f"{o_n}.iterator"
            if BATCHED_4D:
                w("q_h_stride = cute.assume(t_len * I32(BD), divby=8)")
                w("kv_h_stride = cute.assume(tkv * I32(BD), divby=8)")
                w(f"mK_3d = cute.make_tensor({k_it}, cute.make_layout((tkv, BD, batch_size * h_kv), stride=(BD, 1, kv_h_stride)))")
                w(f"mV_3d = cute.make_tensor({v_it}, cute.make_layout((BD, tkv, batch_size * h_kv), stride=(1, BD, kv_h_stride)))")
                if not IS_2CTA:
                    w("cl_1 = cute.make_layout((1, 1, 1))")
                w(f"mQ_t = cute.make_tensor({q_it}, cute.make_layout((t_len, BD, batch_size * h_q), stride=(BD, 1, q_h_stride)))")
                w(f"mO_t = cute.make_tensor({o_it}, cute.make_layout((t_len, BD, batch_size * h_q), stride=(BD, 1, q_h_stride)))")
                w("n_q_cta = (t_len + I32(511)) // I32(512)" if IS_2CTA else "n_q_cta = (t_len + I32(255)) // I32(256)")
                w("grid_h = batch_size * h_q")
            else:
                w(f"q_s0 = cute.assume({q_n}.stride[0], divby=8)")
                w(f"k_s0 = cute.assume({k_n}.stride[0], divby=8)")
                w(f"v_s0 = cute.assume({v_n}.stride[0], divby=8)")
                w(f"o_s0 = cute.assume({o_n}.stride[0], divby=8)")
                w(f"mK_3d = cute.make_tensor({k_it}, cute.make_layout((tkv, BD, h_kv), stride=(k_s0, 1, BD)))")
                w(f"mV_3d = cute.make_tensor({v_it}, cute.make_layout((BD, tkv, h_kv), stride=(1, v_s0, BD)))")
                if not IS_2CTA:
                    w("cl_1 = cute.make_layout((1, 1, 1))")
                if PACK_GQA_4D:
                    # Hardware TMA-native 4D pack_gqa: folds (GQA_PACK, t_len) into mode 0 -> UTMALDG.4D (Q) & UTMASTG.4D (O)
                    w(f"mQ_t = cute.make_tensor({q_it}, cute.make_layout(((GQA_PACK, t_len), BD, h_kv), stride=((BD, q_s0), 1, GQA_PACK * BD)))")
                    w(f"mO_t = cute.make_tensor({o_it}, cute.make_layout(((GQA_PACK, t_len), BD, h_kv), stride=((BD, o_s0), 1, GQA_PACK * BD)))")
                    w("n_q_cta = (t_len + I32(TOK_CTA - 1)) // I32(TOK_CTA)")
                    w("grid_h = h_kv")
                elif IS_2CTA:
                    w(f"mQ_t = cute.make_tensor({q_it}, cute.make_layout((t_len, BD, h_q), stride=(q_s0, 1, BD)))")
                    w(f"mO_t = cute.make_tensor({o_it}, cute.make_layout((t_len, BD, h_q), stride=(o_s0, 1, BD)))")
                    w("n_q_cta = (t_len + I32(511)) // I32(512)")
                    w("grid_h = h_q")
                else:
                    w(f"mQ_t = cute.make_tensor({q_it}, cute.make_layout((t_len, BD, h_q), stride=(q_s0, 1, BD)))")
                    w(f"mO_t = cute.make_tensor({o_it}, cute.make_layout((t_len, BD, h_q), stride=(o_s0, 1, BD)))")
                    w("n_q_cta = (t_len + I32(255)) // I32(256)")
                    w("grid_h = h_q")
            if IS_2CTA:
                w("tma_op_q = sm100_utils.cluster_shape_to_tma_atom_A((2, 1, 1), mma_qk.thr_id)")
                w("tma_op_k = sm100_utils.cluster_shape_to_tma_atom_B((2, 1, 1), mma_qk.thr_id)")
                w("tma_op_v = sm100_utils.cluster_shape_to_tma_atom_B((2, 1, 1), mma_pv.thr_id)")
                w("tma_q, gQ = cute.nvgpu.make_tiled_tma_atom_A(tma_op_q, mQ_t, cute.slice_(sQ_layout, (None, None, None, 0)), (BM_CL, BS, BD), mma_qk, cta_layout_vmnk.shape)")
                w("tma_k, gK = cute.nvgpu.make_tiled_tma_atom_B(tma_op_k, mK_3d, cute.slice_(sK_layout, (None, None, None, 0)), (BM_CL, BS, BD), mma_qk, cta_layout_vmnk.shape)")
                w("tma_v, gV = cute.nvgpu.make_tiled_tma_atom_B(tma_op_v, mV_3d, cute.slice_(sV_layout, (None, None, None, 0)), (BM_CL, BD, BS), mma_pv, cta_layout_vmnk.shape)")
            else:
                w("tma_q, gQ = cute.nvgpu.make_tiled_tma_atom_A(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mQ_t, cute.slice_(sQ_layout, (None, None, None, 0)), (BM, BS, BD), mma_qk, cl_1)")
                w("tma_k, gK = cute.nvgpu.make_tiled_tma_atom_B(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mK_3d, cute.slice_(sK_layout, (None, None, None, 0)), (BM, BS, BD), mma_qk, cl_1)")
                w("tma_v, gV = cute.nvgpu.make_tiled_tma_atom_B(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mV_3d, cute.slice_(sV_layout, (None, None, None, 0)), (BM, BD, BS), mma_pv, cl_1)")
            w("tma_o, gO = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mO_t, cute.slice_(sO_layout, (None, None, 0)), (BM, BD))")
            w("if n_q_cta > I32(0) and grid_h > I32(0):")
            with w.block():
                k_args = [
                    "tma_q, gQ, tma_k, gK, tma_v, gV, tma_o, gO",
                    f"{lse_n}",
                ]
                if BLOCK_MASK:
                    k_args.append("kv_num_blocks, kv_indices")
                if DOC_MASK:
                    k_args.append("doc_id")
                if KEY_MASK:
                    k_args.append("key_mask")
                if HEAD_BIAS:
                    k_args.append("head_bias")
                if SCORE_BIAS:
                    k_args.append("score_bias")
                k_args.extend([
                    "sQ_layout, sK_layout, sV_layout, sO_layout",
                    f"mma_qk, mma_pv, t_len, tkv, h_q, h_kv, {qo_n}, {win_n}, {sc_n}",
                ])
                if BATCHED_4D:
                    k_args.append("batch_size")
                if BLOCK_MASK:
                    k_args.append("bm_b_stride, bm_h_stride, n_q_blocks")
                if SCORE_BIAS:
                    k_args.append("sb_b_div, sb_b_stride, sb_h_stride, sb_q_stride")
                cl_tuple = "(2, 1, 1)" if IS_2CTA else "(1, 1, 1)"
                pdl_kw = ", use_pdl=True" if USE_PDL else ""
                if USE_CLC:
                    if IS_2CTA:
                        if ATTN_LPT:
                            w(f"tile_sched_params = TileGrid((grid_h * I32(2), n_q_cta, I32(1)), (2, 1, 1), {L2_GROUP}, True)")
                        else:
                            w(f"tile_sched_params = TileGrid((n_q_cta * I32(2), grid_h, I32(1)), (2, 1, 1), {L2_GROUP}, True)")
                    else:
                        if ATTN_LPT:
                            # Decoupled from CLC_LATE_CLAIM: keep l2_group=1 to avoid divmod SASS overhead on 8K GQA
                            w(f"tile_sched_params = TileGrid.for_attn_lpt(grid_h, n_q_cta, (1, 1), l2_group={L2_GROUP})")
                        else:
                            w(f"tile_sched_params = TileGrid((n_q_cta, grid_h, I32(1)), (1, 1, 1), {L2_GROUP}, True)")
                    w("grid_xyz = tile_sched_params.launch_grid()")
                    k_args.append("tile_sched_params")
                    w(f"kernel({', '.join(k_args)}).launch(")
                    w(f"    grid=grid_xyz, block=[THREADS, 1, 1], cluster={cl_tuple}, min_blocks_per_mp=1, stream=stream{pdl_kw},")
                    w(")")
                else:
                    w(f"kernel({', '.join(k_args)}).launch(")
                    if IS_2CTA:
                        if ATTN_LPT:
                            w(f"    grid=[grid_h * I32(2), n_q_cta, 1], block=[THREADS, 1, 1], cluster=(2, 1, 1), min_blocks_per_mp=1, stream=stream{pdl_kw},")
                        else:
                            w(f"    grid=[n_q_cta * I32(2), grid_h, 1], block=[THREADS, 1, 1], cluster=(2, 1, 1), min_blocks_per_mp=1, stream=stream{pdl_kw},")
                    else:
                        if ATTN_LPT:
                            w(f"    grid=[grid_h, n_q_cta, 1], block=[THREADS, 1, 1], cluster=(1, 1, 1), min_blocks_per_mp=1, stream=stream{pdl_kw},")
                        else:
                            w(f"    grid=[n_q_cta, grid_h, 1], block=[THREADS, 1, 1], cluster=(1, 1, 1), min_blocks_per_mp=1, stream=stream{pdl_kw},")
                    w(")")
        w("")
        w("return host")
    w("")
    w("")
