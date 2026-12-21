# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Warpgroup role emitters for the SM10x ``tcgen05`` unified-ring forward attention kernel.

Split from ``ring.py`` by warpgroup role so each GPU worker can be read independently:
  - ``emit_tile_decode``: tile coordinate & causal bounds decode (1-CTA / 2-CTA, CLC / static, 4D pack_gqa)
  - ``emit_unified_softmax_wgs``: WG0 & WG1 unified register-resident 4x32 softmax + deferred row_sum
  - ``emit_correction_wg``: WG2 72-reg O rescale & full-width sO[2] TMA epilogue producer
  - ``emit_mma_qk`` / ``emit_mma_pv``: WG3 w12 single-elect QK & split-K PV MMA emitters
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ....softmax_order import LOG2_E_F32, SoftmaxOrder


@dataclass(frozen=True)
class RingCfg:
    """Compile-time configuration shared between ``ring.py`` and ``ring_roles.py``."""

    BM: int
    CTA_GROUP: int
    IS_2CTA: bool
    BM_CL: int
    BS: int
    BD: int
    KV_STAGES: int
    USE_CLC: bool
    CLC_STAGES: int
    CLC_LATE_CLAIM: bool
    PACK_GQA_4D: bool
    GQA_PACK: int
    FAST_SOFTMAX: bool
    ATTN_LPT: bool
    L2_GROUP: int
    CAUSAL: bool
    FIXED_SHIFT: bool
    FIXED_SHIFT_VAL: float
    USE_LD_RED: bool
    EX2_CHECKERBOARD: bool
    P_REL_COLS: int
    SPLIT_QK: bool
    scale_in_exp: bool
    fused_fma: bool
    clc_st_sym: str
    clc_resp_expr: str
    n_sm_chunks: int
    n_first_chunks: int
    mbar_arrive_fn: str
    order: SoftmaxOrder
    SOFTCAP: float = 0.0
    ALIBI: bool = False
    ALIBI_SCALE: float = 1.0
    SINK_LOGIT: float | None = None
    SCORE_MOD: Any = None
    BATCHED_4D: bool = False
    BLOCK_MASK: bool = False
    MASK_MOD: Any = None
    DOC_MASK: bool = False
    KEY_MASK: bool = False
    HEAD_BIAS: bool = False
    SCORE_BIAS: bool = False


def make_ring_role_emitters(cfg: RingCfg) -> dict[str, Any]:
    """Bind warpgroup role emitters to compile-time ``RingCfg``."""
    BM = cfg.BM
    CTA_GROUP = cfg.CTA_GROUP
    IS_2CTA = cfg.IS_2CTA
    BM_CL = cfg.BM_CL
    BS = cfg.BS
    BD = cfg.BD
    KV_STAGES = cfg.KV_STAGES
    USE_CLC = cfg.USE_CLC
    CLC_STAGES = cfg.CLC_STAGES
    CLC_LATE_CLAIM = cfg.CLC_LATE_CLAIM
    PACK_GQA_4D = cfg.PACK_GQA_4D
    GQA_PACK = cfg.GQA_PACK
    FAST_SOFTMAX = cfg.FAST_SOFTMAX
    ATTN_LPT = cfg.ATTN_LPT
    L2_GROUP = cfg.L2_GROUP
    CAUSAL = cfg.CAUSAL
    FIXED_SHIFT = cfg.FIXED_SHIFT
    FIXED_SHIFT_VAL = cfg.FIXED_SHIFT_VAL
    USE_LD_RED = cfg.USE_LD_RED
    EX2_CHECKERBOARD = cfg.EX2_CHECKERBOARD
    P_REL_COLS = cfg.P_REL_COLS
    SPLIT_QK = cfg.SPLIT_QK
    scale_in_exp = cfg.scale_in_exp
    fused_fma = cfg.fused_fma
    clc_st_sym = cfg.clc_st_sym
    clc_resp_expr = cfg.clc_resp_expr
    n_sm_chunks = cfg.n_sm_chunks
    n_first_chunks = cfg.n_first_chunks
    mbar_arrive_fn = cfg.mbar_arrive_fn
    order = cfg.order
    SOFTCAP = float(cfg.SOFTCAP or 0.0)
    ALIBI = bool(cfg.ALIBI)
    ALIBI_SCALE = float(cfg.ALIBI_SCALE)
    SINK_LOGIT = cfg.SINK_LOGIT
    SCORE_MOD = cfg.SCORE_MOD
    BATCHED_4D = bool(cfg.BATCHED_4D)
    BLOCK_MASK = bool(cfg.BLOCK_MASK)
    MASK_MOD = cfg.MASK_MOD
    DOC_MASK = bool(cfg.DOC_MASK)
    KEY_MASK = bool(cfg.KEY_MASK)
    HEAD_BIAS = bool(cfg.HEAD_BIAS)
    SCORE_BIAS = bool(cfg.SCORE_BIAS)
    if SCORE_MOD is not None or MASK_MOD is not None:
        from ....score_mod import emit_cute_cond, emit_cute_expr, uses_vars

        SC_VARS = uses_vars(SCORE_MOD)
        MM_VARS = uses_vars(MASK_MOD)
        SM_VARS = SC_VARS | MM_VARS
    else:
        SC_VARS = frozenset()
        MM_VARS = frozenset()
        SM_VARS = frozenset()
    HAS_SCORE_MOD = (SOFTCAP > 0.0) or ALIBI or (SCORE_MOD is not None) or SCORE_BIAS
    PURE_SOFTCAP = (SOFTCAP > 0.0) and (not ALIBI) and (SCORE_MOD is None) and (not SCORE_BIAS)
    HAS_SINK = SINK_LOGIT is not None

    def _emit_tile_decode_v5(w):
        if IS_2CTA:
            if USE_CLC:
                if ATTN_LPT:
                    w("h = cute.arch.make_warp_uniform(work_tile.coord[0] >> I32(1))")
                    w("cta_q = cute.arch.make_warp_uniform(n_q_cta - I32(1) - work_tile.coord[1])")
                else:
                    w("cta_q = cute.arch.make_warp_uniform(n_q_cta - I32(1) - (work_tile.coord[0] >> I32(1)))")
                    w("h = cute.arch.make_warp_uniform(work_tile.coord[1])")
            else:
                if ATTN_LPT:
                    w("h = cute.arch.make_warp_uniform(bidx >> I32(1))")
                    w("cta_q = cute.arch.make_warp_uniform(n_q_cta - I32(1) - bidy)")
                else:
                    w("cta_q = cute.arch.make_warp_uniform(n_q_cta - I32(1) - (bidx >> I32(1)))")
                    w("h = cute.arch.make_warp_uniform(bidy)")
            w("is_in_bounds = cute.arch.make_warp_uniform((cta_q >= I32(0)) and (h < grid_h))")
            if BATCHED_4D:
                w("b_idx = cute.arch.make_warp_uniform(h // h_q)")
                w("h_local = cute.arch.make_warp_uniform(h - b_idx * h_q)")
                w("kv_h = cute.arch.make_warp_uniform(b_idx * h_kv + (h_local // (h_q // h_kv)))")
            else:
                w("kv_h = cute.arch.make_warp_uniform(h // (h_q // h_kv))")
            w("q0_tile = cute.arch.make_warp_uniform(cta_q * I32(2))")
            w("q1_tile = cute.arch.make_warp_uniform(q0_tile + I32(1))")
            w("q_start_cta = cute.arch.make_warp_uniform(cta_q * I32(512))")
            w("q_last_cta = cutlass.min(q_start_cta + I32(512), t_len) - I32(1)")
        else:
            if USE_CLC:
                if ATTN_LPT:
                    w("h = cute.arch.make_warp_uniform(work_tile.coord[0])")
                    w("cta_q = cute.arch.make_warp_uniform(n_q_cta - I32(1) - work_tile.coord[1])")
                else:
                    w("cta_q = cute.arch.make_warp_uniform(n_q_cta - I32(1) - work_tile.coord[0])")
                    w("h = cute.arch.make_warp_uniform(work_tile.coord[1])")
            else:
                if ATTN_LPT:
                    w("h = cute.arch.make_warp_uniform(bidx)")
                    w("cta_q = cute.arch.make_warp_uniform(n_q_cta - I32(1) - bidy)")
                else:
                    w("cta_q = cute.arch.make_warp_uniform(n_q_cta - I32(1) - bidx)")
                    w("h = cute.arch.make_warp_uniform(bidy)")
            w("is_in_bounds = cute.arch.make_warp_uniform((cta_q >= I32(0)) and (h < grid_h))")
            if PACK_GQA_4D:
                w("kv_h = h")
                w("q0_tile = cute.arch.make_warp_uniform(cta_q * I32(2))")
                w("q1_tile = cute.arch.make_warp_uniform(q0_tile + I32(1))")
                w("q_start_cta = cute.arch.make_warp_uniform(cta_q * I32(TOK_CTA))")
                w("q_last_cta = cutlass.min(q_start_cta + I32(TOK_CTA), t_len) - I32(1)")
            else:
                if BATCHED_4D:
                    w("b_idx = cute.arch.make_warp_uniform(h // h_q)")
                    w("h_local = cute.arch.make_warp_uniform(h - b_idx * h_q)")
                    w("kv_h = cute.arch.make_warp_uniform(b_idx * h_kv + (h_local // (h_q // h_kv)))")
                else:
                    w("kv_h = cute.arch.make_warp_uniform(h // (h_q // h_kv))")
                w("q0_tile = cute.arch.make_warp_uniform(cta_q * I32(2))")
                w("q1_tile = cute.arch.make_warp_uniform(q0_tile + I32(1))")
                w("q_start_cta = cute.arch.make_warp_uniform(cta_q * I32(256))")
                w("q_last_cta = cutlass.min(q_start_cta + I32(256), t_len) - I32(1)")
        if BLOCK_MASK:
            bm_b_expr = "b_idx" if BATCHED_4D else "I32(0)"
            bm_h_expr = "h_local" if BATCHED_4D else "h"
            w(f"bm_row = cute.arch.make_warp_uniform(({bm_b_expr} * bm_b_stride + {bm_h_expr} * bm_h_stride) * n_q_blocks + cta_q)")
            w("n_it = cute.arch.make_warp_uniform(kv_num_blocks[bm_row] if is_in_bounds else I32(0))")
        elif CAUSAL:
            w("k_hi = cutlass.min(q_offset + q_last_cta, tkv - I32(1))")
            w("kb_end = cute.arch.make_warp_uniform((k_hi // I32(BS)) + I32(1) if k_hi >= I32(0) else I32(0))")
            w("k_lo = (q_offset + q_start_cta - window + I32(1)) if window > I32(0) else I32(0)")
            w("if k_lo < I32(0):")
            with w.block():
                w("k_lo = I32(0)")
            w("kb_start = cute.arch.make_warp_uniform(k_lo // I32(BS))")
            w("n_it = cute.arch.make_warp_uniform(kb_end - kb_start if is_in_bounds else I32(0))")
        else:
            w("k_lo = (q_offset + q_start_cta - window + I32(1)) if window > I32(0) else I32(0)")
            w("if k_lo < I32(0):")
            with w.block():
                w("k_lo = I32(0)")
            w("kb_start = cute.arch.make_warp_uniform(k_lo // I32(BS))")
            w("kb_end = cute.arch.make_warp_uniform((tkv + I32(BS - 1)) // I32(BS))")
            w("n_it = cute.arch.make_warp_uniform(kb_end - kb_start if is_in_bounds else I32(0))")

    def _emit_softcap_range(w, col_start: int, col_count: int) -> None:
        """Packed f32x2 softcap transform: 2 FMUL2 + 2 tanh per pair (bit-exact across sm_100f & sm_103f)."""
        w(f"for c in cutlass.range_constexpr({col_start}, {col_start + col_count}, 2):")
        with w.block():
            w("x0, x1 = cute.arch.mul_packed_f32x2((row_s[c], row_s[c + 1]), scale_inv_cap_pair, rnd='rn')")
            w("t0 = _tanh_approx(x0)")
            w("t1 = _tanh_approx(x1)")
            w("y0, y1 = cute.arch.mul_packed_f32x2((t0, t1), cap_log2_pair, rnd='rn')")
            w("row_s[c] = y0")
            w("row_s[c + 1] = y1")

    def _emit_sm_step_v5(w, *, masked: bool, is_first: bool):
        need_kb_idx = masked or ALIBI or SCORE_BIAS or ("k_pos" in SM_VARS)
        if need_kb_idx and (not BLOCK_MASK):
            if FAST_SOFTMAX:
                w("kb = kb_end - I32(1) - step")
            else:
                w("kb = kb_start + step")
        w("spo_st = pipeline.PipelineState(2, I32(0), sm_wg, spo_phase)")
        w("spo_pipe.consumer_wait(spo_st)")
        use_hw_red_step = USE_LD_RED and (not masked)
        if use_hw_red_step:
            w("cute.copy(tiled_ld_s_red, tS_ld_red, [tS_reg, tS_red])")
        else:
            w("cute.copy(tiled_ld_s, tS_ld, tS_reg)")
        w("if cutlass.const_expr(not allow_racy):")
        with w.block():
            w("cute.arch.fence_view_async_tmem_load()")
        if PURE_SOFTCAP:
            _emit_softcap_range(w, 0, BS)
        elif HAS_SCORE_MOD:
            if SOFTCAP > 0.0:
                w(f"cap_f = F32({SOFTCAP!r})")
                w(f"inv_cap_f = F32({(1.0 / SOFTCAP)!r})")
            if ALIBI or SCORE_BIAS or ("k_pos" in SM_VARS):
                w("kb_base_sm = cute.arch.make_warp_uniform(kb * I32(BS))")
            if SCORE_BIAS:
                sb_b = "(b_idx // sb_b_div)" if BATCHED_4D else "I32(0)"
                sb_h = "h_local" if BATCHED_4D else "h"
                w(f"sb_b_u = cute.arch.make_warp_uniform({sb_b})")
                w(f"sb_bh_u = cutlass.Int64(sb_b_u) * cutlass.Int64(sb_b_stride) + cutlass.Int64({sb_h}) * cutlass.Int64(sb_h_stride) + cutlass.Int64(kb_base_sm)")
                w("sb_k_rem = cute.arch.make_warp_uniform(tkv - kb_base_sm)")
                w("sb_ptr_i = score_bias.iterator.toint() + (sb_bh_u + cutlass.Int64(cutlass.min(qi_m0, t_len - I32(1))) * cutlass.Int64(sb_q_stride)) * cutlass.Int64(4)")
                w("gSB = cute.make_tensor(cute.make_ptr(F32, sb_ptr_i, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout((BS,)))")
                w("sb_q_ok = (qi_m0 < t_len)")
            w("for c in cutlass.range_constexpr(BS):")
            with w.block():
                w("s_v = _mul_rn(row_s[c], scale)")
                if SCORE_BIAS:
                    if not masked:
                        w("s_v = _add_rn(s_v, gSB[c])")
                    else:
                        w("if sb_q_ok and (I32(c) < sb_k_rem):")
                        with w.block():
                            w("s_v = _add_rn(s_v, gSB[c])")
                if SOFTCAP > 0.0:
                    w("s_v = _mul_rn(cap_f, _tanh_approx(_mul_rn(s_v, inv_cap_f)))")
                if ALIBI:
                    w("d_pos = q_pos_sm - (kb_base_sm + I32(c))")
                    if not CAUSAL:
                        w("d_pos = cutlass.select_(d_pos < I32(0), -d_pos, d_pos)")
                    w("s_v = _fma_rn(alibi_neg_slope, F32(d_pos), s_v)")
                if SCORE_MOD is not None:
                    if "k_pos" in SM_VARS:
                        w("k_pos_sm_f = F32(kb_base_sm + I32(c))")
                    sm_lines, sm_res = emit_cute_expr(
                        SCORE_MOD,
                        {
                            "score": "s_v",
                            "q_pos": "q_pos_sm_f",
                            "k_pos": "k_pos_sm_f",
                            "head": "h_sm_f",
                            "h_q": "h_q_sm_f",
                            "head_bias": "hb_sm",
                            "batch": "b_sm_f",
                        },
                        float_type="F32",
                        prefix="_smod",
                        lg2_fn="_lg2_hw",
                    )
                    for ln in sm_lines:
                        w(ln)
                    w(f"s_v = {sm_res}")
                w("row_s[c] = _mul_rn(s_v, F32(LOG2_E))")
        elif (not scale_in_exp) and (not fused_fma):
            w("ls_pair = (log2_scale, log2_scale)")
            w("for c in cutlass.range_constexpr(0, BS, 2):")
            with w.block():
                w("s0, s1 = cute.arch.mul_packed_f32x2((row_s[c], row_s[c + 1]), ls_pair, rnd='rn')")
                w("row_s[c] = s0")
                w("row_s[c + 1] = s1")
        if masked:
            w("kb_base = kb * I32(BS)")
            if KEY_MASK:
                km_b_expr = "b_idx" if BATCHED_4D else "I32(0)"
                w(f"km_ptr_i = key_mask.iterator.toint() + cutlass.Int64({km_b_expr}) * cutlass.Int64(key_mask.stride[0]) + cutlass.Int64(kb_base)")
                w("gKM = cute.make_tensor(cute.make_ptr(cutlass.Uint8, km_ptr_i, cute.AddressSpace.gmem, assumed_align=1), cute.make_layout((BS,)))")
            if MASK_MOD is not None:
                w("q_ok_mm = (qi_m0 < t_len)")
                w("kb_base_f = F32(kb_base)")
                w("k_lim_mm = tkv - kb_base")
                w("q_pos_mm_f = F32(q_pos_m)")
                if "head" in MM_VARS:
                    w("h_mm_f = F32(h_sm)")
                if "h_q" in MM_VARS:
                    w("h_q_mm_f = F32(h_q)")
            else:
                w("kb_rel = kb_base - k_lo_m")
            w("for c in cutlass.range_constexpr(BS):")
            with w.block():
                if MASK_MOD is not None:
                    w("k_pos_mm_f = kb_base_f + F32(c)")
                    mm_lines, mm_res = emit_cute_cond(
                        MASK_MOD,
                        {
                            "score": "row_s[c]",
                            "q_pos": "q_pos_mm_f",
                            "k_pos": "k_pos_mm_f",
                            "head": "h_mm_f",
                            "h_q": "h_q_mm_f",
                            "head_bias": "hb_sm",
                            "batch": "b_sm_f",
                        },
                        float_type="F32",
                        prefix="_mmod",
                        lg2_fn="_lg2_hw",
                    )
                    for ln in mm_lines:
                        w(ln)
                    w(f"ok_c = q_ok_mm & (I32(c) < k_lim_mm) & ({mm_res})")
                else:
                    w("ok_c = cutlass.Uint32(kb_rel + I32(c)) < k_vlen_m")
                if DOC_MASK:
                    doc_b_expr = "b_idx" if BATCHED_4D else "I32(0)"
                    w("k_idx_doc = kb_base + I32(c)")
                    w("k_safe_doc = cutlass.min(k_idx_doc, tkv - I32(1))")
                    w(f"ok_c = ok_c & (doc_id[{doc_b_expr}, k_safe_doc] == q_doc_id)")
                if KEY_MASK:
                    w("if ok_c:")
                    with w.block():
                        w("ok_c = (gKM[c] != cutlass.Uint8(0))")
                w("row_s[c] = cutlass.select_(ok_c, row_s[c], -F32.inf)")
        if FIXED_SHIFT:
            w("rho = F32(1.0)")
            w("has_valid = True")
        elif use_hw_red_step:
            if BS == 128:
                w("tile_max_hw = _fmax3(cute.arch.fmax(tS_red[0, 0, 0], tS_red[0, 0, 1]), tS_red[0, 0, 2], tS_red[0, 0, 3])")
            else:
                w("tile_max_hw = cute.arch.fmax(tS_red[0, 0, 0], tS_red[0, 0, 1])")
            if PURE_SOFTCAP:
                # Strict monotonicity of cap * tanh(x / cap): transform scalar hardware max once (bit-exact with max_c row_s!)
                w("tile_max_hw = _mul_rn(cap_log2, _tanh_approx(_mul_rn(tile_max_hw, scale_inv_cap)))")
            elif SOFTCAP > 0.0:
                w("tile_max_hw = _mul_rn(_mul_rn(cap_f, _tanh_approx(_mul_rn(_mul_rn(tile_max_hw, scale), inv_cap_f))), F32(LOG2_E))")
            elif (not scale_in_exp) and (not fused_fma):
                w("tile_max_hw = _mul_rn(tile_max_hw, log2_scale)")
            if is_first:
                w("m_cur, eff_max, neg_m_scaled, has_valid = _v5_row_max_first_from_max(tile_max_hw, log2_scale)")
                w("rho = F32(0.0)")
            else:
                w("m_cur, eff_max, neg_m_scaled, rho, has_valid, do_rescale = _v5_row_max_rho_from_max(tile_max_hw, m_cur, log2_scale)")
                w("sRho[sm_wg * I32(128) + lane_row] = cutlass.select_(do_rescale, rho, F32(-1.0))")
                w("_bar_arrive_64(srho_bar_id)")
        elif is_first:
            if HAS_SINK:
                w("m_cur, eff_max, neg_m_scaled, rho, has_valid, _do_rescale0 = _v5_row_max_rho(row_s, m_cur, log2_scale)")
            else:
                w("m_cur, eff_max, neg_m_scaled, has_valid = _v5_row_max_first(row_s, log2_scale)")
                w("rho = F32(0.0)")
        else:
            w("m_cur, eff_max, neg_m_scaled, rho, has_valid, do_rescale = _v5_row_max_rho(row_s, m_cur, log2_scale)")
            w("sRho[sm_wg * I32(128) + lane_row] = cutlass.select_(do_rescale, rho, F32(-1.0))")
            w("_bar_arrive_64(srho_bar_id)")

        def _emit_chunk_call(ch_i: int, *, force_all_emu: bool = False, force_hw: bool = False) -> None:
            if force_all_emu:
                fn_ch = "_v5_exp_pack_chunk32_all_emu"
            elif force_hw:
                fn_ch = "_v5_exp_pack_chunk32_hw"
            else:
                use_emu_ch = False
                if order.exp in ("fma_emu_4", "fma_emu_3", "fma_emu_f32x2_25"):
                    use_emu_ch = True
                elif order.exp in ("fma_emu_f32x2", "fma_emu_f32x2_fast"):
                    use_emu_ch = (1 <= ch_i <= n_sm_chunks - 2) if n_sm_chunks >= 4 else (ch_i == 0)
                fn_ch = "_v5_exp_pack_chunk32_emu" if use_emu_ch else "_v5_exp_pack_chunk32_hw"
            w(f"{fn_ch}(row_s, row_p_ch_u32, eff_max, neg_m_scaled, log2_scale, {ch_i * 32})")
            w(f"tP_sub = cute.local_tile(tP_view, (BM, 32), (0, {ch_i}))")
            w("cute.copy(tiled_st_p, tP_ch_reg, thr_st_p.partition_D(tP_sub))")

        # First n_first_chunks (cols 0..P_REL_COLS-1) before releasing s_p_o.empty so PV MMA launches early!
        if EX2_CHECKERBOARD and (not masked) and (not is_first):
            w("if use_fma_warp:")
            with w.block():
                for ch_i in range(n_first_chunks):
                    _emit_chunk_call(ch_i, force_all_emu=True)
            w("else:")
            with w.block():
                for ch_i in range(n_first_chunks):
                    _emit_chunk_call(ch_i, force_hw=True)
        else:
            for ch_i in range(n_first_chunks):
                _emit_chunk_call(ch_i)
        w("if cutlass.const_expr(not allow_racy):")
        with w.block():
            w("cute.arch.fence_view_async_tmem_store()")
        w("cute.arch.sync_warp()")
        w("with cute.arch.elect_one():")
        with w.block():
            w("spo_pipe.consumer_release(spo_st)")
        w("spo_phase = spo_phase ^ I32(1)")
        # Remaining chunks (cols P_REL_COLS..BS-1) -> strictly ONE-WAY pls_mbar[sm_wg]
        if EX2_CHECKERBOARD and (not masked) and (not is_first):
            w("if use_fma_warp:")
            with w.block():
                for ch_i in range(n_first_chunks, n_sm_chunks):
                    _emit_chunk_call(ch_i, force_all_emu=True)
            w("else:")
            with w.block():
                for ch_i in range(n_first_chunks, n_sm_chunks):
                    _emit_chunk_call(ch_i, force_hw=True)
        else:
            for ch_i in range(n_first_chunks, n_sm_chunks):
                _emit_chunk_call(ch_i)
        w("if cutlass.const_expr(not allow_racy):")
        with w.block():
            w("cute.arch.fence_view_async_tmem_store()")
        w("cute.arch.sync_warp()")
        w(f"{mbar_arrive_fn}(pls_mbar_addr, lane_row)")
        # Deferred row_sum runs behind PV MMA!
        w("d_cur = _v5_deferred_row_sum_denom(row_s, rho, d_cur, has_valid)")

    def _emit_unified_softmax_wgs_v5(w):
        w("# ---- Roles: Unified Softmax Warpgroups 0 & 1 (warps 0..7, 192 regs, 0 B stack, peeled branchless superblock)")
        w("sm_wg = cute.arch.make_warp_uniform(warp_idx >> I32(2))")
        w("sm_warp_in_wg = cute.arch.make_warp_uniform(warp_idx & I32(3))")
        if EX2_CHECKERBOARD:
            w("use_fma_warp = cute.arch.make_warp_uniform(((warp_idx & I32(1)) ^ sm_wg) == I32(1))")
        if not FIXED_SHIFT:
            w("srho_bar_id = cute.arch.make_warp_uniform(I32(1) + sm_wg * I32(4) + sm_warp_in_wg)")
        w("lane_row = tidx - sm_wg * I32(128)")
        w("pls_mbar_addr = cute.arch.make_warp_uniform(I32((storage.pls_bars.data_ptr() + sm_wg).toint()))")
        w("ld_s_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32, tcgen05.Pack.NONE), F32)")
        w("st_p_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x16, tcgen05.Unpack.NONE), BF16)")
        w("tS_view = cute.make_tensor(tmem_ptr + sm_wg * I32(128), tStS0[(None, None), 0, 0].layout)")
        w("tP_view = cute.recast_tensor(cute.local_tile(tS_view, (BM, BS // 2), (0, 1)), BF16)")
        w("tiled_ld_s = tcgen05.make_tmem_copy(ld_s_atom, tStS0[(None, None), 0, 0])")
        w("tP_c0_ref = cute.local_tile(cute.recast_tensor(cute.local_tile(tStS0[(None, None), 0, 0], (BM, BS // 2), (0, 1)), BF16), (BM, 32), (0, 0))")
        w("tiled_st_p = tcgen05.make_tmem_copy(st_p_atom, tP_c0_ref)")
        w("thr_ld_s = tiled_ld_s.get_slice(lane_row)")
        w("thr_st_p = tiled_st_p.get_slice(lane_row)")
        w("tS_ld = thr_ld_s.partition_S(tS_view)")
        w("tS_reg = cute.make_rmem_tensor(thr_ld_s.partition_D(cute.make_identity_tensor((BM, BS))).shape, F32)")
        if USE_LD_RED:
            w("ld_s_red_atom = cute.make_copy_atom(tcgen05.copy.LdRed32x32bOp(tcgen05.Repetition.x32, tcgen05.Pack.NONE, tcgen05.copy.TmemLoadRedOp.MAX), F32)")
            w("tiled_ld_s_red = tcgen05.make_tmem_copy(ld_s_red_atom, tStS0[(None, None), 0, 0])")
            w("thr_ld_s_red = tiled_ld_s_red.get_slice(lane_row)")
            w("tS_ld_red = thr_ld_s_red.partition_S(tS_view)")
            w("tS_red = cute.make_rmem_tensor((1, tS_reg.shape[1], tS_reg.shape[2]), F32)")
        w("row_s = cute.make_tensor(tS_reg.iterator, cute.make_layout((BS,)))")
        # Separate 16-u32 (32 BF16) staging buffer so row_s[0..127] stays intact in-place for deferred row_sum!
        w("tP_ch_shape = thr_st_p.partition_S(cute.make_identity_tensor((BM, 32))).shape")
        w("tP_ch_reg = cute.make_rmem_tensor(tP_ch_shape, BF16)")
        w("row_p_ch_u32 = cute.make_tensor(cute.recast_ptr(tP_ch_reg.iterator, dtype=cutlass.Uint32), cute.make_layout((16,)))")
        w("spo_phase = I32(0)")
        w("stat_phase = I32(1)")
        w("log2_scale = _mul_rn(scale, F32(LOG2_E))")
        if PURE_SOFTCAP:
            w(f"scale_inv_cap = _mul_rn(scale, F32({(1.0 / SOFTCAP)!r}))")
            w(f"cap_log2 = _mul_rn(F32({SOFTCAP!r}), F32(LOG2_E))")
            w("scale_inv_cap_pair = (scale_inv_cap, scale_inv_cap)")
            w("cap_log2_pair = (cap_log2, cap_log2)")
        if USE_CLC:
            w(f"clc_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, {clc_st_sym})")
            w("work_tile = tile_sched.first_tile()")
            w("while work_tile.valid:")
        else:
            w("for _tile_once in cutlass.range_constexpr(1):")
        with w.block():
            _emit_tile_decode_v5(w)
            if PACK_GQA_4D:
                w("q_wg_tok_lo = cute.arch.make_warp_uniform(q_start_cta + sm_wg * I32(TOK_HALF))")
                w("q_wg_tok_hi = cute.arch.make_warp_uniform(q_wg_tok_lo + I32(TOK_HALF - 1))")
                w("is_full_q = cute.arch.make_warp_uniform((q_wg_tok_lo + I32(TOK_HALF)) <= t_len)")
            elif IS_2CTA:
                w("q_wg_tok_lo = cute.arch.make_warp_uniform(q_start_cta + sm_wg * I32(256) + cta_rank * I32(128))")
                w("q_wg_tok_hi = cute.arch.make_warp_uniform(q_wg_tok_lo + I32(BM - 1))")
                w("is_full_q = cute.arch.make_warp_uniform((q_wg_tok_lo + I32(BM)) <= t_len)")
            else:
                w("q_wg_tok_lo = cute.arch.make_warp_uniform(q_start_cta + sm_wg * I32(128))")
                w("q_wg_tok_hi = cute.arch.make_warp_uniform(q_wg_tok_lo + I32(BM - 1))")
                w("is_full_q = cute.arch.make_warp_uniform((q_wg_tok_lo + I32(BM)) <= t_len)")
            w("if n_it > I32(0):")
            with w.block():
                if not BLOCK_MASK:
                    bs_shift = BS.bit_length() - 1
                    if CAUSAL:
                        w("kb_int_hi = cute.arch.make_warp_uniform(cutlass.min(tkv, q_offset + q_wg_tok_lo + I32(1)) - I32(BS) if is_full_q else I32(-1))")
                        w("kb_int_lo = cute.arch.make_warp_uniform((q_offset + q_wg_tok_hi - window + I32(1)) if window > I32(0) else I32(0))")
                        w("if kb_int_lo < I32(0):")
                        with w.block():
                            w("kb_int_lo = I32(0)")
                        w(f"kb_int_begin = cute.arch.make_warp_uniform(cutlass.max(kb_start, (kb_int_lo + I32(BS - 1)) >> I32({bs_shift})))")
                        w(f"kb_int_end_raw = (cutlass.max(I32(0), kb_int_hi) >> I32({bs_shift})) + I32(1) if kb_int_hi >= I32(0) else kb_start")
                        w("kb_int_end = cute.arch.make_warp_uniform(cutlass.min(kb_end, cutlass.max(kb_int_begin, kb_int_end_raw)))")
                    else:
                        w("kb_int_lo = cute.arch.make_warp_uniform((q_offset + q_wg_tok_hi - window + I32(1)) if window > I32(0) else I32(0))")
                        w("if kb_int_lo < I32(0):")
                        with w.block():
                            w("kb_int_lo = I32(0)")
                        w(f"kb_int_begin = cute.arch.make_warp_uniform(cutlass.max(kb_start, (kb_int_lo + I32(BS - 1)) >> I32({bs_shift})))")
                        w(f"kb_int_end_raw = (tkv >> I32({bs_shift})) if is_full_q else kb_start")
                        w("kb_int_end = cute.arch.make_warp_uniform(cutlass.min(kb_end, cutlass.max(kb_int_begin, kb_int_end_raw)))")
                    if FAST_SOFTMAX:
                        w("p1_hi = cute.arch.make_warp_uniform(kb_end - kb_int_end)")
                        w("p2_hi = cute.arch.make_warp_uniform(kb_end - kb_int_begin)")
                    else:
                        w("p1_hi = cute.arch.make_warp_uniform(kb_int_begin - kb_start)")
                        w("p2_hi = cute.arch.make_warp_uniform(kb_int_end - kb_start)")
                    if FIXED_SHIFT:
                        w("p1_b = cute.arch.make_warp_uniform(cutlass.min(n_it, cutlass.max(I32(0), p1_hi)))")
                        w("p2_b = cute.arch.make_warp_uniform(cutlass.min(n_it, cutlass.max(p1_b, p2_hi)))")
                    else:
                        w("p1_b = cute.arch.make_warp_uniform(cutlass.min(n_it, cutlass.max(I32(1), p1_hi)))")
                        w("p2_b = cute.arch.make_warp_uniform(cutlass.min(n_it, cutlass.max(p1_b, p2_hi)))")
                if HAS_SINK:
                    w("d_cur = F32(1.0)")
                    w(f"m_cur = F32({float(SINK_LOGIT) * float(LOG2_E_F32)!r})")
                else:
                    w("d_cur = F32(0.0)")
                    if FIXED_SHIFT:
                        shift_log2 = float(FIXED_SHIFT_VAL) * float(LOG2_E_F32)
                        if fused_fma:
                            w("eff_max = F32(0.0)")
                            w(f"neg_m_scaled = F32({-shift_log2!r})")
                        elif scale_in_exp:
                            w(f"eff_max = _div_rn(F32({float(FIXED_SHIFT_VAL)!r}), scale)")
                            w("neg_m_scaled = F32(0.0)")
                        else:
                            w(f"eff_max = F32({shift_log2!r})")
                            w("neg_m_scaled = F32(0.0)")
                    else:
                        w("m_cur = F32(-F32.inf)")
                if PACK_GQA_4D:
                    w("qi_m0 = q_wg_tok_lo + (lane_row // I32(GQA_PACK))")
                else:
                    w("qi_m0 = q_wg_tok_lo + lane_row")
                if ALIBI or ("q_pos" in SC_VARS):
                    w("q_pos_sm = q_offset + qi_m0")
                    if "q_pos" in SC_VARS:
                        w("q_pos_sm_f = F32(q_pos_sm)")
                if ALIBI or HEAD_BIAS or ("head" in SM_VARS):
                    if PACK_GQA_4D:
                        w("h_sm = kv_h * I32(GQA_PACK) + (lane_row & I32(GQA_PACK - 1))")
                    elif BATCHED_4D:
                        w("h_sm = h_local")
                    else:
                        w("h_sm = h")
                    if "head" in SC_VARS:
                        w("h_sm_f = F32(h_sm)")
                if "h_q" in SC_VARS:
                    w("h_q_sm_f = F32(h_q)")
                if HEAD_BIAS:
                    w("hb_sm = head_bias[h_sm]")
                if "batch" in SM_VARS:
                    w("b_sm_f = F32(b_idx)" if BATCHED_4D else "b_sm_f = F32(0.0)")
                if DOC_MASK:
                    doc_b_expr = "b_idx" if BATCHED_4D else "I32(0)"
                    w("q_safe_doc = cutlass.min(qi_m0, t_len - I32(1))")
                    w(f"q_doc_id = doc_id[{doc_b_expr}, q_safe_doc]")
                if ALIBI:
                    w(f"alibi_neg_slope = _mul_rn(F32({-ALIBI_SCALE!r}), _ex2_hw(_div_rn(_mul_rn(F32(-8.0), F32(h_sm + I32(1))), F32(h_q))))")
                w("q_pos_m = q_offset + qi_m0")
                if MASK_MOD is None:
                    if CAUSAL:
                        w("k_hi_m = cutlass.min(q_pos_m, tkv - I32(1)) if qi_m0 < t_len else I32(-1)")
                    else:
                        w("k_hi_m = (tkv - I32(1)) if qi_m0 < t_len else I32(-1)")
                    w("k_lo_m = cutlass.max(I32(0), q_pos_m - window + I32(1)) if window > I32(0) else I32(0)")
                    w("k_vlen_m = cutlass.Uint32(cutlass.max(I32(0), k_hi_m - k_lo_m + I32(1)))")
                if BLOCK_MASK:
                    w("step = I32(0)")
                    w("kb_raw = cute.arch.make_warp_uniform(kv_indices[bm_row, I32(0)])")
                    w("kb = cute.arch.make_warp_uniform(kb_raw & I32(0x7FFFFFFF))")
                    if MASK_MOD is not None or KEY_MASK:
                        # Single-branch first step keeps register live ranges minimal (0 B stack)
                        _emit_sm_step_v5(w, masked=True, is_first=True)
                    else:
                        w("if kb_raw < I32(0):")
                        with w.block():
                            _emit_sm_step_v5(w, masked=False, is_first=True)
                        w("else:")
                        with w.block():
                            _emit_sm_step_v5(w, masked=True, is_first=True)
                    w("for step in range(1, n_it, 1, unroll=1):")
                    with w.block():
                        w("kb_raw = cute.arch.make_warp_uniform(kv_indices[bm_row, step])")
                        w("kb = cute.arch.make_warp_uniform(kb_raw & I32(0x7FFFFFFF))")
                        if KEY_MASK:
                            _emit_sm_step_v5(w, masked=True, is_first=False)
                        else:
                            w("if kb_raw < I32(0):")
                            with w.block():
                                _emit_sm_step_v5(w, masked=False, is_first=False)
                            w("else:")
                            with w.block():
                                _emit_sm_step_v5(w, masked=True, is_first=False)
                elif KEY_MASK:
                    w("step = I32(0)")
                    _emit_sm_step_v5(w, masked=True, is_first=(not FIXED_SHIFT))
                    w("for step in range(1, n_it, 1, unroll=1):")
                    with w.block():
                        _emit_sm_step_v5(w, masked=True, is_first=False)
                elif FIXED_SHIFT:
                    w("step = I32(0)")
                    w("while step < n_it:")
                    with w.block():
                        w("m_end = cute.arch.make_warp_uniform(p1_b if step < p2_b else n_it)")
                        w("while step < m_end:")
                        with w.block():
                            _emit_sm_step_v5(w, masked=True, is_first=False)
                            w("step = step + I32(1)")
                        w("while step < p2_b:")
                        with w.block():
                            _emit_sm_step_v5(w, masked=False, is_first=False)
                            w("step = step + I32(1)")
                else:
                    w("step = I32(0)")
                    _emit_sm_step_v5(w, masked=True, is_first=True)
                    w("step = I32(1)")
                    w("while step < n_it:")
                    with w.block():
                        w("m_end = cute.arch.make_warp_uniform(p1_b if step < p2_b else n_it)")
                        w("while step < m_end:")
                        with w.block():
                            _emit_sm_step_v5(w, masked=True, is_first=False)
                            w("step = step + I32(1)")
                        w("while step < p2_b:")
                        with w.block():
                            _emit_sm_step_v5(w, masked=False, is_first=False)
                            w("step = step + I32(1)")
                # Hand d_cur to Correction WG FIRST via unified 2-stage stat_pipe (4-warp leader commit!), THEN compute LSE
                w("stat_st = pipeline.PipelineState(2, I32(0), sm_wg, stat_phase)")
                w("stat_pipe.producer_acquire(stat_st)")
                w("sDfin[sm_wg * I32(128) + lane_row] = d_cur")
                w("cute.arch.sync_warp()")
                w("with cute.arch.elect_one():")
                with w.block():
                    w("stat_pipe.producer_commit(stat_st)")
                w("stat_phase = stat_phase ^ I32(1)")
                if PACK_GQA_4D:
                    w("qi_lse = q_wg_tok_lo + (lane_row // I32(GQA_PACK))")
                    w("h_lse = kv_h * I32(GQA_PACK) + (lane_row & I32(GQA_PACK - 1))")
                else:
                    w("qi_lse = q_wg_tok_lo + lane_row")
                    w("h_lse = h")
                w("if qi_lse < t_len:")
                with w.block():
                    lse_idx = "h_lse, qi_lse" if BATCHED_4D else "qi_lse, h_lse"
                    if FIXED_SHIFT:
                        w(f"lse_val = _add_rn(F32({float(FIXED_SHIFT_VAL)!r}), _mul_rn(_lg2_hw(d_cur), F32(LN2))) if d_cur > F32(0.0) else F32(-F32.inf)")
                        w(f"lse[{lse_idx}] = lse_val")
                    else:
                        w(f"lse[{lse_idx}] = _v5_finish_lse(m_cur, d_cur, log2_scale)")
            w("else:")
            with w.block():
                if PACK_GQA_4D:
                    w("qi_z = q_wg_tok_lo + (lane_row // I32(GQA_PACK))")
                    w("h_z = kv_h * I32(GQA_PACK) + (lane_row & I32(GQA_PACK - 1))")
                else:
                    w("qi_z = q_wg_tok_lo + lane_row")
                    w("h_z = h")
                w("if is_in_bounds and (qi_z < t_len):")
                with w.block():
                    lse_z_idx = "h_z, qi_z" if BATCHED_4D else "qi_z, h_z"
                    if HAS_SINK:
                        w(f"lse[{lse_z_idx}] = F32({float(SINK_LOGIT)!r})")
                    else:
                        w(f"lse[{lse_z_idx}] = F32(-F32.inf)")
            if USE_CLC:
                w("clc_pipe.consumer_wait(clc_cons)")
                w(f"work_tile = tile_sched.tile_from_response({clc_resp_expr})")
                w("cute.arch.sync_warp()")
                w("with cute.arch.elect_one():")
                with w.block():
                    w("clc_pipe.consumer_release(clc_cons)")
                w("clc_cons.advance()")
        # Single-stage tail drain for this WG's stat_pipe slot (no pls tail needed: pls is strictly one-way!)
        w("stat_pipe.producer_acquire(pipeline.PipelineState(2, I32(0), sm_wg, stat_phase))")

    def _emit_correction_wg_v5(w):
        w("# ---- Role: 72-reg Correction Warpgroup (warps 8..11, 128 thr; 0 STGs, full-width sO[2] -> w13)")
        w("lane_row = tidx - I32(256)")
        if not FIXED_SHIFT:
            w("corr_warp_in_wg = cute.arch.make_warp_uniform((warp_idx - I32(8)) & I32(3))")
            w("bar_srho0 = cute.arch.make_warp_uniform(I32(1) + corr_warp_in_wg)")
            w("bar_srho1 = cute.arch.make_warp_uniform(I32(5) + corr_warp_in_wg)")
        else:
            w("ofree0_mbar_addr = cute.arch.make_warp_uniform(I32(storage.ofree_bars.data_ptr().toint()))")
            w("ofree1_mbar_addr = cute.arch.make_warp_uniform(I32((storage.ofree_bars.data_ptr() + I32(1)).toint()))")
        w("ld_o16_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16, tcgen05.Pack.NONE), F32)")
        if not FIXED_SHIFT:
            w("st_o16_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x16, tcgen05.Unpack.NONE), F32)")
        w("tO0_view = tOtO0[(None, None), 0, 0]")
        w("tO1_view = tOtO1[(None, None), 0, 0]")
        w("tO0_c16 = cute.local_tile(tO0_view, (BM, 16), (0, 0))")
        w("tiled_ld_o16 = tcgen05.make_tmem_copy(ld_o16_atom, tO0_c16)")
        if not FIXED_SHIFT:
            w("tiled_st_o16 = tcgen05.make_tmem_copy(st_o16_atom, tO0_c16)")
        w("thr_ld_o16 = tiled_ld_o16.get_slice(lane_row)")
        if not FIXED_SHIFT:
            w("thr_st_o16 = tiled_st_o16.get_slice(lane_row)")
        # Single 16-float TMEM buffer (shared by rescale + unrolled BD//16 epilogue -> <=72 regs, 0 B stack!)
        w("tO_reg16 = cute.make_rmem_tensor(thr_ld_o16.partition_D(cute.make_identity_tensor((BM, 16))).shape, F32)")
        w("o_flat16 = cute.make_tensor(tO_reg16.iterator, cute.make_layout((16,)))")
        w("o_u32 = cute.make_tensor(cute.recast_ptr(tO_reg16.iterator, dtype=cutlass.Uint32), cute.make_layout((8,)))")
        w("o_bf16 = cute.make_tensor(cute.recast_ptr(tO_reg16.iterator, dtype=BF16), cute.make_layout((16,)))")
        w("sO_st0 = cute.slice_(sO, (None, None, 0))")
        w("sO_st1 = cute.slice_(sO, (None, None, 1))")
        w("oad0_mbar_ptr = storage.oad_bars.data_ptr()")
        w("oad1_mbar_ptr = storage.oad_bars.data_ptr() + I32(1)")
        w("oad_phase = I32(0)")
        w("stat_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)")
        w("oepi_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)")
        # FA4 technique credit: fold tO0/tO1 ownership into spo_pipe! Release both stages once before the
        # persistent tile loop, and release spo_pipe[qi] right after draining tO[qi] -> sO[qi] so Tile T+1's
        # PV0(0) overlaps Tile T's tO1 epilogue drain!
        if FIXED_SHIFT:
            w("cute.arch.sync_warp()")
            w(f"{mbar_arrive_fn}(ofree0_mbar_addr, lane_row)")
            w(f"{mbar_arrive_fn}(ofree1_mbar_addr, lane_row)")
        else:
            w("cute.arch.sync_warp()")
            w("with cute.arch.elect_one():")
            with w.block():
                w("spo_pipe.consumer_release(pipeline.PipelineState(2, I32(0), I32(0), I32(0)))")
                w("spo_pipe.consumer_release(pipeline.PipelineState(2, I32(0), I32(1), I32(0)))")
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
                if not FIXED_SHIFT:
                    # Interior steps 1 .. n_it - 1: zero-NANOSLEEP per-warp NamedBarrier sRho + 16-col streaming rescale
                    w("for step in range(1, n_it, 1, unroll=1):")
                    with w.block():
                        for qi in (0, 1):
                            w(f"_bar_sync_64(bar_srho{qi})")
                            rho_idx_expr = "lane_row" if qi == 0 else "I32(128) + lane_row"
                            w(f"rho_in = sRho[{rho_idx_expr}]")
                            w("any_res = cute.arch.make_warp_uniform(cute.arch.vote_any_sync(rho_in >= F32(0.0)))")
                            w("if any_res:")
                            with w.block():
                                w("rho_eff = cutlass.select_(rho_in >= F32(0.0), rho_in, F32(1.0))")
                                w("rho_pair = (rho_eff, rho_eff)")
                                w("for ch in cutlass.range_constexpr(BD // 16):")
                                with w.block():
                                    w(f"tO_sub = cute.local_tile(tO{qi}_view, (BM, 16), (0, ch))")
                                    w("cute.copy(tiled_ld_o16, thr_ld_o16.partition_S(tO_sub), tO_reg16)")
                                    w("if cutlass.const_expr(not allow_racy):")
                                    with w.block():
                                        w("cute.arch.fence_view_async_tmem_load()")
                                    w("for d in cutlass.range_constexpr(0, 16, 2):")
                                    with w.block():
                                        w("v0, v1 = cute.arch.mul_packed_f32x2((o_flat16[d], o_flat16[d + 1]), rho_pair, rnd='rn')")
                                        w("o_flat16[d] = v0")
                                        w("o_flat16[d + 1] = v1")
                                    w("cute.copy(tiled_st_o16, tO_reg16, thr_st_o16.partition_D(tO_sub))")
                                w("if cutlass.const_expr(not allow_racy):")
                                with w.block():
                                    w("cute.arch.fence_view_async_tmem_store()")
                            w("cute.arch.sync_warp()")
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w(f"spo_pipe.consumer_release(pipeline.PipelineState(2, I32(0), I32({qi}), I32(0)))")
                # Final tile epilogue: unrolled 16-col chunks TMEM -> full-width sO[qi], release spo[qi]/ofree[qi], commit oepi!
                for qi in (0, 1):
                    dfin_idx_expr = "lane_row" if qi == 0 else "I32(128) + lane_row"
                    w(f"cute.arch.mbarrier_wait(oad{qi}_mbar_ptr, oad_phase)")
                    w("stat_pipe.consumer_wait(stat_cons)")
                    w(f"d_fin = sDfin[{dfin_idx_expr}]")
                    w("cute.arch.sync_warp()")
                    w("with cute.arch.elect_one():")
                    with w.block():
                        w("stat_pipe.consumer_release(stat_cons)")
                    w("stat_cons.advance()")
                    if order.finish == "rcp_approx_mul":
                        w("inv_d = _rcp_approx_ftz(d_fin) if d_fin > F32(0.0) else F32(1.0)")
                        w("inv_pair = (inv_d, inv_d)")
                    elif order.finish == "rcp_rn_mul":
                        w("inv_d = _rcp_rn(d_fin) if d_fin > F32(0.0) else F32(1.0)")
                        w("inv_pair = (inv_d, inv_d)")
                    w("oepi_pipe.producer_acquire(oepi_prod)")
                    n_o16 = BD // 16
                    w(f"for ch_i in cutlass.range_constexpr({n_o16}):")
                    with w.block():
                        w(f"tO_sub = cute.local_tile(tO{qi}_view, (BM, 16), (0, ch_i))")
                        w("cute.copy(tiled_ld_o16, thr_ld_o16.partition_S(tO_sub), tO_reg16)")
                        w("if cutlass.const_expr(not allow_racy):")
                        with w.block():
                            w("cute.arch.fence_view_async_tmem_load()")
                        w("for d in cutlass.range_constexpr(0, 16, 2):")
                        with w.block():
                            if order.finish in ("rcp_rn_mul", "rcp_approx_mul"):
                                w("v0, v1 = cute.arch.mul_packed_f32x2((o_flat16[d], o_flat16[d + 1]), inv_pair, rnd='rn')")
                            else:
                                w("v0 = _div_rn(o_flat16[d], d_fin) if d_fin > F32(0.0) else o_flat16[d]")
                                w("v1 = _div_rn(o_flat16[d + 1], d_fin) if d_fin > F32(0.0) else o_flat16[d + 1]")
                            w("o_u32[d // 2] = _cvt_bf16x2(v0, v1)")
                        w("for v in cutlass.range_constexpr(2):")
                        with w.block():
                            w("src_v = cute.make_tensor(cute.local_tile(o_bf16, (8,), (v,)).iterator, cute.make_layout((1, 8)))")
                            w(f"dst_v = cute.local_tile(sO_st{qi}, (1, 8), (lane_row, ch_i * 2 + v))")
                            w("cute.autovec_copy(src_v, dst_v)")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_proxy('async.shared', space='cta')")
                    w("cute.arch.sync_warp()")
                    if FIXED_SHIFT:
                        w(f"{mbar_arrive_fn}(ofree{qi}_mbar_addr, lane_row)")
                        w("with cute.arch.elect_one():")
                        with w.block():
                            w("oepi_pipe.producer_commit(oepi_prod)")
                    else:
                        w("with cute.arch.elect_one():")
                        with w.block():
                            w(f"spo_pipe.consumer_release(pipeline.PipelineState(2, I32(0), I32({qi}), I32(0)))")
                            w("oepi_pipe.producer_commit(oepi_prod)")
                    w("oepi_prod.advance()")
                w("oad_phase = oad_phase ^ I32(1)")
            w("else:")
            with w.block():
                # Dead-path STG elimination: when n_it == 0 (in-bounds), zero-fill sO via STS.128 and commit o_epi to w13!
                w("if is_in_bounds:")
                with w.block():
                    w("z8_u32 = cute.make_rmem_tensor((4,), cutlass.Uint32)")
                    w("for z_i in cutlass.range_constexpr(4):")
                    with w.block():
                        w("z8_u32[z_i] = cutlass.Uint32(0)")
                    w("z8_bf16 = cute.make_tensor(cute.recast_ptr(z8_u32.iterator, dtype=BF16), cute.make_layout((1, 8)))")
                    w("for _zq in range(0, 2, 1, unroll=1):")
                    with w.block():
                        w("oepi_pipe.producer_acquire(oepi_prod)")
                        w("sO_z_st = cute.slice_(sO, (None, None, oepi_prod.index))")
                        w("for v in range(0, BD // 8, 1, unroll=1):")
                        with w.block():
                            w("cute.autovec_copy(z8_bf16, cute.local_tile(sO_z_st, (1, 8), (lane_row, v)))")
                        w("if cutlass.const_expr(not allow_racy):")
                        with w.block():
                            w("cute.arch.fence_proxy('async.shared', space='cta')")
                        w("cute.arch.sync_warp()")
                        w("with cute.arch.elect_one():")
                        with w.block():
                            w("oepi_pipe.producer_commit(oepi_prod)")
                        w("oepi_prod.advance()")
            if USE_CLC:
                w("clc_pipe.consumer_wait(clc_cons)")
                w(f"work_tile = tile_sched.tile_from_response({clc_resp_expr})")
                w("cute.arch.sync_warp()")
                w("with cute.arch.elect_one():")
                with w.block():
                    w("clc_pipe.consumer_release(clc_cons)")
                w("clc_cons.advance()")
        w("oepi_pipe.producer_tail(oepi_prod)")

    def _emit_mma_qk_v5(w, tmem_s_expr: str, q_base_expr: str, k_base_expr: str):
        w("with cute.arch.elect_one():")
        with w.block():
            w(f"_v5_mma_qk_all({tmem_s_expr}, {q_base_expr}, {k_base_expr}, cutlass.Uint32(IDESC_QK))")

    def _emit_mma_pv_v5(w, tmem_o_expr: str, tmem_p_expr: str, v_base_expr: str, qi: int, acc0_expr: str):
        # K-blocks 0..pv_split_k-1 (cols 0..95) execute IMMEDIATELY while Softmax computes cols 96..127!
        w("with cute.arch.elect_one():")
        with w.block():
            w(f"_v5_mma_pv_lo({tmem_o_expr}, {tmem_p_expr}, {v_base_expr}, cutlass.Uint32(IDESC_PV), {acc0_expr})")
        # Strictly ONE-WAY pls_mbar[qi] wait (zero consumer_release -> -2 UTCBAR/K-step!)
        w(f"cute.arch.mbarrier_wait(pls{qi}_mbar_ptr, pls{qi}_phase)")
        w(f"pls{qi}_phase = pls{qi}_phase ^ I32(1)")
        w("with cute.arch.elect_one():")
        with w.block():
            w(f"_v5_mma_pv_hi({tmem_o_expr}, {tmem_p_expr}, {v_base_expr}, cutlass.Uint32(IDESC_PV))")


    return {
        "tile_decode": _emit_tile_decode_v5,
        "unified_softmax_wgs": _emit_unified_softmax_wgs_v5,
        "correction_wg": _emit_correction_wg_v5,
        "mma_qk": _emit_mma_qk_v5,
        "mma_pv": _emit_mma_pv_v5,
    }
