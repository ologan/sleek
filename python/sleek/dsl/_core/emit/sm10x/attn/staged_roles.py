# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Warpgroup role emitters for the 4-warpgroup SM10x ``tcgen05`` staged attention kernel.

Parameterized cleanly over ``cta_group in (1, 2)`` (1-CTA 512-thread and 2-CTA cluster
``(2,1,1)``) so softmax, correction, and tile-coordinate emission live in one place:
  - ``emit_tile_coords_and_bounds``: tile coords & causal KV bounds
  - ``emit_unified_softmax_wgs``: WG0 + WG1 shared softmax body (1-CTA & 2-CTA)
  - ``emit_split_softmax_wg``: 1-CTA per-WG softmax body (``UNIFIED_SOFTMAX=False``)
  - ``emit_correction_wg``: WG2 72-reg O rescale & TMA/direct epilogue (1-CTA & 2-CTA)
"""
from __future__ import annotations

from dataclasses import dataclass

from ....softmax_order import SoftmaxOrder


@dataclass(frozen=True)
class StagedCfg:
    """Compile-time configuration for the 4-warpgroup staged 1-CTA / 2-CTA emitter."""

    cta_group: int
    BS: int
    BD: int
    EPI_N: int
    KV_STAGES: int
    K_STAGES: int
    V_STAGES: int
    TMEM_COLS: int
    USE_CLC: bool
    CLC_STAGES: int
    USE_TMA_O: bool
    SO_STAGES: int
    SO_ALIAS_SQ: bool
    O_INTERIOR_SKIP: bool
    UNIFIED_SOFTMAX: bool
    EARLY_Q_REL: bool
    HOIST_TMA_O: bool
    PACK_GQA: bool
    SOFTMAX_V2: bool
    ATTN_V2: bool
    RESCALE_PIPE: str
    ATTN_LPT: bool
    COMPACT_B128: bool
    THREADS: int
    ACTIVE_WARPS: int
    CLC_CONS_THREADS: int
    scale_in_exp: bool
    k_st_sym: str
    v_st_sym: str
    clc_st_sym: str
    clc_resp_expr: str
    order: SoftmaxOrder

    @property
    def is_2cta(self) -> bool:
        return self.cta_group == 2

    @property
    def bm_sym(self) -> str:
        return "BM_CTA" if self.is_2cta else "BM"

    @property
    def mma_m_sym(self) -> str:
        return "BM_CL" if self.is_2cta else "BM"


def emit_tile_coords_and_bounds(w, cfg: StagedCfg) -> None:
    """Emit tile coordinate decode and causal KV-block bounds for 1-CTA or 2-CTA."""
    if cfg.is_2cta:
        if cfg.USE_CLC:
            if cfg.ATTN_LPT:
                w("h = work_tile.coord[0] // I32(2)")
                w("cl_q = n_q_cl - I32(1) - work_tile.coord[1]")
            else:
                w("cl_q = n_q_cl - I32(1) - (work_tile.coord[0] // I32(2))")
                w("h = work_tile.coord[1]")
        else:
            if cfg.ATTN_LPT:
                w("h = bidx // I32(2)")
                w("cl_q = n_q_cl - I32(1) - bidy")
            else:
                w("cl_q = n_q_cl - I32(1) - (bidx // I32(2))")
                w("h = bidy")
        w("kv_h = h // (h_q // h_kv)")
        w("q0_cl_tile = cl_q * I32(2)")
        w("q1_cl_tile = q0_cl_tile + I32(1)")
        w("q0_o_tile = q0_cl_tile * I32(2) + cta_rank")
        w("q1_o_tile = q1_cl_tile * I32(2) + cta_rank")
        w("q_start_cl = cl_q * I32(512)")
        w("q_last_cl = cutlass.min(q_start_cl + I32(512), t_len) - I32(1)")
        w("k_hi = cutlass.min(q_offset + q_last_cl, tkv - I32(1))")
        w("kb_end = (k_hi // I32(BS)) + I32(1) if k_hi >= I32(0) else I32(0)")
        w("k_lo = (q_offset + q_start_cl - window + I32(1)) if window > I32(0) else I32(0)")
        w("if k_lo < I32(0):")
        with w.block():
            w("k_lo = I32(0)")
        w("kb_start = k_lo // I32(BS)")
        w("n_it = kb_end - kb_start")
        for nm in ("cl_q", "h", "kv_h", "q0_cl_tile", "q1_cl_tile", "q0_o_tile", "q1_o_tile", "q_start_cl", "kb_start", "n_it"):
            w(f"{nm} = cute.arch.make_warp_uniform({nm})")
        return

    if cfg.USE_CLC:
        if cfg.ATTN_LPT:
            w("h = work_tile.coord[0]")
            w("cta_q = n_q_cta - I32(1) - work_tile.coord[1]")
        else:
            w("cta_q = n_q_cta - I32(1) - work_tile.coord[0]")
            w("h = work_tile.coord[1]")
    else:
        if cfg.ATTN_LPT:
            w("h = bidx")
            w("cta_q = n_q_cta - I32(1) - bidy")
        else:
            w("cta_q = n_q_cta - I32(1) - bidx")
            w("h = bidy")
    if cfg.PACK_GQA:
        w("gqa = h_q // h_kv")
        w("kv_h = h")
        w("q0_tile = cta_q * I32(2)")
        w("q1_tile = q0_tile + I32(1)")
        w("q_start_cta = (cta_q * I32(256)) // gqa")
        w("q_last_cta = cutlass.min((cta_q * I32(256) + I32(255)) // gqa, t_len - I32(1))")
    else:
        w("kv_h = h // (h_q // h_kv)")
        w("q0_tile = cta_q * I32(2)")
        w("q1_tile = q0_tile + I32(1)")
        w("q_start_cta = cta_q * I32(256)")
        w("q_last_cta = cutlass.min(q_start_cta + I32(256), t_len) - I32(1)")
    w("k_hi = cutlass.min(q_offset + q_last_cta, tkv - I32(1))")
    w("kb_end = (k_hi // I32(BS)) + I32(1) if k_hi >= I32(0) else I32(0)")
    w("k_lo = (q_offset + q_start_cta - window + I32(1)) if window > I32(0) else I32(0)")
    w("if k_lo < I32(0):")
    with w.block():
        w("k_lo = I32(0)")
    w("kb_start = k_lo // I32(BS)")
    w("n_it = kb_end - kb_start")
    if cfg.ATTN_V2:
        for nm in ("cta_q", "h", "kv_h", "q0_tile", "q1_tile", "q_start_cta", "kb_start", "n_it"):
            w(f"{nm} = cute.arch.make_warp_uniform({nm})")


def _emit_chunked_softmax_p_store(w, cfg: StagedCfg, *, force_inplace_gather: bool = False) -> None:
    """Emit the 32-col chunked exp2 + BF16 pack + TMEM store loop shared by split and unified softmax."""
    order = cfg.order
    bm = cfg.bm_sym
    if order.row_sum == "thread_chain+quad":
        w("q0 = F32(0.0)")
        w("q1 = F32(0.0)")
        w("q2 = F32(0.0)")
        w("q3 = F32(0.0)")
    else:
        w("tile_sum = F32(0.0)")
    if cfg.COMPACT_B128:
        w("for ch in range(0, BS // 32, 1, unroll=1):")
        with w.block():
            if force_inplace_gather or order.exp != "hardware":
                w("_row_softmax_gather_chunk32_inplace(row_s, ch)")
                src_ch = "row_s"
            else:
                w("_row_softmax_gather_chunk32(row_s, chunk_s, ch)")
                src_ch = "chunk_s"
            if order.exp == "fma_emu_f32x2":
                w(f"if (ch >= I32(1)) and (ch <= I32({cfg.BS // 32 - 2})):")
                with w.block():
                    if order.row_sum == "thread_chain+quad":
                        w(f"q0, q1, q2, q3 = _row_softmax_exp_sum_pack_chunk32({src_ch}, row_p_ch_u32, eff_max, q0, q1, q2, q3, log2_scale, 0, 0)")
                    else:
                        w(f"tile_sum = _row_softmax_exp_sum_pack_chunk32({src_ch}, row_p_ch_u32, eff_max, tile_sum, log2_scale, 0, 0)")
                w("else:")
                with w.block():
                    if order.row_sum == "thread_chain+quad":
                        w(f"q0, q1, q2, q3 = _row_softmax_exp_sum_pack_chunk32_hw({src_ch}, row_p_ch_u32, eff_max, q0, q1, q2, q3, log2_scale, 0, 0)")
                    else:
                        w(f"tile_sum = _row_softmax_exp_sum_pack_chunk32_hw({src_ch}, row_p_ch_u32, eff_max, tile_sum, log2_scale, 0, 0)")
            elif order.row_sum == "thread_chain+quad":
                w(f"q0, q1, q2, q3 = _row_softmax_exp_sum_pack_chunk32({src_ch}, row_p_ch_u32, eff_max, q0, q1, q2, q3, log2_scale, 0, 0)")
            else:
                w(f"tile_sum = _row_softmax_exp_sum_pack_chunk32({src_ch}, row_p_ch_u32, eff_max, tile_sum, log2_scale, 0, 0)")
            w(f"tP_sub = cute.local_tile(tP_view, ({bm}, 32), (0, ch))")
            w("cute.copy(tiled_st_p, tP_ch_reg, thr_st_p.partition_D(tP_sub))")
    else:
        if order.exp == "fma_emu_f32x2":
            n_ch = cfg.BS // 32
            for ch_i in range(n_ch):
                use_emu = (1 <= ch_i <= n_ch - 2) if n_ch >= 4 else (ch_i == 0)
                fn_ch = "_row_softmax_exp_sum_pack_chunk32" if use_emu else "_row_softmax_exp_sum_pack_chunk32_hw"
                if order.row_sum == "thread_chain+quad":
                    w(f"q0, q1, q2, q3 = {fn_ch}(row_s, row_p_ch_u32, eff_max, q0, q1, q2, q3, log2_scale, {ch_i * 32}, 0)")
                else:
                    w(f"tile_sum = {fn_ch}(row_s, row_p_ch_u32, eff_max, tile_sum, log2_scale, {ch_i * 32}, 0)")
                w(f"tP_sub = cute.local_tile(tP_view, ({bm}, 32), (0, {ch_i}))")
                w("cute.copy(tiled_st_p, tP_ch_reg, thr_st_p.partition_D(tP_sub))")
        else:
            w("for ch in cutlass.range_constexpr(BS // 32):")
            with w.block():
                if order.row_sum == "thread_chain+quad":
                    w("q0, q1, q2, q3 = _row_softmax_exp_sum_pack_chunk32(row_s, row_p_ch_u32, eff_max, q0, q1, q2, q3, log2_scale, ch * 32, 0)")
                else:
                    w("tile_sum = _row_softmax_exp_sum_pack_chunk32(row_s, row_p_ch_u32, eff_max, tile_sum, log2_scale, ch * 32, 0)")
                w(f"tP_sub = cute.local_tile(tP_view, ({bm}, 32), (0, ch))")
                w("cute.copy(tiled_st_p, tP_ch_reg, thr_st_p.partition_D(tP_sub))")


def _emit_clc_loop_open(w, cfg: StagedCfg) -> None:
    if cfg.USE_CLC:
        w(f"clc_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, {cfg.clc_st_sym})")
        w("work_tile = tile_sched.first_tile()")
        w("while work_tile.valid:")
    else:
        w("for _tile_once in cutlass.range_constexpr(1):")


def _emit_clc_loop_tail(w, cfg: StagedCfg) -> None:
    if cfg.USE_CLC:
        w("clc_pipe.consumer_wait(clc_cons)")
        w(f"work_tile = tile_sched.tile_from_response({cfg.clc_resp_expr})")
        w("clc_pipe.consumer_release(clc_cons)")
        w("clc_cons.advance()")


def emit_unified_softmax_wgs(w, cfg: StagedCfg) -> None:
    """Emit ONE shared Softmax body for WG0 (warps 0..3) and WG1 (warps 4..7), halving I-cache footprint."""
    bm = cfg.bm_sym
    w("# ---- Roles: Unified Softmax Warpgroups 0 & 1 (warps 0..7, 2x128 thr, single shared code body)")
    w("sm_wg = cute.arch.make_warp_uniform(warp_idx >> I32(2))")
    w("lane_row = tidx - sm_wg * I32(128)")
    w("ld_s_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32, tcgen05.Pack.NONE), F32)")
    w("st_p_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x16, tcgen05.Unpack.NONE), BF16)")
    w("tS_view = cute.make_tensor(tmem_ptr + sm_wg * I32(128), tStS0[(None, None), 0, 0].layout)")
    w(f"tP_view = cute.recast_tensor(cute.local_tile(tS_view, ({bm}, BS // 2), (0, 1)), BF16)")
    w("tiled_ld_s = tcgen05.make_tmem_copy(ld_s_atom, tStS0[(None, None), 0, 0])")
    if cfg.ATTN_V2 or not cfg.is_2cta:
        w(f"tP_c0_ref = cute.local_tile(cute.recast_tensor(cute.local_tile(tStS0[(None, None), 0, 0], ({bm}, BS // 2), (0, 1)), BF16), ({bm}, 32), (0, 0))")
        w("tiled_st_p = tcgen05.make_tmem_copy(st_p_atom, tP_c0_ref)")
    else:
        w(f"tP_ref = cute.recast_tensor(cute.local_tile(tStS0[(None, None), 0, 0], ({bm}, BS // 2), (0, 1)), BF16)")
        w("tiled_st_p = tcgen05.make_tmem_copy(st_p_atom, tP_ref)")
    w("thr_ld_s = tiled_ld_s.get_slice(lane_row)")
    w("thr_st_p = tiled_st_p.get_slice(lane_row)")
    w("tS_ld = thr_ld_s.partition_S(tS_view)")
    if cfg.is_2cta and not cfg.ATTN_V2:
        w("tP_st = thr_st_p.partition_D(tP_view)")
    w(f"tS_reg = cute.make_rmem_tensor(thr_ld_s.partition_D(cute.make_identity_tensor(({bm}, BS))).shape, F32)")
    w("row_s = cute.make_tensor(tS_reg.iterator, cute.make_layout((BS,)))")
    if cfg.ATTN_V2 or not cfg.is_2cta:
        w(f"tP_ch_shape = thr_st_p.partition_S(cute.make_identity_tensor(({bm}, 32))).shape")
        if cfg.is_2cta and cfg.COMPACT_B128 and cfg.order.exp == "hardware":
            w("chunk_s = cute.make_rmem_tensor((32,), F32)")
            w("tP_ch_reg = cute.make_tensor(cute.recast_ptr(chunk_s.iterator, dtype=BF16), cute.make_layout(tP_ch_shape))")
            w("row_p_ch_u32 = cute.make_tensor(cute.recast_ptr(chunk_s.iterator, dtype=cutlass.Uint32), cute.make_layout((16,)))")
        else:
            w("tP_ch_reg = cute.make_tensor(cute.recast_ptr(tS_reg.iterator, dtype=BF16), cute.make_layout(tP_ch_shape))")
            w("row_p_ch_u32 = cute.make_tensor(cute.recast_ptr(tS_reg.iterator, dtype=cutlass.Uint32), cute.make_layout((16,)))")
    else:
        w(f"tP_reg = cute.make_rmem_tensor(thr_st_p.partition_S(cute.make_identity_tensor(({bm}, BS))).shape, BF16)")
        w("row_p_u32 = cute.make_tensor(cute.recast_ptr(tP_reg.iterator, dtype=cutlass.Uint32), cute.make_layout((BS // 2,)))")
    w("s_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    w("p_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
    w("corr_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
    w("log2_scale = _mul_rn(scale, F32(LOG2_E))")
    _emit_clc_loop_open(w, cfg)
    with w.block():
        emit_tile_coords_and_bounds(w, cfg)
        if cfg.is_2cta:
            w("q_wg_tok_lo = q_start_cl + sm_wg * I32(256) + cta_rank * I32(128)")
        else:
            w("q_wg_tok_lo = q_start_cta + sm_wg * I32(128)")
        w("if n_it > I32(0):")
        with w.block():
            w(f"q_wg_tok_hi = q_wg_tok_lo + I32({bm} - 1)")
            w(f"is_full_q = (q_wg_tok_lo + I32({bm})) <= t_len")
            w("kb_int_hi = cute.arch.make_warp_uniform(cutlass.min(tkv, q_offset + q_wg_tok_lo + I32(1)) - I32(BS) if is_full_q else I32(-1))")
            w("kb_int_lo = cute.arch.make_warp_uniform((q_offset + q_wg_tok_hi - window + I32(1)) if window > I32(0) else I32(0))")
            w("m_cur = F32(-F32.inf)")
            w("d_cur = F32(0.0)")
            w("for step in range(0, n_it, 1, unroll=1):")
            with w.block():
                w("kb = kb_start + step")
                w("if sm_wg == I32(0):")
                with w.block():
                    w("s0_pipe.consumer_wait(s_cons)")
                w("else:")
                with w.block():
                    w("s1_pipe.consumer_wait(s_cons)")
                w("cute.copy(tiled_ld_s, tS_ld, tS_reg)")
                w("if cutlass.const_expr(not allow_racy):")
                with w.block():
                    w("cute.arch.fence_view_async_tmem_load()")
                w("if sm_wg == I32(0):")
                with w.block():
                    w("s0_pipe.consumer_release(s_cons)")
                w("else:")
                with w.block():
                    w("s1_pipe.consumer_release(s_cons)")
                w("s_cons.advance()")
                if not cfg.scale_in_exp:
                    if cfg.ATTN_V2 or not cfg.is_2cta:
                        w("ls_pair = (log2_scale, log2_scale)")
                        w("for c in cutlass.range_constexpr(0, BS, 2):")
                        with w.block():
                            w("s0, s1 = cute.arch.mul_packed_f32x2((row_s[c], row_s[c + 1]), ls_pair, rnd='rn')")
                            w("row_s[c] = s0")
                            w("row_s[c + 1] = s1")
                    else:
                        w("for c in cutlass.range_constexpr(BS):")
                        with w.block():
                            w("row_s[c] = _mul_rn(row_s[c], log2_scale)")
                w("kb_base = kb * I32(BS)")
                w("is_interior = cute.arch.make_warp_uniform((kb_base >= kb_int_lo) and (kb_base <= kb_int_hi))")
                w("if not is_interior:")
                with w.block():
                    w("qi_m = q_wg_tok_lo + lane_row")
                    w("q_pos_m = q_offset + qi_m")
                    w("k_hi_m = cutlass.min(q_pos_m, tkv - I32(1)) if qi_m < t_len else I32(-1)")
                    w("k_lo_m = cutlass.max(I32(0), q_pos_m - window + I32(1)) if window > I32(0) else I32(0)")
                    w("k_vlen_m = cutlass.Uint32(cutlass.max(I32(0), k_hi_m - k_lo_m + I32(1)))")
                    w("kb_rel = kb_base - k_lo_m")
                    w("for c in cutlass.range_constexpr(BS):")
                    with w.block():
                        w("ok_c = cutlass.Uint32(kb_rel + I32(c)) < k_vlen_m")
                        w("row_s[c] = cutlass.select_(ok_c, row_s[c], -F32.inf)")
                if cfg.ATTN_V2 or not cfg.is_2cta:
                    w("m_cur, eff_max, rho, has_valid, do_rescale = _row_softmax_max_rho(row_s, m_cur, log2_scale)")
                    w("if step > I32(0):")
                    with w.block():
                        w("if sm_wg == I32(0):")
                        with w.block():
                            w("corr0_pipe.producer_acquire(corr_prod)")
                            w("sCorr0[lane_row] = cutlass.select_(do_rescale, rho, F32(-1.0))")
                            w("corr0_pipe.producer_commit(corr_prod)")
                        w("else:")
                        with w.block():
                            w("corr1_pipe.producer_acquire(corr_prod)")
                            w("sCorr1[lane_row] = cutlass.select_(do_rescale, rho, F32(-1.0))")
                            w("corr1_pipe.producer_commit(corr_prod)")
                        w("corr_prod.advance()")
                    w("if sm_wg == I32(0):")
                    with w.block():
                        w("p0_pipe.producer_acquire(p_prod)")
                    w("else:")
                    with w.block():
                        w("p1_pipe.producer_acquire(p_prod)")
                    _emit_chunked_softmax_p_store(w, cfg, force_inplace_gather=(not cfg.is_2cta))
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_view_async_tmem_store()")
                    w("if sm_wg == I32(0):")
                    with w.block():
                        w("p0_pipe.producer_commit(p_prod)")
                    w("else:")
                    with w.block():
                        w("p1_pipe.producer_commit(p_prod)")
                    w("p_prod.advance()")
                    if cfg.order.row_sum == "thread_chain+quad":
                        w("d_cur = _row_softmax_finish_denom(q0, q1, q2, q3, rho, d_cur, has_valid)")
                    else:
                        w("d_cur = _row_softmax_finish_denom(tile_sum, rho, d_cur, has_valid)")
                else:
                    w("m_cur, d_cur, rho, do_rescale = _row_softmax_block(row_s, row_s, m_cur, d_cur, log2_scale)")
                    w("if step > I32(0):")
                    with w.block():
                        w("if sm_wg == I32(0):")
                        with w.block():
                            w("corr0_pipe.producer_acquire(corr_prod)")
                            w("sCorr0[lane_row] = cutlass.select_(do_rescale, rho, F32(-1.0))")
                            w("corr0_pipe.producer_commit(corr_prod)")
                        w("else:")
                        with w.block():
                            w("corr1_pipe.producer_acquire(corr_prod)")
                            w("sCorr1[lane_row] = cutlass.select_(do_rescale, rho, F32(-1.0))")
                            w("corr1_pipe.producer_commit(corr_prod)")
                        w("corr_prod.advance()")
                    w("for c in cutlass.range_constexpr(BS // 2):")
                    with w.block():
                        w("row_p_u32[c] = _cvt_bf16x2(row_s[c * 2], row_s[c * 2 + 1])")
                    w("if sm_wg == I32(0):")
                    with w.block():
                        w("p0_pipe.producer_acquire(p_prod)")
                    w("else:")
                    with w.block():
                        w("p1_pipe.producer_acquire(p_prod)")
                    w("cute.copy(tiled_st_p, tP_reg, tP_st)")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_view_async_tmem_store()")
                    w("if sm_wg == I32(0):")
                    with w.block():
                        w("p0_pipe.producer_commit(p_prod)")
                    w("else:")
                    with w.block():
                        w("p1_pipe.producer_commit(p_prod)")
                    w("p_prod.advance()")
            w("qi_out = q_wg_tok_lo + lane_row")
            w("if qi_out < t_len:")
            with w.block():
                w("lse[qi_out, h] = _row_softmax_finish_lse(m_cur, d_cur, log2_scale)")
            w("if sm_wg == I32(0):")
            with w.block():
                w("corr0_pipe.producer_acquire(corr_prod)")
                w("sCorr0[lane_row] = d_cur")
                w("corr0_pipe.producer_commit(corr_prod)")
            w("else:")
            with w.block():
                w("corr1_pipe.producer_acquire(corr_prod)")
                w("sCorr1[lane_row] = d_cur")
                w("corr1_pipe.producer_commit(corr_prod)")
            w("corr_prod.advance()")
        w("else:")
        with w.block():
            w("qi_z = q_wg_tok_lo + lane_row")
            w("if qi_z < t_len:")
            with w.block():
                w("lse[qi_z, h] = F32(-F32.inf)")
        _emit_clc_loop_tail(w, cfg)
    w("if sm_wg == I32(0):")
    with w.block():
        w("p0_pipe.producer_tail(p_prod)")
        w("corr0_pipe.producer_tail(corr_prod)")
    w("else:")
    with w.block():
        w("p1_pipe.producer_tail(p_prod)")
        w("corr1_pipe.producer_tail(corr_prod)")


def emit_split_softmax_wg(w, cfg: StagedCfg, qi: int) -> None:
    """Emit per-WG Softmax body for 1-CTA when ``UNIFIED_SOFTMAX=False`` (including PACK_GQA)."""
    cond = "if warp_idx < 4:" if qi == 0 else "else:"
    row_off = "tidx" if qi == 0 else "(tidx - I32(128))"
    q_add = "I32(0)" if qi == 0 else "I32(128)"
    w(f"# ---- Role: Softmax Warpgroup {qi} (warps {qi*4}..{qi*4+3}, 192 regs)")
    w(cond)
    with w.block():
        w("ld_s_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32, tcgen05.Pack.NONE), F32)")
        w("st_p_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x16, tcgen05.Unpack.NONE), BF16)")
        w(f"tS_view = tStS{qi}[(None, None), 0, 0]")
        w("tP_view = cute.recast_tensor(cute.local_tile(tS_view, (BM, BS // 2), (0, 1)), BF16)")
        w("tiled_ld_s = tcgen05.make_tmem_copy(ld_s_atom, tS_view)")
        if cfg.ATTN_V2:
            w("tP_c0 = cute.local_tile(tP_view, (BM, 32), (0, 0))")
            w("tiled_st_p = tcgen05.make_tmem_copy(st_p_atom, tP_c0)")
        else:
            w("tiled_st_p = tcgen05.make_tmem_copy(st_p_atom, tP_view)")
        w(f"lane_row = {row_off}")
        w("thr_ld_s = tiled_ld_s.get_slice(lane_row)")
        w("thr_st_p = tiled_st_p.get_slice(lane_row)")
        w("tS_ld = thr_ld_s.partition_S(tS_view)")
        if not cfg.ATTN_V2:
            w("tP_st = thr_st_p.partition_D(tP_view)")
        w("tS_reg = cute.make_rmem_tensor(thr_ld_s.partition_D(cute.make_identity_tensor((BM, BS))).shape, F32)")
        w("row_s = cute.make_tensor(tS_reg.iterator, cute.make_layout((BS,)))")
        if cfg.ATTN_V2:
            w("tP_ch_shape = thr_st_p.partition_S(cute.make_identity_tensor((BM, 32))).shape")
            if cfg.COMPACT_B128 and cfg.order.exp == "hardware":
                w("chunk_s = cute.make_rmem_tensor((32,), F32)")
                w("tP_ch_reg = cute.make_tensor(cute.recast_ptr(chunk_s.iterator, dtype=BF16), cute.make_layout(tP_ch_shape))")
                w("row_p_ch_u32 = cute.make_tensor(cute.recast_ptr(chunk_s.iterator, dtype=cutlass.Uint32), cute.make_layout((16,)))")
            else:
                w("tP_ch_reg = cute.make_tensor(cute.recast_ptr(tS_reg.iterator, dtype=BF16), cute.make_layout(tP_ch_shape))")
                w("row_p_ch_u32 = cute.make_tensor(cute.recast_ptr(tS_reg.iterator, dtype=cutlass.Uint32), cute.make_layout((16,)))")
        else:
            w("tP_reg = cute.make_rmem_tensor(thr_st_p.partition_S(cute.make_identity_tensor((BM, BS))).shape, BF16)")
            w("row_p_u32 = cute.make_tensor(cute.recast_ptr(tP_reg.iterator, dtype=cutlass.Uint32), cute.make_layout((BS // 2,)))")
        if cfg.PACK_GQA:
            w("q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
        w("s_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
        w("p_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
        w("corr_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
        w("log2_scale = _mul_rn(scale, F32(LOG2_E))")
        _emit_clc_loop_open(w, cfg)
        with w.block():
            emit_tile_coords_and_bounds(w, cfg)
            if cfg.ATTN_V2 and not cfg.PACK_GQA:
                w("if n_it > I32(0):")
            else:
                if cfg.PACK_GQA:
                    w(f"flat_r = cta_q * I32(256) + {q_add} + lane_row")
                    w("qi = flat_r // gqa")
                    w("h_full = kv_h * gqa + (flat_r - qi * gqa)")
                    w(f"q_wg_tok_lo = (cta_q * I32(256) + {q_add}) // gqa")
                    w(f"q_wg_tok_hi = (cta_q * I32(256) + {q_add} + I32(BM - 1)) // gqa")
                    w("is_full_q = q_wg_tok_hi < t_len")
                else:
                    w(f"qi = q_start_cta + {q_add} + lane_row")
                    w("h_full = h")
                    w(f"q_wg_tok_lo = q_start_cta + {q_add}")
                    w("q_wg_tok_hi = q_wg_tok_lo + I32(BM - 1)")
                    w("is_full_q = (q_wg_tok_lo + I32(BM)) <= t_len")
                w("q_pos = q_offset + qi")
                w("k_hi_row = cutlass.min(q_pos, tkv - I32(1)) if qi < t_len else I32(-1)")
                w("k_lo_row = (q_pos - window + I32(1)) if window > I32(0) else I32(0)")
                w("if k_lo_row < I32(0):")
                with w.block():
                    w("k_lo_row = I32(0)")
                if cfg.ATTN_V2:
                    w("k_valid_len = cutlass.Uint32(cutlass.max(I32(0), k_hi_row - k_lo_row + I32(1)))")
                    w("kb_int_hi = cute.arch.make_warp_uniform(cutlass.min(tkv, q_offset + q_wg_tok_lo + I32(1)) - I32(BS) if is_full_q else I32(-1))")
                    w("kb_int_lo = cute.arch.make_warp_uniform((q_offset + q_wg_tok_hi - window + I32(1)) if window > I32(0) else I32(0))")
                w("m_cur = F32(-F32.inf)")
                w("d_cur = F32(0.0)")
                w("if n_it > I32(0):")
            with w.block():
                if cfg.ATTN_V2 and not cfg.PACK_GQA:
                    w(f"q_wg_tok_lo = q_start_cta + {q_add}")
                    w("q_wg_tok_hi = q_wg_tok_lo + I32(BM - 1)")
                    w("is_full_q = (q_wg_tok_lo + I32(BM)) <= t_len")
                    w("kb_int_hi = cute.arch.make_warp_uniform(cutlass.min(tkv, q_offset + q_wg_tok_lo + I32(1)) - I32(BS) if is_full_q else I32(-1))")
                    w("kb_int_lo = cute.arch.make_warp_uniform((q_offset + q_wg_tok_hi - window + I32(1)) if window > I32(0) else I32(0))")
                    w("m_cur = F32(-F32.inf)")
                    w("d_cur = F32(0.0)")
                if cfg.PACK_GQA:
                    w(f"q{qi}_pipe.producer_acquire(q_prod)")
                    w("for d_blk in range(0, BD // 16, 1, unroll=1):")
                    with w.block():
                        w("for d_in in cutlass.range_constexpr(16):")
                        with w.block():
                            w("d_col = d_blk * I32(16) + I32(d_in)")
                            w("qv = q[qi, h_full * I32(BD) + d_col] if qi < t_len else BF16(0.0)")
                            if cfg.BD == 128:
                                w(f"sQ{qi}[((lane_row, I32(d_in)), 0, (d_blk % I32(4), d_blk // I32(4)), 0)] = qv")
                            else:
                                w(f"sQ{qi}[((lane_row, I32(d_in)), 0, d_blk, 0)] = qv")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_proxy('async.shared', space='cta')")
                    w(f"q{qi}_pipe.producer_commit(q_prod)")
                    w("q_prod.advance()")
                w("for step in range(0, n_it, 1, unroll=1):")
                with w.block():
                    w("kb = kb_start + step")
                    w(f"s{qi}_pipe.consumer_wait(s_cons)")
                    w("cute.copy(tiled_ld_s, tS_ld, tS_reg)")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_view_async_tmem_load()")
                    w(f"s{qi}_pipe.consumer_release(s_cons)")
                    w("s_cons.advance()")
                    if not cfg.scale_in_exp:
                        if cfg.ATTN_V2:
                            w("ls_pair = (log2_scale, log2_scale)")
                            w("for c in cutlass.range_constexpr(0, BS, 2):")
                            with w.block():
                                w("s0, s1 = cute.arch.mul_packed_f32x2((row_s[c], row_s[c + 1]), ls_pair, rnd='rn')")
                                w("row_s[c] = s0")
                                w("row_s[c + 1] = s1")
                        else:
                            w("for c in cutlass.range_constexpr(BS):")
                            with w.block():
                                w("row_s[c] = _mul_rn(row_s[c], log2_scale)")
                    w("kb_base = kb * I32(BS)")
                    if cfg.ATTN_V2:
                        w("is_interior = cute.arch.make_warp_uniform((kb_base >= kb_int_lo) and (kb_base <= kb_int_hi))")
                    else:
                        w("kb_end_col = kb_base + I32(BS)")
                        w("is_interior = is_full_q and (kb_end_col <= tkv) and (kb_end_col - I32(1) <= q_offset + q_wg_tok_lo) and (window <= I32(0) or kb_base >= q_offset + q_wg_tok_hi - window + I32(1))")
                    w("if not is_interior:")
                    with w.block():
                        if cfg.ATTN_V2:
                            if not cfg.PACK_GQA:
                                w(f"qi_m = q_start_cta + {q_add} + lane_row")
                                w("q_pos_m = q_offset + qi_m")
                                w("k_hi_m = cutlass.min(q_pos_m, tkv - I32(1)) if qi_m < t_len else I32(-1)")
                                w("k_lo_m = cutlass.max(I32(0), q_pos_m - window + I32(1)) if window > I32(0) else I32(0)")
                                w("k_vlen_m = cutlass.Uint32(cutlass.max(I32(0), k_hi_m - k_lo_m + I32(1)))")
                                w("kb_rel = kb_base - k_lo_m")
                                w("for c in cutlass.range_constexpr(BS):")
                                with w.block():
                                    w("ok_c = cutlass.Uint32(kb_rel + I32(c)) < k_vlen_m")
                                    w("row_s[c] = cutlass.select_(ok_c, row_s[c], -F32.inf)")
                            else:
                                w("kb_rel = kb_base - k_lo_row")
                                w("for c in cutlass.range_constexpr(BS):")
                                with w.block():
                                    w("ok_c = cutlass.Uint32(kb_rel + I32(c)) < k_valid_len")
                                    w("row_s[c] = cutlass.select_(ok_c, row_s[c], -F32.inf)")
                        else:
                            w("for c in cutlass.range_constexpr(BS):")
                            with w.block():
                                w("kj = kb_base + I32(c)")
                                w("ok_c = (kj >= k_lo_row) & (kj <= k_hi_row)")
                                w("row_s[c] = cutlass.select_(ok_c, row_s[c], -F32.inf)")
                    if cfg.ATTN_V2:
                        w("m_cur, eff_max, rho, has_valid, do_rescale = _row_softmax_max_rho(row_s, m_cur, log2_scale)")
                        w("if step > I32(0):")
                        with w.block():
                            w(f"corr{qi}_pipe.producer_acquire(corr_prod)")
                            w(f"sCorr{qi}[lane_row] = cutlass.select_(do_rescale, rho, F32(-1.0))")
                            w(f"corr{qi}_pipe.producer_commit(corr_prod)")
                            w("corr_prod.advance()")
                        w(f"p{qi}_pipe.producer_acquire(p_prod)")
                        _emit_chunked_softmax_p_store(w, cfg, force_inplace_gather=False)
                        w("if cutlass.const_expr(not allow_racy):")
                        with w.block():
                            w("cute.arch.fence_view_async_tmem_store()")
                        w(f"p{qi}_pipe.producer_commit(p_prod)")
                        w("p_prod.advance()")
                        if cfg.order.row_sum == "thread_chain+quad":
                            w("d_cur = _row_softmax_finish_denom(q0, q1, q2, q3, rho, d_cur, has_valid)")
                        else:
                            w("d_cur = _row_softmax_finish_denom(tile_sum, rho, d_cur, has_valid)")
                    else:
                        w("m_cur, d_cur, rho, do_rescale = _row_softmax_block(row_s, row_s, m_cur, d_cur, log2_scale)")
                        w("if step > I32(0):")
                        with w.block():
                            w(f"corr{qi}_pipe.producer_acquire(corr_prod)")
                            w(f"sCorr{qi}[lane_row] = cutlass.select_(do_rescale, rho, F32(-1.0))")
                            w(f"corr{qi}_pipe.producer_commit(corr_prod)")
                            w("corr_prod.advance()")
                        w("for c in cutlass.range_constexpr(BS // 2):")
                        with w.block():
                            w("row_p_u32[c] = _cvt_bf16x2(row_s[c * 2], row_s[c * 2 + 1])")
                        w(f"p{qi}_pipe.producer_acquire(p_prod)")
                        w("cute.copy(tiled_st_p, tP_reg, tP_st)")
                        w("if cutlass.const_expr(not allow_racy):")
                        with w.block():
                            w("cute.arch.fence_view_async_tmem_store()")
                        w(f"p{qi}_pipe.producer_commit(p_prod)")
                        w("p_prod.advance()")
                if cfg.ATTN_V2 and not cfg.PACK_GQA:
                    w(f"qi_out = q_start_cta + {q_add} + lane_row")
                    w("if qi_out < t_len:")
                    with w.block():
                        w("lse[qi_out, h] = _row_softmax_finish_lse(m_cur, d_cur, log2_scale)")
                else:
                    w("if qi < t_len:")
                    with w.block():
                        w("lse[qi, h_full] = _row_softmax_finish_lse(m_cur, d_cur, log2_scale)")
                w(f"corr{qi}_pipe.producer_acquire(corr_prod)")
                w(f"sCorr{qi}[lane_row] = d_cur")
                w(f"corr{qi}_pipe.producer_commit(corr_prod)")
                w("corr_prod.advance()")
            w("else:")
            with w.block():
                if cfg.ATTN_V2 and not cfg.PACK_GQA:
                    w(f"qi_z = q_start_cta + {q_add} + lane_row")
                    w("if qi_z < t_len:")
                    with w.block():
                        w("lse[qi_z, h] = F32(-F32.inf)")
                else:
                    w("if qi < t_len:")
                    with w.block():
                        w("lse[qi, h_full] = F32(-F32.inf)")
            _emit_clc_loop_tail(w, cfg)
        w(f"p{qi}_pipe.producer_tail(p_prod)")
        w(f"corr{qi}_pipe.producer_tail(corr_prod)")
        if cfg.PACK_GQA:
            w(f"q{qi}_pipe.producer_tail(q_prod)")


def emit_correction_wg(w, cfg: StagedCfg) -> None:
    """Emit the Correction & Epilogue Warpgroup (warps 8..11, 72 regs) for 1-CTA or 2-CTA."""
    bm = cfg.bm_sym
    use_v2 = cfg.is_2cta or cfg.ATTN_V2
    if use_v2:
        if cfg.is_2cta:
            w("# ---- Role: Correction & Epilogue Warpgroup (warps 8..11, 128 thr, 2-CTA local TMA sO)")
        else:
            w("# ---- Role: Correction & Epilogue Warpgroup (warps 8..11, 128 thr, 32-col TMEM x32 + f32x2 + 128b sO)")
        w("lane_row = tidx - I32(256)")
        w("ld_o32_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32, tcgen05.Pack.NONE), F32)")
        w("st_o32_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x32, tcgen05.Unpack.NONE), F32)")
        w("tO0_view = tOtO0[(None, None), 0, 0]")
        w("tO1_view = tOtO1[(None, None), 0, 0]")
        w(f"tO0_c0 = cute.local_tile(tO0_view, ({bm}, 32), (0, 0))")
        w("tiled_ld_o32 = tcgen05.make_tmem_copy(ld_o32_atom, tO0_c0)")
        w("tiled_st_o32 = tcgen05.make_tmem_copy(st_o32_atom, tO0_c0)")
        w("thr_ld_o32 = tiled_ld_o32.get_slice(lane_row)")
        w("thr_st_o32 = tiled_st_o32.get_slice(lane_row)")
        w(f"tO_reg32 = cute.make_rmem_tensor(thr_ld_o32.partition_D(cute.make_identity_tensor(({bm}, 32))).shape, F32)")
        w("o_flat32 = cute.make_tensor(tO_reg32.iterator, cute.make_layout((32,)))")
        w("o_u32 = cute.make_tensor(cute.recast_ptr(tO_reg32.iterator, dtype=cutlass.Uint32), cute.make_layout((16,)))")
        w("o_bf16 = cute.make_tensor(cute.recast_ptr(tO_reg32.iterator, dtype=BF16), cute.make_layout((32,)))")
        if cfg.RESCALE_PIPE == "x64":
            w("ld_o64_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x64, tcgen05.Pack.NONE), F32)")
            w("st_o64_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x64, tcgen05.Unpack.NONE), F32)")
            w(f"tO0_c64 = cute.local_tile(tO0_view, ({bm}, 64), (0, 0))")
            w("tiled_ld_o64 = tcgen05.make_tmem_copy(ld_o64_atom, tO0_c64)")
            w("tiled_st_o64 = tcgen05.make_tmem_copy(st_o64_atom, tO0_c64)")
            w("thr_ld_o64 = tiled_ld_o64.get_slice(lane_row)")
            w("thr_st_o64 = tiled_st_o64.get_slice(lane_row)")
            w(f"tO_reg64 = cute.make_rmem_tensor(thr_ld_o64.partition_D(cute.make_identity_tensor(({bm}, 64))).shape, F32)")
            w("o_flat64 = cute.make_tensor(tO_reg64.iterator, cute.make_layout((64,)))")
        elif cfg.RESCALE_PIPE == "prefetch":
            w("ld_o16_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16, tcgen05.Pack.NONE), F32)")
            w("st_o16_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x16, tcgen05.Unpack.NONE), F32)")
            w(f"tO0_c16 = cute.local_tile(tO0_view, ({bm}, 16), (0, 0))")
            w("tiled_ld_o16 = tcgen05.make_tmem_copy(ld_o16_atom, tO0_c16)")
            w("tiled_st_o16 = tcgen05.make_tmem_copy(st_o16_atom, tO0_c16)")
            w("thr_ld_o16 = tiled_ld_o16.get_slice(lane_row)")
            w("thr_st_o16 = tiled_st_o16.get_slice(lane_row)")
            w(f"tO_reg16_a = cute.make_rmem_tensor(thr_ld_o16.partition_D(cute.make_identity_tensor(({bm}, 16))).shape, F32)")
            w(f"tO_reg16_b = cute.make_rmem_tensor(thr_ld_o16.partition_D(cute.make_identity_tensor(({bm}, 16))).shape, F32)")
            w("o_flat16_a = cute.make_tensor(tO_reg16_a.iterator, cute.make_layout((16,)))")
            w("o_flat16_b = cute.make_tensor(tO_reg16_b.iterator, cute.make_layout((16,)))")
    else:
        w("# ---- Role: Correction & Epilogue Warpgroup (warps 8..11, 128 thr, 72 regs, 16-col chunked -> 0 spills)")
        w("lane_row = tidx - I32(256)")
        w("ld_o16_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16, tcgen05.Pack.NONE), F32)")
        w("st_o16_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x16, tcgen05.Unpack.NONE), F32)")
        w("tO0_view = tOtO0[(None, None), 0, 0]")
        w("tO1_view = tOtO1[(None, None), 0, 0]")
        w(f"tO0_c0 = cute.local_tile(tO0_view, ({bm}, 16), (0, 0))")
        w("tiled_ld_o16 = tcgen05.make_tmem_copy(ld_o16_atom, tO0_c0)")
        w("tiled_st_o16 = tcgen05.make_tmem_copy(st_o16_atom, tO0_c0)")
        w("thr_ld_o16 = tiled_ld_o16.get_slice(lane_row)")
        w("thr_st_o16 = tiled_st_o16.get_slice(lane_row)")
        w(f"tO_reg16 = cute.make_rmem_tensor(thr_ld_o16.partition_D(cute.make_identity_tensor(({bm}, 16))).shape, F32)")
        w("o_flat16 = cute.make_tensor(tO_reg16.iterator, cute.make_layout((16,)))")
    if cfg.USE_TMA_O:
        w("corr_bar = pipeline.NamedBarrier(barrier_id=CORR_BAR_ID, num_threads=CORR_BAR_THREADS)")
        if cfg.SO_STAGES == 2:
            w("sO_st0 = cute.slice_(sO, (None, None, 0))")
            w("sO_st1 = cute.slice_(sO, (None, None, 1))")
        else:
            w("sO_2d = cute.slice_(sO, (None, None, 0))")
        if cfg.HOIST_TMA_O:
            w(f"gO_all = cute.local_tile(mO, ({bm}, EPI_N), (None, None, None))")
            w("bSG_sO, bSG_gO = cpasync.tma_partition(tma_o, I32(0), cute.make_layout(1), cute.group_modes(sO, 0, 2), cute.group_modes(gO_all, 0, 2))")
    w("o0_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    w("o1_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    w("corr0_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    w("corr1_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    if cfg.O_INTERIOR_SKIP:
        w("o0_res_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
        w("o1_res_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
    if cfg.SO_ALIAS_SQ:
        w("so_free_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
        w("so_done_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
    _emit_clc_loop_open(w, cfg)
    with w.block():
        emit_tile_coords_and_bounds(w, cfg)
        w("if n_it > I32(0):")
        with w.block():
            w("for step in range(1, n_it, 1, unroll=1):")
            with w.block():
                for qi in (0, 1):
                    if not cfg.O_INTERIOR_SKIP:
                        w(f"o{qi}_pipe.consumer_wait(o{qi}_cons)")
                    w(f"corr{qi}_pipe.consumer_wait(corr{qi}_cons)")
                    w(f"rho_in = sCorr{qi}[lane_row]")
                    w(f"corr{qi}_pipe.consumer_release(corr{qi}_cons)")
                    w(f"corr{qi}_cons.advance()")
                    if use_v2:
                        w("any_res = cute.arch.make_warp_uniform(cute.arch.vote_any_sync(rho_in >= F32(0.0)))")
                    else:
                        w("any_res = cute.arch.vote_any_sync(rho_in >= F32(0.0))")
                    w("if any_res:")
                    with w.block():
                        w("rho_eff = cutlass.select_(rho_in >= F32(0.0), rho_in, F32(1.0))")
                        if use_v2:
                            w("rho_pair = (rho_eff, rho_eff)")
                            if cfg.RESCALE_PIPE == "x64":
                                w("for ch in cutlass.range_constexpr(BD // 64):")
                                with w.block():
                                    w(f"tO_sub = cute.local_tile(tO{qi}_view, ({bm}, 64), (0, ch))")
                                    w("cute.copy(tiled_ld_o64, thr_ld_o64.partition_S(tO_sub), tO_reg64)")
                                    w("if cutlass.const_expr(not allow_racy):")
                                    with w.block():
                                        w("cute.arch.fence_view_async_tmem_load()")
                                    w("for d in cutlass.range_constexpr(0, 64, 2):")
                                    with w.block():
                                        w("v0, v1 = cute.arch.mul_packed_f32x2((o_flat64[d], o_flat64[d + 1]), rho_pair, rnd='rn')")
                                        w("o_flat64[d] = v0")
                                        w("o_flat64[d + 1] = v1")
                                    w("cute.copy(tiled_st_o64, tO_reg64, thr_st_o64.partition_D(tO_sub))")
                                w("if cutlass.const_expr(not allow_racy):")
                                with w.block():
                                    w("cute.arch.fence_view_async_tmem_store()")
                            elif cfg.RESCALE_PIPE == "prefetch":
                                n_ch = cfg.BD // 16
                                w(f"tO_sub0 = cute.local_tile(tO{qi}_view, ({bm}, 16), (0, 0))")
                                w("cute.copy(tiled_ld_o16, thr_ld_o16.partition_S(tO_sub0), tO_reg16_a)")
                                for ch_i in range(n_ch):
                                    cur_reg = "tO_reg16_a" if (ch_i % 2 == 0) else "tO_reg16_b"
                                    cur_flat = "o_flat16_a" if (ch_i % 2 == 0) else "o_flat16_b"
                                    nxt_reg = "tO_reg16_b" if (ch_i % 2 == 0) else "tO_reg16_a"
                                    w("if cutlass.const_expr(not allow_racy):")
                                    with w.block():
                                        w("cute.arch.fence_view_async_tmem_load()")
                                    if ch_i + 1 < n_ch:
                                        w(f"tO_nxt = cute.local_tile(tO{qi}_view, ({bm}, 16), (0, {ch_i + 1}))")
                                        w(f"cute.copy(tiled_ld_o16, thr_ld_o16.partition_S(tO_nxt), {nxt_reg})")
                                    w("for d in cutlass.range_constexpr(0, 16, 2):")
                                    with w.block():
                                        w(f"v0, v1 = cute.arch.mul_packed_f32x2(({cur_flat}[d], {cur_flat}[d + 1]), rho_pair, rnd='rn')")
                                        w(f"{cur_flat}[d] = v0")
                                        w(f"{cur_flat}[d + 1] = v1")
                                    w(f"tO_cur = cute.local_tile(tO{qi}_view, ({bm}, 16), (0, {ch_i}))")
                                    w(f"cute.copy(tiled_st_o16, {cur_reg}, thr_st_o16.partition_D(tO_cur))")
                                w("if cutlass.const_expr(not allow_racy):")
                                with w.block():
                                    w("cute.arch.fence_view_async_tmem_store()")
                            else:
                                w("for ch in cutlass.range_constexpr(BD // 32):")
                                with w.block():
                                    w(f"tO_sub = cute.local_tile(tO{qi}_view, ({bm}, 32), (0, ch))")
                                    w("cute.copy(tiled_ld_o32, thr_ld_o32.partition_S(tO_sub), tO_reg32)")
                                    w("if cutlass.const_expr(not allow_racy):")
                                    with w.block():
                                        w("cute.arch.fence_view_async_tmem_load()")
                                    w("for d in cutlass.range_constexpr(0, 32, 2):")
                                    with w.block():
                                        w("v0, v1 = cute.arch.mul_packed_f32x2((o_flat32[d], o_flat32[d + 1]), rho_pair, rnd='rn')")
                                        w("o_flat32[d] = v0")
                                        w("o_flat32[d + 1] = v1")
                                    w("cute.copy(tiled_st_o32, tO_reg32, thr_st_o32.partition_D(tO_sub))")
                                    w("if cutlass.const_expr(not allow_racy):")
                                    with w.block():
                                        w("cute.arch.fence_view_async_tmem_store()")
                        else:
                            w("for ch in cutlass.range_constexpr(BD // 16):")
                            with w.block():
                                w(f"tO_sub = cute.local_tile(tO{qi}_view, ({bm}, 16), (0, ch))")
                                w("cute.copy(tiled_ld_o16, thr_ld_o16.partition_S(tO_sub), tO_reg16)")
                                w("if cutlass.const_expr(not allow_racy):")
                                with w.block():
                                    w("cute.arch.fence_view_async_tmem_load()")
                                w("for d in cutlass.range_constexpr(16):")
                                with w.block():
                                    w("o_flat16[d] = _mul_rn(o_flat16[d], rho_eff)")
                                w("cute.copy(tiled_st_o16, tO_reg16, thr_st_o16.partition_D(tO_sub))")
                                w("if cutlass.const_expr(not allow_racy):")
                                with w.block():
                                    w("cute.arch.fence_view_async_tmem_store()")
                    if cfg.O_INTERIOR_SKIP:
                        w(f"o{qi}_res_pipe.producer_acquire(o{qi}_res_prod)")
                        w(f"o{qi}_res_pipe.producer_commit(o{qi}_res_prod)")
                        w(f"o{qi}_res_prod.advance()")
                    else:
                        w(f"o{qi}_pipe.consumer_release(o{qi}_cons)")
                        w(f"o{qi}_cons.advance()")
            if cfg.SO_ALIAS_SQ:
                w("so_free_pipe.consumer_wait(so_free_cons)")
            for qi in (0, 1):
                q_add = "I32(0)" if qi == 0 else "I32(128)"
                q_tile_sym = f"q{qi}_o_tile" if cfg.is_2cta else f"q{qi}_tile"
                w(f"o{qi}_pipe.consumer_wait(o{qi}_cons)")
                w(f"corr{qi}_pipe.consumer_wait(corr{qi}_cons)")
                w(f"d_fin = sCorr{qi}[lane_row]")
                w(f"corr{qi}_pipe.consumer_release(corr{qi}_cons)")
                w(f"corr{qi}_cons.advance()")
                w("inv_d = _rcp_rn(d_fin) if d_fin > F32(0.0) else F32(0.0)")
                if cfg.is_2cta and cfg.order.finish == "rcp_rn_mul":
                    w("inv_d_eff = cutlass.select_(d_fin > F32(0.0), inv_d, F32(1.0))")
                    w("inv_pair = (inv_d_eff, inv_d_eff)")
                if cfg.USE_TMA_O:
                    if use_v2:
                        if (not cfg.is_2cta) and cfg.order.finish == "rcp_rn_mul":
                            w("inv_d_eff = cutlass.select_(d_fin > F32(0.0), inv_d, F32(1.0))")
                            w("inv_pair = (inv_d_eff, inv_d_eff)")
                        if cfg.SO_STAGES == 2:
                            n_epi = cfg.BD // cfg.EPI_N
                            for epi_c in range(n_epi):
                                st_idx = (qi * n_epi + epi_c) & 1
                                so_dst = f"sO_st{st_idx}"
                                n_sub = cfg.EPI_N // 32
                                for sub in range(n_sub):
                                    ch = epi_c * n_sub + sub
                                    w(f"tO_sub = cute.local_tile(tO{qi}_view, ({bm}, 32), (0, {ch}))")
                                    w("cute.copy(tiled_ld_o32, thr_ld_o32.partition_S(tO_sub), tO_reg32)")
                                    w("if cutlass.const_expr(not allow_racy):")
                                    with w.block():
                                        w("cute.arch.fence_view_async_tmem_load()")
                                    if epi_c == n_epi - 1 and sub == n_sub - 1:
                                        w(f"o{qi}_pipe.consumer_release(o{qi}_cons)")
                                        w(f"o{qi}_cons.advance()")
                                    w("for d in cutlass.range_constexpr(0, 32, 2):")
                                    with w.block():
                                        if cfg.order.finish == "rcp_rn_mul":
                                            w("v0, v1 = cute.arch.mul_packed_f32x2((o_flat32[d], o_flat32[d + 1]), inv_pair, rnd='rn')")
                                        else:
                                            w("v0 = _div_rn(o_flat32[d], d_fin) if d_fin > F32(0.0) else o_flat32[d]")
                                            w("v1 = _div_rn(o_flat32[d + 1], d_fin) if d_fin > F32(0.0) else o_flat32[d + 1]")
                                        w("o_u32[d // 2] = _cvt_bf16x2(v0, v1)")
                                    w("for v in cutlass.range_constexpr(4):")
                                    with w.block():
                                        w("src_v = cute.make_tensor(cute.local_tile(o_bf16, (8,), (v,)).iterator, cute.make_layout((1, 8)))")
                                        w(f"dst_v = cute.local_tile({so_dst}, (1, 8), (lane_row, {sub * 4} + v))")
                                        w("cute.autovec_copy(src_v, dst_v)")
                                w("if cutlass.const_expr(not allow_racy):")
                                with w.block():
                                    w("cute.arch.fence_proxy('async.shared', space='cta')")
                                w("corr_bar.arrive_and_wait()")
                                w("if warp_idx == 8:")
                                with w.block():
                                    if not cfg.HOIST_TMA_O:
                                        w(f"gO_all = cute.local_tile(mO, ({bm}, EPI_N), (None, None, None))")
                                        w("bSG_sO, bSG_gO = cpasync.tma_partition(tma_o, I32(0), cute.make_layout(1), cute.group_modes(sO, 0, 2), cute.group_modes(gO_all, 0, 2))")
                                    w("with cute.arch.elect_one():")
                                    with w.block():
                                        w(f"cute.copy(tma_o, bSG_sO[(None, {st_idx})], bSG_gO[(None, {q_tile_sym}, {epi_c}, h)])")
                                        w("cute.arch.cp_async_bulk_commit_group()")
                                        wg_n = 0 if (cfg.SO_ALIAS_SQ and qi == 1 and epi_c == n_epi - 1) else 1
                                        w(f"cute.arch.cp_async_bulk_wait_group({wg_n})")
                                w("corr_bar.arrive_and_wait()")
                        else:
                            w("for epi_c in cutlass.range_constexpr(BD // EPI_N):")
                            with w.block():
                                w("for sub in cutlass.range_constexpr(EPI_N // 32):")
                                with w.block():
                                    w("ch = epi_c * (EPI_N // 32) + sub")
                                    w(f"tO_sub = cute.local_tile(tO{qi}_view, ({bm}, 32), (0, ch))")
                                    w("cute.copy(tiled_ld_o32, thr_ld_o32.partition_S(tO_sub), tO_reg32)")
                                    w("if cutlass.const_expr(not allow_racy):")
                                    with w.block():
                                        w("cute.arch.fence_view_async_tmem_load()")
                                    w("for d in cutlass.range_constexpr(0, 32, 2):")
                                    with w.block():
                                        if cfg.order.finish == "rcp_rn_mul":
                                            w("v0, v1 = cute.arch.mul_packed_f32x2((o_flat32[d], o_flat32[d + 1]), inv_pair, rnd='rn')")
                                        else:
                                            w("v0 = _div_rn(o_flat32[d], d_fin) if d_fin > F32(0.0) else o_flat32[d]")
                                            w("v1 = _div_rn(o_flat32[d + 1], d_fin) if d_fin > F32(0.0) else o_flat32[d + 1]")
                                        w("o_u32[d // 2] = _cvt_bf16x2(v0, v1)")
                                    w("for v in cutlass.range_constexpr(4):")
                                    with w.block():
                                        w("src_v = cute.make_tensor(cute.local_tile(o_bf16, (8,), (v,)).iterator, cute.make_layout((1, 8)))")
                                        w("dst_v = cute.local_tile(sO_2d, (1, 8), (lane_row, sub * 4 + v))")
                                        w("cute.autovec_copy(src_v, dst_v)")
                                w("if cutlass.const_expr(not allow_racy):")
                                with w.block():
                                    w("cute.arch.fence_proxy('async.shared', space='cta')")
                                w("corr_bar.arrive_and_wait()")
                                w("if warp_idx == 8:")
                                with w.block():
                                    if not cfg.HOIST_TMA_O:
                                        w(f"gO_all = cute.local_tile(mO, ({bm}, EPI_N), (None, None, None))")
                                        w("bSG_sO, bSG_gO = cpasync.tma_partition(tma_o, I32(0), cute.make_layout(1), cute.group_modes(sO, 0, 2), cute.group_modes(gO_all, 0, 2))")
                                    w("with cute.arch.elect_one():")
                                    with w.block():
                                        w(f"cute.copy(tma_o, bSG_sO[(None, 0)], bSG_gO[(None, {q_tile_sym}, epi_c, h)])")
                                        w("cute.arch.cp_async_bulk_commit_group()")
                                        w("cute.arch.cp_async_bulk_wait_group(0)")
                                w("corr_bar.arrive_and_wait()")
                    else:
                        w("for epi_c in cutlass.range_constexpr(BD // EPI_N):")
                        with w.block():
                            w("for sub in cutlass.range_constexpr(EPI_N // 16):")
                            with w.block():
                                w("ch = epi_c * (EPI_N // 16) + sub")
                                w(f"tO_sub = cute.local_tile(tO{qi}_view, ({bm}, 16), (0, ch))")
                                w("cute.copy(tiled_ld_o16, thr_ld_o16.partition_S(tO_sub), tO_reg16)")
                                w("if cutlass.const_expr(not allow_racy):")
                                with w.block():
                                    w("cute.arch.fence_view_async_tmem_load()")
                                w("for d in cutlass.range_constexpr(16):")
                                with w.block():
                                    if cfg.order.finish == "rcp_rn_mul":
                                        w("v_out = _mul_rn(o_flat16[d], inv_d) if d_fin > F32(0.0) else o_flat16[d]")
                                    else:
                                        w("v_out = _div_rn(o_flat16[d], d_fin) if d_fin > F32(0.0) else o_flat16[d]")
                                    w("sO_2d[lane_row, sub * 16 + d] = BF16(v_out)")
                            w("if cutlass.const_expr(not allow_racy):")
                            with w.block():
                                w("cute.arch.fence_proxy('async.shared', space='cta')")
                            w("corr_bar.arrive_and_wait()")
                            w("if warp_idx == 8:")
                            with w.block():
                                w(f"gO_all = cute.local_tile(mO, ({bm}, EPI_N), (None, None, None))")
                                w("bSG_sO, bSG_gO = cpasync.tma_partition(tma_o, I32(0), cute.make_layout(1), cute.group_modes(sO, 0, 2), cute.group_modes(gO_all, 0, 2))")
                                w("with cute.arch.elect_one():")
                                with w.block():
                                    w(f"cute.copy(tma_o, bSG_sO[(None, 0)], bSG_gO[(None, {q_tile_sym}, epi_c, h)])")
                                    w("cute.arch.cp_async_bulk_commit_group()")
                                    w("cute.arch.cp_async_bulk_wait_group(0)")
                            w("corr_bar.arrive_and_wait()")
                else:
                    if cfg.is_2cta:
                        w(f"qi_row = q_start_cl + I32({qi * 256}) + cta_rank * I32(128) + lane_row")
                        h_sym = "h"
                    else:
                        if cfg.PACK_GQA:
                            w(f"flat_r = cta_q * I32(256) + {q_add} + lane_row")
                            w("qi_row = flat_r // gqa")
                            w("h_full = kv_h * gqa + (flat_r - qi_row * gqa)")
                        else:
                            w(f"qi_row = q_start_cta + {q_add} + lane_row")
                            w("h_full = h")
                        h_sym = "h_full"
                    if use_v2:
                        if (not cfg.is_2cta) and cfg.order.finish == "rcp_rn_mul":
                            w("inv_d_eff = cutlass.select_(d_fin > F32(0.0), inv_d, F32(1.0))")
                            w("inv_pair = (inv_d_eff, inv_d_eff)")
                        w("for ch in cutlass.range_constexpr(BD // 32):")
                        with w.block():
                            w(f"tO_sub = cute.local_tile(tO{qi}_view, ({bm}, 32), (0, ch))")
                            w("cute.copy(tiled_ld_o32, thr_ld_o32.partition_S(tO_sub), tO_reg32)")
                            w("if cutlass.const_expr(not allow_racy):")
                            with w.block():
                                w("cute.arch.fence_view_async_tmem_load()")
                            w("if qi_row < t_len:")
                            with w.block():
                                w("for d in cutlass.range_constexpr(0, 32, 2):")
                                with w.block():
                                    if cfg.order.finish == "rcp_rn_mul":
                                        w("v0, v1 = cute.arch.mul_packed_f32x2((o_flat32[d], o_flat32[d + 1]), inv_pair, rnd='rn')")
                                    else:
                                        w("v0 = _div_rn(o_flat32[d], d_fin) if d_fin > F32(0.0) else o_flat32[d]")
                                        w("v1 = _div_rn(o_flat32[d + 1], d_fin) if d_fin > F32(0.0) else o_flat32[d + 1]")
                                    w(f"o[qi_row, {h_sym} * I32(BD) + I32(ch * 32 + d)] = BF16(v0)")
                                    w(f"o[qi_row, {h_sym} * I32(BD) + I32(ch * 32 + d + 1)] = BF16(v1)")
                    else:
                        w("for ch in cutlass.range_constexpr(BD // 16):")
                        with w.block():
                            w(f"tO_sub = cute.local_tile(tO{qi}_view, ({bm}, 16), (0, ch))")
                            w("cute.copy(tiled_ld_o16, thr_ld_o16.partition_S(tO_sub), tO_reg16)")
                            w("if cutlass.const_expr(not allow_racy):")
                            with w.block():
                                w("cute.arch.fence_view_async_tmem_load()")
                            w("if qi_row < t_len:")
                            with w.block():
                                w("for d in cutlass.range_constexpr(16):")
                                with w.block():
                                    if cfg.order.finish == "rcp_rn_mul":
                                        w("v_out = _mul_rn(o_flat16[d], inv_d) if d_fin > F32(0.0) else o_flat16[d]")
                                    else:
                                        w("v_out = _div_rn(o_flat16[d], d_fin) if d_fin > F32(0.0) else o_flat16[d]")
                                    w(f"o[qi_row, {h_sym} * I32(BD) + I32(ch * 16 + d)] = BF16(v_out)")
                if not (cfg.USE_TMA_O and use_v2 and cfg.SO_STAGES == 2):
                    w(f"o{qi}_pipe.consumer_release(o{qi}_cons)")
                    w(f"o{qi}_cons.advance()")
            if cfg.SO_ALIAS_SQ:
                w("so_free_pipe.consumer_release(so_free_cons)")
                w("so_free_cons.advance()")
                w("so_done_pipe.producer_acquire(so_done_prod)")
                w("so_done_pipe.producer_commit(so_done_prod)")
                w("so_done_prod.advance()")
        w("else:")
        with w.block():
            for qi in (0, 1):
                q_add = "I32(0)" if qi == 0 else "I32(128)"
                if cfg.is_2cta:
                    w(f"qi_row = q_start_cl + I32({qi * 256}) + cta_rank * I32(128) + lane_row")
                    h_sym = "h"
                else:
                    if cfg.PACK_GQA:
                        w(f"flat_r = cta_q * I32(256) + {q_add} + lane_row")
                        w("qi_row = flat_r // gqa")
                        w("h_full = kv_h * gqa + (flat_r - qi_row * gqa)")
                    else:
                        w(f"qi_row = q_start_cta + {q_add} + lane_row")
                        w("h_full = h")
                    h_sym = "h_full"
                w("if qi_row < t_len:")
                with w.block():
                    w("for d in cutlass.range_constexpr(BD):")
                    with w.block():
                        w(f"o[qi_row, {h_sym} * I32(BD) + I32(d)] = BF16(0.0)")
        _emit_clc_loop_tail(w, cfg)
    if cfg.O_INTERIOR_SKIP:
        w("o0_res_pipe.producer_tail(o0_res_prod)")
        w("o1_res_pipe.producer_tail(o1_res_prod)")
    if cfg.SO_ALIAS_SQ:
        w("so_done_pipe.producer_tail(so_done_prod)")
    if cfg.USE_TMA_O:
        w("if warp_idx == 8:")
        with w.block():
            w("with cute.arch.elect_one():")
            with w.block():
                w("cute.arch.cp_async_bulk_wait_group(0)")


__all__ = [
    "StagedCfg",
    "emit_tile_coords_and_bounds",
    "emit_unified_softmax_wgs",
    "emit_split_softmax_wg",
    "emit_correction_wg",
]
