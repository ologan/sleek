# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SM10x ``tcgen05`` attention backward warpgroup role emitters (Layer 5).

Contains the compute warpgroups (``compute_0`` w4..7, ``compute_1`` w8..11) and the
``dq_reduce`` warpgroup (w0..3) TMA bulk reduce-add + SPT semaphore release emitter.
Inline-PTX helpers live in ``ptx.py``.
"""
from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Callable

from ...sm12x.gemm import _W
from .ptx import (
    _SMEM_DESC_HI_SW128,
    emit_bwd_mma_ptx_helpers,
    emit_bwd_ptx_helpers,
    _tcgen05_idesc_bf16,
    emit_persistent_tile_preamble,
)

def emit_compute_wg(
    w: _W,
    *,
    bd: int,
    is_2cta: bool,
    split_p_ds: bool,
    pack_factor: int,
    pack_gqa_5d: bool,
    nondet_dq: bool,
    rmap: dict[str, Any],
    fast_exp2_mode: str = "none",
    fixed_shift_bwd: bool = False,
    causal: bool = True,
    softcap: float = 0.0,
    alibi: bool = False,
    alibi_scale: float = 1.0,
    score_mod: Any = None,
    block_mask: bool = False,
    mask_mod: Any = None,
    doc_mask: bool = False,
    key_mask: bool = False,
    head_bias: bool = False,
    score_bias: bool = False,
    score_bias_grad: bool = False,
    persistent: bool = False,
    emit_tile_coords: Callable[..., None] | None = None,
    qkv_dtype: str = "bfloat16",
) -> None:
    """Emit unified dual-WG compute body (compute_0 on q=0..63, compute_1 on q=64..127).

    v2.4 optimizations:
      - Pre-offset TMEM pointers once per WG (zero runtime ``if warp_id < 8:`` on LDTM/STTM/sDS).
      - Split ``lse_pipe`` / ``dpsum_pipe`` with prefetched 128-bit ``LDS.128`` loads (both
        standard and pre-packed 5D ``PACK_GQA`` read ``sLSE``/``sdPsum`` contiguously!).
      - Warp-leader ``elect_one()`` mbarrier arrivals (8/16 arrivals vs 256/512 -> 32x less contention).
      - Direct 2-CTA ``sdS_xchg`` cluster bulk DMA from ``tidx == 128`` after ``bar_compute``
        (eliminates ``xchg_pipe`` bubble; overlaps 16 KiB DSMEM exchange with S/dK/dP).
      - Opt-in levers: ``fast_exp2_mode`` (``checkerboard`` sub-partition MUFU/FMA
        or ``split25`` interleaved), ``fixed_shift_bwd`` (skips ``sLSE`` loads completely),
        and ``causal=False`` dense support.
    """
    is_f16 = qkv_dtype == "float16"
    qkv_ct = "Float16" if is_f16 else "BFloat16"
    cvt_16x2 = "_cvt_f16x2" if is_f16 else "_cvt_bf16x2"
    t_st_col = rmap["tST"].col_start
    t_dpt_col = rmap["tDPT"].col_start
    t_pt_col = rmap["tPT"].col_start
    t_dst_col = rmap["tDST"].col_start
    t_dk_col = rmap["tDK"].col_start
    t_dv_col = rmap["tDV"].col_start

    w("# Unified compute warpgroup body: wg_id=0 (warps 4..7 -> q=0..63), wg_id=1 (warps 8..11 -> q=64..127)")
    w("wg_id = cute.arch.make_warp_uniform(Int32(0) if warp_id < 8 else Int32(1))")
    w("wg_tid = tidx - Int32(128) if warp_id < 8 else tidx - Int32(256)")
    w("q_col_base = cute.arch.make_warp_uniform(wg_id * Int32(64))")
    w("wg_bf16_col = cute.arch.make_warp_uniform(wg_id * Int32(32))")
    w("bar_compute = pipeline.NamedBarrier(barrier_id=1, num_threads=256)")
    w("ld_32_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32, tcgen05.Pack.NONE), Float32)")
    w(f"st_16_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x16, tcgen05.Unpack.NONE), {qkv_ct})")
    w(f"tST_wg = cute.local_tile(cute.make_tensor(tmem_ptr + (Int32({t_st_col}) + q_col_base), c_ss_fake.layout)[(None, None), 0, 0], (128, 64), (0, 0))")
    w(f"tDPT_wg = cute.local_tile(cute.make_tensor(tmem_ptr + (Int32({t_dpt_col}) + q_col_base), c_ss_fake.layout)[(None, None), 0, 0], (128, 64), (0, 0))")
    w(f"tPT_wg_acc = cute.local_tile(cute.make_tensor(tmem_ptr + (Int32({t_pt_col}) + wg_bf16_col), c_ss_fake.layout)[(None, None), 0, 0], (128, 32), (0, 0))")
    w(f"tDST_wg_acc = cute.local_tile(cute.make_tensor(tmem_ptr + (Int32({t_dst_col}) + wg_bf16_col), c_ss_fake.layout)[(None, None), 0, 0], (128, 32), (0, 0))")
    w(f"tPT_wg = cute.recast_tensor(tPT_wg_acc, {qkv_ct})")
    w(f"tDST_wg = cute.recast_tensor(tDST_wg_acc, {qkv_ct})")
    w("tiled_ld_32 = tcgen05.make_tmem_copy(ld_32_atom, cute.local_tile(tST_wg, (128, 32), (0, 0)))")
    w("tiled_st_16 = tcgen05.make_tmem_copy(st_16_atom, cute.local_tile(tPT_wg, (128, 32), (0, 0)))")
    w("thr_ld_32 = tiled_ld_32.get_slice(wg_tid)")
    w("thr_st_16 = tiled_st_16.get_slice(wg_tid)")
    w("tST_ld0 = thr_ld_32.partition_S(cute.local_tile(tST_wg, (128, 32), (0, 0)))")
    w("tST_ld1 = thr_ld_32.partition_S(cute.local_tile(tST_wg, (128, 32), (0, 1)))")
    w("tDPT_ld0 = thr_ld_32.partition_S(cute.local_tile(tDPT_wg, (128, 32), (0, 0)))")
    w("tDPT_ld1 = thr_ld_32.partition_S(cute.local_tile(tDPT_wg, (128, 32), (0, 1)))")
    w("tPT_st0 = thr_st_16.partition_D(cute.local_tile(tPT_wg, (128, 32), (0, 0)))")
    w("tPT_st1 = thr_st_16.partition_D(cute.local_tile(tPT_wg, (128, 32), (0, 1)))")
    w("tDST_st0 = thr_st_16.partition_D(cute.local_tile(tDST_wg, (128, 32), (0, 0)))")
    w("tDST_st1 = thr_st_16.partition_D(cute.local_tile(tDST_wg, (128, 32), (0, 1)))")
    w("rST_0 = cute.make_rmem_tensor(thr_ld_32.partition_D(cute.make_identity_tensor((128, 32))).shape, Float32)")
    w("rST_1 = cute.make_rmem_tensor(thr_ld_32.partition_D(cute.make_identity_tensor((128, 32))).shape, Float32)")
    w("rDPT_32 = cute.make_rmem_tensor(thr_ld_32.partition_D(cute.make_identity_tensor((128, 32))).shape, Float32)")
    w("bf_shape = thr_st_16.partition_S(cute.make_identity_tensor((128, 32))).shape")
    if split_p_ds:
        w(f"rBF_0 = cute.make_tensor(cute.recast_ptr(rDPT_32.iterator, dtype={qkv_ct}), cute.make_layout(bf_shape))")
        w(f"st0_bf_t = cute.make_tensor(cute.recast_ptr(rST_0.iterator, dtype={qkv_ct}), rBF_0.layout)")
        w(f"st0_bf_flat = cute.make_tensor(cute.recast_ptr(rST_0.iterator, dtype={qkv_ct}), cute.make_layout((32,)))")
        w(f"st1_bf_t = cute.make_tensor(cute.recast_ptr(rST_1.iterator, dtype={qkv_ct}), rBF_0.layout)")
        w(f"st1_bf_flat = cute.make_tensor(cute.recast_ptr(rST_1.iterator, dtype={qkv_ct}), cute.make_layout((32,)))")
    else:
        w(f"rBF_0 = cute.make_rmem_tensor(bf_shape, {qkv_ct})")
        w(f"rBF_1 = cute.make_rmem_tensor(bf_shape, {qkv_ct})")
    w("st0_f = cute.make_tensor(rST_0.iterator, cute.make_layout((32,)))")
    w("st1_f = cute.make_tensor(rST_1.iterator, cute.make_layout((32,)))")
    w("st0_u32 = cute.make_tensor(cute.recast_ptr(rST_0.iterator, dtype=Uint32), cute.make_layout((32,)))")
    w("st1_u32 = cute.make_tensor(cute.recast_ptr(rST_1.iterator, dtype=Uint32), cute.make_layout((32,)))")
    w("dpt_f = cute.make_tensor(rDPT_32.iterator, cute.make_layout((32,)))")
    w("bf0_u32 = cute.make_tensor(cute.recast_ptr(rBF_0.iterator, dtype=Uint32), cute.make_layout((16,)))")
    w("bf0_flat = cute.make_tensor(rBF_0.iterator, cute.make_layout((32,)))")
    if not split_p_ds:
        w("bf1_u32 = cute.make_tensor(cute.recast_ptr(rBF_1.iterator, dtype=Uint32), cute.make_layout((16,)))")
        w("bf1_flat = cute.make_tensor(rBF_1.iterator, cute.make_layout((32,)))")
    # Phase 1 sLSE aliases dpt_f (100% dead in Phase 1 -> 0 extra regs!); Phase 2 sdPsum streams 128-bit LDS.128 via rStat_4 (4 regs -> 0 B stack!)
    w("rStat_4 = cute.make_rmem_tensor((4,), Float32)")
    if doc_mask:
        w("sDocQ = cute.make_tensor(storage.sDocQ.data_ptr(), cute.make_layout((128,)))")
        w("rDoc_4 = cute.make_tensor(cute.recast_ptr(rStat_4.iterator, dtype=Int32), cute.make_layout((4,)))")
    if not is_2cta:
        w("sDS_wg_u32 = Uint32(storage.sDS.data_ptr().toint()) + Uint32(wg_id * Int32(16384))")
        w(f"sDS_wg_ptr = cute.make_ptr({qkv_ct}, sDS_wg_u32, cute.AddressSpace.smem, assumed_align=128)")
        w(f"sDS_wg = cute.make_tensor(cute.recast_ptr(sDS_wg_ptr, ds_half_lay.inner, dtype={qkv_ct}), ds_half_lay.outer)")
    else:
        w("sDS_wg = sDS_dst_2cta")
        w("peer_rank = cta_rank ^ Int32(1)")
        w("local_xchg_u32 = Uint32(storage.sdS_xchg.data_ptr().toint())")
        w("local_ds_half_u32 = Uint32(storage.sDS.data_ptr().toint()) + Uint32(cta_rank * Int32(16384))")
        w("local_rx_mbar_u32 = Uint32(storage.xchg_rx_mbar.data_ptr().toint())")
        w("peer_ds_u32 = _mapa_cluster_u32(local_ds_half_u32, peer_rank)")
        w("peer_rx_mbar_u32 = _mapa_cluster_u32(local_rx_mbar_u32, peer_rank)")
    w("")
    if not fixed_shift_bwd:
        w("lse_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)")
    w("dpsum_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)")
    w("st_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    w("dpt_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    w("pt_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
    w("dst_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
    w("ds_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
    w("dk_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    w("dv_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    pure_softcap = (float(softcap) > 0.0) and (not alibi) and (score_mod is None) and (not score_bias)
    if pure_softcap:
        w(f"scale_inv_cap = sm_scale * Float32({(1.0 / float(softcap))!r})")
    else:
        w("scale_pair = (log2_scale, log2_scale)")
    w("is_epi_warp = cute.arch.make_warp_uniform((warp_id == Int32(4)) or (warp_id == Int32(8)))")
    if fast_exp2_mode == "checkerboard":
        # True SM100 sub-partition checkerboard: warps (4,8), (5,9), (6,10), (7,11) share SMSP 0..3.
        # ((warp_id & 1) ^ wg_id) assigns exactly 1 MUFU warp + 1 FMA warp to EVERY sub-partition!
        w("use_fma_exp2 = cute.arch.make_warp_uniform(((warp_id & Int32(1)) ^ wg_id) == Int32(1))")
    if pack_gqa_5d:
        w("q_full_end = t_len >> Int32(6)")
        w("q_tok_wg_off = cute.arch.make_warp_uniform(wg_id * Int32(32))")
    else:
        w("q_full_end = t_len >> Int32(7)")
    cyclic_qb = bool((not causal) and nondet_dq and (not block_mask))

    has_score_mod = (float(softcap) > 0.0) or bool(alibi) or (score_mod is not None) or bool(score_bias)
    sm_diff = None
    sm_diff_is_one = True
    sm_vars: frozenset[str] = frozenset()
    if score_mod is not None or mask_mod is not None:
        from ....score_mod import (
            Const as _SmConst,
            emit_cute_cond,
            emit_cute_expr,
            emit_cute_expr_pair,
            simplify_score_expr,
            uses_vars,
        )

        if score_mod is not None:
            score_mod, _ = simplify_score_expr(score_mod)
            sm_diff, _ = simplify_score_expr(score_mod.diff_score())
            sm_diff_is_one = isinstance(sm_diff, _SmConst) and sm_diff.val == 1.0
            sm_vars = uses_vars(score_mod) | uses_vars(sm_diff)
        if mask_mod is not None:
            sm_vars = sm_vars | uses_vars(mask_mod)
    need_head = bool(alibi or head_bias or score_bias or ("head" in sm_vars))
    need_q_pos = bool(alibi or score_bias or ("q_pos" in sm_vars))

    if persistent:
        emit_persistent_tile_preamble(w, is_2cta=is_2cta)
    tile_ctx = w.block() if persistent else nullcontext()
    with tile_ctx:
        if persistent and emit_tile_coords is not None:
            emit_tile_coords(need_kv_cta=True, need_hq_start=need_head)
            if pack_factor > 0 and not nondet_dq:
                w("dkv_out_head = h_linear")
            else:
                w("dkv_out_head = h_kv_idx")
        w("ki = k_start + wg_tid")
        w("ki_oob = (ki >= t_len)")
        if key_mask:
            w("ki_safe_km = cutlass.min(ki, t_len - Int32(1))")
            w("ki_oob = ki_oob or (key_mask[batch, ki_safe_km] == Uint8(0))")
            w("k_oob = True")
        else:
            w("k_oob = (k_start + Int32(128)) > t_len")
        if has_score_mod or (mask_mod is not None) or head_bias:
            if "k_pos" in sm_vars:
                w("ki_f = Float32(ki)")
            if "h_q" in sm_vars:
                w("h_q_f = Float32(h_q)")
            if "batch" in sm_vars:
                w("batch_f = Float32(batch)")
            if need_head:
                w("h_cur = h_q_start")
        if score_bias:
            w("sb_b_u = cute.arch.make_warp_uniform(batch // sb_b_div)")
            w("sb_b_off_u = Int64(sb_b_u) * Int64(sb_b_stride)")
            w("sb_h_stride_b = Int64(sb_h_stride) * Int64(4)")
            w("sb_q_stride_b = Int64(sb_q_stride) * Int64(4)")
            w("sb_k_off_b = (sb_b_off_u + Int64(h_cur) * Int64(sb_h_stride) + Int64(ki)) * Int64(4)")
            w("sb_k_ptr_u64 = Uint64(score_bias.iterator.toint()) + Uint64(sb_k_off_b)")
            if score_bias_grad:
                w("dsb_delta_i64 = Int64(d_score_bias.iterator.toint()) - Int64(score_bias.iterator.toint())")
        if doc_mask:
            w("ki_safe_doc = cutlass.min(ki, t_len - Int32(1))")
            w("k_doc_id = doc_id[batch, ki_safe_doc]")
        if pack_gqa_5d:
            if causal:
                w("n_pre_mask = n_qb if k_oob else cutlass.min(n_qb, Int32(2) * cta_rank + Int32(2))")
            else:
                w("n_pre_mask = n_qb if k_oob else Int32(0)")
            w("n_tail_q_step = cutlass.max(Int32(0), q_full_end - qb_start)")
            w("qb_start_base = qb_start * Int32(64)")
        else:
            if causal:
                w("n_pre_mask = n_qb if k_oob else cutlass.min(n_qb, cta_rank + Int32(1))")
            else:
                w("n_pre_mask = n_qb if k_oob else Int32(0)")
            w("n_tail_q_step = cutlass.max(Int32(0), q_full_end - qb_start)")
            w("qb_start_base = qb_start * Int32(128)")
        w("q_step = Int32(0)")
        if cyclic_qb:
            w("qb_init = work_n")
            w("qb = qb_init")
        else:
            w("qb_base = qb_start_base")

        def _emit_exp2_phase_half(half_i: int, st_arr: str, pt_st: str, *, use_fma: bool, split25: bool) -> None:
            if has_score_mod:
                p1_bf_t = "rBF_0"
                p1_bf_u32 = "bf0_u32"
                if "head" in sm_vars:
                    w("h_cur_f = Float32(h_cur)")
                if head_bias:
                    w("hb_val = head_bias[h_cur]")
                if score_bias:
                    w(f"sb_q_rem = Int32(0) if ki_oob else (t_len - (qb_col_base + Int32({half_i * 32})))")
                    w(f"sb_ptr = sb_k_ptr_u64 + Uint64(Int64(qb_col_base + Int32({half_i * 32})) * sb_q_stride_b)")
                pure_alibi = (float(softcap) == 0.0) and (score_mod is None) and (not score_bias) and bool(alibi)
                if pure_alibi:
                    # Hoist -alibi_scale * LOG2_E * 2^(-8*(h+1)/H) once per half (0 extra reg pairs -> 0 B stack)
                    w(f"alibi_slope_lg2 = Float32({-float(alibi_scale) * 1.4426950408889634!r}) * _ex2_hw((Float32(-8.0) * Float32(h_cur + Int32(1))) / Float32(h_q))")
                elif alibi:
                    w(f"alibi_neg_slope = Float32({-float(alibi_scale)!r}) * _ex2_hw((Float32(-8.0) * Float32(h_cur + Int32(1))) / Float32(h_q))")
                w("for v4 in cutlass.range_constexpr(8):")
                with w.block():
                    if not fixed_shift_bwd:
                        w(f"cute.autovec_copy(cute.local_tile(sLSE[lse_idx, None], (4,), ((q_col_base >> Int32(2)) + Int32({half_i * 8} + v4),)), rStat_4)")
                    for sub in (0, 1):
                        bf_idx = f"v4 * 2 + {sub}"
                        if pure_alibi:
                            # Pure ALiBi fast path: hoisted alibi_slope_lg2 + (-inf) * scale + finite == -inf (0 extra predicates, 0 B stack)
                            for elem_k in (0, 1):
                                c_expr = f"v4 * 4 + {sub * 2 + elem_k}"
                                p_var = f"p{elem_k}"
                                w(f"raw_s = {st_arr}[{c_expr}]")
                                w(f"d_a = (qb_col_base + Int32({half_i * 32} + {c_expr})) - ki")
                                if not causal:
                                    w("d_a = cutlass.select_(d_a < Int32(0), -d_a, d_a)")
                                if fixed_shift_bwd:
                                    w("v_lg2 = raw_s * log2_scale + alibi_slope_lg2 * Float32(d_a)")
                                else:
                                    w(f"v_lg2 = (raw_s * log2_scale + alibi_slope_lg2 * Float32(d_a)) - rStat_4[{sub * 2 + elem_k}]")
                                w(f"{p_var} = _ex2_hw(v_lg2)")
                                w(f"{st_arr}[{c_expr}] = {p_var}")
                            w(f"{p1_bf_u32}[{bf_idx}] = {cvt_16x2}(p0, p1)")
                            continue
                        for elem_k in (0, 1):
                            c_expr = f"v4 * 4 + {sub * 2 + elem_k}"
                            p_var = f"p{elem_k}"
                            w(f"raw_s = {st_arr}[{c_expr}]")
                            w("is_m = (raw_s == -Float32.inf)")
                            if pure_softcap:
                                # Fused softcap-only fast path: tanh(-inf)=-1 -> 1-t_cap^2=0, ex2(-inf)=0 (single select_, 0 B stack!)
                                w("t_cap = _tanh_approx(raw_s * scale_inv_cap)")
                                if fixed_shift_bwd:
                                    w(f"v_lg2 = cutlass.select_(is_m, -Float32.inf, t_cap * Float32({float(softcap) * 1.4426950408889634!r}))")
                                else:
                                    w(f"v_lg2 = cutlass.select_(is_m, -Float32.inf, (t_cap * Float32({float(softcap) * 1.4426950408889634!r})) - rStat_4[{sub * 2 + elem_k}])")
                                w(f"{p_var} = _ex2_hw(v_lg2)")
                                w(f"{st_arr}[{c_expr}] = {p_var} * (Float32(1.0) - (t_cap * t_cap))")
                                continue
                            w("s_v = cutlass.select_(is_m, Float32(0.0), raw_s * sm_scale)")
                            if score_bias:
                                w(f"pred_sb = Int32(1) if ((not is_m) and (Int32({c_expr}) < sb_q_rem)) else Int32(0)")
                                w("s_v = s_v + _ldg_f32_pred(sb_ptr, pred_sb)")
                                w("sb_ptr = _step_u64(sb_ptr, Uint64(sb_q_stride_b))")
                            has_df = False
                            if float(softcap) > 0.0:
                                w(f"t_cap = _tanh_approx(s_v * Float32({(1.0 / float(softcap))!r}))")
                                w(f"s_v = Float32({float(softcap)!r}) * t_cap")
                                w("df_v = Float32(1.0) - (t_cap * t_cap)")
                                has_df = True
                            if alibi:
                                w(f"d_a = (qb_col_base + Int32({half_i * 32} + {c_expr})) - ki")
                                if not causal:
                                    w("d_a = cutlass.select_(d_a < Int32(0), -d_a, d_a)")
                                w("s_v = s_v + alibi_neg_slope * Float32(d_a)")
                            if score_mod is not None:
                                if "q_pos" in sm_vars:
                                    w(f"q_pos_f = Float32(qb_col_base + Int32({half_i * 32} + {c_expr}))")
                                w("s_sm_in = s_v")
                                vmap = {
                                    "score": "s_sm_in",
                                    "q_pos": "q_pos_f",
                                    "k_pos": "ki_f",
                                    "head": "h_cur_f",
                                    "h_q": "h_q_f",
                                    "head_bias": "hb_val",
                                    "batch": "batch_f",
                                }
                                if not sm_diff_is_one:
                                    sm_lines, sm_res, df_res, _ = emit_cute_expr_pair(
                                        score_mod, sm_diff, vmap, float_type="Float32", prefix="_bsm", lg2_fn="_lg2_hw"
                                    )
                                    for ln in sm_lines:
                                        w(ln)
                                    w(f"s_v = {sm_res}")
                                    if has_df:
                                        w(f"df_v = df_v * ({df_res})")
                                    else:
                                        w(f"df_v = {df_res}")
                                    has_df = True
                                else:
                                    sm_lines, sm_res = emit_cute_expr(
                                        score_mod, vmap, float_type="Float32", prefix="_bsm", lg2_fn="_lg2_hw"
                                    )
                                    for ln in sm_lines:
                                        w(ln)
                                    w(f"s_v = {sm_res}")
                            if fixed_shift_bwd:
                                w("v_lg2 = s_v * Float32(LOG2_E)")
                            else:
                                w(f"v_lg2 = (s_v * Float32(LOG2_E)) - rStat_4[{sub * 2 + elem_k}]")
                            ex2_fn = "_ex2_hw_ord" if score_bias else "_ex2_hw"
                            w(f"{p_var} = cutlass.select_(is_m, Float32(0.0), {ex2_fn}(v_lg2))")
                            if has_df:
                                w(f"{st_arr}[{c_expr}] = cutlass.select_(is_m, Float32(0.0), {p_var} * df_v)")
                            else:
                                w(f"{st_arr}[{c_expr}] = {p_var}")
                        w(f"{p1_bf_u32}[{bf_idx}] = {cvt_16x2}(p0, p1)")
                w(f"cute.copy(tiled_st_16, {p1_bf_t}, {pt_st})")
                return
            w("for v4 in cutlass.range_constexpr(8):")
            with w.block():
                if not fixed_shift_bwd:
                    w(f"cute.autovec_copy(cute.local_tile(sLSE[lse_idx, None], (4,), ((q_col_base >> Int32(2)) + Int32({half_i * 8} + v4),)), rStat_4)")
                for sub in (0, 1):
                    c_base = f"v4 * 4 + {sub * 2}"
                    c_next = f"v4 * 4 + {sub * 2 + 1}"
                    bf_idx = f"v4 * 2 + {sub}"
                    if fixed_shift_bwd:
                        w(f"v0, v1 = cute.arch.mul_packed_f32x2(({st_arr}[{c_base}], {st_arr}[{c_next}]), scale_pair)")
                    else:
                        w(f"l0 = -rStat_4[{sub * 2}]")
                        w(f"l1 = -rStat_4[{sub * 2 + 1}]")
                        w(f"v0, v1 = cute.arch.fma_packed_f32x2(({st_arr}[{c_base}], {st_arr}[{c_next}]), scale_pair, (l0, l1))")
                    if use_fma:
                        w("p0, p1 = _ex2_emu_f32x2_fast(v0, v1)")
                    elif split25:
                        if sub == 0:
                            w("if cutlass.const_expr((v4 & 1) == 0):")
                            with w.block():
                                w("p0, p1 = _ex2_emu_f32x2_fast(v0, v1)")
                            w("else:")
                            with w.block():
                                w("p0 = _ex2_hw(v0)")
                                w("p1 = _ex2_hw(v1)")
                        else:
                            w("p0 = _ex2_hw(v0)")
                            w("p1 = _ex2_hw(v1)")
                    else:
                        w("p0 = _ex2_hw(v0)")
                        w("p1 = _ex2_hw(v1)")
                    w(f"{st_arr}[{c_base}] = p0")
                    w(f"{st_arr}[{c_next}] = p1")
                    w(f"bf0_u32[{bf_idx}] = {cvt_16x2}(p0, p1)")
            w(f"cute.copy(tiled_st_16, rBF_0, {pt_st})")

        w("if total_steps > Int32(0):")
        with w.block():
            w("for step in range(0, total_steps, 1, unroll=1):")
            with w.block():
                if block_mask:
                    w("qb_raw = cute.arch.make_warp_uniform(q_indices[bm_row, q_step])")
                    w("qb = cute.arch.make_warp_uniform(qb_raw & Int32(0x7FFFFFFF))")
                    w("qb_base = cute.arch.make_warp_uniform(qb * Int32(128))")
                    w("need_mask = cute.arch.make_warp_uniform(k_oob or (qb_raw >= Int32(0)))")
                elif cyclic_qb:
                    w("need_mask = cute.arch.make_warp_uniform(k_oob or (qb >= q_full_end))")
                else:
                    w("need_mask = cute.arch.make_warp_uniform((q_step < n_pre_mask) or (q_step >= n_tail_q_step))")
                if not fixed_shift_bwd:
                    w("lse_pipe.consumer_wait(lse_cons)")
                    w("lse_idx = lse_cons.index")
                # ---- Phase 1: S -> P
                w("st_pipe.consumer_wait(st_cons)")
                w("cute.copy(tiled_ld_32, tST_ld0, rST_0)")
                w("cute.copy(tiled_ld_32, tST_ld1, rST_1)")
                w("if cutlass.const_expr(not allow_racy):")
                with w.block():
                    w("cute.arch.fence_view_async_tmem_load()")
                # Immediately release st_pipe with 1 elected thread per warp -> unblocks dQ(step-1) on 2-CTA BEFORE exp2!
                w("cute.arch.sync_warp()")
                w("with cute.arch.elect_one():")
                with w.block():
                    w("st_pipe.consumer_release(st_cons)")
                w("st_cons.advance()")
                if not split_p_ds:
                    w("bar_compute.arrive_and_wait()")
                if (not pack_gqa_5d) and need_q_pos:
                    w("qb_col_base = (qb * Int32(128)) + q_col_base" if cyclic_qb else "qb_col_base = qb_base + q_col_base")
                # Warp-uniform peeled causal/tail pre-mask: writes -inf (0xFF800000) ONLY on diagonal/tail Q-blocks!
                w("if need_mask:")
                with w.block():
                    if pack_gqa_5d:
                        w("qb_tok_base = (qb * Int32(64)) + q_tok_wg_off" if cyclic_qb else "qb_tok_base = qb_base + q_tok_wg_off")
                        if causal:
                            w("lo_t = Int32(32) if ki_oob else (ki - qb_tok_base)")
                        else:
                            w("lo_t = Int32(32) if ki_oob else Int32(0)")
                        w("hi_t = t_len - qb_tok_base")
                        w("for c_t in cutlass.range_constexpr(16):")
                        with w.block():
                            w("if Int32(c_t) < lo_t or Int32(c_t) >= hi_t:")
                            with w.block():
                                w("st0_u32[c_t * 2] = Uint32(0xFF800000)")
                                w("st0_u32[c_t * 2 + 1] = Uint32(0xFF800000)")
                            w("if Int32(16 + c_t) < lo_t or Int32(16 + c_t) >= hi_t:")
                            with w.block():
                                w("st1_u32[c_t * 2] = Uint32(0xFF800000)")
                                w("st1_u32[c_t * 2 + 1] = Uint32(0xFF800000)")
                    else:
                        if not need_q_pos:
                            w("qb_col_base = (qb * Int32(128)) + q_col_base" if cyclic_qb else "qb_col_base = qb_base + q_col_base")
                        if doc_mask:
                            w("if q_col_base == Int32(0):")
                            with w.block():
                                w("sDocQ[wg_tid] = doc_id[batch, cutlass.min(qb_base + wg_tid, t_len - Int32(1))]")
                            w("bar_compute.arrive_and_wait()")
                        if mask_mod is not None:
                            if "head" in sm_vars:
                                w("h_mm_f = Float32(h_cur)")
                            for half_i, half_arr in ((0, "st0_u32"), (1, "st1_u32")):
                                w("for v4 in cutlass.range_constexpr(8):")
                                with w.block():
                                    if doc_mask:
                                        w(f"cute.autovec_copy(cute.local_tile(sDocQ, (4,), ((q_col_base >> Int32(2)) + Int32({half_i * 8} + v4),)), rDoc_4)")
                                    for sub in range(4):
                                        w(f"qi_m = qb_col_base + Int32({half_i * 32} + v4 * 4 + {sub})")
                                        w("q_mm_f = Float32(qi_m)")
                                        mm_lines, mm_res = emit_cute_cond(
                                            mask_mod,
                                            {
                                                "score": "Float32(0.0)",
                                                "q_pos": "q_mm_f",
                                                "k_pos": "ki_f",
                                                "head": "h_mm_f",
                                                "h_q": "h_q_f",
                                                "head_bias": "Float32(0.0)",
                                                "batch": "batch_f",
                                            },
                                            float_type="Float32",
                                            prefix="_bmm",
                                            lg2_fn="_lg2_hw",
                                        )
                                        for ln in mm_lines:
                                            w(ln)
                                        if doc_mask:
                                            w(f"ok_m = (not ki_oob) and (qi_m < t_len) and ({mm_res}) and (rDoc_4[{sub}] == k_doc_id)")
                                        else:
                                            w(f"ok_m = (not ki_oob) and (qi_m < t_len) and ({mm_res})")
                                        w("if not ok_m:")
                                        with w.block():
                                            w(f"{half_arr}[v4 * 4 + {sub}] = Uint32(0xFF800000)")
                        else:
                            if causal:
                                w("lo_c = Int32(64) if ki_oob else (ki - qb_col_base)")
                            else:
                                w("lo_c = Int32(64) if ki_oob else Int32(0)")
                            w("hi_c = t_len - qb_col_base")
                            if doc_mask:
                                for half_i, half_arr in ((0, "st0_u32"), (1, "st1_u32")):
                                    w("for v4 in cutlass.range_constexpr(8):")
                                    with w.block():
                                        w(f"cute.autovec_copy(cute.local_tile(sDocQ, (4,), ((q_col_base >> Int32(2)) + Int32({half_i * 8} + v4),)), rDoc_4)")
                                        for sub in range(4):
                                            c_idx = f"v4 * 4 + {sub}"
                                            c_tot = f"Int32({half_i * 32} + v4 * 4 + {sub})"
                                            w(f"if {c_tot} < lo_c or {c_tot} >= hi_c or (rDoc_4[{sub}] != k_doc_id):")
                                            with w.block():
                                                w(f"{half_arr}[{c_idx}] = Uint32(0xFF800000)")
                            else:
                                w("for c_m in cutlass.range_constexpr(32):")
                                with w.block():
                                    w("if Int32(c_m) < lo_c or Int32(c_m) >= hi_c:")
                                    with w.block():
                                        w("st0_u32[c_m] = Uint32(0xFF800000)")
                                    w("if Int32(32 + c_m) < lo_c or Int32(32 + c_m) >= hi_c:")
                                    with w.block():
                                        w("st1_u32[c_m] = Uint32(0xFF800000)")
                w("pt_pipe.producer_acquire(pt_prod)")
                if fast_exp2_mode == "checkerboard":
                    w("if use_fma_exp2:")
                    with w.block():
                        _emit_exp2_phase_half(0, "st0_f", "tPT_st0", use_fma=True, split25=False)
                        _emit_exp2_phase_half(1, "st1_f", "tPT_st1", use_fma=True, split25=False)
                    w("else:")
                    with w.block():
                        _emit_exp2_phase_half(0, "st0_f", "tPT_st0", use_fma=False, split25=False)
                        _emit_exp2_phase_half(1, "st1_f", "tPT_st1", use_fma=False, split25=False)
                else:
                    is_s25 = (fast_exp2_mode == "split25")
                    _emit_exp2_phase_half(0, "st0_f", "tPT_st0", use_fma=False, split25=is_s25)
                    _emit_exp2_phase_half(1, "st1_f", "tPT_st1", use_fma=False, split25=is_s25)
                w("if cutlass.const_expr(not allow_racy):")
                with w.block():
                    w("cute.arch.fence_view_async_tmem_store()")
                    if not fixed_shift_bwd:
                        w("cute.arch.fence_proxy('async.shared', space='cta')")
                w("cute.arch.sync_warp()")
                if not fixed_shift_bwd:
                    w("lse_pipe.consumer_release(lse_cons)")
                    w("lse_cons.advance()")
                w("with cute.arch.elect_one():")
                with w.block():
                    w("pt_pipe.producer_commit(pt_prod)")
                w("pt_prod.advance()")

                # ---- Phase 2: dP -> dS (widened Ld32x32b.x32 + streaming 128-bit LDS.128 sdPsum!)
                w("dpsum_pipe.consumer_wait(dpsum_cons)")
                w("dps_idx = dpsum_cons.index")
                w("dpt_pipe.consumer_wait(dpt_cons)")
                if split_p_ds:
                    # D=64 (split_P_dS=True): tDST is disjoint from tDPT -> ZERO bar_compute!
                    w("dst_pipe.producer_acquire(dst_prod)")
                    w("ds_pipe.producer_acquire(ds_prod)")
                    w("cute.copy(tiled_ld_32, tDPT_ld0, rDPT_32)")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_view_async_tmem_load()")
                    if score_bias_grad:
                        w("dsb_q_rem = Int32(0) if ki_oob else (t_len - qb_col_base)")
                        w("dsb_ptr = sb_k_ptr_u64 + Uint64(dsb_delta_i64 + Int64(qb_col_base) * sb_q_stride_b)")
                    w("for v4 in cutlass.range_constexpr(8):")
                    with w.block():
                        w("cute.autovec_copy(cute.local_tile(sdPsum[dps_idx, None], (4,), ((q_col_base >> Int32(2)) + Int32(v4),)), rStat_4)")
                        w("df0, df1 = cute.arch.sub_packed_f32x2((dpt_f[v4 * 4], dpt_f[v4 * 4 + 1]), (rStat_4[0], rStat_4[1]))")
                        w("ds0, ds1 = cute.arch.mul_packed_f32x2((st0_f[v4 * 4], st0_f[v4 * 4 + 1]), (df0, df1))")
                        if score_bias_grad:
                            w("dsb_ptr = _red_add_f32_pred_step(dsb_ptr, Uint64(sb_q_stride_b), ds0, Int32(1) if (Int32(v4 * 4) < dsb_q_rem) else Int32(0))")
                            w("dsb_ptr = _red_add_f32_pred_step(dsb_ptr, Uint64(sb_q_stride_b), ds1, Int32(1) if (Int32(v4 * 4 + 1) < dsb_q_rem) else Int32(0))")
                        w(f"st0_u32[v4 * 2] = {cvt_16x2}(ds0, ds1)")
                        w("df2, df3 = cute.arch.sub_packed_f32x2((dpt_f[v4 * 4 + 2], dpt_f[v4 * 4 + 3]), (rStat_4[2], rStat_4[3]))")
                        w("ds2, ds3 = cute.arch.mul_packed_f32x2((st0_f[v4 * 4 + 2], st0_f[v4 * 4 + 3]), (df2, df3))")
                        if score_bias_grad:
                            w("dsb_ptr = _red_add_f32_pred_step(dsb_ptr, Uint64(sb_q_stride_b), ds2, Int32(1) if (Int32(v4 * 4 + 2) < dsb_q_rem) else Int32(0))")
                            w("dsb_ptr = _red_add_f32_pred_step(dsb_ptr, Uint64(sb_q_stride_b), ds3, Int32(1) if (Int32(v4 * 4 + 3) < dsb_q_rem) else Int32(0))")
                        w(f"st0_u32[v4 * 2 + 1] = {cvt_16x2}(ds2, ds3)")
                    w("cute.copy(tiled_ld_32, tDPT_ld1, rDPT_32)")
                    w("cute.copy(tiled_st_16, st0_bf_t, tDST_st0)")
                    w("for v_ds in cutlass.range_constexpr(4):")
                    with w.block():
                        w("cute.autovec_copy(cute.local_tile(st0_bf_flat, (8,), (v_ds,)), cute.local_tile(sDS_wg[wg_tid, None], (8,), (v_ds,)))")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_view_async_tmem_load()")
                        w("cute.arch.fence_view_async_tmem_store()")
                    w("cute.arch.sync_warp()")
                    w("with cute.arch.elect_one():")
                    with w.block():
                        w("dpt_pipe.consumer_release(dpt_cons)")
                    w("dpt_cons.advance()")
                    if score_bias_grad:
                        w("dsb_q_rem = Int32(0) if ki_oob else (t_len - (qb_col_base + Int32(32)))")
                        w("dsb_ptr = sb_k_ptr_u64 + Uint64(dsb_delta_i64 + Int64(qb_col_base + Int32(32)) * sb_q_stride_b)")
                    w("for v4 in cutlass.range_constexpr(8):")
                    with w.block():
                        w("cute.autovec_copy(cute.local_tile(sdPsum[dps_idx, None], (4,), ((q_col_base >> Int32(2)) + Int32(8 + v4),)), rStat_4)")
                        w("df0, df1 = cute.arch.sub_packed_f32x2((dpt_f[v4 * 4], dpt_f[v4 * 4 + 1]), (rStat_4[0], rStat_4[1]))")
                        w("ds0, ds1 = cute.arch.mul_packed_f32x2((st1_f[v4 * 4], st1_f[v4 * 4 + 1]), (df0, df1))")
                        if score_bias_grad:
                            w("dsb_ptr = _red_add_f32_pred_step(dsb_ptr, Uint64(sb_q_stride_b), ds0, Int32(1) if (Int32(v4 * 4) < dsb_q_rem) else Int32(0))")
                            w("dsb_ptr = _red_add_f32_pred_step(dsb_ptr, Uint64(sb_q_stride_b), ds1, Int32(1) if (Int32(v4 * 4 + 1) < dsb_q_rem) else Int32(0))")
                        w(f"st1_u32[v4 * 2] = {cvt_16x2}(ds0, ds1)")
                        w("df2, df3 = cute.arch.sub_packed_f32x2((dpt_f[v4 * 4 + 2], dpt_f[v4 * 4 + 3]), (rStat_4[2], rStat_4[3]))")
                        w("ds2, ds3 = cute.arch.mul_packed_f32x2((st1_f[v4 * 4 + 2], st1_f[v4 * 4 + 3]), (df2, df3))")
                        if score_bias_grad:
                            w("dsb_ptr = _red_add_f32_pred_step(dsb_ptr, Uint64(sb_q_stride_b), ds2, Int32(1) if (Int32(v4 * 4 + 2) < dsb_q_rem) else Int32(0))")
                            w("dsb_ptr = _red_add_f32_pred_step(dsb_ptr, Uint64(sb_q_stride_b), ds3, Int32(1) if (Int32(v4 * 4 + 3) < dsb_q_rem) else Int32(0))")
                        w(f"st1_u32[v4 * 2 + 1] = {cvt_16x2}(ds2, ds3)")
                    w("cute.copy(tiled_st_16, st1_bf_t, tDST_st1)")
                    w("for v_ds in cutlass.range_constexpr(4):")
                    with w.block():
                        w("cute.autovec_copy(cute.local_tile(st1_bf_flat, (8,), (v_ds,)), cute.local_tile(sDS_wg[wg_tid, None], (8,), (4 + v_ds,)))")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_view_async_tmem_store()")
                        w("cute.arch.fence_proxy('async.shared', space='cta')")
                    w("cute.arch.sync_warp()")
                    w("dpsum_pipe.consumer_release(dpsum_cons)")
                    w("dpsum_cons.advance()")
                    w("with cute.arch.elect_one():")
                    with w.block():
                        w("dst_pipe.producer_commit(dst_prod)")
                        w("ds_pipe.producer_commit(ds_prod)")
                    w("dst_prod.advance()")
                    w("ds_prod.advance()")
                else:
                    # D=128 (aliased tDPT/tDST): 2 x Ld32x32b.x32 -> compute bf0/bf1 -> bar_compute -> store tDST & sDS!
                    for half_i, t_ld, st_arr, bf_u32 in (
                        (0, "tDPT_ld0", "st0_f", "bf0_u32"),
                        (1, "tDPT_ld1", "st1_f", "bf1_u32"),
                    ):
                        w(f"cute.copy(tiled_ld_32, {t_ld}, rDPT_32)")
                        w("if cutlass.const_expr(not allow_racy):")
                        with w.block():
                            w("cute.arch.fence_view_async_tmem_load()")
                        if score_bias_grad:
                            w(f"dsb_q_rem = Int32(0) if ki_oob else (t_len - (qb_col_base + Int32({half_i * 32})))")
                            w(f"dsb_ptr = sb_k_ptr_u64 + Uint64(dsb_delta_i64 + Int64(qb_col_base + Int32({half_i * 32})) * sb_q_stride_b)")
                        w("for v4 in cutlass.range_constexpr(8):")
                        with w.block():
                            w(f"cute.autovec_copy(cute.local_tile(sdPsum[dps_idx, None], (4,), ((q_col_base >> Int32(2)) + Int32({half_i * 8} + v4),)), rStat_4)")
                            w("df0, df1 = cute.arch.sub_packed_f32x2((dpt_f[v4 * 4], dpt_f[v4 * 4 + 1]), (rStat_4[0], rStat_4[1]))")
                            w(f"ds0, ds1 = cute.arch.mul_packed_f32x2(({st_arr}[v4 * 4], {st_arr}[v4 * 4 + 1]), (df0, df1))")
                            if score_bias_grad:
                                w("dsb_ptr = _red_add_f32_pred_step(dsb_ptr, Uint64(sb_q_stride_b), ds0, Int32(1) if (Int32(v4 * 4) < dsb_q_rem) else Int32(0))")
                                w("dsb_ptr = _red_add_f32_pred_step(dsb_ptr, Uint64(sb_q_stride_b), ds1, Int32(1) if (Int32(v4 * 4 + 1) < dsb_q_rem) else Int32(0))")
                            w(f"{bf_u32}[v4 * 2] = {cvt_16x2}(ds0, ds1)")
                            w("df2, df3 = cute.arch.sub_packed_f32x2((dpt_f[v4 * 4 + 2], dpt_f[v4 * 4 + 3]), (rStat_4[2], rStat_4[3]))")
                            w(f"ds2, ds3 = cute.arch.mul_packed_f32x2(({st_arr}[v4 * 4 + 2], {st_arr}[v4 * 4 + 3]), (df2, df3))")
                            if score_bias_grad:
                                w("dsb_ptr = _red_add_f32_pred_step(dsb_ptr, Uint64(sb_q_stride_b), ds2, Int32(1) if (Int32(v4 * 4 + 2) < dsb_q_rem) else Int32(0))")
                                w("dsb_ptr = _red_add_f32_pred_step(dsb_ptr, Uint64(sb_q_stride_b), ds3, Int32(1) if (Int32(v4 * 4 + 3) < dsb_q_rem) else Int32(0))")
                            w(f"{bf_u32}[v4 * 2 + 1] = {cvt_16x2}(ds2, ds3)")
                    w("bar_compute.arrive_and_wait()")
                    w("with cute.arch.elect_one():")
                    with w.block():
                        w("dpt_pipe.consumer_release(dpt_cons)")
                    w("dpt_cons.advance()")
                    w("dst_pipe.producer_acquire(dst_prod)")
                    w("cute.copy(tiled_st_16, rBF_0, tDST_st0)")
                    w("cute.copy(tiled_st_16, rBF_1, tDST_st1)")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_view_async_tmem_store()")
                    w("cute.arch.sync_warp()")
                    w("with cute.arch.elect_one():")
                    with w.block():
                        w("dst_pipe.producer_commit(dst_prod)")
                    w("dst_prod.advance()")
                    w("ds_pipe.producer_acquire(ds_prod)")
                    w("for v_ds in cutlass.range_constexpr(4):")
                    with w.block():
                        w("cute.autovec_copy(cute.local_tile(bf0_flat, (8,), (v_ds,)), cute.local_tile(sDS_wg[wg_tid, None], (8,), (v_ds,)))")
                        w("cute.autovec_copy(cute.local_tile(bf1_flat, (8,), (v_ds,)), cute.local_tile(sDS_wg[wg_tid, None], (8,), (4 + v_ds,)))")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_proxy('async.shared', space='cta')")
                    if is_2cta:
                        # Wait for both compute WGs' sDS & sdS_xchg stores before firing 16 KiB peer DSMEM copy!
                        w("bar_compute.arrive_and_wait()")
                        w("if tidx == Int32(128):")
                        with w.block():
                            w("_mbar_expect_tx_cluster(peer_rx_mbar_u32, Int32(16384))")
                            w("_cp_async_bulk_s2s_cluster(peer_ds_u32, local_xchg_u32, Int32(16384), peer_rx_mbar_u32)")
                    else:
                        w("cute.arch.sync_warp()")
                    w("dpsum_pipe.consumer_release(dpsum_cons)")
                    w("dpsum_cons.advance()")
                    w("with cute.arch.elect_one():")
                    with w.block():
                        w("ds_pipe.producer_commit(ds_prod)")
                    w("ds_prod.advance()")
                # Incremental Q-block counter (zero division!)
                # Incremental Q-block counter (zero division!)
                w("q_step = q_step + Int32(1)")
                if block_mask:
                    w("if q_step == n_qb:")
                    with w.block():
                        w("q_step = Int32(0)")
                        if need_head:
                            w("h_cur = h_cur + Int32(1)")
                        if score_bias:
                            w("sb_k_ptr_u64 = sb_k_ptr_u64 + Uint64(sb_h_stride_b)")
                elif cyclic_qb:
                    w("qb_nxt = qb + Int32(1)")
                    w("qb = Int32(0) if qb_nxt == qb_end else qb_nxt")
                    w("if q_step == n_qb:")
                    with w.block():
                        w("q_step = Int32(0)")
                        w("qb = qb_init")
                        if need_head:
                            w("h_cur = h_cur + Int32(1)")
                        if score_bias:
                            w("sb_k_ptr_u64 = sb_k_ptr_u64 + Uint64(sb_h_stride_b)")
                else:
                    w(f"qb_base = qb_base + Int32({64 if pack_gqa_5d else 128})")
                    w("if q_step == n_qb:")
                    with w.block():
                        w("q_step = Int32(0)")
                        w("qb_base = qb_start_base")
                        if need_head:
                            w("h_cur = h_cur + Int32(1)")
                        if score_bias:
                            w("sb_k_ptr_u64 = sb_k_ptr_u64 + Uint64(sb_h_stride_b)")
        w("")
        # ---- Final persistent tDK / tDV Hardware 4D TMA Epilogue (UTMASTG.4D / UTMAREDG.4D.ADD; 0 STG, 0 scalar REDG!)
        w("if total_steps > Int32(0):")
        with w.block():
            if bd == 128:
                w(f"tDK_wg = cute.local_tile(cute.make_tensor(tmem_ptr + (Int32({t_dk_col}) + q_col_base), c_ts_fake.layout)[(None, None), 0, 0], (128, 64), (0, 0))")
                w(f"tDV_wg = cute.local_tile(cute.make_tensor(tmem_ptr + (Int32({t_dv_col}) + q_col_base), c_ts_fake.layout)[(None, None), 0, 0], (128, 64), (0, 0))")
                w("tDK_ld0 = thr_ld_32.partition_S(cute.local_tile(tDK_wg, (128, 32), (0, 0)))")
                w("tDK_ld1 = thr_ld_32.partition_S(cute.local_tile(tDK_wg, (128, 32), (0, 1)))")
                w("tDV_ld0 = thr_ld_32.partition_S(cute.local_tile(tDV_wg, (128, 32), (0, 0)))")
                w("tDV_ld1 = thr_ld_32.partition_S(cute.local_tile(tDV_wg, (128, 32), (0, 1)))")
                # Alias sK (32 KiB, wg_id=0) and sV (32 KiB, wg_id=1) as 2 x 16 KiB K_SW128 TMA staging buffers!
                w("epi_base_u32 = Uint32(storage.sK.data_ptr().toint()) if wg_id == Int32(0) else Uint32(storage.sV.data_ptr().toint())")
                if pack_factor == 0:
                    w(f"sDK_epi_ptr = cute.make_ptr({qkv_ct}, epi_base_u32, cute.AddressSpace.smem, assumed_align=128)")
                    w(f"sDV_epi_ptr = cute.make_ptr({qkv_ct}, epi_base_u32 + Uint32(16384), cute.AddressSpace.smem, assumed_align=128)")
                    w(f"sDK_epi = cute.make_tensor(cute.recast_ptr(sDK_epi_ptr, lay_dkv_epi.inner, dtype={qkv_ct}), lay_dkv_epi.outer)")
                    w(f"sDV_epi = cute.make_tensor(cute.recast_ptr(sDV_epi_ptr, lay_dkv_epi.inner, dtype={qkv_ct}), lay_dkv_epi.outer)")
                    w("sc_dk = (sm_scale, sm_scale)")
                    # dK: load tDK -> scale + cvt bf16x2 -> STS.128 to sDK_epi -> fence_proxy -> bar_compute -> UTMASTG.4D
                    w("dk_pipe.consumer_wait(dk_cons)")
                    w("cute.copy(tiled_ld_32, tDK_ld0, rST_0)")
                    w("cute.copy(tiled_ld_32, tDK_ld1, rST_1)")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_view_async_tmem_load()")
                    w("cute.arch.sync_warp()")
                    w("with cute.arch.elect_one():")
                    with w.block():
                        w("dk_pipe.consumer_release(dk_cons)")
                    w("dk_cons.advance()")
                    w("for c2 in cutlass.range_constexpr(16):")
                    with w.block():
                        w("k0, k1 = cute.arch.mul_packed_f32x2((st0_f[c2 * 2], st0_f[c2 * 2 + 1]), sc_dk)")
                        w("k2, k3 = cute.arch.mul_packed_f32x2((st1_f[c2 * 2], st1_f[c2 * 2 + 1]), sc_dk)")
                        w(f"bf0_u32[c2] = {cvt_16x2}(k0, k1)")
                        w(f"bf1_u32[c2] = {cvt_16x2}(k2, k3)")
                    w("for v_ep in cutlass.range_constexpr(4):")
                    with w.block():
                        w("cute.autovec_copy(cute.local_tile(bf0_flat, (8,), (v_ep,)), cute.local_tile(sDK_epi[wg_tid, None], (8,), (v_ep,)))")
                        w("cute.autovec_copy(cute.local_tile(bf1_flat, (8,), (v_ep,)), cute.local_tile(sDK_epi[wg_tid, None], (8,), (4 + v_ep,)))")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_proxy('async.shared', space='cta')")
                    w("bar_compute.arrive_and_wait()")
                    w("if is_epi_warp:")
                    with w.block():
                        w("if k_start < t_len:")
                        with w.block():
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w("s_dk_p, g_dk_p = cpasync.tma_partition(tma_dk, Int32(0), cute.make_layout(1), cute.group_modes(sDK_epi, 0, 2), cute.group_modes(cute.local_tile(mDK, (128, 64), (kv_blk_cta, wg_id, dkv_out_head, batch)), 0, 2))")
                                w("cute.copy(tma_dk, s_dk_p, g_dk_p)")
                            w("cute.arch.cp_async_bulk_commit_group()")
                    # dV uses disjoint sDV_epi (+16384 B) -> zero wait_group stall between dK and dV!
                    w("dv_pipe.consumer_wait(dv_cons)")
                    w("cute.copy(tiled_ld_32, tDV_ld0, rST_0)")
                    w("cute.copy(tiled_ld_32, tDV_ld1, rST_1)")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_view_async_tmem_load()")
                    w("cute.arch.sync_warp()")
                    w("with cute.arch.elect_one():")
                    with w.block():
                        w("dv_pipe.consumer_release(dv_cons)")
                    w("dv_cons.advance()")
                    w("for c2 in cutlass.range_constexpr(16):")
                    with w.block():
                        w(f"bf0_u32[c2] = {cvt_16x2}(st0_f[c2 * 2], st0_f[c2 * 2 + 1])")
                        w(f"bf1_u32[c2] = {cvt_16x2}(st1_f[c2 * 2], st1_f[c2 * 2 + 1])")
                    w("for v_ep in cutlass.range_constexpr(4):")
                    with w.block():
                        w("cute.autovec_copy(cute.local_tile(bf0_flat, (8,), (v_ep,)), cute.local_tile(sDV_epi[wg_tid, None], (8,), (v_ep,)))")
                        w("cute.autovec_copy(cute.local_tile(bf1_flat, (8,), (v_ep,)), cute.local_tile(sDV_epi[wg_tid, None], (8,), (4 + v_ep,)))")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_proxy('async.shared', space='cta')")
                    w("bar_compute.arrive_and_wait()")
                    w("if is_epi_warp:")
                    with w.block():
                        w("if k_start < t_len:")
                        with w.block():
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w("s_dv_p, g_dv_p = cpasync.tma_partition(tma_dv, Int32(0), cute.make_layout(1), cute.group_modes(sDV_epi, 0, 2), cute.group_modes(cute.local_tile(mDV, (128, 64), (kv_blk_cta, wg_id, dkv_out_head, batch)), 0, 2))")
                                w("cute.copy(tma_dv, s_dv_p, g_dv_p)")
                            w("cute.arch.cp_async_bulk_commit_group()")
                        w("cute.arch.cp_async_bulk_wait_group(0, read=True)")
                else:
                    # pack_factor > 0 (FP32): 2 x (128, 32) K_SW128 FP32 tiles (32 KiB) -> UTMASTG.4D (det) or UTMAREDG.4D.ADD (nondet)!
                    # CopyReduceBulkTensorTileS2GOp (nondet) emits its own elect.sync inside cute.copy -> warp-uniform call with NO outer elect_one!
                    w("sEpi0_ptr = cute.make_ptr(Float32, epi_base_u32, cute.AddressSpace.smem, assumed_align=128)")
                    w("sEpi1_ptr = cute.make_ptr(Float32, epi_base_u32 + Uint32(16384), cute.AddressSpace.smem, assumed_align=128)")
                    w("sEpi0 = cute.make_tensor(cute.recast_ptr(sEpi0_ptr, lay_dkv_epi.inner, dtype=Float32), lay_dkv_epi.outer)")
                    w("sEpi1 = cute.make_tensor(cute.recast_ptr(sEpi1_ptr, lay_dkv_epi.inner, dtype=Float32), lay_dkv_epi.outer)")
                    w("epi_c0 = wg_id * Int32(2)")
                    w("epi_c1 = epi_c0 + Int32(1)")
                    # dK
                    w("dk_pipe.consumer_wait(dk_cons)")
                    w("cute.copy(tiled_ld_32, tDK_ld0, rST_0)")
                    w("cute.copy(tiled_ld_32, tDK_ld1, rST_1)")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_view_async_tmem_load()")
                    w("cute.arch.sync_warp()")
                    w("with cute.arch.elect_one():")
                    with w.block():
                        w("dk_pipe.consumer_release(dk_cons)")
                    w("dk_cons.advance()")
                    w("for v_ep in cutlass.range_constexpr(8):")
                    with w.block():
                        w("cute.autovec_copy(cute.local_tile(st0_f, (4,), (v_ep,)), cute.local_tile(sEpi0[wg_tid, None], (4,), (v_ep,)))")
                        w("cute.autovec_copy(cute.local_tile(st1_f, (4,), (v_ep,)), cute.local_tile(sEpi1[wg_tid, None], (4,), (v_ep,)))")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_proxy('async.shared', space='cta')")
                    w("bar_compute.arrive_and_wait()")
                    w("if is_epi_warp:")
                    with w.block():
                        w("if k_start < t_len:")
                        with w.block():
                            if not nondet_dq:
                                w("with cute.arch.elect_one():")
                                with w.block():
                                    w("s_k0, g_k0 = cpasync.tma_partition(tma_dk, Int32(0), cute.make_layout(1), cute.group_modes(sEpi0, 0, 2), cute.group_modes(cute.local_tile(mDK, (128, 32), (kv_blk_cta, epi_c0, dkv_out_head, batch)), 0, 2))")
                                    w("s_k1, g_k1 = cpasync.tma_partition(tma_dk, Int32(0), cute.make_layout(1), cute.group_modes(sEpi1, 0, 2), cute.group_modes(cute.local_tile(mDK, (128, 32), (kv_blk_cta, epi_c1, dkv_out_head, batch)), 0, 2))")
                                    w("cute.copy(tma_dk, s_k0, g_k0)")
                                    w("cute.copy(tma_dk, s_k1, g_k1)")
                            else:
                                w("s_k0, g_k0 = cpasync.tma_partition(tma_dk, Int32(0), cute.make_layout(1), cute.group_modes(sEpi0, 0, 2), cute.group_modes(cute.local_tile(mDK, (128, 32), (kv_blk_cta, epi_c0, dkv_out_head, batch)), 0, 2))")
                                w("s_k1, g_k1 = cpasync.tma_partition(tma_dk, Int32(0), cute.make_layout(1), cute.group_modes(sEpi1, 0, 2), cute.group_modes(cute.local_tile(mDK, (128, 32), (kv_blk_cta, epi_c1, dkv_out_head, batch)), 0, 2))")
                                w("cute.copy(tma_dk, s_k0, g_k0)")
                                w("cute.copy(tma_dk, s_k1, g_k1)")
                            w("cute.arch.cp_async_bulk_commit_group()")
                            w("cute.arch.cp_async_bulk_wait_group(0, read=True)")
                    w("bar_compute.arrive_and_wait()")
                    # dV
                    w("dv_pipe.consumer_wait(dv_cons)")
                    w("cute.copy(tiled_ld_32, tDV_ld0, rST_0)")
                    w("cute.copy(tiled_ld_32, tDV_ld1, rST_1)")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_view_async_tmem_load()")
                    w("cute.arch.sync_warp()")
                    w("with cute.arch.elect_one():")
                    with w.block():
                        w("dv_pipe.consumer_release(dv_cons)")
                    w("dv_cons.advance()")
                    w("for v_ep in cutlass.range_constexpr(8):")
                    with w.block():
                        w("cute.autovec_copy(cute.local_tile(st0_f, (4,), (v_ep,)), cute.local_tile(sEpi0[wg_tid, None], (4,), (v_ep,)))")
                        w("cute.autovec_copy(cute.local_tile(st1_f, (4,), (v_ep,)), cute.local_tile(sEpi1[wg_tid, None], (4,), (v_ep,)))")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_proxy('async.shared', space='cta')")
                    w("bar_compute.arrive_and_wait()")
                    w("if is_epi_warp:")
                    with w.block():
                        w("if k_start < t_len:")
                        with w.block():
                            if not nondet_dq:
                                w("with cute.arch.elect_one():")
                                with w.block():
                                    w("s_v0, g_v0 = cpasync.tma_partition(tma_dv, Int32(0), cute.make_layout(1), cute.group_modes(sEpi0, 0, 2), cute.group_modes(cute.local_tile(mDV, (128, 32), (kv_blk_cta, epi_c0, dkv_out_head, batch)), 0, 2))")
                                    w("s_v1, g_v1 = cpasync.tma_partition(tma_dv, Int32(0), cute.make_layout(1), cute.group_modes(sEpi1, 0, 2), cute.group_modes(cute.local_tile(mDV, (128, 32), (kv_blk_cta, epi_c1, dkv_out_head, batch)), 0, 2))")
                                    w("cute.copy(tma_dv, s_v0, g_v0)")
                                    w("cute.copy(tma_dv, s_v1, g_v1)")
                            else:
                                w("s_v0, g_v0 = cpasync.tma_partition(tma_dv, Int32(0), cute.make_layout(1), cute.group_modes(sEpi0, 0, 2), cute.group_modes(cute.local_tile(mDV, (128, 32), (kv_blk_cta, epi_c0, dkv_out_head, batch)), 0, 2))")
                                w("s_v1, g_v1 = cpasync.tma_partition(tma_dv, Int32(0), cute.make_layout(1), cute.group_modes(sEpi1, 0, 2), cute.group_modes(cute.local_tile(mDV, (128, 32), (kv_blk_cta, epi_c1, dkv_out_head, batch)), 0, 2))")
                                w("cute.copy(tma_dv, s_v0, g_v0)")
                                w("cute.copy(tma_dv, s_v1, g_v1)")
                            w("cute.arch.cp_async_bulk_commit_group()")
                        w("cute.arch.cp_async_bulk_wait_group(0, read=True)")
            else:
                # D=64: compute_0 (wg_id=0) drains tDK, compute_1 (wg_id=1) drains tDV IN PARALLEL!
                # Both wait dv_pipe & dk_pipe (MMA commits both back-to-back) -> ONLY 2 LDTM total!
                w(f"dkv_col = cute.arch.make_warp_uniform(Int32({t_dk_col}) if wg_id == Int32(0) else Int32({t_dv_col}))")
                w("tDKV_wg = cute.local_tile(cute.make_tensor(tmem_ptr + dkv_col, c_ts_fake.layout)[(None, None), 0, 0], (128, 64), (0, 0))")
                w("tDKV_ld0 = thr_ld_32.partition_S(cute.local_tile(tDKV_wg, (128, 32), (0, 0)))")
                w("tDKV_ld1 = thr_ld_32.partition_S(cute.local_tile(tDKV_wg, (128, 32), (0, 1)))")
                w("dv_pipe.consumer_wait(dv_cons)")
                w("dk_pipe.consumer_wait(dk_cons)")
                w("cute.copy(tiled_ld_32, tDKV_ld0, rST_0)")
                w("cute.copy(tiled_ld_32, tDKV_ld1, rST_1)")
                w("if cutlass.const_expr(not allow_racy):")
                with w.block():
                    w("cute.arch.fence_view_async_tmem_load()")
                w("cute.arch.sync_warp()")
                w("with cute.arch.elect_one():")
                with w.block():
                    w("dv_pipe.consumer_release(dv_cons)")
                    w("dk_pipe.consumer_release(dk_cons)")
                w("dv_cons.advance()")
                w("dk_cons.advance()")
                if pack_factor == 0:
                    # 16 KiB BF16 K_SW128: compute_0 -> sK (16 KiB), compute_1 -> sV (16 KiB)
                    w("epi_u32 = Uint32(storage.sK.data_ptr().toint()) if wg_id == Int32(0) else Uint32(storage.sV.data_ptr().toint())")
                    w(f"sEpi_ptr = cute.make_ptr({qkv_ct}, epi_u32, cute.AddressSpace.smem, assumed_align=128)")
                    w(f"sEpi_bf = cute.make_tensor(cute.recast_ptr(sEpi_ptr, lay_dkv_epi.inner, dtype={qkv_ct}), lay_dkv_epi.outer)")
                    w("sc_epi = sm_scale if wg_id == Int32(0) else Float32(1.0)")
                    w("sc_pair = (sc_epi, sc_epi)")
                    for half_i, st_arr in ((0, "st0_f"), (1, "st1_f")):
                        w("for c2 in cutlass.range_constexpr(16):")
                        with w.block():
                            w(f"e0, e1 = cute.arch.mul_packed_f32x2(({st_arr}[c2 * 2], {st_arr}[c2 * 2 + 1]), sc_pair)")
                            w(f"bf0_u32[c2] = {cvt_16x2}(e0, e1)")
                        w("for v_ep in cutlass.range_constexpr(4):")
                        with w.block():
                            w(f"cute.autovec_copy(cute.local_tile(bf0_flat, (8,), (v_ep,)), cute.local_tile(sEpi_bf[wg_tid, None], (8,), ({half_i * 4} + v_ep,)))")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_proxy('async.shared', space='cta')")
                    w("bar_compute.arrive_and_wait()")
                    w("if is_epi_warp:")
                    with w.block():
                        w("if k_start < t_len:")
                        with w.block():
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w("if wg_id == Int32(0):")
                                with w.block():
                                    w("s_ep, g_ep = cpasync.tma_partition(tma_dk, Int32(0), cute.make_layout(1), cute.group_modes(sEpi_bf, 0, 2), cute.group_modes(cute.local_tile(mDK, (128, 64), (kv_blk_cta, 0, dkv_out_head, batch)), 0, 2))")
                                    w("cute.copy(tma_dk, s_ep, g_ep)")
                                w("else:")
                                with w.block():
                                    w("s_ep, g_ep = cpasync.tma_partition(tma_dv, Int32(0), cute.make_layout(1), cute.group_modes(sEpi_bf, 0, 2), cute.group_modes(cute.local_tile(mDV, (128, 64), (kv_blk_cta, 0, dkv_out_head, batch)), 0, 2))")
                                    w("cute.copy(tma_dv, s_ep, g_ep)")
                            w("cute.arch.cp_async_bulk_commit_group()")
                        w("cute.arch.cp_async_bulk_wait_group(0, read=True)")
                else:
                    # pack_factor > 0 (FP32, 32 KiB per WG): compute_0 -> sDS[0..32K), compute_1 -> sK (16K) + sV (16K)!
                    w("epi0_u32 = Uint32(storage.sDS.data_ptr().toint()) if wg_id == Int32(0) else Uint32(storage.sK.data_ptr().toint())")
                    w("epi1_u32 = (Uint32(storage.sDS.data_ptr().toint()) + Uint32(16384)) if wg_id == Int32(0) else Uint32(storage.sV.data_ptr().toint())")
                    w("sEpi0_ptr = cute.make_ptr(Float32, epi0_u32, cute.AddressSpace.smem, assumed_align=128)")
                    w("sEpi1_ptr = cute.make_ptr(Float32, epi1_u32, cute.AddressSpace.smem, assumed_align=128)")
                    w("sEpi0 = cute.make_tensor(cute.recast_ptr(sEpi0_ptr, lay_dkv_epi.inner, dtype=Float32), lay_dkv_epi.outer)")
                    w("sEpi1 = cute.make_tensor(cute.recast_ptr(sEpi1_ptr, lay_dkv_epi.inner, dtype=Float32), lay_dkv_epi.outer)")
                    w("for v_ep in cutlass.range_constexpr(8):")
                    with w.block():
                        w("cute.autovec_copy(cute.local_tile(st0_f, (4,), (v_ep,)), cute.local_tile(sEpi0[wg_tid, None], (4,), (v_ep,)))")
                        w("cute.autovec_copy(cute.local_tile(st1_f, (4,), (v_ep,)), cute.local_tile(sEpi1[wg_tid, None], (4,), (v_ep,)))")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_proxy('async.shared', space='cta')")
                    w("bar_compute.arrive_and_wait()")
                    w("if is_epi_warp:")
                    with w.block():
                        w("if k_start < t_len:")
                        with w.block():
                            if not nondet_dq:
                                w("with cute.arch.elect_one():")
                                with w.block():
                                    w("if wg_id == Int32(0):")
                                    with w.block():
                                        w("s_0, g_0 = cpasync.tma_partition(tma_dk, Int32(0), cute.make_layout(1), cute.group_modes(sEpi0, 0, 2), cute.group_modes(cute.local_tile(mDK, (128, 32), (kv_blk_cta, 0, dkv_out_head, batch)), 0, 2))")
                                        w("s_1, g_1 = cpasync.tma_partition(tma_dk, Int32(0), cute.make_layout(1), cute.group_modes(sEpi1, 0, 2), cute.group_modes(cute.local_tile(mDK, (128, 32), (kv_blk_cta, 1, dkv_out_head, batch)), 0, 2))")
                                        w("cute.copy(tma_dk, s_0, g_0)")
                                        w("cute.copy(tma_dk, s_1, g_1)")
                                    w("else:")
                                    with w.block():
                                        w("s_0, g_0 = cpasync.tma_partition(tma_dv, Int32(0), cute.make_layout(1), cute.group_modes(sEpi0, 0, 2), cute.group_modes(cute.local_tile(mDV, (128, 32), (kv_blk_cta, 0, dkv_out_head, batch)), 0, 2))")
                                        w("s_1, g_1 = cpasync.tma_partition(tma_dv, Int32(0), cute.make_layout(1), cute.group_modes(sEpi1, 0, 2), cute.group_modes(cute.local_tile(mDV, (128, 32), (kv_blk_cta, 1, dkv_out_head, batch)), 0, 2))")
                                        w("cute.copy(tma_dv, s_0, g_0)")
                                        w("cute.copy(tma_dv, s_1, g_1)")
                            else:
                                w("if wg_id == Int32(0):")
                                with w.block():
                                    w("s_0, g_0 = cpasync.tma_partition(tma_dk, Int32(0), cute.make_layout(1), cute.group_modes(sEpi0, 0, 2), cute.group_modes(cute.local_tile(mDK, (128, 32), (kv_blk_cta, 0, dkv_out_head, batch)), 0, 2))")
                                    w("s_1, g_1 = cpasync.tma_partition(tma_dk, Int32(0), cute.make_layout(1), cute.group_modes(sEpi1, 0, 2), cute.group_modes(cute.local_tile(mDK, (128, 32), (kv_blk_cta, 1, dkv_out_head, batch)), 0, 2))")
                                    w("cute.copy(tma_dk, s_0, g_0)")
                                    w("cute.copy(tma_dk, s_1, g_1)")
                                w("else:")
                                with w.block():
                                    w("s_0, g_0 = cpasync.tma_partition(tma_dv, Int32(0), cute.make_layout(1), cute.group_modes(sEpi0, 0, 2), cute.group_modes(cute.local_tile(mDV, (128, 32), (kv_blk_cta, 0, dkv_out_head, batch)), 0, 2))")
                                    w("s_1, g_1 = cpasync.tma_partition(tma_dv, Int32(0), cute.make_layout(1), cute.group_modes(sEpi1, 0, 2), cute.group_modes(cute.local_tile(mDV, (128, 32), (kv_blk_cta, 1, dkv_out_head, batch)), 0, 2))")
                                    w("cute.copy(tma_dv, s_0, g_0)")
                                    w("cute.copy(tma_dv, s_1, g_1)")
                            w("cute.arch.cp_async_bulk_commit_group()")
                        w("cute.arch.cp_async_bulk_wait_group(0, read=True)")
        if block_mask and pack_factor == 0:
            # Zero-step KV block guard: when a sparse KV block touches 0 Q blocks, zero-store dK and dV via TMA!
            w("else:")
            with w.block():
                if bd == 128:
                    w("epi_z_u32 = Uint32(storage.sK.data_ptr().toint()) if wg_id == Int32(0) else Uint32(storage.sV.data_ptr().toint())")
                    w(f"sZ_ptr = cute.make_ptr({qkv_ct}, epi_z_u32, cute.AddressSpace.smem, assumed_align=128)")
                    w(f"sZ_epi = cute.make_tensor(cute.recast_ptr(sZ_ptr, lay_dkv_epi.inner, dtype={qkv_ct}), lay_dkv_epi.outer)")
                    w("for c2 in cutlass.range_constexpr(16):")
                    with w.block():
                        w("bf0_u32[c2] = Uint32(0)")
                        w("bf1_u32[c2] = Uint32(0)")
                    w("for v_ep in cutlass.range_constexpr(4):")
                    with w.block():
                        w("cute.autovec_copy(cute.local_tile(bf0_flat, (8,), (v_ep,)), cute.local_tile(sZ_epi[wg_tid, None], (8,), (v_ep,)))")
                        w("cute.autovec_copy(cute.local_tile(bf1_flat, (8,), (v_ep,)), cute.local_tile(sZ_epi[wg_tid, None], (8,), (4 + v_ep,)))")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_proxy('async.shared', space='cta')")
                    w("bar_compute.arrive_and_wait()")
                    w("if is_epi_warp:")
                    with w.block():
                        w("if k_start < t_len:")
                        with w.block():
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w("sz_k, gz_k = cpasync.tma_partition(tma_dk, Int32(0), cute.make_layout(1), cute.group_modes(sZ_epi, 0, 2), cute.group_modes(cute.local_tile(mDK, (128, 64), (kv_blk_cta, wg_id, dkv_out_head, batch)), 0, 2))")
                                w("cute.copy(tma_dk, sz_k, gz_k)")
                                w("sz_v, gz_v = cpasync.tma_partition(tma_dv, Int32(0), cute.make_layout(1), cute.group_modes(sZ_epi, 0, 2), cute.group_modes(cute.local_tile(mDV, (128, 64), (kv_blk_cta, wg_id, dkv_out_head, batch)), 0, 2))")
                                w("cute.copy(tma_dv, sz_v, gz_v)")
                            w("cute.arch.cp_async_bulk_commit_group()")
                        w("cute.arch.cp_async_bulk_wait_group(0, read=True)")
                else:
                    w("epi_z_u32 = Uint32(storage.sK.data_ptr().toint()) if wg_id == Int32(0) else Uint32(storage.sV.data_ptr().toint())")
                    w(f"sZ_ptr = cute.make_ptr({qkv_ct}, epi_z_u32, cute.AddressSpace.smem, assumed_align=128)")
                    w(f"sZ_epi = cute.make_tensor(cute.recast_ptr(sZ_ptr, lay_dkv_epi.inner, dtype={qkv_ct}), lay_dkv_epi.outer)")
                    w("for c2 in cutlass.range_constexpr(16):")
                    with w.block():
                        w("bf0_u32[c2] = Uint32(0)")
                    w("for v_ep in cutlass.range_constexpr(4):")
                    with w.block():
                        w("cute.autovec_copy(cute.local_tile(bf0_flat, (8,), (v_ep,)), cute.local_tile(sZ_epi[wg_tid, None], (8,), (v_ep,)))")
                        w("cute.autovec_copy(cute.local_tile(bf0_flat, (8,), (v_ep,)), cute.local_tile(sZ_epi[wg_tid, None], (8,), (4 + v_ep,)))")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_proxy('async.shared', space='cta')")
                    w("bar_compute.arrive_and_wait()")
                    w("if is_epi_warp:")
                    with w.block():
                        w("if k_start < t_len:")
                        with w.block():
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w("if wg_id == Int32(0):")
                                with w.block():
                                    w("sz_k, gz_k = cpasync.tma_partition(tma_dk, Int32(0), cute.make_layout(1), cute.group_modes(sZ_epi, 0, 2), cute.group_modes(cute.local_tile(mDK, (128, 64), (kv_blk_cta, 0, dkv_out_head, batch)), 0, 2))")
                                    w("cute.copy(tma_dk, sz_k, gz_k)")
                                w("else:")
                                with w.block():
                                    w("sz_v, gz_v = cpasync.tma_partition(tma_dv, Int32(0), cute.make_layout(1), cute.group_modes(sZ_epi, 0, 2), cute.group_modes(cute.local_tile(mDV, (128, 64), (kv_blk_cta, 0, dkv_out_head, batch)), 0, 2))")
                                    w("cute.copy(tma_dv, sz_v, gz_v)")
                            w("cute.arch.cp_async_bulk_commit_group()")
                        w("cute.arch.cp_async_bulk_wait_group(0, read=True)")
        if persistent:
            w("bar_compute.arrive_and_wait()")
            w("if tidx == Int32(128):")
            with w.block():
                w("cute.arch.mbarrier_arrive(storage.epi_done_mbar.data_ptr())")
            w("work_n_ord = work_n_ord + step_wn_in")
            w("rem_bh = rem_bh + step_rem_in")
            w("if rem_bh >= bh_grid_in:")
            with w.block():
                w("rem_bh = rem_bh - bh_grid_in")
                w("work_n_ord = work_n_ord + Int32(1)")
    w("pt_pipe.producer_tail(pt_prod)")
    w("dst_pipe.producer_tail(dst_prod)")
    w("ds_pipe.producer_tail(ds_prod)")


def emit_dq_reduce_wg(
    w: _W,
    *,
    bd: int,
    is_2cta: bool,
    pack_gqa_5d: bool,
    nondet_dq: bool,
    use_spt: bool,
    dq_fp16: bool = False,
    dq_fp16_prescale: float = 32.0,
    causal: bool = True,
    block_mask: bool = False,
    persistent: bool = False,
    dq_chunk_cols: int = 16,
    emit_tile_coords: Callable[..., None] | None = None,
) -> None:
    """Emit dedicated dq_reduce warpgroup (w0..3, 128 threads):
      - Warp-leader ``elect_one()`` arrivals on ``dq_pipe`` and TMA bulk reduce (zero 32-lane loop).
      - Deterministic mode: poll ``ld.global.acquire.gpu`` BEFORE ``dq_pipe.consumer_wait``,
        then 1-m_block delayed ``red.async.release.gpu.global.add.s32``.
      - Opt-in ``dq_chunk_cols=8`` (2-CTA FP32): 4-stage x 4 KiB SMEM ring (same 16 KiB SMEM)
        with ``cp_async_bulk_wait_group(3, read=True)`` for deeper TMA bulk reduce pipelining.
      - Opt-in ``dq_fp16=True``: prescale by ``dq_fp16_prescale`` + ``cvt.rn.f16x2.f32`` +
        ``cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16`` (halves atomic bytes
        and halves 2-CTA reduce chunks from 4 -> 2!).
    """
    full_tile_d64 = (not is_2cta and bd == 64)
    if dq_fp16:
        chunk_cols = 32 if is_2cta else 16
        dq_stages = 2
        chunk_bytes = 128 * chunk_cols * 2       # 8,192 B (2-CTA, 2 chunks/step!) or 4,096 B (1-CTA D=128, 8 chunks)
        n_chunks = 1 if full_tile_d64 else (2 if is_2cta else 8)
    else:
        chunk_cols = 8 if (is_2cta and int(dq_chunk_cols) == 8) else 16
        dq_stages = 4 if chunk_cols == 8 else 2
        chunk_bytes = 128 * chunk_cols * 4       # 4,096 B (4-stage) or 8,192 B (2-stage)
        n_chunks = 1 if full_tile_d64 else ((64 // chunk_cols) if is_2cta else 8)
    v4_per_chunk = chunk_cols // 4
    wait_grp_read = dq_stages - 1
    per_warp_dq = False  # Single-warp bulk reduce beats per-warp on B200
    warp_chunk_bytes = chunk_bytes // 4
    cyclic_qb = bool((not causal) and nondet_dq and (not block_mask))

    w("# ---- Role 0: Dedicated dQ Reduce Warpgroup (warps 0..3, 128 threads)")
    w("bar_dq = pipeline.NamedBarrier(barrier_id=3, num_threads=128)")
    w("is_dq_tma_warp = cute.arch.make_warp_uniform(warp_id == Int32(0))")
    w("ld_dq_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32, tcgen05.Pack.NONE), Float32)")
    w("tDQ_v = tDQ[(None, None), 0, 0]")
    if is_2cta:
        w("tiled_ld_dq = tcgen05.make_tmem_copy(ld_dq_atom, tDQ_v)")
        w("thr_ld_dq = tiled_ld_dq.get_slice(tidx)")
        w("tDQ_ld_all = thr_ld_dq.partition_S(tDQ_v)")
        w("rDQ_64 = cute.make_rmem_tensor(thr_ld_dq.partition_D(cute.make_identity_tensor((64, 128))).shape, Float32)")
        w("dq64_f = cute.make_tensor(rDQ_64.iterator, cute.make_layout((64,)))")
        if dq_fp16:
            w("dq64_u32 = cute.make_tensor(cute.recast_ptr(rDQ_64.iterator, dtype=Uint32), cute.make_layout((32,)))")
    else:
        w("tDQ_c0 = cute.local_tile(tDQ_v, (128, 32), (0, 0))")
        w("tiled_ld_dq = tcgen05.make_tmem_copy(ld_dq_atom, tDQ_c0)")
        w("thr_ld_dq = tiled_ld_dq.get_slice(tidx)")
        w("rDQ_0 = cute.make_rmem_tensor(thr_ld_dq.partition_D(cute.make_identity_tensor((128, 32))).shape, Float32)")
        w("rDQ_1 = cute.make_rmem_tensor(thr_ld_dq.partition_D(cute.make_identity_tensor((128, 32))).shape, Float32)")
        w("dq0_f = cute.make_tensor(rDQ_0.iterator, cute.make_layout((32,)))")
        w("dq1_f = cute.make_tensor(rDQ_1.iterator, cute.make_layout((32,)))")
        if dq_fp16:
            w("dq0_u32 = cute.make_tensor(cute.recast_ptr(rDQ_0.iterator, dtype=Uint32), cute.make_layout((16,)))")
            w("dq1_u32 = cute.make_tensor(cute.recast_ptr(rDQ_1.iterator, dtype=Uint32), cute.make_layout((16,)))")
        w("tDQ_ld0 = thr_ld_dq.partition_S(cute.local_tile(tDQ_v, (128, 32), (0, 0)))")
        w("tDQ_ld1 = thr_ld_dq.partition_S(cute.local_tile(tDQ_v, (128, 32), (0, 1)))")
        if bd == 128:
            w("tDQ_ld2 = thr_ld_dq.partition_S(cute.local_tile(tDQ_v, (128, 32), (0, 2)))")
            w("tDQ_ld3 = thr_ld_dq.partition_S(cute.local_tile(tDQ_v, (128, 32), (0, 3)))")

    w("dq_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    w("dq_base_u64 = Uint64(dq_accum.iterator.toint())")
    w("sdq_base_u32 = Uint32(sdQaccum.iterator.toint())")
    w(f"dq_tile_elems = Int64({128 * bd})")
    w("dq_st = Int32(0)")
    if dq_fp16:
        w(f"fp16_pre = (Float32({dq_fp16_prescale!r}), Float32({dq_fp16_prescale!r}))")
    if per_warp_dq:
        w(f"warp_ch_off_u64 = Uint64(warp_id * Int32({warp_chunk_bytes}))")
        w(f"warp_ch_off_u32 = Uint32(warp_id * Int32({warp_chunk_bytes}))")
    if not nondet_dq:
        w("dq_sem_base_u64 = Uint64(dq_sem.iterator.toint())")
    if persistent:
        emit_persistent_tile_preamble(w, is_2cta=is_2cta)
    tile_ctx = w.block() if persistent else nullcontext()
    with tile_ctx:
        if persistent and emit_tile_coords is not None:
            emit_tile_coords(need_hq_start=True)
        w("if total_steps > Int32(0):")
        with w.block():
            if not nondet_dq:
                if block_mask:
                    w("use_delayed_rel = False")
                else:
                    w("use_delayed_rel = (n_qb >= Int32(16))")
                w("prev_sem_u64 = Uint64(0)")
                w("has_prev_sem = Int32(0)")
            w("h_q_cur = h_q_start")
            w("q_step = Int32(0)")
            if not block_mask:
                if cyclic_qb:
                    w("qb_init = work_n")
                    w("qb = qb_init")
                else:
                    w("qb = qb_start")
            w("for step in range(0, total_steps, 1, unroll=1):")
            with w.block():
                if block_mask:
                    w("qb = cute.arch.make_warp_uniform(q_indices[bm_row, q_step] & Int32(0x7FFFFFFF))")
                if not nondet_dq:
                    if pack_gqa_5d:
                        if is_2cta:
                            w("sem_off = ((Int64(batch) * Int64(h_q_pairs) + Int64(h_q_cur)) * Int64(qb_end) + Int64(qb)) * Int64(2) + Int64(cta_rank)")
                            w("n_blk_max = cutlass.min((qb >> Int32(2)) + Int32(1), n_kv_tiles)" if causal else "n_blk_max = n_kv_tiles")
                        else:
                            w("sem_off = (Int64(batch) * Int64(h_q_pairs) + Int64(h_q_cur)) * Int64(qb_end) + Int64(qb)")
                            w("n_blk_max = cutlass.min((qb >> Int32(1)) + Int32(1), n_kv_tiles)" if causal else "n_blk_max = n_kv_tiles")
                    elif is_2cta:
                        w("sem_off = Int64(batch) * Int64(dq_sem.stride[0]) + Int64(h_q_cur) * Int64(dq_sem.stride[1]) + Int64(qb) * Int64(dq_sem.stride[2]) + Int64(cta_rank)")
                        w("n_blk_max = cutlass.min((qb >> Int32(1)) + Int32(1), n_kv_tiles)" if causal else "n_blk_max = n_kv_tiles")
                    else:
                        w("sem_off = Int64(batch) * Int64(dq_sem.stride[0]) + Int64(h_q_cur) * Int64(dq_sem.stride[1]) + Int64(qb)")
                        w("n_blk_max = cutlass.min(qb + Int32(1), n_kv_tiles)" if causal else "n_blk_max = n_kv_tiles")
                    if block_mask:
                        w("lock_val = cute.arch.make_warp_uniform(q_sem_ranks[bm_row, q_step])")
                    elif use_spt:
                        w("lock_val = n_blk_max - Int32(1) - work_n")
                    else:
                        w("lock_val = work_n")
                    w("sem_u64 = dq_sem_base_u64 + Uint64(sem_off) * Uint64(4)")
                    w("if is_dq_tma_warp:")
                    with w.block():
                        w("with cute.arch.elect_one():")
                        with w.block():
                            w('sem_cur = cute.arch.load(dq_sem.iterator + sem_off, Int32, sem="acquire", scope="gpu")')
                            w("while sem_cur != lock_val:")
                            with w.block():
                                w("cute.arch.nanosleep(sleep_time=32)")
                                w('sem_cur = cute.arch.load(dq_sem.iterator + sem_off, Int32, sem="acquire", scope="gpu")')
                    w("bar_dq.arrive_and_wait()")

                h_dim_dq = "h_q_pairs" if pack_gqa_5d else "h_q"
                w(f"dq_tile_off = (Int64(batch) * Int64({h_dim_dq}) + Int64(h_q_cur)) * Int64(qb_end) * dq_tile_elems + Int64(qb) * dq_tile_elems")
                if is_2cta:
                    w("dq_tile_off = dq_tile_off + Int64(cta_rank) * Int64(8192)")
                elem_bytes = 2 if dq_fp16 else 4
                w(f"dq_tile_u64 = dq_base_u64 + Uint64(dq_tile_off) * Uint64({elem_bytes})")

                def _emit_chunk_reduce_f32(src_arr: str, src_off: int, chunk_idx: int) -> None:
                    w(f"for v4 in cutlass.range_constexpr({v4_per_chunk}):")
                    with w.block():
                        w(f"src_v = cute.local_tile({src_arr}, (4,), ({src_off // 4} + v4,))")
                        w("dst_v = cute.local_tile(sdQaccum[dq_st, tidx, None], (4,), (v4,))")
                        w("cute.autovec_copy(src_v, dst_v)")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_proxy('async.shared', space='cta')")
                    if per_warp_dq:
                        w("cute.arch.sync_warp()")
                        w("with cute.arch.elect_one():")
                        with w.block():
                            w(f"g_ch = dq_tile_u64 + Uint64({chunk_idx * chunk_bytes}) + warp_ch_off_u64")
                            w(f"s_ch = sdq_base_u32 + Uint32(dq_st * Int32({chunk_bytes})) + warp_ch_off_u32")
                            w(f"_cp_reduce_bulk_add_f32(g_ch, s_ch, Int32({warp_chunk_bytes}))")
                        w("cute.arch.cp_async_bulk_commit_group()")
                        w("cute.arch.cp_async_bulk_wait_group(1, read=True)")
                    else:
                        w("bar_dq.arrive_and_wait()")
                        w("if is_dq_tma_warp:")
                        with w.block():
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w(f"g_ch = dq_tile_u64 + Uint64({chunk_idx * chunk_bytes})")
                                w(f"s_ch = sdq_base_u32 + Uint32(dq_st * Int32({chunk_bytes}))")
                                w(f"_cp_reduce_bulk_add_f32(g_ch, s_ch, Int32({chunk_bytes}))")
                            w("cute.arch.cp_async_bulk_commit_group()")
                            w(f"cute.arch.cp_async_bulk_wait_group({wait_grp_read}, read=True)")
                        w("bar_dq.arrive_and_wait()")
                    if dq_stages == 4:
                        w("dq_st = (dq_st + Int32(1)) & Int32(3)")
                    else:
                        w("dq_st = dq_st ^ Int32(1)")

                def _emit_chunk_reduce_f16(src_u32: str, u32_off: int, u32_count: int, chunk_idx: int) -> None:
                    # u32_count is 16 (32 f16s -> 8 KiB chunk in 2-CTA) or 8 (16 f16s -> 4 KiB chunk in 1-CTA D=128)
                    n_v4 = u32_count // 4
                    w(f"for v4 in cutlass.range_constexpr({n_v4}):")
                    with w.block():
                        w(f"src_v = cute.local_tile({src_u32}, (4,), ({u32_off // 4} + v4,))")
                        w("dst_v = cute.local_tile(sdQaccum_u32[dq_st, tidx, None], (4,), (v4,))")
                        w("cute.autovec_copy(src_v, dst_v)")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_proxy('async.shared', space='cta')")
                    if per_warp_dq:
                        w("cute.arch.sync_warp()")
                        w("with cute.arch.elect_one():")
                        with w.block():
                            w(f"g_ch = dq_tile_u64 + Uint64({chunk_idx * chunk_bytes}) + warp_ch_off_u64")
                            w(f"s_ch = sdq_base_u32 + Uint32(dq_st * Int32({chunk_bytes})) + warp_ch_off_u32")
                            w(f"_cp_reduce_bulk_add_f16(g_ch, s_ch, Int32({warp_chunk_bytes}))")
                        w("cute.arch.cp_async_bulk_commit_group()")
                        w("cute.arch.cp_async_bulk_wait_group(1, read=True)")
                    else:
                        w("bar_dq.arrive_and_wait()")
                        w("if is_dq_tma_warp:")
                        with w.block():
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w(f"g_ch = dq_tile_u64 + Uint64({chunk_idx * chunk_bytes})")
                                w(f"s_ch = sdq_base_u32 + Uint32(dq_st * Int32({chunk_bytes}))")
                                w(f"_cp_reduce_bulk_add_f16(g_ch, s_ch, Int32({chunk_bytes}))")
                            w("cute.arch.cp_async_bulk_commit_group()")
                            w(f"cute.arch.cp_async_bulk_wait_group({wait_grp_read}, read=True)")
                        w("bar_dq.arrive_and_wait()")
                    if dq_stages == 4:
                        w("dq_st = (dq_st + Int32(1)) & Int32(3)")
                    else:
                        w("dq_st = dq_st ^ Int32(1)")

                w("dq_pipe.consumer_wait(dq_cons)")
                if is_2cta:
                    w("cute.copy(tiled_ld_dq, tDQ_ld_all, rDQ_64)")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_view_async_tmem_load()")
                    w("cute.arch.sync_warp()")
                    w("with cute.arch.elect_one():")
                    with w.block():
                        w("dq_pipe.consumer_release(dq_cons)")
                    w("dq_cons.advance()")
                    if dq_fp16:
                        # Prescale & pack 64 f32 -> 32 u32 (64 f16) in-place, then 2 x 8 KiB FP16 TMA bulk reduces!
                        w("for c2 in cutlass.range_constexpr(32):")
                        with w.block():
                            w("p0, p1 = cute.arch.mul_packed_f32x2((dq64_f[c2 * 2], dq64_f[c2 * 2 + 1]), fp16_pre)")
                            w("dq64_u32[c2] = _cvt_f16x2(p0, p1)")
                        _emit_chunk_reduce_f16("dq64_u32", 0, 16, 0)
                        _emit_chunk_reduce_f16("dq64_u32", 16, 16, 1)
                    else:
                        for ch in range(64 // chunk_cols):
                            _emit_chunk_reduce_f32("dq64_f", ch * chunk_cols, ch)
                elif full_tile_d64:
                    w("cute.copy(tiled_ld_dq, tDQ_ld0, rDQ_0)")
                    w("cute.copy(tiled_ld_dq, tDQ_ld1, rDQ_1)")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_view_async_tmem_load()")
                    w("cute.arch.sync_warp()")
                    w("with cute.arch.elect_one():")
                    with w.block():
                        w("dq_pipe.consumer_release(dq_cons)")
                    w("dq_cons.advance()")
                    if dq_fp16:
                        w("for c2 in cutlass.range_constexpr(16):")
                        with w.block():
                            w("p0, p1 = cute.arch.mul_packed_f32x2((dq0_f[c2 * 2], dq0_f[c2 * 2 + 1]), fp16_pre)")
                            w("dq0_u32[c2] = _cvt_f16x2(p0, p1)")
                            w("q0, q1 = cute.arch.mul_packed_f32x2((dq1_f[c2 * 2], dq1_f[c2 * 2 + 1]), fp16_pre)")
                            w("dq1_u32[c2] = _cvt_f16x2(q0, q1)")
                        w("for v4 in cutlass.range_constexpr(2):")
                        with w.block():
                            w("cute.autovec_copy(cute.local_tile(dq0_u32, (4,), (v4,)), cute.local_tile(sdQaccum_u32[dq_st, 0, tidx, None], (4,), (v4,)))")
                            w("cute.autovec_copy(cute.local_tile(dq0_u32, (4,), (2 + v4,)), cute.local_tile(sdQaccum_u32[dq_st, 1, tidx, None], (4,), (v4,)))")
                            w("cute.autovec_copy(cute.local_tile(dq1_u32, (4,), (v4,)), cute.local_tile(sdQaccum_u32[dq_st, 2, tidx, None], (4,), (v4,)))")
                            w("cute.autovec_copy(cute.local_tile(dq1_u32, (4,), (2 + v4,)), cute.local_tile(sdQaccum_u32[dq_st, 3, tidx, None], (4,), (v4,)))")
                        w("if cutlass.const_expr(not allow_racy):")
                        with w.block():
                            w("cute.arch.fence_proxy('async.shared', space='cta')")
                        w("bar_dq.arrive_and_wait()")
                        w("if is_dq_tma_warp:")
                        with w.block():
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w("s_ch = sdq_base_u32 + Uint32(dq_st * Int32(16384))")
                                w("_cp_reduce_bulk_add_f16(dq_tile_u64, s_ch, Int32(16384))")
                            w("cute.arch.cp_async_bulk_commit_group()")
                            w("cute.arch.cp_async_bulk_wait_group(1, read=True)")
                        w("bar_dq.arrive_and_wait()")
                        w("dq_st = dq_st ^ Int32(1)")
                    else:
                        w("for v4 in cutlass.range_constexpr(4):")
                        with w.block():
                            w("cute.autovec_copy(cute.local_tile(dq0_f, (4,), (v4,)), cute.local_tile(sdQaccum[dq_st, 0, tidx, None], (4,), (v4,)))")
                            w("cute.autovec_copy(cute.local_tile(dq0_f, (4,), (4 + v4,)), cute.local_tile(sdQaccum[dq_st, 1, tidx, None], (4,), (v4,)))")
                            w("cute.autovec_copy(cute.local_tile(dq1_f, (4,), (v4,)), cute.local_tile(sdQaccum[dq_st, 2, tidx, None], (4,), (v4,)))")
                            w("cute.autovec_copy(cute.local_tile(dq1_f, (4,), (4 + v4,)), cute.local_tile(sdQaccum[dq_st, 3, tidx, None], (4,), (v4,)))")
                        w("if cutlass.const_expr(not allow_racy):")
                        with w.block():
                            w("cute.arch.fence_proxy('async.shared', space='cta')")
                        w("bar_dq.arrive_and_wait()")
                        w("if is_dq_tma_warp:")
                        with w.block():
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w("s_ch = sdq_base_u32 + Uint32(dq_st * Int32(32768))")
                                w("_cp_reduce_bulk_add_f32(dq_tile_u64, s_ch, Int32(32768))")
                            w("cute.arch.cp_async_bulk_commit_group()")
                            w("cute.arch.cp_async_bulk_wait_group(1, read=True)")
                        w("bar_dq.arrive_and_wait()")
                        w("dq_st = dq_st ^ Int32(1)")
                else:
                    w("cute.copy(tiled_ld_dq, tDQ_ld0, rDQ_0)")
                    w("cute.copy(tiled_ld_dq, tDQ_ld1, rDQ_1)")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_view_async_tmem_load()")
                    if dq_fp16:
                        w("for c2 in cutlass.range_constexpr(16):")
                        with w.block():
                            w("p0, p1 = cute.arch.mul_packed_f32x2((dq0_f[c2 * 2], dq0_f[c2 * 2 + 1]), fp16_pre)")
                            w("dq0_u32[c2] = _cvt_f16x2(p0, p1)")
                            w("q0, q1 = cute.arch.mul_packed_f32x2((dq1_f[c2 * 2], dq1_f[c2 * 2 + 1]), fp16_pre)")
                            w("dq1_u32[c2] = _cvt_f16x2(q0, q1)")
                        _emit_chunk_reduce_f16("dq0_u32", 0, 8, 0)
                        _emit_chunk_reduce_f16("dq0_u32", 8, 8, 1)
                        _emit_chunk_reduce_f16("dq1_u32", 0, 8, 2)
                        _emit_chunk_reduce_f16("dq1_u32", 8, 8, 3)
                    else:
                        _emit_chunk_reduce_f32("dq0_f", 0, 0)
                        _emit_chunk_reduce_f32("dq0_f", 16, 1)
                        _emit_chunk_reduce_f32("dq1_f", 0, 2)
                        _emit_chunk_reduce_f32("dq1_f", 16, 3)
                    w("cute.copy(tiled_ld_dq, tDQ_ld2, rDQ_0)")
                    w("cute.copy(tiled_ld_dq, tDQ_ld3, rDQ_1)")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_view_async_tmem_load()")
                    w("cute.arch.sync_warp()")
                    w("with cute.arch.elect_one():")
                    with w.block():
                        w("dq_pipe.consumer_release(dq_cons)")
                    w("dq_cons.advance()")
                    if dq_fp16:
                        w("for c2 in cutlass.range_constexpr(16):")
                        with w.block():
                            w("p0, p1 = cute.arch.mul_packed_f32x2((dq0_f[c2 * 2], dq0_f[c2 * 2 + 1]), fp16_pre)")
                            w("dq0_u32[c2] = _cvt_f16x2(p0, p1)")
                            w("q0, q1 = cute.arch.mul_packed_f32x2((dq1_f[c2 * 2], dq1_f[c2 * 2 + 1]), fp16_pre)")
                            w("dq1_u32[c2] = _cvt_f16x2(q0, q1)")
                        _emit_chunk_reduce_f16("dq0_u32", 0, 8, 4)
                        _emit_chunk_reduce_f16("dq0_u32", 8, 8, 5)
                        _emit_chunk_reduce_f16("dq1_u32", 0, 8, 6)
                        _emit_chunk_reduce_f16("dq1_u32", 8, 8, 7)
                    else:
                        _emit_chunk_reduce_f32("dq0_f", 0, 4)
                        _emit_chunk_reduce_f32("dq0_f", 16, 5)
                        _emit_chunk_reduce_f32("dq1_f", 0, 6)
                        _emit_chunk_reduce_f32("dq1_f", 16, 7)

                if not nondet_dq:
                    w("if use_delayed_rel:")
                    with w.block():
                        w("if has_prev_sem == Int32(1):")
                        with w.block():
                            w("if is_dq_tma_warp:")
                            with w.block():
                                w(f"cute.arch.cp_async_bulk_wait_group({n_chunks}, read=False)")
                                w("with cute.arch.elect_one():")
                                with w.block():
                                    w("_red_async_release_s32(prev_sem_u64, Int32(1))")
                        w("prev_sem_u64 = sem_u64")
                        w("has_prev_sem = Int32(1)")
                        w("if q_step == (n_qb - Int32(1)):")
                        with w.block():
                            w("if is_dq_tma_warp:")
                            with w.block():
                                w("cute.arch.cp_async_bulk_wait_group(0, read=False)")
                                w("with cute.arch.elect_one():")
                                with w.block():
                                    w("_red_async_release_s32(prev_sem_u64, Int32(1))")
                            w("has_prev_sem = Int32(0)")
                    w("else:")
                    with w.block():
                        w("if is_dq_tma_warp:")
                        with w.block():
                            w("cute.arch.cp_async_bulk_wait_group(0, read=False)")
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w("_red_async_release_s32(sem_u64, Int32(1))")
                w("q_step = q_step + Int32(1)")
                if block_mask:
                    w("if q_step == n_qb:")
                    with w.block():
                        w("q_step = Int32(0)")
                        w("h_q_cur = h_q_cur + Int32(1)")
                else:
                    if cyclic_qb:
                        w("qb_nxt = qb + Int32(1)")
                        w("qb = Int32(0) if qb_nxt == qb_end else qb_nxt")
                    else:
                        w("qb = qb + Int32(1)")
                    w("if q_step == n_qb:")
                    with w.block():
                        w("q_step = Int32(0)")
                        w("qb = qb_init" if cyclic_qb else "qb = qb_start")
                        w("h_q_cur = h_q_cur + Int32(1)")
        if persistent:
            w("work_n_ord = work_n_ord + step_wn_in")
            w("rem_bh = rem_bh + step_rem_in")
            w("if rem_bh >= bh_grid_in:")
            with w.block():
                w("rem_bh = rem_bh - bh_grid_in")
                w("work_n_ord = work_n_ord + Int32(1)")
    if per_warp_dq:
        w("cute.arch.cp_async_bulk_wait_group(0, read=False)")
    else:
        w("if is_dq_tma_warp:")
        with w.block():
            w("cute.arch.cp_async_bulk_wait_group(0, read=False)")
