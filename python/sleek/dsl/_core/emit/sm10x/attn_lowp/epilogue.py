# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Forward, dQ, and dK/dV epilogue emitters for SM100/SM103 ``tcgen05`` low-precision attention."""
from __future__ import annotations

from typing import Any

from ....base import dt
from .helpers import LN2_F32, LOG2_E_F32, _hi_expr, _lo_expr


def _emit_epilogue_forward(w, spec: dict[str, Any], *, has_bounds: bool, has_win: bool, masked: bool, fo: int) -> None:
    has_mx_row = bool(spec.get("has_mx_row", False))
    w("ld_f32_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32, tcgen05.Pack.NONE), Float32)")
    w("st_f32_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x32, tcgen05.Unpack.NONE), Float32)")
    w("st_p_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x16, tcgen05.Unpack.NONE), Float16)")
    w("tS_view = tStS[(None, None), 0, 0]")
    w("tP_view = cute.recast_tensor(cute.local_tile(tS_view, (BM, BN // 2), (0, 1)), Float16)")
    w("tO_view = tOtO[(None, None), 0, 0]")
    w("tiled_ld_s = tcgen05.make_tmem_copy(ld_f32_atom, tS_view)")
    w("tiled_st_p = tcgen05.make_tmem_copy(st_p_atom, tP_view)")
    w("tiled_ld_o = tcgen05.make_tmem_copy(ld_f32_atom, tO_view)")
    w("tiled_st_o = tcgen05.make_tmem_copy(st_f32_atom, tO_view)")
    w("thr_ld_s = tiled_ld_s.get_slice(tidx)")
    w("thr_st_p = tiled_st_p.get_slice(tidx)")
    w("thr_ld_o = tiled_ld_o.get_slice(tidx)")
    w("thr_st_o = tiled_st_o.get_slice(tidx)")
    w("tS_ld = thr_ld_s.partition_S(tS_view)")
    w("tP_st = thr_st_p.partition_D(tP_view)")
    w("tO_ld = thr_ld_o.partition_S(tO_view)")
    w("tO_st = thr_st_o.partition_D(tO_view)")
    w("tS_reg = cute.make_rmem_tensor(thr_ld_s.partition_D(cute.make_identity_tensor((BM, BN))).shape, Float32)")
    w("tP_reg = cute.make_rmem_tensor(thr_st_p.partition_S(cute.make_identity_tensor((BM, BN))).shape, Float16)")
    w("row_s = cute.make_tensor(tS_reg.iterator, cute.make_layout((BN,)))")
    w("row_p_f16 = cute.make_tensor(tP_reg.iterator, cute.make_layout((BN,)))")
    w("tO_reg = tS_reg")
    w("o_flat = cute.make_tensor(tO_reg.iterator, cute.make_layout((BD,)))")
    w("")
    w("s_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    w("p_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
    w("o_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    w("qi = q_start + tidx")
    if masked:
        w("row_lo = Int32(0)")
        w("if qi < seq:")
        with w.block():
            w(f"row_lo = {_lo_expr('qi', has_bounds, has_win)}")
    w("m_cur = Float32(-Float32.inf)")
    w("d_cur = Float32(0.0)")
    w("if n_it > Int32(0):")
    with w.block():
        w("for step in range(0, n_it, 1, unroll=1):")
        with w.block():
            w("kb = kb_start + step")
            w("s_pipe.consumer_wait(s_cons)")
            w("cute.copy(tiled_ld_s, tS_ld, tS_reg)")
            w("if cutlass.const_expr(not allow_racy):")
            with w.block():
                w("cute.arch.fence_view_async_tmem_load()")
            w("s_pipe.consumer_release(s_cons)")
            w("s_cons.advance()")
            w("kb_base = kb * Int32(64)")
            w("edge = (kb + Int32(1)) * Int32(64) > q_start or (q_start + Int32(128)) > seq")
            if masked:
                w("edge = edge or (kb_base < lo_last)")
            w("tile_max = Float32(-Float32.inf)")
            w("for c in cutlass.range_constexpr(64):")
            with w.block():
                w("val = row_s[c] * log2_scale")
                w("if edge:")
                with w.block():
                    w("kj = kb_base + Int32(c)")
                    w("if kj > qi or qi >= seq:")
                    with w.block():
                        w("val = Float32(-Float32.inf)")
                    if masked:
                        w("if kj < row_lo:")
                        with w.block():
                            w("val = Float32(-Float32.inf)")
                w("row_s[c] = val")
                w("tile_max = cute.arch.fmax(tile_max, val)")
            w("has_valid = tile_max > Float32(-Float32.inf)")
            w("new_max = cute.arch.fmax(m_cur, tile_max)")
            w("rho = Float32(1.0)")
            w("if has_valid:")
            with w.block():
                w("rho = cute.math.exp2(m_cur - new_max, fastmath=True) if m_cur > Float32(-Float32.inf) else Float32(0.0)")
                w("row_sum = Float32(0.0)")
                w("for c in cutlass.range_constexpr(64):")
                with w.block():
                    w("u = cute.math.exp2(row_s[c] - new_max, fastmath=True)")
                    w("row_sum = row_sum + u")
                    w("row_p_f16[c] = Float16(u)")
                w("d_cur = rho * d_cur + row_sum")
                w("m_cur = new_max")
            w("else:")
            with w.block():
                w("for c in cutlass.range_constexpr(64):")
                with w.block():
                    w("row_p_f16[c] = Float16(0.0)")
            w("p_pipe.producer_acquire(p_prod)")
            w("cute.copy(tiled_st_p, tP_reg, tP_st)")
            w("if cutlass.const_expr(not allow_racy):")
            with w.block():
                w("cute.arch.fence_view_async_tmem_store()")
            w("if step > Int32(0):")
            with w.block():
                w("o_pipe.consumer_wait(o_cons)")
                w("cute.copy(tiled_ld_o, tO_ld, tO_reg)")
                w("if cutlass.const_expr(not allow_racy):")
                with w.block():
                    w("cute.arch.fence_view_async_tmem_load()")
                w("for d in cutlass.range_constexpr(64):")
                with w.block():
                    w("o_flat[d] = o_flat[d] * rho")
                w("cute.copy(tiled_st_o, tO_reg, tO_st)")
                w("if cutlass.const_expr(not allow_racy):")
                with w.block():
                    w("cute.arch.fence_view_async_tmem_store()")
                w("o_pipe.consumer_release(o_cons)")
                w("o_cons.advance()")
            w("p_pipe.producer_commit(p_prod)")
            w("p_prod.advance()")
        # Drain final O
        w("o_pipe.consumer_wait(o_cons)")
        w("cute.copy(tiled_ld_o, tO_ld, tO_reg)")
        w("if cutlass.const_expr(not allow_racy):")
        with w.block():
            w("cute.arch.fence_view_async_tmem_load()")
        w("o_pipe.consumer_release(o_cons)")
        w("o_cons.advance()")
    w("else:")
    with w.block():
        w("tO_reg.fill(Float32(0.0))")
    w("p_pipe.producer_tail(p_prod)")
    w("divisor = d_cur")
    w("if divisor == Float32(0.0):")
    with w.block():
        w("divisor = Float32(1.0)")
    w("inv_div = Float32(1.0) / divisor")
    w("for d in cutlass.range_constexpr(64):")
    with w.block():
        w("o_flat[d] = o_flat[d] * inv_div")
    w("if qi < seq:")
    with w.block():
        w("eff_m = m_cur if m_cur > Float32(-Float32.inf) else Float32(0.0)")
        w("lse_v[bh, qi] = (eff_m + cute.math.log2(divisor, fastmath=True)) * Float32(LN2)")
    w(f"_store_row_2d(o_flat, out_v, batch_base, qi, seq, head, {fo})")
    if has_mx_row:
        w("_quantize_row_reg(o_flat, mx_qr_v, mx_sfr, batch_base, qi, seq, head * Int32(64))")


def _emit_epilogue_dq_saved(w, spec: dict[str, Any], *, has_bounds: bool, has_win: bool, masked: bool, fo: int) -> None:
    has_dq = bool(spec.get("has_dq", True))
    has_rope = bool(spec.get("has_rope", False))
    has_mx = bool(spec.get("has_mx", False))
    has_qk_rstd = bool(spec.get("has_qk_rstd", False))
    dq_bf16 = spec.get("dq_dt") == dt.bf16

    w("ld_32_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32, tcgen05.Pack.NONE), Float32)")
    w("st_16_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x16, tcgen05.Unpack.NONE), Float16)")
    w("tDP_v = tDP[(None, None), 0, 0]")
    w("tS_v = tStS[(None, None), 0, 0]")
    w("tDQ_v = tDQ[(None, None), 0, 0]")
    w("tDP_c0 = cute.local_tile(tDP_v, (BM, 32), (0, 0))")
    w("tDP_c1 = cute.local_tile(tDP_v, (BM, 32), (0, 1))")
    w("tS_c0 = cute.local_tile(tS_v, (BM, 32), (0, 0))")
    w("tS_c1 = cute.local_tile(tS_v, (BM, 32), (0, 1))")
    # tDS sits at cols [192..224) = 32 FP32 cols recast to (128, 64) Float16
    w("tDS_f32 = cute.make_tensor(tmem_ptr + 192, tS_c0.layout)")
    w("tDS_v = cute.recast_tensor(tDS_f32, Float16)")
    w("tDS_c0 = cute.local_tile(tDS_v, (BM, 32), (0, 0))")
    w("tDS_c1 = cute.local_tile(tDS_v, (BM, 32), (0, 1))")
    w("tiled_ld_32 = tcgen05.make_tmem_copy(ld_32_atom, tS_c0)")
    w("tiled_st_16 = tcgen05.make_tmem_copy(st_16_atom, tDS_c0)")
    w("tiled_ld_dq = tcgen05.make_tmem_copy(ld_32_atom, tDQ_v)")
    w("thr_ld_32 = tiled_ld_32.get_slice(tidx)")
    w("thr_st_16 = tiled_st_16.get_slice(tidx)")
    w("thr_ld_dq = tiled_ld_dq.get_slice(tidx)")
    w("tDP_ld0, tDP_ld1 = thr_ld_32.partition_S(tDP_c0), thr_ld_32.partition_S(tDP_c1)")
    w("tS_ld0, tS_ld1 = thr_ld_32.partition_S(tS_c0), thr_ld_32.partition_S(tS_c1)")
    w("tDQ_ld = thr_ld_dq.partition_S(tDQ_v)")
    w("rDP_32 = cute.make_rmem_tensor(thr_ld_32.partition_D(cute.make_identity_tensor((BM, 32))).shape, Float32)")
    w("rS_32 = cute.make_rmem_tensor(thr_ld_32.partition_D(cute.make_identity_tensor((BM, 32))).shape, Float32)")
    w("rDS_32 = cute.make_rmem_tensor(thr_st_16.partition_S(cute.make_identity_tensor((BM, 32))).shape, Float16)")
    w("dp_flat = cute.make_tensor(rDP_32.iterator, cute.make_layout((32,)))")
    w("s_flat = cute.make_tensor(rS_32.iterator, cute.make_layout((32,)))")
    w("ds_u32 = cute.make_tensor(cute.recast_ptr(rDS_32.iterator, dtype=Uint32), cute.make_layout((16,)))")
    w("")
    w("dp_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    w("s_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    w("ds_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)")
    w("dq_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    w("qi = q_start + tidx")
    w("row_lse = Float32(0.0)")
    w("if qi < seq:")
    with w.block():
        w("row_lse = lse_v[bh, qi] * Float32(LOG2_E)")
    if masked:
        w("row_lo = Int32(0)")
        w("if qi < seq:")
        with w.block():
            w(f"row_lo = {_lo_expr('qi', has_bounds, has_win)}")
    w("ls_pair = (log2_scale, log2_scale)")
    w("nlse_pair = (-row_lse, -row_lse)")
    w("del_pair = (row_delta, row_delta)")
    w("if n_it > Int32(0):")
    with w.block():
        w("for step in range(0, n_it, 1, unroll=1):")
        with w.block():
            w("kb = kb_start + step")
            w("kb_base = kb * Int32(64)")
            w("edge = (kb + Int32(1)) * Int32(64) > q_start or (q_start + Int32(128)) > seq")
            if masked:
                w("edge = edge or (kb_base < lo_last)")
            w("dp_pipe.consumer_wait(dp_cons)")
            w("s_pipe.consumer_wait(s_cons)")
            w("ds_pipe.producer_acquire(ds_prod)")
            w("ds_st = ds_prod.index")
            w("tDS_cur_f32 = cute.make_tensor(tmem_ptr + Int32(192) + ds_st * Int32(32), tS_c0.layout)")
            w("tDS_cur_v = cute.recast_tensor(tDS_cur_f32, Float16)")
            w("tDS_st0 = thr_st_16.partition_D(cute.local_tile(tDS_cur_v, (BM, 32), (0, 0)))")
            w("tDS_st1 = thr_st_16.partition_D(cute.local_tile(tDS_cur_v, (BM, 32), (0, 1)))")
            # Process 64 cols in two 32-col chunks: release dp/s right after chunk 1 load so MMA
            # starts next step's tDP/tS concurrently with chunk 1 packed f32x2 exp2 + tDS store.
            for ch in range(2):
                w(f"cute.copy(tiled_ld_32, tDP_ld{ch}, rDP_32)")
                w(f"cute.copy(tiled_ld_32, tS_ld{ch}, rS_32)")
                w("if cutlass.const_expr(not allow_racy):")
                with w.block():
                    w("cute.arch.fence_view_async_tmem_load()")
                if ch == 1:
                    w("dp_pipe.consumer_release(dp_cons)")
                    w("dp_cons.advance()")
                    w("s_pipe.consumer_release(s_cons)")
                    w("s_cons.advance()")
                w("if edge:")
                with w.block():
                    w("for c2 in cutlass.range_constexpr(16):")
                    with w.block():
                        w("v0, v1 = cute.arch.fma_packed_f32x2((s_flat[c2 * 2], s_flat[c2 * 2 + 1]), ls_pair, nlse_pair)")
                        w(f"kj0 = kb_base + Int32({ch * 32}) + Int32(c2 * 2)")
                        w("kj1 = kj0 + Int32(1)")
                        w("if kj0 > qi or qi >= seq:")
                        with w.block():
                            w("v0 = Float32(-Float32.inf)")
                        w("if kj1 > qi or qi >= seq:")
                        with w.block():
                            w("v1 = Float32(-Float32.inf)")
                        if masked:
                            w("if kj0 < row_lo:")
                            with w.block():
                                w("v0 = Float32(-Float32.inf)")
                            w("if kj1 < row_lo:")
                            with w.block():
                                w("v1 = Float32(-Float32.inf)")
                        w("p0 = cute.math.exp2(v0, fastmath=True)")
                        w("p1 = cute.math.exp2(v1, fastmath=True)")
                        w("df0, df1 = cute.arch.sub_packed_f32x2((dp_flat[c2 * 2], dp_flat[c2 * 2 + 1]), del_pair)")
                        w("ds0, ds1 = cute.arch.mul_packed_f32x2((p0, p1), (df0, df1))")
                        w("ds_u32[c2] = _cvt_f16x2(ds0, ds1)")
                w("else:")
                with w.block():
                    w("for c2 in cutlass.range_constexpr(16):")
                    with w.block():
                        w("v0, v1 = cute.arch.fma_packed_f32x2((s_flat[c2 * 2], s_flat[c2 * 2 + 1]), ls_pair, nlse_pair)")
                        w("p0 = cute.math.exp2(v0, fastmath=True)")
                        w("p1 = cute.math.exp2(v1, fastmath=True)")
                        w("df0, df1 = cute.arch.sub_packed_f32x2((dp_flat[c2 * 2], dp_flat[c2 * 2 + 1]), del_pair)")
                        w("ds0, ds1 = cute.arch.mul_packed_f32x2((p0, p1), (df0, df1))")
                        w("ds_u32[c2] = _cvt_f16x2(ds0, ds1)")
                w(f"cute.copy(tiled_st_16, rDS_32, tDS_st{ch})")
                w("if cutlass.const_expr(not allow_racy):")
                with w.block():
                    w("cute.arch.fence_view_async_tmem_store()")
            w("ds_pipe.producer_commit(ds_prod)")
            w("ds_prod.advance()")
    w("ds_pipe.producer_tail(ds_prod)")
    w("")
    # Drain tDQ post-loop
    w("rDQ = cute.make_rmem_tensor(thr_ld_dq.partition_D(cute.make_identity_tensor((BM, BD))).shape, Float32)")
    w("dq_flat = cute.make_tensor(rDQ.iterator, cute.make_layout((BD,)))")
    w("if n_it > Int32(0):")
    with w.block():
        w("dq_pipe.consumer_wait(dq_cons)")
        w("cute.copy(tiled_ld_dq, tDQ_ld, rDQ)")
        w("if cutlass.const_expr(not allow_racy):")
        with w.block():
            w("cute.arch.fence_view_async_tmem_load()")
        w("dq_pipe.consumer_release(dq_cons)")
        w("dq_cons.advance()")
    w("else:")
    with w.block():
        w("rDQ.fill(Float32(0.0))")
    if has_qk_rstd:
        w("_qk_norm_vjp_row(dq_flat, sQ_load, qk_rstd_v, batch_base, qi, seq, head, tidx)")
    w(f"_finalize_row(dq_flat, qi, seq, sc_val * gf_val, {has_rope!r}, {'cos_v' if has_rope else 'None'}, {'sin_v' if has_rope else 'None'})")
    if has_mx or has_dq:
        w("bar_epi = pipeline.NamedBarrier(barrier_id=1, num_threads=128)")
    if has_mx:
        w("rk_qr = (mx_qr_v.shape[1] // 32 + 3) // 4")
        w("rk_qc = (mx_qc_v.shape[0] // 32 + 3) // 4")
        w("_quantize_row_tma(dq_flat, sQR_epi, mx_sfr, rk_qr, batch_base, qi, seq, head * Int32(64), tidx, sStage, True)")
        w("if cutlass.const_expr(not allow_racy):")
        with w.block():
            w("cute.arch.fence_proxy('async.shared', space='cta')")
        w("bar_epi.arrive_and_wait()")
        w("if warp_id == Int32(0):")
        with w.block():
            w("with cute.arch.elect_one():")
            with w.block():
                w("s_qr_p, g_qr_p = cpasync.tma_partition(tma_qr_st, Int32(0), cute.make_layout(1), cute.group_modes(sQR_epi, 0, 2), cute.group_modes(cute.local_tile(mQR_st, (BM, BD), (owned, 0, head, batch)), 0, 2))")
                w("cute.copy(tma_qr_st, s_qr_p, g_qr_p)")
                if has_dq:
                    w("s_dq_p, g_dq_p = cpasync.tma_partition(tma_dq_st, Int32(0), cute.make_layout(1), cute.group_modes(sStage, 0, 2), cute.group_modes(cute.local_tile(mDQ_st, (BM, BD), (owned, 0, head, batch)), 0, 2))")
                    w("cute.copy(tma_dq_st, s_dq_p, g_dq_p)")
            w("cute.arch.cp_async_bulk_commit_group()")
        w("_quantize_col_stage_128_tma(sStage, sQC_epi, mx_sfc, rk_qc, batch_base, owned, seq, head * Int32(64), tidx)")
        w("if cutlass.const_expr(not allow_racy):")
        with w.block():
            w("cute.arch.fence_proxy('async.shared', space='cta')")
        w("bar_epi.arrive_and_wait()")
        w("if warp_id == Int32(0):")
        with w.block():
            w("with cute.arch.elect_one():")
            with w.block():
                w("s_qc_p, g_qc_p = cpasync.tma_partition(tma_qc_st, Int32(0), cute.make_layout(1), cute.group_modes(sQC_epi, 0, 2), cute.group_modes(cute.local_tile(mQC_st, (BM, BD), (owned, 0, head, batch)), 0, 2))")
                w("cute.copy(tma_qc_st, s_qc_p, g_qc_p)")
            w("cute.arch.cp_async_bulk_commit_group()")
            w("cute.arch.cp_async_bulk_wait_group(0, read=True)")
    elif has_dq:
        w(f"_stage_row_16(dq_flat, sStage, tidx, qi, seq, {dq_bf16!r})")
        w("if cutlass.const_expr(not allow_racy):")
        with w.block():
            w("cute.arch.fence_proxy('async.shared', space='cta')")
        w("bar_epi.arrive_and_wait()")
        w("if warp_id == Int32(0):")
        with w.block():
            w("with cute.arch.elect_one():")
            with w.block():
                w("s_dq_p, g_dq_p = cpasync.tma_partition(tma_dq_st, Int32(0), cute.make_layout(1), cute.group_modes(sStage, 0, 2), cute.group_modes(cute.local_tile(mDQ_st, (BM, BD), (owned, 0, head, batch)), 0, 2))")
                w("cute.copy(tma_dq_st, s_dq_p, g_dq_p)")
            w("cute.arch.cp_async_bulk_commit_group()")
            w("cute.arch.cp_async_bulk_wait_group(0, read=True)")


def _emit_epilogue_dkdv(
    w,
    spec: dict[str, Any],
    *,
    has_bounds: bool,
    has_win: bool,
    masked: bool,
    fo: int,
    do_tma: bool = False,
    do_tma_bf16: bool = False,
    kv_stages: int = 4,
) -> None:
    has_dkdv = bool(spec.get("has_dkdv", True))
    has_rope = bool(spec.get("has_rope", False))
    has_mx = bool(spec.get("has_mx", False))
    has_dv_gain = bool(spec.get("has_dv_gain", False))
    has_qk_rstd = bool(spec.get("has_qk_rstd", False))
    dk_bf16 = spec.get("dk_dt") == dt.bf16
    dv_bf16 = spec.get("dv_dt") == dt.bf16
    pt_ct = "BFloat16" if do_tma_bf16 else "Float16"
    pt_cvt = "_cvt_bf16x2" if do_tma_bf16 else "_cvt_f16x2"

    w("bar_epi = pipeline.NamedBarrier(barrier_id=1, num_threads=128)")
    w("ld_32_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32, tcgen05.Pack.NONE), Float32)")
    w("st_16_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x16, tcgen05.Unpack.NONE), Float16)")
    if do_tma_bf16:
        w("st_pt_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x16, tcgen05.Unpack.NONE), BFloat16)")
    w("tST_v = tST[(None, None), 0, 0]")
    w("tDPT_v = tDPT[(None, None), 0, 0]")
    w("tDK_v = tDK[(None, None), 0, 0]")
    w("tDV_v = tDV[(None, None), 0, 0]")
    w("tST_c0 = cute.local_tile(tST_v, (BM, 32), (0, 0))")
    w("tST_c1 = cute.local_tile(tST_v, (BM, 32), (0, 1))")
    w("tDPT_c0 = cute.local_tile(tDPT_v, (BM, 32), (0, 0))")
    w("tDPT_c1 = cute.local_tile(tDPT_v, (BM, 32), (0, 1))")
    # tPT aliases [0..32) (dead after tST wait_ld), tDST aliases [64..96) (dead after tDPT wait_ld)
    w(f"tPT_v = cute.recast_tensor(tST_c0, {pt_ct})")
    w("tPT_c0 = cute.local_tile(tPT_v, (BM, 32), (0, 0))")
    w("tPT_c1 = cute.local_tile(tPT_v, (BM, 32), (0, 1))")
    w("tDST_v = cute.recast_tensor(tDPT_c0, Float16)")
    w("tDST_c0 = cute.local_tile(tDST_v, (BM, 32), (0, 0))")
    w("tDST_c1 = cute.local_tile(tDST_v, (BM, 32), (0, 1))")
    w("tiled_ld_32 = tcgen05.make_tmem_copy(ld_32_atom, tST_c0)")
    w("tiled_st_16 = tcgen05.make_tmem_copy(st_16_atom, tDST_c0)")
    if do_tma_bf16:
        w("tiled_st_pt = tcgen05.make_tmem_copy(st_pt_atom, tPT_c0)")
    w("tiled_ld_64 = tcgen05.make_tmem_copy(ld_32_atom, tDK_v)")
    w("thr_ld_32 = tiled_ld_32.get_slice(tidx)")
    w("thr_st_16 = tiled_st_16.get_slice(tidx)")
    if do_tma_bf16:
        w("thr_st_pt = tiled_st_pt.get_slice(tidx)")
    w("thr_ld_64 = tiled_ld_64.get_slice(tidx)")
    w("tST_ld0, tST_ld1 = thr_ld_32.partition_S(tST_c0), thr_ld_32.partition_S(tST_c1)")
    w("tDPT_ld0, tDPT_ld1 = thr_ld_32.partition_S(tDPT_c0), thr_ld_32.partition_S(tDPT_c1)")
    if do_tma_bf16:
        w("tPT_st0, tPT_st1 = thr_st_pt.partition_D(tPT_c0), thr_st_pt.partition_D(tPT_c1)")
    else:
        w("tPT_st0, tPT_st1 = thr_st_16.partition_D(tPT_c0), thr_st_16.partition_D(tPT_c1)")
    w("tDST_st0, tDST_st1 = thr_st_16.partition_D(tDST_c0), thr_st_16.partition_D(tDST_c1)")
    w("tDK_ld = thr_ld_64.partition_S(tDK_v)")
    w("tDV_ld = thr_ld_64.partition_S(tDV_v)")
    w("rP0_32 = cute.make_rmem_tensor(thr_ld_32.partition_D(cute.make_identity_tensor((BM, 32))).shape, Float32)")
    w("rP1_32 = cute.make_rmem_tensor(thr_ld_32.partition_D(cute.make_identity_tensor((BM, 32))).shape, Float32)")
    w("rDPT_32 = cute.make_rmem_tensor(thr_ld_32.partition_D(cute.make_identity_tensor((BM, 32))).shape, Float32)")
    if do_tma_bf16:
        w("rPT_32 = cute.make_rmem_tensor(thr_st_pt.partition_S(cute.make_identity_tensor((BM, 32))).shape, BFloat16)")
    else:
        w("rPT_32 = cute.make_rmem_tensor(thr_st_16.partition_S(cute.make_identity_tensor((BM, 32))).shape, Float16)")
    w("rDST_32 = cute.recast_tensor(rPT_32, Float16)")
    w("p0_flat = cute.make_tensor(rP0_32.iterator, cute.make_layout((32,)))")
    w("p1_flat = cute.make_tensor(rP1_32.iterator, cute.make_layout((32,)))")
    w("dpt_flat = cute.make_tensor(rDPT_32.iterator, cute.make_layout((32,)))")
    w("pt_u32 = cute.make_tensor(cute.recast_ptr(rPT_32.iterator, dtype=Uint32), cute.make_layout((16,)))")
    w("dst_u32 = cute.make_tensor(cute.recast_ptr(rDST_32.iterator, dtype=Uint32), cute.make_layout((16,)))")
    w("")
    w("st_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    w("dpt_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    w("pt_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
    w("dst_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
    w("dk_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    w("dv_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    w("ki = k_start + tidx")
    w("edge_k = (k_start + Int32(128)) > seq")
    w("edge_qb_lim = owned * Int32(2) + Int32(2)")
    w("ls_pair = (log2_scale, log2_scale)")
    if do_tma:
        w("inv_gf_pair = (inv_gf_val, inv_gf_val)")

    def _emit_col_load(qb_base_expr: str, slot_expr: str) -> None:
        w("if tidx < Int32(64):")
        with w.block():
            w(f"qj_s = {qb_base_expr} + tidx")
            w("nlse_s = Float32(0.0)")
            w("ndel_s = Float32(0.0)")
            if masked:
                w("lo_s = Int32(0)")
            w("if qj_s < seq:")
            with w.block():
                w("nlse_s = -lse_v[bh, qj_s] * Float32(LOG2_E)")
                w("ndel_s = -delta_v[bh, qj_s]")
                if masked:
                    w(f"lo_s = {_lo_expr('qj_s', has_bounds, has_win)}")
            w(f"sColLse[{slot_expr}, tidx] = nlse_s")
            w(f"sColDelta[{slot_expr}, tidx] = ndel_s")
            if masked:
                w(f"sColLo[{slot_expr}, tidx] = lo_s")

    w("if n_it > Int32(0):")
    with w.block():
        # Pre-load step 0 col stats into slot 0 while MMA computes S^T(0)!
        _emit_col_load("qb_start * Int32(64)", "Int32(0)")
        w("for step in range(0, n_it, 1, unroll=1):")
        with w.block():
            w("qb = qb_start + step")
            w("qb_base = qb * Int32(64)")
            w("col_st = step & Int32(1)")
            w("bar_epi.arrive_and_wait()")
            w("edge = qb < edge_qb_lim or (qb_base + Int32(64)) > seq or edge_k")
            if masked:
                w(f"lo_qb = {_lo_expr('cutlass.min(qb_base + Int32(63), seq - Int32(1))', has_bounds, has_win)}")
                w("edge = edge or (k_start < lo_qb)")
            # Phase A: consume tST, compute packed f32x2 P[0..63], write tPT, and EARLY-COMMIT pt_pipe
            # so MMA executes dV(step) + S^T(step+1) concurrently with Phase B (tDPT -> tDST)!
            w("st_pipe.consumer_wait(st_cons)")
            w("cute.copy(tiled_ld_32, tST_ld0, rP0_32)")
            w("cute.copy(tiled_ld_32, tST_ld1, rP1_32)")
            w("if cutlass.const_expr(not allow_racy):")
            with w.block():
                w("cute.arch.fence_view_async_tmem_load()")
            w("pt_pipe.producer_acquire(pt_prod)")
            for ch in range(2):
                pf_name = "p0_flat" if ch == 0 else "p1_flat"
                w("if edge:")
                with w.block():
                    w("for c2 in cutlass.range_constexpr(16):")
                    with w.block():
                        w(f"ci0 = Int32({ch * 32 + 0}) + Int32(c2 * 2)")
                        w("l0 = sColLse[col_st, ci0]")
                        w("l1 = sColLse[col_st, ci0 + Int32(1)]")
                        w(f"v0, v1 = cute.arch.fma_packed_f32x2(({pf_name}[c2 * 2], {pf_name}[c2 * 2 + 1]), ls_pair, (l0, l1))")
                        w("qj0 = qb_base + ci0")
                        w("qj1 = qj0 + Int32(1)")
                        w("if ki > qj0 or qj0 >= seq or ki >= seq:")
                        with w.block():
                            w("v0 = Float32(-Float32.inf)")
                        w("if ki > qj1 or qj1 >= seq or ki >= seq:")
                        with w.block():
                            w("v1 = Float32(-Float32.inf)")
                        if masked:
                            w("if ki < sColLo[col_st, ci0]:")
                            with w.block():
                                w("v0 = Float32(-Float32.inf)")
                            w("if ki < sColLo[col_st, ci0 + Int32(1)]:")
                            with w.block():
                                w("v1 = Float32(-Float32.inf)")
                        w("p0 = cute.math.exp2(v0, fastmath=True)")
                        w("p1 = cute.math.exp2(v1, fastmath=True)")
                        w(f"{pf_name}[c2 * 2] = p0")
                        w(f"{pf_name}[c2 * 2 + 1] = p1")
                        w(f"pt_u32[c2] = {pt_cvt}(p0, p1)")
                w("else:")
                with w.block():
                    w("for c2 in cutlass.range_constexpr(16):")
                    with w.block():
                        w(f"ci0 = Int32({ch * 32 + 0}) + Int32(c2 * 2)")
                        w("l0 = sColLse[col_st, ci0]")
                        w("l1 = sColLse[col_st, ci0 + Int32(1)]")
                        w(f"v0, v1 = cute.arch.fma_packed_f32x2(({pf_name}[c2 * 2], {pf_name}[c2 * 2 + 1]), ls_pair, (l0, l1))")
                        w("p0 = cute.math.exp2(v0, fastmath=True)")
                        w("p1 = cute.math.exp2(v1, fastmath=True)")
                        w(f"{pf_name}[c2 * 2] = p0")
                        w(f"{pf_name}[c2 * 2 + 1] = p1")
                        w(f"pt_u32[c2] = {pt_cvt}(p0, p1)")
                if do_tma_bf16:
                    w(f"cute.copy(tiled_st_pt, rPT_32, tPT_st{ch})")
                else:
                    w(f"cute.copy(tiled_st_16, rPT_32, tPT_st{ch})")
            w("if cutlass.const_expr(not allow_racy):")
            with w.block():
                w("cute.arch.fence_view_async_tmem_store()")
            w("st_pipe.consumer_release(st_cons)")
            w("st_cons.advance()")
            w("pt_pipe.producer_commit(pt_prod)")
            w("pt_prod.advance()")
            # Pre-load step+1 col stats into alternate slot (col_st ^ 1) overlapped with Phase B!
            w("if step + Int32(1) < n_it:")
            with w.block():
                _emit_col_load("qb_base + Int32(64)", "col_st ^ Int32(1)")
            # Phase B: widen tDPT loads to 2x Ld32x32b.x32 (single rDPT_32 buffer -> <=168 regs across all 17 progs!)
            # and overlap tDPT_ld1 behind tDST_st0 + packed f32x2 dS -> tDST!
            w("dpt_pipe.consumer_wait(dpt_cons)")
            w("dst_pipe.producer_acquire(dst_prod)")
            w("cute.copy(tiled_ld_32, tDPT_ld0, rDPT_32)")
            w("if cutlass.const_expr(not allow_racy):")
            with w.block():
                w("cute.arch.fence_view_async_tmem_load()")
            for ch in range(2):
                pf_name = "p0_flat" if ch == 0 else "p1_flat"
                if ch == 1:
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_view_async_tmem_load()")
                w("for c2 in cutlass.range_constexpr(16):")
                with w.block():
                    w(f"ci0 = Int32({ch * 32}) + Int32(c2 * 2)")
                    w("nd0 = sColDelta[col_st, ci0]")
                    w("nd1 = sColDelta[col_st, ci0 + Int32(1)]")
                    if do_tma:
                        w("df0, df1 = cute.arch.fma_packed_f32x2((dpt_flat[c2 * 2], dpt_flat[c2 * 2 + 1]), inv_gf_pair, (nd0, nd1))")
                    else:
                        w("df0, df1 = cute.arch.add_packed_f32x2((dpt_flat[c2 * 2], dpt_flat[c2 * 2 + 1]), (nd0, nd1))")
                    w(f"ds0, ds1 = cute.arch.mul_packed_f32x2(({pf_name}[c2 * 2], {pf_name}[c2 * 2 + 1]), (df0, df1))")
                    w("dst_u32[c2] = _cvt_f16x2(ds0, ds1)")
                if ch == 0:
                    w("cute.copy(tiled_ld_32, tDPT_ld1, rDPT_32)")
                w(f"cute.copy(tiled_st_16, rDST_32, tDST_st{ch})")
            w("if cutlass.const_expr(not allow_racy):")
            with w.block():
                w("cute.arch.fence_view_async_tmem_store()")
            w("dpt_pipe.consumer_release(dpt_cons)")
            w("dpt_cons.advance()")
            w("dst_pipe.producer_commit(dst_prod)")
            w("dst_prod.advance()")
    w("pt_pipe.producer_tail(pt_prod)")
    w("dst_pipe.producer_tail(dst_prod)")
    w("")

    # Sequential post-loop drain: tDK first, then tDV (single 64-elem FP32 register vector + disjoint TMA S2G buffers!)
    w("rAcc = cute.make_rmem_tensor(thr_ld_64.partition_D(cute.make_identity_tensor((BM, BD))).shape, Float32)")
    w("acc_flat = cute.make_tensor(rAcc.iterator, cute.make_layout((BD,)))")
    if has_mx:
        w("rk_qr = (mx_qr_v.shape[1] // 32 + 3) // 4")
        w("rk_qc = (mx_qc_v.shape[0] // 32 + 3) // 4")
    w("if n_it > Int32(0):")
    with w.block():
        w("dk_pipe.consumer_wait(dk_cons)")
        w("cute.copy(tiled_ld_64, tDK_ld, rAcc)")
        w("if cutlass.const_expr(not allow_racy):")
        with w.block():
            w("cute.arch.fence_view_async_tmem_load()")
        w("dk_pipe.consumer_release(dk_cons)")
        w("dk_cons.advance()")
    w("else:")
    with w.block():
        w("rAcc.fill(Float32(0.0))")
    if has_qk_rstd:
        w("_qk_norm_vjp_row(acc_flat, sK_load, qk_rstd_v, batch_base, ki, seq, heads + head, tidx)")
    w(f"_finalize_row(acc_flat, ki, seq, sc_val * gf_val, {has_rope!r}, {'cos_v' if has_rope else 'None'}, {'sin_v' if has_rope else 'None'})")
    if has_mx:
        w("_quantize_row_tma(acc_flat, sQR_dk, mx_sfr, rk_qr, batch_base, ki, seq, (heads + head) * Int32(64), tidx, sStage_dk, True)")
        w("if cutlass.const_expr(not allow_racy):")
        with w.block():
            w("cute.arch.fence_proxy('async.shared', space='cta')")
        w("bar_epi.arrive_and_wait()")
        w("if warp_id == Int32(0):")
        with w.block():
            w("with cute.arch.elect_one():")
            with w.block():
                w("s_qrk_p, g_qrk_p = cpasync.tma_partition(tma_qr_st, Int32(0), cute.make_layout(1), cute.group_modes(sQR_dk, 0, 2), cute.group_modes(cute.local_tile(mQR_st, (BM, BD), (owned, 0, heads + head, batch)), 0, 2))")
                w("cute.copy(tma_qr_st, s_qrk_p, g_qrk_p)")
                if has_dkdv:
                    w("s_dk_p, g_dk_p = cpasync.tma_partition(tma_dk_st, Int32(0), cute.make_layout(1), cute.group_modes(sStage_dk, 0, 2), cute.group_modes(cute.local_tile(mDK_st, (BM, BD), (owned, 0, head, batch)), 0, 2))")
                    w("cute.copy(tma_dk_st, s_dk_p, g_dk_p)")
            w("cute.arch.cp_async_bulk_commit_group()")
        w("_quantize_col_stage_128_tma(sStage_dk, sQC_dk, mx_sfc, rk_qc, batch_base, owned, seq, (heads + head) * Int32(64), tidx)")
        w("if cutlass.const_expr(not allow_racy):")
        with w.block():
            w("cute.arch.fence_proxy('async.shared', space='cta')")
        w("bar_epi.arrive_and_wait()")
        w("if warp_id == Int32(0):")
        with w.block():
            w("with cute.arch.elect_one():")
            with w.block():
                w("s_qck_p, g_qck_p = cpasync.tma_partition(tma_qc_st, Int32(0), cute.make_layout(1), cute.group_modes(sQC_dk, 0, 2), cute.group_modes(cute.local_tile(mQC_st, (BM, BD), (owned, 0, heads + head, batch)), 0, 2))")
                w("cute.copy(tma_qc_st, s_qck_p, g_qck_p)")
            w("cute.arch.cp_async_bulk_commit_group()")
    elif has_dkdv:
        w(f"_stage_row_16(acc_flat, sStage_dk, tidx, ki, seq, {dk_bf16!r})")
        w("if cutlass.const_expr(not allow_racy):")
        with w.block():
            w("cute.arch.fence_proxy('async.shared', space='cta')")
        w("bar_epi.arrive_and_wait()")
        w("if warp_id == Int32(0):")
        with w.block():
            w("with cute.arch.elect_one():")
            with w.block():
                w("s_dk_p, g_dk_p = cpasync.tma_partition(tma_dk_st, Int32(0), cute.make_layout(1), cute.group_modes(sStage_dk, 0, 2), cute.group_modes(cute.local_tile(mDK_st, (BM, BD), (owned, 0, head, batch)), 0, 2))")
                w("cute.copy(tma_dk_st, s_dk_p, g_dk_p)")
            w("cute.arch.cp_async_bulk_commit_group()")
    w("")

    # Drain tDV second (disjoint sStage_dv / sStage_dv_mx / sQR_dv / sQC_dv -> zero intermediate wait!)
    w("if n_it > Int32(0):")
    with w.block():
        w("dv_pipe.consumer_wait(dv_cons)")
        w("cute.copy(tiled_ld_64, tDV_ld, rAcc)")
        w("if cutlass.const_expr(not allow_racy):")
        with w.block():
            w("cute.arch.fence_view_async_tmem_load()")
        w("dv_pipe.consumer_release(dv_cons)")
        w("dv_cons.advance()")
    w("else:")
    with w.block():
        w("rAcc.fill(Float32(0.0))")
    if not do_tma:
        w("_finalize_row(acc_flat, ki, seq, gf_val, False, None, None)")
    if has_mx and has_dkdv and has_dv_gain:
        w(f"_stage_row_16(acc_flat, sStage_dv, tidx, ki, seq, {dv_bf16!r})")
        w("if cutlass.const_expr(not allow_racy):")
        with w.block():
            w("cute.arch.fence_proxy('async.shared', space='cta')")
        w("bar_epi.arrive_and_wait()")
        w("if warp_id == Int32(0):")
        with w.block():
            w("with cute.arch.elect_one():")
            with w.block():
                w("s_dv_p, g_dv_p = cpasync.tma_partition(tma_dv_st, Int32(0), cute.make_layout(1), cute.group_modes(sStage_dv, 0, 2), cute.group_modes(cute.local_tile(mDV_st, (BM, BD), (owned, 0, head, batch)), 0, 2))")
                w("cute.copy(tma_dv_st, s_dv_p, g_dv_p)")
            w("cute.arch.cp_async_bulk_commit_group()")
            if kv_stages < 4:
                w("cute.arch.cp_async_bulk_wait_group(0, read=True)")
        if kv_stages < 4:
            w("bar_epi.arrive_and_wait()")
        w("g_v = dv_gain[0]")
        w("gv_pair = (g_v, g_v)")
        w("for d2 in cutlass.range_constexpr(32):")
        with w.block():
            w("acc_flat[d2 * 2], acc_flat[d2 * 2 + 1] = cute.arch.mul_packed_f32x2((acc_flat[d2 * 2], acc_flat[d2 * 2 + 1]), gv_pair)")
        w("_quantize_row_tma(acc_flat, sQR_dv, mx_sfr, rk_qr, batch_base, ki, seq, (Int32(2) * heads + head) * Int32(64), tidx, sStage_dv_mx, True)")
        w("if cutlass.const_expr(not allow_racy):")
        with w.block():
            w("cute.arch.fence_proxy('async.shared', space='cta')")
        w("bar_epi.arrive_and_wait()")
        w("if warp_id == Int32(0):")
        with w.block():
            w("with cute.arch.elect_one():")
            with w.block():
                w("s_qrv_p, g_qrv_p = cpasync.tma_partition(tma_qr_st, Int32(0), cute.make_layout(1), cute.group_modes(sQR_dv, 0, 2), cute.group_modes(cute.local_tile(mQR_st, (BM, BD), (owned, 0, Int32(2) * heads + head, batch)), 0, 2))")
                w("cute.copy(tma_qr_st, s_qrv_p, g_qrv_p)")
            w("cute.arch.cp_async_bulk_commit_group()")
        w("_quantize_col_stage_128_tma(sStage_dv_mx, sQC_dv, mx_sfc, rk_qc, batch_base, owned, seq, (Int32(2) * heads + head) * Int32(64), tidx)")
        w("if cutlass.const_expr(not allow_racy):")
        with w.block():
            w("cute.arch.fence_proxy('async.shared', space='cta')")
        w("bar_epi.arrive_and_wait()")
        w("if warp_id == Int32(0):")
        with w.block():
            w("with cute.arch.elect_one():")
            with w.block():
                w("s_qcv_p, g_qcv_p = cpasync.tma_partition(tma_qc_st, Int32(0), cute.make_layout(1), cute.group_modes(sQC_dv, 0, 2), cute.group_modes(cute.local_tile(mQC_st, (BM, BD), (owned, 0, Int32(2) * heads + head, batch)), 0, 2))")
                w("cute.copy(tma_qc_st, s_qcv_p, g_qcv_p)")
            w("cute.arch.cp_async_bulk_commit_group()")
    elif has_mx:
        if has_dv_gain:
            w("g_v = dv_gain[0]")
            w("gv_pair = (g_v, g_v)")
            w("for d2 in cutlass.range_constexpr(32):")
            with w.block():
                w("acc_flat[d2 * 2], acc_flat[d2 * 2 + 1] = cute.arch.mul_packed_f32x2((acc_flat[d2 * 2], acc_flat[d2 * 2 + 1]), gv_pair)")
        w("_quantize_row_tma(acc_flat, sQR_dv, mx_sfr, rk_qr, batch_base, ki, seq, (Int32(2) * heads + head) * Int32(64), tidx, sStage_dv, True)")
        w("if cutlass.const_expr(not allow_racy):")
        with w.block():
            w("cute.arch.fence_proxy('async.shared', space='cta')")
        w("bar_epi.arrive_and_wait()")
        w("if warp_id == Int32(0):")
        with w.block():
            w("with cute.arch.elect_one():")
            with w.block():
                w("s_qrv_p, g_qrv_p = cpasync.tma_partition(tma_qr_st, Int32(0), cute.make_layout(1), cute.group_modes(sQR_dv, 0, 2), cute.group_modes(cute.local_tile(mQR_st, (BM, BD), (owned, 0, Int32(2) * heads + head, batch)), 0, 2))")
                w("cute.copy(tma_qr_st, s_qrv_p, g_qrv_p)")
                if has_dkdv:
                    w("s_dv_p, g_dv_p = cpasync.tma_partition(tma_dv_st, Int32(0), cute.make_layout(1), cute.group_modes(sStage_dv, 0, 2), cute.group_modes(cute.local_tile(mDV_st, (BM, BD), (owned, 0, head, batch)), 0, 2))")
                    w("cute.copy(tma_dv_st, s_dv_p, g_dv_p)")
            w("cute.arch.cp_async_bulk_commit_group()")
        w("_quantize_col_stage_128_tma(sStage_dv, sQC_dv, mx_sfc, rk_qc, batch_base, owned, seq, (Int32(2) * heads + head) * Int32(64), tidx)")
        w("if cutlass.const_expr(not allow_racy):")
        with w.block():
            w("cute.arch.fence_proxy('async.shared', space='cta')")
        w("bar_epi.arrive_and_wait()")
        w("if warp_id == Int32(0):")
        with w.block():
            w("with cute.arch.elect_one():")
            with w.block():
                w("s_qcv_p, g_qcv_p = cpasync.tma_partition(tma_qc_st, Int32(0), cute.make_layout(1), cute.group_modes(sQC_dv, 0, 2), cute.group_modes(cute.local_tile(mQC_st, (BM, BD), (owned, 0, Int32(2) * heads + head, batch)), 0, 2))")
                w("cute.copy(tma_qc_st, s_qcv_p, g_qcv_p)")
            w("cute.arch.cp_async_bulk_commit_group()")
    elif has_dkdv:
        w(f"_stage_row_16(acc_flat, sStage_dv, tidx, ki, seq, {dv_bf16!r})")
        w("if cutlass.const_expr(not allow_racy):")
        with w.block():
            w("cute.arch.fence_proxy('async.shared', space='cta')")
        w("bar_epi.arrive_and_wait()")
        w("if warp_id == Int32(0):")
        with w.block():
            w("with cute.arch.elect_one():")
            with w.block():
                w("s_dv_p, g_dv_p = cpasync.tma_partition(tma_dv_st, Int32(0), cute.make_layout(1), cute.group_modes(sStage_dv, 0, 2), cute.group_modes(cute.local_tile(mDV_st, (BM, BD), (owned, 0, head, batch)), 0, 2))")
                w("cute.copy(tma_dv_st, s_dv_p, g_dv_p)")
            w("cute.arch.cp_async_bulk_commit_group()")
            if kv_stages < 4:
                w("cute.arch.cp_async_bulk_wait_group(0, read=True)")
        if kv_stages < 4:
            w("bar_epi.arrive_and_wait()")
    if has_mx or has_dkdv:
        w("if warp_id == Int32(0):")
        with w.block():
            w("cute.arch.cp_async_bulk_wait_group(0, read=True)")
