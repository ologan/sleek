# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Parameterized 4-warpgroup SM10x ``tcgen05`` staged forward attention emitter (Layer 5).

Unifies the 1-CTA (512-thread) and 2-CTA (``cta_group=2``, ``cluster=(2,1,1)``) staged
pipelines into one clean emitter parameterized by ``cta_group in (1, 2)``, eliminating
the 667-line duplication between the former ``attn_512`` and ``attn_2cta`` modules.

Warpgroup register budget (exact 65,536-reg CTAPOOL for 512 threads):
  - WG 0 (warps 0..3,  128 thr): Softmax 0 (192 regs)
  - WG 1 (warps 4..7,  128 thr): Softmax 1 (192 regs)
  - WG 2 (warps 8..11, 128 thr): Correction & Epilogue (72 regs)
  - WG 3 (warps 12..15,128 thr): Infra — warp 12 MMA/TMEM, warp 13 TMA, warp 14 CLC, warp 15 pad (56 regs)
"""
from __future__ import annotations

from ....graph.program import ProgramGraph
from ....softmax_order import SoftmaxOrder
from ...softmax_helpers import emit_ptx_float_helpers, emit_single_thread_row_softmax
from ....ws import Tcgen05Spec
from .common import emit_staged_common_constants, emit_tcgen05_attn_imports, slot_map as _slot_map
from .staged_roles import (
    StagedCfg,
    emit_correction_wg,
    emit_split_softmax_wg,
    emit_tile_coords_and_bounds,
    emit_unified_softmax_wgs,
)


def _emit_staged_storage_and_pipes(w, cfg: StagedCfg) -> None:
    """Emit SharedStorage, SMEM allocations, pipelines, TMEM allocation, and TMEM tensor views."""
    w("@cute.struct")
    w("class SharedStorage:")
    with w.block():
        w("q0_bars: cute.struct.MemRange[cutlass.Int64, 2]")
        w("q1_bars: cute.struct.MemRange[cutlass.Int64, 2]")
        w(f"k_bars: cute.struct.MemRange[cutlass.Int64, {cfg.k_st_sym} * 2]")
        w(f"v_bars: cute.struct.MemRange[cutlass.Int64, {cfg.v_st_sym} * 2]")
        for nm in ("s0_bars", "p0_bars", "o0_bars", "corr0_bars", "s1_bars", "p1_bars", "o1_bars", "corr1_bars"):
            w(f"{nm}: cute.struct.MemRange[cutlass.Int64, 2]")
        if cfg.O_INTERIOR_SKIP:
            w("o0_res_bars: cute.struct.MemRange[cutlass.Int64, 2]")
            w("o1_res_bars: cute.struct.MemRange[cutlass.Int64, 2]")
        if cfg.SO_ALIAS_SQ:
            w("so_free_bars: cute.struct.MemRange[cutlass.Int64, 2]")
            w("so_done_bars: cute.struct.MemRange[cutlass.Int64, 2]")
        w("sCorr0: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 128], 16]")
        w("sCorr1: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 128], 16]")
        if cfg.USE_CLC:
            if cfg.CLC_STAGES > 1:
                w("clc_mbar: cute.struct.MemRange[cutlass.Int64, CLC_STAGES * 2]")
                w("clc_resp: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, CLC_STAGES * 4], 16]")
            else:
                w("clc_mbar: cute.struct.MemRange[cutlass.Int64, 2]")
                w("clc_resp: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]")
        if cfg.is_2cta:
            w("tmem_dealloc_mbar: cute.struct.MemRange[cutlass.Int64, 1]")
            w("tmem_buf: cute.struct.MemRange[cutlass.Int32, 1]")
        else:
            w("tmem_buf: cutlass.Int32")
    w("")
    w("smem = utils.SmemAllocator()")
    w("storage = smem.allocate(SharedStorage)")
    if cfg.SO_ALIAS_SQ:
        w("q0_smem_ptr = smem.allocate(cute.size_in_bytes(BF16, lay_q.outer), 128)")
        w("sQ0 = cute.make_tensor(cute.recast_ptr(q0_smem_ptr, lay_q.inner, dtype=BF16), lay_q.outer)")
        w("sQ1 = smem.allocate_tensor(BF16, lay_q.outer, 128, swizzle=lay_q.inner)")
        w("sK = smem.allocate_tensor(BF16, lay_k.outer, 128, swizzle=lay_k.inner)")
        w("sV = smem.allocate_tensor(BF16, lay_v.outer, 128, swizzle=lay_v.inner)")
        w("sO = cute.make_tensor(cute.recast_ptr(q0_smem_ptr, lay_o.inner, dtype=BF16), lay_o.outer)")
    else:
        w("sQ0 = smem.allocate_tensor(BF16, lay_q.outer, 128, swizzle=lay_q.inner)")
        w("sQ1 = smem.allocate_tensor(BF16, lay_q.outer, 128, swizzle=lay_q.inner)")
        w("sK = smem.allocate_tensor(BF16, lay_k.outer, 128, swizzle=lay_k.inner)")
        w("sV = smem.allocate_tensor(BF16, lay_v.outer, 128, swizzle=lay_v.inner)")
        if cfg.USE_TMA_O:
            w("sO = smem.allocate_tensor(BF16, lay_o.outer, 128, swizzle=lay_o.inner)")
    w("sCorr0 = cute.make_tensor(storage.sCorr0.data_ptr(), cute.make_layout((128,)))")
    w("sCorr1 = cute.make_tensor(storage.sCorr1.data_ptr(), cute.make_layout((128,)))")
    w("")
    lay_sym = "cta_layout_vmnk" if cfg.is_2cta else "cta_layout"
    tx_mul = " * 2" if cfg.is_2cta else ""
    wg_cons = 256 if cfg.is_2cta else 128
    if cfg.is_2cta:
        w("cta_layout_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (mma_qk.thr_id.shape,))")
    else:
        w("cta_layout = cute.make_layout((1, 1, 1, 1))")
    w(f"tx_q = cute.size_in_bytes(BF16, cute.slice_(lay_q, (None, None, None, 0))){tx_mul}")
    w(f"tx_k = cute.size_in_bytes(BF16, cute.slice_(lay_k, (None, None, None, 0))){tx_mul}")
    w(f"tx_v = cute.size_in_bytes(BF16, cute.slice_(lay_v, (None, None, None, 0))){tx_mul}")
    if cfg.PACK_GQA:
        w(f"q0_pipe = pipeline.PipelineAsyncUmma.create(barrier_storage=storage.q0_bars.data_ptr(), num_stages=1, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128), consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1), cta_layout_vmnk={lay_sym}, defer_sync=True)")
        w(f"q1_pipe = pipeline.PipelineAsyncUmma.create(barrier_storage=storage.q1_bars.data_ptr(), num_stages=1, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128), consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1), cta_layout_vmnk={lay_sym}, defer_sync=True)")
    else:
        w(f"q0_pipe = pipeline.PipelineTmaUmma.create(barrier_storage=storage.q0_bars.data_ptr(), num_stages=1, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread), consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1), tx_count=tx_q, cta_layout_vmnk={lay_sym}, defer_sync=True)")
        w(f"q1_pipe = pipeline.PipelineTmaUmma.create(barrier_storage=storage.q1_bars.data_ptr(), num_stages=1, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread), consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1), tx_count=tx_q, cta_layout_vmnk={lay_sym}, defer_sync=True)")
    w(f"k_pipe = pipeline.PipelineTmaUmma.create(barrier_storage=storage.k_bars.data_ptr(), num_stages={cfg.k_st_sym}, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread), consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1), tx_count=tx_k, cta_layout_vmnk={lay_sym}, defer_sync=True)")
    w(f"v_pipe = pipeline.PipelineTmaUmma.create(barrier_storage=storage.v_bars.data_ptr(), num_stages={cfg.v_st_sym}, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread), consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1), tx_count=tx_v, cta_layout_vmnk={lay_sym}, defer_sync=True)")
    for qi in (0, 1):
        w(f"s{qi}_pipe = pipeline.PipelineUmmaAsync.create(barrier_storage=storage.s{qi}_bars.data_ptr(), num_stages=1, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread), consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {wg_cons}), cta_layout_vmnk={lay_sym}, defer_sync=True)")
        w(f"p{qi}_pipe = pipeline.PipelineAsyncUmma.create(barrier_storage=storage.p{qi}_bars.data_ptr(), num_stages=1, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {wg_cons}), consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1), cta_layout_vmnk={lay_sym}, defer_sync=True)")
        w(f"o{qi}_pipe = pipeline.PipelineUmmaAsync.create(barrier_storage=storage.o{qi}_bars.data_ptr(), num_stages=1, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread), consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {wg_cons}), cta_layout_vmnk={lay_sym}, defer_sync=True)")
        w(f"corr{qi}_pipe = pipeline.PipelineAsync.create(barrier_storage=storage.corr{qi}_bars.data_ptr(), num_stages=1, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128), consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128), defer_sync=True)")
    if cfg.O_INTERIOR_SKIP:
        w("o0_res_pipe = pipeline.PipelineAsync.create(barrier_storage=storage.o0_res_bars.data_ptr(), num_stages=1, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128), consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32), defer_sync=True)")
        w("o1_res_pipe = pipeline.PipelineAsync.create(barrier_storage=storage.o1_res_bars.data_ptr(), num_stages=1, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128), consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32), defer_sync=True)")
    if cfg.SO_ALIAS_SQ:
        w(f"so_free_pipe = pipeline.PipelineUmmaAsync.create(barrier_storage=storage.so_free_bars.data_ptr(), num_stages=1, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread), consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {wg_cons}), cta_layout_vmnk={lay_sym}, defer_sync=True)")
        w("so_done_pipe = pipeline.PipelineAsync.create(barrier_storage=storage.so_done_bars.data_ptr(), num_stages=1, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128), consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32), defer_sync=True)")
    if cfg.USE_CLC:
        w(f"clc_pipe = pipeline.PipelineClcFetchAsync.create(num_stages={cfg.clc_st_sym}, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread), consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {cfg.CLC_CONS_THREADS}), tx_count=16, barrier_storage=storage.clc_mbar.data_ptr(), cta_layout_vmnk={lay_sym}, defer_sync=True)")
        if cfg.CLC_STAGES > 1:
            w("clc_resp_ptr = cute.recast_ptr(storage.clc_resp.data_ptr(), dtype=cutlass.Int128)")
        else:
            w("clc_resp_ptr = storage.clc_resp.data_ptr()")
        w("tile_sched = TileScheduler.create(tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim(), clc_resp_ptr)")
    if cfg.is_2cta:
        w("")
        w("tmem_bar = pipeline.NamedBarrier(barrier_id=TMEM_BAR_ID, num_threads=TMEM_BAR_THREADS)")
        w("tmem = utils.TmemAllocator(")
        w("    storage.tmem_buf.data_ptr(),")
        w("    barrier_for_retrieve=tmem_bar,")
        w("    allocator_warp_id=12,")
        w("    is_two_cta=True,")
        w("    two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.data_ptr(),")
        w(")")
        w("cute.arch.mbarrier_init_fence()")
        w("cute.arch.cluster_arrive_relaxed()")
        w("cute.arch.cluster_wait()")
        w("")
    else:
        w("cute.arch.mbarrier_init_fence()")
        w("cute.arch.barrier()")
        w("")
        w("tmem_bar = pipeline.NamedBarrier(barrier_id=TMEM_BAR_ID, num_threads=TMEM_BAR_THREADS)")
        w("tmem = utils.TmemAllocator(storage.tmem_buf, barrier_for_retrieve=tmem_bar, allocator_warp_id=12)")
    w("tmem.allocate(TMEM_COLS)")
    w("tmem.relinquish_alloc_permit()")
    w("if warp_idx < ACTIVE_WARPS:")
    with w.block():
        w("tmem.wait_for_alloc()")
    w("cute.arch.barrier()")
    w("tmem_ptr = tmem.retrieve_ptr(F32)")
    w("")
    if not cfg.is_2cta:
        w("thr_mma_qk = mma_qk.get_slice(0)")
        w("thr_mma_pv = mma_pv.get_slice(0)")
    mma_m = cfg.mma_m_sym
    w(f"acc_s_shape = mma_qk.partition_shape_C(({mma_m}, BS))")
    w("tStS_fake = mma_qk.make_fragment_C(acc_s_shape)")
    w("tStS0 = cute.make_tensor(tmem_ptr + S0_TMEM_COL, tStS_fake.layout)")
    w("tStS1 = cute.make_tensor(tmem_ptr + S1_TMEM_COL, tStS_fake.layout)")
    w(f"acc_o_shape = mma_pv.partition_shape_C(({mma_m}, BD))")
    w("tOtO_fake = mma_pv.make_fragment_C(acc_o_shape)")
    w("tOtO0 = cute.make_tensor(tmem_ptr + O0_TMEM_COL, tOtO_fake.layout)")
    w("tOtO1 = cute.make_tensor(tmem_ptr + O1_TMEM_COL, tOtO_fake.layout)")
    w(f"p_a_shape = mma_pv.partition_shape_A(({mma_m}, BS))")
    w("tPtP_fake = mma_pv.make_fragment_A(p_a_shape)")
    w("tPtP0 = cute.make_tensor(cute.recast_ptr(tmem_ptr + P0_TMEM_COL, dtype=BF16), tPtP_fake.layout)")
    w("tPtP1 = cute.make_tensor(cute.recast_ptr(tmem_ptr + P1_TMEM_COL, dtype=BF16), tPtP_fake.layout)")
    w("")


def _emit_staged_clc_warp(w, cfg: StagedCfg) -> None:
    if not cfg.USE_CLC:
        return
    if cfg.is_2cta:
        w("# ---- Role: CLC Scheduler Warp (warp 14, leader CTA only)")
        w("if warp_idx == 14 and is_leader:")
    else:
        w("# ---- Role: CLC Scheduler Warp (warp 14)")
        w("if warp_idx == 14:")
    with w.block():
        w(f"clc_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, {cfg.clc_st_sym})")
        w(f"clc_self = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, {cfg.clc_st_sym})")
        w("work_tile = tile_sched.first_tile()")
        w("while work_tile.valid:")
        with w.block():
            w("clc_pipe.producer_acquire(clc_prod)")
            w("mbar_clc = clc_pipe.producer_get_barrier(clc_prod)")
            if cfg.CLC_STAGES > 1:
                w("with cute.arch.elect_one():")
                with w.block():
                    w("cute.arch.issue_clc_query(mbar_clc, clc_resp_ptr + clc_prod.index)")
                w("clc_pipe.consumer_wait(clc_self)")
                w("work_tile = tile_sched.tile_from_response(clc_resp_ptr + clc_self.index)")
            else:
                w("tile_sched.request_next(mbar_clc)")
                w("clc_pipe.consumer_wait(clc_self)")
                w("work_tile = tile_sched.tile_from_response(clc_resp_ptr)")
            w("clc_pipe.consumer_release(clc_self)")
            w("clc_prod.advance()")
            w("clc_self.advance()")
        w("clc_pipe.producer_tail(clc_prod)")


def _emit_staged_tma_warp(w, cfg: StagedCfg) -> None:
    if cfg.is_2cta:
        w("# ---- Role: TMA Loader Warp (warp 13, BOTH CTAs load split-M Q and split-N K/V)")
    else:
        w("# ---- Role: TMA Loader Warp (warp 13)")
    w("if warp_idx == 13:")
    with w.block():
        if cfg.is_2cta:
            w("thr_mma_qk = mma_qk.get_slice(cta_rank)")
            w("thr_mma_pv = mma_pv.get_slice(cta_rank)")
            w("gQ_all = cute.local_tile(mQ, (BM_CL, BD), (None, None, None))")
            w("gK_all = cute.local_tile(mK, (BS, BD), (None, None, None))")
            w("gV_all = cute.local_tile(mV, (BD, BS), (None, None, None))")
            w("tCgQ = thr_mma_qk.partition_A(gQ_all)")
            w("tCgK = thr_mma_qk.partition_B(gK_all)")
            w("tCgV = thr_mma_pv.partition_B(gV_all)")
            w("tQs0, tQg_all = cpasync.tma_partition(tma_q, I32(0), cute.make_layout(1), cute.group_modes(sQ0, 0, 3), cute.group_modes(tCgQ, 0, 3))")
            w("tQs1, _ = cpasync.tma_partition(tma_q, I32(0), cute.make_layout(1), cute.group_modes(sQ1, 0, 3), cute.group_modes(tCgQ, 0, 3))")
            w("tKs, tKg_all = cpasync.tma_partition(tma_k, I32(0), cute.make_layout(1), cute.group_modes(sK, 0, 3), cute.group_modes(tCgK, 0, 3))")
            w("tVs, tVg_all = cpasync.tma_partition(tma_v, I32(0), cute.make_layout(1), cute.group_modes(sV, 0, 3), cute.group_modes(tCgV, 0, 3))")
        else:
            if not cfg.PACK_GQA:
                w("gQ_all = cute.local_tile(mQ, (BM, BD), (None, None, None))")
                w("tCgQ = thr_mma_qk.partition_A(gQ_all)")
                w("tQs0, tQg_all = cpasync.tma_partition(tma_q, I32(0), cute.make_layout(1), cute.group_modes(sQ0, 0, 3), cute.group_modes(tCgQ, 0, 3))")
                w("tQs1, _ = cpasync.tma_partition(tma_q, I32(0), cute.make_layout(1), cute.group_modes(sQ1, 0, 3), cute.group_modes(tCgQ, 0, 3))")
            w("gK_all = cute.local_tile(mK, (BS, BD), (None, None, None))")
            w("gV_all = cute.local_tile(mV, (BD, BS), (None, None, None))")
            w("tCgK = thr_mma_qk.partition_B(gK_all)")
            w("tCgV = thr_mma_pv.partition_B(gV_all)")
            w("tKs, tKg_all = cpasync.tma_partition(tma_k, I32(0), cute.make_layout(1), cute.group_modes(sK, 0, 3), cute.group_modes(tCgK, 0, 3))")
            w("tVs, tVg_all = cpasync.tma_partition(tma_v, I32(0), cute.make_layout(1), cute.group_modes(sV, 0, 3), cute.group_modes(tCgV, 0, 3))")
        if not cfg.PACK_GQA:
            w("q0_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
            w("q1_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
        w(f"k_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, {cfg.k_st_sym})")
        w(f"v_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, {cfg.v_st_sym})")
        if cfg.SO_ALIAS_SQ:
            w("so_done_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
        if cfg.USE_CLC:
            w(f"clc_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, {cfg.clc_st_sym})")
            w("work_tile = tile_sched.first_tile()")
            w("while work_tile.valid:")
        else:
            w("for _tile_once in cutlass.range_constexpr(1):")
        with w.block():
            emit_tile_coords_and_bounds(w, cfg)
            q0_sym = "q0_cl_tile" if cfg.is_2cta else "q0_tile"
            q1_sym = "q1_cl_tile" if cfg.is_2cta else "q1_tile"
            w("if n_it > I32(0):")
            with w.block():
                if not cfg.PACK_GQA:
                    w("q0_pipe.producer_acquire(q0_prod)")
                    w(f"cute.copy(tma_q, tQg_all[(None, {q0_sym}, 0, h)], tQs0[(None, q0_prod.index)], tma_bar_ptr=q0_pipe.producer_get_barrier(q0_prod))")
                    w("q0_pipe.producer_commit(q0_prod)")
                    w("q0_prod.advance()")
                w("k_pipe.producer_acquire(k_prod)")
                w("cute.copy(tma_k, tKg_all[(None, kb_start, 0, kv_h)], tKs[(None, k_prod.index)], tma_bar_ptr=k_pipe.producer_get_barrier(k_prod))")
                w("k_pipe.producer_commit(k_prod)")
                w("k_prod.advance()")
                if not cfg.PACK_GQA:
                    w("q1_pipe.producer_acquire(q1_prod)")
                    w(f"cute.copy(tma_q, tQg_all[(None, {q1_sym}, 0, h)], tQs1[(None, q1_prod.index)], tma_bar_ptr=q1_pipe.producer_get_barrier(q1_prod))")
                    w("q1_pipe.producer_commit(q1_prod)")
                    w("q1_prod.advance()")
                w("v_pipe.producer_acquire(v_prod)")
                w("cute.copy(tma_v, tVg_all[(None, 0, kb_start, kv_h)], tVs[(None, v_prod.index)], tma_bar_ptr=v_pipe.producer_get_barrier(v_prod))")
                w("v_pipe.producer_commit(v_prod)")
                w("v_prod.advance()")
                w("for step in range(1, n_it, 1, unroll=1):")
                with w.block():
                    w("kb = kb_start + step")
                    w("k_pipe.producer_acquire(k_prod)")
                    w("cute.copy(tma_k, tKg_all[(None, kb, 0, kv_h)], tKs[(None, k_prod.index)], tma_bar_ptr=k_pipe.producer_get_barrier(k_prod))")
                    w("k_pipe.producer_commit(k_prod)")
                    w("k_prod.advance()")
                    w("v_pipe.producer_acquire(v_prod)")
                    w("cute.copy(tma_v, tVg_all[(None, 0, kb, kv_h)], tVs[(None, v_prod.index)], tma_bar_ptr=v_pipe.producer_get_barrier(v_prod))")
                    w("v_pipe.producer_commit(v_prod)")
                    w("v_prod.advance()")
                if cfg.SO_ALIAS_SQ:
                    w("so_done_pipe.consumer_wait(so_done_cons)")
                    w("so_done_pipe.consumer_release(so_done_cons)")
                    w("so_done_cons.advance()")
            if cfg.USE_CLC:
                w("clc_pipe.consumer_wait(clc_cons)")
                w(f"work_tile = tile_sched.tile_from_response({cfg.clc_resp_expr})")
                w("clc_pipe.consumer_release(clc_cons)")
                w("clc_cons.advance()")
        if not cfg.PACK_GQA:
            w("q0_pipe.producer_tail(q0_prod)")
            w("q1_pipe.producer_tail(q1_prod)")
        w("k_pipe.producer_tail(k_prod)")
        w("v_pipe.producer_tail(v_prod)")


def _emit_staged_mma_warp(w, cfg: StagedCfg) -> None:
    if cfg.is_2cta:
        w("# ---- Role: MMA Warp (warp 12, leader CTA only)")
        w("if warp_idx == 12 and is_leader:")
    else:
        w("# ---- Role: MMA Warp (warp 12, 56 regs)")
        w("if warp_idx == 12:")
    with w.block():
        frag_owner_qk = "mma_qk" if cfg.is_2cta else "thr_mma_qk"
        frag_owner_pv = "mma_pv" if cfg.is_2cta else "thr_mma_pv"
        w(f"tSrQ0 = {frag_owner_qk}.make_fragment_A(sQ0)")
        w(f"tSrQ1 = {frag_owner_qk}.make_fragment_A(sQ1)")
        w(f"tSrK = {frag_owner_qk}.make_fragment_B(sK)")
        w(f"tOrV = {frag_owner_pv}.make_fragment_B(sV)")
        w("q0_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
        w("q1_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
        w(f"k_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, {cfg.k_st_sym})")
        w(f"v_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, {cfg.v_st_sym})")
        for qi in (0, 1):
            w(f"s{qi}_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
            w(f"p{qi}_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
            w(f"o{qi}_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
        if cfg.O_INTERIOR_SKIP:
            w("o0_res_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
            w("o1_res_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
        if cfg.SO_ALIAS_SQ:
            w("so_free_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
        if cfg.USE_CLC:
            w(f"clc_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, {cfg.clc_st_sym})")
            w("work_tile = tile_sched.first_tile()")
            w("while work_tile.valid:")
        else:
            w("for _tile_once in cutlass.range_constexpr(1):")
        with w.block():
            emit_tile_coords_and_bounds(w, cfg)
            w("if n_it > I32(0):")
            with w.block():
                roll_mma_k = cfg.is_2cta and cfg.BS >= 128 and cfg.BD >= 128

                def _emit_qk(tS_nm: str, tQ_nm: str, q_idx_expr: str, k_st_nm: str) -> None:
                    if roll_mma_k:
                        w(f"for kb_i in range(0, cute.size({tQ_nm}, mode=[2]), 1, unroll=1):")
                        with w.block():
                            w("mma_qk.set(tcgen05.Field.ACCUMULATE, kb_i > I32(0))")
                            w(f"cute.gemm(mma_qk, {tS_nm}, {tQ_nm}[None, None, kb_i, {q_idx_expr}], tSrK[None, None, kb_i, {k_st_nm}], {tS_nm})")
                    else:
                        w("mma_qk.set(tcgen05.Field.ACCUMULATE, False)")
                        w(f"for kb_i in cutlass.range_constexpr(cute.size({tQ_nm}, mode=[2])):")
                        with w.block():
                            w(f"cute.gemm(mma_qk, {tS_nm}, {tQ_nm}[None, None, kb_i, {q_idx_expr}], tSrK[None, None, kb_i, {k_st_nm}], {tS_nm})")
                            w("mma_qk.set(tcgen05.Field.ACCUMULATE, True)")

                def _emit_pv(tO_nm: str, tP_nm: str) -> None:
                    if roll_mma_k:
                        w(f"for kb_i in range(0, cute.size({tP_nm}, mode=[2]), 1, unroll=1):")
                        with w.block():
                            w("mma_pv.set(tcgen05.Field.ACCUMULATE, (step > I32(0)) or (kb_i > I32(0)))")
                            w(f"cute.gemm(mma_pv, {tO_nm}, {tP_nm}[None, None, kb_i], tOrV[None, None, kb_i, v_st], {tO_nm})")
                    else:
                        w("mma_pv.set(tcgen05.Field.ACCUMULATE, step > I32(0))")
                        w(f"for kb_i in cutlass.range_constexpr(cute.size({tP_nm}, mode=[2])):")
                        with w.block():
                            w(f"cute.gemm(mma_pv, {tO_nm}, {tP_nm}[None, None, kb_i], tOrV[None, None, kb_i, v_st], {tO_nm})")
                            w("mma_pv.set(tcgen05.Field.ACCUMULATE, True)")

                q0_idx = "0" if cfg.is_2cta else "q0_cons.index"
                q1_idx = "0" if cfg.is_2cta else "q1_cons.index"
                w("q0_pipe.consumer_wait(q0_cons)")
                w("k_pipe.consumer_wait(k_cons)")
                w("k_st0 = k_cons.index")
                w("s0_pipe.producer_acquire(s0_prod)")
                _emit_qk("tStS0", "tSrQ0", q0_idx, "k_st0")
                w("s0_pipe.producer_commit(s0_prod)")
                w("s0_prod.advance()")
                if cfg.EARLY_Q_REL:
                    w("if n_it == I32(1):")
                    with w.block():
                        if cfg.SO_ALIAS_SQ:
                            w("so_free_pipe.producer_acquire(so_free_prod)")
                            w("so_free_pipe.producer_commit(so_free_prod)")
                            w("so_free_prod.advance()")
                        w("q0_pipe.consumer_release(q0_cons)")
                        w("q0_cons.advance()")
                w("q1_pipe.consumer_wait(q1_cons)")
                w("s1_pipe.producer_acquire(s1_prod)")
                _emit_qk("tStS1", "tSrQ1", q1_idx, "k_st0")
                w("s1_pipe.producer_commit(s1_prod)")
                w("s1_prod.advance()")
                if cfg.EARLY_Q_REL:
                    w("if n_it == I32(1):")
                    with w.block():
                        w("q1_pipe.consumer_release(q1_cons)")
                        w("q1_cons.advance()")
                w("k_pipe.consumer_release(k_cons)")
                w("k_cons.advance()")
                w("for step in range(0, n_it, 1, unroll=1):")
                with w.block():
                    w("v_pipe.consumer_wait(v_cons)")
                    w("v_st = v_cons.index")
                    w("p0_pipe.consumer_wait(p0_cons)")
                    if cfg.O_INTERIOR_SKIP:
                        w("if step == I32(0):")
                        with w.block():
                            w("o0_pipe.producer_acquire(o0_prod)")
                        w("else:")
                        with w.block():
                            w("o0_res_pipe.consumer_wait(o0_res_cons)")
                            w("o0_res_pipe.consumer_release(o0_res_cons)")
                            w("o0_res_cons.advance()")
                    else:
                        w("o0_pipe.producer_acquire(o0_prod)")
                    _emit_pv("tOtO0", "tPtP0")
                    if cfg.O_INTERIOR_SKIP:
                        w("if step + I32(1) == n_it:")
                        with w.block():
                            w("o0_pipe.producer_commit(o0_prod)")
                            w("o0_prod.advance()")
                    else:
                        w("o0_pipe.producer_commit(o0_prod)")
                        w("o0_prod.advance()")
                    w("p0_pipe.consumer_release(p0_cons)")
                    w("p0_cons.advance()")
                    w("if step + I32(1) < n_it:")
                    with w.block():
                        w("k_pipe.consumer_wait(k_cons)")
                        w("k_st = k_cons.index")
                        w("s0_pipe.producer_acquire(s0_prod)")
                        _emit_qk("tStS0", "tSrQ0", q0_idx, "k_st")
                        w("s0_pipe.producer_commit(s0_prod)")
                        w("s0_prod.advance()")
                        if cfg.EARLY_Q_REL:
                            w("if step + I32(2) == n_it:")
                            with w.block():
                                if cfg.SO_ALIAS_SQ:
                                    w("so_free_pipe.producer_acquire(so_free_prod)")
                                    w("so_free_pipe.producer_commit(so_free_prod)")
                                    w("so_free_prod.advance()")
                                w("q0_pipe.consumer_release(q0_cons)")
                                w("q0_cons.advance()")
                    w("p1_pipe.consumer_wait(p1_cons)")
                    if cfg.O_INTERIOR_SKIP:
                        w("if step == I32(0):")
                        with w.block():
                            w("o1_pipe.producer_acquire(o1_prod)")
                        w("else:")
                        with w.block():
                            w("o1_res_pipe.consumer_wait(o1_res_cons)")
                            w("o1_res_pipe.consumer_release(o1_res_cons)")
                            w("o1_res_cons.advance()")
                    else:
                        w("o1_pipe.producer_acquire(o1_prod)")
                    _emit_pv("tOtO1", "tPtP1")
                    if cfg.O_INTERIOR_SKIP:
                        w("if step + I32(1) == n_it:")
                        with w.block():
                            w("o1_pipe.producer_commit(o1_prod)")
                            w("o1_prod.advance()")
                    else:
                        w("o1_pipe.producer_commit(o1_prod)")
                        w("o1_prod.advance()")
                    w("p1_pipe.consumer_release(p1_cons)")
                    w("p1_cons.advance()")
                    w("v_pipe.consumer_release(v_cons)")
                    w("v_cons.advance()")
                    w("if step + I32(1) < n_it:")
                    with w.block():
                        w("k_st2 = k_cons.index")
                        w("s1_pipe.producer_acquire(s1_prod)")
                        _emit_qk("tStS1", "tSrQ1", q1_idx, "k_st2")
                        w("s1_pipe.producer_commit(s1_prod)")
                        w("s1_prod.advance()")
                        if cfg.EARLY_Q_REL:
                            w("if step + I32(2) == n_it:")
                            with w.block():
                                w("q1_pipe.consumer_release(q1_cons)")
                                w("q1_cons.advance()")
                        w("k_pipe.consumer_release(k_cons)")
                        w("k_cons.advance()")
                if not cfg.EARLY_Q_REL:
                    w("q0_pipe.consumer_release(q0_cons)")
                    w("q0_cons.advance()")
                    w("q1_pipe.consumer_release(q1_cons)")
                    w("q1_cons.advance()")
            if cfg.USE_CLC:
                w("clc_pipe.consumer_wait(clc_cons)")
                w(f"work_tile = tile_sched.tile_from_response({cfg.clc_resp_expr})")
                w("clc_pipe.consumer_release(clc_cons)")
                w("clc_cons.advance()")
        w("s0_pipe.producer_tail(s0_prod)")
        w("s1_pipe.producer_tail(s1_prod)")
        w("o0_pipe.producer_tail(o0_prod)")
        w("o1_pipe.producer_tail(o1_prod)")
        if cfg.SO_ALIAS_SQ:
            w("so_free_pipe.producer_tail(so_free_prod)")


def _emit_staged_host_launcher(w, cfg: StagedCfg, g: ProgramGraph, plan, params_str: str) -> None:
    cg_enum = "tcgen05.CtaGroup.TWO" if cfg.is_2cta else "tcgen05.CtaGroup.ONE"
    mma_m = cfg.mma_m_sym
    bm = cfg.bm_sym
    w("@cute.jit")
    w(f"def host({params_str}, stream: cuda.CUstream):")
    with w.block():
        w("I32 = cutlass.Int32")
        w("mma_qk = sm100_utils.make_trivial_tiled_mma(")
        w("    cutlass.BFloat16, cutlass.BFloat16,")
        w("    cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,")
        w(f"    cutlass.Float32, {cg_enum}, ({mma_m}, BS),")
        w(")")
        w("mma_pv = sm100_utils.make_trivial_tiled_mma(")
        w("    cutlass.BFloat16, cutlass.BFloat16,")
        w("    cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.MN,")
        w(f"    cutlass.Float32, {cg_enum}, ({mma_m}, BD),")
        w("    a_source=tcgen05.OperandSource.TMEM,")
        w(")")
        if cfg.is_2cta:
            w("cta_layout_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (mma_qk.thr_id.shape,))")
        w(f"sQ_layout = sm100_utils.make_smem_layout_a(mma_qk, ({mma_m}, BS, BD), cutlass.BFloat16, 1)")
        w(f"sK_layout = sm100_utils.make_smem_layout_b(mma_qk, ({mma_m}, BS, BD), cutlass.BFloat16, {cfg.k_st_sym})")
        w(f"sV_layout = sm100_utils.make_smem_layout_b(mma_pv, ({mma_m}, BD, BS), cutlass.BFloat16, {cfg.v_st_sym})")
        _sm = _slot_map(g, plan)
        q_n, k_n, v_n, o_n, lse_n = _sm.get("q", "q"), _sm.get("k", "k"), _sm.get("v", "v"), _sm.get("o", "o"), _sm.get("lse", "lse")
        qo_n, win_n, sc_n = _sm.get("q_offset", "q_offset"), _sm.get("window", "window"), _sm.get("scale", "scale")
        if cfg.USE_TMA_O:
            so_st_expr = "SO_STAGES" if cfg.SO_STAGES > 1 else "1"
            w(f"sO_layout = sm100_utils.make_smem_layout_epi(cutlass.BFloat16, utils.LayoutEnum.ROW_MAJOR, ({bm}, EPI_N), {so_st_expr})")
        w(f"q_s0 = cute.assume({q_n}.stride[0], divby=8)")
        w(f"k_s0 = cute.assume({k_n}.stride[0], divby=8)")
        w(f"v_s0 = cute.assume({v_n}.stride[0], divby=8)")
        if cfg.USE_TMA_O:
            w(f"o_s0 = cute.assume({o_n}.stride[0], divby=8)")
            w(f"mO_3d = cute.make_tensor({o_n}.iterator, cute.make_layout((t_len, BD, h_q), stride=(o_s0, 1, BD)))")
        if cfg.is_2cta:
            w(f"mQ_3d = cute.make_tensor({q_n}.iterator, cute.make_layout((t_len, BD, h_q), stride=(q_s0, 1, BD)))")
            w(f"mK_3d = cute.make_tensor({k_n}.iterator, cute.make_layout((tkv, BD, h_kv), stride=(k_s0, 1, BD)))")
            w(f"mV_3d = cute.make_tensor({v_n}.iterator, cute.make_layout((BD, tkv, h_kv), stride=(1, v_s0, BD)))")
            w("tma_op_q = sm100_utils.cluster_shape_to_tma_atom_A((2, 1, 1), mma_qk.thr_id)")
            w("tma_op_k = sm100_utils.cluster_shape_to_tma_atom_B((2, 1, 1), mma_qk.thr_id)")
            w("tma_op_v = sm100_utils.cluster_shape_to_tma_atom_B((2, 1, 1), mma_pv.thr_id)")
            w("tma_q, gQ = cute.nvgpu.make_tiled_tma_atom_A(tma_op_q, mQ_3d, cute.slice_(sQ_layout, (None, None, None, 0)), (BM_CL, BS, BD), mma_qk, cta_layout_vmnk.shape)")
            w("tma_k, gK = cute.nvgpu.make_tiled_tma_atom_B(tma_op_k, mK_3d, cute.slice_(sK_layout, (None, None, None, 0)), (BM_CL, BS, BD), mma_qk, cta_layout_vmnk.shape)")
            w("tma_v, gV = cute.nvgpu.make_tiled_tma_atom_B(tma_op_v, mV_3d, cute.slice_(sV_layout, (None, None, None, 0)), (BM_CL, BD, BS), mma_pv, cta_layout_vmnk.shape)")
        else:
            w(f"mK_3d = cute.make_tensor({k_n}.iterator, cute.make_layout((tkv, BD, h_kv), stride=(k_s0, 1, BD)))")
            w(f"mV_3d = cute.make_tensor({v_n}.iterator, cute.make_layout((BD, tkv, h_kv), stride=(1, v_s0, BD)))")
            w("cl_1 = cute.make_layout((1, 1, 1))")
            if not cfg.PACK_GQA:
                w(f"mQ_3d = cute.make_tensor({q_n}.iterator, cute.make_layout((t_len, BD, h_q), stride=(q_s0, 1, BD)))")
                w("tma_q, gQ = cute.nvgpu.make_tiled_tma_atom_A(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mQ_3d, cute.slice_(sQ_layout, (None, None, None, 0)), (BM, BS, BD), mma_qk, cl_1)")
            w("tma_k, gK = cute.nvgpu.make_tiled_tma_atom_B(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mK_3d, cute.slice_(sK_layout, (None, None, None, 0)), (BM, BS, BD), mma_qk, cl_1)")
            w("tma_v, gV = cute.nvgpu.make_tiled_tma_atom_B(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mV_3d, cute.slice_(sV_layout, (None, None, None, 0)), (BM, BD, BS), mma_pv, cl_1)")
        if cfg.USE_TMA_O:
            w(f"tma_o, gO = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mO_3d, cute.slice_(sO_layout, (None, None, 0)), ({bm}, EPI_N))")
        if cfg.is_2cta:
            w("n_q_cl = (t_len + I32(511)) // I32(512)")
            w("if n_q_cl > I32(0) and h_q > I32(0):")
            cl_str = "(2, 1, 1)"
            grid_lpt = "h_q * I32(2), n_q_cl"
            grid_std = "n_q_cl * I32(2), h_q"
        else:
            if cfg.PACK_GQA:
                w("n_q_cta = (t_len * (h_q // h_kv) + I32(255)) // I32(256)")
                w("grid_h = h_kv")
            else:
                w("n_q_cta = (t_len + I32(255)) // I32(256)")
                w("grid_h = h_q")
            w("if n_q_cta > I32(0) and grid_h > I32(0):")
            cl_str = "(1, 1, 1)"
            grid_lpt = "grid_h, n_q_cta"
            grid_std = "n_q_cta, grid_h"
        with w.block():
            k_args = []
            if not cfg.PACK_GQA:
                k_args.append("tma_q, gQ")
            else:
                k_args.append(q_n)
            k_args.append("tma_k, gK, tma_v, gV")
            if cfg.USE_TMA_O:
                k_args.append("tma_o, gO")
            k_args.append(f"{o_n}, {lse_n}, sQ_layout, sK_layout, sV_layout")
            if cfg.USE_TMA_O:
                k_args.append("sO_layout")
            k_args.append(f"mma_qk, mma_pv, t_len, tkv, h_q, h_kv, {qo_n}, {win_n}, {sc_n}")
            if cfg.USE_CLC:
                if cfg.ATTN_LPT:
                    w(f"tile_sched_params = TileGrid(({grid_lpt}, I32(1)), {cl_str}, 1, True)")
                else:
                    w(f"tile_sched_params = TileGrid(({grid_std}, I32(1)), {cl_str}, 1, True)")
                w("grid_xyz = tile_sched_params.launch_grid()")
                k_args.append("tile_sched_params")
                w(f"kernel({', '.join(k_args)}).launch(")
                w(f"    grid=grid_xyz, block=[THREADS, 1, 1], cluster={cl_str}, min_blocks_per_mp=1, stream=stream,")
                w(")")
            else:
                w(f"kernel({', '.join(k_args)}).launch(")
                if cfg.ATTN_LPT:
                    w(f"    grid=[{grid_lpt}, 1], block=[THREADS, 1, 1], cluster={cl_str}, min_blocks_per_mp=1, stream=stream,")
                else:
                    w(f"    grid=[{grid_std}, 1], block=[THREADS, 1, 1], cluster={cl_str}, min_blocks_per_mp=1, stream=stream,")
                w(")")


def emit_staged_attn(
    w,
    g: ProgramGraph,
    plan,
    spec: Tcgen05Spec,
    order: SoftmaxOrder,
    params_str: str,
    args_str: str,
    *,
    cta_group: int = 1,
    allow_racy: bool = False,
) -> None:
    """Emit the 4-warpgroup SM10x ``tcgen05`` staged forward attention kernel (1-CTA or 2-CTA)."""
    _ = args_str
    is_2cta = (int(cta_group) == 2)
    BM = 128
    BS = order.block
    BD = int(plan["attn.head_dim"])
    EPI_N = 64
    KV_STAGES = int(plan.get("tcgen05.kv_stages", 2))
    K_STAGES = spec.chan_map()["k"].stages
    V_STAGES = spec.chan_map()["v"].stages
    TMEM_COLS = spec.tmem_cols
    USE_CLC = spec.use_clc
    CLC_STAGES = int(plan.get("tcgen05.attn_clc_stages", 1)) if USE_CLC else 1
    USE_TMA_O = bool(plan.get("tcgen05.use_tma_o", False))
    SO_STAGES = int(plan.get("tcgen05.attn_so_stages", 1)) if USE_TMA_O else 1
    SO_ALIAS_SQ = bool(plan.get("tcgen05.attn_so_alias_sq", False)) and USE_TMA_O
    O_INTERIOR_SKIP = False if is_2cta else bool(plan.get("tcgen05.attn_o_interior_skip", False))
    UNIFIED_SOFTMAX = bool(plan.get("tcgen05.attn_unified_softmax", False))
    EARLY_Q_REL = (CLC_STAGES > 1) or SO_ALIAS_SQ
    HOIST_TMA_O = UNIFIED_SOFTMAX or (CLC_STAGES > 1) or SO_ALIAS_SQ or O_INTERIOR_SKIP
    PACK_GQA = False if is_2cta else bool(plan.get("tcgen05.pack_gqa", False))
    SOFTMAX_V2 = bool(plan.get("tcgen05.attn_ptx_softmax", True))
    ATTN_V2 = (str(plan.get("tcgen05.attn_opt", "v2" if is_2cta else "v1")) == "v2") and SOFTMAX_V2
    RESCALE_PIPE = str(plan.get("tcgen05.attn_rescale_pipe", "none")) if ATTN_V2 else "none"
    ATTN_LPT = bool(plan.get("tcgen05.attn_lpt", False))
    COMPACT_B128 = (ATTN_V2 and (BS >= 128)) if is_2cta else (ATTN_LPT and ATTN_V2 and (BS >= 128))
    THREADS = 512
    ACTIVE_WARPS = 15 if USE_CLC else 14
    CLC_CONS_THREADS = ((128 + 128 + 128 + 32) * 2 + 32 + 32) if is_2cta else (ACTIVE_WARPS * 32)
    scale_in_exp = (order.scale == "exponent")
    k_st_sym = "KV_STAGES" if (is_2cta or K_STAGES == V_STAGES) else "K_STAGES"
    v_st_sym = "KV_STAGES" if (is_2cta or K_STAGES == V_STAGES) else "V_STAGES"
    clc_st_sym = "CLC_STAGES" if CLC_STAGES > 1 else "1"
    clc_resp_expr = "clc_resp_ptr + clc_cons.index" if CLC_STAGES > 1 else "clc_resp_ptr"

    cfg = StagedCfg(
        cta_group=2 if is_2cta else 1,
        BS=BS, BD=BD, EPI_N=EPI_N,
        KV_STAGES=KV_STAGES, K_STAGES=K_STAGES, V_STAGES=V_STAGES,
        TMEM_COLS=TMEM_COLS, USE_CLC=USE_CLC, CLC_STAGES=CLC_STAGES,
        USE_TMA_O=USE_TMA_O, SO_STAGES=SO_STAGES, SO_ALIAS_SQ=SO_ALIAS_SQ,
        O_INTERIOR_SKIP=O_INTERIOR_SKIP, UNIFIED_SOFTMAX=UNIFIED_SOFTMAX,
        EARLY_Q_REL=EARLY_Q_REL, HOIST_TMA_O=HOIST_TMA_O, PACK_GQA=PACK_GQA,
        SOFTMAX_V2=SOFTMAX_V2, ATTN_V2=ATTN_V2, RESCALE_PIPE=RESCALE_PIPE,
        ATTN_LPT=ATTN_LPT, COMPACT_B128=COMPACT_B128,
        THREADS=THREADS, ACTIVE_WARPS=ACTIVE_WARPS, CLC_CONS_THREADS=CLC_CONS_THREADS,
        scale_in_exp=scale_in_exp, k_st_sym=k_st_sym, v_st_sym=v_st_sym,
        clc_st_sym=clc_st_sym, clc_resp_expr=clc_resp_expr, order=order,
    )

    rmap = spec.res_map()
    role_map = spec.role_map()
    tmem_bar = next(nb for nb in spec.named_barriers if nb.barrier_id == 2)
    corr_bar = next(nb for nb in spec.named_barriers if nb.barrier_id == 3)

    emit_tcgen05_attn_imports(w, use_clc=USE_CLC)
    emit_staged_common_constants(
        w,
        is_2cta=is_2cta, bm=BM, bs=BS, bd=BD, epi_n=EPI_N,
        kv_stages=KV_STAGES, k_stages=K_STAGES, v_stages=V_STAGES,
        clc_stages=CLC_STAGES, tmem_cols=TMEM_COLS, threads=THREADS,
        active_warps=ACTIVE_WARPS,
        regs_sm=role_map["softmax0"].regs,
        regs_corr=role_map["correction"].regs,
        regs_other=role_map["mma"].regs,
        rmap=rmap, tmem_bar=tmem_bar, corr_bar=corr_bar,
        use_clc=USE_CLC, use_tma_o=USE_TMA_O, so_stages=SO_STAGES,
        pack_gqa=PACK_GQA, attn_lpt=ATTN_LPT,
    )
    if order.exp in ("fma_emu_f32x2", "fma_emu_f32x2_25"):
        emit_ptx_float_helpers(w, pure=True, emit_ex2_emu=False, emit_ex2_emu_f32x2=True)
    else:
        emit_ptx_float_helpers(w, pure=True, emit_ex2_emu=(order.exp != "hardware"))
    if COMPACT_B128:
        emit_single_thread_row_softmax(
            w, order, v2=SOFTMAX_V2, fused_bf16=ATTN_V2, compact_b128=True,
            inplace_gather=False if is_2cta else UNIFIED_SOFTMAX,
        )
    else:
        emit_single_thread_row_softmax(w, order, v2=SOFTMAX_V2, fused_bf16=ATTN_V2)

    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w("def kernel(")
        with w.block():
            if not PACK_GQA:
                w("tma_q: cute.CopyAtom, mQ: cute.Tensor,")
            else:
                w("q: cute.Tensor,")
            w("tma_k: cute.CopyAtom, mK: cute.Tensor,")
            w("tma_v: cute.CopyAtom, mV: cute.Tensor,")
            if USE_TMA_O:
                w("tma_o: cute.CopyAtom, mO: cute.Tensor,")
            w("o: cute.Tensor, lse: cute.Tensor,")
            w("lay_q: cute.ComposedLayout,")
            w("lay_k: cute.ComposedLayout,")
            w("lay_v: cute.ComposedLayout,")
            if USE_TMA_O:
                w("lay_o: cute.ComposedLayout,")
            w("mma_qk: cute.TiledMma,")
            w("mma_pv: cute.TiledMma,")
            w("t_len: cutlass.Int32, tkv: cutlass.Int32,")
            w("h_q: cutlass.Int32, h_kv: cutlass.Int32,")
            w("q_offset: cutlass.Int32, window: cutlass.Int32,")
            w("scale: cutlass.Float32,")
            if USE_CLC:
                w("tile_sched_params: TileGrid,")
        w("):")
        with w.block():
            w("F32 = cutlass.Float32")
            w("BF16 = cutlass.BFloat16")
            w("I32 = cutlass.Int32")
            w("tidx, _, _ = cute.arch.thread_idx()")
            w("bidx, bidy, _ = cute.arch.block_idx()")
            w("warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())")
            if is_2cta:
                w("cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())")
                w("is_leader = (cta_rank == I32(0))")
            elif not ATTN_V2:
                if PACK_GQA:
                    w("n_q_cta = (t_len * (h_q // h_kv) + I32(255)) // I32(256)")
                else:
                    w("n_q_cta = (t_len + I32(255)) // I32(256)")
            w("")
            w("if warp_idx == 13:")
            with w.block():
                if not PACK_GQA:
                    w("cpasync.prefetch_descriptor(tma_q)")
                w("cpasync.prefetch_descriptor(tma_k)")
                w("cpasync.prefetch_descriptor(tma_v)")
                if USE_TMA_O:
                    w("cpasync.prefetch_descriptor(tma_o)")
            w("")
            _emit_staged_storage_and_pipes(w, cfg)

            def _emit_nq_init() -> None:
                if is_2cta:
                    w("n_q_cl = (t_len + I32(511)) // I32(512)")
                elif ATTN_V2:
                    if PACK_GQA:
                        w("n_q_cta = (t_len * (h_q // h_kv) + I32(255)) // I32(256)")
                    else:
                        w("n_q_cta = (t_len + I32(255)) // I32(256)")

            w("if warp_idx >= 12:")
            with w.block():
                w("cute.arch.setmaxregister_decrease(REGS_OTHER)")
                _emit_nq_init()
                _emit_staged_clc_warp(w, cfg)
                _emit_staged_tma_warp(w, cfg)
                _emit_staged_mma_warp(w, cfg)
                w("cute.arch.barrier()")
                w("if warp_idx == 12:")
                with w.block():
                    w("tmem.free(tmem_ptr)")
            w("elif warp_idx >= 8:")
            with w.block():
                w("cute.arch.setmaxregister_decrease(REGS_CORR)")
                _emit_nq_init()
                emit_correction_wg(w, cfg)
                w("cute.arch.barrier()")
            w("else:")
            with w.block():
                w("cute.arch.setmaxregister_increase(REGS_SOFTMAX)")
                _emit_nq_init()
                if is_2cta or UNIFIED_SOFTMAX:
                    emit_unified_softmax_wgs(w, cfg)
                else:
                    emit_split_softmax_wg(w, cfg, 0)
                    emit_split_softmax_wg(w, cfg, 1)
                w("cute.arch.barrier()")
            if is_2cta:
                w("cute.arch.cluster_arrive_relaxed()")
                w("cute.arch.cluster_wait()")
        w("")
        _emit_staged_host_launcher(w, cfg, g, plan, params_str)
        w("")
        w("return host")
    w("")
    w("")


__all__ = ["emit_staged_attn"]
