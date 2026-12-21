# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Legacy SM100/SM103 ``tcgen05`` forward causal GQA attention emitters (Layer 5).

Quarantines the historical 1-CTA emission paths while keeping existing plan pins,
diagnostic tap modes, and compatibility tests working verbatim:
  - ``emit_simple_attn``: 6-warp 1-q-stage baseline + diagnostic tap modes
"""
from __future__ import annotations

from ....graph.program import ProgramGraph
from ....softmax_order import LN2_F32, LOG2_E_F32, SoftmaxOrder
from ...softmax_helpers import emit_ptx_float_helpers, emit_single_thread_row_softmax
from ....ws import Tcgen05Spec


def emit_simple_attn(
    w,
    g: ProgramGraph,
    plan,
    spec: Tcgen05Spec,
    order: SoftmaxOrder,
    params_str: str,
    args_str: str,
    *,
    allow_racy: bool = False,
    diag_mode: str = "",
) -> None:
    """Legacy 1-q-stage (6-warp) SM100/SM103 tcgen05 attention emitter + diagnostic tap modes."""
    from . import _slot_map
    SOFTMAX_V2 = bool(plan.get("tcgen05.attn_ptx_softmax", False))
    BM = 128
    BS = order.block
    BD = int(plan["attn.head_dim"])
    KV_STAGES = int(plan.get("tcgen05.kv_stages", 2))
    TMEM_COLS = spec.tmem_cols
    THREADS = spec.total_threads
    CAUSAL = bool(plan.get("attn.causal", True))
    SOFTCAP = float(plan.get("attn.softcap", 0.0) or 0.0)
    ALIBI = bool(plan.get("attn.alibi", False))
    ALIBI_SCALE = float(plan.get("attn.alibi_scale", 1.0))
    SINK_LOGIT_RAW = plan.get("attn.sink_logit", None)
    SINK_LOGIT = float(SINK_LOGIT_RAW) if SINK_LOGIT_RAW is not None else None
    SCORE_MOD_RAW = plan.get("attn.score_mod", None)
    if SCORE_MOD_RAW is not None:
        from ....score_mod import emit_cute_expr, trace_score_mod, uses_ops, uses_vars

        SCORE_MOD = trace_score_mod(SCORE_MOD_RAW)
        SM_OPS = uses_ops(SCORE_MOD)
        SM_VARS = uses_vars(SCORE_MOD)
    else:
        SCORE_MOD = None
        SM_OPS = frozenset()
        SM_VARS = frozenset()
    HAS_SCORE_MOD = (SOFTCAP > 0.0) or ALIBI or (SCORE_MOD is not None)
    HAS_SINK = SINK_LOGIT is not None
    OVERRIDE_LOG2 = HAS_SCORE_MOD or HAS_SINK
    scale_in_exp = (order.scale == "exponent") and (not OVERRIDE_LOG2)
    CHUNKED_O = BD > 128
    O_CHUNK = 64 if CHUNKED_O else BD
    N_O_CHUNKS = BD // O_CHUNK

    # Derive TMEM column offsets directly from verified Tcgen05Spec residents
    s_col = spec.tmem_offset("tS")
    p_col = spec.tmem_offset("tP")
    o_col = spec.tmem_offset("tO")
    tmem_bar = next(nb for nb in spec.named_barriers if nb.barrier_id == 2)

    w("import cutlass.pipeline as pipeline")
    w("import cutlass.utils as utils")
    w("import cutlass.utils.blackwell_helpers as sm100_utils")
    w("from cutlass.cute.nvgpu import cpasync, tcgen05")
    w("")
    w(f"LOG2_E = {LOG2_E_F32!r}")
    w(f"LN2 = {LN2_F32!r}")
    w(f"BM = {BM}")
    w(f"BS = {BS}")
    w(f"BD = {BD}")
    if CHUNKED_O:
        w(f"O_CHUNK = {O_CHUNK}")
        w(f"N_O_CHUNKS = {N_O_CHUNKS}")
    w(f"KV_STAGES = {KV_STAGES}")
    w(f"TMEM_COLS = {TMEM_COLS}")
    w(f"THREADS = {THREADS}")
    w(f"S_TMEM_COL = {s_col}")
    w(f"P_TMEM_COL = {p_col}")
    w(f"O_TMEM_COL = {o_col}")
    w(f"TMEM_BAR_ID = {tmem_bar.barrier_id}")
    w(f"TMEM_BAR_THREADS = {tmem_bar.threads}")
    w(f"DIAG_MODE = {diag_mode!r}")
    w("")
    _need_tanh = (SOFTCAP > 0.0) or ("tanh" in SM_OPS)
    _is_emu_f32x2 = order.exp in ("fma_emu_f32x2", "fma_emu_f32x2_25")
    if _is_emu_f32x2:
        emit_ptx_float_helpers(w, pure=SOFTMAX_V2, emit_ex2_emu=False, emit_ex2_emu_f32x2=True, emit_tanh=_need_tanh)
    else:
        emit_ptx_float_helpers(w, pure=SOFTMAX_V2, emit_ex2_emu=(order.exp != "hardware"), emit_tanh=_need_tanh)
    emit_single_thread_row_softmax(w, order, v2=SOFTMAX_V2)

    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w("def kernel(")
        with w.block():
            w("tma_q: cute.CopyAtom, mQ: cute.Tensor,")
            w("tma_k: cute.CopyAtom, mK: cute.Tensor,")
            w("tma_v: cute.CopyAtom, mV: cute.Tensor,")
            w("o: cute.Tensor, lse: cute.Tensor,")
            w("lay_q: cute.ComposedLayout,")
            w("lay_k: cute.ComposedLayout,")
            w("lay_v: cute.ComposedLayout,")
            w("mma_qk: cute.TiledMma,")
            w("mma_pv: cute.TiledMma,")
            w("t_len: cutlass.Int32, tkv: cutlass.Int32,")
            w("h_q: cutlass.Int32, h_kv: cutlass.Int32,")
            w("q_offset: cutlass.Int32, window: cutlass.Int32,")
            w("scale: cutlass.Float32,")
        w("):")
        with w.block():
            w("F32 = cutlass.Float32")
            w("BF16 = cutlass.BFloat16")
            w("I32 = cutlass.Int32")
            w("tidx, _, _ = cute.arch.thread_idx()")
            w("bidx, h, _ = cute.arch.block_idx()")
            w("warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())")
            w("")
            w("n_q_tiles = (t_len + I32(127)) // I32(128)")
            w("owned = n_q_tiles - I32(1) - bidx")
            w("kv_h = h // (h_q // h_kv)")
            w("q_start = owned * I32(128)")
            w("q_last = cutlass.min(q_start + I32(128), t_len) - I32(1)")
            if CAUSAL:
                w("k_hi = cutlass.min(q_offset + q_last, tkv - I32(1))")
                w("kb_end = (k_hi // I32(BS)) + I32(1) if k_hi >= I32(0) else I32(0)")
            else:
                w("kb_end = (tkv + I32(BS - 1)) // I32(BS)")
            w("k_lo = (q_offset + q_start - window + I32(1)) if window > I32(0) else I32(0)")
            w("if k_lo < I32(0):")
            with w.block():
                w("k_lo = I32(0)")
            w("kb_start = k_lo // I32(BS)")
            w("n_it = kb_end - kb_start")
            w("")
            w("if warp_idx == 5:")
            with w.block():
                w("cpasync.prefetch_descriptor(tma_q)")
                w("cpasync.prefetch_descriptor(tma_k)")
                w("cpasync.prefetch_descriptor(tma_v)")
            w("")
            w("@cute.struct")
            w("class SharedStorage:")
            with w.block():
                w("q_bars: cute.struct.MemRange[cutlass.Int64, 2]")
                w("k_bars: cute.struct.MemRange[cutlass.Int64, KV_STAGES * 2]")
                w("v_bars: cute.struct.MemRange[cutlass.Int64, KV_STAGES * 2]")
                w("s_bars: cute.struct.MemRange[cutlass.Int64, 2]")
                w("p_bars: cute.struct.MemRange[cutlass.Int64, 2]")
                w("o_bars: cute.struct.MemRange[cutlass.Int64, 2]")
                w("tmem_buf: cutlass.Int32")
            w("")
            w("smem = utils.SmemAllocator()")
            w("storage = smem.allocate(SharedStorage)")
            w("sQ = smem.allocate_tensor(BF16, lay_q.outer, 128, swizzle=lay_q.inner)")
            w("sK = smem.allocate_tensor(BF16, lay_k.outer, 128, swizzle=lay_k.inner)")
            w("sV = smem.allocate_tensor(BF16, lay_v.outer, 128, swizzle=lay_v.inner)")
            w("")
            w("cta_layout = cute.make_layout((1, 1, 1, 1))")
            w("tx_q = cute.size_in_bytes(BF16, cute.slice_(lay_q, (None, None, None, 0)))")
            w("tx_k = cute.size_in_bytes(BF16, cute.slice_(lay_k, (None, None, None, 0)))")
            w("tx_v = cute.size_in_bytes(BF16, cute.slice_(lay_v, (None, None, None, 0)))")
            w("q_pipe = pipeline.PipelineTmaUmma.create(")
            w("    barrier_storage=storage.q_bars.data_ptr(), num_stages=1,")
            w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),")
            w("    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),")
            w("    tx_count=tx_q, cta_layout_vmnk=cta_layout, defer_sync=True,")
            w(")")
            w("k_pipe = pipeline.PipelineTmaUmma.create(")
            w("    barrier_storage=storage.k_bars.data_ptr(), num_stages=KV_STAGES,")
            w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),")
            w("    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),")
            w("    tx_count=tx_k, cta_layout_vmnk=cta_layout, defer_sync=True,")
            w(")")
            w("v_pipe = pipeline.PipelineTmaUmma.create(")
            w("    barrier_storage=storage.v_bars.data_ptr(), num_stages=KV_STAGES,")
            w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),")
            w("    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),")
            w("    tx_count=tx_v, cta_layout_vmnk=cta_layout, defer_sync=True,")
            w(")")
            w("s_pipe = pipeline.PipelineUmmaAsync.create(")
            w("    barrier_storage=storage.s_bars.data_ptr(), num_stages=1,")
            w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),")
            w("    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),")
            w("    cta_layout_vmnk=cta_layout, defer_sync=True,")
            w(")")
            w("p_pipe = pipeline.PipelineAsyncUmma.create(")
            w("    barrier_storage=storage.p_bars.data_ptr(), num_stages=1,")
            w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),")
            w("    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),")
            w("    cta_layout_vmnk=cta_layout, defer_sync=True,")
            w(")")
            w("o_pipe = pipeline.PipelineUmmaAsync.create(")
            w("    barrier_storage=storage.o_bars.data_ptr(), num_stages=1,")
            w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),")
            w("    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),")
            w("    cta_layout_vmnk=cta_layout, defer_sync=True,")
            w(")")
            w("cute.arch.mbarrier_init_fence()")
            w("cute.arch.barrier()")
            w("")
            w("tmem_bar = pipeline.NamedBarrier(barrier_id=TMEM_BAR_ID, num_threads=TMEM_BAR_THREADS)")
            w("tmem = utils.TmemAllocator(")
            w("    storage.tmem_buf, barrier_for_retrieve=tmem_bar, allocator_warp_id=4,")
            w(")")
            w("tmem.allocate(TMEM_COLS)")
            w("tmem.relinquish_alloc_permit()")
            w("tmem.wait_for_alloc()")
            w("tmem_ptr = tmem.retrieve_ptr(F32)")
            w("")
            w("thr_mma_qk = mma_qk.get_slice(0)")
            w("thr_mma_pv = mma_pv.get_slice(0)")
            w("acc_s_shape = mma_qk.partition_shape_C((BM, BS))")
            w("tStS_fake = mma_qk.make_fragment_C(acc_s_shape)")
            w("tStS = cute.make_tensor(tmem_ptr + S_TMEM_COL, tStS_fake.layout)")
            w("acc_o_shape = mma_pv.partition_shape_C((BM, BD))")
            w("tOtO_fake = mma_pv.make_fragment_C(acc_o_shape)")
            w("tOtO = cute.make_tensor(tmem_ptr + O_TMEM_COL, tOtO_fake.layout)")
            w("p_a_shape = mma_pv.partition_shape_A((BM, BS))")
            w("tPtP_fake = mma_pv.make_fragment_A(p_a_shape)")
            w("tPtP = cute.make_tensor(cute.recast_ptr(tmem_ptr + P_TMEM_COL, dtype=BF16), tPtP_fake.layout)")
            w("")
            w("gQ_all = cute.local_tile(mQ, (BM, BD), (None, None, None))")
            w("gK_all = cute.local_tile(mK, (BS, BD), (None, None, None))")
            w("gV_all = cute.local_tile(mV, (BD, BS), (None, None, None))")
            w("tCgQ = thr_mma_qk.partition_A(gQ_all)")
            w("tCgK = thr_mma_qk.partition_B(gK_all)")
            w("tCgV = thr_mma_pv.partition_B(gV_all)")
            w("tQs, tQg_all = cpasync.tma_partition(tma_q, I32(0), cute.make_layout(1), cute.group_modes(sQ, 0, 3), cute.group_modes(tCgQ, 0, 3))")
            w("tKs, tKg_all = cpasync.tma_partition(tma_k, I32(0), cute.make_layout(1), cute.group_modes(sK, 0, 3), cute.group_modes(tCgK, 0, 3))")
            w("tVs, tVg_all = cpasync.tma_partition(tma_v, I32(0), cute.make_layout(1), cute.group_modes(sV, 0, 3), cute.group_modes(tCgV, 0, 3))")
            w("")
            # ---- Role 2: TMA loader (warp 5)
            w("if warp_idx == 5:")
            with w.block():
                w("q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                w("k_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, KV_STAGES)")
                w("v_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, KV_STAGES)")
                w("if n_it > I32(0):")
                with w.block():
                    w("q_pipe.producer_acquire(q_prod)")
                    w("cute.copy(tma_q, tQg_all[(None, owned, 0, h)], tQs[(None, q_prod.index)], tma_bar_ptr=q_pipe.producer_get_barrier(q_prod))")
                    w("q_pipe.producer_commit(q_prod)")
                    w("q_prod.advance()")
                    w("for step in range(0, n_it, 1, unroll=1):")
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
                w("q_pipe.producer_tail(q_prod)")
                w("k_pipe.producer_tail(k_prod)")
                w("v_pipe.producer_tail(v_prod)")
            w("")
            # ---- Role 1: MMA / TMEM (warp 4)
            w("if warp_idx == 4:")
            with w.block():
                w("tSrQ = thr_mma_qk.make_fragment_A(sQ)")
                w("tSrK = thr_mma_qk.make_fragment_B(sK)")
                w("tOrV = thr_mma_pv.make_fragment_B(sV)")
                w("q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
                w("k_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, KV_STAGES)")
                w("v_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, KV_STAGES)")
                w("s_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                w("p_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
                w("o_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                w("if n_it > I32(0):")
                with w.block():
                    w("q_pipe.consumer_wait(q_cons)")
                    w("for step in range(0, n_it, 1, unroll=1):")
                    with w.block():
                        w("k_pipe.consumer_wait(k_cons)")
                        w("k_st = k_cons.index")
                        w("s_pipe.producer_acquire(s_prod)")
                        w("mma_qk.set(tcgen05.Field.ACCUMULATE, False)")
                        w("for kb_i in cutlass.range_constexpr(cute.size(tSrQ, mode=[2])):")
                        with w.block():
                            w("cute.gemm(mma_qk, tStS, tSrQ[None, None, kb_i, q_cons.index], tSrK[None, None, kb_i, k_st], tStS)")
                            w("mma_qk.set(tcgen05.Field.ACCUMULATE, True)")
                        w("s_pipe.producer_commit(s_prod)")
                        w("s_prod.advance()")
                        w("k_pipe.consumer_release(k_cons)")
                        w("k_cons.advance()")
                        w("v_pipe.consumer_wait(v_cons)")
                        w("v_st = v_cons.index")
                        w("p_pipe.consumer_wait(p_cons)")
                        w("o_pipe.producer_acquire(o_prod)")
                        w("mma_pv.set(tcgen05.Field.ACCUMULATE, step > I32(0))")
                        w("for kb_i in cutlass.range_constexpr(cute.size(tPtP, mode=[2])):")
                        with w.block():
                            w("cute.gemm(mma_pv, tOtO, tPtP[None, None, kb_i], tOrV[None, None, kb_i, v_st], tOtO)")
                            w("mma_pv.set(tcgen05.Field.ACCUMULATE, True)")
                        w("o_pipe.producer_commit(o_prod)")
                        w("o_prod.advance()")
                        w("p_pipe.consumer_release(p_cons)")
                        w("p_cons.advance()")
                        w("v_pipe.consumer_release(v_cons)")
                        w("v_cons.advance()")
                    w("q_pipe.consumer_release(q_cons)")
                    w("q_cons.advance()")
                w("s_pipe.producer_tail(s_prod)")
                w("o_pipe.producer_tail(o_prod)")
            w("")
            # ---- Role 0: Softmax + O rescale + final O/LSE stores (warps 0..3; 1 thread per row!)
            w("if warp_idx < 4:")
            with w.block():
                w("ld_s_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32, tcgen05.Pack.NONE), F32)")
                w("st_p_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x16, tcgen05.Unpack.NONE), BF16)")
                w("ld_o_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32, tcgen05.Pack.NONE), F32)")
                w("st_o_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x32, tcgen05.Unpack.NONE), F32)")
                w("tS_view = tStS[(None, None), 0, 0]")
                w("tP_view = cute.recast_tensor(cute.local_tile(tS_view, (BM, BS // 2), (0, 1)), BF16)")
                w("tO_view = tOtO[(None, None), 0, 0]")
                w("tiled_ld_s = tcgen05.make_tmem_copy(ld_s_atom, tS_view)")
                w("tiled_st_p = tcgen05.make_tmem_copy(st_p_atom, tP_view)")
                if CHUNKED_O:
                    w("tO_chunks = cute.flat_divide(tO_view, (BM, O_CHUNK))")
                    w("tO_chunk0 = tO_chunks[(None, None, 0, 0)]")
                    w("tiled_ld_o = tcgen05.make_tmem_copy(ld_o_atom, tO_chunk0)")
                    w("tiled_st_o = tcgen05.make_tmem_copy(st_o_atom, tO_chunk0)")
                else:
                    w("tiled_ld_o = tcgen05.make_tmem_copy(ld_o_atom, tO_view)")
                    w("tiled_st_o = tcgen05.make_tmem_copy(st_o_atom, tO_view)")
                w("thr_ld_s = tiled_ld_s.get_slice(tidx)")
                w("thr_st_p = tiled_st_p.get_slice(tidx)")
                w("thr_ld_o = tiled_ld_o.get_slice(tidx)")
                w("thr_st_o = tiled_st_o.get_slice(tidx)")
                w("tS_ld = thr_ld_s.partition_S(tS_view)")
                w("tP_st = thr_st_p.partition_D(tP_view)")
                if CHUNKED_O:
                    w("tO_ld_all = thr_ld_o.partition_S(tO_chunks)")
                    w("tO_st_all = thr_st_o.partition_D(tO_chunks)")
                    w("tO_reg = cute.make_rmem_tensor(thr_ld_o.partition_D(cute.make_identity_tensor((BM, O_CHUNK))).shape, F32)")
                    w("o_flat = cute.make_tensor(tO_reg.iterator, cute.make_layout((O_CHUNK,)))")
                else:
                    w("tO_ld = thr_ld_o.partition_S(tO_view)")
                    w("tO_st = thr_st_o.partition_D(tO_view)")
                    w("tO_reg = cute.make_rmem_tensor(thr_ld_o.partition_D(cute.make_identity_tensor((BM, BD))).shape, F32)")
                    w("o_flat = cute.make_tensor(tO_reg.iterator, cute.make_layout((BD,)))")
                w("tS_reg = cute.make_rmem_tensor(thr_ld_s.partition_D(cute.make_identity_tensor((BM, BS))).shape, F32)")
                w("tP_reg = cute.make_rmem_tensor(thr_st_p.partition_S(cute.make_identity_tensor((BM, BS))).shape, BF16)")
                w("row_s = cute.make_tensor(tS_reg.iterator, cute.make_layout((BS,)))")
                w("row_p_bf16 = cute.make_tensor(tP_reg.iterator, cute.make_layout((BS,)))")
                w("row_p = cute.make_rmem_tensor((BS,), F32)")
                w("")
                w("s_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
                w("p_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                w("o_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
                w("qi = q_start + tidx")
                w("q_pos = q_offset + qi")
                w("log2_scale = _mul_rn(scale, F32(LOG2_E))")
                w("eff_log2_scale = F32(1.0)" if OVERRIDE_LOG2 else "eff_log2_scale = log2_scale")
                if ALIBI:
                    w(f"alibi_neg_slope = _mul_rn(F32({-ALIBI_SCALE!r}), _ex2_hw(_div_rn(_mul_rn(F32(-8.0), F32(h + I32(1))), F32(h_q))))")
                if SCORE_MOD is not None:
                    if "q_pos" in SM_VARS:
                        w("q_pos_sm_f = F32(q_pos)")
                    if "head" in SM_VARS:
                        w("h_sm_f = F32(h)")
                    if "h_q" in SM_VARS:
                        w("h_q_sm_f = F32(h_q)")
                if HAS_SINK:
                    w(f"m_cur = F32({float(SINK_LOGIT) * float(LOG2_E_F32)!r})")
                    w("d_cur = F32(1.0)")
                else:
                    w("m_cur = F32(-F32.inf)")
                    w("d_cur = F32(0.0)")
                if diag_mode:
                    w("diag_saved = cute.make_rmem_tensor((BD,), F32)")
                    w("diag_saved.fill(F32(0.0))")
                    w("diag_lse = F32(-F32.inf)")
                w("if n_it > I32(0):")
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
                        if diag_mode == "scores_only":
                            w("if step == I32(0):")
                            with w.block():
                                w(f"for dc in cutlass.range_constexpr({min(BS, BD)}):")
                                with w.block():
                                    w("diag_saved[dc] = row_s[dc]")
                                w("diag_lse = row_s[0]")
                        # Scale + score_mod/softcap/alibi + causal/window/ragged mask
                        if SOFTCAP > 0.0:
                            w(f"cap_f = F32({SOFTCAP!r})")
                            w(f"inv_cap_f = F32({(1.0 / SOFTCAP)!r})")
                        w("for c in cutlass.range_constexpr(BS):")
                        with w.block():
                            w("kj = kb * I32(BS) + I32(c)")
                            if HAS_SCORE_MOD:
                                w("val = _mul_rn(row_s[c], scale)")
                                if SOFTCAP > 0.0:
                                    w("val = _mul_rn(cap_f, _tanh_approx(_mul_rn(val, inv_cap_f)))")
                                if ALIBI:
                                    w("d_pos = q_pos - kj")
                                    if not CAUSAL:
                                        w("d_pos = cutlass.select_(d_pos < I32(0), -d_pos, d_pos)")
                                    w("val = _fma_rn(alibi_neg_slope, F32(d_pos), val)")
                                if SCORE_MOD is not None:
                                    if "k_pos" in SM_VARS:
                                        w("k_pos_sm_f = F32(kj)")
                                    sm_lines, sm_res = emit_cute_expr(
                                        SCORE_MOD,
                                        {
                                            "score": "val",
                                            "q_pos": "q_pos_sm_f",
                                            "k_pos": "k_pos_sm_f",
                                            "head": "h_sm_f",
                                            "h_q": "h_q_sm_f",
                                            "batch": "F32(0.0)",
                                        },
                                        float_type="F32",
                                        prefix="_smod",
                                        lg2_fn="_lg2_hw",
                                    )
                                    for ln in sm_lines:
                                        w(ln)
                                    w(f"val = {sm_res}")
                                w("val = _mul_rn(val, F32(LOG2_E))")
                            elif scale_in_exp:
                                w("val = row_s[c]")
                            else:
                                w("val = _mul_rn(row_s[c], log2_scale)")
                            mask_cond = (
                                "qi >= t_len or kj >= tkv or kj > q_pos or (window > I32(0) and kj < q_pos - window + I32(1))"
                                if CAUSAL else
                                "qi >= t_len or kj >= tkv or (window > I32(0) and kj < q_pos - window + I32(1))"
                            )
                            w(f"if {mask_cond}:")
                            with w.block():
                                w("val = -F32.inf")
                            w("row_s[c] = val")
                        w("m_cur, d_cur, rho, do_rescale = _row_softmax_block(row_s, row_p, m_cur, d_cur, eff_log2_scale)")
                        w("for c in cutlass.range_constexpr(BS):")
                        with w.block():
                            w("row_p_bf16[c] = BF16(row_p[c])")
                        if diag_mode == "post_block0_p":
                            w("if step == I32(0):")
                            with w.block():
                                w(f"for dc in cutlass.range_constexpr({min(BS, BD)}):")
                                with w.block():
                                    w("diag_saved[dc] = F32(row_p_bf16[dc])")
                                w("diag_lse = d_cur")
                        w("p_pipe.producer_acquire(p_prod)")
                        w("cute.copy(tiled_st_p, tP_reg, tP_st)")
                        w("if cutlass.const_expr(not allow_racy):")
                        with w.block():
                            w("cute.arch.fence_view_async_tmem_store()")
                        # On step > 0, rescale previous block's tO in TMEM before releasing p_pipe to MMA2!
                        # All 32 warp lanes execute tcgen05.ld / tcgen05.st uniformly (.sync.aligned).
                        w("if step > I32(0):")
                        with w.block():
                            w("o_pipe.consumer_wait(o_cons)")
                            w("rho_eff = rho if do_rescale else F32(1.0)")
                            if CHUNKED_O:
                                w("for oc in cutlass.range_constexpr(N_O_CHUNKS):")
                                with w.block():
                                    w("cute.copy(tiled_ld_o, tO_ld_all[(None, None, None, 0, oc)], tO_reg)")
                                    w("if cutlass.const_expr(not allow_racy):")
                                    with w.block():
                                        w("cute.arch.fence_view_async_tmem_load()")
                                    w("for d in cutlass.range_constexpr(O_CHUNK):")
                                    with w.block():
                                        w("o_flat[d] = _mul_rn(o_flat[d], rho_eff)")
                                    w("cute.copy(tiled_st_o, tO_reg, tO_st_all[(None, None, None, 0, oc)])")
                                    w("if cutlass.const_expr(not allow_racy):")
                                    with w.block():
                                        w("cute.arch.fence_view_async_tmem_store()")
                            else:
                                w("cute.copy(tiled_ld_o, tO_ld, tO_reg)")
                                w("if cutlass.const_expr(not allow_racy):")
                                with w.block():
                                    w("cute.arch.fence_view_async_tmem_load()")
                                w("for d in cutlass.range_constexpr(BD):")
                                with w.block():
                                    w("o_flat[d] = _mul_rn(o_flat[d], rho_eff)")
                                w("cute.copy(tiled_st_o, tO_reg, tO_st)")
                                w("if cutlass.const_expr(not allow_racy):")
                                with w.block():
                                    w("cute.arch.fence_view_async_tmem_store()")
                            w("o_pipe.consumer_release(o_cons)")
                            w("o_cons.advance()")
                        w("p_pipe.producer_commit(p_prod)")
                        w("p_prod.advance()")
                    # Final O drain after last KV block
                    w("o_pipe.consumer_wait(o_cons)")
                    if CHUNKED_O:
                        w("if qi < t_len:")
                        with w.block():
                            w("lse[qi, h] = _row_softmax_finish_lse(m_cur, d_cur, eff_log2_scale)")
                        w("for oc in cutlass.range_constexpr(N_O_CHUNKS):")
                        with w.block():
                            w("cute.copy(tiled_ld_o, tO_ld_all[(None, None, None, 0, oc)], tO_reg)")
                            w("if cutlass.const_expr(not allow_racy):")
                            with w.block():
                                w("cute.arch.fence_view_async_tmem_load()")
                            w("_row_softmax_finish_o(o_flat, d_cur, O_CHUNK)")
                            w("if qi < t_len:")
                            with w.block():
                                w("for d in cutlass.range_constexpr(O_CHUNK):")
                                with w.block():
                                    w("o[qi, h * I32(BD) + I32(oc * O_CHUNK) + I32(d)] = BF16(o_flat[d])")
                        w("o_pipe.consumer_release(o_cons)")
                        w("o_cons.advance()")
                    else:
                        w("cute.copy(tiled_ld_o, tO_ld, tO_reg)")
                        w("if cutlass.const_expr(not allow_racy):")
                        with w.block():
                            w("cute.arch.fence_view_async_tmem_load()")
                        w("o_pipe.consumer_release(o_cons)")
                        w("o_cons.advance()")
                w("else:")
                with w.block():
                    if CHUNKED_O:
                        w("if qi < t_len:")
                        with w.block():
                            if HAS_SINK:
                                w(f"lse[qi, h] = F32({float(SINK_LOGIT)!r})")
                            else:
                                w("lse[qi, h] = F32(-F32.inf)")
                            w("for d in cutlass.range_constexpr(BD):")
                            with w.block():
                                w("o[qi, h * I32(BD) + I32(d)] = BF16(0.0)")
                    else:
                        w("tO_reg.fill(F32(0.0))")
                w("p_pipe.producer_tail(p_prod)")
                if not CHUNKED_O:
                    if diag_mode:
                        w("if qi < t_len:")
                        with w.block():
                            w("lse[qi, h] = diag_lse")
                            w("for d in cutlass.range_constexpr(BD):")
                            with w.block():
                                w("o[qi, h * I32(BD) + I32(d)] = BF16(diag_saved[d])")
                    else:
                        w("_row_softmax_finish_o(o_flat, d_cur, BD)")
                        w("if qi < t_len:")
                        with w.block():
                            w("lse[qi, h] = _row_softmax_finish_lse(m_cur, d_cur, eff_log2_scale)")
                            w("for d in cutlass.range_constexpr(BD):")
                            with w.block():
                                w("o[qi, h * I32(BD) + I32(d)] = BF16(o_flat[d])")
            w("")
            w("cute.arch.barrier()")
            w("tmem.free(tmem_ptr)")
        w("")
        w("@cute.jit")
        w(f"def host({params_str}, stream: cuda.CUstream):")
        with w.block():
            w("I32 = cutlass.Int32")
            w("mma_qk = sm100_utils.make_trivial_tiled_mma(")
            w("    cutlass.BFloat16, cutlass.BFloat16,")
            w("    cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,")
            w("    cutlass.Float32, tcgen05.CtaGroup.ONE, (BM, BS),")
            w(")")
            w("mma_pv = sm100_utils.make_trivial_tiled_mma(")
            w("    cutlass.BFloat16, cutlass.BFloat16,")
            w("    cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.MN,")
            w("    cutlass.Float32, tcgen05.CtaGroup.ONE, (BM, BD),")
            w("    a_source=tcgen05.OperandSource.TMEM,")
            w(")")
            w("sQ_layout = sm100_utils.make_smem_layout_a(mma_qk, (BM, BS, BD), cutlass.BFloat16, 1)")
            w("sK_layout = sm100_utils.make_smem_layout_b(mma_qk, (BM, BS, BD), cutlass.BFloat16, KV_STAGES)")
            w("sV_layout = sm100_utils.make_smem_layout_b(mma_pv, (BM, BD, BS), cutlass.BFloat16, KV_STAGES)")
            _sm = _slot_map(g, plan)
            q_n, k_n, v_n, o_n, lse_n = _sm.get("q", "q"), _sm.get("k", "k"), _sm.get("v", "v"), _sm.get("o", "o"), _sm.get("lse", "lse")
            qo_n, win_n, sc_n = _sm.get("q_offset", "q_offset"), _sm.get("window", "window"), _sm.get("scale", "scale")
            w(f"q_s0 = cute.assume({q_n}.stride[0], divby=8)")
            w(f"k_s0 = cute.assume({k_n}.stride[0], divby=8)")
            w(f"v_s0 = cute.assume({v_n}.stride[0], divby=8)")
            w(f"mQ_3d = cute.make_tensor({q_n}.iterator, cute.make_layout((t_len, BD, h_q), stride=(q_s0, 1, BD)))")
            w(f"mK_3d = cute.make_tensor({k_n}.iterator, cute.make_layout((tkv, BD, h_kv), stride=(k_s0, 1, BD)))")
            w(f"mV_3d = cute.make_tensor({v_n}.iterator, cute.make_layout((BD, tkv, h_kv), stride=(1, v_s0, BD)))")
            w("cl_1 = cute.make_layout((1, 1, 1))")
            w("tma_q, gQ = cute.nvgpu.make_tiled_tma_atom_A(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mQ_3d, cute.slice_(sQ_layout, (None, None, None, 0)), (BM, BS, BD), mma_qk, cl_1)")
            w("tma_k, gK = cute.nvgpu.make_tiled_tma_atom_B(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mK_3d, cute.slice_(sK_layout, (None, None, None, 0)), (BM, BS, BD), mma_qk, cl_1)")
            w("tma_v, gV = cute.nvgpu.make_tiled_tma_atom_B(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mV_3d, cute.slice_(sV_layout, (None, None, None, 0)), (BM, BD, BS), mma_pv, cl_1)")
            w("n_q_tiles = (t_len + I32(127)) // I32(128)")
            w("if n_q_tiles > I32(0) and h_q > I32(0):")
            with w.block():
                w(f"kernel(tma_q, gQ, tma_k, gK, tma_v, gV, {o_n}, {lse_n}, sQ_layout, sK_layout, sV_layout, mma_qk, mma_pv, t_len, tkv, h_q, h_kv, {qo_n}, {win_n}, {sc_n}).launch(")
                w("    grid=[n_q_tiles, h_q, 1], block=[THREADS, 1, 1], cluster=(1, 1, 1), stream=stream,")
                w(")")
        w("")
        w("return host")
    w("")
    w("")




