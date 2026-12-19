# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Native SM100/SM103 ``tcgen05`` tiled windowed causal segmented pointer emitter (Layer 5).

Supports all three tiled pointer modes on Blackwell datacenter targets
(``sm_100f`` / ``sm_100a`` / ``sm_103a``) with exact ABI parity against the SM120
warp-MMA emitter:
  - ``tiled_forward`` : online-LSE + matching-token LSE + sink score + eligible count
  - ``tiled_query``   : backward dQ + sink partial with ``bf16_pair`` (dhi + dlo) or ``bf16`` score adjoint
  - ``tiled_key``     : backward dK with ``bf16_pair`` (dhi + dlo) or ``bf16`` score adjoint

Architecture (9 warps = 288 threads, ``cta_group=1``, ``cluster=(1, 1, 1)``,
``BM=128, BN=64, BD=128, KV_STAGES=2``):
  - Warps 0..3 (128 thr): Epilogue / online-LSE / adjoint split / vectorized 128-bit stores
    (1 thread per TMEM row across all 128 datapaths -> zero cross-thread quad reductions).
  - Warp  4    ( 32 thr): TMEM allocator + ``tcgen05.mma.cta_group::1.kind::f16``
    (BF16 inputs -> FP32 accumulator; zero warp MMA).
  - Warps 5..8 (128 thr): ``PipelineAsyncUmma`` loader (128-bit ``cp.async`` G2S into
    ``S<3,4,3>`` swizzled SMEM, followed by ``NamedBarrier(3, 128)`` +
    ``fence_proxy('async.shared', space='cta')``).
  - Exploits the exact physical SMEM identity between ``(64, 128)`` BF16 K-major
    ``Swizzle(3, 4, 3)`` and ``(128, 64)`` BF16 MN-major ``Swizzle(3, 4, 3)`` so
    backward ``sK`` (in ``query``) and ``sQ`` (in ``key``) require zero SMEM transpose.

Pure Python (Layer 5): zero ``cutlass``, ``numpy``, or ``torch`` imports.
"""
from __future__ import annotations

from ...lfam.windowed_pointer import parse_tiled_op
from ...ws.tcgen05_windowed_pointer import (
    BD,
    BM,
    BN,
    LN2,
    LOG2E,
    SCALE,
    _as_graph,
    _prog_name,
    _resolve_op,
    build_tcgen05_windowed_pointer_spec,
)


def _emit_device_helpers(w, *, mode: str) -> None:
    """Emit CuTe DSL device helpers for SM100/SM103 tcgen05 windowed pointer."""
    w("import cutlass.pipeline as pipeline")
    w("import cutlass.utils as utils")
    w("import cutlass.utils.blackwell_helpers as bh")
    w("from cutlass import BFloat16, Float32, Int32, Int64")
    w("from cutlass.cute.nvgpu import cpasync, tcgen05")
    w("")
    w(f"SCALE = {SCALE!r}")
    w(f"LOG2E = {LOG2E!r}")
    w(f"LN2 = {LN2!r}")
    w(f"BM = {BM}")
    w(f"BN = {BN}")
    w(f"BD = {BD}")
    w("KV_STAGES = 2")
    w("")
    w("def _wexp(x):")
    with w.block():
        w("return cute.math.exp2(x * Float32(LOG2E), fastmath=True)")
    w("")
    if mode == "forward":
        w("def _wlog(x):")
        with w.block():
            w("return cute.math.log2(x, fastmath=True) * Float32(LN2)")
        w("")
    if mode == "query":
        w("@cute.jit")
        w("def _finish_dq(real: Float32, sink_val: Float32, ds: Float32):")
        with w.block():
            w("return cute.arch.inline_ptx('{ .reg .f32 r, s, p; mul.rn.f32 r, {$r0}, {$r3}; mul.rn.f32 s, {$r2}, {$r3}; mul.rn.f32 p, {$r1}, s; add.rn.f32 {$w0}, r, p; }', write_only_types=[Float32], read_only_args=[real, sink_val, ds, Float32(SCALE)])")
        w("")
    # 128-thread 128-bit cp.async G2S loader into hierarchical (rows, (64, 2)) S<3,4,3> SMEM
    w("@cute.jit")
    w("def _load_qk_cp(qk: cute.Tensor, destination: cute.Tensor, seq_base: Int32, position: Int32, which: cutlass.Constexpr, seq_len: Int32, ltid: Int32, atom_g2s, rows: cutlass.Constexpr):")
    with w.block():
        w("n_it = rows // 16")
        w("src_base = qk.iterator.toint()")
        w("c_idx = ltid & Int32(7)")
        w("cc = c_idx << Int32(3)")
        w("r0 = ltid >> Int32(3)")
        w("for half in cutlass.range_constexpr(2):")
        with w.block():
            w("col_off = Int32(which * 128 + half * 64) + cc")
            w("for it in cutlass.range_constexpr(n_it):")
            with w.block():
                w("rr = r0 + Int32(it * 16)")
                w("s_v = cute.local_tile(destination[rr, (None, half)], (8,), (c_idx,))")
                w("pos = position + rr")
                w("if pos < seq_len:")
                with w.block():
                    w("elem_off = Int64(seq_base + pos) * Int64(256) + Int64(col_off)")
                    w("g_p = cute.make_ptr(BFloat16, src_base + elem_off * Int64(2), cute.AddressSpace.gmem, assumed_align=16)")
                    w("g_v = cute.make_tensor(g_p, cute.make_layout((8,)))")
                    w("cute.copy(atom_g2s, g_v, s_v)")
                w("else:")
                with w.block():
                    w("s_v.fill(BFloat16(0.0))")
    w("")


def _emit_epilogue_forward(w) -> None:
    """Emit 128-thread (1 thread per query row) forward online-LSE epilogue."""
    w("bar_epi = pipeline.NamedBarrier(barrier_id=1, num_threads=128)")
    w("ld_32_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32, tcgen05.Pack.NONE), Float32)")
    w("tS_v = tStS[(None, None), 0, 0]")
    w("tS_c0 = cute.local_tile(tS_v, (BM, 32), (0, 0))")
    w("tS_c1 = cute.local_tile(tS_v, (BM, 32), (0, 1))")
    w("tiled_ld_32 = tcgen05.make_tmem_copy(ld_32_atom, tS_c0)")
    w("thr_ld_32 = tiled_ld_32.get_slice(tidx)")
    w("tS_ld0, tS_ld1 = thr_ld_32.partition_S(tS_c0), thr_ld_32.partition_S(tS_c1)")
    w("rS_32 = cute.make_rmem_tensor(thr_ld_32.partition_D(cute.make_identity_tensor((BM, 32))).shape, Float32)")
    w("s_flat = cute.make_tensor(rS_32.iterator, cute.make_layout((32,)))")
    w("")
    # Stage sink[128] once into SMEM and compute per-row sink_score from sQ_load
    w("sSink[tidx] = sink[tidx]")
    w("bar_epi.arrive_and_wait()")
    w("sink_acc = Float32(0.0)")
    w("r_q8 = cute.make_rmem_tensor((8,), BFloat16)")
    w("for half in cutlass.range_constexpr(2):")
    with w.block():
        w("for v in cutlass.range_constexpr(8):")
        with w.block():
            w("cute.autovec_copy(cute.local_tile(sQ_load[tidx, (None, half)], (8,), (Int32(v),)), r_q8)")
            w("for j in cutlass.range_constexpr(8):")
            with w.block():
                w("sink_acc = sink_acc + r_q8[j].to(Float32) * sSink[Int32(half * 64 + v * 8 + j)]")
    w("sink_score = sink_acc * Float32(SCALE)")
    w("maximum = sink_score")
    w("total = Float32(1.0)")
    w("match_max = Float32(-Float32.inf)")
    w("match_total = Float32(0.0)")
    w("counts = Float32(0.0)")
    w("")
    # Per-row query metadata in registers
    w("qpos = query_position + tidx")
    w("qi_val = Int64(3)")
    w("qt_val = Int64(-1)")
    w("qs_val = Int32(-1)")
    w("if qpos < seq_len:")
    with w.block():
        w("q_gidx = seq_base + qpos")
        w("qi_val = ids[q_gidx]")
        w("qt_val = targets[q_gidx]")
        w("qs_val = segments[q_gidx]")
    w("")
    w("s_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    w("if n_it > Int32(0):")
    with w.block():
        w("for step in range(0, n_it, 1, unroll=1):")
        with w.block():
            w("k_base = (first + step) * Int32(BN)")
            w("if tidx < Int32(BN):")
            with w.block():
                w("k_p = k_base + tidx")
                w("kt_i, ks_i = Int64(3), Int32(-1)")
                w("if k_p < seq_len:")
                with w.block():
                    w("k_gidx = seq_base + k_p")
                    w("kt_i = ids[k_gidx]")
                    w("ks_i = segments[k_gidx]")
                w("sKi[tidx] = kt_i")
                w("sKs[tidx] = ks_i")
            w("bar_epi.arrive_and_wait()")
            w("s_pipe.consumer_wait(s_cons)")
            for ch in range(2):
                w(f"cute.copy(tiled_ld_32, tS_ld{ch}, rS_32)")
                w("if cutlass.const_expr(not allow_racy):")
                with w.block():
                    w("cute.arch.fence_view_async_tmem_load()")
                w("chunk_max = Float32(-Float32.inf)")
                w("chunk_match_max = Float32(-Float32.inf)")
                w("for c in cutlass.range_constexpr(32):")
                with w.block():
                    w(f"ci = Int32({ch * 32}) + Int32(c)")
                    w("kpos = k_base + ci")
                    w("ki_c = sKi[ci]")
                    w("ks_c = sKs[ci]")
                    w("valid = (qpos < seq_len) and (kpos < seq_len) and (kpos < qpos) and (qpos - kpos <= window) and (qs_val == ks_c) and (qi_val != eos) and (ki_c != eos)")
                    w("val = Float32(-Float32.inf)")
                    w("if valid:")
                    with w.block():
                        w("val = s_flat[c] * Float32(SCALE)")
                        w("counts = counts + Float32(1.0)")
                        w("chunk_max = cute.arch.fmax(chunk_max, val)")
                        w("if ki_c == qt_val:")
                        with w.block():
                            w("chunk_match_max = cute.arch.fmax(chunk_match_max, val)")
                    w("s_flat[c] = val")
                w("new_max = cute.arch.fmax(maximum, chunk_max)")
                w("sum_c = Float32(0.0)")
                w("for c in cutlass.range_constexpr(32):")
                with w.block():
                    w("if s_flat[c] != Float32(-Float32.inf):")
                    with w.block():
                        w("sum_c = sum_c + _wexp(s_flat[c] - new_max)")
                w("total = total * _wexp(maximum - new_max) + sum_c")
                w("maximum = new_max")
                w("new_match = cute.arch.fmax(match_max, chunk_match_max)")
                w("origin = new_match")
                w("if origin == Float32(-Float32.inf):")
                with w.block():
                    w("origin = Float32(0.0)")
                w("msum_c = Float32(0.0)")
                w("for c in cutlass.range_constexpr(32):")
                with w.block():
                    w(f"ci = Int32({ch * 32}) + Int32(c)")
                    w("if s_flat[c] != Float32(-Float32.inf) and sKi[ci] == qt_val:")
                    with w.block():
                        w("msum_c = msum_c + _wexp(s_flat[c] - origin)")
                w("match_total = match_total * _wexp(match_max - origin) + msum_c")
                w("match_max = new_match")
            w("s_pipe.consumer_release(s_cons)")
            w("s_cons.advance()")
            w("bar_epi.arrive_and_wait()")
    w("")
    w("if qpos < seq_len:")
    with w.block():
        w("global_row = seq_base + qpos")
        w("mlse = Float32(-Float32.inf)")
        w("if match_total > Float32(0.0):")
        with w.block():
            w("mlse = match_max + _wlog(match_total)")
        w("stats[global_row, 0] = maximum + _wlog(total)")
        w("stats[global_row, 1] = mlse")
        w("stats[global_row, 2] = sink_score")
        w("stats[global_row, 3] = counts")


def _emit_epilogue_query(w, *, bf16_pair: bool) -> None:
    """Emit 128-thread (1 thread per query row) backward dQ + sink partial epilogue."""
    w("bar_epi = pipeline.NamedBarrier(barrier_id=1, num_threads=128)")
    w("ld_32_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32, tcgen05.Pack.NONE), Float32)")
    w("st_16_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x16, tcgen05.Unpack.NONE), BFloat16)")
    w("tS_v = tStS[(None, None), 0, 0]")
    w("tS_c0 = cute.local_tile(tS_v, (BM, 32), (0, 0))")
    w("tS_c1 = cute.local_tile(tS_v, (BM, 32), (0, 1))")
    w("tDHi_f32 = cute.make_tensor(tmem_ptr + 64, tS_c0.layout)")
    w("tDHi_v = cute.recast_tensor(tDHi_f32, BFloat16)")
    w("tDHi_c0 = cute.local_tile(tDHi_v, (BM, 32), (0, 0))")
    w("tDHi_c1 = cute.local_tile(tDHi_v, (BM, 32), (0, 1))")
    if bf16_pair:
        w("tDLo_f32 = cute.make_tensor(tmem_ptr + 96, tS_c0.layout)")
        w("tDLo_v = cute.recast_tensor(tDLo_f32, BFloat16)")
        w("tDLo_c0 = cute.local_tile(tDLo_v, (BM, 32), (0, 0))")
        w("tDLo_c1 = cute.local_tile(tDLo_v, (BM, 32), (0, 1))")
    w("tDQ_v = tDQ[(None, None), 0, 0]")
    w("tDQ_c0 = cute.local_tile(tDQ_v, (BM, 32), (0, 0))")
    w("tDQ_c1 = cute.local_tile(tDQ_v, (BM, 32), (0, 1))")
    w("tDQ_c2 = cute.local_tile(tDQ_v, (BM, 32), (0, 2))")
    w("tDQ_c3 = cute.local_tile(tDQ_v, (BM, 32), (0, 3))")
    w("tiled_ld_32 = tcgen05.make_tmem_copy(ld_32_atom, tS_c0)")
    w("tiled_st_16 = tcgen05.make_tmem_copy(st_16_atom, tDHi_c0)")
    w("thr_ld_32 = tiled_ld_32.get_slice(tidx)")
    w("thr_st_16 = tiled_st_16.get_slice(tidx)")
    w("tS_ld0, tS_ld1 = thr_ld_32.partition_S(tS_c0), thr_ld_32.partition_S(tS_c1)")
    w("tDHi_st0, tDHi_st1 = thr_st_16.partition_D(tDHi_c0), thr_st_16.partition_D(tDHi_c1)")
    if bf16_pair:
        w("tDLo_st0, tDLo_st1 = thr_st_16.partition_D(tDLo_c0), thr_st_16.partition_D(tDLo_c1)")
    w("tDQ_ld0, tDQ_ld1 = thr_ld_32.partition_S(tDQ_c0), thr_ld_32.partition_S(tDQ_c1)")
    w("tDQ_ld2, tDQ_ld3 = thr_ld_32.partition_S(tDQ_c2), thr_ld_32.partition_S(tDQ_c3)")
    w("rS_32 = cute.make_rmem_tensor(thr_ld_32.partition_D(cute.make_identity_tensor((BM, 32))).shape, Float32)")
    w("rDHi_32 = cute.make_rmem_tensor(thr_st_16.partition_S(cute.make_identity_tensor((BM, 32))).shape, BFloat16)")
    w("s_flat = cute.make_tensor(rS_32.iterator, cute.make_layout((32,)))")
    w("dhi_flat = cute.make_tensor(rDHi_32.iterator, cute.make_layout((32,)))")
    if bf16_pair:
        w("rDLo_32 = cute.make_rmem_tensor(thr_st_16.partition_S(cute.make_identity_tensor((BM, 32))).shape, BFloat16)")
        w("dlo_flat = cute.make_tensor(rDLo_32.iterator, cute.make_layout((32,)))")
    w("")
    w("sSink[tidx] = sink[tidx]")
    w("qpos = query_position + tidx")
    w("qi_val, qt_val, qs_val = Int64(3), Int64(-1), Int32(-1)")
    w("row_lse, row_match, row_u, row_v, sink_delta = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)")
    w("if qpos < seq_len:")
    with w.block():
        w("q_gidx = seq_base + qpos")
        w("qi_val = ids[q_gidx]")
        w("qt_val = targets[q_gidx]")
        w("qs_val = segments[q_gidx]")
        w("row_lse = stats[q_gidx, 0]")
        w("row_match = stats[q_gidx, 1]")
        w("row_u = post[q_gidx, 0]")
        w("row_v = post[q_gidx, 1]")
        w("if stats[q_gidx, 3] > Float32(0.0):")
        with w.block():
            w("ds_s = _wexp(stats[q_gidx, 2] - row_lse) * (row_u + row_v)")
            w("sink_delta = (ds_s - row_v) * inv_m")
    w("bar_epi.arrive_and_wait()")
    w("")
    w("s_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    w("ds_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
    w("dq_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    w("if n_it > Int32(0):")
    with w.block():
        w("for step in range(0, n_it, 1, unroll=1):")
        with w.block():
            w("k_base = (first + step) * Int32(BN)")
            w("if tidx < Int32(BN):")
            with w.block():
                w("k_p = k_base + tidx")
                w("kt_i, ks_i = Int64(3), Int32(-1)")
                w("if k_p < seq_len:")
                with w.block():
                    w("k_gidx = seq_base + k_p")
                    w("kt_i = ids[k_gidx]")
                    w("ks_i = segments[k_gidx]")
                w("sKi[tidx] = kt_i")
                w("sKs[tidx] = ks_i")
            w("bar_epi.arrive_and_wait()")
            w("s_pipe.consumer_wait(s_cons)")
            w("ds_pipe.producer_acquire(ds_prod)")
            for ch in range(2):
                w(f"cute.copy(tiled_ld_32, tS_ld{ch}, rS_32)")
                w("if cutlass.const_expr(not allow_racy):")
                with w.block():
                    w("cute.arch.fence_view_async_tmem_load()")
                w("for c in cutlass.range_constexpr(32):")
                with w.block():
                    w(f"ci = Int32({ch * 32}) + Int32(c)")
                    w("kpos = k_base + ci")
                    w("ki_c = sKi[ci]")
                    w("ks_c = sKs[ci]")
                    w("valid = (qpos < seq_len) and (kpos < seq_len) and (kpos < qpos) and (qpos - kpos <= window) and (qs_val == ks_c) and (qi_val != eos) and (ki_c != eos)")
                    w("val = Float32(0.0)")
                    w("if valid:")
                    with w.block():
                        w("sc = s_flat[c] * Float32(SCALE)")
                        w("val = _wexp(sc - row_lse) * (row_u + row_v)")
                        w("if ki_c == qt_val:")
                        with w.block():
                            w("val = val - row_u * _wexp(sc - row_match)")
                        w("val = val * inv_m")
                    w("hi = BFloat16(val)")
                    w("dhi_flat[c] = hi")
                    if bf16_pair:
                        w("dlo_flat[c] = BFloat16(val - hi.to(Float32))")
                w(f"cute.copy(tiled_st_16, rDHi_32, tDHi_st{ch})")
                if bf16_pair:
                    w(f"cute.copy(tiled_st_16, rDLo_32, tDLo_st{ch})")
            w("if cutlass.const_expr(not allow_racy):")
            with w.block():
                w("cute.arch.fence_view_async_tmem_store()")
            w("s_pipe.consumer_release(s_cons)")
            w("s_cons.advance()")
            w("ds_pipe.producer_commit(ds_prod)")
            w("ds_prod.advance()")
            w("bar_epi.arrive_and_wait()")
    w("ds_pipe.producer_tail(ds_prod)")
    w("")
    # Drain tDQ in four 32-col chunks to keep register pressure minimal (0 B stack)
    w("dnorm_base = dnorm.iterator.toint()")
    w("part_base = part.iterator.toint()")
    w("r_dq4 = cute.make_rmem_tensor((4,), Float32)")
    w("r_pt4 = cute.make_rmem_tensor((4,), Float32)")
    w("r_q8 = cute.make_rmem_tensor((8,), BFloat16)")
    w("sink_scale_d = sink_delta * Float32(SCALE)")
    w("if n_it > Int32(0):")
    with w.block():
        w("dq_pipe.consumer_wait(dq_cons)")
    for ch in range(4):
        half = ch // 2
        sub_v_base = (ch % 2) * 4  # 4 chunks of 8 BF16 = 32 cols
        w("if n_it > Int32(0):")
        with w.block():
            w(f"cute.copy(tiled_ld_32, tDQ_ld{ch}, rS_32)")
            w("if cutlass.const_expr(not allow_racy):")
            with w.block():
                w("cute.arch.fence_view_async_tmem_load()")
        w("else:")
        with w.block():
            w("rS_32.fill(Float32(0.0))")
        w("if qpos < seq_len:")
        with w.block():
            w("q_gidx = seq_base + qpos")
            w("for g8 in cutlass.range_constexpr(4):")
            with w.block():
                w(f"cute.autovec_copy(cute.local_tile(sQ_load[tidx, (None, {half})], (8,), (Int32({sub_v_base}) + Int32(g8),)), r_q8)")
                w("for p4 in cutlass.range_constexpr(2):")
                with w.block():
                    w("for j in cutlass.range_constexpr(4):")
                    with w.block():
                        w("c_loc = g8 * 8 + p4 * 4 + j")
                        w(f"col_i = Int32({ch * 32}) + Int32(c_loc)")
                        w("r_dq4[j] = _finish_dq(s_flat[c_loc], sSink[col_i], sink_delta)")
                        w("r_pt4[j] = r_q8[p4 * 4 + j].to(Float32) * sink_scale_d")
                    w(f"col_off = Int32({ch * 32}) + Int32(g8 * 8 + p4 * 4)")
                    w("g_dq_p = cute.make_ptr(Float32, dnorm_base + (Int64(q_gidx) * Int64(256) + Int64(col_off)) * Int64(4), cute.AddressSpace.gmem, assumed_align=16)")
                    w("cute.autovec_copy(r_dq4, cute.make_tensor(g_dq_p, cute.make_layout((4,))))")
                    w("g_pt_p = cute.make_ptr(Float32, part_base + (Int64(q_gidx) * Int64(128) + Int64(col_off)) * Int64(4), cute.AddressSpace.gmem, assumed_align=16)")
                    w("cute.autovec_copy(r_pt4, cute.make_tensor(g_pt_p, cute.make_layout((4,))))")
    w("if n_it > Int32(0):")
    with w.block():
        w("dq_pipe.consumer_release(dq_cons)")
        w("dq_cons.advance()")


def _emit_epilogue_key(w, *, bf16_pair: bool) -> None:
    """Emit 128-thread (1 thread per key row) backward dK epilogue."""
    w("bar_epi = pipeline.NamedBarrier(barrier_id=1, num_threads=128)")
    w("ld_32_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32, tcgen05.Pack.NONE), Float32)")
    w("st_16_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x16, tcgen05.Unpack.NONE), BFloat16)")
    w("tST_v = tST[(None, None), 0, 0]")
    w("tST_c0 = cute.local_tile(tST_v, (BM, 32), (0, 0))")
    w("tST_c1 = cute.local_tile(tST_v, (BM, 32), (0, 1))")
    w("tDHi_f32 = cute.make_tensor(tmem_ptr + 64, tST_c0.layout)")
    w("tDHi_v = cute.recast_tensor(tDHi_f32, BFloat16)")
    w("tDHi_c0 = cute.local_tile(tDHi_v, (BM, 32), (0, 0))")
    w("tDHi_c1 = cute.local_tile(tDHi_v, (BM, 32), (0, 1))")
    if bf16_pair:
        w("tDLo_f32 = cute.make_tensor(tmem_ptr + 96, tST_c0.layout)")
        w("tDLo_v = cute.recast_tensor(tDLo_f32, BFloat16)")
        w("tDLo_c0 = cute.local_tile(tDLo_v, (BM, 32), (0, 0))")
        w("tDLo_c1 = cute.local_tile(tDLo_v, (BM, 32), (0, 1))")
    w("tDK_v = tDK[(None, None), 0, 0]")
    w("tDK_c0 = cute.local_tile(tDK_v, (BM, 32), (0, 0))")
    w("tDK_c1 = cute.local_tile(tDK_v, (BM, 32), (0, 1))")
    w("tDK_c2 = cute.local_tile(tDK_v, (BM, 32), (0, 2))")
    w("tDK_c3 = cute.local_tile(tDK_v, (BM, 32), (0, 3))")
    w("tiled_ld_32 = tcgen05.make_tmem_copy(ld_32_atom, tST_c0)")
    w("tiled_st_16 = tcgen05.make_tmem_copy(st_16_atom, tDHi_c0)")
    w("thr_ld_32 = tiled_ld_32.get_slice(tidx)")
    w("thr_st_16 = tiled_st_16.get_slice(tidx)")
    w("tST_ld0, tST_ld1 = thr_ld_32.partition_S(tST_c0), thr_ld_32.partition_S(tST_c1)")
    w("tDHi_st0, tDHi_st1 = thr_st_16.partition_D(tDHi_c0), thr_st_16.partition_D(tDHi_c1)")
    if bf16_pair:
        w("tDLo_st0, tDLo_st1 = thr_st_16.partition_D(tDLo_c0), thr_st_16.partition_D(tDLo_c1)")
    w("tDK_ld0, tDK_ld1 = thr_ld_32.partition_S(tDK_c0), thr_ld_32.partition_S(tDK_c1)")
    w("tDK_ld2, tDK_ld3 = thr_ld_32.partition_S(tDK_c2), thr_ld_32.partition_S(tDK_c3)")
    w("rST_32 = cute.make_rmem_tensor(thr_ld_32.partition_D(cute.make_identity_tensor((BM, 32))).shape, Float32)")
    w("rDHi_32 = cute.make_rmem_tensor(thr_st_16.partition_S(cute.make_identity_tensor((BM, 32))).shape, BFloat16)")
    w("st_flat = cute.make_tensor(rST_32.iterator, cute.make_layout((32,)))")
    w("dhi_flat = cute.make_tensor(rDHi_32.iterator, cute.make_layout((32,)))")
    if bf16_pair:
        w("rDLo_32 = cute.make_rmem_tensor(thr_st_16.partition_S(cute.make_identity_tensor((BM, 32))).shape, BFloat16)")
        w("dlo_flat = cute.make_tensor(rDLo_32.iterator, cute.make_layout((32,)))")
    w("")
    w("kpos = key_position + tidx")
    w("ki_val, ks_val = Int64(3), Int32(-1)")
    w("if kpos < seq_len:")
    with w.block():
        w("k_gidx = seq_base + kpos")
        w("ki_val = ids[k_gidx]")
        w("ks_val = segments[k_gidx]")
    w("")
    w("s_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    w("ds_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
    w("dk_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
    w("if n_it > Int32(0):")
    with w.block():
        w("for step in range(0, n_it, 1, unroll=1):")
        with w.block():
            w("q_base = (first + step) * Int32(BN)")
            w("if tidx < Int32(BN):")
            with w.block():
                w("q_p = q_base + tidx")
                w("qi_s, qt_s, qs_s = Int64(3), Int64(-1), Int32(-1)")
                w("lse_s, mat_s, u_s, v_s = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)")
                w("if q_p < seq_len:")
                with w.block():
                    w("q_gidx = seq_base + q_p")
                    w("qi_s = ids[q_gidx]")
                    w("qt_s = targets[q_gidx]")
                    w("qs_s = segments[q_gidx]")
                    w("lse_s = stats[q_gidx, 0]")
                    w("mat_s = stats[q_gidx, 1]")
                    w("u_s = post[q_gidx, 0]")
                    w("v_s = post[q_gidx, 1]")
                w("sQi[tidx] = qi_s")
                w("sQt[tidx] = qt_s")
                w("sQs[tidx] = qs_s")
                w("sColLse[tidx] = lse_s")
                w("sColMatch[tidx] = mat_s")
                w("sColU[tidx] = u_s")
                w("sColV[tidx] = v_s")
            w("bar_epi.arrive_and_wait()")
            w("s_pipe.consumer_wait(s_cons)")
            w("ds_pipe.producer_acquire(ds_prod)")
            for ch in range(2):
                w(f"cute.copy(tiled_ld_32, tST_ld{ch}, rST_32)")
                w("if cutlass.const_expr(not allow_racy):")
                with w.block():
                    w("cute.arch.fence_view_async_tmem_load()")
                w("for c in cutlass.range_constexpr(32):")
                with w.block():
                    w(f"ci = Int32({ch * 32}) + Int32(c)")
                    w("qpos = q_base + ci")
                    w("qi_c = sQi[ci]")
                    w("qs_c = sQs[ci]")
                    w("valid = (qpos < seq_len) and (kpos < seq_len) and (kpos < qpos) and (qpos - kpos <= window) and (qs_c == ks_val) and (qi_c != eos) and (ki_val != eos)")
                    w("val = Float32(0.0)")
                    w("if valid:")
                    with w.block():
                        w("sc = st_flat[c] * Float32(SCALE)")
                        w("u_c = sColU[ci]")
                        w("val = _wexp(sc - sColLse[ci]) * (u_c + sColV[ci])")
                        w("if ki_val == sQt[ci]:")
                        with w.block():
                            w("val = val - u_c * _wexp(sc - sColMatch[ci])")
                        w("val = val * inv_m")
                    w("hi = BFloat16(val)")
                    w("dhi_flat[c] = hi")
                    if bf16_pair:
                        w("dlo_flat[c] = BFloat16(val - hi.to(Float32))")
                w(f"cute.copy(tiled_st_16, rDHi_32, tDHi_st{ch})")
                if bf16_pair:
                    w(f"cute.copy(tiled_st_16, rDLo_32, tDLo_st{ch})")
            w("if cutlass.const_expr(not allow_racy):")
            with w.block():
                w("cute.arch.fence_view_async_tmem_store()")
            w("s_pipe.consumer_release(s_cons)")
            w("s_cons.advance()")
            w("ds_pipe.producer_commit(ds_prod)")
            w("ds_prod.advance()")
            w("bar_epi.arrive_and_wait()")
    w("ds_pipe.producer_tail(ds_prod)")
    w("")
    # Drain tDK in four 32-col chunks to keep register pressure minimal (0 B stack)
    w("dnorm_base = dnorm.iterator.toint()")
    w("r_dk4 = cute.make_rmem_tensor((4,), Float32)")
    w("if n_it > Int32(0):")
    with w.block():
        w("dk_pipe.consumer_wait(dk_cons)")
    for ch in range(4):
        w("if n_it > Int32(0):")
        with w.block():
            w(f"cute.copy(tiled_ld_32, tDK_ld{ch}, rST_32)")
            w("if cutlass.const_expr(not allow_racy):")
            with w.block():
                w("cute.arch.fence_view_async_tmem_load()")
        w("else:")
        with w.block():
            w("rST_32.fill(Float32(0.0))")
        w("if kpos < seq_len:")
        with w.block():
            w("k_gidx = seq_base + kpos")
            w("for v in cutlass.range_constexpr(8):")
            with w.block():
                w("for j in cutlass.range_constexpr(4):")
                with w.block():
                    w("r_dk4[j] = st_flat[v * 4 + j] * Float32(SCALE)")
                w(f"col_off = Int32(128 + {ch * 32}) + Int32(v * 4)")
                w("g_dk_p = cute.make_ptr(Float32, dnorm_base + (Int64(k_gidx) * Int64(256) + Int64(col_off)) * Int64(4), cute.AddressSpace.gmem, assumed_align=16)")
                w("cute.autovec_copy(r_dk4, cute.make_tensor(g_dk_p, cute.make_layout((4,))))")
    w("if n_it > Int32(0):")
    with w.block():
        w("dk_pipe.consumer_release(dk_cons)")
        w("dk_cons.advance()")


def emit_tcgen05_windowed_pointer(
    w,
    prog,
    plan,
    params_str: str,
    args_str: str,
    *,
    allow_racy: bool = False,
) -> None:
    """Emit the 9-warp (288-thread) ``cta_group=1`` ``tcgen05`` tiled windowed pointer module body."""
    op = _resolve_op(prog, plan)
    mode, _bq, _bk, delta, _is_dyn = parse_tiled_op(op)
    bf16_pair = (delta == "bf16_pair")
    tc_spec = build_tcgen05_windowed_pointer_spec(prog, plan)
    tc_spec.verify(allow_racy=allow_racy, stage_cap=None)

    tmem_cols = tc_spec.tmem_cols
    threads = tc_spec.total_threads  # 288
    is_key = (mode == "key")

    _emit_device_helpers(w, mode=mode)
    w(f"TMEM_COLS = {tmem_cols}")
    w(f"TC_THREADS = {threads}")
    w("")

    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        if mode == "forward":
            w(
                f"def kernel({params_str}, "
                "mma_ss: cute.TiledMma, "
                "lay_a: cute.ComposedLayout, lay_bk: cute.ComposedLayout):"
            )
        else:
            w(
                f"def kernel({params_str}, "
                "mma_ss: cute.TiledMma, mma_ts: cute.TiledMma, "
                "lay_a: cute.ComposedLayout, lay_bk: cute.ComposedLayout, lay_bmn: cute.ComposedLayout):"
            )
        with w.block():
            w("tidx, _, _ = cute.arch.thread_idx()")
            w("owned, sequence, _ = cute.arch.block_idx()")
            w("warp_id = cute.arch.make_warp_uniform(cute.arch.warp_idx())")
            w("n_rows = cute.size(qk, mode=[0])")
            w("seq_base = sequence * seq_len")
            w("qk = cute.make_tensor(cute.make_ptr(BFloat16, qk.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((n_rows, 256), stride=(256, 1)))")
            w("ids = cute.make_tensor(cute.make_ptr(Int64, ids.iterator.toint(), cute.AddressSpace.gmem, assumed_align=8), cute.make_layout((n_rows,), stride=(1,)))")
            w("targets = cute.make_tensor(cute.make_ptr(Int64, targets.iterator.toint(), cute.AddressSpace.gmem, assumed_align=8), cute.make_layout((n_rows,), stride=(1,)))")
            w("segments = cute.make_tensor(cute.make_ptr(Int32, segments.iterator.toint(), cute.AddressSpace.gmem, assumed_align=4), cute.make_layout((n_rows,), stride=(1,)))")
            w("stats = cute.make_tensor(cute.make_ptr(Float32, stats.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((n_rows, 4), stride=(4, 1)))")
            if mode in ("forward", "query"):
                w("sink = cute.make_tensor(cute.make_ptr(Float32, sink.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((128,), stride=(1,)))")
            if mode != "forward":
                w("post = cute.make_tensor(cute.make_ptr(Float32, post.iterator.toint(), cute.AddressSpace.gmem, assumed_align=8), cute.make_layout((n_rows, 2), stride=(2, 1)))")
                w("dnorm = cute.make_tensor(cute.make_ptr(Float32, dnorm.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((n_rows, 256), stride=(256, 1)))")
            if mode == "query":
                w("part = cute.make_tensor(cute.make_ptr(Float32, part.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((n_rows, 128), stride=(128, 1)))")
            w("")

            # ---- SharedStorage
            w("@cute.struct")
            w("class SharedStorage:")
            with w.block():
                if mode == "forward":
                    w("k_bars: cute.struct.MemRange[Int64, KV_STAGES * 2]")
                    w("s_bars: cute.struct.MemRange[Int64, 2]")
                    w("tmem_buf: Int32")
                    w("sSink: cute.struct.Align[cute.struct.MemRange[Float32, 128], 16]")
                    w("sKi: cute.struct.Align[cute.struct.MemRange[Int64, 64], 16]")
                    w("sKs: cute.struct.Align[cute.struct.MemRange[Int32, 64], 16]")
                    w("sQ: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(lay_a.outer)], 128]")
                    w("sK: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(lay_bk.outer)], 128]")
                elif mode == "query":
                    w("k_bars: cute.struct.MemRange[Int64, KV_STAGES * 2]")
                    w("s_bars: cute.struct.MemRange[Int64, 2]")
                    w("ds_bars: cute.struct.MemRange[Int64, 2]")
                    w("dq_bars: cute.struct.MemRange[Int64, 2]")
                    w("tmem_buf: Int32")
                    w("sSink: cute.struct.Align[cute.struct.MemRange[Float32, 128], 16]")
                    w("sKi: cute.struct.Align[cute.struct.MemRange[Int64, 64], 16]")
                    w("sKs: cute.struct.Align[cute.struct.MemRange[Int32, 64], 16]")
                    w("sQ: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(lay_a.outer)], 128]")
                    w("sK: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(lay_bk.outer)], 128]")
                else:  # key
                    w("q_bars: cute.struct.MemRange[Int64, KV_STAGES * 2]")
                    w("s_bars: cute.struct.MemRange[Int64, 2]")
                    w("ds_bars: cute.struct.MemRange[Int64, 2]")
                    w("dk_bars: cute.struct.MemRange[Int64, 2]")
                    w("tmem_buf: Int32")
                    w("sQi: cute.struct.Align[cute.struct.MemRange[Int64, 64], 16]")
                    w("sQt: cute.struct.Align[cute.struct.MemRange[Int64, 64], 16]")
                    w("sQs: cute.struct.Align[cute.struct.MemRange[Int32, 64], 16]")
                    w("sColLse: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]")
                    w("sColMatch: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]")
                    w("sColU: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]")
                    w("sColV: cute.struct.Align[cute.struct.MemRange[Float32, 64], 16]")
                    w("sK: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(lay_a.outer)], 128]")
                    w("sQ: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(lay_bk.outer)], 128]")
            w("")
            w("smem = utils.SmemAllocator()")
            w("storage = smem.allocate(SharedStorage)")
            w("a_load_lay = cute.make_composed_layout(lay_a.inner, 0, cute.make_layout((128, (64, 2)), stride=(64, (1, 8192))))")
            w("b_load_lay = cute.make_composed_layout(lay_bk.inner, 0, cute.make_layout((64, (64, 2), KV_STAGES), stride=(64, (1, 4096), 8192)))")
            if mode == "forward":
                w("sSink = storage.sSink.get_tensor(cute.make_layout((128,)))")
                w("sKi = storage.sKi.get_tensor(cute.make_layout((64,)))")
                w("sKs = storage.sKs.get_tensor(cute.make_layout((64,)))")
                w("sQ = storage.sQ.get_tensor(lay_a.outer, swizzle=lay_a.inner)")
                w("sQ_load = storage.sQ.get_tensor(a_load_lay.outer, swizzle=a_load_lay.inner)")
                w("sK = storage.sK.get_tensor(lay_bk.outer, swizzle=lay_bk.inner)")
                w("sK_load = storage.sK.get_tensor(b_load_lay.outer, swizzle=b_load_lay.inner)")
            elif mode == "query":
                w("sSink = storage.sSink.get_tensor(cute.make_layout((128,)))")
                w("sKi = storage.sKi.get_tensor(cute.make_layout((64,)))")
                w("sKs = storage.sKs.get_tensor(cute.make_layout((64,)))")
                w("sQ = storage.sQ.get_tensor(lay_a.outer, swizzle=lay_a.inner)")
                w("sQ_load = storage.sQ.get_tensor(a_load_lay.outer, swizzle=a_load_lay.inner)")
                w("sK_k = storage.sK.get_tensor(lay_bk.outer, swizzle=lay_bk.inner)")
                w("sK_mn = storage.sK.get_tensor(lay_bmn.outer, swizzle=lay_bmn.inner)")
                w("sK_load = storage.sK.get_tensor(b_load_lay.outer, swizzle=b_load_lay.inner)")
            else:  # key
                w("sQi = storage.sQi.get_tensor(cute.make_layout((64,)))")
                w("sQt = storage.sQt.get_tensor(cute.make_layout((64,)))")
                w("sQs = storage.sQs.get_tensor(cute.make_layout((64,)))")
                w("sColLse = storage.sColLse.get_tensor(cute.make_layout((64,)))")
                w("sColMatch = storage.sColMatch.get_tensor(cute.make_layout((64,)))")
                w("sColU = storage.sColU.get_tensor(cute.make_layout((64,)))")
                w("sColV = storage.sColV.get_tensor(cute.make_layout((64,)))")
                w("sK = storage.sK.get_tensor(lay_a.outer, swizzle=lay_a.inner)")
                w("sK_load = storage.sK.get_tensor(a_load_lay.outer, swizzle=a_load_lay.inner)")
                w("sQ_k = storage.sQ.get_tensor(lay_bk.outer, swizzle=lay_bk.inner)")
                w("sQ_mn = storage.sQ.get_tensor(lay_bmn.outer, swizzle=lay_bmn.inner)")
                w("sQ_load = storage.sQ.get_tensor(b_load_lay.outer, swizzle=b_load_lay.inner)")
            w("")

            # ---- Pipelines
            w("cta_layout = cute.make_layout((1, 1, 1, 1))")

            def _emit_pipe(pname: str, bar_field: str, kind: str, stages_expr: str) -> None:
                if kind == "async_umma":
                    w(f"{pname} = pipeline.PipelineAsyncUmma.create(")
                    w(f"    barrier_storage=storage.{bar_field}.data_ptr(), num_stages={stages_expr},")
                    w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),")
                    w("    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),")
                    w("    cta_layout_vmnk=cta_layout, defer_sync=True,")
                    w(")")
                else:
                    w(f"{pname} = pipeline.PipelineUmmaAsync.create(")
                    w(f"    barrier_storage=storage.{bar_field}.data_ptr(), num_stages={stages_expr},")
                    w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),")
                    w("    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),")
                    w("    cta_layout_vmnk=cta_layout, defer_sync=True,")
                    w(")")

            if mode == "forward":
                _emit_pipe("k_pipe", "k_bars", "async_umma", "KV_STAGES")
                _emit_pipe("s_pipe", "s_bars", "umma_async", "1")
            elif mode == "query":
                _emit_pipe("k_pipe", "k_bars", "async_umma", "KV_STAGES")
                _emit_pipe("s_pipe", "s_bars", "umma_async", "1")
                _emit_pipe("ds_pipe", "ds_bars", "async_umma", "1")
                _emit_pipe("dq_pipe", "dq_bars", "umma_async", "1")
            else:
                _emit_pipe("q_pipe", "q_bars", "async_umma", "KV_STAGES")
                _emit_pipe("s_pipe", "s_bars", "umma_async", "1")
                _emit_pipe("ds_pipe", "ds_bars", "async_umma", "1")
                _emit_pipe("dk_pipe", "dk_bars", "umma_async", "1")

            w("cute.arch.mbarrier_init_fence()")
            w("atom_g2s = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), BFloat16, num_bits_per_copy=128)")
            w("")

            # ---- Loop bounds (uniform across all 9 warps)
            if is_key:
                w("key_position = owned * Int32(BM)")
                w("first = key_position // Int32(BN)")
                w("end = cute.ceil_div(cutlass.min(seq_len, key_position + Int32(BM) + window), BN)")
            else:
                w("query_position = owned * Int32(BM)")
                w("first = cutlass.max(Int32(0), query_position - window) // Int32(BN)")
                w("end = cute.ceil_div(cutlass.min(seq_len, query_position + Int32(BM)), BN)")
            w("n_it = cutlass.max(Int32(0), end - first)")
            w("")

            # ---- Prologue: preload CTA-resident owned tile (sQ or sK) with loader warps 5..8
            w("if warp_id >= 5:")
            with w.block():
                w("ltid = tidx - Int32(160)")
                if is_key:
                    w("_load_qk_cp(qk, sK_load, seq_base, key_position, 1, seq_len, ltid, atom_g2s, BM)")
                else:
                    w("_load_qk_cp(qk, sQ_load, seq_base, query_position, 0, seq_len, ltid, atom_g2s, BM)")
                w("cute.arch.cp_async_commit_group()")
                w("cute.arch.cp_async_wait_group(0)")
                w("if cutlass.const_expr(not allow_racy):")
                with w.block():
                    w("cute.arch.fence_proxy('async.shared', space='cta')")
            w("cute.arch.sync_threads()")
            w("")

            # ---- TMEM allocation & views
            w("tmem_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=TC_THREADS)")
            w("tmem = utils.TmemAllocator(storage.tmem_buf, barrier_for_retrieve=tmem_bar, allocator_warp_id=4, is_two_cta=False)")
            w("tmem.allocate(TMEM_COLS)")
            w("tmem.relinquish_alloc_permit()")
            w("tmem.wait_for_alloc()")
            w("tmem_ptr = tmem.retrieve_ptr(Float32)")
            w("")
            w("thr_ss = mma_ss.get_slice(0)")
            w("c_ss_shape = mma_ss.partition_shape_C((BM, BN))")
            w("c_ss_fake = mma_ss.make_fragment_C(c_ss_shape)")
            if mode == "forward":
                w("tStS = cute.make_tensor(tmem_ptr + 0, c_ss_fake.layout)")
            else:
                w("thr_ts = mma_ts.get_slice(0)")
                w("a_ts_shape = mma_ts.partition_shape_A((BM, BN))")
                w("a_ts_fake = mma_ts.make_fragment_A(a_ts_shape)")
                w("c_ts_shape = mma_ts.partition_shape_C((BM, BD))")
                w("c_ts_fake = mma_ts.make_fragment_C(c_ts_shape)")
                if mode == "query":
                    w("tStS = cute.make_tensor(tmem_ptr + 0, c_ss_fake.layout)")
                    w("tDHi = cute.make_tensor(cute.recast_ptr(tmem_ptr + 64, dtype=BFloat16), a_ts_fake.layout)")
                    if bf16_pair:
                        w("tDLo = cute.make_tensor(cute.recast_ptr(tmem_ptr + 96, dtype=BFloat16), a_ts_fake.layout)")
                    w("tDQ = cute.make_tensor(tmem_ptr + 128, c_ts_fake.layout)")
                else:
                    w("tST = cute.make_tensor(tmem_ptr + 0, c_ss_fake.layout)")
                    w("tDHi = cute.make_tensor(cute.recast_ptr(tmem_ptr + 64, dtype=BFloat16), a_ts_fake.layout)")
                    if bf16_pair:
                        w("tDLo = cute.make_tensor(cute.recast_ptr(tmem_ptr + 96, dtype=BFloat16), a_ts_fake.layout)")
                    w("tDK = cute.make_tensor(tmem_ptr + 128, c_ts_fake.layout)")
            w("")

            # ==================================================================
            # Role 2: Loader warps (warps 5..8, 128 threads)
            # ==================================================================
            w("if warp_id >= 5:")
            with w.block():
                w("ltid = tidx - Int32(160)")
                w("load_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=128)")
                src_pipe = "q_pipe" if is_key else "k_pipe"
                src_prod = "q_prod" if is_key else "k_prod"
                src_load = "sQ_load" if is_key else "sK_load"
                src_which = 0 if is_key else 1
                w(f"{src_prod} = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, KV_STAGES)")
                w("if n_it > Int32(0):")
                with w.block():
                    w("for step in range(0, n_it, 1, unroll=1):")
                    with w.block():
                        w("tile_pos = (first + step) * Int32(BN)")
                        w(f"{src_pipe}.producer_acquire({src_prod})")
                        w(f"st_idx = {src_prod}.index")
                        w(f"_load_qk_cp(qk, {src_load}[None, None, st_idx], seq_base, tile_pos, {src_which}, seq_len, ltid, atom_g2s, BN)")
                        w("cute.arch.cp_async_commit_group()")
                        w("cute.arch.cp_async_wait_group(0)")
                        w("load_bar.arrive_and_wait()")
                        w("if cutlass.const_expr(not allow_racy):")
                        with w.block():
                            w("cute.arch.fence_proxy('async.shared', space='cta')")
                        w(f"{src_pipe}.producer_commit({src_prod})")
                        w(f"{src_prod}.advance()")
                w(f"{src_pipe}.producer_tail({src_prod})")
            w("")

            # ==================================================================
            # Role 1: MMA warp (warp 4, 32 threads)
            # ==================================================================
            w("elif warp_id == 4:")
            with w.block():
                if mode == "forward":
                    w("rQ = thr_ss.make_fragment_A(sQ)")
                    w("rK = thr_ss.make_fragment_B(sK)")
                    w("k_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, KV_STAGES)")
                    w("s_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                    w("if n_it > Int32(0):")
                    with w.block():
                        w("for step in range(0, n_it, 1, unroll=1):")
                        with w.block():
                            w("k_pipe.consumer_wait(k_cons)")
                            w("k_st = k_cons.index")
                            w("s_pipe.producer_acquire(s_prod)")
                            w("mma_ss.set(tcgen05.Field.ACCUMULATE, False)")
                            w("for ki in cutlass.range_constexpr(cute.size(rQ, mode=[2])):")
                            with w.block():
                                w("cute.gemm(mma_ss, tStS, rQ[None, None, ki, 0], rK[None, None, ki, k_st], tStS)")
                                w("mma_ss.set(tcgen05.Field.ACCUMULATE, True)")
                            w("s_pipe.producer_commit(s_prod)")
                            w("s_prod.advance()")
                            w("k_pipe.consumer_release(k_cons)")
                            w("k_cons.advance()")
                    w("s_pipe.producer_tail(s_prod)")

                elif mode == "query":
                    w("rQ = thr_ss.make_fragment_A(sQ)")
                    w("rKk = thr_ss.make_fragment_B(sK_k)")
                    w("rKmn = thr_ts.make_fragment_B(sK_mn)")
                    w("k_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, KV_STAGES)")
                    w("s_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                    w("ds_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
                    w("dq_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                    w("if n_it > Int32(0):")
                    with w.block():
                        w("dq_pipe.producer_acquire(dq_prod)")
                        w("for step in range(0, n_it, 1, unroll=1):")
                        with w.block():
                            w("k_pipe.consumer_wait(k_cons)")
                            w("k_st = k_cons.index")
                            w("s_pipe.producer_acquire(s_prod)")
                            w("mma_ss.set(tcgen05.Field.ACCUMULATE, False)")
                            w("for ki in cutlass.range_constexpr(cute.size(rQ, mode=[2])):")
                            with w.block():
                                w("cute.gemm(mma_ss, tStS, rQ[None, None, ki, 0], rKk[None, None, ki, k_st], tStS)")
                                w("mma_ss.set(tcgen05.Field.ACCUMULATE, True)")
                            w("s_pipe.producer_commit(s_prod)")
                            w("s_prod.advance()")
                            w("ds_pipe.consumer_wait(ds_cons)")
                            w("mma_ts.set(tcgen05.Field.ACCUMULATE, step > Int32(0))")
                            w("for ki in cutlass.range_constexpr(cute.size(tDHi, mode=[2])):")
                            with w.block():
                                w("cute.gemm(mma_ts, tDQ, tDHi[None, None, ki], rKmn[None, None, ki, k_st], tDQ)")
                                w("mma_ts.set(tcgen05.Field.ACCUMULATE, True)")
                            if bf16_pair:
                                w("for ki in cutlass.range_constexpr(cute.size(tDLo, mode=[2])):")
                                with w.block():
                                    w("cute.gemm(mma_ts, tDQ, tDLo[None, None, ki], rKmn[None, None, ki, k_st], tDQ)")
                            w("ds_pipe.consumer_release(ds_cons)")
                            w("ds_cons.advance()")
                            w("k_pipe.consumer_release(k_cons)")
                            w("k_cons.advance()")
                        w("dq_pipe.producer_commit(dq_prod)")
                        w("dq_prod.advance()")
                    w("s_pipe.producer_tail(s_prod)")
                    w("dq_pipe.producer_tail(dq_prod)")

                else:  # key
                    w("rK = thr_ss.make_fragment_A(sK)")
                    w("rQk = thr_ss.make_fragment_B(sQ_k)")
                    w("rQmn = thr_ts.make_fragment_B(sQ_mn)")
                    w("q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, KV_STAGES)")
                    w("s_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                    w("ds_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
                    w("dk_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                    w("if n_it > Int32(0):")
                    with w.block():
                        w("dk_pipe.producer_acquire(dk_prod)")
                        w("for step in range(0, n_it, 1, unroll=1):")
                        with w.block():
                            w("q_pipe.consumer_wait(q_cons)")
                            w("q_st = q_cons.index")
                            w("s_pipe.producer_acquire(s_prod)")
                            w("mma_ss.set(tcgen05.Field.ACCUMULATE, False)")
                            w("for ki in cutlass.range_constexpr(cute.size(rK, mode=[2])):")
                            with w.block():
                                w("cute.gemm(mma_ss, tST, rK[None, None, ki, 0], rQk[None, None, ki, q_st], tST)")
                                w("mma_ss.set(tcgen05.Field.ACCUMULATE, True)")
                            w("s_pipe.producer_commit(s_prod)")
                            w("s_prod.advance()")
                            w("ds_pipe.consumer_wait(ds_cons)")
                            w("mma_ts.set(tcgen05.Field.ACCUMULATE, step > Int32(0))")
                            w("for ki in cutlass.range_constexpr(cute.size(tDHi, mode=[2])):")
                            with w.block():
                                w("cute.gemm(mma_ts, tDK, tDHi[None, None, ki], rQmn[None, None, ki, q_st], tDK)")
                                w("mma_ts.set(tcgen05.Field.ACCUMULATE, True)")
                            if bf16_pair:
                                w("for ki in cutlass.range_constexpr(cute.size(tDLo, mode=[2])):")
                                with w.block():
                                    w("cute.gemm(mma_ts, tDK, tDLo[None, None, ki], rQmn[None, None, ki, q_st], tDK)")
                            w("ds_pipe.consumer_release(ds_cons)")
                            w("ds_cons.advance()")
                            w("q_pipe.consumer_release(q_cons)")
                            w("q_cons.advance()")
                        w("dk_pipe.producer_commit(dk_prod)")
                        w("dk_prod.advance()")
                    w("s_pipe.producer_tail(s_prod)")
                    w("dk_pipe.producer_tail(dk_prod)")
            w("")

            # ==================================================================
            # Role 0: Epilogue warps (warps 0..3, 128 threads = 1 thread per row)
            # ==================================================================
            w("else:")
            with w.block():
                if mode == "forward":
                    _emit_epilogue_forward(w)
                elif mode == "query":
                    _emit_epilogue_query(w, bf16_pair=bf16_pair)
                else:
                    _emit_epilogue_key(w, bf16_pair=bf16_pair)
            w("")
            w("cute.arch.sync_threads()")
            w("tmem.free(tmem_ptr)")
        w("")

        # ---- Host launcher
        w("@cute.jit")
        w(f"def host({params_str}, stream: cuda.CUstream):")
        with w.block():
            w("mma_ss = bh.make_trivial_tiled_mma(")
            w("    BFloat16, BFloat16,")
            w("    cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,")
            w("    Float32, tcgen05.CtaGroup.ONE, (BM, BN),")
            w(")")
            w("lay_a = bh.make_smem_layout_a(mma_ss, (BM, BN, BD), BFloat16, 1)")
            w("lay_bk = bh.make_smem_layout_b(mma_ss, (BM, BN, BD), BFloat16, KV_STAGES)")
            if mode != "forward":
                w("mma_ts = bh.make_trivial_tiled_mma(")
                w("    BFloat16, BFloat16,")
                w("    cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.MN,")
                w("    Float32, tcgen05.CtaGroup.ONE, (BM, BD),")
                w("    a_source=tcgen05.OperandSource.TMEM,")
                w(")")
                w("lay_bmn = bh.make_smem_layout_b(mma_ts, (BM, BD, BN), BFloat16, KV_STAGES)")
            w("if seq_len > Int32(0):")
            with w.block():
                w("n_tiles = cute.ceil_div(seq_len, BM)")
                w("n_seqs = cute.size(qk, mode=[0]) // seq_len")
                w("if n_tiles > Int32(0) and n_seqs > Int32(0):")
                with w.block():
                    if mode == "forward":
                        w(f"kernel({args_str}, mma_ss, lay_a, lay_bk).launch(")
                    else:
                        w(f"kernel({args_str}, mma_ss, mma_ts, lay_a, lay_bk, lay_bmn).launch(")
                    w("    grid=[n_tiles, n_seqs, 1], block=[TC_THREADS, 1, 1], stream=stream,")
                    w(")")
        w("")
        w("return host")
    w("")
