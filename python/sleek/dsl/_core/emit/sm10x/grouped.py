# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Native SM100/SM103 ``tcgen05`` persistent MoE Grouped GEMM v2 emitter (Layer 5).

Supports all 7 device-offset grouped GEMM modes on Blackwell datacenter targets
(``sm_100f`` / ``sm_100a`` / ``sm_103a``) with zero host syncs and full CUDA Graph
capture compatibility:
  - BF16: ``var_m`` (plain & dual-output ``relu2``), ``var_m_nn`` (dgrad), ``var_k`` (wgrad)
  - MXFP8: ``var_m`` (plain & dual-output ``relu2``), ``var_k`` (wgrad)

Architecture v2 (9 warps = 288 threads, ``cta_group=1``, ``cluster=(1, 1, 1)``):
  - Warps 0..3 (128 thr): Epilogue (``Ld32x32bOp(Repetition.x32)``, early accumulator
    release, zero-bank-conflict ``sC[128, 64]`` stride-72 staging, 100% coalesced
    128-byte cache-line ``STG.128`` global stores with hoisted interior fast-path,
    0 cross-expert overwrite)
  - Warp  4    ( 32 thr): MMA & TMEM allocator (``TmemAllocator``, ``PipelineTmaUmma``
    consumer + optional ``PipelineAsyncUmma`` scale consumer, ``Cp4x32x128bOp`` S2T scale
    copies, ``cute.gemm``, ``PipelineUmmaAsync`` accumulator producer, and zero-overhead
    tail-row SMEM zeroing on ragged ``var_k`` K-tiles)
  - Warp  5    ( 32 thr): Hardware TMA Loader (``PipelineTmaUmma``: 2-D TMA with dynamic
    ``domain_offset`` for packed-token ``A`` / ``var_k`` ``A,B``, 3-D TMA ``[N, K, E]`` for
    expert weights ``B`` with hardware per-expert OOB zero-clamping, zero ``cp.async``)
  - Warps 6..7 ( 64 thr, MXFP8 only): Dedicated flat-2D E8M0 Scale Loader
    (``PipelineAsyncUmma`` with 1-step register prefetch and ``BlockScaledBasicChunk(32)``
    packing; overlaps completely with TMA + MMA)
  - Warp  8 (MXFP8) / Warps 6..8 (BF16): Padding warps
"""
from __future__ import annotations

from ...plan.family_plans import MAX_GROUPS
from ...ws.spec import tcgen05_sf_tmem_cols
from ...ws.tcgen05_grouped import (
    EPI_SC_BYTES,
    EPI_SC_STRIDE,
    _grouped_meta,
    _spec_prog_name,
    build_tcgen05_grouped_spec,
)
from ..families.grouped_gemm import emit_grouped_tile_decode, emit_grouped_tile_prefix


def _emit_tile_decode(w, *, mode: str, swizzle: int) -> None:
    """Emit persistent tile_id -> (expert, tile coords, k_tiles) decoding from SMEM sOff/sTileOff."""
    emit_grouped_tile_decode(w, mode=mode, swizzle=swizzle, emit_k_tiles=True)


def _emit_vark_tail_zero(w, *, mx8: bool, bN: int) -> None:
    """Zero cross-expert tail K-rows in ``sA_load`` and ``sB_load`` on the single ragged ``var_k`` K-tile."""
    w("st_z = ab_cons.index")
    w("rk = k_len - k0")
    w("while rk < cutlass.Int32(bK):")
    with w.block():
        if mx8:
            # 128 E4M3 = 8 x 16B vectors; 256 E4M3 = 16 x 16B vectors
            w("if lane < cutlass.Int32(8):")
            with w.block():
                w("s_az = cute.local_tile(sA_load[None, rk, st_z], (16,), (lane,))")
                w("cute.autovec_copy(z_vec, s_az)")
            if bN == 128:
                w("if lane < cutlass.Int32(8):")
                with w.block():
                    w("s_bz = cute.local_tile(sB_load[None, rk, st_z], (16,), (lane,))")
                    w("cute.autovec_copy(z_vec, s_bz)")
            else:
                w("if lane < cutlass.Int32(16):")
                with w.block():
                    w("bn0 = lane & cutlass.Int32(7)")
                    w("bn1 = lane >> cutlass.Int32(3)")
                    w("s_bz = cute.local_tile(sB_load[(None, bn1), rk, st_z], (16,), (bn0,))")
                    w("cute.autovec_copy(z_vec, s_bz)")
        else:
            # BF16: 128 BF16 = 16 x 8-BF16 (16B) vectors; 256 BF16 = 32 x 8-BF16 vectors
            w("if lane < cutlass.Int32(16):")
            with w.block():
                w("am0 = lane & cutlass.Int32(7)")
                w("am1 = lane >> cutlass.Int32(3)")
                w("s_az = cute.local_tile(sA_load[(None, am1), rk, st_z], (8,), (am0,))")
                w("cute.autovec_copy(z_vec, s_az)")
            if bN == 128:
                w("if lane < cutlass.Int32(16):")
                with w.block():
                    w("bn0 = lane & cutlass.Int32(7)")
                    w("bn1 = lane >> cutlass.Int32(3)")
                    w("s_bz = cute.local_tile(sB_load[(None, bn1), rk, st_z], (8,), (bn0,))")
                    w("cute.autovec_copy(z_vec, s_bz)")
            else:
                w("bn0 = lane & cutlass.Int32(7)")
                w("bn1 = lane >> cutlass.Int32(3)")
                w("s_bz = cute.local_tile(sB_load[(None, bn1), rk, st_z], (8,), (bn0,))")
                w("cute.autovec_copy(z_vec, s_bz)")
        w("rk = rk + cutlass.Int32(1)")
    w("cute.arch.sync_warp()")
    w("cute.arch.fence_proxy('async.shared', space='cta')")


def _emit_sf_loader(w, *, mode: str, bN: int, k_chunks: int = 1, pad_u8: int = 127, use_2cta: bool = False, use_clc: bool = False) -> None:
    """Emit dedicated 64-thread (warps 6..7) flat-2D scale loader for MXFP8 / MXFP4 / NVFP4."""
    pad_u32 = (pad_u8 << 24) | (pad_u8 << 16) | (pad_u8 << 8) | pad_u8
    sfa_u32_stride = 128 * k_chunks
    sfb_u32_stride = 128 * k_chunks * (bN // 128)
    sfa_u8_stride = 512 * k_chunks
    sfb_u8_stride = 512 * k_chunks * (bN // 128)
    w("stid = tidx - cutlass.Int32(192)")
    w("sf_woff0 = ((stid & cutlass.Int32(31)) << cutlass.Int32(2)) + (stid >> cutlass.Int32(5))")
    w("sf_woff1 = sf_woff0 + cutlass.Int32(2)")
    w("sf_off0 = sf_woff0 << cutlass.Int32(2)")
    w("sf_off1 = sf_woff1 << cutlass.Int32(2)")
    if k_chunks > 1:
        w(f"r_sf_a0 = cute.make_rmem_tensor(({k_chunks},), cutlass.Uint32)")
        w(f"r_sf_a1 = cute.make_rmem_tensor(({k_chunks},), cutlass.Uint32)")
        w(f"r_sf_b0 = cute.make_rmem_tensor(({k_chunks},), cutlass.Uint32)")
        w(f"r_sf_b1 = cute.make_rmem_tensor(({k_chunks},), cutlass.Uint32)")
        w(f"nr_sf_a0 = cute.make_rmem_tensor(({k_chunks},), cutlass.Uint32)")
        w(f"nr_sf_a1 = cute.make_rmem_tensor(({k_chunks},), cutlass.Uint32)")
        w(f"nr_sf_b0 = cute.make_rmem_tensor(({k_chunks},), cutlass.Uint32)")
        w(f"nr_sf_b1 = cute.make_rmem_tensor(({k_chunks},), cutlass.Uint32)")
        if bN == 256:
            w(f"r_sf_b2 = cute.make_rmem_tensor(({k_chunks},), cutlass.Uint32)")
            w(f"r_sf_b3 = cute.make_rmem_tensor(({k_chunks},), cutlass.Uint32)")
            w(f"nr_sf_b2 = cute.make_rmem_tensor(({k_chunks},), cutlass.Uint32)")
            w(f"nr_sf_b3 = cute.make_rmem_tensor(({k_chunks},), cutlass.Uint32)")
    w("sf_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, STAGES)")
    if use_clc:
        w("sf_rcons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)")
        w("ring.consumer_wait(sf_rcons)")
        w("tile_id = ring_s[0, sf_rcons.index]")
        w("t_valid = ring_s[1, sf_rcons.index]")
        w("while t_valid != cutlass.Int32(0):")
    else:
        w("tile_id = cluster_id" if use_2cta else "tile_id = bidx")
        w("while tile_id < total_tiles:")
    with w.block():
        _emit_tile_decode(w, mode=mode, swizzle=w._gg_swizzle)
        if mode == "var_m":
            w("if k_tiles > cutlass.Int32(0):")
            with w.block():
                if use_2cta:
                    w("a_row0 = row0 + cta_rank * cutlass.Int32(128)")
                else:
                    w("a_row0 = row0")
                w("b_row_base = e * N + col0")
                w("a_ok0 = (a_row0 + stid) < m_e")
                w("a_ok1 = (a_row0 + stid + cutlass.Int32(64)) < m_e")
                w("b_ok0 = (col0 + stid) < N")
                w("b_ok1 = (col0 + stid + cutlass.Int32(64)) < N")
                if bN == 256:
                    w("b_ok2 = (col0 + cutlass.Int32(128) + stid) < N")
                    w("b_ok3 = (col0 + cutlass.Int32(192) + stid) < N")
                if k_chunks == 1:
                    w("if ks_aligned4:")
                    with w.block():
                        w("a_r0 = (m_start + a_row0 + stid) * ks4")
                        w("a_r1 = (m_start + a_row0 + stid + cutlass.Int32(64)) * ks4")
                        w("b_r0 = (b_row_base + stid) * ks4")
                        w("b_r1 = (b_row_base + stid + cutlass.Int32(64)) * ks4")
                        if bN == 256:
                            w("b_r2 = (b_row_base + cutlass.Int32(128) + stid) * ks4")
                            w("b_r3 = (b_row_base + cutlass.Int32(192) + stid) * ks4")
                        # Prefetch k_idx = 0 into registers before first stage acquire
                        w(f"sa0 = cutlass.Uint32({pad_u32:#x})")
                        w("if a_ok0:")
                        with w.block():
                            w("sa0 = a_sf_u32[a_r0]")
                        w(f"sa1 = cutlass.Uint32({pad_u32:#x})")
                        w("if a_ok1:")
                        with w.block():
                            w("sa1 = a_sf_u32[a_r1]")
                        w(f"sb0 = cutlass.Uint32({pad_u32:#x})")
                        w("if b_ok0:")
                        with w.block():
                            w("sb0 = b_sf_u32[b_r0]")
                        w(f"sb1 = cutlass.Uint32({pad_u32:#x})")
                        w("if b_ok1:")
                        with w.block():
                            w("sb1 = b_sf_u32[b_r1]")
                        if bN == 256:
                            w(f"sb2 = cutlass.Uint32({pad_u32:#x})")
                            w("if b_ok2:")
                            with w.block():
                                w("sb2 = b_sf_u32[b_r2]")
                            w(f"sb3 = cutlass.Uint32({pad_u32:#x})")
                            w("if b_ok3:")
                            with w.block():
                                w("sb3 = b_sf_u32[b_r3]")
                        w("for k_idx in range(k_tiles):")
                        with w.block():
                            w("sf_pipe.producer_acquire(sf_prod)")
                            w("st = sf_prod.index")
                            w(f"nsa0 = cutlass.Uint32({pad_u32:#x})")
                            w(f"nsa1 = cutlass.Uint32({pad_u32:#x})")
                            w(f"nsb0 = cutlass.Uint32({pad_u32:#x})")
                            w(f"nsb1 = cutlass.Uint32({pad_u32:#x})")
                            if bN == 256:
                                w(f"nsb2 = cutlass.Uint32({pad_u32:#x})")
                                w(f"nsb3 = cutlass.Uint32({pad_u32:#x})")
                            w("nk = k_idx + cutlass.Int32(1)")
                            w("if nk < k_tiles:")
                            with w.block():
                                w("if a_ok0:")
                                with w.block():
                                    w("nsa0 = a_sf_u32[a_r0 + nk]")
                                w("if a_ok1:")
                                with w.block():
                                    w("nsa1 = a_sf_u32[a_r1 + nk]")
                                w("if b_ok0:")
                                with w.block():
                                    w("nsb0 = b_sf_u32[b_r0 + nk]")
                                w("if b_ok1:")
                                with w.block():
                                    w("nsb1 = b_sf_u32[b_r1 + nk]")
                                if bN == 256:
                                    w("if b_ok2:")
                                    with w.block():
                                        w("nsb2 = b_sf_u32[b_r2 + nk]")
                                    w("if b_ok3:")
                                    with w.block():
                                        w("nsb3 = b_sf_u32[b_r3 + nk]")
                            w("sfa_st = st * cutlass.Int32(128)")
                            w("sSFA_u32[sfa_st + sf_woff0] = sa0")
                            w("sSFA_u32[sfa_st + sf_woff1] = sa1")
                            w(f"sfb_st = st * cutlass.Int32({sfb_u32_stride})")
                            w("sSFB_u32[sfb_st + sf_woff0] = sb0")
                            w("sSFB_u32[sfb_st + sf_woff1] = sb1")
                            if bN == 256:
                                w("sSFB_u32[sfb_st + cutlass.Int32(128) + sf_woff0] = sb2")
                                w("sSFB_u32[sfb_st + cutlass.Int32(128) + sf_woff1] = sb3")
                            w("cute.arch.fence_proxy('async.shared', space='cta')")
                            w("sf_pipe.producer_commit(sf_prod)")
                            w("sf_prod.advance()")
                            w("sa0 = nsa0")
                            w("sa1 = nsa1")
                            w("sb0 = nsb0")
                            w("sb1 = nsb1")
                            if bN == 256:
                                w("sb2 = nsb2")
                                w("sb3 = nsb3")
                else:
                    # Vectorized 128-bit (NVFP4, k_chunks=4 -> LDG.E.128) / 64-bit (MXFP4, k_chunks=2 -> LDG.E.64)
                    # software-pipelined scale loader using explicit assumed_align={vec_bytes} pointers.
                    vec_bytes = 4 * k_chunks
                    row_specs = [("a0", "a_ok0", "a_addr0"), ("a1", "a_ok1", "a_addr1"),
                                 ("b0", "b_ok0", "b_addr0"), ("b1", "b_ok1", "b_addr1")]
                    if bN == 256:
                        row_specs += [("b2", "b_ok2", "b_addr2"), ("b3", "b_ok3", "b_addr3")]

                    w("if ks_aligned_v:")
                    with w.block():
                        w("ks_i64 = cutlass.Int64(ks)")
                        w("a_addr0 = a_sf_base + cutlass.Int64(m_start + a_row0 + stid) * ks_i64")
                        w("a_addr1 = a_sf_base + cutlass.Int64(m_start + a_row0 + stid + cutlass.Int32(64)) * ks_i64")
                        w("b_addr0 = b_sf_base + cutlass.Int64(b_row_base + stid) * ks_i64")
                        w("b_addr1 = b_sf_base + cutlass.Int64(b_row_base + stid + cutlass.Int32(64)) * ks_i64")
                        if bN == 256:
                            w("b_addr2 = b_sf_base + cutlass.Int64(b_row_base + cutlass.Int32(128) + stid) * ks_i64")
                            w("b_addr3 = b_sf_base + cutlass.Int64(b_row_base + cutlass.Int32(192) + stid) * ks_i64")
                        # Prefetch k_idx = 0 via aligned vector LDG.E.128 / LDG.E.64
                        for tag, ok_v, addr_v in row_specs:
                            w(f"r_sf_{tag}.fill(cutlass.Uint32({pad_u32:#x}))")
                            w(f"if {ok_v}:")
                            with w.block():
                                w(f"g_p_{tag} = cute.make_ptr(cutlass.Uint32, {addr_v}, cute.AddressSpace.gmem, assumed_align={vec_bytes})")
                                w(f"g_v_{tag} = cute.make_tensor(g_p_{tag}, cute.make_layout(({k_chunks},)))")
                                w(f"cute.autovec_copy(g_v_{tag}, r_sf_{tag})")
                        w("for k_idx in range(k_tiles):")
                        with w.block():
                            w("sf_pipe.producer_acquire(sf_prod)")
                            w("st = sf_prod.index")
                            # Prefetch next K-tile while storing current tile to SMEM
                            for tag, _, _ in row_specs:
                                w(f"nr_sf_{tag}.fill(cutlass.Uint32({pad_u32:#x}))")
                            w("nk = k_idx + cutlass.Int32(1)")
                            w("if nk < k_tiles:")
                            with w.block():
                                w(f"nk_b = cutlass.Int64(nk) * cutlass.Int64({vec_bytes})")
                                for tag, ok_v, addr_v in row_specs:
                                    w(f"if {ok_v}:")
                                    with w.block():
                                        w(f"ng_p_{tag} = cute.make_ptr(cutlass.Uint32, {addr_v} + nk_b, cute.AddressSpace.gmem, assumed_align={vec_bytes})")
                                        w(f"ng_v_{tag} = cute.make_tensor(ng_p_{tag}, cute.make_layout(({k_chunks},)))")
                                        w(f"cute.autovec_copy(ng_v_{tag}, nr_sf_{tag})")
                            w(f"sfa_st = st * cutlass.Int32({sfa_u32_stride})")
                            w(f"sfb_st = st * cutlass.Int32({sfb_u32_stride})")
                            for kc in range(k_chunks):
                                off_kc = kc * 128
                                w(f"sSFA_u32[sfa_st + cutlass.Int32({off_kc}) + sf_woff0] = r_sf_a0[{kc}]")
                                w(f"sSFA_u32[sfa_st + cutlass.Int32({off_kc}) + sf_woff1] = r_sf_a1[{kc}]")
                                w(f"sSFB_u32[sfb_st + cutlass.Int32({off_kc}) + sf_woff0] = r_sf_b0[{kc}]")
                                w(f"sSFB_u32[sfb_st + cutlass.Int32({off_kc}) + sf_woff1] = r_sf_b1[{kc}]")
                                if bN == 256:
                                    b2_base = 128 * k_chunks
                                    w(f"sSFB_u32[sfb_st + cutlass.Int32({b2_base + off_kc}) + sf_woff0] = r_sf_b2[{kc}]")
                                    w(f"sSFB_u32[sfb_st + cutlass.Int32({b2_base + off_kc}) + sf_woff1] = r_sf_b3[{kc}]")
                            w("cute.arch.fence_proxy('async.shared', space='cta')")
                            w("sf_pipe.producer_commit(sf_prod)")
                            w("sf_prod.advance()")
                            for tag, _, _ in row_specs:
                                w(f"for kc_s in cutlass.range_constexpr({k_chunks}):")
                                with w.block():
                                    w(f"r_sf_{tag}[kc_s] = nr_sf_{tag}[kc_s]")
                    w("elif ks_aligned4:")
                    with w.block():
                        w("a_r0 = (m_start + a_row0 + stid) * ks4")
                        w("a_r1 = (m_start + a_row0 + stid + cutlass.Int32(64)) * ks4")
                        w("b_r0 = (b_row_base + stid) * ks4")
                        w("b_r1 = (b_row_base + stid + cutlass.Int32(64)) * ks4")
                        if bN == 256:
                            w("b_r2 = (b_row_base + cutlass.Int32(128) + stid) * ks4")
                            w("b_r3 = (b_row_base + cutlass.Int32(192) + stid) * ks4")
                        w("for k_idx in range(k_tiles):")
                        with w.block():
                            w("sf_pipe.producer_acquire(sf_prod)")
                            w("st = sf_prod.index")
                            w(f"sfa_st = st * cutlass.Int32({sfa_u32_stride})")
                            w(f"sfb_st = st * cutlass.Int32({sfb_u32_stride})")
                            w(f"kc_base = k_idx * cutlass.Int32({k_chunks})")
                            w(f"for kc in cutlass.range_constexpr({k_chunks}):")
                            with w.block():
                                w("kci = kc_base + cutlass.Int32(kc)")
                                w("kc_ok = kci < ks4")
                                w("kc_off = cutlass.Int32(kc * 128)")
                                w(f"sa0 = cutlass.Uint32({pad_u32:#x})")
                                w("if a_ok0 & kc_ok:")
                                with w.block():
                                    w("sa0 = a_sf_u32[a_r0 + kci]")
                                w(f"sa1 = cutlass.Uint32({pad_u32:#x})")
                                w("if a_ok1 & kc_ok:")
                                with w.block():
                                    w("sa1 = a_sf_u32[a_r1 + kci]")
                                w(f"sb0 = cutlass.Uint32({pad_u32:#x})")
                                w("if b_ok0 & kc_ok:")
                                with w.block():
                                    w("sb0 = b_sf_u32[b_r0 + kci]")
                                w(f"sb1 = cutlass.Uint32({pad_u32:#x})")
                                w("if b_ok1 & kc_ok:")
                                with w.block():
                                    w("sb1 = b_sf_u32[b_r1 + kci]")
                                w("sSFA_u32[sfa_st + kc_off + sf_woff0] = sa0")
                                w("sSFA_u32[sfa_st + kc_off + sf_woff1] = sa1")
                                w("sSFB_u32[sfb_st + kc_off + sf_woff0] = sb0")
                                w("sSFB_u32[sfb_st + kc_off + sf_woff1] = sb1")
                                if bN == 256:
                                    w(f"sb2 = cutlass.Uint32({pad_u32:#x})")
                                    w("if b_ok2 & kc_ok:")
                                    with w.block():
                                        w("sb2 = b_sf_u32[b_r2 + kci]")
                                    w(f"sb3 = cutlass.Uint32({pad_u32:#x})")
                                    w("if b_ok3 & kc_ok:")
                                    with w.block():
                                        w("sb3 = b_sf_u32[b_r3 + kci]")
                                    w(f"sSFB_u32[sfb_st + cutlass.Int32({128 * k_chunks}) + kc_off + sf_woff0] = sb2")
                                    w(f"sSFB_u32[sfb_st + cutlass.Int32({128 * k_chunks}) + kc_off + sf_woff1] = sb3")
                            w("cute.arch.fence_proxy('async.shared', space='cta')")
                            w("sf_pipe.producer_commit(sf_prod)")
                            w("sf_prod.advance()")
                w("else:")
                with w.block():
                    w("for k_idx in range(k_tiles):")
                    with w.block():
                        w("sf_pipe.producer_acquire(sf_prod)")
                        w("st = sf_prod.index")
                        w(f"kb_tile = k_idx * cutlass.Int32({4 * k_chunks})")
                        w(f"sfa_b0 = st * cutlass.Int32({sfa_u8_stride}) + sf_off0")
                        w(f"sfa_b1 = st * cutlass.Int32({sfa_u8_stride}) + sf_off1")
                        w(f"sfb_b0 = st * cutlass.Int32({sfb_u8_stride}) + sf_off0")
                        w(f"sfb_b1 = st * cutlass.Int32({sfb_u8_stride}) + sf_off1")
                        w(f"for kc in cutlass.range_constexpr({k_chunks}):")
                        with w.block():
                            w("kb0 = kb_tile + cutlass.Int32(kc * 4)")
                            w("kc_b = cutlass.Int32(kc * 512)")
                            w("for kb in cutlass.range_constexpr(4):")
                            with w.block():
                                w("k_ok = (kb0 + cutlass.Int32(kb)) < ks")
                                w(f"v0 = cutlass.Uint8({pad_u8})")
                                w("if a_ok0 & k_ok:")
                                with w.block():
                                    w("v0 = a_sf[m_start + a_row0 + stid, kb0 + cutlass.Int32(kb)]")
                                w("sSFA_u8[sfa_b0 + kc_b + cutlass.Int32(kb)] = v0")
                                w(f"v1 = cutlass.Uint8({pad_u8})")
                                w("if a_ok1 & k_ok:")
                                with w.block():
                                    w("v1 = a_sf[m_start + a_row0 + stid + cutlass.Int32(64), kb0 + cutlass.Int32(kb)]")
                                w("sSFA_u8[sfa_b1 + kc_b + cutlass.Int32(kb)] = v1")
                                w(f"u0 = cutlass.Uint8({pad_u8})")
                                w("if b_ok0 & k_ok:")
                                with w.block():
                                    w("u0 = b_sf[b_row_base + stid, kb0 + cutlass.Int32(kb)]")
                                w("sSFB_u8[sfb_b0 + kc_b + cutlass.Int32(kb)] = u0")
                                w(f"u1 = cutlass.Uint8({pad_u8})")
                                w("if b_ok1 & k_ok:")
                                with w.block():
                                    w("u1 = b_sf[b_row_base + stid + cutlass.Int32(64), kb0 + cutlass.Int32(kb)]")
                                w("sSFB_u8[sfb_b1 + kc_b + cutlass.Int32(kb)] = u1")
                                if bN == 256:
                                    w(f"u2 = cutlass.Uint8({pad_u8})")
                                    w("if b_ok2 & k_ok:")
                                    with w.block():
                                        w("u2 = b_sf[b_row_base + cutlass.Int32(128) + stid, kb0 + cutlass.Int32(kb)]")
                                    w(f"sSFB_u8[sfb_b0 + cutlass.Int32({512 * k_chunks}) + kc_b + cutlass.Int32(kb)] = u2")
                                    w(f"u3 = cutlass.Uint8({pad_u8})")
                                    w("if b_ok3 & k_ok:")
                                    with w.block():
                                        w("u3 = b_sf[b_row_base + cutlass.Int32(192) + stid, kb0 + cutlass.Int32(kb)]")
                                    w(f"sSFB_u8[sfb_b1 + cutlass.Int32({512 * k_chunks}) + kc_b + cutlass.Int32(kb)] = u3")
                        w("cute.arch.fence_proxy('async.shared', space='cta')")
                        w("sf_pipe.producer_commit(sf_prod)")
                        w("sf_prod.advance()")
        else:
            # var_k scales: a_sf[RS, M], b_sf[RS, N]; offsets[e] % 32 == 0 (coalesced along M and N!)
            w("if k_tiles > cutlass.Int32(0):")
            with w.block():
                w("a_ok0 = (m0 + stid) < M")
                w("a_ok1 = (m0 + stid + cutlass.Int32(64)) < M")
                w("b_ok0 = (n0 + stid) < N")
                w("b_ok1 = (n0 + stid + cutlass.Int32(64)) < N")
                if bN == 256:
                    w("b_ok2 = (n0 + cutlass.Int32(128) + stid) < N")
                    w("b_ok3 = (n0 + cutlass.Int32(192) + stid) < N")
                w("kb_end = (k_start + k_len + cutlass.Int32(31)) >> cutlass.Int32(5)")
                w("for k_idx in range(k_tiles):")
                with w.block():
                    w("sf_pipe.producer_acquire(sf_prod)")
                    w("st = sf_prod.index")
                    w("kb_start = (k_start + k_idx * cutlass.Int32(128)) >> cutlass.Int32(5)")
                    w("sfa_b0 = st * cutlass.Int32(512) + sf_off0")
                    w("sfa_b1 = st * cutlass.Int32(512) + sf_off1")
                    w(f"sfb_b0 = st * cutlass.Int32({sfb_u8_stride}) + sf_off0")
                    w(f"sfb_b1 = st * cutlass.Int32({sfb_u8_stride}) + sf_off1")
                    w("for kb in cutlass.range_constexpr(4):")
                    with w.block():
                        w("k_ok = (kb_start + cutlass.Int32(kb)) < kb_end")
                        w("v0 = cutlass.Uint8(127)")
                        w("if a_ok0 & k_ok:")
                        with w.block():
                            w("v0 = a_sf[kb_start + cutlass.Int32(kb), m0 + stid]")
                        w("sSFA_u8[sfa_b0 + cutlass.Int32(kb)] = v0")
                        w("v1 = cutlass.Uint8(127)")
                        w("if a_ok1 & k_ok:")
                        with w.block():
                            w("v1 = a_sf[kb_start + cutlass.Int32(kb), m0 + stid + cutlass.Int32(64)]")
                        w("sSFA_u8[sfa_b1 + cutlass.Int32(kb)] = v1")
                        w("u0 = cutlass.Uint8(127)")
                        w("if b_ok0 & k_ok:")
                        with w.block():
                            w("u0 = b_sf[kb_start + cutlass.Int32(kb), n0 + stid]")
                        w("sSFB_u8[sfb_b0 + cutlass.Int32(kb)] = u0")
                        w("u1 = cutlass.Uint8(127)")
                        w("if b_ok1 & k_ok:")
                        with w.block():
                            w("u1 = b_sf[kb_start + cutlass.Int32(kb), n0 + stid + cutlass.Int32(64)]")
                        w("sSFB_u8[sfb_b1 + cutlass.Int32(kb)] = u1")
                        if bN == 256:
                            w("u2 = cutlass.Uint8(127)")
                            w("if b_ok2 & k_ok:")
                            with w.block():
                                w("u2 = b_sf[kb_start + cutlass.Int32(kb), n0 + cutlass.Int32(128) + stid]")
                            w("sSFB_u8[sfb_b0 + cutlass.Int32(512) + cutlass.Int32(kb)] = u2")
                            w("u3 = cutlass.Uint8(127)")
                            w("if b_ok3 & k_ok:")
                            with w.block():
                                w("u3 = b_sf[kb_start + cutlass.Int32(kb), n0 + cutlass.Int32(192) + stid]")
                            w("sSFB_u8[sfb_b1 + cutlass.Int32(512) + cutlass.Int32(kb)] = u3")
                    w("cute.arch.fence_proxy('async.shared', space='cta')")
                    w("sf_pipe.producer_commit(sf_prod)")
                    w("sf_prod.advance()")
        if use_clc:
            w("ring.consumer_release(sf_rcons)")
            w("sf_rcons.advance()")
            w("ring.consumer_wait(sf_rcons)")
            w("tile_id = ring_s[0, sf_rcons.index]")
            w("t_valid = ring_s[1, sf_rcons.index]")
        else:
            w("tile_id = tile_id + num_clusters" if use_2cta else "tile_id = tile_id + gdim")
    if use_clc:
        w("ring.consumer_release(sf_rcons)")
    w("sf_pipe.producer_tail(sf_prod)")


def _emit_epilogue_store_row(w, *, act: str | None, has_pre: bool, y_name: str) -> None:
    """Emit coalesced 128-bit load from sC[rr, c_vec*8..+7] and 128-bit aligned global store to y (and pre)."""
    w("s_ev = cute.local_tile(sC[rr, None], (8,), (c_vec,))")
    w("cute.autovec_copy(s_ev, r_ep)")
    w("g_off = (cutlass.Int64(out_row_base + rr) * cutlass.Int64(N) + cutlass.Int64(cc)) * cutlass.Int64(2)")
    if act == "relu2":
        if has_pre:
            w("g_pp = cute.make_ptr(cutlass.BFloat16, pre_base + g_off, cute.AddressSpace.gmem, assumed_align=16)")
            w("g_pv = cute.make_tensor(g_pp, cute.make_layout((8,)))")
            w("cute.autovec_copy(r_ep, g_pv)")
        w("for j in cutlass.range_constexpr(8):")
        with w.block():
            w("vf = cutlass.Float32(r_ep[j])")
            w("vr = cutlass.select_(vf > cutlass.Float32(0.0), vf, cutlass.Float32(0.0))")
            w("r_act[j] = (vr * vr).to(cutlass.BFloat16)")
        w("g_yp = cute.make_ptr(cutlass.BFloat16, y_base + g_off, cute.AddressSpace.gmem, assumed_align=16)")
        w("g_yv = cute.make_tensor(g_yp, cute.make_layout((8,)))")
        w("cute.autovec_copy(r_act, g_yv)")
    else:
        w("g_yp = cute.make_ptr(cutlass.BFloat16, y_base + g_off, cute.AddressSpace.gmem, assumed_align=16)")
        w("g_yv = cute.make_tensor(g_yp, cute.make_layout((8,)))")
        w("cute.autovec_copy(r_ep, g_yv)")


def emit_tcgen05_grouped_gemm(w, prog, plan, tensors, scalars) -> None:
    """Emit the 9-warp (288-thread) ``cta_group=1`` or ``cta_group=2`` ``tcgen05`` TMA persistent grouped GEMM body."""
    spec = build_tcgen05_grouped_spec(prog, plan)
    spec.verify(stage_cap=None)

    mode, act, prec, has_pre, y_name = _grouped_meta(prog)
    is_bs = prec in ("mxfp8", "mxfp4", "nvfp4")
    is_fp4 = prec in ("mxfp4", "nvfp4")
    sf_vec = 16 if prec == "nvfp4" else 32
    sf_pad_u8 = 0x38 if prec == "nvfp4" else 0x7F
    bM, bN, bK = tuple(int(x) for x in plan["grouped_gemm.tile_mnk"])
    cta_group = int(plan.get("grouped_gemm.cta_group", 1))
    use_2cta = cta_group == 2
    cta_bM = bM // cta_group
    k_chunks = (bK // sf_vec) // 4 if is_bs else 0
    stages = int(plan["grouped_gemm.stages"])
    acc_stages = int(plan["grouped_gemm.acc_stages"])
    tmem_cols = int(plan["grouped_gemm.tmem_cols"])
    swizzle = int(plan["grouped_gemm.swizzle"])
    use_pdl = spec.pdl_enabled
    use_clc = spec.use_clc
    use_online_tma = bool(plan.get("grouped_gemm.online_tma_desc", False))
    max_ctas = plan["grouped_gemm.max_ctas"]
    threads = spec.total_threads  # 288 default; 192 (BF16) or 256 (BS) zero-padding opt-in
    clc_cons_threads = 256 if is_bs else 192
    w._gg_swizzle = swizzle

    elem_t = (
        "cutlass.Float4E2M1FN" if is_fp4
        else ("cutlass.Float8E4M3FN" if prec == "mxfp8" else "cutlass.BFloat16")
    )
    sf_elem_t = "cutlass.Float8E4M3FN" if prec == "nvfp4" else "cutlass.Float8E8M0FNU"
    a_mn = (mode == "var_k")
    b_mn = mode in ("var_m_nn", "var_k")
    a_major_expr = "cute.nvgpu.OperandMajorMode.MN" if a_mn else "cute.nvgpu.OperandMajorMode.K"
    b_major_expr = "cute.nvgpu.OperandMajorMode.MN" if b_mn else "cute.nvgpu.OperandMajorMode.K"
    n_chunks64 = bN // 64
    last_sn = (bN // 32) - 1

    params_str = ", ".join(
        [f"{t.name}: cute.Tensor" for t in tensors]
        + [f"{s.name}: cutlass.{s.dtype.cutlass}" for s in scalars]
    )

    w("import cutlass.pipeline as pipeline")
    w("import cutlass.utils as utils")
    w("import cutlass.utils.blackwell_helpers as bh")
    if is_bs:
        w("import cutlass.utils.blockscaled_layout as bsl")
    w("from cutlass.cute.nvgpu import cpasync, tcgen05")
    if use_clc:
        w("from sleek.dsl._device.tile_scheduler import TileGrid, TileScheduler")
    w("")
    w(f"bM, bN, bK = {bM}, {bN}, {bK}")
    w(f"STAGES = {stages}")
    w(f"ACC_STAGES = {acc_stages}")
    w(f"TMEM_COLS = {tmem_cols}")
    w(f"SWIZZLE = {swizzle}")
    w(f"MAX_GROUPS = {MAX_GROUPS}")
    w("MAX_ACTIVE_CLUSTERS = cutlass.Int32(0)")
    if is_bs:
        w(f"SF_VEC = {sf_vec}")
        w(f"SFA_TMEM_OFFSET = {spec.tmem_offset('tSFA')}")
        w(f"SFB_TMEM_OFFSET = {spec.tmem_offset('tSFB')}")
    w("")
    w("def make_kernel(allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        sig = "tma_atom_a: cute.CopyAtom, mA_tma: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_tma: cute.Tensor"
        if is_bs:
            sig += ", a_sf: cute.Tensor, b_sf: cute.Tensor"
        sig += ", offsets: cute.Tensor"
        if has_pre:
            sig += ", pre: cute.Tensor"
        sig += f", {y_name}: cute.Tensor"
        if mode in ("var_m", "var_m_nn"):
            sig += ", K: cutlass.Int32, N: cutlass.Int32"
        else:
            sig += ", M: cutlass.Int32, N: cutlass.Int32"
        sig += ", tiled_mma: cute.TiledMma, a_smem_layout: cute.ComposedLayout, b_smem_layout: cute.ComposedLayout"
        if is_bs:
            sig += ", sfa_smem_layout: cute.Layout, sfb_smem_layout: cute.Layout"
        if use_2cta:
            sig += ", cta_layout_vmnk: cute.Layout"
            if is_bs:
                sig += ", tiled_mma_sfb: cute.TiledMma"
        sig += ", tx_bytes: cutlass.Constexpr"
        if use_clc:
            sig += ", tile_sched_params: TileGrid"
        if use_online_tma:
            sig += ", a_gmem: cute.Tensor, tma_desc_ws: cute.Tensor"
        w(f"def k_grouped({sig}):")
        with w.block():
            w("tidx, _, _ = cute.arch.thread_idx()")
            w("bidx, _, _ = cute.arch.block_idx()")
            w("gdim, _, _ = cute.arch.grid_dim()")
            w("warp_id = cute.arch.make_warp_uniform(cute.arch.warp_idx())")
            if use_2cta:
                w("cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())")
                w("is_leader = cta_rank == cutlass.Int32(0)")
                w("cluster_id = bidx >> cutlass.Int32(1)")
                w("num_clusters = gdim >> cutlass.Int32(1)")
            if use_pdl:
                w("cute.arch.griddepcontrol_wait()")
            w("if warp_id == cutlass.Int32(5):")
            with w.block():
                w("cpasync.prefetch_descriptor(tma_atom_a)")
                w("cpasync.prefetch_descriptor(tma_atom_b)")
            w("E = cute.size(offsets, mode=[0]) - cutlass.Int32(1)")
            if mode in ("var_m", "var_m_nn"):
                w("n_tiles = (N + cutlass.Int32(bN - 1)) // cutlass.Int32(bN)")
                if is_bs:
                    w("ks = cute.size(a_sf, mode=[1])")
                    w("ks4 = ks >> cutlass.Int32(2)")
                    w("ks_aligned4 = (ks & cutlass.Int32(3)) == cutlass.Int32(0)")
                    w("a_sf_u32 = cute.make_tensor(cute.recast_ptr(a_sf.iterator, dtype=cutlass.Uint32), "
                      "cute.make_layout((cute.size(a_sf, mode=[0]) * ks4,)))")
                    w("b_sf_u32 = cute.make_tensor(cute.recast_ptr(b_sf.iterator, dtype=cutlass.Uint32), "
                      "cute.make_layout((cute.size(b_sf, mode=[0]) * ks4,)))")
                    if k_chunks > 1:
                        vec_mask = 4 * k_chunks - 1
                        w("a_sf_base = a_sf.iterator.toint()")
                        w("b_sf_base = b_sf.iterator.toint()")
                        w(f"ks_aligned_v = ((ks & cutlass.Int32({vec_mask})) == cutlass.Int32(0)) & "
                          f"((a_sf_base & cutlass.Int64({vec_mask})) == cutlass.Int64(0)) & "
                          f"((b_sf_base & cutlass.Int64({vec_mask})) == cutlass.Int64(0))")
            else:
                w("m_tiles = (M + cutlass.Int32(bM - 1)) // cutlass.Int32(bM)")
                w("n_tiles = (N + cutlass.Int32(bN - 1)) // cutlass.Int32(bN)")
                w("mn_tiles = m_tiles * n_tiles")
            w("")
            w("@cute.struct")
            w("class SharedStorage:")
            with w.block():
                w("ab_bars: cute.struct.MemRange[cutlass.Int64, STAGES * 2]")
                if is_bs:
                    w("sf_bars: cute.struct.MemRange[cutlass.Int64, STAGES * 2]")
                w("acc_bars: cute.struct.MemRange[cutlass.Int64, ACC_STAGES * 2]")
                w("tmem_buf: cutlass.Int32")
                if use_2cta:
                    w("tmem_dealloc_mbar: cute.struct.MemRange[cutlass.Int64, 1]")
                if use_clc:
                    w("clc_bar: cute.struct.MemRange[cutlass.Int64, 1]")
                    w("ring_bars: cute.struct.MemRange[cutlass.Int64, 4]")
                    w("clc_resp: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]")
                    w("ring_data: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]")
                if use_online_tma:
                    w("sTmaDescA: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 16], 128]")
                w(f"sA: cute.struct.Align[cute.struct.MemRange[{elem_t}, cute.cosize(a_smem_layout.outer)], 128]")
                w(f"sB: cute.struct.Align[cute.struct.MemRange[{elem_t}, cute.cosize(b_smem_layout.outer)], 128]")
                if is_bs:
                    w(f"sSFA: cute.struct.Align[cute.struct.MemRange[{sf_elem_t}, cute.cosize(sfa_smem_layout)], 128]")
                    w(f"sSFB: cute.struct.Align[cute.struct.MemRange[{sf_elem_t}, cute.cosize(sfb_smem_layout)], 128]")
                w(f"sC: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, {128 * EPI_SC_STRIDE}], 128]")
            w("")
            w("smem = utils.SmemAllocator()")
            w("storage = smem.allocate(SharedStorage)")
            w("sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)")
            w("sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)")
            w(f"sC = storage.sC.get_tensor(cute.make_layout((128, 64), stride=({EPI_SC_STRIDE}, 1)))")
            if mode == "var_k":
                # Direct SMEM views for zero-overhead tail K-row zeroing in MMA warp
                if is_bs:
                    w("a_load_layout = cute.make_composed_layout(a_smem_layout.inner, 0, cute.make_layout((128, 128, STAGES), stride=(1, 128, 16384)))")
                    if bN == 128:
                        w("b_load_layout = cute.make_composed_layout(b_smem_layout.inner, 0, cute.make_layout((128, 128, STAGES), stride=(1, 128, 16384)))")
                    else:
                        w("b_load_layout = cute.make_composed_layout(b_smem_layout.inner, 0, cute.make_layout(((128, 2), 128, STAGES), stride=((1, 16384), 128, 32768)))")
                else:
                    w("a_load_layout = cute.make_composed_layout(a_smem_layout.inner, 0, cute.make_layout(((64, 2), 64, STAGES), stride=((1, 4096), 64, 8192)))")
                    if bN == 128:
                        w("b_load_layout = cute.make_composed_layout(b_smem_layout.inner, 0, cute.make_layout(((64, 2), 64, STAGES), stride=((1, 4096), 64, 8192)))")
                    else:
                        w("b_load_layout = cute.make_composed_layout(b_smem_layout.inner, 0, cute.make_layout(((64, 4), 64, STAGES), stride=((1, 4096), 64, 16384)))")
                w("sA_load = storage.sA.get_tensor(a_load_layout.outer, swizzle=a_load_layout.inner)")
                w("sB_load = storage.sB.get_tensor(b_load_layout.outer, swizzle=b_load_layout.inner)")
            if is_bs:
                sfa_bytes_per_stage = 512 * k_chunks
                sfa_u32_per_stage = 128 * k_chunks
                sfb_bytes_per_stage = 512 * k_chunks * (bN // 128)
                sfb_u32_per_stage = 128 * k_chunks * (bN // 128)
                w("sSFA = storage.sSFA.get_tensor(sfa_smem_layout)")
                w("sSFB = storage.sSFB.get_tensor(sfb_smem_layout)")
                w(f"sSFA_u8 = cute.make_tensor(cute.recast_ptr(sSFA.iterator, dtype=cutlass.Uint8), cute.make_layout(({sfa_bytes_per_stage * stages},)))")
                w(f"sSFB_u8 = cute.make_tensor(cute.recast_ptr(sSFB.iterator, dtype=cutlass.Uint8), cute.make_layout(({sfb_bytes_per_stage * stages},)))")
                w(f"sSFA_u32 = cute.make_tensor(cute.recast_ptr(sSFA.iterator, dtype=cutlass.Uint32), cute.make_layout(({sfa_u32_per_stage * stages},)))")
                w(f"sSFB_u32 = cute.make_tensor(cute.recast_ptr(sSFB.iterator, dtype=cutlass.Uint32), cute.make_layout(({sfb_u32_per_stage * stages},)))")
            w("sOff = smem.allocate_tensor(cutlass.Int32, cute.make_layout((MAX_GROUPS + 1,)), byte_alignment=16)")
            if mode in ("var_m", "var_m_nn"):
                w("sTileOff = smem.allocate_tensor(cutlass.Int32, cute.make_layout((MAX_GROUPS + 1,)), byte_alignment=16)")
            w("")
            w("# 1. Load device offsets[0..E] into SMEM once per CTA")
            w("i_o = tidx")
            w("while i_o <= E:")
            with w.block():
                w("sOff[i_o] = offsets[i_o]")
                w(f"i_o = i_o + cutlass.Int32({threads})")
            w("cute.arch.sync_threads()")
            emit_grouped_tile_prefix(w, mode=mode, tid_var="tidx", zero_expr="cutlass.Int32(0)")
            w("")
            w("# 2. Initialize TmaUmma (tma->mma), optional AsyncUmma (sf_load->mma), UmmaAsync (mma->epilogue) + TMEM")
            if use_2cta:
                w("cta_layout = cta_layout_vmnk")
            else:
                w("cta_layout = cute.make_layout((1, 1, 1, 1))")
            w("ab_pipe = pipeline.PipelineTmaUmma.create(")
            w("    barrier_storage=storage.ab_bars.data_ptr(), num_stages=STAGES,")
            w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),")
            w("    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),")
            w("    tx_count=tx_bytes,")
            w("    cta_layout_vmnk=cta_layout, defer_sync=True,")
            w(")")
            if is_bs:
                w("sf_pipe = pipeline.PipelineAsyncUmma.create(")
                w("    barrier_storage=storage.sf_bars.data_ptr(), num_stages=STAGES,")
                w(f"    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {64 * cta_group}),")
                w("    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),")
                w("    cta_layout_vmnk=cta_layout, defer_sync=True,")
                w(")")
            w("acc_pipe = pipeline.PipelineUmmaAsync.create(")
            w("    barrier_storage=storage.acc_bars.data_ptr(), num_stages=ACC_STAGES,")
            w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),")
            w(f"    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {128 * cta_group}),")
            w("    cta_layout_vmnk=cta_layout, defer_sync=True,")
            w(")")
            if use_clc:
                w("ring = pipeline.PipelineAsync.create(")
                w("    barrier_storage=storage.ring_bars.data_ptr(), num_stages=2,")
                w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32),")
                w(f"    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {clc_cons_threads}),")
                w("    defer_sync=True,")
                w(")")
                w("ring_s = cute.make_tensor(storage.ring_data.data_ptr(), cute.make_layout((2, 2)))")
                w("clc_bar = storage.clc_bar.data_ptr()")
                w("clc_resp = storage.clc_resp.data_ptr()")
                w("if warp_id == cutlass.Int32(8):")
                with w.block():
                    w("with cute.arch.elect_one():")
                    with w.block():
                        w("cute.arch.mbarrier_init(clc_bar, 1)")
            w("if cutlass.const_expr(not allow_racy):")
            with w.block():
                w("cute.arch.mbarrier_init_fence()")
            if use_2cta:
                w("cute.arch.cluster_arrive_relaxed()")
                w("cute.arch.cluster_wait()")
            else:
                w("cute.arch.sync_threads()")
            w("")
            w("epi_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=128)")
            w(f"tmem_bar = pipeline.NamedBarrier(barrier_id=2, num_threads={threads})")
            w("tmem = utils.TmemAllocator(")
            if use_2cta:
                w("    storage.tmem_buf, barrier_for_retrieve=tmem_bar, allocator_warp_id=4, is_two_cta=True,")
                w("    two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.data_ptr(),")
            else:
                w("    storage.tmem_buf, barrier_for_retrieve=tmem_bar, allocator_warp_id=4, is_two_cta=False,")
            w(")")
            w("tmem.allocate(TMEM_COLS)")
            w("tmem.relinquish_alloc_permit()")
            w("tmem.wait_for_alloc()")
            w("tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)")
            w("")
            w("acc_shape = tiled_mma.partition_shape_C((bM, bN))")
            w("tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, ACC_STAGES))")
            w("tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)")
            w("")
            # ---- Role 1: Hardware TMA Loader Warp (warp 5, 32 threads)
            w("if warp_id == cutlass.Int32(5):")
            with w.block():
                w("thr_mma = tiled_mma.get_slice(cta_rank)" if use_2cta else "thr_mma = tiled_mma.get_slice(cutlass.Int32(0))")
                if mode in ("var_m", "var_m_nn"):
                    w("gB_all = cute.local_tile(mB_tma, (bN, bK), (None, None, None))")
                    w("tCgB_all = thr_mma.partition_B(gB_all)")
                    w("tBsB, tBgB_all = cpasync.tma_partition(")
                    w("    tma_atom_b, cutlass.Int32(0), cute.make_layout(1),")
                    w("    cute.group_modes(sB, 0, 3), cute.group_modes(tCgB_all, 0, 3),")
                    w(")")
                w("ab_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, STAGES)")
                if use_online_tma:
                    w("s_desc_a = storage.sTmaDescA.data_ptr()")
                    w("g_desc_a = cute.make_ptr(cutlass.Int64, tma_desc_ws.iterator.toint() + cutlass.Int64(bidx) * cutlass.Int64(128), cutlass.AddressSpace.gmem, assumed_align=128)")
                    w("cpasync.copy_tensormap(tma_atom_a, s_desc_a)")
                if use_clc:
                    w("tma_rcons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)")
                    w("ring.consumer_wait(tma_rcons)")
                    w("tile_id = ring_s[0, tma_rcons.index]")
                    w("t_valid = ring_s[1, tma_rcons.index]")
                    w("while t_valid != cutlass.Int32(0):")
                else:
                    w("tile_id = cluster_id" if use_2cta else "tile_id = bidx")
                    w("while tile_id < total_tiles:")
                with w.block():
                    _emit_tile_decode(w, mode=mode, swizzle=swizzle)
                    w("if k_tiles > cutlass.Int32(0):")
                    with w.block():
                        if use_online_tma:
                            w("cpasync.update_tma_descriptor(tma_atom_a, a_gmem, s_desc_a)")
                            w("if cutlass.const_expr(not allow_racy):")
                            with w.block():
                                w("cpasync.cp_fence_tma_desc_release(g_desc_a, s_desc_a)")
                                w("cpasync.fence_tma_desc_acquire(g_desc_a)")
                        if mode in ("var_m", "var_m_nn"):
                            w("mA_off = cute.domain_offset((m_start + row0, cutlass.Int32(0)), mA_tma)")
                            w("gA_k = cute.local_tile(mA_off, (bM, bK), (cutlass.Int32(0), None))")
                            w("tCgA = thr_mma.partition_A(gA_k)")
                            w("tAsA, tAgA = cpasync.tma_partition(")
                            w("    tma_atom_a, cutlass.Int32(0), cute.make_layout(1),")
                            w("    cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3),")
                            w(")")
                            w("tBgB = tBgB_all[(None, tn, None, e)]")
                        else:
                            w("mA_off = cute.domain_offset((m0, k_start), mA_tma)")
                            w("gA_k = cute.local_tile(mA_off, (bM, bK), (cutlass.Int32(0), None))")
                            w("tCgA = thr_mma.partition_A(gA_k)")
                            w("tAsA, tAgA = cpasync.tma_partition(")
                            w("    tma_atom_a, cutlass.Int32(0), cute.make_layout(1),")
                            w("    cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3),")
                            w(")")
                            w("mB_off = cute.domain_offset((n0, k_start), mB_tma)")
                            w("gB_k = cute.local_tile(mB_off, (bN, bK), (cutlass.Int32(0), None))")
                            w("tCgB = thr_mma.partition_B(gB_k)")
                            w("tBsB, tBgB = cpasync.tma_partition(")
                            w("    tma_atom_b, cutlass.Int32(0), cute.make_layout(1),")
                            w("    cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3),")
                            w(")")
                        w("for k_idx in range(k_tiles):")
                        with w.block():
                            w("ab_pipe.producer_acquire(ab_prod)")
                            w("mbar_ab = ab_pipe.producer_get_barrier(ab_prod)")
                            w("cute.copy(tma_atom_a, tAgA[(None, k_idx)], tAsA[(None, ab_prod.index)], tma_bar_ptr=mbar_ab)")
                            w("cute.copy(tma_atom_b, tBgB[(None, k_idx)], tBsB[(None, ab_prod.index)], tma_bar_ptr=mbar_ab)")
                            w("ab_prod.advance()")
                    if use_clc:
                        w("ring.consumer_release(tma_rcons)")
                        w("tma_rcons.advance()")
                        w("ring.consumer_wait(tma_rcons)")
                        w("tile_id = ring_s[0, tma_rcons.index]")
                        w("t_valid = ring_s[1, tma_rcons.index]")
                    else:
                        w("tile_id = tile_id + num_clusters" if use_2cta else "tile_id = tile_id + gdim")
                if use_clc:
                    w("ring.consumer_release(tma_rcons)")
                w("ab_pipe.producer_tail(ab_prod)")
            w("")
            if is_bs:
                # ---- Role 2: Dedicated 64-thread Block-Scaled Scale Loader (warps 6..7)
                w("elif (warp_id == cutlass.Int32(6)) | (warp_id == cutlass.Int32(7)):")
                with w.block():
                    _emit_sf_loader(w, mode=mode, bN=bN, k_chunks=k_chunks, pad_u8=sf_pad_u8, use_2cta=use_2cta, use_clc=use_clc)
                w("")
            if use_clc:
                w("elif warp_id == cutlass.Int32(8):")
                with w.block():
                    w("tsched = TileScheduler.create(tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim(), clc_resp)")
                    w("r_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)")
                    w("clc_phase = cutlass.Int32(0)")
                    w("s_lane = cute.arch.lane_idx()")
                    w("cur_tid = bidx")
                    w("cur_val = cur_tid < total_tiles")
                    w("while cur_val:")
                    with w.block():
                        w("ring.producer_acquire(r_prod)")
                        w("if s_lane == cutlass.Int32(0):")
                        with w.block():
                            w("ring_s[0, r_prod.index] = cur_tid")
                            w("ring_s[1, r_prod.index] = cutlass.Int32(1)")
                        w("ring.producer_commit(r_prod)")
                        w("r_prod.advance()")
                        w("with cute.arch.elect_one():")
                        with w.block():
                            w("cute.arch.mbarrier_arrive_and_expect_tx(clc_bar, 16)")
                            w("cute.arch.issue_clc_query(clc_bar, clc_resp)")
                        w("cute.arch.mbarrier_wait(clc_bar, clc_phase)")
                        w("clc_phase = clc_phase ^ cutlass.Int32(1)")
                        w("nxt = tsched.tile_from_response(clc_resp)")
                        w("cur_tid = nxt.coord[0]")
                        w("cur_val = nxt.valid & (cur_tid < total_tiles)")
                    w("ring.producer_acquire(r_prod)")
                    w("if s_lane == cutlass.Int32(0):")
                    with w.block():
                        w("ring_s[0, r_prod.index] = cutlass.Int32(0)")
                        w("ring_s[1, r_prod.index] = cutlass.Int32(0)")
                    w("ring.producer_commit(r_prod)")
                    w("r_prod.advance()")
                    w("ring.producer_tail(r_prod)")
                w("")
            # ---- Role 3: MMA Warp (warp 4, 32 threads; leader CTA only when use_2cta)
            w("elif (warp_id == cutlass.Int32(4)) & is_leader:" if use_2cta else "elif warp_id == cutlass.Int32(4):")
            with w.block():
                w("tCrA = tiled_mma.make_fragment_A(sA)")
                w("tCrB = tiled_mma.make_fragment_B(sB)")
                if mode == "var_k":
                    w("lane = tidx - cutlass.Int32(128)")
                    if is_bs:
                        w("z_vec = cute.make_rmem_tensor((16,), cutlass.Float8E4M3FN)")
                        w("z_vec.fill(cutlass.Float8E4M3FN(0.0))")
                    else:
                        w("z_vec = cute.make_rmem_tensor((8,), cutlass.BFloat16)")
                        w("z_vec.fill(cutlass.BFloat16(0.0))")
                if is_bs:
                    w("sfa_smem_one = cute.slice_(sfa_smem_layout, (None, None, None, 0))")
                    w("sfb_smem_one = cute.slice_(sfb_smem_layout, (None, None, None, 0))")
                    w("sfa_tmem_layout = bsl.make_tmem_layout_sfa(tiled_mma, (bM, bN, bK), SF_VEC, sfa_smem_one)")
                    if use_2cta:
                        w(f"sfb_tmem_layout = bsl.make_tmem_layout_sfb(tiled_mma_sfb, ({cta_bM}, bN, bK), SF_VEC, sfb_smem_one)")
                    else:
                        w("sfb_tmem_layout = bsl.make_tmem_layout_sfb(tiled_mma, (bM, bN, bK), SF_VEC, sfb_smem_one)")
                    w(f"tmem_sfa_ptr = cute.recast_ptr(tmem_ptr + SFA_TMEM_OFFSET, dtype={sf_elem_t})")
                    w(f"tmem_sfb_ptr = cute.recast_ptr(tmem_ptr + SFB_TMEM_OFFSET, dtype={sf_elem_t})")
                    w("tCtSFA = cute.make_tensor(tmem_sfa_ptr, sfa_tmem_layout)")
                    w("tCtSFB = cute.make_tensor(tmem_sfb_ptr, sfb_tmem_layout)")
                    cg_tok = "tcgen05.CtaGroup.TWO" if use_2cta else "tcgen05.CtaGroup.ONE"
                    w(f"cp_s2t_atom = cute.make_copy_atom(tcgen05.Cp4x32x128bOp({cg_tok}), {sf_elem_t})")
                    w("tiled_s2t_sfa = tcgen05.make_s2t_copy(cp_s2t_atom, cute.filter_zeros(tCtSFA))")
                    w("tiled_s2t_sfb = tcgen05.make_s2t_copy(cp_s2t_atom, cute.filter_zeros(tCtSFB))")
                    w("thr_s2t_sfa = tiled_s2t_sfa.get_slice(0)")
                    w("thr_s2t_sfb = tiled_s2t_sfb.get_slice(0)")
                    w("tCsSFA_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_s2t_sfa, thr_s2t_sfa.partition_S(cute.filter_zeros(sSFA)))")
                    w("tCtSFA_s2t = thr_s2t_sfa.partition_D(cute.filter_zeros(tCtSFA))")
                    w("tCsSFB_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_s2t_sfb, thr_s2t_sfb.partition_S(cute.filter_zeros(sSFB)))")
                    w("tCtSFB_s2t = thr_s2t_sfb.partition_D(cute.filter_zeros(tCtSFB))")
                w("ab_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, STAGES)")
                if is_bs:
                    w("sf_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, STAGES)")
                w("acc_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, ACC_STAGES)")
                if use_clc:
                    w("mma_rcons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)")
                    w("ring.consumer_wait(mma_rcons)")
                    w("tile_id = ring_s[0, mma_rcons.index]")
                    w("t_valid = ring_s[1, mma_rcons.index]")
                    w("while t_valid != cutlass.Int32(0):")
                else:
                    w("tile_id = cluster_id" if use_2cta else "tile_id = bidx")
                    w("while tile_id < total_tiles:")
                with w.block():
                    _emit_tile_decode(w, mode=mode, swizzle=swizzle)
                    w("if k_tiles > cutlass.Int32(0):")
                    with w.block():
                        w("acc_pipe.producer_acquire(acc_prod)")
                        w("tCtAcc = tCtAcc_base[(None, None, None, acc_prod.index)]")
                        w("tiled_mma.set(tcgen05.Field.ACCUMULATE, False)")
                        w("for k_idx in range(k_tiles):")
                        with w.block():
                            w("ab_pipe.consumer_wait(ab_cons)")
                            if is_bs:
                                w("sf_pipe.consumer_wait(sf_cons)")
                            if mode == "var_k":
                                w("k0 = k_idx * cutlass.Int32(bK)")
                                w("if k0 + cutlass.Int32(bK) > k_len:")
                                with w.block():
                                    _emit_vark_tail_zero(w, mx8=is_bs, bN=bN)
                            if is_bs:
                                w("cute.copy(tiled_s2t_sfa, tCsSFA_s2t[(None, None, None, None, sf_cons.index)], tCtSFA_s2t)")
                                w("cute.copy(tiled_s2t_sfb, tCsSFB_s2t[(None, None, None, None, sf_cons.index)], tCtSFB_s2t)")
                            w("num_kblocks = cute.size(tCrA, mode=[2])")
                            w("for kb in cutlass.range_constexpr(num_kblocks):")
                            with w.block():
                                if is_bs:
                                    w("tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kb)].iterator)")
                                    w("tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kb)].iterator)")
                                w("cute.gemm(tiled_mma, tCtAcc, tCrA[(None, None, kb, ab_cons.index)], tCrB[(None, None, kb, ab_cons.index)], tCtAcc)")
                                w("tiled_mma.set(tcgen05.Field.ACCUMULATE, True)")
                            w("ab_pipe.consumer_release(ab_cons)")
                            w("ab_cons.advance()")
                            if is_bs:
                                w("sf_pipe.consumer_release(sf_cons)")
                                w("sf_cons.advance()")
                        w("acc_pipe.producer_commit(acc_prod)")
                        w("acc_prod.advance()")
                    if use_clc:
                        w("ring.consumer_release(mma_rcons)")
                        w("mma_rcons.advance()")
                        w("ring.consumer_wait(mma_rcons)")
                        w("tile_id = ring_s[0, mma_rcons.index]")
                        w("t_valid = ring_s[1, mma_rcons.index]")
                    else:
                        w("tile_id = tile_id + num_clusters" if use_2cta else "tile_id = tile_id + gdim")
                if use_clc:
                    w("ring.consumer_release(mma_rcons)")
                w("acc_pipe.producer_tail(acc_prod)")
            w("")
            # ---- Role 4: Epilogue Warps (warps 0..3, 128 threads)
            w("elif warp_id < cutlass.Int32(4):")
            with w.block():
                w("epi_tile = (128, 32)")
                w("tCtAcc_epi_all = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)")
                w("tmem_load_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), cutlass.Float32)")
                w("tiled_copy_t2r = tcgen05.make_tmem_copy(tmem_load_atom, tCtAcc_epi_all[(None, None, 0, 0, 0)])")
                w("thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)")
                w("tTR_tAcc_all = thr_copy_t2r.partition_S(tCtAcc_epi_all)")
                w(f"c_id = cute.flat_divide(cute.make_identity_tensor(({cta_bM}, bN)), epi_tile)" if use_2cta else "c_id = cute.flat_divide(cute.make_identity_tensor((bM, bN)), epi_tile)")
                w("tTR_rShape = thr_copy_t2r.partition_D(c_id[(None, None, 0, 0)]).shape")
                w("tTR_rAcc = cute.make_rmem_tensor(tTR_rShape, cutlass.Float32)")
                w("r_bf = cute.make_rmem_tensor((8,), cutlass.BFloat16)")
                w("r_ep = cute.make_rmem_tensor((8,), cutlass.BFloat16)")
                if act == "relu2":
                    w("r_act = cute.make_rmem_tensor((8,), cutlass.BFloat16)")
                w("c_vec = tidx & cutlass.Int32(7)")
                w("r_base = tidx >> cutlass.Int32(3)")
                w(f"y_base = {y_name}.iterator.toint()")
                if has_pre:
                    w("pre_base = pre.iterator.toint()")
                w("acc_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, ACC_STAGES)")
                if use_clc:
                    w("epi_rcons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)")
                    w("ring.consumer_wait(epi_rcons)")
                    w("tile_id = ring_s[0, epi_rcons.index]")
                    w("t_valid = ring_s[1, epi_rcons.index]")
                    w("while t_valid != cutlass.Int32(0):")
                else:
                    w("tile_id = cluster_id" if use_2cta else "tile_id = bidx")
                    w("while tile_id < total_tiles:")
                with w.block():
                    _emit_tile_decode(w, mode=mode, swizzle=swizzle)
                    if mode in ("var_m", "var_m_nn"):
                        if use_2cta:
                            w("cta_row0 = row0 + cta_rank * cutlass.Int32(128)")
                            w("out_row_base = m_start + cta_row0")
                            w("row_lim = m_e - cta_row0")
                        else:
                            w("out_row_base = m_start + row0")
                            w("row_lim = m_e - row0")
                        w("col_base = col0")
                    else:
                        w("out_row_base = e * M + m0")
                        w("row_lim = M - m0")
                        w("col_base = n0")
                    w("full_m = row_lim >= cutlass.Int32(128)")
                    w("if k_tiles == cutlass.Int32(0):")
                    with w.block():
                        w("r_ep.fill(cutlass.BFloat16(0.0))")
                        w(f"for cn in cutlass.range_constexpr({n_chunks64}):")
                        with w.block():
                            w("cc = col_base + cutlass.Int32(cn * 64) + (c_vec << cutlass.Int32(3))")
                            w("if cc < N:")
                            with w.block():
                                w("for it in cutlass.range_constexpr(8):")
                                with w.block():
                                    w("rr = r_base + cutlass.Int32(it * 16)")
                                    w("if rr < row_lim:")
                                    with w.block():
                                        w("g_off0 = (cutlass.Int64(out_row_base + rr) * cutlass.Int64(N) + cutlass.Int64(cc)) * cutlass.Int64(2)")
                                        if act == "relu2" and has_pre:
                                            w("g_pp = cute.make_ptr(cutlass.BFloat16, pre_base + g_off0, cute.AddressSpace.gmem, assumed_align=16)")
                                            w("g_pv = cute.make_tensor(g_pp, cute.make_layout((8,)))")
                                            w("cute.autovec_copy(r_ep, g_pv)")
                                        w("g_yp = cute.make_ptr(cutlass.BFloat16, y_base + g_off0, cute.AddressSpace.gmem, assumed_align=16)")
                                        w("g_yv = cute.make_tensor(g_yp, cute.make_layout((8,)))")
                                        w("cute.autovec_copy(r_ep, g_yv)")
                    w("else:")
                    with w.block():
                        w("acc_pipe.consumer_wait(acc_cons)")
                        w("tTR_tAcc = tTR_tAcc_all[(None, None, None, None, None, acc_cons.index)]")
                        w(f"for cn in cutlass.range_constexpr({n_chunks64}):")
                        with w.block():
                            w("if cutlass.const_expr(cn > 0):")
                            with w.block():
                                w("epi_bar.arrive_and_wait()")
                            w("for h in cutlass.range_constexpr(2):")
                            with w.block():
                                w("sn = cn * 2 + h")
                                w("cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, sn)], tTR_rAcc)")
                                w(f"if cutlass.const_expr(sn == {last_sn}):")
                                with w.block():
                                    w("if cutlass.const_expr(not allow_racy):")
                                    with w.block():
                                        w("cute.arch.fence_view_async_tmem_load()")
                                    w("acc_pipe.consumer_release(acc_cons)")
                                    w("acc_cons.advance()")
                                w("for v in cutlass.range_constexpr(4):")
                                with w.block():
                                    w("for j in cutlass.range_constexpr(8):")
                                    with w.block():
                                        w("r_bf[j] = tTR_rAcc[v * 8 + j].to(cutlass.BFloat16)")
                                    w("s_dst = cute.local_tile(sC[tidx, None], (8,), (cutlass.Int32(h * 4 + v),))")
                                    w("cute.autovec_copy(r_bf, s_dst)")
                            w("epi_bar.arrive_and_wait()")
                            w("cc = col_base + cutlass.Int32(cn * 64) + (c_vec << cutlass.Int32(3))")
                            w("if cc < N:")
                            with w.block():
                                w("if full_m:")
                                with w.block():
                                    w("for it in cutlass.range_constexpr(8):")
                                    with w.block():
                                        w("rr = r_base + cutlass.Int32(it * 16)")
                                        _emit_epilogue_store_row(w, act=act, has_pre=has_pre, y_name=y_name)
                                w("else:")
                                with w.block():
                                    w("for it in cutlass.range_constexpr(8):")
                                    with w.block():
                                        w("rr = r_base + cutlass.Int32(it * 16)")
                                        w("if rr < row_lim:")
                                        with w.block():
                                            _emit_epilogue_store_row(w, act=act, has_pre=has_pre, y_name=y_name)
                    if use_clc:
                        w("ring.consumer_release(epi_rcons)")
                        w("epi_rcons.advance()")
                        w("ring.consumer_wait(epi_rcons)")
                        w("tile_id = ring_s[0, epi_rcons.index]")
                        w("t_valid = ring_s[1, epi_rcons.index]")
                    else:
                        w("tile_id = tile_id + num_clusters" if use_2cta else "tile_id = tile_id + gdim")
                if use_clc:
                    w("ring.consumer_release(epi_rcons)")
            w("")
            w("cute.arch.sync_threads()")
            w("tmem.free(tmem_ptr)")
            if use_2cta:
                w("cute.arch.cluster_arrive_relaxed()")
                w("cute.arch.cluster_wait()")
            if use_pdl:
                w("cute.arch.cp_async_bulk_wait_group(0, read=False)")
                w("cute.arch.griddepcontrol_launch_dependents()")
        w("")
        w("@cute.jit")
        host_sig = f"{params_str}, max_active_clusters: cutlass.Int32"
        if use_online_tma:
            host_sig += ", tma_desc_ws: cute.Tensor"
        host_sig += ", stream: cuda.CUstream"
        w(f"def host({host_sig}):")
        with w.block():
            cg_tok = "tcgen05.CtaGroup.TWO" if use_2cta else "tcgen05.CtaGroup.ONE"
            cl_tok = "(2, 1, 1)" if use_2cta else "(1, 1, 1)"
            if is_bs:
                w("tiled_mma = bh.make_blockscaled_trivial_tiled_mma(")
                w(f"    {elem_t}, {elem_t}, {a_major_expr}, {b_major_expr},")
                w(f"    {sf_elem_t}, SF_VEC, {cg_tok}, (bM, bN),")
                w(")")
                if use_2cta:
                    w("tiled_mma_sfb = bh.make_blockscaled_trivial_tiled_mma(")
                    w(f"    {elem_t}, {elem_t}, {a_major_expr}, {b_major_expr},")
                    w(f"    {sf_elem_t}, SF_VEC, tcgen05.CtaGroup.ONE, ({cta_bM}, bN),")
                    w(")")
                w(f"a_smem_layout = bh.make_smem_layout_a(tiled_mma, (bM, bN, bK), {elem_t}, STAGES)")
                w(f"b_smem_layout = bh.make_smem_layout_b(tiled_mma, (bM, bN, bK), {elem_t}, STAGES)")
                w("sfa_smem_layout = bsl.make_smem_layout_sfa(tiled_mma, (bM, bN, bK), SF_VEC, STAGES)")
                if use_2cta:
                    w(f"sfb_smem_layout = bsl.make_smem_layout_sfb(tiled_mma_sfb, ({cta_bM}, bN, bK), SF_VEC, STAGES)")
                else:
                    w("sfb_smem_layout = bsl.make_smem_layout_sfb(tiled_mma, (bM, bN, bK), SF_VEC, STAGES)")
            else:
                w("tiled_mma = bh.make_trivial_tiled_mma(")
                w(f"    cutlass.BFloat16, cutlass.BFloat16, {a_major_expr}, {b_major_expr},")
                w(f"    cutlass.Float32, {cg_tok}, (bM, bN),")
                w(")")
                w("a_smem_layout = bh.make_smem_layout_a(tiled_mma, (bM, bN, bK), cutlass.BFloat16, STAGES)")
                w("b_smem_layout = bh.make_smem_layout_b(tiled_mma, (bM, bN, bK), cutlass.BFloat16, STAGES)")
            w(f"cta_layout_vmnk = cute.tiled_divide(cute.make_layout({cl_tok}), (tiled_mma.thr_id.shape,))")
            w("a_smem_one = cute.slice_(a_smem_layout, (None, None, None, 0))")
            w("b_smem_one = cute.slice_(b_smem_layout, (None, None, None, 0))")
            if use_2cta:
                w(f"tx_bytes = (cute.size_in_bytes({elem_t}, a_smem_one) + cute.size_in_bytes({elem_t}, b_smem_one)) * 2")
            else:
                w(f"tx_bytes = cute.size_in_bytes({elem_t}, a_smem_one) + cute.size_in_bytes({elem_t}, b_smem_one)")
            w(f"tma_op_a = bh.cluster_shape_to_tma_atom_A({cl_tok}, tiled_mma.thr_id)")
            w(f"tma_op_b = bh.cluster_shape_to_tma_atom_B({cl_tok}, tiled_mma.thr_id)")
            w("E = cute.size(offsets, mode=[0]) - cutlass.Int32(1)")
            if mode in ("var_m", "var_m_nn"):
                w("TK = cute.size(a, mode=[0])")
                w("K = cute.size(a, mode=[1])")
                w(f"N = cute.size({y_name}, mode=[1])")
                w("n_tiles = (N + cutlass.Int32(bN - 1)) // cutlass.Int32(bN)")
                w("max_tiles = ((TK + cutlass.Int32(bM - 1)) // cutlass.Int32(bM) + E) * n_tiles")
                w("if (E > cutlass.Int32(0)) & (TK > cutlass.Int32(0)) & (max_tiles > cutlass.Int32(0)):")
                with w.block():
                    if isinstance(max_ctas, int):
                        w(f"n_ctas = cutlass.min(max_tiles, cutlass.Int32({max_ctas}))")
                    else:
                        w("n_ctas = cutlass.max(cutlass.Int32(1), cutlass.min(max_tiles, max_active_clusters))")
                    w("tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(")
                    w("    tma_op_a, a, a_smem_one, (bM, bN, bK), tiled_mma, cta_layout_vmnk.shape")
                    w(")")
                    if mode == "var_m":
                        w("b_3d = cute.make_tensor(b.iterator, cute.make_layout((N, K, E), stride=(K, 1, N * K)))")
                    else:
                        w("b_3d = cute.make_tensor(b.iterator, cute.make_layout((N, K, E), stride=(1, N, K * N)))")
                    w("tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(")
                    w("    tma_op_b, b_3d, b_smem_one, (bM, bN, bK), tiled_mma, cta_layout_vmnk.shape")
                    w(")")
                    call_args = "tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b"
                    if is_bs:
                        call_args += ", a_sf, b_sf"
                    call_args += ", offsets"
                    if has_pre:
                        call_args += ", pre"
                    call_args += f", {y_name}, K, N, tiled_mma, a_smem_layout, b_smem_layout"
                    if is_bs:
                        call_args += ", sfa_smem_layout, sfb_smem_layout"
                    if use_2cta:
                        call_args += ", cta_layout_vmnk"
                        if is_bs:
                            call_args += ", tiled_mma_sfb"
                    call_args += ", tx_bytes"
                    if use_clc:
                        w("tile_sched_params = TileGrid((max_tiles, cutlass.Int32(1), cutlass.Int32(1)), (1, 1, 1))")
                        call_args += ", tile_sched_params"
                    if use_online_tma:
                        call_args += ", a, tma_desc_ws"
                    pdl_arg = ", use_pdl=True" if use_pdl else ""
                    if use_2cta:
                        w(f"k_grouped({call_args}).launch(grid=[n_ctas * cutlass.Int32(2), 1, 1], block=[{threads}, 1, 1], cluster=(2, 1, 1), stream=stream{pdl_arg})")
                    elif use_clc:
                        w(f"k_grouped({call_args}).launch(grid=[max_tiles, 1, 1], block=[{threads}, 1, 1], cluster=(1, 1, 1), stream=stream{pdl_arg})")
                    else:
                        w(f"k_grouped({call_args}).launch(grid=[n_ctas, 1, 1], block=[{threads}, 1, 1], cluster=(1, 1, 1), stream=stream{pdl_arg})")
            else:
                w("TK = cute.size(a, mode=[0])")
                w("M = cute.size(a, mode=[1])")
                w("N = cute.size(b, mode=[1])")
                w("max_tiles = E * ((M + cutlass.Int32(bM - 1)) // cutlass.Int32(bM)) * ((N + cutlass.Int32(bN - 1)) // cutlass.Int32(bN))")
                w("if (E > cutlass.Int32(0)) & (max_tiles > cutlass.Int32(0)):")
                with w.block():
                    if isinstance(max_ctas, int):
                        w(f"n_ctas = cutlass.min(max_tiles, cutlass.Int32({max_ctas}))")
                    else:
                        w("n_ctas = cutlass.max(cutlass.Int32(1), cutlass.min(max_tiles, max_active_clusters))")
                    call_args = "tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b"
                    if is_bs:
                        call_args += ", a_sf, b_sf"
                    call_args += ", offsets"
                    if has_pre:
                        call_args += ", pre"
                    call_args += f", {y_name}, M, N, tiled_mma, a_smem_layout, b_smem_layout"
                    if is_bs:
                        call_args += ", sfa_smem_layout, sfb_smem_layout"
                    call_args += ", tx_bytes"
                    if use_clc:
                        w("tile_sched_params = TileGrid((max_tiles, cutlass.Int32(1), cutlass.Int32(1)), (1, 1, 1))")
                        call_args += ", tile_sched_params"
                    if use_online_tma:
                        call_args += ", a_2d, tma_desc_ws"
                    pdl_arg = ", use_pdl=True" if use_pdl else ""
                    w("tk_tma = cutlass.max(TK, cutlass.Int32(1))")
                    w("a_addr = cutlass.select_(TK > cutlass.Int32(0), a.iterator.toint(), " + y_name + ".iterator.toint())")
                    w("b_addr = cutlass.select_(TK > cutlass.Int32(0), b.iterator.toint(), " + y_name + ".iterator.toint())")
                    w(f"a_ptr_tma = cute.make_ptr({elem_t}, a_addr, cute.AddressSpace.gmem, assumed_align=16)")
                    w(f"b_ptr_tma = cute.make_ptr({elem_t}, b_addr, cute.AddressSpace.gmem, assumed_align=16)")
                    w("a_2d = cute.make_tensor(a_ptr_tma, cute.make_layout((M, tk_tma), stride=(1, M)))")
                    w("b_2d = cute.make_tensor(b_ptr_tma, cute.make_layout((N, tk_tma), stride=(1, N)))")
                    w("tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(")
                    w("    tma_op_a, a_2d, a_smem_one, (bM, bN, bK), tiled_mma, cta_layout_vmnk.shape")
                    w(")")
                    w("tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(")
                    w("    tma_op_b, b_2d, b_smem_one, (bM, bN, bK), tiled_mma, cta_layout_vmnk.shape")
                    w(")")
                    if use_clc:
                        w(f"k_grouped({call_args}).launch(grid=[max_tiles, 1, 1], block=[{threads}, 1, 1], cluster=(1, 1, 1), stream=stream{pdl_arg})")
                    else:
                        w(f"k_grouped({call_args}).launch(grid=[n_ctas, 1, 1], block=[{threads}, 1, 1], cluster=(1, 1, 1), stream=stream{pdl_arg})")
        w("")
        w("return host")
    w("")
    w("")
