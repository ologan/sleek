# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""First-class device-offset Grouped GEMM family (``grouped_gemm``) for SM120.

Zero ``cutlass.experimental``, zero raw inline PTX, zero host syncs (100% CUDA Graph capturable
even as expert routing offsets mutate dynamically on every replay).

 upgrades:
  - BF16 ``var_m``, ``var_m_nn``, ``var_k`` upgraded to ``128x128x64``, 256 threads (8-warp
    ``(4, 2, 1)`` SM120 cooperative layout), and **3-stage statically unrolled ``cp.async``**
    (``98,304 B + metadata <= 101,376 B``) with ``wait_group(1)`` true 2-deep global prefetch overlap.
  - Hoisted branchless **interior fast-path** on BF16 and MXFP8 tiles (eliminating per-vector
    boundary ``if/else`` zero-fill overhead inside the inner K-loop).
  - Vectorized 32-bit (``uint32``) E8M0 scale loads for MXFP8 ``var_m`` (1 coalesced 4-byte load
    per thread per K-tile instead of 4 scalar byte loads, with exact scalar fallback on partial K).
  - Native MN-major swizzled SMEM + ``LdMatrix8x8x16bOp(True, 4)`` for BF16 ``var_m_nn`` / ``var_k``.
  - Group-local L2 tile swizzle (``grouped_gemm.swizzle = 1|2|4|8``), zero-extra-SMEM aliased ``sC``
    coalesced 128-bit epilogue, static ``Tcgen05Spec`` verification, and formal ``lint PASS / control FAIL``."""

from __future__ import annotations

from ...plan.family_plans import MAX_GROUPS
from ...ws import build_grouped_gemm_spec
from .common import _free_stores, _params
from .registry import FamilySpec, register
from ...lfam.grouped_gemm import GROUPED_GEMM_DECL


def emit_grouped_tile_prefix(w, *, mode: str, tid_var: str, zero_expr: str) -> None:
    """Emit SMEM ``sTileOff[0..E]`` prefix scan and ``total_tiles`` for grouped GEMM."""
    if mode in ("var_m", "var_m_nn"):
        w(f"if {tid_var} == {zero_expr}:")
        with w.block():
            w("acc_t = cutlass.Int32(0)")
            w("sTileOff[0] = cutlass.Int32(0)")
            w("ge = cutlass.Int32(0)")
            w("while ge < E:")
            with w.block():
                w("me_g = sOff[ge + cutlass.Int32(1)] - sOff[ge]")
                w("mt_g = cutlass.Int32(0)")
                w("if me_g > cutlass.Int32(0):")
                with w.block():
                    w("mt_g = (me_g + cutlass.Int32(bM - 1)) // cutlass.Int32(bM)")
                w("acc_t = acc_t + mt_g * n_tiles")
                w("sTileOff[ge + cutlass.Int32(1)] = acc_t")
                w("ge = ge + cutlass.Int32(1)")
        w("cute.arch.sync_threads()")
        w("total_tiles = sTileOff[E]")
    else:
        w("total_tiles = E * mn_tiles")


def emit_grouped_tile_decode(
    w,
    *,
    mode: str,
    swizzle: int,
    emit_full_flags: bool = False,
    emit_k_tiles: bool = False,
    emit_comment: bool = False,
) -> None:
    """Emit persistent ``tile_id -> (expert, tile coords[, full_a/b | k_tiles])`` decoding."""
    if mode in ("var_m", "var_m_nn"):
        if emit_comment:
            w("# Binary search sTileOff[0..E] -> (e, local_tm, tn) with L2 group swizzle")
        w("lo = cutlass.Int32(0)")
        w("hi = E")
        w("while lo + cutlass.Int32(1) < hi:")
        with w.block():
            w("mid = (lo + hi) >> cutlass.Int32(1)")
            w("if sTileOff[mid] <= tile_id:")
            with w.block():
                w("lo = mid")
            w("else:")
            with w.block():
                w("hi = mid")
        w("e = lo")
        w("lt = tile_id - sTileOff[e]")
        w("m_start = sOff[e]")
        w("m_e = sOff[e + cutlass.Int32(1)] - m_start")
        w("mt_e = (m_e + cutlass.Int32(bM - 1)) // cutlass.Int32(bM)")
        if swizzle > 1:
            w(f"grp_sz = cutlass.min(cutlass.Int32({swizzle}), mt_e)")
            w("tiles_per_grp = grp_sz * n_tiles")
            w("grp = lt // tiles_per_grp")
            w("rem_g = lt - grp * tiles_per_grp")
            w("m_base = grp * grp_sz")
            w("rem_m = cutlass.min(grp_sz, mt_e - m_base)")
            w("tn = rem_g // rem_m")
            w("tm = m_base + (rem_g - tn * rem_m)")
        else:
            w("tm = lt // n_tiles")
            w("tn = lt - tm * n_tiles")
        w("row0 = tm * cutlass.Int32(bM)")
        w("col0 = tn * cutlass.Int32(bN)")
        if emit_full_flags:
            w("full_a = row0 + cutlass.Int32(bM) <= m_e")
            w("full_b = col0 + cutlass.Int32(bN) <= N")
        w("k_len = K")
        if emit_k_tiles:
            w("k_tiles = (k_len + cutlass.Int32(bK - 1)) // cutlass.Int32(bK)")
    else:
        w("e = tile_id // mn_tiles")
        w("rem = tile_id - e * mn_tiles")
        if swizzle > 1:
            w(f"grp_sz = cutlass.min(cutlass.Int32({swizzle}), m_tiles)")
            w("tiles_per_grp = grp_sz * n_tiles")
            w("grp = rem // tiles_per_grp")
            w("rem_g = rem - grp * tiles_per_grp")
            w("m_base = grp * grp_sz")
            w("rem_m = cutlass.min(grp_sz, m_tiles - m_base)")
            w("tn = rem_g // rem_m")
            w("tm = m_base + (rem_g - tn * rem_m)")
        else:
            w("tm = rem // n_tiles")
            w("tn = rem - tm * n_tiles")
        w("m0 = tm * cutlass.Int32(bM)")
        w("n0 = tn * cutlass.Int32(bN)")
        if emit_full_flags:
            w("full_a = m0 + cutlass.Int32(bM) <= M")
            w("full_b = n0 + cutlass.Int32(bN) <= N")
        w("k_start = sOff[e]")
        w("k_len = sOff[e + cutlass.Int32(1)] - k_start")
        if emit_k_tiles:
            w("k_tiles = (k_len + cutlass.Int32(bK - 1)) // cutlass.Int32(bK)")

def _gg_node(prog):
    primary = None
    outs = {}
    for st in _free_stores(prog):
        nd = st.node
        o = st.out
        if nd.op == "cast":
            nd = nd.args[0]
        if nd.op == "grouped_matmul":
            primary = nd
            outs["y"] = o
        elif nd.op == "out_slot":
            outs[nd.attr] = o
            if primary is None and nd.args and nd.args[0].op == "grouped_matmul":
                primary = nd.args[0]
    if primary is None:
        raise AssertionError("grouped_gemm family without a grouped_matmul store")
    return primary, outs
def _emit_load_stage_bf16(w, *, mode, stage_var, k0_var):
    """Emit 128-bit ``cp.async`` G2S tile loads for BF16 (128x128x64, 256 threads) with interior fast-path."""
    if mode in ("var_m", "var_m_nn"):
        # A [128, 64] row-major -> 1024 vectors of 8 BF16 -> 4 vectors/thread (256 threads)
        w(f"if full_a & ({k0_var} + cutlass.Int32(64) <= K):")
        with w.block():
            w("for it in cutlass.range_constexpr(4):")
            with w.block():
                w("vi = tid + cutlass.Int32(it * 256)")
                w("rr = vi >> cutlass.Int32(3)")
                w("cc = (vi & cutlass.Int32(7)) << cutlass.Int32(3)")
                w(f"s_av = cute.local_tile(sA[rr, None, {stage_var}], (8,), (cc >> cutlass.Int32(3),))")
                w(f"g_ap = cute.make_ptr(cutlass.BFloat16, a_base + (cutlass.Int64(m_start + row0 + rr) * cutlass.Int64(K) + cutlass.Int64({k0_var} + cc)) * cutlass.Int64(2), cute.AddressSpace.gmem, assumed_align=16)")
                w("g_av = cute.make_tensor(g_ap, cute.make_layout((8,)))")
                w("cute.copy(atom_g2s, g_av, s_av)")
        w("else:")
        with w.block():
            w("for it in cutlass.range_constexpr(4):")
            with w.block():
                w("vi = tid + cutlass.Int32(it * 256)")
                w("rr = vi >> cutlass.Int32(3)")
                w("cc = (vi & cutlass.Int32(7)) << cutlass.Int32(3)")
                w(f"s_av = cute.local_tile(sA[rr, None, {stage_var}], (8,), (cc >> cutlass.Int32(3),))")
                w(f"if (row0 + rr < m_e) & ({k0_var} + cc < K):")
                with w.block():
                    w(f"g_ap = cute.make_ptr(cutlass.BFloat16, a_base + (cutlass.Int64(m_start + row0 + rr) * cutlass.Int64(K) + cutlass.Int64({k0_var} + cc)) * cutlass.Int64(2), cute.AddressSpace.gmem, assumed_align=16)")
                    w("g_av = cute.make_tensor(g_ap, cute.make_layout((8,)))")
                    w("cute.copy(atom_g2s, g_av, s_av)")
                w("else:")
                with w.block():
                    w("s_av.fill(cutlass.BFloat16(0.0))")
        if mode == "var_m":
            # B [128, 64] row-major from [E*N, K] -> 1024 vectors -> 4 vectors/thread (256 threads)
            w("b_row_base = e * N + col0")
            w(f"if full_b & ({k0_var} + cutlass.Int32(64) <= K):")
            with w.block():
                w("for it in cutlass.range_constexpr(4):")
                with w.block():
                    w("vi = tid + cutlass.Int32(it * 256)")
                    w("rr = vi >> cutlass.Int32(3)")
                    w("cc = (vi & cutlass.Int32(7)) << cutlass.Int32(3)")
                    w(f"s_bv = cute.local_tile(sB[rr, None, {stage_var}], (8,), (cc >> cutlass.Int32(3),))")
                    w(f"g_bp = cute.make_ptr(cutlass.BFloat16, b_base + (cutlass.Int64(b_row_base + rr) * cutlass.Int64(K) + cutlass.Int64({k0_var} + cc)) * cutlass.Int64(2), cute.AddressSpace.gmem, assumed_align=16)")
                    w("g_bv = cute.make_tensor(g_bp, cute.make_layout((8,)))")
                    w("cute.copy(atom_g2s, g_bv, s_bv)")
            w("else:")
            with w.block():
                w("for it in cutlass.range_constexpr(4):")
                with w.block():
                    w("vi = tid + cutlass.Int32(it * 256)")
                    w("rr = vi >> cutlass.Int32(3)")
                    w("cc = (vi & cutlass.Int32(7)) << cutlass.Int32(3)")
                    w(f"s_bv = cute.local_tile(sB[rr, None, {stage_var}], (8,), (cc >> cutlass.Int32(3),))")
                    w(f"if (col0 + rr < N) & ({k0_var} + cc < K):")
                    with w.block():
                        w(f"g_bp = cute.make_ptr(cutlass.BFloat16, b_base + (cutlass.Int64(b_row_base + rr) * cutlass.Int64(K) + cutlass.Int64({k0_var} + cc)) * cutlass.Int64(2), cute.AddressSpace.gmem, assumed_align=16)")
                        w("g_bv = cute.make_tensor(g_bp, cute.make_layout((8,)))")
                        w("cute.copy(atom_g2s, g_bv, s_bv)")
                    w("else:")
                    with w.block():
                        w("s_bv.fill(cutlass.BFloat16(0.0))")
        else:
            # var_m_nn: B is [E*K, N] contiguous along N -> COL_MAJOR sB[N, K, stages] directly via cp.async!
            w("b_row_base = e * K")
            w(f"if full_b & ({k0_var} + cutlass.Int32(64) <= K):")
            with w.block():
                w("for it in cutlass.range_constexpr(4):")
                with w.block():
                    w("vi = tid + cutlass.Int32(it * 256)")
                    w("rk = vi >> cutlass.Int32(4)")
                    w("rn = (vi & cutlass.Int32(15)) << cutlass.Int32(3)")
                    w(f"s_bv = cute.local_tile(sB[None, rk, {stage_var}], (8,), (rn >> cutlass.Int32(3),))")
                    w(f"g_bp = cute.make_ptr(cutlass.BFloat16, b_base + (cutlass.Int64(b_row_base + {k0_var} + rk) * cutlass.Int64(N) + cutlass.Int64(col0 + rn)) * cutlass.Int64(2), cute.AddressSpace.gmem, assumed_align=16)")
                    w("g_bv = cute.make_tensor(g_bp, cute.make_layout((8,)))")
                    w("cute.copy(atom_g2s, g_bv, s_bv)")
            w("else:")
            with w.block():
                w("for it in cutlass.range_constexpr(4):")
                with w.block():
                    w("vi = tid + cutlass.Int32(it * 256)")
                    w("rk = vi >> cutlass.Int32(4)")
                    w("rn = (vi & cutlass.Int32(15)) << cutlass.Int32(3)")
                    w(f"s_bv = cute.local_tile(sB[None, rk, {stage_var}], (8,), (rn >> cutlass.Int32(3),))")
                    w(f"if ({k0_var} + rk < K) & (col0 + rn < N):")
                    with w.block():
                        w(f"g_bp = cute.make_ptr(cutlass.BFloat16, b_base + (cutlass.Int64(b_row_base + {k0_var} + rk) * cutlass.Int64(N) + cutlass.Int64(col0 + rn)) * cutlass.Int64(2), cute.AddressSpace.gmem, assumed_align=16)")
                        w("g_bv = cute.make_tensor(g_bp, cute.make_layout((8,)))")
                        w("cute.copy(atom_g2s, g_bv, s_bv)")
                    w("else:")
                    with w.block():
                        w("s_bv.fill(cutlass.BFloat16(0.0))")
    else:
        # var_k: A [TK, M] & B [TK, N] -> COL_MAJOR sA[128, 64, stages], sB[128, 64, stages] directly via cp.async!
        w(f"if full_a & ({k0_var} + cutlass.Int32(64) <= k_len):")
        with w.block():
            w("for it in cutlass.range_constexpr(4):")
            with w.block():
                w("vi = tid + cutlass.Int32(it * 256)")
                w("rk = vi >> cutlass.Int32(4)")
                w("rm = (vi & cutlass.Int32(15)) << cutlass.Int32(3)")
                w(f"s_av = cute.local_tile(sA[None, rk, {stage_var}], (8,), (rm >> cutlass.Int32(3),))")
                w(f"g_ap = cute.make_ptr(cutlass.BFloat16, a_base + (cutlass.Int64(k_start + {k0_var} + rk) * cutlass.Int64(M) + cutlass.Int64(m0 + rm)) * cutlass.Int64(2), cute.AddressSpace.gmem, assumed_align=16)")
                w("g_av = cute.make_tensor(g_ap, cute.make_layout((8,)))")
                w("cute.copy(atom_g2s, g_av, s_av)")
        w("else:")
        with w.block():
            w("for it in cutlass.range_constexpr(4):")
            with w.block():
                w("vi = tid + cutlass.Int32(it * 256)")
                w("rk = vi >> cutlass.Int32(4)")
                w("rm = (vi & cutlass.Int32(15)) << cutlass.Int32(3)")
                w(f"s_av = cute.local_tile(sA[None, rk, {stage_var}], (8,), (rm >> cutlass.Int32(3),))")
                w(f"if ({k0_var} + rk < k_len) & (m0 + rm < M):")
                with w.block():
                    w(f"g_ap = cute.make_ptr(cutlass.BFloat16, a_base + (cutlass.Int64(k_start + {k0_var} + rk) * cutlass.Int64(M) + cutlass.Int64(m0 + rm)) * cutlass.Int64(2), cute.AddressSpace.gmem, assumed_align=16)")
                    w("g_av = cute.make_tensor(g_ap, cute.make_layout((8,)))")
                    w("cute.copy(atom_g2s, g_av, s_av)")
                w("else:")
                with w.block():
                    w("s_av.fill(cutlass.BFloat16(0.0))")
        w(f"if full_b & ({k0_var} + cutlass.Int32(64) <= k_len):")
        with w.block():
            w("for it in cutlass.range_constexpr(4):")
            with w.block():
                w("vi = tid + cutlass.Int32(it * 256)")
                w("rk = vi >> cutlass.Int32(4)")
                w("rn = (vi & cutlass.Int32(15)) << cutlass.Int32(3)")
                w(f"s_bv = cute.local_tile(sB[None, rk, {stage_var}], (8,), (rn >> cutlass.Int32(3),))")
                w(f"g_bp = cute.make_ptr(cutlass.BFloat16, b_base + (cutlass.Int64(k_start + {k0_var} + rk) * cutlass.Int64(N) + cutlass.Int64(n0 + rn)) * cutlass.Int64(2), cute.AddressSpace.gmem, assumed_align=16)")
                w("g_bv = cute.make_tensor(g_bp, cute.make_layout((8,)))")
                w("cute.copy(atom_g2s, g_bv, s_bv)")
        w("else:")
        with w.block():
            w("for it in cutlass.range_constexpr(4):")
            with w.block():
                w("vi = tid + cutlass.Int32(it * 256)")
                w("rk = vi >> cutlass.Int32(4)")
                w("rn = (vi & cutlass.Int32(15)) << cutlass.Int32(3)")
                w(f"s_bv = cute.local_tile(sB[None, rk, {stage_var}], (8,), (rn >> cutlass.Int32(3),))")
                w(f"if ({k0_var} + rk < k_len) & (n0 + rn < N):")
                with w.block():
                    w(f"g_bp = cute.make_ptr(cutlass.BFloat16, b_base + (cutlass.Int64(k_start + {k0_var} + rk) * cutlass.Int64(N) + cutlass.Int64(n0 + rn)) * cutlass.Int64(2), cute.AddressSpace.gmem, assumed_align=16)")
                    w("g_bv = cute.make_tensor(g_bp, cute.make_layout((8,)))")
                    w("cute.copy(atom_g2s, g_bv, s_bv)")
                w("else:")
                with w.block():
                    w("s_bv.fill(cutlass.BFloat16(0.0))")
def _emit_load_stage_mx8_var_m(w, *, stage_var, k0_var):
    """Emit 128-bit ``cp.async`` G2S tile loads + vectorized 32-bit E8M0 scale loads for MXFP8 var_m (128x128x128)."""
    w(f"if full_a & ({k0_var} + cutlass.Int32(128) <= K):")
    with w.block():
        w("for it in cutlass.range_constexpr(8):")
        with w.block():
            w("vi = tid + cutlass.Int32(it * 128)")
            w("rr = vi >> cutlass.Int32(3)")
            w("cc = (vi & cutlass.Int32(7)) << cutlass.Int32(4)")
            w(f"s_av = cute.local_tile(sA[rr, None, {stage_var}], (16,), (cc >> cutlass.Int32(4),))")
            w(f"g_ap = cute.make_ptr(cutlass.Float8E4M3FN, a_base + cutlass.Int64(m_start + row0 + rr) * cutlass.Int64(K) + cutlass.Int64({k0_var} + cc), cute.AddressSpace.gmem, assumed_align=16)")
            w("g_av = cute.make_tensor(g_ap, cute.make_layout((16,)))")
            w("cute.copy(atom_g2s, g_av, s_av)")
    w("else:")
    with w.block():
        w("for it in cutlass.range_constexpr(8):")
        with w.block():
            w("vi = tid + cutlass.Int32(it * 128)")
            w("rr = vi >> cutlass.Int32(3)")
            w("cc = (vi & cutlass.Int32(7)) << cutlass.Int32(4)")
            w(f"s_av = cute.local_tile(sA[rr, None, {stage_var}], (16,), (cc >> cutlass.Int32(4),))")
            w(f"if (row0 + rr < m_e) & ({k0_var} + cc < K):")
            with w.block():
                w(f"g_ap = cute.make_ptr(cutlass.Float8E4M3FN, a_base + cutlass.Int64(m_start + row0 + rr) * cutlass.Int64(K) + cutlass.Int64({k0_var} + cc), cute.AddressSpace.gmem, assumed_align=16)")
                w("g_av = cute.make_tensor(g_ap, cute.make_layout((16,)))")
                w("cute.copy(atom_g2s, g_av, s_av)")
            w("else:")
            with w.block():
                w("s_av.fill(cutlass.Float8E4M3FN(0.0))")
    w("b_row_base = e * N + col0")
    w(f"if full_b & ({k0_var} + cutlass.Int32(128) <= K):")
    with w.block():
        w("for it in cutlass.range_constexpr(8):")
        with w.block():
            w("vi = tid + cutlass.Int32(it * 128)")
            w("rr = vi >> cutlass.Int32(3)")
            w("cc = (vi & cutlass.Int32(7)) << cutlass.Int32(4)")
            w(f"s_bv = cute.local_tile(sB[rr, None, {stage_var}], (16,), (cc >> cutlass.Int32(4),))")
            w(f"g_bp = cute.make_ptr(cutlass.Float8E4M3FN, b_base + cutlass.Int64(b_row_base + rr) * cutlass.Int64(K) + cutlass.Int64({k0_var} + cc), cute.AddressSpace.gmem, assumed_align=16)")
            w("g_bv = cute.make_tensor(g_bp, cute.make_layout((16,)))")
            w("cute.copy(atom_g2s, g_bv, s_bv)")
    w("else:")
    with w.block():
        w("for it in cutlass.range_constexpr(8):")
        with w.block():
            w("vi = tid + cutlass.Int32(it * 128)")
            w("rr = vi >> cutlass.Int32(3)")
            w("cc = (vi & cutlass.Int32(7)) << cutlass.Int32(4)")
            w(f"s_bv = cute.local_tile(sB[rr, None, {stage_var}], (16,), (cc >> cutlass.Int32(4),))")
            w(f"if (col0 + rr < N) & ({k0_var} + cc < K):")
            with w.block():
                w(f"g_bp = cute.make_ptr(cutlass.Float8E4M3FN, b_base + cutlass.Int64(b_row_base + rr) * cutlass.Int64(K) + cutlass.Int64({k0_var} + cc), cute.AddressSpace.gmem, assumed_align=16)")
                w("g_bv = cute.make_tensor(g_bp, cute.make_layout((16,)))")
                w("cute.copy(atom_g2s, g_bv, s_bv)")
            w("else:")
            with w.block():
                w("s_bv.fill(cutlass.Float8E4M3FN(0.0))")
    # E8M0 scales: vectorized 32-bit load/store (4 bytes/thread) when ks is 4-aligned & full K-tile
    w(f"sf_widx = {stage_var} * cutlass.Int32(128) + sf_woff")
    w(f"kb0 = {k0_var} >> cutlass.Int32(5)")
    w("if ks_aligned4 & (kb0 + cutlass.Int32(4) <= ks):")
    with w.block():
        w("sa_w = cutlass.Uint32(0x7F7F7F7F)")
        w("if row0 + tid < m_e:")
        with w.block():
            w("sa_w = a_sf_u32[(m_start + row0 + tid) * ks4 + (kb0 >> cutlass.Int32(2))]")
        w("sA_sf_u32[sf_widx] = sa_w")
        w("sb_w = cutlass.Uint32(0x7F7F7F7F)")
        w("if col0 + tid < N:")
        with w.block():
            w("sb_w = b_sf_u32[(b_row_base + tid) * ks4 + (kb0 >> cutlass.Int32(2))]")
        w("sB_sf_u32[sf_widx] = sb_w")
    w("else:")
    with w.block():
        w(f"sf_base = {stage_var} * cutlass.Int32(512) + sf_off")
        w("for kb in cutlass.range_constexpr(4):")
        with w.block():
            w("sa_v = cutlass.Uint8(127)")
            w("if (row0 + tid < m_e) & (kb0 + cutlass.Int32(kb) < ks):")
            with w.block():
                w("sa_v = a_sf[m_start + row0 + tid, kb0 + cutlass.Int32(kb)]")
            w("sA_sf_u8[sf_base + cutlass.Int32(kb)] = sa_v")
            w("sb_v = cutlass.Uint8(127)")
            w("if (col0 + tid < N) & (kb0 + cutlass.Int32(kb) < ks):")
            with w.block():
                w("sb_v = b_sf[b_row_base + tid, kb0 + cutlass.Int32(kb)]")
            w("sB_sf_u8[sf_base + cutlass.Int32(kb)] = sb_v")
def _emit_epilogue_store(w, *, mode, act, bM, bN, threads, has_pre, y_name, use_async=False):
    """Zero-extra-SMEM coalesced 128-bit BF16 epilogue store via aliased ``sC`` (0 OOB writes)."""
    if use_async:
        w("cute.arch.cp_async_wait_group(0)")
    w("cute.arch.sync_threads()")
    w("for idx_e in cutlass.range_constexpr(cute.size(acc)):")
    with w.block():
        w("cr = tCc[idx_e]")
        w("sC[cutlass.Int32(cr[0]), cutlass.Int32(cr[1])] = acc[idx_e].to(cutlass.BFloat16)")
    w("cute.arch.sync_threads()")

    # Coalesced 128-bit (8 BF16) global stores: (bM * (bN // 8)) // threads vectors/thread
    vecs_per_thr = (bM * (bN // 8)) // threads
    n_vecs_per_row = bN // 8
    n_shift = 4 if n_vecs_per_row == 16 else 3
    n_mask = n_vecs_per_row - 1
    w("r_ep = cute.make_rmem_tensor((8,), cutlass.BFloat16)")
    if act == "relu2":
        w("r_act = cute.make_rmem_tensor((8,), cutlass.BFloat16)")
    w(f"for it in cutlass.range_constexpr({vecs_per_thr}):")
    with w.block():
        w(f"vi = tid + cutlass.Int32(it * {threads})")
        w(f"rr = vi >> cutlass.Int32({n_shift})")
        w(f"cc = (vi & cutlass.Int32({n_mask})) << cutlass.Int32(3)")
        if mode in ("var_m", "var_m_nn"):
            w("if (row0 + rr < m_e) & (col0 + cc < N):")
            with w.block():
                w("s_ev = cute.local_tile(sC[rr, None], (8,), (cc >> cutlass.Int32(3),))")
                w("cute.autovec_copy(s_ev, r_ep)")
                if act == "relu2":
                    if has_pre:
                        w("g_pv = cute.local_tile(pre[m_start + row0 + rr, None], (8,), ((col0 + cc) >> cutlass.Int32(3),))")
                        w("cute.autovec_copy(r_ep, g_pv)")
                    w("for j in cutlass.range_constexpr(8):")
                    with w.block():
                        w("vf_r = cutlass.Float32(r_ep[j])")
                        w("vr = cutlass.select_(vf_r > cutlass.Float32(0.0), vf_r, cutlass.Float32(0.0))")
                        w("r_act[j] = (vr * vr).to(cutlass.BFloat16)")
                    w(f"g_yv = cute.local_tile({y_name}[m_start + row0 + rr, None], (8,), ((col0 + cc) >> cutlass.Int32(3),))")
                    w("cute.autovec_copy(r_act, g_yv)")
                else:
                    w(f"g_yv = cute.local_tile({y_name}[m_start + row0 + rr, None], (8,), ((col0 + cc) >> cutlass.Int32(3),))")
                    w("cute.autovec_copy(r_ep, g_yv)")
        else:
            w("if (m0 + rr < M) & (n0 + cc < N):")
            with w.block():
                w("s_ev = cute.local_tile(sC[rr, None], (8,), (cc >> cutlass.Int32(3),))")
                w("cute.autovec_copy(s_ev, r_ep)")
                w(f"g_yv = cute.local_tile({y_name}[e * M + m0 + rr, None], (8,), ((n0 + cc) >> cutlass.Int32(3),))")
                w("cute.autovec_copy(r_ep, g_yv)")
    w("cute.arch.sync_threads()")
def _emit_mma_kblocks(w, *, mx8, stage_var, pipe_reg=True):
    """Emit all 4 K-blocks of SM120 warp-level MMA on ``stage_var`` (with register prefetch)."""
    if pipe_reg and not mx8:
        w(f"cute.copy(copy_a, tCsa_p[None, None, 0, {stage_var}], tCra_v[None, None, 0])")
        w(f"cute.copy(copy_b, tCsb_p[None, None, 0, {stage_var}], tCrb_v[None, None, 0])")
        w("for kb in cutlass.range_constexpr(4):")
        with w.block():
            w("if cutlass.const_expr(kb < 3):")
            with w.block():
                w(f"cute.copy(copy_a, tCsa_p[None, None, kb + 1, {stage_var}], tCra_v[None, None, kb + 1])")
                w(f"cute.copy(copy_b, tCsb_p[None, None, kb + 1, {stage_var}], tCrb_v[None, None, kb + 1])")
            w("cute.gemm(tiled_mma, acc, tCrA[None, None, kb], tCrB[None, None, kb], acc)")
    elif mx8:
        w(f"cute.copy(copy_a, tCsa_p[None, None, 0, {stage_var}], tCra_v[None, None, 0])")
        w(f"cute.copy(copy_b, tCsb_p[None, None, 0, {stage_var}], tCrb_v[None, None, 0])")
        w(f"cute.copy(copy_asf, tCsa_sf_p[None, None, 0, {stage_var}], tCra_sf_v[None, None, 0])")
        w(f"cute.copy(copy_bsf, tCsb_sf_p[None, None, 0, {stage_var}], tCrb_sf_v[None, None, 0])")
        w("for kb in cutlass.range_constexpr(4):")
        with w.block():
            w("if cutlass.const_expr(kb < 3):")
            with w.block():
                w(f"cute.copy(copy_a, tCsa_p[None, None, kb + 1, {stage_var}], tCra_v[None, None, kb + 1])")
                w(f"cute.copy(copy_b, tCsb_p[None, None, kb + 1, {stage_var}], tCrb_v[None, None, kb + 1])")
                w(f"cute.copy(copy_asf, tCsa_sf_p[None, None, kb + 1, {stage_var}], tCra_sf_v[None, None, kb + 1])")
                w(f"cute.copy(copy_bsf, tCsb_sf_p[None, None, kb + 1, {stage_var}], tCrb_sf_v[None, None, kb + 1])")
            w("cute.gemm(tiled_mma, acc, [tCrA[None, None, kb], tCrA_sf[None, None, kb]], "
              "[tCrB[None, None, kb], tCrB_sf[None, None, kb]], acc)")
    else:
        w("for kb in cutlass.range_constexpr(4):")
        with w.block():
            w(f"cute.copy(copy_a, tCsa_p[None, None, kb, {stage_var}], tCra_v[None, None, kb])")
            w(f"cute.copy(copy_b, tCsb_p[None, None, kb, {stage_var}], tCrb_v[None, None, kb])")
            w("cute.gemm(tiled_mma, acc, tCrA[None, None, kb], tCrB[None, None, kb], acc)")
def emit_grouped_gemm(w, prog, plan, tensors, scalars):
    if str(plan.get("mma_op", "")).startswith("tcgen05."):
        from ..sm10x.grouped import emit_tcgen05_grouped_gemm
        emit_tcgen05_grouped_gemm(w, prog, plan, tensors, scalars)
        return

    # Static Tcgen05Spec verification (SMEM capacity, threads, PDL, pipeline stages, BFS interleavings)
    spec = build_grouped_gemm_spec(prog, plan)
    spec.verify(stage_cap=None)

    node, outs = _gg_node(prog)
    mode, act, mx8 = node.attr
    bM, bN, bK = plan["grouped_gemm.tile_mnk"]
    T = spec.total_threads
    stages = spec.channels[0].stages
    swizzle = int(plan["grouped_gemm.swizzle"])
    use_pdl = spec.pdl_enabled
    max_ctas = plan["grouped_gemm.max_ctas"]
    has_pre = "pre" in outs
    y_name = outs["y"].name

    use_async = (not mx8) or (mode == "var_m")
    a_trans = (not mx8) and (mode == "var_k")
    b_trans = (not mx8) and (mode in ("var_m_nn", "var_k"))
    elem_bytes = 1 if mx8 else 2
    a_smem_bytes = bM * bK * stages * elem_bytes
    b_smem_bytes = bN * bK * stages * elem_bytes
    c_smem_bytes = bM * (bN + 8) * 2
    buf_bytes = max(a_smem_bytes + b_smem_bytes, c_smem_bytes)

    w("import cutlass.utils as utils")
    w("import cutlass.utils.blackwell_helpers as sm120_utils")
    w("import cutlass.utils.blockscaled_layout as blockscaled_utils")
    w("import cutlass.utils.hopper_helpers as sm90_utils")
    w("")
    w(f"bM, bN, bK = {bM}, {bN}, {bK}")
    w(f"STAGES = {stages}")
    w(f"SWIZZLE = {swizzle}")
    w(f"MAX_GROUPS = {MAX_GROUPS}")
    w("MAX_ACTIVE_CLUSTERS = cutlass.Int32(0)")
    w(f"A_SMEM_BYTES = {a_smem_bytes}")
    w(f"SMEM_BUF_BYTES = {buf_bytes}")
    w("")
    w("def make_kernel(allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        if mx8:
            sig = "a: cute.Tensor, a_sf: cute.Tensor, b: cute.Tensor, b_sf: cute.Tensor, offsets: cute.Tensor"
        else:
            sig = "a: cute.Tensor, b: cute.Tensor, offsets: cute.Tensor"
        if has_pre:
            sig += ", pre: cute.Tensor"
        sig += f", {y_name}: cute.Tensor"
        sig += ", tiled_mma: cute.TiledMma, a_smem_layout: cute.ComposedLayout, b_smem_layout: cute.ComposedLayout"
        if mx8:
            sig += ", sfa_smem_layout: cute.Layout, sfb_smem_layout: cute.Layout"
        w(f"def k_grouped({sig}):")
        with w.block():
            w("tid, _, _ = cute.arch.thread_idx()")
            w("bidx, _, _ = cute.arch.block_idx()")
            w("gdim, _, _ = cute.arch.grid_dim()")
            if use_pdl:
                w("cute.arch.griddepcontrol_wait()")
            w("E = cute.size(offsets, mode=[0]) - cutlass.Int32(1)")
            if mode in ("var_m", "var_m_nn"):
                w("K = cute.size(a, mode=[1])")
                w(f"N = cute.size({y_name}, mode=[1])")
                w("n_tiles = (N + cutlass.Int32(bN - 1)) // cutlass.Int32(bN)")
                if mx8:
                    w("ks = cute.size(a_sf, mode=[1])")
                    w("ks4 = ks >> cutlass.Int32(2)")
                    w("ks_aligned4 = (ks & cutlass.Int32(3)) == cutlass.Int32(0)")
                    w("a_sf_u32 = cute.make_tensor(cute.recast_ptr(a_sf.iterator, dtype=cutlass.Uint32), "
                      "cute.make_layout((cute.size(a_sf, mode=[0]) * ks4,)))")
                    w("b_sf_u32 = cute.make_tensor(cute.recast_ptr(b_sf.iterator, dtype=cutlass.Uint32), "
                      "cute.make_layout((cute.size(b_sf, mode=[0]) * ks4,)))")
            else:
                w("M = cute.size(a, mode=[1])")
                w("N = cute.size(b, mode=[1])")
                w("m_tiles = (M + cutlass.Int32(bM - 1)) // cutlass.Int32(bM)")
                w("n_tiles = (N + cutlass.Int32(bN - 1)) // cutlass.Int32(bN)")
                w("mn_tiles = m_tiles * n_tiles")
            w("smem = cutlass.memory.SmemAllocator()")
            w("sBuf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((SMEM_BUF_BYTES,)), byte_alignment=128)")
            elem_t = "cutlass.Float8E4M3FN" if mx8 else "cutlass.BFloat16"
            w(f"pA = cute.recast_ptr(sBuf.iterator, dtype={elem_t})")
            w(f"pB = cute.recast_ptr(sBuf.iterator + A_SMEM_BYTES, dtype={elem_t})")
            w("sA = cute.make_tensor(cute.recast_ptr(pA, a_smem_layout.inner), a_smem_layout.outer)")
            w("sB = cute.make_tensor(cute.recast_ptr(pB, b_smem_layout.inner), b_smem_layout.outer)")
            w("sC = cute.make_tensor(cute.recast_ptr(sBuf.iterator, dtype=cutlass.BFloat16), "
              "cute.make_layout((bM, bN), stride=(bN + 8, 1)))")
            if mx8:
                w("sA_sf = smem.allocate_tensor(cutlass.Float8E8M0FNU, sfa_smem_layout, byte_alignment=128)")
                w("sB_sf = smem.allocate_tensor(cutlass.Float8E8M0FNU, sfb_smem_layout, byte_alignment=128)")
                w(f"sA_sf_u8 = cute.make_tensor(cute.recast_ptr(sA_sf.iterator, dtype=cutlass.Uint8), cute.make_layout(({512 * stages},)))")
                w(f"sB_sf_u8 = cute.make_tensor(cute.recast_ptr(sB_sf.iterator, dtype=cutlass.Uint8), cute.make_layout(({512 * stages},)))")
                w(f"sA_sf_u32 = cute.make_tensor(cute.recast_ptr(sA_sf.iterator, dtype=cutlass.Uint32), cute.make_layout(({128 * stages},)))")
                w(f"sB_sf_u32 = cute.make_tensor(cute.recast_ptr(sB_sf.iterator, dtype=cutlass.Uint32), cute.make_layout(({128 * stages},)))")
                w("sf_off = ((tid & cutlass.Int32(31)) << cutlass.Int32(4)) + ((tid >> cutlass.Int32(5)) << cutlass.Int32(2))")
                w("sf_woff = sf_off >> cutlass.Int32(2)")
            w("sOff = smem.allocate_tensor(cutlass.Int32, cute.make_layout((MAX_GROUPS + 1,)), byte_alignment=16)")
            if mode in ("var_m", "var_m_nn"):
                w("sTileOff = smem.allocate_tensor(cutlass.Int32, cute.make_layout((MAX_GROUPS + 1,)), byte_alignment=16)")
            w("# 1. Load device offsets[0..E] into SMEM once per CTA")
            w("i_o = tid")
            w("while i_o <= E:")
            with w.block():
                w("sOff[i_o] = offsets[i_o]")
                w(f"i_o = i_o + cutlass.Int32({T})")
            w("cute.arch.sync_threads()")
            emit_grouped_tile_prefix(w, mode=mode, tid_var="tid", zero_expr="0")

            if use_async:
                w("a_base = a.iterator.toint()")
                w("b_base = b.iterator.toint()")
                w(f"atom_g2s = cute.make_copy_atom("
                  f"cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL), "
                  f"{elem_t}, num_bits_per_copy=128)")
            w("thr_mma = tiled_mma.get_slice(tid)")
            w("tCsA = thr_mma.partition_A(sA)")
            w("tCsB = thr_mma.partition_B(sB)")
            w("tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])")
            w("tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])")
            w("acc_id = cute.make_identity_tensor((bM, bN))")
            w("tCc = thr_mma.partition_C(acc_id)")
            w("acc = cute.make_rmem_tensor(tCc.shape, cutlass.Float32)")
            if mx8:
                w("tCrA_sf0 = sm120_utils.partition_fragment_SFA(sA_sf[None, None, 0], thr_mma, tid)")
                w("tCrB_sf0 = sm120_utils.partition_fragment_SFB(sB_sf[None, None, 0], thr_mma, tid)")
                w("tCrA_sf = cute.group_modes(tCrA_sf0, 2, cute.rank(tCrA_sf0))")
                w("tCrB_sf = cute.group_modes(tCrB_sf0, 2, cute.rank(tCrB_sf0))")
                w("atom_a = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.Float8E4M3FN)")
                w("atom_b = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.Float8E4M3FN)")
                w("atom_asf = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Float8E8M0FNU)")
                w("atom_bsf = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Float8E8M0FNU)")
                w("copy_a = cute.make_tiled_copy_A(atom_a, tiled_mma)")
                w("copy_b = cute.make_tiled_copy_B(atom_b, tiled_mma)")
                w("copy_asf = cute.make_tiled_copy(atom_asf, sm120_utils.get_layoutSFA_TV(tiled_mma), "
                  "(cute.size(tiled_mma.permutation_mnk[0]), cute.size(tiled_mma.permutation_mnk[2])))")
                w("copy_bsf = cute.make_tiled_copy(atom_bsf, sm120_utils.get_layoutSFB_TV(tiled_mma), "
                  "(cute.size(tiled_mma.permutation_mnk[1]), cute.size(tiled_mma.permutation_mnk[2])))")
                w("thr_a = copy_a.get_slice(tid)")
                w("thr_b = copy_b.get_slice(tid)")
                w("thr_asf = copy_asf.get_slice(tid)")
                w("thr_bsf = copy_bsf.get_slice(tid)")
                w("tCsa_p = thr_a.partition_S(sA)")
                w("tCsb_p = thr_b.partition_S(sB)")
                w("tCsa_sf_p = cute.filter_zeros(thr_asf.partition_S(sA_sf))")
                w("tCsb_sf_p = cute.filter_zeros(thr_bsf.partition_S(sB_sf))")
                w("tCra_v = thr_a.retile(tCrA)")
                w("tCrb_v = thr_b.retile(tCrB)")
                w("tCra_sf_v = cute.filter_zeros(thr_asf.retile(tCrA_sf))")
                w("tCrb_sf_v = cute.filter_zeros(thr_bsf.retile(tCrB_sf))")
            else:
                w(f"atom_a = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp({a_trans!r}, 4), cutlass.BFloat16)")
                w(f"atom_b = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp({b_trans!r}, 4), cutlass.BFloat16)")
                w("copy_a = cute.make_tiled_copy_A(atom_a, tiled_mma)")
                w("copy_b = cute.make_tiled_copy_B(atom_b, tiled_mma)")
                w("thr_a = copy_a.get_slice(tid)")
                w("thr_b = copy_b.get_slice(tid)")
                w("tCsa_p = thr_a.partition_S(sA)")
                w("tCsb_p = thr_b.partition_S(sB)")
                w("tCra_v = thr_a.retile(tCrA)")
                w("tCrb_v = thr_b.retile(tCrB)")

            # Persistent work loop across all expert tiles
            w("tile_id = bidx")
            w("while tile_id < total_tiles:")
            with w.block():
                emit_grouped_tile_decode(
                    w, mode=mode, swizzle=swizzle, emit_full_flags=True, emit_comment=True,
                )

                w("acc.fill(0.0)")
                if use_async and stages == 3:
                    # Statically unrolled 3-stage cp.async pipeline (stages 0, 1, 2):
                    # zero inner-loop tail branches, exact static stage ages for fence_lint,
                    # wait_group(1) overlaps 2 in-flight global prefetches with Tensor Core MMA!
                    def _wg(n):
                        w("if cutlass.const_expr(not allow_racy):")
                        with w.block():
                            w(f"cute.arch.cp_async_wait_group({n})")
                        w("cute.arch.sync_threads()")

                    w("k_tiles = (k_len + cutlass.Int32(bK - 1)) // cutlass.Int32(bK)")
                    w("if k_tiles == cutlass.Int32(1):")
                    with w.block():
                        w("k0_s = cutlass.Int32(0)")
                        _emit_load_stage_bf16(w, mode=mode, stage_var="0", k0_var="k0_s")
                        w("cute.arch.cp_async_commit_group()")
                        _wg(0)
                        _emit_mma_kblocks(w, mx8=False, stage_var="0", pipe_reg=True)
                    w("elif k_tiles >= cutlass.Int32(2):")
                    with w.block():
                        w("k0_p0 = cutlass.Int32(0)")
                        _emit_load_stage_bf16(w, mode=mode, stage_var="0", k0_var="k0_p0")
                        w("cute.arch.cp_async_commit_group()")
                        w("k0_p1 = cutlass.Int32(bK)")
                        _emit_load_stage_bf16(w, mode=mode, stage_var="1", k0_var="k0_p1")
                        w("cute.arch.cp_async_commit_group()")
                        w("kt = cutlass.Int32(0)")
                        w("while kt + cutlass.Int32(4) < k_tiles:")
                        with w.block():
                            _wg(1)
                            w("k0_n2 = (kt + cutlass.Int32(2)) * cutlass.Int32(bK)")
                            _emit_load_stage_bf16(w, mode=mode, stage_var="2", k0_var="k0_n2")
                            w("cute.arch.cp_async_commit_group()")
                            _emit_mma_kblocks(w, mx8=False, stage_var="0", pipe_reg=True)

                            _wg(1)
                            w("k0_n3 = (kt + cutlass.Int32(3)) * cutlass.Int32(bK)")
                            _emit_load_stage_bf16(w, mode=mode, stage_var="0", k0_var="k0_n3")
                            w("cute.arch.cp_async_commit_group()")
                            _emit_mma_kblocks(w, mx8=False, stage_var="1", pipe_reg=True)

                            _wg(1)
                            w("k0_n4 = (kt + cutlass.Int32(4)) * cutlass.Int32(bK)")
                            _emit_load_stage_bf16(w, mode=mode, stage_var="1", k0_var="k0_n4")
                            w("cute.arch.cp_async_commit_group()")
                            _emit_mma_kblocks(w, mx8=False, stage_var="2", pipe_reg=True)

                            w("kt = kt + cutlass.Int32(3)")
                        w("rem_k = k_tiles - kt")
                        w("if rem_k == cutlass.Int32(2):")
                        with w.block():
                            _wg(1)
                            _emit_mma_kblocks(w, mx8=False, stage_var="0", pipe_reg=True)
                            _wg(0)
                            _emit_mma_kblocks(w, mx8=False, stage_var="1", pipe_reg=True)
                        w("elif rem_k == cutlass.Int32(3):")
                        with w.block():
                            _wg(1)
                            w("k0_e2 = (kt + cutlass.Int32(2)) * cutlass.Int32(bK)")
                            _emit_load_stage_bf16(w, mode=mode, stage_var="2", k0_var="k0_e2")
                            w("cute.arch.cp_async_commit_group()")
                            _emit_mma_kblocks(w, mx8=False, stage_var="0", pipe_reg=True)
                            _wg(1)
                            _emit_mma_kblocks(w, mx8=False, stage_var="1", pipe_reg=True)
                            _wg(0)
                            _emit_mma_kblocks(w, mx8=False, stage_var="2", pipe_reg=True)
                        w("else:")
                        with w.block():
                            _wg(1)
                            w("k0_f2 = (kt + cutlass.Int32(2)) * cutlass.Int32(bK)")
                            _emit_load_stage_bf16(w, mode=mode, stage_var="2", k0_var="k0_f2")
                            w("cute.arch.cp_async_commit_group()")
                            _emit_mma_kblocks(w, mx8=False, stage_var="0", pipe_reg=True)
                            _wg(1)
                            w("k0_f3 = (kt + cutlass.Int32(3)) * cutlass.Int32(bK)")
                            _emit_load_stage_bf16(w, mode=mode, stage_var="0", k0_var="k0_f3")
                            w("cute.arch.cp_async_commit_group()")
                            _emit_mma_kblocks(w, mx8=False, stage_var="1", pipe_reg=True)
                            _wg(1)
                            _emit_mma_kblocks(w, mx8=False, stage_var="2", pipe_reg=True)
                            _wg(0)
                            _emit_mma_kblocks(w, mx8=False, stage_var="0", pipe_reg=True)
                elif use_async:
                    w("k_tiles = (k_len + cutlass.Int32(bK - 1)) // cutlass.Int32(bK)")
                    w("if k_tiles > cutlass.Int32(0):")
                    with w.block():
                        # Statically unrolled 2-stage cp.async double-buffer (stage 0 & stage 1)
                        w("k0_p = cutlass.Int32(0)")
                        if mx8:
                            _emit_load_stage_mx8_var_m(w, stage_var="0", k0_var="k0_p")
                        else:
                            _emit_load_stage_bf16(w, mode=mode, stage_var="0", k0_var="k0_p")
                        w("cute.arch.cp_async_commit_group()")
                        w("kt = cutlass.Int32(0)")
                        w("while kt < k_tiles:")
                        with w.block():
                            # --- Even K-tile (read stage 0, prefetch stage 1) ---
                            w("if cutlass.const_expr(not allow_racy):")
                            with w.block():
                                w("cute.arch.cp_async_wait_group(0)")
                            w("cute.arch.sync_threads()")
                            w("if kt + cutlass.Int32(1) < k_tiles:")
                            with w.block():
                                w("k0_n1 = (kt + cutlass.Int32(1)) * cutlass.Int32(bK)")
                                if mx8:
                                    _emit_load_stage_mx8_var_m(w, stage_var="1", k0_var="k0_n1")
                                else:
                                    _emit_load_stage_bf16(w, mode=mode, stage_var="1", k0_var="k0_n1")
                                w("cute.arch.cp_async_commit_group()")
                            _emit_mma_kblocks(w, mx8=mx8, stage_var="0", pipe_reg=True)
                            # --- Odd K-tile (read stage 1, prefetch stage 0) ---
                            w("if kt + cutlass.Int32(1) < k_tiles:")
                            with w.block():
                                w("if cutlass.const_expr(not allow_racy):")
                                with w.block():
                                    w("cute.arch.cp_async_wait_group(0)")
                                w("cute.arch.sync_threads()")
                                w("if kt + cutlass.Int32(2) < k_tiles:")
                                with w.block():
                                    w("k0_n2 = (kt + cutlass.Int32(2)) * cutlass.Int32(bK)")
                                    if mx8:
                                        _emit_load_stage_mx8_var_m(w, stage_var="0", k0_var="k0_n2")
                                    else:
                                        _emit_load_stage_bf16(w, mode=mode, stage_var="0", k0_var="k0_n2")
                                    w("cute.arch.cp_async_commit_group()")
                                _emit_mma_kblocks(w, mx8=mx8, stage_var="1", pipe_reg=True)
                            w("kt = kt + cutlass.Int32(2)")
                else:
                    # MXFP8 var_k: A [TK, M], A_sf [TK//32, M], B [TK, N], B_sf [TK//32, N]; offsets[e] % 32 == 0
                    w("r_vec = cute.make_rmem_tensor((16,), cutlass.Float8E4M3FN)")
                    w("k0 = cutlass.Int32(0)")
                    w("while k0 < k_len:")
                    with w.block():
                        w("for it in cutlass.range_constexpr(8):")
                        with w.block():
                            w("vi = tid + cutlass.Int32(it * 128)")
                            w("rk = vi >> cutlass.Int32(3)")
                            w("rm = (vi & cutlass.Int32(7)) << cutlass.Int32(4)")
                            w("if (k0 + rk < k_len) & (m0 + rm + cutlass.Int32(16) <= M):")
                            with w.block():
                                w("g_v = cute.local_tile(a[k_start + k0 + rk, None], (16,), ((m0 + rm) >> cutlass.Int32(4),))")
                                w("cute.autovec_copy(g_v, r_vec)")
                            w("else:")
                            with w.block():
                                w("r_vec.fill(cutlass.Float8E4M3FN(0.0))")
                                w("if k0 + rk < k_len:")
                                with w.block():
                                    w("for j in cutlass.range_constexpr(16):")
                                    with w.block():
                                        w("if m0 + rm + cutlass.Int32(j) < M:")
                                        with w.block():
                                            w("r_vec[j] = a[k_start + k0 + rk, m0 + rm + cutlass.Int32(j)]")
                            w("for j in cutlass.range_constexpr(16):")
                            with w.block():
                                w("sA[rm + cutlass.Int32(j), rk, 0] = r_vec[j]")
                        w("for it in cutlass.range_constexpr(8):")
                        with w.block():
                            w("vi = tid + cutlass.Int32(it * 128)")
                            w("rk = vi >> cutlass.Int32(3)")
                            w("rn = (vi & cutlass.Int32(7)) << cutlass.Int32(4)")
                            w("if (k0 + rk < k_len) & (n0 + rn + cutlass.Int32(16) <= N):")
                            with w.block():
                                w("g_v = cute.local_tile(b[k_start + k0 + rk, None], (16,), ((n0 + rn) >> cutlass.Int32(4),))")
                                w("cute.autovec_copy(g_v, r_vec)")
                            w("else:")
                            with w.block():
                                w("r_vec.fill(cutlass.Float8E4M3FN(0.0))")
                                w("if k0 + rk < k_len:")
                                with w.block():
                                    w("for j in cutlass.range_constexpr(16):")
                                    with w.block():
                                        w("if n0 + rn + cutlass.Int32(j) < N:")
                                        with w.block():
                                            w("r_vec[j] = b[k_start + k0 + rk, n0 + rn + cutlass.Int32(j)]")
                            w("for j in cutlass.range_constexpr(16):")
                            with w.block():
                                w("sB[rn + cutlass.Int32(j), rk, 0] = r_vec[j]")
                        w("kb_start = (k_start + k0) >> cutlass.Int32(5)")
                        w("kb_end = (k_start + k_len + cutlass.Int32(31)) >> cutlass.Int32(5)")
                        w("for kb in cutlass.range_constexpr(4):")
                        with w.block():
                            w("sa_v = cutlass.Uint8(127)")
                            w("if (m0 + tid < M) & (kb_start + cutlass.Int32(kb) < kb_end):")
                            with w.block():
                                w("sa_v = a_sf[kb_start + cutlass.Int32(kb), m0 + tid]")
                            w("sA_sf_u8[sf_off + cutlass.Int32(kb)] = sa_v")
                            w("sb_v = cutlass.Uint8(127)")
                            w("if (n0 + tid < N) & (kb_start + cutlass.Int32(kb) < kb_end):")
                            with w.block():
                                w("sb_v = b_sf[kb_start + cutlass.Int32(kb), n0 + tid]")
                            w("sB_sf_u8[sf_off + cutlass.Int32(kb)] = sb_v")
                        w("cute.arch.sync_threads()")
                        _emit_mma_kblocks(w, mx8=True, stage_var="0", pipe_reg=True)
                        w("cute.arch.sync_threads()")
                        w("k0 = k0 + cutlass.Int32(bK)")

                _emit_epilogue_store(w, mode=mode, act=act, bM=bM, bN=bN, threads=T, has_pre=has_pre, y_name=y_name, use_async=use_async)
                w("tile_id = tile_id + gdim")
            if use_pdl:
                w("cute.arch.griddepcontrol_launch_dependents()")
        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, max_active_clusters: cutlass.Int32, stream: cuda.CUstream):")
        with w.block():
            if mx8:
                w("op = cute.nvgpu.warp.MmaMXF8Op(cutlass.Float8E4M3FN, cutlass.Float32, cutlass.Float8E8M0FNU)")
                w("tiled_mma = cute.make_tiled_mma(op, cute.make_layout((2, 2, 1)), "
                  "permutation_mnk=sm120_utils.get_permutation_mnk((bM, bN, bK), 32, True))")
                w("a_smem_layout = sm90_utils.make_smem_layout_a(utils.LayoutEnum.ROW_MAJOR, (bM, bN, bK), cutlass.Float8E4M3FN, STAGES)")
                w("b_smem_layout = sm90_utils.make_smem_layout_b(utils.LayoutEnum.ROW_MAJOR, (bM, bN, bK), cutlass.Float8E4M3FN, STAGES)")
                w("sfa_smem_layout = blockscaled_utils.sm120_make_smem_layout_sfa(tiled_mma, (bM, bN, bK), 32, STAGES)")
                w("sfb_smem_layout = blockscaled_utils.sm120_make_smem_layout_sfb(tiled_mma, (bM, bN, bK), 32, STAGES)")
            else:
                a_maj = "utils.LayoutEnum.COL_MAJOR" if a_trans else "utils.LayoutEnum.ROW_MAJOR"
                b_maj = "utils.LayoutEnum.COL_MAJOR" if b_trans else "utils.LayoutEnum.ROW_MAJOR"
                w("op = cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16))")
                w("tiled_mma = cute.make_tiled_mma(op, cute.make_layout((4, 2, 1)), permutation_mnk=(64, 32, 16))")
                w(f"a_smem_layout = sm90_utils.make_smem_layout_a({a_maj}, (bM, bN, bK), cutlass.BFloat16, STAGES)")
                w(f"b_smem_layout = sm90_utils.make_smem_layout_b({b_maj}, (bM, bN, bK), cutlass.BFloat16, STAGES)")
            w("E = cute.size(offsets, mode=[0]) - cutlass.Int32(1)")
            if mode in ("var_m", "var_m_nn"):
                w("TK = cute.size(a, mode=[0])")
                w(f"N = cute.size({y_name}, mode=[1])")
                w("n_tiles = (N + cutlass.Int32(bN - 1)) // cutlass.Int32(bN)")
                w("max_tiles = ((TK + cutlass.Int32(bM - 1)) // cutlass.Int32(bM) + E) * n_tiles")
            else:
                w("M = cute.size(a, mode=[1])")
                w("N = cute.size(b, mode=[1])")
                w("max_tiles = E * ((M + cutlass.Int32(bM - 1)) // cutlass.Int32(bM)) * ((N + cutlass.Int32(bN - 1)) // cutlass.Int32(bN))")
            w("if (E > cutlass.Int32(0)) & (max_tiles > cutlass.Int32(0)):")
            with w.block():
                if isinstance(max_ctas, int):
                    w(f"n_ctas = cutlass.min(max_tiles, cutlass.Int32({max_ctas}))")
                else:
                    w("n_ctas = cutlass.max(cutlass.Int32(1), cutlass.min(max_tiles, max_active_clusters))")
                call_args = "a, a_sf, b, b_sf, offsets" if mx8 else "a, b, offsets"
                if has_pre:
                    call_args += ", pre"
                call_args += f", {y_name}, tiled_mma, a_smem_layout, b_smem_layout"
                if mx8:
                    call_args += ", sfa_smem_layout, sfb_smem_layout"
                pdl_arg = ", use_pdl=True" if use_pdl else ""
                w(f"k_grouped({call_args}).launch(grid=[n_ctas, 1, 1], block=[{T}, 1, 1], stream=stream{pdl_arg})")
        w("")
        w("return host")
    w("")
    w("")
def _verify_shapes_grouped_gemm(prog, plan):
    if plan["grouped_gemm.precision"] == "mxfp8":
        return [(256, 256), (512, 512)]
    return [(193, 256), (512, 256)]
def _example_ext_grouped_gemm(ir, plan):
    if plan["grouped_gemm.mode"] == "var_m":
        return '{"R": rows, "C": cols, "N": 128, "EN": 256, "E1": 3, "KS": max(1, cols // 32)}'
    return '{"R": rows, "C": cols, "N": 128, "EM": 2 * cols, "E1": 3, "RS": max(1, rows // 32)}'
def _explain_flow_grouped_gemm(plan):
    if str(plan.get("mma_op", "")).startswith("tcgen05."):
        return (
            f"device-offset tcgen05 grouped GEMM ({plan['grouped_gemm.precision']}, {plan['grouped_gemm.mode']}, "
            f"mma={plan['mma_op']}, tile {tuple(plan['grouped_gemm.tile_mnk'])}, "
            f"stages={plan['grouped_gemm.stages']}, acc_stages={plan['grouped_gemm.acc_stages']}, "
            f"tmem={plan['grouped_gemm.tmem_cols']} cols, swizzle={plan['grouped_gemm.swizzle']}, 0 host syncs): "
            "persistent 9-warp CTAs decode (expert, tile) from SMEM offsets[E+1], pipeline 128-bit cp.async G2S "
            "tiles via PipelineAsyncUmma into swizzled SMEM for cta_group=1 tcgen05 MMA in TMEM, and emit direct "
            "coalesced 128-bit BF16 epilogue stores via PipelineUmmaAsync"
        )
    return (
        f"device-offset SM120 grouped GEMM ({plan['grouped_gemm.precision']}, {plan['grouped_gemm.mode']}, "
        f"tile {tuple(plan['grouped_gemm.tile_mnk'])}, stages={plan['grouped_gemm.stages']}, "
        f"swizzle={plan['grouped_gemm.swizzle']}, 0 host syncs): persistent CTAs decode (expert, tile) "
        "from SMEM offsets[E+1], pipeline cp.async G2S tiles into swizzled SMEM with register-pipelined "
        "ldmatrix + SM120 Tensor Core MMA, and emit coalesced 128-bit BF16 epilogue stores"
    )


def _explain_launch_grouped_gemm(plan):
    if str(plan.get("mma_op", "")).startswith("tcgen05."):
        return (
            f", mma_op = {plan['mma_op']}, tile = {tuple(plan['grouped_gemm.tile_mnk'])}, "
            f"stages = {plan['grouped_gemm.stages']}, acc_stages = {plan['grouped_gemm.acc_stages']}, "
            f"tmem_cols = {plan['grouped_gemm.tmem_cols']}, swizzle = {plan['grouped_gemm.swizzle']}, "
            f"max_ctas = {plan['grouped_gemm.max_ctas']}"
        )
    return (
        f", tile = {tuple(plan['grouped_gemm.tile_mnk'])}, stages = {plan['grouped_gemm.stages']}, "
        f"swizzle = {plan['grouped_gemm.swizzle']}, max_ctas = {plan['grouped_gemm.max_ctas']}"
    )


GROUPED_GEMM_SPEC = register(FamilySpec(
    decl=GROUPED_GEMM_DECL,
    emit_fn=emit_grouped_gemm,
    explain_flow_fn=_explain_flow_grouped_gemm,
    explain_launch_fn=_explain_launch_grouped_gemm,
    verify_shapes_fn=_verify_shapes_grouped_gemm,
    example_ext_fn=_example_ext_grouped_gemm,
))
