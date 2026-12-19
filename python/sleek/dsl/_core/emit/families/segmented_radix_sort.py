# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""CUB Step 7b: ``DeviceSegmentedRadixSort`` in pure ``cute.arch`` + audited ``arch_ops``.

Zero ``cutlass.experimental``, zero host synchronization (100% CUDA-graph capturable).
Three adaptive zero-host-sync tiers in one module:
  1. Small-mean tier (``n <= 32 * nseg``): 8 warps/CTA (1 warp per segment <= 32) doing 16-pass 2-bit
     in-smem warp radix sort (zero global temp traffic, zero CTA barriers), with atomic overflow list
     dispatched to a persistent CTA fallback kernel if any segment exceeds 32 items.
  2. Long-segments tier (``nseg <= 2048`` and ``n >= 8192 * nseg``): PDL-chained **Per-Segment Onesweep**
     (1 fused 4-part histogram sweep + per-segment 256-bin exsum + 4 Onesweep decoupled-lookback passes
     with monotonic per-segment tickets, inline ping-pong look-back cleanup, and smem-staged coalesced
     scatter — 5 reads + 4 writes total, saturating all 70 SMs from 1 to 2048 huge segments).
  3. General tier (``k_seg_cta``, 1 CTA per segment):
     - ``size <= 1``: trivial copy
     - ``size <= 32``: warp-0 16-pass 2-bit in-smem radix sort (0 global temp)
     - ``size <= 256``: 256x1 in-smem 4-pass 8-bit LSD radix sort via ``_arch.warp_match_bits`` (0 global temp)
     - ``size <= 2048``: 256x8 in-smem 4-pass 8-bit LSD radix sort via ``_arch.warp_match_bits`` (0 global temp)
     - ``size > 2048``: 1-sweep 4-pass histogram + 4 tiled smem-staged coalesced global ping-pong passes.

Exact CUB radix bit order: ``u32`` / ``i32`` / ``f32`` ascending & descending, ``-0.0`` stability rule,
NaN bit-pattern ordering, keys-only and 4-byte / 8-byte key-value pairs."""

from __future__ import annotations

from ...plan.family_plans import SEG_I, SEG_T
from .common import _free_stores, _params
from .radix_sort import _emit_rank_and_scan_helpers, _emit_twiddle_helpers, _twiddle_consts
from .registry import FamilySpec, register
from ...lfam.segmented_radix_sort import SEGMENTED_RADIX_SORT_DECL

SEG_W = SEG_T // 32
SEG_TILE = SEG_T * SEG_I  # 2048
# Per-Segment Onesweep parameters (tile size by value bytes)
OS_T = 256
OS_W = OS_T // 32
OS_I_BY_VB = {0: 16, 4: 16, 8: 12}  # tile = 4096 (keys/u32) or 3072 (i64), fits <= 46 KiB smem
OS_NSEG_MAX = 2048
FLAG_AGG = 1 << 30
FLAG_INCL = 2 << 30
COUNT_MASK = (1 << 30) - 1
def srs_ws_words(n: int, nseg: int, v_bytes: int) -> int:
    """Required ``seg_ws`` Int32 word count for ``(n, nseg, v_bytes)``."""
    if nseg <= OS_NSEG_MAX and n >= 8192 * max(1, nseg):
        os_tile = OS_T * OS_I_BY_VB[v_bytes]
        tb = (n + os_tile - 1) // os_tile + nseg
        return 4 + 1030 * nseg + 514 * tb
    return max(4096, nseg + 16)
def _srs_node(prog):
    for st in _free_stores(prog):
        if st.node.op == "segmented_radix_sort":
            return st.node, st.out
    raise AssertionError("segmented_radix_sort family without a segmented_radix_sort store")
def _emit_warp_sort_32(w, has_vals: bool, v_ct: str):
    """Emit ``_warp_sort_32``: 16-pass 2-bit stable LSD radix sort of a segment ``size <= 32`` using 1 warp
    and 32 words of per-warp smem (zero CTA barriers, zero global temp!)."""
    sig = "gx, gy" + (", gvx, gvy" if has_vals else "") + ", b, size, lane, wk" + (", wv" if has_vals else "") + ", wbase"
    w("@cute.jit")
    w(f"def _warp_sort_32({sig}):")
    with w.block():
        w("if size <= cutlass.Int32(1):")
        with w.block():
            w("if (size == cutlass.Int32(1)) & (lane == cutlass.Int32(0)):")
            with w.block():
                w("gy[b] = gx[b]")
                if has_vals:
                    w("gvy[b] = gvx[b]")
        w("else:")
        with w.block():
            w("kv = cutlass.Int32(0)")
            if has_vals:
                w(f"vv = {v_ct}(0)")
            w("if lane < size:")
            with w.block():
                w("kv = gx[b + lane]")
                if has_vals:
                    w("vv = gvx[b + lane]")
            w("lt_mask = cute.arch.lanemask_lt()")
            w("for p in cutlass.range(cutlass.Int32(16)):")
            with w.block():
                w("sh = p * cutlass.Int32(2)")
                w("d = cutlass.select_(lane < size, _dig_raw(kv, sh, cutlass.Int32(3)), cutlass.Int32(3))")
                w("m0 = cutlass.Uint32(cute.arch.vote_ballot_sync(d == cutlass.Int32(0)))")
                w("m1 = cutlass.Uint32(cute.arch.vote_ballot_sync(d == cutlass.Int32(1)))")
                w("m2 = cutlass.Uint32(cute.arch.vote_ballot_sync(d == cutlass.Int32(2)))")
                w("m3 = cutlass.Uint32(cute.arch.vote_ballot_sync(d == cutlass.Int32(3)))")
                w("c0 = cutlass.Int32(cute.arch.popc(m0))")
                w("c1 = cutlass.Int32(cute.arch.popc(m1))")
                w("c2 = cutlass.Int32(cute.arch.popc(m2))")
                w("r0 = cutlass.Int32(cute.arch.popc(m0 & lt_mask))")
                w("r1 = c0 + cutlass.Int32(cute.arch.popc(m1 & lt_mask))")
                w("r2 = c0 + c1 + cutlass.Int32(cute.arch.popc(m2 & lt_mask))")
                w("r3 = c0 + c1 + c2 + cutlass.Int32(cute.arch.popc(m3 & lt_mask))")
                w("pos = cutlass.select_(d == cutlass.Int32(0), r0, cutlass.select_(d == cutlass.Int32(1), r1, cutlass.select_(d == cutlass.Int32(2), r2, r3)))")
                w("wk[wbase + pos] = kv")
                if has_vals:
                    w("wv[wbase + pos] = vv")
                w("cute.arch.sync_warp()")
                w("kv = wk[wbase + lane]")
                if has_vals:
                    w("vv = wv[wbase + lane]")
                w("cute.arch.sync_warp()")
            w("if lane < size:")
            with w.block():
                w("gy[b + lane] = kv")
                if has_vals:
                    w("gvy[b + lane] = vv")
    w("")
def _emit_cta_sort_body(w, has_vals: bool, v_ct: str):
    """Emit ``_cta_sort_one`` device helper sorting one segment ``[b, b + size)`` using a 256-thread CTA."""
    sig = ("gx, gy, gt" + (", gvx, gvy, gvt" if has_vals else "") +
           ", b, size, tid, wid, lane, h4, wcnt, gbase, scratch, xk" + (", xv" if has_vals else ""))
    w("@cute.jit")
    w(f"def _cta_sort_one({sig}):")
    with w.block():
        w("if size <= cutlass.Int32(0):")
        with w.block():
            w("pass")
        w("elif size <= cutlass.Int32(32):")
        with w.block():
            w("if wid == cutlass.Int32(0):")
            with w.block():
                if has_vals:
                    w("_warp_sort_32(gx, gy, gvx, gvy, b, size, lane, xk, xv, cutlass.Int32(0))")
                else:
                    w("_warp_sort_32(gx, gy, b, size, lane, xk, cutlass.Int32(0))")
            w("cute.arch.sync_threads()")
        w("elif size <= cutlass.Int32(256):")
        with w.block():
            w("kv = cutlass.Int32(0)")
            if has_vals:
                w(f"vv = {v_ct}(0)")
            w("if tid < size:")
            with w.block():
                w("kv = gx[b + tid]")
                if has_vals:
                    w("vv = gvx[b + tid]")
            w("for p in cutlass.range(cutlass.Int32(4)):")
            with w.block():
                w("sh = p * cutlass.Int32(8)")
                w("d = cutlass.select_(tid < size, _dig_raw(kv, sh, cutlass.Int32(255)), cutlass.Int32(255))")
                for wi in range(SEG_W):
                    w(f"wcnt[cutlass.Int32({wi * 256}) + tid] = cutlass.Int32(0)")
                w("cute.arch.sync_threads()")
                w("rk = _rank_round(wcnt, wid, lane, d)")
                w("cute.arch.sync_threads()")
                w("run = cutlass.Int32(0)")
                for wi in range(SEG_W):
                    w(f"wc_{wi} = wcnt[cutlass.Int32({wi * 256}) + tid]")
                    w(f"wcnt[cutlass.Int32({wi * 256}) + tid] = run")
                    w(f"run = run + wc_{wi}")
                w("cute.arch.sync_threads()")
                w(f"gbase[tid] = _block_exsum(run, scratch, tid, wid, lane, {SEG_W})")
                w("cute.arch.sync_threads()")
                w("pos = gbase[d] + wcnt[(wid << cutlass.Int32(8)) + d] + rk")
                w("xk[pos] = kv")
                if has_vals:
                    w("xv[pos] = vv")
                w("cute.arch.sync_threads()")
                w("kv = xk[tid]")
                if has_vals:
                    w("vv = xv[tid]")
                w("cute.arch.sync_threads()")
            w("if tid < size:")
            with w.block():
                w("gy[b + tid] = kv")
                if has_vals:
                    w("gvy[b + tid] = vv")
            w("cute.arch.sync_threads()")
        w(f"elif size <= cutlass.Int32({SEG_TILE}):")
        with w.block():
            for j in range(SEG_I):
                w(f"ii_{j} = wid * cutlass.Int32({32 * SEG_I}) + cutlass.Int32({j * 32}) + lane")
                w(f"k_{j} = cutlass.Int32(0)")
                if has_vals:
                    w(f"v_{j} = {v_ct}(0)")
                w(f"if ii_{j} < size:")
                with w.block():
                    w(f"k_{j} = gx[b + ii_{j}]")
                    if has_vals:
                        w(f"v_{j} = gvx[b + ii_{j}]")
            w("for p in cutlass.range(cutlass.Int32(4)):")
            with w.block():
                w("sh = p * cutlass.Int32(8)")
                for wi in range(SEG_W):
                    w(f"wcnt[cutlass.Int32({wi * 256}) + tid] = cutlass.Int32(0)")
                w("cute.arch.sync_threads()")
                for j in range(SEG_I):
                    w(f"d_{j} = cutlass.select_(ii_{j} < size, _dig_raw(k_{j}, sh, cutlass.Int32(255)), cutlass.Int32(255))")
                    w(f"r_{j} = _rank_round(wcnt, wid, lane, d_{j})")
                w("cute.arch.sync_threads()")
                w("run = cutlass.Int32(0)")
                for wi in range(SEG_W):
                    w(f"wc_{wi} = wcnt[cutlass.Int32({wi * 256}) + tid]")
                    w(f"wcnt[cutlass.Int32({wi * 256}) + tid] = run")
                    w(f"run = run + wc_{wi}")
                w("cute.arch.sync_threads()")
                w(f"gbase[tid] = _block_exsum(run, scratch, tid, wid, lane, {SEG_W})")
                w("cute.arch.sync_threads()")
                for j in range(SEG_I):
                    w(f"pos_{j} = gbase[d_{j}] + wcnt[(wid << cutlass.Int32(8)) + d_{j}] + r_{j}")
                    w(f"xk[pos_{j}] = k_{j}")
                    if has_vals:
                        w(f"xv[pos_{j}] = v_{j}")
                w("cute.arch.sync_threads()")
                for j in range(SEG_I):
                    w(f"k_{j} = xk[ii_{j}]")
                    if has_vals:
                        w(f"v_{j} = xv[ii_{j}]")
                w("cute.arch.sync_threads()")
            w("i_st = tid")
            w("while i_st < size:")
            with w.block():
                w("gy[b + i_st] = xk[i_st]")
                if has_vals:
                    w("gvy[b + i_st] = xv[i_st]")
                w(f"i_st = i_st + cutlass.Int32({SEG_T})")
            w("cute.arch.sync_threads()")
        w("else:")
        with w.block():
            # Keep gx cached in L2 during histogram sweep so pass 0 scatter hits L2!
            for q in range(4):
                w(f"h4[cutlass.Int32({q * 256}) + tid] = cutlass.Int32(0)")
            w("cute.arch.sync_threads()")
            w("ih = tid")
            w("while ih < size:")
            with w.block():
                w("kh = gx[b + ih]")
                for q in range(4):
                    w(f"dh_{q} = _dig_raw(kh, cutlass.Int32({q * 8}), cutlass.Int32(255))")
                    w(f'cute.arch.atomic_add(h4.iterator + (cutlass.Int32({q * 256}) + dh_{q}), cutlass.Int32(1), sem="relaxed", scope="cta")')
                w(f"ih = ih + cutlass.Int32({SEG_T})")
            w("cute.arch.sync_threads()")
            w("a_gx = _arch.ptr_to_i64(gx.iterator)")
            w("a_gy = _arch.ptr_to_i64(gy.iterator)")
            w("a_gt = _arch.ptr_to_i64(gt.iterator)")
            if has_vals:
                w("a_gvx = _arch.ptr_to_i64(gvx.iterator)")
                w("a_gvy = _arch.ptr_to_i64(gvy.iterator)")
                w("a_gvt = _arch.ptr_to_i64(gvt.iterator)")
            w("for q in cutlass.range(cutlass.Int32(4)):")
            with w.block():
                w("sh = q * cutlass.Int32(8)")
                w("q_off = q * cutlass.Int32(256)")
                w("q_even = (q & cutlass.Int32(1)) == cutlass.Int32(0)")
                w("a_sk = cutlass.select_(q == cutlass.Int32(0), a_gx, cutlass.select_(q_even, a_gy, a_gt))")
                w("a_dk = cutlass.select_(q_even, a_gt, a_gy)")
                w("sk_p = cute.make_ptr(cutlass.Int32, a_sk, cute.AddressSpace.gmem, assumed_align=4)")
                w("dk_p = cute.make_ptr(cutlass.Int32, a_dk, cute.AddressSpace.gmem, assumed_align=4)")
                if has_vals:
                    w("a_sv = cutlass.select_(q == cutlass.Int32(0), a_gvx, cutlass.select_(q_even, a_gvy, a_gvt))")
                    w("a_dv = cutlass.select_(q_even, a_gvt, a_gvy)")
                    w(f"sv_p = cute.make_ptr({v_ct}, a_sv, cute.AddressSpace.gmem, assumed_align=4)")
                    w(f"dv_p = cute.make_ptr({v_ct}, a_dv, cute.AddressSpace.gmem, assumed_align=4)")
                w(f"gbase[tid] = _block_exsum(h4[q_off + tid], scratch, tid, wid, lane, {SEG_W})")
                w("cute.arch.sync_threads()")
                w("t0 = cutlass.Int32(0)")
                w("while t0 < size:")
                with w.block():
                    for wi in range(SEG_W):
                        w(f"wcnt[cutlass.Int32({wi * 256}) + tid] = cutlass.Int32(0)")
                    w("cute.arch.sync_threads()")
                    for j in range(SEG_I):
                        w(f"ii_{j} = wid * cutlass.Int32({32 * SEG_I}) + cutlass.Int32({j * 32}) + lane")
                        w(f"inr_{j} = t0 + ii_{j} < size")
                        w(f"k_{j} = cutlass.Int32(0)")
                        if has_vals:
                            w(f"v_{j} = {v_ct}(0)")
                        w(f"if inr_{j}:")
                        with w.block():
                            w(f"k_{j} = cute.arch.load(sk_p + (b + t0 + ii_{j}), cutlass.Int32)")
                            if has_vals:
                                w(f"v_{j} = cute.arch.load(sv_p + (b + t0 + ii_{j}), {v_ct})")
                        w(f"d_{j} = cutlass.select_(inr_{j}, _dig_raw(k_{j}, sh, cutlass.Int32(255)), cutlass.Int32(255))")
                        w(f"r_{j} = _rank_round(wcnt, wid, lane, d_{j})")
                    w("cute.arch.sync_threads()")
                    w("run = cutlass.Int32(0)")
                    for wi in range(SEG_W):
                        w(f"wc_{wi} = wcnt[cutlass.Int32({wi * 256}) + tid]")
                        w(f"wcnt[cutlass.Int32({wi * 256}) + tid] = run")
                        w(f"run = run + wc_{wi}")
                    w("cute.arch.sync_threads()")
                    w(f"toff = _block_exsum(run, scratch, tid, wid, lane, {SEG_W})")
                    w("h4[q_off + tid] = toff")
                    w("cute.arch.sync_threads()")
                    for j in range(SEG_I):
                        w(f"lp_{j} = h4[q_off + d_{j}] + wcnt[(wid << cutlass.Int32(8)) + d_{j}] + r_{j}")
                        w(f"xk[lp_{j}] = k_{j}")
                        if has_vals:
                            w(f"xv[lp_{j}] = v_{j}")
                    w("cute.arch.sync_threads()")
                    w(f"nv = cutlass.min(size - t0, cutlass.Int32({SEG_TILE}))")
                    for j in range(SEG_I):
                        w(f"ix_{j} = cutlass.Int32({j * SEG_T}) + tid")
                        w(f"if ix_{j} < nv:")
                        with w.block():
                            w(f"ks_{j} = xk[ix_{j}]")
                            w(f"dd_{j} = _dig_raw(ks_{j}, sh, cutlass.Int32(255))")
                            w(f"gp_{j} = gbase[dd_{j}] + ix_{j} - h4[q_off + dd_{j}]")
                            w(f"cute.arch.store(dk_p + (b + gp_{j}), ks_{j})")
                            if has_vals:
                                w(f"cute.arch.store(dv_p + (b + gp_{j}), xv[ix_{j}])")
                    w("cute.arch.sync_threads()")
                    w("gbase[tid] = gbase[tid] + run")
                    w("cute.arch.sync_threads()")
                    w(f"t0 = t0 + cutlass.Int32({SEG_TILE})")
    w("")
def _emit_onesweep_kernels(w, has_vals: bool, v_ct: str, os_i: int):
    """Emit PDL-chained Per-Segment Onesweep kernels for long segments (nseg <= 2048, mean >= 8192)."""
    os_tile = OS_T * os_i

    # 1. k_os_init: zero seg_ws[off_tkt .. off_lb1) in parallel (tickets + bins + lb0)
    w("@cute.kernel")
    w("def k_os_init(seg_ws: cute.Tensor, start: cutlass.Int32, end: cutlass.Int32):")
    with w.block():
        w("tid, _, _ = cute.arch.thread_idx()")
        w("bid, _, _ = cute.arch.block_idx()")
        w("grid, _, _ = cute.arch.grid_dim()")
        w("i = start + bid * cutlass.Int32(256) + tid")
        w("step = grid * cutlass.Int32(256)")
        w("while i < end:")
        with w.block():
            w("seg_ws[i] = cutlass.Int32(0)")
            w("i = i + step")
        w("cute.arch.griddepcontrol_launch_dependents()")
    w("")

    # 2. k_os_plan: 1 CTA (256 threads) builds tile_seg, tile_loc, seg_tile_off, short_ids for nseg <= 2048
    w("@cute.kernel")
    w("def k_os_plan(sb: cute.Tensor, se: cute.Tensor, seg_ws: cute.Tensor, nseg: cutlass.Int32, "
      "off_tseg: cutlass.Int32, off_tloc: cutlass.Int32, off_short: cutlass.Int32, off_toff: cutlass.Int32):")
    with w.block():
        w("cute.arch.griddepcontrol_wait()")
        w("tid, _, _ = cute.arch.thread_idx()")
        w("wid = tid >> cutlass.Int32(5)")
        w("lane = tid & cutlass.Int32(31)")
        w("smem = cutlass.memory.SmemAllocator()")
        w(f"scratch = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({OS_W},)), byte_alignment=16)")
        w("base_tiles = cutlass.Int32(0)")
        w("base_short = cutlass.Int32(0)")
        w("s0 = cutlass.Int32(0)")
        w("while s0 < nseg:")
        with w.block():
            w("s = s0 + tid")
            w("nt = cutlass.Int32(0)")
            w("ish = cutlass.Int32(0)")
            w("if s < nseg:")
            with w.block():
                w("sz = se[s] - sb[s]")
                w(f"if sz > cutlass.Int32({SEG_TILE}):")
                with w.block():
                    w(f"nt = (sz + cutlass.Int32({os_tile - 1})) // cutlass.Int32({os_tile})")
                w("elif sz > cutlass.Int32(0):")
                with w.block():
                    w("ish = cutlass.Int32(1)")
            w(f"e_nt = _block_exsum(nt, scratch, tid, wid, lane, {OS_W})")
            w(f"tot_nt = scratch[cutlass.Int32({OS_W - 1})]")
            w("cute.arch.sync_threads()")
            w(f"e_sh = _block_exsum(ish, scratch, tid, wid, lane, {OS_W})")
            w(f"tot_sh = scratch[cutlass.Int32({OS_W - 1})]")
            w("cute.arch.sync_threads()")
            w("if s < nseg:")
            with w.block():
                w("toff = base_tiles + e_nt")
                w("seg_ws[off_toff + s] = toff")
                w("if nt > cutlass.Int32(0):")
                with w.block():
                    w("for lt in cutlass.range(nt):")
                    with w.block():
                        w("seg_ws[off_tseg + toff + lt] = s")
                        w("seg_ws[off_tloc + toff + lt] = lt")
                w("if ish != cutlass.Int32(0):")
                with w.block():
                    w("seg_ws[off_short + base_short + e_sh] = s")
            w("base_tiles = base_tiles + tot_nt")
            w("base_short = base_short + tot_sh")
            w("s0 = s0 + cutlass.Int32(256)")
        w("if tid == cutlass.Int32(0):")
        with w.block():
            w("seg_ws[cutlass.Int32(0)] = base_tiles")
            w("seg_ws[cutlass.Int32(1)] = base_short")
        w("cute.arch.griddepcontrol_launch_dependents()")
    w("")

    # 3. k_os_hist: 1 fused 4-part smem histogram sweep over all long-segment tiles -> seg_bins[(seg*4+p)*256+d]
    w("@cute.kernel")
    w("def k_os_hist(gx: cute.Tensor, sb: cute.Tensor, se: cute.Tensor, seg_ws: cute.Tensor, "
      "off_tseg: cutlass.Int32, off_tloc: cutlass.Int32, off_bins: cutlass.Int32):")
    with w.block():
        w("cute.arch.griddepcontrol_wait()")
        w("total_tiles = seg_ws[cutlass.Int32(0)]")
        w("if total_tiles > cutlass.Int32(0):")
        with w.block():
            w("tid, _, _ = cute.arch.thread_idx()")
            w("bid, _, _ = cute.arch.block_idx()")
            w("grid, _, _ = cute.arch.grid_dim()")
            w("part = (tid & cutlass.Int32(3)) * cutlass.Int32(1024)")
            w("smem = cutlass.memory.SmemAllocator()")
            w("h = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4096,)), byte_alignment=16)")
            w("t = bid")
            w("while t < total_tiles:")
            with w.block():
                w("seg = seg_ws[off_tseg + t]")
                w("lt = seg_ws[off_tloc + t]")
                w("b = sb[seg]")
                w("size = se[seg] - b")
                w(f"t0 = lt * cutlass.Int32({os_tile})")
                w(f"t1 = cutlass.min(size, t0 + cutlass.Int32({os_tile}))")
                for k in range(16):
                    w(f"h[cutlass.Int32({k * 256}) + tid] = cutlass.Int32(0)")
                w("cute.arch.sync_threads()")
                w("i = t0 + tid")
                w("while i < t1:")
                with w.block():
                    w("k = gx[b + i]")
                    w("kt = _tw_in(k)")
                    for p in range(4):
                        w(f"d_{p} = _dig_t(kt, cutlass.Int32({p * 8}), cutlass.Int32(255))")
                        w(f'cute.arch.atomic_add(h.iterator + (part + cutlass.Int32({p * 256}) + d_{p}), cutlass.Int32(1), sem="relaxed", scope="cta")')
                    w("i = i + cutlass.Int32(256)")
                w("cute.arch.sync_threads()")
                w("sbase = off_bins + seg * cutlass.Int32(1024)")
                for p in range(4):
                    w(f"c_{p} = h[cutlass.Int32({p * 256}) + tid] + h[cutlass.Int32({1024 + p * 256}) + tid] + h[cutlass.Int32({2048 + p * 256}) + tid] + h[cutlass.Int32({3072 + p * 256}) + tid]")
                    w(f"if c_{p} > cutlass.Int32(0):")
                    with w.block():
                        w(f'cute.arch.atomic_add(seg_ws.iterator + (sbase + cutlass.Int32({p * 256}) + tid), c_{p}, sem="relaxed", scope="gpu")')
                w("cute.arch.sync_threads()")
                w("t = t + grid")
        w("cute.arch.griddepcontrol_launch_dependents()")
    w("")

    # 4. k_os_exsum: exclusive scan of each (seg, pass)'s 256 bins
    w("@cute.kernel")
    w("def k_os_exsum(sb: cute.Tensor, se: cute.Tensor, seg_ws: cute.Tensor, off_bins: cutlass.Int32):")
    with w.block():
        w("cute.arch.griddepcontrol_wait()")
        w("tid, _, _ = cute.arch.thread_idx()")
        w("p, seg, _ = cute.arch.block_idx()")
        w("wid = tid >> cutlass.Int32(5)")
        w("lane = tid & cutlass.Int32(31)")
        w("smem = cutlass.memory.SmemAllocator()")
        w(f"scratch = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({OS_W},)), byte_alignment=16)")
        w(f"if se[seg] - sb[seg] > cutlass.Int32({SEG_TILE}):")
        with w.block():
            w("idx = off_bins + (seg * cutlass.Int32(4) + p) * cutlass.Int32(256) + tid")
            w(f"seg_ws[idx] = _block_exsum(seg_ws[idx], scratch, tid, wid, lane, {OS_W})")
        w("cute.arch.griddepcontrol_launch_dependents()")
    w("")

    # 5. k_os_pass: Per-Segment Onesweep pass (monotonic per-segment ticket + lookback + inline lb_oth cleanup + staged store)
    psig = "src_k: cute.Tensor, dst_k: cute.Tensor" + (", src_v: cute.Tensor, dst_v: cute.Tensor" if has_vals else "")
    psig += (", sb: cute.Tensor, se: cute.Tensor, seg_ws: cute.Tensor, "
             "off_tseg: cutlass.Int32, off_toff: cutlass.Int32, off_tkt: cutlass.Int32, "
             "off_bins: cutlass.Int32, off_lbc: cutlass.Int32, off_lbo: cutlass.Int32, "
             "pass_idx: cutlass.Int32, shift: cutlass.Int32")
    w("@cute.kernel")
    w(f"def k_os_pass({psig}):")
    with w.block():
        w("cute.arch.griddepcontrol_wait()")
        w("bid, _, _ = cute.arch.block_idx()")
        w("total_tiles = seg_ws[cutlass.Int32(0)]")
        w("if bid < total_tiles:")
        with w.block():
            w("tid, _, _ = cute.arch.thread_idx()")
            w("wid = tid >> cutlass.Int32(5)")
            w("lane = tid & cutlass.Int32(31)")
            w("smem = cutlass.memory.SmemAllocator()")
            w(f"wcnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({OS_W * 256},)), byte_alignment=16)")
            w("gbase = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)")
            w("toff_s = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)")
            w(f"scratch = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({OS_W},)), byte_alignment=16)")
            w("bc = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), byte_alignment=16)")
            w(f"xk = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({os_tile},)), byte_alignment=16)")
            if has_vals:
                w(f"xv = smem.allocate_tensor({v_ct}, cute.make_layout(({os_tile},)), byte_alignment=16)")
            w("seg = seg_ws[off_tseg + bid]")
            w("if tid == cutlass.Int32(0):")
            with w.block():
                w('bc[0] = cute.arch.atomic_add(seg_ws.iterator + (off_tkt + seg * cutlass.Int32(4) + pass_idx), cutlass.Int32(1), sem="relaxed", scope="gpu")')
            w("cute.arch.sync_threads()")
            w("lt = bc[0]")
            w("b = sb[seg]")
            w("size = se[seg] - b")
            w("seg_toff = seg_ws[off_toff + seg]")
            w(f"t0 = lt * cutlass.Int32({os_tile})")
            w('l2_ef = _arch.l2_policy_frac("evict_first", 1.0)')
            for wi in range(OS_W):
                w(f"wcnt[cutlass.Int32({wi * 256}) + tid] = cutlass.Int32(0)")
            w("cute.arch.sync_threads()")
            for j in range(os_i):
                w(f"ii_{j} = wid * cutlass.Int32({32 * os_i}) + cutlass.Int32({j * 32}) + lane")
                w(f"inr_{j} = t0 + ii_{j} < size")
                w(f"k_{j} = cutlass.Int32(0)")
                if has_vals:
                    w(f"v_{j} = {v_ct}(0)")
                w(f"if inr_{j}:")
                with w.block():
                    w(f"k_{j} = _arch.ld_global_l2(src_k.iterator + (b + t0 + ii_{j}), cutlass.Int32, l2_ef, nc=True)")
                    if has_vals:
                        w(f"v_{j} = _arch.ld_global_l2(src_v.iterator + (b + t0 + ii_{j}), {v_ct}, l2_ef, nc=True)")
                w(f"d_{j} = cutlass.select_(inr_{j}, _dig_raw(k_{j}, shift, cutlass.Int32(255)), cutlass.Int32(255))")
                w(f"r_{j} = _rank_round(wcnt, wid, lane, d_{j})")
            w("cute.arch.sync_threads()")
            w("run = cutlass.Int32(0)")
            for wi in range(OS_W):
                w(f"wc_{wi} = wcnt[cutlass.Int32({wi * 256}) + tid]")
                w(f"wcnt[cutlass.Int32({wi * 256}) + tid] = run")
                w(f"run = run + wc_{wi}")
            w("cute.arch.sync_threads()")
            w(f"toff_s[tid] = _block_exsum(run, scratch, tid, wid, lane, {OS_W})")
            # Count of valid elements in this tile for digit `tid` (subtract padding from digit 255!)
            w(f"nv = cutlass.min(size - t0, cutlass.Int32({os_tile}))")
            w(f"pad_cnt = cutlass.Int32({os_tile}) - nv")
            w("cnt_valid = cutlass.select_(tid == cutlass.Int32(255), run - pad_cnt, run)")
            # Decoupled look-back within segment `seg`
            w("lb_my = off_lbc + (seg_toff + lt) * cutlass.Int32(256) + tid")
            w("if lt == cutlass.Int32(0):")
            with w.block():
                w("excl = seg_ws[off_bins + (seg * cutlass.Int32(4) + pass_idx) * cutlass.Int32(256) + tid]")
                w(f'cute.arch.store(seg_ws.iterator + lb_my, cutlass.Int32({FLAG_INCL}) | (excl + cnt_valid), sem="relaxed", scope="gpu")')
                w("gbase[tid] = excl")
            w("else:")
            with w.block():
                w(f'cute.arch.store(seg_ws.iterator + lb_my, cutlass.Int32({FLAG_AGG}) | cnt_valid, sem="relaxed", scope="gpu")')
                w("excl = cutlass.Int32(0)")
                w("k_lb = lt - cutlass.Int32(1)")
                w("go_lb = cutlass.Int32(1)")
                w("while go_lb != cutlass.Int32(0):")
                with w.block():
                    w("w_lb = cute.arch.load(seg_ws.iterator + (off_lbc + (seg_toff + k_lb) * cutlass.Int32(256) + tid), cutlass.Int32, sem=\"relaxed\", scope=\"gpu\")")
                    w("fl = (w_lb >> cutlass.Int32(30)) & cutlass.Int32(3)")
                    w("if fl == cutlass.Int32(0):")
                    with w.block():
                        w("pass")
                    w("elif fl == cutlass.Int32(1):")
                    with w.block():
                        w(f"excl = excl + (w_lb & cutlass.Int32({COUNT_MASK}))")
                        w("k_lb = k_lb - cutlass.Int32(1)")
                    w("else:")
                    with w.block():
                        w(f"excl = excl + (w_lb & cutlass.Int32({COUNT_MASK}))")
                        w("go_lb = cutlass.Int32(0)")
                w(f'cute.arch.store(seg_ws.iterator + lb_my, cutlass.Int32({FLAG_INCL}) | (excl + cnt_valid), sem="relaxed", scope="gpu")')
                w("gbase[tid] = excl")
            # Clean the OTHER look-back buffer inline so the next pass finds it zeroed
            w("seg_ws[off_lbo + (seg_toff + lt) * cutlass.Int32(256) + tid] = cutlass.Int32(0)")
            w("cute.arch.sync_threads()")
            for j in range(os_i):
                w(f"lp_{j} = toff_s[d_{j}] + wcnt[(wid << cutlass.Int32(8)) + d_{j}] + r_{j}")
                w(f"xk[lp_{j}] = k_{j}")
                if has_vals:
                    w(f"xv[lp_{j}] = v_{j}")
            w("cute.arch.sync_threads()")
            for j in range(os_i):
                w(f"ix_{j} = cutlass.Int32({j * OS_T}) + tid")
                w(f"if ix_{j} < nv:")
                with w.block():
                    w(f"ks_{j} = xk[ix_{j}]")
                    w(f"dd_{j} = _dig_raw(ks_{j}, shift, cutlass.Int32(255))")
                    w(f"gp_{j} = gbase[dd_{j}] + ix_{j} - toff_s[dd_{j}]")
                    w(f"dst_k[b + gp_{j}] = ks_{j}")
                    if has_vals:
                        w(f"dst_v[b + gp_{j}] = xv[ix_{j}]")
        w("cute.arch.griddepcontrol_launch_dependents()")
    w("")
def emit_segmented_radix_sort(w, prog, plan, tensors, scalars):
    stores = _free_stores(prog, plan)
    node, out_k = next((st.node, st.out) for st in stores if st.node.op == "segmented_radix_sort")
    descending = bool(node.attr)
    key_in = next(g for g in tensors if g.role == "input" and g.name == node.args[0].attr[1])
    val_in = next((g for g in tensors if g.role == "input" and g.dims == ("R", "C") and g is not key_in), None)
    out_v = next((st.out for st in stores if st.node.op == "out_slot" and st.node.attr == "values"), None)
    has_vals = val_in is not None and out_v is not None
    v_bytes = (val_in.dtype.width // 8) if has_vals else 0
    v_ct = f"cutlass.{val_in.dtype.cutlass}" if has_vals else "cutlass.Int32"
    os_i = OS_I_BY_VB[v_bytes]
    os_tile = OS_T * os_i
    a, f, ao, fo, z1, z2, fz = _twiddle_consts(key_in.dtype, descending)

    w("from sleek.dsl._device import arch_ops as _arch")
    w("")
    w("def make_kernel(allow_racy=False):")
    with w.block():
        _emit_twiddle_helpers(w, a, f, ao, fo, z1, z2, fz)
        _emit_rank_and_scan_helpers(w)
        _emit_warp_sort_32(w, has_vals, v_ct)
        _emit_cta_sort_body(w, has_vals, v_ct)

        # Kernel 1: Small-mean warp-per-segment kernel (8 warps/CTA, atomic overflow list into seg_ws[1..])
        w("@cute.kernel")
        w("def k_zero_ovf(seg_ws: cute.Tensor):")
        with w.block():
            w("seg_ws[cutlass.Int32(0)] = cutlass.Int32(0)")
            w("cute.arch.griddepcontrol_launch_dependents()")
        w("")

        wsig = "gx: cute.Tensor, gy: cute.Tensor" + (", gvx: cute.Tensor, gvy: cute.Tensor" if has_vals else "")
        wsig += ", sb: cute.Tensor, se: cute.Tensor, seg_ws: cute.Tensor, nseg: cutlass.Int32"
        w("@cute.kernel")
        w(f"def k_seg_warp({wsig}):")
        with w.block():
            w("cute.arch.griddepcontrol_wait()")
            w("tid, _, _ = cute.arch.thread_idx()")
            w("bid, _, _ = cute.arch.block_idx()")
            w("wid = tid >> cutlass.Int32(5)")
            w("lane = tid & cutlass.Int32(31)")
            w("smem = cutlass.memory.SmemAllocator()")
            w(f"wk = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({SEG_W * 32},)), byte_alignment=16)")
            if has_vals:
                w(f"wv = smem.allocate_tensor({v_ct}, cute.make_layout(({SEG_W * 32},)), byte_alignment=16)")
            w(f"seg = bid * cutlass.Int32({SEG_W}) + wid")
            w("if seg < nseg:")
            with w.block():
                w("b = sb[seg]")
                w("size = se[seg] - b")
                w("if size <= cutlass.Int32(32):")
                with w.block():
                    if has_vals:
                        w("_warp_sort_32(gx, gy, gvx, gvy, b, size, lane, wk, wv, wid << cutlass.Int32(5))")
                    else:
                        w("_warp_sort_32(gx, gy, b, size, lane, wk, wid << cutlass.Int32(5))")
                w("else:")
                with w.block():
                    w("if lane == cutlass.Int32(0):")
                    with w.block():
                        w('idx = cute.arch.atomic_add(seg_ws.iterator, cutlass.Int32(1), sem="relaxed", scope="gpu")')
                        w("seg_ws[cutlass.Int32(1) + idx] = seg")
            w("cute.arch.griddepcontrol_launch_dependents()")
        w("")

        # Kernel 2: Unified CTA sort kernel — direct 1-CTA/segment when cnt_off < 0,
        # or persistent work-list loop when cnt_off >= 0 (_cta_sort_one compiled ONCE instead of twice!).
        osig = "gx: cute.Tensor, gy: cute.Tensor, gt: cute.Tensor"
        if has_vals:
            osig += ", gvx: cute.Tensor, gvy: cute.Tensor, gvt: cute.Tensor"
        osig += ", sb: cute.Tensor, se: cute.Tensor, seg_ws: cute.Tensor, cnt_off: cutlass.Int32, list_off: cutlass.Int32"
        w("@cute.kernel")
        w(f"def k_seg_list({osig}):")
        with w.block():
            w("cute.arch.griddepcontrol_wait()")
            w("direct = cnt_off < cutlass.Int32(0)")
            w("cnt = cutlass.Int32(1)")
            w("if not direct:")
            with w.block():
                w("cnt = seg_ws[cnt_off]")
            w("if cnt > cutlass.Int32(0):")
            with w.block():
                w("tid, _, _ = cute.arch.thread_idx()")
                w("bid, _, _ = cute.arch.block_idx()")
                w("grid, _, _ = cute.arch.grid_dim()")
                w("wid = tid >> cutlass.Int32(5)")
                w("lane = tid & cutlass.Int32(31)")
                w("smem = cutlass.memory.SmemAllocator()")
                w("h4 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1024,)), byte_alignment=16)")
                w(f"wcnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({SEG_W * 256},)), byte_alignment=16)")
                w("gbase = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)")
                w(f"scratch = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({SEG_W},)), byte_alignment=16)")
                w(f"xk = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({SEG_TILE},)), byte_alignment=16)")
                if has_vals:
                    w(f"xv = smem.allocate_tensor({v_ct}, cute.make_layout(({SEG_TILE},)), byte_alignment=16)")
                w("i = bid")
                w("end_i = cutlass.select_(direct, bid + cutlass.Int32(1), cnt)")
                w("while i < end_i:")
                with w.block():
                    w("seg = bid")
                    w("if not direct:")
                    with w.block():
                        w("seg = seg_ws[list_off + i]")
                    w("b = sb[seg]")
                    w("size = se[seg] - b")
                    if has_vals:
                        w("_cta_sort_one(gx, gy, gt, gvx, gvy, gvt, b, size, tid, wid, lane, h4, wcnt, gbase, scratch, xk, xv)")
                    else:
                        w("_cta_sort_one(gx, gy, gt, b, size, tid, wid, lane, h4, wcnt, gbase, scratch, xk)")
                    w("i = i + grid")
            w("cute.arch.griddepcontrol_launch_dependents()")
        w("")

        # Kernel 4: Per-Segment Onesweep PDL pipeline for long segments (nseg <= 2048, mean >= 8192)
        _emit_onesweep_kernels(w, has_vals, v_ct, os_i)

        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w(f"n = cute.size({key_in.name}, mode=[1])")
            w("nseg = cute.size(seg_beg, mode=[0])")
            w("if (n > cutlass.Int32(0)) & (nseg > cutlass.Int32(0)):")
            with w.block():
                w(f"gx0 = cute.make_tensor(cute.recast_ptr({key_in.name}.iterator, dtype=cutlass.Int32), cute.make_layout((n,)))")
                w(f"gy0 = cute.make_tensor(cute.recast_ptr({out_k.name}.iterator, dtype=cutlass.Int32), cute.make_layout((n,)))")
                w("gt0 = cute.make_tensor(cute.recast_ptr(tmp_k.iterator, dtype=cutlass.Int32), cute.make_layout((n,)))")
                if has_vals:
                    w(f"gvx0 = cute.make_tensor({val_in.name}.iterator, cute.make_layout((n,)))")
                    w(f"gvy0 = cute.make_tensor({out_v.name}.iterator, cute.make_layout((n,)))")
                    w("gvt0 = cute.make_tensor(tmp_v.iterator, cute.make_layout((n,)))")
                w("use_warp = (nseg >= cutlass.Int32(64)) & (cutlass.Int64(n) <= cutlass.Int64(nseg) * cutlass.Int64(32))")
                w(f"use_os = (nseg <= cutlass.Int32({OS_NSEG_MAX})) & (cutlass.Int64(n) >= cutlass.Int64(nseg) * cutlass.Int64(8192))")
                w("if use_warp:")
                with w.block():
                    w("k_zero_ovf(seg_ws).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream, use_pdl=True)")
                    w(f"w_grid = (nseg + cutlass.Int32({SEG_W - 1})) // cutlass.Int32({SEG_W})")
                    if has_vals:
                        w(f"k_seg_warp(gx0, gy0, gvx0, gvy0, seg_beg, seg_end, seg_ws, nseg).launch(grid=[w_grid, 1, 1], block=[{SEG_T}, 1, 1], stream=stream, use_pdl=True)")
                        w(f"k_seg_list(gx0, gy0, gt0, gvx0, gvy0, gvt0, seg_beg, seg_end, seg_ws, cutlass.Int32(0), cutlass.Int32(1)).launch(grid=[cutlass.min(nseg, cutlass.Int32(280)), 1, 1], block=[{SEG_T}, 1, 1], stream=stream, use_pdl=True)")
                    else:
                        w(f"k_seg_warp(gx0, gy0, seg_beg, seg_end, seg_ws, nseg).launch(grid=[w_grid, 1, 1], block=[{SEG_T}, 1, 1], stream=stream, use_pdl=True)")
                        w(f"k_seg_list(gx0, gy0, gt0, seg_beg, seg_end, seg_ws, cutlass.Int32(0), cutlass.Int32(1)).launch(grid=[cutlass.min(nseg, cutlass.Int32(280)), 1, 1], block=[{SEG_T}, 1, 1], stream=stream, use_pdl=True)")
                w("elif use_os:")
                with w.block():
                    w(f"tb = (n + cutlass.Int32({os_tile - 1})) // cutlass.Int32({os_tile}) + nseg")
                    w("off_tseg = cutlass.Int32(4)")
                    w("off_tloc = off_tseg + tb")
                    w("off_short = off_tloc + tb")
                    w("off_toff = off_short + nseg")
                    w("off_tkt = off_toff + nseg")
                    w("off_bins = off_tkt + nseg * cutlass.Int32(4)")
                    w("off_lb0 = off_bins + nseg * cutlass.Int32(1024)")
                    w("off_lb1 = off_lb0 + tb * cutlass.Int32(256)")
                    w("init_n = off_lb1 - off_tkt")
                    w("init_g = cutlass.min((init_n + cutlass.Int32(255)) // cutlass.Int32(256), cutlass.Int32(420))")
                    w("k_os_init(seg_ws, off_tkt, off_lb1).launch(grid=[init_g, 1, 1], block=[256, 1, 1], stream=stream, use_pdl=True)")
                    w("k_os_plan(seg_beg, seg_end, seg_ws, nseg, off_tseg, off_tloc, off_short, off_toff).launch(grid=[1, 1, 1], block=[256, 1, 1], stream=stream, use_pdl=True)")
                    w("h_g = cutlass.min(tb, cutlass.Int32(420))")
                    w("k_os_hist(gx0, seg_beg, seg_end, seg_ws, off_tseg, off_tloc, off_bins).launch(grid=[h_g, 1, 1], block=[256, 1, 1], stream=stream, use_pdl=True)")
                    w("k_os_exsum(seg_beg, seg_end, seg_ws, off_bins).launch(grid=[4, nseg, 1], block=[256, 1, 1], stream=stream, use_pdl=True)")
                    if has_vals:
                        w(f"k_seg_list(gx0, gy0, gt0, gvx0, gvy0, gvt0, seg_beg, seg_end, seg_ws, cutlass.Int32(1), off_short).launch(grid=[cutlass.min(nseg, cutlass.Int32(280)), 1, 1], block=[{SEG_T}, 1, 1], stream=stream, use_pdl=True)")
                    else:
                        w(f"k_seg_list(gx0, gy0, gt0, seg_beg, seg_end, seg_ws, cutlass.Int32(1), off_short).launch(grid=[cutlass.min(nseg, cutlass.Int32(280)), 1, 1], block=[{SEG_T}, 1, 1], stream=stream, use_pdl=True)")
                    w("a_gx = _arch.ptr_to_i64(gx0.iterator)")
                    w("a_gy = _arch.ptr_to_i64(gy0.iterator)")
                    w("a_gt = _arch.ptr_to_i64(gt0.iterator)")
                    if has_vals:
                        w("a_gvx = _arch.ptr_to_i64(gvx0.iterator)")
                        w("a_gvy = _arch.ptr_to_i64(gvy0.iterator)")
                        w("a_gvt = _arch.ptr_to_i64(gvt0.iterator)")
                    w("for p in cutlass.range(cutlass.Int32(4)):")
                    with w.block():
                        w("sh = p * cutlass.Int32(8)")
                        w("p_even = (p & cutlass.Int32(1)) == cutlass.Int32(0)")
                        w("a_sk = cutlass.select_(p == cutlass.Int32(0), a_gx, cutlass.select_(p_even, a_gy, a_gt))")
                        w("a_dk = cutlass.select_(p_even, a_gt, a_gy)")
                        w("src_k = cute.make_tensor(cute.make_ptr(cutlass.Int32, a_sk, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((n,)))")
                        w("dst_k = cute.make_tensor(cute.make_ptr(cutlass.Int32, a_dk, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((n,)))")
                        if has_vals:
                            w("a_sv = cutlass.select_(p == cutlass.Int32(0), a_gvx, cutlass.select_(p_even, a_gvy, a_gvt))")
                            w("a_dv = cutlass.select_(p_even, a_gvt, a_gvy)")
                            w(f"src_v = cute.make_tensor(cute.make_ptr({v_ct}, a_sv, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((n,)))")
                            w(f"dst_v = cute.make_tensor(cute.make_ptr({v_ct}, a_dv, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((n,)))")
                        w("lbc = cutlass.select_(p_even, off_lb0, off_lb1)")
                        w("lbo = cutlass.select_(p_even, off_lb1, off_lb0)")
                        if has_vals:
                            w(f"k_os_pass(src_k, dst_k, src_v, dst_v, seg_beg, seg_end, seg_ws, off_tseg, off_toff, off_tkt, off_bins, lbc, lbo, p, sh).launch(grid=[tb, 1, 1], block=[{OS_T}, 1, 1], stream=stream, use_pdl=True)")
                        else:
                            w(f"k_os_pass(src_k, dst_k, seg_beg, seg_end, seg_ws, off_tseg, off_toff, off_tkt, off_bins, lbc, lbo, p, sh).launch(grid=[tb, 1, 1], block=[{OS_T}, 1, 1], stream=stream, use_pdl=True)")
                w("else:")
                with w.block():
                    if has_vals:
                        w(f"k_seg_list(gx0, gy0, gt0, gvx0, gvy0, gvt0, seg_beg, seg_end, seg_ws, cutlass.Int32(-1), cutlass.Int32(0)).launch(grid=[nseg, 1, 1], block=[{SEG_T}, 1, 1], stream=stream)")
                    else:
                        w(f"k_seg_list(gx0, gy0, gt0, seg_beg, seg_end, seg_ws, cutlass.Int32(-1), cutlass.Int32(0)).launch(grid=[nseg, 1, 1], block=[{SEG_T}, 1, 1], stream=stream)")
        w("")
        w("return host")
    w("")
    w("")
def _verify_shapes_segmented_radix_sort(prog, plan):
    return [(1, 256), (1, 4096), (1, 20000), (1, 131072)]
SEGMENTED_RADIX_SORT_SPEC = register(FamilySpec(
    decl=SEGMENTED_RADIX_SORT_DECL,
    emit_fn=emit_segmented_radix_sort,
    explain_flow_fn=lambda plan: (
        "pure cute.arch + arch_ops adaptive 3-tier DeviceSegmentedRadixSort (zero host sync): "
        "8-warp/CTA 2-bit in-smem warp sort + atomic overflow for mean<=32; PDL-chained Per-Segment "
        "Onesweep (1 fused 4-part hist + per-segment exsum + 4 look-back passes) for long segments; "
        "1-CTA/segment with 0-gmem-temp smem fast paths (<=32, <=256, <=2048) and 4-pass 8-bit LSD above"
    ),
    explain_launch_fn=lambda plan: f", tile = {plan['seg_radix_sort.tile']}, threads = {plan['seg_radix_sort.threads']}",
    verify_shapes_fn=_verify_shapes_segmented_radix_sort,
    example_ext_fn=lambda ir, plan: '{"R": rows, "C": cols, "S": 1, "WS": 4096}',
))
