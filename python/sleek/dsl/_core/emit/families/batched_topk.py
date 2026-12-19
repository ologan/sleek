# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""CUB Step 7a: ``DeviceBatchedTopK`` (deterministic D40 8-bit MSB radix select) in pure ``cute.arch``.

Zero ``cutlass.experimental``, zero raw inline PTX. One CTA per segment with register-resident worker tiers
``(128, 1)``, ``(128, 2)``, ``(256, 4)``, ``(256, 8)``, ``(256, 16)``, ``(256, 32)`` (covering segments up to
8,192 keys; ``(256, 32)`` capped at 2 CTAs/SM via ``min_blocks_per_mp=2`` to avoid 180-reg occupancy drop),
plus a streaming fallback CTA kernel for arbitrary ``L > 8192``.

Matches CUB/external deterministic D40 contract bit-for-bit:
  - 4-pass 8-bit MSB radix select with early stop when the pivot bucket count equals remaining ``kk``
  - Strictly better keys emitted first in input order, followed by pivot ties lowest-index-first
  - Keys ordered by CUB twiddle (``-0.0`` strictly below ``+0.0``; NaNs by bit pattern)
  - Supports ``f32`` / ``i32`` / ``u32`` keys, ``largest=True/False``, keys-only, 4/8-byte pairs, or ``I64`` indices."""

from __future__ import annotations

from ...base import dt
from .common import _free_stores, _params
from .registry import FamilySpec, register
from ...lfam.batched_topk import BATCHED_TOPK_DECL

TIERS = ((128, 1), (128, 2), (256, 4), (256, 8), (256, 16), (256, 32))
def _i32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >= (1 << 31) else v
def _topk_twiddle_consts(key_dtype, largest: bool) -> tuple[int, int]:
    """Exact CUB / external DeviceBatchedTopK twiddle constants ``(A, F)`` mapping raw 32-bit key ``k`` to unsigned
    ``ks = Uint32(k ^ (A ^ ((k >> 31) & F)))`` where smaller ``ks`` is better."""
    base = {
        dt.u32: (0, 0),
        dt.i32: (0x80000000, 0),
        dt.f32: (0x80000000, 0x7FFFFFFF),
    }[key_dtype]
    a, f = base
    if largest:
        a ^= 0xFFFFFFFF
    return _i32(a), _i32(f)
def _btk_node(prog):
    for st in _free_stores(prog):
        if st.node.op == "batched_topk":
            return st.node, st.out
    raise AssertionError("batched_topk family without a batched_topk store")
def _emit_helpers(w, a: int, f: int):
    w("@cute.jit")
    w("def _ordered(k):")
    with w.block():
        if a == 0 and f == 0:
            w("return cutlass.Uint32(k)")
        elif f == 0:
            w(f"return cutlass.Uint32(k ^ cutlass.Int32({a}))")
        else:
            w(f"return cutlass.Uint32(k ^ (cutlass.Int32({a}) ^ ((k >> cutlass.Int32(31)) & cutlass.Int32({f}))))")
    w("")
    w("@cute.jit")
    w("def _block_scan_i32(v, scratch, wid, lane, nw: cutlass.Constexpr):")
    with w.block():
        w("s = v")
        w("for off in (1, 2, 4, 8, 16):")
        with w.block():
            w("u = cute.arch.shuffle_sync_up(s, offset=off, mask_and_clamp=0)")
            w("if lane >= off:")
            with w.block():
                w("s = s + u")
        w("if lane == 31:")
        with w.block():
            w("scratch[wid] = s")
        w("cute.arch.sync_threads()")
        w("if wid == 0:")
        with w.block():
            w("ws_v = cutlass.Int32(0)")
            w("if lane < nw:")
            with w.block():
                w("ws_v = scratch[lane]")
            w("for off in (1, 2, 4):")
            with w.block():
                w("if off < nw:")
                with w.block():
                    w("wu = cute.arch.shuffle_sync_up(ws_v, offset=off, mask_and_clamp=0)")
                    w("if lane >= off:")
                    with w.block():
                        w("ws_v = ws_v + wu")
            w("if lane < nw:")
            with w.block():
                w("scratch[lane] = ws_v")
        w("cute.arch.sync_threads()")
        w("wp = cutlass.Int32(0)")
        w("if wid > 0:")
        with w.block():
            w("wp = scratch[wid - 1]")
        w("tot = scratch[nw - 1]")
        w("return wp + s - v, tot")
    w("")
def _emit_reg_tier(w, kname: str, *, T: int, I: int, vmode: str | None, v_ct: str):
    W = T // 32
    R = 256 // T
    has_pairs = vmode == "pairs"
    has_index = vmode == "index"
    sig = "gx: cute.Tensor, gy: cute.Tensor"
    if has_pairs:
        sig += ", gv: cute.Tensor, gvy: cute.Tensor"
    elif has_index:
        sig += ", gvi: cute.Tensor"
    sig += ", L: cutlass.Int32, kseg: cutlass.Int32, kout: cutlass.Int32"

    w("@cute.kernel")
    w(f"def {kname}({sig}):")
    with w.block():
        w("tid, _, _ = cute.arch.thread_idx()")
        w("seg, _, _ = cute.arch.block_idx()")
        w("wid = tid >> cutlass.Int32(5)")
        w("lane = tid & cutlass.Int32(31)")
        w("smem = cutlass.memory.SmemAllocator()")
        w("hist = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)")
        w(f"scratch = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({W},)), byte_alignment=16)")
        w("bc = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), byte_alignment=16)")
        if I >= 32:
            w_stride = 32 * I + I
            w(f"s_load = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({W * w_stride},)), byte_alignment=16)")
        w("base = cutlass.Int64(seg) * cutlass.Int64(L)")
        w("ob = cutlass.Int64(seg) * cutlass.Int64(kseg)")
        w("# Fast path when kout >= L: direct coalesced copy of the segment")
        w("if kout >= L:")
        with w.block():
            for j in range(I):
                w(f"q_c{j} = cutlass.Int32({j * T}) + tid")
                w(f"if q_c{j} < L:")
                with w.block():
                    w(f"gy[ob + cutlass.Int64(q_c{j})] = gx[base + cutlass.Int64(q_c{j})]")
                    if has_pairs:
                        w(f"gvy[ob + cutlass.Int64(q_c{j})] = gv[base + cutlass.Int64(q_c{j})]")
                    elif has_index:
                        w(f"gvi[ob + cutlass.Int64(q_c{j})] = {v_ct}(q_c{j})")
        w("else:")
        with w.block():
            # Load segment items in blocked input order (tid * I + j): coalesced warp-local transpose for I >= 32
            w(f"q0 = tid * cutlass.Int32({I})")
            w("base_t = base + cutlass.Int64(q0)")
            if I >= 32:
                w_stride = 32 * I + I
                w(f"w_base = wid * cutlass.Int32({32 * I})")
                w(f"w_sm = wid * cutlass.Int32({w_stride})")
                w("base_w = base + cutlass.Int64(w_base)")
                for j in range(I):
                    w(f"si_{j} = cutlass.Int32({j * 32}) + lane")
                    w(f"lv_{j} = cutlass.Int32(0)")
                    w(f"if w_base + si_{j} < L:")
                    with w.block():
                        w(f"lv_{j} = gx[base_w + cutlass.Int64(si_{j})]")
                    w(f"s_load[w_sm + si_{j} + (si_{j} >> cutlass.Int32(5))] = lv_{j}")
                w("cute.arch.sync_warp()")
                w(f"lb0 = lane * cutlass.Int32({I})")
                for j in range(I):
                    w(f"bi_{j} = lb0 + cutlass.Int32({j})")
                    w(f"k_{j} = s_load[w_sm + bi_{j} + (bi_{j} >> cutlass.Int32(5))]")
                    w(f"ks_{j} = _ordered(k_{j})")
            else:
                for j in range(I):
                    w(f"k_{j} = cutlass.Int32(0)")
                    w(f"if q0 + cutlass.Int32({j}) < L:")
                    with w.block():
                        w(f"k_{j} = gx[base_t + cutlass.Int64({j})]")
                    w(f"ks_{j} = _ordered(k_{j})")
            w("prefix = cutlass.Uint32(0)")
            w("mask = cutlass.Uint32(0)")
            w("kk = kout")
            w("done = cutlass.Int32(0)")
            for p in range(4):
                sh = 24 - 8 * p
                w("if done == cutlass.Int32(0):")
                with w.block():
                    for r in range(R):
                        w(f"hist[tid * cutlass.Int32({R}) + cutlass.Int32({r})] = cutlass.Int32(0)")
                    w("cute.arch.sync_threads()")
                    if p == 0 and I >= 32:
                        w("lane_lt = (cutlass.Uint32(1) << cutlass.Uint32(lane)) - cutlass.Uint32(1)")
                        for j in range(I):
                            w(f"val_{j} = (q0 + cutlass.Int32({j})) < L")
                            w(f"d_{j} = cutlass.Int32((ks_{j} >> cutlass.Uint32({sh})) & cutlass.Uint32(255))")
                            w(f"vm_{j} = cute.arch.vote_ballot_sync(val_{j})")
                            w(f"mm_{j} = cutlass.Uint32(_arch_ops.warp_match_bits(d_{j}, 8) & vm_{j})")
                            w(f"if val_{j}:")
                            with w.block():
                                w(f"if (mm_{j} & lane_lt) == cutlass.Uint32(0):")
                                with w.block():
                                    w(f'cute.arch.atomic_add(hist.iterator + d_{j}, cutlass.Int32(cute.arch.popc(mm_{j})), sem="relaxed", scope="cta")')
                    elif p == 0:
                        for j in range(I):
                            w(f"if q0 + cutlass.Int32({j}) < L:")
                            with w.block():
                                w(f"d_{j} = cutlass.Int32((ks_{j} >> cutlass.Uint32({sh})) & cutlass.Uint32(255))")
                                w(f'cute.arch.atomic_add(hist.iterator + d_{j}, cutlass.Int32(1), sem="relaxed", scope="cta")')
                    else:
                        for j in range(I):
                            w(f"if q0 + cutlass.Int32({j}) < L:")
                            with w.block():
                                w(f"if (ks_{j} & mask) == prefix:")
                                with w.block():
                                    w(f"d_{j} = cutlass.Int32((ks_{j} >> cutlass.Uint32({sh})) & cutlass.Uint32(255))")
                                    w(f'cute.arch.atomic_add(hist.iterator + d_{j}, cutlass.Int32(1), sem="relaxed", scope="cta")')
                    w("cute.arch.sync_threads()")
                    for r in range(R):
                        w(f"hc_{r} = hist[tid * cutlass.Int32({R}) + cutlass.Int32({r})]")
                    if R == 1:
                        w("hsum = hc_0")
                    else:
                        w("hsum = " + " + ".join(f"hc_{r}" for r in range(R)))
                    w(f"excl, _ = _block_scan_i32(hsum, scratch, wid, lane, {W})")
                    w("prev = excl")
                    for r in range(R):
                        w(f"cur = prev + hc_{r}")
                        w("if prev < kk:")
                        with w.block():
                            w("if cur >= kk:")
                            with w.block():
                                w(f"bc[0] = tid * cutlass.Int32({R}) + cutlass.Int32({r})")
                                w("bc[1] = kk - prev")
                                w(f"bc[2] = hc_{r}")
                        w("prev = cur")
                    w("cute.arch.sync_threads()")
                    w(f"prefix = prefix | (cutlass.Uint32(bc[0]) << cutlass.Uint32({sh}))")
                    w(f"mask = mask | (cutlass.Uint32(255) << cutlass.Uint32({sh}))")
                    if p < 3:
                        w("kk = bc[1]")
                        w("if bc[2] == kk:")
                        with w.block():
                            w("done = cutlass.Int32(1)")
            # Pack (s1 << 16) | s2 in a single Int32 (L <= 8192 < 65536 -> exact, half the shuffles of Int64!)
            w("c_pack = cutlass.Int32(0)")
            for j in range(I):
                w(f"inr_{j} = cutlass.select_(q0 + cutlass.Int32({j}) < L, cutlass.Int32(1), cutlass.Int32(0))")
                w(f"mk_{j} = ks_{j} & mask")
                w(f"f1_{j} = inr_{j} & cutlass.select_(mk_{j} < prefix, cutlass.Int32(1), cutlass.Int32(0))")
                w(f"f2_{j} = inr_{j} & cutlass.select_(mk_{j} == prefix, cutlass.Int32(1), cutlass.Int32(0))")
                w(f"c_pack = c_pack + ((f1_{j} << cutlass.Int32(16)) | f2_{j})")
            w(f"e_pack, tot_pack = _block_scan_i32(c_pack, scratch, wid, lane, {W})")
            w("nsel = tot_pack >> cutlass.Int32(16)")
            w("rem_ties = kout - nsel")
            w("e1 = e_pack >> cutlass.Int32(16)")
            w("e2 = e_pack & cutlass.Int32(65535)")
            if has_pairs and I <= 8:
                for j in range(I):
                    w(f"pos_{j} = cutlass.Int32(-1)")
                    w(f"if f1_{j} != cutlass.Int32(0):")
                    with w.block():
                        w(f"pos_{j} = e1")
                    w(f"if f2_{j} != cutlass.Int32(0):")
                    with w.block():
                        w("if e2 < rem_ties:")
                        with w.block():
                            w(f"pos_{j} = nsel + e2")
                    w(f"e1 = e1 + f1_{j}")
                    w(f"e2 = e2 + f2_{j}")
                for j in range(I):
                    w(f"pv_{j} = {v_ct}(0)")
                    w(f"if pos_{j} >= cutlass.Int32(0):")
                    with w.block():
                        w(f"pv_{j} = gv[base_t + cutlass.Int64({j})]")
                        w(f"gy[ob + cutlass.Int64(pos_{j})] = k_{j}")
                for j in range(I):
                    w(f"if pos_{j} >= cutlass.Int32(0):")
                    with w.block():
                        w(f"gvy[ob + cutlass.Int64(pos_{j})] = pv_{j}")
            else:
                for j in range(I):
                    w("pos = cutlass.Int32(-1)")
                    w(f"if f1_{j} != cutlass.Int32(0):")
                    with w.block():
                        w("pos = e1")
                    w(f"if f2_{j} != cutlass.Int32(0):")
                    with w.block():
                        w("if e2 < rem_ties:")
                        with w.block():
                            w("pos = nsel + e2")
                    w("if pos >= cutlass.Int32(0):")
                    with w.block():
                        w(f"gy[ob + cutlass.Int64(pos)] = k_{j}")
                        if has_pairs:
                            w(f"gvy[ob + cutlass.Int64(pos)] = gv[base_t + cutlass.Int64({j})]")
                        elif has_index:
                            w(f"gvi[ob + cutlass.Int64(pos)] = {v_ct}(q0 + cutlass.Int32({j}))")
                    w(f"e1 = e1 + f1_{j}")
                    w(f"e2 = e2 + f2_{j}")
    w("")
def _emit_stream_fallback(w, vmode: str | None, v_ct: str):
    """Streaming fallback CTA kernel for arbitrary L > 8192 (exact D40 order, zero extra workspace)."""
    T = 256
    W = T // 32
    has_pairs = vmode == "pairs"
    has_index = vmode == "index"
    sig = "gx: cute.Tensor, gy: cute.Tensor"
    if has_pairs:
        sig += ", gv: cute.Tensor, gvy: cute.Tensor"
    elif has_index:
        sig += ", gvi: cute.Tensor"
    sig += ", L: cutlass.Int32, kout: cutlass.Int32"

    w("@cute.kernel")
    w(f"def k_btk_stream({sig}):")
    with w.block():
        w("tid, _, _ = cute.arch.thread_idx()")
        w("seg, _, _ = cute.arch.block_idx()")
        w("wid = tid >> cutlass.Int32(5)")
        w("lane = tid & cutlass.Int32(31)")
        w("smem = cutlass.memory.SmemAllocator()")
        w("hist = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)")
        w(f"scratch = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({W},)), byte_alignment=16)")
        w("bc = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), byte_alignment=16)")
        w("if kout >= L:")
        with w.block():
            w("q = tid")
            w("while q < L:")
            with w.block():
                w("gy[seg, q] = gx[seg, q]")
                if has_pairs:
                    w("gvy[seg, q] = gv[seg, q]")
                elif has_index:
                    w(f"gvi[seg, q] = {v_ct}(q)")
                w(f"q = q + cutlass.Int32({T})")
        w("else:")
        with w.block():
            w("prefix = cutlass.Uint32(0)")
            w("mask = cutlass.Uint32(0)")
            w("kk = kout")
            w("done = cutlass.Int32(0)")
            for p in range(4):
                sh = 24 - 8 * p
                w("if done == cutlass.Int32(0):")
                with w.block():
                    w("hist[tid] = cutlass.Int32(0)")
                    w("cute.arch.sync_threads()")
                    w("q = tid")
                    w("while q < L:")
                    with w.block():
                        w("ks = _ordered(gx[seg, q])")
                        if p == 0:
                            w(f"d = cutlass.Int32((ks >> cutlass.Uint32({sh})) & cutlass.Uint32(255))")
                            w('cute.arch.atomic_add(hist.iterator + d, cutlass.Int32(1), sem="relaxed", scope="cta")')
                        else:
                            w("if (ks & mask) == prefix:")
                            with w.block():
                                w(f"d = cutlass.Int32((ks >> cutlass.Uint32({sh})) & cutlass.Uint32(255))")
                                w('cute.arch.atomic_add(hist.iterator + d, cutlass.Int32(1), sem="relaxed", scope="cta")')
                        w(f"q = q + cutlass.Int32({T})")
                    w("cute.arch.sync_threads()")
                    w("hc = hist[tid]")
                    w(f"excl, _ = _block_scan_i32(hc, scratch, wid, lane, {W})")
                    w("cur = excl + hc")
                    w("if excl < kk:")
                    with w.block():
                        w("if cur >= kk:")
                        with w.block():
                            w("bc[0] = tid")
                            w("bc[1] = kk - excl")
                            w("bc[2] = hc")
                    w("cute.arch.sync_threads()")
                    w(f"prefix = prefix | (cutlass.Uint32(bc[0]) << cutlass.Uint32({sh}))")
                    w(f"mask = mask | (cutlass.Uint32(255) << cutlass.Uint32({sh}))")
                    w("kk = bc[1]")
                    w("if bc[2] == kk:")
                    with w.block():
                        w("done = cutlass.Int32(1)")
                    w("cute.arch.sync_threads()")
            # Count total strictly-better elements first
            w("c1 = cutlass.Int32(0)")
            w("q = tid")
            w("while q < L:")
            with w.block():
                w("mk = _ordered(gx[seg, q]) & mask")
                w("if mk < prefix:")
                with w.block():
                    w("c1 = c1 + cutlass.Int32(1)")
                w(f"q = q + cutlass.Int32({T})")
            w(f"_, nsel = _block_scan_i32(c1, scratch, wid, lane, {W})")
            w("rem_ties = kout - nsel")
            # Tile-by-tile ordered scatter in input order (0..L-1)
            w("off1 = cutlass.Int32(0)")
            w("off2 = cutlass.Int32(0)")
            w("t0 = cutlass.Int32(0)")
            w("while t0 < L:")
            with w.block():
                w("q = t0 + tid")
                w("kv = cutlass.Int32(0)")
                w("f1 = cutlass.Int32(0)")
                w("f2 = cutlass.Int32(0)")
                w("if q < L:")
                with w.block():
                    w("kv = gx[seg, q]")
                    w("mk = _ordered(kv) & mask")
                    w("f1 = cutlass.select_(mk < prefix, cutlass.Int32(1), cutlass.Int32(0))")
                    w("f2 = cutlass.select_(mk == prefix, cutlass.Int32(1), cutlass.Int32(0))")
                w(f"e1, tot1 = _block_scan_i32(f1, scratch, wid, lane, {W})")
                w("cute.arch.sync_threads()")
                w(f"e2, tot2 = _block_scan_i32(f2, scratch, wid, lane, {W})")
                w("cute.arch.sync_threads()")
                w("if f1 != cutlass.Int32(0):")
                with w.block():
                    w("pos = off1 + e1")
                    w("gy[seg, pos] = kv")
                    if has_pairs:
                        w("gvy[seg, pos] = gv[seg, q]")
                    elif has_index:
                        w(f"gvi[seg, pos] = {v_ct}(q)")
                w("if f2 != cutlass.Int32(0):")
                with w.block():
                    w("r2 = off2 + e2")
                    w("if r2 < rem_ties:")
                    with w.block():
                        w("pos = nsel + r2")
                        w("gy[seg, pos] = kv")
                        if has_pairs:
                            w("gvy[seg, pos] = gv[seg, q]")
                        elif has_index:
                            w(f"gvi[seg, pos] = {v_ct}(q)")
                w("off1 = off1 + tot1")
                w("off2 = off2 + tot2")
                w(f"t0 = t0 + cutlass.Int32({T})")
    w("")
def emit_batched_topk(w, prog, plan, tensors, scalars):
    stores = _free_stores(prog, plan)
    node, out_k = next((st.node, st.out) for st in stores if st.node.op == "batched_topk")
    largest, vmode = node.attr
    key_in = next(g for g in tensors if g.role == "input" and g.name == node.args[0].attr[1])
    val_in = next((g for g in tensors if g.role == "input" and g is not key_in), None)
    out_v = next((st.out for st in stores if st.node.op == "out_slot"), None)
    v_ct = f"cutlass.{out_v.dtype.cutlass}" if out_v is not None else "cutlass.Int64"
    a, f = _topk_twiddle_consts(key_in.dtype, bool(largest))

    w("def make_kernel(allow_racy=False):")
    with w.block():
        w("from sleek.dsl._device import arch_ops as _arch_ops")
        _emit_helpers(w, a, f)
        for T, I in TIERS:
            _emit_reg_tier(w, f"k_btk_{T}x{I}", T=T, I=I, vmode=vmode, v_ct=v_ct)
        _emit_stream_fallback(w, vmode, v_ct)

        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w(f"nseg = cute.size({key_in.name}, mode=[0])")
            w(f"L = cute.size({key_in.name}, mode=[1])")
            w(f"kseg = cute.size({out_k.name}, mode=[1])")
            w("kout = cutlass.min(k, L)")
            w("if (nseg > cutlass.Int32(0)) & (kout > cutlass.Int32(0)):")
            with w.block():
                w("n_in = cutlass.Int64(nseg) * cutlass.Int64(L)")
                w("n_out = cutlass.Int64(nseg) * cutlass.Int64(kseg)")
                w(f"gx1 = cute.make_tensor(cute.recast_ptr({key_in.name}.iterator, dtype=cutlass.Int32), cute.make_layout((n_in,)))")
                w(f"gy1 = cute.make_tensor(cute.recast_ptr({out_k.name}.iterator, dtype=cutlass.Int32), cute.make_layout((n_out,)))")
                w(f"gx0 = cute.make_tensor(cute.recast_ptr({key_in.name}.iterator, dtype=cutlass.Int32), {key_in.name}.layout)")
                w(f"gy0 = cute.make_tensor(cute.recast_ptr({out_k.name}.iterator, dtype=cutlass.Int32), {out_k.name}.layout)")
                reg_args = "gx1, gy1"
                str_args = "gx0, gy0"
                if vmode == "pairs":
                    w(f"gv1 = cute.make_tensor({val_in.name}.iterator, cute.make_layout((n_in,)))")
                    w(f"gvy1 = cute.make_tensor({out_v.name}.iterator, cute.make_layout((n_out,)))")
                    reg_args += ", gv1, gvy1"
                    str_args += f", {val_in.name}, {out_v.name}"
                elif vmode == "index":
                    w(f"gvi1 = cute.make_tensor({out_v.name}.iterator, cute.make_layout((n_out,)))")
                    reg_args += ", gvi1"
                    str_args += f", {out_v.name}"
                reg_args += ", L, kseg, kout"
                str_args += ", L, kout"
                for idx, (T, I) in enumerate(TIERS):
                    cap = T * I
                    kw = "if" if idx == 0 else "elif"
                    w(f"{kw} L <= cutlass.Int32({cap}):")
                    with w.block():
                        lb = f", max_number_threads=[{T}, 1, 1], min_blocks_per_mp=2" if (T, I) == (256, 32) else ""
                        w(f"k_btk_{T}x{I}({reg_args}).launch(grid=[nseg, 1, 1], block=[{T}, 1, 1], stream=stream{lb})")
                w("else:")
                with w.block():
                    w(f"k_btk_stream({str_args}).launch(grid=[nseg, 1, 1], block=[256, 1, 1], stream=stream)")
        w("")
        w("return host")
    w("")
    w("")
def _verify_shapes_batched_topk(prog, plan):
    return [(16, 64), (16, 128), (8, 256), (4, 1024), (2, 4096), (2, 8191), (2, 10000)]
BATCHED_TOPK_SPEC = register(FamilySpec(
    decl=BATCHED_TOPK_DECL,
    emit_fn=emit_batched_topk,
    explain_flow_fn=lambda plan: (
        "pure cute.arch deterministic D40 BatchedTopK (1 CTA/segment; register tiers 128x1..256x32 <= 8192 "
        "with 2-CTA/SM launch bound at 256x32 + streaming fallback > 8192): 4-pass 8-bit MSB radix select "
        "with early stop + 32-bit packed block scan placing strictly better keys then lowest-index ties"
    ),
    explain_launch_fn=lambda plan: f", threads = {plan['batched_topk.threads']}, max_reg_segment = {plan['batched_topk.max_reg_segment']}",
    verify_shapes_fn=_verify_shapes_batched_topk,
    example_ext_fn=lambda ir, plan: '{"R": rows, "C": cols, "K": min(cols, 8)}',
))
