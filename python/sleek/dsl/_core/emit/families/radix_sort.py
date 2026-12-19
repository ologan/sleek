# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""CUB Step 6b: ``DeviceRadixSort`` (Onesweep multi-kernel PDL pipeline) in pure ``cute.arch``.

Zero inline PTX, zero ``cutlass.experimental``. Uses native Blackwell PDL
(``cute.arch.griddepcontrol_wait`` / ``griddepcontrol_launch_dependents`` / ``use_pdl=True``),
native ``cute.arch.vote_ballot_sync`` + ``clz`` + ``popc`` + ``shuffle_sync`` + ``sync_warp``
for stable 8-bit warp radix ranking, native ``cute.arch.atomic_add(..., sem="relaxed")`` for
CTA/GPU histograms and tile tickets, and native ``cute.arch.load`` / ``store(..., sem="relaxed",
scope="gpu")`` for Onesweep decoupled look-back.

Supports ``u32``, ``i32``, ``f32`` keys (ascending and descending, CUB IEEE-754 bit order with
``-0.0`` stability rule and NaN bit-pattern ordering), keys-only and key-value pairs
(``u32`` / ``i32`` / ``i64``), and arbitrary runtime ``[begin_bit, end_bit)``."""

from __future__ import annotations

from ...base import dt
from .common import _free_stores, _graph_stores, _params
from .registry import FamilySpec, register
from ...lfam.radix_sort import RADIX_SORT_DECL, RS_WS_WORDS

D = 256
HIST_T, HIST_I, HIST_PARTS = 128, 16, 4
HIST_WORDS = 4 * D
W_BINS = 0
W_CHAIN = 4 * D
W_CTR = 6 * D
PORTION_ITEMS = 1 << 28       # 268,435,456: fits in signed 30-bit Onesweep look-back count (<= 2^29 - 1)
SM_THRESH = 262144            # <= 2^18 uses 256x8 (TILE=2048) to saturate 70 SMs
def _i32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >= (1 << 31) else v
def _twiddle_consts(key_dtype, descending: bool):
    """Exact CUB TwiddleIn / TwiddleOut constants ``(a, f, ao, fo, z1, z2, fz)``."""
    base = {
        dt.u32: (0, 0, 0, 0, False),
        dt.i32: (0x80000000, 0, 0, 0, False),
        dt.f32: (0x80000000, 0x7FFFFFFF, 0x7FFFFFFF, 0x80000000, True),
    }[key_dtype]
    a, f, z1, z2, fz = base
    if descending:
        a = a ^ 0xFFFFFFFF
    m_pos, m_neg = a & 0xFFFFFFFF, (a ^ f) & 0xFFFFFFFF
    if m_pos == m_neg:
        ao, fo = a, 0
    else:
        t_neg_pos = m_pos >> 31
        ap, an = (m_neg, m_pos) if t_neg_pos else (m_pos, m_neg)
        ao, fo = ap, ap ^ an
    return _i32(a), _i32(f), _i32(ao), _i32(fo), _i32(z1), _i32(z2), fz
def _radix_node(prog):
    for st in _free_stores(prog):
        if st.node.op == "radix_sort":
            return st.node, st.out
    raise AssertionError("radix_sort family without a radix_sort store")
def _emit_twiddle_helpers(w, a: int, f: int, ao: int, fo: int, z1: int, z2: int, fz: bool):
    """Emit compile-time specialized TwiddleIn / TwiddleOut / digit helpers."""
    w("@cute.jit")
    w("def _tw_in(k):")
    with w.block():
        if a == 0 and f == 0:
            w("return k")
        elif f == 0:
            w(f"return k ^ cutlass.Int32({a})")
        else:
            w(f"return k ^ (cutlass.Int32({a}) ^ ((k >> cutlass.Int32(31)) & cutlass.Int32({f})))")
    w("")
    w("@cute.jit")
    w("def _tw_out(k):")
    with w.block():
        if ao == 0 and fo == 0:
            w("return k")
        elif fo == 0:
            w(f"return k ^ cutlass.Int32({ao})")
        else:
            w(f"return k ^ (cutlass.Int32({ao}) ^ ((k >> cutlass.Int32(31)) & cutlass.Int32({fo})))")
    w("")
    w("@cute.jit")
    w("def _dig_t(kt, shift, dmask):")
    with w.block():
        if fz:
            w(f"kt = cutlass.Int32(cutlass.select_(kt == cutlass.Int32({z1}), cutlass.Int32({z2}), kt))")
        w("return cutlass.Int32((cutlass.Uint32(kt) >> cutlass.Uint32(shift)) & cutlass.Uint32(dmask))")
    w("")
    w("@cute.jit")
    w("def _dig_raw(k, shift, dmask):")
    with w.block():
        w("kt = _tw_in(k)")
        if fz:
            w(f"kt = cutlass.Int32(cutlass.select_(kt == cutlass.Int32({z1}), cutlass.Int32({z2}), kt))")
        w("return cutlass.Int32((cutlass.Uint32(kt) >> cutlass.Uint32(shift)) & cutlass.Uint32(dmask))")
    w("")
def _emit_rank_and_scan_helpers(w):
    """SM120 8-bit warp radix rank (via backend ``arch_ops.warp_match_bits``) + 256-bin block exclusive scan."""
    w("@cute.jit")
    w("def _rank_round(wcnt, wid, lane, d):")
    with w.block():
        w("m = cutlass.Uint32(_arch.warp_match_bits(d, 8))")
        w("leader = cutlass.Int32(31) - cutlass.Int32(cute.arch.clz(m))")
        w("p = cutlass.Int32(cute.arch.popc(m & cute.arch.lanemask_le()))")
        w("old = cutlass.Int32(0)")
        w("if lane == leader:")
        with w.block():
            w("row = (wid << cutlass.Int32(8)) + d")
            w("old = wcnt[row]")
            w("wcnt[row] = old + p")
        w("old = cute.arch.shuffle_sync(old, leader)")
        w("cute.arch.sync_warp()")
        w("return old + p - cutlass.Int32(1)")
    w("")
    w("@cute.jit")
    w("def _block_exsum(v, scratch, tid, wid, lane, nw: cutlass.Constexpr):")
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
            w("for off in (1, 2, 4, 8, 16):")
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
        w("return wp + s - v")
    w("")
def _emit_pass_kernel(w, kname: str, *, T: int, I: int, has_vals: bool, v_ct: str, vbytes: int, pad_raw: int,
                      l2_hints: bool = False):
    TILE = T * I
    W = T // 32
    stage_words = TILE * (2 if vbytes == 8 else 1)
    l2_sig = ", l2_ev: cutlass.Int32, l2_pin: cutlass.Int32" if l2_hints else ""
    w("@cute.kernel")
    if has_vals:
        w(f"def {kname}(gx: cute.Tensor, gy: cute.Tensor, gvx: cute.Tensor, gvy: cute.Tensor, words: cute.Tensor, wother: cute.Tensor, ws: cute.Tensor, n: cutlass.Int32, tile0: cutlass.Int32, num_tiles: cutlass.Int32, shift: cutlass.Int32, dmask: cutlass.Int32, pass_idx: cutlass.Int32, ctr: cutlass.Int32, chain_in: cutlass.Int32, chain_out: cutlass.Int32, pp: cutlass.Int32{l2_sig}):")
    else:
        w(f"def {kname}(gx: cute.Tensor, gy: cute.Tensor, words: cute.Tensor, wother: cute.Tensor, ws: cute.Tensor, n: cutlass.Int32, tile0: cutlass.Int32, num_tiles: cutlass.Int32, shift: cutlass.Int32, dmask: cutlass.Int32, pass_idx: cutlass.Int32, ctr: cutlass.Int32, chain_in: cutlass.Int32, chain_out: cutlass.Int32, pp: cutlass.Int32{l2_sig}):")
    with w.block():
        w("tid, _, _ = cute.arch.thread_idx()")
        w("wid = tid >> cutlass.Int32(5)")
        w("lane = tid & cutlass.Int32(31)")
        w("smem = cutlass.memory.SmemAllocator()")
        w(f"stage = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({max(stage_words, W * D)},)), byte_alignment=16)")
        w("wcnt = stage")
        w(f"goff = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({D},)), byte_alignment=16)")
        w(f"scratch = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({W},)), byte_alignment=16)")
        w("bc = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), byte_alignment=16)")
        w("if tid == 0:")
        with w.block():
            w(f'bc[0] = cute.arch.atomic_add(ws.iterator + (cutlass.Int32({W_CTR}) + ctr), cutlass.Int32(1), sem="relaxed", scope="gpu")')
            w("bc[1] = cutlass.Int32(-1)")
        w("cute.arch.sync_threads()")
        w("tile = bc[0]")
        w("cute.arch.griddepcontrol_wait()")
        w("if tid < cutlass.Int32(256):")
        with w.block():
            w("wother[tile * cutlass.Int32(256) + tid] = cutlass.Int32(0)")
        w(f"base = (tile0 + tile) * cutlass.Int32({TILE})")
        w(f"count = cutlass.min(cutlass.Int32({TILE}), n - base)")
        w(f"full = count == cutlass.Int32({TILE})")
        w(f"wbase = wid * cutlass.Int32({32 * I}) + lane")
        w(f"gk = cute.make_tensor(gx.iterator + (base + wbase), cute.make_layout(({I},), stride=(32,)))")
        w("pad = cutlass.Int32(-1)")
        for j in range(I):
            w(f"k_{j} = pad")
        if l2_hints:
            w('l2_unch = _arch.l2_policy_frac("evict_unchanged", 1.0)')
            w('l2_ld_pol = cutlass.select_(l2_ev != cutlass.Int32(0), _arch.l2_policy_frac("evict_first", 1.0), l2_unch)')
        w("if full:")
        with w.block():
            for j in range(I):
                if l2_hints:
                    w(f"k_{j} = _tw_in(_arch.ld_global_l2(gk.iterator + cutlass.Int32({j * 32}), cutlass.Int32, l2_ld_pol, nc=True))")
                else:
                    w(f"k_{j} = _tw_in(gk[{j}])")
        w("else:")
        with w.block():
            for j in range(I):
                w(f"if wbase + cutlass.Int32({j * 32}) < count:")
                with w.block():
                    if l2_hints:
                        w(f"k_{j} = _tw_in(_arch.ld_global_l2(gk.iterator + cutlass.Int32({j * 32}), cutlass.Int32, l2_ld_pol, nc=True))")
                    else:
                        w(f"k_{j} = _tw_in(gk[{j}])")
        if has_vals:
            w(f"gv = cute.make_tensor(gvx.iterator + (base + wbase), cute.make_layout(({I},), stride=(32,)))")
            for j in range(I):
                w(f"v_{j} = {v_ct}(0)")
            w("if full:")
            with w.block():
                for j in range(I):
                    if l2_hints:
                        w(f"v_{j} = _arch.ld_global_l2(gv.iterator + cutlass.Int32({j * 32}), {v_ct}, l2_ld_pol, nc=True)")
                    else:
                        w(f"v_{j} = gv[{j}]")
            w("else:")
            with w.block():
                for j in range(I):
                    w(f"if wbase + cutlass.Int32({j * 32}) < count:")
                    with w.block():
                        if l2_hints:
                            w(f"v_{j} = _arch.ld_global_l2(gv.iterator + cutlass.Int32({j * 32}), {v_ct}, l2_ld_pol, nc=True)")
                        else:
                            w(f"v_{j} = gv[{j}]")
        w("# early per-warp counts")
        w("for k in cutlass.range_constexpr(8):")
        with w.block():
            w("wcnt[(wid << cutlass.Int32(8)) + k * cutlass.Int32(32) + lane] = cutlass.Int32(0)")
        w("cute.arch.sync_warp()")
        for j in range(I):
            w(f"dj = _dig_t(k_{j}, shift, dmask)")
            w('cute.arch.atomic_add(wcnt.iterator + ((wid << cutlass.Int32(8)) + dj), cutlass.Int32(1), sem="relaxed", scope="cta")')
        w("cute.arch.sync_threads()")
        w("c = cutlass.Int32(0)")
        w("if tid < cutlass.Int32(256):")
        with w.block():
            w(f"for ww in cutlass.range_constexpr({W}):")
            with w.block():
                w("wc = wcnt[(ww << cutlass.Int32(8)) + tid]")
                w("wcnt[(ww << cutlass.Int32(8)) + tid] = c")
                w("c = c + wc")
            w("if not full:")
            with w.block():
                w("if tid == dmask:")
                with w.block():
                    w(f"c = c - (cutlass.Int32({TILE}) - count)")
            w("st_pub = cutlass.select_(tile == cutlass.Int32(0), cutlass.Int32(2), cutlass.Int32(1))")
            w('cute.arch.store(words.iterator + (tile * cutlass.Int32(256) + tid), (c << cutlass.Int32(2)) | st_pub, sem="relaxed", scope="gpu")')
            w("if c == count:")
            with w.block():
                w("bc[1] = tid")
        w(f"ex = _block_exsum(c, scratch, tid, wid, lane, {W})")
        w("common = bc[1]")
        # Pack two 16-bit tile ranks (0..TILE-1 < 65536) per Int32 register: saves I//2 live regs
        # across sync_threads(), eliminating 64-reg spills under min_blocks_per_mp=4.
        n_rp = (I + 1) // 2
        for j in range(n_rp):
            w(f"rp_{j} = cutlass.Int32(0)")
        w("if common < cutlass.Int32(0):")
        with w.block():
            w("if tid < cutlass.Int32(256):")
            with w.block():
                w(f"for ww in cutlass.range_constexpr({W}):")
                with w.block():
                    w("wcnt[(ww << cutlass.Int32(8)) + tid] = wcnt[(ww << cutlass.Int32(8)) + tid] + ex")
            w("cute.arch.sync_threads()")
            for j in range(0, I, 2):
                pidx = j // 2
                w(f"r_lo = _rank_round(wcnt, wid, lane, _dig_t(k_{j}, shift, dmask))")
                if j + 1 < I:
                    w(f"r_hi = _rank_round(wcnt, wid, lane, _dig_t(k_{j + 1}, shift, dmask))")
                    w(f"rp_{pidx} = r_lo | (r_hi << cutlass.Int32(16))")
                else:
                    w(f"rp_{pidx} = r_lo")
            w("cute.arch.sync_threads()")
            for j in range(0, I, 2):
                pidx = j // 2
                if j + 1 < I:
                    w(f"stage[rp_{pidx} & cutlass.Int32(65535)] = k_{j}")
                    w(f"stage[cutlass.Int32(cutlass.Uint32(rp_{pidx}) >> cutlass.Uint32(16))] = k_{j + 1}")
                else:
                    w(f"stage[rp_{pidx}] = k_{j}")
        w("# decoupled look-back resolve")
        w("if tid < cutlass.Int32(256):")
        with w.block():
            w("pre = cutlass.Int32(0)")
            w("if tile == cutlass.Int32(0):")
            with w.block():
                w('cute.arch.store(words.iterator + tid, (c << cutlass.Int32(2)) | cutlass.Int32(2), sem="relaxed", scope="gpu")')
            w("else:")
            with w.block():
                w("prev = tile - cutlass.Int32(1)")
                w("done_lb = cutlass.Int32(0)")
                w("while done_lb == cutlass.Int32(0):")
                with w.block():
                    w('w_lb = cute.arch.load(words.iterator + (prev * cutlass.Int32(256) + tid), cutlass.Int32, sem="relaxed", scope="gpu")')
                    w("st_lb = w_lb & cutlass.Int32(3)")
                    w("while st_lb == cutlass.Int32(0):")
                    with w.block():
                        w('w_lb = cute.arch.load(words.iterator + (prev * cutlass.Int32(256) + tid), cutlass.Int32, sem="relaxed", scope="gpu")')
                        w("st_lb = w_lb & cutlass.Int32(3)")
                    w("pre = pre + (w_lb >> cutlass.Int32(2))")
                    w("if st_lb == cutlass.Int32(2):")
                    with w.block():
                        w("done_lb = cutlass.Int32(1)")
                    w("else:")
                    with w.block():
                        w("prev = prev - cutlass.Int32(1)")
                        w("if prev < cutlass.Int32(0):")
                        with w.block():
                            w("done_lb = cutlass.Int32(1)")
                w('cute.arch.store(words.iterator + (tile * cutlass.Int32(256) + tid), ((pre + c) << cutlass.Int32(2)) | cutlass.Int32(2), sem="relaxed", scope="gpu")')
            w("bins_in = ws[pass_idx * cutlass.Int32(256) + tid]")
            w("if chain_in >= cutlass.Int32(0):")
            with w.block():
                w(f"bins_in = ws[cutlass.Int32({W_CHAIN}) + chain_in * cutlass.Int32(256) + tid]")
            w("goff[tid] = bins_in + pre - ex")
            w("if chain_out >= cutlass.Int32(0):")
            with w.block():
                w("if tile == num_tiles - cutlass.Int32(1):")
                with w.block():
                    w(f"ws[cutlass.Int32({W_CHAIN}) + chain_out * cutlass.Int32(256) + tid] = bins_in + pre + c")
        w("cute.arch.sync_threads()")
        w("cute.arch.griddepcontrol_launch_dependents()")
        if l2_hints:
            w("k_st_pol = l2_unch")
            if has_vals:
                w("v_st_pol = l2_unch")
            w("if l2_pin > cutlass.Int32(0):")
            with w.block():
                w("k_st_pol = _arch.l2_policy_range(gy.iterator, l2_pin, n * cutlass.Int32(4))")
                if has_vals:
                    w(f"v_st_pol = _arch.l2_policy_range(gvy.iterator, l2_pin, n * cutlass.Int32({vbytes}))")
        w("if common >= cutlass.Int32(0):")
        with w.block():
            w("go = goff[common] + wbase")
            for j in range(I):
                w(f"if wbase + cutlass.Int32({j * 32}) < count:")
                with w.block():
                    if l2_hints:
                        w(f"_arch.st_global_l2(gy.iterator + (go + cutlass.Int32({j * 32})), _tw_out(k_{j}), k_st_pol)")
                    else:
                        w(f"gy[go + cutlass.Int32({j * 32})] = _tw_out(k_{j})")
                    if has_vals:
                        if l2_hints:
                            w(f"_arch.st_global_l2(gvy.iterator + (go + cutlass.Int32({j * 32})), v_{j}, v_st_pol)")
                        else:
                            w(f"gvy[go + cutlass.Int32({j * 32})] = v_{j}")
        w("else:")
        with w.block():
            if has_vals:
                for j in range(I):
                    w(f"d_{j} = cutlass.Int32(0)")
            w("if full:")
            with w.block():
                for j in range(I):
                    w(f"p = cutlass.Int32({j * T}) + tid")
                    w("kk = stage[p]")
                    w("dst = goff[_dig_t(kk, shift, dmask)] + p")
                    if l2_hints:
                        w("_arch.st_global_l2(gy.iterator + dst, _tw_out(kk), k_st_pol)")
                    else:
                        w("gy[dst] = _tw_out(kk)")
                    if has_vals:
                        w(f"d_{j} = dst")
            w("else:")
            with w.block():
                for j in range(I):
                    w(f"p = cutlass.Int32({j * T}) + tid")
                    w("if p < count:")
                    with w.block():
                        w("kk = stage[p]")
                        w("dst = goff[_dig_t(kk, shift, dmask)] + p")
                        if l2_hints:
                            w("_arch.st_global_l2(gy.iterator + dst, _tw_out(kk), k_st_pol)")
                        else:
                            w("gy[dst] = _tw_out(kk)")
                        if has_vals:
                            w(f"d_{j} = dst")
            if has_vals:
                w(f"vst = cute.make_tensor(cute.recast_ptr(stage.iterator, dtype={v_ct}), cute.make_layout(({TILE},)))")
                w("cute.arch.sync_threads()")
                for j in range(0, I, 2):
                    pidx = j // 2
                    if j + 1 < I:
                        w(f"vst[rp_{pidx} & cutlass.Int32(65535)] = v_{j}")
                        w(f"vst[cutlass.Int32(cutlass.Uint32(rp_{pidx}) >> cutlass.Uint32(16))] = v_{j + 1}")
                    else:
                        w(f"vst[rp_{pidx}] = v_{j}")
                w("cute.arch.sync_threads()")
                w("if full:")
                with w.block():
                    for j in range(I):
                        if l2_hints:
                            w(f"_arch.st_global_l2(gvy.iterator + d_{j}, vst[cutlass.Int32({j * T}) + tid], v_st_pol)")
                        else:
                            w(f"gvy[d_{j}] = vst[cutlass.Int32({j * T}) + tid]")
                w("else:")
                with w.block():
                    for j in range(I):
                        w(f"p = cutlass.Int32({j * T}) + tid")
                        w("if p < count:")
                        with w.block():
                            if l2_hints:
                                w(f"_arch.st_global_l2(gvy.iterator + d_{j}, vst[p], v_st_pol)")
                            else:
                                w(f"gvy[d_{j}] = vst[p]")
    w("")
def emit_radix_sort(w, prog, plan, tensors, scalars):
    inputs, stores, _, _ = _graph_stores(prog, plan)
    rn, out_k = next((st.node, st.out) for st in stores if st.node.op == "radix_sort")
    desc = bool(rn.attr)
    key_in = next(g for g in inputs if g.name == rn.args[0].attr[1])
    has_vals = len(rn.args) >= 2 and rn.args[1].op == "in"
    val_in = next((g for g in inputs if g.name == rn.args[1].attr[1]), None) if has_vals else None
    out_v = next((st.out for st in stores if st.node.op == "out_slot" and st.node.attr == "values"), None)
    vbytes = (val_in.dtype.width // 8) if has_vals else 0
    v_ct = (f"cutlass.{val_in.dtype.cutlass}" if has_vals else "cutlass.Int32")
    a, f, ao, fo, z1, z2, fz = _twiddle_consts(key_in.dtype, desc)
    # Padding raw key whose TwiddleIn is -1 (0xFFFFFFFF, max in bit order)
    pad_raw = _i32((-1) ^ (ao ^ ((-1 >> 31) & fo)))

    T_LG = plan["radix_sort.threads"]
    I_LG = plan["radix_sort.items"]
    TILE_LG = T_LG * I_LG
    T_SM, I_SM = 256, 8
    TILE_SM = T_SM * I_SM
    MB_SM, CO_SM = 4, 50
    SM_HI = 1 << 17 if vbytes == 8 else (1 << 18)
    if vbytes == 0:
        T_MD, I_MD, MB_MD, CO_MD, MD_HI = 256, 20, 4, 100, 1 << 22
    elif vbytes == 4:
        T_MD, I_MD, MB_MD, CO_MD, MD_HI = 384, 12, 0, 0, 1 << 21
    else:
        T_MD, I_MD, MB_MD, CO_MD, MD_HI = 256, 16, 2, 100, 1 << 20
    TILE_MD = T_MD * I_MD
    from ...arch_ops import CARD_L2_BYTES
    l2_bytes = CARD_L2_BYTES.get(plan["card"], 48 * 1024 * 1024)
    elem_bytes = 4 + vbytes
    # Planner-derived L2 transition windows from card L2 capacity and element footprint:
    #   evict_first loads: 2 * elem_bytes * n in [0.9 * L2, 8 * L2]
    #   range store pin (2/3 * L2): elem_bytes * n in [0.95 * L2, 5.5 * L2]
    L2_EV_LO = max(MD_HI + 1, (l2_bytes * 9) // (20 * elem_bytes))
    L2_V3_LO = max(L2_EV_LO, (l2_bytes * 19) // (20 * elem_bytes))
    L2_V3_HI = (l2_bytes * 11) // (2 * elem_bytes)
    L2_PIN_BYTES = (l2_bytes * 2) // 3
    S_T = 256
    S_I = 8 if vbytes == 8 else 16
    S_TILE = S_T * S_I

    # Optional begin_bit / end_bit scalar inputs
    sc_names = {g.name for g in scalars}
    has_bits = "begin_bit" in sc_names and "end_bit" in sc_names

    w(f"TILE_LG = {TILE_LG}")
    w(f"TILE_MD = {TILE_MD}")
    w(f"TILE_SM = {TILE_SM}")
    w(f"S_TILE = {S_TILE}")
    w(f"SM_HI = {SM_HI}")
    w(f"MD_HI = {MD_HI}")
    w(f"L2_EV_LO = {L2_EV_LO}")
    w(f"L2_V3_LO = {L2_V3_LO}")
    w(f"L2_V3_HI = {L2_V3_HI}")
    w(f"PORTION_ITEMS = {PORTION_ITEMS}")
    w(f"RS_WS_WORDS = {RS_WS_WORDS}")
    w("")
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("from sleek.dsl._device import arch_ops as _arch")
        _emit_twiddle_helpers(w, a, f, ao, fo, z1, z2, fz)
        _emit_rank_and_scan_helpers(w)

        # 1. Single-tile kernel (n <= S_TILE)
        w("@cute.kernel")
        if has_vals:
            w("def k_single(gx: cute.Tensor, gy: cute.Tensor, gvx: cute.Tensor, gvy: cute.Tensor, n: cutlass.Int32, begin: cutlass.Int32, end: cutlass.Int32):")
        else:
            w("def k_single(gx: cute.Tensor, gy: cute.Tensor, n: cutlass.Int32, begin: cutlass.Int32, end: cutlass.Int32):")
        with w.block():
            w("tid, _, _ = cute.arch.thread_idx()")
            w("wid = tid >> cutlass.Int32(5)")
            w("lane = tid & cutlass.Int32(31)")
            w("smem = cutlass.memory.SmemAllocator()")
            w(f"hist = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({(S_T // 32) * D},)), byte_alignment=16)")
            w(f"kst = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({S_TILE},)), byte_alignment=16)")
            if has_vals:
                w(f"vst = smem.allocate_tensor({v_ct}, cute.make_layout(({S_TILE},)), byte_alignment=16)")
            w(f"excl = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({D},)), byte_alignment=16)")
            w(f"scratch = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({S_T // 32},)), byte_alignment=16)")
            w(f"wbase = wid * cutlass.Int32({32 * S_I}) + lane")
            w(f"keys = cute.make_rmem_tensor(({S_I},), cutlass.Int32)")
            if has_vals:
                w(f"vals = cute.make_rmem_tensor(({S_I},), {v_ct})")
            w(f"for j in cutlass.range_constexpr({S_I}):")
            with w.block():
                w("k = cutlass.Int32(-1)")
                w("if wbase + j * cutlass.Int32(32) < n:")
                with w.block():
                    w("k = gx[wbase + j * cutlass.Int32(32)]")
                w("keys[j] = k")
                if has_vals:
                    w(f"v = {v_ct}(0)")
                    w("if wbase + j * cutlass.Int32(32) < n:")
                    with w.block():
                        w("v = gvx[wbase + j * cutlass.Int32(32)]")
                    w("vals[j] = v")
            w(f"digs = cute.make_rmem_tensor(({S_I},), cutlass.Int32)")
            w(f"ranks = cute.make_rmem_tensor(({S_I},), cutlass.Int32)")
            w("for p in cutlass.range(cutlass.Int32(4)):")
            with w.block():
                w("shift = begin + p * cutlass.Int32(8)")
                w("if shift < end:")
                with w.block():
                    w("bits = cutlass.min(cutlass.Int32(8), end - shift)")
                    w("dmask = (cutlass.Int32(1) << bits) - cutlass.Int32(1)")
                    w(f"for j in cutlass.range_constexpr({S_I}):")
                    with w.block():
                        w("d = dmask")
                        w("if wbase + j * cutlass.Int32(32) < n:")
                        with w.block():
                            w("d = _dig_raw(keys[j], shift, dmask)")
                        w("digs[j] = d")
                    w("for q in cutlass.range_constexpr(8):")
                    with w.block():
                        w("hist[(wid << cutlass.Int32(8)) + q * cutlass.Int32(32) + lane] = cutlass.Int32(0)")
                    w("cute.arch.sync_warp()")
                    w(f"for j in cutlass.range_constexpr({S_I}):")
                    with w.block():
                        w("ranks[j] = _rank_round(hist, wid, lane, digs[j])")
                    w("cute.arch.sync_threads()")
                    w("c = cutlass.Int32(0)")
                    w(f"for ww in cutlass.range_constexpr({S_T // 32}):")
                    with w.block():
                        w("wc = hist[(ww << cutlass.Int32(8)) + tid]")
                        w("hist[(ww << cutlass.Int32(8)) + tid] = c")
                        w("c = c + wc")
                    w("if tid == dmask:")
                    with w.block():
                        w(f"c = c - (cutlass.Int32({S_TILE}) - n)")
                    w(f"ex = _block_exsum(c, scratch, tid, wid, lane, {S_T // 32})")
                    w("excl[tid] = ex")
                    w("cute.arch.sync_threads()")
                    w(f"for j in cutlass.range_constexpr({S_I}):")
                    with w.block():
                        w("if wbase + j * cutlass.Int32(32) < n:")
                        with w.block():
                            w("pos = excl[digs[j]] + hist[(wid << cutlass.Int32(8)) + digs[j]] + ranks[j]")
                            w("kst[pos] = keys[j]")
                            if has_vals:
                                w("vst[pos] = vals[j]")
                    w("cute.arch.sync_threads()")
                    w(f"for j in cutlass.range_constexpr({S_I}):")
                    with w.block():
                        w("if wbase + j * cutlass.Int32(32) < n:")
                        with w.block():
                            w("keys[j] = kst[wbase + j * cutlass.Int32(32)]")
                            if has_vals:
                                w("vals[j] = vst[wbase + j * cutlass.Int32(32)]")
                    w("cute.arch.sync_threads()")
            w(f"for j in cutlass.range_constexpr({S_I}):")
            with w.block():
                w("if wbase + j * cutlass.Int32(32) < n:")
                with w.block():
                    w("gy[wbase + j * cutlass.Int32(32)] = keys[j]")
                    if has_vals:
                        w("gvy[wbase + j * cutlass.Int32(32)] = vals[j]")
        w("")

        # 2. Init workspace kernel
        w("@cute.kernel")
        w("def k_init(ws: cute.Tensor):")
        with w.block():
            w("tid, _, _ = cute.arch.thread_idx()")
            w("bid, _, _ = cute.arch.block_idx()")
            w("i = bid * cutlass.Int32(256) + tid")
            w(f"if i < cutlass.Int32({RS_WS_WORDS}):")
            with w.block():
                w("ws[i] = cutlass.Int32(0)")
            w("cute.arch.griddepcontrol_launch_dependents()")
        w("")

        # 3. Single-pass 4-way radix histogram kernel (128 threads x 16 items, 4 sub-histograms)
        w("@cute.kernel")
        w("def k_hist(gx: cute.Tensor, ws: cute.Tensor, n: cutlass.Int32, num_ctas: cutlass.Int32, npass: cutlass.Int32, s0: cutlass.Int32, dmask3: cutlass.Int32):")
        with w.block():
            w("tid, _, _ = cute.arch.thread_idx()")
            w("bid, _, _ = cute.arch.block_idx()")
            w("smem = cutlass.memory.SmemAllocator()")
            w(f"h = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({HIST_WORDS * HIST_PARTS},)), byte_alignment=16)")
            w(f"for k in cutlass.range_constexpr({HIST_WORDS * HIST_PARTS // HIST_T}):")
            with w.block():
                w(f"h[k * cutlass.Int32({HIST_T}) + tid] = cutlass.Int32(0)")
            w("cute.arch.sync_threads()")
            w(f"part = (tid & cutlass.Int32({HIST_PARTS - 1})) * cutlass.Int32({HIST_WORDS})")
            w(f"t0 = bid * cutlass.Int32({HIST_T * HIST_I})")
            w("while cutlass.Uint32(t0) < cutlass.Uint32(n):")
            with w.block():
                for j in range(HIST_I):
                    w(f"i = t0 + cutlass.Int32({j * HIST_T}) + tid")
                    w("k = cutlass.Int32(0)")
                    w("if i < n:")
                    with w.block():
                        w("k = gx[i]")
                    w("kt = _tw_in(k)")
                    if fz:
                        w(f"kt = cutlass.Int32(cutlass.select_(kt == cutlass.Int32({z1}), cutlass.Int32({z2}), kt))")
                    w(f"ks_{j} = kt")
                    w(f"inc_{j} = cutlass.select_(i < n, cutlass.Int32(1), cutlass.Int32(0))")
                w("for p in cutlass.range(npass):")
                with w.block():
                    w("mask = cutlass.select_(p == npass - cutlass.Int32(1), dmask3, cutlass.Int32(255))")
                    w("sp = cutlass.Uint32(s0 + cutlass.Int32(8) * p)")
                    for j in range(HIST_I):
                        w(f"d = cutlass.Int32((cutlass.Uint32(ks_{j}) >> sp) & cutlass.Uint32(mask))")
                        w(f'cute.arch.atomic_add(h.iterator + (part + p * cutlass.Int32(256) + d), inc_{j}, sem="relaxed", scope="cta")')
                w(f"t0 = t0 + num_ctas * cutlass.Int32({HIST_T * HIST_I})")
            w("cute.arch.sync_threads()")
            w("cute.arch.griddepcontrol_wait()")
            w(f"for k in cutlass.range_constexpr({HIST_WORDS // HIST_T}):")
            with w.block():
                w(f"idx = k * cutlass.Int32({HIST_T}) + tid")
                w("v = h[idx]")
                w(f"for q in cutlass.range_constexpr(1, {HIST_PARTS}):")
                with w.block():
                    w(f"v = v + h[q * cutlass.Int32({HIST_WORDS}) + idx]")
                w("if v != cutlass.Int32(0):")
                with w.block():
                    w('cute.arch.atomic_add(ws.iterator + idx, v, sem="relaxed", scope="gpu")')
            w("cute.arch.griddepcontrol_launch_dependents()")
        w("")

        # 4. Per-pass 256-bin exclusive sum kernel
        w("@cute.kernel")
        w("def k_exsum(ws: cute.Tensor):")
        with w.block():
            w("tid, _, _ = cute.arch.thread_idx()")
            w("p, _, _ = cute.arch.block_idx()")
            w("wid = tid >> cutlass.Int32(5)")
            w("lane = tid & cutlass.Int32(31)")
            w("smem = cutlass.memory.SmemAllocator()")
            w("scratch = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)")
            w("cute.arch.griddepcontrol_wait()")
            w("v = ws[p * cutlass.Int32(256) + tid]")
            w("ex = _block_exsum(v, scratch, tid, wid, lane, 8)")
            w("ws[p * cutlass.Int32(256) + tid] = ex")
            w("cute.arch.griddepcontrol_launch_dependents()")
        w("")

        # 5. Init look-back kernel (pass 0 only; passes >= 1 clean inline!)
        w("@cute.kernel")
        w("def k_init_lb(words: cute.Tensor, nwords: cutlass.Int32):")
        with w.block():
            w("tid, _, _ = cute.arch.thread_idx()")
            w("bid, _, _ = cute.arch.block_idx()")
            w("cute.arch.griddepcontrol_wait()")
            w("i = bid * cutlass.Int32(256) + tid")
            w("if i < nwords:")
            with w.block():
                w("words[i] = cutlass.Int32(0)")
            w("cute.arch.griddepcontrol_launch_dependents()")
        w("")

        # 6. Onesweep pass kernels (small-n, mid-n, large-n with runtime L2 policy handles)
        _emit_pass_kernel(w, "k_pass_sm", T=T_SM, I=I_SM, has_vals=has_vals, v_ct=v_ct, vbytes=vbytes, pad_raw=pad_raw)
        _emit_pass_kernel(w, "k_pass_md", T=T_MD, I=I_MD, has_vals=has_vals, v_ct=v_ct, vbytes=vbytes, pad_raw=pad_raw)
        _emit_pass_kernel(w, "k_pass_lg", T=T_LG, I=I_LG, has_vals=has_vals, v_ct=v_ct, vbytes=vbytes, pad_raw=pad_raw, l2_hints=True)

        # 7. Host orchestrator
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w(f"n = cute.size({key_in.name}, mode=[1])")
            w("if n > cutlass.Int32(0):")
            with w.block():
                if has_bits:
                    w("b0 = begin_bit")
                    w("b1 = end_bit")
                else:
                    w("b0 = cutlass.Int32(0)")
                    w("b1 = cutlass.Int32(32)")
                w(f"gx0 = cute.make_tensor(cute.recast_ptr({key_in.name}.iterator, dtype=cutlass.Int32), cute.make_layout((n,)))")
                w(f"gy0 = cute.make_tensor(cute.recast_ptr({out_k.name}.iterator, dtype=cutlass.Int32), cute.make_layout((n,)))")
                w("gt0 = cute.make_tensor(cute.recast_ptr(tmp_k.iterator, dtype=cutlass.Int32), cute.make_layout((n,)))")
                if has_vals:
                    w(f"gvx0 = cute.make_tensor({val_in.name}.iterator, cute.make_layout((n,)))")
                    w(f"gvy0 = cute.make_tensor({out_v.name}.iterator, cute.make_layout((n,)))")
                    w("gvt0 = cute.make_tensor(tmp_v.iterator, cute.make_layout((n,)))")
                w(f"if n <= cutlass.Int32({S_TILE}):")
                with w.block():
                    if has_vals:
                        w(f"k_single(gx0, gy0, gvx0, gvy0, n, b0, b1).launch(grid=[1, 1, 1], block=[{S_T}, 1, 1], stream=stream)")
                    else:
                        w(f"k_single(gx0, gy0, n, b0, b1).launch(grid=[1, 1, 1], block=[{S_T}, 1, 1], stream=stream)")
                w("else:")
                with w.block():
                    w("nbits = b1 - b0")
                    w("npass = (nbits + cutlass.Int32(7)) >> cutlass.Int32(3)")
                    w("last_bits = nbits - (npass - cutlass.Int32(1)) * cutlass.Int32(8)")
                    w("dmask3 = (cutlass.Int32(1) << last_bits) - cutlass.Int32(1)")
                    w(f"k_init(rs_ws).launch(grid=[{(RS_WS_WORDS + 255) // 256}, 1, 1], block=[256, 1, 1], stream=stream, use_pdl=True)")
                    w(f"h_ctas = cutlass.min((n + cutlass.Int32({HIST_T * HIST_I - 1})) // cutlass.Int32({HIST_T * HIST_I}), cutlass.Int32(420))")
                    w(f"k_hist(gx0, rs_ws, n, h_ctas, npass, b0, dmask3).launch(grid=[h_ctas, 1, 1], block=[{HIST_T}, 1, 1], stream=stream, use_pdl=True)")
                    w("k_exsum(rs_ws).launch(grid=[npass, 1, 1], block=[256, 1, 1], stream=stream, use_pdl=True)")
                    w(f"use_sm = n <= cutlass.Int32({SM_HI})")
                    w(f"use_md = (n > cutlass.Int32({SM_HI})) & (n <= cutlass.Int32({MD_HI}))")
                    w(f"l2_ev_flag = cutlass.select_((n >= cutlass.Int32({L2_EV_LO})) & (n <= cutlass.Int32({L2_V3_HI})), cutlass.Int32(1), cutlass.Int32(0))")
                    w(f"l2_pin_val = cutlass.select_((n >= cutlass.Int32({L2_V3_LO})) & (n <= cutlass.Int32({L2_V3_HI})), cutlass.Int32({L2_PIN_BYTES}), cutlass.Int32(0))")
                    w(f"tile_sz = cutlass.select_(use_sm, cutlass.Int32({TILE_SM}), cutlass.select_(use_md, cutlass.Int32({TILE_MD}), cutlass.Int32({TILE_LG})))")
                    w("total_tiles = (n + tile_sz - cutlass.Int32(1)) // tile_sz")
                    w(f"max_pt = cutlass.Int32({PORTION_ITEMS}) // tile_sz")
                    w("num_portions = (total_tiles + max_pt - cutlass.Int32(1)) // max_pt")
                    w("# ping-pong so final pass ALWAYS lands in gy0 (gvy0): even npass starts gx0->gt0, odd starts gx0->gy0")
                    w("odd_passes = (npass & cutlass.Int32(1)) != cutlass.Int32(0)")
                    w("# Dynamic pointer selection via Int64 addresses: each pass kernel is traced/compiled ONCE (8x faster compile)")
                    w("a_gx = _arch.ptr_to_i64(gx0.iterator)")
                    w("a_gy = _arch.ptr_to_i64(gy0.iterator)")
                    w("a_gt = _arch.ptr_to_i64(gt0.iterator)")
                    if has_vals:
                        w("a_gvx = _arch.ptr_to_i64(gvx0.iterator)")
                        w("a_gvy = _arch.ptr_to_i64(gvy0.iterator)")
                        w("a_gvt = _arch.ptr_to_i64(gvt0.iterator)")
                    w("a_lb0 = _arch.ptr_to_i64(rs_lb0.iterator)")
                    w("a_lb1 = _arch.ptr_to_i64(rs_lb1.iterator)")
                    w("lb_len = cute.size(rs_lb0, mode=[0])")
                    w("for p in cutlass.range(npass):")
                    with w.block():
                        w("shift = b0 + p * cutlass.Int32(8)")
                        w("dmask = cutlass.select_(p == npass - cutlass.Int32(1), dmask3, cutlass.Int32(255))")
                        w("p_even = (p & cutlass.Int32(1)) == cutlass.Int32(0)")
                        w("p_odd = (p & cutlass.Int32(1)) != cutlass.Int32(0)")
                        w("to_out = cutlass.select_(odd_passes, p_even, p_odd)")
                        w("from_in = p == cutlass.Int32(0)")
                        w("a_sk = cutlass.select_(from_in, a_gx, cutlass.select_(to_out, a_gt, a_gy))")
                        w("a_dk = cutlass.select_(to_out, a_gy, a_gt)")
                        w("src_k = cute.make_tensor(cute.make_ptr(cutlass.Int32, a_sk, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((n,)))")
                        w("dst_k = cute.make_tensor(cute.make_ptr(cutlass.Int32, a_dk, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((n,)))")
                        if has_vals:
                            w("a_sv = cutlass.select_(from_in, a_gvx, cutlass.select_(to_out, a_gvt, a_gvy))")
                            w("a_dv = cutlass.select_(to_out, a_gvy, a_gvt)")
                            w(f"src_v = cute.make_tensor(cute.make_ptr({v_ct}, a_sv, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((n,)))")
                            w(f"dst_v = cute.make_tensor(cute.make_ptr({v_ct}, a_dv, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((n,)))")
                        w("for por in cutlass.range(num_portions):")
                        with w.block():
                            w("t0 = por * max_pt")
                            w("nt = cutlass.min(max_pt, total_tiles - t0)")
                            w("cin = cutlass.select_(por > cutlass.Int32(0), (por - cutlass.Int32(1)) & cutlass.Int32(1), cutlass.Int32(-1))")
                            w("cout = cutlass.select_(t0 + nt < total_tiles, por & cutlass.Int32(1), cutlass.Int32(-1))")
                            w("ctr = p * num_portions + por")
                            w("pp = ctr")
                            w("use_lb0 = (pp & cutlass.Int32(1)) == cutlass.Int32(0)")
                            w("a_lbc = cutlass.select_(use_lb0, a_lb0, a_lb1)")
                            w("a_lbo = cutlass.select_(use_lb0, a_lb1, a_lb0)")
                            w("lb_cur = cute.make_tensor(cute.make_ptr(cutlass.Int32, a_lbc, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((lb_len,)))")
                            w("lb_oth = cute.make_tensor(cute.make_ptr(cutlass.Int32, a_lbo, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((lb_len,)))")
                            w("need_init = (pp == cutlass.Int32(0)) | ((por == cutlass.Int32(0)) & (num_portions > cutlass.Int32(1)))")
                            w("if need_init:")
                            with w.block():
                                w("lb_words = nt * cutlass.Int32(256)")
                                w("k_init_lb(lb_cur, lb_words).launch(grid=[(lb_words + cutlass.Int32(255)) // cutlass.Int32(256), 1, 1], block=[256, 1, 1], stream=stream, use_pdl=True)")
                            lb_sm = f"max_number_threads=[{T_SM}, 1, 1], min_blocks_per_mp={MB_SM}, preferred_smem_carveout={CO_SM}"
                            lb_md = (f", max_number_threads=[{T_MD}, 1, 1], min_blocks_per_mp={MB_MD}, preferred_smem_carveout={CO_MD}"
                                     if MB_MD else "")
                            a_base = "src_k, dst_k, src_v, dst_v" if has_vals else "src_k, dst_k"
                            tail = "lb_cur, lb_oth, rs_ws, n, t0, nt, shift, dmask, p, ctr, cin, cout, pp"
                            w("if use_sm:")
                            with w.block():
                                w(f"k_pass_sm({a_base}, {tail}).launch(grid=[nt, 1, 1], block=[{T_SM}, 1, 1], stream=stream, use_pdl=True, {lb_sm})")
                            w("elif use_md:")
                            with w.block():
                                w(f"k_pass_md({a_base}, {tail}).launch(grid=[nt, 1, 1], block=[{T_MD}, 1, 1], stream=stream, use_pdl=True{lb_md})")
                            w("else:")
                            with w.block():
                                w(f"k_pass_lg({a_base}, {tail}, l2_ev_flag, l2_pin_val).launch(grid=[nt, 1, 1], block=[{T_LG}, 1, 1], stream=stream, use_pdl=True)")
        w("")
        w("return host")
    w("")
    w("")
def _verify_shapes_radix_sort(prog, plan):
    return [(1, 137), (1, 4096), (1, 16385), (1, 300003)]
RADIX_SORT_SPEC = register(FamilySpec(
    decl=RADIX_SORT_DECL,
    emit_fn=emit_radix_sort,
    explain_flow_fn=lambda plan: (
        f"pure cute.arch Onesweep PDL pipeline (single-tile 256x16 <= 4096; small-n 256x8 <= 2^18; "
        f"large-n {plan['radix_sort.threads']}x{plan['radix_sort.items']} tile={plan['radix_sort.tile']} above): "
        "4-part smem histogram -> per-pass 256-bin exsum -> 8-round vote_ballot_sync stable warp rank + "
        "relaxed gpu-scope decoupled look-back + inline ping-pong cleanup + Blackwell PDL"
    ),
    explain_launch_fn=lambda plan: f", tile = {plan['radix_sort.tile']}, threads = {plan['radix_sort.threads']}",
    verify_shapes_fn=_verify_shapes_radix_sort,
    example_ext_fn=lambda ir, plan: f'{{"R": rows, "C": cols, "WS": 1664, "LB": max(1, -(-min(cols, 1 << 28) // (2048 if cols <= 262144 else {plan["radix_sort.tile"]}))) * 256}}',
))
