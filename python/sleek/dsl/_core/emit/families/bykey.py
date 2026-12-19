# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Single-pass decoupled look-back key-segmented & RLE emitters:
  - ``rle``: run-length encode (keys -> unique, lengths, num)
  - ``ntr``: non-trivial runs (keys -> offsets, lengths, num)
  - ``rbk``: reduce-by-key (keys, vals -> unique, aggs, num)
  - ``sbk``: inclusive/exclusive scan-by-key (keys, vals[, init] -> out)"""

from __future__ import annotations

from ...lfam.registry import get as declared_family
from .block_ops import (
    emit_tile_launch,
    emit_warp_transpose_load_1d,
    emit_warp_transpose_store_1d,
    read_lb_plan,
)
from .common import _args, _free_stores, _params
from .lookback import emit_epoch_lookback_pair, emit_pair_comb, emit_pair_comb_helper
from .registry import FamilySpec, lookback_verify_shapes, register
from .scan import _IDENT_CODE, _comb

def _find_primary(prog, op_name):
    primary, primary_out = None, None
    slots = {}
    for st in _free_stores(prog):
        if st.node.op == op_name:
            primary, primary_out = st.node, st.out
        elif st.node.op == "out_slot":
            slots[st.node.attr] = st.out
    if primary is None or primary_out is None:
        raise AssertionError(f"{op_name} family without primary store")
    return primary, primary_out, slots
def _emit_pair_block_scan(w, *, mode, v_comb, v_ct, W, ident_v):
    """Emit warp-level + block-level exclusive scan of pair ``(agg_k, agg_v)`` -> ``(total_k, total_v)`` and ``(excl_k_t, excl_v_t)``."""
    empty_k = "cutlass.Int32(0)" if mode == "dual_sum" else "cutlass.Int32(-1)"
    w("ik = agg_k")
    w("iv = agg_v")
    for off in (1, 2, 4, 8, 16):
        w(f"uk_{off} = cute.arch.shuffle_sync_up(ik, {off})")
        w(f"uv_{off} = cute.arch.shuffle_sync_up(iv, {off})")
        w(f"if lane >= {off}:")
        with w.block():
            emit_pair_comb(w, mode=mode, v_comb=v_comb, ak=f"uk_{off}", av=f"uv_{off}", bk="ik", bv="iv",
                           dst_k="ik", dst_v="iv", v_ct=v_ct)
    w("if lane == 31:")
    with w.block():
        w("sWarpK[wid] = ik")
        w("sWarpV[wid] = iv")
    w("cute.arch.sync_threads()")
    w("total_k = sWarpK[0]")
    w(f"total_v = {v_ct}(sWarpV[0])")
    w("woff_k = sWarpK[0]")
    w(f"woff_v = {v_ct}(sWarpV[0])")
    for wi in range(1, W):
        w(f"tk_{wi} = sWarpK[{wi}]")
        w(f"tv_{wi} = {v_ct}(sWarpV[{wi}])")
        emit_pair_comb(w, mode=mode, v_comb=v_comb, ak="total_k", av="total_v", bk=f"tk_{wi}", bv=f"tv_{wi}",
                       dst_k="total_k", dst_v="total_v", v_ct=v_ct)
        emit_pair_comb(w, mode=mode, v_comb=v_comb, ak="woff_k", av="woff_v", bk=f"tk_{wi}", bv=f"tv_{wi}",
                       dst_k="_nwk", dst_v="_nwv", v_ct=v_ct)
        w(f"woff_k = cutlass.Int32(cutlass.select_(wid > cutlass.Int32({wi}), _nwk, woff_k))")
        w(f"woff_v = {v_ct}(cutlass.select_(wid > cutlass.Int32({wi}), _nwv, woff_v))")
    w(f"wb_k = {empty_k}")
    w(f"wb_v = {ident_v}")
    w("if wid > 0:")
    with w.block():
        w("wb_k = woff_k")
        w("wb_v = woff_v")
    w("pk_w = cute.arch.shuffle_sync_up(ik, 1)")
    w("pv_w = cute.arch.shuffle_sync_up(iv, 1)")
    w("excl_k_t = wb_k")
    w("excl_v_t = wb_v")
    w("if lane > 0:")
    with w.block():
        emit_pair_comb(w, mode=mode, v_comb=v_comb, ak="wb_k", av="wb_v", bk="pk_w", bv="pv_w",
                       dst_k="excl_k_t", dst_v="excl_v_t", v_ct=v_ct)
def _emit_rle_scatter_items(w, *, I, kind, v_comb, smem_mode, full_tile, write_k=True, write_v=True, sv_off=0):
    """Emit per-thread run-completion scatter loop using 1-register ``hmask`` (skips threads with zero run heads)."""
    v_dst = f"sv[loc + cutlass.Int32({sv_off})]" if sv_off else "sv[loc]"
    w("if hmask != cutlass.Int32(0):")
    ctx_hm = w.block()
    ctx_hm.__enter__()
    for j in range(I):
        prev_e = "prev_0" if j == 0 else f"rk_arr[{j - 1}]"
        val_e = "cutlass.Int32(1)" if kind == "rle" else f"rv_arr[{j}]"
        h_bit = f"(hmask & cutlass.Int32({1 << j})) != cutlass.Int32(0)"
        if not full_tile:
            w(f"if b0 + cutlass.Int32({j}) < cnt:")
            ctx_in = w.block()
            ctx_in.__enter__()
        else:
            ctx_in = None
        try:
            if j == 0:
                w("if bid == cutlass.Int32(0) and tid == 0:")
                with w.block():
                    w("ck = cutlass.Int32(0)")
                    w(f"cv = {val_e}")
                w("else:")
                with w.block():
                    w(f"if {h_bit}:")
                    with w.block():
                        if smem_mode:
                            w("loc = ck - out0")
                            if write_k:
                                w("sk[loc] = prev_0")
                            if write_v:
                                w(f"{v_dst} = cv")
                        else:
                            if write_k:
                                w("g_uk[ck] = prev_0")
                            if write_v:
                                w("g_uv[ck] = cv")
                        w("ck = ck + cutlass.Int32(1)")
                        w(f"cv = {val_e}")
                    w("else:")
                    with w.block():
                        w(f"cv = {v_comb('cv', val_e)}")
            else:
                w(f"if {h_bit}:")
                with w.block():
                    if smem_mode:
                        w("loc = ck - out0")
                        if write_k:
                            w(f"sk[loc] = {prev_e}")
                        if write_v:
                            w(f"{v_dst} = cv")
                    else:
                        if write_k:
                            w(f"g_uk[ck] = {prev_e}")
                        if write_v:
                            w("g_uv[ck] = cv")
                    w("ck = ck + cutlass.Int32(1)")
                    w(f"cv = {val_e}")
                w("else:")
                with w.block():
                    w(f"cv = {v_comb('cv', val_e)}")
        finally:
            if ctx_in is not None:
                ctx_in.__exit__(None, None, None)
    ctx_hm.__exit__(None, None, None)
def _emit_aliased_prologue(w, *, k_name, k_ct, v_ct, SMEM_N, W, need_sv=True, separate_sv=0):
    """Emit thread/block indices, padded smem buffer(s), warp/broadcast smem, and 1-D key view."""
    w("tid, _, _ = cute.arch.thread_idx()")
    w("bid, _, _ = cute.arch.block_idx()")
    w("wid = tid >> 5")
    w("lane = tid & 31")
    w("smem = cutlass.memory.SmemAllocator()")
    w(f"sBuf = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({SMEM_N},)), byte_alignment=16)")
    w(f"sk = cute.recast_tensor(sBuf, {k_ct})")
    if separate_sv > 0:
        w(f"sVal = smem.allocate_tensor({v_ct}, cute.make_layout(({separate_sv},)), byte_alignment=16)")
        w(f"sv = cute.recast_tensor(sBuf, {v_ct})")
    elif need_sv:
        w(f"sv = cute.recast_tensor(sBuf, {v_ct})")
    w(f"sWarpK = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({W},)), byte_alignment=16)")
    w(f"sWarpV = smem.allocate_tensor({v_ct}, cute.make_layout(({W},)), byte_alignment=16)")
    w("sBcK = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), byte_alignment=16)")
    w("sBcV = smem.allocate_tensor({v_ct}, cute.make_layout((1,)), byte_alignment=16)".format(v_ct=v_ct))
    w(f"n = {k_name}.shape[1]")
    w(f"g_k = cute.make_tensor({k_name}.iterator, cute.make_layout((n,), stride=(1,)))")
def _emit_warp_prev_0(w, *, k_ct):
    """Load item -1 of this lane's blocked key run from its own warp's padded smem (or g_k[wbase-1] for lane 0): zero CTA barrier."""
    w(f"prev_0 = {k_ct}(0)")
    w("if lane > 0:")
    with w.block():
        w("pm1 = wb0 - cutlass.Int32(1)")
        w(f"prev_0 = {k_ct}(sk[ws0 + pm1 + (pm1 >> 5)])")
    w("elif wbase > cutlass.Int32(0):")
    with w.block():
        w("prev_0 = g_k[wbase - cutlass.Int32(1)]")
def _emit_warp_next_last(w, *, k_ct, I):
    """Load item I of this lane's blocked key run from its own warp's padded smem (or g_k[wbase+32*I] for lane 31): zero CTA barrier."""
    WT = 32 * I
    w(f"next_last = {k_ct}(0)")
    w("if lane < 31:")
    with w.block():
        w(f"np1 = wb0 + cutlass.Int32({I})")
        w(f"next_last = {k_ct}(sk[ws0 + np1 + (np1 >> 5)])")
    w(f"elif wbase + cutlass.Int32({WT}) < n:")
    with w.block():
        w(f"next_last = g_k[wbase + cutlass.Int32({WT})]")
def _emit_rle_or_rbk(w, ir, plan, tensors, scalars, *, kind):
    """Shared emitter for ``rle`` (constant 1 values, add) and ``rbk`` (general values, add/min/max).
    Coalesced 128-bit striped loads -> bank-conflict-free padded smem + 1-register ``hmask`` bitmask."""
    sn, out_k_t, slots = _find_primary(ir, kind)
    k_node = sn.args[0]
    k_name = k_node.attr[1]
    k_ct = f"cutlass.{k_node.dtype.cutlass}"
    if kind == "rle":
        op_name = "add"
        v_dn, v_ct = "int32", "cutlass.Int32"
        v_name = None
        out_v_t = slots["lengths"]
    else:
        op_name = sn.attr
        v_node = sn.args[1]
        v_name = v_node.attr[1]
        v_dn = v_node.dtype.name
        v_ct = f"cutlass.{v_node.dtype.cutlass}"
        out_v_t = slots["aggs"]
    num_t = slots["num"]
    v_is_float = v_dn == "float32"
    ident_v = _IDENT_CODE[(v_dn, op_name)]
    v_comb = lambda a, b: _comb(op_name, v_ct, v_is_float, a, b)

    T, I, VEC, TILE, W, SMEM_N, first_ns, spin_ns, delay_grid, watchdog, withhold, budget, div32 = read_lb_plan(plan, kind)
    HALF = TILE // 2

    w(f"ITEMS = {I}")
    w(f"TILE = {TILE}")
    w(f"VEC = {VEC}")
    w("")
    w("def make_kernel(allow_racy=False):")
    with w.block():
        if kind == "rle" and VEC == 4:
            w("from sleek.dsl._device import arch_ops as _arch")
        emit_pair_comb_helper(w, mode="segment", v_comb=v_comb, v_ct=v_ct)

        def _emit_body(kname, *, direct_load: bool, l2_stream: bool):
            w("@cute.kernel")
            w(f"def {kname}({_params(tensors, scalars)}):")
            with w.block():
                _emit_aliased_prologue(w, k_name=k_name, k_ct=k_ct, v_ct=v_ct, SMEM_N=SMEM_N, W=W, need_sv=True, separate_sv=0)
                if v_name is not None:
                    w(f"g_v = cute.make_tensor({v_name}.iterator, cute.make_layout((n,), stride=(1,)))")
                w(f"g_uk = cute.make_tensor({out_k_t.name}.iterator, cute.make_layout((n,), stride=(1,)))")
                w(f"g_uv = cute.make_tensor({out_v_t.name}.iterator, cute.make_layout((n,), stride=(1,)))")
                w(f"ident_v = {ident_v}")
                w(f"nt = (n + cutlass.Int32({TILE - 1})) // cutlass.Int32({TILE})")
                w(f"base = bid * cutlass.Int32({TILE})")
                w(f"cnt = cutlass.min(cutlass.Int32({TILE}), n - base)")
                if direct_load:
                    w("# 1. direct 128-bit blocked load into registers + warp-shuffle prev_0 (zero SMEM transpose, zero barriers)")
                    w(f"b0 = tid * cutlass.Int32({I})")
                    w(f"rk_arr = cute.make_rmem_tensor(({I},), {k_ct})")
                    w(f"if cnt == cutlass.Int32({TILE}):")
                    with w.block():
                        w("g_kv = cute.zipped_divide(g_k, (4,))")
                        w(f"vbase_t = bid * cutlass.Int32({TILE // 4}) + tid * cutlass.Int32({I // 4})")
                        for c in range(I // 4):
                            w(f"kv_{c} = g_kv[(None, vbase_t + cutlass.Int32({c}))].load()")
                            for sub in range(4):
                                w(f"rk_arr[{c * 4 + sub}] = kv_{c}[{sub}]")
                    w("else:")
                    with w.block():
                        w(f"for j in cutlass.range_constexpr({I}):")
                        with w.block():
                            w(f"ev = {k_ct}(0)")
                            w("if b0 + cutlass.Int32(j) < cnt:")
                            with w.block():
                                w("ev = g_k[base + b0 + cutlass.Int32(j)]")
                            w("rk_arr[j] = ev")
                    w(f"prev_0 = {k_ct}(cute.arch.shuffle_sync_up(rk_arr[{I - 1}], 1))")
                    w("if lane == 0:")
                    with w.block():
                        w("if (base + b0 > cutlass.Int32(0)) & (b0 < cnt):")
                        with w.block():
                            w("prev_0 = g_k[base + b0 - cutlass.Int32(1)]")
                        w("else:")
                        with w.block():
                            w(f"prev_0 = {k_ct}(0)")
                elif l2_stream:
                    WT = 32 * I
                    WS = WT + (WT >> 5)
                    w("# 1. warp-local coalesced 128-bit streaming load (L2 evict_first above 32 MiB) -> per-warp padded smem")
                    w(f"ws0 = wid * cutlass.Int32({WS})")
                    w(f"wbase = base + wid * cutlass.Int32({WT})")
                    w(f"b0 = tid * {I}")
                    w(f"wb0 = lane * {I}")
                    w(f"if cnt == cutlass.Int32({TILE}):")
                    with w.block():
                        w('l2_pol = cutlass.select_(n >= cutlass.Int32(8388608), _arch.l2_policy_frac("evict_first", 1.0), _arch.l2_policy_frac("evict_unchanged", 1.0))')
                        for c in range(I // 4):
                            w(f"idx0_{c} = ({c * 32} + lane) * 4")
                            w(f"v0_{c}, v1_{c}, v2_{c}, v3_{c} = _arch.ld_global_v4_l2(g_k.iterator + (wbase + idx0_{c}), {k_ct}, l2_pol, nc=True)")
                            w(f"p0_{c} = ws0 + idx0_{c} + (idx0_{c} >> 5)")
                            w(f"sk[p0_{c}] = v0_{c}")
                            w(f"sk[p0_{c} + 1] = v1_{c}")
                            w(f"sk[p0_{c} + 2] = v2_{c}")
                            w(f"sk[p0_{c} + 3] = v3_{c}")
                    w("else:")
                    with w.block():
                        w(f"for j in cutlass.range_constexpr({I}):")
                        with w.block():
                            w("idx = j * 32 + lane")
                            w(f"e = {k_ct}(0)")
                            w(f"if wid * cutlass.Int32({WT}) + idx < cnt:")
                            with w.block():
                                w("e = g_k[wbase + idx]")
                            w("sk[ws0 + idx + (idx >> 5)] = e")
                    w("cute.arch.sync_warp()")
                    w("bp_w = ws0 + wb0 + (wb0 >> 5)")
                    w(f"rk_arr = [{k_ct}(sk[bp_w + j]) for j in range({I})]")
                    _emit_warp_prev_0(w, k_ct=k_ct)
                else:
                    w("# 1. warp-local coalesced 128-bit load -> per-warp padded smem (zero CTA barriers)")
                    emit_warp_transpose_load_1d(w, g_in="g_k", stile="sk", ct=k_ct, T=T, I=I, VEC=VEC, div32=div32,
                                                ident_expr=f"{k_ct}(0)", out_var="rk_arr", vec_var="g_kv", emit_coords=True)
                    _emit_warp_prev_0(w, k_ct=k_ct)
                    if v_name is not None:
                        w("cute.arch.sync_warp()")
                        emit_warp_transpose_load_1d(w, g_in="g_v", stile="sv", ct=v_ct, T=T, I=I, VEC=VEC, div32=div32,
                                                    ident_expr="ident_v", out_var="rv_arr", vec_var="g_vv", emit_coords=False)
                w("hmask = cutlass.Int32(0)")
                w("agg_k = cutlass.Int32(-1)")
                w("agg_v = ident_v")
                w(f"if cnt == cutlass.Int32({TILE}):")
                with w.block():
                    for j in range(I):
                        prev_e = "prev_0" if j == 0 else f"rk_arr[{j - 1}]"
                        val_e = "cutlass.Int32(1)" if kind == "rle" else f"rv_arr[{j}]"
                        w(f"hf_{j} = cutlass.select_(rk_arr[{j}] == {prev_e}, cutlass.Int32(0), cutlass.Int32(1))")
                        if j == 0:
                            w("if bid == cutlass.Int32(0) and tid == 0:")
                            with w.block():
                                w("hf_0 = cutlass.Int32(0)")
                            w("hmask = hf_0")
                            w("agg_k = hf_0")
                            w(f"agg_v = {val_e}")
                        else:
                            w(f"hmask = hmask | (hf_{j} << cutlass.Int32({j}))")
                            w(f"agg_k = agg_k + hf_{j}")
                            w(f"agg_v = {v_ct}(cutlass.select_(hf_{j} != cutlass.Int32(0), {val_e}, {v_comb('agg_v', val_e)}))")
                w("else:")
                with w.block():
                    for j in range(I):
                        prev_e = "prev_0" if j == 0 else f"rk_arr[{j - 1}]"
                        val_e = "cutlass.Int32(1)" if kind == "rle" else f"rv_arr[{j}]"
                        w(f"if b0 + cutlass.Int32({j}) < cnt:")
                        with w.block():
                            w(f"hp_{j} = cutlass.select_(rk_arr[{j}] == {prev_e}, cutlass.Int32(0), cutlass.Int32(1))")
                            if j == 0:
                                w("if bid == cutlass.Int32(0) and tid == 0:")
                                with w.block():
                                    w("hp_0 = cutlass.Int32(0)")
                                w("hmask = hp_0")
                                w("agg_k = hp_0")
                                w(f"agg_v = {val_e}")
                            else:
                                w(f"hmask = hmask | (hp_{j} << cutlass.Int32({j}))")
                                w(f"agg_k = agg_k + hp_{j}")
                                w(f"if hp_{j} != cutlass.Int32(0):")
                                with w.block():
                                    w(f"agg_v = {val_e}")
                                w("else:")
                                with w.block():
                                    w(f"agg_v = {v_comb('agg_v', val_e)}")
                _emit_pair_block_scan(w, mode="segment", v_comb=v_comb, v_ct=v_ct, W=W, ident_v="ident_v")
                emit_epoch_lookback_pair(
                    w, mode="segment", v_dn=v_dn, v_ct=v_ct, v_comb=v_comb,
                    first_ns=first_ns, spin_ns=spin_ns, delay_grid=delay_grid,
                    watchdog=watchdog, withhold=withhold, budget=budget,
                )
                w("# 4. per-thread scan & three-path scatter (direct <= T, single-pass half-aliased <= TILE/2, two-pass > TILE/2)")
                w("pre_k = sBcK[0]")
                w(f"pre_v = {v_ct}(sBcV[0])")
                w("out0 = cutlass.max(pre_k, cutlass.Int32(0))")
                emit_pair_comb(w, mode="segment", v_comb=v_comb, ak="pre_k", av="pre_v", bk="excl_k_t", bv="excl_v_t",
                               dst_k="ck0", dst_v="cv0", v_ct=v_ct)
                w("ck = ck0")
                w("cv = cv0")
                w("nruns_t = cutlass.max(total_k, cutlass.Int32(0))")
                w(f"if nruns_t > cutlass.Int32({HALF}):")
                with w.block():
                    w(f"if cnt == cutlass.Int32({TILE}):")
                    with w.block():
                        _emit_rle_scatter_items(w, I=I, kind=kind, v_comb=v_comb, smem_mode=True, full_tile=True, write_k=True, write_v=False)
                    w("else:")
                    with w.block():
                        _emit_rle_scatter_items(w, I=I, kind=kind, v_comb=v_comb, smem_mode=True, full_tile=False, write_k=True, write_v=False)
                    w("cute.arch.sync_threads()")
                    w("idx_s = tid")
                    w("while idx_s < nruns_t:")
                    with w.block():
                        w("g_uk[out0 + idx_s] = sk[idx_s]")
                        w(f"idx_s = idx_s + cutlass.Int32({T})")
                    w("cute.arch.sync_threads()")
                    w("ck = ck0")
                    w("cv = cv0")
                    w(f"if cnt == cutlass.Int32({TILE}):")
                    with w.block():
                        _emit_rle_scatter_items(w, I=I, kind=kind, v_comb=v_comb, smem_mode=True, full_tile=True, write_k=False, write_v=True)
                    w("else:")
                    with w.block():
                        _emit_rle_scatter_items(w, I=I, kind=kind, v_comb=v_comb, smem_mode=True, full_tile=False, write_k=False, write_v=True)
                    w("cute.arch.sync_threads()")
                    w("idx_s = tid")
                    w("while idx_s < nruns_t:")
                    with w.block():
                        w("g_uv[out0 + idx_s] = sv[idx_s]")
                        w(f"idx_s = idx_s + cutlass.Int32({T})")
                w(f"elif nruns_t > cutlass.Int32({T}):")
                with w.block():
                    w(f"if cnt == cutlass.Int32({TILE}):")
                    with w.block():
                        _emit_rle_scatter_items(w, I=I, kind=kind, v_comb=v_comb, smem_mode=True, full_tile=True, write_k=True, write_v=True, sv_off=HALF)
                    w("else:")
                    with w.block():
                        _emit_rle_scatter_items(w, I=I, kind=kind, v_comb=v_comb, smem_mode=True, full_tile=False, write_k=True, write_v=True, sv_off=HALF)
                    w("cute.arch.sync_threads()")
                    w("idx_s = tid")
                    w("while idx_s < nruns_t:")
                    with w.block():
                        w("g_uk[out0 + idx_s] = sk[idx_s]")
                        w(f"g_uv[out0 + idx_s] = sv[idx_s + cutlass.Int32({HALF})]")
                        w(f"idx_s = idx_s + cutlass.Int32({T})")
                w("else:")
                with w.block():
                    w(f"if cnt == cutlass.Int32({TILE}):")
                    with w.block():
                        _emit_rle_scatter_items(w, I=I, kind=kind, v_comb=v_comb, smem_mode=False, full_tile=True)
                    w("else:")
                    with w.block():
                        _emit_rle_scatter_items(w, I=I, kind=kind, v_comb=v_comb, smem_mode=False, full_tile=False)
                w("# 5. last tile flushes the final open run and publishes total run count")
                w("if bid == nt - cutlass.Int32(1):")
                with w.block():
                    w("if tid == 0:")
                    with w.block():
                        emit_pair_comb(w, mode="segment", v_comb=v_comb, ak="pre_k", av="pre_v", bk="total_k", bv="total_v",
                                       dst_k="fk", dst_v="fv", v_ct=v_ct)
                        w("g_uk[fk] = g_k[n - cutlass.Int32(1)]")
                        w("g_uv[fk] = fv")
                        w(f"{num_t.name}[0] = fk + cutlass.Int32(1)")

        if kind == "rle" and VEC == 4 and not watchdog:
            _emit_body("kernel", direct_load=False, l2_stream=True)
            w("")
            _emit_body("k_small", direct_load=True, l2_stream=False)
            w("")
            w("@cute.jit")
            w(f"def run({_params(tensors, scalars)}, stream: cuda.CUstream):")
            with w.block():
                w(f"nt = ({k_name}.shape[1] + {TILE - 1}) // {TILE}")
                w("if nt <= cutlass.Int32(64):")
                with w.block():
                    w(f"k_small({_args(tensors, scalars)}).launch(grid=[nt, 1, 1], block=[{T}, 1, 1], stream=stream)")
                w("else:")
                with w.block():
                    w(f"kernel({_args(tensors, scalars)}).launch(grid=[nt, 1, 1], block=[{T}, 1, 1], stream=stream)")
            w("return run")
        else:
            _emit_body("kernel", direct_load=False, l2_stream=False)
            emit_tile_launch(w, tensors=tensors, scalars=scalars, len_tensor=k_name, TILE=TILE, T=T)
    w("")
    w("")
def emit_rle(w, ir, plan, tensors, scalars):
    _emit_rle_or_rbk(w, ir, plan, tensors, scalars, kind="rle")
def emit_rbk(w, ir, plan, tensors, scalars):
    _emit_rle_or_rbk(w, ir, plan, tensors, scalars, kind="rbk")
def emit_ntr(w, ir, plan, tensors, scalars):
    """CUB pilot step 5: DeviceRunLengthEncode::NonTrivialRuns (offsets, lengths, num).
    Single aliased smem buffer (16.9 KB: striped 128-bit load in phase 1, half-tile sOff/sLen scatter
    in phase 4) + 2-register bitmasks (nk_mask, nv_mask)."""
    sn, out_off_t, slots = _find_primary(ir, "ntr")
    k_node = sn.args[0]
    k_name = k_node.attr[1]
    k_ct = f"cutlass.{k_node.dtype.cutlass}"
    out_len_t = slots["lengths"]
    num_t = slots["num"]
    v_comb = lambda a, b: f"({a} + {b})"

    T, I, VEC, TILE, W, SMEM_N, first_ns, spin_ns, delay_grid, watchdog, withhold, budget, div32 = read_lb_plan(plan, "ntr")
    HALF = (TILE + 1) // 2

    w(f"ITEMS = {I}")
    w(f"TILE = {TILE}")
    w(f"VEC = {VEC}")
    w("")
    w("def make_kernel(allow_racy=False):")
    with w.block():
        if VEC == 4:
            w("from sleek.dsl._device import arch_ops as _arch")
        emit_pair_comb_helper(w, mode="segment", v_comb=v_comb, v_ct="cutlass.Int32")
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            _emit_aliased_prologue(w, k_name=k_name, k_ct=k_ct, v_ct="cutlass.Int32", SMEM_N=SMEM_N, W=W, need_sv=False)
            w(f"g_off = cute.make_tensor({out_off_t.name}.iterator, cute.make_layout((n,), stride=(1,)))")
            w(f"g_len = cute.make_tensor({out_len_t.name}.iterator, cute.make_layout((n,), stride=(1,)))")
            w("ident_v = cutlass.Int32(0)")
            w(f"nt = (n + cutlass.Int32({TILE - 1})) // cutlass.Int32({TILE})")
            w(f"base = bid * cutlass.Int32({TILE})")
            w(f"cnt = cutlass.min(cutlass.Int32({TILE}), n - base)")
            if VEC == 4:
                WT = 32 * I
                WS = WT + (WT >> 5)
                w("# 1. warp-local coalesced 128-bit streaming load (L2 evict_first above 32 MiB) -> per-warp padded smem")
                w(f"ws0 = wid * cutlass.Int32({WS})")
                w(f"wbase = base + wid * cutlass.Int32({WT})")
                w(f"b0 = tid * {I}")
                w(f"wb0 = lane * {I}")
                w(f"if cnt == cutlass.Int32({TILE}):")
                with w.block():
                    w('l2_pol = cutlass.select_(n >= cutlass.Int32(8388608), _arch.l2_policy_frac("evict_first", 1.0), _arch.l2_policy_frac("evict_unchanged", 1.0))')
                    for c in range(I // 4):
                        w(f"idx0_{c} = ({c * 32} + lane) * 4")
                        w(f"v0_{c}, v1_{c}, v2_{c}, v3_{c} = _arch.ld_global_v4_l2(g_k.iterator + (wbase + idx0_{c}), {k_ct}, l2_pol, nc=True)")
                        w(f"p0_{c} = ws0 + idx0_{c} + (idx0_{c} >> 5)")
                        w(f"sk[p0_{c}] = v0_{c}")
                        w(f"sk[p0_{c} + 1] = v1_{c}")
                        w(f"sk[p0_{c} + 2] = v2_{c}")
                        w(f"sk[p0_{c} + 3] = v3_{c}")
                w("else:")
                with w.block():
                    w(f"for j in cutlass.range_constexpr({I}):")
                    with w.block():
                        w("idx = j * 32 + lane")
                        w(f"e = {k_ct}(0)")
                        w(f"if wid * cutlass.Int32({WT}) + idx < cnt:")
                        with w.block():
                            w("e = g_k[wbase + idx]")
                        w("sk[ws0 + idx + (idx >> 5)] = e")
                w("cute.arch.sync_warp()")
                w("bp_w = ws0 + wb0 + (wb0 >> 5)")
                w(f"rk_arr = [{k_ct}(sk[bp_w + j]) for j in range({I})]")
            else:
                w("# 1. warp-local coalesced 128-bit load -> per-warp padded smem + neighbor keys (zero CTA barriers)")
                emit_warp_transpose_load_1d(w, g_in="g_k", stile="sk", ct=k_ct, T=T, I=I, VEC=VEC, div32=div32,
                                            ident_expr=f"{k_ct}(0)", out_var="rk_arr", vec_var="g_kv", emit_coords=True)
            w("g0 = base + b0")
            _emit_warp_prev_0(w, k_ct=k_ct)
            _emit_warp_next_last(w, k_ct=k_ct, I=I)
            w("nk_mask = cutlass.Int32(0)")
            w("nv_mask = cutlass.Int32(0)")
            w("agg_k = cutlass.Int32(0)")
            w("agg_v = cutlass.Int32(0)")
            w(f"if cnt == cutlass.Int32({TILE}):")
            with w.block():
                w(f"has_next = g0 + cutlass.Int32({I}) < n")
                for j in range(I):
                    prev_e = "prev_0" if j == 0 else f"rk_arr[{j - 1}]"
                    next_e = "next_last" if j == I - 1 else f"rk_arr[{j + 1}]"
                    if j == 0:
                        w(f"hd_0 = (g0 == cutlass.Int32(0)) or (not (rk_arr[0] == {prev_e}))")
                    else:
                        w(f"hd_{j} = not (rk_arr[{j}] == {prev_e})")
                    if j == I - 1:
                        w(f"tl_{j} = (not has_next) or (not (rk_arr[{j}] == {next_e}))")
                    else:
                        w(f"tl_{j} = not (rk_arr[{j}] == {next_e})")
                    w(f"nk_{j} = cutlass.select_(hd_{j} and (not tl_{j}), cutlass.Int32(1), cutlass.Int32(0))")
                    w(f"nv_{j} = cutlass.select_((not hd_{j}) or (not tl_{j}), cutlass.Int32(1), cutlass.Int32(0))")
                    w(f"nk_mask = nk_mask | (nk_{j} << cutlass.Int32({j}))")
                    w(f"nv_mask = nv_mask | (nv_{j} << cutlass.Int32({j}))")
                    w(f"agg_k = agg_k + nk_{j}")
                    w(f"agg_v = cutlass.select_(nk_{j} != cutlass.Int32(0), cutlass.Int32(1), agg_v + nv_{j})")
            w("else:")
            with w.block():
                for j in range(I):
                    prev_e = "prev_0" if j == 0 else f"rk_arr[{j - 1}]"
                    next_e = "next_last" if j == I - 1 else f"rk_arr[{j + 1}]"
                    w(f"if b0 + cutlass.Int32({j}) < cnt:")
                    with w.block():
                        if j == 0:
                            w(f"hp_{j} = (g0 == cutlass.Int32(0)) or (not (rk_arr[0] == {prev_e}))")
                        else:
                            w(f"hp_{j} = not (rk_arr[{j}] == {prev_e})")
                        w(f"tp_{j} = (g0 + cutlass.Int32({j + 1}) >= n) or (not (rk_arr[{j}] == {next_e}))")
                        w(f"nkp_{j} = cutlass.select_(hp_{j} and (not tp_{j}), cutlass.Int32(1), cutlass.Int32(0))")
                        w(f"nvp_{j} = cutlass.select_((not hp_{j}) or (not tp_{j}), cutlass.Int32(1), cutlass.Int32(0))")
                        w(f"nk_mask = nk_mask | (nkp_{j} << cutlass.Int32({j}))")
                        w(f"nv_mask = nv_mask | (nvp_{j} << cutlass.Int32({j}))")
                        w(f"agg_k = agg_k + nkp_{j}")
                        w(f"agg_v = cutlass.select_(nkp_{j} != cutlass.Int32(0), cutlass.Int32(1), agg_v + nvp_{j})")
            _emit_pair_block_scan(w, mode="segment", v_comb=v_comb, v_ct="cutlass.Int32", W=W, ident_v="ident_v")
            emit_epoch_lookback_pair(
                w, mode="segment", v_dn="int32", v_ct="cutlass.Int32", v_comb=v_comb,
                first_ns=first_ns, spin_ns=spin_ns, delay_grid=delay_grid,
                watchdog=watchdog, withhold=withhold, budget=budget,
            )
            w("# 4. per-thread scan & two-path scatter reusing sBuf[0..HALF-1] / sBuf[HALF..2*HALF-1]")
            w("pre_k = sBcK[0]")
            w("pre_v = sBcV[0]")
            w("out0 = cutlass.max(pre_k, cutlass.Int32(0))")
            emit_pair_comb(w, mode="segment", v_comb=v_comb, ak="pre_k", av="pre_v", bk="excl_k_t", bv="excl_v_t",
                           dst_k="ck", dst_v="cv", v_ct="cutlass.Int32")
            w("if ck < cutlass.Int32(0):")
            with w.block():
                w("ck = cutlass.Int32(0)")
                w("cv = cutlass.Int32(0)")
            w(f"if total_k > cutlass.Int32({T}):")
            with w.block():
                for j in range(I):
                    w(f"if (nk_mask & cutlass.Int32({1 << j})) != cutlass.Int32(0):")
                    with w.block():
                        w("loc = ck - out0")
                        w(f"sBuf[loc] = g0 + cutlass.Int32({j})")
                        w(f"sBuf[loc + cutlass.Int32({HALF})] = cv")
                        w("ck = ck + cutlass.Int32(1)")
                        w("cv = cutlass.Int32(1)")
                    w("else:")
                    with w.block():
                        w(f"cv = cv + ((nv_mask >> cutlass.Int32({j})) & cutlass.Int32(1))")
                w("cute.arch.sync_threads()")
                w("idx_s = tid")
                w("while idx_s < total_k:")
                with w.block():
                    w("pos_o = out0 + idx_s")
                    w("g_off[pos_o] = sBuf[idx_s]")
                    w("if pos_o > cutlass.Int32(0):")
                    with w.block():
                        w(f"g_len[pos_o - cutlass.Int32(1)] = sBuf[idx_s + cutlass.Int32({HALF})]")
                    w(f"idx_s = idx_s + cutlass.Int32({T})")
            w("else:")
            with w.block():
                for j in range(I):
                    w(f"if (nk_mask & cutlass.Int32({1 << j})) != cutlass.Int32(0):")
                    with w.block():
                        w(f"g_off[ck] = g0 + cutlass.Int32({j})")
                        w("if ck > cutlass.Int32(0):")
                        with w.block():
                            w("g_len[ck - cutlass.Int32(1)] = cv")
                        w("ck = ck + cutlass.Int32(1)")
                        w("cv = cutlass.Int32(1)")
                    w("else:")
                    with w.block():
                        w(f"cv = cv + ((nv_mask >> cutlass.Int32({j})) & cutlass.Int32(1))")
            w("# 5. last tile writes total count and final non-trivial run length")
            w("if bid == nt - cutlass.Int32(1):")
            with w.block():
                w("if tid == 0:")
                with w.block():
                    emit_pair_comb(w, mode="segment", v_comb=v_comb, ak="pre_k", av="pre_v", bk="total_k", bv="total_v",
                                   dst_k="fk", dst_v="fv", v_ct="cutlass.Int32")
                    w("if fk < cutlass.Int32(0):")
                    with w.block():
                        w("fk = cutlass.Int32(0)")
                    w(f"{num_t.name}[0] = fk")
                    w("if fk > cutlass.Int32(0):")
                    with w.block():
                        w("g_len[fk - cutlass.Int32(1)] = fv")
        emit_tile_launch(w, tensors=tensors, scalars=scalars, len_tensor=k_name, TILE=TILE, T=T)
    w("")
    w("")
def emit_sbk(w, ir, plan, tensors, scalars):
    """CUB pilot step 5: DeviceScan::{Inclusive,Exclusive}ScanByKey.
    Single aliased padded smem buffer (16.9 KB: keys -> vals -> out) + 1-register ``hmask`` bitmask."""
    sn, out_t, _ = _find_primary(ir, "sbk")
    op_name, inclusive = sn.attr
    k_node, v_node = sn.args[0], sn.args[1]
    k_name, v_name = k_node.attr[1], v_node.attr[1]
    k_ct = f"cutlass.{k_node.dtype.cutlass}"
    v_dn = v_node.dtype.name
    v_ct = f"cutlass.{v_node.dtype.cutlass}"
    v_is_float = v_dn == "float32"
    ident_v = _IDENT_CODE[(v_dn, op_name)]
    v_comb = lambda a, b: _comb(op_name, v_ct, v_is_float, a, b)
    if len(sn.args) > 2:
        in_arg = sn.args[2]
        init_expr = f"{v_ct}({scalars[in_arg.attr].name})" if in_arg.op == "param" else f"{v_ct}({repr(in_arg.attr)})"
    else:
        init_expr = ident_v

    T, I, VEC, TILE, W, SMEM_N, first_ns, spin_ns, delay_grid, watchdog, withhold, budget, div32 = read_lb_plan(plan, "sbk")

    w(f"ITEMS = {I}")
    w(f"TILE = {TILE}")
    w(f"VEC = {VEC}")
    w("")
    w("def make_kernel(allow_racy=False):")
    with w.block():
        emit_pair_comb_helper(w, mode="flag_segment", v_comb=v_comb, v_ct=v_ct)
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            _emit_aliased_prologue(w, k_name=k_name, k_ct=k_ct, v_ct=v_ct, SMEM_N=SMEM_N, W=W, need_sv=True, separate_sv=0)
            w(f"g_v = cute.make_tensor({v_name}.iterator, cute.make_layout((n,), stride=(1,)))")
            w(f"g_y = cute.make_tensor({out_t.name}.iterator, cute.make_layout((n,), stride=(1,)))")
            w(f"ident_v = {ident_v}")
            if not inclusive:
                w(f"init_v = {init_expr}")
            w(f"nt = (n + cutlass.Int32({TILE - 1})) // cutlass.Int32({TILE})")
            w(f"base = bid * cutlass.Int32({TILE})")
            w(f"cnt = cutlass.min(cutlass.Int32({TILE}), n - base)")
            w("# 1a. warp-local load keys -> per-warp smem -> compute 1-register hmask (zero CTA barriers)")
            emit_warp_transpose_load_1d(w, g_in="g_k", stile="sk", ct=k_ct, T=T, I=I, VEC=VEC, div32=div32,
                                        ident_expr=f"{k_ct}(0)", out_var="rk_arr", vec_var="g_kv", emit_coords=True)
            _emit_warp_prev_0(w, k_ct=k_ct)
            w("hmask = cutlass.Int32(0)")
            w(f"if cnt == cutlass.Int32({TILE}):")
            with w.block():
                for j in range(I):
                    prev_e = "prev_0" if j == 0 else f"rk_arr[{j - 1}]"
                    w(f"hf_{j} = cutlass.select_(rk_arr[{j}] == {prev_e}, cutlass.Int32(0), cutlass.Int32(1))")
                    if j == 0:
                        w("if bid == cutlass.Int32(0) and tid == 0:")
                        with w.block():
                            w("hf_0 = cutlass.Int32(1)")
                        w("hmask = hf_0")
                    else:
                        w(f"hmask = hmask | (hf_{j} << cutlass.Int32({j}))")
            w("else:")
            with w.block():
                for j in range(I):
                    prev_e = "prev_0" if j == 0 else f"rk_arr[{j - 1}]"
                    w(f"hp_{j} = cutlass.Int32(1)")
                    w(f"if b0 + cutlass.Int32({j}) < cnt:")
                    with w.block():
                        w(f"hp_{j} = cutlass.select_(rk_arr[{j}] == {prev_e}, cutlass.Int32(0), cutlass.Int32(1))")
                        if j == 0:
                            w("if bid == cutlass.Int32(0) and tid == 0:")
                            with w.block():
                                w("hp_0 = cutlass.Int32(1)")
                    w(f"hmask = hmask | (hp_{j} << cutlass.Int32({j}))")
            w("cute.arch.sync_warp()")
            w("# 1b. warp-local load vals -> same per-warp smem -> blocked read + per-thread reduction")
            emit_warp_transpose_load_1d(w, g_in="g_v", stile="sv", ct=v_ct, T=T, I=I, VEC=VEC, div32=div32,
                                        ident_expr="ident_v", out_var="rv_arr", vec_var="g_vv", emit_coords=False)
            w("agg_k = cutlass.Int32(-1)")
            w("agg_v = ident_v")
            w(f"if cnt == cutlass.Int32({TILE}):")
            with w.block():
                w("agg_k = hmask & cutlass.Int32(1)")
                w("agg_v = rv_arr[0]")
                for j in range(1, I):
                    w(f"hb_{j} = (hmask >> cutlass.Int32({j})) & cutlass.Int32(1)")
                    w(f"agg_k = agg_k | hb_{j}")
                    w(f"if hb_{j} != cutlass.Int32(0):")
                    with w.block():
                        w(f"agg_v = rv_arr[{j}]")
                    w("else:")
                    with w.block():
                        w(f"agg_v = {v_comb('agg_v', f'rv_arr[{j}]')}")
            w("else:")
            with w.block():
                for j in range(I):
                    w(f"if b0 + cutlass.Int32({j}) < cnt:")
                    with w.block():
                        w(f"hb_{j} = (hmask >> cutlass.Int32({j})) & cutlass.Int32(1)")
                        if j == 0:
                            w("agg_k = hb_0")
                            w("agg_v = rv_arr[0]")
                        else:
                            w(f"agg_k = agg_k | hb_{j}")
                            w(f"if hb_{j} != cutlass.Int32(0):")
                            with w.block():
                                w(f"agg_v = rv_arr[{j}]")
                            w("else:")
                            with w.block():
                                w(f"agg_v = {v_comb('agg_v', f'rv_arr[{j}]')}")
            _emit_pair_block_scan(w, mode="flag_segment", v_comb=v_comb, v_ct=v_ct, W=W, ident_v="ident_v")
            emit_epoch_lookback_pair(
                w, mode="flag_segment", v_dn=v_dn, v_ct=v_ct, v_comb=v_comb,
                first_ns=first_ns, spin_ns=spin_ns, delay_grid=delay_grid,
                watchdog=watchdog, withhold=withhold, budget=budget,
            )
            w("# 4. per-thread segmented scan -> padded shared memory -> striped 128-bit store")
            w("pre_k = sBcK[0]")
            w(f"pre_v = {v_ct}(sBcV[0])")
            emit_pair_comb(w, mode="flag_segment", v_comb=v_comb, ak="pre_k", av="pre_v", bk="excl_k_t", bv="excl_v_t",
                           dst_k="ck", dst_v="cv", v_ct=v_ct)
            for j in range(I):
                dst = f"wbp + {j}" if div32 else f"ws0 + wb0 + {j} + ((wb0 + {j}) >> 5)"
                h_bit = f"(hmask & cutlass.Int32({1 << j})) != cutlass.Int32(0)"
                if inclusive:
                    w(f"if {h_bit}:")
                    with w.block():
                        w(f"cv = rv_arr[{j}]")
                    w("else:")
                    with w.block():
                        w(f"cv = {v_comb('cv', f'rv_arr[{j}]')}")
                    w(f"sv[{dst}] = cv")
                else:
                    w(f"out_{j} = {v_ct}(cutlass.select_({h_bit}, init_v, {v_comb('init_v', 'cv')}))")
                    w(f"sv[{dst}] = out_{j}")
                    if j + 1 < I:
                        w(f"if {h_bit}:")
                        with w.block():
                            w(f"cv = rv_arr[{j}]")
                        w("else:")
                        with w.block():
                            w(f"cv = {v_comb('cv', f'rv_arr[{j}]')}")
            emit_warp_transpose_store_1d(w, g_out="g_y", stile="sv", ct=v_ct, T=T, I=I, VEC=VEC)
        emit_tile_launch(w, tensors=tensors, scalars=scalars, len_tensor=k_name, TILE=TILE, T=T)
    w("")
    w("")
def _reg(name, emit_fn, flow_desc, *, zero_fill=True):
    register(FamilySpec(
        decl=declared_family(name),
        emit_fn=emit_fn,
        explain_flow_fn=lambda plan, nm=name, fd=flow_desc: (
            f"one CTA per tile of {plan[f'{nm}.tile']} elements ({plan[f'{nm}.threads']} threads x {plan[f'{nm}.items']} items); {fd}"
        ),
        explain_launch_fn=lambda plan, nm=name: f", tile = {plan[f'{nm}.tile']} ({plan[f'{nm}.items']} items/thread)",
        verify_shapes_fn=lookback_verify_shapes(name),
        state_words_per_tile=2,
        tile_field=f"{name}.tile",
        zero_fill_outputs=zero_fill,
    ))
_reg("rle", emit_rle,
     "warp-local 128-bit key load, 1-register head bitmask, block ReduceBySegmentOp scan, 128-bit relaxed epoch look-back, 8.5 KB half-aliased smem run scatter")
_reg("ntr", emit_ntr,
     "warp-local 128-bit key load, 2-register head/tail bitmasks, block ReduceBySegmentOp scan, 128-bit relaxed epoch look-back, single-pass smem run scatter")
_reg("rbk", emit_rbk,
     "warp-local 128-bit key+value load, 1-register head bitmask, block ReduceBySegmentOp scan, 128-bit relaxed epoch look-back, 16 KB half-aliased smem aggregate scatter")
_reg("sbk", emit_sbk,
     "warp-local 128-bit key+value load via aliased 16 KB smem, 1-register head bitmask, block ScanBySegmentOp scan, 128-bit relaxed epoch look-back, striped 128-bit store",
     zero_fill=False)
