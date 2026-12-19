# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared single-pass epoch-tagged decoupled look-back helper for CUB Group B families (scan, select, partition, unique)."""
from __future__ import annotations

_REDUX_KIND = {
    ("int32", "add"): "add", ("int32", "min"): "min", ("int32", "max"): "max",
    ("uint32", "add"): "add", ("uint32", "min"): "umin", ("uint32", "max"): "umax",
}


def to_bits(v, dn):
    if dn == "float32":
        return f"cutlass.Float32({v}).bitcast(cutlass.Int32)"
    return f"cutlass.Int32({v})"


def from_bits(b, dn, ct):
    if dn == "float32":
        return f"cutlass.Int32({b}).bitcast(cutlass.Float32)"
    return f"{ct}({b})"


def pack_state(lo, hi):
    return f"((cutlass.Int64(cutlass.Uint32({hi})) << cutlass.Int64(32)) | cutlass.Int64(cutlass.Uint32({lo})))"


def emit_epoch_lookback(
    w,
    *,
    op_name,
    dn,
    ct,
    comb,
    first_ns,
    spin_ns,
    delay_grid,
    watchdog,
    withhold,
    budget,
    ident_var="ident",
    init_var="init_v",
    total_var="total",
    bc_var="sBc",
    sync_stmt="cute.arch.sync_threads()",
):
    """Emit step 3 of a decoupled look-back kernel: single-tile shortcut or warp-0 look-back over epoch-tagged
    8-byte ``state_tiles`` (30-bit epoch tag in low word, 2-bit status, 32-bit payload in high word) with
    wrap-safe clear, optional nanosleep backoff, and optional bounded-spin watchdog."""
    w("# 3. single-tile shortcut or warp-0 decoupled look-back through epoch-tagged ScanTileState")
    w("if nt == cutlass.Int32(1):")
    with w.block():
        w("if tid == 0:")
        with w.block():
            w(f"{bc_var}[0] = {init_var}")
    w("else:")
    with w.block():
        w("if wid == 0:")
        with w.block():
            w('tag = cute.arch.load(state_hdr.iterator + 0, cutlass.Int32, sem="relaxed", scope="gpu") + cutlass.Int32(1)')
            w("wrap = tag == cutlass.Int32(1073741823)")
            w("tag_hi = tag << cutlass.Int32(2)")
            w(f"pre = {init_var}")
            w("if bid == cutlass.Int32(0):")
            with w.block():
                if withhold != 0:
                    w("if lane == 0:")
                    with w.block():
                        w(f"t0_inc = {comb(init_var, total_var)}")
                        w(f"w0 = {pack_state('tag_hi | cutlass.Int32(2)', to_bits('t0_inc', dn))}")
                        w('cute.arch.store(state_tiles.iterator + 0, w0, sem="relaxed", scope="gpu")')
                else:
                    w("pass  # watchdog fault test: tile 0 withholds its state word")
            w("else:")
            with w.block():
                if withhold is not None and withhold != 0:
                    w(f"if lane == 0 and bid != cutlass.Int32({withhold}):")
                else:
                    w("if lane == 0:")
                with w.block():
                    w(f"wp = {pack_state('tag_hi | cutlass.Int32(1)', to_bits(total_var, dn))}")
                    w('cute.arch.store(state_tiles.iterator + bid, wp, sem="relaxed", scope="gpu")')
                if first_ns > 0:
                    if delay_grid > 0:
                        w(f"if nt >= cutlass.Int32({delay_grid}):")
                        with w.block():
                            w(f"cute.arch.nanosleep(sleep_time={first_ns})")
                    else:
                        w(f"cute.arch.nanosleep(sleep_time={first_ns})")
                w(f"excl_lb = {ident_var}")
                w("w_idx = bid - cutlass.Int32(1)")
                w("go = cutlass.Int32(1)")
                w("while go != cutlass.Int32(0):")
                with w.block():
                    w("tt = w_idx - lane")
                    w("code = cutlass.Int32(2)")
                    w(f"val = {ident_var}")
                    w("if tt >= cutlass.Int32(0):")
                    with w.block():
                        w('raw = cute.arch.load(state_tiles.iterator + tt, cutlass.Int64, sem="relaxed", scope="gpu")')
                        w("st_w = cutlass.Int32(raw)")
                        w("vb = cutlass.Int32(raw >> cutlass.Int64(32))")
                        w("code = cutlass.Int32(0)")
                        w("if (st_w & cutlass.Int32(-4)) == tag_hi:")
                        with w.block():
                            w("code = st_w & cutlass.Int32(3)")
                        if watchdog:
                            w("t0_clk = cute.arch.clock64()")
                        w("while code == cutlass.Int32(0):")
                        with w.block():
                            if spin_ns > 0:
                                if delay_grid > 0:
                                    w(f"if nt >= cutlass.Int32({delay_grid}):")
                                    with w.block():
                                        w(f"cute.arch.nanosleep(sleep_time={spin_ns})")
                                else:
                                    w(f"cute.arch.nanosleep(sleep_time={spin_ns})")
                            w('raw = cute.arch.load(state_tiles.iterator + tt, cutlass.Int64, sem="relaxed", scope="gpu")')
                            w("st_w = cutlass.Int32(raw)")
                            w("vb = cutlass.Int32(raw >> cutlass.Int64(32))")
                            w("if (st_w & cutlass.Int32(-4)) == tag_hi:")
                            with w.block():
                                w("code = st_w & cutlass.Int32(3)")
                            if watchdog:
                                w(f"if (cute.arch.clock64() - t0_clk) > cutlass.Int64({budget}):")
                                with w.block():
                                    w("prev_f = cute.arch.atomic_cas(state_err.iterator + 0, cmp=cutlass.Int32(0), val=cutlass.Int32(1))")
                                    w("if prev_f == cutlass.Int32(0):")
                                    with w.block():
                                        w('cute.arch.store(state_err.iterator + 1, tt, sem="relaxed", scope="gpu")')
                                        w('cute.arch.store(state_err.iterator + 2, cutlass.Int32(1), sem="relaxed", scope="gpu")')
                                        w('cute.arch.store(state_err.iterator + 3, bid, sem="relaxed", scope="gpu")')
                                    w("code = cutlass.Int32(2)")
                                    w(f"vb = {to_bits(ident_var, dn)}")
                                w('elif cute.arch.load(state_err.iterator + 0, cutlass.Int32, sem="relaxed", scope="gpu") != cutlass.Int32(0):')
                                with w.block():
                                    w("code = cutlass.Int32(2)")
                                    w(f"vb = {to_bits(ident_var, dn)}")
                        w(f"val = {from_bits('vb', dn, ct)}")
                    w("inc_mask = cute.arch.vote_ballot_sync(code == cutlass.Int32(2))")
                    w("first = cutlass.Int32(31)")
                    w("if inc_mask != cutlass.Int32(0):")
                    with w.block():
                        w("um = cutlass.Uint32(inc_mask)")
                        w("first = cutlass.Int32(cute.arch.popc((um & (cutlass.Uint32(0) - um)) - cutlass.Uint32(1)))")
                    w(f"mine = {ident_var}")
                    w("if lane <= first:")
                    with w.block():
                        w("mine = val")
                    w("rev = cute.arch.shuffle_sync(mine, cutlass.Int32(31) - lane)")
                    if (dn, op_name) in _REDUX_KIND:
                        w(f'w_agg = cute.arch.warp_redux_sync(rev, kind="{_REDUX_KIND[(dn, op_name)]}")')
                    else:
                        w("w_agg = rev")
                        for off in (1, 2, 4, 8, 16):
                            w(f"w_agg = {comb('w_agg', f'cute.arch.shuffle_sync_down(w_agg, {off})')}")
                        w("w_agg = cute.arch.shuffle_sync(w_agg, 0)")
                    w(f"excl_lb = {comb('w_agg', 'excl_lb')}")
                    w("if inc_mask != cutlass.Int32(0):")
                    with w.block():
                        w("go = cutlass.Int32(0)")
                    w("else:")
                    with w.block():
                        w("w_idx = w_idx - cutlass.Int32(32)")
                w("pre = excl_lb")
                if withhold is not None and withhold != 0:
                    w(f"if lane == 0 and bid != cutlass.Int32({withhold}):")
                else:
                    w("if lane == 0:")
                with w.block():
                    w(f"t_inc = {comb('pre', total_var)}")
                    w(f"wi_w = {pack_state('tag_hi | cutlass.Int32(2)', to_bits('t_inc', dn))}")
                    w('cute.arch.store(state_tiles.iterator + bid, wi_w, sem="relaxed", scope="gpu")')
            w("if lane == 0:")
            with w.block():
                w(f"{bc_var}[0] = pre")
            w("if bid == nt - cutlass.Int32(1):")
            with w.block():
                w("if wrap:")
                with w.block():
                    w("expect = nt - cutlass.Int32(1)")
                    w("if lane == 0:")
                    with w.block():
                        w('seen = cute.arch.load(state_hdr.iterator + 1, cutlass.Int32, sem="acquire", scope="gpu")')
                        if watchdog:
                            w("t0_w = cute.arch.clock64()")
                        w("while seen != expect:")
                        with w.block():
                            w('seen = cute.arch.load(state_hdr.iterator + 1, cutlass.Int32, sem="acquire", scope="gpu")')
                            if watchdog:
                                w(f"if (cute.arch.clock64() - t0_w) > cutlass.Int64({budget}):")
                                with w.block():
                                    w("prev_f = cute.arch.atomic_cas(state_err.iterator + 0, cmp=cutlass.Int32(0), val=cutlass.Int32(1))")
                                    w("if prev_f == cutlass.Int32(0):")
                                    with w.block():
                                        w('cute.arch.store(state_err.iterator + 1, nt - cutlass.Int32(1), sem="relaxed", scope="gpu")')
                                        w('cute.arch.store(state_err.iterator + 2, cutlass.Int32(2), sem="relaxed", scope="gpu")')
                                        w('cute.arch.store(state_err.iterator + 3, seen, sem="relaxed", scope="gpu")')
                                    w("seen = expect")
                                w('elif cute.arch.load(state_err.iterator + 0, cutlass.Int32, sem="relaxed", scope="gpu") != cutlass.Int32(0):')
                                with w.block():
                                    w("seen = expect")
                    w("cute.arch.sync_warp()")
                    w("cap = state_tiles.shape[0]")
                    w("ci = lane")
                    w("while ci < cap:")
                    with w.block():
                        w("state_tiles[ci] = cutlass.Int64(0)")
                        w("ci = ci + cutlass.Int32(32)")
                    w("cute.arch.fence_acq_rel_gpu()")
                    w("cute.arch.sync_warp()")
                    w("if lane == 0:")
                    with w.block():
                        w('cute.arch.store(state_hdr.iterator + 1, cutlass.Int32(0), sem="relaxed", scope="gpu")')
                        w('cute.arch.store(state_hdr.iterator + 0, cutlass.Int32(0), sem="relaxed", scope="gpu")')
                w("else:")
                with w.block():
                    w("if lane == 0:")
                    with w.block():
                        w('cute.arch.store(state_hdr.iterator + 0, tag, sem="relaxed", scope="gpu")')
            w("else:")
            with w.block():
                w("if wrap:")
                with w.block():
                    w("if lane == 0:")
                    with w.block():
                        w("cute.arch.fence_acq_rel_gpu()")
                        w("cute.arch.atomic_add(state_hdr.iterator + 1, cutlass.Int32(1))")
    w(sync_stmt)


def emit_pair_128_helpers(w):
    """Emit native CuTe DSL 128-bit relaxed GPU-scope load/store helpers (``ld.relaxed.gpu.global.v2.b64`` / ``st.relaxed.gpu.global.v2.b64``)."""
    w("from cutlass._mlir import ir as _ir")
    w("from cutlass._mlir.dialects import vector as _vec")
    w("")
    w("@cute.jit")
    w("def _ld128(ptr):")
    with w.block():
        w("vt = _ir.VectorType.get([2], cutlass.Int64.mlir_type)")
        w('v = cute.arch.load(ptr, vt, sem="relaxed", scope="gpu")')
        w("return (")
        w("    cutlass.Int64(_vec.extract(v, dynamic_position=[], static_position=[0])),")
        w("    cutlass.Int64(_vec.extract(v, dynamic_position=[], static_position=[1])),")
        w(")")
    w("")
    w("@cute.jit")
    w("def _st128(ptr, lo, hi):")
    with w.block():
        w("vt = _ir.VectorType.get([2], cutlass.Int64.mlir_type)")
        w("v = _vec.from_elements(vt, [cutlass.Int64(lo).ir_value(), cutlass.Int64(hi).ir_value()])")
        w('cute.arch.store(ptr, v, sem="relaxed", scope="gpu")')
    w("")


def emit_pair_comb_helper(w, *, mode, v_comb, v_ct, name="pair_comb"):
    """Emit 128-bit tile-state helpers and a ``@cute.jit`` pair-combine helper inside ``make_kernel``."""
    emit_pair_128_helpers(w)
    if mode == "dual_sum":
        return
    k_op = "ak + bk" if mode == "segment" else "ak | bk"
    k_nz = "bk > cutlass.Int32(0)" if mode == "segment" else "bk != cutlass.Int32(0)"
    w("@cute.jit")
    w(f"def {name}(ak, av, bk, bv):")
    with w.block():
        w(f"rk = {k_op}")
        w(f"rv = {v_ct}(cutlass.select_({k_nz}, bv, {v_comb('av', 'bv')}))")
        w("a_emp = ak < cutlass.Int32(0)")
        w("b_emp = bk < cutlass.Int32(0)")
        w("rk = cutlass.Int32(cutlass.select_(a_emp, bk, cutlass.select_(b_emp, ak, rk)))")
        w(f"rv = {v_ct}(cutlass.select_(a_emp, bv, cutlass.select_(b_emp, av, rv)))")
        w(f"return rk, rv")
    w("")


def emit_pair_comb(w, *, mode, v_comb, ak, av, bk, bv, dst_k, dst_v, v_ct, helper="pair_comb"):
    """Emit pair combination ``(dst_k, dst_v) = (ak, av) ∘ (bk, bv)`` in place or to new vars.

    Modes:
      - ``segment``:      ReduceBySegmentOp with sentinel ``k < 0`` (``k1 + k2``, ``v2 if k2 > 0 else op(v1, v2)``)
      - ``flag_segment``: ScanBySegmentOp with sentinel ``k < 0`` (``k1 | k2``, ``v2 if k2 != 0 else op(v1, v2)``)
      - ``dual_sum``:     elementwise 32-bit integer sum ``(ak + bk, av + bv)``
    """
    if mode == "dual_sum":
        w(f"{dst_k} = {ak} + {bk}")
        w(f"{dst_v} = {av} + {bv}")
        return
    w(f"{dst_k}, {dst_v} = {helper}({ak}, {av}, {bk}, {bv})")


def emit_epoch_lookback_pair(
    w,
    *,
    mode: str,
    v_dn: str,
    v_ct: str,
    v_comb,
    first_ns: int,
    spin_ns: int,
    delay_grid: int,
    watchdog: bool = False,
    withhold: int | None = None,
    budget: int = 500_000_000,
    total_k: str = "total_k",
    total_v: str = "total_v",
    ident_v: str = "ident_v",
    bc_k: str = "sBcK",
    bc_v: str = "sBcV",
    sync_stmt: str = "cute.arch.sync_threads()",
):
    """Emit single-instruction 128-bit relaxed epoch-tagged decoupled look-back for a 64-bit pair ``(k: Int32, v: 4B)``.

    Layout per tile ``t`` in ``state_tiles: I64[2 * nt]`` (16-byte aligned ``v2.b64`` slot):
      - ``state_tiles[2*t + 0]``: status ``(epoch << 2) | code`` (low 64 bits)
      - ``state_tiles[2*t + 1]``: packed 64-bit payload ``(v_bits << 32) | u32(k)`` (high 64 bits)
    Read and written atomically as one 128-bit ``ld.relaxed.gpu.global.v2.b64`` / ``st.relaxed.gpu.global.v2.b64``
    (zero acquire/release L1 flush overhead, half the tile-state memory footprint).
    Broadcasts the tile's exclusive prefix pair ``(pre_k, pre_v)`` through ``bc_k[0]``, ``bc_v[0]``.
    """
    empty_k = "cutlass.Int32(0)" if mode == "dual_sum" else "cutlass.Int32(-1)"

    def pack_pair(k_e, v_e):
        return f"cutlass.Int64((cutlass.Uint64(cutlass.Uint32({to_bits(v_e, v_dn)})) << cutlass.Uint64(32)) | cutlass.Uint64(cutlass.Uint32({k_e})))"

    w("# 3. warp-0 128-bit relaxed epoch-tagged pair look-back (2 x i64 = 16 B/tile)")
    w("if nt == cutlass.Int32(1):")
    with w.block():
        w("if tid == 0:")
        with w.block():
            w(f"{bc_k}[0] = {empty_k}")
            w(f"{bc_v}[0] = {ident_v}")
    w("elif wid == 0:")
    with w.block():
        w("MAX_TAG = cutlass.Int32(0x3FFFFFFF)")
        w("tag = cutlass.Int32(0)")
        w("if lane == 0:")
        with w.block():
            w('tag = cute.arch.load(state_hdr.iterator + 0, cutlass.Int32, sem="relaxed", scope="gpu") + cutlass.Int32(1)')
        w("tag = cute.arch.shuffle_sync(tag, 0)")
        w("wrap = tag == MAX_TAG")
        w("tag_hi = tag << cutlass.Int32(2)")
        w(f"lb_pre_k = {empty_k}")
        w(f"lb_pre_v = {ident_v}")
        w("if bid == cutlass.Int32(0):")
        with w.block():
            if withhold != 0:
                w("if lane == 0:")
                with w.block():
                    w(f"_st128(state_tiles.iterator, cutlass.Int64(tag_hi | cutlass.Int32(2)), {pack_pair(total_k, total_v)})")
            w(f"lb_pre_k = {empty_k}")
            w(f"lb_pre_v = {ident_v}")
        w("else:")
        with w.block():
            if withhold is not None and withhold != 0:
                w(f"if lane == 0 and bid != cutlass.Int32({withhold}):")
            else:
                w("if lane == 0:")
            with w.block():
                w(f"_st128(state_tiles.iterator + (bid * cutlass.Int32(2)), cutlass.Int64(tag_hi | cutlass.Int32(1)), {pack_pair(total_k, total_v)})")
            if first_ns > 0:
                w(f"if nt >= cutlass.Int32({delay_grid}):")
                with w.block():
                    w(f"cute.arch.nanosleep(sleep_time={first_ns})")
            w(f"excl_k = {empty_k}")
            w(f"excl_v = {ident_v}")
            w("w_idx = bid - cutlass.Int32(1)")
            w("go = cutlass.Int32(1)")
            w("while go != cutlass.Int32(0):")
            with w.block():
                w("p_idx = w_idx - lane")
                w("code = cutlass.Int32(2)")
                w("raw_p = cutlass.Int64(0)")
                w("if p_idx >= cutlass.Int32(0):")
                with w.block():
                    w("st_r, raw_p = _ld128(state_tiles.iterator + (p_idx * cutlass.Int32(2)))")
                    w("st32 = cutlass.Int32(st_r)")
                    w("code = cutlass.select_((st32 >> cutlass.Int32(2)) == tag, st32 & cutlass.Int32(3), cutlass.Int32(0))")
                w("inc_mask = cute.arch.vote_ballot_sync(code == cutlass.Int32(2))")
                w("inv_mask = cute.arch.vote_ballot_sync(code == cutlass.Int32(0))")
                w("need_mask = inv_mask")
                w("if inc_mask != cutlass.Int32(0):")
                with w.block():
                    w("um0 = cutlass.Uint32(inc_mask)")
                    w("need_mask = cutlass.Int32(cutlass.Uint32(inv_mask) & ((um0 & (cutlass.Uint32(0) - um0)) - cutlass.Uint32(1)))")
                if watchdog:
                    w("t0_lb = cute.arch.clock64()")
                    w("aborted = cutlass.Int32(0)")
                w("while need_mask != cutlass.Int32(0):")
                with w.block():
                    if spin_ns > 0:
                        w(f"if nt >= cutlass.Int32({delay_grid}):")
                        with w.block():
                            w(f"cute.arch.nanosleep(sleep_time={spin_ns})")
                    if watchdog:
                        w(f"if (cute.arch.clock64() - t0_lb) > cutlass.Int64({budget}):")
                        with w.block():
                            w("if lane == 0:")
                            with w.block():
                                w("prev_f = cute.arch.atomic_cas(state_err.iterator + 0, cmp=cutlass.Int32(0), val=cutlass.Int32(1))")
                                w("if prev_f == cutlass.Int32(0):")
                                with w.block():
                                    w('cute.arch.store(state_err.iterator + 1, w_idx, sem="relaxed", scope="gpu")')
                                    w('cute.arch.store(state_err.iterator + 2, cutlass.Int32(1), sem="relaxed", scope="gpu")')
                                    w('cute.arch.store(state_err.iterator + 3, bid, sem="relaxed", scope="gpu")')
                            w("aborted = cutlass.Int32(1)")
                            w("need_mask = cutlass.Int32(0)")
                        w('elif cute.arch.load(state_err.iterator + 0, cutlass.Int32, sem="relaxed", scope="gpu") != cutlass.Int32(0):')
                        with w.block():
                            w("aborted = cutlass.Int32(1)")
                            w("need_mask = cutlass.Int32(0)")
                        w("else:")
                        with w.block():
                            w("if p_idx >= cutlass.Int32(0):")
                            with w.block():
                                w("if code == cutlass.Int32(0):")
                                with w.block():
                                    w("st_r, raw_p = _ld128(state_tiles.iterator + (p_idx * cutlass.Int32(2)))")
                                    w("st32 = cutlass.Int32(st_r)")
                                    w("code = cutlass.select_((st32 >> cutlass.Int32(2)) == tag, st32 & cutlass.Int32(3), cutlass.Int32(0))")
                            w("inc_mask = cute.arch.vote_ballot_sync(code == cutlass.Int32(2))")
                            w("inv_mask = cute.arch.vote_ballot_sync(code == cutlass.Int32(0))")
                            w("need_mask = inv_mask")
                            w("if inc_mask != cutlass.Int32(0):")
                            with w.block():
                                w("um0 = cutlass.Uint32(inc_mask)")
                                w("need_mask = cutlass.Int32(cutlass.Uint32(inv_mask) & ((um0 & (cutlass.Uint32(0) - um0)) - cutlass.Uint32(1)))")
                    else:
                        w("if p_idx >= cutlass.Int32(0):")
                        with w.block():
                            w("if code == cutlass.Int32(0):")
                            with w.block():
                                w("st_r, raw_p = _ld128(state_tiles.iterator + (p_idx * cutlass.Int32(2)))")
                                w("st32 = cutlass.Int32(st_r)")
                                w("code = cutlass.select_((st32 >> cutlass.Int32(2)) == tag, st32 & cutlass.Int32(3), cutlass.Int32(0))")
                        w("inc_mask = cute.arch.vote_ballot_sync(code == cutlass.Int32(2))")
                        w("inv_mask = cute.arch.vote_ballot_sync(code == cutlass.Int32(0))")
                        w("need_mask = inv_mask")
                        w("if inc_mask != cutlass.Int32(0):")
                        with w.block():
                            w("um0 = cutlass.Uint32(inc_mask)")
                            w("need_mask = cutlass.Int32(cutlass.Uint32(inv_mask) & ((um0 & (cutlass.Uint32(0) - um0)) - cutlass.Uint32(1)))")
                if watchdog:
                    w("if aborted != cutlass.Int32(0):")
                    with w.block():
                        w("go = cutlass.Int32(0)")
                    w("else:")
                    ctx = w.block()
                else:
                    ctx = None
                if ctx is not None:
                    ctx.__enter__()
                try:
                    w("lb_first = cutlass.Int32(31)")
                    w("if inc_mask != cutlass.Int32(0):")
                    with w.block():
                        w("um = cutlass.Uint32(inc_mask)")
                        w("lb_first = cutlass.Int32(cute.arch.popc((um & (cutlass.Uint32(0) - um)) - cutlass.Uint32(1)))")
                    w(f"mk = {empty_k}")
                    w(f"mv = {ident_v}")
                    w("if lane <= lb_first:")
                    with w.block():
                        w("if p_idx >= cutlass.Int32(0):")
                        with w.block():
                            w("mk = cutlass.Int32(cutlass.Uint32(cutlass.Uint64(raw_p) & cutlass.Uint64(0xFFFFFFFF)))")
                            w(f"mv = {from_bits('cutlass.Int32(cutlass.Uint32(cutlass.Uint64(raw_p) >> cutlass.Uint64(32)))', v_dn, v_ct)}")
                    w("rk = cute.arch.shuffle_sync(mk, cutlass.Int32(31) - lane)")
                    w("rv = cute.arch.shuffle_sync(mv, cutlass.Int32(31) - lane)")
                    for off in (1, 2, 4, 8, 16):
                        w(f"ok_{off} = cute.arch.shuffle_sync_down(rk, {off})")
                        w(f"ov_{off} = cute.arch.shuffle_sync_down(rv, {off})")
                        emit_pair_comb(w, mode=mode, v_comb=v_comb, ak="rk", av="rv", bk=f"ok_{off}", bv=f"ov_{off}",
                                       dst_k="rk", dst_v="rv", v_ct=v_ct)
                    w("wk = cute.arch.shuffle_sync(rk, 0)")
                    w("wv = cute.arch.shuffle_sync(rv, 0)")
                    emit_pair_comb(w, mode=mode, v_comb=v_comb, ak="wk", av="wv", bk="excl_k", bv="excl_v",
                                   dst_k="excl_k", dst_v="excl_v", v_ct=v_ct)
                    w("if inc_mask != cutlass.Int32(0):")
                    with w.block():
                        w("go = cutlass.Int32(0)")
                    w("else:")
                    with w.block():
                        w("w_idx = w_idx - cutlass.Int32(32)")
                finally:
                    if ctx is not None:
                        ctx.__exit__(None, None, None)
            w("lb_pre_k = excl_k")
            w("lb_pre_v = excl_v")
            if withhold is not None and withhold != 0:
                w(f"if lane == 0 and bid != cutlass.Int32({withhold}):")
            else:
                w("if lane == 0:")
            with w.block():
                emit_pair_comb(w, mode=mode, v_comb=v_comb, ak="lb_pre_k", av="lb_pre_v", bk=total_k, bv=total_v,
                               dst_k="inc_k", dst_v="inc_v", v_ct=v_ct)
                w(f'_st128(state_tiles.iterator + (bid * cutlass.Int32(2)), cutlass.Int64(tag_hi | cutlass.Int32(2)), {pack_pair("inc_k", "inc_v")})')
        w("if lane == 0:")
        with w.block():
            w(f"{bc_k}[0] = lb_pre_k")
            w(f"{bc_v}[0] = lb_pre_v")
        w("if bid == nt - cutlass.Int32(1):")
        with w.block():
            w("if wrap:")
            with w.block():
                w("expect = nt - cutlass.Int32(1)")
                w("if lane == 0:")
                with w.block():
                    w('seen = cute.arch.load(state_hdr.iterator + 1, cutlass.Int32, sem="acquire", scope="gpu")')
                    if watchdog:
                        w("t0_w = cute.arch.clock64()")
                    w("while seen != expect:")
                    with w.block():
                        w('seen = cute.arch.load(state_hdr.iterator + 1, cutlass.Int32, sem="acquire", scope="gpu")')
                        if watchdog:
                            w(f"if (cute.arch.clock64() - t0_w) > cutlass.Int64({budget}):")
                            with w.block():
                                w("prev_f = cute.arch.atomic_cas(state_err.iterator + 0, cmp=cutlass.Int32(0), val=cutlass.Int32(1))")
                                w("if prev_f == cutlass.Int32(0):")
                                with w.block():
                                    w('cute.arch.store(state_err.iterator + 1, nt - cutlass.Int32(1), sem="relaxed", scope="gpu")')
                                    w('cute.arch.store(state_err.iterator + 2, cutlass.Int32(2), sem="relaxed", scope="gpu")')
                                    w('cute.arch.store(state_err.iterator + 3, seen, sem="relaxed", scope="gpu")')
                                w("seen = expect")
                            w('elif cute.arch.load(state_err.iterator + 0, cutlass.Int32, sem="relaxed", scope="gpu") != cutlass.Int32(0):')
                            with w.block():
                                w("seen = expect")
                w("cute.arch.sync_warp()")
                w("cap = state_tiles.shape[0]")
                w("ci = lane")
                w("while ci < cap:")
                with w.block():
                    w("state_tiles[ci] = cutlass.Int64(0)")
                    w("ci = ci + cutlass.Int32(32)")
                w("cute.arch.fence_acq_rel_gpu()")
                w("cute.arch.sync_warp()")
                w("if lane == 0:")
                with w.block():
                    w('cute.arch.store(state_hdr.iterator + 1, cutlass.Int32(0), sem="relaxed", scope="gpu")')
                    w('cute.arch.store(state_hdr.iterator + 0, cutlass.Int32(0), sem="relaxed", scope="gpu")')
            w("else:")
            with w.block():
                w("if lane == 0:")
                with w.block():
                    w('cute.arch.store(state_hdr.iterator + 0, tag, sem="relaxed", scope="gpu")')
        w("else:")
        with w.block():
            w("if wrap:")
            with w.block():
                w("if lane == 0:")
                with w.block():
                    w("cute.arch.fence_acq_rel_gpu()")
                    w("cute.arch.atomic_add(state_hdr.iterator + 1, cutlass.Int32(1))")
    w(sync_stmt)
