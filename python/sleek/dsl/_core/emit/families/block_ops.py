# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared CTA/warp block-primitive codegen for 1-D CUB-style families (scan, select, RLE, by-key, three-way).

Provides:
  - flat 1-D CuTe ``zipped_divide`` 128-bit striped loads/stores into bank-conflict-free padded smem (``idx + (idx >> 5)``)
  - zero-bank-conflict blocked smem reads
  - intra-warp inclusive prefix scan (``shuffle_sync_up``)
  - block-wide warp-aggregate combine + exclusive prefix per thread
"""
from __future__ import annotations

from .common import _args, _params


def read_lb_plan(plan, fam):
    """Unpack common look-back geometry and delay/watchdog fields for ``fam``."""
    T = plan[f"{fam}.threads"]
    I = plan[f"{fam}.items"]
    VEC = plan[f"{fam}.vec"]
    TILE = T * I
    return (T, I, VEC, TILE, T // 32, TILE + (TILE >> 5),
            plan[f"{fam}.first_ns"], plan[f"{fam}.spin_ns"], plan[f"{fam}.delay_grid"],
            bool(plan.get(f"{fam}.watchdog", False)), plan.get(f"{fam}.withhold_tile", None),
            int(plan.get(f"{fam}.watchdog_cycles", 500_000_000)), (32 % I) == 0)


def emit_pdl_wait(w):
    """Emit Blackwell Programmatic Dependent Launch (PDL) wait for prior dependent kernel."""
    w("cute.arch.griddepcontrol_wait()")


def emit_pdl_launch_dependents(w):
    """Emit Blackwell PDL signal releasing dependent successor kernels to begin prologue/load."""
    w("cute.arch.griddepcontrol_launch_dependents()")


def emit_tile_launch(w, *, tensors, scalars, len_tensor, TILE, T, use_pdl=False):
    """Emit the standard 1-D tile-grid @cute.jit launcher and return it."""
    pdl = ", use_pdl=True" if use_pdl else ""
    w("")
    w("@cute.jit")
    w(f"def run({_params(tensors, scalars)}, stream: cuda.CUstream):")
    with w.block():
        w(f"nt = ({len_tensor}.shape[1] + {TILE - 1}) // {TILE}")
        w(f"kernel({_args(tensors, scalars)}).launch(grid=[nt, 1, 1], block=[{T}, 1, 1], stream=stream{pdl})")
    w("return run")


def emit_striped_load_1d(w, *, g_in, stile, T, I, VEC, ident_expr, extra_loads=(), vec_var="g_xv"):
    """Emit striped coalesced load from flat 1-D tensor ``g_in`` into padded smem ``stile`` (``idx + (idx >> 5)``).

    ``extra_loads`` is an optional tuple of ``(g_extra, s_extra, vec_extra_var, tail_zero_expr, padded)`` loaded
    in lockstep with ``g_in`` inside the same full-tile/tail branches (e.g. flags or values alongside keys).
    """
    TILE = T * I
    w(f"if cnt == cutlass.Int32({TILE}):")
    with w.block():
        if VEC == 4:
            chunks = I // 4
            w(f"{vec_var} = cute.zipped_divide({g_in}, (4,))")
            for g_ex, _, v_ex, _, _ in extra_loads:
                w(f"{v_ex} = cute.zipped_divide({g_ex}, (4,))")
            w(f"vbase = bid * cutlass.Int32({TILE // 4})")
            w(f"for c in cutlass.range_constexpr({chunks}):")
            with w.block():
                w(f"v = {vec_var}[(None, vbase + c * {T} + tid)].load()")
                w(f"idx0 = (c * {T} + tid) * 4")
                w("p0 = idx0 + (idx0 >> 5)")
                w(f"{stile}[p0] = v[0]")
                w(f"{stile}[p0 + 1] = v[1]")
                w(f"{stile}[p0 + 2] = v[2]")
                w(f"{stile}[p0 + 3] = v[3]")
                for idx_ex, (_, s_ex, v_ex, _, padded) in enumerate(extra_loads):
                    lv = "fv" if idx_ex == 0 and not padded else f"ev_{idx_ex}"
                    w(f"{lv} = {v_ex}[(None, vbase + c * {T} + tid)].load()")
                    base_p = "p0" if padded else "idx0"
                    w(f"{s_ex}[{base_p}] = {lv}[0]")
                    w(f"{s_ex}[{base_p} + 1] = {lv}[1]")
                    w(f"{s_ex}[{base_p} + 2] = {lv}[2]")
                    w(f"{s_ex}[{base_p} + 3] = {lv}[3]")
        else:
            w(f"for j in cutlass.range_constexpr({I}):")
            with w.block():
                w(f"idx = j * {T} + tid")
                w(f"{stile}[idx + (idx >> 5)] = {g_in}[base + idx]")
                for g_ex, s_ex, _, _, padded in extra_loads:
                    dst = "idx + (idx >> 5)" if padded else "idx"
                    w(f"{s_ex}[{dst}] = {g_ex}[base + idx]")
    w("else:")
    with w.block():
        w(f"for j in cutlass.range_constexpr({I}):")
        with w.block():
            w(f"idx = j * {T} + tid")
            w(f"e = {ident_expr}")
            for idx_ex, (_, _, _, zero_ex, padded) in enumerate(extra_loads):
                tv = "fl" if idx_ex == 0 and not padded else f"ex_{idx_ex}"
                w(f"{tv} = {zero_ex}")
            w("if idx < cnt:")
            with w.block():
                w(f"e = {g_in}[base + idx]")
                for idx_ex, (g_ex, _, _, _, padded) in enumerate(extra_loads):
                    tv = "fl" if idx_ex == 0 and not padded else f"ex_{idx_ex}"
                    w(f"{tv} = {g_ex}[base + idx]")
            w(f"{stile}[idx + (idx >> 5)] = e")
            for idx_ex, (_, s_ex, _, _, padded) in enumerate(extra_loads):
                tv = "fl" if idx_ex == 0 and not padded else f"ex_{idx_ex}"
                dst = "idx + (idx >> 5)" if padded else "idx"
                w(f"{s_ex}[{dst}] = {tv}")


def emit_blocked_read(w, *, stile, ct, I, div32, out_var="vals", b0_var="b0", emit_b0_always=False):
    """Emit zero-bank-conflict blocked read of ``I`` consecutive items per thread from padded smem ``stile``."""
    if emit_b0_always:
        w(f"{b0_var} = tid * {I}")
        if div32:
            w(f"bp = {b0_var} + ({b0_var} >> 5)")
            w(f"{out_var} = [{ct}({stile}[bp + j]) for j in range({I})]")
        else:
            w(f"{out_var} = [{ct}({stile}[{b0_var} + j + (({b0_var} + j) >> 5)]) for j in range({I})]")
    else:
        if div32:
            w(f"{b0_var} = tid * {I}")
            w(f"bp = {b0_var} + ({b0_var} >> 5)")
            w(f"{out_var} = [{ct}({stile}[bp + j]) for j in range({I})]")
        else:
            w(f"{out_var} = [{ct}({stile}[tid * {I} + j + ((tid * {I} + j) >> 5)]) for j in range({I})]")


def emit_warp_transpose_load_1d(w, *, g_in, stile, ct, T, I, VEC, div32, ident_expr, out_var, vec_var="g_xv", emit_coords=True):
    """Warp-local coalesced 128-bit load -> per-warp padded smem -> ``sync_warp`` -> zero-bank-conflict blocked read.

    Eliminates CTA-wide ``sync_threads()`` barriers before block scans while keeping full 128-bit coalescing.
    """
    TILE = T * I
    WT = 32 * I
    WS = WT + (WT >> 5)
    if emit_coords:
        w(f"ws0 = wid * cutlass.Int32({WS})")
        w(f"wbase = base + wid * cutlass.Int32({WT})")
        w(f"b0 = tid * {I}")
        w(f"wb0 = lane * {I}")
    w(f"if cnt == cutlass.Int32({TILE}):")
    with w.block():
        if VEC == 4:
            chunks = I // 4
            w(f"{vec_var} = cute.zipped_divide({g_in}, (4,))")
            w(f"vbase_w = bid * cutlass.Int32({TILE // 4}) + wid * cutlass.Int32({WT // 4})")
            w(f"for c in cutlass.range_constexpr({chunks}):")
            with w.block():
                w(f"v = {vec_var}[(None, vbase_w + c * 32 + lane)].load()")
                w("idx0 = (c * 32 + lane) * 4")
                w("p0 = ws0 + idx0 + (idx0 >> 5)")
                w(f"{stile}[p0] = v[0]")
                w(f"{stile}[p0 + 1] = v[1]")
                w(f"{stile}[p0 + 2] = v[2]")
                w(f"{stile}[p0 + 3] = v[3]")
        else:
            w(f"for j in cutlass.range_constexpr({I}):")
            with w.block():
                w("idx = j * 32 + lane")
                w(f"{stile}[ws0 + idx + (idx >> 5)] = {g_in}[wbase + idx]")
    w("else:")
    with w.block():
        w(f"for j in cutlass.range_constexpr({I}):")
        with w.block():
            w("idx = j * 32 + lane")
            w(f"e = {ident_expr}")
            w(f"if wid * cutlass.Int32({WT}) + idx < cnt:")
            with w.block():
                w(f"e = {g_in}[wbase + idx]")
            w(f"{stile}[ws0 + idx + (idx >> 5)] = e")
    w("cute.arch.sync_warp()")
    if div32:
        if emit_coords:
            w("wbp = ws0 + wb0 + (wb0 >> 5)")
        w(f"{out_var} = [{ct}({stile}[wbp + j]) for j in range({I})]")
    else:
        w(f"{out_var} = [{ct}({stile}[ws0 + wb0 + j + ((wb0 + j) >> 5)]) for j in range({I})]")


def emit_warp_transpose_store_1d(w, *, g_out, stile, ct, T, I, VEC, vec_var="g_yv"):
    """Warp-local ``sync_warp`` -> coalesced 128-bit store from per-warp padded smem ``stile`` into ``g_out``."""
    TILE = T * I
    WT = 32 * I
    w("cute.arch.sync_warp()")
    w(f"if cnt == cutlass.Int32({TILE}):")
    with w.block():
        if VEC == 4:
            chunks = I // 4
            w(f"{vec_var} = cute.zipped_divide({g_out}, (4,))")
            w(f"vbase_w = bid * cutlass.Int32({TILE // 4}) + wid * cutlass.Int32({WT // 4})")
            w(f"for c in cutlass.range_constexpr({chunks}):")
            with w.block():
                w("idx0 = (c * 32 + lane) * 4")
                w("p0 = ws0 + idx0 + (idx0 >> 5)")
                w(f"ov = cute.make_rmem_tensor((4,), {ct})")
                w(f"ov[0] = {stile}[p0]")
                w(f"ov[1] = {stile}[p0 + 1]")
                w(f"ov[2] = {stile}[p0 + 2]")
                w(f"ov[3] = {stile}[p0 + 3]")
                w(f"cute.autovec_copy(ov, {vec_var}[(None, vbase_w + c * 32 + lane)])")
        else:
            w(f"for j in cutlass.range_constexpr({I}):")
            with w.block():
                w("idx = j * 32 + lane")
                w(f"{g_out}[wbase + idx] = {stile}[ws0 + idx + (idx >> 5)]")
    w("else:")
    with w.block():
        w(f"for j in cutlass.range_constexpr({I}):")
        with w.block():
            w("idx = j * 32 + lane")
            w(f"if wid * cutlass.Int32({WT}) + idx < cnt:")
            with w.block():
                w(f"{g_out}[wbase + idx] = {stile}[ws0 + idx + (idx >> 5)]")


def emit_warp_inclusive_scan(w, *, var, comb, prefix="up"):
    """Emit 5-step intra-warp inclusive scan using ``cute.arch.shuffle_sync_up``."""
    for off in (1, 2, 4, 8, 16):
        w(f"{prefix}_{off} = cute.arch.shuffle_sync_up({var}, {off})")
        w(f"if lane >= {off}:")
        with w.block():
            w(f"{var} = {comb(f'{prefix}_{off}', var)}")


def emit_block_scan_from_warp(w, *, incl_var, sWarp, W, ct, ident_expr, comb, total_var="total", excl_var="excl_t",
                              cast_smem=True, wbase_var="wbase"):
    """After ``emit_warp_inclusive_scan`` on ``incl_var``, store warp totals to ``sWarp``, sync, compute
    block ``total`` and each thread's block-exclusive prefix ``excl_t``."""
    rd = (lambda i: f"{ct}({sWarp}[{i}])") if cast_smem else (lambda i: f"{sWarp}[{i}]")
    w("if lane == 31:")
    with w.block():
        w(f"{sWarp}[wid] = {incl_var}")
    w("cute.arch.sync_threads()")
    w(f"{total_var} = {rd('0')}")
    w(f"woff = {rd('0')}")
    w(f"for wi in cutlass.range_constexpr(1, {W}):")
    with w.block():
        w(f"tw = {rd('wi')}")
        w(f"{total_var} = {comb(total_var, 'tw')}")
        w("if wi < wid:")
        with w.block():
            w(f"woff = {comb('woff', 'tw')}")
    w(f"{wbase_var} = {ident_expr}")
    w("if wid > 0:")
    with w.block():
        w(f"{wbase_var} = woff")
    w(f"prev_w = cute.arch.shuffle_sync_up({incl_var}, 1)")
    w(f"{excl_var} = {wbase_var}")
    w("if lane > 0:")
    with w.block():
        w(f"{excl_var} = {comb(wbase_var, 'prev_w')}")


def emit_striped_store_1d(w, *, g_out, stile, ct, T, I, VEC, vec_var="g_yv"):
    """Emit striped coalesced 128-bit store from padded smem ``stile`` to flat 1-D tensor ``g_out``."""
    TILE = T * I
    w(f"if cnt == cutlass.Int32({TILE}):")
    with w.block():
        if VEC == 4:
            chunks = I // 4
            w(f"{vec_var} = cute.zipped_divide({g_out}, (4,))")
            w(f"vbase = bid * cutlass.Int32({TILE // 4})")
            w(f"for c in cutlass.range_constexpr({chunks}):")
            with w.block():
                w(f"idx0 = (c * {T} + tid) * 4")
                w("p0 = idx0 + (idx0 >> 5)")
                w(f"rv = cute.make_rmem_tensor((4,), {ct})")
                w(f"rv[0] = {stile}[p0]")
                w(f"rv[1] = {stile}[p0 + 1]")
                w(f"rv[2] = {stile}[p0 + 2]")
                w(f"rv[3] = {stile}[p0 + 3]")
                w(f"{vec_var}[(None, vbase + c * {T} + tid)] = rv.load()")
        else:
            w(f"for j in cutlass.range_constexpr({I}):")
            with w.block():
                w(f"idx = j * {T} + tid")
                w(f"{g_out}[base + idx] = {stile}[idx + (idx >> 5)]")
    w("else:")
    with w.block():
        w(f"for j in cutlass.range_constexpr({I}):")
        with w.block():
            w(f"idx = j * {T} + tid")
            w("if idx < cnt:")
            with w.block():
                w(f"{g_out}[base + idx] = {stile}[idx + (idx >> 5)]")
