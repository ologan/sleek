# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Single-pass decoupled look-back scan emitter (CUB pilot step 3: DeviceScan)."""

from __future__ import annotations

from .block_ops import (
    emit_block_scan_from_warp,
    emit_tile_launch,
    emit_warp_inclusive_scan,
    emit_warp_transpose_load_1d,
    emit_warp_transpose_store_1d,
    read_lb_plan,
)
from .common import _free_stores, _params
from .lookback import emit_epoch_lookback
from .registry import FamilySpec, lookback_verify_shapes, register
from ...lfam.scan import SCAN_DECL

_IDENT_CODE = {
    ("float32", "add"): "cutlass.Float32(-0.0)",
    ("float32", "min"): "cutlass.Float32(float('nan'))",
    ("float32", "max"): "cutlass.Float32(float('nan'))",
    ("int32", "add"): "cutlass.Int32(0)",
    ("int32", "min"): "cutlass.Int32(2147483647)",
    ("int32", "max"): "cutlass.Int32(-2147483648)",
    ("uint32", "add"): "cutlass.Uint32(0)",
    ("uint32", "min"): "cutlass.Uint32(4294967295)",
    ("uint32", "max"): "cutlass.Uint32(0)",
}
def _comb(op_name, ct, is_float, a, b):
    if op_name == "add":
        return f"({a} + {b})"
    if is_float:
        return f"cute.arch.fmin({a}, {b})" if op_name == "min" else f"cute.arch.fmax({a}, {b})"
    cmp = "<" if op_name == "min" else ">"
    return f"{ct}(cutlass.select_({b} {cmp} {a}, {b}, {a}))"
def _scan_node(prog):
    for st in _free_stores(prog):
        if st.node.op == "scan":
            return st.node
    raise AssertionError("scan family without a scan store")
def emit_scan(w, prog, plan, tensors, scalars):
    """CUB pilot step 3: single-pass decoupled look-back scan with 30-bit epoch header, 128-bit flat 1-D CuTe
    loads/stores, bank-conflict-free shared-memory transpose, single-tile shortcut, optional watchdog,
    and optional WarpSpeed 1-D TMA bulk warp-specialized schedule (``scan.schedule = 'warpspeed'``)."""
    stores = _free_stores(prog, plan)
    sn = next(st.node for st in stores if st.node.op == "scan")
    op_name, inclusive = sn.attr
    dn = sn.dtype.name
    ct = f"cutlass.{sn.dtype.cutlass}"
    is_float = dn == "float32"
    ident = _IDENT_CODE[(dn, op_name)]
    comb = lambda a, b: _comb(op_name, ct, is_float, a, b)
    if plan.get("scan.schedule") == "warpspeed":
        from .tma_bulk_scan import emit_tma_bulk_scan
        emit_tma_bulk_scan(w, prog, plan, tensors, scalars, sn=sn, comb=comb, ident=ident)
        return
    T, I, VEC, TILE, W, SMEM_N, first_ns, spin_ns, delay_grid, watchdog, withhold, budget, div32 = read_lb_plan(plan, "scan")
    x_name = sn.args[0].attr[1]
    y_name = stores[0].out.name
    if len(sn.args) > 1:
        in_arg = sn.args[1]
        if in_arg.op == "param":
            init_expr = f"{ct}({scalars[in_arg.attr].name})"
        else:
            init_expr = f"{ct}({repr(in_arg.attr)})"
    else:
        init_expr = ident
    comb = lambda a, b: _comb(op_name, ct, is_float, a, b)

    w(f"ITEMS = {I}")
    w(f"TILE = {TILE}")
    w(f"VEC = {VEC}")
    w("")
    w("def make_kernel(allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            w("tid, _, _ = cute.arch.thread_idx()")
            w("bid, _, _ = cute.arch.block_idx()")
            w("wid = tid >> 5")
            w("lane = tid & 31")
            w("smem = cutlass.memory.SmemAllocator()")
            w(f"stile = smem.allocate_tensor({ct}, cute.make_layout(({SMEM_N},)), byte_alignment=16)")
            w(f"sWarp = smem.allocate_tensor({ct}, cute.make_layout(({W},)), byte_alignment=16)")
            w(f"sBc = smem.allocate_tensor({ct}, cute.make_layout((1,)), byte_alignment=16)")
            w(f"n = {x_name}.shape[1]")
            w(f"g_x = cute.make_tensor({x_name}.iterator, cute.make_layout((n,), stride=(1,)))")
            w(f"g_y = cute.make_tensor({y_name}.iterator, cute.make_layout((n,), stride=(1,)))")
            w(f"ident = {ident}")
            w(f"init_v = {init_expr}")
            w(f"nt = (n + cutlass.Int32({TILE - 1})) // cutlass.Int32({TILE})")
            w(f"base = bid * cutlass.Int32({TILE})")
            w(f"cnt = cutlass.min(cutlass.Int32({TILE}), n - base)")
            w("# 1. warp-local coalesced 128-bit load -> per-warp padded smem (zero CTA barriers)")
            emit_warp_transpose_load_1d(w, g_in="g_x", stile="stile", ct=ct, T=T, I=I, VEC=VEC, div32=div32,
                                        ident_expr="ident", out_var="vals", vec_var="g_xv", emit_coords=True)
            w("# 2. per-thread reduction -> block exclusive scan + tile aggregate")
            w("agg_t = vals[0]")
            for j in range(1, I):
                w(f"agg_t = {comb('agg_t', f'vals[{j}]')}")
            w("incl = agg_t")
            emit_warp_inclusive_scan(w, var="incl", comb=comb)
            emit_block_scan_from_warp(w, incl_var="incl", sWarp="sWarp", W=W, ct=ct, ident_expr="ident", comb=comb,
                                      wbase_var="wb_pre")
            emit_epoch_lookback(
                w, op_name=op_name, dn=dn, ct=ct, comb=comb,
                first_ns=first_ns, spin_ns=spin_ns, delay_grid=delay_grid,
                watchdog=watchdog, withhold=withhold, budget=budget,
            )
            w("# 4. per-thread scan with tile prefix -> per-warp padded smem -> coalesced 128-bit store (zero CTA barriers)")
            w(f"acc = {comb(f'{ct}(sBc[0])', 'excl_t')}")
            for j in range(I):
                dst = f"wbp + {j}" if div32 else f"ws0 + wb0 + {j} + ((wb0 + {j}) >> 5)"
                if inclusive:
                    w(f"acc = {comb('acc', f'vals[{j}]')}")
                    w(f"stile[{dst}] = acc")
                else:
                    w(f"stile[{dst}] = acc")
                    if j + 1 < I:
                        w(f"acc = {comb('acc', f'vals[{j}]')}")
            emit_warp_transpose_store_1d(w, g_out="g_y", stile="stile", ct=ct, T=T, I=I, VEC=VEC)
        emit_tile_launch(w, tensors=tensors, scalars=scalars, len_tensor=x_name, TILE=TILE, T=T)
    w("")
    w("")
SCAN_SPEC = register(FamilySpec(
    decl=SCAN_DECL,
    emit_fn=emit_scan,
    explain_flow_fn=lambda plan: (
        f"one CTA per tile of {plan['scan.tile']} elements ({plan['scan.threads']} threads x {plan['scan.items']} items); "
        "striped 128-bit load into bank-conflict-free shared memory, block scan, warp-0 decoupled look-back "
        "through epoch-tagged 8-byte tile-state words, striped store"
    ),
    explain_launch_fn=lambda plan: f", tile = {plan['scan.tile']} ({plan['scan.items']} items/thread)",
    verify_shapes_fn=lookback_verify_shapes("scan"),
    tile_field="scan.tile",
))
