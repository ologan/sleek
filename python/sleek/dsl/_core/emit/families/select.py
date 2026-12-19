# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Single-pass decoupled look-back stream compaction / partition / unique emitter (CUB pilot step 4)."""

from __future__ import annotations

from .block_ops import (
    emit_block_scan_from_warp,
    emit_blocked_read,
    emit_striped_load_1d,
    emit_tile_launch,
    emit_warp_inclusive_scan,
    read_lb_plan,
)
from .common import _free_stores, _params
from .lookback import emit_epoch_lookback
from .registry import FamilySpec, lookback_verify_shapes, register
from ...lfam.select import SELECT_DECL

_PRED_OP = {"gt": ">", "ge": ">=", "lt": "<", "le": "<=", "ne": "!="}
_EXPR_CMP = {"lt": "<", "le": "<=", "eq": "==", "ne": "!="}
_EXPR_BIN = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
def _emit_scalar_expr(node, val_var: str, ct: str) -> str:
    """Emit a scalar CuTe DSL expression for an arbitrary ``ex`` predicate tree evaluated on ``val_var``."""
    op = node.op
    if op == "in":
        return val_var
    if op == "lit":
        nct = f"cutlass.{node.dtype.cutlass}"
        return f"{nct}({repr(node.attr)})"
    if op in ("cast", "round"):
        return f"cutlass.{node.attr}({_emit_scalar_expr(node.args[0], val_var, ct)})"
    if op == "neg":
        return f"(-{_emit_scalar_expr(node.args[0], val_var, ct)})"
    if op == "abs":
        a = _emit_scalar_expr(node.args[0], val_var, ct)
        if node.dtype.name == "float32":
            return f"cute.math.absf({a})"
        return f"cutlass.select_({a} < {ct}(0), -{a}, {a})"
    if op in _EXPR_BIN:
        return f"({_emit_scalar_expr(node.args[0], val_var, ct)} {_EXPR_BIN[op]} {_emit_scalar_expr(node.args[1], val_var, ct)})"
    if op in ("min", "max"):
        a = _emit_scalar_expr(node.args[0], val_var, ct)
        b = _emit_scalar_expr(node.args[1], val_var, ct)
        return f"cutlass.{op}({a}, {b})"
    if op in _EXPR_CMP:
        a = _emit_scalar_expr(node.args[0], val_var, ct)
        b = _emit_scalar_expr(node.args[1], val_var, ct)
        return f"({a} {_EXPR_CMP[op]} {b})"
    if op == "where":
        c = _emit_scalar_expr(node.args[0], val_var, ct)
        t = _emit_scalar_expr(node.args[1], val_var, ct)
        f = _emit_scalar_expr(node.args[2], val_var, ct)
        return f"cutlass.select_({c}, {t}, {f})"
    raise ValueError(f"unsupported op {op!r} in select predicate expression tree")
def _select_nodes(prog):
    sel_v, sel_out, num_out = None, None, None
    for st in _free_stores(prog):
        if st.node.op == "select":
            sel_v, sel_out = st.node, st.out
        elif st.node.op == "select_count":
            num_out = st.out
    if sel_v is None or sel_out is None or num_out is None:
        raise AssertionError("select family requires both an ex.select output and an ex.select_count output")
    return sel_v, sel_out, num_out
def emit_select(w, prog, plan, tensors, scalars):
    """CUB pilot step 4: single-pass decoupled look-back DeviceSelect ({If, Flagged, Unique}) and
    DevicePartition ({If, Flagged}) sharing the 30-bit epoch-tagged tile-state protocol with ``scan``."""
    sn, out_t, num_t = _select_nodes(prog)
    mode, pred = sn.attr
    dn = sn.dtype.name
    ct = f"cutlass.{sn.dtype.cutlass}"
    T, I, VEC, TILE, W, SMEM_N, first_ns, spin_ns, delay_grid, watchdog, withhold, budget, div32 = read_lb_plan(plan, "select")
    x_name = sn.args[0].attr[1]
    out_name = out_t.name
    num_name = num_t.name
    flagged = pred == "flagged"
    unique = mode == "unique"
    expr_pred = pred == "expr"
    partition = mode == "partition"
    flag_name = sn.args[1].attr[1] if flagged else None
    arg_expr = None
    if not flagged and not unique and not expr_pred:
        an = sn.args[1]
        arg_expr = f"{ct}({scalars[an.attr].name})" if an.op == "param" else f"{ct}({repr(an.attr)})"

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
            if flagged:
                w(f"sflag = smem.allocate_tensor(cutlass.Uint8, cute.make_layout(({TILE},)), byte_alignment=16)")
            w(f"sWarp = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({W},)), byte_alignment=16)")
            w("sBc = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), byte_alignment=16)")
            w(f"n = {x_name}.shape[1]")
            w(f"g_x = cute.make_tensor({x_name}.iterator, cute.make_layout((n,), stride=(1,)))")
            if flagged:
                w(f"g_f = cute.make_tensor({flag_name}.iterator, cute.make_layout((n,), stride=(1,)))")
            w(f"g_out = cute.make_tensor({out_name}.iterator, cute.make_layout((n,), stride=(1,)))")
            if arg_expr is not None:
                w(f"arg_v = {arg_expr}")
            w(f"nt = (n + cutlass.Int32({TILE - 1})) // cutlass.Int32({TILE})")
            w(f"base = bid * cutlass.Int32({TILE})")
            w(f"cnt = cutlass.min(cutlass.Int32({TILE}), n - base)")
            w("# 1. striped load -> bank-conflict-free padded shared memory")
            extra_loads = (("g_f", "sflag", "g_fv", "cutlass.Uint8(0)", False),) if flagged else ()
            emit_striped_load_1d(w, g_in="g_x", stile="stile", T=T, I=I, VEC=VEC, ident_expr=f"{ct}(0)", extra_loads=extra_loads)
            if unique:
                w(f"gprev = {ct}(0)")
                w("if tid == 0:")
                with w.block():
                    w("if bid > cutlass.Int32(0):")
                    with w.block():
                        w("gprev = g_x[base - cutlass.Int32(1)]")
            w("cute.arch.sync_threads()")
            w("# 2. blocked read, predicate evaluation, and block exclusive scan of selected counts")
            emit_blocked_read(w, stile="stile", ct=ct, I=I, div32=div32, emit_b0_always=True)
            w("c = cutlass.Int32(0)")
            w("sels = []")
            for j in range(I):
                if flagged:
                    w(f"keep_{j} = sflag[b0 + {j}] != cutlass.Uint8(0)")
                elif unique:
                    if j == 0:
                        w("prev_0 = gprev")
                        w("if tid > 0:")
                        with w.block():
                            w("pm1 = b0 - cutlass.Int32(1)")
                            w(f"prev_0 = {ct}(stile[pm1 + (pm1 >> 5)])")
                        w("keep_0 = not (vals[0] == prev_0)")
                        w("if tid == 0:")
                        with w.block():
                            w("if bid == cutlass.Int32(0):")
                            with w.block():
                                w("keep_0 = cutlass.Boolean(True)")
                    else:
                        w(f"keep_{j} = not (vals[{j}] == vals[{j - 1}])")
                elif expr_pred:
                    w(f"keep_{j} = {_emit_scalar_expr(sn.args[1], f'vals[{j}]', ct)}")
                else:
                    op_sym = _PRED_OP[pred]
                    w(f"keep_{j} = vals[{j}] {op_sym} arg_v")
                w(f"s_{j} = cutlass.select_(keep_{j}, cutlass.Int32(1), cutlass.Int32(0)) * cutlass.select_(b0 + {j} < cnt, cutlass.Int32(1), cutlass.Int32(0))")
                w(f"sels.append(s_{j})")
                w(f"c = c + s_{j}")
            w("incl = c")
            emit_warp_inclusive_scan(w, var="incl", comb=lambda a, b: f"{b} + {a}")
            emit_block_scan_from_warp(w, incl_var="incl", sWarp="sWarp", W=W, ct="cutlass.Int32",
                                      ident_expr="cutlass.Int32(0)", comb=lambda a, b: f"{a} + {b}", cast_smem=False)
            emit_epoch_lookback(
                w, op_name="add", dn="int32", ct="cutlass.Int32", comb=lambda a, b: f"({a} + {b})",
                first_ns=first_ns, spin_ns=spin_ns, delay_grid=delay_grid,
                watchdog=watchdog, withhold=withhold, budget=budget,
                ident_var="cutlass.Int32(0)", init_var="cutlass.Int32(0)", total_var="total", bc_var="sBc",
            )
            w("out0 = cutlass.Int32(sBc[0])")
            w("# 4. compaction / two-way partition scatter (reusing stile after look-back barrier)")
            if partition:
                w("sr = excl_t")
                w("rr = total + cutlass.Int32(b0) - excl_t")
                for j in range(I):
                    w(f"if b0 + {j} < cnt:")
                    with w.block():
                        w(f"if sels[{j}] != cutlass.Int32(0):")
                        with w.block():
                            w(f"stile[sr] = vals[{j}]")
                            w("sr = sr + cutlass.Int32(1)")
                        w("else:")
                        with w.block():
                            w(f"stile[rr] = vals[{j}]")
                            w("rr = rr + cutlass.Int32(1)")
                w("cute.arch.sync_threads()")
                w("k = tid")
                w("while k < total:")
                with w.block():
                    w("g_out[out0 + k] = stile[k]")
                    w(f"k = k + cutlass.Int32({T})")
                w("rend = n - cutlass.Int32(1) - (base - out0)")
                w("nrej = cnt - total")
                w("k = tid")
                w("while k < nrej:")
                with w.block():
                    w("g_out[rend - k] = stile[total + k]")
                    w(f"k = k + cutlass.Int32({T})")
            else:
                w(f"if total > cutlass.Int32({T}):")
                with w.block():
                    w("r = excl_t")
                    for j in range(I):
                        w(f"if sels[{j}] != cutlass.Int32(0):")
                        with w.block():
                            w(f"stile[r] = vals[{j}]")
                            w("r = r + cutlass.Int32(1)")
                    w("cute.arch.sync_threads()")
                    w("k = tid")
                    w("while k < total:")
                    with w.block():
                        w("g_out[out0 + k] = stile[k]")
                        w(f"k = k + cutlass.Int32({T})")
                w("else:")
                with w.block():
                    w("r = excl_t")
                    for j in range(I):
                        w(f"if sels[{j}] != cutlass.Int32(0):")
                        with w.block():
                            w(f"g_out[out0 + r] = vals[{j}]")
                            w("r = r + cutlass.Int32(1)")
            w("# 5. last tile publishes total selected count")
            w("if bid == nt - cutlass.Int32(1):")
            with w.block():
                w("if tid == 0:")
                with w.block():
                    w(f"{num_name}[0] = out0 + total")
        emit_tile_launch(w, tensors=tensors, scalars=scalars, len_tensor=x_name, TILE=TILE, T=T)
    w("")
    w("")
SELECT_SPEC = register(FamilySpec(
    decl=SELECT_DECL,
    emit_fn=emit_select,
    explain_flow_fn=lambda plan: (
        f"one CTA per tile of {plan['select.tile']} elements ({plan['select.threads']} threads x {plan['select.items']} items); "
        "striped 128-bit load into bank-conflict-free shared memory, predicate evaluation and block count scan, "
        "warp-0 decoupled look-back through epoch-tagged 8-byte tile-state words, two-path compaction / partition scatter"
    ),
    explain_launch_fn=lambda plan: f", tile = {plan['select.tile']} ({plan['select.items']} items/thread)",
    verify_shapes_fn=lookback_verify_shapes("select"),
    tile_field="select.tile",
    zero_fill_outputs=True,
))
