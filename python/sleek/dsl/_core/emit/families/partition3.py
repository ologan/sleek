# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Single-pass decoupled look-back key-value compaction & 3-way partition emitters (CUB pilot step 5):
  - ``ubk``:       DeviceSelect::UniqueByKey (keys, vals -> keys_out, vals_out, num)
  - ``three_way``: DevicePartition::If 3-way (x, arg1, arg2 -> first, second, unselected, counts)"""

from __future__ import annotations

from .block_ops import (
    emit_block_scan_from_warp,
    emit_blocked_read,
    emit_striped_load_1d,
    emit_tile_launch,
    emit_warp_inclusive_scan,
    read_lb_plan,
)
from .bykey import _emit_pair_block_scan, _find_primary
from .common import _params
from .lookback import emit_epoch_lookback, emit_epoch_lookback_pair, emit_pair_128_helpers
from .registry import FamilySpec, lookback_verify_shapes, register
from ...lfam.partition3 import THREE_WAY_DECL, UBK_DECL

_PRED_OP = {"gt": ">", "ge": ">=", "lt": "<", "le": "<=", "ne": "!="}
def emit_ubk(w, ir, plan, tensors, scalars):
    """CUB pilot step 5: DeviceSelect::UniqueByKey keeping the first key and value of each consecutive run."""
    sn, out_k_t, slots = _find_primary(ir, "ubk")
    k_node, v_node = sn.args[0], sn.args[1]
    k_name, v_name = k_node.attr[1], v_node.attr[1]
    k_ct = f"cutlass.{k_node.dtype.cutlass}"
    v_ct = f"cutlass.{v_node.dtype.cutlass}"
    out_v_t = slots["vals"]
    num_t = slots["num"]

    T, I, VEC, TILE, W, SMEM_N, first_ns, spin_ns, delay_grid, watchdog, withhold, budget, div32 = read_lb_plan(plan, "ubk")

    w(f"ITEMS = {I}")
    w(f"TILE = {TILE}")
    w(f"VEC = {VEC}")
    w("")
    w("def make_kernel(allow_racy=False):")
    with w.block():
        emit_pair_128_helpers(w)
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            w("tid, _, _ = cute.arch.thread_idx()")
            w("bid, _, _ = cute.arch.block_idx()")
            w("wid = tid >> 5")
            w("lane = tid & 31")
            w("smem = cutlass.memory.SmemAllocator()")
            w(f"sk = smem.allocate_tensor({k_ct}, cute.make_layout(({SMEM_N},)), byte_alignment=16)")
            w(f"sv = smem.allocate_tensor({v_ct}, cute.make_layout(({SMEM_N},)), byte_alignment=16)")
            w(f"sWarp = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({W},)), byte_alignment=16)")
            w("sBc = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), byte_alignment=16)")
            w(f"n = {k_name}.shape[1]")
            w(f"g_k = cute.make_tensor({k_name}.iterator, cute.make_layout((n,), stride=(1,)))")
            w(f"g_v = cute.make_tensor({v_name}.iterator, cute.make_layout((n,), stride=(1,)))")
            w(f"g_uk = cute.make_tensor({out_k_t.name}.iterator, cute.make_layout((n,), stride=(1,)))")
            w(f"g_uv = cute.make_tensor({out_v_t.name}.iterator, cute.make_layout((n,), stride=(1,)))")
            w(f"nt = (n + cutlass.Int32({TILE - 1})) // cutlass.Int32({TILE})")
            w(f"base = bid * cutlass.Int32({TILE})")
            w(f"cnt = cutlass.min(cutlass.Int32({TILE}), n - base)")
            w("# 1. striped load keys & values -> bank-conflict-free padded shared memory")
            emit_striped_load_1d(w, g_in="g_k", stile="sk", T=T, I=I, VEC=VEC, ident_expr=f"{k_ct}(0)",
                                 extra_loads=(("g_v", "sv", "g_vv", f"{v_ct}(0)", True),))
            w(f"gprev = {k_ct}(0)")
            w("if tid == 0:")
            with w.block():
                w("if bid > cutlass.Int32(0):")
                with w.block():
                    w("gprev = g_k[base - cutlass.Int32(1)]")
            w("cute.arch.sync_threads()")
            w("# 2. blocked read, head flags, block count scan")
            emit_blocked_read(w, stile="sk", ct=k_ct, I=I, div32=div32, out_var="keys", emit_b0_always=True)
            if div32:
                w(f"vals = [{v_ct}(sv[bp + j]) for j in range({I})]")
            else:
                w(f"vals = [{v_ct}(sv[b0 + j + ((b0 + j) >> 5)]) for j in range({I})]")
            w("prev_0 = gprev")
            w("if tid > 0:")
            with w.block():
                w("pm1 = b0 - cutlass.Int32(1)")
                w(f"prev_0 = {k_ct}(sk[pm1 + (pm1 >> 5)])")
            w("c = cutlass.Int32(0)")
            w("sels = []")
            for j in range(I):
                if j == 0:
                    w("keep_0 = not (keys[0] == prev_0)")
                    w("if tid == 0:")
                    with w.block():
                        w("if bid == cutlass.Int32(0):")
                        with w.block():
                            w("keep_0 = cutlass.Boolean(True)")
                else:
                    w(f"keep_{j} = not (keys[{j}] == keys[{j - 1}])")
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
            w("# 4. two-path compaction scatter of unique keys and values")
            w(f"if total > cutlass.Int32({T}):")
            with w.block():
                w("r = excl_t")
                for j in range(I):
                    w(f"if sels[{j}] != cutlass.Int32(0):")
                    with w.block():
                        w(f"sk[r] = keys[{j}]")
                        w(f"sv[r] = vals[{j}]")
                        w("r = r + cutlass.Int32(1)")
                w("cute.arch.sync_threads()")
                w("idx_s = tid")
                w("while idx_s < total:")
                with w.block():
                    w("g_uk[out0 + idx_s] = sk[idx_s]")
                    w("g_uv[out0 + idx_s] = sv[idx_s]")
                    w(f"idx_s = idx_s + cutlass.Int32({T})")
            w("else:")
            with w.block():
                w("r = excl_t")
                for j in range(I):
                    w(f"if sels[{j}] != cutlass.Int32(0):")
                    with w.block():
                        w(f"g_uk[out0 + r] = keys[{j}]")
                        w(f"g_uv[out0 + r] = vals[{j}]")
                        w("r = r + cutlass.Int32(1)")
            w("# 5. last tile publishes total unique count")
            w("if bid == nt - cutlass.Int32(1):")
            with w.block():
                w("if tid == 0:")
                with w.block():
                    w(f"{num_t.name}[0] = out0 + total")
        emit_tile_launch(w, tensors=tensors, scalars=scalars, len_tensor=k_name, TILE=TILE, T=T)
    w("")
    w("")
def emit_three_way(w, ir, plan, tensors, scalars):
    """CUB pilot step 5: DevicePartition::If 3-way partition (first, second, unselected in input order, packed counts)."""
    sn, out1_t, slots = _find_primary(ir, "three_way")
    pred1, pred2 = sn.attr
    x_node = sn.args[0]
    x_name = x_node.attr[1]
    ct = f"cutlass.{x_node.dtype.cutlass}"
    out2_t = slots["second"]
    outu_t = slots["unselected"]
    cnt_t = slots["counts"]
    a1_n, a2_n = sn.args[1], sn.args[2]
    a1_e = f"{ct}({scalars[a1_n.attr].name})" if a1_n.op == "param" else f"{ct}({repr(a1_n.attr)})"
    a2_e = f"{ct}({scalars[a2_n.attr].name})" if a2_n.op == "param" else f"{ct}({repr(a2_n.attr)})"
    op1, op2 = _PRED_OP[pred1], _PRED_OP[pred2]

    T, I, VEC, TILE, W, SMEM_N, first_ns, spin_ns, delay_grid, watchdog, withhold, budget, div32 = read_lb_plan(plan, "three_way")
    v_comb = lambda a, b: f"({a} + {b})"

    w(f"ITEMS = {I}")
    w(f"TILE = {TILE}")
    w(f"VEC = {VEC}")
    w("")
    w("def make_kernel(allow_racy=False):")
    with w.block():
        emit_pair_128_helpers(w)
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            w("tid, _, _ = cute.arch.thread_idx()")
            w("bid, _, _ = cute.arch.block_idx()")
            w("wid = tid >> 5")
            w("lane = tid & 31")
            w("smem = cutlass.memory.SmemAllocator()")
            w(f"stile = smem.allocate_tensor({ct}, cute.make_layout(({SMEM_N},)), byte_alignment=16)")
            w(f"sWarpK = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({W},)), byte_alignment=16)")
            w(f"sWarpV = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({W},)), byte_alignment=16)")
            w("sBcK = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), byte_alignment=16)")
            w("sBcV = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), byte_alignment=16)")
            w(f"n = {x_name}.shape[1]")
            w(f"g_x = cute.make_tensor({x_name}.iterator, cute.make_layout((n,), stride=(1,)))")
            w(f"g_p1 = cute.make_tensor({out1_t.name}.iterator, cute.make_layout((n,), stride=(1,)))")
            w(f"g_p2 = cute.make_tensor({out2_t.name}.iterator, cute.make_layout((n,), stride=(1,)))")
            w(f"g_pu = cute.make_tensor({outu_t.name}.iterator, cute.make_layout((n,), stride=(1,)))")
            w(f"a1 = {a1_e}")
            w(f"a2 = {a2_e}")
            w("ident_v = cutlass.Int32(0)")
            w(f"nt = (n + cutlass.Int32({TILE - 1})) // cutlass.Int32({TILE})")
            w(f"base = bid * cutlass.Int32({TILE})")
            w(f"cnt = cutlass.min(cutlass.Int32({TILE}), n - base)")
            w("# 1. striped load -> bank-conflict-free padded shared memory")
            emit_striped_load_1d(w, g_in="g_x", stile="stile", T=T, I=I, VEC=VEC, ident_expr=f"{ct}(0)")
            w("cute.arch.sync_threads()")
            w("# 2. blocked read, 3-way classification, dual-counter block exclusive scan")
            emit_blocked_read(w, stile="stile", ct=ct, I=I, div32=div32, out_var="vals", emit_b0_always=True)
            w("agg_k = cutlass.Int32(0)")
            w("agg_v = cutlass.Int32(0)")
            w("cls_list = []")
            for j in range(I):
                w(f"in_{j} = b0 + {j} < cnt")
                w(f"p1_{j} = in_{j} and (vals[{j}] {op1} a1)")
                w(f"p2_{j} = in_{j} and (not p1_{j}) and (vals[{j}] {op2} a2)")
                w(f"f1_{j} = cutlass.select_(p1_{j}, cutlass.Int32(1), cutlass.Int32(0))")
                w(f"f2_{j} = cutlass.select_(p2_{j}, cutlass.Int32(1), cutlass.Int32(0))")
                w(f"cls_list.append(cutlass.select_(p1_{j}, cutlass.Int32(1), cutlass.select_(p2_{j}, cutlass.Int32(2), cutlass.Int32(0))))")
                w(f"agg_k = agg_k + f1_{j}")
                w(f"agg_v = agg_v + f2_{j}")
            _emit_pair_block_scan(w, mode="dual_sum", v_comb=v_comb, v_ct="cutlass.Int32", W=W, ident_v="ident_v")
            emit_epoch_lookback_pair(
                w, mode="dual_sum", v_dn="int32", v_ct="cutlass.Int32", v_comb=v_comb,
                first_ns=first_ns, spin_ns=spin_ns, delay_grid=delay_grid,
                watchdog=watchdog, withhold=withhold, budget=budget,
            )
            w("# 4. two-phase smem scatter of first, second, and unselected (all in input order)")
            w("out1 = sBcK[0]")
            w("out2 = sBcV[0]")
            w("outu = base - out1 - out2")
            w("r1 = excl_k_t")
            w("r2 = total_k + excl_v_t")
            w("ru = total_k + total_v + cutlass.Int32(b0) - excl_k_t - excl_v_t")
            for j in range(I):
                w(f"if in_{j}:")
                with w.block():
                    w(f"if cls_list[{j}] == cutlass.Int32(1):")
                    with w.block():
                        w(f"stile[r1] = vals[{j}]")
                        w("r1 = r1 + cutlass.Int32(1)")
                    w(f"elif cls_list[{j}] == cutlass.Int32(2):")
                    with w.block():
                        w(f"stile[r2] = vals[{j}]")
                        w("r2 = r2 + cutlass.Int32(1)")
                    w("else:")
                    with w.block():
                        w(f"stile[ru] = vals[{j}]")
                        w("ru = ru + cutlass.Int32(1)")
            w("cute.arch.sync_threads()")
            w("idx_s = tid")
            w("while idx_s < total_k:")
            with w.block():
                w("g_p1[out1 + idx_s] = stile[idx_s]")
                w(f"idx_s = idx_s + cutlass.Int32({T})")
            w("idx_s = tid")
            w("while idx_s < total_v:")
            with w.block():
                w("g_p2[out2 + idx_s] = stile[total_k + idx_s]")
                w(f"idx_s = idx_s + cutlass.Int32({T})")
            w("n_unsel = cnt - total_k - total_v")
            w("u_base = total_k + total_v")
            w("idx_s = tid")
            w("while idx_s < n_unsel:")
            with w.block():
                w("g_pu[outu + idx_s] = stile[u_base + idx_s]")
                w(f"idx_s = idx_s + cutlass.Int32({T})")
            w("# 5. last tile publishes packed (n_first, n_second) as int64")
            w("if bid == nt - cutlass.Int32(1):")
            with w.block():
                w("if tid == 0:")
                with w.block():
                    w("tot1 = out1 + total_k")
                    w("tot2 = out2 + total_v")
                    w(f"{cnt_t.name}[0] = cutlass.Int64((cutlass.Uint64(cutlass.Uint32(tot2)) << cutlass.Uint64(32)) | cutlass.Uint64(cutlass.Uint32(tot1)))")
        emit_tile_launch(w, tensors=tensors, scalars=scalars, len_tensor=x_name, TILE=TILE, T=T)
    w("")
    w("")
UBK_SPEC = register(FamilySpec(
    decl=UBK_DECL,
    emit_fn=emit_ubk,
    explain_flow_fn=lambda plan: (
        f"one CTA per tile of {plan['ubk.tile']} elements ({plan['ubk.threads']} threads x {plan['ubk.items']} items); "
        "striped 128-bit key+value load, discontinuity head flags, block count scan, epoch look-back, two-path key+value compaction scatter"
    ),
    explain_launch_fn=lambda plan: f", tile = {plan['ubk.tile']} ({plan['ubk.items']} items/thread)",
    verify_shapes_fn=lookback_verify_shapes("ubk"),
    state_words_per_tile=1,
    tile_field="ubk.tile",
    zero_fill_outputs=True,
))
THREE_WAY_SPEC = register(FamilySpec(
    decl=THREE_WAY_DECL,
    emit_fn=emit_three_way,
    explain_flow_fn=lambda plan: (
        f"one CTA per tile of {plan['three_way.tile']} elements ({plan['three_way.threads']} threads x {plan['three_way.items']} items); "
        "striped 128-bit load, 3-way predicate classification, dual-counter block scan, 128-bit relaxed epoch look-back, smem-staged 3-way scatter"
    ),
    explain_launch_fn=lambda plan: f", tile = {plan['three_way.tile']} ({plan['three_way.items']} items/thread)",
    verify_shapes_fn=lookback_verify_shapes("three_way"),
    state_words_per_tile=2,
    tile_field="three_way.tile",
    zero_fill_outputs=True,
))
