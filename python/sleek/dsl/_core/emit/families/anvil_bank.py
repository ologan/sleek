# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Descriptor-indexed batched ANVIL-II bank family.

Eight precompiled, model-independent kernels (`gather_rails`, `mirror`, `trace`, `normalize`,
`axpy`, `lanes`, `ratio`, `apply`) with runtime shape/mode scalars and zero per-shape JIT."""

from __future__ import annotations

from .common import _args, _params
from .registry import FamilySpec, register
from ...lfam.anvil_bank import ANVIL_BANK_DECL, _op_of

def _example_ext_anvil_bank(ir, plan):
    return '{"R": rows, "C": cols, "TG": 1024, "TS": 1024, "TW": 1024, "MN": 256, "DD": 256, "D5": 5, "CFG": 16, "L": 32}'
def emit_anvil_bank(w, ir, plan, tensors, scalars):
    op = plan["anvil.op"]
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            w("F32 = cutlass.Float32")
            w("BF16 = cutlass.BFloat16")
            w("I32 = cutlass.Int32")
            if op == "gather_rails":
                w("tx, _, _ = cute.arch.thread_idx()")
                w("bx, _, _ = cute.arch.block_idx()")
                w("i = bx * I32(256) + tx")
                w("count = cute.size(x, mode=[0])")
                w("mn = m * n")
                w("if i < count * mn:")
                with w.block():
                    w("b = i // mn")
                    w("rem = i % mn")
                    w("r, c = rem // n, rem % n")
                    w("physical = desc[b, 0] + cutlass.Int64(r) * desc[b, 1] + cutlass.Int64(c)")
                    w("if desc[b, 2] != cutlass.Int64(0):")
                    with w.block():
                        w("physical = desc[b, 0] + cutlass.Int64(c) * desc[b, 1] + cutlass.Int64(r)")
                    w("state = desc[b, 3] + cutlass.Int64(r * n + c)")
                    w("gv = F32(g[physical])")
                    w("fv = f_state[state] + (gv - f_state[state]) * (F32(1.0) - cfg[1])")
                    w("sv = s_state[state] + (gv - s_state[state]) * F32(0.02)")
                    w("f_state[state], s_state[state] = fv, sv")
                    w("blend = cfg[2] * fv + (F32(1.0) - cfg[2]) * sv")
                    w("x[b, rem] = BF16(gv + (blend - gv) * cfg[0])")
            elif op == "mirror":
                w("tx, _, _ = cute.arch.thread_idx()")
                w("bx, _, _ = cute.arch.block_idx()")
                w("i = bx * I32(256) + tx")
                w("count = cute.size(a, mode=[0])")
                w("dd = d * d")
                w("if i < count * dd:")
                with w.block():
                    w("b = i // dd")
                    w("rem = i % dd")
                    w("r, c = rem // d, rem % d")
                    w("if r > c:")
                    with w.block():
                        w("a[b, rem] = a[b, c * d + r]")
            elif op == "trace":
                w("lane, _, _ = cute.arch.thread_idx()")
                w("b, _, _ = cute.arch.block_idx()")
                w("acc = F32(0.0)")
                w("for chunk in range((d + I32(31)) // I32(32)):")
                with w.block():
                    w("j = chunk * I32(32) + lane")
                    w("if j < d:")
                    with w.block():
                        w("acc += F32(a[b, j * d + j])")
                w("for shift in cutlass.range_constexpr(5):")
                with w.block():
                    w("acc += cute.arch.shuffle_sync_bfly(acc, 1 << shift)")
                w("if lane == I32(0):")
                with w.block():
                    w("out_d[b] = F32(1.05) * cute.math.sqrt(acc) + F32(1e-6)")
            elif op == "normalize":
                w("tx, _, _ = cute.arch.thread_idx()")
                w("bx, _, _ = cute.arch.block_idx()")
                w("i = bx * I32(256) + tx")
                w("count = cute.size(t, mode=[0])")
                w("mn = cute.size(t, mode=[1])")
                w("if i < count * mn:")
                with w.block():
                    w("b, rem = i // mn, i % mn")
                    w("dv = den[b]")
                    w("if squared != I32(0):")
                    with w.block():
                        w("dv = dv * dv")
                    w("t[b, rem] = BF16(F32(t[b, rem]) / dv)")
            elif op == "axpy":
                w("tx, _, _ = cute.arch.thread_idx()")
                w("bx, _, _ = cute.arch.block_idx()")
                w("i = bx * I32(256) + tx")
                w("count = cute.size(x, mode=[0])")
                w("mn = cute.size(x, mode=[1])")
                w("if i < count * mn:")
                with w.block():
                    w("b, rem = i // mn, i % mn")
                    w("y[b, rem] = BF16(F32(y[b, rem]) + alpha * F32(x[b, rem]))")
            elif op == "lanes":
                w("lane, _, _ = cute.arch.thread_idx()")
                w("index, _, _ = cute.arch.block_idx()")
                w("acc = F32(0.0)")
                w("if m >= n:")
                with w.block():
                    w("b, axis_lane = index // m, index % m")
                    w("length = n")
                    w("for chunk in range((length + I32(31)) // I32(32)):")
                    with w.block():
                        w("j = chunk * I32(32) + lane")
                        w("if j < length:")
                        with w.block():
                            w("v = F32(x[b, axis_lane * n + j])")
                            w("acc += v * v")
                    w("for shift in cutlass.range_constexpr(5):")
                    with w.block():
                        w("acc += cute.arch.shuffle_sync_bfly(acc, 1 << shift)")
                    w("if lane == I32(0):")
                    with w.block():
                        w("pv = acc / F32(length)")
                        w("ev = e[b, axis_lane] + (pv - e[b, axis_lane]) * cfg[4]")
                        w("e[b, axis_lane] = ev")
                        w("p[b, axis_lane] = pv")
                        w("h[b, axis_lane] = F32(1.0) / cute.math.sqrt(cute.arch.fmax(ev, F32(1e-10)))")
                w("else:")
                with w.block():
                    w("b, axis_lane = index // n, index % n")
                    w("length = m")
                    w("for chunk in range((length + I32(31)) // I32(32)):")
                    with w.block():
                        w("j = chunk * I32(32) + lane")
                        w("if j < length:")
                        with w.block():
                            w("v = F32(x[b, j * n + axis_lane])")
                            w("acc += v * v")
                    w("for shift in cutlass.range_constexpr(5):")
                    with w.block():
                        w("acc += cute.arch.shuffle_sync_bfly(acc, 1 << shift)")
                    w("if lane == I32(0):")
                    with w.block():
                        w("pv = acc / F32(length)")
                        w("ev = e[b, axis_lane] + (pv - e[b, axis_lane]) * cfg[4]")
                        w("e[b, axis_lane] = ev")
                        w("p[b, axis_lane] = pv")
                        w("h[b, axis_lane] = F32(1.0) / cute.math.sqrt(cute.arch.fmax(ev, F32(1e-10)))")
            elif op == "ratio":
                w("lane, _, _ = cute.arch.thread_idx()")
                w("b, _, _ = cute.arch.block_idx()")
                w("lanes_n = cute.size(p, mode=[1])")
                w("pre, post = F32(0.0), F32(0.0)")
                w("for chunk in range((lanes_n + I32(31)) // I32(32)):")
                with w.block():
                    w("j = chunk * I32(32) + lane")
                    w("if j < lanes_n:")
                    with w.block():
                        w("pv = p[b, j] * F32(lane_length)")
                        w("hv = h[b, j]")
                        w("pre = pre + pv")
                        w("post = post + pv * (hv * hv)")
                w("for shift in cutlass.range_constexpr(5):")
                with w.block():
                    w("pre += cute.arch.shuffle_sync_bfly(pre, 1 << shift)")
                    w("post += cute.arch.shuffle_sync_bfly(post, 1 << shift)")
                w("if lane == I32(0):")
                with w.block():
                    w("r[b] = cute.math.sqrt(pre) / cute.arch.fmax(cute.math.sqrt(post), F32(1e-10))")
            elif op == "apply":
                w("tx, _, _ = cute.arch.thread_idx()")
                w("bx, _, _ = cute.arch.block_idx()")
                w("i = bx * I32(256) + tx")
                w("count = cute.size(x, mode=[0])")
                w("mn = m * n")
                w("if i < count * mn:")
                with w.block():
                    w("b = i // mn")
                    w("rem = i % mn")
                    w("row, col = rem // n, rem % n")
                    w("if physical_walk != I32(0):")
                    with w.block():
                        w("if desc[b, 2] != cutlass.Int64(0):")
                        with w.block():
                            w("row, col = rem % m, rem // m")
                    w("physical = desc[b, 0] + cutlass.Int64(row) * desc[b, 1] + cutlass.Int64(col)")
                    w("if desc[b, 2] != cutlass.Int64(0):")
                    with w.block():
                        w("physical = desc[b, 0] + cutlass.Int64(col) * desc[b, 1] + cutlass.Int64(row)")
                    w("state = desc[b, 3] + cutlass.Int64(row * n + col)")
                    w("axis_lane = row if m >= n else col")
                    w("scale = BF16(h[b, axis_lane] * r[b])")
                    w("update = F32(BF16(F32(x[b, row * n + col]) * F32(scale)))")
                    w("old = wmaster[physical]")
                    w("gate = F32(0.0)")
                    w("if s_state[state] * old >= F32(0.0):")
                    with w.block():
                        w("gate = F32(1.0)")
                    w("lr = cfg[I32(5) + b]")
                    w("new_v = old - old * gate * cfg[3] * lr - update * lr")
                    w("wmaster[physical] = new_v")
                    w("if highword != I32(0):")
                    with w.block():
                        w("wbits[physical] = cutlass.Uint16(new_v.bitcast(cutlass.Uint32) >> cutlass.Uint32(16))")
                    w("else:")
                    with w.block():
                        w("wbits[physical] = BF16(new_v).bitcast(cutlass.Uint16)")
        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w("I32 = cutlass.Int32")
            if op in ("gather_rails", "apply"):
                w("tot = cute.size(x, mode=[0]) * cute.size(x, mode=[1])")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[(tot + I32(255)) // I32(256), 1, 1], block=[256, 1, 1], stream=stream)")
            elif op == "mirror":
                w("tot = cute.size(a, mode=[0]) * cute.size(a, mode=[1])")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[(tot + I32(255)) // I32(256), 1, 1], block=[256, 1, 1], stream=stream)")
            elif op == "trace":
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[cute.size(a, mode=[0]), 1, 1], block=[32, 1, 1], stream=stream)")
            elif op == "normalize":
                w("tot = cute.size(t, mode=[0]) * cute.size(t, mode=[1])")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[(tot + I32(255)) // I32(256), 1, 1], block=[256, 1, 1], stream=stream)")
            elif op == "axpy":
                w("tot = cute.size(x, mode=[0]) * cute.size(x, mode=[1])")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[(tot + I32(255)) // I32(256), 1, 1], block=[256, 1, 1], stream=stream)")
            elif op == "lanes":
                w("tot = cute.size(e, mode=[0]) * cute.size(e, mode=[1])")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[tot, 1, 1], block=[32, 1, 1], stream=stream)")
            elif op == "ratio":
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[cute.size(p, mode=[0]), 1, 1], block=[32, 1, 1], stream=stream)")
        w("")
        w("return host")
    w("")
    w("")
ANVIL_BANK_SPEC = register(FamilySpec(
    decl=ANVIL_BANK_DECL,
    emit_fn=emit_anvil_bank,
    explain_flow_fn=lambda plan: f"ANVIL-II batched bank primitive ({plan['anvil.op']})",
    explain_launch_fn=lambda plan: f", {plan['threads']} threads per CTA",
    verify_shapes_fn=lambda prog, plan: ((2, 16), (3, 24)),
    example_ext_fn=_example_ext_anvil_bank,
    describe_fn=lambda prog, plan, site=None: f"ANVIL-II batched bank oracle ({plan['anvil.op']}): exact parity across transposed/non-transposed banks",
))
