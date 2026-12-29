# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Descriptor-indexed batched Dion3 bank family.

Nine precompiled, model-independent kernels (`accumulate`, `select`, `gather`, `energy`, `ratio`,
`candidate`, `latch`, `commit`, `fallback_copy`) with runtime shape/span descriptors and zero
per-shape JIT compilation."""

from __future__ import annotations

from .common import _args, _params
from .registry import FamilySpec, register
from ...lfam.select_bank import DION_BANK_DECL, _op_of

DION_MAX_SELECT_ROWS = 4096
def _example_ext_dion_bank(ir, plan):
    return '{"R": rows, "C": cols, "TG": 4096, "TM": 4096, "TW": 4096, "TV": 512, "CR": 4096, "RP": 256, "MR": 256, "MK": 64, "KC": 1024, "K2": 128, "DB4": 64, "D4": 4, "S1": 3, "RG": 4, "C2": 4, "C4": 4, "S2": 2, "F1": 1, "FN": 256, "SP": 2}'
def emit_dion_bank(w, ir, plan, tensors, scalars):
    op = plan["dion.op"]
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            w("F32 = cutlass.Float32")
            w("BF16 = cutlass.BFloat16")
            w("I32 = cutlass.Int32")
            if op == "accumulate":
                w("tid, _, _ = cute.arch.thread_idx()")
                w("tile, batch, _ = cute.arch.block_idx()")
                w("parts = cols // I32(64)")
                w("row = (tile // parts) * I32(32) + tid % I32(32)")
                w("chunk = tile % parts")
                w("total = F32(0.0)")
                w("for i in cutlass.range_constexpr(8):")
                with w.block():
                    w("col = chunk * I32(64) + tid // I32(32) + I32(i * 8)")
                    w("value = m[desc[batch, 2] + cutlass.Int64(col * rows + row)] + F32(g[desc[batch, 0] + cutlass.Int64(col) * desc[batch, 1] + cutlass.Int64(row)])")
                    w("a[batch, col * rows + row] = value")
                    w("total += cute.math.abs(value)")
                w("smem = cutlass.memory.SmemAllocator()")
                w("shared = smem.allocate_tensor(F32, cute.make_layout((256,)), byte_alignment=16)")
                w("shared[tid] = total")
                w("cute.arch.sync_threads()")
                w("if tid < I32(32):")
                with w.block():
                    w("result = F32(0.0)")
                    w("for i in cutlass.range_constexpr(8):")
                    with w.block():
                        w("result += shared[I32(i * 32) + tid]")
                    w("partial[batch, row * parts + chunk] = result")
            elif op == "select":
                w("tid, _, _ = cute.arch.thread_idx()")
                w("batch, _, _ = cute.arch.block_idx()")
                w("smem = cutlass.memory.SmemAllocator()")
                w(f"ordered = smem.allocate_tensor(F32, cute.make_layout(({DION_MAX_SELECT_ROWS},)), byte_alignment=16)")
                w(f"ids = smem.allocate_tensor(I32, cute.make_layout(({DION_MAX_SELECT_ROWS},)), byte_alignment=16)")
                w("steps = rows // I32(256)")
                w("for j in range(steps):")
                with w.block():
                    w("row = tid + j * I32(256)")
                    w("total = F32(0.0)")
                    w("for part in range(parts):")
                    with w.block():
                        w("total += partial[batch, row * parts + part]")
                    w("scores[batch, row] = total")
                    w("ordered[row] = total")
                    w("ids[row] = row")
                w("cute.arch.sync_threads()")
                w("if k != rows:")
                with w.block():
                    w("for level in range(I32(1), levels + I32(1)):")
                    with w.block():
                        w("gap = level - I32(1)")
                        w("while gap >= I32(0):")
                        with w.block():
                            w("for j in range(steps):")
                            with w.block():
                                w("left = tid + j * I32(256)")
                                w("right = left ^ (I32(1) << gap)")
                                w("if left < right:")
                                with w.block():
                                    w("ls, rs, li, ri = ordered[left], ordered[right], ids[left], ids[right]")
                                    w("before = (ls > rs) or ((ls == rs) and (li < ri))")
                                    w("descending = (left & (I32(1) << level)) == I32(0)")
                                    w("if (descending and not before) or (not descending and before):")
                                    with w.block():
                                        w("ordered[left], ordered[right] = rs, ls")
                                        w("ids[left], ids[right] = ri, li")
                            w("cute.arch.sync_threads()")
                            w("gap -= I32(1)")
                w("for j in range(steps):")
                with w.block():
                    w("position = tid + j * I32(256)")
                    w("selected = I32(-1)")
                    w("if position < k:")
                    with w.block():
                        w("indices[batch, position] = ids[position]")
                        w("selected = position")
                    w("rank[batch, ids[position]] = selected")
            elif op == "gather":
                w("tid, _, _ = cute.arch.thread_idx()")
                w("block, batch, _ = cute.arch.block_idx()")
                w("i = block * I32(256) + tid")
                w("if i < k * cols:")
                with w.block():
                    w("row, col = i // cols, i % cols")
                    w("x[batch, row * cols + col] = a[batch, col * rows + indices[batch, row]].to(BF16)")
            elif op == "energy":
                w("lane, _, _ = cute.arch.thread_idx()")
                w("row, batch, _ = cute.arch.block_idx()")
                w("squared = F32(0.0)")
                w("for part in range(cols // I32(32)):")
                with w.block():
                    w("value = F32(o[batch, row * cols + part * I32(32) + lane])")
                    w("squared += value * value")
                w("for shift in cutlass.range_constexpr(5):")
                with w.block():
                    w("squared += cute.arch.shuffle_sync_bfly(squared, 1 << shift)")
                w("ev = F32(0.95) * v[desc[batch, 3] + cutlass.Int64(indices[batch, row])] + F32(0.05) * (squared / F32(cols))")
                w("inv = F32(1.0) / (cute.math.sqrt(ev) + F32(1e-8))")
                w("post = F32(0.0)")
                w("for part in range(cols // I32(32)):")
                with w.block():
                    w("col = part * I32(32) + lane")
                    w("value = F32(o[batch, row * cols + col]) * inv")
                    w("u0[batch, row * cols + col] = value")
                    w("post += value * value")
                w("for shift in cutlass.range_constexpr(5):")
                with w.block():
                    w("post += cute.arch.shuffle_sync_bfly(post, 1 << shift)")
                w("if lane == I32(0):")
                with w.block():
                    w("vn[batch, row] = ev")
                    w("stats[batch, row * I32(2)] = squared")
                    w("stats[batch, row * I32(2) + I32(1)] = post")
            elif op == "ratio":
                w("lane, _, _ = cute.arch.thread_idx()")
                w("batch, _, _ = cute.arch.block_idx()")
                w("pre, post = F32(0.0), F32(0.0)")
                w("for part in range((k + I32(31)) // I32(32)):")
                with w.block():
                    w("row = part * I32(32) + lane")
                    w("if row < k:")
                    with w.block():
                        w("pre += stats[batch, row * I32(2)]")
                        w("post += stats[batch, row * I32(2) + I32(1)]")
                w("for shift in cutlass.range_constexpr(5):")
                with w.block():
                    w("pre += cute.arch.shuffle_sync_bfly(pre, 1 << shift)")
                    w("post += cute.arch.shuffle_sync_bfly(post, 1 << shift)")
                w("if lane == I32(0):")
                with w.block():
                    w("ratio[batch] = cute.math.sqrt(pre) / cute.arch.fmax(cute.math.sqrt(post), F32(1e-8))")
            elif op == "candidate":
                w("tid, _, _ = cute.arch.thread_idx()")
                w("block, batch, _ = cute.arch.block_idx()")
                w("i = block * I32(256) + tid")
                w("intended, realized, error, changed = F32(0.0), F32(0.0), F32(0.0), F32(0.0)")
                w("if i < rows * cols:")
                with w.block():
                    w("col, row = i // rows, i % rows")
                    w("position = rank[batch, row]")
                    w("eta = s[0] * multiplier")
                    w("update = F32(0.0)")
                    w("if position >= I32(0):")
                    with w.block():
                        w("update = (u0[batch, position * cols + col] * ratio[batch]) * (eta * factor)")
                        w("if direction_scale != F32(1.0):")
                        with w.block():
                            w("update = update * direction_scale")
                        w("a[batch, i] = F32(0.9) * a[batch, i]")
                    w("physical = desc[batch, 0] + cutlass.Int64(col) * desc[batch, 1] + cutlass.Int64(row)")
                    w("old = w[physical]")
                    w("value = (F32(1.0) - eta * F32(0.01)) * old - update")
                    w("vb = value.to(BF16)")
                    w("wn[batch, i] = value")
                    w("pn[batch, i] = vb")
                    w("intended = -eta * F32(0.01) * old - update")
                    w("realized = value - old")
                    w("error = realized - intended")
                    w("if p[physical].bitcast(cutlass.Uint16) != vb.bitcast(cutlass.Uint16):")
                    with w.block():
                        w("changed = F32(1.0)")
                w("smem = cutlass.memory.SmemAllocator()")
                w("shared = smem.allocate_tensor(F32, cute.make_layout((8, 4)), byte_alignment=16)")
                w("v0, v1, v2, v3 = intended * intended, realized * realized, error * error, changed")
                w("for shift in cutlass.range_constexpr(5):")
                with w.block():
                    w("v0 += cute.arch.shuffle_sync_bfly(v0, 1 << shift)")
                    w("v1 += cute.arch.shuffle_sync_bfly(v1, 1 << shift)")
                    w("v2 += cute.arch.shuffle_sync_bfly(v2, 1 << shift)")
                    w("v3 += cute.arch.shuffle_sync_bfly(v3, 1 << shift)")
                w("if tid % I32(32) == I32(0):")
                with w.block():
                    w("wi = tid // I32(32)")
                    w("shared[wi, 0], shared[wi, 1], shared[wi, 2], shared[wi, 3] = v0, v1, v2, v3")
                w("cute.arch.sync_threads()")
                w("if tid == I32(0):")
                with w.block():
                    w("for field in cutlass.range_constexpr(4):")
                    with w.block():
                        w("tot = F32(0.0)")
                        w("for warp in cutlass.range_constexpr(8):")
                        with w.block():
                            w("tot += shared[warp, field]")
                        w("delta[batch, block * I32(4) + I32(field)] = tot")
            elif op == "latch":
                w("tid, _, _ = cute.arch.thread_idx()")
                w("if tid == I32(0):")
                with w.block():
                    w("valid = cute.math.isfinite(fault[0])")
                    w("for region in range(regions):")
                    with w.block():
                        w("valid = valid and checks[region, 0] == I32(0) and checks[region, 1] == I32(0)")
                    w("if not valid:")
                    with w.block():
                        w("fault[0] = F32(float('nan'))")
            elif op == "commit":
                w("tid, _, _ = cute.arch.thread_idx()")
                w("block, batch, _ = cute.arch.block_idx()")
                w("i = block * I32(256) + tid")
                w("valid = cute.math.isfinite(fault[0])")
                w("for region in range(regions):")
                with w.block():
                    w("valid = valid and checks[region, 0] == I32(0) and checks[region, 1] == I32(0)")
                w("if valid:")
                with w.block():
                    w("if i < rows * cols:")
                    with w.block():
                        w("col, row = i // rows, i % rows")
                        w("offset = desc[batch, 0] + cutlass.Int64(col) * desc[batch, 1] + cutlass.Int64(row)")
                        w("w[offset] = wn[batch, i]")
                        w("p[offset] = pn[batch, i]")
                        w("m[desc[batch, 2] + cutlass.Int64(i)] = a[batch, i]")
                        w("position = rank[batch, row]")
                        w("if col == I32(0) and position >= I32(0):")
                        with w.block():
                            w("v[desc[batch, 3] + cutlass.Int64(row)] = vn[batch, position]")
                        w("if col == I32(0):")
                        with w.block():
                            w("if position >= I32(0):")
                            with w.block():
                                w("age[batch, row] = I32(0)")
                                w("count[batch, row] = count[batch, row] + I32(1)")
                            w("else:")
                            with w.block():
                                w("age[batch, row] = age[batch, row] + I32(1)")
            elif op == "fallback_copy":
                w("tid, _, _ = cute.arch.thread_idx()")
                w("block, _, _ = cute.arch.block_idx()")
                w("i = block * I32(256) + tid")
                w("valid = cute.math.isfinite(fault[0])")
                w("if commit != I32(0):")
                with w.block():
                    w("for region in range(regions):")
                    with w.block():
                        w("valid = valid and checks[region, 0] == I32(0) and checks[region, 1] == I32(0)")
                w("if valid and i < total_n:")
                with w.block():
                    w("start = I32(0)")
                    w("for part in range(num_spans):")
                    with w.block():
                        w("lo = spans[part, 0]")
                        w("hi = spans[part, 1]")
                        w("span_len = hi - lo")
                        w("if start <= i and i < start + span_len:")
                        with w.block():
                            w("physical = lo + (i - start)")
                            w("if commit != I32(0):")
                            with w.block():
                                w("w[physical] = fw[i]")
                                w("p[physical] = fp[i]")
                                w("m[physical] = fm[i]")
                                w("v[physical] = fv[i]")
                            w("else:")
                            with w.block():
                                w("fw[i] = w[physical]")
                                w("fm[i] = m[physical]")
                                w("fv[i] = v[physical]")
                        w("start += span_len")
        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w("I32 = cutlass.Int32")
            if op == "accumulate":
                w("nb = cute.size(desc, mode=[0])")
                w("parts = cols // I32(64)")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[(rows // I32(32)) * parts, nb, 1], block=[256, 1, 1], stream=stream)")
            elif op == "select":
                w("nb = cute.size(partial, mode=[0])")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[nb, 1, 1], block=[256, 1, 1], stream=stream)")
            elif op == "gather":
                w("nb = cute.size(a, mode=[0])")
                w("blocks = (k * cols + I32(255)) // I32(256)")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[blocks, nb, 1], block=[256, 1, 1], stream=stream)")
            elif op == "energy":
                w("nb = cute.size(o, mode=[0])")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[k, nb, 1], block=[32, 1, 1], stream=stream)")
            elif op == "ratio":
                w("nb = cute.size(stats, mode=[0])")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[nb, 1, 1], block=[32, 1, 1], stream=stream)")
            elif op in ("candidate", "commit"):
                w("nb = cute.size(desc, mode=[0])")
                w("blocks = (rows * cols + I32(255)) // I32(256)")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[blocks, nb, 1], block=[256, 1, 1], stream=stream)")
            elif op == "latch":
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[1, 1, 1], block=[32, 1, 1], stream=stream)")
            elif op == "fallback_copy":
                w("blocks = (total_n + I32(255)) // I32(256)")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[blocks, 1, 1], block=[256, 1, 1], stream=stream)")
        w("")
        w("return host")
    w("")
    w("")
DION_BANK_SPEC = register(FamilySpec(
    decl=DION_BANK_DECL,
    emit_fn=emit_dion_bank,
    explain_flow_fn=lambda plan: f"Dion3 batched bank primitive ({plan['dion.op']})",
    explain_launch_fn=lambda plan: f", {plan['threads']} threads per CTA",
    verify_shapes_fn=lambda prog, plan: ((2, 256), (2, 512)),
    example_ext_fn=_example_ext_dion_bank,
    describe_fn=lambda prog, plan, site=None: f"Dion3 batched bank oracle ({plan['dion.op']}): exact parity across selection, energy, candidate, latch, commit, fallback",
))
