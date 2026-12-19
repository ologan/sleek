# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Descriptor-indexed batched Muon-H arena family.

Precompiles once per op mode (dynamic shapes + runtime scalars, zero per-shape JIT) with
vectorized global memory access, hoisted CTA-invariant scaling factors, and deterministic
warp-tree reductions."""

from __future__ import annotations

from .common import _args, _params
from .registry import FamilySpec, register
from ...lfam.muon_arena import MUON_ARENA_DECL, _op_of

NEURON_EPS = 1e-8
PARTIAL_ELEM_OPS = ("elem_ema_partial", "elem_tentative_partial", "elem_tentative_norm")


def _example_ext_muon_arena(ir, plan):
    return '{"R": rows, "C": cols, "T": 1024, "N": 256, "P": 4, "D4": 4, "K3": 3, "NR": 4, "RB": 2, "LB": 32, "L": 32}'


def _emit_vload(w, dst, ptr_expr, ct, n_elems, align):
    w(f"{dst} = cute.make_rmem_tensor(({n_elems},), {ct})")
    w(f"_{dst}_p = cute.make_ptr({ct}, ({ptr_expr}).toint(), cutlass.AddressSpace.gmem, assumed_align={align})")
    w(f"cute.autovec_copy(cute.make_tensor(_{dst}_p, cute.make_layout(({n_elems},), stride=(1,))), {dst})")


def _emit_vstore(w, src, ptr_expr, ct, n_elems, align):
    w(f"_{src}_p = cute.make_ptr({ct}, ({ptr_expr}).toint(), cutlass.AddressSpace.gmem, assumed_align={align})")
    w(f"cute.autovec_copy({src}, cute.make_tensor(_{src}_p, cute.make_layout(({n_elems},), stride=(1,))))")


def _emit_warp_bfly_store_partial(w, chunk_expr, guard=None):
    w("for shift in cutlass.range_constexpr(5):")
    with w.block():
        w("total += cute.arch.shuffle_sync_bfly(total, 1 << shift)")
    cond = f"lane == I32(0) and {guard}" if guard else "lane == I32(0)"
    w(f"if {cond}:")
    with w.block():
        w(f"partial[batch, {chunk_expr}] = total")


def _emit_cta_8warp_sqrt(w, out_expr):
    w("for shift in cutlass.range_constexpr(5):")
    with w.block():
        w("total += cute.arch.shuffle_sync_bfly(total, 1 << shift)")
    w("if lane == I32(0):")
    with w.block():
        w("s_warp[warp] = total")
    w("cute.arch.sync_threads()")
    w("if tid == I32(0):")
    with w.block():
        w("s01 = s_warp[0] + s_warp[1]")
        w("s23 = s_warp[2] + s_warp[3]")
        w("s45 = s_warp[4] + s_warp[5]")
        w("s67 = s_warp[6] + s_warp[7]")
        w(f"{out_expr} = cute.math.sqrt((s01 + s23) + (s45 + s67))")


def _emit_ema_vec4_body(w, contiguous):
    w("for t in cutlass.range_constexpr(2):")
    with w.block():
        w("k = chunk * I32(256) + I32(t * 128) + lane * I32(4)")
        w("if k < n:")
        with w.block():
            if contiguous:
                w("a4 = offset + cutlass.Int64(k)")
            else:
                w("i = k // cols_p")
                w("j = k - i * cols_p")
                w("a4 = offset + cutlass.Int64(i) * stride + cutlass.Int64(j)")
            _emit_vload(w, "rg", "g.iterator + a4", "BF16", 4, 8)
            _emit_vload(w, "rm", "m.iterator + a4", "F32", 4, 16)
            w("ro_m = cute.make_rmem_tensor((4,), F32)")
            w("if nesterov != I32(0):")
            with w.block():
                w("for e in cutlass.range_constexpr(4):")
                with w.block():
                    w("gv = rg[e].to(F32)")
                    w("value = beta * rm[e] + omb * gv")
                    w("ro_m[e] = value")
                    w("nv = beta * value + omb * gv")
                    w("total += nv * nv")
            w("else:")
            with w.block():
                w("for e in cutlass.range_constexpr(4):")
                with w.block():
                    w("value = beta * rm[e] + omb * rg[e].to(F32)")
                    w("ro_m[e] = value")
                    w("total += value * value")
            _emit_vstore(w, "ro_m", "m.iterator + a4", "F32", 4, 16)


def _emit_tentative_vec4_body(w, op, transposed, contiguous):
    w("for t in cutlass.range_constexpr(2):")
    with w.block():
        w("k = chunk * I32(256) + I32(t * 128) + lane * I32(4)")
        w("if k < n:")
        with w.block():
            if transposed:
                w("i = k // small")
                w("j = k - i * small")
                w("a4 = offset + cutlass.Int64(i) * stride + cutlass.Int64(j)")
            else:
                if contiguous:
                    w("a4 = offset + cutlass.Int64(k)")
                else:
                    w("i = k // large")
                    w("j = k - i * large")
                    w("a4 = offset + cutlass.Int64(i) * stride + cutlass.Int64(j)")
                _emit_vload(w, "rx", "x_base + cutlass.Int64(k)", "BF16", 4, 8)
            _emit_vload(w, "rw", "w.iterator + a4", "F32", 4, 16)
            if op == "elem_tentative_partial":
                w("ro_t = cute.make_rmem_tensor((4,), F32)")
            w("for e in cutlass.range_constexpr(4):")
            with w.block():
                if transposed:
                    w("xv = x[batch, (j + I32(e)) * large + i].to(F32)")
                else:
                    w("xv = rx[e].to(F32)")
                w("value = rw[e] - step_coeff * xv")
                if op == "elem_tentative_partial":
                    w("ro_t[e] = value")
                w("total += value * value")
            if op == "elem_tentative_partial":
                _emit_vstore(w, "ro_t", "temp_base + cutlass.Int64(k)", "F32", 4, 16)


def _emit_tiled_nontransposed(w, is_pub, aligned, contiguous):
    w("for q in cutlass.range_constexpr(4):")
    with w.block():
        w("chunk = block * I32(32) + warp * I32(4) + I32(q)")
        if not is_pub:
            w("total = F32(0.0)")
        w("for t in cutlass.range_constexpr(2):")
        with w.block():
            w("k = chunk * I32(256) + I32(t * 128) + lane * I32(4)")
            if contiguous:
                w("a4 = offset + cutlass.Int64(k)")
            else:
                w("i = k // large")
                w("j = k - i * large")
                w("a4 = offset + cutlass.Int64(i) * stride + cutlass.Int64(j)")
            if aligned:
                _emit_vload(w, "rx4", "x_base + cutlass.Int64(k)", "BF16", 4, 8)
                _emit_vload(w, "rw4", "w.iterator + a4", "F32", 4, 16)
                if is_pub:
                    w("ro_w = cute.make_rmem_tensor((4,), F32)")
                    w("ro_p = cute.make_rmem_tensor((4,), BF16)")
                    w("for e in cutlass.range_constexpr(4):")
                    with w.block():
                        w("val = (rw4[e] - step_coeff * rx4[e].to(F32)) * pub_coeff")
                        w("ro_w[e] = val")
                        w("ro_p[e] = val.to(BF16)")
                    _emit_vstore(w, "ro_w", "w.iterator + a4", "F32", 4, 16)
                    _emit_vstore(w, "ro_p", "p.iterator + a4", "BF16", 4, 8)
                else:
                    w("for e in cutlass.range_constexpr(4):")
                    with w.block():
                        w("val = rw4[e] - step_coeff * rx4[e].to(F32)")
                        w("total += val * val")
            else:
                w("for e in cutlass.range_constexpr(4):")
                with w.block():
                    w("addr = a4 + cutlass.Int64(e)")
                    w("val = w[addr] - step_coeff * x[batch, k + I32(e)].to(F32)")
                    if is_pub:
                        w("val = val * pub_coeff")
                        w("w[addr] = val")
                        w("p[addr] = val.to(BF16)")
                    else:
                        w("total += val * val")
        if not is_pub:
            _emit_warp_bfly_store_partial(w, "chunk")


def emit_muon_arena(w, ir, plan, tensors, scalars):
    op = plan["muon.op"]
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            w("F32 = cutlass.Float32")
            w("BF16 = cutlass.BFloat16")
            w("I32 = cutlass.Int32")
            if op == "elem_ema_partial":
                w("tid, _, _ = cute.arch.thread_idx()")
                w("block, batch, _ = cute.arch.block_idx()")
                w("n = small * large")
                w("chunk = block * I32(8) + tid // I32(32)")
                w("lane = tid % I32(32)")
                w("offset, stride = desc[batch, 0], desc[batch, 1]")
                w("transposed = desc[batch, 3] != cutlass.Int64(0)")
                w("cols_p = small if transposed else large")
                w("total = F32(0.0)")
                w("vec4_ok = ((cols_p & I32(3)) == I32(0)) and ((stride & cutlass.Int64(3)) == cutlass.Int64(0)) and (((g.iterator + offset).toint() & cutlass.Int64(7)) == cutlass.Int64(0)) and (((m.iterator + offset).toint() & cutlass.Int64(15)) == cutlass.Int64(0))")
                w("if vec4_ok:")
                with w.block():
                    w("if stride == cutlass.Int64(cols_p):")
                    with w.block():
                        _emit_ema_vec4_body(w, contiguous=True)
                    w("else:")
                    with w.block():
                        _emit_ema_vec4_body(w, contiguous=False)
                w("else:")
                with w.block():
                    w("for t in cutlass.range_constexpr(8):")
                    with w.block():
                        w("k = chunk * I32(256) + lane + I32(t * 32)")
                        w("if k < n:")
                        with w.block():
                            w("i = k // cols_p")
                            w("j = k - i * cols_p")
                            w("addr = offset + cutlass.Int64(i) * stride + cutlass.Int64(j)")
                            w("gv = g[addr].to(F32)")
                            w("value = beta * m[addr] + omb * gv")
                            w("m[addr] = value")
                            w("if nesterov != I32(0):")
                            with w.block():
                                w("value = beta * value + omb * gv")
                            w("total += value * value")
                _emit_warp_bfly_store_partial(w, "chunk", guard="chunk < (n + I32(255)) // I32(256)")
            elif op in ("elem_tentative_partial", "elem_tentative_norm"):
                w("tid, _, _ = cute.arch.thread_idx()")
                w("block, batch, _ = cute.arch.block_idx()")
                w("n = small * large")
                w("chunk = block * I32(8) + tid // I32(32)")
                w("lane = tid % I32(32)")
                w("offset, stride, ri = desc[batch, 0], desc[batch, 1], desc[batch, 2]")
                w("transposed = desc[batch, 3] != cutlass.Int64(0)")
                w("denom = cute.arch.fmax(norms[batch, 1] * spectral, F32(1e-12))")
                w("step_coeff = (multiplier * scalars[0] * radii[ri] * spectral) / denom")
                w("x_base = x.iterator + cutlass.Int64(batch) * cutlass.Int64(x.stride[0])")
                if op == "elem_tentative_partial":
                    w("temp_base = temp.iterator + cutlass.Int64(batch) * cutlass.Int64(temp.stride[0])")
                w("total = F32(0.0)")
                w("w_al = (((w.iterator + offset).toint() & cutlass.Int64(15)) == cutlass.Int64(0)) and ((stride & cutlass.Int64(3)) == cutlass.Int64(0))")
                if op == "elem_tentative_partial":
                    w("t_al = (temp_base.toint() & cutlass.Int64(15)) == cutlass.Int64(0)")
                    w("wt_al = w_al and t_al")
                else:
                    w("wt_al = w_al")
                w("if transposed:")
                with w.block():
                    w("if wt_al and ((small & I32(3)) == I32(0)):")
                    with w.block():
                        _emit_tentative_vec4_body(w, op, transposed=True, contiguous=False)
                    w("else:")
                    with w.block():
                        w("for t in cutlass.range_constexpr(8):")
                        with w.block():
                            w("k = chunk * I32(256) + lane + I32(t * 32)")
                            w("if k < n:")
                            with w.block():
                                w("i = k // small")
                                w("j = k - i * small")
                                w("addr = offset + cutlass.Int64(i) * stride + cutlass.Int64(j)")
                                w("value = w[addr] - step_coeff * x[batch, j * large + i].to(F32)")
                                if op == "elem_tentative_partial":
                                    w("temp[batch, k] = value")
                                w("total += value * value")
                w("else:")
                with w.block():
                    w("if wt_al and ((large & I32(3)) == I32(0)) and ((x_base.toint() & cutlass.Int64(7)) == cutlass.Int64(0)):")
                    with w.block():
                        w("if stride == cutlass.Int64(large):")
                        with w.block():
                            _emit_tentative_vec4_body(w, op, transposed=False, contiguous=True)
                        w("else:")
                        with w.block():
                            _emit_tentative_vec4_body(w, op, transposed=False, contiguous=False)
                    w("else:")
                    with w.block():
                        w("for t in cutlass.range_constexpr(8):")
                        with w.block():
                            w("k = chunk * I32(256) + lane + I32(t * 32)")
                            w("if k < n:")
                            with w.block():
                                w("i = k // large")
                                w("j = k - i * large")
                                w("addr = offset + cutlass.Int64(i) * stride + cutlass.Int64(j)")
                                w("value = w[addr] - step_coeff * x[batch, k].to(F32)")
                                if op == "elem_tentative_partial":
                                    w("temp[batch, k] = value")
                                w("total += value * value")
                _emit_warp_bfly_store_partial(w, "chunk", guard="chunk < (n + I32(255)) // I32(256)")
            elif op in ("elem_publish", "elem_publish_recompute"):
                w("lane, _, _ = cute.arch.thread_idx()")
                w("block, batch, _ = cute.arch.block_idx()")
                w("n = small * large")
                w("k = block * I32(256) + lane")
                w("if k < n:")
                with w.block():
                    w("offset, stride, ri = desc[batch, 0], desc[batch, 1], desc[batch, 2]")
                    w("transposed = desc[batch, 3] != cutlass.Int64(0)")
                    w("rad = radii[ri]")
                    w("pub_coeff = rad / cute.arch.fmax(norms[batch, 2], F32(1e-12))")
                    if op == "elem_publish_recompute":
                        w("denom = cute.arch.fmax(norms[batch, 1] * spectral, F32(1e-12))")
                        w("step_coeff = (multiplier * scalars[0] * rad * spectral) / denom")
                    w("addr = offset")
                    w("value = F32(0.0)")
                    w("if transposed:")
                    with w.block():
                        w("i = k // small")
                        w("j = k - i * small")
                        w("addr = offset + cutlass.Int64(i) * stride + cutlass.Int64(j)")
                        if op == "elem_publish_recompute":
                            w("value = (w[addr] - step_coeff * x[batch, j * large + i].to(F32)) * pub_coeff")
                        else:
                            w("value = temp[batch, k] * pub_coeff")
                    w("else:")
                    with w.block():
                        w("i = k // large")
                        w("j = k - i * large")
                        w("addr = offset + cutlass.Int64(i) * stride + cutlass.Int64(j)")
                        if op == "elem_publish_recompute":
                            w("value = (w[addr] - step_coeff * x[batch, k].to(F32)) * pub_coeff")
                        else:
                            w("value = temp[batch, k] * pub_coeff")
                    w("w[addr] = value")
                    w("p[addr] = value.to(BF16)")
            elif op == "norm_first":
                w("lane, _, _ = cute.arch.thread_idx()")
                w("block, batch, _ = cute.arch.block_idx()")
                w("n = cute.size(x, mode=[1])")
                w("npart = (n + I32(255)) // I32(256)")
                w("chunk = block * I32(8) + lane // I32(32)")
                w("lane = lane % I32(32)")
                w("total = F32(0.0)")
                w("for i in cutlass.range_constexpr(8):")
                with w.block():
                    w("k = chunk * I32(256) + lane + I32(i * 32)")
                    w("if k < n:")
                    with w.block():
                        w("value = x[batch, k].to(F32)")
                        w("total += value * value")
                _emit_warp_bfly_store_partial(w, "chunk", guard="chunk < npart")
            elif op == "norm_last":
                w("tid, _, _ = cute.arch.thread_idx()")
                w("batch, _, _ = cute.arch.block_idx()")
                w("warp, lane = tid // I32(32), tid % I32(32)")
                w("npart = cute.size(partial, mode=[1])")
                w("smem = cutlass.memory.SmemAllocator()")
                w("s_warp = smem.allocate_tensor(F32, cute.make_layout((8,), stride=(1,)), byte_alignment=16)")
                w("row_ptr = partial.iterator + cutlass.Int64(batch) * cutlass.Int64(partial.stride[0])")
                w("total = F32(0.0)")
                w("if (row_ptr.toint() & cutlass.Int64(15)) == cutlass.Int64(0):")
                with w.block():
                    w("nvec = npart // I32(4)")
                    w("iv = tid")
                    w("while iv < nvec:")
                    with w.block():
                        _emit_vload(w, "rv", "row_ptr + cutlass.Int64(iv * I32(4))", "F32", 4, 16)
                        w("total += (rv[0] + rv[1]) + (rv[2] + rv[3])")
                        w("iv += I32(256)")
                    w("kt = nvec * I32(4) + tid")
                    w("if kt < npart:")
                    with w.block():
                        w("total += partial[batch, kt]")
                w("else:")
                with w.block():
                    w("k = tid")
                    w("while k < npart:")
                    with w.block():
                        w("total += partial[batch, k]")
                        w("k += I32(256)")
                _emit_cta_8warp_sqrt(w, "norms[batch, index]")
            elif op in ("tiled_tentative_norm", "tiled_publish_recompute"):
                is_pub = op == "tiled_publish_recompute"
                w("tid, _, _ = cute.arch.thread_idx()")
                w("block, batch, _ = cute.arch.block_idx()")
                w("warp, lane = tid // I32(32), tid % I32(32)")
                w("offset, stride, ri = desc[batch, 0], desc[batch, 1], desc[batch, 2]")
                w("transposed = desc[batch, 3] != cutlass.Int64(0)")
                w("tiles_j = small // I32(256)")
                w("smem = cutlass.memory.SmemAllocator()")
                w("tile = smem.allocate_tensor(BF16, cute.make_layout((32, 64, 4), stride=(256, 4, 1)), byte_alignment=16)")
                w("denom = cute.arch.fmax(norms[batch, 1] * spectral, F32(1e-12))")
                w("rad = radii[ri]")
                w("step_coeff = (multiplier * scalars[0] * rad * spectral) / denom")
                if is_pub:
                    w("pub_coeff = rad / cute.arch.fmax(norms[batch, 2], F32(1e-12))")
                w("x_base = x.iterator + cutlass.Int64(batch) * cutlass.Int64(x.stride[0])")
                w("w_al = (((w.iterator + offset).toint() & cutlass.Int64(15)) == cutlass.Int64(0)) and ((stride & cutlass.Int64(3)) == cutlass.Int64(0))")
                if is_pub:
                    w("wp_al = w_al and (((p.iterator + offset).toint() & cutlass.Int64(7)) == cutlass.Int64(0))")
                else:
                    w("wp_al = w_al")
                w("if transposed:")
                with w.block():
                    w("i0 = (block // tiles_j) * I32(32)")
                    w("j0 = (block % tiles_j) * I32(256)")
                    w("row_g = tid // I32(4)")
                    w("col_g = tid % I32(4)")
                    w("col_v = col_g * I32(8)")
                    w("sw_w = col_g * I32(2)")
                    w("if (x_base.toint() & cutlass.Int64(15)) == cutlass.Int64(0):")
                    with w.block():
                        w("for r in cutlass.range_constexpr(4):")
                        with w.block():
                            w("jl = row_g + I32(r * 64)")
                            w("jb = (jl // I32(4)) ^ sw_w")
                            w("je = jl % I32(4)")
                            w("x_off = cutlass.Int64((j0 + jl) * large + i0 + col_v)")
                            _emit_vload(w, "rx8", "x_base + x_off", "BF16", 8, 16)
                            w("for c in cutlass.range_constexpr(8):")
                            with w.block():
                                w("tile[col_v + I32(c), jb, je] = rx8[c]")
                    w("else:")
                    with w.block():
                        w("for r in cutlass.range_constexpr(4):")
                        with w.block():
                            w("jl = row_g + I32(r * 64)")
                            w("jb = (jl // I32(4)) ^ sw_w")
                            w("je = jl % I32(4)")
                            w("x_idx = (j0 + jl) * large + i0 + col_v")
                            w("for c in cutlass.range_constexpr(8):")
                            with w.block():
                                w("tile[col_v + I32(c), jb, je] = x[batch, x_idx + I32(c)]")
                    w("cute.arch.sync_threads()")
                    w("if wp_al:")
                    with w.block():
                        w("for q in cutlass.range_constexpr(4):")
                        with w.block():
                            w("il = warp * I32(4) + I32(q)")
                            w("row_addr = offset + cutlass.Int64(i0 + il) * stride + cutlass.Int64(j0)")
                            w("sw_r = (il // I32(8)) * I32(2)")
                            if not is_pub:
                                w("total = F32(0.0)")
                            w("for t in cutlass.range_constexpr(2):")
                            with w.block():
                                w("g_idx = I32(t * 32) + lane")
                                w("a4 = row_addr + cutlass.Int64(g_idx * I32(4))")
                                w("rx4 = cute.make_rmem_tensor((4,), BF16)")
                                w("cute.autovec_copy(tile[il, g_idx ^ sw_r, None], rx4)")
                                _emit_vload(w, "rw4", "w.iterator + a4", "F32", 4, 16)
                                if is_pub:
                                    w("ro_w = cute.make_rmem_tensor((4,), F32)")
                                    w("ro_p = cute.make_rmem_tensor((4,), BF16)")
                                    w("for e in cutlass.range_constexpr(4):")
                                    with w.block():
                                        w("val = (rw4[e] - step_coeff * rx4[e].to(F32)) * pub_coeff")
                                        w("ro_w[e] = val")
                                        w("ro_p[e] = val.to(BF16)")
                                    _emit_vstore(w, "ro_w", "w.iterator + a4", "F32", 4, 16)
                                    _emit_vstore(w, "ro_p", "p.iterator + a4", "BF16", 4, 8)
                                else:
                                    w("for e in cutlass.range_constexpr(4):")
                                    with w.block():
                                        w("val = rw4[e] - step_coeff * rx4[e].to(F32)")
                                        w("total += val * val")
                            if not is_pub:
                                _emit_warp_bfly_store_partial(w, "((i0 + il) * small + j0) // I32(256)")
                    w("else:")
                    with w.block():
                        w("for q in cutlass.range_constexpr(4):")
                        with w.block():
                            w("il = warp * I32(4) + I32(q)")
                            w("row_addr = offset + cutlass.Int64(i0 + il) * stride + cutlass.Int64(j0)")
                            w("sw_r = (il // I32(8)) * I32(2)")
                            if not is_pub:
                                w("total = F32(0.0)")
                            w("for t in cutlass.range_constexpr(2):")
                            with w.block():
                                w("g_idx = I32(t * 32) + lane")
                                w("a4 = row_addr + cutlass.Int64(g_idx * I32(4))")
                                w("rx4 = cute.make_rmem_tensor((4,), BF16)")
                                w("cute.autovec_copy(tile[il, g_idx ^ sw_r, None], rx4)")
                                w("for e in cutlass.range_constexpr(4):")
                                with w.block():
                                    w("addr = a4 + cutlass.Int64(e)")
                                    w("val = w[addr] - step_coeff * rx4[e].to(F32)")
                                    if is_pub:
                                        w("val = val * pub_coeff")
                                        w("w[addr] = val")
                                        w("p[addr] = val.to(BF16)")
                                    else:
                                        w("total += val * val")
                            if not is_pub:
                                _emit_warp_bfly_store_partial(w, "((i0 + il) * small + j0) // I32(256)")
                w("else:")
                with w.block():
                    w("if wp_al and ((x_base.toint() & cutlass.Int64(7)) == cutlass.Int64(0)):")
                    with w.block():
                        w("if stride == cutlass.Int64(large):")
                        with w.block():
                            _emit_tiled_nontransposed(w, is_pub, aligned=True, contiguous=True)
                        w("else:")
                        with w.block():
                            _emit_tiled_nontransposed(w, is_pub, aligned=True, contiguous=False)
                    w("else:")
                    with w.block():
                        _emit_tiled_nontransposed(w, is_pub, aligned=False, contiguous=False)
            elif op == "pack":
                w("tid, _, _ = cute.arch.thread_idx()")
                w("tile_id, batch, _ = cute.arch.block_idx()")
                w("tiles_small = (small + I32(31)) // I32(32)")
                w("row_tile, col_tile = tile_id % tiles_small, tile_id // tiles_small")
                w("r0, c0 = row_tile * I32(32), col_tile * I32(32)")
                w("offset, stride = desc[batch, 0], desc[batch, 1]")
                w("transposed = desc[batch, 3] != cutlass.Int64(0)")
                w("inv_denom = F32(1.0) / cute.arch.fmax(norms[batch, 0], F32(1e-7))")
                w("smem = cutlass.memory.SmemAllocator()")
                w("shared = smem.allocate_tensor(F32, cute.make_layout((32, 32), stride=(33, 1)), byte_alignment=16)")
                w("x_base = x.iterator + cutlass.Int64(batch) * cutlass.Int64(x.stride[0])")
                w("full_tile = (r0 + I32(32) <= small) and (c0 + I32(32) <= large)")
                w("vec_al = full_tile and ((stride & cutlass.Int64(3)) == cutlass.Int64(0)) and ((large & I32(3)) == I32(0)) and (((m.iterator + offset).toint() & cutlass.Int64(15)) == cutlass.Int64(0)) and (((g.iterator + offset).toint() & cutlass.Int64(7)) == cutlass.Int64(0)) and ((x_base.toint() & cutlass.Int64(7)) == cutlass.Int64(0))")
                w("if transposed:")
                with w.block():
                    w("if vec_al:")
                    with w.block():
                        w("vr = tid // I32(8)")
                        w("vc = (tid % I32(8)) * I32(4)")
                        w("pi = c0 + vr")
                        w("pj = r0 + vc")
                        w("a4 = offset + cutlass.Int64(pi) * stride + cutlass.Int64(pj)")
                        _emit_vload(w, "rm4", "m.iterator + a4", "F32", 4, 16)
                        w("inv_s = inv_denom")
                        w("if use_neuron != I32(0):")
                        with w.block():
                            w(f"inv_s = inv_denom / (neuron[batch, pi] + F32({NEURON_EPS}))")
                        w("if nesterov != I32(0):")
                        with w.block():
                            _emit_vload(w, "rg4", "g.iterator + a4", "BF16", 4, 8)
                            w("for e in cutlass.range_constexpr(4):")
                            with w.block():
                                w("shared[vr, vc + I32(e)] = (beta * rm4[e] + omb * rg4[e].to(F32)) * inv_s")
                        w("else:")
                        with w.block():
                            w("for e in cutlass.range_constexpr(4):")
                            with w.block():
                                w("shared[vr, vc + I32(e)] = rm4[e] * inv_s")
                        w("cute.arch.sync_threads()")
                        w("rx4 = cute.make_rmem_tensor((4,), BF16)")
                        w("for e in cutlass.range_constexpr(4):")
                        with w.block():
                            w("rx4[e] = shared[vc + I32(e), vr].to(BF16)")
                        w("x_off = cutlass.Int64((r0 + vr) * large + c0 + vc)")
                        _emit_vstore(w, "rx4", "x_base + x_off", "BF16", 4, 8)
                    w("else:")
                    with w.block():
                        w("for i in cutlass.range_constexpr(4):")
                        with w.block():
                            w("lr, lc = tid // I32(32) + I32(i * 8), tid % I32(32)")
                            w("pi, pj = c0 + lr, r0 + lc")
                            w("value = F32(0.0)")
                            w("if pi < large and pj < small:")
                            with w.block():
                                w("addr = offset + cutlass.Int64(pi) * stride + cutlass.Int64(pj)")
                                w("value = m[addr]")
                                w("if nesterov != I32(0):")
                                with w.block():
                                    w("value = beta * value + omb * g[addr].to(F32)")
                                w("if use_neuron != I32(0):")
                                with w.block():
                                    w(f"value = value * (inv_denom / (neuron[batch, pi] + F32({NEURON_EPS})))")
                                w("else:")
                                with w.block():
                                    w("value = value * inv_denom")
                            w("shared[lr, lc] = value")
                        w("cute.arch.sync_threads()")
                        w("for i in cutlass.range_constexpr(4):")
                        with w.block():
                            w("lr, lc = tid // I32(32) + I32(i * 8), tid % I32(32)")
                            w("r, c = r0 + lr, c0 + lc")
                            w("if r < small and c < large:")
                            with w.block():
                                w("x[batch, r * large + c] = shared[lc, lr].to(BF16)")
                w("else:")
                with w.block():
                    w("lc = tid % I32(32)")
                    w("lr0 = tid // I32(32)")
                    w("c = c0 + lc")
                    w("inv_c = inv_denom")
                    w("if c < large and use_neuron != I32(0):")
                    with w.block():
                        w(f"inv_c = inv_denom / (neuron[batch, c] + F32({NEURON_EPS}))")
                    w("if full_tile:")
                    with w.block():
                        w("base_m = offset + cutlass.Int64(r0 + lr0) * stride + cutlass.Int64(c)")
                        w("step_m = cutlass.Int64(8) * stride")
                        w("base_x = (r0 + lr0) * large + c")
                        w("step_x = I32(8) * large")
                        w("if nesterov != I32(0):")
                        with w.block():
                            w("for i in cutlass.range_constexpr(4):")
                            with w.block():
                                w("addr = base_m + cutlass.Int64(i) * step_m")
                                w("val = (beta * m[addr] + omb * g[addr].to(F32)) * inv_c")
                                w("x[batch, base_x + I32(i) * step_x] = val.to(BF16)")
                        w("else:")
                        with w.block():
                            w("for i in cutlass.range_constexpr(4):")
                            with w.block():
                                w("addr = base_m + cutlass.Int64(i) * step_m")
                                w("x[batch, base_x + I32(i) * step_x] = (m[addr] * inv_c).to(BF16)")
                    w("else:")
                    with w.block():
                        w("for i in cutlass.range_constexpr(4):")
                        with w.block():
                            w("r = r0 + lr0 + I32(i * 8)")
                            w("if r < small and c < large:")
                            with w.block():
                                w("addr = offset + cutlass.Int64(r) * stride + cutlass.Int64(c)")
                                w("value = m[addr]")
                                w("if nesterov != I32(0):")
                                with w.block():
                                    w("value = beta * value + omb * g[addr].to(F32)")
                                w("x[batch, r * large + c] = (value * inv_c).to(BF16)")
            elif op == "neuron_norm_first":
                w("tid, _, _ = cute.arch.thread_idx()")
                w("tile_id, batch, _ = cute.arch.block_idx()")
                w("warp, lane = tid // I32(32), tid % I32(32)")
                w("offset, stride = desc[batch, 0], desc[batch, 1]")
                w("transposed = desc[batch, 3] != cutlass.Int64(0)")
                w("smem = cutlass.memory.SmemAllocator()")
                w("shared = smem.allocate_tensor(F32, cute.make_layout((8, 32), stride=(33, 1)), byte_alignment=16)")
                w("if transposed:")
                with w.block():
                    w("for q in cutlass.range_constexpr(4):")
                    with w.block():
                        w("col = tile_id * I32(32) + warp * I32(4) + I32(q)")
                        w("total = F32(0.0)")
                        w("if col < large:")
                        with w.block():
                            w("k = lane")
                            w("while k < small:")
                            with w.block():
                                w("addr = offset + cutlass.Int64(col) * stride + cutlass.Int64(k)")
                                w("value = m[addr]")
                                w("if nesterov != I32(0):")
                                with w.block():
                                    w("value = beta * value + omb * g[addr].to(F32)")
                                w("total += value * value")
                                w("k += I32(32)")
                        w("for shift in cutlass.range_constexpr(5):")
                        with w.block():
                            w("total += cute.arch.shuffle_sync_bfly(total, 1 << shift)")
                        w("if lane == I32(0) and col < large:")
                        with w.block():
                            w("neuron[batch, col] = cute.math.sqrt(total)")
                w("else:")
                with w.block():
                    w("col = tile_id * I32(32) + lane")
                    w("total = F32(0.0)")
                    w("if col < large:")
                    with w.block():
                        w("k = warp")
                        w("while k < small:")
                        with w.block():
                            w("addr = offset + cutlass.Int64(k) * stride + cutlass.Int64(col)")
                            w("value = m[addr]")
                            w("if nesterov != I32(0):")
                            with w.block():
                                w("value = beta * value + omb * g[addr].to(F32)")
                            w("total += value * value")
                            w("k += I32(8)")
                    w("shared[warp, lane] = total")
                    w("cute.arch.sync_threads()")
                    w("if warp == I32(0):")
                    with w.block():
                        w("total = shared[0, lane]")
                        w("for wi in cutlass.range_constexpr(1, 8):")
                        with w.block():
                            w("total += shared[wi, lane]")
                        w("if col < large:")
                        with w.block():
                            w("neuron[batch, col] = cute.math.sqrt(total)")
            elif op == "neuron_norm_last":
                w("tid, _, _ = cute.arch.thread_idx()")
                w("batch, _, _ = cute.arch.block_idx()")
                w("warp, lane = tid // I32(32), tid % I32(32)")
                w("large = cute.size(neuron, mode=[1])")
                w("smem = cutlass.memory.SmemAllocator()")
                w("s_warp = smem.allocate_tensor(F32, cute.make_layout((8,), stride=(1,)), byte_alignment=16)")
                w("row_ptr = neuron.iterator + cutlass.Int64(batch) * cutlass.Int64(neuron.stride[0])")
                w("total = F32(0.0)")
                w("if (row_ptr.toint() & cutlass.Int64(15)) == cutlass.Int64(0):")
                with w.block():
                    w("nvec = large // I32(4)")
                    w("iv = tid")
                    w("while iv < nvec:")
                    with w.block():
                        _emit_vload(w, "rv", "row_ptr + cutlass.Int64(iv * I32(4))", "F32", 4, 16)
                        w("for e in cutlass.range_constexpr(4):")
                        with w.block():
                            w(f"z = rv[e] / (rv[e] + F32({NEURON_EPS}))")
                            w("total += z * z")
                        w("iv += I32(256)")
                    w("kt = nvec * I32(4) + tid")
                    w("if kt < large:")
                    with w.block():
                        w("nv = neuron[batch, kt]")
                        w(f"z = nv / (nv + F32({NEURON_EPS}))")
                        w("total += z * z")
                w("else:")
                with w.block():
                    w("k = tid")
                    w("while k < large:")
                    with w.block():
                        w("nv = neuron[batch, k]")
                        w(f"z = nv / (nv + F32({NEURON_EPS}))")
                        w("total += z * z")
                        w("k += I32(256)")
                _emit_cta_8warp_sqrt(w, "norms[batch, 0]")
            elif op == "diagonal_add":
                w("lane, _, _ = cute.arch.thread_idx()")
                w("block, batch, _ = cute.arch.block_idx()")
                w("i = block * I32(256) + lane")
                w("if i < n:")
                with w.block():
                    w("index = i * (n + I32(1))")
                    w("x[batch, index] = (x[batch, index].to(F32) + alpha).to(BF16)")
        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w("I32 = cutlass.Int32")
            if op in PARTIAL_ELEM_OPS:
                w("nb = cute.size(desc, mode=[0])")
                w("blocks = (small * large + I32(2047)) // I32(2048)")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[blocks, nb, 1], block=[256, 1, 1], stream=stream)")
            elif op in ("elem_publish", "elem_publish_recompute"):
                w("nb = cute.size(desc, mode=[0])")
                w("blocks = (small * large + I32(255)) // I32(256)")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[blocks, nb, 1], block=[256, 1, 1], stream=stream)")
            elif op == "norm_first":
                w("nb = cute.size(x, mode=[0])")
                w("npart = (cute.size(x, mode=[1]) + I32(255)) // I32(256)")
                w("blocks = (npart + I32(7)) // I32(8)")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[blocks, nb, 1], block=[256, 1, 1], stream=stream)")
            elif op == "norm_last":
                w("nb = cute.size(partial, mode=[0])")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[nb, 1, 1], block=[256, 1, 1], stream=stream)")
            elif op in ("tiled_tentative_norm", "tiled_publish_recompute"):
                w("nb = cute.size(desc, mode=[0])")
                w("blocks = (small * large) // I32(8192)")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[blocks, nb, 1], block=[256, 1, 1], stream=stream)")
            elif op == "pack":
                w("nb = cute.size(desc, mode=[0])")
                w("ts = (small + I32(31)) // I32(32)")
                w("tl = (large + I32(31)) // I32(32)")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[ts * tl, nb, 1], block=[256, 1, 1], stream=stream)")
            elif op == "neuron_norm_first":
                w("nb = cute.size(desc, mode=[0])")
                w("tiles = (large + I32(31)) // I32(32)")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[tiles, nb, 1], block=[256, 1, 1], stream=stream)")
            elif op == "neuron_norm_last":
                w("nb = cute.size(neuron, mode=[0])")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[nb, 1, 1], block=[256, 1, 1], stream=stream)")
            elif op == "diagonal_add":
                w("nb = cute.size(x, mode=[0])")
                w("blocks = (n + I32(255)) // I32(256)")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[blocks, nb, 1], block=[256, 1, 1], stream=stream)")
        w("")
        w("return host")
    w("")
    w("")


MUON_ARENA_SPEC = register(FamilySpec(
    decl=MUON_ARENA_DECL,
    emit_fn=emit_muon_arena,
    explain_flow_fn=lambda plan: f"Muon-H batched arena primitive ({plan['muon.op']}), exact warp-butterfly order",
    explain_launch_fn=lambda plan: f", {plan['threads']} threads per CTA",
    verify_shapes_fn=lambda prog, plan: ((2, 32), (3, 48)),
    example_ext_fn=_example_ext_muon_arena,
    describe_fn=lambda prog, plan, site=None: f"Muon-H batched arena oracle ({plan['muon.op']}): exact parity across transposed and non-transposed banks",
))
