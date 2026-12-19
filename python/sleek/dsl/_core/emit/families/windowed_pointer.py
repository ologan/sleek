# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Windowed causal segmented pointer family.

Four precompiled, dynamic-parameter kernels (`forward`, `query`, `key`, `merge`) with runtime
``t``, ``window``, ``eos`` scalars, preserving exact warp-per-row ascending-key online-LSE and
sink-partial accumulation order (0 ULP bitwise parity)."""

from __future__ import annotations

import math

from . import _mma_helpers as _mma
from .common import _args, _params
from .registry import FamilySpec, register
from ...lfam.windowed_pointer import (
    WINDOWED_POINTER_DECL,
    _VALID_DELTAS,
    _VALID_TILES,
    _op_of,
    encode_tiled_op,
    is_tiled_op,
    parse_tiled_op,
)

SCALE = 1.0 / math.sqrt(128.0)
LOG2E = math.log2(math.e)
LN2 = math.log(2.0)
def _example_ext_windowed_pointer(ir, plan):
    return '{"R": rows, "C": cols, "D256": 256, "D128": 128, "K4": 4, "K2": 2}'
def _emit_tiled_windowed_pointer(w, op, tensors, scalars):
    mode, bq, bk, delta, is_dyn = parse_tiled_op(op)
    threads = (bq // 16) * 32
    bf16_pair = (delta == "bf16_pair")
    w("from cutlass import BFloat16, Float32, Int32, Int64")
    w("from cutlass.cute.nvgpu import warp")
    w(f"SCALE = {SCALE!r}")
    w(f"LOG2E = {LOG2E!r}")
    w(f"LN2 = {LN2!r}")
    w("")
    _mma.emit_smem_swizzle_layout(w, fn_name="_shared_layout", dynamic_width=True)
    _mma.emit_acc_rowcol_view(w, fn_name="_mn_view")
    _mma.emit_smem_transpose_view(w, fn_name="_transposed")
    _mma.emit_quad_reductions(w, f32_type="Float32")
    w("def _wexp(x):")
    with w.block():
        w("return cute.math.exp2(x * Float32(LOG2E), fastmath=True)")
    w("")
    w("def _wlog(x):")
    with w.block():
        w("return cute.math.log2(x, fastmath=True) * Float32(LN2)")
    w("")
    w("@cute.jit")
    w("def _mma(a: cute.Tensor, b: cute.Tensor, acc: cute.Tensor, tiled_mma: cute.TiledMma, a_transpose: cutlass.Constexpr = False, b_transpose: cutlass.Constexpr = False):")
    with w.block():
        w("tid, _, _ = cute.arch.thread_idx()")
        w("th = tiled_mma.get_slice(tid)")
        w("ra = th.make_fragment_A(th.partition_A(a))")
        w("rb = th.make_fragment_B(th.partition_B(b))")
        w("ca = cute.make_tiled_copy_A(cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=a_transpose, num_matrices=4), BFloat16), tiled_mma)")
        w("cb = cute.make_tiled_copy_B(cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=b_transpose, num_matrices=4), BFloat16), tiled_mma)")
        w("ta, tb = ca.get_slice(tid), cb.get_slice(tid)")
        w("cute.copy(ca, ta.partition_S(a), ta.retile(ra))")
        w("cute.copy(cb, tb.partition_S(b), tb.retile(rb))")
        w("for ki in cutlass.range_constexpr(cute.size(ra.shape[2])):")
        with w.block():
            w("cute.gemm(tiled_mma, acc, ra[None, None, ki], rb[None, None, ki], acc)")
    w("")
    w("@cute.jit")
    w("def _load_qk(qk: cute.Tensor, destination: cute.Tensor, sequence: Int32, position: Int32, which: cutlass.Constexpr, t: Int32):")
    with w.block():
        w("tid, _, _ = cute.arch.thread_idx()")
        w("rows = cute.size(destination.shape[0])")
        w(f"for step in cutlass.range_constexpr((rows * 16 + {threads - 1}) // {threads}):")
        with w.block():
            w(f"chunk = tid + Int32(step * {threads})")
            w("if chunk < rows * Int32(16):")
            with w.block():
                w("row, piece = chunk // Int32(16), chunk % Int32(16)")
                w("values = cute.make_rmem_tensor((8,), BFloat16)")
                w("values.fill(0)")
                w("if position + row < t:")
                with w.block():
                    w("source = cute.zipped_divide(qk[sequence * t + position + row, None], (8,))")
                    w("cute.autovec_copy(source[None, which * 16 + piece], values)")
                w("target = cute.zipped_divide(destination[row, None], (8,))")
                w("cute.autovec_copy(values, target[None, piece])")
    w("")
    w("@cute.jit")
    w("def _load_meta(ids: cute.Tensor, targets: cute.Tensor, segments: cute.Tensor, tokens: cute.Tensor, has_labels: cutlass.Constexpr, labels, resets: cute.Tensor, sequence: Int32, position: Int32, t: Int32):")
    with w.block():
        w("tid, _, _ = cute.arch.thread_idx()")
        w(f"for row in range(tid, cute.size(tokens), {threads}):")
        with w.block():
            w("token, segment = Int64(3), Int32(-1)")
            w("if position + row < t:")
            with w.block():
                w("idx = sequence * t + position + row")
                w("token, segment = ids[idx], segments[idx]")
            w("tokens[row], resets[row] = token, segment")
            w("if cutlass.const_expr(has_labels):")
            with w.block():
                w("label = Int64(-1)")
                w("if position + row < t:")
                with w.block():
                    w("label = targets[sequence * t + position + row]")
                w("labels[row] = label")
    w("")
    w("@cute.jit")
    w("def _sink_dot(sq: cute.Tensor, sink: cute.Tensor, row: Int32):")
    with w.block():
        w("tid, _, _ = cute.arch.thread_idx()")
        w("total = Float32(0)")
        w("for d in cutlass.range_constexpr(32):")
        with w.block():
            w("col = d * 4 + tid % 4")
            w("total += sq[row, col].to(Float32) * sink[col]")
        w("return _quad_sum(total) * Float32(SCALE)")
    w("")
    w("@cute.jit")
    w("def _store_delta(fragment: cute.Tensor, destination: cute.Tensor, tiled_mma: cute.TiledMma):")
    with w.block():
        w("tid, _, _ = cute.arch.thread_idx()")
        w("atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16)")
        w("copy = cute.make_tiled_copy_C(atom, tiled_mma).get_slice(tid)")
        w("cute.copy(atom, copy.retile(fragment), copy.partition_D(destination))")
    w("")
    w("@cute.jit")
    w("def _finish_dq(real: Float32, sink: Float32, ds: Float32):")
    with w.block():
        w("return cute.arch.inline_ptx('{ .reg .f32 r, s, p; mul.rn.f32 r, {$r0}, {$r3}; mul.rn.f32 s, {$r2}, {$r3}; mul.rn.f32 p, {$r1}, s; add.rn.f32 {$w0}, r, p; }', write_only_types=[Float32], read_only_args=[real, sink, ds, Float32(SCALE)])")
    w("")
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}, tiled_mma: cute.TiledMma):")
        with w.block():
            w("tid, _, _ = cute.arch.thread_idx()")
            w("owned, sequence, _ = cute.arch.block_idx()")
            w("n_rows = cute.size(qk, mode=[0])")
            w("qk = cute.make_tensor(cute.make_ptr(BFloat16, qk.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((n_rows, 256), stride=(256, 1)))")
            w("ids = cute.make_tensor(cute.make_ptr(Int64, ids.iterator.toint(), cute.AddressSpace.gmem, assumed_align=8), cute.make_layout((n_rows,), stride=(1,)))")
            w("targets = cute.make_tensor(cute.make_ptr(Int64, targets.iterator.toint(), cute.AddressSpace.gmem, assumed_align=8), cute.make_layout((n_rows,), stride=(1,)))")
            w("segments = cute.make_tensor(cute.make_ptr(Int32, segments.iterator.toint(), cute.AddressSpace.gmem, assumed_align=4), cute.make_layout((n_rows,), stride=(1,)))")
            w("stats = cute.make_tensor(cute.make_ptr(Float32, stats.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((n_rows, 4), stride=(4, 1)))")
            if mode in ("forward", "query"):
                w("sink = cute.make_tensor(cute.make_ptr(Float32, sink.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((128,), stride=(1,)))")
            if mode != "forward":
                w("post = cute.make_tensor(cute.make_ptr(Float32, post.iterator.toint(), cute.AddressSpace.gmem, assumed_align=8), cute.make_layout((n_rows, 2), stride=(2, 1)))")
                w("dnorm = cute.make_tensor(cute.make_ptr(Float32, dnorm.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((n_rows, 256), stride=(256, 1)))")
            if mode == "query":
                w("part = cute.make_tensor(cute.make_ptr(Float32, part.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((n_rows, 128), stride=(128, 1)))")
            w("allocator = cutlass.utils.SmemAllocator()")
            w(f"sq = allocator.allocate_tensor(BFloat16, _shared_layout({bq}, 128), byte_alignment=128)")
            w(f"sk = allocator.allocate_tensor(BFloat16, _shared_layout({bk}, 128), byte_alignment=128)")
            w(f"qi = allocator.allocate_tensor(Int64, cute.make_layout({bq}), byte_alignment=8)")
            w(f"qt = allocator.allocate_tensor(Int64, cute.make_layout({bq}), byte_alignment=8)")
            w(f"qs = allocator.allocate_tensor(Int32, cute.make_layout({bq}), byte_alignment=4)")
            w(f"ki = allocator.allocate_tensor(Int64, cute.make_layout({bk}), byte_alignment=8)")
            w(f"ks = allocator.allocate_tensor(Int32, cute.make_layout({bk}), byte_alignment=4)")
            if mode != "forward":
                w(f"dhi = allocator.allocate_tensor(BFloat16, _shared_layout({bq}, {bk}), byte_alignment=128)")
                if bf16_pair:
                    w(f"dlo = allocator.allocate_tensor(BFloat16, _shared_layout({bq}, {bk}), byte_alignment=128)")
            w("th = tiled_mma.get_slice(tid)")
            w(f"coordinates = _mn_view(th.partition_C(cute.make_identity_tensor(({bq}, {bk}))))")
            w("rows, columns = cute.size(coordinates.shape[0]), cute.size(coordinates.shape[1])")
            w("maximum = cute.make_rmem_tensor((rows,), Float32)")
            w("total = cute.make_rmem_tensor((rows,), Float32)")
            w("match_max = cute.make_rmem_tensor((rows,), Float32)")
            w("match_total = cute.make_rmem_tensor((rows,), Float32)")
            w("sink_scores = cute.make_rmem_tensor((rows,), Float32)")
            w("counts = cute.make_rmem_tensor((rows,), Float32)")
            w("row_lse = cute.make_rmem_tensor((rows,), Float32)")
            w("row_match = cute.make_rmem_tensor((rows,), Float32)")
            w("row_u = cute.make_rmem_tensor((rows,), Float32)")
            w("row_v = cute.make_rmem_tensor((rows,), Float32)")
            w("sink_delta = cute.make_rmem_tensor((rows,), Float32)")
            w("maximum.fill(0); total.fill(1); match_max.fill(-Float32.inf); match_total.fill(0)")
            w("sink_scores.fill(0); counts.fill(0); row_lse.fill(0); row_match.fill(0)")
            w("row_u.fill(0); row_v.fill(0); sink_delta.fill(0)")
            w(f"result = cute.make_rmem_tensor(th.partition_shape_C(({bk if mode == 'key' else bq}, 128)), Float32)")
            w("result.fill(0)")
            w("query_position, key_position = Int32(0), Int32(0)")
            w("position, idx = Int32(0), Int32(0)")
            if mode == "key":
                w(f"key_position = owned * Int32({bk})")
                w("_load_qk(qk, sk, sequence, key_position, 1, seq_len)")
                w("_load_meta(ids, targets, segments, ki, False, None, ks, sequence, key_position, seq_len)")
                w(f"first = key_position // Int32({bq})")
                w(f"end = cute.ceil_div(cutlass.min(seq_len, key_position + Int32({bk}) + window), {bq})")
            else:
                w(f"query_position = owned * Int32({bq})")
                w("_load_qk(qk, sq, sequence, query_position, 0, seq_len)")
                w("_load_meta(ids, targets, segments, qi, True, qt, qs, sequence, query_position, seq_len)")
                w(f"first = cutlass.max(Int32(0), query_position - window) // Int32({bk})")
                w(f"end = cute.ceil_div(cutlass.min(seq_len, query_position + Int32({bq})), {bk})")
            w("cute.arch.sync_threads()")
            if mode == "forward":
                w("for row in cutlass.range_constexpr(rows):")
                with w.block():
                    w("local_row = coordinates[row, 0][0]")
                    w("ss = _sink_dot(sq, sink, local_row)")
                    w("sink_scores[row], maximum[row] = ss, ss")
            elif mode == "query":
                w("for row in cutlass.range_constexpr(rows):")
                with w.block():
                    w("position = query_position + coordinates[row, 0][0]")
                    w("if position < seq_len:")
                    with w.block():
                        w("idx = sequence * seq_len + position")
                        w("row_lse[row], row_match[row] = stats[idx, 0], stats[idx, 1]")
                        w("row_u[row], row_v[row] = post[idx, 0], post[idx, 1]")
                        w("if stats[idx, 3] > Float32(0):")
                        with w.block():
                            w("ds = _wexp(stats[idx, 2] - row_lse[row]) * (row_u[row] + row_v[row])")
                            w("sink_delta[row] = (ds - row_v[row]) * inv_m")
            w("for tile in range(first, end):")
            with w.block():
                if mode == "key":
                    w(f"query_position = tile * Int32({bq})")
                    w("_load_qk(qk, sq, sequence, query_position, 0, seq_len)")
                    w("_load_meta(ids, targets, segments, qi, True, qt, qs, sequence, query_position, seq_len)")
                else:
                    w(f"key_position = tile * Int32({bk})")
                    w("_load_qk(qk, sk, sequence, key_position, 1, seq_len)")
                    w("_load_meta(ids, targets, segments, ki, False, None, ks, sequence, key_position, seq_len)")
                w("cute.arch.sync_threads()")
                if mode == "key":
                    w("for row in cutlass.range_constexpr(rows):")
                    with w.block():
                        w("position = query_position + coordinates[row, 0][0]")
                        w("row_lse[row], row_match[row], row_u[row], row_v[row] = Float32(0), Float32(0), Float32(0), Float32(0)")
                        w("if position < seq_len:")
                        with w.block():
                            w("idx = sequence * seq_len + position")
                            w("row_lse[row], row_match[row] = stats[idx, 0], stats[idx, 1]")
                            w("row_u[row], row_v[row] = post[idx, 0], post[idx, 1]")
                w(f"scores = cute.make_rmem_tensor(th.partition_shape_C(({bq}, {bk})), Float32)")
                w("scores.fill(0)")
                w("_mma(sq, sk, scores, tiled_mma)")
                w("s = _mn_view(scores)")
                w("for row in cutlass.range_constexpr(rows):")
                with w.block():
                    w("row_count = Float32(0)")
                    w("matches = cute.make_rmem_tensor((columns,), Float32)")
                    w("matches.fill(-Float32.inf)")
                    w("for col in cutlass.range_constexpr(columns):")
                    with w.block():
                        w("qr, kr = coordinates[row, col]")
                        w("qpos, kpos = query_position + qr, key_position + kr")
                        w("valid = ((qpos < seq_len) & (kpos < seq_len) & (kpos < qpos) & (qpos - kpos <= window) & (qs[qr] == ks[kr]) & (qi[qr] != eos) & (ki[kr] != eos))")
                        w("value = Float32(-Float32.inf)")
                        w("if valid:")
                        with w.block():
                            w("value = s[row, col] * Float32(SCALE)")
                            w("row_count += Float32(1.0)")
                            w("if ki[kr] == qt[qr]:")
                            with w.block():
                                w("matches[col] = value")
                        w("s[row, col] = value")
                    if mode == "forward":
                        w("new_max = cute.arch.fmax(maximum[row], _quad_max(s[row, None].load().reduce(cute.ReductionOp.MAX, -Float32.inf, 0)))")
                        w("total[row] = total[row] * _wexp(maximum[row] - new_max) + _quad_sum(_wexp(s[row, None].load() - new_max).reduce(cute.ReductionOp.ADD, Float32(0), 0))")
                        w("maximum[row] = new_max")
                        w("tile_match = _quad_max(matches.load().reduce(cute.ReductionOp.MAX, -Float32.inf, 0))")
                        w("new_match = cute.arch.fmax(match_max[row], tile_match)")
                        w("origin = new_match")
                        w("if origin == -Float32.inf:")
                        with w.block():
                            w("origin = Float32(0)")
                        w("matching_contribution = _quad_sum(_wexp(matches.load() - origin).reduce(cute.ReductionOp.ADD, Float32(0), 0))")
                        w("match_total[row] = match_total[row] * _wexp(match_max[row] - origin) + matching_contribution")
                        w("match_max[row] = new_match")
                        w("counts[row] += _quad_sum(row_count)")
                    else:
                        w("for col in cutlass.range_constexpr(columns):")
                        with w.block():
                            w("value = Float32(0)")
                            w("if s[row, col] != -Float32.inf:")
                            with w.block():
                                w("value = _wexp(s[row, col] - row_lse[row]) * (row_u[row] + row_v[row])")
                                w("if matches[col] != -Float32.inf:")
                                with w.block():
                                    w("value -= row_u[row] * _wexp(s[row, col] - row_match[row])")
                                w("value *= inv_m")
                            w("s[row, col] = value")
                if mode != "forward":
                    w("high = cute.make_fragment_like(scores, BFloat16)")
                    w("high.store(scores.load().to(BFloat16))")
                    w("_store_delta(high, dhi, tiled_mma)")
                    if bf16_pair:
                        w("low = cute.make_fragment_like(scores, BFloat16)")
                        w("low.store((scores.load() - high.load().to(Float32)).to(BFloat16))")
                        w("_store_delta(low, dlo, tiled_mma)")
                    w("cute.arch.sync_threads()")
                    if mode == "query":
                        w("_mma(dhi, _transposed(sk), result, tiled_mma, b_transpose=True)")
                        if bf16_pair:
                            w("_mma(dlo, _transposed(sk), result, tiled_mma, b_transpose=True)")
                    else:
                        w("_mma(_transposed(dhi), _transposed(sq), result, tiled_mma, a_transpose=True, b_transpose=True)")
                        if bf16_pair:
                            w("_mma(_transposed(dlo), _transposed(sq), result, tiled_mma, a_transpose=True, b_transpose=True)")
                w("if not allow_racy:")
                with w.block():
                    w("cute.arch.sync_threads()")
            if mode == "forward":
                w("for row in cutlass.range_constexpr(rows):")
                with w.block():
                    w(f"position = owned * Int32({bq}) + coordinates[row, 0][0]")
                    w("if tid % Int32(4) == Int32(0) and position < seq_len:")
                    with w.block():
                        w("global_row = sequence * seq_len + position")
                        w("mlse = Float32(-Float32.inf)")
                        w("if match_total[row] > Float32(0):")
                        with w.block():
                            w("mlse = match_max[row] + _wlog(match_total[row])")
                        w("stats[global_row, 0] = maximum[row] + _wlog(total[row])")
                        w("stats[global_row, 1] = mlse")
                        w("stats[global_row, 2], stats[global_row, 3] = sink_scores[row], counts[row]")
            elif mode == "query":
                w(f"output_coords = _mn_view(th.partition_C(cute.make_identity_tensor(({bq}, 128))))")
                w("values = _mn_view(result)")
                w("for row in cutlass.range_constexpr(rows):")
                with w.block():
                    w("for channel in cutlass.range_constexpr(cute.size(values.shape[1])):")
                    with w.block():
                        w("qr, col = output_coords[row, channel]")
                        w(f"position = owned * Int32({bq}) + qr")
                        w("if position < seq_len:")
                        with w.block():
                            w("idx = sequence * seq_len + position")
                            w("dnorm[idx, col] = _finish_dq(values[row, channel], sink[col], sink_delta[row])")
                            w("part[idx, col] = qk[idx, col].to(Float32) * (sink_delta[row] * Float32(SCALE))")
            else:
                w(f"output_coords = th.partition_C(cute.make_identity_tensor(({bk}, 128)))")
                w("for item in cutlass.range_constexpr(cute.size(result)):")
                with w.block():
                    w("row, col = output_coords[item]")
                    w(f"position = owned * Int32({bk}) + row")
                    w("if position < seq_len:")
                    with w.block():
                        w("global_row = sequence * seq_len + position")
                        w("dnorm[global_row, Int32(128) + col] = result[item] * Float32(SCALE)")
        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w(f"mma_tile = cute.make_tiled_mma(warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)), ({bq // 16}, 1, 1), permutation_mnk=({bq}, 8, 16))")
            w(f"kernel({_args(tensors, scalars)}, mma_tile).launch(grid=[cute.ceil_div(seq_len, {bk if mode == 'key' else bq}), cute.size(qk, mode=[0]) // seq_len, 1], block=[{threads}, 1, 1], stream=stream)")
        w("")
        w("return host")
    w("")
def emit_windowed_pointer(w, ir, plan, tensors, scalars):
    op = plan["pointer.op"]
    if op.startswith("tiled_"):
        if str(plan.get("mma_op", "")).startswith("tcgen05."):
            from ..sm10x.windowed_pointer import emit_tcgen05_windowed_pointer
            emit_tcgen05_windowed_pointer(w, ir, plan, _params(tensors, scalars), _args(tensors, scalars))
            return
        _emit_tiled_windowed_pointer(w, op, tensors, scalars)
        return
    w(f"SCALE = {SCALE!r}")
    w(f"LOG2E = {LOG2E!r}")
    w(f"LN2 = {LN2!r}")
    w("WARP = 32")
    w("WARPS = 4")
    w("")
    w("def _wsum(x):")
    with w.block():
        w("for offset in cutlass.range_constexpr(5):")
        with w.block():
            w("x += cute.arch.shuffle_sync_bfly(x, offset=1 << (4 - offset))")
        w("return x")
    w("")
    w("def _wexp(x):")
    with w.block():
        w("return cute.math.exp2(x * cutlass.Float32(LOG2E), fastmath=True)")
    w("")
    w("def _wlog(x):")
    with w.block():
        w("return cute.math.log2(x, fastmath=True) * cutlass.Float32(LN2)")
    w("")
    w("def _load4(matrix, row, chunk, dtype):")
    with w.block():
        w("view = cute.zipped_divide(matrix[row, None], (4,))")
        w("value = cute.make_rmem_tensor((4,), dtype)")
        w("cute.autovec_copy(view[None, chunk], value)")
        w("return value")
    w("")
    w("def _store4(matrix, row, chunk, values):")
    with w.block():
        w("view = cute.zipped_divide(matrix[row, None], (4,))")
        w("cute.autovec_copy(values, view[None, chunk])")
    w("")
    w("def _score(q, qk, key, lane):")
    with w.block():
        w("k = _load4(qk, key, lane + cutlass.Int32(32), cutlass.BFloat16)")
        w("return _wsum((q.load() * k.load().to(cutlass.Float32)).reduce(cute.ReductionOp.ADD, cutlass.Float32(0.0), 0)) * cutlass.Float32(SCALE)")
    w("")
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            w("F32 = cutlass.Float32")
            w("I32 = cutlass.Int32")
            if op == "forward":
                w("tid, _, _ = cute.arch.thread_idx()")
                w("block, _, _ = cute.arch.block_idx()")
                w("row, lane = block * I32(WARPS) + tid // I32(WARP), tid % I32(WARP)")
                w("if row < cute.size(qk, mode=[0]):")
                with w.block():
                    w("q = cute.make_rmem_tensor((4,), F32)")
                    w("q.store(_load4(qk, row, lane, cutlass.BFloat16).load().to(F32))")
                    w("sk = cute.zipped_divide(sink, (4,))")
                    w("sr = cute.make_rmem_tensor((4,), F32)")
                    w("cute.autovec_copy(sk[None, lane], sr)")
                    w("sink_score = _wsum((q.load() * sr.load()).reduce(cute.ReductionOp.ADD, F32(0.0), 0)) * F32(SCALE)")
                    w("maximum, total = sink_score, F32(1.0)")
                    w("match_max, match_total = F32(float('-inf')), F32(0.0)")
                    w("eligible_count = F32(0.0)")
                    w("start = cutlass.max(row - row % seq_len, row - window)")
                    w("for key in range(start, row):")
                    with w.block():
                        w("if segments[key] == segments[row] and ids[key] != eos:")
                        with w.block():
                            w("eligible_count += F32(1.0)")
                            w("e = _score(q, qk, key, lane)")
                            w("updated = cute.arch.fmax(maximum, e)")
                            w("total = total * _wexp(maximum - updated) + _wexp(e - updated)")
                            w("maximum = updated")
                            w("if ids[key] == targets[row]:")
                            with w.block():
                                w("updated_match = cute.arch.fmax(match_max, e)")
                                w("match_total = match_total * _wexp(match_max - updated_match)")
                                w("match_total += _wexp(e - updated_match)")
                                w("match_max = updated_match")
                    w("matching_lse = F32(float('-inf'))")
                    w("if match_total > F32(0.0):")
                    with w.block():
                        w("matching_lse = match_max + _wlog(match_total)")
                    w("if lane == I32(0):")
                    with w.block():
                        w("stats[row, 0] = maximum + _wlog(total)")
                        w("stats[row, 1] = matching_lse")
                        w("stats[row, 2] = sink_score")
                        w("stats[row, 3] = eligible_count")
            elif op == "query":
                w("tid, _, _ = cute.arch.thread_idx()")
                w("block, _, _ = cute.arch.block_idx()")
                w("row, lane = block * I32(WARPS) + tid // I32(WARP), tid % I32(WARP)")
                w("if row < cute.size(qk, mode=[0]):")
                with w.block():
                    w("q = cute.make_rmem_tensor((4,), F32)")
                    w("q.store(_load4(qk, row, lane, cutlass.BFloat16).load().to(F32))")
                    w("lse, mlse = stats[row, 0], stats[row, 1]")
                    w("u, v = post[row, 0], post[row, 1]")
                    w("ds = (_wexp(stats[row, 2] - lse) * (u + v) - v) * inv_m")
                    w("sk = cute.zipped_divide(sink, (4,))")
                    w("sr = cute.make_rmem_tensor((4,), F32)")
                    w("cute.autovec_copy(sk[None, lane], sr)")
                    w("dq = cute.make_rmem_tensor((4,), F32)")
                    w("dq.store(sr.load() * (ds * F32(SCALE)))")
                    w("start = cutlass.max(row - row % seq_len, row - window)")
                    w("for key in range(start, row):")
                    with w.block():
                        w("if segments[key] == segments[row] and ids[key] != eos:")
                        with w.block():
                            w("e = _score(q, qk, key, lane)")
                            w("de = _wexp(e - lse) * (u + v)")
                            w("if ids[key] == targets[row]:")
                            with w.block():
                                w("de -= u * _wexp(e - mlse)")
                            w("kval = _load4(qk, key, lane + I32(32), cutlass.BFloat16).load().to(F32)")
                            w("dq.store(dq.load() + kval * (de * inv_m * F32(SCALE)))")
                    w("_store4(dnorm, row, lane, dq)")
                    w("sink_part = cute.make_rmem_tensor((4,), F32)")
                    w("sink_part.store(q.load() * (ds * F32(SCALE)))")
                    w("_store4(part, row, lane, sink_part)")
            elif op == "key":
                w("tid, _, _ = cute.arch.thread_idx()")
                w("block, _, _ = cute.arch.block_idx()")
                w("key, lane = block * I32(WARPS) + tid // I32(WARP), tid % I32(WARP)")
                w("if key < cute.size(qk, mode=[0]):")
                with w.block():
                    w("kval = _load4(qk, key, lane + I32(32), cutlass.BFloat16).load().to(F32)")
                    w("dk = cute.make_rmem_tensor((4,), F32)")
                    w("dk.fill(0)")
                    w("end = cutlass.min((key // seq_len + I32(1)) * seq_len, key + window + I32(1))")
                    w("if ids[key] != eos:")
                    with w.block():
                        w("for row in range(key + I32(1), end):")
                        with w.block():
                            w("if segments[key] == segments[row]:")
                            with w.block():
                                w("q = _load4(qk, row, lane, cutlass.BFloat16).load().to(F32)")
                                w("e = _wsum((q * kval).reduce(cute.ReductionOp.ADD, F32(0.0), 0)) * F32(SCALE)")
                                w("u, v = post[row, 0], post[row, 1]")
                                w("de = _wexp(e - stats[row, 0]) * (u + v)")
                                w("if ids[key] == targets[row]:")
                                with w.block():
                                    w("de -= u * _wexp(e - stats[row, 1])")
                                w("dk.store(dk.load() + q * (de * inv_m * F32(SCALE)))")
                    w("_store4(dnorm, key, lane + I32(32), dk)")
            elif op == "merge":
                w("col, _, _ = cute.arch.thread_idx()")
                w("total = F32(0.0)")
                w("for row in range(cute.size(part, mode=[0])):")
                with w.block():
                    w("total += part[row, col]")
                w("dsink[col] = total")
        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            if op == "merge":
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[1, 1, 1], block=[128, 1, 1], stream=stream)")
            else:
                w("grid = [(cute.size(qk, mode=[0]) + cutlass.Int32(WARPS - 1)) // cutlass.Int32(WARPS), 1, 1]")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=grid, block=[WARPS * WARP, 1, 1], stream=stream)")
        w("")
        w("return host")
    w("")
    w("")
WINDOWED_POINTER_SPEC = register(FamilySpec(
    decl=WINDOWED_POINTER_DECL,
    emit_fn=emit_windowed_pointer,
    explain_flow_fn=lambda plan: (
        f"windowed causal segmented pointer ({plan['pointer.op']}), "
        + (
            f"tcgen05 {tuple(plan['pointer.tile'])}x128 BF16/FP32 UMMA with {plan.get('pointer.delta', 'bf16_pair')} score adjoint and 1-thread-per-row TMEM epilogue"
            if str(plan.get("mma_op", "")).startswith("tcgen05.")
            else (
                "tiled BF16/FP32 warp-MMA with bf16_pair score adjoint and no-FMA sink-last finish_dq"
                if plan["pointer.op"].startswith("tiled_") else "warp-per-row ascending key order"
            )
        )
    ),
    explain_launch_fn=lambda plan: (
        f", 288 threads (9 warps, tcgen05 {tuple(plan['pointer.tile'])}, tmem={plan['tcgen05.tmem_cols']} cols) per CTA"
        if str(plan.get("mma_op", "")).startswith("tcgen05.")
        else (
            ", 64 threads (2 warps, 32x32 MMA) per CTA"
            if plan["pointer.op"].startswith("tiled_") else ", 128 threads (4 warps) per CTA"
        )
    ),
    verify_shapes_fn=lambda prog, plan: ((32, 256), (64, 256)),
    example_ext_fn=_example_ext_windowed_pointer,
    describe_fn=lambda prog, plan, site=None: f"windowed causal segmented pointer oracle ({plan['pointer.op']}): exact parity across segments/EOS/lookback",
))
