# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Pure-Python CuTe DSL emitter for low-precision D=64 FP16-MMA training/eval attention.

Pure Python: zero ``cutlass``, ``numpy``, or ``torch`` imports."""

from __future__ import annotations

from ..families import _mma_helpers as _mma
from ...base import dt
from ..attn_lowp_common import (
    emit_load_tile_2d_body,
    emit_lowp_dynamic_views,
    emit_lowp_mx_static_views,
)
from ...lfam.attention_lowp import (
    LOWP_SPECS,
    _DT_TO_TAG,
    _TAG_TO_DT,
    encode_lowp_spec,
    lowp_attention_program,
    parse_lowp_spec,
)

def _emit_helpers_2d(w):
    """Emit CuTe DSL helpers operating on 2-D strided hosted tensors ([B*T, H*64], [B*H, T], ...)."""
    w("from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint8, Uint32")
    w("from cutlass.cute.nvgpu import cpasync, warp")
    w("")
    w("LOG2_E = 1.4426950408889634")
    w("LN2 = 0.6931471805599453")
    w("_FLT_MAX = Float32(3.4028234663852886e+38)")
    w("")
    _mma.emit_smem_swizzle_layout(w, fn_name="_shared_layout", dynamic_width=False)
    _mma.emit_acc_rowcol_view(w, fn_name="_mn_view")
    _mma.emit_smem_transpose_view(w, fn_name="_transposed")
    w("def _as_type(tensor, dtype):")
    with w.block():
        w("return cute.make_tensor(cute.recast_ptr(tensor.iterator, dtype=dtype), tensor.layout)")
    w("")
    w("def _as_bf16(tile):")
    with w.block():
        w("return _as_type(tile, BFloat16)")
    w("")
    w("def _ldmatrix(element_type, transpose):")
    with w.block():
        w("return cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=transpose, num_matrices=4), element_type)")
    w("")
    _mma.emit_quad_reductions(w, f32_type="Float32")
    w("@cute.jit")
    w("def _load_a(a: cute.Tensor, tiled_mma: cute.TiledMma, a_transpose: cutlass.Constexpr = False):")
    with w.block():
        w("tid, _, _ = cute.arch.thread_idx()")
        w("thread = tiled_mma.get_slice(tid)")
        w("ra = thread.make_fragment_A(thread.partition_A(a))")
        w("copy_a = cute.make_tiled_copy_A(_ldmatrix(a.element_type, a_transpose), tiled_mma)")
        w("ta = copy_a.get_slice(tid)")
        w("cute.copy(copy_a, ta.partition_S(a), ta.retile(ra))")
        w("return ra")
    w("")
    w("@cute.jit")
    w("def _mma_rs(ra: cute.Tensor, b: cute.Tensor, accumulator: cute.Tensor, tiled_mma: cute.TiledMma, b_transpose: cutlass.Constexpr = False):")
    with w.block():
        w("tid, _, _ = cute.arch.thread_idx()")
        w("thread = tiled_mma.get_slice(tid)")
        w("rb = thread.make_fragment_B(thread.partition_B(b))")
        w("copy_b = cute.make_tiled_copy_B(_ldmatrix(b.element_type, b_transpose), tiled_mma)")
        w("tb = copy_b.get_slice(tid)")
        w("sb, rbv = tb.partition_S(b), tb.retile(rb)")
        w("steps = cute.size(ra.shape[2])")
        w("cute.copy(copy_b, sb[None, None, 0], rbv[None, None, 0])")
        w("for ki in cutlass.range_constexpr(steps):")
        with w.block():
            w("if cutlass.const_expr(ki + 1 < steps):")
            with w.block():
                w("cute.copy(copy_b, sb[None, None, ki + 1], rbv[None, None, ki + 1])")
            w("cute.gemm(tiled_mma, accumulator, ra[None, None, ki], rb[None, None, ki], accumulator)")
    w("")
    w("@cute.jit")
    w("def _product(ra: cute.Tensor, b: cute.Tensor, shape, f16_acc: cutlass.Constexpr, mma16: cute.TiledMma, mma32: cute.TiledMma, b_transpose: cutlass.Constexpr = False):")
    with w.block():
        w("out = cute.make_rmem_tensor(shape, Float32)")
        w("if cutlass.const_expr(f16_acc):")
        with w.block():
            w("half = cute.make_rmem_tensor(shape, Float16)")
            w("half.fill(0)")
            w("_mma_rs(ra, b, half, mma16, b_transpose)")
            w("out.store(half.load().to(Float32))")
        w("else:")
        with w.block():
            w("out.fill(0)")
            w("_mma_rs(ra, b, out, mma32, b_transpose)")
        w("return out")
    w("")
    _mma.emit_acc_to_a_frag(w, fn_name="_as_a", dst_dtype="Float16")
    w("@cute.jit")
    w("def _load_head_4d(source: cute.Tensor, destination: cute.Tensor, batch: Int32, head: Int32, block: Int32, tiled_copy: cute.TiledCopy):")
    with w.block():
        w("tid, _, _ = cute.arch.thread_idx()")
        w("shape = (cute.size(destination.shape[0]), 64)")
        w("tile = cute.local_tile(source[batch, None, head, None], shape, (block, 0))")
        w("coordinates = cute.local_tile(cute.make_identity_tensor((source.shape[1], 64)), shape, (block, 0))")
        w("thread_copy = tiled_copy.get_slice(tid)")
        w("src, dst = thread_copy.partition_S(tile), thread_copy.partition_D(destination)")
        w("coords = thread_copy.partition_S(coordinates)")
        w("for r in cutlass.range_constexpr(cute.size(dst.shape[1])):")
        with w.block():
            w("if coords[0, r, 0][0] < source.shape[1]:")
            with w.block():
                w("cute.copy(tiled_copy, src[None, r, None], dst[None, r, None])")
            w("else:")
            with w.block():
                w("dst[None, r, None].fill(0)")
    w("")
    w("@cute.jit")
    w("def _load_tile_reg_4d(source: cute.Tensor, destination: cute.Tensor, batch: Int32, head: Int32, block: Int32, tiled_copy: cute.TiledCopy, factor: Float32):")
    with w.block():
        w("tid, _, _ = cute.arch.thread_idx()")
        w("shape = (cute.size(destination.shape[0]), 64)")
        w("tile = cute.local_tile(source[batch, None, head, None], shape, (block, 0))")
        w("coordinates = cute.local_tile(cute.make_identity_tensor((source.shape[1], 64)), shape, (block, 0))")
        w("thread_copy = tiled_copy.get_slice(tid)")
        w("src, dst = thread_copy.partition_S(tile), thread_copy.partition_D(destination)")
        w("coords = thread_copy.partition_S(coordinates)")
        w("for r in cutlass.range_constexpr(cute.size(dst.shape[1])):")
        with w.block():
            w("raw = cute.make_fragment_like(src[None, r, None])")
            w("if coords[0, r, 0][0] < source.shape[1]:")
            with w.block():
                w("cute.autovec_copy(src[None, r, None], raw)")
            w("else:")
            with w.block():
                w("raw.fill(0)")
            w("values = cute.make_fragment_like(raw, Float32)")
            w("values.store(raw.load().to(Float32) * factor)")
            w("half = cute.make_fragment_like(raw, Float16)")
            w("half.store(values.load().to(Float16))")
            w("cute.autovec_copy(half, dst[None, r, None])")
    w("")
    w("@cute.jit")
    w("def _load_head_2d(source: cute.Tensor, destination: cute.Tensor, batch: Int32, seq: Int32, head: Int32, block: Int32, atom_g2s, fixed_stride: cutlass.Constexpr = 0):")
    with w.block():
        emit_load_tile_2d_body(w, kind="cp", tid_var="tid", rows_from_dest=True)
    w("")
    w("@cute.jit")
    w("def _load_tile_reg_2d(source: cute.Tensor, destination: cute.Tensor, batch: Int32, seq: Int32, head: Int32, block: Int32, factor: Float32, fixed_stride: cutlass.Constexpr = 0):")
    with w.block():
        emit_load_tile_2d_body(w, kind="reg_scale", tid_var="tid", rows_from_dest=True)
    w("")
    w("@cute.jit")
    w("def _finish_tile_2d(source_is_bf16: cutlass.Constexpr, destination: cute.Tensor, factor: Float32):")
    with w.block():
        w("tid, _, _ = cute.arch.thread_idx()")
        w("rows = cute.size(destination.shape[0])")
        w("n_it = rows // 16")
        w("c_idx = tid & Int32(7)")
        w("r0 = tid >> Int32(3)")
        w("src_dt = BFloat16 if cutlass.const_expr(source_is_bf16) else Float16")
        w("raw_dst = _as_type(destination, src_dt)")
        w("for it in cutlass.range_constexpr(n_it):")
        with w.block():
            w("rr = r0 + Int32(it * 16)")
            w("r_v = cute.local_tile(raw_dst[rr, None], (8,), (c_idx,))")
            w("d_v = cute.local_tile(destination[rr, None], (8,), (c_idx,))")
            w("values = cute.make_rmem_tensor((8,), src_dt)")
            w("cute.autovec_copy(r_v, values)")
            w("scaled = cute.make_rmem_tensor((8,), Float32)")
            w("scaled.store(values.load().to(Float32) * factor)")
            w("half = cute.make_rmem_tensor((8,), Float16)")
            w("half.store(scaled.load().to(Float16))")
            w("cute.autovec_copy(half, d_v)")
    w("")
    w("@cute.jit")
    w("def _store_head_2d(accumulator: cute.Tensor, output: cute.Tensor, batch: Int32, seq: Int32, head: Int32, block: Int32, tiled_mma: cute.TiledMma, rows: cutlass.Constexpr):")
    with w.block():
        w("tid, _, _ = cute.arch.thread_idx()")
        w("thread = tiled_mma.get_slice(tid)")
        w("coordinates = thread.partition_C(cute.make_identity_tensor((rows, 64)))")
        w("batch_base = batch * seq")
        w("col_base = head * Int32(64)")
        w("for i in cutlass.range_constexpr(cute.size(accumulator)):")
        with w.block():
            w("r, d = coordinates[i]")
            w("position = block * Int32(rows) + r")
            w("if position < seq:")
            with w.block():
                w("output[batch_base + position, col_base + d] = output.element_type(accumulator[i])")
    w("")
    w("@cute.jit")
    w("def _finalize(acc: cute.Tensor, tiled_mma: cute.TiledMma, block: Int32, seq: Int32, factor: Float32, has_rope: cutlass.Constexpr, cos, sin):")
    with w.block():
        w("tid, _, _ = cute.arch.thread_idx()")
        w("coordinates = tiled_mma.get_slice(tid).partition_C(cute.make_identity_tensor((64, 64)))")
        w("if cutlass.const_expr(not has_rope):")
        with w.block():
            w("acc.store(acc.load() * factor)")
        w("else:")
        with w.block():
            w("for i in cutlass.range_constexpr(0, cute.size(acc), 2):")
            with w.block():
                w("r, d = coordinates[i]")
                w("position = block * Int32(64) + r")
                w("even, odd = acc[i] * factor, acc[i + 1] * factor")
                w("if position < seq:")
                with w.block():
                    w("c, sn = cos[position, d // 2], sin[position, d // 2]")
                    w("acc[i] = c * even + sn * odd")
                    w("acc[i + 1] = c * odd - sn * even")
    w("")
    w("@cute.jit")
    w("def _qk_norm_vjp_2d(acc: cute.Tensor, tile: cute.Tensor, tiled_mma: cute.TiledMma, qk_rstd: cute.Tensor, batch: Int32, seq: Int32, column: Int32, block: Int32, rows: cutlass.Constexpr):")
    with w.block():
        w("tid, _, _ = cute.arch.thread_idx()")
        w("coord = _mn_view(tiled_mma.get_slice(tid).partition_C(cute.make_identity_tensor((rows, 64))))")
        w("a = _mn_view(acc)")
        w("batch_base = batch * seq")
        w("for r in cutlass.range_constexpr(cute.size(coord.shape[0])):")
        with w.block():
            w("total = Float32(0)")
            w("for c in cutlass.range_constexpr(cute.size(coord.shape[1])):")
            with w.block():
                w("row, channel = coord[r, c]")
                w("total += a[r, c] * tile[row, channel].to(Float32)")
            w("mean = _quad_sum(total) * Float32(1.0 / 64.0)")
            w("position = block * Int32(rows) + coord[r, 0][0]")
            w("r_std = Float32(0)")
            w("if position < seq:")
            with w.block():
                w("r_std = qk_rstd[batch_base + position, column]")
            w("for c in cutlass.range_constexpr(cute.size(coord.shape[1])):")
            with w.block():
                w("row, channel = coord[r, c]")
                w("a[r, c] = r_std * (a[r, c] - tile[row, channel].to(Float32) * mean)")
    w("")
    w("def _scale_offset(mn, kb, rk):")
    with w.block():
        w("return (((mn // 128) * rk + kb // 4) * 512 + (mn % 32) * 16 + ((mn // 32) % 4) * 4 + kb % 4)")
    w("")
    w("@cute.jit")
    w("def _mx_sf_e4m3(tAmax, tSF, tScale):")
    with w.block():
        w("rcp_dmax = Float32(1.0 / 448.0)")
        w("tRcpB = cute.make_rmem_tensor(cute.make_layout(1), Uint8)")
        w("tRcp_e8 = cute.recast_tensor(tRcpB, cutlass.Float8E8M0FNU)")
        w("tSFD_u8 = cute.recast_tensor(tSF, Uint8)")
        w("tSF[0] = cutlass.Float8E8M0FNU(tAmax[0] * rcp_dmax)")
        w("tRcpB[0] = Uint8((254 - tSFD_u8[0]) & 0xFF)")
        w("rescale = cute.arch.fmin(tRcp_e8[0].to(Float32), _FLT_MAX)")
        w("tScale[0] = cutlass.select_(Uint32(tSFD_u8[0]) == Uint32(255), Float32(float('nan')), rescale)")
    w("")
    w("@cute.jit")
    w("def _stage_bf16(acc: cute.Tensor, stage: cute.Tensor, tiled_mma: cute.TiledMma):")
    with w.block():
        w("tid, _, _ = cute.arch.thread_idx()")
        w("coordinates = tiled_mma.get_slice(tid).partition_C(cute.make_identity_tensor((64, 64)))")
        w("for i in cutlass.range_constexpr(cute.size(acc)):")
        with w.block():
            w("r, d = coordinates[i]")
            w("stage[r, d] = BFloat16(acc[i])")
    w("")
    w("@cute.jit")
    w("def _quantize_stage(stage: cute.Tensor, do_row: cutlass.Constexpr, q_row, sf_row, do_col: cutlass.Constexpr, q_col, sf_col, m0: Int32, col0: Int32):")
    with w.block():
        w("tid, _, _ = cute.arch.thread_idx()")
        w("dtype = cutlass.Float8E4M3FN")
        w("tAmax = cute.make_rmem_tensor(cute.make_layout(1), Float32)")
        w("tSF = cute.make_rmem_tensor(cute.make_layout(1), cutlass.Float8E8M0FNU)")
        w("tScale = cute.make_rmem_tensor(cute.make_layout(1), Float32)")
        w("values = cute.make_rmem_tensor((32,), Float32)")
        w("if cutlass.const_expr(do_row):")
        with w.block():
            w("rk_row = (q_row.shape[1] // 32 + 3) // 4")
            w("row, blk = tid // 2, tid % 2")
            w("amax = Float32(0.0)")
            w("for j in cutlass.range_constexpr(32):")
            with w.block():
                w("values[j] = stage[row, blk * 32 + j].to(Float32)")
                w("amax = cute.arch.fmax(amax, cute.math.absf(values[j]), nan=True)")
            w("tAmax[0] = amax")
            w("_mx_sf_e4m3(tAmax, tSF, tScale)")
            w("codes = cute.make_rmem_tensor((32,), dtype)")
            w("for j in cutlass.range_constexpr(32):")
            with w.block():
                w("codes[j] = dtype(values[j] * tScale[0])")
            w("g_p = cute.make_ptr(dtype, q_row.iterator.toint() + Int64(m0 + row) * Int64(q_row.stride[0]) + Int64(col0 + blk * 32), cute.AddressSpace.gmem, assumed_align=16)")
            w("cute.autovec_copy(codes, cute.make_tensor(g_p, cute.make_layout((32,))))")
            w("sf_row[_scale_offset(m0 + row, col0 // 32 + blk, rk_row)] = cute.recast_tensor(tSF, Uint8)[0]")
        w("if cutlass.const_expr(do_col):")
        with w.block():
            w("rk_col = (q_col.shape[0] // 32 + 3) // 4")
            w("col, rb = tid % 64, tid // 64")
            w("amax = Float32(0.0)")
            w("for j in cutlass.range_constexpr(32):")
            with w.block():
                w("values[j] = stage[rb * 32 + j, col].to(Float32)")
                w("amax = cute.arch.fmax(amax, cute.math.absf(values[j]), nan=True)")
            w("tAmax[0] = amax")
            w("_mx_sf_e4m3(tAmax, tSF, tScale)")
            w("for j in cutlass.range_constexpr(32):")
            with w.block():
                w("q_col[m0 + rb * 32 + j, col0 + col] = dtype(values[j] * tScale[0])")
            w("sf_col[_scale_offset(col0 + col, m0 // 32 + rb, rk_col)] = cute.recast_tensor(tSF, Uint8)[0]")
    w("")
def emit_lowp_hosted(w, op: str, params_str: str, args_str: str, *, spec: dict | None = None):
    """Emit a hosted Sleek DSL `attention` kernel from the typed ``AttentionOp.lowp_spec`` dict."""
    if spec is None:
        raise ValueError(f"emit_lowp_hosted({op!r}) requires spec from AttentionOp.lowp_spec")
    mode = spec["mode"]
    acc_s = spec["acc_s"]
    acc_o = spec["acc_o"]
    br = spec["br"]
    has_bounds = spec.get("has_bounds", False)
    has_win = spec.get("has_window_scalar", False)
    q_bf16 = spec["q_dt"] == dt.bf16
    k_bf16 = spec["k_dt"] == dt.bf16
    v_bf16 = spec["v_dt"] == dt.bf16
    out_bf16 = spec["out_dt"] == dt.bf16
    ft = spec.get("fixed_t")
    fh = spec.get("fixed_h")
    fqkv = spec.get("fixed_qkv_stride", 0)
    fo = spec.get("fixed_o_stride", 0)
    frstd = spec.get("fixed_rstd_stride", 0)
    fscale = spec.get("fixed_scale")
    fgf = spec.get("fixed_grad_factor")

    _emit_helpers_2d(w)

    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({params_str}, mma16: cute.TiledMma, mma32: cute.TiledMma):")
        with w.block():
            w("tid, _, _ = cute.arch.thread_idx()")
            w("owned, batch, head = cute.arch.block_idx()")
            if ft is not None:
                w(f"seq = Int32({ft})")
            else:
                w("seq = t_len")
            if fh is not None:
                w(f"heads = Int32({fh})")
            else:
                w("heads = h_q")
            if fscale is not None:
                w(f"sc_val = Float32({fscale!r})")
            else:
                w("sc_val = scale")
            if mode != "forward":
                if fgf is not None:
                    w(f"gf_val = Float32({fgf!r})")
                    w(f"inv_gf_val = Float32({1.0 / fgf!r})")
                else:
                    w("gf_val = grad_factor")
                    w("inv_gf_val = Float32(1.0) / grad_factor")
            # Re-wrap static-stride views when fixed_t/fixed_h are pinned (identical CuTe tiled_copy PTX to hand kernel)
            use_4d = ft is not None and fh is not None and fqkv > 0 and fo > 0
            if use_4d:
                w("tiled_copy = cute.make_tiled_copy_tv(cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), Float16, num_bits_per_copy=128), cute.make_layout((16, 8), stride=(8, 1)), cute.make_layout((1, 8)))")
                w(f"q_4d = cute.make_tensor(cute.make_ptr(Float16, q.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((batch_size, {ft}, {fh}, 64), stride=({ft * fqkv}, {fqkv}, 64, 1)))")
                w(f"k_4d = cute.make_tensor(cute.make_ptr(Float16, k.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((batch_size, {ft}, {fh}, 64), stride=({ft * fqkv}, {fqkv}, 64, 1)))")
                w(f"v_4d = cute.make_tensor(cute.make_ptr(Float16, v.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((batch_size, {ft}, {fh}, 64), stride=({ft * fqkv}, {fqkv}, 64, 1)))")
                if mode == "dq_saved":
                    w(f"out_4d = cute.make_tensor(cute.make_ptr(Float16, out.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((batch_size, {ft}, {fh}, 64), stride=({ft * fo}, {fo}, 64, 1)))")
                    w(f"do_4d = cute.make_tensor(cute.make_ptr(Float16, do.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((batch_size, {ft}, {fh}, 64), stride=({ft * fo}, {fo}, 64, 1)))")
                elif mode == "dkdv":
                    w(f"do_4d = cute.make_tensor(cute.make_ptr(BFloat16, do.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((batch_size, {ft}, {fh}, 64), stride=({ft * fo}, {fo}, 64, 1)))")
                w(f"lse_v = cute.make_tensor(cute.make_ptr(Float32, lse.iterator.toint(), cute.AddressSpace.gmem, assumed_align=4), cute.make_layout((batch_size * {fh}, {ft}), stride=({ft}, 1)))")
                if mode != "forward":
                    w(f"delta_v = cute.make_tensor(cute.make_ptr(Float32, delta.iterator.toint(), cute.AddressSpace.gmem, assumed_align=4), cute.make_layout((batch_size * {fh}, {ft}), stride=({ft}, 1)))")
                if has_bounds:
                    w(f"bounds_v = cute.make_tensor(cute.make_ptr(Int32, bounds.iterator.toint(), cute.AddressSpace.gmem, assumed_align=4), cute.make_layout((batch_size * {ft}, 2), stride=(2, 1)))")
                if spec.get("has_qk_rstd") and frstd:
                    w(f"qk_rstd_v = cute.make_tensor(cute.make_ptr(Float32, qk_rstd.iterator.toint(), cute.AddressSpace.gmem, assumed_align=4), cute.make_layout((batch_size * {ft}, {2 * fh}), stride=({frstd}, 1)))")
                if spec.get("has_rope"):
                    w(f"cos_v = cute.make_tensor(cute.make_ptr(Float32, cos.iterator.toint(), cute.AddressSpace.gmem, assumed_align=4), cute.make_layout(({ft}, 32), stride=(32, 1)))")
                    w(f"sin_v = cute.make_tensor(cute.make_ptr(Float32, sin.iterator.toint(), cute.AddressSpace.gmem, assumed_align=4), cute.make_layout(({ft}, 32), stride=(32, 1)))")
                if fo and mode == "forward":
                    w(f"out_v = cute.make_tensor(cute.make_ptr(BFloat16, out.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((batch_size * {ft}, {fo}), stride=({fo}, 1)))")
                if fo and mode == "dkdv" and spec.get("has_dkdv"):
                    w(f"dk_v = cute.make_tensor(cute.make_ptr(BFloat16, dk.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((batch_size * {ft}, {fo}), stride=({fo}, 1)))")
                    w(f"dv_v = cute.make_tensor(cute.make_ptr(BFloat16, dv.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((batch_size * {ft}, {fo}), stride=({fo}, 1)))")
                emit_lowp_mx_static_views(w, spec=spec, ft=ft, fo=fo, fqkv=fqkv)
            else:
                emit_lowp_dynamic_views(w, mode=mode, spec=spec, has_bounds=has_bounds, include_dq=False)
            if not use_4d:
                w("atom_g2s = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), Float16, num_bits_per_copy=128)")

            def _emit_ld(src_name: str, dst_name: str, blk_expr: str, stride_c: int):
                if use_4d:
                    w(f"_load_head_4d({src_name}_4d, {dst_name}, batch, head, {blk_expr}, tiled_copy)")
                else:
                    w(f"_load_head_2d({src_name}, {dst_name}, batch, seq, head, {blk_expr}, atom_g2s, {stride_c})")

            def _emit_ld_reg(src_name: str, dst_name: str, blk_expr: str, fac_expr: str, stride_c: int):
                if use_4d:
                    w(f"_load_tile_reg_4d({src_name}_4d, {dst_name}, batch, head, {blk_expr}, tiled_copy, {fac_expr})")
                else:
                    w(f"_load_tile_reg_2d({src_name}, {dst_name}, batch, seq, head, {blk_expr}, {fac_expr}, {stride_c})")
            rows = 64 if mode == "dkdv" else br
            if mode != "dkdv":
                if ft is not None:
                    w(f"owned = Int32({(ft + br - 1) // br - 1}) - owned")
                else:
                    w(f"owned = cute.ceil_div(seq, {br}) - Int32(1) - owned")
            w("allocator = cutlass.utils.SmemAllocator()")
            w(f"sa = allocator.allocate_tensor(Float16, _shared_layout({rows}, 64), byte_alignment=128)")
            w("sb = allocator.allocate_tensor(Float16, _shared_layout(64, 64), byte_alignment=128)")
            w("sc = allocator.allocate_tensor(Float16, _shared_layout(64, 64), byte_alignment=128)")
            if mode != "forward":
                w(f"sd = allocator.allocate_tensor(Float16, _shared_layout({rows}, 64), byte_alignment=128)")
            if mode == "dq_saved":
                w(f"so = allocator.allocate_tensor(Float16, _shared_layout({rows}, 64), byte_alignment=128)")
            w("thread = mma32.get_slice(tid)")
            w(f"tile_shape = thread.partition_shape_C(({rows}, 64))")
            w(f"coord = _mn_view(thread.partition_C(cute.make_identity_tensor(({rows}, 64))))")
            w("row_count = cute.size(coord.shape[0])")
            w("col_count = cute.size(coord.shape[1])")
            w("acc = cute.make_rmem_tensor(tile_shape, Float32)")
            w("acc.fill(0)")
            w("log2_scale = sc_val * Float32(LOG2_E)")
            w("batch_base = batch * seq")

            def _emit_lo_expr(pos_expr: str) -> str:
                if has_bounds and has_win:
                    return f"cutlass.max(bounds_v[batch_base + ({pos_expr}), 0], ({pos_expr}) - window + Int32(1)) if window > Int32(0) else bounds_v[batch_base + ({pos_expr}), 0]"
                if has_bounds:
                    return f"bounds_v[batch_base + ({pos_expr}), 0]"
                if has_win:
                    return f"cutlass.max(Int32(0), ({pos_expr}) - window + Int32(1)) if window > Int32(0) else Int32(0)"
                return "Int32(0)"

            def _emit_hi_expr(pos_expr: str) -> str:
                if has_bounds and has_win:
                    return f"cutlass.min(seq - Int32(1), cutlass.min(bounds_v[batch_base + ({pos_expr}), 1], ({pos_expr}) + window - Int32(1))) if window > Int32(0) else cutlass.min(seq - Int32(1), bounds_v[batch_base + ({pos_expr}), 1])"
                if has_bounds:
                    return f"cutlass.min(seq - Int32(1), bounds_v[batch_base + ({pos_expr}), 1])"
                if has_win:
                    return f"cutlass.min(seq - Int32(1), ({pos_expr}) + window - Int32(1)) if window > Int32(0) else (seq - Int32(1))"
                return "seq - Int32(1)"

            masked = has_bounds or has_win

            if mode == "forward":
                has_mx_row = spec.get("has_mx_row", False)
                w("maximum = cute.make_rmem_tensor((row_count,), Float32)")
                w("denominator = cute.make_rmem_tensor((row_count,), Float32)")
                w("maximum.fill(-Float32.inf)")
                w("denominator.fill(0)")
                _emit_ld("q", "sa", "owned", fqkv)
                w("cute.arch.cp_async_commit_group()")
                w(f"loops = cute.ceil_div(cutlass.min((owned + Int32(1)) * Int32({br}), seq), 64)")
                w("iterations = loops")
                if masked:
                    w(f"lo_first = {_emit_lo_expr(f'owned * Int32({br})')}")
                    w("iterations = loops - lo_first // Int32(64)")
                    w(f"lo_last = {_emit_lo_expr(f'cutlass.min((owned + Int32(1)) * Int32({br}) - Int32(1), seq - Int32(1))')}")
                    w("row_lo = cute.make_rmem_tensor((row_count,), Int32)")
                    w("for r in cutlass.range_constexpr(row_count):")
                    with w.block():
                        w(f"qi = owned * Int32({br}) + coord[r, 0][0]")
                        w("row_lo[r] = Int32(0)")
                        w("if qi < seq:")
                        with w.block():
                            w(f"row_lo[r] = {_emit_lo_expr('qi')}")
                w("cute.arch.cp_async_wait_group(0)")
                if q_bf16:
                    w("cute.arch.barrier()")
                    w("_finish_tile_2d(True, sa, Float32(1.0))")
                w("cute.arch.barrier()")
                w("rq = _load_a(sa, mma32)")
                w("for iteration in cutlass.range(iterations):")
                with w.block():
                    w("kb = loops - iteration - Int32(1)")
                    _emit_ld("k", "sb", "kb", fqkv)
                    _emit_ld("v", "sc", "kb", fqkv)
                    w("cute.arch.cp_async_commit_group()")
                    w("cute.arch.cp_async_wait_group(0)")
                    if k_bf16 or v_bf16:
                        w("cute.arch.barrier()")
                        if k_bf16:
                            w("_finish_tile_2d(True, sb, Float32(1.0))")
                        if v_bf16:
                            w("_finish_tile_2d(True, sc, Float32(1.0))")
                    w("cute.arch.barrier()")
                    w(f"scores = _product(rq, sb, tile_shape, {acc_s!r}, mma16, mma32)")
                    w("s = _mn_view(scores)")
                    w(f"edge = (kb + Int32(1)) * Int32(64) > owned * Int32({br}) or (owned + Int32(1)) * Int32({br}) > seq")
                    if masked:
                        w("edge = edge or (kb * Int32(64) < lo_last)")
                    w("for r in cutlass.range_constexpr(row_count):")
                    with w.block():
                        w("for c in cutlass.range_constexpr(col_count):")
                        with w.block():
                            w("value = s[r, c] * log2_scale")
                            w("if edge:")
                            with w.block():
                                w(f"if kb * Int32(64) + coord[r, c][1] > owned * Int32({br}) + coord[r, c][0] or owned * Int32({br}) + coord[r, c][0] >= seq:")
                                with w.block():
                                    w("value = -Float32.inf")
                                if masked:
                                    w("if kb * Int32(64) + coord[r, c][1] < row_lo[r]:")
                                    with w.block():
                                        w("value = -Float32.inf")
                            w("s[r, c] = value")
                    w("ao = _mn_view(acc)")
                    w("for r in cutlass.range_constexpr(row_count):")
                    with w.block():
                        w("values = s[r, None].load()")
                        w("new_max = _quad_max(values.reduce(cute.ReductionOp.MAX, -Float32.inf, 0))")
                        w("new_max = cute.arch.fmax(maximum[r], new_max)")
                        w("if new_max == -Float32.inf:")
                        with w.block():
                            w("new_max = Float32(0)")
                        w("rho = cute.math.exp2(maximum[r] - new_max, fastmath=True)")
                        w("u = cute.math.exp2(values - new_max, fastmath=True)")
                        w("denominator[r] = rho * denominator[r] + _quad_sum(u.reduce(cute.ReductionOp.ADD, Float32(0), 0))")
                        w("maximum[r] = new_max")
                        w("ao[r, None] = ao[r, None].load() * rho")
                        w("s[r, None] = u")
                    w(f"tile = _product(_as_a(scores), _transposed(sc), tile_shape, {acc_o!r}, mma16, mma32, b_transpose=True)")
                    w("acc.store(acc.load() + tile.load())")
                    w("if not allow_racy:")
                    with w.block():
                        w("cute.arch.barrier()")
                w("ao = _mn_view(acc)")
                w("bh = batch * heads + head")
                w("for r in cutlass.range_constexpr(row_count):")
                with w.block():
                    w(f"qi = owned * Int32({br}) + coord[r, 0][0]")
                    w("divisor = denominator[r]")
                    w("if divisor == Float32(0):")
                    with w.block():
                        w("divisor = Float32(1)")
                    w("ao[r, None] = ao[r, None].load() / divisor")
                    w("if tid % Int32(4) == Int32(0) and qi < seq:")
                    with w.block():
                        w("lse_v[bh, qi] = (maximum[r] + cute.math.log2(divisor, fastmath=True)) * Float32(LN2)")
                w(f"_store_head_2d(acc, out_v, batch, seq, head, owned, mma32, {br})")
                if has_mx_row:
                    w("stage = _as_bf16(sb)")
                    w("_stage_bf16(acc, stage, mma32)")
                    w("cute.arch.barrier()")
                    w("_quantize_stage(stage, True, mx_qr_v, mx_sfr, False, None, None, batch * seq + owned * Int32(64), head * Int32(64))")

            elif mode == "dq_saved":
                has_dq = spec.get("has_dq", True)
                has_rope = spec.get("has_rope", False)
                has_mx = spec.get("has_mx", False)
                has_o_col = spec.get("has_o_col", False)
                has_qk_rstd = spec.get("has_qk_rstd", False)
                do_bf16 = spec["do_dt"] == dt.bf16
                w("row_delta = cute.make_rmem_tensor((row_count,), Float32)")
                w("row_lse = cute.make_rmem_tensor((row_count,), Float32)")
                _emit_ld("q", "sa", "owned", fqkv)
                _emit_ld("do", "sd", "owned", fo)
                _emit_ld("out", "so", "owned", fo)
                w("cute.arch.cp_async_commit_group()")
                w("bh = batch * heads + head")
                w("for r in cutlass.range_constexpr(row_count):")
                with w.block():
                    w(f"qi = owned * Int32({br}) + coord[r, 0][0]")
                    w("row_lse[r] = Float32(0)")
                    w("if qi < seq:")
                    with w.block():
                        w("row_lse[r] = lse_v[bh, qi]")
                w(f"loops = cute.ceil_div(cutlass.min((owned + Int32(1)) * Int32({br}), seq), 64)")
                w("iterations = loops")
                if masked:
                    w(f"lo_first = {_emit_lo_expr(f'owned * Int32({br})')}")
                    w("iterations = loops - lo_first // Int32(64)")
                    w(f"lo_last = {_emit_lo_expr(f'cutlass.min((owned + Int32(1)) * Int32({br}) - Int32(1), seq - Int32(1))')}")
                    w("row_lo = cute.make_rmem_tensor((row_count,), Int32)")
                    w("for r in cutlass.range_constexpr(row_count):")
                    with w.block():
                        w(f"qi = owned * Int32({br}) + coord[r, 0][0]")
                        w("row_lo[r] = Int32(0)")
                        w("if qi < seq:")
                        with w.block():
                            w(f"row_lo[r] = {_emit_lo_expr('qi')}")
                w("cute.arch.cp_async_wait_group(0)")
                w("cute.arch.barrier()")
                if q_bf16:
                    w("_finish_tile_2d(True, sa, Float32(1.0))")
                w(f"_finish_tile_2d({do_bf16!r}, sd, inv_gf_val)")
                w("cute.arch.barrier()")
                w("rq = _load_a(sa, mma32)")
                w("rdo = _load_a(sd, mma32)")
                w("for r in cutlass.range_constexpr(row_count):")
                with w.block():
                    w(f"qi = owned * Int32({br}) + coord[r, 0][0]")
                    w("total = Float32(0)")
                    w("for c in cutlass.range_constexpr(col_count):")
                    with w.block():
                        w("row, channel = coord[r, c]")
                        if out_bf16:
                            w("o_val = _as_bf16(so)[row, channel].to(Float32).to(Float16).to(Float32)")
                        else:
                            w("o_val = Float32(so[row, channel])")
                        w("total += o_val * Float32(sd[row, channel])")
                    w("row_delta[r] = _quad_sum(total)")
                    w("row_lse[r] = row_lse[r] * Float32(LOG2_E)")
                    w("if qi < seq and tid % Int32(4) == Int32(0):")
                    with w.block():
                        w("delta_v[bh, qi] = row_delta[r]")
                _emit_ld("v", "sc", "loops - Int32(1)", fqkv)
                w("cute.arch.cp_async_commit_group()")
                _emit_ld("k", "sb", "loops - Int32(1)", fqkv)
                w("cute.arch.cp_async_commit_group()")
                w("for iteration in cutlass.range(iterations):")
                with w.block():
                    w("kb = loops - iteration - Int32(1)")
                    w("more = iteration + Int32(1) < iterations")
                    w("cute.arch.cp_async_wait_group(1)")
                    if v_bf16:
                        w("cute.arch.barrier()")
                        w("_finish_tile_2d(True, sc, Float32(1.0))")
                    w("cute.arch.barrier()")
                    w(f"dp = _product(rdo, sc, tile_shape, {acc_s!r}, mma16, mma32)")
                    w("if not allow_racy:")
                    with w.block():
                        w("cute.arch.barrier()")
                    w("if more:")
                    with w.block():
                        _emit_ld("v", "sc", "kb - Int32(1)", fqkv)
                    w("cute.arch.cp_async_commit_group()")
                    w("cute.arch.cp_async_wait_group(1)")
                    if k_bf16:
                        w("cute.arch.barrier()")
                        w("_finish_tile_2d(True, sb, Float32(1.0))")
                    w("cute.arch.barrier()")
                    w(f"scores = _product(rq, sb, tile_shape, {acc_s!r}, mma16, mma32)")
                    w("s = _mn_view(scores)")
                    w(f"edge = (kb + Int32(1)) * Int32(64) > owned * Int32({br}) or (owned + Int32(1)) * Int32({br}) > seq")
                    if masked:
                        w("edge = edge or (kb * Int32(64) < lo_last)")
                    w("for r in cutlass.range_constexpr(row_count):")
                    with w.block():
                        w("for c in cutlass.range_constexpr(col_count):")
                        with w.block():
                            w("value = s[r, c] * log2_scale")
                            w("if edge:")
                            with w.block():
                                w(f"if kb * Int32(64) + coord[r, c][1] > owned * Int32({br}) + coord[r, c][0] or owned * Int32({br}) + coord[r, c][0] >= seq:")
                                with w.block():
                                    w("value = -Float32.inf")
                                if masked:
                                    w("if kb * Int32(64) + coord[r, c][1] < row_lo[r]:")
                                    with w.block():
                                        w("value = -Float32.inf")
                            w("s[r, c] = value")
                    w("d = _mn_view(dp)")
                    w("for r in cutlass.range_constexpr(row_count):")
                    with w.block():
                        w("values = cute.math.exp2(s[r, None].load() - row_lse[r], fastmath=True)")
                        w("s[r, None] = values * (d[r, None].load() - row_delta[r])")
                    w(f"tile = _product(_as_a(scores), _transposed(sb), tile_shape, {acc_o!r}, mma16, mma32, b_transpose=True)")
                    w("acc.store(acc.load() + tile.load())")
                    w("if not allow_racy:")
                    with w.block():
                        w("cute.arch.barrier()")
                    w("if more:")
                    with w.block():
                        _emit_ld("k", "sb", "kb - Int32(1)", fqkv)
                    w("cute.arch.cp_async_commit_group()")
                w("cute.arch.cp_async_wait_group(0)")
                if has_qk_rstd:
                    w(f"_qk_norm_vjp_2d(acc, sa, mma32, qk_rstd_v, batch, seq, head, owned, {br})")
                w(f"_finalize(acc, mma32, owned, seq, sc_val * gf_val, {has_rope!r}, {'cos_v' if has_rope else 'None'}, {'sin_v' if has_rope else 'None'})")
                if has_dq:
                    w(f"_store_head_2d(acc, dq, batch, seq, head, owned, mma32, {br})")
                if has_mx:
                    w("stage = _as_bf16(sb)")
                    w("_stage_bf16(acc, stage, mma32)")
                    w("cute.arch.barrier()")
                    w("_quantize_stage(stage, True, mx_qr_v, mx_sfr, True, mx_qc_v, mx_sfc, batch * seq + owned * Int32(64), head * Int32(64))")
                if has_o_col:
                    w("_quantize_stage(_as_bf16(so), False, None, None, True, o_qc_v, o_sc, batch * seq + owned * Int32(64), head * Int32(64))")

            elif mode == "dkdv":
                has_dkdv = spec.get("has_dkdv", True)
                has_rope = spec.get("has_rope", False)
                has_mx = spec.get("has_mx", False)
                has_dv_gain = spec.get("has_dv_gain", False)
                has_qk_rstd = spec.get("has_qk_rstd", False)
                w("acc_v = cute.make_fragment_like(acc, Float32)")
                w("acc_v.fill(0)")
                _emit_ld("k", "sa", "owned", fqkv)
                _emit_ld("v", "sd", "owned", fqkv)
                w("cute.arch.cp_async_commit_group()")
                w("cute.arch.cp_async_wait_group(0)")
                if k_bf16 or v_bf16:
                    w("cute.arch.barrier()")
                    if k_bf16:
                        w("_finish_tile_2d(True, sa, Float32(1.0))")
                    if v_bf16:
                        w("_finish_tile_2d(True, sd, Float32(1.0))")
                w("cute.arch.barrier()")
                w("rk = _load_a(sa, mma32)")
                w("rv = _load_a(sd, mma32)")
                w("col_lse = cute.make_rmem_tensor((col_count,), Float32)")
                w("col_delta = cute.make_rmem_tensor((col_count,), Float32)")
                w("bh = batch * heads + head")
                w("q_end = cute.ceil_div(seq, 64)")
                if masked:
                    w(f"hi_pos = {_emit_hi_expr('cutlass.min(owned * Int32(64) + Int32(63), seq - Int32(1))')}")
                    w("q_end = hi_pos // Int32(64) + Int32(1)")
                    w("col_lo = cute.make_rmem_tensor((col_count,), Int32)")
                w("for qb in cutlass.range(owned, q_end):")
                with w.block():
                    _emit_ld("q", "sb", "qb", fqkv)
                    _emit_ld_reg("do", "sc", "qb", "inv_gf_val", fo)
                    w("cute.arch.cp_async_commit_group()")
                    w("for c in cutlass.range_constexpr(col_count):")
                    with w.block():
                        w("qj = qb * Int32(64) + coord[0, c][1]")
                        w("col_lse[c] = Float32(0)")
                        w("col_delta[c] = Float32(0)")
                        if masked:
                            w("col_lo[c] = Int32(0)")
                        w("if qj < seq:")
                        with w.block():
                            w("col_lse[c] = lse_v[bh, qj] * Float32(LOG2_E)")
                            w("col_delta[c] = delta_v[bh, qj]")
                            if masked:
                                w(f"col_lo[c] = {_emit_lo_expr('qj')}")
                    w("cute.arch.cp_async_wait_group(0)")
                    if q_bf16:
                        w("cute.arch.barrier()")
                        w("_finish_tile_2d(True, sb, Float32(1.0))")
                    w("cute.arch.barrier()")
                    w(f"st = _product(rk, sb, tile_shape, {acc_s!r}, mma16, mma32)")
                    w(f"dpt = _product(rv, sc, tile_shape, {acc_s!r}, mma16, mma32)")
                    w("s, d = _mn_view(st), _mn_view(dpt)")
                    w("edge = qb == owned or (qb + Int32(1)) * Int32(64) > seq")
                    if masked:
                        w(f"lo_qb = {_emit_lo_expr('cutlass.min(qb * Int32(64) + Int32(63), seq - Int32(1))')}")
                        w("edge = edge or (owned * Int32(64) < lo_qb)")
                    w("for r in cutlass.range_constexpr(row_count):")
                    with w.block():
                        w("for c in cutlass.range_constexpr(col_count):")
                        with w.block():
                            w("value = s[r, c] * log2_scale - col_lse[c]")
                            w("if edge:")
                            with w.block():
                                w("if owned * Int32(64) + coord[r, c][0] > qb * Int32(64) + coord[r, c][1] or qb * Int32(64) + coord[r, c][1] >= seq:")
                                with w.block():
                                    w("value = -Float32.inf")
                                if masked:
                                    w("if owned * Int32(64) + coord[r, c][0] < col_lo[c]:")
                                    with w.block():
                                        w("value = -Float32.inf")
                            w("p = cute.math.exp2(value, fastmath=True)")
                            w("s[r, c] = p")
                            w("d[r, c] = p * (d[r, c] - col_delta[c])")
                    w(f"tile_v = _product(_as_a(st), _transposed(sc), tile_shape, {acc_o!r}, mma16, mma32, b_transpose=True)")
                    w("acc_v.store(acc_v.load() + tile_v.load())")
                    w(f"tile_k = _product(_as_a(dpt), _transposed(sb), tile_shape, {acc_o!r}, mma16, mma32, b_transpose=True)")
                    w("acc.store(acc.load() + tile_k.load())")
                    w("if not allow_racy:")
                    with w.block():
                        w("cute.arch.barrier()")
                if has_qk_rstd:
                    w("_qk_norm_vjp_2d(acc, sa, mma32, qk_rstd_v, batch, seq, heads + head, owned, 64)")
                w(f"_finalize(acc, mma32, owned, seq, sc_val * gf_val, {has_rope!r}, {'cos_v' if has_rope else 'None'}, {'sin_v' if has_rope else 'None'})")
                w("_finalize(acc_v, mma32, owned, seq, gf_val, False, None, None)")
                if has_dkdv:
                    w("_store_head_2d(acc, dk_v, batch, seq, head, owned, mma32, 64)")
                    w("_store_head_2d(acc_v, dv_v, batch, seq, head, owned, mma32, 64)")
                if has_mx:
                    if has_dv_gain:
                        w("acc_v.store(acc_v.load() * dv_gain[0])")
                    w("stage_k, stage_v = _as_bf16(sb), _as_bf16(sc)")
                    w("_stage_bf16(acc, stage_k, mma32)")
                    w("_stage_bf16(acc_v, stage_v, mma32)")
                    w("cute.arch.barrier()")
                    w("m0 = batch * seq + owned * Int32(64)")
                    w("_quantize_stage(stage_k, True, mx_qr_v, mx_sfr, True, mx_qc_v, mx_sfc, m0, (heads + head) * Int32(64))")
                    w("_quantize_stage(stage_v, True, mx_qr_v, mx_sfr, True, mx_qc_v, mx_sfc, m0, (Int32(2) * heads + head) * Int32(64))")
        w("")
        w("@cute.jit")
        w(f"def host({params_str}, stream: cuda.CUstream):")
        with w.block():
            w("mma16 = cute.make_tiled_mma(warp.MmaF16BF16Op(Float16, Float16, (16, 8, 16)), (4, 1, 1), permutation_mnk=(64, 16, 16))")
            w("mma32 = cute.make_tiled_mma(warp.MmaF16BF16Op(Float16, Float32, (16, 8, 16)), (4, 1, 1), permutation_mnk=(64, 16, 16))")
            w(f"kernel({args_str}, mma16, mma32).launch(grid=(cute.ceil_div(t_len, {rows}), batch_size, h_q), block=(128, 1, 1), stream=stream)")
        w("")
        w("return host")
    w("")
