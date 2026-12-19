# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared device helpers and static views for SM100/SM103 ``tcgen05`` low-precision attention."""
from __future__ import annotations

from typing import Any

from ....base import dt
from ...attn_lowp_common import (
    emit_load_tile_2d_body,
    emit_lowp_dynamic_views,
    emit_lowp_mx_static_views,
)

LOG2_E_F32 = 1.4426950408889634
LN2_F32 = 0.6931471805599453


def _emit_device_helpers(w, *, mode: str, spec: dict[str, Any], kv_stages: int = 4) -> None:
    """Emit shared CuTe DSL device helpers for SM100 tcgen05 low-precision attention."""
    has_mx_row = spec.get("has_mx_row", False)
    has_mx = spec.get("has_mx", False)
    has_o_col = spec.get("has_o_col", False)
    has_qk_rstd = spec.get("has_qk_rstd", False)
    has_rope = spec.get("has_rope", False)
    need_mx = has_mx_row or has_mx or has_o_col
    need_col_mx = has_mx or has_o_col

    w("import cutlass.pipeline as pipeline")
    w("import cutlass.utils as utils")
    w("import cutlass.utils.blackwell_helpers as bh")
    w("from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint8, Uint32")
    w("from cutlass.cute.nvgpu import cpasync, tcgen05")
    w("")
    w(f"LOG2_E = {LOG2_E_F32!r}")
    w(f"LN2 = {LN2_F32!r}")
    w("_FLT_MAX = Float32(3.4028234663852886e+38)")
    w("BM = 128")
    w("BN = 64")
    w("BD = 64")
    w(f"KV_STAGES = {kv_stages}")
    w("")
    if mode != "forward":
        w("@cute.jit")
        w("def _cvt_f16x2(lo: Float32, hi: Float32) -> Uint32:")
        with w.block():
            # PTX ISA: cvt.rn.f16x2.f32 d, a, b -> d[31:16] = f16(a), d[15:0] = f16(b)
            w("return cute.arch.inline_ptx('cvt.rn.f16x2.f32 {$w0}, {$r1}, {$r0};', write_only_types=[Uint32], read_only_args=[lo, hi], has_side_effects=False)")
        w("")
        w("@cute.jit")
        w("def _cvt_bf16x2(lo: Float32, hi: Float32) -> Uint32:")
        with w.block():
            # PTX ISA: cvt.rn.bf16x2.f32 d, a, b -> d[31:16] = bf16(a), d[15:0] = bf16(b)
            w("return cute.arch.inline_ptx('cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};', write_only_types=[Uint32], read_only_args=[lo, hi], has_side_effects=False)")
        w("")

    # 128-thread cp.async G2S loader for unscaled Float16 2-D strided head tiles
    w("@cute.jit")
    w("def _load_tile_cp_2d(source: cute.Tensor, destination: cute.Tensor, batch: Int32, seq: Int32, head: Int32, block: Int32, ltid: Int32, atom_g2s, rows: cutlass.Constexpr, fixed_stride: cutlass.Constexpr = 0):")
    with w.block():
        emit_load_tile_2d_body(w, kind="cp", tid_var="ltid")
    w("")

    # 128-thread vectorized register loader -> FP32 scale -> Float16 SMEM store (BF16 inputs or scaled dO)
    w("@cute.jit")
    w("def _load_tile_reg_2d(source: cute.Tensor, destination: cute.Tensor, batch: Int32, seq: Int32, head: Int32, block: Int32, ltid: Int32, factor: Float32, do_scale: cutlass.Constexpr, rows: cutlass.Constexpr, fixed_stride: cutlass.Constexpr = 0):")
    with w.block():
        emit_load_tile_2d_body(w, kind="reg_scale", tid_var="ltid", const_do_scale=True)
    w("")

    if mode == "dq_saved":
        # Raw 16-bit (BFloat16 or Float16) loader for `out` staging into temporary SMEM
        w("@cute.jit")
        w("def _load_tile_raw_2d(source: cute.Tensor, destination: cute.Tensor, batch: Int32, seq: Int32, head: Int32, block: Int32, ltid: Int32, rows: cutlass.Constexpr, fixed_stride: cutlass.Constexpr = 0):")
        with w.block():
            emit_load_tile_2d_body(w, kind="raw", tid_var="ltid")
        w("")

    if mode == "forward":
        # Vectorized 128-bit single-row store (1 thread = 1 full 64-elem row)
        w("@cute.jit")
        w("def _store_row_2d(acc_row: cute.Tensor, output: cute.Tensor, batch_base: Int32, pos: Int32, seq: Int32, head: Int32, fixed_stride: cutlass.Constexpr = 0):")
        with w.block():
            w("if pos < seq:")
            with w.block():
                w("out_base = output.iterator.toint()")
                w("col_off = head * Int32(64)")
                w("r_out = cute.make_rmem_tensor((8,), output.element_type)")
                w("for v in cutlass.range_constexpr(8):")
                with w.block():
                    w("for j in cutlass.range_constexpr(8):")
                    with w.block():
                        w("r_out[j] = output.element_type(acc_row[v * 8 + j])")
                    w("if cutlass.const_expr(fixed_stride > 0):")
                    with w.block():
                        w("elem_off = Int64((batch_base + pos) * Int32(fixed_stride) + col_off + Int32(v * 8))")
                    w("else:")
                    with w.block():
                        w("elem_off = Int64(batch_base + pos) * Int64(output.stride[0]) + Int64(col_off + Int32(v * 8))")
                    w("g_p = cute.make_ptr(output.element_type, out_base + elem_off * Int64(2), cute.AddressSpace.gmem, assumed_align=16)")
                    w("cute.autovec_copy(r_out, cute.make_tensor(g_p, cute.make_layout((8,))))")
        w("")
    else:
        # Packed 128-bit single-row SMEM stager for 16-bit TMA S2G / col-MX8 (1 thread = 1 full 64-elem row)
        w("@cute.jit")
        w("def _stage_row_16(acc_row: cute.Tensor, stage: cute.Tensor, tidx: Int32, pos: Int32, seq: Int32, is_bf16: cutlass.Constexpr):")
        with w.block():
            w("r_u32 = cute.make_rmem_tensor((4,), Uint32)")
            w("if cutlass.const_expr(is_bf16):")
            with w.block():
                w("r_16 = cute.recast_tensor(r_u32, BFloat16)")
            w("else:")
            with w.block():
                w("r_16 = cute.recast_tensor(r_u32, Float16)")
            w("if pos < seq:")
            with w.block():
                w("for v in cutlass.range_constexpr(8):")
                with w.block():
                    w("for j2 in cutlass.range_constexpr(4):")
                    with w.block():
                        w("if cutlass.const_expr(is_bf16):")
                        with w.block():
                            w("r_u32[j2] = _cvt_bf16x2(acc_row[v * 8 + j2 * 2], acc_row[v * 8 + j2 * 2 + 1])")
                        w("else:")
                        with w.block():
                            w("r_u32[j2] = _cvt_f16x2(acc_row[v * 8 + j2 * 2], acc_row[v * 8 + j2 * 2 + 1])")
                    w("s_v = cute.local_tile(stage[tidx, None], (8,), (Int32(v),))")
                    w("cute.autovec_copy(r_16, s_v)")
            w("else:")
            with w.block():
                w("r_u32.fill(Uint32(0))")
                w("for v in cutlass.range_constexpr(8):")
                with w.block():
                    w("s_v = cute.local_tile(stage[tidx, None], (8,), (Int32(v),))")
                    w("cute.autovec_copy(r_16, s_v)")
        w("")

    if mode != "forward":
        # Finalize scale + optional inverse RoPE on 1-thread-per-row 64-elem vector using packed f32x2
        w("@cute.jit")
        w("def _finalize_row(acc_row: cute.Tensor, pos: Int32, seq: Int32, factor: Float32, has_rope: cutlass.Constexpr, cos, sin):")
        with w.block():
            w("fac_pair = (factor, factor)")
            w("if cutlass.const_expr(not has_rope):")
            with w.block():
                w("for d2 in cutlass.range_constexpr(32):")
                with w.block():
                    w("acc_row[d2 * 2], acc_row[d2 * 2 + 1] = cute.arch.mul_packed_f32x2((acc_row[d2 * 2], acc_row[d2 * 2 + 1]), fac_pair)")
            w("else:")
            with w.block():
                w("if pos < seq:")
                with w.block():
                    w("r_c = cute.make_rmem_tensor((4,), Float32)")
                    w("r_s = cute.make_rmem_tensor((4,), Float32)")
                    w("cos_row_p = cos.iterator.toint() + Int64(pos) * Int64(cos.stride[0]) * Int64(4)")
                    w("sin_row_p = sin.iterator.toint() + Int64(pos) * Int64(sin.stride[0]) * Int64(4)")
                    w("for g in cutlass.range_constexpr(8):")
                    with w.block():
                        w("g_c = cute.make_tensor(cute.make_ptr(Float32, cos_row_p + Int64(g * 16), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((4,)))")
                        w("g_s = cute.make_tensor(cute.make_ptr(Float32, sin_row_p + Int64(g * 16), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((4,)))")
                        w("cute.autovec_copy(g_c, r_c)")
                        w("cute.autovec_copy(g_s, r_s)")
                        w("for j in cutlass.range_constexpr(4):")
                        with w.block():
                            w("even, odd = cute.arch.mul_packed_f32x2((acc_row[(g * 4 + j) * 2], acc_row[(g * 4 + j) * 2 + 1]), fac_pair)")
                            w("c = r_c[j]")
                            w("sn = r_s[j]")
                            w("ce, co = cute.arch.mul_packed_f32x2((c, c), (even, odd))")
                            w("acc_row[(g * 4 + j) * 2], acc_row[(g * 4 + j) * 2 + 1] = cute.arch.fma_packed_f32x2((sn, -sn), (odd, even), (ce, co))")
                w("else:")
                with w.block():
                    w("for d2 in cutlass.range_constexpr(32):")
                    with w.block():
                        w("acc_row[d2 * 2], acc_row[d2 * 2 + 1] = cute.arch.mul_packed_f32x2((acc_row[d2 * 2], acc_row[d2 * 2 + 1]), fac_pair)")
        w("")

    if has_qk_rstd:
        # Single-thread 64-elem QK-norm VJP using 8x LDS.128 + packed f32x2 FMA/MUL
        w("@cute.jit")
        w("def _qk_norm_vjp_row(acc_row: cute.Tensor, tile: cute.Tensor, qk_rstd: cute.Tensor, batch_base: Int32, pos: Int32, seq: Int32, column: Int32, tidx: Int32):")
        with w.block():
            w("tot0 = Float32(0.0)")
            w("tot1 = Float32(0.0)")
            w("r_t = cute.make_rmem_tensor((8,), tile.element_type)")
            w("for v in cutlass.range_constexpr(8):")
            with w.block():
                w("s_v = cute.local_tile(tile[tidx, None], (8,), (Int32(v),))")
                w("cute.autovec_copy(s_v, r_t)")
                w("for j2 in cutlass.range_constexpr(4):")
                with w.block():
                    w("t0 = Float32(r_t[j2 * 2])")
                    w("t1 = Float32(r_t[j2 * 2 + 1])")
                    w("tot0, tot1 = cute.arch.fma_packed_f32x2((acc_row[v * 8 + j2 * 2], acc_row[v * 8 + j2 * 2 + 1]), (t0, t1), (tot0, tot1))")
            w("nmean = -(tot0 + tot1) * Float32(1.0 / 64.0)")
            w("nmean_pair = (nmean, nmean)")
            w("r_std = Float32(0.0)")
            w("if pos < seq:")
            with w.block():
                w("r_std = qk_rstd[batch_base + pos, column]")
            w("rstd_pair = (r_std, r_std)")
            w("for v in cutlass.range_constexpr(8):")
            with w.block():
                w("s_v = cute.local_tile(tile[tidx, None], (8,), (Int32(v),))")
                w("cute.autovec_copy(s_v, r_t)")
                w("for j2 in cutlass.range_constexpr(4):")
                with w.block():
                    w("t0 = Float32(r_t[j2 * 2])")
                    w("t1 = Float32(r_t[j2 * 2 + 1])")
                    w("d0, d1 = cute.arch.fma_packed_f32x2((t0, t1), nmean_pair, (acc_row[v * 8 + j2 * 2], acc_row[v * 8 + j2 * 2 + 1]))")
                    w("acc_row[v * 8 + j2 * 2], acc_row[v * 8 + j2 * 2 + 1] = cute.arch.mul_packed_f32x2((d0, d1), rstd_pair)")
        w("")

    if need_mx:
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

    if mode == "forward" and has_mx_row:
        # Direct register MX8 row quantization (rounded via BFloat16 to match SM120 staging bit-for-bit)
        w("@cute.jit")
        w("def _quantize_row_reg(acc_row: cute.Tensor, q_row: cute.Tensor, sf_row: cute.Tensor, batch_base: Int32, pos: Int32, seq: Int32, col0: Int32):")
        with w.block():
            w("if pos < seq:")
            with w.block():
                w("dtype = cutlass.Float8E4M3FN")
                w("rk_row = (q_row.shape[1] // 32 + 3) // 4")
                w("tAmax = cute.make_rmem_tensor(cute.make_layout(1), Float32)")
                w("tSF = cute.make_rmem_tensor(cute.make_layout(1), cutlass.Float8E8M0FNU)")
                w("tScale = cute.make_rmem_tensor(cute.make_layout(1), Float32)")
                w("values = cute.make_rmem_tensor((32,), Float32)")
                w("codes = cute.make_rmem_tensor((32,), dtype)")
                w("q_base = q_row.iterator.toint()")
                w("q_s0 = Int64(q_row.stride[0])")
                w("mn = batch_base + pos")
                w("for blk in cutlass.range_constexpr(2):")
                with w.block():
                    w("amax = Float32(0.0)")
                    w("for j in cutlass.range_constexpr(32):")
                    with w.block():
                        w("v = Float32(BFloat16(acc_row[blk * 32 + j]))")
                        w("values[j] = v")
                        w("amax = cute.arch.fmax(amax, cute.math.absf(v), nan=True)")
                    w("tAmax[0] = amax")
                    w("_mx_sf_e4m3(tAmax, tSF, tScale)")
                    w("for j in cutlass.range_constexpr(32):")
                    with w.block():
                        w("codes[j] = dtype(values[j] * tScale[0])")
                    w("g_p = cute.make_ptr(dtype, q_base + Int64(mn) * q_s0 + Int64(col0 + Int32(blk * 32)), cute.AddressSpace.gmem, assumed_align=16)")
                    w("cute.autovec_copy(codes, cute.make_tensor(g_p, cute.make_layout((32,))))")
                    w("sf_row[_scale_offset(mn, col0 // Int32(32) + Int32(blk), rk_row)] = cute.recast_tensor(tSF, Uint8)[0]")
        w("")

    if mode != "forward" and has_mx:
        # Fused packed BF16 rounding + optional BF16 SMEM staging + row MX8 SMEM staging (for TMA S2G)
        w("@cute.jit")
        w("def _quantize_row_tma(acc_row: cute.Tensor, stage_qr: cute.Tensor, sf_row: cute.Tensor, rk_row: Int32, batch_base: Int32, pos: Int32, seq: Int32, col0: Int32, tidx: Int32, stage_bf16, do_stage_bf16: cutlass.Constexpr):")
        with w.block():
            w("dtype = cutlass.Float8E4M3FN")
            w("r_u32 = cute.make_rmem_tensor((4,), Uint32)")
            w("r_bf = cute.recast_tensor(r_u32, BFloat16)")
            w("if pos < seq:")
            with w.block():
                w("tAmax = cute.make_rmem_tensor(cute.make_layout(1), Float32)")
                w("tSF = cute.make_rmem_tensor(cute.make_layout(1), cutlass.Float8E8M0FNU)")
                w("tScale = cute.make_rmem_tensor(cute.make_layout(1), Float32)")
                w("values = cute.make_rmem_tensor((32,), Float32)")
                w("codes = cute.make_rmem_tensor((32,), dtype)")
                w("codes_u8 = cute.recast_tensor(codes, Uint8)")
                w("mn = batch_base + pos")
                w("for blk in cutlass.range_constexpr(2):")
                with w.block():
                    w("amax = Float32(0.0)")
                    w("for v in cutlass.range_constexpr(4):")
                    with w.block():
                        w("for j2 in cutlass.range_constexpr(4):")
                        with w.block():
                            w("r_u32[j2] = _cvt_bf16x2(acc_row[blk * 32 + v * 8 + j2 * 2], acc_row[blk * 32 + v * 8 + j2 * 2 + 1])")
                        w("if cutlass.const_expr(do_stage_bf16):")
                        with w.block():
                            w("s_bf = cute.local_tile(stage_bf16[tidx, None], (8,), (Int32(blk * 4 + v),))")
                            w("cute.autovec_copy(r_bf, s_bf)")
                        w("for j in cutlass.range_constexpr(8):")
                        with w.block():
                            w("vf = r_bf[j].to(Float32)")
                            w("values[v * 8 + j] = vf")
                            w("amax = cute.arch.fmax(amax, cute.math.absf(vf), nan=True)")
                    w("tAmax[0] = amax")
                    w("_mx_sf_e4m3(tAmax, tSF, tScale)")
                    w("sc_pair = (tScale[0], tScale[0])")
                    w("for j2 in cutlass.range_constexpr(16):")
                    with w.block():
                        w("q0, q1 = cute.arch.mul_packed_f32x2((values[j2 * 2], values[j2 * 2 + 1]), sc_pair)")
                        w("codes[j2 * 2] = dtype(q0)")
                        w("codes[j2 * 2 + 1] = dtype(q1)")
                    w("for c16 in cutlass.range_constexpr(2):")
                    with w.block():
                        w("s_qr = cute.local_tile(stage_qr[tidx, None], (16,), (Int32(blk * 2 + c16),))")
                        w("cute.autovec_copy(cute.local_tile(codes_u8, (16,), (Int32(c16),)), s_qr)")
                    w("sf_row[_scale_offset(mn, col0 // Int32(32) + Int32(blk), rk_row)] = cute.recast_tensor(tSF, Uint8)[0]")
            w("else:")
            with w.block():
                w("if cutlass.const_expr(do_stage_bf16):")
                with w.block():
                    w("r_u32.fill(Uint32(0))")
                    w("for v in cutlass.range_constexpr(8):")
                    with w.block():
                        w("s_bf = cute.local_tile(stage_bf16[tidx, None], (8,), (Int32(v),))")
                        w("cute.autovec_copy(r_bf, s_bf)")
        w("")

    if need_col_mx:
        # Vectorized column MX8 quantization over a (128, 64) BF16 SMEM tile using 128 epilogue threads:
        # Each warp owns one 32-row x 64-col block; 4 lane-groups (q_lane = lane >> 3) share 8 adjacent
        # columns (cg = lane & 7) via warp butterfly max (offsets 8, 16), writing packed f32x2 FP8 codes
        # into SW64 SMEM (8x STS.64) for hardware-coalesced 4D TMA S2G (UTMASTG).
        w("@cute.jit")
        w("def _quantize_col_stage_128_tma(stage: cute.Tensor, stage_qc: cute.Tensor, sf_col: cute.Tensor, rk_col: Int32, batch_base: Int32, owned: Int32, seq: Int32, col0: Int32, tidx: Int32):")
        with w.block():
            w("dtype = cutlass.Float8E4M3FN")
            w("rb = tidx >> Int32(5)")
            w("lane = tidx & Int32(31)")
            w("cg = lane & Int32(7)")
            w("q_lane = lane >> Int32(3)")
            w("row_blk_start = owned * Int32(128) + rb * Int32(32)")
            w("if row_blk_start < seq:")
            with w.block():
                w("am = cute.make_rmem_tensor((8,), Float32)")
                w("am.fill(Float32(0.0))")
                w("r_bf = cute.make_rmem_tensor((8,), BFloat16)")
                w("s_row0 = rb * Int32(32) + q_lane * Int32(8)")
                w("for cr in cutlass.range_constexpr(8):")
                with w.block():
                    w("s_v = cute.local_tile(stage[s_row0 + Int32(cr), None], (8,), (cg,))")
                    w("cute.autovec_copy(s_v, r_bf)")
                    w("for e in cutlass.range_constexpr(8):")
                    with w.block():
                        w("am[e] = cute.arch.fmax(am[e], cute.math.absf(r_bf[e].to(Float32)), nan=True)")
                w("for e in cutlass.range_constexpr(8):")
                with w.block():
                    w("am[e] = cute.arch.fmax(am[e], cute.arch.shuffle_sync_bfly(am[e], offset=8), nan=True)")
                    w("am[e] = cute.arch.fmax(am[e], cute.arch.shuffle_sync_bfly(am[e], offset=16), nan=True)")
                w("tAmax = cute.make_rmem_tensor(cute.make_layout(1), Float32)")
                w("tSF = cute.make_rmem_tensor(cute.make_layout(1), cutlass.Float8E8M0FNU)")
                w("tScale = cute.make_rmem_tensor(cute.make_layout(1), Float32)")
                w("rs = cute.make_rmem_tensor((8,), Float32)")
                w("kb_sf = (batch_base + row_blk_start) // Int32(32)")
                w("col_g = col0 + (cg << Int32(3))")
                w("for e in cutlass.range_constexpr(8):")
                with w.block():
                    w("tAmax[0] = am[e]")
                    w("_mx_sf_e4m3(tAmax, tSF, tScale)")
                    w("rs[e] = tScale[0]")
                    w("if q_lane == Int32(0):")
                    with w.block():
                        w("sf_col[_scale_offset(col_g + Int32(e), kb_sf, rk_col)] = cute.recast_tensor(tSF, Uint8)[0]")
                w("r_q = cute.make_rmem_tensor((8,), dtype)")
                w("r_q_u8 = cute.recast_tensor(r_q, Uint8)")
                w("for cr in cutlass.range_constexpr(8):")
                with w.block():
                    w("s_v = cute.local_tile(stage[s_row0 + Int32(cr), None], (8,), (cg,))")
                    w("cute.autovec_copy(s_v, r_bf)")
                    w("for e2 in cutlass.range_constexpr(4):")
                    with w.block():
                        w("q0, q1 = cute.arch.mul_packed_f32x2((r_bf[e2 * 2].to(Float32), r_bf[e2 * 2 + 1].to(Float32)), (rs[e2 * 2], rs[e2 * 2 + 1]))")
                        w("r_q[e2 * 2] = dtype(q0)")
                        w("r_q[e2 * 2 + 1] = dtype(q1)")
                    w("s_qc = cute.local_tile(stage_qc[s_row0 + Int32(cr), None], (8,), (cg,))")
                    w("cute.autovec_copy(r_q_u8, s_qc)")
        w("")


def _emit_static_views(w, *, mode: str, spec: dict[str, Any]) -> None:
    """Emit static-stride tensor views when fixed_t/fixed_h/strides are pinned, else pass through."""
    ft = spec.get("fixed_t")
    fh = spec.get("fixed_h")
    fqkv = spec.get("fixed_qkv_stride", 0)
    fo = spec.get("fixed_o_stride", 0)
    frstd = spec.get("fixed_rstd_stride", 0)
    has_bounds = spec.get("has_bounds", False)
    use_fixed = ft is not None and fh is not None and fqkv > 0 and fo > 0

    if use_fixed:
        w(f"lse_v = cute.make_tensor(cute.make_ptr(Float32, lse.iterator.toint(), cute.AddressSpace.gmem, assumed_align=4), cute.make_layout((batch_size * {fh}, {ft}), stride=({ft}, 1)))")
        if mode != "forward":
            w(f"delta_v = cute.make_tensor(cute.make_ptr(Float32, delta.iterator.toint(), cute.AddressSpace.gmem, assumed_align=4), cute.make_layout((batch_size * {fh}, {ft}), stride=({ft}, 1)))")
        if has_bounds:
            w(f"bounds_v = cute.make_tensor(cute.make_ptr(Int32, bounds.iterator.toint(), cute.AddressSpace.gmem, assumed_align=4), cute.make_layout((batch_size * {ft}, 2), stride=(2, 1)))")
        if spec.get("has_qk_rstd") and frstd:
            w(f"qk_rstd_v = cute.make_tensor(cute.make_ptr(Float32, qk_rstd.iterator.toint(), cute.AddressSpace.gmem, assumed_align=4), cute.make_layout((batch_size * {ft}, {2 * fh}), stride=({frstd}, 1)))")
        elif spec.get("has_qk_rstd"):
            w("qk_rstd_v = qk_rstd")
        if spec.get("has_rope"):
            w(f"cos_v = cute.make_tensor(cute.make_ptr(Float32, cos.iterator.toint(), cute.AddressSpace.gmem, assumed_align=4), cute.make_layout(({ft}, 32), stride=(32, 1)))")
            w(f"sin_v = cute.make_tensor(cute.make_ptr(Float32, sin.iterator.toint(), cute.AddressSpace.gmem, assumed_align=4), cute.make_layout(({ft}, 32), stride=(32, 1)))")
        if mode == "forward":
            out_ct = "BFloat16" if spec["out_dt"] == dt.bf16 else "Float16"
            w(f"out_v = cute.make_tensor(cute.make_ptr({out_ct}, out.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((batch_size * {ft}, {fo}), stride=({fo}, 1)))")
        if mode == "dq_saved" and spec.get("has_dq"):
            dq_ct = "BFloat16" if spec["dq_dt"] == dt.bf16 else "Float16"
            w(f"dq_v = cute.make_tensor(cute.make_ptr({dq_ct}, dq.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((batch_size * {ft}, {fo}), stride=({fo}, 1)))")
        if mode == "dkdv" and spec.get("has_dkdv"):
            dk_ct = "BFloat16" if spec["dk_dt"] == dt.bf16 else "Float16"
            dv_ct = "BFloat16" if spec["dv_dt"] == dt.bf16 else "Float16"
            w(f"dk_v = cute.make_tensor(cute.make_ptr({dk_ct}, dk.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((batch_size * {ft}, {fo}), stride=({fo}, 1)))")
            w(f"dv_v = cute.make_tensor(cute.make_ptr({dv_ct}, dv.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((batch_size * {ft}, {fo}), stride=({fo}, 1)))")
        emit_lowp_mx_static_views(w, spec=spec, ft=ft, fo=fo, fqkv=fqkv)
    else:
        emit_lowp_dynamic_views(w, mode=mode, spec=spec, has_bounds=has_bounds, include_dq=True)


def _lo_expr(pos_expr: str, has_bounds: bool, has_win: bool) -> str:
    if has_bounds and has_win:
        return f"cutlass.max(bounds_v[batch_base + ({pos_expr}), 0], ({pos_expr}) - window + Int32(1)) if window > Int32(0) else bounds_v[batch_base + ({pos_expr}), 0]"
    if has_bounds:
        return f"bounds_v[batch_base + ({pos_expr}), 0]"
    if has_win:
        return f"cutlass.max(Int32(0), ({pos_expr}) - window + Int32(1)) if window > Int32(0) else Int32(0)"
    return "Int32(0)"


def _hi_expr(pos_expr: str, has_bounds: bool, has_win: bool) -> str:
    if has_bounds and has_win:
        return f"cutlass.min(seq - Int32(1), cutlass.min(bounds_v[batch_base + ({pos_expr}), 1], ({pos_expr}) + window - Int32(1))) if window > Int32(0) else cutlass.min(seq - Int32(1), bounds_v[batch_base + ({pos_expr}), 1])"
    if has_bounds:
        return f"cutlass.min(seq - Int32(1), bounds_v[batch_base + ({pos_expr}), 1])"
    if has_win:
        return f"cutlass.min(seq - Int32(1), ({pos_expr}) + window - Int32(1)) if window > Int32(0) else (seq - Int32(1))"
    return "seq - Int32(1)"


def _emit_load_call(
    w,
    src_name: str,
    dst_expr: str,
    blk_expr: str,
    *,
    is_bf16: bool,
    scale_expr: str | None,
    rows: int,
    fixed_stride: int,
) -> bool:
    """Emit one 128-thread tile load call. Returns True if cp.async was issued."""
    if (not is_bf16) and (scale_expr is None):
        w(f"_load_tile_cp_2d({src_name}, {dst_expr}, batch, seq, head, {blk_expr}, ltid, atom_g2s, {rows}, {fixed_stride})")
        return True
    fac = scale_expr if scale_expr is not None else "Float32(1.0)"
    do_scale = scale_expr is not None
    w(f"_load_tile_reg_2d({src_name}, {dst_expr}, batch, seq, head, {blk_expr}, ltid, {fac}, {do_scale!r}, {rows}, {fixed_stride})")
    return False


