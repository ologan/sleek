# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL 4.9 (FrontendNext) factories for W4A16, dequant, SMEM GEMV, and multi-linear GEMV.

Covers all 6 decode / dequant kernel families compiled via Layer-2
``sleek._aot.compile_cute_factory_aot`` and loaded via ``sleek._aot.load_aot_cobject``:
  1. ``make_w4a16_linear_kernel`` (NF4 / NVFP4 groupwise W4A16 linear, ``b_tile in {1, 4}``)
  2. ``make_nvfp4_modelopt_dequant_bf16_kernel`` (NVFP4 -> BF16 coalesced dequant, PDL)
  3. ``make_mxfp8_dequant_bf16_kernel`` (MXFP8 -> BF16 coalesced dequant, PDL)
  4. ``make_nvfp4_modelopt_gemv_kernel`` (Tier-1A XOR-swizzled SMEM X-staging, ``wpr in {1,2,4}``,
     ``subwarp in {8,16,32}``, ``b_tile in {1,4,8}``, single-CTA CLC, 0-bit exact parity)
  5. ``make_mxfp8_gemv_kernel`` (Tier-1A SMEM X-staging, SM10x 256-bit ``v8`` loads, single-CTA CLC)
  6. ``make_multi_linear_gemv_kernel`` (heterogeneous BF16 + MXFP8 + NVFP4 64B GPU descriptor GEMV)

Hard invariants:
  - Intentionally omits ``from __future__ import annotations`` for CuTe 4.9.0 FrontendNext.
  - ZERO top-level ``cutlass``, ``cuda``, or ``torch`` imports.
  - ``0 B`` local-memory stack spills, ``max_regs=64`` on SMEM GEMV, ``fence_lint`` & ``pdl_lint`` clean.
"""

from ._cute_ops import _ops


def _smem_x_config(
    bt: int, k_step: int, k_per_lane: int, x_dt: str, *, wpr: int = 1
) -> tuple[bool, int, int, int, int, int]:
    """Return ``(use_smem, bt_stage, tok_bytes, nchunks, swiz_shift, elems_per_chunk)`` for GEMV X-staging."""
    if bt <= 1:
        return False, bt, 0, 0, 0, 0
    if x_dt == "float32" and bt == 8 and wpr > 1:
        return False, bt, 0, 0, 0, 0
    elem_bytes = 4 if x_dt == "float32" else 2
    elems_per_chunk = 16 // elem_bytes
    tok_bytes = k_step * elem_bytes
    nchunks = tok_bytes // 16
    stride_chunks = (k_per_lane * elem_bytes) // 16
    swiz_shift = {1: 0, 2: 1, 4: 2, 8: 3}[stride_chunks]
    if bt == 8:
        max_single_smem = 8192 if x_dt in ("bfloat16", "float16") else 0
    else:
        # Cap single-stage SMEM at 16 KiB for 16-bit bt=4 so wpr=4 (tok_bytes=8192) uses
        # bt_stage=2 (16 KiB -> 5 CTAs/SM -> 1 wave for 256 CTAs instead of 3 CTAs/SM 2-wave tail).
        max_single_smem = 16384 if x_dt in ("bfloat16", "float16") else 32768
    if bt * tok_bytes <= max_single_smem:
        return True, bt, tok_bytes, nchunks, swiz_shift, elems_per_chunk
    if bt == 8 and 4 * tok_bytes <= 32768:
        return True, 4, tok_bytes, nchunks, swiz_shift, elems_per_chunk
    if bt == 4 and 2 * tok_bytes <= 16384:
        return True, 2, tok_bytes, nchunks, swiz_shift, elems_per_chunk
    return False, bt, 0, 0, 0, 0


# ---------------------------------------------------------------------------
# 1. W4A16 Groupwise Decode Linear (NF4 / NVFP4)
# ---------------------------------------------------------------------------


def make_w4a16_linear_kernel(
    *,
    group_size: int = 64,
    fmt: str = "nf4",
    scale_dtype: str = "bfloat16",
    b_tile: int = 1,
):
    """Build CuTe DSL W4A16 groupwise weight-only decode linear factory (``0 B`` spills)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    op = _ops()
    gs = int(group_size)
    gshift = {32: 5, 64: 6, 128: 7}[gs]
    is_nf4 = str(fmt).strip().lower() == "nf4"
    sc_bf16 = str(scale_dtype).strip().lower() == "bfloat16"
    sc_shift = 1 if sc_bf16 else 2
    bt = int(b_tile)

    @cute.kernel
    def _w4a16_kernel(
        x_ptr: cutlass.Uint64,
        w_ptr: cutlass.Uint64,
        sc_ptr: cutlass.Uint64,
        y_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        N: cutlass.Uint32,
        K: cutlass.Uint32,
    ):
        tid_i, _, _ = arch.thread_idx()
        bx_i, by_i, _ = arch.block_idx()
        tid = cutlass.Uint32(tid_i)
        bx = cutlass.Uint32(bx_i)
        by = cutlass.Uint32(by_i)
        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)

        n = (bx << cutlass.Uint32(2)) + warp
        m0 = by * cutlass.Uint32(bt)
        if (n < N) & (m0 < M):
            half_k = K >> cutlass.Uint32(1)
            ngrp = K >> cutlass.Uint32(gshift)
            wrow = w_ptr + cutlass.Uint64(n) * cutlass.Uint64(half_k)
            scrow = sc_ptr + ((cutlass.Uint64(n) * cutlass.Uint64(ngrp)) << cutlass.Uint64(sc_shift))

            xrow0 = x_ptr + ((cutlass.Uint64(m0) * cutlass.Uint64(K)) << cutlass.Uint64(1))
            xstride = cutlass.Uint64(K) << cutlass.Uint64(1)
            p_m1 = cutlass.Uint32(1) if cutlass.const_expr(bt == 1) else cutlass.select_((m0 + cutlass.Uint32(1)) < M, cutlass.Uint32(1), cutlass.Uint32(0))
            p_m2 = cutlass.Uint32(1) if cutlass.const_expr(bt == 1) else cutlass.select_((m0 + cutlass.Uint32(2)) < M, cutlass.Uint32(1), cutlass.Uint32(0))
            p_m3 = cutlass.Uint32(1) if cutlass.const_expr(bt == 1) else cutlass.select_((m0 + cutlass.Uint32(3)) < M, cutlass.Uint32(1), cutlass.Uint32(0))

            acc0 = cutlass.Float32(0.0)
            acc1 = cutlass.Float32(0.0)
            acc2 = cutlass.Float32(0.0)
            acc3 = cutlass.Float32(0.0)

            kidx = lane << cutlass.Uint32(4)
            while kidx < K:
                w0, w1 = op.ld_g_v2_b32(wrow + cutlass.Uint64(kidx >> cutlass.Uint32(1)))
                grp = kidx >> cutlass.Uint32(gshift)
                scp = scrow + (cutlass.Uint64(grp) << cutlass.Uint64(sc_shift))
                if cutlass.const_expr(sc_bf16):
                    f_sc = op.cvt_bf16_u16_to_f32(op.ld_g_u16(scp))
                else:
                    f_sc = op.ld_g_f32(scp)

                ld0 = cutlass.Float32(0.0)
                ld1 = cutlass.Float32(0.0)
                ld2 = cutlass.Float32(0.0)
                ld3 = cutlass.Float32(0.0)

                kbytes = cutlass.Uint64(kidx) << cutlass.Uint64(1)
                for hi in cutlass.range_constexpr(2):
                    wreg = w0 if hi == 0 else w1
                    boff = cutlass.Uint64(hi * 16)
                    if cutlass.const_expr(is_nf4):
                        if cutlass.const_expr(bt == 1):
                            x0_0, x0_1, x0_2, x0_3 = op.ld_g_v4_b32(xrow0 + kbytes + boff)
                            x1_0 = x1_1 = x1_2 = x1_3 = cutlass.Uint32(0)
                            x2_0 = x2_1 = x2_2 = x2_3 = cutlass.Uint32(0)
                            x3_0 = x3_1 = x3_2 = x3_3 = cutlass.Uint32(0)
                        else:
                            x0_0, x0_1, x0_2, x0_3 = op.ld_g_v4_b32(xrow0 + kbytes + boff)
                            x1_0, x1_1, x1_2, x1_3 = op.ld_g_v4_b32_pred_z(xrow0 + xstride + kbytes + boff, p_m1)
                            x2_0, x2_1, x2_2, x2_3 = op.ld_g_v4_b32_pred_z(xrow0 + xstride * cutlass.Uint64(2) + kbytes + boff, p_m2)
                            x3_0, x3_1, x3_2, x3_3 = op.ld_g_v4_b32_pred_z(xrow0 + xstride * cutlass.Uint64(3) + kbytes + boff, p_m3)
                        for pi in cutlass.range_constexpr(4):
                            fw0, fw1 = op.decode_nf4_pair_u32(wreg, pair_idx=pi)
                            xr0 = x0_0 if pi == 0 else (x0_1 if pi == 1 else (x0_2 if pi == 2 else x0_3))
                            xa, xb = op.unpack_bf16x2(xr0)
                            ld0 = op.fma_rn_f32(xa, fw0, ld0)
                            ld0 = op.fma_rn_f32(xb, fw1, ld0)
                            if cutlass.const_expr(bt > 1):
                                xr1 = x1_0 if pi == 0 else (x1_1 if pi == 1 else (x1_2 if pi == 2 else x1_3))
                                xa, xb = op.unpack_bf16x2(xr1)
                                ld1 = op.fma_rn_f32(xa, fw0, ld1)
                                ld1 = op.fma_rn_f32(xb, fw1, ld1)
                                xr2 = x2_0 if pi == 0 else (x2_1 if pi == 1 else (x2_2 if pi == 2 else x2_3))
                                xa, xb = op.unpack_bf16x2(xr2)
                                ld2 = op.fma_rn_f32(xa, fw0, ld2)
                                ld2 = op.fma_rn_f32(xb, fw1, ld2)
                                xr3 = x3_0 if pi == 0 else (x3_1 if pi == 1 else (x3_2 if pi == 2 else x3_3))
                                xa, xb = op.unpack_bf16x2(xr3)
                                ld3 = op.fma_rn_f32(xa, fw0, ld3)
                                ld3 = op.fma_rn_f32(xb, fw1, ld3)
                    else:
                        fw0, fw1, fw2, fw3, fw4, fw5, fw6, fw7 = op.e2m1x8_u32_to_f32x8(wreg)
                        for bi in cutlass.range_constexpr(bt):
                            if cutlass.const_expr(bi == 0):
                                xr0, xr1, xr2, xr3 = op.ld_g_v4_b32(xrow0 + kbytes + boff)
                            elif cutlass.const_expr(bi == 1):
                                xr0, xr1, xr2, xr3 = op.ld_g_v4_b32_pred_z(xrow0 + xstride + kbytes + boff, p_m1)
                            elif cutlass.const_expr(bi == 2):
                                xr0, xr1, xr2, xr3 = op.ld_g_v4_b32_pred_z(
                                    xrow0 + xstride * cutlass.Uint64(2) + kbytes + boff, p_m2
                                )
                            else:
                                xr0, xr1, xr2, xr3 = op.ld_g_v4_b32_pred_z(
                                    xrow0 + xstride * cutlass.Uint64(3) + kbytes + boff, p_m3
                                )
                            xa0, xb0 = op.unpack_bf16x2(xr0)
                            xa1, xb1 = op.unpack_bf16x2(xr1)
                            xa2, xb2 = op.unpack_bf16x2(xr2)
                            xa3, xb3 = op.unpack_bf16x2(xr3)
                            if cutlass.const_expr(bi == 0):
                                ld0 = op.fma_rn_f32(xa0, fw0, ld0)
                                ld0 = op.fma_rn_f32(xb0, fw1, ld0)
                                ld0 = op.fma_rn_f32(xa1, fw2, ld0)
                                ld0 = op.fma_rn_f32(xb1, fw3, ld0)
                                ld0 = op.fma_rn_f32(xa2, fw4, ld0)
                                ld0 = op.fma_rn_f32(xb2, fw5, ld0)
                                ld0 = op.fma_rn_f32(xa3, fw6, ld0)
                                ld0 = op.fma_rn_f32(xb3, fw7, ld0)
                            elif cutlass.const_expr(bi == 1):
                                ld1 = op.fma_rn_f32(xa0, fw0, ld1)
                                ld1 = op.fma_rn_f32(xb0, fw1, ld1)
                                ld1 = op.fma_rn_f32(xa1, fw2, ld1)
                                ld1 = op.fma_rn_f32(xb1, fw3, ld1)
                                ld1 = op.fma_rn_f32(xa2, fw4, ld1)
                                ld1 = op.fma_rn_f32(xb2, fw5, ld1)
                                ld1 = op.fma_rn_f32(xa3, fw6, ld1)
                                ld1 = op.fma_rn_f32(xb3, fw7, ld1)
                            elif cutlass.const_expr(bi == 2):
                                ld2 = op.fma_rn_f32(xa0, fw0, ld2)
                                ld2 = op.fma_rn_f32(xb0, fw1, ld2)
                                ld2 = op.fma_rn_f32(xa1, fw2, ld2)
                                ld2 = op.fma_rn_f32(xb1, fw3, ld2)
                                ld2 = op.fma_rn_f32(xa2, fw4, ld2)
                                ld2 = op.fma_rn_f32(xb2, fw5, ld2)
                                ld2 = op.fma_rn_f32(xa3, fw6, ld2)
                                ld2 = op.fma_rn_f32(xb3, fw7, ld2)
                            else:
                                ld3 = op.fma_rn_f32(xa0, fw0, ld3)
                                ld3 = op.fma_rn_f32(xb0, fw1, ld3)
                                ld3 = op.fma_rn_f32(xa1, fw2, ld3)
                                ld3 = op.fma_rn_f32(xb1, fw3, ld3)
                                ld3 = op.fma_rn_f32(xa2, fw4, ld3)
                                ld3 = op.fma_rn_f32(xb2, fw5, ld3)
                                ld3 = op.fma_rn_f32(xa3, fw6, ld3)
                                ld3 = op.fma_rn_f32(xb3, fw7, ld3)

                acc0 = op.fma_rn_f32(ld0, f_sc, acc0)
                if cutlass.const_expr(bt > 1):
                    acc1 = op.fma_rn_f32(ld1, f_sc, acc1)
                    acc2 = op.fma_rn_f32(ld2, f_sc, acc2)
                    acc3 = op.fma_rn_f32(ld3, f_sc, acc3)
                kidx = kidx + cutlass.Uint32(512)

            acc0 = op.subwarp_reduce_sum(acc0, subwarp=32)
            if cutlass.const_expr(bt > 1):
                acc1 = op.subwarp_reduce_sum(acc1, subwarp=32)
                acc2 = op.subwarp_reduce_sum(acc2, subwarp=32)
                acc3 = op.subwarp_reduce_sum(acc3, subwarp=32)

            if lane == cutlass.Uint32(0):
                yp = y_ptr + ((cutlass.Uint64(m0) * cutlass.Uint64(N) + cutlass.Uint64(n)) << cutlass.Uint64(1))
                op.st_g_u16(yp, op.cvt_f32_to_bf16_u16(acc0))
                if cutlass.const_expr(bt > 1):
                    ystr = cutlass.Uint64(N) << cutlass.Uint64(1)
                    if p_m1 != cutlass.Uint32(0):
                        op.st_g_u16(yp + ystr, op.cvt_f32_to_bf16_u16(acc1))
                    if p_m2 != cutlass.Uint32(0):
                        op.st_g_u16(yp + ystr * cutlass.Uint64(2), op.cvt_f32_to_bf16_u16(acc2))
                    if p_m3 != cutlass.Uint32(0):
                        op.st_g_u16(yp + ystr * cutlass.Uint64(3), op.cvt_f32_to_bf16_u16(acc3))

    @cute.jit
    def _launch(
        x_ptr: cutlass.Uint64,
        w_ptr: cutlass.Uint64,
        sc_ptr: cutlass.Uint64,
        y_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        N: cutlass.Uint32,
        K: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _w4a16_kernel(x_ptr, w_ptr, sc_ptr, y_ptr, M, N, K).launch(
            grid=(grid_x, grid_y, 1),
            block=(128, 1, 1),
            min_blocks_per_mp=8,
            stream=stream,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(1),
        cutlass.Uint32(256),
        cutlass.Uint32(256),
        cutlass.Int32(64),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


# ---------------------------------------------------------------------------
# 2. ModelOpt NVFP4 -> BF16 & OCP MXFP8 -> BF16 Dequant Kernels
# ---------------------------------------------------------------------------


def make_nvfp4_modelopt_dequant_bf16_kernel(*, pdl: bool = True):
    """Build CuTe DSL ModelOpt NVFP4 -> BF16 dequantization kernel factory."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    op = _ops()
    ao = op.ao
    use_pdl = bool(pdl)

    @cute.kernel
    def _dequant_nvfp4_kernel(
        w_ptr: cutlass.Uint64,
        sc_ptr: cutlass.Uint64,
        s2_ptr: cutlass.Uint64,
        s2_val: cutlass.Float32,
        out_ptr: cutlass.Uint64,
        ngroups: cutlass.Uint32,
    ):
        tid_i, _, _ = arch.thread_idx()
        bx_i, _, _ = arch.block_idx()
        gid = (cutlass.Uint32(bx_i) << cutlass.Uint32(7)) + cutlass.Uint32(tid_i)
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if gid < ngroups:
            f_s2 = s2_val
            if s2_ptr != cutlass.Uint64(0):
                f_s2 = op.ld_g_f32(s2_ptr)
            sc_u32 = op.ld_g_u8(sc_ptr + cutlass.Uint64(gid))
            f_sc0, _ = op.e4m3x2_u16_to_f32x2(cutlass.Uint16(sc_u32))
            f_sc = op.mul_f32(f_sc0, f_s2)

            w0, w1 = op.ld_g_v2_b32(w_ptr + (cutlass.Uint64(gid) << cutlass.Uint64(3)))
            optr = out_ptr + (cutlass.Uint64(gid) << cutlass.Uint64(5))

            f0, f1, f2, f3, f4, f5, f6, f7 = op.e2m1x8_u32_to_f32x8_scaled(w0, f_sc)
            op.st_g_v4_b32(
                optr,
                op.pack_bf16x2(f0, f1),
                op.pack_bf16x2(f2, f3),
                op.pack_bf16x2(f4, f5),
                op.pack_bf16x2(f6, f7),
            )
            f0, f1, f2, f3, f4, f5, f6, f7 = op.e2m1x8_u32_to_f32x8_scaled(w1, f_sc)
            op.st_g_v4_b32(
                optr + cutlass.Uint64(16),
                op.pack_bf16x2(f0, f1),
                op.pack_bf16x2(f2, f3),
                op.pack_bf16x2(f4, f5),
                op.pack_bf16x2(f6, f7),
            )

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        w_ptr: cutlass.Uint64,
        sc_ptr: cutlass.Uint64,
        s2_ptr: cutlass.Uint64,
        s2_val: cutlass.Float32,
        out_ptr: cutlass.Uint64,
        ngroups: cutlass.Uint32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _dequant_nvfp4_kernel(w_ptr, sc_ptr, s2_ptr, s2_val, out_ptr, ngroups).launch(
            grid=(grid_x, 1, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Float32(1.0),
        cutlass.Uint64(0),
        cutlass.Uint32(1024),
        cutlass.Int32(8),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


def make_mxfp8_dequant_bf16_kernel(*, pdl: bool = True):
    """Build CuTe DSL OCP MXFP8 -> BF16 dequantization kernel factory."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    op = _ops()
    ao = op.ao
    use_pdl = bool(pdl)

    @cute.kernel
    def _dequant_mxfp8_kernel(
        w_ptr: cutlass.Uint64,
        sc_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        nhalves: cutlass.Uint32,
    ):
        tid_i, _, _ = arch.thread_idx()
        bx_i, _, _ = arch.block_idx()
        gid = (cutlass.Uint32(bx_i) << cutlass.Uint32(7)) + cutlass.Uint32(tid_i)
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if gid < nhalves:
            sc_u8 = op.ld_g_u8(sc_ptr + cutlass.Uint64(gid >> cutlass.Uint32(1)))
            f_sc = op.ue8m0_to_f32(sc_u8)
            w0, w1, w2, w3 = op.ld_g_v4_b32(w_ptr + (cutlass.Uint64(gid) << cutlass.Uint64(4)))
            optr = out_ptr + (cutlass.Uint64(gid) << cutlass.Uint64(5))

            f0, f1, f2, f3 = op.e4m3x4_u32_to_f32x4(w0)
            f4, f5, f6, f7 = op.e4m3x4_u32_to_f32x4(w1)
            op.st_g_v4_b32(
                optr,
                op.pack_bf16x2(op.mul_f32(f0, f_sc), op.mul_f32(f1, f_sc)),
                op.pack_bf16x2(op.mul_f32(f2, f_sc), op.mul_f32(f3, f_sc)),
                op.pack_bf16x2(op.mul_f32(f4, f_sc), op.mul_f32(f5, f_sc)),
                op.pack_bf16x2(op.mul_f32(f6, f_sc), op.mul_f32(f7, f_sc)),
            )
            f0, f1, f2, f3 = op.e4m3x4_u32_to_f32x4(w2)
            f4, f5, f6, f7 = op.e4m3x4_u32_to_f32x4(w3)
            op.st_g_v4_b32(
                optr + cutlass.Uint64(16),
                op.pack_bf16x2(op.mul_f32(f0, f_sc), op.mul_f32(f1, f_sc)),
                op.pack_bf16x2(op.mul_f32(f2, f_sc), op.mul_f32(f3, f_sc)),
                op.pack_bf16x2(op.mul_f32(f4, f_sc), op.mul_f32(f5, f_sc)),
                op.pack_bf16x2(op.mul_f32(f6, f_sc), op.mul_f32(f7, f_sc)),
            )

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        w_ptr: cutlass.Uint64,
        sc_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        nhalves: cutlass.Uint32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _dequant_mxfp8_kernel(w_ptr, sc_ptr, out_ptr, nhalves).launch(
            grid=(grid_x, 1, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(1024),
        cutlass.Int32(8),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


# ---------------------------------------------------------------------------
# Shared Cooperative Swizzled SMEM X-Staging Helpers (CuTe @cute.jit inlined)
# ---------------------------------------------------------------------------


def _make_smem_x_helpers(op):
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    @cute.jit
    def compute_smem_x_setup(
        tid: cutlass.Uint32,
        tid_row: cutlass.Uint32,
        m0: cutlass.Uint32,
        K: cutlass.Uint32,
        x_ptr: cutlass.Uint64,
        sx_base: cutlass.Uint32,
        nchunks: cutlass.Constexpr[int],
        tok_bytes: cutlass.Constexpr[int],
        swiz_shift: cutlass.Constexpr[int],
        stride_log2: cutlass.Constexpr[int],
        elems_per_chunk: cutlass.Constexpr[int],
        x_shift: cutlass.Constexpr[int],
    ):
        epc_log2 = cutlass.const_expr(2 if elems_per_chunk == 4 else 3)
        if cutlass.const_expr(swiz_shift == 0):
            off0 = tid_row << cutlass.Uint32(4)
        else:
            off0 = ((tid_row << cutlass.Uint32(stride_log2)) ^ (tid_row & cutlass.Uint32(7))) << cutlass.Uint32(4)

        if cutlass.const_expr(nchunks >= 128):
            if cutlass.const_expr(swiz_shift == 0):
                sx_w = sx_base + (tid << cutlass.Uint32(4))
            else:
                swz = (tid >> cutlass.Uint32(swiz_shift)) & cutlass.Uint32(7)
                sx_w = sx_base + ((tid ^ swz) << cutlass.Uint32(4))
            xbase = x_ptr + (
                (cutlass.Uint64(m0) * cutlass.Uint64(K) + cutlass.Uint64(tid << cutlass.Uint32(epc_log2)))
                << cutlass.Uint64(x_shift)
            )
        else:
            nchunk_shift = cutlass.const_expr(4 if nchunks == 16 else (5 if nchunks == 32 else 6))
            tok_bytes_log2 = cutlass.const_expr(8 if tok_bytes == 256 else (9 if tok_bytes == 512 else 10))
            c_in_tok = tid & cutlass.Uint32(nchunks - 1)
            tok_in_pass = tid >> cutlass.Uint32(nchunk_shift)
            if cutlass.const_expr(swiz_shift == 0):
                c_swz = c_in_tok << cutlass.Uint32(4)
            else:
                swz = (c_in_tok >> cutlass.Uint32(swiz_shift)) & cutlass.Uint32(7)
                c_swz = (c_in_tok ^ swz) << cutlass.Uint32(4)
            sx_w = sx_base + c_swz + (tok_in_pass << cutlass.Uint32(tok_bytes_log2))
            xbase = x_ptr + (
                (
                    cutlass.Uint64(m0 + tok_in_pass) * cutlass.Uint64(K)
                    + cutlass.Uint64(c_in_tok << cutlass.Uint32(epc_log2))
                )
                << cutlass.Uint64(x_shift)
            )
        return off0, sx_w, xbase

    @cute.jit
    def stage_smem_x_cp_async(
        tid: cutlass.Uint32,
        kbase: cutlass.Uint32,
        K: cutlass.Uint32,
        m_rem: cutlass.Uint32,
        x_ptr: cutlass.Uint64,
        xbase: cutlass.Uint64,
        sx_w: cutlass.Uint32,
        nchunks: cutlass.Constexpr[int],
        tok_bytes: cutlass.Constexpr[int],
        elems_per_chunk: cutlass.Constexpr[int],
        x_shift: cutlass.Constexpr[int],
        bt_stage: cutlass.Constexpr[int],
        bi_start: cutlass.Constexpr[int],
    ):
        epc_log2 = cutlass.const_expr(2 if elems_per_chunk == 4 else 3)
        xstride = cutlass.Uint64(K) << cutlass.Uint64(x_shift)
        if cutlass.const_expr(bi_start == 0):
            xp = xbase
        elif cutlass.const_expr(bi_start == 2):
            xp = xbase + (xstride << cutlass.Uint64(1))
        else:
            xp = xbase + (xstride << cutlass.Uint64(2))

        if cutlass.const_expr(nchunks >= 128):
            sub_iters = cutlass.const_expr(nchunks // 128)
            xk = kbase + (tid << cutlass.Uint32(epc_log2))
            if cutlass.const_expr(sub_iters == 1):
                p_xk = xk < K
                for bi_loc in cutlass.range_constexpr(bt_stage):
                    bi_glob = bi_start + bi_loc
                    sm_off_i = bi_loc * tok_bytes
                    if cutlass.const_expr(bi_glob == 0):
                        cp_sz = cutlass.select_(p_xk, cutlass.Int32(16), cutlass.Int32(0))
                        gsafe = cutlass.select_(p_xk, xp, x_ptr)
                        op.cp_async_ca_zfill_off(sx_w, gsafe, cp_sz, imm_off=sm_off_i, cp_size=16)
                    else:
                        p_mtok = m_rem > cutlass.Uint32(bi_glob)
                        if cutlass.const_expr(bi_loc > 0):
                            xp = cutlass.select_(p_mtok, xp + xstride, xp)
                        p_valid = p_xk & p_mtok
                        cp_sz = cutlass.select_(p_valid, cutlass.Int32(16), cutlass.Int32(0))
                        gsafe = cutlass.select_(p_valid, xp, x_ptr)
                        op.cp_async_ca_zfill_off(sx_w, gsafe, cp_sz, imm_off=sm_off_i, cp_size=16)
            else:
                for bi_loc in cutlass.range_constexpr(bt_stage):
                    bi_glob = bi_start + bi_loc
                    p_mtok = m_rem > cutlass.Uint32(bi_glob)
                    if cutlass.const_expr(bi_glob > 0 and bi_loc > 0):
                        xp = cutlass.select_(p_mtok, xp + xstride, xp)
                    for sub in cutlass.range_constexpr(sub_iters):
                        k_add = sub * 128 * elems_per_chunk
                        g_off = cutlass.Uint64(sub * 2048)
                        sm_off_i = bi_loc * tok_bytes + sub * 2048
                        p_xk_sub = (xk + cutlass.Uint32(k_add)) < K
                        p_valid = p_xk_sub if cutlass.const_expr(bi_glob == 0) else (p_xk_sub & p_mtok)
                        gsafe = cutlass.select_(p_valid, xp + g_off, x_ptr)
                        cp_sz = cutlass.select_(p_valid, cutlass.Int32(16), cutlass.Int32(0))
                        op.cp_async_ca_zfill_off(sx_w, gsafe, cp_sz, imm_off=sm_off_i, cp_size=16)
        else:
            nchunk_shift = cutlass.const_expr(4 if nchunks == 16 else (5 if nchunks == 32 else 6))
            toks_per_pass = cutlass.const_expr(128 // nchunks)
            tpp_log2 = cutlass.const_expr(1 if toks_per_pass == 2 else (2 if toks_per_pass == 4 else 3))
            c_in_tok = tid & cutlass.Uint32(nchunks - 1)
            p_xk = (kbase + (c_in_tok << cutlass.Uint32(epc_log2))) < K
            tok_in_pass = tid >> cutlass.Uint32(nchunk_shift)
            if cutlass.const_expr(bt_stage < toks_per_pass):
                if tid < cutlass.Uint32(bt_stage * nchunks):
                    p_valid = ((tok_in_pass + cutlass.Uint32(bi_start)) < m_rem) & p_xk
                    gsafe = cutlass.select_(p_valid, xp, x_ptr)
                    cp_sz = cutlass.select_(p_valid, cutlass.Int32(16), cutlass.Int32(0))
                    op.cp_async_ca_zfill_off(sx_w, gsafe, cp_sz, imm_off=0, cp_size=16)
            else:
                n_passes = cutlass.const_expr(bt_stage // toks_per_pass)
                xpass_step = xstride << cutlass.Uint64(tpp_log2)
                for p_i in cutlass.range_constexpr(n_passes):
                    m_add = bi_start + p_i * toks_per_pass
                    sm_off_i = p_i * toks_per_pass * tok_bytes
                    if cutlass.const_expr(p_i > 0):
                        xp = arch.inline_ptx(
                            "add.u64 {$w0}, {$r0}, {$r1};",
                            write_only_types=[cutlass.Uint64],
                            read_only_args=[xp, xpass_step],
                            has_side_effects=False,
                        )
                    p_valid = ((tok_in_pass + cutlass.Uint32(m_add)) < m_rem) & p_xk
                    gsafe = cutlass.select_(p_valid, xp, x_ptr)
                    cp_sz = cutlass.select_(p_valid, cutlass.Int32(16), cutlass.Int32(0))
                    op.cp_async_ca_zfill_off(sx_w, gsafe, cp_sz, imm_off=sm_off_i, cp_size=16)
        arch.cp_async_commit_group()

    return compute_smem_x_setup, stage_smem_x_cp_async


# ---------------------------------------------------------------------------
# 3. Tier-1A ModelOpt NVFP4 Decode GEMV (SMEM X-staging, wpr, subwarp, CLC)
# ---------------------------------------------------------------------------


def make_nvfp4_modelopt_gemv_kernel(
    *,
    x_dtype: str = "bfloat16",
    bias_dtype: str = "none",
    b_tile: int = 1,
    pdl: bool = True,
    epilogue: str = "none",
    warps_per_row: int = 1,
    subwarp: int = 32,
    use_clc: bool = False,
    l2_256b: bool = False,
):
    """Build CuTe DSL ModelOpt NVFP4 decode GEMV factory (0-bit parity across ``b_tile in {1,4,8}``)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    op = _ops()
    ao = op.ao
    compute_smem_x_setup, stage_smem_x_cp_async = _make_smem_x_helpers(op)

    x_dt = str(x_dtype)
    b_dt = str(bias_dtype)
    bt = int(b_tile)
    epi = str(epilogue)
    wpr = int(warps_per_row)
    sw = int(subwarp)
    clc = bool(use_clc)
    use_pdl = bool(pdl)
    use_l2 = bool(l2_256b)

    lanes_per_row = wpr * sw
    lpr_log2 = {8: 3, 16: 4, 32: 5, 64: 6, 128: 7}[lanes_per_row]
    rpc_log2 = 7 - lpr_log2
    k_step = lanes_per_row * 32
    w_step = k_step // 2
    sc_step = k_step // 16
    x_shift = 2 if x_dt == "float32" else 1
    x_step = k_step << x_shift
    x_half8_bytes = 32 if x_dt == "float32" else 16
    use_smem, bt_stage, tok_bytes, nchunks, swiz_shift, elems_per_chunk = _smem_x_config(
        bt, k_step, 32, x_dt, wpr=wpr
    )
    n_stages = (bt // bt_stage) if use_smem else 1
    needs_n_valid = sw < 32 or wpr == 2 or (use_smem and wpr == 1)
    s_shift = {1: 2, 4: 4, 8: 5}[bt]

    @cute.jit
    def _unpack_x2(xr: cutlass.Uint32):
        if cutlass.const_expr(x_dt == "bfloat16"):
            return op.unpack_bf16x2(xr)
        return op.unpack_f16x2(xr)

    @cute.jit
    def _store_one_out(
        yp: cutlass.Uint64,
        ep: cutlass.Uint64,
        val: cutlass.Float32,
        f_s2: cutlass.Float32,
        f_bias: cutlass.Float32,
        f_epi: cutlass.Float32,
    ):
        v = op.mul_f32(val, f_s2)
        if cutlass.const_expr(b_dt != "none"):
            v = op.add_f32(v, f_bias)
        if cutlass.const_expr(epi == "relu2"):
            v = op.max_f32(v, cutlass.Float32(0.0))
            v = op.mul_f32(v, v)
        elif cutlass.const_expr(epi == "row_mul"):
            v = op.mul_f32(v, f_epi)
        elif cutlass.const_expr(epi == "res_add"):
            rv = op.load_elem_f32(ep, dt=x_dt, nc=False)
            v = op.add_f32(v, rv)
        op.store_elem_f32(yp, v, dt=x_dt)

    @cute.kernel
    def _nvfp4_gemv_kernel(
        x_ptr: cutlass.Uint64,
        w_ptr: cutlass.Uint64,
        sc_ptr: cutlass.Uint64,
        s2_ptr: cutlass.Uint64,
        s2_val: cutlass.Float32,
        y_ptr: cutlass.Uint64,
        bias_ptr: cutlass.Uint64,
        epi_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        N: cutlass.Uint32,
        K: cutlass.Uint32,
    ):
        tid_i, _, _ = arch.thread_idx()
        bx_i, by_i, _ = arch.block_idx()
        tid = cutlass.Uint32(tid_i)

        if cutlass.const_expr(use_smem):
            sX_ptr = arch.alloc_smem(cutlass.Uint32, (bt_stage * tok_bytes) // 4, alignment=16)
            sx_base = op.smem_ptr_u32(sX_ptr)
        else:
            sx_base = cutlass.Uint32(0)
        if cutlass.const_expr(wpr > 1):
            s_red_ptr = arch.alloc_smem(cutlass.Float32, 4 * bt, alignment=16)
            sred_base = op.smem_ptr_u32(s_red_ptr)
        else:
            sred_base = cutlass.Uint32(0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if cutlass.const_expr(clc):
            s_clc = arch.alloc_smem(cutlass.Uint128, 1, alignment=16)
            s_mbar = arch.alloc_smem(cutlass.Uint64, 1, alignment=8)
            if tid == cutlass.Uint32(0):
                arch.mbarrier_init(s_mbar, 1)
            arch.mbarrier_init_fence()
            arch.sync_threads()
            clc_phase = cutlass.Int32(0)
            cur_bx = cutlass.Uint32(bx_i)
            cur_by = cutlass.Uint32(by_i)
            clc_keep = cutlass.Int32(1)
            while clc_keep != cutlass.Int32(0):
                if tid == cutlass.Uint32(0):
                    arch.mbarrier_arrive_and_expect_tx(s_mbar, 16)
                    arch.issue_clc_query(s_mbar, s_clc, multicast=False)
                warp = tid >> cutlass.Uint32(5)
                lane = tid & cutlass.Uint32(31)
                n = (cur_bx << cutlass.Uint32(2)) + warp
                m0 = cur_by
                if (m0 < M) & (n < N):
                    acc0 = cutlass.Float32(0.0)
                    kidx = lane << cutlass.Uint32(5)
                    if kidx < K:
                        half_k = K >> cutlass.Uint32(1)
                        ngrp = K >> cutlass.Uint32(4)
                        wp = w_ptr + cutlass.Uint64(n) * cutlass.Uint64(half_k) + cutlass.Uint64(kidx >> cutlass.Uint32(1))
                        scp = sc_ptr + cutlass.Uint64(n) * cutlass.Uint64(ngrp) + cutlass.Uint64(kidx >> cutlass.Uint32(4))
                        xb_p = x_ptr + ((cutlass.Uint64(m0) * cutlass.Uint64(K) + cutlass.Uint64(kidx)) << cutlass.Uint64(x_shift))
                        while kidx < K:
                            w0, w1, w2, w3 = op.ld_g_nc_l1na_v4(wp, l2_256b=use_l2)
                            h_sc = op.ld_g_u16(scp, nc=True)
                            f_sc0, f_sc1 = op.e4m3x2_u16_to_f32x2(h_sc)
                            for hi in cutlass.range_constexpr(4):
                                wreg = w0 if hi == 0 else (w1 if hi == 1 else (w2 if hi == 2 else w3))
                                f_sc = f_sc0 if hi < 2 else f_sc1
                                fw0, fw1, fw2, fw3, fw4, fw5, fw6, fw7 = op.e2m1x8_u32_to_f32x8_scaled(wreg, f_sc)
                                xp = xb_p + cutlass.Uint64(hi * x_half8_bytes)
                                if cutlass.const_expr(x_dt == "float32"):
                                    fx0, fx1, fx2, fx3 = op.ld_g_v4_f32(xp)
                                    fx4, fx5, fx6, fx7 = op.ld_g_v4_f32(xp + cutlass.Uint64(16))
                                    acc0 = op.fma_rn_f32(fx0, fw0, acc0)
                                    acc0 = op.fma_rn_f32(fx1, fw1, acc0)
                                    acc0 = op.fma_rn_f32(fx2, fw2, acc0)
                                    acc0 = op.fma_rn_f32(fx3, fw3, acc0)
                                    acc0 = op.fma_rn_f32(fx4, fw4, acc0)
                                    acc0 = op.fma_rn_f32(fx5, fw5, acc0)
                                    acc0 = op.fma_rn_f32(fx6, fw6, acc0)
                                    acc0 = op.fma_rn_f32(fx7, fw7, acc0)
                                else:
                                    xr0, xr1, xr2, xr3 = op.ld_g_v4_b32(xp)
                                    xa, xb = _unpack_x2(xr0)
                                    acc0 = op.fma_rn_f32(xa, fw0, acc0)
                                    acc0 = op.fma_rn_f32(xb, fw1, acc0)
                                    xa, xb = _unpack_x2(xr1)
                                    acc0 = op.fma_rn_f32(xa, fw2, acc0)
                                    acc0 = op.fma_rn_f32(xb, fw3, acc0)
                                    xa, xb = _unpack_x2(xr2)
                                    acc0 = op.fma_rn_f32(xa, fw4, acc0)
                                    acc0 = op.fma_rn_f32(xb, fw5, acc0)
                                    xa, xb = _unpack_x2(xr3)
                                    acc0 = op.fma_rn_f32(xa, fw6, acc0)
                                    acc0 = op.fma_rn_f32(xb, fw7, acc0)
                            wp = wp + cutlass.Uint64(w_step)
                            scp = scp + cutlass.Uint64(sc_step)
                            xb_p = xb_p + cutlass.Uint64(x_step)
                            kidx = kidx + cutlass.Uint32(k_step)
                    acc0 = op.subwarp_reduce_sum(acc0, subwarp=32)
                    if lane == cutlass.Uint32(0):
                        f_s2 = arch.inline_ptx(
                            "{ .reg .pred p; setp.ne.u64 p, {$r0}, 0; mov.f32 {$w0}, {$r1}; @p ld.global.nc.f32 {$w0}, [{$r0}]; }",
                            write_only_types=[cutlass.Float32],
                            read_only_args=[s2_ptr, s2_val],
                        )
                        f_bias = cutlass.Float32(0.0)
                        if cutlass.const_expr(b_dt != "none"):
                            b_sh = cutlass.const_expr(2 if b_dt == "float32" else 1)
                            f_bias = op.load_elem_f32(bias_ptr + (cutlass.Uint64(n) << cutlass.Uint64(b_sh)), dt=b_dt, nc=True)
                        f_epi = cutlass.Float32(0.0)
                        if cutlass.const_expr(epi == "row_mul"):
                            f_epi = op.load_elem_f32(epi_ptr + (cutlass.Uint64(n) << cutlass.Uint64(x_shift)), dt=x_dt, nc=True)
                        y_off = (cutlass.Uint64(m0) * cutlass.Uint64(N) + cutlass.Uint64(n)) << cutlass.Uint64(x_shift)
                        yp = y_ptr + y_off
                        ep = cutlass.select_(epi_ptr != cutlass.Uint64(0), epi_ptr, y_ptr) + y_off
                        _store_one_out(yp, ep, acc0, f_s2, f_bias, f_epi)
                arch.mbarrier_wait(s_mbar, clc_phase)
                clc_phase = clc_phase ^ cutlass.Int32(1)
                arch.fence_proxy("async.shared", space="cta")
                nx, ny, _, clc_keep = arch.clc_response(s_clc)
                arch.sync_threads()
                cur_bx = cutlass.Uint32(nx)
                cur_by = cutlass.Uint32(ny)
        else:
            bx = cutlass.Uint32(bx_i)
            by = cutlass.Uint32(by_i)
            warp = tid >> cutlass.Uint32(5)
            lane = tid & cutlass.Uint32(31)
            m0 = by * cutlass.Uint32(bt)

            if cutlass.const_expr(use_smem):
                n_base = bx if cutlass.const_expr(wpr == 4) else (bx << cutlass.Uint32(rpc_log2))
                if (m0 < M) & (n_base < N):
                    n = n_base if cutlass.const_expr(wpr == 4) else (n_base + (tid >> cutlass.Uint32(lpr_log2)))
                    tid_row = tid if cutlass.const_expr(wpr == 4) else (tid & cutlass.Uint32(lanes_per_row - 1))
                    n_valid = (n < N) if cutlass.const_expr(needs_n_valid) else (n_base < N)
                    m_rem = M - m0

                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    a2 = cutlass.Float32(0.0)
                    a3 = cutlass.Float32(0.0)
                    a4 = cutlass.Float32(0.0)
                    a5 = cutlass.Float32(0.0)
                    a6 = cutlass.Float32(0.0)
                    a7 = cutlass.Float32(0.0)

                    if K > cutlass.Uint32(0):
                        kidx0 = tid_row << cutlass.Uint32(5)
                        half_k = K >> cutlass.Uint32(1)
                        ngrp = K >> cutlass.Uint32(4)
                        wp = w_ptr + cutlass.Uint64(n) * cutlass.Uint64(half_k) + cutlass.Uint64(kidx0 >> cutlass.Uint32(1))
                        scp = sc_ptr + cutlass.Uint64(n) * cutlass.Uint64(ngrp) + cutlass.Uint64(kidx0 >> cutlass.Uint32(4))
                        off0, sx_w, xb_p = compute_smem_x_setup(
                            tid,
                            tid_row,
                            m0,
                            K,
                            x_ptr,
                            sx_base,
                            nchunks,
                            tok_bytes,
                            swiz_shift,
                            3 if x_dt == "float32" else 2,
                            elems_per_chunk,
                            x_shift,
                        )
                        kbase = cutlass.Uint32(0)
                        while kbase < K:
                            hoist_nv_w = cutlass.const_expr(not (bt == 8 and wpr == 4 and (b_dt != "none" or epi != "none")))
                            if cutlass.const_expr(not hoist_nv_w):
                                tid_k = op.read_tid_x_volatile()
                                p_work_b = (kbase + (tid_k << cutlass.Uint32(5))) < K
                            else:
                                tid_k = tid
                                p_work_b = (kbase + kidx0) < K
                            if cutlass.const_expr(needs_n_valid):
                                p_work_b = p_work_b & n_valid
                            p_work_u = cutlass.select_(p_work_b, cutlass.Uint32(1), cutlass.Uint32(0))

                            if cutlass.const_expr(hoist_nv_w):
                                # Issue cold GDDR7 weight/scale loads BEFORE cp.async X-staging to overlap DRAM latency
                                w0, w1, w2, w3 = op.ld_g_nc_l1na_v4_pred_z(wp, p_work_u, l2_256b=use_l2)
                                h_sc = op.ld_g_u16_pred_z(scp, p_work_u, nc=True)

                            for stage_i in cutlass.range_constexpr(n_stages):
                                bi_start = stage_i * bt_stage
                                stage_smem_x_cp_async(
                                    tid_k,
                                    kbase,
                                    K,
                                    m_rem,
                                    x_ptr,
                                    xb_p,
                                    sx_w,
                                    nchunks,
                                    tok_bytes,
                                    elems_per_chunk,
                                    x_shift,
                                    bt_stage,
                                    bi_start,
                                )
                                arch.cp_async_wait_group(0)
                                arch.sync_threads()

                                if p_work_b:
                                    if cutlass.const_expr(not hoist_nv_w):
                                        w0, w1, w2, w3 = op.ld_g_nc_l1na_v4(wp, l2_256b=use_l2)
                                        h_sc = op.ld_g_u16(scp, nc=True)
                                    if cutlass.const_expr(x_dt == "float32"):
                                        for h_chunk_i in cutlass.range(8, unroll=1):
                                            h_chunk = cutlass.Uint32(h_chunk_i)
                                            h_idx = h_chunk >> cutlass.Uint32(1)
                                            w01 = cutlass.select_(h_idx == cutlass.Uint32(0), w0, w1)
                                            w23 = cutlass.select_(h_idx == cutlass.Uint32(2), w2, w3)
                                            wreg = cutlass.select_(h_idx < cutlass.Uint32(2), w01, w23)
                                            w_half = cutlass.select_(
                                                (h_chunk & cutlass.Uint32(1)) == cutlass.Uint32(0),
                                                wreg,
                                                wreg >> cutlass.Uint32(16),
                                            )
                                            f_sc0, f_sc1 = op.e4m3x2_u16_to_f32x2(h_sc)
                                            f_sc = cutlass.select_(h_idx < cutlass.Uint32(2), f_sc0, f_sc1)
                                            fw0, fw1, fw2, fw3 = op.e2m1x4_u32_half_to_f32x4_scaled(
                                                w_half, f_sc, high=False
                                            )
                                            sxp = sx_base + (off0 ^ (h_chunk << cutlass.Uint32(4)))
                                            for bi_loc in cutlass.range_constexpr(bt_stage):
                                                bi = bi_start + bi_loc
                                                fx0, fx1, fx2, fx3 = op.ld_s_v4_f32(
                                                    sxp, imm_off=bi_loc * tok_bytes
                                                )
                                                if bi == 0:
                                                    a0 = op.fma_rn_f32(fx0, fw0, a0)
                                                    a0 = op.fma_rn_f32(fx1, fw1, a0)
                                                    a0 = op.fma_rn_f32(fx2, fw2, a0)
                                                    a0 = op.fma_rn_f32(fx3, fw3, a0)
                                                elif bi == 1:
                                                    a1 = op.fma_rn_f32(fx0, fw0, a1)
                                                    a1 = op.fma_rn_f32(fx1, fw1, a1)
                                                    a1 = op.fma_rn_f32(fx2, fw2, a1)
                                                    a1 = op.fma_rn_f32(fx3, fw3, a1)
                                                elif bi == 2:
                                                    a2 = op.fma_rn_f32(fx0, fw0, a2)
                                                    a2 = op.fma_rn_f32(fx1, fw1, a2)
                                                    a2 = op.fma_rn_f32(fx2, fw2, a2)
                                                    a2 = op.fma_rn_f32(fx3, fw3, a2)
                                                elif bi == 3:
                                                    a3 = op.fma_rn_f32(fx0, fw0, a3)
                                                    a3 = op.fma_rn_f32(fx1, fw1, a3)
                                                    a3 = op.fma_rn_f32(fx2, fw2, a3)
                                                    a3 = op.fma_rn_f32(fx3, fw3, a3)
                                                elif bi == 4:
                                                    a4 = op.fma_rn_f32(fx0, fw0, a4)
                                                    a4 = op.fma_rn_f32(fx1, fw1, a4)
                                                    a4 = op.fma_rn_f32(fx2, fw2, a4)
                                                    a4 = op.fma_rn_f32(fx3, fw3, a4)
                                                elif bi == 5:
                                                    a5 = op.fma_rn_f32(fx0, fw0, a5)
                                                    a5 = op.fma_rn_f32(fx1, fw1, a5)
                                                    a5 = op.fma_rn_f32(fx2, fw2, a5)
                                                    a5 = op.fma_rn_f32(fx3, fw3, a5)
                                                elif bi == 6:
                                                    a6 = op.fma_rn_f32(fx0, fw0, a6)
                                                    a6 = op.fma_rn_f32(fx1, fw1, a6)
                                                    a6 = op.fma_rn_f32(fx2, fw2, a6)
                                                    a6 = op.fma_rn_f32(fx3, fw3, a6)
                                                else:
                                                    a7 = op.fma_rn_f32(fx0, fw0, a7)
                                                    a7 = op.fma_rn_f32(fx1, fw1, a7)
                                                    a7 = op.fma_rn_f32(fx2, fw2, a7)
                                                    a7 = op.fma_rn_f32(fx3, fw3, a7)
                                    else:
                                        f_sc0, f_sc1 = op.e4m3x2_u16_to_f32x2(h_sc)
                                        if cutlass.const_expr(sw < 32 and bt_stage == 8):
                                            for h_idx_i in cutlass.range(4, unroll=1):
                                                h_u = cutlass.Uint32(h_idx_i)
                                                w01 = cutlass.select_(h_u == cutlass.Uint32(0), w0, w1)
                                                w23 = cutlass.select_(h_u == cutlass.Uint32(2), w2, w3)
                                                wreg = cutlass.select_(h_u < cutlass.Uint32(2), w01, w23)
                                                f_sc = cutlass.select_(h_u < cutlass.Uint32(2), f_sc0, f_sc1)
                                                sxp0 = sx_base + (off0 ^ (h_u << cutlass.Uint32(4)))
                                                for half_i in cutlass.range_constexpr(2):
                                                    fw0, fw1, fw2, fw3 = op.e2m1x4_u32_half_to_f32x4_scaled(
                                                        wreg, f_sc, high=(half_i == 1)
                                                    )
                                                    sxp = sxp0 + cutlass.Uint32(half_i * 8)
                                                    for bi_loc in cutlass.range_constexpr(8):
                                                        xr0, xr1 = op.ld_s_v2_b32(
                                                            sxp, imm_off=bi_loc * tok_bytes
                                                        )
                                                        if bi_loc == 0:
                                                            xa, xb = _unpack_x2(xr0)
                                                            a0 = op.fma_rn_f32(xa, fw0, a0)
                                                            a0 = op.fma_rn_f32(xb, fw1, a0)
                                                            xa, xb = _unpack_x2(xr1)
                                                            a0 = op.fma_rn_f32(xa, fw2, a0)
                                                            a0 = op.fma_rn_f32(xb, fw3, a0)
                                                        elif bi_loc == 1:
                                                            xa, xb = _unpack_x2(xr0)
                                                            a1 = op.fma_rn_f32(xa, fw0, a1)
                                                            a1 = op.fma_rn_f32(xb, fw1, a1)
                                                            xa, xb = _unpack_x2(xr1)
                                                            a1 = op.fma_rn_f32(xa, fw2, a1)
                                                            a1 = op.fma_rn_f32(xb, fw3, a1)
                                                        elif bi_loc == 2:
                                                            xa, xb = _unpack_x2(xr0)
                                                            a2 = op.fma_rn_f32(xa, fw0, a2)
                                                            a2 = op.fma_rn_f32(xb, fw1, a2)
                                                            xa, xb = _unpack_x2(xr1)
                                                            a2 = op.fma_rn_f32(xa, fw2, a2)
                                                            a2 = op.fma_rn_f32(xb, fw3, a2)
                                                        elif bi_loc == 3:
                                                            xa, xb = _unpack_x2(xr0)
                                                            a3 = op.fma_rn_f32(xa, fw0, a3)
                                                            a3 = op.fma_rn_f32(xb, fw1, a3)
                                                            xa, xb = _unpack_x2(xr1)
                                                            a3 = op.fma_rn_f32(xa, fw2, a3)
                                                            a3 = op.fma_rn_f32(xb, fw3, a3)
                                                        elif bi_loc == 4:
                                                            xa, xb = _unpack_x2(xr0)
                                                            a4 = op.fma_rn_f32(xa, fw0, a4)
                                                            a4 = op.fma_rn_f32(xb, fw1, a4)
                                                            xa, xb = _unpack_x2(xr1)
                                                            a4 = op.fma_rn_f32(xa, fw2, a4)
                                                            a4 = op.fma_rn_f32(xb, fw3, a4)
                                                        elif bi_loc == 5:
                                                            xa, xb = _unpack_x2(xr0)
                                                            a5 = op.fma_rn_f32(xa, fw0, a5)
                                                            a5 = op.fma_rn_f32(xb, fw1, a5)
                                                            xa, xb = _unpack_x2(xr1)
                                                            a5 = op.fma_rn_f32(xa, fw2, a5)
                                                            a5 = op.fma_rn_f32(xb, fw3, a5)
                                                        elif bi_loc == 6:
                                                            xa, xb = _unpack_x2(xr0)
                                                            a6 = op.fma_rn_f32(xa, fw0, a6)
                                                            a6 = op.fma_rn_f32(xb, fw1, a6)
                                                            xa, xb = _unpack_x2(xr1)
                                                            a6 = op.fma_rn_f32(xa, fw2, a6)
                                                            a6 = op.fma_rn_f32(xb, fw3, a6)
                                                        else:
                                                            xa, xb = _unpack_x2(xr0)
                                                            a7 = op.fma_rn_f32(xa, fw0, a7)
                                                            a7 = op.fma_rn_f32(xb, fw1, a7)
                                                            xa, xb = _unpack_x2(xr1)
                                                            a7 = op.fma_rn_f32(xa, fw2, a7)
                                                            a7 = op.fma_rn_f32(xb, fw3, a7)
                                        else:
                                            for h_idx in cutlass.range_constexpr(4):
                                                wreg = w0 if h_idx == 0 else (w1 if h_idx == 1 else (w2 if h_idx == 2 else w3))
                                                f_sc = f_sc0 if h_idx < 2 else f_sc1
                                                fw0, fw1, fw2, fw3, fw4, fw5, fw6, fw7 = op.e2m1x8_u32_to_f32x8_scaled(
                                                    wreg, f_sc
                                                )
                                                sxp = sx_base + (
                                                    off0 if h_idx == 0 else (off0 ^ cutlass.Uint32(h_idx * 16))
                                                )
                                                for bi_loc in cutlass.range_constexpr(bt_stage):
                                                    bi = bi_start + bi_loc
                                                    xr0, xr1, xr2, xr3 = op.ld_s_v4_b32(
                                                        sxp, imm_off=bi_loc * tok_bytes
                                                    )
                                                    if bi == 0:
                                                        xa, xb = _unpack_x2(xr0)
                                                        a0 = op.fma_rn_f32(xa, fw0, a0)
                                                        a0 = op.fma_rn_f32(xb, fw1, a0)
                                                        xa, xb = _unpack_x2(xr1)
                                                        a0 = op.fma_rn_f32(xa, fw2, a0)
                                                        a0 = op.fma_rn_f32(xb, fw3, a0)
                                                        xa, xb = _unpack_x2(xr2)
                                                        a0 = op.fma_rn_f32(xa, fw4, a0)
                                                        a0 = op.fma_rn_f32(xb, fw5, a0)
                                                        xa, xb = _unpack_x2(xr3)
                                                        a0 = op.fma_rn_f32(xa, fw6, a0)
                                                        a0 = op.fma_rn_f32(xb, fw7, a0)
                                                    elif bi == 1:
                                                        xa, xb = _unpack_x2(xr0)
                                                        a1 = op.fma_rn_f32(xa, fw0, a1)
                                                        a1 = op.fma_rn_f32(xb, fw1, a1)
                                                        xa, xb = _unpack_x2(xr1)
                                                        a1 = op.fma_rn_f32(xa, fw2, a1)
                                                        a1 = op.fma_rn_f32(xb, fw3, a1)
                                                        xa, xb = _unpack_x2(xr2)
                                                        a1 = op.fma_rn_f32(xa, fw4, a1)
                                                        a1 = op.fma_rn_f32(xb, fw5, a1)
                                                        xa, xb = _unpack_x2(xr3)
                                                        a1 = op.fma_rn_f32(xa, fw6, a1)
                                                        a1 = op.fma_rn_f32(xb, fw7, a1)
                                                    elif bi == 2:
                                                        xa, xb = _unpack_x2(xr0)
                                                        a2 = op.fma_rn_f32(xa, fw0, a2)
                                                        a2 = op.fma_rn_f32(xb, fw1, a2)
                                                        xa, xb = _unpack_x2(xr1)
                                                        a2 = op.fma_rn_f32(xa, fw2, a2)
                                                        a2 = op.fma_rn_f32(xb, fw3, a2)
                                                        xa, xb = _unpack_x2(xr2)
                                                        a2 = op.fma_rn_f32(xa, fw4, a2)
                                                        a2 = op.fma_rn_f32(xb, fw5, a2)
                                                        xa, xb = _unpack_x2(xr3)
                                                        a2 = op.fma_rn_f32(xa, fw6, a2)
                                                        a2 = op.fma_rn_f32(xb, fw7, a2)
                                                    elif bi == 3:
                                                        xa, xb = _unpack_x2(xr0)
                                                        a3 = op.fma_rn_f32(xa, fw0, a3)
                                                        a3 = op.fma_rn_f32(xb, fw1, a3)
                                                        xa, xb = _unpack_x2(xr1)
                                                        a3 = op.fma_rn_f32(xa, fw2, a3)
                                                        a3 = op.fma_rn_f32(xb, fw3, a3)
                                                        xa, xb = _unpack_x2(xr2)
                                                        a3 = op.fma_rn_f32(xa, fw4, a3)
                                                        a3 = op.fma_rn_f32(xb, fw5, a3)
                                                        xa, xb = _unpack_x2(xr3)
                                                        a3 = op.fma_rn_f32(xa, fw6, a3)
                                                        a3 = op.fma_rn_f32(xb, fw7, a3)
                                                    elif bi == 4:
                                                        xa, xb = _unpack_x2(xr0)
                                                        a4 = op.fma_rn_f32(xa, fw0, a4)
                                                        a4 = op.fma_rn_f32(xb, fw1, a4)
                                                        xa, xb = _unpack_x2(xr1)
                                                        a4 = op.fma_rn_f32(xa, fw2, a4)
                                                        a4 = op.fma_rn_f32(xb, fw3, a4)
                                                        xa, xb = _unpack_x2(xr2)
                                                        a4 = op.fma_rn_f32(xa, fw4, a4)
                                                        a4 = op.fma_rn_f32(xb, fw5, a4)
                                                        xa, xb = _unpack_x2(xr3)
                                                        a4 = op.fma_rn_f32(xa, fw6, a4)
                                                        a4 = op.fma_rn_f32(xb, fw7, a4)
                                                    elif bi == 5:
                                                        xa, xb = _unpack_x2(xr0)
                                                        a5 = op.fma_rn_f32(xa, fw0, a5)
                                                        a5 = op.fma_rn_f32(xb, fw1, a5)
                                                        xa, xb = _unpack_x2(xr1)
                                                        a5 = op.fma_rn_f32(xa, fw2, a5)
                                                        a5 = op.fma_rn_f32(xb, fw3, a5)
                                                        xa, xb = _unpack_x2(xr2)
                                                        a5 = op.fma_rn_f32(xa, fw4, a5)
                                                        a5 = op.fma_rn_f32(xb, fw5, a5)
                                                        xa, xb = _unpack_x2(xr3)
                                                        a5 = op.fma_rn_f32(xa, fw6, a5)
                                                        a5 = op.fma_rn_f32(xb, fw7, a5)
                                                    elif bi == 6:
                                                        xa, xb = _unpack_x2(xr0)
                                                        a6 = op.fma_rn_f32(xa, fw0, a6)
                                                        a6 = op.fma_rn_f32(xb, fw1, a6)
                                                        xa, xb = _unpack_x2(xr1)
                                                        a6 = op.fma_rn_f32(xa, fw2, a6)
                                                        a6 = op.fma_rn_f32(xb, fw3, a6)
                                                        xa, xb = _unpack_x2(xr2)
                                                        a6 = op.fma_rn_f32(xa, fw4, a6)
                                                        a6 = op.fma_rn_f32(xb, fw5, a6)
                                                        xa, xb = _unpack_x2(xr3)
                                                        a6 = op.fma_rn_f32(xa, fw6, a6)
                                                        a6 = op.fma_rn_f32(xb, fw7, a6)
                                                    else:
                                                        xa, xb = _unpack_x2(xr0)
                                                        a7 = op.fma_rn_f32(xa, fw0, a7)
                                                        a7 = op.fma_rn_f32(xb, fw1, a7)
                                                        xa, xb = _unpack_x2(xr1)
                                                        a7 = op.fma_rn_f32(xa, fw2, a7)
                                                        a7 = op.fma_rn_f32(xb, fw3, a7)
                                                        xa, xb = _unpack_x2(xr2)
                                                        a7 = op.fma_rn_f32(xa, fw4, a7)
                                                        a7 = op.fma_rn_f32(xb, fw5, a7)
                                                        xa, xb = _unpack_x2(xr3)
                                                        a7 = op.fma_rn_f32(xa, fw6, a7)
                                                        a7 = op.fma_rn_f32(xb, fw7, a7)
                                if cutlass.const_expr(stage_i + 1 < n_stages):
                                    arch.sync_threads()

                            kbase = kbase + cutlass.Uint32(k_step)
                            wp = wp + cutlass.Uint64(w_step)
                            scp = scp + cutlass.Uint64(sc_step)
                            xb_p = xb_p + cutlass.Uint64(x_step)
                            op.sync_threads_if_lt(kbase, K)

                    # Reduction
                    a0 = op.subwarp_reduce_sum(a0, subwarp=sw)
                    if m_rem > cutlass.Uint32(1):
                        a1 = op.subwarp_reduce_sum(a1, subwarp=sw)
                    if m_rem > cutlass.Uint32(2):
                        a2 = op.subwarp_reduce_sum(a2, subwarp=sw)
                    if m_rem > cutlass.Uint32(3):
                        a3 = op.subwarp_reduce_sum(a3, subwarp=sw)
                    if cutlass.const_expr(bt == 8):
                        if m_rem > cutlass.Uint32(4):
                            a4 = op.subwarp_reduce_sum(a4, subwarp=sw)
                        if m_rem > cutlass.Uint32(5):
                            a5 = op.subwarp_reduce_sum(a5, subwarp=sw)
                        if m_rem > cutlass.Uint32(6):
                            a6 = op.subwarp_reduce_sum(a6, subwarp=sw)
                        if m_rem > cutlass.Uint32(7):
                            a7 = op.subwarp_reduce_sum(a7, subwarp=sw)

                    if cutlass.const_expr(bt == 8 and wpr == 4 and (b_dt != "none" or epi != "none")):
                        from cutlass._mlir.dialects import llvm as _llvm

                        tid_e = op.read_tid_x_volatile()
                        n_e = cutlass.Uint32(
                            _llvm.inline_asm(
                                cutlass.Uint32.mlir_type, [], "mov.u32 $0, %ctaid.x;", "=r", has_side_effects=True
                            )
                        )
                        by_e = cutlass.Uint32(
                            _llvm.inline_asm(
                                cutlass.Uint32.mlir_type, [], "mov.u32 $0, %ctaid.y;", "=r", has_side_effects=True
                            )
                        )
                        warp_e = tid_e >> cutlass.Uint32(5)
                        lane_e = tid_e & cutlass.Uint32(31)
                        m0_e = by_e * cutlass.Uint32(bt)
                    else:
                        tid_e = tid
                        warp_e = warp
                        lane_e = lane
                        n_e = n
                        m0_e = m0

                    if cutlass.const_expr(wpr > 1):
                        if lane_e == cutlass.Uint32(0):
                            sr = sred_base + (warp_e << cutlass.Uint32(s_shift))
                            op.st_s_f32(sr, a0)
                            if m_rem > cutlass.Uint32(1):
                                op.st_s_f32(sr + cutlass.Uint32(4), a1)
                            if m_rem > cutlass.Uint32(2):
                                op.st_s_f32(sr + cutlass.Uint32(8), a2)
                            if m_rem > cutlass.Uint32(3):
                                op.st_s_f32(sr + cutlass.Uint32(12), a3)
                            if cutlass.const_expr(bt == 8):
                                if m_rem > cutlass.Uint32(4):
                                    op.st_s_f32(sr + cutlass.Uint32(16), a4)
                                if m_rem > cutlass.Uint32(5):
                                    op.st_s_f32(sr + cutlass.Uint32(20), a5)
                                if m_rem > cutlass.Uint32(6):
                                    op.st_s_f32(sr + cutlass.Uint32(24), a6)
                                if m_rem > cutlass.Uint32(7):
                                    op.st_s_f32(sr + cutlass.Uint32(28), a7)
                        arch.sync_threads()
                        is_leader = (tid_e == cutlass.Uint32(0)) if cutlass.const_expr(wpr == 4) else ((tid_e & cutlass.Uint32(63)) == cutlass.Uint32(0))
                        if is_leader & (n_e < N):
                            sr = sred_base if cutlass.const_expr(wpr == 4) else (sred_base + (warp_e << cutlass.Uint32(s_shift)))
                            for wr_i in cutlass.range_constexpr(1, wpr):
                                a0 = op.add_f32(a0, op.ld_s_f32(sr + cutlass.Uint32(wr_i * bt * 4)))
                            if m_rem > cutlass.Uint32(1):
                                for wr_i in cutlass.range_constexpr(1, wpr):
                                    a1 = op.add_f32(a1, op.ld_s_f32(sr + cutlass.Uint32(wr_i * bt * 4 + 4)))
                            if m_rem > cutlass.Uint32(2):
                                for wr_i in cutlass.range_constexpr(1, wpr):
                                    a2 = op.add_f32(a2, op.ld_s_f32(sr + cutlass.Uint32(wr_i * bt * 4 + 8)))
                            if m_rem > cutlass.Uint32(3):
                                for wr_i in cutlass.range_constexpr(1, wpr):
                                    a3 = op.add_f32(a3, op.ld_s_f32(sr + cutlass.Uint32(wr_i * bt * 4 + 12)))
                            if cutlass.const_expr(bt == 8):
                                if m_rem > cutlass.Uint32(4):
                                    for wr_i in cutlass.range_constexpr(1, wpr):
                                        a4 = op.add_f32(a4, op.ld_s_f32(sr + cutlass.Uint32(wr_i * bt * 4 + 16)))
                                if m_rem > cutlass.Uint32(5):
                                    for wr_i in cutlass.range_constexpr(1, wpr):
                                        a5 = op.add_f32(a5, op.ld_s_f32(sr + cutlass.Uint32(wr_i * bt * 4 + 20)))
                                if m_rem > cutlass.Uint32(6):
                                    for wr_i in cutlass.range_constexpr(1, wpr):
                                        a6 = op.add_f32(a6, op.ld_s_f32(sr + cutlass.Uint32(wr_i * bt * 4 + 24)))
                                if m_rem > cutlass.Uint32(7):
                                    for wr_i in cutlass.range_constexpr(1, wpr):
                                        a7 = op.add_f32(a7, op.ld_s_f32(sr + cutlass.Uint32(wr_i * bt * 4 + 28)))
                    else:
                        is_leader = (tid_row == cutlass.Uint32(0)) & (n_e < N)

                    if is_leader & (n_e < N):
                        f_s2 = arch.inline_ptx(
                            "{ .reg .pred p; setp.ne.u64 p, {$r0}, 0; mov.f32 {$w0}, {$r1}; @p ld.global.nc.f32 {$w0}, [{$r0}]; }",
                            write_only_types=[cutlass.Float32],
                            read_only_args=[s2_ptr, s2_val],
                        )
                        f_bias = cutlass.Float32(0.0)
                        if cutlass.const_expr(b_dt != "none"):
                            b_sh = cutlass.const_expr(2 if b_dt == "float32" else 1)
                            f_bias = op.load_elem_f32(bias_ptr + (cutlass.Uint64(n_e) << cutlass.Uint64(b_sh)), dt=b_dt, nc=True)
                        f_epi = cutlass.Float32(0.0)
                        if cutlass.const_expr(epi == "row_mul"):
                            f_epi = op.load_elem_f32(epi_ptr + (cutlass.Uint64(n_e) << cutlass.Uint64(x_shift)), dt=x_dt, nc=True)
                        y_off = (cutlass.Uint64(m0_e) * cutlass.Uint64(N) + cutlass.Uint64(n_e)) << cutlass.Uint64(x_shift)
                        yp = y_ptr + y_off
                        ep_base = cutlass.select_(epi_ptr != cutlass.Uint64(0), epi_ptr, y_ptr)
                        ep = ep_base + y_off
                        ystr = cutlass.Uint64(N) << cutlass.Uint64(x_shift)
                        _store_one_out(yp, ep, a0, f_s2, f_bias, f_epi)
                        if m_rem > cutlass.Uint32(1):
                            _store_one_out(yp + ystr, ep + ystr, a1, f_s2, f_bias, f_epi)
                        if m_rem > cutlass.Uint32(2):
                            _store_one_out(yp + ystr * cutlass.Uint64(2), ep + ystr * cutlass.Uint64(2), a2, f_s2, f_bias, f_epi)
                        if m_rem > cutlass.Uint32(3):
                            _store_one_out(yp + ystr * cutlass.Uint64(3), ep + ystr * cutlass.Uint64(3), a3, f_s2, f_bias, f_epi)
                        if cutlass.const_expr(bt == 8):
                            if m_rem > cutlass.Uint32(4):
                                _store_one_out(yp + ystr * cutlass.Uint64(4), ep + ystr * cutlass.Uint64(4), a4, f_s2, f_bias, f_epi)
                            if m_rem > cutlass.Uint32(5):
                                _store_one_out(yp + ystr * cutlass.Uint64(5), ep + ystr * cutlass.Uint64(5), a5, f_s2, f_bias, f_epi)
                            if m_rem > cutlass.Uint32(6):
                                _store_one_out(yp + ystr * cutlass.Uint64(6), ep + ystr * cutlass.Uint64(6), a6, f_s2, f_bias, f_epi)
                            if m_rem > cutlass.Uint32(7):
                                _store_one_out(yp + ystr * cutlass.Uint64(7), ep + ystr * cutlass.Uint64(7), a7, f_s2, f_bias, f_epi)
            else:
                # Non-SMEM path: bt==1 (all configs) or float32 bt==8 with wpr>1
                if cutlass.const_expr(wpr == 1 and sw == 32):
                    n = (bx << cutlass.Uint32(2)) + warp
                    cta_ok = (m0 < M) & (n < N)
                    tid_row = lane
                elif cutlass.const_expr(sw < 32):
                    n_base = bx << cutlass.Uint32(rpc_log2)
                    rpw_log2 = cutlass.const_expr(5 - lpr_log2)
                    n_warp0 = n_base + (warp << cutlass.Uint32(rpw_log2))
                    cta_ok = (m0 < M) & (n_warp0 < N)
                    n = n_base + (tid >> cutlass.Uint32(lpr_log2))
                    tid_row = tid & cutlass.Uint32(lanes_per_row - 1)
                elif cutlass.const_expr(wpr == 2):
                    n_base = bx << cutlass.Uint32(1)
                    cta_ok = (m0 < M) & (n_base < N)
                    n = n_base + (tid >> cutlass.Uint32(6))
                    tid_row = tid & cutlass.Uint32(63)
                else:
                    n = bx
                    cta_ok = (m0 < M) & (n < N)
                    tid_row = tid

                if cta_ok:
                    m_rem = M - m0
                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    a2 = cutlass.Float32(0.0)
                    a3 = cutlass.Float32(0.0)
                    a4 = cutlass.Float32(0.0)
                    a5 = cutlass.Float32(0.0)
                    a6 = cutlass.Float32(0.0)
                    a7 = cutlass.Float32(0.0)

                    do_work = (n < N) if cutlass.const_expr(needs_n_valid) else cta_ok
                    kidx = tid_row << cutlass.Uint32(5)
                    if do_work & (kidx < K):
                        half_k = K >> cutlass.Uint32(1)
                        ngrp = K >> cutlass.Uint32(4)
                        wp = w_ptr + cutlass.Uint64(n) * cutlass.Uint64(half_k) + cutlass.Uint64(kidx >> cutlass.Uint32(1))
                        scp = sc_ptr + cutlass.Uint64(n) * cutlass.Uint64(ngrp) + cutlass.Uint64(kidx >> cutlass.Uint32(4))
                        xb_p = x_ptr + ((cutlass.Uint64(m0) * cutlass.Uint64(K) + cutlass.Uint64(kidx)) << cutlass.Uint64(x_shift))
                        xstride = cutlass.Uint64(K) << cutlass.Uint64(x_shift)
                        while kidx < K:
                            w0, w1, w2, w3 = op.ld_g_nc_l1na_v4(wp, l2_256b=use_l2)
                            h_sc = op.ld_g_u16(scp, nc=True)
                            f_sc0, f_sc1 = op.e4m3x2_u16_to_f32x2(h_sc)
                            for hi in cutlass.range_constexpr(4):
                                wreg = w0 if hi == 0 else (w1 if hi == 1 else (w2 if hi == 2 else w3))
                                f_sc = f_sc0 if hi < 2 else f_sc1
                                fw0, fw1, fw2, fw3, fw4, fw5, fw6, fw7 = op.e2m1x8_u32_to_f32x8_scaled(wreg, f_sc)
                                xp = xb_p + cutlass.Uint64(hi * x_half8_bytes)
                                for bi in cutlass.range_constexpr(bt):
                                    if (bi == 0) | (m_rem > cutlass.Uint32(bi)):
                                        xbi = xp if bi == 0 else (xp + xstride * cutlass.Uint64(bi))
                                        if cutlass.const_expr(x_dt == "float32"):
                                            fx0, fx1, fx2, fx3 = op.ld_g_v4_f32(xbi)
                                            fx4, fx5, fx6, fx7 = op.ld_g_v4_f32(xbi + cutlass.Uint64(16))
                                            if bi == 0:
                                                a0 = op.fma_rn_f32(fx0, fw0, a0)
                                                a0 = op.fma_rn_f32(fx1, fw1, a0)
                                                a0 = op.fma_rn_f32(fx2, fw2, a0)
                                                a0 = op.fma_rn_f32(fx3, fw3, a0)
                                                a0 = op.fma_rn_f32(fx4, fw4, a0)
                                                a0 = op.fma_rn_f32(fx5, fw5, a0)
                                                a0 = op.fma_rn_f32(fx6, fw6, a0)
                                                a0 = op.fma_rn_f32(fx7, fw7, a0)
                                            elif bi == 1:
                                                a1 = op.fma_rn_f32(fx0, fw0, a1)
                                                a1 = op.fma_rn_f32(fx1, fw1, a1)
                                                a1 = op.fma_rn_f32(fx2, fw2, a1)
                                                a1 = op.fma_rn_f32(fx3, fw3, a1)
                                                a1 = op.fma_rn_f32(fx4, fw4, a1)
                                                a1 = op.fma_rn_f32(fx5, fw5, a1)
                                                a1 = op.fma_rn_f32(fx6, fw6, a1)
                                                a1 = op.fma_rn_f32(fx7, fw7, a1)
                                            elif bi == 2:
                                                a2 = op.fma_rn_f32(fx0, fw0, a2)
                                                a2 = op.fma_rn_f32(fx1, fw1, a2)
                                                a2 = op.fma_rn_f32(fx2, fw2, a2)
                                                a2 = op.fma_rn_f32(fx3, fw3, a2)
                                                a2 = op.fma_rn_f32(fx4, fw4, a2)
                                                a2 = op.fma_rn_f32(fx5, fw5, a2)
                                                a2 = op.fma_rn_f32(fx6, fw6, a2)
                                                a2 = op.fma_rn_f32(fx7, fw7, a2)
                                            elif bi == 3:
                                                a3 = op.fma_rn_f32(fx0, fw0, a3)
                                                a3 = op.fma_rn_f32(fx1, fw1, a3)
                                                a3 = op.fma_rn_f32(fx2, fw2, a3)
                                                a3 = op.fma_rn_f32(fx3, fw3, a3)
                                                a3 = op.fma_rn_f32(fx4, fw4, a3)
                                                a3 = op.fma_rn_f32(fx5, fw5, a3)
                                                a3 = op.fma_rn_f32(fx6, fw6, a3)
                                                a3 = op.fma_rn_f32(fx7, fw7, a3)
                                            elif bi == 4:
                                                a4 = op.fma_rn_f32(fx0, fw0, a4)
                                                a4 = op.fma_rn_f32(fx1, fw1, a4)
                                                a4 = op.fma_rn_f32(fx2, fw2, a4)
                                                a4 = op.fma_rn_f32(fx3, fw3, a4)
                                                a4 = op.fma_rn_f32(fx4, fw4, a4)
                                                a4 = op.fma_rn_f32(fx5, fw5, a4)
                                                a4 = op.fma_rn_f32(fx6, fw6, a4)
                                                a4 = op.fma_rn_f32(fx7, fw7, a4)
                                            elif bi == 5:
                                                a5 = op.fma_rn_f32(fx0, fw0, a5)
                                                a5 = op.fma_rn_f32(fx1, fw1, a5)
                                                a5 = op.fma_rn_f32(fx2, fw2, a5)
                                                a5 = op.fma_rn_f32(fx3, fw3, a5)
                                                a5 = op.fma_rn_f32(fx4, fw4, a5)
                                                a5 = op.fma_rn_f32(fx5, fw5, a5)
                                                a5 = op.fma_rn_f32(fx6, fw6, a5)
                                                a5 = op.fma_rn_f32(fx7, fw7, a5)
                                            elif bi == 6:
                                                a6 = op.fma_rn_f32(fx0, fw0, a6)
                                                a6 = op.fma_rn_f32(fx1, fw1, a6)
                                                a6 = op.fma_rn_f32(fx2, fw2, a6)
                                                a6 = op.fma_rn_f32(fx3, fw3, a6)
                                                a6 = op.fma_rn_f32(fx4, fw4, a6)
                                                a6 = op.fma_rn_f32(fx5, fw5, a6)
                                                a6 = op.fma_rn_f32(fx6, fw6, a6)
                                                a6 = op.fma_rn_f32(fx7, fw7, a6)
                                            else:
                                                a7 = op.fma_rn_f32(fx0, fw0, a7)
                                                a7 = op.fma_rn_f32(fx1, fw1, a7)
                                                a7 = op.fma_rn_f32(fx2, fw2, a7)
                                                a7 = op.fma_rn_f32(fx3, fw3, a7)
                                                a7 = op.fma_rn_f32(fx4, fw4, a7)
                                                a7 = op.fma_rn_f32(fx5, fw5, a7)
                                                a7 = op.fma_rn_f32(fx6, fw6, a7)
                                                a7 = op.fma_rn_f32(fx7, fw7, a7)
                                        else:
                                            xr0, xr1, xr2, xr3 = op.ld_g_v4_b32(xbi)
                                            if bi == 0:
                                                xa, xb = _unpack_x2(xr0)
                                                a0 = op.fma_rn_f32(xa, fw0, a0)
                                                a0 = op.fma_rn_f32(xb, fw1, a0)
                                                xa, xb = _unpack_x2(xr1)
                                                a0 = op.fma_rn_f32(xa, fw2, a0)
                                                a0 = op.fma_rn_f32(xb, fw3, a0)
                                                xa, xb = _unpack_x2(xr2)
                                                a0 = op.fma_rn_f32(xa, fw4, a0)
                                                a0 = op.fma_rn_f32(xb, fw5, a0)
                                                xa, xb = _unpack_x2(xr3)
                                                a0 = op.fma_rn_f32(xa, fw6, a0)
                                                a0 = op.fma_rn_f32(xb, fw7, a0)
                                            elif bi == 1:
                                                xa, xb = _unpack_x2(xr0)
                                                a1 = op.fma_rn_f32(xa, fw0, a1)
                                                a1 = op.fma_rn_f32(xb, fw1, a1)
                                                xa, xb = _unpack_x2(xr1)
                                                a1 = op.fma_rn_f32(xa, fw2, a1)
                                                a1 = op.fma_rn_f32(xb, fw3, a1)
                                                xa, xb = _unpack_x2(xr2)
                                                a1 = op.fma_rn_f32(xa, fw4, a1)
                                                a1 = op.fma_rn_f32(xb, fw5, a1)
                                                xa, xb = _unpack_x2(xr3)
                                                a1 = op.fma_rn_f32(xa, fw6, a1)
                                                a1 = op.fma_rn_f32(xb, fw7, a1)
                                            elif bi == 2:
                                                xa, xb = _unpack_x2(xr0)
                                                a2 = op.fma_rn_f32(xa, fw0, a2)
                                                a2 = op.fma_rn_f32(xb, fw1, a2)
                                                xa, xb = _unpack_x2(xr1)
                                                a2 = op.fma_rn_f32(xa, fw2, a2)
                                                a2 = op.fma_rn_f32(xb, fw3, a2)
                                                xa, xb = _unpack_x2(xr2)
                                                a2 = op.fma_rn_f32(xa, fw4, a2)
                                                a2 = op.fma_rn_f32(xb, fw5, a2)
                                                xa, xb = _unpack_x2(xr3)
                                                a2 = op.fma_rn_f32(xa, fw6, a2)
                                                a2 = op.fma_rn_f32(xb, fw7, a2)
                                            elif bi == 3:
                                                xa, xb = _unpack_x2(xr0)
                                                a3 = op.fma_rn_f32(xa, fw0, a3)
                                                a3 = op.fma_rn_f32(xb, fw1, a3)
                                                xa, xb = _unpack_x2(xr1)
                                                a3 = op.fma_rn_f32(xa, fw2, a3)
                                                a3 = op.fma_rn_f32(xb, fw3, a3)
                                                xa, xb = _unpack_x2(xr2)
                                                a3 = op.fma_rn_f32(xa, fw4, a3)
                                                a3 = op.fma_rn_f32(xb, fw5, a3)
                                                xa, xb = _unpack_x2(xr3)
                                                a3 = op.fma_rn_f32(xa, fw6, a3)
                                                a3 = op.fma_rn_f32(xb, fw7, a3)
                                            elif bi == 4:
                                                xa, xb = _unpack_x2(xr0)
                                                a4 = op.fma_rn_f32(xa, fw0, a4)
                                                a4 = op.fma_rn_f32(xb, fw1, a4)
                                                xa, xb = _unpack_x2(xr1)
                                                a4 = op.fma_rn_f32(xa, fw2, a4)
                                                a4 = op.fma_rn_f32(xb, fw3, a4)
                                                xa, xb = _unpack_x2(xr2)
                                                a4 = op.fma_rn_f32(xa, fw4, a4)
                                                a4 = op.fma_rn_f32(xb, fw5, a4)
                                                xa, xb = _unpack_x2(xr3)
                                                a4 = op.fma_rn_f32(xa, fw6, a4)
                                                a4 = op.fma_rn_f32(xb, fw7, a4)
                                            elif bi == 5:
                                                xa, xb = _unpack_x2(xr0)
                                                a5 = op.fma_rn_f32(xa, fw0, a5)
                                                a5 = op.fma_rn_f32(xb, fw1, a5)
                                                xa, xb = _unpack_x2(xr1)
                                                a5 = op.fma_rn_f32(xa, fw2, a5)
                                                a5 = op.fma_rn_f32(xb, fw3, a5)
                                                xa, xb = _unpack_x2(xr2)
                                                a5 = op.fma_rn_f32(xa, fw4, a5)
                                                a5 = op.fma_rn_f32(xb, fw5, a5)
                                                xa, xb = _unpack_x2(xr3)
                                                a5 = op.fma_rn_f32(xa, fw6, a5)
                                                a5 = op.fma_rn_f32(xb, fw7, a5)
                                            elif bi == 6:
                                                xa, xb = _unpack_x2(xr0)
                                                a6 = op.fma_rn_f32(xa, fw0, a6)
                                                a6 = op.fma_rn_f32(xb, fw1, a6)
                                                xa, xb = _unpack_x2(xr1)
                                                a6 = op.fma_rn_f32(xa, fw2, a6)
                                                a6 = op.fma_rn_f32(xb, fw3, a6)
                                                xa, xb = _unpack_x2(xr2)
                                                a6 = op.fma_rn_f32(xa, fw4, a6)
                                                a6 = op.fma_rn_f32(xb, fw5, a6)
                                                xa, xb = _unpack_x2(xr3)
                                                a6 = op.fma_rn_f32(xa, fw6, a6)
                                                a6 = op.fma_rn_f32(xb, fw7, a6)
                                            else:
                                                xa, xb = _unpack_x2(xr0)
                                                a7 = op.fma_rn_f32(xa, fw0, a7)
                                                a7 = op.fma_rn_f32(xb, fw1, a7)
                                                xa, xb = _unpack_x2(xr1)
                                                a7 = op.fma_rn_f32(xa, fw2, a7)
                                                a7 = op.fma_rn_f32(xb, fw3, a7)
                                                xa, xb = _unpack_x2(xr2)
                                                a7 = op.fma_rn_f32(xa, fw4, a7)
                                                a7 = op.fma_rn_f32(xb, fw5, a7)
                                                xa, xb = _unpack_x2(xr3)
                                                a7 = op.fma_rn_f32(xa, fw6, a7)
                                                a7 = op.fma_rn_f32(xb, fw7, a7)
                            wp = wp + cutlass.Uint64(w_step)
                            scp = scp + cutlass.Uint64(sc_step)
                            xb_p = xb_p + cutlass.Uint64(x_step)
                            kidx = kidx + cutlass.Uint32(k_step)

                    a0 = op.subwarp_reduce_sum(a0, subwarp=sw)
                    if cutlass.const_expr(bt > 1):
                        if m_rem > cutlass.Uint32(1):
                            a1 = op.subwarp_reduce_sum(a1, subwarp=sw)
                        if m_rem > cutlass.Uint32(2):
                            a2 = op.subwarp_reduce_sum(a2, subwarp=sw)
                        if m_rem > cutlass.Uint32(3):
                            a3 = op.subwarp_reduce_sum(a3, subwarp=sw)
                    if cutlass.const_expr(bt == 8):
                        if m_rem > cutlass.Uint32(4):
                            a4 = op.subwarp_reduce_sum(a4, subwarp=sw)
                        if m_rem > cutlass.Uint32(5):
                            a5 = op.subwarp_reduce_sum(a5, subwarp=sw)
                        if m_rem > cutlass.Uint32(6):
                            a6 = op.subwarp_reduce_sum(a6, subwarp=sw)
                        if m_rem > cutlass.Uint32(7):
                            a7 = op.subwarp_reduce_sum(a7, subwarp=sw)

                    if cutlass.const_expr(wpr > 1):
                        if do_work & (lane == cutlass.Uint32(0)):
                            sr = sred_base + (warp << cutlass.Uint32(s_shift))
                            op.st_s_f32(sr, a0)
                            if cutlass.const_expr(bt > 1):
                                if m_rem > cutlass.Uint32(1):
                                    op.st_s_f32(sr + cutlass.Uint32(4), a1)
                                if m_rem > cutlass.Uint32(2):
                                    op.st_s_f32(sr + cutlass.Uint32(8), a2)
                                if m_rem > cutlass.Uint32(3):
                                    op.st_s_f32(sr + cutlass.Uint32(12), a3)
                            if cutlass.const_expr(bt == 8):
                                if m_rem > cutlass.Uint32(4):
                                    op.st_s_f32(sr + cutlass.Uint32(16), a4)
                                if m_rem > cutlass.Uint32(5):
                                    op.st_s_f32(sr + cutlass.Uint32(20), a5)
                                if m_rem > cutlass.Uint32(6):
                                    op.st_s_f32(sr + cutlass.Uint32(24), a6)
                                if m_rem > cutlass.Uint32(7):
                                    op.st_s_f32(sr + cutlass.Uint32(28), a7)
                        arch.sync_threads()
                        is_leader = (tid == cutlass.Uint32(0)) if cutlass.const_expr(wpr == 4) else ((tid & cutlass.Uint32(63)) == cutlass.Uint32(0))
                        if is_leader & (n < N):
                            sr = sred_base if cutlass.const_expr(wpr == 4) else (sred_base + (warp << cutlass.Uint32(s_shift)))
                            for wr in cutlass.range_constexpr(1, wpr):
                                base_w = cutlass.Uint32(wr * bt * 4)
                                a0 = op.add_f32(a0, op.ld_s_f32(sr + base_w))
                                if cutlass.const_expr(bt > 1):
                                    if m_rem > cutlass.Uint32(1):
                                        a1 = op.add_f32(a1, op.ld_s_f32(sr + base_w + cutlass.Uint32(4)))
                                    if m_rem > cutlass.Uint32(2):
                                        a2 = op.add_f32(a2, op.ld_s_f32(sr + base_w + cutlass.Uint32(8)))
                                    if m_rem > cutlass.Uint32(3):
                                        a3 = op.add_f32(a3, op.ld_s_f32(sr + base_w + cutlass.Uint32(12)))
                                if cutlass.const_expr(bt == 8):
                                    if m_rem > cutlass.Uint32(4):
                                        a4 = op.add_f32(a4, op.ld_s_f32(sr + base_w + cutlass.Uint32(16)))
                                    if m_rem > cutlass.Uint32(5):
                                        a5 = op.add_f32(a5, op.ld_s_f32(sr + base_w + cutlass.Uint32(20)))
                                    if m_rem > cutlass.Uint32(6):
                                        a6 = op.add_f32(a6, op.ld_s_f32(sr + base_w + cutlass.Uint32(24)))
                                    if m_rem > cutlass.Uint32(7):
                                        a7 = op.add_f32(a7, op.ld_s_f32(sr + base_w + cutlass.Uint32(28)))
                    else:
                        is_leader = (tid_row == cutlass.Uint32(0)) & (n < N)

                    if is_leader & (n < N):
                        f_s2 = arch.inline_ptx(
                            "{ .reg .pred p; setp.ne.u64 p, {$r0}, 0; mov.f32 {$w0}, {$r1}; @p ld.global.nc.f32 {$w0}, [{$r0}]; }",
                            write_only_types=[cutlass.Float32],
                            read_only_args=[s2_ptr, s2_val],
                        )
                        f_bias = cutlass.Float32(0.0)
                        if cutlass.const_expr(b_dt != "none"):
                            b_sh = cutlass.const_expr(2 if b_dt == "float32" else 1)
                            f_bias = op.load_elem_f32(bias_ptr + (cutlass.Uint64(n) << cutlass.Uint64(b_sh)), dt=b_dt, nc=True)
                        f_epi = cutlass.Float32(0.0)
                        if cutlass.const_expr(epi == "row_mul"):
                            f_epi = op.load_elem_f32(epi_ptr + (cutlass.Uint64(n) << cutlass.Uint64(x_shift)), dt=x_dt, nc=True)
                        y_off = (cutlass.Uint64(m0) * cutlass.Uint64(N) + cutlass.Uint64(n)) << cutlass.Uint64(x_shift)
                        yp = y_ptr + y_off
                        ep_base = cutlass.select_(epi_ptr != cutlass.Uint64(0), epi_ptr, y_ptr)
                        ep = ep_base + y_off
                        ystr = cutlass.Uint64(N) << cutlass.Uint64(x_shift)
                        _store_one_out(yp, ep, a0, f_s2, f_bias, f_epi)
                        if cutlass.const_expr(bt > 1):
                            if m_rem > cutlass.Uint32(1):
                                _store_one_out(yp + ystr, ep + ystr, a1, f_s2, f_bias, f_epi)
                            if m_rem > cutlass.Uint32(2):
                                _store_one_out(yp + ystr * cutlass.Uint64(2), ep + ystr * cutlass.Uint64(2), a2, f_s2, f_bias, f_epi)
                            if m_rem > cutlass.Uint32(3):
                                _store_one_out(yp + ystr * cutlass.Uint64(3), ep + ystr * cutlass.Uint64(3), a3, f_s2, f_bias, f_epi)
                        if cutlass.const_expr(bt == 8):
                            if m_rem > cutlass.Uint32(4):
                                _store_one_out(yp + ystr * cutlass.Uint64(4), ep + ystr * cutlass.Uint64(4), a4, f_s2, f_bias, f_epi)
                            if m_rem > cutlass.Uint32(5):
                                _store_one_out(yp + ystr * cutlass.Uint64(5), ep + ystr * cutlass.Uint64(5), a5, f_s2, f_bias, f_epi)
                            if m_rem > cutlass.Uint32(6):
                                _store_one_out(yp + ystr * cutlass.Uint64(6), ep + ystr * cutlass.Uint64(6), a6, f_s2, f_bias, f_epi)
                            if m_rem > cutlass.Uint32(7):
                                _store_one_out(yp + ystr * cutlass.Uint64(7), ep + ystr * cutlass.Uint64(7), a7, f_s2, f_bias, f_epi)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        x_ptr: cutlass.Uint64,
        w_ptr: cutlass.Uint64,
        sc_ptr: cutlass.Uint64,
        s2_ptr: cutlass.Uint64,
        s2_val: cutlass.Float32,
        y_ptr: cutlass.Uint64,
        bias_ptr: cutlass.Uint64,
        epi_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        N: cutlass.Uint32,
        K: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _nvfp4_gemv_kernel(x_ptr, w_ptr, sc_ptr, s2_ptr, s2_val, y_ptr, bias_ptr, epi_ptr, M, N, K).launch(
            grid=(grid_x, grid_y, 1),
            block=(128, 1, 1),
            min_blocks_per_mp=(
                8
                if (
                    use_smem
                    and not (x_dt == "float32" and bt == 8 and use_l2)
                    and not (bt == 8 and wpr == 4 and use_l2 and (b_dt != "none" or epi != "none"))
                )
                else (12 if (not use_smem and bt == 1 and wpr == 2 and not use_clc and not use_l2 and x_dt != "float32") else 0)
            ),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Float32(1.0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(bt),
        cutlass.Uint32(256),
        cutlass.Uint32(256),
        cutlass.Int32(64),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


# ---------------------------------------------------------------------------
# 4. Tier-1A OCP MXFP8 Decode GEMV (SMEM X-staging, SM10x v8, wpr, subwarp, CLC)
# ---------------------------------------------------------------------------


def make_mxfp8_gemv_kernel(
    *,
    x_dtype: str = "bfloat16",
    bias_dtype: str = "none",
    b_tile: int = 1,
    pdl: bool = True,
    epilogue: str = "none",
    warps_per_row: int = 1,
    subwarp: int = 32,
    v8_256b: bool = False,
    use_clc: bool = False,
    l2_256b: bool = False,
):
    """Build CuTe DSL OCP MXFP8 decode GEMV factory (0-bit parity across ``b_tile in {1,4,8}``)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    op = _ops()
    ao = op.ao
    compute_smem_x_setup, stage_smem_x_cp_async = _make_smem_x_helpers(op)

    x_dt = str(x_dtype)
    b_dt = str(bias_dtype)
    bt = int(b_tile)
    epi = str(epilogue)
    wpr = int(warps_per_row)
    sw = int(subwarp)
    use_v8 = bool(v8_256b)
    if use_v8 and bt > 1:
        raise ValueError(f"make_mxfp8_gemv_kernel: v8_256b=True requires b_tile=1, got b_tile={bt}")
    clc = bool(use_clc)
    use_pdl = bool(pdl)
    use_l2 = bool(l2_256b)

    lanes_per_row = wpr * sw
    lpr_log2 = {8: 3, 16: 4, 32: 5, 64: 6, 128: 7}[lanes_per_row]
    rpc_log2 = 7 - lpr_log2
    k_per_lane = 32 if use_v8 else 16
    k_shift = 5 if use_v8 else 4
    k_step = lanes_per_row * k_per_lane
    w_step = k_step
    sc_step = k_step // 32
    x_shift = 2 if x_dt == "float32" else 1
    x_step = k_step << x_shift
    x_half8_bytes = 32 if x_dt == "float32" else 16
    use_smem, bt_stage, tok_bytes, nchunks, swiz_shift, elems_per_chunk = _smem_x_config(
        bt, k_step, k_per_lane, x_dt, wpr=wpr
    )
    n_stages = (bt // bt_stage) if use_smem else 1
    needs_n_valid = sw < 32 or wpr == 2 or (use_smem and wpr == 1)
    s_shift = {1: 2, 4: 4, 8: 5}[bt]

    @cute.jit
    def _unpack_x2(xr: cutlass.Uint32):
        if cutlass.const_expr(x_dt == "bfloat16"):
            return op.unpack_bf16x2(xr)
        return op.unpack_f16x2(xr)

    @cute.jit
    def _store_one_out(
        yp: cutlass.Uint64,
        ep: cutlass.Uint64,
        val: cutlass.Float32,
        f_bias: cutlass.Float32,
        f_epi: cutlass.Float32,
    ):
        v = val
        if cutlass.const_expr(b_dt != "none"):
            v = op.add_f32(v, f_bias)
        if cutlass.const_expr(epi == "relu2"):
            v = op.max_f32(v, cutlass.Float32(0.0))
            v = op.mul_f32(v, v)
        elif cutlass.const_expr(epi == "row_mul"):
            v = op.mul_f32(v, f_epi)
        elif cutlass.const_expr(epi == "res_add"):
            rv = op.load_elem_f32(ep, dt=x_dt, nc=False)
            v = op.add_f32(v, rv)
        op.store_elem_f32(yp, v, dt=x_dt)

    @cute.jit
    def _ld_w_sc_pred(wp_a: cutlass.Uint64, scp_a: cutlass.Uint64, pred_u: cutlass.Uint32):
        w_op = (
            "ld.global.nc.L1::no_allocate.L2::256B.v4.b32"
            if use_l2
            else "ld.global.nc.L1::no_allocate.v4.b32"
        )
        w0, w1, w2, w3 = arch.inline_ptx(
            f"{{ .reg .pred p; setp.ne.u32 p, {{$r1}}, 0; @p {w_op} {{{{$w0}}, {{$w1}}, {{$w2}}, {{$w3}}}}, [{{$r0}}]; }}",
            write_only_types=[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32],
            read_only_args=[wp_a, pred_u],
        )
        sc_u8 = arch.inline_ptx(
            "{ .reg .pred p; setp.ne.u32 p, {$r1}, 0; @p ld.global.nc.u8 {$w0}, [{$r0}]; }",
            write_only_types=[cutlass.Uint32],
            read_only_args=[scp_a, pred_u],
        )
        return w0, w1, w2, w3, sc_u8

    @cute.jit
    def _mxfp8_v8_kloop(
        wp_init: cutlass.Uint64,
        scp_init: cutlass.Uint64,
        xb_init: cutlass.Uint64,
        kidx_init: cutlass.Uint32,
        K: cutlass.Uint32,
    ) -> cutlass.Float32:
        acc0 = cutlass.Float32(0.0)
        wp = wp_init
        scp = scp_init
        xb_p = xb_init
        kidx = kidx_init
        while kidx < K:
            w0, w1, w2, w3, w4, w5, w6, w7 = op.ld_g_nc_v8(wp, l2_256b=True)
            sc_u8 = op.ld_g_u8(scp, nc=True)
            f_sc = op.ue8m0_to_f32(sc_u8)
            f_ld0 = cutlass.Float32(0.0)
            for hi in cutlass.range_constexpr(4):
                wa = w0 if hi == 0 else (w2 if hi == 1 else (w4 if hi == 2 else w6))
                wb = w1 if hi == 0 else (w3 if hi == 1 else (w5 if hi == 2 else w7))
                xp = xb_p + cutlass.Uint64(hi * x_half8_bytes)
                if cutlass.const_expr(x_dt == "float32"):
                    for pi in cutlass.range_constexpr(2):
                        wreg = wa if pi == 0 else wb
                        fx0, fx1, fx2, fx3 = op.ld_g_v4_f32(xp + cutlass.Uint64(pi * 16))
                        fw0, fw1 = op.e4m3x2_u32_half_to_f32x2(wreg, high=False)
                        f_ld0 = op.fma_rn_f32(fx0, fw0, f_ld0)
                        f_ld0 = op.fma_rn_f32(fx1, fw1, f_ld0)
                        fw2, fw3 = op.e4m3x2_u32_half_to_f32x2(wreg, high=True)
                        f_ld0 = op.fma_rn_f32(fx2, fw2, f_ld0)
                        f_ld0 = op.fma_rn_f32(fx3, fw3, f_ld0)
                else:
                    xr0, xr1, xr2, xr3 = op.ld_g_v4_b32(xp)
                    fw0, fw1 = op.e4m3x2_u32_half_to_f32x2(wa, high=False)
                    xa, xb = _unpack_x2(xr0)
                    f_ld0 = op.fma_rn_f32(xa, fw0, f_ld0)
                    f_ld0 = op.fma_rn_f32(xb, fw1, f_ld0)
                    fw2, fw3 = op.e4m3x2_u32_half_to_f32x2(wa, high=True)
                    xa, xb = _unpack_x2(xr1)
                    f_ld0 = op.fma_rn_f32(xa, fw2, f_ld0)
                    f_ld0 = op.fma_rn_f32(xb, fw3, f_ld0)
                    fw4, fw5 = op.e4m3x2_u32_half_to_f32x2(wb, high=False)
                    xa, xb = _unpack_x2(xr2)
                    f_ld0 = op.fma_rn_f32(xa, fw4, f_ld0)
                    f_ld0 = op.fma_rn_f32(xb, fw5, f_ld0)
                    fw6, fw7 = op.e4m3x2_u32_half_to_f32x2(wb, high=True)
                    xa, xb = _unpack_x2(xr3)
                    f_ld0 = op.fma_rn_f32(xa, fw6, f_ld0)
                    f_ld0 = op.fma_rn_f32(xb, fw7, f_ld0)
            acc0 = op.fma_rn_f32(f_ld0, f_sc, acc0)
            wp = wp + cutlass.Uint64(w_step)
            scp = scp + cutlass.Uint64(sc_step)
            xb_p = xb_p + cutlass.Uint64(x_step)
            kidx = kidx + cutlass.Uint32(k_step)
        return acc0

    @cute.kernel
    def _mxfp8_gemv_kernel(
        x_ptr: cutlass.Uint64,
        w_ptr: cutlass.Uint64,
        sc_ptr: cutlass.Uint64,
        y_ptr: cutlass.Uint64,
        bias_ptr: cutlass.Uint64,
        epi_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        N: cutlass.Uint32,
        K: cutlass.Uint32,
    ):
        tid_i, _, _ = arch.thread_idx()
        bx_i, by_i, _ = arch.block_idx()
        tid = cutlass.Uint32(tid_i)

        if cutlass.const_expr(use_smem):
            sX_ptr = arch.alloc_smem(cutlass.Uint32, (bt_stage * tok_bytes) // 4, alignment=32)
            sx_base = op.smem_ptr_u32(sX_ptr)
        else:
            sx_base = cutlass.Uint32(0)
        if cutlass.const_expr(wpr > 1):
            s_red_ptr = arch.alloc_smem(cutlass.Float32, 4 * bt, alignment=16)
            sred_base = op.smem_ptr_u32(s_red_ptr)
        else:
            sred_base = cutlass.Uint32(0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if cutlass.const_expr(clc):
            s_clc = arch.alloc_smem(cutlass.Uint128, 1, alignment=16)
            s_mbar = arch.alloc_smem(cutlass.Uint64, 1, alignment=8)
            if tid == cutlass.Uint32(0):
                arch.mbarrier_init(s_mbar, 1)
            arch.mbarrier_init_fence()
            arch.sync_threads()
            clc_phase = cutlass.Int32(0)
            cur_bx = cutlass.Uint32(bx_i)
            cur_by = cutlass.Uint32(by_i)
            clc_keep = cutlass.Int32(1)
            while clc_keep != cutlass.Int32(0):
                if tid == cutlass.Uint32(0):
                    arch.mbarrier_arrive_and_expect_tx(s_mbar, 16)
                    arch.issue_clc_query(s_mbar, s_clc, multicast=False)
                warp = tid >> cutlass.Uint32(5)
                lane = tid & cutlass.Uint32(31)
                n = (cur_bx << cutlass.Uint32(2)) + warp
                m0 = cur_by
                if (m0 < M) & (n < N):
                    acc0 = cutlass.Float32(0.0)
                    kidx = lane << cutlass.Uint32(k_shift)
                    if kidx < K:
                        ngrp = K >> cutlass.Uint32(5)
                        wp = w_ptr + cutlass.Uint64(n) * cutlass.Uint64(K) + cutlass.Uint64(kidx)
                        scp = sc_ptr + cutlass.Uint64(n) * cutlass.Uint64(ngrp) + cutlass.Uint64(kidx >> cutlass.Uint32(5))
                        xb_p = x_ptr + ((cutlass.Uint64(m0) * cutlass.Uint64(K) + cutlass.Uint64(kidx)) << cutlass.Uint64(x_shift))
                        if cutlass.const_expr(use_v8):
                            acc0 = _mxfp8_v8_kloop(wp, scp, xb_p, kidx, K)
                        else:
                            while kidx < K:
                                w0, w1, w2, w3 = op.ld_g_nc_l1na_v4(wp, l2_256b=use_l2)
                                sc_u8 = op.ld_g_u8(scp, nc=True)
                                f_sc = op.ue8m0_to_f32(sc_u8)
                                f_ld0 = cutlass.Float32(0.0)
                                for hi in cutlass.range_constexpr(2):
                                    wa = w0 if hi == 0 else w2
                                    wb = w1 if hi == 0 else w3
                                    fw0, fw1, fw2, fw3 = op.e4m3x4_u32_to_f32x4(wa)
                                    fw4, fw5, fw6, fw7 = op.e4m3x4_u32_to_f32x4(wb)
                                    xp = xb_p + cutlass.Uint64(hi * x_half8_bytes)
                                    if cutlass.const_expr(x_dt == "float32"):
                                        fx0, fx1, fx2, fx3 = op.ld_g_v4_f32(xp)
                                        fx4, fx5, fx6, fx7 = op.ld_g_v4_f32(xp + cutlass.Uint64(16))
                                        f_ld0 = op.fma_rn_f32(fx0, fw0, f_ld0)
                                        f_ld0 = op.fma_rn_f32(fx1, fw1, f_ld0)
                                        f_ld0 = op.fma_rn_f32(fx2, fw2, f_ld0)
                                        f_ld0 = op.fma_rn_f32(fx3, fw3, f_ld0)
                                        f_ld0 = op.fma_rn_f32(fx4, fw4, f_ld0)
                                        f_ld0 = op.fma_rn_f32(fx5, fw5, f_ld0)
                                        f_ld0 = op.fma_rn_f32(fx6, fw6, f_ld0)
                                        f_ld0 = op.fma_rn_f32(fx7, fw7, f_ld0)
                                    else:
                                        xr0, xr1, xr2, xr3 = op.ld_g_v4_b32(xp)
                                        xa, xb = _unpack_x2(xr0)
                                        f_ld0 = op.fma_rn_f32(xa, fw0, f_ld0)
                                        f_ld0 = op.fma_rn_f32(xb, fw1, f_ld0)
                                        xa, xb = _unpack_x2(xr1)
                                        f_ld0 = op.fma_rn_f32(xa, fw2, f_ld0)
                                        f_ld0 = op.fma_rn_f32(xb, fw3, f_ld0)
                                        xa, xb = _unpack_x2(xr2)
                                        f_ld0 = op.fma_rn_f32(xa, fw4, f_ld0)
                                        f_ld0 = op.fma_rn_f32(xb, fw5, f_ld0)
                                        xa, xb = _unpack_x2(xr3)
                                        f_ld0 = op.fma_rn_f32(xa, fw6, f_ld0)
                                        f_ld0 = op.fma_rn_f32(xb, fw7, f_ld0)
                                acc0 = op.fma_rn_f32(f_ld0, f_sc, acc0)
                                wp = wp + cutlass.Uint64(w_step)
                                scp = scp + cutlass.Uint64(sc_step)
                                xb_p = xb_p + cutlass.Uint64(x_step)
                                kidx = kidx + cutlass.Uint32(k_step)
                    acc0 = op.subwarp_reduce_sum(acc0, subwarp=32)
                    if lane == cutlass.Uint32(0):
                        f_bias = cutlass.Float32(0.0)
                        if cutlass.const_expr(b_dt != "none"):
                            b_sh = cutlass.const_expr(2 if b_dt == "float32" else 1)
                            f_bias = op.load_elem_f32(bias_ptr + (cutlass.Uint64(n) << cutlass.Uint64(b_sh)), dt=b_dt, nc=True)
                        f_epi = cutlass.Float32(0.0)
                        if cutlass.const_expr(epi == "row_mul"):
                            f_epi = op.load_elem_f32(epi_ptr + (cutlass.Uint64(n) << cutlass.Uint64(x_shift)), dt=x_dt, nc=True)
                        y_off = (cutlass.Uint64(m0) * cutlass.Uint64(N) + cutlass.Uint64(n)) << cutlass.Uint64(x_shift)
                        yp = y_ptr + y_off
                        ep = cutlass.select_(epi_ptr != cutlass.Uint64(0), epi_ptr, y_ptr) + y_off
                        _store_one_out(yp, ep, acc0, f_bias, f_epi)
                arch.mbarrier_wait(s_mbar, clc_phase)
                clc_phase = clc_phase ^ cutlass.Int32(1)
                arch.fence_proxy("async.shared", space="cta")
                nx, ny, _, clc_keep = arch.clc_response(s_clc)
                arch.sync_threads()
                cur_bx = cutlass.Uint32(nx)
                cur_by = cutlass.Uint32(ny)
        else:
            bx = cutlass.Uint32(bx_i)
            by = cutlass.Uint32(by_i)
            warp = tid >> cutlass.Uint32(5)
            lane = tid & cutlass.Uint32(31)
            m0 = by * cutlass.Uint32(bt)

            if cutlass.const_expr(use_smem):
                n_base = bx if cutlass.const_expr(wpr == 4) else (bx << cutlass.Uint32(rpc_log2))
                if (m0 < M) & (n_base < N):
                    n = n_base if cutlass.const_expr(wpr == 4) else (n_base + (tid >> cutlass.Uint32(lpr_log2)))
                    tid_row = tid if cutlass.const_expr(wpr == 4) else (tid & cutlass.Uint32(lanes_per_row - 1))
                    n_valid = (n < N) if cutlass.const_expr(needs_n_valid) else (n_base < N)
                    m_rem = M - m0

                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    a2 = cutlass.Float32(0.0)
                    a3 = cutlass.Float32(0.0)
                    a4 = cutlass.Float32(0.0)
                    a5 = cutlass.Float32(0.0)
                    a6 = cutlass.Float32(0.0)
                    a7 = cutlass.Float32(0.0)

                    if K > cutlass.Uint32(0):
                        kidx0 = tid_row << cutlass.Uint32(4)
                        ngrp = K >> cutlass.Uint32(5)
                        wp = w_ptr + cutlass.Uint64(n) * cutlass.Uint64(K) + cutlass.Uint64(kidx0)
                        scp = sc_ptr + cutlass.Uint64(n) * cutlass.Uint64(ngrp) + cutlass.Uint64(kidx0 >> cutlass.Uint32(5))
                        off0, sx_w, xb_p = compute_smem_x_setup(
                            tid,
                            tid_row,
                            m0,
                            K,
                            x_ptr,
                            sx_base,
                            nchunks,
                            tok_bytes,
                            swiz_shift,
                            2 if x_dt == "float32" else 1,
                            elems_per_chunk,
                            x_shift,
                        )
                        sxp0 = sx_base + off0
                        kbase = cutlass.Uint32(0)
                        while kbase < K:
                            if cutlass.const_expr(bt == 8 or use_l2):
                                tid_k = op.read_tid_x_volatile()
                                tr_k = tid_k if cutlass.const_expr(wpr == 4) else (tid_k & cutlass.Uint32(lanes_per_row - 1))
                                p_work_b = (kbase + (tr_k << cutlass.Uint32(4))) < K
                            else:
                                tid_k = tid
                                p_work_b = (kbase + kidx0) < K
                            if cutlass.const_expr(needs_n_valid):
                                p_work_b = p_work_b & n_valid
                            p_work_u = cutlass.select_(p_work_b, cutlass.Uint32(1), cutlass.Uint32(0))

                            overlap_w = cutlass.const_expr(sw == 32 and wpr == 1)
                            if cutlass.const_expr(not overlap_w):
                                w0, w1, w2, w3 = op.ld_g_nc_l1na_v4_pred_z(wp, p_work_u, l2_256b=use_l2)
                                sc_u8 = op.ld_g_nc_u8_pred_z(scp, p_work_u)

                            for stage_i in cutlass.range_constexpr(n_stages):
                                bi_start = stage_i * bt_stage
                                stage_smem_x_cp_async(
                                    tid_k,
                                    kbase,
                                    K,
                                    m_rem,
                                    x_ptr,
                                    xb_p,
                                    sx_w,
                                    nchunks,
                                    tok_bytes,
                                    elems_per_chunk,
                                    x_shift,
                                    bt_stage,
                                    bi_start,
                                )
                                if cutlass.const_expr(overlap_w and stage_i == 0):
                                    # Overlap weight/scale LDG between cp.async commit and wait_group(0)
                                    w0, w1, w2, w3, sc_u8 = _ld_w_sc_pred(wp, scp, p_work_u)
                                arch.cp_async_wait_group(0)
                                arch.sync_threads()

                                if p_work_b:
                                    f_sc = op.ue8m0_to_f32(sc_u8)
                                    ld0 = cutlass.Float32(0.0)
                                    ld1 = cutlass.Float32(0.0)
                                    ld2 = cutlass.Float32(0.0)
                                    ld3 = cutlass.Float32(0.0)
                                    ld4 = cutlass.Float32(0.0)
                                    ld5 = cutlass.Float32(0.0)
                                    ld6 = cutlass.Float32(0.0)
                                    ld7 = cutlass.Float32(0.0)
                                    if cutlass.const_expr(x_dt == "float32"):
                                        for h_chunk_i in cutlass.range(4, unroll=1):
                                            h_chunk = cutlass.Uint32(h_chunk_i)
                                            w01 = cutlass.select_(h_chunk == cutlass.Uint32(0), w0, w1)
                                            w23 = cutlass.select_(h_chunk == cutlass.Uint32(2), w2, w3)
                                            wreg = cutlass.select_(h_chunk < cutlass.Uint32(2), w01, w23)
                                            fw0, fw1, fw2, fw3 = op.e4m3x4_u32_to_f32x4(wreg)
                                            sxp = sx_base + (off0 ^ (h_chunk << cutlass.Uint32(4)))
                                            for bi_loc in cutlass.range_constexpr(4):
                                                fx0, fx1, fx2, fx3 = op.ld_s_v4_f32(
                                                    sxp, imm_off=bi_loc * tok_bytes
                                                )
                                                if bi_loc == 0:
                                                    ld0 = op.fma_rn_f32(fx0, fw0, ld0)
                                                    ld0 = op.fma_rn_f32(fx1, fw1, ld0)
                                                    ld0 = op.fma_rn_f32(fx2, fw2, ld0)
                                                    ld0 = op.fma_rn_f32(fx3, fw3, ld0)
                                                elif bi_loc == 1:
                                                    ld1 = op.fma_rn_f32(fx0, fw0, ld1)
                                                    ld1 = op.fma_rn_f32(fx1, fw1, ld1)
                                                    ld1 = op.fma_rn_f32(fx2, fw2, ld1)
                                                    ld1 = op.fma_rn_f32(fx3, fw3, ld1)
                                                elif bi_loc == 2:
                                                    ld2 = op.fma_rn_f32(fx0, fw0, ld2)
                                                    ld2 = op.fma_rn_f32(fx1, fw1, ld2)
                                                    ld2 = op.fma_rn_f32(fx2, fw2, ld2)
                                                    ld2 = op.fma_rn_f32(fx3, fw3, ld2)
                                                else:
                                                    ld3 = op.fma_rn_f32(fx0, fw0, ld3)
                                                    ld3 = op.fma_rn_f32(fx1, fw1, ld3)
                                                    ld3 = op.fma_rn_f32(fx2, fw2, ld3)
                                                    ld3 = op.fma_rn_f32(fx3, fw3, ld3)
                                    else:
                                        for hi in cutlass.range_constexpr(2):
                                            wa = w0 if hi == 0 else w2
                                            wb = w1 if hi == 0 else w3
                                            fw0, fw1, fw2, fw3 = op.e4m3x4_u32_to_f32x4(wa)
                                            fw4, fw5, fw6, fw7 = op.e4m3x4_u32_to_f32x4(wb)
                                            sxp = sxp0 if hi == 0 else (sxp0 ^ cutlass.Uint32(16))
                                            for bi_loc in cutlass.range_constexpr(bt_stage):
                                                xr0, xr1, xr2, xr3 = op.ld_s_v4_b32(
                                                    sxp, imm_off=bi_loc * tok_bytes
                                                )
                                                if bi_loc == 0:
                                                    xa, xb = _unpack_x2(xr0)
                                                    ld0 = op.fma_rn_f32(xa, fw0, ld0)
                                                    ld0 = op.fma_rn_f32(xb, fw1, ld0)
                                                    xa, xb = _unpack_x2(xr1)
                                                    ld0 = op.fma_rn_f32(xa, fw2, ld0)
                                                    ld0 = op.fma_rn_f32(xb, fw3, ld0)
                                                    xa, xb = _unpack_x2(xr2)
                                                    ld0 = op.fma_rn_f32(xa, fw4, ld0)
                                                    ld0 = op.fma_rn_f32(xb, fw5, ld0)
                                                    xa, xb = _unpack_x2(xr3)
                                                    ld0 = op.fma_rn_f32(xa, fw6, ld0)
                                                    ld0 = op.fma_rn_f32(xb, fw7, ld0)
                                                elif bi_loc == 1:
                                                    xa, xb = _unpack_x2(xr0)
                                                    ld1 = op.fma_rn_f32(xa, fw0, ld1)
                                                    ld1 = op.fma_rn_f32(xb, fw1, ld1)
                                                    xa, xb = _unpack_x2(xr1)
                                                    ld1 = op.fma_rn_f32(xa, fw2, ld1)
                                                    ld1 = op.fma_rn_f32(xb, fw3, ld1)
                                                    xa, xb = _unpack_x2(xr2)
                                                    ld1 = op.fma_rn_f32(xa, fw4, ld1)
                                                    ld1 = op.fma_rn_f32(xb, fw5, ld1)
                                                    xa, xb = _unpack_x2(xr3)
                                                    ld1 = op.fma_rn_f32(xa, fw6, ld1)
                                                    ld1 = op.fma_rn_f32(xb, fw7, ld1)
                                                elif bi_loc == 2:
                                                    xa, xb = _unpack_x2(xr0)
                                                    ld2 = op.fma_rn_f32(xa, fw0, ld2)
                                                    ld2 = op.fma_rn_f32(xb, fw1, ld2)
                                                    xa, xb = _unpack_x2(xr1)
                                                    ld2 = op.fma_rn_f32(xa, fw2, ld2)
                                                    ld2 = op.fma_rn_f32(xb, fw3, ld2)
                                                    xa, xb = _unpack_x2(xr2)
                                                    ld2 = op.fma_rn_f32(xa, fw4, ld2)
                                                    ld2 = op.fma_rn_f32(xb, fw5, ld2)
                                                    xa, xb = _unpack_x2(xr3)
                                                    ld2 = op.fma_rn_f32(xa, fw6, ld2)
                                                    ld2 = op.fma_rn_f32(xb, fw7, ld2)
                                                elif bi_loc == 3:
                                                    xa, xb = _unpack_x2(xr0)
                                                    ld3 = op.fma_rn_f32(xa, fw0, ld3)
                                                    ld3 = op.fma_rn_f32(xb, fw1, ld3)
                                                    xa, xb = _unpack_x2(xr1)
                                                    ld3 = op.fma_rn_f32(xa, fw2, ld3)
                                                    ld3 = op.fma_rn_f32(xb, fw3, ld3)
                                                    xa, xb = _unpack_x2(xr2)
                                                    ld3 = op.fma_rn_f32(xa, fw4, ld3)
                                                    ld3 = op.fma_rn_f32(xb, fw5, ld3)
                                                    xa, xb = _unpack_x2(xr3)
                                                    ld3 = op.fma_rn_f32(xa, fw6, ld3)
                                                    ld3 = op.fma_rn_f32(xb, fw7, ld3)
                                                elif bi_loc == 4:
                                                    xa, xb = _unpack_x2(xr0)
                                                    ld4 = op.fma_rn_f32(xa, fw0, ld4)
                                                    ld4 = op.fma_rn_f32(xb, fw1, ld4)
                                                    xa, xb = _unpack_x2(xr1)
                                                    ld4 = op.fma_rn_f32(xa, fw2, ld4)
                                                    ld4 = op.fma_rn_f32(xb, fw3, ld4)
                                                    xa, xb = _unpack_x2(xr2)
                                                    ld4 = op.fma_rn_f32(xa, fw4, ld4)
                                                    ld4 = op.fma_rn_f32(xb, fw5, ld4)
                                                    xa, xb = _unpack_x2(xr3)
                                                    ld4 = op.fma_rn_f32(xa, fw6, ld4)
                                                    ld4 = op.fma_rn_f32(xb, fw7, ld4)
                                                elif bi_loc == 5:
                                                    xa, xb = _unpack_x2(xr0)
                                                    ld5 = op.fma_rn_f32(xa, fw0, ld5)
                                                    ld5 = op.fma_rn_f32(xb, fw1, ld5)
                                                    xa, xb = _unpack_x2(xr1)
                                                    ld5 = op.fma_rn_f32(xa, fw2, ld5)
                                                    ld5 = op.fma_rn_f32(xb, fw3, ld5)
                                                    xa, xb = _unpack_x2(xr2)
                                                    ld5 = op.fma_rn_f32(xa, fw4, ld5)
                                                    ld5 = op.fma_rn_f32(xb, fw5, ld5)
                                                    xa, xb = _unpack_x2(xr3)
                                                    ld5 = op.fma_rn_f32(xa, fw6, ld5)
                                                    ld5 = op.fma_rn_f32(xb, fw7, ld5)
                                                elif bi_loc == 6:
                                                    xa, xb = _unpack_x2(xr0)
                                                    ld6 = op.fma_rn_f32(xa, fw0, ld6)
                                                    ld6 = op.fma_rn_f32(xb, fw1, ld6)
                                                    xa, xb = _unpack_x2(xr1)
                                                    ld6 = op.fma_rn_f32(xa, fw2, ld6)
                                                    ld6 = op.fma_rn_f32(xb, fw3, ld6)
                                                    xa, xb = _unpack_x2(xr2)
                                                    ld6 = op.fma_rn_f32(xa, fw4, ld6)
                                                    ld6 = op.fma_rn_f32(xb, fw5, ld6)
                                                    xa, xb = _unpack_x2(xr3)
                                                    ld6 = op.fma_rn_f32(xa, fw6, ld6)
                                                    ld6 = op.fma_rn_f32(xb, fw7, ld6)
                                                else:
                                                    xa, xb = _unpack_x2(xr0)
                                                    ld7 = op.fma_rn_f32(xa, fw0, ld7)
                                                    ld7 = op.fma_rn_f32(xb, fw1, ld7)
                                                    xa, xb = _unpack_x2(xr1)
                                                    ld7 = op.fma_rn_f32(xa, fw2, ld7)
                                                    ld7 = op.fma_rn_f32(xb, fw3, ld7)
                                                    xa, xb = _unpack_x2(xr2)
                                                    ld7 = op.fma_rn_f32(xa, fw4, ld7)
                                                    ld7 = op.fma_rn_f32(xb, fw5, ld7)
                                                    xa, xb = _unpack_x2(xr3)
                                                    ld7 = op.fma_rn_f32(xa, fw6, ld7)
                                                    ld7 = op.fma_rn_f32(xb, fw7, ld7)
                                    if cutlass.const_expr(bt_stage == 8):
                                        a0 = op.fma_rn_f32(ld0, f_sc, a0)
                                        a1 = op.fma_rn_f32(ld1, f_sc, a1)
                                        a2 = op.fma_rn_f32(ld2, f_sc, a2)
                                        a3 = op.fma_rn_f32(ld3, f_sc, a3)
                                        a4 = op.fma_rn_f32(ld4, f_sc, a4)
                                        a5 = op.fma_rn_f32(ld5, f_sc, a5)
                                        a6 = op.fma_rn_f32(ld6, f_sc, a6)
                                        a7 = op.fma_rn_f32(ld7, f_sc, a7)
                                    elif cutlass.const_expr(bi_start == 0):
                                        a0 = op.fma_rn_f32(ld0, f_sc, a0)
                                        a1 = op.fma_rn_f32(ld1, f_sc, a1)
                                        a2 = op.fma_rn_f32(ld2, f_sc, a2)
                                        a3 = op.fma_rn_f32(ld3, f_sc, a3)
                                    else:
                                        a4 = op.fma_rn_f32(ld0, f_sc, a4)
                                        a5 = op.fma_rn_f32(ld1, f_sc, a5)
                                        a6 = op.fma_rn_f32(ld2, f_sc, a6)
                                        a7 = op.fma_rn_f32(ld3, f_sc, a7)
                                if cutlass.const_expr(stage_i + 1 < n_stages):
                                    arch.sync_threads()

                            kbase = kbase + cutlass.Uint32(k_step)
                            wp = wp + cutlass.Uint64(w_step)
                            scp = scp + cutlass.Uint64(sc_step)
                            xb_p = xb_p + cutlass.Uint64(x_step)
                            op.sync_threads_if_lt(kbase, K)

                    # Recompute epilogue indices from special regs to keep K-loop live set <= 64 regs
                    tid_e_i, _, _ = arch.thread_idx()
                    bx_e_i, by_e_i, _ = arch.block_idx()
                    tid_e = cutlass.Uint32(tid_e_i)
                    warp_e = tid_e >> cutlass.Uint32(5)
                    lane_e = tid_e & cutlass.Uint32(31)
                    bx_e = cutlass.Uint32(bx_e_i)
                    m0_e = cutlass.Uint32(by_e_i) * cutlass.Uint32(bt)
                    n_base_e = bx_e if cutlass.const_expr(wpr == 4) else (bx_e << cutlass.Uint32(rpc_log2))
                    n_e = n_base_e if cutlass.const_expr(wpr == 4) else (n_base_e + (tid_e >> cutlass.Uint32(lpr_log2)))
                    tid_row_e = tid_e if cutlass.const_expr(wpr == 4) else (tid_e & cutlass.Uint32(lanes_per_row - 1))

                    # Reduction
                    a0 = op.subwarp_reduce_sum(a0, subwarp=sw)
                    if m_rem > cutlass.Uint32(1):
                        a1 = op.subwarp_reduce_sum(a1, subwarp=sw)
                    if m_rem > cutlass.Uint32(2):
                        a2 = op.subwarp_reduce_sum(a2, subwarp=sw)
                    if m_rem > cutlass.Uint32(3):
                        a3 = op.subwarp_reduce_sum(a3, subwarp=sw)
                    if cutlass.const_expr(bt == 8):
                        if m_rem > cutlass.Uint32(4):
                            a4 = op.subwarp_reduce_sum(a4, subwarp=sw)
                        if m_rem > cutlass.Uint32(5):
                            a5 = op.subwarp_reduce_sum(a5, subwarp=sw)
                        if m_rem > cutlass.Uint32(6):
                            a6 = op.subwarp_reduce_sum(a6, subwarp=sw)
                        if m_rem > cutlass.Uint32(7):
                            a7 = op.subwarp_reduce_sum(a7, subwarp=sw)

                    if cutlass.const_expr(wpr > 1):
                        if lane_e == cutlass.Uint32(0):
                            sr = sred_base + (warp_e << cutlass.Uint32(s_shift))
                            op.st_s_f32(sr, a0)
                            if m_rem > cutlass.Uint32(1):
                                op.st_s_f32(sr + cutlass.Uint32(4), a1)
                            if m_rem > cutlass.Uint32(2):
                                op.st_s_f32(sr + cutlass.Uint32(8), a2)
                            if m_rem > cutlass.Uint32(3):
                                op.st_s_f32(sr + cutlass.Uint32(12), a3)
                            if cutlass.const_expr(bt == 8):
                                if m_rem > cutlass.Uint32(4):
                                    op.st_s_f32(sr + cutlass.Uint32(16), a4)
                                if m_rem > cutlass.Uint32(5):
                                    op.st_s_f32(sr + cutlass.Uint32(20), a5)
                                if m_rem > cutlass.Uint32(6):
                                    op.st_s_f32(sr + cutlass.Uint32(24), a6)
                                if m_rem > cutlass.Uint32(7):
                                    op.st_s_f32(sr + cutlass.Uint32(28), a7)
                        arch.sync_threads()
                        is_leader = (tid_e == cutlass.Uint32(0)) if cutlass.const_expr(wpr == 4) else ((tid_e & cutlass.Uint32(63)) == cutlass.Uint32(0))
                        if is_leader & (n_e < N):
                            sr = sred_base if cutlass.const_expr(wpr == 4) else (sred_base + (warp_e << cutlass.Uint32(s_shift)))
                            for wr_i in cutlass.range_constexpr(1, wpr):
                                base_w = cutlass.Uint32(wr_i * bt * 4)
                                a0 = op.add_f32(a0, op.ld_s_f32(sr + base_w))
                                if m_rem > cutlass.Uint32(1):
                                    a1 = op.add_f32(a1, op.ld_s_f32(sr + base_w + cutlass.Uint32(4)))
                                if m_rem > cutlass.Uint32(2):
                                    a2 = op.add_f32(a2, op.ld_s_f32(sr + base_w + cutlass.Uint32(8)))
                                if m_rem > cutlass.Uint32(3):
                                    a3 = op.add_f32(a3, op.ld_s_f32(sr + base_w + cutlass.Uint32(12)))
                                if cutlass.const_expr(bt == 8):
                                    if m_rem > cutlass.Uint32(4):
                                        a4 = op.add_f32(a4, op.ld_s_f32(sr + base_w + cutlass.Uint32(16)))
                                    if m_rem > cutlass.Uint32(5):
                                        a5 = op.add_f32(a5, op.ld_s_f32(sr + base_w + cutlass.Uint32(20)))
                                    if m_rem > cutlass.Uint32(6):
                                        a6 = op.add_f32(a6, op.ld_s_f32(sr + base_w + cutlass.Uint32(24)))
                                    if m_rem > cutlass.Uint32(7):
                                        a7 = op.add_f32(a7, op.ld_s_f32(sr + base_w + cutlass.Uint32(28)))
                    else:
                        is_leader = (tid_row_e == cutlass.Uint32(0)) & (n_e < N)

                    if is_leader & (n_e < N):
                        f_bias = cutlass.Float32(0.0)
                        if cutlass.const_expr(b_dt != "none"):
                            b_sh = cutlass.const_expr(2 if b_dt == "float32" else 1)
                            f_bias = op.load_elem_f32(bias_ptr + (cutlass.Uint64(n_e) << cutlass.Uint64(b_sh)), dt=b_dt, nc=True)
                        f_epi = cutlass.Float32(0.0)
                        if cutlass.const_expr(epi == "row_mul"):
                            f_epi = op.load_elem_f32(epi_ptr + (cutlass.Uint64(n_e) << cutlass.Uint64(x_shift)), dt=x_dt, nc=True)
                        y_off = (cutlass.Uint64(m0_e) * cutlass.Uint64(N) + cutlass.Uint64(n_e)) << cutlass.Uint64(x_shift)
                        yp = y_ptr + y_off
                        ep_base = cutlass.select_(epi_ptr != cutlass.Uint64(0), epi_ptr, y_ptr)
                        ep = ep_base + y_off
                        ystr = cutlass.Uint64(N) << cutlass.Uint64(x_shift)
                        _store_one_out(yp, ep, a0, f_bias, f_epi)
                        if m_rem > cutlass.Uint32(1):
                            _store_one_out(yp + ystr, ep + ystr, a1, f_bias, f_epi)
                        if m_rem > cutlass.Uint32(2):
                            _store_one_out(yp + ystr * cutlass.Uint64(2), ep + ystr * cutlass.Uint64(2), a2, f_bias, f_epi)
                        if m_rem > cutlass.Uint32(3):
                            _store_one_out(yp + ystr * cutlass.Uint64(3), ep + ystr * cutlass.Uint64(3), a3, f_bias, f_epi)
                        if cutlass.const_expr(bt == 8):
                            if m_rem > cutlass.Uint32(4):
                                _store_one_out(yp + ystr * cutlass.Uint64(4), ep + ystr * cutlass.Uint64(4), a4, f_bias, f_epi)
                            if m_rem > cutlass.Uint32(5):
                                _store_one_out(yp + ystr * cutlass.Uint64(5), ep + ystr * cutlass.Uint64(5), a5, f_bias, f_epi)
                            if m_rem > cutlass.Uint32(6):
                                _store_one_out(yp + ystr * cutlass.Uint64(6), ep + ystr * cutlass.Uint64(6), a6, f_bias, f_epi)
                            if m_rem > cutlass.Uint32(7):
                                _store_one_out(yp + ystr * cutlass.Uint64(7), ep + ystr * cutlass.Uint64(7), a7, f_bias, f_epi)
            else:
                if cutlass.const_expr(wpr == 1 and sw == 32):
                    n = (bx << cutlass.Uint32(2)) + warp
                    cta_ok = (m0 < M) & (n < N)
                    tid_row = lane
                elif cutlass.const_expr(sw < 32):
                    n_base = bx << cutlass.Uint32(rpc_log2)
                    rpw_log2 = cutlass.const_expr(5 - lpr_log2)
                    n_warp0 = n_base + (warp << cutlass.Uint32(rpw_log2))
                    cta_ok = (m0 < M) & (n_warp0 < N)
                    n = n_base + (tid >> cutlass.Uint32(lpr_log2))
                    tid_row = tid & cutlass.Uint32(lanes_per_row - 1)
                elif cutlass.const_expr(wpr == 2):
                    n_base = bx << cutlass.Uint32(1)
                    cta_ok = (m0 < M) & (n_base < N)
                    n = n_base + (tid >> cutlass.Uint32(6))
                    tid_row = tid & cutlass.Uint32(63)
                else:
                    n = bx
                    cta_ok = (m0 < M) & (n < N)
                    tid_row = tid

                if cta_ok:
                    m_rem = M - m0
                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    a2 = cutlass.Float32(0.0)
                    a3 = cutlass.Float32(0.0)
                    a4 = cutlass.Float32(0.0)
                    a5 = cutlass.Float32(0.0)
                    a6 = cutlass.Float32(0.0)
                    a7 = cutlass.Float32(0.0)

                    do_work = (n < N) if cutlass.const_expr(needs_n_valid) else cta_ok
                    kidx = tid_row << cutlass.Uint32(k_shift)
                    if do_work & (kidx < K):
                        ngrp = K >> cutlass.Uint32(5)
                        wp = w_ptr + cutlass.Uint64(n) * cutlass.Uint64(K) + cutlass.Uint64(kidx)
                        scp = sc_ptr + cutlass.Uint64(n) * cutlass.Uint64(ngrp) + cutlass.Uint64(kidx >> cutlass.Uint32(5))
                        xb_p = x_ptr + ((cutlass.Uint64(m0) * cutlass.Uint64(K) + cutlass.Uint64(kidx)) << cutlass.Uint64(x_shift))
                        xstride = cutlass.Uint64(K) << cutlass.Uint64(x_shift)
                        if cutlass.const_expr(use_v8):
                            a0 = _mxfp8_v8_kloop(wp, scp, xb_p, kidx, K)
                        else:
                            while kidx < K:
                                w0, w1, w2, w3 = op.ld_g_nc_l1na_v4(wp, l2_256b=use_l2)
                                sc_u8 = op.ld_g_u8(scp, nc=True)
                                f_sc = op.ue8m0_to_f32(sc_u8)
                                ld0 = cutlass.Float32(0.0)
                                ld1 = cutlass.Float32(0.0)
                                ld2 = cutlass.Float32(0.0)
                                ld3 = cutlass.Float32(0.0)
                                ld4 = cutlass.Float32(0.0)
                                ld5 = cutlass.Float32(0.0)
                                ld6 = cutlass.Float32(0.0)
                                ld7 = cutlass.Float32(0.0)
                                for hi in cutlass.range_constexpr(2):
                                    wa = w0 if hi == 0 else w2
                                    wb = w1 if hi == 0 else w3
                                    xp = xb_p + cutlass.Uint64(hi * x_half8_bytes)
                                    if cutlass.const_expr(bt == 1 and x_dt != "float32"):
                                        xr0, xr1, xr2, xr3 = op.ld_g_v4_b32(xp)
                                        fw0, fw1, fw2, fw3 = op.e4m3x4_u32_to_f32x4(wa)
                                        xa, xb = _unpack_x2(xr0)
                                        ld0 = op.fma_rn_f32(xa, fw0, ld0)
                                        ld0 = op.fma_rn_f32(xb, fw1, ld0)
                                        xa, xb = _unpack_x2(xr1)
                                        ld0 = op.fma_rn_f32(xa, fw2, ld0)
                                        ld0 = op.fma_rn_f32(xb, fw3, ld0)
                                        fw4, fw5, fw6, fw7 = op.e4m3x4_u32_to_f32x4(wb)
                                        xa, xb = _unpack_x2(xr2)
                                        ld0 = op.fma_rn_f32(xa, fw4, ld0)
                                        ld0 = op.fma_rn_f32(xb, fw5, ld0)
                                        xa, xb = _unpack_x2(xr3)
                                        ld0 = op.fma_rn_f32(xa, fw6, ld0)
                                        ld0 = op.fma_rn_f32(xb, fw7, ld0)
                                    else:
                                        fw0, fw1, fw2, fw3 = op.e4m3x4_u32_to_f32x4(wa)
                                        fw4, fw5, fw6, fw7 = op.e4m3x4_u32_to_f32x4(wb)
                                        for bi in cutlass.range_constexpr(bt):
                                            if (bi == 0) | (m_rem > cutlass.Uint32(bi)):
                                                xbi = xp if bi == 0 else (xp + xstride * cutlass.Uint64(bi))
                                                if cutlass.const_expr(x_dt == "float32"):
                                                    fx0, fx1, fx2, fx3 = op.ld_g_v4_f32(xbi)
                                                    fx4, fx5, fx6, fx7 = op.ld_g_v4_f32(xbi + cutlass.Uint64(16))
                                                    if bi == 0:
                                                        ld0 = op.fma_rn_f32(fx0, fw0, ld0)
                                                        ld0 = op.fma_rn_f32(fx1, fw1, ld0)
                                                        ld0 = op.fma_rn_f32(fx2, fw2, ld0)
                                                        ld0 = op.fma_rn_f32(fx3, fw3, ld0)
                                                        ld0 = op.fma_rn_f32(fx4, fw4, ld0)
                                                        ld0 = op.fma_rn_f32(fx5, fw5, ld0)
                                                        ld0 = op.fma_rn_f32(fx6, fw6, ld0)
                                                        ld0 = op.fma_rn_f32(fx7, fw7, ld0)
                                                    elif bi == 1:
                                                        ld1 = op.fma_rn_f32(fx0, fw0, ld1)
                                                        ld1 = op.fma_rn_f32(fx1, fw1, ld1)
                                                        ld1 = op.fma_rn_f32(fx2, fw2, ld1)
                                                        ld1 = op.fma_rn_f32(fx3, fw3, ld1)
                                                        ld1 = op.fma_rn_f32(fx4, fw4, ld1)
                                                        ld1 = op.fma_rn_f32(fx5, fw5, ld1)
                                                        ld1 = op.fma_rn_f32(fx6, fw6, ld1)
                                                        ld1 = op.fma_rn_f32(fx7, fw7, ld1)
                                                    elif bi == 2:
                                                        ld2 = op.fma_rn_f32(fx0, fw0, ld2)
                                                        ld2 = op.fma_rn_f32(fx1, fw1, ld2)
                                                        ld2 = op.fma_rn_f32(fx2, fw2, ld2)
                                                        ld2 = op.fma_rn_f32(fx3, fw3, ld2)
                                                        ld2 = op.fma_rn_f32(fx4, fw4, ld2)
                                                        ld2 = op.fma_rn_f32(fx5, fw5, ld2)
                                                        ld2 = op.fma_rn_f32(fx6, fw6, ld2)
                                                        ld2 = op.fma_rn_f32(fx7, fw7, ld2)
                                                    elif bi == 3:
                                                        ld3 = op.fma_rn_f32(fx0, fw0, ld3)
                                                        ld3 = op.fma_rn_f32(fx1, fw1, ld3)
                                                        ld3 = op.fma_rn_f32(fx2, fw2, ld3)
                                                        ld3 = op.fma_rn_f32(fx3, fw3, ld3)
                                                        ld3 = op.fma_rn_f32(fx4, fw4, ld3)
                                                        ld3 = op.fma_rn_f32(fx5, fw5, ld3)
                                                        ld3 = op.fma_rn_f32(fx6, fw6, ld3)
                                                        ld3 = op.fma_rn_f32(fx7, fw7, ld3)
                                                    elif bi == 4:
                                                        ld4 = op.fma_rn_f32(fx0, fw0, ld4)
                                                        ld4 = op.fma_rn_f32(fx1, fw1, ld4)
                                                        ld4 = op.fma_rn_f32(fx2, fw2, ld4)
                                                        ld4 = op.fma_rn_f32(fx3, fw3, ld4)
                                                        ld4 = op.fma_rn_f32(fx4, fw4, ld4)
                                                        ld4 = op.fma_rn_f32(fx5, fw5, ld4)
                                                        ld4 = op.fma_rn_f32(fx6, fw6, ld4)
                                                        ld4 = op.fma_rn_f32(fx7, fw7, ld4)
                                                    elif bi == 5:
                                                        ld5 = op.fma_rn_f32(fx0, fw0, ld5)
                                                        ld5 = op.fma_rn_f32(fx1, fw1, ld5)
                                                        ld5 = op.fma_rn_f32(fx2, fw2, ld5)
                                                        ld5 = op.fma_rn_f32(fx3, fw3, ld5)
                                                        ld5 = op.fma_rn_f32(fx4, fw4, ld5)
                                                        ld5 = op.fma_rn_f32(fx5, fw5, ld5)
                                                        ld5 = op.fma_rn_f32(fx6, fw6, ld5)
                                                        ld5 = op.fma_rn_f32(fx7, fw7, ld5)
                                                    elif bi == 6:
                                                        ld6 = op.fma_rn_f32(fx0, fw0, ld6)
                                                        ld6 = op.fma_rn_f32(fx1, fw1, ld6)
                                                        ld6 = op.fma_rn_f32(fx2, fw2, ld6)
                                                        ld6 = op.fma_rn_f32(fx3, fw3, ld6)
                                                        ld6 = op.fma_rn_f32(fx4, fw4, ld6)
                                                        ld6 = op.fma_rn_f32(fx5, fw5, ld6)
                                                        ld6 = op.fma_rn_f32(fx6, fw6, ld6)
                                                        ld6 = op.fma_rn_f32(fx7, fw7, ld6)
                                                    else:
                                                        ld7 = op.fma_rn_f32(fx0, fw0, ld7)
                                                        ld7 = op.fma_rn_f32(fx1, fw1, ld7)
                                                        ld7 = op.fma_rn_f32(fx2, fw2, ld7)
                                                        ld7 = op.fma_rn_f32(fx3, fw3, ld7)
                                                        ld7 = op.fma_rn_f32(fx4, fw4, ld7)
                                                        ld7 = op.fma_rn_f32(fx5, fw5, ld7)
                                                        ld7 = op.fma_rn_f32(fx6, fw6, ld7)
                                                        ld7 = op.fma_rn_f32(fx7, fw7, ld7)
                                                else:
                                                    xr0, xr1, xr2, xr3 = op.ld_g_v4_b32(xbi)
                                                    if bi == 0:
                                                        xa, xb = _unpack_x2(xr0)
                                                        ld0 = op.fma_rn_f32(xa, fw0, ld0)
                                                        ld0 = op.fma_rn_f32(xb, fw1, ld0)
                                                        xa, xb = _unpack_x2(xr1)
                                                        ld0 = op.fma_rn_f32(xa, fw2, ld0)
                                                        ld0 = op.fma_rn_f32(xb, fw3, ld0)
                                                        xa, xb = _unpack_x2(xr2)
                                                        ld0 = op.fma_rn_f32(xa, fw4, ld0)
                                                        ld0 = op.fma_rn_f32(xb, fw5, ld0)
                                                        xa, xb = _unpack_x2(xr3)
                                                        ld0 = op.fma_rn_f32(xa, fw6, ld0)
                                                        ld0 = op.fma_rn_f32(xb, fw7, ld0)
                                                    elif bi == 1:
                                                        xa, xb = _unpack_x2(xr0)
                                                        ld1 = op.fma_rn_f32(xa, fw0, ld1)
                                                        ld1 = op.fma_rn_f32(xb, fw1, ld1)
                                                        xa, xb = _unpack_x2(xr1)
                                                        ld1 = op.fma_rn_f32(xa, fw2, ld1)
                                                        ld1 = op.fma_rn_f32(xb, fw3, ld1)
                                                        xa, xb = _unpack_x2(xr2)
                                                        ld1 = op.fma_rn_f32(xa, fw4, ld1)
                                                        ld1 = op.fma_rn_f32(xb, fw5, ld1)
                                                        xa, xb = _unpack_x2(xr3)
                                                        ld1 = op.fma_rn_f32(xa, fw6, ld1)
                                                        ld1 = op.fma_rn_f32(xb, fw7, ld1)
                                                    elif bi == 2:
                                                        xa, xb = _unpack_x2(xr0)
                                                        ld2 = op.fma_rn_f32(xa, fw0, ld2)
                                                        ld2 = op.fma_rn_f32(xb, fw1, ld2)
                                                        xa, xb = _unpack_x2(xr1)
                                                        ld2 = op.fma_rn_f32(xa, fw2, ld2)
                                                        ld2 = op.fma_rn_f32(xb, fw3, ld2)
                                                        xa, xb = _unpack_x2(xr2)
                                                        ld2 = op.fma_rn_f32(xa, fw4, ld2)
                                                        ld2 = op.fma_rn_f32(xb, fw5, ld2)
                                                        xa, xb = _unpack_x2(xr3)
                                                        ld2 = op.fma_rn_f32(xa, fw6, ld2)
                                                        ld2 = op.fma_rn_f32(xb, fw7, ld2)
                                                    elif bi == 3:
                                                        xa, xb = _unpack_x2(xr0)
                                                        ld3 = op.fma_rn_f32(xa, fw0, ld3)
                                                        ld3 = op.fma_rn_f32(xb, fw1, ld3)
                                                        xa, xb = _unpack_x2(xr1)
                                                        ld3 = op.fma_rn_f32(xa, fw2, ld3)
                                                        ld3 = op.fma_rn_f32(xb, fw3, ld3)
                                                        xa, xb = _unpack_x2(xr2)
                                                        ld3 = op.fma_rn_f32(xa, fw4, ld3)
                                                        ld3 = op.fma_rn_f32(xb, fw5, ld3)
                                                        xa, xb = _unpack_x2(xr3)
                                                        ld3 = op.fma_rn_f32(xa, fw6, ld3)
                                                        ld3 = op.fma_rn_f32(xb, fw7, ld3)
                                                    elif bi == 4:
                                                        xa, xb = _unpack_x2(xr0)
                                                        ld4 = op.fma_rn_f32(xa, fw0, ld4)
                                                        ld4 = op.fma_rn_f32(xb, fw1, ld4)
                                                        xa, xb = _unpack_x2(xr1)
                                                        ld4 = op.fma_rn_f32(xa, fw2, ld4)
                                                        ld4 = op.fma_rn_f32(xb, fw3, ld4)
                                                        xa, xb = _unpack_x2(xr2)
                                                        ld4 = op.fma_rn_f32(xa, fw4, ld4)
                                                        ld4 = op.fma_rn_f32(xb, fw5, ld4)
                                                        xa, xb = _unpack_x2(xr3)
                                                        ld4 = op.fma_rn_f32(xa, fw6, ld4)
                                                        ld4 = op.fma_rn_f32(xb, fw7, ld4)
                                                    elif bi == 5:
                                                        xa, xb = _unpack_x2(xr0)
                                                        ld5 = op.fma_rn_f32(xa, fw0, ld5)
                                                        ld5 = op.fma_rn_f32(xb, fw1, ld5)
                                                        xa, xb = _unpack_x2(xr1)
                                                        ld5 = op.fma_rn_f32(xa, fw2, ld5)
                                                        ld5 = op.fma_rn_f32(xb, fw3, ld5)
                                                        xa, xb = _unpack_x2(xr2)
                                                        ld5 = op.fma_rn_f32(xa, fw4, ld5)
                                                        ld5 = op.fma_rn_f32(xb, fw5, ld5)
                                                        xa, xb = _unpack_x2(xr3)
                                                        ld5 = op.fma_rn_f32(xa, fw6, ld5)
                                                        ld5 = op.fma_rn_f32(xb, fw7, ld5)
                                                    elif bi == 6:
                                                        xa, xb = _unpack_x2(xr0)
                                                        ld6 = op.fma_rn_f32(xa, fw0, ld6)
                                                        ld6 = op.fma_rn_f32(xb, fw1, ld6)
                                                        xa, xb = _unpack_x2(xr1)
                                                        ld6 = op.fma_rn_f32(xa, fw2, ld6)
                                                        ld6 = op.fma_rn_f32(xb, fw3, ld6)
                                                        xa, xb = _unpack_x2(xr2)
                                                        ld6 = op.fma_rn_f32(xa, fw4, ld6)
                                                        ld6 = op.fma_rn_f32(xb, fw5, ld6)
                                                        xa, xb = _unpack_x2(xr3)
                                                        ld6 = op.fma_rn_f32(xa, fw6, ld6)
                                                        ld6 = op.fma_rn_f32(xb, fw7, ld6)
                                                    else:
                                                        xa, xb = _unpack_x2(xr0)
                                                        ld7 = op.fma_rn_f32(xa, fw0, ld7)
                                                        ld7 = op.fma_rn_f32(xb, fw1, ld7)
                                                        xa, xb = _unpack_x2(xr1)
                                                        ld7 = op.fma_rn_f32(xa, fw2, ld7)
                                                        ld7 = op.fma_rn_f32(xb, fw3, ld7)
                                                        xa, xb = _unpack_x2(xr2)
                                                        ld7 = op.fma_rn_f32(xa, fw4, ld7)
                                                        ld7 = op.fma_rn_f32(xb, fw5, ld7)
                                                        xa, xb = _unpack_x2(xr3)
                                                        ld7 = op.fma_rn_f32(xa, fw6, ld7)
                                                        ld7 = op.fma_rn_f32(xb, fw7, ld7)
                                a0 = op.fma_rn_f32(ld0, f_sc, a0)
                                if cutlass.const_expr(bt > 1):
                                    if m_rem > cutlass.Uint32(1):
                                        a1 = op.fma_rn_f32(ld1, f_sc, a1)
                                    if m_rem > cutlass.Uint32(2):
                                        a2 = op.fma_rn_f32(ld2, f_sc, a2)
                                    if m_rem > cutlass.Uint32(3):
                                        a3 = op.fma_rn_f32(ld3, f_sc, a3)
                                if cutlass.const_expr(bt == 8):
                                    if m_rem > cutlass.Uint32(4):
                                        a4 = op.fma_rn_f32(ld4, f_sc, a4)
                                    if m_rem > cutlass.Uint32(5):
                                        a5 = op.fma_rn_f32(ld5, f_sc, a5)
                                    if m_rem > cutlass.Uint32(6):
                                        a6 = op.fma_rn_f32(ld6, f_sc, a6)
                                    if m_rem > cutlass.Uint32(7):
                                        a7 = op.fma_rn_f32(ld7, f_sc, a7)
                                wp = wp + cutlass.Uint64(w_step)
                                scp = scp + cutlass.Uint64(sc_step)
                                xb_p = xb_p + cutlass.Uint64(x_step)
                                kidx = kidx + cutlass.Uint32(k_step)

                    a0 = op.subwarp_reduce_sum(a0, subwarp=sw)
                    if cutlass.const_expr(bt > 1):
                        if m_rem > cutlass.Uint32(1):
                            a1 = op.subwarp_reduce_sum(a1, subwarp=sw)
                        if m_rem > cutlass.Uint32(2):
                            a2 = op.subwarp_reduce_sum(a2, subwarp=sw)
                        if m_rem > cutlass.Uint32(3):
                            a3 = op.subwarp_reduce_sum(a3, subwarp=sw)
                    if cutlass.const_expr(bt == 8):
                        if m_rem > cutlass.Uint32(4):
                            a4 = op.subwarp_reduce_sum(a4, subwarp=sw)
                        if m_rem > cutlass.Uint32(5):
                            a5 = op.subwarp_reduce_sum(a5, subwarp=sw)
                        if m_rem > cutlass.Uint32(6):
                            a6 = op.subwarp_reduce_sum(a6, subwarp=sw)
                        if m_rem > cutlass.Uint32(7):
                            a7 = op.subwarp_reduce_sum(a7, subwarp=sw)

                    if cutlass.const_expr(wpr > 1):
                        if do_work & (lane == cutlass.Uint32(0)):
                            sr = sred_base + (warp << cutlass.Uint32(s_shift))
                            op.st_s_f32(sr, a0)
                            if cutlass.const_expr(bt > 1):
                                if m_rem > cutlass.Uint32(1):
                                    op.st_s_f32(sr + cutlass.Uint32(4), a1)
                                if m_rem > cutlass.Uint32(2):
                                    op.st_s_f32(sr + cutlass.Uint32(8), a2)
                                if m_rem > cutlass.Uint32(3):
                                    op.st_s_f32(sr + cutlass.Uint32(12), a3)
                            if cutlass.const_expr(bt == 8):
                                if m_rem > cutlass.Uint32(4):
                                    op.st_s_f32(sr + cutlass.Uint32(16), a4)
                                if m_rem > cutlass.Uint32(5):
                                    op.st_s_f32(sr + cutlass.Uint32(20), a5)
                                if m_rem > cutlass.Uint32(6):
                                    op.st_s_f32(sr + cutlass.Uint32(24), a6)
                                if m_rem > cutlass.Uint32(7):
                                    op.st_s_f32(sr + cutlass.Uint32(28), a7)
                        arch.sync_threads()
                        is_leader = (tid == cutlass.Uint32(0)) if cutlass.const_expr(wpr == 4) else ((tid & cutlass.Uint32(63)) == cutlass.Uint32(0))
                        if is_leader & (n < N):
                            sr = sred_base if cutlass.const_expr(wpr == 4) else (sred_base + (warp << cutlass.Uint32(s_shift)))
                            for wr in cutlass.range_constexpr(1, wpr):
                                base_w = cutlass.Uint32(wr * bt * 4)
                                a0 = op.add_f32(a0, op.ld_s_f32(sr + base_w))
                                if cutlass.const_expr(bt > 1):
                                    if m_rem > cutlass.Uint32(1):
                                        a1 = op.add_f32(a1, op.ld_s_f32(sr + base_w + cutlass.Uint32(4)))
                                    if m_rem > cutlass.Uint32(2):
                                        a2 = op.add_f32(a2, op.ld_s_f32(sr + base_w + cutlass.Uint32(8)))
                                    if m_rem > cutlass.Uint32(3):
                                        a3 = op.add_f32(a3, op.ld_s_f32(sr + base_w + cutlass.Uint32(12)))
                                if cutlass.const_expr(bt == 8):
                                    if m_rem > cutlass.Uint32(4):
                                        a4 = op.add_f32(a4, op.ld_s_f32(sr + base_w + cutlass.Uint32(16)))
                                    if m_rem > cutlass.Uint32(5):
                                        a5 = op.add_f32(a5, op.ld_s_f32(sr + base_w + cutlass.Uint32(20)))
                                    if m_rem > cutlass.Uint32(6):
                                        a6 = op.add_f32(a6, op.ld_s_f32(sr + base_w + cutlass.Uint32(24)))
                                    if m_rem > cutlass.Uint32(7):
                                        a7 = op.add_f32(a7, op.ld_s_f32(sr + base_w + cutlass.Uint32(28)))
                    else:
                        is_leader = (tid_row == cutlass.Uint32(0)) & (n < N)

                    if is_leader & (n < N):
                        f_bias = cutlass.Float32(0.0)
                        if cutlass.const_expr(b_dt != "none"):
                            b_sh = cutlass.const_expr(2 if b_dt == "float32" else 1)
                            f_bias = op.load_elem_f32(bias_ptr + (cutlass.Uint64(n) << cutlass.Uint64(b_sh)), dt=b_dt, nc=True)
                        f_epi = cutlass.Float32(0.0)
                        if cutlass.const_expr(epi == "row_mul"):
                            f_epi = op.load_elem_f32(epi_ptr + (cutlass.Uint64(n) << cutlass.Uint64(x_shift)), dt=x_dt, nc=True)
                        y_off = (cutlass.Uint64(m0) * cutlass.Uint64(N) + cutlass.Uint64(n)) << cutlass.Uint64(x_shift)
                        yp = y_ptr + y_off
                        ep_base = cutlass.select_(epi_ptr != cutlass.Uint64(0), epi_ptr, y_ptr)
                        ep = ep_base + y_off
                        ystr = cutlass.Uint64(N) << cutlass.Uint64(x_shift)
                        _store_one_out(yp, ep, a0, f_bias, f_epi)
                        if cutlass.const_expr(bt > 1):
                            if m_rem > cutlass.Uint32(1):
                                _store_one_out(yp + ystr, ep + ystr, a1, f_bias, f_epi)
                            if m_rem > cutlass.Uint32(2):
                                _store_one_out(yp + ystr * cutlass.Uint64(2), ep + ystr * cutlass.Uint64(2), a2, f_bias, f_epi)
                            if m_rem > cutlass.Uint32(3):
                                _store_one_out(yp + ystr * cutlass.Uint64(3), ep + ystr * cutlass.Uint64(3), a3, f_bias, f_epi)
                        if cutlass.const_expr(bt == 8):
                            if m_rem > cutlass.Uint32(4):
                                _store_one_out(yp + ystr * cutlass.Uint64(4), ep + ystr * cutlass.Uint64(4), a4, f_bias, f_epi)
                            if m_rem > cutlass.Uint32(5):
                                _store_one_out(yp + ystr * cutlass.Uint64(5), ep + ystr * cutlass.Uint64(5), a5, f_bias, f_epi)
                            if m_rem > cutlass.Uint32(6):
                                _store_one_out(yp + ystr * cutlass.Uint64(6), ep + ystr * cutlass.Uint64(6), a6, f_bias, f_epi)
                            if m_rem > cutlass.Uint32(7):
                                _store_one_out(yp + ystr * cutlass.Uint64(7), ep + ystr * cutlass.Uint64(7), a7, f_bias, f_epi)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        x_ptr: cutlass.Uint64,
        w_ptr: cutlass.Uint64,
        sc_ptr: cutlass.Uint64,
        y_ptr: cutlass.Uint64,
        bias_ptr: cutlass.Uint64,
        epi_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        N: cutlass.Uint32,
        K: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        need_min8 = (
            use_smem
            and (bt_stage * tok_bytes <= 8192 or not use_l2)
            and (
                use_l2
                or x_dt == "float32"
                or wpr == 4
                or bt == 8
                or sw < 32
                or b_dt != "none"
                or epi != "none"
            )
        )
        _mxfp8_gemv_kernel(x_ptr, w_ptr, sc_ptr, y_ptr, bias_ptr, epi_ptr, M, N, K).launch(
            grid=(grid_x, grid_y, 1),
            block=(128, 1, 1),
            min_blocks_per_mp=(8 if need_min8 else 0),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(bt),
        cutlass.Uint32(256),
        cutlass.Uint32(256),
        cutlass.Int32(64),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


# ---------------------------------------------------------------------------
# 5. Heterogeneous Mixed-Format Multi-Linear GEMV (BF16 + MXFP8 + NVFP4)
# ---------------------------------------------------------------------------


def make_multi_linear_gemv_kernel(
    *,
    b_tile: int = 1,
    use_clc: bool = False,
    pdl: bool = True,
    l2_256b: bool = False,
):
    """Build CuTe DSL heterogeneous BF16/MXFP8/NVFP4 multi-linear GEMV factory (``0 B`` spills)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    op = _ops()
    ao = op.ao
    compute_smem_x_setup, stage_smem_x_cp_async = _make_smem_x_helpers(op)

    bt = int(b_tile)
    eff_clc = bool(use_clc)
    use_pdl = bool(pdl)
    use_l2 = bool(l2_256b)
    use_smem = bt > 1
    ml_bt_stage = 4 if use_smem else 1
    ml_n_stages = (bt // 4) if use_smem else 1
    m0_shift = 0 if bt == 1 else (2 if bt == 4 else 3)

    @cute.jit
    def _smem_dot_bf16_4(
        sxp: cutlass.Uint32,
        tok_bytes: cutlass.Constexpr[int],
        fw0: cutlass.Float32,
        fw1: cutlass.Float32,
        fw2: cutlass.Float32,
        fw3: cutlass.Float32,
        fw4: cutlass.Float32,
        fw5: cutlass.Float32,
        fw6: cutlass.Float32,
        fw7: cutlass.Float32,
        v0: cutlass.Float32,
        v1: cutlass.Float32,
        v2: cutlass.Float32,
        v3: cutlass.Float32,
    ):
        for bi_loc in cutlass.range_constexpr(4):
            xr0, xr1, xr2, xr3 = op.ld_s_v4_b32(sxp, imm_off=bi_loc * tok_bytes)
            xa0, xb0 = op.unpack_bf16x2(xr0)
            xa1, xb1 = op.unpack_bf16x2(xr1)
            xa2, xb2 = op.unpack_bf16x2(xr2)
            xa3, xb3 = op.unpack_bf16x2(xr3)
            if bi_loc == 0:
                v0 = op.fma_rn_f32(xa0, fw0, v0)
                v0 = op.fma_rn_f32(xb0, fw1, v0)
                v0 = op.fma_rn_f32(xa1, fw2, v0)
                v0 = op.fma_rn_f32(xb1, fw3, v0)
                v0 = op.fma_rn_f32(xa2, fw4, v0)
                v0 = op.fma_rn_f32(xb2, fw5, v0)
                v0 = op.fma_rn_f32(xa3, fw6, v0)
                v0 = op.fma_rn_f32(xb3, fw7, v0)
            elif bi_loc == 1:
                v1 = op.fma_rn_f32(xa0, fw0, v1)
                v1 = op.fma_rn_f32(xb0, fw1, v1)
                v1 = op.fma_rn_f32(xa1, fw2, v1)
                v1 = op.fma_rn_f32(xb1, fw3, v1)
                v1 = op.fma_rn_f32(xa2, fw4, v1)
                v1 = op.fma_rn_f32(xb2, fw5, v1)
                v1 = op.fma_rn_f32(xa3, fw6, v1)
                v1 = op.fma_rn_f32(xb3, fw7, v1)
            elif bi_loc == 2:
                v2 = op.fma_rn_f32(xa0, fw0, v2)
                v2 = op.fma_rn_f32(xb0, fw1, v2)
                v2 = op.fma_rn_f32(xa1, fw2, v2)
                v2 = op.fma_rn_f32(xb1, fw3, v2)
                v2 = op.fma_rn_f32(xa2, fw4, v2)
                v2 = op.fma_rn_f32(xb2, fw5, v2)
                v2 = op.fma_rn_f32(xa3, fw6, v2)
                v2 = op.fma_rn_f32(xb3, fw7, v2)
            else:
                v3 = op.fma_rn_f32(xa0, fw0, v3)
                v3 = op.fma_rn_f32(xb0, fw1, v3)
                v3 = op.fma_rn_f32(xa1, fw2, v3)
                v3 = op.fma_rn_f32(xb1, fw3, v3)
                v3 = op.fma_rn_f32(xa2, fw4, v3)
                v3 = op.fma_rn_f32(xb2, fw5, v3)
                v3 = op.fma_rn_f32(xa3, fw6, v3)
                v3 = op.fma_rn_f32(xb3, fw7, v3)
        return v0, v1, v2, v3

    @cute.jit
    def _run_one_tile(
        cur_bx: cutlass.Uint32,
        cur_by: cutlass.Uint32,
        tid: cutlass.Uint32,
        x_ptr: cutlass.Uint64,
        desc_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        K: cutlass.Uint32,
        n_segs: cutlass.Uint32,
        sx_base: cutlass.Uint32,
    ):
        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)
        m0 = cur_by if cutlass.const_expr(bt == 1) else (cur_by << cutlass.Uint32(m0_shift))
        if m0 < M:
            # Uniform segment lookup across the CTA
            s_idx = cutlass.Uint32(0)
            dptr = desc_ptr
            found = cutlass.Uint32(0)
            cstart = cutlass.Uint32(0)
            while (s_idx < n_segs) & (found == cutlass.Uint32(0)):
                w_cta = op.ld_g_nc_u64(dptr)
                cs = cutlass.Uint32(w_cta)
                ce = cutlass.Uint32(w_cta >> cutlass.Uint64(32))
                if (cur_bx >= cs) & (cur_bx < ce):
                    cstart = cs
                    found = cutlass.Uint32(1)
                else:
                    s_idx = s_idx + cutlass.Uint32(1)
                    dptr = dptr + cutlass.Uint64(64)

            if found != cutlass.Uint32(0):
                w_fn = op.ld_g_nc_u64(dptr + cutlass.Uint64(8))
                fmt = cutlass.Uint32(w_fn)
                Ns = cutlass.Uint32(w_fn >> cutlass.Uint64(32))
                n_cta = (cur_bx - cstart) << cutlass.Uint32(2)
                n = n_cta + warp
                cta_valid = (n_cta < Ns) & (K > cutlass.Uint32(0)) if cutlass.const_expr(use_smem) else (n < Ns)
                if cta_valid:
                    n_valid = n < Ns
                    w_base = op.ld_g_nc_u64(dptr + cutlass.Uint64(24))
                    m_rem = M - m0
                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    a2 = cutlass.Float32(0.0)
                    a3 = cutlass.Float32(0.0)
                    a4 = cutlass.Float32(0.0)
                    a5 = cutlass.Float32(0.0)
                    a6 = cutlass.Float32(0.0)
                    a7 = cutlass.Float32(0.0)

                    if cutlass.const_expr(use_smem):
                        if fmt == cutlass.Uint32(0):
                            # BF16: 256 cols/iter, 32 chunks/tok, swizzle=0
                            kidx0 = lane << cutlass.Uint32(3)
                            wp = w_base + ((cutlass.Uint64(n) * cutlass.Uint64(K) + cutlass.Uint64(kidx0)) << cutlass.Uint64(1))
                            off0, sx_w, xb_p = compute_smem_x_setup(
                                tid, lane, m0, K, x_ptr, sx_base, 32, 512, 0, 0, 8, 1
                            )
                            kbase = cutlass.Uint32(0)
                            while kbase < K:
                                p_wb = ((kbase + kidx0) < K) & n_valid
                                p_wu = cutlass.select_(p_wb, cutlass.Uint32(1), cutlass.Uint32(0))
                                w0 = cutlass.Uint32(0)
                                w1 = cutlass.Uint32(0)
                                w2 = cutlass.Uint32(0)
                                w3 = cutlass.Uint32(0)
                                for stage_i in cutlass.range_constexpr(ml_n_stages):
                                    bi_start = stage_i * 4
                                    stage_smem_x_cp_async(
                                        tid, kbase, K, m_rem, x_ptr, xb_p, sx_w, 32, 512, 8, 1, 4, bi_start
                                    )
                                    if cutlass.const_expr(stage_i == 0):
                                        w0, w1, w2, w3 = op.ld_g_nc_l1na_v4_pred_z(wp, p_wu, l2_256b=use_l2)
                                    arch.cp_async_wait_group(0)
                                    arch.sync_threads()
                                    if p_wb:
                                        fw0, fw1 = op.unpack_bf16x2(w0)
                                        fw2, fw3 = op.unpack_bf16x2(w1)
                                        fw4, fw5 = op.unpack_bf16x2(w2)
                                        fw6, fw7 = op.unpack_bf16x2(w3)
                                        sxp = sx_base + off0
                                        if cutlass.const_expr(stage_i == 0):
                                            a0, a1, a2, a3 = _smem_dot_bf16_4(
                                                sxp, 512, fw0, fw1, fw2, fw3, fw4, fw5, fw6, fw7, a0, a1, a2, a3
                                            )
                                        else:
                                            a4, a5, a6, a7 = _smem_dot_bf16_4(
                                                sxp, 512, fw0, fw1, fw2, fw3, fw4, fw5, fw6, fw7, a4, a5, a6, a7
                                            )
                                    if cutlass.const_expr(stage_i + 1 < ml_n_stages):
                                        arch.sync_threads()
                                kbase = kbase + cutlass.Uint32(256)
                                wp = wp + cutlass.Uint64(512)
                                xb_p = xb_p + cutlass.Uint64(512)
                                op.sync_threads_if_lt(kbase, K)
                        elif fmt == cutlass.Uint32(1):
                            # MXFP8: 512 cols/iter, 64 chunks/tok, swizzle shift=1
                            kidx0 = lane << cutlass.Uint32(4)
                            sc_base = op.ld_g_nc_u64(dptr + cutlass.Uint64(32))
                            ngrp = K >> cutlass.Uint32(5)
                            wp = w_base + cutlass.Uint64(n) * cutlass.Uint64(K) + cutlass.Uint64(kidx0)
                            scp = sc_base + cutlass.Uint64(n) * cutlass.Uint64(ngrp) + cutlass.Uint64(kidx0 >> cutlass.Uint32(5))
                            off0, sx_w, xb_p = compute_smem_x_setup(
                                tid, lane, m0, K, x_ptr, sx_base, 64, 1024, 1, 1, 8, 1
                            )
                            kbase = cutlass.Uint32(0)
                            while kbase < K:
                                tid_k = op.read_tid_x_volatile()
                                p_wb = ((kbase + ((tid_k & cutlass.Uint32(31)) << cutlass.Uint32(4))) < K) & n_valid
                                p_wu = cutlass.select_(p_wb, cutlass.Uint32(1), cutlass.Uint32(0))
                                w0 = cutlass.Uint32(0)
                                w1 = cutlass.Uint32(0)
                                w2 = cutlass.Uint32(0)
                                w3 = cutlass.Uint32(0)
                                sc_u8 = cutlass.Uint32(0)
                                for stage_i in cutlass.range_constexpr(ml_n_stages):
                                    bi_start = stage_i * 4
                                    stage_smem_x_cp_async(
                                        tid_k, kbase, K, m_rem, x_ptr, xb_p, sx_w, 64, 1024, 8, 1, 4, bi_start
                                    )
                                    if cutlass.const_expr(stage_i == 0):
                                        w0, w1, w2, w3 = op.ld_g_nc_l1na_v4_pred_z(wp, p_wu, l2_256b=use_l2)
                                        sc_u8 = op.ld_g_nc_u8_pred_z(scp, p_wu)
                                    arch.cp_async_wait_group(0)
                                    arch.sync_threads()
                                    if p_wb:
                                        f_sc0 = op.ue8m0_to_f32(sc_u8)
                                        ld0 = cutlass.Float32(0.0)
                                        ld1 = cutlass.Float32(0.0)
                                        ld2 = cutlass.Float32(0.0)
                                        ld3 = cutlass.Float32(0.0)
                                        fw0, fw1, fw2, fw3 = op.e4m3x4_u32_to_f32x4(w0)
                                        fw4, fw5, fw6, fw7 = op.e4m3x4_u32_to_f32x4(w1)
                                        ld0, ld1, ld2, ld3 = _smem_dot_bf16_4(
                                            sx_base + off0, 1024, fw0, fw1, fw2, fw3, fw4, fw5, fw6, fw7, ld0, ld1, ld2, ld3
                                        )
                                        fw0, fw1, fw2, fw3 = op.e4m3x4_u32_to_f32x4(w2)
                                        fw4, fw5, fw6, fw7 = op.e4m3x4_u32_to_f32x4(w3)
                                        ld0, ld1, ld2, ld3 = _smem_dot_bf16_4(
                                            sx_base + (off0 ^ cutlass.Uint32(16)),
                                            1024,
                                            fw0, fw1, fw2, fw3, fw4, fw5, fw6, fw7,
                                            ld0, ld1, ld2, ld3,
                                        )
                                        if cutlass.const_expr(stage_i == 0):
                                            a0 = op.fma_rn_f32(ld0, f_sc0, a0)
                                            a1 = op.fma_rn_f32(ld1, f_sc0, a1)
                                            a2 = op.fma_rn_f32(ld2, f_sc0, a2)
                                            a3 = op.fma_rn_f32(ld3, f_sc0, a3)
                                        else:
                                            a4 = op.fma_rn_f32(ld0, f_sc0, a4)
                                            a5 = op.fma_rn_f32(ld1, f_sc0, a5)
                                            a6 = op.fma_rn_f32(ld2, f_sc0, a6)
                                            a7 = op.fma_rn_f32(ld3, f_sc0, a7)
                                    if cutlass.const_expr(stage_i + 1 < ml_n_stages):
                                        arch.sync_threads()
                                kbase = kbase + cutlass.Uint32(512)
                                wp = wp + cutlass.Uint64(512)
                                scp = scp + cutlass.Uint64(16)
                                xb_p = xb_p + cutlass.Uint64(1024)
                                op.sync_threads_if_lt(kbase, K)
                        else:
                            # NVFP4: 1024 cols/iter, 128 chunks/tok, swizzle shift=2
                            kidx0 = lane << cutlass.Uint32(5)
                            sc_base = op.ld_g_nc_u64(dptr + cutlass.Uint64(32))
                            half_k = K >> cutlass.Uint32(1)
                            ngrp = K >> cutlass.Uint32(4)
                            wp = w_base + cutlass.Uint64(n) * cutlass.Uint64(half_k) + cutlass.Uint64(kidx0 >> cutlass.Uint32(1))
                            scp = sc_base + cutlass.Uint64(n) * cutlass.Uint64(ngrp) + cutlass.Uint64(kidx0 >> cutlass.Uint32(4))
                            off0, sx_w, xb_p = compute_smem_x_setup(
                                tid, lane, m0, K, x_ptr, sx_base, 128, 2048, 2, 2, 8, 1
                            )
                            kbase = cutlass.Uint32(0)
                            while kbase < K:
                                tid_k = op.read_tid_x_volatile()
                                p_wb = ((kbase + ((tid_k & cutlass.Uint32(31)) << cutlass.Uint32(5))) < K) & n_valid
                                p_wu = cutlass.select_(p_wb, cutlass.Uint32(1), cutlass.Uint32(0))
                                w0 = cutlass.Uint32(0)
                                w1 = cutlass.Uint32(0)
                                w2 = cutlass.Uint32(0)
                                w3 = cutlass.Uint32(0)
                                h_sc = cutlass.Uint16(0)
                                for stage_i in cutlass.range_constexpr(ml_n_stages):
                                    bi_start = stage_i * 4
                                    stage_smem_x_cp_async(
                                        tid_k, kbase, K, m_rem, x_ptr, xb_p, sx_w, 128, 2048, 8, 1, 4, bi_start
                                    )
                                    if cutlass.const_expr(stage_i == 0):
                                        w0, w1, w2, w3 = op.ld_g_nc_l1na_v4_pred_z(wp, p_wu, l2_256b=use_l2)
                                        h_sc = op.ld_g_u16_pred_z(scp, p_wu, nc=True)
                                    arch.cp_async_wait_group(0)
                                    arch.sync_threads()
                                    if p_wb:
                                        f_sc0, f_sc1 = op.e4m3x2_u16_to_f32x2(h_sc)
                                        for h_idx in cutlass.range_constexpr(4):
                                            wreg = w0 if h_idx == 0 else (w1 if h_idx == 1 else (w2 if h_idx == 2 else w3))
                                            f_sc = f_sc0 if h_idx < 2 else f_sc1
                                            fw0, fw1, fw2, fw3, fw4, fw5, fw6, fw7 = op.e2m1x8_u32_to_f32x8_scaled(
                                                wreg, f_sc
                                            )
                                            sxp = sx_base + (
                                                off0 if h_idx == 0 else (off0 ^ cutlass.Uint32(h_idx * 16))
                                            )
                                            if cutlass.const_expr(stage_i == 0):
                                                a0, a1, a2, a3 = _smem_dot_bf16_4(
                                                    sxp, 2048, fw0, fw1, fw2, fw3, fw4, fw5, fw6, fw7, a0, a1, a2, a3
                                                )
                                            else:
                                                a4, a5, a6, a7 = _smem_dot_bf16_4(
                                                    sxp, 2048, fw0, fw1, fw2, fw3, fw4, fw5, fw6, fw7, a4, a5, a6, a7
                                                )
                                    if cutlass.const_expr(stage_i + 1 < ml_n_stages):
                                        arch.sync_threads()
                                kbase = kbase + cutlass.Uint32(1024)
                                wp = wp + cutlass.Uint64(512)
                                scp = scp + cutlass.Uint64(64)
                                xb_p = xb_p + cutlass.Uint64(2048)
                                op.sync_threads_if_lt(kbase, K)
                    else:
                        # bt == 1 direct path
                        xrow0 = x_ptr + ((cutlass.Uint64(m0) * cutlass.Uint64(K)) << cutlass.Uint64(1))
                        if fmt == cutlass.Uint32(0):
                            kidx = lane << cutlass.Uint32(3)
                            if kidx < K:
                                wp = w_base + ((cutlass.Uint64(n) * cutlass.Uint64(K) + cutlass.Uint64(kidx)) << cutlass.Uint64(1))
                                xb_p = xrow0 + (cutlass.Uint64(kidx) << cutlass.Uint64(1))
                                while kidx < K:
                                    w0, w1, w2, w3 = op.ld_g_nc_l1na_v4(wp, l2_256b=use_l2)
                                    xr0, xr1, xr2, xr3 = op.ld_g_v4_b32(xb_p)
                                    for wr, xr in ((w0, xr0), (w1, xr1), (w2, xr2), (w3, xr3)):
                                        wa, wb = op.unpack_bf16x2(wr)
                                        xa, xb = op.unpack_bf16x2(xr)
                                        a0 = op.fma_rn_f32(xa, wa, a0)
                                        a0 = op.fma_rn_f32(xb, wb, a0)
                                    wp = wp + cutlass.Uint64(512)
                                    xb_p = xb_p + cutlass.Uint64(512)
                                    kidx = kidx + cutlass.Uint32(256)
                        elif fmt == cutlass.Uint32(1):
                            kidx = lane << cutlass.Uint32(4)
                            if kidx < K:
                                sc_base = op.ld_g_nc_u64(dptr + cutlass.Uint64(32))
                                ngrp = K >> cutlass.Uint32(5)
                                wp = w_base + cutlass.Uint64(n) * cutlass.Uint64(K) + cutlass.Uint64(kidx)
                                scp = sc_base + cutlass.Uint64(n) * cutlass.Uint64(ngrp) + cutlass.Uint64(kidx >> cutlass.Uint32(5))
                                xb_p = xrow0 + (cutlass.Uint64(kidx) << cutlass.Uint64(1))
                                while kidx < K:
                                    w0, w1, w2, w3 = op.ld_g_nc_l1na_v4(wp, l2_256b=use_l2)
                                    sc_u8 = op.ld_g_u8(scp, nc=True)
                                    f_sc0 = op.ue8m0_to_f32(sc_u8)
                                    ld0 = cutlass.Float32(0.0)
                                    for hi in cutlass.range_constexpr(2):
                                        wa = w0 if hi == 0 else w2
                                        wb = w1 if hi == 0 else w3
                                        fw0, fw1, fw2, fw3 = op.e4m3x4_u32_to_f32x4(wa)
                                        fw4, fw5, fw6, fw7 = op.e4m3x4_u32_to_f32x4(wb)
                                        xr0, xr1, xr2, xr3 = op.ld_g_v4_b32(xb_p + cutlass.Uint64(hi * 16))
                                        xa, xb = op.unpack_bf16x2(xr0)
                                        ld0 = op.fma_rn_f32(xa, fw0, ld0)
                                        ld0 = op.fma_rn_f32(xb, fw1, ld0)
                                        xa, xb = op.unpack_bf16x2(xr1)
                                        ld0 = op.fma_rn_f32(xa, fw2, ld0)
                                        ld0 = op.fma_rn_f32(xb, fw3, ld0)
                                        xa, xb = op.unpack_bf16x2(xr2)
                                        ld0 = op.fma_rn_f32(xa, fw4, ld0)
                                        ld0 = op.fma_rn_f32(xb, fw5, ld0)
                                        xa, xb = op.unpack_bf16x2(xr3)
                                        ld0 = op.fma_rn_f32(xa, fw6, ld0)
                                        ld0 = op.fma_rn_f32(xb, fw7, ld0)
                                    a0 = op.fma_rn_f32(ld0, f_sc0, a0)
                                    wp = wp + cutlass.Uint64(512)
                                    scp = scp + cutlass.Uint64(16)
                                    xb_p = xb_p + cutlass.Uint64(1024)
                                    kidx = kidx + cutlass.Uint32(512)
                        else:
                            kidx = lane << cutlass.Uint32(5)
                            if kidx < K:
                                sc_base = op.ld_g_nc_u64(dptr + cutlass.Uint64(32))
                                half_k = K >> cutlass.Uint32(1)
                                ngrp = K >> cutlass.Uint32(4)
                                wp = w_base + cutlass.Uint64(n) * cutlass.Uint64(half_k) + cutlass.Uint64(kidx >> cutlass.Uint32(1))
                                scp = sc_base + cutlass.Uint64(n) * cutlass.Uint64(ngrp) + cutlass.Uint64(kidx >> cutlass.Uint32(4))
                                xb_p = xrow0 + (cutlass.Uint64(kidx) << cutlass.Uint64(1))
                                while kidx < K:
                                    w0, w1, w2, w3 = op.ld_g_nc_l1na_v4(wp, l2_256b=use_l2)
                                    h_sc = op.ld_g_u16(scp, nc=True)
                                    f_sc0, f_sc1 = op.e4m3x2_u16_to_f32x2(h_sc)
                                    for hi in cutlass.range_constexpr(4):
                                        wreg = w0 if hi == 0 else (w1 if hi == 1 else (w2 if hi == 2 else w3))
                                        f_sc = f_sc0 if hi < 2 else f_sc1
                                        fw0, fw1, fw2, fw3, fw4, fw5, fw6, fw7 = op.e2m1x8_u32_to_f32x8_scaled(wreg, f_sc)
                                        xr0, xr1, xr2, xr3 = op.ld_g_v4_b32(xb_p + cutlass.Uint64(hi * 16))
                                        xa, xb = op.unpack_bf16x2(xr0)
                                        a0 = op.fma_rn_f32(xa, fw0, a0)
                                        a0 = op.fma_rn_f32(xb, fw1, a0)
                                        xa, xb = op.unpack_bf16x2(xr1)
                                        a0 = op.fma_rn_f32(xa, fw2, a0)
                                        a0 = op.fma_rn_f32(xb, fw3, a0)
                                        xa, xb = op.unpack_bf16x2(xr2)
                                        a0 = op.fma_rn_f32(xa, fw4, a0)
                                        a0 = op.fma_rn_f32(xb, fw5, a0)
                                        xa, xb = op.unpack_bf16x2(xr3)
                                        a0 = op.fma_rn_f32(xa, fw6, a0)
                                        a0 = op.fma_rn_f32(xb, fw7, a0)
                                    wp = wp + cutlass.Uint64(512)
                                    scp = scp + cutlass.Uint64(64)
                                    xb_p = xb_p + cutlass.Uint64(2048)
                                    kidx = kidx + cutlass.Uint32(1024)

                    # Warp butterfly reduction
                    a0 = op.subwarp_reduce_sum(a0, subwarp=32)
                    if cutlass.const_expr(bt > 1):
                        if m_rem > cutlass.Uint32(1):
                            a1 = op.subwarp_reduce_sum(a1, subwarp=32)
                        if m_rem > cutlass.Uint32(2):
                            a2 = op.subwarp_reduce_sum(a2, subwarp=32)
                        if m_rem > cutlass.Uint32(3):
                            a3 = op.subwarp_reduce_sum(a3, subwarp=32)
                    if cutlass.const_expr(bt == 8):
                        if m_rem > cutlass.Uint32(4):
                            a4 = op.subwarp_reduce_sum(a4, subwarp=32)
                        if m_rem > cutlass.Uint32(5):
                            a5 = op.subwarp_reduce_sum(a5, subwarp=32)
                        if m_rem > cutlass.Uint32(6):
                            a6 = op.subwarp_reduce_sum(a6, subwarp=32)
                        if m_rem > cutlass.Uint32(7):
                            a7 = op.subwarp_reduce_sum(a7, subwarp=32)

                    if (lane == cutlass.Uint32(0)) & n_valid:
                        ostride = cutlass.Uint32(op.ld_g_nc_u64(dptr + cutlass.Uint64(16)))
                        y_base = op.ld_g_nc_u64(dptr + cutlass.Uint64(48))
                        bias_p = op.ld_g_nc_u64(dptr + cutlass.Uint64(56))
                        f_s2 = cutlass.Float32(1.0)
                        if fmt == cutlass.Uint32(2):
                            s2_p = op.ld_g_nc_u64(dptr + cutlass.Uint64(40))
                            if s2_p != cutlass.Uint64(0):
                                f_s2 = op.ld_g_f32(s2_p, nc=True)
                        f_bias = cutlass.Float32(0.0)
                        if bias_p != cutlass.Uint64(0):
                            f_bias = op.cvt_bf16_u16_to_f32(
                                op.ld_g_u16(bias_p + (cutlass.Uint64(n) << cutlass.Uint64(1)), nc=True)
                            )
                        ystr = cutlass.Uint64(ostride) << cutlass.Uint64(1)
                        yp = y_base + ((cutlass.Uint64(m0) * cutlass.Uint64(ostride) + cutlass.Uint64(n)) << cutlass.Uint64(1))
                        op.st_g_u16(yp, op.cvt_f32_to_bf16_u16(op.add_f32(op.mul_f32(a0, f_s2), f_bias)))
                        if cutlass.const_expr(bt > 1):
                            if m_rem > cutlass.Uint32(1):
                                op.st_g_u16(yp + ystr, op.cvt_f32_to_bf16_u16(op.add_f32(op.mul_f32(a1, f_s2), f_bias)))
                            if m_rem > cutlass.Uint32(2):
                                op.st_g_u16(yp + ystr * cutlass.Uint64(2), op.cvt_f32_to_bf16_u16(op.add_f32(op.mul_f32(a2, f_s2), f_bias)))
                            if m_rem > cutlass.Uint32(3):
                                op.st_g_u16(yp + ystr * cutlass.Uint64(3), op.cvt_f32_to_bf16_u16(op.add_f32(op.mul_f32(a3, f_s2), f_bias)))
                        if cutlass.const_expr(bt == 8):
                            if m_rem > cutlass.Uint32(4):
                                op.st_g_u16(yp + ystr * cutlass.Uint64(4), op.cvt_f32_to_bf16_u16(op.add_f32(op.mul_f32(a4, f_s2), f_bias)))
                            if m_rem > cutlass.Uint32(5):
                                op.st_g_u16(yp + ystr * cutlass.Uint64(5), op.cvt_f32_to_bf16_u16(op.add_f32(op.mul_f32(a5, f_s2), f_bias)))
                            if m_rem > cutlass.Uint32(6):
                                op.st_g_u16(yp + ystr * cutlass.Uint64(6), op.cvt_f32_to_bf16_u16(op.add_f32(op.mul_f32(a6, f_s2), f_bias)))
                            if m_rem > cutlass.Uint32(7):
                                op.st_g_u16(yp + ystr * cutlass.Uint64(7), op.cvt_f32_to_bf16_u16(op.add_f32(op.mul_f32(a7, f_s2), f_bias)))

    @cute.kernel
    def _multi_linear_kernel(
        x_ptr: cutlass.Uint64,
        desc_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        K: cutlass.Uint32,
        n_segs: cutlass.Uint32,
    ):
        tid_i, _, _ = arch.thread_idx()
        bx_i, by_i, _ = arch.block_idx()
        tid = cutlass.Uint32(tid_i)

        if cutlass.const_expr(use_smem):
            sX_ptr = arch.alloc_smem(cutlass.Uint32, (ml_bt_stage * 2048) // 4, alignment=16)
            sx_base = op.smem_ptr_u32(sX_ptr)
        else:
            sx_base = cutlass.Uint32(0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if n_segs > cutlass.Uint32(0):
            if cutlass.const_expr(eff_clc):
                s_clc = arch.alloc_smem(cutlass.Uint128, 1, alignment=16)
                s_mbar = arch.alloc_smem(cutlass.Uint64, 1, alignment=8)
                if tid == cutlass.Uint32(0):
                    arch.mbarrier_init(s_mbar, 1)
                arch.mbarrier_init_fence()
                arch.sync_threads()
                clc_phase = cutlass.Int32(0)
                cur_bx = cutlass.Uint32(bx_i)
                cur_by = cutlass.Uint32(by_i)
                clc_keep = cutlass.Int32(1)
                while clc_keep != cutlass.Int32(0):
                    if tid == cutlass.Uint32(0):
                        arch.mbarrier_arrive_and_expect_tx(s_mbar, 16)
                        arch.issue_clc_query(s_mbar, s_clc, multicast=False)
                    _run_one_tile(cur_bx, cur_by, tid, x_ptr, desc_ptr, M, K, n_segs, sx_base)
                    arch.mbarrier_wait(s_mbar, clc_phase)
                    clc_phase = clc_phase ^ cutlass.Int32(1)
                    arch.fence_proxy("async.shared", space="cta")
                    nx, ny, _, clc_keep = arch.clc_response(s_clc)
                    arch.sync_threads()
                    cur_bx = cutlass.Uint32(nx)
                    cur_by = cutlass.Uint32(ny)
            else:
                _run_one_tile(
                    cutlass.Uint32(bx_i),
                    cutlass.Uint32(by_i),
                    tid,
                    x_ptr,
                    desc_ptr,
                    M,
                    K,
                    n_segs,
                    sx_base,
                )

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        x_ptr: cutlass.Uint64,
        desc_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        K: cutlass.Uint32,
        n_segs: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _multi_linear_kernel(x_ptr, desc_ptr, M, K, n_segs).launch(
            grid=(grid_x, grid_y, 1),
            block=(128, 1, 1),
            min_blocks_per_mp=(8 if use_smem else 0),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(bt),
        cutlass.Uint32(256),
        cutlass.Uint32(3),
        cutlass.Int32(64),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args
