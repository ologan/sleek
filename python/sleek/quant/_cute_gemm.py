# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL 4.9 (FrontendNext) factories for Tier-2 Pipelined Split-K W4A16/W8A16 GEMM.

Architecture (preserves 90.9% TC / <=2% cold-L2 perf parity across all 4 Blackwell targets):
  - 2-stage ``cp_async_cg_zfill`` (activations ``sA0/sA1``, hardware ``src-size`` zero-fill) +
    L1-bypass streaming weight loads ``ld.global.nc.L1::no_allocate[.L2::256B].v4`` (NVFP4 128-K
    prefetch spanning S0+S1) + L1-pinned scales ``ld.global.ca.{u16,u8}``.
  - Branchless direct-to-``bf16x2`` dequant bit-hack (``lop3``/``prmt`` + ``arch_ops.mul_bf16x2``,
    ``has_side_effects=False`` — ZERO FP16 round-trip!).
  - 4 separate 128B-aligned ``alloc_smem`` buffers (``sA0, sB0, sA1, sB1``, ``20/24/32 KiB``) with
    ``Swizzle(3, 3, 3)`` + ``warp.LdMatrix8x8x16bOp(False, 4)`` + ``warp.MmaF16BF16Op((16, 8, 16))``
    and only **1 ``bar.sync`` per 64 K-elements**.
  - In-kernel odd ``K % 64 == 32`` ``tail32`` in direct mode, vectorized direct epilogue, or
    deterministic ascending FP32 Split-K partials + ``make_quant_splitk_reduce_kernel``.

Hard invariants:
  - Intentionally omits ``from __future__ import annotations`` for CuTe 4.9.0 FrontendNext.
  - ZERO top-level ``cutlass``, ``cuda``, or ``torch`` imports.
  - ``0 B`` local-memory stack spills, ``fence_lint`` & ``pdl_lint`` clean, #3389 clean symbols.
"""

from ._cute_ops import _ops


def make_quant_gemm_kernel(
    *,
    kind: str = "nvfp4_modelopt",
    x_dtype: str = "bfloat16",
    bias_dtype: str = "none",
    pdl: bool = True,
    epilogue: str = "none",
    tile_m: int = 64,
    tile_n: int = 64,
    split_k: bool = False,
    l2_256b: bool = False,
):
    """Build CuTe DSL Tier-2 pipelined W4A16/W8A16 Tensor-Core GEMM factory (``BK=64, BN in {32, 64}``)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch
    from cutlass.cute.nvgpu import warp
    from cutlass.cutlass_dsl import dsl_user_op

    tm = int(tile_m)
    tn = int(tile_n)
    if isinstance(tile_m, bool) or tm not in (16, 32, 64):
        raise ValueError(f"make_quant_gemm_kernel: tile_m must be in (16, 32, 64), got {tile_m!r}")
    if isinstance(tile_n, bool) or tn not in (32, 64):
        raise ValueError(f"make_quant_gemm_kernel: tile_n must be in (32, 64), got {tile_n!r}")
    if tn == 32 and tm not in (16, 32):
        raise ValueError(f"make_quant_gemm_kernel: tile_n=32 requires tile_m in (16, 32), got tile_m={tm}")

    op = _ops()
    ao = op.ao

    @dsl_user_op
    def _nvfp4_u32_to_raw_bf16x2x4_fast(w_u32, *, loc=None, ip=None):
        """Bit-exact 19-insn E2M1x8 -> 4x raw BF16x2 (unpack (n0,n4)(n1,n5)(n2,n6)(n3,n7) + 4x prmt)."""
        return arch.inline_ptx(
            "{ .reg .b32 s0, m0, r04, r15, r26, r37; "
            "shl.b32 s0, {$r0}, 12; shl.b32 m0, {$r0}, 6; and.b32 s0, s0, 0x80008000; lop3.b32 r04, s0, m0, 0x01C001C0, 0xF8; "
            "shl.b32 s0, {$r0}, 8; shl.b32 m0, {$r0}, 2; and.b32 s0, s0, 0x80008000; lop3.b32 r15, s0, m0, 0x01C001C0, 0xF8; "
            "shl.b32 s0, {$r0}, 4; shr.u32 m0, {$r0}, 2; and.b32 s0, s0, 0x80008000; lop3.b32 r26, s0, m0, 0x01C001C0, 0xF8; "
            "and.b32 s0, {$r0}, 0x80008000; shr.u32 m0, {$r0}, 6; lop3.b32 r37, s0, m0, 0x01C001C0, 0xF8; "
            "prmt.b32 {$w0}, r04, r15, 0x5410; "
            "prmt.b32 {$w1}, r26, r37, 0x5410; "
            "prmt.b32 {$w2}, r04, r15, 0x7632; "
            "prmt.b32 {$w3}, r26, r37, 0x7632; }",
            write_only_types=[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint32(w_u32)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _dequant_nvfp4_u32_fast(w_u32, sc_bf16x2, *, loc=None, ip=None):
        cscale = cutlass.Uint32(0x7E807E80)
        r0, r1, r2, r3 = _nvfp4_u32_to_raw_bf16x2x4_fast(w_u32, loc=loc, ip=ip)
        b0 = ao.mul_bf16x2(ao.mul_bf16x2(r0, cscale, loc=loc, ip=ip), sc_bf16x2, loc=loc, ip=ip)
        b1 = ao.mul_bf16x2(ao.mul_bf16x2(r1, cscale, loc=loc, ip=ip), sc_bf16x2, loc=loc, ip=ip)
        b2 = ao.mul_bf16x2(ao.mul_bf16x2(r2, cscale, loc=loc, ip=ip), sc_bf16x2, loc=loc, ip=ip)
        b3 = ao.mul_bf16x2(ao.mul_bf16x2(r3, cscale, loc=loc, ip=ip), sc_bf16x2, loc=loc, ip=ip)
        return b0, b1, b2, b3

    is_nvfp4 = str(kind) == "nvfp4_modelopt"
    x_dt = str(x_dtype)
    b_dt = str(bias_dtype)
    epi = str(epilogue)
    is_sk = bool(split_k)
    use_pdl = bool(pdl)
    use_l2 = bool(l2_256b)
    use_cp_async = x_dt == "bfloat16"

    m_rep = 2 if tm == 64 else 1
    n_rep = (1 if tn == 32 else 2) if tm == 16 else (2 if tn == 32 else 4)
    m_shift = 4 if tm == 16 else (5 if tm == 32 else 6)
    n_shift = 5 if tn == 32 else 6
    n_a_rows = 1 if tm == 16 else (2 if tm == 32 else 4)
    x_shift = 2 if x_dt == "float32" else 1
    out_shift = 2 if is_sk else x_shift
    kstep_a_bytes = 256 if x_dt == "float32" else 128
    align_mask = 7 if is_sk else ((2 << x_shift) - 1)
    atoms = (1, 4, 1) if tm == 16 else (2, 2, 1)
    perm = (16, tn, 16) if tm == 16 else (32, 32, 16)
    b_ldm_num = 2 if (tm == 16 and tn == 32) else 4
    min_blocks_cfg = ((8 if tm == 16 else 6) if x_dt == "bfloat16" else 4) if tn == 32 else (4 if tm in (16, 32) else 3)

    @cute.jit
    def _stage_a_4(
        s_base: cutlass.Uint32,
        smem_t0: cutlass.Uint32,
        xp0: cutlass.Uint64,
        xp1: cutlass.Uint64,
        xp2: cutlass.Uint64,
        xp3: cutlass.Uint64,
        pa0: cutlass.Boolean,
        pa1: cutlass.Boolean,
        pa2: cutlass.Boolean,
        pa3: cutlass.Boolean,
        tc_lo: cutlass.Boolean,
        advance: cutlass.Constexpr[bool],
        tail32: cutlass.Constexpr[bool],
    ):
        da = s_base + smem_t0
        for idx in cutlass.range_constexpr(n_a_rows):
            r_off = cutlass.Uint32(idx * 16 * 128)
            xp_cur = xp0 if idx == 0 else (xp1 if idx == 1 else (xp2 if idx == 2 else xp3))
            pa_cur = pa0 if idx == 0 else (pa1 if idx == 1 else (pa2 if idx == 2 else pa3))
            if cutlass.const_expr(use_cp_async):
                if cutlass.const_expr(tail32):
                    g_src = cutlass.select_(tc_lo, xp_cur, xp_cur - cutlass.Uint64(64))
                    inb = pa_cur & tc_lo
                    sz = cutlass.select_(inb, cutlass.Int32(16), cutlass.Int32(0))
                    ao.cp_async_cg_zfill(da + r_off, g_src, sz)
                else:
                    sz = cutlass.select_(pa_cur, cutlass.Int32(16), cutlass.Int32(0))
                    ao.cp_async_cg_zfill(da + r_off, xp_cur, sz)
            else:
                inb = (pa_cur & tc_lo) if cutlass.const_expr(tail32) else pa_cur
                r0 = cutlass.Uint32(0)
                r1 = cutlass.Uint32(0)
                r2 = cutlass.Uint32(0)
                r3 = cutlass.Uint32(0)
                if inb:
                    if cutlass.const_expr(x_dt == "float16"):
                        h0, h1, h2, h3 = op.ld_g_v4_b32(xp_cur)
                        f0, f1 = op.unpack_f16x2(h0)
                        r0 = op.pack_bf16x2(f0, f1)
                        f0, f1 = op.unpack_f16x2(h1)
                        r1 = op.pack_bf16x2(f0, f1)
                        f0, f1 = op.unpack_f16x2(h2)
                        r2 = op.pack_bf16x2(f0, f1)
                        f0, f1 = op.unpack_f16x2(h3)
                        r3 = op.pack_bf16x2(f0, f1)
                    else:
                        f0, f1, f2, f3 = op.ld_g_v4_f32(xp_cur)
                        r0 = op.pack_bf16x2(f0, f1)
                        r1 = op.pack_bf16x2(f2, f3)
                        f0, f1, f2, f3 = op.ld_g_v4_f32(xp_cur + cutlass.Uint64(16))
                        r2 = op.pack_bf16x2(f0, f1)
                        r3 = op.pack_bf16x2(f2, f3)
                op.st_s_v4_b32(da + r_off, r0, r1, r2, r3)
        if cutlass.const_expr(use_cp_async):
            arch.cp_async_commit_group()
        if cutlass.const_expr(advance):
            step = cutlass.Uint64(kstep_a_bytes)
            xp0 = xp0 + step
            if cutlass.const_expr(n_a_rows > 1):
                xp1 = xp1 + step
            if cutlass.const_expr(n_a_rows > 2):
                xp2 = xp2 + step
                xp3 = xp3 + step
        return xp0, xp1, xp2, xp3

    @cute.jit
    def _dequant_nvfp4_to_sb_half(
        sb_base: cutlass.Uint32,
        sb_off0: cutlass.Uint32,
        row_off: cutlass.Uint32,
        dw0: cutlass.Uint32,
        dw1: cutlass.Uint32,
        dw2: cutlass.Uint32,
        dw3: cutlass.Uint32,
        dsc: cutlass.Uint16,
    ):
        sc0, sc1 = op.e4m3x2_u16_to_bf16x2_pair(dsc)
        for ci in cutlass.range_constexpr(4):
            wreg = dw0 if ci == 0 else (dw1 if ci == 1 else (dw2 if ci == 2 else dw3))
            sc_vec = sc0 if ci < 2 else sc1
            a0, a1, a2, a3 = _dequant_nvfp4_u32_fast(wreg, sc_vec)
            s_off = sb_off0 if ci == 0 else (sb_off0 ^ cutlass.Uint32(ci * 16))
            op.st_s_v4_b32(sb_base + s_off + row_off, a0, a1, a2, a3)

    @cute.jit
    def _dequant_nvfp4_to_sb_stage0(
        sb_base: cutlass.Uint32,
        sb_off0: cutlass.Uint32,
        row_off_bfly: cutlass.Uint32,
        sb_off_bfly: cutlass.Uint32,
        c4_lo: cutlass.Boolean,
        w0: cutlass.Uint32,
        w1: cutlass.Uint32,
        w2: cutlass.Uint32,
        w3: cutlass.Uint32,
        w4: cutlass.Uint32,
        w5: cutlass.Uint32,
        w6: cutlass.Uint32,
        w7: cutlass.Uint32,
        h_sc0: cutlass.Uint16,
        h_sc1: cutlass.Uint16,
    ):
        if cutlass.const_expr(tn == 64):
            p4 = ao.shfl_bfly_mask(w4, cutlass.Int32(2))
            p5 = ao.shfl_bfly_mask(w5, cutlass.Int32(2))
            p6 = ao.shfl_bfly_mask(w6, cutlass.Int32(2))
            p7 = ao.shfl_bfly_mask(w7, cutlass.Int32(2))
            psc1_u32 = ao.shfl_bfly_mask(cutlass.Uint32(h_sc1), cutlass.Int32(2))
            dw0 = cutlass.select_(c4_lo, w0, p4)
            dw1 = cutlass.select_(c4_lo, w1, p5)
            dw2 = cutlass.select_(c4_lo, w2, p6)
            dw3 = cutlass.select_(c4_lo, w3, p7)
            dsc = cutlass.Uint16(cutlass.select_(c4_lo, cutlass.Uint32(h_sc0), psc1_u32))
            _dequant_nvfp4_to_sb_half(sb_base, sb_off0, row_off_bfly, dw0, dw1, dw2, dw3, dsc)
        else:
            p2 = ao.shfl_bfly_mask(w2, cutlass.Int32(2))
            p3 = ao.shfl_bfly_mask(w3, cutlass.Int32(2))
            psc0_u32 = ao.shfl_bfly_mask(cutlass.Uint32(h_sc0), cutlass.Int32(2))
            dw0 = cutlass.select_(c4_lo, w0, p2)
            dw1 = cutlass.select_(c4_lo, w1, p3)
            dsc = cutlass.Uint16(cutlass.select_(c4_lo, cutlass.Uint32(h_sc0), psc0_u32))
            sc0, sc1 = op.e4m3x2_u16_to_bf16x2_pair(dsc)
            sc_vec = cutlass.select_(c4_lo, sc0, sc1)
            a0, a1, a2, a3 = _dequant_nvfp4_u32_fast(dw0, sc_vec)
            op.st_s_v4_b32(sb_base + sb_off_bfly, a0, a1, a2, a3)
            a0, a1, a2, a3 = _dequant_nvfp4_u32_fast(dw1, sc_vec)
            op.st_s_v4_b32(sb_base + (sb_off_bfly ^ cutlass.Uint32(16)), a0, a1, a2, a3)

    @cute.jit
    def _dequant_nvfp4_to_sb_stage1(
        sb_base: cutlass.Uint32,
        sb_off0: cutlass.Uint32,
        row_off_bfly: cutlass.Uint32,
        sb_off_bfly: cutlass.Uint32,
        c4_lo: cutlass.Boolean,
        w0: cutlass.Uint32,
        w1: cutlass.Uint32,
        w2: cutlass.Uint32,
        w3: cutlass.Uint32,
        w4: cutlass.Uint32,
        w5: cutlass.Uint32,
        w6: cutlass.Uint32,
        w7: cutlass.Uint32,
        h_sc0: cutlass.Uint16,
        h_sc1: cutlass.Uint16,
    ):
        if cutlass.const_expr(tn == 64):
            p0 = ao.shfl_bfly_mask(w0, cutlass.Int32(2))
            p1 = ao.shfl_bfly_mask(w1, cutlass.Int32(2))
            p2 = ao.shfl_bfly_mask(w2, cutlass.Int32(2))
            p3 = ao.shfl_bfly_mask(w3, cutlass.Int32(2))
            psc0_u32 = ao.shfl_bfly_mask(cutlass.Uint32(h_sc0), cutlass.Int32(2))
            dw0 = cutlass.select_(c4_lo, p0, w4)
            dw1 = cutlass.select_(c4_lo, p1, w5)
            dw2 = cutlass.select_(c4_lo, p2, w6)
            dw3 = cutlass.select_(c4_lo, p3, w7)
            dsc = cutlass.Uint16(cutlass.select_(c4_lo, psc0_u32, cutlass.Uint32(h_sc1)))
            _dequant_nvfp4_to_sb_half(sb_base, sb_off0, row_off_bfly, dw0, dw1, dw2, dw3, dsc)
        else:
            p0 = ao.shfl_bfly_mask(w0, cutlass.Int32(2))
            p1 = ao.shfl_bfly_mask(w1, cutlass.Int32(2))
            psc0_u32 = ao.shfl_bfly_mask(cutlass.Uint32(h_sc0), cutlass.Int32(2))
            dw0 = cutlass.select_(c4_lo, p0, w2)
            dw1 = cutlass.select_(c4_lo, p1, w3)
            dsc = cutlass.Uint16(cutlass.select_(c4_lo, psc0_u32, cutlass.Uint32(h_sc0)))
            sc0, sc1 = op.e4m3x2_u16_to_bf16x2_pair(dsc)
            sc_vec = cutlass.select_(c4_lo, sc0, sc1)
            a0, a1, a2, a3 = _dequant_nvfp4_u32_fast(dw0, sc_vec)
            op.st_s_v4_b32(sb_base + sb_off_bfly, a0, a1, a2, a3)
            a0, a1, a2, a3 = _dequant_nvfp4_u32_fast(dw1, sc_vec)
            op.st_s_v4_b32(sb_base + (sb_off_bfly ^ cutlass.Uint32(16)), a0, a1, a2, a3)

    @cute.jit
    def _dequant_nvfp4_to_sb_tail(
        sb_base: cutlass.Uint32,
        sb_off0: cutlass.Uint32,
        w0: cutlass.Uint32,
        w1: cutlass.Uint32,
        w2: cutlass.Uint32,
        w3: cutlass.Uint32,
        w4: cutlass.Uint32,
        w5: cutlass.Uint32,
        w6: cutlass.Uint32,
        w7: cutlass.Uint32,
        h_sc0: cutlass.Uint16,
        h_sc1: cutlass.Uint16,
    ):
        _dequant_nvfp4_to_sb_half(sb_base, sb_off0, cutlass.Uint32(0), w0, w1, w2, w3, h_sc0)
        if cutlass.const_expr(tn == 64):
            _dequant_nvfp4_to_sb_half(sb_base, sb_off0, cutlass.Uint32(4096), w4, w5, w6, w7, h_sc1)

    @cute.jit
    def _dequant_mxfp8_to_sb(
        sb_base: cutlass.Uint32,
        sb_off0: cutlass.Uint32,
        w0: cutlass.Uint32,
        w1: cutlass.Uint32,
        w2: cutlass.Uint32,
        w3: cutlass.Uint32,
        w4: cutlass.Uint32,
        w5: cutlass.Uint32,
        w6: cutlass.Uint32,
        w7: cutlass.Uint32,
        sc0_u8: cutlass.Uint32,
        sc1_u8: cutlass.Uint32,
    ):
        n_passes = cutlass.const_expr(2 if tn == 64 else 1)
        for pass_i in cutlass.range_constexpr(n_passes):
            row_off = cutlass.Uint32(pass_i * 4096)
            sc_vec = op.ue8m0_to_bf16x2(sc0_u8 if pass_i == 0 else sc1_u8)
            for ci in cutlass.range_constexpr(2):
                wa = (w0 if ci == 0 else w2) if pass_i == 0 else (w4 if ci == 0 else w6)
                wb = (w1 if ci == 0 else w3) if pass_i == 0 else (w5 if ci == 0 else w7)
                a0, a1 = op.dequant_mxfp8_u32_to_bf16x2x2(wa, sc_vec)
                a2, a3 = op.dequant_mxfp8_u32_to_bf16x2x2(wb, sc_vec)
                s_off = sb_off0 if ci == 0 else (sb_off0 ^ cutlass.Uint32(16))
                op.st_s_v4_b32(sb_base + s_off + row_off, a0, a1, a2, a3)

    @cute.kernel
    def _quant_gemm_kernel(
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
        sk: cutlass.Uint32,
    ):
        tid_i, _, _ = arch.thread_idx()
        bx_i, by_i, bz_i = arch.block_idx()
        tid = cutlass.Uint32(tid_i)
        n0 = cutlass.Uint32(bx_i) << cutlass.Uint32(n_shift)
        m0 = cutlass.Uint32(by_i) << cutlass.Uint32(m_shift)

        # 4 separate 128B-aligned SMEM buffers so sleek-ptx fence_lint proves stage disjointness
        sA0_ptr = arch.alloc_smem(cutlass.BFloat16, tm * 64, alignment=128)
        sB0_ptr = arch.alloc_smem(cutlass.BFloat16, tn * 64, alignment=128)
        sA1_ptr = arch.alloc_smem(cutlass.BFloat16, tm * 64, alignment=128)
        sB1_ptr = arch.alloc_smem(cutlass.BFloat16, tn * 64, alignment=128)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if (m0 < M) & (n0 < N):
            base_a0 = op.smem_ptr_u32(sA0_ptr)
            base_b0 = op.smem_ptr_u32(sB0_ptr)
            base_a1 = op.smem_ptr_u32(sA1_ptr)
            base_b1 = op.smem_ptr_u32(sB1_ptr)

            swz = cute.make_swizzle(3, 3, 3)
            layA = cute.make_composed_layout(swz, 0, cute.make_layout((tm, 64), stride=(64, 1)))
            layB = cute.make_composed_layout(swz, 0, cute.make_layout((tn, 64), stride=(64, 1)))
            sA0 = cute.make_tensor(sA0_ptr, layA)
            sB0 = cute.make_tensor(sB0_ptr, layB)
            sA1 = cute.make_tensor(sA1_ptr, layA)
            sB1 = cute.make_tensor(sB1_ptr, layB)

            mma_op = warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16))
            tiled_mma = cute.make_tiled_mma(mma_op, cute.make_layout(atoms), permutation_mnk=perm)
            thr_mma = tiled_mma.get_slice(tid_i)

            atom_a = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), cutlass.BFloat16)
            atom_b = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, b_ldm_num), cutlass.BFloat16)
            copy_a = cute.make_tiled_copy_A(atom_a, tiled_mma)
            copy_b = cute.make_tiled_copy_B(atom_b, tiled_mma)
            thr_a = copy_a.get_slice(tid_i)
            thr_b = copy_b.get_slice(tid_i)

            tCsA0 = thr_a.partition_S(sA0)
            tCsB0 = thr_b.partition_S(sB0)
            tCsA1 = thr_a.partition_S(sA1)
            tCsB1 = thr_b.partition_S(sB1)
            sA_1 = cute.make_tensor(
                sA0_ptr, cute.make_composed_layout(swz, 0, cute.make_layout((tm, 16), stride=(64, 1)))
            )
            sB_1 = cute.make_tensor(
                sB0_ptr,
                cute.make_composed_layout(swz, 0, cute.make_layout((tn, 16), stride=(64, 1))),
            )
            tCrA = tiled_mma.make_fragment_A(thr_mma.partition_A(sA_1))
            tCrB = tiled_mma.make_fragment_B(thr_mma.partition_B(sB_1))
            tCrA_view = thr_a.retile(tCrA)
            tCrB_view = thr_b.retile(tCrB)
            acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((tm, tn)), cutlass.Float32)
            acc.fill(0.0)
            cC = cute.make_identity_tensor((tm, tn))
            tCcC = thr_mma.partition_C(cC)

            # K-range partitioning (Split-K vs Direct)
            if cutlass.const_expr(is_sk):
                ks_u = cutlass.Uint32(bz_i)
                kbn = K >> cutlass.Uint32(6)
                kchunk = kbn // sk
                krem = kbn % sk
                kb0 = ks_u * kchunk + cutlass.select_(ks_u < krem, ks_u, krem)
                rem_kb = kchunk + cutlass.select_(ks_u < krem, cutlass.Uint32(1), cutlass.Uint32(0))
            else:
                kb0 = cutlass.Uint32(0)
                rem_kb = K >> cutlass.Uint32(6)

            # Hoisted activation pointers & XOR-swizzled SMEM offset
            m_last = M - cutlass.Uint32(1)
            trow = tid >> cutlass.Uint32(3)
            tchunk = tid & cutlass.Uint32(7)
            tc_lo = tchunk < cutlass.Uint32(4)
            smem_t0 = (trow << cutlass.Uint32(7)) + ((tchunk ^ (trow & cutlass.Uint32(7))) << cutlass.Uint32(4))
            kcol_b = cutlass.Uint64((kb0 << cutlass.Uint32(6)) + (tchunk << cutlass.Uint32(3))) << cutlass.Uint64(x_shift)

            rg0 = m0 + trow
            pa0 = rg0 < M
            rg0_s = cutlass.select_(pa0, rg0, m_last)
            xp0 = x_ptr + ((cutlass.Uint64(rg0_s) * cutlass.Uint64(K)) << cutlass.Uint64(x_shift)) + kcol_b

            if cutlass.const_expr(n_a_rows > 1):
                rg1 = rg0 + cutlass.Uint32(16)
                pa1 = rg1 < M
                rg1_s = cutlass.select_(pa1, rg1, m_last)
                xp1 = x_ptr + ((cutlass.Uint64(rg1_s) * cutlass.Uint64(K)) << cutlass.Uint64(x_shift)) + kcol_b
            else:
                pa1 = pa0
                xp1 = xp0

            if cutlass.const_expr(n_a_rows > 2):
                rg2 = rg0 + cutlass.Uint32(32)
                pa2 = rg2 < M
                rg2_s = cutlass.select_(pa2, rg2, m_last)
                xp2 = x_ptr + ((cutlass.Uint64(rg2_s) * cutlass.Uint64(K)) << cutlass.Uint64(x_shift)) + kcol_b
                rg3 = rg0 + cutlass.Uint32(48)
                pa3 = rg3 < M
                rg3_s = cutlass.select_(pa3, rg3, m_last)
                xp3 = x_ptr + ((cutlass.Uint64(rg3_s) * cutlass.Uint64(K)) << cutlass.Uint64(x_shift)) + kcol_b
            else:
                pa2 = pa0
                xp2 = xp0
                pa3 = pa0
                xp3 = xp0

            # Hoisted 4-threads/row weight & scale pointers (64 B/row coalesced 128-K NVFP4 / 64-K MXFP8)
            nb_row = tid >> cutlass.Uint32(2)
            c4 = tid & cutlass.Uint32(3)
            c4_lo = c4 < cutlass.Uint32(2)
            c4_0 = c4 == cutlass.Uint32(0)
            row_off_bfly = cutlass.select_(c4_lo, cutlass.Uint32(0), cutlass.Uint32(4096))
            ng0 = n0 + nb_row
            ng1 = ng0 + cutlass.Uint32(32)
            p_nb0 = ng0 < N
            p_nb1 = ng1 < N
            nb_row_b = nb_row << cutlass.Uint32(7)

            if cutlass.const_expr(is_nvfp4):
                nb_half = c4 & cutlass.Uint32(1)
                sb_off0 = nb_row_b + (((nb_half << cutlass.Uint32(2)) ^ (nb_row & cutlass.Uint32(7))) << cutlass.Uint32(4))
                sb_off_bfly = cutlass.select_(c4_lo, sb_off0, sb_off0 ^ cutlass.Uint32(32))
                half_k = K >> cutlass.Uint32(1)
                ngrp = K >> cutlass.Uint32(4)
                w_koff = cutlass.Uint64((kb0 << cutlass.Uint32(5)) + (c4 << cutlass.Uint32(4)))
                wp0 = w_ptr + cutlass.Uint64(ng0) * cutlass.Uint64(half_k) + w_koff
                wp1 = (w_ptr + cutlass.Uint64(ng1) * cutlass.Uint64(half_k) + w_koff) if cutlass.const_expr(tn == 64) else wp0
                sc_koff = cutlass.Uint64((kb0 << cutlass.Uint32(2)) + (c4 << cutlass.Uint32(1)))
                scp0 = sc_ptr + cutlass.Uint64(ng0) * cutlass.Uint64(ngrp) + sc_koff
                scp1 = (sc_ptr + cutlass.Uint64(ng1) * cutlass.Uint64(ngrp) + sc_koff) if cutlass.const_expr(tn == 64) else scp0
            else:
                sb_off0 = nb_row_b + (((c4 << cutlass.Uint32(1)) ^ (nb_row & cutlass.Uint32(7))) << cutlass.Uint32(4))
                sb_off_bfly = sb_off0
                ngrp = K >> cutlass.Uint32(5)
                w_koff = cutlass.Uint64((kb0 << cutlass.Uint32(6)) + (c4 << cutlass.Uint32(4)))
                wp0 = w_ptr + cutlass.Uint64(ng0) * cutlass.Uint64(K) + w_koff
                wp1 = (w_ptr + cutlass.Uint64(ng1) * cutlass.Uint64(K) + w_koff) if cutlass.const_expr(tn == 64) else wp0
                sc_koff = cutlass.Uint64((kb0 << cutlass.Uint32(1)) + (c4 >> cutlass.Uint32(1)))
                scp0 = sc_ptr + cutlass.Uint64(ng0) * cutlass.Uint64(ngrp) + sc_koff
                scp1 = (sc_ptr + cutlass.Uint64(ng1) * cutlass.Uint64(ngrp) + sc_koff) if cutlass.const_expr(tn == 64) else scp0

            # Mainloop (2-stage unrolled ping-pong, 1 bar.sync / 64 K)
            if rem_kb > cutlass.Uint32(0):
                if cutlass.const_expr(is_nvfp4):
                    w_hi = rem_kb >= cutlass.Uint32(2)
                    xp0, xp1, xp2, xp3 = _stage_a_4(
                        base_a0, smem_t0, xp0, xp1, xp2, xp3, pa0, pa1, pa2, pa3, tc_lo, True, False
                    )
                    c4_ok = c4_lo | w_hi
                    ld0_u = cutlass.select_(p_nb0 & c4_ok, cutlass.Uint32(1), cutlass.Uint32(0))
                    w0, w1, w2, w3 = op.ld_g_nc_l1na_v4_pred_z(wp0, ld0_u, l2_256b=use_l2)
                    h_sc0 = op.ld_g_ca_u16_pred_z(scp0, ld0_u)
                    wp0 = wp0 + cutlass.Uint64(64)
                    scp0 = scp0 + cutlass.Uint64(8)
                    if cutlass.const_expr(tn == 64):
                        ld1_u = cutlass.select_(p_nb1 & c4_ok, cutlass.Uint32(1), cutlass.Uint32(0))
                        w4, w5, w6, w7 = op.ld_g_nc_l1na_v4_pred_z(wp1, ld1_u, l2_256b=use_l2)
                        h_sc1 = op.ld_g_ca_u16_pred_z(scp1, ld1_u)
                        wp1 = wp1 + cutlass.Uint64(64)
                        scp1 = scp1 + cutlass.Uint64(8)
                    else:
                        w4 = cutlass.Uint32(0)
                        w5 = cutlass.Uint32(0)
                        w6 = cutlass.Uint32(0)
                        w7 = cutlass.Uint32(0)
                        h_sc1 = cutlass.Uint16(0)

                    _dequant_nvfp4_to_sb_stage0(
                        base_b0, sb_off0, row_off_bfly, sb_off_bfly, c4_lo,
                        w0, w1, w2, w3, w4, w5, w6, w7, h_sc0, h_sc1,
                    )
                    if w_hi:
                        _dequant_nvfp4_to_sb_stage1(
                            base_b1, sb_off0, row_off_bfly, sb_off_bfly, c4_lo,
                            w0, w1, w2, w3, w4, w5, w6, w7, h_sc0, h_sc1,
                        )
                    if cutlass.const_expr(use_cp_async):
                        arch.cp_async_wait_group(0)
                    arch.sync_threads()

                    even_kb = (rem_kb & cutlass.Uint32(1)) == cutlass.Uint32(0)
                    while rem_kb > cutlass.Uint32(1):
                        if cutlass.const_expr(use_cp_async):
                            xp0, xp1, xp2, xp3 = _stage_a_4(
                                base_a1, smem_t0, xp0, xp1, xp2, xp3, pa0, pa1, pa2, pa3, tc_lo, True, False
                            )
                        need_w = rem_kb > cutlass.Uint32(2)
                        w_hi_n = rem_kb >= cutlass.Uint32(4)
                        if need_w:
                            c4_ok_n = c4_lo | w_hi_n
                            ld0_n = cutlass.select_(p_nb0 & c4_ok_n, cutlass.Uint32(1), cutlass.Uint32(0))
                            h_sc0 = op.ld_g_ca_u16_pred_z(scp0, ld0_n)
                            w0, w1, w2, w3 = op.ld_g_nc_l1na_v4_pred_z(wp0, ld0_n, l2_256b=use_l2)
                            wp0 = wp0 + cutlass.Uint64(64)
                            scp0 = scp0 + cutlass.Uint64(8)
                            if cutlass.const_expr(tn == 64):
                                ld1_n = cutlass.select_(p_nb1 & c4_ok_n, cutlass.Uint32(1), cutlass.Uint32(0))
                                h_sc1 = op.ld_g_ca_u16_pred_z(scp1, ld1_n)
                                w4, w5, w6, w7 = op.ld_g_nc_l1na_v4_pred_z(wp1, ld1_n, l2_256b=use_l2)
                                wp1 = wp1 + cutlass.Uint64(64)
                                scp1 = scp1 + cutlass.Uint64(8)

                        for ks in cutlass.range_constexpr(4):
                            cute.copy(copy_a, tCsA0[None, None, ks], tCrA_view[None, None, 0])
                            cute.copy(copy_b, tCsB0[None, None, ks], tCrB_view[None, None, 0])
                            cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)

                        if cutlass.const_expr(not use_cp_async):
                            xp0, xp1, xp2, xp3 = _stage_a_4(
                                base_a1, smem_t0, xp0, xp1, xp2, xp3, pa0, pa1, pa2, pa3, tc_lo, True, False
                            )
                        else:
                            arch.cp_async_wait_group(0)
                        arch.sync_threads()
                        rem_kb = rem_kb - cutlass.Uint32(1)

                        if rem_kb > cutlass.Uint32(1):
                            if cutlass.const_expr(use_cp_async):
                                xp0, xp1, xp2, xp3 = _stage_a_4(
                                    base_a0, smem_t0, xp0, xp1, xp2, xp3, pa0, pa1, pa2, pa3, tc_lo, True, False
                                )
                            for ks in cutlass.range_constexpr(4):
                                cute.copy(copy_a, tCsA1[None, None, ks], tCrA_view[None, None, 0])
                                cute.copy(copy_b, tCsB1[None, None, ks], tCrB_view[None, None, 0])
                                cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)
                            if cutlass.const_expr(not use_cp_async):
                                xp0, xp1, xp2, xp3 = _stage_a_4(
                                    base_a0, smem_t0, xp0, xp1, xp2, xp3, pa0, pa1, pa2, pa3, tc_lo, True, False
                                )
                            _dequant_nvfp4_to_sb_stage0(
                                base_b0, sb_off0, row_off_bfly, sb_off_bfly, c4_lo,
                                w0, w1, w2, w3, w4, w5, w6, w7, h_sc0, h_sc1,
                            )
                            if cutlass.const_expr(use_cp_async):
                                arch.cp_async_wait_group(0)
                            arch.sync_threads()
                            if w_hi_n:
                                _dequant_nvfp4_to_sb_stage1(
                                    base_b1, sb_off0, row_off_bfly, sb_off_bfly, c4_lo,
                                    w0, w1, w2, w3, w4, w5, w6, w7, h_sc0, h_sc1,
                                )
                            rem_kb = rem_kb - cutlass.Uint32(1)

                    if even_kb:
                        for ks in cutlass.range_constexpr(4):
                            cute.copy(copy_a, tCsA1[None, None, ks], tCrA_view[None, None, 0])
                            cute.copy(copy_b, tCsB1[None, None, ks], tCrB_view[None, None, 0])
                            cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)
                    else:
                        for ks in cutlass.range_constexpr(4):
                            cute.copy(copy_a, tCsA0[None, None, ks], tCrA_view[None, None, 0])
                            cute.copy(copy_b, tCsB0[None, None, ks], tCrB_view[None, None, 0])
                            cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)
                else:
                    # MXFP8 2-stage unrolled ping-pong (1 bar.sync / 64 K)
                    ld0_u = cutlass.select_(p_nb0, cutlass.Uint32(1), cutlass.Uint32(0))
                    ld1_u = cutlass.select_(p_nb1, cutlass.Uint32(1), cutlass.Uint32(0))
                    xp0, xp1, xp2, xp3 = _stage_a_4(
                        base_a0, smem_t0, xp0, xp1, xp2, xp3, pa0, pa1, pa2, pa3, tc_lo, True, False
                    )
                    w0, w1, w2, w3 = op.ld_g_nc_l1na_v4_pred_z(wp0, ld0_u, l2_256b=use_l2)
                    sc0_u8 = op.ld_g_ca_u8_pred_z(scp0, ld0_u)
                    wp0 = wp0 + cutlass.Uint64(64)
                    scp0 = scp0 + cutlass.Uint64(2)
                    if cutlass.const_expr(tn == 64):
                        w4, w5, w6, w7 = op.ld_g_nc_l1na_v4_pred_z(wp1, ld1_u, l2_256b=use_l2)
                        sc1_u8 = op.ld_g_ca_u8_pred_z(scp1, ld1_u)
                        wp1 = wp1 + cutlass.Uint64(64)
                        scp1 = scp1 + cutlass.Uint64(2)
                    else:
                        w4 = cutlass.Uint32(0)
                        w5 = cutlass.Uint32(0)
                        w6 = cutlass.Uint32(0)
                        w7 = cutlass.Uint32(0)
                        sc1_u8 = cutlass.Uint32(0)
                    _dequant_mxfp8_to_sb(base_b0, sb_off0, w0, w1, w2, w3, w4, w5, w6, w7, sc0_u8, sc1_u8)
                    if cutlass.const_expr(use_cp_async):
                        arch.cp_async_wait_group(0)
                    arch.sync_threads()

                    even_kb = (rem_kb & cutlass.Uint32(1)) == cutlass.Uint32(0)
                    while rem_kb > cutlass.Uint32(1):
                        if cutlass.const_expr(use_cp_async):
                            xp0, xp1, xp2, xp3 = _stage_a_4(
                                base_a1, smem_t0, xp0, xp1, xp2, xp3, pa0, pa1, pa2, pa3, tc_lo, True, False
                            )
                        w0, w1, w2, w3 = op.ld_g_nc_l1na_v4_pred_z(wp0, ld0_u, l2_256b=use_l2)
                        sc0_u8 = op.ld_g_ca_u8_pred_z(scp0, ld0_u)
                        wp0 = wp0 + cutlass.Uint64(64)
                        scp0 = scp0 + cutlass.Uint64(2)
                        if cutlass.const_expr(tn == 64):
                            w4, w5, w6, w7 = op.ld_g_nc_l1na_v4_pred_z(wp1, ld1_u, l2_256b=use_l2)
                            sc1_u8 = op.ld_g_ca_u8_pred_z(scp1, ld1_u)
                            wp1 = wp1 + cutlass.Uint64(64)
                            scp1 = scp1 + cutlass.Uint64(2)

                        for ks in cutlass.range_constexpr(4):
                            cute.copy(copy_a, tCsA0[None, None, ks], tCrA_view[None, None, 0])
                            cute.copy(copy_b, tCsB0[None, None, ks], tCrB_view[None, None, 0])
                            cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)

                        if cutlass.const_expr(not use_cp_async):
                            xp0, xp1, xp2, xp3 = _stage_a_4(
                                base_a1, smem_t0, xp0, xp1, xp2, xp3, pa0, pa1, pa2, pa3, tc_lo, True, False
                            )
                        _dequant_mxfp8_to_sb(base_b1, sb_off0, w0, w1, w2, w3, w4, w5, w6, w7, sc0_u8, sc1_u8)
                        if cutlass.const_expr(use_cp_async):
                            arch.cp_async_wait_group(0)
                        arch.sync_threads()
                        rem_kb = rem_kb - cutlass.Uint32(1)

                        if rem_kb > cutlass.Uint32(1):
                            if cutlass.const_expr(use_cp_async):
                                xp0, xp1, xp2, xp3 = _stage_a_4(
                                    base_a0, smem_t0, xp0, xp1, xp2, xp3, pa0, pa1, pa2, pa3, tc_lo, True, False
                                )
                            w0, w1, w2, w3 = op.ld_g_nc_l1na_v4_pred_z(wp0, ld0_u, l2_256b=use_l2)
                            sc0_u8 = op.ld_g_ca_u8_pred_z(scp0, ld0_u)
                            wp0 = wp0 + cutlass.Uint64(64)
                            scp0 = scp0 + cutlass.Uint64(2)
                            if cutlass.const_expr(tn == 64):
                                w4, w5, w6, w7 = op.ld_g_nc_l1na_v4_pred_z(wp1, ld1_u, l2_256b=use_l2)
                                sc1_u8 = op.ld_g_ca_u8_pred_z(scp1, ld1_u)
                                wp1 = wp1 + cutlass.Uint64(64)
                                scp1 = scp1 + cutlass.Uint64(2)

                            for ks in cutlass.range_constexpr(4):
                                cute.copy(copy_a, tCsA1[None, None, ks], tCrA_view[None, None, 0])
                                cute.copy(copy_b, tCsB1[None, None, ks], tCrB_view[None, None, 0])
                                cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)

                            if cutlass.const_expr(not use_cp_async):
                                xp0, xp1, xp2, xp3 = _stage_a_4(
                                    base_a0, smem_t0, xp0, xp1, xp2, xp3, pa0, pa1, pa2, pa3, tc_lo, True, False
                                )
                            _dequant_mxfp8_to_sb(base_b0, sb_off0, w0, w1, w2, w3, w4, w5, w6, w7, sc0_u8, sc1_u8)
                            if cutlass.const_expr(use_cp_async):
                                arch.cp_async_wait_group(0)
                            arch.sync_threads()
                            rem_kb = rem_kb - cutlass.Uint32(1)

                    if even_kb:
                        for ks in cutlass.range_constexpr(4):
                            cute.copy(copy_a, tCsA1[None, None, ks], tCrA_view[None, None, 0])
                            cute.copy(copy_b, tCsB1[None, None, ks], tCrB_view[None, None, 0])
                            cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)
                    else:
                        for ks in cutlass.range_constexpr(4):
                            cute.copy(copy_a, tCsA0[None, None, ks], tCrA_view[None, None, 0])
                            cute.copy(copy_b, tCsB0[None, None, ks], tCrB_view[None, None, 0])
                            cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)

            # In-kernel odd K % 64 == 32 tail32 (direct mode only)
            if cutlass.const_expr(not is_sk):
                if (K & cutlass.Uint32(32)) != cutlass.Uint32(0):
                    arch.sync_threads()
                    _stage_a_4(base_a0, smem_t0, xp0, xp1, xp2, xp3, pa0, pa1, pa2, pa3, tc_lo, False, True)
                    if cutlass.const_expr(is_nvfp4):
                        odd_kbn = (K & cutlass.Uint32(64)) != cutlass.Uint32(0)
                        w_adj = cutlass.select_(odd_kbn, cutlass.Uint64(32), cutlass.Uint64(0))
                        sc_adj = cutlass.select_(odd_kbn, cutlass.Uint64(4), cutlass.Uint64(0))
                        twp0 = wp0 - w_adj
                        tscp0 = scp0 - sc_adj
                        tld0 = cutlass.select_(p_nb0 & c4_0, cutlass.Uint32(1), cutlass.Uint32(0))
                        w0, w1, w2, w3 = op.ld_g_nc_l1na_v4_pred_z(twp0, tld0, l2_256b=use_l2)
                        h_sc0 = op.ld_g_ca_u16_pred_z(tscp0, tld0)
                        if cutlass.const_expr(tn == 64):
                            twp1 = wp1 - w_adj
                            tscp1 = scp1 - sc_adj
                            tld1 = cutlass.select_(p_nb1 & c4_0, cutlass.Uint32(1), cutlass.Uint32(0))
                            w4, w5, w6, w7 = op.ld_g_nc_l1na_v4_pred_z(twp1, tld1, l2_256b=use_l2)
                            h_sc1 = op.ld_g_ca_u16_pred_z(tscp1, tld1)
                        else:
                            w4 = cutlass.Uint32(0)
                            w5 = cutlass.Uint32(0)
                            w6 = cutlass.Uint32(0)
                            w7 = cutlass.Uint32(0)
                            h_sc1 = cutlass.Uint16(0)
                        if c4_0:
                            _dequant_nvfp4_to_sb_tail(base_b0, sb_off0, w0, w1, w2, w3, w4, w5, w6, w7, h_sc0, h_sc1)
                    else:
                        tld0 = cutlass.select_(p_nb0 & c4_lo, cutlass.Uint32(1), cutlass.Uint32(0))
                        w0, w1, w2, w3 = op.ld_g_nc_v4_pred_z(wp0, tld0, l2_256b=use_l2)
                        sc0_u8 = op.ld_g_ca_u8_pred_z(scp0, tld0)
                        if cutlass.const_expr(tn == 64):
                            tld1 = cutlass.select_(p_nb1 & c4_lo, cutlass.Uint32(1), cutlass.Uint32(0))
                            w4, w5, w6, w7 = op.ld_g_nc_v4_pred_z(wp1, tld1, l2_256b=use_l2)
                            sc1_u8 = op.ld_g_ca_u8_pred_z(scp1, tld1)
                        else:
                            w4 = cutlass.Uint32(0)
                            w5 = cutlass.Uint32(0)
                            w6 = cutlass.Uint32(0)
                            w7 = cutlass.Uint32(0)
                            sc1_u8 = cutlass.Uint32(0)
                        _dequant_mxfp8_to_sb(base_b0, sb_off0, w0, w1, w2, w3, w4, w5, w6, w7, sc0_u8, sc1_u8)
                    if cutlass.const_expr(use_cp_async):
                        arch.cp_async_wait_group(0)
                    arch.sync_threads()
                    for ks in cutlass.range_constexpr(2):
                        cute.copy(copy_a, tCsA0[None, None, ks], tCrA_view[None, None, 0])
                        cute.copy(copy_b, tCsB0[None, None, ks], tCrB_view[None, None, 0])
                        cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)

            # Epilogue (vectorized 2-elem stores when N even & aligned, scalar fallback otherwise)
            if cutlass.const_expr(is_sk):
                ks_u = cutlass.Uint32(bz_i)
                y_base = y_ptr + ((cutlass.Uint64(M) * cutlass.Uint64(N) * cutlass.Uint64(ks_u)) << cutlass.Uint64(2))
                vec_ok = ((N & cutlass.Uint32(1)) == cutlass.Uint32(0)) & ((y_base & cutlass.Uint64(7)) == cutlass.Uint64(0))
                f_s2 = cutlass.Float32(1.0)
                epi_base = y_base
            else:
                y_base = y_ptr
                f_s2 = s2_val
                if cutlass.const_expr(is_nvfp4):
                    if s2_ptr != cutlass.Uint64(0):
                        f_s2 = op.ld_g_f32(s2_ptr, nc=True)
                epi_base = cutlass.select_(epi_ptr != cutlass.Uint64(0), epi_ptr, y_base)
                vec_ok = ((N & cutlass.Uint32(1)) == cutlass.Uint32(0)) & (
                    (y_base & cutlass.Uint64(align_mask)) == cutlass.Uint64(0)
                )
                if cutlass.const_expr(epi == "res_add"):
                    vec_ok = vec_ok & ((epi_base & cutlass.Uint64(align_mask)) == cutlass.Uint64(0))

            if cutlass.const_expr((not is_sk) and is_nvfp4):
                for ni in cutlass.range_constexpr(n_rep):
                    for mi in cutlass.range_constexpr(m_rep):
                        for ri in cutlass.range_constexpr(2):
                            acc[((0, ri), mi, ni)] = op.mul_f32(acc[((0, ri), mi, ni)], f_s2)
                            acc[((1, ri), mi, ni)] = op.mul_f32(acc[((1, ri), mi, ni)], f_s2)

            elem_stride = cutlass.Uint64(1 << out_shift)
            if vec_ok:
                for ni in cutlass.range_constexpr(n_rep):
                    coord_n = tCcC[((0, 0), 0, ni)]
                    ng_c0 = n0 + cutlass.Uint32(coord_n[1])
                    ng_c1 = ng_c0 + cutlass.Uint32(1)
                    p_n0 = ng_c0 < N
                    p_n1 = ng_c1 < N

                    f_b0 = cutlass.Float32(0.0)
                    f_b1 = cutlass.Float32(0.0)
                    if cutlass.const_expr((not is_sk) and (b_dt != "none")):
                        b_sh = cutlass.const_expr(2 if b_dt == "float32" else 1)
                        if p_n0:
                            f_b0 = op.load_elem_f32(bias_ptr + (cutlass.Uint64(ng_c0) << cutlass.Uint64(b_sh)), dt=b_dt, nc=True)
                        if p_n1:
                            f_b1 = op.load_elem_f32(bias_ptr + (cutlass.Uint64(ng_c1) << cutlass.Uint64(b_sh)), dt=b_dt, nc=True)

                    f_e0 = cutlass.Float32(0.0)
                    f_e1 = cutlass.Float32(0.0)
                    if cutlass.const_expr((not is_sk) and (epi == "row_mul")):
                        if p_n0:
                            f_e0 = op.load_elem_f32(epi_ptr + (cutlass.Uint64(ng_c0) << cutlass.Uint64(x_shift)), dt=x_dt, nc=True)
                        if p_n1:
                            f_e1 = op.load_elem_f32(epi_ptr + (cutlass.Uint64(ng_c1) << cutlass.Uint64(x_shift)), dt=x_dt, nc=True)

                    for mi in cutlass.range_constexpr(m_rep):
                        for ri in cutlass.range_constexpr(2):
                            coord = tCcC[((0, ri), mi, ni)]
                            mg = m0 + cutlass.Uint32(coord[0])
                            p_m = mg < M
                            v0 = acc[((0, ri), mi, ni)]
                            v1 = acc[((1, ri), mi, ni)]
                            if cutlass.const_expr(not is_sk):
                                if cutlass.const_expr(b_dt != "none"):
                                    v0 = op.add_f32(v0, f_b0)
                                    v1 = op.add_f32(v1, f_b1)
                                if cutlass.const_expr(epi == "relu2"):
                                    v0 = op.max_f32(v0, cutlass.Float32(0.0))
                                    v0 = op.mul_f32(v0, v0)
                                    v1 = op.max_f32(v1, cutlass.Float32(0.0))
                                    v1 = op.mul_f32(v1, v1)
                                elif cutlass.const_expr(epi == "row_mul"):
                                    v0 = op.mul_f32(v0, f_e0)
                                    v1 = op.mul_f32(v1, f_e1)

                            off_b = (cutlass.Uint64(mg) * cutlass.Uint64(N) + cutlass.Uint64(ng_c0)) << cutlass.Uint64(out_shift)
                            dst_p = y_base + off_b
                            st0_u = cutlass.select_(p_m & p_n0, cutlass.Uint32(1), cutlass.Uint32(0))
                            if cutlass.const_expr(is_sk):
                                op.st_g_v2_f32_pred(dst_p, v0, v1, st0_u)
                            else:
                                if cutlass.const_expr(epi == "res_add"):
                                    r0, r1 = op.load_pair_f32_pred_z(epi_base + off_b, st0_u, dt=x_dt)
                                    v0 = op.add_f32(v0, r0)
                                    v1 = op.add_f32(v1, r1)
                                op.store_pair_f32_pred(dst_p, v0, v1, st0_u, dt=x_dt)
            else:
                for ni in cutlass.range_constexpr(n_rep):
                    coord_n = tCcC[((0, 0), 0, ni)]
                    ng_c0 = n0 + cutlass.Uint32(coord_n[1])
                    ng_c1 = ng_c0 + cutlass.Uint32(1)
                    p_n0 = ng_c0 < N
                    p_n1 = ng_c1 < N

                    f_b0 = cutlass.Float32(0.0)
                    f_b1 = cutlass.Float32(0.0)
                    if cutlass.const_expr((not is_sk) and (b_dt != "none")):
                        b_sh = cutlass.const_expr(2 if b_dt == "float32" else 1)
                        if p_n0:
                            f_b0 = op.load_elem_f32(bias_ptr + (cutlass.Uint64(ng_c0) << cutlass.Uint64(b_sh)), dt=b_dt, nc=True)
                        if p_n1:
                            f_b1 = op.load_elem_f32(bias_ptr + (cutlass.Uint64(ng_c1) << cutlass.Uint64(b_sh)), dt=b_dt, nc=True)

                    f_e0 = cutlass.Float32(0.0)
                    f_e1 = cutlass.Float32(0.0)
                    if cutlass.const_expr((not is_sk) and (epi == "row_mul")):
                        if p_n0:
                            f_e0 = op.load_elem_f32(epi_ptr + (cutlass.Uint64(ng_c0) << cutlass.Uint64(x_shift)), dt=x_dt, nc=True)
                        if p_n1:
                            f_e1 = op.load_elem_f32(epi_ptr + (cutlass.Uint64(ng_c1) << cutlass.Uint64(x_shift)), dt=x_dt, nc=True)

                    for mi in cutlass.range_constexpr(m_rep):
                        for ri in cutlass.range_constexpr(2):
                            coord = tCcC[((0, ri), mi, ni)]
                            mg = m0 + cutlass.Uint32(coord[0])
                            p_m = mg < M
                            v0 = acc[((0, ri), mi, ni)]
                            v1 = acc[((1, ri), mi, ni)]
                            if cutlass.const_expr(not is_sk):
                                if cutlass.const_expr(b_dt != "none"):
                                    v0 = op.add_f32(v0, f_b0)
                                    v1 = op.add_f32(v1, f_b1)
                                if cutlass.const_expr(epi == "relu2"):
                                    v0 = op.max_f32(v0, cutlass.Float32(0.0))
                                    v0 = op.mul_f32(v0, v0)
                                    v1 = op.max_f32(v1, cutlass.Float32(0.0))
                                    v1 = op.mul_f32(v1, v1)
                                elif cutlass.const_expr(epi == "row_mul"):
                                    v0 = op.mul_f32(v0, f_e0)
                                    v1 = op.mul_f32(v1, f_e1)

                            off_b = (cutlass.Uint64(mg) * cutlass.Uint64(N) + cutlass.Uint64(ng_c0)) << cutlass.Uint64(out_shift)
                            dst_p = y_base + off_b
                            st0_u = cutlass.select_(p_m & p_n0, cutlass.Uint32(1), cutlass.Uint32(0))
                            st1_u = cutlass.select_(p_m & p_n1, cutlass.Uint32(1), cutlass.Uint32(0))
                            if cutlass.const_expr(is_sk):
                                op.st_g_f32_pred(dst_p, v0, st0_u)
                                op.st_g_f32_pred(dst_p + cutlass.Uint64(4), v1, st1_u)
                            else:
                                if cutlass.const_expr(epi == "res_add"):
                                    r0 = op.load_elem_f32_pred_z(epi_base + off_b, st0_u, dt=x_dt, nc=False)
                                    v0 = op.add_f32(v0, r0)
                                    r1 = op.load_elem_f32_pred_z(epi_base + off_b + elem_stride, st1_u, dt=x_dt, nc=False)
                                    v1 = op.add_f32(v1, r1)
                                op.store_elem_f32_pred(dst_p, v0, st0_u, dt=x_dt)
                                op.store_elem_f32_pred(dst_p + elem_stride, v1, st1_u, dt=x_dt)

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
        sk: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        grid_z: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _quant_gemm_kernel(x_ptr, w_ptr, sc_ptr, s2_ptr, s2_val, y_ptr, bias_ptr, epi_ptr, M, N, K, sk).launch(
            grid=(grid_x, grid_y, grid_z),
            block=(128, 1, 1),
            min_blocks_per_mp=min_blocks_cfg,
            preferred_smem_carveout=100,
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
        cutlass.Uint32(tm),
        cutlass.Uint32(256),
        cutlass.Uint32(256),
        cutlass.Uint32(2 if is_sk else 1),
        cutlass.Int32(4),
        cutlass.Int32(1),
        cutlass.Int32(2 if is_sk else 1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


# ---------------------------------------------------------------------------
# Deterministic Ascending Split-K Reduction + Fused Epilogue
# ---------------------------------------------------------------------------


def make_quant_splitk_reduce_kernel(
    *,
    kind: str = "nvfp4_modelopt",
    x_dtype: str = "bfloat16",
    bias_dtype: str = "none",
    epilogue: str = "none",
    pdl: bool = True,
):
    """Build CuTe DSL deterministic ascending Split-K reduction + fused epilogue factory."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    op = _ops()
    ao = op.ao

    is_nvfp4 = str(kind) == "nvfp4_modelopt"
    x_dt = str(x_dtype)
    b_dt = str(bias_dtype)
    epi = str(epilogue)
    use_pdl = bool(pdl)
    x_shift = 2 if x_dt == "float32" else 1
    align_mask = (2 << x_shift) - 1
    need_col = (b_dt != "none") or (epi == "row_mul")
    elem_bytes = 1 << x_shift

    @cute.kernel
    def _splitk_reduce_kernel(
        partials_ptr: cutlass.Uint64,
        s2_ptr: cutlass.Uint64,
        s2_val: cutlass.Float32,
        out_ptr: cutlass.Uint64,
        bias_ptr: cutlass.Uint64,
        epi_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        N: cutlass.Uint32,
        sk: cutlass.Uint32,
    ):
        tid_i, _, _ = arch.thread_idx()
        bx_i, _, _ = arch.block_idx()
        idx_u = (cutlass.Uint32(bx_i) << cutlass.Uint32(7)) + cutlass.Uint32(tid_i)
        idx = cutlass.Uint64(idx_u)
        mn = cutlass.Uint64(M) * cutlass.Uint64(N)
        stride_b = mn << cutlass.Uint64(2)
        even_n = (N & cutlass.Uint32(1)) == cutlass.Uint32(0)
        npairs = N >> cutlass.Uint32(1)
        tot_even = cutlass.Uint64(M) * cutlass.Uint64(npairs)
        elem_even = idx << cutlass.Uint64(1)
        src_even = partials_ptr + (elem_even << cutlass.Uint64(2))
        sb2 = stride_b << cutlass.Uint64(1)
        sb3 = sb2 + stride_b
        sb4 = stride_b << cutlass.Uint64(2)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if even_n:
            # Vectorized 2-elements/thread path (even N)
            if idx < tot_even:
                elem = elem_even
                src = src_even
                fa0 = cutlass.Float32(0.0)
                fa1 = cutlass.Float32(0.0)
                if (partials_ptr & cutlass.Uint64(7)) == cutlass.Uint64(0):
                    # 4x-pipelined LDG.64 preserving exact deterministic ascending FP32 summation order
                    for _ks4 in cutlass.range(cutlass.Int32(sk >> cutlass.Uint32(2)), unroll=1):
                        a0, a1 = op.ld_g_v2_f32(src)
                        b0, b1 = op.ld_g_v2_f32(src + stride_b)
                        c0, c1 = op.ld_g_v2_f32(src + sb2)
                        d0, d1 = op.ld_g_v2_f32(src + sb3)
                        fa0 = op.add_f32(op.add_f32(op.add_f32(op.add_f32(fa0, a0), b0), c0), d0)
                        fa1 = op.add_f32(op.add_f32(op.add_f32(op.add_f32(fa1, a1), b1), c1), d1)
                        src = src + sb4
                    for _ks1 in cutlass.range(cutlass.Int32(sk & cutlass.Uint32(3)), unroll=1):
                        v0, v1 = op.ld_g_v2_f32(src)
                        fa0 = op.add_f32(fa0, v0)
                        fa1 = op.add_f32(fa1, v1)
                        src = src + stride_b
                else:
                    for _ks in cutlass.range(cutlass.Int32(sk), unroll=1):
                        v0 = op.ld_g_f32(src)
                        v1 = op.ld_g_f32(src + cutlass.Uint64(4))
                        fa0 = op.add_f32(fa0, v0)
                        fa1 = op.add_f32(fa1, v1)
                        src = src + stride_b

                if cutlass.const_expr(is_nvfp4):
                    f_s2 = arch.inline_ptx(
                        "{ .reg .pred p; setp.ne.u64 p, {$r0}, 0; mov.f32 {$w0}, {$r1}; @p ld.global.nc.f32 {$w0}, [{$r0}]; }",
                        write_only_types=[cutlass.Float32],
                        read_only_args=[s2_ptr, s2_val],
                    )
                    fa0 = op.mul_f32(fa0, f_s2)
                    fa1 = op.mul_f32(fa1, f_s2)

                if cutlass.const_expr(need_col):
                    c0 = (idx_u % npairs) << cutlass.Uint32(1)
                    c1 = c0 + cutlass.Uint32(1)
                else:
                    c0 = cutlass.Uint32(0)
                    c1 = cutlass.Uint32(0)

                if cutlass.const_expr(b_dt != "none"):
                    b_sh = cutlass.const_expr(2 if b_dt == "float32" else 1)
                    b0 = op.load_elem_f32(bias_ptr + (cutlass.Uint64(c0) << cutlass.Uint64(b_sh)), dt=b_dt, nc=True)
                    b1 = op.load_elem_f32(bias_ptr + (cutlass.Uint64(c1) << cutlass.Uint64(b_sh)), dt=b_dt, nc=True)
                    fa0 = op.add_f32(fa0, b0)
                    fa1 = op.add_f32(fa1, b1)

                if cutlass.const_expr(epi == "relu2"):
                    fa0 = op.max_f32(fa0, cutlass.Float32(0.0))
                    fa0 = op.mul_f32(fa0, fa0)
                    fa1 = op.max_f32(fa1, cutlass.Float32(0.0))
                    fa1 = op.mul_f32(fa1, fa1)
                elif cutlass.const_expr(epi == "row_mul"):
                    e0 = op.load_elem_f32(epi_ptr + (cutlass.Uint64(c0) << cutlass.Uint64(x_shift)), dt=x_dt, nc=True)
                    e1 = op.load_elem_f32(epi_ptr + (cutlass.Uint64(c1) << cutlass.Uint64(x_shift)), dt=x_dt, nc=True)
                    fa0 = op.mul_f32(fa0, e0)
                    fa1 = op.mul_f32(fa1, e1)

                off_b = elem << cutlass.Uint64(x_shift)
                dst = out_ptr + off_b
                epi_base = cutlass.select_(epi_ptr != cutlass.Uint64(0), epi_ptr, out_ptr)
                vec_ok = (out_ptr & cutlass.Uint64(align_mask)) == cutlass.Uint64(0)
                if cutlass.const_expr(epi == "res_add"):
                    vec_ok = vec_ok & ((epi_base & cutlass.Uint64(align_mask)) == cutlass.Uint64(0))
                if vec_ok:
                    if cutlass.const_expr(epi == "res_add"):
                        r0, r1 = op.load_pair_f32(epi_base + off_b, dt=x_dt)
                        fa0 = op.add_f32(fa0, r0)
                        fa1 = op.add_f32(fa1, r1)
                    op.store_pair_f32(dst, fa0, fa1, dt=x_dt)
                else:
                    if cutlass.const_expr(epi == "res_add"):
                        r0 = op.load_elem_f32(epi_base + off_b, dt=x_dt, nc=False)
                        r1 = op.load_elem_f32(epi_base + off_b + cutlass.Uint64(elem_bytes), dt=x_dt, nc=False)
                        fa0 = op.add_f32(fa0, r0)
                        fa1 = op.add_f32(fa1, r1)
                    op.store_elem_f32(dst, fa0, dt=x_dt)
                    op.store_elem_f32(dst + cutlass.Uint64(elem_bytes), fa1, dt=x_dt)
        else:
            # Scalar 1-element/thread path (odd N)
            if idx < mn:
                src = partials_ptr + (idx << cutlass.Uint64(2))
                fa0 = cutlass.Float32(0.0)
                for _ks in cutlass.range(cutlass.Int32(sk), unroll=1):
                    fa0 = op.add_f32(fa0, op.ld_g_f32(src))
                    src = src + stride_b

                if cutlass.const_expr(is_nvfp4):
                    f_s2 = arch.inline_ptx(
                        "{ .reg .pred p; setp.ne.u64 p, {$r0}, 0; mov.f32 {$w0}, {$r1}; @p ld.global.nc.f32 {$w0}, [{$r0}]; }",
                        write_only_types=[cutlass.Float32],
                        read_only_args=[s2_ptr, s2_val],
                    )
                    fa0 = op.mul_f32(fa0, f_s2)

                c0 = (idx_u % N) if cutlass.const_expr(need_col) else cutlass.Uint32(0)
                if cutlass.const_expr(b_dt != "none"):
                    b_sh = cutlass.const_expr(2 if b_dt == "float32" else 1)
                    b0 = op.load_elem_f32(bias_ptr + (cutlass.Uint64(c0) << cutlass.Uint64(b_sh)), dt=b_dt, nc=True)
                    fa0 = op.add_f32(fa0, b0)

                if cutlass.const_expr(epi == "relu2"):
                    fa0 = op.max_f32(fa0, cutlass.Float32(0.0))
                    fa0 = op.mul_f32(fa0, fa0)
                elif cutlass.const_expr(epi == "row_mul"):
                    e0 = op.load_elem_f32(epi_ptr + (cutlass.Uint64(c0) << cutlass.Uint64(x_shift)), dt=x_dt, nc=True)
                    fa0 = op.mul_f32(fa0, e0)
                elif cutlass.const_expr(epi == "res_add"):
                    epi_base = cutlass.select_(epi_ptr != cutlass.Uint64(0), epi_ptr, out_ptr)
                    r0 = op.load_elem_f32(epi_base + (idx << cutlass.Uint64(x_shift)), dt=x_dt, nc=False)
                    fa0 = op.add_f32(fa0, r0)

                op.store_elem_f32(out_ptr + (idx << cutlass.Uint64(x_shift)), fa0, dt=x_dt)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        partials_ptr: cutlass.Uint64,
        s2_ptr: cutlass.Uint64,
        s2_val: cutlass.Float32,
        out_ptr: cutlass.Uint64,
        bias_ptr: cutlass.Uint64,
        epi_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        N: cutlass.Uint32,
        sk: cutlass.Uint32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _splitk_reduce_kernel(partials_ptr, s2_ptr, s2_val, out_ptr, bias_ptr, epi_ptr, M, N, sk).launch(
            grid=(grid_x, 1, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Float32(1.0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(16),
        cutlass.Uint32(256),
        cutlass.Uint32(4),
        cutlass.Int32(8),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


# ---------------------------------------------------------------------------
# Descriptor-Driven Mixed-Format Multi-Linear Tensor-Core GEMM (BF16+MXFP8+NVFP4)
# ---------------------------------------------------------------------------


def make_multi_linear_gemm_kernel(
    tile_m: int,
    *,
    tile_n: int = 64,
    split_k: bool = False,
    pdl: bool = True,
    l2_256b: bool = False,
):
    """Build CuTe DSL descriptor-driven mixed-format multi-linear TC GEMM factory (``BK=64, BN in {32, 64}``).

    Supports heterogeneous segment descriptors with ``fmt_id=0`` (BF16), ``fmt_id=1`` (MXFP8),
    and ``fmt_id=2`` (NVFP4) in a single launch. ``grid_x = total_ctas``,
    ``grid_y = ceil(M / tile_m)`` (so ``grid_y == 1`` for ``M <= tile_m`` reads weights once),
    and ``grid_z = split_k`` when ``split_k=True``.
    """
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch
    from cutlass.cute.nvgpu import warp
    from cutlass.cutlass_dsl import dsl_user_op

    tm = int(tile_m)
    tn = int(tile_n)
    if isinstance(tile_m, bool) or tm not in (16, 32, 64):
        raise ValueError(f"make_multi_linear_gemm_kernel: tile_m must be in (16, 32, 64), got {tile_m!r}")
    if isinstance(tile_n, bool) or tn not in (32, 64):
        raise ValueError(f"make_multi_linear_gemm_kernel: tile_n must be in (32, 64), got {tile_n!r}")
    if tn == 32 and tm not in (16, 32):
        raise ValueError(f"make_multi_linear_gemm_kernel: tile_n=32 requires tile_m in (16, 32), got tile_m={tm}")

    op = _ops()
    ao = op.ao

    @dsl_user_op
    def _ml_nvfp4_u32_to_raw_bf16x2x4_fast(w_u32, *, loc=None, ip=None):
        """Bit-exact 19-insn E2M1x8 -> 4x raw BF16x2."""
        return arch.inline_ptx(
            "{ .reg .b32 s0, m0, r04, r15, r26, r37; "
            "shl.b32 s0, {$r0}, 12; shl.b32 m0, {$r0}, 6; and.b32 s0, s0, 0x80008000; lop3.b32 r04, s0, m0, 0x01C001C0, 0xF8; "
            "shl.b32 s0, {$r0}, 8; shl.b32 m0, {$r0}, 2; and.b32 s0, s0, 0x80008000; lop3.b32 r15, s0, m0, 0x01C001C0, 0xF8; "
            "shl.b32 s0, {$r0}, 4; shr.u32 m0, {$r0}, 2; and.b32 s0, s0, 0x80008000; lop3.b32 r26, s0, m0, 0x01C001C0, 0xF8; "
            "and.b32 s0, {$r0}, 0x80008000; shr.u32 m0, {$r0}, 6; lop3.b32 r37, s0, m0, 0x01C001C0, 0xF8; "
            "prmt.b32 {$w0}, r04, r15, 0x5410; "
            "prmt.b32 {$w1}, r26, r37, 0x5410; "
            "prmt.b32 {$w2}, r04, r15, 0x7632; "
            "prmt.b32 {$w3}, r26, r37, 0x7632; }",
            write_only_types=[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint32(w_u32)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _ml_dequant_nvfp4_u32_fast(w_u32, sc_bf16x2, *, loc=None, ip=None):
        cscale = cutlass.Uint32(0x7E807E80)
        r0, r1, r2, r3 = _ml_nvfp4_u32_to_raw_bf16x2x4_fast(w_u32, loc=loc, ip=ip)
        b0 = ao.mul_bf16x2(ao.mul_bf16x2(r0, cscale, loc=loc, ip=ip), sc_bf16x2, loc=loc, ip=ip)
        b1 = ao.mul_bf16x2(ao.mul_bf16x2(r1, cscale, loc=loc, ip=ip), sc_bf16x2, loc=loc, ip=ip)
        b2 = ao.mul_bf16x2(ao.mul_bf16x2(r2, cscale, loc=loc, ip=ip), sc_bf16x2, loc=loc, ip=ip)
        b3 = ao.mul_bf16x2(ao.mul_bf16x2(r3, cscale, loc=loc, ip=ip), sc_bf16x2, loc=loc, ip=ip)
        return b0, b1, b2, b3

    is_sk = bool(split_k)
    use_pdl = bool(pdl)
    use_l2 = bool(l2_256b)

    m_rep = 2 if tm == 64 else 1
    n_rep = (1 if tn == 32 else 2) if tm == 16 else (2 if tn == 32 else 4)
    m_shift = 4 if tm == 16 else (5 if tm == 32 else 6)
    n_shift = 5 if tn == 32 else 6
    n_a_rows = 1 if tm == 16 else (2 if tm == 32 else 4)
    n_b_rows_bf16 = 2 if tn == 32 else 4
    atoms = (1, 4, 1) if tm == 16 else (2, 2, 1)
    perm = (16, tn, 16) if tm == 16 else (32, 32, 16)
    b_ldm_num = 2 if (tm == 16 and tn == 32) else 4
    min_blocks_cfg = (8 if tm == 16 else 6) if tn == 32 else (4 if tm in (16, 32) else 3)

    @cute.jit
    def _ml_stage_a_4(
        s_base: cutlass.Uint32,
        smem_t0: cutlass.Uint32,
        xp0: cutlass.Uint64,
        xp1: cutlass.Uint64,
        xp2: cutlass.Uint64,
        xp3: cutlass.Uint64,
        pa0: cutlass.Boolean,
        pa1: cutlass.Boolean,
        pa2: cutlass.Boolean,
        pa3: cutlass.Boolean,
        tc_lo: cutlass.Boolean,
        advance: cutlass.Constexpr[bool],
        tail32: cutlass.Constexpr[bool],
        commit: cutlass.Constexpr[bool],
    ):
        da = s_base + smem_t0
        for idx in cutlass.range_constexpr(n_a_rows):
            r_off = cutlass.Uint32(idx * 16 * 128)
            xp_cur = xp0 if idx == 0 else (xp1 if idx == 1 else (xp2 if idx == 2 else xp3))
            pa_cur = pa0 if idx == 0 else (pa1 if idx == 1 else (pa2 if idx == 2 else pa3))
            if cutlass.const_expr(tail32):
                g_src = cutlass.select_(tc_lo, xp_cur, xp_cur - cutlass.Uint64(64))
                inb = pa_cur & tc_lo
                sz = cutlass.select_(inb, cutlass.Int32(16), cutlass.Int32(0))
                ao.cp_async_cg_zfill(da + r_off, g_src, sz)
            else:
                sz = cutlass.select_(pa_cur, cutlass.Int32(16), cutlass.Int32(0))
                ao.cp_async_cg_zfill(da + r_off, xp_cur, sz)
        if cutlass.const_expr(commit):
            arch.cp_async_commit_group()
        if cutlass.const_expr(advance):
            step = cutlass.Uint64(128)
            xp0 = xp0 + step
            if cutlass.const_expr(n_a_rows > 1):
                xp1 = xp1 + step
            if cutlass.const_expr(n_a_rows > 2):
                xp2 = xp2 + step
                xp3 = xp3 + step
        return xp0, xp1, xp2, xp3

    @cute.jit
    def _ml_stage_b_bf16_4(
        sb_base: cutlass.Uint32,
        smem_t0: cutlass.Uint32,
        wb0: cutlass.Uint64,
        wb1: cutlass.Uint64,
        wb2: cutlass.Uint64,
        wb3: cutlass.Uint64,
        pb0: cutlass.Boolean,
        pb1: cutlass.Boolean,
        pb2: cutlass.Boolean,
        pb3: cutlass.Boolean,
        tc_lo: cutlass.Boolean,
        advance: cutlass.Constexpr[bool],
        tail32: cutlass.Constexpr[bool],
    ):
        db = sb_base + smem_t0
        for idx in cutlass.range_constexpr(n_b_rows_bf16):
            r_off = cutlass.Uint32(idx * 16 * 128)
            wb_cur = wb0 if idx == 0 else (wb1 if idx == 1 else (wb2 if idx == 2 else wb3))
            pb_cur = pb0 if idx == 0 else (pb1 if idx == 1 else (pb2 if idx == 2 else pb3))
            if cutlass.const_expr(tail32):
                g_src = cutlass.select_(tc_lo, wb_cur, wb_cur - cutlass.Uint64(64))
                inb = pb_cur & tc_lo
                sz = cutlass.select_(inb, cutlass.Int32(16), cutlass.Int32(0))
                ao.cp_async_cg_zfill(db + r_off, g_src, sz)
            else:
                sz = cutlass.select_(pb_cur, cutlass.Int32(16), cutlass.Int32(0))
                ao.cp_async_cg_zfill(db + r_off, wb_cur, sz)
        arch.cp_async_commit_group()
        if cutlass.const_expr(advance):
            step = cutlass.Uint64(128)
            wb0 = wb0 + step
            wb1 = wb1 + step
            if cutlass.const_expr(n_b_rows_bf16 > 2):
                wb2 = wb2 + step
                wb3 = wb3 + step
        return wb0, wb1, wb2, wb3

    @cute.jit
    def _ml_dequant_nvfp4_to_sb_half(
        sb_base: cutlass.Uint32,
        sb_off0: cutlass.Uint32,
        row_off: cutlass.Uint32,
        dw0: cutlass.Uint32,
        dw1: cutlass.Uint32,
        dw2: cutlass.Uint32,
        dw3: cutlass.Uint32,
        dsc: cutlass.Uint16,
    ):
        sc0, sc1 = op.e4m3x2_u16_to_bf16x2_pair(dsc)
        for ci in cutlass.range_constexpr(4):
            wreg = dw0 if ci == 0 else (dw1 if ci == 1 else (dw2 if ci == 2 else dw3))
            sc_vec = sc0 if ci < 2 else sc1
            a0, a1, a2, a3 = _ml_dequant_nvfp4_u32_fast(wreg, sc_vec)
            s_off = sb_off0 if ci == 0 else (sb_off0 ^ cutlass.Uint32(ci * 16))
            op.st_s_v4_b32(sb_base + s_off + row_off, a0, a1, a2, a3)

    @cute.jit
    def _ml_dequant_nvfp4_to_sb_stage0(
        sb_base: cutlass.Uint32,
        sb_off0: cutlass.Uint32,
        row_off_bfly: cutlass.Uint32,
        sb_off_bfly: cutlass.Uint32,
        c4_lo: cutlass.Boolean,
        w0: cutlass.Uint32,
        w1: cutlass.Uint32,
        w2: cutlass.Uint32,
        w3: cutlass.Uint32,
        w4: cutlass.Uint32,
        w5: cutlass.Uint32,
        w6: cutlass.Uint32,
        w7: cutlass.Uint32,
        h_sc0: cutlass.Uint16,
        h_sc1: cutlass.Uint16,
    ):
        if cutlass.const_expr(tn == 64):
            p4 = ao.shfl_bfly_mask(w4, cutlass.Int32(2))
            p5 = ao.shfl_bfly_mask(w5, cutlass.Int32(2))
            p6 = ao.shfl_bfly_mask(w6, cutlass.Int32(2))
            p7 = ao.shfl_bfly_mask(w7, cutlass.Int32(2))
            psc1_u32 = ao.shfl_bfly_mask(cutlass.Uint32(h_sc1), cutlass.Int32(2))
            dw0 = cutlass.select_(c4_lo, w0, p4)
            dw1 = cutlass.select_(c4_lo, w1, p5)
            dw2 = cutlass.select_(c4_lo, w2, p6)
            dw3 = cutlass.select_(c4_lo, w3, p7)
            dsc = cutlass.Uint16(cutlass.select_(c4_lo, cutlass.Uint32(h_sc0), psc1_u32))
            _ml_dequant_nvfp4_to_sb_half(sb_base, sb_off0, row_off_bfly, dw0, dw1, dw2, dw3, dsc)
        else:
            p2 = ao.shfl_bfly_mask(w2, cutlass.Int32(2))
            p3 = ao.shfl_bfly_mask(w3, cutlass.Int32(2))
            psc0_u32 = ao.shfl_bfly_mask(cutlass.Uint32(h_sc0), cutlass.Int32(2))
            dw0 = cutlass.select_(c4_lo, w0, p2)
            dw1 = cutlass.select_(c4_lo, w1, p3)
            dsc = cutlass.Uint16(cutlass.select_(c4_lo, cutlass.Uint32(h_sc0), psc0_u32))
            sc0, sc1 = op.e4m3x2_u16_to_bf16x2_pair(dsc)
            sc_vec = cutlass.select_(c4_lo, sc0, sc1)
            a0, a1, a2, a3 = _ml_dequant_nvfp4_u32_fast(dw0, sc_vec)
            op.st_s_v4_b32(sb_base + sb_off_bfly, a0, a1, a2, a3)
            a0, a1, a2, a3 = _ml_dequant_nvfp4_u32_fast(dw1, sc_vec)
            op.st_s_v4_b32(sb_base + (sb_off_bfly ^ cutlass.Uint32(16)), a0, a1, a2, a3)

    @cute.jit
    def _ml_dequant_nvfp4_to_sb_stage1(
        sb_base: cutlass.Uint32,
        sb_off0: cutlass.Uint32,
        row_off_bfly: cutlass.Uint32,
        sb_off_bfly: cutlass.Uint32,
        c4_lo: cutlass.Boolean,
        w0: cutlass.Uint32,
        w1: cutlass.Uint32,
        w2: cutlass.Uint32,
        w3: cutlass.Uint32,
        w4: cutlass.Uint32,
        w5: cutlass.Uint32,
        w6: cutlass.Uint32,
        w7: cutlass.Uint32,
        h_sc0: cutlass.Uint16,
        h_sc1: cutlass.Uint16,
    ):
        if cutlass.const_expr(tn == 64):
            p0 = ao.shfl_bfly_mask(w0, cutlass.Int32(2))
            p1 = ao.shfl_bfly_mask(w1, cutlass.Int32(2))
            p2 = ao.shfl_bfly_mask(w2, cutlass.Int32(2))
            p3 = ao.shfl_bfly_mask(w3, cutlass.Int32(2))
            psc0_u32 = ao.shfl_bfly_mask(cutlass.Uint32(h_sc0), cutlass.Int32(2))
            dw0 = cutlass.select_(c4_lo, p0, w4)
            dw1 = cutlass.select_(c4_lo, p1, w5)
            dw2 = cutlass.select_(c4_lo, p2, w6)
            dw3 = cutlass.select_(c4_lo, p3, w7)
            dsc = cutlass.Uint16(cutlass.select_(c4_lo, psc0_u32, cutlass.Uint32(h_sc1)))
            _ml_dequant_nvfp4_to_sb_half(sb_base, sb_off0, row_off_bfly, dw0, dw1, dw2, dw3, dsc)
        else:
            p0 = ao.shfl_bfly_mask(w0, cutlass.Int32(2))
            p1 = ao.shfl_bfly_mask(w1, cutlass.Int32(2))
            psc0_u32 = ao.shfl_bfly_mask(cutlass.Uint32(h_sc0), cutlass.Int32(2))
            dw0 = cutlass.select_(c4_lo, p0, w2)
            dw1 = cutlass.select_(c4_lo, p1, w3)
            dsc = cutlass.Uint16(cutlass.select_(c4_lo, psc0_u32, cutlass.Uint32(h_sc0)))
            sc0, sc1 = op.e4m3x2_u16_to_bf16x2_pair(dsc)
            sc_vec = cutlass.select_(c4_lo, sc0, sc1)
            a0, a1, a2, a3 = _ml_dequant_nvfp4_u32_fast(dw0, sc_vec)
            op.st_s_v4_b32(sb_base + sb_off_bfly, a0, a1, a2, a3)
            a0, a1, a2, a3 = _ml_dequant_nvfp4_u32_fast(dw1, sc_vec)
            op.st_s_v4_b32(sb_base + (sb_off_bfly ^ cutlass.Uint32(16)), a0, a1, a2, a3)

    @cute.jit
    def _ml_dequant_nvfp4_to_sb_tail(
        sb_base: cutlass.Uint32,
        sb_off0: cutlass.Uint32,
        w0: cutlass.Uint32,
        w1: cutlass.Uint32,
        w2: cutlass.Uint32,
        w3: cutlass.Uint32,
        w4: cutlass.Uint32,
        w5: cutlass.Uint32,
        w6: cutlass.Uint32,
        w7: cutlass.Uint32,
        h_sc0: cutlass.Uint16,
        h_sc1: cutlass.Uint16,
    ):
        _ml_dequant_nvfp4_to_sb_half(sb_base, sb_off0, cutlass.Uint32(0), w0, w1, w2, w3, h_sc0)
        if cutlass.const_expr(tn == 64):
            _ml_dequant_nvfp4_to_sb_half(sb_base, sb_off0, cutlass.Uint32(4096), w4, w5, w6, w7, h_sc1)

    @cute.jit
    def _ml_dequant_mxfp8_to_sb(
        sb_base: cutlass.Uint32,
        sb_off0: cutlass.Uint32,
        w0: cutlass.Uint32,
        w1: cutlass.Uint32,
        w2: cutlass.Uint32,
        w3: cutlass.Uint32,
        w4: cutlass.Uint32,
        w5: cutlass.Uint32,
        w6: cutlass.Uint32,
        w7: cutlass.Uint32,
        sc0_u8: cutlass.Uint32,
        sc1_u8: cutlass.Uint32,
    ):
        n_passes = cutlass.const_expr(2 if tn == 64 else 1)
        for pass_i in cutlass.range_constexpr(n_passes):
            row_off = cutlass.Uint32(pass_i * 4096)
            sc_vec = op.ue8m0_to_bf16x2(sc0_u8 if pass_i == 0 else sc1_u8)
            for ci in cutlass.range_constexpr(2):
                wa = (w0 if ci == 0 else w2) if pass_i == 0 else (w4 if ci == 0 else w6)
                wb = (w1 if ci == 0 else w3) if pass_i == 0 else (w5 if ci == 0 else w7)
                a0, a1 = op.dequant_mxfp8_u32_to_bf16x2x2(wa, sc_vec)
                a2, a3 = op.dequant_mxfp8_u32_to_bf16x2x2(wb, sc_vec)
                s_off = sb_off0 if ci == 0 else (sb_off0 ^ cutlass.Uint32(16))
                op.st_s_v4_b32(sb_base + s_off + row_off, a0, a1, a2, a3)

    @cute.kernel
    def _multi_linear_gemm_kernel(
        x_ptr: cutlass.Uint64,
        desc_ptr: cutlass.Uint64,
        scratch_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        K: cutlass.Uint32,
        n_segs: cutlass.Uint32,
        total_ctas: cutlass.Uint32,
        sk: cutlass.Uint32,
    ):
        tid_i, _, _ = arch.thread_idx()
        bx_i, by_i, bz_i = arch.block_idx()
        tid = cutlass.Uint32(tid_i)
        cur_bx = cutlass.Uint32(bx_i)
        m0 = cutlass.Uint32(by_i) << cutlass.Uint32(m_shift)

        # 4 disjoint 128B-aligned SMEM buffers so sleek-ptx fence_lint proves stage disjointness
        sA0_ptr = arch.alloc_smem(cutlass.BFloat16, tm * 64, alignment=128)
        sB0_ptr = arch.alloc_smem(cutlass.BFloat16, tn * 64, alignment=128)
        sA1_ptr = arch.alloc_smem(cutlass.BFloat16, tm * 64, alignment=128)
        sB1_ptr = arch.alloc_smem(cutlass.BFloat16, tn * 64, alignment=128)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if (n_segs > cutlass.Uint32(0)) & (m0 < M):
            # CTA-uniform segment lookup in 64B descriptor table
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
                n0 = (cur_bx - cstart) << cutlass.Uint32(n_shift)

                if n0 < Ns:
                    w_ptr = op.ld_g_nc_u64(dptr + cutlass.Uint64(24))
                    base_a0 = op.smem_ptr_u32(sA0_ptr)
                    base_b0 = op.smem_ptr_u32(sB0_ptr)
                    base_a1 = op.smem_ptr_u32(sA1_ptr)
                    base_b1 = op.smem_ptr_u32(sB1_ptr)

                    swz = cute.make_swizzle(3, 3, 3)
                    layA = cute.make_composed_layout(swz, 0, cute.make_layout((tm, 64), stride=(64, 1)))
                    layB = cute.make_composed_layout(swz, 0, cute.make_layout((tn, 64), stride=(64, 1)))
                    sA0 = cute.make_tensor(sA0_ptr, layA)
                    sB0 = cute.make_tensor(sB0_ptr, layB)
                    sA1 = cute.make_tensor(sA1_ptr, layA)
                    sB1 = cute.make_tensor(sB1_ptr, layB)

                    mma_op = warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16))
                    tiled_mma = cute.make_tiled_mma(mma_op, cute.make_layout(atoms), permutation_mnk=perm)
                    thr_mma = tiled_mma.get_slice(tid_i)

                    atom_a = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), cutlass.BFloat16)
                    atom_b = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, b_ldm_num), cutlass.BFloat16)
                    copy_a = cute.make_tiled_copy_A(atom_a, tiled_mma)
                    copy_b = cute.make_tiled_copy_B(atom_b, tiled_mma)
                    thr_a = copy_a.get_slice(tid_i)
                    thr_b = copy_b.get_slice(tid_i)

                    tCsA0 = thr_a.partition_S(sA0)
                    tCsB0 = thr_b.partition_S(sB0)
                    tCsA1 = thr_a.partition_S(sA1)
                    tCsB1 = thr_b.partition_S(sB1)
                    sA_1 = cute.make_tensor(
                        sA0_ptr,
                        cute.make_composed_layout(swz, 0, cute.make_layout((tm, 16), stride=(64, 1))),
                    )
                    sB_1 = cute.make_tensor(
                        sB0_ptr,
                        cute.make_composed_layout(swz, 0, cute.make_layout((tn, 16), stride=(64, 1))),
                    )
                    tCrA = tiled_mma.make_fragment_A(thr_mma.partition_A(sA_1))
                    tCrB = tiled_mma.make_fragment_B(thr_mma.partition_B(sB_1))
                    tCrA_view = thr_a.retile(tCrA)
                    tCrB_view = thr_b.retile(tCrB)
                    acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((tm, tn)), cutlass.Float32)
                    acc.fill(0.0)
                    cC = cute.make_identity_tensor((tm, tn))
                    tCcC = thr_mma.partition_C(cC)

                    # K-range partitioning (Split-K vs Direct)
                    if cutlass.const_expr(is_sk):
                        ks_u = cutlass.Uint32(bz_i)
                        kbn = K >> cutlass.Uint32(6)
                        kchunk = kbn // sk
                        krem = kbn % sk
                        kb0 = ks_u * kchunk + cutlass.select_(ks_u < krem, ks_u, krem)
                        rem_kb = kchunk + cutlass.select_(ks_u < krem, cutlass.Uint32(1), cutlass.Uint32(0))
                    else:
                        kb0 = cutlass.Uint32(0)
                        rem_kb = K >> cutlass.Uint32(6)

                    # Hoisted activation pointers & XOR-swizzled SMEM offset
                    m_last = M - cutlass.Uint32(1)
                    trow = tid >> cutlass.Uint32(3)
                    tchunk = tid & cutlass.Uint32(7)
                    tc_lo = tchunk < cutlass.Uint32(4)
                    smem_t0 = (trow << cutlass.Uint32(7)) + (
                        (tchunk ^ (trow & cutlass.Uint32(7))) << cutlass.Uint32(4)
                    )
                    kcol_b = cutlass.Uint64((kb0 << cutlass.Uint32(6)) + (tchunk << cutlass.Uint32(3))) << cutlass.Uint64(1)

                    rg0 = m0 + trow
                    pa0 = rg0 < M
                    rg0_s = cutlass.select_(pa0, rg0, m_last)
                    xp0 = x_ptr + ((cutlass.Uint64(rg0_s) * cutlass.Uint64(K)) << cutlass.Uint64(1)) + kcol_b

                    if cutlass.const_expr(n_a_rows > 1):
                        rg1 = rg0 + cutlass.Uint32(16)
                        pa1 = rg1 < M
                        rg1_s = cutlass.select_(pa1, rg1, m_last)
                        xp1 = x_ptr + ((cutlass.Uint64(rg1_s) * cutlass.Uint64(K)) << cutlass.Uint64(1)) + kcol_b
                    else:
                        pa1 = pa0
                        xp1 = xp0

                    if cutlass.const_expr(n_a_rows > 2):
                        rg2 = rg0 + cutlass.Uint32(32)
                        pa2 = rg2 < M
                        rg2_s = cutlass.select_(pa2, rg2, m_last)
                        xp2 = x_ptr + ((cutlass.Uint64(rg2_s) * cutlass.Uint64(K)) << cutlass.Uint64(1)) + kcol_b
                        rg3 = rg0 + cutlass.Uint32(48)
                        pa3 = rg3 < M
                        rg3_s = cutlass.select_(pa3, rg3, m_last)
                        xp3 = x_ptr + ((cutlass.Uint64(rg3_s) * cutlass.Uint64(K)) << cutlass.Uint64(1)) + kcol_b
                    else:
                        pa2 = pa0
                        xp2 = xp0
                        pa3 = pa0
                        xp3 = xp0

                    if fmt == cutlass.Uint32(0):
                        # BF16 (fmt_id=0): 2-stage cp.async.cg ping-pong for both A and B
                        n_last = Ns - cutlass.Uint32(1)
                        k_stride_b = cutlass.Uint64(K) << cutlass.Uint64(1)
                        bg0 = n0 + trow
                        pb0 = bg0 < Ns
                        wb0 = w_ptr + cutlass.Uint64(cutlass.select_(pb0, bg0, n_last)) * k_stride_b + kcol_b
                        bg1 = bg0 + cutlass.Uint32(16)
                        pb1 = bg1 < Ns
                        wb1 = w_ptr + cutlass.Uint64(cutlass.select_(pb1, bg1, n_last)) * k_stride_b + kcol_b
                        if cutlass.const_expr(n_b_rows_bf16 > 2):
                            bg2 = bg0 + cutlass.Uint32(32)
                            pb2 = bg2 < Ns
                            wb2 = w_ptr + cutlass.Uint64(cutlass.select_(pb2, bg2, n_last)) * k_stride_b + kcol_b
                            bg3 = bg0 + cutlass.Uint32(48)
                            pb3 = bg3 < Ns
                            wb3 = w_ptr + cutlass.Uint64(cutlass.select_(pb3, bg3, n_last)) * k_stride_b + kcol_b
                        else:
                            pb2 = pb0
                            wb2 = wb0
                            pb3 = pb0
                            wb3 = wb0

                        if rem_kb > cutlass.Uint32(0):
                            xp0, xp1, xp2, xp3 = _ml_stage_a_4(
                                base_a0, smem_t0, xp0, xp1, xp2, xp3, pa0, pa1, pa2, pa3, tc_lo, True, False, False
                            )
                            wb0, wb1, wb2, wb3 = _ml_stage_b_bf16_4(
                                base_b0, smem_t0, wb0, wb1, wb2, wb3, pb0, pb1, pb2, pb3, tc_lo, True, False
                            )
                            arch.cp_async_wait_group(0)
                            arch.sync_threads()

                            even_kb = (rem_kb & cutlass.Uint32(1)) == cutlass.Uint32(0)
                            while rem_kb > cutlass.Uint32(1):
                                xp0, xp1, xp2, xp3 = _ml_stage_a_4(
                                    base_a1, smem_t0, xp0, xp1, xp2, xp3, pa0, pa1, pa2, pa3, tc_lo, True, False, False
                                )
                                wb0, wb1, wb2, wb3 = _ml_stage_b_bf16_4(
                                    base_b1, smem_t0, wb0, wb1, wb2, wb3, pb0, pb1, pb2, pb3, tc_lo, True, False
                                )
                                for ks in cutlass.range_constexpr(4):
                                    cute.copy(copy_a, tCsA0[None, None, ks], tCrA_view[None, None, 0])
                                    cute.copy(copy_b, tCsB0[None, None, ks], tCrB_view[None, None, 0])
                                    cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)
                                arch.cp_async_wait_group(0)
                                arch.sync_threads()
                                rem_kb = rem_kb - cutlass.Uint32(1)

                                if rem_kb > cutlass.Uint32(1):
                                    xp0, xp1, xp2, xp3 = _ml_stage_a_4(
                                        base_a0, smem_t0, xp0, xp1, xp2, xp3, pa0, pa1, pa2, pa3, tc_lo, True, False, False
                                    )
                                    wb0, wb1, wb2, wb3 = _ml_stage_b_bf16_4(
                                        base_b0, smem_t0, wb0, wb1, wb2, wb3, pb0, pb1, pb2, pb3, tc_lo, True, False
                                    )
                                    for ks in cutlass.range_constexpr(4):
                                        cute.copy(copy_a, tCsA1[None, None, ks], tCrA_view[None, None, 0])
                                        cute.copy(copy_b, tCsB1[None, None, ks], tCrB_view[None, None, 0])
                                        cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)
                                    arch.cp_async_wait_group(0)
                                    arch.sync_threads()
                                    rem_kb = rem_kb - cutlass.Uint32(1)

                            if even_kb:
                                for ks in cutlass.range_constexpr(4):
                                    cute.copy(copy_a, tCsA1[None, None, ks], tCrA_view[None, None, 0])
                                    cute.copy(copy_b, tCsB1[None, None, ks], tCrB_view[None, None, 0])
                                    cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)
                            else:
                                for ks in cutlass.range_constexpr(4):
                                    cute.copy(copy_a, tCsA0[None, None, ks], tCrA_view[None, None, 0])
                                    cute.copy(copy_b, tCsB0[None, None, ks], tCrB_view[None, None, 0])
                                    cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)

                        if cutlass.const_expr(not is_sk):
                            if (K & cutlass.Uint32(32)) != cutlass.Uint32(0):
                                arch.sync_threads()
                                _ml_stage_a_4(
                                    base_a0, smem_t0, xp0, xp1, xp2, xp3, pa0, pa1, pa2, pa3, tc_lo, False, True, False
                                )
                                _ml_stage_b_bf16_4(
                                    base_b0, smem_t0, wb0, wb1, wb2, wb3, pb0, pb1, pb2, pb3, tc_lo, False, True
                                )
                                arch.cp_async_wait_group(0)
                                arch.sync_threads()
                                for ks in cutlass.range_constexpr(2):
                                    cute.copy(copy_a, tCsA0[None, None, ks], tCrA_view[None, None, 0])
                                    cute.copy(copy_b, tCsB0[None, None, ks], tCrB_view[None, None, 0])
                                    cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)
                    elif fmt == cutlass.Uint32(1):
                        # MXFP8 (fmt_id=1): 2-stage unrolled ping-pong
                        sc_ptr = op.ld_g_nc_u64(dptr + cutlass.Uint64(32))
                        nb_row = tid >> cutlass.Uint32(2)
                        c4 = tid & cutlass.Uint32(3)
                        c4_lo = c4 < cutlass.Uint32(2)
                        ng0 = n0 + nb_row
                        ng1 = ng0 + cutlass.Uint32(32)
                        p_nb0 = ng0 < Ns
                        p_nb1 = ng1 < Ns
                        nb_row_b = nb_row << cutlass.Uint32(7)
                        sb_off0 = nb_row_b + (
                            ((c4 << cutlass.Uint32(1)) ^ (nb_row & cutlass.Uint32(7))) << cutlass.Uint32(4)
                        )
                        ngrp = K >> cutlass.Uint32(5)
                        w_koff = cutlass.Uint64((kb0 << cutlass.Uint32(6)) + (c4 << cutlass.Uint32(4)))
                        wp0 = w_ptr + cutlass.Uint64(ng0) * cutlass.Uint64(K) + w_koff
                        wp1 = (w_ptr + cutlass.Uint64(ng1) * cutlass.Uint64(K) + w_koff) if cutlass.const_expr(tn == 64) else wp0
                        sc_koff = cutlass.Uint64((kb0 << cutlass.Uint32(1)) + (c4 >> cutlass.Uint32(1)))
                        scp0 = sc_ptr + cutlass.Uint64(ng0) * cutlass.Uint64(ngrp) + sc_koff
                        scp1 = (sc_ptr + cutlass.Uint64(ng1) * cutlass.Uint64(ngrp) + sc_koff) if cutlass.const_expr(tn == 64) else scp0

                        if rem_kb > cutlass.Uint32(0):
                            ld0_u = cutlass.select_(p_nb0, cutlass.Uint32(1), cutlass.Uint32(0))
                            ld1_u = cutlass.select_(p_nb1, cutlass.Uint32(1), cutlass.Uint32(0))
                            xp0, xp1, xp2, xp3 = _ml_stage_a_4(
                                base_a0, smem_t0, xp0, xp1, xp2, xp3, pa0, pa1, pa2, pa3, tc_lo, True, False, True
                            )
                            w0, w1, w2, w3 = op.ld_g_nc_l1na_v4_pred_z(wp0, ld0_u, l2_256b=use_l2)
                            sc0_u8 = op.ld_g_ca_u8_pred_z(scp0, ld0_u)
                            wp0 = wp0 + cutlass.Uint64(64)
                            scp0 = scp0 + cutlass.Uint64(2)
                            if cutlass.const_expr(tn == 64):
                                w4, w5, w6, w7 = op.ld_g_nc_l1na_v4_pred_z(wp1, ld1_u, l2_256b=use_l2)
                                sc1_u8 = op.ld_g_ca_u8_pred_z(scp1, ld1_u)
                                wp1 = wp1 + cutlass.Uint64(64)
                                scp1 = scp1 + cutlass.Uint64(2)
                            else:
                                w4 = cutlass.Uint32(0)
                                w5 = cutlass.Uint32(0)
                                w6 = cutlass.Uint32(0)
                                w7 = cutlass.Uint32(0)
                                sc1_u8 = cutlass.Uint32(0)
                            _ml_dequant_mxfp8_to_sb(base_b0, sb_off0, w0, w1, w2, w3, w4, w5, w6, w7, sc0_u8, sc1_u8)
                            arch.cp_async_wait_group(0)
                            arch.sync_threads()

                            even_kb = (rem_kb & cutlass.Uint32(1)) == cutlass.Uint32(0)
                            while rem_kb > cutlass.Uint32(1):
                                xp0, xp1, xp2, xp3 = _ml_stage_a_4(
                                    base_a1, smem_t0, xp0, xp1, xp2, xp3, pa0, pa1, pa2, pa3, tc_lo, True, False, True
                                )
                                w0, w1, w2, w3 = op.ld_g_nc_l1na_v4_pred_z(wp0, ld0_u, l2_256b=use_l2)
                                sc0_u8 = op.ld_g_ca_u8_pred_z(scp0, ld0_u)
                                wp0 = wp0 + cutlass.Uint64(64)
                                scp0 = scp0 + cutlass.Uint64(2)
                                if cutlass.const_expr(tn == 64):
                                    w4, w5, w6, w7 = op.ld_g_nc_l1na_v4_pred_z(wp1, ld1_u, l2_256b=use_l2)
                                    sc1_u8 = op.ld_g_ca_u8_pred_z(scp1, ld1_u)
                                    wp1 = wp1 + cutlass.Uint64(64)
                                    scp1 = scp1 + cutlass.Uint64(2)
                                for ks in cutlass.range_constexpr(4):
                                    cute.copy(copy_a, tCsA0[None, None, ks], tCrA_view[None, None, 0])
                                    cute.copy(copy_b, tCsB0[None, None, ks], tCrB_view[None, None, 0])
                                    cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)
                                _ml_dequant_mxfp8_to_sb(base_b1, sb_off0, w0, w1, w2, w3, w4, w5, w6, w7, sc0_u8, sc1_u8)
                                arch.cp_async_wait_group(0)
                                arch.sync_threads()
                                rem_kb = rem_kb - cutlass.Uint32(1)

                                if rem_kb > cutlass.Uint32(1):
                                    xp0, xp1, xp2, xp3 = _ml_stage_a_4(
                                        base_a0, smem_t0, xp0, xp1, xp2, xp3, pa0, pa1, pa2, pa3, tc_lo, True, False, True
                                    )
                                    w0, w1, w2, w3 = op.ld_g_nc_l1na_v4_pred_z(wp0, ld0_u, l2_256b=use_l2)
                                    sc0_u8 = op.ld_g_ca_u8_pred_z(scp0, ld0_u)
                                    wp0 = wp0 + cutlass.Uint64(64)
                                    scp0 = scp0 + cutlass.Uint64(2)
                                    if cutlass.const_expr(tn == 64):
                                        w4, w5, w6, w7 = op.ld_g_nc_l1na_v4_pred_z(wp1, ld1_u, l2_256b=use_l2)
                                        sc1_u8 = op.ld_g_ca_u8_pred_z(scp1, ld1_u)
                                        wp1 = wp1 + cutlass.Uint64(64)
                                        scp1 = scp1 + cutlass.Uint64(2)
                                    for ks in cutlass.range_constexpr(4):
                                        cute.copy(copy_a, tCsA1[None, None, ks], tCrA_view[None, None, 0])
                                        cute.copy(copy_b, tCsB1[None, None, ks], tCrB_view[None, None, 0])
                                        cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)
                                    _ml_dequant_mxfp8_to_sb(
                                        base_b0, sb_off0, w0, w1, w2, w3, w4, w5, w6, w7, sc0_u8, sc1_u8
                                    )
                                    arch.cp_async_wait_group(0)
                                    arch.sync_threads()
                                    rem_kb = rem_kb - cutlass.Uint32(1)

                            if even_kb:
                                for ks in cutlass.range_constexpr(4):
                                    cute.copy(copy_a, tCsA1[None, None, ks], tCrA_view[None, None, 0])
                                    cute.copy(copy_b, tCsB1[None, None, ks], tCrB_view[None, None, 0])
                                    cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)
                            else:
                                for ks in cutlass.range_constexpr(4):
                                    cute.copy(copy_a, tCsA0[None, None, ks], tCrA_view[None, None, 0])
                                    cute.copy(copy_b, tCsB0[None, None, ks], tCrB_view[None, None, 0])
                                    cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)

                        if cutlass.const_expr(not is_sk):
                            if (K & cutlass.Uint32(32)) != cutlass.Uint32(0):
                                arch.sync_threads()
                                _ml_stage_a_4(
                                    base_a0, smem_t0, xp0, xp1, xp2, xp3, pa0, pa1, pa2, pa3, tc_lo, False, True, True
                                )
                                tld0 = cutlass.select_(p_nb0 & c4_lo, cutlass.Uint32(1), cutlass.Uint32(0))
                                w0, w1, w2, w3 = op.ld_g_nc_v4_pred_z(wp0, tld0, l2_256b=use_l2)
                                sc0_u8 = op.ld_g_ca_u8_pred_z(scp0, tld0)
                                if cutlass.const_expr(tn == 64):
                                    tld1 = cutlass.select_(p_nb1 & c4_lo, cutlass.Uint32(1), cutlass.Uint32(0))
                                    w4, w5, w6, w7 = op.ld_g_nc_v4_pred_z(wp1, tld1, l2_256b=use_l2)
                                    sc1_u8 = op.ld_g_ca_u8_pred_z(scp1, tld1)
                                else:
                                    w4 = cutlass.Uint32(0)
                                    w5 = cutlass.Uint32(0)
                                    w6 = cutlass.Uint32(0)
                                    w7 = cutlass.Uint32(0)
                                    sc1_u8 = cutlass.Uint32(0)
                                _ml_dequant_mxfp8_to_sb(
                                    base_b0, sb_off0, w0, w1, w2, w3, w4, w5, w6, w7, sc0_u8, sc1_u8
                                )
                                arch.cp_async_wait_group(0)
                                arch.sync_threads()
                                for ks in cutlass.range_constexpr(2):
                                    cute.copy(copy_a, tCsA0[None, None, ks], tCrA_view[None, None, 0])
                                    cute.copy(copy_b, tCsB0[None, None, ks], tCrB_view[None, None, 0])
                                    cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)
                    else:
                        # NVFP4 (fmt_id=2): 2-stage unrolled ping-pong with 128-K coalesced prefetch
                        sc_ptr = op.ld_g_nc_u64(dptr + cutlass.Uint64(32))
                        nb_row = tid >> cutlass.Uint32(2)
                        c4 = tid & cutlass.Uint32(3)
                        c4_lo = c4 < cutlass.Uint32(2)
                        c4_0 = c4 == cutlass.Uint32(0)
                        row_off_bfly = cutlass.select_(c4_lo, cutlass.Uint32(0), cutlass.Uint32(4096))
                        ng0 = n0 + nb_row
                        ng1 = ng0 + cutlass.Uint32(32)
                        p_nb0 = ng0 < Ns
                        p_nb1 = ng1 < Ns
                        nb_row_b = nb_row << cutlass.Uint32(7)
                        nb_half = c4 & cutlass.Uint32(1)
                        sb_off0 = nb_row_b + (
                            ((nb_half << cutlass.Uint32(2)) ^ (nb_row & cutlass.Uint32(7))) << cutlass.Uint32(4)
                        )
                        sb_off_bfly = cutlass.select_(c4_lo, sb_off0, sb_off0 ^ cutlass.Uint32(32))
                        half_k = K >> cutlass.Uint32(1)
                        ngrp = K >> cutlass.Uint32(4)
                        w_koff = cutlass.Uint64((kb0 << cutlass.Uint32(5)) + (c4 << cutlass.Uint32(4)))
                        wp0 = w_ptr + cutlass.Uint64(ng0) * cutlass.Uint64(half_k) + w_koff
                        wp1 = (w_ptr + cutlass.Uint64(ng1) * cutlass.Uint64(half_k) + w_koff) if cutlass.const_expr(tn == 64) else wp0
                        sc_koff = cutlass.Uint64((kb0 << cutlass.Uint32(2)) + (c4 << cutlass.Uint32(1)))
                        scp0 = sc_ptr + cutlass.Uint64(ng0) * cutlass.Uint64(ngrp) + sc_koff
                        scp1 = (sc_ptr + cutlass.Uint64(ng1) * cutlass.Uint64(ngrp) + sc_koff) if cutlass.const_expr(tn == 64) else scp0

                        if rem_kb > cutlass.Uint32(0):
                            w_hi = rem_kb >= cutlass.Uint32(2)
                            xp0, xp1, xp2, xp3 = _ml_stage_a_4(
                                base_a0, smem_t0, xp0, xp1, xp2, xp3, pa0, pa1, pa2, pa3, tc_lo, True, False, True
                            )
                            c4_ok = c4_lo | w_hi
                            ld0_u = cutlass.select_(p_nb0 & c4_ok, cutlass.Uint32(1), cutlass.Uint32(0))
                            w0, w1, w2, w3 = op.ld_g_nc_l1na_v4_pred_z(wp0, ld0_u, l2_256b=use_l2)
                            h_sc0 = op.ld_g_ca_u16_pred_z(scp0, ld0_u)
                            wp0 = wp0 + cutlass.Uint64(64)
                            scp0 = scp0 + cutlass.Uint64(8)
                            if cutlass.const_expr(tn == 64):
                                ld1_u = cutlass.select_(p_nb1 & c4_ok, cutlass.Uint32(1), cutlass.Uint32(0))
                                w4, w5, w6, w7 = op.ld_g_nc_l1na_v4_pred_z(wp1, ld1_u, l2_256b=use_l2)
                                h_sc1 = op.ld_g_ca_u16_pred_z(scp1, ld1_u)
                                wp1 = wp1 + cutlass.Uint64(64)
                                scp1 = scp1 + cutlass.Uint64(8)
                            else:
                                w4 = cutlass.Uint32(0)
                                w5 = cutlass.Uint32(0)
                                w6 = cutlass.Uint32(0)
                                w7 = cutlass.Uint32(0)
                                h_sc1 = cutlass.Uint16(0)

                            _ml_dequant_nvfp4_to_sb_stage0(
                                base_b0, sb_off0, row_off_bfly, sb_off_bfly, c4_lo,
                                w0, w1, w2, w3, w4, w5, w6, w7, h_sc0, h_sc1,
                            )
                            if w_hi:
                                _ml_dequant_nvfp4_to_sb_stage1(
                                    base_b1, sb_off0, row_off_bfly, sb_off_bfly, c4_lo,
                                    w0, w1, w2, w3, w4, w5, w6, w7, h_sc0, h_sc1,
                                )
                            arch.cp_async_wait_group(0)
                            arch.sync_threads()

                            even_kb = (rem_kb & cutlass.Uint32(1)) == cutlass.Uint32(0)
                            while rem_kb > cutlass.Uint32(1):
                                xp0, xp1, xp2, xp3 = _ml_stage_a_4(
                                    base_a1, smem_t0, xp0, xp1, xp2, xp3, pa0, pa1, pa2, pa3, tc_lo, True, False, True
                                )
                                need_w = rem_kb > cutlass.Uint32(2)
                                w_hi_n = rem_kb >= cutlass.Uint32(4)
                                if need_w:
                                    c4_ok_n = c4_lo | w_hi_n
                                    ld0_n = cutlass.select_(p_nb0 & c4_ok_n, cutlass.Uint32(1), cutlass.Uint32(0))
                                    h_sc0 = op.ld_g_ca_u16_pred_z(scp0, ld0_n)
                                    w0, w1, w2, w3 = op.ld_g_nc_l1na_v4_pred_z(wp0, ld0_n, l2_256b=use_l2)
                                    wp0 = wp0 + cutlass.Uint64(64)
                                    scp0 = scp0 + cutlass.Uint64(8)
                                    if cutlass.const_expr(tn == 64):
                                        ld1_n = cutlass.select_(p_nb1 & c4_ok_n, cutlass.Uint32(1), cutlass.Uint32(0))
                                        h_sc1 = op.ld_g_ca_u16_pred_z(scp1, ld1_n)
                                        w4, w5, w6, w7 = op.ld_g_nc_l1na_v4_pred_z(wp1, ld1_n, l2_256b=use_l2)
                                        wp1 = wp1 + cutlass.Uint64(64)
                                        scp1 = scp1 + cutlass.Uint64(8)
                                for ks in cutlass.range_constexpr(4):
                                    cute.copy(copy_a, tCsA0[None, None, ks], tCrA_view[None, None, 0])
                                    cute.copy(copy_b, tCsB0[None, None, ks], tCrB_view[None, None, 0])
                                    cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)
                                arch.cp_async_wait_group(0)
                                arch.sync_threads()
                                rem_kb = rem_kb - cutlass.Uint32(1)

                                if rem_kb > cutlass.Uint32(1):
                                    xp0, xp1, xp2, xp3 = _ml_stage_a_4(
                                        base_a0, smem_t0, xp0, xp1, xp2, xp3, pa0, pa1, pa2, pa3, tc_lo, True, False, True
                                    )
                                    for ks in cutlass.range_constexpr(4):
                                        cute.copy(copy_a, tCsA1[None, None, ks], tCrA_view[None, None, 0])
                                        cute.copy(copy_b, tCsB1[None, None, ks], tCrB_view[None, None, 0])
                                        cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)
                                    _ml_dequant_nvfp4_to_sb_stage0(
                                        base_b0, sb_off0, row_off_bfly, sb_off_bfly, c4_lo,
                                        w0, w1, w2, w3, w4, w5, w6, w7, h_sc0, h_sc1,
                                    )
                                    arch.cp_async_wait_group(0)
                                    arch.sync_threads()
                                    if w_hi_n:
                                        _ml_dequant_nvfp4_to_sb_stage1(
                                            base_b1, sb_off0, row_off_bfly, sb_off_bfly, c4_lo,
                                            w0, w1, w2, w3, w4, w5, w6, w7, h_sc0, h_sc1,
                                        )
                                    rem_kb = rem_kb - cutlass.Uint32(1)

                            if even_kb:
                                for ks in cutlass.range_constexpr(4):
                                    cute.copy(copy_a, tCsA1[None, None, ks], tCrA_view[None, None, 0])
                                    cute.copy(copy_b, tCsB1[None, None, ks], tCrB_view[None, None, 0])
                                    cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)
                            else:
                                for ks in cutlass.range_constexpr(4):
                                    cute.copy(copy_a, tCsA0[None, None, ks], tCrA_view[None, None, 0])
                                    cute.copy(copy_b, tCsB0[None, None, ks], tCrB_view[None, None, 0])
                                    cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)

                        if cutlass.const_expr(not is_sk):
                            if (K & cutlass.Uint32(32)) != cutlass.Uint32(0):
                                arch.sync_threads()
                                _ml_stage_a_4(
                                    base_a0, smem_t0, xp0, xp1, xp2, xp3, pa0, pa1, pa2, pa3, tc_lo, False, True, True
                                )
                                odd_kbn = (K & cutlass.Uint32(64)) != cutlass.Uint32(0)
                                w_adj = cutlass.select_(odd_kbn, cutlass.Uint64(32), cutlass.Uint64(0))
                                sc_adj = cutlass.select_(odd_kbn, cutlass.Uint64(4), cutlass.Uint64(0))
                                tld0 = cutlass.select_(p_nb0 & c4_0, cutlass.Uint32(1), cutlass.Uint32(0))
                                w0, w1, w2, w3 = op.ld_g_nc_l1na_v4_pred_z(wp0 - w_adj, tld0, l2_256b=use_l2)
                                h_sc0 = op.ld_g_ca_u16_pred_z(scp0 - sc_adj, tld0)
                                if cutlass.const_expr(tn == 64):
                                    tld1 = cutlass.select_(p_nb1 & c4_0, cutlass.Uint32(1), cutlass.Uint32(0))
                                    w4, w5, w6, w7 = op.ld_g_nc_l1na_v4_pred_z(wp1 - w_adj, tld1, l2_256b=use_l2)
                                    h_sc1 = op.ld_g_ca_u16_pred_z(scp1 - sc_adj, tld1)
                                else:
                                    w4 = cutlass.Uint32(0)
                                    w5 = cutlass.Uint32(0)
                                    w6 = cutlass.Uint32(0)
                                    w7 = cutlass.Uint32(0)
                                    h_sc1 = cutlass.Uint16(0)
                                if c4_0:
                                    _ml_dequant_nvfp4_to_sb_tail(
                                        base_b0, sb_off0, w0, w1, w2, w3, w4, w5, w6, w7, h_sc0, h_sc1
                                    )
                                arch.cp_async_wait_group(0)
                                arch.sync_threads()
                                for ks in cutlass.range_constexpr(2):
                                    cute.copy(copy_a, tCsA0[None, None, ks], tCrA_view[None, None, 0])
                                    cute.copy(copy_b, tCsB0[None, None, ks], tCrB_view[None, None, 0])
                                    cute.gemm(tiled_mma, acc, tCrA[None, None, 0], tCrB[None, None, 0], acc)

                    # Epilogue: direct BF16 (with N_s bounds & u16 alignment fallback) or FP32 Split-K scratch
                    if cutlass.const_expr(is_sk):
                        ks_u = cutlass.Uint32(bz_i)
                        row_cols = cutlass.Uint64(total_ctas) << cutlass.Uint64(n_shift)
                        col_base = cutlass.Uint64(cur_bx) << cutlass.Uint64(n_shift)
                        split_base = (cutlass.Uint64(ks_u) * cutlass.Uint64(M)) * row_cols
                        vec_ok = ((Ns & cutlass.Uint32(1)) == cutlass.Uint32(0)) & (
                            (scratch_ptr & cutlass.Uint64(7)) == cutlass.Uint64(0)
                        )
                        for ni in cutlass.range_constexpr(n_rep):
                            coord_n = tCcC[((0, 0), 0, ni)]
                            ln = cutlass.Uint32(coord_n[1])
                            ng_c0 = n0 + ln
                            ng_c1 = ng_c0 + cutlass.Uint32(1)
                            p_n0 = ng_c0 < Ns
                            p_n1 = ng_c1 < Ns
                            g_col = col_base + cutlass.Uint64(ln)
                            for mi in cutlass.range_constexpr(m_rep):
                                for ri in cutlass.range_constexpr(2):
                                    coord = tCcC[((0, ri), mi, ni)]
                                    mg = m0 + cutlass.Uint32(coord[0])
                                    p_m = mg < M
                                    v0 = acc[((0, ri), mi, ni)]
                                    v1 = acc[((1, ri), mi, ni)]
                                    off_el = split_base + cutlass.Uint64(mg) * row_cols + g_col
                                    dst_p = scratch_ptr + (off_el << cutlass.Uint64(2))
                                    st0_u = cutlass.select_(p_m & p_n0, cutlass.Uint32(1), cutlass.Uint32(0))
                                    if vec_ok:
                                        op.st_g_v2_f32_pred(dst_p, v0, v1, st0_u)
                                    else:
                                        st1_u = cutlass.select_(p_m & p_n1, cutlass.Uint32(1), cutlass.Uint32(0))
                                        op.st_g_f32_pred(dst_p, v0, st0_u)
                                        op.st_g_f32_pred(dst_p + cutlass.Uint64(4), v1, st1_u)
                    else:
                        ostride = cutlass.Uint32(op.ld_g_nc_u64(dptr + cutlass.Uint64(16)))
                        y_base = op.ld_g_nc_u64(dptr + cutlass.Uint64(48))
                        bias_p = op.ld_g_nc_u64(dptr + cutlass.Uint64(56))
                        f_s2 = cutlass.Float32(1.0)
                        if fmt == cutlass.Uint32(2):
                            s2_p = op.ld_g_nc_u64(dptr + cutlass.Uint64(40))
                            if s2_p != cutlass.Uint64(0):
                                f_s2 = op.ld_g_f32(s2_p, nc=True)
                        vec_ok = (
                            ((Ns & cutlass.Uint32(1)) == cutlass.Uint32(0))
                            & ((y_base & cutlass.Uint64(3)) == cutlass.Uint64(0))
                            & ((ostride & cutlass.Uint32(1)) == cutlass.Uint32(0))
                        )
                        for ni in cutlass.range_constexpr(n_rep):
                            coord_n = tCcC[((0, 0), 0, ni)]
                            ng_c0 = n0 + cutlass.Uint32(coord_n[1])
                            ng_c1 = ng_c0 + cutlass.Uint32(1)
                            p_n0 = ng_c0 < Ns
                            p_n1 = ng_c1 < Ns

                            f_b0 = cutlass.Float32(0.0)
                            f_b1 = cutlass.Float32(0.0)
                            if bias_p != cutlass.Uint64(0):
                                if p_n0:
                                    f_b0 = op.cvt_bf16_u16_to_f32(
                                        op.ld_g_u16(bias_p + (cutlass.Uint64(ng_c0) << cutlass.Uint64(1)), nc=True)
                                    )
                                if p_n1:
                                    f_b1 = op.cvt_bf16_u16_to_f32(
                                        op.ld_g_u16(bias_p + (cutlass.Uint64(ng_c1) << cutlass.Uint64(1)), nc=True)
                                    )

                            for mi in cutlass.range_constexpr(m_rep):
                                for ri in cutlass.range_constexpr(2):
                                    coord = tCcC[((0, ri), mi, ni)]
                                    mg = m0 + cutlass.Uint32(coord[0])
                                    p_m = mg < M
                                    v0 = op.add_f32(op.mul_f32(acc[((0, ri), mi, ni)], f_s2), f_b0)
                                    v1 = op.add_f32(op.mul_f32(acc[((1, ri), mi, ni)], f_s2), f_b1)
                                    off_b = (
                                        cutlass.Uint64(mg) * cutlass.Uint64(ostride) + cutlass.Uint64(ng_c0)
                                    ) << cutlass.Uint64(1)
                                    dst_p = y_base + off_b
                                    st0_u = cutlass.select_(p_m & p_n0, cutlass.Uint32(1), cutlass.Uint32(0))
                                    if vec_ok:
                                        op.store_pair_f32_pred(dst_p, v0, v1, st0_u, dt="bfloat16")
                                    else:
                                        st1_u = cutlass.select_(p_m & p_n1, cutlass.Uint32(1), cutlass.Uint32(0))
                                        op.store_elem_f32_pred(dst_p, v0, st0_u, dt="bfloat16")
                                        op.store_elem_f32_pred(dst_p + cutlass.Uint64(2), v1, st1_u, dt="bfloat16")

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        x_ptr: cutlass.Uint64,
        desc_ptr: cutlass.Uint64,
        scratch_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        K: cutlass.Uint32,
        n_segs: cutlass.Uint32,
        total_ctas: cutlass.Uint32,
        sk: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        grid_z: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _multi_linear_gemm_kernel(x_ptr, desc_ptr, scratch_ptr, M, K, n_segs, total_ctas, sk).launch(
            grid=(grid_x, grid_y, grid_z),
            block=(128, 1, 1),
            min_blocks_per_mp=min_blocks_cfg,
            preferred_smem_carveout=100,
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(tm),
        cutlass.Uint32(256),
        cutlass.Uint32(3),
        cutlass.Uint32(8),
        cutlass.Uint32(2 if is_sk else 1),
        cutlass.Int32(8),
        cutlass.Int32(1),
        cutlass.Int32(2 if is_sk else 1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


def make_multi_linear_splitk_reduce_kernel(pdl: bool = True, *, rows_per_cta: int = 64):
    """Build CuTe DSL descriptor-driven deterministic ascending Split-K reducer for ``multi_linear_gemm``.

    Reads ``scratch[split_k, M, total_ctas * rows_per_cta]`` (FP32, ``rows_per_cta in {32, 64}``)
    indexed by ``cta_start * rows_per_cta`` and writes each segment's BF16 output applying
    ``s2_ptr`` (when ``fmt_id == 2``), ``bias_ptr``, ``out_stride``, and ``out_ptr`` with
    ``N_s`` bounds and scalar ``u16`` alignment guards.
    """
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    rpc = int(rows_per_cta)
    if isinstance(rows_per_cta, bool) or rpc not in (32, 64):
        raise ValueError(f"make_multi_linear_splitk_reduce_kernel: rows_per_cta must be in (32, 64), got {rows_per_cta!r}")

    op = _ops()
    ao = op.ao
    use_pdl = bool(pdl)
    n_shift = 5 if rpc == 32 else 6
    row_shift = 4 if rpc == 32 else 5
    pair_mask = 15 if rpc == 32 else 31
    by_shift = 3 if rpc == 32 else 2

    @cute.kernel
    def _multi_linear_splitk_reduce_kernel(
        scratch_ptr: cutlass.Uint64,
        desc_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        total_ctas: cutlass.Uint32,
        n_segs: cutlass.Uint32,
        sk: cutlass.Uint32,
    ):
        tid_i, _, _ = arch.thread_idx()
        bx_i, by_i, _ = arch.block_idx()
        tid = cutlass.Uint32(tid_i)
        cur_bx = cutlass.Uint32(bx_i)
        row_in_cta = tid >> cutlass.Uint32(row_shift)
        pair_in_cta = tid & cutlass.Uint32(pair_mask)
        mg = (cutlass.Uint32(by_i) << cutlass.Uint32(by_shift)) + row_in_cta

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if (n_segs > cutlass.Uint32(0)) & (cur_bx < total_ctas):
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
                local_col = pair_in_cta << cutlass.Uint32(1)
                ng0 = ((cur_bx - cstart) << cutlass.Uint32(n_shift)) + local_col
                ng1 = ng0 + cutlass.Uint32(1)
                p_m = mg < M
                p_n0 = ng0 < Ns
                p_n1 = ng1 < Ns

                if p_m & p_n0:
                    row_cols = cutlass.Uint64(total_ctas) << cutlass.Uint64(n_shift)
                    stride_b = (cutlass.Uint64(M) * row_cols) << cutlass.Uint64(2)
                    sb2 = stride_b << cutlass.Uint64(1)
                    sb3 = sb2 + stride_b
                    sb4 = stride_b << cutlass.Uint64(2)
                    col_el = (cutlass.Uint64(cur_bx) << cutlass.Uint64(n_shift)) + cutlass.Uint64(local_col)
                    src = scratch_ptr + ((cutlass.Uint64(mg) * row_cols + col_el) << cutlass.Uint64(2))

                    fa0 = cutlass.Float32(0.0)
                    fa1 = cutlass.Float32(0.0)
                    if p_n1 & ((scratch_ptr & cutlass.Uint64(7)) == cutlass.Uint64(0)):
                        for _ks4 in cutlass.range(cutlass.Int32(sk >> cutlass.Uint32(2)), unroll=1):
                            a0, a1 = op.ld_g_v2_f32(src)
                            b0, b1 = op.ld_g_v2_f32(src + stride_b)
                            c0, c1 = op.ld_g_v2_f32(src + sb2)
                            d0, d1 = op.ld_g_v2_f32(src + sb3)
                            fa0 = op.add_f32(op.add_f32(op.add_f32(op.add_f32(fa0, a0), b0), c0), d0)
                            fa1 = op.add_f32(op.add_f32(op.add_f32(op.add_f32(fa1, a1), b1), c1), d1)
                            src = src + sb4
                        for _ks1 in cutlass.range(cutlass.Int32(sk & cutlass.Uint32(3)), unroll=1):
                            v0, v1 = op.ld_g_v2_f32(src)
                            fa0 = op.add_f32(fa0, v0)
                            fa1 = op.add_f32(fa1, v1)
                            src = src + stride_b
                    else:
                        for _ks in cutlass.range(cutlass.Int32(sk), unroll=1):
                            fa0 = op.add_f32(fa0, op.ld_g_f32(src))
                            if p_n1:
                                fa1 = op.add_f32(fa1, op.ld_g_f32(src + cutlass.Uint64(4)))
                            src = src + stride_b

                    f_s2 = cutlass.Float32(1.0)
                    if fmt == cutlass.Uint32(2):
                        s2_p = op.ld_g_nc_u64(dptr + cutlass.Uint64(40))
                        if s2_p != cutlass.Uint64(0):
                            f_s2 = op.ld_g_f32(s2_p, nc=True)
                    ostride = cutlass.Uint32(op.ld_g_nc_u64(dptr + cutlass.Uint64(16)))
                    y_base = op.ld_g_nc_u64(dptr + cutlass.Uint64(48))
                    bias_p = op.ld_g_nc_u64(dptr + cutlass.Uint64(56))

                    f_b0 = cutlass.Float32(0.0)
                    f_b1 = cutlass.Float32(0.0)
                    if bias_p != cutlass.Uint64(0):
                        f_b0 = op.cvt_bf16_u16_to_f32(
                            op.ld_g_u16(bias_p + (cutlass.Uint64(ng0) << cutlass.Uint64(1)), nc=True)
                        )
                        if p_n1:
                            f_b1 = op.cvt_bf16_u16_to_f32(
                                op.ld_g_u16(bias_p + (cutlass.Uint64(ng1) << cutlass.Uint64(1)), nc=True)
                            )

                    fa0 = op.add_f32(op.mul_f32(fa0, f_s2), f_b0)
                    fa1 = op.add_f32(op.mul_f32(fa1, f_s2), f_b1)

                    dst = y_base + (
                        (cutlass.Uint64(mg) * cutlass.Uint64(ostride) + cutlass.Uint64(ng0)) << cutlass.Uint64(1)
                    )
                    vec_ok = (
                        ((Ns & cutlass.Uint32(1)) == cutlass.Uint32(0))
                        & ((y_base & cutlass.Uint64(3)) == cutlass.Uint64(0))
                        & ((ostride & cutlass.Uint32(1)) == cutlass.Uint32(0))
                    )
                    if vec_ok:
                        op.store_pair_f32(dst, fa0, fa1, dt="bfloat16")
                    else:
                        op.store_elem_f32(dst, fa0, dt="bfloat16")
                        if p_n1:
                            op.store_elem_f32(dst + cutlass.Uint64(2), fa1, dt="bfloat16")

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        scratch_ptr: cutlass.Uint64,
        desc_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        total_ctas: cutlass.Uint32,
        n_segs: cutlass.Uint32,
        sk: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _multi_linear_splitk_reduce_kernel(scratch_ptr, desc_ptr, M, total_ctas, n_segs, sk).launch(
            grid=(grid_x, grid_y, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(16),
        cutlass.Uint32(8),
        cutlass.Uint32(3),
        cutlass.Uint32(4),
        cutlass.Int32(8),
        cutlass.Int32(4),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args
