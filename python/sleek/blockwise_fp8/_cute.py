# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL Layer-2 AOT DeepSeek-V3/R1 FP8 Blockwise Warp-MMA GEMM (0 B spills).

Implements:
  - ``make_fp8_blockwise_gemm_kernel(out_dtype in {"bfloat16", "float32"}, grouped in {False, True})``:
    2-stage ``cp.async.cg``-pipelined, XOR-swizzled (``Swizzle(3, 4, 3)``), Blackwell Tensor Core
    ``warp.MmaFP8Op(Float8E4M3FN, Float32, (16, 8, 32))`` + ``warp.LdMatrix8x8x16bOp(False, 4)`` GEMM
    (``BM=64, BN=128, BK=128``, 256 threads, 48 KiB SMEM) using the 2x4-slice N-half register split
    (<= 128 regs/thread -> 2 CTAs/SM occupancy, 0 B spills) with per-128-K-block FP32 scale promotion
    and zero-host-sync CSR grouped MoE support.

Quantizer factories (``make_quantize_fp8_1x128_kernel``, ``make_quantize_fp8_128x128_kernel``) live
in Layer-2 ``sleek.quant._blockscaled._fp8_block_cute``.

NOTE: Intentionally omits ``from __future__ import annotations`` so CuTe 4.9.0 ``FrontendNext``
resolves lazy ``cutlass`` annotations cleanly on Python 3.14. Zero top-level ``cutlass``,
``cuda``, or ``torch`` imports.
"""

_OPS_CACHE = None


def _ops():
    """Return cached namespace of lazy ``@dsl_user_op`` Blackwell primitives."""
    global _OPS_CACHE
    if _OPS_CACHE is not None:
        return _OPS_CACHE

    import cutlass
    import cutlass.cute.arch as _arch
    from cutlass import dsl_user_op

    from sleek.dsl._device import arch_ops as ao

    class _NS:
        pass

    ns = _NS()
    ns.ao = ao

    @dsl_user_op
    def smem_ptr_u32(smem_ptr, *, loc=None, ip=None):
        from cutlass._mlir.dialects import llvm as _llvm

        sp = smem_ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(smem_ptr, "to_llvm_ptr") else smem_ptr.llvm_ptr
        return cutlass.Uint32(_llvm.ptrtoint(cutlass.Uint32.mlir_type, sp, loc=loc, ip=ip))

    @dsl_user_op
    def ld_g_i32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.s32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Int32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_f32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.f32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_v2_f32(addr, v0, v1, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.v2.f32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[cutlass.Uint64(addr), cutlass.Float32(v0), cutlass.Float32(v1)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_b32(addr, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.b32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cp_async_cg_16(smem_u32, gmem_u64, *, loc=None, ip=None):
        _arch.inline_ptx(
            "cp.async.cg.shared.global [{$r0}], [{$r1}], 16;",
            read_only_args=[cutlass.Uint32(smem_u32), cutlass.Uint64(gmem_u64)],
            loc=loc,
            ip=ip,
        )

    # Pure math & conversions (ALL has_side_effects=False)

    @dsl_user_op
    def pack_bf16x2(lo, hi, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Float32(lo), cutlass.Float32(hi)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    ns.smem_ptr_u32 = smem_ptr_u32
    ns.ld_g_i32 = ld_g_i32
    ns.ld_g_f32 = ld_g_f32
    ns.st_g_v2_f32 = st_g_v2_f32
    ns.st_g_b32 = st_g_b32
    ns.cp_async_cg_16 = cp_async_cg_16
    ns.pack_bf16x2 = pack_bf16x2

    _OPS_CACHE = ns
    return ns


# ---------------------------------------------------------------------------
# Blackwell Warp-MMA FP8 Blockwise GEMM (Dense + CSR Grouped MoE)
# ---------------------------------------------------------------------------


def make_fp8_blockwise_gemm_kernel(out_dtype: str = "bfloat16", grouped: bool = False):
    """Build ``@cute.jit`` factory for 2-stage ``cp.async`` XOR-swizzled FP8 Blockwise GEMM."""
    norm_out = str(out_dtype).strip().lower()
    if norm_out not in ("bfloat16", "float32"):
        raise ValueError(f"make_fp8_blockwise_gemm_kernel: out_dtype must be 'bfloat16' or 'float32', got {out_dtype!r}")

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import warp

    op = _ops()
    ao = op.ao
    is_bf16_out = norm_out == "bfloat16"
    is_grouped = bool(grouped)
    elem_shift = 1 if is_bf16_out else 2

    @cute.kernel
    def _fp8_blockwise_gemm_kernel(
        a_ptr: cutlass.Uint64,
        sa_ptr: cutlass.Uint64,
        b_ptr_in: cutlass.Uint64,
        sb_ptr_in: cutlass.Uint64,
        c_ptr: cutlass.Uint64,
        offsets_ptr: cutlass.Uint64,
        num_experts: cutlass.Uint32,
        M: cutlass.Uint32,
        N: cutlass.Uint32,
        K: cutlass.Uint32,
        k_blocks: cutlass.Uint32,
    ):
        # 2-stage double-buffered SMEM: 2 * (64x128 + 128x128) = 48 KiB exactly (2 CTAs/SM)
        smem = cutlass.memory.SmemAllocator()
        swz = cute.make_swizzle(3, 4, 3)
        a_lay = cute.make_composed_layout(swz, 0, cute.make_layout((64, 128, 2), stride=(128, 1, 8192)))
        b_lay = cute.make_composed_layout(swz, 0, cute.make_layout((128, 128, 2), stride=(128, 1, 16384)))
        sA = smem.allocate_tensor(cutlass.Float8E4M3FN, a_lay, 16)
        sB = smem.allocate_tensor(cutlass.Float8E4M3FN, b_lay, 16)

        nb_i, mb_i, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        nb = cutlass.Uint32(nb_i)
        mb = cutlass.Uint32(mb_i)
        tid = cutlass.Uint32(tid_i)

        n_start = nb << cutlass.Uint32(7)
        b_ptr = b_ptr_in
        sb_ptr = sb_ptr_in
        m_start = mb << cutlass.Uint32(6)
        m_end = M
        valid_cta = m_start < m_end

        if cutlass.const_expr(is_grouped):
            # Resolve (expert e, m_start, m_end) from CSR expert_offsets[0..E] without host sync
            e = cutlass.Uint32(0)
            tcur = cutlass.Uint32(0)
            found = cutlass.Boolean(False)
            e0_u = cutlass.Uint32(0)
            e1_u = cutlass.Uint32(0)
            while (e < num_experts) & (~found):
                off_addr = offsets_ptr + (cutlass.Uint64(e) << cutlass.Uint64(2))
                s_e0 = op.ld_g_i32(off_addr)
                s_e1 = op.ld_g_i32(off_addr + cutlass.Uint64(4))
                s_em = s_e1 - s_e0
                em_u = cutlass.select_(s_em > cutlass.Int32(0), cutlass.Uint32(s_em), cutlass.Uint32(0))
                etiles = (em_u + cutlass.Uint32(63)) >> cutlass.Uint32(6)
                tnext = tcur + etiles
                if mb < tnext:
                    found = cutlass.Boolean(True)
                    e0_u = cutlass.Uint32(s_e0)
                    e1_u = cutlass.Uint32(s_e1)
                else:
                    tcur = tnext
                    e = e + cutlass.Uint32(1)
            if found:
                m_start = e0_u + ((mb - tcur) << cutlass.Uint32(6))
                m_end = e1_u
                valid_cta = m_start < m_end
                e_u64 = cutlass.Uint64(e)
                b_ptr = b_ptr + (cutlass.Uint64(N) * cutlass.Uint64(K)) * e_u64
                nb_num = N >> cutlass.Uint32(7)
                sb_ptr = sb_ptr + ((cutlass.Uint64(nb_num) * cutlass.Uint64(k_blocks)) << cutlass.Uint64(2)) * e_u64
            else:
                valid_cta = cutlass.Boolean(False)

        if valid_cta:
            m_last = m_end - cutlass.Uint32(1)
            k_u64 = cutlass.Uint64(K)
            kbn_u64 = cutlass.Uint64(k_blocks)

            # Precompute cp.async per-thread XOR-swizzled SMEM bases (minimal live loop state -> <= 128 regs!)
            trow = tid >> cutlass.Uint32(3)
            tchunk = tid & cutlass.Uint32(7)
            tc_bytes_u32 = tchunk << cutlass.Uint32(4)
            swz_chunk = tchunk ^ (trow & cutlass.Uint32(7))
            smem_t0 = (trow << cutlass.Uint32(7)) + (swz_chunk << cutlass.Uint32(4))
            sa_base0 = op.smem_ptr_u32(sA.iterator) + smem_t0
            sb_base0 = op.smem_ptr_u32(sB.iterator) + smem_t0

            # Native CuTe warp-level FP8 MMA + ldmatrix.x4 (4x2 warp grid, 4x2-slice N-quarter register split)
            mma_op = warp.MmaFP8Op(cutlass.Float8E4M3FN, cutlass.Float32, (16, 8, 32))
            tiled_mma = cute.make_tiled_mma(mma_op, cute.make_layout((4, 2, 1)), permutation_mnk=(64, 32, 32))
            thr_mma = tiled_mma.get_slice(tid_i)

            atom_a = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), cutlass.Float8E4M3FN)
            copy_a = cute.make_tiled_copy_A(atom_a, tiled_mma)
            thr_a = copy_a.get_slice(tid_i)

            atom_b = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), cutlass.Float8E4M3FN)
            copy_b = cute.make_tiled_copy_B(atom_b, tiled_mma)
            thr_b = copy_b.get_slice(tid_i)

            # Single K-slice A (4 regs) + single N-quarter B (4 regs = 1 ldmatrix.x4 -> 2 MMAs)
            tCrA_k = cute.make_rmem_tensor(thr_mma.partition_shape_A((64, 32)), cutlass.Float8E4M3FN)
            tCrB_q = cute.make_rmem_tensor(thr_mma.partition_shape_B((32, 32)), cutlass.Float8E4M3FN)
            tCrA_kv = thr_a.retile(tCrA_k)
            tCrB_qv = thr_b.retile(tCrB_q)

            # Outer FP32 accumulators as 32 scalar Float32 SSA regs (avoids MLIR v2.f32 .b64 unpack bloat -> 126 regs!)
            out_acc = [cutlass.Float32(0.0) for _ in range(32)]
            # Two 8-reg N-quarter inner accumulators (2x4-slice N-half split: half the A ldmatrix traffic!)
            c_shape_q = thr_mma.partition_shape_C((64, 32))
            tCrC_in0 = cute.make_rmem_tensor(c_shape_q, cutlass.Float32)
            tCrC_in1 = cute.make_rmem_tensor(c_shape_q, cutlass.Float32)

            # Exact thread M-rows from CuTe MMA C-partition identity tensor
            tCcC_h = thr_mma.partition_C(cute.make_identity_tensor((64, 64)))
            row0 = m_start + cutlass.Uint32(tCcC_h[(0, 0), 0, 0][0])
            row1 = m_start + cutlass.Uint32(tCcC_h[(0, 1), 0, 0][0])
            p_r0 = row0 < m_end
            p_r1 = row1 < m_end

            def _load_stage(st_u, kb_v):
                kcol = cutlass.Uint64((kb_v << cutlass.Uint32(7)) + tc_bytes_u32)
                da = sa_base0 + (st_u << cutlass.Uint32(13))
                db = sb_base0 + (st_u << cutlass.Uint32(14))
                for r_off in cutlass.range_constexpr(0, 64, 32):
                    rg = m_start + trow + cutlass.Uint32(r_off)
                    sz = cutlass.select_(rg < m_end, cutlass.Int32(16), cutlass.Int32(0))
                    rg_s = cutlass.select_(rg < m_last, rg, m_last)
                    ao.cp_async_cg_zfill(da + cutlass.Uint32(r_off * 128), a_ptr + cutlass.Uint64(rg_s) * k_u64 + kcol, sz)
                for r_off in cutlass.range_constexpr(0, 128, 32):
                    op.cp_async_cg_16(
                        db + cutlass.Uint32(r_off * 128),
                        b_ptr + cutlass.Uint64(n_start + trow + cutlass.Uint32(r_off)) * k_u64 + kcol,
                    )
                cute.arch.cp_async_commit_group()

            def _compute_stage(st_i, kb_v):
                tCsA_st = thr_a.partition_S(sA[None, None, st_i])
                tCsB_st = thr_b.partition_S(sB[None, None, st_i])

                # Issue GMEM FP32 scale loads BEFORE half=0 MMAs, deferring mul.f32 until AFTER 16 MMAs
                # so the ~300-cycle GMEM latency hides completely behind Tensor Core MMAs!
                kb_u64 = cutlass.Uint64(kb_v)
                f_sb = op.ld_g_f32(sb_ptr + ((cutlass.Uint64(nb) * kbn_u64 + kb_u64) << cutlass.Uint64(2)))
                f_sa0 = cutlass.Float32(0.0)
                f_sa1 = cutlass.Float32(0.0)
                if p_r0:
                    f_sa0 = op.ld_g_f32(sa_ptr + ((cutlass.Uint64(row0) * kbn_u64 + kb_u64) << cutlass.Uint64(2)))
                if p_r1:
                    f_sa1 = op.ld_g_f32(sa_ptr + ((cutlass.Uint64(row1) * kbn_u64 + kb_u64) << cutlass.Uint64(2)))

                # Half 0 (16 MMAs hide GMEM scale load latency, 2x fewer A ldmatrix than 4-quarter!)
                tCrC_in0.fill(0.0)
                tCrC_in1.fill(0.0)
                for k1 in cutlass.range_constexpr(2):
                    for k0 in cutlass.range_constexpr(2):
                        cute.copy(copy_a, tCsA_st[None, None, (k0, k1)], tCrA_kv[None, None, 0])
                        cute.copy(copy_b, tCsB_st[None, 0, (k0, k1)], tCrB_qv[None, 0, 0])
                        cute.gemm(tiled_mma, tCrC_in0, tCrA_k[None, None, 0], tCrB_q[None, None, 0], tCrC_in0)
                        cute.copy(copy_b, tCsB_st[None, 1, (k0, k1)], tCrB_qv[None, 0, 0])
                        cute.gemm(tiled_mma, tCrC_in1, tCrA_k[None, None, 0], tCrB_q[None, None, 0], tCrC_in1)

                f_s0 = f_sa0 * f_sb
                f_s1 = f_sa1 * f_sb
                for j in cutlass.range_constexpr(2):
                    b0 = j * 4
                    out_acc[b0 + 0] = out_acc[b0 + 0] + tCrC_in0[(0, 0), 0, j] * f_s0
                    out_acc[b0 + 1] = out_acc[b0 + 1] + tCrC_in0[(1, 0), 0, j] * f_s0
                    out_acc[b0 + 2] = out_acc[b0 + 2] + tCrC_in0[(0, 1), 0, j] * f_s1
                    out_acc[b0 + 3] = out_acc[b0 + 3] + tCrC_in0[(1, 1), 0, j] * f_s1
                    b1 = (2 + j) * 4
                    out_acc[b1 + 0] = out_acc[b1 + 0] + tCrC_in1[(0, 0), 0, j] * f_s0
                    out_acc[b1 + 1] = out_acc[b1 + 1] + tCrC_in1[(1, 0), 0, j] * f_s0
                    out_acc[b1 + 2] = out_acc[b1 + 2] + tCrC_in1[(0, 1), 0, j] * f_s1
                    out_acc[b1 + 3] = out_acc[b1 + 3] + tCrC_in1[(1, 1), 0, j] * f_s1

                # Half 1
                tCrC_in0.fill(0.0)
                tCrC_in1.fill(0.0)
                for k1 in cutlass.range_constexpr(2):
                    for k0 in cutlass.range_constexpr(2):
                        cute.copy(copy_a, tCsA_st[None, None, (k0, k1)], tCrA_kv[None, None, 0])
                        cute.copy(copy_b, tCsB_st[None, 2, (k0, k1)], tCrB_qv[None, 0, 0])
                        cute.gemm(tiled_mma, tCrC_in0, tCrA_k[None, None, 0], tCrB_q[None, None, 0], tCrC_in0)
                        cute.copy(copy_b, tCsB_st[None, 3, (k0, k1)], tCrB_qv[None, 0, 0])
                        cute.gemm(tiled_mma, tCrC_in1, tCrA_k[None, None, 0], tCrB_q[None, None, 0], tCrC_in1)

                for j in cutlass.range_constexpr(2):
                    b0 = (4 + j) * 4
                    out_acc[b0 + 0] = out_acc[b0 + 0] + tCrC_in0[(0, 0), 0, j] * f_s0
                    out_acc[b0 + 1] = out_acc[b0 + 1] + tCrC_in0[(1, 0), 0, j] * f_s0
                    out_acc[b0 + 2] = out_acc[b0 + 2] + tCrC_in0[(0, 1), 0, j] * f_s1
                    out_acc[b0 + 3] = out_acc[b0 + 3] + tCrC_in0[(1, 1), 0, j] * f_s1
                    b1 = (6 + j) * 4
                    out_acc[b1 + 0] = out_acc[b1 + 0] + tCrC_in1[(0, 0), 0, j] * f_s0
                    out_acc[b1 + 1] = out_acc[b1 + 1] + tCrC_in1[(1, 0), 0, j] * f_s0
                    out_acc[b1 + 2] = out_acc[b1 + 2] + tCrC_in1[(0, 1), 0, j] * f_s1
                    out_acc[b1 + 3] = out_acc[b1 + 3] + tCrC_in1[(1, 1), 0, j] * f_s1

            # 2-stage dynamic-stage cp.async mainloop over K-blocks [0, k_blocks)
            kb = cutlass.Uint32(0)
            st_u = cutlass.Uint32(0)
            _load_stage(st_u, kb)
            while kb + cutlass.Uint32(1) < k_blocks:
                next_st = st_u ^ cutlass.Uint32(1)
                _load_stage(next_st, kb + cutlass.Uint32(1))
                cute.arch.cp_async_wait_group(1)
                cute.arch.barrier()
                _compute_stage(cutlass.Int32(st_u), kb)
                cute.arch.barrier()
                st_u = next_st
                kb = kb + cutlass.Uint32(1)

            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
            _compute_stage(cutlass.Int32(st_u), kb)

            # Coalesced BF16x2 (4B) or FP32x2 (8B) global epilogue stores
            n_u64 = cutlass.Uint64(N)
            c_row0_base = c_ptr + ((cutlass.Uint64(row0) * n_u64 + cutlass.Uint64(n_start)) << cutlass.Uint64(elem_shift))
            c_row1_base = c_ptr + ((cutlass.Uint64(row1) * n_u64 + cutlass.Uint64(n_start)) << cutlass.Uint64(elem_shift))

            for half in cutlass.range_constexpr(2):
                for j in cutlass.range_constexpr(4):
                    col_loc = cutlass.Uint32(half * 64) + cutlass.Uint32(tCcC_h[(0, 0), 0, j][1])
                    byte_off = cutlass.Uint64(col_loc) << cutlass.Uint64(elem_shift)
                    b_idx = (half * 4 + j) * 4
                    v00 = out_acc[b_idx + 0]
                    v10 = out_acc[b_idx + 1]
                    v01 = out_acc[b_idx + 2]
                    v11 = out_acc[b_idx + 3]
                    if cutlass.const_expr(is_bf16_out):
                        pk0 = op.pack_bf16x2(v00, v10)
                        pk1 = op.pack_bf16x2(v01, v11)
                        if p_r0:
                            op.st_g_b32(c_row0_base + byte_off, pk0)
                        if p_r1:
                            op.st_g_b32(c_row1_base + byte_off, pk1)
                    else:
                        if p_r0:
                            op.st_g_v2_f32(c_row0_base + byte_off, v00, v10)
                        if p_r1:
                            op.st_g_v2_f32(c_row1_base + byte_off, v01, v11)

    @cute.jit
    def _launch(
        a_ptr: cutlass.Uint64,
        sa_ptr: cutlass.Uint64,
        b_ptr: cutlass.Uint64,
        sb_ptr: cutlass.Uint64,
        c_ptr: cutlass.Uint64,
        offsets_ptr: cutlass.Uint64,
        num_experts: cutlass.Uint32,
        M: cutlass.Uint32,
        N: cutlass.Uint32,
        K: cutlass.Uint32,
        k_blocks: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _fp8_blockwise_gemm_kernel(
            a_ptr, sa_ptr, b_ptr, sb_ptr, c_ptr, offsets_ptr, num_experts, M, N, K, k_blocks
        ).launch(grid=(grid_x, grid_y, 1), block=(256, 1, 1), stream=stream)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(1),
        cutlass.Uint32(64),
        cutlass.Uint32(128),
        cutlass.Uint32(128),
        cutlass.Uint32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"out_dtype": norm_out, "grouped": is_grouped}
