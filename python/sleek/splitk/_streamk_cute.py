# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL Layer-2 AOT Blackwell Stream-K GEMM Kernel (0 B spills).

Implements balanced Stream-K work decomposition across ``num_ctas`` persistent CTAs
for low-M / arbitrary-wavefront BF16 & FP16 Tensor-Core GEMMs (``BN=64, BK=64``,
``tile_m in {16, 64}``, 2-stage ``cp.async.cg`` + ``Swizzle(3, 3, 3)`` +
``warp.MmaF16BF16Op((16, 8, 16))``):

  - Total MAC units ``total_work = m_tiles * n_tiles * k_blocks`` are partitioned
    uniformly across ``num_ctas`` CTAs as ``[work_lo, work_hi)``.
  - Tiles owned completely by one CTA (``kb_lo == 0 and kb_hi == k_blocks``) write
    directly via ``st.global`` with zero global atomics.
  - Boundary split tiles accumulate FP32 partial sums via ``red.global.add.f32``
    into a pre-zeroed FP32 output/scratch buffer.
  - Because floating-point atomic accumulation order depends on CTA scheduling,
    Stream-K is **non-deterministic** (``deterministic=False``). Callers requiring
    bitwise determinism MUST use ``splitk_bf16_gemm(..., mode="deterministic")``.

NOTE: Intentionally omits ``from __future__ import annotations`` so CuTe 4.9.0
``FrontendNext`` resolves lazy ``cutlass`` annotations cleanly on Python 3.14.
Zero top-level ``cutlass``, ``cuda``, or ``torch`` imports.
"""

_STREAMK_OPS_CACHE = None


def _streamk_ops():
    """Return cached namespace of lazy ``@dsl_user_op`` primitives for Stream-K."""
    global _STREAMK_OPS_CACHE
    if _STREAMK_OPS_CACHE is not None:
        return _STREAMK_OPS_CACHE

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
    def st_g_f32(addr, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.f32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint64(addr), cutlass.Float32(val)],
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
    def red_g_add_f32(addr, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "red.global.add.f32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint64(addr), cutlass.Float32(val)],
            loc=loc,
            ip=ip,
        )

    ns.smem_ptr_u32 = smem_ptr_u32
    ns.st_g_f32 = st_g_f32
    ns.st_g_v2_f32 = st_g_v2_f32
    ns.red_g_add_f32 = red_g_add_f32
    _STREAMK_OPS_CACHE = ns
    return ns


def make_streamk_dense_gemm_kernel(dtype: str = "bf16", tile_m: int = 16):
    """Build ``@cute.jit`` factory for 2-stage ``cp.async`` Stream-K BF16/FP16 GEMM (FP32 out, non-det)."""
    dt_norm = str(dtype).strip().lower()
    if dt_norm in ("bf16", "bfloat16"):
        dt_norm = "bf16"
    elif dt_norm in ("f16", "fp16", "float16"):
        dt_norm = "f16"
    else:
        raise ValueError(f"make_streamk_dense_gemm_kernel: dtype must be 'bf16' or 'f16', got {dtype!r}")

    tm = int(tile_m)
    if tm not in (16, 64):
        raise ValueError(f"make_streamk_dense_gemm_kernel: tile_m must be 16 or 64, got {tile_m!r}")

    m_shift = 4 if tm == 16 else 6
    sa_stage_shift = 11 if tm == 16 else 13  # 2048 B (tm=16) or 8192 B (tm=64)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import warp

    op = _streamk_ops()
    ao = op.ao
    ab_dt = cutlass.BFloat16 if dt_norm == "bf16" else cutlass.Float16

    @cute.kernel
    def _streamk_kernel(
        a_addr: cutlass.Uint64,
        b_addr: cutlass.Uint64,
        out_addr: cutlass.Uint64,
        M: cutlass.Uint32,
        N: cutlass.Uint32,
        K: cutlass.Uint32,
        m_tiles: cutlass.Uint32,
        n_tiles: cutlass.Uint32,
        k_blocks: cutlass.Uint32,
        num_ctas: cutlass.Uint32,
    ):
        smem = cutlass.memory.SmemAllocator()
        swz = cute.make_swizzle(3, 3, 3)
        a_lay = cute.make_composed_layout(swz, 0, cute.make_layout((tm, 64, 2), stride=(64, 1, tm * 64)))
        b_lay = cute.make_composed_layout(swz, 0, cute.make_layout((64, 64, 2), stride=(64, 1, 4096)))
        sA = smem.allocate_tensor(ab_dt, a_lay, 128)
        sB = smem.allocate_tensor(ab_dt, b_lay, 128)

        cta_i, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        cta = cutlass.Uint32(cta_i)
        tid = cutlass.Uint32(tid_i)

        total_work = m_tiles * n_tiles * k_blocks
        if (cta < num_ctas) & (total_work > cutlass.Uint32(0)):
            w_chunk = total_work // num_ctas
            w_rem = total_work % num_ctas
            w_min = cutlass.select_(cta < w_rem, cta, w_rem)
            w_lo = cta * w_chunk + w_min
            w_len = w_chunk + cutlass.select_(cta < w_rem, cutlass.Uint32(1), cutlass.Uint32(0))
            w_hi = w_lo + w_len

            if w_lo < w_hi:
                mma_op = warp.MmaF16BF16Op(ab_dt, cutlass.Float32, (16, 8, 16))
                if cutlass.const_expr(tm == 16):
                    tiled_mma = cute.make_tiled_mma(mma_op, cute.make_layout((1, 4, 1)), permutation_mnk=(16, 64, 16))
                else:
                    tiled_mma = cute.make_tiled_mma(mma_op, cute.make_layout((2, 2, 1)), permutation_mnk=(32, 32, 16))
                thr_mma = tiled_mma.get_slice(tid_i)

                atom_a = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), ab_dt)
                copy_a = cute.make_tiled_copy_A(atom_a, tiled_mma)
                thr_a = copy_a.get_slice(tid_i)

                atom_b = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), ab_dt)
                copy_b = cute.make_tiled_copy_B(atom_b, tiled_mma)
                thr_b = copy_b.get_slice(tid_i)

                if cutlass.const_expr(tm == 16):
                    tCrA = cute.make_rmem_tensor(thr_mma.partition_shape_A((16, 16)), ab_dt)
                    tCrB = cute.make_rmem_tensor(thr_mma.partition_shape_B((64, 16)), ab_dt)
                    tCrC = cute.make_rmem_tensor(thr_mma.partition_shape_C((16, 64)), cutlass.Float32)
                    tCrA_kv = thr_a.retile(tCrA)
                    tCrB_kv = thr_b.retile(tCrB)
                else:
                    tCrA = cute.make_rmem_tensor(thr_mma.partition_shape_A((64, 16)), ab_dt)
                    tCrB = cute.make_rmem_tensor(thr_mma.partition_shape_B((32, 16)), ab_dt)
                    c_shape_h = thr_mma.partition_shape_C((64, 32))
                    tCrC0 = cute.make_rmem_tensor(c_shape_h, cutlass.Float32)
                    tCrC1 = cute.make_rmem_tensor(c_shape_h, cutlass.Float32)
                    tCrA_kv = thr_a.retile(tCrA)
                    tCrB_kv = thr_b.retile(tCrB)

                trow = tid >> cutlass.Uint32(3)
                tcol = tid & cutlass.Uint32(7)
                tc_bytes = tcol << cutlass.Uint32(4)
                swz_b = ((trow & cutlass.Uint32(7)) ^ tcol) << cutlass.Uint32(4)
                sa_base0 = op.smem_ptr_u32(sA.iterator) + ((trow << cutlass.Uint32(7)) | swz_b)
                sb_base0 = op.smem_ptr_u32(sB.iterator) + ((trow << cutlass.Uint32(7)) | swz_b)
                k_bytes = cutlass.Uint64(K) << cutlass.Uint64(1)
                n_u64 = cutlass.Uint64(N)
                m_last = M - cutlass.Uint32(1)
                n_last = N - cutlass.Uint32(1)

                w_cur = w_lo
                while w_cur < w_hi:
                    tile_id = w_cur // k_blocks
                    kb0 = w_cur % k_blocks
                    tile_end = (tile_id + cutlass.Uint32(1)) * k_blocks
                    w_seg_end = cutlass.select_(w_hi < tile_end, w_hi, tile_end)
                    kb_end = kb0 + (w_seg_end - w_cur)
                    is_full_tile = (kb0 == cutlass.Uint32(0)) & (kb_end == k_blocks)

                    mb = tile_id // n_tiles
                    nb = tile_id % n_tiles
                    m_start = mb << cutlass.Uint32(m_shift)
                    n_start = nb << cutlass.Uint32(6)

                    if cutlass.const_expr(tm == 16):
                        tCrC.fill(0.0)
                    else:
                        tCrC0.fill(0.0)
                        tCrC1.fill(0.0)

                    def _load_stage(st_u, kb_v, ms, ns):
                        kcol = (cutlass.Uint64(kb_v) << cutlass.Uint64(7)) + cutlass.Uint64(tc_bytes)
                        da = sa_base0 + (st_u << cutlass.Uint32(sa_stage_shift))
                        db = sb_base0 + (st_u << cutlass.Uint32(13))
                        for r_off in cutlass.range_constexpr(0, tm, 16):
                            rg = ms + trow + cutlass.Uint32(r_off)
                            sz = cutlass.select_(rg < M, cutlass.Int32(16), cutlass.Int32(0))
                            rg_s = cutlass.select_(rg < m_last, rg, m_last)
                            ao.cp_async_cg_zfill(
                                da + cutlass.Uint32(r_off * 128),
                                a_addr + cutlass.Uint64(rg_s) * k_bytes + kcol,
                                sz,
                            )
                        for r_off in cutlass.range_constexpr(0, 64, 16):
                            rg = ns + trow + cutlass.Uint32(r_off)
                            sz = cutlass.select_(rg < N, cutlass.Int32(16), cutlass.Int32(0))
                            rg_s = cutlass.select_(rg < n_last, rg, n_last)
                            ao.cp_async_cg_zfill(
                                db + cutlass.Uint32(r_off * 128),
                                b_addr + cutlass.Uint64(rg_s) * k_bytes + kcol,
                                sz,
                            )
                        cute.arch.cp_async_commit_group()

                    def _compute_stage(st_i):
                        tCsA_st = thr_a.partition_S(sA[None, None, st_i])
                        tCsB_st = thr_b.partition_S(sB[None, None, st_i])
                        for k1 in cutlass.range_constexpr(2):
                            for k0 in cutlass.range_constexpr(2):
                                cute.copy(copy_a, tCsA_st[None, None, (k0, k1)], tCrA_kv[None, None, 0])
                                if cutlass.const_expr(tm == 16):
                                    cute.copy(copy_b, tCsB_st[None, None, (k0, k1)], tCrB_kv[None, None, 0])
                                    cute.gemm(tiled_mma, tCrC, tCrA[None, None, 0], tCrB[None, None, 0], tCrC)
                                else:
                                    cute.copy(copy_b, tCsB_st[None, 0, (k0, k1)], tCrB_kv[None, 0, 0])
                                    cute.gemm(tiled_mma, tCrC0, tCrA[None, None, 0], tCrB[None, None, 0], tCrC0)
                                    cute.copy(copy_b, tCsB_st[None, 1, (k0, k1)], tCrB_kv[None, 0, 0])
                                    cute.gemm(tiled_mma, tCrC1, tCrA[None, None, 0], tCrB[None, None, 0], tCrC1)

                    kb = kb0
                    st_u = cutlass.Uint32(0)
                    _load_stage(st_u, kb, m_start, n_start)
                    while kb + cutlass.Uint32(1) < kb_end:
                        next_st = st_u ^ cutlass.Uint32(1)
                        _load_stage(next_st, kb + cutlass.Uint32(1), m_start, n_start)
                        cute.arch.cp_async_wait_group(1)
                        cute.arch.barrier()
                        _compute_stage(cutlass.Int32(st_u))
                        cute.arch.barrier()
                        st_u = next_st
                        kb = kb + cutlass.Uint32(1)

                    cute.arch.cp_async_wait_group(0)
                    cute.arch.barrier()
                    _compute_stage(cutlass.Int32(st_u))

                    # Epilogue: direct st.global.v2.f32 for full tiles; red.global.add.f32 for split boundary tiles.
                    def _write_pair(addr, v0, v1, full):
                        if full:
                            op.st_g_v2_f32(addr, v0, v1)
                        else:
                            op.red_g_add_f32(addr, v0)
                            op.red_g_add_f32(addr + cutlass.Uint64(4), v1)

                    if cutlass.const_expr(tm == 16):
                        tCcC = thr_mma.partition_C(cute.make_identity_tensor((16, 64)))
                        row0 = m_start + cutlass.Uint32(tCcC[(0, 0), 0, 0][0])
                        row1 = m_start + cutlass.Uint32(tCcC[(0, 1), 0, 0][0])
                        pr0 = row0 < M
                        pr1 = row1 < M
                        for j in cutlass.range_constexpr(2):
                            col = n_start + cutlass.Uint32(tCcC[(0, 0), 0, j][1])
                            if col < N:
                                if pr0:
                                    off0 = (cutlass.Uint64(row0) * n_u64 + cutlass.Uint64(col)) << cutlass.Uint64(2)
                                    _write_pair(out_addr + off0, tCrC[(0, 0), 0, j], tCrC[(1, 0), 0, j], is_full_tile)
                                if pr1:
                                    off1 = (cutlass.Uint64(row1) * n_u64 + cutlass.Uint64(col)) << cutlass.Uint64(2)
                                    _write_pair(out_addr + off1, tCrC[(0, 1), 0, j], tCrC[(1, 1), 0, j], is_full_tile)
                    else:
                        tCcC_h = thr_mma.partition_C(cute.make_identity_tensor((64, 32)))
                        for mi in cutlass.range_constexpr(2):
                            row0 = m_start + cutlass.Uint32(tCcC_h[(0, 0), mi, 0][0])
                            row1 = m_start + cutlass.Uint32(tCcC_h[(0, 1), mi, 0][0])
                            pr0 = row0 < M
                            pr1 = row1 < M
                            for j in cutlass.range_constexpr(2):
                                col0 = n_start + cutlass.Uint32(tCcC_h[(0, 0), mi, j][1])
                                col1 = col0 + cutlass.Uint32(32)
                                if col0 < N:
                                    if pr0:
                                        off0 = (cutlass.Uint64(row0) * n_u64 + cutlass.Uint64(col0)) << cutlass.Uint64(2)
                                        _write_pair(out_addr + off0, tCrC0[(0, 0), mi, j], tCrC0[(1, 0), mi, j], is_full_tile)
                                    if pr1:
                                        off1 = (cutlass.Uint64(row1) * n_u64 + cutlass.Uint64(col0)) << cutlass.Uint64(2)
                                        _write_pair(out_addr + off1, tCrC0[(0, 1), mi, j], tCrC0[(1, 1), mi, j], is_full_tile)
                                if col1 < N:
                                    if pr0:
                                        off0 = (cutlass.Uint64(row0) * n_u64 + cutlass.Uint64(col1)) << cutlass.Uint64(2)
                                        _write_pair(out_addr + off0, tCrC1[(0, 0), mi, j], tCrC1[(1, 0), mi, j], is_full_tile)
                                    if pr1:
                                        off1 = (cutlass.Uint64(row1) * n_u64 + cutlass.Uint64(col1)) << cutlass.Uint64(2)
                                        _write_pair(out_addr + off1, tCrC1[(0, 1), mi, j], tCrC1[(1, 1), mi, j], is_full_tile)

                    w_cur = w_seg_end
                    if w_cur < w_hi:
                        cute.arch.barrier()

    @cute.jit
    def _launcher(
        a_addr: cutlass.Uint64,
        b_addr: cutlass.Uint64,
        out_addr: cutlass.Uint64,
        M: cutlass.Uint32,
        N: cutlass.Uint32,
        K: cutlass.Uint32,
        m_tiles: cutlass.Uint32,
        n_tiles: cutlass.Uint32,
        k_blocks: cutlass.Uint32,
        num_ctas: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _streamk_kernel(
            a_addr, b_addr, out_addr, M, N, K, m_tiles, n_tiles, k_blocks, num_ctas
        ).launch(grid=(cutlass.Int32(num_ctas), 1, 1), block=(128, 1, 1), stream=stream)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(tm),
        cutlass.Uint32(64),
        cutlass.Uint32(64),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launcher, fake_args, {"dtype": dt_norm, "tile_m": tm, "deterministic": False}
