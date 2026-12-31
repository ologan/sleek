# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL Layer-2 AOT Blackwell Split-K GEMM & Reduction Kernels (0 B spills).

Implements:
  - ``make_splitk_dense_gemm_kernel(dtype in {"bf16", "f16"}, tile_m in {16, 64}, epilogue, include_fence)``:
    2-stage ``cp.async.cg``-pipelined, XOR-swizzled (``Swizzle(3, 3, 3)``), Blackwell Tensor Core
    ``warp.MmaF16BF16Op((16, 8, 16))`` + ``warp.LdMatrix8x8x16bOp(False, 4)`` Split-K GEMM
    (``BN=64, BK=64``, 128 threads, 20 KiB / 32 KiB SMEM with zero-overhead ``sB`` epilogue reuse)
    supporting ``direct_bf16``, ``direct_f16``, ``direct_f32``, ``partials_f32``, and native 2-D TMA
    reduce-store ``tma_reduce_f32`` (with explicit ``include_fence`` negative-control knob).
  - ``make_splitk_fp8_blockwise_gemm_kernel(tile_m in {16, 64}, epilogue, include_fence)``:
    DeepSeek ``1x128 x 128x128`` FP8 blockwise Split-K GEMM using ``warp.MmaFP8Op((16, 8, 32))``,
    ``Swizzle(3, 4, 3)``, ``BN=64, BK=128``, exact per-128-K-block FP32 scale promotion hidden behind
    Tensor Core MMAs, and the same five epilogue modes + ``include_fence`` control.
  - ``make_splitk_reduce_kernel(out_dtype in {"bfloat16", "float16", "float32"})``:
    strict ascending ``k_split = 0 .. split_k - 1`` deterministic ``v4.f32`` reducer.
  - ``make_f32_to_lowp_kernel(out_dtype in {"bfloat16", "float16"})``:
    vectorized ``v4.f32`` -> ``bfloat16`` / ``float16`` converter.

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
    def ld_g_f32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.f32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v4_f32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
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
    def st_g_v2_b32(addr, v0, v1, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.v2.b32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(v0), cutlass.Uint32(v1)],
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
    def st_g_v4_f32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.v4.f32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
            read_only_args=[
                cutlass.Uint64(addr),
                cutlass.Float32(v0),
                cutlass.Float32(v1),
                cutlass.Float32(v2),
                cutlass.Float32(v3),
            ],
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

    @dsl_user_op
    def pack_f16x2(lo, hi, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b16 h0, h1; cvt.rn.f16.f32 h0, {$r0}; cvt.rn.f16.f32 h1, {$r1}; mov.b32 {$w0}, {h0, h1}; }",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Float32(lo), cutlass.Float32(hi)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    ns.smem_ptr_u32 = smem_ptr_u32
    ns.ld_g_f32 = ld_g_f32
    ns.ld_g_v4_f32 = ld_g_v4_f32
    ns.st_g_b32 = st_g_b32
    ns.st_g_v2_b32 = st_g_v2_b32
    ns.st_g_v2_f32 = st_g_v2_f32
    ns.st_g_v4_f32 = st_g_v4_f32
    ns.cp_async_cg_16 = cp_async_cg_16
    ns.pack_bf16x2 = pack_bf16x2
    ns.pack_f16x2 = pack_f16x2

    _OPS_CACHE = ns
    return ns


# ---------------------------------------------------------------------------
# 1. Split-K Dense BF16 / FP16 GEMM (m16n8k16, BN=64, BK=64, 128 Threads)
# ---------------------------------------------------------------------------


def make_splitk_dense_gemm_kernel(
    dtype: str = "bf16",
    tile_m: int = 16,
    epilogue: str = "partials_f32",
    include_fence: bool = True,
    pdl: bool = False,
):
    """Build ``@cute.jit`` factory for 2-stage ``cp.async`` XOR-swizzled Split-K BF16/FP16 GEMM."""
    dt_norm = str(dtype).strip().lower()
    if dt_norm in ("bf16", "bfloat16"):
        dt_norm = "bf16"
    elif dt_norm in ("f16", "fp16", "float16"):
        dt_norm = "f16"
    else:
        raise ValueError(f"make_splitk_dense_gemm_kernel: dtype must be 'bf16' or 'f16', got {dtype!r}")

    tm = int(tile_m)
    if tm not in (16, 64):
        raise ValueError(f"make_splitk_dense_gemm_kernel: tile_m must be 16 or 64, got {tile_m!r}")

    epi = str(epilogue).strip().lower()
    if epi not in ("direct_bf16", "direct_f16", "direct_f32", "partials_f32", "tma_reduce_f32"):
        raise ValueError(f"make_splitk_dense_gemm_kernel: unsupported epilogue {epilogue!r}")

    fence_on = bool(include_fence)
    is_tma = epi == "tma_reduce_f32"
    use_pdl = bool(pdl)
    if use_pdl and is_tma:
        raise ValueError("make_splitk_dense_gemm_kernel: pdl=True is not supported with epilogue='tma_reduce_f32'")
    is_partials = epi == "partials_f32"
    is_bf16_out = epi == "direct_bf16"
    is_f16_out = epi == "direct_f16"
    is_lowp_out = is_bf16_out or is_f16_out
    out_elem_shift = 1 if is_lowp_out else 2
    m_shift = 4 if tm == 16 else 6
    sa_stage_shift = 11 if tm == 16 else 13  # 2048 B (tm=16) or 8192 B (tm=64)
    box_m = 16 if tm == 16 else 32

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import cpasync, warp

    op = _ops()
    ao = op.ao
    ab_dt = cutlass.BFloat16 if dt_norm == "bf16" else cutlass.Float16

    @cute.jit
    def _gemm_body(a_ptr, b_ptr, out_ptr, tma_atom, mOut, M, N, K, k_blocks, split_k):
        smem = cutlass.memory.SmemAllocator()
        swz = cute.make_swizzle(3, 3, 3)
        a_lay = cute.make_composed_layout(swz, 0, cute.make_layout((tm, 64, 2), stride=(64, 1, tm * 64)))
        b_lay = cute.make_composed_layout(swz, 0, cute.make_layout((64, 64, 2), stride=(64, 1, 4096)))
        sA = smem.allocate_tensor(ab_dt, a_lay, 128)
        sB = smem.allocate_tensor(ab_dt, b_lay, 128)

        mb_i, nb_i, ks_i = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        mb = cutlass.Uint32(mb_i)
        nb = cutlass.Uint32(nb_i)
        ks = cutlass.Uint32(ks_i)
        tid = cutlass.Uint32(tid_i)
        warp_id = tid >> cutlass.Uint32(5)

        m_start = mb << cutlass.Uint32(m_shift)
        n_start = nb << cutlass.Uint32(6)
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()
        if (m_start < M) & (n_start < N):
            # Balanced ascending K-block split [kb0, kb_end)
            kb0 = cutlass.Uint32(0)
            kb_end = cutlass.Uint32(0)
            if split_k > cutlass.Uint32(0):
                kchunk = k_blocks // split_k
                krem = k_blocks % split_k
                kmin = cutlass.select_(ks < krem, ks, krem)
                kb0 = ks * kchunk + kmin
                klen = kchunk + cutlass.select_(ks < krem, cutlass.Uint32(1), cutlass.Uint32(0))
                kb_end = kb0 + klen

            has_work = kb0 < kb_end
            run_epilogue = has_work if cutlass.const_expr(is_tma) else cutlass.Boolean(True)

            if run_epilogue:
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
                    tCrC = cute.make_rmem_tensor(thr_mma.partition_shape_C((16, 64)), cutlass.Float32)
                    tCrC.fill(0.0)
                else:
                    c_shape_h = thr_mma.partition_shape_C((64, 32))
                    tCrC0 = cute.make_rmem_tensor(c_shape_h, cutlass.Float32)
                    tCrC1 = cute.make_rmem_tensor(c_shape_h, cutlass.Float32)
                    tCrC0.fill(0.0)
                    tCrC1.fill(0.0)

                if has_work:
                    m_last = M - cutlass.Uint32(1)
                    n_last = N - cutlass.Uint32(1)
                    k_bytes = cutlass.Uint64(K) << cutlass.Uint64(1)

                    trow = tid >> cutlass.Uint32(3)
                    tchunk = tid & cutlass.Uint32(7)
                    tc_bytes = tchunk << cutlass.Uint32(4)
                    swz_chunk = tchunk ^ (trow & cutlass.Uint32(7))
                    smem_t0 = (trow << cutlass.Uint32(7)) + (swz_chunk << cutlass.Uint32(4))
                    sa_base0 = op.smem_ptr_u32(sA.iterator) + smem_t0
                    sb_base0 = op.smem_ptr_u32(sB.iterator) + smem_t0

                    tCrA_k = cute.make_rmem_tensor(thr_mma.partition_shape_A((tm, 16)), ab_dt)
                    tCrB_k = cute.make_rmem_tensor(
                        thr_mma.partition_shape_B((64 if tm == 16 else 32, 16)), ab_dt
                    )
                    tCrA_kv = thr_a.retile(tCrA_k)
                    tCrB_kv = thr_b.retile(tCrB_k)

                    def _load_stage(st_u, kb_v):
                        kcol = (cutlass.Uint64(kb_v) << cutlass.Uint64(7)) + cutlass.Uint64(tc_bytes)
                        da = sa_base0 + (st_u << cutlass.Uint32(sa_stage_shift))
                        db = sb_base0 + (st_u << cutlass.Uint32(13))
                        for r_off in cutlass.range_constexpr(0, tm, 16):
                            rg = m_start + trow + cutlass.Uint32(r_off)
                            sz = cutlass.select_(rg < M, cutlass.Int32(16), cutlass.Int32(0))
                            rg_s = cutlass.select_(rg < m_last, rg, m_last)
                            ao.cp_async_cg_zfill(
                                da + cutlass.Uint32(r_off * 128),
                                a_ptr + cutlass.Uint64(rg_s) * k_bytes + kcol,
                                sz,
                            )
                        for r_off in cutlass.range_constexpr(0, 64, 16):
                            rg = n_start + trow + cutlass.Uint32(r_off)
                            sz = cutlass.select_(rg < N, cutlass.Int32(16), cutlass.Int32(0))
                            rg_s = cutlass.select_(rg < n_last, rg, n_last)
                            ao.cp_async_cg_zfill(
                                db + cutlass.Uint32(r_off * 128),
                                b_ptr + cutlass.Uint64(rg_s) * k_bytes + kcol,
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
                                    cute.gemm(tiled_mma, tCrC, tCrA_k[None, None, 0], tCrB_k[None, None, 0], tCrC)
                                else:
                                    cute.copy(copy_b, tCsB_st[None, 0, (k0, k1)], tCrB_kv[None, 0, 0])
                                    cute.gemm(tiled_mma, tCrC0, tCrA_k[None, None, 0], tCrB_k[None, None, 0], tCrC0)
                                    cute.copy(copy_b, tCsB_st[None, 1, (k0, k1)], tCrB_kv[None, 0, 0])
                                    cute.gemm(tiled_mma, tCrC1, tCrA_k[None, None, 0], tCrB_k[None, None, 0], tCrC1)

                    kb = kb0
                    st_u = cutlass.Uint32(0)
                    _load_stage(st_u, kb)
                    while kb + cutlass.Uint32(1) < kb_end:
                        next_st = st_u ^ cutlass.Uint32(1)
                        _load_stage(next_st, kb + cutlass.Uint32(1))
                        cute.arch.cp_async_wait_group(1)
                        cute.arch.barrier()
                        _compute_stage(cutlass.Int32(st_u))
                        cute.arch.barrier()
                        st_u = next_st
                        kb = kb + cutlass.Uint32(1)

                    cute.arch.cp_async_wait_group(0)
                    cute.arch.barrier()
                    _compute_stage(cutlass.Int32(st_u))

                # Epilogue: 2-D TMA reduce-store OR coalesced global stores
                if cutlass.const_expr(is_tma):
                    # Reuse 16 KiB sB as [tile_m, 64] FP32 TMA staging buffer (0 extra SMEM bytes!)
                    cute.arch.barrier()
                    sEpi = cute.make_tensor(
                        cute.recast_ptr(sB.iterator, dtype=cutlass.Float32),
                        cute.make_layout((tm, 64), stride=(64, 1)),
                    )
                    if cutlass.const_expr(tm == 16):
                        tCcC = thr_mma.partition_C(cute.make_identity_tensor((16, 64)))
                        r0_loc = cutlass.Int32(tCcC[(0, 0), 0, 0][0])
                        r1_loc = cutlass.Int32(tCcC[(0, 1), 0, 0][0])
                        pr0 = (m_start + cutlass.Uint32(r0_loc)) < M
                        pr1 = (m_start + cutlass.Uint32(r1_loc)) < M
                        for j in cutlass.range_constexpr(2):
                            c_loc = cutlass.Int32(tCcC[(0, 0), 0, j][1])
                            pc = (n_start + cutlass.Uint32(c_loc)) < N
                            sEpi[r0_loc, c_loc] = cutlass.select_(pr0 & pc, tCrC[(0, 0), 0, j], cutlass.Float32(0.0))
                            sEpi[r0_loc, c_loc + cutlass.Int32(1)] = cutlass.select_(pr0 & pc, tCrC[(1, 0), 0, j], cutlass.Float32(0.0))
                            sEpi[r1_loc, c_loc] = cutlass.select_(pr1 & pc, tCrC[(0, 1), 0, j], cutlass.Float32(0.0))
                            sEpi[r1_loc, c_loc + cutlass.Int32(1)] = cutlass.select_(pr1 & pc, tCrC[(1, 1), 0, j], cutlass.Float32(0.0))
                    else:
                        tCcC_h = thr_mma.partition_C(cute.make_identity_tensor((64, 32)))
                        for mi in cutlass.range_constexpr(2):
                            r0_loc = cutlass.Int32(tCcC_h[(0, 0), mi, 0][0])
                            r1_loc = cutlass.Int32(tCcC_h[(0, 1), mi, 0][0])
                            pr0 = (m_start + cutlass.Uint32(r0_loc)) < M
                            pr1 = (m_start + cutlass.Uint32(r1_loc)) < M
                            for j in cutlass.range_constexpr(2):
                                c0_loc = cutlass.Int32(tCcC_h[(0, 0), mi, j][1])
                                pc0 = (n_start + cutlass.Uint32(c0_loc)) < N
                                sEpi[r0_loc, c0_loc] = cutlass.select_(pr0 & pc0, tCrC0[(0, 0), mi, j], cutlass.Float32(0.0))
                                sEpi[r0_loc, c0_loc + cutlass.Int32(1)] = cutlass.select_(pr0 & pc0, tCrC0[(1, 0), mi, j], cutlass.Float32(0.0))
                                sEpi[r1_loc, c0_loc] = cutlass.select_(pr1 & pc0, tCrC0[(0, 1), mi, j], cutlass.Float32(0.0))
                                sEpi[r1_loc, c0_loc + cutlass.Int32(1)] = cutlass.select_(pr1 & pc0, tCrC0[(1, 1), mi, j], cutlass.Float32(0.0))

                                c1_loc = c0_loc + cutlass.Int32(32)
                                pc1 = (n_start + cutlass.Uint32(c1_loc)) < N
                                sEpi[r0_loc, c1_loc] = cutlass.select_(pr0 & pc1, tCrC1[(0, 0), mi, j], cutlass.Float32(0.0))
                                sEpi[r0_loc, c1_loc + cutlass.Int32(1)] = cutlass.select_(pr0 & pc1, tCrC1[(1, 0), mi, j], cutlass.Float32(0.0))
                                sEpi[r1_loc, c1_loc] = cutlass.select_(pr1 & pc1, tCrC1[(0, 1), mi, j], cutlass.Float32(0.0))
                                sEpi[r1_loc, c1_loc + cutlass.Int32(1)] = cutlass.select_(pr1 & pc1, tCrC1[(1, 1), mi, j], cutlass.Float32(0.0))

                    cute.arch.barrier()
                    if cutlass.const_expr(fence_on):
                        cute.arch.fence_proxy("async.shared", space="cta")

                    # Native CopyReduceBulkTensorTileS2GOp emits its own elect.sync -> warp 0 only!
                    if warp_id == cutlass.Uint32(0):
                        if cutlass.const_expr(tm == 16):
                            gOut0 = cute.local_tile(mOut, (16, 64), (mb_i, nb_i))
                            tS0, tG0 = cpasync.tma_partition(
                                tma_atom, 0, cute.make_layout(1),
                                cute.group_modes(sEpi, 0, 2), cute.group_modes(gOut0, 0, 2),
                            )
                            cute.copy(tma_atom, tS0, tG0)
                        else:
                            sEpi0 = cute.local_tile(sEpi, (32, 64), (0, 0))
                            gOut0 = cute.local_tile(mOut, (32, 64), (mb_i * cutlass.Int32(2), nb_i))
                            tS0, tG0 = cpasync.tma_partition(
                                tma_atom, 0, cute.make_layout(1),
                                cute.group_modes(sEpi0, 0, 2), cute.group_modes(gOut0, 0, 2),
                            )
                            cute.copy(tma_atom, tS0, tG0)
                            if (m_start + cutlass.Uint32(32)) < M:
                                sEpi1 = cute.local_tile(sEpi, (32, 64), (1, 0))
                                gOut1 = cute.local_tile(mOut, (32, 64), (mb_i * cutlass.Int32(2) + cutlass.Int32(1), nb_i))
                                tS1, tG1 = cpasync.tma_partition(
                                    tma_atom, 0, cute.make_layout(1),
                                    cute.group_modes(sEpi1, 0, 2), cute.group_modes(gOut1, 0, 2),
                                )
                                cute.copy(tma_atom, tS1, tG1)
                        cute.arch.cp_async_bulk_commit_group()
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                    cute.arch.barrier()
                else:
                    n_u64 = cutlass.Uint64(N)
                    c_base = out_ptr
                    if cutlass.const_expr(is_partials):
                        c_base = c_base + ((cutlass.Uint64(ks) * cutlass.Uint64(M) * n_u64) << cutlass.Uint64(2))

                    def _store_pair(addr, v0, v1):
                        if cutlass.const_expr(is_bf16_out):
                            op.st_g_b32(addr, op.pack_bf16x2(v0, v1))
                        elif cutlass.const_expr(is_f16_out):
                            op.st_g_b32(addr, op.pack_f16x2(v0, v1))
                        else:
                            op.st_g_v2_f32(addr, v0, v1)

                    if cutlass.const_expr(tm == 16):
                        tCcC = thr_mma.partition_C(cute.make_identity_tensor((16, 64)))
                        row0 = m_start + cutlass.Uint32(tCcC[(0, 0), 0, 0][0])
                        row1 = m_start + cutlass.Uint32(tCcC[(0, 1), 0, 0][0])
                        pr0 = row0 < M
                        pr1 = row1 < M
                        r0_ptr = c_base + ((cutlass.Uint64(row0) * n_u64 + cutlass.Uint64(n_start)) << cutlass.Uint64(out_elem_shift))
                        r1_ptr = c_base + ((cutlass.Uint64(row1) * n_u64 + cutlass.Uint64(n_start)) << cutlass.Uint64(out_elem_shift))
                        for j in cutlass.range_constexpr(2):
                            c_loc = cutlass.Uint32(tCcC[(0, 0), 0, j][1])
                            pc = (n_start + c_loc) < N
                            boff = cutlass.Uint64(c_loc) << cutlass.Uint64(out_elem_shift)
                            if pr0 & pc:
                                _store_pair(r0_ptr + boff, tCrC[(0, 0), 0, j], tCrC[(1, 0), 0, j])
                            if pr1 & pc:
                                _store_pair(r1_ptr + boff, tCrC[(0, 1), 0, j], tCrC[(1, 1), 0, j])
                    else:
                        tCcC_h = thr_mma.partition_C(cute.make_identity_tensor((64, 32)))
                        for mi in cutlass.range_constexpr(2):
                            row0 = m_start + cutlass.Uint32(tCcC_h[(0, 0), mi, 0][0])
                            row1 = m_start + cutlass.Uint32(tCcC_h[(0, 1), mi, 0][0])
                            pr0 = row0 < M
                            pr1 = row1 < M
                            r0_ptr = c_base + ((cutlass.Uint64(row0) * n_u64 + cutlass.Uint64(n_start)) << cutlass.Uint64(out_elem_shift))
                            r1_ptr = c_base + ((cutlass.Uint64(row1) * n_u64 + cutlass.Uint64(n_start)) << cutlass.Uint64(out_elem_shift))
                            for j in cutlass.range_constexpr(2):
                                c0 = cutlass.Uint32(tCcC_h[(0, 0), mi, j][1])
                                pc0 = (n_start + c0) < N
                                b0 = cutlass.Uint64(c0) << cutlass.Uint64(out_elem_shift)
                                if pr0 & pc0:
                                    _store_pair(r0_ptr + b0, tCrC0[(0, 0), mi, j], tCrC0[(1, 0), mi, j])
                                if pr1 & pc0:
                                    _store_pair(r1_ptr + b0, tCrC0[(0, 1), mi, j], tCrC0[(1, 1), mi, j])

                                c1 = c0 + cutlass.Uint32(32)
                                pc1 = (n_start + c1) < N
                                b1 = cutlass.Uint64(c1) << cutlass.Uint64(out_elem_shift)
                                if pr0 & pc1:
                                    _store_pair(r0_ptr + b1, tCrC1[(0, 0), mi, j], tCrC1[(1, 0), mi, j])
                                if pr1 & pc1:
                                    _store_pair(r1_ptr + b1, tCrC1[(0, 1), mi, j], tCrC1[(1, 1), mi, j])
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    if is_tma:
        @cute.kernel
        def _splitk_dense_tma_kernel(
            a_ptr: cutlass.Uint64,
            b_ptr: cutlass.Uint64,
            tma_atom: cute.CopyAtom,
            mOut: cute.Tensor,
            M: cutlass.Uint32,
            N: cutlass.Uint32,
            K: cutlass.Uint32,
            k_blocks: cutlass.Uint32,
            split_k: cutlass.Uint32,
        ):
            _gemm_body(a_ptr, b_ptr, cutlass.Uint64(0), tma_atom, mOut, M, N, K, k_blocks, split_k)

        @cute.jit
        def _launch_tma(
            a_ptr: cutlass.Uint64,
            b_ptr: cutlass.Uint64,
            mOut: cute.Tensor,
            M: cutlass.Uint32,
            N: cutlass.Uint32,
            K: cutlass.Uint32,
            k_blocks: cutlass.Uint32,
            split_k: cutlass.Uint32,
            grid_x: cutlass.Int32,
            grid_y: cutlass.Int32,
            grid_z: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            tma_op = cpasync.CopyReduceBulkTensorTileS2GOp(cpasync.ReductionKind.ADD)
            s_lay = cute.make_layout((box_m, 64), stride=(64, 1))
            tma_atom, tma_tensor = cpasync.make_tiled_tma_atom(tma_op, mOut, s_lay, (box_m, 64))
            _splitk_dense_tma_kernel(
                a_ptr, b_ptr, tma_atom, tma_tensor, M, N, K, k_blocks, split_k
            ).launch(grid=(grid_x, grid_y, grid_z), block=(128, 1, 1), stream=stream)

        m_sym = cute.sym_int()
        n_sym = cute.sym_int(divisibility=16)
        fake_out = cute.runtime.make_fake_compact_tensor(
            cutlass.Float32, (m_sym, n_sym), stride_order=(1, 0), assumed_align=16
        )
        fake_args = (
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            fake_out,
            cutlass.Uint32(tm),
            cutlass.Uint32(64),
            cutlass.Uint32(64),
            cutlass.Uint32(1),
            cutlass.Uint32(1),
            cutlass.Int32(1),
            cutlass.Int32(1),
            cutlass.Int32(1),
            cuda_driver.CUstream(0),
        )
        return _launch_tma, fake_args, {"dtype": dt_norm, "tile_m": tm, "epilogue": epi, "include_fence": fence_on, "pdl": False}

    @cute.kernel
    def _splitk_dense_kernel(
        a_ptr: cutlass.Uint64,
        b_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        N: cutlass.Uint32,
        K: cutlass.Uint32,
        k_blocks: cutlass.Uint32,
        split_k: cutlass.Uint32,
    ):
        _gemm_body(a_ptr, b_ptr, out_ptr, None, None, M, N, K, k_blocks, split_k)

    @cute.jit
    def _launch(
        a_ptr: cutlass.Uint64,
        b_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        N: cutlass.Uint32,
        K: cutlass.Uint32,
        k_blocks: cutlass.Uint32,
        split_k: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        grid_z: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _splitk_dense_kernel(a_ptr, b_ptr, out_ptr, M, N, K, k_blocks, split_k).launch(
            grid=(grid_x, grid_y, grid_z), block=(128, 1, 1), stream=stream, use_pdl=use_pdl
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(tm),
        cutlass.Uint32(64),
        cutlass.Uint32(64),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"dtype": dt_norm, "tile_m": tm, "epilogue": epi, "include_fence": fence_on, "pdl": use_pdl}


# ---------------------------------------------------------------------------
# 2. Split-K DeepSeek 1x128 x 128x128 FP8 Blockwise GEMM (m16n8k32, BN=64, BK=128)
# ---------------------------------------------------------------------------


def make_splitk_fp8_blockwise_gemm_kernel(
    tile_m: int = 16,
    epilogue: str = "partials_f32",
    include_fence: bool = True,
):
    """Build ``@cute.jit`` factory for 2-stage ``cp.async`` XOR-swizzled FP8 Blockwise Split-K GEMM."""
    tm = int(tile_m)
    if tm not in (16, 64):
        raise ValueError(f"make_splitk_fp8_blockwise_gemm_kernel: tile_m must be 16 or 64, got {tile_m!r}")

    epi = str(epilogue).strip().lower()
    if epi not in ("direct_bf16", "direct_f32", "partials_f32", "tma_reduce_f32"):
        raise ValueError(f"make_splitk_fp8_blockwise_gemm_kernel: unsupported epilogue {epilogue!r}")

    fence_on = bool(include_fence)
    is_tma = epi == "tma_reduce_f32"
    is_partials = epi == "partials_f32"
    is_bf16_out = epi == "direct_bf16"
    out_elem_shift = 1 if is_bf16_out else 2
    m_shift = 4 if tm == 16 else 6
    sa_stage_shift = 11 if tm == 16 else 13  # 2048 B (tm=16) or 8192 B (tm=64)
    box_m = 16 if tm == 16 else 32
    n_acc_regs = 8 if tm == 16 else 32

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import cpasync, warp

    op = _ops()
    ao = op.ao

    @cute.jit
    def _fp8_body(a_ptr, sa_ptr, b_ptr, sb_ptr, out_ptr, tma_atom, mOut, M, N, K, k_blocks, split_k):
        smem = cutlass.memory.SmemAllocator()
        swz = cute.make_swizzle(3, 4, 3)
        a_lay = cute.make_composed_layout(swz, 0, cute.make_layout((tm, 128, 2), stride=(128, 1, tm * 128)))
        b_lay = cute.make_composed_layout(swz, 0, cute.make_layout((64, 128, 2), stride=(128, 1, 8192)))
        sA = smem.allocate_tensor(cutlass.Float8E4M3FN, a_lay, 128)
        sB = smem.allocate_tensor(cutlass.Float8E4M3FN, b_lay, 128)

        mb_i, nb_i, ks_i = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        mb = cutlass.Uint32(mb_i)
        nb = cutlass.Uint32(nb_i)
        ks = cutlass.Uint32(ks_i)
        tid = cutlass.Uint32(tid_i)
        warp_id = tid >> cutlass.Uint32(5)

        m_start = mb << cutlass.Uint32(m_shift)
        n_start = nb << cutlass.Uint32(6)
        if (m_start < M) & (n_start < N):
            kb0 = cutlass.Uint32(0)
            kb_end = cutlass.Uint32(0)
            if split_k > cutlass.Uint32(0):
                kchunk = k_blocks // split_k
                krem = k_blocks % split_k
                kmin = cutlass.select_(ks < krem, ks, krem)
                kb0 = ks * kchunk + kmin
                klen = kchunk + cutlass.select_(ks < krem, cutlass.Uint32(1), cutlass.Uint32(0))
                kb_end = kb0 + klen

            has_work = kb0 < kb_end
            run_epilogue = has_work if cutlass.const_expr(is_tma) else cutlass.Boolean(True)

            if run_epilogue:
                mma_op = warp.MmaFP8Op(cutlass.Float8E4M3FN, cutlass.Float32, (16, 8, 32))
                if cutlass.const_expr(tm == 16):
                    tiled_mma = cute.make_tiled_mma(mma_op, cute.make_layout((1, 4, 1)), permutation_mnk=(16, 64, 32))
                else:
                    tiled_mma = cute.make_tiled_mma(mma_op, cute.make_layout((2, 2, 1)), permutation_mnk=(32, 32, 32))
                thr_mma = tiled_mma.get_slice(tid_i)

                atom_a = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), cutlass.Float8E4M3FN)
                copy_a = cute.make_tiled_copy_A(atom_a, tiled_mma)
                thr_a = copy_a.get_slice(tid_i)

                atom_b = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), cutlass.Float8E4M3FN)
                copy_b = cute.make_tiled_copy_B(atom_b, tiled_mma)
                thr_b = copy_b.get_slice(tid_i)

                # Scalar SSA outer accumulators (avoids MLIR v2.f32 .b64 unpack bloat)
                out_acc = [cutlass.Float32(0.0) for _ in range(n_acc_regs)]

                if has_work:
                    m_last = M - cutlass.Uint32(1)
                    k_u64 = cutlass.Uint64(K)
                    kbn_u64 = cutlass.Uint64(k_blocks)

                    trow = tid >> cutlass.Uint32(3)
                    tchunk = tid & cutlass.Uint32(7)
                    tc_bytes = tchunk << cutlass.Uint32(4)
                    swz_chunk = tchunk ^ (trow & cutlass.Uint32(7))
                    smem_t0 = (trow << cutlass.Uint32(7)) + (swz_chunk << cutlass.Uint32(4))
                    sa_base0 = op.smem_ptr_u32(sA.iterator) + smem_t0
                    sb_base0 = op.smem_ptr_u32(sB.iterator) + smem_t0

                    tCrA_k = cute.make_rmem_tensor(thr_mma.partition_shape_A((tm, 32)), cutlass.Float8E4M3FN)
                    tCrB_k = cute.make_rmem_tensor(
                        thr_mma.partition_shape_B((64 if tm == 16 else 32, 32)), cutlass.Float8E4M3FN
                    )
                    tCrA_kv = thr_a.retile(tCrA_k)
                    tCrB_kv = thr_b.retile(tCrB_k)

                    c_in_shape = (
                        thr_mma.partition_shape_C((16, 64))
                        if cutlass.const_expr(tm == 16)
                        else thr_mma.partition_shape_C((64, 32))
                    )
                    tCrC_in = cute.make_rmem_tensor(c_in_shape, cutlass.Float32)

                    sb_row = nb >> cutlass.Uint32(1)
                    if cutlass.const_expr(tm == 16):
                        tCcC = thr_mma.partition_C(cute.make_identity_tensor((16, 64)))
                        row00 = m_start + cutlass.Uint32(tCcC[(0, 0), 0, 0][0])
                        row01 = m_start + cutlass.Uint32(tCcC[(0, 1), 0, 0][0])
                        p_r00 = row00 < M
                        p_r01 = row01 < M
                    else:
                        tCcC_h = thr_mma.partition_C(cute.make_identity_tensor((64, 32)))
                        row00 = m_start + cutlass.Uint32(tCcC_h[(0, 0), 0, 0][0])
                        row01 = m_start + cutlass.Uint32(tCcC_h[(0, 1), 0, 0][0])
                        row10 = m_start + cutlass.Uint32(tCcC_h[(0, 0), 1, 0][0])
                        row11 = m_start + cutlass.Uint32(tCcC_h[(0, 1), 1, 0][0])
                        p_r00 = row00 < M
                        p_r01 = row01 < M
                        p_r10 = row10 < M
                        p_r11 = row11 < M

                    def _load_stage(st_u, kb_v):
                        kcol = (cutlass.Uint64(kb_v) << cutlass.Uint64(7)) + cutlass.Uint64(tc_bytes)
                        da = sa_base0 + (st_u << cutlass.Uint32(sa_stage_shift))
                        db = sb_base0 + (st_u << cutlass.Uint32(13))
                        for r_off in cutlass.range_constexpr(0, tm, 16):
                            rg = m_start + trow + cutlass.Uint32(r_off)
                            sz = cutlass.select_(rg < M, cutlass.Int32(16), cutlass.Int32(0))
                            rg_s = cutlass.select_(rg < m_last, rg, m_last)
                            ao.cp_async_cg_zfill(
                                da + cutlass.Uint32(r_off * 128),
                                a_ptr + cutlass.Uint64(rg_s) * k_u64 + kcol,
                                sz,
                            )
                        for r_off in cutlass.range_constexpr(0, 64, 16):
                            op.cp_async_cg_16(
                                db + cutlass.Uint32(r_off * 128),
                                b_ptr + cutlass.Uint64(n_start + trow + cutlass.Uint32(r_off)) * k_u64 + kcol,
                            )
                        cute.arch.cp_async_commit_group()

                    def _compute_stage(st_i, kb_v):
                        tCsA_st = thr_a.partition_S(sA[None, None, st_i])
                        tCsB_st = thr_b.partition_S(sB[None, None, st_i])

                        # Issue GMEM FP32 scale loads BEFORE MMAs, deferring mul.f32 until AFTER MMAs
                        kb_u64 = cutlass.Uint64(kb_v)
                        f_sb = op.ld_g_f32(sb_ptr + ((cutlass.Uint64(sb_row) * kbn_u64 + kb_u64) << cutlass.Uint64(2)))
                        f_sa00 = cutlass.Float32(0.0)
                        f_sa01 = cutlass.Float32(0.0)
                        if p_r00:
                            f_sa00 = op.ld_g_f32(sa_ptr + ((cutlass.Uint64(row00) * kbn_u64 + kb_u64) << cutlass.Uint64(2)))
                        if p_r01:
                            f_sa01 = op.ld_g_f32(sa_ptr + ((cutlass.Uint64(row01) * kbn_u64 + kb_u64) << cutlass.Uint64(2)))

                        if cutlass.const_expr(tm == 16):
                            tCrC_in.fill(0.0)
                            for k1 in cutlass.range_constexpr(2):
                                for k0 in cutlass.range_constexpr(2):
                                    cute.copy(copy_a, tCsA_st[None, None, (k0, k1)], tCrA_kv[None, None, 0])
                                    cute.copy(copy_b, tCsB_st[None, None, (k0, k1)], tCrB_kv[None, None, 0])
                                    cute.gemm(tiled_mma, tCrC_in, tCrA_k[None, None, 0], tCrB_k[None, None, 0], tCrC_in)
                            f_s0 = f_sa00 * f_sb
                            f_s1 = f_sa01 * f_sb
                            for j in cutlass.range_constexpr(2):
                                b_idx = j * 4
                                out_acc[b_idx + 0] = out_acc[b_idx + 0] + tCrC_in[(0, 0), 0, j] * f_s0
                                out_acc[b_idx + 1] = out_acc[b_idx + 1] + tCrC_in[(1, 0), 0, j] * f_s0
                                out_acc[b_idx + 2] = out_acc[b_idx + 2] + tCrC_in[(0, 1), 0, j] * f_s1
                                out_acc[b_idx + 3] = out_acc[b_idx + 3] + tCrC_in[(1, 1), 0, j] * f_s1
                        else:
                            f_sa10 = cutlass.Float32(0.0)
                            f_sa11 = cutlass.Float32(0.0)
                            if p_r10:
                                f_sa10 = op.ld_g_f32(sa_ptr + ((cutlass.Uint64(row10) * kbn_u64 + kb_u64) << cutlass.Uint64(2)))
                            if p_r11:
                                f_sa11 = op.ld_g_f32(sa_ptr + ((cutlass.Uint64(row11) * kbn_u64 + kb_u64) << cutlass.Uint64(2)))

                            # N-half 0 (N = 0..31): 16 MMAs hide GMEM scale loads
                            tCrC_in.fill(0.0)
                            for k1 in cutlass.range_constexpr(2):
                                for k0 in cutlass.range_constexpr(2):
                                    cute.copy(copy_a, tCsA_st[None, None, (k0, k1)], tCrA_kv[None, None, 0])
                                    cute.copy(copy_b, tCsB_st[None, 0, (k0, k1)], tCrB_kv[None, 0, 0])
                                    cute.gemm(tiled_mma, tCrC_in, tCrA_k[None, None, 0], tCrB_k[None, None, 0], tCrC_in)

                            f_s00 = f_sa00 * f_sb
                            f_s01 = f_sa01 * f_sb
                            f_s10 = f_sa10 * f_sb
                            f_s11 = f_sa11 * f_sb
                            for j in cutlass.range_constexpr(2):
                                b0 = j * 4
                                out_acc[b0 + 0] = out_acc[b0 + 0] + tCrC_in[(0, 0), 0, j] * f_s00
                                out_acc[b0 + 1] = out_acc[b0 + 1] + tCrC_in[(1, 0), 0, j] * f_s00
                                out_acc[b0 + 2] = out_acc[b0 + 2] + tCrC_in[(0, 1), 0, j] * f_s01
                                out_acc[b0 + 3] = out_acc[b0 + 3] + tCrC_in[(1, 1), 0, j] * f_s01
                                b1 = (4 + j) * 4
                                out_acc[b1 + 0] = out_acc[b1 + 0] + tCrC_in[(0, 0), 1, j] * f_s10
                                out_acc[b1 + 1] = out_acc[b1 + 1] + tCrC_in[(1, 0), 1, j] * f_s10
                                out_acc[b1 + 2] = out_acc[b1 + 2] + tCrC_in[(0, 1), 1, j] * f_s11
                                out_acc[b1 + 3] = out_acc[b1 + 3] + tCrC_in[(1, 1), 1, j] * f_s11

                            # N-half 1 (N = 32..63): reuse 16-reg tCrC_in
                            tCrC_in.fill(0.0)
                            for k1 in cutlass.range_constexpr(2):
                                for k0 in cutlass.range_constexpr(2):
                                    cute.copy(copy_a, tCsA_st[None, None, (k0, k1)], tCrA_kv[None, None, 0])
                                    cute.copy(copy_b, tCsB_st[None, 1, (k0, k1)], tCrB_kv[None, 0, 0])
                                    cute.gemm(tiled_mma, tCrC_in, tCrA_k[None, None, 0], tCrB_k[None, None, 0], tCrC_in)

                            for j in cutlass.range_constexpr(2):
                                b0 = (2 + j) * 4
                                out_acc[b0 + 0] = out_acc[b0 + 0] + tCrC_in[(0, 0), 0, j] * f_s00
                                out_acc[b0 + 1] = out_acc[b0 + 1] + tCrC_in[(1, 0), 0, j] * f_s00
                                out_acc[b0 + 2] = out_acc[b0 + 2] + tCrC_in[(0, 1), 0, j] * f_s01
                                out_acc[b0 + 3] = out_acc[b0 + 3] + tCrC_in[(1, 1), 0, j] * f_s01
                                b1 = (6 + j) * 4
                                out_acc[b1 + 0] = out_acc[b1 + 0] + tCrC_in[(0, 0), 1, j] * f_s10
                                out_acc[b1 + 1] = out_acc[b1 + 1] + tCrC_in[(1, 0), 1, j] * f_s10
                                out_acc[b1 + 2] = out_acc[b1 + 2] + tCrC_in[(0, 1), 1, j] * f_s11
                                out_acc[b1 + 3] = out_acc[b1 + 3] + tCrC_in[(1, 1), 1, j] * f_s11

                    kb = kb0
                    st_u = cutlass.Uint32(0)
                    _load_stage(st_u, kb)
                    while kb + cutlass.Uint32(1) < kb_end:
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

                # Epilogue (N % 128 == 0 -> all columns in-bounds!)
                if cutlass.const_expr(is_tma):
                    cute.arch.barrier()
                    sEpi = cute.make_tensor(
                        cute.recast_ptr(sB.iterator, dtype=cutlass.Float32),
                        cute.make_layout((tm, 64), stride=(64, 1)),
                    )
                    if cutlass.const_expr(tm == 16):
                        tCcC = thr_mma.partition_C(cute.make_identity_tensor((16, 64)))
                        r0_loc = cutlass.Int32(tCcC[(0, 0), 0, 0][0])
                        r1_loc = cutlass.Int32(tCcC[(0, 1), 0, 0][0])
                        pr0 = (m_start + cutlass.Uint32(r0_loc)) < M
                        pr1 = (m_start + cutlass.Uint32(r1_loc)) < M
                        for j in cutlass.range_constexpr(2):
                            c_loc = cutlass.Int32(tCcC[(0, 0), 0, j][1])
                            b_idx = j * 4
                            sEpi[r0_loc, c_loc] = cutlass.select_(pr0, out_acc[b_idx + 0], cutlass.Float32(0.0))
                            sEpi[r0_loc, c_loc + cutlass.Int32(1)] = cutlass.select_(pr0, out_acc[b_idx + 1], cutlass.Float32(0.0))
                            sEpi[r1_loc, c_loc] = cutlass.select_(pr1, out_acc[b_idx + 2], cutlass.Float32(0.0))
                            sEpi[r1_loc, c_loc + cutlass.Int32(1)] = cutlass.select_(pr1, out_acc[b_idx + 3], cutlass.Float32(0.0))
                    else:
                        tCcC_h = thr_mma.partition_C(cute.make_identity_tensor((64, 32)))
                        for mi in cutlass.range_constexpr(2):
                            r0_loc = cutlass.Int32(tCcC_h[(0, 0), mi, 0][0])
                            r1_loc = cutlass.Int32(tCcC_h[(0, 1), mi, 0][0])
                            pr0 = (m_start + cutlass.Uint32(r0_loc)) < M
                            pr1 = (m_start + cutlass.Uint32(r1_loc)) < M
                            for j in cutlass.range_constexpr(2):
                                c0_loc = cutlass.Int32(tCcC_h[(0, 0), mi, j][1])
                                b0 = (mi * 4 + j) * 4
                                sEpi[r0_loc, c0_loc] = cutlass.select_(pr0, out_acc[b0 + 0], cutlass.Float32(0.0))
                                sEpi[r0_loc, c0_loc + cutlass.Int32(1)] = cutlass.select_(pr0, out_acc[b0 + 1], cutlass.Float32(0.0))
                                sEpi[r1_loc, c0_loc] = cutlass.select_(pr1, out_acc[b0 + 2], cutlass.Float32(0.0))
                                sEpi[r1_loc, c0_loc + cutlass.Int32(1)] = cutlass.select_(pr1, out_acc[b0 + 3], cutlass.Float32(0.0))

                                c1_loc = c0_loc + cutlass.Int32(32)
                                b1 = (mi * 4 + 2 + j) * 4
                                sEpi[r0_loc, c1_loc] = cutlass.select_(pr0, out_acc[b1 + 0], cutlass.Float32(0.0))
                                sEpi[r0_loc, c1_loc + cutlass.Int32(1)] = cutlass.select_(pr0, out_acc[b1 + 1], cutlass.Float32(0.0))
                                sEpi[r1_loc, c1_loc] = cutlass.select_(pr1, out_acc[b1 + 2], cutlass.Float32(0.0))
                                sEpi[r1_loc, c1_loc + cutlass.Int32(1)] = cutlass.select_(pr1, out_acc[b1 + 3], cutlass.Float32(0.0))

                    cute.arch.barrier()
                    if cutlass.const_expr(fence_on):
                        cute.arch.fence_proxy("async.shared", space="cta")

                    if warp_id == cutlass.Uint32(0):
                        if cutlass.const_expr(tm == 16):
                            gOut0 = cute.local_tile(mOut, (16, 64), (mb_i, nb_i))
                            tS0, tG0 = cpasync.tma_partition(
                                tma_atom, 0, cute.make_layout(1),
                                cute.group_modes(sEpi, 0, 2), cute.group_modes(gOut0, 0, 2),
                            )
                            cute.copy(tma_atom, tS0, tG0)
                        else:
                            sEpi0 = cute.local_tile(sEpi, (32, 64), (0, 0))
                            gOut0 = cute.local_tile(mOut, (32, 64), (mb_i * cutlass.Int32(2), nb_i))
                            tS0, tG0 = cpasync.tma_partition(
                                tma_atom, 0, cute.make_layout(1),
                                cute.group_modes(sEpi0, 0, 2), cute.group_modes(gOut0, 0, 2),
                            )
                            cute.copy(tma_atom, tS0, tG0)
                            if (m_start + cutlass.Uint32(32)) < M:
                                sEpi1 = cute.local_tile(sEpi, (32, 64), (1, 0))
                                gOut1 = cute.local_tile(mOut, (32, 64), (mb_i * cutlass.Int32(2) + cutlass.Int32(1), nb_i))
                                tS1, tG1 = cpasync.tma_partition(
                                    tma_atom, 0, cute.make_layout(1),
                                    cute.group_modes(sEpi1, 0, 2), cute.group_modes(gOut1, 0, 2),
                                )
                                cute.copy(tma_atom, tS1, tG1)
                        cute.arch.cp_async_bulk_commit_group()
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                    cute.arch.barrier()
                else:
                    n_u64 = cutlass.Uint64(N)
                    c_base = out_ptr
                    if cutlass.const_expr(is_partials):
                        c_base = c_base + ((cutlass.Uint64(ks) * cutlass.Uint64(M) * n_u64) << cutlass.Uint64(2))

                    def _store_pair(addr, v0, v1):
                        if cutlass.const_expr(is_bf16_out):
                            op.st_g_b32(addr, op.pack_bf16x2(v0, v1))
                        else:
                            op.st_g_v2_f32(addr, v0, v1)

                    if cutlass.const_expr(tm == 16):
                        tCcC = thr_mma.partition_C(cute.make_identity_tensor((16, 64)))
                        row0 = m_start + cutlass.Uint32(tCcC[(0, 0), 0, 0][0])
                        row1 = m_start + cutlass.Uint32(tCcC[(0, 1), 0, 0][0])
                        pr0 = row0 < M
                        pr1 = row1 < M
                        r0_ptr = c_base + ((cutlass.Uint64(row0) * n_u64 + cutlass.Uint64(n_start)) << cutlass.Uint64(out_elem_shift))
                        r1_ptr = c_base + ((cutlass.Uint64(row1) * n_u64 + cutlass.Uint64(n_start)) << cutlass.Uint64(out_elem_shift))
                        for j in cutlass.range_constexpr(2):
                            c_loc = cutlass.Uint32(tCcC[(0, 0), 0, j][1])
                            boff = cutlass.Uint64(c_loc) << cutlass.Uint64(out_elem_shift)
                            b_idx = j * 4
                            if pr0:
                                _store_pair(r0_ptr + boff, out_acc[b_idx + 0], out_acc[b_idx + 1])
                            if pr1:
                                _store_pair(r1_ptr + boff, out_acc[b_idx + 2], out_acc[b_idx + 3])
                    else:
                        tCcC_h = thr_mma.partition_C(cute.make_identity_tensor((64, 32)))
                        for mi in cutlass.range_constexpr(2):
                            row0 = m_start + cutlass.Uint32(tCcC_h[(0, 0), mi, 0][0])
                            row1 = m_start + cutlass.Uint32(tCcC_h[(0, 1), mi, 0][0])
                            pr0 = row0 < M
                            pr1 = row1 < M
                            r0_ptr = c_base + ((cutlass.Uint64(row0) * n_u64 + cutlass.Uint64(n_start)) << cutlass.Uint64(out_elem_shift))
                            r1_ptr = c_base + ((cutlass.Uint64(row1) * n_u64 + cutlass.Uint64(n_start)) << cutlass.Uint64(out_elem_shift))
                            for j in cutlass.range_constexpr(2):
                                c0 = cutlass.Uint32(tCcC_h[(0, 0), mi, j][1])
                                b0 = cutlass.Uint64(c0) << cutlass.Uint64(out_elem_shift)
                                idx0 = (mi * 4 + j) * 4
                                if pr0:
                                    _store_pair(r0_ptr + b0, out_acc[idx0 + 0], out_acc[idx0 + 1])
                                if pr1:
                                    _store_pair(r1_ptr + b0, out_acc[idx0 + 2], out_acc[idx0 + 3])

                                c1 = c0 + cutlass.Uint32(32)
                                b1 = cutlass.Uint64(c1) << cutlass.Uint64(out_elem_shift)
                                idx1 = (mi * 4 + 2 + j) * 4
                                if pr0:
                                    _store_pair(r0_ptr + b1, out_acc[idx1 + 0], out_acc[idx1 + 1])
                                if pr1:
                                    _store_pair(r1_ptr + b1, out_acc[idx1 + 2], out_acc[idx1 + 3])

    if is_tma:
        @cute.kernel
        def _splitk_fp8_tma_kernel(
            a_ptr: cutlass.Uint64,
            sa_ptr: cutlass.Uint64,
            b_ptr: cutlass.Uint64,
            sb_ptr: cutlass.Uint64,
            tma_atom: cute.CopyAtom,
            mOut: cute.Tensor,
            M: cutlass.Uint32,
            N: cutlass.Uint32,
            K: cutlass.Uint32,
            k_blocks: cutlass.Uint32,
            split_k: cutlass.Uint32,
        ):
            _fp8_body(a_ptr, sa_ptr, b_ptr, sb_ptr, cutlass.Uint64(0), tma_atom, mOut, M, N, K, k_blocks, split_k)

        @cute.jit
        def _launch_tma(
            a_ptr: cutlass.Uint64,
            sa_ptr: cutlass.Uint64,
            b_ptr: cutlass.Uint64,
            sb_ptr: cutlass.Uint64,
            mOut: cute.Tensor,
            M: cutlass.Uint32,
            N: cutlass.Uint32,
            K: cutlass.Uint32,
            k_blocks: cutlass.Uint32,
            split_k: cutlass.Uint32,
            grid_x: cutlass.Int32,
            grid_y: cutlass.Int32,
            grid_z: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            tma_op = cpasync.CopyReduceBulkTensorTileS2GOp(cpasync.ReductionKind.ADD)
            s_lay = cute.make_layout((box_m, 64), stride=(64, 1))
            tma_atom, tma_tensor = cpasync.make_tiled_tma_atom(tma_op, mOut, s_lay, (box_m, 64))
            _splitk_fp8_tma_kernel(
                a_ptr, sa_ptr, b_ptr, sb_ptr, tma_atom, tma_tensor, M, N, K, k_blocks, split_k
            ).launch(grid=(grid_x, grid_y, grid_z), block=(128, 1, 1), stream=stream)

        m_sym = cute.sym_int()
        n_sym = cute.sym_int(divisibility=128)
        fake_out = cute.runtime.make_fake_compact_tensor(
            cutlass.Float32, (m_sym, n_sym), stride_order=(1, 0), assumed_align=16
        )
        fake_args = (
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            fake_out,
            cutlass.Uint32(tm),
            cutlass.Uint32(128),
            cutlass.Uint32(128),
            cutlass.Uint32(1),
            cutlass.Uint32(1),
            cutlass.Int32(1),
            cutlass.Int32(1),
            cutlass.Int32(1),
            cuda_driver.CUstream(0),
        )
        return _launch_tma, fake_args, {"tile_m": tm, "epilogue": epi, "include_fence": fence_on}

    @cute.kernel
    def _splitk_fp8_kernel(
        a_ptr: cutlass.Uint64,
        sa_ptr: cutlass.Uint64,
        b_ptr: cutlass.Uint64,
        sb_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        N: cutlass.Uint32,
        K: cutlass.Uint32,
        k_blocks: cutlass.Uint32,
        split_k: cutlass.Uint32,
    ):
        _fp8_body(a_ptr, sa_ptr, b_ptr, sb_ptr, out_ptr, None, None, M, N, K, k_blocks, split_k)

    @cute.jit
    def _launch(
        a_ptr: cutlass.Uint64,
        sa_ptr: cutlass.Uint64,
        b_ptr: cutlass.Uint64,
        sb_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        N: cutlass.Uint32,
        K: cutlass.Uint32,
        k_blocks: cutlass.Uint32,
        split_k: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        grid_z: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _splitk_fp8_kernel(a_ptr, sa_ptr, b_ptr, sb_ptr, out_ptr, M, N, K, k_blocks, split_k).launch(
            grid=(grid_x, grid_y, grid_z), block=(128, 1, 1), stream=stream
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(tm),
        cutlass.Uint32(128),
        cutlass.Uint32(128),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"tile_m": tm, "epilogue": epi, "include_fence": fence_on}


# ---------------------------------------------------------------------------
# 3. Deterministic Ascending Split-K Reducer & FP32 -> BF16/FP16 Converters
# ---------------------------------------------------------------------------


def make_splitk_reduce_kernel(out_dtype: str = "bfloat16", pdl: bool = False):
    """Build ``@cute.jit`` factory for strict ascending ``k_split = 0 .. split_k - 1`` FP32 reducer."""
    norm_out = str(out_dtype).strip().lower()
    if norm_out not in ("bfloat16", "float16", "float32"):
        raise ValueError(f"make_splitk_reduce_kernel: unsupported out_dtype {out_dtype!r}")

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    is_bf16 = norm_out == "bfloat16"
    is_f16 = norm_out == "float16"
    use_pdl = bool(pdl)

    @cute.kernel
    def _reduce_kernel(
        partials_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        mn: cutlass.Uint64,
        split_k: cutlass.Uint32,
    ):
        bx_i, _, _ = cute.arch.block_idx()
        tx_i, _, _ = cute.arch.thread_idx()
        elem = ((cutlass.Uint64(bx_i) << cutlass.Uint64(8)) + cutlass.Uint64(tx_i)) << cutlass.Uint64(2)
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()
        if elem < mn:
            stride = mn << cutlass.Uint64(2)
            src = partials_ptr + (elem << cutlass.Uint64(2))
            fa0 = cutlass.Float32(0.0)
            fa1 = cutlass.Float32(0.0)
            fa2 = cutlass.Float32(0.0)
            fa3 = cutlass.Float32(0.0)
            ks = cutlass.Uint32(0)
            while ks < split_k:
                v0, v1, v2, v3 = op.ld_g_v4_f32(src)
                fa0 = fa0 + v0
                fa1 = fa1 + v1
                fa2 = fa2 + v2
                fa3 = fa3 + v3
                src = src + stride
                ks = ks + cutlass.Uint32(1)

            if cutlass.const_expr(is_bf16):
                dst = out_ptr + (elem << cutlass.Uint64(1))
                op.st_g_v2_b32(dst, op.pack_bf16x2(fa0, fa1), op.pack_bf16x2(fa2, fa3))
            elif cutlass.const_expr(is_f16):
                dst = out_ptr + (elem << cutlass.Uint64(1))
                op.st_g_v2_b32(dst, op.pack_f16x2(fa0, fa1), op.pack_f16x2(fa2, fa3))
            else:
                dst = out_ptr + (elem << cutlass.Uint64(2))
                op.st_g_v4_f32(dst, fa0, fa1, fa2, fa3)
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        partials_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        mn: cutlass.Uint64,
        split_k: cutlass.Uint32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _reduce_kernel(partials_ptr, out_ptr, mn, split_k).launch(
            grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(1024),
        cutlass.Uint32(2),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"out_dtype": norm_out, "pdl": use_pdl}


def make_f32_to_lowp_kernel(out_dtype: str = "bfloat16"):
    """Build ``@cute.jit`` factory for coalesced ``v4.f32`` -> ``bfloat16`` / ``float16`` converter."""
    norm_out = str(out_dtype).strip().lower()
    if norm_out not in ("bfloat16", "float16"):
        raise ValueError(f"make_f32_to_lowp_kernel: out_dtype must be 'bfloat16' or 'float16', got {out_dtype!r}")

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    is_bf16 = norm_out == "bfloat16"

    @cute.kernel
    def _cvt_kernel(
        src_ptr: cutlass.Uint64,
        dst_ptr: cutlass.Uint64,
        mn: cutlass.Uint64,
    ):
        bx_i, _, _ = cute.arch.block_idx()
        tx_i, _, _ = cute.arch.thread_idx()
        elem = ((cutlass.Uint64(bx_i) << cutlass.Uint64(8)) + cutlass.Uint64(tx_i)) << cutlass.Uint64(2)
        if elem < mn:
            f0, f1, f2, f3 = op.ld_g_v4_f32(src_ptr + (elem << cutlass.Uint64(2)))
            dst = dst_ptr + (elem << cutlass.Uint64(1))
            if cutlass.const_expr(is_bf16):
                op.st_g_v2_b32(dst, op.pack_bf16x2(f0, f1), op.pack_bf16x2(f2, f3))
            else:
                op.st_g_v2_b32(dst, op.pack_f16x2(f0, f1), op.pack_f16x2(f2, f3))

    @cute.jit
    def _launch(
        src_ptr: cutlass.Uint64,
        dst_ptr: cutlass.Uint64,
        mn: cutlass.Uint64,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _cvt_kernel(src_ptr, dst_ptr, mn).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(1024),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"out_dtype": norm_out}
