# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL Layer-2 AOT Blackwell Hardware TMA Reduce-Store & Baseline kernels (0 B spills).

Implements:
  - ``make_tma_reduce_1d_kernel(tile_n in {256, 1024}, indexed, noftz, include_fence)``:
    1-D bulk TMA load (``cp.async.bulk`` + ``mbarrier``) + hardware 1-D TMA bulk-atomic FP32 add
    (``arch_ops.tma_reduce_1d_f32``) with explicit ``include_fence`` control for fence-lint verification.
  - ``make_tma_reduce_2d_kernel(box_m=8, box_n=128, include_fence)``:
    1-D bulk TMA row loads + native CuTe 2-D ``cpasync.CopyReduceBulkTensorTileS2GOp(ReductionKind.ADD)``
    with explicit ``include_fence`` control.
  - ``make_atomic_reduce_baseline_kernel(indexed)``:
    Scalar ``cute.arch.red(..., op="add", dtype="f32")`` baseline with identical API/chunking.
  - ``make_tma_reduce_1d_bf16_probe_kernel(include_fence)``:
    Minimal BF16 1-D TMA bulk-atomic reduce probe using ``arch_ops.tma_reduce_1d_bf16``.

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
    def ld_s_f32(sptr_u32, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.shared.f32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint32(sptr_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_s_f32(sptr_u32, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.shared.f32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint32(sptr_u32), cutlass.Float32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_s_v4_f32(sptr_u32, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.shared.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(sptr_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_s_v4_f32(sptr_u32, v0, v1, v2, v3, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.shared.v4.f32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
            read_only_args=[
                cutlass.Uint32(sptr_u32),
                cutlass.Float32(v0),
                cutlass.Float32(v1),
                cutlass.Float32(v2),
                cutlass.Float32(v3),
            ],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_s_u16(sptr_u32, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.shared.u16 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint32(sptr_u32), cutlass.Uint16(val)],
            loc=loc,
            ip=ip,
        )

    ns.smem_ptr_u32 = smem_ptr_u32
    ns.ld_g_i32 = ld_g_i32
    ns.ld_g_f32 = ld_g_f32
    ns.ld_s_f32 = ld_s_f32
    ns.st_s_f32 = st_s_f32
    ns.ld_s_v4_f32 = ld_s_v4_f32
    ns.st_s_v4_f32 = st_s_v4_f32
    ns.st_s_u16 = st_s_u16

    _OPS_CACHE = ns
    return ns


# ---------------------------------------------------------------------------
# 1. 1-D Hardware TMA Bulk Load + Hardware TMA Bulk-Atomic Reduce-Add
# ---------------------------------------------------------------------------


def make_tma_reduce_1d_kernel(
    tile_n: int = 1024,
    indexed: bool = False,
    noftz: bool = True,
    include_fence: bool = True,
):
    """Build ``@cute.jit`` factory for 1-D TMA bulk load + hardware TMA reduce-add (dense or indexed)."""
    tn = int(tile_n)
    if tn not in (256, 1024):
        raise ValueError(f"make_tma_reduce_1d_kernel: tile_n must be 256 or 1024, got {tile_n}")

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    is_idx = bool(indexed)
    use_noftz = bool(noftz)
    use_fence = bool(include_fence)
    vec4 = tn == 1024
    lane_shift = 4 if vec4 else 2

    if not is_idx:

        @cute.kernel
        def _tma_reduce_1d_dense_kernel(
            src_ptr: cutlass.Uint64,
            dst_ptr: cutlass.Uint64,
            row_map_ptr: cutlass.Uint64,
            G: cutlass.Uint32,
            M: cutlass.Uint32,
            N: cutlass.Uint32,
            g_chunk: cutlass.Uint32,
            M_dst: cutlass.Uint32,
        ):
            smem = cutlass.memory.SmemAllocator()
            s_in = smem.allocate_tensor(cutlass.Float32, cute.make_layout(tn), 128)
            s_out = smem.allocate_tensor(cutlass.Float32, cute.make_layout(tn), 128)
            mbar = smem.allocate_tensor(cutlass.Uint64, cute.make_layout(1), 8)

            m_i, nt_i, gb_i = cute.arch.block_idx()
            tid_i, _, _ = cute.arch.thread_idx()
            m = cutlass.Uint32(m_i)
            nt = cutlass.Uint32(nt_i)
            gb = cutlass.Uint32(gb_i)
            tid = cutlass.Uint32(tid_i)

            drow = m
            valid_cta = cutlass.Boolean(True)
            if row_map_ptr != cutlass.Uint64(0):
                s_drow = op.ld_g_i32(row_map_ptr + (cutlass.Uint64(m) << cutlass.Uint64(2)))
                if s_drow < cutlass.Int32(0):
                    valid_cta = cutlass.Boolean(False)
                else:
                    drow = cutlass.Uint32(s_drow)
            if drow >= M_dst:
                valid_cta = cutlass.Boolean(False)

            g0 = gb * g_chunk
            if g0 >= G:
                valid_cta = cutlass.Boolean(False)

            if valid_cta:
                g1_raw = g0 + g_chunk
                g1 = cutlass.select_(g1_raw < G, g1_raw, G)

                nbase = nt * cutlass.Uint32(tn)
                rem = N - nbase
                valid_n = cutlass.select_(rem < cutlass.Uint32(tn), rem, cutlass.Uint32(tn))
                copy_bytes = valid_n << cutlass.Uint32(2)
                vthreads = (valid_n >> cutlass.Uint32(2)) if cutlass.const_expr(vec4) else valid_n
                inb = tid < vthreads

                sin_u32 = op.smem_ptr_u32(s_in.iterator)
                sout_u32 = op.smem_ptr_u32(s_out.iterator)
                mbar_u32 = op.smem_ptr_u32(mbar.iterator)
                t_off = tid << cutlass.Uint32(lane_shift)
                sin_t = sin_u32 + t_off
                sout_t = sout_u32 + t_off

                if tid == cutlass.Uint32(0):
                    cute.arch.mbarrier_init(mbar.iterator, cutlass.Int32(1))
                cute.arch.barrier()
                if cutlass.const_expr(use_fence):
                    cute.arch.fence_proxy("async.shared", space="cta")

                gstride = (cutlass.Uint64(M) * cutlass.Uint64(N)) << cutlass.Uint64(2)
                m_off = (cutlass.Uint64(m) * cutlass.Uint64(N) + cutlass.Uint64(nbase)) << cutlass.Uint64(2)
                cur_src = src_ptr + cutlass.Uint64(g0) * gstride + m_off

                fa0 = cutlass.Float32(0.0)
                fa1 = cutlass.Float32(0.0)
                fa2 = cutlass.Float32(0.0)
                fa3 = cutlass.Float32(0.0)
                g = g0
                phase = cutlass.Int32(0)

                while g < g1:
                    if tid == cutlass.Uint32(0):
                        cute.arch.mbarrier_arrive_and_expect_tx(mbar.iterator, cutlass.Int32(copy_bytes))
                        ao.cp_async_bulk_g2s(sin_u32, cur_src, cutlass.Int32(copy_bytes), mbar_u32)
                    cute.arch.mbarrier_wait(mbar.iterator, phase)
                    phase = phase ^ cutlass.Int32(1)

                    if cutlass.const_expr(vec4):
                        if inb:
                            v0, v1, v2, v3 = op.ld_s_v4_f32(sin_t)
                            fa0 = fa0 + v0
                            fa1 = fa1 + v1
                            fa2 = fa2 + v2
                            fa3 = fa3 + v3
                    else:
                        if inb:
                            fa0 = fa0 + op.ld_s_f32(sin_t)

                    cute.arch.barrier()
                    if cutlass.const_expr(use_fence):
                        cute.arch.fence_proxy("async.shared", space="cta")

                    cur_src = cur_src + gstride
                    g = g + cutlass.Uint32(1)

                if cutlass.const_expr(vec4):
                    if inb:
                        op.st_s_v4_f32(sout_t, fa0, fa1, fa2, fa3)
                else:
                    if inb:
                        op.st_s_f32(sout_t, fa0)
                cute.arch.barrier()

                dst_addr = dst_ptr + ((cutlass.Uint64(drow) * cutlass.Uint64(N) + cutlass.Uint64(nbase)) << cutlass.Uint64(2))
                if cutlass.const_expr(use_fence):
                    cute.arch.fence_proxy("async.shared", space="cta")
                if tid == cutlass.Uint32(0):
                    ao.tma_reduce_1d_f32(dst_addr, sout_u32, cutlass.Int32(copy_bytes), noftz=use_noftz)
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(0, read=True)

        @cute.jit
        def _launch_dense(
            src_ptr: cutlass.Uint64,
            dst_ptr: cutlass.Uint64,
            row_map_ptr: cutlass.Uint64,
            G: cutlass.Uint32,
            M: cutlass.Uint32,
            N: cutlass.Uint32,
            g_chunk: cutlass.Uint32,
            M_dst: cutlass.Uint32,
            grid_x: cutlass.Int32,
            grid_y: cutlass.Int32,
            grid_z: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            _tma_reduce_1d_dense_kernel(
                src_ptr, dst_ptr, row_map_ptr, G, M, N, g_chunk, M_dst
            ).launch(grid=(grid_x, grid_y, grid_z), block=(256, 1, 1), stream=stream)

        fake_args = (
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint32(4),
            cutlass.Uint32(8),
            cutlass.Uint32(1024),
            cutlass.Uint32(1),
            cutlass.Uint32(8),
            cutlass.Int32(8),
            cutlass.Int32(1),
            cutlass.Int32(4),
            cuda_driver.CUstream(0),
        )
        return _launch_dense, fake_args, {"tile_n": tn, "indexed": False, "noftz": use_noftz, "include_fence": use_fence}

    @cute.kernel
    def _tma_reduce_1d_indexed_kernel(
        src_ptr: cutlass.Uint64,
        dst_ptr: cutlass.Uint64,
        idx_ptr: cutlass.Uint64,
        R: cutlass.Uint32,
        N: cutlass.Uint32,
        r_chunk: cutlass.Uint32,
        M_dst: cutlass.Uint32,
    ):
        smem = cutlass.memory.SmemAllocator()
        s_in = smem.allocate_tensor(cutlass.Float32, cute.make_layout(tn), 128)
        s_out = smem.allocate_tensor(cutlass.Float32, cute.make_layout(tn), 128)
        mbar = smem.allocate_tensor(cutlass.Uint64, cute.make_layout(1), 8)

        rb_i, nt_i, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        rb = cutlass.Uint32(rb_i)
        nt = cutlass.Uint32(nt_i)
        tid = cutlass.Uint32(tid_i)

        r0 = rb * r_chunk
        if r0 < R:
            r1_raw = r0 + r_chunk
            r1 = cutlass.select_(r1_raw < R, r1_raw, R)

            nbase = nt * cutlass.Uint32(tn)
            rem = N - nbase
            valid_n = cutlass.select_(rem < cutlass.Uint32(tn), rem, cutlass.Uint32(tn))
            copy_bytes = valid_n << cutlass.Uint32(2)
            vthreads = (valid_n >> cutlass.Uint32(2)) if cutlass.const_expr(vec4) else valid_n
            inb = tid < vthreads

            sin_u32 = op.smem_ptr_u32(s_in.iterator)
            sout_u32 = op.smem_ptr_u32(s_out.iterator)
            mbar_u32 = op.smem_ptr_u32(mbar.iterator)
            t_off = tid << cutlass.Uint32(lane_shift)
            sin_t = sin_u32 + t_off
            sout_t = sout_u32 + t_off

            if tid == cutlass.Uint32(0):
                cute.arch.mbarrier_init(mbar.iterator, cutlass.Int32(1))
            cute.arch.barrier()
            if cutlass.const_expr(use_fence):
                cute.arch.fence_proxy("async.shared", space="cta")

            r = r0
            phase = cutlass.Int32(0)
            while r < r1:
                s_drow = op.ld_g_i32(idx_ptr + (cutlass.Uint64(r) << cutlass.Uint64(2)))
                if (s_drow >= cutlass.Int32(0)) & (cutlass.Uint32(s_drow) < M_dst):
                    drow = cutlass.Uint32(s_drow)
                    cur_src = src_ptr + ((cutlass.Uint64(r) * cutlass.Uint64(N) + cutlass.Uint64(nbase)) << cutlass.Uint64(2))
                    if tid == cutlass.Uint32(0):
                        cute.arch.mbarrier_arrive_and_expect_tx(mbar.iterator, cutlass.Int32(copy_bytes))
                        ao.cp_async_bulk_g2s(sin_u32, cur_src, cutlass.Int32(copy_bytes), mbar_u32)
                    cute.arch.mbarrier_wait(mbar.iterator, phase)
                    phase = phase ^ cutlass.Int32(1)

                    if cutlass.const_expr(vec4):
                        if inb:
                            v0, v1, v2, v3 = op.ld_s_v4_f32(sin_t)
                            op.st_s_v4_f32(sout_t, v0, v1, v2, v3)
                    else:
                        if inb:
                            op.st_s_f32(sout_t, op.ld_s_f32(sin_t))
                    cute.arch.barrier()

                    dst_addr = dst_ptr + ((cutlass.Uint64(drow) * cutlass.Uint64(N) + cutlass.Uint64(nbase)) << cutlass.Uint64(2))
                    if cutlass.const_expr(use_fence):
                        cute.arch.fence_proxy("async.shared", space="cta")
                    if tid == cutlass.Uint32(0):
                        ao.tma_reduce_1d_f32(dst_addr, sout_u32, cutlass.Int32(copy_bytes), noftz=use_noftz)
                        cute.arch.cp_async_bulk_commit_group()
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                    cute.arch.barrier()
                r = r + cutlass.Uint32(1)

    @cute.jit
    def _launch_idx(
        src_ptr: cutlass.Uint64,
        dst_ptr: cutlass.Uint64,
        idx_ptr: cutlass.Uint64,
        R: cutlass.Uint32,
        N: cutlass.Uint32,
        r_chunk: cutlass.Uint32,
        M_dst: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _tma_reduce_1d_indexed_kernel(
            src_ptr, dst_ptr, idx_ptr, R, N, r_chunk, M_dst
        ).launch(grid=(grid_x, grid_y, 1), block=(256, 1, 1), stream=stream)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(16),
        cutlass.Uint32(1024),
        cutlass.Uint32(4),
        cutlass.Uint32(8),
        cutlass.Int32(4),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch_idx, fake_args, {"tile_n": tn, "indexed": True, "noftz": use_noftz, "include_fence": use_fence}


# ---------------------------------------------------------------------------
# 2. 2-D Tiled Hardware TMA Tensor Reduce-Add (CopyReduceBulkTensorTileS2GOp)
# ---------------------------------------------------------------------------


def make_tma_reduce_2d_kernel(
    box_m: int = 8,
    box_n: int = 128,
    include_fence: bool = True,
):
    """Build ``@cute.jit`` factory for 2-D tiled TMA tensor reduce-add using ``CopyReduceBulkTensorTileS2GOp``."""
    bm = int(box_m)
    bn = int(box_n)
    if bm != 8 or bn != 128:
        raise ValueError(f"make_tma_reduce_2d_kernel currently supports box_m=8, box_n=128, got {(bm, bn)}")

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import cpasync
    from cutlass.cute.runtime import make_fake_tensor

    op = _ops()
    ao = op.ao
    use_fence = bool(include_fence)
    row_stride_smem = bn * 4  # 512 B

    @cute.kernel
    def _tma_reduce_2d_kernel(
        src_ptr: cutlass.Uint64,
        tma_atom: cute.CopyAtom,
        tma_tensor: cute.Tensor,
        G: cutlass.Uint32,
        M: cutlass.Uint32,
        N: cutlass.Uint32,
        g_chunk: cutlass.Uint32,
    ):
        smem = cutlass.memory.SmemAllocator()
        s_in = smem.allocate_tensor(cutlass.Float32, cute.make_layout((8, 128), stride=(128, 1)), 128)
        s_out = smem.allocate_tensor(cutlass.Float32, cute.make_layout((8, 128), stride=(128, 1)), 128)
        mbar = smem.allocate_tensor(cutlass.Uint64, cute.make_layout(1), 8)

        mt_i, nt_i, gb_i = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        mt = cutlass.Uint32(mt_i)
        nt = cutlass.Uint32(nt_i)
        gb = cutlass.Uint32(gb_i)
        tid = cutlass.Uint32(tid_i)
        warp = tid >> cutlass.Uint32(5)

        g0 = gb * g_chunk
        if g0 < G:
            g1_raw = g0 + g_chunk
            g1 = cutlass.select_(g1_raw < G, g1_raw, G)

            mlast = M - cutlass.Uint32(1)
            nbase = nt << cutlass.Uint32(7)
            mbase = mt << cutlass.Uint32(3)
            rem = N - nbase
            valid_n = cutlass.select_(rem < cutlass.Uint32(128), rem, cutlass.Uint32(128))
            valid_v4 = valid_n >> cutlass.Uint32(2)
            row_bytes = valid_n << cutlass.Uint32(2)
            # Express 8 * row_bytes via shift/add so sleek-ptx _counts verifies expect_tx == 8 * row_bytes
            tot_bytes = row_bytes << cutlass.Uint32(3)

            tr = tid >> cutlass.Uint32(5)
            tc4 = tid & cutlass.Uint32(31)
            inb = (tc4 < valid_v4) & ((mbase + tr) < M)

            sin_u32 = op.smem_ptr_u32(s_in.iterator)
            sout_u32 = op.smem_ptr_u32(s_out.iterator)
            mbar_u32 = op.smem_ptr_u32(mbar.iterator)
            t_off = tid << cutlass.Uint32(4)
            sin_t = sin_u32 + t_off
            sout_t = sout_u32 + t_off

            if tid == cutlass.Uint32(0):
                cute.arch.mbarrier_init(mbar.iterator, cutlass.Int32(1))
            cute.arch.barrier()
            if cutlass.const_expr(use_fence):
                cute.arch.fence_proxy("async.shared", space="cta")

            gstride = cutlass.Uint64(M) * cutlass.Uint64(N)
            gbase = cutlass.Uint64(g0) * gstride
            nbase_u64 = cutlass.Uint64(nbase)
            n_u64 = cutlass.Uint64(N)

            fa0 = cutlass.Float32(0.0)
            fa1 = cutlass.Float32(0.0)
            fa2 = cutlass.Float32(0.0)
            fa3 = cutlass.Float32(0.0)
            g = g0
            phase = cutlass.Int32(0)

            while g < g1:
                if tid == cutlass.Uint32(0):
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar.iterator, cutlass.Int32(tot_bytes))
                    for r in cutlass.range_constexpr(8):
                        mr_raw = mbase + cutlass.Uint32(r)
                        mr = cutlass.select_(mr_raw < mlast, mr_raw, mlast)
                        row_g = src_ptr + ((gbase + cutlass.Uint64(mr) * n_u64 + nbase_u64) << cutlass.Uint64(2))
                        ao.cp_async_bulk_g2s(
                            sin_u32 + cutlass.Uint32(r * row_stride_smem),
                            row_g,
                            cutlass.Int32(row_bytes),
                            mbar_u32,
                        )
                cute.arch.mbarrier_wait(mbar.iterator, phase)
                phase = phase ^ cutlass.Int32(1)

                if inb:
                    v0, v1, v2, v3 = op.ld_s_v4_f32(sin_t)
                    fa0 = fa0 + v0
                    fa1 = fa1 + v1
                    fa2 = fa2 + v2
                    fa3 = fa3 + v3
                cute.arch.barrier()
                if cutlass.const_expr(use_fence):
                    cute.arch.fence_proxy("async.shared", space="cta")

                gbase = gbase + gstride
                g = g + cutlass.Uint32(1)

            op.st_s_v4_f32(sout_t, fa0, fa1, fa2, fa3)
            cute.arch.barrier()
            if cutlass.const_expr(use_fence):
                cute.arch.fence_proxy("async.shared", space="cta")

            # Warp 0 only (warp-uniform): CopyReduceBulkTensorTileS2GOp emits its own elect.sync!
            if warp == cutlass.Uint32(0):
                g_tile = cute.local_tile(tma_tensor, (8, 128), (mt_i, nt_i))
                s_p, g_p = cpasync.tma_partition(
                    tma_atom,
                    cutlass.Int32(0),
                    cute.make_layout(1),
                    cute.group_modes(s_out, 0, 2),
                    cute.group_modes(g_tile, 0, 2),
                )
                cute.copy(tma_atom, s_p, g_p)
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0, read=True)

    @cute.jit
    def _launch_2d(
        src_ptr: cutlass.Uint64,
        dst: cute.Tensor,
        G: cutlass.Uint32,
        M: cutlass.Uint32,
        N: cutlass.Uint32,
        g_chunk: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        grid_z: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        smem_lay = cute.make_layout((8, 128), stride=(128, 1))
        tma_atom, tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyReduceBulkTensorTileS2GOp(cpasync.ReductionKind.ADD),
            dst,
            smem_lay,
            (8, 128),
        )
        _tma_reduce_2d_kernel(
            src_ptr, tma_atom, tma_tensor, G, M, N, g_chunk
        ).launch(grid=(grid_x, grid_y, grid_z), block=(256, 1, 1), stream=stream)

    fake_dst = make_fake_tensor(
        cutlass.Float32,
        (cute.sym_int(), cute.sym_int()),
        stride=(cute.sym_int64(divisibility=4), 1),
        assumed_align=16,
    )
    fake_args = (
        cutlass.Uint64(0),
        fake_dst,
        cutlass.Uint32(4),
        cutlass.Uint32(8),
        cutlass.Uint32(128),
        cutlass.Uint32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(4),
        cuda_driver.CUstream(0),
    )
    return _launch_2d, fake_args, {"box_m": bm, "box_n": bn, "include_fence": use_fence}


# ---------------------------------------------------------------------------
# 3. Scalar Atomic Reduce Baseline (cute.arch.red(..., op="add", dtype="f32"))
# ---------------------------------------------------------------------------


def make_atomic_reduce_baseline_kernel(indexed: bool = False):
    """Build ``@cute.jit`` factory for scalar ``red.global.add.f32`` baseline (dense or indexed)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    is_idx = bool(indexed)

    if not is_idx:

        @cute.kernel
        def _atomic_baseline_dense_kernel(
            src_ptr: cutlass.Uint64,
            dst_ptr: cutlass.Uint64,
            row_map_ptr: cutlass.Uint64,
            G: cutlass.Uint32,
            M: cutlass.Uint32,
            N: cutlass.Uint32,
            g_chunk: cutlass.Uint32,
            M_dst: cutlass.Uint32,
        ):
            m_i, nt_i, gb_i = cute.arch.block_idx()
            tid_i, _, _ = cute.arch.thread_idx()
            m = cutlass.Uint32(m_i)
            nt = cutlass.Uint32(nt_i)
            gb = cutlass.Uint32(gb_i)
            tid = cutlass.Uint32(tid_i)

            col = (nt << cutlass.Uint32(8)) + tid
            if col < N:
                drow = m
                valid = cutlass.Boolean(True)
                if row_map_ptr != cutlass.Uint64(0):
                    s_drow = op.ld_g_i32(row_map_ptr + (cutlass.Uint64(m) << cutlass.Uint64(2)))
                    if s_drow < cutlass.Int32(0):
                        valid = cutlass.Boolean(False)
                    else:
                        drow = cutlass.Uint32(s_drow)
                if drow >= M_dst:
                    valid = cutlass.Boolean(False)
                g0 = gb * g_chunk
                if g0 >= G:
                    valid = cutlass.Boolean(False)

                if valid:
                    g1_raw = g0 + g_chunk
                    g1 = cutlass.select_(g1_raw < G, g1_raw, G)
                    gstride = (cutlass.Uint64(M) * cutlass.Uint64(N)) << cutlass.Uint64(2)
                    cur_src = (
                        src_ptr
                        + cutlass.Uint64(g0) * gstride
                        + ((cutlass.Uint64(m) * cutlass.Uint64(N) + cutlass.Uint64(col)) << cutlass.Uint64(2))
                    )
                    acc = cutlass.Float32(0.0)
                    g = g0
                    while g < g1:
                        acc = acc + op.ld_g_f32(cur_src)
                        cur_src = cur_src + gstride
                        g = g + cutlass.Uint32(1)
                    dst_addr = dst_ptr + ((cutlass.Uint64(drow) * cutlass.Uint64(N) + cutlass.Uint64(col)) << cutlass.Uint64(2))
                    dptr = cute.make_ptr(cutlass.Float32, dst_addr, cute.AddressSpace.gmem)
                    cute.arch.red(dptr, acc, op="add", dtype="f32", sem="relaxed", scope="gpu")

        @cute.jit
        def _launch_base_dense(
            src_ptr: cutlass.Uint64,
            dst_ptr: cutlass.Uint64,
            row_map_ptr: cutlass.Uint64,
            G: cutlass.Uint32,
            M: cutlass.Uint32,
            N: cutlass.Uint32,
            g_chunk: cutlass.Uint32,
            M_dst: cutlass.Uint32,
            grid_x: cutlass.Int32,
            grid_y: cutlass.Int32,
            grid_z: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            _atomic_baseline_dense_kernel(
                src_ptr, dst_ptr, row_map_ptr, G, M, N, g_chunk, M_dst
            ).launch(grid=(grid_x, grid_y, grid_z), block=(256, 1, 1), stream=stream)

        fake_args = (
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint32(4),
            cutlass.Uint32(8),
            cutlass.Uint32(256),
            cutlass.Uint32(1),
            cutlass.Uint32(8),
            cutlass.Int32(8),
            cutlass.Int32(1),
            cutlass.Int32(4),
            cuda_driver.CUstream(0),
        )
        return _launch_base_dense, fake_args, {"indexed": False}

    @cute.kernel
    def _atomic_baseline_idx_kernel(
        src_ptr: cutlass.Uint64,
        dst_ptr: cutlass.Uint64,
        idx_ptr: cutlass.Uint64,
        R: cutlass.Uint32,
        N: cutlass.Uint32,
        r_chunk: cutlass.Uint32,
        M_dst: cutlass.Uint32,
    ):
        rb_i, nt_i, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        rb = cutlass.Uint32(rb_i)
        nt = cutlass.Uint32(nt_i)
        tid = cutlass.Uint32(tid_i)

        col = (nt << cutlass.Uint32(8)) + tid
        r0 = rb * r_chunk
        if (col < N) & (r0 < R):
            r1_raw = r0 + r_chunk
            r1 = cutlass.select_(r1_raw < R, r1_raw, R)
            r = r0
            while r < r1:
                s_drow = op.ld_g_i32(idx_ptr + (cutlass.Uint64(r) << cutlass.Uint64(2)))
                if (s_drow >= cutlass.Int32(0)) & (cutlass.Uint32(s_drow) < M_dst):
                    drow = cutlass.Uint32(s_drow)
                    src_addr = src_ptr + ((cutlass.Uint64(r) * cutlass.Uint64(N) + cutlass.Uint64(col)) << cutlass.Uint64(2))
                    val = op.ld_g_f32(src_addr)
                    dst_addr = dst_ptr + ((cutlass.Uint64(drow) * cutlass.Uint64(N) + cutlass.Uint64(col)) << cutlass.Uint64(2))
                    dptr = cute.make_ptr(cutlass.Float32, dst_addr, cute.AddressSpace.gmem)
                    cute.arch.red(dptr, val, op="add", dtype="f32", sem="relaxed", scope="gpu")
                r = r + cutlass.Uint32(1)

    @cute.jit
    def _launch_base_idx(
        src_ptr: cutlass.Uint64,
        dst_ptr: cutlass.Uint64,
        idx_ptr: cutlass.Uint64,
        R: cutlass.Uint32,
        N: cutlass.Uint32,
        r_chunk: cutlass.Uint32,
        M_dst: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _atomic_baseline_idx_kernel(
            src_ptr, dst_ptr, idx_ptr, R, N, r_chunk, M_dst
        ).launch(grid=(grid_x, grid_y, 1), block=(256, 1, 1), stream=stream)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(16),
        cutlass.Uint32(256),
        cutlass.Uint32(4),
        cutlass.Uint32(8),
        cutlass.Int32(4),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch_base_idx, fake_args, {"indexed": True}


# ---------------------------------------------------------------------------
# 4. 1-D BF16 TMA Reduce-Add Probe (arch_ops.tma_reduce_1d_bf16)
# ---------------------------------------------------------------------------


def make_tma_reduce_1d_bf16_probe_kernel(include_fence: bool = True):
    """Build ``@cute.jit`` probe factory exercising ``arch_ops.tma_reduce_1d_bf16`` across all targets."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    use_fence = bool(include_fence)

    @cute.kernel
    def _bf16_probe_kernel(dst_ptr: cutlass.Uint64):
        smem = cutlass.memory.SmemAllocator()
        s_buf = smem.allocate_tensor(cutlass.Uint16, cute.make_layout(128), 128)
        tid_i, _, _ = cute.arch.thread_idx()
        tid = cutlass.Uint32(tid_i)
        s_u32 = op.smem_ptr_u32(s_buf.iterator)
        if tid == cutlass.Uint32(0):
            op.st_s_u16(s_u32, cutlass.Uint16(0x3F80))
        cute.arch.barrier()
        if cutlass.const_expr(use_fence):
            cute.arch.fence_proxy("async.shared", space="cta")
        if tid == cutlass.Uint32(0):
            ao.tma_reduce_1d_bf16(dst_ptr, s_u32, cutlass.Int32(128))
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0, read=True)

    @cute.jit
    def _launch_probe(dst_ptr: cutlass.Uint64, stream: cuda_driver.CUstream):
        _bf16_probe_kernel(dst_ptr).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    fake_args = (cutlass.Uint64(0), cuda_driver.CUstream(0))
    return _launch_probe, fake_args, {"include_fence": use_fence}
