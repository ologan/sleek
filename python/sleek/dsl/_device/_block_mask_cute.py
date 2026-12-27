# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CuTe DSL ``@cute.kernel`` factories for dynamic GPU CSR ``BlockMask`` construction.

All four kernels are fully dynamic in ``(B, L, BQ, BKV, causal, window)`` so only four
compiled artifacts are needed per target architecture. Intentionally omits
``from __future__ import annotations`` so CuTe ``FrontendNext`` resolves lazily imported
annotations cleanly on Python 3.14. Zero top-level third-party imports.
"""


def make_doc_block_state_kernel():
    """Dynamic CuTe DSL tile classifier (128-thread CTA per ``(b, qb, kb)``, 0 B spills)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.utils import SmemAllocator

    @cute.kernel
    def _doc_block_state_kernel(
        doc_id_ptr: cutlass.Int64,
        state_ptr: cutlass.Int64,
        L: cutlass.Int32,
        BQ: cutlass.Int32,
        BKV: cutlass.Int32,
        NQ: cutlass.Int32,
        NKV: cutlass.Int32,
        causal: cutlass.Int32,
        window: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        kb, qb, b = cute.arch.block_idx()

        smem = SmemAllocator()
        s_any = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), byte_alignment=16)
        s_all = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), byte_alignment=16)

        q_lo = qb * BQ
        q_hi64 = cutlass.Int64(q_lo) + cutlass.Int64(BQ)
        q_hi = L if q_hi64 > cutlass.Int64(L) else cutlass.Int32(q_hi64)

        k_lo = kb * BKV
        k_hi64 = cutlass.Int64(k_lo) + cutlass.Int64(BKV)
        k_hi = L if k_hi64 > cutlass.Int64(L) else cutlass.Int32(k_hi64)

        out_off = (cutlass.Int64(b) * cutlass.Int64(NQ) + cutlass.Int64(qb)) * cutlass.Int64(NKV) + cutlass.Int64(kb)
        out_p = cute.make_ptr(cutlass.Int8, state_ptr + out_off, cutlass.AddressSpace.gmem, assumed_align=1)

        is_causal = causal != cutlass.Int32(0)
        has_win = window > cutlass.Int32(0)
        fast_empty = (q_lo >= q_hi) or (k_lo >= k_hi) or (is_causal and (k_lo >= q_hi))
        if has_win:
            win_m1 = window - cutlass.Int32(1)
            if (q_lo - k_hi) >= win_m1:
                fast_empty = cutlass.Boolean(True)
            if (not is_causal) and ((k_lo - q_hi) >= win_m1):
                fast_empty = cutlass.Boolean(True)

        if fast_empty:
            if tid == cutlass.Int32(0):
                cute.make_tensor(out_p, (1,))[0] = cutlass.Int8(0)
        else:
            doc_base = doc_id_ptr + cutlass.Int64(b) * cutlass.Int64(L) * cutlass.Int64(4)
            t_doc = cute.make_tensor(
                cute.make_ptr(cutlass.Int32, doc_base, cutlass.AddressSpace.gmem, assumed_align=4),
                (L,),
            )

            has_any = cutlass.Boolean(False)
            is_all = cutlass.Boolean(True)
            done_early = cutlass.Boolean(False)

            q = cutlass.Int64(q_lo) + cutlass.Int64(tid)
            q_hi_lim = cutlass.Int64(q_hi)
            while (q < q_hi_lim) and (not done_early):
                q_i32 = cutlass.Int32(q)
                dq = t_doc[q_i32]
                if dq < cutlass.Int32(0):
                    is_all = cutlass.Boolean(False)
                else:
                    k = k_lo
                    while (k < k_hi) and (not done_early):
                        dk = t_doc[k]
                        ok = dk == dq
                        if is_causal:
                            ok = ok and (k <= q_i32)
                        if has_win:
                            diff = q_i32 - k
                            if diff < cutlass.Int32(0):
                                diff = -diff
                            ok = ok and (diff < window)
                        if ok:
                            has_any = cutlass.Boolean(True)
                        else:
                            is_all = cutlass.Boolean(False)
                        if has_any and (not is_all):
                            done_early = cutlass.Boolean(True)
                        k = k + cutlass.Int32(1)
                q = q + cutlass.Int64(128)

            w_any = cute.arch.vote_any_sync(has_any)
            w_all = cute.arch.vote_all_sync(is_all)
            lane = tid & cutlass.Int32(31)
            warp = tid >> cutlass.Int32(5)
            if lane == cutlass.Int32(0):
                s_any[warp] = cutlass.Int32(1) if w_any else cutlass.Int32(0)
                s_all[warp] = cutlass.Int32(1) if w_all else cutlass.Int32(0)
            cute.arch.barrier()

            if tid == cutlass.Int32(0):
                any_bits = (s_any[0] | s_any[1]) | (s_any[2] | s_any[3])
                all_bits = (s_all[0] & s_all[1]) & (s_all[2] & s_all[3])
                full_tile = (
                    (all_bits != cutlass.Int32(0))
                    and ((q_hi - q_lo) == BQ)
                    and ((k_hi - k_lo) == BKV)
                )
                st_val = cutlass.Int8(0)
                if any_bits != cutlass.Int32(0):
                    st_val = cutlass.Int8(2) if full_tile else cutlass.Int8(1)
                cute.make_tensor(out_p, (1,))[0] = st_val

    @cute.jit
    def _launch(
        doc_id_ptr: cutlass.Int64,
        state_ptr: cutlass.Int64,
        L: cutlass.Int32,
        BQ: cutlass.Int32,
        BKV: cutlass.Int32,
        NQ: cutlass.Int32,
        NKV: cutlass.Int32,
        causal: cutlass.Int32,
        window: cutlass.Int32,
        B: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _doc_block_state_kernel(doc_id_ptr, state_ptr, L, BQ, BKV, NQ, NKV, causal, window).launch(
            grid=(NKV, NQ, B),
            block=(128, 1, 1),
            stream=stream,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(128),
        cutlass.Int32(128),
        cutlass.Int32(128),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(0),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


def make_doc_block_csr_fwd_kernel():
    """Dynamic CuTe DSL forward CSR packer (1 thread per ``(b, qb)``, 0 B spills)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    @cute.kernel
    def _doc_block_csr_fwd_kernel(
        state_ptr: cutlass.Int64,
        kv_num_ptr: cutlass.Int64,
        kv_idx_ptr: cutlass.Int64,
        NQ: cutlass.Int32,
        NKV: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bx, b, _ = cute.arch.block_idx()
        qb = cutlass.Int64(bx) * cutlass.Int64(128) + cutlass.Int64(tid)
        if qb < cutlass.Int64(NQ):
            row = cutlass.Int64(b) * cutlass.Int64(NQ) + qb
            row_off = row * cutlass.Int64(NKV)
            t_st = cute.make_tensor(
                cute.make_ptr(cutlass.Int8, state_ptr + row_off, cutlass.AddressSpace.gmem, assumed_align=1),
                (NKV,),
            )
            t_idx = cute.make_tensor(
                cute.make_ptr(
                    cutlass.Uint32,
                    kv_idx_ptr + row_off * cutlass.Int64(4),
                    cutlass.AddressSpace.gmem,
                    assumed_align=4,
                ),
                (NKV,),
            )
            cnt = cutlass.Int32(0)
            kb = cutlass.Int32(0)
            while kb < NKV:
                st = cutlass.Int32(t_st[kb])
                if st != cutlass.Int32(0):
                    val = cutlass.Uint32(kb)
                    if st == cutlass.Int32(2):
                        val = val | cutlass.Uint32(0x80000000)
                    t_idx[cnt] = val
                    cnt = cnt + cutlass.Int32(1)
                kb = kb + cutlass.Int32(1)

            num_p = cute.make_ptr(
                cutlass.Int32,
                kv_num_ptr + row * cutlass.Int64(4),
                cutlass.AddressSpace.gmem,
                assumed_align=4,
            )
            cute.make_tensor(num_p, (1,))[0] = cnt

            while cnt < NKV:
                t_idx[cnt] = cutlass.Uint32(0)
                cnt = cnt + cutlass.Int32(1)

    @cute.jit
    def _launch(
        state_ptr: cutlass.Int64,
        kv_num_ptr: cutlass.Int64,
        kv_idx_ptr: cutlass.Int64,
        NQ: cutlass.Int32,
        NKV: cutlass.Int32,
        B: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        grid_x = cutlass.Int32((cutlass.Int64(NQ) + cutlass.Int64(127)) // cutlass.Int64(128))
        _doc_block_csr_fwd_kernel(state_ptr, kv_num_ptr, kv_idx_ptr, NQ, NKV).launch(
            grid=(grid_x, B, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


def make_doc_block_csr_bwd_rank_kernel():
    """Dynamic CuTe DSL exclusive prefix-rank pass (1 thread per ``(b, qb)``, 0 B spills)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    @cute.kernel
    def _doc_block_csr_bwd_rank_kernel(
        state_ptr: cutlass.Int64,
        rank_grid_ptr: cutlass.Int64,
        NQ: cutlass.Int32,
        NKV: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bx, b, _ = cute.arch.block_idx()
        qb = cutlass.Int64(bx) * cutlass.Int64(128) + cutlass.Int64(tid)
        if qb < cutlass.Int64(NQ):
            row = cutlass.Int64(b) * cutlass.Int64(NQ) + qb
            row_off = row * cutlass.Int64(NKV)
            t_st = cute.make_tensor(
                cute.make_ptr(cutlass.Int8, state_ptr + row_off, cutlass.AddressSpace.gmem, assumed_align=1),
                (NKV,),
            )
            t_rk = cute.make_tensor(
                cute.make_ptr(
                    cutlass.Int32,
                    rank_grid_ptr + row_off * cutlass.Int64(4),
                    cutlass.AddressSpace.gmem,
                    assumed_align=4,
                ),
                (NKV,),
            )
            rank = cutlass.Int32(0)
            kb = cutlass.Int32(0)
            while kb < NKV:
                st = cutlass.Int32(t_st[kb])
                t_rk[kb] = rank
                if st != cutlass.Int32(0):
                    rank = rank + cutlass.Int32(1)
                kb = kb + cutlass.Int32(1)

    @cute.jit
    def _launch(
        state_ptr: cutlass.Int64,
        rank_grid_ptr: cutlass.Int64,
        NQ: cutlass.Int32,
        NKV: cutlass.Int32,
        B: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        grid_x = cutlass.Int32((cutlass.Int64(NQ) + cutlass.Int64(127)) // cutlass.Int64(128))
        _doc_block_csr_bwd_rank_kernel(state_ptr, rank_grid_ptr, NQ, NKV).launch(
            grid=(grid_x, B, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


def make_doc_block_csr_bwd_pack_kernel():
    """Dynamic CuTe DSL backward CSR + semaphore-rank packer (1 thread per ``(b, kb)``, 0 B spills)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    @cute.kernel
    def _doc_block_csr_bwd_pack_kernel(
        state_ptr: cutlass.Int64,
        rank_grid_ptr: cutlass.Int64,
        q_num_ptr: cutlass.Int64,
        q_idx_ptr: cutlass.Int64,
        q_sem_ptr: cutlass.Int64,
        NQ: cutlass.Int32,
        NKV: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bx, b, _ = cute.arch.block_idx()
        kb = cutlass.Int64(bx) * cutlass.Int64(128) + cutlass.Int64(tid)
        if kb < cutlass.Int64(NKV):
            nq64 = cutlass.Int64(NQ)
            nkv64 = cutlass.Int64(NKV)
            col_idx = cutlass.Int64(b) * nkv64 + kb
            st_base = (cutlass.Int64(b) * nq64) * nkv64 + kb
            out_base = col_idx * nq64 * cutlass.Int64(4)

            t_q_idx = cute.make_tensor(
                cute.make_ptr(cutlass.Uint32, q_idx_ptr + out_base, cutlass.AddressSpace.gmem, assumed_align=4),
                (NQ,),
            )
            t_q_sem = cute.make_tensor(
                cute.make_ptr(cutlass.Int32, q_sem_ptr + out_base, cutlass.AddressSpace.gmem, assumed_align=4),
                (NQ,),
            )

            cur_st = state_ptr + st_base
            cur_rk = rank_grid_ptr + st_base * cutlass.Int64(4)
            rk_step = nkv64 * cutlass.Int64(4)

            cnt = cutlass.Int32(0)
            qb = cutlass.Int32(0)
            while qb < NQ:
                st = cutlass.Int32(
                    cute.make_tensor(
                        cute.make_ptr(cutlass.Int8, cur_st, cutlass.AddressSpace.gmem, assumed_align=1),
                        (1,),
                    )[0]
                )
                if st != cutlass.Int32(0):
                    val = cutlass.Uint32(qb)
                    if st == cutlass.Int32(2):
                        val = val | cutlass.Uint32(0x80000000)
                    rk = cute.make_tensor(
                        cute.make_ptr(cutlass.Int32, cur_rk, cutlass.AddressSpace.gmem, assumed_align=4),
                        (1,),
                    )[0]
                    t_q_idx[cnt] = val
                    t_q_sem[cnt] = rk
                    cnt = cnt + cutlass.Int32(1)
                cur_st = cur_st + nkv64
                cur_rk = cur_rk + rk_step
                qb = qb + cutlass.Int32(1)

            qnum_p = cute.make_ptr(
                cutlass.Int32,
                q_num_ptr + col_idx * cutlass.Int64(4),
                cutlass.AddressSpace.gmem,
                assumed_align=4,
            )
            cute.make_tensor(qnum_p, (1,))[0] = cnt

            while cnt < NQ:
                t_q_idx[cnt] = cutlass.Uint32(0)
                t_q_sem[cnt] = cutlass.Int32(0)
                cnt = cnt + cutlass.Int32(1)

    @cute.jit
    def _launch(
        state_ptr: cutlass.Int64,
        rank_grid_ptr: cutlass.Int64,
        q_num_ptr: cutlass.Int64,
        q_idx_ptr: cutlass.Int64,
        q_sem_ptr: cutlass.Int64,
        NQ: cutlass.Int32,
        NKV: cutlass.Int32,
        B: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        grid_x = cutlass.Int32((cutlass.Int64(NKV) + cutlass.Int64(127)) // cutlass.Int64(128))
        _doc_block_csr_bwd_pack_kernel(
            state_ptr, rank_grid_ptr, q_num_ptr, q_idx_ptr, q_sem_ptr, NQ, NKV
        ).launch(
            grid=(grid_x, B, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


__all__ = [
    "make_doc_block_csr_bwd_pack_kernel",
    "make_doc_block_csr_bwd_rank_kernel",
    "make_doc_block_csr_fwd_kernel",
    "make_doc_block_state_kernel",
]
