# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CuTe DSL ``@cute.kernel`` factories for deterministic ragged segment & batched row primitives.

Intentionally omits ``from __future__ import annotations`` so CuTe ``FrontendNext``
resolves lazily imported annotations cleanly on Python 3.14. Zero top-level ``cutlass``,
``cuda``, or ``torch`` imports and zero module-level mutable state.
"""

_FP_DTYPES = ("float32", "bfloat16", "float16")
_CTA_D = 128


def _validate_fp_dtype(dt: str, name: str) -> str:
    if dt not in _FP_DTYPES:
        raise TypeError(f"{name} must be one of {_FP_DTYPES}, got {dt!r}")
    return dt


def make_prefix_chunk_indices_kernel():
    """Single dynamic CuTe DSL kernel for ``prefix_chunk_indices`` (1 warp/batch, 0 B SMEM, 0 B spills)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    @cute.kernel
    def _prefix_chunk_indices_kernel(
        boundary_mask_ptr: cutlass.Int64,
        doc_id_ptr: cutlass.Int64,
        chunk_idx_ptr: cutlass.Int64,
        chunk_starts_ptr: cutlass.Int64,
        chunk_ends_ptr: cutlass.Int64,
        chunk_counts_ptr: cutlass.Int64,
        chunk_doc_id_ptr: cutlass.Int64,
        selected_pos_ptr: cutlass.Int64,
        L: cutlass.Int32,
        M_cap: cutlass.Int32,
        force_first: cutlass.Int32,
    ):
        b, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()

        bl_off = cutlass.Int64(b) * cutlass.Int64(L) * cutlass.Int64(4)
        bm_off = cutlass.Int64(b) * cutlass.Int64(M_cap) * cutlass.Int64(4)

        has_doc = doc_id_ptr != cutlass.Int64(0)
        ff = force_first != cutlass.Int32(0)

        p_mask = cute.make_ptr(cutlass.Int32, boundary_mask_ptr + bl_off, cutlass.AddressSpace.gmem, assumed_align=4)
        p_cidx = cute.make_ptr(cutlass.Int32, chunk_idx_ptr + bl_off, cutlass.AddressSpace.gmem, assumed_align=4)
        p_starts = cute.make_ptr(cutlass.Int32, chunk_starts_ptr + bm_off, cutlass.AddressSpace.gmem, assumed_align=4)
        p_ends = cute.make_ptr(cutlass.Int32, chunk_ends_ptr + bm_off, cutlass.AddressSpace.gmem, assumed_align=4)
        p_cdoc = cute.make_ptr(cutlass.Int32, chunk_doc_id_ptr + bm_off, cutlass.AddressSpace.gmem, assumed_align=4)
        p_spos = cute.make_ptr(cutlass.Int32, selected_pos_ptr + bm_off, cutlass.AddressSpace.gmem, assumed_align=4)
        p_ccnt = cute.make_ptr(cutlass.Int32, chunk_counts_ptr, cutlass.AddressSpace.gmem, assumed_align=4)

        t_mask = cute.make_tensor(p_mask, (L,))
        t_cidx = cute.make_tensor(p_cidx, (L,))
        t_starts = cute.make_tensor(p_starts, (M_cap,))
        t_ends = cute.make_tensor(p_ends, (M_cap,))
        t_cdoc = cute.make_tensor(p_cdoc, (M_cap,))
        t_spos = cute.make_tensor(p_spos, (M_cap,))
        t_ccnt = cute.make_tensor(p_ccnt, (b + cutlass.Int32(1),))

        cnt = cutlass.Int32(0)
        if tid == cutlass.Int32(0):
            cur = cutlass.Int32(-1)
            prev_doc = cutlass.Int32(-1)
            t = cutlass.Int32(0)
            while t < L:
                doc = cutlass.Int32(0)
                masked = cutlass.Boolean(False)
                if has_doc:
                    p_doc = cute.make_ptr(
                        cutlass.Int32,
                        doc_id_ptr + bl_off + cutlass.Int64(t) * cutlass.Int64(4),
                        cutlass.AddressSpace.gmem,
                        assumed_align=4,
                    )
                    doc = cute.make_tensor(p_doc, (1,))[0]
                    if doc < cutlass.Int32(0):
                        masked = cutlass.Boolean(True)
                    elif t == cutlass.Int32(0) or doc != prev_doc:
                        if cur >= cutlass.Int32(0):
                            t_ends[cur] = t
                            cur = cutlass.Int32(-1)
                if masked:
                    if cur >= cutlass.Int32(0):
                        t_ends[cur] = t
                        cur = cutlass.Int32(-1)
                    t_cidx[t] = cutlass.Int32(-1)
                    prev_doc = doc
                else:
                    flag = t_mask[t]
                    want = flag != cutlass.Int32(0)
                    if ff and cur < cutlass.Int32(0):
                        want = cutlass.Boolean(True)
                    if want and cnt < M_cap:
                        if cur >= cutlass.Int32(0):
                            t_ends[cur] = t
                        cur = cnt
                        cnt = cnt + cutlass.Int32(1)
                        t_starts[cur] = t
                        t_spos[cur] = t
                        t_cdoc[cur] = doc
                    t_cidx[t] = cur
                    prev_doc = doc
                t = t + cutlass.Int32(1)

            if cur >= cutlass.Int32(0):
                t_ends[cur] = L
            t_ccnt[b] = cnt

        cute.arch.sync_warp()
        cnt = cute.arch.shuffle_sync(cnt, cutlass.Int32(0))
        j = cnt + tid
        while j < M_cap:
            t_starts[j] = cutlass.Int32(0)
            t_ends[j] = cutlass.Int32(0)
            t_spos[j] = cutlass.Int32(-1)
            t_cdoc[j] = cutlass.Int32(-1)
            j = j + cutlass.Int32(32)

    @cute.jit
    def _launch(
        boundary_mask_ptr: cutlass.Int64,
        doc_id_ptr: cutlass.Int64,
        chunk_idx_ptr: cutlass.Int64,
        chunk_starts_ptr: cutlass.Int64,
        chunk_ends_ptr: cutlass.Int64,
        chunk_counts_ptr: cutlass.Int64,
        chunk_doc_id_ptr: cutlass.Int64,
        selected_pos_ptr: cutlass.Int64,
        L: cutlass.Int32,
        M_cap: cutlass.Int32,
        force_first: cutlass.Int32,
        B: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _prefix_chunk_indices_kernel(
            boundary_mask_ptr,
            doc_id_ptr,
            chunk_idx_ptr,
            chunk_starts_ptr,
            chunk_ends_ptr,
            chunk_counts_ptr,
            chunk_doc_id_ptr,
            selected_pos_ptr,
            L,
            M_cap,
            force_first,
        ).launch(
            grid=(B, 1, 1),
            block=(32, 1, 1),
            stream=stream,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(16),
        cutlass.Int32(16),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


def make_segment_broadcast_kernel(elem_bytes: int = 4):
    """CuTe DSL factory for bit-exact ``segment_broadcast`` (4 B for float32, 2 B for bf16/fp16)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    eb = int(elem_bytes)
    if eb not in (2, 4):
        raise ValueError(f"elem_bytes must be 2 or 4, got {eb}")

    @cute.kernel
    def _segment_broadcast_kernel(
        src_ptr: cutlass.Int64,
        idx_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        L: cutlass.Int32,
        M_cap: cutlass.Int32,
        D: cutlass.Int32,
        n_d_tiles: cutlass.Int32,
    ):
        cta, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        bt = cta // n_d_tiles
        dtile = cta - bt * n_d_tiles
        d = dtile * cutlass.Int32(_CTA_D) + tid
        if d < D:
            D64 = cutlass.Int64(D)
            d64 = cutlass.Int64(d)
            bt64 = cutlass.Int64(bt)
            dst_addr = out_ptr + (bt64 * D64 + d64) * cutlass.Int64(eb)

            idx_p = cute.make_ptr(
                cutlass.Int32,
                idx_ptr + bt64 * cutlass.Int64(4),
                cutlass.AddressSpace.gmem,
                assumed_align=4,
            )
            j = cute.make_tensor(idx_p, (1,))[0]
            if j >= cutlass.Int32(0) and j < M_cap:
                b = bt // L
                bj64 = cutlass.Int64(b) * cutlass.Int64(M_cap) + cutlass.Int64(j)
                src_addr = src_ptr + (bj64 * D64 + d64) * cutlass.Int64(eb)
                if cutlass.const_expr(eb == 4):
                    sp = cute.make_ptr(cutlass.Uint32, src_addr, cutlass.AddressSpace.gmem, assumed_align=4)
                    dp = cute.make_ptr(cutlass.Uint32, dst_addr, cutlass.AddressSpace.gmem, assumed_align=4)
                    cute.make_tensor(dp, (1,))[0] = cute.make_tensor(sp, (1,))[0]
                else:
                    sp = cute.make_ptr(cutlass.Uint16, src_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                    dp = cute.make_ptr(cutlass.Uint16, dst_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                    cute.make_tensor(dp, (1,))[0] = cute.make_tensor(sp, (1,))[0]
            else:
                if cutlass.const_expr(eb == 4):
                    dp = cute.make_ptr(cutlass.Uint32, dst_addr, cutlass.AddressSpace.gmem, assumed_align=4)
                    cute.make_tensor(dp, (1,))[0] = cutlass.Uint32(0)
                else:
                    dp = cute.make_ptr(cutlass.Uint16, dst_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                    cute.make_tensor(dp, (1,))[0] = cutlass.Uint16(0)

    @cute.jit
    def _launch(
        src_ptr: cutlass.Int64,
        idx_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        L: cutlass.Int32,
        M_cap: cutlass.Int32,
        D: cutlass.Int32,
        n_d_tiles: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _segment_broadcast_kernel(src_ptr, idx_ptr, out_ptr, L, M_cap, D, n_d_tiles).launch(
            grid=(grid_x, 1, 1),
            block=(_CTA_D, 1, 1),
            stream=stream,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(16),
        cutlass.Int32(8),
        cutlass.Int32(128),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"elem_bytes": eb}


def make_segment_reduce_add_kernel(dtype: str = "float32", out_dtype: str = "float32"):
    """CuTe DSL factory for deterministic zero-atomic ``segment_reduce_add``."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    dy_dt = _validate_fp_dtype(dtype, "dtype")
    o_dt = _validate_fp_dtype(out_dtype, "out_dtype")
    dy_eb = 4 if dy_dt == "float32" else 2
    o_eb = 4 if o_dt == "float32" else 2

    @cute.kernel
    def _segment_reduce_add_kernel(
        dy_ptr: cutlass.Int64,
        starts_ptr: cutlass.Int64,
        ends_ptr: cutlass.Int64,
        counts_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        L: cutlass.Int32,
        M_cap: cutlass.Int32,
        D: cutlass.Int32,
        n_d_tiles: cutlass.Int32,
    ):
        cta, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        bj = cta // n_d_tiles
        dtile = cta - bj * n_d_tiles
        d = dtile * cutlass.Int32(_CTA_D) + tid
        if d < D:
            D64 = cutlass.Int64(D)
            d64 = cutlass.Int64(d)
            bj64 = cutlass.Int64(bj)
            dst_addr = out_ptr + (bj64 * D64 + d64) * cutlass.Int64(o_eb)

            b = bj // M_cap
            j = bj - b * M_cap
            cnt_p = cute.make_ptr(
                cutlass.Int32,
                counts_ptr + cutlass.Int64(b) * cutlass.Int64(4),
                cutlass.AddressSpace.gmem,
                assumed_align=4,
            )
            cnt = cute.make_tensor(cnt_p, (1,))[0]
            if cnt < cutlass.Int32(0):
                cnt = cutlass.Int32(0)
            if cnt > M_cap:
                cnt = M_cap

            acc = cutlass.Float32(0.0)
            if j < cnt:
                s_p = cute.make_ptr(
                    cutlass.Int32,
                    starts_ptr + bj64 * cutlass.Int64(4),
                    cutlass.AddressSpace.gmem,
                    assumed_align=4,
                )
                e_p = cute.make_ptr(
                    cutlass.Int32,
                    ends_ptr + bj64 * cutlass.Int64(4),
                    cutlass.AddressSpace.gmem,
                    assumed_align=4,
                )
                s = cute.make_tensor(s_p, (1,))[0]
                e = cute.make_tensor(e_p, (1,))[0]
                if s < cutlass.Int32(0):
                    s = cutlass.Int32(0)
                if s > L:
                    s = L
                if e < s:
                    e = s
                if e > L:
                    e = L

                bt_start = cutlass.Int64(b) * cutlass.Int64(L) + cutlass.Int64(s)
                cur_addr = dy_ptr + (bt_start * D64 + d64) * cutlass.Int64(dy_eb)
                step = D64 * cutlass.Int64(dy_eb)
                t = s
                while t < e:
                    v = cutlass.Float32(0.0)
                    if cutlass.const_expr(dy_dt == "float32"):
                        sp = cute.make_ptr(cutlass.Float32, cur_addr, cutlass.AddressSpace.gmem, assumed_align=4)
                        v = cute.make_tensor(sp, (1,))[0]
                    elif cutlass.const_expr(dy_dt == "bfloat16"):
                        sp = cute.make_ptr(cutlass.BFloat16, cur_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                        v = cutlass.Float32(cute.make_tensor(sp, (1,))[0])
                    else:
                        sp = cute.make_ptr(cutlass.Float16, cur_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                        v = cutlass.Float32(cute.make_tensor(sp, (1,))[0])
                    acc = acc + v
                    cur_addr = cur_addr + step
                    t = t + cutlass.Int32(1)

            if cutlass.const_expr(o_dt == "float32"):
                dp = cute.make_ptr(cutlass.Float32, dst_addr, cutlass.AddressSpace.gmem, assumed_align=4)
                cute.make_tensor(dp, (1,))[0] = acc
            elif cutlass.const_expr(o_dt == "bfloat16"):
                dp = cute.make_ptr(cutlass.BFloat16, dst_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                cute.make_tensor(dp, (1,))[0] = cutlass.BFloat16(acc)
            else:
                dp = cute.make_ptr(cutlass.Float16, dst_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                cute.make_tensor(dp, (1,))[0] = cutlass.Float16(acc)

    @cute.jit
    def _launch(
        dy_ptr: cutlass.Int64,
        starts_ptr: cutlass.Int64,
        ends_ptr: cutlass.Int64,
        counts_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        L: cutlass.Int32,
        M_cap: cutlass.Int32,
        D: cutlass.Int32,
        n_d_tiles: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _segment_reduce_add_kernel(
            dy_ptr, starts_ptr, ends_ptr, counts_ptr, out_ptr, L, M_cap, D, n_d_tiles
        ).launch(
            grid=(grid_x, 1, 1),
            block=(_CTA_D, 1, 1),
            stream=stream,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(16),
        cutlass.Int32(8),
        cutlass.Int32(128),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"dtype": dy_dt, "out_dtype": o_dt}


def make_gather_rows_batched_kernel(elem_bytes: int = 4):
    """CuTe DSL factory for bit-exact ``gather_rows_batched`` (4 B for float32, 2 B for bf16/fp16)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    eb = int(elem_bytes)
    if eb not in (2, 4):
        raise ValueError(f"elem_bytes must be 2 or 4, got {eb}")

    @cute.kernel
    def _gather_rows_batched_kernel(
        x_ptr: cutlass.Int64,
        positions_ptr: cutlass.Int64,
        counts_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        L: cutlass.Int32,
        M_cap: cutlass.Int32,
        D: cutlass.Int32,
        n_d_tiles: cutlass.Int32,
    ):
        cta, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        bj = cta // n_d_tiles
        dtile = cta - bj * n_d_tiles
        d = dtile * cutlass.Int32(_CTA_D) + tid
        if d < D:
            D64 = cutlass.Int64(D)
            d64 = cutlass.Int64(d)
            bj64 = cutlass.Int64(bj)
            dst_addr = out_ptr + (bj64 * D64 + d64) * cutlass.Int64(eb)

            b = bj // M_cap
            j = bj - b * M_cap
            cnt_p = cute.make_ptr(
                cutlass.Int32,
                counts_ptr + cutlass.Int64(b) * cutlass.Int64(4),
                cutlass.AddressSpace.gmem,
                assumed_align=4,
            )
            cnt = cute.make_tensor(cnt_p, (1,))[0]
            if cnt < cutlass.Int32(0):
                cnt = cutlass.Int32(0)
            if cnt > M_cap:
                cnt = M_cap

            valid = cutlass.Boolean(False)
            pos = cutlass.Int32(-1)
            if j < cnt:
                pos_p = cute.make_ptr(
                    cutlass.Int32,
                    positions_ptr + bj64 * cutlass.Int64(4),
                    cutlass.AddressSpace.gmem,
                    assumed_align=4,
                )
                pos = cute.make_tensor(pos_p, (1,))[0]
                if pos >= cutlass.Int32(0) and pos < L:
                    valid = cutlass.Boolean(True)

            if valid:
                bt64 = cutlass.Int64(b) * cutlass.Int64(L) + cutlass.Int64(pos)
                src_addr = x_ptr + (bt64 * D64 + d64) * cutlass.Int64(eb)
                if cutlass.const_expr(eb == 4):
                    sp = cute.make_ptr(cutlass.Uint32, src_addr, cutlass.AddressSpace.gmem, assumed_align=4)
                    dp = cute.make_ptr(cutlass.Uint32, dst_addr, cutlass.AddressSpace.gmem, assumed_align=4)
                    cute.make_tensor(dp, (1,))[0] = cute.make_tensor(sp, (1,))[0]
                else:
                    sp = cute.make_ptr(cutlass.Uint16, src_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                    dp = cute.make_ptr(cutlass.Uint16, dst_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                    cute.make_tensor(dp, (1,))[0] = cute.make_tensor(sp, (1,))[0]
            else:
                if cutlass.const_expr(eb == 4):
                    dp = cute.make_ptr(cutlass.Uint32, dst_addr, cutlass.AddressSpace.gmem, assumed_align=4)
                    cute.make_tensor(dp, (1,))[0] = cutlass.Uint32(0)
                else:
                    dp = cute.make_ptr(cutlass.Uint16, dst_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                    cute.make_tensor(dp, (1,))[0] = cutlass.Uint16(0)

    @cute.jit
    def _launch(
        x_ptr: cutlass.Int64,
        positions_ptr: cutlass.Int64,
        counts_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        L: cutlass.Int32,
        M_cap: cutlass.Int32,
        D: cutlass.Int32,
        n_d_tiles: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _gather_rows_batched_kernel(
            x_ptr, positions_ptr, counts_ptr, out_ptr, L, M_cap, D, n_d_tiles
        ).launch(
            grid=(grid_x, 1, 1),
            block=(_CTA_D, 1, 1),
            stream=stream,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(16),
        cutlass.Int32(8),
        cutlass.Int32(128),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"elem_bytes": eb}


def make_scatter_rows_batched_kernel(dtype: str = "float32", accumulate: bool = False):
    """CuTe DSL factory for deterministic zero-atomic ``scatter_rows_batched``."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    dt = _validate_fp_dtype(dtype, "dtype")
    acc = bool(accumulate)
    eb = 4 if dt == "float32" else 2

    @cute.kernel
    def _scatter_rows_batched_kernel(
        dst_ptr: cutlass.Int64,
        src_ptr: cutlass.Int64,
        positions_ptr: cutlass.Int64,
        counts_ptr: cutlass.Int64,
        L: cutlass.Int32,
        M_cap: cutlass.Int32,
        D: cutlass.Int32,
        n_d_tiles: cutlass.Int32,
    ):
        cta, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        bj = cta // n_d_tiles
        dtile = cta - bj * n_d_tiles
        d = dtile * cutlass.Int32(_CTA_D) + tid
        if d < D:
            b = bj // M_cap
            j = bj - b * M_cap
            cnt_p = cute.make_ptr(
                cutlass.Int32,
                counts_ptr + cutlass.Int64(b) * cutlass.Int64(4),
                cutlass.AddressSpace.gmem,
                assumed_align=4,
            )
            cnt = cute.make_tensor(cnt_p, (1,))[0]
            if cnt < cutlass.Int32(0):
                cnt = cutlass.Int32(0)
            if cnt > M_cap:
                cnt = M_cap

            if j < cnt:
                bj64 = cutlass.Int64(bj)
                pos_p = cute.make_ptr(
                    cutlass.Int32,
                    positions_ptr + bj64 * cutlass.Int64(4),
                    cutlass.AddressSpace.gmem,
                    assumed_align=4,
                )
                pos = cute.make_tensor(pos_p, (1,))[0]
                if pos >= cutlass.Int32(0) and pos < L:
                    D64 = cutlass.Int64(D)
                    d64 = cutlass.Int64(d)
                    src_addr = src_ptr + (bj64 * D64 + d64) * cutlass.Int64(eb)
                    bt64 = cutlass.Int64(b) * cutlass.Int64(L) + cutlass.Int64(pos)
                    dst_addr = dst_ptr + (bt64 * D64 + d64) * cutlass.Int64(eb)

                    if cutlass.const_expr(not acc):
                        if cutlass.const_expr(eb == 4):
                            sp = cute.make_ptr(cutlass.Uint32, src_addr, cutlass.AddressSpace.gmem, assumed_align=4)
                            dp = cute.make_ptr(cutlass.Uint32, dst_addr, cutlass.AddressSpace.gmem, assumed_align=4)
                            cute.make_tensor(dp, (1,))[0] = cute.make_tensor(sp, (1,))[0]
                        else:
                            sp = cute.make_ptr(cutlass.Uint16, src_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                            dp = cute.make_ptr(cutlass.Uint16, dst_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                            cute.make_tensor(dp, (1,))[0] = cute.make_tensor(sp, (1,))[0]
                    elif cutlass.const_expr(dt == "float32"):
                        sp = cute.make_ptr(cutlass.Float32, src_addr, cutlass.AddressSpace.gmem, assumed_align=4)
                        dp = cute.make_ptr(cutlass.Float32, dst_addr, cutlass.AddressSpace.gmem, assumed_align=4)
                        cute.make_tensor(dp, (1,))[0] = (
                            cute.make_tensor(dp, (1,))[0] + cute.make_tensor(sp, (1,))[0]
                        )
                    elif cutlass.const_expr(dt == "bfloat16"):
                        sp = cute.make_ptr(cutlass.BFloat16, src_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                        dp = cute.make_ptr(cutlass.BFloat16, dst_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                        sv = cutlass.Float32(cute.make_tensor(sp, (1,))[0])
                        dv = cutlass.Float32(cute.make_tensor(dp, (1,))[0])
                        cute.make_tensor(dp, (1,))[0] = cutlass.BFloat16(dv + sv)
                    else:
                        sp = cute.make_ptr(cutlass.Float16, src_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                        dp = cute.make_ptr(cutlass.Float16, dst_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                        sv = cutlass.Float32(cute.make_tensor(sp, (1,))[0])
                        dv = cutlass.Float32(cute.make_tensor(dp, (1,))[0])
                        cute.make_tensor(dp, (1,))[0] = cutlass.Float16(dv + sv)

    @cute.jit
    def _launch(
        dst_ptr: cutlass.Int64,
        src_ptr: cutlass.Int64,
        positions_ptr: cutlass.Int64,
        counts_ptr: cutlass.Int64,
        L: cutlass.Int32,
        M_cap: cutlass.Int32,
        D: cutlass.Int32,
        n_d_tiles: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _scatter_rows_batched_kernel(
            dst_ptr, src_ptr, positions_ptr, counts_ptr, L, M_cap, D, n_d_tiles
        ).launch(
            grid=(grid_x, 1, 1),
            block=(_CTA_D, 1, 1),
            stream=stream,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(16),
        cutlass.Int32(8),
        cutlass.Int32(128),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"dtype": dt, "accumulate": acc}


__all__ = [
    "make_gather_rows_batched_kernel",
    "make_prefix_chunk_indices_kernel",
    "make_scatter_rows_batched_kernel",
    "make_segment_broadcast_kernel",
    "make_segment_reduce_add_kernel",
]
