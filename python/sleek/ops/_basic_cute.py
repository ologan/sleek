# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CuTe DSL Layer-2 AOT kernels for explicit ``sleek.ops.{cast,copy_strided}`` (zero raw PTX)."""
# NOTE: No `from __future__ import annotations` — breaks @cute.kernel/@cute.jit under CuTe 4.9.0 FrontendNext.

_BLOCK = 256


def make_cast_kernel(src_dt: str, dst_dt: str):
    """Build a 1-D contiguous elementwise dtype-cast kernel between ``float32``/``bfloat16``/``float16``."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    _MAP = {
        "float32": cutlass.Float32,
        "bfloat16": cutlass.BFloat16,
        "float16": cutlass.Float16,
    }
    _ALIGN = {
        "float32": 4,
        "bfloat16": 2,
        "float16": 2,
    }
    in_ct = _MAP[src_dt]
    out_ct = _MAP[dst_dt]
    in_align = _ALIGN[src_dt]
    out_align = _ALIGN[dst_dt]

    @cute.kernel
    def _cast_kernel(
        x_ptr: cutlass.Int64,
        y_ptr: cutlass.Int64,
        n: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        i = cutlass.Int64(bidx) * cutlass.Int64(_BLOCK) + cutlass.Int64(tidx)
        if i < cutlass.Int64(n):
            px = cute.make_ptr(in_ct, x_ptr, cutlass.AddressSpace.gmem, assumed_align=in_align)
            py = cute.make_ptr(out_ct, y_ptr, cutlass.AddressSpace.gmem, assumed_align=out_align)
            tx = cute.make_tensor(px, (n,))
            ty = cute.make_tensor(py, (n,))
            ty[i] = tx[i].to(cutlass.Float32).to(out_ct)

    @cute.jit
    def _launch(
        x_ptr: cutlass.Int64,
        y_ptr: cutlass.Int64,
        n: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        grid_x = (n + _BLOCK - 1) // _BLOCK
        _cast_kernel(x_ptr, y_ptr, n).launch(
            grid=(grid_x, 1, 1),
            block=(_BLOCK, 1, 1),
            stream=stream,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
    )
    return _launch, fake_args


def make_copy_strided_2d_kernel(elem_bytes: int):
    """Build a 2-D strided-to-contiguous copy kernel parameterized by element byte width (1/2/4/8)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    _WIDTH = {
        1: cutlass.Uint8,
        2: cutlass.Uint16,
        4: cutlass.Uint32,
        8: cutlass.Uint64,
    }
    eb = int(elem_bytes)
    u_ct = _WIDTH[eb]

    @cute.kernel
    def _copy_2d_kernel(
        src_ptr: cutlass.Int64,
        dst_ptr: cutlass.Int64,
        rows: cutlass.Int32,
        cols: cutlass.Int32,
        row_stride: cutlass.Int32,
        col_stride: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        idx = cutlass.Int64(bidx) * cutlass.Int64(_BLOCK) + cutlass.Int64(tidx)
        total = cutlass.Int64(rows) * cutlass.Int64(cols)
        if idx < total:
            cols64 = cutlass.Int64(cols)
            r = idx // cols64
            c = idx - r * cols64
            ps = cute.make_ptr(u_ct, src_ptr, cutlass.AddressSpace.gmem, assumed_align=eb)
            pd = cute.make_ptr(u_ct, dst_ptr, cutlass.AddressSpace.gmem, assumed_align=eb)
            src_off = r * cutlass.Int64(row_stride) + c * cutlass.Int64(col_stride)
            ts = cute.make_tensor(ps, (src_off + cutlass.Int64(1),))
            td = cute.make_tensor(pd, (total,))
            td[idx] = ts[src_off]

    @cute.jit
    def _launch(
        src_ptr: cutlass.Int64,
        dst_ptr: cutlass.Int64,
        rows: cutlass.Int32,
        cols: cutlass.Int32,
        row_stride: cutlass.Int32,
        col_stride: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        total = rows * cols
        grid_x = (total + _BLOCK - 1) // _BLOCK
        _copy_2d_kernel(src_ptr, dst_ptr, rows, cols, row_stride, col_stride).launch(
            grid=(grid_x, 1, 1),
            block=(_BLOCK, 1, 1),
            stream=stream,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
    )
    return _launch, fake_args
