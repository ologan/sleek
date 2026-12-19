# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""A small CuTe DSL kernel for Sleek's graph and launch tests (a toy: it tests the API, not performance).

`axpy()` returns a TVM-FFI function `f(x, y, a)`: y = y * a + x over float32[N], launched on the current stream.
"""
import functools

N = 4096


@functools.cache
def axpy():
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import Float32


    class Axpy:
        @cute.jit
        def __call__(self, mX: cute.Tensor, mY: cute.Tensor, a: Float32, stream: cuda.CUstream):
            self.kernel(mX, mY, a).launch(grid=[N // 128, 1, 1], block=[128, 1, 1], stream=stream)

        @cute.kernel
        def kernel(self, mX: cute.Tensor, mY: cute.Tensor, a: Float32):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            i = bidx * 128 + tidx
            mY[i] = mY[i] * a + mX[i]

    def fake():
        return cute.runtime.make_fake_tensor(Float32, (N,), stride=(1,), assumed_align=16)

    return cute.compile(Axpy(), fake(), fake(), Float32(0), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                        options="--enable-tvm-ffi")
