# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CuTe DSL ``@cute.kernel`` factory for hardware ``ex2.approx.ftz.f32`` / ``lg2.approx.ftz.f32`` probing.

Intentionally omits ``from __future__ import annotations`` so CuTe ``FrontendNext``
resolves lazily imported annotations cleanly on Python 3.14. Zero top-level third-party imports.
"""
import ctypes
import functools
import threading


def make_approx_ex2_lg2_kernel():
    """Tiny CuTe DSL kernel computing hardware ``ex2.approx.ftz.f32`` and ``lg2.approx.ftz.f32``."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    @cute.kernel
    def _approx_ex2_lg2_kernel(
        x_ptr: cutlass.Int64,
        ex2_ptr: cutlass.Int64,
        lg2_ptr: cutlass.Int64,
        n: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        idx = bid * bdim + tid
        if idx < n:
            t_x = cute.make_tensor(
                cute.make_ptr(cutlass.Float32, x_ptr, cutlass.AddressSpace.gmem, assumed_align=4),
                (n,),
            )
            t_e = cute.make_tensor(
                cute.make_ptr(cutlass.Float32, ex2_ptr, cutlass.AddressSpace.gmem, assumed_align=4),
                (n,),
            )
            t_l = cute.make_tensor(
                cute.make_ptr(cutlass.Float32, lg2_ptr, cutlass.AddressSpace.gmem, assumed_align=4),
                (n,),
            )
            v = t_x[idx]
            t_e[idx] = cute.math.exp2(v, fastmath=True)
            t_l[idx] = cute.math.log2(v, fastmath=True)

    @cute.jit
    def _launch(
        x_ptr: cutlass.Int64,
        ex2_ptr: cutlass.Int64,
        lg2_ptr: cutlass.Int64,
        n: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        blocks = (n + cutlass.Int32(127)) // cutlass.Int32(128)
        _approx_ex2_lg2_kernel(x_ptr, ex2_ptr, lg2_ptr, n).launch(
            grid=(blocks, 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(128),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


class _SfuProbeLauncher:
    __slots__ = ("_cobj", "_entry", "_tls")

    def __init__(self, cobj):
        self._cobj = cobj
        self._entry = cobj.entry
        self._tls = threading.local()

    def launch(self, x_ptr: int, ex2_ptr: int, lg2_ptr: int, n: int, stream_handle: int = 0) -> None:
        st = getattr(self._tls, "state", None)
        if st is None:
            sx = ctypes.c_int64(0)
            se = ctypes.c_int64(0)
            sl = ctypes.c_int64(0)
            sn = ctypes.c_int32(0)
            ss = ctypes.c_void_p(0)
            sr = ctypes.c_int32(0)
            arr = (ctypes.c_void_p * 6)(
                ctypes.addressof(sx),
                ctypes.addressof(se),
                ctypes.addressof(sl),
                ctypes.addressof(sn),
                ctypes.addressof(ss),
                ctypes.addressof(sr),
            )
            st = (sx, se, sl, sn, ss, sr, arr, ctypes.addressof(arr))
            self._tls.state = st
        sx, se, sl, sn, ss, sr, _arr, addr = st
        sx.value = int(x_ptr)
        se.value = int(ex2_ptr)
        sl.value = int(lg2_ptr)
        sn.value = int(n)
        ss.value = int(stream_handle) if stream_handle else 0
        sr.value = 0
        self._entry(addr, 6)
        if sr.value:
            raise RuntimeError(f"approx_ex2_lg2: CuTe AOT launch failed (cudaError {sr.value})")


@functools.lru_cache(maxsize=None)
def get_approx_ex2_lg2_launcher(target: str):
    """Compile (once, cached) and load the CuTe AOT SFU probe launcher for ``target``."""
    from ..._aot import compile_cute_factory_aot, load_aot_cobject

    art = compile_cute_factory_aot(
        "sleek.dsl._device._sfu_probe_cute",
        "make_approx_ex2_lg2_kernel",
        target=str(target),
        name="approx_ex2_lg2",
    )
    return _SfuProbeLauncher(load_aot_cobject(art))


__all__ = ["get_approx_ex2_lg2_launcher", "make_approx_ex2_lg2_kernel"]
