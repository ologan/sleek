# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch, zero-CuTe-DSL, zero-nvcc GPU utility kernels for ``sleek.remote``.

Uses ONLY Python stdlib + ``ctypes`` + ``numpy`` + ``libcuda.so.1``.
Pre-authored forward-compatible PTX (``.version 7.0`` / ``.target sm_70``) is JIT-compiled
by the CUDA driver via ``cuModuleLoadData`` — identical on SM120 RTX 5070 Ti and SM100 B200.

Provides:
  - ``sleek_fill_u32``: Counter-based SplitMix64 deterministic GPU buffer fill across 6 modes
    (raw u32, unit BF16, unit F32, safe E4M3FN, safe E8M0, packed E2M1x2), 100% bit-identical
    to ``ref_fill_u32_numpy``.
  - ``sleek_checksum_stats``: Single-pass grid-stride order-independent 128-bit position-sensitive
    checksum + exact NaN/Inf counter across 5 dtypes (F32, BF16, F16, E4M3FN, U8), 100%
    bit-identical to ``ref_checksum_stats_numpy``.
"""
from __future__ import annotations

import ctypes
from typing import Any

import numpy as np

from .runner import _CudaDriver

# Fill modes for sleek_fill_u32
MODE_RAW_U32 = 0
MODE_BF16_UNIT = 1
MODE_F32_UNIT = 2
MODE_E4M3_SAFE = 3
MODE_E8M0_SAFE = 4
MODE_E2M1_X2 = 5

ALL_FILL_MODES = (
    MODE_RAW_U32,
    MODE_BF16_UNIT,
    MODE_F32_UNIT,
    MODE_E4M3_SAFE,
    MODE_E8M0_SAFE,
    MODE_E2M1_X2,
)

# Dtype codes for sleek_checksum_stats
DT_F32 = 0
DT_BF16 = 1
DT_F16 = 2
DT_E4M3 = 3
DT_U8 = 4

ALL_CHECKSUM_DTYPES = (
    DT_F32,
    DT_BF16,
    DT_F16,
    DT_E4M3,
    DT_U8,
)

_DTYPE_ELEM_BYTES = {
    DT_F32: 4,
    DT_BF16: 2,
    DT_F16: 2,
    DT_E4M3: 1,
    DT_U8: 1,
}

_SM64_C0 = np.uint64(0x9E3779B97F4A7C15)
_SM64_C1 = np.uint64(0xBF58476D1CE4E5B9)
_SM64_C2 = np.uint64(0x94D049BB133111EB)

_FAST_KERNELS_PTX = r"""
.version 7.0
.target sm_70
.address_size 64

.visible .entry sleek_fill_u32(
    .param .u64 p_dst,
    .param .u64 p_n_u32,
    .param .u64 p_seed,
    .param .u32 p_mode
)
{
    .reg .pred %p<6>;
    .reg .u32 %r<16>;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<16>;
    .reg .s64 %rds<2>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_n_u32];
    ld.param.u64 %rd2, [p_seed];
    ld.param.u32 %r0, [p_mode];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %nctaid.x;

    mul.wide.u32 %rd3, %r1, %r2;
    cvt.u64.u32 %rd4, %r3;
    add.u64 %rd3, %rd3, %rd4;          // idx
    mul.wide.u32 %rd5, %r4, %r2;       // stride

    mov.u64 %rd10, 0x9E3779B97F4A7C15;
    mov.u64 %rd11, 0xBF58476D1CE4E5B9;
    mov.u64 %rd12, 0x94D049BB133111EB;

L_FILL_LOOP:
    setp.ge.u64 %p0, %rd3, %rd1;
    @%p0 bra L_FILL_DONE;

    // SplitMix64(seed ^ (idx * 0x9E3779B97F4A7C15))
    mul.lo.u64 %rd6, %rd3, %rd10;
    xor.b64 %rd6, %rd2, %rd6;
    shr.u64 %rd7, %rd6, 30;
    xor.b64 %rd6, %rd6, %rd7;
    mul.lo.u64 %rd6, %rd6, %rd11;
    shr.u64 %rd7, %rd6, 27;
    xor.b64 %rd6, %rd6, %rd7;
    mul.lo.u64 %rd6, %rd6, %rd12;
    shr.u64 %rd7, %rd6, 31;
    xor.b64 %rd6, %rd6, %rd7;          // h

    cvt.u32.u64 %r10, %rd6;            // MODE_RAW_U32 (0) & MODE_E2M1_X2 (5)

    setp.eq.u32 %p1, %r0, 1;
    @%p1 bra L_MODE_BF16;
    setp.eq.u32 %p2, %r0, 2;
    @%p2 bra L_MODE_F32;
    setp.eq.u32 %p3, %r0, 3;
    @%p3 bra L_MODE_E4M3;
    setp.eq.u32 %p4, %r0, 4;
    @%p4 bra L_MODE_E8M0;
    bra L_FILL_STORE;

L_MODE_BF16:
    // Two packed BF16 values with sign=b15, exp in {123,124,125,126}, mant=b6..0
    and.b32 %r11, %r10, 0x807F807F;
    and.b32 %r12, %r10, 0x01800180;
    add.u32 %r12, %r12, 0x3D803D80;
    or.b32 %r10, %r11, %r12;
    bra L_FILL_STORE;

L_MODE_F32:
    // Signed 24-bit integer scaled by exact 2^-23 -> [-1.0, 1.0)
    mov.b64 %rds0, %rd6;
    shr.s64 %rds0, %rds0, 40;
    cvt.s32.s64 %rs0, %rds0;
    cvt.rn.f32.s32 %f0, %rs0;
    mul.rn.f32 %f0, %f0, 0F34000000;
    mov.b32 %r10, %f0;
    bra L_FILL_STORE;

L_MODE_E4M3:
    // Four packed E4M3FN bytes with sign=b7, exp in {4,5,6,7} (01xx), mant=b2..0
    and.b32 %r11, %r10, 0x9F9F9F9F;
    or.b32 %r10, %r11, 0x20202020;
    bra L_FILL_STORE;

L_MODE_E8M0:
    // Four packed E8M0 scale bytes in [124, 130] (2^-3 .. 2^+3)
    and.b32 %r11, %r10, 0xFF;
    rem.u32 %r11, %r11, 7;
    add.u32 %r11, %r11, 124;

    shr.u32 %r12, %r10, 8;
    and.b32 %r12, %r12, 0xFF;
    rem.u32 %r12, %r12, 7;
    add.u32 %r12, %r12, 124;
    shl.b32 %r12, %r12, 8;
    or.b32 %r11, %r11, %r12;

    shr.u32 %r12, %r10, 16;
    and.b32 %r12, %r12, 0xFF;
    rem.u32 %r12, %r12, 7;
    add.u32 %r12, %r12, 124;
    shl.b32 %r12, %r12, 16;
    or.b32 %r11, %r11, %r12;

    shr.u32 %r12, %r10, 24;
    rem.u32 %r12, %r12, 7;
    add.u32 %r12, %r12, 124;
    shl.b32 %r12, %r12, 24;
    or.b32 %r10, %r11, %r12;
    bra L_FILL_STORE;

L_FILL_STORE:
    shl.b64 %rd8, %rd3, 2;
    add.u64 %rd8, %rd0, %rd8;
    st.global.u32 [%rd8], %r10;

    add.u64 %rd3, %rd3, %rd5;
    bra L_FILL_LOOP;

L_FILL_DONE:
    ret;
}

.visible .entry sleek_checksum_stats(
    .param .u64 p_src,
    .param .u64 p_n_bytes,
    .param .u32 p_dtype_code,
    .param .u64 p_out_stats
)
{
    .shared .align 8 .u64 smem_xor[256];
    .shared .align 8 .u64 smem_sum[256];
    .shared .align 8 .u64 smem_nan[256];
    .shared .align 8 .u64 smem_inf[256];

    .reg .pred %p<10>;
    .reg .u16 %rh<2>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<28>;

    ld.param.u64 %rd0, [p_src];
    ld.param.u64 %rd1, [p_n_bytes];
    ld.param.u32 %r0, [p_dtype_code];
    ld.param.u64 %rd2, [p_out_stats];

    // Determine n_elems from n_bytes and dtype_code
    // DT_F32=0 (4B), DT_BF16=1 (2B), DT_F16=2 (2B), DT_E4M3=3 (1B), DT_U8=4 (1B)
    mov.u64 %rd3, %rd1;                // default 1B
    setp.eq.u32 %p0, %r0, 0;
    @%p0 shr.u64 %rd3, %rd1, 2;
    setp.eq.u32 %p1, %r0, 1;
    setp.eq.u32 %p2, %r0, 2;
    or.pred %p1, %p1, %p2;
    @%p1 shr.u64 %rd3, %rd1, 1;        // %rd3 = n_elems

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %nctaid.x;

    mul.wide.u32 %rd4, %r1, %r2;
    cvt.u64.u32 %rd5, %r3;
    add.u64 %rd4, %rd4, %rd5;          // idx
    mul.wide.u32 %rd6, %r4, %r2;       // stride

    // Thread accumulators
    mov.u64 %rd7, 0;                   // loc_xor
    mov.u64 %rd8, 0;                   // loc_sum
    mov.u64 %rd9, 0;                   // loc_nan
    mov.u64 %rd10, 0;                  // loc_inf

    mov.u64 %rd11, 0x9E3779B97F4A7C15;
    mov.u64 %rd12, 0xBF58476D1CE4E5B9;
    mov.u64 %rd13, 0x94D049BB133111EB;

L_CHK_LOOP:
    setp.ge.u64 %p0, %rd4, %rd3;
    @%p0 bra L_CHK_REDUCE;

    setp.ne.u32 %p5, %r0, %r0;         // false (is_nan)
    setp.ne.u32 %p6, %r0, %r0;         // false (is_inf)

    setp.eq.u32 %p1, %r0, 0;
    @%p1 bra L_LD_F32;
    setp.eq.u32 %p2, %r0, 1;
    @%p2 bra L_LD_BF16;
    setp.eq.u32 %p3, %r0, 2;
    @%p3 bra L_LD_F16;
    setp.eq.u32 %p4, %r0, 3;
    @%p4 bra L_LD_E4M3;

    // DT_U8 = 4
    add.u64 %rd14, %rd0, %rd4;
    ld.global.u8 %r5, [%rd14];
    and.b32 %r5, %r5, 0xFF;
    bra L_HASH;

L_LD_F32:
    shl.b64 %rd14, %rd4, 2;
    add.u64 %rd14, %rd0, %rd14;
    ld.global.u32 %r5, [%rd14];
    and.b32 %r6, %r5, 0x7FFFFFFF;
    setp.gt.u32 %p5, %r6, 0x7F800000;
    setp.eq.u32 %p6, %r6, 0x7F800000;
    bra L_HASH;

L_LD_BF16:
    shl.b64 %rd14, %rd4, 1;
    add.u64 %rd14, %rd0, %rd14;
    ld.global.u16 %rh0, [%rd14];
    cvt.u32.u16 %r5, %rh0;
    and.b32 %r6, %r5, 0x7FFF;
    setp.gt.u32 %p5, %r6, 0x7F80;
    setp.eq.u32 %p6, %r6, 0x7F80;
    bra L_HASH;

L_LD_F16:
    shl.b64 %rd14, %rd4, 1;
    add.u64 %rd14, %rd0, %rd14;
    ld.global.u16 %rh0, [%rd14];
    cvt.u32.u16 %r5, %rh0;
    and.b32 %r6, %r5, 0x7FFF;
    setp.gt.u32 %p5, %r6, 0x7C00;
    setp.eq.u32 %p6, %r6, 0x7C00;
    bra L_HASH;

L_LD_E4M3:
    add.u64 %rd14, %rd0, %rd4;
    ld.global.u8 %r5, [%rd14];
    and.b32 %r5, %r5, 0xFF;
    and.b32 %r6, %r5, 0x7F;
    setp.eq.u32 %p5, %r6, 0x7F;
    bra L_HASH;

L_HASH:
    @%p5 add.u64 %rd9, %rd9, 1;
    @%p6 add.u64 %rd10, %rd10, 1;

    cvt.u64.u32 %rd15, %r5;            // (uint64_t)bits

    // Digest A: splitmix64((idx * C0) ^ bits)
    mul.lo.u64 %rd16, %rd4, %rd11;
    xor.b64 %rd16, %rd16, %rd15;
    shr.u64 %rd17, %rd16, 30;
    xor.b64 %rd16, %rd16, %rd17;
    mul.lo.u64 %rd16, %rd16, %rd12;
    shr.u64 %rd17, %rd16, 27;
    xor.b64 %rd16, %rd16, %rd17;
    mul.lo.u64 %rd16, %rd16, %rd13;
    shr.u64 %rd17, %rd16, 31;
    xor.b64 %rd16, %rd16, %rd17;
    xor.b64 %rd7, %rd7, %rd16;

    // Digest B: splitmix64(((idx + 1) * C1) ^ bits)
    add.u64 %rd18, %rd4, 1;
    mul.lo.u64 %rd18, %rd18, %rd12;
    xor.b64 %rd18, %rd18, %rd15;
    shr.u64 %rd17, %rd18, 30;
    xor.b64 %rd18, %rd18, %rd17;
    mul.lo.u64 %rd18, %rd18, %rd12;
    shr.u64 %rd17, %rd18, 27;
    xor.b64 %rd18, %rd18, %rd17;
    mul.lo.u64 %rd18, %rd18, %rd13;
    shr.u64 %rd17, %rd18, 31;
    xor.b64 %rd18, %rd18, %rd17;
    add.u64 %rd8, %rd8, %rd18;

    add.u64 %rd4, %rd4, %rd6;
    bra L_CHK_LOOP;

L_CHK_REDUCE:
    // Store thread accumulators to shared memory (blockDim.x == 256)
    cvt.u64.u32 %rd19, %r3;
    shl.b64 %rd19, %rd19, 3;           // tid * 8

    mov.u64 %rd20, smem_xor;
    add.u64 %rd20, %rd20, %rd19;
    st.shared.u64 [%rd20], %rd7;

    mov.u64 %rd21, smem_sum;
    add.u64 %rd21, %rd21, %rd19;
    st.shared.u64 [%rd21], %rd8;

    mov.u64 %rd22, smem_nan;
    add.u64 %rd22, %rd22, %rd19;
    st.shared.u64 [%rd22], %rd9;

    mov.u64 %rd23, smem_inf;
    add.u64 %rd23, %rd23, %rd19;
    st.shared.u64 [%rd23], %rd10;

    bar.sync 0;

    mov.u32 %r7, 128;                  // s = 128
L_RED_LOOP:
    setp.eq.u32 %p7, %r7, 0;
    @%p7 bra L_RED_DONE;

    setp.lt.u32 %p8, %r3, %r7;
    @!%p8 bra L_RED_NEXT;

    cvt.u64.u32 %rd24, %r7;
    shl.b64 %rd24, %rd24, 3;           // s * 8

    add.u64 %rd25, %rd20, %rd24;
    ld.shared.u64 %rd26, [%rd25];
    xor.b64 %rd7, %rd7, %rd26;
    st.shared.u64 [%rd20], %rd7;

    add.u64 %rd25, %rd21, %rd24;
    ld.shared.u64 %rd26, [%rd25];
    add.u64 %rd8, %rd8, %rd26;
    st.shared.u64 [%rd21], %rd8;

    add.u64 %rd25, %rd22, %rd24;
    ld.shared.u64 %rd26, [%rd25];
    add.u64 %rd9, %rd9, %rd26;
    st.shared.u64 [%rd22], %rd9;

    add.u64 %rd25, %rd23, %rd24;
    ld.shared.u64 %rd26, [%rd25];
    add.u64 %rd10, %rd10, %rd26;
    st.shared.u64 [%rd23], %rd10;

L_RED_NEXT:
    bar.sync 0;
    shr.u32 %r7, %r7, 1;
    bra L_RED_LOOP;

L_RED_DONE:
    setp.ne.u32 %p9, %r3, 0;
    @%p9 bra L_CHK_EXIT;

    atom.global.xor.b64 %rd27, [%rd2], %rd7;
    atom.global.add.u64 %rd27, [%rd2 + 8], %rd8;
    atom.global.add.u64 %rd27, [%rd2 + 16], %rd9;
    atom.global.add.u64 %rd27, [%rd2 + 24], %rd10;

L_CHK_EXIT:
    ret;
}
"""


def _splitmix64_np(z: np.ndarray) -> np.ndarray:
    """Vectorized uint64 SplitMix64 finalizer (wrapping mod 2^64)."""
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * _SM64_C1
        z = (z ^ (z >> np.uint64(27))) * _SM64_C2
        return z ^ (z >> np.uint64(31))


def ref_fill_u32_numpy(n_u32: int, seed: int, mode: int) -> np.ndarray:
    """CPU NumPy reference producing the exact bit-identical ``uint32`` array as ``sleek_fill_u32``."""
    n = int(n_u32)
    if n < 0:
        raise ValueError(f"n_u32 must be >= 0, got {n}")
    if mode not in ALL_FILL_MODES:
        raise ValueError(f"unsupported fill mode {mode!r}")
    if n == 0:
        return np.empty((0,), dtype=np.uint32)

    idx = np.arange(n, dtype=np.uint64)
    seed_u64 = np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF)
    with np.errstate(over="ignore"):
        z = seed_u64 ^ (idx * _SM64_C0)
    h = _splitmix64_np(z)

    if mode in (MODE_RAW_U32, MODE_E2M1_X2):
        return (h & np.uint64(0xFFFFFFFF)).astype(np.uint32)

    if mode == MODE_BF16_UNIT:
        w = (h & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        return (w & np.uint32(0x807F807F)) | (np.uint32(0x3D803D80) + (w & np.uint32(0x01800180)))

    if mode == MODE_F32_UNIT:
        s32 = (h.view(np.int64) >> np.int64(40)).astype(np.int32)
        f32 = s32.astype(np.float32) * np.float32(2.0 ** -23)
        return f32.view(np.uint32)

    if mode == MODE_E4M3_SAFE:
        w = (h & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        return (w & np.uint32(0x9F9F9F9F)) | np.uint32(0x20202020)

    if mode == MODE_E8M0_SAFE:
        w = (h & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        b0 = ((w & np.uint32(0xFF)) % np.uint32(7)) + np.uint32(124)
        b1 = (((w >> np.uint32(8)) & np.uint32(0xFF)) % np.uint32(7)) + np.uint32(124)
        b2 = (((w >> np.uint32(16)) & np.uint32(0xFF)) % np.uint32(7)) + np.uint32(124)
        b3 = ((w >> np.uint32(24)) % np.uint32(7)) + np.uint32(124)
        return b0 | (b1 << np.uint32(8)) | (b2 << np.uint32(16)) | (b3 << np.uint32(24))

    raise ValueError(f"unsupported fill mode {mode!r}")


def ref_checksum_stats_numpy(arr: np.ndarray, dtype_code: int) -> tuple[int, int, int, int]:
    """CPU NumPy reference returning the exact bit-identical ``(xor_hash, sum_hash, nan_count, inf_count)``."""
    if dtype_code not in _DTYPE_ELEM_BYTES:
        raise ValueError(f"unsupported dtype_code {dtype_code!r}")
    raw = np.ascontiguousarray(arr).view(np.uint8).ravel()
    elem_bytes = _DTYPE_ELEM_BYTES[dtype_code]
    if raw.size % elem_bytes != 0:
        raise ValueError(f"buffer byte length {raw.size} not divisible by element size {elem_bytes}")
    if raw.size == 0:
        return (0, 0, 0, 0)

    if elem_bytes == 4:
        bits_u = raw.view(np.uint32)
    elif elem_bytes == 2:
        bits_u = raw.view(np.uint16)
    else:
        bits_u = raw

    n_elems = bits_u.size
    idx = np.arange(n_elems, dtype=np.uint64)
    bits_u64 = bits_u.astype(np.uint64)

    with np.errstate(over="ignore"):
        ha = _splitmix64_np((idx * _SM64_C0) ^ bits_u64)
        hb = _splitmix64_np(((idx + np.uint64(1)) * _SM64_C1) ^ bits_u64)
        xor_hash = int(np.bitwise_xor.reduce(ha))
        sum_hash = int(np.add.reduce(hb, dtype=np.uint64))

    if dtype_code == DT_F32:
        abs_b = bits_u & np.uint32(0x7FFFFFFF)
        nan_count = int(np.count_nonzero(abs_b > np.uint32(0x7F800000)))
        inf_count = int(np.count_nonzero(abs_b == np.uint32(0x7F800000)))
    elif dtype_code == DT_BF16:
        abs_b = bits_u & np.uint16(0x7FFF)
        nan_count = int(np.count_nonzero(abs_b > np.uint16(0x7F80)))
        inf_count = int(np.count_nonzero(abs_b == np.uint16(0x7F80)))
    elif dtype_code == DT_F16:
        abs_b = bits_u & np.uint16(0x7FFF)
        nan_count = int(np.count_nonzero(abs_b > np.uint16(0x7C00)))
        inf_count = int(np.count_nonzero(abs_b == np.uint16(0x7C00)))
    elif dtype_code == DT_E4M3:
        abs_b = bits_u & np.uint8(0x7F)
        nan_count = int(np.count_nonzero(abs_b == np.uint8(0x7F)))
        inf_count = 0
    else:
        nan_count = 0
        inf_count = 0

    return (xor_hash, sum_hash, nan_count, inf_count)


class FastGpuOps:
    """Loaded ``CUmodule`` wrapper exposing ``sleek_fill_u32`` and ``sleek_checksum_stats`` via ``libcuda.so.1``."""

    _BLOCK_THREADS = 256
    _MAX_GRID_BLOCKS = 4096

    def __init__(self, driver: _CudaDriver | None = None) -> None:
        self._owns_driver = driver is None
        self.drv = driver if driver is not None else _CudaDriver()
        self.cu = self.drv.cu
        self._configure_driver_api()

        self._mod = ctypes.c_void_p()
        ptx_bytes = _FAST_KERNELS_PTX.encode("ascii") + b"\x00"
        self.drv._chk(
            self.cu.cuModuleLoadData(ctypes.byref(self._mod), ctypes.c_char_p(ptx_bytes)),
            "cuModuleLoadData(fast_kernels)",
        )
        self._fn_fill = ctypes.c_void_p()
        self._fn_checksum = ctypes.c_void_p()
        self.drv._chk(
            self.cu.cuModuleGetFunction(ctypes.byref(self._fn_fill), self._mod, b"sleek_fill_u32"),
            "cuModuleGetFunction(sleek_fill_u32)",
        )
        self.drv._chk(
            self.cu.cuModuleGetFunction(ctypes.byref(self._fn_checksum), self._mod, b"sleek_checksum_stats"),
            "cuModuleGetFunction(sleek_checksum_stats)",
        )
        # Reusable 4 x uint64 device buffer for checksum_stats
        self._d_stats = self.drv.malloc(32)
        self._closed = False

    def _configure_driver_api(self) -> None:
        self.cu.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.cu.cuModuleLoadData.restype = ctypes.c_int
        self.cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        self.cu.cuModuleGetFunction.restype = ctypes.c_int
        self.cu.cuModuleUnload.argtypes = [ctypes.c_void_p]
        self.cu.cuModuleUnload.restype = ctypes.c_int
        self.cu.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,  # f
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,  # grid
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,  # block
            ctypes.c_uint,    # sharedMemBytes
            ctypes.c_void_p,  # hStream
            ctypes.POINTER(ctypes.c_void_p),  # kernelParams
            ctypes.POINTER(ctypes.c_void_p),  # extra
        ]
        self.cu.cuLaunchKernel.restype = ctypes.c_int
        self.cu.cuMemsetD8Async.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t, ctypes.c_void_p]
        self.cu.cuMemsetD8Async.restype = ctypes.c_int
        self.cu.cuMemcpyDtoHAsync_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p]
        self.cu.cuMemcpyDtoHAsync_v2.restype = ctypes.c_int
        self.cu.cuStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.cu.cuStreamSynchronize.restype = ctypes.c_int

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._d_stats:
            self.drv.free(self._d_stats)
            self._d_stats = 0
        if self._mod and self._mod.value:
            self.cu.cuModuleUnload(self._mod)
            self._mod = ctypes.c_void_p()

    def __enter__(self) -> "FastGpuOps":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def fill_u32(
        self,
        dst_ptr: int,
        n_u32: int,
        seed: int,
        mode: int = MODE_RAW_U32,
        *,
        stream: int = 0,
    ) -> None:
        """Launch ``sleek_fill_u32`` asynchronously on ``stream``."""
        n = int(n_u32)
        if n < 0:
            raise ValueError(f"n_u32 must be >= 0, got {n}")
        if mode not in ALL_FILL_MODES:
            raise ValueError(f"unsupported fill mode {mode!r}")
        if n == 0:
            return

        grid_x = min((n + self._BLOCK_THREADS - 1) // self._BLOCK_THREADS, self._MAX_GRID_BLOCKS)
        a_dst = ctypes.c_uint64(int(dst_ptr))
        a_n = ctypes.c_uint64(n)
        a_seed = ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF)
        a_mode = ctypes.c_uint32(int(mode))
        params = (ctypes.c_void_p * 4)(
            ctypes.cast(ctypes.byref(a_dst), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(a_n), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(a_seed), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(a_mode), ctypes.c_void_p),
        )
        self.drv._chk(
            self.cu.cuLaunchKernel(
                self._fn_fill,
                grid_x, 1, 1,
                self._BLOCK_THREADS, 1, 1,
                0,
                ctypes.c_void_p(int(stream)),
                params,
                None,
            ),
            "cuLaunchKernel(sleek_fill_u32)",
        )

    def checksum_stats_async(
        self,
        src_ptr: int,
        n_bytes: int,
        dtype_code: int,
        out_stats_ptr: int | None = None,
        *,
        stream: int = 0,
    ) -> int:
        """Zero ``out_stats_ptr`` (32B) and launch ``sleek_checksum_stats`` asynchronously on ``stream``."""
        if dtype_code not in _DTYPE_ELEM_BYTES:
            raise ValueError(f"unsupported dtype_code {dtype_code!r}")
        nb = int(n_bytes)
        if nb < 0:
            raise ValueError(f"n_bytes must be >= 0, got {nb}")
        elem_bytes = _DTYPE_ELEM_BYTES[dtype_code]
        if nb % elem_bytes != 0:
            raise ValueError(f"n_bytes={nb} not divisible by element size {elem_bytes}")

        dst_stats = int(out_stats_ptr) if out_stats_ptr is not None else self._d_stats
        st_ptr = ctypes.c_void_p(int(stream))
        self.drv._chk(self.cu.cuMemsetD8Async(ctypes.c_uint64(dst_stats), 0, 32, st_ptr), "cuMemsetD8Async")

        n_elems = nb // elem_bytes
        if n_elems == 0:
            return dst_stats

        grid_x = min((n_elems + self._BLOCK_THREADS - 1) // self._BLOCK_THREADS, self._MAX_GRID_BLOCKS)
        a_src = ctypes.c_uint64(int(src_ptr))
        a_nb = ctypes.c_uint64(nb)
        a_dt = ctypes.c_uint32(int(dtype_code))
        a_out = ctypes.c_uint64(dst_stats)
        params = (ctypes.c_void_p * 4)(
            ctypes.cast(ctypes.byref(a_src), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(a_nb), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(a_dt), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(a_out), ctypes.c_void_p),
        )
        self.drv._chk(
            self.cu.cuLaunchKernel(
                self._fn_checksum,
                grid_x, 1, 1,
                self._BLOCK_THREADS, 1, 1,
                0,
                st_ptr,
                params,
                None,
            ),
            "cuLaunchKernel(sleek_checksum_stats)",
        )
        return dst_stats

    def checksum_stats(
        self,
        src_ptr: int,
        n_bytes: int,
        dtype_code: int,
        *,
        stream: int = 0,
    ) -> tuple[int, int, int, int]:
        """Run ``sleek_checksum_stats`` on ``stream``, synchronize, and return ``(xor_hash, sum_hash, nan_count, inf_count)``."""
        dst_stats = self.checksum_stats_async(src_ptr, n_bytes, dtype_code, stream=stream)
        host = np.empty((4,), dtype=np.uint64)
        st_ptr = ctypes.c_void_p(int(stream))
        self.drv._chk(
            self.cu.cuMemcpyDtoHAsync_v2(
                host.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_uint64(dst_stats),
                32,
                st_ptr,
            ),
            "cuMemcpyDtoHAsync_v2(stats)",
        )
        self.drv._chk(self.cu.cuStreamSynchronize(st_ptr), "cuStreamSynchronize(checksum)")
        return (int(host[0]), int(host[1]), int(host[2]), int(host[3]))
