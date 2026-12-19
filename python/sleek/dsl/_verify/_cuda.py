# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure Sleek + NumPy CUDA tensor helpers for ``sleek.dsl._verify`` (zero PyTorch)."""
from __future__ import annotations

from typing import Any

import numpy as np


def _sleek():
    import importlib
    return importlib.import_module("sleek")


def dtype_of(name: str):
    """Map a Sleek / DSL dtype name string to a ``sleek`` dtype object."""
    sl = _sleek()
    m = {
        "float32": sl.float32, "f32": sl.float32,
        "float16": sl.float16, "f16": sl.float16, "fp16": sl.float16,
        "bfloat16": sl.bfloat16, "bf16": sl.bfloat16,
        "int64": sl.int64, "i64": sl.int64,
        "int32": sl.int32, "i32": sl.int32,
        "int16": sl.int16, "i16": sl.int16,
        "uint32": sl.uint32, "u32": sl.uint32,
        "uint16": sl.uint16, "u16": sl.uint16,
        "uint8": sl.uint8, "u8": sl.uint8,
        "float8_e4m3fn": sl.float8_e4m3fn, "e4m3": sl.float8_e4m3fn, "fp8_e4m3": sl.float8_e4m3fn,
        "float8_e5m2": sl.float8_e5m2, "e5m2": sl.float8_e5m2, "fp8_e5m2": sl.float8_e5m2,
        "float8_e8m0fnu": sl.uint8, "e8m0": sl.uint8, "sf": sl.uint8,
        "float4_e2m1fn": sl.uint8, "e2m1": sl.uint8,
    }
    key = str(name)
    if key in m:
        return m[key]
    raise KeyError(f"_verify._cuda.dtype_of: unknown dtype {name!r}")


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round float32 NumPy array to BF16 raw uint16 bits (IEEE round-to-nearest-even)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    u16 = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
    return u16


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def from_np(arr: np.ndarray, dt_name: str | None = None, *, raw_bf16_u16: bool = False):
    """Upload a NumPy array to a Sleek CUDA tensor (zero PyTorch)."""
    sl = _sleek()
    a = np.asarray(arr)
    if dt_name is None:
        return sl.from_numpy(np.ascontiguousarray(a)).to("cuda")
    sdt = dtype_of(dt_name)
    if sdt is sl.bfloat16:
        u16 = np.ascontiguousarray(a, dtype=np.uint16) if raw_bf16_u16 else f32_to_bf16_u16(a)
        return sl.from_numpy(u16).view(sl.bfloat16).to("cuda")
    if sdt is sl.float8_e4m3fn or sdt is sl.float8_e5m2:
        return sl.from_numpy(np.ascontiguousarray(a, dtype=np.uint8)).view(sdt).to("cuda")
    np_map = {
        sl.float32: np.float32,
        sl.float16: np.float16,
        sl.int64: np.int64,
        sl.int32: np.int32,
        sl.int16: np.int16,
        sl.uint32: np.uint32,
        sl.uint16: np.uint16,
        sl.uint8: np.uint8,
    }
    np_dt = np_map.get(sdt)
    if np_dt is not None:
        a = np.ascontiguousarray(a, dtype=np_dt)
    else:
        a = np.ascontiguousarray(a)
    return sl.from_numpy(a).to("cuda")


def zeros(shape: tuple[int, ...] | list[int], dt_name: str):
    """Allocate a zero-initialized Sleek CUDA tensor."""
    sl = _sleek()
    return sl.zeros(tuple(int(x) for x in shape), dtype=dtype_of(dt_name), device="cuda")


def empty(shape: tuple[int, ...] | list[int], dt_name: str):
    """Allocate a Sleek CUDA tensor (zero-initialized via sleek.zeros for determinism)."""
    return zeros(shape, dt_name)


def full_bytes(shape: tuple[int, ...] | list[int], fill: int, dt_name: str):
    """Allocate a Sleek CUDA tensor whose underlying storage bytes are initialized to ``fill``."""
    sl = _sleek()
    sdt = dtype_of(dt_name)
    sh = tuple(int(x) for x in shape)
    elem_bytes = {
        sl.float32: 4, sl.int32: 4, sl.uint32: 4,
        sl.int64: 8,
        sl.bfloat16: 2, sl.float16: 2, sl.int16: 2, sl.uint16: 2,
        sl.uint8: 1, sl.float8_e4m3fn: 1, sl.float8_e5m2: 1,
    }[sdt]
    raw = sl.zeros((int(np.prod(sh)) * elem_bytes,) if sh else (elem_bytes,), dtype=sl.uint8, device="cuda")
    if fill:
        raw.fill_(int(fill) & 0xFF)
    return raw.view(sdt).reshape(sh) if hasattr(raw, "reshape") else raw.view(sdt).view(*sh)


def full_scalar(val: int | float, dt_name: str, shape: tuple[int, ...] = (1,)):
    """Allocate a Sleek CUDA tensor filled with scalar ``val``."""
    sdt = dtype_of(dt_name)
    sl = _sleek()
    if sdt is sl.bfloat16:
        arr = np.full(shape, float(val), dtype=np.float32)
        return from_np(arr, "bfloat16")
    np_dt = {
        sl.float32: np.float32, sl.float16: np.float16,
        sl.int32: np.int32, sl.int64: np.int64,
        sl.uint32: np.uint32, sl.uint16: np.uint16, sl.uint8: np.uint8,
    }.get(sdt, np.float32)
    return from_np(np.full(shape, val, dtype=np_dt), dt_name)


def to_np(t, *, raw_bf16_u16: bool = False) -> np.ndarray:
    """Copy a Sleek CUDA tensor to a contiguous CPU NumPy array (handles transposed views without device strided-copy)."""
    sl = _sleek()
    inv_perm = None
    c = t
    if not c.is_contiguous():
        st = c.stride()
        sh = c.shape
        order = sorted(range(c.ndim), key=lambda i: (-st[i], -sh[i]))
        cand = c.permute(*order)
        if cand.is_contiguous():
            c = cand
            inv_perm = [0] * len(order)
            for new_i, old_i in enumerate(order):
                inv_perm[old_i] = new_i
        else:
            c = c.contiguous()
    h = c.to("cpu")
    if c.dtype is sl.bfloat16:
        u16 = h.view(sl.uint16).numpy()
        arr = u16 if raw_bf16_u16 else bf16_u16_to_f32(u16)
    elif c.dtype is sl.float8_e4m3fn or c.dtype is sl.float8_e5m2:
        arr = h.view(sl.uint8).numpy()
    else:
        arr = h.numpy()
    if inv_perm is not None:
        arr = np.ascontiguousarray(arr.transpose(*inv_perm))
    return arr


def synchronize() -> None:
    _sleek().cuda.synchronize()


def current_stream_cu():
    """Return ``cuda.bindings.driver.CUstream`` for the current Sleek CUDA stream."""
    import importlib
    import cuda.bindings.driver as cuda_driver
    native = importlib.import_module("sleek._native")
    return cuda_driver.CUstream(native.current_stream_handle())


def refill_bytes(t, fill: int) -> None:
    """Fill a contiguous Sleek CUDA tensor's underlying bytes with ``fill``."""
    sl = _sleek()
    if t.dtype is sl.float32 and t.numel() == 1 and fill == 0:
        t.zero_()
        return
    if t.is_contiguous():
        t.view(sl.uint8).fill_(int(fill) & 0xFF)
    else:
        # Column-major (transposed) tensor shares contiguous storage with its transpose
        tr = t.transpose(0, 1)
        if tr.is_contiguous():
            tr.view(sl.uint8).fill_(int(fill) & 0xFF)
        else:
            # 3-D (rows, cols, 1) transposed along (0, 1)
            tr3 = t.permute(1, 0, 2)
            if tr3.is_contiguous():
                tr3.view(sl.uint8).fill_(int(fill) & 0xFF)
            else:
                raise RuntimeError(f"refill_bytes: unsupported non-contiguous layout shape={t.shape} stride={t.stride()}")
