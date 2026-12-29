# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Cached 128-byte CUDA ``CUtensorMap`` TMA descriptor encoders (zero torch/cuda-python)."""
from __future__ import annotations

import ctypes
import threading
from collections import OrderedDict
from typing import Any

from ._helpers import dtype_name

# Official CUDA 13.5 CUtensorMap enums from /usr/local/cuda/include/cuda.h
_CU_TENSOR_MAP_DATA_TYPE_UINT8 = 0
_CU_TENSOR_MAP_DATA_TYPE_FLOAT32 = 7
_CU_TENSOR_MAP_INTERLEAVE_NONE = 0
_CU_TENSOR_MAP_SWIZZLE_NONE = 0
_CU_TENSOR_MAP_SWIZZLE_32B = 1
_CU_TENSOR_MAP_SWIZZLE_64B = 2
_CU_TENSOR_MAP_SWIZZLE_128B = 3
_CU_TENSOR_MAP_L2_PROMOTION_L2_128B = 2
_CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE = 0

_TMA_SWIZZLE_MAP: dict[str, tuple[int, int]] = {
    "none": (_CU_TENSOR_MAP_SWIZZLE_NONE, 256),
    "32b": (_CU_TENSOR_MAP_SWIZZLE_32B, 32),
    "64b": (_CU_TENSOR_MAP_SWIZZLE_64B, 64),
    "128b": (_CU_TENSOR_MAP_SWIZZLE_128B, 128),
}
_U8_COMPAT_DTYPES = ("uint8", "float8_e4m3fn", "float8_e5m2", "int8")

_LIBCUDA_TMAP_LOCK = threading.RLock()
_ENCODE_TILED_FN: Any = None
_TMAP_CACHE: OrderedDict[tuple[Any, ...], bytes] = OrderedDict()
_TMAP_CACHE_MAX = 512


def _tma_pkg_attr(name: str, default: Any) -> Any:
    import sys

    pkg = sys.modules.get("sleek.ptx")
    return getattr(pkg, name, default) if pkg is not None else default


def _tma_device_ordinal(t: Any) -> int:
    dev = getattr(t, "device", None)
    idx = getattr(dev, "index", None)
    if idx is not None:
        return int(idx)
    from .. import cuda

    return int(cuda.current_device())


def _get_cu_tensor_map_encode_tiled() -> Any:
    global _ENCODE_TILED_FN
    if _ENCODE_TILED_FN is not None:
        return _ENCODE_TILED_FN
    with _LIBCUDA_TMAP_LOCK:
        if _ENCODE_TILED_FN is not None:
            return _ENCODE_TILED_FN
        libcuda = ctypes.CDLL("libcuda.so.1")
        fn = libcuda.cuTensorMapEncodeTiled
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        fn.restype = ctypes.c_int
        _ENCODE_TILED_FN = fn
        return fn


def _parse_tma_swizzle(swizzle: str, inner_box_bytes: int, fn_name: str) -> int:
    key = str(swizzle).strip().lower()
    entry = _TMA_SWIZZLE_MAP.get(key)
    if entry is None:
        raise ValueError(f"{fn_name}: unsupported swizzle {swizzle!r} (expected one of {sorted(_TMA_SWIZZLE_MAP)})")
    code, max_inner = entry
    if inner_box_bytes > max_inner:
        raise ValueError(
            f"{fn_name}: inner box size {inner_box_bytes} B exceeds swizzle={key!r} span {max_inner} B"
        )
    return code


def _pin_tma_tensor(tensor: Any) -> None:
    """Pin the backing tensor of an encoded TMA descriptor while CUDA Graph capture is active."""
    from .. import _capture

    if _capture.depth:
        _capture.keep(tensor)


def encode_tma_2d_f32(
    dst: Any,
    *,
    box_m: int = 8,
    box_n: int = 128,
    rows: int | None = None,
    cols: int | None = None,
) -> bytes:
    """Encode and cache a 128-byte 2-D ``CUtensorMap`` for FP32 tensor ``dst`` via ``cuTensorMapEncodeTiled``."""
    if not getattr(dst, "is_cuda", False):
        raise TypeError("encode_tma_2d_f32: dst must live on CUDA")
    if dtype_name(dst) != "float32":
        raise TypeError(f"encode_tma_2d_f32: dst must be float32, got {dtype_name(dst)}")
    if hasattr(dst, "is_contiguous") and not dst.is_contiguous():
        raise ValueError("encode_tma_2d_f32: dst must be contiguous")
    if rows is None or cols is None:
        if len(dst.shape) == 2:
            inferred_rows, inferred_cols = int(dst.shape[0]), int(dst.shape[1])
        elif len(dst.shape) == 1:
            inferred_rows, inferred_cols = 1, int(dst.shape[0])
        else:
            raise ValueError(f"encode_tma_2d_f32 expects 1-D or 2-D tensor, got {tuple(dst.shape)}")
        if rows is None:
            rows = inferred_rows
        if cols is None:
            cols = inferred_cols
    M, N = int(rows), int(cols)
    bm, bn = int(box_m), int(box_n)
    if M <= 0 or N <= 0 or (N % 4) != 0:
        raise ValueError(f"encode_tma_2d_f32 requires M >= 1 and N > 0 divisible by 4 (16B stride), got {(M, N)}")
    if bm <= 0 or bn <= 0 or bm > 256 or bn > 256 or (bn % 4) != 0:
        raise ValueError(f"encode_tma_2d_f32 invalid box dims: box_m={bm}, box_n={bn}")

    ptr = int(dst.data_ptr())
    if (ptr % 16) != 0:
        raise ValueError(f"encode_tma_2d_f32: dst data_ptr {ptr:#x} must be 16-byte aligned")

    dev_ord = _tma_device_ordinal(dst)
    key = (dev_ord, ptr, M, N, bm, bn)
    with _LIBCUDA_TMAP_LOCK:
        hit = _tma_pkg_attr("_TMAP_CACHE", _TMAP_CACHE).get(key)
        if hit is not None:
            _tma_pkg_attr("_TMAP_CACHE", _TMAP_CACHE).move_to_end(key)
    if hit is not None:
        _pin_tma_tensor(dst)
        return hit

    fn = _tma_pkg_attr("_get_cu_tensor_map_encode_tiled", _get_cu_tensor_map_encode_tiled)()
    raw = (ctypes.c_ubyte * 192)()
    base_addr = ctypes.addressof(raw)
    off = (-base_addr) & 63  # CUtensorMap requires 64-byte alignment
    tmap_ptr = ctypes.c_void_p(base_addr + off)

    global_dim = (ctypes.c_uint64 * 2)(N, M)
    global_strides = (ctypes.c_uint64 * 1)(N * 4)
    box_dim = (ctypes.c_uint32 * 2)(bn, bm)
    elem_strides = (ctypes.c_uint32 * 2)(1, 1)

    rc = int(
        fn(
            tmap_ptr,
            _CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
            2,
            ctypes.c_void_p(ptr),
            global_dim,
            global_strides,
            box_dim,
            elem_strides,
            _CU_TENSOR_MAP_INTERLEAVE_NONE,
            _CU_TENSOR_MAP_SWIZZLE_NONE,
            _CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            _CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    )
    if rc != 0:
        raise RuntimeError(
            f"cuTensorMapEncodeTiled failed with CUresult={rc} for shape={(M, N)}, box={(bm, bn)}, ptr={ptr:#x}"
        )
    desc = bytes(raw[off : off + 128])
    with _LIBCUDA_TMAP_LOCK:
        _tma_pkg_attr("_TMAP_CACHE", _TMAP_CACHE)[key] = desc
        if len(_tma_pkg_attr("_TMAP_CACHE", _TMAP_CACHE)) > _TMAP_CACHE_MAX:
            _tma_pkg_attr("_TMAP_CACHE", _TMAP_CACHE).popitem(last=False)
    _pin_tma_tensor(dst)
    return desc


def encode_tma_2d_u8(
    tensor: Any,
    *,
    box_m: int,
    box_n: int,
    rows: int | None = None,
    cols: int | None = None,
    swizzle: str = "128b",
) -> bytes:
    """Encode and cache a 128-byte 2-D ``CUtensorMap`` for 1-byte FP8/uint8 tensors via ``cuTensorMapEncodeTiled``."""
    if not getattr(tensor, "is_cuda", False):
        raise TypeError("encode_tma_2d_u8: tensor must live on CUDA")
    dt = dtype_name(tensor)
    if dt not in _U8_COMPAT_DTYPES:
        raise TypeError(f"encode_tma_2d_u8: tensor must be 1-byte FP8/u8 ({_U8_COMPAT_DTYPES}), got {dt}")
    if hasattr(tensor, "is_contiguous") and not tensor.is_contiguous():
        raise ValueError("encode_tma_2d_u8: tensor must be contiguous")
    if rows is None or cols is None:
        if len(tensor.shape) == 2:
            inferred_rows, inferred_cols = int(tensor.shape[0]), int(tensor.shape[1])
        elif len(tensor.shape) == 1:
            inferred_rows, inferred_cols = 1, int(tensor.shape[0])
        else:
            raise ValueError(f"encode_tma_2d_u8 expects 1-D or 2-D tensor, got {tuple(tensor.shape)}")
        if rows is None:
            rows = inferred_rows
        if cols is None:
            cols = inferred_cols
    M, N = int(rows), int(cols)
    bm, bn = int(box_m), int(box_n)
    if M <= 0 or N <= 0 or (N % 16) != 0:
        raise ValueError(f"encode_tma_2d_u8 requires M >= 1 and N > 0 divisible by 16 (16B stride), got {(M, N)}")
    if bm <= 0 or bn <= 0 or bm > 256 or bn > 256 or (bn % 16) != 0:
        raise ValueError(f"encode_tma_2d_u8 invalid box dims: box_m={bm}, box_n={bn}")
    swz_code = _parse_tma_swizzle(swizzle, bn, "encode_tma_2d_u8")

    ptr = int(tensor.data_ptr())
    if (ptr % 16) != 0:
        raise ValueError(f"encode_tma_2d_u8: tensor data_ptr {ptr:#x} must be 16-byte aligned")

    dev_ord = _tma_device_ordinal(tensor)
    key = ("2d_u8", dev_ord, ptr, M, N, bm, bn, swz_code)
    with _LIBCUDA_TMAP_LOCK:
        hit = _tma_pkg_attr("_TMAP_CACHE", _TMAP_CACHE).get(key)
        if hit is not None:
            _tma_pkg_attr("_TMAP_CACHE", _TMAP_CACHE).move_to_end(key)
    if hit is not None:
        _pin_tma_tensor(tensor)
        return hit

    fn = _tma_pkg_attr("_get_cu_tensor_map_encode_tiled", _get_cu_tensor_map_encode_tiled)()
    raw = (ctypes.c_ubyte * 192)()
    base_addr = ctypes.addressof(raw)
    off = (-base_addr) & 63
    tmap_ptr = ctypes.c_void_p(base_addr + off)

    global_dim = (ctypes.c_uint64 * 2)(N, M)
    global_strides = (ctypes.c_uint64 * 1)(N)
    box_dim = (ctypes.c_uint32 * 2)(bn, bm)
    elem_strides = (ctypes.c_uint32 * 2)(1, 1)

    rc = int(
        fn(
            tmap_ptr,
            _CU_TENSOR_MAP_DATA_TYPE_UINT8,
            2,
            ctypes.c_void_p(ptr),
            global_dim,
            global_strides,
            box_dim,
            elem_strides,
            _CU_TENSOR_MAP_INTERLEAVE_NONE,
            swz_code,
            _CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            _CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    )
    if rc != 0:
        raise RuntimeError(
            f"cuTensorMapEncodeTiled(2d_u8) failed with CUresult={rc} for shape={(M, N)}, "
            f"box={(bm, bn)}, swizzle={swizzle!r}, ptr={ptr:#x}"
        )
    desc = bytes(raw[off : off + 128])
    with _LIBCUDA_TMAP_LOCK:
        _tma_pkg_attr("_TMAP_CACHE", _TMAP_CACHE)[key] = desc
        if len(_tma_pkg_attr("_TMAP_CACHE", _TMAP_CACHE)) > _TMAP_CACHE_MAX:
            _tma_pkg_attr("_TMAP_CACHE", _TMAP_CACHE).popitem(last=False)
    _pin_tma_tensor(tensor)
    return desc


def encode_tma_3d_u8(
    tensor: Any,
    *,
    box_d0: int,
    box_d1: int,
    box_d2: int = 1,
    swizzle: str = "128b",
) -> bytes:
    """Encode and cache a 128-byte 3-D ``CUtensorMap`` for C-contiguous ``[D2, D1, D0]`` 1-byte FP8/uint8 tensors."""
    if not getattr(tensor, "is_cuda", False):
        raise TypeError("encode_tma_3d_u8: tensor must live on CUDA")
    dt = dtype_name(tensor)
    if dt not in _U8_COMPAT_DTYPES:
        raise TypeError(f"encode_tma_3d_u8: tensor must be 1-byte FP8/u8 ({_U8_COMPAT_DTYPES}), got {dt}")
    if hasattr(tensor, "is_contiguous") and not tensor.is_contiguous():
        raise ValueError("encode_tma_3d_u8: tensor must be contiguous")
    if len(tensor.shape) != 3:
        raise ValueError(f"encode_tma_3d_u8 expects 3-D tensor [D2, D1, D0], got {tuple(tensor.shape)}")
    d2, d1, d0 = (int(v) for v in tensor.shape)
    bd0, bd1, bd2 = int(box_d0), int(box_d1), int(box_d2)
    if d2 <= 0 or d1 <= 0 or d0 <= 0 or (d0 % 16) != 0:
        raise ValueError(
            f"encode_tma_3d_u8 requires positive dims with d0 divisible by 16 (16B stride), got {(d2, d1, d0)}"
        )
    if bd0 <= 0 or bd1 <= 0 or bd2 <= 0 or bd0 > 256 or bd1 > 256 or bd2 > 256 or (bd0 % 16) != 0:
        raise ValueError(f"encode_tma_3d_u8 invalid box dims: box=({bd0}, {bd1}, {bd2})")
    swz_code = _parse_tma_swizzle(swizzle, bd0, "encode_tma_3d_u8")

    ptr = int(tensor.data_ptr())
    if (ptr % 16) != 0:
        raise ValueError(f"encode_tma_3d_u8: tensor data_ptr {ptr:#x} must be 16-byte aligned")

    dev_ord = _tma_device_ordinal(tensor)
    key = ("3d_u8", dev_ord, ptr, d2, d1, d0, bd0, bd1, bd2, swz_code)
    with _LIBCUDA_TMAP_LOCK:
        hit = _tma_pkg_attr("_TMAP_CACHE", _TMAP_CACHE).get(key)
        if hit is not None:
            _tma_pkg_attr("_TMAP_CACHE", _TMAP_CACHE).move_to_end(key)
    if hit is not None:
        _pin_tma_tensor(tensor)
        return hit

    fn = _tma_pkg_attr("_get_cu_tensor_map_encode_tiled", _get_cu_tensor_map_encode_tiled)()
    raw = (ctypes.c_ubyte * 192)()
    base_addr = ctypes.addressof(raw)
    off = (-base_addr) & 63
    tmap_ptr = ctypes.c_void_p(base_addr + off)

    global_dim = (ctypes.c_uint64 * 3)(d0, d1, d2)
    global_strides = (ctypes.c_uint64 * 2)(d0, d0 * d1)
    box_dim = (ctypes.c_uint32 * 3)(bd0, bd1, bd2)
    elem_strides = (ctypes.c_uint32 * 3)(1, 1, 1)

    rc = int(
        fn(
            tmap_ptr,
            _CU_TENSOR_MAP_DATA_TYPE_UINT8,
            3,
            ctypes.c_void_p(ptr),
            global_dim,
            global_strides,
            box_dim,
            elem_strides,
            _CU_TENSOR_MAP_INTERLEAVE_NONE,
            swz_code,
            _CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            _CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    )
    if rc != 0:
        raise RuntimeError(
            f"cuTensorMapEncodeTiled(3d_u8) failed with CUresult={rc} for shape={(d2, d1, d0)}, "
            f"box=({bd0}, {bd1}, {bd2}), swizzle={swizzle!r}, ptr={ptr:#x}"
        )
    desc = bytes(raw[off : off + 128])
    with _LIBCUDA_TMAP_LOCK:
        _tma_pkg_attr("_TMAP_CACHE", _TMAP_CACHE)[key] = desc
        if len(_tma_pkg_attr("_TMAP_CACHE", _TMAP_CACHE)) > _TMAP_CACHE_MAX:
            _tma_pkg_attr("_TMAP_CACHE", _TMAP_CACHE).popitem(last=False)
    _pin_tma_tensor(tensor)
    return desc
