# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Layer-2 Up-Front Precondition Guard Matrix for block-scaled quantizers & scaled Split-K reduction.

Enforces fail-loud shape, divisibility, dtype, scale-factor layout, CUDA-graph capture,
contiguity, grid-dimension, Int32/Uint32 index, writability, CUDA device parity,
anti-aliasing/non-overlap, and exact per-buffer pointer/row-stride alignment invariants
before every kernel launch (zero silent OOB or misaligned-address traps).

Strict Layer-2 DAG: imports only Layer 0..2 modules
(``_dtype``, ``_capture``, ``_errors``, ``_tensor_checks``, ``ptx``).
Zero top-level ``cutlass``, ``cuda``, ``torch``, or ``numpy`` imports.
"""
from __future__ import annotations

import math
from typing import Any

from ... import _capture, _dtype
from ..._errors import CaptureError
from ..._tensor_checks import (
    _check_same_cuda_device,
    _check_writable,
    _ranges_overlap,
    _tensor_byte_range,
)
from ...ptx import dtype_name as _ptx_dtype_name

_MAX_GRID_Y = 65535
_MAX_I32 = 0x7FFFFFFF
_MAX_U32 = 0xFFFFFFFF
_MAX_U32_ALIGN128 = 0xFFFFFF80
_MAX_U64 = (1 << 64) - 1
_MAX_MX_BLOCKS = (1 << 31) - 128
_MAX_NVFP4_ROW_AMAX_BLKS = 0x7FFF8000  # (1 << 31) - 32768
_MAX_NVFP4_PER_ROW_K = 0x7FFFFC00
_MAX_SPLITK_NUMEL = 0xFFFFFFFC
_MAX_SPLITK_K = 0x7FFFFFFF
_MIN_FP32_NORMAL = 2.0**-126
_MAX_FP32_NORMAL = 3.4028234663852886e38

_MX_IN_DTYPES: tuple[str, ...] = ("bfloat16", "float16", "float32")
_MX_DUAL_IN_DTYPES: tuple[str, ...] = ("bfloat16", "float16")
_MX_CODE_DTYPES: tuple[str, ...] = ("float8_e4m3fn", "float8_e5m2", "uint8")
_MX_SCALE_DTYPES: tuple[str, ...] = ("float8_e8m0fnu", "uint8")

_FP8_BLOCK_IN_DTYPES: tuple[str, ...] = ("bfloat16", "float32")
_FP8_BLOCK_CODE_DTYPES: tuple[str, ...] = ("float8_e4m3fn", "uint8")

_NVFP4_IN_DTYPES: tuple[str, ...] = ("bfloat16", "float16", "float32")
_NVFP4_RHT_MODES: tuple[str, ...] = ("none", "row", "col")
_SPLITK_OUT_DTYPES: tuple[str, ...] = ("float32", "bfloat16", "float16")


def _is_bool_like(val: Any) -> bool:
    return isinstance(val, bool) or type(val).__name__ in ("bool", "bool_")


def _strict_int(name: str, val: Any, fn_name: str) -> int:
    if _is_bool_like(val):
        raise TypeError(f"{fn_name}: {name} must be an int (not bool), got {type(val).__name__} ({val!r})")
    if isinstance(val, int):
        return int(val)
    if hasattr(val, "__index__"):
        return int(val.__index__())
    raise TypeError(f"{fn_name}: {name} must be an int (not bool), got {type(val).__name__} ({val!r})")


def _strict_float(name: str, val: Any, fn_name: str) -> float:
    if _is_bool_like(val):
        raise TypeError(f"{fn_name}: {name} must be a real number (not bool), got {type(val).__name__} ({val!r})")
    if isinstance(val, (int, float)):
        return float(val)
    if not isinstance(val, (str, bytes)) and hasattr(val, "__float__"):
        return float(val)
    raise TypeError(f"{fn_name}: {name} must be a real number (not bool), got {type(val).__name__} ({val!r})")


def cutlass_128x4_scale_bytes(mn: int, groups: int) -> int:
    """Return exact byte length of a ``cutlass_128x4`` blocked scale-factor buffer."""
    m_i = _strict_int("mn", mn, "cutlass_128x4_scale_bytes")
    g_i = _strict_int("groups", groups, "cutlass_128x4_scale_bytes")
    if m_i < 0 or g_i < 0:
        raise ValueError(f"cutlass_128x4_scale_bytes requires non-negative dims, got {(m_i, g_i)}")
    if m_i == 0 or g_i == 0:
        return 0
    return ((m_i + 127) // 128) * ((g_i + 3) // 4) * 512


def _tensor_numel(t: Any) -> int:
    numel_fn = getattr(t, "numel", None)
    if callable(numel_fn):
        return int(numel_fn())
    n = 1
    for d in t.shape:
        n *= int(d)
    return n


def _elem_itemsize(t: Any, dt_str: str | None = None) -> int:
    es_fn = getattr(t, "element_size", None)
    if callable(es_fn):
        return int(es_fn())
    return int(_dtype.by_name(dt_str if dt_str is not None else _ptx_dtype_name(t)).itemsize)


def _check_contiguity(name: str, t: Any, fn_name: str) -> None:
    if hasattr(t, "is_contiguous") and not t.is_contiguous():
        raise ValueError(f"{fn_name}: {name} must be contiguous")


def _check_ptr_align(name: str, t: Any, align: int, fn_name: str, *, suffix: str = "") -> None:
    if align <= 1 or not hasattr(t, "data_ptr"):
        return
    ptr = int(t.data_ptr())
    if (ptr % align) != 0:
        raise ValueError(f"{fn_name}: {name} pointer must be {align}-byte aligned{suffix} (got {hex(ptr)})")


def _check_row_stride_align(name: str, t: Any, align: int, fn_name: str, *, dt_str: str | None = None) -> None:
    if align <= 1 or not hasattr(t, "shape") or len(t.shape) != 2:
        return
    stride_attr = getattr(t, "stride", None)
    if callable(stride_attr):
        st = stride_attr()
        row_stride_elems = int(st[0])
    elif isinstance(stride_attr, (tuple, list)) and len(stride_attr) == 2:
        row_stride_elems = int(stride_attr[0])
    else:
        row_stride_elems = int(t.shape[1])
    row_stride_bytes = row_stride_elems * _elem_itemsize(t, dt_str=dt_str)
    if (row_stride_bytes % align) != 0:
        raise ValueError(
            f"{fn_name}: {name} row stride must be {align}-byte aligned (got {row_stride_bytes} bytes)"
        )


def _check_cuda_tensor_basic(name: str, t: Any, want_dts: tuple[str, ...], fn_name: str) -> str:
    if not getattr(t, "is_cuda", False):
        raise TypeError(f"{fn_name}: {name} must live on CUDA")
    got_dt = _ptx_dtype_name(t)
    if got_dt not in want_dts:
        raise TypeError(f"{fn_name}: {name} must have dtype in {want_dts}, got {got_dt!r}")
    _check_contiguity(name, t, fn_name)
    return got_dt


def _check_optional_nvfp4_buf(name: str, t: Any, align: int, fn_name: str) -> None:
    if t is None:
        return
    if not getattr(t, "is_cuda", True):
        raise TypeError(f"{fn_name}: {name} must live on CUDA")
    _check_contiguity(name, t, fn_name)
    _check_ptr_align(name, t, align, fn_name)


def _check_nvfp4_input_meta(
    name: str,
    t: Any,
    *,
    expected_numel: int,
    in_dtype: str | None,
    fn_name: str,
) -> str | None:
    if t is None:
        return in_dtype
    resolved_dt = in_dtype
    if hasattr(t, "dtype"):
        t_dt = _ptx_dtype_name(t)
        if t_dt not in _NVFP4_IN_DTYPES:
            raise TypeError(f"{fn_name}: {name} must have dtype in {_NVFP4_IN_DTYPES}, got {t_dt!r}")
        if in_dtype is not None and t_dt != in_dtype:
            raise TypeError(f"{fn_name}: {name} dtype {t_dt!r} does not match in_dtype {in_dtype!r}")
        resolved_dt = t_dt
    if hasattr(t, "shape"):
        actual_numel = _tensor_numel(t)
        if actual_numel < expected_numel:
            raise ValueError(
                f"{fn_name}: {name} has {actual_numel} elements, fewer than required {expected_numel}"
            )
    return resolved_dt


def _check_same_cuda_device_if_present(items: list[tuple[str, Any]], fn_name: str) -> None:
    with_dev = [(nm, t) for nm, t in items if t is not None and getattr(t, "device", None) is not None]
    if with_dev:
        _check_same_cuda_device(with_dev, fn_name)


def _can_compute_byte_range(t: Any) -> bool:
    if not hasattr(t, "data_ptr"):
        return False
    if not (callable(getattr(t, "numel", None)) or hasattr(t, "shape")):
        return False
    if callable(getattr(t, "element_size", None)):
        return True
    if hasattr(t, "dtype"):
        try:
            _dtype.by_name(_ptx_dtype_name(t))
            return True
        except (TypeError, ValueError):
            return False
    return False


def _buffers_overlap(a: Any, b: Any) -> bool:
    if not (hasattr(a, "data_ptr") and hasattr(b, "data_ptr")):
        return False
    a_has = _can_compute_byte_range(a)
    b_has = _can_compute_byte_range(b)
    if a_has and b_has:
        return _ranges_overlap(a, b)
    if a_has:
        lo, hi = _tensor_byte_range(a)
        return lo < hi and lo <= int(b.data_ptr()) < hi
    if b_has:
        lo, hi = _tensor_byte_range(b)
        return lo < hi and lo <= int(a.data_ptr()) < hi
    return int(a.data_ptr()) == int(b.data_ptr())


def _check_no_overlap(
    read_items: list[tuple[str, Any]],
    write_items: list[tuple[str, Any]],
    fn_name: str,
) -> None:
    live_writes = [(nm, t) for nm, t in write_items if t is not None]
    live_reads = [(nm, t) for nm, t in read_items if t is not None]
    for i in range(len(live_writes)):
        n1, t1 = live_writes[i]
        for j in range(i + 1, len(live_writes)):
            n2, t2 = live_writes[j]
            if _buffers_overlap(t1, t2):
                raise ValueError(f"{fn_name}: output buffers {n1!r} and {n2!r} must not alias or overlap")
    for nr, tr in live_reads:
        for nw, tw in live_writes:
            if _buffers_overlap(tr, tw):
                raise ValueError(f"{fn_name}: input buffer {nr!r} and output buffer {nw!r} must not alias or overlap")


def _validate_mx_dtype_override(
    x: Any,
    in_allowed: tuple[str, ...],
    dtype_name: Any,
    fn_name: str,
) -> tuple[str, tuple[str, ...]]:
    if not getattr(x, "is_cuda", False):
        raise TypeError(f"{fn_name}: x must live on CUDA")
    if hasattr(x, "dtype"):
        in_dt = _ptx_dtype_name(x)
    elif dtype_name is not None:
        in_dt = _ptx_dtype_name(dtype_name)
    else:
        raise TypeError(f"{fn_name}: x must have a dtype attribute")
    if in_dt not in in_allowed:
        raise TypeError(f"{fn_name}: x must have dtype in {in_allowed}, got {in_dt!r}")

    allowed_q_dts: tuple[str, ...] = _MX_CODE_DTYPES
    if dtype_name is not None:
        dn = _ptx_dtype_name(dtype_name)
        if dn in in_allowed:
            if in_dt != dn:
                raise TypeError(f"{fn_name}: x dtype {in_dt!r} does not match dtype_name {dn!r}")
        elif dn in ("float8_e4m3fn", "float8_e5m2"):
            allowed_q_dts = (dn, "uint8")
        else:
            raise TypeError(
                f"{fn_name}: unsupported dtype_name {dtype_name!r}; expected input dtype in {in_allowed} "
                "or MX8 code dtype in ('float8_e4m3fn', 'float8_e5m2')"
            )
    return in_dt, allowed_q_dts


# ---------------------------------------------------------------------------
# 1. MXFP8 Row / Col / Dual Precondition Guards
# ---------------------------------------------------------------------------


def validate_mx8_row_quant(
    x: Any,
    q: Any = None,
    q_sf: Any = None,
    *,
    sf_layout: str = "cutlass_128x4",
    dtype_name: Any = None,
    capturing: bool = False,
) -> tuple[int, int, str]:
    """Validate MXFP8 row-wise (1x32) quantization preconditions.

    Enforces ``1 <= M <= 0x7FFFFFFF``, ``32 <= K <= 0x7FFFFFFF``, ``K % 32 == 0``,
    ``M * (K // 32) <= 2**31 - 128``, ``scale_bytes <= 0x7FFFFFFF``,
    ``sf_layout in {"cutlass_128x4", "flat_2d"}``, ``bf16``/``f16``/``f32`` input, contiguity,
    16 B base ptr & 16 B row-stride alignment on 2-D data tensors ``x``/``q``, 16 B base ptr
    alignment on ``q_sf`` (allowing 1 B row stride on ``MXFP8_FLAT`` ``q_sf`` at ``K=32``),
    output writability, device parity, and non-overlap.
    """
    fn = "validate_mx8_row_quant"
    layout = str(sf_layout).strip().lower()
    if layout not in ("cutlass_128x4", "flat_2d"):
        raise ValueError(f"{fn}: unsupported sf_layout {sf_layout!r}; expected 'cutlass_128x4' or 'flat_2d'")

    if len(x.shape) != 2:
        raise ValueError(f"{fn} expects 2-D tensor [M, K], got {tuple(x.shape)}")
    M = _strict_int("M", x.shape[0], fn)
    K = _strict_int("K", x.shape[1], fn)
    if M < 1 or K < 32 or (K % 32) != 0:
        raise ValueError(f"{fn} requires M >= 1 and K >= 32 divisible by 32, got {(M, K)}")
    if M > _MAX_I32 or K > _MAX_I32:
        raise ValueError(f"{fn}: M and K must be <= {_MAX_I32} (Int32 limit), got {(M, K)}")
    k_blocks = K // 32
    if M * k_blocks > _MAX_MX_BLOCKS:
        raise ValueError(f"{fn}: M * (K // 32) = {M * k_blocks} exceeds Int32 limit {_MAX_MX_BLOCKS}")
    want_scale_bytes = (M * k_blocks) if layout == "flat_2d" else cutlass_128x4_scale_bytes(M, k_blocks)
    if want_scale_bytes > _MAX_I32:
        raise ValueError(f"{fn}: scale_bytes={want_scale_bytes} exceeds Int32 limit {_MAX_I32}")

    in_dt, allowed_q_dts = _validate_mx_dtype_override(x, _MX_IN_DTYPES, dtype_name, fn)
    _check_contiguity("x", x, fn)
    _check_ptr_align("x", x, 16, fn)
    _check_row_stride_align("x", x, 16, fn, dt_str=in_dt)

    eff_cap = bool(capturing) or (_capture.depth > 0)
    if q is None:
        if eff_cap:
            raise CaptureError(f"{fn}: 'q' must be pre-allocated during CUDA Graph capture")
    else:
        if tuple(int(v) for v in q.shape) != (M, K):
            raise ValueError(f"{fn}: q shape {tuple(q.shape)} != {(M, K)}")
        q_dt = _check_cuda_tensor_basic("q", q, allowed_q_dts, fn)
        _check_writable("q", q, fn)
        _check_ptr_align("q", q, 16, fn)
        _check_row_stride_align("q", q, 16, fn, dt_str=q_dt)

    if q_sf is None:
        if eff_cap:
            raise CaptureError(f"{fn}: 'q_sf' must be pre-allocated during CUDA Graph capture")
    else:
        _check_cuda_tensor_basic("q_sf", q_sf, _MX_SCALE_DTYPES, fn)
        _check_writable("q_sf", q_sf, fn)
        _check_ptr_align("q_sf", q_sf, 16, fn)
        if layout == "flat_2d":
            sf_shape = tuple(int(v) for v in q_sf.shape)
            if sf_shape not in ((M, k_blocks), (M * k_blocks,)):
                raise ValueError(
                    f"{fn}: flat_2d q_sf shape {sf_shape} != {(M, k_blocks)} or {(M * k_blocks,)}"
                )
        else:
            if _tensor_numel(q_sf) != want_scale_bytes:
                raise ValueError(
                    f"{fn}: cutlass_128x4 q_sf numel {_tensor_numel(q_sf)} != expected {want_scale_bytes}"
                )

    _check_same_cuda_device_if_present([("x", x), ("q", q), ("q_sf", q_sf)], fn)
    _check_no_overlap([("x", x)], [("q", q), ("q_sf", q_sf)], fn)
    return M, K, in_dt


def validate_mx8_col_quant(
    x: Any,
    q: Any = None,
    q_sf: Any = None,
    *,
    sf_layout: str = "cutlass_128x4",
    dtype_name: Any = None,
    capturing: bool = False,
) -> tuple[int, int, str]:
    """Validate MXFP8 column-wise (32x1) quantization preconditions.

    Enforces ``32 <= M <= 0x7FFFFFFF``, ``M % 32 == 0``, ``16 <= K <= 0x7FFFFFFF``, ``K % 16 == 0``,
    ``(M // 32) * K <= 2**31 - 128``, ``scale_bytes <= 0x7FFFFFFF``, ``sf_layout == "cutlass_128x4"``
    only, ``bf16``/``f16``/``f32`` input, contiguity, 16 B ptr alignment on ``x``/``q``/``q_sf``,
    output writability, device parity, and non-overlap.
    """
    fn = "validate_mx8_col_quant"
    layout = str(sf_layout).strip().lower()
    if layout != "cutlass_128x4":
        raise ValueError(f"{fn}: sf_layout must be 'cutlass_128x4', got {sf_layout!r}")

    if len(x.shape) != 2:
        raise ValueError(f"{fn} expects 2-D tensor [M, K], got {tuple(x.shape)}")
    M = _strict_int("M", x.shape[0], fn)
    K = _strict_int("K", x.shape[1], fn)
    if M < 32 or (M % 32) != 0 or K < 16 or (K % 16) != 0:
        raise ValueError(
            f"{fn} requires M >= 32 divisible by 32 and K >= 16 divisible by 16, got {(M, K)}"
        )
    if M > _MAX_I32 or K > _MAX_I32:
        raise ValueError(f"{fn}: M and K must be <= {_MAX_I32} (Int32 limit), got {(M, K)}")
    m_blocks = M // 32
    if m_blocks * K > _MAX_MX_BLOCKS:
        raise ValueError(f"{fn}: (M // 32) * K = {m_blocks * K} exceeds Int32 limit {_MAX_MX_BLOCKS}")
    want_scale_bytes = cutlass_128x4_scale_bytes(K, m_blocks)
    if want_scale_bytes > _MAX_I32:
        raise ValueError(f"{fn}: scale_bytes={want_scale_bytes} exceeds Int32 limit {_MAX_I32}")

    in_dt, allowed_q_dts = _validate_mx_dtype_override(x, _MX_IN_DTYPES, dtype_name, fn)
    _check_contiguity("x", x, fn)
    _check_ptr_align("x", x, 16, fn)
    _check_row_stride_align("x", x, 16, fn, dt_str=in_dt)

    eff_cap = bool(capturing) or (_capture.depth > 0)
    if q is None:
        if eff_cap:
            raise CaptureError(f"{fn}: 'q' must be pre-allocated during CUDA Graph capture")
    else:
        if tuple(int(v) for v in q.shape) != (M, K):
            raise ValueError(f"{fn}: q shape {tuple(q.shape)} != {(M, K)}")
        q_dt = _check_cuda_tensor_basic("q", q, allowed_q_dts, fn)
        _check_writable("q", q, fn)
        _check_ptr_align("q", q, 16, fn)
        _check_row_stride_align("q", q, 16, fn, dt_str=q_dt)

    if q_sf is None:
        if eff_cap:
            raise CaptureError(f"{fn}: 'q_sf' must be pre-allocated during CUDA Graph capture")
    else:
        _check_cuda_tensor_basic("q_sf", q_sf, _MX_SCALE_DTYPES, fn)
        _check_writable("q_sf", q_sf, fn)
        _check_ptr_align("q_sf", q_sf, 16, fn)
        if _tensor_numel(q_sf) != want_scale_bytes:
            raise ValueError(f"{fn}: cutlass_128x4 q_sf numel {_tensor_numel(q_sf)} != expected {want_scale_bytes}")

    _check_same_cuda_device_if_present([("x", x), ("q", q), ("q_sf", q_sf)], fn)
    _check_no_overlap([("x", x)], [("q", q), ("q_sf", q_sf)], fn)
    return M, K, in_dt


def validate_mx8_dual_quant(
    x: Any,
    qr: Any = None,
    qc: Any = None,
    qr_sf: Any = None,
    qc_sf: Any = None,
    *,
    sf_layout: str = "cutlass_128x4",
    dtype_name: Any = None,
    capturing: bool = False,
) -> tuple[int, int, str]:
    """Validate MXFP8 dual-orientation quantization preconditions.

    Enforces ``32 <= M <= 0x7FFFFFFF``, ``M % 32 == 0``, ``32 <= K <= 0x7FFFFFFF``, ``K % 32 == 0``,
    ``(M // 32) * ((K + 127) // 128) <= 2**31 - 128``, both ``qr_sf`` and ``qc_sf`` byte sizes
    ``<= 0x7FFFFFFF``, ``sf_layout == "cutlass_128x4"`` only, ``bf16``/``f16`` input ONLY, matching
    explicit FP8 dtypes on ``qr``/``qc``, contiguity, 16 B ptr alignment on all 5 buffers, output
    writability, device parity, and non-overlap.
    """
    fn = "validate_mx8_dual_quant"
    layout = str(sf_layout).strip().lower()
    if layout != "cutlass_128x4":
        raise ValueError(f"{fn}: sf_layout must be 'cutlass_128x4', got {sf_layout!r}")

    if len(x.shape) != 2:
        raise ValueError(f"{fn} expects 2-D tensor [M, K], got {tuple(x.shape)}")
    M = _strict_int("M", x.shape[0], fn)
    K = _strict_int("K", x.shape[1], fn)
    if M < 32 or (M % 32) != 0 or K < 32 or (K % 32) != 0:
        raise ValueError(
            f"{fn} requires M >= 32 divisible by 32 and K >= 32 divisible by 32, got {(M, K)}"
        )
    if M > _MAX_I32 or K > _MAX_I32:
        raise ValueError(f"{fn}: M and K must be <= {_MAX_I32} (Int32 limit), got {(M, K)}")
    m_blocks = M // 32
    k_tiles128 = (K + 127) // 128
    if m_blocks * k_tiles128 > _MAX_MX_BLOCKS:
        raise ValueError(
            f"{fn}: (M // 32) * ((K + 127) // 128) = {m_blocks * k_tiles128} exceeds Int32 limit {_MAX_MX_BLOCKS}"
        )
    qr_sf_bytes = cutlass_128x4_scale_bytes(M, K // 32)
    qc_sf_bytes = cutlass_128x4_scale_bytes(K, m_blocks)
    if qr_sf_bytes > _MAX_I32 or qc_sf_bytes > _MAX_I32:
        raise ValueError(
            f"{fn}: scale_bytes (qr_sf={qr_sf_bytes}, qc_sf={qc_sf_bytes}) exceeds Int32 limit {_MAX_I32}"
        )

    in_dt, allowed_q_dts = _validate_mx_dtype_override(x, _MX_DUAL_IN_DTYPES, dtype_name, fn)
    _check_contiguity("x", x, fn)
    _check_ptr_align("x", x, 16, fn)
    _check_row_stride_align("x", x, 16, fn, dt_str=in_dt)

    eff_cap = bool(capturing) or (_capture.depth > 0)
    q_dts: dict[str, str] = {}
    for name, buf in (("qr", qr), ("qc", qc)):
        if buf is None:
            if eff_cap:
                raise CaptureError(f"{fn}: {name!r} must be pre-allocated during CUDA Graph capture")
        else:
            if tuple(int(v) for v in buf.shape) != (M, K):
                raise ValueError(f"{fn}: {name} shape {tuple(buf.shape)} != {(M, K)}")
            b_dt = _check_cuda_tensor_basic(name, buf, allowed_q_dts, fn)
            _check_writable(name, buf, fn)
            _check_ptr_align(name, buf, 16, fn)
            _check_row_stride_align(name, buf, 16, fn, dt_str=b_dt)
            q_dts[name] = b_dt

    if "qr" in q_dts and "qc" in q_dts:
        qr_dt, qc_dt = q_dts["qr"], q_dts["qc"]
        if qr_dt in ("float8_e4m3fn", "float8_e5m2") and qc_dt in ("float8_e4m3fn", "float8_e5m2") and qr_dt != qc_dt:
            raise TypeError(f"{fn}: qr ({qr_dt!r}) and qc ({qc_dt!r}) must have matching FP8 dtypes")

    for name, buf, want_bytes in (
        ("qr_sf", qr_sf, qr_sf_bytes),
        ("qc_sf", qc_sf, qc_sf_bytes),
    ):
        if buf is None:
            if eff_cap:
                raise CaptureError(f"{fn}: {name!r} must be pre-allocated during CUDA Graph capture")
        else:
            _check_cuda_tensor_basic(name, buf, _MX_SCALE_DTYPES, fn)
            _check_writable(name, buf, fn)
            _check_ptr_align(name, buf, 16, fn)
            if _tensor_numel(buf) != want_bytes:
                raise ValueError(f"{fn}: cutlass_128x4 {name} numel {_tensor_numel(buf)} != expected {want_bytes}")

    _check_same_cuda_device_if_present([("x", x), ("qr", qr), ("qc", qc), ("qr_sf", qr_sf), ("qc_sf", qc_sf)], fn)
    _check_no_overlap([("x", x)], [("qr", qr), ("qc", qc), ("qr_sf", qr_sf), ("qc_sf", qc_sf)], fn)
    return M, K, in_dt


# ---------------------------------------------------------------------------
# 2. DeepSeek-V3 FP8 Blockwise (1x128 & 128x128) Precondition Guards
# ---------------------------------------------------------------------------


def validate_fp8_1x128_quant(
    x: Any,
    out_fp8: Any = None,
    out_scale: Any = None,
    *,
    eps: float = 1e-12,
    capturing: bool = False,
) -> tuple[int, int, int, str, float]:
    """Validate FP8 1x128 activation quantization preconditions.

    Preserves exact error substrings ``"M >= 1"``, ``"K >= 128"``, ``"16-byte aligned"``,
    ``"8-byte aligned"``, ``"4-byte aligned"``, and ``CaptureError`` naming ``"out_fp8"``/``"out_scale"``.
    """
    fn = "quantize_fp8_1x128"
    if len(x.shape) != 2:
        raise ValueError(f"{fn} expects 2-D tensor [M, K], got {tuple(x.shape)}")
    M = _strict_int("M", x.shape[0], fn)
    K = _strict_int("K", x.shape[1], fn)
    if M < 1 or K < 128 or (K % 128) != 0:
        raise ValueError(f"{fn} requires M >= 1 and K >= 128 divisible by 128, got {(M, K)}")
    if M > _MAX_U32:
        raise ValueError(f"{fn}: M={M} exceeds Uint32 limit {_MAX_U32}")
    eff_eps = _strict_float("eps", eps, fn)
    if not math.isfinite(eff_eps) or eff_eps < _MIN_FP32_NORMAL or eff_eps > _MAX_FP32_NORMAL:
        raise ValueError(
            f"{fn}: eps must be a finite normal float32 in [{_MIN_FP32_NORMAL:.6e}, {_MAX_FP32_NORMAL:.6e}], got {eps!r}"
        )
    in_dt = _check_cuda_tensor_basic("x", x, _FP8_BLOCK_IN_DTYPES, fn)
    in_align = 16 if in_dt == "float32" else 8
    _check_ptr_align("x", x, in_align, fn, suffix=f" for {in_dt}")

    k_blocks = K // 128
    if k_blocks > _MAX_GRID_Y:
        raise ValueError(f"{fn}: k_blocks={k_blocks} exceeds CUDA gridDim.y limit {_MAX_GRID_Y}")

    eff_cap = bool(capturing) or (_capture.depth > 0)
    if out_fp8 is None:
        if eff_cap:
            raise CaptureError(f"{fn}: 'out_fp8' must be pre-allocated during CUDA Graph capture")
    else:
        if tuple(int(v) for v in out_fp8.shape) != (M, K):
            raise ValueError(f"{fn}: out_fp8 shape {tuple(out_fp8.shape)} != {(M, K)}")
        _check_cuda_tensor_basic("out_fp8", out_fp8, _FP8_BLOCK_CODE_DTYPES, fn)
        _check_writable("out_fp8", out_fp8, fn)
        _check_ptr_align("out_fp8", out_fp8, 4, fn)

    if out_scale is None:
        if eff_cap:
            raise CaptureError(f"{fn}: 'out_scale' must be pre-allocated during CUDA Graph capture")
    else:
        if tuple(int(v) for v in out_scale.shape) != (M, k_blocks):
            raise ValueError(f"{fn}: out_scale shape {tuple(out_scale.shape)} != {(M, k_blocks)}")
        _check_cuda_tensor_basic("out_scale", out_scale, ("float32",), fn)
        _check_writable("out_scale", out_scale, fn)
        _check_ptr_align("out_scale", out_scale, 4, fn)

    _check_same_cuda_device_if_present([("x", x), ("out_fp8", out_fp8), ("out_scale", out_scale)], fn)
    _check_no_overlap([("x", x)], [("out_fp8", out_fp8), ("out_scale", out_scale)], fn)
    return M, K, k_blocks, in_dt, eff_eps


def validate_fp8_128x128_quant(
    w: Any,
    out_fp8: Any = None,
    out_scale: Any = None,
    *,
    eps: float = 1e-12,
    capturing: bool = False,
) -> tuple[int, int, int, int, int, tuple[int, ...], str, float]:
    """Validate FP8 128x128 dense/MoE weight quantization preconditions.

    Preserves exact error substrings ``"E >= 1"``, ``"N, K >= 128"``, ``"16-byte aligned"``,
    ``"8-byte aligned"``, ``"4-byte aligned"``, and ``CaptureError`` naming ``"out_fp8"``/``"out_scale"``.
    """
    fn = "quantize_fp8_128x128"
    ndim = len(w.shape)
    if ndim == 2:
        N = _strict_int("N", w.shape[0], fn)
        K = _strict_int("K", w.shape[1], fn)
        E = 1
        scale_shape: tuple[int, ...] = (N // 128, K // 128)
    elif ndim == 3:
        E = _strict_int("E", w.shape[0], fn)
        N = _strict_int("N", w.shape[1], fn)
        K = _strict_int("K", w.shape[2], fn)
        scale_shape = (E, N // 128, K // 128)
    else:
        raise ValueError(f"{fn} expects 2-D [N, K] or 3-D [E, N, K], got {tuple(w.shape)}")
    if E < 1 or N < 128 or K < 128 or (N % 128) != 0 or (K % 128) != 0:
        raise ValueError(f"{fn} requires E >= 1 and N, K >= 128 divisible by 128, got {tuple(w.shape)}")
    if K > _MAX_U32_ALIGN128:
        raise ValueError(f"{fn}: K={K} exceeds Uint32 limit 0xFFFFFF80 ({_MAX_U32_ALIGN128})")

    eff_eps = _strict_float("eps", eps, fn)
    if not math.isfinite(eff_eps) or eff_eps < _MIN_FP32_NORMAL or eff_eps > _MAX_FP32_NORMAL:
        raise ValueError(
            f"{fn}: eps must be a finite normal float32 in [{_MIN_FP32_NORMAL:.6e}, {_MAX_FP32_NORMAL:.6e}], got {eps!r}"
        )
    in_dt = _check_cuda_tensor_basic("w", w, _FP8_BLOCK_IN_DTYPES, fn)
    in_align = 16 if in_dt == "float32" else 8
    _check_ptr_align("w", w, in_align, fn, suffix=f" for {in_dt}")

    n_blocks_total = E * (N // 128)
    k_blocks = K // 128
    if n_blocks_total > _MAX_GRID_Y:
        raise ValueError(f"{fn}: n_blocks_total={n_blocks_total} exceeds CUDA gridDim.y limit {_MAX_GRID_Y}")

    eff_cap = bool(capturing) or (_capture.depth > 0)
    w_shape = tuple(int(v) for v in w.shape)
    if out_fp8 is None:
        if eff_cap:
            raise CaptureError(f"{fn}: 'out_fp8' must be pre-allocated during CUDA Graph capture")
    else:
        if tuple(int(v) for v in out_fp8.shape) != w_shape:
            raise ValueError(f"{fn}: out_fp8 shape {tuple(out_fp8.shape)} != {w_shape}")
        _check_cuda_tensor_basic("out_fp8", out_fp8, _FP8_BLOCK_CODE_DTYPES, fn)
        _check_writable("out_fp8", out_fp8, fn)
        _check_ptr_align("out_fp8", out_fp8, 4, fn)

    if out_scale is None:
        if eff_cap:
            raise CaptureError(f"{fn}: 'out_scale' must be pre-allocated during CUDA Graph capture")
    else:
        if tuple(int(v) for v in out_scale.shape) != scale_shape:
            raise ValueError(f"{fn}: out_scale shape {tuple(out_scale.shape)} != {scale_shape}")
        _check_cuda_tensor_basic("out_scale", out_scale, ("float32",), fn)
        _check_writable("out_scale", out_scale, fn)
        _check_ptr_align("out_scale", out_scale, 4, fn)

    _check_same_cuda_device_if_present([("w", w), ("out_fp8", out_fp8), ("out_scale", out_scale)], fn)
    _check_no_overlap([("w", w)], [("out_fp8", out_fp8), ("out_scale", out_scale)], fn)
    return E, N, K, n_blocks_total, k_blocks, scale_shape, in_dt, eff_eps


# ---------------------------------------------------------------------------
# 3. NVFP4 (1x16 Row / Col / 2D Weight / Amax / Dual-Amax) & Scaled Split-K Guards
# ---------------------------------------------------------------------------


def validate_nvfp4_layout(sf_layout: str = "cutlass_128x4", *, fn_name: str = "nvfp4_quant") -> str:
    """Validate NVFP4 scale-factor layout, accepting ``cutlass_128x4`` and bit-identical ``sm103_8x4x4``."""
    norm = str(sf_layout).strip().lower()
    if norm == "flat_2d":
        raise NotImplementedError(
            f"{fn_name}: GPU quantization for NVFP4_MODELOPT ('flat_2d') layout is not implemented; "
            "use 'cutlass_128x4' or 'sm103_8x4x4' for GPU quantization or pack_nvfp4_modelopt_np on host"
        )
    if norm not in ("cutlass_128x4", "sm103_8x4x4"):
        raise ValueError(
            f"{fn_name}: unsupported NVFP4 sf_layout {sf_layout!r}; "
            "expected 'cutlass_128x4' or 'sm103_8x4x4'"
        )
    return norm


def _resolve_2d_dims(
    t: Any,
    d0: int | None,
    d1: int | None,
    fn_name: str,
    arg_name: str,
    d0_name: str,
    d1_name: str,
) -> tuple[int, int]:
    if (d0 is None) != (d1 is None):
        raise ValueError(
            f"{fn_name}: must specify both {d0_name} and {d1_name}, or neither (got {d0_name}={d0!r}, {d1_name}={d1!r})"
        )
    if d0 is not None and d1 is not None:
        return _strict_int(d0_name, d0, fn_name), _strict_int(d1_name, d1, fn_name)
    if t is None or not hasattr(t, "shape") or len(t.shape) != 2:
        raise ValueError(f"{fn_name} expects 2-D {arg_name} or explicit ({d0_name}, {d1_name}) dims")
    return _strict_int(d0_name, t.shape[0], fn_name), _strict_int(d1_name, t.shape[1], fn_name)


def validate_nvfp4_row_quant(
    x: Any,
    q_out: Any,
    sf_out: Any,
    s_buf: Any,
    *,
    m: int | None = None,
    k: int | None = None,
    in_dtype: str | None = None,
    seed_tensor: Any = None,
    sf_layout: str = "cutlass_128x4",
    capturing: bool = False,
) -> tuple[int, int, int, int]:
    """Validate NVFP4 row-wise 1x16 quantizer preconditions.

    Ordering: layout -> dims/divisibility/bounds/gridDim.y FIRST, THEN required input,
    capture, dtype/numel, contiguity, alignment, writability, device parity, and non-overlap
    (16 B on ``x``/``sf_out``, 8 B on ``s_buf``, 4 B on ``q_out``/``seed_tensor``).
    """
    fn = "launch_nvfp4_quant_row_1x16"
    validate_nvfp4_layout(sf_layout, fn_name=fn)
    norm_dt: str | None = None
    if in_dtype is not None:
        norm_dt = str(in_dtype).strip().lower()
        if norm_dt not in _NVFP4_IN_DTYPES:
            raise ValueError(f"{fn} expects in_dtype in {_NVFP4_IN_DTYPES}, got {in_dtype!r}")

    mi, ki = _resolve_2d_dims(x, m, k, fn, "x", "m", "k")
    if mi < 1 or ki < 16 or (ki % 16) != 0:
        raise ValueError(f"{fn} requires m >= 1, k >= 16, k % 16 == 0, got {(mi, ki)}")
    if mi > _MAX_U32:
        raise ValueError(f"{fn}: m={mi} exceeds Uint32 limit {_MAX_U32}")
    m_tiles = (mi + 127) // 128
    gy = (ki + 63) // 64
    if gy > _MAX_GRID_Y:
        raise ValueError(f"{fn}: gridDim.y={gy} exceeds CUDA limit {_MAX_GRID_Y} for k={ki}")

    if x is None:
        raise ValueError(f"{fn}: 'x' must not be None")

    eff_cap = bool(capturing) or (_capture.depth > 0)
    if eff_cap:
        for nm, buf in (("q_out", q_out), ("sf_out", sf_out), ("s_buf", s_buf)):
            if buf is None:
                raise CaptureError(f"{fn}: {nm!r} must be pre-allocated during CUDA Graph capture")

    _check_optional_nvfp4_buf("x", x, 16, fn)
    _check_nvfp4_input_meta("x", x, expected_numel=mi * ki, in_dtype=norm_dt, fn_name=fn)
    _check_optional_nvfp4_buf("q_out", q_out, 4, fn)
    _check_optional_nvfp4_buf("sf_out", sf_out, 16, fn)
    _check_optional_nvfp4_buf("s_buf", s_buf, 8, fn)
    _check_optional_nvfp4_buf("seed_tensor", seed_tensor, 4, fn)
    if seed_tensor is not None:
        if hasattr(seed_tensor, "shape") and _tensor_numel(seed_tensor) < 1:
            raise ValueError(f"{fn}: seed_tensor must have >= 1 element, got shape {tuple(seed_tensor.shape)}")
        if callable(getattr(seed_tensor, "numel", None)) and int(seed_tensor.numel()) < 1:
            raise ValueError(f"{fn}: seed_tensor must have >= 1 element, got numel=0")
        if callable(getattr(seed_tensor, "numel", None)) and callable(getattr(seed_tensor, "element_size", None)):
            if int(seed_tensor.numel()) * int(seed_tensor.element_size()) < 4:
                raise ValueError(f"{fn}: seed_tensor must hold at least 4 bytes (uint32/int32)")
    if q_out is not None:
        _check_writable("q_out", q_out, fn)
    if sf_out is not None:
        _check_writable("sf_out", sf_out, fn)

    _check_same_cuda_device_if_present(
        [("x", x), ("q_out", q_out), ("sf_out", sf_out), ("s_buf", s_buf), ("seed_tensor", seed_tensor)], fn
    )
    _check_no_overlap(
        [("x", x), ("s_buf", s_buf), ("seed_tensor", seed_tensor)],
        [("q_out", q_out), ("sf_out", sf_out)],
        fn,
    )
    return mi, ki, m_tiles, gy


def validate_nvfp4_per_row_quant(
    x: Any,
    q_out: Any,
    sf_out: Any,
    sa_out: Any,
    *,
    m: int | None = None,
    k: int | None = None,
    in_dtype: str | None = None,
    sf_layout: str = "cutlass_128x4",
    capturing: bool = False,
) -> tuple[int, int, int]:
    """Validate fused single-pass per-row NVFP4 (1x16) quantizer preconditions.

    Returns ``(m, k, m_pad)`` where ``m_pad = ((m + 127) // 128) * 128`` is the launch grid x.
    """
    fn = "launch_nvfp4_quant_row_1x16_per_row"
    validate_nvfp4_layout(sf_layout, fn_name=fn)
    norm_dt: str | None = None
    if in_dtype is not None:
        norm_dt = str(in_dtype).strip().lower()
        if norm_dt not in _NVFP4_IN_DTYPES:
            raise ValueError(f"{fn} expects in_dtype in {_NVFP4_IN_DTYPES}, got {in_dtype!r}")

    mi, ki = _resolve_2d_dims(x, m, k, fn, "x", "m", "k")
    if mi < 1 or ki < 16 or (ki % 16) != 0:
        raise ValueError(f"{fn} requires m >= 1, k >= 16, k % 16 == 0, got {(mi, ki)}")
    if ki > _MAX_NVFP4_PER_ROW_K:
        raise ValueError(f"{fn}: k={ki} exceeds limit 0x7FFFFC00 ({_MAX_NVFP4_PER_ROW_K})")
    m_pad = ((mi + 127) // 128) * 128
    if m_pad > _MAX_I32:
        raise ValueError(f"{fn}: m_pad={m_pad} exceeds Int32 grid limit {_MAX_I32} for m={mi}")

    if x is None:
        raise ValueError(f"{fn}: 'x' must not be None")

    eff_cap = bool(capturing) or (_capture.depth > 0)
    if eff_cap:
        for nm, buf in (("q_out", q_out), ("sf_out", sf_out), ("sa_out", sa_out)):
            if buf is None:
                raise CaptureError(f"{fn}: {nm!r} must be pre-allocated during CUDA Graph capture")

    _check_optional_nvfp4_buf("x", x, 16, fn)
    _check_nvfp4_input_meta("x", x, expected_numel=mi * ki, in_dtype=norm_dt, fn_name=fn)
    _check_optional_nvfp4_buf("q_out", q_out, 4, fn)
    _check_optional_nvfp4_buf("sf_out", sf_out, 16, fn)
    if sa_out is not None:
        if not getattr(sa_out, "is_cuda", True):
            raise TypeError(f"{fn}: sa_out must live on CUDA")
        if hasattr(sa_out, "dtype"):
            sa_dt = _ptx_dtype_name(sa_out)
            if sa_dt != "float32":
                raise TypeError(f"{fn}: sa_out must have dtype 'float32', got {sa_dt!r}")
        _check_contiguity("sa_out", sa_out, fn)
        if hasattr(sa_out, "shape"):
            sa_shape = tuple(int(d) for d in sa_out.shape)
            if sa_shape not in ((mi,), (mi, 1)):
                raise ValueError(f"{fn}: sa_out shape {sa_shape} must be {(mi,)} or {(mi, 1)}")
        elif callable(getattr(sa_out, "numel", None)) and int(sa_out.numel()) < mi:
            raise ValueError(f"{fn}: sa_out has {int(sa_out.numel())} elements, fewer than required {mi}")
        _check_ptr_align("sa_out", sa_out, 4, fn)
        _check_writable("sa_out", sa_out, fn)

    if q_out is not None:
        _check_writable("q_out", q_out, fn)
    if sf_out is not None:
        _check_writable("sf_out", sf_out, fn)

    _check_same_cuda_device_if_present(
        [("x", x), ("q_out", q_out), ("sf_out", sf_out), ("sa_out", sa_out)], fn
    )
    _check_no_overlap([("x", x)], [("q_out", q_out), ("sf_out", sf_out), ("sa_out", sa_out)], fn)
    return mi, ki, m_pad


def validate_nvfp4_col_quant(
    x: Any,
    qt_out: Any,
    sft_out: Any,
    s_buf: Any,
    *,
    m: int | None = None,
    k: int | None = None,
    in_dtype: str | None = None,
    seed_tensor: Any = None,
    sf_layout: str = "cutlass_128x4",
    capturing: bool = False,
) -> tuple[int, int, int, int]:
    """Validate NVFP4 column-wise 1x16 transpose-quantizer preconditions.

    Ordering: layout -> dims/divisibility/bounds/gridDim.y FIRST, THEN required input,
    capture, dtype/numel, contiguity, alignment, writability, device parity, and non-overlap
    (16 B on ``x``/``sft_out``, 8 B on ``s_buf``, 4 B on ``qt_out``/``seed_tensor``).
    """
    fn = "launch_nvfp4_quant_col_1x16"
    validate_nvfp4_layout(sf_layout, fn_name=fn)
    norm_dt: str | None = None
    if in_dtype is not None:
        norm_dt = str(in_dtype).strip().lower()
        if norm_dt not in _NVFP4_IN_DTYPES:
            raise ValueError(f"{fn} expects in_dtype in {_NVFP4_IN_DTYPES}, got {in_dtype!r}")

    mi, ki = _resolve_2d_dims(x, m, k, fn, "x", "m", "k")
    if mi < 16 or ki < 16 or (mi % 16) != 0 or (ki % 16) != 0:
        raise ValueError(f"{fn} requires m >= 16, k >= 16 multiples of 16, got {(mi, ki)}")
    if ki > _MAX_U32_ALIGN128:
        raise ValueError(f"{fn}: k={ki} exceeds Uint32 limit 0xFFFFFF80 ({_MAX_U32_ALIGN128})")
    k_pad = ((ki + 127) // 128) * 128
    gx = k_pad // 64
    gy = (mi + 63) // 64
    if gy > _MAX_GRID_Y:
        raise ValueError(f"{fn}: gridDim.y={gy} exceeds CUDA limit {_MAX_GRID_Y} for m={mi}")

    if x is None:
        raise ValueError(f"{fn}: 'x' must not be None")

    eff_cap = bool(capturing) or (_capture.depth > 0)
    if eff_cap:
        for nm, buf in (("qt_out", qt_out), ("sft_out", sft_out), ("s_buf", s_buf)):
            if buf is None:
                raise CaptureError(f"{fn}: {nm!r} must be pre-allocated during CUDA Graph capture")

    _check_optional_nvfp4_buf("x", x, 16, fn)
    _check_nvfp4_input_meta("x", x, expected_numel=mi * ki, in_dtype=norm_dt, fn_name=fn)
    _check_optional_nvfp4_buf("qt_out", qt_out, 4, fn)
    _check_optional_nvfp4_buf("sft_out", sft_out, 16, fn)
    _check_optional_nvfp4_buf("s_buf", s_buf, 8, fn)
    _check_optional_nvfp4_buf("seed_tensor", seed_tensor, 4, fn)
    if seed_tensor is not None:
        if hasattr(seed_tensor, "shape") and _tensor_numel(seed_tensor) < 1:
            raise ValueError(f"{fn}: seed_tensor must have >= 1 element, got shape {tuple(seed_tensor.shape)}")
        if callable(getattr(seed_tensor, "numel", None)) and int(seed_tensor.numel()) < 1:
            raise ValueError(f"{fn}: seed_tensor must have >= 1 element, got numel=0")
        if callable(getattr(seed_tensor, "numel", None)) and callable(getattr(seed_tensor, "element_size", None)):
            if int(seed_tensor.numel()) * int(seed_tensor.element_size()) < 4:
                raise ValueError(f"{fn}: seed_tensor must hold at least 4 bytes (uint32/int32)")
    if qt_out is not None:
        _check_writable("qt_out", qt_out, fn)
    if sft_out is not None:
        _check_writable("sft_out", sft_out, fn)

    _check_same_cuda_device_if_present(
        [("x", x), ("qt_out", qt_out), ("sft_out", sft_out), ("s_buf", s_buf), ("seed_tensor", seed_tensor)], fn
    )
    _check_no_overlap(
        [("x", x), ("s_buf", s_buf), ("seed_tensor", seed_tensor)],
        [("qt_out", qt_out), ("sft_out", sft_out)],
        fn,
    )
    return mi, ki, gx, gy


def validate_nvfp4_weight_2d_quant(
    w: Any,
    w_q: Any,
    w_sf: Any,
    w_qt: Any,
    w_sft: Any,
    s_buf: Any,
    *,
    n: int | None = None,
    k: int | None = None,
    emit_row: bool = True,
    emit_col: bool = True,
    in_dtype: str | None = None,
    sf_layout: str = "cutlass_128x4",
    capturing: bool = False,
) -> tuple[int, int, int, int]:
    """Validate NVFP4 2D 16x16 weight quantizer preconditions.

    Ordering: layout -> emit flags -> dims/divisibility/bounds/gridDim.y FIRST, THEN required input,
    capture, dtype/numel, contiguity, alignment, writability, device parity, and non-overlap
    (16 B on ``w``/``w_sf``/``w_sft``, 8 B on ``w_q``/``w_qt``/``s_buf``).
    """
    fn = "launch_nvfp4_quant_weight_2d_16x16"
    validate_nvfp4_layout(sf_layout, fn_name=fn)
    er, ec = bool(emit_row), bool(emit_col)
    if not (er or ec):
        raise ValueError(f"{fn} requires emit_row=True or emit_col=True")
    norm_dt: str | None = None
    if in_dtype is not None:
        norm_dt = str(in_dtype).strip().lower()
        if norm_dt not in _NVFP4_IN_DTYPES:
            raise ValueError(f"{fn} expects in_dtype in {_NVFP4_IN_DTYPES}, got {in_dtype!r}")

    ni, ki = _resolve_2d_dims(w, n, k, fn, "w", "n", "k")
    if ni < 16 or ki < 16 or (ni % 16) != 0 or (ki % 16) != 0:
        raise ValueError(f"{fn} requires n >= 16, k >= 16 multiples of 16, got {(ni, ki)}")
    if ki > _MAX_U32_ALIGN128:
        raise ValueError(f"{fn}: k={ki} exceeds Uint32 limit 0xFFFFFF80 ({_MAX_U32_ALIGN128})")
    gx = (((ki + 127) // 128) * 2) if ec else ((ki + 63) // 64)
    gy = (((ni + 127) // 128) * 2) if er else ((ni + 63) // 64)
    if gy > _MAX_GRID_Y:
        raise ValueError(f"{fn}: gridDim.y={gy} exceeds CUDA limit {_MAX_GRID_Y} for n={ni}, emit_row={er}")

    if w is None:
        raise ValueError(f"{fn}: 'w' must not be None")

    eff_cap = bool(capturing) or (_capture.depth > 0)
    if eff_cap:
        if er and w_q is None:
            raise CaptureError(f"{fn}: 'w_q' must be pre-allocated during CUDA Graph capture")
        if er and w_sf is None:
            raise CaptureError(f"{fn}: 'w_sf' must be pre-allocated during CUDA Graph capture")
        if ec and w_qt is None:
            raise CaptureError(f"{fn}: 'w_qt' must be pre-allocated during CUDA Graph capture")
        if ec and w_sft is None:
            raise CaptureError(f"{fn}: 'w_sft' must be pre-allocated during CUDA Graph capture")
        if s_buf is None:
            raise CaptureError(f"{fn}: 's_buf' must be pre-allocated during CUDA Graph capture")

    _check_optional_nvfp4_buf("w", w, 16, fn)
    _check_nvfp4_input_meta("w", w, expected_numel=ni * ki, in_dtype=norm_dt, fn_name=fn)
    write_items: list[tuple[str, Any]] = []
    if er:
        _check_optional_nvfp4_buf("w_q", w_q, 8, fn)
        _check_optional_nvfp4_buf("w_sf", w_sf, 16, fn)
        if w_q is not None:
            _check_writable("w_q", w_q, fn)
        if w_sf is not None:
            _check_writable("w_sf", w_sf, fn)
        write_items.extend([("w_q", w_q), ("w_sf", w_sf)])
    if ec:
        _check_optional_nvfp4_buf("w_qt", w_qt, 8, fn)
        _check_optional_nvfp4_buf("w_sft", w_sft, 16, fn)
        if w_qt is not None:
            _check_writable("w_qt", w_qt, fn)
        if w_sft is not None:
            _check_writable("w_sft", w_sft, fn)
        write_items.extend([("w_qt", w_qt), ("w_sft", w_sft)])
    _check_optional_nvfp4_buf("s_buf", s_buf, 8, fn)

    _check_same_cuda_device_if_present([("w", w), ("s_buf", s_buf), *write_items], fn)
    _check_no_overlap([("w", w), ("s_buf", s_buf)], write_items, fn)
    return ni, ki, gx, gy


def validate_nvfp4_amax(
    x: Any,
    part_buf: Any,
    s_buf: Any,
    *,
    rows: int,
    cols: int,
    rht_mode: str = "none",
    in_dtype: str | None = None,
    capturing: bool = False,
) -> tuple[int, int, int, str]:
    """Validate 2-stage deterministic NVFP4 amax preconditions (``none``/``row``/``col``)."""
    fn = "launch_nvfp4_amax"
    r = _strict_int("rows", rows, fn)
    c = _strict_int("cols", cols, fn)
    if r < 0 or c < 0:
        raise ValueError(f"{fn} requires rows >= 0 and cols >= 0, got {(r, c)}")
    mode = str(rht_mode).strip().lower()
    if mode not in _NVFP4_RHT_MODES:
        raise ValueError(f"{fn}: unsupported rht_mode {rht_mode!r}; expected one of {_NVFP4_RHT_MODES}")
    norm_dt: str | None = None
    if in_dtype is not None:
        norm_dt = str(in_dtype).strip().lower()
        if norm_dt not in _NVFP4_IN_DTYPES:
            raise ValueError(f"{fn} expects in_dtype in {_NVFP4_IN_DTYPES}, got {in_dtype!r}")

    numel = r * c
    if numel > 0:
        if mode == "col":
            if (r % 16) != 0 or (c % 8) != 0:
                raise ValueError(f"{fn}(rht_mode='col') requires rows % 16 == 0 and cols % 8 == 0, got {(r, c)}")
            if r > _MAX_U32 or c > _MAX_U32_ALIGN128:
                raise ValueError(
                    f"{fn}(rht_mode='col'): rows <= {_MAX_U32} and cols <= {_MAX_U32_ALIGN128} required, got {(r, c)}"
                )
            if x is None:
                raise ValueError(f"{fn}(rht_mode='col'): 'x' must not be None when numel > 0")
            x_ndim = int(x.ndim) if hasattr(x, "ndim") else len(x.shape)
            if x_ndim < 2:
                raise ValueError(f"{fn}(rht_mode='col') requires x.ndim >= 2, got ndim={x_ndim}")
            _check_optional_nvfp4_buf("x", x, 16, f"{fn}(rht_mode='col')")
            _check_nvfp4_input_meta("x", x, expected_numel=numel, in_dtype=norm_dt, fn_name=fn)
        elif mode == "row":
            if (numel % 16) != 0:
                raise ValueError(f"{fn}(rht_mode='row') requires numel % 16 == 0, got numel={numel} ({r}x{c})")
            if (numel // 16) > _MAX_NVFP4_ROW_AMAX_BLKS:
                raise ValueError(
                    f"{fn}(rht_mode='row'): numel // 16 = {numel // 16} exceeds Int32 limit {_MAX_NVFP4_ROW_AMAX_BLKS}"
                )
            if x is None:
                raise ValueError(f"{fn}(rht_mode='row'): 'x' must not be None when numel > 0")
            _check_optional_nvfp4_buf("x", x, 16, f"{fn}(rht_mode='row')")
            _check_nvfp4_input_meta("x", x, expected_numel=numel, in_dtype=norm_dt, fn_name=fn)
        else:
            eff_dt = norm_dt
            if x is not None and hasattr(x, "dtype"):
                x_dt = _ptx_dtype_name(x)
                if x_dt not in _NVFP4_IN_DTYPES:
                    raise TypeError(f"{fn}: x must have dtype in {_NVFP4_IN_DTYPES}, got {x_dt!r}")
                if norm_dt is not None and x_dt != norm_dt:
                    raise TypeError(f"{fn}: x dtype {x_dt!r} does not match in_dtype {norm_dt!r}")
                eff_dt = x_dt
            max_none_numel = (_MAX_U64 >> (2 if eff_dt == "float32" else 1)) - (256 * 512)
            if numel > max_none_numel:
                raise ValueError(
                    f"{fn}(rht_mode='none'): numel={numel} exceeds Uint64 byte-offset limit {max_none_numel}"
                )
            if x is None:
                raise ValueError(f"{fn}(rht_mode='none'): 'x' must not be None when numel > 0")
            if not getattr(x, "is_cuda", True):
                raise TypeError(f"{fn}: x must live on CUDA")
            _check_nvfp4_input_meta("x", x, expected_numel=numel, in_dtype=eff_dt, fn_name=fn)
            _check_contiguity("x", x, fn)
            _check_ptr_align("x", x, 4 if eff_dt == "float32" else 2, fn)

    eff_cap = bool(capturing) or (_capture.depth > 0)
    if eff_cap:
        for nm, buf in (("part_buf", part_buf), ("s_buf", s_buf)):
            if buf is None:
                raise CaptureError(f"{fn}: {nm!r} must be pre-allocated during CUDA Graph capture")

    _check_optional_nvfp4_buf("part_buf", part_buf, 4, fn)
    _check_optional_nvfp4_buf("s_buf", s_buf, 8, fn)
    if part_buf is not None:
        _check_writable("part_buf", part_buf, fn)
    if s_buf is not None:
        _check_writable("s_buf", s_buf, fn)

    x_live = x if numel > 0 else None
    _check_same_cuda_device_if_present([("x", x_live), ("part_buf", part_buf), ("s_buf", s_buf)], fn)
    _check_no_overlap([("x", x_live)], [("part_buf", part_buf), ("s_buf", s_buf)], fn)
    return r, c, numel, mode


def validate_nvfp4_dual_amax(
    x: Any,
    part_none: Any,
    part_col: Any,
    sbuf_none: Any,
    sbuf_col: Any,
    *,
    rows: int,
    cols: int,
    colsum_part: Any = None,
    gx_m: int | None = None,
    in_dtype: str | None = None,
    capturing: bool = False,
) -> tuple[int, int, int, int]:
    """Validate fused dual-amax (+ optional colsum) preconditions.

    Checks ``rows >= 0 and cols >= 0`` BEFORE computing ``numel = rows * cols``,
    then divisibility (``rows % 16 == 0``, ``cols % 8 == 0``), Uint32/Int32 bounds &
    ``gridDim.y = (cols + 127) // 128 <= 65535`` BEFORE inspecting tensor pointers
    (preserving ``test_r120_nvfp4_opt.py:268-277``), then required input, ndim,
    capture, contiguity, per-buffer alignment, writability, device parity, and non-overlap
    (keeping ``test_wave2_bugfixes.py:707-725`` green).
    """
    fn = "launch_nvfp4_amax_dual"
    r = _strict_int("rows", rows, fn)
    c = _strict_int("cols", cols, fn)
    if r < 0 or c < 0:
        raise ValueError(f"{fn} requires rows >= 0 and cols >= 0, got {(r, c)}")
    norm_dt: str | None = None
    if in_dtype is not None:
        norm_dt = str(in_dtype).strip().lower()
        if norm_dt not in _NVFP4_IN_DTYPES:
            raise ValueError(f"{fn} expects in_dtype in {_NVFP4_IN_DTYPES}, got {in_dtype!r}")
    eff_gxm: int | None = None
    if gx_m is not None:
        eff_gxm = _strict_int("gx_m", gx_m, fn)
        if eff_gxm < 1 or eff_gxm > _MAX_I32:
            raise ValueError(f"{fn} requires 1 <= gx_m <= {_MAX_I32} (gx_m >= 1), got {eff_gxm}")

    numel = r * c
    gy_k = 1
    if numel > 0:
        if (r % 16) != 0 or (c % 8) != 0:
            raise ValueError(f"{fn} requires rows % 16 == 0 and cols % 8 == 0, got {(r, c)}")
        if r > _MAX_U32:
            raise ValueError(f"{fn}: rows={r} exceeds Uint32 limit {_MAX_U32}")
        gy_k = (c + 127) // 128
        if gy_k > _MAX_GRID_Y:
            raise ValueError(f"{fn}: gridDim.y={gy_k} exceeds CUDA limit {_MAX_GRID_Y} for cols={c}")
        if eff_gxm is not None:
            if (r >> 4) + eff_gxm > _MAX_I32:
                raise ValueError(
                    f"{fn}: (rows // 16) + gx_m = {(r >> 4) + eff_gxm} exceeds Int32 limit {_MAX_I32}"
                )
            if eff_gxm * gy_k > _MAX_U32:
                raise ValueError(f"{fn}: gx_m * gy_k = {eff_gxm * gy_k} exceeds Uint32 limit {_MAX_U32}")
        if x is None:
            raise ValueError(f"{fn}: 'x' must not be None when numel > 0")
        x_ndim = int(x.ndim) if hasattr(x, "ndim") else len(x.shape)
        if x_ndim < 2:
            raise ValueError(f"{fn} requires x.ndim >= 2, got ndim={x_ndim}")
        _check_optional_nvfp4_buf("x", x, 16, fn)
        _check_nvfp4_input_meta("x", x, expected_numel=numel, in_dtype=norm_dt, fn_name=fn)

    eff_cap = bool(capturing) or (_capture.depth > 0)
    if eff_cap:
        for nm, buf in (
            ("part_none", part_none),
            ("part_col", part_col),
            ("sbuf_none", sbuf_none),
            ("sbuf_col", sbuf_col),
        ):
            if buf is None:
                raise CaptureError(f"{fn}: {nm!r} must be pre-allocated during CUDA Graph capture")

    _check_optional_nvfp4_buf("part_none", part_none, 4, fn)
    _check_optional_nvfp4_buf("part_col", part_col, 4, fn)
    _check_optional_nvfp4_buf("sbuf_none", sbuf_none, 8, fn)
    _check_optional_nvfp4_buf("sbuf_col", sbuf_col, 8, fn)
    _check_optional_nvfp4_buf("colsum_part", colsum_part, 4, fn)

    write_items = [
        ("part_none", part_none),
        ("part_col", part_col),
        ("sbuf_none", sbuf_none),
        ("sbuf_col", sbuf_col),
        ("colsum_part", colsum_part),
    ]
    for nm, buf in write_items:
        if buf is not None:
            _check_writable(nm, buf, fn)

    x_live = x if numel > 0 else None
    _check_same_cuda_device_if_present([("x", x_live), *write_items], fn)
    _check_no_overlap([("x", x_live)], write_items, fn)
    return r, c, numel, gy_k


def validate_splitk_reduce_scaled(
    partials_f32: Any,
    out: Any,
    s_a: Any,
    s_b: Any,
    *,
    split_k: int,
    numel: int,
    dt_out: str = "float32",
    per_row_sa: bool = False,
    row_cols: int | None = None,
    capturing: bool = False,
) -> tuple[int, int, int]:
    """Validate scaled Split-K partial reduction preconditions.

    Enforces ``0 <= split_k <= 0x7FFFFFFF``, ``0 <= numel <= 0xFFFFFFFC``, valid ``dt_out``,
    required inputs (``partials_f32``, ``s_a``, ``s_b``) when ``numel > 0``, ``CaptureError`` when
    ``out`` is omitted during capture, contiguity, alignment, output writability, device parity,
    and input-vs-output non-overlap (preserving read-only aliasing such as ``s_a is s_b``).
    When ``per_row_sa=True`` and ``numel > 0``, also requires ``row_cols >= 1``,
    ``numel % row_cols == 0``, and ``s_a.numel() >= numel // row_cols``.
    """
    fn = "launch_splitk_reduce_scaled"
    dt = str(dt_out).strip().lower()
    if dt not in _SPLITK_OUT_DTYPES:
        raise ValueError(f"{fn} expects dt_out in {_SPLITK_OUT_DTYPES}, got {dt_out!r}")

    n_el = _strict_int("numel", numel, fn)
    sk = _strict_int("split_k", split_k, fn)
    if n_el < 0 or sk < 0:
        raise ValueError(f"{fn} requires split_k >= 0 and numel >= 0, got {(sk, n_el)}")
    if n_el > _MAX_SPLITK_NUMEL:
        raise ValueError(f"{fn}: numel={n_el} exceeds Uint32 limit 0xFFFFFFFC ({_MAX_SPLITK_NUMEL})")
    if sk > _MAX_SPLITK_K:
        raise ValueError(f"{fn}: split_k={sk} exceeds Int32 limit {_MAX_SPLITK_K}")
    if sk * n_el * 4 > _MAX_U64:
        raise ValueError(f"{fn}: split_k * numel * 4 = {sk * n_el * 4} exceeds Uint64 limit {_MAX_U64}")
    if n_el == 0:
        return sk, 0, 0

    min_sa = 1
    if bool(per_row_sa):
        if row_cols is None:
            raise ValueError(f"{fn}: row_cols must be provided when per_row_sa=True")
        rc = _strict_int("row_cols", row_cols, fn)
        if rc < 1:
            raise ValueError(f"{fn}: row_cols must be >= 1 when per_row_sa=True, got {rc}")
        if (n_el % rc) != 0:
            raise ValueError(f"{fn}: numel={n_el} must be divisible by row_cols={rc} when per_row_sa=True")
        min_sa = n_el // rc

    for nm, buf in (("partials_f32", partials_f32), ("s_a", s_a), ("s_b", s_b)):
        if buf is None:
            raise ValueError(f"{fn}: {nm!r} must not be None when numel > 0")

    eff_cap = bool(capturing) or (_capture.depth > 0)
    if out is None and eff_cap:
        raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")

    out_align = 4 if dt == "float32" else 2
    for nm, buf, want_dt, align, min_numel in (
        ("partials_f32", partials_f32, "float32", 4, sk * n_el),
        ("out", out, dt, out_align, n_el),
        ("s_a", s_a, "float32", 4, min_sa),
        ("s_b", s_b, "float32", 4, 1),
    ):
        if buf is None:
            continue
        if not getattr(buf, "is_cuda", True):
            raise TypeError(f"{fn}: {nm} must live on CUDA")
        if hasattr(buf, "dtype"):
            got_dt = _ptx_dtype_name(buf)
            if got_dt != want_dt:
                raise TypeError(f"{fn}: {nm} must have dtype {want_dt!r}, got {got_dt!r}")
        _check_contiguity(nm, buf, fn)
        if hasattr(buf, "shape"):
            actual_numel = _tensor_numel(buf)
            if actual_numel < min_numel:
                raise ValueError(
                    f"{fn}: {nm} has {actual_numel} elements, fewer than required {min_numel}"
                )
        _check_ptr_align(nm, buf, align, fn)
    if out is not None:
        _check_writable("out", out, fn)

    _check_same_cuda_device_if_present(
        [("partials_f32", partials_f32), ("out", out), ("s_a", s_a), ("s_b", s_b)], fn
    )
    _check_no_overlap([("partials_f32", partials_f32), ("s_a", s_a), ("s_b", s_b)], [("out", out)], fn)

    n_quads = (n_el + 3) // 4
    gx = (n_quads + 255) // 256
    return sk, n_el, gx


__all__ = [
    "cutlass_128x4_scale_bytes",
    "validate_fp8_128x128_quant",
    "validate_fp8_1x128_quant",
    "validate_mx8_col_quant",
    "validate_mx8_dual_quant",
    "validate_mx8_row_quant",
    "validate_nvfp4_amax",
    "validate_nvfp4_col_quant",
    "validate_nvfp4_dual_amax",
    "validate_nvfp4_layout",
    "validate_nvfp4_per_row_quant",
    "validate_nvfp4_row_quant",
    "validate_nvfp4_weight_2d_quant",
    "validate_splitk_reduce_scaled",
]
