# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Explicit device primitives (``cast``, ``copy_strided``, ``gather_rows``) backed by CuTe DSL AOT."""
from __future__ import annotations

import ctypes
import threading
from typing import Any

from .. import _capture, cuda as _cuda
from .._aot import (
    ScalarAotLauncher,
    compile_cute_factory_aot,
    load_aot_cobject,
    resolve_stream_handle,
)
from .._errors import CaptureError
from .._hosted_launch import _record_torch_tensors_stream
from .._tensor_checks import (
    _allocation_stream,
    _bump_version,
    _check_not_capturing,
    _check_primary_cuda_device,
    _check_same_cuda_device,
    _is_torch_tensor,
    _pick_stream_ref,
    _ranges_overlap,
)
from ..ptx._helpers import alloc_like, dtype_name, resolve_stream
from ..target import resolve_target

_CAST_DTYPES = ("float32", "bfloat16", "float16")
_CAST_ALIGN = {"float32": 4, "bfloat16": 2, "float16": 2}
_COPY_WIDTHS = (1, 2, 4, 8)
_BLOCK = 256
_MAX_I32 = 0x7FFFFFFF
_MAX_GRID_ELEMS = _MAX_I32 - (_BLOCK - 1)
_BASIC_MOD = "sleek.ops._basic_cute"
_LOCK = threading.Lock()
_CAST_LAUNCHERS: dict[tuple[str, str, str], ScalarAotLauncher] = {}
_COPY_LAUNCHERS: dict[tuple[str, int], ScalarAotLauncher] = {}


def _get_cast_launcher(target: str, src_dt: str, dst_dt: str) -> ScalarAotLauncher:
    key = (target, src_dt, dst_dt)
    cached = _CAST_LAUNCHERS.get(key)
    if cached is not None:
        return cached
    with _LOCK:
        cached = _CAST_LAUNCHERS.get(key)
        if cached is not None:
            return cached
        if _capture.depth > 0:
            raise CaptureError(
                f"sleek.ops.cast: kernel ops_cast_{src_dt}_to_{dst_dt} was not warmed before CUDA Graph capture; "
                "warm up outside sleek.cuda.graph(...) first"
            )
        art = compile_cute_factory_aot(
            _BASIC_MOD,
            "make_cast_kernel",
            factory_kwargs={"src_dt": src_dt, "dst_dt": dst_dt},
            target=target,
            name=f"ops_cast_{src_dt}_to_{dst_dt}",
        )
        cobj = load_aot_cobject(art)
        launcher = ScalarAotLauncher(
            cobj,
            (ctypes.c_int64, ctypes.c_int64, ctypes.c_int32),
            name=art.name,
        )
        _CAST_LAUNCHERS[key] = launcher
        return launcher


def _get_copy_strided_launcher(target: str, elem_bytes: int) -> ScalarAotLauncher:
    eb = int(elem_bytes)
    key = (target, eb)
    cached = _COPY_LAUNCHERS.get(key)
    if cached is not None:
        return cached
    with _LOCK:
        cached = _COPY_LAUNCHERS.get(key)
        if cached is not None:
            return cached
        if _capture.depth > 0:
            raise CaptureError(
                f"sleek.ops.copy_strided: kernel ops_copy_strided_2d_{eb}b was not warmed before CUDA Graph capture; "
                "warm up outside sleek.cuda.graph(...) first"
            )
        art = compile_cute_factory_aot(
            _BASIC_MOD,
            "make_copy_strided_2d_kernel",
            factory_kwargs={"elem_bytes": eb},
            target=target,
            name=f"ops_copy_strided_2d_{eb}b",
        )
        cobj = load_aot_cobject(art)
        launcher = ScalarAotLauncher(
            cobj,
            (
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
            ),
            name=art.name,
        )
        _COPY_LAUNCHERS[key] = launcher
        return launcher


def _foreign_torch_tensors(*tensors: Any) -> tuple[Any, ...]:
    return tuple(t for t in tensors if t is not None and _is_torch_tensor(t))


def cast(x: Any, dtype: Any, *, out: Any = None, stream: Any = None, target: str | None = None) -> Any:
    """Explicit device dtype conversion (``float32`` / ``bfloat16`` / ``float16``) via CuTe DSL AOT.

    Supports both ``sleek.Tensor`` and CUDA ``torch.Tensor``. Zero implicit conversions elsewhere
    and zero host ``cutlass`` imports when loading precompiled artifacts (``SLEEK_AOT_OFFLINE=1``).
    """
    fn_name = "sleek.ops.cast"
    if not getattr(x, "is_cuda", False):
        raise TypeError(f"{fn_name}: input x must reside on CUDA. Fix: move x with x.to('cuda') or cast on host")
    if hasattr(x, "is_contiguous") and not x.is_contiguous():
        raise ValueError(
            f"{fn_name}: input x must be contiguous, got strides {tuple(x.stride())}. "
            "Fix: call sleek.ops.copy_strided(x) first"
        )
    src_dt = dtype_name(x)
    dst_dt = dtype_name(dtype)
    if src_dt not in _CAST_DTYPES or dst_dt not in _CAST_DTYPES:
        raise TypeError(f"{fn_name}: unsupported dtype pair {src_dt!r} -> {dst_dt!r}; supported: {_CAST_DTYPES}")
    n = int(x.numel())
    if n < 0 or n > _MAX_GRID_ELEMS:
        raise ValueError(f"{fn_name}: element count {n} exceeds signed int32 grid limit {_MAX_GRID_ELEMS}")
    shape = tuple(int(d) for d in x.shape)

    if out is not None:
        if not getattr(out, "is_cuda", False):
            raise TypeError(f"{fn_name}: out tensor must reside on CUDA")
        if tuple(int(d) for d in out.shape) != shape:
            raise ValueError(f"{fn_name}: out shape {tuple(out.shape)} != x shape {shape}")
        if dtype_name(out) != dst_dt:
            raise TypeError(f"{fn_name}: out dtype {dtype_name(out)!r} != requested {dst_dt!r}")
        if hasattr(out, "is_contiguous") and not out.is_contiguous():
            raise ValueError(f"{fn_name}: out tensor must be contiguous, got strides {tuple(out.stride())}")
        if getattr(out, "_ro", False):
            raise ValueError(f"{fn_name}: out tensor is read-only")
        dev_idx = _check_same_cuda_device((("x", x), ("out", out)), fn_name)
    else:
        dev_idx = _check_same_cuda_device((("x", x),), fn_name)
        _check_not_capturing(fn_name, "output allocation", hint="pass a pre-allocated out= tensor during capture")
    _check_primary_cuda_device(dev_idx, fn_name)

    stream_ref = _pick_stream_ref((("x", x), ("out", out)) if out is not None else (("x", x),))
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    eff_stream_h = int(resolve_stream_handle(ref=stream_ref, stream=eff_stream))

    if out is None:
        with _allocation_stream(stream_ref, eff_stream):
            out = alloc_like(x, shape, dtype)
    if n == 0:
        return out

    x_ptr = int(x.data_ptr())
    out_ptr = int(out.data_ptr())
    if _ranges_overlap(x, out) and not (src_dt == dst_dt and x_ptr == out_ptr):
        raise ValueError(
            f"{fn_name}: overlapping x and out buffers are not supported when dtypes or addresses differ"
        )
    if src_dt == dst_dt and x_ptr == out_ptr:
        return out

    in_align = _CAST_ALIGN[src_dt]
    out_align = _CAST_ALIGN[dst_dt]
    if (x_ptr % in_align) != 0:
        raise ValueError(f"{fn_name}: input x pointer {x_ptr:#x} is not {in_align}-byte aligned for {src_dt}")
    if (out_ptr % out_align) != 0:
        raise ValueError(f"{fn_name}: out pointer {out_ptr:#x} is not {out_align}-byte aligned for {dst_dt}")

    foreign = _foreign_torch_tensors(x, out)
    if src_dt == dst_dt:
        is_sleek_pair = type(out).__module__.startswith("sleek.") and type(x).__module__.startswith("sleek.")
        if is_sleek_pair:
            with _cuda.stream(eff_stream):
                out.copy_(x)
            _bump_version(out)
            if _capture.depth > 0:
                _capture.keep(x, out)
            return out

    eff_target = str(resolve_target(target))
    launcher = _get_cast_launcher(eff_target, src_dt, dst_dt)
    if foreign:
        _record_torch_tensors_stream(foreign, eff_stream_h, device=dev_idx)
    launcher.launch(eff_stream_h, x_ptr, out_ptr, n, keep_tensors=(x, out))
    _bump_version(out)
    return out


def copy_strided(src: Any, *, out: Any = None, stream: Any = None, target: str | None = None) -> Any:
    """Explicit 2-D strided-to-contiguous CUDA copy via CuTe DSL AOT (zero implicit copies in ``Tensor``)."""
    fn_name = "sleek.ops.copy_strided"
    if not getattr(src, "is_cuda", False):
        raise TypeError(f"{fn_name}: src must reside on CUDA")
    raw_shape = tuple(src.shape)
    if any(isinstance(d, bool) for d in raw_shape):
        raise TypeError(f"{fn_name}: shape dimensions must be ints, got bool in {raw_shape!r}")
    shape = tuple(int(d) for d in raw_shape)
    if len(shape) != 2:
        raise ValueError(
            f"{fn_name}: currently supports 2-D tensors, got shape {shape}. Fix: copy on host with src.cpu().contiguous()"
        )
    elem_bytes = int(src.element_size())
    if elem_bytes not in _COPY_WIDTHS:
        raise TypeError(f"{fn_name}: unsupported element width {elem_bytes} B; expected {_COPY_WIDTHS}")
    rows, cols = shape
    if rows < 0 or cols < 0:
        raise ValueError(f"{fn_name}: negative shape {shape} is not supported")
    total = rows * cols
    if total > _MAX_GRID_ELEMS:
        raise ValueError(f"{fn_name}: element count {total} exceeds signed int32 grid limit {_MAX_GRID_ELEMS}")
    raw_strides = tuple(src.stride())
    if len(raw_strides) != 2 or any(isinstance(s, bool) for s in raw_strides):
        raise TypeError(f"{fn_name}: strides must be a pair of non-bool ints, got {raw_strides!r}")
    r_st, c_st = int(raw_strides[0]), int(raw_strides[1])
    if r_st < 0 or c_st < 0:
        raise ValueError(f"{fn_name}: negative strides {(r_st, c_st)} are not supported")
    if r_st > _MAX_I32 or c_st > _MAX_I32:
        raise ValueError(f"{fn_name}: strides {(r_st, c_st)} exceed signed int32 limit {_MAX_I32}")

    if out is not None:
        if not getattr(out, "is_cuda", False):
            raise TypeError(f"{fn_name}: out tensor must reside on CUDA")
        if tuple(int(d) for d in out.shape) != shape:
            raise ValueError(f"{fn_name}: out shape {tuple(out.shape)} != src shape {shape}")
        if dtype_name(out) != dtype_name(src):
            raise TypeError(f"{fn_name}: out dtype {dtype_name(out)!r} != src dtype {dtype_name(src)!r}")
        if hasattr(out, "is_contiguous") and not out.is_contiguous():
            raise ValueError(f"{fn_name}: out tensor must be contiguous")
        if getattr(out, "_ro", False):
            raise ValueError(f"{fn_name}: out tensor is read-only")
        dev_idx = _check_same_cuda_device((("src", src), ("out", out)), fn_name)
    else:
        dev_idx = _check_same_cuda_device((("src", src),), fn_name)
        _check_not_capturing(fn_name, "output allocation", hint="pass a pre-allocated out= tensor during capture")
    _check_primary_cuda_device(dev_idx, fn_name)

    stream_ref = _pick_stream_ref((("src", src), ("out", out)) if out is not None else (("src", src),))
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    eff_stream_h = int(resolve_stream_handle(ref=stream_ref, stream=eff_stream))

    if out is None:
        with _allocation_stream(stream_ref, eff_stream):
            out = alloc_like(src, shape, src.dtype)
    if rows == 0 or cols == 0:
        return out

    src_ptr = int(src.data_ptr())
    out_ptr = int(out.data_ptr())
    is_contig = bool(src.is_contiguous())
    src_hi = src_ptr + ((rows - 1) * r_st + (cols - 1) * c_st + 1) * elem_bytes
    out_hi = out_ptr + total * elem_bytes
    strided_overlap = (src_ptr < out_hi) and (out_ptr < src_hi)
    if (_ranges_overlap(src, out) or strided_overlap) and not (is_contig and src_ptr == out_ptr):
        raise ValueError(
            f"{fn_name}: overlapping src and out buffers are not supported when non-contiguous or offset"
        )
    if is_contig and src_ptr == out_ptr:
        return out

    if (src_ptr % elem_bytes) != 0:
        raise ValueError(f"{fn_name}: src pointer {src_ptr:#x} is not {elem_bytes}-byte aligned")
    if (out_ptr % elem_bytes) != 0:
        raise ValueError(f"{fn_name}: out pointer {out_ptr:#x} is not {elem_bytes}-byte aligned")

    foreign = _foreign_torch_tensors(src, out)
    if is_contig:
        is_sleek_pair = type(out).__module__.startswith("sleek.") and type(src).__module__.startswith("sleek.")
        if is_sleek_pair:
            with _cuda.stream(eff_stream):
                out.copy_(src)
            _bump_version(out)
            if _capture.depth > 0:
                _capture.keep(src, out)
            return out

    eff_target = str(resolve_target(target))
    launcher = _get_copy_strided_launcher(eff_target, elem_bytes)
    if foreign:
        _record_torch_tensors_stream(foreign, eff_stream_h, device=dev_idx)
    launcher.launch(eff_stream_h, src_ptr, out_ptr, rows, cols, r_st, c_st, keep_tensors=(src, out))
    _bump_version(out)
    return out


def gather_rows(x: Any, indices: Any, *, out: Any = None, stream: Any = None, target: str | None = None) -> Any:
    """Explicit 2-D row gather delegating to ``sleek.algorithms.gather_rows_bounded`` (CuTe DSL AOT)."""
    from ..algorithms import gather_rows_bounded  # sleek: ignore[SLK-INT-002] -- ops is the L3 umbrella

    return gather_rows_bounded(x, indices, out=out, stream=stream, target=target)
