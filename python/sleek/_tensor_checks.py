# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared CUDA tensor validation, aliasing, stream-binding, and capture-guard helpers.

Centralizes the common host-side runtime checks used across Blackwell kernel
modules (``sleek.ssm``, ``sleek.splitk``, ``sleek.algorithms._ema``,
``sleek.algorithms._segment``) with zero ``import torch`` dependency and zero
module-level mutable state.
"""
from __future__ import annotations

import contextlib
import sys
from typing import Any

from . import _capture, cuda
from ._errors import CaptureError
from ._hosted_launch import _is_foreign_cuda_tensor
from ._tensor import Tensor as _SleekTensor
from .ptx import _is_cuda_device, dtype_name

__all__ = [
    "_allocation_stream",
    "_bump_version",
    "_check_cuda_tensor",
    "_check_not_capturing",
    "_check_primary_cuda_device",
    "_check_same_cuda_device",
    "_check_writable",
    "_cuda_device_index",
    "_is_exact_same_buffer",
    "_pick_stream_ref",
    "_ranges_overlap",
    "_record_foreign_stream",
    "_tensor_byte_range",
]


def _cuda_device_index(t: Any) -> int:
    if type(t) is _SleekTensor:
        if not t.is_cuda:
            raise TypeError(f"tensor must live on CUDA, got device={t.device!r}")
        idx = t.device.index
        if idx is not None:
            return int(idx)
        return int(cuda.current_device()) if cuda.is_available() else 0
    dev = getattr(t, "device", None)
    is_cuda_attr = getattr(t, "is_cuda", None)
    if is_cuda_attr is False:
        raise TypeError(f"tensor must live on CUDA, got device={dev!r}")
    dev_type = getattr(dev, "type", None)
    if dev_type is not None:
        if dev_type != "cuda":
            raise TypeError(f"tensor must live on CUDA, got device={dev!r}")
        idx = getattr(dev, "index", None)
        if idx is not None:
            return int(idx)
        return int(cuda.current_device()) if cuda.is_available() else 0
    if isinstance(dev, str):
        prefix, sep, idx_s = dev.strip().partition(":")
        if prefix != "cuda":
            raise TypeError(f"tensor must live on CUDA, got device={dev!r}")
        if sep and idx_s:
            return int(idx_s)
        return int(cuda.current_device()) if cuda.is_available() else 0
    if is_cuda_attr is True:
        return int(cuda.current_device()) if cuda.is_available() else 0
    raise TypeError(f"tensor must live on CUDA, got device={dev!r}")


def _check_primary_cuda_device(dev_idx: int, fn_name: str) -> None:
    if cuda.is_available():
        cur_dev = int(cuda.current_device())
        if dev_idx != cur_dev:
            raise ValueError(
                f"{fn_name}: tensors live on cuda:{dev_idx}, "
                f"but Sleek's active primary CUDA device is cuda:{cur_dev}"
            )


def _check_same_cuda_device(items: tuple[tuple[str, Any], ...] | list[tuple[str, Any]], fn_name: str) -> int:
    ref_name: str | None = None
    ref_idx: int | None = None
    for name, t in items:
        if t is None:
            continue
        idx = _cuda_device_index(t)
        if ref_idx is None:
            ref_name = name
            ref_idx = idx
        elif idx != ref_idx:
            raise ValueError(
                f"{fn_name}: all CUDA tensors must live on the same device "
                f"({ref_name} is on cuda:{ref_idx}, {name} is on cuda:{idx})"
            )
    return 0 if ref_idx is None else ref_idx


def _tensor_byte_range(t: Any) -> tuple[int, int]:
    """Return conservative ``[lo, hi)`` byte span covering strided views (empty ``(0, 0)`` if 0-numel)."""
    if type(t) is _SleekTensor:
        if t._numel <= 0:
            return (0, 0)
        eb = int(t.dtype.itemsize)
        shape = t.shape
        strides = t._strides
        base = int(t._ptr)
        n_el = int(t._numel)
    else:
        shape = tuple(int(d) for d in getattr(t, "shape", ()))
        numel_fn = getattr(t, "numel", None)
        if callable(numel_fn):
            n_el = int(numel_fn())
        else:
            n_el = 1
            for d in shape:
                n_el *= int(d)
        if n_el <= 0:
            return (0, 0)
        es_fn = getattr(t, "element_size", None)
        if callable(es_fn):
            eb = int(es_fn())
        else:
            from . import _dtype

            eb = int(_dtype.by_name(dtype_name(t)).itemsize)
        base = int(t.data_ptr())
        strides_fn = getattr(t, "stride", None)
        strides = tuple(int(s) for s in strides_fn()) if callable(strides_fn) else None

    if shape and strides is not None and len(strides) == len(shape):
        lo_off = 0
        hi_off = 0
        for d, s in zip(shape, strides, strict=True):
            if d > 1:
                delta = (d - 1) * s
                if delta < 0:
                    lo_off += delta
                else:
                    hi_off += delta
        return (base + lo_off * eb, base + (hi_off + 1) * eb)
    return (base, base + n_el * eb)


def _ranges_overlap(a: Any, b: Any) -> bool:
    a0, a1 = _tensor_byte_range(a)
    b0, b1 = _tensor_byte_range(b)
    if a0 == a1 or b0 == b1:
        return False
    return a0 < b1 and b0 < a1


def _is_exact_same_buffer(a: Any, b: Any) -> bool:
    return (
        int(a.data_ptr()) == int(b.data_ptr())
        and tuple(int(v) for v in a.shape) == tuple(int(v) for v in b.shape)
        and dtype_name(a) == dtype_name(b)
    )


def _check_writable(name: str, t: Any, fn_name: str) -> None:
    if type(t) is _SleekTensor:
        if t._ro:
            raise RuntimeError(f"{fn_name}: {name} is read-only and cannot be mutated")
        return
    if getattr(t, "_ro", False):
        raise RuntimeError(f"{fn_name}: {name} is read-only and cannot be mutated")


def _bump_version(t: Any) -> None:
    if type(t) is _SleekTensor:
        t._base.version += 1
        return
    base = getattr(t, "_base", None)
    if base is not None and isinstance(getattr(base, "version", None), int):
        base.version += 1


def _check_cuda_tensor(name: str, t: Any, want_dts: tuple[str, ...], fn_name: str) -> str:
    if type(t) is _SleekTensor:
        if not t.is_cuda:
            raise TypeError(f"{fn_name}: {name} must live on CUDA")
        got_dt = t.dtype.name
        if got_dt not in want_dts:
            raise TypeError(f"{fn_name}: {name} must have dtype in {want_dts}, got {got_dt}")
        if not t.is_contiguous():
            raise ValueError(f"{fn_name}: {name} must be contiguous")
        return got_dt
    if not getattr(t, "is_cuda", False):
        raise TypeError(f"{fn_name}: {name} must live on CUDA")
    got_dt = dtype_name(t)
    if got_dt not in want_dts:
        raise TypeError(f"{fn_name}: {name} must have dtype in {want_dts}, got {got_dt}")
    if hasattr(t, "is_contiguous") and not t.is_contiguous():
        raise ValueError(f"{fn_name}: {name} must be contiguous")
    return got_dt


def _is_torch_tensor(t: Any) -> bool:
    """True when ``t`` is a PyTorch CUDA/CPU tensor (or torch mock), without importing ``torch``."""
    if t is None or type(t) is _SleekTensor or not hasattr(t, "data_ptr"):
        return False
    mod = type(t).__module__
    if mod == "torch" or mod.startswith("torch."):
        return True
    torch_mod = sys.modules.get("torch")
    tensor_cls = getattr(torch_mod, "Tensor", None) if torch_mod is not None else None
    return isinstance(tensor_cls, type) and isinstance(t, tensor_cls)


def _pick_stream_ref(items: tuple[tuple[str, Any], ...] | list[tuple[str, Any]]) -> Any:
    """Choose a consistent CUDA stream/allocation reference tensor, preferring foreign CUDA tensors if present."""
    first_cuda: Any = None
    first_any: Any = None
    has_non_sleek = False
    for _, t in items:
        if t is None:
            continue
        if first_any is None:
            first_any = t
        if type(t) is _SleekTensor:
            if first_cuda is None and t.is_cuda:
                first_cuda = t
        else:
            has_non_sleek = True
            break
    if not has_non_sleek:
        return first_cuda if first_cuda is not None else first_any
    for _, t in items:
        if t is not None and _is_torch_tensor(t) and getattr(t, "is_cuda", False):
            return t
    for _, t in items:
        if t is not None and _is_foreign_cuda_tensor(t) and getattr(t, "is_cuda", False):
            return t
    for _, t in items:
        if t is not None and getattr(t, "is_cuda", False):
            return t
    return first_any


@contextlib.contextmanager
def _allocation_stream(alloc_ref: Any, eff_stream: cuda.Stream | None):
    """Bind stream-ordered CUDA allocation to ``eff_stream`` (Sleek or foreign ``torch``) without importing torch."""
    if _is_foreign_cuda_tensor(alloc_ref) and getattr(alloc_ref, "is_cuda", True) is not False:
        if not _is_torch_tensor(alloc_ref):
            if eff_stream is None:
                yield None
                return
            with cuda.stream(eff_stream):
                yield None
            return
        torch_mod = sys.modules.get("torch")
        cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
        if cuda_mod is not None:
            is_avail = getattr(cuda_mod, "is_available", None)
            if callable(is_avail) and not is_avail():
                yield None
                return
            raw_h = (
                int(eff_stream.cuda_stream)
                if eff_stream is not None
                else int(cuda.current_stream_handle())
            )
            dev = getattr(alloc_ref, "device", None)
            if not _is_cuda_device(dev):
                dev = None
            if eff_stream is None and raw_h == 0:
                cur_fn = getattr(cuda_mod, "current_stream", None)
                cur_torch_h = int(cur_fn(dev).cuda_stream) if callable(cur_fn) else 0
                if cur_torch_h == 0:
                    yield None
                    return
            ext = (
                cuda_mod.ExternalStream(raw_h, device=dev)
                if raw_h != 0
                else cuda_mod.default_stream(dev)
            )
            with cuda_mod.stream(ext):
                yield ext
            return
        yield None
        return
    if eff_stream is None:
        yield None
        return
    with cuda.stream(eff_stream):
        yield None


def _record_foreign_stream(buf: Any, foreign_ext: Any) -> None:
    if (
        foreign_ext is not None
        and buf is not None
        and _is_foreign_cuda_tensor(buf)
        and getattr(buf, "is_cuda", True) is not False
        and hasattr(buf, "record_stream")
    ):
        buf.record_stream(foreign_ext)


def _check_not_capturing(fn_name: str, what: str, *, hint: str | None = None) -> None:
    """Refuse dynamic CUDA allocation while ``sleek.cuda.graph(...)`` capture is active."""
    if _capture.depth > 0:
        suffix = hint or "pre-allocate all outputs outside sleek.cuda.graph(...)"
        raise CaptureError(f"{fn_name}: cannot allocate {what} during CUDA Graph capture; {suffix}")
