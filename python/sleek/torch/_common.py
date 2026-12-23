# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared PyTorch integration utilities: dtype maps, stream bridge, bounded caches, and DLPack helpers."""
from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any

try:
    import torch
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "sleek.torch requires PyTorch (core sleek runs without PyTorch; install torch to use sleek.torch)"
    ) from exc

from .._compile import _resolve_default_target
from ..ptx import resolve_stream

_assume_const = getattr(getattr(torch, "compiler", None), "assume_constant_result", lambda fn: fn)

_CACHE_LOCK = threading.Lock()
_KERNEL_CACHES: dict[str, Any] = {}

_TORCH_TO_SLEEK_DT: dict[torch.dtype, str] = {}
for _dt_name in (
    "bfloat16", "float16", "float32", "float64",
    "int8", "int16", "int32", "int64", "uint8", "bool",
    "float8_e4m3fn", "float8_e5m2",
):
    _dt_obj = getattr(torch, _dt_name, None)
    if _dt_obj is not None:
        _TORCH_TO_SLEEK_DT[_dt_obj] = _dt_name

_SLEEK_TO_TORCH_DT: dict[str, torch.dtype] = {v: k for k, v in _TORCH_TO_SLEEK_DT.items()}


def _torch_dt_name(dt: torch.dtype) -> str:
    name = _TORCH_TO_SLEEK_DT.get(dt)
    if name is None:
        raise TypeError(f"sleek.torch: unsupported dtype {dt}")
    return name


def _resolve_torch_stream(ref: Any = None, stream: Any = None):
    """Normalize a PyTorch stream (or active ``torch.cuda.current_stream()``) via ``sleek.ptx.resolve_stream``."""
    if stream is not None:
        return resolve_stream(ref=ref, stream=stream)
    if ref is not None:
        return resolve_stream(ref=ref, stream=None)
    if torch.cuda.is_available():
        return resolve_stream(stream=torch.cuda.current_stream())
    return None


def _get_kcache(target: str | None):
    from ..autograd._gpu_kernels import _KernelCache

    eff = _resolve_default_target(target)
    with _CACHE_LOCK:
        kc = _KERNEL_CACHES.get(eff)
        if kc is None:
            kc = _KernelCache(target=eff, allow_spill=False)
            _KERNEL_CACHES[eff] = kc
        return kc


class _BoundedRegistry:
    """Thread-safe bounded LRU cache preventing unbounded strong-reference growth in custom-op registries."""

    def __init__(self, *, maxsize: int = 256, lock: threading.Lock | None = None) -> None:
        self._maxsize = max(1, int(maxsize))
        self._lock = lock if lock is not None else threading.Lock()
        self._data: OrderedDict[str, Any] = OrderedDict()

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            if key not in self._data:
                return default
            self._data.move_to_end(key)
            return self._data[key]

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self._maxsize:
                self._data.popitem(last=False)

    def __getitem__(self, key: str) -> Any:
        with self._lock:
            val = self._data[key]
            self._data.move_to_end(key)
            return val

    def __setitem__(self, key: str, value: Any) -> None:
        self.set(key, value)

    def __contains__(self, key: str) -> bool:
        with self._lock:
            return key in self._data

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def items(self) -> list[tuple[str, Any]]:
        with self._lock:
            return list(self._data.items())

    def keys(self) -> list[str]:
        with self._lock:
            return list(self._data.keys())

    def values(self) -> list[Any]:
        with self._lock:
            return list(self._data.values())


def _allow_meta_device() -> bool:
    """Return True during Dynamo compilation or active FakeTensorMode tracing."""
    if torch.compiler.is_compiling():
        return True
    from torch._guards import detect_fake_mode

    return detect_fake_mode() is not None


def _check_cuda_same_device(
    tensors: tuple[tuple[str, torch.Tensor | None], ...],
    fn_name: str,
    *,
    allow_meta: bool = False,
) -> torch.device | None:
    """Validate that all non-None tensors live on CUDA (or ``meta`` when tracing) and share one device."""
    ref_name: str | None = None
    ref_dev: torch.device | None = None
    for name, t in tensors:
        if t is None:
            continue
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{fn_name}: {name} must be a torch.Tensor, got {type(t).__name__}")
        dev = t.device
        if dev.type != "cuda" and not (allow_meta and dev.type == "meta"):
            raise ValueError(f"{fn_name}: {name} must live on a CUDA device, got device={dev!r}")
        if ref_dev is None:
            ref_name = name
            ref_dev = dev
        elif dev != ref_dev:
            raise ValueError(
                f"{fn_name}: all tensor arguments must be on the same device, "
                f"got {ref_name}.device={ref_dev!r} vs {name}.device={dev!r}"
            )
    return ref_dev


def _register_forward_only_autograd(op: Any, message: str) -> None:
    """Register an explicit autograd hook that fails loudly with ``NotImplementedError`` on backward."""

    def _setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        del ctx, inputs, output

    def _backward(ctx: Any, *grads: Any):
        del ctx, grads
        raise NotImplementedError(message)

    op.register_autograd(_backward, setup_context=_setup_context)


def to_sleek_tensor(t: torch.Tensor):
    """Zero-copy view of a ``torch.Tensor`` as a ``sleek.Tensor`` via DLPack."""
    import sleek

    return sleek.from_dlpack(t)


def from_sleek_tensor(t: Any) -> torch.Tensor:
    """Zero-copy view of a ``sleek.Tensor`` as a ``torch.Tensor`` via DLPack."""
    return torch.from_dlpack(t)


__all__ = [
    "torch",
    "_assume_const",
    "_CACHE_LOCK",
    "_BoundedRegistry",
    "_TORCH_TO_SLEEK_DT",
    "_SLEEK_TO_TORCH_DT",
    "_torch_dt_name",
    "_resolve_torch_stream",
    "_get_kcache",
    "_allow_meta_device",
    "_check_cuda_same_device",
    "_register_forward_only_autograd",
    "to_sleek_tensor",
    "from_sleek_tensor",
]
