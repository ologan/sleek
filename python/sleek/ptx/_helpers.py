# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Framework-preserving dtype, allocation, and CUDA stream helpers (zero ``import torch``)."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

from .. import _dtype

if TYPE_CHECKING:
    from .. import cuda

def dtype_name(obj: Any) -> str:
    """Resolve canonical Sleek dtype name from a tensor, dtype object, or string without importing ``torch``."""
    raw = getattr(obj, "dtype", obj)
    if isinstance(raw, _dtype.dtype):
        return raw.name
    s = str(raw).strip()
    if s.startswith("torch."):
        s = s[6:]
    elif s.startswith("sleek."):
        s = s[6:]
    try:
        return _dtype.by_name(s).name
    except ValueError as exc:
        raise TypeError(f"sleek.ptx.dtype_name: unsupported dtype {raw!r}") from exc


def alloc_empty(shape: tuple[int, ...], dtype: Any, *, device: str = "cuda"):
    """Allocate a fresh ``sleek.Tensor`` on ``device`` without importing ``torch``."""
    from .._tensor import empty as _sleek_empty

    return _sleek_empty(shape, dtype=_dtype.by_name(dtype_name(dtype)), device=device)


def alloc_like(ref_tensor: Any, shape: tuple[int, ...], dtype: Any = None):
    """Allocate a CUDA tensor matching ``ref_tensor``'s framework (``sleek.Tensor`` or ``torch.Tensor``).

    Never imports ``torch`` when ``ref_tensor`` is a ``sleek.Tensor``. When ``ref_tensor`` is already
    a foreign CUDA ``torch.Tensor``, allocates on ``ref_tensor.device`` via ``sys.modules['torch']``.
    """
    dt_str = dtype_name(ref_tensor if dtype is None else dtype)
    from .._hosted_launch import _is_torch_tensor

    if _is_torch_tensor(ref_tensor) and getattr(ref_tensor, "is_cuda", False):
        torch = sys.modules["torch"]
        dt_obj = getattr(torch, dt_str, None)
        if dt_obj is None:
            raise TypeError(f"sleek.ptx.alloc_like: unsupported torch dtype {dt_str!r}")
        return torch.empty(shape, dtype=dt_obj, device=ref_tensor.device)
    from .._tensor import empty as _sleek_empty

    ref_dev = getattr(ref_tensor, "device", "cuda")
    if ref_dev is None or not _is_cuda_device(ref_dev):
        ref_dev = "cuda"
    return _sleek_empty(shape, dtype=_dtype.by_name(dt_str), device=ref_dev)




def _is_cuda_device(dev: Any) -> bool:
    if dev is None:
        return False
    if isinstance(dev, int) and not isinstance(dev, bool):
        return True
    if isinstance(dev, str):
        return dev.startswith("cuda")
    return getattr(dev, "type", None) == "cuda"


def _torch_current_stream_handle(device: Any = None) -> int | None:
    """Return active PyTorch CUDA stream handle for ``device`` if ``torch`` is already loaded, else ``None``."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is None or not cuda_mod.is_available():
        return None
    if device is not None and _is_cuda_device(device):
        return int(cuda_mod.current_stream(device).cuda_stream)
    return int(cuda_mod.current_stream().cuda_stream)


def resolve_stream(ref: Any = None, stream: Any = None) -> cuda.Stream | None:
    """Normalize a stream specification into a ``sleek.cuda.Stream`` (or ``None`` for ambient Sleek stream).

    Accepts:
      - ``None``: uses Sleek's ambient current stream (returns ``None``), except when ``ref`` is a
        PyTorch CUDA tensor, Sleek is not currently capturing a graph (``_capture.depth == 0``),
        and Sleek's current stream is the legacy default stream (handle ``0``), in which case it
        inherits PyTorch's active CUDA stream for ``ref.device`` without importing ``torch``.
      - ``sleek.cuda.Stream``: returned unchanged (including handle ``0`` from ``sleek.cuda.default_stream()``).
      - ``sleek._native.Stream``: wrapped as ``sleek.cuda.Stream``.
      - ``int`` (non-bool): returns ``cuda.Stream(handle=int(stream))`` unconditionally (including ``0``,
        so explicit ``stream=0`` is distinct from ``None`` = ambient Sleek stream).
      - Any object with ``.cuda_stream`` (e.g. ``torch.cuda.Stream`` or ``torch.cuda.default_stream()``):
        extracts ``int(stream.cuda_stream)`` and returns ``cuda.Stream(handle=int(h))`` unconditionally
        (including handle ``0``).
    """
    from .. import _capture, _native, cuda
    from .._hosted_launch import _is_torch_tensor

    if stream is not None:
        if isinstance(stream, cuda.Stream):
            return stream
        if isinstance(stream, _native.Stream):
            return cuda.Stream(_native_stream=stream)
        if isinstance(stream, int) and not isinstance(stream, bool):
            return cuda.Stream(handle=int(stream))
        cs = getattr(stream, "cuda_stream", None)
        if cs is not None:
            return cuda.Stream(handle=int(cs))
        raise TypeError(f"Unsupported stream type: {type(stream).__name__}")

    if (
        ref is not None
        and _capture.depth == 0
        and int(_native.current_stream_handle()) == 0
        and _is_torch_tensor(ref)
    ):
        if getattr(ref, "is_cuda", True) is False:
            return None
        dev = getattr(ref, "device", None)
        h = _torch_current_stream_handle(dev if _is_cuda_device(dev) else None)
        if h:
            return cuda.Stream(handle=int(h))
    return None


