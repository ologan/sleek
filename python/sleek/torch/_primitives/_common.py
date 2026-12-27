# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared validation, DLPack/aliasing, and custom-op registration helpers for ``sleek.torch._primitives``."""
from __future__ import annotations

import sys
from typing import Any

from ...ptx import dtype_name as _sleek_dtype_name
from .._common import _CACHE_LOCK, from_sleek_tensor, torch

_PRIMITIVE_OPS_READY = False
_FP8_E4M3_DT = getattr(torch, "float8_e4m3fn", None)
_MAX_CUDA_GRID_X = (1 << 31) - 1
_F32_OVERFLOW_THRESHOLD = float.fromhex("0x1.ffffffp+127")


def _any_requires_grad(*tensors: torch.Tensor | None) -> bool:
    return any(t is not None and t.requires_grad for t in tensors)


def _is_sleek_tensor(t: Any) -> bool:
    return type(t).__module__.startswith("sleek") and hasattr(t, "data_ptr")


class _NoSyncDLPackProxy:
    """Zero-sync DLPack proxy for a ``sleek.Tensor`` already produced on PyTorch's active CUDA stream.

    Delegates ``__dlpack__`` with ``stream=-1`` so ``torch.from_dlpack`` skips DLPack stream-0
    event synchronization (safe inside ``torch.cuda.graph(...)`` capture).
    """

    __slots__ = ("_t",)

    def __init__(self, t: Any) -> None:
        self._t = t

    def __dlpack__(self, stream: Any = None, **kwargs: Any) -> Any:
        del stream
        return self._t.__dlpack__(stream=-1, **kwargs)

    def __dlpack_device__(self) -> tuple[int, int]:
        return self._t.__dlpack_device__()


def _ws_buf_dtype_name(buf: Any) -> str:
    if isinstance(buf, torch.Tensor):
        dt = buf.dtype
        if dt == torch.float32:
            return "float32"
        if dt == torch.bfloat16:
            return "bfloat16"
        return str(dt)
    raw_dt = getattr(buf, "dtype", None)
    raw_name = getattr(raw_dt, "name", None)
    if isinstance(raw_name, str):
        return raw_name
    return _sleek_dtype_name(buf)


def _tensor_byte_range(t: Any) -> tuple[int, int]:
    nbytes = int(t.numel()) * int(t.element_size())
    if nbytes <= 0:
        return (0, 0)
    start = int(t.data_ptr())
    return (start, start + nbytes)


def _tensor_storage_byte_range(t: Any) -> tuple[int, int]:
    """Return the bounding byte span ``[min_ptr, max_ptr)`` accessed by contiguous or strided tensor ``t``."""
    numel = int(t.numel())
    elem_size = int(t.element_size())
    if numel <= 0 or elem_size <= 0:
        return (0, 0)
    base_ptr = int(t.data_ptr())
    if t.is_contiguous():
        return (base_ptr, base_ptr + numel * elem_size)
    min_off = 0
    max_off = 0
    for dim, st in zip(t.shape, t.stride(), strict=True):
        span = (int(dim) - 1) * int(st)
        if span < 0:
            min_off += span
        else:
            max_off += span
    return (base_ptr + min_off * elem_size, base_ptr + (max_off + 1) * elem_size)


def _check_no_byte_overlap(
    written: tuple[tuple[str, Any], ...],
    read_only: tuple[tuple[str, Any | None], ...],
    fn_name: str,
) -> None:
    for wn, wb in written:
        s1, e1 = _tensor_storage_byte_range(wb)
        if s1 == e1:
            continue
        for rn, rb in read_only:
            if rb is None:
                continue
            s2, e2 = _tensor_storage_byte_range(rb)
            if s2 == e2:
                continue
            if s1 < e2 and s2 < e1:
                raise ValueError(f"{fn_name}: {wn} must not alias or overlap {rn} in memory")


def _normalize_gemm_out_dtype(out_dtype: torch.dtype | str) -> str:
    if out_dtype == torch.bfloat16 or out_dtype in ("bfloat16", "bf16"):
        return "bfloat16"
    if out_dtype == torch.float32 or out_dtype in ("float32", "fp32", "f32"):
        return "float32"
    raise TypeError(
        f"sleek.torch: out_dtype must be torch.bfloat16, torch.float32, 'bfloat16', or 'float32', got {out_dtype!r}"
    )


def _check_fp8_input_dtype(name: str, t: torch.Tensor, fn_name: str) -> None:
    if t.dtype == torch.uint8:
        return
    if _FP8_E4M3_DT is not None and t.dtype == _FP8_E4M3_DT:
        return
    raise TypeError(f"{fn_name}: {name} must have dtype float8_e4m3fn or uint8, got {t.dtype}")


def _validate_opt_pos_int(val: int | None, name: str, fn_name: str) -> int:
    if val is None:
        return -1
    if isinstance(val, bool) or not isinstance(val, (int, torch.SymInt)) or val < 1:
        raise ValueError(f"{fn_name}: {name} must be None or an integer >= 1, got {val!r}")
    return val


def _validate_encoded_pos_int(val: int, name: str, fn_name: str) -> int | None:
    if isinstance(val, bool) or not isinstance(val, (int, torch.SymInt)) or val == 0 or val < -1:
        raise ValueError(f"{fn_name}: {name} must be -1 (auto) or an integer >= 1, got {val!r}")
    return None if val == -1 else val


def _is_exact_same_torch_buffer(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        int(a.data_ptr()) == int(b.data_ptr())
        and tuple(int(v) for v in a.shape) == tuple(int(v) for v in b.shape)
        and a.dtype == b.dtype
        and a.is_contiguous()
        and b.is_contiguous()
    )


def _wrap_sleek_or_torch(v: Any) -> torch.Tensor | None:
    if v is None or isinstance(v, torch.Tensor):
        return v
    if _is_sleek_tensor(v):
        return torch.from_dlpack(_NoSyncDLPackProxy(v))
    return _as_torch_tensor(v)


def _as_torch_tensor(t: Any) -> torch.Tensor:
    if isinstance(t, torch.Tensor):
        return t
    return from_sleek_tensor(t)


def _ensure_primitive_custom_ops() -> None:
    global _PRIMITIVE_OPS_READY
    if _PRIMITIVE_OPS_READY:
        return
    with _CACHE_LOCK:
        if _PRIMITIVE_OPS_READY:
            return
        from ._conv1d import _register_conv1d_ops
        from ._ema import _register_ema_ops
        from ._fp8 import _register_fp8_ops
        from ._mla import _register_mla_ops
        from ._splitk import _register_splitk_ops
        from ._ssm import _register_ssm_ops
        from ._tma_reduce import _register_tma_reduce_ops
        from ._w4a16 import _register_w4a16_ops

        _register_mla_ops()
        _register_fp8_ops()
        _register_w4a16_ops()
        _register_tma_reduce_ops()
        _register_ssm_ops()
        _register_splitk_ops()
        _register_ema_ops()
        _register_conv1d_ops()
        _PRIMITIVE_OPS_READY = True
        pkg = sys.modules.get("sleek.torch._primitives")
        if pkg is not None:
            pkg._PRIMITIVE_OPS_READY = True
