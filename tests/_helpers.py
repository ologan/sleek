# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared test helpers: BF16 conversions and zero-torch capability queries."""
from __future__ import annotations

import importlib.util
import os
from typing import Any

import numpy as np

from sleek._dtype import bf16_u16_to_f32, f32_to_bf16_u16

__all__ = [
    "bf16_cuda_to_f32",
    "bf16_round_f32",
    "bf16_u16_to_f32",
    "bf16_u16_to_f64",
    "f32_to_bf16_u16",
    "has_cuda",
    "has_torch",
    "to_bf16_cuda",
    "to_gpu_bf16",
]


def bf16_u16_to_f64(u16: np.ndarray) -> np.ndarray:
    """Convert raw BF16 ``uint16`` bit patterns to ``float64``."""
    return bf16_u16_to_f32(u16).astype(np.float64)


def bf16_round_f32(arr: np.ndarray) -> np.ndarray:
    """Round an FP32-convertible NumPy array to BF16 and widen back to ``float32``."""
    return bf16_u16_to_f32(f32_to_bf16_u16(arr))


def to_gpu_bf16(arr: np.ndarray) -> Any:
    """Convert a NumPy float array to a contiguous CUDA ``sleek.bfloat16`` tensor."""
    import sleek

    src = np.ascontiguousarray(arr, dtype=np.float32)
    u16 = f32_to_bf16_u16(src)
    return sleek.from_numpy(np.ascontiguousarray(u16)).to("cuda").view(sleek.bfloat16).view(*src.shape)


def to_bf16_cuda(arr: np.ndarray) -> Any:
    """Alias for ``to_gpu_bf16`` returning a contiguous CUDA ``sleek.bfloat16`` tensor."""
    return to_gpu_bf16(arr)


def bf16_cuda_to_f32(t: Any) -> np.ndarray:
    """Copy a CUDA (or host) ``sleek.bfloat16`` tensor to a ``float32`` NumPy array."""
    import sleek

    u16 = t.view(sleek.uint16).cpu().numpy()
    return bf16_u16_to_f32(u16).reshape(t.shape)


def has_cuda() -> bool:
    """Lazily check for an available CUDA GPU via ``sleek._native.device_count()`` without importing ``torch``."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return False
    try:
        import sleek

        return bool(sleek.cuda.is_available())
    except Exception:
        return False


def has_torch() -> bool:
    """Check whether ``torch`` is installed (and not blocked by ``SLEEK_DSL_BLOCK``) without importing it."""
    blocked = {tok.strip() for tok in os.environ.get("SLEEK_DSL_BLOCK", "").split(",") if tok.strip()}
    if "torch" in blocked:
        return False
    return importlib.util.find_spec("torch") is not None
