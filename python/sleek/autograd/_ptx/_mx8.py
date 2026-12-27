# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared Blackwell Row-MX8 (E4M3 + UE8M0 128x4 blocked scales) layout helpers.

Centralizes Row-MX8 scale buffer sizing and width validation shared across
``rmsnorm_fwd_mx8``, ``layernorm_fwd_mx8``, ``gelu_tanh_fwd_mx8``, and ``swiglu_fwd_mx8``
for arbitrary widths ``D >= 32, D % 32 == 0`` (including ``D > 4096`` MLP intermediate widths).
"""
from __future__ import annotations


def mx8_scale_buffer_bytes(m: int, d: int) -> int:
    """Return byte length of the CUTLASS 128x4 blocked UE8M0 scale buffer for ``[m, d]`` (``d % 32 == 0``)."""
    mi, di = int(m), int(d)
    if di <= 0 or (di % 32) != 0:
        raise ValueError(f"mx8_scale_buffer_bytes requires d > 0 and d % 32 == 0, got {d}")
    if mi < 0:
        raise ValueError(f"mx8_scale_buffer_bytes requires m >= 0, got {m}")
    if mi == 0:
        return 0
    return ((mi + 127) // 128) * (((di // 32) + 3) // 4) * 512


def validate_mx8_width(d: int, *, kernel_name: str) -> int:
    """Validate ``D >= 32`` and ``D % 32 == 0`` for fused Row-MX8 kernels (supports arbitrary ``D > 4096``)."""
    di = int(d)
    if di < 32 or (di % 32) != 0:
        raise ValueError(f"{kernel_name} requires d >= 32 and d % 32 == 0, got {d}")
    return di


__all__ = [
    "mx8_scale_buffer_bytes",
    "validate_mx8_width",
]
