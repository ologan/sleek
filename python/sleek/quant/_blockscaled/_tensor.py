# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Layer-2 ``BlockScaledTensor`` container pairing quantized codes, block scales, and format metadata.

Strict Layer-2 DAG: imports only Layer 0..2 modules (``dsl._core.blockscaled``).
Zero top-level ``cutlass``, ``cuda``, ``torch``, or ``numpy`` imports.
"""
from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Any

from ...dsl._core.blockscaled import BlockScaled

__all__ = ["BlockScaledTensor"]


def _is_bool_like(val: object) -> bool:
    return isinstance(val, bool) or type(val).__name__ in ("bool", "bool_")


def _strict_int(name: str, val: object) -> int:
    if _is_bool_like(val):
        raise TypeError(f"BlockScaledTensor.{name} must be an int (not bool), got {type(val).__name__} ({val!r})")
    if isinstance(val, int):
        return int(val)
    if not isinstance(val, type):
        try:
            return operator.index(val)
        except TypeError:
            pass
    raise TypeError(f"BlockScaledTensor.{name} must be an int, got {type(val).__name__} ({val!r})")


@dataclass(frozen=True, slots=True)
class BlockScaledTensor:
    """Immutable container holding quantized block-scaled codes, block scales, and optional tensor scales.

    Fields:
      codes             quantized element buffer (e.g. ``float8_e4m3fn``, ``float8_e5m2``, ``float4_e2m1fn_x2``/``uint8``)
      scales            block scale-factor buffer (1-D ``uint8`` for ``cutlass_128x4``/``sm103_8x4x4``, N-D for ``flat_2d``)
      format            canonical :class:`sleek.dsl.BlockScaled` storage descriptor
      logical_shape     logical unquantized tensor shape ``tuple[int, ...]`` of rank ``>= 2`` with positive extents
      block_axis        axis along which blocks run (normalized ``block_axis % ndim`` must be ``ndim - 1`` or ``ndim - 2``;
                        ``-1`` = CuTe ``OperandMajorMode.K``, ``-2`` = CuTe ``OperandMajorMode.MN``)
      tensor_scale      optional per-tensor second-level scale ``s_tensor`` (e.g. NVFP4 2-level)
      inv_tensor_scale  optional reciprocal per-tensor scale ``1 / s_tensor`` (``norm_const`` for NVFP4)
    """

    codes: Any
    scales: Any
    format: BlockScaled
    logical_shape: tuple[int, ...]
    block_axis: int = -1
    tensor_scale: Any | None = None
    inv_tensor_scale: Any | None = None

    def __post_init__(self) -> None:
        if self.codes is None:
            raise ValueError("BlockScaledTensor.codes must not be None")
        if self.scales is None:
            raise ValueError("BlockScaledTensor.scales must not be None")
        if not isinstance(self.format, BlockScaled):
            raise TypeError(
                f"BlockScaledTensor.format must be a BlockScaled instance, got {type(self.format).__name__}"
            )
        if not isinstance(self.logical_shape, tuple):
            raise TypeError(
                f"BlockScaledTensor.logical_shape must be a tuple of positive ints, "
                f"got {type(self.logical_shape).__name__}"
            )
        ndim = len(self.logical_shape)
        if ndim < 2:
            raise ValueError(
                f"BlockScaledTensor.logical_shape must have rank >= 2, got {self.logical_shape!r}"
            )
        norm_shape = tuple(_strict_int(f"logical_shape[{i}]", d) for i, d in enumerate(self.logical_shape))
        if any(d <= 0 for d in norm_shape):
            raise ValueError(
                f"BlockScaledTensor.logical_shape entries must be strictly positive, got {norm_shape!r}"
            )
        object.__setattr__(self, "logical_shape", norm_shape)

        raw_axis = _strict_int("block_axis", self.block_axis)
        if raw_axis < -ndim or raw_axis >= ndim:
            raise ValueError(
                f"BlockScaledTensor.block_axis={raw_axis} out of bounds for rank-{ndim} shape {norm_shape}"
            )
        norm_axis = raw_axis % ndim
        if norm_axis not in (ndim - 1, ndim - 2):
            raise ValueError(
                f"BlockScaledTensor.block_axis must resolve to ndim - 1 (K-major) or ndim - 2 (MN-major), "
                f"got block_axis={raw_axis} (axis={norm_axis}) for rank-{ndim} shape {norm_shape}"
            )
        object.__setattr__(self, "block_axis", raw_axis)

    @property
    def is_k_major(self) -> bool:
        """True iff blocks run along the last logical dimension (CuTe ``OperandMajorMode.K``)."""
        ndim = len(self.logical_shape)
        return (self.block_axis % ndim) == (ndim - 1)

    @property
    def sf_vec_size(self) -> int:
        """1-D block scale-factor vector size (delegates to ``format.sf_vec_size``; raises on 2-D blocks)."""
        return self.format.sf_vec_size

    @property
    def padded_scale_shape(self) -> tuple[int, ...]:
        """CuTe 4.9.0-aligned padded logical scale shape respecting ``is_k_major``."""
        return self.format.padded_scale_shape(self.logical_shape, is_k_major=self.is_k_major)
