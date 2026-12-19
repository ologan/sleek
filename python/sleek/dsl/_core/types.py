# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared pure mathematical ValueType for both ProgramGraph (B2) and StepGraph (graph.py).

Keeps storage facts (pool, persistence, alignment, zero_init) strictly on the StepGraph
``TensorSpec`` side so the mathematical type stays small and flag-free.
Pure Python (Layer L0).
"""
from __future__ import annotations

from dataclasses import dataclass

from .base import DType, dt

_BY_NAME: dict[str, DType] = {
    v.name: v for v in vars(dt).values() if isinstance(v, DType)
}
_ALIASES: dict[str, str] = {
    "f32": "float32", "fp32": "float32",
    "bf16": "bfloat16", "f16": "float16", "fp16": "float16",
    "f64": "float64",
    "i32": "int32", "i64": "int64", "u8": "uint8", "u16": "uint16",
    "u32": "uint32", "u64": "uint64",
    "fp8": "float8_e4m3fn", "e4m3": "float8_e4m3fn", "e4m3fn": "float8_e4m3fn",
    "fp4": "float4_e2m1fn", "e2m1": "float4_e2m1fn", "e2m1fn": "float4_e2m1fn",
    "e8m0": "float8_e8m0fnu", "e8m0fnu": "float8_e8m0fnu",
    "ue4m3": "float8_ue4m3",
    "bool": "bool",
}


def resolve_dtype(d: DType | str) -> DType:
    if isinstance(d, DType):
        return d
    key = _ALIASES.get(str(d).lower(), str(d).lower())
    if key in _BY_NAME:
        return _BY_NAME[key]
    raise ValueError(f"unknown ValueType dtype {d!r}")


@dataclass(frozen=True)
class ValueType:
    """Pure mathematical tensor/scalar value type (no storage/arena/runtime flags)."""

    dtype: DType
    shape: tuple[str | int, ...] = ()
    major: str | None = None
    vec: int = 0  # non-zero only for block-scale tensors (e.g. 32 for MX8/MXFP4, 16 for NVFP4)

    @classmethod
    def from_dtype_name(
        cls,
        dtype: DType | str,
        shape: tuple[str | int, ...] = (),
        *,
        major: str | None = None,
        vec: int = 0,
    ) -> "ValueType":
        return cls(dtype=resolve_dtype(dtype), shape=tuple(shape), major=major, vec=int(vec))

    @property
    def rank(self) -> int:
        return len(self.shape)

    @property
    def is_scalar(self) -> bool:
        return len(self.shape) == 0

    @property
    def is_scale(self) -> bool:
        return self.vec > 0

    @property
    def bit_width(self) -> int:
        return self.dtype.width

    def with_major(self, major: str | None) -> "ValueType":
        return ValueType(self.dtype, self.shape, major=major, vec=self.vec)

    def short(self) -> str:
        dims = ", ".join(str(d) for d in self.shape)
        base = f"{self.dtype.name}[{dims}]" if self.shape else self.dtype.name
        if self.major:
            base += f"@{self.major}"
        if self.vec:
            base += f"/vec{self.vec}"
        return base
