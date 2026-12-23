# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Element types and devices.

A `dtype` has torch's name and element size. On the host, types NumPy lacks (bfloat16, the FP8 and FP4 types)
are stored as raw unsigned integers of the same width: `Tensor.numpy()` returns those bits, never converted
values. `str(dtype)` is `sleek.<name>`; a dtype pickles as a reference to this module's global.
"""
import os
import sys

import numpy as np

__all__ = [
    "dtype", "device", "ALL_DTYPES", "by_name", "from_numpy_dtype", "from_dl", "parse_device",
    "CUDA", "CPU", "META", "f32_to_bf16_u16", "bf16_u16_to_f32",
]


class dtype:
    __slots__ = ("name", "itemsize", "is_floating_point", "is_signed", "np", "dl", "native")

    def __init__(self, name, itemsize, kind, np_dtype, dl, native=True, signed=True):
        self.name = name
        self.itemsize = itemsize
        self.is_floating_point = kind == "f"
        self.is_signed = signed
        self.np = np.dtype(np_dtype)   # the host storage type (raw bits when `native` is False)
        self.dl = dl                   # DLPack (code, bits, lanes)
        self.native = native           # NumPy holds the values themselves (not raw bits)

    def __repr__(self):
        return "sleek." + self.name

    def __reduce__(self):
        return self.name


bool = dtype("bool", 1, "b", np.bool_, (6, 8, 1), signed=False)  # noqa: A001 (torch's spelling)
uint8 = dtype("uint8", 1, "u", np.uint8, (1, 8, 1), signed=False)
uint16 = dtype("uint16", 2, "u", np.uint16, (1, 16, 1), signed=False)
uint32 = dtype("uint32", 4, "u", np.uint32, (1, 32, 1), signed=False)
uint64 = dtype("uint64", 8, "u", np.uint64, (1, 64, 1), signed=False)
int8 = dtype("int8", 1, "i", np.int8, (0, 8, 1))
int16 = dtype("int16", 2, "i", np.int16, (0, 16, 1))
int32 = dtype("int32", 4, "i", np.int32, (0, 32, 1))
int64 = dtype("int64", 8, "i", np.int64, (0, 64, 1))
float16 = dtype("float16", 2, "f", np.float16, (2, 16, 1))
bfloat16 = dtype("bfloat16", 2, "f", np.uint16, (4, 16, 1), native=False)
float32 = dtype("float32", 4, "f", np.float32, (2, 32, 1))
float64 = dtype("float64", 8, "f", np.float64, (2, 64, 1))
float8_e4m3fn = dtype("float8_e4m3fn", 1, "f", np.uint8, (10, 8, 1), native=False)
float8_e5m2 = dtype("float8_e5m2", 1, "f", np.uint8, (12, 8, 1), native=False)
float8_e8m0fnu = dtype("float8_e8m0fnu", 1, "f", np.uint8, (14, 8, 1), native=False)
float8_e4m3fnuz = dtype("float8_e4m3fnuz", 1, "f", np.uint8, (11, 8, 1), native=False)
float8_e5m2fnuz = dtype("float8_e5m2fnuz", 1, "f", np.uint8, (13, 8, 1), native=False)
# Two FP4 values per byte, as torch's float4_e2m1fn_x2 (DLPack: 2 lanes of 4 bits).
float4_e2m1fn_x2 = dtype("float4_e2m1fn_x2", 1, "f", np.uint8, (17, 4, 2), native=False)

ALL_DTYPES = (bool, uint8, uint16, uint32, uint64, int8, int16, int32, int64, float16, bfloat16, float32, float64,
              float8_e4m3fn, float8_e5m2, float8_e8m0fnu, float8_e4m3fnuz, float8_e5m2fnuz, float4_e2m1fn_x2)
_BY_NP = {d.np: d for d in ALL_DTYPES if d.native}
_BY_DL = {d.dl: d for d in ALL_DTYPES}
_BY_NAME: dict[str, dtype] = {
    **{d.name: d for d in ALL_DTYPES},
    "u8": uint8,
    "u16": uint16,
    "u32": uint32,
    "u64": uint64,
    "i8": int8,
    "i16": int16,
    "i32": int32,
    "i64": int64,
    "f16": float16,
    "fp16": float16,
    "half": float16,
    "bf16": bfloat16,
    "f32": float32,
    "fp32": float32,
    "float": float32,
    "f64": float64,
    "fp64": float64,
    "double": float64,
    "fp8_e4m3fn": float8_e4m3fn,
    "e4m3fn": float8_e4m3fn,
    "e4m3": float8_e4m3fn,
    "fp8_e5m2": float8_e5m2,
    "e5m2": float8_e5m2,
    "e8m0fnu": float8_e8m0fnu,
    "e8m0": float8_e8m0fnu,
    "e4m3fnuz": float8_e4m3fnuz,
    "e5m2fnuz": float8_e5m2fnuz,
    "fp4_e2m1fn_x2": float4_e2m1fn_x2,
    "e2m1fn_x2": float4_e2m1fn_x2,
}


def by_name(name: str | dtype) -> dtype:
    """Resolve a canonical or short dtype name (e.g. ``'bfloat16'``, ``'bf16'``, ``'f32'``) to a Sleek ``dtype``."""
    if isinstance(name, dtype):
        return name
    if not isinstance(name, str):
        raise ValueError(f"unknown sleek dtype name: {name!r}")
    key = name.strip().lower()
    if key.startswith("sleek."):
        key = key[6:]
    elif key.startswith("torch."):
        key = key[6:]
    d = _BY_NAME.get(key)
    if d is None:
        raise ValueError(f"unknown sleek dtype name: {name!r}")
    return d


def from_numpy_dtype(npd):
    d = _BY_NP.get(np.dtype(npd))
    if d is None:
        raise TypeError(f"no sleek dtype for NumPy dtype {np.dtype(npd)}")
    return d


def from_dl(dl):
    d = _BY_DL.get(tuple(dl))
    if d is None:
        raise TypeError(f"no sleek dtype for DLPack type (code, bits, lanes) = {tuple(dl)}")
    return d


def _primary_cuda_index() -> int:
    """Return this process's active CUDA device ordinal (default 0; set via ``SLEEK_CUDA_DEVICE``)."""
    native = sys.modules.get("sleek._native")
    if native is not None and hasattr(native, "primary_device_ordinal"):
        return int(native.primary_device_ordinal())
    raw = os.environ.get("SLEEK_CUDA_DEVICE", "").strip()
    if not raw:
        return 0
    try:
        v = int(raw)
        return v if v >= 0 else 0
    except ValueError:
        return 0


class device:
    """`device("cuda")`, `device("cuda:<N>")`, `device("cpu")`. One CUDA device per process (`SLEEK_CUDA_DEVICE`)."""
    __slots__ = ("type", "_index")

    def __new__(cls, spec="cuda", index=None):
        if isinstance(spec, device):
            return spec
        if isinstance(spec, int) and not isinstance(spec, type(True)):
            spec, index = "cuda", spec
        t, _, i = str(spec).partition(":")
        if i:
            index = int(i)
        if t == "cuda":
            cur = _primary_cuda_index()
            if index not in (None, cur):
                raise ValueError(f"sleek drives one CUDA device ({cur}), not {index}")
            return CUDA
        if t == "cpu":
            return CPU
        if t == "meta":
            return META
        raise ValueError(f"unknown device {spec!r}")

    @property
    def index(self):
        return _primary_cuda_index() if self.type == "cuda" else self._index

    def __repr__(self):
        idx = self.index
        return f"device(type='{self.type}'" + (f", index={idx})" if idx is not None else ")")

    def __str__(self):
        idx = self.index
        return self.type if idx is None else f"{self.type}:{idx}"

    def __eq__(self, other):
        if isinstance(other, str):
            try:
                other = device(other)
            except ValueError:
                return False
        return self is other

    def __hash__(self):
        return hash(self.type)


def _make(t, i):
    d = object.__new__(device)
    d.type, d._index = t, i
    return d


CUDA = _make("cuda", 0)
CPU = _make("cpu", None)
META = _make("meta", None)  # shapes, dtypes and strides only: no memory (layout checks before allocating)


def parse_device(spec):
    if spec is None:
        return CPU
    if spec is CUDA or spec is CPU or spec is META:
        return spec
    return device(spec)


def f32_to_bf16_u16(arr) -> np.ndarray:
    """Round a float32 (or float-convertible) array to IEEE-754 round-to-nearest-even BF16 ``uint16`` bits."""
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rb = ((u32 >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
    bf16 = ((u32 + rb) >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        bf16 = np.where(is_nan, ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), bf16)
    return bf16


def bf16_u16_to_f32(u16) -> np.ndarray:
    """Convert raw BF16 ``uint16`` bit patterns to ``float32``."""
    raw = np.ascontiguousarray(u16, dtype=np.uint16)
    return (raw.astype(np.uint32) << np.uint32(16)).view(np.float32)
