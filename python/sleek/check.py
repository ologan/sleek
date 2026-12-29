# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``sleek.check``: Torch-free numerical parity checker with BF16/FP8/FP4 bit conversions.

Reports rel-L2, max-ULP, max-abs, max-rel, bitwise diff counts, NaN/Inf/subnormal accounting,
and canonical edge-shape probes (``1, 17, 127, 128, 129, 255, 256, 257``).

Strictly zero ``torch`` imports (Layer 5). For PyTorch tensors, use ``sleek.torch._check``.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from . import _dtype as _dt
from ._tensor import Tensor

__all__ = [
    "EDGE_SHAPE_PROBES",
    "ParityReport",
    "ProbeCaseResult",
    "ULPTol",
    "bf16_to_f32",
    "check",
    "decode_to_f64",
    "f32_to_bf16",
    "f32_to_fp4_x2",
    "f32_to_fp8",
    "fp4_x2_to_f64",
    "fp8_to_f64",
    "max_ulp_diff",
    "raw_bits",
    "ulp",
]

EDGE_SHAPE_PROBES: tuple[int, ...] = (1, 17, 127, 128, 129, 255, 256, 257)


@dataclasses.dataclass(frozen=True)
class ULPTol:
    """Maximum allowed ULP distance tolerance for :func:`check`."""

    max_ulp: int

    def __post_init__(self) -> None:
        if isinstance(self.max_ulp, bool) or not isinstance(self.max_ulp, int) or self.max_ulp < 0:
            raise ValueError(f"ulp() expects a non-negative integer, got {self.max_ulp!r}")

    def __str__(self) -> str:
        return f"ulp({self.max_ulp})"


def ulp(max_ulp: int) -> ULPTol:
    """Construct a ULP-distance tolerance specification (e.g. ``tol=ulp(2)``)."""
    return ULPTol(max_ulp)


# --------------------------------------------------------------------------- Bit conversion helpers

_FP8_CACHE: dict[str, np.ndarray] = {}
_FP4_TABLE: np.ndarray | None = None


def _build_fp8_table(exp_bits: int, bias: int, kind: str) -> np.ndarray:
    man_bits = 7 - exp_bits
    b = np.arange(256, dtype=np.uint32)
    sign = np.where((b >> 7) != 0, -1.0, 1.0)
    exp = (b >> man_bits) & ((1 << exp_bits) - 1)
    man = (b & ((1 << man_bits) - 1)).astype(np.float64)
    val = np.where(
        exp == 0,
        man / (1 << man_bits) * (2.0 ** (1 - bias)),
        (1.0 + man / (1 << man_bits)) * (2.0 ** (exp.astype(np.int32) - bias)),
    )
    out = sign * val
    top = (1 << exp_bits) - 1
    if kind == "fn":
        out[(exp == top) & (man == (1 << man_bits) - 1)] = np.nan
    elif kind == "ieee":
        out[(exp == top) & (man == 0)] = sign[(exp == top) & (man == 0)] * np.inf
        out[(exp == top) & (man != 0)] = np.nan
    else:
        out[0x80] = np.nan
    return out


def _fp8_table(dtype_name: str) -> np.ndarray:
    cached = _FP8_CACHE.get(dtype_name)
    if cached is not None:
        return cached
    if dtype_name == "float8_e4m3fn":
        tbl = _build_fp8_table(4, 7, "fn")
    elif dtype_name == "float8_e5m2":
        tbl = _build_fp8_table(5, 15, "ieee")
    elif dtype_name == "float8_e4m3fnuz":
        tbl = _build_fp8_table(4, 8, "fnuz")
    elif dtype_name == "float8_e5m2fnuz":
        tbl = _build_fp8_table(5, 16, "fnuz")
    elif dtype_name == "float8_e8m0fnu":
        e = np.arange(256, dtype=np.float64)
        tbl = np.where(e == 255.0, np.nan, np.exp2(e - 127.0))
    else:
        raise ValueError(f"Unsupported FP8 dtype: {dtype_name!r}")
    _FP8_CACHE[dtype_name] = tbl
    return tbl


def _fp4_table() -> np.ndarray:
    global _FP4_TABLE
    if _FP4_TABLE is None:
        n = np.arange(16, dtype=np.uint32)
        sign = np.where((n >> 3) != 0, -1.0, 1.0)
        exp = (n >> 1) & 3
        man = (n & 1).astype(np.float64)
        val = np.where(exp == 0, man * 0.5, (1.0 + man * 0.5) * (2.0 ** (exp.astype(np.int32) - 1)))
        _FP4_TABLE = sign * val
    return _FP4_TABLE


def f32_to_bf16(arr: Any) -> np.ndarray:
    """Round float32 array to IEEE round-to-nearest-even BF16 ``uint16`` raw bits."""
    return _dt.f32_to_bf16_u16(arr)


def bf16_to_f32(u16: Any) -> np.ndarray:
    """Decode raw BF16 ``uint16`` bit patterns to ``float32``."""
    return _dt.bf16_u16_to_f32(u16)


def fp8_to_f64(u8: Any, dtype_name: str = "float8_e4m3fn") -> np.ndarray:
    """Decode raw FP8 ``uint8`` bit patterns to exact ``float64`` values."""
    name = _dt.by_name(dtype_name).name
    raw = np.ascontiguousarray(u8, dtype=np.uint8)
    return _fp8_table(name)[raw]


def f32_to_fp8(arr: Any, dtype_name: str = "float8_e4m3fn") -> np.ndarray:
    """Quantize float values to nearest-even representable FP8 ``uint8`` codes (saturating for fn/fnuz)."""
    name = _dt.by_name(dtype_name).name
    tbl = _fp8_table(name)
    x = np.asarray(arr, dtype=np.float64)
    shape = x.shape
    flat = x.reshape(-1)
    if flat.size == 0:
        return np.zeros(shape, dtype=np.uint8)
    if name == "float8_e8m0fnu":
        out = np.empty(flat.size, dtype=np.uint8)
        for i in range(flat.size):
            v = flat[i]
            if np.isnan(v):
                out[i] = 0xFF
            elif v <= 0.0:
                out[i] = 0
            else:
                e = int(np.clip(np.ceil(np.log2(v) + 127.0), 0, 254))
                out[i] = e
        return out.reshape(shape)

    # Precompute sorted finite positive magnitudes and matching byte codes (ties-to-even).
    pos_codes = np.arange(128, dtype=np.uint8)
    pos_vals = tbl[:128]
    fin_mask = np.isfinite(pos_vals)
    fin_codes = pos_codes[fin_mask]
    fin_vals = pos_vals[fin_mask]
    nan_code = np.uint8(0x7F if name in ("float8_e4m3fn", "float8_e5m2") else 0x80)

    out = np.empty(flat.size, dtype=np.uint8)
    is_nan = np.isnan(flat)
    is_neg = np.signbit(flat)
    abs_x = np.abs(flat)
    max_fin = float(fin_vals[-1])
    # Search nearest finite value on positive axis
    idx = np.searchsorted(fin_vals, abs_x, side="left")
    hi_i = np.minimum(idx, fin_vals.size - 1)
    lo_i = np.maximum(idx - 1, 0)
    d_lo = np.abs(abs_x - fin_vals[lo_i])
    d_hi = np.abs(fin_vals[hi_i] - abs_x)
    tie = d_lo == d_hi
    pick_hi = (d_hi < d_lo) | (tie & ((fin_codes[hi_i] & 1) == 0))
    chosen_i = np.where(pick_hi, hi_i, lo_i)
    codes = fin_codes[chosen_i]
    if name == "float8_e5m2":
        inf_mask = np.isinf(flat)
        codes = np.where(inf_mask, np.uint8(0x7C), codes)
    else:
        codes = np.where(abs_x > max_fin, fin_codes[-1], codes)
    signed = np.where(is_neg, codes | np.uint8(0x80), codes)
    if name.endswith("fnuz"):
        signed = np.where(signed == np.uint8(0x80), np.uint8(0), signed)
    signed = np.where(is_nan, nan_code, signed)
    out[:] = signed
    return out.reshape(shape)


def fp4_x2_to_f64(packed_u8: Any) -> np.ndarray:
    """Unpack packed NVFP4 ``float4_e2m1fn_x2`` bytes (low nibble first) to exact ``float64``."""
    tbl = _fp4_table()
    raw = np.ascontiguousarray(packed_u8, dtype=np.uint8)
    lo = tbl[raw & np.uint8(0x0F)]
    hi = tbl[(raw >> np.uint8(4)) & np.uint8(0x0F)]
    if raw.ndim == 0:
        return np.array([lo, hi], dtype=np.float64)
    return np.stack([lo, hi], axis=-1).reshape(raw.shape[:-1] + (raw.shape[-1] * 2,))


def f32_to_fp4_x2(arr: Any) -> np.ndarray:
    """Quantize even-length last-dim float array to packed NVFP4 ``float4_e2m1fn_x2`` bytes."""
    x = np.asarray(arr, dtype=np.float64)
    if x.ndim == 0 or (x.shape[-1] % 2) != 0:
        raise ValueError(f"f32_to_fp4_x2 expects last dimension to be even, got shape {x.shape}")
    tbl = _fp4_table()
    pos_vals = tbl[:8]  # [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    abs_x = np.abs(x)
    is_neg = np.signbit(x)
    idx = np.searchsorted(pos_vals, abs_x, side="left")
    hi_i = np.minimum(idx, 7)
    lo_i = np.maximum(idx - 1, 0)
    d_lo = np.abs(abs_x - pos_vals[lo_i])
    d_hi = np.abs(pos_vals[hi_i] - abs_x)
    tie = d_lo == d_hi
    pick_hi = (d_hi < d_lo) | (tie & ((hi_i & 1) == 0))
    nib = np.where(pick_hi, hi_i, lo_i).astype(np.uint8)
    nib = np.where(is_neg & (nib != 0), nib | np.uint8(0x08), nib)
    lo = nib[..., 0::2]
    hi = nib[..., 1::2]
    return (lo | (hi << np.uint8(4))).astype(np.uint8)


# --------------------------------------------------------------------------- Normalization & ULP math

@dataclasses.dataclass(frozen=True)
class _TypedArray:
    """Internal dtype-carrying wrapper used by adapters (e.g. ``sleek.torch._check``)."""

    array: Any
    dtype: str | None


def _extract_array_and_dtype(x: Any, explicit_dtype: str | _dt.dtype | None = None) -> tuple[np.ndarray, str]:
    """Extract a host NumPy array (raw bits for non-native dtypes) and canonical Sleek dtype name."""
    if isinstance(x, _TypedArray):
        eff_dt = explicit_dtype if explicit_dtype is not None else x.dtype
        return _extract_array_and_dtype(x.array, eff_dt)
    if isinstance(x, Tensor):
        dname = x.dtype.name
        if x.is_cuda:
            from . import cuda

            cuda.synchronize()
            arr = x.cpu().numpy()
        else:
            arr = x.numpy()
        if explicit_dtype is not None:
            dname = _dt.by_name(explicit_dtype).name
        return np.ascontiguousarray(arr), dname
    if isinstance(x, np.ndarray):
        arr = np.ascontiguousarray(x)
        if explicit_dtype is not None:
            edt = _dt.by_name(explicit_dtype)
            if arr.dtype.itemsize != edt.itemsize:
                raise ValueError(
                    f"sleek.check: array element width ({arr.dtype.itemsize} B for {arr.dtype}) "
                    f"does not match explicit dtype={edt.name!r} ({edt.itemsize} B)"
                )
            return arr, edt.name
        return arr, ("bool" if arr.dtype == np.bool_ else arr.dtype.name)
    # Duck-typed external array wrapper (never imports torch here!)
    if type(x).__module__.startswith("torch"):
        raise TypeError(
            "sleek.check is strictly torch-free; pass PyTorch tensors via sleek.torch._check.check_torch(...)"
        )
    arr = np.ascontiguousarray(np.asarray(x))
    if explicit_dtype is not None:
        edt = _dt.by_name(explicit_dtype)
        if arr.dtype.itemsize != edt.itemsize:
            raise ValueError(
                f"sleek.check: array element width ({arr.dtype.itemsize} B for {arr.dtype}) "
                f"does not match explicit dtype={edt.name!r} ({edt.itemsize} B)"
            )
        return arr, edt.name
    return arr, ("bool" if arr.dtype == np.bool_ else arr.dtype.name)


def raw_bits(x: Any, dtype: str | _dt.dtype | None = None) -> np.ndarray:
    """Return unsigned integer raw bit view matching element width."""
    arr, dname = _extract_array_and_dtype(x, dtype)
    if arr.dtype == np.bool_:
        return arr.view(np.uint8)
    if dname == "float4_e2m1fn_x2":
        return arr.view(np.uint8)
    return arr.view(f"u{arr.dtype.itemsize}")


def decode_to_f64(x: Any, dtype: str | _dt.dtype | None = None) -> np.ndarray:
    """Decode any Sleek tensor or NumPy array (incl. BF16/FP8/FP4 raw bits) to ``float64``."""
    arr, dname = _extract_array_and_dtype(x, dtype)
    if dname == "bfloat16":
        with np.errstate(invalid="ignore"):
            return bf16_to_f32(arr).astype(np.float64)
    if dname.startswith("float8_"):
        return fp8_to_f64(arr, dname)
    if dname == "float4_e2m1fn_x2":
        return fp4_x2_to_f64(arr)
    return arr.astype(np.float64)


def _signed_mag_to_ordered_int(u: np.ndarray, bits: int) -> np.ndarray:
    """Map IEEE sign-magnitude uint bits to monotone lexicographic int (with -0.0 == +0.0, spacing 1)."""
    sign_mask = np.uint64(1 << (bits - 1))
    all_mask = np.uint64((1 << bits) - 1) if bits < 64 else np.uint64(0xFFFFFFFFFFFFFFFF)
    u64 = u.astype(np.uint64)
    is_neg_zero = u64 == sign_mask
    is_neg_nz = ((u64 & sign_mask) != 0) & (~is_neg_zero)
    if bits == 64:
        with np.errstate(over="ignore"):
            neg_mapped = (~u64) + np.uint64(1)
        pos_mapped = u64 | sign_mask
        return np.where(is_neg_zero, sign_mask, np.where(is_neg_nz, neg_mapped, pos_mapped))
    neg_mapped = (all_mask - u64) + np.uint64(1)
    pos_mapped = u64 + sign_mask
    return np.where(is_neg_zero, sign_mask, np.where(is_neg_nz, neg_mapped, pos_mapped))


def _count_subnormals(bits_arr: np.ndarray, dtype_name: str) -> int:
    if dtype_name == "float32":
        u = bits_arr.astype(np.uint32)
        return int((((u & 0x7F800000) == 0) & ((u & 0x007FFFFF) != 0)).sum())
    if dtype_name == "float64":
        u = bits_arr.astype(np.uint64)
        return int((((u & np.uint64(0x7FF0000000000000)) == 0) & ((u & np.uint64(0x000FFFFFFFFFFFFF)) != 0)).sum())
    if dtype_name == "float16":
        u = bits_arr.astype(np.uint16)
        return int((((u & 0x7C00) == 0) & ((u & 0x03FF) != 0)).sum())
    if dtype_name == "bfloat16":
        u = bits_arr.astype(np.uint16)
        return int((((u & 0x7F80) == 0) & ((u & 0x007F) != 0)).sum())
    if dtype_name in ("float8_e4m3fn", "float8_e4m3fnuz"):
        u = bits_arr.astype(np.uint8)
        return int((((u & 0x78) == 0) & ((u & 0x07) != 0)).sum())
    if dtype_name in ("float8_e5m2", "float8_e5m2fnuz"):
        u = bits_arr.astype(np.uint8)
        return int((((u & 0x7C) == 0) & ((u & 0x03) != 0)).sum())
    if dtype_name == "float4_e2m1fn_x2":
        u = bits_arr.astype(np.uint8)
        lo = u & 0x0F
        hi = (u >> 4) & 0x0F
        return int((((lo & 0x06) == 0) & ((lo & 0x01) != 0)).sum() + (((hi & 0x06) == 0) & ((hi & 0x01) != 0)).sum())
    return 0


def max_ulp_diff(actual: Any, expected: Any, *, dtype: str | _dt.dtype | None = None) -> int:
    """Compute maximum finite ULP distance between ``actual`` and ``expected``."""
    a_arr, dname_a = _extract_array_and_dtype(actual, dtype)
    e_arr, dname_e = _extract_array_and_dtype(expected, dtype)
    dname = dname_a if dname_a == dname_e else "float64"
    a_f64 = decode_to_f64(a_arr, dname_a)
    e_f64 = decode_to_f64(e_arr, dname_e)
    fin = np.isfinite(a_f64) & np.isfinite(e_f64)
    if not np.any(fin):
        return 0
    if dname_a != dname_e:
        # Mixed dtypes: compare decoded float64 ULP distance so raw byte widths never alias.
        oa = _signed_mag_to_ordered_int(a_f64.view(np.uint64), 64)
        oe = _signed_mag_to_ordered_int(e_f64.view(np.uint64), 64)
    elif dname == "float32":
        oa = _signed_mag_to_ordered_int(a_arr.view(np.uint32), 32)
        oe = _signed_mag_to_ordered_int(e_arr.view(np.uint32), 32)
    elif dname == "float16" or dname == "bfloat16":
        oa = _signed_mag_to_ordered_int(a_arr.view(np.uint16), 16)
        oe = _signed_mag_to_ordered_int(e_arr.view(np.uint16), 16)
    elif dname == "float64":
        oa = _signed_mag_to_ordered_int(a_arr.view(np.uint64), 64)
        oe = _signed_mag_to_ordered_int(e_arr.view(np.uint64), 64)
    elif dname == "float8_e8m0fnu":
        oa = a_arr.view(np.uint8).astype(np.uint64)
        oe = e_arr.view(np.uint8).astype(np.uint64)
    elif dname.startswith("float8_"):
        oa = _signed_mag_to_ordered_int(a_arr.view(np.uint8), 8)
        oe = _signed_mag_to_ordered_int(e_arr.view(np.uint8), 8)
    elif dname == "float4_e2m1fn_x2":
        a_u8 = a_arr.view(np.uint8)
        e_u8 = e_arr.view(np.uint8)
        a_nib = np.stack([a_u8 & 0x0F, (a_u8 >> 4) & 0x0F], axis=-1).reshape(a_f64.shape)
        e_nib = np.stack([e_u8 & 0x0F, (e_u8 >> 4) & 0x0F], axis=-1).reshape(e_f64.shape)
        oa = _signed_mag_to_ordered_int(a_nib, 4)
        oe = _signed_mag_to_ordered_int(e_nib, 4)
    else:
        return int(np.max(np.abs(a_f64[fin] - e_f64[fin])))
    diff = np.where(oa >= oe, oa - oe, oe - oa)
    return int(np.max(diff[fin]))


_TOL_PRESETS: dict[str, tuple[float, float]] = {
    "fp64": (1e-12, 1e-12),
    "float64": (1e-12, 1e-12),
    "fp32": (1.3e-6, 1e-5),
    "float32": (1.3e-6, 1e-5),
    "fp16": (1e-3, 1e-5),
    "float16": (1e-3, 1e-5),
    "bf16": (1.6e-2, 1e-4),
    "bfloat16": (1.6e-2, 1e-4),
    "fp8": (0.125, 1e-2),
    "fp8_e4m3fn": (0.125, 1e-2),
    "float8_e4m3fn": (0.125, 1e-2),
    "fp8_e5m2": (0.25, 1e-2),
    "float8_e5m2": (0.25, 1e-2),
    "fp4": (0.25, 1e-2),
    "nvfp4": (0.25, 1e-2),
    "float4_e2m1fn_x2": (0.25, 1e-2),
}


@dataclasses.dataclass(frozen=True)
class ProbeCaseResult:
    """Result of one edge-shape probe inside :class:`ParityReport`."""

    shape_hint: int
    passed: bool
    rel_l2: float
    max_abs: float
    max_ulp: int
    bit_diff_count: int
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class ParityReport:
    """Comprehensive numerical parity report returned by :func:`sleek.check.check`."""

    passed: bool
    tol: str
    dtype: str
    shape: tuple[int, ...]
    numel: int
    rel_l2: float
    max_abs: float
    max_rel: float
    max_ulp: int
    bit_diff_count: int
    first_diff_index: tuple[int, ...] | None
    first_diff_actual: float | int | None
    first_diff_expected: float | int | None
    nan_actual: int
    nan_expected: int
    nan_mismatch: int
    inf_actual: int
    inf_expected: int
    inf_mismatch: int
    subnormal_actual: int
    subnormal_expected: int
    probe_results: tuple[ProbeCaseResult, ...] = ()
    error: str = ""

    def explain(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        lines = [
            f"ParityReport[{status}] tol={self.tol} dtype={self.dtype} shape={self.shape} numel={self.numel}",
            f"  rel_l2={self.rel_l2:.3e} | max_abs={self.max_abs:.3e} | max_rel={self.max_rel:.3e} | "
            f"max_ulp={self.max_ulp} | bit_diffs={self.bit_diff_count}/{self.numel}",
            f"  nan=(act={self.nan_actual}, ref={self.nan_expected}, mismatch={self.nan_mismatch}) | "
            f"inf=(act={self.inf_actual}, ref={self.inf_expected}, mismatch={self.inf_mismatch}) | "
            f"subnormal=(act={self.subnormal_actual}, ref={self.subnormal_expected})",
        ]
        if self.first_diff_index is not None:
            lines.append(
                f"  first_diff@{self.first_diff_index}: actual={self.first_diff_actual} "
                f"vs expected={self.first_diff_expected}"
            )
        if self.error:
            lines.append(f"  error: {self.error}")
        if self.probe_results:
            ok_n = sum(1 for p in self.probe_results if p.passed)
            lines.append(f"  edge_probes: {ok_n}/{len(self.probe_results)} passed")
            for p in self.probe_results:
                tag = "PASS" if p.passed else "FAIL"
                err_s = f" ({p.error})" if p.error else ""
                lines.append(
                    f"    - n={p.shape_hint:<4d} [{tag}] rel_l2={p.rel_l2:.2e} "
                    f"max_ulp={p.max_ulp} bit_diffs={p.bit_diff_count}{err_s}"
                )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "tol": self.tol,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "numel": self.numel,
            "rel_l2": self.rel_l2,
            "max_abs": self.max_abs,
            "max_rel": self.max_rel,
            "max_ulp": self.max_ulp,
            "bit_diff_count": self.bit_diff_count,
            "first_diff_index": list(self.first_diff_index) if self.first_diff_index is not None else None,
            "first_diff_actual": self.first_diff_actual,
            "first_diff_expected": self.first_diff_expected,
            "nan_actual": self.nan_actual,
            "nan_expected": self.nan_expected,
            "nan_mismatch": self.nan_mismatch,
            "inf_actual": self.inf_actual,
            "inf_expected": self.inf_expected,
            "inf_mismatch": self.inf_mismatch,
            "subnormal_actual": self.subnormal_actual,
            "subnormal_expected": self.subnormal_expected,
            "probe_results": [p.to_dict() for p in self.probe_results],
            "error": self.error,
        }

    def __str__(self) -> str:
        return self.explain()


def _compare_pair(
    actual: Any,
    expected: Any,
    *,
    tol: str | ULPTol | tuple[float, float],
    dtype: str | _dt.dtype | None = None,
    rtol: float | None = None,
    atol: float | None = None,
    equal_nan: bool = True,
) -> ParityReport:
    a_arr, da = _extract_array_and_dtype(actual, dtype)
    e_arr, de = _extract_array_and_dtype(expected, dtype)
    if a_arr.shape != e_arr.shape:
        return ParityReport(
            passed=False,
            tol=str(tol),
            dtype=da,
            shape=a_arr.shape,
            numel=int(a_arr.size),
            rel_l2=float("nan"),
            max_abs=float("nan"),
            max_rel=float("nan"),
            max_ulp=0,
            bit_diff_count=0,
            first_diff_index=None,
            first_diff_actual=None,
            first_diff_expected=None,
            nan_actual=0,
            nan_expected=0,
            nan_mismatch=0,
            inf_actual=0,
            inf_expected=0,
            inf_mismatch=0,
            subnormal_actual=0,
            subnormal_expected=0,
            error=f"shape mismatch: actual {a_arr.shape} vs expected {e_arr.shape}",
        )

    ab = raw_bits(a_arr, da)
    eb = raw_bits(e_arr, de)
    same_raw_shape = ab.dtype == eb.dtype and ab.shape == eb.shape
    bit_bad = (ab != eb) if same_raw_shape else np.ones(ab.shape, dtype=bool)
    bit_diff_count = int(bit_bad.sum())

    af = decode_to_f64(a_arr, da)
    ef = decode_to_f64(e_arr, de)

    nan_a = np.isnan(af)
    nan_e = np.isnan(ef)
    nan_mm = nan_a ^ nan_e
    inf_a = np.isinf(af)
    inf_e = np.isinf(ef)
    inf_mm = (inf_a ^ inf_e) | (inf_a & inf_e & (np.signbit(af) != np.signbit(ef)))

    sub_a = _count_subnormals(ab, da)
    sub_e = _count_subnormals(eb, de)

    fin = np.isfinite(af) & np.isfinite(ef)
    with np.errstate(all="ignore"):
        abs_diff = np.abs(af - ef)
        rel_diff = np.where(np.abs(ef) > 0.0, abs_diff / np.abs(ef), abs_diff)
        max_abs = float(np.max(abs_diff[fin])) if np.any(fin) else 0.0
        max_rel = float(np.max(rel_diff[fin])) if np.any(fin) else 0.0
        denom = float(np.linalg.norm(ef[fin])) if np.any(fin) else 0.0
        num = float(np.linalg.norm(abs_diff[fin])) if np.any(fin) else 0.0
        rel_l2 = (num / denom) if denom > 0.0 else num
    m_ulp = max_ulp_diff(a_arr, e_arr, dtype=dtype if dtype is not None else (da if da == de else None))

    # Determine pass/fail against tolerance
    tol_str = str(tol)
    if isinstance(tol, str) and tol.strip().lower() == "exact":
        passed = (da == de) and (bit_diff_count == 0)
        fail_mask = bit_bad if same_raw_shape else np.ones(a_arr.shape, dtype=bool)
        tol_str = "exact"
    elif isinstance(tol, ULPTol):
        passed = (not np.any(nan_mm if equal_nan else (nan_a | nan_e))) and (not np.any(inf_mm)) and (m_ulp <= tol.max_ulp)
        fail_mask = nan_mm | inf_mm | (abs_diff > 0.0)
        tol_str = str(tol)
    else:
        if isinstance(tol, tuple) and len(tol) == 2:
            eff_rtol, eff_atol = float(tol[0]), float(tol[1])
            tol_str = f"rtol={eff_rtol:g},atol={eff_atol:g}"
        elif isinstance(tol, str):
            key = tol.strip().lower()
            if key not in _TOL_PRESETS:
                raise ValueError(
                    f"Unknown tolerance {tol!r}; use 'exact', ulp(N), (rtol, atol), "
                    f"or one of {sorted(_TOL_PRESETS)}"
                )
            eff_rtol, eff_atol = _TOL_PRESETS[key]
            tol_str = key
        else:
            raise TypeError(f"Unsupported tolerance spec: {tol!r}")
        if rtol is not None:
            eff_rtol = float(rtol)
        if atol is not None:
            eff_atol = float(atol)
        with np.errstate(invalid="ignore"):
            ok = abs_diff <= eff_atol + eff_rtol * np.abs(ef)
            ok |= af == ef
            if equal_nan:
                ok |= nan_a & nan_e
        passed = bool(np.all(ok))
        fail_mask = ~ok

    first_idx: tuple[int, ...] | None = None
    first_act: float | int | None = None
    first_exp: float | int | None = None
    if not passed and np.any(fail_mask):
        idx_arr = np.argwhere(fail_mask)[0]
        first_idx = tuple(int(i) for i in idx_arr)
        if tol_str == "exact" and same_raw_shape:
            first_act = int(ab[first_idx]) if ab.ndim else int(ab)
            first_exp = int(eb[first_idx]) if eb.ndim else int(eb)
        elif fail_mask.shape == af.shape:
            first_act = float(af[first_idx]) if af.ndim else float(af)
            first_exp = float(ef[first_idx]) if ef.ndim else float(ef)
    elif bit_diff_count > 0 and np.any(bit_bad):
        idx_arr = np.argwhere(bit_bad)[0]
        first_idx = tuple(int(i) for i in idx_arr)
        first_act = int(ab[first_idx]) if ab.ndim else int(ab)
        first_exp = int(eb[first_idx]) if eb.ndim else int(eb)

    return ParityReport(
        passed=bool(passed),
        tol=tol_str,
        dtype=da,
        shape=a_arr.shape,
        numel=int(a_arr.size),
        rel_l2=float(rel_l2),
        max_abs=float(max_abs),
        max_rel=float(max_rel),
        max_ulp=int(m_ulp),
        bit_diff_count=bit_diff_count,
        first_diff_index=first_idx,
        first_diff_actual=first_act,
        first_diff_expected=first_exp,
        nan_actual=int(nan_a.sum()),
        nan_expected=int(nan_e.sum()),
        nan_mismatch=int(nan_mm.sum()),
        inf_actual=int(inf_a.sum()),
        inf_expected=int(inf_e.sum()),
        inf_mismatch=int(inf_mm.sum()),
        subnormal_actual=sub_a,
        subnormal_expected=sub_e,
    )


def _call_with_inputs(fn: Callable[..., Any], inp: Any) -> Any:
    if isinstance(inp, dict):
        return fn(**inp)
    if isinstance(inp, tuple):
        return fn(*inp)
    return fn(inp)


def check(
    fn_or_kernel: Any,
    reference: Any,
    inputs: Any = None,
    *,
    tol: str | ULPTol | tuple[float, float] = "bf16",
    probes: int = 8,
    input_factory: Callable[[int], Any] | None = None,
    dtype: str | _dt.dtype | None = None,
    rtol: float | None = None,
    atol: float | None = None,
    equal_nan: bool = True,
    raise_on_fail: bool = False,
) -> ParityReport:
    """Compare ``fn_or_kernel`` against ``reference`` with bitwise/ULP/rel-L2/NaN checks.

    - If neither ``fn_or_kernel`` nor ``reference`` is callable, compares them directly as arrays/tensors.
    - If callable, supply ``inputs`` (array, tuple of args, dict of kwargs, or a ``factory(n)``
      called over ``EDGE_SHAPE_PROBES[:probes]``) and/or ``input_factory=factory``.
    """
    if not callable(fn_or_kernel) and not callable(reference):
        rep = _compare_pair(
            fn_or_kernel, reference, tol=tol, dtype=dtype, rtol=rtol, atol=atol, equal_nan=equal_nan
        )
        if raise_on_fail and not rep.passed:
            raise AssertionError(rep.explain())
        return rep

    if not callable(fn_or_kernel) or not callable(reference):
        raise TypeError("sleek.check expects both fn_or_kernel and reference to be callable, or both arrays/tensors")

    n_probes = max(0, int(probes))
    factory = input_factory if input_factory is not None else (inputs if callable(inputs) else None)
    direct_inputs = None if callable(inputs) else inputs

    if direct_inputs is None and factory is None:
        raise ValueError(
            "sleek.check: supply inputs=... (args tuple / kwargs dict / array) or input_factory=fn(shape_n) "
            "when comparing callables."
        )
    if direct_inputs is None and n_probes == 0:
        raise ValueError(
            "sleek.check: probes=0 leaves no test cases when only input_factory/callable inputs are supplied."
        )

    probe_results: list[ProbeCaseResult] = []
    primary: ParityReport | None = None

    if direct_inputs is not None:
        got = _call_with_inputs(fn_or_kernel, direct_inputs)
        want = _call_with_inputs(reference, direct_inputs)
        primary = _compare_pair(got, want, tol=tol, dtype=dtype, rtol=rtol, atol=atol, equal_nan=equal_nan)

    if factory is not None and n_probes > 0:
        shapes: Sequence[int] = EDGE_SHAPE_PROBES[:n_probes]
        if n_probes > len(EDGE_SHAPE_PROBES):
            extra = [EDGE_SHAPE_PROBES[-1] + 64 * (i + 1) for i in range(n_probes - len(EDGE_SHAPE_PROBES))]
            shapes = (*EDGE_SHAPE_PROBES, *extra)
        for sz in shapes:
            try:
                p_inp = factory(int(sz))
                got_p = _call_with_inputs(fn_or_kernel, p_inp)
                want_p = _call_with_inputs(reference, p_inp)
                rep_p = _compare_pair(got_p, want_p, tol=tol, dtype=dtype, rtol=rtol, atol=atol, equal_nan=equal_nan)
                probe_results.append(
                    ProbeCaseResult(
                        shape_hint=int(sz),
                        passed=rep_p.passed,
                        rel_l2=rep_p.rel_l2,
                        max_abs=rep_p.max_abs,
                        max_ulp=rep_p.max_ulp,
                        bit_diff_count=rep_p.bit_diff_count,
                        error=rep_p.error,
                    )
                )
                if primary is None or (primary.passed and not rep_p.passed):
                    primary = rep_p
            except Exception as exc:
                probe_results.append(
                    ProbeCaseResult(
                        shape_hint=int(sz),
                        passed=False,
                        rel_l2=float("nan"),
                        max_abs=float("nan"),
                        max_ulp=0,
                        bit_diff_count=0,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )

    if primary is None:
        first_err = next((p.error for p in probe_results if p.error), "all edge-shape probes failed")
        final = ParityReport(
            passed=False,
            tol=str(tol),
            dtype=str(dtype) if dtype is not None else "unknown",
            shape=(),
            numel=0,
            rel_l2=float("nan"),
            max_abs=float("nan"),
            max_rel=float("nan"),
            max_ulp=0,
            bit_diff_count=0,
            first_diff_index=None,
            first_diff_actual=None,
            first_diff_expected=None,
            nan_actual=0,
            nan_expected=0,
            nan_mismatch=0,
            inf_actual=0,
            inf_expected=0,
            inf_mismatch=0,
            subnormal_actual=0,
            subnormal_expected=0,
            probe_results=tuple(probe_results),
            error=first_err,
        )
    else:
        all_passed = primary.passed and all(p.passed for p in probe_results)
        final = dataclasses.replace(primary, passed=all_passed, probe_results=tuple(probe_results))
    if raise_on_fail and not final.passed:
        raise AssertionError(final.explain())
    return final
