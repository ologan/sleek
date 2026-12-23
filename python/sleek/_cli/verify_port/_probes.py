# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Deterministic adversarial probe generator and NaN-safe byte-exact / ULP output comparison."""
from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..._dtype import bf16_u16_to_f32, by_name as _dtype_by_name, f32_to_bf16_u16

_SUPPORTED_PROBE_DTYPES = ("float32", "bfloat16", "float16", "int32")


@dataclass(frozen=True)
class InputSpec:
    """Declared shape, canonical dtype, and non-finite policy for one verification input."""

    name: str
    shape: tuple[int, ...]
    dtype: str = "float32"
    include_nonfinite: bool = False


def _canonical_dtype_name(dt: Any) -> str:
    if isinstance(dt, np.dtype):
        return _dtype_by_name(dt.name).name
    if isinstance(dt, type) and issubclass(dt, np.generic):
        return _dtype_by_name(np.dtype(dt).name).name
    return _dtype_by_name(dt).name


def _normalize_input_specs(
    specs: Sequence[InputSpec | Mapping[str, Any] | tuple[Any, ...]] | Mapping[str, Any],
) -> list[InputSpec]:
    out: list[InputSpec] = []
    if isinstance(specs, Mapping):
        for name, val in specs.items():
            if isinstance(val, InputSpec):
                out.append(val)
            elif isinstance(val, Mapping):
                out.append(
                    InputSpec(
                        name=str(name),
                        shape=tuple(int(d) for d in val["shape"]),
                        dtype=_canonical_dtype_name(val.get("dtype", "float32")),
                        include_nonfinite=bool(val.get("include_nonfinite", val.get("nonfinite", False))),
                    )
                )
            elif isinstance(val, tuple) and len(val) >= 2:
                out.append(
                    InputSpec(
                        name=str(name),
                        shape=tuple(int(d) for d in val[0]),
                        dtype=_canonical_dtype_name(val[1]),
                        include_nonfinite=bool(val[2]) if len(val) > 2 else False,
                    )
                )
            else:
                raise TypeError(f"unsupported input spec for {name!r}: {val!r}")
    else:
        for idx, item in enumerate(specs):
            if isinstance(item, InputSpec):
                out.append(
                    InputSpec(
                        name=item.name,
                        shape=tuple(int(d) for d in item.shape),
                        dtype=_canonical_dtype_name(item.dtype),
                        include_nonfinite=bool(item.include_nonfinite),
                    )
                )
            elif isinstance(item, Mapping):
                out.append(
                    InputSpec(
                        name=str(item.get("name", f"in{idx}")),
                        shape=tuple(int(d) for d in item["shape"]),
                        dtype=_canonical_dtype_name(item.get("dtype", "float32")),
                        include_nonfinite=bool(item.get("include_nonfinite", item.get("nonfinite", False))),
                    )
                )
            elif isinstance(item, tuple):
                if len(item) == 2 and isinstance(item[0], (tuple, list)):
                    out.append(
                        InputSpec(
                            name=f"in{idx}",
                            shape=tuple(int(d) for d in item[0]),
                            dtype=_canonical_dtype_name(item[1]),
                        )
                    )
                elif len(item) >= 3 and isinstance(item[0], str):
                    out.append(
                        InputSpec(
                            name=item[0],
                            shape=tuple(int(d) for d in item[1]),
                            dtype=_canonical_dtype_name(item[2]),
                            include_nonfinite=bool(item[3]) if len(item) > 3 else False,
                        )
                    )
                else:
                    raise TypeError(f"unsupported tuple input spec at index {idx}: {item!r}")
            else:
                raise TypeError(f"unsupported input spec at index {idx}: {item!r}")
    if not out:
        raise ValueError("input_specs must not be empty")
    seen_names: set[str] = set()
    for sp in out:
        if not sp.name or not sp.name.strip():
            raise ValueError("input spec name must not be empty")
        if sp.name in seen_names:
            raise ValueError(f"duplicate input spec name: {sp.name!r}")
        seen_names.add(sp.name)
    return out


def _repeat_pattern(pattern: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    numel = int(math.prod(shape))
    if numel == 0:
        return np.empty(shape, dtype=pattern.dtype)
    reps = (numel + pattern.size - 1) // pattern.size
    return np.tile(pattern, reps)[:numel].reshape(shape).copy()


def _make_probe_array(spec: InputSpec, probe_name: str, rng: np.random.Generator) -> np.ndarray:
    dt = spec.dtype
    if dt not in _SUPPORTED_PROBE_DTYPES:
        raise ValueError(
            f"unsupported probe dtype {dt!r} for {spec.name!r} "
            f"(expected one of {_SUPPORTED_PROBE_DTYPES})"
        )
    shape = spec.shape

    if probe_name == "normal":
        if dt == "int32":
            return rng.integers(-1024, 1025, size=shape, dtype=np.int32)
        raw = rng.standard_normal(size=shape).astype(np.float32)
        if dt == "float32":
            return raw
        if dt == "float16":
            return np.clip(raw, -60000.0, 60000.0).astype(np.float16)
        return f32_to_bf16_u16(raw)

    if probe_name == "signed_zeros":
        if dt == "float32":
            pat = np.array([0.0, -0.0, 1.0, -1.0, -0.0, 0.0, 0.5, -0.5], dtype=np.float32)
            return _repeat_pattern(pat, shape)
        if dt == "float16":
            pat = np.array([0.0, -0.0, 1.0, -1.0, -0.0, 0.0, 0.5, -0.5], dtype=np.float16)
            return _repeat_pattern(pat, shape)
        if dt == "bfloat16":
            # +0.0, -0.0, +1.0, -1.0, -0.0, +0.0, +0.5, -0.5 in raw IEEE BF16 bits
            pat = np.array([0x0000, 0x8000, 0x3F80, 0xBF80, 0x8000, 0x0000, 0x3F00, 0xBF00], dtype=np.uint16)
            return _repeat_pattern(pat, shape)
        pat_i32 = np.array([0, -1, 1, -2147483648, 2147483647, 0, -2, 2], dtype=np.int32)
        return _repeat_pattern(pat_i32, shape)

    if probe_name == "subnormal_tiny":
        if dt == "float32":
            sub_pos = np.uint32(0x00000047).view(np.float32)  # ~1e-43 (true FP32 subnormal)
            sub_neg = np.uint32(0x80000047).view(np.float32)
            sub_max = np.uint32(0x007FFFFF).view(np.float32)  # largest FP32 subnormal
            pat = np.array(
                [1e-37, -1e-37, 1e-20, -1e-20, float(sub_pos), float(sub_neg), float(sub_max), -float(sub_max)],
                dtype=np.float32,
            )
            return _repeat_pattern(pat, shape)
        if dt == "bfloat16":
            base = f32_to_bf16_u16(np.array([1e-37, -1e-37, 1e-20, -1e-20], dtype=np.float32))
            subs = np.array([0x0001, 0x8001, 0x007F, 0x807F], dtype=np.uint16)
            return _repeat_pattern(np.concatenate([base, subs]), shape)
        if dt == "float16":
            subs = np.array([0x0001, 0x8001, 0x03FF, 0x83FF], dtype=np.uint16).view(np.float16)
            tiny = np.array([1e-4, -1e-4, 1e-6, -1e-6, 6e-8, -6e-8], dtype=np.float16)
            return _repeat_pattern(np.concatenate([subs, tiny]), shape)
        pat_i32 = np.array([0, 1, -1, 2, -2, 7, -7, 15], dtype=np.int32)
        return _repeat_pattern(pat_i32, shape)

    if probe_name == "wide_dynamic_range":
        if dt == "int32":
            vals = rng.integers(-1_000_000_000, 1_000_000_001, size=shape, dtype=np.int32)
            anchors = np.array([1, -1, 1000, -1000, 1_000_000, -1_000_000], dtype=np.int32)
            flat = vals.reshape(-1)
            k = min(flat.size, anchors.size)
            if k > 0:
                flat[:k] = anchors[:k]
            return vals
        exps = rng.uniform(-4.0, 3.0, size=shape)
        signs = rng.choice(np.array([-1.0, 1.0]), size=shape)
        vals_f32 = (np.power(10.0, exps) * signs).astype(np.float32)
        anchors_f32 = np.array([1e-4, -1e-4, 1e3, -1e3], dtype=np.float32)
        flat_f32 = vals_f32.reshape(-1)
        k = min(flat_f32.size, anchors_f32.size)
        if k > 0:
            flat_f32[:k] = anchors_f32[:k]
        if dt == "float32":
            return vals_f32
        if dt == "float16":
            return vals_f32.astype(np.float16)
        return f32_to_bf16_u16(vals_f32)

    if probe_name == "nonfinite":
        if dt == "float32":
            nan_pos = np.uint32(0x7FC00000).view(np.float32)
            nan_neg = np.uint32(0xFFC00000).view(np.float32)
            pat = np.array(
                [nan_pos, np.float32(np.inf), np.float32(-np.inf), nan_neg, 0.0, -0.0, 1.0, -1.0],
                dtype=np.float32,
            )
            return _repeat_pattern(pat, shape)
        if dt == "float16":
            pat = np.array(
                [np.float16(np.nan), np.float16(np.inf), np.float16(-np.inf), 0.0, -0.0, 1.0, -1.0],
                dtype=np.float16,
            )
            return _repeat_pattern(pat, shape)
        if dt == "bfloat16":
            # +qNaN, +inf, -inf, -qNaN, +0.0, -0.0, +1.0, -1.0
            pat = np.array([0x7FC0, 0x7F80, 0xFF80, 0xFFC0, 0x0000, 0x8000, 0x3F80, 0xBF80], dtype=np.uint16)
            return _repeat_pattern(pat, shape)
        pat_i32 = np.array([-2147483648, 2147483647, 0, 1, -1], dtype=np.int32)
        return _repeat_pattern(pat_i32, shape)

    raise ValueError(f"unknown probe name: {probe_name!r}")


def _sha256_named_arrays(arrays: Mapping[str, np.ndarray], dtypes: Mapping[str, str]) -> str:
    h = hashlib.sha256()
    for name in sorted(arrays):
        arr = np.ascontiguousarray(arrays[name])
        h.update(str(name).encode("utf-8"))
        h.update(b"\x00")
        h.update(str(dtypes.get(name, arr.dtype)).encode("utf-8"))
        h.update(b"\x00")
        h.update(str(arr.shape).encode("utf-8"))
        h.update(b"\x00")
        h.update(arr.tobytes())
    return h.hexdigest()


def build_adversarial_probes(
    specs: Sequence[InputSpec | Mapping[str, Any] | tuple[Any, ...]] | Mapping[str, Any],
    seed: int = 0,
    *,
    probe_suite: str = "adversarial",
    include_nonfinite: bool = False,
) -> list[dict[str, Any]]:
    """Build deterministic adversarial input probes across ``float32``, ``bfloat16``, ``float16``, and ``int32``.

    Each returned probe dict contains ``name``, ``seed``, ``inputs`` (mapping input name to NumPy
    array, using ``uint16`` IEEE bits for ``bfloat16``), ``dtypes``, ``shapes``, and ``input_digest``.
    """
    norm_specs = _normalize_input_specs(specs)
    suite = str(probe_suite or "adversarial").strip().lower()
    if suite in ("standard", "smoke"):
        probe_names = ["normal"]
    elif suite == "adversarial":
        probe_names = ["normal", "signed_zeros", "subnormal_tiny", "wide_dynamic_range"]
    elif suite == "full":
        probe_names = ["normal", "signed_zeros", "subnormal_tiny", "wide_dynamic_range", "nonfinite"]
    else:
        raise ValueError(f"unknown probe_suite {probe_suite!r} (expected 'adversarial', 'standard', or 'full')")

    want_nf = bool(include_nonfinite) or any(s.include_nonfinite for s in norm_specs)
    if want_nf and "nonfinite" not in probe_names:
        probe_names.append("nonfinite")

    probes: list[dict[str, Any]] = []
    for p_idx, pname in enumerate(probe_names):
        inputs: dict[str, np.ndarray] = {}
        dtypes: dict[str, str] = {}
        shapes: dict[str, list[int]] = {}
        for s_idx, sp in enumerate(norm_specs):
            sub_seed = (int(seed) * 1000003 + p_idx * 9176 + s_idx * 131) & 0xFFFFFFFFFFFFFFFF
            rng = np.random.default_rng(sub_seed)
            eff_pname = pname if (pname != "nonfinite" or include_nonfinite or sp.include_nonfinite or suite == "full") else "normal"
            inputs[sp.name] = _make_probe_array(sp, eff_pname, rng)
            dtypes[sp.name] = sp.dtype
            shapes[sp.name] = list(sp.shape)
        probes.append({
            "name": pname,
            "seed": int(seed),
            "inputs": inputs,
            "dtypes": dtypes,
            "shapes": shapes,
            "input_digest": _sha256_named_arrays(inputs, dtypes),
        })
    return probes


def _validate_tolerances(
    atol: float,
    rtol: float,
    max_ulp: int | None,
) -> tuple[float, float, int | None]:
    if isinstance(atol, bool) or isinstance(rtol, bool):
        raise ValueError("atol and rtol must be non-negative real numbers, not bool")
    atol_f = float(atol)
    rtol_f = float(rtol)
    if math.isnan(atol_f) or atol_f < 0.0:
        raise ValueError(f"atol must be a non-negative non-NaN float, got {atol!r}")
    if math.isnan(rtol_f) or rtol_f < 0.0:
        raise ValueError(f"rtol must be a non-negative non-NaN float, got {rtol!r}")
    if max_ulp is not None:
        if isinstance(max_ulp, bool) or not isinstance(max_ulp, int) or max_ulp < 0:
            raise ValueError(f"max_ulp must be a non-negative int or None, got {max_ulp!r}")
    return atol_f, rtol_f, max_ulp


def _extract_host_array_and_dtype(val: Any, hint_dtype: str | None = None) -> tuple[np.ndarray, str]:
    """Convert a NumPy array or ``sleek.Tensor`` to contiguous host ``np.ndarray`` plus canonical dtype name."""
    if hasattr(val, "is_cuda") and hasattr(val, "numpy") and hasattr(val, "dtype"):
        dt_name = str(getattr(val.dtype, "name", val.dtype))
        arr = val.to("cpu").numpy() if val.is_cuda else val.numpy()
        return np.ascontiguousarray(arr), _canonical_dtype_name(dt_name)
    arr = np.ascontiguousarray(np.asarray(val))
    if hint_dtype is not None:
        canon_hint = _canonical_dtype_name(hint_dtype)
        expected_itemsize = _dtype_by_name(canon_hint).itemsize
        if arr.dtype.itemsize != expected_itemsize:
            raise ValueError(
                f"dtype hint {canon_hint!r} expects itemsize={expected_itemsize}, "
                f"got array dtype {arr.dtype} (itemsize={arr.dtype.itemsize})"
            )
        return arr, canon_hint
    return arr, _canonical_dtype_name(arr.dtype)


def _float_bits_to_ordered_int(u: np.ndarray, bits: int) -> np.ndarray:
    """Map IEEE unsigned bit patterns to a monotonic integer ordering (where +0.0 == -0.0)."""
    sign_mask = 1 << (bits - 1)
    if bits == 64:
        u64 = u.astype(np.uint64, copy=False)
        bias = np.uint64(sign_mask)
        neg = (u64 & bias) != 0
        mag = u64 & np.uint64(0x7FFFFFFFFFFFFFFF)
        # mag <= 0x7FFFFFFFFFFFFFFF < bias, so neither (bias - mag) nor (bias + mag) ever wraps.
        return np.where(neg, bias - mag, bias + mag)
    i64 = u.astype(np.int64)
    return np.where((i64 & sign_mask) != 0, sign_mask - i64, i64)


def _ulp_distances(ref_arr: np.ndarray, port_arr: np.ndarray, dtype_name: str) -> np.ndarray:
    """Element-wise ULP distance array (uint64) for floating-point or exact abs diff for integer dtypes."""
    if dtype_name == "bfloat16":
        ru = ref_arr.view(np.uint16)
        pu = port_arr.view(np.uint16)
        ro = _float_bits_to_ordered_int(ru, 16)
        po = _float_bits_to_ordered_int(pu, 16)
        return np.abs(po - ro).astype(np.uint64)
    if dtype_name == "float16":
        ru = ref_arr.view(np.uint16)
        pu = port_arr.view(np.uint16)
        ro = _float_bits_to_ordered_int(ru, 16)
        po = _float_bits_to_ordered_int(pu, 16)
        return np.abs(po - ro).astype(np.uint64)
    if dtype_name == "float32":
        ru = ref_arr.view(np.uint32)
        pu = port_arr.view(np.uint32)
        ro = _float_bits_to_ordered_int(ru, 32)
        po = _float_bits_to_ordered_int(pu, 32)
        return np.abs(po - ro).astype(np.uint64)
    if dtype_name == "float64":
        ru = ref_arr.view(np.uint64)
        pu = port_arr.view(np.uint64)
        ro = _float_bits_to_ordered_int(ru, 64)
        po = _float_bits_to_ordered_int(pu, 64)
        return (np.maximum(po, ro) - np.minimum(po, ro)).astype(np.uint64)
    if dtype_name == "uint64":
        ru = ref_arr.view(np.uint64)
        pu = port_arr.view(np.uint64)
        return (np.maximum(pu, ru) - np.minimum(pu, ru)).astype(np.uint64)
    if dtype_name == "int64":
        bias = np.uint64(1 << 63)
        ru = ref_arr.view(np.uint64) ^ bias
        pu = port_arr.view(np.uint64) ^ bias
        return (np.maximum(pu, ru) - np.minimum(pu, ru)).astype(np.uint64)
    # Smaller integer / bool dtypes fit safely in int64 without overflow
    ri = ref_arr.astype(np.int64)
    pi = port_arr.astype(np.int64)
    return np.abs(pi - ri).astype(np.uint64)


def _to_f64_values(arr: np.ndarray, dtype_name: str) -> np.ndarray:
    if dtype_name == "bfloat16":
        return bf16_u16_to_f32(arr.view(np.uint16)).astype(np.float64)
    return arr.astype(np.float64)


def _raw_element_view(arr: np.ndarray) -> np.ndarray:
    uv = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}.get(arr.dtype.itemsize)
    if uv is not None:
        return arr.view(uv)
    return arr


@dataclass
class OutputDiff:
    """Element-wise and byte-exact comparison between one reference and ported output tensor."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    ref_digest: str
    port_digest: str
    bytes_equal: bool
    diff_bytes: int
    max_abs: float
    max_rel: float
    max_ulp: int
    mismatch_count: int
    nan_mismatch_count: int
    inf_mismatch_count: int
    matched_nonfinite: int
    worst_coord: tuple[int, ...] | None
    worst_ref: float | int | None
    worst_port: float | int | None
    passed: bool
    classification: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "ref_digest": self.ref_digest,
            "port_digest": self.port_digest,
            "bytes_equal": self.bytes_equal,
            "diff_bytes": self.diff_bytes,
            "max_abs": self.max_abs,
            "max_rel": self.max_rel,
            "max_ulp": self.max_ulp,
            "mismatch_count": self.mismatch_count,
            "nan_mismatch_count": self.nan_mismatch_count,
            "inf_mismatch_count": self.inf_mismatch_count,
            "matched_nonfinite": self.matched_nonfinite,
            "worst_coord": list(self.worst_coord) if self.worst_coord is not None else None,
            "worst_ref": self.worst_ref,
            "worst_port": self.worst_port,
            "passed": self.passed,
            "classification": self.classification,
        }


def _shape_or_dtype_mismatch_diff(
    *,
    name: str,
    ref_arr: np.ndarray,
    ref_dt: str,
    port_arr: np.ndarray,
) -> OutputDiff:
    ref_bytes = ref_arr.tobytes()
    port_bytes = port_arr.tobytes()
    ref_digest = hashlib.sha256(ref_bytes).hexdigest()
    port_digest = hashlib.sha256(port_bytes).hexdigest()
    common = min(len(ref_bytes), len(port_bytes))
    diff_b = abs(len(ref_bytes) - len(port_bytes))
    if common > 0:
        diff_b += int(
            np.count_nonzero(
                np.frombuffer(ref_bytes[:common], dtype=np.uint8)
                != np.frombuffer(port_bytes[:common], dtype=np.uint8)
            )
        )
    return OutputDiff(
        name=name,
        shape=ref_arr.shape,
        dtype=ref_dt,
        ref_digest=ref_digest,
        port_digest=port_digest,
        bytes_equal=False,
        diff_bytes=diff_b,
        max_abs=float("inf"),
        max_rel=float("inf"),
        max_ulp=(1 << 63) - 1,
        mismatch_count=max(ref_arr.size, port_arr.size, 1),
        nan_mismatch_count=0,
        inf_mismatch_count=0,
        matched_nonfinite=0,
        worst_coord=(0,) * max(ref_arr.ndim, 1) if ref_arr.size else None,
        worst_ref=None,
        worst_port=None,
        passed=False,
        classification="mismatch",
    )


def compare_outputs(
    ref_val: Any,
    port_val: Any,
    *,
    name: str = "out",
    dtype: str | None = None,
    atol: float = 0.0,
    rtol: float = 0.0,
    max_ulp: int | None = None,
) -> OutputDiff:
    """Compare a single reference output and ported output with NaN-safe byte-exact + numeric bounds."""
    atol, rtol, max_ulp = _validate_tolerances(atol, rtol, max_ulp)
    ref_arr, ref_dt = _extract_host_array_and_dtype(ref_val, hint_dtype=dtype)
    port_arr, port_dt = _extract_host_array_and_dtype(port_val, hint_dtype=dtype)

    if ref_arr.shape != port_arr.shape or ref_arr.dtype != port_arr.dtype or ref_dt != port_dt:
        return _shape_or_dtype_mismatch_diff(
            name=name,
            ref_arr=ref_arr,
            ref_dt=ref_dt,
            port_arr=port_arr,
        )

    ref_bytes = ref_arr.tobytes()
    port_bytes = port_arr.tobytes()
    ref_digest = hashlib.sha256(ref_bytes).hexdigest()
    port_digest = hashlib.sha256(port_bytes).hexdigest()

    diff_bytes = int(
        np.count_nonzero(
            np.frombuffer(ref_bytes, dtype=np.uint8) != np.frombuffer(port_bytes, dtype=np.uint8)
        )
    )
    bytes_equal = diff_bytes == 0 and ref_digest == port_digest

    if ref_arr.size == 0:
        return OutputDiff(
            name=name,
            shape=ref_arr.shape,
            dtype=ref_dt,
            ref_digest=ref_digest,
            port_digest=port_digest,
            bytes_equal=True,
            diff_bytes=0,
            max_abs=0.0,
            max_rel=0.0,
            max_ulp=0,
            mismatch_count=0,
            nan_mismatch_count=0,
            inf_mismatch_count=0,
            matched_nonfinite=0,
            worst_coord=None,
            worst_ref=None,
            worst_port=None,
            passed=True,
            classification="bit_exact",
        )

    ref_f64 = _to_f64_values(ref_arr, ref_dt)
    port_f64 = _to_f64_values(port_arr, port_dt)

    ref_nan = np.isnan(ref_f64)
    port_nan = np.isnan(port_f64)
    nan_mismatch_mask = ref_nan ^ port_nan
    both_nan_mask = ref_nan & port_nan

    ref_inf = np.isinf(ref_f64)
    port_inf = np.isinf(port_f64)
    both_same_inf = ref_inf & port_inf & (ref_f64 == port_f64)
    inf_mismatch_mask = (ref_inf | port_inf) & ~both_same_inf & ~nan_mismatch_mask

    finite_both = np.isfinite(ref_f64) & np.isfinite(port_f64)
    matched_nonfinite = int(np.count_nonzero(both_nan_mask | both_same_inf))
    nan_mismatch_count = int(np.count_nonzero(nan_mismatch_mask))
    inf_mismatch_count = int(np.count_nonzero(inf_mismatch_mask))

    abs_diff = np.zeros(ref_arr.shape, dtype=np.float64)
    rel_diff = np.zeros(ref_arr.shape, dtype=np.float64)
    if np.any(finite_both):
        ad = np.abs(port_f64[finite_both] - ref_f64[finite_both])
        abs_diff[finite_both] = ad
        ref_abs = np.abs(ref_f64[finite_both])
        rd = np.zeros_like(ad)
        nz_ref = ref_abs > 0.0
        rd[nz_ref] = ad[nz_ref] / ref_abs[nz_ref]
        rd[~nz_ref & (ad > 0.0)] = float("inf")
        rel_diff[finite_both] = rd

    ulps = _ulp_distances(ref_arr, port_arr, ref_dt)
    ulps_finite = np.where(finite_both, ulps, np.uint64(0))

    max_abs = float(np.max(abs_diff)) if np.any(finite_both) else 0.0
    max_rel = float(np.max(rel_diff)) if np.any(finite_both) else 0.0
    max_ulp_seen = int(np.max(ulps_finite)) if np.any(finite_both) else 0
    if nan_mismatch_count > 0 or inf_mismatch_count > 0:
        max_abs = float("inf")
        max_rel = float("inf")

    strict_bit_exact = (atol == 0.0 and rtol == 0.0 and max_ulp is None)
    raw_ref = _raw_element_view(ref_arr)
    raw_port = _raw_element_view(port_arr)
    raw_diff_mask = raw_ref != raw_port

    if strict_bit_exact:
        # Strict byte-exact mode: every element's raw bit pattern must match (catches NaN, -0.0/+0.0, payload diffs)
        mismatch_mask = raw_diff_mask | nan_mismatch_mask | inf_mismatch_mask
    else:
        mismatch_mask = nan_mismatch_mask | inf_mismatch_mask
        if np.any(finite_both):
            bad_fin = np.zeros(ref_arr.shape, dtype=bool)
            if atol > 0.0 or rtol > 0.0:
                tol = float(atol) + float(rtol) * np.abs(ref_f64)
                bad_fin |= finite_both & (abs_diff > tol)
            if max_ulp is not None:
                bad_fin |= finite_both & (ulps_finite > np.uint64(max_ulp))
            mismatch_mask = mismatch_mask | bad_fin

    mismatch_count = int(np.count_nonzero(mismatch_mask))

    # Determine worst-diff coordinate (prioritize non-finite mismatch, then actual failing elements, then largest diff)
    worst_coord: tuple[int, ...] | None = None
    worst_ref: float | int | None = None
    worst_port: float | int | None = None
    if nan_mismatch_count > 0:
        flat_idx = int(np.flatnonzero(nan_mismatch_mask)[0])
        worst_coord = tuple(int(c) for c in np.unravel_index(flat_idx, ref_arr.shape))
    elif inf_mismatch_count > 0:
        flat_idx = int(np.flatnonzero(inf_mismatch_mask)[0])
        worst_coord = tuple(int(c) for c in np.unravel_index(flat_idx, ref_arr.shape))
    elif mismatch_count > 0:
        fin_bad = finite_both & mismatch_mask
        if np.any(fin_bad):
            masked_abs = np.where(fin_bad, abs_diff, -1.0)
            masked_ulps = np.where(fin_bad, ulps_finite, np.uint64(0))
            if max_ulp is not None and atol == 0.0 and rtol == 0.0 and int(np.max(masked_ulps)) > 0:
                flat_idx = int(np.argmax(masked_ulps))
            elif float(np.max(masked_abs)) > 0.0:
                flat_idx = int(np.argmax(masked_abs))
            else:
                flat_idx = int(np.flatnonzero(fin_bad)[0])
            worst_coord = tuple(int(c) for c in np.unravel_index(flat_idx, ref_arr.shape))
        else:
            flat_idx = int(np.flatnonzero(mismatch_mask)[0])
            worst_coord = tuple(int(c) for c in np.unravel_index(flat_idx, ref_arr.shape))
    elif np.any(finite_both) and float(np.max(abs_diff)) > 0.0:
        if max_ulp is not None and atol == 0.0 and rtol == 0.0:
            flat_idx = int(np.argmax(ulps_finite))
        else:
            flat_idx = int(np.argmax(abs_diff))
        worst_coord = tuple(int(c) for c in np.unravel_index(flat_idx, ref_arr.shape))
    elif np.any(raw_diff_mask):
        flat_idx = int(np.flatnonzero(raw_diff_mask)[0])
        worst_coord = tuple(int(c) for c in np.unravel_index(flat_idx, ref_arr.shape))

    if worst_coord is not None:
        if ref_dt in ("int32", "int64", "int16", "int8", "uint8", "uint16", "uint32", "uint64", "bool"):
            worst_ref = int(ref_arr[worst_coord])
            worst_port = int(port_arr[worst_coord])
        else:
            worst_ref = float(ref_f64[worst_coord])
            worst_port = float(port_f64[worst_coord])

    if bytes_equal and mismatch_count == 0 and nan_mismatch_count == 0 and inf_mismatch_count == 0:
        passed = True
        classification = "bit_exact"
    elif mismatch_count == 0 and nan_mismatch_count == 0 and inf_mismatch_count == 0:
        passed = True
        classification = "within_bound"
    else:
        passed = False
        classification = "mismatch"

    return OutputDiff(
        name=name,
        shape=ref_arr.shape,
        dtype=ref_dt,
        ref_digest=ref_digest,
        port_digest=port_digest,
        bytes_equal=bytes_equal,
        diff_bytes=diff_bytes,
        max_abs=max_abs,
        max_rel=max_rel,
        max_ulp=max_ulp_seen,
        mismatch_count=mismatch_count,
        nan_mismatch_count=nan_mismatch_count,
        inf_mismatch_count=inf_mismatch_count,
        matched_nonfinite=matched_nonfinite,
        worst_coord=worst_coord,
        worst_ref=worst_ref,
        worst_port=worst_port,
        passed=passed,
        classification=classification,
    )
