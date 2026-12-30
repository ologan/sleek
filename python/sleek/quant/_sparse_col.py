# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""General Sleek-first massive-activation column audit, SmoothQuant scaling, and sparse-column residuals.

Layer-2 module (100% PyTorch-free, zero top-level ``cutlass`` or ``cuda`` imports):
  - :class:`ColumnQuantAudit` & :func:`audit_quant_columns`: per-column float64 quantization error audit
    supporting raw 2-D matrices, ModelOpt NVFP4 3-tuples, MXFP8 2-tuples, and :class:`BlockScaledTensor`.
  - :func:`compute_smooth_scales`: calibration-time SmoothQuant/AWQ column scale calculator.
  - :class:`SparseColumnResidual` & :func:`extract_sparse_col_residual`: compact coalesced ``[k_hot, N]``
    residual payload stored in pure ``sleek.Tensor``s (serializable with ``sleek.io.save``).
  - :func:`add_sparse_col_residual`: zero-spill CuTe DSL AOT residual launcher (``epilogue="none"|"relu2"``,
    strided output slices, ``CUDAGraph``-capturable, PDL-capable).
  - :func:`list_sparse_col_residual_aot_specs` & :func:`precompile_sparse_col_residual_kernels`.
"""
from __future__ import annotations

import math
import numbers
import sys
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .. import _capture, _native
from .._aot import (
    AotArtifact,
    CuteAotLauncher,
    compile_cute_factory_aot,
    get_cached_aot_launcher,
    load_aot_cobject,
    precompile_cute_factories,
)
from .._dtype import bf16_u16_to_f32, by_name as _dtype_by_name, f32_to_bf16_u16
from .._tensor import from_numpy as _sleek_from_numpy
from .._tensor_checks import (
    _bump_version,
    _check_primary_cuda_device,
    _check_same_cuda_device,
    _check_writable,
    _is_torch_tensor,
    _pick_stream_ref,
    _ranges_overlap,
)
from ..dsl._core.blockscaled import dt as _bs_dt
from ..ptx import dtype_name, pdl_tag, resolve_stream, resolve_target, supports_pdl
from ._blockscaled._tensor import BlockScaledTensor
from ._common import (
    _MAX_GRID_X,
    _MAX_GRID_Y,
    _MAX_U32,
    dequantize_mxfp8_np,
    dequantize_nvfp4_modelopt_np,
)
from ._cute_ops import resolve_stream_handle, tensor_ptr_u64

__all__ = [
    "ColumnQuantAudit",
    "SparseColumnResidual",
    "audit_quant_columns",
    "compute_smooth_scales",
    "extract_sparse_col_residual",
    "add_sparse_col_residual",
    "list_sparse_col_residual_aot_specs",
    "precompile_sparse_col_residual_kernels",
]

_CUTE_MOD = "sleek.quant._sparse_col_cute"
_CUTE_FILE = Path(__file__).resolve().with_name("_sparse_col_cute.py")

_SPARSE_COL_DTYPES: tuple[str, ...] = ("bfloat16", "float16", "float32")
_SPARSE_COL_EPILOGUES: tuple[str, ...] = ("none", "relu2")
_DT_SHORT: dict[str, str] = {"bfloat16": "bf16", "float16": "f16", "float32": "f32"}
_ELEM_BYTES: dict[str, int] = {"bfloat16": 2, "float16": 2, "float32": 4, "int32": 4}
_RAW_BYTE_DTYPES: frozenset[str] = frozenset({"uint8", "float8_e4m3fn", "float8_e8m0fnu", "float4_e2m1fn_x2"})
_INT_DTYPES: frozenset[str] = frozenset(
    {"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"}
)
_EXPECTED_PARAM_TYPES: tuple[str, ...] = (
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "int32_t",
    "int32_t",
    "cudaStream_t",
)

_RUNNER_CACHE_LOCK = threading.Lock()
_RUNNER_CACHE: dict[tuple[Any, ...], CuteAotLauncher] = {}


def _is_bool_like(val: object) -> bool:
    return isinstance(val, bool) or type(val).__name__ in ("bool", "bool_")


def _require_non_bool_int(val: Any, name: str, fn: str, *, min_value: int | None = None) -> int:
    if _is_bool_like(val) or not isinstance(val, numbers.Integral):
        raise TypeError(f"{fn}: {name} must be a non-bool integer, got {type(val).__name__} ({val!r})")
    iv = int(val)
    if min_value is not None and iv < min_value:
        raise ValueError(f"{fn}: {name} must be >= {min_value}, got {iv}")
    return iv


def _require_real_float(val: Any, name: str, fn: str) -> float:
    if _is_bool_like(val) or not isinstance(val, numbers.Real):
        raise TypeError(f"{fn}: {name} must be a non-bool real number, got {type(val).__name__} ({val!r})")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{fn}: {name} must be finite, got {val!r}")
    return fv


def _require_dtype_choice(val: Any, name: str, fn: str) -> str:
    dt = dtype_name(val)
    if dt not in _SPARSE_COL_DTYPES:
        raise ValueError(f"{fn}: {name} must be in {_SPARSE_COL_DTYPES}, got {val!r}")
    return dt


def _require_epilogue_choice(val: Any, fn: str) -> str:
    if not isinstance(val, str):
        raise TypeError(f"{fn}: epilogue must be a str, got {type(val).__name__} ({val!r})")
    epi = val.strip().lower()
    if epi not in _SPARSE_COL_EPILOGUES:
        raise ValueError(f"{fn}: epilogue must be in {_SPARSE_COL_EPILOGUES}, got {val!r}")
    return epi


def _param_type_tuple(params: Sequence[str]) -> tuple[str, ...]:
    out: list[str] = []
    for raw in params:
        toks = raw.strip().split()
        out.append(" ".join(toks[:-1]) if len(toks) > 1 else toks[0])
    return tuple(out)


def _verify_param_types(cobj: Any, expected_param_types: tuple[str, ...], export_name: str) -> None:
    got = _param_type_tuple(cobj.params)
    if got != expected_param_types:
        raise RuntimeError(
            f"CuTe AOT ABI mismatch for {export_name!r}: expected param types {expected_param_types!r}, got {got!r}"
        )


def _check_ptr_align_nonzero(name: str, t: Any, align: int, fn: str) -> None:
    if align <= 1 or t is None:
        return
    numel_fn = getattr(t, "numel", None)
    if callable(numel_fn) and int(numel_fn()) == 0:
        return
    ptr = int(t.data_ptr())
    if (ptr & (align - 1)) != 0:
        raise ValueError(f"{fn}: {name} data_ptr 0x{ptr:x} must be {align}-byte aligned")


def _primary_device_ordinal() -> int:
    if hasattr(_native, "primary_device_ordinal"):
        return int(_native.primary_device_ordinal())
    return 0


def _to_f64_np(val: Any, name: str, fn: str) -> np.ndarray:
    """Convert a floating-point ``np.ndarray`` or ``sleek.Tensor`` (decoding BF16 raw ``uint16``) to float64."""
    if isinstance(val, np.ndarray):
        if np.issubdtype(val.dtype, np.bool_) or not np.issubdtype(val.dtype, np.floating):
            raise TypeError(f"{fn}: {name} must have a floating-point dtype, got {val.dtype}")
        return np.ascontiguousarray(val, dtype=np.float64)
    if hasattr(val, "shape") and hasattr(val, "dtype") and hasattr(val, "cpu"):
        t_src = val.detach() if hasattr(val, "detach") else val
        dt = dtype_name(t_src)
        t_cpu = t_src.cpu()
        if hasattr(t_cpu, "is_contiguous") and not t_cpu.is_contiguous():
            t_cpu = t_cpu.contiguous()
        if dt == "bfloat16":
            if _is_torch_tensor(t_cpu):
                torch_mod = sys.modules.get("torch")
                if torch_mod is not None and hasattr(torch_mod, "uint16"):
                    u16 = t_cpu.view(torch_mod.uint16).numpy()
                else:
                    return np.ascontiguousarray(t_cpu.float().numpy(), dtype=np.float64)
            else:
                u16 = t_cpu.view(_dtype_by_name("uint16")).numpy()
            return np.ascontiguousarray(bf16_u16_to_f32(u16), dtype=np.float64)
        if dt in ("float16", "float32", "float64"):
            return np.ascontiguousarray(t_cpu.numpy(), dtype=np.float64)
        raise TypeError(f"{fn}: {name} tensor must have a floating-point dtype, got {dt!r}")
    raise TypeError(f"{fn}: {name} must be a numpy.ndarray or sleek.Tensor, got {type(val).__name__}")


def _to_2d_f64_np(val: Any, name: str, fn: str) -> np.ndarray:
    arr = _to_f64_np(val, name, fn)
    if arr.ndim != 2:
        raise ValueError(f"{fn}: {name} must be 2-D [N, K], got shape {arr.shape}")
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{fn}: {name} must have non-zero rows and cols, got shape {arr.shape}")
    return arr


def _to_raw_u8_np(val: Any, name: str, fn: str) -> np.ndarray:
    if isinstance(val, np.ndarray):
        dt_s = str(val.dtype)
        if dt_s not in _RAW_BYTE_DTYPES:
            raise TypeError(f"{fn}: {name} must hold raw byte dtype in {sorted(_RAW_BYTE_DTYPES)}, got {val.dtype}")
        return np.ascontiguousarray(val.view(np.uint8))
    if hasattr(val, "shape") and hasattr(val, "dtype") and hasattr(val, "cpu"):
        t_src = val.detach() if hasattr(val, "detach") else val
        dt = dtype_name(t_src)
        if dt not in _RAW_BYTE_DTYPES:
            raise TypeError(f"{fn}: {name} tensor dtype must be in {sorted(_RAW_BYTE_DTYPES)}, got {dt!r}")
        t_cpu = t_src.cpu()
        if hasattr(t_cpu, "is_contiguous") and not t_cpu.is_contiguous():
            t_cpu = t_cpu.contiguous()
        if _is_torch_tensor(t_cpu):
            torch_mod = sys.modules["torch"]
            return np.ascontiguousarray(t_cpu.view(torch_mod.uint8).numpy())
        return np.ascontiguousarray(t_cpu.view(_dtype_by_name("uint8")).numpy())
    raise TypeError(f"{fn}: {name} must be a numpy.ndarray or sleek.Tensor, got {type(val).__name__}")


def _unswizzle_scales_2d(sc_raw: np.ndarray, layout: str, n_rows: int, groups: int, fn: str) -> np.ndarray:
    if layout == "flat_2d":
        if sc_raw.shape != (n_rows, groups):
            raise ValueError(f"{fn}: flat_2d scales shape {sc_raw.shape} != expected {(n_rows, groups)}")
        return np.ascontiguousarray(sc_raw, dtype=np.uint8)
    g_tiles = (groups + 3) // 4
    expected_bytes = ((n_rows + 127) // 128) * g_tiles * 512
    if sc_raw.ndim != 1 or sc_raw.size != expected_bytes:
        raise ValueError(
            f"{fn}: {layout} scales must be 1-D of length {expected_bytes}, got shape {sc_raw.shape}"
        )
    m = np.arange(n_rows, dtype=np.int64)[:, None]
    kg = np.arange(groups, dtype=np.int64)[None, :]
    if layout == "cutlass_128x4":
        off = (
            ((m // 128) * g_tiles + (kg // 4)) * 512
            + (m % 32) * 16
            + ((m % 128) // 32) * 4
            + (kg % 4)
        )
    elif layout == "sm103_8x4x4":
        m_in = m % 128
        off = (
            ((m // 128) * g_tiles + (kg // 4)) * 512
            + (m_in % 8) * 16
            + ((m_in // 8) % 4) * 128
            + (m_in // 32) * 4
            + (kg % 4)
        )
    else:
        raise ValueError(f"{fn}: unsupported scale layout {layout!r}")
    return np.ascontiguousarray(sc_raw[off], dtype=np.uint8)


def _decode_nvfp4_tensor_scale(scale: Any, n_rows: int, name: str, fn: str) -> np.ndarray | float:
    if _is_bool_like(scale):
        raise TypeError(f"{fn}: {name} must not be a bool")
    if isinstance(scale, numbers.Real):
        return float(scale)
    arr = _to_f64_np(scale, name, fn)
    if arr.shape in ((), (1,), (1, 1)):
        return float(arr.reshape(-1)[0])
    if arr.shape in ((n_rows,), (n_rows, 1)):
        return np.ascontiguousarray(arr.reshape(n_rows, 1), dtype=np.float64)
    raise ValueError(
        f"{fn}: {name} shape {arr.shape} must be scalar (), (1,), (1, 1) or per-row ({n_rows},), ({n_rows}, 1)"
    )


def _decode_w_quant_f64(w_quant: Any, ref_shape: tuple[int, int], fn: str) -> np.ndarray:
    """Decode raw, packed ModelOpt NVFP4 3-tuple, MXFP8 2-tuple, or ``BlockScaledTensor`` to float64 ``[N, K]``."""
    n_rows, k_cols = ref_shape
    if isinstance(w_quant, BlockScaledTensor):
        if len(w_quant.logical_shape) != 2:
            raise ValueError(
                f"{fn}: BlockScaledTensor logical_shape must be 2-D [N, K], got {w_quant.logical_shape}"
            )
        bst_n, bst_k = int(w_quant.logical_shape[0]), int(w_quant.logical_shape[1])
        if (bst_n, bst_k) != ref_shape:
            raise ValueError(
                f"{fn}: BlockScaledTensor logical_shape {(bst_n, bst_k)} != w_ref shape {ref_shape}"
            )
        if not w_quant.is_k_major:
            raise NotImplementedError(
                f"{fn}: MN-major BlockScaledTensor (block_axis={w_quant.block_axis}) is not supported"
            )
        fmt = w_quant.format
        if fmt.elem == _bs_dt.e2m1 and fmt.scale == _bs_dt.e4m3 and fmt.block_shape == (1, 16):
            if (k_cols % 16) != 0:
                raise ValueError(f"{fn}: NVFP4 requires K % 16 == 0, got K={k_cols}")
            if fmt.layout not in ("cutlass_128x4", "sm103_8x4x4", "flat_2d"):
                raise ValueError(f"{fn}: unsupported NVFP4 scale layout {fmt.layout!r}")
            codes_u8 = _to_raw_u8_np(w_quant.codes, "w_quant.codes", fn)
            if codes_u8.shape != (n_rows, k_cols // 2):
                raise ValueError(
                    f"{fn}: NVFP4 codes shape {codes_u8.shape} != expected {(n_rows, k_cols // 2)}"
                )
            sc_raw = _to_raw_u8_np(w_quant.scales, "w_quant.scales", fn)
            sc_2d = _unswizzle_scales_2d(sc_raw, fmt.layout, n_rows, k_cols // 16, fn)
            if w_quant.tensor_scale is not None:
                s2 = _decode_nvfp4_tensor_scale(w_quant.tensor_scale, n_rows, "w_quant.tensor_scale", fn)
            elif w_quant.inv_tensor_scale is not None:
                inv_s = _decode_nvfp4_tensor_scale(w_quant.inv_tensor_scale, n_rows, "w_quant.inv_tensor_scale", fn)
                with np.errstate(divide="ignore", invalid="ignore"):
                    s2 = (
                        np.divide(1.0, inv_s)
                        if isinstance(inv_s, np.ndarray)
                        else float(np.divide(np.float64(1.0), np.float64(inv_s)))
                    )
            else:
                raise ValueError(f"{fn}: NVFP4 BlockScaledTensor requires tensor_scale or inv_tensor_scale")
            base_f64 = dequantize_nvfp4_modelopt_np(codes_u8, sc_2d, 1.0)
            with np.errstate(invalid="ignore"):
                return np.ascontiguousarray(base_f64 * s2, dtype=np.float64)
        if fmt.elem == _bs_dt.e4m3 and fmt.scale == _bs_dt.e8m0 and fmt.block_shape == (1, 32):
            if (k_cols % 32) != 0:
                raise ValueError(f"{fn}: MXFP8 requires K % 32 == 0, got K={k_cols}")
            if fmt.layout not in ("cutlass_128x4", "flat_2d"):
                raise ValueError(f"{fn}: unsupported MXFP8 scale layout {fmt.layout!r}")
            if w_quant.tensor_scale is not None:
                raise ValueError(f"{fn}: MXFP8 BlockScaledTensor must not specify tensor_scale")
            codes_u8 = _to_raw_u8_np(w_quant.codes, "w_quant.codes", fn)
            if codes_u8.shape != (n_rows, k_cols):
                raise ValueError(
                    f"{fn}: MXFP8 codes shape {codes_u8.shape} != expected {(n_rows, k_cols)}"
                )
            sc_raw = _to_raw_u8_np(w_quant.scales, "w_quant.scales", fn)
            sc_2d = _unswizzle_scales_2d(sc_raw, fmt.layout, n_rows, k_cols // 32, fn)
            return np.ascontiguousarray(dequantize_mxfp8_np(codes_u8, sc_2d), dtype=np.float64)
        raise NotImplementedError(
            f"{fn}: unsupported BlockScaledTensor format elem={fmt.elem!r}, "
            f"scale={fmt.scale!r}, block_shape={fmt.block_shape!r}"
        )

    if isinstance(w_quant, tuple):
        if len(w_quant) == 3:
            w_u8, sc_e4m3, s2_raw = w_quant
            codes_u8 = _to_raw_u8_np(w_u8, "w_quant[0]", fn)
            sc_u8 = _to_raw_u8_np(sc_e4m3, "w_quant[1]", fn)
            s2 = _decode_nvfp4_tensor_scale(s2_raw, n_rows, "w_quant[2]", fn)
            base_f64 = dequantize_nvfp4_modelopt_np(codes_u8, sc_u8, 1.0)
            if base_f64.shape != ref_shape:
                raise ValueError(f"{fn}: decoded NVFP4 shape {base_f64.shape} != w_ref shape {ref_shape}")
            return np.ascontiguousarray(base_f64 * s2, dtype=np.float64)
        if len(w_quant) == 2:
            w_e4m3, sc_u8_raw = w_quant
            codes_u8 = _to_raw_u8_np(w_e4m3, "w_quant[0]", fn)
            sc_u8 = _to_raw_u8_np(sc_u8_raw, "w_quant[1]", fn)
            out_f64 = dequantize_mxfp8_np(codes_u8, sc_u8)
            if out_f64.shape != ref_shape:
                raise ValueError(f"{fn}: decoded MXFP8 shape {out_f64.shape} != w_ref shape {ref_shape}")
            return np.ascontiguousarray(out_f64, dtype=np.float64)
        raise ValueError(
            f"{fn}: packed w_quant tuple must have length 2 (MXFP8) or 3 (ModelOpt NVFP4), got {len(w_quant)}"
        )

    q_f64 = _to_2d_f64_np(w_quant, "w_quant", fn)
    if q_f64.shape != ref_shape:
        raise ValueError(f"{fn}: w_quant shape {q_f64.shape} != w_ref shape {ref_shape}")
    return q_f64


def _to_act_rms_f64(act_rms: Any, k_cols: int, fn: str) -> np.ndarray:
    arr = _to_f64_np(act_rms, "act_rms", fn)
    if arr.ndim != 1 or arr.shape != (k_cols,):
        raise ValueError(f"{fn}: act_rms must be 1-D with shape {(k_cols,)}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{fn}: act_rms must contain only finite values")
    if np.any(arr < 0.0):
        raise ValueError(f"{fn}: act_rms must be non-negative")
    return arr


@dataclass(frozen=True, slots=True)
class ColumnQuantAudit:
    """Float64 per-column quantization error report returned by :func:`audit_quant_columns`."""

    col_w_norm: np.ndarray
    col_err_l2: np.ndarray
    col_rel_err: np.ndarray
    col_max_abs_err: np.ndarray
    weighted_err: np.ndarray | None
    total_rel_frob_err: float
    weighted_out_rel_err: float | None
    top_k_indices: np.ndarray
    flagged_indices: np.ndarray


def _safe_rel_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    safe_den = np.where(den > 0.0, den, 1.0)
    return np.where(
        den > 0.0,
        num / safe_den,
        np.where(num == 0.0, 0.0, np.where(np.isnan(num), np.nan, np.inf)),
    )


def _safe_rel_scalar(num: float, den: float) -> float:
    if den > 0.0:
        return float(num / den)
    if num == 0.0:
        return 0.0
    if math.isnan(num):
        return float("nan")
    return float("inf")


def audit_quant_columns(
    w_ref: Any,
    w_quant: Any,
    *,
    act_rms: Any = None,
    col_err_thresh: float = 0.20,
    top_k: int = 8,
) -> ColumnQuantAudit:
    """Audit per-column quantization error between ``w_ref`` and raw or packed ``w_quant`` in float64."""
    fn = "audit_quant_columns"
    thresh = _require_real_float(col_err_thresh, "col_err_thresh", fn)
    if thresh < 0.0:
        raise ValueError(f"{fn}: col_err_thresh must be >= 0.0, got {thresh}")
    k_top = _require_non_bool_int(top_k, "top_k", fn, min_value=0)

    ref_f64 = _to_2d_f64_np(w_ref, "w_ref", fn)
    q_f64 = _decode_w_quant_f64(w_quant, (int(ref_f64.shape[0]), int(ref_f64.shape[1])), fn)
    k_cols = int(ref_f64.shape[1])

    act_f64 = _to_act_rms_f64(act_rms, k_cols, fn) if act_rms is not None else None

    diff = ref_f64 - q_f64
    col_w_norm = np.ascontiguousarray(np.linalg.norm(ref_f64, axis=0), dtype=np.float64)
    col_err_l2 = np.ascontiguousarray(np.linalg.norm(diff, axis=0), dtype=np.float64)
    col_rel_err = np.ascontiguousarray(_safe_rel_ratio(col_err_l2, col_w_norm), dtype=np.float64)
    col_max_abs_err = np.ascontiguousarray(np.max(np.abs(diff), axis=0), dtype=np.float64)

    total_ref_frob = float(np.linalg.norm(col_w_norm))
    total_err_frob = float(np.linalg.norm(col_err_l2))
    total_rel_frob_err = _safe_rel_scalar(total_err_frob, total_ref_frob)

    if act_f64 is not None:
        weighted_err: np.ndarray | None = np.ascontiguousarray(col_err_l2 * act_f64, dtype=np.float64)
        weighted_ref_norm = float(np.linalg.norm(col_w_norm * act_f64))
        weighted_err_norm = float(np.linalg.norm(weighted_err))
        weighted_out_rel_err: float | None = _safe_rel_scalar(weighted_err_norm, weighted_ref_norm)
        rank_score = weighted_err
    else:
        weighted_err = None
        weighted_out_rel_err = None
        rank_score = col_rel_err

    n_top = min(k_top, k_cols)
    if n_top > 0:
        sort_key = np.where(np.isnan(rank_score), np.inf, rank_score)
        top_k_indices = np.ascontiguousarray(np.argsort(-sort_key, kind="stable")[:n_top], dtype=np.int32)
    else:
        top_k_indices = np.empty((0,), dtype=np.int32)

    flagged_indices = np.ascontiguousarray(
        np.flatnonzero((col_rel_err > thresh) | np.isnan(col_rel_err)),
        dtype=np.int32,
    )

    return ColumnQuantAudit(
        col_w_norm=col_w_norm,
        col_err_l2=col_err_l2,
        col_rel_err=col_rel_err,
        col_max_abs_err=col_max_abs_err,
        weighted_err=weighted_err,
        total_rel_frob_err=total_rel_frob_err,
        weighted_out_rel_err=weighted_out_rel_err,
        top_k_indices=top_k_indices,
        flagged_indices=flagged_indices,
    )


def compute_smooth_scales(
    w: Any,
    act_rms: Any,
    *,
    alpha: float = 0.5,
    eps: float = 1e-5,
    clamp: tuple[float, float] = (1e-2, 1e2),
) -> np.ndarray:
    """Compute SmoothQuant/AWQ column scales ``float32[K]`` from one weight or a sequence sharing ``x``.

    Computes ``clip(max(act_rms, eps)^alpha / max(w_col_max, eps)^(1 - alpha), clamp[0], clamp[1])``
    in float64 before returning a contiguous ``float32[K]`` array.
    """
    fn = "compute_smooth_scales"
    alpha_f = _require_real_float(alpha, "alpha", fn)
    if alpha_f < 0.0 or alpha_f > 1.0:
        raise ValueError(f"{fn}: alpha must be in [0.0, 1.0], got {alpha_f}")
    eps_f = _require_real_float(eps, "eps", fn)
    if eps_f <= 0.0:
        raise ValueError(f"{fn}: eps must be > 0.0, got {eps_f}")
    if isinstance(clamp, (str, bytes, bytearray, Mapping)) or not isinstance(clamp, Sequence) or len(clamp) != 2:
        raise ValueError(f"{fn}: clamp must be a 2-element sequence (lo, hi), got {clamp!r}")
    lo_f = _require_real_float(clamp[0], "clamp[0]", fn)
    hi_f = _require_real_float(clamp[1], "clamp[1]", fn)
    if lo_f <= 0.0 or hi_f < lo_f:
        raise ValueError(f"{fn}: clamp must satisfy 0 < lo <= hi, got ({lo_f}, {hi_f})")

    act_raw = _to_f64_np(act_rms, "act_rms", fn)
    if act_raw.ndim != 1 or act_raw.shape[0] < 1:
        raise ValueError(f"{fn}: act_rms must be a non-empty 1-D vector [K], got shape {act_raw.shape}")
    if not np.all(np.isfinite(act_raw)):
        raise ValueError(f"{fn}: act_rms must contain only finite values")
    if np.any(act_raw < 0.0):
        raise ValueError(f"{fn}: act_rms must be non-negative")
    k_cols = int(act_raw.shape[0])

    if isinstance(w, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"{fn}: w must be a 2-D matrix or non-empty sequence of 2-D matrices, got {type(w).__name__}")
    if isinstance(w, Sequence):
        if len(w) == 0:
            raise ValueError(f"{fn}: w sequence must not be empty")
        mats = w
    else:
        mats = (w,)

    w_col_max = np.zeros((k_cols,), dtype=np.float64)
    for idx, mat in enumerate(mats):
        wf = _to_2d_f64_np(mat, f"w[{idx}]", fn)
        if int(wf.shape[1]) != k_cols:
            raise ValueError(
                f"{fn}: w[{idx}] K={int(wf.shape[1])} does not match act_rms length K={k_cols}"
            )
        w_col_max = np.maximum(w_col_max, np.max(np.abs(wf), axis=0))

    num = np.power(np.maximum(act_raw, eps_f), alpha_f)
    den = np.power(np.maximum(w_col_max, eps_f), 1.0 - alpha_f)
    scales = np.clip(num / den, lo_f, hi_f)
    return np.ascontiguousarray(scales, dtype=np.float32)


@dataclass(frozen=True, slots=True)
class SparseColumnResidual:
    """Compact coalesced sparse-column weight residual (``int32[k_hot]``, ``[k_hot, N]``)."""

    col_indices: Any
    delta_w: Any
    in_features: int | None = None

    def __post_init__(self) -> None:
        if self.col_indices is None or self.delta_w is None:
            raise ValueError("SparseColumnResidual requires non-None col_indices and delta_w")
        if len(self.col_indices.shape) != 1:
            raise ValueError(
                f"SparseColumnResidual.col_indices must be 1-D [k_hot], got {tuple(self.col_indices.shape)}"
            )
        if len(self.delta_w.shape) != 2:
            raise ValueError(
                f"SparseColumnResidual.delta_w must be 2-D [k_hot, N], got {tuple(self.delta_w.shape)}"
            )
        k_h = int(self.col_indices.shape[0])
        if k_h < 1:
            raise ValueError(f"SparseColumnResidual requires k_hot >= 1, got {k_h}")
        if int(self.delta_w.shape[0]) != k_h:
            raise ValueError(
                f"SparseColumnResidual delta_w.shape[0]={int(self.delta_w.shape[0])} != k_hot={k_h}"
            )
        if dtype_name(self.col_indices) != "int32":
            raise TypeError(
                f"SparseColumnResidual.col_indices must have dtype 'int32', got {dtype_name(self.col_indices)!r}"
            )
        dw_dt = dtype_name(self.delta_w)
        if dw_dt not in _SPARSE_COL_DTYPES:
            raise TypeError(
                f"SparseColumnResidual.delta_w dtype must be in {_SPARSE_COL_DTYPES}, got {dw_dt!r}"
            )
        if self.in_features is not None:
            in_f = _require_non_bool_int(self.in_features, "in_features", "SparseColumnResidual", min_value=1)
            object.__setattr__(self, "in_features", in_f)

    @property
    def k_hot(self) -> int:
        return int(self.col_indices.shape[0])

    @property
    def out_features(self) -> int:
        return int(self.delta_w.shape[1])

    @property
    def nbytes(self) -> int:
        def _buf_bytes(t: Any) -> int:
            n_el = int(t.numel()) if callable(getattr(t, "numel", None)) else math.prod(int(d) for d in t.shape)
            return n_el * _ELEM_BYTES[dtype_name(t)]

        return _buf_bytes(self.col_indices) + _buf_bytes(self.delta_w)


def _normalize_col_indices(col_indices: Any, k_cols: int, fn: str) -> np.ndarray:
    if isinstance(col_indices, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"{fn}: col_indices must be a 1-D sequence of unique ints, got {type(col_indices).__name__}")
    if hasattr(col_indices, "cpu") and hasattr(col_indices, "dtype"):
        t_src = col_indices.detach() if hasattr(col_indices, "detach") else col_indices
        dt = dtype_name(t_src)
        if dt not in _INT_DTYPES:
            raise TypeError(
                f"{fn}: col_indices tensor must have an integer dtype in {sorted(_INT_DTYPES)}, got {dt!r}"
            )
        t_cpu = t_src.cpu()
        if hasattr(t_cpu, "is_contiguous") and not t_cpu.is_contiguous():
            t_cpu = t_cpu.contiguous()
        raw_arr = np.asarray(t_cpu.numpy())
        if np.issubdtype(raw_arr.dtype, np.bool_) or not np.issubdtype(raw_arr.dtype, np.integer):
            raise TypeError(f"{fn}: col_indices tensor must have an integer dtype (not bool), got {raw_arr.dtype}")
    elif isinstance(col_indices, np.ndarray):
        if (
            str(col_indices.dtype) not in _INT_DTYPES
            or np.issubdtype(col_indices.dtype, np.bool_)
            or not np.issubdtype(col_indices.dtype, np.integer)
        ):
            raise TypeError(
                f"{fn}: col_indices array must have an integer dtype in {sorted(_INT_DTYPES)}, got {col_indices.dtype}"
            )
        raw_arr = col_indices
    elif isinstance(col_indices, Sequence):
        vals: list[int] = []
        for i, item in enumerate(col_indices):
            vals.append(_require_non_bool_int(item, f"col_indices[{i}]", fn))
        raw_arr = np.asarray(vals, dtype=np.int64)
    else:
        raise TypeError(f"{fn}: col_indices must be a 1-D sequence, ndarray, or Tensor, got {type(col_indices).__name__}")

    if raw_arr.ndim != 1:
        raise ValueError(f"{fn}: col_indices must be 1-D, got shape {raw_arr.shape}")
    if raw_arr.size < 1:
        raise ValueError(f"{fn}: col_indices must contain at least 1 index")
    cols_i64 = [int(c) for c in raw_arr.tolist()]
    seen: set[int] = set()
    for c in cols_i64:
        if c < 0 or c >= k_cols:
            raise ValueError(f"{fn}: col index {c} out of bounds for K={k_cols}")
        if c > _MAX_GRID_X:
            raise ValueError(f"{fn}: col index {c} exceeds int32 max ({_MAX_GRID_X})")
        if c in seen:
            raise ValueError(f"{fn}: duplicate col index {c} is not allowed")
        seen.add(c)
    return np.ascontiguousarray(cols_i64, dtype=np.int32)


def extract_sparse_col_residual(
    w_ref: Any,
    w_quant: Any,
    col_indices: Any,
    *,
    dtype: str = "bfloat16",
) -> SparseColumnResidual:
    """Extract coalesced ``[k_hot, N]`` column residual ``(w_ref[:, cols] - w_q[:, cols]).T`` as CPU ``sleek.Tensor``s."""
    fn = "extract_sparse_col_residual"
    eff_dt = _require_dtype_choice(dtype, "dtype", fn)
    ref_f64 = _to_2d_f64_np(w_ref, "w_ref", fn)
    n_rows, k_cols = int(ref_f64.shape[0]), int(ref_f64.shape[1])
    q_f64 = _decode_w_quant_f64(w_quant, (n_rows, k_cols), fn)
    idx_np = _normalize_col_indices(col_indices, k_cols, fn)

    delta_f64 = np.ascontiguousarray((ref_f64[:, idx_np] - q_f64[:, idx_np]).T, dtype=np.float64)
    idx_t = _sleek_from_numpy(idx_np)
    if eff_dt == "bfloat16":
        u16 = np.ascontiguousarray(f32_to_bf16_u16(delta_f64.astype(np.float32)))
        dw_t = _sleek_from_numpy(u16).view(_dtype_by_name("bfloat16"))
    elif eff_dt == "float16":
        dw_t = _sleek_from_numpy(np.ascontiguousarray(delta_f64, dtype=np.float16))
    else:
        dw_t = _sleek_from_numpy(np.ascontiguousarray(delta_f64, dtype=np.float32))
    return SparseColumnResidual(col_indices=idx_t, delta_w=dw_t, in_features=k_cols)


def _export_name(dt: str, epi: str, use_pdl: bool) -> str:
    return f"sleek_sparse_col_res_{_DT_SHORT[dt]}_{epi}{pdl_tag(use_pdl)}"


def _get_sparse_col_residual_runner(
    target: str,
    dtype: str,
    epilogue: str,
    pdl: bool,
) -> CuteAotLauncher:
    tgt = str(resolve_target(target))
    dt = _require_dtype_choice(dtype, "dtype", "_get_sparse_col_residual_runner")
    epi = _require_epilogue_choice(epilogue, "_get_sparse_col_residual_runner")
    use_pdl = bool(pdl) and supports_pdl(tgt)
    kname = _export_name(dt, epi, use_pdl)
    dev_ord = _primary_device_ordinal()
    runner = get_cached_aot_launcher(
        (dev_ord, tgt, dt, epi, use_pdl),
        _CUTE_MOD,
        "make_sparse_col_residual_kernel",
        dict(dtype=dt, epilogue=epi, pdl=use_pdl),
        target=tgt,
        export_name=kname,
        max_regs=None,
        allow_spill=False,
        mod_file=_CUTE_FILE,
        frontend_next=True,
        pdl=use_pdl,
        cache=_RUNNER_CACHE,
        lock=_RUNNER_CACHE_LOCK,
        compile_fn=compile_cute_factory_aot,
        load_fn=load_aot_cobject,
    )
    _verify_param_types(runner._cobj, _EXPECTED_PARAM_TYPES, kname)
    return runner


def list_sparse_col_residual_aot_specs(
    target: str,
    *,
    dtypes: Sequence[str] = ("bfloat16",),
    epilogues: Sequence[str] = ("none", "relu2"),
    pdl: bool | None = None,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return CuTe AOT factory spec dicts for :func:`add_sparse_col_residual` offline precompilation."""
    fn = "list_sparse_col_residual_aot_specs"
    tgt = str(resolve_target(target))
    if isinstance(dtypes, (str, bytes, bytearray)):
        raise TypeError(f"{fn}: dtypes must be a sequence of dtype names, not {type(dtypes).__name__}")
    if isinstance(epilogues, (str, bytes, bytearray)):
        raise TypeError(f"{fn}: epilogues must be a sequence of strings, not {type(epilogues).__name__}")
    dt_list = list(dict.fromkeys(_require_dtype_choice(d, "dtypes", fn) for d in dtypes))
    epi_list = list(dict.fromkeys(_require_epilogue_choice(e, fn) for e in epilogues))
    eff_pdl = (True if pdl is None else bool(pdl)) and supports_pdl(tgt)

    specs: list[dict[str, Any]] = []
    for dt in dt_list:
        for epi in epi_list:
            spec: dict[str, Any] = {
                "mod_name": _CUTE_MOD,
                "qualname": "make_sparse_col_residual_kernel",
                "factory_kwargs": dict(dtype=dt, epilogue=epi, pdl=eff_pdl),
                "target": tgt,
                "name": _export_name(dt, epi, eff_pdl),
                "max_regs": None,
                "allow_spill": False,
                "mod_file": str(_CUTE_FILE),
                "frontend_next": True,
            }
            if cache_dir is not None:
                spec["cache_dir"] = str(cache_dir)
            specs.append(spec)
    return specs


def precompile_sparse_col_residual_kernels(
    target: str,
    *,
    dtypes: Sequence[str] = ("bfloat16",),
    epilogues: Sequence[str] = ("none", "relu2"),
    pdl: bool | None = None,
    max_workers: int | None = None,
    cache_dir: str | Path | None = None,
) -> list[AotArtifact]:
    """Precompile Unified CuTe AOT sparse-column residual kernels on CPU for ``target``."""
    specs = list_sparse_col_residual_aot_specs(
        target,
        dtypes=dtypes,
        epilogues=epilogues,
        pdl=pdl,
        cache_dir=cache_dir,
    )
    return precompile_cute_factories(specs, max_workers=max_workers)


def add_sparse_col_residual(
    out: Any,
    x: Any,
    col_indices: Any,
    delta_w: Any,
    *,
    epilogue: str = "none",
    out_col_offset: int = 0,
    out_stride: int | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
):
    """Apply in-place sparse-column residual ``out[:, off:off+N] = epilogue(out[...] + x[:, idx] @ delta_w)``."""
    fn = "add_sparse_col_residual"
    epi = _require_epilogue_choice(epilogue, fn)
    col_off = _require_non_bool_int(out_col_offset, "out_col_offset", fn, min_value=0)
    req_stride = (
        None if out_stride is None else _require_non_bool_int(out_stride, "out_stride", fn, min_value=0)
    )

    for nm, t in (("out", out), ("x", x), ("col_indices", col_indices), ("delta_w", delta_w)):
        if not getattr(t, "is_cuda", False):
            raise TypeError(f"{fn}: {nm} must live on CUDA")
        if hasattr(t, "is_contiguous") and not t.is_contiguous():
            raise ValueError(f"{fn}: {nm} must be contiguous")

    if len(out.shape) != 2:
        raise ValueError(f"{fn}: out must be 2-D [M, out_stride], got {tuple(out.shape)}")
    if len(x.shape) != 2:
        raise ValueError(f"{fn}: x must be 2-D [M, K], got {tuple(x.shape)}")
    if len(col_indices.shape) != 1:
        raise ValueError(f"{fn}: col_indices must be 1-D [k_hot], got {tuple(col_indices.shape)}")
    if len(delta_w.shape) != 2:
        raise ValueError(f"{fn}: delta_w must be 2-D [k_hot, N], got {tuple(delta_w.shape)}")

    dt = dtype_name(x)
    if dt not in _SPARSE_COL_DTYPES:
        raise TypeError(f"{fn}: x dtype must be in {_SPARSE_COL_DTYPES}, got {dt!r}")
    if dtype_name(out) != dt:
        raise TypeError(f"{fn}: out dtype {dtype_name(out)!r} must match x dtype {dt!r}")
    if dtype_name(delta_w) != dt:
        raise TypeError(f"{fn}: delta_w dtype {dtype_name(delta_w)!r} must match x dtype {dt!r}")
    if dtype_name(col_indices) != "int32":
        raise TypeError(f"{fn}: col_indices must have dtype 'int32', got {dtype_name(col_indices)!r}")

    M, K = int(x.shape[0]), int(x.shape[1])
    k_hot = int(col_indices.shape[0])
    dw_k, N = int(delta_w.shape[0]), int(delta_w.shape[1])
    out_m, out_n = int(out.shape[0]), int(out.shape[1])

    if k_hot < 1:
        raise ValueError(f"{fn}: k_hot must be >= 1, got {k_hot}")
    if dw_k != k_hot:
        raise ValueError(f"{fn}: delta_w.shape[0]={dw_k} != len(col_indices)={k_hot}")
    if out_m != M:
        raise ValueError(f"{fn}: out.shape[0]={out_m} != x.shape[0]={M}")
    if req_stride is None:
        eff_stride = out_n
    else:
        if req_stride != out_n:
            raise ValueError(f"{fn}: out_stride={req_stride} does not match out.shape[1]={out_n}")
        eff_stride = req_stride
    if eff_stride < col_off + N:
        raise ValueError(
            f"{fn}: out_stride={eff_stride} < out_col_offset + N ({col_off} + {N} = {col_off + N})"
        )

    _check_writable("out", out, fn)
    align_data = 4 if dt == "float32" else 2
    _check_ptr_align_nonzero("out", out, align_data, fn)
    _check_ptr_align_nonzero("x", x, align_data, fn)
    _check_ptr_align_nonzero("delta_w", delta_w, align_data, fn)
    _check_ptr_align_nonzero("col_indices", col_indices, 4, fn)

    read_items: list[tuple[str, Any]] = [
        ("x", x),
        ("col_indices", col_indices),
        ("delta_w", delta_w),
    ]
    for rn, rb in read_items:
        if _ranges_overlap(out, rb):
            raise ValueError(f"{fn}: out must not alias or overlap {rn}")

    dev_items: list[tuple[str, Any]] = [("out", out), *read_items]
    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)

    if K > _MAX_GRID_X:
        raise ValueError(f"{fn}: K={K} exceeds int32 max ({_MAX_GRID_X})")
    if k_hot > _MAX_GRID_X:
        raise ValueError(f"{fn}: k_hot={k_hot} exceeds int32 max ({_MAX_GRID_X})")
    if M > _MAX_U32 or N > _MAX_U32 or eff_stride > _MAX_U32 or col_off > _MAX_U32:
        raise ValueError(
            f"{fn}: dimensions must fit in uint32 (M={M}, N={N}, k_hot={k_hot}, "
            f"out_stride={eff_stride}, out_col_offset={col_off})"
        )
    if M == 0 or N == 0:
        return out

    grid_x = (N + 255) // 256
    grid_y = (M + 3) // 4
    if grid_x > _MAX_GRID_X or grid_y > _MAX_GRID_Y:
        raise ValueError(
            f"{fn}: launch grid ({grid_x}, {grid_y}) exceeds CUDA limits "
            f"(grid_x <= {_MAX_GRID_X}, grid_y <= {_MAX_GRID_Y})"
        )

    stream_ref = _pick_stream_ref(dev_items)
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    st_handle = resolve_stream_handle(ref=stream_ref, stream=eff_stream)
    runner = _get_sparse_col_residual_runner(eff_target, dt, epi, use_pdl)

    if _capture.depth > 0:
        _capture.keep(out, x, col_indices, delta_w)
    runner.launch(
        st_handle,
        tensor_ptr_u64(out),
        tensor_ptr_u64(x),
        tensor_ptr_u64(col_indices),
        tensor_ptr_u64(delta_w),
        int(M),
        int(N),
        int(K),
        int(k_hot),
        int(eff_stride),
        int(col_off),
        int(grid_x),
        int(grid_y),
        keep_tensors=(out, x, col_indices, delta_w),
    )
    _bump_version(out)
    return out
