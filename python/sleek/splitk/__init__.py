# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell Split-K GEMM Engine (BF16, FP16 & DeepSeek FP8 Blockwise).

Implements high-occupancy Split-K matrix multiplication for low-M / large-K LLM decode
(``M in 1..64``, ``K in 1024..16384+``) in Unified CuTe DSL Layer-2 AOT with ``0 B``
local-memory stack spills and ``sleek_ptx.fence_lint`` compliance across ``sm_120a``,
``sm_100a``, ``sm_100f``, ``sm_103f``, and Vera Rubin ``sm_107f``:

  - ``SplitKWorkspace``: pre-allocated FP32 partial-sum workspace (``[split_k, M, N]`` for
    ``mode="deterministic"``, or ``[1, M, N]`` / ``partials[0]`` reusable as FP32 accumulation
    buffer for ``mode="tma_reduce"`` with ``out_dtype="bfloat16"`` / ``"float16"``) enabling
    0-allocation ``CUDAGraph`` capture and replay.
  - ``choose_split_k(...)``: deterministic Blackwell SM-saturation heuristic choosing aligned
    ``split_k`` (64-element chunks for BF16/FP16, 128-element chunks for DeepSeek FP8 blockwise).
  - ``splitk_bf16_gemm(...)`` / ``splitk_f16_gemm(...)``: 2-stage ``cp.async``-pipelined,
    XOR-swizzled Blackwell Tensor Core ``warp.MmaF16BF16Op((16, 8, 16))`` Split-K GEMM
    (``tile_m in {16, 64}``, ``BN=64``, ``BK=64``) supporting:
      * ``split_k == 1`` fast path (1 kernel, 0 workspace),
      * ``mode="deterministic"`` (strict ascending ``k_split = 0..split_k-1`` FP32 reduction,
        0-bit deterministic & 3-way bit-exact across RTX 5070 Ti / B200 / B300), and
      * ``mode="tma_reduce"`` (single-kernel 2-D hardware TMA reduce-store via native
        ``CopyReduceBulkTensorTileS2GOp(ReductionKind.ADD)`` + ``fence.proxy.async.shared::cta``;
        0 workspace bytes for ``out_dtype="float32"``).
  - ``splitk_fp8_blockwise_gemm(...)``: DeepSeek ``1x128 x 128x128`` FP8 blockwise Split-K GEMM
    using 2-stage ``cp.async``-pipelined, XOR-swizzled ``warp.MmaFP8Op((16, 8, 32))``
    (``tile_m in {16, 64}``, ``BN=64``, ``BK=128``) with exact per-128-K-block FP32 scale
    promotion, supporting ``split_k == 1``, ``mode="deterministic"``, and ``mode="tma_reduce"``.
  - ``precompile_splitk_kernels(...)`` / ``list_splitk_aot_specs(...)``:
    parallel CPU precompilation and static spill/fence-lint audit helpers.
"""
from __future__ import annotations

import glob
import math
import shutil
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .. import _capture, _dtype, _native, cuda
from .._aot import (
    _AOT_WORKER_POOL,
    AotArtifact,
    CuteAotLauncher,
    compile_cute_factory_aot,
    get_cached_aot_launcher,
    load_aot_cobject,
    precompile_cute_factories,
)
from .._errors import CaptureError
from .._tensor_checks import (
    _allocation_stream as _allocation_stream,
    _bump_version as _bump_version,
    _check_cuda_tensor as _check_cuda_tensor,
    _check_primary_cuda_device as _check_primary_cuda_device,
    _check_same_cuda_device as _check_same_cuda_device,
    _check_writable as _check_writable,
    _cuda_device_index as _cuda_device_index,
    _pick_stream_ref as _pick_stream_ref,
    _ranges_overlap as _ranges_overlap,
    _record_foreign_stream as _record_foreign_stream,
    _tensor_byte_range as _tensor_byte_range,
)
from ..ptx import (
    alloc_like,
    dtype_name,
    resolve_sm_count,
    resolve_stream,
    resolve_target,
    supports_pdl,
)
from ..quant._blockscaled._validation import validate_splitk_reduce_scaled
from ._reduce_cute import (
    _MOD_FILE as _REDUCE_CUTE_FILE,
    _MOD_NAME as _REDUCE_CUTE_MOD,
    list_splitk_reduce_scaled_aot_specs,
    splitk_reduce_scaled_spec,
)

__all__ = [
    "SPLITK_AOT_TARGETS",
    "SplitKWorkspace",
    "choose_split_k",
    "get_splitk_reduce_scaled_kernel",
    "launch_splitk_reduce_scaled",
    "list_splitk_aot_specs",
    "list_splitk_reduce_scaled_aot_specs",
    "list_streamk_aot_specs",
    "precompile_splitk_kernels",
    "splitk_bf16_gemm",
    "splitk_bf16_reference_f64",
    "splitk_f16_gemm",
    "splitk_f16_reference_f64",
    "splitk_fp8_blockwise_gemm",
    "splitk_fp8_blockwise_reference_f64",
    "splitk_reduce_scaled",
    "streamk_bf16_gemm",
    "streamk_f16_gemm",
]

SPLITK_AOT_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100a", "sm_100f", "sm_103a", "sm_103f", "sm_107f")
_CUTE_MOD = "sleek.splitk._cute"
_CUTE_FILE = Path(__file__).resolve().with_name("_cute.py")
_STREAMK_MOD = "sleek.splitk._streamk_cute"
_STREAMK_FILE = Path(__file__).resolve().with_name("_streamk_cute.py")

_MAX_GRID_X = (1 << 31) - 1
_MAX_DIM = (1 << 31) - 1
_MAX_GRID_YZ = 65535
_VALID_MODES = ("deterministic", "tma_reduce")
_VALID_OUT_DTYPES = ("bfloat16", "float16", "float32")
_VALID_BF16_OUT_DTYPES = ("bfloat16", "float32")
_VALID_F16_OUT_DTYPES = ("float16", "float32")
_VALID_DENSE_DTYPES = ("bf16", "f16")
_VALID_TILE_MS = (16, 64)
_VALID_EPILOGUES = ("direct_bf16", "direct_f16", "direct_f32", "partials_f32", "tma_reduce_f32")
_VALID_FP8_EPILOGUES = ("direct_bf16", "direct_f32", "partials_f32", "tma_reduce_f32")
_FP8_VALID_DTYPES = ("float8_e4m3fn", "uint8")


def _build_e4m3fn_lut() -> np.ndarray:
    lut = np.empty(256, dtype=np.float64)
    for bits in range(256):
        sign = -1.0 if (bits & 0x80) else 1.0
        exp = (bits >> 3) & 0x0F
        mant = bits & 0x07
        if exp == 0x0F and mant == 0x07:
            lut[bits] = np.nan
        elif exp == 0:
            lut[bits] = sign * (mant / 8.0) * (2.0**-6)
        else:
            lut[bits] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


_E4M3FN_LUT_F64 = _build_e4m3fn_lut()


# ---------------------------------------------------------------------------
# 1. Hardened Validation & Device Helpers
# ---------------------------------------------------------------------------


def _validate_target(target: str) -> str:
    if not isinstance(target, str):
        raise TypeError(f"target must be a string, got {type(target).__name__}")
    tgt = target.strip()
    if not tgt:
        raise ValueError("target must be a non-empty SM architecture string")
    return tgt


def _resolve_optional_target(target: str | None, *, fallback: str | None = "sm_100f") -> str:
    if target is not None:
        return _validate_target(target)
    return _validate_target(str(resolve_target(None, fallback=fallback)))


def _require_int_dim(val: Any, name: str, fn_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{fn_name}: {name} must be an integer, got {type(val).__name__} ({val!r})")
    return int(val)


def _validate_tile_m(tile_m: Any, fn_name: str) -> int:
    tm = _require_int_dim(tile_m, "tile_m", fn_name)
    if tm not in _VALID_TILE_MS:
        raise ValueError(f"{fn_name}: tile_m must be in {_VALID_TILE_MS}, got {tile_m!r}")
    return tm


def _validate_epilogue(epilogue: str, fn_name: str, *, allowed: tuple[str, ...] = _VALID_EPILOGUES) -> str:
    norm = str(epilogue).strip().lower()
    if norm not in allowed:
        raise ValueError(f"{fn_name}: epilogue must be in {allowed}, got {epilogue!r}")
    return norm


def _validate_mode(mode: Any, fn_name: str) -> str:
    if not isinstance(mode, str):
        raise ValueError(f"{fn_name}: mode must be one of {_VALID_MODES}, got {mode!r}")
    norm = mode.strip().lower()
    if norm not in _VALID_MODES:
        raise ValueError(f"{fn_name}: mode must be one of {_VALID_MODES}, got {mode!r}")
    return norm


def _validate_dense_dtype(dtype: Any, fn_name: str) -> str:
    if not isinstance(dtype, str):
        raise ValueError(f"{fn_name}: dtype must be 'bf16' or 'f16', got {dtype!r}")
    norm = dtype.strip().lower()
    if norm in ("bf16", "bfloat16"):
        return "bf16"
    if norm in ("f16", "fp16", "float16"):
        return "f16"
    raise ValueError(f"{fn_name}: dtype must be 'bf16' or 'f16', got {dtype!r}")


def _validate_out_dtype(
    out_dtype: Any,
    fn_name: str,
    *,
    allowed: tuple[str, ...] = _VALID_OUT_DTYPES,
) -> str:
    norm = dtype_name(out_dtype)
    if norm not in allowed:
        raise TypeError(f"{fn_name}: out_dtype must be in {allowed}, got {norm!r}")
    return norm


def _validate_grid(gx: int, gy: int, gz: int, stage: str, fn_name: str) -> None:
    if gx <= 0 or gy <= 0 or gz <= 0 or gx > _MAX_GRID_X or gy > _MAX_GRID_YZ or gz > _MAX_GRID_YZ:
        raise ValueError(
            f"{fn_name}: {stage} launch grid ({gx}, {gy}, {gz}) exceeds CUDA limits "
            f"({_MAX_GRID_X}, {_MAX_GRID_YZ}, {_MAX_GRID_YZ})"
        )


def _async_zero_f32(buf: Any, num_elems: int, eff_stream: cuda.Stream | None) -> None:
    """Zero ``num_elems`` contiguous FP32 elements asynchronously on ``eff_stream`` (CUDAGraph-safe)."""
    if num_elems <= 0:
        return
    if _capture.depth:
        _capture.keep(buf)
    raw_stream = None if eff_stream is None else int(eff_stream.cuda_stream)
    _native.memset(int(buf.data_ptr()), 0, 4, int(num_elems), stream=raw_stream)
    _bump_version(buf)


# ---------------------------------------------------------------------------
# 2. Zero-Allocation Layer-2 CuTe AOT Launcher & Cache (Scalars + 2D TMA Tensor)
# ---------------------------------------------------------------------------


_RUNNER_LOCK = threading.Lock()
_RUNNER_CACHE: dict[tuple[Any, ...], CuteAotLauncher] = {}


def _get_runner(
    key: tuple[Any, ...],
    qualname: str,
    factory_kwargs: dict[str, Any],
    export_name: str,
    target: str,
    *,
    mod_name: str = _CUTE_MOD,
    mod_file: Path = _CUTE_FILE,
    pdl: bool = False,
    allow_spill: bool = False,
) -> CuteAotLauncher:
    return get_cached_aot_launcher(
        key,
        mod_name,
        qualname,
        factory_kwargs,
        target=target,
        export_name=export_name,
        allow_spill=bool(allow_spill),
        mod_file=mod_file,
        pdl=bool(pdl),
        cache=_RUNNER_CACHE,
        lock=_RUNNER_LOCK,
        compile_fn=compile_cute_factory_aot,
        load_fn=load_aot_cobject,
    )


def _dense_entry_name(dtype: str, tile_m: int, epilogue: str, *, pdl: bool = True) -> str:
    if epilogue == "tma_reduce_f32" or pdl:
        return f"sleek_splitk_{dtype}_m{int(tile_m)}_{epilogue}"
    return f"sleek_splitk_{dtype}_m{int(tile_m)}_{epilogue}_nopdl"


def _fp8_entry_name(tile_m: int, epilogue: str) -> str:
    return f"sleek_splitk_fp8_m{int(tile_m)}_{epilogue}"


def _get_dense_runner(
    target: str,
    dtype: str,
    tile_m: int,
    epilogue: str,
    *,
    pdl: bool = True,
) -> CuteAotLauncher:
    dt_norm = _validate_dense_dtype(dtype, "_get_dense_runner")
    tm = _validate_tile_m(tile_m, "_get_dense_runner")
    epi = _validate_epilogue(epilogue, "_get_dense_runner")
    use_pdl = bool(pdl) and supports_pdl(target) and (epi != "tma_reduce_f32")
    name = _dense_entry_name(dt_norm, tm, epi, pdl=use_pdl)
    return _get_runner(
        ("dense", dt_norm, target, tm, epi, use_pdl),
        "make_splitk_dense_gemm_kernel",
        {"dtype": dt_norm, "tile_m": tm, "epilogue": epi, "include_fence": True, "pdl": use_pdl},
        name,
        target,
        pdl=use_pdl,
    )


def _get_fp8_runner(target: str, tile_m: int, epilogue: str) -> CuteAotLauncher:
    tm = _validate_tile_m(tile_m, "_get_fp8_runner")
    epi = _validate_epilogue(epilogue, "_get_fp8_runner", allowed=_VALID_FP8_EPILOGUES)
    name = _fp8_entry_name(tm, epi)
    return _get_runner(
        ("fp8", target, tm, epi),
        "make_splitk_fp8_blockwise_gemm_kernel",
        {"tile_m": tm, "epilogue": epi, "include_fence": True},
        name,
        target,
    )


def _get_reduce_runner(target: str, out_dtype: str, *, pdl: bool = True) -> CuteAotLauncher:
    norm_out = _validate_out_dtype(out_dtype, "_get_reduce_runner")
    use_pdl = bool(pdl) and supports_pdl(target)
    name = f"sleek_splitk_reduce_{norm_out}{'' if use_pdl else '_nopdl'}"
    return _get_runner(
        ("reduce", target, norm_out, use_pdl),
        "make_splitk_reduce_kernel",
        {"out_dtype": norm_out, "pdl": use_pdl},
        name,
        target,
        pdl=use_pdl,
    )


def _get_f32_to_lowp_runner(target: str, out_dtype: str) -> CuteAotLauncher:
    norm_out = _validate_out_dtype(out_dtype, "_get_f32_to_lowp_runner", allowed=("bfloat16", "float16"))
    tag = "bf16" if norm_out == "bfloat16" else "f16"
    name = f"sleek_splitk_f32_to_{tag}"
    return _get_runner(
        (f"f32_to_{tag}", target),
        "make_f32_to_lowp_kernel",
        {"out_dtype": norm_out},
        name,
        target,
    )


def _get_streamk_runner(target: str, dtype: str, tile_m: int) -> CuteAotLauncher:
    dt_norm = _validate_dense_dtype(dtype, "_get_streamk_runner")
    tm = _validate_tile_m(tile_m, "_get_streamk_runner")
    name = f"sleek_streamk_{dt_norm}_m{tm}"
    return _get_runner(
        ("streamk", dt_norm, target, tm),
        "make_streamk_dense_gemm_kernel",
        {"dtype": dt_norm, "tile_m": tm},
        name,
        target,
        mod_name=_STREAMK_MOD,
        mod_file=_STREAMK_FILE,
    )


def list_streamk_aot_specs(
    target: str,
    *,
    precisions: Sequence[str] = ("bf16", "f16"),
    tile_ms: Sequence[int] = (16, 64),
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return Layer-2 CuTe AOT factory specs for Stream-K BF16/FP16 GEMM kernels on ``target``."""
    tgt = _validate_target(target)
    norm_tms = tuple(_validate_tile_m(tm, "list_streamk_aot_specs") for tm in tile_ms)
    specs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_p in precisions:
        dt_norm = _validate_dense_dtype(raw_p, "list_streamk_aot_specs")
        if dt_norm in seen:
            continue
        seen.add(dt_norm)
        for tm in norm_tms:
            sp: dict[str, Any] = {
                "mod_name": _STREAMK_MOD,
                "qualname": "make_streamk_dense_gemm_kernel",
                "factory_kwargs": {"dtype": dt_norm, "tile_m": tm},
                "target": tgt,
                "name": f"sleek_streamk_{dt_norm}_m{tm}",
                "allow_spill": False,
                "mod_file": _STREAMK_FILE,
            }
            if cache_dir is not None:
                sp["cache_dir"] = cache_dir
            specs.append(sp)
    return specs


_SPLITK_REDUCE_EXPECTED_PARAMS: tuple[str, ...] = ("uint64_t",) * 4 + ("uint32_t",) * 2 + ("int32_t", "cudaStream_t")
_SPLITK_REDUCE_ROWSA_EXPECTED_PARAMS: tuple[str, ...] = (
    ("uint64_t",) * 4 + ("uint32_t",) * 3 + ("int32_t", "cudaStream_t")
)


def _param_type_tuple(params: Any) -> tuple[str, ...]:
    out: list[str] = []
    for raw in params:
        toks = str(raw).strip().split()
        out.append(" ".join(toks[:-1]) if len(toks) > 1 else toks[0])
    return tuple(out)


def _verify_param_types(cobj: Any, expected_param_types: tuple[str, ...], export_name: str) -> None:
    got = _param_type_tuple(cobj.params)
    if got != expected_param_types:
        raise RuntimeError(
            f"CuTe AOT ABI mismatch for {export_name!r}: expected param types {expected_param_types!r}, got {got!r}"
        )


def get_splitk_reduce_scaled_kernel(
    target: str | None = None,
    *,
    dt_out: str = "float32",
    accum: bool = False,
    pdl: bool = True,
    per_row_sa: bool = False,
    allow_spill: bool = False,
) -> CuteAotLauncher:
    """Return cached :class:`CuteAotLauncher` for vectorized scaled Split-K partial reduction."""
    tgt = _resolve_optional_target(target)
    pr = bool(per_row_sa)
    kw, name = splitk_reduce_scaled_spec(tgt, dt_out=dt_out, accum=accum, pdl=pdl, per_row_sa=pr)
    sp = bool(allow_spill)
    dev_id = int(_native.primary_device_ordinal())
    runner = _get_runner(
        ("reduce_scaled", dev_id, tgt, kw["dt_out"], kw["accum"], kw["pdl"], pr, sp),
        "make_splitk_reduce_scaled_kernel",
        kw,
        name,
        tgt,
        mod_name=_REDUCE_CUTE_MOD,
        mod_file=_REDUCE_CUTE_FILE,
        pdl=kw["pdl"],
        allow_spill=sp,
    )
    expected = _SPLITK_REDUCE_ROWSA_EXPECTED_PARAMS if pr else _SPLITK_REDUCE_EXPECTED_PARAMS
    _verify_param_types(runner._cobj, expected, name)
    return runner


def _check_primary_if_device(items: list[tuple[str, Any]], fn_name: str) -> None:
    with_dev = [(nm, t) for nm, t in items if t is not None and getattr(t, "device", None) is not None]
    if with_dev:
        dev_idx = _check_same_cuda_device(with_dev, fn_name)
        _check_primary_cuda_device(dev_idx, fn_name)


def launch_splitk_reduce_scaled(
    partials_f32: Any,
    out: Any,
    s_a: Any,
    s_b: Any,
    split_k: int,
    numel: int,
    *,
    dt_out: str = "float32",
    accum: bool = False,
    per_row_sa: bool = False,
    row_cols: int | None = None,
    nk: Any | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch vectorized ``v4.f32`` Split-K reducer fusing on-device ``* (sa * s_b[0])`` -> ``out``."""
    pr = bool(per_row_sa)
    sk, n_el, gx = validate_splitk_reduce_scaled(
        partials_f32,
        out,
        s_a,
        s_b,
        split_k=split_k,
        numel=numel,
        dt_out=dt_out,
        per_row_sa=pr,
        row_cols=row_cols,
        capturing=(_capture.depth > 0),
    )
    if n_el == 0:
        return
    if out is None:
        raise ValueError("launch_splitk_reduce_scaled: 'out' must not be None when numel > 0")
    live_items = [("partials_f32", partials_f32), ("out", out), ("s_a", s_a), ("s_b", s_b)]
    _check_primary_if_device(live_items, "launch_splitk_reduce_scaled")
    stream_ref = _pick_stream_ref(live_items)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    if nk is None:
        nk = get_splitk_reduce_scaled_kernel(target, dt_out=dt_out, accum=accum, pdl=pdl, per_row_sa=pr)
    elif hasattr(nk, "_cobj") and hasattr(nk._cobj, "params"):
        expected = _SPLITK_REDUCE_ROWSA_EXPECTED_PARAMS if pr else _SPLITK_REDUCE_EXPECTED_PARAMS
        _verify_param_types(nk._cobj, expected, str(getattr(nk, "name", "splitk_reduce_scaled")))
    if pr:
        assert row_cols is not None
        nk.call(
            int(partials_f32.data_ptr()),
            int(out.data_ptr()),
            int(s_a.data_ptr()),
            int(s_b.data_ptr()),
            sk,
            n_el,
            int(row_cols),
            gx,
            stream=eff_stream,
            ref=stream_ref,
            keep_tensors=(partials_f32, out, s_a, s_b),
        )
    else:
        nk.call(
            int(partials_f32.data_ptr()),
            int(out.data_ptr()),
            int(s_a.data_ptr()),
            int(s_b.data_ptr()),
            sk,
            n_el,
            gx,
            stream=eff_stream,
            ref=stream_ref,
            keep_tensors=(partials_f32, out, s_a, s_b),
        )
    _bump_version(out)


def splitk_reduce_scaled(
    partials_f32: Any,
    s_a: Any,
    s_b: Any,
    *,
    out: Any = None,
    out_dtype: str = "float32",
    accum: bool = False,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
):
    """Reduce ``partials_f32: [split_k, ...]`` in ascending order and fuse ``* (sa * s_b[0])`` -> ``out``.

    Dispatches scalar ``s_a[0]`` when ``s_a.numel() == 1`` and per-row ``s_a[row]`` when
    ``s_a.numel() > 1`` (requiring ``len(out_shape) >= 2``, ``M = prod(out_shape[:-1])``,
    ``N = out_shape[-1]``, and ``s_a.shape in ((M,), (M, 1))``).
    """
    fn = "splitk_reduce_scaled"
    if not hasattr(partials_f32, "shape") or len(partials_f32.shape) < 2:
        raise ValueError(
            f"{fn}: partials_f32 must have rank >= 2 [split_k, ...], got {getattr(partials_f32, 'shape', None)!r}"
        )
    split_k = _require_int_dim(partials_f32.shape[0], "split_k", fn)
    out_shape = tuple(_require_int_dim(d, f"partials_f32.shape[{i + 1}]", fn) for i, d in enumerate(partials_f32.shape[1:]))
    numel = math.prod(out_shape) if out_shape else 0
    norm_out = _validate_out_dtype(out_dtype if out is None else out, fn)
    if bool(accum) and out is None:
        raise ValueError(f"{fn}: accum=True requires a pre-allocated 'out' tensor")

    if callable(getattr(s_a, "numel", None)):
        sa_numel = int(s_a.numel())
    elif hasattr(s_a, "shape"):
        sa_numel = math.prod(int(d) for d in s_a.shape) if len(s_a.shape) > 0 else 1
    else:
        sa_numel = 1
    per_row_sa = sa_numel > 1
    row_cols: int | None = None
    if per_row_sa:
        if len(out_shape) < 2:
            raise ValueError(
                f"{fn}: per-row s_a (numel={sa_numel}) requires partials_f32 rank >= 3 "
                f"([split_k, ..., N]), got shape {tuple(partials_f32.shape)}"
            )
        m_rows = math.prod(out_shape[:-1])
        row_cols = out_shape[-1]
        if hasattr(s_a, "shape"):
            sa_shape = tuple(int(d) for d in s_a.shape)
            if sa_shape not in ((m_rows,), (m_rows, 1)):
                raise ValueError(
                    f"{fn}: per-row s_a shape {sa_shape} must be {(m_rows,)} or {(m_rows, 1)} "
                    f"for output shape {out_shape}"
                )

    validate_splitk_reduce_scaled(
        partials_f32,
        out,
        s_a,
        s_b,
        split_k=split_k,
        numel=numel,
        dt_out=norm_out,
        per_row_sa=per_row_sa,
        row_cols=row_cols,
        capturing=(_capture.depth > 0),
    )
    live_items = [("partials_f32", partials_f32), ("out", out), ("s_a", s_a), ("s_b", s_b)]
    _check_primary_if_device(live_items, fn)
    eff_target = _resolve_optional_target(target)
    stream_ref = _pick_stream_ref(live_items)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    if out is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
            out = alloc_like(stream_ref, out_shape, dtype=norm_out)
            _record_foreign_stream(out, foreign_ext)
    if numel == 0:
        return out
    launch_splitk_reduce_scaled(
        partials_f32,
        out,
        s_a,
        s_b,
        split_k,
        numel,
        dt_out=norm_out,
        accum=accum,
        per_row_sa=per_row_sa,
        row_cols=row_cols,
        target=eff_target,
        stream=eff_stream,
        pdl=pdl,
    )
    return out


# ---------------------------------------------------------------------------
# 3. CPU Precompilation & Negative Fence-Lint Control Helpers
# ---------------------------------------------------------------------------


def list_splitk_aot_specs(
    target: str,
    *,
    precisions: Sequence[str] = ("bf16", "f16", "fp8"),
    tile_ms: Sequence[int] = (16, 64),
    epilogues: Sequence[str] | None = None,
    include_aux: bool = True,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return Layer-2 CuTe AOT factory specs for ``sleek.splitk`` kernels on ``target``."""
    tgt = _validate_target(target)
    norm_tms = tuple(_validate_tile_m(tm, "list_splitk_aot_specs") for tm in tile_ms)
    norm_precs: list[str] = []
    for raw_p in precisions:
        p = str(raw_p).strip().lower()
        if p in ("bf16", "bfloat16"):
            p = "bf16"
        elif p in ("f16", "fp16", "float16"):
            p = "f16"
        elif p in ("fp8", "float8_e4m3fn", "e4m3", "fp8_blockwise"):
            p = "fp8"
        else:
            raise ValueError(f"list_splitk_aot_specs: unsupported precision {raw_p!r}")
        if p not in norm_precs:
            norm_precs.append(p)

    specs: list[dict[str, Any]] = []
    eff_pdl = bool(pdl) and supports_pdl(tgt)

    def _add(qualname: str, fk: dict[str, Any], name: str) -> None:
        sp: dict[str, Any] = {
            "mod_name": _CUTE_MOD,
            "qualname": qualname,
            "factory_kwargs": fk,
            "target": tgt,
            "name": name,
            "allow_spill": False,
            "mod_file": _CUTE_FILE,
        }
        if cache_dir is not None:
            sp["cache_dir"] = cache_dir
        specs.append(sp)

    for prec in norm_precs:
        if prec == "bf16":
            epis = (
                tuple(_validate_epilogue(e, "list_splitk_aot_specs") for e in epilogues)
                if epilogues is not None
                else ("direct_bf16", "direct_f32", "partials_f32", "tma_reduce_f32")
            )
            for tm in norm_tms:
                for epi in epis:
                    epi_pdl = eff_pdl and (epi != "tma_reduce_f32")
                    _add(
                        "make_splitk_dense_gemm_kernel",
                        {"dtype": "bf16", "tile_m": tm, "epilogue": epi, "include_fence": True, "pdl": epi_pdl},
                        _dense_entry_name("bf16", tm, epi, pdl=epi_pdl),
                    )
        elif prec == "f16":
            epis = (
                tuple(_validate_epilogue(e, "list_splitk_aot_specs") for e in epilogues)
                if epilogues is not None
                else ("direct_f16", "direct_f32", "partials_f32", "tma_reduce_f32")
            )
            for tm in norm_tms:
                for epi in epis:
                    epi_pdl = eff_pdl and (epi != "tma_reduce_f32")
                    _add(
                        "make_splitk_dense_gemm_kernel",
                        {"dtype": "f16", "tile_m": tm, "epilogue": epi, "include_fence": True, "pdl": epi_pdl},
                        _dense_entry_name("f16", tm, epi, pdl=epi_pdl),
                    )
        else:
            epis = (
                tuple(_validate_epilogue(e, "list_splitk_aot_specs", allowed=_VALID_FP8_EPILOGUES) for e in epilogues)
                if epilogues is not None
                else ("direct_bf16", "direct_f32", "partials_f32", "tma_reduce_f32")
            )
            for tm in norm_tms:
                for epi in epis:
                    _add(
                        "make_splitk_fp8_blockwise_gemm_kernel",
                        {"tile_m": tm, "epilogue": epi, "include_fence": True},
                        _fp8_entry_name(tm, epi),
                    )

    if include_aux:
        red_dts: list[str] = []
        cvt_dts: list[str] = []
        if "bf16" in norm_precs or "fp8" in norm_precs:
            red_dts.append("bfloat16")
            cvt_dts.append("bfloat16")
        if "f16" in norm_precs:
            red_dts.append("float16")
            cvt_dts.append("float16")
        if norm_precs:
            red_dts.append("float32")
        for rdt in red_dts:
            _add(
                "make_splitk_reduce_kernel",
                {"out_dtype": rdt, "pdl": eff_pdl},
                f"sleek_splitk_reduce_{rdt}{'' if eff_pdl else '_nopdl'}",
            )
        for cdt in cvt_dts:
            tag = "bf16" if cdt == "bfloat16" else "f16"
            _add("make_f32_to_lowp_kernel", {"out_dtype": cdt}, f"sleek_splitk_f32_to_{tag}")

    return specs


def precompile_splitk_kernels(
    target: str | None = None,
    *,
    precisions: Sequence[str] = ("bf16", "f16", "fp8"),
    tile_ms: Sequence[int] = (16, 64),
    epilogues: Sequence[str] | None = None,
    include_aux: bool = True,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
    max_workers: int | None = None,
) -> list[AotArtifact]:
    """Precompile ``sleek.splitk`` CuTe DSL kernels on CPU and audit 0 B spills & fence_lint."""
    eff_target = _resolve_optional_target(target)
    specs = list_splitk_aot_specs(
        eff_target,
        precisions=precisions,
        tile_ms=tile_ms,
        epilogues=epilogues,
        include_aux=include_aux,
        pdl=pdl,
        cache_dir=cache_dir,
    )
    return precompile_cute_factories(specs, max_workers=max_workers)


def _compile_unfenced_control_ptx(
    target: str,
    *,
    precision: str = "bf16",
    tile_m: int = 16,
) -> str:
    """Compile real CuTe DSL ``tma_reduce_f32`` PTX with ``include_fence=False`` for negative fence-lint controls."""
    tgt = _validate_target(target)
    tm = _validate_tile_m(tile_m, "_compile_unfenced_control_ptx")
    p = str(precision).strip().lower()
    if p in ("bf16", "bfloat16"):
        qualname = "make_splitk_dense_gemm_kernel"
        fk = {"dtype": "bf16", "tile_m": tm, "epilogue": "tma_reduce_f32", "include_fence": False}
        export_name = f"sleek_splitk_bf16_m{tm}_tma_unfenced_ctl"
    elif p in ("f16", "fp16", "float16"):
        qualname = "make_splitk_dense_gemm_kernel"
        fk = {"dtype": "f16", "tile_m": tm, "epilogue": "tma_reduce_f32", "include_fence": False}
        export_name = f"sleek_splitk_f16_m{tm}_tma_unfenced_ctl"
    elif p in ("fp8", "float8_e4m3fn", "e4m3", "fp8_blockwise"):
        qualname = "make_splitk_fp8_blockwise_gemm_kernel"
        fk = {"tile_m": tm, "epilogue": "tma_reduce_f32", "include_fence": False}
        export_name = f"sleek_splitk_fp8_m{tm}_tma_unfenced_ctl"
    else:
        raise ValueError(f"_compile_unfenced_control_ptx: unsupported precision {precision!r}")

    stage = Path(tempfile.mkdtemp(prefix=f"sleek_splitk_ctl_{tgt}_"))
    try:
        task = {
            "kind": "cute_factory",
            "tag": export_name,
            "mod_name": _CUTE_MOD,
            "qualname": qualname,
            "factory_kwargs": fk,
            "target": tgt,
            "out_dir": str(stage),
            "export_name": export_name,
            "control": True,
            "mod_file": str(_CUTE_FILE),
            "frontend_next": True,
        }
        _AOT_WORKER_POOL.submit(tgt, task)
        ptx_files = sorted(glob.glob(str(stage / f"{export_name}.ctl.ptx" / "*.ptx")))
        if not ptx_files:
            raise RuntimeError(f"_compile_unfenced_control_ptx: no PTX produced for {export_name} ({tgt})")
        return "\n\n".join(Path(pf).read_text(encoding="utf-8", errors="replace") for pf in ptx_files)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


# ---------------------------------------------------------------------------
# 4. Split-K Workspace & SM-Saturation Heuristic
# ---------------------------------------------------------------------------


def _choose_tile_m(M: int, *, batch_invariant: bool = False) -> int:
    """Select tile_m; locks ``tile_m=64`` independent of ``M`` when ``batch_invariant=True``."""
    if batch_invariant:
        return 64
    return 16 if M <= 16 else 64


def choose_split_k(
    M: int,
    N: int,
    K: int,
    *,
    precision: str = "bf16",
    target: str | None = None,
    max_split_k: int = 16,
    batch_invariant: bool = False,
) -> int:
    """Choose a deterministic Split-K factor saturating Blackwell SMs for ``[M, K] @ [N, K]^T``.

    Ensures every split processes at least 1 aligned K-block (``64`` elements for BF16/FP16,
    ``128`` for DeepSeek FP8 blockwise) and never exceeds ``min(K // step, max_split_k)``.

    When ``batch_invariant=True``, locks ``(tile_m=64, split_k)`` strictly as a deterministic
    function of ``(N, K, precision, target, max_split_k)`` independent of batch size ``M`` so
    varying ``M`` never alters K-reduction boundaries or floating-point rounding.
    """
    fn = "choose_split_k"
    m = _require_int_dim(M, "M", fn)
    n = _require_int_dim(N, "N", fn)
    k = _require_int_dim(K, "K", fn)
    max_sk = _require_int_dim(max_split_k, "max_split_k", fn)
    if m <= 0 or n <= 0 or k <= 0:
        raise ValueError(f"{fn}: M, N, K must all be >= 1, got {(m, n, k)}")
    if m > _MAX_DIM or n > _MAX_DIM or k > _MAX_DIM:
        raise ValueError(f"{fn}: M, N, K must be <= {_MAX_DIM}, got {(m, n, k)}")
    if max_sk <= 0 or max_sk > _MAX_GRID_YZ:
        raise ValueError(f"{fn}: max_split_k must be in 1..{_MAX_GRID_YZ}, got {max_sk}")

    prec = str(precision).strip().lower()
    if prec in ("bf16", "bfloat16", "f16", "fp16", "float16"):
        k_step = 64
    elif prec in ("fp8", "float8_e4m3fn", "e4m3", "fp8_blockwise"):
        k_step = 128
    else:
        raise ValueError(f"{fn}: precision must be 'bf16', 'f16', or 'fp8', got {precision!r}")
    if (k % k_step) != 0:
        raise ValueError(f"{fn}: K={k} must be divisible by {k_step} for precision={precision!r}")

    k_blocks = k // k_step
    eff_target = _resolve_optional_target(target, fallback="sm_100f")
    sm_count = resolve_sm_count(eff_target)

    bi = bool(batch_invariant)
    tile_m = _choose_tile_m(m, batch_invariant=bi)
    tile_n = 64
    n_tiles = (n + tile_n - 1) // tile_n
    m_tiles_est = 1 if bi else ((m + tile_m - 1) // tile_m)
    base_ctas = m_tiles_est * n_tiles

    min_blocks_per_split = 4
    max_by_k = max(1, k_blocks // min_blocks_per_split)
    upper = min(max_sk, k_blocks, max_by_k)
    if upper <= 1:
        return 1

    wave_mult = 4 if tile_m == 16 else 2
    target_ctas = sm_count * wave_mult
    if base_ctas >= target_ctas:
        return 1

    raw_want = (target_ctas + base_ctas - 1) // base_ctas
    want = max(1, min(raw_want, upper))
    pow2_lo = 1 << (want.bit_length() - 1)
    min_sat = sm_count * 3 if tile_m == 16 else (sm_count * 3) // 2
    if pow2_lo < want and pow2_lo * base_ctas >= min_sat:
        want = pow2_lo
    return int(want)


def _resolve_split_k(
    split_k: str | int,
    M: int,
    N: int,
    K: int,
    *,
    precision: str,
    target: str,
    fn_name: str,
    batch_invariant: bool = False,
) -> int:
    k_step = 64 if precision in ("bf16", "f16") else 128
    k_blocks = K // k_step
    if isinstance(split_k, str):
        if split_k.strip().lower() != "auto":
            raise ValueError(f"{fn_name}: split_k must be 'auto' or an integer >= 1, got {split_k!r}")
        return choose_split_k(M, N, K, precision=precision, target=target, batch_invariant=batch_invariant)
    sk = _require_int_dim(split_k, "split_k", fn_name)
    if sk <= 0 or sk > _MAX_GRID_YZ:
        raise ValueError(f"{fn_name}: split_k must be in 1..{_MAX_GRID_YZ}, got {sk}")
    if sk > k_blocks:
        raise ValueError(
            f"{fn_name}: split_k={sk} exceeds available K-blocks ({k_blocks} = K//{k_step}); "
            f"use split_k <= {k_blocks} or split_k='auto'"
        )
    return sk


class SplitKWorkspace:
    """Pre-allocated FP32 partial-sum workspace for zero-allocation Split-K GEMMs.

    Holds a contiguous 3-D FP32 buffer ``partials: [split_k, M, N]``:
      - Used directly by ``mode="deterministic"`` to accumulate ``split_k`` independent partials.
      - Reusable (via ``partials[0]``, or allocated with ``split_k=1``) as the ``[M, N]`` FP32
        accumulation buffer for ``mode="tma_reduce"`` with ``out_dtype="bfloat16"`` / ``"float16"``.
    """

    def __init__(self, *, M: int, N: int, split_k: int, partials: Any) -> None:
        m = _require_int_dim(M, "M", "SplitKWorkspace")
        n = _require_int_dim(N, "N", "SplitKWorkspace")
        sk = _require_int_dim(split_k, "split_k", "SplitKWorkspace")
        if m <= 0 or n <= 0 or sk <= 0:
            raise ValueError(f"SplitKWorkspace: M, N, split_k must all be >= 1, got {(m, n, sk)}")
        self.M = m
        self.N = n
        self.split_k = sk
        self.partials = partials
        self.validate(m, n, sk)

    @classmethod
    def allocate(
        cls,
        M: int,
        N: int,
        split_k: int,
        *,
        ref: Any = None,
    ) -> SplitKWorkspace:
        """Allocate a fresh ``SplitKWorkspace`` matching ``ref``'s framework (or ``sleek.Tensor`` if ``ref=None``)."""
        if _capture.depth:
            raise CaptureError(
                "SplitKWorkspace.allocate: cannot allocate workspace buffers during CUDA Graph capture; "
                "pre-allocate SplitKWorkspace outside sleek.cuda.graph(...)"
            )
        m = _require_int_dim(M, "M", "SplitKWorkspace.allocate")
        n = _require_int_dim(N, "N", "SplitKWorkspace.allocate")
        sk = _require_int_dim(split_k, "split_k", "SplitKWorkspace.allocate")
        if m <= 0 or n <= 0 or sk <= 0:
            raise ValueError(f"SplitKWorkspace.allocate: M, N, split_k must all be >= 1, got {(m, n, sk)}")
        if ref is None:
            from .._tensor import empty as _empty

            buf = _empty((sk, m, n), dtype=_dtype.float32, device="cuda")
        else:
            if not getattr(ref, "is_cuda", False):
                raise TypeError("SplitKWorkspace.allocate: ref tensor must live on CUDA")
            buf = alloc_like(ref, (sk, m, n), dtype="float32")
        return cls(M=m, N=n, split_k=sk, partials=buf)

    def validate(self, M: int, N: int, split_k: int, *, ref: Any = None) -> None:
        """Validate shape capacity, FP32 dtype, CUDA residency, device match, writability, and 16B alignment."""
        fn = "SplitKWorkspace.validate"
        m = _require_int_dim(M, "M", fn)
        n = _require_int_dim(N, "N", fn)
        sk = _require_int_dim(split_k, "split_k", fn)
        if m <= 0 or n <= 0 or sk <= 0:
            raise ValueError(f"{fn}: M, N, split_k must all be >= 1, got {(m, n, sk)}")
        if m > _MAX_DIM or n > _MAX_DIM:
            raise ValueError(f"{fn}: M, N must be <= {_MAX_DIM}, got {(m, n)}")
        _check_cuda_tensor("workspace.partials", self.partials, ("float32",), fn)
        _check_writable("workspace.partials", self.partials, fn)
        got_shape = tuple(int(v) for v in self.partials.shape)
        if len(got_shape) != 3 or got_shape[1] != m or got_shape[2] != n or got_shape[0] < sk:
            raise ValueError(
                f"{fn}: workspace.partials shape {got_shape} incompatible with required (>= {sk}, {m}, {n})"
            )
        if (int(self.partials.data_ptr()) % 16) != 0:
            raise ValueError(f"{fn}: workspace.partials pointer must be 16-byte aligned")
        if ref is not None:
            if not getattr(ref, "is_cuda", False):
                raise TypeError(f"{fn}: ref must live on CUDA")
            if hasattr(ref, "is_contiguous") and not ref.is_contiguous():
                raise ValueError(f"{fn}: ref must be contiguous")
            _check_same_cuda_device([("ref", ref), ("workspace.partials", self.partials)], fn)
            if _ranges_overlap(self.partials, ref):
                raise ValueError(f"{fn}: workspace.partials must not alias or overlap ref in memory")

    @property
    def nbytes(self) -> int:
        return int(self.partials.numel()) * int(self.partials.element_size())

    def explain(self) -> str:
        mib = self.nbytes / float(1 << 20)
        return f"SplitKWorkspace(split_k={self.split_k}, M={self.M}, N={self.N}, vram={mib:.2f} MiB)"

    def __repr__(self) -> str:
        return self.explain()


# ---------------------------------------------------------------------------
# 5. Public Runtime Entry Points (BF16, FP16 & DeepSeek FP8 Blockwise Split-K GEMM)
# ---------------------------------------------------------------------------


def _prepare_out_and_workspace(
    *,
    M: int,
    N: int,
    sk: int,
    mode: str,
    out_dtype: Any,
    out: Any,
    workspace: SplitKWorkspace | None,
    read_inputs: list[tuple[str, Any]],
    alloc_ref: Any,
    eff_stream: cuda.Stream | None,
    fn_name: str,
    allowed_out_dtypes: tuple[str, ...] = _VALID_BF16_OUT_DTYPES,
    default_out_dtype: str = "bfloat16",
) -> tuple[Any, SplitKWorkspace | None, str]:
    """Validate shapes, devices, alignment, aliasing, and capture guards; allocate missing buffers on ``eff_stream``."""
    req_out = _validate_out_dtype(out_dtype, fn_name, allowed=allowed_out_dtypes) if out_dtype is not None else None
    if out is not None:
        if len(out.shape) != 2 or tuple(int(v) for v in out.shape) != (M, N):
            raise ValueError(f"{fn_name}: out shape {tuple(out.shape)} != expected {(M, N)}")
        norm_out = _validate_out_dtype(out, fn_name, allowed=allowed_out_dtypes)
        if req_out is not None and norm_out != req_out:
            raise ValueError(
                f"{fn_name}: out dtype {norm_out!r} conflicts with explicit out_dtype={req_out!r}"
            )
        _check_cuda_tensor("out", out, (norm_out,), fn_name)
        _check_writable("out", out, fn_name)
        req_align = (16 if norm_out == "float32" else 8) if sk > 1 else (8 if norm_out == "float32" else 4)
        if (int(out.data_ptr()) % req_align) != 0:
            raise ValueError(f"{fn_name}: out pointer must be {req_align}-byte aligned")
    else:
        norm_out = default_out_dtype if req_out is None else req_out

    need_ws_slices = 0
    if sk > 1:
        if mode == "deterministic":
            need_ws_slices = sk
        elif norm_out in ("bfloat16", "float16"):
            need_ws_slices = 1

    if workspace is not None:
        if not isinstance(workspace, SplitKWorkspace):
            raise TypeError(f"{fn_name}: workspace must be a SplitKWorkspace, got {type(workspace).__name__}")
        workspace.validate(M, N, max(1, need_ws_slices))

    provided_written: list[tuple[str, Any]] = []
    if out is not None:
        provided_written.append(("out", out))
    if workspace is not None:
        provided_written.append(("workspace.partials", workspace.partials))

    dev_idx = _check_same_cuda_device([*read_inputs, *provided_written], fn_name)
    _check_primary_cuda_device(dev_idx, fn_name)

    for i in range(len(provided_written)):
        wn1, wb1 = provided_written[i]
        for j in range(i + 1, len(provided_written)):
            wn2, wb2 = provided_written[j]
            if _ranges_overlap(wb1, wb2):
                raise ValueError(f"{fn_name}: {wn1} and {wn2} must not alias or overlap in memory")
        for rn, rb in read_inputs:
            if _ranges_overlap(wb1, rb):
                raise ValueError(f"{fn_name}: {wn1} must not alias or overlap {rn} in memory")

    need_alloc_out = out is None
    need_alloc_ws = need_ws_slices > 0 and workspace is None
    if need_alloc_out or need_alloc_ws:
        if _capture.depth:
            which = "'out'" if need_alloc_out else "'workspace'"
            raise CaptureError(f"{fn_name}: {which} must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(alloc_ref, eff_stream) as foreign_ext:
            if need_alloc_out:
                out = alloc_like(alloc_ref, (M, N), dtype=norm_out)
                if foreign_ext is not None and hasattr(out, "record_stream"):
                    out.record_stream(foreign_ext)
            if need_alloc_ws:
                workspace = SplitKWorkspace.allocate(M, N, need_ws_slices, ref=alloc_ref)
                if foreign_ext is not None and hasattr(workspace.partials, "record_stream"):
                    workspace.partials.record_stream(foreign_ext)

    return out, workspace, norm_out


def _splitk_dense_gemm_impl(
    a: Any,
    b: Any,
    *,
    in_dtype: str,
    fn_name: str,
    split_k: str | int = "auto",
    mode: str = "deterministic",
    out_dtype: str | None = None,
    out: Any = None,
    workspace: SplitKWorkspace | None = None,
    target: str | None = None,
    stream: Any = None,
    batch_invariant: bool = False,
    pdl: bool = True,
):
    fn = fn_name
    is_f16 = in_dtype == "float16"
    prec = "f16" if is_f16 else "bf16"
    allowed_out = _VALID_F16_OUT_DTYPES if is_f16 else _VALID_BF16_OUT_DTYPES
    if len(a.shape) != 2 or len(b.shape) != 2:
        raise ValueError(f"{fn}: expects 2-D a [M, K] and b [N, K], got a={tuple(a.shape)}, b={tuple(b.shape)}")
    M, K = (int(v) for v in a.shape)
    N, Kb = (int(v) for v in b.shape)
    if M <= 0 or N <= 0 or K <= 0 or K != Kb:
        raise ValueError(f"{fn}: shape mismatch a={(M, K)}, b={(N, Kb)}")
    if M > _MAX_DIM or N > _MAX_DIM or K > _MAX_DIM:
        raise ValueError(f"{fn}: M, N, K must be <= {_MAX_DIM}, got {(M, N, K)}")
    if (N % 16) != 0:
        raise ValueError(f"{fn}: N must be divisible by 16, got N={N}")
    if (K % 64) != 0:
        raise ValueError(f"{fn}: K must be divisible by 64, got K={K}")

    eff_mode = _validate_mode(mode, fn)
    bi = bool(batch_invariant)
    if bi and eff_mode != "deterministic":
        raise ValueError(
            f"{fn}: batch_invariant=True requires mode='deterministic' (got mode={mode!r}); "
            "hardware TMA reduce-store is non-deterministic across K-splits"
        )
    _check_cuda_tensor("a", a, (in_dtype,), fn)
    _check_cuda_tensor("b", b, (in_dtype,), fn)
    if (int(a.data_ptr()) % 16) != 0 or (int(b.data_ptr()) % 16) != 0:
        raise ValueError(f"{fn}: a and b pointers must be 16-byte aligned")

    eff_target = _resolve_optional_target(target)
    sk = _resolve_split_k(split_k, M, N, K, precision=prec, target=eff_target, fn_name=fn, batch_invariant=bi)
    tile_m = _choose_tile_m(M, batch_invariant=bi)
    m_tiles = (M + tile_m - 1) // tile_m
    n_tiles = (N + 63) // 64
    k_blocks = K // 64
    _validate_grid(m_tiles, n_tiles, sk, "gemm", fn)

    mn = M * N
    red_blocks = ((mn // 4) + 255) // 256
    if sk > 1:
        _validate_grid(red_blocks, 1, 1, "epilogue", fn)

    read_inputs = [("a", a), ("b", b)]
    in_dev = _check_same_cuda_device(read_inputs, fn)
    _check_primary_cuda_device(in_dev, fn)
    alloc_ref = _pick_stream_ref(read_inputs)
    ws_part = workspace.partials if isinstance(workspace, SplitKWorkspace) else None
    stream_ref = _pick_stream_ref([*read_inputs, ("out", out), ("workspace.partials", ws_part)])
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)

    out, workspace, norm_out = _prepare_out_and_workspace(
        M=M,
        N=N,
        sk=sk,
        mode=eff_mode,
        out_dtype=out_dtype,
        out=out,
        workspace=workspace,
        read_inputs=read_inputs,
        alloc_ref=alloc_ref,
        eff_stream=eff_stream,
        fn_name=fn,
        allowed_out_dtypes=allowed_out,
        default_out_dtype=in_dtype,
    )

    if sk == 1:
        epi = "direct_bf16" if norm_out == "bfloat16" else ("direct_f16" if norm_out == "float16" else "direct_f32")
        runner = _get_dense_runner(eff_target, prec, tile_m, epi, pdl=pdl)
        runner.call(
            int(a.data_ptr()),
            int(b.data_ptr()),
            int(out.data_ptr()),
            int(M),
            int(N),
            int(K),
            int(k_blocks),
            1,
            int(m_tiles),
            int(n_tiles),
            1,
            stream=eff_stream,
            ref=stream_ref,
            keep_tensors=(a, b, out),
        )
        _bump_version(out)
        return out

    if eff_mode == "deterministic":
        assert workspace is not None
        r_gemm = _get_dense_runner(eff_target, prec, tile_m, "partials_f32", pdl=pdl)
        r_red = _get_reduce_runner(eff_target, norm_out, pdl=pdl)
        r_gemm.call(
            int(a.data_ptr()),
            int(b.data_ptr()),
            int(workspace.partials.data_ptr()),
            int(M),
            int(N),
            int(K),
            int(k_blocks),
            int(sk),
            int(m_tiles),
            int(n_tiles),
            int(sk),
            stream=eff_stream,
            ref=stream_ref,
            keep_tensors=(a, b, workspace.partials),
        )
        r_red.call(
            int(workspace.partials.data_ptr()),
            int(out.data_ptr()),
            int(mn),
            int(sk),
            int(red_blocks),
            stream=eff_stream,
            ref=stream_ref,
            keep_tensors=(workspace.partials, out),
        )
        _bump_version(workspace.partials)
        _bump_version(out)
        return out

    # mode == "tma_reduce": single-kernel native CuTe 2-D TMA reduce-store
    r_tma = _get_dense_runner(eff_target, prec, tile_m, "tma_reduce_f32")
    r_cvt = _get_f32_to_lowp_runner(eff_target, norm_out) if norm_out in ("bfloat16", "float16") else None
    accum_buf = out if norm_out == "float32" else workspace.partials[0]  # type: ignore[union-attr]
    _async_zero_f32(accum_buf, mn, eff_stream)
    keep_tma = (a, b, accum_buf, workspace.partials if workspace is not None else None)
    r_tma.call(
        int(a.data_ptr()),
        int(b.data_ptr()),
        (int(accum_buf.data_ptr()), int(M), int(N)),
        int(M),
        int(N),
        int(K),
        int(k_blocks),
        int(sk),
        int(m_tiles),
        int(n_tiles),
        int(sk),
        stream=eff_stream,
        ref=stream_ref,
        keep_tensors=keep_tma,
    )
    if r_cvt is not None:
        assert workspace is not None
        r_cvt.call(
            int(accum_buf.data_ptr()),
            int(out.data_ptr()),
            int(mn),
            int(red_blocks),
            stream=eff_stream,
            ref=stream_ref,
            keep_tensors=(accum_buf, workspace.partials, out),
        )
        _bump_version(workspace.partials)
    _bump_version(out)
    return out


def splitk_bf16_gemm(
    a: Any,
    b: Any,
    *,
    split_k: str | int = "auto",
    mode: str = "deterministic",
    out_dtype: str | None = None,
    out: Any = None,
    workspace: SplitKWorkspace | None = None,
    target: str | None = None,
    stream: Any = None,
    batch_invariant: bool = False,
    pdl: bool = True,
):
    """Compute Blackwell Split-K BF16 GEMM ``out = a @ b.T``.

    Arguments:
      - ``a``: ``[M, K]`` contiguous CUDA ``bfloat16`` (arbitrary ``M >= 1``, ``K % 64 == 0``).
      - ``b``: ``[N, K]`` contiguous CUDA ``bfloat16`` (``N % 16 == 0``).
      - ``split_k``: ``"auto"`` (SM-saturation heuristic) or integer ``1 <= split_k <= K // 64``.
      - ``mode``: ``"deterministic"`` (0-bit deterministic ascending FP32 reduction, default) or
        ``"tma_reduce"`` (single-kernel 2-D hardware TMA reduce-store).
      - ``out_dtype``: ``"bfloat16"`` (default when ``out is None``) or ``"float32"``
        (inferred from ``out`` when ``None``; must match ``out`` if both are supplied).
      - ``out`` / ``workspace``: optional pre-allocated buffers for 0-allocation ``CUDAGraph`` capture.
      - ``batch_invariant``: when ``True``, locks ``(tile_m=64, split_k)`` strictly independent of ``M``
        and requires ``mode="deterministic"`` for exact 0-bit batch invariance across varying ``M``.
      - ``pdl``: enable Blackwell Programmatic Dependent Launch (``griddepcontrol``) for non-TMA paths.
    """
    return _splitk_dense_gemm_impl(
        a,
        b,
        in_dtype="bfloat16",
        fn_name="splitk_bf16_gemm",
        split_k=split_k,
        mode=mode,
        out_dtype=out_dtype,
        out=out,
        workspace=workspace,
        target=target,
        stream=stream,
        batch_invariant=batch_invariant,
        pdl=pdl,
    )


def splitk_f16_gemm(
    a: Any,
    b: Any,
    *,
    split_k: str | int = "auto",
    mode: str = "deterministic",
    out_dtype: str | None = None,
    out: Any = None,
    workspace: SplitKWorkspace | None = None,
    target: str | None = None,
    stream: Any = None,
    batch_invariant: bool = False,
    pdl: bool = True,
):
    """Compute Blackwell Split-K FP16 GEMM ``out = a @ b.T`` with FP32 accumulation (``f32.f16.f16.f32``)."""
    return _splitk_dense_gemm_impl(
        a,
        b,
        in_dtype="float16",
        fn_name="splitk_f16_gemm",
        split_k=split_k,
        mode=mode,
        out_dtype=out_dtype,
        out=out,
        workspace=workspace,
        target=target,
        stream=stream,
        batch_invariant=batch_invariant,
        pdl=pdl,
    )


def splitk_fp8_blockwise_gemm(
    a_fp8: Any,
    scale_a: Any,
    b_fp8: Any,
    scale_b: Any,
    *,
    split_k: str | int = "auto",
    mode: str = "deterministic",
    out_dtype: str | None = None,
    out: Any = None,
    workspace: SplitKWorkspace | None = None,
    target: str | None = None,
    stream: Any = None,
    batch_invariant: bool = False,
    pdl: bool = True,
):
    """Compute Blackwell Split-K DeepSeek ``1x128 x 128x128`` FP8 Blockwise GEMM ``out = A @ B^T``.

    Arguments:
      - ``a_fp8``: ``[M, K]`` contiguous CUDA ``float8_e4m3fn`` or ``uint8`` (arbitrary ``M >= 1``, ``K % 128 == 0``).
      - ``scale_a``: ``[M, K // 128]`` contiguous CUDA ``float32``.
      - ``b_fp8``: ``[N, K]`` contiguous CUDA ``float8_e4m3fn`` or ``uint8`` (``N % 128 == 0``).
      - ``scale_b``: ``[N // 128, K // 128]`` contiguous CUDA ``float32``.
      - ``split_k``: ``"auto"`` (SM-saturation heuristic) or integer ``1 <= split_k <= K // 128``.
      - ``mode``: ``"deterministic"`` (0-bit deterministic ascending FP32 reduction, default) or
        ``"tma_reduce"`` (single-kernel 2-D hardware TMA reduce-store).
      - ``out_dtype``: ``"bfloat16"`` (default when ``out is None``) or ``"float32"``
        (inferred from ``out`` when ``None``; must match ``out`` if both are supplied).
      - ``out`` / ``workspace``: optional pre-allocated buffers for 0-allocation ``CUDAGraph`` capture.
      - ``batch_invariant``: when ``True``, locks ``(tile_m=64, split_k)`` strictly independent of ``M``
        and requires ``mode="deterministic"`` for exact 0-bit batch invariance across varying ``M``.
    """
    fn = "splitk_fp8_blockwise_gemm"
    if len(a_fp8.shape) != 2 or len(b_fp8.shape) != 2:
        raise ValueError(
            f"{fn}: expects 2-D a_fp8 [M, K] and b_fp8 [N, K], "
            f"got a={tuple(a_fp8.shape)}, b={tuple(b_fp8.shape)}"
        )
    M, K = (int(v) for v in a_fp8.shape)
    N, Kb = (int(v) for v in b_fp8.shape)
    if M <= 0 or N <= 0 or K <= 0 or K != Kb:
        raise ValueError(f"{fn}: shape mismatch a={(M, K)}, b={(N, Kb)}")
    if M > _MAX_DIM or N > _MAX_DIM or K > _MAX_DIM:
        raise ValueError(f"{fn}: M, N, K must be <= {_MAX_DIM}, got {(M, N, K)}")
    if (N % 128) != 0 or (K % 128) != 0:
        raise ValueError(f"{fn}: N and K must be divisible by 128, got N={N}, K={K}")
    k_blocks = K // 128
    n_blocks_128 = N // 128

    if tuple(int(v) for v in scale_a.shape) != (M, k_blocks):
        raise ValueError(f"{fn}: scale_a shape {tuple(scale_a.shape)} != expected {(M, k_blocks)}")
    if tuple(int(v) for v in scale_b.shape) != (n_blocks_128, k_blocks):
        raise ValueError(f"{fn}: scale_b shape {tuple(scale_b.shape)} != expected {(n_blocks_128, k_blocks)}")

    eff_mode = _validate_mode(mode, fn)
    bi = bool(batch_invariant)
    if bi and eff_mode != "deterministic":
        raise ValueError(
            f"{fn}: batch_invariant=True requires mode='deterministic' (got mode={mode!r}); "
            "hardware TMA reduce-store is non-deterministic across K-splits"
        )
    _check_cuda_tensor("a_fp8", a_fp8, _FP8_VALID_DTYPES, fn)
    _check_cuda_tensor("scale_a", scale_a, ("float32",), fn)
    _check_cuda_tensor("b_fp8", b_fp8, _FP8_VALID_DTYPES, fn)
    _check_cuda_tensor("scale_b", scale_b, ("float32",), fn)
    if (int(a_fp8.data_ptr()) % 16) != 0 or (int(b_fp8.data_ptr()) % 16) != 0:
        raise ValueError(f"{fn}: a_fp8 and b_fp8 pointers must be 16-byte aligned")
    if (int(scale_a.data_ptr()) % 4) != 0 or (int(scale_b.data_ptr()) % 4) != 0:
        raise ValueError(f"{fn}: scale_a and scale_b pointers must be 4-byte aligned")

    eff_target = _resolve_optional_target(target)
    sk = _resolve_split_k(split_k, M, N, K, precision="fp8", target=eff_target, fn_name=fn, batch_invariant=bi)
    tile_m = _choose_tile_m(M, batch_invariant=bi)
    m_tiles = (M + tile_m - 1) // tile_m
    n_tiles = N // 64
    _validate_grid(m_tiles, n_tiles, sk, "gemm", fn)

    mn = M * N
    red_blocks = ((mn // 4) + 255) // 256
    if sk > 1:
        _validate_grid(red_blocks, 1, 1, "epilogue", fn)

    read_inputs = [("a_fp8", a_fp8), ("scale_a", scale_a), ("b_fp8", b_fp8), ("scale_b", scale_b)]
    in_dev = _check_same_cuda_device(read_inputs, fn)
    _check_primary_cuda_device(in_dev, fn)
    alloc_ref = _pick_stream_ref(read_inputs)
    ws_part = workspace.partials if isinstance(workspace, SplitKWorkspace) else None
    stream_ref = _pick_stream_ref([*read_inputs, ("out", out), ("workspace.partials", ws_part)])
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)

    out, workspace, norm_out = _prepare_out_and_workspace(
        M=M,
        N=N,
        sk=sk,
        mode=eff_mode,
        out_dtype=out_dtype,
        out=out,
        workspace=workspace,
        read_inputs=read_inputs,
        alloc_ref=alloc_ref,
        eff_stream=eff_stream,
        fn_name=fn,
    )

    if sk == 1:
        epi = "direct_bf16" if norm_out == "bfloat16" else "direct_f32"
        runner = _get_fp8_runner(eff_target, tile_m, epi)
        runner.call(
            int(a_fp8.data_ptr()),
            int(scale_a.data_ptr()),
            int(b_fp8.data_ptr()),
            int(scale_b.data_ptr()),
            int(out.data_ptr()),
            int(M),
            int(N),
            int(K),
            int(k_blocks),
            1,
            int(m_tiles),
            int(n_tiles),
            1,
            stream=eff_stream,
            ref=stream_ref,
            keep_tensors=(a_fp8, scale_a, b_fp8, scale_b, out),
        )
        _bump_version(out)
        return out

    if eff_mode == "deterministic":
        assert workspace is not None
        r_gemm = _get_fp8_runner(eff_target, tile_m, "partials_f32")
        r_red = _get_reduce_runner(eff_target, norm_out, pdl=pdl)
        r_gemm.call(
            int(a_fp8.data_ptr()),
            int(scale_a.data_ptr()),
            int(b_fp8.data_ptr()),
            int(scale_b.data_ptr()),
            int(workspace.partials.data_ptr()),
            int(M),
            int(N),
            int(K),
            int(k_blocks),
            int(sk),
            int(m_tiles),
            int(n_tiles),
            int(sk),
            stream=eff_stream,
            ref=stream_ref,
            keep_tensors=(a_fp8, scale_a, b_fp8, scale_b, workspace.partials),
        )
        r_red.call(
            int(workspace.partials.data_ptr()),
            int(out.data_ptr()),
            int(mn),
            int(sk),
            int(red_blocks),
            stream=eff_stream,
            ref=stream_ref,
            keep_tensors=(workspace.partials, out),
        )
        _bump_version(workspace.partials)
        _bump_version(out)
        return out

    # mode == "tma_reduce": single-kernel native CuTe 2-D TMA reduce-store
    r_tma = _get_fp8_runner(eff_target, tile_m, "tma_reduce_f32")
    r_cvt = _get_f32_to_lowp_runner(eff_target, "bfloat16") if norm_out == "bfloat16" else None
    accum_buf = out if norm_out == "float32" else workspace.partials[0]  # type: ignore[union-attr]
    _async_zero_f32(accum_buf, mn, eff_stream)
    keep_tma = (a_fp8, scale_a, b_fp8, scale_b, accum_buf, workspace.partials if workspace is not None else None)
    r_tma.call(
        int(a_fp8.data_ptr()),
        int(scale_a.data_ptr()),
        int(b_fp8.data_ptr()),
        int(scale_b.data_ptr()),
        (int(accum_buf.data_ptr()), int(M), int(N)),
        int(M),
        int(N),
        int(K),
        int(k_blocks),
        int(sk),
        int(m_tiles),
        int(n_tiles),
        int(sk),
        stream=eff_stream,
        ref=stream_ref,
        keep_tensors=keep_tma,
    )
    if r_cvt is not None:
        assert workspace is not None
        r_cvt.call(
            int(accum_buf.data_ptr()),
            int(out.data_ptr()),
            int(mn),
            int(red_blocks),
            stream=eff_stream,
            ref=stream_ref,
            keep_tensors=(accum_buf, workspace.partials, out),
        )
        _bump_version(workspace.partials)
    _bump_version(out)
    return out


def _streamk_dense_gemm_impl(
    a: Any,
    b: Any,
    *,
    in_dtype: str,
    fn_name: str,
    deterministic: bool = False,
    num_ctas: str | int = "auto",
    out_dtype: str | None = None,
    out: Any = None,
    workspace: SplitKWorkspace | None = None,
    target: str | None = None,
    stream: Any = None,
):
    if deterministic:
        alt = "splitk_f16_gemm" if in_dtype == "float16" else "splitk_bf16_gemm"
        raise ValueError(
            f"{fn_name}: Stream-K uses floating-point red.global.add.f32 on split boundary tiles "
            f"and is non-deterministic (deterministic=False); use {alt}(..., mode='deterministic') "
            "for bitwise determinism"
        )
    is_f16 = in_dtype == "float16"
    prec = "f16" if is_f16 else "bf16"
    allowed_out = _VALID_F16_OUT_DTYPES if is_f16 else _VALID_BF16_OUT_DTYPES
    if len(a.shape) != 2 or len(b.shape) != 2:
        raise ValueError(f"{fn_name}: expects 2-D a [M, K] and b [N, K], got a={tuple(a.shape)}, b={tuple(b.shape)}")
    M, K = (int(v) for v in a.shape)
    N, Kb = (int(v) for v in b.shape)
    if M <= 0 or N <= 0 or K <= 0 or K != Kb:
        raise ValueError(f"{fn_name}: shape mismatch a={(M, K)}, b={(N, Kb)}")
    if M > _MAX_DIM or N > _MAX_DIM or K > _MAX_DIM:
        raise ValueError(f"{fn_name}: M, N, K must be <= {_MAX_DIM}, got {(M, N, K)}")
    if (N % 16) != 0:
        raise ValueError(f"{fn_name}: N must be divisible by 16, got N={N}")
    if (K % 64) != 0:
        raise ValueError(f"{fn_name}: K must be divisible by 64, got K={K}")
    _check_cuda_tensor("a", a, (in_dtype,), fn_name)
    _check_cuda_tensor("b", b, (in_dtype,), fn_name)
    if (int(a.data_ptr()) % 16) != 0 or (int(b.data_ptr()) % 16) != 0:
        raise ValueError(f"{fn_name}: a and b pointers must be 16-byte aligned")

    eff_target = _resolve_optional_target(target)
    tile_m = _choose_tile_m(M, batch_invariant=False)
    m_tiles = (M + tile_m - 1) // tile_m
    n_tiles = (N + 63) // 64
    k_blocks = K // 64
    total_work = m_tiles * n_tiles * k_blocks
    if total_work > 0xFFFFFFFF:
        raise ValueError(
            f"{fn_name}: total_work={total_work} (m_tiles={m_tiles}, n_tiles={n_tiles}, k_blocks={k_blocks}) "
            "exceeds uint32 capacity (4294967295)"
        )

    if isinstance(num_ctas, str):
        if num_ctas.strip().lower() != "auto":
            raise ValueError(f"{fn_name}: num_ctas must be 'auto' or an integer >= 1, got {num_ctas!r}")
        if _capture.depth > 0:
            from ..dsl._core.base import CARDS, default_card_for

            sm_count = int(CARDS[default_card_for(eff_target)].num_sms)
        else:
            sm_count = resolve_sm_count(eff_target)
        wave_mult = 4 if tile_m == 16 else 2
        n_ctas = max(1, min(total_work, sm_count * wave_mult))
    else:
        n_ctas = _require_int_dim(num_ctas, "num_ctas", fn_name)
        if n_ctas <= 0 or n_ctas > _MAX_GRID_X:
            raise ValueError(f"{fn_name}: num_ctas must be in 1..{_MAX_GRID_X}, got {n_ctas}")
        n_ctas = min(n_ctas, total_work)
    _validate_grid(n_ctas, 1, 1, "streamk", fn_name)

    mn = M * N
    red_blocks = ((mn // 4) + 255) // 256
    read_inputs = [("a", a), ("b", b)]
    in_dev = _check_same_cuda_device(read_inputs, fn_name)
    _check_primary_cuda_device(in_dev, fn_name)
    alloc_ref = _pick_stream_ref(read_inputs)
    ws_part = workspace.partials if isinstance(workspace, SplitKWorkspace) else None
    stream_ref = _pick_stream_ref([*read_inputs, ("out", out), ("workspace.partials", ws_part)])
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)

    # Reuse SplitKWorkspace[0] as FP32 accumulation buffer when out_dtype != float32.
    out, workspace, norm_out = _prepare_out_and_workspace(
        M=M,
        N=N,
        sk=2,
        mode="tma_reduce",
        out_dtype=out_dtype,
        out=out,
        workspace=workspace,
        read_inputs=read_inputs,
        alloc_ref=alloc_ref,
        eff_stream=eff_stream,
        fn_name=fn_name,
        allowed_out_dtypes=allowed_out,
        default_out_dtype=in_dtype,
    )

    accum_buf = out if norm_out == "float32" else workspace.partials[0]  # type: ignore[union-attr]
    # Hoist Stage-1 and Stage-2 runner resolution above _async_zero_f32 so a cold compile
    # cannot raise CaptureError after mutating accum_buf or recording Stage 1 inside CUDA Graph capture.
    runner = _get_streamk_runner(eff_target, prec, tile_m)
    r_cvt = _get_f32_to_lowp_runner(eff_target, norm_out) if norm_out != "float32" else None
    whole_tiles = (total_work % n_ctas == 0) and ((total_work // n_ctas) % k_blocks == 0)
    if not whole_tiles:
        _async_zero_f32(accum_buf, mn, eff_stream)

    runner.call(
        int(a.data_ptr()),
        int(b.data_ptr()),
        int(accum_buf.data_ptr()),
        int(M),
        int(N),
        int(K),
        int(m_tiles),
        int(n_tiles),
        int(k_blocks),
        int(n_ctas),
        stream=eff_stream,
        ref=stream_ref,
        keep_tensors=(a, b, accum_buf, workspace.partials if workspace is not None else None),
    )
    if norm_out != "float32":
        assert workspace is not None and r_cvt is not None
        r_cvt.call(
            int(accum_buf.data_ptr()),
            int(out.data_ptr()),
            int(mn),
            int(red_blocks),
            stream=eff_stream,
            ref=stream_ref,
            keep_tensors=(accum_buf, workspace.partials, out),
        )
        _bump_version(workspace.partials)
    _bump_version(out)
    return out


def streamk_bf16_gemm(
    a: Any,
    b: Any,
    *,
    deterministic: bool = False,
    num_ctas: str | int = "auto",
    out_dtype: str | None = None,
    out: Any = None,
    workspace: SplitKWorkspace | None = None,
    target: str | None = None,
    stream: Any = None,
):
    """Non-deterministic Blackwell Stream-K BF16 GEMM ``out = a @ b.T`` (``0 B`` spills).

    Partitions ``m_tiles * n_tiles * k_blocks`` uniformly across ``num_ctas`` persistent CTAs.
    Full tiles write directly via ``st.global.v2.f32``; split boundary tiles accumulate via
    ``red.global.add.f32`` into a pre-zeroed FP32 buffer. Raises ``ValueError`` if
    ``deterministic=True`` (use ``splitk_bf16_gemm(..., mode='deterministic')`` instead).
    """
    return _streamk_dense_gemm_impl(
        a,
        b,
        in_dtype="bfloat16",
        fn_name="streamk_bf16_gemm",
        deterministic=deterministic,
        num_ctas=num_ctas,
        out_dtype=out_dtype,
        out=out,
        workspace=workspace,
        target=target,
        stream=stream,
    )


def streamk_f16_gemm(
    a: Any,
    b: Any,
    *,
    deterministic: bool = False,
    num_ctas: str | int = "auto",
    out_dtype: str | None = None,
    out: Any = None,
    workspace: SplitKWorkspace | None = None,
    target: str | None = None,
    stream: Any = None,
):
    """Non-deterministic Blackwell Stream-K FP16 GEMM ``out = a @ b.T`` (``0 B`` spills)."""
    return _streamk_dense_gemm_impl(
        a,
        b,
        in_dtype="float16",
        fn_name="streamk_f16_gemm",
        deterministic=deterministic,
        num_ctas=num_ctas,
        out_dtype=out_dtype,
        out=out,
        workspace=workspace,
        target=target,
        stream=stream,
    )


# ---------------------------------------------------------------------------
# 6. Independent Pure-NumPy Float64 Reference Oracles
# ---------------------------------------------------------------------------


def splitk_bf16_reference_f64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact ``float64`` reference oracle computing ``a @ b.T`` for BF16 Split-K GEMM.

    Accepts ``float32``/``float64`` arrays (or raw BF16 ``uint16`` bit-pattern arrays).
    """
    fn = "splitk_bf16_reference_f64"
    a_raw = np.asarray(a)
    b_raw = np.asarray(b)
    if a_raw.ndim != 2 or b_raw.ndim != 2:
        raise ValueError(f"{fn}: expects 2-D arrays [M, K] and [N, K], got a={a_raw.shape}, b={b_raw.shape}")
    M, K = a_raw.shape
    N, Kb = b_raw.shape
    if M <= 0 or N <= 0 or K <= 0 or K != Kb:
        raise ValueError(f"{fn}: invalid shapes a={(M, K)}, b={(N, Kb)}")
    a_f64 = _dtype.bf16_u16_to_f32(a_raw).astype(np.float64) if a_raw.dtype == np.uint16 else a_raw.astype(np.float64)
    b_f64 = _dtype.bf16_u16_to_f32(b_raw).astype(np.float64) if b_raw.dtype == np.uint16 else b_raw.astype(np.float64)
    return a_f64 @ b_f64.T


def splitk_f16_reference_f64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact ``float64`` reference oracle computing ``a @ b.T`` for FP16 Split-K GEMM."""
    fn = "splitk_f16_reference_f64"
    a_raw = np.asarray(a)
    b_raw = np.asarray(b)
    if a_raw.ndim != 2 or b_raw.ndim != 2:
        raise ValueError(f"{fn}: expects 2-D arrays [M, K] and [N, K], got a={a_raw.shape}, b={b_raw.shape}")
    M, K = a_raw.shape
    N, Kb = b_raw.shape
    if M <= 0 or N <= 0 or K <= 0 or K != Kb:
        raise ValueError(f"{fn}: invalid shapes a={(M, K)}, b={(N, Kb)}")
    a_f64 = a_raw.view(np.float16).astype(np.float64) if a_raw.dtype == np.uint16 else a_raw.astype(np.float64)
    b_f64 = b_raw.view(np.float16).astype(np.float64) if b_raw.dtype == np.uint16 else b_raw.astype(np.float64)
    return a_f64 @ b_f64.T


def splitk_fp8_blockwise_reference_f64(
    a_fp8: np.ndarray,
    scale_a: np.ndarray,
    b_fp8: np.ndarray,
    scale_b: np.ndarray,
) -> np.ndarray:
    """Exact ``float64`` reference oracle for DeepSeek ``1x128 x 128x128`` FP8 blockwise GEMM.

    Accepts ``a_fp8``/``b_fp8`` as raw OCP FP8 E4M3FN ``uint8`` bit patterns (or already-decoded
    floating arrays) and FP32/FP64 ``scale_a: [M, K//128]``, ``scale_b: [N//128, K//128]``.
    """
    fn = "splitk_fp8_blockwise_reference_f64"
    a_raw = np.asarray(a_fp8)
    b_raw = np.asarray(b_fp8)
    sa = np.asarray(scale_a, dtype=np.float64)
    sb = np.asarray(scale_b, dtype=np.float64)
    if a_raw.ndim != 2 or b_raw.ndim != 2:
        raise ValueError(f"{fn}: expects 2-D a_fp8 [M, K] and b_fp8 [N, K], got a={a_raw.shape}, b={b_raw.shape}")
    M, K = a_raw.shape
    N, Kb = b_raw.shape
    if M <= 0 or N <= 0 or K <= 0 or K != Kb:
        raise ValueError(f"{fn}: invalid shapes a={(M, K)}, b={(N, Kb)}")
    if (N % 128) != 0 or (K % 128) != 0:
        raise ValueError(f"{fn}: N and K must be divisible by 128, got N={N}, K={K}")
    k_blocks = K // 128
    n_blocks = N // 128
    if sa.shape != (M, k_blocks):
        raise ValueError(f"{fn}: scale_a shape {sa.shape} != expected {(M, k_blocks)}")
    if sb.shape != (n_blocks, k_blocks):
        raise ValueError(f"{fn}: scale_b shape {sb.shape} != expected {(n_blocks, k_blocks)}")

    a_f64 = _E4M3FN_LUT_F64[a_raw] if a_raw.dtype == np.uint8 else a_raw.astype(np.float64)
    b_f64 = _E4M3FN_LUT_F64[b_raw] if b_raw.dtype == np.uint8 else b_raw.astype(np.float64)

    out = np.zeros((M, N), dtype=np.float64)
    for kb in range(k_blocks):
        k0, k1 = kb * 128, (kb + 1) * 128
        inner = a_f64[:, k0:k1] @ b_f64[:, k0:k1].T
        sb_expanded = np.repeat(sb[:, kb], 128)[None, :]
        out += inner * (sa[:, kb : kb + 1] * sb_expanded)
    return out
