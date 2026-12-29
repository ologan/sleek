# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CuTe DSL AOT Segmented Causal 1st-Order Gated EMA Scan (Forward, Backward, Decode Step).

Implements exact causal segmented gated exponential moving average recurrence directly in FP32
without ``log(1 - p)`` or ``exp`` (exact at both ``p = 0.0`` and ``p = 1.0`` with zero singularity):

  ``h[b, t, d] = (1 - p[b, t, d]) * h_prev[b, t, d] + p[b, t, d] * x[b, t, d]``

Design invariants:
  - Zero ``torch`` imports (``SLEEK_DSL_BLOCK=torch`` clean).
  - Zero module-level mutable dict/list/set state (passes ``tests/test_algorithms.py`` AST lint).
  - Strictly 0-bit deterministic: ZERO floating-point ``atomicAdd`` anywhere (scalar gate backward
    uses a 2-stage deterministic reduction via optional ``EMABwdWorkspace``; default ``tile_d=32``
    uses barrier-free 1-warp ``shfl.sync.bfly`` reduction with 0 B SMEM and 0 ``bar.sync``).
  - Native Programmatic Dependent Launch (PDL: ``griddepcontrol.wait`` / ``launch_dependents``)
    passing ``sleek_ptx.pdl_lint_text`` (with clean ``pdl=False`` opt-out).
  - ``0 B`` local-memory stack spills and ``sleek_ptx.lint_text`` 0 errors across ``sm_120a``,
    ``sm_100f``, ``sm_103f``, and ``sm_107f`` (``.version 9.5`` for ``sm_107*``/``sm_110*``,
    ``.version 8.8`` otherwise).
  - Full ``CUDAGraph`` discipline: zero host syncs; zero dynamic allocations when outputs (and
    ``EMABwdWorkspace`` for scalar-gate backward) are pre-allocated; raises ``CaptureError`` if an
    allocation is attempted during graph capture.
"""
from __future__ import annotations

import ctypes
import functools
from typing import Any

import numpy as np

from .. import _capture
from .._aot import (
    ScalarAotLauncher,
    compile_cute_factory_aot,
    dsl_ptx_for,
    load_aot_cobject,
    precompile_cute_factories,
    resolve_stream_handle,
)
from .._errors import CaptureError
from .._tensor_checks import (
    _allocation_stream as _allocation_stream,
    _bump_version as _bump_version,
    _check_cuda_tensor as _check_cuda_tensor,
    _check_not_capturing as _check_not_capturing_shared,
    _check_primary_cuda_device as _check_primary_cuda_device,
    _check_same_cuda_device as _check_same_cuda_device,
    _check_writable as _check_writable,
    _cuda_device_index as _cuda_device_index,
    _is_exact_same_buffer as _is_exact_same_buffer,
    _pick_stream_ref as _pick_stream_ref,
    _ranges_overlap as _ranges_overlap,
    _record_foreign_stream as _record_foreign_stream,
    _tensor_byte_range as _tensor_byte_range,
)
from ..ptx import (
    alloc_like,
    dtype_name,
    resolve_stream,
    resolve_target,
    supports_pdl,
)

__all__ = [
    "EMABwdWorkspace",
    "gated_ema_scan",
    "gated_ema_scan_bwd",
    "gated_ema_scan_bwd_reference_f64",
    "gated_ema_scan_reference_f64",
    "gated_ema_step",
    "gated_ema_step_reference_f64",
    "precompile_gated_ema_scan",
    "precompile_gated_ema_step",
]

_FP32_OR_BF16 = ("float32", "bfloat16", "float16")
_CTA_D_WARP = 32
_CTA_D_LEGACY = 128
_CTA_D_STEP = 128
_CTA_D = _CTA_D_WARP
_VALID_TILE_D = (_CTA_D_WARP, _CTA_D_LEGACY)
_MAX_GRID_X = (1 << 31) - 1
_MAX_I32 = (1 << 31) - 1


def _ema_fwd_tile_width() -> int:
    """Default channel tile width (threads/CTA) for ``gated_ema_scan`` forward."""
    return _CTA_D_WARP


def _ema_bwd_tile_width(scalar_p: bool = True) -> int:
    """Default channel tile width (threads/CTA) for ``gated_ema_scan_bwd``.

    Using 32 threads/CTA (1 warp per 32-channel tile) quadruples SM occupancy on
    typical hidden widths (e.g. ``B=8, D=256`` -> 64 CTAs vs 16) and eliminates all
    ``bar.sync`` barriers and shared memory in ``scalar_p=True`` backward.
    """
    _ = scalar_p
    return _CTA_D_WARP


def _validate_tile_d(tile_d: int, fn_name: str) -> int:
    if isinstance(tile_d, bool) or not isinstance(tile_d, (int, np.integer)):
        raise TypeError(f"{fn_name}: tile_d must be 32 or 128, got {type(tile_d).__name__} ({tile_d!r})")
    td = int(tile_d)
    if td not in _VALID_TILE_D:
        raise ValueError(f"{fn_name}: tile_d must be 32 or 128, got {td}")
    return td


def _infer_tile_d_from_scratch(dp_scratch: Any, D: int) -> int:
    """Infer ``tile_d`` (32 default, 128 legacy fallback) from an existing ``dp_scratch`` tensor."""
    shape = getattr(dp_scratch, "shape", None)
    if shape is not None and len(shape) == 3:
        got_tiles = int(shape[2])
        tiles_32 = (D + _CTA_D_WARP - 1) // _CTA_D_WARP
        tiles_128 = (D + _CTA_D_LEGACY - 1) // _CTA_D_LEGACY
        if got_tiles == tiles_32:
            return _CTA_D_WARP
        if got_tiles == tiles_128:
            return _CTA_D_LEGACY
    return _CTA_D_WARP


def _resolve_workspace_tile_d(workspace: "EMABwdWorkspace", D: int) -> int:
    raw_td = getattr(workspace, "tile_d", None)
    if raw_td is not None:
        return _validate_tile_d(raw_td, "EMABwdWorkspace")
    return _infer_tile_d_from_scratch(workspace.dp_scratch, D)


def _ema_scan_fwd_kname(x_dtype: str, p_dtype: str, out_dtype: str, scalar_p: bool, tile_d: int, pdl: bool) -> str:
    sp_tag = "sp" if scalar_p else "ch"
    pdl_tag = "_pdl" if pdl else ""
    return f"sleek_ema_gated_scan_{x_dtype}_{p_dtype}_{out_dtype}_{sp_tag}_t{tile_d}{pdl_tag}"


def _ema_scan_bwd_kname(
    x_dtype: str,
    p_dtype: str,
    h_dtype: str,
    dh_dtype: str,
    dx_dtype: str,
    dp_dtype: str,
    scalar_p: bool,
    tile_d: int,
    pdl: bool,
) -> str:
    sp_tag = "sp" if scalar_p else "ch"
    pdl_tag = "_pdl" if pdl else ""
    return (
        f"sleek_ema_gated_bwd_{x_dtype}_{p_dtype}_{h_dtype}_{dh_dtype}_"
        f"{dx_dtype}_{dp_dtype}_{sp_tag}_t{tile_d}{pdl_tag}"
    )


def _ema_dp_reduce_kname(out_dtype: str, pdl: bool) -> str:
    pdl_tag = "_pdl" if pdl else ""
    return f"sleek_ema_gated_dp_reduce_{out_dtype}{pdl_tag}"


def _validate_target(target: str) -> str:
    tgt = str(target).strip()
    if not tgt:
        raise ValueError("target must be a non-empty SM architecture string")
    return tgt


def _validate_f32_or_bf16(dt: Any, name: str, fn_name: str) -> str:
    norm = dtype_name(dt)
    if norm not in _FP32_OR_BF16:
        raise TypeError(f"{fn_name}: {name} must be float32, bfloat16, or float16, got {norm}")
    return norm


def _elem_bytes(dt: str) -> int:
    return 4 if dt == "float32" else 2


def _elem_shift(dt: str) -> int:
    return 2 if dt == "float32" else 1


def _require_pos_int(val: Any, name: str, fn_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{fn_name}: {name} must be an integer, got {type(val).__name__} ({val!r})")
    iv = int(val)
    if iv <= 0 or iv > _MAX_I32:
        raise ValueError(f"{fn_name}: {name} must be in [1, {_MAX_I32}], got {iv}")
    return iv


def _validate_grid_x(grid_x: int, stage: str, fn_name: str) -> None:
    if grid_x <= 0 or grid_x > _MAX_GRID_X:
        raise ValueError(
            f"{fn_name}: {stage} launch gridDim.x={grid_x} exceeds CUDA limit {_MAX_GRID_X}"
        )


def _check_not_capturing(fn_name: str, what: str) -> None:
    _check_not_capturing_shared(
        f"sleek.algorithms.{fn_name}",
        what,
        hint="pre-allocate outputs and EMABwdWorkspace outside sleek.cuda.graph(...)",
    )


def _classify_p_shape(p_shape: tuple[int, ...], B: int, T: int, D: int, fn_name: str) -> bool:
    """Validate ``p`` shape against ``(B, T, D)`` and return ``scalar_p`` (broadcast over ``D``)."""
    if p_shape == (B, T):
        return True
    if p_shape == (B, T, D):
        return False
    if p_shape == (B, T, 1):
        return True
    raise ValueError(
        f"{fn_name}: p must have shape {(B, T)}, {(B, T, 1)}, or {(B, T, D)}, got {p_shape}"
    )


def _classify_step_p_shape(p_shape: tuple[int, ...], B: int, D: int, fn_name: str) -> bool:
    if p_shape == (B,):
        return True
    if p_shape == (B, D):
        return False
    if p_shape == (B, 1):
        return True
    raise ValueError(
        f"{fn_name}: p_t must have shape {(B,)}, {(B, 1)}, or {(B, D)}, got {p_shape}"
    )


# ---------------------------------------------------------------------------
# 1. Layer-2 CuTe DSL AOT Compilation & Launchers (0 B spills, 0 float atomics)
# ---------------------------------------------------------------------------


def _compile_scan_fwd_aot(
    target: str,
    *,
    x_dtype: str = "float32",
    p_dtype: str | None = None,
    out_dtype: str | None = None,
    scalar_p: bool = False,
    tile_d: int = _CTA_D_WARP,
    pdl: bool = True,
):
    tgt = _validate_target(target)
    td = _validate_tile_d(tile_d, "gated_ema_scan")
    use_pdl = bool(pdl) and supports_pdl(tgt)
    xdt = _validate_f32_or_bf16(x_dtype, "x_dtype", "gated_ema_scan")
    pdt = _validate_f32_or_bf16(x_dtype if p_dtype is None else p_dtype, "p_dtype", "gated_ema_scan")
    odt = _validate_f32_or_bf16(x_dtype if out_dtype is None else out_dtype, "out_dtype", "gated_ema_scan")
    sp = bool(scalar_p)
    kname = _ema_scan_fwd_kname(xdt, pdt, odt, sp, td, use_pdl)
    return compile_cute_factory_aot(
        "sleek.algorithms._ema_cute",
        "make_gated_ema_scan_kernel",
        factory_kwargs={
            "x_dtype": xdt,
            "p_dtype": pdt,
            "out_dtype": odt,
            "scalar_p": sp,
            "tile_d": td,
            "pdl": use_pdl,
        },
        target=tgt,
        name=kname,
    )


def _compile_scan_bwd_aot(
    target: str,
    *,
    x_dtype: str = "float32",
    p_dtype: str | None = None,
    h_dtype: str | None = None,
    dh_dtype: str | None = None,
    dx_dtype: str | None = None,
    dp_dtype: str | None = None,
    scalar_p: bool = False,
    tile_d: int = _CTA_D_WARP,
    pdl: bool = True,
):
    tgt = _validate_target(target)
    td = _validate_tile_d(tile_d, "gated_ema_scan_bwd")
    use_pdl = bool(pdl) and supports_pdl(tgt)
    xdt = _validate_f32_or_bf16(x_dtype, "x_dtype", "gated_ema_scan_bwd")
    pdt = _validate_f32_or_bf16(x_dtype if p_dtype is None else p_dtype, "p_dtype", "gated_ema_scan_bwd")
    hdt = _validate_f32_or_bf16(x_dtype if h_dtype is None else h_dtype, "h_dtype", "gated_ema_scan_bwd")
    dhdt = _validate_f32_or_bf16(hdt if dh_dtype is None else dh_dtype, "dh_dtype", "gated_ema_scan_bwd")
    dxdt = _validate_f32_or_bf16(xdt if dx_dtype is None else dx_dtype, "dx_dtype", "gated_ema_scan_bwd")
    dpdt_req = _validate_f32_or_bf16(pdt if dp_dtype is None else dp_dtype, "dp_dtype", "gated_ema_scan_bwd")
    sp = bool(scalar_p)
    # Stage-1 scalar_p always writes FP32 block partials regardless of final dp_dtype
    eff_dpdt = "float32" if sp else dpdt_req
    kname = _ema_scan_bwd_kname(xdt, pdt, hdt, dhdt, dxdt, eff_dpdt, sp, td, use_pdl)
    return compile_cute_factory_aot(
        "sleek.algorithms._ema_cute",
        "make_gated_ema_scan_bwd_kernel",
        factory_kwargs={
            "x_dtype": xdt,
            "p_dtype": pdt,
            "h_dtype": hdt,
            "dh_dtype": dhdt,
            "dx_dtype": dxdt,
            "dp_dtype": eff_dpdt,
            "scalar_p": sp,
            "tile_d": td,
            "pdl": use_pdl,
        },
        target=tgt,
        name=kname,
    )


def _compile_dp_reduce_aot(target: str, *, out_dtype: str = "float32", pdl: bool = True):
    tgt = _validate_target(target)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    odt = _validate_f32_or_bf16(out_dtype, "out_dtype", "gated_ema_dp_reduce")
    kname = _ema_dp_reduce_kname(odt, use_pdl)
    return compile_cute_factory_aot(
        "sleek.algorithms._ema_cute",
        "make_gated_ema_dp_reduce_kernel",
        factory_kwargs={"out_dtype": odt, "pdl": use_pdl},
        target=tgt,
        name=kname,
    )


def _compile_step_aot(
    target: str,
    *,
    x_dtype: str = "float32",
    p_dtype: str | None = None,
    out_dtype: str | None = None,
    scalar_p: bool = False,
):
    tgt = _validate_target(target)
    xdt = _validate_f32_or_bf16(x_dtype, "x_dtype", "gated_ema_step")
    pdt = _validate_f32_or_bf16(x_dtype if p_dtype is None else p_dtype, "p_dtype", "gated_ema_step")
    odt = _validate_f32_or_bf16(x_dtype if out_dtype is None else out_dtype, "out_dtype", "gated_ema_step")
    sp = bool(scalar_p)
    sp_tag = "sp" if sp else "ch"
    kname = f"sleek_ema_gated_step_{xdt}_{pdt}_{odt}_{sp_tag}"
    return compile_cute_factory_aot(
        "sleek.algorithms._ema_cute",
        "make_gated_ema_step_kernel",
        factory_kwargs={
            "x_dtype": xdt,
            "p_dtype": pdt,
            "out_dtype": odt,
            "scalar_p": sp,
        },
        target=tgt,
        name=kname,
    )


# Internal DSL-PTX helpers (for internal autograd precompile/plan lowering; not re-exported publicly).
def gated_ema_scan_ptx(
    target: str,
    *,
    x_dtype: str = "float32",
    p_dtype: str | None = None,
    out_dtype: str | None = None,
    scalar_p: bool = False,
    tile_d: int = 32,
    pdl: bool = True,
) -> str:
    return dsl_ptx_for(
        _compile_scan_fwd_aot(
            target,
            x_dtype=x_dtype,
            p_dtype=p_dtype,
            out_dtype=out_dtype,
            scalar_p=scalar_p,
            tile_d=tile_d,
            pdl=pdl,
        )
    )


def gated_ema_scan_bwd_ptx(
    target: str,
    *,
    x_dtype: str = "float32",
    p_dtype: str | None = None,
    h_dtype: str | None = None,
    dh_dtype: str | None = None,
    dx_dtype: str | None = None,
    dp_dtype: str | None = None,
    scalar_p: bool = False,
    tile_d: int = 32,
    pdl: bool = True,
) -> str:
    return dsl_ptx_for(
        _compile_scan_bwd_aot(
            target,
            x_dtype=x_dtype,
            p_dtype=p_dtype,
            h_dtype=h_dtype,
            dh_dtype=dh_dtype,
            dx_dtype=dx_dtype,
            dp_dtype=dp_dtype,
            scalar_p=scalar_p,
            tile_d=tile_d,
            pdl=pdl,
        )
    )


def gated_ema_dp_reduce_ptx(target: str, *, out_dtype: str = "float32", pdl: bool = True) -> str:
    return dsl_ptx_for(_compile_dp_reduce_aot(target, out_dtype=out_dtype, pdl=pdl))


def gated_ema_step_ptx(
    target: str,
    *,
    x_dtype: str = "float32",
    p_dtype: str | None = None,
    out_dtype: str | None = None,
    scalar_p: bool = False,
) -> str:
    return dsl_ptx_for(
        _compile_step_aot(
            target,
            x_dtype=x_dtype,
            p_dtype=p_dtype,
            out_dtype=out_dtype,
            scalar_p=scalar_p,
        )
    )


def precompile_gated_ema_step(
    target: str | None = None,
    *,
    x_dtype: str = "bfloat16",
    p_dtype: str | None = None,
    out_dtype: str | None = None,
    scalar_p: bool = True,
):
    """CPU-AOT precompile a ``gated_ema_step`` CuTe kernel into the Layer-2 AOT cache."""
    eff_target = str(resolve_target(target))
    return _compile_step_aot(
        eff_target,
        x_dtype=x_dtype,
        p_dtype=p_dtype,
        out_dtype=out_dtype,
        scalar_p=scalar_p,
    )


def precompile_gated_ema_scan(
    target: str | None = None,
    *,
    x_dtype: str = "bfloat16",
    p_dtype: str | None = None,
    out_dtype: str | None = None,
    scalar_p: bool = True,
    tile_d: int = _CTA_D_WARP,
    pdl: bool = True,
    include_bwd: bool = True,
    max_workers: int | None = None,
):
    """CPU-AOT precompile ``gated_ema_scan`` forward (and optional backward + dp_reduce) kernels."""
    eff_target = str(resolve_target(target))
    td = _validate_tile_d(tile_d, "precompile_gated_ema_scan")
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    xdt = _validate_f32_or_bf16(x_dtype, "x_dtype", "precompile_gated_ema_scan")
    pdt = _validate_f32_or_bf16(x_dtype if p_dtype is None else p_dtype, "p_dtype", "precompile_gated_ema_scan")
    odt = _validate_f32_or_bf16(x_dtype if out_dtype is None else out_dtype, "out_dtype", "precompile_gated_ema_scan")
    sp = bool(scalar_p)
    specs: list[dict[str, Any]] = [
        {
            "mod_name": "sleek.algorithms._ema_cute",
            "qualname": "make_gated_ema_scan_kernel",
            "factory_kwargs": {
                "x_dtype": xdt,
                "p_dtype": pdt,
                "out_dtype": odt,
                "scalar_p": sp,
                "tile_d": td,
                "pdl": use_pdl,
            },
            "target": eff_target,
            "name": _ema_scan_fwd_kname(xdt, pdt, odt, sp, td, use_pdl),
        }
    ]
    if include_bwd:
        eff_dpdt = "float32" if sp else pdt
        specs.append(
            {
                "mod_name": "sleek.algorithms._ema_cute",
                "qualname": "make_gated_ema_scan_bwd_kernel",
                "factory_kwargs": {
                    "x_dtype": xdt,
                    "p_dtype": pdt,
                    "h_dtype": odt,
                    "dh_dtype": odt,
                    "dx_dtype": xdt,
                    "dp_dtype": eff_dpdt,
                    "scalar_p": sp,
                    "tile_d": td,
                    "pdl": use_pdl,
                },
                "target": eff_target,
                "name": _ema_scan_bwd_kname(xdt, pdt, odt, odt, xdt, eff_dpdt, sp, td, use_pdl),
            }
        )
        if sp:
            specs.append(
                {
                    "mod_name": "sleek.algorithms._ema_cute",
                    "qualname": "make_gated_ema_dp_reduce_kernel",
                    "factory_kwargs": {"out_dtype": pdt, "pdl": use_pdl},
                    "target": eff_target,
                    "name": _ema_dp_reduce_kname(pdt, use_pdl),
                }
            )
    return precompile_cute_factories(specs, max_workers=max_workers)


# ---------------------------------------------------------------------------
# 2. Cached CuTe AOT Launchers
# ---------------------------------------------------------------------------


def _check_kernel_warm(fn_name: str, what: str) -> None:
    if _capture.depth > 0:
        raise CaptureError(
            f"sleek.algorithms.{fn_name}: {what} was not warmed before CUDA Graph capture; "
            "warm up outside sleek.cuda.graph(...) first."
        )


@functools.lru_cache(maxsize=None)
def _get_scan_fwd_kernel(
    target: str,
    x_dtype: str,
    p_dtype: str,
    out_dtype: str,
    scalar_p: bool,
    *,
    tile_d: int = _CTA_D_WARP,
    pdl: bool = True,
) -> ScalarAotLauncher:
    _check_kernel_warm("gated_ema_scan", "forward kernel")
    art = _compile_scan_fwd_aot(
        target,
        x_dtype=x_dtype,
        p_dtype=p_dtype,
        out_dtype=out_dtype,
        scalar_p=scalar_p,
        tile_d=tile_d,
        pdl=pdl,
    )
    cobj = load_aot_cobject(art)
    return ScalarAotLauncher(
        cobj,
        (
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ),
        name=art.name,
    )


@functools.lru_cache(maxsize=None)
def _get_scan_bwd_kernel(
    target: str,
    x_dtype: str,
    p_dtype: str,
    h_dtype: str,
    dh_dtype: str,
    dx_dtype: str,
    dp_dtype: str,
    scalar_p: bool,
    *,
    tile_d: int = _CTA_D_WARP,
    pdl: bool = True,
) -> ScalarAotLauncher:
    _check_kernel_warm("gated_ema_scan_bwd", "backward kernel")
    art = _compile_scan_bwd_aot(
        target,
        x_dtype=x_dtype,
        p_dtype=p_dtype,
        h_dtype=h_dtype,
        dh_dtype=dh_dtype,
        dx_dtype=dx_dtype,
        dp_dtype=dp_dtype,
        scalar_p=scalar_p,
        tile_d=tile_d,
        pdl=pdl,
    )
    cobj = load_aot_cobject(art)
    return ScalarAotLauncher(
        cobj,
        (
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ),
        name=art.name,
    )


@functools.lru_cache(maxsize=None)
def _get_dp_reduce_kernel(target: str, out_dtype: str, *, pdl: bool = True) -> ScalarAotLauncher:
    _check_kernel_warm("gated_ema_scan_bwd", "dp_reduce kernel")
    art = _compile_dp_reduce_aot(target, out_dtype=out_dtype, pdl=pdl)
    cobj = load_aot_cobject(art)
    return ScalarAotLauncher(
        cobj,
        (
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
        ),
        name=art.name,
    )


@functools.lru_cache(maxsize=None)
def _get_step_kernel(
    target: str,
    x_dtype: str,
    p_dtype: str,
    out_dtype: str,
    scalar_p: bool,
) -> ScalarAotLauncher:
    _check_kernel_warm("gated_ema_step", "step kernel")
    art = _compile_step_aot(
        target,
        x_dtype=x_dtype,
        p_dtype=p_dtype,
        out_dtype=out_dtype,
        scalar_p=scalar_p,
    )
    cobj = load_aot_cobject(art)
    return ScalarAotLauncher(
        cobj,
        (
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ),
        name=art.name,
    )


# ---------------------------------------------------------------------------
# 3. Pre-Allocated Backward Workspace (Zero-Alloc CUDAGraph Support)
# ---------------------------------------------------------------------------


class EMABwdWorkspace:
    """Pre-allocated FP32 block-partial workspace for zero-allocation scalar-gate ``gated_ema_scan_bwd``.

    Holds ``dp_scratch: float32[B, T, ceil(D / tile_d)]`` (default ``tile_d=32`` for barrier-free
    1-warp reduction; manually sized ``tile_d=128`` buffers are also accepted for backward
    compatibility) so scalar-gate backward executes with 0 dynamic allocations, 0 host syncs, and
    0 float atomics during ``CUDAGraph`` capture and replay.
    """

    def __init__(
        self,
        *,
        batch_size: int,
        seq_len: int,
        hidden_dim: int,
        dp_scratch: Any,
        tile_d: int | None = None,
    ) -> None:
        B = _require_pos_int(batch_size, "batch_size", "EMABwdWorkspace")
        T = _require_pos_int(seq_len, "seq_len", "EMABwdWorkspace")
        D = _require_pos_int(hidden_dim, "hidden_dim", "EMABwdWorkspace")
        td = (
            _infer_tile_d_from_scratch(dp_scratch, D)
            if tile_d is None
            else _validate_tile_d(tile_d, "EMABwdWorkspace")
        )
        self.batch_size = B
        self.seq_len = T
        self.hidden_dim = D
        self.tile_d = td
        self.n_d_tiles = (D + td - 1) // td
        self.dp_scratch = dp_scratch
        self.validate(B, T, D)

    @classmethod
    def allocate(
        cls,
        batch_size: int,
        seq_len: int,
        hidden_dim: int,
        *,
        ref: Any = None,
        tile_d: int | None = None,
        stream: Any = None,
    ) -> "EMABwdWorkspace":
        """Allocate a fresh ``EMABwdWorkspace`` matching ``ref``'s framework (or ``sleek.Tensor``)."""
        _check_not_capturing("EMABwdWorkspace.allocate", "dp_scratch buffer")
        B = _require_pos_int(batch_size, "batch_size", "EMABwdWorkspace.allocate")
        T = _require_pos_int(seq_len, "seq_len", "EMABwdWorkspace.allocate")
        D = _require_pos_int(hidden_dim, "hidden_dim", "EMABwdWorkspace.allocate")
        td = _validate_tile_d(_ema_bwd_tile_width(True) if tile_d is None else tile_d, "EMABwdWorkspace.allocate")
        n_d_tiles = (D + td - 1) // td
        shape = (B, T, n_d_tiles)
        if ref is not None:
            if not getattr(ref, "is_cuda", False):
                raise TypeError("EMABwdWorkspace.allocate: ref tensor must live on CUDA")
            dev_idx = _check_same_cuda_device([("ref", ref)], "EMABwdWorkspace.allocate")
            _check_primary_cuda_device(dev_idx, "EMABwdWorkspace.allocate")
        eff_stream = resolve_stream(ref=ref, stream=stream)
        with _allocation_stream(ref, eff_stream) as foreign_ext:
            if ref is None:
                from .._dtype import float32 as _f32
                from .._tensor import empty as _empty

                buf = _empty(shape, dtype=_f32, device="cuda")
            else:
                buf = alloc_like(ref, shape, dtype="float32")
            _record_foreign_stream(buf, foreign_ext)
        return cls(batch_size=B, seq_len=T, hidden_dim=D, dp_scratch=buf, tile_d=td)

    def validate(self, batch_size: int, seq_len: int, hidden_dim: int) -> None:
        """Validate ``dp_scratch`` shape, dtype, CUDA residency, writability, and alignment."""
        B = _require_pos_int(batch_size, "batch_size", "EMABwdWorkspace.validate")
        T = _require_pos_int(seq_len, "seq_len", "EMABwdWorkspace.validate")
        D = _require_pos_int(hidden_dim, "hidden_dim", "EMABwdWorkspace.validate")
        td = _resolve_workspace_tile_d(self, D)
        want_tiles = (D + td - 1) // td
        want_shape = (B, T, want_tiles)
        _check_cuda_tensor("workspace.dp_scratch", self.dp_scratch, ("float32",), "EMABwdWorkspace.validate")
        _check_writable("workspace.dp_scratch", self.dp_scratch, "EMABwdWorkspace.validate")
        got_shape = tuple(int(v) for v in self.dp_scratch.shape)
        if got_shape != want_shape:
            raise ValueError(
                f"EMABwdWorkspace.validate: dp_scratch shape {got_shape} != expected {want_shape}"
            )
        dev_idx = _check_same_cuda_device([("workspace.dp_scratch", self.dp_scratch)], "EMABwdWorkspace.validate")
        _check_primary_cuda_device(dev_idx, "EMABwdWorkspace.validate")
        if (int(self.dp_scratch.data_ptr()) % 4) != 0:
            raise ValueError("EMABwdWorkspace.validate: dp_scratch pointer must be 4-byte aligned")

    @property
    def nbytes(self) -> int:
        return int(self.dp_scratch.numel()) * int(self.dp_scratch.element_size())

    def explain(self) -> str:
        kib = self.nbytes / 1024.0
        td = getattr(self, "tile_d", _CTA_D_WARP)
        return (
            f"EMABwdWorkspace(B={self.batch_size}, T={self.seq_len}, D={self.hidden_dim}, "
            f"tile_d={td}, n_d_tiles={self.n_d_tiles}, vram={kib:.1f} KiB)"
        )

    def __repr__(self) -> str:
        return self.explain()


# ---------------------------------------------------------------------------
# 4. Public Runtime Entry Points (Forward, Backward, Decode Step)
# ---------------------------------------------------------------------------


def gated_ema_scan(
    x: Any,
    p: Any,
    *,
    seg_starts: Any = None,
    doc_id: Any = None,
    count: Any = None,
    initial_state: Any = None,
    return_final_state: bool = False,
    out: Any = None,
    final_state_out: Any = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
):
    """Run CuTe DSL Layer-2 AOT segmented causal 1st-order gated EMA scan: ``h[t] = (1 - p[t]) * h[t-1] + p[t] * x[t]``.

    Arguments:
      - ``x``: ``[B, T, D]`` (``float32`` or ``bfloat16``) CUDA tensor.
      - ``p``: ``[B, T]``, ``[B, T, 1]``, or ``[B, T, D]`` (``float32`` or ``bfloat16``) CUDA tensor.
      - ``seg_starts``: optional ``int32[B, T]`` (nonzero resets recurrence at ``t``).
      - ``doc_id``: optional ``int32[B, T]`` (``< 0`` masked out to 0 and resets state; document
        transitions reset recurrence).
      - ``count``: optional ``int32[B]`` (only ``t < count[b]`` active; ``t >= count[b]`` outputs 0).
      - ``initial_state``: optional ``float32[B, D]`` initial recurrence state.
      - ``return_final_state``: if ``True``, returns ``(out, final_state)`` with ``float32[B, D]``.
      - ``out`` / ``final_state_out``: optional pre-allocated CUDA buffers for 0-alloc ``CUDAGraph``.
      - ``pdl``: enable Hopper/Blackwell Programmatic Dependent Launch (default ``True``).
    """
    fn = "gated_ema_scan"
    if len(x.shape) != 3:
        raise ValueError(f"{fn}: x must be 3-D [B, T, D], got {tuple(x.shape)}")
    B = _require_pos_int(x.shape[0], "B", fn)
    T = _require_pos_int(x.shape[1], "T", fn)
    D = _require_pos_int(x.shape[2], "D", fn)

    x_dt = _check_cuda_tensor("x", x, _FP32_OR_BF16, fn)
    p_dt = _check_cuda_tensor("p", p, _FP32_OR_BF16, fn)
    scalar_p = _classify_p_shape(tuple(int(v) for v in p.shape), B, T, D, fn)

    inputs: list[tuple[str, Any]] = [("x", x), ("p", p)]
    if seg_starts is not None:
        _check_cuda_tensor("seg_starts", seg_starts, ("int32",), fn)
        if tuple(int(v) for v in seg_starts.shape) != (B, T):
            raise ValueError(f"{fn}: seg_starts must have shape {(B, T)}, got {tuple(seg_starts.shape)}")
        inputs.append(("seg_starts", seg_starts))
    if doc_id is not None:
        _check_cuda_tensor("doc_id", doc_id, ("int32",), fn)
        if tuple(int(v) for v in doc_id.shape) != (B, T):
            raise ValueError(f"{fn}: doc_id must have shape {(B, T)}, got {tuple(doc_id.shape)}")
        inputs.append(("doc_id", doc_id))
    if count is not None:
        _check_cuda_tensor("count", count, ("int32",), fn)
        if tuple(int(v) for v in count.shape) != (B,):
            raise ValueError(f"{fn}: count must have shape {(B,)}, got {tuple(count.shape)}")
        inputs.append(("count", count))
    if initial_state is not None:
        _check_cuda_tensor("initial_state", initial_state, ("float32",), fn)
        if tuple(int(v) for v in initial_state.shape) != (B, D):
            raise ValueError(f"{fn}: initial_state must have shape {(B, D)}, got {tuple(initial_state.shape)}")
        inputs.append(("initial_state", initial_state))

    want_final = bool(return_final_state) or (final_state_out is not None)
    all_bufs: list[tuple[str, Any]] = list(inputs)
    out_dt = x_dt
    if out is not None:
        out_dt = _check_cuda_tensor("out", out, _FP32_OR_BF16, fn)
        _check_writable("out", out, fn)
        if tuple(int(v) for v in out.shape) != (B, T, D):
            raise ValueError(f"{fn}: out must have shape {(B, T, D)}, got {tuple(out.shape)}")
        all_bufs.append(("out", out))
    if final_state_out is not None:
        _check_cuda_tensor("final_state_out", final_state_out, ("float32",), fn)
        _check_writable("final_state_out", final_state_out, fn)
        if tuple(int(v) for v in final_state_out.shape) != (B, D):
            raise ValueError(
                f"{fn}: final_state_out must have shape {(B, D)}, got {tuple(final_state_out.shape)}"
            )
        all_bufs.append(("final_state_out", final_state_out))

    dev_idx = _check_same_cuda_device(all_bufs, fn)
    _check_primary_cuda_device(dev_idx, fn)
    if out is not None:
        for in_name, in_buf in inputs:
            if _ranges_overlap(in_buf, out):
                raise ValueError(f"{fn}: out must not overlap {in_name}")
    if final_state_out is not None:
        if out is not None and _ranges_overlap(out, final_state_out):
            raise ValueError(f"{fn}: final_state_out must not overlap out")
        for in_name, in_buf in inputs:
            if _ranges_overlap(in_buf, final_state_out):
                raise ValueError(f"{fn}: final_state_out must not overlap {in_name}")

    stream_ref = _pick_stream_ref(all_bufs)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    eff_target = str(resolve_target(target))
    use_pdl = bool(pdl) and supports_pdl(eff_target)

    tile_d = _ema_fwd_tile_width()
    n_d_tiles = (D + tile_d - 1) // tile_d
    grid_x = B * n_d_tiles
    _validate_grid_x(grid_x, "forward", fn)

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if out is None:
            _check_not_capturing(fn, "output tensor")
            out = alloc_like(stream_ref, (B, T, D), dtype=x_dt)

        if want_final and final_state_out is None:
            _check_not_capturing(fn, "final_state tensor")
            final_state_out = alloc_like(stream_ref, (B, D), dtype="float32")

        launcher = _get_scan_fwd_kernel(eff_target, x_dt, p_dt, out_dt, scalar_p, tile_d=tile_d, pdl=use_pdl)
        sh = resolve_stream_handle(ref=None, stream=eff_stream)
        launcher.launch(
            sh,
            int(x.data_ptr()),
            int(p.data_ptr()),
            int(out.data_ptr()),
            0 if seg_starts is None else int(seg_starts.data_ptr()),
            0 if doc_id is None else int(doc_id.data_ptr()),
            0 if count is None else int(count.data_ptr()),
            0 if initial_state is None else int(initial_state.data_ptr()),
            0 if final_state_out is None else int(final_state_out.data_ptr()),
            int(T),
            int(D),
            int(n_d_tiles),
            int(grid_x),
            keep_tensors=(x, p, out, seg_starts, doc_id, count, initial_state, final_state_out),
        )
        _bump_version(out)
        if final_state_out is not None:
            _bump_version(final_state_out)
        if foreign_ext is not None:
            _record_foreign_stream(out, foreign_ext)
            if final_state_out is not None:
                _record_foreign_stream(final_state_out, foreign_ext)
            for _, in_buf in inputs:
                _record_foreign_stream(in_buf, foreign_ext)

    return (out, final_state_out) if want_final else out


def gated_ema_scan_bwd(
    dh: Any,
    x: Any,
    p: Any,
    h: Any,
    *,
    seg_starts: Any = None,
    doc_id: Any = None,
    count: Any = None,
    initial_state: Any = None,
    dx: Any = None,
    dp: Any = None,
    d_initial_state: Any = None,
    workspace: EMABwdWorkspace | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> tuple[Any, Any, Any]:
    """Run exact deterministic CuTe DSL Layer-2 AOT reverse-scan backward for ``gated_ema_scan``.

    Returns ``(dx, dp, d_initial_state)`` where ``d_initial_state`` is ``float32[B, D]`` if
    ``initial_state`` or ``d_initial_state`` is provided, else ``None``.
    Zero floating-point ``atomicAdd``; 0-allocation inside ``CUDAGraph`` when ``dx``, ``dp``,
    ``d_initial_state`` (if needed), and ``workspace`` (when ``p`` is scalar ``[B, T]`` or
    ``[B, T, 1]``) are pre-allocated. Uses barrier-free 32-thread/1-warp tiles by default
    (and automatically adapts to ``tile_d=128`` if a caller passes a legacy 128-tile workspace).
    """
    fn = "gated_ema_scan_bwd"
    if len(x.shape) != 3:
        raise ValueError(f"{fn}: x must be 3-D [B, T, D], got {tuple(x.shape)}")
    B = _require_pos_int(x.shape[0], "B", fn)
    T = _require_pos_int(x.shape[1], "T", fn)
    D = _require_pos_int(x.shape[2], "D", fn)

    dh_dt = _check_cuda_tensor("dh", dh, _FP32_OR_BF16, fn)
    x_dt = _check_cuda_tensor("x", x, _FP32_OR_BF16, fn)
    p_dt = _check_cuda_tensor("p", p, _FP32_OR_BF16, fn)
    h_dt = _check_cuda_tensor("h", h, _FP32_OR_BF16, fn)

    if tuple(int(v) for v in dh.shape) != (B, T, D):
        raise ValueError(f"{fn}: dh must have shape {(B, T, D)}, got {tuple(dh.shape)}")
    if tuple(int(v) for v in h.shape) != (B, T, D):
        raise ValueError(f"{fn}: h must have shape {(B, T, D)}, got {tuple(h.shape)}")
    p_shape = tuple(int(v) for v in p.shape)
    scalar_p = _classify_p_shape(p_shape, B, T, D, fn)

    inputs: list[tuple[str, Any]] = [("dh", dh), ("x", x), ("p", p), ("h", h)]
    if seg_starts is not None:
        _check_cuda_tensor("seg_starts", seg_starts, ("int32",), fn)
        if tuple(int(v) for v in seg_starts.shape) != (B, T):
            raise ValueError(f"{fn}: seg_starts must have shape {(B, T)}, got {tuple(seg_starts.shape)}")
        inputs.append(("seg_starts", seg_starts))
    if doc_id is not None:
        _check_cuda_tensor("doc_id", doc_id, ("int32",), fn)
        if tuple(int(v) for v in doc_id.shape) != (B, T):
            raise ValueError(f"{fn}: doc_id must have shape {(B, T)}, got {tuple(doc_id.shape)}")
        inputs.append(("doc_id", doc_id))
    if count is not None:
        _check_cuda_tensor("count", count, ("int32",), fn)
        if tuple(int(v) for v in count.shape) != (B,):
            raise ValueError(f"{fn}: count must have shape {(B,)}, got {tuple(count.shape)}")
        inputs.append(("count", count))
    if initial_state is not None:
        _check_cuda_tensor("initial_state", initial_state, ("float32",), fn)
        if tuple(int(v) for v in initial_state.shape) != (B, D):
            raise ValueError(f"{fn}: initial_state must have shape {(B, D)}, got {tuple(initial_state.shape)}")
        inputs.append(("initial_state", initial_state))

    tile_d = _ema_bwd_tile_width(scalar_p)
    all_bufs: list[tuple[str, Any]] = list(inputs)
    if workspace is not None:
        if not isinstance(workspace, EMABwdWorkspace):
            raise TypeError(f"{fn}: workspace must be an EMABwdWorkspace, got {type(workspace).__name__}")
        workspace.validate(B, T, D)
        all_bufs.append(("workspace.dp_scratch", workspace.dp_scratch))
        if scalar_p:
            tile_d = _resolve_workspace_tile_d(workspace, D)

    dx_dt = x_dt
    if dx is not None:
        dx_dt = _check_cuda_tensor("dx", dx, _FP32_OR_BF16, fn)
        _check_writable("dx", dx, fn)
        if tuple(int(v) for v in dx.shape) != (B, T, D):
            raise ValueError(f"{fn}: dx must have shape {(B, T, D)}, got {tuple(dx.shape)}")
        all_bufs.append(("dx", dx))

    dp_dt = p_dt
    if dp is not None:
        dp_dt = _check_cuda_tensor("dp", dp, _FP32_OR_BF16, fn)
        _check_writable("dp", dp, fn)
        if tuple(int(v) for v in dp.shape) != p_shape:
            raise ValueError(f"{fn}: dp must have shape {p_shape}, got {tuple(dp.shape)}")
        all_bufs.append(("dp", dp))

    want_d_init = (initial_state is not None) or (d_initial_state is not None)
    if d_initial_state is not None:
        _check_cuda_tensor("d_initial_state", d_initial_state, ("float32",), fn)
        _check_writable("d_initial_state", d_initial_state, fn)
        if tuple(int(v) for v in d_initial_state.shape) != (B, D):
            raise ValueError(
                f"{fn}: d_initial_state must have shape {(B, D)}, got {tuple(d_initial_state.shape)}"
            )
        all_bufs.append(("d_initial_state", d_initial_state))

    dev_idx = _check_same_cuda_device(all_bufs, fn)
    _check_primary_cuda_device(dev_idx, fn)

    stream_ref = _pick_stream_ref(all_bufs)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    eff_target = str(resolve_target(target))
    use_pdl = bool(pdl) and supports_pdl(eff_target)

    n_d_tiles = (D + tile_d - 1) // tile_d
    grid_bwd = B * n_d_tiles
    grid_red = B * T
    _validate_grid_x(grid_bwd, "backward", fn)
    if scalar_p:
        _validate_grid_x(grid_red, "dp_reduce", fn)

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if dx is None:
            _check_not_capturing(fn, "dx tensor")
            dx = alloc_like(stream_ref, (B, T, D), dtype=x_dt)

        if dp is None:
            _check_not_capturing(fn, "dp tensor")
            dp = alloc_like(stream_ref, p_shape, dtype=p_dt)

        if want_d_init and d_initial_state is None:
            _check_not_capturing(fn, "d_initial_state tensor")
            d_initial_state = alloc_like(stream_ref, (B, D), dtype="float32")

        dp_scratch: Any = None
        if workspace is not None:
            dp_scratch = workspace.dp_scratch
        elif scalar_p:
            _check_not_capturing(fn, "EMABwdWorkspace (dp_scratch for scalar gate reduction)")
            dp_scratch = alloc_like(stream_ref, (B, T, n_d_tiles), dtype="float32")

        outputs: list[tuple[str, Any]] = [("dx", dx), ("dp", dp)]
        if d_initial_state is not None:
            outputs.append(("d_initial_state", d_initial_state))
        if dp_scratch is not None:
            outputs.append(("dp_scratch", dp_scratch))

        for i in range(len(outputs)):
            o_name, o_buf = outputs[i]
            for j in range(i + 1, len(outputs)):
                if _ranges_overlap(o_buf, outputs[j][1]):
                    raise ValueError(f"{fn}: {o_name} and {outputs[j][0]} must not overlap")
            for in_name, in_buf in inputs:
                if _ranges_overlap(o_buf, in_buf):
                    raise ValueError(f"{fn}: {o_name} must not overlap {in_name}")

        dp_stage1 = dp_scratch if scalar_p else dp
        sh = resolve_stream_handle(ref=None, stream=eff_stream)
        bwd_launcher = _get_scan_bwd_kernel(
            eff_target, x_dt, p_dt, h_dt, dh_dt, dx_dt, dp_dt, scalar_p, tile_d=tile_d, pdl=use_pdl
        )
        red_launcher = _get_dp_reduce_kernel(eff_target, dp_dt, pdl=use_pdl) if scalar_p else None
        bwd_launcher.launch(
            sh,
            int(x.data_ptr()),
            int(p.data_ptr()),
            int(h.data_ptr()),
            int(dh.data_ptr()),
            int(dx.data_ptr()),
            int(dp_stage1.data_ptr()),
            0 if seg_starts is None else int(seg_starts.data_ptr()),
            0 if doc_id is None else int(doc_id.data_ptr()),
            0 if count is None else int(count.data_ptr()),
            0 if initial_state is None else int(initial_state.data_ptr()),
            0 if d_initial_state is None else int(d_initial_state.data_ptr()),
            int(T),
            int(D),
            int(n_d_tiles),
            int(grid_bwd),
            keep_tensors=(
                x,
                p,
                h,
                dh,
                dx,
                dp_stage1,
                dp,
                seg_starts,
                doc_id,
                count,
                initial_state,
                d_initial_state,
                workspace,
            ),
        )

        if red_launcher is not None:
            red_launcher.launch(
                sh,
                int(dp_scratch.data_ptr()),
                int(dp.data_ptr()),
                int(n_d_tiles),
                int(grid_red),
                keep_tensors=(dp_scratch, dp, workspace),
            )

        for _, o_buf in outputs:
            _bump_version(o_buf)
            _record_foreign_stream(o_buf, foreign_ext)
        if foreign_ext is not None:
            for _, in_buf in inputs:
                _record_foreign_stream(in_buf, foreign_ext)

    return dx, dp, d_initial_state


def gated_ema_step(
    state: Any,
    x_t: Any,
    p_t: Any,
    *,
    reset_flag: Any = None,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
):
    """Run O(1) CuTe DSL Layer-2 AOT recurrent decode step updating FP32 ``state[B, D]`` in-place.

    Updates ``state[b, d] = (1 - p) * h_prev + p * x_t[b, d]`` where ``h_prev = 0`` if
    ``reset_flag[b] != 0`` else ``state[b, d]``. If ``out`` is provided, writes ``h_new``
    (cast to ``out``'s dtype) to ``out`` and returns ``out``; otherwise returns ``state``.
    Performs zero dynamic allocations and is 100% ``CUDAGraph``-safe.
    """
    fn = "gated_ema_step"
    if len(state.shape) != 2:
        raise ValueError(f"{fn}: state must be 2-D [B, D], got {tuple(state.shape)}")
    B = _require_pos_int(state.shape[0], "B", fn)
    D = _require_pos_int(state.shape[1], "D", fn)

    _check_cuda_tensor("state", state, ("float32",), fn)
    _check_writable("state", state, fn)
    x_dt = _check_cuda_tensor("x_t", x_t, _FP32_OR_BF16, fn)
    p_dt = _check_cuda_tensor("p_t", p_t, _FP32_OR_BF16, fn)
    if tuple(int(v) for v in x_t.shape) != (B, D):
        raise ValueError(f"{fn}: x_t must have shape {(B, D)}, got {tuple(x_t.shape)}")
    scalar_p = _classify_step_p_shape(tuple(int(v) for v in p_t.shape), B, D, fn)

    all_bufs: list[tuple[str, Any]] = [("state", state), ("x_t", x_t), ("p_t", p_t)]
    if reset_flag is not None:
        _check_cuda_tensor("reset_flag", reset_flag, ("int32",), fn)
        if tuple(int(v) for v in reset_flag.shape) != (B,):
            raise ValueError(f"{fn}: reset_flag must have shape {(B,)}, got {tuple(reset_flag.shape)}")
        all_bufs.append(("reset_flag", reset_flag))

    for in_name, in_buf in all_bufs[1:]:
        if _ranges_overlap(state, in_buf):
            raise ValueError(f"{fn}: state must not overlap {in_name}")

    out_ptr_val = 0
    out_dt = x_dt
    if out is not None:
        out_dt = _check_cuda_tensor("out", out, _FP32_OR_BF16, fn)
        _check_writable("out", out, fn)
        if tuple(int(v) for v in out.shape) != (B, D):
            raise ValueError(f"{fn}: out must have shape {(B, D)}, got {tuple(out.shape)}")
        all_bufs.append(("out", out))
        for in_name, in_buf in all_bufs[1:-1]:
            if _ranges_overlap(out, in_buf):
                raise ValueError(f"{fn}: out must not overlap {in_name}")
        if _is_exact_same_buffer(out, state):
            out_ptr_val = 0
        elif _ranges_overlap(out, state):
            raise ValueError(f"{fn}: out must not partially overlap state")
        else:
            out_ptr_val = int(out.data_ptr())

    dev_idx = _check_same_cuda_device(all_bufs, fn)
    _check_primary_cuda_device(dev_idx, fn)

    stream_ref = _pick_stream_ref(all_bufs)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    eff_target = str(resolve_target(target))

    n_d_tiles = (D + _CTA_D_STEP - 1) // _CTA_D_STEP
    grid_x = B * n_d_tiles
    _validate_grid_x(grid_x, "step", fn)

    step_launcher = _get_step_kernel(eff_target, x_dt, p_dt, out_dt, scalar_p)
    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        sh = resolve_stream_handle(ref=None, stream=eff_stream)
        step_launcher.launch(
            sh,
            int(state.data_ptr()),
            int(x_t.data_ptr()),
            int(p_t.data_ptr()),
            0 if reset_flag is None else int(reset_flag.data_ptr()),
            out_ptr_val,
            int(D),
            int(n_d_tiles),
            int(grid_x),
            keep_tensors=(state, x_t, p_t, reset_flag, out),
        )
        _bump_version(state)
        if out is not None and not _is_exact_same_buffer(out, state):
            _bump_version(out)
        if foreign_ext is not None:
            for _, buf in all_bufs:
                _record_foreign_stream(buf, foreign_ext)
    return state if out is None else out


# ---------------------------------------------------------------------------
# 5. Pure-NumPy Float64 Reference Oracles
# ---------------------------------------------------------------------------


def gated_ema_scan_reference_f64(
    x: np.ndarray,
    p: np.ndarray,
    *,
    seg_starts: np.ndarray | None = None,
    doc_id: np.ndarray | None = None,
    count: np.ndarray | None = None,
    initial_state: np.ndarray | None = None,
    return_final_state: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Exact pure-NumPy ``float64`` forward oracle for segmented causal 1st-order gated EMA scan."""
    fn = "gated_ema_scan_reference_f64"
    x_arr = np.asarray(x, dtype=np.float64)
    p_arr = np.asarray(p, dtype=np.float64)
    if x_arr.ndim != 3:
        raise ValueError(f"{fn}: x must be 3-D [B, T, D], got {x_arr.shape}")
    B, T, D = x_arr.shape
    if B <= 0 or T <= 0 or D <= 0:
        raise ValueError(f"{fn}: B, T, D must be positive, got {(B, T, D)}")
    scalar_p = _classify_p_shape(tuple(p_arr.shape), B, T, D, fn)
    p_full = np.broadcast_to(p_arr[:, :, None] if p_arr.ndim == 2 else p_arr, (B, T, D))

    seg_arr = None if seg_starts is None else np.asarray(seg_starts, dtype=np.int64)
    if seg_arr is not None and seg_arr.shape != (B, T):
        raise ValueError(f"{fn}: seg_starts must have shape {(B, T)}, got {seg_arr.shape}")
    doc_arr = None if doc_id is None else np.asarray(doc_id, dtype=np.int64)
    if doc_arr is not None and doc_arr.shape != (B, T):
        raise ValueError(f"{fn}: doc_id must have shape {(B, T)}, got {doc_arr.shape}")
    cnt_arr = None if count is None else np.asarray(count, dtype=np.int64)
    if cnt_arr is not None and cnt_arr.shape != (B,):
        raise ValueError(f"{fn}: count must have shape {(B,)}, got {cnt_arr.shape}")
    init_arr = None if initial_state is None else np.asarray(initial_state, dtype=np.float64)
    if init_arr is not None and init_arr.shape != (B, D):
        raise ValueError(f"{fn}: initial_state must have shape {(B, D)}, got {init_arr.shape}")
    _ = scalar_p

    out = np.zeros((B, T, D), dtype=np.float64)
    final_state = np.zeros((B, D), dtype=np.float64)

    for b in range(B):
        active_len = T if cnt_arr is None else max(0, min(int(cnt_arr[b]), T))
        h_state = np.zeros((D,), dtype=np.float64) if init_arr is None else init_arr[b].copy()
        prev_doc = 0
        for t in range(T):
            if t >= active_len:
                out[b, t, :] = 0.0
                continue
            if doc_arr is not None:
                cur_doc = int(doc_arr[b, t])
                if cur_doc < 0:
                    h_state[...] = 0.0
                    out[b, t, :] = 0.0
                    prev_doc = cur_doc
                    continue
                doc_reset = (t > 0) and (cur_doc != prev_doc)
                prev_doc = cur_doc
            else:
                doc_reset = False

            seg_reset = (seg_arr is not None) and (int(seg_arr[b, t]) != 0)
            h_prev = np.zeros((D,), dtype=np.float64) if (doc_reset or seg_reset) else h_state
            pv = p_full[b, t, :]
            h_state = (1.0 - pv) * h_prev + pv * x_arr[b, t, :]
            out[b, t, :] = h_state
        final_state[b, :] = h_state

    return (out, final_state) if return_final_state else out


def gated_ema_scan_bwd_reference_f64(
    dh: np.ndarray,
    x: np.ndarray,
    p: np.ndarray,
    h: np.ndarray | None = None,
    *,
    seg_starts: np.ndarray | None = None,
    doc_id: np.ndarray | None = None,
    count: np.ndarray | None = None,
    initial_state: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Exact pure-NumPy ``float64`` analytic reverse-scan backward oracle for segmented gated EMA.

    Returns ``(dx, dp, d_initial_state)`` where ``dp`` matches ``p.shape`` and ``d_initial_state``
    is ``float64[B, D]`` when ``initial_state is not None`` else ``None``.
    """
    fn = "gated_ema_scan_bwd_reference_f64"
    dh_arr = np.asarray(dh, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    p_arr = np.asarray(p, dtype=np.float64)
    if x_arr.ndim != 3:
        raise ValueError(f"{fn}: x must be 3-D [B, T, D], got {x_arr.shape}")
    B, T, D = x_arr.shape
    if dh_arr.shape != (B, T, D):
        raise ValueError(f"{fn}: dh must have shape {(B, T, D)}, got {dh_arr.shape}")
    p_shape = tuple(p_arr.shape)
    scalar_p = _classify_p_shape(p_shape, B, T, D, fn)
    p_full = np.broadcast_to(p_arr[:, :, None] if p_arr.ndim == 2 else p_arr, (B, T, D))

    seg_arr = None if seg_starts is None else np.asarray(seg_starts, dtype=np.int64)
    if seg_arr is not None and seg_arr.shape != (B, T):
        raise ValueError(f"{fn}: seg_starts must have shape {(B, T)}, got {seg_arr.shape}")
    doc_arr = None if doc_id is None else np.asarray(doc_id, dtype=np.int64)
    if doc_arr is not None and doc_arr.shape != (B, T):
        raise ValueError(f"{fn}: doc_id must have shape {(B, T)}, got {doc_arr.shape}")
    cnt_arr = None if count is None else np.asarray(count, dtype=np.int64)
    if cnt_arr is not None and cnt_arr.shape != (B,):
        raise ValueError(f"{fn}: count must have shape {(B,)}, got {cnt_arr.shape}")
    init_arr = None if initial_state is None else np.asarray(initial_state, dtype=np.float64)
    if init_arr is not None and init_arr.shape != (B, D):
        raise ValueError(f"{fn}: initial_state must have shape {(B, D)}, got {init_arr.shape}")

    if h is None:
        h_arr = gated_ema_scan_reference_f64(
            x_arr, p_arr, seg_starts=seg_arr, doc_id=doc_arr, count=cnt_arr, initial_state=init_arr
        )
        assert isinstance(h_arr, np.ndarray)
    else:
        h_arr = np.asarray(h, dtype=np.float64)
        if h_arr.shape != (B, T, D):
            raise ValueError(f"{fn}: h must have shape {(B, T, D)}, got {h_arr.shape}")

    dx = np.zeros((B, T, D), dtype=np.float64)
    dp_elem = np.zeros((B, T, D), dtype=np.float64)
    d_init = None if init_arr is None else np.zeros((B, D), dtype=np.float64)

    for b in range(B):
        active_len = T if cnt_arr is None else max(0, min(int(cnt_arr[b]), T))
        carry = np.zeros((D,), dtype=np.float64)
        for t in range(T - 1, -1, -1):
            if t >= active_len or (doc_arr is not None and int(doc_arr[b, t]) < 0):
                carry[...] = 0.0
                dx[b, t, :] = 0.0
                dp_elem[b, t, :] = 0.0
                continue

            is_reset = False
            if doc_arr is not None and t > 0 and int(doc_arr[b, t]) != int(doc_arr[b, t - 1]):
                is_reset = True
            if seg_arr is not None and int(seg_arr[b, t]) != 0:
                is_reset = True

            if is_reset:
                h_prev = np.zeros((D,), dtype=np.float64)
            elif t == 0:
                h_prev = np.zeros((D,), dtype=np.float64) if init_arr is None else init_arr[b]
            else:
                h_prev = h_arr[b, t - 1, :]

            pv = p_full[b, t, :]
            g_bar = dh_arr[b, t, :] + carry
            dx[b, t, :] = pv * g_bar
            dp_elem[b, t, :] = g_bar * (x_arr[b, t, :] - h_prev)
            carry = np.zeros((D,), dtype=np.float64) if is_reset else (1.0 - pv) * g_bar

        if d_init is not None:
            d_init[b, :] = carry

    if scalar_p:
        dp_sum = dp_elem.sum(axis=-1)
        dp = dp_sum.reshape(p_shape)
    else:
        dp = dp_elem

    return dx, dp, d_init


def gated_ema_step_reference_f64(
    state: np.ndarray,
    x_t: np.ndarray,
    p_t: np.ndarray,
    *,
    reset_flag: np.ndarray | None = None,
) -> np.ndarray:
    """Exact pure-NumPy ``float64`` single-step decode oracle matching ``gated_ema_step``."""
    fn = "gated_ema_step_reference_f64"
    st = np.asarray(state, dtype=np.float64)
    xv = np.asarray(x_t, dtype=np.float64)
    pv = np.asarray(p_t, dtype=np.float64)
    if st.ndim != 2 or xv.shape != st.shape:
        raise ValueError(f"{fn}: state and x_t must both have shape [B, D], got {st.shape}, {xv.shape}")
    B, D = st.shape
    _classify_step_p_shape(tuple(pv.shape), B, D, fn)
    p_full = np.broadcast_to(pv[:, None] if pv.ndim == 1 else pv, (B, D))

    if reset_flag is not None:
        rst = np.asarray(reset_flag, dtype=np.int64)
        if rst.shape != (B,):
            raise ValueError(f"{fn}: reset_flag must have shape {(B,)}, got {rst.shape}")
        h_prev = np.where(rst[:, None] != 0, 0.0, st)
    else:
        h_prev = st
    return (1.0 - p_full) * h_prev + p_full * xv
