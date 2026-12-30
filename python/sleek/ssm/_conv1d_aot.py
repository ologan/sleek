# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Layer-2 CuTe-AOT compilation helpers and spec builders for Causal Depthwise 1-D Conv.

All 11 kernels compile on CPU via :func:`sleek._aot.compile_cute_factory_aot` from
:mod:`sleek.ssm._conv1d_cute` (zero raw PTX entry strings, ``0 B`` local-memory stack spills,
``fence_lint`` / ``pdl_lint`` clean across ``sm_120a``, ``sm_100a``, ``sm_100f``, ``sm_103f``,
and ``sm_107f``).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .._aot import AotArtifact, compile_cute_factory_aot
from ..ptx import dtype_name, supports_pdl, supports_v8_256b
from ._fwd import (
    _require_int_dim,
    _validate_f32_or_bf16,
    _validate_target,
)

_CUTE_MOD_NAME = "sleek.ssm._conv1d_cute"
_CUTE_MOD_FILE = Path(__file__).resolve().with_name("_conv1d_cute.py")

_L2_WARP_DIMS = (32, 64, 128, 256)
_VALID_KERNEL_SIZES = (2, 3, 4)
_FP32_BF16_F16 = ("float32", "bfloat16", "float16")
_MAX_GRID_Y = 65535
_MAX_GRID_Z = 65535
_MAX_CHANNELS_2D = _MAX_GRID_Y * 256
_BLOCK_D = 32
_WARPS_T = 4
_MIN_WARP_TILE_T = 32


def _pdl_tag(pdl: bool) -> str:
    return "" if pdl else "_nopdl"


def _validate_kernel_size(kernel_size: int, fn_name: str) -> int:
    k = _require_int_dim(kernel_size, "kernel_size", fn_name)
    if k not in _VALID_KERNEL_SIZES:
        raise ValueError(
            f"{fn_name}: kernel_size must be in {_VALID_KERNEL_SIZES}, got {kernel_size!r}"
        )
    return k


def _validate_conv_dtype(dt: Any, name: str, fn_name: str) -> str:
    norm = dtype_name(dt)
    if norm not in _FP32_BF16_F16:
        raise TypeError(f"{fn_name}: {name} must be float32, bfloat16, or float16, got {norm}")
    return norm


def _elem_bytes(dt: str) -> int:
    return 4 if dt == "float32" else 2


def _elem_shift(dt: str) -> int:
    return 2 if dt == "float32" else 1


def _compile_conv1d_aot(
    qualname: str,
    *,
    factory_kwargs: dict[str, Any],
    target: str,
    name: str,
) -> AotArtifact:
    return compile_cute_factory_aot(
        _CUTE_MOD_NAME,
        qualname,
        factory_kwargs=factory_kwargs,
        target=target,
        name=name,
        allow_spill=False,
        mod_file=_CUTE_MOD_FILE,
        frontend_next=True,
    )


# ---------------------------------------------------------------------------
# 1. Layer-2 CuTe-AOT Spec + Artifact Builders (Shared by Runtime & Shims)
# ---------------------------------------------------------------------------


def _fwd_aot_spec(
    target: str,
    *,
    kernel_size: int = 4,
    dtype: str = "float32",
    weight_dtype: str | None = None,
    has_bias: bool = False,
    bias_dtype: str | None = None,
    silu: bool = True,
    has_doc_id: bool = False,
    has_state_in: bool = False,
    state_in_dtype: str | None = None,
    vec2: bool = False,
    pdl: bool = True,
    fn_name: str = "conv1d_aot_spec",
    allow_f16: bool = True,
) -> tuple[str, str, dict[str, Any], str]:
    tgt = _validate_target(target)
    K = _validate_kernel_size(kernel_size, fn_name)
    dt_val = _validate_conv_dtype if allow_f16 else _validate_f32_or_bf16
    x_dt = dt_val(dtype, "dtype", fn_name)
    w_dt = dt_val(x_dt if weight_dtype is None else weight_dtype, "weight_dtype", fn_name)
    b_dt = dt_val(w_dt if bias_dtype is None else bias_dtype, "bias_dtype", fn_name)
    st_in_dt = dt_val(x_dt if state_in_dtype is None else state_in_dtype, "state_in_dtype", fn_name)
    use_doc = bool(has_doc_id)
    use_state_in = bool(has_state_in)
    eff_b_dt = b_dt if has_bias else w_dt
    eff_st_in_dt = st_in_dt if use_state_in else x_dt
    use_pdl = bool(pdl) and supports_pdl(tgt)
    b_tag = f"_b{eff_b_dt}" if has_bias else ""
    silu_tag = "_silu" if silu else ""
    doc_tag = "_doc" if use_doc else ""
    si_tag = f"_si{eff_st_in_dt}" if use_state_in else ""
    v2_tag = "_v2" if vec2 else ""
    ename = (
        f"sleek_causal_conv1d_fwd_k{K}_{x_dt}_w{w_dt}{b_tag}{silu_tag}"
        f"{doc_tag}{si_tag}{v2_tag}{_pdl_tag(use_pdl)}"
    )
    kw = {
        "kernel_size": K,
        "dtype": x_dt,
        "weight_dtype": w_dt,
        "has_bias": bool(has_bias),
        "bias_dtype": eff_b_dt,
        "silu": bool(silu),
        "has_doc_id": use_doc,
        "has_state_in": use_state_in,
        "state_in_dtype": eff_st_in_dt,
        "vec2": bool(vec2),
        "pdl": use_pdl,
    }
    return tgt, "make_causal_conv1d_fwd_kernel", kw, ename


def _bwd_fused_aot_spec(
    target: str,
    *,
    kernel_size: int = 4,
    dtype: str = "bfloat16",
    weight_dtype: str | None = None,
    has_bias: bool = False,
    bias_dtype: str | None = None,
    silu: bool = True,
    has_doc_id: bool = False,
    vec2: bool = False,
    pdl: bool = True,
) -> tuple[str, str, dict[str, Any], str]:
    fn = "conv1d_aot_spec"
    tgt = _validate_target(target)
    K = _validate_kernel_size(kernel_size, fn)
    x_dt = _validate_conv_dtype(dtype, "dtype", fn)
    w_dt = _validate_conv_dtype(x_dt if weight_dtype is None else weight_dtype, "weight_dtype", fn)
    b_dt = _validate_conv_dtype(w_dt if bias_dtype is None else bias_dtype, "bias_dtype", fn)
    eff_b_dt = b_dt if has_bias else w_dt
    use_pdl = bool(pdl) and supports_pdl(tgt)
    b_tag = f"_b{eff_b_dt}" if has_bias else ""
    silu_tag = "_silu" if silu else ""
    doc_tag = "_doc" if has_doc_id else ""
    v2_tag = "_v2" if vec2 else ""
    ename = f"sleek_causal_conv1d_bwd_fused_k{K}_{x_dt}_w{w_dt}{b_tag}{silu_tag}{doc_tag}{v2_tag}{_pdl_tag(use_pdl)}"
    kw = {
        "kernel_size": K,
        "dtype": x_dt,
        "weight_dtype": w_dt,
        "has_bias": bool(has_bias),
        "bias_dtype": eff_b_dt,
        "silu": bool(silu),
        "has_doc_id": bool(has_doc_id),
        "vec2": bool(vec2),
        "pdl": use_pdl,
    }
    return tgt, "make_causal_conv1d_bwd_fused_kernel", kw, ename


def _bwd_reduce_aot_spec(
    target: str,
    *,
    kernel_size: int = 4,
    has_bias: bool = False,
    dw_dtype: str = "float32",
    dbias_dtype: str = "float32",
    pdl: bool = True,
) -> tuple[str, str, dict[str, Any], str]:
    fn = "conv1d_aot_spec"
    tgt = _validate_target(target)
    K = _validate_kernel_size(kernel_size, fn)
    dw_dt = _validate_conv_dtype(dw_dtype, "dw_dtype", fn)
    db_dt = _validate_conv_dtype(dbias_dtype, "dbias_dtype", fn)
    eff_db_dt = db_dt if has_bias else "float32"
    use_pdl = bool(pdl) and supports_pdl(tgt)
    b_tag = f"_db{eff_db_dt}" if has_bias else ""
    ename = f"sleek_causal_conv1d_bwd_reduce_k{K}_dw{dw_dt}{b_tag}{_pdl_tag(use_pdl)}"
    kw = {
        "kernel_size": K,
        "has_bias": bool(has_bias),
        "dw_dtype": dw_dt,
        "dbias_dtype": eff_db_dt,
        "pdl": use_pdl,
    }
    return tgt, "make_causal_conv1d_bwd_reduce_kernel", kw, ename


def _bwd_dx_aot_spec(
    target: str,
    *,
    kernel_size: int = 4,
    dtype: str = "float32",
    weight_dtype: str | None = None,
    has_bias: bool = False,
    bias_dtype: str | None = None,
    silu: bool = True,
    has_doc_id: bool = False,
    vec2: bool = False,
    pdl: bool = True,
    fn_name: str = "conv1d_aot_spec",
    allow_f16: bool = True,
) -> tuple[str, str, dict[str, Any], str]:
    tgt = _validate_target(target)
    K = _validate_kernel_size(kernel_size, fn_name)
    dt_val = _validate_conv_dtype if allow_f16 else _validate_f32_or_bf16
    x_dt = dt_val(dtype, "dtype", fn_name)
    w_dt = dt_val(x_dt if weight_dtype is None else weight_dtype, "weight_dtype", fn_name)
    b_dt = dt_val(w_dt if bias_dtype is None else bias_dtype, "bias_dtype", fn_name)
    eff_bias = bool(has_bias) and bool(silu)
    eff_b_dt = b_dt if eff_bias else w_dt
    use_pdl = bool(pdl) and supports_pdl(tgt)
    b_tag = f"_b{eff_b_dt}" if eff_bias else ""
    silu_tag = "_silu" if silu else ""
    doc_tag = "_doc" if has_doc_id else ""
    v2_tag = "_v2" if vec2 else ""
    ename = f"sleek_causal_conv1d_bwd_dx_k{K}_{x_dt}_w{w_dt}{b_tag}{silu_tag}{doc_tag}{v2_tag}{_pdl_tag(use_pdl)}"
    kw = {
        "kernel_size": K,
        "dtype": x_dt,
        "weight_dtype": w_dt,
        "has_bias": eff_bias,
        "bias_dtype": eff_b_dt,
        "silu": bool(silu),
        "has_doc_id": bool(has_doc_id),
        "vec2": bool(vec2),
        "pdl": use_pdl,
    }
    return tgt, "make_causal_conv1d_bwd_dx_kernel", kw, ename


def _bwd_dw_aot_spec(
    target: str,
    *,
    kernel_size: int = 4,
    dtype: str = "float32",
    weight_dtype: str | None = None,
    has_bias: bool = False,
    bias_dtype: str | None = None,
    silu: bool = True,
    has_doc_id: bool = False,
    dw_dtype: str = "float32",
    dbias_dtype: str = "float32",
    pdl: bool = True,
) -> tuple[str, str, dict[str, Any], str]:
    fn = "conv1d_aot_spec"
    tgt = _validate_target(target)
    K = _validate_kernel_size(kernel_size, fn)
    x_dt = _validate_conv_dtype(dtype, "dtype", fn)
    w_dt = _validate_conv_dtype(x_dt if weight_dtype is None else weight_dtype, "weight_dtype", fn)
    b_dt = _validate_conv_dtype(w_dt if bias_dtype is None else bias_dtype, "bias_dtype", fn)
    dw_dt = _validate_conv_dtype(dw_dtype, "dw_dtype", fn)
    db_dt = _validate_conv_dtype(dbias_dtype, "dbias_dtype", fn)
    eff_w_dt = w_dt if silu else x_dt
    eff_b_dt = b_dt if (has_bias and silu) else eff_w_dt
    eff_db_dt = db_dt if has_bias else "float32"
    use_pdl = bool(pdl) and supports_pdl(tgt)
    b_tag = f"_b{eff_b_dt}_db{eff_db_dt}" if has_bias else ""
    silu_tag = "_silu" if silu else ""
    doc_tag = "_doc" if has_doc_id else ""
    ename = (
        f"sleek_causal_conv1d_bwd_dw_k{K}_{x_dt}_w{eff_w_dt}_dw{dw_dt}"
        f"{b_tag}{silu_tag}{doc_tag}{_pdl_tag(use_pdl)}"
    )
    kw = {
        "kernel_size": K,
        "dtype": x_dt,
        "weight_dtype": eff_w_dt,
        "has_bias": bool(has_bias),
        "bias_dtype": eff_b_dt,
        "silu": bool(silu),
        "has_doc_id": bool(has_doc_id),
        "dw_dtype": dw_dt,
        "dbias_dtype": eff_db_dt,
        "pdl": use_pdl,
    }
    return tgt, "make_causal_conv1d_bwd_dw_kernel", kw, ename


def _step_aot_spec(
    target: str,
    *,
    kernel_size: int = 4,
    dtype: str = "float32",
    state_dtype: str | None = None,
    weight_dtype: str | None = None,
    has_bias: bool = False,
    bias_dtype: str | None = None,
    silu: bool = True,
    has_reset: bool = False,
    commit_state: bool = True,
    has_slot_ids: bool = False,
    pdl: bool = True,
) -> tuple[str, str, dict[str, Any], str]:
    fn = "conv1d_aot_spec('step')"
    tgt = _validate_target(target)
    K = _validate_kernel_size(kernel_size, fn)
    x_dt = _validate_conv_dtype(dtype, "dtype", fn)
    st_dt = _validate_conv_dtype(x_dt if state_dtype is None else state_dtype, "state_dtype", fn)
    w_dt = _validate_conv_dtype(x_dt if weight_dtype is None else weight_dtype, "weight_dtype", fn)
    b_dt = _validate_conv_dtype(w_dt if bias_dtype is None else bias_dtype, "bias_dtype", fn)
    eff_b_dt = b_dt if has_bias else w_dt
    commit_f = bool(commit_state)
    slots_f = bool(has_slot_ids)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    b_tag = f"_b{eff_b_dt}" if has_bias else ""
    silu_tag = "_silu" if silu else ""
    rst_tag = "_rst" if has_reset else ""
    ro_tag = "" if commit_f else "_ro"
    slots_tag = "_slots" if slots_f else ""
    ename = (
        f"sleek_causal_conv1d_step_k{K}_{x_dt}_st{st_dt}_w{w_dt}"
        f"{b_tag}{silu_tag}{rst_tag}{ro_tag}{slots_tag}{_pdl_tag(use_pdl)}"
    )
    kw: dict[str, Any] = {
        "kernel_size": K,
        "dtype": x_dt,
        "state_dtype": st_dt,
        "weight_dtype": w_dt,
        "has_bias": bool(has_bias),
        "bias_dtype": eff_b_dt,
        "silu": bool(silu),
        "has_reset": bool(has_reset),
        "commit_state": commit_f,
        "pdl": use_pdl,
    }
    if slots_f:
        kw["has_slot_ids"] = True
    return tgt, "make_causal_conv1d_step_kernel", kw, ename


def _extract_state_aot_spec(
    target: str,
    *,
    dtype: str = "bfloat16",
    state_dtype: str | None = None,
    has_doc_id: bool = False,
    has_state_in: bool = False,
    state_in_dtype: str | None = None,
    pdl: bool = True,
) -> tuple[str, str, dict[str, Any], str]:
    fn = "conv1d_aot_spec('extract_state')"
    tgt = _validate_target(target)
    x_dt = _validate_conv_dtype(dtype, "dtype", fn)
    st_dt = _validate_conv_dtype(x_dt if state_dtype is None else state_dtype, "state_dtype", fn)
    st_in_dt = _validate_conv_dtype(st_dt if state_in_dtype is None else state_in_dtype, "state_in_dtype", fn)
    use_doc = bool(has_doc_id)
    use_state_in = bool(has_state_in)
    eff_st_in_dt = st_in_dt if use_state_in else st_dt
    use_pdl = bool(pdl) and supports_pdl(tgt)
    st_tag = f"_st{st_dt}" if st_dt != x_dt else ""
    doc_tag = "_doc" if use_doc else ""
    si_tag = f"_si{eff_st_in_dt}" if use_state_in else ""
    ename = f"sleek_causal_conv1d_extract_state_{x_dt}{st_tag}{doc_tag}{si_tag}{_pdl_tag(use_pdl)}"
    kw: dict[str, Any] = {
        "dtype": x_dt,
        "state_dtype": st_dt,
        "has_state_in": use_state_in,
        "state_in_dtype": eff_st_in_dt,
        "pdl": use_pdl,
    }
    if use_doc:
        kw["has_doc_id"] = True
    return tgt, "make_causal_conv1d_extract_state_kernel", kw, ename


def _l2norm_step_aot_spec(
    target: str,
    *,
    kernel_size: int = 4,
    dk: int = 64,
    silu: bool = True,
    has_slot_ids: bool = False,
    pdl: bool = True,
) -> tuple[str, str, dict[str, Any], str]:
    fn = "conv1d_aot_spec('l2norm_step')"
    tgt = _validate_target(target)
    K = _validate_kernel_size(kernel_size, fn)
    DK = _require_int_dim(dk, "dk", fn)
    if DK not in (32, 64):
        raise ValueError(f"{fn}: dk must be 32 or 64, got {dk!r}")
    slots_f = bool(has_slot_ids)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    use_l2 = supports_v8_256b(tgt)
    s_tag = "_silu" if silu else ""
    slots_tag = "_slots" if slots_f else ""
    ename = f"sleek_causal_conv1d_l2norm_step_k{K}_dk{DK}{s_tag}{slots_tag}{_pdl_tag(use_pdl)}"
    kw: dict[str, Any] = {"kernel_size": K, "dk": DK, "silu": bool(silu), "pdl": use_pdl, "l2_256b": use_l2}
    if slots_f:
        kw["has_slot_ids"] = True
    return tgt, "make_causal_conv1d_l2norm_step_kernel", kw, ename


def _l2_normalize_strided_aot_spec(
    target: str,
    *,
    dtype: str = "bfloat16",
    out_dtype: str | None = None,
    head_dim: int | None = None,
    pdl: bool = True,
) -> tuple[str, str, dict[str, Any], str]:
    fn = "conv1d_aot_spec('l2norm_strided')"
    tgt = _validate_target(target)
    in_dt = _validate_conv_dtype(dtype, "dtype", fn)
    out_dt = _validate_conv_dtype(in_dt if out_dtype is None else out_dtype, "out_dtype", fn)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    out_tag = f"_o{out_dt}" if out_dt != in_dt else ""
    if head_dim is not None:
        D = _require_int_dim(head_dim, "head_dim", fn)
        if D not in _L2_WARP_DIMS:
            raise ValueError(f"{fn}: head_dim must be None or in {_L2_WARP_DIMS}, got {head_dim!r}")
        use_l2 = supports_v8_256b(tgt)
        ename = f"sleek_l2_normalize_strided_w32_d{D}_{in_dt}{out_tag}{_pdl_tag(use_pdl)}"
        kw = {"dtype": in_dt, "out_dtype": out_dt, "head_dim": D, "pdl": use_pdl, "l2_256b": use_l2}
        return tgt, "make_l2_normalize_strided_warp_kernel", kw, ename
    ename = f"sleek_l2_normalize_strided_{in_dt}{out_tag}{_pdl_tag(use_pdl)}"
    kw = {"dtype": in_dt, "out_dtype": out_dt, "pdl": use_pdl}
    return tgt, "make_l2_normalize_strided_cta_kernel", kw, ename


def _copy_col_slice_aot_spec(
    target: str,
    *,
    dtype: str = "bfloat16",
    pdl: bool = True,
) -> tuple[str, str, dict[str, Any], str]:
    fn = "conv1d_aot_spec('copy_col_slice')"
    tgt = _validate_target(target)
    dt = _validate_conv_dtype(dtype, "dtype", fn)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    ename = f"sleek_copy_col_slice_{dt}{_pdl_tag(use_pdl)}"
    kw = {"dtype": dt, "pdl": use_pdl}
    return tgt, "make_copy_col_slice_kernel", kw, ename
