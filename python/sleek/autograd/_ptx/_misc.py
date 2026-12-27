# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL (Layer-2 AOT) sequence, channel, shift, and L2-norm autograd kernels."""
from __future__ import annotations

from .._cute_norms_rt import generate_cute_w2a_ptx
from ._common import (
    elem_shift,
    ptx_version_for,
    supports_pdl,
    supports_v8_256b,
)

_SEQ_FP32_OR_BF16 = ("float32", "bfloat16", "float16")
_L2_NORM_LOWP = ("bfloat16", "float16")
_L2_NORM_WARP_DIMS: tuple[int, ...] = (32, 64, 128, 256)
_DT_TAG = {"float32": "f32", "bfloat16": "bf16", "float16": "f16"}

# Backwards-compatible aliases (re-exported via _gpu_lower.py / _ptx/__init__.py)
_seq_ptx_version = ptx_version_for
_seq_elem_shift = elem_shift


def _seq_check_dt(dt: str, name: str, op_name: str) -> str:
    if dt not in _SEQ_FP32_OR_BF16:
        raise TypeError(f"GPU {op_name} expects {name} in {_SEQ_FP32_OR_BF16}, got {dt!r}")
    return dt


def _l2_warp_epl(d_size: int) -> int:
    if isinstance(d_size, bool) or not isinstance(d_size, int) or d_size not in _L2_NORM_WARP_DIMS:
        raise ValueError(f"l2_normalize warp kernel requires d_size in {_L2_NORM_WARP_DIMS}, got {d_size!r}")
    return d_size // 32


def _resize_last_dim_ptx(
    target: str,
    *,
    in_dtype: str,
    out_dtype: str,
    col_offset: int | None = 0,
    pdl: bool = False,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for last-axis zero-pad or column-slice kernel."""
    in_dt = _seq_check_dt(in_dtype, "in", "resize_last_dim")
    out_dt = _seq_check_dt(out_dtype, "out", "resize_last_dim")
    use_pdl = bool(pdl) and supports_pdl(target)
    runtime_off = col_offset is None
    if not runtime_off:
        if isinstance(col_offset, bool) or not isinstance(col_offset, int) or col_offset < 0:
            raise ValueError(f"_resize_last_dim_ptx: col_offset must be None or a non-negative int, got {col_offset!r}")
    off_tag = "_off" if runtime_off else (f"_off{col_offset}" if col_offset else "")
    name = f"w2a_resize_last_dim_{_DT_TAG[in_dt]}_{_DT_TAG[out_dt]}{off_tag}{'_pdl' if use_pdl else ''}"
    return generate_cute_w2a_ptx(
        "misc",
        "make_resize_last_dim",
        factory_kwargs={"in_dtype": in_dt, "out_dtype": out_dt, "col_offset": col_offset, "pdl": use_pdl},
        target=str(target),
        name=name,
    )


def _l2_normalize_fwd_ptx(
    target: str,
    *,
    in_dtype: str,
    out_dtype: str,
    src_stride: int | None = None,
    col_offset: int = 0,
    strided: bool = False,
    pdl: bool = False,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for 256-thread CTA-per-row L2 normalization forward."""
    in_dt = _seq_check_dt(in_dtype, "x", "l2_normalize")
    out_dt = _seq_check_dt(out_dtype, "out", "l2_normalize")
    use_pdl = bool(pdl) and supports_pdl(target)
    if src_stride is not None and (isinstance(src_stride, bool) or not isinstance(src_stride, int) or src_stride <= 0):
        raise ValueError(f"_l2_normalize_fwd_ptx: src_stride must be a positive int, got {src_stride!r}")
    if isinstance(col_offset, bool) or not isinstance(col_offset, int) or col_offset < 0:
        raise ValueError(f"_l2_normalize_fwd_ptx: col_offset must be a non-negative int, got {col_offset!r}")
    pdl_tag = "_pdl" if use_pdl else ""
    if strided:
        name = f"w2a_l2_norm_fwd_strided_{_DT_TAG[in_dt]}_{_DT_TAG[out_dt]}{pdl_tag}"
        sym = f"sleek_l2_norm_fwd_strided_{in_dt}_{out_dt}{pdl_tag}"
    else:
        ss_tag = f"_ss{src_stride}" if src_stride is not None else ""
        off_tag = f"_off{col_offset}" if col_offset else ""
        name = f"w2a_l2_norm_fwd_{_DT_TAG[in_dt]}_{_DT_TAG[out_dt]}{ss_tag}{off_tag}{pdl_tag}"
        sym = f"sleek_l2_norm_fwd_{in_dt}_{out_dt}{ss_tag}{off_tag}{pdl_tag}"
    return generate_cute_w2a_ptx(
        "misc",
        "make_l2_norm_fwd",
        factory_kwargs={
            "in_dtype": in_dt,
            "out_dtype": out_dt,
            "src_stride": src_stride,
            "col_offset": int(col_offset),
            "strided": bool(strided),
            "pdl": use_pdl,
        },
        target=str(target),
        name=name,
        symbol_name=sym,
    )


def _l2_normalize_bwd_ptx(
    target: str,
    *,
    x_dtype: str,
    dy_dtype: str,
    dx_dtype: str,
    pdl: bool = False,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for 256-thread CTA-per-row L2 normalization backward."""
    x_dt = _seq_check_dt(x_dtype, "x", "l2_normalize")
    dy_dt = _seq_check_dt(dy_dtype, "dy", "l2_normalize")
    dx_dt = _seq_check_dt(dx_dtype, "dx", "l2_normalize")
    use_pdl = bool(pdl) and supports_pdl(target)
    pdl_tag = "_pdl" if use_pdl else ""
    name = f"w2a_l2_norm_bwd_{_DT_TAG[x_dt]}_{_DT_TAG[dy_dt]}_{_DT_TAG[dx_dt]}{pdl_tag}"
    sym = f"sleek_l2_norm_bwd_{x_dt}_{dy_dt}_{dx_dt}{pdl_tag}"
    return generate_cute_w2a_ptx(
        "misc",
        "make_l2_norm_bwd",
        factory_kwargs={"x_dtype": x_dt, "dy_dtype": dy_dt, "dx_dtype": dx_dt, "pdl": use_pdl},
        target=str(target),
        name=name,
        symbol_name=sym,
    )


def _l2_normalize_fwd_warp_ptx(
    target: str,
    *,
    in_dtype: str,
    out_dtype: str,
    d_size: int,
    src_stride: int | None = None,
    col_offset: int = 0,
    strided: bool = False,
    pdl: bool = False,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for zero-SMEM, zero-barrier warp-per-row L2 norm forward."""
    epl = _l2_warp_epl(d_size)
    in_dt = _seq_check_dt(in_dtype, "x", "l2_normalize")
    out_dt = _seq_check_dt(out_dtype, "out", "l2_normalize")
    use_pdl = bool(pdl) and supports_pdl(target)
    use_l2 = supports_v8_256b(target)
    if src_stride is not None and (isinstance(src_stride, bool) or not isinstance(src_stride, int) or src_stride < d_size):
        raise ValueError(f"_l2_normalize_fwd_warp_ptx: src_stride must be >= {d_size}, got {src_stride!r}")
    if isinstance(col_offset, bool) or not isinstance(col_offset, int) or col_offset < 0:
        raise ValueError(f"_l2_normalize_fwd_warp_ptx: col_offset must be a non-negative int, got {col_offset!r}")
    eff_stride = d_size if src_stride is None else src_stride
    if not strided and (eff_stride != d_size or col_offset != 0):
        if (eff_stride % epl) != 0 or (col_offset % epl) != 0:
            raise ValueError(
                f"_l2_normalize_fwd_warp_ptx: src_stride ({eff_stride}) and col_offset ({col_offset}) "
                f"must be multiples of epl={epl} for vectorized warp loads"
            )
    l2_tag = "_l2" if use_l2 else ""
    pdl_tag = "_pdl" if use_pdl else ""
    if strided:
        name = f"w2a_l2_norm_fwd_w32_strided_d{d_size}_{_DT_TAG[in_dt]}_{_DT_TAG[out_dt]}{l2_tag}{pdl_tag}"
        sym = f"sleek_l2_norm_fwd_w32_strided_d{d_size}_{in_dt}_{out_dt}{pdl_tag}"
    else:
        ss_tag = f"_ss{eff_stride}" if eff_stride != d_size else ""
        off_tag = f"_off{col_offset}" if col_offset else ""
        name = f"w2a_l2_norm_fwd_w32_d{d_size}_{_DT_TAG[in_dt]}_{_DT_TAG[out_dt]}{ss_tag}{off_tag}{l2_tag}{pdl_tag}"
        sym = f"sleek_l2_norm_fwd_w32_d{d_size}_{in_dt}_{out_dt}{ss_tag}{off_tag}{pdl_tag}"
    return generate_cute_w2a_ptx(
        "misc",
        "make_l2_norm_fwd_warp",
        factory_kwargs={
            "in_dtype": in_dt,
            "out_dtype": out_dt,
            "d_size": int(d_size),
            "src_stride": src_stride,
            "col_offset": int(col_offset),
            "strided": bool(strided),
            "use_l2": use_l2,
            "pdl": use_pdl,
        },
        target=str(target),
        name=name,
        symbol_name=sym,
    )


def _l2_normalize_bwd_warp_ptx(
    target: str,
    *,
    x_dtype: str,
    dy_dtype: str,
    dx_dtype: str,
    d_size: int,
    pdl: bool = False,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for zero-SMEM, zero-barrier warp-per-row L2 norm backward."""
    _l2_warp_epl(d_size)
    x_dt = _seq_check_dt(x_dtype, "x", "l2_normalize")
    dy_dt = _seq_check_dt(dy_dtype, "dy", "l2_normalize")
    dx_dt = _seq_check_dt(dx_dtype, "dx", "l2_normalize")
    use_pdl = bool(pdl) and supports_pdl(target)
    use_l2 = supports_v8_256b(target)
    l2_tag = "_l2" if use_l2 else ""
    pdl_tag = "_pdl" if use_pdl else ""
    name = f"w2a_l2_norm_bwd_w32_d{d_size}_{_DT_TAG[x_dt]}_{_DT_TAG[dy_dt]}_{_DT_TAG[dx_dt]}{l2_tag}{pdl_tag}"
    sym = f"sleek_l2_norm_bwd_w32_d{d_size}_{x_dt}_{dy_dt}_{dx_dt}{pdl_tag}"
    return generate_cute_w2a_ptx(
        "misc",
        "make_l2_norm_bwd_warp",
        factory_kwargs={
            "x_dtype": x_dt,
            "dy_dtype": dy_dt,
            "dx_dtype": dx_dt,
            "d_size": int(d_size),
            "use_l2": use_l2,
            "pdl": use_pdl,
        },
        target=str(target),
        name=name,
        symbol_name=sym,
    )


def _causal_shift_ptx(
    target: str,
    *,
    direction: str,
    in_dtype: str,
    out_dtype: str,
    has_doc_id: bool,
    pdl: bool = False,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for lag-1 right-shift (fwd) or left-shift (bwd) kernel."""
    in_dt = _seq_check_dt(in_dtype, "in", "causal_shift")
    out_dt = _seq_check_dt(out_dtype, "out", "causal_shift")
    use_pdl = bool(pdl) and supports_pdl(target)
    use_doc = bool(has_doc_id)
    dir_s = "fwd" if direction == "fwd" else "bwd"
    name = f"w2a_causal_shift_{dir_s}_{_DT_TAG[in_dt]}_{_DT_TAG[out_dt]}{'_doc' if use_doc else ''}{'_pdl' if use_pdl else ''}"
    return generate_cute_w2a_ptx(
        "misc",
        "make_causal_shift",
        factory_kwargs={
            "direction": dir_s,
            "in_dtype": in_dt,
            "out_dtype": out_dt,
            "has_doc_id": use_doc,
            "pdl": use_pdl,
        },
        target=str(target),
        name=name,
    )


def _reduce_last_ptx(
    target: str,
    *,
    in_dtype: str,
    out_dtype: str,
    pdl: bool = False,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for 256-thread CTA-per-row scaled last-axis reduction."""
    in_dt = _seq_check_dt(in_dtype, "in", "reduce_last")
    out_dt = _seq_check_dt(out_dtype, "out", "reduce_last")
    use_pdl = bool(pdl) and supports_pdl(target)
    name = f"w2a_reduce_last_{_DT_TAG[in_dt]}_{_DT_TAG[out_dt]}{'_pdl' if use_pdl else ''}"
    return generate_cute_w2a_ptx(
        "misc",
        "make_reduce_last",
        factory_kwargs={"in_dtype": in_dt, "out_dtype": out_dt, "pdl": use_pdl},
        target=str(target),
        name=name,
    )


def _broadcast_last_ptx(
    target: str,
    *,
    in_dtype: str,
    out_dtype: str,
    pdl: bool = False,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for row-broadcast scaled backward kernel."""
    in_dt = _seq_check_dt(in_dtype, "in", "broadcast_last")
    out_dt = _seq_check_dt(out_dtype, "out", "broadcast_last")
    use_pdl = bool(pdl) and supports_pdl(target)
    name = f"w2a_broadcast_last_{_DT_TAG[in_dt]}_{_DT_TAG[out_dt]}{'_pdl' if use_pdl else ''}"
    return generate_cute_w2a_ptx(
        "misc",
        "make_broadcast_last",
        factory_kwargs={"in_dtype": in_dt, "out_dtype": out_dt, "pdl": use_pdl},
        target=str(target),
        name=name,
    )


def _shift_ptx(
    target: str,
    *,
    in_dtype: str,
    out_dtype: str,
    pdl: bool = False,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for elementwise scalar shift ``out[i] = in[i] + c``."""
    in_dt = _seq_check_dt(in_dtype, "in", "shift")
    out_dt = _seq_check_dt(out_dtype, "out", "shift")
    use_pdl = bool(pdl) and supports_pdl(target)
    name = f"w2a_shift_{_DT_TAG[in_dt]}_{_DT_TAG[out_dt]}{'_pdl' if use_pdl else ''}"
    return generate_cute_w2a_ptx(
        "misc",
        "make_shift",
        factory_kwargs={"in_dtype": in_dt, "out_dtype": out_dt, "pdl": use_pdl},
        target=str(target),
        name=name,
    )


def _seed_loss_scale_f32_ptx(
    target: str,
    *,
    pdl: bool = False,
) -> tuple[str, str]:
    """Deduplicated onto ``_cute_optim.py`` via ``_grad_scaler.generate_seed_loss_scale_ptx``."""
    from .._grad_scaler import generate_seed_loss_scale_ptx

    use_pdl = bool(pdl) and supports_pdl(target)
    return generate_seed_loss_scale_ptx(target=str(target), pdl=use_pdl)


__all__ = [
    "_L2_NORM_WARP_DIMS",
    "_SEQ_FP32_OR_BF16",
    "_broadcast_last_ptx",
    "_causal_shift_ptx",
    "_l2_normalize_bwd_ptx",
    "_l2_normalize_bwd_warp_ptx",
    "_l2_normalize_fwd_ptx",
    "_l2_normalize_fwd_warp_ptx",
    "_reduce_last_ptx",
    "_resize_last_dim_ptx",
    "_seed_loss_scale_f32_ptx",
    "_seq_check_dt",
    "_seq_elem_shift",
    "_seq_ptx_version",
    "_shift_ptx",
]
