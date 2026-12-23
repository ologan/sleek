# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell Pure-PTX Causal Depthwise 1-D Convolution (Forward, Backward & Decode).

Implements channel-last ``[B, T, D]`` causal depthwise 1-D convolution in pure PTX 8.8/9.5
with ``0 B`` local-memory stack spills, ``sleek_ptx.fence_lint`` compliance across
``sm_120a``, ``sm_100f``, ``sm_103f``, and ``sm_107f``, 100% 0-bit determinism (zero floating-point
atomics anywhere), optional packed-sequence document isolation (``doc_id``), optional fused
SiLU activation, and zero-allocation ``sleek.cuda.CUDAGraph`` capture and replay:

  - ``causal_conv1d(...)``: channel-last ``[B, T, D]`` forward pass supporting ``K in {2, 3, 4}``,
    ``float32`` or ``bfloat16`` inputs/weights/bias, optional fused SiLU, and optional
    ``doc_id: int32[B, T]`` (zeroing masked tail positions ``doc_id < 0`` and preventing
    cross-document tap leakage).
  - ``Conv1dBwdWorkspace`` & ``causal_conv1d_bwd(...)``: two-kernel exact analytic backward
    (recomputing pre-activation ``u`` in registers; ``dx`` gathers forward consumers with zero
    atomics; ``dw``/``dbias`` runs 1 CTA of 256 threads per channel with deterministic
    ``emit_cta_reduce_sum_256`` reductions, zero atomics, and zero scratch memory).
  - ``causal_conv1d_step(...)``: O(1) single-token recurrent decode operating in-place on
    coalesced ``conv_state: [B, K - 1, D]`` with optional ``reset_flag: int32[B]`` for
    mid-stream document boundaries, 0 dynamic allocations when ``out`` is provided, and full
    ``CUDAGraph`` capture compatibility.
  - ``causal_conv1d_reference_f64``, ``causal_conv1d_bwd_reference_f64``, and
    ``causal_conv1d_step_reference_f64``: independent pure-NumPy ``float64`` reference oracles.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .. import _capture
from .._errors import CaptureError
from ..ptx import (
    NativeKernel,
    alloc_like,
    compile_ptx_to_cubin,
    dtype_name,
    emit_cta_reduce_sum_256,
    get_native_kernel,
    resolve_target,
)
from ._bwd import _emit_sigmoid_f32, _emit_store_scalar_f32, _sigmoid_f64
from ._fwd import (
    _FP32_OR_BF16,
    _MAX_GRID_X,
    _allocation_stream,
    _bump_version,
    _check_cuda_tensor,
    _check_primary_cuda_device,
    _check_same_cuda_device,
    _check_writable,
    _elem_shift,
    _emit_load_scalar_f32,
    _emit_silu_f32,
    _is_exact_same_buffer,
    _pick_stream_ref,
    _ptx_version,
    _ranges_overlap,
    _record_foreign_stream,
    _require_int_dim,
    _resolve_consistent_stream,
    _validate_f32_or_bf16,
    _validate_grid_x,
    _validate_target,
)

__all__ = [
    "Conv1dBwdWorkspace",
    "causal_conv1d",
    "causal_conv1d_bwd",
    "causal_conv1d_bwd_dw_ptx",
    "causal_conv1d_bwd_dx_ptx",
    "causal_conv1d_bwd_reference_f64",
    "causal_conv1d_fwd_ptx",
    "causal_conv1d_reference_f64",
    "causal_conv1d_step",
    "causal_conv1d_step_ptx",
    "causal_conv1d_step_reference_f64",
]

_VALID_KERNEL_SIZES = (2, 3, 4)
_MAX_GRID_Y = 65535
_MAX_CHANNELS_2D = _MAX_GRID_Y * 256


def _validate_kernel_size(kernel_size: int, fn_name: str) -> int:
    k = _require_int_dim(kernel_size, "kernel_size", fn_name)
    if k not in _VALID_KERNEL_SIZES:
        raise ValueError(
            f"{fn_name}: kernel_size must be in {_VALID_KERNEL_SIZES}, got {kernel_size!r}"
        )
    return k


def _validate_conv_dims(
    batch_size: int,
    seq_len: int,
    channels: int,
    kernel_size: int,
    fn_name: str,
) -> tuple[int, int, int, int]:
    B = _require_int_dim(batch_size, "batch_size", fn_name)
    T = _require_int_dim(seq_len, "seq_len", fn_name)
    D = _require_int_dim(channels, "channels", fn_name)
    K = _validate_kernel_size(kernel_size, fn_name)
    if B <= 0:
        raise ValueError(f"{fn_name}: batch_size must be >= 1, got {B}")
    if T <= 0:
        raise ValueError(f"{fn_name}: seq_len must be >= 1, got {T}")
    if D <= 0:
        raise ValueError(f"{fn_name}: channels must be >= 1, got {D}")
    if B * T > _MAX_GRID_X:
        raise ValueError(f"{fn_name}: B * T ({B * T}) exceeds CUDA launch limit {_MAX_GRID_X}")
    if D > _MAX_CHANNELS_2D:
        raise ValueError(f"{fn_name}: channels ({D}) exceeds 2-D grid limit {_MAX_CHANNELS_2D}")
    return B, T, D, K


def _elem_bytes(dt: str) -> int:
    return 4 if dt == "float32" else 2


def _emit_dsilu_f32(dst_reg: str, u_reg: str) -> list[str]:
    """Emit overflow-free, NaN-preserving FP32 ``dsilu(u) = sig(u) * (1 + u * (1 - sig(u)))``.

    Clamps ``u`` in the ``u * (1 - sig(u))`` product to ``[-100, 100]`` via ``max.NaN``/``min.NaN``
    so ``±inf * 0`` never produces ``NaN`` while genuine ``NaN`` inputs propagate cleanly.
    Clobbers ``%f_sg0``, ``%f_sg1``, ``%f_sg2``, ``%f_sg3``, ``%f_sig``, ``%f_oms``, ``%f_zc``,
    and ``%p_sg``.
    """
    return [
        *_emit_sigmoid_f32("%f_sig", u_reg, oms_reg="%f_oms"),
        f"    max.NaN.f32 %f_zc, {u_reg}, 0fC2C80000;",
        "    min.NaN.f32 %f_zc, %f_zc, 0f42C80000;",
        f"    fma.rn.f32 {dst_reg}, %f_zc, %f_oms, 0f3F800000;",
        f"    mul.f32 {dst_reg}, %f_sig, {dst_reg};",
    ]


def _emit_row_step_offset(dst_reg: str, row_bytes_reg: str, steps: int) -> list[str]:
    """Compute ``dst_reg = row_bytes_reg * steps`` for small compile-time ``steps in {1, 2, 3}``."""
    if steps == 1:
        return [f"    mov.u64 {dst_reg}, {row_bytes_reg};"]
    if steps == 2:
        return [f"    shl.b64 {dst_reg}, {row_bytes_reg}, 1;"]
    return [f"    mul.lo.u64 {dst_reg}, {row_bytes_reg}, {steps};"]


# ---------------------------------------------------------------------------
# 1. Pure-PTX 8.8 / 9.5 Zero-Spill Kernel Emitters (sm_120a / sm_100f / sm_103f / sm_107f)
# ---------------------------------------------------------------------------


def causal_conv1d_fwd_ptx(
    target: str,
    *,
    kernel_size: int = 4,
    dtype: str = "float32",
    weight_dtype: str | None = None,
    has_bias: bool = False,
    bias_dtype: str | None = None,
    silu: bool = True,
    has_doc_id: bool = False,
) -> str:
    """Emit pure-PTX zero-spill channel-last ``[B, T, D]`` causal depthwise 1-D convolution forward kernel.

    Grid: ``(B * T, ceil(D / 256), 1)``, Block: ``(256, 1, 1)``.
    Every warp accesses 32 consecutive channels for the same ``(b, t)``, giving 100% coalesced
    global memory transactions and warp-uniform ``doc_id`` / boundary checks.
    """
    fn = "causal_conv1d_fwd_ptx"
    tgt = _validate_target(target)
    K = _validate_kernel_size(kernel_size, fn)
    x_dt = _validate_f32_or_bf16(dtype, "dtype", fn)
    w_dt = _validate_f32_or_bf16(x_dt if weight_dtype is None else weight_dtype, "weight_dtype", fn)
    b_dt = _validate_f32_or_bf16(w_dt if bias_dtype is None else bias_dtype, "bias_dtype", fn)

    b_tag = f"_b{b_dt}" if has_bias else ""
    silu_tag = "_silu" if silu else ""
    doc_tag = "_doc" if has_doc_id else ""
    entry_name = f"sleek_causal_conv1d_fwd_k{K}_{x_dt}_w{w_dt}{b_tag}{silu_tag}{doc_tag}"

    x_shift = _elem_shift(x_dt)
    w_shift = _elem_shift(w_dt)
    w_bytes = _elem_bytes(w_dt)
    b_shift = _elem_shift(b_dt)

    need_h = (x_dt == "bfloat16") or (w_dt == "bfloat16") or (has_bias and b_dt == "bfloat16")
    h_decl = "    .reg .b16 %h_tmp;" if need_h else ""
    silu_decls = (
        "    .reg .pred %p_sz;\n    .reg .f32 %f_sz0, %f_sz1;"
        if silu
        else ""
    )
    doc_decls = (
        "    .reg .pred %p_neg;\n    .reg .s32 %r_doc_cur, %r_doc_src;\n    .reg .u64 %rd_doc_cur;"
        if has_doc_id
        else ""
    )

    doc_check_lines: list[str] = []
    if has_doc_id:
        doc_check_lines = [
            "    ld.param.u64 %rd_doc_cur, [p_doc_id];",
            "    cvt.u64.u32 %rd_tmp, %r_bt;",
            "    shl.b64 %rd_tmp, %rd_tmp, 2;",
            "    add.u64 %rd_doc_cur, %rd_doc_cur, %rd_tmp;",
            "    ld.global.s32 %r_doc_cur, [%rd_doc_cur];",
            "    setp.lt.s32 %p_neg, %r_doc_cur, 0;",
            "    @%p_neg bra WRITE_ZERO;",
        ]

    init_u_lines: list[str]
    if has_bias:
        init_u_lines = [
            "    ld.param.u64 %rd_ptr, [p_bias];",
            f"    shl.b64 %rd_tmp, %rd_d, {b_shift};",
            "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
            *_emit_load_scalar_f32("%f_u", "%rd_ptr", b_dt),
        ]
    else:
        init_u_lines = ["    mov.f32 %f_u, 0f00000000;"]

    tap_lines: list[str] = [
        "    ld.param.u64 %rd_w_base, [p_w];",
        f"    mul.lo.u64 %rd_tmp, %rd_d, {K};",
        f"    shl.b64 %rd_tmp, %rd_tmp, {w_shift};",
        "    add.u64 %rd_w_base, %rd_w_base, %rd_tmp;",
        "    ld.param.u64 %rd_x_cur, [p_x];",
        "    add.u64 %rd_x_cur, %rd_x_cur, %rd_elem_bytes;",
    ]
    for k in range(K):
        s = K - 1 - k
        w_off = k * w_bytes
        w_addr_lines = (
            [f"    add.u64 %rd_ptr, %rd_w_base, {w_off};"]
            if w_off > 0
            else ["    mov.u64 %rd_ptr, %rd_w_base;"]
        )
        if s == 0:
            tap_lines.extend(
                [
                    *w_addr_lines,
                    *_emit_load_scalar_f32("%f_w", "%rd_ptr", w_dt),
                    *_emit_load_scalar_f32("%f_x", "%rd_x_cur", x_dt),
                    "    fma.rn.f32 %f_u, %f_w, %f_x, %f_u;",
                ]
            )
        else:
            tap_lines.extend(
                [
                    f"    setp.ge.u32 %p_tap, %r_t, {s};",
                    f"    @!%p_tap bra SKIP_TAP_{k};",
                ]
            )
            if has_doc_id:
                tap_lines.extend(
                    [
                        f"    sub.u64 %rd_tmp, %rd_doc_cur, {s * 4};",
                        "    ld.global.s32 %r_doc_src, [%rd_tmp];",
                        "    setp.eq.s32 %p_tap, %r_doc_src, %r_doc_cur;",
                        f"    @!%p_tap bra SKIP_TAP_{k};",
                    ]
                )
            tap_lines.extend(
                [
                    *w_addr_lines,
                    *_emit_load_scalar_f32("%f_w", "%rd_ptr", w_dt),
                    *_emit_row_step_offset("%rd_tmp", "%rd_row_bytes", s),
                    "    sub.u64 %rd_ptr, %rd_x_cur, %rd_tmp;",
                    *_emit_load_scalar_f32("%f_x", "%rd_ptr", x_dt),
                    "    fma.rn.f32 %f_u, %f_w, %f_x, %f_u;",
                    f"SKIP_TAP_{k}:",
                ]
            )

    act_lines = _emit_silu_f32("%f_y", "%f_u") if silu else ["    mov.f32 %f_y, %f_u;"]
    zero_tail_lines = (
        [
            "    bra STORE_OUT;",
            "WRITE_ZERO:",
            "    mov.f32 %f_y, 0f00000000;",
            "STORE_OUT:",
        ]
        if has_doc_id
        else []
    )
    store_lines = _emit_store_scalar_f32("%f_y", "%rd_out_ptr", x_dt)

    return f"""
.version {_ptx_version(tgt)}
.target {tgt}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_bias,
    .param .u64 p_doc_id,
    .param .u64 p_out,
    .param .u32 p_T,
    .param .u32 p_D
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_inb, %p_tap;
    .reg .u32 %r_bt, %r_db, %r_tid, %r_T, %r_D, %r_d, %r_b, %r_t, %r_tmp;
    .reg .u64 %rd_d, %rd_row, %rd_elem_bytes, %rd_row_bytes, %rd_out_ptr, %rd_w_base, %rd_x_cur, %rd_ptr, %rd_tmp;
    .reg .f32 %f_u, %f_w, %f_x, %f_y;
{h_decl}
{silu_decls}
{doc_decls}

    mov.u32 %r_bt, %ctaid.x;
    mov.u32 %r_db, %ctaid.y;
    mov.u32 %r_tid, %tid.x;
    ld.param.u32 %r_D, [p_D];
    mad.lo.u32 %r_d, %r_db, 256, %r_tid;
    setp.lt.u32 %p_inb, %r_d, %r_D;
    @!%p_inb bra DONE;

    ld.param.u32 %r_T, [p_T];
    div.u32 %r_b, %r_bt, %r_T;
    mul.lo.u32 %r_tmp, %r_b, %r_T;
    sub.u32 %r_t, %r_bt, %r_tmp;

    cvt.u64.u32 %rd_d, %r_d;
    cvt.u64.u32 %rd_row_bytes, %r_D;
    shl.b64 %rd_row_bytes, %rd_row_bytes, {x_shift};
    mul.wide.u32 %rd_row, %r_bt, %r_D;
    add.u64 %rd_elem_bytes, %rd_row, %rd_d;
    shl.b64 %rd_elem_bytes, %rd_elem_bytes, {x_shift};
    ld.param.u64 %rd_out_ptr, [p_out];
    add.u64 %rd_out_ptr, %rd_out_ptr, %rd_elem_bytes;

{chr(10).join(doc_check_lines)}
{chr(10).join(init_u_lines)}
{chr(10).join(tap_lines)}
{chr(10).join(act_lines)}
{chr(10).join(zero_tail_lines)}
{chr(10).join(store_lines)}

DONE:
    ret;
}}
"""


def causal_conv1d_bwd_dx_ptx(
    target: str,
    *,
    kernel_size: int = 4,
    dtype: str = "float32",
    weight_dtype: str | None = None,
    has_bias: bool = False,
    bias_dtype: str | None = None,
    silu: bool = True,
    has_doc_id: bool = False,
) -> str:
    """Emit pure-PTX zero-spill deterministic ``dx`` backward kernel for causal depthwise 1-D conv.

    Grid: ``(B * T, ceil(D / 256), 1)``, Block: ``(256, 1, 1)``.
    Each thread owns ``(b, t, d)`` and gathers all valid future consumers ``t_dst = t + s``
    (``s in [0, K-1]``), recomputing ``u[b, t_dst, d]`` from a ``(2*K - 1)`` register-cached
    ``x`` window when ``silu=True`` with zero atomics and zero workspace.
    """
    fn = "causal_conv1d_bwd_dx_ptx"
    tgt = _validate_target(target)
    K = _validate_kernel_size(kernel_size, fn)
    x_dt = _validate_f32_or_bf16(dtype, "dtype", fn)
    w_dt = _validate_f32_or_bf16(x_dt if weight_dtype is None else weight_dtype, "weight_dtype", fn)
    b_dt = _validate_f32_or_bf16(w_dt if bias_dtype is None else bias_dtype, "bias_dtype", fn)

    eff_bias = bool(has_bias) and bool(silu)
    b_tag = f"_b{b_dt}" if has_bias else ""
    silu_tag = "_silu" if silu else ""
    doc_tag = "_doc" if has_doc_id else ""
    entry_name = f"sleek_causal_conv1d_bwd_dx_k{K}_{x_dt}_w{w_dt}{b_tag}{silu_tag}{doc_tag}"

    x_shift = _elem_shift(x_dt)
    w_shift = _elem_shift(w_dt)
    w_bytes = _elem_bytes(w_dt)
    b_shift = _elem_shift(b_dt)

    need_h = (x_dt == "bfloat16") or (w_dt == "bfloat16") or (eff_bias and b_dt == "bfloat16")
    h_decl = "    .reg .b16 %h_tmp;" if need_h else ""
    w_regs = ", ".join(f"%f_w{k}" for k in range(K))
    doc_decls = (
        "    .reg .pred %p_neg;\n    .reg .s32 %r_doc_cur, %r_doc_tmp;\n    .reg .u64 %rd_doc_cur;"
        if has_doc_id
        else ""
    )

    silu_decls = ""
    if silu:
        xwin_regs = ", ".join(f"%f_x{i}" for i in range(2 * K - 1))
        pv_regs = ", ".join(f"%p_v{s}" for s in range(1, K))
        silu_decls = (
            f"    .reg .pred %p_sg, {pv_regs};\n"
            "    .reg .u64 %rd_x_cur;\n"
            f"    .reg .f32 {xwin_regs}, %f_bias, %f_u, %f_sg0, %f_sg1, %f_sg2, %f_sg3, "
            "%f_sig, %f_oms, %f_zc, %f_dsilu, %f_du;"
        )

    doc_check_lines: list[str] = []
    if has_doc_id:
        doc_check_lines = [
            "    ld.param.u64 %rd_doc_cur, [p_doc_id];",
            "    cvt.u64.u32 %rd_tmp, %r_bt;",
            "    shl.b64 %rd_tmp, %rd_tmp, 2;",
            "    add.u64 %rd_doc_cur, %rd_doc_cur, %rd_tmp;",
            "    ld.global.s32 %r_doc_cur, [%rd_doc_cur];",
            "    setp.lt.s32 %p_neg, %r_doc_cur, 0;",
            "    @%p_neg bra WRITE_ZERO;",
        ]

    # Load all K weights once into registers
    load_w_lines: list[str] = [
        "    ld.param.u64 %rd_w_base, [p_w];",
        f"    mul.lo.u64 %rd_tmp, %rd_d, {K};",
        f"    shl.b64 %rd_tmp, %rd_tmp, {w_shift};",
        "    add.u64 %rd_w_base, %rd_w_base, %rd_tmp;",
    ]
    for k in range(K):
        w_off = k * w_bytes
        if w_off == 0:
            load_w_lines.append("    mov.u64 %rd_ptr, %rd_w_base;")
        else:
            load_w_lines.append(f"    add.u64 %rd_ptr, %rd_w_base, {w_off};")
        load_w_lines.extend(_emit_load_scalar_f32(f"%f_w{k}", "%rd_ptr", w_dt))

    body_lines: list[str] = [
        "    ld.param.u64 %rd_dy_cur, [p_dy];",
        "    add.u64 %rd_dy_cur, %rd_dy_cur, %rd_elem_bytes;",
        "    mov.f32 %f_dx, 0f00000000;",
    ]

    if not silu:
        for s in range(K):
            w_idx = K - 1 - s
            if s == 0:
                body_lines.extend(
                    [
                        *_emit_load_scalar_f32("%f_dy", "%rd_dy_cur", x_dt),
                        f"    fma.rn.f32 %f_dx, %f_dy, %f_w{w_idx}, %f_dx;",
                    ]
                )
            else:
                body_lines.extend(
                    [
                        f"    add.u32 %r_ts, %r_t, {s};",
                        "    setp.lt.u32 %p_ok, %r_ts, %r_T;",
                        f"    @!%p_ok bra SKIP_S_{s};",
                    ]
                )
                if has_doc_id:
                    body_lines.extend(
                        [
                            f"    add.u64 %rd_tmp, %rd_doc_cur, {s * 4};",
                            "    ld.global.s32 %r_doc_tmp, [%rd_tmp];",
                            "    setp.eq.s32 %p_ok, %r_doc_tmp, %r_doc_cur;",
                            f"    @!%p_ok bra SKIP_S_{s};",
                        ]
                    )
                body_lines.extend(
                    [
                        *_emit_row_step_offset("%rd_tmp", "%rd_row_bytes", s),
                        "    add.u64 %rd_ptr, %rd_dy_cur, %rd_tmp;",
                        *_emit_load_scalar_f32("%f_dy", "%rd_ptr", x_dt),
                        f"    fma.rn.f32 %f_dx, %f_dy, %f_w{w_idx}, %f_dx;",
                        f"SKIP_S_{s}:",
                    ]
                )
    else:
        if eff_bias:
            body_lines.extend(
                [
                    "    ld.param.u64 %rd_ptr, [p_bias];",
                    f"    shl.b64 %rd_tmp, %rd_d, {b_shift};",
                    "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
                    *_emit_load_scalar_f32("%f_bias", "%rd_ptr", b_dt),
                ]
            )
        else:
            body_lines.append("    mov.f32 %f_bias, 0f00000000;")

        body_lines.extend(
            [
                "    ld.param.u64 %rd_x_cur, [p_x];",
                "    add.u64 %rd_x_cur, %rd_x_cur, %rd_elem_bytes;",
            ]
        )

        # Load (2*K - 1) register-cached x window: idx i = m + (K - 1), m in [-(K-1), +(K-1)]
        for i in range(2 * K - 1):
            m = i - (K - 1)
            if m < 0:
                s_neg = -m
                body_lines.extend(
                    [
                        f"    mov.f32 %f_x{i}, 0f00000000;",
                        f"    setp.ge.u32 %p_ok, %r_t, {s_neg};",
                        f"    @!%p_ok bra SKIP_XWIN_{i};",
                    ]
                )
                if has_doc_id:
                    body_lines.extend(
                        [
                            f"    sub.u64 %rd_tmp, %rd_doc_cur, {s_neg * 4};",
                            "    ld.global.s32 %r_doc_tmp, [%rd_tmp];",
                            "    setp.eq.s32 %p_ok, %r_doc_tmp, %r_doc_cur;",
                            f"    @!%p_ok bra SKIP_XWIN_{i};",
                        ]
                    )
                body_lines.extend(
                    [
                        *_emit_row_step_offset("%rd_tmp", "%rd_row_bytes", s_neg),
                        "    sub.u64 %rd_ptr, %rd_x_cur, %rd_tmp;",
                        *_emit_load_scalar_f32(f"%f_x{i}", "%rd_ptr", x_dt),
                        f"SKIP_XWIN_{i}:",
                    ]
                )
            elif m == 0:
                body_lines.extend(_emit_load_scalar_f32(f"%f_x{i}", "%rd_x_cur", x_dt))
            else:
                s_pos = m
                body_lines.extend(
                    [
                        f"    mov.f32 %f_x{i}, 0f00000000;",
                        f"    add.u32 %r_ts, %r_t, {s_pos};",
                        f"    setp.lt.u32 %p_v{s_pos}, %r_ts, %r_T;",
                        f"    @!%p_v{s_pos} bra SKIP_XWIN_{i};",
                    ]
                )
                if has_doc_id:
                    body_lines.extend(
                        [
                            f"    add.u64 %rd_tmp, %rd_doc_cur, {s_pos * 4};",
                            "    ld.global.s32 %r_doc_tmp, [%rd_tmp];",
                            f"    setp.eq.s32 %p_v{s_pos}, %r_doc_tmp, %r_doc_cur;",
                            f"    @!%p_v{s_pos} bra SKIP_XWIN_{i};",
                        ]
                    )
                body_lines.extend(
                    [
                        *_emit_row_step_offset("%rd_tmp", "%rd_row_bytes", s_pos),
                        "    add.u64 %rd_ptr, %rd_x_cur, %rd_tmp;",
                        *_emit_load_scalar_f32(f"%f_x{i}", "%rd_ptr", x_dt),
                        f"SKIP_XWIN_{i}:",
                    ]
                )

        # Accumulate du[t + s] * w[K - 1 - s] for each valid consumer s in [0, K - 1]
        for s in range(K):
            w_idx = K - 1 - s
            if s > 0:
                body_lines.append(f"    @!%p_v{s} bra SKIP_DS_{s};")
            body_lines.append("    mov.f32 %f_u, %f_bias;")
            for k in range(K):
                body_lines.append(f"    fma.rn.f32 %f_u, %f_w{k}, %f_x{s + k}, %f_u;")
            body_lines.extend(_emit_dsilu_f32("%f_dsilu", "%f_u"))
            if s == 0:
                body_lines.extend(_emit_load_scalar_f32("%f_dy", "%rd_dy_cur", x_dt))
            else:
                body_lines.extend(
                    [
                        *_emit_row_step_offset("%rd_tmp", "%rd_row_bytes", s),
                        "    add.u64 %rd_ptr, %rd_dy_cur, %rd_tmp;",
                        *_emit_load_scalar_f32("%f_dy", "%rd_ptr", x_dt),
                    ]
                )
            body_lines.extend(
                [
                    "    mul.f32 %f_du, %f_dy, %f_dsilu;",
                    f"    fma.rn.f32 %f_dx, %f_du, %f_w{w_idx}, %f_dx;",
                ]
            )
            if s > 0:
                body_lines.append(f"SKIP_DS_{s}:")

    zero_tail_lines = (
        [
            "    bra STORE_DX;",
            "WRITE_ZERO:",
            "    mov.f32 %f_dx, 0f00000000;",
            "STORE_DX:",
        ]
        if has_doc_id
        else []
    )
    store_lines = _emit_store_scalar_f32("%f_dx", "%rd_dx_ptr", x_dt)

    return f"""
.version {_ptx_version(tgt)}
.target {tgt}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_dy,
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_bias,
    .param .u64 p_doc_id,
    .param .u64 p_dx,
    .param .u32 p_T,
    .param .u32 p_D
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_inb, %p_ok;
    .reg .u32 %r_bt, %r_db, %r_tid, %r_T, %r_D, %r_d, %r_b, %r_t, %r_ts, %r_tmp;
    .reg .u64 %rd_d, %rd_row, %rd_elem_bytes, %rd_row_bytes, %rd_dx_ptr, %rd_dy_cur, %rd_w_base, %rd_ptr, %rd_tmp;
    .reg .f32 {w_regs}, %f_dy, %f_dx;
{h_decl}
{doc_decls}
{silu_decls}

    mov.u32 %r_bt, %ctaid.x;
    mov.u32 %r_db, %ctaid.y;
    mov.u32 %r_tid, %tid.x;
    ld.param.u32 %r_D, [p_D];
    mad.lo.u32 %r_d, %r_db, 256, %r_tid;
    setp.lt.u32 %p_inb, %r_d, %r_D;
    @!%p_inb bra DONE;

    ld.param.u32 %r_T, [p_T];
    div.u32 %r_b, %r_bt, %r_T;
    mul.lo.u32 %r_tmp, %r_b, %r_T;
    sub.u32 %r_t, %r_bt, %r_tmp;

    cvt.u64.u32 %rd_d, %r_d;
    cvt.u64.u32 %rd_row_bytes, %r_D;
    shl.b64 %rd_row_bytes, %rd_row_bytes, {x_shift};
    mul.wide.u32 %rd_row, %r_bt, %r_D;
    add.u64 %rd_elem_bytes, %rd_row, %rd_d;
    shl.b64 %rd_elem_bytes, %rd_elem_bytes, {x_shift};
    ld.param.u64 %rd_dx_ptr, [p_dx];
    add.u64 %rd_dx_ptr, %rd_dx_ptr, %rd_elem_bytes;

{chr(10).join(doc_check_lines)}
{chr(10).join(load_w_lines)}
{chr(10).join(body_lines)}
{chr(10).join(zero_tail_lines)}
{chr(10).join(store_lines)}

DONE:
    ret;
}}
"""


def causal_conv1d_bwd_dw_ptx(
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
) -> str:
    """Emit pure-PTX zero-spill 0-bit deterministic ``dw`` & ``dbias`` backward reduction kernel.

    Grid: ``(D, 1, 1)``, Block: ``(256, 1, 1)`` (1 CTA per channel ``d``).
    Threads stride deterministically over ``idx in [0, B * T)``, accumulate ``K`` FP32 weight
    gradient registers plus optional FP32 bias gradient register, and reduce across the CTA in
    fixed warp order ``0..7`` via ``sleek.ptx.emit_cta_reduce_sum_256`` with zero atomics and
    zero scratch workspace.
    """
    fn = "causal_conv1d_bwd_dw_ptx"
    tgt = _validate_target(target)
    K = _validate_kernel_size(kernel_size, fn)
    x_dt = _validate_f32_or_bf16(dtype, "dtype", fn)
    w_dt = _validate_f32_or_bf16(x_dt if weight_dtype is None else weight_dtype, "weight_dtype", fn)
    b_dt = _validate_f32_or_bf16(w_dt if bias_dtype is None else bias_dtype, "bias_dtype", fn)
    dw_dt = _validate_f32_or_bf16(dw_dtype, "dw_dtype", fn)
    db_dt = _validate_f32_or_bf16(dbias_dtype, "dbias_dtype", fn)

    b_tag = f"_b{b_dt}_db{db_dt}" if has_bias else ""
    silu_tag = "_silu" if silu else ""
    doc_tag = "_doc" if has_doc_id else ""
    entry_name = f"sleek_causal_conv1d_bwd_dw_k{K}_{x_dt}_w{w_dt}_dw{dw_dt}{b_tag}{silu_tag}{doc_tag}"

    x_shift = _elem_shift(x_dt)
    w_shift = _elem_shift(w_dt)
    w_bytes = _elem_bytes(w_dt)
    b_shift = _elem_shift(b_dt)
    dw_shift = _elem_shift(dw_dt)
    dw_bytes = _elem_bytes(dw_dt)
    db_shift = _elem_shift(db_dt)

    need_h = (
        (x_dt == "bfloat16")
        or (dw_dt == "bfloat16")
        or (silu and w_dt == "bfloat16")
        or (has_bias and ((silu and b_dt == "bfloat16") or db_dt == "bfloat16"))
    )
    h_decl = "    .reg .b16 %h_tmp;" if need_h else ""

    smem_decls = [f"    .shared .align 16 .f32 s_red_w{k}[8];" for k in range(K)]
    if has_bias:
        smem_decls.append("    .shared .align 16 .f32 s_red_b[8];")

    acc_regs = ", ".join(f"%f_acc_w{k}" for k in range(K))
    xtap_regs = ", ".join(f"%f_x{k}" for k in range(K))
    bias_acc_decl = "    .reg .f32 %f_acc_b;" if has_bias else ""

    silu_decls = ""
    if silu:
        w_regs = ", ".join(f"%f_w{k}" for k in range(K))
        silu_decls = (
            "    .reg .pred %p_sg;\n"
            f"    .reg .f32 {w_regs}, %f_bias, %f_u, %f_sg0, %f_sg1, %f_sg2, %f_sg3, "
            "%f_sig, %f_oms, %f_zc, %f_dsilu;"
        )

    doc_decls = (
        "    .reg .pred %p_neg;\n"
        "    .reg .s32 %r_doc_cur, %r_doc_src;\n"
        "    .reg .u64 %rd_doc_base, %rd_doc_cur;"
        if has_doc_id
        else ""
    )

    # Pre-loop loads for w/bias (only needed when silu=True)
    pre_loop_lines: list[str] = []
    if has_doc_id:
        pre_loop_lines.append("    ld.param.u64 %rd_doc_base, [p_doc_id];")
    if silu:
        pre_loop_lines.extend(
            [
                "    ld.param.u64 %rd_ptr, [p_w];",
                f"    mul.lo.u64 %rd_tmp, %rd_d, {K};",
                f"    shl.b64 %rd_tmp, %rd_tmp, {w_shift};",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
            ]
        )
        for k in range(K):
            if k > 0:
                pre_loop_lines.append(f"    add.u64 %rd_ptr, %rd_ptr, {w_bytes};")
            pre_loop_lines.extend(_emit_load_scalar_f32(f"%f_w{k}", "%rd_ptr", w_dt))
        if has_bias:
            pre_loop_lines.extend(
                [
                    "    ld.param.u64 %rd_ptr, [p_bias];",
                    f"    shl.b64 %rd_tmp, %rd_d, {b_shift};",
                    "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
                    *_emit_load_scalar_f32("%f_bias", "%rd_ptr", b_dt),
                ]
            )
        else:
            pre_loop_lines.append("    mov.f32 %f_bias, 0f00000000;")

    init_acc_lines = [f"    mov.f32 %f_acc_w{k}, 0f00000000;" for k in range(K)]
    if has_bias:
        init_acc_lines.append("    mov.f32 %f_acc_b, 0f00000000;")

    loop_body: list[str] = []
    if has_doc_id:
        loop_body.extend(
            [
                "    cvt.u64.u32 %rd_tmp, %r_idx;",
                "    shl.b64 %rd_tmp, %rd_tmp, 2;",
                "    add.u64 %rd_doc_cur, %rd_doc_base, %rd_tmp;",
                "    ld.global.s32 %r_doc_cur, [%rd_doc_cur];",
                "    setp.lt.s32 %p_neg, %r_doc_cur, 0;",
                "    @%p_neg bra LOOP_NEXT;",
            ]
        )
    loop_body.extend(
        [
            "    div.u32 %r_b, %r_idx, %r_T;",
            "    mul.lo.u32 %r_tmp, %r_b, %r_T;",
            "    sub.u32 %r_t, %r_idx, %r_tmp;",
            "    mul.wide.u32 %rd_elem, %r_idx, %r_D;",
            "    add.u64 %rd_elem, %rd_elem, %rd_d;",
            f"    shl.b64 %rd_elem, %rd_elem, {x_shift};",
            "    add.u64 %rd_x_cur, %rd_x_base, %rd_elem;",
        ]
    )

    for k in range(K):
        s = K - 1 - k
        if s == 0:
            loop_body.extend(_emit_load_scalar_f32(f"%f_x{k}", "%rd_x_cur", x_dt))
        else:
            loop_body.extend(
                [
                    f"    mov.f32 %f_x{k}, 0f00000000;",
                    f"    setp.ge.u32 %p_tap, %r_t, {s};",
                    f"    @!%p_tap bra SKIP_XT_{k};",
                ]
            )
            if has_doc_id:
                loop_body.extend(
                    [
                        f"    sub.u64 %rd_tmp, %rd_doc_cur, {s * 4};",
                        "    ld.global.s32 %r_doc_src, [%rd_tmp];",
                        "    setp.eq.s32 %p_tap, %r_doc_src, %r_doc_cur;",
                        f"    @!%p_tap bra SKIP_XT_{k};",
                    ]
                )
            loop_body.extend(
                [
                    *_emit_row_step_offset("%rd_tmp", "%rd_row_bytes", s),
                    "    sub.u64 %rd_ptr, %rd_x_cur, %rd_tmp;",
                    *_emit_load_scalar_f32(f"%f_x{k}", "%rd_ptr", x_dt),
                    f"SKIP_XT_{k}:",
                ]
            )

    loop_body.extend(
        [
            "    add.u64 %rd_ptr, %rd_dy_base, %rd_elem;",
            *_emit_load_scalar_f32("%f_du", "%rd_ptr", x_dt),
        ]
    )
    if silu:
        loop_body.append("    mov.f32 %f_u, %f_bias;")
        for k in range(K):
            loop_body.append(f"    fma.rn.f32 %f_u, %f_w{k}, %f_x{k}, %f_u;")
        loop_body.extend(_emit_dsilu_f32("%f_dsilu", "%f_u"))
        loop_body.append("    mul.f32 %f_du, %f_du, %f_dsilu;")

    for k in range(K):
        loop_body.append(f"    fma.rn.f32 %f_acc_w{k}, %f_du, %f_x{k}, %f_acc_w{k};")
    if has_bias:
        loop_body.append("    add.f32 %f_acc_b, %f_acc_b, %f_du;")

    # Deterministic 256-thread CTA reductions (each accumulator owns a dedicated 8-float SMEM slot)
    red_lines: list[str] = []
    for k in range(K):
        red_lines.extend(
            emit_cta_reduce_sum_256(
                f"%f_acc_w{k}",
                f"s_red_w{k}",
                lane_reg="%r_lane",
                warp_reg="%r_warp",
                tmp_f32="%f_shf",
                tmp_u64="%rd_tmp",
                ptr_u64="%rd_sptr",
                pred_reg="%p_ok",
                label=f"AFTER_RED_W{k}",
            )
        )
    if has_bias:
        red_lines.extend(
            emit_cta_reduce_sum_256(
                "%f_acc_b",
                "s_red_b",
                lane_reg="%r_lane",
                warp_reg="%r_warp",
                tmp_f32="%f_shf",
                tmp_u64="%rd_tmp",
                ptr_u64="%rd_sptr",
                pred_reg="%p_ok",
                label="AFTER_RED_B",
            )
        )

    store_lines: list[str] = [
        "    setp.eq.u32 %p_ok, %r_tid, 0;",
        "    @!%p_ok bra DONE;",
        "    ld.param.u64 %rd_ptr, [p_dw];",
        f"    mul.lo.u64 %rd_tmp, %rd_d, {K};",
        f"    shl.b64 %rd_tmp, %rd_tmp, {dw_shift};",
        "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
    ]
    for k in range(K):
        if k > 0:
            store_lines.append(f"    add.u64 %rd_ptr, %rd_ptr, {dw_bytes};")
        store_lines.extend(_emit_store_scalar_f32(f"%f_acc_w{k}", "%rd_ptr", dw_dt))
    if has_bias:
        store_lines.extend(
            [
                "    ld.param.u64 %rd_ptr, [p_dbias];",
                f"    shl.b64 %rd_tmp, %rd_d, {db_shift};",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
                *_emit_store_scalar_f32("%f_acc_b", "%rd_ptr", db_dt),
            ]
        )

    return f"""
.version {_ptx_version(tgt)}
.target {tgt}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_dy,
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_bias,
    .param .u64 p_doc_id,
    .param .u64 p_dw,
    .param .u64 p_dbias,
    .param .u32 p_BT,
    .param .u32 p_T,
    .param .u32 p_D
)
.maxntid 256, 1, 1
{{
{chr(10).join(smem_decls)}

    .reg .pred %p_loop, %p_tap, %p_ok;
    .reg .u32 %r_d, %r_tid, %r_warp, %r_lane, %r_BT, %r_T, %r_D, %r_idx, %r_b, %r_t, %r_tmp;
    .reg .u64 %rd_d, %rd_row_bytes, %rd_x_base, %rd_dy_base, %rd_elem, %rd_x_cur, %rd_ptr, %rd_sptr, %rd_tmp;
    .reg .f32 {acc_regs}, {xtap_regs}, %f_du, %f_shf;
{bias_acc_decl}
{h_decl}
{silu_decls}
{doc_decls}

    mov.u32 %r_d, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    ld.param.u32 %r_BT, [p_BT];
    ld.param.u32 %r_T, [p_T];
    ld.param.u32 %r_D, [p_D];
    cvt.u64.u32 %rd_d, %r_d;
    cvt.u64.u32 %rd_row_bytes, %r_D;
    shl.b64 %rd_row_bytes, %rd_row_bytes, {x_shift};
    ld.param.u64 %rd_x_base, [p_x];
    ld.param.u64 %rd_dy_base, [p_dy];

{chr(10).join(pre_loop_lines)}
{chr(10).join(init_acc_lines)}

    mov.u32 %r_idx, %r_tid;
    setp.lt.u32 %p_loop, %r_idx, %r_BT;
    @!%p_loop bra LOOP_DONE;
LOOP:
{chr(10).join(loop_body)}
LOOP_NEXT:
    add.u32 %r_idx, %r_idx, 256;
    setp.lt.u32 %p_loop, %r_idx, %r_BT;
    @%p_loop bra LOOP;
LOOP_DONE:

{chr(10).join(red_lines)}
{chr(10).join(store_lines)}

DONE:
    ret;
}}
"""


def causal_conv1d_step_ptx(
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
) -> str:
    """Emit pure-PTX zero-spill O(1) recurrent decode step kernel for causal depthwise 1-D conv.

    Grid: ``(B, ceil(D / 256), 1)``, Block: ``(256, 1, 1)``.
    Mutates ``conv_state: [B, K - 1, D]`` in-place (100% coalesced across ``D``), supports
    NaN-safe per-batch resets via optional ``reset_flag: int32[B]``, and produces bit-identical
    arithmetic to ``causal_conv1d_fwd_ptx``.
    """
    fn = "causal_conv1d_step_ptx"
    tgt = _validate_target(target)
    K = _validate_kernel_size(kernel_size, fn)
    x_dt = _validate_f32_or_bf16(dtype, "dtype", fn)
    st_dt = _validate_f32_or_bf16(x_dt if state_dtype is None else state_dtype, "state_dtype", fn)
    w_dt = _validate_f32_or_bf16(x_dt if weight_dtype is None else weight_dtype, "weight_dtype", fn)
    b_dt = _validate_f32_or_bf16(w_dt if bias_dtype is None else bias_dtype, "bias_dtype", fn)

    b_tag = f"_b{b_dt}" if has_bias else ""
    silu_tag = "_silu" if silu else ""
    rst_tag = "_rst" if has_reset else ""
    entry_name = f"sleek_causal_conv1d_step_k{K}_{x_dt}_st{st_dt}_w{w_dt}{b_tag}{silu_tag}{rst_tag}"

    x_shift = _elem_shift(x_dt)
    st_shift = _elem_shift(st_dt)
    w_shift = _elem_shift(w_dt)
    w_bytes = _elem_bytes(w_dt)
    b_shift = _elem_shift(b_dt)

    need_h = (
        (x_dt == "bfloat16")
        or (st_dt == "bfloat16")
        or (w_dt == "bfloat16")
        or (has_bias and b_dt == "bfloat16")
    )
    h_decl = "    .reg .b16 %h_tmp;" if need_h else ""
    st_regs = ", ".join(f"%f_s{k}" for k in range(K - 1))
    silu_decls = (
        "    .reg .pred %p_sz;\n    .reg .f32 %f_sz0, %f_sz1;"
        if silu
        else ""
    )
    rst_decls = "    .reg .pred %p_rst;\n    .reg .s32 %r_rst;" if has_reset else ""

    # Load prior history slots (or zero on reset without reading stale/NaN memory)
    load_state_lines: list[str] = [
        "    ld.param.u64 %rd_st_base, [p_state];",
        f"    mul.wide.u32 %rd_tmp, %r_b, {K - 1};",
        "    cvt.u64.u32 %rd_D, %r_D;",
        "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_D;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_d;",
        f"    shl.b64 %rd_tmp, %rd_tmp, {st_shift};",
        "    add.u64 %rd_st_base, %rd_st_base, %rd_tmp;",
        f"    shl.b64 %rd_st_stride, %rd_D, {st_shift};",
    ]
    if has_reset:
        for k in range(K - 1):
            load_state_lines.append(f"    mov.f32 %f_s{k}, 0f00000000;")
        load_state_lines.extend(
            [
                "    ld.param.u64 %rd_ptr, [p_reset];",
                "    cvt.u64.u32 %rd_tmp, %r_b;",
                "    shl.b64 %rd_tmp, %rd_tmp, 2;",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
                "    ld.global.s32 %r_rst, [%rd_ptr];",
                "    setp.ne.s32 %p_rst, %r_rst, 0;",
                "    @%p_rst bra SKIP_LOAD_STATE;",
            ]
        )
    load_state_lines.append("    mov.u64 %rd_ptr, %rd_st_base;")
    for k in range(K - 1):
        if k > 0:
            load_state_lines.append("    add.u64 %rd_ptr, %rd_ptr, %rd_st_stride;")
        load_state_lines.extend(_emit_load_scalar_f32(f"%f_s{k}", "%rd_ptr", st_dt))
    if has_reset:
        load_state_lines.append("SKIP_LOAD_STATE:")

    # Compute exact causal K-tap dot product in identical FMA order to prefill
    dot_lines: list[str] = []
    if has_bias:
        dot_lines.extend(
            [
                "    ld.param.u64 %rd_ptr, [p_bias];",
                f"    shl.b64 %rd_tmp, %rd_d, {b_shift};",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
                *_emit_load_scalar_f32("%f_u", "%rd_ptr", b_dt),
            ]
        )
    else:
        dot_lines.append("    mov.f32 %f_u, 0f00000000;")

    dot_lines.extend(
        [
            "    ld.param.u64 %rd_ptr, [p_w];",
            f"    mul.lo.u64 %rd_tmp, %rd_d, {K};",
            f"    shl.b64 %rd_tmp, %rd_tmp, {w_shift};",
            "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
        ]
    )
    for k in range(K - 1):
        if k > 0:
            dot_lines.append(f"    add.u64 %rd_ptr, %rd_ptr, {w_bytes};")
        dot_lines.extend(
            [
                *_emit_load_scalar_f32("%f_w", "%rd_ptr", w_dt),
                f"    fma.rn.f32 %f_u, %f_w, %f_s{k}, %f_u;",
            ]
        )
    dot_lines.extend(
        [
            f"    add.u64 %rd_ptr, %rd_ptr, {w_bytes};",
            *_emit_load_scalar_f32("%f_w", "%rd_ptr", w_dt),
            "    fma.rn.f32 %f_u, %f_w, %f_xcur, %f_u;",
        ]
    )

    act_lines = _emit_silu_f32("%f_y", "%f_u") if silu else ["    mov.f32 %f_y, %f_u;"]

    # Shift (K - 1) history slots in-place and insert x_cur as newest slot (K - 2)
    shift_lines: list[str] = ["    mov.u64 %rd_ptr, %rd_st_base;"]
    for k in range(K - 2):
        if k > 0:
            shift_lines.append("    add.u64 %rd_ptr, %rd_ptr, %rd_st_stride;")
        shift_lines.extend(_emit_store_scalar_f32(f"%f_s{k + 1}", "%rd_ptr", st_dt))
    if K > 2:
        shift_lines.append("    add.u64 %rd_ptr, %rd_ptr, %rd_st_stride;")
    shift_lines.extend(_emit_store_scalar_f32("%f_xcur", "%rd_ptr", st_dt))

    store_out_lines = [
        "    ld.param.u64 %rd_ptr, [p_out];",
        "    add.u64 %rd_ptr, %rd_ptr, %rd_bd_bytes;",
        *_emit_store_scalar_f32("%f_y", "%rd_ptr", x_dt),
    ]

    return f"""
.version {_ptx_version(tgt)}
.target {tgt}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_x,
    .param .u64 p_state,
    .param .u64 p_w,
    .param .u64 p_bias,
    .param .u64 p_reset,
    .param .u64 p_out,
    .param .u32 p_D
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_inb;
    .reg .u32 %r_b, %r_db, %r_tid, %r_D, %r_d;
    .reg .u64 %rd_d, %rd_D, %rd_bd_bytes, %rd_st_base, %rd_st_stride, %rd_ptr, %rd_tmp;
    .reg .f32 {st_regs}, %f_xcur, %f_w, %f_u, %f_y;
{h_decl}
{silu_decls}
{rst_decls}

    mov.u32 %r_b, %ctaid.x;
    mov.u32 %r_db, %ctaid.y;
    mov.u32 %r_tid, %tid.x;
    ld.param.u32 %r_D, [p_D];
    mad.lo.u32 %r_d, %r_db, 256, %r_tid;
    setp.lt.u32 %p_inb, %r_d, %r_D;
    @!%p_inb bra DONE;

    cvt.u64.u32 %rd_d, %r_d;
    mul.wide.u32 %rd_bd_bytes, %r_b, %r_D;
    add.u64 %rd_bd_bytes, %rd_bd_bytes, %rd_d;
    shl.b64 %rd_bd_bytes, %rd_bd_bytes, {x_shift};

    ld.param.u64 %rd_ptr, [p_x];
    add.u64 %rd_ptr, %rd_ptr, %rd_bd_bytes;
{chr(10).join(_emit_load_scalar_f32("%f_xcur", "%rd_ptr", x_dt))}

{chr(10).join(load_state_lines)}
{chr(10).join(dot_lines)}
{chr(10).join(act_lines)}
{chr(10).join(shift_lines)}
{chr(10).join(store_out_lines)}

DONE:
    ret;
}}
"""


# ---------------------------------------------------------------------------
# 2. Cached NativeKernel Compilation Helpers (0 B spills + fence_lint enforced)
# ---------------------------------------------------------------------------


def _get_fwd_kernel(
    target: str,
    kernel_size: int,
    x_dt: str,
    w_dt: str,
    has_bias: bool,
    b_dt: str,
    silu: bool,
    has_doc_id: bool,
) -> NativeKernel:
    eff_b_dt = b_dt if has_bias else w_dt
    b_tag = f"_b{eff_b_dt}" if has_bias else ""
    silu_tag = "_silu" if silu else ""
    doc_tag = "_doc" if has_doc_id else ""
    kname = f"sleek_causal_conv1d_fwd_k{kernel_size}_{x_dt}_w{w_dt}{b_tag}{silu_tag}{doc_tag}"

    def _compile() -> bytes:
        ptx = causal_conv1d_fwd_ptx(
            target,
            kernel_size=kernel_size,
            dtype=x_dt,
            weight_dtype=w_dt,
            has_bias=has_bias,
            bias_dtype=eff_b_dt,
            silu=silu,
            has_doc_id=has_doc_id,
        )
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel(
        "ssm_conv1d",
        ("fwd", target, kernel_size, x_dt, w_dt, has_bias, eff_b_dt, silu, has_doc_id),
        kname,
        _compile,
    )


def _get_bwd_dx_kernel(
    target: str,
    kernel_size: int,
    x_dt: str,
    w_dt: str,
    has_bias: bool,
    b_dt: str,
    silu: bool,
    has_doc_id: bool,
) -> NativeKernel:
    eff_has_bias = has_bias and silu
    eff_b_dt = b_dt if eff_has_bias else w_dt
    b_tag = f"_b{eff_b_dt}" if eff_has_bias else ""
    silu_tag = "_silu" if silu else ""
    doc_tag = "_doc" if has_doc_id else ""
    kname = f"sleek_causal_conv1d_bwd_dx_k{kernel_size}_{x_dt}_w{w_dt}{b_tag}{silu_tag}{doc_tag}"

    def _compile() -> bytes:
        ptx = causal_conv1d_bwd_dx_ptx(
            target,
            kernel_size=kernel_size,
            dtype=x_dt,
            weight_dtype=w_dt,
            has_bias=eff_has_bias,
            bias_dtype=eff_b_dt,
            silu=silu,
            has_doc_id=has_doc_id,
        )
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel(
        "ssm_conv1d",
        ("bwd_dx", target, kernel_size, x_dt, w_dt, eff_has_bias, eff_b_dt, silu, has_doc_id),
        kname,
        _compile,
    )


def _get_bwd_dw_kernel(
    target: str,
    kernel_size: int,
    x_dt: str,
    w_dt: str,
    has_bias: bool,
    b_dt: str,
    silu: bool,
    has_doc_id: bool,
    dw_dt: str,
    db_dt: str,
) -> NativeKernel:
    eff_w_dt = w_dt if silu else x_dt
    eff_b_dt = b_dt if (has_bias and silu) else eff_w_dt
    eff_db_dt = db_dt if has_bias else "float32"
    b_tag = f"_b{eff_b_dt}_db{eff_db_dt}" if has_bias else ""
    silu_tag = "_silu" if silu else ""
    doc_tag = "_doc" if has_doc_id else ""
    kname = f"sleek_causal_conv1d_bwd_dw_k{kernel_size}_{x_dt}_w{eff_w_dt}_dw{dw_dt}{b_tag}{silu_tag}{doc_tag}"

    def _compile() -> bytes:
        ptx = causal_conv1d_bwd_dw_ptx(
            target,
            kernel_size=kernel_size,
            dtype=x_dt,
            weight_dtype=eff_w_dt,
            has_bias=has_bias,
            bias_dtype=eff_b_dt,
            silu=silu,
            has_doc_id=has_doc_id,
            dw_dtype=dw_dt,
            dbias_dtype=eff_db_dt,
        )
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel(
        "ssm_conv1d",
        ("bwd_dw", target, kernel_size, x_dt, eff_w_dt, has_bias, eff_b_dt, silu, has_doc_id, dw_dt, eff_db_dt),
        kname,
        _compile,
    )


def _get_step_kernel(
    target: str,
    kernel_size: int,
    x_dt: str,
    st_dt: str,
    w_dt: str,
    has_bias: bool,
    b_dt: str,
    silu: bool,
    has_reset: bool,
) -> NativeKernel:
    eff_b_dt = b_dt if has_bias else w_dt
    b_tag = f"_b{eff_b_dt}" if has_bias else ""
    silu_tag = "_silu" if silu else ""
    rst_tag = "_rst" if has_reset else ""
    kname = f"sleek_causal_conv1d_step_k{kernel_size}_{x_dt}_st{st_dt}_w{w_dt}{b_tag}{silu_tag}{rst_tag}"

    def _compile() -> bytes:
        ptx = causal_conv1d_step_ptx(
            target,
            kernel_size=kernel_size,
            dtype=x_dt,
            state_dtype=st_dt,
            weight_dtype=w_dt,
            has_bias=has_bias,
            bias_dtype=eff_b_dt,
            silu=silu,
            has_reset=has_reset,
        )
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel(
        "ssm_conv1d",
        ("step", target, kernel_size, x_dt, st_dt, w_dt, has_bias, eff_b_dt, silu, has_reset),
        kname,
        _compile,
    )


# ---------------------------------------------------------------------------
# 3. Pre-allocated CUDAGraph-Safe Conv1dBwdWorkspace
# ---------------------------------------------------------------------------


class Conv1dBwdWorkspace:
    """Pre-allocated gradient output workspace for 0-alloc ``causal_conv1d_bwd``.

    Because ``causal_conv1d_bwd`` uses zero atomics and zero intermediate scratch buffers,
    ``Conv1dBwdWorkspace`` holds only the gradient output tensors (``dx``, ``dw``, and optional
    ``dbias``) so ``causal_conv1d_bwd(..., bwd_workspace=bws)`` executes with 0 dynamic
    allocations and 0 host syncs during ``CUDAGraph`` capture and replay.
    """

    def __init__(
        self,
        *,
        batch_size: int,
        seq_len: int,
        channels: int,
        kernel_size: int,
        x_dtype: str = "bfloat16",
        has_bias: bool = False,
        dw_dtype: str = "float32",
        dbias_dtype: str = "float32",
        dx: Any,
        dw: Any,
        dbias: Any = None,
    ) -> None:
        fn = "Conv1dBwdWorkspace"
        B, T, D, K = _validate_conv_dims(batch_size, seq_len, channels, kernel_size, fn)
        x_norm = _validate_f32_or_bf16(x_dtype, "x_dtype", fn)
        dw_norm = _validate_f32_or_bf16(dw_dtype, "dw_dtype", fn)
        db_norm = _validate_f32_or_bf16(dbias_dtype, "dbias_dtype", fn)

        self.batch_size = B
        self.seq_len = T
        self.channels = D
        self.kernel_size = K
        self.x_dtype = x_norm
        self.has_bias = bool(has_bias)
        self.dw_dtype = dw_norm
        self.dbias_dtype = db_norm
        self.dx = dx
        self.dw = dw
        self.dbias = dbias

        self.validate(
            B,
            T,
            D,
            K,
            x_dtype=x_norm,
            has_bias=self.has_bias,
            dw_dtype=dw_norm,
            dbias_dtype=db_norm,
        )

    @classmethod
    def allocate(
        cls,
        batch_size: int,
        seq_len: int,
        channels: int,
        kernel_size: int,
        *,
        x_dtype: str = "bfloat16",
        has_bias: bool = False,
        dw_dtype: str = "float32",
        dbias_dtype: str = "float32",
        ref: Any = None,
    ) -> "Conv1dBwdWorkspace":
        """Allocate a fresh ``Conv1dBwdWorkspace`` matching ``ref``'s framework (or ``sleek.Tensor``)."""
        fn = "Conv1dBwdWorkspace.allocate"
        if _capture.depth:
            raise CaptureError(
                f"{fn}: cannot allocate workspace buffers during CUDA Graph capture; "
                "pre-allocate Conv1dBwdWorkspace outside sleek.cuda.graph(...)"
            )
        B, T, D, K = _validate_conv_dims(batch_size, seq_len, channels, kernel_size, fn)
        x_norm = _validate_f32_or_bf16(x_dtype, "x_dtype", fn)
        dw_norm = _validate_f32_or_bf16(dw_dtype, "dw_dtype", fn)
        db_norm = _validate_f32_or_bf16(dbias_dtype, "dbias_dtype", fn)

        if ref is None:
            from .._dtype import by_name as _dt_by_name
            from .._tensor import empty as _empty

            def _alloc(shape: tuple[int, ...], dt: str) -> Any:
                return _empty(shape, dtype=_dt_by_name(dt), device="cuda")
        else:
            if not getattr(ref, "is_cuda", False):
                raise TypeError(f"{fn}: ref tensor must live on CUDA")
            ref_dev = _check_same_cuda_device([("ref", ref)], fn)
            _check_primary_cuda_device(ref_dev, fn)

            def _alloc(shape: tuple[int, ...], dt: str) -> Any:
                return alloc_like(ref, shape, dtype=dt)

        return cls(
            batch_size=B,
            seq_len=T,
            channels=D,
            kernel_size=K,
            x_dtype=x_norm,
            has_bias=bool(has_bias),
            dw_dtype=dw_norm,
            dbias_dtype=db_norm,
            dx=_alloc((B, T, D), x_norm),
            dw=_alloc((D, K), dw_norm),
            dbias=_alloc((D,), db_norm) if has_bias else None,
        )

    def _named_buffers(self) -> list[tuple[str, Any]]:
        fields = (("dx", self.dx), ("dw", self.dw), ("dbias", self.dbias))
        return [(f"bwd_workspace.{n}", b) for n, b in fields if b is not None]

    def _active_written_buffers(self, *, has_bias: bool) -> list[tuple[str, Any]]:
        fields: list[tuple[str, Any]] = [("dx", self.dx), ("dw", self.dw)]
        if has_bias:
            fields.append(("dbias", self.dbias))
        return [(f"bwd_workspace.{n}", b) for n, b in fields if b is not None]

    def validate(
        self,
        batch_size: int,
        seq_len: int,
        channels: int,
        kernel_size: int,
        *,
        x_dtype: str,
        has_bias: bool,
        dw_dtype: str | None = None,
        dbias_dtype: str | None = None,
    ) -> None:
        fn = "Conv1dBwdWorkspace.validate"
        B, T, D, K = _validate_conv_dims(batch_size, seq_len, channels, kernel_size, fn)
        x_norm = _validate_f32_or_bf16(x_dtype, "x_dtype", fn)
        want_dw_dts = (
            (_validate_f32_or_bf16(dw_dtype, "dw_dtype", fn),)
            if dw_dtype is not None
            else _FP32_OR_BF16
        )
        want_db_dts = (
            (_validate_f32_or_bf16(dbias_dtype, "dbias_dtype", fn),)
            if dbias_dtype is not None
            else _FP32_OR_BF16
        )

        if self.dx is None or self.dw is None:
            raise ValueError(f"{fn}: bwd_workspace.dx and bwd_workspace.dw must be non-None")
        if has_bias and self.dbias is None:
            raise ValueError(f"{fn}: bwd_workspace.dbias is required when bias is provided")

        specs: list[tuple[str, Any, tuple[int, ...], tuple[str, ...]]] = [
            ("dx", self.dx, (B, T, D), (x_norm,)),
            ("dw", self.dw, (D, K), want_dw_dts),
        ]
        if has_bias:
            specs.append(("dbias", self.dbias, (D,), want_db_dts))

        checked: list[tuple[str, Any]] = []
        for name, buf, shape, want_dts in specs:
            _check_cuda_tensor(f"bwd_workspace.{name}", buf, want_dts, fn)
            _check_writable(f"bwd_workspace.{name}", buf, fn)
            if tuple(int(v) for v in buf.shape) != shape:
                raise ValueError(
                    f"{fn}: bwd_workspace.{name} shape {tuple(buf.shape)} != expected {shape}"
                )
            checked.append((f"bwd_workspace.{name}", buf))

        ws_dev = _check_same_cuda_device(checked, fn)
        _check_primary_cuda_device(ws_dev, fn)
        for i in range(len(checked)):
            n1, b1 = checked[i]
            for j in range(i + 1, len(checked)):
                n2, b2 = checked[j]
                if _ranges_overlap(b1, b2):
                    raise ValueError(f"{fn}: {n1} and {n2} must not alias or overlap in memory")

    @property
    def nbytes(self) -> int:
        total = 0
        for _, buf in self._named_buffers():
            total += int(buf.numel()) * int(buf.element_size())
        return total

    def explain(self) -> str:
        mib = self.nbytes / float(1 << 20)
        return (
            f"Conv1dBwdWorkspace(B={self.batch_size}, T={self.seq_len}, D={self.channels}, "
            f"K={self.kernel_size}, x_dtype={self.x_dtype}, dw_dtype={self.dw_dtype}, "
            f"has_bias={self.has_bias}, vram={mib:.2f} MiB)"
        )

    def __repr__(self) -> str:
        return self.explain()


# ---------------------------------------------------------------------------
# 4. Public Runtime Entry Points (Forward, Backward & O(1) Recurrent Step)
# ---------------------------------------------------------------------------


def causal_conv1d(
    x: Any,
    weight: Any,
    bias: Any = None,
    *,
    silu: bool = True,
    doc_id: Any = None,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
):
    """Run channel-last ``[B, T, D]`` pure-PTX causal depthwise 1-D convolution forward.

    Arguments:
      - ``x``: ``[B, T, D]`` (``float32`` or ``bfloat16``) contiguous CUDA input.
      - ``weight``: ``[D, K]`` (``float32`` or ``bfloat16``) causal filter with ``K in {2, 3, 4}``.
      - ``bias``: optional ``[D]`` (``float32`` or ``bfloat16``) additive channel bias.
      - ``silu``: apply fused numerically stable SiLU activation ``u * sigmoid(u)`` (default ``True``).
      - ``doc_id``: optional ``int32[B, T]`` packed document IDs; positions with ``doc_id < 0``
        output ``0.0`` and taps crossing ``doc_id`` boundaries are treated as ``0.0``.
      - ``out``: optional pre-allocated ``[B, T, D]`` output matching ``x.dtype`` (0 allocs ->
        ``CUDAGraph``-capturable).
    """
    fn = "causal_conv1d"
    if len(x.shape) != 3:
        raise ValueError(f"{fn}: x must be 3-D [B, T, D], got {tuple(x.shape)}")
    if len(weight.shape) != 2:
        raise ValueError(f"{fn}: weight must be 2-D [D, K], got {tuple(weight.shape)}")
    B, T, D = (int(v) for v in x.shape)
    Dw, K = (int(v) for v in weight.shape)
    if Dw != D:
        raise ValueError(f"{fn}: weight channels ({Dw}) must match x channels ({D})")
    B, T, D, K = _validate_conv_dims(B, T, D, K, fn)

    x_dt = _check_cuda_tensor("x", x, _FP32_OR_BF16, fn)
    w_dt = _check_cuda_tensor("weight", weight, _FP32_OR_BF16, fn)

    read_inputs: list[tuple[str, Any]] = [("x", x), ("weight", weight)]

    has_bias = bias is not None
    b_dt = w_dt
    if has_bias:
        if len(bias.shape) != 1 or int(bias.shape[0]) != D:
            raise ValueError(f"{fn}: bias must have shape ({D},), got {tuple(bias.shape)}")
        b_dt = _check_cuda_tensor("bias", bias, _FP32_OR_BF16, fn)
        read_inputs.append(("bias", bias))

    has_doc_id = doc_id is not None
    if has_doc_id:
        if len(doc_id.shape) != 2 or tuple(int(v) for v in doc_id.shape) != (B, T):
            raise ValueError(f"{fn}: doc_id must have shape {(B, T)}, got {tuple(doc_id.shape)}")
        _check_cuda_tensor("doc_id", doc_id, ("int32",), fn)
        read_inputs.append(("doc_id", doc_id))

    if out is not None:
        if tuple(int(v) for v in out.shape) != (B, T, D):
            raise ValueError(f"{fn}: out shape {tuple(out.shape)} != expected {(B, T, D)}")
        _check_cuda_tensor("out", out, (x_dt,), fn)
        _check_writable("out", out, fn)

    dev_items: list[tuple[str, Any]] = [*read_inputs]
    if out is not None:
        dev_items.append(("out", out))
    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)

    if out is not None:
        for name, buf in read_inputs:
            if _ranges_overlap(out, buf):
                raise ValueError(f"{fn}: out must not alias or overlap {name} in memory")

    alloc_ref = _pick_stream_ref(read_inputs)
    stream_ref = _pick_stream_ref(dev_items)
    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(stream_ref, stream)

    if out is None:
        if _capture.depth:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(alloc_ref, eff_stream) as foreign_ext:
            out = alloc_like(alloc_ref, (B, T, D), dtype=x_dt)
            _record_foreign_stream(out, foreign_ext)

    grid_x = B * T
    grid_y = (D + 255) // 256
    _validate_grid_x(grid_x, "fwd", fn)

    nk = _get_fwd_kernel(eff_target, K, x_dt, w_dt, has_bias, b_dt, bool(silu), has_doc_id)
    null_ptr = ("u64", 0)
    nk.launch(
        grid=(grid_x, grid_y, 1),
        block=(256, 1, 1),
        args=[
            x,
            weight,
            bias if has_bias else null_ptr,
            doc_id if has_doc_id else null_ptr,
            out,
            int(T),
            int(D),
        ],
        stream=eff_stream,
    )
    _bump_version(out)
    return out


def causal_conv1d_bwd(
    dy: Any,
    x: Any,
    weight: Any,
    bias: Any = None,
    *,
    silu: bool = True,
    doc_id: Any = None,
    bwd_workspace: Conv1dBwdWorkspace | None = None,
    target: str | None = None,
    stream: Any = None,
) -> dict[str, Any]:
    """Run exact 0-bit deterministic pure-PTX analytic backward for ``causal_conv1d``.

    Returns a dictionary with exact gradients:
      - ``"dx"``: ``[B, T, D]`` matching ``x.dtype`` (``float32`` or ``bfloat16``).
      - ``"dw"``: ``[D, K]`` (``float32`` by default, or ``bwd_workspace.dw.dtype``).
      - ``"dbias"``: ``[D]`` (``float32`` by default, or ``bwd_workspace.dbias.dtype``) if
        ``bias is not None`` else ``None``.

    Zero floating-point atomics and zero scratch memory; executes with 0 dynamic allocations when
    ``bwd_workspace`` is pre-allocated for ``CUDAGraph`` capture and replay.
    """
    fn = "causal_conv1d_bwd"
    if len(x.shape) != 3:
        raise ValueError(f"{fn}: x must be 3-D [B, T, D], got {tuple(x.shape)}")
    if len(dy.shape) != 3 or tuple(int(v) for v in dy.shape) != tuple(int(v) for v in x.shape):
        raise ValueError(f"{fn}: dy must have shape {tuple(x.shape)}, got {tuple(dy.shape)}")
    if len(weight.shape) != 2:
        raise ValueError(f"{fn}: weight must be 2-D [D, K], got {tuple(weight.shape)}")
    B, T, D = (int(v) for v in x.shape)
    Dw, K = (int(v) for v in weight.shape)
    if Dw != D:
        raise ValueError(f"{fn}: weight channels ({Dw}) must match x channels ({D})")
    B, T, D, K = _validate_conv_dims(B, T, D, K, fn)

    x_dt = _check_cuda_tensor("x", x, _FP32_OR_BF16, fn)
    _check_cuda_tensor("dy", dy, (x_dt,), fn)
    w_dt = _check_cuda_tensor("weight", weight, _FP32_OR_BF16, fn)

    read_inputs: list[tuple[str, Any]] = [("dy", dy), ("x", x), ("weight", weight)]

    has_bias = bias is not None
    b_dt = w_dt
    if has_bias:
        if len(bias.shape) != 1 or int(bias.shape[0]) != D:
            raise ValueError(f"{fn}: bias must have shape ({D},), got {tuple(bias.shape)}")
        b_dt = _check_cuda_tensor("bias", bias, _FP32_OR_BF16, fn)
        read_inputs.append(("bias", bias))

    has_doc_id = doc_id is not None
    if has_doc_id:
        if len(doc_id.shape) != 2 or tuple(int(v) for v in doc_id.shape) != (B, T):
            raise ValueError(f"{fn}: doc_id must have shape {(B, T)}, got {tuple(doc_id.shape)}")
        _check_cuda_tensor("doc_id", doc_id, ("int32",), fn)
        read_inputs.append(("doc_id", doc_id))

    provided_written: list[tuple[str, Any]] = []
    if bwd_workspace is not None:
        if not isinstance(bwd_workspace, Conv1dBwdWorkspace):
            raise TypeError(
                f"{fn}: bwd_workspace must be a Conv1dBwdWorkspace, got {type(bwd_workspace).__name__}"
            )
        bwd_workspace.validate(B, T, D, K, x_dtype=x_dt, has_bias=has_bias)
        provided_written.extend(bwd_workspace._active_written_buffers(has_bias=has_bias))

    dev_idx = _check_same_cuda_device([*read_inputs, *provided_written], fn)
    _check_primary_cuda_device(dev_idx, fn)

    for i in range(len(provided_written)):
        wn1, wb1 = provided_written[i]
        for j in range(i + 1, len(provided_written)):
            wn2, wb2 = provided_written[j]
            if _ranges_overlap(wb1, wb2):
                raise ValueError(f"{fn}: {wn1} and {wn2} must not alias or overlap in memory")
        for rn, rb in read_inputs:
            if _ranges_overlap(wb1, rb):
                raise ValueError(f"{fn}: {wn1} must not alias or overlap {rn} in memory")

    alloc_ref = _pick_stream_ref(read_inputs)
    stream_ref = _pick_stream_ref([*read_inputs, *provided_written])
    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(stream_ref, stream)

    if bwd_workspace is None:
        if _capture.depth:
            raise CaptureError(
                f"{fn}: 'bwd_workspace' must be pre-allocated during CUDA Graph capture"
            )
        with _allocation_stream(alloc_ref, eff_stream) as foreign_ext:
            bwd_workspace = Conv1dBwdWorkspace.allocate(
                B,
                T,
                D,
                K,
                x_dtype=x_dt,
                has_bias=has_bias,
                dw_dtype="float32",
                dbias_dtype="float32",
                ref=alloc_ref,
            )
            for _, bws_b in bwd_workspace._named_buffers():
                _record_foreign_stream(bws_b, foreign_ext)

    dw_dt = dtype_name(bwd_workspace.dw)
    db_dt = dtype_name(bwd_workspace.dbias) if has_bias else "float32"

    grid_bt = B * T
    grid_dy = (D + 255) // 256
    _validate_grid_x(grid_bt, "bwd_dx", fn)
    _validate_grid_x(D, "bwd_dw", fn)

    null_ptr = ("u64", 0)

    # Kernel 1: dx (zero atomics, register-cached recomputation)
    k_dx = _get_bwd_dx_kernel(eff_target, K, x_dt, w_dt, has_bias, b_dt, bool(silu), has_doc_id)
    k_dx.launch(
        grid=(grid_bt, grid_dy, 1),
        block=(256, 1, 1),
        args=[
            dy,
            x,
            weight,
            bias if has_bias else null_ptr,
            doc_id if has_doc_id else null_ptr,
            bwd_workspace.dx,
            int(T),
            int(D),
        ],
        stream=eff_stream,
    )

    # Kernel 2: dw & optional dbias (1 CTA per channel, deterministic CTA sum reduction)
    k_dw = _get_bwd_dw_kernel(
        eff_target, K, x_dt, w_dt, has_bias, b_dt, bool(silu), has_doc_id, dw_dt, db_dt
    )
    k_dw.launch(
        grid=(D, 1, 1),
        block=(256, 1, 1),
        args=[
            dy,
            x,
            weight,
            bias if has_bias else null_ptr,
            doc_id if has_doc_id else null_ptr,
            bwd_workspace.dw,
            bwd_workspace.dbias if has_bias else null_ptr,
            int(grid_bt),
            int(T),
            int(D),
        ],
        stream=eff_stream,
    )

    for _, buf in bwd_workspace._active_written_buffers(has_bias=has_bias):
        _bump_version(buf)

    return {
        "dx": bwd_workspace.dx,
        "dw": bwd_workspace.dw,
        "dbias": bwd_workspace.dbias if has_bias else None,
    }


def causal_conv1d_step(
    x_t: Any,
    weight: Any,
    conv_state: Any,
    bias: Any = None,
    *,
    silu: bool = True,
    reset_flag: Any = None,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
):
    """Run O(1) single-token causal depthwise 1-D convolution decode (mutates ``conv_state`` IN-PLACE).

    Arguments:
      - ``x_t``: ``[B, D]`` (``float32`` or ``bfloat16``) current token activations.
      - ``weight``: ``[D, K]`` (``float32`` or ``bfloat16``) causal filter with ``K in {2, 3, 4}``.
      - ``conv_state``: ``[B, K - 1, D]`` (``float32`` or ``bfloat16``) channel-contiguous rolling
        history buffer (slot ``0`` = oldest token ``t - (K - 1)``, slot ``K - 2`` = most recent
        token ``t - 1``). Shifted in-place with ``x_t`` inserted at slot ``K - 2``.
      - ``bias``: optional ``[D]`` (``float32`` or ``bfloat16``) additive channel bias.
      - ``silu``: apply fused numerically stable SiLU activation (default ``True``).
      - ``reset_flag``: optional ``int32[B]`` per-batch reset mask; when ``reset_flag[b] != 0``,
        prior history slots for batch ``b`` are treated as ``0.0`` (NaN-safe without reading stale
        state) before shifting in ``x_t``.
      - ``out``: optional pre-allocated ``[B, D]`` output matching ``x_t.dtype`` (0 allocs ->
        ``CUDAGraph``-capturable; exact in-place aliasing ``out is x_t`` is supported).
    """
    fn = "causal_conv1d_step"
    if len(x_t.shape) != 2:
        raise ValueError(f"{fn}: x_t must be 2-D [B, D], got {tuple(x_t.shape)}")
    if len(weight.shape) != 2:
        raise ValueError(f"{fn}: weight must be 2-D [D, K], got {tuple(weight.shape)}")
    B, D = (int(v) for v in x_t.shape)
    Dw, K = (int(v) for v in weight.shape)
    if Dw != D:
        raise ValueError(f"{fn}: weight channels ({Dw}) must match x_t channels ({D})")
    B, _T, D, K = _validate_conv_dims(B, 1, D, K, fn)
    if len(conv_state.shape) != 3 or tuple(int(v) for v in conv_state.shape) != (B, K - 1, D):
        raise ValueError(
            f"{fn}: conv_state must have shape {(B, K - 1, D)}, got {tuple(conv_state.shape)}"
        )

    x_dt = _check_cuda_tensor("x_t", x_t, _FP32_OR_BF16, fn)
    w_dt = _check_cuda_tensor("weight", weight, _FP32_OR_BF16, fn)
    st_dt = _check_cuda_tensor("conv_state", conv_state, _FP32_OR_BF16, fn)
    _check_writable("conv_state", conv_state, fn)

    step_inputs: list[tuple[str, Any]] = [("x_t", x_t), ("weight", weight)]

    has_bias = bias is not None
    b_dt = w_dt
    if has_bias:
        if len(bias.shape) != 1 or int(bias.shape[0]) != D:
            raise ValueError(f"{fn}: bias must have shape ({D},), got {tuple(bias.shape)}")
        b_dt = _check_cuda_tensor("bias", bias, _FP32_OR_BF16, fn)
        step_inputs.append(("bias", bias))

    has_reset = reset_flag is not None
    if has_reset:
        if len(reset_flag.shape) != 1 or int(reset_flag.shape[0]) != B:
            raise ValueError(
                f"{fn}: reset_flag must have shape ({B},), got {tuple(reset_flag.shape)}"
            )
        _check_cuda_tensor("reset_flag", reset_flag, ("int32",), fn)
        step_inputs.append(("reset_flag", reset_flag))

    if out is not None:
        if tuple(int(v) for v in out.shape) != (B, D):
            raise ValueError(f"{fn}: out shape {tuple(out.shape)} != expected {(B, D)}")
        _check_cuda_tensor("out", out, (x_dt,), fn)
        _check_writable("out", out, fn)

    dev_items: list[tuple[str, Any]] = [*step_inputs, ("conv_state", conv_state)]
    if out is not None:
        dev_items.append(("out", out))
    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)

    for name, buf in step_inputs:
        if _ranges_overlap(conv_state, buf):
            raise ValueError(f"{fn}: conv_state must not alias or overlap {name} in memory")
    if out is not None:
        if _ranges_overlap(conv_state, out):
            raise ValueError(f"{fn}: conv_state and out must not alias or overlap in memory")
        for name, buf in step_inputs:
            if _ranges_overlap(out, buf):
                if name == "x_t" and _is_exact_same_buffer(out, buf):
                    continue
                raise ValueError(
                    f"{fn}: out must not alias or partially overlap {name} in memory"
                )

    alloc_ref = _pick_stream_ref(step_inputs)
    stream_ref = _pick_stream_ref(dev_items)
    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(stream_ref, stream)

    if out is None:
        if _capture.depth:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(alloc_ref, eff_stream) as foreign_ext:
            out = alloc_like(alloc_ref, (B, D), dtype=x_dt)
            _record_foreign_stream(out, foreign_ext)

    grid_y = (D + 255) // 256
    _validate_grid_x(B, "step", fn)

    nk = _get_step_kernel(eff_target, K, x_dt, st_dt, w_dt, has_bias, b_dt, bool(silu), has_reset)
    null_ptr = ("u64", 0)
    nk.launch(
        grid=(B, grid_y, 1),
        block=(256, 1, 1),
        args=[
            x_t,
            conv_state,
            weight,
            bias if has_bias else null_ptr,
            reset_flag if has_reset else null_ptr,
            out,
            int(D),
        ],
        stream=eff_stream,
    )
    _bump_version(conv_state)
    _bump_version(out)
    return out


# ---------------------------------------------------------------------------
# 5. Independent Pure-NumPy Float64 Reference Oracles (Forward, Backward & Step)
# ---------------------------------------------------------------------------


def _validate_doc_id_np(doc_id: Any, B: int, T: int, fn_name: str) -> np.ndarray | None:
    if doc_id is None:
        return None
    arr = np.asarray(doc_id)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"{fn_name}: doc_id must have an integer dtype, got {arr.dtype}")
    if arr.shape != (B, T):
        raise ValueError(f"{fn_name}: doc_id must have shape {(B, T)}, got {arr.shape}")
    return arr.astype(np.int64, copy=False)


def _compute_preact_f64(
    x_arr: np.ndarray,
    w_arr: np.ndarray,
    bias_arr: np.ndarray | None,
    doc_arr: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    B, T, D = x_arr.shape
    K = w_arr.shape[1]
    valid_pos = (doc_arr >= 0) if doc_arr is not None else None

    u = np.zeros((B, T, D), dtype=np.float64)
    if bias_arr is not None:
        u = u + bias_arr[None, None, :]

    for k in range(K):
        s = K - 1 - k
        if s == 0:
            x_tap = np.where(valid_pos[:, :, None], x_arr, 0.0) if valid_pos is not None else x_arr
            u = u + x_tap * w_arr[None, None, :, k]
        elif s < T:
            if doc_arr is not None and valid_pos is not None:
                same_doc = valid_pos[:, s:] & (doc_arr[:, s:] == doc_arr[:, : T - s])
                x_slice = np.where(same_doc[:, :, None], x_arr[:, : T - s, :], 0.0)
            else:
                x_slice = x_arr[:, : T - s, :]
            u[:, s:, :] = u[:, s:, :] + x_slice * w_arr[None, None, :, k]

    return u, valid_pos


def causal_conv1d_reference_f64(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    silu: bool = True,
    doc_id: np.ndarray | None = None,
) -> np.ndarray:
    """Exact pure-NumPy ``float64`` forward oracle for channel-last ``[B, T, D]`` causal conv1d."""
    fn = "causal_conv1d_reference_f64"
    x_arr = np.asarray(x, dtype=np.float64)
    w_arr = np.asarray(weight, dtype=np.float64)
    if x_arr.ndim != 3:
        raise ValueError(f"{fn}: x must be 3-D [B, T, D], got {x_arr.shape}")
    if w_arr.ndim != 2:
        raise ValueError(f"{fn}: weight must be 2-D [D, K], got {w_arr.shape}")
    B, T, D = x_arr.shape
    Dw, K = w_arr.shape
    if B <= 0 or T <= 0 or D <= 0 or K <= 0 or Dw != D:
        raise ValueError(
            f"{fn}: invalid dimensions x={x_arr.shape}, weight={w_arr.shape}"
        )

    bias_arr: np.ndarray | None = None
    if bias is not None:
        bias_arr = np.asarray(bias, dtype=np.float64)
        if bias_arr.shape != (D,):
            raise ValueError(f"{fn}: bias must have shape {(D,)}, got {bias_arr.shape}")
    doc_arr = _validate_doc_id_np(doc_id, B, T, fn)

    u, valid_pos = _compute_preact_f64(x_arr, w_arr, bias_arr, doc_arr)
    if silu:
        sig, _ = _sigmoid_f64(u)
        with np.errstate(invalid="ignore"):
            y = np.where(np.isneginf(u), 0.0, u * sig)
    else:
        y = u

    if valid_pos is not None:
        y = np.where(valid_pos[:, :, None], y, 0.0)
    return y


def causal_conv1d_bwd_reference_f64(
    dy: np.ndarray,
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    silu: bool = True,
    doc_id: np.ndarray | None = None,
) -> dict[str, np.ndarray | None]:
    """Exact pure-NumPy ``float64`` analytic backward oracle for channel-last causal conv1d."""
    fn = "causal_conv1d_bwd_reference_f64"
    dy_arr = np.asarray(dy, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    w_arr = np.asarray(weight, dtype=np.float64)
    if x_arr.ndim != 3:
        raise ValueError(f"{fn}: x must be 3-D [B, T, D], got {x_arr.shape}")
    if dy_arr.shape != x_arr.shape:
        raise ValueError(f"{fn}: dy must have shape {x_arr.shape}, got {dy_arr.shape}")
    if w_arr.ndim != 2:
        raise ValueError(f"{fn}: weight must be 2-D [D, K], got {w_arr.shape}")
    B, T, D = x_arr.shape
    Dw, K = w_arr.shape
    if B <= 0 or T <= 0 or D <= 0 or K <= 0 or Dw != D:
        raise ValueError(
            f"{fn}: invalid dimensions x={x_arr.shape}, weight={w_arr.shape}"
        )

    bias_arr: np.ndarray | None = None
    if bias is not None:
        bias_arr = np.asarray(bias, dtype=np.float64)
        if bias_arr.shape != (D,):
            raise ValueError(f"{fn}: bias must have shape {(D,)}, got {bias_arr.shape}")
    doc_arr = _validate_doc_id_np(doc_id, B, T, fn)

    u, valid_pos = _compute_preact_f64(x_arr, w_arr, bias_arr, doc_arr)
    if silu:
        sig, oms = _sigmoid_f64(u)
        with np.errstate(invalid="ignore"):
            u_clamped = np.where(np.isnan(u), u, np.clip(u, -1000.0, 1000.0))
            dsilu = sig * (1.0 + u_clamped * oms)
        du = dy_arr * dsilu
    else:
        du = dy_arr.copy()

    if valid_pos is not None:
        du = np.where(valid_pos[:, :, None], du, 0.0)

    dx = np.zeros((B, T, D), dtype=np.float64)
    dw = np.zeros((D, K), dtype=np.float64)
    with np.errstate(invalid="ignore"):
        for k in range(K):
            s = K - 1 - k
            if s == 0:
                x_tap = (
                    np.where(valid_pos[:, :, None], x_arr, 0.0)
                    if valid_pos is not None
                    else x_arr
                )
                dx = dx + du * w_arr[None, None, :, k]
                dw[:, k] = np.sum(du * x_tap, axis=(0, 1))
            elif s < T:
                if doc_arr is not None and valid_pos is not None:
                    same_doc = valid_pos[:, s:] & (doc_arr[:, s:] == doc_arr[:, : T - s])
                    du_fwd = np.where(same_doc[:, :, None], du[:, s:, :], 0.0)
                    x_tap = np.where(same_doc[:, :, None], x_arr[:, : T - s, :], 0.0)
                else:
                    du_fwd = du[:, s:, :]
                    x_tap = x_arr[:, : T - s, :]
                dx[:, : T - s, :] = dx[:, : T - s, :] + du_fwd * w_arr[None, None, :, k]
                dw[:, k] = np.sum(du_fwd * x_tap, axis=(0, 1))

    dbias: np.ndarray | None = np.sum(du, axis=(0, 1)) if bias_arr is not None else None
    return {"dx": dx, "dw": dw, "dbias": dbias}


def causal_conv1d_step_reference_f64(
    x_t: np.ndarray,
    weight: np.ndarray,
    conv_state: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    silu: bool = True,
    reset_flag: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact pure-NumPy ``float64`` single-token recurrent decode oracle.

    Takes ``x_t: [B, D]``, ``weight: [D, K]``, and ``conv_state: [B, K - 1, D]`` and returns
    ``(y_t, next_conv_state)`` without mutating ``conv_state``.
    """
    fn = "causal_conv1d_step_reference_f64"
    x_arr = np.asarray(x_t, dtype=np.float64)
    w_arr = np.asarray(weight, dtype=np.float64)
    st_arr = np.asarray(conv_state, dtype=np.float64)
    if x_arr.ndim != 2:
        raise ValueError(f"{fn}: x_t must be 2-D [B, D], got {x_arr.shape}")
    if w_arr.ndim != 2:
        raise ValueError(f"{fn}: weight must be 2-D [D, K], got {w_arr.shape}")
    B, D = x_arr.shape
    Dw, K = w_arr.shape
    if B <= 0 or D <= 0 or K <= 0 or Dw != D:
        raise ValueError(
            f"{fn}: invalid dimensions x_t={x_arr.shape}, weight={w_arr.shape}"
        )
    if st_arr.shape != (B, K - 1, D):
        raise ValueError(
            f"{fn}: conv_state must have shape {(B, K - 1, D)}, got {st_arr.shape}"
        )

    bias_arr: np.ndarray | None = None
    if bias is not None:
        bias_arr = np.asarray(bias, dtype=np.float64)
        if bias_arr.shape != (D,):
            raise ValueError(f"{fn}: bias must have shape {(D,)}, got {bias_arr.shape}")

    if reset_flag is not None:
        rst_arr = np.asarray(reset_flag)
        if rst_arr.dtype != np.bool_ and not np.issubdtype(rst_arr.dtype, np.integer):
            raise TypeError(
                f"{fn}: reset_flag must have an integer or bool dtype, got {rst_arr.dtype}"
            )
        if rst_arr.shape != (B,):
            raise ValueError(f"{fn}: reset_flag must have shape {(B,)}, got {rst_arr.shape}")
        rst_mask = rst_arr != 0
        st_eff = np.where(rst_mask[:, None, None], 0.0, st_arr)
    else:
        st_eff = st_arr

    u = np.zeros((B, D), dtype=np.float64)
    if bias_arr is not None:
        u = u + bias_arr[None, :]
    for k in range(K - 1):
        u = u + st_eff[:, k, :] * w_arr[None, :, k]
    u = u + x_arr * w_arr[None, :, K - 1]

    if silu:
        sig, _ = _sigmoid_f64(u)
        with np.errstate(invalid="ignore"):
            y_t = np.where(np.isneginf(u), 0.0, u * sig)
    else:
        y_t = u

    next_state = np.empty_like(st_eff)
    if K > 2:
        next_state[:, :-1, :] = st_eff[:, 1:, :]
    if K > 1:
        next_state[:, -1, :] = x_arr
    return y_t, next_state
