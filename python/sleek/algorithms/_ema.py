# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX 8.8/9.5 Segmented Causal 1st-Order Gated EMA Scan (Forward, Backward, Decode Step).

Implements exact causal segmented gated exponential moving average recurrence directly in FP32
without ``log(1 - p)`` or ``exp`` (exact at both ``p = 0.0`` and ``p = 1.0`` with zero singularity):

  ``h[b, t, d] = (1 - p[b, t, d]) * h_prev[b, t, d] + p[b, t, d] * x[b, t, d]``

Design invariants:
  - Zero ``torch`` imports (``SLEEK_DSL_BLOCK=torch`` clean).
  - Zero module-level mutable dict/list/set state (passes ``tests/test_algorithms.py`` AST lint).
  - Strictly 0-bit deterministic: ZERO floating-point ``atomicAdd`` anywhere (scalar gate backward
    uses a 2-stage deterministic CTA-tree reduction via optional ``EMABwdWorkspace``).
  - ``0 B`` local-memory stack spills and ``sleek_ptx.lint_text`` 0 errors across ``sm_120a``,
    ``sm_100f``, ``sm_103f``, and ``sm_107f`` (``.version 9.5`` for ``sm_107*``/``sm_110*``,
    ``.version 8.8`` otherwise).
  - Full ``CUDAGraph`` discipline: zero host syncs; zero dynamic allocations when outputs (and
    ``EMABwdWorkspace`` for scalar-gate backward) are pre-allocated; raises ``CaptureError`` if an
    allocation is attempted during graph capture.
"""
from __future__ import annotations

import contextlib
import sys
from typing import Any

import numpy as np

from .. import _capture, cuda
from .._errors import CaptureError
from .._hosted_launch import _is_foreign_cuda_tensor
from ..ptx import (
    NativeKernel,
    alloc_like,
    compile_ptx_to_cubin,
    dtype_name,
    emit_cta_reduce_sum_256,
    emit_ld_elem,
    emit_st_elem,
    emit_warp_reduce_sum,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)

__all__ = [
    "EMABwdWorkspace",
    "gated_ema_dp_reduce_ptx",
    "gated_ema_scan",
    "gated_ema_scan_bwd",
    "gated_ema_scan_bwd_ptx",
    "gated_ema_scan_bwd_reference_f64",
    "gated_ema_scan_ptx",
    "gated_ema_scan_reference_f64",
    "gated_ema_step",
    "gated_ema_step_ptx",
    "gated_ema_step_reference_f64",
]

_FP32_OR_BF16 = ("float32", "bfloat16")
_CTA_D = 128
_MAX_GRID_X = (1 << 31) - 1
_MAX_I32 = (1 << 31) - 1


def _ptx_version(target: str) -> str:
    tgt = str(target).strip()
    if not tgt:
        raise ValueError("target must be a non-empty SM architecture string")
    return "9.5" if tgt.startswith(("sm_107", "sm_110")) else "8.8"


def _validate_target(target: str) -> str:
    tgt = str(target).strip()
    if not tgt:
        raise ValueError("target must be a non-empty SM architecture string")
    return tgt


def _validate_f32_or_bf16(dt: Any, name: str, fn_name: str) -> str:
    norm = dtype_name(dt)
    if norm not in _FP32_OR_BF16:
        raise TypeError(f"{fn_name}: {name} must be float32 or bfloat16, got {norm}")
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


def _cuda_device_index(t: Any) -> int:
    dev = getattr(t, "device", None)
    is_cuda_attr = getattr(t, "is_cuda", None)
    if is_cuda_attr is False:
        raise TypeError(f"tensor must live on CUDA, got device={dev!r}")
    dev_type = getattr(dev, "type", None)
    if dev_type is not None:
        if dev_type != "cuda":
            raise TypeError(f"tensor must live on CUDA, got device={dev!r}")
        idx = getattr(dev, "index", None)
        if idx is not None:
            return int(idx)
        return int(cuda.current_device()) if cuda.is_available() else 0
    if isinstance(dev, str):
        prefix, sep, idx_s = dev.strip().partition(":")
        if prefix != "cuda":
            raise TypeError(f"tensor must live on CUDA, got device={dev!r}")
        if sep and idx_s:
            return int(idx_s)
        return int(cuda.current_device()) if cuda.is_available() else 0
    if is_cuda_attr is True:
        return int(cuda.current_device()) if cuda.is_available() else 0
    raise TypeError(f"tensor must live on CUDA, got device={dev!r}")


def _check_primary_cuda_device(dev_idx: int, fn_name: str) -> None:
    if cuda.is_available():
        cur_dev = int(cuda.current_device())
        if dev_idx != cur_dev:
            raise ValueError(
                f"{fn_name}: tensors live on cuda:{dev_idx}, "
                f"but Sleek's active primary CUDA device is cuda:{cur_dev}"
            )


def _check_same_cuda_device(items: tuple[tuple[str, Any], ...] | list[tuple[str, Any]], fn_name: str) -> int:
    ref_name: str | None = None
    ref_idx: int | None = None
    for name, t in items:
        if t is None:
            continue
        idx = _cuda_device_index(t)
        if ref_idx is None:
            ref_name = name
            ref_idx = idx
        elif idx != ref_idx:
            raise ValueError(
                f"{fn_name}: all CUDA tensors must live on the same device "
                f"({ref_name} is on cuda:{ref_idx}, {name} is on cuda:{idx})"
            )
    return 0 if ref_idx is None else ref_idx


def _tensor_byte_range(t: Any) -> tuple[int, int]:
    nbytes = int(t.numel()) * int(t.element_size())
    if nbytes <= 0:
        return (0, 0)
    start = int(t.data_ptr())
    return (start, start + nbytes)


def _ranges_overlap(a: Any, b: Any) -> bool:
    a0, a1 = _tensor_byte_range(a)
    b0, b1 = _tensor_byte_range(b)
    if a0 == a1 or b0 == b1:
        return False
    return a0 < b1 and b0 < a1


def _is_exact_same_buffer(a: Any, b: Any) -> bool:
    return (
        int(a.data_ptr()) == int(b.data_ptr())
        and tuple(int(v) for v in a.shape) == tuple(int(v) for v in b.shape)
        and dtype_name(a) == dtype_name(b)
    )


def _check_writable(name: str, t: Any, fn_name: str) -> None:
    if getattr(t, "_ro", False):
        raise RuntimeError(f"{fn_name}: {name} is read-only and cannot be mutated")


def _bump_version(t: Any) -> None:
    base = getattr(t, "_base", None)
    if base is not None and isinstance(getattr(base, "version", None), int):
        base.version += 1


def _check_cuda_tensor(name: str, t: Any, want_dts: tuple[str, ...], fn_name: str) -> str:
    if not getattr(t, "is_cuda", False):
        raise TypeError(f"{fn_name}: {name} must live on CUDA")
    got_dt = dtype_name(t)
    if got_dt not in want_dts:
        raise TypeError(f"{fn_name}: {name} must have dtype in {want_dts}, got {got_dt}")
    if hasattr(t, "is_contiguous") and not t.is_contiguous():
        raise ValueError(f"{fn_name}: {name} must be contiguous")
    return got_dt


def _pick_stream_ref(items: list[tuple[str, Any]]) -> Any:
    for _, t in items:
        if t is not None and _is_foreign_cuda_tensor(t):
            return t
    for _, t in items:
        if t is not None:
            return t
    return None


@contextlib.contextmanager
def _allocation_stream(alloc_ref: Any, eff_stream: cuda.Stream | None):
    if eff_stream is None:
        yield None
        return
    if _is_foreign_cuda_tensor(alloc_ref):
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            raw_h = int(eff_stream.cuda_stream)
            dev = getattr(alloc_ref, "device", None)
            ext = (
                torch_mod.cuda.ExternalStream(raw_h, device=dev)
                if raw_h != 0
                else torch_mod.cuda.default_stream(dev)
            )
            with torch_mod.cuda.stream(ext):
                yield ext
            return
        yield None
        return
    with cuda.stream(eff_stream):
        yield None


def _record_foreign_stream(buf: Any, foreign_ext: Any) -> None:
    if foreign_ext is not None and buf is not None and hasattr(buf, "record_stream"):
        buf.record_stream(foreign_ext)


def _check_not_capturing(fn_name: str, what: str) -> None:
    if _capture.depth > 0:
        raise CaptureError(
            f"sleek.algorithms.{fn_name}: cannot allocate {what} during CUDA Graph capture; "
            "pre-allocate outputs and EMABwdWorkspace outside sleek.cuda.graph(...)"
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
# 1. Pure-PTX 8.8 / 9.5 Kernels (0 B spills, 0 float atomics)
# ---------------------------------------------------------------------------


def gated_ema_scan_ptx(
    target: str,
    *,
    x_dtype: str = "float32",
    p_dtype: str | None = None,
    out_dtype: str | None = None,
    scalar_p: bool = False,
) -> str:
    """Emit pure-PTX 8.8/9.5 zero-spill forward kernel for segmented causal 1st-order gated EMA scan.

    Grid: ``(B * ceil(D / 128), 1, 1)``, Block: ``(128, 1, 1)``.
    Each thread owns one ``(b, d)`` lane and scans ``t = 0 .. T - 1`` in FP32 registers via
    ``h = (1 - p) * h_prev + p * x`` with exact ``p = 0`` and ``p = 1`` behavior.
    """
    tgt = _validate_target(target)
    ptx_ver = _ptx_version(tgt)
    xdt = _validate_f32_or_bf16(x_dtype, "x_dtype", "gated_ema_scan_ptx")
    pdt = _validate_f32_or_bf16(x_dtype if p_dtype is None else p_dtype, "p_dtype", "gated_ema_scan_ptx")
    odt = _validate_f32_or_bf16(x_dtype if out_dtype is None else out_dtype, "out_dtype", "gated_ema_scan_ptx")
    sp_tag = "sp" if scalar_p else "ch"
    kname = f"sleek_ema_gated_scan_{xdt}_{pdt}_{odt}_{sp_tag}"

    x_sh = _elem_shift(xdt)
    p_sh = _elem_shift(pdt)
    o_sh = _elem_shift(odt)
    p_eb = _elem_bytes(pdt)
    need_h16 = "bfloat16" in (xdt, pdt, odt)

    p_init_lines = (
        [
            f"    shl.b64 %rd_off, %rd_bt0, {p_sh};",
            "    add.u64 %rd_p, %rd_p, %rd_off;",
            f"    mov.u64 %rd_p_step, {p_eb};",
        ]
        if scalar_p
        else [
            f"    shl.b64 %rd_off, %rd_btd0, {p_sh};",
            "    add.u64 %rd_p, %rd_p, %rd_off;",
            f"    shl.b64 %rd_p_step, %rd_D64, {p_sh};",
        ]
    )

    lines = [
        f".version {ptx_ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_p,",
        "    .param .u64 p_out,",
        "    .param .u64 p_seg_starts,",
        "    .param .u64 p_doc_id,",
        "    .param .u64 p_count,",
        "    .param .u64 p_init,",
        "    .param .u64 p_final,",
        "    .param .u32 p_T,",
        "    .param .u32 p_D,",
        "    .param .u32 p_n_d_tiles",
        ")",
        ".maxntid 128, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_tmp, %p_has_seg, %p_has_doc, %p_done, %p_inact;",
        "    .reg .pred %p_rst, %p_masked, %p_t_gt0, %p_doc_chg, %p_seg_nz;",
        "    .reg .u32 %r_cta, %r_ntiles, %r_b, %r_dtile, %r_tid, %r_d, %r_D, %r_Tu;",
        "    .reg .s32 %r_T, %r_act, %r_t, %r_doc, %r_prev_doc, %r_seg;",
        "    .reg .u64 %rd_D64, %rd_d64, %rd_bt0, %rd_btd0, %rd_bd, %rd_off, %rd_ptr;",
        "    .reg .u64 %rd_x, %rd_p, %rd_out, %rd_seg, %rd_doc, %rd_cnt, %rd_init, %rd_fin;",
        "    .reg .u64 %rd_x_step, %rd_p_step, %rd_out_step;",
        "    .reg .f32 %f_h, %f_hprev, %f_x, %f_p, %f_omp, %f_t0, %f_zero;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    mov.u32 %r_cta, %ctaid.x;",
        "    ld.param.u32 %r_ntiles, [p_n_d_tiles];",
        "    div.u32 %r_b, %r_cta, %r_ntiles;",
        "    rem.u32 %r_dtile, %r_cta, %r_ntiles;",
        "    shl.b32 %r_d, %r_dtile, 7;",
        "    mov.u32 %r_tid, %tid.x;",
        "    add.u32 %r_d, %r_d, %r_tid;",
        "    ld.param.u32 %r_D, [p_D];",
        "    setp.ge.u32 %p_oob, %r_d, %r_D;",
        "    @%p_oob bra DONE;",
        "",
        "    ld.param.u32 %r_Tu, [p_T];",
        "    cvt.s32.u32 %r_T, %r_Tu;",
        "    mov.s32 %r_act, %r_T;",
        "    ld.param.u64 %rd_cnt, [p_count];",
        "    setp.ne.u64 %p_tmp, %rd_cnt, 0;",
        "    @!%p_tmp bra AFTER_CNT;",
        "    mul.wide.u32 %rd_off, %r_b, 4;",
        "    add.u64 %rd_ptr, %rd_cnt, %rd_off;",
        "    ld.global.s32 %r_act, [%rd_ptr];",
        "    max.s32 %r_act, %r_act, 0;",
        "    min.s32 %r_act, %r_act, %r_T;",
        "AFTER_CNT:",
        "",
        "    cvt.u64.u32 %rd_D64, %r_D;",
        "    cvt.u64.u32 %rd_d64, %r_d;",
        "    mul.wide.u32 %rd_bd, %r_b, %r_D;",
        "    add.u64 %rd_bd, %rd_bd, %rd_d64;",
        "    mov.f32 %f_h, 0f00000000;",
        "    ld.param.u64 %rd_init, [p_init];",
        "    setp.ne.u64 %p_tmp, %rd_init, 0;",
        "    @!%p_tmp bra AFTER_INIT;",
        "    shl.b64 %rd_off, %rd_bd, 2;",
        "    add.u64 %rd_ptr, %rd_init, %rd_off;",
        "    ld.global.f32 %f_h, [%rd_ptr];",
        "AFTER_INIT:",
        "",
        "    mul.wide.u32 %rd_bt0, %r_b, %r_Tu;",
        "    mad.lo.u64 %rd_btd0, %rd_bt0, %rd_D64, %rd_d64;",
        "    ld.param.u64 %rd_x, [p_x];",
        f"    shl.b64 %rd_off, %rd_btd0, {x_sh};",
        "    add.u64 %rd_x, %rd_x, %rd_off;",
        f"    shl.b64 %rd_x_step, %rd_D64, {x_sh};",
        "    ld.param.u64 %rd_out, [p_out];",
        f"    shl.b64 %rd_off, %rd_btd0, {o_sh};",
        "    add.u64 %rd_out, %rd_out, %rd_off;",
        f"    shl.b64 %rd_out_step, %rd_D64, {o_sh};",
        "    ld.param.u64 %rd_p, [p_p];",
        *p_init_lines,
        "    shl.b64 %rd_off, %rd_bt0, 2;",
        "    ld.param.u64 %rd_seg, [p_seg_starts];",
        "    setp.ne.u64 %p_has_seg, %rd_seg, 0;",
        "    add.u64 %rd_seg, %rd_seg, %rd_off;",
        "    ld.param.u64 %rd_doc, [p_doc_id];",
        "    setp.ne.u64 %p_has_doc, %rd_doc, 0;",
        "    add.u64 %rd_doc, %rd_doc, %rd_off;",
        "    mov.s32 %r_prev_doc, 0;",
        "    mov.s32 %r_t, 0;",
        "",
        "LOOP_FWD:",
        "    setp.ge.s32 %p_done, %r_t, %r_T;",
        "    @%p_done bra DONE_LOOP;",
        "    setp.ge.s32 %p_inact, %r_t, %r_act;",
        "    @%p_inact bra WRITE_INACTIVE;",
        "",
        "    setp.ne.u32 %p_rst, 0, 0;",
        "    @!%p_has_doc bra AFTER_DOC;",
        "    ld.global.s32 %r_doc, [%rd_doc];",
        "    setp.lt.s32 %p_masked, %r_doc, 0;",
        "    @%p_masked bra WRITE_MASKED;",
        "    setp.gt.s32 %p_t_gt0, %r_t, 0;",
        "    setp.ne.s32 %p_doc_chg, %r_doc, %r_prev_doc;",
        "    and.pred %p_rst, %p_t_gt0, %p_doc_chg;",
        "    mov.s32 %r_prev_doc, %r_doc;",
        "AFTER_DOC:",
        "    @!%p_has_seg bra AFTER_SEG;",
        "    ld.global.s32 %r_seg, [%rd_seg];",
        "    setp.ne.s32 %p_seg_nz, %r_seg, 0;",
        "    or.pred %p_rst, %p_rst, %p_seg_nz;",
        "AFTER_SEG:",
        "    selp.f32 %f_hprev, 0f00000000, %f_h, %p_rst;",
        *emit_ld_elem(xdt, "%f_x", "%rd_x", "%h0"),
        *emit_ld_elem(pdt, "%f_p", "%rd_p", "%h0"),
        "    sub.f32 %f_omp, 0f3F800000, %f_p;",
        "    mul.f32 %f_t0, %f_omp, %f_hprev;",
        "    fma.rn.f32 %f_h, %f_p, %f_x, %f_t0;",
        *emit_st_elem(odt, "%f_h", "%rd_out", "%h0"),
        "    bra STEP_NEXT;",
        "",
        "WRITE_MASKED:",
        "    mov.s32 %r_prev_doc, %r_doc;",
        "    mov.f32 %f_h, 0f00000000;",
        "WRITE_INACTIVE:",
        "    mov.f32 %f_zero, 0f00000000;",
        *emit_st_elem(odt, "%f_zero", "%rd_out", "%h0"),
        "STEP_NEXT:",
        "    add.u64 %rd_x, %rd_x, %rd_x_step;",
        "    add.u64 %rd_p, %rd_p, %rd_p_step;",
        "    add.u64 %rd_out, %rd_out, %rd_out_step;",
        "    add.u64 %rd_seg, %rd_seg, 4;",
        "    add.u64 %rd_doc, %rd_doc, 4;",
        "    add.s32 %r_t, %r_t, 1;",
        "    bra LOOP_FWD;",
        "",
        "DONE_LOOP:",
        "    ld.param.u64 %rd_fin, [p_final];",
        "    setp.ne.u64 %p_tmp, %rd_fin, 0;",
        "    @!%p_tmp bra DONE;",
        "    shl.b64 %rd_off, %rd_bd, 2;",
        "    add.u64 %rd_ptr, %rd_fin, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_h;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return "\n".join(lines)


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
) -> str:
    """Emit pure-PTX 8.8/9.5 zero-spill reverse-scan backward kernel for segmented gated EMA.

    Grid: ``(B * ceil(D / 128), 1, 1)``, Block: ``(128, 1, 1)``.
    - When ``scalar_p=False``: writes per-channel ``dp[b, t, d]`` directly in ``dp_dtype``.
    - When ``scalar_p=True``: deterministically reduces each 128-lane CTA tile in FP32 (warp
      butterfly + 4-warp fixed-order SMEM sum, zero float atomics) and writes block-partial
      ``dp_partial[b, t, d_tile]`` (``float32[B, T, n_d_tiles]``) for stage-2 reduction via
      ``gated_ema_dp_reduce_ptx``.
    """
    tgt = _validate_target(target)
    ptx_ver = _ptx_version(tgt)
    xdt = _validate_f32_or_bf16(x_dtype, "x_dtype", "gated_ema_scan_bwd_ptx")
    pdt = _validate_f32_or_bf16(x_dtype if p_dtype is None else p_dtype, "p_dtype", "gated_ema_scan_bwd_ptx")
    hdt = _validate_f32_or_bf16(x_dtype if h_dtype is None else h_dtype, "h_dtype", "gated_ema_scan_bwd_ptx")
    dhdt = _validate_f32_or_bf16(hdt if dh_dtype is None else dh_dtype, "dh_dtype", "gated_ema_scan_bwd_ptx")
    dxdt = _validate_f32_or_bf16(xdt if dx_dtype is None else dx_dtype, "dx_dtype", "gated_ema_scan_bwd_ptx")
    dpdt = _validate_f32_or_bf16(pdt if dp_dtype is None else dp_dtype, "dp_dtype", "gated_ema_scan_bwd_ptx")

    sp_tag = "sp" if scalar_p else "ch"
    kname = f"sleek_ema_gated_bwd_{xdt}_{pdt}_{hdt}_{dhdt}_{dxdt}_{dpdt}_{sp_tag}"

    x_sh = _elem_shift(xdt)
    p_sh = _elem_shift(pdt)
    h_sh = _elem_shift(hdt)
    dh_sh = _elem_shift(dhdt)
    dx_sh = _elem_shift(dxdt)
    dp_sh = _elem_shift(dpdt)
    p_eb = _elem_bytes(pdt)

    need_h16 = "bfloat16" in (xdt, pdt, hdt, dhdt, dxdt) or ((not scalar_p) and dpdt == "bfloat16")

    scalar_decls = (
        [
            "    .shared .align 4 .f32 smem_dp[4];",
            "    .reg .pred %p_lane0, %p_tid0;",
            "    .reg .u32 %r_lane, %r_warp;",
            "    .reg .u64 %rd_sm_wr, %rd_nt64, %rd_dt64;",
            "    .reg .f32 %f_sh, %f_s0, %f_s1, %f_s2, %f_s3;",
        ]
        if scalar_p
        else []
    )

    scalar_setup = (
        [
            "    and.b32 %r_lane, %r_tid, 31;",
            "    shr.u32 %r_warp, %r_tid, 5;",
            "    setp.eq.u32 %p_lane0, %r_lane, 0;",
            "    setp.eq.u32 %p_tid0, %r_tid, 0;",
            "    mul.wide.u32 %rd_off, %r_warp, 4;",
            "    mov.u64 %rd_sm_wr, smem_dp;",
            "    add.u64 %rd_sm_wr, %rd_sm_wr, %rd_off;",
        ]
        if scalar_p
        else [
            "    @!%p_in_d bra DONE;",
        ]
    )

    p_init_lines = (
        [
            f"    shl.b64 %rd_off, %rd_bt_last, {p_sh};",
            "    add.u64 %rd_p, %rd_p, %rd_off;",
            f"    mov.u64 %rd_p_step, {p_eb};",
        ]
        if scalar_p
        else [
            f"    shl.b64 %rd_off, %rd_btd_last, {p_sh};",
            "    add.u64 %rd_p, %rd_p, %rd_off;",
            f"    shl.b64 %rd_p_step, %rd_D64, {p_sh};",
        ]
    )

    dp_init_lines = (
        [
            "    cvt.u64.u32 %rd_nt64, %r_ntiles;",
            "    cvt.u64.u32 %rd_dt64, %r_dtile;",
            "    mad.lo.u64 %rd_off, %rd_bt_last, %rd_nt64, %rd_dt64;",
            "    shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_dp, %rd_dp, %rd_off;",
            "    shl.b64 %rd_dp_step, %rd_nt64, 2;",
        ]
        if scalar_p
        else [
            f"    shl.b64 %rd_off, %rd_btd_last, {dp_sh};",
            "    add.u64 %rd_dp, %rd_dp, %rd_off;",
            f"    shl.b64 %rd_dp_step, %rd_D64, {dp_sh};",
        ]
    )

    dp_store_active = (
        [
            *emit_warp_reduce_sum("%f_dp", "%f_sh"),
            "    bar.sync 0;",
            "    @%p_lane0 st.shared.f32 [%rd_sm_wr], %f_dp;",
            "    bar.sync 0;",
            "    @!%p_tid0 bra STEP_NEXT;",
            "    ld.shared.f32 %f_s0, [smem_dp+0];",
            "    ld.shared.f32 %f_s1, [smem_dp+4];",
            "    ld.shared.f32 %f_s2, [smem_dp+8];",
            "    ld.shared.f32 %f_s3, [smem_dp+12];",
            "    add.f32 %f_s0, %f_s0, %f_s1;",
            "    add.f32 %f_s0, %f_s0, %f_s2;",
            "    add.f32 %f_s0, %f_s0, %f_s3;",
            "    st.global.f32 [%rd_dp], %f_s0;",
            "    bra STEP_NEXT;",
        ]
        if scalar_p
        else [
            *emit_st_elem(dpdt, "%f_dp", "%rd_dp", "%h0"),
            "    bra STEP_NEXT;",
        ]
    )

    dp_store_zero = (
        ["    @%p_tid0 st.global.f32 [%rd_dp], %f_zero;"]
        if scalar_p
        else emit_st_elem(dpdt, "%f_zero", "%rd_dp", "%h0")
    )

    lines = [
        f".version {ptx_ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_p,",
        "    .param .u64 p_h,",
        "    .param .u64 p_dh,",
        "    .param .u64 p_dx,",
        "    .param .u64 p_dp,",
        "    .param .u64 p_seg_starts,",
        "    .param .u64 p_doc_id,",
        "    .param .u64 p_count,",
        "    .param .u64 p_init,",
        "    .param .u64 p_d_init,",
        "    .param .u32 p_T,",
        "    .param .u32 p_D,",
        "    .param .u32 p_n_d_tiles",
        ")",
        ".maxntid 128, 1, 1",
        "{",
        "    .reg .pred %p_in_d, %p_tmp, %p_has_seg, %p_has_doc, %p_has_init;",
        "    .reg .pred %p_done, %p_inact, %p_masked, %p_rst, %p_t_gt0, %p_t0;",
        "    .reg .pred %p_doc_chg, %p_seg_nz;",
        "    .reg .u32 %r_cta, %r_ntiles, %r_b, %r_dtile, %r_tid, %r_d, %r_D, %r_Tu, %r_Tm1;",
        "    .reg .s32 %r_T, %r_act, %r_t, %r_doc, %r_prev_doc, %r_seg;",
        "    .reg .u64 %rd_D64, %rd_d64, %rd_bt_last, %rd_btd_last, %rd_bd, %rd_off, %rd_ptr;",
        "    .reg .u64 %rd_x, %rd_p, %rd_h, %rd_dh, %rd_dx, %rd_dp;",
        "    .reg .u64 %rd_seg, %rd_doc, %rd_cnt, %rd_init, %rd_init_bd, %rd_dinit;",
        "    .reg .u64 %rd_x_step, %rd_p_step, %rd_h_step, %rd_dh_step, %rd_dx_step, %rd_dp_step;",
        "    .reg .f32 %f_carry, %f_hprev, %f_dh, %f_x, %f_p, %f_gbar, %f_dx, %f_xmh;",
        "    .reg .f32 %f_dp, %f_omp, %f_next_c, %f_zero;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        *scalar_decls,
        "",
        "    mov.u32 %r_cta, %ctaid.x;",
        "    ld.param.u32 %r_ntiles, [p_n_d_tiles];",
        "    div.u32 %r_b, %r_cta, %r_ntiles;",
        "    rem.u32 %r_dtile, %r_cta, %r_ntiles;",
        "    shl.b32 %r_d, %r_dtile, 7;",
        "    mov.u32 %r_tid, %tid.x;",
        "    add.u32 %r_d, %r_d, %r_tid;",
        "    ld.param.u32 %r_D, [p_D];",
        "    setp.lt.u32 %p_in_d, %r_d, %r_D;",
        *scalar_setup,
        "",
        "    ld.param.u32 %r_Tu, [p_T];",
        "    cvt.s32.u32 %r_T, %r_Tu;",
        "    mov.s32 %r_act, %r_T;",
        "    ld.param.u64 %rd_cnt, [p_count];",
        "    setp.ne.u64 %p_tmp, %rd_cnt, 0;",
        "    @!%p_tmp bra AFTER_CNT;",
        "    mul.wide.u32 %rd_off, %r_b, 4;",
        "    add.u64 %rd_ptr, %rd_cnt, %rd_off;",
        "    ld.global.s32 %r_act, [%rd_ptr];",
        "    max.s32 %r_act, %r_act, 0;",
        "    min.s32 %r_act, %r_act, %r_T;",
        "AFTER_CNT:",
        "",
        "    cvt.u64.u32 %rd_D64, %r_D;",
        "    cvt.u64.u32 %rd_d64, %r_d;",
        "    mul.wide.u32 %rd_bd, %r_b, %r_D;",
        "    add.u64 %rd_bd, %rd_bd, %rd_d64;",
        "    ld.param.u64 %rd_init, [p_init];",
        "    setp.ne.u64 %p_has_init, %rd_init, 0;",
        "    shl.b64 %rd_off, %rd_bd, 2;",
        "    add.u64 %rd_init_bd, %rd_init, %rd_off;",
        "",
        "    sub.u32 %r_Tm1, %r_Tu, 1;",
        "    mul.wide.u32 %rd_bt_last, %r_b, %r_Tu;",
        "    cvt.u64.u32 %rd_off, %r_Tm1;",
        "    add.u64 %rd_bt_last, %rd_bt_last, %rd_off;",
        "    mad.lo.u64 %rd_btd_last, %rd_bt_last, %rd_D64, %rd_d64;",
        "",
        "    ld.param.u64 %rd_x, [p_x];",
        f"    shl.b64 %rd_off, %rd_btd_last, {x_sh};",
        "    add.u64 %rd_x, %rd_x, %rd_off;",
        f"    shl.b64 %rd_x_step, %rd_D64, {x_sh};",
        "    ld.param.u64 %rd_h, [p_h];",
        f"    shl.b64 %rd_off, %rd_btd_last, {h_sh};",
        "    add.u64 %rd_h, %rd_h, %rd_off;",
        f"    shl.b64 %rd_h_step, %rd_D64, {h_sh};",
        "    ld.param.u64 %rd_dh, [p_dh];",
        f"    shl.b64 %rd_off, %rd_btd_last, {dh_sh};",
        "    add.u64 %rd_dh, %rd_dh, %rd_off;",
        f"    shl.b64 %rd_dh_step, %rd_D64, {dh_sh};",
        "    ld.param.u64 %rd_dx, [p_dx];",
        f"    shl.b64 %rd_off, %rd_btd_last, {dx_sh};",
        "    add.u64 %rd_dx, %rd_dx, %rd_off;",
        f"    shl.b64 %rd_dx_step, %rd_D64, {dx_sh};",
        "    ld.param.u64 %rd_p, [p_p];",
        *p_init_lines,
        "    ld.param.u64 %rd_dp, [p_dp];",
        *dp_init_lines,
        "    shl.b64 %rd_off, %rd_bt_last, 2;",
        "    ld.param.u64 %rd_seg, [p_seg_starts];",
        "    setp.ne.u64 %p_has_seg, %rd_seg, 0;",
        "    add.u64 %rd_seg, %rd_seg, %rd_off;",
        "    ld.param.u64 %rd_doc, [p_doc_id];",
        "    setp.ne.u64 %p_has_doc, %rd_doc, 0;",
        "    add.u64 %rd_doc, %rd_doc, %rd_off;",
        "",
        "    mov.f32 %f_carry, 0f00000000;",
        "    sub.s32 %r_t, %r_T, 1;",
        "",
        "LOOP_BWD:",
        "    setp.lt.s32 %p_done, %r_t, 0;",
        "    @%p_done bra DONE_LOOP;",
        "    setp.ge.s32 %p_inact, %r_t, %r_act;",
        "    @%p_inact bra WRITE_ZERO_BWD;",
        "",
        "    setp.ne.u32 %p_rst, 0, 0;",
        "    @!%p_has_doc bra AFTER_DOC;",
        "    ld.global.s32 %r_doc, [%rd_doc];",
        "    setp.lt.s32 %p_masked, %r_doc, 0;",
        "    @%p_masked bra WRITE_ZERO_BWD;",
        "    setp.gt.s32 %p_t_gt0, %r_t, 0;",
        "    @!%p_t_gt0 bra AFTER_DOC;",
        "    sub.u64 %rd_ptr, %rd_doc, 4;",
        "    ld.global.s32 %r_prev_doc, [%rd_ptr];",
        "    setp.ne.s32 %p_doc_chg, %r_doc, %r_prev_doc;",
        "    mov.pred %p_rst, %p_doc_chg;",
        "AFTER_DOC:",
        "    @!%p_has_seg bra AFTER_SEG;",
        "    ld.global.s32 %r_seg, [%rd_seg];",
        "    setp.ne.s32 %p_seg_nz, %r_seg, 0;",
        "    or.pred %p_rst, %p_rst, %p_seg_nz;",
        "AFTER_SEG:",
        "",
        "    mov.f32 %f_hprev, 0f00000000;",
        "    @%p_rst bra AFTER_HPREV;",
        "    @!%p_in_d bra AFTER_HPREV;",
        "    setp.eq.s32 %p_t0, %r_t, 0;",
        "    @%p_t0 bra LOAD_HPREV_INIT;",
        "    sub.u64 %rd_ptr, %rd_h, %rd_h_step;",
        *emit_ld_elem(hdt, "%f_hprev", "%rd_ptr", "%h0"),
        "    bra AFTER_HPREV;",
        "LOAD_HPREV_INIT:",
        "    @!%p_has_init bra AFTER_HPREV;",
        "    ld.global.f32 %f_hprev, [%rd_init_bd];",
        "AFTER_HPREV:",
        "",
        "    mov.f32 %f_dp, 0f00000000;",
        "    @!%p_in_d bra AFTER_COMPUTE;",
        *emit_ld_elem(dhdt, "%f_dh", "%rd_dh", "%h0"),
        *emit_ld_elem(xdt, "%f_x", "%rd_x", "%h0"),
        *emit_ld_elem(pdt, "%f_p", "%rd_p", "%h0"),
        "    add.f32 %f_gbar, %f_dh, %f_carry;",
        "    mul.f32 %f_dx, %f_p, %f_gbar;",
        *emit_st_elem(dxdt, "%f_dx", "%rd_dx", "%h0"),
        "    sub.f32 %f_xmh, %f_x, %f_hprev;",
        "    mul.f32 %f_dp, %f_gbar, %f_xmh;",
        "    sub.f32 %f_omp, 0f3F800000, %f_p;",
        "    mul.f32 %f_next_c, %f_omp, %f_gbar;",
        "    selp.f32 %f_carry, 0f00000000, %f_next_c, %p_rst;",
        "AFTER_COMPUTE:",
        *dp_store_active,
        "",
        "WRITE_ZERO_BWD:",
        "    mov.f32 %f_carry, 0f00000000;",
        "    mov.f32 %f_zero, 0f00000000;",
        "    @!%p_in_d bra ZERO_DP;",
        *emit_st_elem(dxdt, "%f_zero", "%rd_dx", "%h0"),
        "ZERO_DP:",
        *dp_store_zero,
        "STEP_NEXT:",
        "    sub.u64 %rd_x, %rd_x, %rd_x_step;",
        "    sub.u64 %rd_p, %rd_p, %rd_p_step;",
        "    sub.u64 %rd_h, %rd_h, %rd_h_step;",
        "    sub.u64 %rd_dh, %rd_dh, %rd_dh_step;",
        "    sub.u64 %rd_dx, %rd_dx, %rd_dx_step;",
        "    sub.u64 %rd_dp, %rd_dp, %rd_dp_step;",
        "    sub.u64 %rd_seg, %rd_seg, 4;",
        "    sub.u64 %rd_doc, %rd_doc, 4;",
        "    sub.s32 %r_t, %r_t, 1;",
        "    bra LOOP_BWD;",
        "",
        "DONE_LOOP:",
        "    @!%p_in_d bra DONE;",
        "    ld.param.u64 %rd_dinit, [p_d_init];",
        "    setp.ne.u64 %p_tmp, %rd_dinit, 0;",
        "    @!%p_tmp bra DONE;",
        "    shl.b64 %rd_off, %rd_bd, 2;",
        "    add.u64 %rd_ptr, %rd_dinit, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_carry;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return "\n".join(lines)


def gated_ema_dp_reduce_ptx(target: str, *, out_dtype: str = "float32") -> str:
    """Emit pure-PTX 8.8/9.5 deterministic CTA-tree reduction ``float32[N_rows, K] -> out_dtype[N_rows]``.

    Grid: ``(N_rows, 1, 1)``, Block: ``(256, 1, 1)``.
    Reduces each row in fixed lane/warp order (zero float atomics, 0-bit deterministic, 0 B spills).
    """
    tgt = _validate_target(target)
    ptx_ver = _ptx_version(tgt)
    odt = _validate_f32_or_bf16(out_dtype, "out_dtype", "gated_ema_dp_reduce_ptx")
    o_sh = _elem_shift(odt)
    kname = f"sleek_ema_gated_dp_reduce_{odt}"

    lines = [
        f".version {ptx_ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_in,",
        "    .param .u64 p_out,",
        "    .param .u32 p_K",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 smem_red[8];",
        "    .reg .pred %p_done, %p_l0, %p_t0;",
        "    .reg .u32 %r_row, %r_tid, %r_K, %r_k, %lane, %warp;",
        "    .reg .u64 %rd_in, %rd_out, %rd_base, %rd_off, %rd_ptr, %tmp_rd0, %p_off;",
        "    .reg .f32 %f_acc, %f_v, %sh;",
        *(["    .reg .b16 %h0;"] if odt == "bfloat16" else []),
        "",
        "    mov.u32 %r_row, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %r_K, [p_K];",
        "    ld.param.u64 %rd_in, [p_in];",
        "    mul.wide.u32 %rd_base, %r_row, %r_K;",
        "    shl.b64 %rd_base, %rd_base, 2;",
        "    add.u64 %rd_base, %rd_in, %rd_base;",
        "",
        "    mov.f32 %f_acc, 0f00000000;",
        "    mov.u32 %r_k, %r_tid;",
        "LOOP_K:",
        "    setp.ge.u32 %p_done, %r_k, %r_K;",
        "    @%p_done bra END_K;",
        "    mul.wide.u32 %rd_off, %r_k, 4;",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_v, [%rd_ptr];",
        "    add.f32 %f_acc, %f_acc, %f_v;",
        "    add.u32 %r_k, %r_k, 256;",
        "    bra LOOP_K;",
        "END_K:",
        *emit_cta_reduce_sum_256("%f_acc", "smem_red"),
        "    setp.eq.u32 %p_t0, %r_tid, 0;",
        "    @!%p_t0 bra DONE;",
        "    ld.param.u64 %rd_out, [p_out];",
        "    cvt.u64.u32 %rd_off, %r_row;",
        f"    shl.b64 %rd_off, %rd_off, {o_sh};",
        "    add.u64 %rd_ptr, %rd_out, %rd_off;",
        *emit_st_elem(odt, "%f_acc", "%rd_ptr", "%h0"),
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return "\n".join(lines)


def gated_ema_step_ptx(
    target: str,
    *,
    x_dtype: str = "float32",
    p_dtype: str | None = None,
    out_dtype: str | None = None,
    scalar_p: bool = False,
) -> str:
    """Emit pure-PTX 8.8/9.5 zero-spill O(1) decode step kernel updating FP32 ``state[B, D]`` in-place.

    Grid: ``(B * ceil(D / 128), 1, 1)``, Block: ``(128, 1, 1)``.
    """
    tgt = _validate_target(target)
    ptx_ver = _ptx_version(tgt)
    xdt = _validate_f32_or_bf16(x_dtype, "x_dtype", "gated_ema_step_ptx")
    pdt = _validate_f32_or_bf16(x_dtype if p_dtype is None else p_dtype, "p_dtype", "gated_ema_step_ptx")
    odt = _validate_f32_or_bf16(x_dtype if out_dtype is None else out_dtype, "out_dtype", "gated_ema_step_ptx")
    sp_tag = "sp" if scalar_p else "ch"
    kname = f"sleek_ema_gated_step_{xdt}_{pdt}_{odt}_{sp_tag}"

    x_sh = _elem_shift(xdt)
    p_sh = _elem_shift(pdt)
    o_sh = _elem_shift(odt)
    need_h16 = "bfloat16" in (xdt, pdt, odt)

    p_addr_lines = (
        [
            "    cvt.u64.u32 %rd_off, %r_b;",
            f"    shl.b64 %rd_off, %rd_off, {p_sh};",
            "    add.u64 %rd_ptr, %rd_p, %rd_off;",
        ]
        if scalar_p
        else [
            f"    shl.b64 %rd_off, %rd_bd, {p_sh};",
            "    add.u64 %rd_ptr, %rd_p, %rd_off;",
        ]
    )

    lines = [
        f".version {ptx_ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_state,",
        "    .param .u64 p_x,",
        "    .param .u64 p_p,",
        "    .param .u64 p_reset,",
        "    .param .u64 p_out,",
        "    .param .u32 p_D,",
        "    .param .u32 p_n_d_tiles",
        ")",
        ".maxntid 128, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_tmp, %p_rst;",
        "    .reg .u32 %r_cta, %r_ntiles, %r_b, %r_dtile, %r_tid, %r_d, %r_D;",
        "    .reg .s32 %r_rst;",
        "    .reg .u64 %rd_d64, %rd_bd, %rd_off, %rd_ptr, %rd_st, %rd_st_ptr, %rd_x, %rd_p, %rd_rst, %rd_out;",
        "    .reg .f32 %f_hprev, %f_x, %f_p, %f_omp, %f_t0, %f_hnew;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    mov.u32 %r_cta, %ctaid.x;",
        "    ld.param.u32 %r_ntiles, [p_n_d_tiles];",
        "    div.u32 %r_b, %r_cta, %r_ntiles;",
        "    rem.u32 %r_dtile, %r_cta, %r_ntiles;",
        "    shl.b32 %r_d, %r_dtile, 7;",
        "    mov.u32 %r_tid, %tid.x;",
        "    add.u32 %r_d, %r_d, %r_tid;",
        "    ld.param.u32 %r_D, [p_D];",
        "    setp.ge.u32 %p_oob, %r_d, %r_D;",
        "    @%p_oob bra DONE;",
        "",
        "    cvt.u64.u32 %rd_d64, %r_d;",
        "    mul.wide.u32 %rd_bd, %r_b, %r_D;",
        "    add.u64 %rd_bd, %rd_bd, %rd_d64;",
        "    ld.param.u64 %rd_st, [p_state];",
        "    shl.b64 %rd_off, %rd_bd, 2;",
        "    add.u64 %rd_st_ptr, %rd_st, %rd_off;",
        "",
        "    setp.ne.u32 %p_rst, 0, 0;",
        "    ld.param.u64 %rd_rst, [p_reset];",
        "    setp.ne.u64 %p_tmp, %rd_rst, 0;",
        "    @!%p_tmp bra AFTER_RST;",
        "    mul.wide.u32 %rd_off, %r_b, 4;",
        "    add.u64 %rd_ptr, %rd_rst, %rd_off;",
        "    ld.global.s32 %r_rst, [%rd_ptr];",
        "    setp.ne.s32 %p_rst, %r_rst, 0;",
        "AFTER_RST:",
        "    mov.f32 %f_hprev, 0f00000000;",
        "    @%p_rst bra AFTER_ST_LD;",
        "    ld.global.f32 %f_hprev, [%rd_st_ptr];",
        "AFTER_ST_LD:",
        "    ld.param.u64 %rd_x, [p_x];",
        f"    shl.b64 %rd_off, %rd_bd, {x_sh};",
        "    add.u64 %rd_ptr, %rd_x, %rd_off;",
        *emit_ld_elem(xdt, "%f_x", "%rd_ptr", "%h0"),
        "    ld.param.u64 %rd_p, [p_p];",
        *p_addr_lines,
        *emit_ld_elem(pdt, "%f_p", "%rd_ptr", "%h0"),
        "    sub.f32 %f_omp, 0f3F800000, %f_p;",
        "    mul.f32 %f_t0, %f_omp, %f_hprev;",
        "    fma.rn.f32 %f_hnew, %f_p, %f_x, %f_t0;",
        "    st.global.f32 [%rd_st_ptr], %f_hnew;",
        "",
        "    ld.param.u64 %rd_out, [p_out];",
        "    setp.ne.u64 %p_tmp, %rd_out, 0;",
        "    @!%p_tmp bra DONE;",
        f"    shl.b64 %rd_off, %rd_bd, {o_sh};",
        "    add.u64 %rd_ptr, %rd_out, %rd_off;",
        *emit_st_elem(odt, "%f_hnew", "%rd_ptr", "%h0"),
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Cached NativeKernel Loaders
# ---------------------------------------------------------------------------


def _get_scan_fwd_kernel(target: str, x_dtype: str, p_dtype: str, out_dtype: str, scalar_p: bool) -> NativeKernel:
    sp_tag = "sp" if scalar_p else "ch"
    kname = f"sleek_ema_gated_scan_{x_dtype}_{p_dtype}_{out_dtype}_{sp_tag}"

    def _compile() -> bytes:
        ptx = gated_ema_scan_ptx(
            target, x_dtype=x_dtype, p_dtype=p_dtype, out_dtype=out_dtype, scalar_p=scalar_p
        )
        cubin, _ = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel(
        "algorithms_ema", ("fwd", target, x_dtype, p_dtype, out_dtype, bool(scalar_p)), kname, _compile
    )


def _get_scan_bwd_kernel(
    target: str,
    x_dtype: str,
    p_dtype: str,
    h_dtype: str,
    dh_dtype: str,
    dx_dtype: str,
    dp_dtype: str,
    scalar_p: bool,
) -> NativeKernel:
    sp_tag = "sp" if scalar_p else "ch"
    kname = f"sleek_ema_gated_bwd_{x_dtype}_{p_dtype}_{h_dtype}_{dh_dtype}_{dx_dtype}_{dp_dtype}_{sp_tag}"

    def _compile() -> bytes:
        ptx = gated_ema_scan_bwd_ptx(
            target,
            x_dtype=x_dtype,
            p_dtype=p_dtype,
            h_dtype=h_dtype,
            dh_dtype=dh_dtype,
            dx_dtype=dx_dtype,
            dp_dtype=dp_dtype,
            scalar_p=scalar_p,
        )
        cubin, _ = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel(
        "algorithms_ema",
        ("bwd", target, x_dtype, p_dtype, h_dtype, dh_dtype, dx_dtype, dp_dtype, bool(scalar_p)),
        kname,
        _compile,
    )


def _get_dp_reduce_kernel(target: str, out_dtype: str) -> NativeKernel:
    kname = f"sleek_ema_gated_dp_reduce_{out_dtype}"

    def _compile() -> bytes:
        ptx = gated_ema_dp_reduce_ptx(target, out_dtype=out_dtype)
        cubin, _ = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("algorithms_ema", ("dp_reduce", target, out_dtype), kname, _compile)


def _get_step_kernel(target: str, x_dtype: str, p_dtype: str, out_dtype: str, scalar_p: bool) -> NativeKernel:
    sp_tag = "sp" if scalar_p else "ch"
    kname = f"sleek_ema_gated_step_{x_dtype}_{p_dtype}_{out_dtype}_{sp_tag}"

    def _compile() -> bytes:
        ptx = gated_ema_step_ptx(
            target, x_dtype=x_dtype, p_dtype=p_dtype, out_dtype=out_dtype, scalar_p=scalar_p
        )
        cubin, _ = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel(
        "algorithms_ema", ("step", target, x_dtype, p_dtype, out_dtype, bool(scalar_p)), kname, _compile
    )


# ---------------------------------------------------------------------------
# 3. Pre-Allocated Backward Workspace (Zero-Alloc CUDAGraph Support)
# ---------------------------------------------------------------------------


class EMABwdWorkspace:
    """Pre-allocated FP32 block-partial workspace for zero-allocation scalar-gate ``gated_ema_scan_bwd``.

    Holds ``dp_scratch: float32[B, T, ceil(D / 128)]`` so scalar-gate backward executes with
    0 dynamic allocations, 0 host syncs, and 0 float atomics during ``CUDAGraph`` capture and replay.
    """

    def __init__(
        self,
        *,
        batch_size: int,
        seq_len: int,
        hidden_dim: int,
        dp_scratch: Any,
    ) -> None:
        B = _require_pos_int(batch_size, "batch_size", "EMABwdWorkspace")
        T = _require_pos_int(seq_len, "seq_len", "EMABwdWorkspace")
        D = _require_pos_int(hidden_dim, "hidden_dim", "EMABwdWorkspace")
        self.batch_size = B
        self.seq_len = T
        self.hidden_dim = D
        self.n_d_tiles = (D + _CTA_D - 1) // _CTA_D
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
    ) -> "EMABwdWorkspace":
        """Allocate a fresh ``EMABwdWorkspace`` matching ``ref``'s framework (or ``sleek.Tensor``)."""
        _check_not_capturing("EMABwdWorkspace.allocate", "dp_scratch buffer")
        B = _require_pos_int(batch_size, "batch_size", "EMABwdWorkspace.allocate")
        T = _require_pos_int(seq_len, "seq_len", "EMABwdWorkspace.allocate")
        D = _require_pos_int(hidden_dim, "hidden_dim", "EMABwdWorkspace.allocate")
        n_d_tiles = (D + _CTA_D - 1) // _CTA_D
        shape = (B, T, n_d_tiles)
        if ref is None:
            from .._dtype import float32 as _f32
            from .._tensor import empty as _empty

            buf = _empty(shape, dtype=_f32, device="cuda")
        else:
            if not getattr(ref, "is_cuda", False):
                raise TypeError("EMABwdWorkspace.allocate: ref tensor must live on CUDA")
            dev_idx = _check_same_cuda_device([("ref", ref)], "EMABwdWorkspace.allocate")
            _check_primary_cuda_device(dev_idx, "EMABwdWorkspace.allocate")
            buf = alloc_like(ref, shape, dtype="float32")
        return cls(batch_size=B, seq_len=T, hidden_dim=D, dp_scratch=buf)

    def validate(self, batch_size: int, seq_len: int, hidden_dim: int) -> None:
        """Validate ``dp_scratch`` shape, dtype, CUDA residency, writability, and alignment."""
        B = _require_pos_int(batch_size, "batch_size", "EMABwdWorkspace.validate")
        T = _require_pos_int(seq_len, "seq_len", "EMABwdWorkspace.validate")
        D = _require_pos_int(hidden_dim, "hidden_dim", "EMABwdWorkspace.validate")
        want_tiles = (D + _CTA_D - 1) // _CTA_D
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
        return (
            f"EMABwdWorkspace(B={self.batch_size}, T={self.seq_len}, D={self.hidden_dim}, "
            f"n_d_tiles={self.n_d_tiles}, vram={kib:.1f} KiB)"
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
):
    """Run pure-PTX segmented causal 1st-order gated EMA scan: ``h[t] = (1 - p[t]) * h[t-1] + p[t] * x[t]``.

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

    dev_idx = _check_same_cuda_device(inputs, fn)
    _check_primary_cuda_device(dev_idx, fn)

    stream_ref = _pick_stream_ref(inputs)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    eff_target = str(resolve_target(target))

    n_d_tiles = (D + _CTA_D - 1) // _CTA_D
    grid_x = B * n_d_tiles
    _validate_grid_x(grid_x, "forward", fn)

    want_final = bool(return_final_state) or (final_state_out is not None)

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if out is None:
            _check_not_capturing(fn, "output tensor")
            out = alloc_like(stream_ref, (B, T, D), dtype=x_dt)
            out_dt = x_dt
        else:
            out_dt = _check_cuda_tensor("out", out, _FP32_OR_BF16, fn)
            _check_writable("out", out, fn)
            if tuple(int(v) for v in out.shape) != (B, T, D):
                raise ValueError(f"{fn}: out must have shape {(B, T, D)}, got {tuple(out.shape)}")
            _check_same_cuda_device([("x", x), ("out", out)], fn)
            for in_name, in_buf in inputs:
                if _ranges_overlap(in_buf, out):
                    raise ValueError(f"{fn}: out must not overlap {in_name}")

        if want_final:
            if final_state_out is None:
                _check_not_capturing(fn, "final_state tensor")
                final_state_out = alloc_like(stream_ref, (B, D), dtype="float32")
            else:
                _check_cuda_tensor("final_state_out", final_state_out, ("float32",), fn)
                _check_writable("final_state_out", final_state_out, fn)
                if tuple(int(v) for v in final_state_out.shape) != (B, D):
                    raise ValueError(
                        f"{fn}: final_state_out must have shape {(B, D)}, got {tuple(final_state_out.shape)}"
                    )
                _check_same_cuda_device([("x", x), ("final_state_out", final_state_out)], fn)
                if _ranges_overlap(out, final_state_out):
                    raise ValueError(f"{fn}: final_state_out must not overlap out")
                for in_name, in_buf in inputs:
                    if _ranges_overlap(in_buf, final_state_out):
                        raise ValueError(f"{fn}: final_state_out must not overlap {in_name}")

        nk = _get_scan_fwd_kernel(eff_target, x_dt, p_dt, out_dt, scalar_p)
        nk.launch(
            grid=(grid_x, 1, 1),
            block=(_CTA_D, 1, 1),
            args=[
                x,
                p,
                out,
                ("u64", 0) if seg_starts is None else seg_starts,
                ("u64", 0) if doc_id is None else doc_id,
                ("u64", 0) if count is None else count,
                ("u64", 0) if initial_state is None else initial_state,
                ("u64", 0) if final_state_out is None else final_state_out,
                ("u32", T),
                ("u32", D),
                ("u32", n_d_tiles),
            ],
            stream=eff_stream,
        )
        _bump_version(out)
        _record_foreign_stream(out, foreign_ext)
        if final_state_out is not None:
            _bump_version(final_state_out)
            _record_foreign_stream(final_state_out, foreign_ext)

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
) -> tuple[Any, Any, Any]:
    """Run exact deterministic pure-PTX reverse-scan backward for ``gated_ema_scan``.

    Returns ``(dx, dp, d_initial_state)`` where ``d_initial_state`` is ``float32[B, D]`` if
    ``initial_state`` or ``d_initial_state`` is provided, else ``None``.
    Zero floating-point ``atomicAdd``; 0-allocation inside ``CUDAGraph`` when ``dx``, ``dp``,
    ``d_initial_state`` (if needed), and ``workspace`` (when ``p`` is scalar ``[B, T]`` or
    ``[B, T, 1]``) are pre-allocated.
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

    dev_idx = _check_same_cuda_device(inputs, fn)
    _check_primary_cuda_device(dev_idx, fn)

    stream_ref = _pick_stream_ref(inputs)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    eff_target = str(resolve_target(target))

    n_d_tiles = (D + _CTA_D - 1) // _CTA_D
    grid_bwd = B * n_d_tiles
    grid_red = B * T
    _validate_grid_x(grid_bwd, "backward", fn)
    if scalar_p:
        _validate_grid_x(grid_red, "dp_reduce", fn)

    want_d_init = (initial_state is not None) or (d_initial_state is not None)

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if dx is None:
            _check_not_capturing(fn, "dx tensor")
            dx = alloc_like(stream_ref, (B, T, D), dtype=x_dt)
            dx_dt = x_dt
        else:
            dx_dt = _check_cuda_tensor("dx", dx, _FP32_OR_BF16, fn)
            _check_writable("dx", dx, fn)
            if tuple(int(v) for v in dx.shape) != (B, T, D):
                raise ValueError(f"{fn}: dx must have shape {(B, T, D)}, got {tuple(dx.shape)}")
            _check_same_cuda_device([("x", x), ("dx", dx)], fn)

        if dp is None:
            _check_not_capturing(fn, "dp tensor")
            dp = alloc_like(stream_ref, p_shape, dtype=p_dt)
            dp_dt = p_dt
        else:
            dp_dt = _check_cuda_tensor("dp", dp, _FP32_OR_BF16, fn)
            _check_writable("dp", dp, fn)
            if tuple(int(v) for v in dp.shape) != p_shape:
                raise ValueError(f"{fn}: dp must have shape {p_shape}, got {tuple(dp.shape)}")
            _check_same_cuda_device([("x", x), ("dp", dp)], fn)

        if want_d_init:
            if d_initial_state is None:
                _check_not_capturing(fn, "d_initial_state tensor")
                d_initial_state = alloc_like(stream_ref, (B, D), dtype="float32")
            else:
                _check_cuda_tensor("d_initial_state", d_initial_state, ("float32",), fn)
                _check_writable("d_initial_state", d_initial_state, fn)
                if tuple(int(v) for v in d_initial_state.shape) != (B, D):
                    raise ValueError(
                        f"{fn}: d_initial_state must have shape {(B, D)}, got {tuple(d_initial_state.shape)}"
                    )
                _check_same_cuda_device([("x", x), ("d_initial_state", d_initial_state)], fn)

        dp_scratch: Any = None
        if workspace is not None:
            if not isinstance(workspace, EMABwdWorkspace):
                raise TypeError(f"{fn}: workspace must be an EMABwdWorkspace, got {type(workspace).__name__}")
            workspace.validate(B, T, D)
            _check_same_cuda_device([("x", x), ("workspace.dp_scratch", workspace.dp_scratch)], fn)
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
        nk_bwd = _get_scan_bwd_kernel(eff_target, x_dt, p_dt, h_dt, dh_dt, dx_dt, dp_dt, scalar_p)
        nk_bwd.launch(
            grid=(grid_bwd, 1, 1),
            block=(_CTA_D, 1, 1),
            args=[
                x,
                p,
                h,
                dh,
                dx,
                dp_stage1,
                ("u64", 0) if seg_starts is None else seg_starts,
                ("u64", 0) if doc_id is None else doc_id,
                ("u64", 0) if count is None else count,
                ("u64", 0) if initial_state is None else initial_state,
                ("u64", 0) if d_initial_state is None else d_initial_state,
                ("u32", T),
                ("u32", D),
                ("u32", n_d_tiles),
            ],
            stream=eff_stream,
        )

        if scalar_p:
            nk_red = _get_dp_reduce_kernel(eff_target, dp_dt)
            nk_red.launch(
                grid=(grid_red, 1, 1),
                block=(256, 1, 1),
                args=[dp_scratch, dp, ("u32", n_d_tiles)],
                stream=eff_stream,
            )

        for _, o_buf in outputs:
            _bump_version(o_buf)
            _record_foreign_stream(o_buf, foreign_ext)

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
    """Run O(1) pure-PTX recurrent decode step updating FP32 ``state[B, D]`` in-place.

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

    out_arg: Any = ("u64", 0)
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
            out_arg = ("u64", 0)
        elif _ranges_overlap(out, state):
            raise ValueError(f"{fn}: out must not partially overlap state")
        else:
            out_arg = out

    dev_idx = _check_same_cuda_device(all_bufs, fn)
    _check_primary_cuda_device(dev_idx, fn)

    stream_ref = _pick_stream_ref(all_bufs)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    eff_target = str(resolve_target(target))

    n_d_tiles = (D + _CTA_D - 1) // _CTA_D
    grid_x = B * n_d_tiles
    _validate_grid_x(grid_x, "step", fn)

    nk = _get_step_kernel(eff_target, x_dt, p_dt, out_dt, scalar_p)
    nk.launch(
        grid=(grid_x, 1, 1),
        block=(_CTA_D, 1, 1),
        args=[
            state,
            x_t,
            p_t,
            ("u64", 0) if reset_flag is None else reset_flag,
            out_arg,
            ("u32", D),
            ("u32", n_d_tiles),
        ],
        stream=eff_stream,
    )
    _bump_version(state)
    if out is not None and not _is_exact_same_buffer(out, state):
        _bump_version(out)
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
