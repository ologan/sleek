# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Generic Blackwell quantization, BF16 stochastic rounding, 16-entry codebook, and counter-PRNG primitives.

Layer-2 building blocks (100% PyTorch-free, zero external dependencies beyond NumPy) shared by
masterless BF16-SR optimizers and custom low-bit PTX kernels:
  - ``NF4_CODEBOOK``: standard 16-level 4-bit NormalFloat codebook on ``[-1, 1]``.
  - ``supports_hw_bf16_sr(target)``: empirical ``ptxas 13.5`` capability guard for native hardware
    ``cvt.rs.bf16x2.f32`` (arch-specific datacenter Blackwell ``sm_100a`` and ``sm_103a`` only).
  - ``lowbias32_np`` / ``emit_ptx_lowbias32``: deterministic bijective 32-bit counter PRNG (CPU/GPU bit-exact).
  - ``sr_f32_to_bf16_u16_np`` / ``emit_ptx_bf16_round``: IEEE-safe unbiased FP32->BF16 stochastic rounding
    (hardware ``cvt.rs.bf16x2.f32`` on ``sm_100a``/``sm_103a``, exact software bit-add SR on
    ``sm_120a``/``sm_121a``/``sm_100f``/``sm_103f``).
  - ``emit_ptx_decode16`` & ``emit_ptx_bracket16``: register-only 4-level ``selp`` 16-entry codebook
    lookup and branchless binary search with ``0 B`` local-memory stack spills.
  - ``emit_ptx_load_elem`` & ``emit_ptx_store_param``: predicated FP32/BF16/FP16 global load/store emitters.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .. import _capture
from .._dtype import bf16_u16_to_f32, by_name as _dtype_by_name, f32_to_bf16_u16
from .._tensor_checks import (
    _allocation_stream,
    _bump_version,
    _check_not_capturing,
    _check_primary_cuda_device,
    _check_same_cuda_device,
    _check_writable,
    _pick_stream_ref,
    _ranges_overlap,
    _record_foreign_stream,
)
from ..ptx import (
    alloc_like,
    dtype_name,
    emit_pdl_launch,
    emit_pdl_wait,
    emit_warp_reduce_sum,
    f32_hex,
    ld_global_v2_op,
    ld_global_v4_op,
    pdl_tag,
    resolve_stream,
    resolve_target,
)
from ._cute_ops import QuantAotLauncher, get_quant_runner, resolve_stream_handle, tensor_ptr_u64

# Standard symmetric/zero-inclusive 16-level 4-bit NormalFloat (NF4) codebook on [-1, 1].
NF4_CODEBOOK: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

# OCP / NVIDIA Blackwell E2M1 (NVFP4 / float4_e2m1fn) 16-entry codebook (bit 3 = sign, bits 2:0 = magnitude).
E2M1_CODEBOOK: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
NVFP4_CODEBOOK: tuple[float, ...] = E2M1_CODEBOOK

_NF4_MIDPOINTS = np.array(
    [(NF4_CODEBOOK[i] + NF4_CODEBOOK[i + 1]) * 0.5 for i in range(15)],
    dtype=np.float32,
)
_E2M1_MAG_MIDPOINTS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)
_W4_GROUP_SHIFT = {32: 5, 64: 6, 128: 7}
_BF16_MAX = np.float32(3.38953139e38)  # 0x7F7F0000: largest finite BF16 value
_MAX_GRID_X = 0x7FFFFFFF
_MAX_GRID_Y = 65535
_MAX_U32 = 0xFFFFFFFF


def _check_ptr_align(name: str, t: Any, align: int, fn: str) -> None:
    if align > 1 and (int(t.data_ptr()) & (align - 1)) != 0:
        raise ValueError(f"{fn}: {name} data_ptr must be {align}-byte aligned")


def supports_hw_bf16_sr(target: str) -> bool:
    """Return True iff ``target`` assembles native PTX ``cvt.rs.bf16x2.f32`` hardware stochastic rounding.

    Under ``ptxas 13.5``, ``cvt.rs.bf16x2.f32`` assembles ONLY on arch-specific datacenter Blackwell
    targets ``sm_100a``, ``sm_103a``, and ``sm_107a``. Portable family targets (``sm_100f``, ``sm_103f``,
    ``sm_107f``) and workstation Blackwell targets (``sm_120a``, ``sm_121a``) emit exact IEEE-safe
    software bit-add stochastic rounding instead.
    """
    return str(target).strip().lower() in ("sm_100a", "sm_103a", "sm_107a")


def lowbias32_np(
    seed: int,
    step: int,
    param_id: int,
    idx: np.ndarray | int,
    salt: int = 0,
) -> np.ndarray:
    """Deterministic bijective 32-bit counter PRNG in NumPy matching ``emit_ptx_lowbias32`` bit-for-bit."""
    with np.errstate(over="ignore"):
        s0 = np.uint32(int(seed) & 0xFFFFFFFF)
        s1 = np.uint32((int(step) * 0x9E3779B1) & 0xFFFFFFFF)
        s2 = np.uint32((int(param_id) * 0x85EBCA77) & 0xFFFFFFFF)
        s3 = np.uint32(int(salt) & 0xFFFFFFFF)
        idx_u = np.asarray(idx, dtype=np.uint32) * np.uint32(0xC2B2AE3D)
        h = np.asarray(s0 ^ s1 ^ s2 ^ s3 ^ idx_u, dtype=np.uint32)
        h = h ^ (h >> np.uint32(16))
        h = np.uint32(h) * np.uint32(0x7FEB352D)
        h = h ^ (h >> np.uint32(15))
        h = np.uint32(h) * np.uint32(0x846CA68B)
        h = h ^ (h >> np.uint32(16))
    return h


def sr_f32_to_bf16_u16_np(val: np.ndarray, rand_u32: np.ndarray) -> np.ndarray:
    """Exact IEEE-safe unbiased FP32->BF16 stochastic rounding matching the GPU software bit-add path bit-for-bit.

    Uses the low 16 bits of ``rand_u32`` for unbiased rounding of finite positive and negative floats,
    while preserving NaN and +/-Inf via round-to-nearest-even fallback.
    """
    xf = np.ascontiguousarray(val, dtype=np.float32)
    bits = xf.view(np.uint32)
    is_fin = (bits & np.uint32(0x7F800000)) < np.uint32(0x7F800000)
    r = np.asarray(rand_u32, dtype=np.uint32) & np.uint32(0xFFFF)
    with np.errstate(over="ignore"):
        sr_u16 = ((bits + r) >> np.uint32(16)).astype(np.uint16)
    rn_u16 = f32_to_bf16_u16(xf)
    return np.where(is_fin, sr_u16, rn_u16).astype(np.uint16)


def emit_ptx_lowbias32(
    lines: list[str],
    out_reg: str,
    seed_reg: str,
    step_reg: str,
    pid_reg: str,
    idx_reg: str,
    salt_hex: str = "0x00000000",
) -> None:
    """Emit 15-instruction exact ``lowbias32`` counter hash (7-inst key mix + 8-inst finalizer; clobbers ``%tmp_u0..%tmp_u2``)."""
    lines.extend(
        [
            f"    mul.lo.u32 %tmp_u0, {step_reg}, 0x9E3779B1;",
            f"    mul.lo.u32 %tmp_u1, {pid_reg}, 0x85EBCA77;",
            f"    mul.lo.u32 %tmp_u2, {idx_reg}, 0xC2B2AE3D;",
            f"    xor.b32 {out_reg}, {seed_reg}, %tmp_u0;",
            f"    xor.b32 {out_reg}, {out_reg}, %tmp_u1;",
            f"    xor.b32 {out_reg}, {out_reg}, %tmp_u2;",
            f"    xor.b32 {out_reg}, {out_reg}, {salt_hex};",
            f"    shr.u32 %tmp_u0, {out_reg}, 16;",
            f"    xor.b32 {out_reg}, {out_reg}, %tmp_u0;",
            f"    mul.lo.u32 {out_reg}, {out_reg}, 0x7FEB352D;",
            f"    shr.u32 %tmp_u0, {out_reg}, 15;",
            f"    xor.b32 {out_reg}, {out_reg}, %tmp_u0;",
            f"    mul.lo.u32 {out_reg}, {out_reg}, 0x846CA68B;",
            f"    shr.u32 %tmp_u0, {out_reg}, 16;",
            f"    xor.b32 {out_reg}, {out_reg}, %tmp_u0;",
        ]
    )


def emit_ptx_decode16(
    lines: list[str],
    cb: Sequence[float],
    idx_reg: str,
    out_reg: str,
    prefix: str = "cb",
) -> None:
    """Emit register-only 4-level ``selp`` 16-entry float32 codebook lookup (zero local memory, 0 B stack spills).

    Requires declared registers ``%tmp_u0`` (``.u32``), ``%p_cb`` (``.pred``),
    ``%{prefix}_l0_<8>``, ``%{prefix}_l1_<4>``, and ``%{prefix}_l2_<2>`` (``.f32``).
    """
    if len(cb) != 16:
        raise ValueError(f"emit_ptx_decode16 requires a 16-entry codebook, got {len(cb)}")
    lines.append(f"    and.b32 %tmp_u0, {idx_reg}, 1;")
    lines.append("    setp.ne.u32 %p_cb, %tmp_u0, 0;")
    for i in range(8):
        lo = f32_hex(cb[2 * i])
        hi = f32_hex(cb[2 * i + 1])
        lines.append(f"    selp.f32 %{prefix}_l0_{i}, {hi}, {lo}, %p_cb;")
    lines.append(f"    and.b32 %tmp_u0, {idx_reg}, 2;")
    lines.append("    setp.ne.u32 %p_cb, %tmp_u0, 0;")
    for i in range(4):
        lines.append(f"    selp.f32 %{prefix}_l1_{i}, %{prefix}_l0_{2 * i + 1}, %{prefix}_l0_{2 * i}, %p_cb;")
    lines.append(f"    and.b32 %tmp_u0, {idx_reg}, 4;")
    lines.append("    setp.ne.u32 %p_cb, %tmp_u0, 0;")
    for i in range(2):
        lines.append(f"    selp.f32 %{prefix}_l2_{i}, %{prefix}_l1_{2 * i + 1}, %{prefix}_l1_{2 * i}, %p_cb;")
    lines.append(f"    and.b32 %tmp_u0, {idx_reg}, 8;")
    lines.append("    setp.ne.u32 %p_cb, %tmp_u0, 0;")
    lines.append(f"    selp.f32 {out_reg}, %{prefix}_l2_1, %{prefix}_l2_0, %p_cb;")


def emit_ptx_bracket16(
    lines: list[str],
    cb: Sequence[float],
    u_reg: str,
    idx_out: str,
    qlo_out: str,
    qhi_out: str,
    prefix: str = "cb",
) -> None:
    """Emit branchless 4-step ``selp`` binary search on any sorted 16-entry codebook (0 B stack spills).

    Finds ``idx_out in [0..14]`` such that ``cb[idx_out] <= clamp(u_reg, cb[0], cb[15]) <= cb[idx_out + 1]``
    and decodes both bracketing levels into ``qlo_out`` and ``qhi_out``.
    """
    if len(cb) != 16:
        raise ValueError(f"emit_ptx_bracket16 requires a 16-entry codebook, got {len(cb)}")
    c = [f32_hex(v) for v in cb]
    lines.append(f"    max.f32 %tmp_f0, {u_reg}, {c[0]};")
    lines.append(f"    min.f32 %tmp_f0, %tmp_f0, {c[15]};")
    lines.append(f"    setp.ge.f32 %p_b3, %tmp_f0, {c[8]};")
    lines.append(f"    selp.u32 {idx_out}, 8, 0, %p_b3;")
    lines.append(f"    selp.f32 %tmp_f1, {c[12]}, {c[4]}, %p_b3;")
    lines.append("    setp.ge.f32 %p_b2, %tmp_f0, %tmp_f1;")
    lines.append(f"    add.u32 %tmp_u0, {idx_out}, 4;")
    lines.append(f"    selp.u32 {idx_out}, %tmp_u0, {idx_out}, %p_b2;")
    lines.append(f"    selp.f32 %tmp_f1, {c[6]}, {c[2]}, %p_b2;")
    lines.append(f"    selp.f32 %tmp_f2, {c[14]}, {c[10]}, %p_b2;")
    lines.append("    selp.f32 %tmp_f1, %tmp_f2, %tmp_f1, %p_b3;")
    lines.append("    setp.ge.f32 %p_b1, %tmp_f0, %tmp_f1;")
    lines.append(f"    add.u32 %tmp_u0, {idx_out}, 2;")
    lines.append(f"    selp.u32 {idx_out}, %tmp_u0, {idx_out}, %p_b1;")
    lines.append(f"    selp.f32 %{prefix}_l0_0, {c[3]}, {c[1]}, %p_b1;")
    lines.append(f"    selp.f32 %{prefix}_l0_1, {c[7]}, {c[5]}, %p_b1;")
    lines.append(f"    selp.f32 %{prefix}_l0_2, {c[11]}, {c[9]}, %p_b1;")
    lines.append(f"    selp.f32 %{prefix}_l0_3, {c[15]}, {c[13]}, %p_b1;")
    lines.append(f"    selp.f32 %{prefix}_l1_0, %{prefix}_l0_1, %{prefix}_l0_0, %p_b2;")
    lines.append(f"    selp.f32 %{prefix}_l1_1, %{prefix}_l0_3, %{prefix}_l0_2, %p_b2;")
    lines.append(f"    selp.f32 %tmp_f1, %{prefix}_l1_1, %{prefix}_l1_0, %p_b3;")
    lines.append("    setp.ge.f32 %p_b0, %tmp_f0, %tmp_f1;")
    lines.append(f"    add.u32 %tmp_u0, {idx_out}, 1;")
    lines.append(f"    selp.u32 {idx_out}, %tmp_u0, {idx_out}, %p_b0;")
    lines.append(f"    min.u32 {idx_out}, {idx_out}, 14;")
    emit_ptx_decode16(lines, cb, idx_out, qlo_out, prefix)
    lines.append(f"    add.u32 %tmp_u1, {idx_out}, 1;")
    emit_ptx_decode16(lines, cb, "%tmp_u1", qhi_out, prefix)


def emit_ptx_bf16_round(
    lines: list[str],
    val_reg: str,
    rand_u32_reg: str,
    out_u16_reg: str,
    *,
    stochastic: bool = True,
    use_hw_cvt_rs: bool = False,
) -> None:
    """Convert ``val_reg`` (f32) to BF16 ``out_u16_reg`` (u16) via RTN or exact stochastic rounding.

    When ``stochastic=True``:
      - ``use_hw_cvt_rs=True`` emits native hardware ``cvt.rs.bf16x2.f32`` (valid on ``sm_100a``/``sm_103a``).
      - ``use_hw_cvt_rs=False`` emits exact IEEE-safe software bit-add stochastic rounding (portable across
        ``sm_120a``, ``sm_121a``, ``sm_100f``, ``sm_103f``, and ``sm_100a``/``sm_103a``).
    """
    if not stochastic:
        lines.append(f"    cvt.rn.bf16.f32 {out_u16_reg}, {val_reg};")
        return
    if use_hw_cvt_rs:
        lines.append(f"    mov.b32 %rs_r, {rand_u32_reg};")
        lines.append(f"    cvt.rs.bf16x2.f32 %rs_d, {val_reg}, {val_reg}, %rs_r;")
        lines.append("    mov.b32 %tmp_u0, %rs_d;")
        lines.append(f"    cvt.u16.u32 {out_u16_reg}, %tmp_u0;")
        return
    lines.extend(
        [
            f"    mov.b32 %tmp_u0, {val_reg};",
            "    and.b32 %tmp_u1, %tmp_u0, 0x7F800000;",
            "    setp.lt.u32 %p_fin, %tmp_u1, 0x7F800000;",
            f"    and.b32 %tmp_u1, {rand_u32_reg}, 0x0000FFFF;",
            "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
            "    shr.u32 %tmp_u0, %tmp_u0, 16;",
            "    cvt.u16.u32 %sr_u16, %tmp_u0;",
            f"    cvt.rn.bf16.f32 %rn_u16, {val_reg};",
            f"    selp.b16 {out_u16_reg}, %sr_u16, %rn_u16, %p_fin;",
        ]
    )


def emit_ptx_load_elem(
    lines: list[str],
    dtype: str,
    ptr_reg: str,
    idx_reg: str,
    out_f32: str,
    pred_reg: str,
) -> None:
    """Predicated global load of element ``idx_reg`` from ``ptr_reg`` into ``out_f32`` (0.0 if OOB)."""
    lines.append(f"    mov.f32 {out_f32}, 0f00000000;")
    if dtype == "float32":
        lines.append(f"    mul.wide.u32 %tmp_rd0, {idx_reg}, 4;")
        lines.append(f"    add.u64 %tmp_rd0, {ptr_reg}, %tmp_rd0;")
        lines.append(f"    @{pred_reg} ld.global.f32 {out_f32}, [%tmp_rd0];")
    elif dtype == "bfloat16":
        lines.append(f"    mul.wide.u32 %tmp_rd0, {idx_reg}, 2;")
        lines.append(f"    add.u64 %tmp_rd0, {ptr_reg}, %tmp_rd0;")
        lines.append("    mov.u16 %tmp_h0, 0;")
        lines.append(f"    @{pred_reg} ld.global.u16 %tmp_h0, [%tmp_rd0];")
        lines.append(f"    @{pred_reg} cvt.f32.bf16 {out_f32}, %tmp_h0;")
    elif dtype == "float16":
        lines.append(f"    mul.wide.u32 %tmp_rd0, {idx_reg}, 2;")
        lines.append(f"    add.u64 %tmp_rd0, {ptr_reg}, %tmp_rd0;")
        lines.append("    mov.u16 %tmp_h0, 0;")
        lines.append(f"    @{pred_reg} ld.global.u16 %tmp_h0, [%tmp_rd0];")
        lines.append(f"    @{pred_reg} cvt.f32.f16 {out_f32}, %tmp_h0;")
    else:
        raise TypeError(f"Unsupported dtype for PTX load/store: {dtype!r}")


def emit_ptx_store_param(
    lines: list[str],
    dtype: str,
    ptr_reg: str,
    idx_reg: str,
    val_f32: str,
    rand_u32_reg: str,
    pred_reg: str,
    *,
    stochastic_rounding: bool,
    use_hw_cvt_rs: bool,
) -> None:
    """Predicated global store of updated parameter into ``ptr_reg[idx_reg]`` (with optional BF16 SR)."""
    if dtype == "float32":
        lines.append(f"    mul.wide.u32 %tmp_rd0, {idx_reg}, 4;")
        lines.append(f"    add.u64 %tmp_rd0, {ptr_reg}, %tmp_rd0;")
        lines.append(f"    @{pred_reg} st.global.f32 [%tmp_rd0], {val_f32};")
    elif dtype == "bfloat16":
        emit_ptx_bf16_round(
            lines,
            val_f32,
            rand_u32_reg,
            "%tmp_h0",
            stochastic=stochastic_rounding,
            use_hw_cvt_rs=use_hw_cvt_rs,
        )
        lines.append(f"    mul.wide.u32 %tmp_rd0, {idx_reg}, 2;")
        lines.append(f"    add.u64 %tmp_rd0, {ptr_reg}, %tmp_rd0;")
        lines.append(f"    @{pred_reg} st.global.u16 [%tmp_rd0], %tmp_h0;")
    elif dtype == "float16":
        lines.append(f"    cvt.rn.f16.f32 %tmp_h0, {val_f32};")
        lines.append(f"    mul.wide.u32 %tmp_rd0, {idx_reg}, 2;")
        lines.append(f"    add.u64 %tmp_rd0, {ptr_reg}, %tmp_rd0;")
        lines.append(f"    @{pred_reg} st.global.u16 [%tmp_rd0], %tmp_h0;")
    else:
        raise TypeError(f"Unsupported dtype for PTX load/store: {dtype!r}")


def _normalize_w4_fmt(fmt: str) -> str:
    f = str(fmt).strip().lower()
    if f in ("nf4",):
        return "nf4"
    if f in ("nvfp4", "e2m1", "fp4"):
        return "nvfp4"
    raise ValueError(f"Unsupported W4A16 format {fmt!r} (expected 'nf4' or 'nvfp4')")


def _weight_to_f32_np(weight: Any) -> tuple[np.ndarray, bool, Any]:
    """Convert a 2-D NumPy array or Sleek CUDA/CPU Tensor to contiguous FP32 NumPy without importing torch."""
    if isinstance(weight, np.ndarray):
        if weight.ndim != 2:
            raise ValueError(f"pack_w4_groupwise expects a 2-D weight [N, K], got shape {weight.shape}")
        return np.ascontiguousarray(weight, dtype=np.float32), False, None
    if hasattr(weight, "shape") and hasattr(weight, "dtype") and hasattr(weight, "cpu"):
        if len(weight.shape) != 2:
            raise ValueError(f"pack_w4_groupwise expects a 2-D weight [N, K], got shape {tuple(weight.shape)}")
        if hasattr(weight, "is_contiguous") and not weight.is_contiguous():
            raise ValueError("pack_w4_groupwise: weight tensor must be contiguous")
        dt = dtype_name(weight)
        if dt == "bfloat16":
            u16 = weight.view(_dtype_by_name("uint16")).cpu().numpy()
            w_f32 = bf16_u16_to_f32(u16)
        elif dt in ("float32", "float16", "float64"):
            w_f32 = np.ascontiguousarray(weight.cpu().numpy(), dtype=np.float32)
        else:
            raise TypeError(f"pack_w4_groupwise: unsupported tensor dtype {dt!r}")
        return w_f32, True, weight
    raise TypeError(f"pack_w4_groupwise expects np.ndarray or sleek.Tensor, got {type(weight).__name__}")


def pack_w4_groupwise(
    weight: Any,
    *,
    group_size: int = 64,
    fmt: str = "nf4",
    scale_dtype: str | None = None,
) -> tuple[Any, Any]:
    """Groupwise 4-bit weight-only quantisation (NF4 or NVFP4/E2M1) with 2-nibbles-per-byte packing.

    Accepts a 2-D weight ``[N, K]`` (NumPy float32/float16/float64 or ``sleek.Tensor`` BF16/FP32 on CPU
    or CUDA) with ``group_size in (32, 64, 128)`` and ``K % group_size == 0``.
    Returns ``(packed_u8[N, K // 2], scales[N, K // group_size])`` matching the input container/device
    (NumPy arrays for NumPy input; ``sleek.Tensor`` preserving device & ``locality_domain`` for Tensor input).
    Even column ``2*j`` occupies the low nibble (bits 0..3); odd column ``2*j + 1`` occupies bits 4..7.
    """
    gs = int(group_size)
    if gs not in _W4_GROUP_SHIFT:
        raise ValueError(f"pack_w4_groupwise: group_size must be in (32, 64, 128), got {gs}")
    eff_fmt = _normalize_w4_fmt(fmt)
    w_f32, is_tensor, ref_t = _weight_to_f32_np(weight)
    n_rows, k_cols = w_f32.shape
    if k_cols <= 0 or (k_cols % gs) != 0:
        raise ValueError(f"pack_w4_groupwise: K={k_cols} must be a positive multiple of group_size={gs}")

    if scale_dtype is None:
        if is_tensor and dtype_name(ref_t) == "bfloat16":
            eff_sd = "bfloat16"
        else:
            eff_sd = "float32"
    else:
        eff_sd = dtype_name(scale_dtype)
        if eff_sd not in ("bfloat16", "float32"):
            raise ValueError(f"pack_w4_groupwise: scale_dtype must be 'bfloat16' or 'float32', got {scale_dtype!r}")

    n_groups = k_cols // gs
    w_grp = w_f32.reshape(n_rows, n_groups, gs)
    amax = np.max(np.abs(w_grp), axis=-1)
    if eff_fmt == "nf4":
        scales_f32 = amax.astype(np.float32)
    else:
        scales_f32 = (amax / 6.0).astype(np.float32)

    if eff_sd == "bfloat16":
        scales_f32 = np.minimum(scales_f32, _BF16_MAX)
        scales_u16 = f32_to_bf16_u16(scales_f32)
        scales_eff = bf16_u16_to_f32(scales_u16)
    else:
        scales_u16 = None
        scales_eff = scales_f32

    scales_f64 = scales_eff.astype(np.float64)
    u = np.where(
        scales_f64[..., None] > 0.0,
        w_grp.astype(np.float64) / np.where(scales_f64[..., None] > 0.0, scales_f64[..., None], 1.0),
        0.0,
    ).astype(np.float32)

    if eff_fmt == "nf4":
        q = np.searchsorted(_NF4_MIDPOINTS, u, side="right").astype(np.uint8)
    else:
        sign = np.where(u < 0.0, np.uint8(8), np.uint8(0))
        mag = np.searchsorted(_E2M1_MAG_MIDPOINTS, np.abs(u), side="right").astype(np.uint8)
        q = (sign | mag).astype(np.uint8)

    q_flat = q.reshape(n_rows, k_cols)
    packed_u8 = np.ascontiguousarray((q_flat[:, 0::2] & np.uint8(0x0F)) | ((q_flat[:, 1::2] & np.uint8(0x0F)) << np.uint8(4)))

    if not is_tensor:
        if eff_sd == "bfloat16":
            assert scales_u16 is not None
            return packed_u8, np.ascontiguousarray(scales_u16)
        return packed_u8, np.ascontiguousarray(scales_f32)

    from .._tensor import empty as _sleek_empty, from_numpy as _sleek_from_numpy

    dev = ref_t.device
    loc_dom = getattr(ref_t, "locality_domain", None) if getattr(ref_t, "is_cuda", False) else None
    p_cpu = _sleek_from_numpy(packed_u8)
    if getattr(ref_t, "is_cuda", False):
        p_out = _sleek_empty(packed_u8.shape, dtype=_dtype_by_name("uint8"), device=dev, locality_domain=loc_dom)
        p_out.copy_(p_cpu)
    else:
        p_out = p_cpu

    if eff_sd == "bfloat16":
        assert scales_u16 is not None
        s_cpu = _sleek_from_numpy(np.ascontiguousarray(scales_u16)).view(_dtype_by_name("bfloat16"))
        if getattr(ref_t, "is_cuda", False):
            s_out = _sleek_empty(scales_u16.shape, dtype=_dtype_by_name("bfloat16"), device=dev, locality_domain=loc_dom)
            s_out.copy_(s_cpu)
        else:
            s_out = s_cpu
    else:
        s_cpu = _sleek_from_numpy(np.ascontiguousarray(scales_f32))
        if getattr(ref_t, "is_cuda", False):
            s_out = _sleek_empty(scales_f32.shape, dtype=_dtype_by_name("float32"), device=dev, locality_domain=loc_dom)
            s_out.copy_(s_cpu)
        else:
            s_out = s_cpu
    return p_out, s_out


def dequantize_w4_groupwise(
    packed_u8: Any,
    scales: Any,
    *,
    group_size: int = 64,
    fmt: str = "nf4",
) -> np.ndarray:
    """Dequantize packed 4-bit weights + groupwise scales to float64 NumPy ``[N, K]`` (reference oracle)."""
    gs = int(group_size)
    if gs not in _W4_GROUP_SHIFT:
        raise ValueError(f"dequantize_w4_groupwise: group_size must be in (32, 64, 128), got {gs}")
    eff_fmt = _normalize_w4_fmt(fmt)
    cb = np.array(NF4_CODEBOOK if eff_fmt == "nf4" else E2M1_CODEBOOK, dtype=np.float64)

    if hasattr(packed_u8, "cpu"):
        p_np = packed_u8.cpu().numpy()
    else:
        p_np = np.asarray(packed_u8, dtype=np.uint8)

    if hasattr(scales, "cpu"):
        dt = dtype_name(scales)
        if dt == "bfloat16":
            s_np = bf16_u16_to_f32(scales.view(_dtype_by_name("uint16")).cpu().numpy()).astype(np.float64)
        else:
            s_np = scales.cpu().numpy().astype(np.float64)
    else:
        s_arr = np.asarray(scales)
        if s_arr.dtype == np.uint16:
            s_np = bf16_u16_to_f32(s_arr).astype(np.float64)
        else:
            s_np = s_arr.astype(np.float64)

    n_rows, half_k = p_np.shape
    k_cols = half_k * 2
    lo = (p_np & np.uint8(0x0F)).astype(np.int32)
    hi = ((p_np >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int32)
    codes = np.empty((n_rows, k_cols), dtype=np.int32)
    codes[:, 0::2] = lo
    codes[:, 1::2] = hi
    vals = cb[codes].reshape(n_rows, k_cols // gs, gs)
    return (vals * s_np[..., None]).reshape(n_rows, k_cols)


_CUTE_GEMV_MOD = "sleek.quant._cute_gemv"
_CUTE_GEMV_FILE = Path(__file__).resolve().with_name("_cute_gemv.py")


def _w4a16_export_name(fmt: str, group_size: int, scale_dtype: str, b_tile: int) -> str:
    sd_tag = "bf16" if scale_dtype == "bfloat16" else "f32"
    return f"sleek_w4a16_linear_{fmt}_g{group_size}_{sd_tag}_bt{b_tile}"


def list_w4a16_aot_specs(
    target: str,
    *,
    group_sizes: Sequence[int] = (32, 64),
    fmts: Sequence[str] = ("nvfp4",),
    scale_dtypes: Sequence[str] = ("bfloat16",),
    b_tiles: Sequence[int] = (1, 4),
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return CuTe AOT factory spec dicts for :func:`w4a16_linear` offline precompilation."""
    eff_target = str(resolve_target(target))
    specs: list[dict[str, Any]] = []
    for raw_fmt in fmts:
        eff_fmt = _normalize_w4_fmt(raw_fmt)
        for gs_raw in group_sizes:
            gs = int(gs_raw)
            if gs not in _W4_GROUP_SHIFT:
                raise ValueError(f"list_w4a16_aot_specs: group_size must be in (32, 64, 128), got {gs}")
            for sd_raw in scale_dtypes:
                eff_sd = dtype_name(sd_raw)
                if eff_sd not in ("bfloat16", "float32"):
                    raise ValueError(
                        f"list_w4a16_aot_specs: scale_dtype must be 'bfloat16' or 'float32', got {sd_raw!r}"
                    )
                for bt_raw in b_tiles:
                    bt = int(bt_raw)
                    if bt not in (1, 4):
                        raise ValueError(f"list_w4a16_aot_specs: b_tile must be 1 or 4, got {bt}")
                    spec: dict[str, Any] = {
                        "mod_name": _CUTE_GEMV_MOD,
                        "qualname": "make_w4a16_linear_kernel",
                        "factory_kwargs": dict(
                            group_size=gs,
                            fmt=eff_fmt,
                            scale_dtype=eff_sd,
                            b_tile=bt,
                        ),
                        "target": eff_target,
                        "name": _w4a16_export_name(eff_fmt, gs, eff_sd, bt),
                        "max_regs": 64,
                        "allow_spill": False,
                        "mod_file": str(_CUTE_GEMV_FILE),
                    }
                    if cache_dir is not None:
                        spec["cache_dir"] = str(cache_dir)
                    specs.append(spec)
    return specs


def _get_w4a16_runner(
    target: str,
    group_size: int,
    fmt: str,
    scale_dtype: str,
    b_tile: int,
) -> QuantAotLauncher:
    kname = _w4a16_export_name(fmt, int(group_size), scale_dtype, int(b_tile))
    return get_quant_runner(
        ("quant_w4a16", target, int(group_size), fmt, scale_dtype, int(b_tile)),
        _CUTE_GEMV_MOD,
        "make_w4a16_linear_kernel",
        dict(group_size=int(group_size), fmt=fmt, scale_dtype=scale_dtype, b_tile=int(b_tile)),
        target=target,
        export_name=kname,
        max_regs=64,
        mod_file=_CUTE_GEMV_FILE,
    )


def w4a16_linear(
    x_bf16: Any,
    w_packed_u8: Any,
    w_scales: Any,
    *,
    group_size: int = 64,
    fmt: str = "nf4",
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
):
    """Unified CuTe DSL zero-spill W4A16 weight-only decode linear: ``out = x @ dequant(w_packed, w_scales).T``.

    Supports 2-D ``x: [B, K]`` or 3-D ``x: [B, S, K]`` BF16 activations, ``w_packed: [N, K // 2]``
    ``uint8``, ``w_scales: [N, K // group_size]`` (``bfloat16`` or ``float32``), and BF16 output
    ``[B, N]`` or ``[B, S, N]``. Zero allocations when ``out`` is supplied — 100% ``CUDAGraph``-capturable.
    """
    gs = int(group_size)
    if gs not in _W4_GROUP_SHIFT:
        raise ValueError(f"w4a16_linear: group_size must be in (32, 64, 128), got {gs}")
    eff_fmt = _normalize_w4_fmt(fmt)

    x_ndim = len(x_bf16.shape)
    if x_ndim == 2:
        M, K = (int(v) for v in x_bf16.shape)
        out_prefix = (M,)
    elif x_ndim == 3:
        B, S, K = (int(v) for v in x_bf16.shape)
        M = B * S
        out_prefix = (B, S)
    else:
        raise ValueError(f"w4a16_linear expects 2-D [B, K] or 3-D [B, S, K] x, got {tuple(x_bf16.shape)}")

    if len(w_packed_u8.shape) != 2:
        raise ValueError(f"w4a16_linear expects 2-D w_packed [N, K//2], got {tuple(w_packed_u8.shape)}")
    N, half_k = (int(v) for v in w_packed_u8.shape)
    if K <= 0 or (K % gs) != 0 or half_k * 2 != K:
        raise ValueError(
            f"w4a16_linear: K={K} must be a positive multiple of group_size={gs} and match w_packed={tuple(w_packed_u8.shape)}"
        )
    expected_scales = (N, K // gs)
    if tuple(int(v) for v in w_scales.shape) != expected_scales:
        raise ValueError(
            f"w4a16_linear: w_scales shape {tuple(w_scales.shape)} != expected {expected_scales}"
        )

    for nm, t in (("x_bf16", x_bf16), ("w_packed_u8", w_packed_u8), ("w_scales", w_scales)):
        if not getattr(t, "is_cuda", False):
            raise TypeError(f"w4a16_linear: {nm} must live on CUDA")
        if hasattr(t, "is_contiguous") and not t.is_contiguous():
            raise ValueError(f"w4a16_linear: {nm} must be contiguous")

    if dtype_name(x_bf16) != "bfloat16":
        raise TypeError(f"w4a16_linear: x_bf16 must be bfloat16, got {dtype_name(x_bf16)}")
    if dtype_name(w_packed_u8) != "uint8":
        raise TypeError(f"w4a16_linear: w_packed_u8 must be uint8, got {dtype_name(w_packed_u8)}")
    sc_dt = dtype_name(w_scales)
    if sc_dt not in ("bfloat16", "float32"):
        raise TypeError(f"w4a16_linear: w_scales must be bfloat16 or float32, got {sc_dt}")

    fn = "w4a16_linear"
    _check_ptr_align("x_bf16", x_bf16, 16, fn)
    _check_ptr_align("w_packed_u8", w_packed_u8, 8, fn)
    _check_ptr_align("w_scales", w_scales, 2 if sc_dt == "bfloat16" else 4, fn)
    read_items: list[tuple[str, Any]] = [
        ("x_bf16", x_bf16),
        ("w_packed_u8", w_packed_u8),
        ("w_scales", w_scales),
    ]
    dev_items = list(read_items)
    out_shape = (*out_prefix, N)
    if out is not None:
        if tuple(int(v) for v in out.shape) != out_shape:
            raise ValueError(f"{fn}: out shape {tuple(out.shape)} != expected {out_shape}")
        if not getattr(out, "is_cuda", False):
            raise TypeError(f"{fn}: out must live on CUDA")
        if hasattr(out, "is_contiguous") and not out.is_contiguous():
            raise ValueError(f"{fn}: out must be contiguous")
        if dtype_name(out) != "bfloat16":
            raise TypeError(f"{fn}: out must be bfloat16, got {dtype_name(out)}")
        _check_ptr_align("out", out, 2, fn)
        _check_writable("out", out, fn)
        for rn, rb in read_items:
            if _ranges_overlap(out, rb):
                raise ValueError(f"{fn}: out must not alias or overlap {rn}")
        dev_items.append(("out", out))

    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)

    b_tile = 1 if M == 1 else 4
    grid_x = (N + 3) // 4
    grid_y = (M + b_tile - 1) // b_tile
    if M > 0 and N > 0:
        if M > _MAX_U32 or N > _MAX_U32 or K > _MAX_U32:
            raise ValueError(f"{fn}: M, N, K must fit in uint32, got M={M}, N={N}, K={K}")
        if grid_x > _MAX_GRID_X or grid_y > _MAX_GRID_Y:
            raise ValueError(
                f"{fn}: launch grid ({grid_x}, {grid_y}) exceeds CUDA limits "
                f"(grid_x <= {_MAX_GRID_X}, grid_y <= {_MAX_GRID_Y})"
            )

    alloc_ref = _pick_stream_ref(read_items)
    stream_ref = _pick_stream_ref(dev_items)
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)

    if out is None:
        _check_not_capturing(fn, "out", hint="pre-allocate 'out' outside sleek.cuda.graph(...)")
        with _allocation_stream(alloc_ref, eff_stream) as foreign_ext:
            out = alloc_like(alloc_ref, out_shape, dtype="bfloat16")
            _record_foreign_stream(out, foreign_ext)

    if M == 0 or N == 0:
        return out

    st_handle = resolve_stream_handle(ref=stream_ref, stream=eff_stream)
    runner = _get_w4a16_runner(eff_target, gs, eff_fmt, sc_dt, b_tile)
    if _capture.depth > 0:
        _capture.keep(x_bf16, w_packed_u8, w_scales, out)
    runner.launch(
        st_handle,
        tensor_ptr_u64(x_bf16),
        tensor_ptr_u64(w_packed_u8),
        tensor_ptr_u64(w_scales),
        tensor_ptr_u64(out),
        int(M),
        int(N),
        int(K),
        grid_x,
        grid_y,
        keep_tensors=(x_bf16, w_packed_u8, w_scales, out),
    )
    _bump_version(out)
    return out


# ---------------------------------------------------------------------------
# ModelOpt NVFP4 (E2M1 + E4M3FN group-16 + FP32 global scale2) & MXFP8 (E4M3FN + UE8M0 group-32)
# ---------------------------------------------------------------------------

_MODELOPT_X_DTYPES = ("bfloat16", "float16", "float32")
_MODELOPT_BIAS_DTYPES = ("none", "bfloat16", "float16", "float32")
_MODELOPT_EPILOGUES = ("none", "relu2", "row_mul", "res_add")
_NVFP4_W_DTYPES = ("uint8", "float4_e2m1fn_x2")
_E4M3_DTYPES = ("float8_e4m3fn", "uint8")
_UE8M0_DTYPES = ("uint8", "float8_e8m0fnu")


def _build_e4m3fn_lut_f32() -> np.ndarray:
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        man = b & 0x07
        if exp == 0:
            lut[b] = np.float32(sign * (man / 8.0) * (2.0**-6))
        elif exp == 15 and man == 7:
            lut[b] = np.float32(np.nan)
        else:
            lut[b] = np.float32(sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7)))
    return lut


def _build_ue8m0_lut_f32() -> np.ndarray:
    u32 = np.arange(256, dtype=np.uint32) << np.uint32(23)
    u32[0] = np.uint32(0x00400000)  # 2^-127 exact FP32 subnormal
    u32[255] = np.uint32(0x7FC00000)  # NaN
    return u32.view(np.float32).copy()


_E4M3FN_LUT_F32 = _build_e4m3fn_lut_f32()
_E4M3FN_POS_FINITE_VALS = _E4M3FN_LUT_F32[:127].copy()
_E4M3FN_POS_MIDPOINTS = (
    (_E4M3FN_POS_FINITE_VALS[:-1].astype(np.float64) + _E4M3FN_POS_FINITE_VALS[1:].astype(np.float64)) * 0.5
).astype(np.float32)
_UE8M0_LUT_F32 = _build_ue8m0_lut_f32()


def e4m3fn_u8_to_f32_np(u8_arr: Any) -> np.ndarray:
    """Convert OCP FP8 E4M3FN raw ``uint8`` bytes to exact ``float32`` NumPy array."""
    raw = np.asarray(u8_arr, dtype=np.uint8)
    return _E4M3FN_LUT_F32[raw]


def f32_to_e4m3fn_u8_np(f32_arr: Any) -> np.ndarray:
    """Round ``float32`` array to OCP FP8 E4M3FN ``uint8`` (satfinite to ``[-448, 448]``, ties-to-even)."""
    x = np.asarray(f32_arr, dtype=np.float32)
    is_nan = np.isnan(x)
    sign_bit = np.where(np.signbit(x), np.uint8(0x80), np.uint8(0))
    ax = np.minimum(np.abs(np.where(is_nan, np.float32(0.0), x)), np.float32(448.0))
    idx_hi = np.searchsorted(_E4M3FN_POS_MIDPOINTS, ax, side="right").astype(np.uint8)
    idx_lo = np.searchsorted(_E4M3FN_POS_MIDPOINTS, ax, side="left").astype(np.uint8)
    # Ties-to-even when ax lands exactly on a midpoint (idx_hi == idx_lo + 1)
    is_tie = idx_hi != idx_lo
    even_idx = np.where((idx_lo & np.uint8(1)) == np.uint8(0), idx_lo, idx_hi).astype(np.uint8)
    mag = np.where(is_tie, even_idx, idx_hi).astype(np.uint8)
    out = (sign_bit | mag).astype(np.uint8)
    if np.any(is_nan):
        out = np.where(is_nan, (sign_bit | np.uint8(0x7F)).astype(np.uint8), out)
    return np.ascontiguousarray(out)


def ue8m0_u8_to_f32_np(u8_arr: Any) -> np.ndarray:
    """Convert OCP MXFP8 UE8M0 ``uint8`` exponents to exact ``float32`` ``2^(u8 - 127)``."""
    raw = np.asarray(u8_arr, dtype=np.uint8)
    return _UE8M0_LUT_F32[raw]


def pack_nvfp4_modelopt_np(weight_f32: Any) -> tuple[np.ndarray, np.ndarray, float]:
    """Pack FP32 ``[N, K]`` (``K % 16 == 0``) into ModelOpt NVFP4 ``(weight_u8, weight_scale_e4m3_u8, scale2_f32)``."""
    w = np.ascontiguousarray(weight_f32, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"pack_nvfp4_modelopt_np expects 2-D [N, K], got {w.shape}")
    N, K = w.shape
    if K <= 0 or (K % 16) != 0:
        raise ValueError(f"pack_nvfp4_modelopt_np: K={K} must be a positive multiple of 16")
    g_amax = float(np.max(np.abs(w))) if w.size > 0 else 0.0
    raw_s2 = float(np.float32(g_amax / 2688.0)) if g_amax > 0.0 else 0.0
    scale2 = raw_s2 if raw_s2 > 0.0 else 1.0
    w_grp = w.reshape(N, K // 16, 16)
    blk_amax = np.max(np.abs(w_grp), axis=-1)
    sc_e4m3_u8 = f32_to_e4m3fn_u8_np(blk_amax / np.float32(6.0 * scale2))
    sc_eff = (e4m3fn_u8_to_f32_np(sc_e4m3_u8).astype(np.float64)) * float(scale2)
    u = np.where(
        sc_eff[..., None] > 0.0,
        w_grp.astype(np.float64) / np.where(sc_eff[..., None] > 0.0, sc_eff[..., None], 1.0),
        0.0,
    ).astype(np.float32)
    sign = np.where(u < 0.0, np.uint8(8), np.uint8(0))
    mag = np.searchsorted(_E2M1_MAG_MIDPOINTS, np.abs(u), side="right").astype(np.uint8)
    q = (sign | mag).reshape(N, K)
    packed = np.ascontiguousarray((q[:, 0::2] & np.uint8(0x0F)) | ((q[:, 1::2] & np.uint8(0x0F)) << np.uint8(4)))
    return packed, np.ascontiguousarray(sc_e4m3_u8), float(scale2)


def dequantize_nvfp4_modelopt_np(
    weight_u8: Any,
    weight_scale_e4m3: Any,
    weight_scale_2_f32: Any,
) -> np.ndarray:
    """Exact float64 ModelOpt NVFP4 reference oracle: ``e2m1(q[n,k]) * e4m3(scale[n,k//16]) * scale2``."""
    p_np = weight_u8.cpu().numpy().view(np.uint8) if hasattr(weight_u8, "cpu") else np.asarray(weight_u8, dtype=np.uint8)
    s_raw = (
        weight_scale_e4m3.view(_dtype_by_name("uint8")).cpu().numpy()
        if hasattr(weight_scale_e4m3, "cpu")
        else np.asarray(weight_scale_e4m3, dtype=np.uint8)
    )
    if hasattr(weight_scale_2_f32, "cpu"):
        s2 = float(weight_scale_2_f32.cpu().numpy().reshape(-1)[0])
    elif isinstance(weight_scale_2_f32, np.ndarray):
        s2 = float(weight_scale_2_f32.reshape(-1)[0])
    else:
        s2 = float(weight_scale_2_f32)
    if p_np.ndim != 2:
        raise ValueError(f"dequantize_nvfp4_modelopt_np: weight_u8 must be 2-D, got {p_np.shape}")
    N, half_k = p_np.shape
    K = half_k * 2
    if K <= 0 or (K % 16) != 0:
        raise ValueError(f"dequantize_nvfp4_modelopt_np: K={K} must be a positive multiple of 16")
    if s_raw.shape != (N, K // 16):
        raise ValueError(
            f"dequantize_nvfp4_modelopt_np: weight_scale_e4m3 shape {s_raw.shape} != expected {(N, K // 16)}"
        )
    cb = np.array(E2M1_CODEBOOK, dtype=np.float64)
    lo = (p_np & np.uint8(0x0F)).astype(np.int32)
    hi = ((p_np >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int32)
    codes = np.empty((N, K), dtype=np.int32)
    codes[:, 0::2] = lo
    codes[:, 1::2] = hi
    sc_f64 = e4m3fn_u8_to_f32_np(s_raw).astype(np.float64) * s2
    return (cb[codes].reshape(N, K // 16, 16) * sc_f64[..., None]).reshape(N, K)


def pack_mxfp8_np(weight_f32: Any) -> tuple[np.ndarray, np.ndarray]:
    """Pack FP32 ``[N, K]`` (``K % 32 == 0``) into OCP MXFP8 ``(weight_e4m3_u8, weight_scale_u8)``."""
    w = np.ascontiguousarray(weight_f32, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"pack_mxfp8_np expects 2-D [N, K], got {w.shape}")
    N, K = w.shape
    if K <= 0 or (K % 32) != 0:
        raise ValueError(f"pack_mxfp8_np: K={K} must be a positive multiple of 32")
    w_grp = w.reshape(N, K // 32, 32)
    amax = np.max(np.abs(w_grp), axis=-1)
    # Choose smallest UE8M0 power-of-2 >= amax / 448.0 (or 2^-127 if zero)
    ratio = amax.astype(np.float64) / 448.0
    exp_i = np.where(ratio > 0.0, np.ceil(np.log2(np.where(ratio > 0.0, ratio, 1.0))).astype(np.int32) + 127, 0)
    sc_u8 = np.clip(exp_i, 0, 254).astype(np.uint8)
    sc_f64 = ue8m0_u8_to_f32_np(sc_u8).astype(np.float64)
    scaled = np.where(
        sc_f64[..., None] > 0.0,
        w_grp.astype(np.float64) / np.where(sc_f64[..., None] > 0.0, sc_f64[..., None], 1.0),
        0.0,
    ).astype(np.float32)
    w_e4m3 = f32_to_e4m3fn_u8_np(scaled).reshape(N, K)
    return np.ascontiguousarray(w_e4m3), np.ascontiguousarray(sc_u8)


def dequantize_mxfp8_np(weight_e4m3: Any, weight_scale_u8: Any) -> np.ndarray:
    """Exact float64 MXFP8 reference oracle: ``e4m3(weight[n,k]) * 2^(int(scale[n,k//32]) - 127)``."""
    w_raw = (
        weight_e4m3.view(_dtype_by_name("uint8")).cpu().numpy()
        if hasattr(weight_e4m3, "cpu")
        else np.asarray(weight_e4m3, dtype=np.uint8)
    )
    s_raw = (
        weight_scale_u8.view(_dtype_by_name("uint8")).cpu().numpy()
        if hasattr(weight_scale_u8, "cpu")
        else np.asarray(weight_scale_u8, dtype=np.uint8)
    )
    if w_raw.ndim != 2:
        raise ValueError(f"dequantize_mxfp8_np: weight_e4m3 must be 2-D, got {w_raw.shape}")
    N, K = w_raw.shape
    if K <= 0 or (K % 32) != 0:
        raise ValueError(f"dequantize_mxfp8_np: K={K} must be a positive multiple of 32")
    if s_raw.shape != (N, K // 32):
        raise ValueError(
            f"dequantize_mxfp8_np: weight_scale_u8 shape {s_raw.shape} != expected {(N, K // 32)}"
        )
    w_f64 = e4m3fn_u8_to_f32_np(w_raw).astype(np.float64).reshape(N, K // 32, 32)
    sc_f64 = ue8m0_u8_to_f32_np(s_raw).astype(np.float64)
    return (w_f64 * sc_f64[..., None]).reshape(N, K)


# ---------------------------------------------------------------------------
# Pure-PTX 8.8/9.5 ModelOpt NVFP4 & MXFP8 Codegen Helpers & Kernels
# ---------------------------------------------------------------------------


def emit_ue8m0_to_f32(
    dst_f32: str,
    src_u32: str,
    tmp_u32: str = "%r_sc_bits",
    *,
    pred_z: str = "%p_sc_z",
    pred_nan: str = "%p_sc_nan",
    indent: str = "    ",
) -> list[str]:
    """Emit exact IEEE-754 UE8M0 byte (in ``src_u32``) -> FP32 ``2^(u8 - 127)`` (handles 0 and 255)."""
    return [
        f"{indent}shl.b32 {tmp_u32}, {src_u32}, 23;",
        f"{indent}setp.eq.u32 {pred_z}, {src_u32}, 0;",
        f"{indent}selp.b32 {tmp_u32}, 0x00400000, {tmp_u32}, {pred_z};",
        f"{indent}setp.eq.u32 {pred_nan}, {src_u32}, 255;",
        f"{indent}selp.b32 {tmp_u32}, 0x7FC00000, {tmp_u32}, {pred_nan};",
        f"{indent}mov.b32 {dst_f32}, {tmp_u32};",
    ]


_emit_ue8m0_to_f32 = emit_ue8m0_to_f32


def emit_nvfp4_e2m1_decode_pair(
    src_b8: str,
    dst0_f32: str,
    dst1_f32: str,
    *,
    scale_f32: str | None = None,
    tmp_b32: str = "%r_fp",
    h0: str = "%h_f0",
    h1: str = "%h_f1",
    indent: str = "    ",
) -> list[str]:
    """Decode one packed NVFP4 E2M1x2 byte (``src_b8``) into two FP32 registers (with optional scale multiply)."""
    out = [
        f"{indent}cvt.rn.f16x2.e2m1x2 {tmp_b32}, {src_b8};",
        f"{indent}mov.b32 {{{h0}, {h1}}}, {tmp_b32};",
        f"{indent}cvt.f32.f16 {dst0_f32}, {h0};",
        f"{indent}cvt.f32.f16 {dst1_f32}, {h1};",
    ]
    if scale_f32 is not None:
        out.append(f"{indent}mul.f32 {dst0_f32}, {dst0_f32}, {scale_f32};")
        out.append(f"{indent}mul.f32 {dst1_f32}, {dst1_f32}, {scale_f32};")
    return out


def emit_mxfp8_e4m3_decode_pair(
    src_b16: str,
    dst0_f32: str,
    dst1_f32: str,
    *,
    scale_f32: str | None = None,
    tmp_b32: str = "%r_fp",
    h0: str = "%h_f0",
    h1: str = "%h_f1",
    indent: str = "    ",
) -> list[str]:
    """Decode one packed FP8 E4M3x2 ``b16`` pair (``src_b16``) into two FP32 registers (with optional scale multiply)."""
    out = [
        f"{indent}cvt.rn.f16x2.e4m3x2 {tmp_b32}, {src_b16};",
        f"{indent}mov.b32 {{{h0}, {h1}}}, {tmp_b32};",
        f"{indent}cvt.f32.f16 {dst0_f32}, {h0};",
        f"{indent}cvt.f32.f16 {dst1_f32}, {h1};",
    ]
    if scale_f32 is not None:
        out.append(f"{indent}mul.f32 {dst0_f32}, {dst0_f32}, {scale_f32};")
        out.append(f"{indent}mul.f32 {dst1_f32}, {dst1_f32}, {scale_f32};")
    return out


def emit_smem_bf16_row_dot(
    fmt: str,
    target: str,
    *,
    lanes_per_row: int,
    row_reg: str = "%r_r",
    tir_reg: str = "%r_tir",
    k_reg: str = "%r_K",
    smem_base_reg: str = "%r_base_x",
    w_param: str = "p_w",
    s_param: str = "p_s",
    acc_reg: str = "%f_acc",
    loop_label: str = "SMEM_DOT_LOOP",
    done_label: str = "SMEM_DOT_DONE",
    vec_width: int = 4,
    prescale_nvfp4: bool = False,
    indent: str = "    ",
) -> list[str]:
    """Emit a vectorized row dot-product K-loop of ``W[row_reg, :]`` (``bf16``/``mxfp8``/``nvfp4``) vs SMEM BF16 ``x``.

    Accumulates the partial lane dot-product into ``acc_reg`` (caller initializes ``acc_reg`` to ``0.0``
    and performs the subsequent warp/sub-warp reduction starting at ``done_label``). Uses non-coherent
    global weight loads (with SM10x ``L2::256B`` prefetch) and ``ld.shared.v4/v2.b32`` SMEM activation
    reads with pointer-increment K-loop stepping.

    Parameters:
      - ``fmt``: ``"bf16"`` (or ``"bfloat16"``), ``"mxfp8"``, or ``"nvfp4"``.
      - ``lanes_per_row``: positive power-of-2 threads cooperating on each row (e.g. ``8``, ``16``, ``32``, ``64``).
      - ``vec_width``: ``4`` (128-bit ``v4.b32``, default) or ``2`` (64-bit ``v2.b32`` for ``bf16``/``nvfp4``).
      - ``prescale_nvfp4``: when True, pre-scales decoded E2M1 weights by group scale before FMA directly into
        ``acc_reg`` (0-bit identical to ``nvfp4_modelopt_linear``); when False (default), accumulates each
        16-element group into ``%f_ld`` and applies one group FMA into ``acc_reg``.

    Required caller registers:
      - ``.pred``: ``%p_in``, ``%p_loop`` (plus ``%p_sc_z``, ``%p_sc_nan`` for ``mxfp8``)
      - ``.u32``: ``%r_kidx``, ``%r_sptr``, ``%r_tmp`` (plus ``%r_ngrp``, ``%r_sc_u8``, ``%r_sc_bits`` for
        ``mxfp8``; ``%r_halfK``, ``%r_ngrp`` for ``nvfp4``)
      - ``.b32``: ``%r_w0..%r_w{vec_width-1}``, ``%r_x0..%r_x{vec_width-1}``, ``%r_lo``, ``%r_hi``
        (plus ``%r_fp`` for ``mxfp8``/``nvfp4``)
      - ``.b16`` / ``.b8``: ``%h_p0``, ``%h_p1``, ``%h_f0``, ``%h_f1`` for ``mxfp8``/``nvfp4``;
        ``%h_sc`` and ``%b0..%b3`` for ``nvfp4``
      - ``.u64``: ``%rd_p``, ``%rd_tmp``, ``%rd_wptr`` (plus ``%rd_scptr`` for ``mxfp8``/``nvfp4``)
      - ``.f32``: ``%f_wa``, ``%f_wb``, ``%f_xa``, ``%f_xb`` (plus ``%f_ld``, ``%f_sc0`` for ``mxfp8``/``nvfp4``;
        ``%f_sc1`` for ``nvfp4`` with ``vec_width == 4``)
    """
    eff_fmt = str(fmt).strip().lower()
    if eff_fmt == "bfloat16":
        eff_fmt = "bf16"
    if eff_fmt not in ("bf16", "mxfp8", "nvfp4"):
        raise ValueError(f"emit_smem_bf16_row_dot: fmt must be 'bf16', 'mxfp8', or 'nvfp4', got {fmt!r}")
    lanes = int(lanes_per_row)
    if lanes <= 0 or (lanes & (lanes - 1)) != 0:
        raise ValueError(f"emit_smem_bf16_row_dot: lanes_per_row must be a positive power of 2, got {lanes}")
    vw = int(vec_width)
    if vw not in (2, 4):
        raise ValueError(f"emit_smem_bf16_row_dot: vec_width must be 2 or 4, got {vw}")
    if eff_fmt == "mxfp8" and (vw != 4 or lanes < 2):
        raise ValueError(
            f"emit_smem_bf16_row_dot: fmt='mxfp8' requires vec_width=4 and lanes_per_row>=2, "
            f"got vec_width={vw}, lanes_per_row={lanes}"
        )

    ld_w = ld_global_v4_op(target, nc=True) if vw == 4 else ld_global_v2_op(target, nc=True)
    out: list[str] = []

    if eff_fmt == "bf16":
        k_shift = 3 if vw == 4 else 2
        elems = 8 if vw == 4 else 4
        k_step = lanes * elems
        byte_step = k_step * 2
        w_regs = "{%r_w0, %r_w1, %r_w2, %r_w3}" if vw == 4 else "{%r_w0, %r_w1}"
        x_regs = "{%r_x0, %r_x1, %r_x2, %r_x3}" if vw == 4 else "{%r_x0, %r_x1}"
        out.extend(
            [
                f"{indent}shl.b32 %r_kidx, {tir_reg}, {k_shift};",
                f"{indent}setp.ge.u32 %p_in, %r_kidx, {k_reg};",
                f"{indent}@%p_in bra {done_label};",
                f"{indent}mul.wide.u32 %rd_tmp, {row_reg}, {k_reg};",
                f"{indent}cvt.u64.u32 %rd_p, %r_kidx;",
                f"{indent}add.u64 %rd_tmp, %rd_tmp, %rd_p;",
                f"{indent}shl.b64 %rd_tmp, %rd_tmp, 1;",
                f"{indent}ld.param.u64 %rd_p, [{w_param}];",
                f"{indent}add.u64 %rd_wptr, %rd_p, %rd_tmp;",
                f"{indent}shl.b32 %r_tmp, %r_kidx, 1;",
                f"{indent}add.u32 %r_sptr, {smem_base_reg}, %r_tmp;",
                f"{loop_label}:",
                f"{indent}{ld_w} {w_regs}, [%rd_wptr];",
                f"{indent}ld.shared.v{vw}.b32 {x_regs}, [%r_sptr];",
            ]
        )
        for pair_i in range(vw):
            out.extend(
                [
                    f"{indent}shl.b32 %r_lo, %r_w{pair_i}, 16;",
                    f"{indent}and.b32 %r_hi, %r_w{pair_i}, 0xFFFF0000;",
                    f"{indent}mov.b32 %f_wa, %r_lo;",
                    f"{indent}mov.b32 %f_wb, %r_hi;",
                    f"{indent}shl.b32 %r_lo, %r_x{pair_i}, 16;",
                    f"{indent}and.b32 %r_hi, %r_x{pair_i}, 0xFFFF0000;",
                    f"{indent}mov.b32 %f_xa, %r_lo;",
                    f"{indent}mov.b32 %f_xb, %r_hi;",
                    f"{indent}fma.rn.f32 {acc_reg}, %f_xa, %f_wa, {acc_reg};",
                    f"{indent}fma.rn.f32 {acc_reg}, %f_xb, %f_wb, {acc_reg};",
                ]
            )
        out.extend(
            [
                f"{indent}add.u64 %rd_wptr, %rd_wptr, {byte_step};",
                f"{indent}add.u32 %r_sptr, %r_sptr, {byte_step};",
                f"{indent}add.u32 %r_kidx, %r_kidx, {k_step};",
                f"{indent}setp.lt.u32 %p_loop, %r_kidx, {k_reg};",
                f"{indent}@%p_loop bra {loop_label};",
            ]
        )
        return out

    if eff_fmt == "mxfp8":
        k_step = lanes * 16
        w_step = k_step
        sc_step = lanes // 2
        s_step = k_step * 2
        out.extend(
            [
                f"{indent}shl.b32 %r_kidx, {tir_reg}, 4;",
                f"{indent}setp.ge.u32 %p_in, %r_kidx, {k_reg};",
                f"{indent}@%p_in bra {done_label};",
                f"{indent}mul.wide.u32 %rd_tmp, {row_reg}, {k_reg};",
                f"{indent}cvt.u64.u32 %rd_p, %r_kidx;",
                f"{indent}add.u64 %rd_tmp, %rd_tmp, %rd_p;",
                f"{indent}ld.param.u64 %rd_p, [{w_param}];",
                f"{indent}add.u64 %rd_wptr, %rd_p, %rd_tmp;",
                f"{indent}shr.u32 %r_ngrp, {k_reg}, 5;",
                f"{indent}mul.wide.u32 %rd_tmp, {row_reg}, %r_ngrp;",
                f"{indent}shr.u32 %r_tmp, %r_kidx, 5;",
                f"{indent}cvt.u64.u32 %rd_p, %r_tmp;",
                f"{indent}add.u64 %rd_tmp, %rd_tmp, %rd_p;",
                f"{indent}ld.param.u64 %rd_p, [{s_param}];",
                f"{indent}add.u64 %rd_scptr, %rd_p, %rd_tmp;",
                f"{indent}shl.b32 %r_tmp, %r_kidx, 1;",
                f"{indent}add.u32 %r_sptr, {smem_base_reg}, %r_tmp;",
                f"{loop_label}:",
                f"{indent}{ld_w} {{%r_w0, %r_w1, %r_w2, %r_w3}}, [%rd_wptr];",
                f"{indent}ld.global.nc.u8 %r_sc_u8, [%rd_scptr];",
                *emit_ue8m0_to_f32("%f_sc0", "%r_sc_u8", indent=indent),
                f"{indent}mov.f32 %f_ld, 0f00000000;",
            ]
        )
        for hi, (w0, w1) in enumerate((("%r_w0", "%r_w1"), ("%r_w2", "%r_w3"))):
            off_s = "+16" if hi else ""
            out.append(f"{indent}ld.shared.v4.b32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%r_sptr{off_s}];")
            for pi, wreg in enumerate((w0, w1)):
                out.append(f"{indent}mov.b32 {{%h_p0, %h_p1}}, {wreg};")
                for si, hreg in enumerate(("%h_p0", "%h_p1")):
                    pair_i = pi * 2 + si
                    out.extend(emit_mxfp8_e4m3_decode_pair(hreg, "%f_wa", "%f_wb", indent=indent))
                    out.extend(
                        [
                            f"{indent}shl.b32 %r_lo, %r_x{pair_i}, 16;",
                            f"{indent}and.b32 %r_hi, %r_x{pair_i}, 0xFFFF0000;",
                            f"{indent}mov.b32 %f_xa, %r_lo;",
                            f"{indent}mov.b32 %f_xb, %r_hi;",
                            f"{indent}fma.rn.f32 %f_ld, %f_xa, %f_wa, %f_ld;",
                            f"{indent}fma.rn.f32 %f_ld, %f_xb, %f_wb, %f_ld;",
                        ]
                    )
        out.extend(
            [
                f"{indent}fma.rn.f32 {acc_reg}, %f_ld, %f_sc0, {acc_reg};",
                f"{indent}add.u64 %rd_wptr, %rd_wptr, {w_step};",
                f"{indent}add.u64 %rd_scptr, %rd_scptr, {sc_step};",
                f"{indent}add.u32 %r_sptr, %r_sptr, {s_step};",
                f"{indent}add.u32 %r_kidx, %r_kidx, {k_step};",
                f"{indent}setp.lt.u32 %p_loop, %r_kidx, {k_reg};",
                f"{indent}@%p_loop bra {loop_label};",
            ]
        )
        return out

    # nvfp4: vw==4 loads 32 weights (2 groups of 16); vw==2 loads 16 weights (1 group of 16)
    k_shift = 5 if vw == 4 else 4
    elems = 32 if vw == 4 else 16
    k_step = lanes * elems
    w_step = k_step // 2
    sc_step = k_step // 16
    s_step = k_step * 2
    out.extend(
        [
            f"{indent}shl.b32 %r_kidx, {tir_reg}, {k_shift};",
            f"{indent}setp.ge.u32 %p_in, %r_kidx, {k_reg};",
            f"{indent}@%p_in bra {done_label};",
            f"{indent}shr.u32 %r_halfK, {k_reg}, 1;",
            f"{indent}mul.wide.u32 %rd_tmp, {row_reg}, %r_halfK;",
            f"{indent}shr.u32 %r_tmp, %r_kidx, 1;",
            f"{indent}cvt.u64.u32 %rd_p, %r_tmp;",
            f"{indent}add.u64 %rd_tmp, %rd_tmp, %rd_p;",
            f"{indent}ld.param.u64 %rd_p, [{w_param}];",
            f"{indent}add.u64 %rd_wptr, %rd_p, %rd_tmp;",
            f"{indent}shr.u32 %r_ngrp, {k_reg}, 4;",
            f"{indent}mul.wide.u32 %rd_tmp, {row_reg}, %r_ngrp;",
            f"{indent}shr.u32 %r_tmp, %r_kidx, 4;",
            f"{indent}cvt.u64.u32 %rd_p, %r_tmp;",
            f"{indent}add.u64 %rd_tmp, %rd_tmp, %rd_p;",
            f"{indent}ld.param.u64 %rd_p, [{s_param}];",
            f"{indent}add.u64 %rd_scptr, %rd_p, %rd_tmp;",
            f"{indent}shl.b32 %r_tmp, %r_kidx, 1;",
            f"{indent}add.u32 %r_sptr, {smem_base_reg}, %r_tmp;",
            f"{loop_label}:",
        ]
    )
    if vw == 4:
        out.extend(
            [
                f"{indent}{ld_w} {{%r_w0, %r_w1, %r_w2, %r_w3}}, [%rd_wptr];",
                f"{indent}ld.global.nc.u16 %h_sc, [%rd_scptr];",
                *emit_mxfp8_e4m3_decode_pair("%h_sc", "%f_sc0", "%f_sc1", indent=indent),
            ]
        )
        groups: tuple[tuple[str, str, str], ...] = (
            ("%r_w0", "%r_w1", "%f_sc0"),
            ("%r_w2", "%r_w3", "%f_sc1"),
        )
    else:
        out.extend(
            [
                f"{indent}{ld_w} {{%r_w0, %r_w1}}, [%rd_wptr];",
                f"{indent}ld.global.nc.u8 %h_sc, [%rd_scptr];",
                f"{indent}cvt.rn.f16x2.e4m3x2 %r_fp, %h_sc;",
                f"{indent}mov.b32 {{%h_f0, %h_f1}}, %r_fp;",
                f"{indent}cvt.f32.f16 %f_sc0, %h_f0;",
            ]
        )
        groups = (("%r_w0", "%r_w1", "%f_sc0"),)

    dst_acc = acc_reg if prescale_nvfp4 else "%f_ld"
    for gi, (w0, w1, f_sc) in enumerate(groups):
        if not prescale_nvfp4:
            out.append(f"{indent}mov.f32 %f_ld, 0f00000000;")
        for hi, wreg in enumerate((w0, w1)):
            sm_off = (gi * 2 + hi) * 16
            off_s = f"+{sm_off}" if sm_off else ""
            out.extend(
                [
                    f"{indent}ld.shared.v4.b32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%r_sptr{off_s}];",
                    f"{indent}mov.b32 {{%h_p0, %h_p1}}, {wreg};",
                    f"{indent}mov.b16 {{%b0, %b1}}, %h_p0;",
                    f"{indent}mov.b16 {{%b2, %b3}}, %h_p1;",
                ]
            )
            for pair_i in range(4):
                out.extend(
                    emit_nvfp4_e2m1_decode_pair(
                        f"%b{pair_i}",
                        "%f_wa",
                        "%f_wb",
                        scale_f32=f_sc if prescale_nvfp4 else None,
                        indent=indent,
                    )
                )
                out.extend(
                    [
                        f"{indent}shl.b32 %r_lo, %r_x{pair_i}, 16;",
                        f"{indent}and.b32 %r_hi, %r_x{pair_i}, 0xFFFF0000;",
                        f"{indent}mov.b32 %f_xa, %r_lo;",
                        f"{indent}mov.b32 %f_xb, %r_hi;",
                        f"{indent}fma.rn.f32 {dst_acc}, %f_xa, %f_wa, {dst_acc};",
                        f"{indent}fma.rn.f32 {dst_acc}, %f_xb, %f_wb, {dst_acc};",
                    ]
                )
        if not prescale_nvfp4:
            out.append(f"{indent}fma.rn.f32 {acc_reg}, %f_ld, {f_sc}, {acc_reg};")

    out.extend(
        [
            f"{indent}add.u64 %rd_wptr, %rd_wptr, {w_step};",
            f"{indent}add.u64 %rd_scptr, %rd_scptr, {sc_step};",
            f"{indent}add.u32 %r_sptr, %r_sptr, {s_step};",
            f"{indent}add.u32 %r_kidx, %r_kidx, {k_step};",
            f"{indent}setp.lt.u32 %p_loop, %r_kidx, {k_reg};",
            f"{indent}@%p_loop bra {loop_label};",
        ]
    )
    return out


def _emit_unpack_bf16_or_f16_pair(dst0: str, dst1: str, src_b32: str, dt: str) -> list[str]:
    if dt == "bfloat16":
        return [
            f"    shl.b32 %r_lo, {src_b32}, 16;",
            f"    and.b32 %r_hi, {src_b32}, 0xFFFF0000;",
            f"    mov.b32 {dst0}, %r_lo;",
            f"    mov.b32 {dst1}, %r_hi;",
        ]
    return [
        f"    mov.b32 {{%h_u0, %h_u1}}, {src_b32};",
        f"    cvt.f32.f16 {dst0}, %h_u0;",
        f"    cvt.f32.f16 {dst1}, %h_u1;",
    ]


def _emit_load_bias_f32(
    dst_f32: str,
    bias_ptr_reg: str,
    idx_reg: str,
    bias_dt: str,
    *,
    h_reg: str = "%h_bias",
    nc: bool = True,
) -> list[str]:
    if bias_dt == "none":
        return []
    ld_op = "ld.global.nc" if nc else "ld.global"
    if bias_dt == "float32":
        return [
            f"    mul.wide.u32 %rd_tmp, {idx_reg}, 4;",
            f"    add.u64 %rd_tmp, {bias_ptr_reg}, %rd_tmp;",
            f"    {ld_op}.f32 {dst_f32}, [%rd_tmp];",
        ]
    ptx_cvt = "bf16" if bias_dt == "bfloat16" else "f16"
    return [
        f"    mul.wide.u32 %rd_tmp, {idx_reg}, 2;",
        f"    add.u64 %rd_tmp, {bias_ptr_reg}, %rd_tmp;",
        f"    {ld_op}.u16 {h_reg}, [%rd_tmp];",
        f"    cvt.f32.{ptx_cvt} {dst_f32}, {h_reg};",
    ]


def _emit_load_ptr_f32(
    dst_f32: str,
    ptr_reg: str,
    dt: str,
    *,
    pred: str = "",
    h_reg: str = "%h_epi",
    nc: bool = False,
) -> list[str]:
    ld_op = "ld.global.nc" if nc else "ld.global"
    p = f"{pred} " if pred else ""
    if dt == "float32":
        lines: list[str] = []
        if pred:
            lines.append(f"    mov.f32 {dst_f32}, 0f00000000;")
        lines.append(f"    {p}{ld_op}.f32 {dst_f32}, [{ptr_reg}];")
        return lines
    ptx_cvt = "bf16" if dt == "bfloat16" else "f16"
    lines = []
    if pred:
        lines.append(f"    mov.u16 {h_reg}, 0;")
    lines.append(f"    {p}{ld_op}.u16 {h_reg}, [{ptr_reg}];")
    lines.append(f"    cvt.f32.{ptx_cvt} {dst_f32}, {h_reg};")
    return lines


def _emit_subwarp_reduce_sum(
    val_reg: str,
    tmp_reg: str,
    subwarp: int,
    *,
    indent: str = "    ",
) -> list[str]:
    if subwarp == 32:
        return emit_warp_reduce_sum(val_reg, tmp_reg, indent=indent)
    offs = (8, 4, 2, 1) if subwarp == 16 else (4, 2, 1)
    lines: list[str] = []
    for off in offs:
        lines.append(f"{indent}shfl.sync.bfly.b32 {tmp_reg}, {val_reg}, {off}, 31, 0xffffffff;")
        lines.append(f"{indent}add.f32 {val_reg}, {val_reg}, {tmp_reg};")
    return lines


def _normalize_modelopt_epilogue(epilogue: str | None, fn_name: str) -> str:
    epi = "none" if epilogue is None else str(epilogue).strip().lower()
    if epi not in _MODELOPT_EPILOGUES:
        raise ValueError(f"{fn_name}: epilogue must be in {_MODELOPT_EPILOGUES}, got {epilogue!r}")
    return epi


def _choose_gemv_wpr(N: int, K: int, b_tile: int = 1) -> int:
    """Choose cooperative warps-per-row (1, 2, or 4) for 128-thread Blackwell GEMV."""
    _ = b_tile
    if N <= 512 and K >= 1024:
        return 4
    if N <= 3072 and K >= 3072:
        return 2
    return 1


def _choose_gemv_subwarp(kind: str, N: int, K: int) -> int:
    """Choose sub-warp width (8, 16, or 32 lanes/row) for small-K GEMV when ``warps_per_row == 1``."""
    if N >= 512 and K <= 512:
        if kind == "nvfp4_modelopt":
            return 8 if K <= 256 else 16
        if K <= 128:
            return 8
        if K <= 256:
            return 16
    return 32


def _quant_gemv_tags(
    epilogue: str,
    warps_per_row: int,
    subwarp: int,
    pdl: bool,
    *,
    v8_256b: bool = False,
    use_clc: bool = False,
) -> str:
    epi_tag = "" if epilogue == "none" else f"_e{epilogue}"
    wpr_tag = "" if warps_per_row == 1 else f"_wpr{warps_per_row}"
    sw_tag = "" if subwarp == 32 else f"_sw{subwarp}"
    v8_tag = "_v8" if v8_256b else ""
    clc_tag = "_clc" if use_clc else ""
    return f"{epi_tag}{wpr_tag}{sw_tag}{v8_tag}{clc_tag}{_quant_pdl_tag(pdl)}"


def _emit_store_out_elem(ptr_reg: str, val_f32: str, out_dt: str, pred: str = "") -> list[str]:
    p = f"{pred} " if pred else ""
    if out_dt == "float32":
        return [f"    {p}st.global.f32 [{ptr_reg}], {val_f32};"]
    ptx_cvt = "bf16" if out_dt == "bfloat16" else "f16"
    return [
        f"    cvt.rn.{ptx_cvt}.f32 %h_out, {val_f32};",
        f"    {p}st.global.u16 [{ptr_reg}], %h_out;",
    ]


def _quant_pdl_tag(pdl: bool) -> str:
    return pdl_tag(pdl)


def _quant_pdl_wait(pdl: bool) -> str:
    return "".join(f"{ln}\n" for ln in emit_pdl_wait(pdl))


def _quant_pdl_launch(pdl: bool) -> str:
    return "".join(f"{ln}\n" for ln in emit_pdl_launch(pdl))


