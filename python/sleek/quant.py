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
from typing import Any

import numpy as np

from ._dtype import bf16_u16_to_f32, by_name as _dtype_by_name, f32_to_bf16_u16
from .ptx import (
    NativeKernel,
    alloc_like,
    compile_ptx_to_cubin,
    dtype_name,
    emit_warp_reduce_sum,
    f32_hex,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)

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

    from ._tensor import empty as _sleek_empty, from_numpy as _sleek_from_numpy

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


def w4a16_linear_ptx(
    target: str,
    *,
    group_size: int = 64,
    fmt: str = "nf4",
    scale_dtype: str = "bfloat16",
    b_tile: int = 1,
) -> str:
    """Emit pure-PTX 8.8 zero-spill W4A16 weight-only decode linear kernel (``0 B`` stack spills).

    Uses warp-cooperative ``ld.global.v2.b32`` (16 packed 4-bit weights/lane = 512 weights/warp step),
    register-only 4-level ``selp`` LUT decode (``emit_ptx_decode16``), ``ld.global.v4.b32`` BF16
    activation loads, FP32 accumulation, and deterministic warp butterfly reduction.
    """
    gs = int(group_size)
    if gs not in _W4_GROUP_SHIFT:
        raise ValueError(f"w4a16_linear_ptx: group_size must be in (32, 64, 128), got {gs}")
    gshift = _W4_GROUP_SHIFT[gs]
    eff_fmt = _normalize_w4_fmt(fmt)
    cb = NF4_CODEBOOK if eff_fmt == "nf4" else E2M1_CODEBOOK
    eff_sd = dtype_name(scale_dtype)
    if eff_sd not in ("bfloat16", "float32"):
        raise ValueError(f"w4a16_linear_ptx: scale_dtype must be 'bfloat16' or 'float32', got {scale_dtype!r}")
    bt = int(b_tile)
    if bt not in (1, 4):
        raise ValueError(f"w4a16_linear_ptx: b_tile must be 1 or 4, got {bt}")

    sd_tag = "bf16" if eff_sd == "bfloat16" else "f32"
    entry_name = f"sleek_w4a16_linear_{eff_fmt}_g{gs}_{sd_tag}_bt{bt}"

    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {entry_name}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_w,",
        "    .param .u64 p_sc,",
        "    .param .u64 p_y,",
        "    .param .u32 p_M,",
        "    .param .u32 p_N,",
        "    .param .u32 p_K",
        ") {",
        "    .reg .pred %p_oob, %p_in, %p_loop, %p_l0, %p_cb;",
    ]
    if bt == 4:
        lines.append("    .reg .pred %p_m0, %p_m1, %p_m2, %p_m3;")
    if eff_sd == "bfloat16":
        lines.append("    .reg .b16 %h_sc, %h_out;")
    else:
        lines.append("    .reg .b16 %h_out;")

    lines.extend(
        [
            "    .reg .u32 %r_tid, %r_warp, %r_lane, %r_bx, %r_by;",
            "    .reg .u32 %r_M, %r_N, %r_K, %r_n, %r_m0, %r_m1, %r_m2, %r_m3;",
            "    .reg .u32 %r_kbase, %r_kidx, %r_grp, %r_ngrp, %r_halfK;",
            "    .reg .u32 %r_w0, %r_w1, %r_nib, %tmp_u0, %r_lo, %r_hi;",
            "    .reg .u64 %rd_x, %rd_w, %rd_sc, %rd_y, %rd_wrow, %rd_scrow;",
            "    .reg .u64 %rd_tmp, %rd_wptr, %rd_scptr, %rd_yptr, %rd_kbytes;",
            "    .reg .f32 %f_sc, %f_w0, %f_w1, %f_xa, %f_xb, %f_sh;",
            "    .reg .f32 %cb_l0_<8>, %cb_l1_<4>, %cb_l2_<2>;",
        ]
    )
    for bi in range(bt):
        lines.append(
            f"    .reg .u64 %rd_xrow{bi}, %rd_xp{bi};"
        )
        lines.append(
            f"    .reg .b32 %r_x{bi}_0, %r_x{bi}_1, %r_x{bi}_2, %r_x{bi}_3;"
        )
        lines.append(f"    .reg .f32 %f_acc{bi}, %f_ld{bi};")

    lines.extend(
        [
            "",
            "    mov.u32 %r_tid, %tid.x;",
            "    shr.u32 %r_warp, %r_tid, 5;",
            "    and.b32 %r_lane, %r_tid, 31;",
            "    mov.u32 %r_bx, %ctaid.x;",
            "    mov.u32 %r_by, %ctaid.y;",
            "    ld.param.u32 %r_M, [p_M];",
            "    ld.param.u32 %r_N, [p_N];",
            "    ld.param.u32 %r_K, [p_K];",
            "",
            "    shl.b32 %r_n, %r_bx, 2;",
            "    add.u32 %r_n, %r_n, %r_warp;",
            "    setp.ge.u32 %p_oob, %r_n, %r_N;",
            "    @%p_oob bra DONE;",
            "",
            f"    mul.lo.u32 %r_m0, %r_by, {bt};",
            "    setp.ge.u32 %p_oob, %r_m0, %r_M;",
            "    @%p_oob bra DONE;",
        ]
    )

    lines.extend(
        [
            "    ld.param.u64 %rd_x, [p_x];",
            "    ld.param.u64 %rd_w, [p_w];",
            "    ld.param.u64 %rd_sc, [p_sc];",
            "    ld.param.u64 %rd_y, [p_y];",
            "",
            "    shr.u32 %r_halfK, %r_K, 1;",
            f"    shr.u32 %r_ngrp, %r_K, {gshift};",
            "    mul.wide.u32 %rd_tmp, %r_n, %r_halfK;",
            "    add.u64 %rd_wrow, %rd_w, %rd_tmp;",
            "    mul.wide.u32 %rd_tmp, %r_n, %r_ngrp;",
            f"    shl.b64 %rd_tmp, %rd_tmp, {1 if eff_sd == 'bfloat16' else 2};",
            "    add.u64 %rd_scrow, %rd_sc, %rd_tmp;",
        ]
    )

    if bt == 1:
        lines.extend(
            [
                "    mul.wide.u32 %rd_tmp, %r_m0, %r_K;",
                "    shl.b64 %rd_tmp, %rd_tmp, 1;",
                "    add.u64 %rd_xrow0, %rd_x, %rd_tmp;",
                "    mov.f32 %f_acc0, 0f00000000;",
            ]
        )
    else:
        for bi in range(bt):
            if bi == 0:
                lines.append("    setp.lt.u32 %p_m0, %r_m0, %r_M;")
                lines.append("    mul.wide.u32 %rd_tmp, %r_m0, %r_K;")
            else:
                lines.append(f"    add.u32 %r_m{bi}, %r_m0, {bi};")
                lines.append(f"    setp.lt.u32 %p_m{bi}, %r_m{bi}, %r_M;")
                lines.append(f"    mul.wide.u32 %rd_tmp, %r_m{bi}, %r_K;")
            lines.append("    shl.b64 %rd_tmp, %rd_tmp, 1;")
            lines.append(f"    add.u64 %rd_xrow{bi}, %rd_x, %rd_tmp;")
            lines.append(f"    mov.f32 %f_acc{bi}, 0f00000000;")

    lines.extend(
        [
            "",
            "    mov.u32 %r_kbase, 0;",
            "K_LOOP:",
            "    shl.b32 %r_kidx, %r_lane, 4;",
            "    add.u32 %r_kidx, %r_kbase, %r_kidx;",
            "    setp.lt.u32 %p_in, %r_kidx, %r_K;",
            "    @!%p_in bra NEXT_K;",
            "",
            "    // Load 8 packed weight bytes = 16 4-bit weights (all in the same quant group)",
            "    shr.u32 %tmp_u0, %r_kidx, 1;",
            "    cvt.u64.u32 %rd_tmp, %tmp_u0;",
            "    add.u64 %rd_wptr, %rd_wrow, %rd_tmp;",
            "    ld.global.v2.b32 {%r_w0, %r_w1}, [%rd_wptr];",
            "",
            "    // Load group scale",
            f"    shr.u32 %r_grp, %r_kidx, {gshift};",
            f"    mul.wide.u32 %rd_tmp, %r_grp, {2 if eff_sd == 'bfloat16' else 4};",
            "    add.u64 %rd_scptr, %rd_scrow, %rd_tmp;",
        ]
    )
    if eff_sd == "bfloat16":
        lines.append("    ld.global.u16 %h_sc, [%rd_scptr];")
        lines.append("    cvt.f32.bf16 %f_sc, %h_sc;")
    else:
        lines.append("    ld.global.f32 %f_sc, [%rd_scptr];")

    for bi in range(bt):
        lines.append(f"    mov.f32 %f_ld{bi}, 0f00000000;")

    lines.append("    mul.wide.u32 %rd_kbytes, %r_kidx, 2;")

    # Emit two 8-element halves: half 0 from %r_w0 (offset 0), half 1 from %r_w1 (offset 16 B)
    for half_idx, wreg in enumerate(("%r_w0", "%r_w1")):
        byte_off = half_idx * 16
        for bi in range(bt):
            if byte_off == 0:
                lines.append(f"    add.u64 %rd_xp{bi}, %rd_xrow{bi}, %rd_kbytes;")
            else:
                lines.append(f"    add.u64 %rd_xp{bi}, %rd_xp{bi}, 16;")
            if bt > 1:
                lines.append(f"    mov.b32 %r_x{bi}_0, 0;")
                lines.append(f"    mov.b32 %r_x{bi}_1, 0;")
                lines.append(f"    mov.b32 %r_x{bi}_2, 0;")
                lines.append(f"    mov.b32 %r_x{bi}_3, 0;")
            pred = "" if bt == 1 else f"@%p_m{bi} "
            lines.append(
                f"    {pred}ld.global.v4.b32 {{%r_x{bi}_0, %r_x{bi}_1, %r_x{bi}_2, %r_x{bi}_3}}, [%rd_xp{bi}];"
            )
        for pair_idx in range(4):
            if pair_idx > 0:
                lines.append(f"    shr.u32 {wreg}, {wreg}, 4;")
            lines.append(f"    and.b32 %r_nib, {wreg}, 15;")
            emit_ptx_decode16(lines, cb, "%r_nib", "%f_w0", prefix="cb")
            lines.append(f"    shr.u32 {wreg}, {wreg}, 4;")
            lines.append(f"    and.b32 %r_nib, {wreg}, 15;")
            emit_ptx_decode16(lines, cb, "%r_nib", "%f_w1", prefix="cb")
            for bi in range(bt):
                xreg = f"%r_x{bi}_{pair_idx}"
                lines.append(f"    shl.b32 %r_lo, {xreg}, 16;")
                lines.append(f"    and.b32 %r_hi, {xreg}, 0xFFFF0000;")
                lines.append("    mov.b32 %f_xa, %r_lo;")
                lines.append("    mov.b32 %f_xb, %r_hi;")
                lines.append(f"    fma.rn.f32 %f_ld{bi}, %f_xa, %f_w0, %f_ld{bi};")
                lines.append(f"    fma.rn.f32 %f_ld{bi}, %f_xb, %f_w1, %f_ld{bi};")

    for bi in range(bt):
        lines.append(f"    fma.rn.f32 %f_acc{bi}, %f_ld{bi}, %f_sc, %f_acc{bi};")

    lines.extend(
        [
            "",
            "NEXT_K:",
            "    add.u32 %r_kbase, %r_kbase, 512;",
            "    setp.lt.u32 %p_loop, %r_kbase, %r_K;",
            "    @%p_loop bra K_LOOP;",
            "",
            "    // Deterministic warp butterfly reduction",
        ]
    )
    for bi in range(bt):
        lines.extend(emit_warp_reduce_sum(f"%f_acc{bi}", "%f_sh", indent="    "))

    lines.extend(
        [
            "    setp.eq.u32 %p_l0, %r_lane, 0;",
            "    @!%p_l0 bra DONE;",
        ]
    )
    for bi in range(bt):
        m_reg = "%r_m0" if bi == 0 else f"%r_m{bi}"
        if bt == 1:
            lines.append(f"    mul.wide.u32 %rd_tmp, {m_reg}, %r_N;")
            lines.append("    cvt.u64.u32 %rd_yptr, %r_n;")
            lines.append("    add.u64 %rd_tmp, %rd_tmp, %rd_yptr;")
            lines.append("    shl.b64 %rd_tmp, %rd_tmp, 1;")
            lines.append("    add.u64 %rd_yptr, %rd_y, %rd_tmp;")
            lines.append(f"    cvt.rn.bf16.f32 %h_out, %f_acc{bi};")
            lines.append("    st.global.u16 [%rd_yptr], %h_out;")
        else:
            lines.append(f"    @!%p_m{bi} bra SKIP_ST_{bi};")
            lines.append(f"    mul.wide.u32 %rd_tmp, {m_reg}, %r_N;")
            lines.append("    cvt.u64.u32 %rd_yptr, %r_n;")
            lines.append("    add.u64 %rd_tmp, %rd_tmp, %rd_yptr;")
            lines.append("    shl.b64 %rd_tmp, %rd_tmp, 1;")
            lines.append("    add.u64 %rd_yptr, %rd_y, %rd_tmp;")
            lines.append(f"    cvt.rn.bf16.f32 %h_out, %f_acc{bi};")
            lines.append("    st.global.u16 [%rd_yptr], %h_out;")
            lines.append(f"SKIP_ST_{bi}:")

    lines.extend(
        [
            "DONE:",
            "    ret;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def _get_w4a16_kernel(
    target: str,
    group_size: int,
    fmt: str,
    scale_dtype: str,
    b_tile: int,
) -> NativeKernel:
    sd_tag = "bf16" if scale_dtype == "bfloat16" else "f32"
    kname = f"sleek_w4a16_linear_{fmt}_g{group_size}_{sd_tag}_bt{b_tile}"

    def _compile() -> bytes:
        ptx = w4a16_linear_ptx(
            target, group_size=group_size, fmt=fmt, scale_dtype=scale_dtype, b_tile=b_tile
        )
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False)
        return cubin

    return get_native_kernel(
        "quant_w4a16",
        (target, int(group_size), fmt, scale_dtype, int(b_tile)),
        kname,
        _compile,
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
    stream: int | None = None,
):
    """Pure-PTX 8.8 zero-spill W4A16 weight-only decode linear: ``out = x @ dequant(w_packed, w_scales).T``.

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

    out_shape = (*out_prefix, N)
    if out is None:
        out = alloc_like(x_bf16, out_shape, dtype="bfloat16")
    else:
        if tuple(int(v) for v in out.shape) != out_shape:
            raise ValueError(f"w4a16_linear: out shape {tuple(out.shape)} != expected {out_shape}")
        if not getattr(out, "is_cuda", False):
            raise TypeError("w4a16_linear: out must live on CUDA")
        if hasattr(out, "is_contiguous") and not out.is_contiguous():
            raise ValueError("w4a16_linear: out must be contiguous")
        if dtype_name(out) != "bfloat16":
            raise TypeError(f"w4a16_linear: out must be bfloat16, got {dtype_name(out)}")

    if M == 0 or N == 0:
        return out

    b_tile = 1 if M == 1 else 4
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=x_bf16, stream=stream)
    nk = _get_w4a16_kernel(eff_target, gs, eff_fmt, sc_dt, b_tile)
    nk.launch(
        grid=((N + 3) // 4, (M + b_tile - 1) // b_tile, 1),
        block=(128, 1, 1),
        args=[x_bf16, w_packed_u8, w_scales, out, int(M), int(N), int(K)],
        stream=eff_stream,
    )
    return out


__all__ = [
    "E2M1_CODEBOOK",
    "NF4_CODEBOOK",
    "NVFP4_CODEBOOK",
    "bf16_u16_to_f32",
    "f32_to_bf16_u16",
    "supports_hw_bf16_sr",
    "lowbias32_np",
    "sr_f32_to_bf16_u16_np",
    "emit_ptx_lowbias32",
    "emit_ptx_decode16",
    "emit_ptx_bracket16",
    "emit_ptx_bf16_round",
    "emit_ptx_load_elem",
    "emit_ptx_store_param",
    "pack_w4_groupwise",
    "dequantize_w4_groupwise",
    "w4a16_linear_ptx",
    "w4a16_linear",
]
