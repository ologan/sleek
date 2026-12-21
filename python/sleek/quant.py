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

import numpy as np

from ._dtype import bf16_u16_to_f32, f32_to_bf16_u16
from .ptx import f32_hex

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


def supports_hw_bf16_sr(target: str) -> bool:
    """Return True iff ``target`` assembles native PTX ``cvt.rs.bf16x2.f32`` hardware stochastic rounding.

    Under ``ptxas 13.5``, ``cvt.rs.bf16x2.f32`` assembles ONLY on arch-specific datacenter Blackwell
    targets ``sm_100a`` and ``sm_103a``. Portable family targets (``sm_100f``, ``sm_103f``) and
    workstation Blackwell targets (``sm_120a``, ``sm_121a``) emit exact IEEE-safe software bit-add
    stochastic rounding instead.
    """
    return str(target).strip().lower() in ("sm_100a", "sm_103a")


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


__all__ = [
    "NF4_CODEBOOK",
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
]
