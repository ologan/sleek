# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Exact-proof FP32 online-softmax replay interpreter and proven-exact probe families.

Zero PyTorch imports. Uses ``ctypes`` ``libm.fmaf`` for exact single-rounded IEEE FP32 FMA,
explicit round-to-nearest-even FP32 arithmetic, pluggable (or device-replayed) ``ex2.approx.ftz.f32``
and ``lg2.approx.ftz.f32``, and a built-in exactness prover that refuses any probe whose
``Q @ K`` or ``O * rho + P @ V`` accumulation cannot be proved exact in any MMA reduction order.
"""
from __future__ import annotations

import ctypes
from fractions import Fraction
import math
import struct
from typing import Callable

import numpy as np

from .._core.softmax_order import (
    DEFAULT_SOFTMAX_ORDER,
    EX2_EMU_CLAMP01_HEX,
    EX2_EMU_COEFFS_HEX,
    EX2_EMU_DEG3_01_COEFFS_HEX,
    EX2_EMU_DEG3_COEFFS_HEX,
    EX2_EMU_FLOOR01_BIAS_HEX,
    EX2_EMU_FLOOR_HEX,
    EX2_EMU_MAGIC_BIAS_HEX,
    LN2_F32,
    LOG2_E_F32,
    RESCALE_SKIP_DELTA,
    THRESHOLD_RESCALE_DELTA,
    SoftmaxOrder,
    is_ex2_emu_col,
)
from .probes import bf16_bits_u16, bf16_u16_to_f32

# Exact single-rounded FP32 FMA from system libm (POSIX / glibc).
_LIBM = ctypes.CDLL("libm.so.6")
_LIBM.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
_LIBM.fmaf.restype = ctypes.c_float


class ExactnessProofError(ValueError):
    """Raised when a probe's Q@K or O*rho + P@V accumulation cannot be proved exact in any order."""


def fmaf32(a: float | np.floating, b: float | np.floating, c: float | np.floating) -> np.float32:
    """Exact single-rounded IEEE-754 binary32 fused multiply-add ``fma.rn.f32(a, b, c)``."""
    return np.float32(_LIBM.fmaf(ctypes.c_float(float(np.float32(a))),
                                 ctypes.c_float(float(np.float32(b))),
                                 ctypes.c_float(float(np.float32(c)))))


def add_rn_f32(a: float | np.floating, b: float | np.floating) -> np.float32:
    return np.float32(np.float32(a) + np.float32(b))


def sub_rn_f32(a: float | np.floating, b: float | np.floating) -> np.float32:
    return np.float32(np.float32(a) - np.float32(b))


def mul_rn_f32(a: float | np.floating, b: float | np.floating) -> np.float32:
    return np.float32(np.float32(a) * np.float32(b))


def rcp_rn_f32(a: float | np.floating) -> np.float32:
    return np.float32(np.float32(1.0) / np.float32(a))


def div_rn_f32(a: float | np.floating, b: float | np.floating) -> np.float32:
    return np.float32(np.float32(a) / np.float32(b))


def fmax_f32(a: float | np.floating, b: float | np.floating) -> np.float32:
    fa, fb = float(np.float32(a)), float(np.float32(b))
    if math.isnan(fa):
        return np.float32(fb)
    if math.isnan(fb):
        return np.float32(fa)
    return np.float32(fa if fa >= fb else fb)


def round_bf16_f32(x: np.ndarray | float | np.floating) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    return bf16_u16_to_f32(bf16_bits_u16(arr))


def round_f16_f32(x: np.ndarray | float | np.floating) -> np.ndarray:
    return np.asarray(x, dtype=np.float16).astype(np.float32)


def exp2_ieee_f32(x: np.ndarray) -> np.ndarray:
    """Correctly rounded FP32 2^x (with FTZ on subnormals, for exp sensitivity testing)."""
    a = np.asarray(x, dtype=np.float32)
    out = np.empty_like(a, dtype=np.float32)
    flat_in = a.reshape(-1)
    flat_out = out.reshape(-1)
    for i, v in enumerate(flat_in):
        fv = float(v)
        if fv < -126.0:
            flat_out[i] = np.float32(0.0)
        elif fv >= 128.0:
            flat_out[i] = np.float32(math.inf)
        else:
            r = np.float32(math.ldexp(1.0, int(fv)) if fv.is_integer() else (2.0 ** fv))
            # Flush subnormal outputs to +0.0 (FTZ)
            if abs(float(r)) < float(np.float32(2.0 ** -126)):
                r = np.float32(0.0)
            flat_out[i] = r
    return out


_EX2_EMU_MAGIC_BIAS = np.float32(struct.unpack("<f", struct.pack("<I", int(EX2_EMU_MAGIC_BIAS_HEX, 16)))[0])
_EX2_EMU_FLOOR = np.float32(struct.unpack("<f", struct.pack("<I", int(EX2_EMU_FLOOR_HEX, 16)))[0])
_EX2_EMU_C0, _EX2_EMU_C1, _EX2_EMU_C2, _EX2_EMU_C3, _EX2_EMU_C4 = (
    np.float32(struct.unpack("<f", struct.pack("<I", int(h, 16)))[0])
    for h in EX2_EMU_COEFFS_HEX
)
_EX2_EMU_D0, _EX2_EMU_D1, _EX2_EMU_D2, _EX2_EMU_D3 = (
    np.float32(struct.unpack("<f", struct.pack("<I", int(h, 16)))[0])
    for h in EX2_EMU_DEG3_COEFFS_HEX
)
_EX2_EMU_FLOOR01_BIAS = np.float32(struct.unpack("<f", struct.pack("<I", int(EX2_EMU_FLOOR01_BIAS_HEX, 16)))[0])
_EX2_EMU_CLAMP01 = np.float32(struct.unpack("<f", struct.pack("<I", int(EX2_EMU_CLAMP01_HEX, 16)))[0])
_EX2_EMU_F0, _EX2_EMU_F1, _EX2_EMU_F2, _EX2_EMU_F3 = (
    np.float32(struct.unpack("<f", struct.pack("<I", int(h, 16)))[0])
    for h in EX2_EMU_DEG3_01_COEFFS_HEX
)


def _ftz_f32(x: np.float32) -> np.float32:
    """Flush FP32 subnormal to signed zero, matching PTX ``.ftz`` operand/result semantics."""
    u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    if (u & 0x7F800000) == 0 and (u & 0x007FFFFF) != 0:
        u &= 0x80000000
        return np.float32(struct.unpack("<f", struct.pack("<I", u))[0])
    return np.float32(x)


def ex2_emu_f32x2_f32(x: np.ndarray | float | np.floating) -> np.ndarray:
    """Exact bit-for-bit FP32 replay of ``_ex2_emu_f32x2`` (packed f32x2 deg-3 c0-pinned minimax).

    Matches the inline PTX ``add/sub/fma/mul.rn.ftz.f32x2`` sequence in ``softmax_order.py`` bit-for-bit:
      - Exact ``+0.0`` (``0x00000000``) for all ``x < -126.0`` (including ``-inf``).
      - Exact ``NaN`` propagation for ``NaN`` inputs.
      - Exact ``2^n`` for integer ``n in [-126, 127]`` (including ``2^0 == 1.0``).
      - Max relative error ``1.023e-4 <= 1.2e-4`` across ``[-126.0, +127.0]``.
    """
    a = np.asarray(x, dtype=np.float32)
    out = np.empty_like(a, dtype=np.float32)
    flat_in = a.reshape(-1)
    flat_out = out.reshape(-1)
    floor_v = float(_EX2_EMU_FLOOR)
    with np.errstate(all="ignore"):
        for i, v in enumerate(flat_in):
            fv = float(v)
            if fv < floor_v:
                flat_out[i] = np.float32(0.0)
            else:
                xf = _ftz_f32(v)
                z = _ftz_f32(add_rn_f32(xf, _EX2_EMU_MAGIC_BIAS))
                nf = _ftz_f32(sub_rn_f32(z, _EX2_EMU_MAGIC_BIAS))
                f = _ftz_f32(sub_rn_f32(xf, nf))
                p = _ftz_f32(fmaf32(_EX2_EMU_D3, f, _EX2_EMU_D2))
                p = _ftz_f32(fmaf32(p, f, _EX2_EMU_D1))
                p = _ftz_f32(fmaf32(p, f, _EX2_EMU_D0))
                z_u32 = struct.unpack("<I", struct.pack("<f", float(z)))[0]
                s_u32 = (z_u32 << 23) & 0xFFFFFFFF
                sc = _ftz_f32(np.float32(struct.unpack("<f", struct.pack("<I", s_u32))[0]))
                flat_out[i] = _ftz_f32(mul_rn_f32(p, sc))
    return out


def ex2_emu_f32x2_fast_f32(x: np.ndarray | float | np.floating) -> np.ndarray:
    """Exact bit-for-bit FP32 replay of ``_ex2_emu_f32x2_fast`` ([0, 1) add.rm.ftz.f32x2 +
    sub.rn.ftz.f32x2 + endpoint-pinned Remez cubic Horner + shl.b32/add.s32 exponent shift).

    Matches the inline PTX sequence in ``softmax_order.py`` bit-for-bit:
      - Zero ``setp``, zero ``selp``, zero ``FMUL2``.
      - Exact ``+0.0`` (``0x00000000``) for all ``x <= -127.0`` (including ``-inf``).
      - Exact ``NaN`` propagation via ``max.NaN.f32``.
      - Exact ``2^n`` for integer ``n in [-126, 127]`` (including ``2^0 == 1.0``).
      - Max relative error ``1.031e-4 <= 1.2e-4`` across ``[-126.0, +127.0]``.
    """
    a = np.asarray(x, dtype=np.float32)
    out = np.empty_like(a, dtype=np.float32)
    flat_in = a.reshape(-1)
    flat_out = out.reshape(-1)
    clamp_v = float(_EX2_EMU_CLAMP01)
    bias_f = float(_EX2_EMU_FLOOR01_BIAS)
    with np.errstate(all="ignore"):
        for i, v in enumerate(flat_in):
            fv = float(v)
            if math.isnan(fv):
                flat_out[i] = np.float32(math.nan)
                continue
            xc = _ftz_f32(np.float32(fv if fv >= clamp_v else clamp_v))
            # add.rm.ftz.f32(xc, 1.5 * 2^23): exact floor(xc) + 1.5 * 2^23 for finite xc in [-127, 2^22]
            nf_int = math.floor(float(xc))
            z = _ftz_f32(np.float32(bias_f + nf_int))
            nf = _ftz_f32(sub_rn_f32(z, _EX2_EMU_FLOOR01_BIAS))
            fr = _ftz_f32(sub_rn_f32(xc, nf))
            p = _ftz_f32(fmaf32(_EX2_EMU_F3, fr, _EX2_EMU_F2))
            p = _ftz_f32(fmaf32(p, fr, _EX2_EMU_F1))
            p = _ftz_f32(fmaf32(p, fr, _EX2_EMU_F0))
            z_u32 = struct.unpack("<I", struct.pack("<f", float(z)))[0]
            p_u32 = struct.unpack("<I", struct.pack("<f", float(p)))[0]
            r_u32 = (p_u32 + ((z_u32 << 23) & 0xFFFFFFFF)) & 0xFFFFFFFF
            flat_out[i] = np.float32(struct.unpack("<f", struct.pack("<I", r_u32))[0])
    return out


def ex2_emu_f32(x: np.ndarray | float | np.floating) -> np.ndarray:
    """Exact bit-for-bit FP32 replay of ``_ex2_emu`` (degree-4 c0-pinned minimax on [-0.5, +0.5]).

    Matches the inline PTX sequence in ``softmax_order.py`` bit-for-bit:
      - Exact ``+0.0`` (``0x00000000``) for all ``x < -126.0`` (including ``-inf``).
      - Exact ``NaN`` propagation for ``NaN`` inputs.
      - Exact ``2^n`` for integer ``n in [-126, 127]`` (including ``2^0 == 1.0``).
      - Max relative error ``2.873e-6 <= 5e-6`` across ``[-126.0, +127.0]``.
    """
    a = np.asarray(x, dtype=np.float32)
    out = np.empty_like(a, dtype=np.float32)
    flat_in = a.reshape(-1)
    flat_out = out.reshape(-1)
    floor_v = float(_EX2_EMU_FLOOR)
    with np.errstate(all="ignore"):
        for i, v in enumerate(flat_in):
            fv = float(v)
            if fv < floor_v:
                flat_out[i] = np.float32(0.0)
            else:
                z = add_rn_f32(v, _EX2_EMU_MAGIC_BIAS)
                nf = sub_rn_f32(z, _EX2_EMU_MAGIC_BIAS)
                f = sub_rn_f32(v, nf)
                p = fmaf32(_EX2_EMU_C4, f, _EX2_EMU_C3)
                p = fmaf32(p, f, _EX2_EMU_C2)
                p = fmaf32(p, f, _EX2_EMU_C1)
                p = fmaf32(p, f, _EX2_EMU_C0)
                z_u32 = struct.unpack("<I", struct.pack("<f", float(z)))[0]
                s_u32 = (z_u32 << 23) & 0xFFFFFFFF
                sc = np.float32(struct.unpack("<f", struct.pack("<I", s_u32))[0])
                flat_out[i] = mul_rn_f32(p, sc)
    return out


def _eval_block_ex2(
    args: np.ndarray,
    order: SoftmaxOrder,
    ex2_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Evaluate block exp2 according to ``order.exp`` (hardware vs mixed FMA-emulated lanes)."""
    if order.exp == "hardware":
        return ex2_fn(args).astype(np.float32)
    bc = len(args)
    emu_mask = np.array([is_ex2_emu_col(order.exp, c, block=bc) for c in range(bc)], dtype=bool)
    u = np.empty(bc, dtype=np.float32)
    if np.any(~emu_mask):
        u[~emu_mask] = ex2_fn(args[~emu_mask]).astype(np.float32)
    if np.any(emu_mask):
        if order.exp == "fma_emu_f32x2_fast":
            u[emu_mask] = ex2_emu_f32x2_fast_f32(args[emu_mask])
        elif order.exp in ("fma_emu_f32x2", "fma_emu_f32x2_25"):
            u[emu_mask] = ex2_emu_f32x2_f32(args[emu_mask])
        else:
            u[emu_mask] = ex2_emu_f32(args[emu_mask])
    return u


def log2_ieee_f32(x: np.ndarray) -> np.ndarray:
    """Correctly rounded FP32 log2(x) (for exp/log sensitivity testing)."""
    a = np.asarray(x, dtype=np.float32)
    out = np.empty_like(a, dtype=np.float32)
    flat_in = a.reshape(-1)
    flat_out = out.reshape(-1)
    for i, v in enumerate(flat_in):
        fv = float(v)
        if fv <= 0.0:
            flat_out[i] = np.float32(-math.inf if fv == 0.0 else math.nan)
        else:
            flat_out[i] = np.float32(math.log2(fv))
    return out


# ---------------------------------------------------------------------------
# Exactness prover — exact IEEE-754 binary32 bit math
# ---------------------------------------------------------------------------
def _f32_to_int_exp_vec(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact IEEE-754 binary32 decomposition into ``(signed_mantissa_i64, exp_i64, nonzero_mask)``
    such that ``arr == signed_mantissa * 2**exp`` with zero rounding and zero ``Fraction`` overhead.
    Raises ``ExactnessProofError`` if any value is non-finite.
    """
    a = np.asarray(arr, dtype=np.float32)
    u = a.view(np.uint32)
    exp_bits = ((u >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int64)
    if np.any(exp_bits == 255):
        raise ExactnessProofError("non-finite value in exactness proof")
    frac = (u & np.uint32(0x7FFFFF)).astype(np.int64)
    sign = np.where((u >> np.uint32(31)) != 0, np.int64(-1), np.int64(1))
    is_zero = (exp_bits == 0) & (frac == 0)
    is_sub = (exp_bits == 0) & (frac != 0)
    mant = np.where(is_zero, np.int64(0), np.where(is_sub, frac, (np.int64(1) << 23) | frac))
    exp = np.where(is_zero, np.int64(0), np.where(is_sub, np.int64(-149), exp_bits - np.int64(150)))
    # Strip trailing zeros from nonzero mantissas to get minimal dyadic exponent e (odd * 2^e)
    nz = ~is_zero
    if np.any(nz):
        m_nz = mant[nz]
        # Trailing-zero count via lowest set bit (m & -m)
        lsb = m_nz & -m_nz
        # bit_length of power of 2: fast exact log2 via float64 exponent or bit shifts (<= 23 bits)
        tz = np.zeros_like(m_nz)
        tmp = lsb.copy()
        for sh in (16, 8, 4, 2, 1):
            hi = (tmp >> sh) != 0
            tz += np.where(hi, sh, 0)
            tmp = np.where(hi, tmp >> sh, tmp)
        mant[nz] = m_nz >> tz
        exp[nz] = exp[nz] + tz
    return sign * mant, exp, nz


def prove_sum_order_exact(
    init: float,
    terms: np.ndarray | list[float],
    *,
    context: str = "",
) -> tuple[np.float32, int, int]:
    """Prove that ``init + sum(terms)`` is exact in FP32 in ANY summation order.

    Condition (Plan Review §2.1):
      Every finite nonzero element in ``{init} U terms`` is an integer multiple of a single
      power of two ``q = 2^e_min``, and ``(|init| + sum(|t|)) / q <= 2^24``.

    Returns ``(exact_sum_f32, max_abs_units, e_min)``.
    Raises ``ExactnessProofError`` if the bound is violated or any value is non-finite.
    """
    arr = np.empty(len(terms) + 1, dtype=np.float32)
    arr[0] = np.float32(init)
    if len(terms):
        arr[1:] = np.asarray(terms, dtype=np.float32)
    try:
        sm, exps, nz = _f32_to_int_exp_vec(arr)
    except ExactnessProofError as exc:
        raise ExactnessProofError(f"{context}: {exc}") from None
    if not np.any(nz):
        return np.float32(0.0), 0, 0
    sm_nz = sm[nz]
    e_nz = exps[nz]
    e_min = int(e_nz.min())
    shifts = e_nz - e_min
    if int(shifts.max()) > 24:
        raise ExactnessProofError(
            f"{context}: exponent spread {int(shifts.max())} > 24 exceeds FP32 exactness bound"
        )
    # Exact Python-int sum (no int64 overflow possible since shift <= 24 and |sm| < 2^24)
    units = sm_nz << shifts
    abs_units = int(np.abs(units).sum())
    if abs_units > (1 << 24):
        raise ExactnessProofError(
            f"{context}: cannot prove order-independent FP32 exactness: "
            f"|init| + sum|terms| = {abs_units} * 2^{e_min} > 2^24 * 2^{e_min}"
        )
    signed_units = int(units.sum())
    exact_val = math.ldexp(float(signed_units), e_min)
    res = np.float32(exact_val)
    if not math.isfinite(float(res)):
        raise ExactnessProofError(f"{context}: exact sum {signed_units}*2^{e_min} overflowed FP32")
    # Confirm res represents signed_units * 2^e_min with 0 rounding (no subnormal underflow loss)
    if signed_units != 0:
        r_sm, r_e, _ = _f32_to_int_exp_vec(np.array([res], dtype=np.float32))
        s_diff = int(r_e[0]) - e_min
        if s_diff < 0 or (int(r_sm[0]) << s_diff) != signed_units:
            raise ExactnessProofError(f"{context}: exact sum {signed_units}*2^{e_min} lost precision in FP32 subnormal")
    return res, abs_units, e_min


def prove_batch_sum_order_exact(
    init_vec: np.ndarray,
    terms_2d: np.ndarray,
    *,
    context: str = "",
) -> tuple[np.ndarray, int]:
    """Vectorized exactness proof over ``M`` independent sums ``init_vec[i] + sum_j terms_2d[i, j]``.

    ``init_vec`` has shape ``(M,)`` and ``terms_2d`` has shape ``(M, K)`` (both FP32).
    Mathematically identical to calling ``prove_sum_order_exact`` on each row ``i``,
    raising ``ExactnessProofError`` on the first row that violates the ``<= 2^24 * q`` bound.
    Returns ``(exact_sums_f32, max_abs_units)``.
    """
    M = init_vec.shape[0]
    mat = np.empty((M, terms_2d.shape[1] + 1), dtype=np.float32)
    mat[:, 0] = init_vec
    mat[:, 1:] = terms_2d
    try:
        sm, exps, nz = _f32_to_int_exp_vec(mat)
    except ExactnessProofError as exc:
        raise ExactnessProofError(f"{context}: {exc}") from None
    any_nz = np.any(nz, axis=1)
    out = np.zeros(M, dtype=np.float32)
    if not np.any(any_nz):
        return out, 0
    # Mask zero entries' exponents to +infinity sentinel before taking per-row min
    exps_masked = np.where(nz, exps, np.int64(10**9))
    e_min = exps_masked.min(axis=1)  # (M,)
    shifts = np.where(nz, exps - e_min[:, None], np.int64(0))
    bad_spread = any_nz & (shifts.max(axis=1) > 24)
    if np.any(bad_spread):
        bi = int(np.flatnonzero(bad_spread)[0])
        raise ExactnessProofError(
            f"{context}[row={bi}]: exponent spread {int(shifts[bi].max())} > 24 exceeds FP32 exactness bound"
        )
    units = np.where(nz, sm << shifts, np.int64(0))
    abs_units = np.abs(units).sum(axis=1)
    bad_mag = any_nz & (abs_units > (1 << 24))
    if np.any(bad_mag):
        bi = int(np.flatnonzero(bad_mag)[0])
        raise ExactnessProofError(
            f"{context}[row={bi}]: |init| + sum|terms| = {int(abs_units[bi])} * 2^{int(e_min[bi])} > 2^24 * q"
        )
    signed_units = units.sum(axis=1)
    active = np.flatnonzero(any_nz)
    res_vals = np.ldexp(signed_units[active].astype(np.float64), e_min[active]).astype(np.float32)
    if not np.all(np.isfinite(res_vals)):
        raise ExactnessProofError(f"{context}: exact sum overflowed FP32")
    # Confirm exact representation (no subnormal underflow loss)
    nz_res = signed_units[active] != 0
    if np.any(nz_res):
        r_sm, r_e, _ = _f32_to_int_exp_vec(res_vals[nz_res])
        s_diff = r_e - e_min[active][nz_res]
        if np.any(s_diff < 0) or not np.array_equal(r_sm << np.maximum(s_diff, 0), signed_units[active][nz_res]):
            raise ExactnessProofError(f"{context}: exact sum lost precision in FP32 subnormal")
    out[active] = res_vals
    return out, int(abs_units[active].max())


def prove_dot_exact(a_row: np.ndarray, b_row: np.ndarray, *, context: str = "") -> tuple[np.float32, int, int]:
    """Prove exactness of an inner product ``sum_k a_row[k] * b_row[k]`` in FP32."""
    a32 = np.asarray(a_row, dtype=np.float32)
    b32 = np.asarray(b_row, dtype=np.float32)
    # Exactness of each product: check in float64 (53-bit mantissa >> 2*24=48) vs float32
    p64 = a32.astype(np.float64) * b32.astype(np.float64)
    p32 = (a32 * b32).astype(np.float32)
    if not (np.all(np.isfinite(p32)) and np.array_equal(p32.astype(np.float64), p64)):
        raise ExactnessProofError(f"{context}: elementwise product is not exact in FP32")
    return prove_sum_order_exact(0.0, p32, context=context)


# ---------------------------------------------------------------------------
# Row-softmax step & full attention replay obeying SoftmaxOrder verbatim
# ---------------------------------------------------------------------------
def _row_sum_f32(u: np.ndarray, row_sum: str) -> np.float32:
    bc = len(u)
    if row_sum == "f32x2_quad":
        assert bc % 8 == 0
        a0, a1 = np.float32(u[0]), np.float32(u[1])
        b0, b1 = np.float32(u[2]), np.float32(u[3])
        c0, c1 = np.float32(u[4]), np.float32(u[5])
        d0, d1 = np.float32(u[6]), np.float32(u[7])
        for g in range(1, bc // 8):
            a0, a1 = add_rn_f32(a0, u[g * 8 + 0]), add_rn_f32(a1, u[g * 8 + 1])
            b0, b1 = add_rn_f32(b0, u[g * 8 + 2]), add_rn_f32(b1, u[g * 8 + 3])
            c0, c1 = add_rn_f32(c0, u[g * 8 + 4]), add_rn_f32(c1, u[g * 8 + 5])
            d0, d1 = add_rn_f32(d0, u[g * 8 + 6]), add_rn_f32(d1, u[g * 8 + 7])
        a0, a1 = add_rn_f32(a0, c0), add_rn_f32(a1, c1)
        b0, b1 = add_rn_f32(b0, d0), add_rn_f32(b1, d1)
        a0, a1 = add_rn_f32(a0, b0), add_rn_f32(a1, b1)
        return add_rn_f32(a0, a1)
    if row_sum == "thread_chain+quad":
        assert bc % 8 == 0
        q0 = np.float32(0.0)
        q1 = np.float32(0.0)
        q2 = np.float32(0.0)
        q3 = np.float32(0.0)
        for g in range(bc // 8):
            q0 = add_rn_f32(add_rn_f32(q0, u[g * 8 + 0]), u[g * 8 + 1])
            q1 = add_rn_f32(add_rn_f32(q1, u[g * 8 + 2]), u[g * 8 + 3])
            q2 = add_rn_f32(add_rn_f32(q2, u[g * 8 + 4]), u[g * 8 + 5])
            q3 = add_rn_f32(add_rn_f32(q3, u[g * 8 + 6]), u[g * 8 + 7])
        return add_rn_f32(add_rn_f32(q0, q2), add_rn_f32(q1, q3))
    if row_sum == "linear":
        acc = np.float32(0.0)
        for c in range(bc):
            acc = add_rn_f32(acc, u[c])
        return acc
    raise ValueError(f"unsupported row_sum={row_sum!r}")


def replay_row_softmax_blocks(
    score_blocks_f32: np.ndarray,
    *,
    order: SoftmaxOrder = DEFAULT_SOFTMAX_ORDER,
    scale: float = 1.0,
    ex2_fn: Callable[[np.ndarray], np.ndarray] = exp2_ieee_f32,
    lg2_fn: Callable[[np.ndarray], np.ndarray] = log2_ieee_f32,
    scores_already_scaled: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Replay the single-thread row-softmax helper over ``(R, n_blocks, Bc)`` masked score blocks.

    Returns ``(p_blocks_f32, rhos_f32, lse_f32, denom_f32)`` matching ``emit_single_thread_row_softmax``
    bit-for-bit when ``ex2_fn`` / ``lg2_fn`` match the device's ``ex2.approx.ftz.f32`` / ``lg2.approx.ftz.f32``.
    """
    R, n_blocks, bc = score_blocks_f32.shape
    assert bc == order.block, (bc, order.block)
    log2_scale = mul_rn_f32(scale, LOG2_E_F32)
    use_fma_denom = "denom_update" in order.fma_sites
    scale_in_exp = order.scale == "exponent"
    fused_fma = order.scale == "fused_fma"

    p_out = np.zeros((R, n_blocks, bc), dtype=np.float32)
    rhos_out = np.ones((R, n_blocks), dtype=np.float32)
    lse_out = np.full((R,), np.float32(-math.inf), dtype=np.float32)
    denom_out = np.zeros((R,), dtype=np.float32)

    for r in range(R):
        m_cur = np.float32(-math.inf)
        d_cur = np.float32(0.0)
        for b in range(n_blocks):
            row_s = score_blocks_f32[r, b].astype(np.float32, copy=True)
            if (not scores_already_scaled) and (not scale_in_exp) and (not fused_fma):
                for c in range(bc):
                    if math.isfinite(float(row_s[c])):
                        row_s[c] = mul_rn_f32(row_s[c], log2_scale)
            tile_max = np.float32(-math.inf)
            for c in range(bc):
                tile_max = fmax_f32(tile_max, row_s[c])
            has_valid = float(tile_max) > -math.inf
            if order.rescale == "threshold":
                should_adv = has_valid and (
                    (float(m_cur) == -math.inf)
                    or (float(tile_max) > float(add_rn_f32(m_cur, THRESHOLD_RESCALE_DELTA)))
                )
                new_max = fmax_f32(m_cur, tile_max) if should_adv else m_cur
            elif order.rescale == "rescale_skip":
                if fused_fma:
                    neg_m_prev_s = mul_rn_f32(np.float32(-float(m_cur)), log2_scale)
                    should_adv = has_valid and (
                        (float(m_cur) == -math.inf)
                        or (float(fmaf32(tile_max, log2_scale, neg_m_prev_s)) > float(RESCALE_SKIP_DELTA))
                    )
                elif scale_in_exp:
                    should_adv = has_valid and (
                        (float(m_cur) == -math.inf)
                        or (float(mul_rn_f32(sub_rn_f32(tile_max, m_cur), log2_scale)) > float(RESCALE_SKIP_DELTA))
                    )
                else:
                    should_adv = has_valid and (
                        (float(m_cur) == -math.inf)
                        or (float(tile_max) > float(add_rn_f32(m_cur, RESCALE_SKIP_DELTA)))
                    )
                new_max = fmax_f32(m_cur, tile_max) if should_adv else m_cur
            else:
                new_max = fmax_f32(m_cur, tile_max)
            eff_max = new_max if has_valid else np.float32(0.0)
            if has_valid:
                if fused_fma:
                    neg_m_scaled = mul_rn_f32(np.float32(-float(eff_max)), log2_scale)
                    rho_arg = fmaf32(m_cur, log2_scale, neg_m_scaled)
                    rho = np.float32(ex2_fn(np.array([rho_arg], dtype=np.float32))[0])
                    args = np.empty(bc, dtype=np.float32)
                    for c in range(bc):
                        args[c] = fmaf32(row_s[c], log2_scale, neg_m_scaled)
                else:
                    diff_m = sub_rn_f32(m_cur, eff_max)
                    rho_arg = mul_rn_f32(diff_m, log2_scale) if scale_in_exp else diff_m
                    rho = np.float32(ex2_fn(np.array([rho_arg], dtype=np.float32))[0])
                    args = np.empty(bc, dtype=np.float32)
                    for c in range(bc):
                        dc = sub_rn_f32(row_s[c], eff_max)
                        args[c] = mul_rn_f32(dc, log2_scale) if scale_in_exp else dc
                u = _eval_block_ex2(args, order, ex2_fn)
            else:
                rho = np.float32(1.0)
                u = np.zeros(bc, dtype=np.float32)
            tile_sum = _row_sum_f32(u, order.row_sum)
            if has_valid:
                if use_fma_denom:
                    d_cur = fmaf32(rho, d_cur, tile_sum)
                else:
                    d_cur = add_rn_f32(mul_rn_f32(rho, d_cur), tile_sum)
                m_cur = new_max
            p_out[r, b] = u
            rhos_out[r, b] = rho
        denom_out[r] = d_cur
        if float(d_cur) > 0.0:
            lg2_d = np.float32(lg2_fn(np.array([d_cur], dtype=np.float32))[0])
            base_m = mul_rn_f32(m_cur, log2_scale) if (scale_in_exp or fused_fma) else m_cur
            lse_out[r] = mul_rn_f32(add_rn_f32(base_m, lg2_d), LN2_F32)
        else:
            lse_out[r] = np.float32(-math.inf)
    return p_out, rhos_out, lse_out, denom_out


def replay_attention(
    q_u16: np.ndarray,
    k_u16: np.ndarray,
    v_u16: np.ndarray,
    *,
    h_q: int,
    h_kv: int,
    q_offset: int,
    window: int,
    scale: float,
    order: SoftmaxOrder = DEFAULT_SOFTMAX_ORDER,
    ex2_fn: Callable[[np.ndarray], np.ndarray] = exp2_ieee_f32,
    lg2_fn: Callable[[np.ndarray], np.ndarray] = log2_ieee_f32,
    prove_exact: bool = True,
    reverse_kv: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, int | float]]:
    """Replay causal GQA attention bit-for-bit under ``order`` with optional exactness proof.

    Inputs ``q_u16`` ``(t_len, h_q * D)``, ``k_u16`` / ``v_u16`` ``(tkv, h_kv * D)`` are
    raw BF16 ``uint16`` arrays. Returns ``(o_u16, lse_f32, proof_stats)``.
    """
    t_len, hqd = q_u16.shape
    tkv, hkvd = k_u16.shape
    D = hqd // h_q
    assert h_q * D == hqd and h_kv * D == hkvd and h_q % h_kv == 0
    bc = order.block
    log2_scale = mul_rn_f32(scale, LOG2_E_F32)
    use_fma_denom = "denom_update" in order.fma_sites
    scale_in_exp = order.scale == "exponent"
    fused_fma = order.scale == "fused_fma"

    q_f32 = bf16_u16_to_f32(q_u16).reshape(t_len, h_q, D)
    k_f32 = bf16_u16_to_f32(k_u16).reshape(tkv, h_kv, D)
    v_f32 = bf16_u16_to_f32(v_u16).reshape(tkv, h_kv, D)
    if order.p_round == "f16":
        v_work = round_f16_f32(v_f32)
    else:
        v_work = v_f32

    o_u16 = np.zeros((t_len, h_q, D), dtype=np.uint16)
    lse_f32 = np.full((t_len, h_q), np.float32(-math.inf), dtype=np.float32)

    qk_checks = 0
    pv_checks = 0
    max_units = 0
    empty_blocks = 0
    nonunit_rescales = 0
    gqa_group = h_q // h_kv

    n_q_tiles = (t_len + 63) // 64
    for h in range(h_q):
        kv_h = h // gqa_group
        for qt in range(n_q_tiles):
            q_start = qt * 64
            q_end = min(q_start + 64, t_len)
            q_last = q_end - 1
            k_hi = min(q_offset + q_last, tkv - 1)
            kb_end = (k_hi // bc) + 1 if k_hi >= 0 else 0
            k_lo = max(0, q_offset + q_start - window + 1) if window > 0 else 0
            kb_start = k_lo // bc

            for qi in range(q_start, q_end):
                q_pos = q_offset + qi
                m_cur = np.float32(-math.inf)
                d_cur = np.float32(0.0)
                acc = np.zeros(D, dtype=np.float32)

                kb_seq = range(kb_end - 1, kb_start - 1, -1) if reverse_kv else range(kb_start, kb_end)
                for kb in kb_seq:
                    k_base = kb * bc
                    k_valid = min(bc, tkv - k_base)
                    row_s = np.full(bc, np.float32(-math.inf), dtype=np.float32)
                    # Determine valid unmasked key positions in this block
                    valid_cs = [
                        c for c in range(k_valid)
                        if (k_base + c) <= q_pos and (window <= 0 or (k_base + c) >= q_pos - window + 1)
                    ]
                    if valid_cs:
                        k_sub = k_f32[[k_base + c for c in valid_cs], kv_h]  # (V, D)
                        q_vec = q_f32[qi, h]  # (D,)
                        if prove_exact:
                            p64 = q_vec[None, :].astype(np.float64) * k_sub.astype(np.float64)
                            p32 = (q_vec[None, :] * k_sub).astype(np.float32)
                            if not (np.all(np.isfinite(p32)) and np.array_equal(p32.astype(np.float64), p64)):
                                raise ExactnessProofError(f"QK h={h} qi={qi} kb={kb}: non-exact Q*K product")
                            dots, u_cnt = prove_batch_sum_order_exact(
                                np.zeros(len(valid_cs), dtype=np.float32), p32,
                                context=f"QK h={h} qi={qi} kb={kb}",
                            )
                            qk_checks += len(valid_cs)
                            if u_cnt > max_units:
                                max_units = u_cnt
                        else:
                            dots = (k_sub.astype(np.float64) @ q_vec.astype(np.float64)).astype(np.float32)
                        for idx_c, c in enumerate(valid_cs):
                            row_s[c] = dots[idx_c] if (scale_in_exp or fused_fma) else mul_rn_f32(dots[idx_c], log2_scale)

                    tile_max = np.float32(-math.inf)
                    for c in range(bc):
                        tile_max = fmax_f32(tile_max, row_s[c])
                    has_valid = float(tile_max) > -math.inf
                    if not has_valid:
                        empty_blocks += 1
                        continue

                    if order.rescale == "threshold":
                        should_adv = (
                            (float(m_cur) == -math.inf)
                            or (float(tile_max) > float(add_rn_f32(m_cur, THRESHOLD_RESCALE_DELTA)))
                        )
                        new_max = fmax_f32(m_cur, tile_max) if should_adv else m_cur
                    elif order.rescale == "rescale_skip":
                        if fused_fma:
                            neg_m_prev_s = mul_rn_f32(np.float32(-float(m_cur)), log2_scale)
                            should_adv = (
                                (float(m_cur) == -math.inf)
                                or (float(fmaf32(tile_max, log2_scale, neg_m_prev_s)) > float(RESCALE_SKIP_DELTA))
                            )
                        elif scale_in_exp:
                            should_adv = (
                                (float(m_cur) == -math.inf)
                                or (float(mul_rn_f32(sub_rn_f32(tile_max, m_cur), log2_scale)) > float(RESCALE_SKIP_DELTA))
                            )
                        else:
                            should_adv = (
                                (float(m_cur) == -math.inf)
                                or (float(tile_max) > float(add_rn_f32(m_cur, RESCALE_SKIP_DELTA)))
                            )
                        new_max = fmax_f32(m_cur, tile_max) if should_adv else m_cur
                    else:
                        new_max = fmax_f32(m_cur, tile_max)

                    if fused_fma:
                        neg_m_scaled = mul_rn_f32(np.float32(-float(new_max)), log2_scale)
                        rho_arg = fmaf32(m_cur, log2_scale, neg_m_scaled)
                        rho = np.float32(ex2_fn(np.array([rho_arg], dtype=np.float32))[0])
                        if float(rho) != 1.0 and float(m_cur) > -math.inf:
                            nonunit_rescales += 1
                        exp_args = np.empty(bc, dtype=np.float32)
                        for c in range(bc):
                            exp_args[c] = fmaf32(row_s[c], log2_scale, neg_m_scaled)
                    else:
                        diff_m = sub_rn_f32(m_cur, new_max)
                        rho_arg = mul_rn_f32(diff_m, log2_scale) if scale_in_exp else diff_m
                        rho = np.float32(ex2_fn(np.array([rho_arg], dtype=np.float32))[0])
                        if float(rho) != 1.0 and float(m_cur) > -math.inf:
                            nonunit_rescales += 1
                        exp_args = np.empty(bc, dtype=np.float32)
                        for c in range(bc):
                            dc = sub_rn_f32(row_s[c], new_max)
                            exp_args[c] = mul_rn_f32(dc, log2_scale) if scale_in_exp else dc
                    u = _eval_block_ex2(exp_args, order, ex2_fn)
                    tile_sum = _row_sum_f32(u, order.row_sum)

                    if use_fma_denom:
                        d_cur = fmaf32(rho, d_cur, tile_sum)
                    else:
                        d_cur = add_rn_f32(mul_rn_f32(rho, d_cur), tile_sum)
                    m_cur = new_max

                    if order.rescale in ("skip_unit", "threshold", "rescale_skip"):
                        if float(rho) != 1.0:
                            acc = (acc * rho).astype(np.float32)
                    else:
                        acc = (acc * rho).astype(np.float32)

                    p_q = round_f16_f32(u) if order.p_round == "f16" else round_bf16_f32(u)

                    # Accumulate P @ V for this block (vectorized exactness proof over all D cols at once)
                    v_blk = v_work[k_base:k_base + k_valid, kv_h]  # (k_valid, D)
                    p_valid = p_q[:k_valid].astype(np.float32)
                    if prove_exact:
                        p64_mat = v_blk.T.astype(np.float64) * p_valid[None, :].astype(np.float64)  # (D, k_valid)
                        p32_mat = (v_blk.T.astype(np.float32) * p_valid[None, :]).astype(np.float32)
                        if not (np.all(np.isfinite(p32_mat)) and np.array_equal(p32_mat.astype(np.float64), p64_mat)):
                            raise ExactnessProofError(f"PV h={h} qi={qi} kb={kb}: non-exact elementwise P*V product")
                        acc, u_cnt = prove_batch_sum_order_exact(
                            acc, p32_mat, context=f"PV h={h} qi={qi} kb={kb}",
                        )
                        pv_checks += D
                        if u_cnt > max_units:
                            max_units = u_cnt
                    else:
                        acc = (acc.astype(np.float64) + p_valid.astype(np.float64) @ v_blk.astype(np.float64)).astype(np.float32)

                if float(d_cur) > 0.0:
                    if order.finish in ("rcp_rn_mul", "rcp_approx_mul"):
                        inv_d = rcp_rn_f32(d_cur)
                        for d in range(D):
                            acc[d] = mul_rn_f32(acc[d], inv_d)
                    else:
                        for d in range(D):
                            acc[d] = div_rn_f32(acc[d], d_cur)
                    lg2_d = np.float32(lg2_fn(np.array([d_cur], dtype=np.float32))[0])
                    base_m = mul_rn_f32(m_cur, log2_scale) if (scale_in_exp or fused_fma) else m_cur
                    lse_f32[qi, h] = mul_rn_f32(add_rn_f32(base_m, lg2_d), LN2_F32)
                else:
                    lse_f32[qi, h] = np.float32(-math.inf)

                o_u16[qi, h] = bf16_bits_u16(acc)

    return o_u16.reshape(t_len, hqd), lse_f32, {
        "qk_checks": qk_checks,
        "pv_checks": pv_checks,
        "max_abs_units": max_units,
        "empty_blocks": empty_blocks,
        "nonunit_rescales": nonunit_rescales,
    }


# ---------------------------------------------------------------------------
# Proven-exact probe families A (rho=1) and B (rho=2^-k) (Plan Review §2.1)
# ---------------------------------------------------------------------------
FAMILY_B_SCALE = 0.1732867956161499  # scale * LOG2_E == 0.25 exact in FP32


def make_family_a_probe(
    *,
    t_len: int = 131,
    tkv: int = 197,
    h_q: int = 4,
    h_kv: int = 2,
    head_dim: int = 64,
    q_offset: int = 37,
    window: int = 100,
    seed: int = 2601,
) -> dict:
    """Family A (``rho = 1``): each row's maximum lies in its first valid block; generic ``P``.

    Tests sum order (``thread_chain+quad`` vs ``linear``), BF16 vs FP16 rounding of ``P``,
    causal/window/ragged masks, empty-block neutrality, ``scale`` (``scores`` vs ``exponent``),
    and ``finish`` (``rcp_rn_mul`` vs ``div_rn``). Spread satisfies ``delta <= 17 - log2(window)``.
    """
    rng = np.random.default_rng(seed)
    scale = float(np.float32(1.0 / math.sqrt(float(head_dim))))
    # Build Q and K so dot(q, k) decreases monotonically enough with block index that every row's
    # maximum occurs in its FIRST valid key block, while staying within spread delta <= 6 in log2 units.
    # For D=64, scale*LOG2_E ~= 0.1803; for D=128, ~= 0.1275.
    # Use dim 0 for decreasing block ramp (integers 0..15) and dims 1..3 for small per-key variation (0..3).
    q_f32 = np.zeros((t_len, h_q, head_dim), dtype=np.float32)
    k_f32 = np.zeros((tkv, h_kv, head_dim), dtype=np.float32)
    v_f32 = np.zeros((tkv, h_kv, head_dim), dtype=np.float32)

    # Guarantee EVERY key in block b (32-key blocks, hence also 64- and 128-key blocks) has strictly
    # higher dot product than EVERY key in block b' > b:
    #   dim 0 contributes 2.0 * (max_b - kj // 32)  (drops by >= 2.0 across any 32-key block boundary)
    #   dims 1..3 contribute in [-0.75, +0.75]      (strictly < 1.0, so 2.0 - 0.75 > 0 + 0.75 always!)
    # Total spread over window=100 (<= 4 blocks) is <= 8 * 0.1803 + 1.5 * 0.1803 ~= 1.7 log2 units (<< 10).
    q_f32[:, :, 0] = np.float32(2.0)
    q_f32[:, :, 1:4] = np.float32(0.25)

    block_idx = np.arange(tkv, dtype=np.int32) // 32
    max_b = int(block_idx.max())
    ramp = (max_b - block_idx).astype(np.float32)  # exact small integers 0..6
    for h in range(h_kv):
        k_f32[:, h, 0] = ramp
    k_f32[:, :, 1:4] = rng.integers(-1, 2, size=(tkv, h_kv, 3)).astype(np.float32)

    # V in {-2, -1, 0, 1, 2}: exact integers -> P*V stays on P's power-of-2 grid!
    v_f32[:, :, :] = rng.integers(-2, 3, size=(tkv, h_kv, head_dim)).astype(np.float32)

    return {
        "family": "A_rho1",
        "q": bf16_bits_u16(q_f32.reshape(t_len, h_q * head_dim)),
        "k": bf16_bits_u16(k_f32.reshape(tkv, h_kv * head_dim)),
        "v": bf16_bits_u16(v_f32.reshape(tkv, h_kv * head_dim)),
        "t_len": t_len, "tkv": tkv, "h_q": h_q, "h_kv": h_kv, "head_dim": head_dim,
        "q_offset": q_offset, "window": window, "scale": scale,
    }


def make_family_b_probe(
    *,
    t_len: int = 131,
    tkv: int = 197,
    h_q: int = 4,
    h_kv: int = 2,
    head_dim: int = 64,
    q_offset: int = 37,
    window: int = 100,
    seed: int = 2602,
) -> dict:
    """Family B (``rho = 2^-k``): ``scale = 0.1732867956161499`` (``scale * LOG2_E == 0.25`` exact),
    scores multiples of 4 rising across blocks so maxima rise and ``rho = 2^-k`` is exact.

    Tests the rescale path (``every_block`` vs ``threshold``) and ``fma.rn.f32`` at ``denom_update``
    while keeping every ``Q @ K`` and ``O * rho + P @ V`` accumulation provably exact in FP32.
    """
    assert float(mul_rn_f32(FAMILY_B_SCALE, LOG2_E_F32)) == 0.25, "scale * LOG2_E must equal 0.25 exactly"
    rng = np.random.default_rng(seed)
    q_f32 = np.zeros((t_len, h_q, head_dim), dtype=np.float32)
    k_f32 = np.zeros((tkv, h_kv, head_dim), dtype=np.float32)
    v_f32 = np.zeros((tkv, h_kv, head_dim), dtype=np.float32)

    # Every Q element on dim 0..3 is a multiple of 4 (specifically 4 on dim 0, 4 on dim 1)
    # so dot(q, k) is ALWAYS a multiple of 4 -> dot * 0.25 is an EXACT integer!
    # Dim 0 rises every 32 keys by +1 so later blocks have strictly higher integer maxima (rho = 2^-1, 2^-2, ...),
    # while total spread over window=100 is <= 5 log2 units (<< 10).
    q_f32[:, :, 0] = np.float32(4.0)
    q_f32[:, :, 1] = np.float32(4.0)

    k_step = (np.arange(tkv, dtype=np.int32) // 32).astype(np.float32)
    for h in range(h_kv):
        k_f32[:, h, 0] = k_step
    # Per-key variation in {-1, 0, 1} -> integer log2 scores with small spread
    k_f32[:, :, 1] = rng.integers(-1, 2, size=(tkv, h_kv)).astype(np.float32)
    # V in {-1, 0, 1}
    v_f32[:, :, :] = rng.integers(-1, 2, size=(tkv, h_kv, head_dim)).astype(np.float32)

    return {
        "family": "B_rho_pow2",
        "q": bf16_bits_u16(q_f32.reshape(t_len, h_q * head_dim)),
        "k": bf16_bits_u16(k_f32.reshape(tkv, h_kv * head_dim)),
        "v": bf16_bits_u16(v_f32.reshape(tkv, h_kv * head_dim)),
        "t_len": t_len, "tkv": tkv, "h_q": h_q, "h_kv": h_kv, "head_dim": head_dim,
        "q_offset": q_offset, "window": window, "scale": float(np.float32(FAMILY_B_SCALE)),
    }
