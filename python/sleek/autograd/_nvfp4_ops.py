# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Blackwell NVFP4 linear autograd op (`ag.nvfp4_linear`) and bit-exact CPU NumPy NVFP4 codecs.

Matches the CuTe DSL Layer-2 AOT Blackwell quantizers in ``sleek.autograd._kernels._nvfp4`` bit-for-bit:
  - Per-tensor two-level scale ``s_tensor = fl32(amax / 2688.0)`` (``1.0`` when ``< 2^-116``; ``NaN`` if non-finite).
  - Block-16 unsigned ``E4M3FN`` (``UE4M3``) microscales encoded with exact RTN (``cvt.rn.satfinite.e4m3x2.f32``)
    and packed in CUTLASS ``128x4`` blocked layout (tail rows & tail groups zero-padded to ``0x00``).
  - Register-only ``16x16`` Walsh-Hadamard Rademacher transform (``H16`` butterfly, default sign mask ``0x5A3C``,
    exact ``R @ R.T == I_16``).
  - Exact branchless unbiased E2M1 stochastic rounding using ``sleek.quant.lowbias32_np``.
  - 2D ``16x16`` weight block scaling guaranteeing bit-identical ``dequant(W_q) == dequant(W_qt)^T``.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..quant import NVFP4_CODEBOOK, lowbias32_np
from ._kernels._nvfp4 import (
    NVFP4_DEFAULT_SIGN_MASK,
    NVFP4_E2M1_MAX,
    NVFP4_MIN_S_TENSOR,
    NVFP4_TENSOR_AMAX,
    NVFP4_UE4M3_MAX,
    nvfp4_scale_buffer_bytes,
)
from ._tracer import Var, _active_trace, _promote_dtype

NVFP4_SEED_SALT_DY_ROW: int = 0x9E3779B9
NVFP4_SEED_SALT_DY_COL: int = 0x85EBCA6B

_E2M1_F32: np.ndarray = np.asarray(NVFP4_CODEBOOK, dtype=np.float32)
_E2M1_POS_F32: np.ndarray = _E2M1_F32[:8].copy()


def _build_ue4m3_table_f32() -> np.ndarray:
    """Exact FP32 magnitudes for all 127 finite unsigned E4M3FN codes ``0x00..0x7E``."""
    vals = np.empty(127, dtype=np.float32)
    for code in range(127):
        exp = code >> 3
        man = code & 7
        if exp == 0:
            vals[code] = np.float32(man * (2.0**-9))
        else:
            vals[code] = np.float32((1.0 + man / 8.0) * (2.0 ** (exp - 7)))
    return vals


_UE4M3_TABLE_F32: np.ndarray = _build_ue4m3_table_f32()


def _build_sylvester_h16_f64() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(4):
        h = np.block([[h, h], [h, -h]])
    return h * 0.25


_H16_SYLVESTER_F64: np.ndarray = _build_sylvester_h16_f64()


# ---------------------------------------------------------------------------
# Bit-Exact CPU NumPy E2M1 / UE4M3 / H16-RHT / E2M1-SR Codecs
# ---------------------------------------------------------------------------


def e2m1_encode_rtn_np(x: np.ndarray) -> np.ndarray:
    """Encode float values to 4-bit E2M1 codes ``0..15`` (RTN, ``satfinite`` at ``±6.0``).

    Matches Blackwell hardware ``cvt.rn.satfinite.e2m1x2.f32`` bit-for-bit.
    """
    arr = np.asarray(x, dtype=np.float32)
    is_nan = np.isnan(arr)
    a = np.where(is_nan, np.float32(0.0), np.minimum(np.abs(arr), np.float32(NVFP4_E2M1_MAX)))
    hi = np.clip(np.searchsorted(_E2M1_POS_F32, a), 0, 7)
    lo = np.clip(hi - 1, 0, 7)
    d_lo = a - _E2M1_POS_F32[lo]
    d_hi = _E2M1_POS_F32[hi] - a
    pick = np.where((d_hi < d_lo) | ((d_hi == d_lo) & ((hi & 1) == 0)), hi, lo).astype(np.uint8)
    sign = np.where(is_nan, np.uint8(0), np.signbit(arr).astype(np.uint8) << np.uint8(3))
    return (pick | sign).astype(np.uint8)


def e2m1_decode_np(codes: np.ndarray) -> np.ndarray:
    """Decode 4-bit E2M1 codes ``0..15`` into exact FP32 values."""
    c = np.asarray(codes, dtype=np.uint8) & np.uint8(0x0F)
    return _E2M1_F32[c]


def e2m1_pack_u8_np(codes: np.ndarray) -> np.ndarray:
    """Pack 4-bit E2M1 codes ``[..., K]`` into ``[..., K // 2]`` uint8 (even lo nibble, odd hi nibble)."""
    c = np.asarray(codes, dtype=np.uint8)
    if c.shape[-1] % 2 != 0:
        raise ValueError(f"e2m1_pack_u8_np requires an even last dimension, got {c.shape[-1]}")
    lo = c[..., 0::2] & np.uint8(0x0F)
    hi = (c[..., 1::2] & np.uint8(0x0F)) << np.uint8(4)
    return np.ascontiguousarray((lo | hi).astype(np.uint8))


def e2m1_unpack_u8_np(packed: np.ndarray) -> np.ndarray:
    """Unpack ``[..., K // 2]`` E2M1x2 uint8 bytes into ``[..., K]`` uint8 codes ``0..15``."""
    b = np.asarray(packed, dtype=np.uint8)
    out = np.empty(b.shape[:-1] + (2 * b.shape[-1],), dtype=np.uint8)
    out[..., 0::2] = b & np.uint8(0x0F)
    out[..., 1::2] = (b >> np.uint8(4)) & np.uint8(0x0F)
    return out


def ue4m3_encode_np(x: np.ndarray) -> np.ndarray:
    """Encode non-negative FP32 scales to UE4M3 codes ``0x00..0x7E`` (``0x7F`` on NaN).

    Matches Blackwell hardware ``cvt.rn.satfinite.e4m3x2.f32`` bit-for-bit on non-negative inputs.
    """
    arr = np.asarray(x, dtype=np.float32)
    is_nan = np.isnan(arr)
    a = np.where(is_nan, np.float32(0.0), np.clip(arr, np.float32(0.0), np.float32(NVFP4_UE4M3_MAX)))
    hi = np.clip(np.searchsorted(_UE4M3_TABLE_F32, a), 0, 126)
    lo = np.clip(hi - 1, 0, 126)
    d_lo = a - _UE4M3_TABLE_F32[lo]
    d_hi = _UE4M3_TABLE_F32[hi] - a
    pick = np.where((d_hi < d_lo) | ((d_hi == d_lo) & ((hi & 1) == 0)), hi, lo).astype(np.uint8)
    return np.where(is_nan, np.uint8(0x7F), pick).astype(np.uint8)


def ue4m3_decode_np(codes: np.ndarray) -> np.ndarray:
    """Decode unsigned E4M3FN bytes (``0x00..0x7E`` finite, ``0x7F`` -> NaN) to exact FP32."""
    c = np.asarray(codes, dtype=np.uint8).astype(np.int32)
    lo = c & 0x7F
    mag = _UE4M3_TABLE_F32[np.minimum(lo, 126)]
    mag = np.where(lo == 127, np.float32(np.nan), mag)
    return np.where((c & 0x80) != 0, -mag, mag).astype(np.float32)


def swizzle_nvfp4_scales_np(sf_2d: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Pack logical ``[rows, cols // 16]`` UE4M3 scale bytes into CUTLASS ``128x4`` blocked layout.

    All tail padding rows (``rows <= r < ceil(rows/128)*128``) and tail groups
    (``cols//16 <= g < ceil(cols/64)*4``) are deterministically zeroed (``0x00``).
    """
    r_dim, c_dim = int(rows), int(cols)
    groups = c_dim // 16
    sf = np.asarray(sf_2d, dtype=np.uint8)
    if sf.shape != (r_dim, groups):
        raise ValueError(f"swizzle_nvfp4_scales_np: expected shape {(r_dim, groups)}, got {sf.shape}")
    out = np.zeros(nvfp4_scale_buffer_bytes(r_dim, c_dim), dtype=np.uint8)
    if r_dim == 0:
        return out
    gt = (c_dim + 63) // 64
    r = np.arange(r_dim, dtype=np.int64)[:, None]
    g = np.arange(groups, dtype=np.int64)[None, :]
    off = ((r // 128) * gt + (g // 4)) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (g % 4)
    out[off] = sf
    return out


def unswizzle_nvfp4_scales_np(sf_flat: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Unpack CUTLASS ``128x4`` blocked UE4M3 scale buffer back to logical ``[rows, cols // 16]``."""
    r_dim, c_dim = int(rows), int(cols)
    groups = c_dim // 16
    flat = np.asarray(sf_flat, dtype=np.uint8).reshape(-1)
    need = nvfp4_scale_buffer_bytes(r_dim, c_dim)
    if flat.size < need:
        raise ValueError(f"unswizzle_nvfp4_scales_np: buffer has {flat.size} B, need >= {need} B")
    if r_dim == 0:
        return np.empty((0, groups), dtype=np.uint8)
    gt = (c_dim + 63) // 64
    r = np.arange(r_dim, dtype=np.int64)[:, None]
    g = np.arange(groups, dtype=np.int64)[None, :]
    off = ((r // 128) * gt + (g // 4)) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (g % 4)
    return flat[off]


def _rht_signs_np(sign_mask: int, dtype: Any = np.float32) -> np.ndarray:
    bit_pos = np.arange(16, dtype=np.uint32)
    bits = (np.uint32(int(sign_mask) & 0xFFFF) >> bit_pos) & np.uint32(1)
    return np.where(bits != 0, -1.0, 1.0).astype(dtype)


def h16_matrix_np(sign_mask: int = NVFP4_DEFAULT_SIGN_MASK) -> np.ndarray:
    """Return exact orthogonal ``16x16`` Walsh-Hadamard matrix ``R = diag(s) @ H16`` (``R @ R.T == I_16``)."""
    signs = _rht_signs_np(sign_mask, dtype=np.float64)
    return signs[:, None] * _H16_SYLVESTER_F64


def rht16_np(
    x: np.ndarray,
    sign_mask: int = NVFP4_DEFAULT_SIGN_MASK,
    *,
    inverse: bool = False,
    axis: int = -1,
) -> np.ndarray:
    """Apply exact ``16x16`` Walsh-Hadamard butterfly RHT along ``axis`` matching PTX ``xor=1,2,4,8`` bit-for-bit."""
    arr = np.asarray(x)
    work_dt = np.float64 if arr.dtype == np.float64 else np.float32
    w = np.moveaxis(arr.astype(work_dt, copy=False), axis, -1)
    if w.shape[-1] % 16 != 0:
        raise ValueError(f"rht16_np requires axis size divisible by 16, got {w.shape[-1]}")
    lead = w.shape[:-1]
    k_dim = w.shape[-1]
    if w.size == 0:
        return np.moveaxis(w.copy(), -1, axis)
    v = w.reshape(-1, 16).copy()
    signs = _rht_signs_np(sign_mask, dtype=work_dt)
    if not inverse:
        v = v * signs[None, :]
    for stride in (1, 2, 4, 8):
        blk = v.reshape(-1, 16 // (2 * stride), 2, stride)
        a = blk[:, :, 0, :].copy()
        b = blk[:, :, 1, :].copy()
        blk[:, :, 0, :] = a + b
        blk[:, :, 1, :] = a - b
    v = v * work_dt(0.25)
    if inverse:
        v = v * signs[None, :]
    return np.moveaxis(v.reshape(*lead, k_dim), -1, axis)


def e2m1_sr_np(
    u: np.ndarray,
    *,
    seed: int = 0,
    elem_idx: np.ndarray | None = None,
    rand_u32: np.ndarray | None = None,
) -> np.ndarray:
    """Exact branchless unbiased E2M1 stochastic rounding matching ``_ptx/_nvfp4.py`` software SR bit-for-bit.

    Uses the 7 exact power-of-2 intervals of ``{0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`` via the
    continuous piecewise-linear map ``g(a) in [0, 7]`` and top-23-bit uniform ``r in [0, 1 - 2^-23]``
    derived from ``lowbias32_np(seed, 0, 0, elem_idx)``.
    """
    arr = np.ascontiguousarray(u, dtype=np.float32)
    orig_shape = arr.shape
    flat = arr.reshape(-1)
    if rand_u32 is None:
        if elem_idx is None:
            idx = np.arange(flat.size, dtype=np.uint32)
        else:
            idx = np.asarray(elem_idx, dtype=np.uint32).reshape(-1)
        r32 = lowbias32_np(int(seed) & 0xFFFFFFFF, 0, 0, idx)
    else:
        r32 = np.asarray(rand_u32, dtype=np.uint32).reshape(-1)

    bits = flat.view(np.uint32)
    sign = ((bits >> np.uint32(28)) & np.uint32(8)).astype(np.uint32)
    a = np.abs(flat)
    a = np.where(np.isnan(a), np.float32(0.0), a)
    a = np.minimum(a, np.float32(NVFP4_E2M1_MAX))

    g0 = np.multiply(a, np.float32(2.0), dtype=np.float32)
    g1 = np.add(a, np.float32(2.0), dtype=np.float32)
    g2 = np.add(np.multiply(a, np.float32(0.5), dtype=np.float32), np.float32(4.0), dtype=np.float32)
    g = np.where(a < np.float32(2.0), g0, np.where(a < np.float32(4.0), g1, g2)).astype(np.float32)

    k = np.trunc(g).astype(np.uint32)
    frac = np.subtract(g, k.astype(np.float32), dtype=np.float32)

    r_bits = ((r32 >> np.uint32(9)) | np.uint32(0x3F800000)).astype(np.uint32)
    r_f32 = np.subtract(r_bits.view(np.float32), np.float32(1.0), dtype=np.float32)
    inc = (r_f32 < frac).astype(np.uint32)
    code = np.minimum(k + inc, np.uint32(7))
    out = (code | sign).astype(np.uint8)
    return out.reshape(orig_shape)


def nvfp4_tensor_scale_np(arr: np.ndarray) -> tuple[np.float32, np.float32]:
    """Compute ``(s_tensor, inv_s_tensor)`` matching ``nvfp4_amax_part`` + ``nvfp4_amax_finalize`` bit-for-bit."""
    x = np.asarray(arr, dtype=np.float32)
    if x.size == 0:
        return np.float32(1.0), np.float32(1.0)
    with np.errstate(invalid="ignore", over="ignore", under="ignore", divide="ignore"):
        if np.any(np.isnan(x)):
            return np.float32(np.nan), np.float32(np.nan)
        amax = np.float32(np.max(np.abs(x)))
        if not np.isfinite(amax):
            return np.float32(np.nan), np.float32(np.nan)
        s_raw = np.divide(amax, np.float32(NVFP4_TENSOR_AMAX), dtype=np.float32)
        s_tensor = np.float32(1.0) if s_raw < np.float32(NVFP4_MIN_S_TENSOR) else s_raw
        inv_s_tensor = np.divide(np.float32(1.0), s_tensor, dtype=np.float32)
    return np.float32(s_tensor), np.float32(inv_s_tensor)


def nvfp4_quant_dequant_row_np(
    x: np.ndarray,
    *,
    use_rht: bool = False,
    use_sr: bool = False,
    seed: int = 0,
    sign_mask: int = NVFP4_DEFAULT_SIGN_MASK,
    return_packed: bool = False,
) -> Any:
    """Exact simulated row-wise 1x16 NVFP4 quantize-dequantize matching ``_ptx/_nvfp4.py`` bit-for-bit.

    Returns FP64 dequantized ``[M, K]`` by default, or ``(q_packed, sf_swizzled, s_tensor, inv_s_tensor, deq_f64)``
    when ``return_packed=True``.
    """
    arr = np.ascontiguousarray(x, dtype=np.float32)
    if arr.ndim != 2 or (arr.shape[1] % 16) != 0:
        raise ValueError(f"nvfp4_quant_dequant_row_np expects 2-D [M, K] with K % 16 == 0, got {arr.shape}")
    m, k = arr.shape
    work = rht16_np(arr, sign_mask=sign_mask, axis=-1) if use_rht else arr
    s_tensor, inv_s_tensor = nvfp4_tensor_scale_np(work)
    blocks = work.reshape(m, k // 16, 16)
    with np.errstate(invalid="ignore", over="ignore", under="ignore", divide="ignore"):
        amax_blk = np.max(np.abs(blocks), axis=-1).astype(np.float32)
        # Preserve NaN across np.max if any element in block is NaN
        nan_blk = np.any(np.isnan(blocks), axis=-1)
        amax_blk = np.where(nan_blk, np.float32(np.nan), amax_blk)
        sf_raw = np.multiply(
            np.divide(amax_blk, np.float32(NVFP4_E2M1_MAX), dtype=np.float32),
            inv_s_tensor,
            dtype=np.float32,
        )
        sf_u8 = ue4m3_encode_np(sf_raw)
        sf_dec = ue4m3_decode_np(sf_u8)
        nz = sf_dec > np.float32(0.0)
        safe_sf = np.where(nz, sf_dec, np.float32(1.0))
        rsc = np.divide(inv_s_tensor, safe_sf, dtype=np.float32)
        u_val = np.where(nz[..., None], np.multiply(blocks, rsc[..., None], dtype=np.float32), np.float32(0.0))

    if use_sr:
        codes = e2m1_sr_np(u_val.reshape(m, k), seed=int(seed) & 0xFFFFFFFF)
    else:
        codes = e2m1_encode_rtn_np(u_val.reshape(m, k))

    vals = e2m1_decode_np(codes).reshape(m, k // 16, 16).astype(np.float64)
    deq = (vals * sf_dec.astype(np.float64)[..., None]).reshape(m, k) * float(s_tensor)
    if not return_packed:
        return deq
    q_packed = e2m1_pack_u8_np(codes)
    sf_swizzled = swizzle_nvfp4_scales_np(sf_u8, m, k)
    return q_packed, sf_swizzled, s_tensor, inv_s_tensor, deq


def nvfp4_quant_dequant_col_np(
    x: np.ndarray,
    *,
    use_rht: bool = False,
    use_sr: bool = False,
    seed: int = 0,
    sign_mask: int = NVFP4_DEFAULT_SIGN_MASK,
    return_packed: bool = False,
) -> Any:
    """Exact simulated column-wise transpose-quantize ``[M, K] -> [K, M]`` matching ``nvfp4_quant_col_1x16``."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    if arr.ndim != 2 or (arr.shape[0] % 16) != 0 or (arr.shape[1] % 16) != 0:
        raise ValueError(f"nvfp4_quant_dequant_col_np expects 2-D [M, K] multiples of 16, got {arr.shape}")
    return nvfp4_quant_dequant_row_np(
        np.ascontiguousarray(arr.T),
        use_rht=use_rht,
        use_sr=use_sr,
        seed=seed,
        sign_mask=sign_mask,
        return_packed=return_packed,
    )


def nvfp4_quant_dequant_2d_np(
    w: np.ndarray,
    *,
    return_packed: bool = False,
) -> Any:
    """Exact simulated 2D ``16x16`` block-scaled weight quantizer matching ``nvfp4_quant_weight_2d_16x16``.

    Guarantees bit-identical ``dequant(w_q, w_sf) == dequant(w_qt, w_sft).T``.
    Returns FP64 dequantized ``[N, K]`` by default, or
    ``(w_q, w_sf, w_qt, w_sft, s_tensor, inv_s_tensor, w_deq_f64)`` when ``return_packed=True``.
    """
    arr = np.ascontiguousarray(w, dtype=np.float32)
    if arr.ndim != 2 or (arr.shape[0] % 16) != 0 or (arr.shape[1] % 16) != 0:
        raise ValueError(f"nvfp4_quant_dequant_2d_np expects 2-D [N, K] multiples of 16, got {arr.shape}")
    n, k = arr.shape
    s_tensor, inv_s_tensor = nvfp4_tensor_scale_np(arr)
    tiles = arr.reshape(n // 16, 16, k // 16, 16)
    with np.errstate(invalid="ignore", over="ignore", under="ignore", divide="ignore"):
        amax_tile = np.max(np.abs(tiles), axis=(1, 3)).astype(np.float32)
        nan_tile = np.any(np.isnan(tiles), axis=(1, 3))
        amax_tile = np.where(nan_tile, np.float32(np.nan), amax_tile)
        sf_raw = np.multiply(
            np.divide(amax_tile, np.float32(NVFP4_E2M1_MAX), dtype=np.float32),
            inv_s_tensor,
            dtype=np.float32,
        )
        sf_tile_u8 = ue4m3_encode_np(sf_raw)
        sf_tile_dec = ue4m3_decode_np(sf_tile_u8)
        nz = sf_tile_dec > np.float32(0.0)
        safe_sf = np.where(nz, sf_tile_dec, np.float32(1.0))
        rsc = np.divide(inv_s_tensor, safe_sf, dtype=np.float32)
        u_val = np.where(
            nz[:, None, :, None],
            np.multiply(tiles, rsc[:, None, :, None], dtype=np.float32),
            np.float32(0.0),
        )
    codes = e2m1_encode_rtn_np(u_val.reshape(n, k))
    sf_full_f64 = np.repeat(np.repeat(sf_tile_dec.astype(np.float64), 16, axis=0), 16, axis=1)
    w_deq = e2m1_decode_np(codes).astype(np.float64) * sf_full_f64 * float(s_tensor)
    if not return_packed:
        return w_deq
    w_q = e2m1_pack_u8_np(codes)
    w_sf = swizzle_nvfp4_scales_np(np.repeat(sf_tile_u8, 16, axis=0), n, k)
    w_qt = e2m1_pack_u8_np(np.ascontiguousarray(codes.T))
    w_sft = swizzle_nvfp4_scales_np(np.repeat(sf_tile_u8.T, 16, axis=0), k, n)
    return w_q, w_sf, w_qt, w_sft, s_tensor, inv_s_tensor, w_deq


# ---------------------------------------------------------------------------
# Autograd Op Builder: ag.nvfp4_linear
# ---------------------------------------------------------------------------


def nvfp4_linear(
    x: Var,
    weight: Var,
    bias: Var | None = None,
    *,
    use_rht: bool = True,
    use_sr_grad: bool = True,
    weight_2d_block: bool = True,
    seed: int = 0,
    sr_seed: Var | None = None,
) -> Var:
    """Blackwell NVFP4 linear projection ``x @ weight.T (+ bias)`` (``x: [M, K]``, ``weight: [N, K]``).

    Executes end-to-end NVFP4 (``float4_e2m1fn_x2`` codes + ``UE4M3`` block-16 scales + FP32
    per-tensor ``F32.device_scalar`` scaling) forward, ``dX``, and ``dW`` when ``x`` and ``weight``
    are matching 2-D ``bfloat16`` or ``float16`` tensors with ``M, N, K`` positive multiples of 32
    (and ``bias`` is ``None`` or 1-D ``[N]`` in ``bfloat16`` / ``float16`` / ``float32``). Otherwise
    cleanly delegates to ``linear(x, weight, bias=bias)`` (enabling FP32 finite-diff ``check_grad``).

    Args:
        x: Activation matrix ``[M, K]``.
        weight: Weight matrix ``[N, K]``.
        bias: Optional 1-D bias ``[N]``.
        use_rht: Apply exact orthonormal ``16x16`` Walsh-Hadamard RHT along contraction axis ``M``
            in ``dW = dY^T @ X`` (preserving ``(dY^T R)(X^T R)^T = dY^T X``).
        use_sr_grad: Apply unbiased E2M1 stochastic rounding to backward upstream gradient ``dY``.
        weight_2d_block: Use 2D ``16x16`` block scaling for ``weight`` so ``W_fwd == W_dx^T``
            bit-identically across forward and ``dX``.
        seed: Static 32-bit counter-PRNG base seed for deterministic E2M1 stochastic rounding.
        sr_seed: Optional non-differentiable 1-element device ``int32`` / ``uint32`` tensor ``(1,)``
            XORed with ``seed`` on-device for zero-sync advancing SR inside a captured ``CUDAGraph``.
    """
    from ._ops import linear

    if x.ndim != 2 or weight.ndim != 2:
        raise ValueError(f"nvfp4_linear requires 2-D x and weight, got {x.shape} and {weight.shape}")
    if x.shape[1] != weight.shape[1]:
        raise ValueError(f"nvfp4_linear K mismatch: x={x.shape}, weight={weight.shape}")
    if bias is not None and (bias.ndim != 1 or bias.shape != (weight.shape[0],)):
        raise ValueError(f"nvfp4_linear bias shape {bias.shape} != ({weight.shape[0]},)")
    if sr_seed is not None:
        if sr_seed.shape != (1,):
            raise ValueError(f"nvfp4_linear sr_seed must have shape (1,), got {sr_seed.shape}")
        if sr_seed.dtype not in ("int32", "uint32"):
            raise TypeError(f"nvfp4_linear sr_seed must have dtype int32 or uint32, got {sr_seed.dtype!r}")

    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(weight.shape[0])
    if not (
        x.dtype in ("bfloat16", "float16")
        and weight.dtype == x.dtype
        and m > 0
        and n > 0
        and k > 0
        and (m % 32) == 0
        and (n % 32) == 0
        and (k % 32) == 0
        and (bias is None or bias.dtype in ("bfloat16", "float16", "float32"))
    ):
        return linear(x, weight, bias=bias)

    builder = _active_trace()
    out_dt = _promote_dtype(x.dtype, weight.dtype)
    xn, wn = x.name, weight.name
    bn = bias.name if bias is not None else None
    sr_n = sr_seed.name if sr_seed is not None else None

    rht_b = bool(use_rht)
    sr_b = bool(use_sr_grad)
    w2d_b = bool(weight_2d_block)
    base_seed = int(seed) & 0xFFFFFFFF
    seed_dy_row = (base_seed ^ NVFP4_SEED_SALT_DY_ROW) & 0xFFFFFFFF
    seed_dy_col = (base_seed ^ NVFP4_SEED_SALT_DY_COL) & 0xFFFFFFFF

    inputs_list: list[Var] = [x, weight]
    idx_bias: int | None = None
    if bias is not None:
        idx_bias = len(inputs_list)
        inputs_list.append(bias)
    idx_sr_seed: int | None = None
    non_diff: list[int] = []
    if sr_seed is not None:
        idx_sr_seed = len(inputs_list)
        inputs_list.append(sr_seed)
        non_diff.append(idx_sr_seed)

    saved: tuple[str, ...] = (xn, wn, sr_n) if sr_n is not None else (xn, wn)
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        xq = nvfp4_quant_dequant_row_np(ctx[xn], use_rht=False, use_sr=False)
        if w2d_b:
            wq = nvfp4_quant_dequant_2d_np(ctx[wn])
        else:
            wq = nvfp4_quant_dequant_row_np(ctx[wn], use_rht=False, use_sr=False)
        y = xq @ wq.T
        if bn is not None:
            y = y + ctx[bn].astype(np.float64)[None, :]
        ctx[on][...] = y.astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        dy_raw = ctx[douts[0]]
        dev_seed = int(np.asarray(ctx[sr_n]).reshape(-1)[0]) & 0xFFFFFFFF if sr_n is not None else 0
        if dins[0] is not None:
            eff_row_seed = (seed_dy_row ^ dev_seed) & 0xFFFFFFFF
            dy_r = nvfp4_quant_dequant_row_np(dy_raw, use_rht=False, use_sr=sr_b, seed=eff_row_seed)
            if w2d_b:
                w_t = nvfp4_quant_dequant_2d_np(ctx[wn]).T
            else:
                w_t = nvfp4_quant_dequant_col_np(ctx[wn], use_rht=False, use_sr=False)
            ctx[dins[0]][...] = (dy_r @ w_t.T).astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            eff_col_seed = (seed_dy_col ^ dev_seed) & 0xFFFFFFFF
            dy_c = nvfp4_quant_dequant_col_np(dy_raw, use_rht=rht_b, use_sr=sr_b, seed=eff_col_seed)
            x_c = nvfp4_quant_dequant_col_np(ctx[xn], use_rht=rht_b, use_sr=False)
            ctx[dins[1]][...] = (dy_c @ x_c.T).astype(ctx[dins[1]].dtype)
        if idx_bias is not None and len(dins) > idx_bias and dins[idx_bias] is not None:
            ctx[dins[idx_bias]][...] = dy_raw.astype(np.float64).sum(axis=0).astype(ctx[dins[idx_bias]].dtype)

    attrs: dict[str, Any] = {
        "has_bias": bias is not None,
        "idx_bias": idx_bias,
        "has_sr_seed": sr_seed is not None,
        "idx_sr_seed": idx_sr_seed,
        "use_rht": rht_b,
        "use_sr_grad": sr_b,
        "weight_2d_block": w2d_b,
        "seed": base_seed,
    }
    if non_diff:
        attrs["_non_diff_inputs"] = tuple(non_diff)

    (out,) = builder.emit(
        "nvfp4_linear",
        inputs=tuple(inputs_list),
        out_specs=(("nv4lin", (m, n), out_dt),),
        saved=saved,
        attrs=attrs,
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


__all__ = [
    "NVFP4_DEFAULT_SIGN_MASK",
    "NVFP4_SEED_SALT_DY_COL",
    "NVFP4_SEED_SALT_DY_ROW",
    "e2m1_decode_np",
    "e2m1_encode_rtn_np",
    "e2m1_pack_u8_np",
    "e2m1_sr_np",
    "e2m1_unpack_u8_np",
    "h16_matrix_np",
    "nvfp4_linear",
    "nvfp4_quant_dequant_2d_np",
    "nvfp4_quant_dequant_col_np",
    "nvfp4_quant_dequant_row_np",
    "nvfp4_tensor_scale_np",
    "rht16_np",
    "swizzle_nvfp4_scales_np",
    "ue4m3_decode_np",
    "ue4m3_encode_np",
    "unswizzle_nvfp4_scales_np",
]
