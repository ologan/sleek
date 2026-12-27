# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The number formats the package computes with, in NumPy: BF16, E4M3, E2M1, E8M0 / UE4M3 scales,
and the block-scaled formats MXFP8, MXFP4 and NVFP4 (``FORMATS``) with the 128 x 4 blocked scale layout;
NVFP4's per-tensor scale (``nvfp4_tensor_scale``).
docs/FORMATS.md is the specification; tests/test_formats.py checks the properties it states, and
[ev:oracle-checks] the device instructions they model.
"""
from __future__ import annotations

import numpy as np


# ------------------------------------------------------------------------------ number formats
def bf16_bits(x):
    """float32 -> BF16 bits, round to nearest even (NaN stays a quiet NaN)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    nan = np.isnan(x)
    if nan.any():
        r[nan] = ((u[nan] >> 16) | 0x40).astype(np.uint16)
    return r


def bf16_value(bits):
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def round_bf16(x):
    return bf16_value(bf16_bits(x))


def _e4m3_table():
    """Magnitudes of the 127 finite non-negative E4M3 codes (0x00 .. 0x7e), ascending."""
    out = []
    for c in range(127):
        e, m = c >> 3, c & 7
        out.append(m * 2.0 ** -9 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))
    return np.array(out)


E4M3 = _e4m3_table()


def _rne_minifloat(x, man, bias, emax_code, sub_scale):
    """float32 -> codes of a minifloat with ``man`` mantissa bits and exponent ``bias``, round to nearest
    even, magnitudes above the largest finite code ``emax_code`` saturated to it; NaN and the sign
    are left to the caller.  Normal range: round the FP32 bits at the mantissa boundary (a carry moves
    into the exponent, as RNE requires); subnormal range: rint(a * 2^(bias - 1 + man)), exact."""
    a = np.abs(np.asarray(x, dtype=np.float32))
    bits = a.view(np.uint32).astype(np.int64)
    sh = 23 - man
    rounded = (bits + ((1 << (sh - 1)) - 1) + ((bits >> sh) & 1)) >> sh
    normal = rounded - ((127 - bias) << man)
    with np.errstate(invalid="ignore", over="ignore"):
        sub = np.rint(a.astype(np.float64) * sub_scale)
    small = a < np.float32(2.0 ** (1 - bias))
    code = np.where(small, np.nan_to_num(sub), normal)
    return np.clip(code, 0, emax_code).astype(np.int64)


def e4m3_encode(x):
    """float32 -> E4M3 codes: round to nearest, ties to the even code, finite values saturate to 448
    (cvt.rn.satfinite.e4m3x2.f32; equal on every input of [ev:oracle-checks]).  Bit arithmetic: the
    searchsorted form (``_e4m3_encode_ref``) took 95 % of the oracle at the backward site."""
    x = np.asarray(x, dtype=np.float32)
    code = _rne_minifloat(x, 3, 7, 0x7E, 2.0 ** 9)
    out = (code | (np.signbit(x).astype(np.int64) << 7)).astype(np.uint8)
    return np.where(np.isnan(x), np.uint8(0x7F), out)


def _e4m3_encode_ref(x):
    """float32 -> E4M3 codes: round to nearest, ties to the even code, finite values saturate to 448."""
    x = np.asarray(x, dtype=np.float32)
    a = np.minimum(np.abs(x).astype(np.float64), 448.0)
    hi = np.clip(np.searchsorted(E4M3, a), 0, 126)
    lo = np.clip(hi - 1, 0, 126)
    d_lo, d_hi = a - E4M3[lo], E4M3[hi] - a
    pick = np.where((d_hi < d_lo) | ((d_hi == d_lo) & (hi % 2 == 0)), hi, lo)
    out = (pick | (np.signbit(x).astype(np.int64) << 7)).astype(np.uint8)
    return np.where(np.isnan(x), np.uint8(0x7F), out)          # cvt: NaN stays NaN (S.1111.111)


def e4m3_decode(codes):
    c = np.asarray(codes, dtype=np.uint8).astype(np.int64)
    mag = E4M3[np.minimum(c & 127, 126)]
    mag = np.where((c & 127) == 127, np.nan, mag)
    return np.where(c & 128, -mag, mag)


def _e5m2_table():
    """Magnitudes of the 124 finite non-negative E5M2 codes (0x00 .. 0x7b), ascending."""
    out = []
    for c in range(124):
        e, m = c >> 2, c & 3
        out.append(m * 2.0 ** -16 if e == 0 else (1 + m / 4) * 2.0 ** (e - 15))
    return np.array(out)


E5M2 = _e5m2_table()


def e5m2_encode(x):
    """float32 -> E5M2 codes: round to nearest even, finite saturation to 57344 (cvt.rn.satfinite.e5m2x2.f32)."""
    x = np.asarray(x, dtype=np.float32)
    code = _rne_minifloat(x, 2, 15, 0x7B, 2.0 ** 16)
    out = (code | (np.signbit(x).astype(np.int64) << 7)).astype(np.uint8)
    return np.where(np.isnan(x), np.uint8(0x7F), out)


def e5m2_decode(codes):
    c = np.asarray(codes, dtype=np.uint8).astype(np.int64)
    lo = c & 127
    mag = E5M2[np.minimum(lo, 123)]
    mag = np.where(lo == 124, np.inf, np.where(lo > 124, np.nan, mag))
    return np.where(c & 128, -mag, mag)


def e8m0_value(e):
    """2^(e - 127); byte 0xFF is E8M0's NaN ([OCP]; a block-scaled MMA with it puts NaN in the accumulator: measured,
    [ev:mx-nonfinite-block])."""
    e = np.asarray(e, dtype=np.int64)
    return np.where(e == 255, np.nan, np.ldexp(1.0, e - 127))


def mx_scale(amax, emax=448.0):
    """E8M0 byte of a block: round fl32(amax * fl32(1/emax)) up to a power of two (cvt.rp.ue8m0)."""
    with np.errstate(under="ignore", over="ignore", invalid="ignore"):
        prod = np.multiply(np.asarray(amax, dtype=np.float32), np.float32(1 / emax), dtype=np.float32)
    bits = prod.view(np.uint32)
    field = ((bits >> 23) & 255).astype(np.int64)
    # the smallest power of two at or above the product; E8M0 byte 0 is 2^-127, so an FP32 subnormal at
    # or below 2^-127 (bits 0x00400000) rounds to byte 0, one above it to byte 1 -- as the device's
    # cvt.rp.ue8m0x2.f32 does ([ev:oracle-checks]; user-catalog rceil_cvt gives 1 for every subnormal:
    # [ev:e8m0-subnormal])
    biased = np.where(field == 0, ((bits & 0x7FFFFF) > 0x400000).astype(np.int64),
                      field + ((bits & 0x7FFFFF) != 0))
    biased = np.where(np.isfinite(prod), biased, 255)
    return np.minimum(biased, 255).astype(np.uint8)


# ---- E2M1 (docs/FORMATS.md §4)
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])     # magnitudes of codes 0..7 ([OCP] Table 5)


def e2m1_encode(x):
    """float32 -> E2M1 codes 0..15 as cvt.rn.satfinite.e2m1x2.f32: nearest, ties to the even code;
    finite overflow and infinities saturate to +-6; NaN -> +6 (0x7) [PTX]; the sign of zero is kept."""
    x = np.asarray(x, dtype=np.float32)
    code = _rne_minifloat(x, 1, 1, 7, 2.0)
    out = (code | (np.signbit(x).astype(np.int64) << 3)).astype(np.uint8)
    return np.where(np.isnan(x), np.uint8(0x7), out)


def _e2m1_encode_ref(x):
    """The searchsorted form of e2m1_encode (the reference its tests compare with)."""
    x = np.asarray(x, dtype=np.float32)
    a = np.minimum(np.abs(x).astype(np.float64), 6.0)
    hi = np.clip(np.searchsorted(E2M1, a), 0, 7)
    lo = np.clip(hi - 1, 0, 7)
    d_lo, d_hi = a - E2M1[lo], E2M1[hi] - a
    pick = np.where((d_hi < d_lo) | ((d_hi == d_lo) & (hi % 2 == 0)), hi, lo)
    out = (pick | (np.signbit(x).astype(np.int64) << 3)).astype(np.uint8)
    return np.where(np.isnan(x), np.uint8(0x7), out)


def e2m1_decode(codes):
    c = np.asarray(codes, dtype=np.uint8).astype(np.int64)
    return np.where(c & 8, -E2M1[c & 7], E2M1[c & 7])


def e2m1_pack(codes):
    """Codes along the last axis -> bytes: element 2j in bits 3:0, 2j + 1 in bits 7:4 (measured: the
    library's FP4 tensors and the MMA, [ev:fp4-examples])."""
    c = np.asarray(codes, dtype=np.uint8)
    return (c[..., 0::2] & 15) | ((c[..., 1::2] & 15) << 4)


def e2m1_unpack(packed):
    b = np.asarray(packed, dtype=np.uint8)
    out = np.empty(b.shape[:-1] + (2 * b.shape[-1],), dtype=np.uint8)
    out[..., 0::2], out[..., 1::2] = b & 15, b >> 4
    return out


# ---- block-scaled formats (docs/FORMATS.md is the specification)
class Format:
    """One block-scaled format: element codec, scale codec and rule, block length."""

    def __init__(self, name, block, elem, scale, emax):
        self.name, self.block, self.elem, self.scale, self.emax = name, block, elem, scale, emax
        self.encode, self.decode = {"e4m3": (e4m3_encode, e4m3_decode), "e5m2": (e5m2_encode, e5m2_decode),
                                    "e2m1": (e2m1_encode, e2m1_decode)}[elem]
        self.nan_scale = 0xFF if scale == "ue8m0" else 0x7F     # the scale format's NaN: a non-finite block's byte

    def __repr__(self):
        return f"Format({self.name})"

    def _nv_rne_params(self, amax, norm_const):
        """Exact NumPy mirror of the 9-case ``nv_rne`` device contract (``QFmt.scale_and_rescale``)."""
        a = np.asarray(amax, dtype=np.float32)
        nc = np.float32(norm_const)
        nc_u = np.uint32(nc.view(np.uint32))
        nc_fin = bool((nc_u & np.uint32(0x7FFFFFFF)) < np.uint32(0x7F800000))
        nc_ge0 = nc_fin and bool(nc >= np.float32(0.0))
        nc_pos = nc_fin and bool(nc > np.float32(0.0))
        with np.errstate(under="ignore", over="ignore", invalid="ignore", divide="ignore"):
            p = np.multiply(
                np.multiply(a, np.float32(1.0 / self.emax), dtype=np.float32),
                nc,
                dtype=np.float32,
            )
            # CuTe Float8E4M3FN(p) lowers to cvt.rn.satfinite.e4m3x2.f32:
            # finite and +Inf saturate to 0x00..0x7E (+Inf -> 0x7E = 448.0); NaN -> 0x7F.
            s0 = e4m3_encode(p)
            su = (s0 & np.uint8(0x7F)).astype(np.uint8)
            s_dec = e4m3_decode(s0).astype(np.float32)
            p_ge0 = nc_ge0 & (p >= np.float32(0.0))
            s_pos = nc_pos & (s_dec > np.float32(0.0))
            safe_s = np.where(s_pos, s_dec, np.float32(1.0)).astype(np.float32)
            r_raw = np.divide(nc, safe_s, dtype=np.float32)
            r_u = np.asarray(r_raw, dtype=np.float32).view(np.uint32)
            r_fin = (r_u & np.uint32(0x7FFFFFFF)) < np.uint32(0x7F800000)
            ok_scale = s_pos & r_fin
            b_valid = np.where(s_pos, r_fin, p_ge0)
            b = np.where(b_valid, su, np.uint8(0x7F)).astype(np.uint8)
            rescale = np.where(ok_scale, r_raw, np.float32(0.0)).astype(np.float32)
        return b, ok_scale, rescale

    def scale_of(self, amax, *, norm_const=1.0):
        """Scale byte of each block from its maximum |v| (NaN-propagating: Inf or NaN for a block holding a non-finite
        element, whose byte is then the scale format's NaN, ``nan_scale``: 0xFF E8M0, 0x7F UE4M3).

        For ``nvfp4_rne`` (``rule="nv_rne"``), mirrors the exact 9-case device ``cvt.rn.satfinite.e4m3x2.f32``
        contract with optional ``norm_const`` (including ``+Inf -> 0x7E`` when ``norm_const > 0`` and
        ``norm_const / 448`` is finite).
        """
        if self.name == "nvfp4_rne":
            return self._nv_rne_params(amax, norm_const)[0]
        if norm_const != 1.0:
            raise ValueError(f"norm_const is only supported for nvfp4_rne (got {self.name!r})")
        if self.scale == "ue8m0":                 # MXFP8 and MXFP4 (ours): round up; 255 if not finite
            return mx_scale(amax, self.emax)
        with np.errstate(under="ignore", over="ignore", invalid="ignore"):     # NVFP4 (ours)
            p = np.multiply(np.asarray(amax, dtype=np.float32), np.float32(1 / self.emax), dtype=np.float32)
        s = e4m3_encode(p)                        # cvt.rn.satfinite.e4m3 of a value >= 0
        bump = (e4m3_decode(s) < p) & (s < 0x7E)  # round the scale up: next code (E4M3 is monotonic)
        s = (s + bump).astype(np.uint8)
        # a non-finite maximum: the UE4M3 NaN 0x7F (satfinite would give 448, 0x7E, for an infinite p;, the
        # design answer 10); a finite p never reaches 0x7F (it saturates at 0x7E)
        return np.where(np.isfinite(p), s, np.uint8(self.nan_scale)).astype(np.uint8)

    def scale_value(self, s):
        return e8m0_value(s) if self.scale == "ue8m0" else e4m3_decode(s)

    def element_codes(self, g, s, *, norm_const=1.0):
        """Codes of the blocks ``g`` [..., blocks, block] under their scale bytes ``s`` [..., blocks]."""
        if self.name == "nvfp4_rne":
            nc = np.float32(norm_const)
            nc_u = np.uint32(nc.view(np.uint32))
            nc_fin = bool((nc_u & np.uint32(0x7FFFFFFF)) < np.uint32(0x7F800000))
            nc_pos = nc_fin and bool(nc > np.float32(0.0))
            with np.errstate(under="ignore", over="ignore", invalid="ignore", divide="ignore"):
                s_dec = e4m3_decode(s).astype(np.float32)
                s_pos = nc_pos & (s_dec > np.float32(0.0))
                safe_s = np.where(s_pos, s_dec, np.float32(1.0)).astype(np.float32)
                r_raw = np.divide(nc, safe_s, dtype=np.float32)
                r_u = np.asarray(r_raw, dtype=np.float32).view(np.uint32)
                r_fin = (r_u & np.uint32(0x7FFFFFFF)) < np.uint32(0x7F800000)
                ok_scale = s_pos & r_fin
                f = np.where(ok_scale, r_raw, np.float32(0.0)).astype(np.float32)
                scaled = np.where(
                    ok_scale[..., None],
                    np.multiply(np.asarray(g, dtype=np.float32), f[..., None], dtype=np.float32),
                    np.float32(0.0),
                )
            return self.encode(scaled)
        if norm_const != 1.0:
            raise ValueError(f"norm_const is only supported for nvfp4_rne (got {self.name!r})")
        with np.errstate(under="ignore", over="ignore", invalid="ignore", divide="ignore"):
            if self.scale == "ue8m0":             # v * 2^(127 - e): one exact FP32 multiply (unless subnormal)
                f = np.ldexp(np.float32(1), 127 - s.astype(np.int64)).astype(np.float32)
                if self.name == "mxfp8_e5m2":     # E5M2 saturating rule: scale 255 -> FLT_MAX rescale
                    f = np.where(s == 255, np.float32(3.4028234663852886e+38), f)
            else:                                 # v * fl32(1 / fp32(s)) ([cuBLAS] R = 1/fp32(S_e4m3))
                f = np.divide(np.float32(1), e4m3_decode(s).astype(np.float32), dtype=np.float32)
            scaled = np.multiply(g, f[..., None], dtype=np.float32)
        codes = self.encode(scaled)
        if self.scale == "ue4m3":                 # a zero scale (an all-zero block): every code 0 (ours)
            codes = np.where((s == 0)[..., None], np.uint8(0), codes)
        if self.name == "mxfp8":                  # scale 0xFF (a block holding an Inf or NaN): every code the NaN 0x7F
            codes = np.where((s == 255)[..., None], np.uint8(0x7F), codes)
        if self.elem == "e2m1":                   # the NaN scale (0xFF MXFP4, 0x7F NVFP4; a block holding an Inf or
            codes = np.where((s == self.nan_scale)[..., None], np.uint8(0), codes)   # NaN): every code 0 (E2M1 has no NaN)
        return codes

    def quantise(self, v, axis, *, norm_const=1.0):
        """float32 values -> (codes [unpacked, the input's shape], scale bytes [rows, blocks]); blocks of
        ``block`` along ``axis``; a partial last block is quantised as if padded with zeros ([cuBLAS])."""
        v = np.asarray(v, dtype=np.float32)
        w = np.moveaxis(v, axis, -1)
        rows, k = w.shape
        kp = -(-k // self.block) * self.block
        if kp != k:
            w = np.concatenate([w, np.zeros((rows, kp - k), np.float32)], axis=1)
        g = w.reshape(rows, kp // self.block, self.block)
        # a block holding an Inf or NaN: its maximum is Inf or NaN, its scale byte the scale format's NaN (docs/FORMATS.md;
        # design answers 8 (MXFP8) and 10 (MXFP4, NVFP4))
        with np.errstate(invalid="ignore"):
            if self.name == "mxfp8_e5m2":         # NaN-quiet block max for E5M2
                amax = np.max(np.where(np.isnan(g), np.float32(0.0), np.abs(g)), axis=-1)
            else:
                amax = np.max(np.abs(g), axis=-1)
        s = self.scale_of(amax, norm_const=norm_const)
        codes = self.element_codes(g, s, norm_const=norm_const).reshape(rows, kp)[:, :k]
        return np.moveaxis(codes, -1, axis), s

    def dequantise(self, codes, scales, axis):
        c = np.moveaxis(np.asarray(codes), axis, -1)
        rows, k = c.shape
        sv = np.repeat(self.scale_value(scales), self.block, axis=-1)[:, :k]
        return np.moveaxis(self.decode(c) * sv, -1, axis)


FORMATS = {"mxfp8": Format("mxfp8", 32, "e4m3", "ue8m0", 448.0),
           "mxfp8_e5m2": Format("mxfp8_e5m2", 32, "e5m2", "ue8m0", 57344.0),
           "mxfp4": Format("mxfp4", 32, "e2m1", "ue8m0", 6.0),
           "nvfp4": Format("nvfp4", 16, "e2m1", "ue4m3", 6.0),
           "nvfp4_rne": Format("nvfp4_rne", 16, "e2m1", "ue4m3", 6.0)}


NVFP4_TENSOR_AMAX = 6.0 * 448.0          # 2688: E2M1's maximum times UE4M3's ([NVpaper] B.1, [TE])


def nvfp4_tensor_scale(values=None, *, amax=None):
    """NVFP4's per-tensor FP32 decode scale, the one definition Sleek uses (docs/FORMATS.md §5): fl32(amax / 2688),
    one FP32 division, as [TE]'s s_global = global_amax / (448 * 6) and reference ``nvfp4_per_tensor_scale``. Give the
    tensor's elements (``values``, taken as float32; amax = max |v|, NaN-propagating) or its maximum (``amax=``).

    A non-finite maximum (any element +Inf, -Inf or NaN; an ``amax`` that is Inf or NaN) gives NaN (the owner's
    answer 10); reference gives Inf for an infinite maximum. The scale is 1 when the quotient is 0 (amax = 0, or a
    maximum so small that fl32(amax / 2688) underflows; design answer 13): a scale of 0 would make the block
    scales 0/0, a NaN that reads as a non-finite input, and a refusal would break all-zero tensors.  Kernels do not
    take this scale (the language has no run-time scalar input to a product): it is computed here, outside them."""
    if (values is None) == (amax is None):
        raise ValueError("nvfp4_tensor_scale: give the tensor's values or its amax, one of them")
    with np.errstate(invalid="ignore", over="ignore"):
        a = np.float32(np.max(np.abs(np.asarray(values, dtype=np.float32))) if values is not None else amax)
    if values is None and np.isfinite(a) and a < 0:
        raise ValueError(f"nvfp4_tensor_scale: amax {amax!r} is negative (an amax is max |v|)")
    if not np.isfinite(a):
        return np.float32(np.nan)
    s = np.divide(a, np.float32(NVFP4_TENSOR_AMAX), dtype=np.float32)
    return s if s > 0 else np.float32(1.0)


def nvfp4_quantise_tensor(v, axis):
    """float32 values -> (codes, block scale bytes, tensor scale): the two-level NVFP4 form, composed the plain way
    (docs/FORMATS.md §5, "Ours"): the tensor decode scale ``nvfp4_tensor_scale(v)``, then the block-only rule on
    ``v / scale`` (one FP32 division per element).  Outside every kernel: the tests' reference for the tensor scale's
    cases."""
    v = np.asarray(v, dtype=np.float32)
    s = nvfp4_tensor_scale(v)
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        x = np.divide(v, s, dtype=np.float32)
    codes, scales = FORMATS["nvfp4"].quantise(x, axis)
    return codes, scales, s


def nvfp4_dequantise_tensor(codes, scales, tensor_scale, axis):
    """The values ``nvfp4_quantise_tensor`` stands for: the block-only decode times the tensor scale, in FP32."""
    d = np.asarray(FORMATS["nvfp4"].dequantise(codes, scales, axis), dtype=np.float32)
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        return np.multiply(d, np.float32(tensor_scale), dtype=np.float32)


def mx_quantise(v, axis):
    """float32 values -> (E4M3 codes, E8M0 scales) with 32-element blocks along ``axis`` (MXFP8)."""
    return FORMATS["mxfp8"].quantise(v, axis)


def mx_dequantise(codes, scales, axis):
    return FORMATS["mxfp8"].dequantise(codes, scales, axis)


def unblock_scales(flat, rows, groups):
    """CUTLASS's 128x4 blocked scale layout -> logical [rows, groups]."""
    flat = np.asarray(flat, dtype=np.uint8).reshape(-1)
    r = np.arange(rows)[:, None]
    g = np.arange(groups)[None, :]
    gt = -(-groups // 4)
    off = ((r // 128) * gt + g // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + g % 4
    return flat[off]


def block_scales(s):
    rows, groups = s.shape
    rp, gp = -(-rows // 128) * 128, -(-groups // 4) * 4
    flat = np.zeros(rp * gp, dtype=np.uint8)
    r = np.arange(rows)[:, None]
    g = np.arange(groups)[None, :]
    gt = gp // 4
    off = ((r // 128) * gt + g // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + g % 4
    flat[off] = s
    return flat
