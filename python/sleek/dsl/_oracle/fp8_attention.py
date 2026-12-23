# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-NumPy float64 bound-mode FP8 (``E4M3FN``) attention oracle (Layer ``_oracle``)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .._core.softmax_order import FP8_P_BIAS_LOG2, FP8_P_BIAS_SCALE

VALID_V_SCALE_GRANULARITIES: tuple[str, ...] = ("per_channel", "per_head", "per_tensor", "per_block")

_E4M3FN_LUT_F64: np.ndarray | None = None
_E4M3FN_POS_VALS_F64: np.ndarray | None = None


def _get_e4m3fn_tables() -> tuple[np.ndarray, np.ndarray]:
    global _E4M3FN_LUT_F64, _E4M3FN_POS_VALS_F64
    if _E4M3FN_LUT_F64 is not None and _E4M3FN_POS_VALS_F64 is not None:
        return _E4M3FN_LUT_F64, _E4M3FN_POS_VALS_F64

    lut = np.empty(256, dtype=np.float64)
    for bits in range(256):
        sign = -1.0 if (bits & 0x80) else 1.0
        exp = (bits >> 3) & 0x0F
        mant = bits & 0x07
        if exp == 0x0F and mant == 0x07:
            lut[bits] = np.nan
        elif exp == 0:
            lut[bits] = sign * (mant / 8.0) * (2.0**-6)
        else:
            lut[bits] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    pos = lut[:0x7F].copy()  # 127 strictly ascending non-negative finite values (0.0 .. 448.0)
    _E4M3FN_LUT_F64 = lut
    _E4M3FN_POS_VALS_F64 = pos
    return lut, pos


def _quantize_e4m3fn_f64(x_f64: Any) -> np.ndarray:
    """Exact OCP FP8 E4M3FN round-to-nearest-even ``satfinite`` quantization in float64."""
    _, pos = _get_e4m3fn_tables()
    arr = np.asarray(x_f64, dtype=np.float64)
    sign = np.where(np.signbit(arr), -1.0, 1.0)
    ax = np.clip(np.abs(arr), 0.0, 448.0)
    idx_hi = np.searchsorted(pos, ax, side="left")
    idx_hi = np.clip(idx_hi, 0, len(pos) - 1)
    idx_lo = np.maximum(idx_hi - 1, 0)
    v_lo = pos[idx_lo]
    v_hi = pos[idx_hi]
    d_lo = ax - v_lo
    d_hi = v_hi - ax
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx_hi & 1) == 0))
    mag = np.where(choose_hi, v_hi, v_lo)
    out = sign * mag
    return np.where(np.isnan(arr), np.nan, out)


def _decode_fp8_input_f64(arr: Any) -> np.ndarray:
    if hasattr(arr, "cpu") and hasattr(arr, "numpy"):
        arr = arr.cpu().numpy()
    a = np.asarray(arr)
    if a.dtype == np.uint8:
        lut, _ = _get_e4m3fn_tables()
        return lut[a]
    return a.astype(np.float64, copy=False)


def _decode_bf16_input_f64(arr: Any) -> np.ndarray:
    if hasattr(arr, "cpu") and hasattr(arr, "numpy"):
        arr = arr.cpu().numpy()
    a = np.asarray(arr)
    if a.dtype == np.uint16:
        return (a.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)
    return a.astype(np.float64, copy=False)


def _broadcast_head_scale_4d(scale: Any, B: int, H: int, name: str) -> np.ndarray:
    if scale is None:
        return np.ones((B, H, 1, 1), dtype=np.float64)
    if hasattr(scale, "cpu") and hasattr(scale, "numpy"):
        scale = scale.cpu().numpy()
    a = np.asarray(scale, dtype=np.float64)
    if a.ndim == 0 or a.size == 1:
        return np.full((B, H, 1, 1), float(a.reshape(-1)[0]), dtype=np.float64)
    if a.shape == (H,):
        return np.broadcast_to(a[None, :, None, None], (B, H, 1, 1)).copy()
    if a.shape == (B, H):
        return a[:, :, None, None].copy()
    if a.shape == (B, H, 1, 1):
        return a.copy()
    raise ValueError(f"fp8_attention_oracle_f64: incompatible {name} shape {a.shape} for (B={B}, H={H})")


def _expand_v_scale_4d(
    v_scale: Any,
    *,
    B: int,
    Hkv: int,
    TKV: int,
    D: int,
    granularity: str,
    block_kv: int,
) -> np.ndarray:
    if v_scale is None:
        return np.ones((B, Hkv, TKV, D), dtype=np.float64)
    if hasattr(v_scale, "cpu") and hasattr(v_scale, "numpy"):
        v_scale = v_scale.cpu().numpy()
    a = np.asarray(v_scale, dtype=np.float64)
    if a.ndim == 0 or a.size == 1:
        return np.full((B, Hkv, TKV, D), float(a.reshape(-1)[0]), dtype=np.float64)
    if granularity == "per_tensor":
        raise ValueError(f"fp8_attention_oracle_f64: per_tensor v_scale must be scalar/size-1, got {a.shape}")
    if granularity == "per_head":
        if a.shape == (Hkv,):
            return np.broadcast_to(a[None, :, None, None], (B, Hkv, TKV, D)).copy()
        if a.shape == (B, Hkv):
            return np.broadcast_to(a[:, :, None, None], (B, Hkv, TKV, D)).copy()
        if a.shape == (B, Hkv, 1, 1):
            return np.broadcast_to(a, (B, Hkv, TKV, D)).copy()
        raise ValueError(f"fp8_attention_oracle_f64: incompatible per_head v_scale {a.shape}")
    if granularity == "per_channel":
        if a.shape == (D,):
            return np.broadcast_to(a[None, None, None, :], (B, Hkv, TKV, D)).copy()
        if a.shape == (Hkv, D):
            return np.broadcast_to(a[None, :, None, :], (B, Hkv, TKV, D)).copy()
        if a.shape == (B, Hkv, D):
            return np.broadcast_to(a[:, :, None, :], (B, Hkv, TKV, D)).copy()
        if a.shape == (B, Hkv, 1, D):
            return np.broadcast_to(a, (B, Hkv, TKV, D)).copy()
        raise ValueError(f"fp8_attention_oracle_f64: incompatible per_channel v_scale {a.shape}")
    if granularity == "per_block":
        n_blk = (TKV + block_kv - 1) // block_kv
        if a.shape == (Hkv, n_blk):
            a4 = np.broadcast_to(a[None, :, :], (B, Hkv, n_blk))
        elif a.shape == (B, Hkv, n_blk):
            a4 = a
        else:
            raise ValueError(
                f"fp8_attention_oracle_f64: incompatible per_block v_scale {a.shape} "
                f"for (B={B}, Hkv={Hkv}, n_blk={n_blk})"
            )
        k_idx = np.arange(TKV) // block_kv
        expanded = a4[:, :, k_idx]
        return np.broadcast_to(expanded[:, :, :, None], (B, Hkv, TKV, D)).copy()
    raise ValueError(f"fp8_attention_oracle_f64: unsupported v_scale_granularity={granularity!r}")


def fp8_attention_oracle_f64(
    q_fp8: Any,
    k_fp8: Any,
    v_fp8: Any,
    *,
    q_scale: Any = None,
    k_scale: Any = None,
    v_scale: Any = None,
    sm_scale: float | None = None,
    causal: bool = True,
    p_round: str = "e4m3",
    v_scale_granularity: str = "per_channel",
    bf16_diagonal_band: bool = False,
    v_bf16: Any = None,
    block_q: int = 64,
    block_kv: int = 64,
    q_offset: int = 0,
) -> dict[str, Any]:
    """Pure-NumPy float64 bound-mode FP8 (``E4M3FN``) attention oracle."""
    if p_round not in ("e4m3", "bf16", "f16", "none"):
        raise ValueError(f"fp8_attention_oracle_f64: unsupported p_round={p_round!r}")
    if v_scale_granularity not in VALID_V_SCALE_GRANULARITIES:
        raise ValueError(f"fp8_attention_oracle_f64: unsupported v_scale_granularity={v_scale_granularity!r}")

    qf = _decode_fp8_input_f64(q_fp8)
    kf = _decode_fp8_input_f64(k_fp8)
    vf = _decode_fp8_input_f64(v_fp8)
    is_3d = qf.ndim == 3
    if is_3d:
        if kf.ndim != 3 or vf.ndim != 3:
            raise ValueError("fp8_attention_oracle_f64: q, k, v must share rank (all 3-D or all 4-D)")
        qf = np.transpose(qf, (1, 0, 2))[None, :, :, :]
        kf = np.transpose(kf, (1, 0, 2))[None, :, :, :]
        vf = np.transpose(vf, (1, 0, 2))[None, :, :, :]
    elif qf.ndim != 4 or kf.ndim != 4 or vf.ndim != 4:
        raise ValueError(f"fp8_attention_oracle_f64 expects 3-D or 4-D arrays, got {qf.shape}, {kf.shape}, {vf.shape}")

    B, Hq, T, D = qf.shape
    Bk, Hkv, TKV, Dk = kf.shape
    if (Bk, Dk) != (B, D) or vf.shape != (B, Hkv, TKV, D) or (Hq % Hkv) != 0:
        raise ValueError(f"fp8_attention_oracle_f64: incompatible shapes q={qf.shape}, k={kf.shape}, v={vf.shape}")

    eff_sm_scale = (1.0 / math.sqrt(float(D))) if sm_scale is None else float(sm_scale)
    qs = _broadcast_head_scale_4d(q_scale, B, Hq, "q_scale")
    ks = _broadcast_head_scale_4d(k_scale, B, Hkv, "k_scale")
    vs = _expand_v_scale_4d(
        v_scale, B=B, Hkv=Hkv, TKV=TKV, D=D, granularity=v_scale_granularity, block_kv=block_kv
    )

    v_bf16_4d = None
    if bf16_diagonal_band and v_bf16 is not None:
        vb = _decode_bf16_input_f64(v_bf16)
        if is_3d:
            vb = np.transpose(vb, (1, 0, 2))[None, :, :, :]
        if vb.shape != (B, Hkv, TKV, D):
            raise ValueError(f"fp8_attention_oracle_f64: v_bf16 shape {vb.shape} != v shape {(B, Hkv, TKV, D)}")
        v_bf16_4d = vb

    q_deq = qf * qs
    k_deq = kf * ks
    v_deq = vf * vs

    group = Hq // Hkv
    out_f64 = np.zeros((B, Hq, T, D), dtype=np.float64)
    lse_f64 = np.full((B, Hq, T), -np.inf, dtype=np.float64)
    out_pr = np.zeros((B, Hq, T, D), dtype=np.float64)
    lse_pr = np.full((B, Hq, T), -np.inf, dtype=np.float64)

    q_idx = np.arange(T, dtype=np.int64)[:, None] + int(q_offset)
    k_idx = np.arange(TKV, dtype=np.int64)[None, :]
    valid_mask = (k_idx <= q_idx) if causal else np.ones((T, TKV), dtype=bool)
    row_has_valid = np.any(valid_mask, axis=1)

    diag_mask = None
    if bf16_diagonal_band and v_bf16_4d is not None and causal:
        qb_start = (np.arange(T, dtype=np.int64) // int(block_q)) * int(block_q) + int(q_offset)
        kb_end = ((np.arange(TKV, dtype=np.int64) // int(block_kv)) + 1) * int(block_kv)
        diag_mask = kb_end[None, :] > qb_start[:, None]

    ln2 = math.log(2.0)
    log2e = 1.0 / ln2

    for b in range(B):
        for h in range(Hq):
            hk = h // group
            scores = (q_deq[b, h] @ k_deq[b, hk].T) * eff_sm_scale
            masked_scores = np.where(valid_mask, scores, -np.inf)

            m_ideal = np.full(T, -np.inf, dtype=np.float64)
            if np.any(row_has_valid):
                m_ideal[row_has_valid] = np.max(masked_scores[row_has_valid], axis=1)
            safe_s = np.where(valid_mask, scores, 0.0)
            safe_m = np.where(row_has_valid, m_ideal, 0.0)
            shifted = np.where(valid_mask, safe_s - safe_m[:, None], -np.inf)
            exp_s = np.where(valid_mask, np.exp(shifted), 0.0)
            denom = np.sum(exp_s, axis=1)
            safe_d = np.where(denom > 0.0, denom, 1.0)
            probs = np.where(denom[:, None] > 0.0, exp_s / safe_d[:, None], 0.0)
            if diag_mask is not None and v_bf16_4d is not None:
                p_past = np.where(~diag_mask, probs, 0.0)
                p_diag = np.where(diag_mask, probs, 0.0)
                out_f64[b, h] = p_past @ v_deq[b, hk] + p_diag @ v_bf16_4d[b, hk]
            else:
                out_f64[b, h] = probs @ v_deq[b, hk]
            lse_f64[b, h] = np.where(denom > 0.0, m_ideal + np.log(safe_d), -np.inf)

            m_run = np.full(T, -np.inf, dtype=np.float64)
            d_run = np.zeros(T, dtype=np.float64)
            o_run = np.zeros((T, D), dtype=np.float64)
            for k0 in range(0, TKV, int(block_kv)):
                k1 = min(k0 + int(block_kv), TKV)
                vm = valid_mask[:, k0:k1]
                s_blk = np.where(vm, scores[:, k0:k1], -np.inf)
                has_k = np.any(vm, axis=1)
                if not np.any(has_k):
                    continue
                blk_max = np.full(T, -np.inf, dtype=np.float64)
                blk_max[has_k] = np.max(s_blk[has_k], axis=1)
                m_new = np.maximum(m_run, blk_max)
                both_fin = np.isfinite(m_run) & np.isfinite(m_new)
                dm_safe = np.where(both_fin, np.where(both_fin, m_run, 0.0) - np.where(both_fin, m_new, 0.0), 0.0)
                alpha = np.where(both_fin, np.exp2(dm_safe * log2e), 0.0)
                sb_safe = np.where(vm, scores[:, k0:k1], 0.0)
                mn_safe = np.where(np.isfinite(m_new), m_new, 0.0)

                if p_round == "e4m3":
                    p_unq = np.where(vm, np.exp2((sb_safe - mn_safe[:, None]) * log2e + FP8_P_BIAS_LOG2), 0.0)
                    p_q = _quantize_e4m3fn_f64(p_unq)
                elif p_round == "bf16":
                    p_unq = np.where(vm, np.exp2((sb_safe - mn_safe[:, None]) * log2e), 0.0)
                    u32 = p_unq.astype(np.float32).view(np.uint32)
                    rb = ((u32 >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
                    p_q = (((u32 + rb) & np.uint32(0xFFFF0000)).view(np.float32)).astype(np.float64)
                elif p_round == "f16":
                    p_unq = np.where(vm, np.exp2((sb_safe - mn_safe[:, None]) * log2e), 0.0)
                    p_q = p_unq.astype(np.float16).astype(np.float64)
                else:
                    p_unq = np.where(vm, np.exp2((sb_safe - mn_safe[:, None]) * log2e), 0.0)
                    p_q = p_unq

                d_run = d_run * alpha + np.sum(p_unq, axis=1)
                o_run = o_run * alpha[:, None]
                if diag_mask is not None and v_bf16_4d is not None:
                    dm = diag_mask[:, k0:k1]
                    p_u32 = p_unq.astype(np.float32).view(np.uint32)
                    p_rb = ((p_u32 >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
                    p_bf16 = (((p_u32 + p_rb) & np.uint32(0xFFFF0000)).view(np.float32)).astype(np.float64)
                    o_run = o_run + np.where(~dm, p_q, 0.0) @ v_deq[b, hk, k0:k1]
                    o_run = o_run + np.where(dm, p_bf16, 0.0) @ v_bf16_4d[b, hk, k0:k1]
                else:
                    o_run = o_run + p_q @ v_deq[b, hk, k0:k1]
                m_run = m_new

            safe_dr = np.where(d_run > 0.0, d_run, 1.0)
            out_pr[b, h] = np.where(d_run[:, None] > 0.0, o_run / safe_dr[:, None], 0.0)
            bias_nat = (FP8_P_BIAS_LOG2 * ln2) if p_round == "e4m3" else 0.0
            lse_pr[b, h] = np.where(d_run > 0.0, m_run + np.log(safe_dr) - bias_nat, -np.inf)

    if is_3d:
        out_f64 = np.transpose(out_f64[0], (1, 0, 2))
        lse_f64 = lse_f64[0].T
        out_pr = np.transpose(out_pr[0], (1, 0, 2))
        lse_pr = lse_pr[0].T

    diff_o = np.abs(out_pr - out_f64)
    max_abs = float(np.max(diff_o)) if diff_o.size else 0.0
    rmse = float(np.sqrt(np.mean(diff_o * diff_o))) if diff_o.size else 0.0
    fin_lse = np.isfinite(lse_f64) & np.isfinite(lse_pr)
    max_lse_diff = float(np.max(np.abs(lse_pr[fin_lse] - lse_f64[fin_lse]))) if np.any(fin_lse) else 0.0

    bound_atol = max(0.035, 3.0 * max_abs + 0.015)
    bound_atol_p_round = max(0.02, 1.5 * max_abs + 0.01)

    return {
        "out_f64": out_f64,
        "lse_f64": lse_f64,
        "out_p_round": out_pr,
        "lse_p_round": lse_pr,
        "max_abs_diff_f64_vs_p_round": max_abs,
        "rmse_f64_vs_p_round": rmse,
        "max_lse_diff_f64_vs_p_round": max_lse_diff,
        "bound_atol": bound_atol,
        "bound_atol_p_round": bound_atol_p_round,
        "p_round": p_round,
        "p_bias_log2": FP8_P_BIAS_LOG2 if p_round == "e4m3" else 0.0,
        "p_bias_scale": FP8_P_BIAS_SCALE if p_round == "e4m3" else 1.0,
        "v_scale_granularity": v_scale_granularity,
    }


__all__ = [
    "fp8_attention_oracle_f64",
]
