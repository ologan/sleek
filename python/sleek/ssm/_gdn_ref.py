# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Independent unchunked pure-NumPy ``float64`` reference oracles for Gated DeltaNet."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ._fwd import _validate_doc_id_np


def _resolve_scale_f64(scale: float | None, d_k: int, fn_name: str) -> float:
    if scale is None:
        return 1.0 / math.sqrt(float(d_k))
    s = float(scale)
    if not math.isfinite(s):
        raise ValueError(f"{fn_name}: scale must be finite, got {scale!r}")
    return s


def _validate_gdn_ref_inputs(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    initial_state: Any,
    doc_id: Any,
    scale: float | None,
    fn_name: str,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    float,
]:
    q_arr = np.asarray(q, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    g_arr = np.asarray(g, dtype=np.float64)
    beta_arr = np.asarray(beta, dtype=np.float64)

    if q_arr.ndim != 4:
        raise ValueError(f"{fn_name}: q must be 4-D [B, T, H, d_k], got {q_arr.shape}")
    B, T, H, d_k = q_arr.shape
    if B <= 0 or T <= 0 or H <= 0 or d_k <= 0:
        raise ValueError(f"{fn_name}: invalid q shape {q_arr.shape}")
    if k_arr.shape != (B, T, H, d_k):
        raise ValueError(f"{fn_name}: k must have shape {(B, T, H, d_k)}, got {k_arr.shape}")
    if v_arr.ndim != 4 or v_arr.shape[:3] != (B, T, H) or v_arr.shape[3] <= 0:
        raise ValueError(f"{fn_name}: v must be 4-D [B, T, H, d_v] matching q, got {v_arr.shape}")
    d_v = v_arr.shape[3]
    if g_arr.shape != (B, T, H):
        raise ValueError(f"{fn_name}: g must have shape {(B, T, H)}, got {g_arr.shape}")
    if beta_arr.shape != (B, T, H):
        raise ValueError(f"{fn_name}: beta must have shape {(B, T, H)}, got {beta_arr.shape}")

    init_arr: np.ndarray | None = None
    if initial_state is not None:
        init_arr = np.asarray(initial_state, dtype=np.float64)
        if init_arr.shape != (B, H, d_k, d_v):
            raise ValueError(
                f"{fn_name}: initial_state must have shape {(B, H, d_k, d_v)}, got {init_arr.shape}"
            )

    doc_arr = _validate_doc_id_np(doc_id, B, T, fn_name)
    s_val = _resolve_scale_f64(scale, d_k, fn_name)
    return q_arr, k_arr, v_arr, g_arr, beta_arr, init_arr, doc_arr, s_val


def gated_deltanet_reference_f64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    g: np.ndarray,
    beta: np.ndarray,
    *,
    initial_state: np.ndarray | None = None,
    doc_id: np.ndarray | None = None,
    scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact unchunked pure-NumPy ``float64`` forward oracle for Gated DeltaNet.

    Computes for each step ``t = 0..T-1``:
      - If ``doc_id[b, t] < 0``: ``out[b, t, h] = 0``, ``H_t = 0``.
      - Else if ``doc_id`` is provided and ``t > 0`` and ``doc_id[b, t] != doc_id[b, t-1]``:
        resets entering state ``H_{t-1} = 0`` (and ``alpha_t = 1``), then updates.
      - ``H_t = exp(g_t) * (I - beta_t * k_t @ k_t^T) @ H_{t-1} + beta_t * k_t @ v_t^T``
      - ``o_t^T = (scale * q_t)^T @ H_t``

    Returns ``(out, final_state)`` with shapes ``[B, T, H, d_v]`` and ``[B, H, d_k, d_v]`` in ``float64``.
    """
    fn = "gated_deltanet_reference_f64"
    q_arr, k_arr, v_arr, g_arr, beta_arr, init_arr, doc_arr, s_val = _validate_gdn_ref_inputs(
        q, k, v, g, beta, initial_state, doc_id, scale, fn
    )
    B, T, H, d_k = q_arr.shape
    d_v = v_arr.shape[3]

    state = (
        init_arr.copy()
        if init_arr is not None
        else np.zeros((B, H, d_k, d_v), dtype=np.float64)
    )
    out = np.zeros((B, T, H, d_v), dtype=np.float64)

    for t in range(T):
        if doc_arr is not None:
            valid = doc_arr[:, t] >= 0
            if t == 0:
                carry = valid
            else:
                carry = valid & (doc_arr[:, t] == doc_arr[:, t - 1])
            state_prev = np.where(carry[:, None, None, None], state, 0.0)
            g_eff = np.where(carry[:, None], g_arr[:, t, :], 0.0)
        else:
            valid = None
            state_prev = state
            g_eff = g_arr[:, t, :]

        alpha = np.exp(g_eff)[:, :, None, None]  # [B, H, 1, 1]
        h_dec = alpha * state_prev  # [B, H, d_k, d_v]

        k_t = k_arr[:, t, :, :]  # [B, H, d_k]
        v_t = v_arr[:, t, :, :]  # [B, H, d_v]
        q_t = q_arr[:, t, :, :]  # [B, H, d_k]
        b_t = beta_arr[:, t, :][:, :, None]  # [B, H, 1]

        if valid is not None:
            v_mask = valid[:, None, None]
            k_t = np.where(v_mask, k_t, 0.0)
            v_t = np.where(v_mask, v_t, 0.0)
            q_t = np.where(v_mask, q_t, 0.0)
            b_t = np.where(v_mask, b_t, 0.0)

        v_hat = np.einsum("bhk,bhkv->bhv", k_t, h_dec)
        delta = b_t * (v_t - v_hat)  # [B, H, d_v]
        h_new = h_dec + k_t[:, :, :, None] * delta[:, :, None, :]

        if valid is not None:
            h_new = np.where(valid[:, None, None, None], h_new, 0.0)

        o_t = s_val * np.einsum("bhk,bhkv->bhv", q_t, h_new)
        if valid is not None:
            o_t = np.where(valid[:, None, None], o_t, 0.0)

        out[:, t, :, :] = o_t
        state = h_new

    return out, state


def gated_deltanet_bwd_reference_f64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    g: np.ndarray,
    beta: np.ndarray,
    dout: np.ndarray | None,
    *,
    initial_state: np.ndarray | None = None,
    dfinal_state: np.ndarray | None = None,
    doc_id: np.ndarray | None = None,
    scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Exact unchunked pure-NumPy ``float64`` reverse-mode backward oracle for Gated DeltaNet.

    Returns ``(dq, dk, dv, dg, dbeta, dinitial_state)`` where ``dinitial_state`` is ``None``
    when ``initial_state is None`` and ``float64[B, H, d_k, d_v]`` otherwise.
    """
    fn = "gated_deltanet_bwd_reference_f64"
    q_arr, k_arr, v_arr, g_arr, beta_arr, init_arr, doc_arr, s_val = _validate_gdn_ref_inputs(
        q, k, v, g, beta, initial_state, doc_id, scale, fn
    )
    B, T, H, d_k = q_arr.shape
    d_v = v_arr.shape[3]

    if dout is None:
        dout_arr = np.zeros((B, T, H, d_v), dtype=np.float64)
    else:
        dout_arr = np.asarray(dout, dtype=np.float64)
        if dout_arr.shape != (B, T, H, d_v):
            raise ValueError(f"{fn}: dout must have shape {(B, T, H, d_v)}, got {dout_arr.shape}")

    if dfinal_state is None:
        dfinal_arr = np.zeros((B, H, d_k, d_v), dtype=np.float64)
    else:
        dfinal_arr = np.asarray(dfinal_state, dtype=np.float64)
        if dfinal_arr.shape != (B, H, d_k, d_v):
            raise ValueError(
                f"{fn}: dfinal_state must have shape {(B, H, d_k, d_v)}, got {dfinal_arr.shape}"
            )

    # Forward trajectory saved in float64
    state = (
        init_arr.copy()
        if init_arr is not None
        else np.zeros((B, H, d_k, d_v), dtype=np.float64)
    )
    h_decs = np.empty((T, B, H, d_k, d_v), dtype=np.float64)
    h_news = np.empty((T, B, H, d_k, d_v), dtype=np.float64)
    v_hats = np.empty((T, B, H, d_v), dtype=np.float64)
    deltas = np.empty((T, B, H, d_v), dtype=np.float64)
    alphas = np.empty((T, B, H), dtype=np.float64)
    valids = np.ones((T, B), dtype=bool)
    carries = np.ones((T, B), dtype=bool)

    for t in range(T):
        if doc_arr is not None:
            valid = doc_arr[:, t] >= 0
            carry = valid if t == 0 else (valid & (doc_arr[:, t] == doc_arr[:, t - 1]))
            valids[t] = valid
            carries[t] = carry
            state_prev = np.where(carry[:, None, None, None], state, 0.0)
            g_eff = np.where(carry[:, None], g_arr[:, t, :], 0.0)
        else:
            valid = None
            state_prev = state
            g_eff = g_arr[:, t, :]

        alpha = np.exp(g_eff)  # [B, H]
        h_dec = alpha[:, :, None, None] * state_prev

        k_t = k_arr[:, t, :, :]
        v_t = v_arr[:, t, :, :]
        b_t = beta_arr[:, t, :][:, :, None]
        if valid is not None:
            v_mask = valid[:, None, None]
            k_t = np.where(v_mask, k_t, 0.0)
            v_t = np.where(v_mask, v_t, 0.0)
            b_t = np.where(v_mask, b_t, 0.0)

        v_hat = np.einsum("bhk,bhkv->bhv", k_t, h_dec)
        delta = b_t * (v_t - v_hat)
        h_new = h_dec + k_t[:, :, :, None] * delta[:, :, None, :]
        if valid is not None:
            h_new = np.where(valid[:, None, None, None], h_new, 0.0)

        alphas[t] = alpha
        h_decs[t] = h_dec
        h_news[t] = h_new
        v_hats[t] = v_hat
        deltas[t] = delta
        state = h_new

    dq = np.zeros((B, T, H, d_k), dtype=np.float64)
    dk = np.zeros((B, T, H, d_k), dtype=np.float64)
    dv = np.zeros((B, T, H, d_v), dtype=np.float64)
    dg = np.zeros((B, T, H), dtype=np.float64)
    dbeta = np.zeros((B, T, H), dtype=np.float64)

    dH = dfinal_arr.copy()
    if doc_arr is not None:
        dH = np.where(valids[T - 1][:, None, None, None], dH, 0.0)

    for t in range(T - 1, -1, -1):
        valid = valids[t]
        carry = carries[t]
        v_mask = valid[:, None, None]
        v_mask4 = valid[:, None, None, None]

        q_t = np.where(v_mask, q_arr[:, t, :, :], 0.0)
        k_t = np.where(v_mask, k_arr[:, t, :, :], 0.0)
        v_t = np.where(v_mask, v_arr[:, t, :, :], 0.0)
        b_t = np.where(v_mask, beta_arr[:, t, :][:, :, None], 0.0)
        do_t = np.where(v_mask, dout_arr[:, t, :, :], 0.0)

        h_new = h_news[t]
        h_dec = h_decs[t]
        v_hat = v_hats[t]
        delta = deltas[t]
        alpha = alphas[t]

        # 1. Output o_t = (s * q_t)^T H_t
        dq_t = s_val * np.einsum("bhkv,bhv->bhk", h_new, do_t)
        dH_t = np.where(v_mask4, dH, 0.0) + (s_val * q_t)[:, :, :, None] * do_t[:, :, None, :]

        # 2. H_t = H_dec + k_t @ delta_t^T
        dk_1 = np.einsum("bhkv,bhv->bhk", dH_t, delta)
        ddelta = np.einsum("bhk,bhkv->bhv", k_t, dH_t)

        # 3. delta_t = beta_t * (v_t - v_hat_t)
        dbeta_t = np.sum(ddelta * (v_t - v_hat), axis=-1)
        dv_t = b_t * ddelta
        dv_hat = -dv_t

        # 4. v_hat_t = k_t^T @ H_dec
        dk_2 = np.einsum("bhkv,bhv->bhk", h_dec, dv_hat)
        dH_dec = dH_t + k_t[:, :, :, None] * dv_hat[:, :, None, :]

        # 5. H_dec = exp(g_t) * H_prev
        dg_t = np.sum(dH_dec * h_dec, axis=(-2, -1))
        dg_t = np.where(carry[:, None], dg_t, 0.0)
        dH_prev = np.where(carry[:, None, None, None], alpha[:, :, None, None] * dH_dec, 0.0)

        dq[:, t, :, :] = np.where(v_mask, dq_t, 0.0)
        dk[:, t, :, :] = np.where(v_mask, dk_1 + dk_2, 0.0)
        dv[:, t, :, :] = np.where(v_mask, dv_t, 0.0)
        dg[:, t, :] = dg_t
        dbeta[:, t, :] = np.where(valid[:, None], dbeta_t, 0.0)

        dH = dH_prev

    dinitial_state = dH if init_arr is not None else None
    return dq, dk, dv, dg, dbeta, dinitial_state


def gated_deltanet_step_reference_f64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    g: np.ndarray,
    beta: np.ndarray,
    state: np.ndarray,
    *,
    scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact pure-NumPy ``float64`` single-token recurrent decode oracle for Gated DeltaNet.

    Takes ``q, k: [B, H, d_k]``, ``v: [B, H, d_v]``, ``g, beta: [B, H]``, and
    ``state: [B, H, d_k, d_v]``, returning ``(out, next_state)`` without mutating ``state``.
    """
    fn = "gated_deltanet_step_reference_f64"
    q_arr = np.asarray(q, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    g_arr = np.asarray(g, dtype=np.float64)
    beta_arr = np.asarray(beta, dtype=np.float64)
    st_arr = np.asarray(state, dtype=np.float64)

    if q_arr.ndim != 3:
        raise ValueError(f"{fn}: q must be 3-D [B, H, d_k], got {q_arr.shape}")
    B, H, d_k = q_arr.shape
    if B <= 0 or H <= 0 or d_k <= 0:
        raise ValueError(f"{fn}: invalid q shape {q_arr.shape}")
    if k_arr.shape != (B, H, d_k):
        raise ValueError(f"{fn}: k must have shape {(B, H, d_k)}, got {k_arr.shape}")
    if v_arr.ndim != 3 or v_arr.shape[:2] != (B, H) or v_arr.shape[2] <= 0:
        raise ValueError(f"{fn}: v must be 3-D [B, H, d_v] matching q, got {v_arr.shape}")
    d_v = v_arr.shape[2]
    if g_arr.shape != (B, H):
        raise ValueError(f"{fn}: g must have shape {(B, H)}, got {g_arr.shape}")
    if beta_arr.shape != (B, H):
        raise ValueError(f"{fn}: beta must have shape {(B, H)}, got {beta_arr.shape}")
    if st_arr.shape != (B, H, d_k, d_v):
        raise ValueError(f"{fn}: state must have shape {(B, H, d_k, d_v)}, got {st_arr.shape}")

    s_val = _resolve_scale_f64(scale, d_k, fn)
    alpha = np.exp(g_arr)[:, :, None, None]
    h_dec = alpha * st_arr
    v_hat = np.einsum("bhk,bhkv->bhv", k_arr, h_dec)
    delta = beta_arr[:, :, None] * (v_arr - v_hat)
    next_state = h_dec + k_arr[:, :, :, None] * delta[:, :, None, :]
    out = s_val * np.einsum("bhk,bhkv->bhv", q_arr, next_state)
    return out, next_state


__all__ = [
    "gated_deltanet_bwd_reference_f64",
    "gated_deltanet_reference_f64",
    "gated_deltanet_step_reference_f64",
]
