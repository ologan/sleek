# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Independent unchunked pure-NumPy ``float64`` reference oracles for Gated DeltaProduct."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ._fwd import _validate_doc_id_np

_VALID_GDP_NH = (1, 2, 3, 4)


def _resolve_gdp_scale_f64(scale: float | None, d_k: int, fn_name: str) -> float:
    if scale is None:
        return 1.0 / math.sqrt(float(d_k))
    s = float(scale)
    if not math.isfinite(s):
        raise ValueError(f"{fn_name}: scale must be finite, got {scale!r}")
    return s


def _validate_gdp_nh(n_h: int | None, inferred: int, fn_name: str) -> int:
    if n_h is None:
        val = int(inferred)
    else:
        if isinstance(n_h, bool) or not isinstance(n_h, (int, np.integer)):
            raise TypeError(f"{fn_name}: n_h must be an int, got {type(n_h).__name__}")
        val = int(n_h)
        if val != int(inferred):
            raise ValueError(f"{fn_name}: n_h={val} does not match tensor n_h dimension {inferred}")
    if val not in _VALID_GDP_NH:
        raise ValueError(f"{fn_name}: n_h must be in {_VALID_GDP_NH}, got {val}")
    return val


def _validate_gdp_ref_inputs(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    n_h: int | None,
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
    int,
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
        raise ValueError(f"{fn_name}: q must be 4-D [B, T, H_k, d_k], got {q_arr.shape}")
    B, T, H_k, d_k = q_arr.shape
    if B <= 0 or T <= 0 or H_k <= 0 or d_k <= 0:
        raise ValueError(f"{fn_name}: invalid q shape {q_arr.shape}")

    if k_arr.ndim != 5:
        raise ValueError(f"{fn_name}: k must be 5-D [B, T, n_h, H_k, d_k], got {k_arr.shape}")
    nh = _validate_gdp_nh(n_h, k_arr.shape[2], fn_name)
    if k_arr.shape != (B, T, nh, H_k, d_k):
        raise ValueError(f"{fn_name}: k must have shape {(B, T, nh, H_k, d_k)}, got {k_arr.shape}")

    if v_arr.ndim != 5 or v_arr.shape[:3] != (B, T, nh) or v_arr.shape[3] <= 0 or v_arr.shape[4] <= 0:
        raise ValueError(f"{fn_name}: v must be 5-D [B, T, n_h, H_v, d_v], got {v_arr.shape}")
    H_v = v_arr.shape[3]
    d_v = v_arr.shape[4]
    if H_v % H_k != 0:
        raise ValueError(f"{fn_name}: H_v={H_v} must be divisible by H_k={H_k}")

    if g_arr.shape != (B, T, H_v):
        raise ValueError(f"{fn_name}: g must have shape {(B, T, H_v)}, got {g_arr.shape}")
    if beta_arr.shape != (B, T, nh, H_v):
        raise ValueError(f"{fn_name}: beta must have shape {(B, T, nh, H_v)}, got {beta_arr.shape}")

    init_arr: np.ndarray | None = None
    if initial_state is not None:
        init_arr = np.asarray(initial_state, dtype=np.float64)
        if init_arr.shape != (B, H_v, d_k, d_v):
            raise ValueError(
                f"{fn_name}: initial_state must have shape {(B, H_v, d_k, d_v)}, got {init_arr.shape}"
            )

    doc_arr = _validate_doc_id_np(doc_id, B, T, fn_name)
    s_val = _resolve_gdp_scale_f64(scale, d_k, fn_name)
    return q_arr, k_arr, v_arr, g_arr, beta_arr, nh, init_arr, doc_arr, s_val


def gated_deltaproduct_reference_f64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    g: np.ndarray,
    beta: np.ndarray,
    *,
    n_h: int | None = None,
    initial_state: np.ndarray | None = None,
    doc_id: np.ndarray | None = None,
    scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact unchunked pure-NumPy ``float64`` forward oracle for Gated DeltaProduct (Siems et al. 2025).

    Supports GQA-style head broadcast (``H_v % H_k == 0`` with ``h_k = h_v // (H_v // H_k)``),
    unclamped Householder reflections (``beta`` in ``[0, 2]`` or arbitrary finite values),
    and ``doc_id`` isolation:
      - If ``doc_id[b, t] < 0``: writes ``out[b, t] = 0`` and leaves ``S`` untouched.
      - Else if ``t > 0`` and ``doc_id[b, t] != doc_id[b, t - 1]``: resets ``S = 0`` before token ``t``.
      - Applies ``S = exp(g[b, t, h_v]) * S`` then for ``j = 0..n_h-1``:
        ``S = S + outer(k_j, beta_j * (v_j - S^T @ k_j))``.
      - Output: ``out[b, t, h_v] = (q[b, t, h_k] * scale)^T @ S``.

    Returns ``(out, final_state)`` with shapes ``[B, T, H_v, d_v]`` and ``[B, H_v, d_k, d_v]`` in ``float64``.
    """
    fn = "gated_deltaproduct_reference_f64"
    q_arr, k_arr, v_arr, g_arr, beta_arr, nh, init_arr, doc_arr, s_val = _validate_gdp_ref_inputs(
        q, k, v, g, beta, n_h, initial_state, doc_id, scale, fn
    )
    B, T, H_k, d_k = q_arr.shape
    H_v = v_arr.shape[3]
    d_v = v_arr.shape[4]
    gqa = H_v // H_k

    state = (
        init_arr.copy()
        if init_arr is not None
        else np.zeros((B, H_v, d_k, d_v), dtype=np.float64)
    )
    out = np.zeros((B, T, H_v, d_v), dtype=np.float64)

    for t in range(T):
        if doc_arr is not None:
            valid = doc_arr[:, t] >= 0
            reset = (valid & (doc_arr[:, t] != doc_arr[:, t - 1])) if t > 0 else np.zeros(B, dtype=bool)
        else:
            valid = None
            reset = None

        if reset is not None:
            s_work = np.where(reset[:, None, None, None], 0.0, state)
        else:
            s_work = state

        if valid is not None:
            g_t = np.where(valid[:, None], g_arr[:, t, :], 0.0)
        else:
            g_t = g_arr[:, t, :]
        alpha = np.exp(g_t)[:, :, None, None]  # [B, H_v, 1, 1]
        s_cur = alpha * s_work

        for j in range(nh):
            k_j = np.repeat(k_arr[:, t, j, :, :], gqa, axis=1)  # [B, H_v, d_k]
            v_j = v_arr[:, t, j, :, :]  # [B, H_v, d_v]
            b_j = beta_arr[:, t, j, :][:, :, None]  # [B, H_v, 1]
            if valid is not None:
                v_mask = valid[:, None, None]
                k_j = np.where(v_mask, k_j, 0.0)
                v_j = np.where(v_mask, v_j, 0.0)
                b_j = np.where(v_mask, b_j, 0.0)
            pred = np.einsum("bhk,bhkv->bhv", k_j, s_cur)
            delta = b_j * (v_j - pred)
            s_cur = s_cur + k_j[:, :, :, None] * delta[:, :, None, :]

        if valid is not None:
            # Padding tokens (doc_id < 0) leave state untouched and write zero output.
            state = np.where(valid[:, None, None, None], s_cur, state)
        else:
            state = s_cur

        q_t = np.repeat(q_arr[:, t, :, :], gqa, axis=1)  # [B, H_v, d_k]
        o_t = s_val * np.einsum("bhk,bhkv->bhv", q_t, state)
        if valid is not None:
            o_t = np.where(valid[:, None, None], o_t, 0.0)
        out[:, t, :, :] = o_t

    return out, state


def gated_deltaproduct_bwd_reference_f64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    g: np.ndarray,
    beta: np.ndarray,
    dout: np.ndarray | None,
    *,
    n_h: int | None = None,
    initial_state: np.ndarray | None = None,
    dfinal_state: np.ndarray | None = None,
    doc_id: np.ndarray | None = None,
    scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Exact unchunked pure-NumPy ``float64`` reverse-mode backward oracle for Gated DeltaProduct.

    Returns ``(dq, dk, dv, dg, dbeta, dinitial_state)`` where:
      - ``dq``: ``float64[B, T, H_k, d_k]`` (summed across GQA value-head groups)
      - ``dk``: ``float64[B, T, n_h, H_k, d_k]`` (summed across GQA value-head groups)
      - ``dv``: ``float64[B, T, n_h, H_v, d_v]``
      - ``dg``: ``float64[B, T, H_v]``
      - ``dbeta``: ``float64[B, T, n_h, H_v]``
      - ``dinitial_state``: ``None`` when ``initial_state is None``, else ``float64[B, H_v, d_k, d_v]``.
    """
    fn = "gated_deltaproduct_bwd_reference_f64"
    q_arr, k_arr, v_arr, g_arr, beta_arr, nh, init_arr, doc_arr, s_val = _validate_gdp_ref_inputs(
        q, k, v, g, beta, n_h, initial_state, doc_id, scale, fn
    )
    B, T, H_k, d_k = q_arr.shape
    H_v = v_arr.shape[3]
    d_v = v_arr.shape[4]
    gqa = H_v // H_k

    if dout is None:
        dout_arr = np.zeros((B, T, H_v, d_v), dtype=np.float64)
    else:
        dout_arr = np.asarray(dout, dtype=np.float64)
        if dout_arr.shape != (B, T, H_v, d_v):
            raise ValueError(f"{fn}: dout must have shape {(B, T, H_v, d_v)}, got {dout_arr.shape}")

    if dfinal_state is None:
        dfinal_arr = np.zeros((B, H_v, d_k, d_v), dtype=np.float64)
    else:
        dfinal_arr = np.asarray(dfinal_state, dtype=np.float64)
        if dfinal_arr.shape != (B, H_v, d_k, d_v):
            raise ValueError(
                f"{fn}: dfinal_state must have shape {(B, H_v, d_k, d_v)}, got {dfinal_arr.shape}"
            )

    # Save forward trajectory per (t, j) in float64
    state = (
        init_arr.copy()
        if init_arr is not None
        else np.zeros((B, H_v, d_k, d_v), dtype=np.float64)
    )
    s_before_j = np.empty((T, nh, B, H_v, d_k, d_v), dtype=np.float64)
    s_after_t = np.empty((T, B, H_v, d_k, d_v), dtype=np.float64)
    preds = np.empty((T, nh, B, H_v, d_v), dtype=np.float64)
    deltas = np.empty((T, nh, B, H_v, d_v), dtype=np.float64)
    alphas = np.empty((T, B, H_v), dtype=np.float64)
    valids = np.ones((T, B), dtype=bool)
    resets = np.zeros((T, B), dtype=bool)

    for t in range(T):
        if doc_arr is not None:
            valid = doc_arr[:, t] >= 0
            reset = (valid & (doc_arr[:, t] != doc_arr[:, t - 1])) if t > 0 else np.zeros(B, dtype=bool)
            valids[t] = valid
            resets[t] = reset
            s_work = np.where(reset[:, None, None, None], 0.0, state)
            g_t = np.where(valid[:, None], g_arr[:, t, :], 0.0)
        else:
            valid = None
            s_work = state
            g_t = g_arr[:, t, :]

        alpha = np.exp(g_t)
        alphas[t] = alpha
        s_cur = alpha[:, :, None, None] * s_work

        for j in range(nh):
            s_before_j[t, j] = s_cur
            k_j = np.repeat(k_arr[:, t, j, :, :], gqa, axis=1)
            v_j = v_arr[:, t, j, :, :]
            b_j = beta_arr[:, t, j, :][:, :, None]
            if valid is not None:
                v_mask = valid[:, None, None]
                k_j = np.where(v_mask, k_j, 0.0)
                v_j = np.where(v_mask, v_j, 0.0)
                b_j = np.where(v_mask, b_j, 0.0)
            pred = np.einsum("bhk,bhkv->bhv", k_j, s_cur)
            delta = b_j * (v_j - pred)
            preds[t, j] = pred
            deltas[t, j] = delta
            s_cur = s_cur + k_j[:, :, :, None] * delta[:, :, None, :]

        if valid is not None:
            state = np.where(valid[:, None, None, None], s_cur, state)
        else:
            state = s_cur
        s_after_t[t] = state

    dq = np.zeros((B, T, H_k, d_k), dtype=np.float64)
    dk = np.zeros((B, T, nh, H_k, d_k), dtype=np.float64)
    dv = np.zeros((B, T, nh, H_v, d_v), dtype=np.float64)
    dg = np.zeros((B, T, H_v), dtype=np.float64)
    dbeta = np.zeros((B, T, nh, H_v), dtype=np.float64)

    dS = dfinal_arr.copy()

    for t in range(T - 1, -1, -1):
        valid = valids[t]
        reset = resets[t]
        v_mask = valid[:, None, None]
        v_mask4 = valid[:, None, None, None]

        do_t = np.where(v_mask, dout_arr[:, t, :, :], 0.0)
        q_t_rep = np.repeat(q_arr[:, t, :, :], gqa, axis=1)
        q_t_rep = np.where(v_mask, q_t_rep, 0.0)

        # Output: o_t = (s_val * q_t)^T @ S_t (only for valid tokens)
        dq_hv = s_val * np.einsum("bhkv,bhv->bhk", s_after_t[t], do_t)
        dq_hv = np.where(v_mask, dq_hv, 0.0)
        dq[:, t, :, :] = dq_hv.reshape(B, H_k, gqa, d_k).sum(axis=2)

        dS_active = np.where(v_mask4, dS + (s_val * q_t_rep)[:, :, :, None] * do_t[:, :, None, :], 0.0)
        dS_cur = dS_active

        # Reverse through Householder steps j = nh - 1 .. 0
        for j in range(nh - 1, -1, -1):
            k_j = np.where(v_mask, np.repeat(k_arr[:, t, j, :, :], gqa, axis=1), 0.0)
            v_j = np.where(v_mask, v_arr[:, t, j, :, :], 0.0)
            b_j = np.where(v_mask, beta_arr[:, t, j, :][:, :, None], 0.0)
            pred = preds[t, j]
            delta = deltas[t, j]
            s_in = s_before_j[t, j]

            # S_out = S_in + outer(k_j, delta)
            dk_1 = np.einsum("bhkv,bhv->bhk", dS_cur, delta)
            ddelta = np.einsum("bhk,bhkv->bhv", k_j, dS_cur)

            # delta = b_j * (v_j - pred)
            dbeta_j = np.sum(ddelta * (v_j - pred), axis=-1)
            dv_j = b_j * ddelta
            dpred = -dv_j

            # pred = S_in^T @ k_j
            dk_2 = np.einsum("bhkv,bhv->bhk", s_in, dpred)
            dS_cur = dS_cur + k_j[:, :, :, None] * dpred[:, :, None, :]

            dk_hv = np.where(v_mask, dk_1 + dk_2, 0.0)
            dk[:, t, j, :, :] = dk_hv.reshape(B, H_k, gqa, d_k).sum(axis=2)
            dv[:, t, j, :, :] = np.where(v_mask, dv_j, 0.0)
            dbeta[:, t, j, :] = np.where(valid[:, None], dbeta_j, 0.0)

        # Decay: s_before_j[t, 0] = exp(g_t) * s_work (where s_work = 0 if reset else S_{t-1})
        dg_t = np.sum(dS_cur * s_before_j[t, 0], axis=(-2, -1))
        dg_t = np.where((valid & (~reset))[:, None], dg_t, 0.0)
        dg[:, t, :] = dg_t

        # Propagate dS to t - 1:
        #   - if valid and not reset: alpha * dS_cur
        #   - if valid and reset: 0.0 (boundary cut)
        #   - if not valid (doc_id < 0): dS passed through untouched!
        dS_prev_valid = np.where(reset[:, None, None, None], 0.0, alphas[t][:, :, None, None] * dS_cur)
        dS = np.where(v_mask4, dS_prev_valid, dS)

    dinitial_state = dS if init_arr is not None else None
    return dq, dk, dv, dg, dbeta, dinitial_state


def gated_deltaproduct_step_reference_f64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    g: np.ndarray,
    beta: np.ndarray,
    state: np.ndarray,
    *,
    n_h: int | None = None,
    scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact pure-NumPy ``float64`` single-token recurrent decode oracle for Gated DeltaProduct.

    Takes:
      - ``q``: ``[B, H_k, d_k]``
      - ``k``: ``[B, n_h, H_k, d_k]``
      - ``v``: ``[B, n_h, H_v, d_v]``
      - ``g``: ``[B, H_v]``
      - ``beta``: ``[B, n_h, H_v]``
      - ``state``: ``[B, H_v, d_k, d_v]``
    Returns ``(out[B, H_v, d_v], next_state[B, H_v, d_k, d_v])`` without mutating ``state``.
    """
    fn = "gated_deltaproduct_step_reference_f64"
    q_arr = np.asarray(q, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    g_arr = np.asarray(g, dtype=np.float64)
    beta_arr = np.asarray(beta, dtype=np.float64)
    st_arr = np.asarray(state, dtype=np.float64)

    if q_arr.ndim != 3:
        raise ValueError(f"{fn}: q must be 3-D [B, H_k, d_k], got {q_arr.shape}")
    B, H_k, d_k = q_arr.shape
    if B <= 0 or H_k <= 0 or d_k <= 0:
        raise ValueError(f"{fn}: invalid q shape {q_arr.shape}")

    if k_arr.ndim != 4:
        raise ValueError(f"{fn}: k must be 4-D [B, n_h, H_k, d_k], got {k_arr.shape}")
    nh = _validate_gdp_nh(n_h, k_arr.shape[1], fn)
    if k_arr.shape != (B, nh, H_k, d_k):
        raise ValueError(f"{fn}: k must have shape {(B, nh, H_k, d_k)}, got {k_arr.shape}")

    if v_arr.ndim != 4 or v_arr.shape[:2] != (B, nh) or v_arr.shape[2] <= 0 or v_arr.shape[3] <= 0:
        raise ValueError(f"{fn}: v must be 4-D [B, n_h, H_v, d_v], got {v_arr.shape}")
    H_v, d_v = v_arr.shape[2], v_arr.shape[3]
    if H_v % H_k != 0:
        raise ValueError(f"{fn}: H_v={H_v} must be divisible by H_k={H_k}")
    if g_arr.shape != (B, H_v):
        raise ValueError(f"{fn}: g must have shape {(B, H_v)}, got {g_arr.shape}")
    if beta_arr.shape != (B, nh, H_v):
        raise ValueError(f"{fn}: beta must have shape {(B, nh, H_v)}, got {beta_arr.shape}")
    if st_arr.shape != (B, H_v, d_k, d_v):
        raise ValueError(f"{fn}: state must have shape {(B, H_v, d_k, d_v)}, got {st_arr.shape}")

    gqa = H_v // H_k
    s_val = _resolve_gdp_scale_f64(scale, d_k, fn)
    s_cur = np.exp(g_arr)[:, :, None, None] * st_arr
    for j in range(nh):
        k_j = np.repeat(k_arr[:, j, :, :], gqa, axis=1)
        v_j = v_arr[:, j, :, :]
        b_j = beta_arr[:, j, :][:, :, None]
        pred = np.einsum("bhk,bhkv->bhv", k_j, s_cur)
        delta = b_j * (v_j - pred)
        s_cur = s_cur + k_j[:, :, :, None] * delta[:, :, None, :]

    q_rep = np.repeat(q_arr, gqa, axis=1)
    out = s_val * np.einsum("bhk,bhkv->bhv", q_rep, s_cur)
    return out, s_cur


__all__ = [
    "_VALID_GDP_NH",
    "_resolve_gdp_scale_f64",
    "_validate_gdp_nh",
    "gated_deltaproduct_bwd_reference_f64",
    "gated_deltaproduct_reference_f64",
    "gated_deltaproduct_step_reference_f64",
]
