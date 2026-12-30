# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Independent pure-NumPy ``float64`` reference oracles for Causal Depthwise 1-D Convolution."""
from __future__ import annotations

from typing import Any

import numpy as np

from ._bwd import _sigmoid_f64


def _validate_doc_id_np(doc_id: Any, B: int, T: int, fn_name: str) -> np.ndarray | None:
    if doc_id is None:
        return None
    arr = np.asarray(doc_id)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"{fn_name}: doc_id must have an integer dtype, got {arr.dtype}")
    if arr.shape != (B, T):
        raise ValueError(f"{fn_name}: doc_id must have shape {(B, T)}, got {arr.shape}")
    return arr.astype(np.int64, copy=False)


def _compute_preact_f64(
    x_arr: np.ndarray,
    w_arr: np.ndarray,
    bias_arr: np.ndarray | None,
    doc_arr: np.ndarray | None,
    state_in_arr: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    B, T, D = x_arr.shape
    K = w_arr.shape[1]
    valid_pos = (doc_arr >= 0) if doc_arr is not None else None

    u = np.zeros((B, T, D), dtype=np.float64)
    if bias_arr is not None:
        u = u + bias_arr[None, None, :]

    for k in range(K):
        s = K - 1 - k
        if s == 0:
            x_tap = np.where(valid_pos[:, :, None], x_arr, 0.0) if valid_pos is not None else x_arr
            u = u + x_tap * w_arr[None, None, :, k]
        else:
            if state_in_arr is not None:
                n_st = min(s, T)
                u[:, :n_st, :] = (
                    u[:, :n_st, :]
                    + state_in_arr[:, k : k + n_st, :] * w_arr[None, None, :, k]
                )
            if s < T:
                if doc_arr is not None and valid_pos is not None:
                    same_doc = valid_pos[:, s:] & (doc_arr[:, s:] == doc_arr[:, : T - s])
                    x_slice = np.where(same_doc[:, :, None], x_arr[:, : T - s, :], 0.0)
                else:
                    x_slice = x_arr[:, : T - s, :]
                u[:, s:, :] = u[:, s:, :] + x_slice * w_arr[None, None, :, k]

    return u, valid_pos


def causal_conv1d_reference_f64(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    silu: bool = True,
    doc_id: np.ndarray | None = None,
    conv_state_in: np.ndarray | None = None,
    return_final_state: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Exact pure-NumPy ``float64`` forward oracle for channel-last ``[B, T, D]`` causal conv1d."""
    fn = "causal_conv1d_reference_f64"
    x_arr = np.asarray(x, dtype=np.float64)
    w_arr = np.asarray(weight, dtype=np.float64)
    if x_arr.ndim != 3:
        raise ValueError(f"{fn}: x must be 3-D [B, T, D], got {x_arr.shape}")
    if w_arr.ndim != 2:
        raise ValueError(f"{fn}: weight must be 2-D [D, K], got {w_arr.shape}")
    B, T, D = x_arr.shape
    Dw, K = w_arr.shape
    if B <= 0 or T <= 0 or D <= 0 or K <= 0 or Dw != D:
        raise ValueError(
            f"{fn}: invalid dimensions x={x_arr.shape}, weight={w_arr.shape}"
        )

    bias_arr: np.ndarray | None = None
    if bias is not None:
        bias_arr = np.asarray(bias, dtype=np.float64)
        if bias_arr.shape != (D,):
            raise ValueError(f"{fn}: bias must have shape {(D,)}, got {bias_arr.shape}")
    doc_arr = _validate_doc_id_np(doc_id, B, T, fn)

    if doc_arr is not None and conv_state_in is not None:
        raise ValueError(f"{fn}: conv_state_in is not supported when doc_id is provided")
    if doc_arr is not None and return_final_state:
        raise ValueError(f"{fn}: return_final_state=True is not supported when doc_id is provided")

    state_in_arr: np.ndarray | None = None
    if conv_state_in is not None:
        st_raw = np.asarray(conv_state_in, dtype=np.float64)
        if st_raw.shape == (B, K - 1, D):
            state_in_arr = st_raw
        elif B == 1 and st_raw.shape == (K - 1, D):
            state_in_arr = st_raw[None, :, :]
        else:
            raise ValueError(
                f"{fn}: conv_state_in must have shape {(B, K - 1, D)}"
                f"{f' or {(K - 1, D)}' if B == 1 else ''}, got {st_raw.shape}"
            )

    u, valid_pos = _compute_preact_f64(x_arr, w_arr, bias_arr, doc_arr, state_in_arr)
    if silu:
        sig, _ = _sigmoid_f64(u)
        with np.errstate(invalid="ignore"):
            y = np.where(np.isneginf(u), 0.0, u * sig)
    else:
        y = u

    if valid_pos is not None:
        y = np.where(valid_pos[:, :, None], y, 0.0)
    if not return_final_state:
        return y

    km1 = K - 1
    next_state = np.zeros((B, km1, D), dtype=np.float64)
    if km1 > 0:
        if T >= km1:
            next_state[...] = x_arr[:, T - km1 :, :]
        else:
            if state_in_arr is not None:
                next_state[:, : km1 - T, :] = state_in_arr[:, T:, :]
            next_state[:, km1 - T :, :] = x_arr
    return y, next_state


def causal_conv1d_bwd_reference_f64(
    dy: np.ndarray,
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    silu: bool = True,
    doc_id: np.ndarray | None = None,
) -> dict[str, np.ndarray | None]:
    """Exact pure-NumPy ``float64`` analytic backward oracle for channel-last causal conv1d."""
    fn = "causal_conv1d_bwd_reference_f64"
    dy_arr = np.asarray(dy, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    w_arr = np.asarray(weight, dtype=np.float64)
    if x_arr.ndim != 3:
        raise ValueError(f"{fn}: x must be 3-D [B, T, D], got {x_arr.shape}")
    if dy_arr.shape != x_arr.shape:
        raise ValueError(f"{fn}: dy must have shape {x_arr.shape}, got {dy_arr.shape}")
    if w_arr.ndim != 2:
        raise ValueError(f"{fn}: weight must be 2-D [D, K], got {w_arr.shape}")
    B, T, D = x_arr.shape
    Dw, K = w_arr.shape
    if B <= 0 or T <= 0 or D <= 0 or K <= 0 or Dw != D:
        raise ValueError(
            f"{fn}: invalid dimensions x={x_arr.shape}, weight={w_arr.shape}"
        )

    bias_arr: np.ndarray | None = None
    if bias is not None:
        bias_arr = np.asarray(bias, dtype=np.float64)
        if bias_arr.shape != (D,):
            raise ValueError(f"{fn}: bias must have shape {(D,)}, got {bias_arr.shape}")
    doc_arr = _validate_doc_id_np(doc_id, B, T, fn)

    u, valid_pos = _compute_preact_f64(x_arr, w_arr, bias_arr, doc_arr)
    if silu:
        sig, oms = _sigmoid_f64(u)
        with np.errstate(invalid="ignore"):
            u_clamped = np.where(np.isnan(u), u, np.clip(u, -1000.0, 1000.0))
            dsilu = sig * (1.0 + u_clamped * oms)
        du = dy_arr * dsilu
    else:
        du = dy_arr.copy()

    if valid_pos is not None:
        du = np.where(valid_pos[:, :, None], du, 0.0)

    dx = np.zeros((B, T, D), dtype=np.float64)
    dw = np.zeros((D, K), dtype=np.float64)
    with np.errstate(invalid="ignore"):
        for k in range(K):
            s = K - 1 - k
            if s == 0:
                x_tap = (
                    np.where(valid_pos[:, :, None], x_arr, 0.0)
                    if valid_pos is not None
                    else x_arr
                )
                dx = dx + du * w_arr[None, None, :, k]
                dw[:, k] = np.sum(du * x_tap, axis=(0, 1))
            elif s < T:
                if doc_arr is not None and valid_pos is not None:
                    same_doc = valid_pos[:, s:] & (doc_arr[:, s:] == doc_arr[:, : T - s])
                    du_fwd = np.where(same_doc[:, :, None], du[:, s:, :], 0.0)
                    x_tap = np.where(same_doc[:, :, None], x_arr[:, : T - s, :], 0.0)
                else:
                    du_fwd = du[:, s:, :]
                    x_tap = x_arr[:, : T - s, :]
                dx[:, : T - s, :] = dx[:, : T - s, :] + du_fwd * w_arr[None, None, :, k]
                dw[:, k] = np.sum(du_fwd * x_tap, axis=(0, 1))

    dbias: np.ndarray | None = np.sum(du, axis=(0, 1)) if bias_arr is not None else None
    return {"dx": dx, "dw": dw, "dbias": dbias}


def causal_conv1d_step_reference_f64(
    x_t: np.ndarray,
    weight: np.ndarray,
    conv_state: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    silu: bool = True,
    reset_flag: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact pure-NumPy ``float64`` single-token recurrent decode oracle.

    Takes ``x_t: [B, D]``, ``weight: [D, K]``, and ``conv_state: [B, K - 1, D]`` and returns
    ``(y_t, next_conv_state)`` without mutating ``conv_state``.
    """
    fn = "causal_conv1d_step_reference_f64"
    x_arr = np.asarray(x_t, dtype=np.float64)
    w_arr = np.asarray(weight, dtype=np.float64)
    st_arr = np.asarray(conv_state, dtype=np.float64)
    if x_arr.ndim != 2:
        raise ValueError(f"{fn}: x_t must be 2-D [B, D], got {x_arr.shape}")
    if w_arr.ndim != 2:
        raise ValueError(f"{fn}: weight must be 2-D [D, K], got {w_arr.shape}")
    B, D = x_arr.shape
    Dw, K = w_arr.shape
    if B <= 0 or D <= 0 or K <= 0 or Dw != D:
        raise ValueError(
            f"{fn}: invalid dimensions x_t={x_arr.shape}, weight={w_arr.shape}"
        )
    if st_arr.shape != (B, K - 1, D):
        raise ValueError(
            f"{fn}: conv_state must have shape {(B, K - 1, D)}, got {st_arr.shape}"
        )

    bias_arr: np.ndarray | None = None
    if bias is not None:
        bias_arr = np.asarray(bias, dtype=np.float64)
        if bias_arr.shape != (D,):
            raise ValueError(f"{fn}: bias must have shape {(D,)}, got {bias_arr.shape}")

    if reset_flag is not None:
        rst_arr = np.asarray(reset_flag)
        if rst_arr.dtype != np.bool_ and not np.issubdtype(rst_arr.dtype, np.integer):
            raise TypeError(
                f"{fn}: reset_flag must have an integer or bool dtype, got {rst_arr.dtype}"
            )
        if rst_arr.shape != (B,):
            raise ValueError(f"{fn}: reset_flag must have shape {(B,)}, got {rst_arr.shape}")
        rst_mask = rst_arr != 0
        st_eff = np.where(rst_mask[:, None, None], 0.0, st_arr)
    else:
        st_eff = st_arr

    u = np.zeros((B, D), dtype=np.float64)
    if bias_arr is not None:
        u = u + bias_arr[None, :]
    for k in range(K - 1):
        u = u + st_eff[:, k, :] * w_arr[None, :, k]
    u = u + x_arr * w_arr[None, :, K - 1]

    if silu:
        sig, _ = _sigmoid_f64(u)
        with np.errstate(invalid="ignore"):
            y_t = np.where(np.isneginf(u), 0.0, u * sig)
    else:
        y_t = u

    next_state = np.empty_like(st_eff)
    if K > 2:
        next_state[:, :-1, :] = st_eff[:, 1:, :]
    if K > 1:
        next_state[:, -1, :] = x_arr
    return y_t, next_state
