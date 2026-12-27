# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Differentiable RoPE (interleaved & rotate-half, full & partial) and fused ``qk_norm_rope`` ops for ``sleek.autograd``."""
from __future__ import annotations

import math

import numpy as np

from ._tracer import Var, _active_trace


def rope(
    x: Var,
    cos: Var,
    sin: Var,
    *,
    interleaved: bool = True,
    rotary_dim: int | None = None,
) -> Var:
    """Rotary positional embedding supporting interleaved pairs ``(2p, 2p+1)`` and HF ``rotate_half`` ``(p, p+H)``.

    Args:
        x: Tensor of shape ``[M, C]``, ``[B, T, C]``, or ``[B, H_heads, T, D]`` with
            ``prod(x.shape[:-1]) % T == 0``.
        cos: FP32 cosine table of shape ``[T, H_cos]``.
        sin: FP32 sine table of shape ``[T, H_cos]``.
        interleaved: When ``True`` (default), pairs adjacent channels ``(2p, 2p+1)``. When ``False``,
            uses HuggingFace ``rotate_half`` pairing ``(p, p + H_cos)``.
        rotary_dim: Optional partial rotary dimension ``D_rot = 2 * H_cos <= C``. When ``None`` (default),
            preserves multi-head-in-C semantics (``C % (2 * H_cos) == 0``, each chunk of ``2 * H_cos`` rotated
            independently). When provided, rotates ``x[..., :rotary_dim]`` and copies ``x[..., rotary_dim:]``
            unchanged.
    """
    if x.ndim < 2 or cos.ndim != 2 or sin.ndim != 2 or cos.shape != sin.shape:
        raise ValueError(
            f"rope expects x.ndim>=2 and matching 2D cos/sin [T, H], got {x.shape}, {cos.shape}, {sin.shape}"
        )
    t_len, h_len = int(cos.shape[0]), int(cos.shape[1])
    if t_len <= 0 or h_len <= 0:
        raise ValueError(f"rope requires positive cos/sin dims, got {cos.shape}")
    d_rot = 2 * h_len
    m_rows = int(math.prod(x.shape[:-1]))
    c_cols = int(x.shape[-1])
    if (m_rows % t_len) != 0:
        raise ValueError(f"rope shape mismatch: prod(x.shape[:-1])={m_rows} must be a multiple of T={t_len}")

    interleaved_b = bool(interleaved)
    rdim_opt: int | None
    if rotary_dim is None:
        if (c_cols % d_rot) != 0:
            raise ValueError(
                f"rope shape mismatch: x.shape[-1]={c_cols} must be a multiple of 2*H={d_rot} "
                "(or pass rotary_dim=2*H for partial RoPE)"
            )
        rdim_opt = None
        n_heads_in_c = c_cols // d_rot
    else:
        if isinstance(rotary_dim, bool) or not isinstance(rotary_dim, (int, np.integer)):
            raise TypeError(f"rope: rotary_dim must be an int or None, got {type(rotary_dim).__name__}")
        rdim = int(rotary_dim)
        if rdim <= 0 or rdim != d_rot or rdim > c_cols:
            raise ValueError(
                f"rope: rotary_dim ({rdim}) must equal 2*H_cos ({d_rot}) and be <= x.shape[-1] ({c_cols})"
            )
        rdim_opt = rdim
        n_heads_in_c = 1

    builder = _active_trace()
    xn, cn, sn = x.name, cos.name, sin.name
    x_shape = x.shape
    n_rep = m_rows // t_len
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        xv = ctx[xn].astype(np.float64)
        if rdim_opt is None:
            cv = ctx[cn].astype(np.float64).reshape(1, t_len, 1, h_len)
            sv = ctx[sn].astype(np.float64).reshape(1, t_len, 1, h_len)
            if interleaved_b:
                xr = xv.reshape(n_rep, t_len, n_heads_in_c, h_len, 2)
                xe, xo = xr[..., 0], xr[..., 1]
                y = np.empty_like(xr)
                y[..., 0] = cv * xe - sv * xo
                y[..., 1] = sv * xe + cv * xo
            else:
                xr = xv.reshape(n_rep, t_len, n_heads_in_c, 2, h_len)
                x0, x1 = xr[..., 0, :], xr[..., 1, :]
                y = np.empty_like(xr)
                y[..., 0, :] = cv * x0 - sv * x1
                y[..., 1, :] = sv * x0 + cv * x1
            ctx[on][...] = y.reshape(x_shape).astype(ctx[on].dtype)
            return

        x3 = xv.reshape(n_rep, t_len, c_cols)
        y3 = x3.copy()
        cv = ctx[cn].astype(np.float64).reshape(1, t_len, h_len)
        sv = ctx[sn].astype(np.float64).reshape(1, t_len, h_len)
        if interleaved_b:
            xr = x3[:, :, :rdim_opt].reshape(n_rep, t_len, h_len, 2)
            xe, xo = xr[..., 0], xr[..., 1]
            yr = np.empty_like(xr)
            yr[..., 0] = cv * xe - sv * xo
            yr[..., 1] = sv * xe + cv * xo
            y3[:, :, :rdim_opt] = yr.reshape(n_rep, t_len, rdim_opt)
        else:
            x0 = x3[:, :, :h_len]
            x1 = x3[:, :, h_len:rdim_opt]
            y3[:, :, :h_len] = cv * x0 - sv * x1
            y3[:, :, h_len:rdim_opt] = sv * x0 + cv * x1
        ctx[on][...] = y3.reshape(x_shape).astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        dy_raw = ctx[douts[0]].astype(np.float64)
        if rdim_opt is None:
            if interleaved_b:
                dy = dy_raw.reshape(n_rep, t_len, n_heads_in_c, h_len, 2)
                dy0, dy1 = dy[..., 0], dy[..., 1]
            else:
                dy = dy_raw.reshape(n_rep, t_len, n_heads_in_c, 2, h_len)
                dy0, dy1 = dy[..., 0, :], dy[..., 1, :]
            if dins[0] is not None:
                cv = ctx[cn].astype(np.float64).reshape(1, t_len, 1, h_len)
                sv = ctx[sn].astype(np.float64).reshape(1, t_len, 1, h_len)
                dx = np.empty_like(dy)
                if interleaved_b:
                    dx[..., 0] = cv * dy0 + sv * dy1
                    dx[..., 1] = -sv * dy0 + cv * dy1
                else:
                    dx[..., 0, :] = cv * dy0 + sv * dy1
                    dx[..., 1, :] = -sv * dy0 + cv * dy1
                ctx[dins[0]][...] = dx.reshape(x_shape).astype(ctx[dins[0]].dtype)
            if dins[1] is not None or dins[2] is not None:
                xv = ctx[xn].astype(np.float64)
                if interleaved_b:
                    xr = xv.reshape(n_rep, t_len, n_heads_in_c, h_len, 2)
                    x0, x1 = xr[..., 0], xr[..., 1]
                else:
                    xr = xv.reshape(n_rep, t_len, n_heads_in_c, 2, h_len)
                    x0, x1 = xr[..., 0, :], xr[..., 1, :]
                if dins[1] is not None:
                    dc = np.sum(dy0 * x0 + dy1 * x1, axis=(0, 2))
                    ctx[dins[1]][...] = dc.astype(ctx[dins[1]].dtype)
                if dins[2] is not None:
                    ds = np.sum(-dy0 * x1 + dy1 * x0, axis=(0, 2))
                    ctx[dins[2]][...] = ds.astype(ctx[dins[2]].dtype)
            return

        dy3 = dy_raw.reshape(n_rep, t_len, c_cols)
        if interleaved_b:
            dyr = dy3[:, :, :rdim_opt].reshape(n_rep, t_len, h_len, 2)
            dy0, dy1 = dyr[..., 0], dyr[..., 1]
        else:
            dy0 = dy3[:, :, :h_len]
            dy1 = dy3[:, :, h_len:rdim_opt]
        if dins[0] is not None:
            cv = ctx[cn].astype(np.float64).reshape(1, t_len, h_len)
            sv = ctx[sn].astype(np.float64).reshape(1, t_len, h_len)
            dx3 = dy3.copy()
            if interleaved_b:
                dxr = np.empty_like(dyr)
                dxr[..., 0] = cv * dy0 + sv * dy1
                dxr[..., 1] = -sv * dy0 + cv * dy1
                dx3[:, :, :rdim_opt] = dxr.reshape(n_rep, t_len, rdim_opt)
            else:
                dx3[:, :, :h_len] = cv * dy0 + sv * dy1
                dx3[:, :, h_len:rdim_opt] = -sv * dy0 + cv * dy1
            ctx[dins[0]][...] = dx3.reshape(x_shape).astype(ctx[dins[0]].dtype)
        if dins[1] is not None or dins[2] is not None:
            x3 = ctx[xn].astype(np.float64).reshape(n_rep, t_len, c_cols)
            if interleaved_b:
                xr = x3[:, :, :rdim_opt].reshape(n_rep, t_len, h_len, 2)
                x0, x1 = xr[..., 0], xr[..., 1]
            else:
                x0 = x3[:, :, :h_len]
                x1 = x3[:, :, h_len:rdim_opt]
            if dins[1] is not None:
                dc = np.sum(dy0 * x0 + dy1 * x1, axis=0)
                ctx[dins[1]][...] = dc.astype(ctx[dins[1]].dtype)
            if dins[2] is not None:
                ds = np.sum(-dy0 * x1 + dy1 * x0, axis=0)
                ctx[dins[2]][...] = ds.astype(ctx[dins[2]].dtype)

    (out,) = builder.emit(
        "rope",
        inputs=(x, cos, sin),
        out_specs=(("rope", x.shape, x.dtype),),
        saved=(xn, cn, sn),
        attrs={"interleaved": interleaved_b, "rotary_dim": rdim_opt},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def _qknr_norm_fwd_f64(
    x: np.ndarray,
    w: np.ndarray | None,
    *,
    norm: str,
    eps: float,
    unit_offset: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if norm == "rms":
        rstd = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    else:
        rstd = 1.0 / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)
    x_hat = x * rstd
    if norm == "rms" and w is not None:
        w_eff = (w + 1.0) if unit_offset else w
        u = x_hat * w_eff[None, None, None, :]
    else:
        u = x_hat
    return u, x_hat, rstd


def _qknr_rope_fwd_f64(
    u: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    *,
    interleaved: bool,
    d_rot: int,
) -> np.ndarray:
    b_dim, h_dim, t_dim, _d_dim = u.shape
    h_cos = d_rot // 2
    c4 = cos[None, None, :, :]
    s4 = sin[None, None, :, :]
    y = u.copy()
    if interleaved:
        ur = u[..., :d_rot].reshape(b_dim, h_dim, t_dim, h_cos, 2)
        yr = np.empty_like(ur)
        yr[..., 0] = c4 * ur[..., 0] - s4 * ur[..., 1]
        yr[..., 1] = s4 * ur[..., 0] + c4 * ur[..., 1]
        y[..., :d_rot] = yr.reshape(b_dim, h_dim, t_dim, d_rot)
    else:
        u0 = u[..., :h_cos]
        u1 = u[..., h_cos:d_rot]
        y[..., :h_cos] = c4 * u0 - s4 * u1
        y[..., h_cos:d_rot] = s4 * u0 + c4 * u1
    return y


def _qknr_rope_bwd_f64(
    dy: np.ndarray,
    u: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    *,
    interleaved: bool,
    d_rot: int,
    need_cs: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    b_dim, h_dim, t_dim, _d_dim = dy.shape
    h_cos = d_rot // 2
    c4 = cos[None, None, :, :]
    s4 = sin[None, None, :, :]
    g = dy.copy()
    if interleaved:
        dyr = dy[..., :d_rot].reshape(b_dim, h_dim, t_dim, h_cos, 2)
        dy0, dy1 = dyr[..., 0], dyr[..., 1]
        gr = np.empty_like(dyr)
        gr[..., 0] = c4 * dy0 + s4 * dy1
        gr[..., 1] = -s4 * dy0 + c4 * dy1
        g[..., :d_rot] = gr.reshape(b_dim, h_dim, t_dim, d_rot)
        if need_cs:
            ur = u[..., :d_rot].reshape(b_dim, h_dim, t_dim, h_cos, 2)
            u0, u1 = ur[..., 0], ur[..., 1]
            dc = np.sum(dy0 * u0 + dy1 * u1, axis=(0, 1))
            ds = np.sum(-dy0 * u1 + dy1 * u0, axis=(0, 1))
            return g, dc, ds
        return g, None, None

    dy0 = dy[..., :h_cos]
    dy1 = dy[..., h_cos:d_rot]
    g[..., :h_cos] = c4 * dy0 + s4 * dy1
    g[..., h_cos:d_rot] = -s4 * dy0 + c4 * dy1
    if need_cs:
        u0 = u[..., :h_cos]
        u1 = u[..., h_cos:d_rot]
        dc = np.sum(dy0 * u0 + dy1 * u1, axis=(0, 1))
        ds = np.sum(-dy0 * u1 + dy1 * u0, axis=(0, 1))
        return g, dc, ds
    return g, None, None


def _qknr_norm_bwd_f64(
    g: np.ndarray,
    x_hat: np.ndarray,
    rstd: np.ndarray,
    w: np.ndarray | None,
    *,
    norm: str,
    unit_offset: bool,
    need_dx: bool,
    need_dw: bool,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    dw = np.sum(g * x_hat, axis=(0, 1, 2)) if need_dw else None
    if not need_dx:
        return None, dw
    if norm == "rms":
        if w is not None:
            w_eff = (w + 1.0) if unit_offset else w
            gw = g * w_eff[None, None, None, :]
        else:
            gw = g
        dot = np.mean(gw * x_hat, axis=-1, keepdims=True)
        dx = rstd * (gw - x_hat * dot)
    else:
        dot = np.sum(g * x_hat, axis=-1, keepdims=True)
        dx = rstd * (g - x_hat * dot)
    return dx, dw


def qk_norm_rope(
    q: Var,
    k: Var,
    cos: Var,
    sin: Var,
    q_weight: Var | None = None,
    k_weight: Var | None = None,
    *,
    norm: str = "rms",
    eps: float = 1e-6,
    unit_offset: bool = False,
    interleaved: bool = True,
    rotary_dim: int | None = None,
) -> tuple[Var, Var]:
    """Fused QK-Norm (RMSNorm or L2Norm) + RoPE (interleaved or rotate-half, full or partial) on ``[B, H, T, D]``.

    Args:
        q: Query tensor of shape ``[B, H_q, T, D]``.
        k: Key tensor of shape ``[B, H_k, T, D]`` (supports GQA/MQA with ``H_q != H_k``).
        cos: FP32 cosine table of shape ``[T, H_cos]``.
        sin: FP32 sine table of shape ``[T, H_cos]``.
        q_weight: Optional 1-D ``[D]`` RMSNorm weight for queries (forbidden when ``norm="l2"``).
        k_weight: Optional 1-D ``[D]`` RMSNorm weight for keys (forbidden when ``norm="l2"``).
        norm: ``"rms"`` (per-head RMSNorm) or ``"l2"`` (per-head L2 normalization).
        eps: Numerical stability epsilon (default ``1e-6``).
        unit_offset: When ``True`` and ``norm="rms"``, scales by ``(1 + weight)`` (Gemma-style).
        interleaved: ``True`` for ``(2p, 2p+1)`` pairs, ``False`` for HF ``rotate_half`` ``(p, p+H_cos)``.
        rotary_dim: Optional partial rotary dimension ``D_rot = 2 * H_cos <= D`` (defaults to full ``D``).

    Returns:
        ``(q_out, k_out)`` matching ``q`` and ``k`` shapes and dtypes.
    """
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(f"qk_norm_rope expects 4-D [B, H, T, D] q and k, got {q.shape} and {k.shape}")
    b_q, h_q, t_q, d_q = (int(v) for v in q.shape)
    b_k, h_k, t_k, d_k = (int(v) for v in k.shape)
    if (b_q, t_q, d_q) != (b_k, t_k, d_k):
        raise ValueError(f"qk_norm_rope shape mismatch: q={q.shape}, k={k.shape} (B, T, D must match)")
    if b_q <= 0 or h_q <= 0 or h_k <= 0 or t_q <= 0 or d_q < 2:
        raise ValueError(f"qk_norm_rope requires positive B/H/T and D >= 2, got q={q.shape}, k={k.shape}")
    if cos.ndim != 2 or sin.ndim != 2 or cos.shape != sin.shape or int(cos.shape[0]) != t_q:
        raise ValueError(
            f"qk_norm_rope expects matching 2-D cos/sin [T={t_q}, H_cos], got cos={cos.shape}, sin={sin.shape}"
        )
    h_cos = int(cos.shape[1])
    if h_cos <= 0:
        raise ValueError(f"qk_norm_rope requires H_cos > 0, got {cos.shape}")

    norm_s = str(norm).strip().lower()
    if norm_s not in ("rms", "l2"):
        raise ValueError(f"qk_norm_rope: norm must be 'rms' or 'l2', got {norm!r}")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f < 0.0:
        raise ValueError(f"qk_norm_rope: eps must be finite and >= 0, got {eps!r}")
    if norm_s == "l2" and (q_weight is not None or k_weight is not None):
        raise ValueError("qk_norm_rope: q_weight and k_weight are not supported when norm='l2'")

    if q_weight is not None and (q_weight.ndim != 1 or int(q_weight.shape[0]) != d_q):
        raise ValueError(f"qk_norm_rope expects q_weight:[{d_q}], got {q_weight.shape}")
    if k_weight is not None and (k_weight.ndim != 1 or int(k_weight.shape[0]) != d_q):
        raise ValueError(f"qk_norm_rope expects k_weight:[{d_q}], got {k_weight.shape}")

    rdim_opt: int | None
    if rotary_dim is None:
        if 2 * h_cos != d_q:
            raise ValueError(
                f"qk_norm_rope: 2*H_cos ({2 * h_cos}) must equal D ({d_q}) when rotary_dim is None "
                "(or pass rotary_dim=2*H_cos for partial RoPE)"
            )
        d_rot = d_q
        rdim_opt = None
    else:
        if isinstance(rotary_dim, bool) or not isinstance(rotary_dim, (int, np.integer)):
            raise TypeError(f"qk_norm_rope: rotary_dim must be an int or None, got {type(rotary_dim).__name__}")
        d_rot = int(rotary_dim)
        if d_rot != 2 * h_cos or d_rot > d_q:
            raise ValueError(
                f"qk_norm_rope: rotary_dim ({d_rot}) must equal 2*H_cos ({2 * h_cos}) and be <= D ({d_q})"
            )
        rdim_opt = d_rot

    unit_offset_b = bool(unit_offset)
    interleaved_b = bool(interleaved)

    inputs_list: list[Var] = [q, k, cos, sin]
    idx_qw: int | None = None
    idx_kw: int | None = None
    if q_weight is not None:
        idx_qw = len(inputs_list)
        inputs_list.append(q_weight)
    if k_weight is not None:
        idx_kw = len(inputs_list)
        inputs_list.append(k_weight)

    builder = _active_trace()
    qn, kn, cn, sn = q.name, k.name, cos.name, sin.name
    qwn = q_weight.name if q_weight is not None else None
    kwn = k_weight.name if k_weight is not None else None
    out_refs: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        qon, kon = out_refs[0], out_refs[1]
        cv = ctx[cn].astype(np.float64)
        sv = ctx[sn].astype(np.float64)
        qv = ctx[qn].astype(np.float64)
        kv = ctx[kn].astype(np.float64)
        qwv = ctx[qwn].astype(np.float64) if qwn is not None else None
        kwv = ctx[kwn].astype(np.float64) if kwn is not None else None
        uq, _, _ = _qknr_norm_fwd_f64(qv, qwv, norm=norm_s, eps=eps_f, unit_offset=unit_offset_b)
        uk, _, _ = _qknr_norm_fwd_f64(kv, kwv, norm=norm_s, eps=eps_f, unit_offset=unit_offset_b)
        ctx[qon][...] = _qknr_rope_fwd_f64(uq, cv, sv, interleaved=interleaved_b, d_rot=d_rot).astype(ctx[qon].dtype)
        ctx[kon][...] = _qknr_rope_fwd_f64(uk, cv, sv, interleaved=interleaved_b, d_rot=d_rot).astype(ctx[kon].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        qon, kon = out_refs[0], out_refs[1]
        dqo_key = f"d_{qon}" if f"d_{qon}" in douts else None
        dko_key = f"d_{kon}" if f"d_{kon}" in douts else None
        dq_dst = dins[0]
        dk_dst = dins[1]
        dc_dst = dins[2]
        ds_dst = dins[3]
        dqw_dst = dins[idx_qw] if (idx_qw is not None and idx_qw < len(dins)) else None
        dkw_dst = dins[idx_kw] if (idx_kw is not None and idx_kw < len(dins)) else None
        need_cs = (dc_dst is not None) or (ds_dst is not None)

        cv = ctx[cn].astype(np.float64)
        sv = ctx[sn].astype(np.float64)
        dc_acc = np.zeros_like(cv, dtype=np.float64) if need_cs else None
        ds_acc = np.zeros_like(sv, dtype=np.float64) if need_cs else None

        if dqo_key is not None and (dq_dst is not None or dqw_dst is not None or need_cs):
            qv = ctx[qn].astype(np.float64)
            qwv = ctx[qwn].astype(np.float64) if qwn is not None else None
            uq, q_hat, q_rstd = _qknr_norm_fwd_f64(qv, qwv, norm=norm_s, eps=eps_f, unit_offset=unit_offset_b)
            gq, dcq, dsq = _qknr_rope_bwd_f64(
                ctx[dqo_key].astype(np.float64),
                uq,
                cv,
                sv,
                interleaved=interleaved_b,
                d_rot=d_rot,
                need_cs=need_cs,
            )
            if need_cs and dcq is not None and dsq is not None:
                assert dc_acc is not None and ds_acc is not None
                dc_acc += dcq
                ds_acc += dsq
            dq_v, dqw_v = _qknr_norm_bwd_f64(
                gq,
                q_hat,
                q_rstd,
                qwv,
                norm=norm_s,
                unit_offset=unit_offset_b,
                need_dx=(dq_dst is not None),
                need_dw=(dqw_dst is not None),
            )
            if dq_dst is not None and dq_v is not None:
                ctx[dq_dst][...] = dq_v.astype(ctx[dq_dst].dtype)
            if dqw_dst is not None and dqw_v is not None:
                ctx[dqw_dst][...] = dqw_v.astype(ctx[dqw_dst].dtype)
        else:
            if dq_dst is not None:
                ctx[dq_dst].fill(0.0)
            if dqw_dst is not None:
                ctx[dqw_dst].fill(0.0)

        if dko_key is not None and (dk_dst is not None or dkw_dst is not None or need_cs):
            kv = ctx[kn].astype(np.float64)
            kwv = ctx[kwn].astype(np.float64) if kwn is not None else None
            uk, k_hat, k_rstd = _qknr_norm_fwd_f64(kv, kwv, norm=norm_s, eps=eps_f, unit_offset=unit_offset_b)
            gk, dck, dsk = _qknr_rope_bwd_f64(
                ctx[dko_key].astype(np.float64),
                uk,
                cv,
                sv,
                interleaved=interleaved_b,
                d_rot=d_rot,
                need_cs=need_cs,
            )
            if need_cs and dck is not None and dsk is not None:
                assert dc_acc is not None and ds_acc is not None
                dc_acc += dck
                ds_acc += dsk
            dk_v, dkw_v = _qknr_norm_bwd_f64(
                gk,
                k_hat,
                k_rstd,
                kwv,
                norm=norm_s,
                unit_offset=unit_offset_b,
                need_dx=(dk_dst is not None),
                need_dw=(dkw_dst is not None),
            )
            if dk_dst is not None and dk_v is not None:
                ctx[dk_dst][...] = dk_v.astype(ctx[dk_dst].dtype)
            if dkw_dst is not None and dkw_v is not None:
                ctx[dkw_dst][...] = dkw_v.astype(ctx[dkw_dst].dtype)
        else:
            if dk_dst is not None:
                ctx[dk_dst].fill(0.0)
            if dkw_dst is not None:
                ctx[dkw_dst].fill(0.0)

        if dc_dst is not None and dc_acc is not None:
            ctx[dc_dst][...] = dc_acc.astype(ctx[dc_dst].dtype)
        if ds_dst is not None and ds_acc is not None:
            ctx[ds_dst][...] = ds_acc.astype(ctx[ds_dst].dtype)

    out_q, out_k = builder.emit(
        "qk_norm_rope",
        inputs=tuple(inputs_list),
        out_specs=(("qknr_q", q.shape, q.dtype), ("qknr_k", k.shape, k.dtype)),
        saved=tuple(v.name for v in inputs_list),
        attrs={
            "norm": norm_s,
            "eps": eps_f,
            "unit_offset": unit_offset_b,
            "interleaved": interleaved_b,
            "rotary_dim": rdim_opt,
            "idx_qw": idx_qw,
            "idx_kw": idx_kw,
        },
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_refs.extend((out_q.name, out_k.name))
    return out_q, out_k


__all__ = [
    "qk_norm_rope",
    "rope",
]
