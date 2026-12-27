# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""2026 HuggingFace norm and gated-activation primitives for ``sleek.autograd``.

Provides exact float64 NumPy reference forward/backward rules and traced graph ops for:
- ``rms_norm_gated(x, z, weight, *, eps=1e-6, unit_offset=False)`` (Qwen3.5 / Mamba-2/3)
- ``geglu(gate, up)`` and ``geglu_packed(gate_up)`` (Gemma 2/3/4)
"""
from __future__ import annotations

import math

import numpy as np

from ._tracer import Var, _active_trace, _promote_dtype

_FLOAT_DTYPES = ("bfloat16", "float16", "float32", "float64")
_GELU_C = math.sqrt(2.0 / math.pi)
_GELU_K = 0.044715


def _sig_np(x: np.ndarray) -> np.ndarray:
    """Overflow-free float64 sigmoid ``1 / (1 + exp(-x))`` for all finite ``x``."""
    ax = np.abs(x)
    ex = np.exp(-ax)
    return np.where(x >= 0.0, 1.0 / (1.0 + ex), ex / (1.0 + ex))


def _silu_and_dsilu_np(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact overflow-free float64 ``(silu(z), d/dz silu(z))``."""
    s = _sig_np(z)
    om_s = _sig_np(-z)
    silu_v = np.where(s == 0.0, 0.0, z * s)
    z_om_s = np.where(om_s == 0.0, 0.0, z * om_s)
    dsilu_v = s * (1.0 + z_om_s)
    return silu_v, dsilu_v


def _gelu_tanh_and_deriv_np(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact overflow-free float64 ``(gelu_tanh(g), d/dg gelu_tanh(g))``."""
    g2 = g * g
    inner = _GELU_C * (g + _GELU_K * (g2 * g))
    t = np.tanh(inner)
    sech2 = 1.0 - t * t
    d_inner = _GELU_C * (1.0 + 3.0 * _GELU_K * g2)
    term = np.where(sech2 == 0.0, 0.0, 0.5 * g * sech2 * d_inner)
    val = 0.5 * g * (1.0 + t)
    deriv = 0.5 * (1.0 + t) + term
    return val, deriv


def rms_norm_gated(
    x: Var,
    z: Var,
    weight: Var,
    *,
    eps: float = 1e-6,
    unit_offset: bool = False,
) -> Var:
    """Fused SiLU-gated RMSNorm ``RMSNorm(x, w_eff, eps) * silu(z)`` (Qwen3.5 / Mamba-2/3).

    Computes ``w_eff = (1 + weight)`` when ``unit_offset=True`` else ``weight``, and
    ``y = x * rsqrt(mean(x^2, -1) + eps) * w_eff * silu(z)`` with exact analytical
    ``(d_x, d_z, d_weight)`` backward and zero ``rstd`` scratch on GPU.
    """
    if x.ndim < 2:
        raise ValueError(f"rms_norm_gated expects x with ndim >= 2, got shape {x.shape}")
    if z.shape != x.shape:
        raise ValueError(f"rms_norm_gated: z shape {z.shape} != x shape {x.shape}")
    if x.dtype not in _FLOAT_DTYPES:
        raise TypeError(f"rms_norm_gated expects floating x dtype in {_FLOAT_DTYPES}, got {x.dtype!r}")
    if z.dtype != x.dtype:
        raise TypeError(f"rms_norm_gated requires matching x and z dtypes, got {x.dtype!r} and {z.dtype!r}")
    if weight.ndim != 1 or int(weight.shape[0]) != int(x.shape[-1]):
        raise ValueError(f"rms_norm_gated expects weight:[{x.shape[-1]}], got {weight.shape}")
    if weight.dtype not in _FLOAT_DTYPES:
        raise TypeError(f"rms_norm_gated expects floating weight dtype in {_FLOAT_DTYPES}, got {weight.dtype!r}")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f < 0.0:
        raise ValueError(f"rms_norm_gated expects finite eps >= 0, got {eps!r}")

    uo = bool(unit_offset)
    builder = _active_trace()
    xn, zn, wn = x.name, z.name, weight.name
    x_shape = tuple(int(s) for s in x.shape)
    d = int(x_shape[-1])
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        xv = ctx[xn].astype(np.float64).reshape(-1, d)
        zv = ctx[zn].astype(np.float64).reshape(-1, d)
        wv = ctx[wn].astype(np.float64)
        w_eff = (1.0 + wv) if uo else wv
        rstd = 1.0 / np.sqrt(np.mean(xv * xv, axis=-1, keepdims=True) + eps_f)
        silu_z, _ = _silu_and_dsilu_np(zv)
        yv = (xv * rstd * w_eff[None, :]) * silu_z
        ctx[on][...] = yv.reshape(x_shape).astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is None and dins[1] is None and dins[2] is None:
            return
        dy = ctx[douts[0]].astype(np.float64).reshape(-1, d)
        xv = ctx[xn].astype(np.float64).reshape(-1, d)
        zv = ctx[zn].astype(np.float64).reshape(-1, d)
        wv = ctx[wn].astype(np.float64)
        w_eff = (1.0 + wv) if uo else wv
        rstd = 1.0 / np.sqrt(np.mean(xv * xv, axis=-1, keepdims=True) + eps_f)
        x_hat = xv * rstd
        s_z, ds_z = _silu_and_dsilu_np(zv)
        g_rms = dy * s_z

        if dins[2] is not None:
            ctx[dins[2]][...] = np.sum(g_rms * x_hat, axis=0).astype(ctx[dins[2]].dtype)
        if dins[1] is not None:
            u = x_hat * w_eff[None, :]
            dz = dy * u * ds_z
            ctx[dins[1]][...] = dz.reshape(x_shape).astype(ctx[dins[1]].dtype)
        if dins[0] is not None:
            gw = g_rms * w_eff[None, :]
            dot = np.mean(gw * x_hat, axis=-1, keepdims=True)
            dx = rstd * (gw - x_hat * dot)
            ctx[dins[0]][...] = dx.reshape(x_shape).astype(ctx[dins[0]].dtype)

    (out,) = builder.emit(
        "rms_norm_gated",
        inputs=(x, z, weight),
        out_specs=(("rms_norm_gated", x.shape, x.dtype),),
        saved=(xn, zn, wn),
        attrs={"eps": eps_f, "unit_offset": uo},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def geglu(gate: Var, up: Var) -> Var:
    """Fused GeGLU ``gelu_tanh(gate) * up`` with exact analytical ``(dgate, dup)`` backward (Gemma 2/3/4)."""
    if gate.ndim < 1:
        raise ValueError(f"geglu expects ndim >= 1, got shape {gate.shape}")
    if gate.shape != up.shape:
        raise ValueError(f"geglu: gate shape {gate.shape} != up shape {up.shape}")
    if gate.dtype not in _FLOAT_DTYPES or up.dtype not in _FLOAT_DTYPES:
        raise TypeError(f"geglu expects floating dtypes in {_FLOAT_DTYPES}, got {gate.dtype!r} and {up.dtype!r}")
    builder = _active_trace()
    gn, un = gate.name, up.name
    out_dt = _promote_dtype(gate.dtype, up.dtype)
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        gv = ctx[gn].astype(np.float64)
        uv = ctx[un].astype(np.float64)
        g_act, _ = _gelu_tanh_and_deriv_np(gv)
        ctx[on][...] = (g_act * uv).astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is None and dins[1] is None:
            return
        dy = ctx[douts[0]].astype(np.float64)
        gv = ctx[gn].astype(np.float64)
        uv = ctx[un].astype(np.float64)
        g_act, g_deriv = _gelu_tanh_and_deriv_np(gv)
        if dins[0] is not None:
            ctx[dins[0]][...] = (dy * uv * g_deriv).astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            ctx[dins[1]][...] = (dy * g_act).astype(ctx[dins[1]].dtype)

    (out,) = builder.emit(
        "geglu",
        inputs=(gate, up),
        out_specs=(("geglu", gate.shape, out_dt),),
        saved=(gn, un),
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def geglu_packed(gate_up: Var) -> Var:
    """Fused GeGLU on a packed ``(..., 2 * D)`` tensor: ``gelu_tanh(gate_up[..., :D]) * gate_up[..., D:]``.

    Exact Gemma 2/3/4 twin of ``swiglu_packed`` with analytical backward and automatic BF16 + Row-MX8
    fusion when feeding ``mxfp8_linear``.
    """
    if gate_up.ndim < 2:
        raise ValueError(f"geglu_packed expects ndim >= 2 with even last dim, got shape {gate_up.shape}")
    if gate_up.dtype not in _FLOAT_DTYPES:
        raise TypeError(f"geglu_packed expects floating dtype in {_FLOAT_DTYPES}, got {gate_up.dtype!r}")
    last_dim = int(gate_up.shape[-1])
    if last_dim <= 0 or (last_dim % 2) != 0:
        raise ValueError(f"geglu_packed expects positive even last dim, got shape {gate_up.shape}")
    d = last_dim // 2
    out_shape = (*gate_up.shape[:-1], d)
    builder = _active_trace()
    gun = gate_up.name
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        gu = ctx[gun].astype(np.float64)
        gv = gu[..., :d]
        uv = gu[..., d:]
        g_act, _ = _gelu_tanh_and_deriv_np(gv)
        ctx[on][...] = (g_act * uv).astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is None:
            return
        dy = ctx[douts[0]].astype(np.float64)
        gu = ctx[gun].astype(np.float64)
        gv = gu[..., :d]
        uv = gu[..., d:]
        g_act, g_deriv = _gelu_tanh_and_deriv_np(gv)
        d_gu = np.empty_like(gu)
        d_gu[..., :d] = dy * uv * g_deriv
        d_gu[..., d:] = dy * g_act
        ctx[dins[0]][...] = d_gu.astype(ctx[dins[0]].dtype)

    (out,) = builder.emit(
        "geglu_packed",
        inputs=(gate_up,),
        out_specs=(("geglu_packed", out_shape, gate_up.dtype),),
        saved=(gun,),
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


__all__ = [
    "geglu",
    "geglu_packed",
    "rms_norm_gated",
]
