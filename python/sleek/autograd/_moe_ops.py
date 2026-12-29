# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Differentiable zero-sync MoE autograd primitives and FP64 CPU reference rules."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ._kernels._moe import (
    _MAX_EXPERTS,
    _MAX_TOP_K,
    _MOE_ROUTINGS,
    launch_moe_update_bias,
)
from ._tracer import Var, _active_trace, _promote_dtype

_FLOAT_DTYPES = ("float32", "bfloat16", "float16", "float64")
_INT_DTYPES = ("int32", "int64")
_MAX_PERMUTE_TOKENS = 65536
_MAX_GROUPED_EXPERTS = 256


def _require_int(val: Any, name: str, op_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{op_name}: {name} must be an int, got {type(val).__name__}")
    return int(val)


def _routing_probs_f64(z: np.ndarray, routing: str) -> np.ndarray:
    """Numerically stable FP64 softmax or sigmoid probabilities along the last axis."""
    if routing == "softmax":
        mx = np.max(z, axis=-1, keepdims=True)
        ex = np.exp(z - mx)
        return ex / np.sum(ex, axis=-1, keepdims=True)
    return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def moe_router_topk(
    logits: Var,
    top_k: int,
    *,
    routing: str = "softmax",
    norm_topk_prob: bool = True,
    route_scale: float = 1.0,
    score_bias: Var | None = None,
) -> tuple[Var, Var]:
    """Differentiable top-k MoE router with exact stable tie-breaking (smaller expert index wins).

    Args:
        logits: Router logits ``[T, E]`` (``1 <= E <= 512``) in ``float32`` / ``bfloat16`` / ``float16``.
        top_k: Number of experts per token (``1 <= K <= min(16, E)``).
        routing: ``"softmax"`` or ``"sigmoid"`` base probabilities ``p``.
        norm_topk_prob: If ``True``, renormalize selected probabilities ``u_k = p_{i_k}`` by
            ``sum_j u_j + 1e-20`` before multiplying by ``route_scale``.
        route_scale: Scalar multiplier applied to top-k routing weights.
        score_bias: Optional non-differentiable DeepSeek-V3 selection bias ``float32[E]`` added
            to ``p`` solely for top-k selection (``s_e = p_e + score_bias[e]``); gate weights still
            use unbiased ``p_{i_k}``.

    Returns:
        ``(topk_weights, topk_ids)`` with shapes ``(T, K)`` in ``float32`` and ``int32`` respectively.
    """
    if logits.ndim != 2:
        raise ValueError(f"moe_router_topk expects 2-D logits [T, E], got {logits.shape}")
    if logits.dtype not in _FLOAT_DTYPES:
        raise TypeError(f"moe_router_topk expects floating logits, got {logits.dtype!r}")
    t_dim, e_dim = int(logits.shape[0]), int(logits.shape[1])
    if t_dim <= 0:
        raise ValueError(f"moe_router_topk requires T >= 1, got T={t_dim}")
    if not (1 <= e_dim <= _MAX_EXPERTS):
        raise ValueError(f"moe_router_topk requires 1 <= E <= {_MAX_EXPERTS}, got E={e_dim}")
    k_dim = _require_int(top_k, "top_k", "moe_router_topk")
    max_k = min(_MAX_TOP_K, e_dim)
    if not (1 <= k_dim <= max_k):
        raise ValueError(f"moe_router_topk requires 1 <= top_k <= min({_MAX_TOP_K}, E)={max_k}, got top_k={k_dim}")
    eff_routing = str(routing).strip().lower()
    if eff_routing not in _MOE_ROUTINGS:
        raise ValueError(f"moe_router_topk: routing must be 'softmax' or 'sigmoid', got {routing!r}")
    rscale = float(route_scale)
    if not math.isfinite(rscale):
        raise ValueError(f"moe_router_topk: route_scale must be finite, got {route_scale!r}")
    norm_b = bool(norm_topk_prob)

    has_bias = score_bias is not None
    if score_bias is not None:
        if score_bias.ndim != 1 or int(score_bias.shape[0]) != e_dim:
            raise ValueError(
                f"moe_router_topk expects score_bias of shape ({e_dim},), got {score_bias.shape}"
            )
        if score_bias.dtype not in ("float32", "float64"):
            raise TypeError(
                f"moe_router_topk expects float32 score_bias, got {score_bias.dtype!r}"
            )

    builder = _active_trace()
    lg_n = logits.name
    bias_n = score_bias.name if score_bias is not None else None
    out_refs: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        w_out_n, ids_out_n = out_refs[0], out_refs[1]
        z = ctx[lg_n].astype(np.float64)
        p = _routing_probs_f64(z, eff_routing)
        s = p + ctx[bias_n].astype(np.float64)[None, :] if bias_n is not None else p
        ids = np.argsort(-s, axis=-1, kind="stable")[:, :k_dim]
        rows = np.arange(t_dim, dtype=np.int64)[:, None]
        u = p[rows, ids]
        if norm_b:
            s_sum = np.sum(u, axis=-1, keepdims=True) + 1e-20
            w = rscale * u / s_sum
        else:
            w = rscale * u
        ctx[w_out_n][...] = w.astype(ctx[w_out_n].dtype, copy=False)
        ctx[ids_out_n][...] = ids.astype(ctx[ids_out_n].dtype, copy=False)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is None:
            return
        ids_out_n = out_refs[1]
        z = ctx[lg_n].astype(np.float64)
        p = _routing_probs_f64(z, eff_routing)
        ids = ctx[ids_out_n].astype(np.int64)
        g = ctx[douts[0]].astype(np.float64)
        rows = np.arange(t_dim, dtype=np.int64)[:, None]
        u = p[rows, ids]
        if norm_b:
            s_sum = np.sum(u, axis=-1, keepdims=True) + 1e-20
            w = rscale * u / s_sum
            gw = np.sum(g * w, axis=-1, keepdims=True)
            gp = (rscale * g - gw) / s_sum
        else:
            gp = rscale * g
        dp = np.zeros_like(p)
        dp[rows, ids] = gp
        if eff_routing == "softmax":
            dot = np.sum(u * gp, axis=-1, keepdims=True)
            dz = p * (dp - dot)
        else:
            dz = dp * p * (1.0 - p)
        ctx[dins[0]][...] = dz.astype(ctx[dins[0]].dtype, copy=False)

    inputs: tuple[Var, ...] = (logits, score_bias) if score_bias is not None else (logits,)
    attrs: dict[str, Any] = {
        "top_k": k_dim,
        "routing": eff_routing,
        "norm_topk_prob": norm_b,
        "route_scale": rscale,
        "has_bias": has_bias,
        "_non_diff_outputs": (1,),
    }
    if has_bias:
        attrs["_non_diff_inputs"] = (1,)

    w_var, ids_var = builder.emit(
        "moe_router_topk",
        inputs=inputs,
        out_specs=(
            ("moe_topk_w", (t_dim, k_dim), "float32"),
            ("moe_topk_ids", (t_dim, k_dim), "int32"),
        ),
        saved=(lg_n,),
        saved_output_indices=(1,),
        attrs=attrs,
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_refs.extend((w_var.name, ids_var.name))
    return w_var, ids_var


def moe_load_balance_loss(
    logits: Var,
    topk_ids: Var,
    *,
    routing: str = "softmax",
) -> Var:
    """Switch / Qwen3 auxiliary load-balancing loss ``L = (E / T) * sum_{t,e} f_e * p_{t,e}``.

    ``f_e = counts[e] / (T * K)`` is treated as constant w.r.t. differentiation (``topk_ids`` is
    marked non-differentiable), returning a scalar ``(1,)`` ``float32`` loss ``Var``.
    """
    if logits.ndim != 2 or topk_ids.ndim != 2:
        raise ValueError(
            f"moe_load_balance_loss expects 2-D logits [T, E] and topk_ids [T, K], "
            f"got {logits.shape} and {topk_ids.shape}"
        )
    if logits.dtype not in _FLOAT_DTYPES:
        raise TypeError(f"moe_load_balance_loss expects floating logits, got {logits.dtype!r}")
    if topk_ids.dtype not in _INT_DTYPES:
        raise TypeError(f"moe_load_balance_loss expects int32/int64 topk_ids, got {topk_ids.dtype!r}")
    t_dim, e_dim = int(logits.shape[0]), int(logits.shape[1])
    t_ids, k_dim = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    if t_dim <= 0 or t_ids != t_dim:
        raise ValueError(
            f"moe_load_balance_loss: token count mismatch logits={logits.shape} vs topk_ids={topk_ids.shape}"
        )
    if not (1 <= e_dim <= _MAX_EXPERTS):
        raise ValueError(f"moe_load_balance_loss requires 1 <= E <= {_MAX_EXPERTS}, got E={e_dim}")
    if not (1 <= k_dim <= min(_MAX_TOP_K, e_dim)):
        raise ValueError(
            f"moe_load_balance_loss requires 1 <= K <= min({_MAX_TOP_K}, E)={min(_MAX_TOP_K, e_dim)}, got K={k_dim}"
        )
    eff_routing = str(routing).strip().lower()
    if eff_routing not in _MOE_ROUTINGS:
        raise ValueError(f"moe_load_balance_loss: routing must be 'softmax' or 'sigmoid', got {routing!r}")

    builder = _active_trace()
    lg_n, ids_n = logits.name, topk_ids.name
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        z = ctx[lg_n].astype(np.float64)
        p = _routing_probs_f64(z, eff_routing)
        ids = ctx[ids_n].astype(np.int64).ravel()
        counts = np.bincount(ids, minlength=e_dim).astype(np.float64)
        f = counts / float(t_dim * k_dim)
        loss_val = (float(e_dim) / float(t_dim)) * float(np.sum(p * f[None, :], dtype=np.float64))
        ctx[on][0] = loss_val

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is None:
            return
        z = ctx[lg_n].astype(np.float64)
        p = _routing_probs_f64(z, eff_routing)
        ids = ctx[ids_n].astype(np.int64).ravel()
        counts = np.bincount(ids, minlength=e_dim).astype(np.float64)
        dloss = float(ctx[douts[0]].reshape(-1)[0])
        c = (float(e_dim) / float(t_dim)) * (counts / float(t_dim * k_dim)) * dloss
        if eff_routing == "softmax":
            dot = np.sum(p * c[None, :], axis=-1, keepdims=True)
            dz = p * (c[None, :] - dot)
        else:
            dz = c[None, :] * p * (1.0 - p)
        ctx[dins[0]][...] = dz.astype(ctx[dins[0]].dtype, copy=False)

    (out,) = builder.emit(
        "moe_load_balance_loss",
        inputs=(logits, topk_ids),
        out_specs=(("moe_lb_loss", (1,), "float32"),),
        saved=(lg_n, ids_n),
        attrs={
            "routing": eff_routing,
            "top_k": k_dim,
            "_non_diff_inputs": (1,),
        },
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def moe_permute(
    x: Var,
    topk_ids: Var,
    *,
    num_experts: int,
) -> tuple[Var, Var, Var, Var]:
    """100% bitwise-deterministic token permutation into expert-grouped order (zero atomics).

    Args:
        x: Token hidden states ``[T, D]`` (``1 <= T <= 65536``).
        topk_ids: Selected expert IDs ``int32[T, K]`` (``1 <= K <= min(16, E)``).
        num_experts: Total number of experts ``E`` (``1 <= E <= 512``).

    Returns:
        ``(x_perm, expert_offsets, perm, inv_perm)`` where:
          - ``x_perm``: ``[T * K, D]`` (same dtype as ``x``)
          - ``expert_offsets``: ``int32[E + 1]`` with ``offsets[0] == 0`` and ``offsets[E] == T * K``
          - ``perm``: ``int32[T * K]`` matching ``np.argsort(topk_ids.ravel(), kind="stable")``
          - ``inv_perm``: ``int32[T * K]`` inverse permutation satisfying ``inv_perm[perm[s]] == s``
    """
    if x.ndim != 2 or topk_ids.ndim != 2:
        raise ValueError(f"moe_permute expects 2-D x [T, D] and topk_ids [T, K], got {x.shape} and {topk_ids.shape}")
    if x.dtype not in _FLOAT_DTYPES:
        raise TypeError(f"moe_permute expects floating x, got {x.dtype!r}")
    if topk_ids.dtype not in _INT_DTYPES:
        raise TypeError(f"moe_permute expects int32/int64 topk_ids, got {topk_ids.dtype!r}")
    t_dim, d_dim = int(x.shape[0]), int(x.shape[1])
    t_ids, k_dim = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    e_dim = _require_int(num_experts, "num_experts", "moe_permute")
    if not (1 <= t_dim <= _MAX_PERMUTE_TOKENS):
        raise ValueError(f"moe_permute requires 1 <= T <= {_MAX_PERMUTE_TOKENS}, got T={t_dim}")
    if t_ids != t_dim:
        raise ValueError(f"moe_permute: token count mismatch x={x.shape} vs topk_ids={topk_ids.shape}")
    if d_dim <= 0:
        raise ValueError(f"moe_permute requires D >= 1, got D={d_dim}")
    if not (1 <= e_dim <= _MAX_EXPERTS):
        raise ValueError(f"moe_permute requires 1 <= num_experts <= {_MAX_EXPERTS}, got {e_dim}")
    if not (1 <= k_dim <= min(_MAX_TOP_K, e_dim)):
        raise ValueError(
            f"moe_permute requires 1 <= K <= min({_MAX_TOP_K}, E)={min(_MAX_TOP_K, e_dim)}, got K={k_dim}"
        )

    tk = t_dim * k_dim
    builder = _active_trace()
    xn, idsn = x.name, topk_ids.name
    out_refs: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        xp_n, off_n, perm_n, inv_n = out_refs[0], out_refs[1], out_refs[2], out_refs[3]
        flat_ids = ctx[idsn].astype(np.int64).ravel()
        perm_arr = np.argsort(flat_ids, kind="stable").astype(np.int64)
        inv_arr = np.empty(tk, dtype=np.int64)
        inv_arr[perm_arr] = np.arange(tk, dtype=np.int64)
        counts = np.bincount(flat_ids, minlength=e_dim)
        offsets = np.zeros(e_dim + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(counts)
        tok_idx = perm_arr // k_dim
        ctx[xp_n][...] = ctx[xn][tok_idx].astype(ctx[xp_n].dtype, copy=False)
        ctx[off_n][...] = offsets.astype(ctx[off_n].dtype, copy=False)
        ctx[perm_n][...] = perm_arr.astype(ctx[perm_n].dtype, copy=False)
        ctx[inv_n][...] = inv_arr.astype(ctx[inv_n].dtype, copy=False)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is None:
            return
        inv_n = out_refs[3]
        dy = ctx[douts[0]].astype(np.float64)
        inv = ctx[inv_n].astype(np.int64).reshape(t_dim, k_dim)
        dx = dy[inv].sum(axis=1)
        ctx[dins[0]][...] = dx.astype(ctx[dins[0]].dtype, copy=False)

    x_perm, expert_offsets, perm, inv_perm = builder.emit(
        "moe_permute",
        inputs=(x, topk_ids),
        out_specs=(
            ("moe_x_perm", (tk, d_dim), x.dtype),
            ("moe_offsets", (e_dim + 1,), "int32"),
            ("moe_perm", (tk,), "int32"),
            ("moe_inv_perm", (tk,), "int32"),
        ),
        saved=(),
        saved_output_indices=(3,),
        attrs={
            "num_experts": e_dim,
            "top_k": k_dim,
            "_non_diff_inputs": (1,),
            "_non_diff_outputs": (1, 2, 3),
        },
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_refs.extend((x_perm.name, expert_offsets.name, perm.name, inv_perm.name))
    return x_perm, expert_offsets, perm, inv_perm


def moe_unpermute(
    y_perm: Var,
    topk_weights: Var,
    perm: Var,
    inv_perm: Var,
    *,
    top_k: int | None = None,
) -> Var:
    """Zero-atomic weighted MoE unpermutation & combine: ``out[t, d] = sum_k w[t, k] * y_perm[inv_perm[t*K+k], d]``.

    Args:
        y_perm: Expert-grouped outputs ``[T * K, D]``.
        topk_weights: Per-token gate weights ``float32[T, K]``.
        perm: Forward permutation ``int32[T * K]`` from :func:`moe_permute`.
        inv_perm: Inverse permutation ``int32[T * K]`` from :func:`moe_permute`.
        top_k: Optional explicit ``K`` (inferred from ``topk_weights.shape[1]`` when omitted).

    Returns:
        Combined token outputs ``[T, D]`` matching ``y_perm.dtype``.
    """
    if y_perm.ndim != 2 or topk_weights.ndim != 2:
        raise ValueError(
            f"moe_unpermute expects 2-D y_perm [TK, D] and topk_weights [T, K], "
            f"got {y_perm.shape} and {topk_weights.shape}"
        )
    if perm.ndim != 1 or inv_perm.ndim != 1:
        raise ValueError(f"moe_unpermute expects 1-D perm and inv_perm [TK], got {perm.shape} and {inv_perm.shape}")
    if y_perm.dtype not in _FLOAT_DTYPES:
        raise TypeError(f"moe_unpermute expects floating y_perm, got {y_perm.dtype!r}")
    if topk_weights.dtype not in ("float32", "float64"):
        raise TypeError(f"moe_unpermute expects float32 topk_weights, got {topk_weights.dtype!r}")
    if perm.dtype not in _INT_DTYPES or inv_perm.dtype not in _INT_DTYPES:
        raise TypeError(f"moe_unpermute expects int32 perm/inv_perm, got {perm.dtype!r}, {inv_perm.dtype!r}")

    tk, d_dim = int(y_perm.shape[0]), int(y_perm.shape[1])
    t_dim, k_inferred = int(topk_weights.shape[0]), int(topk_weights.shape[1])
    k_dim = k_inferred if top_k is None else _require_int(top_k, "top_k", "moe_unpermute")
    if k_dim != k_inferred:
        raise ValueError(f"moe_unpermute: top_k={k_dim} does not match topk_weights.shape[1]={k_inferred}")
    if not (1 <= k_dim <= _MAX_TOP_K):
        raise ValueError(f"moe_unpermute requires 1 <= top_k <= {_MAX_TOP_K}, got {k_dim}")
    if t_dim <= 0 or d_dim <= 0:
        raise ValueError(f"moe_unpermute requires T >= 1 and D >= 1, got T={t_dim}, D={d_dim}")
    if t_dim * k_dim != tk or int(perm.shape[0]) != tk or int(inv_perm.shape[0]) != tk:
        raise ValueError(
            f"moe_unpermute shape mismatch: y_perm={y_perm.shape}, topk_weights={topk_weights.shape}, "
            f"perm={perm.shape}, inv_perm={inv_perm.shape}"
        )

    builder = _active_trace()
    yp_n, w_n, perm_n, inv_n = y_perm.name, topk_weights.name, perm.name, inv_perm.name
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        yp = ctx[yp_n].astype(np.float64)
        w = ctx[w_n].astype(np.float64)
        inv = ctx[inv_n].astype(np.int64).reshape(t_dim, k_dim)
        out = np.einsum("tk,tkd->td", w, yp[inv])
        ctx[on][...] = out.astype(ctx[on].dtype, copy=False)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        dout = ctx[douts[0]].astype(np.float64)
        if dins[0] is not None:
            p_idx = ctx[perm_n].astype(np.int64)
            t_idx = p_idx // k_dim
            w_flat = ctx[w_n].astype(np.float64).reshape(-1)
            dyp = w_flat[p_idx, None] * dout[t_idx]
            ctx[dins[0]][...] = dyp.astype(ctx[dins[0]].dtype, copy=False)
        if dins[1] is not None:
            yp = ctx[yp_n].astype(np.float64)
            inv = ctx[inv_n].astype(np.int64).reshape(t_dim, k_dim)
            dw = np.einsum("td,tkd->tk", dout, yp[inv])
            ctx[dins[1]][...] = dw.astype(ctx[dins[1]].dtype, copy=False)

    (out,) = builder.emit(
        "moe_unpermute",
        inputs=(y_perm, topk_weights, perm, inv_perm),
        out_specs=(("moe_unperm", (t_dim, d_dim), y_perm.dtype),),
        saved=(yp_n, w_n, perm_n, inv_n),
        attrs={
            "top_k": k_dim,
            "_non_diff_inputs": (2, 3),
        },
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def grouped_linear(x: Var, weight: Var, offsets: Var) -> Var:
    """Device-offset grouped linear projection: for each expert ``e``, ``y[s0:s1] = x[s0:s1] @ weight[e].T``.

    Args:
        x: Expert-grouped activations ``[TK, K]`` (``K % 8 == 0``, ``bfloat16`` on GPU).
        weight: Stacked expert weights ``[E, N, K]`` (``1 <= E <= 256``, ``N % 8 == 0``, ``bfloat16`` on GPU).
        offsets: Monotonic device offsets ``int32[E + 1]`` with ``offsets[0] == 0`` and ``offsets[E] == TK``.

    Returns:
        Output tensor ``[TK, N]`` (zero host syncs, CUDA-Graph-capturable even under dynamic offsets).
    """
    if x.ndim != 2:
        raise ValueError(f"grouped_linear expects 2-D x [TK, K], got {x.shape}")
    if weight.ndim != 3:
        raise ValueError(f"grouped_linear expects 3-D weight [E, N, K], got {weight.shape}")
    if x.dtype not in _FLOAT_DTYPES or weight.dtype not in _FLOAT_DTYPES:
        raise TypeError(f"grouped_linear expects floating x and weight, got {x.dtype!r}, {weight.dtype!r}")
    tk, k_dim = int(x.shape[0]), int(x.shape[1])
    e_dim, n_dim, wk_dim = int(weight.shape[0]), int(weight.shape[1]), int(weight.shape[2])
    if tk <= 0:
        raise ValueError(f"grouped_linear requires TK >= 1, got TK={tk}")
    if not (1 <= e_dim <= _MAX_GROUPED_EXPERTS):
        raise ValueError(f"grouped_linear requires 1 <= E <= {_MAX_GROUPED_EXPERTS}, got E={e_dim}")
    if wk_dim != k_dim:
        raise ValueError(f"grouped_linear K mismatch: x={x.shape} vs weight={weight.shape}")
    if k_dim < 8 or (k_dim % 8) != 0:
        raise ValueError(f"grouped_linear requires K >= 8 and K % 8 == 0, got K={k_dim}")
    if n_dim < 8 or (n_dim % 8) != 0:
        raise ValueError(f"grouped_linear requires N >= 8 and N % 8 == 0, got N={n_dim}")
    if offsets.shape != (e_dim + 1,):
        raise ValueError(f"grouped_linear expects offsets shape ({e_dim + 1},), got {offsets.shape}")
    if offsets.dtype != "int32":
        raise TypeError(f"grouped_linear expects int32 offsets, got {offsets.dtype!r}")

    out_dt = _promote_dtype(x.dtype, weight.dtype)
    builder = _active_trace()
    xn, wn, offn = x.name, weight.name, offsets.name
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        xv = ctx[xn].astype(np.float64)
        wv = ctx[wn].astype(np.float64)
        off = ctx[offn].astype(np.int64)
        y = np.zeros((tk, n_dim), dtype=np.float64)
        for e in range(e_dim):
            s0, s1 = int(off[e]), int(off[e + 1])
            if s1 > s0:
                y[s0:s1] = xv[s0:s1] @ wv[e].T
        ctx[on][...] = y.astype(ctx[on].dtype, copy=False)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        dy = ctx[douts[0]].astype(np.float64)
        off = ctx[offn].astype(np.int64)
        if dins[0] is not None:
            wv = ctx[wn].astype(np.float64)
            dx = np.zeros((tk, k_dim), dtype=np.float64)
            for e in range(e_dim):
                s0, s1 = int(off[e]), int(off[e + 1])
                if s1 > s0:
                    dx[s0:s1] = dy[s0:s1] @ wv[e]
            ctx[dins[0]][...] = dx.astype(ctx[dins[0]].dtype, copy=False)
        if dins[1] is not None:
            xv = ctx[xn].astype(np.float64)
            dw = np.zeros((e_dim, n_dim, k_dim), dtype=np.float64)
            for e in range(e_dim):
                s0, s1 = int(off[e]), int(off[e + 1])
                if s1 > s0:
                    dw[e] = dy[s0:s1].T @ xv[s0:s1]
            ctx[dins[1]][...] = dw.astype(ctx[dins[1]].dtype, copy=False)

    (out,) = builder.emit(
        "grouped_linear",
        inputs=(x, weight, offsets),
        out_specs=(("grouped_linear", (tk, n_dim), out_dt),),
        saved=(xn, wn, offn),
        attrs={
            "num_experts": e_dim,
            "_non_diff_inputs": (2,),
        },
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def moe_update_bias_(
    score_bias: Any,
    offsets: Any,
    *,
    gamma: float = 1e-3,
    stream: Any = None,
) -> Any:
    """In-place DeepSeek-V3 auxiliary-loss-free router bias update (CPU NumPy or zero-sync GPU PTX).

    For each expert ``e in 0..E-1``:
        ``count[e] = offsets[e + 1] - offsets[e]``
        ``mean = offsets[E] / float(E)``
        ``score_bias[e] += gamma * sign(mean - count[e])`` (0 when equal)
    """
    gamma_f = float(gamma)
    if not math.isfinite(gamma_f):
        raise ValueError(f"moe_update_bias_: gamma must be finite, got {gamma!r}")

    if isinstance(score_bias, np.ndarray):
        off_arr = np.asarray(offsets)
        if score_bias.ndim != 1 or off_arr.ndim != 1:
            raise ValueError(
                f"moe_update_bias_ expects 1-D score_bias [E] and offsets [E+1], "
                f"got {score_bias.shape} and {off_arr.shape}"
            )
        e_dim = int(score_bias.shape[0])
        if e_dim <= 0 or int(off_arr.shape[0]) != e_dim + 1:
            raise ValueError(
                f"moe_update_bias_: expected offsets shape ({e_dim + 1},), got {off_arr.shape}"
            )
        if not np.issubdtype(score_bias.dtype, np.floating):
            raise TypeError(f"moe_update_bias_: score_bias must be floating, got {score_bias.dtype}")
        off_i64 = off_arr.astype(np.int64, copy=False)
        counts = off_i64[1:] - off_i64[:-1]
        total = int(off_i64[e_dim])
        prod = counts * e_dim
        sgn = np.where(total > prod, 1.0, np.where(total < prod, -1.0, 0.0))
        score_bias[...] = (score_bias.astype(np.float64) + gamma_f * sgn).astype(score_bias.dtype, copy=False)
        return score_bias

    if getattr(score_bias, "is_cuda", False):
        if not getattr(offsets, "is_cuda", False):
            raise TypeError("moe_update_bias_: offsets must live on CUDA when score_bias is on CUDA")
        sb_shape = tuple(int(d) for d in score_bias.shape)
        off_shape = tuple(int(d) for d in offsets.shape)
        if len(sb_shape) != 1 or len(off_shape) != 1 or sb_shape[0] <= 0 or off_shape[0] != sb_shape[0] + 1:
            raise ValueError(
                f"moe_update_bias_ expects 1-D score_bias [E] and offsets [E+1], got {sb_shape} and {off_shape}"
            )
        from ..ptx import dtype_name

        sb_dt = dtype_name(score_bias)
        off_dt = dtype_name(offsets)
        if sb_dt != "float32":
            raise TypeError(f"moe_update_bias_ on CUDA expects float32 score_bias, got {sb_dt!r}")
        if off_dt != "int32":
            raise TypeError(f"moe_update_bias_ on CUDA expects int32 offsets, got {off_dt!r}")
        launch_moe_update_bias(
            score_bias,
            offsets,
            num_experts=sb_shape[0],
            gamma=gamma_f,
            stream=stream,
        )
        return score_bias

    # CPU Sleek Tensor fallback (zero-copy via .numpy())
    if hasattr(score_bias, "numpy"):
        sb_np = score_bias.numpy()
        off_np = offsets.numpy() if hasattr(offsets, "numpy") else np.asarray(offsets)
        moe_update_bias_(sb_np, off_np, gamma=gamma_f)
        return score_bias

    raise TypeError(f"moe_update_bias_: unsupported score_bias type {type(score_bias).__name__}")


__all__ = [
    "grouped_linear",
    "moe_load_balance_loss",
    "moe_permute",
    "moe_router_topk",
    "moe_unpermute",
    "moe_update_bias_",
]
