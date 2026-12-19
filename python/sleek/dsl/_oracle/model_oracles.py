# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared pure-NumPy float64/exact oracles for ``attention`` and ``model_ops`` families (Proposal 1.1).

Used identically by local GPU verification (``sleek.dsl._verify.family_checks``) and remote bundle
generation (``sleek.remote.bundle``) so remote verdicts enforce the exact same tolerances (including
bitwise-exact checks where applicable) as local checks.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .formats import round_bf16


def bf16_bits_u16(arr_f32: np.ndarray) -> np.ndarray:
    """Convert already-BF16-rounded float32 array to its raw uint16 BF16 bits."""
    return (np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round float32/float64 array to nearest-even BF16 and return raw uint16 bits."""
    r = round_bf16(np.ascontiguousarray(arr, dtype=np.float32))
    return bf16_bits_u16(r)


def eval_cond_numpy(
    cond,
    *,
    q_pos,
    k_pos,
    head,
    h_q,
    score=0.0,
    head_bias=0.0,
) -> np.ndarray:
    """Evaluate a declarative ``ScoreCond`` predicate in NumPy float64."""
    from .._core.score_mod import Binary, Const, Unary, Var, WhereExpr

    env = {
        "score": np.asarray(score, dtype=np.float64),
        "q_pos": np.asarray(q_pos, dtype=np.float64),
        "k_pos": np.asarray(k_pos, dtype=np.float64),
        "head": np.asarray(head, dtype=np.float64),
        "h_q": np.asarray(h_q, dtype=np.float64),
        "head_bias": np.asarray(head_bias, dtype=np.float64),
    }

    def _ev_e(e):
        if isinstance(e, Var):
            return env[e.name]
        if isinstance(e, Const):
            return float(e.val)
        if isinstance(e, Unary):
            x = _ev_e(e.x)
            if e.op == "neg":
                return -x
            if e.op == "abs":
                return np.abs(x)
            if e.op == "tanh":
                return np.tanh(x)
            if e.op == "log2":
                return np.log2(x)
            if e.op == "exp2":
                return np.exp2(x)
        if isinstance(e, Binary):
            a, b = _ev_e(e.a), _ev_e(e.b)
            if e.op == "add":
                return a + b
            if e.op == "sub":
                return a - b
            if e.op == "mul":
                return a * b
            if e.op == "div":
                return a / b
            if e.op == "min":
                return np.minimum(a, b)
            if e.op == "max":
                return np.maximum(a, b)
        if isinstance(e, WhereExpr):
            return np.where(_ev_c(e.cond), _ev_e(e.t), _ev_e(e.f))
        raise ValueError(f"unsupported ScoreExpr {type(e).__name__}")

    def _ev_c(c):
        if c.op == "not":
            return np.logical_not(_ev_c(c.lhs))
        if c.op == "and":
            return np.logical_and(_ev_c(c.lhs), _ev_c(c.rhs))
        if c.op == "or":
            return np.logical_or(_ev_c(c.lhs), _ev_c(c.rhs))
        a, b = _ev_e(c.lhs), _ev_e(c.rhs)
        if c.op == "lt":
            return a < b
        if c.op == "le":
            return a <= b
        if c.op == "gt":
            return a > b
        if c.op == "ge":
            return a >= b
        if c.op == "eq":
            return a == b
        if c.op == "ne":
            return a != b
        raise ValueError(f"unsupported ScoreCond {c.op!r}")

    return np.asarray(_ev_c(cond), dtype=bool)


def eval_score_mod_f64(
    expr,
    score: np.ndarray,
    q_pos: np.ndarray,
    k_pos: np.ndarray,
    head: float,
    h_q: float,
    head_bias: float = 0.0,
) -> np.ndarray:
    """Evaluate a declarative ``ScoreExpr`` in float64 using vectorized NumPy broadcasting."""
    from .._core.score_mod import Binary, Const, Unary, Var, WhereExpr

    env = {
        "score": np.asarray(score, dtype=np.float64),
        "q_pos": np.asarray(q_pos, dtype=np.float64),
        "k_pos": np.asarray(k_pos, dtype=np.float64),
        "head": np.asarray(head, dtype=np.float64),
        "h_q": np.asarray(h_q, dtype=np.float64),
        "head_bias": np.asarray(head_bias, dtype=np.float64),
    }

    def _ev(e):
        if isinstance(e, Var):
            return env[e.name]
        if isinstance(e, Const):
            return float(e.val)
        if isinstance(e, Unary):
            xv = _ev(e.x)
            if e.op == "neg":
                return -xv
            if e.op == "abs":
                return np.abs(xv)
            if e.op == "tanh":
                return np.tanh(xv)
            if e.op == "log2":
                return np.log2(xv)
            if e.op == "exp2":
                return np.exp2(xv)
        if isinstance(e, Binary):
            av, bv = _ev(e.a), _ev(e.b)
            if e.op == "add":
                return av + bv
            if e.op == "sub":
                return av - bv
            if e.op == "mul":
                return av * bv
            if e.op == "div":
                return av / bv
            if e.op == "min":
                return np.minimum(av, bv)
            if e.op == "max":
                return np.maximum(av, bv)
        if isinstance(e, WhereExpr):
            m = eval_cond_numpy(
                e.cond,
                q_pos=env["q_pos"],
                k_pos=env["k_pos"],
                head=env["head"],
                h_q=env["h_q"],
                score=env["score"],
                head_bias=env["head_bias"],
            )
            return np.where(m, _ev(e.t), _ev(e.f))
        raise ValueError(f"unsupported ScoreExpr node {e!r}")

    return np.broadcast_to(np.asarray(_ev(expr), dtype=np.float64), env["score"].shape).copy()


def _resolve_valid_mask_4d(
    B: int,
    Hq: int,
    T: int,
    TKV: int,
    *,
    q_offset: int = 0,
    window: int = 0,
    causal: bool = True,
    block_mask: object | None = None,
    mask_mod: object | None = None,
    doc_id: object | None = None,
) -> np.ndarray:
    """Compute exact boolean ``(B, Hq, T, TKV)`` attention validity mask for float64 oracles."""
    from .._core.score_mod import trace_mask_mod

    q_pos = np.arange(T, dtype=np.int64)[:, None] + int(q_offset)
    k_pos = np.arange(TKV, dtype=np.int64)[None, :]
    if block_mask is not None:
        valid = block_mask.materialize_dense_mask(batch_size=B, num_heads=Hq).copy()
        if mask_mod is not None:
            mm_cond = trace_mask_mod(mask_mod)
            for h in range(Hq):
                valid[:, h, :, :] &= eval_cond_numpy(mm_cond, q_pos=q_pos, k_pos=k_pos, head=float(h), h_q=float(Hq))
        if doc_id is not None:
            doc_arr = np.asarray(doc_id, dtype=np.int32)
            if doc_arr.ndim == 1:
                doc_arr = np.broadcast_to(doc_arr[None, :], (B, T))
            for b in range(B):
                valid[b, :, :, :] &= (doc_arr[b, :, None] == doc_arr[b, None, :])[None, :, :]
        return valid

    base = (k_pos <= q_pos) if causal else np.ones((T, TKV), dtype=bool)
    if window > 0:
        base = base & (k_pos >= (q_pos - int(window) + 1))
    valid = np.broadcast_to(base[None, None, :, :], (B, Hq, T, TKV)).copy()
    if mask_mod is not None:
        mm_cond = trace_mask_mod(mask_mod)
        for h in range(Hq):
            valid[:, h, :, :] &= eval_cond_numpy(mm_cond, q_pos=q_pos, k_pos=k_pos, head=float(h), h_q=float(Hq))
    if doc_id is not None:
        doc_arr = np.asarray(doc_id, dtype=np.int32)
        if doc_arr.ndim == 1:
            doc_arr = np.broadcast_to(doc_arr[None, :], (B, T))
        for b in range(B):
            valid[b, :, :, :] &= (doc_arr[b, :, None] == doc_arr[b, None, :])[None, :, :]
    return valid


def attention_prefill_oracle(
    q_f32: np.ndarray,
    k_f32: np.ndarray,
    v_f32: np.ndarray,
    *,
    h_q: int | None = None,
    h_kv: int | None = None,
    head_dim: int | None = None,
    q_offset: int = 0,
    window: int = 0,
    scale: float | None = None,
    causal: bool = True,
    softcap: float = 0.0,
    alibi: bool = False,
    alibi_scale: float = 1.0,
    sink_logit: float | None = None,
    score_mod: object | None = None,
    block_mask: object | None = None,
    mask_mod: object | None = None,
    doc_id: object | None = None,
    head_bias: object | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Float64 GQA attention oracle supporting both 3-D ``(T, H*D)`` and 4-D ``(B, H, T, D)`` layouts."""
    from .._core.score_mod import trace_score_mod

    is_4d = (np.asarray(q_f32).ndim == 4)
    if is_4d:
        qf4 = np.asarray(q_f32, dtype=np.float64)
        kf4 = np.asarray(k_f32, dtype=np.float64)
        vf4 = np.asarray(v_f32, dtype=np.float64)
        B, Hq, T, D = qf4.shape
        _, Hkv, TKV, _ = kf4.shape
    else:
        assert h_q is not None and h_kv is not None and head_dim is not None
        B = 1
        T = int(q_f32.shape[0])
        TKV = int(k_f32.shape[0])
        Hq, Hkv, D = int(h_q), int(h_kv), int(head_dim)
        qf4 = np.asarray(q_f32, dtype=np.float64).reshape(1, T, Hq, D).transpose(0, 2, 1, 3)
        kf4 = np.asarray(k_f32, dtype=np.float64).reshape(1, TKV, Hkv, D).transpose(0, 2, 1, 3)
        vf4 = np.asarray(v_f32, dtype=np.float64).reshape(1, TKV, Hkv, D).transpose(0, 2, 1, 3)

    sc_val = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    cap = float(softcap or 0.0)
    use_alibi = bool(alibi)
    alibi_sc = float(alibi_scale)
    has_sink = sink_logit is not None
    sink_val = float(sink_logit) if has_sink else 0.0
    sm_expr = trace_score_mod(score_mod) if score_mod is not None else None
    hb_arr = None if head_bias is None else np.asarray(head_bias, dtype=np.float64).reshape(-1)

    o4 = np.zeros((B, Hq, T, D), dtype=np.float64)
    lse3 = np.full((B, Hq, T), -np.inf, dtype=np.float64)
    gqa = Hq // Hkv
    q_pos = np.arange(T, dtype=np.int64)[:, None] + int(q_offset)
    k_pos = np.arange(TKV, dtype=np.int64)[None, :]
    valid4 = _resolve_valid_mask_4d(
        B, Hq, T, TKV,
        q_offset=q_offset,
        window=window,
        causal=causal,
        block_mask=block_mask,
        mask_mod=mask_mod,
        doc_id=doc_id,
    )
    dist = np.abs(q_pos - k_pos).astype(np.float64) if use_alibi else None
    for b in range(B):
        for h in range(Hq):
            kh = h // gqa
            scores = (qf4[b, h] @ kf4[b, kh].T) * sc_val
            if cap > 0.0:
                scores = cap * np.tanh(scores / cap)
            if use_alibi:
                slope_h = alibi_sc * (2.0 ** (-8.0 * float(h + 1) / float(Hq)))
                scores = scores - slope_h * dist
            if sm_expr is not None:
                hb_v = float(hb_arr[h]) if hb_arr is not None else 0.0
                scores = eval_score_mod_f64(sm_expr, scores, q_pos, k_pos, float(h), float(Hq), head_bias=hb_v)
            vb = valid4[b, h]
            for r in range(T):
                m_row = vb[r]
                if not np.any(m_row):
                    o4[b, h, r, :] = 0.0
                    lse3[b, h, r] = sink_val if has_sink else -np.inf
                    continue
                s_v = scores[r, m_row]
                mx = float(np.max(s_v))
                if has_sink:
                    mx_tot = max(mx, sink_val)
                    ex = np.exp(s_v - mx_tot)
                    sm = float(np.sum(ex)) + math.exp(sink_val - mx_tot)
                    lse3[b, h, r] = mx_tot + math.log(sm)
                    o4[b, h, r, :] = (ex / sm) @ vf4[b, kh, m_row, :]
                else:
                    ex = np.exp(s_v - mx)
                    sm = float(np.sum(ex))
                    lse3[b, h, r] = mx + math.log(sm)
                    o4[b, h, r, :] = (ex / sm) @ vf4[b, kh, m_row, :]
    if is_4d:
        return o4, lse3
    return o4[0].transpose(1, 0, 2).reshape(T, Hq * D), lse3[0].T


def attention_decode_split_oracle(
    q_f32: np.ndarray,
    k_cache_f32: np.ndarray,
    v_cache_f32: np.ndarray,
    pos: int,
    *,
    h_q: int,
    h_kv: int,
    head_dim: int,
    n_splits: int,
    scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Float64 oracle for ``decode_gqa_split`` returning ``(part_o[h_q*n_splits, D], part_ml[h_q*n_splits, 2])``."""
    sc_val = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
    limit = int(pos) + 1
    q = q_f32.astype(np.float64).reshape(h_q, head_dim)
    k = k_cache_f32[:limit].astype(np.float64).reshape(limit, h_kv, head_dim)
    v = v_cache_f32[:limit].astype(np.float64).reshape(limit, h_kv, head_dim)
    part_o = np.zeros((h_q * n_splits, head_dim), dtype=np.float64)
    part_ml = np.zeros((h_q * n_splits, 2), dtype=np.float64)
    part_ml[:, 0] = -1e30
    gqa = h_q // h_kv
    for h in range(h_q):
        kh = h // gqa
        for sp in range(n_splits):
            idxs = np.arange(sp, limit, n_splits)
            slot = h * n_splits + sp
            if len(idxs) == 0:
                continue
            sc = (k[idxs, kh, :] @ q[h]) * sc_val
            mx = float(np.max(sc))
            ex = np.exp(sc - mx)
            part_ml[slot, 0] = mx
            part_ml[slot, 1] = float(np.sum(ex))
            part_o[slot, :] = ex @ v[idxs, kh, :]
    return part_o, part_ml


def attention_decode_merge_oracle(
    part_o: np.ndarray,
    part_ml: np.ndarray,
    *,
    h_q: int,
    head_dim: int,
    n_splits: int,
) -> np.ndarray:
    """Float64 oracle for ``decode_gqa_merge`` returning ``o[1, h_q*D]``."""
    o = np.zeros((1, h_q * head_dim), dtype=np.float64)
    for h in range(h_q):
        m_tot = -1e30
        l_tot = 0.0
        acc = np.zeros((head_dim,), dtype=np.float64)
        for sp in range(n_splits):
            slot = h * n_splits + sp
            ls = float(part_ml[slot, 1])
            if ls > 0.0:
                ms = float(part_ml[slot, 0])
                m_new = max(m_tot, ms)
                a_old = math.exp(m_tot - m_new) if l_tot > 0.0 else 0.0
                a_new = math.exp(ms - m_new)
                l_tot = l_tot * a_old + ls * a_new
                acc = acc * a_old + part_o[slot].astype(np.float64) * a_new
                m_tot = m_new
        if l_tot > 0.0:
            o[0, h * head_dim:(h + 1) * head_dim] = acc / l_tot
    return o


def rms_norm_oracle(x_f32: np.ndarray, w_f32: np.ndarray, eps: float) -> np.ndarray:
    xf = x_f32.astype(np.float64)
    wf = w_f32.astype(np.float64)
    return xf / np.sqrt((xf * xf).mean(axis=-1, keepdims=True) + float(eps)) * wf


def swiglu_oracle(gate_f32: np.ndarray, up_f32: np.ndarray) -> np.ndarray:
    gf = gate_f32.astype(np.float64)
    uf = up_f32.astype(np.float64)
    return (gf / (1.0 + np.exp(-gf))) * uf


def rope_kv_write_oracle(
    q_in: np.ndarray,
    k_in: np.ndarray,
    v_in: np.ndarray,
    cos_sin: np.ndarray,
    pos0: int,
    *,
    h_q: int,
    h_kv: int,
    head_dim: int,
    interleaved: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Float64 oracle for ``rope_kv_write`` returning ``(q_out_f64, k_slice_f64, v_slice_u16_bits)``."""
    T = int(q_in.shape[0])
    half = head_dim // 2
    cs = cos_sin.astype(np.float64)
    qf = q_in.astype(np.float64)
    kf = k_in.astype(np.float64)
    qref = np.zeros_like(qf)
    kref = np.zeros_like(kf)
    for r in range(T):
        c_v, s_v = cs[pos0 + r, :half], cs[pos0 + r, half:]
        for h in range(h_q):
            sl = qf[r, h * head_dim:(h + 1) * head_dim]
            if interleaved == 0:
                qref[r, h * head_dim:h * head_dim + half] = sl[:half] * c_v - sl[half:] * s_v
                qref[r, h * head_dim + half:(h + 1) * head_dim] = sl[half:] * c_v + sl[:half] * s_v
            else:
                qref[r, h * head_dim:(h + 1) * head_dim:2] = sl[0::2] * c_v - sl[1::2] * s_v
                qref[r, h * head_dim + 1:(h + 1) * head_dim:2] = sl[1::2] * c_v + sl[0::2] * s_v
        for h in range(h_kv):
            sl = kf[r, h * head_dim:(h + 1) * head_dim]
            if interleaved == 0:
                kref[r, h * head_dim:h * head_dim + half] = sl[:half] * c_v - sl[half:] * s_v
                kref[r, h * head_dim + half:(h + 1) * head_dim] = sl[half:] * c_v + sl[:half] * s_v
            else:
                kref[r, h * head_dim:(h + 1) * head_dim:2] = sl[0::2] * c_v - sl[1::2] * s_v
                kref[r, h * head_dim + 1:(h + 1) * head_dim:2] = sl[1::2] * c_v + sl[0::2] * s_v
    return qref, kref, bf16_bits_u16(v_in)


def attention_lowp_oracle(
    q_f32: np.ndarray,
    k_f32: np.ndarray,
    v_f32: np.ndarray,
    do_f32: np.ndarray | None = None,
    *,
    scale: float = 0.125,
    bounds: np.ndarray | None = None,
    window: int = 0,
    qk_rstd: np.ndarray | None = None,
    rope: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Float64 MHA forward + backward oracle for ``attn_lowp_*`` (S6, shared by local & remote checks).

    Inputs: ``q_f32, k_f32, v_f32`` (and optional ``do_f32``) with shape ``[B, T, H, D]``.
    Masking:
      - Causal: ``k <= q``.
      - Optional ``bounds[B, T, 2]`` (int32): ``k >= bounds[b, q, 0]``.
      - Optional ``window > 0``: ``k >= q - window + 1`` (W keys including q's own position, ``left = W - 1``).
    Optional backward epilogues:
      - ``qk_rstd[B, T, 2H]``: per-(position, head) RMS-norm VJP in the rotated frame:
        ``dX = rstd * (dX - Y * mean_d(dX * Y))`` applied to dQ (cols ``0..H-1``) and dK (``H..2H-1``).
      - ``rope=(cos[>=T, D//2], sin[>=T, D//2])``: interleaved transpose rotation
        ``de = c * ge + s * go``, ``do = -s * ge + c * go`` applied after QK-norm VJP.
    Returns dict with float64 ``o[B,T,H,D]``, ``lse[B,H,T]`` and (when ``do_f32`` given)
    ``delta[B,H,T]``, ``dq``, ``dk``, ``dv`` (all ``[B,T,H,D]``).
    """
    q = np.asarray(q_f32, dtype=np.float64)
    k = np.asarray(k_f32, dtype=np.float64)
    v = np.asarray(v_f32, dtype=np.float64)
    B, T, H, D = q.shape
    sc = float(scale)
    o = np.zeros((B, T, H, D), dtype=np.float64)
    lse = np.zeros((B, H, T), dtype=np.float64)
    want_bwd = do_f32 is not None
    if want_bwd:
        do = np.asarray(do_f32, dtype=np.float64)
        delta = np.zeros((B, H, T), dtype=np.float64)
        dq = np.zeros((B, T, H, D), dtype=np.float64)
        dk = np.zeros((B, T, H, D), dtype=np.float64)
        dv = np.zeros((B, T, H, D), dtype=np.float64)
    pos = np.arange(T, dtype=np.int64)
    causal = pos[None, :] <= pos[:, None]  # [T_q, T_k]
    if window > 0:
        causal = causal & (pos[None, :] >= (pos[:, None] - int(window) + 1))
    b_arr = None if bounds is None else np.asarray(bounds, dtype=np.int64)
    for b in range(B):
        valid = causal if b_arr is None else (causal & (pos[None, :] >= b_arr[b, :, 0:1]))
        for h in range(H):
            qh, kh, vh = q[b, :, h, :], k[b, :, h, :], v[b, :, h, :]
            scores = (qh @ kh.T) * sc
            scores_m = np.where(valid, scores, -np.inf)
            mx = np.max(scores_m, axis=-1, keepdims=True)
            mx_safe = np.where(np.isfinite(mx), mx, 0.0)
            ex = np.where(valid, np.exp(scores_m - mx_safe), 0.0)
            sm = np.sum(ex, axis=-1, keepdims=True)
            sm_safe = np.where(sm > 0.0, sm, 1.0)
            p = ex / sm_safe
            oh = p @ vh
            o[b, :, h, :] = oh
            lse[b, h, :] = (mx_safe[:, 0] + np.log(sm_safe[:, 0]))
            if want_bwd:
                doh = do[b, :, h, :]
                dh = np.sum(doh * oh, axis=-1)
                delta[b, h, :] = dh
                dp = doh @ vh.T
                ds = p * (dp - dh[:, None])
                dv[b, :, h, :] = p.T @ doh
                dq[b, :, h, :] = (ds @ kh) * sc
                dk[b, :, h, :] = (ds.T @ qh) * sc
    out: dict[str, np.ndarray] = {"o": o, "lse": lse}
    if want_bwd:
        if qk_rstd is not None:
            rs = np.asarray(qk_rstd, dtype=np.float64)  # [B, T, 2H]
            rq = rs[:, :, :H, None]
            rk = rs[:, :, H:2 * H, None]
            dq = rq * (dq - q * np.mean(dq * q, axis=-1, keepdims=True))
            dk = rk * (dk - k * np.mean(dk * k, axis=-1, keepdims=True))
        if rope is not None:
            cos, sin = rope
            c = np.asarray(cos[:T], dtype=np.float64)[None, :, None, :]
            sn = np.asarray(sin[:T], dtype=np.float64)[None, :, None, :]
            for arr in (dq, dk):
                ge, go = arr[..., 0::2].copy(), arr[..., 1::2].copy()
                arr[..., 0::2] = c * ge + sn * go
                arr[..., 1::2] = c * go - sn * ge
        out.update({"delta": delta, "dq": dq, "dk": dk, "dv": dv})
    return out



def attn_bwd_gqa_f64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    do: np.ndarray,
    *,
    lse: np.ndarray | None = None,
    o: np.ndarray | None = None,
    scale: float | None = None,
    causal: bool = True,
    window: int = 0,
    softcap: float = 0.0,
    alibi: bool = False,
    alibi_scale: float = 1.0,
    sink_logit: float | None = None,
    score_mod: object | None = None,
    block_mask: object | None = None,
    mask_mod: object | None = None,
    doc_id: object | None = None,
    head_bias: object | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact float64 GQA attention backward oracle (causal, bidirectional, windowed, softcap, ALiBi, sink, score_mod).

    Inputs (matching the ``(B, H, T, D)`` backward kernel ABI):
      - ``q``, ``do``: ``(B, Hq, T, D)``
      - ``k``, ``v``: ``(B, Hkv, T, D)`` with ``Hq % Hkv == 0``
      - ``lse`` (optional): ``(B, Hq, T)`` natural-log log-sum-exp
      - ``o`` (optional): ``(B, Hq, T, D)`` forward output
      - ``scale`` (optional): softmax scale (defaults to ``1.0 / sqrt(D)``)
      - ``causal``: if True, masks keys with ``k_pos > q_pos``
      - ``window``: if ``> 0``, masks keys with ``k_pos < q_pos - window + 1``
      - ``softcap``, ``alibi``, ``alibi_scale``, ``sink_logit``, ``score_mod``: Tier-1 variant transforms

    Returns ``(dQ, dK, dV, delta)`` all in ``float64``.
    """
    from .._core.score_mod import trace_score_mod

    qf = np.asarray(q, dtype=np.float64)
    kf = np.asarray(k, dtype=np.float64)
    vf = np.asarray(v, dtype=np.float64)
    dof = np.asarray(do, dtype=np.float64)
    if qf.ndim != 4 or kf.ndim != 4 or vf.ndim != 4 or dof.ndim != 4:
        raise ValueError(
            f"attn_bwd_gqa_f64 expects 4-D (B, H, T, D) inputs, got "
            f"q={qf.shape}, k={kf.shape}, v={vf.shape}, do={dof.shape}"
        )
    B, Hq, T, D = qf.shape
    Bk, Hkv, Tk, Dk = kf.shape
    if (Bk, Tk, Dk) != (B, T, D) or vf.shape != kf.shape or dof.shape != qf.shape:
        raise ValueError(
            f"shape mismatch in attn_bwd_gqa_f64: q={qf.shape}, k={kf.shape}, "
            f"v={vf.shape}, do={dof.shape}"
        )
    if Hkv <= 0 or Hq <= 0 or (Hq % Hkv) != 0:
        raise ValueError(f"Hq={Hq} must be a positive multiple of Hkv={Hkv}")

    gqa = Hq // Hkv
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    cap = float(softcap or 0.0)
    use_alibi = bool(alibi)
    alibi_sc = float(alibi_scale)
    has_sink = sink_logit is not None
    sink_val = float(sink_logit) if has_sink else 0.0
    sm_expr = trace_score_mod(score_mod) if score_mod is not None else None
    sm_diff = sm_expr.diff_score() if sm_expr is not None else None
    hb_arr = None if head_bias is None else np.asarray(head_bias, dtype=np.float64).reshape(-1)
    lse_arr = None if lse is None else np.asarray(lse, dtype=np.float64)
    o_arr = None if o is None else np.asarray(o, dtype=np.float64)

    dq = np.zeros((B, Hq, T, D), dtype=np.float64)
    dk = np.zeros((B, Hkv, T, D), dtype=np.float64)
    dv = np.zeros((B, Hkv, T, D), dtype=np.float64)
    delta = np.zeros((B, Hq, T), dtype=np.float64)

    pos = np.arange(T, dtype=np.int64)
    q_pos = pos[:, None]
    k_pos = pos[None, :]
    valid4 = _resolve_valid_mask_4d(
        B, Hq, T, T,
        q_offset=0,
        window=window,
        causal=causal,
        block_mask=block_mask,
        mask_mod=mask_mod,
        doc_id=doc_id,
    )
    dist = np.abs(q_pos - k_pos).astype(np.float64) if use_alibi else None

    for b in range(B):
        for h_kv in range(Hkv):
            kh = kf[b, h_kv]
            vh = vf[b, h_kv]
            for g_i in range(gqa):
                h_q = h_kv * gqa + g_i
                qh = qf[b, h_q]
                doh = dof[b, h_q]
                valid = valid4[b, h_q]
                scores = (qh @ kh.T) * sc
                df = np.ones_like(scores)
                if cap > 0.0:
                    t_cap = np.tanh(scores / cap)
                    scores = cap * t_cap
                    df = df * (1.0 - t_cap * t_cap)
                if use_alibi:
                    slope_h = alibi_sc * (2.0 ** (-8.0 * float(h_q + 1) / float(Hq)))
                    scores = scores - slope_h * dist
                if sm_expr is not None:
                    s_in = scores
                    hb_v = float(hb_arr[h_q]) if hb_arr is not None else 0.0
                    scores = eval_score_mod_f64(sm_expr, s_in, q_pos, k_pos, float(h_q), float(Hq), head_bias=hb_v)
                    df = df * eval_score_mod_f64(sm_diff, s_in, q_pos, k_pos, float(h_q), float(Hq), head_bias=hb_v)
                if lse_arr is not None:
                    lse_h = lse_arr[b, h_q]
                    p = np.where(valid, np.exp(scores - lse_h[:, None]), 0.0)
                else:
                    scores_m = np.where(valid, scores, -np.inf)
                    mx = np.max(scores_m, axis=-1, keepdims=True)
                    if has_sink:
                        mx_tot = np.maximum(mx, sink_val)
                        ex = np.where(valid, np.exp(scores_m - mx_tot), 0.0)
                        sm = np.sum(ex, axis=-1, keepdims=True) + np.exp(sink_val - mx_tot)
                        p = ex / sm
                    else:
                        mx_safe = np.where(np.isfinite(mx), mx, 0.0)
                        ex = np.where(valid, np.exp(scores_m - mx_safe), 0.0)
                        sm = np.sum(ex, axis=-1, keepdims=True)
                        sm_safe = np.where(sm > 0.0, sm, 1.0)
                        p = ex / sm_safe
                oh = (p @ vh) if o_arr is None else o_arr[b, h_q]
                dh = np.sum(doh * oh, axis=-1)
                delta[b, h_q] = dh
                dp = doh @ vh.T
                ds = (p * df) * (dp - dh[:, None])
                dv[b, h_kv] += p.T @ doh
                dq[b, h_q] = (ds @ kh) * sc
                dk[b, h_kv] += (ds.T @ qh) * sc
    return dq, dk, dv, delta


def bf16_gemv_oracle(x_f32: np.ndarray, w_f32: np.ndarray) -> np.ndarray:
    return x_f32.astype(np.float64) @ w_f32.astype(np.float64).T


def rms_gemv_oracle(x_f32: np.ndarray, rms_w_f32: np.ndarray, w_f32: np.ndarray, eps: float) -> np.ndarray:
    # Matches 15-kernel rounding point (Proposal 2.8): normalized x rounded to BF16 before GEMV!
    xn = round_bf16(rms_norm_oracle(x_f32, rms_w_f32, eps).astype(np.float32))
    return xn.astype(np.float64) @ w_f32.astype(np.float64).T


def rms_swiglu_gemv_oracle(x_f32: np.ndarray, rms_w_f32: np.ndarray, w_gu_f32: np.ndarray, eps: float) -> np.ndarray:
    xn = round_bf16(rms_norm_oracle(x_f32, rms_w_f32, eps).astype(np.float32))
    inter = w_gu_f32.shape[0] // 2
    g = xn.astype(np.float64) @ w_gu_f32[:inter].astype(np.float64).T
    u = xn.astype(np.float64) @ w_gu_f32[inter:].astype(np.float64).T
    return (g / (1.0 + np.exp(-g))) * u


def gemv_residual_oracle(x_f32: np.ndarray, w_f32: np.ndarray, res_f32: np.ndarray) -> np.ndarray:
    return x_f32.astype(np.float64) @ w_f32.astype(np.float64).T + res_f32.astype(np.float64)
