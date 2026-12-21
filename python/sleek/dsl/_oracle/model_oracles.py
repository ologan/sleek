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

from .formats import bf16_bits as f32_to_bf16_u16, round_bf16  # noqa: F401


def bf16_bits_u16(arr_f32: np.ndarray) -> np.ndarray:
    """Convert already-BF16-rounded float32 array to its raw uint16 BF16 bits."""
    return (np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def resolve_score_bias_strides(
    shape: tuple[int, ...],
    B: int,
    Hq: int,
    T: int,
    TKV: int,
) -> tuple[int, int, int, int]:
    """Validate broadcastable ``score_bias`` shape and return ``(sb_b_div, sb_b_stride, sb_h_stride, sb_q_stride)``.

    Accepts contiguous shapes:
      - 2-D: ``(Q|1, K)``
      - 3-D: ``(H|1, Q|1, K)``
      - 4-D: ``(B_sb, H|1, Q|1, K)`` where ``B_sb == 1``, ``B_sb == B``, or ``B % B_sb == 0``
      - 5-D: ``(B_outer, 1, H|1, Q|1, K)`` where ``B % B_outer == 0`` (zero-copy ``triangle_attention`` broadcast!)
    """
    shp = tuple(int(x) for x in shape)
    if len(shp) == 2:
        b_sb, h_sb, q_sb, k_sb = 1, 1, shp[0], shp[1]
    elif len(shp) == 3:
        b_sb, h_sb, q_sb, k_sb = 1, shp[0], shp[1], shp[2]
    elif len(shp) == 4:
        b_sb, h_sb, q_sb, k_sb = shp
    elif len(shp) == 5:
        if shp[1] != 1:
            raise ValueError(
                f"5-D score_bias expects singleton axis 1 (B_outer, 1, H|1, Q|1, K), got shape={shp}"
            )
        b_sb, h_sb, q_sb, k_sb = shp[0], shp[2], shp[3], shp[4]
    else:
        raise ValueError(
            f"score_bias must be 2-D, 3-D, 4-D, or 5-D (with axis 1 == 1), got shape={shp}"
        )
    if k_sb != TKV:
        raise ValueError(f"score_bias last dim must equal KV length {TKV}, got shape={shp}")
    if q_sb not in (1, T):
        raise ValueError(f"score_bias Q dim must be 1 or {T}, got shape={shp}")
    if h_sb not in (1, Hq):
        raise ValueError(f"score_bias H dim must be 1 or {Hq}, got shape={shp}")
    if b_sb == 1:
        sb_b_div = 1
        sb_b_stride = 0
    elif b_sb == B:
        sb_b_div = 1
        sb_b_stride = h_sb * q_sb * k_sb
    elif B > 0 and b_sb > 0 and (B % b_sb == 0):
        sb_b_div = B // b_sb
        sb_b_stride = h_sb * q_sb * k_sb
    else:
        raise ValueError(
            f"score_bias batch dim {b_sb} cannot broadcast to B={B} (expected 1, {B}, or a divisor of {B}); shape={shp}"
        )
    sb_h_stride = (q_sb * k_sb) if h_sb == Hq else 0
    sb_q_stride = k_sb if q_sb == T else 0
    return int(sb_b_div), int(sb_b_stride), int(sb_h_stride), int(sb_q_stride)


def _broadcast_score_bias_4d(
    score_bias: object,
    B: int,
    Hq: int,
    T: int,
    TKV: int,
) -> np.ndarray:
    """Broadcast ``score_bias`` into a float64 ``(B, Hq, T, TKV)`` view/array matching GPU strides."""
    arr = np.asarray(score_bias, dtype=np.float64)
    resolve_score_bias_strides(arr.shape, B, Hq, T, TKV)
    if arr.ndim == 2:
        a4 = arr[None, None, :, :]
    elif arr.ndim == 3:
        a4 = arr[None, :, :, :]
    elif arr.ndim == 5:
        a4 = arr[:, 0, :, :, :]
    else:
        a4 = arr
    b_sb = int(a4.shape[0])
    if b_sb not in (1, B):
        a4 = np.repeat(a4, B // b_sb, axis=0)
    return np.broadcast_to(a4, (B, Hq, T, TKV))


def eval_cond_numpy(
    cond,
    *,
    q_pos,
    k_pos,
    head,
    h_q,
    score=0.0,
    head_bias=0.0,
    batch=0.0,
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
        "batch": np.asarray(batch, dtype=np.float64),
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
    batch: float = 0.0,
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
        "batch": np.asarray(batch, dtype=np.float64),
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
                batch=env["batch"],
            )
            return np.where(m, _ev(e.t), _ev(e.f))
        raise ValueError(f"unsupported ScoreExpr node {e!r}")

    return np.broadcast_to(np.asarray(_ev(expr), dtype=np.float64), env["score"].shape).copy()


def normalize_key_mask_2d(
    key_mask: object,
    B: int,
    TKV: int,
) -> np.ndarray:
    """Validate and normalize a boolean/uint8 ``key_mask`` into contiguous ``uint8`` ``(B, TKV)``.

    Accepts shapes:
      - 1-D: ``(TKV,)`` (broadcast across ``B``)
      - 2-D: ``(B|1, TKV)``
      - 3-D: ``(B_outer, N, TKV)`` with ``B_outer * N == B``
      - 4-D: ``(B|1, 1, 1, TKV)``
      - 5-D: ``(B_outer, N, 1, 1, TKV)`` with ``B_outer * N == B`` (zero-copy ``triangle_attention`` layout)
    """
    arr = np.asarray(key_mask)
    shp = tuple(int(x) for x in arr.shape)
    if len(shp) == 1:
        if shp[0] != TKV:
            raise ValueError(f"1-D key_mask must have length TKV={TKV}, got shape={shp}")
        km = np.broadcast_to(arr[None, :], (B, TKV))
    elif len(shp) == 2:
        if shp[1] != TKV or shp[0] not in (1, B):
            raise ValueError(f"2-D key_mask must have shape (1|{B}, {TKV}), got shape={shp}")
        km = np.broadcast_to(arr, (B, TKV))
    elif len(shp) == 3:
        if shp[2] != TKV or (shp[0] * shp[1]) not in (1, B):
            raise ValueError(f"3-D key_mask must have B_outer*N in (1, {B}) and last dim {TKV}, got shape={shp}")
        km = np.broadcast_to(arr.reshape(shp[0] * shp[1], TKV), (B, TKV))
    elif len(shp) == 4:
        if shp[1] != 1 or shp[2] != 1 or shp[3] != TKV or shp[0] not in (1, B):
            raise ValueError(f"4-D key_mask must have shape (1|{B}, 1, 1, {TKV}), got shape={shp}")
        km = np.broadcast_to(arr.reshape(shp[0], TKV), (B, TKV))
    elif len(shp) == 5:
        if shp[2] != 1 or shp[3] != 1 or shp[4] != TKV or (shp[0] * shp[1]) not in (1, B):
            raise ValueError(
                f"5-D key_mask expects (B_outer, N, 1, 1, {TKV}) with B_outer*N in (1, {B}), got shape={shp}"
            )
        km = np.broadcast_to(arr.reshape(shp[0] * shp[1], TKV), (B, TKV))
    else:
        raise ValueError(f"key_mask must be 1-D..5-D, got shape={shp}")
    return np.ascontiguousarray(km != 0, dtype=np.uint8)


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
    key_mask: object | None = None,
) -> np.ndarray:
    """Compute exact boolean ``(B, Hq, T, TKV)`` attention validity mask for float64 oracles."""
    from .._core.score_mod import trace_mask_mod

    q_pos = np.arange(T, dtype=np.int64)[:, None] + int(q_offset)
    k_pos = np.arange(TKV, dtype=np.int64)[None, :]
    if block_mask is not None:
        valid = block_mask.materialize_dense_mask(batch_size=B, num_heads=Hq).copy()
    else:
        base = (k_pos <= q_pos) if causal else np.ones((T, TKV), dtype=bool)
        if window > 0:
            base = base & (k_pos >= (q_pos - int(window) + 1))
        valid = np.broadcast_to(base[None, None, :, :], (B, Hq, T, TKV)).copy()
    if mask_mod is not None:
        mm_cond = trace_mask_mod(mask_mod)
        for b in range(B):
            for h in range(Hq):
                valid[b, h, :, :] &= eval_cond_numpy(
                    mm_cond, q_pos=q_pos, k_pos=k_pos, head=float(h), h_q=float(Hq), batch=float(b),
                )
    if doc_id is not None:
        doc_arr = np.asarray(doc_id, dtype=np.int32)
        if doc_arr.ndim == 1:
            doc_arr = np.broadcast_to(doc_arr[None, :], (B, T))
        for b in range(B):
            valid[b, :, :, :] &= (doc_arr[b, :, None] == doc_arr[b, None, :])[None, :, :]
    if key_mask is not None:
        km = normalize_key_mask_2d(key_mask, B, TKV)
        valid &= (km[:, None, None, :] != 0)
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
    key_mask: object | None = None,
    head_bias: object | None = None,
    score_bias: object | None = None,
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
    sb4 = None if score_bias is None else _broadcast_score_bias_4d(score_bias, B, Hq, T, TKV)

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
        key_mask=key_mask,
    )
    dist = np.abs(q_pos - k_pos).astype(np.float64) if use_alibi else None
    for b in range(B):
        for h in range(Hq):
            kh = h // gqa
            scores = (qf4[b, h] @ kf4[b, kh].T) * sc_val
            if sb4 is not None:
                scores = scores + sb4[b, h]
            if cap > 0.0:
                scores = cap * np.tanh(scores / cap)
            if use_alibi:
                slope_h = alibi_sc * (2.0 ** (-8.0 * float(h + 1) / float(Hq)))
                scores = scores - slope_h * dist
            if sm_expr is not None:
                hb_v = float(hb_arr[h]) if hb_arr is not None else 0.0
                scores = eval_score_mod_f64(
                    sm_expr, scores, q_pos, k_pos, float(h), float(Hq), head_bias=hb_v, batch=float(b),
                )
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
    key_mask: object | None = None,
    head_bias: object | None = None,
    score_bias: object | None = None,
    return_d_score_bias: bool = False,
) -> tuple[np.ndarray, ...]:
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
    if return_d_score_bias and score_bias is None:
        raise ValueError("return_d_score_bias=True requires score_bias to be provided")
    sb_orig_shape: tuple[int, ...] | None = None
    sb_strides: tuple[int, int, int, int] | None = None
    dsb4: np.ndarray | None = None
    if score_bias is not None:
        sb_arr = np.asarray(score_bias, dtype=np.float64)
        sb_orig_shape = tuple(int(x) for x in sb_arr.shape)
        sb_strides = resolve_score_bias_strides(sb_orig_shape, B, Hq, T, T)
        sb4 = _broadcast_score_bias_4d(sb_arr, B, Hq, T, T)
        if return_d_score_bias:
            sb_b_div, sb_b_stride, sb_h_stride, sb_q_stride = sb_strides
            b_sb = 1 if sb_b_stride == 0 else (B // sb_b_div)
            h_sb = Hq if sb_h_stride > 0 else 1
            q_sb = T if sb_q_stride > 0 else 1
            dsb4 = np.zeros((b_sb, h_sb, q_sb, T), dtype=np.float64)
    else:
        sb4 = None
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
        key_mask=key_mask,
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
                if sb4 is not None:
                    scores = scores + sb4[b, h_q]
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
                    scores = eval_score_mod_f64(
                        sm_expr, s_in, q_pos, k_pos, float(h_q), float(Hq), head_bias=hb_v, batch=float(b),
                    )
                    df = df * eval_score_mod_f64(
                        sm_diff, s_in, q_pos, k_pos, float(h_q), float(Hq), head_bias=hb_v, batch=float(b),
                    )
                if lse_arr is not None:
                    lse_h = lse_arr[b, h_q]
                    lse_safe = np.where(np.isfinite(lse_h), lse_h, 0.0)
                    diff_s = np.where(valid, scores - lse_safe[:, None], -np.inf)
                    p = np.where(valid, np.exp(diff_s), 0.0)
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
                ds = np.where(valid, (p * df) * (dp - dh[:, None]), 0.0)
                dv[b, h_kv] += p.T @ doh
                dq[b, h_q] = (ds @ kh) * sc
                dk[b, h_kv] += (ds.T @ qh) * sc
                if dsb4 is not None and sb_strides is not None:
                    sb_b_div, sb_b_stride, sb_h_stride, sb_q_stride = sb_strides
                    bi = 0 if sb_b_stride == 0 else (b // sb_b_div)
                    hi = h_q if sb_h_stride > 0 else 0
                    if sb_q_stride > 0:
                        dsb4[bi, hi] += ds
                    else:
                        dsb4[bi, hi, 0] += np.sum(ds, axis=0)
    if return_d_score_bias:
        assert dsb4 is not None and sb_orig_shape is not None
        return dq, dk, dv, delta, dsb4.reshape(sb_orig_shape)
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
