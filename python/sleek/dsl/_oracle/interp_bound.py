# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Interval and first-order error-bound analysis for the NumPy program interpreter.

Implements syntactic sign/lower-bound proofs, FP32 overflow/underflow modeling, block reduction
error bounds, and the ``_bound`` recursive evaluator for ``sleek.dsl._oracle.interp``.
"""
from __future__ import annotations

import math

import numpy as np

from .._core import expr as _expr
from .._core.base import dt

U32 = 2.0 ** -24          # float32 unit roundoff (round to nearest)
TINY32 = 2.0 ** -126      # the smallest normal float32
SUB_HALF = 2.0 ** -150    # half the fixed spacing of float32 subnormals: a rounded operation's error there is absolute, not |v| 2^-24


def _mul_err(a, b):
    """Non-negative error product with 0 * inf -> 0.0 and NaN -> +inf (never NaN)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    with np.errstate(all="ignore"):
        p = a * b
        return np.where((a == 0.0) | (b == 0.0), 0.0, np.where(np.isnan(p), np.inf, p))


_FLT32_OVF = float(np.ldexp(2.0 - 2.0 ** -24, 127))  # IEEE-754 FP32 round-to-nearest-even overflow threshold


def _fp32_overflow(v, e):
    """Model IEEE-754 FP32 arithmetic overflow on a bound-mode intermediate ``(v, e)``.

    When ``|v| - e >= _FLT32_OVF`` (guaranteed FP32 overflow), every value in ``[v - e, v + e]``
    overflows FP32 to ``copysign(inf, v)`` with 0 error. When the interval straddles ``_FLT32_OVF``
    (``|v| + e >= _FLT32_OVF``), the device may either overflow or stay near ``+-FLT_MAX``, so
    the allowance becomes ``+inf``. Finite values safely below ``_FLT32_OVF`` are unchanged bit-for-bit.
    """
    with np.errstate(all="ignore"):
        fin = np.isfinite(v)
        av = np.abs(v)
        guar_ovf = fin & np.isfinite(e) & ((av - e) >= _FLT32_OVF)
        ambig_ovf = fin & (~guar_ovf) & ((av + e) >= _FLT32_OVF)
        v2 = np.where(guar_ovf, np.copysign(np.inf, v), v)
        e2 = np.where(guar_ovf, 0.0, np.where(ambig_ovf, np.inf, e))
    return v2, e2


def _is_nonneg_node(nd):
    """Exact syntactic proof that ``nd`` evaluates to >= 0 for all non-NaN inputs."""
    op = nd.op
    if op == "lit":
        try:
            return float(nd.attr) >= 0.0
        except (TypeError, ValueError):
            return False
    if op in ("exp", "exp2", "ex2_approx_ftz", "exp2_poly", "abs", "sqrt"):
        return True
    if op == "rcp_approx":
        return _pos_lower_bound(nd.args[0]) > 0.0
    if op == "cast":
        return _is_nonneg_node(nd.args[0])
    if op == "max" and len(nd.args) == 2:
        a0, a1 = nd.args
        if _is_nonneg_node(a0) or _is_nonneg_node(a1):
            return True
        if a1.op == "neg" and _expr.canonical(a1.args[0]) == _expr.canonical(a0):
            return True
        if a0.op == "neg" and _expr.canonical(a0.args[0]) == _expr.canonical(a1):
            return True
        return False
    if op == "add" and len(nd.args) == 2:
        return _is_nonneg_node(nd.args[0]) and _is_nonneg_node(nd.args[1])
    if op == "mul" and len(nd.args) == 2:
        return (_is_nonneg_node(nd.args[0]) and _is_nonneg_node(nd.args[1])) or (
            _is_nonpos_node(nd.args[0]) and _is_nonpos_node(nd.args[1])
        )
    if op == "rsum":
        return _is_nonneg_node(nd.args[0])
    return False


def _is_nonpos_node(nd):
    """Exact syntactic proof that ``nd`` evaluates to <= 0 for all non-NaN inputs."""
    op = nd.op
    if op == "lit":
        try:
            return float(nd.attr) <= 0.0
        except (TypeError, ValueError):
            return False
    if op == "neg":
        return _is_nonneg_node(nd.args[0])
    if op == "cast":
        return _is_nonpos_node(nd.args[0])
    if op == "mul" and len(nd.args) == 2:
        a0, a1 = nd.args
        return (_is_nonpos_node(a0) and _is_nonneg_node(a1)) or (_is_nonneg_node(a0) and _is_nonpos_node(a1))
    if op == "sub" and len(nd.args) == 2:
        a0, a1 = nd.args
        c0 = _expr.canonical(a0)
        if a1.op == "rmax" and len(a1.args) == 1 and c0 == _expr.canonical(a1.args[0]):
            return True
        if a1.op == "max" and len(a1.args) == 2 and (c0 == _expr.canonical(a1.args[0]) or c0 == _expr.canonical(a1.args[1])):
            return True
        # Also handle nested max(max(A, B), C): A <= max(...)
        if a1.op == "max":
            stack = list(a1.args)
            while stack:
                cur = stack.pop()
                if _expr.canonical(cur) == c0:
                    return True
                if cur.op == "max":
                    stack.extend(cur.args)
    if op == "min" and len(nd.args) == 2:
        return _is_nonpos_node(nd.args[0]) or _is_nonpos_node(nd.args[1])
    return False


def _pos_lower_bound(nd) -> float:
    """Exact syntactic lower bound > 0 when provable (e.g. ``1.0 + exp2(...) >= 1.0``), else 0.0."""
    op = nd.op
    if op == "lit":
        try:
            v = float(nd.attr)
            return v if (math.isfinite(v) and v > 0.0) else 0.0
        except (TypeError, ValueError):
            return 0.0
    if op == "cast":
        return _pos_lower_bound(nd.args[0])
    if op == "add" and len(nd.args) == 2:
        a0, a1 = nd.args
        lb0 = _pos_lower_bound(a0)
        lb1 = _pos_lower_bound(a1)
        if lb0 > 0.0 and _is_nonneg_node(a1):
            return lb0 + lb1
        if lb1 > 0.0 and _is_nonneg_node(a0):
            return lb0 + lb1
        # Exact 2-term log-sum-exp identity: exp(A - max(A, B)) + exp(B - max(A, B)) >= 1.0 always
        def _exp_sub_max_pair(nd_):
            if nd_.op not in ("exp", "exp2"):
                return None
            arg = nd_.args[0]
            if arg.op == "mul" and len(arg.args) == 2:
                if arg.args[0].op == "sub" and _is_nonneg_node(arg.args[1]):
                    arg = arg.args[0]
                elif arg.args[1].op == "sub" and _is_nonneg_node(arg.args[0]):
                    arg = arg.args[1]
            if arg.op == "sub" and len(arg.args) == 2 and arg.args[1].op == "max" and len(arg.args[1].args) == 2:
                return (_expr.canonical(arg.args[0]), _expr.canonical(arg.args[1]), tuple(_expr.canonical(x) for x in arg.args[1].args))
            return None
        p0, p1 = _exp_sub_max_pair(a0), _exp_sub_max_pair(a1)
        if p0 is not None and p1 is not None and p0[1] == p1[1] and {p0[0], p1[0]} == set(p0[2]):
            return 1.0
    if op == "rsum" and len(nd.args) == 1:
        # Exact N-term log-sum-exp identity: sum(exp((z - max(z)) * c)) >= 1.0 always (max element = exp(0) = 1)
        inner = nd.args[0]
        if inner.op in ("exp", "exp2"):
            arg = inner.args[0]
            if arg.op == "mul" and len(arg.args) == 2:
                if arg.args[0].op == "sub" and _is_nonneg_node(arg.args[1]):
                    arg = arg.args[0]
                elif arg.args[1].op == "sub" and _is_nonneg_node(arg.args[0]):
                    arg = arg.args[1]
            if arg.op == "sub" and len(arg.args) == 2 and arg.args[1].op == "rmax" and _expr.canonical(arg.args[0]) == _expr.canonical(arg.args[1].args[0]):
                return 1.0
    return 0.0


def _exp_err(x, ex, v, *, base2=False, nonpos=False):
    """Bound on |exp(x') - exp(x)| for |x' - x| <= ex (exact 0 at -inf/underflow and FP32 +inf overflow, never NaN)."""
    x = np.asarray(x, dtype=np.float64)
    ex = np.asarray(ex, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    scale = math.log(2.0) if base2 else 1.0
    under = -1075.0 if base2 else -746.0
    ovf_hi = 128.0005 if base2 else 88.723
    ovf_lo = 127.9995 if base2 else 88.722
    with np.errstate(all="ignore"):
        if nonpos:
            # Proven x' <= 0 => exp(x') in [0, 1]; tight exact interval bound avoids spurious blowup
            fn = np.exp2 if base2 else np.exp
            hi = fn(np.minimum(0.0, x + ex))
            lo = fn(x - ex)
            raw = np.maximum(hi - v, v - lo)
            exact_zero = (np.isneginf(x) & np.isfinite(ex)) | ((x + ex) < under)
            return np.where(np.isnan(x) | np.isnan(ex) | np.isnan(v), np.inf,
                            np.where(np.isfinite(raw), raw, np.where(exact_zero, 0.0, np.inf)))
        raw = v * np.expm1(ex * scale)
        exact_zero = (np.isneginf(x) & np.isfinite(ex)) | ((x + ex) < under)
        # Guaranteed FP32 exp/exp2 overflow to +inf (even under ex2.approx 2^-20 error): exact +inf with 0 error.
        exact_inf = np.isfinite(ex) & (np.isposinf(x) | ((x - ex) > ovf_hi))
        # Boundary band where FP32 exp/exp2 may either overflow to +inf or stay near FLT_MAX.
        ambig_ovf = (~exact_inf) & ((x + ex) >= ovf_lo)
        return np.where(
            exact_inf,
            0.0,
            np.where(ambig_ovf, np.inf, np.where(np.isfinite(raw), raw, np.where(exact_zero, 0.0, np.inf))),
        )


def gamma(m):
    return m * U32 / (1 - m * U32)


def block_rstd_bound(vb, ab, eps):
    """L2 step 3b: float64 value and allowance for ``ex.block_rstd(ex.blocks(x, n), eps)``."""
    n = vb.shape[-1]
    g = n * 2.0 ** -23 / (1 - n * 2.0 ** -23)
    s = vb.sum(-1)
    es = ab.sum(-1) + g * (np.abs(vb) + ab).sum(-1)
    m = s * (1.0 / n) + eps
    em = es * (1.0 / n) + 2.0 ** -23 * np.abs(m)
    v = 1.0 / np.sqrt(m)
    lo = np.maximum(m - em, 1e-300)
    return v, 0.5 * em / (lo * np.sqrt(lo)) + 2.0 ** -21 * np.abs(v)


def block_lse_bound(vb, ab):
    """L2: a block logsumexp's float64 value and allowance, over the last axis of ``vb`` (values) and ``ab`` (their
    allowances). logsumexp is 1-Lipschitz in the max norm (the values' allowance passes through), plus the device's own error:
    s >= 1 (the max term is exp(0)); at most 128 additions and 7 rescales (4 subtiles, 2 lane and 1 warp merges) give
    |ds / s| <= 128 * 2^-24 + the fast exp's (2^-22.5 relative, plus |x| 2^-24 from x log2(e), weighted by e^x) ~ 2^-16.5;
    the fast log adds 2^-21 absolute and the final + m 2^-24 |value|. Stated with margin: 2^-14 + 2^-21 |value| (measured
    against float64 on reference and Sleek's kernels, 5 Dec 2026: at most 1.1e-6 at |value| <= 20)."""
    mx = vb.max(-1, keepdims=True)
    v = mx[..., 0] + np.log(np.exp(vb - mx).sum(-1))
    return v, ab.max(-1) + 2.0 ** -14 + 2.0 ** -21 * np.abs(v)


def _bound(node, env, memo, model=None):
    """(float64 value, bound on |float32 evaluation - value|), first order plus the second-order term
    of a product.  A comparison's is (its float64 truth value, where it is uncertain: |a - b| within
    the arguments' bounds and not both exact)."""
    from . import interp as _interp

    if id(node) in memo:
        return memo[id(node)]
    model = model or _interp.DSL
    _NP_DT = _interp._NP_DT
    _cub_fn = _interp._cub_fn
    _bad = _interp._bad
    _CMP = _interp._CMP
    if node.op == "segsum":                           # W2: float64 sum; n float32 additions are within n * 2^-24 of the sum of magnitudes
        src, off, pos = env[node.args[0].attr[1]]
        cnt = np.diff(off)
        R, C = env["%shape"]
        if len(node.args) > 1:
            iv, ie = _bound(node.args[1], env, memo, model)
            iv, ie = np.broadcast_to(iv, (R, C)).astype(np.float64), np.broadcast_to(ie, (R, C)).astype(np.float64)
        else:
            iv, ie = np.zeros((R, C)), np.zeros((R, C))
        tot, mag = np.zeros((R, C)), np.zeros((R, C))
        for l in range(int(cnt.max()) if R else 0):
            sel = np.nonzero(cnt > l)[0]
            x = src[pos[off[sel] + l]].astype(np.float64)
            tot[sel] += x
            mag[sel] += np.abs(x)
        out = (iv + tot, ie + cnt[:, None] * 2.0 ** -24 * (np.abs(iv) + mag))
        memo[id(node)] = out
        return out
    a = [_bound(x, env, memo, model) for x in node.args]
    op = node.op
    if op in ("rle", "ntr", "rbk", "sbk", "ubk", "three_way", "batched_dual_quantize", "radix_sort", "batched_topk", "segmented_radix_sort", "grouped_matmul", "rope", "out_slot"):
        sh = env["%shape"]
        if op == "out_slot":
            slot = memo[("%slots", id(node.args[0]))][node.attr]
            v, e = slot if isinstance(slot, tuple) else (slot, np.zeros(np.shape(slot), dtype=np.float64))
        elif op == "rope":
            rt = env.get("%rope")
            if rt is None:
                raise _bad("rope requires rope={'cos': ..., 'sin': ...} metadata", "pass rope=...")
            cos_t = np.asarray(rt["cos"], dtype=np.float64)
            sin_t = np.asarray(rt["sin"], dtype=np.float64)
            X = np.asarray(a[0][0], dtype=np.float64)
            M_r, C_r = X.shape
            T_r, H_r = cos_t.shape
            pos = np.arange(M_r) % T_r
            j = np.arange(C_r // 2) % H_r
            cc = cos_t[pos[:, None], j[None, :]]
            ss = sin_t[pos[:, None], j[None, :]]
            xe, xo = X[:, 0::2], X[:, 1::2]
            v = np.empty((M_r, C_r), dtype=np.float64)
            e = np.empty((M_r, C_r), dtype=np.float64)
            v[:, 0::2] = cc * xe - ss * xo
            v[:, 1::2] = ss * xe + cc * xo
            e[:, 0::2] = 4.0 * 2.0 ** -23 * (np.abs(cc * xe) + np.abs(ss * xo)) + 1e-7
            e[:, 1::2] = 4.0 * 2.0 ** -23 * (np.abs(ss * xe) + np.abs(cc * xo)) + 1e-7
            out = (v, e)
            memo[id(node)] = out
            return out
        elif op == "grouped_matmul":
            gg = env.get("%grouped")
            if gg is None:
                raise _bad("grouped_matmul requires grouped= metadata", "pass grouped=...")
            mode_g, act_g, raw_prec_g = node.attr
            prec_g = raw_prec_g if isinstance(raw_prec_g, str) else ("mxfp8" if raw_prec_g else "bf16")
            off = np.asarray(gg["offsets"], dtype=np.int64)
            E = len(off) - 1
            if prec_g in ("mxfp8", "mxfp4", "nvfp4"):
                from .formats import FORMATS, e2m1_unpack
                fmt_g = FORMATS[prec_g]
                a_raw = np.asarray(gg["a"], dtype=np.uint8)
                b_raw = np.asarray(gg["b"], dtype=np.uint8)
                if prec_g in ("mxfp4", "nvfp4"):
                    k_expected = np.asarray(gg["a_sf"]).shape[1] * fmt_g.block
                    if a_raw.shape[1] == k_expected // 2:
                        a_raw = e2m1_unpack(a_raw)
                    if b_raw.shape[1] == k_expected // 2:
                        b_raw = e2m1_unpack(b_raw)
                if mode_g == "var_m":
                    A = fmt_g.dequantise(a_raw, gg["a_sf"], axis=1).astype(np.float64)
                    B = fmt_g.dequantise(b_raw, gg["b_sf"], axis=1).astype(np.float64)
                else:
                    A = fmt_g.dequantise(a_raw, gg["a_sf"], axis=0).astype(np.float64)
                    B = fmt_g.dequantise(b_raw, gg["b_sf"], axis=0).astype(np.float64)
            else:
                A = np.asarray(a[0][0], dtype=np.float64)
                B = np.asarray(gg["b"], dtype=np.float64)
            if mode_g in ("var_m", "var_m_nn"):
                TK, K = A.shape
                N = B.shape[0] // E if mode_g == "var_m" else B.shape[1]
                val = np.zeros((TK, N), dtype=np.float64)
                alw = np.zeros((TK, N), dtype=np.float64)
                for ge in range(E):
                    s0, s1 = int(off[ge]), int(off[ge + 1])
                    if s1 > s0:
                        Ae = A[s0:s1]
                        if mode_g == "var_m":
                            Be = B[ge * N:(ge + 1) * N]
                            val[s0:s1] = Ae @ Be.T
                            alw[s0:s1] = (K * 2.0 ** -22) * (np.abs(Ae) @ np.abs(Be).T) + 1e-6
                        else:
                            Be = B[ge * K:(ge + 1) * K]
                            val[s0:s1] = Ae @ Be
                            alw[s0:s1] = (K * 2.0 ** -22) * (np.abs(Ae) @ np.abs(Be)) + 1e-6
                if act_g == "relu2":
                    from .formats import round_bf16
                    pre_bf = round_bf16(val.astype(np.float32)).astype(np.float64)
                    pre_alw = alw + np.maximum(np.abs(val) * 2.0 ** -7, 2.0 ** -126)
                    memo[("%slots", id(node))] = {"pre": (val, alw)}
                    r = np.maximum(pre_bf, 0.0)
                    v_act = r * r
                    e_act = 2.0 * np.maximum(np.abs(val), 0.0) * pre_alw + pre_alw * pre_alw + np.abs(v_act) * 2.0 ** -6 + 1e-6
                    out = (v_act, e_act)
                else:
                    memo[("%slots", id(node))] = {}
                    out = (val, alw)
            else:
                TK, M = A.shape
                N = B.shape[1]
                val = np.zeros((E * M, N), dtype=np.float64)
                alw = np.zeros((E * M, N), dtype=np.float64)
                for ge in range(E):
                    s0, s1 = int(off[ge]), int(off[ge + 1])
                    if s1 > s0:
                        Ae = A[s0:s1]
                        Be = B[s0:s1]
                        val[ge * M:(ge + 1) * M] = Ae.T @ Be
                        alw[ge * M:(ge + 1) * M] = ((s1 - s0) * 2.0 ** -22) * (np.abs(Ae).T @ np.abs(Be)) + 1e-6
                memo[("%slots", id(node))] = {}
                out = (val, alw)
            memo[id(node)] = out
            return out
        elif op == "batched_topk":
            k_dt = _NP_DT[node.args[0].dtype]
            lg, vm = node.attr
            kk = int(a[1][0])
            v_arg = np.broadcast_to(np.asarray(a[2][0], _NP_DT[node.args[2].dtype]), sh) if vm == "pairs" else None
            v, slots = _cub_fn(env, "batched_topk_eval")(np.broadcast_to(np.asarray(a[0][0], k_dt), sh), v_arg, kk, bool(lg), vm == "index", k_dt)
            memo[("%slots", id(node))] = slots
            out = (v, np.zeros(v.shape, dtype=np.float64))
            memo[id(node)] = out
            return out
        elif op == "segmented_radix_sort":
            if env.get("%seg_beg") is None or env.get("%seg_end") is None:
                raise _bad("segmented_radix_sort requires seg_beg and seg_end metadata", "pass seg_beg=..., seg_end=...")
            k_dt = _NP_DT[node.args[0].dtype]
            has_vals = len(node.args) >= 2 and node.args[1].op == "in"
            v_arg = np.broadcast_to(np.asarray(a[1][0], _NP_DT[node.args[1].dtype]), sh) if has_vals else None
            v, slots = _cub_fn(env, "segmented_radix_sort_eval")(np.broadcast_to(np.asarray(a[0][0], k_dt), sh), v_arg,
                                                  env.get("%seg_beg"), env.get("%seg_end"), bool(node.attr), k_dt)
            memo[("%slots", id(node))] = slots
            e = np.zeros(v.shape, dtype=np.float64)
        elif op == "radix_sort":
            k_dt = _NP_DT[node.args[0].dtype]
            has_vals = len(node.args) >= 2 and node.args[1].op == "in"
            v_arg = np.broadcast_to(np.asarray(a[1][0], _NP_DT[node.args[1].dtype]), sh) if has_vals else None
            bit_off = 2 if has_vals else 1
            b0 = int(a[bit_off][0]) if len(a) > bit_off else 0
            b1 = int(a[bit_off + 1][0]) if len(a) > bit_off + 1 else 32
            v, slots = _cub_fn(env, "radix_sort_eval")(np.broadcast_to(np.asarray(a[0][0], k_dt), sh), v_arg, bool(node.attr), b0, b1, k_dt)
            memo[("%slots", id(node))] = slots
            e = np.zeros(v.shape, dtype=np.float64)
        elif op == "batched_dual_quantize":
            v, slots = _cub_fn(env, "batched_dual_quantize_eval")(a[0][0], env.get("%dual_meta"), env.get("%dual_sf_len"),
                                                   fmt="mxfp8_e5m2" if node.attr == "e5m2" else "mxfp8")
            memo[("%slots", id(node))] = slots
            env["%dual_sf"] = slots["sf"]
            out = (v, np.zeros(v.shape, dtype=np.float64))
            memo[id(node)] = out
            return out
        elif op == "rope":
            rt = env.get("%rope")
            if rt is None:
                raise _bad("rope requires rope={'cos': ..., 'sin': ...} metadata", "pass rope=...")
            cos_t = np.asarray(rt["cos"], dtype=np.float32)
            sin_t = np.asarray(rt["sin"], dtype=np.float32)
            X = np.asarray(a[0], dtype=np.float32)
            M_r, C_r = X.shape
            T_r, H_r = cos_t.shape
            pos = np.arange(M_r) % T_r
            j = np.arange(C_r // 2) % H_r
            cc = cos_t[pos[:, None], j[None, :]]
            ss = sin_t[pos[:, None], j[None, :]]
            xe, xo = X[:, 0::2], X[:, 1::2]
            v = np.empty_like(X)
            v[:, 0::2] = np.float32(cc * xe - ss * xo)
            v[:, 1::2] = np.float32(ss * xe + cc * xo)
            memo[id(node)] = v
            return v
        elif op == "rle":
            k_dt = _NP_DT[node.args[0].dtype]
            v, slots = _cub_fn(env, "rle_eval")(np.broadcast_to(np.asarray(a[0][0], k_dt), sh), k_dt)
            memo[("%slots", id(node))] = slots
            e = np.zeros(v.shape, dtype=np.float64)
        elif op == "ntr":
            k_dt = _NP_DT[node.args[0].dtype]
            v, slots = _cub_fn(env, "ntr_eval")(np.broadcast_to(np.asarray(a[0][0], k_dt), sh), k_dt)
            memo[("%slots", id(node))] = slots
            e = np.zeros(v.shape, dtype=np.float64)
        elif op == "rbk":
            k_dt, v_dt = _NP_DT[node.args[0].dtype], _NP_DT[node.args[1].dtype]
            v, slots = _cub_fn(env, "rbk_eval")(np.broadcast_to(np.asarray(a[0][0], k_dt), sh),
                                 np.broadcast_to(a[1][0], sh), node.attr, k_dt, v_dt, bound=True, ex=a[1][1])
            memo[("%slots", id(node))] = slots
            e = np.zeros(v.shape, dtype=np.float64)
        elif op == "sbk":
            sop, inc = node.attr
            k_dt, v_dt = _NP_DT[node.args[0].dtype], _NP_DT[node.args[1].dtype]
            if v_dt == np.float32:
                iv, ie = (float(a[2][0]), float(a[2][1])) if len(a) > 2 else ((-0.0 if sop == "add" else np.nan), 0.0)
                v, e = _cub_fn(env, "sbk_eval")(np.broadcast_to(np.asarray(a[0][0], k_dt), sh),
                                 np.broadcast_to(a[1][0], sh), sop, inc, iv, k_dt, v_dt, bound=True, ex=a[1][1], ie=ie)
            else:
                ident = v_dt(0 if sop == "add" else (2 ** 31 - 1 if (sop == "min" and node.dtype == dt.i32) else
                             2 ** 32 - 1 if (sop == "min" and node.dtype == dt.u32) else
                             -2 ** 31 if (sop == "max" and node.dtype == dt.i32) else 0))
                iv = v_dt(a[2][0]) if len(a) > 2 else ident
                v = _cub_fn(env, "sbk_eval")(np.broadcast_to(np.asarray(a[0][0], k_dt), sh),
                              np.broadcast_to(np.asarray(a[1][0], v_dt), sh), sop, inc, iv, k_dt, v_dt)
                e = np.zeros(v.shape, dtype=np.float64)
        elif op == "ubk":
            k_dt, v_dt = _NP_DT[node.args[0].dtype], _NP_DT[node.args[1].dtype]
            v, slots = _cub_fn(env, "ubk_eval")(np.broadcast_to(np.asarray(a[0][0], k_dt), sh),
                                 np.broadcast_to(np.asarray(a[1][0], v_dt), sh), k_dt, v_dt)
            memo[("%slots", id(node))] = slots
            e = np.zeros(v.shape, dtype=np.float64)
        else:  # three_way
            pred1, pred2 = node.attr
            np_dt = _NP_DT[node.args[0].dtype]
            v, slots = _cub_fn(env, "three_way_eval")(np.broadcast_to(np.asarray(a[0][0], np_dt), sh), pred1, pred2, a[1][0], a[2][0], np_dt)
            memo[("%slots", id(node))] = slots
            e = np.zeros(v.shape, dtype=np.float64)
        out_dt = np.float64 if node.dtype == dt.f32 else (np.uint8 if node.dtype in (dt.e4m3, dt.e5m2) else _NP_DT[node.dtype])
        out = (np.asarray(v, dtype=out_dt), np.asarray(e, dtype=np.float64))
        memo[id(node)] = out
        return out
    if op == "histogram":
        x_dt = _NP_DT[node.args[0].dtype]
        v = _cub_fn(env, "histogram_even_eval")(np.asarray(a[0][0], x_dt), a[1][0], a[2][0], env["%bins"], x_dt)
        out = (v, np.zeros(v.shape, dtype=np.float64))
        memo[id(node)] = out
        return out
    if node.dtype in (dt.i32, dt.u32, dt.u16, dt.u8, dt.i64):                       # CUB 2c/4/6a & W2: exact integer arithmetic / compaction / doc_bounds / histogram (zero error)
        np_dt = _NP_DT[node.dtype]
        with np.errstate(all="ignore"):
            if op in ("in", "row", "col"):
                v, e = env[node.attr[1]]
            elif op == "param":
                v, e = np_dt(env["%param"][node.attr]), np.float64(0.0)
            elif op == "lit":
                v, e = np_dt(node.attr), np.float64(0.0)
            elif op == "colidx":
                v = np.broadcast_to(np.arange(env["%shape"][1], dtype=np_dt)[None, :], env["%shape"])
                e = np.zeros(env["%shape"], dtype=np.float64)
            elif op in ("add", "sub", "mul"):
                f = {"add": np.add, "sub": np.subtract, "mul": np.multiply}[op]
                v = f(np.asarray(a[0][0], np_dt), np.asarray(a[1][0], np_dt), dtype=np_dt)
                e = np.zeros(np.shape(v), dtype=np.float64)
            elif op in ("min", "max"):
                v = (np.minimum if op == "min" else np.maximum)(np.asarray(a[0][0], np_dt), np.asarray(a[1][0], np_dt))
                e = np.zeros(np.shape(v), dtype=np.float64)
            elif op in ("rsum", "rmin", "rmax"):
                x = np.broadcast_to(np.asarray(a[0][0], np_dt), env["%shape"])
                if op == "rsum":
                    v = np.add.reduce(x, axis=-1, keepdims=True, dtype=np_dt)
                else:
                    v = x.min(axis=-1, keepdims=True) if op == "rmin" else x.max(axis=-1, keepdims=True)
                e = np.zeros(v.shape, dtype=np.float64)
            elif op == "scan":
                sop, inc = node.attr
                x = np.broadcast_to(np.asarray(a[0][0], np_dt), env["%shape"])
                ident = np_dt(0 if sop == "add" else (2 ** 31 - 1 if (sop == "min" and node.dtype == dt.i32) else
                              2 ** 32 - 1 if (sop == "min" and node.dtype == dt.u32) else
                              -2 ** 31 if (sop == "max" and node.dtype == dt.i32) else 0))
                iv = np_dt(a[1][0]) if len(a) > 1 else ident
                v = _cub_fn(env, "scan_int")(x, sop, iv, inc, np_dt)
                e = np.zeros(v.shape, dtype=np.float64)
            elif op == "select":
                mode, pred = node.attr
                x = np.broadcast_to(np.asarray(a[0][0], np_dt), env["%shape"])
                v, cnt = _cub_fn(env, "select_eval")(x, mode, pred, a[1][0] if len(a) > 1 else None, np_dt)
                memo[("%sel_cnt", id(node))] = cnt
                e = np.zeros(v.shape, dtype=np.float64)
            elif op == "select_count":
                v = memo[("%sel_cnt", id(node.args[0]))]
                e = np.zeros(v.shape, dtype=np.float64)
            elif op == "doc_bounds":
                v = _cub_fn(env, "doc_bounds_eval")(np.broadcast_to(np.asarray(a[0][0], np.int64), env["%shape"]), a[1][0], a[2][0])
                e = np.zeros(v.shape, dtype=np.float64)
            elif op == "eos_segments":
                v = np.cumsum(np.broadcast_to(np.asarray(a[0][0], np.int64), env["%shape"]) == np.int64(a[1][0]), axis=-1, dtype=np.int32)
                e = np.zeros(v.shape, dtype=np.float64)
            elif op == "colidx":
                v = np.broadcast_to(np.arange(env["%shape"][1], dtype=np_dt)[None, :], env["%shape"])
                e = np.zeros(v.shape, dtype=np.float64)
            elif op == "rowmod":
                v = (np.arange(env["%shape"][0], dtype=np_dt) % np_dt(env["%shape"][1]))[:, None]
                e = np.zeros(v.shape, dtype=np.float64)
            elif op in ("health_scan", "health_merge"):
                v = _interp._exact(node, {**env, **{k: (val[0] if isinstance(val, tuple) else val) for k, val in env.items() if not k.startswith("%")}}, {}, model)
                e = np.zeros(v.shape, dtype=np.float64)
            elif op == "rat":
                x = env["%raw"][node.args[0].attr[1]]
                ix = np.full(x.shape[0], node.attr) if len(node.args) == 1 else np.asarray(env["%raw"][node.args[1].attr[1]]).astype(np.int64)
                v = x[np.arange(x.shape[0]), ix].astype(np_dt).reshape(-1, 1)
                e = np.zeros(v.shape, dtype=np.float64)
            else:
                raise _bad(f"no integer bound for {op}", "add, sub, mul, min, max, rsum, rmin, rmax, scan, select, doc_bounds")
        out = (np.asarray(v, dtype=np_dt), np.asarray(e, dtype=np.float64))
        memo[id(node)] = out
        return out
    with np.errstate(all="ignore"):
        if op in ("in", "row", "col"):
            v, e = env[node.attr[1]]
        elif op == "colidx":
            v = np.broadcast_to(np.arange(env["%shape"][1], dtype=np.float64)[None, :], env["%shape"])
            e = np.zeros(env["%shape"])
        elif op == "rowmod":
            v = (np.arange(env["%shape"][0], dtype=np.int32) % np.int32(env["%shape"][1])).astype(np.float64)[:, None]
            e = np.zeros(v.shape)
        elif op == "batched_transpose":
            x, xe = a[0]
            rr, cc = int(a[1][0]), int(a[2][0])
            B = x.shape[0]
            xt = np.ascontiguousarray(x.reshape(B, rr, cc).transpose(0, 2, 1)).reshape(B, rr * cc)
            et = np.ascontiguousarray(xe.reshape(B, rr, cc).transpose(0, 2, 1)).reshape(B, rr * cc)
            if len(a) > 3:
                d, de = a[3]
                d = np.asarray(d, np.float64).reshape(B, 1)
                de = np.asarray(de, np.float64).reshape(B, 1)
                v = xt / d
                e = (et + np.abs(v) * de) / np.abs(d) + np.abs(v) * (2.0 ** -24)
            else:
                v, e = xt, et
        elif op == "rowsel":
            rr = np.arange(env["%shape"][0]).reshape(-1, 1) % 2 == 0
            (v0, e0), (v1, e1) = a[0], a[1]
            v, e = np.where(rr, v0, v1), np.where(rr, e0, e1)
        elif op == "rat":                          # W2: exact: the input's element (its own error is the input's: none)
            x = env["%raw"][node.args[0].attr[1]]
            ix = np.full(x.shape[0], node.attr) if len(node.args) == 1 else np.asarray(env["%raw"][node.args[1].attr[1]]).astype(np.int64)
            v, e = x[np.arange(x.shape[0]), ix].astype(np.float64).reshape(-1, 1), np.zeros((x.shape[0], 1))
        elif op == "lit":
            v, e = np.float64(node.attr), 0.0
        elif op == "param":
            v, e = np.float64(np.float32(env["%param"][node.attr])), 0.0
        elif op == "ncols":
            v, e = np.float64(env["%ncols"]), 0.0
        elif op in ("numel", "aux"):
            v, e = np.float64(env["%numel"]), 0.0
        elif op in ("blocks", "col_blocks"):
            v, e = a[0]
        elif op == "brstd":
            n, eps = node.attr
            x, ex = a[0]
            x = np.asarray(x, np.float64)
            ex = np.broadcast_to(np.asarray(ex, np.float64), x.shape)
            rows, cols = x.shape
            v, e = block_rstd_bound(x.reshape(rows, cols // n, n), ex.reshape(rows, cols // n, n), eps)
        elif op == "spread":
            n = node.attr[0]
            bv, be = a[0]
            v, e = np.repeat(bv, n, axis=-1), np.repeat(be, n, axis=-1)
        elif op == "cast":
            v, e = a[0]
        elif op == "round":
            v, e = a[0]
            bits, emin = (8, -126) if node.dtype == dt.bf16 else (11, -14)
            # half the step; below the smallest normal the step is fixed (BF16 2^-133, FP16 2^-24: evidence/store-subnormal-step.md)
            ulp = np.ldexp(1.0, np.maximum(np.frexp(np.abs(v) + e)[1] - bits, emin - bits + 1))
            e = e + ulp / 2
        elif op in ("add", "sub"):
            (x, ex), (y, ey) = a
            v = x + y if op == "add" else x - y
            e = ex + ey
            e = np.where(np.isnan(v) | np.isnan(e), np.inf, e)
            for t in model.terms(op, v):
                e = e + t
            v, e = _fp32_overflow(v, e)
        elif op == "mul":
            (x, ex), (y, ey) = a
            v = x * y
            e = _mul_err(np.abs(x), ey) + _mul_err(np.abs(y), ex) + _mul_err(ex, ey)
            e = np.where(np.isnan(v), np.inf, e)
            for t in model.terms(op, v):
                e = e + t
            v, e = _fp32_overflow(v, e)
        elif op == "div":
            (x, ex), (y, ey) = a
            v = x / y
            lb = _pos_lower_bound(node.args[1])
            den = np.maximum(np.abs(y) - ey, lb) if lb > 0.0 else (np.abs(y) - ey)
            num = ex + _mul_err(np.abs(v), ey)
            e = np.where((den > 0) & np.isfinite(den), num / den,
                         np.where(np.isinf(y) & np.isfinite(ey) & np.isfinite(x) & np.isfinite(ex), 0.0, np.inf))
            e = np.where(np.isnan(v) | np.isnan(e), np.inf, e)
            for t in model.terms(op, v):
                e = e + t
            v, e = _fp32_overflow(v, e)
        elif op in ("abs", "neg"):
            v, e = (np.abs(a[0][0]) if op == "abs" else -a[0][0]), a[0][1]
        elif op == "erf":
            x, ex = a[0]
            v = _interp.erf64(x)
            e = (2 / math.sqrt(math.pi)) * ex
            for t in model.terms(op, v):
                e = e + t
        elif op == "exp":
            x, ex = a[0]
            nonpos = _is_nonpos_node(node.args[0])
            v = np.exp(x)
            if not nonpos:
                exact_inf = np.isfinite(ex) & (np.isposinf(x) | ((x - ex) > 88.723))
                v = np.where(exact_inf, np.inf, v)
            e = _exp_err(x, ex, v, base2=False, nonpos=nonpos)
            for t in model.terms(op, v):
                e = e + t
            e = model.flushed(op, v, e)
        elif op in ("tanh", "tanh_approx"):
            x, ex = a[0]
            v = np.tanh(x)
            t0 = np.tanh(np.maximum(np.abs(x) - ex, 0))
            e = _mul_err(ex, 1 - t0 * t0)
            for t in model.terms(op, v):
                e = e + t
        elif op in ("exp2", "ex2_approx_ftz"):
            x, ex = a[0]
            nonpos = _is_nonpos_node(node.args[0])
            v = np.exp2(x)
            if not nonpos:
                exact_inf = np.isfinite(ex) & (np.isposinf(x) | ((x - ex) > 128.0005))
                v = np.where(exact_inf, np.inf, v)
            e = _exp_err(x, ex, v, base2=True, nonpos=nonpos)
            for t in model.terms(op, v):
                e = e + t
            e = model.flushed(op, v, e)
        elif op == "exp2_poly":
            import struct as _st
            x, ex = a[0]
            hs = node.attr if isinstance(node.attr, (tuple, list)) and len(node.attr) == 4 else ("0x3f800000", "0x3f320755", "0x3e67bd33", "0x3da04af5")
            c0, c1, c2, c3 = (float(_st.unpack("<f", _st.pack("<I", int(h, 16)))[0]) for h in hs)
            with np.errstate(all="ignore"):
                k = np.floor(x)
                f = x - k
                p = ((c3 * f + c2) * f + c1) * f + c0
                scale = np.exp2(k)
                v = p * scale
                dp = (3.0 * c3 * f + 2.0 * c2) * f + c1
                e = _mul_err(np.abs(dp * scale), ex) + _mul_err(4.0 * U32, np.abs(v))
        elif op == "rcp_approx":
            x, ex = a[0]
            with np.errstate(all="ignore"):
                v = 1.0 / x
                lb = _pos_lower_bound(node.args[0])
                den = np.maximum(np.abs(x) - ex, lb) if lb > 0.0 else (np.abs(x) - ex)
                sub_in = np.isfinite(x) & (den < TINY32)
                num = _mul_err(np.abs(v), ex)
                e = np.where((den > 0) & np.isfinite(den) & (~sub_in), num / den,
                             np.where(np.isinf(x) & np.isfinite(ex), 0.0, np.inf))
                e = np.where(np.isnan(v) | np.isnan(e), np.inf, e)
                for t in model.terms(op, v):
                    e = e + t
                e = model.flushed(op, v, e)
                v, e = _fp32_overflow(v, e)
        elif op in ("log2", "lg2_approx"):
            x, ex = a[0]
            v = np.log2(x)
            lb = _pos_lower_bound(node.args[0])
            if lb > 0.0:
                lo = np.maximum(x - ex, lb)
                hi = x + ex
                e = np.where(np.isnan(v) | np.isnan(ex), np.inf, np.maximum(np.log2(hi) - v, v - np.log2(lo)))
            else:
                e = ex / (np.maximum(np.abs(x) - ex, 1e-300) * math.log(2.0))
            for t in model.terms(op, v):
                e = e + t
        elif op == "log":
            x, ex = a[0]
            v = np.log(x)
            lb = _pos_lower_bound(node.args[0])
            if lb > 0.0:
                lo = np.maximum(x - ex, lb)
                hi = x + ex
                e = np.where(np.isnan(v) | np.isnan(ex), np.inf, np.maximum(np.log(hi) - v, v - np.log(lo)))
            else:
                e = ex / np.maximum(np.abs(x) - ex, 1e-300)
            for t in model.terms(op, v):
                e = e + t
        elif op == "log1p":
            x, ex = a[0]
            v = np.log1p(x)
            e = ex / np.maximum(np.abs(1.0 + x) - ex, 1e-300)
            for t in model.terms(op, v):
                e = e + t
        elif op == "expm1":
            x, ex = a[0]
            v = np.expm1(x)
            e = _exp_err(x, ex, np.exp(x), base2=False)
            for t in model.terms(op, v):
                e = e + t
        elif op == "mul_rn":
            (x, ex), (y, ey) = a
            v = x * y
            e = _mul_err(np.abs(x), ey) + _mul_err(np.abs(y), ex) + _mul_err(ex, ey)
            e = np.where(np.isnan(v), np.inf, e)
            for t in model.terms(op, v):
                e = e + t
            v, e = _fp32_overflow(v, e)
        elif op == "sqrt":
            x, ex = a[0]
            v = np.sqrt(x)
            # Exact finite 1/2-Holder bound at x==0 (sqrt(ex)) and conjugate bound for x>0 (S4.14e)
            e_lo = np.where(
                x >= ex,
                np.where(v > 0.0, ex / (v + np.sqrt(np.maximum(x - ex, 0.0))), np.sqrt(np.maximum(ex, 0.0))),
                v,
            )
            e_hi = np.where(v > 0.0, ex / (v + np.sqrt(np.maximum(x + ex, 0.0))), np.sqrt(np.maximum(ex, 0.0)))
            e = np.where(np.isnan(v) | np.isnan(ex), np.inf, np.maximum(e_lo, e_hi))
            for t in model.terms(op, v):
                e = e + t
        elif op == "rsqrt":
            x, ex = a[0]
            v = 1.0 / np.sqrt(x)
            lo = np.maximum(x - ex, 1e-300)
            e_raw = np.abs(1.0 / np.sqrt(lo) - v)
            e = np.where(np.isnan(e_raw), np.inf, e_raw)
            for t in model.terms(op, v):
                e = e + t
        elif op in ("sin_approx", "cos_approx"):          # |sin'|, |cos'| <= 1
            x, ex = a[0]
            v = np.sin(x) if op == "sin_approx" else np.cos(x)
            e = ex
            for t in model.terms(op, v):
                e = e + t
        elif op == "fma":                                   # a product's terms, then one rounding
            (x, ex), (y, ey), (z, ez) = a
            v = x * y + z
            e = _mul_err(np.abs(x), ey) + _mul_err(np.abs(y), ex) + _mul_err(ex, ey) + ez
            e = np.where(np.isnan(v), np.inf, e)
            for t in model.terms(op, v):
                e = e + t
            v, e = _fp32_overflow(v, e)
        elif op in ("even", "odd"):
            (x, ex), k = a[0], 0 if op == "even" else 1
            x = np.asarray(x)
            v, e = x[..., k::2], np.broadcast_to(ex, x.shape)[..., k::2]
        elif op in ("half_lo", "half_hi"):
            (x, ex) = a[0]
            x = np.asarray(x)
            half = x.shape[-1] // 2
            ex_b = np.broadcast_to(ex, x.shape)
            v = x[..., :half] if op == "half_lo" else x[..., half:]
            e = ex_b[..., :half] if op == "half_lo" else ex_b[..., half:]
        elif op in ("interleave", "pack_pairs"):
            (x, ex), (y, ey) = a
            v, e = _interp._interleave(x, y), _interp._interleave(np.broadcast_to(ex, np.shape(x)), np.broadcast_to(ey, np.shape(y)))
        elif op in ("min", "max"):
            (x, ex), (y, ey) = a
            v = np.minimum(x, y) if op == "min" else np.maximum(x, y)
            e = np.maximum(ex, ey)
        elif op == "causal_mask":
            scores = np.asarray(a[0][0], dtype=np.float64)
            t_len, _hq, tkv_len = scores.shape
            q_off = int(round(float(np.asarray(a[1][0]).ravel()[0])))
            win = int(round(float(np.asarray(a[2][0]).ravel()[0]))) if len(a) >= 3 else 0
            qp = np.arange(t_len, dtype=np.int64)[:, None] + q_off
            kp = np.arange(tkv_len, dtype=np.int64)[None, :]
            valid = kp <= qp
            if win > 0:
                valid = valid & (kp >= (qp - win + 1))
            v = np.broadcast_to(valid[:, None, :], scores.shape)
            unsure = np.zeros(scores.shape, dtype=bool)
            memo[id(node)] = (v, unsure)
            return memo[id(node)]
        elif op in _CMP:
            (x, ex), (y, ey) = a
            unsure = ~((np.abs(x - y) > ex + ey) | ((ex + ey) == 0))
            memo[id(node)] = (_CMP[op](x, y), unsure)
            return memo[id(node)]
        elif op == "where":
            (c, unsure), (x, ex), (y, ey) = a
            v = np.where(c, x, y)
            diff_xy = np.where(x == y, 0.0, np.abs(x - y))
            e = np.where(unsure, np.maximum(ex, ey) + diff_xy, np.where(c, ex, ey))
        elif op == "bcast":
            to = env["%shape"] if node.attr == "full" else (env["%shape"][0], 1)
            v, e = np.broadcast_to(a[0][0], to), np.broadcast_to(a[0][1], to)
        elif op in _expr.ROWRED:
            sh_r = (env["%shape"][0], env["%shape"][1] // 2) if node.args[0].kind == "pair" else env["%shape"]
            n = sh_r[1]
            x = np.broadcast_to(a[0][0], sh_r)
            ex = np.broadcast_to(a[0][1], sh_r)
            if op in ("rsum", "rmean"):
                v = x.sum(axis=-1, keepdims=True)
                e = ex.sum(axis=-1, keepdims=True) + gamma(model.depth(n)) * np.abs(x).sum(axis=-1, keepdims=True)
                if op == "rmean":
                    v = v / n
                    e = e / n
                    for t in model.terms("div", v):
                        e = e + t
            else:
                v = x.max(axis=-1, keepdims=True) if op == "rmax" else x.min(axis=-1, keepdims=True)
                e = ex.max(axis=-1, keepdims=True)
        elif op in _expr.ALLRED:
            x = np.broadcast_to(a[0][0], env["%shape"])
            ex = np.broadcast_to(a[0][1], env["%shape"])
            if op in ("all_sum", "all_mean"):
                total = x.size
                c, r = model.split(total)
                v = np.array(x.sum())
                e = np.array(ex.sum() + gamma(model.depth(c) + model.depth(r)) * np.abs(x).sum())
                if op == "all_mean":
                    v = v / total
                    e = e / total
                    for t in model.terms("div", v):
                        e = e + t
            else:
                v = np.array(x.max() if op == "all_max" else x.min())
                e = np.array(ex.max())
        elif op == "scan":
            sop, inc = node.attr
            x = np.broadcast_to(a[0][0], env["%shape"])
            ex = np.broadcast_to(a[0][1], env["%shape"])
            iv, ie = (float(a[1][0]), float(a[1][1])) if len(a) > 1 else ((-0.0 if sop == "add" else np.nan), 0.0)
            v, e = _cub_fn(env, "scan_f64_bound")(x, ex, sop, iv, ie, inc)
        elif op == "select":
            mode, pred = node.attr
            x = np.broadcast_to(np.asarray(a[0][0], np.float32), env["%shape"])
            v, cnt = _cub_fn(env, "select_eval")(x, mode, pred, a[1][0] if len(a) > 1 else None, np.float32)
            memo[("%sel_cnt", id(node))] = cnt
            e = np.zeros(v.shape, dtype=np.float64)
        else:
            raise _bad(f"no bound for {op}", f"one of the tree's operations: {', '.join(_expr.OPS)}")
    e_arr = np.asarray(e, dtype=np.float64)
    # Invariant (S4.9c): bound mode never emits NaN allowance; unbounded elements carry +inf explicitly.
    e_arr = np.where(np.isnan(e_arr), np.inf, e_arr)
    out = (np.asarray(v, dtype=np.float64), e_arr)
    memo[id(node)] = out
    return out
