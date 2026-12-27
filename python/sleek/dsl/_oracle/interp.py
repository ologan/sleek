# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""A NumPy interpreter of the program surface: what a program computes, without the GPU.

  run(p, given, mode="exact", acc=acc32)   the epilogue and the stores in float32 arithmetic, on the
                                           FP32 accumulator a sibling kernel produced (sibling(p))
  run(p, given, mode="bound")              everything in float64 from the dequantised operands, with a
                                           first-order bound on |FP32 evaluation - float64| per element

Data: a dense tensor is a NumPy array in its declared dim order (float32 holding exactly representable
values for 16-bit inputs; uint16 BF16 bits for 16-bit outputs); a block-scaled tensor is
``{"codes": uint8 [dims], "scales": uint8 E8M0 [other dim, blocked dim / 32]}`` (logical, not the
128x4 blocked layout: ``block_scales`` / ``unblock_scales`` convert); a float32 scalar is a NumPy
float32.  Bound mode returns ``{"value": float64, "allow": float64}`` per output (MX outputs: the value
before quantisation; ``mx_bound_ok`` checks GPU codes against it with the GPU's own scales).

Exact mode reproduces the device bit for bit where the device's float32 arithmetic is the IEEE
operation the tree names: add, sub, mul, div (if not contracted into fma by the compiler), abs, neg,
the widening cast, round_to (round to nearest even), the stores' rounding and the MX rule
(e = cvt.rp.ue8m0(fl32(amax * fl32(1/448))), codes = cvt.rn.satfinite.e4m3(v * 2^(127-e))).  It does
not reproduce: erf/exp/log/tanh/sqrt (the device's own approximations; here float64 rounded to
float32), and a mul feeding an add that the compiler contracted into one fma.  NumPy only: a faster
float64 erf can be installed (``use_erf64``; the verification layer installs torch's).
"""
from __future__ import annotations

import math
import re

import numpy as np

from .._core import expr as _expr
from .._core.base import EmitError, Where, dt
from .formats import (FORMATS, Format, block_scales, bf16_bits, bf16_value, e2m1_decode, e2m1_encode,  # noqa: F401
                      e2m1_pack, e2m1_unpack, e4m3_decode, e4m3_encode, e8m0_value, mx_dequantise,
                      mx_quantise, mx_scale, round_bf16, unblock_scales)
from .interp_bound import (  # noqa: F401
    SUB_HALF,
    TINY32,
    U32,
    _FLT32_OVF,
    _bound,
    _exp_err,
    _fp32_overflow,
    _is_nonneg_node,
    _is_nonpos_node,
    _mul_err,
    _pos_lower_bound,
    block_lse_bound,
    block_rstd_bound,
    gamma,
)

_NP_DT = {dt.i32: np.int32, dt.u32: np.uint32, dt.u16: np.uint16, dt.u8: np.uint8, dt.i64: np.int64, dt.f32: np.float32}


def _min_max(op, x, y):
    """IEEE minimumNumber / maximumNumber: a NaN loses; -0 < +0."""
    v = np.fmin(x, y) if op == "min" else np.fmax(x, y)
    z = (x == 0) & (y == 0)
    if np.any(z):
        zv = (x + y) if op == "max" else -((-x) + (-y))
        v = np.where(z, zv, v)
    return v


def _cub_fn(env, name):
    """Look up a CUB evaluator installed by ``graph_interp.NODE_RULES``."""
    tbl = env.get("%cub_ops")
    if not tbl or name not in tbl:
        raise _bad(f"CUB op {name!r} has no rule installed in env['%cub_ops']", "evaluate via graph_interp.eval_graph")
    return tbl[name]


_FAST_ERF64 = None


def use_erf64(f):
    """Install ``f`` as the oracle's float64 erf (None: math.erf per element again).  ``f`` maps a float64
    array to its erf elementwise, within 1 ulp of math.erf. The oracle imports no torch; the
    verification layer, which may, installs torch's (sleek/dsl/_verify/fast_erf.py; checked within 1 ulp
    by tests/test_formats.py)."""
    global _FAST_ERF64
    _FAST_ERF64 = f


def erf64(x):
    """float64 erf, elementwise: math.erf per element, or the faster erf ``use_erf64`` installed (math.erf
    per element made the bound-mode oracle 100 s at the up site, [ev:oracle-cost])."""
    x = np.asarray(x, dtype=np.float64)
    if _FAST_ERF64 is not None:
        return np.asarray(_FAST_ERF64(x), dtype=np.float64).reshape(x.shape)
    return np.fromiter(map(math.erf, x.ravel().tolist()), np.float64, count=x.size).reshape(x.shape)


# ------------------------------------------------------------------------------ the interpreter
def _bad(msg, fix):
    return EmitError("E-INTERP", msg, Where.here(), fix)


def ulp32(v):
    """The float32 spacing at |v|, as float64 (0.0 at +-inf, ldexp above FLT_MAX, never NaN)."""
    a = np.abs(np.asarray(v, dtype=np.float64))
    with np.errstate(all="ignore"):
        f32 = a.astype(np.float32)
        sp = np.spacing(f32).astype(np.float64)
        _, exp = np.frexp(np.where(np.isfinite(a), a, 1.0))
        big = np.ldexp(1.0, np.maximum(exp - 24, -149))
        return np.where(np.isfinite(f32), sp, np.where(np.isfinite(a), big, 0.0))


def row_split(total):
    """``fuse``'s reduction over everything: rows of C elements (a multiple of 32, at least 1024), R =
    ceil(total / C) partials (at most 4096); its first pass reduces each row, its second the partials."""
    c = max(1024, -(-total // 4096))
    c = -(-c // 32) * 32
    return c, -(-total // c)


class Model:
    """The device facts the bound and the reductions' exact order need beyond IEEE.

    ``rel``, ``ulps``, ``abs_``: per rounded operation, the device's error on top of the propagated one,
    as rel |v| + ulps ulp32(v) + abs (each present term added in that order).  ``lanes``: a row
    reduction's order -- lane l of a warp takes columns l, l + lanes, ... in order, then a butterfly
    (offsets lanes/2 .. 1) combines the lanes; ``depth(n)`` the bound's summation depth for n terms
    (ceil(n / lanes) + log2(lanes)); ``split(total)`` the two passes of a reduction over everything."""

    def __init__(self, name, rel=None, ulps=None, abs_=None, lanes=32, split=row_split, butterfly="down", vec=1,
                 contract=None, epi=None, flush=()):
        self.name, self.rel, self.ulps, self.abs_ = name, dict(rel or {}), dict(ulps or {}), dict(abs_ or {})
        # W3, the operations the device compiles with a flushing intrinsic (ex2.approx.ftz): a result below the smallest normal
        # (2^-126) may be 0, see ``flushed``.  Arithmetic keeps subnormals (gradual underflow: ``abs_`` below).
        self.flush = frozenset(flush)
        self.lanes, self.split = lanes, split
        # its plan's reduction order --
        # the butterfly's direction ("down": offsets lanes/2 .. 1, fuse's; "up": 1 .. lanes/2), the elements a
        # lane takes at a time (``vec``: 1, or chunks whose inner order is the DSL's and not modelled), and how a
        # product feeding a row sum is emitted ("fma": one rounding; "separate": two; None: not fixed)
        self.butterfly, self.vec, self.contract = butterfly, vec, contract
        # how an addition with a product operand is emitted (the plan's epilogue.<i>.contract, one
        # rule for every epilogue: expr.CONTRACT, each such addition one fma), or None (not fixed: the compiler's choice)
        self.epi = epi

    def with_order(self, butterfly="down", vec=1, contract=None):
        """This model with a program's reduction order (its plan's reduce.butterfly, reduce.vec, reduce.contract)."""
        return Model(self.name, self.rel, self.ulps, self.abs_, self.lanes, self.split, butterfly, vec, contract, self.epi, self.flush)

    def with_epilogue(self, epi):
        """This model with a GEMM plan's epilogue contraction (epilogue.<i>.contract: expr.CONTRACT, or None)."""
        return Model(self.name, self.rel, self.ulps, self.abs_, self.lanes, self.split, self.butterfly, self.vec,
                     self.contract, epi, self.flush)

    def terms(self, op, v):
        out = []
        if op in self.rel:
            r = self.rel[op]
            va = np.asarray(v, dtype=np.float64)
            out.append(np.where(np.isfinite(va), np.abs(va) * r, 0.0))
        if op in self.ulps:
            out.append(self.ulps[op] * ulp32(v))
        if op in self.abs_:
            out.append(self.abs_[op])
        if not out:
            raise _bad(f"no rounding term for {op} in the {self.name} model", "a Model with rel, ulps or abs_ for it")
        return out

    def flushed(self, op, v, e):
        """W3, a flushing operation's bound: when the interval [v - e, v + e] reaches below the smallest normal float32 (2^-126)
        the device may return 0 (ex2.approx.ftz flushes a subnormal result to a signed zero), so the bound covers the hull of the
        interval and 0: radius max(e, |v|), not e + |v|.  Contract: under flush, an output whose true magnitude is below 2^-126 is
        indistinguishable from 0.  Nothing changes where |v| - e >= 2^-126, or for an operation the model does not flush."""
        if op not in self.flush:
            return e
        return np.where(np.abs(v) - e < TINY32, np.maximum(e, np.abs(v)), e)

    def depth(self, n):
        return -(-n // self.lanes) + int(math.log2(self.lanes))


#: The GEMM epilogue's model (the package's terms: the IEEE operations at U32 |v|, exp/tanh/erf at 2^-20 |v|,
#: erf also 2^-126), with log/sqrt/rsqrt 's measured ulps on this card (no program used them
#: ).
DSL = Model("dsl", rel={"add": U32, "sub": U32, "mul": U32, "mul_rn": U32, "div": U32, "fma": U32, "exp": 2.0 ** -20, "tanh": 2.0 ** -20,
                        "tanh_approx": 2.0 ** -20, "erf": 2.0 ** -20, "exp2": 2.0 ** -20, "ex2_approx_ftz": 2.0 ** -20, "expm1": 2.0 ** -20, "rcp_approx": 2.0 ** -22},
            ulps={"log": 1.0, "log1p": 2.0, "sqrt": 0.5, "rsqrt": 2.0, "log2": 2.0, "lg2_approx": 2.0},
            flush=("exp", "exp2", "ex2_approx_ftz", "rcp_approx"),
            # L2 step 3a: sin.approx / cos.approx at PTX ISA 8.5's figure (9.7.3.18-19: max abs error 2^-20.9), which the ISA
            # states for quadrant 00; assumed here for every quadrant, a claim the GPU bound check tests
            # W3: gradual underflow (the arithmetic is not compiled with .ftz): below 2^-126 a rounded operation's error is half the
            # fixed subnormal step, 2^-150, which a later large factor amplifies; |v| 2^-24 reaches 2^-150 at 2^-126 (nothing
            # changes at normal values)
            abs_={"erf": 2.0 ** -126, "sin_approx": 2.0 ** -20.9, "cos_approx": 2.0 ** -20.9,
                  "mul": SUB_HALF, "mul_rn": SUB_HALF, "div": SUB_HALF, "fma": SUB_HALF})        # add and sub of floats are exact below 2^-126


def measured(k, name="measured"):
    """A model with the IEEE operations at U32 |v| and ``k`` (op -> ulps, measured: fuse's calibration)
    for the device's own functions and division."""
    return Model(name, rel={"add": U32, "sub": U32, "mul": U32}, ulps=dict(k))


_CMP = {"lt": np.less, "le": np.less_equal, "eq": np.equal, "ne": np.not_equal}       # a > b traces as b < a (expr.COMPARE)
_INIT = {"sum": 0.0, "mean": 0.0, "max": -np.inf, "min": np.inf}


def fma32(x, y, c):
    """fl32(x y + c), rounded once (the device's ``fma.rn.f32``): the float32 operands' product is exact in
    float64 (24 + 24 bits), their sum with c is rounded to odd in float64 (TwoSum's error says which neighbour),
    and the one rounding to float32 is then correct (53 >= 2 * 24 + 2)."""
    x, y, c = (np.asarray(t, dtype=np.float32).astype(np.float64) for t in (x, y, c))
    with np.errstate(all="ignore"):
        p = x * y
        s = p + c
        bb = s - p
        e = (p - (s - bb)) + (c - bb)
        odd = (np.asarray(s).view(np.int64) & 1) == 1
        fix = (e != 0) & ~odd & np.isfinite(s)
        s = np.where(fix, np.nextafter(s, np.where(e > 0, np.inf, -np.inf)), s)
    return np.asarray(s).astype(np.float32)


def _interleave(u, v):
    """L2 step 3a: the full-size value whose columns 2j and 2j + 1 are u and v (values on the pair grid, broadcast to one
    shape: a row value spreads along the pair grid as along the row)."""
    u, v = np.broadcast_arrays(np.asarray(u), np.asarray(v))
    out = np.empty(u.shape[:-1] + (2 * u.shape[-1],), dtype=np.result_type(u, v))
    out[..., 0::2], out[..., 1::2] = u, v
    return out


def _canonical_tree_sum32(a, axis=0):
    """Canonical balanced binary-tree FP32 sum over ``axis``.

    Pairs adjacent elements ``(2i, 2i+1)`` at each level in strict IEEE float32 (no FMA contraction),
    passing an odd trailing element up unchanged. Matches the register-only binary-counter stack in
    ``families/rows.py`` bit for bit for every length N >= 1 and any power-of-2 grouping.
    """
    x = np.moveaxis(np.asarray(a, dtype=np.float32), axis, 0)
    n = x.shape[0]
    if n == 0:
        return np.zeros(x.shape[1:], dtype=np.float32)
    cur = x
    while cur.shape[0] > 1:
        m = cur.shape[0]
        pairs = m // 2
        nxt = np.add(cur[0:2 * pairs:2], cur[1:2 * pairs:2], dtype=np.float32)
        if m & 1:
            nxt = np.concatenate([nxt, cur[-1:]], axis=0)
        cur = nxt
    return cur[0]


def _row_reduce32(op, a, lanes, stop=None, butterfly="down", b=None, vec=1):
    """One reduction per row of ``a`` (rows x n, float32) in the row template's order: lane l combines
    chunks l, l + lanes, ... (each chunk of ``vec`` elements reduced by balanced pairwise binary tree
    when ``vec > 1``), then a butterfly over the lanes (``butterfly``: "down", offsets lanes/2 .. 1,
    or "up", 1 .. lanes/2). With ``b`` (a sum only, vec == 1), the summed elements are the products
    a b, each lane accumulating them by fma. A mean divides the sum by n in float32. Returns rows x 1."""
    rows, n = a.shape
    stop = n if stop is None else stop
    if vec > 1:
        if op in ("max", "min") and stop % vec != 0:
            # Associative float min/max is order-independent even on ragged lengths (e.g. streamed CUB 30001).
            cur = np.asarray(a[:, :stop], dtype=np.float32)
            while cur.shape[-1] > 1:
                m = cur.shape[-1]
                p = m // 2
                nxt = _min_max(op, cur[:, 0:2 * p:2], cur[:, 1:2 * p:2])
                if m & 1:
                    nxt = np.concatenate([nxt, cur[:, -1:]], axis=-1)
                cur = nxt
            return cur
        assert stop % vec == 0, f"_row_reduce32: stop={stop} not a multiple of vec={vec}"
        chunks = stop // vec
        c_arr = a[:, :stop].reshape(rows, chunks, vec)
        if op in ("max", "min"):
            cur = c_arr
            while cur.shape[-1] > 1:
                m = cur.shape[-1]
                p = m // 2
                nxt = _min_max(op, cur[..., 0:2 * p:2], cur[..., 1:2 * p:2])
                if m & 1:
                    nxt = np.concatenate([nxt, cur[..., -1:]], axis=-1)
                cur = nxt
            chunk_vals = cur[..., 0]
        else:
            chunk_vals = _canonical_tree_sum32(c_arr, axis=-1)
        out = _row_reduce32("sum" if op == "mean" else op, chunk_vals, lanes, stop=chunks, butterfly=butterfly, b=None, vec=1)
        if op == "mean":
            out = np.divide(out, np.float32(stop), dtype=np.float32)
        return out
    f = np.add if op in ("sum", "mean") else (np.fmax if op == "max" else np.fmin)
    acc = np.full((rows, lanes), _INIT[op], np.float32)
    for j in range(0, stop, lanes):
        w = min(lanes, stop - j)
        if op in ("max", "min"):
            acc[:, :w] = _min_max(op, acc[:, :w], a[:, j:j + w])
        elif b is not None:
            acc[:, :w] = fma32(a[:, j:j + w], b[:, j:j + w], acc[:, :w])
        else:
            acc[:, :w] = f(acc[:, :w], a[:, j:j + w], dtype=np.float32)
    offs = []
    off = lanes // 2
    while off:
        offs.append(off)
        off //= 2
    if butterfly == "up":
        offs.reverse()
    for off in offs:
        other = acc[:, np.arange(lanes) ^ off]
        acc = _min_max(op, acc, other) if op in ("max", "min") else np.add(acc, other, dtype=np.float32)
    out = acc[:, :1]
    if op == "mean":
        out = np.divide(out, np.float32(stop), dtype=np.float32)
    return out


def _all_reduce32(op, a, model):
    """A reduction over everything in fuse's two passes: rows of C of the flattened values, then the R
    partials as one row; a mean divides the sum of the partials by the element count."""
    flat = np.ascontiguousarray(a, dtype=np.float32).reshape(-1)
    total = flat.size
    c, r = model.split(total)
    pad = np.full(r * c, _INIT[op], np.float32)
    pad[:total] = flat
    rows = pad.reshape(r, c)
    sop = "sum" if op == "mean" else op
    part = _row_reduce32(sop, rows[:-1], model.lanes) if r > 1 else np.zeros((0, 1), np.float32)
    last = _row_reduce32(sop, rows[-1:], model.lanes, stop=total - (r - 1) * c)
    part = np.concatenate([part, last]).reshape(1, r)
    v = _row_reduce32(sop, part, model.lanes)[0, 0]
    if op == "mean":
        v = np.divide(v, np.float32(total), dtype=np.float32)
    return np.float32(v)


def _exact(node, env, memo, model=None):
    if id(node) in memo:
        return memo[id(node)]
    model = model or DSL
    if node.op == "segsum":                           # W2: ((init + x[p0]) + x[p1]) + ..., one float32 addition after another
        src, off, pos = env[node.args[0].attr[1]]
        cnt = np.diff(off)
        R, C = env["%shape"]
        acc = (np.broadcast_to(_exact(node.args[1], env, memo, model), (R, C)).astype(np.float32).copy() if len(node.args) > 1
               else np.zeros((R, C), np.float32))
        with np.errstate(all="ignore"):
            for l in range(int(cnt.max()) if R else 0):
                sel = np.nonzero(cnt > l)[0]
                acc[sel] = acc[sel] + src[pos[off[sel] + l]].astype(np.float32)
        memo[id(node)] = acc
        return acc
    a = [(_exact(x, env, memo, model)) for x in node.args]
    op = node.op
    if op in ("rle", "ntr", "rbk", "sbk", "ubk", "three_way", "batched_dual_quantize", "radix_sort", "batched_topk", "segmented_radix_sort", "rope", "out_slot"):
        sh = env["%shape"]
        if op == "out_slot":
            v = memo[("%slots", id(node.args[0]))][node.attr]
        elif op == "batched_topk":
            k_dt = _NP_DT[node.args[0].dtype]
            lg, vm = node.attr
            kk = int(a[1])
            v_arg = np.broadcast_to(np.asarray(a[2], _NP_DT[node.args[2].dtype]), sh) if vm == "pairs" else None
            v, slots = _cub_fn(env, "batched_topk_eval")(np.broadcast_to(np.asarray(a[0], k_dt), sh), v_arg, kk, bool(lg), vm == "index", k_dt)
            memo[("%slots", id(node))] = slots
            memo[id(node)] = v
            return v
        elif op == "segmented_radix_sort":
            if env.get("%seg_beg") is None or env.get("%seg_end") is None:
                raise _bad("segmented_radix_sort requires seg_beg and seg_end metadata", "pass seg_beg=..., seg_end=...")
            k_dt = _NP_DT[node.args[0].dtype]
            has_vals = len(node.args) >= 2 and node.args[1].op == "in"
            v_arg = np.broadcast_to(np.asarray(a[1], _NP_DT[node.args[1].dtype]), sh) if has_vals else None
            v, slots = _cub_fn(env, "segmented_radix_sort_eval")(np.broadcast_to(np.asarray(a[0], k_dt), sh), v_arg,
                                                  env.get("%seg_beg"), env.get("%seg_end"), bool(node.attr), k_dt)
            memo[("%slots", id(node))] = slots
        elif op == "radix_sort":
            k_dt = _NP_DT[node.args[0].dtype]
            has_vals = len(node.args) >= 2 and node.args[1].op == "in"
            v_arg = np.broadcast_to(np.asarray(a[1], _NP_DT[node.args[1].dtype]), sh) if has_vals else None
            bit_off = 2 if has_vals else 1
            b0 = int(a[bit_off]) if len(a) > bit_off else 0
            b1 = int(a[bit_off + 1]) if len(a) > bit_off + 1 else 32
            v, slots = _cub_fn(env, "radix_sort_eval")(np.broadcast_to(np.asarray(a[0], k_dt), sh), v_arg, bool(node.attr), b0, b1, k_dt)
            memo[("%slots", id(node))] = slots
        elif op == "batched_dual_quantize":
            v, slots = _cub_fn(env, "batched_dual_quantize_eval")(a[0], env.get("%dual_meta"), env.get("%dual_sf_len"),
                                                   fmt="mxfp8_e5m2" if node.attr == "e5m2" else "mxfp8")
            memo[("%slots", id(node))] = slots
            env["%dual_sf"] = slots["sf"]
            memo[id(node)] = v
            return v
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
            v, slots = _cub_fn(env, "rle_eval")(np.broadcast_to(np.asarray(a[0], k_dt), sh), k_dt)
            memo[("%slots", id(node))] = slots
        elif op == "ntr":
            k_dt = _NP_DT[node.args[0].dtype]
            v, slots = _cub_fn(env, "ntr_eval")(np.broadcast_to(np.asarray(a[0], k_dt), sh), k_dt)
            memo[("%slots", id(node))] = slots
        elif op == "rbk":
            k_dt, v_dt = _NP_DT[node.args[0].dtype], _NP_DT[node.args[1].dtype]
            v, slots = _cub_fn(env, "rbk_eval")(np.broadcast_to(np.asarray(a[0], k_dt), sh),
                                 np.broadcast_to(np.asarray(a[1], v_dt), sh), node.attr, k_dt, v_dt)
            memo[("%slots", id(node))] = slots
        elif op == "sbk":
            sop, inc = node.attr
            k_dt, v_dt = _NP_DT[node.args[0].dtype], _NP_DT[node.args[1].dtype]
            if len(a) > 2:
                iv = v_dt(a[2])
            elif v_dt == np.float32:
                iv = np.float32(-0.0 if sop == "add" else np.nan)
            else:
                iv = v_dt(0 if sop == "add" else (2 ** 31 - 1 if (sop == "min" and node.dtype == dt.i32) else
                          2 ** 32 - 1 if (sop == "min" and node.dtype == dt.u32) else
                          -2 ** 31 if (sop == "max" and node.dtype == dt.i32) else 0))
            v = _cub_fn(env, "sbk_eval")(np.broadcast_to(np.asarray(a[0], k_dt), sh),
                          np.broadcast_to(np.asarray(a[1], v_dt), sh), sop, inc, iv, k_dt, v_dt)
        elif op == "ubk":
            k_dt, v_dt = _NP_DT[node.args[0].dtype], _NP_DT[node.args[1].dtype]
            v, slots = _cub_fn(env, "ubk_eval")(np.broadcast_to(np.asarray(a[0], k_dt), sh),
                                 np.broadcast_to(np.asarray(a[1], v_dt), sh), k_dt, v_dt)
            memo[("%slots", id(node))] = slots
        else:  # three_way
            pred1, pred2 = node.attr
            np_dt = _NP_DT[node.args[0].dtype]
            v, slots = _cub_fn(env, "three_way_eval")(np.broadcast_to(np.asarray(a[0], np_dt), sh), pred1, pred2, a[1], a[2], np_dt)
            memo[("%slots", id(node))] = slots
        v = np.asarray(v, dtype=np.uint8 if node.dtype in (dt.e4m3, dt.e5m2) else _NP_DT[node.dtype])
        memo[id(node)] = v
        return v
    if op == "histogram":
        x_dt = _NP_DT[node.args[0].dtype]
        v = _cub_fn(env, "histogram_even_eval")(np.asarray(a[0], x_dt), a[1], a[2], env["%bins"], x_dt)
        memo[id(node)] = v
        return v
    if node.dtype in (dt.i32, dt.u32, dt.u16, dt.u8, dt.i64):                       # CUB 2c/4/6a & W2: exact integer arithmetic / compaction / doc_bounds / histogram
        np_dt = _NP_DT[node.dtype]
        with np.errstate(all="ignore"):
            if op in ("in", "row", "col"):
                v = env[node.attr[1]]
            elif op == "param":
                v = np_dt(env["%param"][node.attr])
            elif op == "lit":
                v = np_dt(node.attr)
            elif op in ("add", "sub", "mul"):
                f = {"add": np.add, "sub": np.subtract, "mul": np.multiply}[op]
                v = f(np.asarray(a[0], np_dt), np.asarray(a[1], np_dt), dtype=np_dt)
            elif op in ("min", "max"):
                v = (np.minimum if op == "min" else np.maximum)(np.asarray(a[0], np_dt), np.asarray(a[1], np_dt))
            elif op in ("rsum", "rmin", "rmax"):
                x = np.broadcast_to(np.asarray(a[0], np_dt), env["%shape"])
                if op == "rsum":
                    v = np.add.reduce(x, axis=-1, keepdims=True, dtype=np_dt)
                else:
                    v = x.min(axis=-1, keepdims=True) if op == "rmin" else x.max(axis=-1, keepdims=True)
            elif op == "scan":
                sop, inc = node.attr
                x = np.broadcast_to(np.asarray(a[0], np_dt), env["%shape"])
                ident = np_dt(0 if sop == "add" else (2 ** 31 - 1 if (sop == "min" and node.dtype == dt.i32) else
                              2 ** 32 - 1 if (sop == "min" and node.dtype == dt.u32) else
                              -2 ** 31 if (sop == "max" and node.dtype == dt.i32) else 0))
                iv = np_dt(a[1]) if len(a) > 1 else ident
                v = _cub_fn(env, "scan_int")(x, sop, iv, inc, np_dt)
            elif op == "select":
                mode, pred = node.attr
                x = np.broadcast_to(np.asarray(a[0], np_dt), env["%shape"])
                v, cnt = _cub_fn(env, "select_eval")(x, mode, pred, a[1] if len(a) > 1 else None, np_dt)
                memo[("%sel_cnt", id(node))] = cnt
            elif op == "select_count":
                v = memo[("%sel_cnt", id(node.args[0]))]
            elif op == "doc_bounds":
                v = _cub_fn(env, "doc_bounds_eval")(np.broadcast_to(np.asarray(a[0], np.int64), env["%shape"]), a[1], a[2])
            elif op == "eos_segments":
                v = np.cumsum(np.broadcast_to(np.asarray(a[0], np.int64), env["%shape"]) == np.int64(a[1]), axis=-1, dtype=np.int32)
            elif op == "colidx":
                v = np.broadcast_to(np.arange(env["%shape"][1], dtype=np_dt)[None, :], env["%shape"])
            elif op == "rowmod":
                v = (np.arange(env["%shape"][0], dtype=np_dt) % np_dt(env["%shape"][1]))[:, None]
            elif op == "health_scan":
                hd = env.get("%health")
                if hd is None:
                    raise _bad("health_scan requires health= metadata", "pass health={'region_meta': ..., 'span_table': ..., 'bufs': ...}")
                bm = np.asarray(a[0], np.int32)
                rm = hd["region_meta"]
                st_tbl = hd["span_table"]
                bufs = hd["bufs"]
                out_h = np.zeros((bm.shape[0], 4), dtype=np.int32)
                SENT = np.int32(2**31 - 1)
                for bx in range(bm.shape[0]):
                    reg, bir = int(bm[bx, 0]), int(bm[bx, 1])
                    sb, se, _, cneg = int(rm[4 * reg]), int(rm[4 * reg + 1]), int(rm[4 * reg + 2]), int(rm[4 * reg + 3])
                    arr = bufs[reg]
                    bad_cnt, neg_cnt, fb, fn = 0, 0, int(SENT), int(SENT)
                    lo_log, hi_log = bir * 8192, (bir + 1) * 8192
                    for sp in range(sb, se):
                        slo, shi, sstart = int(st_tbl[3 * sp]), int(st_tbl[3 * sp + 1]), int(st_tbl[3 * sp + 2])
                        ov_lo = max(lo_log, sstart)
                        ov_hi = min(hi_log, sstart + (shi - slo))
                        if ov_lo < ov_hi:
                            p_lo = ov_lo - sstart + slo
                            p_hi = ov_hi - sstart + slo
                            sl = arr[p_lo:p_hi].astype(np.float32)
                            nf = np.flatnonzero(~np.isfinite(sl))
                            if nf.size:
                                bad_cnt += int(nf.size)
                                fb = min(fb, int(nf[0]) + p_lo)
                            if cneg:
                                ng = np.flatnonzero(sl < 0.0)
                                if ng.size:
                                    neg_cnt += int(ng.size)
                                    fn = min(fn, int(ng[0]) + p_lo)
                    out_h[bx] = [bad_cnt, neg_cnt, fb, fn]
                v = out_h
            elif op == "health_merge":
                hd = env.get("%health")
                if hd is None:
                    raise _bad("health_merge requires health= metadata", "pass health={'partials': ...}")
                br = np.asarray(a[0], np.int32)
                parts = hd["partials"]
                SENT = np.int32(2**31 - 1)
                out_m = np.zeros((br.shape[0], 4), dtype=np.int32)
                for r in range(br.shape[0]):
                    lo, hi = int(br[r, 0]), int(br[r, 1])
                    if lo < hi:
                        sl = parts[lo:hi]
                        out_m[r, 0] = int(sl[:, 0].sum(dtype=np.int64))
                        out_m[r, 1] = int(sl[:, 1].sum(dtype=np.int64))
                        out_m[r, 2] = int(sl[:, 2].min())
                        out_m[r, 3] = int(sl[:, 3].min())
                    else:
                        out_m[r] = [0, 0, int(SENT), int(SENT)]
                v = out_m
            elif op == "rat":
                x = env["%raw"][node.args[0].attr[1]]
                ix = np.full(x.shape[0], node.attr) if len(node.args) == 1 else np.asarray(env["%raw"][node.args[1].attr[1]]).astype(np.int64)
                v = x[np.arange(x.shape[0]), ix].astype(np_dt).reshape(-1, 1)
            else:
                raise _bad(f"no integer interpretation of {op}", "add, sub, mul, min, max, rsum, rmin, rmax, scan, select, doc_bounds")
        v = np.asarray(v, dtype=np_dt)
        memo[id(node)] = v
        return v
    with np.errstate(all="ignore"):
        if op in ("in", "row", "col"):
            v = env[node.attr[1]]
        elif op == "colidx":
            v = np.broadcast_to(np.arange(env["%shape"][1], dtype=np.float32)[None, :], env["%shape"])
        elif op == "rowmod":
            v = (np.arange(env["%shape"][0], dtype=np.int32) % np.int32(env["%shape"][1])).astype(np.float32)[:, None]
        elif op == "batched_transpose":
            x = np.asarray(a[0], np.float32)
            rr, cc = int(a[1]), int(a[2])
            B = x.shape[0]
            xt = np.ascontiguousarray(x.reshape(B, rr, cc).transpose(0, 2, 1)).reshape(B, rr * cc)
            if len(a) > 3:
                xt = np.divide(xt, np.asarray(a[3], np.float32).reshape(B, 1), dtype=np.float32)
            v = xt
        elif op == "rowsel":                       # W3: the even rows take the first, the odd rows the second
            rr = np.arange(env["%shape"][0]).reshape(-1, 1) % 2 == 0
            v = np.where(rr, np.asarray(a[0], np.float32), np.asarray(a[1], np.float32))
        elif op == "rat":                          # W2: the input at the column the row's index names
            x = env["%raw"][node.args[0].attr[1]]
            ix = np.full(x.shape[0], node.attr) if len(node.args) == 1 else np.asarray(env["%raw"][node.args[1].attr[1]]).astype(np.int64)
            v = x[np.arange(x.shape[0]), ix].astype(np.float32).reshape(-1, 1)
        elif op == "lit":
            v = np.float32(node.attr)
        elif op == "param":
            v = np.float32(env["%param"][node.attr])
        elif op == "ncols":
            v = np.float32(env["%ncols"])
        elif op in ("numel", "aux"):
            v = np.float32(env["%numel"])
        elif op in ("blocks", "col_blocks"):
            v = a[0]
        elif op == "brstd":
            n, eps = node.attr
            x = np.asarray(a[0], np.float64)
            rows, cols = x.shape
            v = (1.0 / np.sqrt(x.reshape(rows, cols // n, n).sum(-1) * (1.0 / n) + eps)).astype(np.float32)
        elif op == "spread":
            v = np.repeat(a[0], node.attr[0], axis=-1)
        elif op == "cast":
            v = a[0].astype(np.float32)
        elif op == "round":
            v = round_bf16(a[0]) if node.dtype == dt.bf16 else a[0].astype(np.float16).astype(np.float32)
        elif (k := _expr.fused_operand(node, model.epi)) is not None:      # one fma (the plan's epilogue.<i>.contract)
            prod = node.args[k]
            v = fma32(memo[id(prod.args[0])], memo[id(prod.args[1])], a[1 - k])
        elif op in ("add", "sub", "mul", "div"):
            f = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide}[op]
            v = f(a[0], a[1], dtype=np.float32)
        elif op == "abs":
            v = np.abs(a[0])
        elif op == "neg":
            v = -a[0]
        elif op == "mul_rn":
            v = np.multiply(a[0], a[1], dtype=np.float32)
        elif op == "exp2_poly":
            import struct as _st
            xf = a[0].astype(np.float32)
            kf = np.floor(xf).astype(np.float32)
            ff = np.subtract(xf, kf, dtype=np.float32)
            hs = node.attr if isinstance(node.attr, (tuple, list)) and len(node.attr) == 4 else ("0x3f800000", "0x3f320755", "0x3e67bd33", "0x3da04af5")
            c0, c1, c2, c3 = (np.float32(_st.unpack("<f", _st.pack("<I", int(h, 16)))[0]) for h in hs)
            p = fma32(c3, ff, c2)
            p = fma32(p, ff, c1)
            p = fma32(p, ff, c0)
            with np.errstate(all="ignore"):
                scale = np.where(kf < np.float32(-126.0), np.float32(0.0), np.exp2(kf.astype(np.float64)).astype(np.float32))
            v = np.multiply(p, scale, dtype=np.float32)
        elif op == "rcp_approx":
            xf = np.asarray(a[0], dtype=np.float32)
            with np.errstate(all="ignore"):
                xf_ftz = np.where(np.isfinite(xf) & (np.abs(xf) < np.float32(TINY32)), np.copysign(np.float32(0.0), xf), xf)
                rv = np.divide(np.float32(1.0), xf_ftz, dtype=np.float32)
                v = np.where(np.isfinite(rv) & (np.abs(rv) < np.float32(TINY32)), np.copysign(np.float32(0.0), rv), rv)
        elif op == "ex2_approx_ftz":
            xf = np.asarray(a[0], dtype=np.float32)
            with np.errstate(all="ignore"):
                xf_ftz = np.where(np.isfinite(xf) & (np.abs(xf) < np.float32(TINY32)), np.copysign(np.float32(0.0), xf), xf)
                rv = np.exp2(xf_ftz.astype(np.float64)).astype(np.float32)
                v = np.where(np.isfinite(rv) & (np.abs(rv) < np.float32(TINY32)), np.copysign(np.float32(0.0), rv), rv)
        elif op in ("erf", "exp", "log", "log1p", "expm1", "sqrt", "tanh", "tanh_approx", "rsqrt", "sin_approx", "cos_approx", "exp2", "log2", "lg2_approx"):
            x = a[0].astype(np.float64)
            f = {"erf": erf64, "exp": np.exp, "log": np.log, "log1p": np.log1p, "expm1": np.expm1,
                 "sqrt": np.sqrt, "tanh": np.tanh, "tanh_approx": np.tanh,
                 "rsqrt": lambda t: 1 / np.sqrt(t), "sin_approx": np.sin, "cos_approx": np.cos,
                 "exp2": np.exp2, "log2": np.log2, "lg2_approx": np.log2}[op]
            v = f(x).astype(np.float32)
        elif op == "fma":
            v = fma32(a[0], a[1], a[2])
        elif op in ("even", "odd"):
            v = np.asarray(a[0])[..., 0 if op == "even" else 1::2]
        elif op in ("half_lo", "half_hi"):
            arr = np.asarray(a[0])
            half = arr.shape[-1] // 2
            v = arr[..., :half] if op == "half_lo" else arr[..., half:]
        elif op in ("interleave", "pack_pairs"):
            v = _interleave(a[0], a[1])
        elif op in ("min", "max"):
            v = _min_max(op, np.float32(a[0]), np.float32(a[1]))
        elif op == "causal_mask":
            scores = np.asarray(a[0], dtype=np.float32)
            t_len, _hq, tkv_len = scores.shape
            q_off = int(round(float(np.asarray(a[1]).ravel()[0])))
            win = int(round(float(np.asarray(a[2]).ravel()[0]))) if len(a) >= 3 else 0
            qp = np.arange(t_len, dtype=np.int64)[:, None] + q_off
            kp = np.arange(tkv_len, dtype=np.int64)[None, :]
            valid = kp <= qp
            if win > 0:
                valid = valid & (kp >= (qp - win + 1))
            memo[id(node)] = np.broadcast_to(valid[:, None, :], scores.shape)
            return memo[id(node)]
        elif op in _CMP:
            memo[id(node)] = _CMP[op](a[0], a[1])
            return memo[id(node)]
        elif op == "where":
            v = np.where(a[0], a[1], a[2])
        elif op == "bcast":
            v = np.broadcast_to(a[0], env["%shape"] if node.attr == "full" else (env["%shape"][0], 1))
        elif op in _expr.ROWRED:
            x, y = a[0], None
            arg = node.args[0]
            sh_r = (env["%shape"][0], env["%shape"][1] // 2) if arg.kind == "pair" else env["%shape"]
            if model.vec == 1 and model.contract == "fma" and op in ("rsum", "rmean") and arg.op == "mul":
                x, y = memo[id(arg.args[0])], memo[id(arg.args[1])]
                y = np.broadcast_to(y, sh_r).astype(np.float32)
            v = _row_reduce32(op[1:], np.broadcast_to(x, sh_r).astype(np.float32), model.lanes,
                              butterfly=model.butterfly, b=y, vec=model.vec)
        elif op in _expr.ALLRED:
            v = _all_reduce32(op[4:], np.broadcast_to(a[0], env["%shape"]), model)
        elif op == "scan":
            sop, inc = node.attr
            x = np.broadcast_to(np.asarray(a[0], np.float32), env["%shape"])
            iv = np.float32(a[1]) if len(a) > 1 else np.float32(-0.0 if sop == "add" else np.nan)
            v = _cub_fn(env, "scan_f32_exact")(x, sop, iv, inc)
        elif op == "select":
            mode, pred = node.attr
            x = np.broadcast_to(np.asarray(a[0], np.float32), env["%shape"])
            v, cnt = _cub_fn(env, "select_eval")(x, mode, pred, a[1] if len(a) > 1 else None, np.float32)
            memo[("%sel_cnt", id(node))] = cnt
        else:
            raise _bad(f"no interpretation of {op}", f"one of the tree's operations: {', '.join(_expr.OPS)}")
    v = np.asarray(v, dtype=np.float32)
    memo[id(node)] = v
    return v


def evaluate(root, inputs, mode="bound", *, shape, params=(), model=None):
    """A tree (``fuse``'s) on arrays: ``inputs`` maps a leaf's name (``in0``, ``row0``, ...) to its
    values -- a full-size input of ``shape`` (rows x columns after flattening the leading dims), a row
    operand of rows x 1 -- ``params`` the run-time scalars.  Exact mode: float32 values (a comparison:
    booleans); bound mode: (float64 value, bound) before the store's rounding."""
    s = tuple(shape)
    cols = s[-1] if s else 1
    rows = math.prod(s) // cols if cols else 0
    env = {"%shape": (rows, cols), "%ncols": cols, "%numel": rows * cols, "%param": [float(p) for p in params]}
    for k, x in inputs.items():
        x = np.asarray(x)
        x = x.reshape(rows, cols) if x.size == rows * cols and not k.startswith("row") else x.reshape(rows, 1)
        env[k] = x.astype(np.float32) if mode == "exact" else (x.astype(np.float64), np.zeros(x.shape))
    if mode == "exact":
        return _exact(root, env, {}, model)
    return _bound(root, env, {}, model)


def fmt_of(bs):
    """The interpreter's Format of a BlockScaled type or block TensorDecl (MX8, MXFP4, NVFP4, NVFP4_RNE)."""
    if hasattr(bs, "bs_elem"):
        label = getattr(bs, "bs_name", repr(bs))
        if bs.bs_elem is None or bs.bs_scale is None:
            raise _bad(f"no format for {label}: missing element or scale dtype", "MX8, MXFP4, NVFP4 or NVFP4_RNE (docs/FORMATS.md)")
        elem_nm = bs.bs_elem.name
        scale_nm = bs.bs_scale.name
        blk = bs.bs_block
        raw_rule = getattr(bs, "bs_rule", "")
        rule = raw_rule if raw_rule else ("nv" if scale_nm == "float8_e4m3fn" else "mx")
    else:
        label = getattr(bs, "name", repr(bs))
        if getattr(bs, "is_2d_block", False):
            raise _bad(
                f"no format for {label}: 2-D block_shape {getattr(bs, 'block_shape', None)} is not supported by the interpreter",
                "MX8, MXFP4, NVFP4 or NVFP4_RNE (docs/FORMATS.md)",
            )
        if getattr(bs, "tensor_scale", None) is not None:
            raise _bad(
                f"no format for {label}: tensor_scale {bs.tensor_scale} is not supported by the interpreter",
                "MX8, MXFP4, NVFP4 or NVFP4_RNE (docs/FORMATS.md)",
            )
        elem_nm = bs.elem.name
        scale_nm = bs.scale.name
        blk = bs.block
        rule = getattr(bs, "rule", "")
    key = (elem_nm, scale_nm, blk, rule)
    names = {
        ("float8_e4m3fn", "float8_e8m0fnu", 32, "mx"): "mxfp8",
        ("float8_e5m2", "float8_e8m0fnu", 32, "mx"): "mxfp8_e5m2",
        ("float4_e2m1fn", "float8_e8m0fnu", 32, "mx"): "mxfp4",
        ("float4_e2m1fn", "float8_e4m3fn", 16, "nv"): "nvfp4",
        ("float4_e2m1fn", "float8_e4m3fn", 16, "nv_rne"): "nvfp4_rne",
    }
    if key not in names:
        raise _bad(f"no format for {label} {key}", "MX8, MXFP4, NVFP4 or NVFP4_RNE (docs/FORMATS.md)")
    return FORMATS[names[key]]


def _operand64_decl(td, x):
    """A declared operand (TensorDecl) as float64: block-scaled data is {'codes', 'scales'}."""
    if td.kind == "block":
        if not (isinstance(x, dict) and "codes" in x and "scales" in x):
            raise _bad(f"block-scaled operand {td.name!r} must be a {{'codes', 'scales'}} dict", "pass {'codes': ..., 'scales': ...}")
        return fmt_of(td).dequantise(x["codes"], x["scales"], td.dims.index(td.along))
    return np.asarray(x, dtype=np.float64)


def _operand64(t, x):
    """An operand as float64: accepts either TensorDecl or lang.Tensor."""
    if hasattr(t, "kind") and not hasattr(t, "spec"):
        return _operand64_decl(t, x)
    if t.spec.kind == "block":
        return fmt_of(t.spec.bs).dequantise(x["codes"], x["scales"], t.spec.dims.index(t.spec.along))
    return np.asarray(x, dtype=np.float64)


def block_columns(n, order):
    """L2: which columns of an ``n``-column block each thread of a row folds, in its fold order: [warp along N][lane of the
    row (l % 4)] -> column indices. ``order`` is the plan's ``sink.<o>.order``: ("warp_runs", W, run) -- the block's
    columns in runs of ``run`` consecutive columns dealt to the W warps along N in turn (warp w: runs w, w + W, ...); in
    each n8 MMA atom of a run, lane l holds columns 2 (l % 4) and 2 (l % 4) + 1 (the m16n8 accumulator fragment)."""
    kind, W, run_ = order
    if kind != "warp_runs" or n % (W * run_) or run_ % 8:
        raise _bad(f"block order {order!r} for blocks of {n}", "('warp_runs', W, run): n a multiple of W * run, run of 8s")
    cols = [[[] for _ in range(4)] for _ in range(W)]
    for r0 in range(0, n, run_):
        w = (r0 // run_) % W
        for a0 in range(r0, r0 + run_, 8):
            for q in range(4):
                cols[w][q] += [a0 + 2 * q, a0 + 2 * q + 1]
    return cols


def _fmax32(x, y):
    """PTX max.f32 on finite values and -inf: the larger; -0.0 < +0.0 (so the result of max(-0, +0) is +0)."""
    pick_y = (y > x) | ((y == x) & (np.signbit(x) & ~np.signbit(y)))
    return np.where(pick_y, y, x).astype(np.float32)


def block_reduce(x, op, n, order):
    """L2, exact: per row and block of ``n`` columns of FP32 ``x`` [rows, cols] (cols a multiple of n), the block's sum or
    maximum in the generated kernel's order (``block_columns``): each thread folds its columns in order from +0.0 (max:
    from -inf), the four lanes of a row combine by butterfly (offsets 2, then 1: (t0 + t2) + (t1 + t3)), then the warps
    along N in warp order (((w0 + w1) + w2) ...). Returns float32 [rows, cols / n]."""
    x = np.asarray(x, dtype=np.float32)
    rows, cols = x.shape
    if cols % n:
        raise _bad(f"{cols} columns in blocks of {n}", "a multiple of the block")
    xb = x.reshape(rows, cols // n, n)
    start = np.float32(0.0) if op == "sum" else np.float32(-np.inf)
    comb = (lambda u, v: (u + v).astype(np.float32)) if op == "sum" else _fmax32
    warps = []
    for lanes in block_columns(n, order):
        t = []
        for cs in lanes:
            acc_ = np.full((rows, cols // n), start, dtype=np.float32)
            for c in cs:
                acc_ = comb(acc_, xb[:, :, c])
            t.append(acc_)
        warps.append(comb(comb(t[0], t[2]), comb(t[1], t[3])))
    out = warps[0]
    for w in warps[1:]:
        out = comb(out, w)
    return out


def block_order(plan, p):
    """The plan's order of each block reduction of program ``p``: output name -> ("warp_runs", W, run)."""
    from .._core.graph.nodes import ReduceOp
    from .._core.graph.program import ProgramGraph

    g = p if isinstance(p, ProgramGraph) else p.graph
    return {op.out: tuple(plan[f"sink.{op.out}.order"]) for op in g.ops if isinstance(op, ReduceOp) and op.kind == "block"}


def pick(val, index, mode="exact"):
    """L2: per row, ``val`` at the column ``index`` names;
    {"value", "written"} (bound mode: and "allow"), where a row is written when its index is in [0, N) and the value there
    is not -inf.  The value of a row not written is 0 here; the device leaves the output's bytes as they were."""
    idx = np.asarray(index).astype(np.int64)
    idx32 = (idx + 2 ** 31) % 2 ** 32 - 2 ** 31
    if mode == "bound":
        v, allow = val
        v = np.asarray(v, np.float64)
        allow = np.broadcast_to(np.asarray(allow, np.float64), v.shape)
    else:
        v = np.asarray(val, np.float32)
    rows, cols = v.shape
    ok = (idx32 >= 0) & (idx32 < cols)
    j = np.where(ok, idx32, 0)
    pv = v[np.arange(rows), j]
    written = ok & (pv != -np.inf)
    res = {"value": np.where(written, pv, 0).astype(v.dtype), "written": written}
    if mode == "bound":
        res["allow"] = np.where(written, allow[np.arange(rows), j], 0.0)
    return res


def plan_order(plan):
    """The model of a plan's reduction order (04-families.md section 4): accepts either a full ``Plan``
    or a ``NumericPlan`` and reads ONLY ``bits``-class fields (never ``family`` or any schedule field).

    - Row / reduction plans carry ``reduce.contract`` / ``reduce.butterfly`` / ``reduce.vec`` (and
      optional ``row.contract``).
    - GEMM plans carry ``epilogue.<i>.contract`` (one rule across epilogues that have the field,
      otherwise unfixed).
    - All other plans (map, registered families, etc.) use the default ``DSL`` model.
    """
    c = plan.get("reduce.contract")
    if c is not None:
        m = DSL.with_order(plan["reduce.butterfly"], plan["reduce.vec"], c if c in ("fma", "separate") else None)
        rc = plan.get("row.contract")
        if rc and not str(rc).endswith("+sub"):
            m = m.with_epilogue(str(rc))
        return m
    items = plan.fields if hasattr(plan, "fields") else plan.items()
    rules = {
        (f.value if hasattr(f, "value") else f)
        for n, f in items
        if re.fullmatch(r"epilogue\.\d+\.contract", n)
    }
    return DSL.with_epilogue(rules.pop()) if len(rules) == 1 else DSL


def iter_chunks(p, given, mode="exact", acc=None, rows=None, elements=2 ** 23, model=None, blocks=None):
    """Evaluate one chunk of rows of the GEMM's M at a time via ``eval_graph``, yielding (r0, r1, outputs)."""
    from .._core.graph.program import ProgramGraph
    from .graph_interp import eval_graph

    g = p if isinstance(p, ProgramGraph) else p.graph
    if g.batch:
        raise _bad("batched product programs must be interpreted image by image", "pass a single 2-D batch slice")
    dnames = dict(g.dim_names)
    m_name, n_name = dnames["M"], dnames["N"]
    in_decls = [td for td in g.decls if td.role == "input"]
    acc_operands: set[str] = set()
    if acc is not None:
        from .._core.graph.nodes import ProductOp
        for op in g.ops:
            if isinstance(op, ProductOp):
                acc_operands.update((op.a, op.b))
    for td in in_decls:
        if td.name not in given and td.name not in acc_operands:
            raise _bad(f"input {td.name!r} is not given", f"pass {td.name}")

    def extent(dim_name, from_acc):
        if acc is not None:
            return np.asarray(acc).shape[from_acc]
        td = next(td for td in in_decls if dim_name in td.dims)
        x = given[td.name]
        return (x["codes"] if isinstance(x, dict) else np.asarray(x)).shape[td.dims.index(dim_name)]

    def cut(td, x, r0, r1):
        if m_name not in td.dims:
            return x
        ax = td.dims.index(m_name)
        if not isinstance(x, dict):
            return np.take(np.asarray(x), np.arange(r0, r1), axis=ax)
        codes = np.take(x["codes"], np.arange(r0, r1), axis=ax)
        if td.along == m_name:
            return {"codes": codes, "scales": x["scales"][:, r0 // 32:-(-r1 // 32)]}
        return {"codes": codes, "scales": x["scales"][r0:r1]}

    m_ext = extent(m_name, 0)
    col_block_align = 32
    for td in g.decls:
        if td.role == "output" and td.kind == "col_blocks":
            col_block_align = math.lcm(col_block_align, td.per)
    if rows is None:
        rows = max(col_block_align, (elements // max(1, extent(n_name, 1))) // col_block_align * col_block_align)
    if rows % col_block_align:
        raise _bad(f"chunk of {rows} rows", f"a multiple of {col_block_align}")
    for r0 in range(0, m_ext, rows):
        r1 = min(m_ext, r0 + rows)
        g_in = {td.name: cut(td, given[td.name], r0, r1) for td in in_decls if td.name in given}
        yield r0, r1, eval_graph(g, g_in, mode=mode, acc=None if acc is None else np.asarray(acc)[r0:r1], model=model, blocks=blocks)


def run_chunked(p, given, mode="exact", acc=None, rows=None, elements=2 ** 23, model=None, blocks=None):
    """Evaluate over ``iter_chunks``: the same results as ``eval_graph``, joined along M."""
    from .._core.graph.program import ProgramGraph

    g = p if isinstance(p, ProgramGraph) else p.graph
    m_name = dict(g.dim_names)["M"]
    parts = [x for _, _, x in iter_chunks(g, given, mode, acc, rows, elements, model, blocks)]
    out = {}
    for td in g.decls:
        if td.role != "output":
            continue
        ps = [x[td.name] for x in parts]
        if td.kind == "scalar":
            out[td.name] = (
                {"value": max(x["value"] for x in ps), "allow": max(x["allow"] for x in ps)}
                if mode == "bound"
                else np.float32(max(ps))
            )
            continue
        ax = td.dims.index(m_name)
        if isinstance(ps[0], dict) and "written" in ps[0]:
            out[td.name] = {k: np.concatenate([x[k] for x in ps]) for k in ps[0]}
        elif mode == "bound":
            out[td.name] = {k: np.concatenate([x[k] for x in ps], axis=ax) for k in ("value", "allow")}
        elif td.kind == "block":
            sax = 1 if td.along == m_name else 0
            out[td.name] = {
                "codes": np.concatenate([x["codes"] for x in ps], axis=ax),
                "scales": np.concatenate([x["scales"] for x in ps], axis=sax),
            }
        else:
            out[td.name] = np.concatenate(ps, axis=ax)
    return out


# ------------------------------------------------------------------------------ the sibling kernel
def sibling(p):
    """The FP32 accumulator of ``p``, stored exactly as three BF16 parts acc = hi + mid + lo (each
    difference is exact in float32 by Sterbenz's lemma; 8 + 8 + 8 significant bits cover 24).  Same
    operand types as ``p`` (the accumulation order depends only on them and the K loop), no epilogue
    inputs.  ``reconstruct`` adds the parts back."""
    from .._core.base import Where
    from .._core.lang import BF16, F16, BlockScaled, Dim, Program, Tensor, Value, f32, round_to
    from .._core.graph.nodes import ProductOp
    from .._core.graph.product import build_product_graph
    from .._core.graph.program import ProgramGraph

    g = p if isinstance(p, ProgramGraph) else p.graph
    pop = next(op for op in g.ops if isinstance(op, ProductOp))
    decls = {td.name: td for td in g.decls}
    dnames = dict(g.dim_names)
    dtyp = dict(g.dims)
    for dn, typ in g.dim_decls:
        if typ is not None and (dn not in dtyp or dtyp[dn] is None):
            dtyp[dn] = typ

    w = Where.here()
    role_keys = [k for k in ("L", "M", "N", "K") if k in dnames]
    dim_list = [Dim(dnames[k], dtyp.get(k, dtyp.get(dnames[k])), w) for k in role_keys]
    dmap = {d.name: d for d in dim_list}
    M, N, K = dmap[dnames["M"]], dmap[dnames["N"]], dmap[dnames["K"]]
    shape = (dmap[dnames["L"]], M, N) if "L" in dnames else (M, N)

    def _spec_of(td):
        if td.kind == "block":
            bs = BlockScaled(
                elem=td.bs_elem,
                scale=td.bs_scale,
                block=td.bs_block,
                rule=td.bs_rule,
                rounding=td.bs_rounding,
                layout=td.bs_layout,
                blocked=dmap[td.along] if td.along in dmap else None,
                name=td.bs_name,
            )
            base = bs
        else:
            base = {dt.bf16: BF16, dt.f16: F16}.get(td.dtype)
            if base is None:
                raise _bad(f"sibling does not support operand dtype {td.dtype}", "BF16, F16, or block-scaled operands")
        x = base[tuple(dmap[dn] for dn in td.dims)]
        if td.contiguous and td.contiguous != td.dims[-1]:
            x = x.major(dmap[td.contiguous])
        if td.kind == "block" and td.along and td.along in dmap:
            x = x.along_dim(dmap[td.along]) if hasattr(x, "along_dim") else x
        return x

    ta = Tensor(pop.a, _spec_of(decls[pop.a]), "input", w)
    tb = Tensor(pop.b, _spec_of(decls[pop.b]), "input", w)
    t_hi = Tensor("acc_hi", BF16[shape], "output", w)
    t_mid = Tensor("acc_mid", BF16[shape], "output", w)
    t_lo = Tensor("acc_lo", BF16[shape], "output", w)

    def split(acc):
        h = round_to(acc, dt.bf16)
        r = acc - f32(h)
        m = round_to(r, dt.bf16)
        return {"hi": h, "mid": m, "lo": round_to(r - f32(m), dt.bf16)}

    roots, _ = _expr.trace(split, [("acc", dt.f32)], gemm_kinds=["in"])
    vv = {k: Value(k, node, (), w) for k, node in roots.items()}
    sib_g = build_product_graph(
        name=f"sib_{g.name}",
        target="sm_120a",  # sibling extracts FP32 accumulator on desk card
        where=w,
        dim_list=dim_list,
        tensors=[ta, tb, t_hi, t_mid, t_lo],
        a_tensor=ta,
        b_tensor=tb,
        matmul_where=w,
        chain=None,
        epi_inputs=(),
        values_dict=vv,
        stores=[(vv["hi"], t_hi, w), (vv["mid"], t_mid, w), (vv["lo"], t_lo, w)],
        taps=[],
        blockreds=[],
        picks=[],
        inplace_pairs=[],
        pins_list=[],
    )
    return Program(sib_g)


def reconstruct(hi, mid, lo):
    return (bf16_value(hi).astype(np.float64) + bf16_value(mid) + bf16_value(lo)).astype(np.float32)


def mx_bound_ok(codes, scales, axis, ref):
    """GPU MX codes and scales against a bound-mode reference: |dequantised - value| <= allow + half an
    E4M3 step at the block's own scale.  Returns (elements over the bound, max ratio)."""
    deq = mx_dequantise(codes, scales, axis)
    c = np.moveaxis(np.asarray(codes), axis, -1)
    rows, k = c.shape
    sc = np.repeat(e8m0_value(scales), 32, axis=-1).reshape(rows, k)
    mag = np.abs(np.moveaxis(deq, axis, -1)) / sc
    step = np.where(mag < 2.0 ** -6, 2.0 ** -9, np.ldexp(1.0, np.frexp(np.maximum(mag, 2.0 ** -6))[1] - 4)) * sc
    step = np.moveaxis(step, -1, axis)
    tol = ref["allow"] + step / 2
    ratio = np.abs(deq - ref["value"]) / np.maximum(tol, 1e-300)
    return int((ratio > 1).sum()), float(ratio.max())


def apply_rewrites(prog, plan):
    """Return a ``Program`` backed by ``plan._rewritten_graph`` when pre-selection rewrites ran."""
    from .._core.lang import Program
    rw_graph = getattr(plan, "_rewritten_graph", None)
    if rw_graph is None:
        return prog
    return Program(rw_graph)


# ------------------------------------------------------------------------------ what exact mode reproduces
INEXACT_OPS = ("erf", "exp", "log", "log1p", "expm1", "sqrt", "rsqrt", "tanh", "sin_approx", "cos_approx", "exp2", "log2", "rcp_approx")


def exact_reproducible(p, order=None):
    """Whether exact mode reproduces every output of ``p`` (a Program, ProgramGraph, or list of tree roots) bit for bit."""
    from .._core.graph.nodes import MapOp, ReduceOp, StoreOp
    from .._core.graph.program import ProgramGraph

    g = p if isinstance(p, ProgramGraph) else (p.graph if hasattr(p, "graph") and isinstance(p.graph, ProgramGraph) else None)
    if g is not None:
        if g.family == "grouped_gemm":
            return False, "a grouped MMA product (tensor-core K-tile reduction order is checked in bound mode)"
        roots = []
        for op in g.ops:
            if isinstance(op, MapOp):
                roots.extend(op.bodies.values())
            elif isinstance(op, ReduceOp) and op.kind == "col" and op.body is not None:
                roots.append(op.body)
        if "row.stream" in g.pins:
            has_float_sum = any(
                nd.op in ("rsum", "rmean", "all_sum", "all_mean") and getattr(nd, "dtype", None) in (dt.f32, dt.f16, dt.bf16)
                for r in roots for nd in _expr.nodes_of(r)
            )
            if has_float_sum:
                return False, "a streamed row sum (the order of the threads' chunks, the butterfly and the warps is not modelled)"
        if any(isinstance(op, StoreOp) and op.dest_cta for op in g.ops):
            return False, "a per-CTA store (checked in bound mode with ctas=(G, tile))"
    else:
        roots = list(p)
    seen = set()
    for r in roots:
        for n in _expr.nodes_of(r):
            if id(n) in seen:
                continue
            seen.add(id(n))
            if n.op in INEXACT_OPS:
                return False, f"{n.op} (the device's own approximation)"
            if n.op == "rope":
                return False, "rope rotation (product feeding sum/difference may contract into fma)"
            if n.op == "brstd":
                return False, "a block rstd (the device's fast rsqrt)"
            if n.op == "scan" and n.dtype == dt.f32 and n.attr[0] == "add":
                return False, "decoupled look-back float add (cross-tile association depends on CTA arrival order)"
            if n.op == "rbk" and n.args[1].dtype == dt.f32 and n.attr == "add":
                return False, "decoupled look-back reduce-by-key float add (cross-tile association depends on CTA arrival order)"
            if n.op == "sbk" and n.dtype == dt.f32 and n.attr[0] == "add":
                return False, "decoupled look-back scan-by-key float add (cross-tile association depends on CTA arrival order)"
            fused = order is not None and (
                (order.contract == "fma" and n.op in ("rsum", "rmean"))
                or (order.vec > 1 and n.op in ("rsum", "rmean"))
                or _expr.fused_operand(n, order.epi) is not None
            )
            if n.op in ("add", "sub", "rsum", "rmean", "all_sum", "all_mean") and any(a.op == "mul" for a in n.args) \
                    and not fused:
                return False, "a product feeding a sum (may be contracted into fma)"
    if g is not None:
        bodies = {k: b for op in g.ops if isinstance(op, MapOp) for k, b in op.bodies.items()}
        for op in g.ops:
            if isinstance(op, ReduceOp) and op.kind == "block":
                if op.reduce_op == "sum" and op.source in bodies and bodies[op.source].op == "mul":
                    return False, "a product feeding a block sum (may be contracted into fma)"
                if op.reduce_op == "lse":
                    return False, "a block logsumexp (the device's fast exp and log)"
                if op.reduce_op == "rstd":
                    return False, "a block rstd (the device's fast rsqrt)"
    return True, ""
