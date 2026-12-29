# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Built-in differentiable primitives for ``sleek.autograd`` (pure NumPy float64/float32 reference rules)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ._tracer import Var, _active_trace, _broadcast_shape, _normalize_dtype, _promote_dtype


def _unbroadcast(grad: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    """Reduce ``grad`` back to ``target_shape`` across any broadcasted leading/unit axes."""
    g = grad
    while g.ndim > len(target_shape):
        g = g.sum(axis=0)
    for ax, (gs, ts) in enumerate(zip(g.shape, target_shape, strict=True)):
        if ts == 1 and gs != 1:
            g = g.sum(axis=ax, keepdims=True)
    return g


def add(a: Var, b: Var) -> Var:
    """Elementwise addition with broadcasting."""
    builder = _active_trace()
    out_shape = _broadcast_shape(a.shape, b.shape)
    out_dt = _promote_dtype(a.dtype, b.dtype)
    an, bn = a.name, b.name
    ash, bsh = a.shape, b.shape
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        ctx[on][...] = (ctx[an].astype(np.float64) + ctx[bn].astype(np.float64)).astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        g = ctx[douts[0]].astype(np.float64)
        if dins[0] is not None:
            ctx[dins[0]][...] = _unbroadcast(g, ash).astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            ctx[dins[1]][...] = _unbroadcast(g, bsh).astype(ctx[dins[1]].dtype)

    (out,) = builder.emit(
        "add",
        inputs=(a, b),
        out_specs=(("add", out_shape, out_dt),),
        saved=(),
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def sub(a: Var, b: Var) -> Var:
    """Elementwise subtraction with broadcasting."""
    builder = _active_trace()
    out_shape = _broadcast_shape(a.shape, b.shape)
    out_dt = _promote_dtype(a.dtype, b.dtype)
    an, bn = a.name, b.name
    ash, bsh = a.shape, b.shape
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        ctx[on][...] = (ctx[an].astype(np.float64) - ctx[bn].astype(np.float64)).astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        g = ctx[douts[0]].astype(np.float64)
        if dins[0] is not None:
            ctx[dins[0]][...] = _unbroadcast(g, ash).astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            ctx[dins[1]][...] = _unbroadcast(-g, bsh).astype(ctx[dins[1]].dtype)

    (out,) = builder.emit(
        "sub",
        inputs=(a, b),
        out_specs=(("sub", out_shape, out_dt),),
        saved=(),
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def mul(a: Var, b: Var) -> Var:
    """Elementwise multiplication with broadcasting."""
    builder = _active_trace()
    out_shape = _broadcast_shape(a.shape, b.shape)
    out_dt = _promote_dtype(a.dtype, b.dtype)
    an, bn = a.name, b.name
    ash, bsh = a.shape, b.shape
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        ctx[on][...] = (ctx[an].astype(np.float64) * ctx[bn].astype(np.float64)).astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        g = ctx[douts[0]].astype(np.float64)
        if dins[0] is not None:
            ctx[dins[0]][...] = _unbroadcast(g * ctx[bn].astype(np.float64), ash).astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            ctx[dins[1]][...] = _unbroadcast(g * ctx[an].astype(np.float64), bsh).astype(ctx[dins[1]].dtype)

    (out,) = builder.emit(
        "mul",
        inputs=(a, b),
        out_specs=(("mul", out_shape, out_dt),),
        saved=(an, bn),
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def div(a: Var, b: Var) -> Var:
    """Elementwise division with broadcasting."""
    builder = _active_trace()
    out_shape = _broadcast_shape(a.shape, b.shape)
    out_dt = _promote_dtype(a.dtype, b.dtype)
    an, bn = a.name, b.name
    ash, bsh = a.shape, b.shape
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        ctx[on][...] = (ctx[an].astype(np.float64) / ctx[bn].astype(np.float64)).astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        g = ctx[douts[0]].astype(np.float64)
        bv = ctx[bn].astype(np.float64)
        if dins[0] is not None:
            ctx[dins[0]][...] = _unbroadcast(g / bv, ash).astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            av = ctx[an].astype(np.float64)
            ctx[dins[1]][...] = _unbroadcast(-g * av / (bv * bv), bsh).astype(ctx[dins[1]].dtype)

    (out,) = builder.emit(
        "div",
        inputs=(a, b),
        out_specs=(("div", out_shape, out_dt),),
        saved=(an, bn),
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def reshape(x: Var, shape: tuple[int, ...]) -> Var:
    """Reshape tensor preserving total element count (supports a single ``-1`` dimension)."""
    if not shape:
        raise ValueError("reshape: target shape must be non-empty")
    total = int(math.prod(x.shape))
    neg_idx = -1
    known = 1
    dims_list: list[int] = []
    for i, d in enumerate(shape):
        di = int(d)
        if di == -1:
            if neg_idx >= 0:
                raise ValueError(f"reshape: multiple -1 dimensions in {shape}")
            neg_idx = i
            dims_list.append(-1)
        elif di <= 0:
            raise ValueError(f"reshape: invalid dimension {di} in {shape}")
        else:
            known *= di
            dims_list.append(di)
    if neg_idx >= 0:
        if total % known != 0:
            raise ValueError(f"reshape: cannot reshape {x.shape} ({total} elems) to {shape}")
        dims_list[neg_idx] = total // known
    out_shape = tuple(dims_list)
    if int(math.prod(out_shape)) != total:
        raise ValueError(f"reshape: element count mismatch {x.shape} ({total}) vs {out_shape}")

    builder = _active_trace()
    xn = x.name
    xsh = x.shape
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        ctx[on][...] = ctx[xn].reshape(out_shape).astype(ctx[on].dtype, copy=False)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is not None:
            ctx[dins[0]][...] = ctx[douts[0]].reshape(xsh).astype(ctx[dins[0]].dtype, copy=False)

    (out,) = builder.emit(
        "reshape",
        inputs=(x,),
        out_specs=(("reshape", out_shape, x.dtype),),
        saved=(),
        attrs={"shape": out_shape},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def transpose(x: Var, dim0: int, dim1: int) -> Var:
    """Swap two axes ``dim0`` and ``dim1`` (materialized contiguous copy on GPU)."""
    ndim = len(x.shape)
    d0 = int(dim0) if int(dim0) >= 0 else ndim + int(dim0)
    d1 = int(dim1) if int(dim1) >= 0 else ndim + int(dim1)
    if not (0 <= d0 < ndim and 0 <= d1 < ndim):
        raise ValueError(f"transpose: dims ({dim0}, {dim1}) out of range for shape {x.shape}")
    if d0 > d1:
        d0, d1 = d1, d0
    dims_list = list(x.shape)
    dims_list[d0], dims_list[d1] = dims_list[d1], dims_list[d0]
    out_shape = tuple(dims_list)

    builder = _active_trace()
    xn = x.name
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        ctx[on][...] = np.swapaxes(ctx[xn], d0, d1).astype(ctx[on].dtype, copy=False)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is not None:
            ctx[dins[0]][...] = np.swapaxes(ctx[douts[0]], d0, d1).astype(ctx[dins[0]].dtype, copy=False)

    (out,) = builder.emit(
        "transpose",
        inputs=(x,),
        out_specs=(("transpose", out_shape, x.dtype),),
        saved=(),
        attrs={"dim0": d0, "dim1": d1},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def qkv_split_transpose(qkv: Var, n_heads: int, n_kv_heads: int | None = None) -> tuple[Var, Var, Var]:
    """Fused QKV channel split + ``(B, T, H, D) -> (B, H, T, D)`` transpose for MHA and GQA.

    Args:
        qkv: 3-D tensor of shape ``(B, T, (H_q + 2 * H_kv) * D)``.
        n_heads: Number of query heads ``H_q``.
        n_kv_heads: Optional number of key/value heads ``H_kv`` (defaults to ``n_heads`` for MHA).

    Returns:
        ``(q, k, v)`` with shapes ``(B, H_q, T, D)``, ``(B, H_kv, T, D)``, ``(B, H_kv, T, D)``.
    """
    if qkv.ndim != 3:
        raise ValueError(f"qkv_split_transpose expects 3-D qkv [B, T, (H_q+2*H_kv)*D], got {qkv.shape}")
    hq = int(n_heads)
    hkv = hq if n_kv_heads is None else int(n_kv_heads)
    if hq <= 0 or hkv <= 0:
        raise ValueError(f"qkv_split_transpose requires n_heads > 0 and n_kv_heads > 0, got {(hq, hkv)}")
    total_h = hq + 2 * hkv
    b, t, c = (int(x) for x in qkv.shape)
    if c <= 0 or (c % total_h) != 0:
        raise ValueError(
            f"qkv_split_transpose: last dim {c} is not divisible by n_heads + 2*n_kv_heads = {total_h}"
        )
    d = c // total_h

    builder = _active_trace()
    qkv_n = qkv.name
    out_refs: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        qn, kn, vn = out_refs[0], out_refs[1], out_refs[2]
        arr = ctx[qkv_n].reshape(b, t, total_h, d)
        ctx[qn][...] = np.swapaxes(arr[:, :, :hq, :], 1, 2).astype(ctx[qn].dtype, copy=False)
        ctx[kn][...] = np.swapaxes(arr[:, :, hq : hq + hkv, :], 1, 2).astype(ctx[kn].dtype, copy=False)
        ctx[vn][...] = np.swapaxes(arr[:, :, hq + hkv :, :], 1, 2).astype(ctx[vn].dtype, copy=False)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is None:
            return
        qn, kn, vn = out_refs[0], out_refs[1], out_refs[2]
        dq_key = f"d_{qn}" if f"d_{qn}" in douts else None
        dk_key = f"d_{kn}" if f"d_{kn}" in douts else None
        dv_key = f"d_{vn}" if f"d_{vn}" in douts else None
        out_arr = np.zeros((b, t, total_h, d), dtype=np.float64)
        if dq_key is not None:
            out_arr[:, :, :hq, :] = np.swapaxes(ctx[dq_key].astype(np.float64), 1, 2)
        if dk_key is not None:
            out_arr[:, :, hq : hq + hkv, :] = np.swapaxes(ctx[dk_key].astype(np.float64), 1, 2)
        if dv_key is not None:
            out_arr[:, :, hq + hkv :, :] = np.swapaxes(ctx[dv_key].astype(np.float64), 1, 2)
        ctx[dins[0]][...] = out_arr.reshape(b, t, c).astype(ctx[dins[0]].dtype, copy=False)

    out_q, out_k, out_v = builder.emit(
        "qkv_split_transpose",
        inputs=(qkv,),
        out_specs=(
            ("qkv_q", (b, hq, t, d), qkv.dtype),
            ("qkv_k", (b, hkv, t, d), qkv.dtype),
            ("qkv_v", (b, hkv, t, d), qkv.dtype),
        ),
        saved=(),
        attrs={"n_heads": hq, "n_kv_heads": hkv},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_refs.extend((out_q.name, out_k.name, out_v.name))
    return out_q, out_k, out_v


def neg(x: Var) -> Var:
    return scale(x, -1.0)


def scale(x: Var, factor: float) -> Var:
    """Multiply tensor by a Python scalar constant."""
    builder = _active_trace()
    xn = x.name
    c = float(factor)
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        ctx[on][...] = (ctx[xn].astype(np.float64) * c).astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is not None:
            ctx[dins[0]][...] = (ctx[douts[0]].astype(np.float64) * c).astype(ctx[dins[0]].dtype)

    (out,) = builder.emit(
        "scale",
        inputs=(x,),
        out_specs=(("scale", x.shape, x.dtype),),
        saved=(),
        attrs={"factor": c},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


_CAST_DTYPE_ALIASES: dict[str, str] = {
    "f16": "float16",
    "fp16": "float16",
    "bf16": "bfloat16",
    "f32": "float32",
    "fp32": "float32",
    "f64": "float64",
    "fp64": "float64",
}
_CAST_DTYPES = ("float16", "bfloat16", "float32", "float64")


def cast(x: Var, dtype: str | Any) -> Var:
    """Differentiable elementwise floating-point dtype cast (identity fast path when already ``dtype``)."""
    raw_dt = _normalize_dtype(dtype).strip().lower()
    target_dt = _CAST_DTYPE_ALIASES.get(raw_dt, raw_dt)
    if target_dt not in _CAST_DTYPES:
        raise ValueError(f"sleek.autograd.cast: unsupported target dtype {dtype!r} (expected one of {_CAST_DTYPES})")
    if x.dtype == target_dt:
        return x

    builder = _active_trace()
    xn = x.name
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        dst = ctx[on]
        if dst.dtype == np.float64:
            # Float64 mode (check_grad or explicit float64 target): smooth pass-through for finite differences.
            dst[...] = ctx[xn].astype(np.float64, copy=False)
        elif target_dt == "float16":
            dst[...] = ctx[xn].astype(np.float16)
        elif target_dt == "bfloat16":
            from .._dtype import bf16_u16_to_f32, f32_to_bf16_u16

            dst[...] = bf16_u16_to_f32(f32_to_bf16_u16(ctx[xn].astype(np.float32, copy=False))).astype(
                dst.dtype, copy=False
            )
        else:
            dst[...] = ctx[xn].astype(np.float32).astype(dst.dtype, copy=False)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is not None:
            ctx[dins[0]][...] = ctx[douts[0]].astype(ctx[dins[0]].dtype, copy=False)

    (out,) = builder.emit(
        "cast",
        inputs=(x,),
        out_specs=(("cast", x.shape, target_dt),),
        saved=(),
        attrs={"dtype": target_dt},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def _unary(kind: str, x: Var, fwd_fn, bwd_fn, *, attrs: dict[str, object] | None = None) -> Var:
    builder = _active_trace()
    xn = x.name
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        ctx[on][...] = fwd_fn(ctx[xn].astype(np.float64)).astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is not None:
            xv = ctx[xn].astype(np.float64)
            gv = ctx[douts[0]].astype(np.float64)
            ctx[dins[0]][...] = bwd_fn(xv, gv).astype(ctx[dins[0]].dtype)

    (out,) = builder.emit(
        kind,
        inputs=(x,),
        out_specs=((kind, x.shape, x.dtype),),
        saved=(xn,),
        attrs=attrs,
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def _sig_np(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def relu(x: Var) -> Var:
    return _unary("relu", x, lambda v: np.maximum(v, 0.0), lambda v, g: np.where(v > 0.0, g, 0.0))


def relu2(x: Var) -> Var:
    return _unary("relu2", x, lambda v: np.maximum(v, 0.0) ** 2, lambda v, g: np.where(v > 0.0, 2.0 * v * g, 0.0))


def sigmoid(x: Var) -> Var:
    def _bwd(v, g):
        s = _sig_np(v)
        return g * s * (1.0 - s)

    return _unary("sigmoid", x, _sig_np, _bwd)


def silu(x: Var) -> Var:
    def _bwd(v, g):
        s = _sig_np(v)
        return g * s * (1.0 + v * (1.0 - s))

    return _unary("silu", x, lambda v: v * _sig_np(v), _bwd)


def tanh(x: Var) -> Var:
    return _unary("tanh", x, np.tanh, lambda v, g: g * (1.0 - np.tanh(v) ** 2))


def exp(x: Var) -> Var:
    return _unary("exp", x, np.exp, lambda v, g: g * np.exp(v))


def log(x: Var) -> Var:
    return _unary("log", x, np.log, lambda v, g: g / v)


_ERF_UFUNC = np.frompyfunc(math.erf, 1, 1)


def _erf_np(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.asarray(_ERF_UFUNC(arr), dtype=np.float64)


def gelu(x: Var, *, approximate: str = "tanh") -> Var:
    """GeLU activation supporting ``approximate='tanh'`` (default, GPT-2 standard) and ``approximate='none'`` (exact erf)."""
    approx = str(approximate)
    if approx not in ("tanh", "none"):
        raise ValueError(f"gelu: approximate must be 'tanh' or 'none', got {approximate!r}")

    if approx == "none":
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)

        def _fwd_erf(v):
            return 0.5 * v * (1.0 + _erf_np(v * inv_sqrt2))

        def _bwd_erf(v, g):
            cdf = 0.5 * (1.0 + _erf_np(v * inv_sqrt2))
            pdf = np.exp(-0.5 * v * v) * inv_sqrt_2pi
            return g * (cdf + v * pdf)

        return _unary("gelu", x, _fwd_erf, _bwd_erf, attrs={"approximate": "none"})

    c = math.sqrt(2.0 / math.pi)
    k = 0.044715

    def _fwd(v):
        inner = c * (v + k * (v ** 3))
        return 0.5 * v * (1.0 + np.tanh(inner))

    def _bwd(v, g):
        inner = c * (v + k * (v ** 3))
        t = np.tanh(inner)
        sech2 = 1.0 - t * t
        d_inner = c * (1.0 + 3.0 * k * (v ** 2))
        return g * (0.5 * (1.0 + t) + 0.5 * v * sech2 * d_inner)

    return _unary("gelu", x, _fwd, _bwd, attrs={"approximate": "tanh"})


def swiglu(gate: Var, up: Var) -> Var:
    """Fused SwiGLU ``silu(gate) * up`` with exact analytical ``(dgate, dup)`` backward."""
    if gate.shape != up.shape:
        raise ValueError(f"swiglu: gate shape {gate.shape} != up shape {up.shape}")
    builder = _active_trace()
    gn, un = gate.name, up.name
    out_dt = _promote_dtype(gate.dtype, up.dtype)
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        gv = ctx[gn].astype(np.float64)
        uv = ctx[un].astype(np.float64)
        ctx[on][...] = (gv * _sig_np(gv) * uv).astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        dy = ctx[douts[0]].astype(np.float64)
        gv = ctx[gn].astype(np.float64)
        uv = ctx[un].astype(np.float64)
        s = _sig_np(gv)
        if dins[0] is not None:
            dsilu = s * (1.0 + gv * (1.0 - s))
            ctx[dins[0]][...] = (dy * uv * dsilu).astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            ctx[dins[1]][...] = (dy * gv * s).astype(ctx[dins[1]].dtype)

    (out,) = builder.emit(
        "swiglu",
        inputs=(gate, up),
        out_specs=(("swiglu", gate.shape, out_dt),),
        saved=(gn, un),
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def swiglu_packed(gate_up: Var) -> Var:
    """Fused SwiGLU on a packed ``(..., 2 * D)`` gate-up tensor: ``silu(gate_up[..., :D]) * gate_up[..., D:]``.

    Splits ``gate = gate_up[..., :D]`` and ``up = gate_up[..., D:]`` without materializing separate
    intermediate tensors, returning ``(..., D)`` in the same dtype with exact analytical backward and
    automatic BF16 + Row-MX8 fusion when feeding ``mxfp8_linear``.
    """
    if gate_up.ndim < 2:
        raise ValueError(f"swiglu_packed expects ndim >= 2 with even last dim, got shape {gate_up.shape}")
    last_dim = int(gate_up.shape[-1])
    if last_dim <= 0 or (last_dim % 2) != 0:
        raise ValueError(f"swiglu_packed expects positive even last dim, got shape {gate_up.shape}")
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
        ctx[on][...] = (gv * _sig_np(gv) * uv).astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is None:
            return
        dy = ctx[douts[0]].astype(np.float64)
        gu = ctx[gun].astype(np.float64)
        gv = gu[..., :d]
        uv = gu[..., d:]
        s = _sig_np(gv)
        d_gu = np.empty_like(gu)
        d_gu[..., :d] = dy * uv * s * (1.0 + gv * (1.0 - s))
        d_gu[..., d:] = dy * gv * s
        ctx[dins[0]][...] = d_gu.astype(ctx[dins[0]].dtype)

    (out,) = builder.emit(
        "swiglu_packed",
        inputs=(gate_up,),
        out_specs=(("swiglu_packed", out_shape, gate_up.dtype),),
        saved=(gun,),
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def matmul(a: Var, b: Var) -> Var:
    """2-D matrix product ``a @ b`` (`[M, K] @ [K, N] -> [M, N]`)."""
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"matmul requires 2-D inputs, got {a.shape} and {b.shape}")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"matmul inner dim mismatch: {a.shape} @ {b.shape}")
    builder = _active_trace()
    m, n = a.shape[0], b.shape[1]
    out_dt = _promote_dtype(a.dtype, b.dtype)
    an, bn = a.name, b.name
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        ctx[on][...] = (ctx[an].astype(np.float64) @ ctx[bn].astype(np.float64)).astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        dy = ctx[douts[0]].astype(np.float64)
        if dins[0] is not None:
            ctx[dins[0]][...] = (dy @ ctx[bn].astype(np.float64).T).astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            ctx[dins[1]][...] = (ctx[an].astype(np.float64).T @ dy).astype(ctx[dins[1]].dtype)

    (out,) = builder.emit(
        "matmul",
        inputs=(a, b),
        out_specs=(("mm", (m, n), out_dt),),
        saved=(an, bn),
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def linear(x: Var, weight: Var, bias: Var | None = None) -> Var:
    """Linear projection ``x @ weight.T (+ bias)`` where ``x: [M, K]``, ``weight: [N, K]``."""
    if x.ndim != 2 or weight.ndim != 2:
        raise ValueError(f"linear requires 2-D x and weight, got {x.shape} and {weight.shape}")
    if x.shape[1] != weight.shape[1]:
        raise ValueError(f"linear K mismatch: x={x.shape}, weight={weight.shape}")
    if bias is not None and bias.shape != (weight.shape[0],):
        raise ValueError(f"linear bias shape {bias.shape} != ({weight.shape[0]},)")
    builder = _active_trace()
    m, n = x.shape[0], weight.shape[0]
    out_dt = _promote_dtype(x.dtype, weight.dtype)
    xn, wn = x.name, weight.name
    bn = bias.name if bias is not None else None
    inputs = (x, weight) if bias is None else (x, weight, bias)
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        y = ctx[xn].astype(np.float64) @ ctx[wn].astype(np.float64).T
        if bn is not None:
            y = y + ctx[bn].astype(np.float64)[None, :]
        ctx[on][...] = y.astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        dy = ctx[douts[0]].astype(np.float64)
        if dins[0] is not None:
            ctx[dins[0]][...] = (dy @ ctx[wn].astype(np.float64)).astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            ctx[dins[1]][...] = (dy.T @ ctx[xn].astype(np.float64)).astype(ctx[dins[1]].dtype)
        if bn is not None and len(dins) > 2 and dins[2] is not None:
            ctx[dins[2]][...] = dy.sum(axis=0).astype(ctx[dins[2]].dtype)

    (out,) = builder.emit(
        "linear",
        inputs=inputs,
        out_specs=(("lin", (m, n), out_dt),),
        saved=(xn, wn),
        attrs={"has_bias": bias is not None},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def _mx8_qdq_np(arr: np.ndarray, axis: int) -> np.ndarray:
    """Exact OCP MXFP8 (E4M3 + UE8M0 block-32) quantize-dequantize in NumPy (FP64 output)."""
    from ..dsl._oracle.formats import mx_dequantise, mx_quantise

    codes, scales = mx_quantise(np.asarray(arr, dtype=np.float32), axis=axis)
    return mx_dequantise(codes, scales, axis=axis).astype(np.float64)


def mxfp8_linear(x: Var, weight: Var, bias: Var | None = None) -> Var:
    """MXFP8 block-scaled linear projection ``x @ weight.T (+ bias)`` (``x: [M, K]``, ``weight: [N, K]``).

    Executes OCP MXFP8 (E4M3 codes + UE8M0 block-32 scales) forward, ``dX``, and ``dW`` on Blackwell
    when ``x`` and ``weight`` are matching 2-D ``bfloat16`` or ``float16`` tensors with ``M, N, K``
    all positive multiples of 32 (and ``bias`` is ``None`` or 1-D ``[N]`` in ``bfloat16`` / ``float16`` /
    ``float32``). Otherwise transparently delegates to ``linear(x, weight, bias=bias)``.
    """
    if x.ndim != 2 or weight.ndim != 2:
        raise ValueError(f"mxfp8_linear requires 2-D x and weight, got {x.shape} and {weight.shape}")
    if x.shape[1] != weight.shape[1]:
        raise ValueError(f"mxfp8_linear K mismatch: x={x.shape}, weight={weight.shape}")
    if bias is not None and bias.shape != (weight.shape[0],):
        raise ValueError(f"mxfp8_linear bias shape {bias.shape} != ({weight.shape[0]},)")
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(weight.shape[0])
    if not (
        x.dtype in ("bfloat16", "float16")
        and weight.dtype == x.dtype
        and m > 0
        and n > 0
        and k > 0
        and (m % 32) == 0
        and (n % 32) == 0
        and (k % 32) == 0
        and (bias is None or bias.dtype in ("bfloat16", "float16", "float32"))
    ):
        return linear(x, weight, bias=bias)

    builder = _active_trace()
    out_dt = _promote_dtype(x.dtype, weight.dtype)
    xn, wn = x.name, weight.name
    bn = bias.name if bias is not None else None
    inputs = (x, weight) if bias is None else (x, weight, bias)
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        xq = _mx8_qdq_np(ctx[xn], axis=1)
        wq = _mx8_qdq_np(ctx[wn], axis=1)
        y = xq @ wq.T
        if bn is not None:
            y = y + ctx[bn].astype(np.float64)[None, :]
        ctx[on][...] = y.astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        dy_raw = ctx[douts[0]]
        if dins[0] is not None:
            dy_r = _mx8_qdq_np(dy_raw, axis=1)
            w_c = _mx8_qdq_np(ctx[wn], axis=0)
            ctx[dins[0]][...] = (dy_r @ w_c).astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            dy_c = _mx8_qdq_np(dy_raw, axis=0)
            x_c = _mx8_qdq_np(ctx[xn], axis=0)
            ctx[dins[1]][...] = (dy_c.T @ x_c).astype(ctx[dins[1]].dtype)
        if bn is not None and len(dins) > 2 and dins[2] is not None:
            ctx[dins[2]][...] = dy_raw.astype(np.float64).sum(axis=0).astype(ctx[dins[2]].dtype)

    (out,) = builder.emit(
        "mxfp8_linear",
        inputs=inputs,
        out_specs=(("mxlin", (m, n), out_dt),),
        saved=(xn, wn),
        attrs={"has_bias": bias is not None},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def rms_norm(x: Var, weight: Var, *, eps: float = 1e-5, unit_offset: bool = False) -> Var:
    """Row-wise RMSNorm ``x * rsqrt(mean(x^2, -1) + eps) * w_eff`` (``w_eff = 1 + weight`` when ``unit_offset=True``)."""
    if x.ndim != 2 or weight.ndim != 1 or x.shape[1] != weight.shape[0]:
        raise ValueError(f"rms_norm expects x:[M, D] and weight:[D], got {x.shape} and {weight.shape}")
    builder = _active_trace()
    xn, wn = x.name, weight.name
    eps_f = float(eps)
    u_off = bool(unit_offset)
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        xv = ctx[xn].astype(np.float64)
        wv = ctx[wn].astype(np.float64) + (1.0 if u_off else 0.0)
        rstd = 1.0 / np.sqrt(np.mean(xv * xv, axis=-1, keepdims=True) + eps_f)
        ctx[on][...] = (xv * rstd * wv[None, :]).astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        dy = ctx[douts[0]].astype(np.float64)
        xv = ctx[xn].astype(np.float64)
        d = float(xv.shape[-1])
        rstd = 1.0 / np.sqrt(np.mean(xv * xv, axis=-1, keepdims=True) + eps_f)
        x_hat = xv * rstd
        if dins[1] is not None:
            ctx[dins[1]][...] = np.sum(dy * x_hat, axis=0).astype(ctx[dins[1]].dtype)
        if dins[0] is not None:
            wv = ctx[wn].astype(np.float64) + (1.0 if u_off else 0.0)
            dy_w = dy * wv[None, :]
            dot = np.sum(dy_w * x_hat, axis=-1, keepdims=True) / d
            ctx[dins[0]][...] = (rstd * (dy_w - x_hat * dot)).astype(ctx[dins[0]].dtype)

    (out,) = builder.emit(
        "rms_norm",
        inputs=(x, weight),
        out_specs=(("rmsnorm", x.shape, x.dtype),),
        saved=(xn, wn),
        attrs={"eps": eps_f, "unit_offset": u_off},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def add_rms_norm(
    x: Var,
    residual: Var,
    weight: Var,
    *,
    eps: float = 1e-5,
    unit_offset: bool = False,
) -> tuple[Var, Var]:
    """Fused residual add + RMSNorm returning ``(y, h)`` where ``h = x + residual`` and ``y = rms_norm(h, weight)``.

    Saves ``h`` (plus cached ``rstd[M]`` on GPU) rather than both ``x`` and ``residual``, avoiding
    two full HBM round-trips per Transformer block in both forward and backward.
    """
    if x.ndim != 2 or residual.shape != x.shape or weight.ndim != 1 or x.shape[1] != weight.shape[0]:
        raise ValueError(
            f"add_rms_norm expects x:[M, D], residual:[M, D], weight:[D], "
            f"got {x.shape}, {residual.shape}, {weight.shape}"
        )
    builder = _active_trace()
    h_dt = _promote_dtype(x.dtype, residual.dtype)
    xn, rn, wn = x.name, residual.name, weight.name
    eps_f = float(eps)
    u_off = bool(unit_offset)
    out_refs: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        yn, hn = out_refs[0], out_refs[1]
        hv = ctx[xn].astype(np.float64) + ctx[rn].astype(np.float64)
        ctx[hn][...] = hv.astype(ctx[hn].dtype)
        # Match GPU semantics: norm runs on the stored h tensor's precision/values
        h_f64 = ctx[hn].astype(np.float64)
        wv = ctx[wn].astype(np.float64) + (1.0 if u_off else 0.0)
        rstd = 1.0 / np.sqrt(np.mean(h_f64 * h_f64, axis=-1, keepdims=True) + eps_f)
        ctx[yn][...] = (h_f64 * rstd * wv[None, :]).astype(ctx[yn].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        yn, hn = out_refs[0], out_refs[1]
        dy_key = f"d_{yn}" if f"d_{yn}" in douts else None
        dh_key = f"d_{hn}" if f"d_{hn}" in douts else None
        hv = ctx[hn].astype(np.float64)
        d = float(hv.shape[-1])
        rstd = 1.0 / np.sqrt(np.mean(hv * hv, axis=-1, keepdims=True) + eps_f)
        x_hat = hv * rstd

        if dins[2] is not None:
            if dy_key is not None:
                dy = ctx[dy_key].astype(np.float64)
                ctx[dins[2]][...] = np.sum(dy * x_hat, axis=0).astype(ctx[dins[2]].dtype)
            else:
                ctx[dins[2]].fill(0.0)

        if dins[0] is not None or dins[1] is not None:
            dh_total = np.zeros_like(hv, dtype=np.float64)
            if dy_key is not None:
                dy = ctx[dy_key].astype(np.float64)
                wv = ctx[wn].astype(np.float64) + (1.0 if u_off else 0.0)
                dy_w = dy * wv[None, :]
                dot = np.sum(dy_w * x_hat, axis=-1, keepdims=True) / d
                dh_total += rstd * (dy_w - x_hat * dot)
            if dh_key is not None:
                dh_total += ctx[dh_key].astype(np.float64)
            if dins[0] is not None:
                ctx[dins[0]][...] = dh_total.astype(ctx[dins[0]].dtype)
            if dins[1] is not None:
                ctx[dins[1]][...] = dh_total.astype(ctx[dins[1]].dtype)

    out_y, out_h = builder.emit(
        "add_rms_norm",
        inputs=(x, residual, weight),
        out_specs=(("add_rmsnorm_y", x.shape, h_dt), ("add_rmsnorm_h", x.shape, h_dt)),
        saved=(wn,),
        saved_output_indices=(1,),
        attrs={"eps": eps_f, "unit_offset": u_off},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_refs.extend((out_y.name, out_h.name))
    return out_y, out_h


def layer_norm(x: Var, weight: Var, bias: Var | None = None, *, eps: float = 1e-5) -> Var:
    """Row-wise LayerNorm ``(x - mean(x)) * rsqrt(var(x) + eps) * weight [+ bias]`` with exact backward."""
    if x.ndim != 2 or weight.ndim != 1 or x.shape[1] != weight.shape[0]:
        raise ValueError(f"layer_norm expects x:[M, D] and weight:[D], got {x.shape} and {weight.shape}")
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != x.shape[1]):
        raise ValueError(f"layer_norm: bias shape {bias.shape} incompatible with D={x.shape[1]}")
    builder = _active_trace()
    xn, wn = x.name, weight.name
    bn = bias.name if bias is not None else None
    eps_f = float(eps)
    inputs = (x, weight) if bias is None else (x, weight, bias)
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        xv = ctx[xn].astype(np.float64)
        wv = ctx[wn].astype(np.float64)
        mu = np.mean(xv, axis=-1, keepdims=True)
        xc = xv - mu
        rstd = 1.0 / np.sqrt(np.mean(xc * xc, axis=-1, keepdims=True) + eps_f)
        y = xc * rstd * wv[None, :]
        if bn is not None:
            y = y + ctx[bn].astype(np.float64)[None, :]
        ctx[on][...] = y.astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        dy = ctx[douts[0]].astype(np.float64)
        xv = ctx[xn].astype(np.float64)
        mu = np.mean(xv, axis=-1, keepdims=True)
        xc = xv - mu
        rstd = 1.0 / np.sqrt(np.mean(xc * xc, axis=-1, keepdims=True) + eps_f)
        xhat = xc * rstd
        if dins[0] is not None:
            wv = ctx[wn].astype(np.float64)
            g = dy * wv[None, :]
            c1 = np.mean(g, axis=-1, keepdims=True)
            c2 = np.mean(g * xhat, axis=-1, keepdims=True)
            dx = rstd * (g - c1 - xhat * c2)
            ctx[dins[0]][...] = dx.astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            ctx[dins[1]][...] = np.sum(dy * xhat, axis=0).astype(ctx[dins[1]].dtype)
        if bn is not None and len(dins) > 2 and dins[2] is not None:
            ctx[dins[2]][...] = np.sum(dy, axis=0).astype(ctx[dins[2]].dtype)

    (out,) = builder.emit(
        "layer_norm",
        inputs=inputs,
        out_specs=(("layernorm", x.shape, x.dtype),),
        saved=(xn, wn),
        attrs={"eps": eps_f, "has_bias": bias is not None},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def add_layer_norm(
    x: Var,
    residual: Var,
    weight: Var,
    bias: Var | None = None,
    *,
    eps: float = 1e-5,
) -> tuple[Var, Var]:
    """Fused residual add + LayerNorm returning ``(y, h)`` where ``h = x + residual`` and ``y = layer_norm(h, weight, bias)``."""
    if x.ndim != 2 or residual.shape != x.shape or weight.ndim != 1 or x.shape[1] != weight.shape[0]:
        raise ValueError(
            f"add_layer_norm expects x:[M, D], residual:[M, D], weight:[D], "
            f"got {x.shape}, {residual.shape}, {weight.shape}"
        )
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != x.shape[1]):
        raise ValueError(f"add_layer_norm: bias shape {bias.shape} incompatible with D={x.shape[1]}")
    builder = _active_trace()
    h_dt = _promote_dtype(x.dtype, residual.dtype)
    xn, rn, wn = x.name, residual.name, weight.name
    bn = bias.name if bias is not None else None
    eps_f = float(eps)
    inputs = (x, residual, weight) if bias is None else (x, residual, weight, bias)
    out_refs: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        yn, hn = out_refs[0], out_refs[1]
        hv = ctx[xn].astype(np.float64) + ctx[rn].astype(np.float64)
        ctx[hn][...] = hv.astype(ctx[hn].dtype)
        h_f64 = ctx[hn].astype(np.float64)
        wv = ctx[wn].astype(np.float64)
        mu = np.mean(h_f64, axis=-1, keepdims=True)
        xc = h_f64 - mu
        rstd = 1.0 / np.sqrt(np.mean(xc * xc, axis=-1, keepdims=True) + eps_f)
        y = xc * rstd * wv[None, :]
        if bn is not None:
            y = y + ctx[bn].astype(np.float64)[None, :]
        ctx[yn][...] = y.astype(ctx[yn].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        yn, hn = out_refs[0], out_refs[1]
        dy_key = f"d_{yn}" if f"d_{yn}" in douts else None
        dh_key = f"d_{hn}" if f"d_{hn}" in douts else None
        hv = ctx[hn].astype(np.float64)
        mu = np.mean(hv, axis=-1, keepdims=True)
        xc = hv - mu
        rstd = 1.0 / np.sqrt(np.mean(xc * xc, axis=-1, keepdims=True) + eps_f)
        xhat = xc * rstd

        if dins[2] is not None:
            if dy_key is not None:
                dy = ctx[dy_key].astype(np.float64)
                ctx[dins[2]][...] = np.sum(dy * xhat, axis=0).astype(ctx[dins[2]].dtype)
            else:
                ctx[dins[2]].fill(0.0)

        if bn is not None and len(dins) > 3 and dins[3] is not None:
            if dy_key is not None:
                dy = ctx[dy_key].astype(np.float64)
                ctx[dins[3]][...] = np.sum(dy, axis=0).astype(ctx[dins[3]].dtype)
            else:
                ctx[dins[3]].fill(0.0)

        if dins[0] is not None or dins[1] is not None:
            dh_total = np.zeros_like(hv, dtype=np.float64)
            if dy_key is not None:
                dy = ctx[dy_key].astype(np.float64)
                wv = ctx[wn].astype(np.float64)
                g = dy * wv[None, :]
                c1 = np.mean(g, axis=-1, keepdims=True)
                c2 = np.mean(g * xhat, axis=-1, keepdims=True)
                dh_total += rstd * (g - c1 - xhat * c2)
            if dh_key is not None:
                dh_total += ctx[dh_key].astype(np.float64)
            if dins[0] is not None:
                ctx[dins[0]][...] = dh_total.astype(ctx[dins[0]].dtype)
            if dins[1] is not None:
                ctx[dins[1]][...] = dh_total.astype(ctx[dins[1]].dtype)

    out_y, out_h = builder.emit(
        "add_layer_norm",
        inputs=inputs,
        out_specs=(("add_layernorm_y", x.shape, h_dt), ("add_layernorm_h", x.shape, h_dt)),
        saved=(wn,),
        saved_output_indices=(1,),
        attrs={"eps": eps_f, "has_bias": bias is not None},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_refs.extend((out_y.name, out_h.name))
    return out_y, out_h


def prepare_embedding_segments(indices: np.ndarray, vocab_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic CSR ``(offsets: int32[V+1], pos: int32[M])`` for ``embedding`` GPU backward."""
    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    v = int(vocab_size)
    if idx.size > 0 and (int(idx.min()) < 0 or int(idx.max()) >= v):
        raise ValueError(f"embedding indices out of range [0, {v})")
    counts = np.bincount(idx, minlength=v).astype(np.int32)
    offsets = np.zeros(v + 1, dtype=np.int32)
    np.cumsum(counts, out=offsets[1:])
    # Stable argsort preserves ascending token position order within each vocab segment
    pos = np.argsort(idx, kind="stable").astype(np.int32)
    return offsets, pos


def embedding(
    table: Var,
    indices: Var,
    *,
    offsets: Var | None = None,
    pos: Var | None = None,
) -> Var:
    """Lookup ``table[indices]`` (``table: [V, D]``, ``indices: [M]``) with deterministic backward.

    On GPU, pass CSR ``offsets: int32[V+1]`` and ``pos: int32[M]`` from ``prepare_embedding_segments``
    for 100% deterministic, CUDA-Graph-capturable ``ex.segsum`` backward (zero ``atomicAdd`` races).
    """
    if table.ndim != 2 or indices.ndim != 1:
        raise ValueError(f"embedding expects table:[V, D] and indices:[M], got {table.shape} and {indices.shape}")
    if (offsets is None) != (pos is None):
        raise ValueError("embedding: pass both offsets and pos, or neither")
    v_dim, d_dim = int(table.shape[0]), int(table.shape[1])
    m_dim = int(indices.shape[0])
    if offsets is not None and pos is not None:
        if offsets.shape != (v_dim + 1,) or pos.shape != (m_dim,):
            raise ValueError(
                f"embedding: expected offsets ({v_dim + 1},) and pos ({m_dim},), got {offsets.shape} and {pos.shape}"
            )
    builder = _active_trace()
    tn, idn = table.name, indices.name
    inputs: tuple[Var, ...] = (table, indices) if offsets is None else (table, indices, offsets, pos)
    saved: tuple[str, ...] = (idn,) if offsets is None else (idn, offsets.name, pos.name)
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        idx = ctx[idn].astype(np.int64)
        ctx[on][...] = ctx[tn][idx].astype(ctx[on].dtype, copy=False)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is not None:
            dy = ctx[douts[0]].astype(np.float64)
            idx = ctx[idn].astype(np.int64)
            acc = np.zeros((v_dim, d_dim), dtype=np.float64)
            np.add.at(acc, idx, dy)
            ctx[dins[0]][...] = acc.astype(ctx[dins[0]].dtype)

    (out,) = builder.emit(
        "embedding",
        inputs=inputs,
        out_specs=(("embed", (m_dim, d_dim), table.dtype),),
        saved=saved,
        attrs={"has_segments": offsets is not None},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def cosine_lr(
    step: int,
    *,
    max_lr: float,
    min_lr: float = 0.0,
    warmup_steps: int = 0,
    total_steps: int,
) -> float:
    """Linear warmup + cosine decay learning-rate schedule (pairs cleanly with ``AdamW.set_lr``)."""
    if total_steps <= 0:
        raise ValueError(f"total_steps must be > 0, got {total_steps}")
    s = max(0, int(step))
    w = max(0, int(warmup_steps))
    if w > 0 and s < w:
        return float(max_lr) * float(s + 1) / float(w)
    if s >= total_steps:
        return float(min_lr)
    denom = max(1, total_steps - w)
    prog = float(s - w) / float(denom)
    return float(min_lr) + 0.5 * (float(max_lr) - float(min_lr)) * (1.0 + math.cos(math.pi * prog))


def wsd_lr(
    step: int,
    *,
    warmup_steps: int,
    total_steps: int,
    max_lr: float,
    min_lr: float = 0.0,
    decay_fraction: float = 0.1,
    decay_style: str = "1-sqrt",
) -> float:
    """Warmup-Stable-Decay learning-rate schedule (pairs cleanly with ``AdamW.set_lr`` and ``Trainer``)."""
    if isinstance(total_steps, bool) or int(total_steps) <= 0:
        raise ValueError(f"wsd_lr: total_steps must be > 0, got {total_steps!r}")
    if isinstance(warmup_steps, bool) or int(warmup_steps) < 0:
        raise ValueError(f"wsd_lr: warmup_steps must be >= 0, got {warmup_steps!r}")
    max_lr_f = float(max_lr)
    min_lr_f = float(min_lr)
    decay_frac_f = float(decay_fraction)
    if not math.isfinite(max_lr_f) or max_lr_f < 0.0:
        raise ValueError(f"wsd_lr: max_lr must be finite and >= 0, got {max_lr!r}")
    if not math.isfinite(min_lr_f) or min_lr_f < 0.0:
        raise ValueError(f"wsd_lr: min_lr must be finite and >= 0, got {min_lr!r}")
    if min_lr_f > max_lr_f:
        raise ValueError(f"wsd_lr: min_lr ({min_lr_f}) must be <= max_lr ({max_lr_f})")
    if not math.isfinite(decay_frac_f) or not (0.0 <= decay_frac_f <= 1.0):
        raise ValueError(f"wsd_lr: decay_fraction must be finite and in [0, 1], got {decay_fraction!r}")
    if decay_style not in ("1-sqrt", "linear", "cosine"):
        raise ValueError(f"wsd_lr: decay_style must be '1-sqrt', 'linear', or 'cosine', got {decay_style!r}")

    tot = int(total_steps)
    w = int(warmup_steps)
    s = max(0, int(step))
    if w > 0 and s < w:
        return max_lr_f * float(s + 1) / float(w)
    if s >= tot:
        return min_lr_f

    decay_steps = max(0, int(round(tot * decay_frac_f)))
    decay_start = max(w, tot - decay_steps)
    if s <= decay_start or decay_start >= tot:
        return max_lr_f

    t = float(s - decay_start) / float(tot - decay_start)
    if decay_style == "1-sqrt":
        return min_lr_f + (max_lr_f - min_lr_f) * (1.0 - math.sqrt(t))
    if decay_style == "linear":
        return min_lr_f + (max_lr_f - min_lr_f) * (1.0 - t)
    return min_lr_f + 0.5 * (max_lr_f - min_lr_f) * (1.0 + math.cos(math.pi * t))


def attention(
    q: Var,
    k: Var,
    v: Var,
    *,
    causal: bool | None = None,
    window: int = 0,
    softcap: float = 0.0,
    alibi: bool = False,
    alibi_scale: float = 1.0,
    sink_logit: float | None = None,
    score_mod: object | None = None,
    mask_mod: object | None = None,
    block_mask: object | None = None,
    scale: float | None = None,
) -> Var:
    """Unified 4-D ``(B, H, T, D)`` Blackwell attention op inside ``sleek.autograd``.

    Supports plain causal/GQA attention, sliding window, softcap, ALiBi, attention sinks,
    symbolic ``score_mod`` / ``mask_mod``, and CSR ``BlockMask`` with exact float64 oracle
    backward, ``check_grad``, ``ag.checkpoint`` / ``ag.region``, and single-``CUDAGraph`` GPU lowering.
    """
    from ..dsl._core.base import EmitError, Where
    from ..dsl._core.score_mod import ScoreCond, trace_mask_mod, trace_score_mod
    from ..dsl._oracle.model_oracles import attention_prefill_oracle, attn_bwd_gqa_f64

    if causal is True and (mask_mod is not None or block_mask is not None):
        raise EmitError(
            "E-ATTN-CONFLICT",
            "autograd.attention: combining causal=True with mask_mod or block_mask is ambiguous",
            Where.here(),
            "omit causal (defaults to False with mask_mod/block_mask) or include `k <= q` in mask_mod",
        )
    eff_causal = (False if (mask_mod is not None or block_mask is not None) else True) if causal is None else bool(causal)
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"attention expects 4-D (B, H, T, D) inputs, got {q.shape}, {k.shape}, {v.shape}")
    b, h_q, t, d = q.shape
    bk, h_kv, tkv, dk = k.shape
    if (bk, tkv, dk) != (b, t, d) or v.shape != k.shape or (h_q % h_kv != 0):
        raise ValueError(f"attention shape mismatch: q={q.shape}, k={k.shape}, v={v.shape}")

    traced_sm = trace_score_mod(score_mod) if score_mod is not None else None
    traced_mm = trace_mask_mod(mask_mod) if mask_mod is not None else None
    if traced_mm is None and block_mask is not None and isinstance(getattr(block_mask, "mask_mod", None), ScoreCond):
        traced_mm = block_mask.mask_mod

    builder = _active_trace()
    qn, kn, vn = q.name, k.name, v.name
    eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(d)))
    cap = float(softcap)
    win = int(window)
    alibi_b = bool(alibi)
    alibi_sc = float(alibi_scale)
    sink_v = float(sink_logit) if sink_logit is not None else None
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        o_f64, _lse = attention_prefill_oracle(
            ctx[qn],
            ctx[kn],
            ctx[vn],
            window=win,
            scale=eff_scale,
            causal=eff_causal,
            softcap=cap,
            alibi=alibi_b,
            alibi_scale=alibi_sc,
            sink_logit=sink_v,
            score_mod=traced_sm,
            block_mask=block_mask,
            mask_mod=traced_mm,
        )
        ctx[on][...] = o_f64.astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        dq, dk, dv, _delta = attn_bwd_gqa_f64(
            ctx[qn],
            ctx[kn],
            ctx[vn],
            ctx[douts[0]],
            scale=eff_scale,
            causal=eff_causal,
            window=win,
            softcap=cap,
            alibi=alibi_b,
            alibi_scale=alibi_sc,
            sink_logit=sink_v,
            score_mod=traced_sm,
            block_mask=block_mask,
            mask_mod=traced_mm,
        )
        if dins[0] is not None:
            ctx[dins[0]][...] = dq.astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            ctx[dins[1]][...] = dk.astype(ctx[dins[1]].dtype)
        if dins[2] is not None:
            ctx[dins[2]][...] = dv.astype(ctx[dins[2]].dtype)

    (out,) = builder.emit(
        "attention",
        inputs=(q, k, v),
        out_specs=(("attn_o", q.shape, q.dtype),),
        saved=(qn, kn, vn),
        attrs={
            "causal": eff_causal,
            "window": win,
            "softcap": cap,
            "alibi": alibi_b,
            "alibi_scale": alibi_sc,
            "sink_logit": sink_v,
            "score_mod": traced_sm.to_canonical_json() if traced_sm is not None else None,
            "mask_mod": traced_mm.to_canonical_json() if traced_mm is not None else None,
            "block_mask": block_mask,
            "scale": eff_scale,
        },
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def sum_all(x: Var) -> Var:
    """Reduce all elements to a scalar `(1,)` FP32 tensor."""
    builder = _active_trace()
    xn = x.name
    xsh = x.shape
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        ctx[on][0] = np.sum(ctx[xn].astype(np.float64), dtype=np.float64)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is not None:
            val = float(ctx[douts[0]].reshape(-1)[0])
            ctx[dins[0]][...] = np.full(xsh, val, dtype=ctx[dins[0]].dtype)

    (out,) = builder.emit(
        "sum_all",
        inputs=(x,),
        out_specs=(("sum", (1,), "float32"),),
        saved=(),
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def mean_all(x: Var) -> Var:
    """Mean of all elements to a scalar `(1,)` FP32 tensor."""
    n = 1
    for d in x.shape:
        n *= d
    return scale(sum_all(x), 1.0 / float(n))


def mse_loss(pred: Var, target: Var) -> Var:
    """Mean squared error ``mean((pred - target)^2)``."""
    if pred.shape != target.shape:
        raise ValueError(f"mse_loss: pred shape {pred.shape} != target shape {target.shape}")
    builder = _active_trace()
    pn, tn = pred.name, target.name
    n = float(math.prod(pred.shape))
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        diff = ctx[pn].astype(np.float64) - ctx[tn].astype(np.float64)
        ctx[on][0] = np.mean(diff * diff, dtype=np.float64)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        g = float(ctx[douts[0]].reshape(-1)[0])
        diff = ctx[pn].astype(np.float64) - ctx[tn].astype(np.float64)
        coeff = (2.0 * g) / n
        if dins[0] is not None:
            ctx[dins[0]][...] = (coeff * diff).astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            ctx[dins[1]][...] = (-coeff * diff).astype(ctx[dins[1]].dtype)

    (out,) = builder.emit(
        "mse_loss",
        inputs=(pred, target),
        out_specs=(("mse", (1,), "float32"),),
        saved=(pn, tn),
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def softmax(x: Var, *, axis: int = -1) -> Var:
    """Numerically stable softmax along ``axis`` (default last axis ``-1``) with exact analytical backward."""
    ndim = len(x.shape)
    ax = int(axis) if int(axis) >= 0 else ndim + int(axis)
    if not (0 <= ax < ndim):
        raise ValueError(f"softmax: axis {axis} out of range for shape {x.shape}")
    builder = _active_trace()
    xn = x.name
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        xf = ctx[xn].astype(np.float64)
        mx = np.max(xf, axis=ax, keepdims=True)
        e = np.exp(xf - mx)
        y = e / np.sum(e, axis=ax, keepdims=True)
        ctx[on][...] = y.astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is not None:
            xf = ctx[xn].astype(np.float64)
            mx = np.max(xf, axis=ax, keepdims=True)
            e = np.exp(xf - mx)
            yf = e / np.sum(e, axis=ax, keepdims=True)
            dyf = ctx[douts[0]].astype(np.float64)
            dot = np.sum(dyf * yf, axis=ax, keepdims=True)
            dx = yf * (dyf - dot)
            ctx[dins[0]][...] = dx.astype(ctx[dins[0]].dtype)

    (out,) = builder.emit(
        "softmax",
        inputs=(x,),
        out_specs=(("softmax", x.shape, x.dtype),),
        saved=(xn,),
        attrs={"axis": ax},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def cross_entropy(logits: Var, targets: Var) -> Var:
    """Numerically stable mean cross-entropy loss from raw logits: ``logits: [M, V]``, ``targets: [M]`` (int32/int64)."""
    if logits.ndim != 2 or targets.ndim != 1 or logits.shape[0] != targets.shape[0]:
        raise ValueError(f"cross_entropy expects logits:[M, V] and targets:[M], got {logits.shape} and {targets.shape}")
    if logits._producer_op in ("softmax", "sigmoid"):
        raise ValueError(
            f"cross_entropy expects raw unnormalized logits, not probabilities produced by {logits._producer_op}(); "
            "pass raw logits directly into cross_entropy"
        )
    builder = _active_trace()
    ln, tn = logits.name, targets.name
    m = logits.shape[0]
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        lg = ctx[ln].astype(np.float64)
        tg = ctx[tn].astype(np.int64)
        mx = np.max(lg, axis=-1, keepdims=True)
        lse = mx + np.log(np.sum(np.exp(lg - mx), axis=-1, keepdims=True))
        nll = lse[:, 0] - lg[np.arange(m), tg]
        ctx[on][0] = np.mean(nll, dtype=np.float64)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is None:
            return
        g = float(ctx[douts[0]].reshape(-1)[0]) / float(m)
        lg = ctx[ln].astype(np.float64)
        tg = ctx[tn].astype(np.int64)
        mx = np.max(lg, axis=-1, keepdims=True)
        ex = np.exp(lg - mx)
        probs = ex / np.sum(ex, axis=-1, keepdims=True)
        probs[np.arange(m), tg] -= 1.0
        ctx[dins[0]][...] = (probs * g).astype(ctx[dins[0]].dtype)

    (out,) = builder.emit(
        "cross_entropy",
        inputs=(logits, targets),
        out_specs=(("xent", (1,), "float32"),),
        saved=(ln, tn),
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def linear_cross_entropy(
    hidden: Var,
    weight: Var,
    targets: Var,
    *,
    chunk_size: int | str = "auto",
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    z_loss: float = 0.0,
    softcap: float = 0.0,
    valid_vocab: int | None = None,
    recompute_logits: bool = True,
) -> Var:
    """Fused chunked Linear + Cross-Entropy without materializing ``[M, V]`` logits or ``d_logits``.

    Args:
        hidden: ``[M, D]`` hidden states.
        weight: ``[V, D]`` LM-head projection matrix.
        targets: ``[M]`` ``int32``/``int64`` target class indices (``ignore_index`` rows are masked out).
        chunk_size: Token chunk size ``B_c`` or ``"auto"`` (keeps ``[B_c, V]`` BF16 scratch bounded).
        ignore_index: Target value excluded from loss and gradients (default ``-100``).
        label_smoothing: Label smoothing factor in ``[0, 1)`` (default ``0.0``).
        z_loss: PaLM/Chameleon auxiliary ``z_loss * lse^2`` coefficient (default ``0.0``).
        softcap: Gemma/Grok logit softcapping ``cap * tanh(z / cap)`` when ``> 0`` (default ``0.0``).
        valid_vocab: Optional active vocabulary size ``<= V`` for padded vocabularies (e.g. ``50257`` inside
            ``V_pad=50304``); softmax/LSE/label-smoothing exclude ``[valid_vocab, V)`` and ``d_weight[valid_vocab:]``
            is identically zero. Defaults to ``None`` (full ``V``).
        recompute_logits: When ``True`` (default), recomputes ``[B_c, V]`` logit chunks in backward to
            keep peak scratch bounded to ``[B_c, V]`` BF16. When ``False`` and backward is active,
            retains the ``[M, V]`` BF16 logit slab from forward and overwrites it in-place with
            ``d_logits`` during backward, skipping the backward logit GEMM entirely.
    """
    if hidden.ndim != 2 or weight.ndim != 2 or targets.ndim != 1:
        raise ValueError(
            f"linear_cross_entropy expects hidden:[M, D], weight:[V, D], targets:[M], "
            f"got {hidden.shape}, {weight.shape}, {targets.shape}"
        )
    if hidden.shape[1] != weight.shape[1] or hidden.shape[0] != targets.shape[0]:
        raise ValueError(
            f"linear_cross_entropy shape mismatch: hidden={hidden.shape}, weight={weight.shape}, targets={targets.shape}"
        )
    ls = float(label_smoothing)
    if not (0.0 <= ls < 1.0):
        raise ValueError(f"label_smoothing must be in [0, 1), got {ls}")
    zl = float(z_loss)
    sc = float(softcap)
    if zl < 0.0 or sc < 0.0:
        raise ValueError(f"z_loss and softcap must be >= 0, got z_loss={zl}, softcap={sc}")

    from ._linear_xent import (
        choose_chunk_size,
        linear_cross_entropy_bwd_numpy,
        linear_cross_entropy_fwd_numpy,
    )

    m, v = int(hidden.shape[0]), int(weight.shape[0])
    if valid_vocab is not None:
        if isinstance(valid_vocab, bool) or not isinstance(valid_vocab, (int, np.integer)):
            raise TypeError(f"linear_cross_entropy: valid_vocab must be an int or None, got {type(valid_vocab).__name__}")
        vv = int(valid_vocab)
        if vv <= 0 or vv > v:
            raise ValueError(f"linear_cross_entropy: valid_vocab ({vv}) must be in [1, {v}]")
    else:
        vv = v
    bc = choose_chunk_size(m, v, chunk_size)
    ign = int(ignore_index)
    builder = _active_trace()
    hn, wn, tn = hidden.name, weight.name, targets.name
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        mean_l, _lse, _val, _iv = linear_cross_entropy_fwd_numpy(
            ctx[hn],
            ctx[wn],
            ctx[tn],
            ignore_index=ign,
            label_smoothing=ls,
            z_loss=zl,
            softcap=sc,
            valid_vocab=vv,
        )
        ctx[on][0] = mean_l

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        need_dh = dins[0] is not None
        need_dw = dins[1] is not None
        if not (need_dh or need_dw):
            return
        dl = float(ctx[douts[0]].reshape(-1)[0])
        dh, dw = linear_cross_entropy_bwd_numpy(
            ctx[hn],
            ctx[wn],
            ctx[tn],
            dl,
            ignore_index=ign,
            label_smoothing=ls,
            z_loss=zl,
            softcap=sc,
            valid_vocab=vv,
            need_dh=need_dh,
            need_dw=need_dw,
        )
        if need_dh and dh is not None:
            ctx[dins[0]][...] = dh.astype(ctx[dins[0]].dtype)
        if need_dw and dw is not None:
            ctx[dins[1]][...] = dw.astype(ctx[dins[1]].dtype)

    (out,) = builder.emit(
        "linear_cross_entropy",
        inputs=(hidden, weight, targets),
        out_specs=(("lin_xent", (1,), "float32"),),
        saved=(hn, wn, tn),
        attrs={
            "chunk_size": bc,
            "ignore_index": ign,
            "label_smoothing": ls,
            "z_loss": zl,
            "softcap": sc,
            "valid_vocab": (vv if valid_vocab is not None else None),
            "recompute_logits": bool(recompute_logits),
        },
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def rope_cos_sin(seq_len: int, head_dim: int, *, theta: float = 10000.0) -> tuple[np.ndarray, np.ndarray]:
    """Generate standard FP32 RoPE ``(cos, sin)`` tables of shape ``(seq_len, head_dim // 2)``."""
    t = int(seq_len)
    d = int(head_dim)
    if t <= 0 or d <= 0 or (d % 2) != 0:
        raise ValueError(f"rope_cos_sin requires seq_len > 0 and even head_dim > 0, got {(t, d)}")
    half = d // 2
    inv_freq = 1.0 / (float(theta) ** (np.arange(0, half, dtype=np.float64) * 2.0 / float(d)))
    pos = np.arange(t, dtype=np.float64)
    angles = np.outer(pos, inv_freq)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


from ._gated_ops import geglu, geglu_packed, rms_norm_gated  # noqa: E402, F401
from ._gdn_ops import gated_deltanet_chunk_scan  # noqa: E402, F401
from ._moe_ops import (  # noqa: E402, F401
    grouped_linear,
    moe_load_balance_loss,
    moe_permute,
    moe_router_topk,
    moe_unpermute,
    moe_update_bias_,
)
from ._nvfp4_ops import nvfp4_linear  # noqa: E402, F401
from ._rope_ops import qk_norm_rope, rope  # noqa: E402, F401


def stop_gradient(x: Var) -> Var:
    """Identity in forward pass that stops gradient flow in backward (truncated BPTT, STE, actor-critic).

    Emits ``kind="stop_gradient"`` with ``bwd_numpy=None`` so backward reachability terminates
    cleanly while forward still executes and immediately frees earlier transient slab buffers.
    """
    builder = _active_trace()
    xn = x.name
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        ctx[on][...] = ctx[xn].astype(ctx[on].dtype, copy=False)

    (out,) = builder.emit(
        "stop_gradient",
        inputs=(x,),
        out_specs=(("sg", x.shape, x.dtype),),
        saved=(),
        fwd_numpy=_fwd,
        bwd_numpy=None,
    )
    out_ref.append(out.name)
    return out


def mamba2_ssd_chunk_scan(
    x: Var,
    dt: Var,
    A: Var,
    B: Var,
    C: Var,
    *,
    chunk_size: int = 64,
    D: Var | None = None,
    z: Var | None = None,
    dt_bias: Var | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    initial_states: Var | None = None,
    doc_id: Var | None = None,
    save_intermediates: bool = False,
) -> Var:
    """Differentiable Mamba-2 Structured State Space Duality (SSD) chunked scan inside ``sleek.autograd``.

    Backed by CuTe DSL Layer-2 AOT Blackwell ``sleek.ssm.{mamba2_ssd_chunk_scan, mamba2_ssd_chunk_scan_bwd}``
    on GPU (0 B spills, 0-bit deterministic, static-slab workspaces) and exact ``float64`` unchunked
    sequential recurrence oracle on CPU for tracing & ``check_grad``.

    Optional ``doc_id: int32[B, T]`` isolates packed documents with exact ``0.0`` cross-document
    carry/gradient flow and masks ``doc_id < 0`` padding tokens to ``0.0``. Setting
    ``save_intermediates=True`` retains this op's forward ``SSDWorkspace`` across forward -> backward
    in the static slab plan so backward executes with ``recompute_fwd=False`` (zero forward
    recomputation launches).
    """
    from ..ssm import mamba2_ssd_bwd_reference_f64, mamba2_ssd_reference_f64

    if x.ndim != 4:
        raise ValueError(f"mamba2_ssd_chunk_scan expects x:[B, T, H, P], got {x.shape}")
    b_dim, t_dim, h_dim, p_dim = (int(v) for v in x.shape)
    if dt.shape != (b_dim, t_dim, h_dim):
        raise ValueError(f"mamba2_ssd_chunk_scan expects dt:{(b_dim, t_dim, h_dim)}, got {dt.shape}")
    if A.shape != (h_dim,):
        raise ValueError(f"mamba2_ssd_chunk_scan expects A:{(h_dim,)}, got {A.shape}")
    if B.ndim != 4 or C.ndim != 4 or B.shape[:2] != (b_dim, t_dim) or C.shape != B.shape:
        raise ValueError(f"mamba2_ssd_chunk_scan expects B, C:[B, T, G, N], got B={B.shape}, C={C.shape}")
    g_dim, n_dim = int(B.shape[2]), int(B.shape[3])
    if g_dim <= 0 or n_dim <= 0 or (h_dim % g_dim) != 0:
        raise ValueError(f"mamba2_ssd_chunk_scan requires H ({h_dim}) divisible by G ({g_dim}) and N ({n_dim}) > 0")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, (int, np.integer)) or int(chunk_size) <= 0:
        raise ValueError(f"mamba2_ssd_chunk_scan: chunk_size must be a positive int, got {chunk_size!r}")
    q_dim = int(chunk_size)

    dt_lo, dt_hi = float(dt_limit[0]), float(dt_limit[1])
    if dt_lo > dt_hi:
        raise ValueError(f"mamba2_ssd_chunk_scan: dt_limit lo ({dt_lo}) > hi ({dt_hi})")

    inputs_list: list[Var] = [x, dt, A, B, C]
    idx_D: int | None = None
    idx_z: int | None = None
    idx_dt_bias: int | None = None
    idx_init: int | None = None
    idx_doc_id: int | None = None
    if D is not None:
        if D.shape != (h_dim,):
            raise ValueError(f"mamba2_ssd_chunk_scan expects D:{(h_dim,)}, got {D.shape}")
        idx_D = len(inputs_list)
        inputs_list.append(D)
    if z is not None:
        if z.shape != (b_dim, t_dim, h_dim, p_dim):
            raise ValueError(f"mamba2_ssd_chunk_scan expects z:{(b_dim, t_dim, h_dim, p_dim)}, got {z.shape}")
        idx_z = len(inputs_list)
        inputs_list.append(z)
    if dt_bias is not None:
        if dt_bias.shape != (h_dim,):
            raise ValueError(f"mamba2_ssd_chunk_scan expects dt_bias:{(h_dim,)}, got {dt_bias.shape}")
        idx_dt_bias = len(inputs_list)
        inputs_list.append(dt_bias)
    if initial_states is not None:
        if initial_states.shape != (b_dim, h_dim, p_dim, n_dim):
            raise ValueError(
                f"mamba2_ssd_chunk_scan expects initial_states:{(b_dim, h_dim, p_dim, n_dim)}, "
                f"got {initial_states.shape}"
            )
        idx_init = len(inputs_list)
        inputs_list.append(initial_states)
    if doc_id is not None:
        if doc_id.shape != (b_dim, t_dim):
            raise ValueError(f"mamba2_ssd_chunk_scan expects doc_id:{(b_dim, t_dim)}, got {doc_id.shape}")
        if str(doc_id.dtype) != "int32":
            raise TypeError(f"mamba2_ssd_chunk_scan expects int32 doc_id, got {doc_id.dtype}")
        idx_doc_id = len(inputs_list)
        inputs_list.append(doc_id)

    builder = _active_trace()
    xn, dtn, an, bn, cn = x.name, dt.name, A.name, B.name, C.name
    dn = D.name if D is not None else None
    zn = z.name if z is not None else None
    dbn = dt_bias.name if dt_bias is not None else None
    initn = initial_states.name if initial_states is not None else None
    docn = doc_id.name if doc_id is not None else None
    sp_flag = bool(dt_softplus)
    lim_t = (dt_lo, dt_hi)
    save_inter = bool(save_intermediates)
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        y = mamba2_ssd_reference_f64(
            ctx[xn],
            ctx[dtn],
            ctx[an],
            ctx[bn],
            ctx[cn],
            D=(ctx[dn] if dn is not None else None),
            z=(ctx[zn] if zn is not None else None),
            dt_bias=(ctx[dbn] if dbn is not None else None),
            dt_softplus=sp_flag,
            dt_limit=lim_t,
            initial_states=(ctx[initn] if initn is not None else None),
            doc_id=(ctx[docn] if docn is not None else None),
        )
        ctx[on][...] = y.astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        grads = mamba2_ssd_bwd_reference_f64(
            ctx[douts[0]],
            ctx[xn],
            ctx[dtn],
            ctx[an],
            ctx[bn],
            ctx[cn],
            D=(ctx[dn] if dn is not None else None),
            z=(ctx[zn] if zn is not None else None),
            dt_bias=(ctx[dbn] if dbn is not None else None),
            dt_softplus=sp_flag,
            dt_limit=lim_t,
            initial_states=(ctx[initn] if initn is not None else None),
            doc_id=(ctx[docn] if docn is not None else None),
        )
        slot_keys: list[tuple[int | None, str]] = [
            (0, "dx"),
            (1, "ddt"),
            (2, "dA"),
            (3, "dB"),
            (4, "dC"),
            (idx_D, "dD"),
            (idx_z, "dz"),
            (idx_dt_bias, "ddt_bias"),
            (idx_init, "dinitial_states"),
        ]
        for slot, gkey in slot_keys:
            if slot is not None and slot < len(dins) and dins[slot] is not None:
                gv = grads[gkey]
                assert gv is not None
                ctx[dins[slot]][...] = gv.astype(ctx[dins[slot]].dtype)
        if idx_doc_id is not None and idx_doc_id < len(dins) and dins[idx_doc_id] is not None:
            ctx[dins[idx_doc_id]][...] = 0

    in_tuple = tuple(inputs_list)
    saved_tuple = tuple(v.name for v in in_tuple)
    (out,) = builder.emit(
        "mamba2_ssd_chunk_scan",
        inputs=in_tuple,
        out_specs=(("ssd_y", x.shape, x.dtype),),
        saved=saved_tuple,
        attrs={
            "chunk_size": q_dim,
            "dt_softplus": sp_flag,
            "dt_limit": lim_t,
            "idx_D": idx_D,
            "idx_z": idx_z,
            "idx_dt_bias": idx_dt_bias,
            "idx_init": idx_init,
            "idx_doc_id": idx_doc_id,
            "save_intermediates": save_inter,
        },
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def linear_logprobs(
    hidden: Var,
    weight: Var,
    targets: Var,
    *,
    chunk_size: int | str = "auto",
    ignore_index: int = -100,
    temperature: float = 1.0,
    softcap: float = 0.0,
    return_entropy: bool = False,
) -> Var | tuple[Var, Var]:
    """Fused chunked Linear projection + selected-token log-probs (and optional Shannon entropy).

    Streams token chunks ``B_c`` through a single static ``[B_c, V]`` scratch buffer without ever
    materializing full ``[M, V]`` logits or ``d_logits``. Useful for perplexity scoring, distillation,
    calibration, and custom token-level loss objectives built from log-probabilities and entropy.
    """
    from ._linear_xent import (
        choose_chunk_size,
        linear_logprobs_bwd_numpy,
        linear_logprobs_fwd_numpy,
    )

    if hidden.ndim != 2 or weight.ndim != 2 or targets.ndim != 1:
        raise ValueError(
            f"linear_logprobs expects hidden:[M, D], weight:[V, D], targets:[M], "
            f"got {hidden.shape}, {weight.shape}, {targets.shape}"
        )
    m, d = int(hidden.shape[0]), int(hidden.shape[1])
    v = int(weight.shape[0])
    if int(weight.shape[1]) != d or int(targets.shape[0]) != m:
        raise ValueError(
            f"linear_logprobs shape mismatch: hidden={hidden.shape}, weight={weight.shape}, targets={targets.shape}"
        )
    temp = float(temperature)
    if not (temp > 0.0 and math.isfinite(temp)):
        raise ValueError(f"linear_logprobs: temperature must be finite and > 0, got {temp}")
    sc = float(softcap)
    if sc < 0.0 or not math.isfinite(sc):
        raise ValueError(f"linear_logprobs: softcap must be finite and >= 0, got {sc}")

    bc = choose_chunk_size(m, v, chunk_size)
    ign = int(ignore_index)
    ret_ent = bool(return_entropy)

    builder = _active_trace()
    hn, wn, tn = hidden.name, weight.name, targets.name
    out_refs: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        logp, ent, _lse, _valid = linear_logprobs_fwd_numpy(
            ctx[hn],
            ctx[wn],
            ctx[tn],
            ignore_index=ign,
            temperature=temp,
            softcap=sc,
        )
        ctx[out_refs[0]][...] = logp.astype(ctx[out_refs[0]].dtype)
        if ret_ent:
            ctx[out_refs[1]][...] = ent.astype(ctx[out_refs[1]].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        need_dh = dins[0] is not None
        need_dw = dins[1] is not None
        if not (need_dh or need_dw):
            return
        lp_key = f"d_{out_refs[0]}"
        dlp = ctx[lp_key] if lp_key in douts else None
        dent = None
        if ret_ent:
            ent_key = f"d_{out_refs[1]}"
            if ent_key in douts:
                dent = ctx[ent_key]
        dh, dw = linear_logprobs_bwd_numpy(
            ctx[hn],
            ctx[wn],
            ctx[tn],
            dlp,
            dent,
            ignore_index=ign,
            temperature=temp,
            softcap=sc,
            need_dh=need_dh,
            need_dw=need_dw,
        )
        if need_dh and dh is not None:
            ctx[dins[0]][...] = dh.astype(ctx[dins[0]].dtype)
        if need_dw and dw is not None:
            ctx[dins[1]][...] = dw.astype(ctx[dins[1]].dtype)

    out_specs: tuple[tuple[str, tuple[int, ...], str], ...] = (
        (("lin_logp", (m,), "float32"), ("lin_ent", (m,), "float32"))
        if ret_ent
        else (("lin_logp", (m,), "float32"),)
    )
    outs = builder.emit(
        "linear_logprobs",
        inputs=(hidden, weight, targets),
        out_specs=out_specs,
        saved=(hn, wn, tn),
        saved_output_indices=((1,) if ret_ent else ()),
        attrs={
            "chunk_size": bc,
            "ignore_index": ign,
            "temperature": temp,
            "softcap": sc,
            "return_entropy": ret_ent,
        },
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_refs.extend(o.name for o in outs)
    return (outs[0], outs[1]) if ret_ent else outs[0]


def gated_ema_scan(
    x: Var,
    p: Var,
    *,
    seg_starts: Var | None = None,
    doc_id: Var | None = None,
    count: Var | None = None,
    initial_state: Var | None = None,
) -> Var:
    """Differentiable segmented causal 1st-order gated EMA scan inside ``sleek.autograd``.

    Computes ``h[b, t, d] = (1 - p[b, t, d]) * h_prev[b, t, d] + p[b, t, d] * x[b, t, d]``
    with exact ``p = 0`` / ``p = 1`` semantics, optional segment/document resets, optional
    active length ``count``, and optional ``initial_state``.
    """
    from ..algorithms._ema import (
        _classify_p_shape,
        gated_ema_scan_bwd_reference_f64,
        gated_ema_scan_reference_f64,
    )

    if x.ndim != 3:
        raise ValueError(f"gated_ema_scan expects x:[B, T, D], got {x.shape}")
    b_dim, t_dim, d_dim = (int(v) for v in x.shape)
    _classify_p_shape(tuple(int(v) for v in p.shape), b_dim, t_dim, d_dim, "gated_ema_scan")

    inputs_list: list[Var] = [x, p]
    idx_seg: int | None = None
    idx_doc: int | None = None
    idx_cnt: int | None = None
    idx_init: int | None = None
    if seg_starts is not None:
        if seg_starts.shape != (b_dim, t_dim):
            raise ValueError(f"gated_ema_scan expects seg_starts:{(b_dim, t_dim)}, got {seg_starts.shape}")
        idx_seg = len(inputs_list)
        inputs_list.append(seg_starts)
    if doc_id is not None:
        if doc_id.shape != (b_dim, t_dim):
            raise ValueError(f"gated_ema_scan expects doc_id:{(b_dim, t_dim)}, got {doc_id.shape}")
        idx_doc = len(inputs_list)
        inputs_list.append(doc_id)
    if count is not None:
        if count.shape != (b_dim,):
            raise ValueError(f"gated_ema_scan expects count:{(b_dim,)}, got {count.shape}")
        idx_cnt = len(inputs_list)
        inputs_list.append(count)
    if initial_state is not None:
        if initial_state.shape != (b_dim, d_dim):
            raise ValueError(f"gated_ema_scan expects initial_state:{(b_dim, d_dim)}, got {initial_state.shape}")
        idx_init = len(inputs_list)
        inputs_list.append(initial_state)

    builder = _active_trace()
    xn, pn = x.name, p.name
    segn = seg_starts.name if seg_starts is not None else None
    docn = doc_id.name if doc_id is not None else None
    cntn = count.name if count is not None else None
    initn = initial_state.name if initial_state is not None else None
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        y = gated_ema_scan_reference_f64(
            ctx[xn],
            ctx[pn],
            seg_starts=(ctx[segn] if segn is not None else None),
            doc_id=(ctx[docn] if docn is not None else None),
            count=(ctx[cntn] if cntn is not None else None),
            initial_state=(ctx[initn] if initn is not None else None),
        )
        assert isinstance(y, np.ndarray)
        ctx[on][...] = y.astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        need_dx = dins[0] is not None
        need_dp = dins[1] is not None
        need_dinit = (idx_init is not None) and (idx_init < len(dins)) and (dins[idx_init] is not None)
        if not (need_dx or need_dp or need_dinit):
            return
        dx, dp, d_init = gated_ema_scan_bwd_reference_f64(
            ctx[douts[0]],
            ctx[xn],
            ctx[pn],
            ctx[out_ref[0]],
            seg_starts=(ctx[segn] if segn is not None else None),
            doc_id=(ctx[docn] if docn is not None else None),
            count=(ctx[cntn] if cntn is not None else None),
            initial_state=(ctx[initn] if initn is not None else None),
        )
        if need_dx:
            assert dins[0] is not None
            ctx[dins[0]][...] = dx.astype(ctx[dins[0]].dtype)
        if need_dp:
            assert dins[1] is not None
            ctx[dins[1]][...] = dp.astype(ctx[dins[1]].dtype)
        if need_dinit:
            assert idx_init is not None and dins[idx_init] is not None and d_init is not None
            ctx[dins[idx_init]][...] = d_init.astype(ctx[dins[idx_init]].dtype)

    in_tuple = tuple(inputs_list)
    saved_tuple = tuple(v.name for v in in_tuple)
    (out,) = builder.emit(
        "gated_ema_scan",
        inputs=in_tuple,
        out_specs=(("ema_h", x.shape, x.dtype),),
        saved=saved_tuple,
        saved_output_indices=(0,),
        attrs={
            "idx_seg": idx_seg,
            "idx_doc": idx_doc,
            "idx_cnt": idx_cnt,
            "idx_init": idx_init,
        },
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def causal_conv1d(
    x: Var,
    weight: Var,
    bias: Var | None = None,
    *,
    silu: bool = True,
    doc_id: Var | None = None,
) -> Var:
    """Differentiable channel-last ``[B, T, D]`` causal depthwise 1-D convolution inside ``sleek.autograd``.

    Supports ``weight: [D, K]`` (``K in {2, 3, 4}``), optional ``bias: [D]``, optional fused SiLU,
    and optional ``doc_id: int32[B, T]`` document boundary isolation.
    """
    from ..ssm._conv1d import causal_conv1d_bwd_reference_f64, causal_conv1d_reference_f64

    if x.ndim != 3:
        raise ValueError(f"causal_conv1d expects x:[B, T, D], got {x.shape}")
    if weight.ndim != 2:
        raise ValueError(f"causal_conv1d expects weight:[D, K], got {weight.shape}")
    b_dim, t_dim, d_dim = (int(v) for v in x.shape)
    dw_dim, k_dim = (int(v) for v in weight.shape)
    if dw_dim != d_dim:
        raise ValueError(f"causal_conv1d weight channels ({dw_dim}) != x channels ({d_dim})")
    if k_dim not in (2, 3, 4):
        raise ValueError(f"causal_conv1d expects kernel_size K in (2, 3, 4), got {k_dim}")

    inputs_list: list[Var] = [x, weight]
    idx_bias: int | None = None
    idx_doc: int | None = None
    if bias is not None:
        if bias.shape != (d_dim,):
            raise ValueError(f"causal_conv1d expects bias:{(d_dim,)}, got {bias.shape}")
        idx_bias = len(inputs_list)
        inputs_list.append(bias)
    if doc_id is not None:
        if doc_id.shape != (b_dim, t_dim):
            raise ValueError(f"causal_conv1d expects doc_id:{(b_dim, t_dim)}, got {doc_id.shape}")
        idx_doc = len(inputs_list)
        inputs_list.append(doc_id)

    builder = _active_trace()
    xn, wn = x.name, weight.name
    bn = bias.name if bias is not None else None
    docn = doc_id.name if doc_id is not None else None
    silu_f = bool(silu)
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        y = causal_conv1d_reference_f64(
            ctx[xn],
            ctx[wn],
            (ctx[bn] if bn is not None else None),
            silu=silu_f,
            doc_id=(ctx[docn] if docn is not None else None),
        )
        ctx[on][...] = y.astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        need_dx = dins[0] is not None
        need_dw = dins[1] is not None
        need_db = (idx_bias is not None) and (idx_bias < len(dins)) and (dins[idx_bias] is not None)
        if not (need_dx or need_dw or need_db):
            return
        grads = causal_conv1d_bwd_reference_f64(
            ctx[douts[0]],
            ctx[xn],
            ctx[wn],
            (ctx[bn] if bn is not None else None),
            silu=silu_f,
            doc_id=(ctx[docn] if docn is not None else None),
        )
        if need_dx:
            assert dins[0] is not None and grads["dx"] is not None
            ctx[dins[0]][...] = grads["dx"].astype(ctx[dins[0]].dtype)
        if need_dw:
            assert dins[1] is not None and grads["dw"] is not None
            ctx[dins[1]][...] = grads["dw"].astype(ctx[dins[1]].dtype)
        if need_db:
            assert idx_bias is not None and dins[idx_bias] is not None and grads["dbias"] is not None
            ctx[dins[idx_bias]][...] = grads["dbias"].astype(ctx[dins[idx_bias]].dtype)

    in_tuple = tuple(inputs_list)
    saved_tuple = tuple(v.name for v in in_tuple)
    (out,) = builder.emit(
        "causal_conv1d",
        inputs=in_tuple,
        out_specs=(("conv1d_y", x.shape, x.dtype),),
        saved=saved_tuple,
        attrs={"silu": silu_f, "idx_bias": idx_bias, "idx_doc": idx_doc},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def gather_rows(x: Var, positions: Var, *, count: Var | None = None) -> Var:
    """Batched ragged row gather ``[B, L, D] -> [B, M_cap, D]`` with deterministic atomic-free scatter backward."""
    from ..algorithms._segment import gather_rows_batched_numpy, scatter_rows_batched_numpy

    if x.ndim != 3:
        raise ValueError(f"gather_rows expects x:[B, L, D], got {x.shape}")
    if positions.ndim != 2:
        raise ValueError(f"gather_rows expects positions:[B, M_cap], got {positions.shape}")
    b_dim, l_dim, d_dim = (int(v) for v in x.shape)
    if int(positions.shape[0]) != b_dim:
        raise ValueError(f"gather_rows batch mismatch: x={x.shape}, positions={positions.shape}")
    m_cap = int(positions.shape[1])

    inputs_list: list[Var] = [x, positions]
    idx_cnt: int | None = None
    if count is not None:
        if count.shape != (b_dim,):
            raise ValueError(f"gather_rows expects count:{(b_dim,)}, got {count.shape}")
        idx_cnt = len(inputs_list)
        inputs_list.append(count)

    builder = _active_trace()
    xn, posn = x.name, positions.name
    cntn = count.name if count is not None else None
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        cnt_arr = ctx[cntn] if cntn is not None else np.full((b_dim,), m_cap, dtype=np.int32)
        y = gather_rows_batched_numpy(ctx[xn].astype(np.float64), ctx[posn], cnt_arr)
        ctx[on][...] = y.astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is None:
            return
        cnt_arr = ctx[cntn] if cntn is not None else np.full((b_dim,), m_cap, dtype=np.int32)
        dx = scatter_rows_batched_numpy(
            ctx[douts[0]].astype(np.float64),
            ctx[posn],
            cnt_arr,
            l_dim,
            zero_dst=True,
            accumulate=False,
        )
        ctx[dins[0]][...] = dx.astype(ctx[dins[0]].dtype)

    saved_tuple: tuple[str, ...] = (posn,) if cntn is None else (posn, cntn)
    (out,) = builder.emit(
        "gather_rows",
        inputs=tuple(inputs_list),
        out_specs=(("gather_rows", (b_dim, m_cap, d_dim), x.dtype),),
        saved=saved_tuple,
        attrs={"idx_cnt": idx_cnt},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def segment_broadcast(
    src: Var,
    chunk_idx: Var,
    chunk_starts: Var,
    chunk_ends: Var,
    *,
    chunk_counts: Var | None = None,
) -> Var:
    """Broadcast segment features ``[B, M_cap, D] -> [B, L, D]`` with deterministic atomic-free segment-sum backward."""
    from ..algorithms._segment import segment_broadcast_numpy, segment_reduce_add_numpy

    if src.ndim != 3:
        raise ValueError(f"segment_broadcast expects src:[B, M_cap, D], got {src.shape}")
    if chunk_idx.ndim != 2:
        raise ValueError(f"segment_broadcast expects chunk_idx:[B, L], got {chunk_idx.shape}")
    b_dim, m_cap, d_dim = (int(v) for v in src.shape)
    if int(chunk_idx.shape[0]) != b_dim:
        raise ValueError(f"segment_broadcast batch mismatch: src={src.shape}, chunk_idx={chunk_idx.shape}")
    l_dim = int(chunk_idx.shape[1])
    if chunk_starts.shape != (b_dim, m_cap) or chunk_ends.shape != (b_dim, m_cap):
        raise ValueError(
            f"segment_broadcast expects chunk_starts/chunk_ends:{(b_dim, m_cap)}, "
            f"got {chunk_starts.shape} and {chunk_ends.shape}"
        )

    inputs_list: list[Var] = [src, chunk_idx, chunk_starts, chunk_ends]
    idx_cnt: int | None = None
    if chunk_counts is not None:
        if chunk_counts.shape != (b_dim,):
            raise ValueError(f"segment_broadcast expects chunk_counts:{(b_dim,)}, got {chunk_counts.shape}")
        idx_cnt = len(inputs_list)
        inputs_list.append(chunk_counts)

    builder = _active_trace()
    srcn, idxn, csn, cen = src.name, chunk_idx.name, chunk_starts.name, chunk_ends.name
    cntn = chunk_counts.name if chunk_counts is not None else None
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        y = segment_broadcast_numpy(ctx[srcn].astype(np.float64), ctx[idxn])
        ctx[on][...] = y.astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is None:
            return
        cc_arr = ctx[cntn] if cntn is not None else np.full((b_dim,), m_cap, dtype=np.int32)
        dsrc = segment_reduce_add_numpy(
            ctx[douts[0]].astype(np.float64),
            ctx[csn],
            ctx[cen],
            cc_arr,
        )
        ctx[dins[0]][...] = dsrc.astype(ctx[dins[0]].dtype)

    saved_tuple: tuple[str, ...] = (csn, cen) if cntn is None else (csn, cen, cntn)
    (out,) = builder.emit(
        "segment_broadcast",
        inputs=tuple(inputs_list),
        out_specs=(("seg_bcast", (b_dim, l_dim, d_dim), src.dtype),),
        saved=saved_tuple,
        attrs={"idx_cnt": idx_cnt},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def pad_channels(x: Var, out_dim: int) -> Var:
    """Zero-pad the last axis of ``x`` from ``D_in`` to ``out_dim >= D_in`` (adjoint of ``slice_channels``)."""
    if x.ndim < 2:
        raise ValueError(f"pad_channels expects x.ndim >= 2, got shape {x.shape}")
    if isinstance(out_dim, bool) or not isinstance(out_dim, (int, np.integer)):
        raise TypeError(f"pad_channels: out_dim must be an integer, got {type(out_dim).__name__}")
    d_in = int(x.shape[-1])
    d_out = int(out_dim)
    if d_out < d_in:
        raise ValueError(f"pad_channels expects out_dim ({d_out}) >= x.shape[-1] ({d_in})")

    out_shape = (*x.shape[:-1], d_out)
    builder = _active_trace()
    xn = x.name
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        ctx[on].fill(0.0)
        ctx[on][..., :d_in] = ctx[xn].astype(ctx[on].dtype, copy=False)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is not None:
            ctx[dins[0]][...] = ctx[douts[0]][..., :d_in].astype(ctx[dins[0]].dtype, copy=False)

    (out,) = builder.emit(
        "pad_channels",
        inputs=(x,),
        out_specs=(("pad_ch", out_shape, x.dtype),),
        saved=(),
        attrs={"out_dim": d_out},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def slice_channels(x: Var, out_dim: int) -> Var:
    """Slice the last axis of ``x`` to ``0 < out_dim <= D_in`` (adjoint of ``pad_channels``)."""
    if x.ndim < 2:
        raise ValueError(f"slice_channels expects x.ndim >= 2, got shape {x.shape}")
    if isinstance(out_dim, bool) or not isinstance(out_dim, (int, np.integer)):
        raise TypeError(f"slice_channels: out_dim must be an integer, got {type(out_dim).__name__}")
    d_in = int(x.shape[-1])
    d_out = int(out_dim)
    if d_out <= 0 or d_out > d_in:
        raise ValueError(f"slice_channels expects 0 < out_dim ({d_out}) <= x.shape[-1] ({d_in})")

    out_shape = (*x.shape[:-1], d_out)
    builder = _active_trace()
    xn = x.name
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        ctx[on][...] = ctx[xn][..., :d_out].astype(ctx[on].dtype, copy=False)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is not None:
            ctx[dins[0]].fill(0.0)
            ctx[dins[0]][..., :d_out] = ctx[douts[0]].astype(ctx[dins[0]].dtype, copy=False)

    (out,) = builder.emit(
        "slice_channels",
        inputs=(x,),
        out_specs=(("slice_ch", out_shape, x.dtype),),
        saved=(),
        attrs={"out_dim": d_out},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def l2_normalize(x: Var, *, eps: float = 1e-6) -> Var:
    """Last-axis L2 normalization ``x / sqrt(sum(x^2, axis=-1, keepdims=True) + eps)`` for ``ndim >= 2``."""
    if x.ndim < 2:
        raise ValueError(f"l2_normalize expects x.ndim >= 2, got shape {x.shape}")
    eps_f = float(eps)
    if eps_f < 0.0 or not math.isfinite(eps_f):
        raise ValueError(f"l2_normalize: eps must be finite and >= 0, got {eps}")

    builder = _active_trace()
    xn = x.name
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        xv = ctx[xn].astype(np.float64)
        inv_n = 1.0 / np.sqrt(np.sum(xv * xv, axis=-1, keepdims=True) + eps_f)
        ctx[on][...] = (xv * inv_n).astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is None:
            return
        xv = ctx[xn].astype(np.float64)
        dy = ctx[douts[0]].astype(np.float64)
        inv_n = 1.0 / np.sqrt(np.sum(xv * xv, axis=-1, keepdims=True) + eps_f)
        y = xv * inv_n
        dot = np.sum(dy * y, axis=-1, keepdims=True)
        dx = inv_n * (dy - y * dot)
        ctx[dins[0]][...] = dx.astype(ctx[dins[0]].dtype)

    (out,) = builder.emit(
        "l2_normalize",
        inputs=(x,),
        out_specs=(("l2_norm", x.shape, x.dtype),),
        saved=(xn,),
        attrs={"eps": eps_f},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def causal_shift(x: Var, *, doc_id: Var | None = None) -> Var:
    """Lag-1 causal right shift along axis ``-2`` for ``x: [B, T, D]`` with optional ``doc_id: int32[B, T]``."""
    if x.ndim != 3:
        raise ValueError(f"causal_shift expects x:[B, T, D], got {x.shape}")
    b_dim, t_dim, _d_dim = (int(v) for v in x.shape)
    if doc_id is not None and doc_id.shape != (b_dim, t_dim):
        raise ValueError(f"causal_shift expects doc_id:{(b_dim, t_dim)}, got {doc_id.shape}")

    builder = _active_trace()
    xn = x.name
    docn = doc_id.name if doc_id is not None else None
    inputs_t: tuple[Var, ...] = (x,) if doc_id is None else (x, doc_id)
    saved_t: tuple[str, ...] = () if docn is None else (docn,)
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        xv = ctx[xn].astype(np.float64)
        y = np.zeros_like(xv)
        if t_dim > 1:
            if docn is not None:
                doc = ctx[docn].astype(np.int64)
                valid = (doc[:, 1:] >= 0) & (doc[:, :-1] == doc[:, 1:])
                y[:, 1:, :] = np.where(valid[:, :, None], xv[:, :-1, :], 0.0)
            else:
                y[:, 1:, :] = xv[:, :-1, :]
        ctx[on][...] = y.astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is None:
            return
        dy = ctx[douts[0]].astype(np.float64)
        dx = np.zeros_like(dy)
        if t_dim > 1:
            if docn is not None:
                doc = ctx[docn].astype(np.int64)
                valid = (doc[:, 1:] >= 0) & (doc[:, :-1] == doc[:, 1:])
                dx[:, :-1, :] = np.where(valid[:, :, None], dy[:, 1:, :], 0.0)
            else:
                dx[:, :-1, :] = dy[:, 1:, :]
        ctx[dins[0]][...] = dx.astype(ctx[dins[0]].dtype)

    (out,) = builder.emit(
        "causal_shift",
        inputs=inputs_t,
        out_specs=(("cshift", x.shape, x.dtype),),
        saved=saved_t,
        attrs={"has_doc_id": doc_id is not None},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def _reduce_last_op(kind: str, x: Var, *, keepdim: bool, scale_fac: float) -> Var:
    kd = bool(keepdim)
    if x.ndim < 2 and not kd:
        raise ValueError(
            f"{kind}: keepdim=False requires x.ndim >= 2, got shape {x.shape} "
            "(use sum_all/mean_all or keepdim=True for 1-D tensors)"
        )
    out_shape = (*x.shape[:-1], 1) if kd else x.shape[:-1]
    x_shape = x.shape
    fac = float(scale_fac)
    builder = _active_trace()
    xn = x.name
    out_ref: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        on = out_ref[0]
        xv = ctx[xn].astype(np.float64)
        res = np.sum(xv, axis=-1, keepdims=kd) * fac
        ctx[on][...] = res.astype(ctx[on].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is None:
            return
        dy = ctx[douts[0]].astype(np.float64)
        dy_exp = dy if kd else dy[..., None]
        dx = np.broadcast_to(dy_exp * fac, x_shape)
        ctx[dins[0]][...] = dx.astype(ctx[dins[0]].dtype)

    (out,) = builder.emit(
        kind,
        inputs=(x,),
        out_specs=((kind, out_shape, x.dtype),),
        saved=(),
        attrs={"keepdim": kd},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_ref.append(out.name)
    return out


def sum_last(x: Var, *, keepdim: bool = False) -> Var:
    """Sum over the last axis ``[..., D] -> [...]`` (or ``[..., 1]`` when ``keepdim=True``)."""
    return _reduce_last_op("sum_last", x, keepdim=keepdim, scale_fac=1.0)


def mean_last(x: Var, *, keepdim: bool = False) -> Var:
    """Mean over the last axis ``[..., D] -> [...]`` (or ``[..., 1]`` when ``keepdim=True``)."""
    return _reduce_last_op("mean_last", x, keepdim=keepdim, scale_fac=1.0 / float(int(x.shape[-1])))


__all__ = [
    "add",
    "add_layer_norm",
    "add_rms_norm",
    "attention",
    "cast",
    "causal_conv1d",
    "causal_shift",
    "cosine_lr",
    "cross_entropy",
    "div",
    "embedding",
    "exp",
    "gated_deltanet_chunk_scan",
    "gated_ema_scan",
    "gather_rows",
    "gelu",
    "l2_normalize",
    "layer_norm",
    "linear",
    "linear_cross_entropy",
    "linear_logprobs",
    "log",
    "mamba2_ssd_chunk_scan",
    "matmul",
    "mean_all",
    "mean_last",
    "mse_loss",
    "mul",
    "mxfp8_linear",
    "neg",
    "nvfp4_linear",
    "pad_channels",
    "prepare_embedding_segments",
    "qkv_split_transpose",
    "relu",
    "relu2",
    "reshape",
    "rms_norm",
    "rope",
    "rope_cos_sin",
    "scale",
    "segment_broadcast",
    "sigmoid",
    "silu",
    "slice_channels",
    "softmax",
    "stop_gradient",
    "sub",
    "sum_all",
    "sum_last",
    "swiglu",
    "swiglu_packed",
    "tanh",
    "transpose",
    "wsd_lr",
]
