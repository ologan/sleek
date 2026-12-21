# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Cached Sleek ``@kernel`` builders for ``sleek.autograd`` GPU lowering."""
import math
from typing import Any

from .._compile import compile as _sleek_compile


def _sleek_dt(dt_name: str):
    import sleek

    table = {
        "bfloat16": sleek.bfloat16,
        "float16": sleek.float16,
        "float32": sleek.float32,
        "int32": sleek.int32,
        "int64": sleek.int64,
        "uint8": sleek.uint8,
    }
    return table[dt_name]


def _dsl_type(dt_name: str):
    from ..dsl import BF16, F16, F32, I32, I64

    if dt_name == "bfloat16":
        return BF16
    if dt_name == "float16":
        return F16
    if dt_name == "float32":
        return F32
    if dt_name == "int32":
        return I32
    if dt_name == "int64":
        return I64
    raise TypeError(f"sleek.autograd GPU backend: unsupported tensor dtype {dt_name!r}")


def _to_2d(t):
    """Zero-copy 2-D view for Sleek map/row kernels (returns ``(rows, cols)`` view)."""
    if t.dim() == 2:
        return t
    if t.dim() == 1:
        return t.view(1, int(t.shape[0]))
    return t.view(int(math.prod(t.shape[:-1])), int(t.shape[-1]))


class _KernelCache:
    """Per-target cache of compiled Sleek `@kernel` handles for autograd primitives."""

    def __init__(self, target: str | None, allow_spill: bool) -> None:
        self.target = target
        self.allow_spill = allow_spill
        self._cache: dict[tuple[Any, ...], Any] = {}

    def get_or_compile(self, key: tuple[Any, ...], build_prog):
        if key not in self._cache:
            prog = build_prog()
            self._cache[key] = _sleek_compile(prog, target=self.target, allow_spill=self.allow_spill)
        return self._cache[key]


def _make_map_binary(cache: _KernelCache, op: str, dt_a: str, dt_b: str, dt_out: str, m: int, n: int):
    narrow = (n % 4) != 0

    def _build():
        from ..dsl import dims, dt, f32, kernel, round_to

        M, N = dims(M=m, N=n)
        TA, TB, TO = _dsl_type(dt_a), _dsl_type(dt_b), _dsl_type(dt_out)
        pins = [({"elems_per_thread": 1}, "narrow width")] if narrow else ()

        @kernel(name=f"ag_{op}_{dt_a}_{dt_b}_{dt_out}{'_s1' if narrow else ''}", pins=pins)
        def fn(a: TA[M, N], b: TB[M, N]):
            av = f32(a)
            bv = f32(b)
            if op == "add":
                r = av + bv
            elif op == "sub":
                r = av - bv
            elif op == "mul":
                r = av * bv
            elif op == "div":
                r = av / bv
            else:
                raise ValueError(op)
            if dt_out == "bfloat16":
                return {"y": TO(round_to(r, dt.bf16))}
            if dt_out == "float16":
                return {"y": TO(round_to(r, dt.f16))}
            return {"y": TO(r)}

        return fn

    return cache.get_or_compile(("map2", op, dt_a, dt_b, dt_out, narrow), _build)


def _make_cast_2d(cache: _KernelCache, dt_in: str, dt_out: str, m: int, n: int):
    narrow = (n % 4) != 0

    def _build():
        from ..dsl import dims, dt, f32, kernel, round_to

        M, N = dims(M=m, N=n)
        TI, TO = _dsl_type(dt_in), _dsl_type(dt_out)
        pins = [({"elems_per_thread": 1}, "narrow width")] if narrow else ()

        @kernel(name=f"ag_cast_{dt_in}_{dt_out}{'_s1' if narrow else ''}", pins=pins)
        def fn(x: TI[M, N]):
            r = f32(x)
            if dt_out == "bfloat16":
                return {"y": TO(round_to(r, dt.bf16))}
            if dt_out == "float16":
                return {"y": TO(round_to(r, dt.f16))}
            return {"y": TO(r)}

        return fn

    return cache.get_or_compile(("cast2d", dt_in, dt_out, narrow), _build)


def _make_unary_fwd(cache: _KernelCache, op: str, dt_in: str, dt_out: str, m: int, n: int, factor: float = 1.0):
    narrow = (n % 4) != 0

    def _build():
        from ..dsl import dims, dt, ex, f32, gelu, kernel, relu, relu2, round_to, sigmoid, silu

        M, N = dims(M=m, N=n)
        TI, TO = _dsl_type(dt_in), _dsl_type(dt_out)
        pins = [({"elems_per_thread": 1}, "narrow width")] if narrow else ()

        @kernel(name=f"ag_{op}_fwd_{dt_in}_{dt_out}{'_s1' if narrow else ''}", pins=pins)
        def fn(x: TI[M, N]):
            v = f32(x)
            if op == "relu":
                r = relu(v)
            elif op == "relu2":
                r = relu2(v)
            elif op == "silu":
                r = silu(v)
            elif op == "gelu":
                r = gelu(v)
            elif op == "sigmoid":
                r = sigmoid(v)
            elif op == "tanh":
                r = ex.tanh(v)
            elif op == "exp":
                r = ex.exp(v)
            elif op == "log":
                r = ex.log(v)
            elif op == "scale":
                r = v * float(factor)
            elif op == "neg":
                r = -v
            else:
                raise NotImplementedError(f"GPU unary fwd not implemented for {op!r}")
            if dt_out == "bfloat16":
                return {"y": TO(round_to(r, dt.bf16))}
            if dt_out == "float16":
                return {"y": TO(round_to(r, dt.f16))}
            return {"y": TO(r)}

        return fn

    return cache.get_or_compile(("u_fwd", op, dt_in, dt_out, round(factor, 9), narrow), _build)


def _make_unary_bwd(cache: _KernelCache, op: str, dt_x: str, dt_dy: str, dt_dx: str, m: int, n: int, factor: float = 1.0):
    narrow = (n % 4) != 0

    def _build():
        from ..dsl import dgelu, dims, drelu_sq, dsilu, dt, dtanh, ex, f32, kernel, round_to, sigmoid

        M, N = dims(M=m, N=n)
        TX, TDY, TDX = _dsl_type(dt_x), _dsl_type(dt_dy), _dsl_type(dt_dx)
        pins = [({"elems_per_thread": 1}, "narrow width")] if narrow else ()

        @kernel(name=f"ag_{op}_bwd_{dt_x}_{dt_dy}_{dt_dx}{'_s1' if narrow else ''}", pins=pins)
        def fn(x: TX[M, N], dy: TDY[M, N]):
            xv = f32(x)
            gv = f32(dy)
            if op == "relu":
                r = ex.where(xv > 0.0, gv, 0.0)
            elif op == "relu2":
                r, _ = drelu_sq(gv, xv)
            elif op == "silu":
                r, _ = dsilu(gv, xv)
            elif op == "gelu":
                r = dgelu(gv, xv)
            elif op == "sigmoid":
                s = sigmoid(xv)
                r = gv * s * (1.0 - s)
            elif op == "tanh":
                r, _ = dtanh(gv, xv)
            elif op == "exp":
                r = gv * ex.exp(xv)
            elif op == "log":
                r = gv / xv
            elif op == "scale":
                r = gv * float(factor)
            else:
                raise NotImplementedError(f"GPU unary bwd not implemented for {op!r}")
            if dt_dx == "bfloat16":
                return {"dx": TDX(round_to(r, dt.bf16))}
            return {"dx": TDX(r)}

        return fn

    return cache.get_or_compile(("u_bwd", op, dt_x, dt_dy, dt_dx, round(factor, 9), narrow), _build)


def _make_sum_row_1d(cache: _KernelCache, dt_in: str, cols: int, scale_fac: float = 1.0):
    """Reduce a 1-row 2-D view ``(1, cols)`` to a scalar ``(1,)`` FP32 tensor (exact GPU sum/mean)."""
    def _build():
        from ..dsl import F32, dims, ex, f32, kernel

        R, C = dims(R=1, C=cols)
        TI = _dsl_type(dt_in)
        fac = float(scale_fac)

        @kernel(name=f"ag_rowsum1d_{dt_in}_{cols}")
        def fn(x: TI[R, C]):
            s = ex.sum(f32(x)) * fac
            return {"y": F32(s)}

        return fn

    return cache.get_or_compile(("rowsum1d", dt_in, cols, round(scale_fac, 12)), _build)


def _make_broadcast_scalar(cache: _KernelCache, dt_out: str, m: int, n: int):
    """Broadcast a 1-element FP32 device scalar ``s`` across ``dx[M, N]`` (graph-safe ``sum_all`` backward)."""
    narrow = (n % 4) != 0

    def _build():
        from ..dsl import F32, dims, dt, ex, f32, kernel, round_to

        M, N = dims(M=m, N=n)
        TO = _dsl_type(dt_out)
        pins = [({"elems_per_thread": 1}, "narrow width")] if narrow else ()

        @kernel(name=f"ag_bcast_scalar_{dt_out}{'_s1' if narrow else ''}", inplace={"dx": "ref"}, pins=pins)
        def fn(ref: TO[M, N], s: F32.device_scalar):
            rv = f32(ref)
            r = ex.where(rv == rv, s, s)
            if dt_out == "bfloat16":
                return {"dx": TO(round_to(r, dt.bf16))}
            if dt_out == "float16":
                return {"dx": TO(round_to(r, dt.f16))}
            return {"dx": TO(r)}

        return fn

    return cache.get_or_compile(("bcast_scalar", dt_out, narrow), _build)


def _make_xent_fwd(
    cache: _KernelCache,
    dt_logits: str,
    dt_targets: str,
    m: int,
    v: int,
    *,
    save_lse: bool = True,
):
    """Fused Blackwell row-kernel computing exact per-row NLL ``lse - x[target]`` (and optional cached ``lse``)."""
    keep_cols = v <= 512

    def _build():
        from ..dsl import F32, dims, ex, f32, kernel

        M, V = dims(M=m, V=v)
        TL, TT = _dsl_type(dt_logits), _dsl_type(dt_targets)
        pins = [({"row.cols": v}, "register-kept vocab")] if keep_cols else ()
        tag = f"{v if keep_cols else 'dyn'}{'_lse' if save_lse else ''}"

        if save_lse:

            @kernel(name=f"ag_xent_fwd_{dt_logits}_{dt_targets}_{tag}", pins=pins)
            def fn(logits: TL[M, V], targets: TT[M]):
                x = f32(logits)
                mx = ex.max(x)
                e = ex.exp(x - mx)
                s = ex.sum(e)
                lse = ex.log(s) + mx
                nll = lse - ex.at(logits, targets)
                return {"row_loss": F32(nll), "lse": F32(lse)}

            return fn

        @kernel(name=f"ag_xent_fwd_{dt_logits}_{dt_targets}_{tag}", pins=pins)
        def fn_nolse(logits: TL[M, V], targets: TT[M]):
            x = f32(logits)
            mx = ex.max(x)
            e = ex.exp(x - mx)
            s = ex.sum(e)
            nll = ex.log(s) + mx - ex.at(logits, targets)
            return {"row_loss": F32(nll)}

        return fn_nolse

    return cache.get_or_compile(("xent_fwd", dt_logits, dt_targets, v if keep_cols else 0, save_lse), _build)


def _make_xent_bwd(
    cache: _KernelCache,
    dt_logits: str,
    dt_targets: str,
    dt_dx: str,
    m: int,
    v: int,
    *,
    use_saved_lse: bool = True,
):
    """Fused Blackwell cross-entropy backward: zero-reduction single-pass ``map`` when ``lse`` is cached."""
    if use_saved_lse:
        narrow = (v % 4) != 0

        def _build_lse():
            from ..dsl import F32, dims, dt, ex, f32, kernel, round_to

            M, V = dims(M=m, V=v)
            TL, TT, TDX = _dsl_type(dt_logits), _dsl_type(dt_targets), _dsl_type(dt_dx)
            pins = [({"elems_per_thread": 1}, "narrow vocab")] if narrow else ()

            @kernel(name=f"ag_xent_bwd_lse_{dt_logits}_{dt_targets}_{dt_dx}{'_s1' if narrow else ''}", pins=pins)
            def fn(logits: TL[M, V], targets: TT[M], lse: F32[M], d_loss: F32.device_scalar, inv_m: F32.scalar):
                p = ex.exp(f32(logits) - f32(lse))
                is_t = ex.where(ex.column() == targets, 1.0, 0.0)
                dx = (p - is_t) * (d_loss * inv_m)
                if dt_dx == "bfloat16":
                    return {"dx": TDX(round_to(dx, dt.bf16))}
                if dt_dx == "float16":
                    return {"dx": TDX(round_to(dx, dt.f16))}
                return {"dx": TDX(dx)}

            return fn

        return cache.get_or_compile(("xent_bwd_lse", dt_logits, dt_targets, dt_dx, narrow), _build_lse)

    keep_cols = v <= 512

    def _build():
        from ..dsl import F32, dims, dt, ex, f32, kernel, round_to

        M, V = dims(M=m, V=v)
        TL, TT, TDX = _dsl_type(dt_logits), _dsl_type(dt_targets), _dsl_type(dt_dx)
        pins = [({"row.cols": v}, "register-kept vocab")] if keep_cols else ()

        @kernel(name=f"ag_xent_bwd_{dt_logits}_{dt_targets}_{dt_dx}_{v if keep_cols else 'dyn'}", pins=pins)
        def fn(logits: TL[M, V], targets: TT[M], d_loss: F32.device_scalar, inv_m: F32.scalar):
            x = f32(logits)
            mx = ex.max(x)
            e = ex.exp(x - mx)
            s = ex.sum(e)
            p = e / s
            is_t = ex.where(ex.column() == targets, 1.0, 0.0)
            dx = (p - is_t) * (d_loss * inv_m)
            if dt_dx == "bfloat16":
                return {"dx": TDX(round_to(dx, dt.bf16))}
            if dt_dx == "float16":
                return {"dx": TDX(round_to(dx, dt.f16))}
            return {"dx": TDX(dx)}

        return fn

    return cache.get_or_compile(("xent_bwd", dt_logits, dt_targets, dt_dx, v if keep_cols else 0), _build)


def _make_softmax_fwd(cache: _KernelCache, dt_x: str, dt_out: str, m: int, n: int):
    """Fused Blackwell row-kernel computing numerically stable ``softmax(x, axis=-1)``."""
    keep_cols = n <= 512

    def _build():
        from ..dsl import dims, dt, ex, f32, kernel, round_to

        M, N = dims(M=m, N=n)
        TX, TO = _dsl_type(dt_x), _dsl_type(dt_out)
        pins = [({"row.cols": n}, "register-kept softmax")] if keep_cols else ()

        @kernel(name=f"ag_softmax_fwd_{dt_x}_{dt_out}_{n if keep_cols else 'dyn'}", pins=pins)
        def fn(x: TX[M, N]):
            xf = f32(x)
            mx = ex.max(xf)
            e = ex.exp(xf - mx)
            y = e / ex.sum(e)
            if dt_out == "bfloat16":
                return {"y": TO(round_to(y, dt.bf16))}
            if dt_out == "float16":
                return {"y": TO(round_to(y, dt.f16))}
            return {"y": TO(y)}

        return fn

    return cache.get_or_compile(("softmax_fwd", dt_x, dt_out, n if keep_cols else 0), _build)


def _make_softmax_bwd(cache: _KernelCache, dt_y: str, dt_dy: str, dt_dx: str, m: int, n: int):
    """Fused Blackwell row-kernel computing ``dx = y * (dy - sum(dy * y))``."""
    keep_cols = n <= 512

    def _build():
        from ..dsl import dims, dt, ex, f32, kernel, round_to

        M, N = dims(M=m, N=n)
        TY, TDY, TDX = _dsl_type(dt_y), _dsl_type(dt_dy), _dsl_type(dt_dx)
        pins = [({"row.cols": n}, "register-kept softmax bwd")] if keep_cols else ()

        @kernel(name=f"ag_softmax_bwd_{dt_y}_{dt_dy}_{dt_dx}_{n if keep_cols else 'dyn'}", pins=pins)
        def fn(y: TY[M, N], dy: TDY[M, N]):
            yf = f32(y)
            dyf = f32(dy)
            dot = ex.sum(dyf * yf)
            dx = yf * (dyf - dot)
            if dt_dx == "bfloat16":
                return {"dx": TDX(round_to(dx, dt.bf16))}
            if dt_dx == "float16":
                return {"dx": TDX(round_to(dx, dt.f16))}
            return {"dx": TDX(dx)}

        return fn

    return cache.get_or_compile(("softmax_bwd", dt_y, dt_dy, dt_dx, n if keep_cols else 0), _build)


def _make_swiglu_fwd(cache: _KernelCache, dt_g: str, dt_u: str, dt_out: str, m: int, n: int):
    def _build():
        from ..dsl import dims, dt, f32, kernel, round_to, swiglu

        M, N = dims(M=m, N=n)
        TG, TU, TO = _dsl_type(dt_g), _dsl_type(dt_u), _dsl_type(dt_out)

        @kernel(name=f"ag_swiglu_fwd_{dt_g}_{dt_out}")
        def fn(gate: TG[M, N], up: TU[M, N]):
            r = swiglu(f32(gate), f32(up))
            if dt_out == "bfloat16":
                return {"y": TO(round_to(r, dt.bf16))}
            return {"y": TO(r)}

        return fn

    return cache.get_or_compile(("swiglu_fwd", dt_g, dt_u, dt_out), _build)


def _make_swiglu_bwd(cache: _KernelCache, dt_g: str, dt_u: str, dt_dy: str, dt_dg: str, dt_du: str, m: int, n: int):
    def _build():
        from ..dsl import dims, dswiglu, dt, f32, kernel, round_to

        M, N = dims(M=m, N=n)
        TG, TU, TDY = _dsl_type(dt_g), _dsl_type(dt_u), _dsl_type(dt_dy)
        TDG, TDU = _dsl_type(dt_dg), _dsl_type(dt_du)

        @kernel(name=f"ag_swiglu_bwd_{dt_g}_{dt_dy}")
        def fn(gate: TG[M, N], up: TU[M, N], dy: TDY[M, N]):
            dg, du = dswiglu(f32(dy), f32(gate), f32(up))
            dg_r = round_to(dg, dt.bf16) if dt_dg == "bfloat16" else dg
            du_r = round_to(du, dt.bf16) if dt_du == "bfloat16" else du
            return {"dg": TDG(dg_r), "du": TDU(du_r)}

        return fn

    return cache.get_or_compile(("swiglu_bwd", dt_g, dt_u, dt_dy, dt_dg, dt_du), _build)


def _make_rmsnorm_fwd(
    cache: _KernelCache,
    dt_x: str,
    dt_w: str,
    dt_out: str,
    m: int,
    d: int,
    eps: float,
    *,
    save_rstd: bool = True,
):
    keep_cols = d <= 512

    def _build():
        from ..dsl import F32, dims, dt, ex, f32, kernel, round_to

        M, D = dims(M=m, D=d)
        TX, TW, TO = _dsl_type(dt_x), _dsl_type(dt_w), _dsl_type(dt_out)
        inv_d = 1.0 / float(d)
        eps_f = float(eps)
        pins = [({"row.cols": d}, "register-kept rmsnorm")] if keep_cols else ()
        tag = f"{d if keep_cols else f'dyn{d}'}{'_rstd' if save_rstd else ''}"

        if save_rstd:

            @kernel(name=f"ag_rmsnorm_fwd_{dt_x}_{dt_out}_{tag}", pins=pins)
            def fn_rstd(x: TX[M, D], w: TW[D]):
                xv = f32(x)
                ms = ex.sum(xv * xv, axis=-1, keepdims=True) * inv_d
                rstd = ex.rsqrt(ms + eps_f)
                yv = xv * rstd * f32(w)
                if dt_out == "bfloat16":
                    yr = round_to(yv, dt.bf16)
                    return {"y": TO(yr), "rstd": F32(rstd)}
                return {"y": TO(yv), "rstd": F32(rstd)}

            return fn_rstd

        @kernel(name=f"ag_rmsnorm_fwd_{dt_x}_{dt_out}_{tag}", pins=pins)
        def fn(x: TX[M, D], w: TW[D]):
            xv = f32(x)
            ms = ex.sum(xv * xv, axis=-1, keepdims=True) * inv_d
            y = xv * ex.rsqrt(ms + eps_f) * f32(w)
            if dt_out == "bfloat16":
                return {"y": TO(round_to(y, dt.bf16))}
            return {"y": TO(y)}

        return fn

    return cache.get_or_compile(("rmsnorm_fwd", dt_x, dt_w, dt_out, d, round(eps, 12), save_rstd), _build)


def _make_rmsnorm_dx(
    cache: _KernelCache,
    dt_x: str,
    dt_w: str,
    dt_dy: str,
    dt_dx: str | None,
    m: int,
    d: int,
    eps: float,
    *,
    need_dg_row: bool = False,
    use_saved_rstd: bool = True,
):
    keep_cols = d <= 512

    def _build():
        from ..dsl import F32, dims, dt, ex, f32, kernel, round_to

        M, D = dims(M=m, D=d)
        TX, TW, TDY = _dsl_type(dt_x), _dsl_type(dt_w), _dsl_type(dt_dy)
        inv_d = 1.0 / float(d)
        eps_f = float(eps)
        pins = [({"row.cols": d}, "register-kept rmsnorm bwd")] if keep_cols else ()
        tag = f"{d if keep_cols else f'dyn{d}'}"

        if use_saved_rstd:
            if dt_dx is not None and need_dg_row:
                TDX = _dsl_type(dt_dx)

                @kernel(name=f"ag_rmsnorm_dxdg_rs_{dt_x}_{dt_dy}_{dt_dx}_{tag}", pins=pins)
                def fn_both_rs(x: TX[M, D], w: TW[D], dy: TDY[M, D], rstd: F32[M]):
                    xv = f32(x)
                    rs = f32(rstd)
                    xh = xv * rs
                    dyv = f32(dy)
                    dyw = dyv * f32(w)
                    dot = ex.sum(dyw * xh, axis=-1, keepdims=True) * inv_d
                    dx = rs * (dyw - xh * dot)
                    dgr = dyv * xh
                    if dt_dx == "bfloat16":
                        dxr = round_to(dx, dt.bf16)
                        return {"dx": TDX(dxr), "dg_row": F32(dgr)}
                    return {"dx": TDX(dx), "dg_row": F32(dgr)}

                return fn_both_rs

            if need_dg_row:
                narrow = (d % 4) != 0
                mpins = [({"elems_per_thread": 1}, "narrow width")] if narrow else ()

                @kernel(name=f"ag_rmsnorm_dgrow_rs_{dt_x}_{dt_dy}{'_s1' if narrow else ''}", pins=mpins)
                def fn_dg_rs(x: TX[M, D], dy: TDY[M, D], rstd: F32[M]):
                    dgr = f32(dy) * f32(x) * f32(rstd)
                    return {"dg_row": F32(dgr)}

                return fn_dg_rs

            TDX = _dsl_type(dt_dx or "float32")

            @kernel(name=f"ag_rmsnorm_dx_rs_{dt_x}_{dt_dy}_{dt_dx}_{tag}", pins=pins)
            def fn_dx_rs(x: TX[M, D], w: TW[D], dy: TDY[M, D], rstd: F32[M]):
                xv = f32(x)
                rs = f32(rstd)
                xh = xv * rs
                dyw = f32(dy) * f32(w)
                dot = ex.sum(dyw * xh, axis=-1, keepdims=True) * inv_d
                dx = rs * (dyw - xh * dot)
                if dt_dx == "bfloat16":
                    return {"dx": TDX(round_to(dx, dt.bf16))}
                return {"dx": TDX(dx)}

            return fn_dx_rs

        if dt_dx is not None and need_dg_row:
            TDX = _dsl_type(dt_dx)

            @kernel(name=f"ag_rmsnorm_dxdg_{dt_x}_{dt_dy}_{dt_dx}_{tag}", pins=pins)
            def fn_both(x: TX[M, D], w: TW[D], dy: TDY[M, D]):
                xv = f32(x)
                rstd = ex.rsqrt(ex.sum(xv * xv, axis=-1, keepdims=True) * inv_d + eps_f)
                xh = xv * rstd
                dyv = f32(dy)
                dyw = dyv * f32(w)
                dot = ex.sum(dyw * xh, axis=-1, keepdims=True) * inv_d
                dx = rstd * (dyw - xh * dot)
                dgr = dyv * xh
                if dt_dx == "bfloat16":
                    dxr = round_to(dx, dt.bf16)
                    return {"dx": TDX(dxr), "dg_row": F32(dgr)}
                return {"dx": TDX(dx), "dg_row": F32(dgr)}

            return fn_both

        if need_dg_row:

            @kernel(name=f"ag_rmsnorm_dgrow_{dt_x}_{dt_dy}_{tag}", pins=pins)
            def fn_dg(x: TX[M, D], dy: TDY[M, D]):
                xv = f32(x)
                rstd = ex.rsqrt(ex.sum(xv * xv, axis=-1, keepdims=True) * inv_d + eps_f)
                return {"dg_row": F32(f32(dy) * xv * rstd)}

            return fn_dg

        TDX = _dsl_type(dt_dx or "float32")

        @kernel(name=f"ag_rmsnorm_dx_{dt_x}_{dt_dy}_{dt_dx}_{tag}", pins=pins)
        def fn_dx(x: TX[M, D], w: TW[D], dy: TDY[M, D]):
            xv = f32(x)
            rstd = ex.rsqrt(ex.sum(xv * xv, axis=-1, keepdims=True) * inv_d + eps_f)
            xh = xv * rstd
            dyw = f32(dy) * f32(w)
            dot = ex.sum(dyw * xh, axis=-1, keepdims=True) * inv_d
            dx = rstd * (dyw - xh * dot)
            if dt_dx == "bfloat16":
                return {"dx": TDX(round_to(dx, dt.bf16))}
            return {"dx": TDX(dx)}

        return fn_dx

    return cache.get_or_compile(
        ("rmsnorm_dx", dt_x, dt_w, dt_dy, dt_dx, d, round(eps, 12), need_dg_row, use_saved_rstd),
        _build,
    )


def _make_add_rmsnorm_fwd(
    cache: _KernelCache,
    dt_x: str,
    dt_res: str,
    dt_w: str,
    dt_out: str,
    m: int,
    d: int,
    eps: float,
    *,
    save_rstd: bool = True,
):
    """Single-pass fused ``h = x + res; y = rms_norm(h, w)`` returning ``(y, h[, rstd])``."""
    keep_cols = d <= 512

    def _build():
        from ..dsl import F32, dims, dt, ex, f32, kernel, round_to

        M, D = dims(M=m, D=d)
        TX, TR, TW, TO = _dsl_type(dt_x), _dsl_type(dt_res), _dsl_type(dt_w), _dsl_type(dt_out)
        inv_d = 1.0 / float(d)
        eps_f = float(eps)
        pins = [({"row.cols": d}, "register-kept add_rmsnorm")] if keep_cols else ()
        tag = f"{d if keep_cols else f'dyn{d}'}{'_rstd' if save_rstd else ''}"

        if save_rstd:

            @kernel(name=f"ag_add_rmsnorm_fwd_{dt_x}_{dt_res}_{dt_out}_{tag}", pins=pins)
            def fn_rs(x: TX[M, D], res: TR[M, D], w: TW[D]):
                hv = f32(x) + f32(res)
                ms = ex.sum(hv * hv, axis=-1, keepdims=True) * inv_d
                rstd = ex.rsqrt(ms + eps_f)
                yv = hv * rstd * f32(w)
                if dt_out == "bfloat16":
                    yr = round_to(yv, dt.bf16)
                    hr = round_to(hv, dt.bf16)
                    return {"y": TO(yr), "h": TO(hr), "rstd": F32(rstd)}
                return {"y": TO(yv), "h": TO(hv), "rstd": F32(rstd)}

            return fn_rs

        @kernel(name=f"ag_add_rmsnorm_fwd_{dt_x}_{dt_res}_{dt_out}_{tag}", pins=pins)
        def fn_no(x: TX[M, D], res: TR[M, D], w: TW[D]):
            hv = f32(x) + f32(res)
            ms = ex.sum(hv * hv, axis=-1, keepdims=True) * inv_d
            yv = hv * ex.rsqrt(ms + eps_f) * f32(w)
            if dt_out == "bfloat16":
                yr = round_to(yv, dt.bf16)
                hr = round_to(hv, dt.bf16)
                return {"y": TO(yr), "h": TO(hr)}
            return {"y": TO(yv), "h": TO(hv)}

        return fn_no

    return cache.get_or_compile(("add_rmsnorm_fwd", dt_x, dt_res, dt_w, dt_out, d, round(eps, 12), save_rstd), _build)


def _make_add_rmsnorm_bwd_fused(
    cache: _KernelCache,
    dt_h: str,
    dt_w: str,
    dt_dy: str,
    dt_dh_in: str,
    dt_dx: str,
    m: int,
    d: int,
    eps: float,
    *,
    need_dg_row: bool,
    use_saved_rstd: bool = True,
):
    """Single-pass fused ``dh_out = rmsnorm_dx(h, w, dy) + dh_in`` (+ optional ``dg_row``)."""
    keep_cols = d <= 512

    def _build():
        from ..dsl import F32, dims, dt, ex, f32, kernel, round_to

        M, D = dims(M=m, D=d)
        TH, TW, TDY, TDH, TDX = (
            _dsl_type(dt_h),
            _dsl_type(dt_w),
            _dsl_type(dt_dy),
            _dsl_type(dt_dh_in),
            _dsl_type(dt_dx),
        )
        inv_d = 1.0 / float(d)
        eps_f = float(eps)
        pins = [({"row.cols": d}, "register-kept add_rmsnorm bwd")] if keep_cols else ()
        tag = f"{d if keep_cols else f'dyn{d}'}"

        if use_saved_rstd:
            if need_dg_row:

                @kernel(name=f"ag_add_rms_bwd_rs_dg_{dt_h}_{dt_dy}_{dt_dx}_{tag}", pins=pins)
                def fn_rs_dg(h: TH[M, D], w: TW[D], dy: TDY[M, D], dh_in: TDH[M, D], rstd: F32[M]):
                    hv = f32(h)
                    rs = f32(rstd)
                    xh = hv * rs
                    dyv = f32(dy)
                    dyw = dyv * f32(w)
                    dot = ex.sum(dyw * xh, axis=-1, keepdims=True) * inv_d
                    dh_out = rs * (dyw - xh * dot) + f32(dh_in)
                    dgr = dyv * xh
                    if dt_dx == "bfloat16":
                        dhr = round_to(dh_out, dt.bf16)
                        return {"dx": TDX(dhr), "dg_row": F32(dgr)}
                    return {"dx": TDX(dh_out), "dg_row": F32(dgr)}

                return fn_rs_dg

            @kernel(name=f"ag_add_rms_bwd_rs_{dt_h}_{dt_dy}_{dt_dx}_{tag}", pins=pins)
            def fn_rs(h: TH[M, D], w: TW[D], dy: TDY[M, D], dh_in: TDH[M, D], rstd: F32[M]):
                hv = f32(h)
                rs = f32(rstd)
                xh = hv * rs
                dyw = f32(dy) * f32(w)
                dot = ex.sum(dyw * xh, axis=-1, keepdims=True) * inv_d
                dh_out = rs * (dyw - xh * dot) + f32(dh_in)
                if dt_dx == "bfloat16":
                    return {"dx": TDX(round_to(dh_out, dt.bf16))}
                return {"dx": TDX(dh_out)}

            return fn_rs

        if need_dg_row:

            @kernel(name=f"ag_add_rms_bwd_dg_{dt_h}_{dt_dy}_{dt_dx}_{tag}", pins=pins)
            def fn_dg(h: TH[M, D], w: TW[D], dy: TDY[M, D], dh_in: TDH[M, D]):
                hv = f32(h)
                rs = ex.rsqrt(ex.sum(hv * hv, axis=-1, keepdims=True) * inv_d + eps_f)
                xh = hv * rs
                dyv = f32(dy)
                dyw = dyv * f32(w)
                dot = ex.sum(dyw * xh, axis=-1, keepdims=True) * inv_d
                dh_out = rs * (dyw - xh * dot) + f32(dh_in)
                dgr = dyv * xh
                if dt_dx == "bfloat16":
                    dhr = round_to(dh_out, dt.bf16)
                    return {"dx": TDX(dhr), "dg_row": F32(dgr)}
                return {"dx": TDX(dh_out), "dg_row": F32(dgr)}

            return fn_dg

        @kernel(name=f"ag_add_rms_bwd_{dt_h}_{dt_dy}_{dt_dx}_{tag}", pins=pins)
        def fn_plain(h: TH[M, D], w: TW[D], dy: TDY[M, D], dh_in: TDH[M, D]):
            hv = f32(h)
            rs = ex.rsqrt(ex.sum(hv * hv, axis=-1, keepdims=True) * inv_d + eps_f)
            xh = hv * rs
            dyw = f32(dy) * f32(w)
            dot = ex.sum(dyw * xh, axis=-1, keepdims=True) * inv_d
            dh_out = rs * (dyw - xh * dot) + f32(dh_in)
            if dt_dx == "bfloat16":
                return {"dx": TDX(round_to(dh_out, dt.bf16))}
            return {"dx": TDX(dh_out)}

        return fn_plain

    return cache.get_or_compile(
        ("add_rmsnorm_bwd", dt_h, dt_w, dt_dy, dt_dh_in, dt_dx, d, round(eps, 12), need_dg_row, use_saved_rstd),
        _build,
    )


def _make_layernorm_fwd(
    cache: _KernelCache,
    dt_x: str,
    dt_w: str,
    dt_b: str | None,
    dt_out: str,
    m: int,
    d: int,
    eps: float,
    *,
    save_stats: bool = True,
):
    keep_cols = d <= 512

    def _build():
        from ..dsl import F32, dims, dt, ex, f32, kernel, round_to

        M, D = dims(M=m, D=d)
        TX, TW, TO = _dsl_type(dt_x), _dsl_type(dt_w), _dsl_type(dt_out)
        pins = [({"row.cols": d}, "register-kept layernorm")] if keep_cols else ()
        eps_f = float(eps)
        tag = f"{d if keep_cols else 'dyn'}{'_st' if save_stats else ''}"

        if dt_b is not None:
            TB = _dsl_type(dt_b)
            if save_stats:

                @kernel(name=f"ag_ln_fwd_b_{dt_x}_{dt_w}_{dt_b}_{dt_out}_{tag}", pins=pins)
                def fn_bs(x: TX[M, D], w: TW[D], b: TB[D]):
                    xv = f32(x)
                    mu = ex.mean(xv)
                    xc = xv - mu
                    var = ex.mean(xc * xc)
                    rstd = ex.rsqrt(var + eps_f)
                    r = xc * rstd * f32(w) + f32(b)
                    if dt_out == "bfloat16":
                        yr = round_to(r, dt.bf16)
                        return {"y": TO(yr), "mean": F32(mu), "rstd": F32(rstd)}
                    return {"y": TO(r), "mean": F32(mu), "rstd": F32(rstd)}

                return fn_bs

            @kernel(name=f"ag_ln_fwd_b_{dt_x}_{dt_w}_{dt_b}_{dt_out}_{tag}", pins=pins)
            def fn_b(x: TX[M, D], w: TW[D], b: TB[D]):
                xv = f32(x)
                mu = ex.mean(xv)
                xc = xv - mu
                var = ex.mean(xc * xc)
                rstd = ex.rsqrt(var + eps_f)
                r = xc * rstd * f32(w) + f32(b)
                if dt_out == "bfloat16":
                    return {"y": TO(round_to(r, dt.bf16))}
                return {"y": TO(r)}

            return fn_b

        if save_stats:

            @kernel(name=f"ag_ln_fwd_{dt_x}_{dt_w}_{dt_out}_{tag}", pins=pins)
            def fn_s(x: TX[M, D], w: TW[D]):
                xv = f32(x)
                mu = ex.mean(xv)
                xc = xv - mu
                var = ex.mean(xc * xc)
                rstd = ex.rsqrt(var + eps_f)
                r = xc * rstd * f32(w)
                if dt_out == "bfloat16":
                    yr = round_to(r, dt.bf16)
                    return {"y": TO(yr), "mean": F32(mu), "rstd": F32(rstd)}
                return {"y": TO(r), "mean": F32(mu), "rstd": F32(rstd)}

            return fn_s

        @kernel(name=f"ag_ln_fwd_{dt_x}_{dt_w}_{dt_out}_{tag}", pins=pins)
        def fn(x: TX[M, D], w: TW[D]):
            xv = f32(x)
            mu = ex.mean(xv)
            xc = xv - mu
            var = ex.mean(xc * xc)
            rstd = ex.rsqrt(var + eps_f)
            r = xc * rstd * f32(w)
            if dt_out == "bfloat16":
                return {"y": TO(round_to(r, dt.bf16))}
            return {"y": TO(r)}

        return fn

    return cache.get_or_compile(
        ("ln_fwd", dt_x, dt_w, dt_b, dt_out, d if keep_cols else 0, round(eps, 12), save_stats),
        _build,
    )


def _make_layernorm_bwd_row(
    cache: _KernelCache,
    dt_x: str,
    dt_w: str,
    dt_dy: str,
    dt_dx: str | None,
    m: int,
    d: int,
    eps: float,
    *,
    need_dw_row: bool,
    use_saved_stats: bool = True,
):
    keep_cols = d <= 512

    def _build():
        from ..dsl import F32, dims, dt, ex, f32, kernel, round_to

        M, D = dims(M=m, D=d)
        TX, TW, TDY = _dsl_type(dt_x), _dsl_type(dt_w), _dsl_type(dt_dy)
        pins = [({"row.cols": d}, "register-kept layernorm bwd")] if keep_cols else ()
        eps_f = float(eps)
        tag = f"{d if keep_cols else 'dyn'}"

        if use_saved_stats:
            if dt_dx is not None and need_dw_row:
                TDX = _dsl_type(dt_dx)

                @kernel(name=f"ag_ln_bwd_both_st_{dt_x}_{dt_w}_{dt_dy}_{dt_dx}_{tag}", pins=pins)
                def fn_s_both(x: TX[M, D], w: TW[D], dy: TDY[M, D], mean: F32[M], rstd: F32[M]):
                    xv = f32(x)
                    wv = f32(w)
                    dv = f32(dy)
                    rs = f32(rstd)
                    xhat = (xv - f32(mean)) * rs
                    g = dv * wv
                    c1 = ex.mean(g)
                    c2 = ex.mean(g * xhat)
                    dx_v = rs * (g - c1 - xhat * c2)
                    dw_r = dv * xhat
                    if dt_dx == "bfloat16":
                        dxr = round_to(dx_v, dt.bf16)
                        return {"dx": TDX(dxr), "dw_row": F32(dw_r)}
                    return {"dx": TDX(dx_v), "dw_row": F32(dw_r)}

                return fn_s_both

            if dt_dx is not None:
                TDX = _dsl_type(dt_dx)

                @kernel(name=f"ag_ln_bwd_dx_st_{dt_x}_{dt_w}_{dt_dy}_{dt_dx}_{tag}", pins=pins)
                def fn_s_dx(x: TX[M, D], w: TW[D], dy: TDY[M, D], mean: F32[M], rstd: F32[M]):
                    xv = f32(x)
                    wv = f32(w)
                    dv = f32(dy)
                    rs = f32(rstd)
                    xhat = (xv - f32(mean)) * rs
                    g = dv * wv
                    c1 = ex.mean(g)
                    c2 = ex.mean(g * xhat)
                    dx_v = rs * (g - c1 - xhat * c2)
                    if dt_dx == "bfloat16":
                        return {"dx": TDX(round_to(dx_v, dt.bf16))}
                    return {"dx": TDX(dx_v)}

                return fn_s_dx

            narrow = (d % 4) != 0
            mpins = [({"elems_per_thread": 1}, "narrow width")] if narrow else ()

            @kernel(name=f"ag_ln_bwd_dw_st_{dt_x}_{dt_dy}{'_s1' if narrow else ''}", pins=mpins)
            def fn_s_dw(x: TX[M, D], dy: TDY[M, D], mean: F32[M], rstd: F32[M]):
                dw_r = f32(dy) * (f32(x) - f32(mean)) * f32(rstd)
                return {"dw_row": F32(dw_r)}

            return fn_s_dw

        if dt_dx is not None and need_dw_row:
            TDX = _dsl_type(dt_dx)

            @kernel(name=f"ag_ln_bwd_both_{dt_x}_{dt_w}_{dt_dy}_{dt_dx}_{tag}", pins=pins)
            def fn(x: TX[M, D], w: TW[D], dy: TDY[M, D]):
                xv = f32(x)
                wv = f32(w)
                dv = f32(dy)
                mu = ex.mean(xv)
                xc = xv - mu
                var = ex.mean(xc * xc)
                rstd = ex.rsqrt(var + eps_f)
                xhat = xc * rstd
                g = dv * wv
                c1 = ex.mean(g)
                c2 = ex.mean(g * xhat)
                dx_v = rstd * (g - c1 - xhat * c2)
                dw_r = dv * xhat
                if dt_dx == "bfloat16":
                    dxr = round_to(dx_v, dt.bf16)
                    return {"dx": TDX(dxr), "dw_row": F32(dw_r)}
                return {"dx": TDX(dx_v), "dw_row": F32(dw_r)}

        elif dt_dx is not None:
            TDX = _dsl_type(dt_dx)

            @kernel(name=f"ag_ln_bwd_dx_{dt_x}_{dt_w}_{dt_dy}_{dt_dx}_{tag}", pins=pins)
            def fn(x: TX[M, D], w: TW[D], dy: TDY[M, D]):
                xv = f32(x)
                wv = f32(w)
                dv = f32(dy)
                mu = ex.mean(xv)
                xc = xv - mu
                var = ex.mean(xc * xc)
                rstd = ex.rsqrt(var + eps_f)
                xhat = xc * rstd
                g = dv * wv
                c1 = ex.mean(g)
                c2 = ex.mean(g * xhat)
                dx_v = rstd * (g - c1 - xhat * c2)
                if dt_dx == "bfloat16":
                    return {"dx": TDX(round_to(dx_v, dt.bf16))}
                return {"dx": TDX(dx_v)}

        else:

            @kernel(name=f"ag_ln_bwd_dw_{dt_x}_{dt_dy}_{tag}", pins=pins)
            def fn(x: TX[M, D], dy: TDY[M, D]):
                xv = f32(x)
                dv = f32(dy)
                mu = ex.mean(xv)
                xc = xv - mu
                var = ex.mean(xc * xc)
                rstd = ex.rsqrt(var + eps_f)
                dw_r = dv * (xc * rstd)
                return {"dw_row": F32(dw_r)}

        return fn

    return cache.get_or_compile(
        ("ln_bwd_row", dt_x, dt_w, dt_dy, dt_dx, d if keep_cols else 0, round(eps, 12), need_dw_row, use_saved_stats),
        _build,
    )


def _make_embed_fwd(cache: _KernelCache, dt_table: str, dt_ids: str, v: int, m: int, d: int):
    narrow = (d % 4) != 0

    def _build():
        from ..dsl import dims, dt, f32, kernel, round_to

        V, M, D = dims(V=v, M=m, D=d)
        TT, TI = _dsl_type(dt_table), _dsl_type(dt_ids)
        pins = [({"elems_per_thread": 1}, "narrow width")] if narrow else ()

        @kernel(name=f"ag_embed_fwd_{dt_table}_{dt_ids}{'_s1' if narrow else ''}", pins=pins)
        def fn(table: TT[V, D].by("ids"), ids: TI[M]):
            r = f32(table)
            if dt_table == "bfloat16":
                return {"y": TT(round_to(r, dt.bf16))}
            if dt_table == "float16":
                return {"y": TT(round_to(r, dt.f16))}
            return {"y": TT(r)}

        return fn

    return cache.get_or_compile(("embed_fwd", dt_table, dt_ids, narrow), _build)


def _make_embed_bwd(cache: _KernelCache, dt_dy: str, dt_out: str, v: int, m: int, d: int):
    narrow = (d % 4) != 0

    def _build():
        from ..dsl import I32, dims, dt, ex, kernel, round_to

        M, V, V1, D = dims(M=m, V=v, V1=v + 1, D=d)
        TDY, TO = _dsl_type(dt_dy), _dsl_type(dt_out)
        pins = [({"elems_per_thread": 1}, "narrow width")] if narrow else ()

        @kernel(name=f"ag_embed_bwd_{dt_dy}_{dt_out}{'_s1' if narrow else ''}", pins=pins)
        def fn(dy: TDY[M, D].segments("offsets", "pos", rows=V), offsets: I32[V1], pos: I32[M]):
            r = ex.segsum(dy)
            if dt_out == "bfloat16":
                return {"d_table": TO(round_to(r, dt.bf16))}
            return {"d_table": TO(r)}

        return fn

    return cache.get_or_compile(("embed_bwd", dt_dy, dt_out, narrow), _build)


def _make_colsum_2d(cache: _KernelCache, dt_in: str, dt_out: str, m: int, n: int):
    def _build():
        from ..dsl import F32, dims, f32, kernel

        M, N = dims(M=m, N=n)
        TI = _dsl_type(dt_in)

        @kernel(
            name=f"ag_colsum_{dt_in}_{dt_out}_n{n}",
            pins=[({"row.cols": n}, "static row width for column sum")],
        )
        def fn(x: TI[M, N]):
            return {"s": F32.colsum(f32(x))}

        return fn

    return cache.get_or_compile(("colsum", dt_in, dt_out, n), _build)


def _make_div_bwd_db(cache: _KernelCache, dt_dy: str, dt_a: str, dt_b: str, dt_out: str, m: int, n: int):
    def _build():
        from ..dsl import dims, dt, f32, kernel, round_to

        M, N = dims(M=m, N=n)
        TDY, TA, TB, TO = _dsl_type(dt_dy), _dsl_type(dt_a), _dsl_type(dt_b), _dsl_type(dt_out)

        @kernel(name=f"ag_div_bwd_db_{dt_dy}_{dt_a}_{dt_b}_{dt_out}")
        def fn(dy: TDY[M, N], a: TA[M, N], b: TB[M, N]):
            bv = f32(b)
            r = (-f32(dy) * f32(a)) / (bv * bv)
            if dt_out == "bfloat16":
                return {"db": TO(round_to(r, dt.bf16))}
            return {"db": TO(r)}

        return fn

    return cache.get_or_compile(("div_bwd_db", dt_dy, dt_a, dt_b, dt_out), _build)


def _make_mse_bwd(cache: _KernelCache, dt_p: str, dt_t: str, dt_out: str, m: int, n: int):
    def _build():
        from ..dsl import dims, f32, kernel

        M, N = dims(M=m, N=n)
        TP, TT, TO = _dsl_type(dt_p), _dsl_type(dt_t), _dsl_type(dt_out)
        coeff = 2.0 / float(m * n)

        @kernel(name=f"ag_mse_bwd_{dt_p}_{dt_out}")
        def fn(p_in: TP[M, N], t_in: TT[M, N]):
            return {"dp": TO((f32(p_in) - f32(t_in)) * coeff)}

        return fn

    return cache.get_or_compile(("mse_bwd", dt_p, dt_t, dt_out, m * n), _build)


def _make_bf16_gemm(
    cache: _KernelCache,
    name_tag: str,
    dt_out: str,
    a_major: str,
    b_major: str,
    m: int,
    n: int,
    k: int,
    dt_bias: str | None = None,
):
    def _build():
        from ..dsl import BF16, F32, dims, dt, f32, kernel, round_to

        M, N, K = dims(M=m, N=n, K=k)
        TA = BF16[M, K] if a_major == "K" else BF16[M, K].major(M)
        TB = BF16[N, K] if b_major == "K" else BF16[N, K].major(N)

        if dt_bias is not None:
            TBIAS = _dsl_type(dt_bias)

            @kernel(name=f"ag_gemm_{name_tag}_{a_major}{b_major}_bias_{dt_bias}_{dt_out}")
            def fn_b(a: TA, b: TB, bias: TBIAS[N]):
                acc = a @ b.T + f32(bias)
                if dt_out == "bfloat16":
                    return {"c": BF16(round_to(acc, dt.bf16))}
                return {"c": F32(acc)}

            return fn_b

        @kernel(name=f"ag_gemm_{name_tag}_{a_major}{b_major}_{dt_out}")
        def fn(a: TA, b: TB):
            acc = a @ b.T
            if dt_out == "bfloat16":
                return {"c": BF16(round_to(acc, dt.bf16))}
            return {"c": F32(acc)}

        return fn

    return cache.get_or_compile(("gemm", a_major, b_major, dt_out, dt_bias), _build)


def _make_rope_kernel(cache: _KernelCache, dt_x: str, dt_out: str, m: int, c: int):
    """Compile Sleek DSL standalone RoPE kernel for ``x: [M, C]`` + FP32 ``cos, sin: [T, H]``."""
    def _build():
        from ..dsl import dims, ex, kernel

        M, C = dims(M=m, C=c)
        TX = _dsl_type(dt_x)
        TO = _dsl_type(dt_out)

        @kernel(name=f"ag_rope_{dt_x}_{dt_out}")
        def fn(x: TX[M, C]):
            return {"out": TO(ex.rope(x))}

        return fn

    return cache.get_or_compile(("rope", dt_x, dt_out), _build)


def _make_accum_add_kernel(
    cache: dict[tuple[Any, ...], Any],
    dt_g: str,
    narrow: bool,
    *,
    target: str | None,
    allow_spill: bool,
):
    """In-place FP32 gradient accumulation ``acc_out = acc + f32(g)``."""
    key = ("accum_add", dt_g, narrow)
    if key in cache:
        return cache[key]
    from .._compile import compile as _sleek_compile
    from ..dsl import F32, dims, f32, kernel

    M, N = dims(M=1, N=1 if narrow else 4)
    TG = _dsl_type(dt_g)
    pins = [({"elems_per_thread": 1}, "narrow width")] if narrow else ()

    @kernel(
        name=f"ag_accum_add_{dt_g}{'_s1' if narrow else ''}",
        inplace={"acc_out": "acc"},
        pins=pins,
    )
    def fn(acc: F32[M, N], g: TG[M, N]):
        s = f32(acc) + f32(g)
        return {"acc_out": F32(s)}

    compiled = _sleek_compile(fn, target=target, allow_spill=allow_spill)
    cache[key] = compiled
    return compiled


def _make_accum_scale_kernel(
    cache: dict[tuple[Any, ...], Any],
    narrow: bool,
    *,
    target: str | None,
    allow_spill: bool,
):
    """In-place FP32 gradient scaling ``acc_out = acc * scale``."""
    key = ("accum_scale", narrow)
    if key in cache:
        return cache[key]
    from .._compile import compile as _sleek_compile
    from ..dsl import F32, dims, f32, kernel

    M, N = dims(M=1, N=1 if narrow else 4)
    pins = [({"elems_per_thread": 1}, "narrow width")] if narrow else ()

    @kernel(
        name=f"ag_accum_scale{'_s1' if narrow else ''}",
        inplace={"acc_out": "acc"},
        pins=pins,
    )
    def fn(acc: F32[M, N], scale: F32.scalar):
        s = f32(acc) * scale
        return {"acc_out": F32(s)}

    compiled = _sleek_compile(fn, target=target, allow_spill=allow_spill)
    cache[key] = compiled
    return compiled


