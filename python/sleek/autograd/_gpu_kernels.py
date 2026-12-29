# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Cached Sleek ``@kernel`` builders for ``sleek.autograd`` GPU lowering."""
# NOTE: Omit `from __future__ import annotations` so Sleek `@kernel` decorators see live tensor-type annotations.

import math
import os
import sys
import threading
from collections import OrderedDict
from typing import Any

from .._compile import compile as _sleek_compile
from .._dtype import by_name as _dtype_by_name
from ..ptx import is_sm10x_target as _is_sm10x_target, resolve_target as _resolve_target

_sleek_dt = _dtype_by_name
MAX_AUTOGRAD_KERNEL_CACHE = 512
_GLOBAL_KERNEL_CACHE_LOCK = threading.RLock()
_GLOBAL_AUTOGRAD_KERNEL_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()

_LRU_CACHE_MODULES: tuple[str, ...] = (
    "sleek.autograd._sr_cute",
    "sleek.autograd._fast_norms",
    "sleek.autograd._linear_xent",
    "sleek.autograd._ddp",
    "sleek.autograd._optim_base",
)


def _float_cache_key(val: float) -> str:
    """Lossless IEEE-754 float cache key (distinguishes sub-1e-12 values, signed zero, and NaN)."""
    return repr(float(val))


def _cache_env_context() -> tuple[int, str, str]:
    """Return ``(device_id, SLEEK_LINEINFO, SLEEK_PTXAS_ACF)`` without initializing CUDA."""
    dev_id: int | None = None
    try:
        from .. import cuda

        if cuda.is_initialized():
            dev_id = int(cuda.current_device())
    except Exception:
        dev_id = None
    if dev_id is None:
        try:
            dev_id = int(os.environ.get("SLEEK_CUDA_DEVICE", "0") or 0)
        except ValueError:
            dev_id = 0
    return (
        dev_id,
        os.environ.get("SLEEK_LINEINFO", ""),
        os.environ.get("SLEEK_PTXAS_ACF", ""),
    )


def _resolve_target_key(target: str | None) -> str | None:
    if target is not None:
        return str(target)
    try:
        return str(_resolve_target(None))
    except Exception:
        return None


def _global_autograd_cache_key(
    target_key: str | None,
    allow_spill: bool,
    key: tuple[Any, ...],
) -> tuple[Any, ...]:
    dev_id, lineinfo, acf = _cache_env_context()
    return (target_key, dev_id, lineinfo, acf, bool(allow_spill), key)


def _global_get_or_compile(
    local_cache: dict[tuple[Any, ...], Any],
    key: tuple[Any, ...],
    *,
    target: str | None,
    target_key: str | None,
    allow_spill: bool,
    build_prog,
    local_lock: Any = None,
):
    if local_lock is not None:
        with local_lock:
            hit = local_cache.get(key)
    else:
        hit = local_cache.get(key)
    if hit is not None:
        return hit
    gkey = _global_autograd_cache_key(target_key, allow_spill, key)
    with _GLOBAL_KERNEL_CACHE_LOCK:
        ghit = _GLOBAL_AUTOGRAD_KERNEL_CACHE.get(gkey)
        if ghit is not None:
            _GLOBAL_AUTOGRAD_KERNEL_CACHE.move_to_end(gkey)
    if ghit is not None:
        if local_lock is not None:
            with local_lock:
                local_cache[key] = ghit
        else:
            local_cache[key] = ghit
        return ghit
    prog = build_prog() if callable(build_prog) else build_prog
    compiled = _sleek_compile(prog, target=target, allow_spill=allow_spill)
    with _GLOBAL_KERNEL_CACHE_LOCK:
        existing = _GLOBAL_AUTOGRAD_KERNEL_CACHE.setdefault(gkey, compiled)
        _GLOBAL_AUTOGRAD_KERNEL_CACHE.move_to_end(gkey)
        while len(_GLOBAL_AUTOGRAD_KERNEL_CACHE) > MAX_AUTOGRAD_KERNEL_CACHE:
            _GLOBAL_AUTOGRAD_KERNEL_CACHE.popitem(last=False)
    if local_lock is not None:
        with local_lock:
            local_cache[key] = existing
    else:
        local_cache[key] = existing
    return existing


def clear_autograd_kernel_cache() -> int:
    """Clear all process-wide ``sleek.autograd`` GPU kernel, native, backward, and cubin LRU caches."""
    from .. import _compile as _compile_mod, ptx as _ptx_mod
    from ._optim_base import clear_optim_kernel_cache

    with _GLOBAL_KERNEL_CACHE_LOCK:
        n = len(_GLOBAL_AUTOGRAD_KERNEL_CACHE)
        _GLOBAL_AUTOGRAD_KERNEL_CACHE.clear()
    n += clear_optim_kernel_cache()

    native_cache = getattr(_ptx_mod, "_NATIVE_KERNEL_CACHE", None)
    native_lock = getattr(_ptx_mod, "_NATIVE_KERNEL_LOCK", None)
    if isinstance(native_cache, dict):
        if native_lock is not None:
            with native_lock:
                n += len(native_cache)
                native_cache.clear()
        else:
            n += len(native_cache)
            native_cache.clear()

    bwd_cache = getattr(_compile_mod, "_BWD_OBJS_CACHE", None)
    compile_lock = getattr(_compile_mod, "_COMPILE_LOCK", None)
    if isinstance(bwd_cache, dict):
        if compile_lock is not None:
            with compile_lock:
                n += len(bwd_cache)
                bwd_cache.clear()
        else:
            n += len(bwd_cache)
            bwd_cache.clear()

    ptx_common_mod = sys.modules.get("sleek.autograd._kernels._common")
    if ptx_common_mod is not None:
        clear_ptx_fn = getattr(ptx_common_mod, "clear_ptx_cubin_caches", None)
        if callable(clear_ptx_fn):
            n += int(clear_ptx_fn())

    for mod_name in _LRU_CACHE_MODULES:
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        for obj in list(vars(mod).values()):
            if getattr(obj, "__module__", "") != mod.__name__:
                continue
            clear_fn = getattr(obj, "cache_clear", None)
            if callable(clear_fn):
                info_fn = getattr(obj, "cache_info", None)
                if callable(info_fn):
                    try:
                        n += int(info_fn().currsize)
                    except Exception:
                        pass
                clear_fn()

    return n


def _round_val(expr, dt_out: str):
    """Apply ``round_to`` for BF16/FP16 output types without wrapping in a store spec."""
    from ..dsl import dt, round_to

    if dt_out == "bfloat16":
        return round_to(expr, dt.bf16)
    if dt_out == "float16":
        return round_to(expr, dt.f16)
    return expr


def _round_out(expr, dt_out: str, TO):
    """Wrap an FP32 DSL expression with ``round_to`` for BF16/FP16 output types."""
    return TO(_round_val(expr, dt_out))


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
    """Per-target cache of compiled Sleek `@kernel` handles for autograd primitives.

    Backed by a thread-safe bounded-LRU process-wide cache keyed by
    ``(resolved_target, device_id, SLEEK_LINEINFO, SLEEK_PTXAS_ACF, allow_spill, key)`` so
    repeated ``Trainer`` / ``compile_gpu`` builds reuse already-compiled/loaded handles in ``~0 ms``
    while keeping ``self._cache`` scoped to the handles touched by the current ``AutogradStep``.
    """

    def __init__(self, target: str | None, allow_spill: bool) -> None:
        self.target = target
        self.allow_spill = bool(allow_spill)
        self._cache: dict[tuple[Any, ...], Any] = {}
        self._lock = threading.RLock()
        self._target_key: str | None = _resolve_target_key(target)
        self._collect_queue: dict[tuple[Any, ...], Any] | None = None

    def get_or_compile(self, key: tuple[Any, ...], build_prog):
        if self._collect_queue is not None:
            with self._lock:
                hit = self._cache.get(key)
            if hit is not None:
                return hit
            gkey = _global_autograd_cache_key(self._target_key, self.allow_spill, key)
            with _GLOBAL_KERNEL_CACHE_LOCK:
                ghit = _GLOBAL_AUTOGRAD_KERNEL_CACHE.get(gkey)
                if ghit is not None:
                    _GLOBAL_AUTOGRAD_KERNEL_CACHE.move_to_end(gkey)
            if ghit is not None:
                with self._lock:
                    self._cache[key] = ghit
                return ghit
            if key not in self._collect_queue:
                # Build lightweight DSL Program AST on the main thread; compile in parallel worker threads.
                self._collect_queue[key] = build_prog()
            return None
        return _global_get_or_compile(
            self._cache,
            key,
            target=self.target,
            target_key=self._target_key,
            allow_spill=self.allow_spill,
            build_prog=build_prog,
            local_lock=self._lock,
        )

    def compile_collected_entry(self, key: tuple[Any, ...], prog: Any):
        return _global_get_or_compile(
            self._cache,
            key,
            target=self.target,
            target_key=self._target_key,
            allow_spill=self.allow_spill,
            build_prog=prog,
            local_lock=self._lock,
        )


def _is_narrow_map(n: int, *dtypes: str) -> bool:
    """True when width ``n`` is not aligned to 16-byte vectorized map loads/stores."""
    align = 8 if any(dt in ("bfloat16", "float16") for dt in dtypes) else 4
    return (n % align) != 0


def _map_pins(*, narrow: bool, pdl: bool) -> list[tuple[dict[str, Any], str]] | tuple[()]:
    pin_dict: dict[str, Any] = {}
    if narrow:
        pin_dict["elems_per_thread"] = 1
    if pdl:
        pin_dict["pdl"] = True
    if not pin_dict:
        return ()
    if narrow and pdl:
        why = "narrow width + native PDL"
    elif pdl:
        why = "native PDL"
    else:
        why = "narrow width"
    return [(pin_dict, why)]


def _make_map_binary(
    cache: _KernelCache,
    op: str,
    dt_a: str,
    dt_b: str,
    dt_out: str,
    m: int,
    n: int,
    *,
    pdl: bool = False,
):
    narrow = _is_narrow_map(n, dt_a, dt_b, dt_out)
    use_pdl = bool(pdl)

    def _build():
        from ..dsl import dims, f32, kernel

        M, N = dims(M=m, N=n)
        TA, TB, TO = _dsl_type(dt_a), _dsl_type(dt_b), _dsl_type(dt_out)
        pins = _map_pins(narrow=narrow, pdl=use_pdl)
        pdl_tag = "_pdl" if use_pdl else ""

        @kernel(name=f"ag_{op}_{dt_a}_{dt_b}_{dt_out}{'_s1' if narrow else ''}{pdl_tag}", pins=pins)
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
            return {"y": _round_out(r, dt_out, TO)}

        return fn

    return cache.get_or_compile(("map2", op, dt_a, dt_b, dt_out, narrow, use_pdl), _build)


def _make_cast_2d(
    cache: _KernelCache,
    dt_in: str,
    dt_out: str,
    m: int,
    n: int,
    *,
    pdl: bool = False,
):
    narrow = _is_narrow_map(n, dt_in, dt_out)
    use_pdl = bool(pdl)

    def _build():
        from ..dsl import dims, f32, kernel

        M, N = dims(M=m, N=n)
        TI, TO = _dsl_type(dt_in), _dsl_type(dt_out)
        pins = _map_pins(narrow=narrow, pdl=use_pdl)
        pdl_tag = "_pdl" if use_pdl else ""

        @kernel(name=f"ag_cast_{dt_in}_{dt_out}{'_s1' if narrow else ''}{pdl_tag}", pins=pins)
        def fn(x: TI[M, N]):
            r = f32(x)
            return {"y": _round_out(r, dt_out, TO)}

        return fn

    return cache.get_or_compile(("cast2d", dt_in, dt_out, narrow, use_pdl), _build)


def _make_unary_fwd(
    cache: _KernelCache,
    op: str,
    dt_in: str,
    dt_out: str,
    m: int,
    n: int,
    factor: float = 1.0,
    *,
    pdl: bool = False,
):
    narrow = _is_narrow_map(n, dt_in, dt_out)
    use_pdl = bool(pdl)

    def _build():
        from ..dsl import dims, ex, f32, gelu, kernel, relu, relu2, sigmoid, silu

        M, N = dims(M=m, N=n)
        TI, TO = _dsl_type(dt_in), _dsl_type(dt_out)
        pins = _map_pins(narrow=narrow, pdl=use_pdl)
        pdl_tag = "_pdl" if use_pdl else ""

        @kernel(name=f"ag_{op}_fwd_{dt_in}_{dt_out}{'_s1' if narrow else ''}{pdl_tag}", pins=pins)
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
            elif op == "gelu_tanh":
                c = 0.7978845608028654
                k = 0.044715
                inner = c * (v + k * (v * v * v))
                r = 0.5 * v * (1.0 + ex.tanh(inner))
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
            return {"y": _round_out(r, dt_out, TO)}

        return fn

    return cache.get_or_compile(("u_fwd", op, dt_in, dt_out, _float_cache_key(factor), narrow, use_pdl), _build)


def _make_unary_bwd(
    cache: _KernelCache,
    op: str,
    dt_x: str,
    dt_dy: str,
    dt_dx: str,
    m: int,
    n: int,
    factor: float = 1.0,
    *,
    pdl: bool = False,
):
    narrow = _is_narrow_map(n, dt_x, dt_dy, dt_dx)
    use_pdl = bool(pdl)

    def _build():
        from ..dsl import dgelu, dims, drelu_sq, dsilu, dtanh, ex, f32, kernel, sigmoid

        M, N = dims(M=m, N=n)
        TX, TDY, TDX = _dsl_type(dt_x), _dsl_type(dt_dy), _dsl_type(dt_dx)
        pins = _map_pins(narrow=narrow, pdl=use_pdl)
        pdl_tag = "_pdl" if use_pdl else ""

        @kernel(name=f"ag_{op}_bwd_{dt_x}_{dt_dy}_{dt_dx}{'_s1' if narrow else ''}{pdl_tag}", pins=pins)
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
            elif op == "gelu_tanh":
                c = 0.7978845608028654
                k = 0.044715
                v2 = xv * xv
                inner = c * (xv + k * (v2 * xv))
                t = ex.tanh(inner)
                sech2 = 1.0 - t * t
                d_in = c * (1.0 + (3.0 * k) * v2)
                r = gv * (0.5 * (1.0 + t) + 0.5 * xv * sech2 * d_in)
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
            return {"dx": _round_out(r, dt_dx, TDX)}

        return fn

    return cache.get_or_compile(("u_bwd", op, dt_x, dt_dy, dt_dx, _float_cache_key(factor), narrow, use_pdl), _build)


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

    return cache.get_or_compile(("rowsum1d", dt_in, cols, _float_cache_key(scale_fac)), _build)


def _make_broadcast_scalar(cache: _KernelCache, dt_out: str, m: int, n: int, *, pdl: bool = False):
    """Broadcast a 1-element FP32 device scalar ``s`` across ``dx[M, N]`` (graph-safe ``sum_all`` backward)."""
    narrow = _is_narrow_map(n, dt_out)
    use_pdl = bool(pdl)

    def _build():
        from ..dsl import F32, dims, ex, f32, kernel

        M, N = dims(M=m, N=n)
        TO = _dsl_type(dt_out)
        pins = _map_pins(narrow=narrow, pdl=use_pdl)
        pdl_tag = "_pdl" if use_pdl else ""

        @kernel(name=f"ag_bcast_scalar_{dt_out}{'_s1' if narrow else ''}{pdl_tag}", inplace={"dx": "ref"}, pins=pins)
        def fn(ref: TO[M, N], s: F32.device_scalar):
            rv = f32(ref)
            r = ex.where(rv == rv, s, s)
            return {"dx": _round_out(r, dt_out, TO)}

        return fn

    return cache.get_or_compile(("bcast_scalar", dt_out, narrow, use_pdl), _build)


def _cta_row_pins(cols: int, *, label: str) -> tuple[list[tuple[dict[str, Any], str]], str]:
    """Select register-kept warp-per-row (``<=512``) or single-pass CTA-per-row (``1024..8192``) pins."""
    c = int(cols)
    if c <= 512:
        return [({"row.cols": c}, f"register-kept {label}")], str(c)
    if c <= 8192:
        for nt in (256, 128) if c >= 2048 else (128,):
            if c % (8 * nt) == 0:
                return [({"row.cols": c, "row.threads": nt, "reduce.vec": 8}, f"single-pass CTA-per-row {label}")], f"cta{c}_{nt}"
    return [], f"dyn{c}"


def _make_xent_fwd(
    cache: _KernelCache,
    dt_logits: str,
    dt_targets: str,
    m: int,
    v: int,
    *,
    save_lse: bool = True,
    pdl: bool = False,
):
    """Fused Blackwell row-kernel computing exact per-row NLL ``lse - x[target]`` (and optional cached ``lse``)."""
    pins, ctag = _cta_row_pins(v, label="xent")
    is_cta_rows = any("row.threads" in p for p, _ in pins)
    use_pdl = bool(pdl) and is_cta_rows
    if use_pdl:
        pins = [*pins, ({"pdl": True}, "native PDL")]
    key_v = v if pins else 0

    def _build():
        from ..dsl import F32, dims, ex, f32, kernel

        M, V = dims(M=m, V=v)
        TL, TT = _dsl_type(dt_logits), _dsl_type(dt_targets)
        tag = f"{ctag}{'_lse' if save_lse else ''}{'_pdl' if use_pdl else ''}"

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

    key: tuple[Any, ...] = ("xent_fwd", dt_logits, dt_targets, key_v, save_lse)
    if use_pdl:
        key = (*key, True)
    return cache.get_or_compile(key, _build)


def _make_xent_bwd(
    cache: _KernelCache,
    dt_logits: str,
    dt_targets: str,
    dt_dx: str,
    m: int,
    v: int,
    *,
    use_saved_lse: bool = True,
    pdl: bool = False,
):
    """Fused Blackwell cross-entropy backward: zero-reduction single-pass ``map`` when ``lse`` is cached."""
    if use_saved_lse:
        narrow = _is_narrow_map(v, dt_logits, dt_dx)
        use_pdl = bool(pdl)

        def _build_lse():
            from ..dsl import F32, dims, ex, f32, kernel

            M, V = dims(M=m, V=v)
            TL, TT, TDX = _dsl_type(dt_logits), _dsl_type(dt_targets), _dsl_type(dt_dx)
            pins = _map_pins(narrow=narrow, pdl=use_pdl)
            pdl_tag = "_pdl" if use_pdl else ""

            @kernel(name=f"ag_xent_bwd_lse_{dt_logits}_{dt_targets}_{dt_dx}{'_s1' if narrow else ''}{pdl_tag}", pins=pins)
            def fn(logits: TL[M, V], targets: TT[M], lse: F32[M], d_loss: F32.device_scalar, inv_m: F32.scalar):
                p = ex.exp(f32(logits) - f32(lse))
                is_t = ex.where(ex.column() == targets, 1.0, 0.0)
                dx = (p - is_t) * (d_loss * inv_m)
                return {"dx": _round_out(dx, dt_dx, TDX)}

            return fn

        return cache.get_or_compile(("xent_bwd_lse", dt_logits, dt_targets, dt_dx, narrow, use_pdl), _build_lse)

    keep_cols = v <= 512

    def _build():
        from ..dsl import F32, dims, ex, f32, kernel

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
            return {"dx": _round_out(dx, dt_dx, TDX)}

        return fn

    return cache.get_or_compile(("xent_bwd", dt_logits, dt_targets, dt_dx, v if keep_cols else 0), _build)


def _make_softmax_fwd(cache: _KernelCache, dt_x: str, dt_out: str, m: int, n: int):
    """Fused Blackwell row-kernel computing numerically stable ``softmax(x, axis=-1)``."""
    keep_cols = n <= 512

    def _build():
        from ..dsl import dims, ex, f32, kernel

        M, N = dims(M=m, N=n)
        TX, TO = _dsl_type(dt_x), _dsl_type(dt_out)
        pins = [({"row.cols": n}, "register-kept softmax")] if keep_cols else ()

        @kernel(name=f"ag_softmax_fwd_{dt_x}_{dt_out}_{n if keep_cols else 'dyn'}", pins=pins)
        def fn(x: TX[M, N]):
            xf = f32(x)
            mx = ex.max(xf)
            e = ex.exp(xf - mx)
            y = e / ex.sum(e)
            return {"y": _round_out(y, dt_out, TO)}

        return fn

    return cache.get_or_compile(("softmax_fwd", dt_x, dt_out, n if keep_cols else 0), _build)


def _make_softmax_bwd(cache: _KernelCache, dt_y: str, dt_dy: str, dt_dx: str, m: int, n: int):
    """Fused Blackwell row-kernel computing ``dx = y * (dy - sum(dy * y))``."""
    keep_cols = n <= 512

    def _build():
        from ..dsl import dims, ex, f32, kernel

        M, N = dims(M=m, N=n)
        TY, TDY, TDX = _dsl_type(dt_y), _dsl_type(dt_dy), _dsl_type(dt_dx)
        pins = [({"row.cols": n}, "register-kept softmax bwd")] if keep_cols else ()

        @kernel(name=f"ag_softmax_bwd_{dt_y}_{dt_dy}_{dt_dx}_{n if keep_cols else 'dyn'}", pins=pins)
        def fn(y: TY[M, N], dy: TDY[M, N]):
            yf = f32(y)
            dyf = f32(dy)
            dot = ex.sum(dyf * yf)
            dx = yf * (dyf - dot)
            return {"dx": _round_out(dx, dt_dx, TDX)}

        return fn

    return cache.get_or_compile(("softmax_bwd", dt_y, dt_dy, dt_dx, n if keep_cols else 0), _build)


def _make_swiglu_fwd(cache: _KernelCache, dt_g: str, dt_u: str, dt_out: str, m: int, n: int, *, pdl: bool = False):
    narrow = _is_narrow_map(n, dt_g, dt_u, dt_out)
    use_pdl = bool(pdl)

    def _build():
        from ..dsl import dims, f32, kernel, swiglu

        M, N = dims(M=m, N=n)
        TG, TU, TO = _dsl_type(dt_g), _dsl_type(dt_u), _dsl_type(dt_out)
        pins = _map_pins(narrow=narrow, pdl=use_pdl)
        pdl_tag = "_pdl" if use_pdl else ""

        @kernel(name=f"ag_swiglu_fwd_{dt_g}_{dt_out}{'_s1' if narrow else ''}{pdl_tag}", pins=pins)
        def fn(gate: TG[M, N], up: TU[M, N]):
            r = swiglu(f32(gate), f32(up))
            return {"y": _round_out(r, dt_out, TO)}

        return fn

    return cache.get_or_compile(("swiglu_fwd", dt_g, dt_u, dt_out, narrow, use_pdl), _build)


def _make_swiglu_bwd(
    cache: _KernelCache,
    dt_g: str,
    dt_u: str,
    dt_dy: str,
    dt_dg: str,
    dt_du: str,
    m: int,
    n: int,
    *,
    pdl: bool = False,
):
    narrow = _is_narrow_map(n, dt_g, dt_u, dt_dy, dt_dg, dt_du)
    use_pdl = bool(pdl)

    def _build():
        from ..dsl import dims, dswiglu, f32, kernel

        M, N = dims(M=m, N=n)
        TG, TU, TDY = _dsl_type(dt_g), _dsl_type(dt_u), _dsl_type(dt_dy)
        TDG, TDU = _dsl_type(dt_dg), _dsl_type(dt_du)
        pins = _map_pins(narrow=narrow, pdl=use_pdl)
        pdl_tag = "_pdl" if use_pdl else ""

        @kernel(name=f"ag_swiglu_bwd_{dt_g}_{dt_dy}{'_s1' if narrow else ''}{pdl_tag}", pins=pins)
        def fn(gate: TG[M, N], up: TU[M, N], dy: TDY[M, N]):
            dg, du = dswiglu(f32(dy), f32(gate), f32(up))
            dg_r = _round_val(dg, dt_dg)
            du_r = _round_val(du, dt_du)
            return {"dg": TDG(dg_r), "du": TDU(du_r)}

        return fn

    return cache.get_or_compile(("swiglu_bwd", dt_g, dt_u, dt_dy, dt_dg, dt_du, narrow, use_pdl), _build)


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
    unit_offset: bool = False,
):
    pins, ctag = _cta_row_pins(d, label="rmsnorm")
    uo = bool(unit_offset)

    def _build():
        from ..dsl import F32, dims, ex, f32, kernel

        M, D = dims(M=m, D=d)
        TX, TW, TO = _dsl_type(dt_x), _dsl_type(dt_w), _dsl_type(dt_out)
        inv_d = 1.0 / float(d)
        eps_f = float(eps)
        tag = f"{ctag}{'_rstd' if save_rstd else ''}{'_uo1' if uo else ''}"

        if save_rstd:

            @kernel(name=f"ag_rmsnorm_fwd_{dt_x}_{dt_out}_{tag}", pins=pins)
            def fn_rstd(x: TX[M, D], w: TW[D]):
                xv = f32(x)
                ms = ex.sum(xv * xv, axis=-1, keepdims=True) * inv_d
                rstd = ex.rsqrt(ms + eps_f)
                wv = (f32(w) + 1.0) if uo else f32(w)
                yv = xv * rstd * wv
                return {"y": _round_out(yv, dt_out, TO), "rstd": F32(rstd)}

            return fn_rstd

        @kernel(name=f"ag_rmsnorm_fwd_{dt_x}_{dt_out}_{tag}", pins=pins)
        def fn(x: TX[M, D], w: TW[D]):
            xv = f32(x)
            ms = ex.sum(xv * xv, axis=-1, keepdims=True) * inv_d
            wv = (f32(w) + 1.0) if uo else f32(w)
            y = xv * ex.rsqrt(ms + eps_f) * wv
            return {"y": _round_out(y, dt_out, TO)}

        return fn

    key = (
        ("rmsnorm_fwd", dt_x, dt_w, dt_out, d, _float_cache_key(eps), "uo1", save_rstd)
        if uo
        else ("rmsnorm_fwd", dt_x, dt_w, dt_out, d, _float_cache_key(eps), save_rstd)
    )
    return cache.get_or_compile(key, _build)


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
    unit_offset: bool = False,
):
    keep_cols = d <= 512
    uo = bool(unit_offset)

    def _build():
        from ..dsl import F32, dims, ex, f32, kernel

        M, D = dims(M=m, D=d)
        TX, TW, TDY = _dsl_type(dt_x), _dsl_type(dt_w), _dsl_type(dt_dy)
        inv_d = 1.0 / float(d)
        eps_f = float(eps)
        pins = [({"row.cols": d}, "register-kept rmsnorm bwd")] if keep_cols else ()
        tag = f"{d if keep_cols else f'dyn{d}'}{'_uo1' if uo else ''}"

        if use_saved_rstd:
            if dt_dx is not None and need_dg_row:
                TDX = _dsl_type(dt_dx)

                @kernel(name=f"ag_rmsnorm_dxdg_rs_{dt_x}_{dt_dy}_{dt_dx}_{tag}", pins=pins)
                def fn_both_rs(x: TX[M, D], w: TW[D], dy: TDY[M, D], rstd: F32[M]):
                    xv = f32(x)
                    rs = f32(rstd)
                    xh = xv * rs
                    dyv = f32(dy)
                    wv = (f32(w) + 1.0) if uo else f32(w)
                    dyw = dyv * wv
                    dot = ex.sum(dyw * xh, axis=-1, keepdims=True) * inv_d
                    dx = rs * (dyw - xh * dot)
                    dgr = dyv * xh
                    return {"dx": _round_out(dx, dt_dx, TDX), "dg_row": F32(dgr)}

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
                wv = (f32(w) + 1.0) if uo else f32(w)
                dyw = f32(dy) * wv
                dot = ex.sum(dyw * xh, axis=-1, keepdims=True) * inv_d
                dx = rs * (dyw - xh * dot)
                return {"dx": _round_out(dx, dt_dx, TDX)}

            return fn_dx_rs

        if dt_dx is not None and need_dg_row:
            TDX = _dsl_type(dt_dx)

            @kernel(name=f"ag_rmsnorm_dxdg_{dt_x}_{dt_dy}_{dt_dx}_{tag}", pins=pins)
            def fn_both(x: TX[M, D], w: TW[D], dy: TDY[M, D]):
                xv = f32(x)
                rstd = ex.rsqrt(ex.sum(xv * xv, axis=-1, keepdims=True) * inv_d + eps_f)
                xh = xv * rstd
                dyv = f32(dy)
                wv = (f32(w) + 1.0) if uo else f32(w)
                dyw = dyv * wv
                dot = ex.sum(dyw * xh, axis=-1, keepdims=True) * inv_d
                dx = rstd * (dyw - xh * dot)
                dgr = dyv * xh
                return {"dx": _round_out(dx, dt_dx, TDX), "dg_row": F32(dgr)}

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
            wv = (f32(w) + 1.0) if uo else f32(w)
            dyw = f32(dy) * wv
            dot = ex.sum(dyw * xh, axis=-1, keepdims=True) * inv_d
            dx = rstd * (dyw - xh * dot)
            return {"dx": _round_out(dx, dt_dx, TDX)}

        return fn_dx

    key = (
        ("rmsnorm_dx", dt_x, dt_w, dt_dy, dt_dx, d, _float_cache_key(eps), need_dg_row, "uo1", use_saved_rstd)
        if uo
        else ("rmsnorm_dx", dt_x, dt_w, dt_dy, dt_dx, d, _float_cache_key(eps), need_dg_row, use_saved_rstd)
    )
    return cache.get_or_compile(key, _build)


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
    unit_offset: bool = False,
):
    """Single-pass fused ``h = x + res; y = rms_norm(h, w)`` returning ``(y, h[, rstd])``."""
    pins, ctag = _cta_row_pins(d, label="add_rmsnorm")
    uo = bool(unit_offset)

    def _build():
        from ..dsl import F32, dims, ex, f32, kernel

        M, D = dims(M=m, D=d)
        TX, TR, TW, TO = _dsl_type(dt_x), _dsl_type(dt_res), _dsl_type(dt_w), _dsl_type(dt_out)
        inv_d = 1.0 / float(d)
        eps_f = float(eps)
        tag = f"{ctag}{'_rstd' if save_rstd else ''}{'_uo1' if uo else ''}"

        if save_rstd:

            @kernel(name=f"ag_add_rmsnorm_fwd_{dt_x}_{dt_res}_{dt_out}_{tag}", pins=pins)
            def fn_rs(x: TX[M, D], res: TR[M, D], w: TW[D]):
                hv = f32(x) + f32(res)
                ms = ex.sum(hv * hv, axis=-1, keepdims=True) * inv_d
                rstd = ex.rsqrt(ms + eps_f)
                wv = (f32(w) + 1.0) if uo else f32(w)
                yv = hv * rstd * wv
                yo = _round_val(yv, dt_out)
                ho = _round_val(hv, dt_out)
                return {"y": TO(yo), "h": TO(ho), "rstd": F32(rstd)}

            return fn_rs

        @kernel(name=f"ag_add_rmsnorm_fwd_{dt_x}_{dt_res}_{dt_out}_{tag}", pins=pins)
        def fn_no(x: TX[M, D], res: TR[M, D], w: TW[D]):
            hv = f32(x) + f32(res)
            ms = ex.sum(hv * hv, axis=-1, keepdims=True) * inv_d
            wv = (f32(w) + 1.0) if uo else f32(w)
            yv = hv * ex.rsqrt(ms + eps_f) * wv
            yo = _round_val(yv, dt_out)
            ho = _round_val(hv, dt_out)
            return {"y": TO(yo), "h": TO(ho)}

        return fn_no

    key = (
        ("add_rmsnorm_fwd", dt_x, dt_res, dt_w, dt_out, d, _float_cache_key(eps), "uo1", save_rstd)
        if uo
        else ("add_rmsnorm_fwd", dt_x, dt_res, dt_w, dt_out, d, _float_cache_key(eps), save_rstd)
    )
    return cache.get_or_compile(key, _build)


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
    unit_offset: bool = False,
):
    """Single-pass fused ``dh_out = rmsnorm_dx(h, w, dy) + dh_in`` (+ optional ``dg_row``)."""
    keep_cols = d <= 512
    uo = bool(unit_offset)

    def _build():
        from ..dsl import F32, dims, ex, f32, kernel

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
        tag = f"{d if keep_cols else f'dyn{d}'}{'_uo1' if uo else ''}"

        if use_saved_rstd:
            if need_dg_row:

                @kernel(name=f"ag_add_rms_bwd_rs_dg_{dt_h}_{dt_dy}_{dt_dx}_{tag}", pins=pins)
                def fn_rs_dg(h: TH[M, D], w: TW[D], dy: TDY[M, D], dh_in: TDH[M, D], rstd: F32[M]):
                    hv = f32(h)
                    rs = f32(rstd)
                    xh = hv * rs
                    dyv = f32(dy)
                    wv = (f32(w) + 1.0) if uo else f32(w)
                    dyw = dyv * wv
                    dot = ex.sum(dyw * xh, axis=-1, keepdims=True) * inv_d
                    dh_out = rs * (dyw - xh * dot) + f32(dh_in)
                    dgr = dyv * xh
                    return {"dx": _round_out(dh_out, dt_dx, TDX), "dg_row": F32(dgr)}

                return fn_rs_dg

            @kernel(name=f"ag_add_rms_bwd_rs_{dt_h}_{dt_dy}_{dt_dx}_{tag}", pins=pins)
            def fn_rs(h: TH[M, D], w: TW[D], dy: TDY[M, D], dh_in: TDH[M, D], rstd: F32[M]):
                hv = f32(h)
                rs = f32(rstd)
                xh = hv * rs
                wv = (f32(w) + 1.0) if uo else f32(w)
                dyw = f32(dy) * wv
                dot = ex.sum(dyw * xh, axis=-1, keepdims=True) * inv_d
                dh_out = rs * (dyw - xh * dot) + f32(dh_in)
                return {"dx": _round_out(dh_out, dt_dx, TDX)}

            return fn_rs

        if need_dg_row:

            @kernel(name=f"ag_add_rms_bwd_dg_{dt_h}_{dt_dy}_{dt_dx}_{tag}", pins=pins)
            def fn_dg(h: TH[M, D], w: TW[D], dy: TDY[M, D], dh_in: TDH[M, D]):
                hv = f32(h)
                rs = ex.rsqrt(ex.sum(hv * hv, axis=-1, keepdims=True) * inv_d + eps_f)
                xh = hv * rs
                dyv = f32(dy)
                wv = (f32(w) + 1.0) if uo else f32(w)
                dyw = dyv * wv
                dot = ex.sum(dyw * xh, axis=-1, keepdims=True) * inv_d
                dh_out = rs * (dyw - xh * dot) + f32(dh_in)
                dgr = dyv * xh
                return {"dx": _round_out(dh_out, dt_dx, TDX), "dg_row": F32(dgr)}

            return fn_dg

        @kernel(name=f"ag_add_rms_bwd_{dt_h}_{dt_dy}_{dt_dx}_{tag}", pins=pins)
        def fn_plain(h: TH[M, D], w: TW[D], dy: TDY[M, D], dh_in: TDH[M, D]):
            hv = f32(h)
            rs = ex.rsqrt(ex.sum(hv * hv, axis=-1, keepdims=True) * inv_d + eps_f)
            xh = hv * rs
            wv = (f32(w) + 1.0) if uo else f32(w)
            dyw = f32(dy) * wv
            dot = ex.sum(dyw * xh, axis=-1, keepdims=True) * inv_d
            dh_out = rs * (dyw - xh * dot) + f32(dh_in)
            return {"dx": _round_out(dh_out, dt_dx, TDX)}

        return fn_plain

    key = (
        ("add_rmsnorm_bwd", dt_h, dt_w, dt_dy, dt_dh_in, dt_dx, d, _float_cache_key(eps), need_dg_row, "uo1", use_saved_rstd)
        if uo
        else ("add_rmsnorm_bwd", dt_h, dt_w, dt_dy, dt_dh_in, dt_dx, d, _float_cache_key(eps), need_dg_row, use_saved_rstd)
    )
    return cache.get_or_compile(key, _build)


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
        from ..dsl import F32, dims, ex, f32, kernel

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
                    return {"y": _round_out(r, dt_out, TO), "mean": F32(mu), "rstd": F32(rstd)}

                return fn_bs

            @kernel(name=f"ag_ln_fwd_b_{dt_x}_{dt_w}_{dt_b}_{dt_out}_{tag}", pins=pins)
            def fn_b(x: TX[M, D], w: TW[D], b: TB[D]):
                xv = f32(x)
                mu = ex.mean(xv)
                xc = xv - mu
                var = ex.mean(xc * xc)
                rstd = ex.rsqrt(var + eps_f)
                r = xc * rstd * f32(w) + f32(b)
                return {"y": _round_out(r, dt_out, TO)}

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
                return {"y": _round_out(r, dt_out, TO), "mean": F32(mu), "rstd": F32(rstd)}

            return fn_s

        @kernel(name=f"ag_ln_fwd_{dt_x}_{dt_w}_{dt_out}_{tag}", pins=pins)
        def fn(x: TX[M, D], w: TW[D]):
            xv = f32(x)
            mu = ex.mean(xv)
            xc = xv - mu
            var = ex.mean(xc * xc)
            rstd = ex.rsqrt(var + eps_f)
            r = xc * rstd * f32(w)
            return {"y": _round_out(r, dt_out, TO)}

        return fn

    return cache.get_or_compile(
        ("ln_fwd", dt_x, dt_w, dt_b, dt_out, d if keep_cols else 0, _float_cache_key(eps), save_stats),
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
        from ..dsl import F32, dims, ex, f32, kernel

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
                    return {"dx": _round_out(dx_v, dt_dx, TDX), "dw_row": F32(dw_r)}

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
                    return {"dx": _round_out(dx_v, dt_dx, TDX)}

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
                return {"dx": _round_out(dx_v, dt_dx, TDX), "dw_row": F32(dw_r)}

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
                return {"dx": _round_out(dx_v, dt_dx, TDX)}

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
        ("ln_bwd_row", dt_x, dt_w, dt_dy, dt_dx, d if keep_cols else 0, _float_cache_key(eps), need_dw_row, use_saved_stats),
        _build,
    )


def _make_embed_fwd(
    cache: _KernelCache,
    dt_table: str,
    dt_ids: str,
    v: int,
    m: int,
    d: int,
    *,
    pdl: bool = False,
):
    narrow = (d % 4) != 0
    use_pdl = bool(pdl)

    def _build():
        from ..dsl import dims, f32, kernel

        V, M, D = dims(V=v, M=m, D=d)
        TT, TI = _dsl_type(dt_table), _dsl_type(dt_ids)
        pins = _map_pins(narrow=narrow, pdl=use_pdl)
        pdl_tag = "_pdl" if use_pdl else ""

        @kernel(name=f"ag_embed_fwd_{dt_table}_{dt_ids}{'_s1' if narrow else ''}{pdl_tag}", pins=pins)
        def fn(table: TT[V, D].by("ids"), ids: TI[M]):
            r = f32(table)
            return {"y": _round_out(r, dt_table, TT)}

        return fn

    return cache.get_or_compile(("embed_fwd", dt_table, dt_ids, narrow, use_pdl), _build)


def _make_embed_bwd(
    cache: _KernelCache,
    dt_dy: str,
    dt_out: str,
    v: int,
    m: int,
    d: int,
    *,
    pdl: bool = False,
):
    narrow = (d % 4) != 0
    use_pdl = bool(pdl)

    def _build():
        from ..dsl import I32, dims, ex, kernel

        M, V, V1, D = dims(M=m, V=v, V1=v + 1, D=d)
        TDY, TO = _dsl_type(dt_dy), _dsl_type(dt_out)
        pins = _map_pins(narrow=narrow, pdl=use_pdl)
        pdl_tag = "_pdl" if use_pdl else ""

        @kernel(name=f"ag_embed_bwd_{dt_dy}_{dt_out}{'_s1' if narrow else ''}{pdl_tag}", pins=pins)
        def fn(dy: TDY[M, D].segments("offsets", "pos", rows=V), offsets: I32[V1], pos: I32[M]):
            r = ex.segsum(dy)
            return {"d_table": _round_out(r, dt_out, TO)}

        return fn

    return cache.get_or_compile(("embed_bwd", dt_dy, dt_out, narrow, use_pdl), _build)


def _make_colsum_2d(cache: _KernelCache, dt_in: str, dt_out: str, m: int, n: int):
    def _build():
        from ..dsl import dims, f32, kernel

        M, N = dims(M=m, N=n)
        TI, TO = _dsl_type(dt_in), _dsl_type(dt_out)

        @kernel(
            name=f"ag_colsum_{dt_in}_{dt_out}_n{n}",
            pins=[({"row.cols": n}, "static row width for column sum")],
        )
        def fn(x: TI[M, N]):
            return {"s": TO.colsum(f32(x))}

        return fn

    return cache.get_or_compile(("colsum", dt_in, dt_out, n), _build)


def _make_div_bwd_db(
    cache: _KernelCache,
    dt_dy: str,
    dt_a: str,
    dt_b: str,
    dt_out: str,
    m: int,
    n: int,
    *,
    pdl: bool = False,
):
    narrow = _is_narrow_map(n, dt_dy, dt_a, dt_b, dt_out)
    use_pdl = bool(pdl)

    def _build():
        from ..dsl import dims, f32, kernel

        M, N = dims(M=m, N=n)
        TDY, TA, TB, TO = _dsl_type(dt_dy), _dsl_type(dt_a), _dsl_type(dt_b), _dsl_type(dt_out)
        pins = _map_pins(narrow=narrow, pdl=use_pdl)
        pdl_tag = "_pdl" if use_pdl else ""

        @kernel(name=f"ag_div_bwd_db_{dt_dy}_{dt_a}_{dt_b}_{dt_out}{'_s1' if narrow else ''}{pdl_tag}", pins=pins)
        def fn(dy: TDY[M, N], a: TA[M, N], b: TB[M, N]):
            bv = f32(b)
            r = (-f32(dy) * f32(a)) / (bv * bv)
            return {"db": _round_out(r, dt_out, TO)}

        return fn

    return cache.get_or_compile(("div_bwd_db", dt_dy, dt_a, dt_b, dt_out, narrow, use_pdl), _build)


def _make_mse_fwd_row(cache: _KernelCache, dt_p: str, dt_t: str, m: int, n: int):
    def _build():
        from ..dsl import F32, dims, ex, f32, kernel

        M, N = dims(M=m, N=n)
        TP, TT = _dsl_type(dt_p), _dsl_type(dt_t)

        @kernel(name=f"ag_mse_fwd_row_{dt_p}_{dt_t}")
        def fn(p_in: TP[M, N], t_in: TT[M, N]):
            d = f32(p_in) - f32(t_in)
            return {"row_sq": F32(ex.sum(d * d))}

        return fn

    return cache.get_or_compile(("mse_fwd_row", dt_p, dt_t), _build)


def _make_mse_bwd(cache: _KernelCache, dt_p: str, dt_t: str, dt_out: str, m: int, n: int, *, pdl: bool = False):
    narrow = _is_narrow_map(n, dt_p, dt_t, dt_out)
    use_pdl = bool(pdl)

    def _build():
        from ..dsl import dims, f32, kernel

        M, N = dims(M=m, N=n)
        TP, TT, TO = _dsl_type(dt_p), _dsl_type(dt_t), _dsl_type(dt_out)
        coeff = 2.0 / float(m * n)
        pins = _map_pins(narrow=narrow, pdl=use_pdl)
        pdl_tag = "_pdl" if use_pdl else ""

        @kernel(name=f"ag_mse_bwd_{dt_p}_{dt_out}{'_s1' if narrow else ''}{pdl_tag}", pins=pins)
        def fn(p_in: TP[M, N], t_in: TT[M, N]):
            g = (f32(p_in) - f32(t_in)) * coeff
            return {"dp": _round_out(g, dt_out, TO)}

        return fn

    return cache.get_or_compile(("mse_bwd", dt_p, dt_t, dt_out, m * n, narrow, use_pdl), _build)


def _make_dense_gemm(
    cache: _KernelCache,
    dt_in: str,
    dt_out: str,
    a_major: str,
    b_major: str,
    m: int,
    n: int,
    k: int,
    *,
    name_tag: str = "gemm",
    dt_bias: str | None = None,
    accum: bool = False,
    pdl: bool = False,
    acc_dtype: str = "float32",
):
    """Dense BF16/FP16 GEMM (default FP32 accumulation; strictly opt-in FP16 accumulation on ``sm_12x``)."""
    if dt_in not in ("bfloat16", "float16"):
        raise TypeError(f"_make_dense_gemm expects dt_in in ('bfloat16', 'float16'), got {dt_in!r}")
    if dt_out not in ("bfloat16", "float16", "float32"):
        raise TypeError(f"_make_dense_gemm expects dt_out in ('bfloat16', 'float16', 'float32'), got {dt_out!r}")
    acc_key = str(acc_dtype).strip().lower()
    if acc_key in ("float32", "f32"):
        acc_norm = "f32"
    elif acc_key in ("float16", "f16"):
        if dt_in != "float16":
            raise ValueError(f"acc_dtype={acc_dtype!r} requires dt_in='float16', got {dt_in!r}")
        acc_norm = "f16"
    else:
        raise ValueError(f"acc_dtype must be 'float32' or 'float16', got {acc_dtype!r}")

    raster_regime = "N" if int(n) <= int(m) else "M"
    use_pdl = bool(pdl)

    def _build():
        from ..dsl import dims, f32, kernel

        M, N, K = dims(M=m, N=n, K=k)
        TI = _dsl_type(dt_in)
        TC = _dsl_type(dt_out)
        TA = TI[M, K] if a_major == "K" else TI[M, K].major(M)
        TB = TI[N, K] if b_major == "K" else TI[N, K].major(N)
        pin_dict: dict[str, Any] = {}
        if use_pdl:
            pin_dict["pdl"] = True
        if acc_norm == "f16":
            pin_dict["mma.acc_dtype"] = "f16"
        pins = [(pin_dict, "dense GEMM config")] if pin_dict else ()
        dt_tag = "" if dt_in == "bfloat16" else "_f16"
        acc_tag = "_accf16" if acc_norm == "f16" else ""
        pdl_tag = "_pdl" if use_pdl else ""

        if accum:

            @kernel(
                name=f"ag_gemm_{name_tag}{dt_tag}_{a_major}{b_major}_{raster_regime}_acc_{dt_out}{acc_tag}{pdl_tag}",
                inplace={"c_out": "c"},
                pins=pins,
            )
            def fn_acc(a: TA, b: TB, c: TC[M, N]):
                acc = f32(c) + (a @ b.T)
                return {"c_out": _round_out(acc, dt_out, TC)}

            return fn_acc

        if dt_bias is not None:
            TBIAS = _dsl_type(dt_bias)

            @kernel(
                name=f"ag_gemm_{name_tag}{dt_tag}_{a_major}{b_major}_{raster_regime}_bias_{dt_bias}_{dt_out}{acc_tag}{pdl_tag}",
                pins=pins,
            )
            def fn_b(a: TA, b: TB, bias: TBIAS[N]):
                acc = a @ b.T + f32(bias)
                return {"c": _round_out(acc, dt_out, TC)}

            return fn_b

        @kernel(
            name=f"ag_gemm_{name_tag}{dt_tag}_{a_major}{b_major}_{raster_regime}_{dt_out}{acc_tag}{pdl_tag}",
            pins=pins,
        )
        def fn(a: TA, b: TB):
            if acc_norm == "f16" and dt_out == "float16":
                return {"c": TC(a @ b.T)}
            acc = a @ b.T
            return {"c": _round_out(acc, dt_out, TC)}

        return fn

    return cache.get_or_compile(
        ("gemm", dt_in, a_major, b_major, dt_out, dt_bias, bool(accum), use_pdl, acc_norm, raster_regime),
        _build,
    )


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
    accum: bool = False,
    pdl: bool = False,
):
    """Backward-compatible BF16 GEMM wrapper delegating to ``_make_dense_gemm``."""
    return _make_dense_gemm(
        cache,
        "bfloat16",
        dt_out,
        a_major,
        b_major,
        m,
        n,
        k,
        name_tag=name_tag,
        dt_bias=dt_bias,
        accum=accum,
        pdl=pdl,
        acc_dtype="float32",
    )


def _make_dense_dw_splitk(
    cache: _KernelCache,
    dt_in: str,
    m: int,
    n: int,
    k: int,
    *,
    pdl: bool = False,
    cta_group: int | None = None,
):
    """Dynamic Split-K BF16/FP16 MN-major ``dW`` GEMM writing FP32 partials ``c: F32[S, M, N]``."""
    if dt_in not in ("bfloat16", "float16"):
        raise TypeError(f"_make_dense_dw_splitk expects dt_in in ('bfloat16', 'float16'), got {dt_in!r}")
    use_pdl = bool(pdl)
    is_sm10x = _is_sm10x_target(cache._target_key)
    eff_cg = (2 if cta_group is None else int(cta_group)) if is_sm10x else 1

    def _build():
        from ..dsl import F32, dims, kernel

        M, N, K, S = dims(M=max(256, int(m)), N=max(256, int(n)), K=max(256, int(k)), S=4)
        TI = _dsl_type(dt_in)
        pin_dict: dict[str, Any] = {"pdl": use_pdl}
        if is_sm10x:
            pin_dict["tcgen05.cta_group"] = eff_cg
        pdl_tag = "_pdl" if use_pdl else ""
        cg_tag = f"_{eff_cg}cta" if is_sm10x else ""
        dt_tag = "bf16" if dt_in == "bfloat16" else "f16"

        @kernel(name=f"ag_{dt_tag}_dw_splitk{cg_tag}{pdl_tag}", pins=[(pin_dict, "wave-optimal split-K dW")])
        def fn(a: TI[M, K].major(M), b: TI[N, K].major(N)):
            return {"c": F32[S, M, N](a @ b.T)}

        return fn

    return cache.get_or_compile(("dense_dw_splitk", dt_in, use_pdl, eff_cg), _build)


def _make_bf16_dw_splitk(
    cache: _KernelCache,
    m: int,
    n: int,
    k: int,
    *,
    pdl: bool = False,
    cta_group: int | None = None,
):
    """Backward-compatible BF16 Split-K ``dW`` wrapper delegating to ``_make_dense_dw_splitk``."""
    return _make_dense_dw_splitk(cache, "bfloat16", m, n, k, pdl=pdl, cta_group=cta_group)


def _make_mxfp8_gemm(
    cache: _KernelCache,
    name_tag: str,
    dt_out: str,
    a_major: str,
    b_major: str,
    m: int,
    n: int,
    k: int,
    *,
    dt_bias: str | None = None,
    pdl: bool = False,
):
    """Block-scaled OCP MXFP8 (E4M3 + UE8M0) GEMM for ``fwd`` (K/K), ``dX`` (K/N), or ``dW`` (M/N)."""
    raster_regime = "N" if int(n) <= int(m) else "M"
    use_pdl = bool(pdl)

    def _build():
        from ..dsl import MX8, dims, f32, kernel

        M, N, K = dims(M=int(m), N=int(n), K=int(k))
        TA = MX8.along(K)[M, K] if a_major == "K" else MX8.along(K)[M, K].major(M)
        TB = MX8.along(K)[N, K] if b_major == "K" else MX8.along(K)[N, K].major(N)
        TC = _dsl_type(dt_out)
        pins = [({"pdl": True}, "native PDL")] if use_pdl else ()
        pdl_tag = "_pdl" if use_pdl else ""

        if dt_bias is not None:
            TBIAS = _dsl_type(dt_bias)

            @kernel(
                name=f"ag_mx8_{name_tag}_{a_major}{b_major}_{raster_regime}_bias_{dt_bias}_{dt_out}{pdl_tag}",
                pins=pins,
            )
            def fn_b(a: TA, b: TB, bias: TBIAS[N]):
                acc = a @ b.T + f32(bias)
                return {"c": _round_out(acc, dt_out, TC)}

            return fn_b

        @kernel(name=f"ag_mx8_{name_tag}_{a_major}{b_major}_{raster_regime}_{dt_out}{pdl_tag}", pins=pins)
        def fn(a: TA, b: TB):
            acc = a @ b.T
            return {"c": _round_out(acc, dt_out, TC)}

        return fn

    return cache.get_or_compile(
        ("mx8_gemm", a_major, b_major, dt_out, dt_bias, use_pdl, raster_regime),
        _build,
    )


def _make_mxfp8_dw_splitk(
    cache: _KernelCache,
    m: int,
    n: int,
    k: int,
    *,
    pdl: bool = False,
    cta_group: int | None = None,
):
    """Dynamic Split-K MXFP8 MN-major ``dW`` GEMM writing FP32 partials ``c: F32[S, M, N]``."""
    use_pdl = bool(pdl)
    is_sm10x = _is_sm10x_target(cache._target_key)
    eff_cg = (2 if cta_group is None else int(cta_group)) if is_sm10x else 1

    def _build():
        from ..dsl import F32, MX8, dims, kernel

        M, N, K, S = dims(M=max(256, int(m)), N=max(256, int(n)), K=max(256, int(k)), S=4)
        pin_dict: dict[str, Any] = {"pdl": use_pdl}
        if is_sm10x:
            pin_dict["tcgen05.cta_group"] = eff_cg
        pdl_tag = "_pdl" if use_pdl else ""
        cg_tag = f"_{eff_cg}cta" if is_sm10x else ""

        @kernel(name=f"ag_mx8_dw_splitk{cg_tag}{pdl_tag}", pins=[(pin_dict, "wave-optimal split-K dW")])
        def fn(
            a: MX8.along(K)[M, K].major(M),
            b: MX8.along(K)[N, K].major(N),
        ):
            return {"c": F32[S, M, N](a @ b.T)}

        return fn

    return cache.get_or_compile(("mx8_dw_splitk", use_pdl, eff_cg), _build)


def _make_dual_quantize(
    cache: _KernelCache,
    r: int,
    c: int,
    *,
    dt_in: str = "bfloat16",
    pdl: bool = False,
    with_colsum: bool = False,
):
    """Dual-orientation MXFP8 quantizer emitting ``(qr, qr_sf, qc, qc_sf[, cs])`` in a single BF16/FP16 read."""
    if dt_in not in ("bfloat16", "float16"):
        raise TypeError(f"_make_dual_quantize expects dt_in in ('bfloat16', 'float16'), got {dt_in!r}")
    use_pdl = bool(pdl)
    use_cs = bool(with_colsum)

    def _build():
        from ..dsl import MX8, dims, ex, kernel

        R, C = dims(R=max(256, int(r)), C=max(256, int(c)))
        TI = _dsl_type(dt_in)
        pins = [({"pdl": True}, "native PDL")] if use_pdl else ()
        dt_tag = "" if dt_in == "bfloat16" else "_f16"
        pdl_tag = "_pdl" if use_pdl else ""

        if use_cs:

            @kernel(name=f"ag_mx8_dualq{dt_tag}_cs{pdl_tag}", pins=pins)
            def fn_cs(x: TI[R, C]):
                return {
                    "qr": MX8.along(C)(x),
                    "qc": MX8.along(R)(x),
                    "cs": ex.sum(ex.col_blocks(x, 32), axis=0),
                }

            return fn_cs

        @kernel(name=f"ag_mx8_dualq{dt_tag}{pdl_tag}", pins=pins)
        def fn(x: TI[R, C]):
            return {"qr": MX8.along(C)(x), "qc": MX8.along(R)(x)}

        return fn

    return cache.get_or_compile(("mx8_dualq", dt_in, use_pdl, use_cs), _build)


def _make_qrows(
    cache: _KernelCache,
    r: int,
    c: int,
    *,
    dt_in: str = "bfloat16",
    pdl: bool = False,
):
    """Row-wise MXFP8 quantizer emitting ``(q, q_sf)`` along the contiguous column dimension."""
    if dt_in not in ("bfloat16", "float16"):
        raise TypeError(f"_make_qrows expects dt_in in ('bfloat16', 'float16'), got {dt_in!r}")
    use_pdl = bool(pdl)

    def _build():
        from ..dsl import MX8, dims, kernel

        R, C = dims(R=max(256, int(r)), C=max(256, int(c)))
        TI = _dsl_type(dt_in)
        pins = [({"pdl": True}, "native PDL")] if use_pdl else ()
        dt_tag = "" if dt_in == "bfloat16" else "_f16"
        pdl_tag = "_pdl" if use_pdl else ""

        @kernel(name=f"ag_mx8_qrows{dt_tag}{pdl_tag}", pins=pins)
        def fn(x: TI[R, C]):
            return {"q": MX8.along(C)(x)}

        return fn

    return cache.get_or_compile(("mx8_qrows", dt_in, use_pdl), _build)


def _make_qcols(
    cache: _KernelCache,
    r: int,
    c: int,
    *,
    dt_in: str = "bfloat16",
    pdl: bool = False,
):
    """Column-wise MXFP8 quantizer emitting ``(q, q_sf)`` along the row dimension."""
    if dt_in not in ("bfloat16", "float16"):
        raise TypeError(f"_make_qcols expects dt_in in ('bfloat16', 'float16'), got {dt_in!r}")
    use_pdl = bool(pdl)

    def _build():
        from ..dsl import MX8, dims, kernel

        R, C = dims(R=max(256, int(r)), C=max(256, int(c)))
        TI = _dsl_type(dt_in)
        pins = [({"pdl": True}, "native PDL")] if use_pdl else ()
        dt_tag = "" if dt_in == "bfloat16" else "_f16"
        pdl_tag = "_pdl" if use_pdl else ""

        @kernel(name=f"ag_mx8_qcols{dt_tag}{pdl_tag}", pins=pins)
        def fn(x: TI[R, C]):
            return {"q": MX8.along(R)(x)}

        return fn

    return cache.get_or_compile(("mx8_qcols", dt_in, use_pdl), _build)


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

    def _build():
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

        return fn

    return _global_get_or_compile(
        cache,
        key,
        target=target,
        target_key=_resolve_target_key(target),
        allow_spill=allow_spill,
        build_prog=_build,
    )


def _make_accum_scale_kernel(
    cache: dict[tuple[Any, ...], Any],
    narrow: bool,
    *,
    target: str | None,
    allow_spill: bool,
):
    """In-place FP32 gradient scaling ``acc_out = acc * scale``."""
    key = ("accum_scale", narrow)

    def _build():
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

        return fn

    return _global_get_or_compile(
        cache,
        key,
        target=target,
        target_key=_resolve_target_key(target),
        allow_spill=allow_spill,
        build_prog=_build,
    )


