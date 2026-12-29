# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared target/SM queries, cubin LRU cache registry, and compile/load helpers for ``sleek.autograd._kernels``."""
from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

from ... import _capture, ptx as _ptx_mod
from ..._errors import CaptureError
from ...ptx import (
    _TARGET_DEFAULT_SMS,
    _probe_live_device_cap_and_sms,
    compile_ptx_to_cubin,
    dtype_name,
    emit_cta_reduce_sum_256,
    emit_warp_reduce_sum,
    f32_hex,
    get_native_kernel,
    is_sm10x_target,
    ptx_version_for,
    resolve_sm_count,
    resolve_stream,
    resolve_target,
    supports_f32x2,
    supports_pdl,
    supports_v8_256b,
)

# Backwards-compatible private aliases (formerly local to _fast_norms.py)
_ln_ptx_version = ptx_version_for
_supports_v8_256b = supports_v8_256b

_PTX_LRU_CACHES: list[Any] = []


def cached_cubin(maxsize: int = 128) -> Callable[[Callable[..., Any]], Any]:
    """Apply ``functools.lru_cache`` and register the wrapper for ``clear_autograd_kernel_cache()``."""

    def _decorator(fn: Callable[..., Any]) -> Any:
        wrapped = functools.lru_cache(maxsize=maxsize)(fn)
        _PTX_LRU_CACHES.append(wrapped)
        return wrapped

    return _decorator


def ptx_cubin_cache_currsize() -> int:
    """Return total live entries across all registered ``autograd._kernels`` cubin LRU caches."""
    total = 0
    for fn in _PTX_LRU_CACHES:
        info_fn = getattr(fn, "cache_info", None)
        if callable(info_fn):
            try:
                total += int(info_fn().currsize)
            except Exception:
                pass
    return total


def clear_ptx_cubin_caches() -> int:
    """Clear all registered ``autograd._kernels`` cubin LRU caches and return the entry count cleared."""
    cleared = 0
    for fn in _PTX_LRU_CACHES:
        info_fn = getattr(fn, "cache_info", None)
        if callable(info_fn):
            try:
                cleared += int(info_fn().currsize)
            except Exception:
                pass
        clear_fn = getattr(fn, "cache_clear", None)
        if callable(clear_fn):
            clear_fn()
    return cleared


def _query_device_sm_count() -> int | None:
    """Query active CUDA device SM count without creating a primary CUDA context or allocating VRAM."""
    live = _probe_live_device_cap_and_sms()
    return int(live[2]) if live is not None else None


def fast_norm_max_ctas(
    m: int | None = None,
    *,
    num_sms: int | None = None,
    target: str | None = None,
    ctas_per_sm: int = 2,
) -> int:
    """Return dynamic CTA cap ``max(64, ctas_per_sm * num_sms)`` (optionally capped at ``m``).

    Scales to device SM count across RTX 5070 Ti (70 SMs -> 140 CTAs), B200 (148 SMs -> 296 CTAs),
    and B300 (160 SMs -> 320 CTAs) while remaining >= 64 on all targets.
    """
    eff_sms = resolve_sm_count(target=target, num_sms=num_sms)
    cap = max(64, int(ctas_per_sm) * int(eff_sms)) if eff_sms > 0 else 64
    if m is not None:
        return min(int(m), cap)
    return cap


FAST_NORM_MAX_CTAS: int = fast_norm_max_ctas()


def compile_cubin(
    gen_fn: Callable[..., tuple[str, str]],
    target: str,
    /,
    *,
    allow_spill: bool = False,
    lint: bool = True,
    **kwargs: Any,
) -> tuple[str, bytes, dict[str, int], str]:
    """Generate PTX via ``gen_fn`` and compile/spill-check/lint into a cubin."""
    kwargs.setdefault("target", target)
    kname, ptx = gen_fn(**kwargs)
    cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill, lint=lint)
    return kname, cubin, stats, ptx


def load_native_kernel(
    cache_key: tuple[Any, ...],
    compile_fn: Callable[..., tuple[str, bytes, dict[str, int], str]],
    *args: Any,
    namespace: str = "fast_norms",
    attrs: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Compile (via cached ``compile_fn``) and fetch/cache a ``NativeKernel``, attaching optional metadata attrs."""
    full_key = _ptx_mod.native_kernel_cache_key(namespace, cache_key)
    nk = _ptx_mod._NATIVE_KERNEL_CACHE.get(full_key)
    if nk is None:
        if _capture.depth > 0:
            raise CaptureError(
                f"Native kernel {full_key!r} was not warmed before CUDA Graph capture; "
                "warm up outside sleek.cuda.graph(...) first."
            )
        kn, cubin, _, _ = compile_fn(*args, **kwargs)
        nk = get_native_kernel(namespace, cache_key, kn, cubin)
    if attrs:
        for k, v in attrs.items():
            setattr(nk, k, v)
    return nk


def elem_bytes(dt: str) -> int:
    """Return element width in bytes for ``bfloat16``/``float16`` (2) or ``float32`` (4)."""
    if dt == "float32":
        return 4
    if dt in ("bfloat16", "float16"):
        return 2
    raise TypeError(f"Unsupported element dtype {dt!r} (expected float32, bfloat16, or float16)")


def elem_shift(dt: str) -> int:
    """Return log2 element byte shift for ``bfloat16``/``float16`` (1) or ``float32`` (2)."""
    if dt == "float32":
        return 2
    if dt in ("bfloat16", "float16"):
        return 1
    raise TypeError(f"Unsupported element dtype {dt!r} (expected float32, bfloat16, or float16)")


__all__ = [
    "FAST_NORM_MAX_CTAS",
    "_TARGET_DEFAULT_SMS",
    "_ln_ptx_version",
    "_query_device_sm_count",
    "_supports_v8_256b",
    "cached_cubin",
    "clear_ptx_cubin_caches",
    "compile_cubin",
    "compile_ptx_to_cubin",
    "dtype_name",
    "elem_bytes",
    "elem_shift",
    "emit_cta_reduce_sum_256",
    "emit_warp_reduce_sum",
    "f32_hex",
    "fast_norm_max_ctas",
    "get_native_kernel",
    "is_sm10x_target",
    "load_native_kernel",
    "ptx_cubin_cache_currsize",
    "ptx_version_for",
    "resolve_sm_count",
    "resolve_stream",
    "resolve_target",
    "supports_f32x2",
    "supports_pdl",
    "supports_v8_256b",
]


def load_named_cubin_kernel(namespace: str, key: tuple[Any, ...], kernel_name: str, cubin: bytes):
    """Single shared loader wrapping :func:`sleek.ptx.get_native_kernel` for autograd and ``torch._optim``."""
    from ...ptx import get_native_kernel

    return get_native_kernel(namespace, key, kernel_name, cubin)
