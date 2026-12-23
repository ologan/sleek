# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Thread-safe batch-invariant deterministic execution context for ``sleek.torch``.

Enables deterministic, batch-size-invariant execution across Sleek's PyTorch ops
(``splitk_bf16_gemm``, ``splitk_fp8_blockwise_gemm``, ``attention``, ``mamba2_ssd_chunk_scan``,
``fp8_blockwise_gemm``, ``fp8_blockwise_grouped_gemm``) with full ``torch.compile(fullgraph=True)``
compatibility (backed by ``threading.local`` so Dynamo tracks guard invalidation with zero graph
breaks) and graceful runtime signature inspection for core kwargs (``batch_invariant``,
``deterministic``).
"""
from __future__ import annotations

import contextlib
import inspect
import threading
import weakref
from typing import Any

from ._common import _assume_const

_TLS = threading.local()
_SIG_CACHE_LOCK = threading.Lock()
_SIG_PARAM_CACHE: weakref.WeakKeyDictionary[Any, frozenset[str]] = weakref.WeakKeyDictionary()


def is_batch_invariant_enabled() -> bool:
    """Return ``True`` when batch-invariant deterministic mode is active in the current thread."""
    return bool(getattr(_TLS, "enabled", False))


def is_batch_invariant_strict() -> bool:
    """Return ``True`` when strict batch-invariance checks are active in the current thread."""
    return bool(getattr(_TLS, "strict", False))


def set_batch_invariant(enabled: bool = True, *, strict: bool = False) -> bool:
    """Imperatively set batch-invariant mode for the current thread; returns previous enabled state."""
    if not isinstance(enabled, bool):
        raise TypeError(f"sleek.torch.set_batch_invariant: enabled must be bool, got {type(enabled).__name__}")
    if not isinstance(strict, bool):
        raise TypeError(f"sleek.torch.set_batch_invariant: strict must be bool, got {type(strict).__name__}")
    prev = is_batch_invariant_enabled()
    _TLS.enabled = enabled
    _TLS.strict = strict if enabled else False
    return prev


class _BatchInvarianceContext(contextlib.ContextDecorator):
    """Reusable context manager / decorator toggling Sleek batch-invariant execution."""

    def __init__(self, enabled: bool = True, *, strict: bool = False) -> None:
        if not isinstance(enabled, bool):
            raise TypeError(
                f"sleek.torch.enable_batch_invariance: enabled must be bool, got {type(enabled).__name__}"
            )
        if not isinstance(strict, bool):
            raise TypeError(
                f"sleek.torch.enable_batch_invariance: strict must be bool, got {type(strict).__name__}"
            )
        self._enabled = enabled
        self._strict = strict if enabled else False
        self._stack: list[tuple[bool, bool]] = []

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def strict(self) -> bool:
        return self._strict

    def __enter__(self) -> _BatchInvarianceContext:
        prev = (is_batch_invariant_enabled(), is_batch_invariant_strict())
        self._stack.append(prev)
        _TLS.enabled = self._enabled
        _TLS.strict = self._strict
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._stack:
            prev_en, prev_st = self._stack.pop()
            _TLS.enabled = prev_en
            _TLS.strict = prev_st


def enable_batch_invariance(enabled: bool = True, *, strict: bool = False) -> _BatchInvarianceContext:
    """Context manager / decorator enabling batch-invariant deterministic execution in ``sleek.torch``.

    Example::

        with sleek.torch.enable_batch_invariance():
            y = sleek.torch.splitk_bf16_gemm(a, b)
            o = sleek.torch.attention(q, k, v, causal=True)
    """
    return _BatchInvarianceContext(enabled=enabled, strict=strict)


def resolve_batch_invariant(explicit: bool | None = None, *, fn_name: str = "sleek.torch") -> bool:
    """Resolve effective batch-invariance flag from an explicit per-call override or active context."""
    if explicit is not None:
        if not isinstance(explicit, bool):
            raise TypeError(f"{fn_name}: batch_invariant must be bool or None, got {type(explicit).__name__}")
        return explicit
    return is_batch_invariant_enabled()


def _callable_param_names(fn: Any) -> frozenset[str]:
    """Return explicitly declared keyword-capable parameter names for ``fn`` (cached via WeakKeyDictionary)."""
    if fn is None:
        return frozenset()
    with _SIG_CACHE_LOCK:
        try:
            cached = _SIG_PARAM_CACHE.get(fn)
        except TypeError:
            cached = None
    if cached is not None:
        return cached
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return frozenset()
    names = frozenset(
        name
        for name, param in sig.parameters.items()
        if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    )
    with _SIG_CACHE_LOCK:
        try:
            _SIG_PARAM_CACHE[fn] = names
        except TypeError:
            pass
    return names


@_assume_const
def supports_kwarg(fn: Any, kwarg_name: str) -> bool:
    """Return ``True`` if ``fn`` explicitly accepts keyword parameter ``kwarg_name``."""
    return kwarg_name in _callable_param_names(fn)


def batch_invariant_extra_kwargs(
    fn: Any,
    enabled: bool,
    *,
    include_deterministic: bool = True,
) -> dict[str, Any]:
    """Build optional ``batch_invariant`` / ``deterministic`` kwargs supported by ``fn``'s live signature.

    Gracefully returns ``{}`` when ``enabled`` is ``False`` or when the underlying core kernel does
    not yet expose those parameters (preserving forward compatibility across Sleek core releases).
    """
    if not enabled or fn is None:
        return {}
    names = _callable_param_names(fn)
    extra: dict[str, Any] = {}
    if "batch_invariant" in names:
        extra["batch_invariant"] = True
    if include_deterministic and "deterministic" in names:
        extra["deterministic"] = True
    return extra


def resolve_splitk_batch_invariant(
    split_k: str | int,
    mode: str,
    *,
    batch_invariant: bool | None = None,
    fn_name: str = "sleek.torch.splitk",
) -> tuple[str | int, str, bool]:
    """Normalize ``(split_k, mode)`` for batch-invariant Split-K GEMM execution.

    Under batch-invariant mode:
      - ``mode`` must be ``"deterministic"`` (non-deterministic atomic ``"tma_reduce"`` is refused).
      - ``split_k="auto"`` is pinned to ``1`` so the K-reduction tree never varies with batch size ``M``.
    """
    eff_bi = resolve_batch_invariant(batch_invariant, fn_name=fn_name)
    if not eff_bi:
        return split_k, mode, False
    if mode != "deterministic":
        raise ValueError(
            f"{fn_name}: batch_invariant=True requires mode='deterministic' "
            f"(got mode={mode!r}; atomic 'tma_reduce' is not batch-invariant)"
        )
    eff_sk: str | int = 1 if (isinstance(split_k, str) and split_k == "auto") else split_k
    return eff_sk, "deterministic", True


def resolve_blockwise_batch_invariant(
    backend: str,
    *,
    batch_invariant: bool | None = None,
    core_fn: Any = None,
    fn_name: str = "sleek.torch.fp8_blockwise",
) -> tuple[str, bool]:
    """Normalize ``backend`` for batch-invariant FP8 blockwise dense/grouped GEMM execution.

    When ``backend == "auto"`` and the core kernel does not yet advertise native ``batch_invariant``
    selection, pins ``backend="warp_mma"`` so small batches (``M < 64``) and larger batches
    (``M >= 64``) never switch tensor-core backends mid-run.
    """
    eff_bi = resolve_batch_invariant(batch_invariant, fn_name=fn_name)
    if not eff_bi:
        return backend, False
    if backend == "auto" and not supports_kwarg(core_fn, "batch_invariant"):
        return "warp_mma", True
    return backend, True


def resolve_attention_batch_invariant(
    *,
    nondet_dq: bool,
    fast_softmax: bool,
    batch_invariant: bool | None = None,
    fn_name: str = "sleek.torch.attention",
) -> tuple[bool, bool, bool]:
    """Validate and normalize attention determinism flags under batch-invariant mode."""
    eff_bi = resolve_batch_invariant(batch_invariant, fn_name=fn_name)
    if not eff_bi:
        return nondet_dq, fast_softmax, False
    if nondet_dq:
        raise ValueError(f"{fn_name}: batch_invariant=True is incompatible with nondet_dq=True")
    if fast_softmax:
        raise ValueError(f"{fn_name}: batch_invariant=True is incompatible with fast_softmax=True")
    return False, False, True


__all__ = [
    "batch_invariant_extra_kwargs",
    "enable_batch_invariance",
    "is_batch_invariant_enabled",
    "is_batch_invariant_strict",
    "resolve_attention_batch_invariant",
    "resolve_batch_invariant",
    "resolve_blockwise_batch_invariant",
    "resolve_splitk_batch_invariant",
    "set_batch_invariant",
    "supports_kwarg",
]
