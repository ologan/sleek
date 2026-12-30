# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Layer-0 pure-stdlib CPU worker budget resolver honoring environment limits.

Environment precedence for ceiling (``env_cpu_limit``):
  1. ``SLEEK_CPU_LIMIT`` (explicit caller/sub-stage cap)
  2. Caller ``default`` (default ``7``).

When ``max_workers(requested=None)`` is called with no explicit count, an optional
``SLEEK_DEFAULT_WORKERS`` env var (e.g. ``1`` inside ``pytest-xdist`` workers) caps
the automatic worker count without rejecting explicit ``requested=N`` calls.
"""
from __future__ import annotations

import os

__all__ = [
    "DEFAULT_CPU_LIMIT",
    "MAX_WORKERS_OUTSIDE_CPU_HOLD",
    "available_cpus",
    "effective_cpu_limit",
    "env_cpu_limit",
    "max_workers",
    "worker_limit",
]

DEFAULT_CPU_LIMIT: int = 7
MAX_WORKERS_OUTSIDE_CPU_HOLD: int = DEFAULT_CPU_LIMIT


def _parse_pos_int(raw: str | None) -> int | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if s.isdigit():
        val = int(s)
        if val >= 1:
            return val
    return None


def available_cpus() -> int:
    """Return the count of logical CPUs available to this process (>= 1)."""
    try:
        if hasattr(os, "sched_getaffinity"):
            n = len(os.sched_getaffinity(0))
            if n >= 1:
                return n
    except OSError:
        pass
    return max(1, int(os.cpu_count() or 4))


def env_cpu_limit() -> int | None:
    """Return active environment CPU slot budget, or ``None`` if no limit env var is set."""
    return _parse_pos_int(os.environ.get("SLEEK_CPU_LIMIT"))


def effective_cpu_limit(default: int = DEFAULT_CPU_LIMIT) -> int:
    """Return the effective positive CPU worker limit from environment or ``default``."""
    env_lim = env_cpu_limit()
    if env_lim is not None:
        return env_lim
    return max(1, int(default))


def max_workers(
    requested: int | None = None,
    *,
    default: int = DEFAULT_CPU_LIMIT,
    cap_by_cpu_count: bool = True,
) -> int:
    """Resolve safe parallel worker count (>= 1) honoring environment CPU limits and CPU count."""
    limit = effective_cpu_limit(default=default)
    if requested is None:
        auto_cap = _parse_pos_int(os.environ.get("SLEEK_DEFAULT_WORKERS"))
        workers = min(limit, auto_cap) if auto_cap is not None else limit
    else:
        workers = min(max(1, int(requested)), limit)
    if cap_by_cpu_count:
        workers = min(workers, available_cpus())
    return max(1, int(workers))


def worker_limit() -> tuple[int, str]:
    """Return ``(max_workers, reason)`` honoring ``SLEEK_CPU_LIMIT`` or ``MAX_WORKERS_OUTSIDE_CPU_HOLD``."""
    raw = os.environ.get("SLEEK_CPU_LIMIT")
    if raw is not None:
        s = raw.strip()
        if not (s.isascii() and s.isdigit()) or int(s) < 1:
            raise RuntimeError(f"SLEEK_CPU_LIMIT={s!r}: expected a positive ASCII integer")
        return int(s), f"SLEEK_CPU_LIMIT={s}"
    return MAX_WORKERS_OUTSIDE_CPU_HOLD, "default CPU worker limit"
