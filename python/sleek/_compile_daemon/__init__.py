# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Machine-wide Unix-socket compile daemon (``sleekd``) with global CPU gating & longest-first queue.

Hard invariants:
  - Pure stdlib client/server framing (zero top-level ``cutlass`` or ``torch`` imports).
  - Refuses to connect, start, or spawn workers when ``SLEEK_AOT_OFFLINE=1`` / ``SLEEK_PRECOMPILED_ONLY=1``.
  - Enforces a single machine-wide CPU worker cap via ``sleek._cpu_budget``.
"""
from __future__ import annotations

from ._server import (
    CompileDaemon,
    DaemonConfig,
    daemon_offline_guard,
    default_socket_path,
    is_running,
    ping,
    rebuild_stale,
    record_recent,
    send_request,
    shutdown_daemon,
    status,
    submit_batch,
)

__all__ = [
    "CompileDaemon",
    "DaemonConfig",
    "daemon_offline_guard",
    "default_socket_path",
    "is_running",
    "ping",
    "record_recent",
    "rebuild_stale",
    "send_request",
    "shutdown_daemon",
    "status",
    "submit_batch",
]
