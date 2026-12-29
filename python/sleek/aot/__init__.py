# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Clean Layer-2 AOT compilation facade replacing scattered ``precompile_*``/``list_*_aot_specs`` APIs.

``import sleek.aot`` is strictly stdlib-only (zero ``torch``, ``cutlass``, or higher-layer
static imports). All kernel-family adapters are resolved lazily via ``importlib``.
"""
from __future__ import annotations

from ._registry import (
    AOT_OFFLINE_ENV,
    AOT_RECORD_ENV,
    AOT_RECORD_SCHEMA,
    AotSpecEntry,
    list_registered,
    list_specs,
    prune,
    read_records,
    record,
    register,
    status,
    unregister,
    warm,
)

__all__ = [
    "AOT_OFFLINE_ENV",
    "AOT_RECORD_ENV",
    "AOT_RECORD_SCHEMA",
    "AotSpecEntry",
    "list_registered",
    "list_specs",
    "prune",
    "read_records",
    "record",
    "register",
    "status",
    "unregister",
    "warm",
]
