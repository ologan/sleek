# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``sleek.memory``: L1 Protocol-only arena, workspace, device preset, and slab-plan visualizer.

Layer invariant: imports strictly L0–L1 modules (never ``sleek.autograd``, ``sleek.ssm``,
``sleek.models``, ``sleek.graph``, or ``sleek.dsl``).
"""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "Arena": ("._arena", "Arena"),
    "Layout": ("._arena", "Layout"),
    "Region": ("._arena", "Region"),
    "VmmArena": ("._arena", "VmmArena"),
    "Plan": ("._plan", "Plan"),
    "PlannedStorage": ("._plan", "PlannedStorage"),
    "active": ("._plan", "active"),
    "device_preset": ("._plan", "device_preset"),
    "device_record": ("._plan", "device_record"),
    "planning": ("._plan", "planning"),
    "show": ("._viz", "show"),
    "MemoryPlan": ("._workspace", "MemoryPlan"),
    "Workspace": ("._workspace", "Workspace"),
    "WorkspacePlacement": ("._workspace", "WorkspacePlacement"),
    "plan": ("._workspace", "plan"),
    "preset": ("._workspace", "preset"),
}


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "Arena",
    "Layout",
    "MemoryPlan",
    "Plan",
    "PlannedStorage",
    "Region",
    "VmmArena",
    "Workspace",
    "WorkspacePlacement",
    "active",
    "device_preset",
    "device_record",
    "plan",
    "planning",
    "preset",
    "show",
]
