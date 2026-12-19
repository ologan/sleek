# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``sleek.graph``: Declarative ``StepGraph`` IR, static slab planning, and GPU ``StepGraphRunner``.

Importing ``sleek.graph`` loads only the Python standard library; IR types and the GPU runner are
resolved lazily on first attribute access (PEP 562).
"""
from __future__ import annotations

import importlib as _importlib

_LAZY: dict[str, tuple[str, str]] = {
    "TensorSpec": ("..dsl._core.graph.slabs", "TensorSpec"),
    "Block": ("..dsl._core.graph.slabs", "Block"),
    "ScheduledOp": ("..dsl._core.graph.slabs", "ScheduledOp"),
    "BufferPlacement": ("..dsl._core.graph.slabs", "BufferPlacement"),
    "SlabPlan": ("..dsl._core.graph.slabs", "SlabPlan"),
    "StepGraph": ("..dsl._core.graph.slabs", "StepGraph"),
    "StepGraphRunner": (".runner", "StepGraphRunner"),
    "check_step_graph_budget": (".runner", "check_step_graph_budget"),
}

__all__ = [
    "Block",
    "BufferPlacement",
    "ScheduledOp",
    "SlabPlan",
    "StepGraph",
    "StepGraphRunner",
    "TensorSpec",
    "check_step_graph_budget",
]


def __getattr__(name: str):
    spec = _LAZY.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = spec
    mod = _importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
