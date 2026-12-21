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
    "SymInt": (".sym", "SymInt"),
    "SymFloat": (".sym", "SymFloat"),
    "SymBool": (".sym", "SymBool"),
    "SymPtr": (".sym", "SymPtr"),
    "SymTensor": (".sym", "SymTensor"),
    "SymGuard": (".sym", "SymGuard"),
    "SymTraceContext": (".sym", "SymTraceContext"),
    "LocalDispatchScope": (".sym", "LocalDispatchScope"),
    "UnsafeConcretizationError": (".sym", "UnsafeConcretizationError"),
    "ParameterizationError": (".sym", "ParameterizationError"),
    "ceil_div": (".sym", "ceil_div"),
    "align_up": (".sym", "align_up"),
    "sym_min": (".sym", "sym_min"),
    "sym_max": (".sym", "sym_max"),
    "ArenaLayout": (".parameterized", "ArenaLayout"),
    "GraphTrace": (".parameterized", "GraphTrace"),
    "NativeKernel": (".parameterized", "NativeKernel"),
    "ParameterizedGraph": (".parameterized", "ParameterizedGraph"),
    "plan_liveness_arena": (".parameterized", "plan_liveness_arena"),
    "plan_progressive_chunks": (".parameterized", "plan_progressive_chunks"),
    "register_kernel_parameterizer": (".parameterized", "register_kernel_parameterizer"),
    "WhileGraphRunner": (".conditional", "WhileGraphRunner"),
    "DecodeWhileRunner": (".conditional", "DecodeWhileRunner"),
    "build_while_graph": (".conditional", "build_while_graph"),
    "build_decode_while_graph": (".conditional", "build_decode_while_graph"),
    "conditional_while_available": (".conditional", "conditional_while_available"),
}

__all__ = [
    "ArenaLayout",
    "Block",
    "BufferPlacement",
    "DecodeWhileRunner",
    "GraphTrace",
    "LocalDispatchScope",
    "NativeKernel",
    "ParameterizationError",
    "ParameterizedGraph",
    "ScheduledOp",
    "SlabPlan",
    "StepGraph",
    "StepGraphRunner",
    "SymBool",
    "SymFloat",
    "SymGuard",
    "SymInt",
    "SymPtr",
    "SymTensor",
    "SymTraceContext",
    "TensorSpec",
    "UnsafeConcretizationError",
    "WhileGraphRunner",
    "align_up",
    "build_decode_while_graph",
    "build_while_graph",
    "ceil_div",
    "check_step_graph_budget",
    "conditional_while_available",
    "plan_liveness_arena",
    "plan_progressive_chunks",
    "register_kernel_parameterizer",
    "sym_max",
    "sym_min",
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
