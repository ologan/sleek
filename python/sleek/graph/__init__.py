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
    "ArenaLayout": ("._planners", "ArenaLayout"),
    "GraphTrace": (".parameterized", "GraphTrace"),
    "ParameterizedGraph": (".parameterized", "ParameterizedGraph"),
    "plan_liveness_arena": ("._planners", "plan_liveness_arena"),
    "plan_progressive_chunks": ("._planners", "plan_progressive_chunks"),
    "register_kernel_parameterizer": (".parameterized", "register_kernel_parameterizer"),
    "WhileGraphRunner": (".conditional", "WhileGraphRunner"),
    "IfElseGraphRunner": ("._facade", "IfElseGraphRunner"),
    "capture": ("._facade", "capture"),
    "if_": ("._facade", "if_"),
    "select_while_strategy": ("._facade", "select_while_strategy"),
    "while_": ("._facade", "while_"),
    "DecodeWhileRunner": (".conditional", "DecodeWhileRunner"),
    "PredicateWhileRunner": (".conditional", "PredicateWhileRunner"),
    "PingPongWhileRunner": (".conditional", "PingPongWhileRunner"),
    "BudgetedWhileRunner": (".conditional", "BudgetedWhileRunner"),
    "IfGraphRunner": (".conditional", "IfGraphRunner"),
    "StageSpec": (".conditional", "StageSpec"),
    "StagedConditionalGraphRunner": (".conditional", "StagedConditionalGraphRunner"),
    "StagedConditionalPlan": (".conditional", "StagedConditionalPlan"),
    "StagedIfGraphRunner": (".conditional", "StagedIfGraphRunner"),
    "StagedIfPlan": (".conditional", "StagedIfPlan"),
    "CONDITIONAL_OVERHEAD_THRESHOLD_US": (".conditional", "CONDITIONAL_OVERHEAD_THRESHOLD_US"),
    "advise_conditional_body_latency": (".conditional", "advise_conditional_body_latency"),
    "validate_conditional_graph_spec": (".conditional", "validate_conditional_graph_spec"),
    "build_while_graph": (".conditional", "build_while_graph"),
    "build_decode_while_graph": (".conditional", "build_decode_while_graph"),
    "build_predicate_while_graph": (".conditional", "build_predicate_while_graph"),
    "build_pingpong_while_graph": (".conditional", "build_pingpong_while_graph"),
    "build_budgeted_while_graph": (".conditional", "build_budgeted_while_graph"),
    "build_if_graph": (".conditional", "build_if_graph"),
    "build_staged_conditional_graph": (".conditional", "build_staged_conditional_graph"),
    "build_staged_if_graph": (".conditional", "build_staged_if_graph"),
    "plan_staged_conditional_graph": (".conditional", "plan_staged_conditional_graph"),
    "plan_staged_if_graph": (".conditional", "plan_staged_if_graph"),
    "conditional_while_available": (".conditional", "conditional_while_available"),
}

__all__ = [
    "ArenaLayout",
    "Block",
    "BudgetedWhileRunner",
    "BufferPlacement",
    "CONDITIONAL_OVERHEAD_THRESHOLD_US",
    "DecodeWhileRunner",
    "GraphTrace",
    "IfElseGraphRunner",
    "IfGraphRunner",
    "LocalDispatchScope",
    "ParameterizationError",
    "ParameterizedGraph",
    "PingPongWhileRunner",
    "PredicateWhileRunner",
    "ScheduledOp",
    "SlabPlan",
    "StageSpec",
    "StagedConditionalGraphRunner",
    "StagedConditionalPlan",
    "StagedIfGraphRunner",
    "StagedIfPlan",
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
    "advise_conditional_body_latency",
    "align_up",
    "build_budgeted_while_graph",
    "build_decode_while_graph",
    "build_if_graph",
    "build_pingpong_while_graph",
    "build_predicate_while_graph",
    "build_staged_conditional_graph",
    "build_staged_if_graph",
    "build_while_graph",
    "capture",
    "ceil_div",
    "check_step_graph_budget",
    "conditional_while_available",
    "if_",
    "plan_liveness_arena",
    "plan_progressive_chunks",
    "plan_staged_conditional_graph",
    "plan_staged_if_graph",
    "register_kernel_parameterizer",
    "select_while_strategy",
    "sym_max",
    "sym_min",
    "validate_conditional_graph_spec",
    "while_",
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
