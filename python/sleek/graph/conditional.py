# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Minimal allowlisted driver-JIT PTX (zero-``nvcc``) CUDA 12.4+/13.5 conditional graph helpers (``IF`` / ``SWITCH`` / ``WHILE``).

Uses the CUDA driver JIT's built-in ``.extern .func cudaGraphSetConditional`` binding directly inside
tiny clean-room PTX kernels loaded via ``NativeKernel`` (``cuModuleLoadData``), requiring zero ``nvcc``
or C++ toolchain at runtime and working out-of-the-box in wheel installs.
"""
from __future__ import annotations

from .. import cuda as cuda
from .._dtype import int32 as _int32  # noqa: F401
from .._tensor import Tensor as Tensor, from_numpy as from_numpy, zeros as zeros
from ..ptx import NativeKernel as NativeKernel, resolve_stream as resolve_stream
from ._cond_ptx import (
    CONDITIONAL_OVERHEAD_THRESHOLD_US as CONDITIONAL_OVERHEAD_THRESHOLD_US,
    PTX_CONDITIONAL_KERNELS as PTX_CONDITIONAL_KERNELS,
    _cond_kernels as _cond_kernels,
    _raw_graph as _raw_graph,
    _raw_stream as _raw_stream,
    _validate_while_child_graph as _validate_while_child_graph,
    advise_conditional_body_latency as advise_conditional_body_latency,
    conditional_while_available as conditional_while_available,
    validate_conditional_graph_spec as validate_conditional_graph_spec,
)
from ._if import (
    _VALID_STAGE_KINDS as _VALID_STAGE_KINDS,
    IfGraphRunner as IfGraphRunner,
    StagedConditionalGraphRunner as StagedConditionalGraphRunner,
    StagedConditionalPlan as StagedConditionalPlan,
    StagedIfGraphRunner as StagedIfGraphRunner,
    StagedIfPlan as StagedIfPlan,
    StageSpec as StageSpec,
    _require_flag_tensor as _require_flag_tensor,
    build_if_graph as build_if_graph,
    build_staged_conditional_graph as build_staged_conditional_graph,
    build_staged_if_graph as build_staged_if_graph,
    plan_staged_conditional_graph as plan_staged_conditional_graph,
    plan_staged_if_graph as plan_staged_if_graph,
)
from ._while import (
    BudgetedWhileRunner as BudgetedWhileRunner,
    DecodeWhileRunner as DecodeWhileRunner,
    PingPongWhileRunner as PingPongWhileRunner,
    PredicateWhileRunner as PredicateWhileRunner,
    WhileGraphRunner as WhileGraphRunner,
    build_budgeted_while_graph as build_budgeted_while_graph,
    build_decode_while_graph as build_decode_while_graph,
    build_pingpong_while_graph as build_pingpong_while_graph,
    build_predicate_while_graph as build_predicate_while_graph,
    build_while_graph as build_while_graph,
)

__all__ = [
    "BudgetedWhileRunner",
    "CONDITIONAL_OVERHEAD_THRESHOLD_US",
    "DecodeWhileRunner",
    "IfGraphRunner",
    "PTX_CONDITIONAL_KERNELS",
    "PingPongWhileRunner",
    "PredicateWhileRunner",
    "StageSpec",
    "StagedConditionalGraphRunner",
    "StagedConditionalPlan",
    "StagedIfGraphRunner",
    "StagedIfPlan",
    "WhileGraphRunner",
    "advise_conditional_body_latency",
    "build_budgeted_while_graph",
    "build_decode_while_graph",
    "build_if_graph",
    "build_pingpong_while_graph",
    "build_predicate_while_graph",
    "build_staged_conditional_graph",
    "build_staged_if_graph",
    "build_while_graph",
    "conditional_while_available",
    "plan_staged_conditional_graph",
    "plan_staged_if_graph",
    "validate_conditional_graph_spec",
]
