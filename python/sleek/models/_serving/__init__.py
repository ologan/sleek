# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Internal package implementing continuous-batching Paged-KV, W4A16, argmax, and speculative serving."""
from __future__ import annotations

from ..tp import SimulatedTPTeam, TPGroup
from ._engine import ContinuousBatchEngine
from ._sampler import (
    GpuSampler,
    argmax_batch,
    argmax_scratch_blocks,
    argmax_step,
    pos_add_i32,
)
from ._speculative import (
    SERVING_AOT_TARGETS,
    list_serving_aot_specs,
    precompile_serving_kernels,
    spec_prepare_verify,
)
from ._workspace import (
    _PWS_GEN,
    PagedWorkspace,
    RequestState,
    _QuantLayer,
    _QuantLinear,
)

__all__ = [
    "ContinuousBatchEngine",
    "GpuSampler",
    "PagedWorkspace",
    "RequestState",
    "SERVING_AOT_TARGETS",
    "SimulatedTPTeam",
    "TPGroup",
    "argmax_batch",
    "argmax_scratch_blocks",
    "argmax_step",
    "list_serving_aot_specs",
    "pos_add_i32",
    "precompile_serving_kernels",
    "spec_prepare_verify",
]
