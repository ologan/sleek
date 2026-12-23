# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Internal package implementing continuous-batching Paged-KV, W4A16, and dual-die serving."""
from __future__ import annotations

from ..tp import SimulatedTPTeam, TPGroup
from ._engine import ContinuousBatchEngine
from ._sampler import (
    _INV_2POW24_HEX,
    _LOG2E_HEX,
    _NEG_INF_HEX,
    _SCALE_2POW24_HEX,
    GpuSampler,
    _get_greedy_sampler_kernel,
    _get_topkp_sampler_kernel,
    gpu_sample_greedy_ptx,
    gpu_sample_top_k_p_ptx,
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
    "SimulatedTPTeam",
    "TPGroup",
    "gpu_sample_greedy_ptx",
    "gpu_sample_top_k_p_ptx",
]
