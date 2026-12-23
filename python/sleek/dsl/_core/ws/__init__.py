# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarative unified SM100/SM103 ``tcgen05`` and SM120 desk schedule &
resource model plus Peled POR explicit-state BFS interleaving verifier.

Facade re-exporting symbols from ``ws.spec``, ``ws.verify``, ``ws.tcgen05_gemm``,
``ws.tcgen05_attn``, and ``ws.tcgen05_attn_lowp``.
Strictly standard-library Python: no ``cutlass``, ``torch``, or ``numpy`` imports.
"""
from __future__ import annotations

from .tcgen05_attn import (
    build_desk_attn_spec,
    build_tcgen05_attn_2cta_spec,
    build_tcgen05_attn_spec,
    build_tcgen05_attn_ring_spec,
)
from .tcgen05_attn_lowp import build_tcgen05_attn_lowp_spec
from .spec import (
    TCGEN05_MAX_CTA_THREADS,
    TCGEN05_MAX_REGS,
    TCGEN05_MIN_REGS,
    TCGEN05_REG_POOL,
    TCGEN05_RUBIN_EXCLUSIVE_TMEM_COLS,
    TCGEN05_RUBIN_TMEM_COLS,
    TCGEN05_VALID_TMEM_COLS,
    _TC_CHAN_KINDS,
    _TC_CHAN_SCOPES,
    _TC_CTA_SCOPES,
    _TC_ROLE_KINDS,
    _TC_STEP_OPS,
    _TC_TMEM_LAYOUTS,
    NamedBarrierSpec,
    RoleSchedule,
    SchedStep,
    Tcgen05Channel,
    Tcgen05Role,
    Tcgen05Spec,
    TmemPacker,
    TmemResident,
    _ranges_overlap,
    _spec_prog_name,
    pack_roles,
    tcgen05_sf_tmem_cols,
    tmem_alloc_chunks,
    tmem_needs_exclusive,
    tmem_round_up_cols,
)
from .tcgen05_gemm import (
    build_desk_gemm_spec,
    build_grouped_gemm_spec,
    build_tcgen05_chain_spec,
    build_tcgen05_gemm_spec,
    build_tcgen05_grouped_spec,
    build_warpspeed_spec,
)
from .tmem_plan import (
    TmemAuxRequest,
    TmemBufferPlan,
    TmemSlot,
    plan_tmem_layout,
)

__all__ = [
    "TCGEN05_MAX_CTA_THREADS",
    "TCGEN05_MAX_REGS",
    "TCGEN05_MIN_REGS",
    "TCGEN05_REG_POOL",
    "TCGEN05_RUBIN_EXCLUSIVE_TMEM_COLS",
    "TCGEN05_RUBIN_TMEM_COLS",
    "TCGEN05_VALID_TMEM_COLS",
    "NamedBarrierSpec",
    "RoleSchedule",
    "SchedStep",
    "Tcgen05Channel",
    "Tcgen05Role",
    "Tcgen05Spec",
    "TmemPacker",
    "TmemResident",
    "TmemAuxRequest",
    "TmemSlot",
    "TmemBufferPlan",
    "plan_tmem_layout",
    "pack_roles",
    "tcgen05_sf_tmem_cols",
    "tmem_alloc_chunks",
    "tmem_needs_exclusive",
    "tmem_round_up_cols",
    "build_tcgen05_gemm_spec",
    "build_tcgen05_chain_spec",
    "build_tcgen05_attn_spec",
    "build_tcgen05_attn_ring_spec",
    "build_tcgen05_attn_2cta_spec",
    "build_tcgen05_attn_lowp_spec",
    "build_desk_attn_spec",
    "build_desk_gemm_spec",
    "build_warpspeed_spec",
    "build_grouped_gemm_spec",
    "build_tcgen05_grouped_spec",
]
