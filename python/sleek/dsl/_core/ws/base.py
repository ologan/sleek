# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified warp-specialization schedule IR facade and GEMM tunable space.

All warp-specialized skeletons across both SM100/SM103 (``tcgen05``) and SM120 desk targets
(clean-room GEMM, WarpSpeed 1-D TMA streaming, grouped GEMM, warp-MMA prefill attention) share
the single declarative ``Tcgen05Spec`` model and Peled POR explicit-state BFS verifier defined
in ``sleek.dsl._core.ws``.

Strictly standard-library Python: no ``cutlass``, ``torch``, or ``numpy`` imports.
"""
from __future__ import annotations

from . import (
    NamedBarrierSpec,
    RoleSchedule,
    SchedStep,
    TCGEN05_MAX_CTA_THREADS,
    TCGEN05_MAX_REGS,
    TCGEN05_MIN_REGS,
    TCGEN05_REG_POOL,
    TCGEN05_VALID_TMEM_COLS,
    Tcgen05Channel,
    Tcgen05Role,
    Tcgen05Spec,
    TmemResident,
    build_desk_attn_spec,
    build_desk_gemm_spec,
    build_grouped_gemm_spec,
    build_tcgen05_attn_spec,
    build_tcgen05_chain_spec,
    build_tcgen05_gemm_spec,
    build_warpspeed_spec,
    pack_roles,
)

SM120_REG_POOL = TCGEN05_REG_POOL
SM120_MAX_CTA_THREADS = TCGEN05_MAX_CTA_THREADS
SM120_MIN_REGS = TCGEN05_MIN_REGS
SM120_MAX_REGS = TCGEN05_MAX_REGS

__all__ = [
    "NamedBarrierSpec",
    "RoleSchedule",
    "SM120_MAX_CTA_THREADS",
    "SM120_MAX_REGS",
    "SM120_MIN_REGS",
    "SM120_REG_POOL",
    "SchedStep",
    "TCGEN05_MAX_CTA_THREADS",
    "TCGEN05_MAX_REGS",
    "TCGEN05_MIN_REGS",
    "TCGEN05_REG_POOL",
    "TCGEN05_VALID_TMEM_COLS",
    "Tcgen05Channel",
    "Tcgen05Role",
    "Tcgen05Spec",
    "TmemResident",
    "build_desk_attn_spec",
    "build_desk_gemm_spec",
    "build_grouped_gemm_spec",
    "build_tcgen05_attn_spec",
    "build_tcgen05_chain_spec",
    "build_tcgen05_gemm_spec",
    "build_warpspeed_spec",
    "gemm_tunable_space",
    "pack_roles",
]


def gemm_tunable_space(prog_name: str, plan) -> list[dict[str, object]]:
    """Generate legal candidate plan-pin overrides for auto-tuning a GEMM's warp specialization & schedule."""
    cands: list[dict[str, object]] = [{}]  # baseline default
    shape = plan["shape"]
    other_shape = "cooperative" if shape == "pingpong" else "pingpong"
    # 1. Schedule shape (pingpong vs cooperative)
    cands.append({"shape": other_shape})
    # 2. Tile schedule (static vs Blackwell CLC dynamic)
    if plan["tile_schedule"] == "static":
        cands.append({"tile_schedule": "clc"})
        cands.append({"tile_schedule": "direct"})
    elif plan["tile_schedule"] == "clc":
        cands.append({"tile_schedule": "static"})
        cands.append({"tile_schedule": "direct"})
    else:
        cands.append({"tile_schedule": "static"})
        cands.append({"tile_schedule": "clc"})
    # 3. PDL on/off + early LOAD_WARP PDL release
    cands.append({"pdl": not bool(plan.get("pdl"))})
    if bool(plan.get("pdl")):
        cands.append({"pdl": True, "pdl.release": "load" if plan.get("pdl.release") != "load" else "epilogue"})
    if plan["tile_schedule"] == "clc":
        if plan["shape"] == "cooperative":
            for r in (1, 2):
                if plan.get("tile_schedule.ring") != r:
                    cands.append({"tile_schedule.ring": r})
        elif plan.get("tile_schedule.ring") != 3:
            cands.append({"tile_schedule.ring": 3})
    # 4. Raster order (N vs M) and L2 tile swizzle (group sizes 2, 4, 8)
    to = tuple(plan["tile_order"])
    if to[0] == "raster" and to[1] in ("N", "M"):
        fast = to[1]
        other_fast = "M" if fast == "N" else "N"
        cands.append({"tile_order": ("raster", other_fast)})
        for swz in (2, 4, 8):
            cands.append({"tile_order": ("raster", fast, swz)})
            cands.append({"tile_order": ("raster", other_fast, swz)})
    # 5. Mainloop order (ldmatrix_first vs gemm_first)
    ml = plan.get("recipe.mainloop")
    if ml in ("ldmatrix_first", "gemm_first"):
        alt_ml = "gemm_first" if ml == "ldmatrix_first" else "ldmatrix_first"
        cands.append({"recipe.mainloop": alt_ml})
        if to[0] == "raster" and to[1] in ("N", "M"):
            for swz in (4, 8):
                cands.append({"recipe.mainloop": alt_ml, "tile_order": ("raster", to[1], swz)})
    # 6. Dense-sink epilogue stages (2 vs 4)
    for k, v in plan.fields.items():
        if k.startswith("sink.") and k.endswith(".epi_stage") and v in (2, 4):
            cands.append({k: 2 if v == 4 else 4})
    # 7. Combined CLC + PDL / CLC + gemm_first / CLC + swizzle (escapes register-spill cliffs while gaining CLC load balance)
    if plan["tile_schedule"] == "static" and not bool(plan.get("pdl")):
        cands.append({"tile_schedule": "clc", "pdl": True})
    if ml == "ldmatrix_first" and plan["tile_schedule"] == "static":
        cands.append({"tile_schedule": "clc", "recipe.mainloop": "gemm_first"})
    if to[0] == "raster" and to[1] in ("N", "M") and plan["tile_schedule"] == "static":
        cands.append({"tile_schedule": "clc", "tile_order": ("raster", "M" if to[1] == "N" else "N")})
        for swz in (4, 8):
            cands.append({"tile_schedule": "clc", "tile_order": ("raster", to[1], swz)})
    return cands
