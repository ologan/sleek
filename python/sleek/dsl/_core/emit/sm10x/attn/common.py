# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared utilities for SM10x (``sm_100f`` / ``sm_103f``) ``tcgen05`` forward attention emitters."""
from __future__ import annotations

from ....base import TARGETS
from ....graph.program import ProgramGraph
from ....softmax_order import LN2_F32, LOG2_E_F32
from ....ws import Tcgen05Spec


def as_graph(prog) -> ProgramGraph:
    if isinstance(prog, ProgramGraph):
        return prog
    if hasattr(prog, "graph"):
        return prog.graph
    return prog.core


def slot_map(g: ProgramGraph, plan) -> dict[str, str]:
    rule = getattr(plan, "_selected_rule", None)
    binding = getattr(rule, "binding", None) if rule is not None else None
    if binding is not None and hasattr(binding, "slot_map"):
        return dict(binding.slot_map)
    from ....selection import select_kernel
    sel = select_kernel(g, TARGETS[g.target])
    sel_binding = getattr(sel, "binding", None)
    if sel_binding is not None and hasattr(sel_binding, "slot_map"):
        return dict(sel_binding.slot_map)
    return {}


def emit_tcgen05_attn_imports(w, *, use_clc: bool) -> None:
    """Emit standard CuTe / Blackwell ``tcgen05`` imports for forward attention kernels."""
    w("import cutlass.pipeline as pipeline")
    w("import cutlass.utils as utils")
    w("import cutlass.utils.blackwell_helpers as sm100_utils")
    w("from cutlass.cute.nvgpu import cpasync, tcgen05")
    if use_clc:
        w("from sleek.dsl._device.tile_scheduler import (")
        w("    TileGrid,")
        w("    TileScheduler,")
        w(")")
    w("")


def emit_staged_common_constants(
    w,
    *,
    is_2cta: bool,
    bm: int,
    bs: int,
    bd: int,
    epi_n: int,
    kv_stages: int,
    k_stages: int,
    v_stages: int,
    clc_stages: int,
    tmem_cols: int,
    threads: int,
    active_warps: int,
    regs_sm: int,
    regs_corr: int,
    regs_other: int,
    rmap: dict,
    tmem_bar,
    corr_bar,
    use_clc: bool,
    use_tma_o: bool,
    so_stages: int,
    pack_gqa: bool,
    attn_lpt: bool = False,
) -> None:
    """Emit the shared module-level constants for the 4-warpgroup staged 1-CTA / 2-CTA emitters."""
    w(f"LOG2_E = {LOG2_E_F32!r}")
    w(f"LN2 = {LN2_F32!r}")
    if is_2cta:
        w(f"BM_CTA = {bm}")
        w(f"BM_CL = {bm * 2}")
    else:
        w(f"BM = {bm}")
    w(f"BS = {bs}")
    w(f"BD = {bd}")
    w(f"EPI_N = {epi_n}")
    w(f"KV_STAGES = {kv_stages}")
    if k_stages != v_stages:
        w(f"K_STAGES = {k_stages}")
        w(f"V_STAGES = {v_stages}")
    if clc_stages > 1:
        w(f"CLC_STAGES = {clc_stages}")
    w(f"TMEM_COLS = {tmem_cols}")
    w(f"THREADS = {threads}")
    w(f"ACTIVE_WARPS = {active_warps}")
    w(f"REGS_SOFTMAX = {regs_sm}")
    w(f"REGS_CORR = {regs_corr}")
    w(f"REGS_OTHER = {regs_other}")
    w(f"S0_TMEM_COL = {rmap['tS0'].col_start}")
    w(f"P0_TMEM_COL = {rmap['tP0'].col_start}")
    w(f"S1_TMEM_COL = {rmap['tS1'].col_start}")
    w(f"P1_TMEM_COL = {rmap['tP1'].col_start}")
    w(f"O0_TMEM_COL = {rmap['tO0'].col_start}")
    w(f"O1_TMEM_COL = {rmap['tO1'].col_start}")
    w(f"TMEM_BAR_ID = {tmem_bar.barrier_id}")
    w(f"TMEM_BAR_THREADS = {tmem_bar.threads}")
    w(f"CORR_BAR_ID = {corr_bar.barrier_id}")
    w(f"CORR_BAR_THREADS = {corr_bar.threads}")
    w(f"USE_CLC = {use_clc}")
    w(f"USE_TMA_O = {use_tma_o}")
    if so_stages > 1:
        w(f"SO_STAGES = {so_stages}")
    if is_2cta:
        w(f"ATTN_LPT = {attn_lpt}")
    else:
        w(f"PACK_GQA = {pack_gqa}")
    w("")


__all__ = [
    "as_graph",
    "slot_map",
    "emit_tcgen05_attn_imports",
    "emit_staged_common_constants",
]
