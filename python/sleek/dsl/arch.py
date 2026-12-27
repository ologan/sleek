# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Public Blackwell ISA capability & hardware-budget facade (``sleek.dsl.arch``).

Exposes Sleek's NVIDIA Blackwell architecture hierarchy (``BlackwellArch -> Sm10xArch -> Sm103Arch``
and ``BlackwellArch -> Sm12xArch -> Sm121Arch``), target descriptors, card specs, and structured
hardware resource budgets — purely on CPU with standard-library Python only.
"""
from __future__ import annotations

from typing import Any

from ._core.base import (
    CARDS,
    NEXTGEN_TARGETS,
    RUNTIME_TARGETS,
    TARGETS,
    Target,
    default_card_for,
)
from ._core.emit.arch import (
    BlackwellArch,
    Sm10xArch,
    Sm103Arch,
    Sm107Arch,
    Sm110Arch,
    Sm12xArch,
    Sm121Arch,
    arch_for_target,
)
from ._core.ws.spec import (
    TCGEN05_MAX_CTA_THREADS,
    TCGEN05_MAX_REGS,
    TCGEN05_MIN_REGS,
    TCGEN05_REG_POOL,
    TCGEN05_VALID_TMEM_COLS,
)


def hardware_budget(target: str | Target) -> dict[str, Any]:
    """Return a structured Blackwell hardware-resource & ISA-capability budget for ``target``."""
    arch = arch_for_target(target)
    t = arch.target
    card_key = default_card_for(t.arch)
    card_info = CARDS.get(card_key)
    return {
        "target": t.arch,
        "arch_class": type(arch).__name__,
        "family": t.family,
        "parent": t.parent,
        "compile_only": bool(arch.compile_only),
        "default_card": card_key,
        "card_name": getattr(card_info, "name", card_key),
        "smem_capacity_bytes": int(arch.smem_capacity),
        "max_cluster_smem_cap_bytes": int(t.max_cluster_smem_cap),
        "tmem_cols": int(t.tmem_cols),
        "cta_reg_pool": int(TCGEN05_REG_POOL),
        "max_cta_threads": int(TCGEN05_MAX_CTA_THREADS),
        "min_regs_per_thread": int(TCGEN05_MIN_REGS),
        "max_regs_per_thread": int(TCGEN05_MAX_REGS),
        "valid_tmem_cols": sorted(TCGEN05_VALID_TMEM_COLS) if t.tmem_cols > 0 else [],
        "mufu_ops_per_clk": int(arch.mufu_ops_per_clk),
        "has_tcgen05": bool(arch.has_tcgen05),
        "has_tmem": bool(arch.has_tmem),
        "supports_2cta": bool(getattr(arch, "supports_2cta", False)),
        "has_clc": bool(arch.has_clc),
        "has_pdl": bool(arch.has_pdl),
        "has_cvt_rs_bf16": bool(arch.has_cvt_rs_bf16),
        "has_redux_f32": bool(arch.has_redux_f32),
        "has_block_scaled_fp4": bool(arch.has_block_scaled_fp4),
        "has_ultra_fp4_k96": bool(arch.has_ultra_fp4_k96),
        "has_tma_reduce_store": bool(arch.has_tma_reduce_store),
        "has_ld_red_max": bool(arch.has_ld_red_max),
        "has_ptx95_trig_2pi": bool(arch.has_ptx95_trig_2pi),
        "has_ptx95_locality_sregs": bool(arch.has_ptx95_locality_sregs),
        "has_atom_b16": bool(arch.has_atom_b16),
        "has_atom_b128": bool(arch.has_atom_b128),
        "has_cp_wait_sync_restrict": bool(arch.has_cp_wait_sync_restrict),
        "has_trace_mark": bool(arch.has_trace_mark),
        "features": sorted(t.features),
    }


_DEFAULT_BLACKWELL_TARGETS = ("sm_120a", "sm_121a", "sm_100f", "sm_100a", "sm_103f", "sm_103a")
_NEXTGEN_TARGET_NAMES = ("sm_107f", "sm_107a", "sm_110f", "sm_110a")


def capability_matrix(
    targets: tuple[str, ...] | None = None,
    *,
    include_nextgen: bool = False,
) -> dict[str, dict[str, bool]]:
    """Return a structured Blackwell/Rubin/Thor ISA capability matrix (ptxas 13.5.79 verified)."""
    if targets is None:
        targets = (
            _DEFAULT_BLACKWELL_TARGETS + _NEXTGEN_TARGET_NAMES
            if include_nextgen
            else _DEFAULT_BLACKWELL_TARGETS
        )
    caps = (
        "compile_only",
        "has_tcgen05",
        "has_tmem",
        "supports_2cta",
        "has_clc",
        "has_pdl",
        "has_cvt_rs_bf16",
        "has_redux_f32",
        "has_block_scaled_fp4",
        "has_ultra_fp4_k96",
        "has_tma_reduce_store",
        "has_ld_red_max",
        "has_ptx95_trig_2pi",
        "has_ptx95_locality_sregs",
        "has_atom_b16",
        "has_atom_b128",
        "has_cp_wait_sync_restrict",
        "has_trace_mark",
    )
    out: dict[str, dict[str, bool]] = {}
    for tgt in targets:
        b = hardware_budget(tgt)
        out[tgt] = {c: bool(b[c]) for c in caps}
    return out


def describe_target(target: str | Target) -> str:
    """Return a concise human-readable summary of ISA capabilities & budgets for ``target``."""
    b = hardware_budget(target)
    flags = [
        k
        for k, v in (
            ("tcgen05", b["has_tcgen05"]),
            ("TMEM", b["has_tmem"]),
            ("2-CTA", b["supports_2cta"]),
            ("CLC", b["has_clc"]),
            ("PDL", b["has_pdl"]),
            ("cvt.rs.bf16", b["has_cvt_rs_bf16"]),
            ("redux.f32", b["has_redux_f32"]),
            ("FP4-block", b["has_block_scaled_fp4"]),
            ("FP4-K96", b["has_ultra_fp4_k96"]),
            ("TMA-reduce", b["has_tma_reduce_store"]),
            ("ld.red.max", b["has_ld_red_max"]),
            ("trig.2pi", b["has_ptx95_trig_2pi"]),
            ("loc-sregs", b["has_ptx95_locality_sregs"]),
            ("atom.b16/b128", b["has_atom_b16"] and b["has_atom_b128"]),
            ("trace.mark", b["has_trace_mark"]),
        )
        if v
    ]
    parent_s = f" (parent={b['parent']})" if b["parent"] else ""
    mode_s = ", compile-only" if b["compile_only"] else ""
    return (
        f"{b['target']} [{b['arch_class']}, family={b['family']}{mode_s}{parent_s}] — "
        f"card={b['card_name']}\n"
        f"  SMEM: {b['smem_capacity_bytes']:,} B ({b['smem_capacity_bytes'] / 1024:.1f} KiB) | "
        f"TMEM: {b['tmem_cols']} cols | RegPool: {b['cta_reg_pool']:,} | MUFU: {b['mufu_ops_per_clk']} ops/clk\n"
        f"  Capabilities: {', '.join(flags) if flags else 'none'}"
    )


__all__ = [
    "CARDS",
    "NEXTGEN_TARGETS",
    "RUNTIME_TARGETS",
    "TARGETS",
    "BlackwellArch",
    "Sm10xArch",
    "Sm103Arch",
    "Sm107Arch",
    "Sm110Arch",
    "Sm12xArch",
    "Sm121Arch",
    "Target",
    "arch_for_target",
    "capability_matrix",
    "default_card_for",
    "describe_target",
    "hardware_budget",
]
