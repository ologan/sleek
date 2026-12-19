# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Public Blackwell ISA capability & hardware-budget facade (``sleek.dsl.arch``).

Exposes Sleek's NVIDIA Blackwell architecture hierarchy (``BlackwellArch -> Sm10xArch -> Sm103Arch``
and ``BlackwellArch -> Sm12xArch -> Sm121Arch``), target descriptors, card specs, and structured
hardware resource budgets — purely on CPU with standard-library Python only.
"""
from __future__ import annotations

from typing import Any

from ._core.base import CARDS, TARGETS, Target, default_card_for
from ._core.emit.arch import (
    BlackwellArch,
    Sm10xArch,
    Sm103Arch,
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
        "default_card": card_key,
        "card_name": getattr(card_info, "name", card_key),
        "smem_capacity_bytes": int(arch.smem_capacity),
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
        "has_ld_red_max": bool(arch.has_ld_red_max),
        "features": sorted(t.features),
    }


def describe_target(target: str | Target) -> str:
    """Return a concise human-readable summary of Blackwell capabilities & budgets for ``target``."""
    b = hardware_budget(target)
    flags = [
        k
        for k, v in (
            ("tcgen05", b["has_tcgen05"]),
            ("TMEM", b["has_tmem"]),
            ("2-CTA", b["supports_2cta"]),
            ("CLC", b["has_clc"]),
            ("PDL", b["has_pdl"]),
            ("ld.red.max", b["has_ld_red_max"]),
        )
        if v
    ]
    parent_s = f" (parent={b['parent']})" if b["parent"] else ""
    return (
        f"{b['target']} [{b['arch_class']}, family={b['family']}{parent_s}] — "
        f"card={b['card_name']}\n"
        f"  SMEM: {b['smem_capacity_bytes']:,} B ({b['smem_capacity_bytes'] / 1024:.1f} KiB) | "
        f"TMEM: {b['tmem_cols']} cols | RegPool: {b['cta_reg_pool']:,} | MUFU: {b['mufu_ops_per_clk']} ops/clk\n"
        f"  Capabilities: {', '.join(flags) if flags else 'none'}"
    )


__all__ = [
    "CARDS",
    "TARGETS",
    "BlackwellArch",
    "Sm10xArch",
    "Sm103Arch",
    "Sm12xArch",
    "Sm121Arch",
    "Target",
    "arch_for_target",
    "default_card_for",
    "describe_target",
    "hardware_budget",
]
