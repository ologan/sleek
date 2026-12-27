# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Blackwell ISA architecture policy hierarchy for Layer-5 emitters.

Mirrors NVIDIA's Blackwell ISA feature tree (features vs. final GPU SKU) so
generation refinements (e.g. ``sm_103f`` reducing TMEM loads and 2x SFU, or
``sm_121a`` workstation/edge SKU metadata) inherit cleanly without duplicating
entire emitter modules:

    BlackwellArch
    ├── Sm10xArch  (sm_100f / sm_100a — datacenter tcgen05 + TMEM + 2-CTA + CLC)
    │   ├── Sm103Arch  (sm_103f / sm_103a — + tcgen05.ld.red.max, 2x SFU)
    │   │   └── Sm107Arch  (sm_107f / sm_107a — Vera Rubin [compile-only]: + trace.mark, 576 TMEM cols)
    │   └── Sm110Arch  (sm_110f / sm_110a — Jetson Thor [compile-only]: tcgen05 + ld.red, no redux_f32/cvt.rs)
    └── Sm12xArch  (sm_120a — workstation/edge warp mma.sync, 101 KB SMEM)
        └── Sm121Arch  (sm_121a — DGX Spark / GB10, inherits sm_120a ISA)
"""
from __future__ import annotations

from dataclasses import dataclass

from ..base import TARGETS, Target


@dataclass(frozen=True)
class BlackwellArch:
    """Base Blackwell emitter capability policy."""

    target: Target

    @property
    def arch(self) -> str:
        return self.target.arch

    @property
    def family(self) -> str:
        return self.target.family

    @property
    def has_tcgen05(self) -> bool:
        return self.target.has("tcgen05")

    @property
    def has_tmem(self) -> bool:
        return self.target.tmem_cols > 0

    @property
    def has_ld_red_max(self) -> bool:
        return self.target.has("tcgen05_ld_red_max")

    @property
    def has_clc(self) -> bool:
        return self.target.has("clc_try_cancel")

    @property
    def has_pdl(self) -> bool:
        return self.target.has("pdl")

    @property
    def has_cvt_rs_bf16(self) -> bool:
        return self.target.has("cvt_rs_bf16x2")

    @property
    def has_redux_f32(self) -> bool:
        return self.target.has("redux_f32")

    @property
    def has_block_scaled_fp4(self) -> bool:
        return self.target.has("warp_mma_blockscaled") or self.target.has("tcgen05_mma_mxf4nvf4_block16_1cta")

    @property
    def has_ultra_fp4_k96(self) -> bool:
        return self.target.has("tcgen05_mma_sm103_mxf4nvf4_k96_1cta")

    @property
    def has_tma_reduce_store(self) -> bool:
        return self.target.has("tma_reduce_add_2d") or self.target.has("tma")

    @property
    def has_ptx95_trig_2pi(self) -> bool:
        return self.target.has("ptx95_trig_2pi")

    @property
    def has_ptx95_locality_sregs(self) -> bool:
        return self.target.has("ptx95_locality_sregs")

    @property
    def has_atom_b16(self) -> bool:
        return self.target.has("atom_b16")

    @property
    def has_atom_b128(self) -> bool:
        return self.target.has("atom_b128")

    @property
    def has_cp_wait_sync_restrict(self) -> bool:
        return self.target.has("cp_wait_sync_restrict")

    @property
    def has_trace_mark(self) -> bool:
        return self.target.has("trace_mark")

    @property
    def compile_only(self) -> bool:
        return bool(self.target.compile_only)

    @property
    def mufu_ops_per_clk(self) -> int:
        return self.target.mufu_ops_per_clk

    @property
    def smem_capacity(self) -> int:
        return self.target.smem_capacity


@dataclass(frozen=True)
class Sm10xArch(BlackwellArch):
    """Datacenter Blackwell (SM100/SM103): ``tcgen05`` + 512-col TMEM + 2-CTA clusters."""

    @property
    def supports_2cta(self) -> bool:
        return True

    @property
    def tmem_cols(self) -> int:
        return self.target.tmem_cols


@dataclass(frozen=True)
class Sm103Arch(Sm10xArch):
    """B300/GB300 Blackwell (SM103): ``tcgen05.ld.red.max`` + 2x SFU (32 MUFU ops/clk)."""

    @property
    def supports_reducing_tmem_load(self) -> bool:
        return self.has_ld_red_max


@dataclass(frozen=True)
class Sm107Arch(Sm103Arch):
    """Vera Rubin (SM107, compile-only): inherits SM103 ISA + ``trace.mark`` + 576 TMEM cols."""


@dataclass(frozen=True)
class Sm110Arch(Sm10xArch):
    """Jetson Thor (SM110, compile-only): ``tcgen05`` + ``tcgen05.ld.red.max``, no ``redux_f32`` / ``cvt.rs``."""

    @property
    def supports_reducing_tmem_load(self) -> bool:
        return self.has_ld_red_max


@dataclass(frozen=True)
class Sm12xArch(BlackwellArch):
    """Workstation/Edge Blackwell (SM120/SM121): warp-level ``mma.sync``, 101 KB SMEM."""

    @property
    def supports_2cta(self) -> bool:
        return False


@dataclass(frozen=True)
class Sm121Arch(Sm12xArch):
    """DGX Spark / GB10 (SM121): inherits SM120 warp-MMA ISA; SKU metadata lives in ``CARDS``."""


def arch_for_target(target_or_name: str | Target) -> BlackwellArch:
    """Resolve the Blackwell/Rubin/Thor architecture policy subclass for a target string or ``Target``."""
    t = target_or_name if isinstance(target_or_name, Target) else TARGETS[str(target_or_name)]
    if t.arch.startswith("sm_107"):
        return Sm107Arch(t)
    if t.arch.startswith("sm_110"):
        return Sm110Arch(t)
    if t.is_sm10x:
        if t.arch.startswith("sm_103"):
            return Sm103Arch(t)
        return Sm10xArch(t)
    if t.arch.startswith("sm_121"):
        return Sm121Arch(t)
    return Sm12xArch(t)


__all__ = [
    "BlackwellArch",
    "Sm10xArch",
    "Sm103Arch",
    "Sm107Arch",
    "Sm110Arch",
    "Sm12xArch",
    "Sm121Arch",
    "arch_for_target",
]
