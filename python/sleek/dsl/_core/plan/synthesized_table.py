# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Auditable immutable registry of Peled-POR + ``ptxas`` synthesized schedules.

Each ``SynthesizedScheduleEntry`` records exact compile-time verification evidence
(TMEM columns, SMEM bytes, uncapped Peled-POR state count and truncation flag,
``ptxas`` register count and stack bytes, ``sleek_ptx`` fence-lint verdict, and
normalized PTX fingerprint ``ptx_norm``) alongside explicit silicon measurement
status. Compile-only next-generation targets (e.g. Vera Rubin ``sm_107f``) are
always labelled ``silicon_status="unmeasured_compile_only"`` with ``median_us=None``
and ``tflops=None``.

Strictly standard-library Python (Layer 4): zero ``numpy``, ``torch``, ``sleek.ptx``,
or ``subprocess`` imports.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

__all__ = [
    "SYNTHESIZED_SCHEDULES",
    "SynthesizedScheduleEntry",
    "format_synthesized_table",
    "get_synthesized_schedule",
    "list_synthesized_schedules",
]


_VALID_SILICON_STATUSES = frozenset({"measured", "unmeasured_compile_only", "unmeasured_cpu_only"})


@dataclass(frozen=True)
class SynthesizedScheduleEntry:
    """Immutable audit record for one Peled-POR + ``ptxas`` synthesized kernel schedule."""

    name: str
    family: str
    target: str
    card: str
    pins: Mapping[str, Any]
    tmem_cols: int
    smem_bytes: int
    por_states: int
    por_truncated: bool
    ptxas_regs: int
    ptxas_stack_bytes: int
    fence_lint: str
    ptx_norm: str
    silicon_status: str
    median_us: float | None
    tflops: float | None
    speedup_vs_default: float | None
    evidence_ref: str
    notes: str = ""

    def __post_init__(self) -> None:
        frozen_pins = MappingProxyType(dict(self.pins))
        object.__setattr__(self, "pins", frozen_pins)
        if not self.evidence_ref or not str(self.evidence_ref).strip():
            raise ValueError(f"SynthesizedScheduleEntry({self.name!r}): evidence_ref must be non-empty")
        if self.silicon_status not in _VALID_SILICON_STATUSES:
            raise ValueError(
                f"SynthesizedScheduleEntry({self.name!r}): invalid silicon_status={self.silicon_status!r} "
                f"(expected one of {sorted(_VALID_SILICON_STATUSES)})"
            )
        if self.silicon_status in ("unmeasured_compile_only", "unmeasured_cpu_only"):
            if self.median_us is not None or self.tflops is not None or self.speedup_vs_default is not None:
                raise ValueError(
                    f"SynthesizedScheduleEntry({self.name!r}): unmeasured ({self.silicon_status}) entry must have "
                    f"median_us=None, tflops=None, speedup_vs_default=None"
                )


# Empirically verified against ptxas 13.5.79, sleek_ptx.lint_text, sleek_ptx.fingerprint,
# uncapped Peled-POR (stage_cap=None), and (for sm_100f) live air-gapped NVIDIA B200 & B300 silicon
# (results/modal/r96_{b200,b300}_synthesize.json; Vera Rubin sm_107f remains unmeasured_compile_only).
_SEED_ENTRIES: dict[tuple[str, str], SynthesizedScheduleEntry] = {
    ("blockwise_fp8_dense", "sm_100f"): SynthesizedScheduleEntry(
        name="blockwise_fp8_dense",
        family="gemm",
        target="sm_100f",
        card="b200",
        pins={"stages": 4, "acc_stages": 2},
        tmem_cols=256,
        smem_bytes=117760,
        por_states=825,
        por_truncated=False,
        ptxas_regs=232,
        ptxas_stack_bytes=0,
        fence_lint="pass",
        ptx_norm="b1054725cc4ed1e4",
        silicon_status="measured",
        median_us=96.93,
        tflops=1417.9,
        speedup_vs_default=1.0083,
        evidence_ref="[synth:r96-b200-b300-silicon]",
        notes=(
            "2-CTA FP8 blockwise dense 4096^3: ab_stages=4, acc_stages=2 beats ab_stages=6 (97.73 us) "
            "while saving 49 KiB SMEM; B300 portable sm_100f hits 94.27 us (1457.9 TF/s) & 1491.2 TF/s at 8192x4096^2."
        ),
    ),
    ("blockwise_fp8_grouped", "sm_100f"): SynthesizedScheduleEntry(
        name="blockwise_fp8_grouped",
        family="grouped_gemm",
        target="sm_100f",
        card="b200",
        pins={"stages": 4, "acc_stages": 2},
        tmem_cols=256,
        smem_bytes=122880,
        por_states=825,
        por_truncated=False,
        ptxas_regs=232,
        ptxas_stack_bytes=0,
        fence_lint="pass",
        ptx_norm="55b20a6dc8724681",
        silicon_status="measured",
        median_us=102.62,
        tflops=1339.2,
        speedup_vs_default=1.0003,
        evidence_ref="[synth:r96-b200-b300-silicon]",
        notes=(
            "2-CTA FP8 blockwise MoE E=8x512x4096^2: Stage-3 spill gate pruned all 7 spilling acc_stages=1 "
            "candidates (STACK=12 B) on CPU; ab_stages=4 beats ab_stages=3 by +8.1% B200 / +9.0% B300 (99.06 us, 1387.5 TF/s)."
        ),
    ),
    ("attn_fp8_d128", "sm_100f"): SynthesizedScheduleEntry(
        name="attn_fp8_d128",
        family="attention",
        target="sm_100f",
        card="b200",
        pins={"head_dim": 128, "kv_stages": 2, "causal": True, "v_scale_granularity": "per_channel"},
        tmem_cols=256,
        smem_bytes=82944,
        por_states=698,
        por_truncated=False,
        ptxas_regs=159,
        ptxas_stack_bytes=0,
        fence_lint="pass",
        ptx_norm="176f0b0dec38475a",
        silicon_status="measured",
        median_us=988.43,
        tflops=556.2,
        speedup_vs_default=1.5634,
        evidence_ref="[synth:r96-b200-b300-silicon]",
        notes=(
            "FP8 E4M3 FA4 fwd 4x32x4096x128: kv_stages=2 drops SMEM 148.7 -> 83.1 KiB unlocking 2 concurrent CTAs/SM "
            "(+56.3% causal / +63.2% bidir 798.4 TF/s on B200; 584.3 TF/s causal / 839.0 TF/s bidir on B300, 0-bit exact)."
        ),
    ),
    ("blockwise_fp8_dense", "sm_107f"): SynthesizedScheduleEntry(
        name="blockwise_fp8_dense",
        family="gemm",
        target="sm_107f",
        card="rubin",
        pins={"stages": 8, "acc_stages": 4, "rubin_aux_tmem_cols": 64},
        tmem_cols=576,
        smem_bytes=216064,
        por_states=2302,
        por_truncated=False,
        ptxas_regs=232,
        ptxas_stack_bytes=0,
        fence_lint="pass",
        ptx_norm="eccc19ec9e4335aa",
        silicon_status="unmeasured_compile_only",
        median_us=None,
        tflops=None,
        speedup_vs_default=None,
        evidence_ref="[synth:r96-rubin-sm107f-ptxas-13.5.79]",
        notes="Vera Rubin 2-CTA FP8 blockwise dense GEMM: 8 AB stages + single PTX 9.5 .exclusive 576-col TMEM.",
    ),
    ("blockwise_fp8_grouped", "sm_107f"): SynthesizedScheduleEntry(
        name="blockwise_fp8_grouped",
        family="grouped_gemm",
        target="sm_107f",
        card="rubin",
        pins={"stages": 8, "acc_stages": 4, "rubin_aux_tmem_cols": 64},
        tmem_cols=576,
        smem_bytes=221184,
        por_states=2302,
        por_truncated=False,
        ptxas_regs=232,
        ptxas_stack_bytes=0,
        fence_lint="pass",
        ptx_norm="e742ec565e7f74f0",
        silicon_status="unmeasured_compile_only",
        median_us=None,
        tflops=None,
        speedup_vs_default=None,
        evidence_ref="[synth:r96-rubin-sm107f-ptxas-13.5.79]",
        notes="Vera Rubin 2-CTA FP8 blockwise MoE grouped GEMM: 8 AB stages + single PTX 9.5 .exclusive 576-col TMEM.",
    ),
    ("attn_fp8_d128", "sm_107f"): SynthesizedScheduleEntry(
        name="attn_fp8_d128",
        family="attention",
        target="sm_107f",
        card="rubin",
        pins={"head_dim": 128, "kv_stages": 8, "causal": True, "v_scale_granularity": "per_channel"},
        tmem_cols=256,
        smem_bytes=279552,
        por_states=1274,
        por_truncated=False,
        ptxas_regs=159,
        ptxas_stack_bytes=0,
        fence_lint="pass",
        ptx_norm="e7566fe59cb65e33",
        silicon_status="unmeasured_compile_only",
        median_us=None,
        tflops=None,
        speedup_vs_default=None,
        evidence_ref="[synth:r96-rubin-sm107f-ptxas-13.5.79]",
        notes="Vera Rubin FP8 FA4 forward D=128: 8 KV stages (273 KiB SMEM > 227 KiB B200 cap, <= 327 KiB Rubin).",
    ),
    ("attn_fp8_d128_bf16diag", "sm_107f"): SynthesizedScheduleEntry(
        name="attn_fp8_d128_bf16diag",
        family="attention",
        target="sm_107f",
        card="rubin",
        pins={
            "head_dim": 128,
            "kv_stages": 8,
            "causal": True,
            "v_scale_granularity": "per_block",
            "bf16_diagonal_band": True,
        },
        tmem_cols=512,
        smem_bytes=313344,
        por_states=1364,
        por_truncated=False,
        ptxas_regs=171,
        ptxas_stack_bytes=0,
        fence_lint="pass",
        ptx_norm="a316b52addcf8008",
        silicon_status="unmeasured_compile_only",
        median_us=None,
        tflops=None,
        speedup_vs_default=None,
        evidence_ref="[synth:r96-rubin-sm107f-ptxas-13.5.79]",
        notes="Vera Rubin FP8 FA4 forward D=128 + BF16 diagonal band: 512-col dual-O TMEM + 8 KV stages (306 KiB SMEM <= 327 KiB Rubin).",
    ),
}

SYNTHESIZED_SCHEDULES: Mapping[tuple[str, str], SynthesizedScheduleEntry] = MappingProxyType(_SEED_ENTRIES)


def get_synthesized_schedule(name: str, target: str) -> SynthesizedScheduleEntry | None:
    """Return the synthesized schedule entry for ``(name, target)``, or ``None`` if absent."""
    return SYNTHESIZED_SCHEDULES.get((str(name), str(target)))


def list_synthesized_schedules(target: str | None = None) -> tuple[SynthesizedScheduleEntry, ...]:
    """Return all registered synthesized schedule entries, optionally filtered by ``target``."""
    entries = SYNTHESIZED_SCHEDULES.values()
    if target is not None:
        tgt = str(target)
        entries = (e for e in entries if e.target == tgt)
    return tuple(sorted(entries, key=lambda e: (e.target, e.family, e.name)))


def format_synthesized_table(entries: Iterable[SynthesizedScheduleEntry] | None = None) -> str:
    """Format synthesized schedule entries as an auditable plain-text table."""
    rows = tuple(list_synthesized_schedules() if entries is None else entries)
    if not rows:
        return "(no synthesized schedule entries)"
    header = (
        f"{'name':<24} {'target':<8} {'family':<13} {'tmem':>5} {'smem_B':>8} "
        f"{'por':>6} {'regs':>4} {'stk':>4} {'lint':<5} {'status':<23} {'evidence_ref'}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for e in rows:
        por_s = f"{e.por_states}{'*' if e.por_truncated else ''}"
        lines.append(
            f"{e.name:<24} {e.target:<8} {e.family:<13} {e.tmem_cols:>5} {e.smem_bytes:>8} "
            f"{por_s:>6} {e.ptxas_regs:>4} {e.ptxas_stack_bytes:>4} {e.fence_lint:<5} "
            f"{e.silicon_status:<23} {e.evidence_ref}"
        )
    return "\n".join(lines)
