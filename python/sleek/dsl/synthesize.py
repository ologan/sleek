# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tier-2 Peled-POR Offline Schedule Synthesizer (Layer 2 DSL root: ``sleek.dsl.synthesize``).

Composes the 4-stage offline schedule synthesis funnel on CPU:
  1. Static hardware-resource pruning (SMEM, TMEM, threads, ``CTAPOOL`` register conservation),
  2. Uncapped Peled-POR explicit-state BFS verification (deadlock / TMEM-race / barrier proofs),
  3. Optional CPU compilation (``ptxas`` or CuTe-DSL AOT) with ``0 B`` spill gating,
     ``sleek-ptx`` fence linting, and ``ptx_norm`` deduplication,
  4. Optional live-hardware timing callback (skipped automatically on ``compile_only`` targets
     such as Vera Rubin ``sm_107f``/``sm_107a``).

Strictly obeys ``tests/dsl/test_layers.py``: ZERO ``numpy``, ZERO ``torch``, ZERO
``sleek.remote``, ZERO ``sleek.autotune``.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._core.base import TARGETS, EmitError, default_card_for
from ._core.plan.core import make_plan
from ._core.plan.schema import field_affects
from ._core.ws.synthesize import (
    PrunedCandidate,
    ScheduleCandidate,
    ScheduleSpace,
    SynthesisFilterStats,
    attention_bwd_schedule_space,
    attention_fwd_schedule_space,
    blockwise_fp8_schedule_space,
    enumerate_reg_splits,
    fp8_attn_schedule_space,
    gemm_schedule_space,
    prune_and_verify_space,
)

__all__ = [
    "PrunedCandidate",
    "ScheduleCandidate",
    "ScheduleSpace",
    "SynthesisFilterStats",
    "SynthesisReport",
    "SynthesizedResult",
    "attention_bwd_schedule_space",
    "attention_fwd_schedule_space",
    "blockwise_fp8_schedule_space",
    "enumerate_reg_splits",
    "fp8_attn_schedule_space",
    "gemm_schedule_space",
    "prune_and_verify_space",
    "synthesize_attn_bwd_reg_splits",
    "synthesize_blockwise_fp8_schedules",
    "synthesize_fp8_attn_schedules",
    "synthesize_program_schedules",
    "synthesize_schedules",
]

# Fields that must never be swept by automated schedule synthesis.
_UNSAFE_SYNTH_FIELDS: frozenset[str] = frozenset({
    "recipe.release_fence",
    "tcgen05.use_tma_store",
    "tcgen05.sfa_tmem_cols",
    "tcgen05.sfb_tmem_cols",
    "tcgen05.tmem_cols",
    "tcgen05.smem_cap",
    "tcgen05.regs_epi",
    "tcgen05.regs_mma",
    "tcgen05.regs_load",
    "tile_mnk",
    "partial_tiles",
})

# High-impact schedule axes prioritized first when enumerating a Program's feasible domains.
_PRIORITY_SYNTH_FIELDS: tuple[str, ...] = (
    "tcgen05.cta_group",
    "tcgen05.cluster_shape_mn",
    "tcgen05.ab_stages",
    "tcgen05.acc_stages",
    "tcgen05.tile_schedule",
    "pdl",
    "tcgen05.mma_tiler_mn",
    "tcgen05.tile_k",
    "tcgen05.split_ab",
    "tcgen05.epi_stages",
    "tcgen05.l2_group_size",
    "tcgen05.attn_cta_group",
    "tcgen05.kv_stages",
    "tcgen05.q_stage",
    "tcgen05.attn_sched",
    "tcgen05.correction_wg",
    "tcgen05.bwd_cta_group",
    "tcgen05.q_stages",
    "grouped_gemm.cta_group",
    "grouped_gemm.stages",
    "grouped_gemm.acc_stages",
    "grouped_gemm.swizzle",
    "grouped_gemm.pdl",
    "shape",
    "recipe.mainloop",
)


def _is_compile_only_target(target: str) -> bool:
    tgt = TARGETS.get(target)
    return bool(tgt.compile_only) if tgt is not None else False


def _fingerprint_ptx_text(ptx_src: str) -> tuple[str, str]:
    from sleek_ptx import ptx_fingerprint as _pf

    with tempfile.NamedTemporaryFile(mode="w", suffix=".ptx", encoding="utf-8", delete=True) as tmp:
        tmp.write(ptx_src)
        tmp.flush()
        fps = _pf.fingerprint(tmp.name)
    entries = [rec for rec in fps.values() if rec.get("kind") == "entry"]
    if not entries:
        return ("", "")
    if len(entries) == 1:
        return (str(entries[0].get("hash_norm", "")), str(entries[0].get("hash_bag", "")))
    norm = hashlib.sha256("\n".join(sorted(str(e.get("hash_norm", "")) for e in entries)).encode("utf-8")).hexdigest()[:16]
    bag = hashlib.sha256("\n".join(sorted(str(e.get("hash_bag", "")) for e in entries)).encode("utf-8")).hexdigest()[:16]
    return (norm, bag)


def _lint_ptx_text(ptx_src: str) -> tuple[str, str]:
    from sleek_ptx import fence_lint as _fl

    reps = _fl.lint_text(ptx_src)
    verdict = str(_fl.verdict(reps))
    if verdict == "pass" and any(d["rule_id"] == "SLK-TCGEN05-005" for d in _fl.diagnostics(reps)):
        # Sleek's own synthesized schedules must also emit explicit tcgen05.wait::ld.
        verdict = "fail"
    if verdict in ("pass", "vacuous"):
        return (verdict, "")
    why = _fl.reasons(reps)
    detail = "; ".join(str(item[-1] if isinstance(item, tuple) else item) for item in why[:3])
    return (verdict, detail or f"fence_lint verdict={verdict!r}")


# --------------------------------------------------------------------------- Report Data Types
@dataclass(frozen=True)
class SynthesizedResult:
    """Evaluated post-POR (and optionally compiled/timed) schedule candidate."""

    candidate: ScheduleCandidate
    compiled: bool
    regs: int | None
    stack_bytes: int | None
    fence_lint: str
    ptx_norm: str
    ptx_bag: str
    compile_s: float
    median_us: float | None = None
    tflops: float | None = None
    ok: bool = True
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate": self.candidate.to_dict(),
            "compiled": self.compiled,
            "regs": self.regs,
            "stack_bytes": self.stack_bytes,
            "fence_lint": self.fence_lint,
            "ptx_norm": self.ptx_norm,
            "ptx_bag": self.ptx_bag,
            "compile_s": round(self.compile_s, 4),
            "median_us": self.median_us,
            "tflops": self.tflops,
            "ok": self.ok,
            "error": self.error,
        }


@dataclass(frozen=True)
class SynthesisReport:
    """Full provenance report produced by ``synthesize_schedules``."""

    name: str
    family: str
    target: str
    filter_stats: SynthesisFilterStats
    results: tuple[SynthesizedResult, ...]
    pruned: tuple[PrunedCandidate, ...]
    dedup_dropped: int = 0
    compile_only: bool = False
    elapsed_s: float = 0.0

    def survivors(self) -> tuple[SynthesizedResult, ...]:
        """Return all passing (``ok=True``) synthesized candidates."""
        return tuple(r for r in self.results if r.ok)

    def best(self) -> SynthesizedResult | None:
        """Return the winning surviving candidate (lowest ``median_us`` if timed, else highest ``roofline_score``)."""
        survs = self.survivors()
        if not survs:
            return None
        timed = [r for r in survs if r.median_us is not None]
        if timed:
            return min(timed, key=lambda r: (float(r.median_us), -r.candidate.roofline_score, r.candidate.candidate_id))
        return min(survs, key=lambda r: (-r.candidate.roofline_score, r.candidate.candidate_id))

    def explain(self) -> str:
        """Render a crisp, scannable human-readable provenance summary."""
        fs = self.filter_stats
        survs = self.survivors()
        winner = self.best()

        pruned_by_stage: dict[str, list[PrunedCandidate]] = {}
        for p in self.pruned:
            pruned_by_stage.setdefault(p.stage, []).append(p)
        n_compile = len(pruned_by_stage.get("compile", ()))
        n_spill = len(pruned_by_stage.get("spill", ()))
        n_lint = len(pruned_by_stage.get("lint", ()))
        n_compiled = sum(1 for r in self.results if r.compiled)

        co_tag = " [COMPILE-ONLY: no local GPU timing]" if self.compile_only else ""
        lines = [
            f"[synthesize] {self.name} (family={self.family}, target={self.target}){co_tag}",
            (
                f"  funnel: enumerated={fs.total_enumerated} -> "
                f"pruned_resource={fs.pruned_resource} -> "
                f"pruned_por={fs.pruned_por} -> "
                f"por_verified={fs.por_verified} "
                f"(states={fs.por_total_states:,}, truncated={fs.por_any_truncated})"
            ),
            (
                f"  codegen: compiled={n_compiled} | pruned_compile={n_compile} | "
                f"pruned_spill={n_spill} | pruned_lint={n_lint} | "
                f"dedup_dropped={self.dedup_dropped} -> survivors={len(survs)} ({self.elapsed_s:.2f}s)"
            ),
        ]

        if winner is not None:
            c = winner.candidate
            reg_s = str(winner.regs) if winner.regs is not None else "n/a"
            stk_s = f"{winner.stack_bytes}B" if winner.stack_bytes is not None else "n/a"
            ptx_s = winner.ptx_norm[:16] if winner.ptx_norm else "n/a"
            perf_parts: list[str] = []
            if winner.median_us is not None:
                perf_parts.append(f"median={winner.median_us:.2f} us")
            if winner.tflops is not None:
                perf_parts.append(f"{winner.tflops:.1f} TFLOPS")
            if self.compile_only:
                perf_parts.append("compile-only analytical winner")
            perf_s = (" | " + ", ".join(perf_parts)) if perf_parts else ""
            lines.append(
                f"  WINNER: {c.candidate_id} (score={c.roofline_score:.3f}{perf_s})\n"
                f"          smem={c.smem_bytes:,}/{c.smem_cap:,}B | tmem={c.tmem_cols} cols | "
                f"REG={reg_s} STACK={stk_s} | lint={winner.fence_lint} | ptx={ptx_s}\n"
                f"          params={c.params_dict()}"
            )
        else:
            lines.append("  WINNER: none (0 surviving candidates)")

        if survs:
            show_n = min(len(survs), 10)
            lines.append(f"  top survivors ({show_n}/{len(survs)}):")
            for r in survs[:show_n]:
                c = r.candidate
                reg_s = f"{r.regs:3d}" if r.regs is not None else "n/a"
                stk_s = f"{r.stack_bytes}B" if r.stack_bytes is not None else "n/a"
                ptx_s = r.ptx_norm[:12] if r.ptx_norm else "-"
                time_s = f" {r.median_us:7.2f}us" if r.median_us is not None else ""
                tf_s = f" {r.tflops:6.1f}TF" if r.tflops is not None else ""
                lines.append(
                    f"    {c.candidate_id:<38s} score={c.roofline_score:6.3f} "
                    f"smem={c.smem_bytes:6d}/{c.smem_cap}B tmem={c.tmem_cols:3d} "
                    f"por={c.por_states:5d} REG={reg_s} STK={stk_s:<4s} "
                    f"lint={r.fence_lint:<11s} ptx={ptx_s}{time_s}{tf_s}"
                )

        if self.pruned:
            stage_summary = ", ".join(
                f"{st}={len(pruned_by_stage[st])}"
                for st in ("resource", "por", "compile", "spill", "lint", "duplicate")
                if st in pruned_by_stage
            )
            lines.append(f"  pruned ({len(self.pruned)} total: {stage_summary}):")
            for p in self.pruned[:6]:
                reason_short = p.reason if len(p.reason) <= 100 else p.reason[:97] + "..."
                lines.append(f"    [{p.stage:<9s}] {p.candidate_id}: {reason_short}")
            if len(self.pruned) > 6:
                lines.append(f"    ... ({len(self.pruned) - 6} more pruned candidates)")

        return "\n".join(lines)

    def __str__(self) -> str:
        return self.explain()

    def to_dict(self) -> dict[str, Any]:
        winner = self.best()
        return {
            "name": self.name,
            "family": self.family,
            "target": self.target,
            "compile_only": self.compile_only,
            "elapsed_s": round(self.elapsed_s, 4),
            "dedup_dropped": self.dedup_dropped,
            "filter_stats": self.filter_stats.to_dict(),
            "survivors_count": len(self.survivors()),
            "best": winner.to_dict() if winner is not None else None,
            "results": [r.to_dict() for r in self.results],
            "pruned": [p.to_dict() for p in self.pruned],
        }

    def export_table_entry(
        self,
        evidence_ref: str,
        *,
        name: str | None = None,
        card: str | None = None,
        speedup_vs_default: float | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Export the winning survivor as a structured dict matching ``SynthesizedScheduleEntry``."""
        winner = self.best()
        if winner is None:
            raise ValueError(f"SynthesisReport({self.name!r}) has no surviving candidate to export")
        c = winner.candidate
        eff_card = card or default_card_for(self.target)
        if self.compile_only:
            silicon_status = "unmeasured_compile_only"
            med_us = None
            tf = None
            spd = None
        elif winner.median_us is not None:
            silicon_status = "measured"
            med_us = winner.median_us
            tf = winner.tflops
            spd = speedup_vs_default
        else:
            silicon_status = "unmeasured_cpu_only"
            med_us = None
            tf = None
            spd = None
        return {
            "name": name or self.name,
            "family": self.family,
            "target": self.target,
            "card": eff_card,
            "pins": c.params_dict(),
            "tmem_cols": int(c.tmem_cols),
            "smem_bytes": int(c.smem_bytes),
            "por_states": int(c.por_states),
            "por_truncated": bool(c.por_truncated),
            "ptxas_regs": int(winner.regs or 0),
            "ptxas_stack_bytes": int(winner.stack_bytes or 0),
            "fence_lint": str(winner.fence_lint),
            "ptx_norm": str(winner.ptx_norm),
            "silicon_status": silicon_status,
            "median_us": med_us,
            "tflops": tf,
            "speedup_vs_default": spd,
            "evidence_ref": str(evidence_ref),
            "notes": notes or c.notes,
        }


# --------------------------------------------------------------------------- Synthesis Engine
def _evaluate_compiled_candidate(
    cand: ScheduleCandidate,
    compile_fn: Callable[[ScheduleCandidate], Any],
    *,
    allow_spill: bool,
    lint: bool,
) -> tuple[SynthesizedResult, str | None, str]:
    """Run ``compile_fn(cand)`` and enforce spill + fence_lint gates.

    Returns ``(result, prune_stage_or_None, prune_reason)``.
    """
    t0 = time.perf_counter()
    try:
        raw = compile_fn(cand)
    except Exception as exc:  # noqa: BLE001
        dt = time.perf_counter() - t0
        reason = f"{type(exc).__name__}: {exc}"
        return (
            SynthesizedResult(
                candidate=cand,
                compiled=False,
                regs=None,
                stack_bytes=None,
                fence_lint="not_checked",
                ptx_norm="",
                ptx_bag="",
                compile_s=dt,
                ok=False,
                error=reason,
            ),
            "compile",
            reason,
        )

    ptx_src: str | None = None
    regs: int | None = None
    stack_bytes: int | None = None
    fence_lint_val: str | None = None
    ptx_norm = ""
    ptx_bag = ""
    extra_err = ""
    explicit_ok = True

    if isinstance(raw, str):
        ptx_src = raw
    elif isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[0], str) and isinstance(raw[1], dict):
        ptx_src = raw[0]
        st_map = raw[1]
        if st_map.get("regs") is not None:
            regs = int(st_map["regs"])
        if any(k in st_map and st_map[k] is not None for k in ("stack_bytes", "spill_stores", "spill_loads")):
            stack_bytes = max(
                int(st_map.get("stack_bytes") or 0),
                int(st_map.get("spill_stores") or 0),
                int(st_map.get("spill_loads") or 0),
            )
        if st_map.get("fence_lint") is not None:
            fence_lint_val = str(st_map["fence_lint"])
        ptx_norm = str(st_map.get("ptx_norm") or "")
        ptx_bag = str(st_map.get("ptx_bag") or "")
    elif isinstance(raw, dict):
        if isinstance(raw.get("ptx"), str):
            ptx_src = raw["ptx"]
        if raw.get("regs") is not None:
            regs = int(raw["regs"])
        if any(k in raw and raw[k] is not None for k in ("stack_bytes", "spill_stores", "spill_loads")):
            stack_bytes = max(
                int(raw.get("stack_bytes") or 0),
                int(raw.get("spill_stores") or 0),
                int(raw.get("spill_loads") or 0),
            )
        if raw.get("fence_lint") is not None:
            fence_lint_val = str(raw["fence_lint"])
        ptx_norm = str(raw.get("ptx_norm") or "")
        ptx_bag = str(raw.get("ptx_bag") or "")
        explicit_ok = bool(raw.get("ok", True))
        extra_err = str(raw.get("error") or "")
    else:
        dt = time.perf_counter() - t0
        reason = f"compile_fn returned unsupported type {type(raw).__name__}"
        return (
            SynthesizedResult(
                candidate=cand,
                compiled=False,
                regs=None,
                stack_bytes=None,
                fence_lint="not_checked",
                ptx_norm="",
                ptx_bag="",
                compile_s=dt,
                ok=False,
                error=reason,
            ),
            "compile",
            reason,
        )

    if not explicit_ok:
        dt = time.perf_counter() - t0
        reason = extra_err or "compile_fn returned ok=False"
        return (
            SynthesizedResult(
                candidate=cand,
                compiled=False,
                regs=regs,
                stack_bytes=stack_bytes,
                fence_lint=fence_lint_val or "not_checked",
                ptx_norm=ptx_norm,
                ptx_bag=ptx_bag,
                compile_s=dt,
                ok=False,
                error=reason,
            ),
            "compile",
            reason,
        )

    lint_detail = ""
    if ptx_src is not None:
        if fence_lint_val is None:
            fence_lint_val, lint_detail = _lint_ptx_text(ptx_src)
        if not ptx_norm:
            ptx_norm, ptx_bag = _fingerprint_ptx_text(ptx_src)
        # Fail fast on fence_lint before invoking ptxas when no explicit stack spill was already provided
        if lint and fence_lint_val not in ("pass", "vacuous") and (stack_bytes is None or stack_bytes == 0):
            dt = time.perf_counter() - t0
            reason = f"sleek-ptx fence_lint failed ({fence_lint_val}): {lint_detail or 'missing async fence/wait'}"
            return (
                SynthesizedResult(
                    candidate=cand,
                    compiled=False,
                    regs=regs,
                    stack_bytes=stack_bytes,
                    fence_lint=fence_lint_val,
                    ptx_norm=ptx_norm,
                    ptx_bag=ptx_bag,
                    compile_s=dt,
                    ok=False,
                    error=reason,
                ),
                "lint",
                reason,
            )
        if regs is None or stack_bytes is None:
            from ..ptx import compile_ptx_to_cubin

            try:
                _, stats = compile_ptx_to_cubin(
                    ptx_src,
                    target=cand.target,
                    allow_spill=True,
                    lint=False,
                )
            except Exception as exc:  # noqa: BLE001
                dt = time.perf_counter() - t0
                reason = f"ptxas compile failed on {cand.target}: {exc}"
                return (
                    SynthesizedResult(
                        candidate=cand,
                        compiled=False,
                        regs=None,
                        stack_bytes=None,
                        fence_lint=fence_lint_val or "not_checked",
                        ptx_norm=ptx_norm,
                        ptx_bag=ptx_bag,
                        compile_s=dt,
                        ok=False,
                        error=reason,
                    ),
                    "compile",
                    reason,
                )
            if regs is None:
                regs = int(stats.get("regs", 0))
            if stack_bytes is None:
                stack_bytes = max(
                    int(stats.get("stack_bytes", 0)),
                    int(stats.get("spill_stores", 0)),
                    int(stats.get("spill_loads", 0)),
                )

    dt = time.perf_counter() - t0
    eff_lint = fence_lint_val or "not_checked"

    if not allow_spill and stack_bytes is None:
        reason = "stack spill status unknown (stack_bytes=None; fail-closed unless allow_spill=True)"
        return (
            SynthesizedResult(
                candidate=cand,
                compiled=True,
                regs=regs,
                stack_bytes=None,
                fence_lint=eff_lint,
                ptx_norm=ptx_norm,
                ptx_bag=ptx_bag,
                compile_s=dt,
                ok=False,
                error=reason,
            ),
            "spill",
            reason,
        )

    if not allow_spill and stack_bytes is not None and stack_bytes > 0:
        reason = f"local-memory stack spill detected: STACK={stack_bytes} B > 0 B"
        return (
            SynthesizedResult(
                candidate=cand,
                compiled=True,
                regs=regs,
                stack_bytes=stack_bytes,
                fence_lint=eff_lint,
                ptx_norm=ptx_norm,
                ptx_bag=ptx_bag,
                compile_s=dt,
                ok=False,
                error=reason,
            ),
            "spill",
            reason,
        )

    if lint and eff_lint not in ("pass", "vacuous"):
        reason = f"sleek-ptx fence_lint failed ({eff_lint}): {lint_detail or 'missing async fence/wait'}"
        return (
            SynthesizedResult(
                candidate=cand,
                compiled=True,
                regs=regs,
                stack_bytes=stack_bytes,
                fence_lint=eff_lint,
                ptx_norm=ptx_norm,
                ptx_bag=ptx_bag,
                compile_s=dt,
                ok=False,
                error=reason,
            ),
            "lint",
            reason,
        )

    return (
        SynthesizedResult(
            candidate=cand,
            compiled=True,
            regs=regs,
            stack_bytes=stack_bytes,
            fence_lint=eff_lint,
            ptx_norm=ptx_norm,
            ptx_bag=ptx_bag,
            compile_s=dt,
            ok=True,
            error="",
        ),
        None,
        "",
    )


def synthesize_schedules(
    space: ScheduleSpace,
    *,
    compile_fn: Callable[[ScheduleCandidate], Any] | None = None,
    prewarm_fn: Callable[[Sequence[ScheduleCandidate]], None] | None = None,
    compile_top_k: int | None = 8,
    allow_spill: bool = False,
    lint: bool = True,
    bench_fn: Callable[[tuple[SynthesizedResult, ...]], dict[str, float | tuple[float, float]]] | None = None,
    max_states: int = 25000,
    stage_cap: int | None = None,
) -> SynthesisReport:
    """Run resource pruning, uncapped Peled-POR, optional CPU compile/lint/dedup, and optional timing."""
    if compile_top_k is not None:
        if isinstance(compile_top_k, bool) or not isinstance(compile_top_k, int) or compile_top_k < 0:
            raise ValueError(f"synthesize_schedules: compile_top_k must be >= 0 or None, got {compile_top_k!r}")
    t0 = time.perf_counter()
    compile_only = _is_compile_only_target(space.target)

    por_survivors, pruned_12, stats = prune_and_verify_space(
        space,
        max_states=max_states,
        stage_cap=stage_cap,
    )
    pruned_list: list[PrunedCandidate] = list(pruned_12)
    results_list: list[SynthesizedResult] = []
    dedup_dropped = 0

    if compile_fn is None:
        for cand in por_survivors:
            results_list.append(
                SynthesizedResult(
                    candidate=cand,
                    compiled=False,
                    regs=None,
                    stack_bytes=None,
                    fence_lint="not_checked",
                    ptx_norm="",
                    ptx_bag="",
                    compile_s=0.0,
                    ok=True,
                    error="",
                )
            )
    else:
        eval_cands = por_survivors if compile_top_k is None else por_survivors[:compile_top_k]
        if prewarm_fn is not None and eval_cands:
            prewarm_fn(eval_cands)
        seen_ptx: dict[str, str] = {}
        for cand in eval_cands:
            res, p_stage, p_reason = _evaluate_compiled_candidate(
                cand,
                compile_fn,
                allow_spill=allow_spill,
                lint=lint,
            )
            if p_stage is not None:
                pruned_list.append(PrunedCandidate(cand.candidate_id, cand.params, stage=p_stage, reason=p_reason))
                results_list.append(res)
                continue
            if res.ptx_norm and res.ptx_norm in seen_ptx:
                dedup_dropped += 1
                keeper = seen_ptx[res.ptx_norm]
                pruned_list.append(
                    PrunedCandidate(
                        cand.candidate_id,
                        cand.params,
                        stage="duplicate",
                        reason=f"identical ptx_norm={res.ptx_norm[:16]} already kept by {keeper}",
                    )
                )
                continue
            if res.ptx_norm:
                seen_ptx[res.ptx_norm] = cand.candidate_id
            results_list.append(res)

    ok_survs = tuple(r for r in results_list if r.ok)
    if bench_fn is not None and ok_survs and not compile_only:
        timings = bench_fn(ok_survs) or {}
        updated: list[SynthesizedResult] = []
        for r in results_list:
            if r.ok and r.candidate.candidate_id in timings:
                val = timings[r.candidate.candidate_id]
                if isinstance(val, (tuple, list)) and len(val) >= 2:
                    med_us = float(val[0])
                    tf = float(val[1]) if val[1] is not None else None
                else:
                    med_us = float(val)
                    tf = r.tflops
                updated.append(dataclasses.replace(r, median_us=med_us, tflops=tf))
            else:
                updated.append(r)

        # Re-rank: timed passing survivors by lowest median_us, then untimed passing by score, then failed
        def _sort_key(r: SynthesizedResult) -> tuple[Any, ...]:
            if r.ok and r.median_us is not None:
                return (0, float(r.median_us), -r.candidate.roofline_score, r.candidate.candidate_id)
            if r.ok:
                return (1, 0.0, -r.candidate.roofline_score, r.candidate.candidate_id)
            return (2, 0.0, -r.candidate.roofline_score, r.candidate.candidate_id)

        updated.sort(key=_sort_key)
        results_list = updated

    return SynthesisReport(
        name=space.name,
        family=space.family,
        target=space.target,
        filter_stats=stats,
        results=tuple(results_list),
        pruned=tuple(pruned_list),
        dedup_dropped=dedup_dropped,
        compile_only=compile_only,
        elapsed_s=time.perf_counter() - t0,
    )


# --------------------------------------------------------------------------- High-Level Entry Points
def synthesize_blockwise_fp8_schedules(
    *,
    target: str = "sm_100f",
    ab_stages: Sequence[int] | None = None,
    acc_stages: Sequence[int] | None = None,
    grouped: bool = False,
    out_dtype: str = "bfloat16",
    rubin_aux_tmem_cols: Sequence[int] | None = None,
    compile_top_k: int = 8,
    compile: bool = True,
    allow_spill: bool = False,
    bench_fn: Callable[[tuple[SynthesizedResult, ...]], dict[str, float | tuple[float, float]]] | None = None,
    max_states: int = 25000,
    stage_cap: int | None = None,
) -> SynthesisReport:
    """Synthesize and optionally compile 2-CTA DeepSeek FP8 blockwise GEMM schedules on CPU."""
    is_rubin = str(target).startswith("sm_107")
    eff_ab = ((2, 3, 4, 5, 6, 7, 8) if is_rubin else (2, 3, 4, 5, 6)) if ab_stages is None else ab_stages
    eff_acc = ((1, 2, 4) if is_rubin else (1, 2)) if acc_stages is None else acc_stages
    mode = "grouped" if grouped else "dense"
    space = blockwise_fp8_schedule_space(
        target=target,
        ab_stages=eff_ab,
        acc_stages=eff_acc,
        grouped=(bool(grouped),),
        rubin_aux_tmem_cols=rubin_aux_tmem_cols,
        name=f"blockwise_fp8_{mode}",
    )

    compile_fn: Callable[[ScheduleCandidate], Any] | None = None
    prewarm_fn: Callable[[Sequence[ScheduleCandidate]], None] | None = None
    if compile:
        from ._device._blockwise_fp8_sm10x_cute import compile_blockwise_fp8_candidates_parallel

        batch_results: dict[str, dict[str, Any]] = {}

        def _prewarm_bw(cands: Sequence[ScheduleCandidate]) -> None:
            items = []
            for cand in cands:
                p = cand.params_dict()
                items.append(
                    {
                        "candidate_id": cand.candidate_id,
                        "target": cand.target,
                        "out_dtype": out_dtype,
                        "grouped": bool(p["grouped"]),
                        "ab_stages": int(p["ab_stages"]),
                        "acc_stages": int(p["acc_stages"]),
                        "rubin_aux_tmem_cols": int(p.get("rubin_aux_tmem_cols", 0)),
                    }
                )
            batch_results.update(
                compile_blockwise_fp8_candidates_parallel(items, allow_spill=allow_spill)
            )

        def _compile_bw(cand: ScheduleCandidate) -> dict[str, Any]:
            if cand.candidate_id not in batch_results:
                _prewarm_bw((cand,))
            return batch_results[cand.candidate_id]

        prewarm_fn = _prewarm_bw
        compile_fn = _compile_bw

    return synthesize_schedules(
        space,
        compile_fn=compile_fn,
        prewarm_fn=prewarm_fn,
        compile_top_k=compile_top_k,
        allow_spill=allow_spill,
        lint=True,
        bench_fn=bench_fn,
        max_states=max_states,
        stage_cap=stage_cap,
    )


def synthesize_fp8_attn_schedules(
    *,
    target: str = "sm_100f",
    head_dim: int = 128,
    kv_stages: Sequence[int] | None = None,
    causal: bool = True,
    compile_top_k: int = 8,
    compile: bool = True,
    allow_spill: bool = False,
    bench_fn: Callable[[tuple[SynthesizedResult, ...]], dict[str, float | tuple[float, float]]] | None = None,
    max_states: int = 25000,
    stage_cap: int | None = None,
) -> SynthesisReport:
    """Synthesize and optionally compile 1-CTA FP8 E4M3 ``tcgen05`` FlashAttention-4 schedules on CPU."""
    is_rubin = str(target).startswith("sm_107")
    eff_kv = ((2, 3, 4, 5, 6, 7, 8) if is_rubin else (2, 3, 4, 5, 6)) if kv_stages is None else kv_stages
    space = fp8_attn_schedule_space(
        target=target,
        head_dim=(int(head_dim),),
        kv_stages=eff_kv,
        causal=(bool(causal),),
        name=f"fp8_attn_d{head_dim}",
    )

    compile_fn: Callable[[ScheduleCandidate], Any] | None = None
    prewarm_fn: Callable[[Sequence[ScheduleCandidate]], None] | None = None
    if compile:
        from ._device._fp8_attn_sm10x_cute import compile_fp8_attn_candidates_parallel

        batch_results: dict[str, dict[str, Any]] = {}

        def _prewarm_fp8_attn(cands: Sequence[ScheduleCandidate]) -> None:
            items = []
            for cand in cands:
                p = cand.params_dict()
                items.append(
                    {
                        "candidate_id": cand.candidate_id,
                        "target": cand.target,
                        "head_dim": int(p["head_dim"]),
                        "causal": bool(p["causal"]),
                        "kv_stages": int(p["kv_stages"]),
                    }
                )
            batch_results.update(
                compile_fp8_attn_candidates_parallel(items, allow_spill=allow_spill)
            )

        def _compile_fp8_attn(cand: ScheduleCandidate) -> dict[str, Any]:
            if cand.candidate_id not in batch_results:
                _prewarm_fp8_attn((cand,))
            return batch_results[cand.candidate_id]

        prewarm_fn = _prewarm_fp8_attn
        compile_fn = _compile_fp8_attn

    return synthesize_schedules(
        space,
        compile_fn=compile_fn,
        prewarm_fn=prewarm_fn,
        compile_top_k=compile_top_k,
        allow_spill=allow_spill,
        lint=True,
        bench_fn=bench_fn,
        max_states=max_states,
        stage_cap=stage_cap,
    )


def synthesize_attn_bwd_reg_splits(
    *,
    target: str = "sm_100f",
    head_dim: int = 128,
    cta_group: int = 2,
    q_stages: Sequence[int] = (1, 2),
    reg_bounds: Sequence[tuple[int, int]] = ((64, 160), (128, 224), (128, 224), (32, 128)),
    max_splits: int = 24,
    nondet_dq: bool = False,
    max_states: int = 25000,
    stage_cap: int | None = None,
) -> SynthesisReport:
    """Enumerate and Peled-POR-verify 4-WG ``CTAPOOL`` register splits for 16-warp attention backward."""
    splits = enumerate_reg_splits(
        reg_bounds,
        total_warps=16,
        exact_fill=False,
        max_splits=max_splits,
    )
    space = attention_bwd_schedule_space(
        target=target,
        head_dim=head_dim,
        cta_groups=(int(cta_group),),
        q_stages=q_stages,
        nondet_dq=(bool(nondet_dq),),
        reg_splits=splits,
        name=f"attn_bwd_reg_splits_d{head_dim}_{cta_group}cta",
    )
    return synthesize_schedules(
        space,
        compile_fn=None,
        max_states=max_states,
        stage_cap=stage_cap,
    )


def _clone_program_with_pins(prog: Any, target: str, pins: dict[str, Any]) -> Any:
    p = copy.copy(prog)
    if hasattr(p, "graph"):
        g = p.graph
        p.graph = dataclasses.replace(
            g,
            pins=dict(g.pins),
            pin_why=dict(g.pin_why),
            pin_targets=dict(g.pin_targets),
        )
    p.target = str(target)
    if pins:
        p.pin(pins, "sleek.dsl.synthesize candidate")
    return p


def _build_program_ws_spec(prog: Any, plan: Any, target: str):
    """Dispatch a planned Sleek ``Program`` to its corresponding ``Tcgen05Spec`` builder."""
    from ._core.ws.tcgen05_attn import build_desk_attn_spec, build_tcgen05_attn_spec
    from ._core.ws.tcgen05_attn_bwd import build_tcgen05_attn_bwd_spec
    from ._core.ws.tcgen05_gemm import (
        build_desk_gemm_spec,
        build_grouped_gemm_spec,
        build_tcgen05_gemm_spec,
    )
    from ._core.ws.tcgen05_grouped import build_tcgen05_grouped_spec

    fam = plan.get("family")
    mma_op = str(plan.get("mma_op") or "")
    tgt_obj = TARGETS.get(target)
    tgt_has_tcgen05 = bool(tgt_obj.has("tcgen05")) if tgt_obj is not None else False
    is_tcgen05 = mma_op.startswith("tcgen05")

    if fam == "attention" and is_tcgen05:
        if plan.get("attn.op") == "bwd_tc_gqa":
            return build_tcgen05_attn_bwd_spec(
                head_dim=int(plan["attn.head_dim"]),
                cta_group=int(plan.get("tcgen05.bwd_cta_group", 1)),
                q_stages=plan.get("tcgen05.q_stages"),
                target=target,
                name=prog.name,
            )
        return build_tcgen05_attn_spec(prog, plan)
    if fam == "attention":
        return build_desk_attn_spec(prog, plan)
    if fam == "grouped_gemm":
        if tgt_has_tcgen05:
            return build_tcgen05_grouped_spec(prog, plan)
        return build_grouped_gemm_spec(prog, plan)
    if fam is None and is_tcgen05:
        return build_tcgen05_gemm_spec(prog, plan)
    if fam is None and mma_op:
        return build_desk_gemm_spec(prog, plan)
    raise EmitError(
        "E-WS",
        f"synthesize_program_schedules: program {prog.name!r} (family={fam!r}, mma_op={mma_op!r}) "
        "has no declarative Tcgen05Spec/desk schedule model",
        None,
        "pass a tcgen05/desk GEMM, attention, or grouped_gemm program",
    )


def _sample_domain_values(vals: Sequence[Any], current: Any, limit: int = 5) -> list[Any]:
    out = [v for v in vals if v != current]
    if len(out) <= limit:
        return out
    # Deterministically pick representative spread across large discrete domains (e.g. l2_group_size)
    picked = [out[0], out[len(out) // 3], out[(2 * len(out)) // 3], out[-1]]
    dedup: list[Any] = []
    for v in picked:
        if v not in dedup:
            dedup.append(v)
    return dedup[:limit]


def synthesize_program_schedules(
    prog: Any,
    *,
    target: str = "sm_100f",
    max_candidates: int = 24,
    compile_top_k: int = 6,
    compile: bool = False,
    allow_spill: bool = False,
    bench_fn: Callable[[tuple[SynthesizedResult, ...]], dict[str, float | tuple[float, float]]] | None = None,
    catalog: str | Path | None = None,
    artifact_dir: str | Path | None = None,
    max_states: int = 25000,
    stage_cap: int | None = None,
) -> SynthesisReport:
    """Enumerate legal ``code``-class schedule pins from ``make_plan(prog)``'s feasible domains,
    verify via ``build_tcgen05_*_spec`` + uncapped Peled-POR, and optionally compile & inspect on CPU.
    """
    if isinstance(prog, str):
        from ._core.catalog import load_catalog

        cat = load_catalog(catalog)
        prog = cat.program(prog)

    base_prog = _clone_program_with_pins(prog, target, {})
    base_plan = make_plan(base_prog)
    fam = str(base_plan.get("family") or "gemm")

    # Collect safe code-class feasible domains from Plan._feasible and Plan.fields
    feasible_map: dict[str, tuple[Any, ...]] = {}
    raw_feas = getattr(base_plan, "_feasible", None)
    if isinstance(raw_feas, dict):
        for fname, vals in raw_feas.items():
            if vals and len(vals) >= 2:
                feasible_map[str(fname)] = tuple(vals)
    for fname, _ in base_plan.fields:
        if fname not in feasible_map:
            vals = base_plan.feasible_for(fname)
            if vals and len(vals) >= 2:
                feasible_map[fname] = tuple(vals)

    safe_axes: list[str] = []
    for fname in list(_PRIORITY_SYNTH_FIELDS) + sorted(k for k in feasible_map if k not in _PRIORITY_SYNTH_FIELDS):
        if fname not in feasible_map or fname in _UNSAFE_SYNTH_FIELDS:
            continue
        try:
            if field_affects(fname) != "code":
                continue
        except KeyError:
            continue
        if fname not in safe_axes:
            safe_axes.append(fname)

    # Enumerate default + single-axis + high-value coupled schedule pins up to max_candidates
    pin_candidates: list[dict[str, Any]] = [{}]
    seen_pin_keys: set[tuple[tuple[str, Any], ...]] = {()}
    seen_plan_hashes: set[str] = {base_plan.hash()}

    def _maybe_add_pins(pins: dict[str, Any]) -> None:
        if len(pin_candidates) >= max_candidates:
            return
        pk = tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in pins.items()))
        if pk in seen_pin_keys:
            return
        seen_pin_keys.add(pk)
        try:
            pl = make_plan(_clone_program_with_pins(prog, target, pins))
        except (EmitError, ValueError):
            # Include invalid candidate once so resource pruning is visible in report
            pin_candidates.append(dict(pins))
            return
        ph = pl.hash()
        if ph in seen_plan_hashes:
            return
        seen_plan_hashes.add(ph)
        pin_candidates.append(dict(pins))

    for fname in safe_axes:
        if len(pin_candidates) >= max_candidates:
            break
        cur = base_plan.get(fname)
        for val in _sample_domain_values(feasible_map[fname], cur, limit=5):
            _maybe_add_pins({fname: val})
            # When switching cta_group to 1 on tcgen05 GEMM, also explore legal 1-CTA tile/cluster pairings
            if fname == "tcgen05.cta_group" and val == 1:
                if "tcgen05.mma_tiler_mn" in feasible_map:
                    for mt in ((128, 256), (128, 128)):
                        if mt in feasible_map["tcgen05.mma_tiler_mn"]:
                            _maybe_add_pins({"tcgen05.cta_group": 1, "tcgen05.mma_tiler_mn": mt})

    # Coupled pair: multicast cluster + CLC dynamic scheduling when both are feasible
    if (
        len(pin_candidates) < max_candidates
        and "tcgen05.cluster_shape_mn" in feasible_map
        and "tcgen05.tile_schedule" in feasible_map
        and "clc" in feasible_map["tcgen05.tile_schedule"]
    ):
        for cs in ((2, 2), (4, 2)):
            if cs in feasible_map["tcgen05.cluster_shape_mn"]:
                _maybe_add_pins({"tcgen05.cluster_shape_mn": cs, "tcgen05.tile_schedule": "clc"})

    space_entries: list[tuple[dict[str, Any], Callable[[], Any]]] = []
    for pins in pin_candidates:
        def _mk_spec(_pins: dict[str, Any] = pins):
            p_clone = _clone_program_with_pins(prog, target, _pins)
            pl = make_plan(p_clone)
            return _build_program_ws_spec(p_clone, pl, target)

        space_entries.append((dict(pins), _mk_spec))

    space = ScheduleSpace(
        name=str(getattr(prog, "name", "program")),
        family=fam,
        target=target,
        candidates=tuple(space_entries),
    )

    compile_fn: Callable[[ScheduleCandidate], Any] | None = None
    if compile:
        from ._core.base import resolve_compile_target
        from ._device.compile import ptx_of as _ptx_of
        from .inspect import inspect_artifact

        _art_root = Path(artifact_dir) if artifact_dir is not None else None
        if _art_root is not None:
            _art_root.mkdir(parents=True, exist_ok=True)

        def _compile_prog(cand: ScheduleCandidate) -> dict[str, Any]:
            pins = cand.params_dict()
            p_clone = _clone_program_with_pins(prog, cand.target, pins)
            eff_arch = resolve_compile_target(p_clone, cand.target)
            safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", cand.candidate_id)

            def _run_in_dir(td: str) -> dict[str, Any]:
                pkl_path = os.path.join(td, "_prog.pkl")
                res_path = os.path.join(td, "_manifest.json")
                with open(pkl_path, "wb") as fh:
                    pickle.dump(p_clone, fh)
                worker_code = (
                    "import json, pickle, sys; "
                    "from sleek.dsl._device.compile import build; "
                    "p = pickle.load(open(sys.argv[1], 'rb')); "
                    "m = build(p, out_dir=sys.argv[2], catalog=object(), check_lock=False); "
                    "open(sys.argv[3], 'w', encoding='utf-8').write(json.dumps(m))"
                )
                env = {
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": "",
                    "CUTE_DSL_ARCH": eff_arch,
                    "PYTHONDONTWRITEBYTECODE": "1",
                }
                sp = [p for p in sys.path if p]
                if env.get("PYTHONPATH"):
                    sp.append(env["PYTHONPATH"])
                if sp:
                    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(sp))
                proc = subprocess.run(
                    [sys.executable, "-c", worker_code, pkl_path, td, res_path],
                    capture_output=True,
                    text=True,
                    env=env,
                    check=False,
                )
                if proc.returncode != 0 or not os.path.isfile(res_path):
                    err_txt = (proc.stderr or proc.stdout or f"worker exited rc={proc.returncode}").strip()
                    tail = err_txt.splitlines()[-1] if err_txt else f"rc={proc.returncode}"
                    raise RuntimeError(f"isolated CuTe-DSL compile failed: {tail}")
                manifest = json.loads(Path(res_path).read_text(encoding="utf-8"))
                obj_file = os.path.join(td, str((manifest.get("object") or {}).get("file", f"{p_clone.name}.o")))
                ptx_file = _ptx_of(td, p_clone.name)
                ptx_info = manifest.get("ptx") or {}
                rep = inspect_artifact(
                    obj_file,
                    ptx_path=ptx_file,
                    target=cand.target,
                    max_stack_bytes=(-1 if allow_spill else 0),
                    with_sass=False,
                    lint_info=ptx_info,
                    ptx_norm=str(ptx_info.get("norm") or ""),
                    ptx_bag=str(ptx_info.get("bag") or ""),
                )
                errs = [
                    str(e)
                    for e in (rep.errors or ())
                    if not (allow_spill and "stack spill" in str(e).lower())
                ]
                if rep.pdl_lint == "fail" and not any("pdl" in e.lower() for e in errs):
                    errs.append(
                        f"sleek-ptx pdl_lint FAILED (waits={rep.pdl_wait_count}, launches={rep.pdl_launch_count})"
                    )
                ok = (rep.pdl_lint != "fail") and not errs
                return {
                    "regs": rep.regs,
                    "stack_bytes": rep.stack_bytes,
                    "fence_lint": rep.fence_lint,
                    "ptx_norm": rep.ptx_norm,
                    "ptx_bag": rep.ptx_bag,
                    "ok": ok,
                    "error": "; ".join(errs),
                }

            if _art_root is not None:
                out_sub = _art_root / safe_id
                out_sub.mkdir(parents=True, exist_ok=True)
                return _run_in_dir(str(out_sub))
            with tempfile.TemporaryDirectory(prefix="sleek_synth_") as td:
                return _run_in_dir(td)

        compile_fn = _compile_prog

    return synthesize_schedules(
        space,
        compile_fn=compile_fn,
        compile_top_k=compile_top_k,
        allow_spill=allow_spill,
        lint=True,
        bench_fn=bench_fn,
        max_states=max_states,
        stage_cap=stage_cap,
    )
