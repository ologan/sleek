# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tier-2 Peled-POR Offline Schedule Synthesizer core (Layer 4, pure Python stdlib).

Provides declarative Blackwell/Rubin schedule-space representations, legal ``setmaxnreg``
warpgroup register-split enumeration obeying the ``CTAPOOL`` conservation law, resource +
uncapped Peled-POR pruning and analytical roofline ranking, plus five reusable schedule-space
builders (GEMM, attention forward, attention backward, DeepSeek FP8 blockwise GEMM, and
FP8 E4M3 attention).

Strictly standard-library Python + Layer 3/4 ``_core`` imports:
ZERO ``numpy``, ZERO ``torch``, ZERO ``sleek.ptx``, ZERO ``sleek_ptx``, ZERO ``subprocess``.
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from ..base import TARGETS, EmitError, InternalScheduleError
from ..plan.schema import cta_reg_pool_ceiling
from .spec import (
    TCGEN05_MAX_CTA_THREADS,
    TCGEN05_MAX_REGS,
    TCGEN05_MIN_REGS,
    TCGEN05_REG_POOL,
    NamedBarrierSpec,
    RoleSchedule,
    SchedStep,
    Tcgen05Channel,
    Tcgen05Role,
    Tcgen05Spec,
    TmemPacker,
    pack_roles,
    tmem_alloc_chunks,
    tmem_round_up_cols,
)
from .tcgen05_attn_bwd import build_tcgen05_attn_bwd_spec
from .tcgen05_attn_fp8 import build_tcgen05_attn_fp8_spec
from .tcgen05_blockwise_fp8 import build_tcgen05_blockwise_fp8_spec

__all__ = [
    "PrunedCandidate",
    "ScheduleCandidate",
    "ScheduleSpace",
    "SynthesisFilterStats",
    "attention_bwd_schedule_space",
    "attention_fwd_schedule_space",
    "blockwise_fp8_schedule_space",
    "enumerate_reg_splits",
    "fp8_attn_schedule_space",
    "gemm_schedule_space",
    "prune_and_verify_space",
]

_VALID_PRUNE_STAGES = frozenset({"resource", "por", "compile", "spill", "lint", "duplicate"})


def _json_val(v: Any) -> Any:
    if isinstance(v, tuple):
        return [_json_val(x) for x in v]
    if isinstance(v, list):
        return [_json_val(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _json_val(val) for k, val in sorted(v.items())}
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return str(v)


def _fmt_param_val(v: Any) -> str:
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, (tuple, list)):
        return "x".join(_fmt_param_val(x) for x in v)
    return str(v)


def _canonical_params(params: dict[str, Any] | Sequence[tuple[str, Any]]) -> tuple[tuple[str, Any], ...]:
    items = params.items() if isinstance(params, dict) else params
    norm: list[tuple[str, Any]] = []
    for k, v in items:
        if isinstance(v, list):
            v = tuple(v)
        norm.append((str(k), v))
    norm.sort(key=lambda kv: kv[0])
    return tuple(norm)


def _make_candidate_id(family: str, params: tuple[tuple[str, Any], ...], seen: set[str]) -> str:
    pdict = dict(params)
    explicit = pdict.get("candidate_id")
    if isinstance(explicit, str) and explicit.strip():
        base = explicit.strip()
    elif not params:
        base = f"{family}_default"
    else:
        body = "_".join(f"{k}={_fmt_param_val(v)}" for k, v in params)
        base = f"{family}_{body}"
    cid = base
    suffix = 2
    while cid in seen:
        cid = f"{base}#{suffix}"
        suffix += 1
    seen.add(cid)
    return cid


def _effective_target_caps(target: str) -> tuple[int, int, bool]:
    """Return ``(smem_cap, tmem_cols, compile_only)`` for ``target`` using ``TARGETS``.

    Unknown targets return ``(0, 0, False)`` so Stage 1 resource checks prune them cleanly.
    """
    tgt = TARGETS.get(target)
    if tgt is None:
        return (0, 0, False)
    eff_smem = max(int(tgt.smem_capacity), int(tgt.max_cluster_smem_cap))
    return (eff_smem, int(tgt.tmem_cols), bool(tgt.compile_only))


def _is_rubin_target(target: str) -> bool:
    tgt = TARGETS.get(target)
    return bool(tgt.is_rubin) if tgt is not None else False


def _rounded_tmem_cols(packer: TmemPacker, tmem_cap: int) -> int:
    return tmem_round_up_cols(packer.total_cols, max_cols=tmem_cap)


def _as_int_seq(val: int | Sequence[int]) -> tuple[int, ...]:
    if isinstance(val, (int, bool)):
        return (int(val),)
    return tuple(int(x) for x in val)


def _as_bool_seq(val: bool | Sequence[bool]) -> tuple[bool, ...]:
    if isinstance(val, bool):
        return (val,)
    return tuple(bool(x) for x in val)


# --------------------------------------------------------------------------- Core Data Types
@dataclass(frozen=True)
class ScheduleCandidate:
    """One resource-checked, Peled-POR-verified schedule candidate."""

    candidate_id: str
    family: str
    target: str
    params: tuple[tuple[str, Any], ...]
    spec: Tcgen05Spec
    tmem_cols: int
    smem_bytes: int
    smem_cap: int
    reg_total: int
    reg_pool: int
    por_states: int = 0
    por_max_depth: int = 0
    por_truncated: bool = False
    roofline_score: float = 0.0
    notes: str = ""

    def params_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.params}

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "family": self.family,
            "target": self.target,
            "params": {k: _json_val(v) for k, v in self.params},
            "spec_name": self.spec.name,
            "cta_group": self.spec.cta_group,
            "cluster_shape": list(self.spec.cluster_shape),
            "total_warps": self.spec.total_warps,
            "total_threads": self.spec.total_threads,
            "use_clc": self.spec.use_clc,
            "use_pdl": self.spec.use_pdl,
            "tmem_cols": self.tmem_cols,
            "smem_bytes": self.smem_bytes,
            "smem_cap": self.smem_cap,
            "reg_total": self.reg_total,
            "reg_pool": self.reg_pool,
            "por_states": self.por_states,
            "por_max_depth": self.por_max_depth,
            "por_truncated": self.por_truncated,
            "roofline_score": self.roofline_score,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class PrunedCandidate:
    """One candidate eliminated during resource, POR, compile, spill, lint, or dedup pruning."""

    candidate_id: str
    params: tuple[tuple[str, Any], ...]
    stage: str  # "resource" | "por" | "compile" | "spill" | "lint" | "duplicate"
    reason: str

    def __post_init__(self) -> None:
        if self.stage not in _VALID_PRUNE_STAGES:
            raise ValueError(f"PrunedCandidate: unknown stage {self.stage!r} (expected {sorted(_VALID_PRUNE_STAGES)})")

    def params_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.params}

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "params": {k: _json_val(v) for k, v in self.params},
            "stage": self.stage,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ScheduleSpace:
    """Declarative candidate schedule space feeding ``prune_and_verify_space``."""

    name: str
    family: str
    target: str
    candidates: tuple[tuple[dict[str, Any], Callable[[], Tcgen05Spec]], ...]

    def with_candidate(
        self,
        params: dict[str, Any],
        builder: Callable[[], Tcgen05Spec] | Tcgen05Spec,
    ) -> ScheduleSpace:
        fn: Callable[[], Tcgen05Spec] = (lambda s=builder: s) if isinstance(builder, Tcgen05Spec) else builder
        return ScheduleSpace(
            name=self.name,
            family=self.family,
            target=self.target,
            candidates=self.candidates + ((dict(params), fn),),
        )


@dataclass(frozen=True)
class SynthesisFilterStats:
    """Aggregate funnel counts from Stage 1 (resource) and Stage 2 (Peled-POR)."""

    total_enumerated: int
    pruned_resource: int
    pruned_por: int
    por_verified: int
    por_total_states: int
    por_any_truncated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_enumerated": self.total_enumerated,
            "pruned_resource": self.pruned_resource,
            "pruned_por": self.pruned_por,
            "por_verified": self.por_verified,
            "por_total_states": self.por_total_states,
            "por_any_truncated": self.por_any_truncated,
        }


# --------------------------------------------------------------------------- Register Split Enumerator
def enumerate_reg_splits(
    warpgroup_bounds: Sequence[tuple[int, int]],
    *,
    total_warps: int,
    reg_pool: int = TCGEN05_REG_POOL,
    step: int = 8,
    exact_fill: bool = False,
    max_splits: int = 64,
) -> tuple[tuple[int, ...], ...]:
    """Enumerate legal ``setmaxnreg`` warpgroup register tuples satisfying ``CTAPOOL`` by construction.

    Every returned tuple ``(r_wg0, r_wg1, ...)`` obeys:
      - ``r_i`` is a multiple of ``8`` within ``[max(24, lo_i), min(256, hi_i)]``,
      - ``sum(128 * r_i) <= cta_reg_pool`` where ``cta_reg_pool`` is computed by
        ``cta_reg_pool_ceiling(total_warps, reg_pool=reg_pool)``,
      - deterministic ranking preferring full ``CTAPOOL`` utilization, symmetric balance across
        identical-bound warpgroups, and compute-heavier allocation for higher-bound warpgroups.
    """
    bounds = tuple((int(lo), int(hi)) for lo, hi in warpgroup_bounds)
    n_wg = len(bounds)
    if n_wg == 0 or max_splits <= 0:
        return ()
    st = int(step)
    if st < 8 or (st % 8) != 0:
        raise ValueError(f"enumerate_reg_splits: step must be a positive multiple of 8, got {step}")

    _, _, cta_reg_pool = cta_reg_pool_ceiling(int(total_warps), reg_pool=int(reg_pool), reg_unit=8)
    max_sum = cta_reg_pool // 128

    domains: list[tuple[int, ...]] = []
    for lo, hi in bounds:
        c_lo = max(TCGEN05_MIN_REGS, lo)
        c_hi = min(TCGEN05_MAX_REGS, hi)
        # Round c_lo up to multiple of 8, c_hi down to multiple of 8
        r_lo = ((c_lo + 7) // 8) * 8
        r_hi = (c_hi // 8) * 8
        if r_lo > r_hi:
            return ()
        vals = tuple(range(r_lo, r_hi + 1, st))
        if not vals:
            return ()
        domains.append(vals)

    min_possible = sum(d[0] for d in domains)
    max_possible = sum(d[-1] for d in domains)
    if min_possible > max_sum:
        return ()
    if exact_fill and max_possible < max_sum:
        return ()

    # Suffix min/max sums for branch-and-bound pruning
    suf_min = [0] * (n_wg + 1)
    suf_max = [0] * (n_wg + 1)
    for i in range(n_wg - 1, -1, -1):
        suf_min[i] = suf_min[i + 1] + domains[i][0]
        suf_max[i] = suf_max[i + 1] + domains[i][-1]

    # Target sums in descending order (highest CTAPOOL utilization first)
    top_sum = min(max_sum, max_possible)
    if exact_fill:
        target_sums = (max_sum,) if min_possible <= max_sum <= max_possible else ()
    else:
        # Align top_sum to achievable step granularity below max_sum
        target_sums = tuple(range(top_sum, min_possible - 1, -8))

    collected: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    node_budget = max(50000, max_splits * 2000)
    nodes_used = 0
    cur: list[int] = [0] * n_wg

    def _dfs(idx: int, rem: int) -> None:
        nonlocal nodes_used
        if nodes_used >= node_budget:
            return
        if idx == n_wg:
            if rem == 0:
                tup = tuple(cur)
                if tup not in seen:
                    seen.add(tup)
                    collected.append(tup)
            return
        if rem < suf_min[idx] or rem > suf_max[idx]:
            return
        nodes_used += 1
        lo_next = suf_min[idx + 1]
        hi_next = suf_max[idx + 1]
        for v in domains[idx]:
            rem_next = rem - v
            if rem_next < lo_next:
                break
            if rem_next > hi_next:
                continue
            cur[idx] = v
            _dfs(idx + 1, rem_next)
            if nodes_used >= node_budget:
                return

    for tsum in target_sums:
        if tsum < min_possible or tsum > max_possible:
            continue
        _dfs(0, tsum)
        # Once we have at least max_splits valid splits at higher sums, lower sums would
        # strictly rank below them under primary key (-sum(split)), so stop descending.
        if len(collected) >= max_splits:
            break

    if not collected:
        return ()

    # Deterministic ranking:
    # 1. Higher CTAPOOL utilization (-sum(split))
    # 2. Balance among warpgroups with identical bounds (e.g. compute_0 == compute_1)
    # 3. Balanced + compute-heavier preference weighted toward higher-bound warpgroups
    # 4. Lexicographic tie-break favoring larger compute WGs
    hi_vals = [d[-1] for d in domains]
    lo_vals = [d[0] for d in domains]
    max_hi = max(hi_vals)
    min_hi = min(hi_vals)
    equal_pairs = [
        (i, j)
        for i in range(n_wg)
        for j in range(i + 1, n_wg)
        if bounds[i] == bounds[j]
    ]
    # Preferred normalized position within each WG's [lo, hi]:
    # higher-bound WGs prefer higher fraction (compute-heavier), lower-bound WGs prefer moderate fraction
    pref_targets: list[float] = []
    for i in range(n_wg):
        if max_hi == min_hi:
            frac = 0.5
        else:
            rel = (hi_vals[i] - min_hi) / float(max_hi - min_hi)
            frac = 0.35 + 0.35 * rel  # 0.35 for helper WGs -> 0.70 for compute WGs
        pref_targets.append(lo_vals[i] + frac * (hi_vals[i] - lo_vals[i]))

    def _rank_key(split: tuple[int, ...]) -> tuple[Any, ...]:
        total = sum(split)
        sym_pen = sum(abs(split[i] - split[j]) for i, j in equal_pairs)
        scale = total / max(1.0, sum(pref_targets))
        dev = sum(((split[i] - pref_targets[i] * scale) ** 2) for i in range(n_wg))
        compute_bias = -sum(split[i] * hi_vals[i] for i in range(n_wg))
        return (-total, sym_pen, round(dev, 6), compute_bias, tuple(-r for r in split))

    collected.sort(key=_rank_key)
    return tuple(collected[:max_splits])


# --------------------------------------------------------------------------- Analytical Roofline & POR Pruning
def _estimate_por_max_depth(spec: Tcgen05Spec, bfs: dict[str, Any]) -> int:
    if isinstance(bfs.get("max_depth"), int) and bfs["max_depth"] > 0:
        return int(bfs["max_depth"])
    t_cases = bfs.get("t_cases") or (2,)
    k_cases = bfs.get("k_cases") or (2,)
    max_t = max((int(t) for t in t_cases), default=1)
    max_k = max((int(k) for k in k_cases), default=1)
    depth = 0
    for rs in spec.schedules:
        role_steps = (
            len(rs.prologue)
            + max_t * (len(rs.per_tile) + max_k * len(rs.per_k) + len(rs.per_tile_epilogue))
            + len(rs.tail)
        )
        depth += role_steps
    return depth


def _compute_roofline_score(
    spec: Tcgen05Spec,
    params: dict[str, Any],
    *,
    eff_smem_cap: int,
    tmem_cap: int,
    reg_total: int,
    reg_pool: int,
) -> float:
    """Deterministic analytical roofline proxy (higher = better)."""
    score = 0.0

    # 1. Pipeline depth (TMA / async rings + accumulator stages)
    pipe_stages = max(
        (c.stages for c in spec.channels if c.kind in ("tma_to_mma", "tma_to_threads", "async_ring")),
        default=1,
    )
    acc_stages = max(
        (c.stages for c in spec.channels if c.kind == "mma_to_threads"),
        default=1,
    )
    score += 2.0 * math.log2(1.0 + pipe_stages)
    score += 1.5 * math.log2(1.0 + acc_stages)

    # 2. CTA-group compute density, cluster multicast, CLC, PDL, and ping-pong concurrency
    if spec.cta_group == 2:
        score += 3.0
    cluster_size = max(1, int(spec.cluster_shape[0]) * int(spec.cluster_shape[1]) * int(spec.cluster_shape[2]))
    score += 1.0 * math.log2(float(cluster_size))
    if spec.use_clc:
        score += 0.6
    if spec.use_pdl:
        score += 0.4
    if params.get("ping_pong") is True or params.get("q_stage") == 2:
        score += 1.8

    # 3. TMEM & SMEM utilization within caps
    if tmem_cap > 0 and spec.tmem_cols > 0:
        tmem_used = max((tr.col_end for tr in spec.tmem_residents), default=spec.tmem_cols)
        tmem_util = min(1.0, float(tmem_used) / float(tmem_cap))
        score += 1.5 * tmem_util
    if eff_smem_cap > 0 and spec.smem_bytes > 0:
        smem_util = min(1.0, float(spec.smem_bytes) / float(eff_smem_cap))
        score += 1.2 * smem_util

    # 4. CTAPOOL register headroom (rewarding legal splits with headroom while keeping compute budgets)
    if reg_pool > 0 and reg_total > 0:
        headroom = max(0.0, 1.0 - float(reg_total) / float(reg_pool))
        score += 0.5 * headroom
    else:
        score += 0.25

    return round(score, 6)


def _check_spec_resources(spec: Tcgen05Spec) -> tuple[int, int, int, int, str | None]:
    """Validate SMEM, TMEM, threads, and CTAPOOL conservation before POR.

    Returns ``(eff_smem_cap, tmem_cap, reg_total, cta_reg_pool, error_reason_or_None)``.
    """
    _, _, cta_reg_pool = cta_reg_pool_ceiling(max(1, spec.total_warps), reg_pool=spec.reg_pool, reg_unit=8)
    if spec.target not in TARGETS:
        return (
            0, 0, spec.total_regs, cta_reg_pool,
            f"unknown target {spec.target!r} (expected one of {sorted(TARGETS)})",
        )
    eff_smem_cap, tmem_cap, _ = _effective_target_caps(spec.target)

    if spec.total_threads > TCGEN05_MAX_CTA_THREADS:
        return (
            eff_smem_cap, tmem_cap, spec.total_regs, cta_reg_pool,
            f"CTA threads {spec.total_threads} > hardware limit {TCGEN05_MAX_CTA_THREADS}",
        )

    wg_regs: dict[int, int] = {}
    for r in spec.roles:
        if r.regs != 0:
            if r.regs < TCGEN05_MIN_REGS or r.regs > TCGEN05_MAX_REGS or (r.regs % 8) != 0:
                return (
                    eff_smem_cap, tmem_cap, spec.total_regs, cta_reg_pool,
                    f"role {r.name!r} regs={r.regs} must be multiple of 8 in [{TCGEN05_MIN_REGS}, {TCGEN05_MAX_REGS}]",
                )
            for w_i in range(r.warp_offset, r.warp_offset + r.warps):
                wg = w_i // 4
                if wg in wg_regs and wg_regs[wg] != r.regs:
                    return (
                        eff_smem_cap, tmem_cap, spec.total_regs, cta_reg_pool,
                        f"warpgroup {wg} register mismatch ({wg_regs[wg]} vs {r.regs} on role {r.name!r})",
                    )
                wg_regs[wg] = r.regs

    wg_total_regs = sum(128 * rv for rv in wg_regs.values())
    reg_total = wg_total_regs if wg_regs else spec.total_regs
    if wg_regs and (spec.total_regs > spec.reg_pool or wg_total_regs > cta_reg_pool):
        return (
            eff_smem_cap, tmem_cap, reg_total, cta_reg_pool,
            f"CTAPOOL register overflow: {wg_total_regs} > {cta_reg_pool} (reg_pool={spec.reg_pool})",
        )

    spec_smem_cap = spec.smem_cap if spec.smem_cap is not None else eff_smem_cap
    spec_smem_capacity = spec.smem_capacity if spec.smem_capacity is not None else spec_smem_cap
    max_declared_cap = max(spec_smem_cap, spec_smem_capacity)
    if max_declared_cap > eff_smem_cap:
        return (
            eff_smem_cap, tmem_cap, reg_total, cta_reg_pool,
            f"SMEM cap overflow: declared {max_declared_cap} B > hardware limit {eff_smem_cap} B (target={spec.target})",
        )
    declared_cap = min(spec_smem_cap, spec_smem_capacity)
    active_smem_cap = min(eff_smem_cap, declared_cap) if declared_cap > 0 else eff_smem_cap
    if spec.smem_bytes > active_smem_cap:
        return (
            eff_smem_cap, tmem_cap, reg_total, cta_reg_pool,
            f"SMEM overflow: {spec.smem_bytes} B > {active_smem_cap} B (target={spec.target})",
        )

    is_tmem = (
        spec.tmem_cols > 0
        or bool(spec.tmem_residents)
        or any(c.kind in ("tma_to_mma", "mma_to_threads", "threads_to_mma") for c in spec.channels)
    )
    if is_tmem:
        if tmem_cap <= 0 or spec.tmem_cols > tmem_cap:
            return (
                eff_smem_cap, tmem_cap, reg_total, cta_reg_pool,
                f"TMEM overflow: {spec.tmem_cols} cols > {tmem_cap} cols ({spec.target})",
            )
        try:
            tmem_alloc_chunks(spec.tmem_cols, max_cols=tmem_cap)
        except EmitError as exc:
            return (eff_smem_cap, tmem_cap, reg_total, cta_reg_pool, exc.message)
        for tr in spec.tmem_residents:
            if tr.col_start < 0 or tr.cols <= 0 or tr.stages < 1 or tr.col_end > spec.tmem_cols:
                return (
                    eff_smem_cap, tmem_cap, reg_total, cta_reg_pool,
                    f"TMEM resident {tr.name!r} [{tr.col_start}..{tr.col_end}) exceeds [0..{spec.tmem_cols})",
                )

    return (eff_smem_cap, tmem_cap, reg_total, cta_reg_pool, None)


def prune_and_verify_space(
    space: ScheduleSpace,
    *,
    max_states: int = 25000,
    stage_cap: int | None = None,
    allow_racy: bool = False,
    allow_truncated: bool = False,
) -> tuple[tuple[ScheduleCandidate, ...], tuple[PrunedCandidate, ...], SynthesisFilterStats]:
    """Prune a ``ScheduleSpace`` by hardware resources and uncapped Peled-POR, ranking survivors."""
    survivors: list[ScheduleCandidate] = []
    pruned: list[PrunedCandidate] = []
    seen_ids: set[str] = set()

    total_enumerated = len(space.candidates)
    pruned_resource = 0
    pruned_por = 0
    por_total_states = 0
    por_any_truncated = False

    for entry in space.candidates:
        if len(entry) == 3:
            explicit_id, raw_params, builder = entry  # type: ignore[misc]
            params_t = _canonical_params(raw_params)
            cid = str(explicit_id)
            if cid in seen_ids:
                cid = _make_candidate_id(space.family, params_t, seen_ids)
            else:
                seen_ids.add(cid)
        else:
            raw_params, builder = entry
            params_t = _canonical_params(raw_params)
            cid = _make_candidate_id(space.family, params_t, seen_ids)

        # Stage 1a: Construct Tcgen05Spec (catching resource/shape EmitErrors)
        try:
            spec = builder if isinstance(builder, Tcgen05Spec) else builder()
        except EmitError as exc:
            pruned_resource += 1
            pruned.append(PrunedCandidate(cid, params_t, stage="resource", reason=f"[{exc.code}] {exc.message}"))
            continue
        except (ValueError, InternalScheduleError) as exc:
            pruned_resource += 1
            pruned.append(PrunedCandidate(cid, params_t, stage="resource", reason=str(exc)))
            continue

        # Stage 1b: Static resource conservation (CTAPOOL, SMEM, TMEM, threads)
        eff_smem_cap, tmem_cap, reg_total, cta_reg_pool, res_err = _check_spec_resources(spec)
        if res_err is not None:
            pruned_resource += 1
            pruned.append(PrunedCandidate(cid, params_t, stage="resource", reason=res_err))
            continue

        # Stage 2: Uncapped Peled-POR verification
        try:
            ver = spec.verify(allow_racy=allow_racy, stage_cap=stage_cap, max_states=max_states)
        except (EmitError, InternalScheduleError) as exc:
            pruned_por += 1
            msg = f"[{exc.code}] {exc.message}" if isinstance(exc, EmitError) else str(exc)
            pruned.append(PrunedCandidate(cid, params_t, stage="por", reason=msg))
            continue

        bfs = ver.get("bfs") or {}
        states = int(bfs.get("total_states", 0))
        truncated = bool(bfs.get("truncated", False))
        max_depth = _estimate_por_max_depth(spec, bfs)
        por_total_states += states
        por_any_truncated = por_any_truncated or truncated

        if truncated and not allow_truncated:
            pruned_por += 1
            pruned.append(
                PrunedCandidate(
                    cid,
                    params_t,
                    stage="por",
                    reason=f"Peled-POR truncated at max_states={max_states} ({states} states explored)",
                )
            )
            continue

        pdict = dict(params_t)
        score = _compute_roofline_score(
            spec,
            pdict,
            eff_smem_cap=eff_smem_cap,
            tmem_cap=tmem_cap,
            reg_total=reg_total,
            reg_pool=cta_reg_pool,
        )
        survivors.append(
            ScheduleCandidate(
                candidate_id=cid,
                family=space.family,
                target=spec.target,
                params=params_t,
                spec=spec,
                tmem_cols=spec.tmem_cols,
                smem_bytes=spec.smem_bytes,
                smem_cap=eff_smem_cap,
                reg_total=reg_total,
                reg_pool=cta_reg_pool,
                por_states=states,
                por_max_depth=max_depth,
                por_truncated=truncated,
                roofline_score=score,
            )
        )

    survivors.sort(key=lambda c: (-c.roofline_score, c.candidate_id))
    stats = SynthesisFilterStats(
        total_enumerated=total_enumerated,
        pruned_resource=pruned_resource,
        pruned_por=pruned_por,
        por_verified=len(survivors),
        por_total_states=por_total_states,
        por_any_truncated=por_any_truncated,
    )
    return tuple(survivors), tuple(pruned), stats


# --------------------------------------------------------------------------- Schedule Space Builders
def _build_synth_gemm_spec(
    *,
    name: str,
    target: str,
    cta_group: int,
    cluster_shape: tuple[int, int],
    ab_stages: int,
    acc_stages: int,
    tile_k: int,
    use_clc: bool,
    mma_n: int = 256,
) -> Tcgen05Spec:
    cg = int(cta_group)
    cm, cn = int(cluster_shape[0]), int(cluster_shape[1])
    st = int(ab_stages)
    ast = int(acc_stages)
    tk = int(tile_k)

    if cg not in (1, 2):
        raise EmitError("E-WS", f"{name}: unsupported cta_group={cg}", None, "use 1 or 2")
    if cm < cg or (cm % cg) != 0 or cn < 1 or (cm * cn) > 16:
        raise EmitError(
            "E-SHAPE",
            f"{name}: invalid cluster_shape=({cm}, {cn}, 1) for cta_group={cg}",
            None,
            "use cluster_m % cta_group == 0 and cluster_m * cluster_n <= 16",
        )
    if st < 2 or ast < 1 or tk <= 0:
        raise EmitError("E-SHAPE", f"{name}: invalid ab_stages={st}, acc_stages={ast}, tile_k={tk}", None, "use valid positive tile/stage counts")

    eff_smem_cap, tmem_cap, _ = _effective_target_caps(target)
    if tmem_cap <= 0:
        raise EmitError("E-TARGET", f"{name}: target {target!r} has no tcgen05 TMEM", None, "target sm_100f, sm_103f, or sm_107f")

    cta_m = 128
    a_bytes_cta = cta_m * tk * 2
    b_bytes_cta = (mma_n // cg) * tk * 2
    ab_stage_bytes = a_bytes_cta + b_bytes_cta
    epi_stages = 2
    epi_bytes = epi_stages * 64 * 64 * 2
    smem_bytes = st * ab_stage_bytes + epi_bytes + 512

    packer = TmemPacker(limit=tmem_cap)
    packer.alloc("tAcc", cols=mma_n, dtype="f32", layout="acc", stages=ast)
    if tmem_cap >= 576 and packer.total_cols == 512:
        # Vera Rubin 576-col PTX 9.5 .exclusive TMEM: reserve 64-col auxiliary/scale region
        packer.alloc("tAux", cols=64, dtype="f32", layout="scale", stages=1)
    tmem_res = packer.build()
    tmem_cols = _rounded_tmem_cols(packer, tmem_cap)

    roles_list: list[Tcgen05Role] = [
        Tcgen05Role("epilogue", "epilogue", warps=4, regs=0, cta_scope="all", warp_offset=0),
        Tcgen05Role("mma", "mma", warps=1, regs=0, cta_scope="leader", warp_offset=4),
        Tcgen05Role("tma", "load", warps=1, regs=0, cta_scope="all", warp_offset=5),
    ]
    if use_clc:
        roles_list.append(Tcgen05Role("scheduler", "scheduler", warps=1, regs=0, cta_scope="leader", warp_offset=6))
    roles = tuple(roles_list)
    total_threads = sum(r.threads for r in roles)

    mcast_m = cm // cg
    mcast_n = cn
    mcast_peers = mcast_m + mcast_n - 1
    channels_list: list[Tcgen05Channel] = [
        Tcgen05Channel(
            "ab", "tma_to_mma", "tma", ("mma",), st, "cluster",
            ab_stage_bytes, cg, resource="sAB", stage_bytes=ab_stage_bytes, mcast_peers=mcast_peers,
        ),
        Tcgen05Channel(
            "acc", "mma_to_threads", "mma", ("epilogue",), ast, "cluster",
            0, cg, resource="tAcc",
        ),
    ]
    if use_clc:
        channels_list.append(
            Tcgen05Channel(
                "clc", "clc_fetch", "scheduler", ("epilogue", "mma", "tma"),
                stages=1, scope="cta", tx_bytes_per_cta=16, cta_group=cg, resource="clc_resp",
            )
        )

    named_bars = (
        NamedBarrierSpec(1, 128, "epilogue SMEM store staging"),
        NamedBarrierSpec(2, total_threads, "TMEM allocation retrieve"),
    )

    pro_sync = (SchedStep("cluster_sync", "init"),) if cg == 2 else (SchedStep("named_barrier", "init"),)
    tail_sync = (SchedStep("named_barrier", "exit"),)
    post_dealloc = (SchedStep("cluster_sync", "done"),) if cg == 2 else ()
    clc_wait = (SchedStep("wait", "clc"), SchedStep("clc_wait_decode", "clc")) if use_clc else ()
    clc_rel = (SchedStep("release", "clc"),) if use_clc else ()

    schedules: list[RoleSchedule] = [
        RoleSchedule(
            role="epilogue",
            prologue=pro_sync,
            per_tile=clc_wait,
            per_k=(),
            per_tile_epilogue=(
                SchedStep("wait", "acc"),
                SchedStep("tmem_load", "acc", multiplicity=4),
                SchedStep("wait_tmem_ld", "acc"),
                SchedStep("fence_proxy", "sC", multiplicity=4),
                SchedStep("tma_store_commit", "sC", multiplicity=4),
                SchedStep("release", "acc"),
            ) + clc_rel,
            tail=(SchedStep("tma_store_wait", "sC", wait_group=0),) + tail_sync + post_dealloc,
        ),
        RoleSchedule(
            role="mma",
            prologue=pro_sync + (SchedStep("tmem_alloc", "tAcc"),),
            per_tile=clc_wait + (SchedStep("acquire", "acc"),),
            per_k=(
                SchedStep("wait", "ab"),
                SchedStep("issue_mma", sources=("ab",), dest="acc"),
                SchedStep("release", "ab"),
            ),
            per_tile_epilogue=(SchedStep("commit", "acc"),) + clc_rel,
            tail=(SchedStep("tail_drain", "acc"),) + tail_sync + (SchedStep("tmem_dealloc", "tAcc"),) + post_dealloc,
        ),
        RoleSchedule(
            role="tma",
            prologue=pro_sync,
            per_tile=clc_wait,
            per_k=(
                SchedStep("acquire", "ab"),
                SchedStep("issue_tma", "ab", bytes=a_bytes_cta, operand="a"),
                SchedStep("issue_tma", "ab", bytes=b_bytes_cta, operand="b"),
                SchedStep("commit", "ab"),
            ),
            per_tile_epilogue=clc_rel,
            tail=(SchedStep("tail_drain", "ab"),) + tail_sync + post_dealloc,
        ),
    ]
    if use_clc:
        schedules.append(
            RoleSchedule(
                role="scheduler",
                prologue=pro_sync,
                per_tile=(
                    SchedStep("acquire", "clc"),
                    SchedStep("clc_try_cancel", "clc"),
                    SchedStep("commit", "clc"),
                ),
                per_k=(),
                per_tile_epilogue=(),
                tail=tail_sync + post_dealloc,
            )
        )

    return Tcgen05Spec(
        name=name,
        roles=roles,
        tmem_residents=tmem_res,
        channels=tuple(channels_list),
        named_barriers=named_bars,
        schedules=tuple(schedules),
        operand_provenance=(("a", "static"), ("b", "static")),
        smem_bytes=smem_bytes,
        smem_cap=eff_smem_cap,
        smem_capacity=eff_smem_cap,
        tmem_cols=tmem_cols,
        target=target,
        cta_group=cg,
        cluster_shape=(cm, cn, 1),
        use_clc=use_clc,
        use_pdl=False,
        allocator_role="mma",
        family="gemm",
        meta=(
            ("cta_group", cg),
            ("cluster_shape_mn", (cm, cn)),
            ("ab_stages", st),
            ("acc_stages", ast),
            ("tile_k", tk),
            ("use_clc", bool(use_clc)),
        ),
    )


def gemm_schedule_space(
    *,
    target: str = "sm_100f",
    cta_groups: Sequence[int] = (1, 2),
    cluster_shapes: Sequence[tuple[int, int]] = ((1, 1), (2, 1), (2, 2), (4, 2)),
    ab_stages: Sequence[int] | None = None,
    acc_stages: Sequence[int] = (1, 2),
    tile_k: int = 64,
    use_clc: Sequence[bool] = (False, True),
    name: str = "synth_gemm",
) -> ScheduleSpace:
    """Build a declarative 1-CTA/2-CTA persistent ``tcgen05`` GEMM schedule space."""
    eff_ab = (
        ((2, 3, 4, 5, 6, 7, 8) if _is_rubin_target(target) else (2, 3, 4, 5, 6))
        if ab_stages is None
        else _as_int_seq(ab_stages)
    )
    cgs = _as_int_seq(cta_groups)
    asts = _as_int_seq(acc_stages)
    clcs = _as_bool_seq(use_clc)
    cshapes = tuple((int(m), int(n)) for m, n in cluster_shapes)

    cands: list[tuple[dict[str, Any], Callable[[], Tcgen05Spec]]] = []
    for cg in cgs:
        for cs in cshapes:
            for st in eff_ab:
                for ast in asts:
                    for clc in clcs:
                        params = {
                            "cta_group": cg,
                            "cluster_shape": cs,
                            "ab_stages": st,
                            "acc_stages": ast,
                            "tile_k": int(tile_k),
                            "use_clc": clc,
                        }
                        spec_nm = f"{name}_cg{cg}_c{cs[0]}x{cs[1]}_ab{st}_acc{ast}_clc{int(clc)}"

                        def _mk(
                            _nm: str = spec_nm,
                            _cg: int = cg,
                            _cs: tuple[int, int] = cs,
                            _st: int = st,
                            _ast: int = ast,
                            _clc: bool = clc,
                        ) -> Tcgen05Spec:
                            return _build_synth_gemm_spec(
                                name=_nm,
                                target=target,
                                cta_group=_cg,
                                cluster_shape=_cs,
                                ab_stages=_st,
                                acc_stages=_ast,
                                tile_k=int(tile_k),
                                use_clc=_clc,
                            )

                        cands.append((params, _mk))
    return ScheduleSpace(name=name, family="gemm", target=target, candidates=tuple(cands))


def _build_synth_attn_fwd_spec(
    *,
    name: str,
    target: str,
    head_dim: int,
    block_kv: int,
    cta_group: int,
    kv_stages: int,
    ping_pong: bool,
) -> Tcgen05Spec:
    bd = int(head_dim)
    bc = int(block_kv)
    cg = int(cta_group)
    st = int(kv_stages)
    if bd not in (64, 128):
        raise EmitError("E-SHAPE", f"{name}: unsupported head_dim={bd}", None, "use 64 or 128")
    if bc not in (64, 128):
        raise EmitError("E-SHAPE", f"{name}: unsupported block_kv={bc}", None, "use 64 or 128")
    if cg not in (1, 2):
        raise EmitError("E-WS", f"{name}: unsupported cta_group={cg}", None, "use 1 or 2")
    if st < 1:
        raise EmitError("E-WS", f"{name}: kv_stages must be >= 1, got {st}", None, "use >= 2")
    if not ping_pong and cg != 1:
        raise EmitError(
            "E-WS",
            f"{name}: single-stage (ping_pong=False) attention forward requires cta_group=1, got {cg}",
            None,
            "enable ping_pong=True for 2-CTA attention forward",
        )

    eff_smem_cap, tmem_cap, _ = _effective_target_caps(target)
    if tmem_cap <= 0:
        raise EmitError("E-TARGET", f"{name}: target {target!r} has no tcgen05 TMEM", None, "target sm_100f, sm_103f, or sm_107f")

    bm = 128
    q_stage = 2 if ping_pong else 1
    q_bytes = bm * bd * 2
    kv_bytes = (bc // cg) * bd * 2
    fixed_smem = q_stage * q_bytes + (bm * 64 * 2 if ping_pong else 0) + 4096
    smem_bytes = fixed_smem + 2 * st * kv_bytes
    s_reps = max(1, bc // 32)
    o_reps = max(1, bd // 32)

    if not ping_pong:
        roles = (
            Tcgen05Role("softmax", "epilogue", warps=4, regs=0, cta_scope="all", warp_offset=0),
            Tcgen05Role("mma", "mma", warps=1, regs=0, cta_scope="leader", warp_offset=4),
            Tcgen05Role("tma", "load", warps=1, regs=0, cta_scope="leader", warp_offset=5),
        )
        packer = TmemPacker(limit=tmem_cap)
        packer.alloc("tS", cols=bc, dtype="f32", layout="acc", stages=1, alias_group="sp0")
        packer.alias("tP", "tS", cols=bc // 2, dtype="bf16", layout="operand_a", col_offset=bc // 2, stages=1, alias_group="sp0")
        packer.alloc("tO", cols=bd, dtype="f32", layout="acc", stages=1, align=128)
        tmem_res = packer.build()
        tmem_cols = _rounded_tmem_cols(packer, tmem_cap)

        channels = (
            Tcgen05Channel("q", "tma_to_mma", "tma", ("mma",), 1, "cta", q_bytes, 1, resource="sQ"),
            Tcgen05Channel("k", "tma_to_mma", "tma", ("mma",), st, "cta", kv_bytes, 1, resource="sK"),
            Tcgen05Channel("v", "tma_to_mma", "tma", ("mma",), st, "cta", kv_bytes, 1, resource="sV"),
            Tcgen05Channel("s", "mma_to_threads", "mma", ("softmax",), 1, "cta", 0, 1, resource="tS"),
            Tcgen05Channel("p", "threads_to_mma", "softmax", ("mma",), 1, "cta", 0, 1, resource="tP"),
            Tcgen05Channel("o", "mma_to_threads", "mma", ("softmax",), 1, "cta", 0, 1, resource="tO"),
        )
        pro_sync = (SchedStep("named_barrier", "init"),)
        tail_sync = (SchedStep("named_barrier", "exit"),)
        tma_sched = RoleSchedule(
            role="tma",
            prologue=pro_sync,
            per_tile=(SchedStep("acquire", "q"), SchedStep("issue_tma", "q", bytes=q_bytes, operand="q"), SchedStep("commit", "q")),
            per_k=(
                SchedStep("acquire", "k"), SchedStep("issue_tma", "k", bytes=kv_bytes, operand="k"), SchedStep("commit", "k"),
                SchedStep("acquire", "v"), SchedStep("issue_tma", "v", bytes=kv_bytes, operand="v"), SchedStep("commit", "v"),
            ),
            tail=(SchedStep("tail_drain", "q"), SchedStep("tail_drain", "k"), SchedStep("tail_drain", "v")) + tail_sync,
        )
        mma_sched = RoleSchedule(
            role="mma",
            prologue=pro_sync + (SchedStep("tmem_alloc", "tS"),),
            per_tile=(SchedStep("wait", "q"),),
            per_k=(
                SchedStep("wait", "k"), SchedStep("acquire", "s"), SchedStep("issue_mma", sources=("q", "k"), dest="s"),
                SchedStep("commit", "s"), SchedStep("release", "k"),
                SchedStep("wait", "v"), SchedStep("wait", "p"), SchedStep("acquire", "o"),
                SchedStep("issue_mma", sources=("p", "v"), dest="o"), SchedStep("commit", "o"),
                SchedStep("release", "p"), SchedStep("release", "v"),
            ),
            per_tile_epilogue=(SchedStep("release", "q"),),
            tail=(SchedStep("tail_drain", "s"), SchedStep("tail_drain", "o")) + tail_sync + (SchedStep("tmem_dealloc", "tS"),),
        )
        sm_sched = RoleSchedule(
            role="softmax",
            prologue=pro_sync,
            per_k=(
                SchedStep("wait", "s"), SchedStep("tmem_load", "s", multiplicity=s_reps), SchedStep("wait_tmem_ld", "s"),
                SchedStep("release", "s"), SchedStep("acquire", "p"), SchedStep("tmem_store", "p", multiplicity=s_reps),
                SchedStep("wait_tmem_st", "p"), SchedStep("commit", "p"),
                SchedStep("wait", "o"), SchedStep("tmem_load", "o", multiplicity=2 * o_reps), SchedStep("wait_tmem_ld", "o", multiplicity=2),
                SchedStep("tmem_store", "o", multiplicity=o_reps), SchedStep("wait_tmem_st", "o"), SchedStep("release", "o"),
            ),
            tail=(SchedStep("tail_drain", "p"),) + tail_sync,
        )
        return Tcgen05Spec(
            name=name,
            roles=roles,
            tmem_residents=tmem_res,
            channels=channels,
            named_barriers=(NamedBarrierSpec(2, 192, "TMEM allocation retrieve"),),
            schedules=(tma_sched, mma_sched, sm_sched),
            operand_provenance=(("q", "static"), ("k", "static"), ("v", "static")),
            smem_bytes=smem_bytes,
            smem_cap=eff_smem_cap,
            smem_capacity=eff_smem_cap,
            tmem_cols=tmem_cols,
            target=target,
            cta_group=1,
            cluster_shape=(1, 1, 1),
            allocator_role="mma",
            family="attention",
            meta=(("q_stage", 1), ("bc", bc), ("bd", bd), ("kv_stages", st), ("cta_group", 1)),
        )

    # 16-warp (512 thr) Q-stage=2 ping-pong schedule with legal CTAPOOL split:
    # 128 * (192 + 192 + 72 + 56) = 65,536 == CTAPOOL(16w)
    scope = "cluster" if cg == 2 else "cta"
    pro_sync = (SchedStep("cluster_sync", "init"), SchedStep("named_barrier", "init")) if cg == 2 else (SchedStep("named_barrier", "init"),)
    tail_sync = (SchedStep("named_barrier", "exit"), SchedStep("cluster_sync", "done")) if cg == 2 else (SchedStep("named_barrier", "exit"),)

    roles = pack_roles([
        ("softmax0", "epilogue", 4, 192),
        ("softmax1", "epilogue", 4, 192),
        ("correction", "elementwise", 4, 72),
        ("mma", "mma", 1, 56),
        ("tma", "load", 1, 56),
        ("pad", "padding", 2, 56),
    ])

    packer = TmemPacker(limit=tmem_cap)
    packer.alloc("tS0", cols=bc, dtype="f32", layout="acc", stages=1, alias_group="sp0")
    packer.alias("tP0", "tS0", cols=bc // 2, dtype="bf16", layout="operand_a", col_offset=bc // 2, stages=1, alias_group="sp0")
    packer.alloc("tS1", cols=bc, dtype="f32", layout="acc", stages=1, align=128, alias_group="sp1")
    packer.alias("tP1", "tS1", cols=bc // 2, dtype="bf16", layout="operand_a", col_offset=bc // 2, stages=1, alias_group="sp1")
    packer.alloc("tO0", cols=bd, dtype="f32", layout="acc", stages=1, align=128)
    packer.alloc("tO1", cols=bd, dtype="f32", layout="acc", stages=1, align=128)
    tmem_res = packer.build()
    tmem_cols = _rounded_tmem_cols(packer, tmem_cap)

    channels = (
        Tcgen05Channel("q0", "tma_to_mma", "tma", ("mma",), 1, scope, q_bytes, cg, resource="sQ0"),
        Tcgen05Channel("q1", "tma_to_mma", "tma", ("mma",), 1, scope, q_bytes, cg, resource="sQ1"),
        Tcgen05Channel("k", "tma_to_mma", "tma", ("mma",), st, scope, kv_bytes, cg, resource="sK"),
        Tcgen05Channel("v", "tma_to_mma", "tma", ("mma",), st, scope, kv_bytes, cg, resource="sV"),
        Tcgen05Channel("s0", "mma_to_threads", "mma", ("softmax0",), 1, scope, 0, cg, resource="tS0"),
        Tcgen05Channel("p0", "threads_to_mma", "softmax0", ("mma",), 1, scope, 0, cg, resource="tP0"),
        Tcgen05Channel("s1", "mma_to_threads", "mma", ("softmax1",), 1, scope, 0, cg, resource="tS1"),
        Tcgen05Channel("p1", "threads_to_mma", "softmax1", ("mma",), 1, scope, 0, cg, resource="tP1"),
        Tcgen05Channel("o0", "mma_to_threads", "mma", ("correction",), 1, scope, 0, cg, resource="tO0"),
        Tcgen05Channel("o1", "mma_to_threads", "mma", ("correction",), 1, scope, 0, cg, resource="tO1"),
    )

    tma_sched = RoleSchedule(
        role="tma",
        prologue=pro_sync,
        per_tile=(
            SchedStep("acquire", "q0"), SchedStep("issue_tma", "q0", bytes=q_bytes, operand="q0"), SchedStep("commit", "q0"),
            SchedStep("acquire", "q1"), SchedStep("issue_tma", "q1", bytes=q_bytes, operand="q1"), SchedStep("commit", "q1"),
        ),
        per_k=(
            SchedStep("acquire", "k"), SchedStep("issue_tma", "k", bytes=kv_bytes, operand="k"), SchedStep("commit", "k"),
            SchedStep("acquire", "v"), SchedStep("issue_tma", "v", bytes=kv_bytes, operand="v"), SchedStep("commit", "v"),
        ),
        tail=(SchedStep("tail_drain", "q0"), SchedStep("tail_drain", "q1"), SchedStep("tail_drain", "k"), SchedStep("tail_drain", "v")) + tail_sync,
    )
    mma_sched = RoleSchedule(
        role="mma",
        prologue=pro_sync + (SchedStep("tmem_alloc", "tS0"),),
        per_tile=(SchedStep("wait", "q0"), SchedStep("wait", "q1")),
        per_k=(
            SchedStep("wait", "k"),
            SchedStep("acquire", "s0"), SchedStep("issue_mma", sources=("q0", "k"), dest="s0"), SchedStep("commit", "s0"),
            SchedStep("acquire", "s1"), SchedStep("issue_mma", sources=("q1", "k"), dest="s1"), SchedStep("commit", "s1"),
            SchedStep("release", "k"),
            SchedStep("wait", "v"),
            SchedStep("wait", "p0"), SchedStep("acquire", "o0"), SchedStep("issue_mma", sources=("p0", "v"), dest="o0"),
            SchedStep("commit", "o0"), SchedStep("release", "p0"),
            SchedStep("wait", "p1"), SchedStep("acquire", "o1"), SchedStep("issue_mma", sources=("p1", "v"), dest="o1"),
            SchedStep("commit", "o1"), SchedStep("release", "p1"),
            SchedStep("release", "v"),
        ),
        per_tile_epilogue=(SchedStep("release", "q0"), SchedStep("release", "q1")),
        tail=(
            SchedStep("tail_drain", "s0"), SchedStep("tail_drain", "s1"),
            SchedStep("tail_drain", "o0"), SchedStep("tail_drain", "o1"),
            SchedStep("named_barrier", "exit"),
            SchedStep("tmem_dealloc", "tS0"),
        ) + ((SchedStep("cluster_sync", "done"),) if cg == 2 else ()),
    )
    sm0_sched = RoleSchedule(
        role="softmax0",
        prologue=pro_sync,
        per_k=(
            SchedStep("wait", "s0"), SchedStep("tmem_load", "s0", multiplicity=s_reps), SchedStep("wait_tmem_ld", "s0"),
            SchedStep("release", "s0"), SchedStep("acquire", "p0"), SchedStep("tmem_store", "p0", multiplicity=s_reps),
            SchedStep("wait_tmem_st", "p0"), SchedStep("commit", "p0"),
        ),
        tail=(SchedStep("tail_drain", "p0"),) + tail_sync,
    )
    sm1_sched = RoleSchedule(
        role="softmax1",
        prologue=pro_sync,
        per_k=(
            SchedStep("wait", "s1"), SchedStep("tmem_load", "s1", multiplicity=s_reps), SchedStep("wait_tmem_ld", "s1"),
            SchedStep("release", "s1"), SchedStep("acquire", "p1"), SchedStep("tmem_store", "p1", multiplicity=s_reps),
            SchedStep("wait_tmem_st", "p1"), SchedStep("commit", "p1"),
        ),
        tail=(SchedStep("tail_drain", "p1"),) + tail_sync,
    )
    corr_sched = RoleSchedule(
        role="correction",
        prologue=pro_sync,
        per_k=(
            SchedStep("wait", "o0"), SchedStep("tmem_load", "o0", multiplicity=o_reps), SchedStep("wait_tmem_ld", "o0"),
            SchedStep("tmem_store", "o0", multiplicity=o_reps), SchedStep("wait_tmem_st", "o0"), SchedStep("release", "o0"),
            SchedStep("wait", "o1"), SchedStep("tmem_load", "o1", multiplicity=o_reps), SchedStep("wait_tmem_ld", "o1"),
            SchedStep("tmem_store", "o1", multiplicity=o_reps), SchedStep("wait_tmem_st", "o1"), SchedStep("release", "o1"),
        ),
        tail=tail_sync,
    )
    pad_sched = RoleSchedule(role="pad", prologue=pro_sync, tail=tail_sync)

    return Tcgen05Spec(
        name=name,
        roles=roles,
        tmem_residents=tmem_res,
        channels=channels,
        named_barriers=(NamedBarrierSpec(9, 512, "TMEM allocation retrieve"),),
        schedules=(tma_sched, mma_sched, sm0_sched, sm1_sched, corr_sched, pad_sched),
        operand_provenance=(("q0", "static"), ("q1", "static"), ("k", "static"), ("v", "static")),
        smem_bytes=smem_bytes,
        smem_cap=eff_smem_cap,
        smem_capacity=eff_smem_cap,
        tmem_cols=tmem_cols,
        target=target,
        cta_group=cg,
        cluster_shape=(2, 1, 1) if cg == 2 else (1, 1, 1),
        allocator_role="mma",
        family="attention",
        meta=(("q_stage", 2), ("bc", bc), ("bd", bd), ("kv_stages", st), ("cta_group", cg)),
    )


def attention_fwd_schedule_space(
    *,
    target: str = "sm_100f",
    head_dim: int = 128,
    block_kv: Sequence[int] = (64, 128),
    cta_groups: Sequence[int] = (1, 2),
    kv_stages: Sequence[int] | None = None,
    ping_pong: Sequence[bool] = (False, True),
    name: str = "synth_attn_fwd",
) -> ScheduleSpace:
    """Build a declarative forward ``tcgen05`` attention schedule space (6-warp single-Q & 16-warp ping-pong)."""
    eff_kv = (
        ((2, 3, 4, 5, 6, 7, 8) if _is_rubin_target(target) else (2, 3, 4, 5, 6))
        if kv_stages is None
        else _as_int_seq(kv_stages)
    )
    bks = _as_int_seq(block_kv)
    cgs = _as_int_seq(cta_groups)
    pps = _as_bool_seq(ping_pong)

    cands: list[tuple[dict[str, Any], Callable[[], Tcgen05Spec]]] = []
    for bc in bks:
        for cg in cgs:
            for st in eff_kv:
                for pp in pps:
                    params = {
                        "head_dim": int(head_dim),
                        "block_kv": bc,
                        "cta_group": cg,
                        "kv_stages": st,
                        "ping_pong": pp,
                    }
                    spec_nm = f"{name}_d{head_dim}_bc{bc}_cg{cg}_kv{st}_pp{int(pp)}"

                    def _mk(
                        _nm: str = spec_nm,
                        _bc: int = bc,
                        _cg: int = cg,
                        _st: int = st,
                        _pp: bool = pp,
                    ) -> Tcgen05Spec:
                        return _build_synth_attn_fwd_spec(
                            name=_nm,
                            target=target,
                            head_dim=int(head_dim),
                            block_kv=_bc,
                            cta_group=_cg,
                            kv_stages=_st,
                            ping_pong=_pp,
                        )

                    cands.append((params, _mk))
    return ScheduleSpace(name=name, family="attention_fwd", target=target, candidates=tuple(cands))


def attention_bwd_schedule_space(
    *,
    target: str = "sm_100f",
    head_dim: int = 128,
    cta_groups: Sequence[int] = (1, 2),
    q_stages: Sequence[int] = (1, 2, 3),
    nondet_dq: Sequence[bool] = (False,),
    reg_splits: Sequence[tuple[int, int, int, int]] | None = None,
    name: str = "synth_attn_bwd",
) -> ScheduleSpace:
    """Build a declarative 16-warp 5-MMA backward attention schedule space with legal 4-WG register splits."""
    cgs = _as_int_seq(cta_groups)
    qss = _as_int_seq(q_stages)
    nds = _as_bool_seq(nondet_dq)
    eff_smem_cap, _, _ = _effective_target_caps(target)

    if reg_splits is None:
        splits = enumerate_reg_splits(
            ((64, 160), (128, 224), (128, 224), (32, 128)),
            total_warps=16,
            exact_fill=True,
            max_splits=4,
        )
    else:
        splits = tuple(tuple(int(r) for r in sp) for sp in reg_splits)

    cands: list[tuple[dict[str, Any], Callable[[], Tcgen05Spec]]] = []
    for cg in cgs:
        for qs in qss:
            for nd in nds:
                for sp in splits:
                    params = {
                        "head_dim": int(head_dim),
                        "cta_group": cg,
                        "q_stages": qs,
                        "nondet_dq": nd,
                        "reg_split": sp,
                    }
                    r_tag = "x".join(str(r) for r in sp)
                    spec_nm = f"{name}_d{head_dim}_cg{cg}_qs{qs}_nd{int(nd)}_r{r_tag}"

                    def _mk(
                        _nm: str = spec_nm,
                        _cg: int = cg,
                        _qs: int = qs,
                        _nd: bool = nd,
                        _sp: tuple[int, ...] = sp,
                    ) -> Tcgen05Spec:
                        base = build_tcgen05_attn_bwd_spec(
                            head_dim=int(head_dim),
                            cta_group=_cg,
                            q_stages=_qs,
                            nondet_dq=_nd,
                            target=target,
                            name=_nm,
                            smem_cap=(eff_smem_cap if eff_smem_cap > 0 else None),
                        )
                        if len(_sp) != 4:
                            raise EmitError(
                                "E-REGS",
                                f"{_nm}: attention backward requires 4-warpgroup register split, got {len(_sp)}",
                                None,
                                "pass (r_dq, r_c0, r_c1, r_wg3)",
                            )
                        new_roles = tuple(
                            dataclasses.replace(r, regs=int(_sp[r.warp_offset // 4]))
                            for r in base.roles
                        )
                        return dataclasses.replace(base, roles=new_roles)

                    cands.append((params, _mk))
    return ScheduleSpace(name=name, family="attention_bwd", target=target, candidates=tuple(cands))


def blockwise_fp8_schedule_space(
    *,
    target: str = "sm_100f",
    ab_stages: Sequence[int] = (2, 3, 4, 5, 6, 7, 8),
    acc_stages: Sequence[int] = (1, 2),
    grouped: Sequence[bool] = (False, True),
    rubin_aux_tmem_cols: Sequence[int] | None = None,
    name: str = "synth_blockwise_fp8",
) -> ScheduleSpace:
    """Build a declarative 2-CTA DeepSeek FP8 blockwise GEMM schedule space."""
    sts = _as_int_seq(ab_stages)
    asts = _as_int_seq(acc_stages)
    grps = _as_bool_seq(grouped)
    is_rubin = _is_rubin_target(target)
    eff_smem_cap, _, _ = _effective_target_caps(target)

    cands: list[tuple[dict[str, Any], Callable[[], Tcgen05Spec]]] = []
    for g in grps:
        for st in sts:
            for ast in asts:
                if rubin_aux_tmem_cols is not None:
                    aux_opts = _as_int_seq(rubin_aux_tmem_cols)
                elif is_rubin and ast == 4:
                    aux_opts = (0, 64)
                else:
                    aux_opts = (0,)
                for aux in aux_opts:
                    params: dict[str, Any] = {
                        "grouped": g,
                        "ab_stages": st,
                        "acc_stages": ast,
                    }
                    if aux > 0 or rubin_aux_tmem_cols is not None:
                        params["rubin_aux_tmem_cols"] = aux

                    def _mk(_g: bool = g, _st: int = st, _ast: int = ast, _aux: int = aux) -> Tcgen05Spec:
                        spec = build_tcgen05_blockwise_fp8_spec(
                            grouped=_g,
                            stages=_st,
                            acc_stages=_ast,
                            target=target,
                            rubin_aux_tmem_cols=_aux,
                        )
                        if eff_smem_cap > 0 and eff_smem_cap != spec.smem_cap:
                            spec = dataclasses.replace(spec, smem_cap=eff_smem_cap, smem_capacity=eff_smem_cap)
                        return spec

                    cands.append((params, _mk))
    return ScheduleSpace(name=name, family="blockwise_fp8", target=target, candidates=tuple(cands))


def fp8_attn_schedule_space(
    *,
    target: str = "sm_100f",
    head_dim: int | Sequence[int] = (64, 128),
    kv_stages: Sequence[int] = (2, 3, 4, 5, 6, 7, 8),
    causal: bool | Sequence[bool] = (True,),
    name: str = "synth_fp8_attn",
) -> ScheduleSpace:
    """Build a declarative 1-CTA FP8 E4M3 ``tcgen05`` FlashAttention-4 forward schedule space."""
    hds = _as_int_seq(head_dim)
    sts = _as_int_seq(kv_stages)
    cs = _as_bool_seq(causal)
    eff_smem_cap, _, _ = _effective_target_caps(target)

    cands: list[tuple[dict[str, Any], Callable[[], Tcgen05Spec]]] = []
    for hd in hds:
        for st in sts:
            for c in cs:
                params = {
                    "head_dim": hd,
                    "kv_stages": st,
                    "causal": c,
                }
                spec_nm = f"{name}_d{hd}_kv{st}_c{int(c)}"

                def _mk(_hd: int = hd, _st: int = st, _c: bool = c, _nm: str = spec_nm) -> Tcgen05Spec:
                    try:
                        spec = build_tcgen05_attn_fp8_spec(
                            head_dim=_hd,
                            block_kv=128,
                            cta_group=1,
                            kv_stages=_st,
                            target=target,
                            name=_nm,
                        )
                    except EmitError as exc:
                        # Next-gen tcgen05 targets (e.g. Vera Rubin sm_107f) carry larger SMEM caps;
                        # allow building the structural schedule and retargeting if builder checks sm_100*/sm_103*.
                        if exc.code == "E-TARGET" and eff_smem_cap > 0 and str(target).startswith(("sm_107", "sm_110")):
                            spec = build_tcgen05_attn_fp8_spec(
                                head_dim=_hd,
                                block_kv=128,
                                cta_group=1,
                                kv_stages=_st,
                                target="sm_100f",
                                name=_nm,
                            )
                            spec = dataclasses.replace(
                                spec,
                                target=target,
                                smem_cap=eff_smem_cap,
                                smem_capacity=eff_smem_cap,
                            )
                        else:
                            raise
                    if eff_smem_cap > 0 and eff_smem_cap != spec.smem_cap:
                        spec = dataclasses.replace(spec, smem_cap=eff_smem_cap, smem_capacity=eff_smem_cap)
                    return dataclasses.replace(spec, meta=spec.meta + (("causal", _c),))

                cands.append((params, _mk))
    return ScheduleSpace(name=name, family="fp8_attn", target=target, candidates=tuple(cands))
