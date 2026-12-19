# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared Layer-2 autotuning primitives used by both ``sleek.remote.tune`` and ``sleek.autotune``.

Provides one single source of truth for:
  - Non-parametric bootstrap 95% confidence intervals (``bootstrap_ci95``),
  - Curated ``code``-class Blackwell schedule candidate spaces across Attention (fwd & bwd),
    SM10x/SM12x GEMM, Grouped GEMM (MoE), ``model_ops``, CUB ops, and general ``Plan.feasible_for``,
  - Explicit, lock-safe pin & lock-refresh recommendation export (``format_pin_recommendation``).

Zero Layer-4 imports (satisfies ``tests/test_package_layers.py`` and ``tests/dsl/test_layers.py``).
"""
from __future__ import annotations

import copy
import dataclasses
from typing import Any

import numpy as np

from .._core.base import EmitError
from .._core.plan.core import make_plan
from .._core.plan.schema import field_affects

# Fields that must NEVER be swept by an autotuner (memory-safety controls or low-level ABI/layout internals)
UNSAFE_TUNE_FIELDS: frozenset[str] = frozenset({
    "recipe.release_fence",
    "tcgen05.use_tma_store",
    "tcgen05.sfa_tmem_cols",
    "tcgen05.sfb_tmem_cols",
    "tcgen05.tmem_cols",
    "tcgen05.smem_cap",
    "tile_mnk",
})

# Curated high-impact code-only schedule candidates per Blackwell family
SM10X_ATTN_CANDIDATES: tuple[tuple[str, dict[str, Any]], ...] = (
    ("default", {}),
    ("cta2_kv4", {"tcgen05.attn_cta_group": 2, "tcgen05.kv_stages": 4}),
    ("late_clc", {"tcgen05.attn_clc_late_claim": True}),
    ("p_rel64", {"tcgen05.attn_p_release_cols": 64}),
    ("l2_g2", {"tcgen05.attn_l2_group": 2}),
    ("split_qk", {"tcgen05.attn_split_qk": True}),
    ("cta2_kv3_l2g2", {"tcgen05.attn_cta_group": 2, "tcgen05.kv_stages": 3, "tcgen05.attn_l2_group": 2}),
)

SM10X_ATTN_BWD_CANDIDATES: tuple[tuple[str, dict[str, Any]], ...] = (
    ("default", {}),
    ("cta1_qs2", {"tcgen05.bwd_cta_group": 1, "tcgen05.q_stages": 2}),
    ("cta2_qs1", {"tcgen05.bwd_cta_group": 2, "tcgen05.q_stages": 1}),
    ("no_spt", {"attn.bwd_spt": False}),
    ("pack2", {"attn.bwd_pack_factor": 2}),
    ("pack1", {"attn.bwd_pack_factor": 1}),
)

SM10X_GEMM_CANDIDATES: tuple[tuple[str, dict[str, Any]], ...] = (
    ("default", {}),
    ("mcast_2x2", {"tcgen05.cluster_shape_mn": (2, 2)}),
    ("mcast_2x4", {"tcgen05.cluster_shape_mn": (2, 4)}),
    ("cta1_128x128", {"tcgen05.cta_group": 1, "tcgen05.mma_tiler_mn": (128, 128)}),
    ("cta1_128x256", {"tcgen05.cta_group": 1, "tcgen05.mma_tiler_mn": (128, 256)}),
    ("cta2_256x128", {"tcgen05.cta_group": 2, "tcgen05.mma_tiler_mn": (256, 128)}),
    ("l2_g8", {"tcgen05.l2_group_size": 8}),
    ("tile_k128", {"tcgen05.tile_k": 128}),
    ("ab_s4", {"tcgen05.ab_stages": 4}),
    ("epi_s2", {"tcgen05.epi_stages": 2}),
)

SM12X_GEMM_CANDIDATES: tuple[tuple[str, dict[str, Any]], ...] = (
    ("default", {}),
    ("pingpong", {"shape": "pingpong"}),
    ("gemm_first", {"recipe.mainloop": "gemm_first"}),
    ("atom_2x4", {"atom_layout": (2, 4, 1)}),
    ("tile_128x64", {"tile_mnk": (128, 64, 64)}),
    ("epi_s2", {"sink.c.epi_stage": 2}),
)

GROUPED_GEMM_CANDIDATES: tuple[tuple[str, dict[str, Any]], ...] = (
    ("default", {}),
    ("cta2_256x256", {"grouped_gemm.cta_group": 2}),
    ("acc2", {"grouped_gemm.acc_stages": 2}),
    ("swz8", {"grouped_gemm.swizzle": 8}),
    ("swz2", {"grouped_gemm.swizzle": 2}),
    ("pdl", {"grouped_gemm.pdl": True}),
    ("st3", {"grouped_gemm.stages": 3}),
)

MODEL_OPS_THREADS: tuple[int, ...] = (128, 256, 512)

CUB_THREAD_FIELDS: dict[str, tuple[str, tuple[int, ...]]] = {
    "histogram": ("hist.threads", (256, 512, 1024)),
    "reduce": ("reduce.threads", (256, 512)),
    "radix_sort": ("radix.threads", (256, 512)),
}


def bootstrap_ci95(samples: list[float], *, n_boot: int = 400, seed: int = 17401) -> tuple[float, float]:
    """Non-parametric bootstrap 95% confidence interval for the median."""
    if not samples:
        return (0.0, 0.0)
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 1:
        v = round(float(arr[0]), 3)
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    meds = np.median(arr[idx], axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return (round(float(lo), 3), round(float(hi), 3))


def clone_program_with_pins(prog: Any, target: str, pins: dict[str, Any]) -> Any:
    """Shallow-clone a Sleek ``Program`` for ``target`` and apply ``pins`` without mutating the original."""
    p = copy.copy(prog)
    p.target = str(target)
    if hasattr(p, "graph"):
        g = p.graph
        p.graph = dataclasses.replace(
            g,
            target=str(target),
            pins=dict(g.pins),
            pin_why=dict(g.pin_why),
            pin_targets=dict(g.pin_targets),
        )
    if pins:
        p.pin(pins, "sleek.autotune candidate")
    return p


def canonical_schedule_candidates(
    prog: Any,
    target: str | None = None,
    *,
    max_candidates: int = 6,
) -> list[tuple[str, dict[str, Any]]]:
    """Generate legal, ``plan.hash()``-deduplicated ``code``-class schedule candidates on CPU."""
    eff_target = str(target or getattr(prog, "target", "sm_100f"))
    p0 = clone_program_with_pins(prog, eff_target, {})
    base_plan = make_plan(p0)
    seen_hashes: set[str] = {base_plan.hash()}
    out: list[tuple[str, dict[str, Any]]] = [("default", {})]

    if max_candidates <= 1:
        return out

    def _try_curated(cands: tuple[tuple[str, dict[str, Any]], ...]) -> None:
        for label, pins in cands[1:]:
            if len(out) >= max_candidates:
                break
            try:
                pl = make_plan(clone_program_with_pins(prog, eff_target, pins))
            except (EmitError, ValueError):
                continue
            ph = pl.hash()
            if ph not in seen_hashes:
                seen_hashes.add(ph)
                out.append((label, dict(pins)))

    fam = base_plan.get("family")
    mma_op = str(base_plan.get("mma_op") or "")
    is_tcgen05 = mma_op.startswith("tcgen05")

    if fam == "attention" and is_tcgen05:
        if base_plan.get("attn.op") == "bwd_tc_gqa":
            _try_curated(SM10X_ATTN_BWD_CANDIDATES)
        else:
            _try_curated(SM10X_ATTN_CANDIDATES)
        return out
    if fam == "grouped_gemm":
        _try_curated(GROUPED_GEMM_CANDIDATES)
        return out
    if fam is None and is_tcgen05:
        _try_curated(SM10X_GEMM_CANDIDATES)
        return out
    if fam is None and mma_op:
        _try_curated(SM12X_GEMM_CANDIDATES)
        return out
    if fam == "model_ops":
        cur_thr = base_plan.get("threads")
        for thr in MODEL_OPS_THREADS:
            if len(out) >= max_candidates:
                break
            if thr == cur_thr:
                continue
            try:
                pl = make_plan(clone_program_with_pins(prog, eff_target, {"threads": thr}))
            except (EmitError, ValueError):
                continue
            ph = pl.hash()
            if ph not in seen_hashes:
                seen_hashes.add(ph)
                out.append((f"thr_{thr}", {"threads": thr}))
        return out
    if fam in CUB_THREAD_FIELDS:
        fname, thrs = CUB_THREAD_FIELDS[str(fam)]
        for thr in thrs:
            if len(out) >= max_candidates:
                break
            try:
                pl = make_plan(clone_program_with_pins(prog, eff_target, {fname: thr}))
            except (EmitError, ValueError):
                continue
            ph = pl.hash()
            if ph not in seen_hashes:
                seen_hashes.add(ph)
                out.append((f"thr_{thr}", {fname: thr}))
        return out

    # General PlanSchema-driven enumeration for any other family (strictly code-class, safe fields!)
    feas_fn = getattr(base_plan, "feasible_for", None)
    if callable(feas_fn):
        for fname, field_obj in base_plan.fields:
            if len(out) >= max_candidates:
                break
            if fname in UNSAFE_TUNE_FIELDS:
                continue
            try:
                if field_affects(fname) != "code":
                    continue
            except KeyError:
                continue
            vals = feas_fn(fname) or ()
            if len(vals) < 2:
                continue
            cur = field_obj.value
            for v in vals:
                if len(out) >= max_candidates:
                    break
                if v == cur:
                    continue
                pins = {fname: v}
                try:
                    pl = make_plan(clone_program_with_pins(prog, eff_target, pins))
                except (EmitError, ValueError):
                    continue
                ph = pl.hash()
                if ph not in seen_hashes:
                    seen_hashes.add(ph)
                    short = fname.split(".")[-1]
                    out.append((f"{short}_{v}", pins))
    return out


def format_pin_recommendation(
    *,
    program: str,
    target: str,
    card: str,
    best_pins: dict[str, Any] | None,
    median_us: float | None,
    ci95_low_us: float | None = None,
    ci95_high_us: float | None = None,
    driver: str = "unknown",
    catalog: str | None = None,
    report_dict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit an explicit pin snippet + lock-refresh command (never silently overrides committed locks)."""
    if median_us is None:
        return {"status": "no_valid_candidate", "report": report_dict or {}}
    cat_arg = f" --catalog {catalog}" if catalog else ""
    ci_str = (
        f" [{ci95_low_us:.2f}, {ci95_high_us:.2f}] us"
        if (ci95_low_us is not None and ci95_high_us is not None)
        else ""
    )
    drv_str = f", driver {driver}" if driver and driver != "unknown" else ""
    pin_code = (
        f'p.pin({dict(best_pins)!r}, "autotuned on {card} ({target}{drv_str}): '
        f'{median_us:.2f} us{ci_str}")'
        if best_pins
        else "# default plan is already optimal; no pin required"
    )
    return {
        "status": "ok",
        "pin_code": pin_code,
        "refresh_command": f"python -m sleek.dsl refresh {program}{cat_arg}",
        "report": report_dict or {},
    }


__all__ = [
    "CUB_THREAD_FIELDS",
    "GROUPED_GEMM_CANDIDATES",
    "MODEL_OPS_THREADS",
    "SM10X_ATTN_BWD_CANDIDATES",
    "SM10X_ATTN_CANDIDATES",
    "SM10X_GEMM_CANDIDATES",
    "SM12X_GEMM_CANDIDATES",
    "UNSAFE_TUNE_FIELDS",
    "bootstrap_ci95",
    "canonical_schedule_candidates",
    "clone_program_with_pins",
    "format_pin_recommendation",
]
