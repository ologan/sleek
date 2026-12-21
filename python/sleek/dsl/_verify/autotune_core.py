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
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .._core.base import EmitError
from .._core.paths import sleek_home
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

SM12X_ATTN_CANDIDATES: tuple[tuple[str, dict[str, Any]], ...] = (
    ("default", {}),
    ("pdl", {"attn.pdl": True}),
)

ROW_REDUCE_CANDIDATES: tuple[tuple[str, dict[str, Any]], ...] = (
    ("default", {}),
    ("rpc_1", {"rows_per_cta": 1}),
    ("rpc_2", {"rows_per_cta": 2}),
    ("rpc_4", {"rows_per_cta": 4}),
    ("rpc_8", {"rows_per_cta": 8}),
    ("rpw_2", {"row.rows_per_warp": 2}),
    ("rpw_4", {"row.rows_per_warp": 4}),
    ("kept_on", {"row.kept": True}),
    ("kept_off", {"row.kept": False}),
    ("stream_on", {"row.stream": True}),
    ("stream_off", {"row.stream": False}),
)

MAP_CANDIDATES: tuple[tuple[str, dict[str, Any]], ...] = (
    ("default", {}),
    ("ept_2", {"elems_per_thread": 2}),
    ("ept_4", {"elems_per_thread": 4}),
    ("ept_8", {"elems_per_thread": 8}),
    ("thr_128", {"threads": 128}),
    ("thr_256", {"threads": 256}),
    ("thr_512", {"threads": 512}),
)

COLRED_CANDIDATES: tuple[tuple[str, dict[str, Any]], ...] = (
    ("default", {}),
    ("rpc_2", {"rows_per_cta": 2}),
    ("rpc_4", {"rows_per_cta": 4}),
    ("rpc_8", {"rows_per_cta": 8}),
    ("ct_32", {"colred.col_tile": 32}),
    ("ct_64", {"colred.col_tile": 64}),
    ("ct_128", {"colred.col_tile": 128}),
)

CUB_THREAD_FIELDS: dict[str, tuple[str, tuple[int, ...]]] = {
    "histogram": ("hist.threads", (256, 512, 1024)),
    "reduce": ("reduce.threads", (256, 512)),
    "radix_sort": ("radix.threads", (256, 512)),
}


def default_tune_cache_dir() -> Path:
    """Default local directory for persisted autotune winning pins (``$SLEEK_HOME/cache/tune/``)."""
    return Path(sleek_home()) / "cache" / "tune"


def _shape_log_distance(req: dict[str, int], cand: dict[str, int]) -> float | None:
    """Log-space L1 distance between two shape dicts sharing identical dim keys (``None`` if incompatible)."""
    if not req or not cand or set(req) != set(cand):
        return None
    dist = 0.0
    for k, rv in req.items():
        cv = cand[k]
        if int(rv) <= 0 or int(cv) <= 0:
            return None
        dist += abs(math.log2(float(rv) / float(cv)))
    return dist


class TuneCache:
    """Persistent local cache mapping ``(program_core, target, backend, dims)`` to winning schedule pins.

    Supports both exact shape lookup and nearest-shape log-space bucket fallback (``nearest=True``).
    Opt-in on execution (``use_tuned=True`` / ``--use-tuned``); never mutates committed locks.
    """

    SCHEMA_VERSION = 2

    def __init__(self, cache_dir: str | Path | None = None):
        self.root = Path(cache_dir) if cache_dir is not None else default_tune_cache_dir()

    @staticmethod
    def make_key(*, core_hash: str, target: str, backend: str, dims: dict[str, int]) -> str:
        payload = json.dumps(
            {
                "v": 1,
                "core": str(core_hash),
                "target": str(target),
                "backend": str(backend),
                "dims": {k: int(v) for k, v in sorted((dims or {}).items())},
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def _entry_path(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def lookup(self, key: str) -> dict[str, Any] | None:
        p = self._entry_path(key)
        if not p.is_file():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("best_pins"), dict):
                return data
        except Exception:
            return None
        return None

    def find_best(
        self,
        *,
        core_hash: str,
        target: str,
        dims: dict[str, int] | None = None,
        backend: str | None = None,
        nearest: bool = False,
    ) -> dict[str, Any] | None:
        """Look up saved winning pins matching ``(core_hash, target)``.

        Prefers an exact ``(backend, dims)`` match. When ``nearest=True`` and ``dims`` is provided
        without an exact hit, falls back to the closest shape bucket (minimum log2 L1 distance over
        identical dim keys, tie-breaking by most recent mtime) and annotates ``_match_kind`` and
        ``_shape_distance`` on the returned copy.
        """
        if not self.root.is_dir():
            return None
        norm_dims = {k: int(v) for k, v in dims.items()} if dims is not None else None
        if norm_dims is not None and backend is not None:
            exact = self.lookup(self.make_key(core_hash=core_hash, target=target, backend=backend, dims=norm_dims))
            if exact is not None:
                out = dict(exact)
                out["_match_kind"] = "exact"
                out["_shape_distance"] = 0.0
                return out

        best_exact: dict[str, Any] | None = None
        best_exact_mtime = -1.0
        best_near: dict[str, Any] | None = None
        best_near_key: tuple[float, float] | None = None

        for p in self.root.glob("*.json"):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(data, dict) or not isinstance(data.get("best_pins"), dict):
                continue
            if str(data.get("core_hash", data.get("core", ""))) != str(core_hash):
                continue
            if str(data.get("target", "")) != str(target):
                continue
            if backend is not None and str(data.get("backend", "")) != str(backend):
                continue
            mt = p.stat().st_mtime
            raw_dims = data.get("dims")
            cand_dims = (
                {k: int(v) for k, v in raw_dims.items()}
                if isinstance(raw_dims, dict)
                else None
            )
            if norm_dims is None or cand_dims == norm_dims:
                if mt > best_exact_mtime:
                    best_exact_mtime = mt
                    best_exact = data
            elif nearest and cand_dims is not None:
                dist = _shape_log_distance(norm_dims, cand_dims)
                if dist is not None:
                    nk = (dist, -mt)
                    if best_near_key is None or nk < best_near_key:
                        best_near_key = nk
                        best_near = data

        if best_exact is not None:
            out = dict(best_exact)
            out["_match_kind"] = "exact"
            out["_shape_distance"] = 0.0
            return out
        if best_near is not None and best_near_key is not None:
            out = dict(best_near)
            out["_match_kind"] = "nearest"
            out["_shape_distance"] = round(float(best_near_key[0]), 6)
            return out
        return None

    def store(self, key: str, record: dict[str, Any]) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = dict(record)
        payload.setdefault("v", self.SCHEMA_VERSION)
        dst = self._entry_path(key)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.root, prefix=f".{key}.", suffix=".tmp", delete=False
            ) as f:
                tmp_path = Path(f.name)
                f.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            os.replace(tmp_path, dst)
            tmp_path = None
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
        return dst

    def list_entries(self, *, target: str | None = None, program: str | None = None) -> list[dict[str, Any]]:
        """List persisted cache entries (newest first), optionally filtered by ``target`` or ``program``."""
        if not self.root.is_dir():
            return []
        rows: list[tuple[float, dict[str, Any]]] = []
        for p in self.root.glob("*.json"):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(data, dict) or not isinstance(data.get("best_pins"), dict):
                continue
            if target is not None and str(data.get("target", "")) != str(target):
                continue
            if program is not None and str(data.get("program", "")) != str(program):
                continue
            rec = dict(data)
            rec["_key"] = p.stem
            rec["_path"] = str(p)
            rows.append((p.stat().st_mtime, rec))
        rows.sort(key=lambda item: item[0], reverse=True)
        return [r for _, r in rows]

    def summary(self) -> dict[str, Any]:
        """Compact summary of cached entries grouped by target and program."""
        entries = self.list_entries()
        by_target: dict[str, int] = {}
        programs: set[str] = set()
        for e in entries:
            t = str(e.get("target", "unknown"))
            by_target[t] = by_target.get(t, 0) + 1
            if e.get("program"):
                programs.add(str(e["program"]))
        return {
            "cache_dir": str(self.root),
            "entries": len(entries),
            "programs": sorted(programs),
            "by_target": by_target,
        }

    def clear(self) -> int:
        if not self.root.is_dir():
            return 0
        removed = 0
        for p in self.root.glob("*.json"):
            p.unlink(missing_ok=True)
            removed += 1
        return removed


def rank_candidates_statically(
    prog: Any,
    candidates: list[tuple[str, dict[str, Any]]],
    *,
    target: str | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Order candidate schedules on CPU ($0.00) using static ``Plan`` metrics before compiling.

    Always keeps the baseline (empty-pin ``default``) candidate at index 0 so correctness & speedup
    anchoring is deterministic. Non-default candidates are scored by SMEM headroom, pipeline depth,
    2-CTA clustering, tile area, and Blackwell PDL overlap.
    """
    if len(candidates) <= 2:
        return list(candidates)
    eff_target = str(target or getattr(prog, "target", "sm_100f"))

    anchor: list[tuple[str, dict[str, Any]]] = []
    scored: list[tuple[float, int, tuple[str, dict[str, Any]]]] = []
    for idx, (label, pins) in enumerate(candidates):
        if not pins and not anchor:
            anchor.append((label, pins))
            continue
        score = 0.0
        try:
            pl = make_plan(clone_program_with_pins(prog, eff_target, pins))
            smem = int(pl.get("smem_bytes") or 0)
            cap = int(pl.get("smem_capacity") or 0)
            if cap > 0 and smem > 0:
                frac = float(smem) / float(cap)
                if frac > 1.0:
                    score -= 100.0
                elif frac <= 0.85:
                    score += 1.5
                elif frac <= 0.95:
                    score += 0.5
                else:
                    score -= 1.0
            for k in ("tcgen05.kv_stages", "tcgen05.ab_stages", "ab_stages", "grouped_gemm.stages"):
                v = pl.get(k)
                if isinstance(v, int) and v > 0:
                    score += min(v, 6) * 0.4
            for k in ("tcgen05.cta_group", "tcgen05.attn_cta_group", "tcgen05.bwd_cta_group", "grouped_gemm.cta_group"):
                if pl.get(k) == 2:
                    score += 1.2
            cs = pl.get("tcgen05.cluster_shape_mn")
            if isinstance(cs, (tuple, list)) and len(cs) == 2 and int(cs[0]) * int(cs[1]) >= 4:
                score += 0.8
            for k in ("attn.pdl", "grouped_gemm.pdl", "pdl", "model.pdl"):
                if pl.get(k) is True:
                    score += 0.6
            for k in ("tcgen05.attn_l2_group", "tcgen05.l2_group_size", "grouped_gemm.swizzle"):
                v = pl.get(k)
                if isinstance(v, int) and v > 1:
                    score += 0.3
            rpc = pl.get("rows_per_cta")
            if isinstance(rpc, int) and rpc in (2, 4, 8):
                score += 0.5
            ept = pl.get("elems_per_thread")
            if isinstance(ept, int) and ept >= 4:
                score += 0.5
        except (EmitError, ValueError):
            score -= 50.0
        scored.append((-score, idx, (label, pins)))

    scored.sort(key=lambda item: (item[0], item[1]))
    return anchor + [item[2] for item in scored]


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
    if fam == "attention":
        _try_curated(SM12X_ATTN_CANDIDATES)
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
    if fam == "row":
        _try_curated(ROW_REDUCE_CANDIDATES)
        return out
    if fam == "map":
        _try_curated(MAP_CANDIDATES)
        return out
    if fam == "colred":
        _try_curated(COLRED_CANDIDATES)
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
    "COLRED_CANDIDATES",
    "CUB_THREAD_FIELDS",
    "GROUPED_GEMM_CANDIDATES",
    "MAP_CANDIDATES",
    "MODEL_OPS_THREADS",
    "ROW_REDUCE_CANDIDATES",
    "SM10X_ATTN_BWD_CANDIDATES",
    "SM10X_ATTN_CANDIDATES",
    "SM10X_GEMM_CANDIDATES",
    "SM12X_ATTN_CANDIDATES",
    "SM12X_GEMM_CANDIDATES",
    "TuneCache",
    "UNSAFE_TUNE_FIELDS",
    "bootstrap_ci95",
    "canonical_schedule_candidates",
    "clone_program_with_pins",
    "default_tune_cache_dir",
    "format_pin_recommendation",
    "rank_candidates_statically",
]
