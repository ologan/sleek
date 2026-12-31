#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Permanent parallel CPU AOT cache warmup for Sleek Layer-2 CuTe DSL suites.

Collects and deduplicates ``list_*_aot_specs`` entries across Blackwell+ targets and
subsystems into ONE flat ``sleek._aot.precompile_cute_factories(...)`` batch so every
granted CPU core compiles concurrently with zero per-target / per-subsystem serial
barriers and zero cross-worker lockfile storms.

Fast-path behavior:
  - Already-warm cache entries are verified via manifest + AST-transitive ``deps_sha256``
    in < 1 ms/spec, so running on a warm cache finishes in < 1 s with 0 compiles.
  - After editing ``_aot.py`` or a shared kernel helper, only the invalidated delta is
    rebuilt at full CPU parallelism (~15-45 s instead of 20+ min under serial pytest).
  - Safe to run alongside active test jobs (atomic per-kernel flock + directory rename).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
_SLEEK_PY = REPO_ROOT / "python"
if _SLEEK_PY.is_dir() and str(_SLEEK_PY) not in sys.path:
    sys.path.insert(0, str(_SLEEK_PY))

FAST_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100f")
FULL_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100f", "sm_100a", "sm_103f")

ALL_SUITES: tuple[str, ...] = (
    "attention",
    "embedding",
    "autograd",
    "ssm",
    "quant",
    "serving",
    "adapters",
    "mla",
    "paged_kv",
    "paged_kv_extended",
    "paged_kv_offload",
    "splitk",
    "blockwise_fp8",
    "tma_reduce",
    "fp8_attention",
    "tcgen05_fp8",
)

# Maps test filename substrings -> AOT suites exercised by those tests (used by tests/conftest.py).
TEST_FILE_SUITE_MAP: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("test_quant", ("quant",)),
    ("test_w4a16", ("quant",)),
    ("test_blockscaled", ("quant", "splitk")),
    ("test_nvfp4_per_row_quant", ("quant", "splitk")),
    ("test_quant_sparse_col_residual", ("quant",)),
    ("test_ssm", ("ssm",)),
    ("test_splitk", ("splitk",)),
    ("test_blockwise_fp8", ("blockwise_fp8", "tcgen05_fp8")),
    ("test_mla", ("mla",)),
    ("test_paged_kv_quant", ("paged_kv", "paged_kv_extended")),
    ("test_paged_kv_offload", ("paged_kv", "paged_kv_offload")),
    ("test_paged_kv", ("paged_kv",)),
    ("test_tma_reduce", ("tma_reduce",)),
    ("test_fp8_attn", ("fp8_attention",)),
    ("test_embedding", ("embedding", "attention")),
    ("test_reranker", ("embedding", "attention")),
    ("test_encoder", ("embedding", "attention")),
    ("test_models", ("attention", "embedding", "serving", "adapters")),
    ("test_serving", ("serving",)),
)


def _is_sm10x_target(target: str) -> bool:
    t = target.strip().lower()
    return t.startswith(("sm_100", "sm_103", "sm_107", "sm_110"))


def _spec_dedup_key(spec: dict[str, Any]) -> str:
    return json.dumps(spec, sort_keys=True, default=str)


def infer_suites_from_paths(paths: Iterable[str | Path]) -> tuple[str, ...]:
    """Infer relevant Layer-2 AOT suites from test paths, node IDs, or directories."""
    matched: list[str] = []
    seen: set[str] = set()
    for raw in paths:
        clean = str(raw).split("::", 1)[0]
        p = Path(clean)
        candidates = [p.name.lower()]
        if p.is_dir():
            candidates = [f.name.lower() for f in p.glob("test_*.py")]
        for name in candidates:
            for needle, suites in TEST_FILE_SUITE_MAP:
                if needle in name:
                    for s in suites:
                        if s not in seen:
                            seen.add(s)
                            matched.append(s)
    return tuple(matched)


def collect_aot_specs(
    *,
    suites: Sequence[str] = ALL_SUITES,
    targets: Sequence[str] = FAST_TARGETS,
    pdl: bool = True,
    ssm_all_targets: Sequence[str] = ("sm_100f", "sm_120a"),
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Collect and deduplicate all Layer-2 CuTe AOT specs for the requested suites and targets."""
    unknown = [s for s in suites if s not in ALL_SUITES]
    if unknown:
        raise ValueError(f"Unknown AOT suite(s): {unknown}; expected subset of {ALL_SUITES}")

    suite_set = set(suites)
    ssm_all_set = set(ssm_all_targets)
    raw: list[dict[str, Any]] = []

    for target in targets:
        if "attention" in suite_set:
            from sleek.models._attn_cute import list_attention_aot_specs

            raw.extend(list_attention_aot_specs(target, pdl=pdl, cache_dir=cache_dir))

        if "embedding" in suite_set:
            from sleek.models._embed_cute import list_embedding_aot_specs

            raw.extend(list_embedding_aot_specs(target, pdl=pdl, cache_dir=cache_dir))

        if "autograd" in suite_set:
            for dt_x in ("bfloat16", "float16"):
                raw.append(
                    {
                        "mod_name": "sleek.autograd._cute_norms",
                        "qualname": "make_norm_fwd",
                        "factory_kwargs": {"norm_kind": "rms", "dt_x": dt_x, "dt_w": dt_x},
                        "target": target,
                        "name": f"warm_norm_rms_fwd_{dt_x}",
                        **({"cache_dir": cache_dir} if cache_dir is not None else {}),
                    }
                )
            raw.append(
                {
                    "mod_name": "sleek.autograd._cute_norms",
                    "qualname": "make_norm_dw_reduce",
                    "factory_kwargs": {"dt_out": "float32", "pdl": pdl},
                    "target": target,
                    "name": f"warm_norm_dw_reduce_f32_pdl{int(pdl)}",
                    **({"cache_dir": cache_dir} if cache_dir is not None else {}),
                }
            )
            raw.append(
                {
                    "mod_name": "sleek.autograd._cute_w1a_kernels",
                    "qualname": "make_qk_norm_rope_fwd",
                    "factory_kwargs": {"dt_io": "bfloat16", "dt_w": "float32", "pdl": pdl},
                    "target": target,
                    "name": f"warm_qk_norm_rope_fwd_bf16_pdl{int(pdl)}",
                    **({"cache_dir": cache_dir} if cache_dir is not None else {}),
                }
            )

        if "ssm" in suite_set:
            from sleek.ssm import list_ssm_aot_specs

            fams = ("all",) if target in ssm_all_set else ("step",)
            raw.extend(list_ssm_aot_specs(target, pdl=pdl, families=fams, cache_dir=cache_dir))

        if "quant" in suite_set:
            from sleek.quant import (
                list_nvfp4_quant_aot_specs,
                list_sparse_col_residual_aot_specs,
            )
            from sleek.quant._blockscaled._fp8_block_cute import list_fp8_block_quant_aot_specs
            from sleek.quant._common import list_w4a16_aot_specs
            from sleek.quant._gemm import list_quant_gemm_aot_specs
            from sleek.quant._gemv import list_multi_linear_aot_specs, list_quant_gemv_aot_specs

            raw.extend(list_multi_linear_aot_specs(target, pdl=pdl, cache_dir=cache_dir))
            raw.extend(list_quant_gemm_aot_specs(target, pdl=pdl, cache_dir=cache_dir))
            raw.extend(list_quant_gemv_aot_specs(target, pdl=pdl, cache_dir=cache_dir))
            raw.extend(list_w4a16_aot_specs(target, cache_dir=cache_dir))
            raw.extend(
                list_nvfp4_quant_aot_specs(target, pdl=pdl, include_per_row=True, cache_dir=cache_dir)
            )
            raw.extend(list_fp8_block_quant_aot_specs(target, cache_dir=cache_dir))
            raw.extend(list_sparse_col_residual_aot_specs(target, pdl=pdl, cache_dir=cache_dir))

        if "serving" in suite_set:
            from sleek.models.serve._speculative import list_serving_aot_specs

            raw.extend(list_serving_aot_specs(target, pdl=pdl, cache_dir=cache_dir))

        if "adapters" in suite_set:
            from sleek.models._adapter_cute import list_adapter_aot_specs

            raw.extend(list_adapter_aot_specs(target, pdl=pdl))

        if "mla" in suite_set:
            from sleek.mla import list_mla_aot_specs

            raw.extend(list_mla_aot_specs(target, pdl=pdl, cache_dir=cache_dir))

        if "paged_kv" in suite_set:
            from sleek.paged_kv._kernels import list_paged_kv_aot_specs

            raw.extend(list_paged_kv_aot_specs(target, pdl=pdl, cache_dir=cache_dir))

        if "paged_kv_extended" in suite_set:
            from sleek.paged_kv._kernels import list_paged_kv_extended_aot_specs

            raw.extend(list_paged_kv_extended_aot_specs(target, pdl=pdl, cache_dir=cache_dir))

        if "paged_kv_offload" in suite_set:
            from sleek.paged_kv._offload import list_paged_kv_offload_aot_specs

            raw.extend(list_paged_kv_offload_aot_specs(target, pdl=pdl, cache_dir=cache_dir))

        if "splitk" in suite_set:
            from sleek.splitk import list_splitk_aot_specs
            from sleek.splitk._reduce_cute import list_splitk_reduce_scaled_aot_specs

            raw.extend(list_splitk_aot_specs(target, pdl=pdl, cache_dir=cache_dir))
            raw.extend(
                list_splitk_reduce_scaled_aot_specs(
                    target, pdl=pdl, include_per_row=True, cache_dir=cache_dir
                )
            )

        if "blockwise_fp8" in suite_set:
            from sleek.blockwise_fp8 import list_blockwise_fp8_aot_specs

            raw.extend(list_blockwise_fp8_aot_specs(target, cache_dir=cache_dir))

        if "tma_reduce" in suite_set:
            from sleek.tma_reduce import list_tma_reduce_aot_specs

            raw.extend(list_tma_reduce_aot_specs(target, cache_dir=cache_dir))

        if "fp8_attention" in suite_set:
            from sleek.dsl._device.fp8_cute import list_fp8_attention_aot_specs

            raw.extend(list_fp8_attention_aot_specs(target, cache_dir=cache_dir))

        if "tcgen05_fp8" in suite_set and _is_sm10x_target(target):
            from sleek.dsl._device.fp8_cute import list_tcgen05_blockwise_fp8_aot_specs

            raw.extend(list_tcgen05_blockwise_fp8_aot_specs(target, cache_dir=cache_dir))

    seen: set[str] = set()
    dedup: list[dict[str, Any]] = []
    for spec in raw:
        key = _spec_dedup_key(spec)
        if key not in seen:
            seen.add(key)
            dedup.append(spec)
    return dedup


def load_specs_from_record(
    record_path: str | Path,
    *,
    targets: Sequence[str] | None = None,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load deduplicated ``cute_factory`` specs from a ``SLEEK_AOT_RECORD`` JSONL log."""
    rp = Path(record_path)
    if not rp.is_file():
        raise FileNotFoundError(f"warm_aot_cache: record file not found: {rp}")
    target_set = set(targets) if targets else None
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for line in rp.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        rec = json.loads(s)
        if rec.get("kind") != "cute_factory":
            continue
        tgt = str(rec.get("target") or "")
        if target_set is not None and tgt not in target_set:
            continue
        spec: dict[str, Any] = {
            "mod_name": str(rec["mod_name"]),
            "qualname": str(rec["qualname"]),
            "factory_kwargs": json.loads(rec.get("factory_kwargs_json") or "{}"),
            "target": tgt,
            "name": str(rec["name"]),
            "max_regs": rec.get("max_regs"),
            "nofma": bool(rec.get("nofma", False)),
            "frontend_next": bool(rec.get("frontend_next", True)),
        }
        arg_specs = json.loads(rec.get("arg_specs_json") or "null")
        if arg_specs is not None:
            spec["arg_specs"] = arg_specs
        if rec.get("min_blocks_per_mp") is not None:
            spec["min_blocks_per_mp"] = int(rec["min_blocks_per_mp"])
        if cache_dir is not None:
            spec["cache_dir"] = cache_dir
        dk = _spec_dedup_key(spec)
        if dk not in seen:
            seen.add(dk)
            out.append(spec)
    return out


def deduplicate_portable_specs(specs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse redundant datacenter targets (``sm_100a``/``sm_103f``/``sm_103a``) when ``sm_100f`` suffices.

    Uses ``sleek_ptx.min_target_for_ptx`` on any cached PTX text while strictly preserving
    explicit consumer (``sm_120a``/``sm_121a``) and ``sm_103f -> sm_103a`` block-scaled targets.
    """
    from sleek_ptx import min_target_for_ptx

    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for sp in specs:
        tgt = str(sp.get("target") or "")
        ptx_text = sp.get("ptx_text")
        eff_sp = dict(sp)
        eff_sp.pop("ptx_text", None)
        if isinstance(ptx_text, str) and ptx_text.strip() and tgt in ("sm_100a", "sm_103f", "sm_103a"):
            eff_sp["target"] = min_target_for_ptx(
                ptx_text,
                requested_target=tgt,
                block_scaled=bool(sp.get("block_scaled", False)),
            )
        dk = _spec_dedup_key(eff_sp)
        if dk not in seen:
            seen.add(dk)
            out.append(eff_sp)
    return out


def warm_aot_suites(
    *,
    suites: Sequence[str] = ALL_SUITES,
    targets: Sequence[str] = FAST_TARGETS,
    max_workers: int | None = None,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
    check_only: bool = False,
    from_record: str | Path | None = None,
) -> dict[str, Any]:
    """Warm all requested AOT suites (or usage-recorded JSONL specs) in one flat parallel batch."""
    from sleek import _cpu_budget
    from sleek._aot import precompile_cute_factories, shutdown_aot_worker_pool

    t0 = time.monotonic()
    if from_record is not None:
        specs = load_specs_from_record(from_record, targets=targets, cache_dir=cache_dir)
    else:
        specs = collect_aot_specs(suites=suites, targets=targets, pdl=pdl, cache_dir=cache_dir)
    eff_workers = _cpu_budget.max_workers(requested=max_workers, default=24)

    summary: dict[str, Any] = {
        "suites": list(suites),
        "targets": list(targets),
        "specs": len(specs),
        "workers": eff_workers,
        "check_only": bool(check_only),
        "warmed": 0,
        "nonzero_spills": [],
        "wall_s": 0.0,
    }
    if check_only or not specs:
        summary["wall_s"] = round(time.monotonic() - t0, 3)
        return summary

    try:
        arts = precompile_cute_factories(specs, max_workers=eff_workers)
    finally:
        shutdown_aot_worker_pool()

    spills = [a.name for a in arts if a.stack_bytes is None or int(a.stack_bytes) != 0]
    summary["warmed"] = len(arts)
    summary["nonzero_spills"] = spills
    summary["wall_s"] = round(time.monotonic() - t0, 3)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Parallel CPU AOT cache warmup for Sleek Layer-2 CuTe DSL kernel suites."
    )
    ap.add_argument(
        "--profile",
        choices=("fast", "full"),
        default="fast",
        help="Target profile when --targets is omitted: fast=(sm_120a, sm_100f), full=(sm_120a, sm_100f, sm_100a, sm_103f).",
    )
    ap.add_argument("--targets", nargs="+", default=None, help="Explicit Blackwell+ targets (overrides --profile).")
    ap.add_argument(
        "--suites",
        nargs="+",
        default=["all"],
        help=f"Suites to warm ('all' or subset of: {', '.join(ALL_SUITES)}).",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel compiler workers (defaults to SLEEK_CPU_LIMIT or 24).",
    )
    ap.add_argument("--no-pdl", action="store_true", help="Warm non-PDL variants instead of PDL variants.")
    ap.add_argument(
        "--from-record",
        type=Path,
        default=None,
        help="Warm deduplicated specs recorded by SLEEK_AOT_RECORD JSONL instead of static suites.",
    )
    ap.add_argument("--cache-dir", type=Path, default=None, help="Override AOT cache directory.")
    ap.add_argument("--check-only", action="store_true", help="Collect & count specs without compiling.")
    ap.add_argument("--json", dest="json_output", action="store_true", help="Emit JSON summary to stdout.")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    targets = tuple(args.targets) if args.targets else (FULL_TARGETS if args.profile == "full" else FAST_TARGETS)
    suites = ALL_SUITES if ("all" in args.suites) else tuple(args.suites)
    summary = warm_aot_suites(
        suites=suites,
        targets=targets,
        max_workers=args.workers,
        pdl=not args.no_pdl,
        cache_dir=args.cache_dir,
        check_only=args.check_only,
        from_record=args.from_record,
    )
    if args.json_output:
        print(json.dumps(summary, indent=2), flush=True)
    else:
        mode_tag = "checked" if summary["check_only"] else f"warmed {summary['warmed']}/{summary['specs']}"
        print(
            f"[warm_aot_cache] {mode_tag} specs across {tuple(summary['targets'])} "
            f"(suites={len(summary['suites'])}, workers={summary['workers']}) in {summary['wall_s']:.2f}s "
            f"(nonzero_spills={len(summary['nonzero_spills'])})",
            flush=True,
        )
    if summary["nonzero_spills"]:
        print(f"[warm_aot_cache] ERROR nonzero spills: {summary['nonzero_spills'][:10]}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
