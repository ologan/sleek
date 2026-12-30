# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified local / Modal GPU ``.so`` executor, batched ``Session``, and Schema-3 record stamper.

Gives Sleek users one ergonomic interface to iterate cheaply on either a local GPU (``$0.00``)
or Modal (``modal:B200``, ``modal:B300``, ``modal:H100``, ``modal:L4``) using pre-compiled,
content-addressed ``.so`` bundles with zero remote compilation and zero PyTorch.
"""
from __future__ import annotations

import datetime as _dt
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from sleek.dsl._core.base import default_card_for
from sleek.dsl._core.paths import BASELINES, sleek_home

from .aot_cache import (
    AotArtifact,
    _is_external_kernel_obj,
    _is_program_obj,
    build_bundle_from_artifacts,
    build_program_bundle,
    compile_program_aot,
    default_dims_for,
    default_scalars_for,
    resolve_program,
)
from .budget import PRICES, BudgetLedger, default_ledger_path, estimate_cost_usd
from .bundle import Bundle
from .local import LocalBackend
from .modal_backend import BOOT_EST_S, ModalBackend
from .preflight import PreflightResult, VerdictCache, preflight_artifact
from .runner import KernelVerdict, Verdict

DEFAULT_MODAL_MAX_USD = 0.50

_MODAL_DEFAULT_TARGETS: dict[str, str] = {
    "B200": "sm_100f",
    "B300": "sm_100f",
    "H200": "sm_90a",
    "H100": "sm_90a",
    "A100": "sm_80",
    "L4": "sm_89",
}


def parse_backend_spec(spec: str) -> tuple[str, str | None]:
    """Parse backend selector string into ``(kind, gpu)``.

    Examples:
      - ``"local"`` -> ``("local", None)``
      - ``"modal"`` -> ``("modal", "B200")``
      - ``"modal:B200"`` -> ``("modal", "B200")``
      - ``"modal:B300"`` -> ``("modal", "B300")``
    """
    raw = (spec or "local").strip()
    low = raw.lower()
    if low == "local":
        return "local", None
    if low == "modal":
        return "modal", "B200"
    if low.startswith("modal:"):
        gpu = raw.split(":", 1)[1].strip().upper()
        if not gpu:
            raise ValueError(f"Empty Modal GPU name in backend spec {spec!r}")
        if gpu not in PRICES or gpu in ("local", "dry"):
            known = ", ".join(k for k in PRICES if k not in ("local", "dry"))
            raise ValueError(f"Unsupported Modal GPU {gpu!r}; known GPUs: {known}")
        return "modal", gpu
    raise ValueError(f"Unknown backend spec {spec!r} (expected 'local' or 'modal:<GPU>', e.g. 'modal:B200')")


def default_target_for_backend(kind: str, gpu: str | None = None) -> str:
    """Select the default Blackwell/CUDA target architecture for a backend."""
    if kind == "local":
        try:
            from ..dsl._verify.records import active_device_arch

            arch = active_device_arch()
            if arch:
                return arch
        except Exception:
            pass
        return "sm_120a"
    if kind == "modal":
        return _MODAL_DEFAULT_TARGETS.get((gpu or "B200").upper(), "sm_100f")
    raise ValueError(f"Unknown backend kind {kind!r}")


def _write_schema3_record(
    art: AotArtifact,
    verdict: Verdict,
    kv: KernelVerdict,
    *,
    dims: dict[str, int],
    record_dir: Path,
    backend_label: str,
) -> Path:
    """Stamp a valid Schema-3 verification record JSON from a verified ``Verdict``."""
    target_dir = record_dir / art.target
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"{art.name}.json"

    hw = verdict.hardware
    card = hw.device_name if (hw and hw.device_name) else art.card
    now_iso = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    has_oracle = kv.oracle_checked and kv.oracle_pass
    rec_class = "exact" if (has_oracle and (kv.max_abs_err or 0.0) == 0.0 and kv.deterministic) else "bound"

    record = {
        "schema": 3,
        "program": art.name,
        "target": art.target,
        "card": card,
        "class": rec_class,
        "program_hash": art.program_hash,
        "plan_hash": art.plan_hash,
        "ptx": {
            "norm": art.ptx_norm,
            "bag": art.ptx_bag,
        },
        "lint": art.lint or {},
        "verified": {
            "pass": bool(kv.status == "ok" and (not kv.oracle_checked or kv.oracle_pass)),
            "oracle": "sleek.remote.oracle" if kv.oracle_checked else "sleek.remote.smoke",
            "check": (
                f"remote {backend_label} ({card}): oracle_pass={kv.oracle_pass}, "
                f"max_abs_err={kv.max_abs_err}, rel_l2_err={kv.rel_l2_err}"
                if kv.oracle_checked
                else f"remote {backend_label} ({card}): status={kv.status}, digest={kv.digest[:16]}"
            ),
            "digest": kv.digest,
            "dims": dims,
            "backend": backend_label,
            "bundle_id": verdict.bundle_id[:16],
            "timestamp_utc": now_iso,
        },
        "toolchain": {
            "cutlass_dsl": art.dsl_version,
            "source_hash": art.source_hash,
            "max_glibc": art.max_glibc,
        },
    }
    out_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path


class Session:
    """Context manager that compiles kernels in parallel on CPU and batches them into ONE container."""

    def __init__(
        self,
        executor: Executor,
        *,
        job: str = "sleek-batch",
        input_mode: str = "oracle",
        ref_kernel: str = "",
        jobs: int = 4,
        allow_spill: bool = False,
        require_oracle: bool = False,
        dry_run: bool = False,
        interleaved: bool = False,
        cuda_graph: bool = True,
        graph_iters: int = 5,
    ):
        self.executor = executor
        self.job = job
        self.input_mode = input_mode
        self.ref_kernel = str(ref_kernel or "")
        self.jobs = max(1, int(jobs))
        self.allow_spill = bool(allow_spill)
        self.require_oracle = bool(require_oracle)
        self.dry_run = bool(dry_run)
        self.interleaved = bool(interleaved)
        self.cuda_graph = bool(cuda_graph)
        self.graph_iters = int(graph_iters)
        self._queued: list[dict[str, Any]] = []
        self._pending: list[dict[str, Any]] = []
        self.artifacts: list[AotArtifact] = []
        self.preflights: list[PreflightResult] = []
        self.bundles: list[Bundle] = []
        self.verdicts: list[Verdict] = []

    def add(
        self,
        prog_or_name: Any,
        *,
        label: str | None = None,
        dims: dict[str, int] | None = None,
        scalars: dict[str, int | float] | None = None,
        pins: dict[str, Any] | None = None,
        reps: int = 20,
        warmup: int = 5,
        seed: int = 17401,
        fresh: bool = False,
        catalog: str | Path | None = None,
        inputs_fn: Any = None,
        oracle_fn: Any = None,
        checks: dict[str, dict[str, Any]] | None = None,
        target: str | None = None,
        interleave_group: str = "",
        cuda_graph: bool | None = None,
        graph_iters: int | None = None,
        input_mode: str | None = None,
        eager_compile: bool = False,
    ) -> AotArtifact | None:
        """Enqueue a kernel (or compile immediately when ``eager_compile=True``) for batched execution."""
        entry = {
            "label": label,
            "prog_or_name": prog_or_name,
            "dims": dict(dims) if dims else None,
            "scalars": dict(scalars) if scalars else None,
            "pins": dict(pins) if pins else None,
            "reps": int(reps),
            "warmup": int(warmup),
            "seed": int(seed),
            "fresh": bool(fresh),
            "catalog": catalog,
            "inputs_fn": inputs_fn,
            "oracle_fn": oracle_fn,
            "checks": checks,
            "target": str(target or self.executor.target),
            "interleave_group": str(interleave_group or ""),
            "cuda_graph": self.cuda_graph if cuda_graph is None else bool(cuda_graph),
            "graph_iters": self.graph_iters if graph_iters is None else int(graph_iters),
            "input_mode": input_mode,
        }
        self._queued.append(entry)
        if eager_compile:
            compiled = self._compile_entry(entry)
            self._queued.pop()
            self._pending.append(compiled)
            self.artifacts.append(compiled["artifact"])
            return compiled["artifact"]
        return None

    def add_attention_bwd(
        self,
        variant_or_spec: Any,
        *,
        label: str | None = None,
        target: str | None = None,
        dims: dict[str, int] | None = None,
        bench_dims: dict[str, int] | None = None,
        block_mask: Any = None,
        bench_block_mask: Any = None,
        doc_id: Any = None,
        bench_doc_id: Any = None,
        key_mask: Any = None,
        bench_key_mask: Any = None,
        head_bias: Any = None,
        score_bias: Any = None,
        bench_score_bias: Any = None,
        cta_group: int | None = None,
        q_stages: int | None = None,
        nondet_dq: bool = False,
        use_spt: bool | None = None,
        pack_factor: int = 0,
        reps: int = 20,
        warmup: int = 5,
        seed: int = 17401,
        fresh: bool = False,
        interleave_group: str = "",
        cuda_graph: bool | None = None,
        graph_iters: int | None = None,
        watchdog_s: float | None = 45.0,
        eager_compile: bool = False,
    ):
        """Enqueue a 3-kernel ``tcgen05`` attention backward pipeline for batched single-container execution."""
        entry = {
            "kind": "attention_bwd",
            "label": label,
            "variant_or_spec": variant_or_spec,
            "target": str(target or self.executor.target),
            "dims": dict(dims) if dims else None,
            "bench_dims": dict(bench_dims) if bench_dims else None,
            "block_mask": block_mask,
            "bench_block_mask": bench_block_mask,
            "doc_id": doc_id,
            "bench_doc_id": bench_doc_id,
            "key_mask": key_mask,
            "bench_key_mask": bench_key_mask,
            "head_bias": head_bias,
            "score_bias": score_bias,
            "bench_score_bias": bench_score_bias,
            "cta_group": cta_group,
            "q_stages": q_stages,
            "nondet_dq": bool(nondet_dq),
            "use_spt": use_spt,
            "pack_factor": int(pack_factor),
            "reps": int(reps),
            "warmup": int(warmup),
            "seed": int(seed),
            "fresh": bool(fresh),
            "interleave_group": str(interleave_group or ""),
            "cuda_graph": self.cuda_graph if cuda_graph is None else bool(cuda_graph),
            "graph_iters": self.graph_iters if graph_iters is None else int(graph_iters),
            "watchdog_s": watchdog_s,
        }
        self._queued.append(entry)
        if eager_compile:
            compiled = self._compile_entry(entry)
            self._queued.pop()
            self._pending.append(compiled)
            self.artifacts.append(compiled["artifact"])
            return compiled["artifact"]
        return None

    def add_attention_fwd_bwd(
        self,
        variant_or_spec: Any,
        *,
        label: str | None = None,
        target: str | None = None,
        dims: dict[str, int] | None = None,
        bench_dims: dict[str, int] | None = None,
        block_mask: Any = None,
        bench_block_mask: Any = None,
        doc_id: Any = None,
        bench_doc_id: Any = None,
        key_mask: Any = None,
        bench_key_mask: Any = None,
        head_bias: Any = None,
        score_bias: Any = None,
        bench_score_bias: Any = None,
        cta_group: int | None = None,
        q_stages: int | None = None,
        nondet_dq: bool = False,
        fwd_pins: dict[str, Any] | None = None,
        reps: int = 20,
        warmup: int = 5,
        seed: int = 17401,
        fresh: bool = False,
        interleave_group: str = "",
        cuda_graph: bool | None = None,
        graph_iters: int | None = None,
        watchdog_s: float | None = 60.0,
        eager_compile: bool = False,
    ):
        """Enqueue a 4-stage ``fwd -> preprocess -> main_bwd -> dq_postprocess`` paired pipeline."""
        entry = {
            "kind": "attention_fwd_bwd",
            "label": label,
            "variant_or_spec": variant_or_spec,
            "target": str(target or self.executor.target),
            "dims": dict(dims) if dims else None,
            "bench_dims": dict(bench_dims) if bench_dims else None,
            "block_mask": block_mask,
            "bench_block_mask": bench_block_mask,
            "doc_id": doc_id,
            "bench_doc_id": bench_doc_id,
            "key_mask": key_mask,
            "bench_key_mask": bench_key_mask,
            "head_bias": head_bias,
            "score_bias": score_bias,
            "bench_score_bias": bench_score_bias,
            "cta_group": cta_group,
            "q_stages": q_stages,
            "nondet_dq": bool(nondet_dq),
            "fwd_pins": dict(fwd_pins) if fwd_pins else None,
            "reps": int(reps),
            "warmup": int(warmup),
            "seed": int(seed),
            "fresh": bool(fresh),
            "interleave_group": str(interleave_group or ""),
            "cuda_graph": self.cuda_graph if cuda_graph is None else bool(cuda_graph),
            "graph_iters": self.graph_iters if graph_iters is None else int(graph_iters),
            "watchdog_s": watchdog_s,
        }
        self._queued.append(entry)
        if eager_compile:
            compiled = self._compile_entry(entry)
            self._queued.pop()
            self._pending.append(compiled)
            self.artifacts.append(compiled["artifact"])
            return compiled["artifact"]
        return None

    def _compile_entry(self, entry: dict[str, Any]) -> dict[str, Any]:
        if entry.get("kind") == "attention_fwd_bwd":
            from .attn_bwd import (
                compile_attention_bwd_aot,
                prepare_attention_fwd_bwd_bundle_item,
                resolve_attention_variant,
            )

            variant = resolve_attention_variant(entry["variant_or_spec"])
            entry_target = str(entry.get("target") or self.executor.target)
            fwd_art = compile_program_aot(
                variant,
                target=entry_target,
                pins=entry.get("fwd_pins"),
                cache_dir=self.executor.cache_dir,
                fresh=bool(entry.get("fresh", False)),
            )
            bwd_art = compile_attention_bwd_aot(
                variant,
                target=entry_target,
                cta_group=entry.get("cta_group"),
                q_stages=entry.get("q_stages"),
                nondet_dq=bool(entry.get("nondet_dq", False)),
                from_thd=(not bool(getattr(variant, "batched", False))),
                cache_dir=self.executor.cache_dir,
                fresh=bool(entry.get("fresh", False)),
            )
            return prepare_attention_fwd_bwd_bundle_item(
                fwd_art,
                bwd_art,
                variant,
                label=entry.get("label"),
                dims=entry.get("dims"),
                bench_dims=entry.get("bench_dims"),
                block_mask=entry.get("block_mask"),
                bench_block_mask=entry.get("bench_block_mask"),
                doc_id=entry.get("doc_id"),
                bench_doc_id=entry.get("bench_doc_id"),
                key_mask=entry.get("key_mask"),
                bench_key_mask=entry.get("bench_key_mask"),
                head_bias=entry.get("head_bias"),
                score_bias=entry.get("score_bias"),
                bench_score_bias=entry.get("bench_score_bias"),
                reps=entry["reps"],
                warmup=entry["warmup"],
                seed=entry["seed"],
                input_mode=self.input_mode,
                interleave_group=entry.get("interleave_group", ""),
                cuda_graph=entry.get("cuda_graph", self.cuda_graph),
                graph_iters=entry.get("graph_iters", self.graph_iters),
                watchdog_s=entry.get("watchdog_s", 60.0),
            )
        if entry.get("kind") == "attention_bwd":
            from .attn_bwd import (
                compile_attention_bwd_aot,
                prepare_attention_bwd_bundle_item,
                resolve_attention_variant,
            )

            variant = resolve_attention_variant(entry["variant_or_spec"])
            art = compile_attention_bwd_aot(
                variant,
                target=str(entry.get("target") or self.executor.target),
                cta_group=entry.get("cta_group"),
                q_stages=entry.get("q_stages"),
                nondet_dq=bool(entry.get("nondet_dq", False)),
                use_spt=entry.get("use_spt"),
                pack_factor=int(entry.get("pack_factor", 0)),
                cache_dir=self.executor.cache_dir,
                fresh=bool(entry.get("fresh", False)),
            )
            return prepare_attention_bwd_bundle_item(
                art,
                variant,
                label=entry.get("label"),
                dims=entry.get("dims"),
                bench_dims=entry.get("bench_dims"),
                block_mask=entry.get("block_mask"),
                bench_block_mask=entry.get("bench_block_mask"),
                doc_id=entry.get("doc_id"),
                bench_doc_id=entry.get("bench_doc_id"),
                key_mask=entry.get("key_mask"),
                bench_key_mask=entry.get("bench_key_mask"),
                head_bias=entry.get("head_bias"),
                score_bias=entry.get("score_bias"),
                bench_score_bias=entry.get("bench_score_bias"),
                reps=entry["reps"],
                warmup=entry["warmup"],
                seed=entry["seed"],
                input_mode=self.input_mode,
                interleave_group=entry.get("interleave_group", ""),
                cuda_graph=entry.get("cuda_graph", self.cuda_graph),
                graph_iters=entry.get("graph_iters", self.graph_iters),
                watchdog_s=entry.get("watchdog_s", 45.0),
            )
        prog_or_name = entry["prog_or_name"]
        pins = entry["pins"]
        catalog = entry["catalog"]
        entry_target = str(entry.get("target") or self.executor.target)
        prog, _ = resolve_program(prog_or_name, catalog=catalog, target=entry_target)
        if pins and _is_program_obj(prog):
            prog.pin(pins, "sleek.remote pin")
        art = compile_program_aot(
            prog_or_name,
            target=entry_target,
            pins=pins,
            cache_dir=self.executor.cache_dir,
            fresh=entry["fresh"],
            catalog=catalog,
            allow_spill=self.allow_spill,
        )
        manifest = art.load_manifest()
        resolved_dims = dict(entry["dims"]) if entry["dims"] else default_dims_for(prog, manifest=manifest)
        resolved_scalars = default_scalars_for(art.name, resolved_dims, manifest=manifest)
        if getattr(prog_or_name, "window", 0) and "window" in resolved_scalars:
            resolved_scalars["window"] = int(prog_or_name.window)
        if _is_external_kernel_obj(prog) and getattr(prog, "default_scalars", None):
            resolved_scalars.update(prog.default_scalars)
        if entry["scalars"]:
            resolved_scalars.update(entry["scalars"])
        return {
            "label": entry.get("label") or art.name,
            "target": art.target,
            "artifact": art,
            "program": prog,
            "dims": resolved_dims,
            "scalars": resolved_scalars or None,
            "reps": entry["reps"],
            "warmup": entry["warmup"],
            "seed": entry["seed"],
            "inputs_fn": entry["inputs_fn"],
            "oracle_fn": entry["oracle_fn"],
            "checks": entry["checks"],
            "interleave_group": entry.get("interleave_group", ""),
            "cuda_graph": entry.get("cuda_graph", self.cuda_graph),
            "graph_iters": entry.get("graph_iters", self.graph_iters),
            **({"input_mode": entry["input_mode"]} if entry.get("input_mode") is not None else {}),
        }

    def compile_all(self, *, jobs: int | None = None) -> list[AotArtifact]:
        """Compile all queued entries in parallel on CPU before packing the batch bundle."""
        if not self._queued:
            return list(self.artifacts)
        n_workers = min(max(1, int(jobs or self.jobs)), len(self._queued))
        queued = list(self._queued)
        self._queued.clear()
        if n_workers == 1 or len(queued) == 1:
            results = [self._compile_entry(e) for e in queued]
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                results = list(pool.map(self._compile_entry, queued))
        for item in results:
            self._pending.append(item)
            self.artifacts.append(item["artifact"])
        return list(self.artifacts)

    def comparison_table(self) -> list[dict[str, Any]]:
        """Build a side-by-side summary table across all kernels executed in this session."""
        if not self.verdicts:
            return []
        v = self.verdicts[0]
        ref_name = self.ref_kernel or (v.kernels[0].name if v.kernels else "")
        ref_kv = next((k for k in v.kernels if k.name == ref_name), v.kernels[0] if v.kernels else None)
        ref_us = ref_kv.median_us if (ref_kv and ref_kv.median_us and ref_kv.median_us > 0) else None
        art_by_idx = {i: self.artifacts[i] for i in range(len(self.artifacts))}
        rows: list[dict[str, Any]] = []
        for idx, kv in enumerate(v.kernels):
            art = art_by_idx.get(idx)
            spd = round(ref_us / kv.median_us, 4) if (ref_us and kv.median_us and kv.median_us > 0) else None
            rows.append(
                {
                    "name": kv.name,
                    "status": kv.status,
                    "median_us": kv.median_us,
                    "iqr_us": kv.iqr_us,
                    "ci95_low_us": kv.ci95_low_us,
                    "ci95_high_us": kv.ci95_high_us,
                    "timing_mode": kv.timing_mode,
                    "speedup_vs_ref": spd,
                    "target": art.target if art else self.executor.target,
                    "regs": kv.regs or (art.regs if art else 0),
                    "stack_bytes": kv.lmem_bytes if kv.lmem_bytes else (art.stack_bytes if art else 0),
                    "oracle_checked": kv.oracle_checked,
                    "oracle_pass": kv.oracle_pass,
                    "max_abs_err": kv.max_abs_err,
                    "rel_l2_err": kv.rel_l2_err,
                    "digest": kv.digest[:16],
                    "ptx_norm": art.ptx_norm[:16] if art else "",
                    "stage_metrics": kv.stage_metrics,
                }
            )
        return rows

    def __enter__(self) -> Session:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            return
        self.compile_all()
        if not self._pending:
            return
        bundle = build_bundle_from_artifacts(
            self._pending,
            target=self.executor.target,
            input_mode=self.input_mode,
            ref_kernel=self.ref_kernel,
            interleaved=self.interleaved,
            cuda_graph=self.cuda_graph,
            graph_iters=self.graph_iters,
        )
        # Zero-cost CPU preflight on every artifact BEFORE spending Modal dollars
        self.preflights = []
        for item, kspec in zip(self._pending, bundle.kernels, strict=True):
            if item.get("kind") == "pipeline":
                from .attn_bwd import preflight_attention_bwd

                pf = preflight_attention_bwd(
                    item["artifact"],
                    allow_spill=self.allow_spill,
                    raise_on_fail=True,
                )
            else:
                pf = preflight_artifact(
                    item["artifact"],
                    allow_spill=self.allow_spill,
                    require_oracle=(self.require_oracle and self.input_mode == "oracle"),
                    has_oracle=bool(kspec.expected_rel),
                    raise_on_fail=True,
                )
            self.preflights.append(pf)
        self.bundles = [bundle]
        if not self.dry_run:
            verdict = self.executor.run_bundle(bundle, job=self.job)
            self.verdicts = [verdict]


class Executor:
    """High-level executor switching cleanly between ``local`` GPU and ``modal:<GPU>`` via cached ``.so`` bundles."""

    def __init__(
        self,
        *,
        backend: str = "local",
        target: str | None = None,
        max_usd: float = DEFAULT_MODAL_MAX_USD,
        ledger: BudgetLedger | None = None,
        ledger_path: str | Path | None = None,
        timeout_s: int = 120,
        kernel_timeout_s: float = 30.0,
        scaledown_window: int = 2,
        runtime_lib: str | Path | None = None,
        wheel_path: str | Path | None = None,
        extra_wheels: list[str | Path] | None = None,
        cache_dir: str | Path | None = None,
        verdict_cache_dir: str | Path | None = None,
        tune_cache_dir: str | Path | None = None,
        use_verdict_cache: bool = True,
        allow_spill: bool = False,
        app_name: str = "sleek-remote-runner",
    ):
        from .tune import TuneCache

        self.backend_spec = backend
        self.kind, self.gpu = parse_backend_spec(backend)
        self.target = target or default_target_for_backend(self.kind, self.gpu)
        self.card = default_card_for(self.target)
        self.timeout_s = int(timeout_s)
        self.kernel_timeout_s = float(kernel_timeout_s)
        self.scaledown_window = int(scaledown_window)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.verdict_cache = VerdictCache(verdict_cache_dir) if use_verdict_cache else None
        self.tune_cache = TuneCache(tune_cache_dir)
        self.allow_spill = bool(allow_spill)
        self.ledger = ledger or BudgetLedger(
            ledger_path if ledger_path is not None else default_ledger_path(),
            cap_usd=float(max_usd),
        )
        self._runtime_lib = runtime_lib
        self._wheel_path = wheel_path
        self._extra_wheels = extra_wheels
        self._app_name = app_name

    @classmethod
    def from_spec(cls, backend: str = "local", **kwargs) -> Executor:
        return cls(backend=backend, **kwargs)

    @property
    def backend_label(self) -> str:
        return "local" if self.kind == "local" else f"modal:{self.gpu}"

    def _make_backend(self) -> LocalBackend | ModalBackend:
        if self.kind == "local":
            libs = [str(self._runtime_lib)] if self._runtime_lib else None
            return LocalBackend(ledger=self.ledger, runtime_libs=libs)
        return ModalBackend(
            gpu=self.gpu or "B200",
            ledger=self.ledger,
            app_name=self._app_name,
            scaledown_window=self.scaledown_window,
            timeout_s=self.timeout_s,
            runtime_lib=self._runtime_lib,
            wheel_path=self._wheel_path,
            extra_wheels=self._extra_wheels,
        )

    def estimate(self, *, n_kernels: int = 1) -> dict[str, Any]:
        """Return preflight typical & worst-case cost and target metadata without launching any GPU."""
        if self.kind == "local":
            worst_s = 0.0
            worst_usd = 0.0
            typical_s = 0.0
            typical_usd = 0.0
            rate = 0.0
        else:
            gpu = self.gpu or "B200"
            worst_s = float(BOOT_EST_S + self.timeout_s + self.scaledown_window)
            worst_usd = estimate_cost_usd(gpu, worst_s)
            typical_s = float(18.0 + 2.5 * max(1, int(n_kernels)))
            typical_usd = estimate_cost_usd(gpu, typical_s)
            rate = PRICES.get(gpu, 0.0025)
        return {
            "backend": self.backend_label,
            "target": self.target,
            "card": self.card,
            "rate_usd_per_s": rate,
            "typical_est_s": typical_s,
            "typical_est_usd": typical_usd,
            "worst_case_s": worst_s,
            "worst_case_usd": worst_usd,
            "ledger_path": str(self.ledger.path),
            "ledger_cap_usd": self.ledger.cap_usd,
            "ledger_spent_usd": self.ledger.spent_usd(),
            "ledger_remaining_usd": self.ledger.remaining_usd(),
        }

    def dry_check(self) -> dict[str, Any]:
        """Zero-GPU-cost backend connectivity & image check."""
        if self.kind == "local":
            from .. import cuda as _cuda

            avail = _cuda.is_available()
            return {
                "status": "ok" if avail else "no_local_gpu",
                "backend": "local",
                "target": self.target,
                "cuda_available": avail,
                "cost_usd": 0.0,
            }
        backend = self._make_backend()
        assert isinstance(backend, ModalBackend)
        res = backend.dry_check()
        res["backend"] = self.backend_label
        res["target"] = self.target
        res["cost_usd"] = 0.0
        return res

    def run_bundle(self, bundle: Bundle, *, job: str = "sleek-run") -> Verdict:
        backend = self._make_backend()
        if isinstance(backend, LocalBackend):
            return backend.run(bundle, job=job, timeout_s=self.kernel_timeout_s)
        return backend.run(bundle, job=job, kernel_timeout_s=self.kernel_timeout_s)

    def _resolve_pins(
        self,
        prog_or_name: Any,
        *,
        dims: dict[str, int] | None,
        pins: dict[str, Any] | None,
        use_tuned: bool,
        catalog: str | Path | None,
    ) -> dict[str, Any] | None:
        if not use_tuned:
            return pins
        from .tune import resolve_tuned_pins

        return resolve_tuned_pins(
            prog_or_name,
            target=self.target,
            backend=self.backend_label,
            dims=dims,
            pins=pins,
            catalog=catalog,
            tune_cache=self.tune_cache,
        )

    def run(
        self,
        prog_or_name: Any,
        *,
        dims: dict[str, int] | None = None,
        scalars: dict[str, int | float] | None = None,
        pins: dict[str, Any] | None = None,
        input_mode: str = "oracle",
        reps: int = 10,
        warmup: int = 3,
        seed: int = 17401,
        dry_run: bool = False,
        fresh: bool = False,
        catalog: str | Path | None = None,
        inputs_fn: Any = None,
        oracle_fn: Any = None,
        checks: dict[str, dict[str, Any]] | None = None,
        allow_spill: bool | None = None,
        require_oracle: bool = False,
        use_verdict_cache: bool = True,
        use_tuned: bool = False,
        cuda_graph: bool = True,
        graph_iters: int = 5,
    ) -> Verdict | dict[str, Any]:
        """Compile (or reuse cached) ``.so`` locally, run CPU preflight, and execute on ``local`` or ``modal:<GPU>``."""
        eff_pins = self._resolve_pins(prog_or_name, dims=dims, pins=pins, use_tuned=use_tuned, catalog=catalog)
        eff_allow_spill = self.allow_spill if allow_spill is None else bool(allow_spill)
        art, bundle = build_program_bundle(
            prog_or_name,
            target=self.target,
            dims=dims,
            scalars=scalars,
            pins=eff_pins,
            input_mode=input_mode,
            reps=reps,
            warmup=warmup,
            seed=seed,
            fresh=fresh,
            cache_dir=self.cache_dir,
            catalog=catalog,
            inputs_fn=inputs_fn,
            oracle_fn=oracle_fn,
            checks=checks,
            allow_spill=eff_allow_spill,
            cuda_graph=cuda_graph,
            graph_iters=graph_iters,
        )
        kspec = bundle.kernels[0]
        pf = preflight_artifact(
            art,
            allow_spill=eff_allow_spill,
            require_oracle=require_oracle,
            has_oracle=bool(kspec.expected_rel),
            raise_on_fail=not dry_run,
        )
        vcache = self.verdict_cache if (use_verdict_cache and not fresh) else None
        vkey = (
            VerdictCache.make_key(
                so_path=art.so_path,
                ptx_norm=art.ptx_norm,
                dims=kspec.dims,
                scalars=kspec.scalars,
                backend=self.backend_label,
                target=self.target,
                input_mode=input_mode,
                reps=reps,
                input_digest=kspec.input_digest,
                expected_digest=bundle.bundle_id[:16] if kspec.expected_rel else "",
            )
            if self.verdict_cache is not None
            else ""
        )
        if dry_run:
            cached_v = vcache.lookup(vkey) if (vcache is not None and vkey) else None
            return {
                "dry_run": True,
                "artifact": art.to_dict(),
                "preflight": pf.to_dict(),
                "verdict_cache_hit": cached_v is not None,
                "bundle_id": bundle.bundle_id[:16],
                "bundle_bytes": len(bundle.archive_bytes),
                "estimate": self.estimate(n_kernels=len(bundle.kernels)),
            }
        if vcache is not None and vkey:
            cached_v = vcache.lookup(vkey)
            if cached_v is not None:
                return cached_v
        verdict = self.run_bundle(bundle, job=f"run:{art.name}")
        if self.verdict_cache is not None and vkey and verdict.status == "ok":
            self.verdict_cache.store(vkey, verdict)
        return verdict

    def verify(
        self,
        prog_or_name: Any,
        *,
        dims: dict[str, int] | None = None,
        scalars: dict[str, int | float] | None = None,
        pins: dict[str, Any] | None = None,
        write_record: bool = False,
        record_dir: str | Path | None = None,
        dry_run: bool = False,
        fresh: bool = False,
        catalog: str | Path | None = None,
        inputs_fn: Any = None,
        oracle_fn: Any = None,
        checks: dict[str, dict[str, Any]] | None = None,
        allow_spill: bool | None = None,
        require_oracle: bool = True,
        use_verdict_cache: bool = True,
        use_tuned: bool = False,
    ) -> dict[str, Any]:
        """Verify ``prog_or_name`` on the configured backend and optionally stamp a Schema-3 record."""
        eff_pins = self._resolve_pins(prog_or_name, dims=dims, pins=pins, use_tuned=use_tuned, catalog=catalog)
        eff_allow_spill = self.allow_spill if allow_spill is None else bool(allow_spill)
        art, bundle = build_program_bundle(
            prog_or_name,
            target=self.target,
            dims=dims,
            scalars=scalars,
            pins=eff_pins,
            input_mode="oracle",
            reps=3,
            warmup=1,
            fresh=fresh,
            cache_dir=self.cache_dir,
            catalog=catalog,
            inputs_fn=inputs_fn,
            oracle_fn=oracle_fn,
            checks=checks,
            allow_spill=eff_allow_spill,
        )
        kspec = bundle.kernels[0]
        pf = preflight_artifact(
            art,
            allow_spill=eff_allow_spill,
            require_oracle=require_oracle,
            has_oracle=bool(kspec.expected_rel),
            raise_on_fail=not dry_run,
        )
        vkey = (
            VerdictCache.make_key(
                so_path=art.so_path,
                ptx_norm=art.ptx_norm,
                dims=kspec.dims,
                scalars=kspec.scalars,
                backend=self.backend_label,
                target=self.target,
                input_mode="oracle",
                reps=3,
                input_digest=kspec.input_digest,
                expected_digest=bundle.bundle_id[:16] if kspec.expected_rel else "",
            )
            if self.verdict_cache is not None
            else ""
        )
        if dry_run:
            cached_v = (
                self.verdict_cache.lookup(vkey)
                if (self.verdict_cache is not None and use_verdict_cache and not fresh and vkey)
                else None
            )
            return {
                "dry_run": True,
                "artifact": art.to_dict(),
                "preflight": pf.to_dict(),
                "verdict_cache_hit": cached_v is not None,
                "bundle_id": bundle.bundle_id[:16],
                "bundle_bytes": len(bundle.archive_bytes),
                "estimate": self.estimate(n_kernels=len(bundle.kernels)),
            }
        from_cache = False
        verdict = None
        if self.verdict_cache is not None and use_verdict_cache and not fresh and vkey:
            verdict = self.verdict_cache.lookup(vkey)
            if verdict is not None:
                from_cache = True
        if verdict is None:
            verdict = self.run_bundle(bundle, job=f"verify:{art.name}")
            if self.verdict_cache is not None and vkey and verdict.status == "ok":
                self.verdict_cache.store(vkey, verdict)
        kv = verdict.kernels[0] if verdict.kernels else None
        passed = bool(
            verdict.status == "ok"
            and kv is not None
            and kv.status == "ok"
            and (not kv.oracle_checked or kv.oracle_pass)
        )
        record_path: Path | None = None
        if write_record and passed and kv is not None:
            if record_dir is not None:
                rdir = Path(record_dir)
            else:
                bpath = Path(BASELINES)
                rdir = bpath if (bpath.is_dir() and "_dsl_data" not in bpath.parts) else (Path(sleek_home()) / "records")
            record_path = _write_schema3_record(
                art,
                verdict,
                kv,
                dims=dict(bundle.kernels[0].dims) if bundle.kernels else {},
                record_dir=rdir,
                backend_label=self.backend_label,
            )
        return {
            "passed": passed,
            "backend": self.backend_label,
            "target": self.target,
            "verdict_cache_hit": from_cache,
            "preflight": pf.to_dict(),
            "artifact": art.to_dict(),
            "verdict": verdict.to_dict(),
            "record_path": str(record_path) if record_path is not None else None,
        }

    def bench(
        self,
        prog_or_name: Any,
        *,
        dims: dict[str, int] | None = None,
        scalars: dict[str, int | float] | None = None,
        pins: dict[str, Any] | None = None,
        reps: int = 40,
        warmup: int = 10,
        input_mode: str = "minimal",
        dry_run: bool = False,
        fresh: bool = False,
        catalog: str | Path | None = None,
        allow_spill: bool | None = None,
        use_verdict_cache: bool = True,
        use_tuned: bool = False,
        cuda_graph: bool = True,
        graph_iters: int = 5,
    ) -> Verdict | dict[str, Any]:
        """Benchmark ``prog_or_name`` using compact ``.so`` bundles on ``local`` or ``modal:<GPU>``."""
        return self.run(
            prog_or_name,
            dims=dims,
            scalars=scalars,
            pins=pins,
            input_mode=input_mode,
            reps=reps,
            warmup=warmup,
            dry_run=dry_run,
            fresh=fresh,
            catalog=catalog,
            allow_spill=allow_spill,
            require_oracle=False,
            use_verdict_cache=use_verdict_cache,
            use_tuned=use_tuned,
            cuda_graph=cuda_graph,
            graph_iters=graph_iters,
        )

    def compare(
        self,
        base: Any,
        candidate: Any,
        *,
        dims: dict[str, int] | None = None,
        scalars: dict[str, int | float] | None = None,
        base_pins: dict[str, Any] | None = None,
        cand_pins: dict[str, Any] | None = None,
        base_target: str | None = None,
        cand_target: str | None = None,
        reps: int = 40,
        warmup: int = 10,
        input_mode: str = "oracle",
        dry_run: bool = False,
        fresh: bool = False,
        catalog: str | Path | None = None,
        allow_spill: bool | None = None,
        cuda_graph: bool = True,
        graph_iters: int = 5,
        interleaved: bool = True,
    ) -> dict[str, Any]:
        """A/B compare ``base`` and ``candidate`` in ONE container (parallel CPU compile, interleaved CUDA graphs).

        Supports mixed-target comparisons (e.g. ``base_target='sm_100f', cand_target='sm_103f'`` on ``modal:B300``).
        """
        eff_allow_spill = self.allow_spill if allow_spill is None else bool(allow_spill)
        t_base = str(base_target or self.target)
        t_cand = str(cand_target or self.target)
        same_id = (base == candidate)
        b_lbl = f"{getattr(base, 'name', base)}[{t_base}]" if (t_base != t_cand) else (f"base:{getattr(base, 'name', base)}" if same_id else None)
        c_lbl = f"{getattr(candidate, 'name', candidate)}[{t_cand}]" if (t_base != t_cand) else (f"cand:{getattr(candidate, 'name', candidate)}" if same_id else None)
        sess = self.session(
            job="sleek-compare",
            input_mode=input_mode,
            jobs=2,
            allow_spill=eff_allow_spill,
            require_oracle=False,
            dry_run=dry_run,
            interleaved=interleaved,
            cuda_graph=cuda_graph,
            graph_iters=graph_iters,
        )
        with sess:
            sess.add(base, label=b_lbl, target=t_base, interleave_group=("compare" if interleaved else ""), dims=dims, scalars=scalars, pins=base_pins, reps=reps, warmup=warmup, fresh=fresh, catalog=catalog)
            sess.add(candidate, label=c_lbl, target=t_cand, interleave_group=("compare" if interleaved else ""), dims=dims, scalars=scalars, pins=cand_pins, reps=reps, warmup=warmup, fresh=fresh, catalog=catalog)
            sess.compile_all(jobs=2)
            if sess.artifacts:
                sess.ref_kernel = sess._pending[0].get("label") or sess.artifacts[0].name
        base_art, cand_art = sess.artifacts[0], sess.artifacts[1]
        ptx_changed = (base_art.ptx_norm != cand_art.ptx_norm)
        target_label = f"{t_base} vs {t_cand}" if t_base != t_cand else t_base
        if dry_run:
            return {
                "dry_run": True,
                "backend": self.backend_label,
                "target": target_label,
                "ptx_changed": ptx_changed,
                "base": base_art.to_dict(),
                "candidate": cand_art.to_dict(),
                "preflights": [pf.to_dict() for pf in sess.preflights],
                "bundle_bytes": len(sess.bundles[0].archive_bytes) if sess.bundles else 0,
                "estimate": self.estimate(n_kernels=2),
            }
        v = sess.verdicts[0]
        kv_base, kv_cand = v.kernels[0], v.kernels[1]
        speedup = (
            round(kv_base.median_us / kv_cand.median_us, 4)
            if (kv_base.median_us and kv_cand.median_us and kv_cand.median_us > 0)
            else None
        )
        return {
            "dry_run": False,
            "backend": self.backend_label,
            "target": target_label,
            "status": v.status,
            "ptx_changed": ptx_changed,
            "bit_exact": bool(kv_base.digest and kv_base.digest == kv_cand.digest),
            "speedup": speedup,
            "rows": sess.comparison_table(),
            "verdict": v.to_dict(),
        }

    def verify_attention_bwd(
        self,
        variant_or_spec: Any,
        *,
        dims: dict[str, int] | None = None,
        bench_dims: dict[str, int] | None = None,
        block_mask: Any = None,
        bench_block_mask: Any = None,
        doc_id: Any = None,
        bench_doc_id: Any = None,
        key_mask: Any = None,
        bench_key_mask: Any = None,
        head_bias: Any = None,
        score_bias: Any = None,
        bench_score_bias: Any = None,
        cta_group: int | None = None,
        q_stages: int | None = None,
        nondet_dq: bool = False,
        use_spt: bool | None = None,
        pack_factor: int = 0,
        reps: int = 20,
        warmup: int = 5,
        seed: int = 17401,
        input_mode: str = "oracle",
        dry_run: bool = False,
        fresh: bool = False,
        allow_spill: bool | None = None,
        use_verdict_cache: bool = True,
        cuda_graph: bool = True,
        graph_iters: int = 5,
    ) -> dict[str, Any]:
        """Compile, CPU-preflight, and verify/benchmark a 3-kernel ``tcgen05`` attention backward triad."""
        from .attn_bwd import (
            compile_attention_bwd_aot,
            preflight_attention_bwd,
            prepare_attention_bwd_bundle_item,
            resolve_attention_variant,
        )

        variant = resolve_attention_variant(variant_or_spec)
        art = compile_attention_bwd_aot(
            variant,
            target=self.target,
            cta_group=cta_group,
            q_stages=q_stages,
            nondet_dq=nondet_dq,
            cache_dir=self.cache_dir,
            fresh=fresh,
        )
        eff_allow_spill = self.allow_spill if allow_spill is None else bool(allow_spill)
        pf = preflight_attention_bwd(art, allow_spill=eff_allow_spill, raise_on_fail=not dry_run)
        item = prepare_attention_bwd_bundle_item(
            art,
            variant,
            dims=dims,
            bench_dims=bench_dims,
            block_mask=block_mask,
            bench_block_mask=bench_block_mask,
            doc_id=doc_id,
            bench_doc_id=bench_doc_id,
            key_mask=key_mask,
            bench_key_mask=bench_key_mask,
            head_bias=head_bias,
            score_bias=score_bias,
            bench_score_bias=bench_score_bias,
            reps=reps,
            warmup=warmup,
            seed=seed,
            input_mode=input_mode,
            cuda_graph=cuda_graph,
            graph_iters=graph_iters,
        )
        bundle = build_bundle_from_artifacts(
            [item],
            target=art.target,
            input_mode=input_mode,
            cuda_graph=cuda_graph,
            graph_iters=graph_iters,
        )
        kspec = bundle.kernels[0]
        main_so = Path(art.stages["main_bwd"]["so_path"])
        vkey = (
            VerdictCache.make_key(
                so_path=main_so,
                ptx_norm=art.ptx_norm,
                dims={**kspec.dims, **({f"bench_{k}": v for k, v in (bench_dims or {}).items()})},
                scalars=kspec.scalars,
                backend=self.backend_label,
                target=art.target,
                input_mode=input_mode,
                reps=reps,
                input_digest=kspec.input_digest,
                expected_digest=bundle.bundle_id[:16] if kspec.expected_rel else "",
            )
            if self.verdict_cache is not None
            else ""
        )
        if dry_run:
            cached_v = (
                self.verdict_cache.lookup(vkey)
                if (self.verdict_cache is not None and use_verdict_cache and not fresh and vkey)
                else None
            )
            return {
                "dry_run": True,
                "artifact": art.to_dict(),
                "preflight": pf.to_dict(),
                "verdict_cache_hit": cached_v is not None,
                "bundle_id": bundle.bundle_id[:16],
                "bundle_bytes": len(bundle.archive_bytes),
                "estimate": self.estimate(n_kernels=1),
            }
        from_cache = False
        verdict = None
        if self.verdict_cache is not None and use_verdict_cache and not fresh and vkey:
            verdict = self.verdict_cache.lookup(vkey)
            if verdict is not None:
                from_cache = True
        if verdict is None:
            verdict = self.run_bundle(bundle, job=f"verify_bwd:{art.name}")
            if self.verdict_cache is not None and vkey and verdict.status == "ok":
                self.verdict_cache.store(vkey, verdict)
        kv = verdict.kernels[0] if verdict.kernels else None
        passed = bool(
            verdict.status == "ok"
            and kv is not None
            and kv.status == "ok"
            and (not kv.oracle_checked or kv.oracle_pass)
        )
        return {
            "passed": passed,
            "backend": self.backend_label,
            "target": art.target,
            "verdict_cache_hit": from_cache,
            "preflight": pf.to_dict(),
            "artifact": art.to_dict(),
            "verdict": verdict.to_dict(),
        }

    def compare_attention_bwd(
        self,
        base: Any,
        candidate: Any = None,
        *,
        dims: dict[str, int] | None = None,
        bench_dims: dict[str, int] | None = None,
        base_target: str | None = None,
        cand_target: str | None = None,
        cta_group: int | None = None,
        nondet_dq: bool = False,
        reps: int = 20,
        warmup: int = 5,
        input_mode: str = "oracle",
        dry_run: bool = False,
        fresh: bool = False,
        allow_spill: bool | None = None,
        cuda_graph: bool = True,
        graph_iters: int = 5,
        interleaved: bool = True,
    ) -> dict[str, Any]:
        """A/B compare two 3-kernel ``tcgen05`` attention backward pipelines in ONE container (interleaved CUDA graphs)."""
        from .attn_bwd import resolve_attention_variant

        cand_obj = base if candidate is None else candidate
        v_base = resolve_attention_variant(base)
        v_cand = resolve_attention_variant(cand_obj)
        t_base = str(base_target or self.target)
        t_cand = str(cand_target or self.target)
        same_id = (v_base == v_cand)
        b_lbl = f"{v_base.default_name()}_bwd[{t_base}]" if (t_base != t_cand) else (f"base:{v_base.default_name()}_bwd" if same_id else f"{v_base.default_name()}_bwd")
        c_lbl = f"{v_cand.default_name()}_bwd[{t_cand}]" if (t_base != t_cand) else (f"cand:{v_cand.default_name()}_bwd" if same_id else f"{v_cand.default_name()}_bwd")
        eff_allow_spill = self.allow_spill if allow_spill is None else bool(allow_spill)
        sess = self.session(
            job="sleek-compare-bwd",
            input_mode=input_mode,
            jobs=2,
            allow_spill=eff_allow_spill,
            require_oracle=False,
            dry_run=dry_run,
            interleaved=interleaved,
            cuda_graph=cuda_graph,
            graph_iters=graph_iters,
        )
        with sess:
            sess.add_attention_bwd(
                v_base, label=b_lbl, target=t_base, dims=dims, bench_dims=bench_dims,
                cta_group=cta_group, nondet_dq=nondet_dq, reps=reps, warmup=warmup, fresh=fresh,
                interleave_group=("compare_bwd" if interleaved else ""),
            )
            sess.add_attention_bwd(
                v_cand, label=c_lbl, target=t_cand, dims=dims, bench_dims=bench_dims,
                cta_group=cta_group, nondet_dq=nondet_dq, reps=reps, warmup=warmup, fresh=fresh,
                interleave_group=("compare_bwd" if interleaved else ""),
            )
            sess.compile_all(jobs=2)
            if sess.artifacts:
                sess.ref_kernel = b_lbl
        base_art, cand_art = sess.artifacts[0], sess.artifacts[1]
        ptx_changed = (base_art.ptx_norm != cand_art.ptx_norm)
        target_label = f"{t_base} vs {t_cand}" if t_base != t_cand else t_base
        if dry_run:
            return {
                "dry_run": True,
                "backend": self.backend_label,
                "target": target_label,
                "ptx_changed": ptx_changed,
                "base": base_art.to_dict(),
                "candidate": cand_art.to_dict(),
                "preflights": [pf.to_dict() for pf in sess.preflights],
                "bundle_bytes": len(sess.bundles[0].archive_bytes) if sess.bundles else 0,
                "estimate": self.estimate(n_kernels=2),
            }
        v = sess.verdicts[0]
        kv_base, kv_cand = v.kernels[0], v.kernels[1]
        speedup = (
            round(kv_base.median_us / kv_cand.median_us, 4)
            if (kv_base.median_us and kv_cand.median_us and kv_cand.median_us > 0)
            else None
        )
        return {
            "dry_run": False,
            "backend": self.backend_label,
            "target": target_label,
            "status": v.status,
            "ptx_changed": ptx_changed,
            "bit_exact": bool(kv_base.digest and kv_base.digest == kv_cand.digest),
            "speedup": speedup,
            "rows": sess.comparison_table(),
            "verdict": v.to_dict(),
        }

    def autotune(
        self,
        prog_or_name: Any,
        *,
        candidates: Any = "auto",
        base_pins: dict[str, Any] | None = None,
        max_candidates: int = 6,
        dims: dict[str, int] | None = None,
        scalars: dict[str, int | float] | None = None,
        reps: int = 30,
        warmup: int = 5,
        seed: int = 17401,
        jobs: int = 4,
        input_mode: str = "oracle",
        allow_spill: bool | None = None,
        dry_run: bool = False,
        fresh: bool = False,
        save: bool = True,
        catalog: str | Path | None = None,
        cuda_graph: bool = True,
        graph_iters: int = 5,
        interleaved: bool = True,
    ):
        """CPU-pruned, single-container schedule autotuning on ``local`` or ``modal:<GPU>``."""
        from .tune import autotune_program

        return autotune_program(
            self,
            prog_or_name,
            candidates=candidates,
            base_pins=base_pins,
            max_candidates=max_candidates,
            dims=dims,
            scalars=scalars,
            reps=reps,
            warmup=warmup,
            seed=seed,
            jobs=jobs,
            input_mode=input_mode,
            allow_spill=allow_spill,
            dry_run=dry_run,
            fresh=fresh,
            save=save,
            tune_cache=self.tune_cache,
            catalog=catalog,
            cuda_graph=cuda_graph,
            graph_iters=graph_iters,
            interleaved=interleaved,
        )

    def autotune_attention_bwd(
        self,
        variant_or_spec: Any,
        *,
        candidates: Any = "auto",
        max_candidates: int = 6,
        dims: dict[str, int] | None = None,
        bench_dims: dict[str, int] | None = None,
        nondet_dq: bool = False,
        reps: int = 30,
        warmup: int = 5,
        seed: int = 17401,
        jobs: int = 4,
        input_mode: str = "oracle",
        allow_spill: bool | None = None,
        dry_run: bool = False,
        fresh: bool = False,
        save: bool = True,
        cuda_graph: bool = True,
        graph_iters: int = 5,
        interleaved: bool = True,
    ):
        """CPU-pruned, single-container 3-kernel ``tcgen05`` attention backward autotuner."""
        from .tune import autotune_attention_bwd

        return autotune_attention_bwd(
            self,
            variant_or_spec,
            candidates=candidates,
            max_candidates=max_candidates,
            dims=dims,
            bench_dims=bench_dims,
            nondet_dq=nondet_dq,
            reps=reps,
            warmup=warmup,
            seed=seed,
            jobs=jobs,
            input_mode=input_mode,
            allow_spill=allow_spill,
            dry_run=dry_run,
            fresh=fresh,
            save=save,
            tune_cache=self.tune_cache,
            cuda_graph=cuda_graph,
            graph_iters=graph_iters,
            interleaved=interleaved,
        )

    def verify_attention_fwd_bwd(
        self,
        variant_or_spec: Any,
        *,
        dims: dict[str, int] | None = None,
        bench_dims: dict[str, int] | None = None,
        block_mask: Any = None,
        bench_block_mask: Any = None,
        doc_id: Any = None,
        bench_doc_id: Any = None,
        key_mask: Any = None,
        bench_key_mask: Any = None,
        head_bias: Any = None,
        score_bias: Any = None,
        bench_score_bias: Any = None,
        cta_group: int | None = None,
        q_stages: int | None = None,
        nondet_dq: bool = False,
        fwd_pins: dict[str, Any] | None = None,
        reps: int = 20,
        warmup: int = 5,
        seed: int = 17401,
        input_mode: str = "oracle",
        dry_run: bool = False,
        fresh: bool = False,
        allow_spill: bool | None = None,
        cuda_graph: bool = True,
        graph_iters: int = 5,
    ) -> dict[str, Any]:
        """Compile, preflight, and execute an end-to-end 4-stage ``fwd -> bwd`` attention pipeline."""
        from .attn_bwd import (
            compile_attention_bwd_aot,
            preflight_attention_bwd,
            prepare_attention_fwd_bwd_bundle_item,
            resolve_attention_variant,
        )

        variant = resolve_attention_variant(variant_or_spec)
        fwd_art = compile_program_aot(
            variant,
            target=self.target,
            pins=fwd_pins,
            cache_dir=self.cache_dir,
            fresh=fresh,
        )
        bwd_art = compile_attention_bwd_aot(
            variant,
            target=self.target,
            cta_group=cta_group,
            q_stages=q_stages,
            nondet_dq=nondet_dq,
            from_thd=(not bool(getattr(variant, "batched", False))),
            cache_dir=self.cache_dir,
            fresh=fresh,
        )
        eff_allow_spill = self.allow_spill if allow_spill is None else bool(allow_spill)
        pf_fwd = preflight_artifact(fwd_art, allow_spill=eff_allow_spill, raise_on_fail=not dry_run)
        pf_bwd = preflight_attention_bwd(bwd_art, allow_spill=eff_allow_spill, raise_on_fail=not dry_run)
        item = prepare_attention_fwd_bwd_bundle_item(
            fwd_art,
            bwd_art,
            variant,
            dims=dims,
            bench_dims=bench_dims,
            block_mask=block_mask,
            bench_block_mask=bench_block_mask,
            doc_id=doc_id,
            bench_doc_id=bench_doc_id,
            key_mask=key_mask,
            bench_key_mask=bench_key_mask,
            head_bias=head_bias,
            score_bias=score_bias,
            bench_score_bias=bench_score_bias,
            reps=reps,
            warmup=warmup,
            seed=seed,
            input_mode=input_mode,
            cuda_graph=cuda_graph,
            graph_iters=graph_iters,
        )
        bundle = build_bundle_from_artifacts(
            [item],
            target=bwd_art.target,
            input_mode=input_mode,
            cuda_graph=cuda_graph,
            graph_iters=graph_iters,
        )
        if dry_run:
            return {
                "dry_run": True,
                "fwd_artifact": fwd_art.to_dict(),
                "bwd_artifact": bwd_art.to_dict(),
                "artifact": bwd_art.to_dict(),
                "preflight": {"ok": bool(pf_fwd.ok and pf_bwd.ok), "fwd": pf_fwd.to_dict(), "bwd": pf_bwd.to_dict()},
                "bundle_id": bundle.bundle_id[:16],
                "bundle_bytes": len(bundle.archive_bytes),
                "estimate": self.estimate(n_kernels=1),
            }
        v = self.run_bundle(bundle, job=f"verify-fwd-bwd:{variant.default_name()}")
        kv = v.kernels[0] if v.kernels else None
        passed = bool(
            v.status == "ok"
            and kv is not None
            and kv.status == "ok"
            and (kv.oracle_pass is True if input_mode == "oracle" else True)
            and kv.all_finite
        )
        return {
            "dry_run": False,
            "passed": passed,
            "backend": self.backend_label,
            "target": bwd_art.target,
            "fwd_artifact": fwd_art.to_dict(),
            "bwd_artifact": bwd_art.to_dict(),
            "preflight": {"ok": bool(pf_fwd.ok and pf_bwd.ok), "fwd": pf_fwd.to_dict(), "bwd": pf_bwd.to_dict()},
            "verdict": v.to_dict(),
        }

    def session(
        self,
        *,
        job: str = "sleek-batch",
        input_mode: str = "oracle",
        ref_kernel: str = "",
        jobs: int = 4,
        allow_spill: bool | None = None,
        require_oracle: bool = False,
        dry_run: bool = False,
        interleaved: bool = False,
        cuda_graph: bool = True,
        graph_iters: int = 5,
    ) -> Session:
        """Open a batched execution session sharing one container across multiple kernels."""
        return Session(
            self,
            job=job,
            input_mode=input_mode,
            ref_kernel=ref_kernel,
            jobs=jobs,
            allow_spill=(self.allow_spill if allow_spill is None else bool(allow_spill)),
            require_oracle=require_oracle,
            dry_run=dry_run,
            interleaved=interleaved,
            cuda_graph=cuda_graph,
            graph_iters=graph_iters,
        )
