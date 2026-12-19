# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU-pruned, single-container Blackwell schedule autotuner for ``sleek.remote``.

Automates schedule decisions (2-CTA clustering, KV ring depth, late-claim CLC, split-K PV release,
L2 tile swizzle, split-QK, and family ``code``-class knobs) while minimizing Modal GPU spend:

  1. **Stage 1 (CPU, $0.00):** Enumerate legal ``code``-class schedule candidates -> deduplicate
     by ``plan.hash()`` -> parallel CPU AOT compile -> run CPU preflight (drop ``STACK > 0`` or
     failed ``fence_lint``) -> deduplicate by ``ptx_norm``.
  2. **Stage 2 (ONE GPU container):** Pack every unique-PTX survivor into a single ``Bundle`` and
     run oracle verification + timing in one container (eliminating inter-container thermal drift
     and paying container cold-boot once).
"""
from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from sleek.dsl._core.paths import sleek_home
from sleek.dsl._core.plan.core import make_plan
from sleek.dsl._verify.autotune_core import (
    canonical_schedule_candidates,
    clone_program_with_pins as _clone_program_with_pins,
    format_pin_recommendation,
)

from .aot_cache import (
    AotArtifact,
    _is_program_obj,
    build_bundle_from_artifacts,
    compile_program_aot,
    default_dims_for,
    default_scalars_for,
    resolve_program,
)
from .preflight import preflight_artifact


def default_tune_cache_dir() -> Path:
    """Default local directory for persisted autotune winning pins (``$SLEEK_HOME/cache/tune/``)."""
    return Path(sleek_home()) / "cache" / "tune"


class TuneCache:
    """Persistent local cache mapping ``(program_core, target, backend, dims)`` to winning schedule pins.

    Opt-in on execution (``use_tuned=True`` / ``--use-tuned``); never mutates committed locks.
    """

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
    ) -> dict[str, Any] | None:
        """Look up saved winning pins matching ``(core_hash, target)`` (preferring exact ``dims``/``backend``)."""
        if not self.root.is_dir():
            return None
        if dims is not None and backend is not None:
            exact = self.lookup(self.make_key(core_hash=core_hash, target=target, backend=backend, dims=dims))
            if exact is not None:
                return exact
        best: dict[str, Any] | None = None
        best_mtime = -1.0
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
            if dims is not None and data.get("dims") != {k: int(v) for k, v in dims.items()}:
                continue
            mt = p.stat().st_mtime
            if mt > best_mtime:
                best_mtime = mt
                best = data
        return best

    def store(self, key: str, record: dict[str, Any]) -> Path:
        import tempfile

        self.root.mkdir(parents=True, exist_ok=True)
        dst = self._entry_path(key)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.root, prefix=f".{key}.", suffix=".tmp", delete=False
            ) as f:
                tmp_path = Path(f.name)
                f.write(json.dumps(record, indent=2, sort_keys=True) + "\n")
            os.replace(tmp_path, dst)
            tmp_path = None
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
        return dst

    def clear(self) -> int:
        if not self.root.is_dir():
            return 0
        removed = 0
        for p in self.root.glob("*.json"):
            p.unlink(missing_ok=True)
            removed += 1
        return removed


def _program_core_hash(prog: Any, target: str) -> str:
    p = _clone_program_with_pins(prog, target, {})
    pl = make_plan(p)
    core = pl.get("program.core")
    return str(core) if core else f"{getattr(prog, 'name', 'prog')}:{pl.numeric_hash()}"


def resolve_tuned_pins(
    prog_or_name: Any,
    *,
    target: str,
    backend: str,
    dims: dict[str, int] | None = None,
    pins: dict[str, Any] | None = None,
    catalog: str | Path | None = None,
    tune_cache: TuneCache | None = None,
) -> dict[str, Any] | None:
    """Look up cached winning schedule pins for ``prog_or_name`` and merge explicit ``pins`` on top."""
    prog, _ = resolve_program(prog_or_name, catalog=catalog, target=target)
    if not _is_program_obj(prog):
        return dict(pins) if pins else None
    r_dims = dict(dims) if dims else default_dims_for(prog)
    tc = tune_cache if tune_cache is not None else TuneCache()
    key = TuneCache.make_key(
        core_hash=_program_core_hash(prog, target),
        target=target,
        backend=backend,
        dims=r_dims,
    )
    hit = tc.lookup(key)
    if hit is None:
        return dict(pins) if pins else None
    merged = dict(hit.get("best_pins") or {})
    if pins:
        merged.update(pins)
    return merged or None


def default_schedule_candidates(
    prog: Any,
    target: str,
    *,
    max_candidates: int = 6,
) -> list[tuple[str, dict[str, Any]]]:
    """Generate legal, ``plan.hash()``-deduplicated ``code``-class schedule candidates on CPU."""
    if isinstance(prog, str):
        prog, _ = resolve_program(prog)
    return canonical_schedule_candidates(prog, target, max_candidates=max_candidates)


@dataclass(frozen=True)
class AutotuneCandidate:
    """One evaluated candidate schedule in an ``AutotuneReport``."""

    label: str
    pins: dict[str, Any]
    plan_hash: str
    ptx_norm: str
    regs: int | None
    stack_bytes: int | None
    median_us: float | None = None
    iqr_us: float | None = None
    ci95_low_us: float | None = None
    ci95_high_us: float | None = None
    timing_mode: str = "direct"
    speedup_vs_default: float | None = None
    oracle_pass: bool | None = None
    bit_exact_vs_default: bool | None = None
    status: str = "pending"
    pruned_reason: str = ""
    digest: str = ""


@dataclass(frozen=True)
class AutotuneReport:
    """Structured result from CPU-pruned, single-container schedule autotuning."""

    program: str
    backend: str
    target: str
    dry_run: bool
    best_label: str
    best_pins: dict[str, Any]
    best_median_us: float | None
    speedup_vs_default: float | None
    candidates: tuple[AutotuneCandidate, ...]
    pruned: tuple[AutotuneCandidate, ...] = ()
    bundle_bytes: int = 0
    estimate: dict[str, Any] = field(default_factory=dict)
    saved_cache_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "program": self.program,
            "backend": self.backend,
            "target": self.target,
            "dry_run": self.dry_run,
            "best_label": self.best_label,
            "best_pins": dict(self.best_pins),
            "best_median_us": self.best_median_us,
            "speedup_vs_default": self.speedup_vs_default,
            "bundle_bytes": self.bundle_bytes,
            "estimate": dict(self.estimate),
            "saved_cache_path": self.saved_cache_path,
            "candidates": [asdict(c) for c in self.candidates],
            "pruned": [asdict(c) for c in self.pruned],
        }

    def export_pin_recommendation(self, *, catalog: str | None = None) -> dict[str, Any]:
        """Emit an explicit pin snippet + lock-refresh command (never mutates committed locks)."""
        best = next((c for c in self.candidates if c.label == self.best_label), None)
        return format_pin_recommendation(
            program=self.program,
            target=self.target,
            card=self.backend,
            best_pins=self.best_pins,
            median_us=self.best_median_us,
            ci95_low_us=(best.ci95_low_us if best else None),
            ci95_high_us=(best.ci95_high_us if best else None),
            catalog=catalog,
            report_dict=self.to_dict(),
        )

    def format_table(self) -> str:
        hdr = (
            f"[tune{' dry-run' if self.dry_run else ''}] {self.program} on {self.backend} ({self.target}): "
            f"evaluated={len(self.candidates)}, pruned_on_cpu={len(self.pruned)}"
        )
        lines = [hdr]
        if not self.dry_run and self.best_label:
            spd = f"{self.speedup_vs_default:.3f}x" if self.speedup_vs_default else "1.000x"
            med = f"{self.best_median_us:.2f} us" if self.best_median_us is not None else "n/a"
            saved_s = " [saved to TuneCache; reuse with --use-tuned]" if self.saved_cache_path else ""
            lines.append(f"  WINNER: {self.best_label} ({med}, {spd} vs default) pins={self.best_pins}{saved_s}")
        elif self.dry_run and self.estimate:
            lines.append(
                f"  bundle={self.bundle_bytes / 1024:.1f} KiB, "
                f"typical~${self.estimate.get('typical_est_usd', 0.0):.4f} (1 container)"
            )
        for c in self.candidates:
            med = f"{c.median_us:8.2f} us" if c.median_us is not None else "     n/a   "
            ci_s = (
                f" [{c.ci95_low_us:6.2f},{c.ci95_high_us:6.2f}]"
                if (c.ci95_low_us is not None and c.ci95_high_us is not None)
                else ""
            )
            spd = f"{c.speedup_vs_default:6.3f}x" if c.speedup_vs_default is not None else "   n/a "
            reg_s = str(c.regs) if c.regs is not None else "?"
            stk_s = f"{c.stack_bytes}B" if c.stack_bytes is not None else "?"
            check_s = (
                f"oracle={c.oracle_pass}"
                if c.oracle_pass is not None
                else (f"bit_eq={c.bit_exact_vs_default}" if c.bit_exact_vs_default is not None else f"status={c.status}")
            )
            lines.append(
                f"  {c.label:<18s} {med}{ci_s} ({spd}) REG={reg_s:<3s} STACK={stk_s:<4s} "
                f"{check_s:<13s} ptx={c.ptx_norm[:12]} pins={c.pins}"
            )
        for p in self.pruned:
            lines.append(f"  [pruned CPU $0.00] {p.label:<18s}: {p.pruned_reason}")
        return "\n".join(lines)


def autotune_program(
    executor: Any,
    prog_or_name: Any,
    *,
    candidates: str | list[tuple[str, dict[str, Any]]] | list[dict[str, Any]] = "auto",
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
    tune_cache: TuneCache | None = None,
    catalog: str | Path | None = None,
    cuda_graph: bool = True,
    graph_iters: int = 5,
    interleaved: bool = True,
) -> AutotuneReport:
    """CPU-pruned, single-container schedule autotuning for any Sleek ``Program`` or ``AttentionVariant``."""
    prog, _ = resolve_program(prog_or_name, catalog=catalog, target=executor.target)
    if not _is_program_obj(prog):
        raise TypeError("autotune_program requires a Sleek Program, AttentionVariant, catalog name, or file.py")
    if base_pins:
        prog = _clone_program_with_pins(prog, executor.target, base_pins)

    # 1. Enumerate candidate pins on CPU
    if candidates == "auto":
        cand_list = default_schedule_candidates(prog, executor.target, max_candidates=max_candidates)
    else:
        cand_list = []
        for idx, item in enumerate(candidates):
            if isinstance(item, tuple) and len(item) == 2:
                cand_list.append((str(item[0]), dict(item[1])))
            elif isinstance(item, dict):
                cand_list.append((f"cand_{idx}", dict(item)))
            else:
                raise TypeError(f"Expected (label, pins_dict) or pins_dict, got {item!r}")
        cand_list = cand_list[:max_candidates]

    # 2. Parallel CPU AOT compile across all candidates
    def _compile_cand(pair: tuple[str, dict[str, Any]]) -> tuple[str, dict[str, Any], Any, AotArtifact | None, str]:
        label, pins = pair
        try:
            p_cand = _clone_program_with_pins(prog, executor.target, pins)
            art = compile_program_aot(
                p_cand,
                target=executor.target,
                cache_dir=executor.cache_dir,
                fresh=fresh,
                catalog=catalog,
            )
            return (label, pins, p_cand, art, "")
        except Exception as exc:
            first_line = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
            return (label, pins, None, None, f"compile/plan error: {first_line}")

    n_workers = min(max(1, int(jobs)), max(1, len(cand_list)))
    if n_workers == 1 or len(cand_list) <= 1:
        compiled = [_compile_cand(c) for c in cand_list]
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            compiled = list(pool.map(_compile_cand, cand_list))

    # 3. CPU preflight + PTX deduplication (zero GPU spend for spills, racy PTX, or duplicate PTX!)
    eff_allow_spill = executor.allow_spill if allow_spill is None else bool(allow_spill)
    survivors: list[tuple[str, dict[str, Any], Any, AotArtifact]] = []
    pruned: list[AutotuneCandidate] = []
    seen_ptx: dict[str, str] = {}

    for label, pins, p_cand, art, err in compiled:
        if art is None:
            pruned.append(AutotuneCandidate(label, pins, "", "", None, None, status="pruned", pruned_reason=err))
            continue
        pf = preflight_artifact(
            art,
            allow_spill=eff_allow_spill,
            require_oracle=False,
            has_oracle=True,
            raise_on_fail=False,
        )
        if not pf.ok:
            pruned.append(
                AutotuneCandidate(
                    label, pins, art.plan_hash[:16], art.ptx_norm[:16], pf.regs, pf.stack_bytes,
                    status="pruned", pruned_reason="; ".join(pf.errors),
                )
            )
            continue
        if art.ptx_norm and art.ptx_norm in seen_ptx:
            pruned.append(
                AutotuneCandidate(
                    label, pins, art.plan_hash[:16], art.ptx_norm[:16], pf.regs, pf.stack_bytes,
                    status="pruned", pruned_reason=f"identical PTX to {seen_ptx[art.ptx_norm]!r}",
                )
            )
            continue
        if art.ptx_norm:
            seen_ptx[art.ptx_norm] = label
        survivors.append((label, pins, p_cand, art))

    if not survivors:
        return AutotuneReport(
            program=prog.name,
            backend=executor.backend_label,
            target=executor.target,
            dry_run=dry_run,
            best_label="",
            best_pins={},
            best_median_us=None,
            speedup_vs_default=None,
            candidates=(),
            pruned=tuple(pruned),
            estimate=executor.estimate(n_kernels=0),
        )

    # 4. Pack ALL unique-PTX survivors into ONE Bundle
    items: list[dict[str, Any]] = []
    for label, _pins, p_cand, art in survivors:
        manifest = art.load_manifest()
        r_dims = dict(dims) if dims else default_dims_for(p_cand, manifest=manifest)
        r_scalars = default_scalars_for(art.name, r_dims, manifest=manifest)
        if getattr(prog_or_name, "window", 0) and "window" in r_scalars:
            r_scalars["window"] = int(prog_or_name.window)
        if scalars:
            r_scalars.update(scalars)
        items.append({
            "label": label,
            "artifact": art,
            "program": p_cand,
            "dims": r_dims,
            "scalars": r_scalars or None,
            "reps": int(reps),
            "warmup": int(warmup),
            "seed": int(seed),
            "cuda_graph": bool(cuda_graph),
            "graph_iters": int(graph_iters),
            "interleave_group": "tune" if interleaved else "",
        })

    bundle = build_bundle_from_artifacts(
        items,
        target=executor.target,
        input_mode=input_mode,
        ref_kernel=survivors[0][0],
        interleaved=bool(interleaved),
        cuda_graph=bool(cuda_graph),
        graph_iters=int(graph_iters),
    )
    est = executor.estimate(n_kernels=len(survivors))

    if dry_run:
        dry_cands = tuple(
            AutotuneCandidate(
                label=label,
                pins=pins,
                plan_hash=art.plan_hash[:16],
                ptx_norm=art.ptx_norm[:16],
                regs=art.regs,
                stack_bytes=art.stack_bytes,
                status="dry_run",
            )
            for label, pins, _p, art in survivors
        )
        return AutotuneReport(
            program=prog.name,
            backend=executor.backend_label,
            target=executor.target,
            dry_run=True,
            best_label="",
            best_pins={},
            best_median_us=None,
            speedup_vs_default=None,
            candidates=dry_cands,
            pruned=tuple(pruned),
            bundle_bytes=len(bundle.archive_bytes),
            estimate=est,
        )

    # 5. Execute ALL survivors inside ONE container (apples-to-apples timing, 1x cold boot!)
    verdict = executor.run_bundle(bundle, job=f"tune:{prog.name}")
    ref_us = verdict.kernels[0].median_us if (verdict.kernels and verdict.kernels[0].median_us) else None
    ref_digest = verdict.kernels[0].digest if verdict.kernels else ""
    eval_cands: list[AutotuneCandidate] = []
    for (label, pins, _p, art), kv in zip(survivors, verdict.kernels, strict=True):
        spd = round(ref_us / kv.median_us, 4) if (ref_us and kv.median_us and kv.median_us > 0) else None
        bit_eq = (kv.digest == ref_digest) if (ref_digest and kv.digest) else None
        eval_cands.append(
            AutotuneCandidate(
                label=label,
                pins=pins,
                plan_hash=art.plan_hash[:16],
                ptx_norm=art.ptx_norm[:16],
                regs=kv.regs or art.regs,
                stack_bytes=kv.lmem_bytes if kv.lmem_bytes else art.stack_bytes,
                median_us=kv.median_us,
                iqr_us=kv.iqr_us,
                ci95_low_us=kv.ci95_low_us,
                ci95_high_us=kv.ci95_high_us,
                timing_mode=kv.timing_mode,
                speedup_vs_default=spd,
                oracle_pass=kv.oracle_pass if kv.oracle_checked else None,
                bit_exact_vs_default=bit_eq,
                status=kv.status,
                digest=kv.digest[:16],
            )
        )

    valid = [
        c for c in eval_cands
        if c.status == "ok" and (c.oracle_pass is None or c.oracle_pass) and c.median_us is not None
    ]
    winner = min(valid, key=lambda c: float(c.median_us or 1e18)) if valid else eval_cands[0]
    saved_path = ""
    if save and valid:
        tc = tune_cache if tune_cache is not None else getattr(executor, "tune_cache", None) or TuneCache()
        first_dims = items[0]["dims"] if items else (dict(dims) if dims else {})
        tkey = TuneCache.make_key(
            core_hash=_program_core_hash(prog, executor.target),
            target=executor.target,
            backend=executor.backend_label,
            dims=first_dims,
        )
        p_saved = tc.store(
            tkey,
            {
                "program": prog.name,
                "target": executor.target,
                "backend": executor.backend_label,
                "dims": first_dims,
                "best_label": winner.label,
                "best_pins": dict(winner.pins),
                "best_median_us": winner.median_us,
                "speedup_vs_default": winner.speedup_vs_default,
                "plan_hash": winner.plan_hash,
                "ptx_norm": winner.ptx_norm,
            },
        )
        saved_path = str(p_saved)
    return AutotuneReport(
        program=prog.name,
        backend=executor.backend_label,
        target=executor.target,
        dry_run=False,
        best_label=winner.label,
        best_pins=dict(winner.pins),
        best_median_us=winner.median_us,
        speedup_vs_default=winner.speedup_vs_default,
        candidates=tuple(eval_cands),
        pruned=tuple(pruned),
        bundle_bytes=len(bundle.archive_bytes),
        estimate=est,
        saved_cache_path=saved_path,
    )


def autotune_attention_bwd(
    executor: Any,
    variant_or_spec: Any,
    *,
    candidates: str | list[tuple[str, dict[str, Any]]] | list[dict[str, Any]] = "auto",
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
    tune_cache: TuneCache | None = None,
    cuda_graph: bool = True,
    graph_iters: int = 5,
    interleaved: bool = True,
) -> AutotuneReport:
    """CPU-pruned, single-container 3-kernel ``tcgen05`` attention backward autotuner."""
    from sleek.dsl.schedule import default_attention_bwd_candidates

    from .attn_bwd import (
        AttnBwdArtifact,
        compile_attention_bwd_aot,
        default_bwd_dims,
        preflight_attention_bwd,
        prepare_attention_bwd_bundle_item,
        resolve_attention_variant,
    )

    variant = resolve_attention_variant(variant_or_spec)
    v_name = f"{variant.default_name()}_bwd"
    r_dims = default_bwd_dims(variant, dims)
    t_dims = default_bwd_dims(variant, bench_dims) if bench_dims else dict(r_dims)

    if candidates == "auto":
        cand_list = default_attention_bwd_candidates(
            head_dim=variant.head_dim,
            target=executor.target,
            nondet_dq=nondet_dq,
            causal=variant.causal,
            max_candidates=max_candidates,
        )
    else:
        cand_list = []
        for idx, item in enumerate(candidates):
            if isinstance(item, tuple) and len(item) == 2:
                cand_list.append((str(item[0]), dict(item[1])))
            elif isinstance(item, dict):
                cand_list.append((f"cand_{idx}", dict(item)))
            else:
                raise TypeError(f"Expected (label, cfg_dict) or cfg_dict, got {item!r}")
        cand_list = cand_list[:max_candidates]

    def _compile_bwd_cand(pair: tuple[str, dict[str, Any]]) -> tuple[str, dict[str, Any], AttnBwdArtifact | None, str]:
        label, cfg = pair
        try:
            art = compile_attention_bwd_aot(
                variant,
                target=executor.target,
                cta_group=cfg.get("cta_group"),
                q_stages=cfg.get("q_stages"),
                nondet_dq=bool(cfg.get("nondet_dq", nondet_dq)),
                use_spt=cfg.get("use_spt"),
                pack_factor=int(cfg.get("pack_factor", 0)),
                cache_dir=executor.cache_dir,
                fresh=fresh,
                jobs=1,
            )
            return (label, cfg, art, "")
        except Exception as exc:
            first_line = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
            return (label, cfg, None, f"compile/schedule error: {first_line}")

    n_workers = min(max(1, int(jobs)), max(1, len(cand_list)))
    if n_workers == 1 or len(cand_list) <= 1:
        compiled = [_compile_bwd_cand(c) for c in cand_list]
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            compiled = list(pool.map(_compile_bwd_cand, cand_list))

    eff_allow_spill = executor.allow_spill if allow_spill is None else bool(allow_spill)
    survivors: list[tuple[str, dict[str, Any], AttnBwdArtifact]] = []
    pruned: list[AutotuneCandidate] = []
    seen_ptx: dict[str, str] = {}

    for label, cfg, art, err in compiled:
        if art is None:
            pruned.append(AutotuneCandidate(label, cfg, "", "", None, None, status="pruned", pruned_reason=err))
            continue
        pf = preflight_attention_bwd(art, allow_spill=eff_allow_spill, raise_on_fail=False)
        if not pf.ok:
            pruned.append(
                AutotuneCandidate(
                    label, cfg, art.plan_hash, art.ptx_norm, art.regs, art.stack_bytes,
                    status="pruned", pruned_reason="; ".join(pf.errors),
                )
            )
            continue
        if art.ptx_norm and art.ptx_norm in seen_ptx:
            pruned.append(
                AutotuneCandidate(
                    label, cfg, art.plan_hash, art.ptx_norm, art.regs, art.stack_bytes,
                    status="deduped", pruned_reason=f"identical main_bwd PTX to {seen_ptx[art.ptx_norm]!r}",
                )
            )
            continue
        if art.ptx_norm:
            seen_ptx[art.ptx_norm] = label
        survivors.append((label, cfg, art))

    if not survivors:
        return AutotuneReport(
            program=v_name,
            backend=executor.backend_label,
            target=executor.target,
            dry_run=dry_run,
            best_label="",
            best_pins={},
            best_median_us=None,
            speedup_vs_default=None,
            candidates=(),
            pruned=tuple(pruned),
            bundle_bytes=0,
            estimate=executor.estimate(n_kernels=0),
        )

    items: list[dict[str, Any]] = []
    ig_tag = "tune_bwd" if (interleaved and len(survivors) >= 2) else ""
    for label, _cfg, art in survivors:
        items.append(
            prepare_attention_bwd_bundle_item(
                art,
                variant,
                label=label,
                dims=r_dims,
                bench_dims=bench_dims,
                reps=reps,
                warmup=warmup,
                seed=seed,
                input_mode=input_mode,
                interleave_group=ig_tag,
                cuda_graph=cuda_graph,
                graph_iters=graph_iters,
            )
        )

    bundle = build_bundle_from_artifacts(
        items,
        target=executor.target,
        input_mode=input_mode,
        ref_kernel=survivors[0][0],
        cuda_graph=cuda_graph,
        graph_iters=graph_iters,
    )
    est = executor.estimate(n_kernels=len(survivors))

    if dry_run:
        dry_cands = tuple(
            AutotuneCandidate(lbl, cfg, art.plan_hash, art.ptx_norm, art.regs, art.stack_bytes, status="ready")
            for lbl, cfg, art in survivors
        )
        return AutotuneReport(
            program=v_name,
            backend=executor.backend_label,
            target=executor.target,
            dry_run=True,
            best_label=survivors[0][0],
            best_pins=dict(survivors[0][1]),
            best_median_us=None,
            speedup_vs_default=None,
            candidates=dry_cands,
            pruned=tuple(pruned),
            bundle_bytes=len(bundle.archive_bytes),
            estimate=est,
        )

    verdict = executor.run_bundle(bundle, job=f"tune-bwd:{v_name}")
    kv_by_name = {kv.name: kv for kv in verdict.kernels}
    def_kv = kv_by_name.get(survivors[0][0])
    def_med = def_kv.median_us if (def_kv and def_kv.median_us and def_kv.median_us > 0) else None
    def_dig = def_kv.digest if def_kv else ""

    eval_cands: list[AutotuneCandidate] = []
    for label, cfg, art in survivors:
        kv = kv_by_name.get(label)
        if kv is None:
            eval_cands.append(
                AutotuneCandidate(label, cfg, art.plan_hash, art.ptx_norm, art.regs, art.stack_bytes, status="missing")
            )
            continue
        spd = round(def_med / kv.median_us, 4) if (def_med and kv.median_us and kv.median_us > 0) else None
        bit_eq = (kv.digest == def_dig) if (def_dig and kv.digest) else None
        eval_cands.append(
            AutotuneCandidate(
                label=label,
                pins=dict(cfg),
                plan_hash=art.plan_hash,
                ptx_norm=art.ptx_norm,
                regs=kv.regs or art.regs,
                stack_bytes=kv.lmem_bytes if kv.lmem_bytes is not None else art.stack_bytes,
                median_us=kv.median_us,
                ci95_low_us=kv.ci95_low_us,
                ci95_high_us=kv.ci95_high_us,
                speedup_vs_default=spd,
                oracle_pass=kv.oracle_pass if kv.oracle_checked else None,
                bit_exact_vs_default=bit_eq,
                status=kv.status,
                digest=kv.digest[:16],
            )
        )

    valid = [
        c for c in eval_cands
        if c.status == "ok" and (c.oracle_pass is None or c.oracle_pass) and c.median_us is not None
    ]
    winner = min(valid, key=lambda c: float(c.median_us or 1e18)) if valid else eval_cands[0]
    saved_path = ""
    if save and valid:
        tc = tune_cache if tune_cache is not None else getattr(executor, "tune_cache", None) or TuneCache()
        tkey = TuneCache.make_key(
            core_hash=f"attn_bwd:{variant.default_name()}:D{variant.head_dim}:nondet{int(nondet_dq)}",
            target=executor.target,
            backend=executor.backend_label,
            dims=t_dims,
        )
        p_saved = tc.store(
            tkey,
            {
                "program": v_name,
                "target": executor.target,
                "backend": executor.backend_label,
                "dims": t_dims,
                "best_label": winner.label,
                "best_pins": dict(winner.pins),
                "best_median_us": winner.median_us,
                "speedup_vs_default": winner.speedup_vs_default,
                "plan_hash": winner.plan_hash,
                "ptx_norm": winner.ptx_norm,
            },
        )
        saved_path = str(p_saved)
    return AutotuneReport(
        program=v_name,
        backend=executor.backend_label,
        target=executor.target,
        dry_run=False,
        best_label=winner.label,
        best_pins=dict(winner.pins),
        best_median_us=winner.median_us,
        speedup_vs_default=winner.speedup_vs_default,
        candidates=tuple(eval_cands),
        pruned=tuple(pruned),
        bundle_bytes=len(bundle.archive_bytes),
        estimate=est,
        saved_cache_path=saved_path,
    )


__all__ = [
    "AutotuneCandidate",
    "AutotuneReport",
    "TuneCache",
    "autotune_attention_bwd",
    "autotune_program",
    "default_schedule_candidates",
    "default_tune_cache_dir",
    "resolve_tuned_pins",
]
