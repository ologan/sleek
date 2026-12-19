# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Torch-free, lock-safe auto-tuner for Sleek DSL programs (GEMM, grouped GEMM, and free families).

Pipeline:
  1. Static filter via ``make_plan`` + ``artefacts(..., check_lock=False)`` (runs ``WarpSpec.verify()``
     and deduplicates by ``plan.hash()``).
  2. Parallel compilation via ``compile_batch`` + ``fence_lint`` + cubin register/spill audit via
     ``libcuda.so.1`` (``cuKernelGetAttribute``).
  3. Correctness verification with configurable tolerance (supporting both bitwise equality and
     floating-point tolerance so summation-order tunables are not wrongly pruned).
  4. Interleaved CUDA-graphed timing with optional ``context_fn`` (e.g. L2 flush) and bootstrap 95% CI.
  5. Explicit pin + evidence + lock-refresh export (never silently mutates or bypasses committed locks).

CLI:
    python -m sleek.autotune --program <name> [--catalog <path>] [--shape 512,512,512] [--dry-run]
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import hashlib
import inspect
import json
import os
import shutil
import statistics
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from sleek.dsl._core.base import default_card_for
from sleek.dsl._core.paths import source_hash
from sleek.dsl._core.plan.core import make_plan
from sleek.dsl._verify.autotune_core import (
    bootstrap_ci95,
    canonical_schedule_candidates,
    format_pin_recommendation,
)

__all__ = [
    "TuneResult",
    "TuneReport",
    "bootstrap_ci95",
    "filter_legal_candidates",
    "inspect_cubin_attrs",
    "default_candidates",
    "tune",
    "export_pin_recommendation",
]

_RT_LIBS: list[Any] = []
_CU_LIB: Any = None


def _cuda_driver():
    global _CU_LIB
    if _CU_LIB is None:
        _CU_LIB = ctypes.CDLL("libcuda.so.1")
        _CU_LIB.cuInit(0)
    return _CU_LIB


def driver_version() -> str:
    """Return CUDA driver version string (e.g. '13.2' or 'unknown' on CPU-only hosts)."""
    try:
        cu = _cuda_driver()
        ver = ctypes.c_int(0)
        if cu.cuDriverGetVersion(ctypes.byref(ver)) == 0 and ver.value > 0:
            return f"{ver.value // 1000}.{(ver.value % 1000) // 10}"
    except Exception:
        pass
    return "unknown"


@dataclass(frozen=True)
class TuneResult:
    label: str
    pins: dict[str, Any]
    plan_hash: str
    program_hash: str
    target: str
    card: str
    compile_s: float
    lint: str
    regs: int
    lmem_bytes: int
    smem_bytes: int
    correct: bool
    max_abs_err: float
    digest: str
    median_us: float | None
    ci95_low_us: float | None
    ci95_high_us: float | None
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error and self.correct and self.median_us is not None


@dataclass(frozen=True)
class TuneReport:
    program: str
    target: str
    card: str
    driver: str
    dsl_version: str
    source_hash: str
    shape: tuple[int, ...]
    results: tuple[TuneResult, ...]

    def best(self) -> TuneResult | None:
        valid = [r for r in self.results if r.ok]
        return min(valid, key=lambda r: r.median_us) if valid else None

    def baseline(self) -> TuneResult | None:
        for r in self.results:
            if not r.pins:
                return r
        return self.results[0] if self.results else None

    def speedup_vs_baseline(self) -> float | None:
        b, w = self.baseline(), self.best()
        if b and w and b.ok and w.ok and w.median_us and w.median_us > 0:
            return round(b.median_us / w.median_us, 4)
        return None

    def to_dict(self) -> dict[str, Any]:
        best = self.best()
        return {
            "schema": "sleek.autotune.v1",
            "key": {
                "program": self.program,
                "target": self.target,
                "card": self.card,
                "driver": self.driver,
                "dsl_version": self.dsl_version,
                "source_hash": self.source_hash,
                "shape": list(self.shape),
            },
            "best": asdict(best) if best else None,
            "speedup_vs_baseline": self.speedup_vs_baseline(),
            "results": [asdict(r) for r in self.results],
        }


def default_candidates(prog) -> list[tuple[str, dict[str, Any]]]:
    """Generate family-appropriate legal pin candidates via ``sleek.dsl._verify.autotune_core``."""
    return canonical_schedule_candidates(prog, getattr(prog, "target", None), max_candidates=16)


def filter_legal_candidates(
    prog_builder: Callable[[], Any],
    candidates: list[tuple[str, dict[str, Any]]],
) -> list[tuple[str, dict[str, Any], str, str]]:
    """Pure-Python pre-filter: keep unique legal candidates passing ``make_plan`` + ``WarpSpec.verify()``."""
    from .dsl._verify.autotune import filter_legal_candidates as _filter
    return _filter(prog_builder, candidates, include_program_hash=True)


def inspect_cubin_attrs(so_path: str, header_text: str) -> tuple[int, int, int]:
    """Return ``(max_regs, max_lmem_bytes, max_smem_bytes)`` across all kernels in ``so_path`` via ``libcuda.so.1``."""
    from .dsl._verify.autotune import inspect_cubin_attrs as _inspect
    from .kernels import _runtime_libraries
    return _inspect(so_path, header_text, runtime_libs=tuple(_runtime_libraries()))


def _alloc_sleek_inputs(manifest: dict[str, Any], dims: dict[str, int], seed: int = 777) -> dict[str, Any]:
    """Allocate torch-free deterministic ``sleek.Tensor`` arguments from a Sleek manifest."""
    import sleek

    rng = np.random.default_rng(seed)
    dt_map = {
        "float32": (sleek.float32, np.float32),
        "bfloat16": (sleek.bfloat16, np.float32),
        "float16": (sleek.float16, np.float16),
        "int32": (sleek.int32, np.int32),
        "uint32": (sleek.uint32, np.uint32),
        "int64": (sleek.int64, np.int64),
        "uint16": (sleek.uint16, np.uint16),
        "uint8": (sleek.uint8, np.uint8),
        "float8_e4m3fn": (sleek.uint8, np.uint8),
        "float8_e5m2": (sleek.uint8, np.uint8),
        "float8_e8m0fnu": (sleek.uint8, np.uint8),
    }
    tensors: dict[str, Any] = {}
    for a in manifest["arguments"]:
        name = a["name"]
        kind = a["kind"]
        if kind == "number":
            tensors[name] = 1 if a["dtype"] in ("int32", "uint32", "int64") else 1.0
            continue
        sdt, ndt = dt_map[a["dtype"]]
        if kind in ("scalar", "device_scalar"):
            arr = np.zeros((1,), dtype=ndt)
        elif kind == "scales":
            # Conservative 1-D scale buffer size
            m = dims.get("M", dims.get("R", 128))
            k = dims.get("K", dims.get("C", 128))
            arr = np.full(((m + 127) // 128 * 128 * max(4, (k + 31) // 32),), 127, dtype=np.uint8)
        else:
            shape = tuple(int(dims[d]) for d in a["dims"])
            if a.get("batch"):
                shape = (int(dims[a["batch"]]),) + shape
            if a.get("role") == "input":
                if ndt in (np.float32, np.float16):
                    arr = (rng.standard_normal(shape) * 0.25).astype(ndt)
                elif ndt == np.uint8:
                    arr = rng.integers(0, 64, size=shape, dtype=np.uint8)
                else:
                    arr = rng.integers(0, 100, size=shape, dtype=ndt)
            else:
                arr = np.zeros(shape, dtype=ndt)
        t = sleek.from_numpy(arr).to("cuda")
        if a["dtype"] == "bfloat16":
            t = t.to(sleek.bfloat16)
        tensors[name] = t
    return tensors


def _outputs_to_f32_and_digest(manifest: dict[str, Any], tensors: dict[str, Any]) -> tuple[dict[str, np.ndarray], str]:
    import sleek

    h = hashlib.sha256()
    arrays: dict[str, np.ndarray] = {}
    for a in manifest["arguments"]:
        if a.get("role") in ("input", "scalar_in") or a["kind"] == "number":
            continue
        t = tensors[a["name"]].cpu()
        raw = t.to(sleek.float32).numpy() if t.dtype.name == "bfloat16" else t.numpy()
        arrays[a["name"]] = raw.astype(np.float32, copy=False)
        h.update(a["name"].encode())
        h.update(np.ascontiguousarray(raw).tobytes())
    return arrays, h.hexdigest()[:16]


def tune(
    prog_builder: Callable[[], Any],
    dims: dict[str, int],
    *,
    candidates: list[tuple[str, dict[str, Any]]] | None = None,
    jobs: int = 6,
    reps: int = 30,
    warmup: int = 8,
    graph_iters: int = 5,
    tol: tuple[float, float] | None = (1e-3, 1e-3),
    context_fn: Callable[[], None] | None = None,
    dry_run: bool = False,
) -> TuneReport:
    """Tune any Sleek program (torch-free) using interleaved CUDA-graphed timing and bootstrap 95% CI.

    ``tol=None`` enforces exact bitwise equality with the default candidate; ``tol=(rtol, atol)``
    permits floating-point summation-order differences within ``atol + rtol * |ref|``.
    """
    from importlib.metadata import version

    base_prog = prog_builder()
    base_plan = make_plan(base_prog)
    pdict = {n: f.value for n, f in base_plan.fields}
    target = base_plan["target"]
    card = pdict.get("card", default_card_for(target))
    dsl_ver = version("nvidia-cutlass-dsl")
    sh = source_hash()
    shape_tuple = tuple(int(dims[k]) for k in sorted(dims))

    if candidates is None:
        candidates = default_candidates(base_prog)
    legal = filter_legal_candidates(prog_builder, candidates)
    if dry_run or not legal:
        res = tuple(
            TuneResult(label, pins, ph, pcore, target, card, 0.0, "dry-run", 0, 0, 0, True, 0.0, "", None, None, None)
            for label, pins, ph, pcore in legal
        )
        return TuneReport(base_prog.name, target, card, driver_version(), dsl_ver, sh, shape_tuple, res)

    import sleek

    from .dsl._device import compile as dcomp
    from .dsl._tools import fence_lint as fl
    from .hosted import Kernel, _CObject

    work = tempfile.mkdtemp(prefix=f"sleek-autotune-{base_prog.name}-")
    try:
        src_file = inspect.getsourcefile(prog_builder)
        cat_path = os.path.join(work, "tune_cat.py")
        if src_file and os.path.exists(src_file):
            loader_lines = [
                "import importlib.util",
                f"_sp = importlib.util.spec_from_file_location('_tune_src', {src_file!r})",
                "MOD = importlib.util.module_from_spec(_sp)",
                "_sp.loader.exec_module(MOD)",
            ]
        else:
            loader_lines = ["import importlib", f"MOD = importlib.import_module({prog_builder.__module__!r})"]
        pname = base_prog.name
        lines = loader_lines + [
            f"FN = MOD.PROGRAMS[{pname!r}] if hasattr(MOD, 'PROGRAMS') and {pname!r} in MOD.PROGRAMS else getattr(MOD, {prog_builder.__name__!r})",
            f"SPECS = {dict((f'c{i}', pins) for i, (_, pins, _, _) in enumerate(legal))!r}",
            "def _mk(k):",
            "    def _b():",
            "        p = FN()",
            "        p.name = f'{p.name}_{k}'",
            "        if SPECS[k]:",
            "            p.pin(SPECS[k], f'autotune {k}')",
            "        return p",
            "    return _b",
            "PROGRAMS = {f'{FN().name}_{k}': _mk(k) for k in SPECS}",
            "def program(name, form=None): return PROGRAMS[name]()",
            "def names(): return sorted(PROGRAMS)",
        ]
        Path(cat_path).write_text("\n".join(lines) + "\n")

        tasks = []
        cnames = []
        for i, (label, pins, ph, pcore) in enumerate(legal):
            cname = f"{base_prog.name}_c{i}"
            cnames.append((cname, label, pins, ph, pcore))
            tasks.append((cname, cat_path, cname, work, False, False, False))
        fails = dict(dcomp.compile_batch(tasks, jobs=min(jobs, len(tasks))))

        cc = shutil.which(os.environ.get("CC") or "cc") or "cc"
        compiled: list[dict[str, Any]] = []
        failed_results: dict[str, TuneResult] = {}

        for cname, label, pins, ph, pcore in cnames:
            if cname in fails:
                failed_results[cname] = TuneResult(
                    label, pins, ph, pcore, target, card, 0.0, "fail", 0, 0, 0, False, float("inf"), "", None, None, None, "; ".join(fails[cname])
                )
                continue
            meta = json.loads(Path(work, cname + ".meta.json").read_text())
            from .dsl._device import manifest as _dman
            cand_prog = prog_builder()
            cand_prog.name = cname
            if pins:
                cand_prog.pin(pins, f"autotune {label}")
            manifest = _dman.describe(cand_prog, meta)
            ptxs = sorted(glob.glob(os.path.join(work, cname + ".ptx", "*.ptx")))
            ptx_txt = Path(ptxs[0]).read_text() if ptxs else ""
            lint = fl.verdict(fl.lint_text(ptx_txt)) if ptx_txt else "vacuous"
            if lint == "fail":
                failed_results[cname] = TuneResult(
                    label, pins, ph, pcore, target, card, meta["seconds"], lint, 0, 0, 0, False, float("inf"), "", None, None, None, "fence_lint=fail"
                )
                continue
            obj = os.path.join(work, meta["obj"])
            hdr = Path(work, meta["header"]).read_text()
            so = os.path.join(work, cname + ".so")
            subprocess.run([cc, "-shared", "-o", so, obj], check=True, capture_output=True)
            regs, lmem, smem = inspect_cubin_attrs(so, hdr)
            cobj = _CObject(so, hdr)
            kern = Kernel.__new__(Kernel)
            kern.name = cname
            kern.manifest = manifest
            kern._obj = cobj
            kern._raster = any(a["name"] == "raster_m" for a in manifest.get("launch_arguments", ()))
            kern._mac = any(a["name"] == "max_active_clusters" for a in manifest.get("launch_arguments", ()))
            compiled.append({
                "cname": cname, "label": label, "pins": pins, "ph": ph, "pcore": pcore,
                "compile_s": float(meta["seconds"]), "lint": lint, "regs": regs, "lmem": lmem, "smem": smem,
                "manifest": manifest, "kern": kern,
            })

        # Verify correctness & build CUDA graphs for all surviving candidates
        ref_arrays: dict[str, np.ndarray] | None = None
        ref_digest: str | None = None
        ready: list[dict[str, Any]] = []
        for entry in compiled:
            tensors = _alloc_sleek_inputs(entry["manifest"], dims, seed=777)
            run = entry["kern"].prepare(**tensors)
            run()
            sleek.cuda.synchronize()
            arrs, dig = _outputs_to_f32_and_digest(entry["manifest"], tensors)
            if ref_arrays is None:
                ref_arrays, ref_digest = arrs, dig
                correct, max_err = True, 0.0
            else:
                max_err = max((float(np.max(np.abs(arrs[k] - ref_arrays[k]))) for k in arrs), default=0.0)
                if tol is None:
                    correct = (dig == ref_digest)
                else:
                    rtol, atol = tol
                    correct = all(np.allclose(arrs[k], ref_arrays[k], rtol=rtol, atol=atol) for k in arrs)
            entry["correct"] = correct
            entry["max_err"] = max_err
            entry["digest"] = dig
            if not correct:
                failed_results[entry["cname"]] = TuneResult(
                    entry["label"], entry["pins"], entry["ph"], entry["pcore"], target, card,
                    entry["compile_s"], entry["lint"], entry["regs"], entry["lmem"], entry["smem"],
                    False, max_err, dig, None, None, None, f"tolerance mismatch (max_abs_err={max_err:.3e})",
                )
                continue
            for _ in range(warmup):
                run()
            sleek.cuda.synchronize()
            g = sleek.cuda.CUDAGraph()
            with sleek.cuda.graph(g):
                for _ in range(graph_iters):
                    run()
            sleek.cuda.synchronize()
            entry["tensors"] = tensors
            entry["run"] = run
            entry["graph"] = g
            entry["samples"] = []
            ready.append(entry)

        # Interleaved A/B/C... timing rounds (alternating forward/reverse order to cancel thermal drift)
        for rep in range(reps):
            order = ready if (rep % 2 == 0) else list(reversed(ready))
            for entry in order:
                if context_fn is not None:
                    context_fn()
                e0, e1 = sleek.cuda.Event(enable_timing=True), sleek.cuda.Event(enable_timing=True)
                e0.record()
                entry["graph"].replay()
                e1.record()
                sleek.cuda.synchronize()
                entry["samples"].append(e0.elapsed_time(e1) * 1000.0 / graph_iters)

        by_cname: dict[str, TuneResult] = dict(failed_results)
        for entry in ready:
            med = round(statistics.median(entry["samples"]), 3)
            lo, hi = bootstrap_ci95(entry["samples"])
            by_cname[entry["cname"]] = TuneResult(
                entry["label"], entry["pins"], entry["ph"], entry["pcore"], target, card,
                entry["compile_s"], entry["lint"], entry["regs"], entry["lmem"], entry["smem"],
                True, entry["max_err"], entry["digest"], med, lo, hi,
            )
        ordered = tuple(by_cname[cname] for cname, *_ in cnames if cname in by_cname)
        return TuneReport(base_prog.name, target, card, driver_version(), dsl_ver, sh, shape_tuple, ordered)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def export_pin_recommendation(report: TuneReport, *, catalog: str | None = None) -> dict[str, Any]:
    """Emit an explicit pin snippet + lock-refresh command (never silently overrides committed locks)."""
    best = report.best()
    return format_pin_recommendation(
        program=report.program,
        target=report.target,
        card=report.card,
        best_pins=(best.pins if best is not None else None),
        median_us=(best.median_us if best is not None else None),
        ci95_low_us=(best.ci95_low_us if best is not None else None),
        ci95_high_us=(best.ci95_high_us if best is not None else None),
        driver=report.driver,
        catalog=catalog,
        report_dict=report.to_dict(),
    )


def _parse_dims(spec: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split("=", 1)
        out[k.strip()] = int(v.strip())
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sleek.autotune", description="Sleek lock-safe plan auto-tuner")
    ap.add_argument("--program", required=True, help="Program name in catalog")
    ap.add_argument("--catalog", default=None, help="Optional catalog .py path")
    ap.add_argument("--dims", default="R=256,C=1024", help="Comma-separated dim=value extents (e.g. M=512,N=512,K=512)")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true", help="Static filter only (no compile or GPU)")
    ap.add_argument("--export-json", default=None, help="Write structured evidence & pin recommendation JSON")
    args = ap.parse_args(argv)

    from sleek.dsl._core.catalog import load_catalog

    cat = load_catalog(args.catalog)
    builder = lambda: cat.program(args.program)  # noqa: E731
    report = tune(builder, _parse_dims(args.dims), jobs=args.jobs, reps=args.reps, dry_run=args.dry_run)
    rec = export_pin_recommendation(report, catalog=args.catalog)
    if args.export_json:
        Path(args.export_json).write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
