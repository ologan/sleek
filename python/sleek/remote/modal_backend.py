# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Modal cloud GPU backend for ``sleek.remote`` — ships pre-compiled ``.so`` bundles with zero remote compile.

Design invariants:
  - Requires only the optional ``remote`` extra (``pip install "ologan-sleek[remote]"``).
  - Always checks ``BudgetLedger`` BEFORE launching against worst-case bill:
    ``boot_est_s + timeout_s + scaledown_window``.
  - ``scaledown_window=2`` and ``max_containers=1`` to minimize idle billing.
  - Persistent per-kernel watchdog worker inside the container prevents hangs or sticky CUDA
    errors from losing other kernels or burning GPU seconds.
  - Never reads, prints, or touches ``~/.modal.toml`` or ``MODAL_TOKEN_*``.
"""
from __future__ import annotations

import importlib.util
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from .budget import BudgetLedger, estimate_cost_usd
from .bundle import Bundle
from .runner import Verdict

DEFAULT_BASE_IMAGE = "nvidia/cuda:13.5.1-base-ubuntu24.04"
DEFAULT_IMAGE_NUMPY = "numpy>=2.0,<3"
PINNED_IMAGE_NUMPY = "2.5.3"
BOOT_EST_S = 60.0


def _default_python_version() -> str:
    """Match the host Python minor version within the supported 3.11..3.14 range."""
    major, minor = sys.version_info[:2]
    if major == 3 and 11 <= minor <= 14:
        return f"3.{minor}"
    return "3.12"


def find_runtime_lib(explicit: str | Path | None = None) -> Path:
    """Locate ``libcute_dsl_runtime.so`` cleanly without importing CUDA or PyTorch."""
    if explicit is not None:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Runtime library not found: {p}")

    # 1. Inspect nvidia_cutlass_dsl package location via importlib (no cutlass/CUDA import)
    for pkg_name in ("nvidia_cutlass_dsl", "cutlass"):
        spec = importlib.util.find_spec(pkg_name)
        if spec and spec.submodule_search_locations:
            for loc in spec.submodule_search_locations:
                hits = sorted(Path(loc).rglob("libcute_dsl_runtime.so"))
                if hits:
                    return hits[0]

    # 2. Fallback to sleek.kernels cached toolchain record when available
    try:
        from .._kernel_store import _runtime_libraries
        for p_str in _runtime_libraries():
            if p_str and Path(p_str).is_file():
                return Path(p_str)
    except Exception:
        pass

    raise FileNotFoundError(
        "libcute_dsl_runtime.so not found. Install `ologan-sleek[compile]` (`nvidia-cutlass-dsl[cu13]`) "
        "or pass `runtime_lib=/path/to/libcute_dsl_runtime.so`."
    )


def _import_modal():
    """Import ``modal`` cleanly from the active Python environment."""
    try:
        import modal
    except ImportError as exc:
        raise ImportError(
            "sleek.remote.ModalBackend requires the optional 'remote' extra. "
            'Install it with `pip install "ologan-sleek[remote]"` and run `modal setup`.'
        ) from exc
    return modal


class ModalBackend:
    """Dispatches pre-compiled ``sleek.remote.Bundle`` archives to Modal GPUs under a strict spend cap."""

    def __init__(
        self,
        *,
        gpu: str = "B200",
        ledger: BudgetLedger,
        app_name: str = "sleek-remote-runner",
        scaledown_window: int = 2,
        timeout_s: int = 120,
        runtime_lib: str | Path | None = None,
        wheel_path: str | Path | None = None,
        extra_wheels: list[str | Path] | None = None,
        base_image: str = DEFAULT_BASE_IMAGE,
        python_version: str | None = None,
        numpy_spec: str = DEFAULT_IMAGE_NUMPY,
    ):
        self.gpu = gpu
        self.ledger = ledger
        self.app_name = app_name
        self.scaledown_window = int(scaledown_window)
        self.timeout_s = int(timeout_s)
        self._explicit_runtime_lib = Path(runtime_lib) if runtime_lib else None
        self._cached_runtime_lib: Path | None = None
        self.wheel_path = Path(wheel_path) if wheel_path else None
        self.extra_wheels = [Path(w) for w in (extra_wheels or [])]
        self.base_image = str(base_image)
        self.python_version = str(python_version or _default_python_version())
        self.numpy_spec = str(numpy_spec)

    @staticmethod
    def _default_runtime_lib() -> Path:
        return find_runtime_lib()

    @property
    def runtime_lib(self) -> Path:
        if self._cached_runtime_lib is None:
            self._cached_runtime_lib = find_runtime_lib(self._explicit_runtime_lib)
        return self._cached_runtime_lib

    @property
    def worst_case_bill_s(self) -> float:
        """Worst-case billable seconds = boot estimate + function timeout + scaledown_window."""
        return float(BOOT_EST_S + self.timeout_s + self.scaledown_window)

    def estimate_worst_case_usd(self, estimated_max_s: float | None = None) -> float:
        """Return worst-case estimated USD cost for one container launch."""
        check_s = max(self.worst_case_bill_s, float(estimated_max_s or 0.0))
        return estimate_cost_usd(self.gpu, check_s)

    def _build_image(self, modal):
        img = (
            modal.Image.from_registry(self.base_image, add_python=self.python_version)
            .pip_install(self.numpy_spec)
            .add_local_file(str(self.runtime_lib), "/opt/sleek/lib/libcute_dsl_runtime.so", copy=True)
        )
        wheels_to_install: list[Path] = []
        if self.wheel_path is not None:
            if not self.wheel_path.is_file():
                raise FileNotFoundError(f"Sleek wheel not found: {self.wheel_path}")
            wheels_to_install.extend(self.extra_wheels)
            wheels_to_install.append(self.wheel_path)
        if wheels_to_install:
            remote_whls = []
            for whl in wheels_to_install:
                if not whl.is_file():
                    raise FileNotFoundError(f"Wheel not found: {whl}")
                rw = f"/opt/sleek/wheel/{whl.name}"
                img = img.add_local_file(str(whl), rw, copy=True)
                remote_whls.append(rw)
            img = img.run_commands("pip install --no-deps --force-reinstall " + " ".join(remote_whls))
        else:
            remote_dir = Path(__file__).resolve().parent
            for fname in ("runner.py", "_cuda_driver.py", "_worker.py"):
                img = img.add_local_file(str(remote_dir / fname), f"/opt/sleek/{fname}", copy=True)
        return img

    def dry_check(self) -> dict[str, Any]:
        """CPU-only Modal container sanity check (zero GPU cost): verifies image, numpy, and runtime lib."""
        modal = _import_modal()
        image = self._build_image(modal)
        app = modal.App(f"{self.app_name}-dry")

        @app.function(image=image, cpu=1.0, timeout=60, scaledown_window=2, serialized=True)
        def _dry() -> dict[str, Any]:
            import ctypes
            import os
            import platform
            import subprocess
            import sys as _sys

            import numpy as np

            lib_ok = os.path.exists("/opt/sleek/lib/libcute_dsl_runtime.so")
            ctypes.CDLL("/opt/sleek/lib/libcute_dsl_runtime.so", mode=ctypes.RTLD_GLOBAL)
            out: dict[str, Any] = {
                "status": "ok",
                "python": platform.python_version(),
                "numpy": np.__version__,
                "runtime_lib_loaded": lib_ok,
                "runner_exists": os.path.exists("/opt/sleek/runner.py"),
            }
            if not out["runner_exists"]:
                import sleek
                from sleek.remote import runner as _r  # noqa: F401

                p = subprocess.run(
                    [_sys.executable, "-m", "sleek", "doctor", "--no-gpu"],
                    capture_output=True,
                    text=True,
                )
                out["wheel_sleek_file"] = sleek.__file__
                out["doctor_rc"] = p.returncode
                out["doctor_stdout"] = p.stdout.strip()
                if p.returncode != 0:
                    out["status"] = "doctor_failed"
                    out["doctor_stderr"] = p.stderr.strip()
            return out

        t0 = time.perf_counter()
        with app.run():
            res = _dry.remote()
        wall_s = time.perf_counter() - t0
        self.ledger.record("dry-check", "dry", "dry000000000", wall_s, res.get("status", "ok"))
        res["wall_s"] = round(wall_s, 3)
        res["modal_version"] = getattr(modal, "__version__", "")
        return res

    def run(
        self,
        bundle: Bundle,
        *,
        job: str = "modal-run",
        kernel_timeout_s: float = 30.0,
        estimated_max_s: float | None = None,
    ) -> Verdict:
        """Execute ``bundle`` on Modal GPU with worst-case budget gate and automatic ledger recording."""
        check_s = max(self.worst_case_bill_s, float(estimated_max_s or 0.0))
        self.ledger.check(self.gpu, check_s)
        modal = _import_modal()
        modal_ver = getattr(modal, "__version__", "")
        image = self._build_image(modal)
        app = modal.App(self.app_name)

        @app.function(
            image=image,
            gpu=self.gpu,
            timeout=self.timeout_s,
            scaledown_window=self.scaledown_window,
            max_containers=1,
            serialized=True,
        )
        def _exec_remote(archive_bytes: bytes, k_timeout: float) -> dict[str, Any]:
            import importlib.util
            import os as _os
            import sys as _sys
            import time as _t

            t_remote0 = _t.perf_counter()
            if _os.path.exists("/opt/sleek/runner.py"):
                sp = importlib.util.spec_from_file_location("_sleek_remote_runner", "/opt/sleek/runner.py")
                mod = importlib.util.module_from_spec(sp)
                _sys.modules[sp.name] = mod
                sp.loader.exec_module(mod)
            else:
                from sleek.remote import runner as mod
            verdict = mod.run_bundle_watched(
                archive_bytes,
                timeout_s=k_timeout,
                runtime_libs=["/opt/sleek/lib/libcute_dsl_runtime.so"],
            )
            out = verdict.to_dict()
            out["stages_s"]["remote_wall_s"] = round(_t.perf_counter() - t_remote0, 4)
            return out

        t0 = time.perf_counter()
        raw = None
        status_str = "error"
        try:
            with app.run():
                raw = _exec_remote.remote(bundle.archive_bytes, float(kernel_timeout_s))
            total_wall_s = time.perf_counter() - t0
            raw.setdefault("stages_s", {})["client_wall_s"] = round(total_wall_s, 4)
            verdict = Verdict.from_dict(raw)
            if verdict.hardware is not None:
                verdict = replace(verdict, hardware=replace(verdict.hardware, modal_version=modal_ver))
            status_str = verdict.status
            return verdict
        finally:
            total_wall_s = time.perf_counter() - t0
            remote_s = float(raw["stages_s"].get("remote_wall_s", 0.0)) if isinstance(raw, dict) else 0.0
            billed_s = max(remote_s, total_wall_s)
            self.ledger.record(job, self.gpu, bundle.bundle_id, billed_s, status_str)

    def run_many(
        self,
        bundles: list[Bundle],
        *,
        job: str = "modal-batch",
        kernel_timeout_s: float = 30.0,
        estimated_max_s: float | None = None,
    ) -> list[Verdict]:
        """Run multiple bundles sequentially inside ONE Modal container to amortize cold boot and eliminate container noise."""
        if not bundles:
            raise ValueError("run_many requires at least one bundle")
        check_s = max(self.worst_case_bill_s, float(estimated_max_s or 0.0))
        self.ledger.check(self.gpu, check_s)
        modal = _import_modal()
        modal_ver = getattr(modal, "__version__", "")
        image = self._build_image(modal)
        app = modal.App(self.app_name)

        @app.function(
            image=image,
            gpu=self.gpu,
            timeout=self.timeout_s,
            scaledown_window=self.scaledown_window,
            max_containers=1,
            serialized=True,
        )
        def _exec_many(archives: list[bytes], k_timeout: float) -> list[dict[str, Any]]:
            import importlib.util
            import os as _os
            import sys as _sys
            import time as _t

            if _os.path.exists("/opt/sleek/runner.py"):
                sp = importlib.util.spec_from_file_location("_sleek_remote_runner", "/opt/sleek/runner.py")
                mod = importlib.util.module_from_spec(sp)
                _sys.modules[sp.name] = mod
                sp.loader.exec_module(mod)
            else:
                from sleek.remote import runner as mod
            outs = []
            for ab in archives:
                t_r0 = _t.perf_counter()
                v = mod.run_bundle_watched(
                    ab,
                    timeout_s=k_timeout,
                    runtime_libs=["/opt/sleek/lib/libcute_dsl_runtime.so"],
                )
                d = v.to_dict()
                d["stages_s"]["remote_wall_s"] = round(_t.perf_counter() - t_r0, 4)
                outs.append(d)
            return outs

        t0 = time.perf_counter()
        raws = None
        status_str = "error"
        try:
            with app.run():
                raws = _exec_many.remote([b.archive_bytes for b in bundles], float(kernel_timeout_s))
            total_wall_s = time.perf_counter() - t0
            verdicts: list[Verdict] = []
            for d in raws:
                d.setdefault("stages_s", {})["client_wall_s"] = round(total_wall_s, 4)
                v = Verdict.from_dict(d)
                if v.hardware is not None:
                    v = replace(v, hardware=replace(v.hardware, modal_version=modal_ver))
                verdicts.append(v)
            status_str = "ok" if all(v.status == "ok" for v in verdicts) else "failed"
            return verdicts
        finally:
            total_wall_s = time.perf_counter() - t0
            remote_s = (
                sum(float(d["stages_s"].get("remote_wall_s", 0.0)) for d in raws)
                if isinstance(raws, list)
                else 0.0
            )
            billed_s = max(remote_s, total_wall_s)
            self.ledger.record(job, self.gpu, bundles[0].bundle_id, billed_s, status_str)
