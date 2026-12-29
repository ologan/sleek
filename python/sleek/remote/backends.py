# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pluggable remote GPU backend protocol and stdlib-only adapters (Modal, Vast.ai, Verda).

All adapters are 100% dry-run/mockable on CPU with zero mandatory third-party imports
and never read cloud credentials, provider configs, or API keys directly.
"""
from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .budget import WatchdogTeardown, estimate_job_cost_usd


@dataclass(frozen=True)
class StageHandle:
    """Handle returned by ``RemoteBackend.stage`` describing staged remote state."""

    backend: str
    gpu: str
    remote_dir: str
    staged_files: tuple[str, ...]
    instance_id: str = ""
    dry_run: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class RemoteBackend(Protocol):
    """Protocol implemented by Modal, Vast.ai, Verda, and mock/local remote adapters."""

    name: str

    def capabilities(self) -> dict[str, Any]:
        """Return backend capabilities (interruptible, kvm_vm, billing model, etc.)."""
        ...

    def estimate_cost(self, gpu: str, max_seconds: float, *, include_startup: bool = True) -> dict[str, Any]:
        """Return estimated billed USD breakdown for ``max_seconds`` on ``gpu``."""
        ...

    def stage(self, local_dir: Path, *, gpu: str, remote_dir: str, env: dict[str, str], dry_run: bool = False) -> StageHandle:
        """Stage a prepared job directory (code + AOT closure + offline index) on the backend."""
        ...

    def execute(
        self,
        command: list[str],
        *,
        handle: StageHandle,
        env: dict[str, str],
        timeout_s: float,
        watchdog: WatchdogTeardown | None = None,
    ) -> dict[str, Any]:
        """Run ``command`` air-gapped on the staged target and return execution metadata."""
        ...

    def pull(self, remote_paths: list[str], local_dir: Path, *, handle: StageHandle) -> list[Path]:
        """Pull requested result artifacts back into ``local_dir``."""
        ...

    def teardown(self, handle: StageHandle) -> None:
        """Release any allocated remote instance/container (must be idempotent)."""
        ...


class _BaseAdapter:
    """Shared stdlib staging, execution, and transport-injection base for cloud adapters."""

    name: str = "base"

    def __init__(
        self,
        *,
        gpu: str = "B200",
        transport: Any = None,
        rate_override_usd_per_s: float | None = None,
        extra_meta: dict[str, Any] | None = None,
    ):
        self.gpu = str(gpu)
        self.transport = transport
        self.rate_override_usd_per_s = rate_override_usd_per_s
        self.extra_meta = dict(extra_meta or {})
        self.torn_down: list[str] = []

    def estimate_cost(self, gpu: str, max_seconds: float, *, include_startup: bool = True) -> dict[str, Any]:
        return estimate_job_cost_usd(
            gpu,
            max_seconds,
            backend=self.name,
            include_startup=include_startup,
            rate_override_usd_per_s=self.rate_override_usd_per_s,
        )

    def _list_local_files(self, local_dir: Path) -> tuple[str, ...]:
        if not local_dir.is_dir():
            return ()
        return tuple(
            sorted(
                str(p.relative_to(local_dir))
                for p in local_dir.rglob("*")
                if p.is_file()
            )
        )

    def stage(
        self,
        local_dir: Path,
        *,
        gpu: str,
        remote_dir: str,
        env: dict[str, str],
        dry_run: bool = False,
    ) -> StageHandle:
        files = self._list_local_files(Path(local_dir))
        if self.transport is not None and hasattr(self.transport, "stage"):
            res = self.transport.stage(Path(local_dir), gpu=gpu, remote_dir=remote_dir, env=dict(env), dry_run=dry_run)
            if isinstance(res, StageHandle):
                return res
            meta = dict(self.extra_meta)
            if isinstance(res, dict):
                meta.update(res)
            return StageHandle(
                backend=self.name,
                gpu=gpu,
                remote_dir=remote_dir,
                staged_files=files,
                instance_id=str(meta.get("instance_id", f"{self.name}-mock")),
                dry_run=dry_run,
                metadata=meta,
            )
        return StageHandle(
            backend=self.name,
            gpu=gpu,
            remote_dir=remote_dir,
            staged_files=files,
            instance_id=f"{self.name}-dry-{gpu.lower()}" if dry_run else "",
            dry_run=dry_run,
            metadata=dict(self.extra_meta),
        )

    def execute(
        self,
        command: list[str],
        *,
        handle: StageHandle,
        env: dict[str, str],
        timeout_s: float,
        watchdog: WatchdogTeardown | None = None,
    ) -> dict[str, Any]:
        if watchdog is not None:
            watchdog.register(lambda: self.teardown(handle), label=f"{self.name}.teardown")
        if handle.dry_run:
            return {
                "returncode": 0,
                "stdout": f"[dry-run:{self.name}] would execute: {' '.join(command)}",
                "stderr": "",
                "wall_s": 0.0,
                "dry_run": True,
                "env_checked": {k: env[k] for k in sorted(env) if k.startswith("SLEEK_")},
            }
        if self.transport is not None and hasattr(self.transport, "execute"):
            t0 = time.perf_counter()
            res = self.transport.execute(list(command), handle=handle, env=dict(env), timeout_s=float(timeout_s))
            wall_s = float(res.get("wall_s", time.perf_counter() - t0)) if isinstance(res, dict) else (time.perf_counter() - t0)
            if isinstance(res, dict):
                out = dict(res)
                out.setdefault("wall_s", round(wall_s, 4))
                return out
            return {"returncode": int(res), "stdout": "", "stderr": "", "wall_s": round(wall_s, 4)}
        raise RuntimeError(
            f"{self.name} live execution requires an injected transport or optional cloud SDK setup "
            "(use dry_run_only=True or pass backend_adapter=... with a mock transport for CPU tests)."
        )

    def pull(self, remote_paths: list[str], local_dir: Path, *, handle: StageHandle) -> list[Path]:
        if not remote_paths:
            return []
        local_dir = Path(local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        if handle.dry_run:
            return []
        if self.transport is not None and hasattr(self.transport, "pull"):
            pulled = self.transport.pull(list(remote_paths), local_dir, handle=handle)
            return [Path(p) for p in pulled]
        return []

    def teardown(self, handle: StageHandle) -> None:
        key = handle.instance_id or handle.remote_dir
        if key in self.torn_down:
            return
        self.torn_down.append(key)
        if self.transport is not None and hasattr(self.transport, "teardown"):
            self.transport.teardown(handle)


class ModalAdapter(_BaseAdapter):
    """Modal cloud backend adapter (serverless containers, per-second billing)."""

    name = "modal"

    def __init__(
        self,
        *,
        gpu: str = "B200",
        app_name: str = "sleek-job-runner",
        scaledown_window: int = 2,
        transport: Any = None,
        rate_override_usd_per_s: float | None = None,
    ):
        super().__init__(
            gpu=gpu,
            transport=transport,
            rate_override_usd_per_s=rate_override_usd_per_s,
            extra_meta={"app_name": app_name, "scaledown_window": int(scaledown_window)},
        )

    def capabilities(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "billing": "per_second",
            "interruptible": False,
            "kvm_vm": False,
            "ncu_supported": False,
            "volume_sync": True,
            "requires_optional_extra": "modal",
        }


class VastAIAdapter(_BaseAdapter):
    """Vast.ai backend adapter (interruptible bid safety + KVM VM ``ncu`` capability metadata)."""

    name = "vastai"

    def __init__(
        self,
        *,
        gpu: str = "B200",
        bid_usd_per_hr: float | None = None,
        interruptible: bool = True,
        kvm_vm: bool = True,
        transport: Any = None,
    ):
        if bid_usd_per_hr is not None:
            import math

            if isinstance(bid_usd_per_hr, bool) or not isinstance(bid_usd_per_hr, (int, float)) or not math.isfinite(bid_usd_per_hr) or float(bid_usd_per_hr) <= 0.0:
                raise ValueError(f"bid_usd_per_hr must be a finite positive number, got {bid_usd_per_hr!r}")
            rate_override = float(bid_usd_per_hr) / 3600.0
        else:
            rate_override = None
        super().__init__(
            gpu=gpu,
            transport=transport,
            rate_override_usd_per_s=rate_override,
            extra_meta={
                "bid_usd_per_hr": bid_usd_per_hr,
                "interruptible": bool(interruptible),
                "kvm_vm": bool(kvm_vm),
            },
        )

    def capabilities(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "billing": "per_second",
            "interruptible": bool(self.extra_meta.get("interruptible", True)),
            "kvm_vm": bool(self.extra_meta.get("kvm_vm", True)),
            "ncu_supported": bool(self.extra_meta.get("kvm_vm", True)),
            "volume_sync": True,
            "requires_optional_extra": "vastai",
        }


class VerdaAdapter(_BaseAdapter):
    """Verda Cloud backend adapter (dedicated GPU VMs, per-minute billing rounding)."""

    name = "verda"

    def __init__(
        self,
        *,
        gpu: str = "B200",
        region: str = "default",
        instance_type: str = "",
        transport: Any = None,
        rate_override_usd_per_s: float | None = None,
    ):
        super().__init__(
            gpu=gpu,
            transport=transport,
            rate_override_usd_per_s=rate_override_usd_per_s,
            extra_meta={"region": str(region), "instance_type": str(instance_type)},
        )

    def capabilities(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "billing": "per_minute",
            "interruptible": False,
            "kvm_vm": True,
            "ncu_supported": True,
            "volume_sync": True,
            "requires_optional_extra": "verda",
        }


class LocalSubprocessAdapter(_BaseAdapter):
    """Zero-cost local subprocess adapter for CPU/local air-gapped verification."""

    name = "local"

    def capabilities(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "billing": "free",
            "interruptible": False,
            "kvm_vm": False,
            "ncu_supported": False,
            "volume_sync": False,
            "requires_optional_extra": "",
        }

    def execute(
        self,
        command: list[str],
        *,
        handle: StageHandle,
        env: dict[str, str],
        timeout_s: float,
        watchdog: WatchdogTeardown | None = None,
    ) -> dict[str, Any]:
        if watchdog is not None:
            watchdog.register(lambda: self.teardown(handle), label="local.teardown")
        if handle.dry_run:
            return super().execute(command, handle=handle, env=env, timeout_s=timeout_s, watchdog=None)
        t0 = time.perf_counter()
        proc = subprocess.run(
            list(command),
            env=dict(env),
            capture_output=True,
            text=True,
            timeout=float(timeout_s),
            check=False,
        )
        return {
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "wall_s": round(time.perf_counter() - t0, 4),
        }

    def pull(self, remote_paths: list[str], local_dir: Path, *, handle: StageHandle) -> list[Path]:
        if handle.dry_run:
            return []
        local_dir = Path(local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        pulled: list[Path] = []
        for rp in remote_paths:
            src = Path(rp)
            if src.is_file():
                dst = local_dir / src.name
                if src.resolve() != dst.resolve():
                    shutil.copy2(src, dst)
                pulled.append(dst)
        return pulled


def make_backend(spec: str, *, gpu: str | None = None, transport: Any = None, **kwargs: Any) -> _BaseAdapter:
    """Instantiate a ``RemoteBackend`` adapter from a spec like ``'modal'``, ``'vastai:B200'``, ``'verda:H200'``, or ``'local'``."""
    raw = (spec or "modal").strip()
    parts = raw.split(":", 1)
    kind = parts[0].strip().lower()
    eff_gpu = gpu or (parts[1].strip() if len(parts) == 2 and parts[1].strip() else "B200")
    if kind == "modal":
        return ModalAdapter(gpu=eff_gpu, transport=transport, **kwargs)
    if kind in ("vastai", "vast", "vast.ai"):
        return VastAIAdapter(gpu=eff_gpu, transport=transport, **kwargs)
    if kind == "verda":
        return VerdaAdapter(gpu=eff_gpu, transport=transport, **kwargs)
    if kind == "local":
        return LocalSubprocessAdapter(gpu="local", transport=transport, **kwargs)
    raise ValueError(f"Unknown remote backend {spec!r} (expected modal, vastai, verda, or local)")


__all__ = [
    "LocalSubprocessAdapter",
    "ModalAdapter",
    "RemoteBackend",
    "StageHandle",
    "VastAIAdapter",
    "VerdaAdapter",
    "make_backend",
]
