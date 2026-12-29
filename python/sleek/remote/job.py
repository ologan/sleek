# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""First-class air-gapped remote GPU job runner (``sleek.remote.run``).

Workflow:
  1. Require explicit positive ``max_usd`` cap for paid backends (Modal / Vast.ai / Verda)
     and check Ledger v2 upfront with startup overhead + minimum-billing estimation.
  2. Optionally perform a local CPU dry-run with ``SLEEK_AOT_RECORD`` to capture the exact
     compiled kernel closure (Wave 1 ``sleek.aot.record.v1`` JSONL format).
  3. Enforce zero-spill across recorded AOT entries, stage code + closure + ``offline_index.json``.
  4. Execute air-gapped (``SLEEK_AOT_OFFLINE=1``, ``SLEEK_PTX_OFFLINE=1``, ``ptxas``-stripped
     ``PATH``) under a ``WatchdogTeardown`` guarantee so failures/timeouts always release resources.
  5. Pull requested result paths and append the actual billed spend to Ledger v2.
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .backends import StageHandle, _BaseAdapter, make_backend
from .budget import BudgetLedger, WatchdogTeardown, default_ledger_path
from .preflight import build_ptxas_stripped_path

_SAFE_SEG_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _safe_stage_segment(val: Any, field: str) -> str:
    s = str(val or "").strip()
    if not s or s in (".", "..") or not _SAFE_SEG_RE.match(s):
        raise ValueError(f"Unsafe staging {field} segment: {val!r}")
    return s


def _is_non_bool_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_valid_positive_cap(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and float(val) > 0.0


@dataclass(frozen=True)
class JobSpec:
    """Declarative specification for an air-gapped remote GPU job."""

    name: str
    backend: str = "modal"
    gpu: str = "B200"
    max_usd: float | None = None
    timeout_s: float = 300.0
    dry_run_first: bool = True
    dry_run_only: bool = False
    allow_spill: bool = False
    max_stack_bytes: int = 0
    result_paths: tuple[str, ...] = ()
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class JobResult:
    """Structured result returned by ``sleek.remote.run``."""

    job_name: str
    backend: str
    gpu: str
    status: str
    dry_run_only: bool
    returncode: int
    estimated_cost_usd: float
    actual_cost_usd: float
    wall_s: float
    closure_count: int
    staged_dir: str
    offline_index_path: str
    pulled_files: tuple[str, ...]
    teardown_called: bool
    stdout: str = ""
    stderr: str = ""
    records: tuple[dict[str, Any], ...] = ()
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_name": self.job_name,
            "backend": self.backend,
            "gpu": self.gpu,
            "status": self.status,
            "dry_run_only": self.dry_run_only,
            "returncode": self.returncode,
            "estimated_cost_usd": self.estimated_cost_usd,
            "actual_cost_usd": self.actual_cost_usd,
            "wall_s": self.wall_s,
            "closure_count": self.closure_count,
            "staged_dir": self.staged_dir,
            "offline_index_path": self.offline_index_path,
            "pulled_files": list(self.pulled_files),
            "teardown_called": self.teardown_called,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "records_count": len(self.records),
            "error": self.error,
        }


def _parse_aot_records(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for raw in log_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            continue
        key = (
            str(obj.get("kind", "")),
            str(obj.get("name", "")),
            str(obj.get("target", "")),
            str(obj.get("cache_key", "")),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(obj)
    return out


def _stage_closure_dir(
    stage_dir: Path,
    *,
    script_path: Path | None,
    records: Sequence[dict[str, Any]],
    allow_spill: bool,
    max_stack_bytes: int,
) -> Path:
    code_dir = stage_dir / "code"
    cache_dir = stage_dir / "aot_cache"
    code_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if script_path is not None and script_path.is_file():
        shutil.copy2(script_path, code_dir / script_path.name)

    cache_root_res = cache_dir.resolve()
    entries_idx: list[dict[str, Any]] = []
    for rec in records:
        sb = rec.get("stack_bytes")
        if (not allow_spill) and ((not _is_non_bool_int(sb)) or int(sb) > int(max_stack_bytes)):
            raise RuntimeError(
                f"Zero-spill gate blocked remote staging for {rec.get('name')!r} ({rec.get('target')}): "
                f"stack_bytes={sb!r} (expected strict non-bool int <= {max_stack_bytes})"
            )
        staged_rel = ""
        so_raw = str(rec.get("so_path") or "")
        if so_raw:
            so_p = Path(so_raw)
            if so_p.is_file():
                tgt_seg = _safe_stage_segment(rec.get("target") or "unknown", "target")
                key_seg = _safe_stage_segment(rec.get("cache_key") or so_p.stem, "cache_key")
                rel_dir = (cache_dir / tgt_seg / key_seg).resolve()
                if not rel_dir.is_relative_to(cache_root_res):
                    raise ValueError(f"Staged AOT entry escapes cache_dir: target={tgt_seg!r}, cache_key={key_seg!r}")
                rel_dir.mkdir(parents=True, exist_ok=True)
                dst_so = rel_dir / _safe_stage_segment(so_p.name, "so_name")
                shutil.copy2(so_p, dst_so)
                staged_rel = str(dst_so.relative_to(stage_dir.resolve()))
                # Include sibling manifest/header/meta files when present.
                for sib in so_p.parent.iterdir():
                    if sib.is_file() and sib.name != so_p.name:
                        shutil.copy2(sib, rel_dir / sib.name)
        entries_idx.append(
            {
                "kind": rec.get("kind", ""),
                "name": rec.get("name", ""),
                "target": rec.get("target", ""),
                "cache_key": rec.get("cache_key", ""),
                "logical_key": rec.get("logical_key", ""),
                "staged_so_rel": staged_rel,
                "regs": rec.get("regs"),
                "stack_bytes": sb,
            }
        )

    idx_path = stage_dir / "offline_index.json"
    idx_payload = {
        "schema": "sleek.offline.index.v1",
        "offline": True,
        "count": len(entries_idx),
        "entries": entries_idx,
    }
    idx_path.write_text(json.dumps(idx_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return idx_path


@contextlib.contextmanager
def _scoped_env(overrides: Mapping[str, str]):
    """Temporarily apply ``overrides`` to ``os.environ`` and restore prior state in ``finally``."""
    prev: dict[str, str | None] = {str(k): os.environ.get(str(k)) for k in overrides}
    try:
        for k, v in overrides.items():
            os.environ[str(k)] = str(v)
        yield
    finally:
        for k, old in prev.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


def _run_local_dry_run(
    script_or_callable: str | Path | Callable[..., Any],
    *,
    record_path: Path,
    args: Sequence[str],
    env_extra: Mapping[str, str],
    timeout_s: float,
) -> tuple[int, str, str]:
    dry_overrides = {str(k): str(v) for k, v in env_extra.items()}
    dry_overrides["SLEEK_AOT_RECORD"] = str(record_path)
    dry_overrides["SLEEK_AOT_OFFLINE"] = "0"
    dry_overrides["CUDA_VISIBLE_DEVICES"] = ""
    dry_env = os.environ.copy()
    dry_env.update(dry_overrides)
    if callable(script_or_callable):
        with _scoped_env(dry_overrides):
            try:
                sig = inspect.signature(script_or_callable)
                if "dry_run" in sig.parameters:
                    res = script_or_callable(dry_run=True)
                else:
                    res = script_or_callable()
                return 0, repr(res) if res is not None else "", ""
            except Exception as exc:
                return 1, "", f"{type(exc).__name__}: {exc}"
    script_p = Path(script_or_callable)
    if not script_p.is_file():
        raise FileNotFoundError(f"Job script not found: {script_p}")
    proc = subprocess.run(
        [sys.executable, str(script_p), *list(args)],
        env=dry_env,
        capture_output=True,
        text=True,
        timeout=float(timeout_s),
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def run(
    script_or_callable: str | Path | Callable[..., Any],
    *,
    gpu: str = "B200",
    backend: str = "modal",
    max_usd: float | None = None,
    dry_run_first: bool = True,
    dry_run_only: bool = False,
    timeout_s: float = 300.0,
    job_name: str | None = None,
    ledger: BudgetLedger | None = None,
    ledger_path: str | Path | None = None,
    session_id: str | None = None,
    backend_adapter: _BaseAdapter | None = None,
    work_dir: str | Path | None = None,
    result_paths: Sequence[str] = (),
    args: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
    allow_spill: bool = False,
    max_stack_bytes: int = 0,
    pull_dir: str | Path | None = None,
    keep_staged: bool = False,
) -> JobResult:
    """Run a script or callable through Sleek's air-gapped remote GPU job pipeline."""
    adapter = backend_adapter if backend_adapter is not None else make_backend(backend, gpu=gpu)
    bname = adapter.name
    is_paid = bname != "local" and str(gpu).strip().lower() not in ("local", "dry")

    if is_paid and not _is_valid_positive_cap(max_usd):
        raise ValueError(
            f"Paid remote job on backend={bname!r} (gpu={gpu!r}) requires an explicit positive max_usd cap"
        )
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or float(timeout_s) <= 0.0:
        raise ValueError(f"timeout_s must be a finite positive number, got {timeout_s!r}")
    if is_paid and callable(script_or_callable):
        raise ValueError(
            f"Paid remote backend={bname!r} requires a script path (callables cannot be serialized to remote hosts)"
        )

    eff_cap = float(max_usd) if max_usd is not None else 0.0
    eff_ledger = ledger or BudgetLedger(
        ledger_path if ledger_path is not None else default_ledger_path(),
        cap_usd=(eff_cap if eff_cap > 0 else 1e9),
        session_id=session_id,
        max_run_usd=(eff_cap if is_paid else None),
    )

    if job_name:
        jname = str(job_name)
    elif callable(script_or_callable):
        jname = getattr(script_or_callable, "__name__", "callable_job")
    else:
        jname = Path(script_or_callable).stem

    # Upfront worst-case cost check (startup overhead + min billing + per-run/session/lifetime caps).
    if is_paid:
        est_info = eff_ledger.check_job(
            gpu,
            float(timeout_s),
            backend=bname,
            max_run_usd=eff_cap,
            session_id=session_id,
        )
    else:
        est_info = adapter.estimate_cost(gpu, float(timeout_s), include_startup=False)
    est_usd = float(est_info["cost_usd"])

    created_tmp = work_dir is None
    base_dir = Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix=f"sleek-job-{jname}-"))
    base_dir.mkdir(parents=True, exist_ok=True)
    record_path = base_dir / "run.aotlog"
    stage_dir = base_dir / "stage"
    local_pull = Path(pull_dir) if pull_dir is not None else (base_dir / "results")
    ptxas_tmp_dir: Path | None = None
    handle: StageHandle | None = None
    teardown_called = False
    t_all = time.perf_counter()

    try:
        script_path = None if callable(script_or_callable) else Path(script_or_callable)
        records: list[dict[str, Any]] = []
        if dry_run_first:
            rc_dry, out_dry, err_dry = _run_local_dry_run(
                script_or_callable,
                record_path=record_path,
                args=args,
                env_extra=env or {},
                timeout_s=float(timeout_s),
            )
            if rc_dry != 0:
                return JobResult(
                    job_name=jname,
                    backend=bname,
                    gpu=gpu,
                    status="dry_run_failed",
                    dry_run_only=dry_run_only,
                    returncode=rc_dry,
                    estimated_cost_usd=est_usd,
                    actual_cost_usd=0.0,
                    wall_s=round(time.perf_counter() - t_all, 4),
                    closure_count=0,
                    staged_dir=str(stage_dir),
                    offline_index_path="",
                    pulled_files=(),
                    teardown_called=False,
                    stdout=out_dry,
                    stderr=err_dry,
                    error=f"Local CPU dry-run failed with rc={rc_dry}",
                )
            records = _parse_aot_records(record_path)

        idx_path = _stage_closure_dir(
            stage_dir,
            script_path=script_path,
            records=records,
            allow_spill=allow_spill,
            max_stack_bytes=max_stack_bytes,
        )

        # Build air-gapped remote execution environment (remote-relative paths for non-local backends).
        bid = hashlib.sha256(f"{jname}:{bname}:{gpu}:{len(records)}".encode("utf-8")).hexdigest()[:12]
        remote_dir = f"/tmp/sleek_job_{jname}_{bid}"
        remote_env = {str(k): str(v) for k, v in (env or {}).items()}
        if is_paid:
            remote_idx = f"{remote_dir}/offline_index.json"
            remote_env.update(
                {
                    "SLEEK_AOT_OFFLINE": "1",
                    "SLEEK_PTX_OFFLINE": "1",
                    "SLEEK_PTXAS_GUARD": "1",
                    "SLEEK_OFFLINE_INDEX": remote_idx,
                }
            )
            remote_env.pop("PATH", None)
        else:
            clean_path, ptxas_tmp_dir = build_ptxas_stripped_path(os.environ.get("PATH", ""))
            remote_env.update(
                {
                    "SLEEK_AOT_OFFLINE": "1",
                    "SLEEK_PTX_OFFLINE": "1",
                    "SLEEK_PTXAS_GUARD": "1",
                    "SLEEK_OFFLINE_INDEX": str(idx_path),
                    "PATH": clean_path,
                }
            )

        handle = adapter.stage(stage_dir, gpu=gpu, remote_dir=remote_dir, env=remote_env, dry_run=dry_run_only)

        if callable(script_or_callable) and not is_paid and not dry_run_only:
            t_exec0 = time.perf_counter()
            exec_err = ""
            exec_out = ""
            exec_rc = 0
            pulled: list[Path] = []
            td_lock = threading.Lock()

            def _teardown_once() -> None:
                nonlocal teardown_called
                with td_lock:
                    if handle is not None and not teardown_called:
                        adapter.teardown(handle)
                        teardown_called = True

            with WatchdogTeardown(timeout_s=float(timeout_s)) as wd:
                if handle is not None:
                    wd.register(_teardown_once, label=f"{bname}.teardown")
                try:
                    with _scoped_env(remote_env):
                        res_val = script_or_callable()
                    exec_out = repr(res_val) if res_val is not None else ""
                except Exception as exc:
                    exec_rc = 1
                    exec_err = f"{type(exc).__name__}: {exc}"
                    wd.trigger(reason=exec_err)
                else:
                    if result_paths:
                        pulled = adapter.pull(list(result_paths), local_pull, handle=handle)
                    _teardown_once()
            exec_res = {
                "returncode": exec_rc,
                "stdout": exec_out,
                "stderr": exec_err,
                "wall_s": round(time.perf_counter() - t_exec0, 4),
            }
        else:
            if callable(script_or_callable):
                cmd = [sys.executable, "-c", "print('local callable completed dry-run')"]
            elif is_paid:
                assert script_path is not None
                cmd = ["python3", f"{remote_dir}/code/{script_path.name}", *list(args)]
            else:
                assert script_path is not None
                cmd = [sys.executable, str(stage_dir / "code" / script_path.name), *list(args)]

            with WatchdogTeardown(timeout_s=float(timeout_s) + 30.0) as wd:
                exec_res = adapter.execute(cmd, handle=handle, env=remote_env, timeout_s=float(timeout_s), watchdog=wd)
                pulled = adapter.pull(list(result_paths), local_pull, handle=handle)
                if handle is not None:
                    adapter.teardown(handle)
                    teardown_called = True

        wall_s = float(exec_res.get("wall_s", time.perf_counter() - t_all))
        rc = int(exec_res.get("returncode", 1))
        status_str = "dry_run" if dry_run_only else ("ok" if rc == 0 else "failed")
        actual_cost = 0.0
        if not dry_run_only:
            actual_cost = eff_ledger.record(
                jname,
                gpu if is_paid else "local",
                bid,
                wall_s,
                status_str,
                backend=bname,
                session_id=session_id,
                metadata={"closure_count": len(records), "returncode": rc},
            )
        return JobResult(
            job_name=jname,
            backend=bname,
            gpu=gpu,
            status=status_str,
            dry_run_only=dry_run_only,
            returncode=rc,
            estimated_cost_usd=est_usd,
            actual_cost_usd=actual_cost,
            wall_s=round(wall_s, 4),
            closure_count=len(records),
            staged_dir=str(stage_dir),
            offline_index_path=str(idx_path),
            pulled_files=tuple(str(p) for p in pulled),
            teardown_called=teardown_called,
            stdout=str(exec_res.get("stdout", "")),
            stderr=str(exec_res.get("stderr", "")),
            records=tuple(records),
        )
    except Exception as exc:
        if handle is not None and not teardown_called:
            try:
                adapter.teardown(handle)
                teardown_called = True
            except Exception:
                pass
        recorded_err_cost = 0.0
        if not dry_run_only:
            try:
                bid = hashlib.sha256(f"{jname}:{bname}:{gpu}:err".encode("utf-8")).hexdigest()[:12]
                recorded_err_cost = eff_ledger.record(
                    jname,
                    gpu if is_paid else "local",
                    bid,
                    time.perf_counter() - t_all,
                    "error",
                    backend=bname,
                    session_id=session_id,
                    metadata={"error": f"{type(exc).__name__}: {exc}"},
                )
            except Exception:
                pass
        return JobResult(
            job_name=jname,
            backend=bname,
            gpu=gpu,
            status="error",
            dry_run_only=dry_run_only,
            returncode=1,
            estimated_cost_usd=est_usd,
            actual_cost_usd=recorded_err_cost,
            wall_s=round(time.perf_counter() - t_all, 4),
            closure_count=0,
            staged_dir=str(stage_dir),
            offline_index_path=str(stage_dir / "offline_index.json") if (stage_dir / "offline_index.json").is_file() else "",
            pulled_files=(),
            teardown_called=teardown_called,
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        if ptxas_tmp_dir is not None:
            shutil.rmtree(ptxas_tmp_dir, ignore_errors=True)
        if created_tmp and not keep_staged:
            shutil.rmtree(base_dir, ignore_errors=True)


__all__ = [
    "JobResult",
    "JobSpec",
    "run",
]
