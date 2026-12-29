# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Hard-capped remote GPU spend ledger v2 (``flock``-protected JSONL + Markdown view).

Enforces mandatory ``max_usd`` caps (per-run, per-session, and lifetime), models realistic
startup overhead and minimum-billing increments across Modal, Vast.ai, and Verda rates,
and provides a ``WatchdogTeardown`` helper so failed or timed-out jobs always clean up.
Never reads or modifies cloud credentials, config files, or API keys.
"""
from __future__ import annotations

import datetime as _dt
import fcntl
import json
import math
import os
import re
import threading
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sleek.dsl._core.paths import sleek_home

# Legacy Modal per-second GPU rates (USD/s) retained for backward compatibility.
PRICES: dict[str, float] = {
    "B200": 0.0021,
    "B300": 0.0025,
    "H200": 0.001261,
    "H100": 0.001097,
    "A100": 0.000583,
    "L4": 0.000222,
    "local": 0.0,
    "dry": 0.0,
}

# Backend rate cards: per-second USD rate, startup overhead (s), minimum billable (s), billing step (s).
BACKEND_RATES: dict[str, dict[str, dict[str, float]]] = {
    "modal": {
        "B200": {"rate_usd_per_s": 0.0021, "startup_overhead_s": 60.0, "min_bill_s": 10.0, "billing_step_s": 1.0},
        "B300": {"rate_usd_per_s": 0.0025, "startup_overhead_s": 65.0, "min_bill_s": 10.0, "billing_step_s": 1.0},
        "H200": {"rate_usd_per_s": 0.001261, "startup_overhead_s": 45.0, "min_bill_s": 10.0, "billing_step_s": 1.0},
        "H100": {"rate_usd_per_s": 0.001097, "startup_overhead_s": 40.0, "min_bill_s": 10.0, "billing_step_s": 1.0},
        "A100": {"rate_usd_per_s": 0.000583, "startup_overhead_s": 35.0, "min_bill_s": 10.0, "billing_step_s": 1.0},
        "L4": {"rate_usd_per_s": 0.000222, "startup_overhead_s": 30.0, "min_bill_s": 10.0, "billing_step_s": 1.0},
    },
    "vastai": {
        "B200": {"rate_usd_per_s": 0.001389, "startup_overhead_s": 120.0, "min_bill_s": 60.0, "billing_step_s": 1.0},
        "B300": {"rate_usd_per_s": 0.001667, "startup_overhead_s": 120.0, "min_bill_s": 60.0, "billing_step_s": 1.0},
        "H200": {"rate_usd_per_s": 0.000972, "startup_overhead_s": 90.0, "min_bill_s": 60.0, "billing_step_s": 1.0},
        "H100": {"rate_usd_per_s": 0.000694, "startup_overhead_s": 90.0, "min_bill_s": 60.0, "billing_step_s": 1.0},
        "A100": {"rate_usd_per_s": 0.000333, "startup_overhead_s": 60.0, "min_bill_s": 60.0, "billing_step_s": 1.0},
        "RTX5090": {"rate_usd_per_s": 0.00025, "startup_overhead_s": 60.0, "min_bill_s": 60.0, "billing_step_s": 1.0},
        "RTX5070Ti": {"rate_usd_per_s": 0.000125, "startup_overhead_s": 60.0, "min_bill_s": 60.0, "billing_step_s": 1.0},
    },
    "verda": {
        "B200": {"rate_usd_per_s": 0.001528, "startup_overhead_s": 90.0, "min_bill_s": 60.0, "billing_step_s": 60.0},
        "B300": {"rate_usd_per_s": 0.001806, "startup_overhead_s": 90.0, "min_bill_s": 60.0, "billing_step_s": 60.0},
        "H200": {"rate_usd_per_s": 0.000914, "startup_overhead_s": 75.0, "min_bill_s": 60.0, "billing_step_s": 60.0},
        "H100": {"rate_usd_per_s": 0.000722, "startup_overhead_s": 75.0, "min_bill_s": 60.0, "billing_step_s": 60.0},
        "A100": {"rate_usd_per_s": 0.000389, "startup_overhead_s": 60.0, "min_bill_s": 60.0, "billing_step_s": 60.0},
    },
    "local": {
        "local": {"rate_usd_per_s": 0.0, "startup_overhead_s": 0.0, "min_bill_s": 0.0, "billing_step_s": 0.0},
        "dry": {"rate_usd_per_s": 0.0, "startup_overhead_s": 0.0, "min_bill_s": 0.0, "billing_step_s": 0.0},
        "RTX5070Ti": {"rate_usd_per_s": 0.0, "startup_overhead_s": 0.0, "min_bill_s": 0.0, "billing_step_s": 0.0},
        "RTX5090": {"rate_usd_per_s": 0.0, "startup_overhead_s": 0.0, "min_bill_s": 0.0, "billing_step_s": 0.0},
    },
}


def _normalize_backend(backend: str | None) -> str:
    raw = (backend or "modal").strip().lower()
    if ":" in raw:
        raw = raw.split(":", 1)[0].strip()
    aliases = {"vast": "vastai", "vast.ai": "vastai", "local": "local", "dry": "local", "verda": "verda", "modal": "modal"}
    return aliases.get(raw, raw)


def _normalize_gpu_key(gpu: str) -> str:
    raw = (gpu or "").strip()
    low = raw.lower()
    if low in ("local", "dry"):
        return low
    canonical = {
        "b200": "B200",
        "b300": "B300",
        "h200": "H200",
        "h100": "H100",
        "a100": "A100",
        "l4": "L4",
        "rtx5090": "RTX5090",
        "rtx_5090": "RTX5090",
        "5090": "RTX5090",
        "rtx5070ti": "RTX5070Ti",
        "rtx_5070ti": "RTX5070Ti",
        "rtx5070_ti": "RTX5070Ti",
        "5070ti": "RTX5070Ti",
    }
    return canonical.get(low.replace(" ", ""), raw.upper())


def _is_finite_positive_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and float(val) > 0.0


def _is_finite_nonneg_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and float(val) >= 0.0


def _require_nonneg_finite(val: Any, name: str) -> float:
    if not _is_finite_nonneg_number(val):
        raise ValueError(f"{name} must be a finite non-negative number (not bool/NaN/Inf), got {val!r}")
    return float(val)


def _require_pos_finite(val: Any, name: str) -> float:
    if not _is_finite_positive_number(val):
        raise ValueError(f"{name} must be a finite positive number (not bool/NaN/Inf), got {val!r}")
    return float(val)


def _escape_md_cell(val: Any) -> str:
    return str(val).replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def rate_info(gpu: str, *, backend: str = "modal") -> dict[str, float]:
    """Return rate card dictionary for ``(backend, gpu)``."""
    bkey = _normalize_backend(backend)
    gkey = _normalize_gpu_key(gpu)
    if gkey in ("local", "dry") or bkey == "local":
        return {"rate_usd_per_s": 0.0, "startup_overhead_s": 0.0, "min_bill_s": 0.0, "billing_step_s": 0.0}
    card = BACKEND_RATES.get(bkey, {}).get(gkey)
    if card is not None:
        return dict(card)
    fallback_rate = PRICES.get(gkey, 0.0025)
    return {"rate_usd_per_s": fallback_rate, "startup_overhead_s": 60.0, "min_bill_s": 10.0, "billing_step_s": 1.0}


def default_ledger_path() -> Path:
    """Default per-user spend ledger path under ``$SLEEK_HOME``."""
    return Path(sleek_home()) / "modal_ledger.md"


def estimate_cost_usd(gpu: str, seconds: float, *, backend: str = "modal") -> float:
    """Return raw linear USD cost for ``seconds`` on ``gpu`` (backward-compatible default)."""
    secs = _require_nonneg_finite(seconds, "seconds")
    if (gpu or "").strip().lower() in ("local", "dry") or _normalize_backend(backend) == "local":
        return 0.0
    rate = rate_info(gpu, backend=backend)["rate_usd_per_s"]
    return round(rate * secs, 6)


def estimate_job_cost_usd(
    gpu: str,
    seconds: float,
    *,
    backend: str = "modal",
    include_startup: bool = True,
    rate_override_usd_per_s: float | None = None,
) -> dict[str, Any]:
    """Estimate realistic billed cost including startup overhead, minimum billing, and step rounding."""
    bkey = _normalize_backend(backend)
    gkey = _normalize_gpu_key(gpu)
    info = rate_info(gkey, backend=bkey)
    if rate_override_usd_per_s is not None:
        info["rate_usd_per_s"] = _require_nonneg_finite(rate_override_usd_per_s, "rate_override_usd_per_s")
    run_s = _require_nonneg_finite(seconds, "seconds")
    startup_s = info["startup_overhead_s"] if (include_startup and info["rate_usd_per_s"] > 0.0) else 0.0
    raw_total_s = run_s + startup_s
    billed_s = raw_total_s
    if info["rate_usd_per_s"] > 0.0:
        billed_s = max(billed_s, info["min_bill_s"])
        step = info["billing_step_s"]
        if step > 0.0 and billed_s > 0.0:
            billed_s = math.ceil(billed_s / step) * step
    cost = round(info["rate_usd_per_s"] * billed_s, 6)
    return {
        "backend": bkey,
        "gpu": gkey,
        "rate_usd_per_s": info["rate_usd_per_s"],
        "hourly_usd": round(info["rate_usd_per_s"] * 3600.0, 4),
        "run_s": round(run_s, 3),
        "startup_overhead_s": round(startup_s, 3),
        "min_bill_s": round(info["min_bill_s"], 3),
        "billing_step_s": round(info["billing_step_s"], 3),
        "billed_s": round(billed_s, 3),
        "cost_usd": cost,
    }


class BudgetExceededError(RuntimeError):
    """Raised before launching any remote job that would breach the configured USD spend cap."""


def _reject_json_constant(val: str) -> Any:
    raise RuntimeError(f"Non-finite JSON constant in spend ledger: {val!r}")


def _validate_ledger_row(obj: dict[str, Any], path: Path, lineno: int) -> dict[str, Any]:
    for field_nm in ("cost_usd", "wall_s", "rate_usd_per_s"):
        if field_nm in obj:
            raw_v = obj[field_nm]
            if not _is_finite_nonneg_number(raw_v):
                raise RuntimeError(
                    f"Invalid {field_nm}={raw_v!r} in spend ledger {path}:{lineno} "
                    "(expected finite non-negative non-bool number)"
                )
    return obj


class BudgetLedger:
    """Append-only spend ledger (``flock``-protected JSONL + Markdown view) enforcing hard USD caps."""

    HEADER = (
        "# Modal GPU Spend Ledger\n\n"
        "| Timestamp (UTC) | Job | GPU | Bundle ID | Wall (s) | Rate ($/s) | Cost ($) | Cumulative ($) | Status |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---|\n"
    )

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        cap_usd: float = 0.50,
        jsonl_path: str | Path | None = None,
        session_id: str | None = None,
        session_cap_usd: float | None = None,
        lifetime_cap_usd: float | None = None,
        max_run_usd: float | None = None,
    ):
        base = Path(path) if path is not None else default_ledger_path()
        if base.suffix.lower() == ".jsonl":
            self.jsonl_path = base
            self.path = base.with_suffix(".md")
        else:
            self.path = base
            self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else base.with_suffix(".jsonl")
        self.lock_path = self.jsonl_path.with_suffix(self.jsonl_path.suffix + ".lock")
        self.cap_usd = _require_pos_finite(cap_usd, "cap_usd")
        self.session_id = str(session_id) if session_id is not None else "default"
        self.session_cap_usd = _require_pos_finite(session_cap_usd, "session_cap_usd") if session_cap_usd is not None else None
        self.lifetime_cap_usd = _require_pos_finite(lifetime_cap_usd, "lifetime_cap_usd") if lifetime_cap_usd is not None else None
        self.max_run_usd = _require_pos_finite(max_run_usd, "max_run_usd") if max_run_usd is not None else None

    @contextmanager
    def _locked(self, *, create: bool = False):
        if not create and not self.lock_path.exists():
            yield
            return
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def _parse_md_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        if not self.path.exists():
            return rows
        for ln in self.path.read_text(encoding="utf-8").splitlines():
            if not ln.startswith("| 20"):
                continue
            parts = [p.strip() for p in ln.strip("|").split("|")]
            if len(parts) < 9:
                continue
            m_cost = re.search(r"([0-9]+(?:\.[0-9]+)?)", parts[6])
            cost = float(m_cost.group(1)) if m_cost else 0.0
            try:
                wall_s = float(parts[4])
            except ValueError:
                wall_s = 0.0
            try:
                rate = float(parts[5])
            except ValueError:
                rate = 0.0
            rows.append(
                {
                    "schema": "sleek.ledger.v2",
                    "timestamp_utc": parts[0],
                    "job": parts[1],
                    "backend": "modal" if parts[2] not in ("local", "dry") else "local",
                    "gpu": parts[2],
                    "bundle_id": parts[3].strip("`"),
                    "wall_s": wall_s,
                    "rate_usd_per_s": rate,
                    "cost_usd": round(cost, 6),
                    "status": parts[8],
                    "session_id": "legacy",
                }
            )
        return rows

    def _read_jsonl_rows(self) -> list[dict[str, Any]]:
        if not self.jsonl_path.exists():
            return []
        out: list[dict[str, Any]] = []
        for lineno, raw in enumerate(self.jsonl_path.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line, parse_constant=_reject_json_constant)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Corrupt or truncated spend ledger JSONL at {self.jsonl_path}:{lineno}: {exc}"
                ) from exc
            if not isinstance(obj, dict):
                raise RuntimeError(f"Expected JSON object in spend ledger at {self.jsonl_path}:{lineno}")
            out.append(_validate_ledger_row(obj, self.jsonl_path, lineno))
        return out

    def _load_rows_unlocked(self) -> list[dict[str, Any]]:
        if self.jsonl_path.exists():
            return self._read_jsonl_rows()
        return self._parse_md_rows()

    def read_entries(self) -> list[dict[str, Any]]:
        """Return all ledger entries under ``flock``."""
        with self._locked():
            return self._load_rows_unlocked()

    def _spent_unlocked(self, rows: list[dict[str, Any]], *, session_id: str | None = None) -> float:
        total = 0.0
        for r in rows:
            if session_id is not None and r.get("session_id") != session_id:
                continue
            total += float(r.get("cost_usd", 0.0))
        return round(total, 6)

    def spent_usd(self, *, session_id: str | None = None) -> float:
        with self._locked():
            return self._spent_unlocked(self._load_rows_unlocked(), session_id=session_id)

    def remaining_usd(self, *, session_id: str | None = None) -> float:
        sid = session_id if session_id is not None else self.session_id
        with self._locked():
            rows = self._load_rows_unlocked()
            spent_total = self._spent_unlocked(rows)
            rem = self.cap_usd - spent_total
            if self.lifetime_cap_usd is not None:
                rem = min(rem, self.lifetime_cap_usd - spent_total)
            if self.session_cap_usd is not None:
                rem = min(rem, self.session_cap_usd - self._spent_unlocked(rows, session_id=sid))
        return round(max(0.0, rem), 6)

    def check(
        self,
        gpu: str,
        estimated_max_seconds: float,
        *,
        backend: str = "modal",
        include_startup: bool = False,
        session_id: str | None = None,
        max_run_usd: float | None = None,
        require_cap: bool = False,
    ) -> float:
        """Raise ``BudgetExceededError`` if launching this job could breach run, session, or lifetime caps."""
        max_s = _require_nonneg_finite(estimated_max_seconds, "estimated_max_seconds")
        if include_startup:
            est = float(estimate_job_cost_usd(gpu, max_s, backend=backend, include_startup=True)["cost_usd"])
        else:
            est = estimate_cost_usd(gpu, max_s, backend=backend)
        run_cap = max_run_usd if max_run_usd is not None else self.max_run_usd
        if run_cap is not None:
            run_cap = _require_pos_finite(run_cap, "max_run_usd")
        is_paid = _normalize_backend(backend) != "local" and _normalize_gpu_key(gpu) not in ("local", "dry")
        if require_cap and is_paid and run_cap is None:
            raise ValueError("Paid remote jobs require an explicit positive max_usd cap")
        sid = session_id if session_id is not None else self.session_id
        with self._locked():
            rows = self._load_rows_unlocked()
            spent = self._spent_unlocked(rows)
            if run_cap is not None and est > float(run_cap):
                raise BudgetExceededError(
                    f"Per-run budget cap exceeded: est_max=${est:.4f} > max_run_usd=${float(run_cap):.4f} "
                    f"(backend={backend}, gpu={gpu}, max_s={estimated_max_seconds:.1f}s)"
                )
            if spent >= self.cap_usd or (spent + est) > self.cap_usd:
                raise BudgetExceededError(
                    f"Modal budget cap reached: spent=${spent:.4f}, est_max=${est:.4f}, cap=${self.cap_usd:.2f} "
                    f"(gpu={gpu}, max_s={estimated_max_seconds:.1f}s)"
                )
            if self.lifetime_cap_usd is not None and (spent >= self.lifetime_cap_usd or (spent + est) > self.lifetime_cap_usd):
                raise BudgetExceededError(
                    f"Lifetime budget cap reached: spent=${spent:.4f}, est_max=${est:.4f}, "
                    f"lifetime_cap=${self.lifetime_cap_usd:.2f}"
                )
            if self.session_cap_usd is not None:
                sess_spent = self._spent_unlocked(rows, session_id=sid)
                if sess_spent >= self.session_cap_usd or (sess_spent + est) > self.session_cap_usd:
                    raise BudgetExceededError(
                        f"Session budget cap reached ({sid}): session_spent=${sess_spent:.4f}, "
                        f"est_max=${est:.4f}, session_cap=${self.session_cap_usd:.2f}"
                    )
        return est

    def check_job(
        self,
        gpu: str,
        estimated_max_seconds: float,
        *,
        backend: str = "modal",
        max_run_usd: float | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Validate a paid remote job with startup overhead, min billing, and mandatory ``max_run_usd``."""
        est_info = estimate_job_cost_usd(gpu, estimated_max_seconds, backend=backend, include_startup=True)
        self.check(
            gpu,
            estimated_max_seconds,
            backend=backend,
            include_startup=True,
            session_id=session_id,
            max_run_usd=max_run_usd,
            require_cap=True,
        )
        return est_info

    def _render_md_unlocked(self, rows: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = [self.HEADER]
        cum = 0.0
        for r in rows:
            cost = float(r.get("cost_usd", 0.0))
            cum = round(cum + cost, 6)
            ts = _escape_md_cell(r.get("timestamp_utc", ""))
            job = _escape_md_cell(r.get("job", ""))
            gpu = _escape_md_cell(r.get("gpu", ""))
            bid = _escape_md_cell(str(r.get("bundle_id", ""))[:12])
            wall_s = float(r.get("wall_s", 0.0))
            rate = float(r.get("rate_usd_per_s", 0.0))
            status = _escape_md_cell(r.get("status", ""))
            lines.append(
                f"| {ts} | {job} | {gpu} | `{bid}` | {wall_s:.2f} | {rate:.4f} | ${cost:.4f} | ${cum:.4f} | {status} |\n"
            )
        tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        tmp.write_text("".join(lines), encoding="utf-8")
        os.replace(tmp, self.path)

    def render_markdown(self) -> Path:
        """Atomically render the Markdown ledger view from JSONL entries under ``flock``."""
        with self._locked():
            rows = self._load_rows_unlocked()
            self._render_md_unlocked(rows)
        return self.path

    def record(
        self,
        job: str,
        gpu: str,
        bundle_id: str,
        wall_s: float,
        status: str,
        *,
        backend: str = "modal",
        session_id: str | None = None,
        cost_usd_override: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> float:
        """Append one completed job record under ``flock`` to JSONL and update the Markdown view."""
        wall_val = _require_nonneg_finite(wall_s, "wall_s")
        bkey = "local" if (gpu or "").strip().lower() in ("local", "dry") else _normalize_backend(backend)
        rate = rate_info(gpu, backend=bkey)["rate_usd_per_s"]
        if cost_usd_override is not None:
            cost = round(_require_nonneg_finite(cost_usd_override, "cost_usd_override"), 6)
        else:
            cost = round(rate * wall_val, 6)
        sid = session_id if session_id is not None else self.session_id
        ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        entry: dict[str, Any] = {
            "schema": "sleek.ledger.v2",
            "timestamp_utc": ts,
            "job": str(job),
            "backend": bkey,
            "gpu": str(gpu),
            "bundle_id": str(bundle_id)[:12],
            "wall_s": round(max(0.0, float(wall_s)), 4),
            "rate_usd_per_s": rate,
            "cost_usd": cost,
            "status": str(status),
            "session_id": sid,
        }
        if metadata:
            entry["metadata"] = dict(metadata)

        with self._locked(create=True):
            # Migrate any pre-existing legacy Markdown rows into JSONL on first v2 write so spend is never lost.
            rows = self._load_rows_unlocked()
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            if not self.jsonl_path.exists():
                tmp_j = self.jsonl_path.with_name(f".{self.jsonl_path.name}.{os.getpid()}.tmp")
                with tmp_j.open("w", encoding="utf-8") as jf:
                    for old in rows:
                        jf.write(json.dumps(old, sort_keys=True) + "\n")
                    jf.write(json.dumps(entry, sort_keys=True) + "\n")
                    jf.flush()
                    os.fsync(jf.fileno())
                os.replace(tmp_j, self.jsonl_path)
            else:
                with self.jsonl_path.open("a", encoding="utf-8") as jf:
                    jf.write(json.dumps(entry, sort_keys=True) + "\n")
                    jf.flush()
                    os.fsync(jf.fileno())
            rows.append(entry)
            self._render_md_unlocked(rows)
        return cost

    def summary(self, *, recent: int = 10) -> dict[str, Any]:
        """Return a structured summary of spend, per-GPU/backend breakdown, and recent entries."""
        with self._locked():
            rows = self._load_rows_unlocked()
        by_gpu: dict[str, dict[str, Any]] = {}
        by_backend: dict[str, dict[str, Any]] = {}
        by_session: dict[str, float] = {}
        total = 0.0
        for r in rows:
            cost = float(r.get("cost_usd", 0.0))
            wall_s = float(r.get("wall_s", 0.0))
            gpu = str(r.get("gpu", ""))
            bkey = str(r.get("backend", "modal"))
            sid = str(r.get("session_id", "default"))
            total += cost
            g = by_gpu.setdefault(gpu, {"runs": 0, "wall_s": 0.0, "cost_usd": 0.0})
            g["runs"] += 1
            g["wall_s"] = round(g["wall_s"] + wall_s, 2)
            g["cost_usd"] = round(g["cost_usd"] + cost, 6)
            b = by_backend.setdefault(bkey, {"runs": 0, "wall_s": 0.0, "cost_usd": 0.0})
            b["runs"] += 1
            b["wall_s"] = round(b["wall_s"] + wall_s, 2)
            b["cost_usd"] = round(b["cost_usd"] + cost, 6)
            by_session[sid] = round(by_session.get(sid, 0.0) + cost, 6)
        total = round(total, 6)
        rem = max(0.0, self.cap_usd - total)
        if self.lifetime_cap_usd is not None:
            rem = min(rem, max(0.0, self.lifetime_cap_usd - total))
        return {
            "ledger_path": str(self.path),
            "jsonl_path": str(self.jsonl_path),
            "exists": self.path.exists() or self.jsonl_path.exists(),
            "cap_usd": self.cap_usd,
            "session_cap_usd": self.session_cap_usd,
            "lifetime_cap_usd": self.lifetime_cap_usd,
            "max_run_usd": self.max_run_usd,
            "spent_usd": total,
            "remaining_usd": round(rem, 6),
            "runs": len(rows),
            "by_gpu": by_gpu,
            "by_backend": by_backend,
            "by_session": by_session,
            "recent": rows[-int(recent) :] if recent > 0 else [],
        }


class WatchdogTeardown:
    """Idempotent LIFO teardown watchdog ensuring remote resources are released on error or timeout."""

    def __init__(self, *, timeout_s: float | None = None):
        self.timeout_s = float(timeout_s) if timeout_s is not None else None
        self._callbacks: list[tuple[str, Callable[[], Any]]] = []
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None
        self.triggered: bool = False
        self.reason: str = ""
        self.errors: list[str] = []

    def register(self, fn: Callable[[], Any], *, label: str = "") -> None:
        with self._lock:
            self._callbacks.append((label or getattr(fn, "__name__", "teardown"), fn))

    def arm(self, timeout_s: float | None = None) -> None:
        eff = self.timeout_s if timeout_s is None else float(timeout_s)
        if eff is None or eff <= 0:
            return
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            t = threading.Timer(eff, self.trigger, kwargs={"reason": f"timeout_after_{eff:.1f}s"})
            t.daemon = True
            self._timer = t
            t.start()

    def disarm(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None

    def trigger(self, *, reason: str = "manual") -> list[str]:
        with self._lock:
            if self.triggered:
                return list(self.errors)
            self.triggered = True
            self.reason = reason
            cbs = list(reversed(self._callbacks))
            self._callbacks.clear()
        self.disarm()
        errs: list[str] = []
        for label, fn in cbs:
            try:
                fn()
            except Exception as exc:
                errs.append(f"{label}: {type(exc).__name__}: {exc}")
        self.errors = errs
        return errs

    def __enter__(self) -> WatchdogTeardown:
        if self.timeout_s is not None and self.timeout_s > 0:
            self.arm(self.timeout_s)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self.trigger(reason=f"{exc_type.__name__}: {exc}")
        else:
            self.disarm()


__all__ = [
    "BACKEND_RATES",
    "PRICES",
    "BudgetExceededError",
    "BudgetLedger",
    "WatchdogTeardown",
    "default_ledger_path",
    "estimate_cost_usd",
    "estimate_job_cost_usd",
    "rate_info",
]
