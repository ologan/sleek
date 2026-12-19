# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Hard-capped remote GPU spend ledger (writes a Markdown spend ledger table)."""
from __future__ import annotations

import datetime as _dt
import re
from pathlib import Path

from sleek.dsl._core.paths import sleek_home

# Modal per-second GPU rates (USD/s)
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


def default_ledger_path() -> Path:
    """Default per-user spend ledger path under ``$SLEEK_HOME``."""
    return Path(sleek_home()) / "modal_ledger.md"


def estimate_cost_usd(gpu: str, seconds: float) -> float:
    """Return estimated USD cost for ``seconds`` on ``gpu``."""
    rate = PRICES.get(gpu, 0.0025)
    return round(rate * max(0.0, float(seconds)), 6)


class BudgetExceededError(RuntimeError):
    """Raised before launching any remote job that would breach the configured USD spend cap."""


class BudgetLedger:
    """Append-only spend ledger enforcing a hard USD cap across remote runs."""

    HEADER = (
        "# Modal GPU Spend Ledger\n\n"
        "| Timestamp (UTC) | Job | GPU | Bundle ID | Wall (s) | Rate ($/s) | Cost ($) | Cumulative ($) | Status |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---|\n"
    )

    def __init__(self, path: str | Path | None = None, *, cap_usd: float = 0.50):
        self.path = Path(path) if path is not None else default_ledger_path()
        self.cap_usd = float(cap_usd)

    def spent_usd(self) -> float:
        if not self.path.exists():
            return 0.0
        total = 0.0
        for ln in self.path.read_text(encoding="utf-8").splitlines():
            if not ln.startswith("| 20"):
                continue
            parts = [p.strip() for p in ln.strip("|").split("|")]
            if len(parts) >= 7:
                m = re.search(r"([0-9]+(?:\.[0-9]+)?)", parts[6])
                if m:
                    total += float(m.group(1))
        return round(total, 6)

    def remaining_usd(self) -> float:
        return round(max(0.0, self.cap_usd - self.spent_usd()), 6)

    def check(self, gpu: str, estimated_max_seconds: float) -> float:
        """Raise ``BudgetExceededError`` if launching this job could exceed ``cap_usd``."""
        est = estimate_cost_usd(gpu, estimated_max_seconds)
        spent = self.spent_usd()
        if spent >= self.cap_usd or (spent + est) > self.cap_usd:
            raise BudgetExceededError(
                f"Modal budget cap reached: spent=${spent:.4f}, est_max=${est:.4f}, cap=${self.cap_usd:.2f} "
                f"(gpu={gpu}, max_s={estimated_max_seconds:.1f}s)"
            )
        return est

    def record(self, job: str, gpu: str, bundle_id: str, wall_s: float, status: str) -> float:
        """Append one completed job row and return its billed cost in USD."""
        rate = PRICES.get(gpu, 0.0025)
        cost = round(rate * max(0.0, float(wall_s)), 6)
        cum = round(self.spent_usd() + cost, 6)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text(self.HEADER, encoding="utf-8")
        ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        row = f"| {ts} | {job} | {gpu} | `{bundle_id[:12]}` | {wall_s:.2f} | {rate:.4f} | ${cost:.4f} | ${cum:.4f} | {status} |\n"
        with self.path.open("a", encoding="utf-8") as f:
            f.write(row)
        return cost

    def summary(self, *, recent: int = 10) -> dict:
        """Return a structured summary of spend, per-GPU breakdown, and recent entries."""
        rows: list[dict] = []
        by_gpu: dict[str, dict] = {}
        total = 0.0
        if self.path.exists():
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
                gpu = parts[2]
                entry = {
                    "timestamp_utc": parts[0],
                    "job": parts[1],
                    "gpu": gpu,
                    "bundle_id": parts[3].strip("`"),
                    "wall_s": wall_s,
                    "cost_usd": round(cost, 6),
                    "status": parts[8],
                }
                rows.append(entry)
                total += cost
                g = by_gpu.setdefault(gpu, {"runs": 0, "wall_s": 0.0, "cost_usd": 0.0})
                g["runs"] += 1
                g["wall_s"] = round(g["wall_s"] + wall_s, 2)
                g["cost_usd"] = round(g["cost_usd"] + cost, 6)
        total = round(total, 6)
        return {
            "ledger_path": str(self.path),
            "exists": self.path.exists(),
            "cap_usd": self.cap_usd,
            "spent_usd": total,
            "remaining_usd": round(max(0.0, self.cap_usd - total), 6),
            "runs": len(rows),
            "by_gpu": by_gpu,
            "recent": rows[-int(recent) :] if recent > 0 else [],
        }
