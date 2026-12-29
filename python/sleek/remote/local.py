# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Local GPU execution backend (``$0.00``) for ``sleek.remote`` bundles — exercises the exact remote runner."""
from __future__ import annotations

import time

from .budget import BudgetLedger
from .bundle import Bundle
from .runner import Verdict, run_bundle_watched


class LocalBackend:
    """Runs ``Bundle`` locally via the watchdog-guarded standalone ``runner.py`` at ``$0.00``."""

    def __init__(self, *, ledger: BudgetLedger | None = None, runtime_libs: list[str] | None = None):
        self.ledger = ledger
        self.runtime_libs = runtime_libs

    def _resolve_libs(self) -> list[str]:
        if self.runtime_libs is not None:
            return list(self.runtime_libs)
        from .._kernel_store import _runtime_libraries
        return list(_runtime_libraries())

    def run(self, bundle: Bundle, *, job: str = "local", timeout_s: float = 30.0) -> Verdict:
        t0 = time.perf_counter()
        v = run_bundle_watched(bundle.archive_bytes, timeout_s=timeout_s, runtime_libs=self._resolve_libs())
        wall_s = time.perf_counter() - t0
        if self.ledger is not None:
            self.ledger.record(job, "local", bundle.bundle_id, wall_s, v.status)
        return v
