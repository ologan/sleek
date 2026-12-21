# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-dependency Perfetto / ``chrome://tracing`` JSON builder shared across Sleek traces (Layer 1)."""
from __future__ import annotations

import contextlib
import json
import os
import threading
from pathlib import Path
from typing import Any

__all__ = ["ChromeTraceBuilder"]


class ChromeTraceBuilder:
    """Structured builder for Perfetto / ``chrome://tracing`` JSON files with atomic disk writes.

    Supports process/thread metadata (``ph="M"``), per-Green-Context spatial swimlanes, complete
    duration spans (``ph="X"``), counter tracks (``ph="C"``) including static-slab VRAM MiB tracks,
    and arbitrary ``otherData`` metadata. Pure stdlib (zero PyTorch or CUDA imports).
    """

    def __init__(
        self,
        process_name: str,
        *,
        pid: int = 1,
        display_time_unit: str = "ms",
        generator: str = "sleek",
    ) -> None:
        self.pid = int(pid)
        self.display_time_unit = str(display_time_unit)
        self._events: list[dict[str, Any]] = [
            {
                "name": "process_name",
                "ph": "M",
                "pid": self.pid,
                "tid": 0,
                "args": {"name": str(process_name)},
            }
        ]
        self._other_data: dict[str, Any] = {"generator": str(generator)}
        self._thread_names: dict[int, str] = {}
        self._gc_tids: dict[int, int] = {}
        self._gc_cursors: dict[int, float] = {}
        self._next_gc_tid: int = 10

    def add_thread(self, tid: int, name: str) -> int:
        """Register a thread/swimlane metadata event (idempotent per ``tid``)."""
        t = int(tid)
        if t not in self._thread_names:
            self._thread_names[t] = str(name)
            self._events.append(
                {
                    "name": "thread_name",
                    "ph": "M",
                    "pid": self.pid,
                    "tid": t,
                    "args": {"name": str(name)},
                }
            )
        return t

    def ensure_green_ctx_lane(
        self,
        green_ctx_id: int,
        *,
        sm_count: int | None = None,
        locality_domain: int | None = None,
    ) -> int:
        """Return the dedicated swimlane ``tid`` for ``green_ctx_id``, creating it once."""
        gc_id = int(green_ctx_id)
        tid = self._gc_tids.get(gc_id)
        if tid is None:
            tid = self._next_gc_tid
            self._next_gc_tid += 1
            self._gc_tids[gc_id] = tid
            self._gc_cursors[gc_id] = 0.0
            dom_s = f", domain {locality_domain}" if locality_domain is not None else ""
            self.add_thread(tid, f"GreenCtx #{gc_id} ({sm_count} SMs{dom_s})")
        return tid

    def advance_green_ctx_cursor(self, green_ctx_id: int, dur_us: float) -> float:
        """Return the current timestamp (us) for ``green_ctx_id`` and advance it by ``dur_us``."""
        gc_id = int(green_ctx_id)
        ts = self._gc_cursors.get(gc_id, 0.0)
        self._gc_cursors[gc_id] = ts + float(dur_us)
        return ts

    def add_duration(
        self,
        name: str,
        *,
        cat: str,
        tid: int,
        ts_us: float,
        dur_us: float,
        args: dict[str, Any] | None = None,
    ) -> None:
        """Append a complete duration event (``ph="X"``)."""
        ev: dict[str, Any] = {
            "name": str(name),
            "cat": str(cat),
            "ph": "X",
            "pid": self.pid,
            "tid": int(tid),
            "ts": round(float(ts_us), 4),
            "dur": round(float(dur_us), 4),
        }
        if args is not None:
            ev["args"] = dict(args)
        self._events.append(ev)

    def add_counter(
        self,
        name: str,
        *,
        tid: int,
        ts_us: float,
        args: dict[str, Any],
    ) -> None:
        """Append a counter sample event (``ph="C"``)."""
        self._events.append(
            {
                "name": str(name),
                "ph": "C",
                "pid": self.pid,
                "tid": int(tid),
                "ts": round(float(ts_us), 4),
                "args": dict(args),
            }
        )

    def add_vram_counter(
        self,
        *,
        tid: int,
        ts_us: float,
        live_bytes: int,
        op: str,
        track_name: str = "Static Slab Live VRAM (MiB)",
    ) -> None:
        """Record a live-VRAM counter sample in MiB + exact byte count."""
        self.add_counter(
            track_name,
            tid=tid,
            ts_us=ts_us,
            args={
                "live_mib": round(float(live_bytes) / float(1 << 20), 4),
                "live_bytes": int(live_bytes),
                "op": str(op),
            },
        )

    def set_other_data(self, key: str, value: Any) -> None:
        """Attach one metadata key under ``otherData``."""
        self._other_data[str(key)] = value

    def update_other_data(self, mapping: dict[str, Any]) -> None:
        """Merge a dict of metadata keys into ``otherData``."""
        self._other_data.update(mapping)

    def to_dict(self) -> dict[str, Any]:
        """Return the complete JSON-serializable Chrome trace payload."""
        return {
            "traceEvents": list(self._events),
            "displayTimeUnit": self.display_time_unit,
            "otherData": dict(self._other_data),
        }

    def write(self, path: str | Path) -> Path:
        """Atomically write the Perfetto / Chrome trace JSON to ``path``."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f"{out.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        try:
            tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
            os.replace(tmp, out)
        except Exception:
            with contextlib.suppress(OSError):
                tmp.unlink()
            raise
        return out
