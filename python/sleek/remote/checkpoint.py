# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Preemption-safe atomic ``Checkpointer`` for local and remote GPU jobs.

Guarantees:
  - Atomic saves via ``sleek.io.save`` (``os.replace``) for Sleek ``Tensor`` dicts and
    atomic ``tempfile`` + ``fsync`` + ``os.replace`` for NumPy/JSON state.
  - SIGTERM/SIGINT handler sets an async-signal-safe flag ONLY (never calls ``print()``,
    allocates locks, or performs I/O inside the signal handler).
  - Idempotent ``run_id`` layout and atomic ``latest.json`` commit pointer with SHA-256 integrity.
  - Optional post-commit remote volume sync hook invoked strictly outside signal context.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _safe_child_segment(val: Any, field: str) -> str:
    s = str(val or "").strip()
    if not s or s in (".", "..") or not _SAFE_SEGMENT_RE.match(s):
        raise ValueError(f"Unsafe checkpoint {field} segment: {val!r}")
    return s


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_sleek_tensor(obj: Any) -> bool:
    return (
        hasattr(obj, "is_contiguous")
        and hasattr(obj, "numel")
        and hasattr(obj, "dtype")
        and hasattr(obj, "numpy")
        and hasattr(obj, "is_cuda")
    )


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tmp: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp = fh.name
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        tmp = None
    finally:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass
    return path


def _atomic_save_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp = fh.name
            np.savez(fh, **{str(k): np.ascontiguousarray(v) for k, v in sorted(arrays.items())})
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        tmp = None
    finally:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass
    return path


@dataclass(frozen=True)
class CheckpointRecord:
    """Committed checkpoint descriptor returned by ``Checkpointer.save`` / ``resume``."""

    run_id: str
    step: int
    completed: bool
    checkpoint_dir: Path
    state_format: str
    state_file: Path | None
    state_sha256: str
    metadata: dict[str, Any]
    timestamp_unix: float


class Checkpointer:
    """Atomic, signal-safe, idempotent checkpointer with optional remote volume sync."""

    LATEST_NAME = "latest.json"

    def __init__(
        self,
        root: str | Path,
        run_id: str,
        *,
        sync_hook: Callable[[Path, dict[str, Any]], Any] | None = None,
        every_steps: int = 0,
    ):
        clean_id = str(run_id).strip()
        if not clean_id or "/" in clean_id or "\\" in clean_id or clean_id in (".", ".."):
            raise ValueError(f"Invalid checkpoint run_id: {run_id!r}")
        self.root = Path(root)
        self.run_id = clean_id
        self.run_dir = self.root / clean_id
        self.latest_path = self.run_dir / self.LATEST_NAME
        self.sync_hook = sync_hook
        self.every_steps = max(0, int(every_steps))
        # Async-signal-safe flags only — mutated by signal handler with zero I/O.
        self._preempt_requested: bool = False
        self._preempt_signal: int = 0
        self._prev_handlers: dict[int, Any] = {}
        self._handlers_installed: bool = False

    def _handle_signal(self, signum: int, _frame: Any) -> None:
        # STRICTLY async-signal-safe: flag assignment only (never print/log/lock/IO).
        self._preempt_requested = True
        self._preempt_signal = int(signum)

    def install_signal_handlers(self) -> None:
        if self._handlers_installed:
            return
        for sig in (signal.SIGTERM, signal.SIGINT):
            self._prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, self._handle_signal)
        self._handlers_installed = True

    def restore_signal_handlers(self) -> None:
        if not self._handlers_installed:
            return
        for sig, prev in self._prev_handlers.items():
            signal.signal(sig, prev)
        self._prev_handlers.clear()
        self._handlers_installed = False

    @property
    def preemption_requested(self) -> bool:
        return self._preempt_requested

    @property
    def preemption_signal(self) -> int:
        return self._preempt_signal

    def clear_preemption(self) -> None:
        self._preempt_requested = False
        self._preempt_signal = 0

    def __enter__(self) -> Checkpointer:
        self.install_signal_handlers()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.restore_signal_handlers()

    def should_save(self, step: int) -> bool:
        if self._preempt_requested:
            return True
        if self.every_steps > 0 and step > 0 and (step % self.every_steps) == 0:
            return True
        return False

    def save(
        self,
        step: int,
        tensors_or_state: Mapping[str, Any] | None = None,
        *,
        metadata: Mapping[str, Any] | None = None,
        completed: bool = False,
    ) -> CheckpointRecord:
        """Atomically persist checkpoint ``step`` and advance ``latest.json``."""
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError(f"Checkpoint step must be a non-negative int, got {step!r}")
        step_dir = self.run_dir / f"step_{step:08d}"
        step_dir.mkdir(parents=True, exist_ok=True)
        meta_dict = {str(k): v for k, v in (metadata or {}).items()}
        state_format = "metadata_only"
        state_file: Path | None = None
        state_sha = ""

        if tensors_or_state is not None and len(tensors_or_state) > 0:
            vals = list(tensors_or_state.values())
            if all(_is_sleek_tensor(v) for v in vals):
                from sleek.io import save as sleek_io_save

                state_file = step_dir / "tensors.safetensors"
                sleek_io_save(state_file, dict(tensors_or_state), metadata=meta_dict or None)
                state_format = "safetensors"
            elif all(isinstance(v, np.ndarray) for v in vals):
                state_file = step_dir / "state.npz"
                _atomic_save_npz(state_file, dict(tensors_or_state))
                state_format = "npz"
            else:
                state_file = step_dir / "state.json"
                _atomic_write_json(state_file, dict(tensors_or_state))
                state_format = "json"
            state_sha = _file_sha256(state_file)

        ts = time.time()
        manifest: dict[str, Any] = {
            "schema": "sleek.checkpoint.v1",
            "run_id": self.run_id,
            "step": step,
            "completed": bool(completed),
            "step_dir": step_dir.name,
            "state_format": state_format,
            "state_file": state_file.name if state_file is not None else "",
            "state_sha256": state_sha,
            "metadata": meta_dict,
            "timestamp_unix": ts,
        }
        _atomic_write_json(step_dir / "manifest.json", manifest)
        _atomic_write_json(self.latest_path, manifest)

        if self.sync_hook is not None:
            self.sync_hook(step_dir, dict(manifest))

        return CheckpointRecord(
            run_id=self.run_id,
            step=step,
            completed=bool(completed),
            checkpoint_dir=step_dir,
            state_format=state_format,
            state_file=state_file,
            state_sha256=state_sha,
            metadata=meta_dict,
            timestamp_unix=ts,
        )

    def flush_if_preempted(
        self,
        step: int,
        tensors_or_state: Mapping[str, Any] | None = None,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> CheckpointRecord | None:
        """Flush a checkpoint immediately when SIGTERM/SIGINT has been flagged."""
        if not self._preempt_requested:
            return None
        meta = dict(metadata or {})
        meta["preempted"] = True
        meta["preempt_signal"] = self._preempt_signal
        return self.save(step, tensors_or_state, metadata=meta, completed=False)

    def resume(self, *, verify_sha256: bool = True) -> CheckpointRecord | None:
        """Return the latest committed valid checkpoint for ``run_id``, or ``None``."""
        if not self.latest_path.is_file():
            return None
        raw = json.loads(self.latest_path.read_text(encoding="utf-8"))
        if raw.get("run_id") != self.run_id:
            raise ValueError(
                f"Checkpoint run_id mismatch in {self.latest_path}: expected {self.run_id!r}, got {raw.get('run_id')!r}"
            )
        raw_step_dir = _safe_child_segment(raw.get("step_dir"), "step_dir")
        run_root_res = self.run_dir.resolve()
        step_dir = (self.run_dir / raw_step_dir).resolve()
        if not step_dir.is_relative_to(run_root_res):
            raise ValueError(f"Checkpoint step_dir escapes run_dir: {raw.get('step_dir')!r}")
        sf_raw = str(raw.get("state_file") or "")
        if sf_raw:
            sf_name = _safe_child_segment(sf_raw, "state_file")
            sf_path: Path | None = (step_dir / sf_name).resolve()
            if not sf_path.is_relative_to(step_dir):
                raise ValueError(f"Checkpoint state_file escapes step_dir: {sf_raw!r}")
        else:
            sf_path = None
        expected_sha = str(raw.get("state_sha256") or "")
        if sf_path is not None:
            if not sf_path.is_file():
                raise FileNotFoundError(f"Checkpoint state file missing: {sf_path}")
            if verify_sha256 and expected_sha:
                actual_sha = _file_sha256(sf_path)
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"Checkpoint integrity failure for {sf_path}: expected sha256={expected_sha}, got {actual_sha}"
                    )
        return CheckpointRecord(
            run_id=self.run_id,
            step=int(raw["step"]),
            completed=bool(raw.get("completed", False)),
            checkpoint_dir=step_dir,
            state_format=str(raw.get("state_format", "metadata_only")),
            state_file=sf_path,
            state_sha256=expected_sha,
            metadata=dict(raw.get("metadata") or {}),
            timestamp_unix=float(raw.get("timestamp_unix", 0.0)),
        )

    def load_state(self, record: CheckpointRecord | None = None) -> dict[str, Any] | None:
        """Load the state payload for ``record`` (or latest checkpoint)."""
        rec = record if record is not None else self.resume()
        if rec is None or rec.state_file is None:
            return None
        if rec.state_format == "safetensors":
            from sleek.io import load as sleek_io_load

            return dict(sleek_io_load(rec.state_file))
        if rec.state_format == "npz":
            with np.load(rec.state_file) as data:
                return {k: data[k].copy() for k in data.files}
        if rec.state_format == "json":
            return dict(json.loads(rec.state_file.read_text(encoding="utf-8")))
        return None

    def is_completed(self) -> bool:
        """Return True if this ``run_id`` has already committed a completed checkpoint."""
        rec = self.resume()
        return rec is not None and rec.completed


__all__ = [
    "CheckpointRecord",
    "Checkpointer",
]
