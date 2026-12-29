# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Fast stat-indexed, content-verified disk cache for ``sleek lint``."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from ._config import LintConfig, default_cache_dir


class LintCache:
    """Single-file index cache keyed by ``config_hash`` -> ``{abs_path: [mtime_ns, size, sha16, findings]}``."""

    def __init__(self, cfg: LintConfig, *, tool_version: str) -> None:
        self.enabled = not cfg.no_cache
        self._dir = default_cache_dir(cfg)
        self._cfg_hash = cfg.cache_key_hash(tool_version)
        self._index_path = self._dir / f"idx_{self._cfg_hash}.json"
        self._entries: dict[str, list[Any]] = {}
        self._dirty = False
        if self.enabled and self._index_path.is_file():
            try:
                data = json.loads(self._index_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("schema") == 1 and isinstance(data.get("entries"), dict):
                    self._entries = data["entries"]
            except (OSError, ValueError, TypeError):
                self._entries = {}

    def lookup(self, path: Path) -> list[dict[str, Any]] | None:
        if not self.enabled:
            return None
        key = str(path)
        rec = self._entries.get(key)
        if not isinstance(rec, list) or len(rec) != 4:
            return None
        try:
            st = path.stat()
        except OSError:
            return None
        if rec[0] == st.st_mtime_ns and rec[1] == st.st_size:
            try:
                sha16 = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
            except OSError:
                return None
            if sha16 == rec[2]:
                return rec[3]
        return None

    def store(self, path: Path, raw_bytes: bytes, findings: list[dict[str, Any]]) -> None:
        if not self.enabled:
            return
        try:
            st = path.stat()
        except OSError:
            return
        sha16 = hashlib.sha256(raw_bytes).hexdigest()[:16]
        self._entries[str(path)] = [st.st_mtime_ns, st.st_size, sha16, findings]
        self._dirty = True

    def save(self) -> None:
        if not self.enabled or not self._dirty:
            return
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            payload = {"schema": 1, "cfg_hash": self._cfg_hash, "entries": self._entries}
            tmp = self._dir / f"{self._index_path.name}.tmp.{os.getpid()}"
            tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp, self._index_path)
            self._dirty = False
        except OSError:
            pass


__all__ = ["LintCache"]
