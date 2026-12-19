# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-cost CPU preflight guardrails and content-addressed local ``VerdictCache`` for ``sleek.remote``.

Prevents wasted Modal GPU launches by catching local-memory spills, missing async fences,
GLIBC portability issues, and missing verification oracles on CPU before allocating a remote GPU,
and skips redundant remote runs when the compiled `.so`, inputs, oracle, and shape are unchanged.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sleek.dsl._core.paths import sleek_home
from sleek.dsl.inspect import inspect_artifact

from .runner import Verdict


class PreflightError(RuntimeError):
    """Raised on CPU before launching a GPU container when preflight checks fail."""


@dataclass(frozen=True)
class PreflightResult:
    """Structured result of zero-cost CPU preflight checks on a compiled ``AotArtifact``."""

    name: str
    target: str
    ok: bool
    regs: int | None
    stack_bytes: int | None
    fence_lint: str
    max_glibc: str
    has_oracle: bool
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "target": self.target,
            "ok": self.ok,
            "regs": self.regs,
            "stack_bytes": self.stack_bytes,
            "fence_lint": self.fence_lint,
            "max_glibc": self.max_glibc,
            "has_oracle": self.has_oracle,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }


def preflight_artifact(
    art: Any,
    *,
    allow_spill: bool = False,
    allow_lint_fail: bool = False,
    require_oracle: bool = False,
    has_oracle: bool = True,
    max_stack_bytes: int = 0,
    raise_on_fail: bool = True,
) -> PreflightResult:
    """Run zero-cost CPU preflight checks on ``art`` before touching a local or Modal GPU."""
    eff_stack_limit = -1 if allow_spill else int(max_stack_bytes)
    rep = inspect_artifact(
        art.so_path,
        target=art.target,
        max_stack_bytes=eff_stack_limit,
        with_sass=False,
        lint_info=art.lint,
        ptx_norm=art.ptx_norm,
        ptx_bag=art.ptx_bag,
    )
    errors = list(rep.errors)
    warnings = list(rep.warnings)
    if allow_lint_fail:
        errors = [e for e in errors if "fence_lint" not in e]
    # Use cached artifact stack_bytes if cuobjdump wasn't re-run or matches
    regs = rep.regs if rep.regs is not None else getattr(art, "regs", None)
    stack_bytes = rep.stack_bytes if rep.stack_bytes is not None else getattr(art, "stack_bytes", None)
    if (not allow_spill) and stack_bytes is not None and stack_bytes > max_stack_bytes:
        msg = (
            f"local-memory stack spill detected: STACK={stack_bytes} B > limit {max_stack_bytes} B "
            "(inspect register pressure or pass --allow-spill)"
        )
        if not any("stack spill" in e for e in errors):
            errors.append(msg)
    if require_oracle and not has_oracle:
        errors.append(
            f"verify requires an oracle for {art.name!r}, but no expected outputs were produced on CPU "
            "(pass oracle_fn=... or use a supported Sleek kernel/AttentionVariant)"
        )
    res = PreflightResult(
        name=art.name,
        target=art.target,
        ok=(len(errors) == 0),
        regs=regs,
        stack_bytes=stack_bytes,
        fence_lint=rep.fence_lint,
        max_glibc=rep.max_glibc or getattr(art, "max_glibc", ""),
        has_oracle=has_oracle,
        warnings=tuple(warnings),
        errors=tuple(errors),
    )
    if raise_on_fail and not res.ok:
        detail = "\n  - ".join(res.errors)
        raise PreflightError(f"CPU preflight blocked GPU launch for {art.name} ({art.target}):\n  - {detail}")
    return res


def default_verdict_cache_dir() -> Path:
    """Default per-user verdict cache directory under ``$SLEEK_HOME/cache/verdicts/``."""
    return Path(sleek_home()) / "cache" / "verdicts"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:24]


class VerdictCache:
    """Content-addressed local cache of verified remote/local GPU ``Verdict`` results.

    Keyed on the compiled `.so` hash, PTX norm, input & expected oracle digests, dims, scalars,
    backend, target, input mode, and repetition count so edits to host code, PTX, inputs, or
    oracles always invalidate stale entries.
    """

    def __init__(self, cache_dir: str | Path | None = None):
        self.root = Path(cache_dir) if cache_dir is not None else default_verdict_cache_dir()

    @staticmethod
    def make_key(
        *,
        so_path: str | Path,
        ptx_norm: str,
        dims: dict[str, int],
        scalars: dict[str, int | float] | None,
        backend: str,
        target: str,
        input_mode: str,
        reps: int,
        input_digest: str = "",
        expected_digest: str = "",
    ) -> str:
        so_p = Path(so_path)
        so_hash = _file_sha256(so_p) if so_p.is_file() else "missing"
        payload = json.dumps(
            {
                "v": 1,
                "so": so_hash,
                "ptx": ptx_norm,
                "in": input_digest,
                "exp": expected_digest,
                "dims": {k: int(v) for k, v in sorted((dims or {}).items())},
                "scalars": {k: scalars[k] for k in sorted((scalars or {}).keys())},
                "backend": backend,
                "target": target,
                "mode": input_mode,
                "reps": int(reps),
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def _entry_path(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def lookup(self, key: str) -> Verdict | None:
        p = self._entry_path(key)
        if not p.is_file():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            v = Verdict.from_dict(data)
            if v.status != "ok":
                return None
            return v
        except Exception:
            return None

    def store(self, key: str, verdict: Verdict) -> Path | None:
        if verdict.status != "ok":
            return None
        self.root.mkdir(parents=True, exist_ok=True)
        dst = self._entry_path(key)
        tmp = self.root / f"{key}.json.tmp.{os.getpid()}"
        tmp.write_text(json.dumps(verdict.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, dst)
        return dst

    def clear(self) -> int:
        if not self.root.is_dir():
            return 0
        removed = 0
        for p in self.root.glob("*.json"):
            p.unlink(missing_ok=True)
            removed += 1
        return removed


__all__ = [
    "PreflightError",
    "PreflightResult",
    "VerdictCache",
    "default_verdict_cache_dir",
    "preflight_artifact",
]
