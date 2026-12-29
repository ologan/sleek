# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Thin bridge delegating ``.ptx`` and CUDA device-ELF checks to ``sleek_ptx.check_artifact``."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from sleek_ptx import check_artifact

PTX_ARTIFACT_SUFFIXES = frozenset({".ptx", ".cubin", ".o", ".so", ".fatbin", ".a"})


def is_ptx_artifact(path: Path) -> bool:
    return path.suffix.lower() in PTX_ARTIFACT_SUFFIXES


def check_ptx_path(
    path: Path,
    *,
    strict: bool = False,
    max_stack: int = 0,
    pdl_entry_wait: bool = False,
    pdl_expected: bool = False,
    anti_hack: bool = False,
    baseline_entries: dict[str, Any] | None = None,
    baseline_name: str | None = None,
    baseline_key: str | None = None,
) -> list[dict[str, Any]]:
    """Run ``sleek-ptx`` checks on a ``.ptx`` or CUDA binary object and return normalized findings."""
    try:
        rep = check_artifact(
            path=path,
            strict=strict,
            max_stack=max_stack,
            pdl_entry_wait=pdl_entry_wait,
            pdl_expected=pdl_expected,
            anti_hack=anti_hack,
            baseline_entries=baseline_entries,
            baseline_name=baseline_name,
            baseline_key=baseline_key,
        )
    except FileNotFoundError as exc:
        return [{
            "rule_id": "SLK-SPILL-001",
            "severity": "warning",
            "function": path.name,
            "line": None,
            "line_number": None,
            "column": None,
            "message": f"CUDA inspection tool unavailable for {path.name}: {exc}",
            "fix": "Ensure cuobjdump is on PATH to inspect binary CUDA objects.",
            "source_file": str(path),
        }]
    except (RuntimeError, OSError, ValueError) as exc:
        return [{
            "rule_id": "SLK-SPILL-001",
            "severity": "error",
            "function": path.name,
            "line": None,
            "line_number": None,
            "column": None,
            "message": f"failed to inspect artifact {path.name}: {exc}",
            "fix": "Pass a valid .ptx or CUDA device-ELF binary (.cubin, .o, .so, .fatbin).",
            "source_file": str(path),
        }]
    out: list[dict[str, Any]] = []
    for f in rep.get("findings", ()):
        rec = dict(f)
        rec.setdefault("source_file", str(path))
        rec.setdefault("column", None)
        out.append(rec)
    return out


__all__ = ["PTX_ARTIFACT_SUFFIXES", "check_ptx_path", "is_ptx_artifact"]
