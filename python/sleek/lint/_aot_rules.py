# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""AOT metadata manifest checks (``SLK-AOT-001``)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ._rules import get_rule


def check_aot_meta(path: Path) -> list[dict[str, Any]]:
    """Validate ``aot_meta.json`` integrity and required ABI/target/PDL fields."""
    r = get_rule("SLK-AOT-001")
    src = str(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        return [{
            "rule_id": r.rule_id,
            "severity": r.default_severity,
            "function": path.name,
            "line": None,
            "line_number": 1,
            "column": 1,
            "message": f"corrupt or unreadable AOT metadata JSON: {exc}",
            "fix": r.fix,
            "source_file": src,
        }]
    if not isinstance(data, dict):
        return [{
            "rule_id": r.rule_id,
            "severity": r.default_severity,
            "function": path.name,
            "line": None,
            "line_number": 1,
            "column": 1,
            "message": f"expected JSON object in {path.name}, got {type(data).__name__}",
            "fix": r.fix,
            "source_file": src,
        }]
    findings: list[dict[str, Any]] = []
    missing = [k for k in ("abi_version", "target", "pdl") if k not in data]
    if missing:
        findings.append({
            "rule_id": r.rule_id,
            "severity": r.default_severity,
            "function": path.name,
            "line": None,
            "line_number": 1,
            "column": 1,
            "message": f"aot_meta.json missing recommended field(s): {', '.join(missing)}",
            "fix": r.fix,
            "source_file": src,
        })
    return findings


__all__ = ["check_aot_meta"]
