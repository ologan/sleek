# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Reporters for ``sleek lint``: text, concise, json, sarif (via ``sleek_ptx.to_sarif``), and github."""
from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from sleek_ptx import to_sarif

from ._rules import ALL_RULES


def _default_tool_version() -> str:
    """Resolve the active Sleek version dynamically (preferring ``sleek.__version__``)."""
    try:
        import sleek

        ver = getattr(sleek, "__version__", None)
        if ver:
            return str(ver)
    except Exception:
        pass
    try:
        import importlib.metadata

        return importlib.metadata.version("ologan-sleek")
    except Exception:
        return "0.0.0"


def format_text(report: dict[str, Any], *, concise: bool = False) -> str:
    lines: list[str] = []
    findings = report.get("findings") or []
    for f in findings:
        src = f.get("source_file") or f.get("file") or "<unknown>"
        ln = f.get("line_number")
        col = f.get("column")
        loc = f"{src}:{ln}" if ln else str(src)
        if ln and col:
            loc = f"{loc}:{col}"
        rid = f.get("rule_id", "SLK-UNKNOWN")
        sev = f.get("severity", "warning")
        msg = f.get("message", rid)
        if concise:
            lines.append(f"{loc}: {rid} ({sev}) {msg}")
        else:
            lines.append(f"{loc}: [{rid}] ({sev}) {msg}")
            fix = f.get("fix")
            if fix:
                lines.append(f"  fix: {fix}")
    s = report.get("summary") or {}
    lines.append(
        f"sleek lint: scanned {s.get('files_scanned', 0)} file(s) "
        f"(cache hits={s.get('cache_hits', 0)}, {s.get('elapsed_ms', 0.0):.1f} ms) -> "
        f"{s.get('errors', 0)} error(s), {s.get('warnings', 0)} warning(s), {s.get('advice', 0)} advice"
    )
    return "\n".join(lines)


def format_github(report: dict[str, Any]) -> str:
    lines: list[str] = []
    for f in report.get("findings") or []:
        sev = str(f.get("severity", "warning")).lower()
        lvl = "error" if sev == "error" else ("notice" if sev == "advice" else "warning")
        src = str(f.get("source_file") or f.get("file") or "")
        ln = f.get("line_number")
        col = f.get("column")
        rid = str(f.get("rule_id", "SLK-UNKNOWN"))
        msg = str(f.get("message", rid)).replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        fix = str(f.get("fix", "")).replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        props = [f"file={src}"] if src else []
        if isinstance(ln, int) and ln >= 1:
            props.append(f"line={ln}")
        if isinstance(col, int) and col >= 1:
            props.append(f"col={col}")
        props.append(f"title={rid}")
        body = f"{msg} | Fix: {fix}" if fix else msg
        lines.append(f"::{lvl} {','.join(props)}::{body}")
    return "\n".join(lines)


def format_json(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2)


def format_sarif(
    report: dict[str, Any],
    *,
    tool_version: str | None = None,
    active_rules: Sequence[Any] | None = None,
) -> str:
    findings = report.get("findings") or []
    rules = list(active_rules) if active_rules is not None else list(ALL_RULES.values())
    if tool_version is not None:
        resolved_version = tool_version
    else:
        rep_ver = report.get("version")
        resolved_version = rep_ver.strip() if isinstance(rep_ver, str) and rep_ver.strip() else _default_tool_version()
    log = to_sarif(
        findings,
        tool_name="sleek-lint",
        tool_version=resolved_version,
        rules=rules,
        extra_rules=ALL_RULES,
        default_tags=("sleek", "lint"),
        default_uri="inline.py",
    )
    return json.dumps(log, indent=2)


def format_report(report: dict[str, Any], fmt: str = "text", *, tool_version: str | None = None) -> str:
    kind = str(fmt).strip().lower()
    if kind == "concise":
        return format_text(report, concise=True)
    if kind == "json":
        return format_json(report)
    if kind == "sarif":
        return format_sarif(report, tool_version=tool_version)
    if kind == "github":
        return format_github(report)
    return format_text(report, concise=False)


__all__ = [
    "format_github",
    "format_json",
    "format_report",
    "format_sarif",
    "format_text",
]
