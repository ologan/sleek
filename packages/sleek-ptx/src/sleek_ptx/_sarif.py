# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""OASIS SARIF 2.1.0 serializer for ``sleek-ptx`` findings. Standard library only."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote as _url_quote

from ._rules import RULES, Rule, list_rules

SARIF_SCHEMA_URI = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_VERSION = "2.1.0"
DEFAULT_INFORMATION_URI = "https://github.com/ologan/sleek"

_SEVERITY_TO_SARIF_LEVEL: dict[str, str] = {
    "error": "error",
    "advice": "warning",
    "warning": "warning",
    "note": "note",
    "none": "none",
}


def _sarif_level(severity: str) -> str:
    return _SEVERITY_TO_SARIF_LEVEL.get(str(severity).strip().lower(), "error")


def _rule_to_descriptor(rule: Rule) -> dict[str, Any]:
    return {
        "id": rule.rule_id,
        "name": rule.rule_id,
        "shortDescription": {"text": rule.title},
        "fullDescription": {"text": rule.summary},
        "help": {
            "text": f"Hardware contract: {rule.hardware_contract}\nFix: {rule.fix}",
            "markdown": f"**Hardware contract:** {rule.hardware_contract}\n\n**Fix:** {rule.fix}",
        },
        "defaultConfiguration": {"level": _sarif_level(rule.default_severity)},
        "properties": {
            "category": rule.category,
            "defaultSeverity": rule.default_severity,
            "tags": ["gpu", "ptx", "blackwell", rule.category],
        },
    }


_STATIC_EXTRA_RULE_DESCRIPTORS: dict[str, dict[str, Any]] = {
    "SLK-BASELINE-DRIFT": {
        "id": "SLK-BASELINE-DRIFT",
        "name": "SLK-BASELINE-DRIFT",
        "shortDescription": {
            "text": "PTX fingerprint drifted from baseline lockfile or entry is missing",
        },
        "fullDescription": {
            "text": (
                "The normalized PTX fingerprint (norm/bag hash) for a checked artifact disagrees with "
                "the baseline lockfile, the artifact is absent from the lockfile, or no embedded PTX "
                "fingerprint could be extracted."
            ),
        },
        "help": {
            "text": (
                "Hardware contract: CI baseline lockfiles pin normalized PTX instruction streams so "
                "unexpected compiler or kernel regressions are caught before deployment.\n"
                "Fix: Inspect PTX changes with `sleek-ptx diff` or refresh the lockfile with "
                "`sleek-ptx check --write-baseline <LOCK.json> ...` if intentional."
            ),
            "markdown": (
                "**Hardware contract:** CI baseline lockfiles pin normalized PTX instruction streams "
                "so unexpected compiler or kernel regressions are caught before deployment.\n\n"
                "**Fix:** Inspect PTX changes with `sleek-ptx diff` or refresh the lockfile with "
                "`sleek-ptx check --write-baseline <LOCK.json> ...` if intentional."
            ),
        },
        "defaultConfiguration": {"level": "error"},
        "properties": {
            "category": "gate",
            "defaultSeverity": "error",
            "tags": ["gpu", "ptx", "baseline"],
        },
    },
}


def _copy_descriptor(desc: dict[str, Any]) -> dict[str, Any]:
    out = dict(desc)
    for k in ("shortDescription", "fullDescription", "help", "defaultConfiguration"):
        if k in out and isinstance(out[k], dict):
            out[k] = dict(out[k])
    if "properties" in out and isinstance(out["properties"], dict):
        props = dict(out["properties"])
        if "tags" in props and isinstance(props["tags"], list):
            props["tags"] = list(props["tags"])
        out["properties"] = props
    return out


def _fallback_rule_descriptor(rule_id: str, finding: dict[str, Any]) -> dict[str, Any]:
    sev = str(finding.get("severity") or "error")
    return {
        "id": rule_id,
        "name": rule_id,
        "shortDescription": {"text": f"Static verification rule {rule_id}"},
        "fullDescription": {"text": f"Static verification check {rule_id} reported a diagnostic."},
        "help": {"text": f"Review diagnostic message and fix guidance for {rule_id}."},
        "defaultConfiguration": {"level": _sarif_level(sev)},
        "properties": {"category": "gate", "defaultSeverity": sev, "tags": ["gpu", "ptx"]},
    }


def _normalize_uri(source_file: str | None) -> str:
    if not source_file:
        return "inline.ptx"
    return _url_quote(Path(str(source_file)).as_posix(), safe="/:@-._~!$&'()*+,;=")


def to_sarif(
    findings: Iterable[dict[str, Any]],
    *,
    tool_version: str | None = None,
    rules: Sequence[Rule] | None = None,
    information_uri: str = DEFAULT_INFORMATION_URI,
) -> dict[str, Any]:
    """Serialize structured ``sleek-ptx`` findings into an OASIS SARIF 2.1.0 log dictionary.

    Parameters
    ----------
    findings:
        Sequence of structured diagnostic dicts as produced by ``sleek_ptx.diagnostics(...)``
        or ``sleek-ptx check`` (keys: ``rule_id``, ``severity``, ``function``, ``line``,
        ``line_number``, ``message``, ``fix``, and optional ``source_file``).
    tool_version:
        Version string for ``runs[0].tool.driver.version`` (defaults to ``sleek_ptx.__version__``).
    rules:
        Optional sequence of ``Rule`` objects to populate ``runs[0].tool.driver.rules``
        (defaults to ``list_rules()``).
    information_uri:
        Tool documentation URI for ``runs[0].tool.driver.informationUri``.
    """
    if tool_version is None:
        from . import __version__

        tool_version = __version__

    rule_objs = list(rules) if rules is not None else list_rules()
    rule_descriptors: list[dict[str, Any]] = []
    rule_index: dict[str, int] = {}
    for r in rule_objs:
        if r.rule_id in rule_index:
            continue
        rule_index[r.rule_id] = len(rule_descriptors)
        rule_descriptors.append(_rule_to_descriptor(r))

    results: list[dict[str, Any]] = []
    for f in findings:
        rid = str(f.get("rule_id") or "SLK-UNKNOWN")
        if rid not in rule_index:
            if rid in RULES:
                rule_index[rid] = len(rule_descriptors)
                rule_descriptors.append(_rule_to_descriptor(RULES[rid]))
            elif rid in _STATIC_EXTRA_RULE_DESCRIPTORS:
                rule_index[rid] = len(rule_descriptors)
                rule_descriptors.append(_copy_descriptor(_STATIC_EXTRA_RULE_DESCRIPTORS[rid]))
            else:
                rule_index[rid] = len(rule_descriptors)
                rule_descriptors.append(_fallback_rule_descriptor(rid, f))

        sev = str(f.get("severity") or "error")
        msg = str(f.get("message") or rid)
        fix = str(f.get("fix") or "")
        fn = f.get("function")
        line = f.get("line")
        line_no = f.get("line_number")
        src = f.get("source_file") or f.get("file")

        full_text = f"{msg} | Fix: {fix}" if fix else msg
        phys: dict[str, Any] = {
            "artifactLocation": {"uri": _normalize_uri(src)},
        }
        if isinstance(line_no, int) and not isinstance(line_no, bool) and line_no >= 1:
            region: dict[str, Any] = {"startLine": int(line_no)}
            if isinstance(line, str) and line.strip():
                region["snippet"] = {"text": line.strip()}
            phys["region"] = region
        elif isinstance(line, str) and line.strip():
            phys["region"] = {"startLine": 1, "snippet": {"text": line.strip()}}

        loc: dict[str, Any] = {"physicalLocation": phys}
        if fn:
            loc["logicalLocations"] = [
                {
                    "name": str(fn),
                    "fullyQualifiedName": str(fn),
                    "kind": "function",
                }
            ]

        result_obj: dict[str, Any] = {
            "ruleId": rid,
            "ruleIndex": rule_index[rid],
            "level": _sarif_level(sev),
            "message": {"text": full_text},
            "locations": [loc],
            "properties": {
                "severity": sev,
                "fix": fix,
            },
        }
        if line is not None:
            result_obj["properties"]["instruction"] = str(line)
        results.append(result_obj)

    return {
        "$schema": SARIF_SCHEMA_URI,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "sleek-ptx",
                        "version": str(tool_version),
                        "informationUri": str(information_uri),
                        "rules": rule_descriptors,
                    }
                },
                "results": results,
            }
        ],
    }


__all__ = [
    "DEFAULT_INFORMATION_URI",
    "SARIF_SCHEMA_URI",
    "SARIF_VERSION",
    "to_sarif",
]
