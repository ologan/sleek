# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""OASIS SARIF 2.1.0 serializer for ``sleek-ptx`` findings. Standard library only."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote as _url_quote

from ._rules import RULES, list_rules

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


def _rule_to_descriptor(rule: Any, *, default_tags: Sequence[str] | None = None) -> dict[str, Any]:
    contract = str(getattr(rule, "hardware_contract", "") or "").strip()
    fix = str(getattr(rule, "fix", "") or "").strip()
    category = str(getattr(rule, "category", "lint") or "lint")
    default_sev = str(getattr(rule, "default_severity", "error") or "error")
    rule_id = str(getattr(rule, "rule_id", None) or rule.id)
    title = str(getattr(rule, "title", rule_id))
    summary = str(getattr(rule, "summary", title))

    help_text_parts: list[str] = []
    help_md_parts: list[str] = []
    if contract:
        help_text_parts.append(f"Hardware contract: {contract}")
        help_md_parts.append(f"**Hardware contract:** {contract}")
    if fix:
        help_text_parts.append(f"Fix: {fix}")
        help_md_parts.append(f"**Fix:** {fix}")
    if not help_text_parts:
        help_text_parts.append(summary)
        help_md_parts.append(summary)

    raw_tags = getattr(rule, "tags", None)
    if raw_tags:
        tags = [str(t) for t in raw_tags]
    elif default_tags is not None:
        tags = [str(t) for t in default_tags]
    else:
        tags = ["gpu", "ptx", "blackwell", category]

    desc: dict[str, Any] = {
        "id": rule_id,
        "name": rule_id,
        "shortDescription": {"text": title},
        "fullDescription": {"text": summary},
        "help": {
            "text": "\n".join(help_text_parts),
            "markdown": "\n\n".join(help_md_parts),
        },
        "defaultConfiguration": {"level": _sarif_level(default_sev)},
        "properties": {
            "category": category,
            "defaultSeverity": default_sev,
            "tags": tags,
        },
    }
    help_uri = getattr(rule, "help_uri", None)
    if help_uri:
        desc["helpUri"] = str(help_uri)
    return desc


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


def _fallback_rule_descriptor(
    rule_id: str,
    finding: dict[str, Any],
    *,
    default_tags: Sequence[str] | None = None,
) -> dict[str, Any]:
    sev = str(finding.get("severity") or "error")
    tags = [str(t) for t in default_tags] if default_tags is not None else ["gpu", "ptx"]
    return {
        "id": rule_id,
        "name": rule_id,
        "shortDescription": {"text": f"Static verification rule {rule_id}"},
        "fullDescription": {"text": f"Static verification check {rule_id} reported a diagnostic."},
        "help": {"text": f"Review diagnostic message and fix guidance for {rule_id}."},
        "defaultConfiguration": {"level": _sarif_level(sev)},
        "properties": {"category": "gate", "defaultSeverity": sev, "tags": tags},
    }


def _normalize_uri(source_file: str | None, *, default_uri: str = "inline.ptx") -> str:
    if not source_file:
        return default_uri
    return _url_quote(Path(str(source_file)).as_posix(), safe="/:@-._~!$&'()*+,;=")


def to_sarif(
    findings: Iterable[dict[str, Any]],
    *,
    tool_version: str | None = None,
    rules: Sequence[Any] | None = None,
    information_uri: str = DEFAULT_INFORMATION_URI,
    tool_name: str = "sleek-ptx",
    extra_rules: Mapping[str, Any] | None = None,
    default_tags: Sequence[str] | None = None,
    default_uri: str = "inline.ptx",
) -> dict[str, Any]:
    """Serialize structured diagnostics into an OASIS SARIF 2.1.0 log dictionary.

    Accepts ``sleek_ptx.Rule`` instances or duck-typed custom rule descriptors
    (with ``rule_id``, ``title``, ``summary``, ``default_severity``, ``category``,
    ``fix``, and optional ``hardware_contract`` / ``tags`` / ``help_uri``).
    """
    if tool_version is None:
        from . import __version__

        tool_version = __version__

    rule_objs = list(rules) if rules is not None else list_rules()
    rule_descriptors: list[dict[str, Any]] = []
    rule_index: dict[str, int] = {}
    for r in rule_objs:
        rid_r = str(getattr(r, "rule_id", None) or r.id)
        if rid_r in rule_index:
            continue
        rule_index[rid_r] = len(rule_descriptors)
        rule_descriptors.append(_rule_to_descriptor(r, default_tags=default_tags))

    results: list[dict[str, Any]] = []
    for f in findings:
        rid = str(f.get("rule_id") or "SLK-UNKNOWN")
        if rid not in rule_index:
            if extra_rules and rid in extra_rules:
                ext = extra_rules[rid]
                rule_index[rid] = len(rule_descriptors)
                if isinstance(ext, dict):
                    rule_descriptors.append(_copy_descriptor(ext))
                else:
                    rule_descriptors.append(_rule_to_descriptor(ext, default_tags=default_tags))
            elif rid in RULES:
                rule_index[rid] = len(rule_descriptors)
                rule_descriptors.append(_rule_to_descriptor(RULES[rid], default_tags=default_tags))
            elif rid in _STATIC_EXTRA_RULE_DESCRIPTORS:
                rule_index[rid] = len(rule_descriptors)
                rule_descriptors.append(_copy_descriptor(_STATIC_EXTRA_RULE_DESCRIPTORS[rid]))
            else:
                rule_index[rid] = len(rule_descriptors)
                rule_descriptors.append(_fallback_rule_descriptor(rid, f, default_tags=default_tags))

        sev = str(f.get("severity") or "error")
        msg = str(f.get("message") or rid)
        fix = str(f.get("fix") or "")
        fn = f.get("function")
        line = f.get("line")
        line_no = f.get("line_number")
        col_no = f.get("column")
        src = f.get("source_file") or f.get("file")

        full_text = f"{msg} | Fix: {fix}" if fix else msg
        phys: dict[str, Any] = {
            "artifactLocation": {"uri": _normalize_uri(src, default_uri=default_uri)},
        }
        if isinstance(line_no, int) and not isinstance(line_no, bool) and line_no >= 1:
            region: dict[str, Any] = {"startLine": int(line_no)}
            if isinstance(col_no, int) and not isinstance(col_no, bool) and col_no >= 1:
                region["startColumn"] = int(col_no)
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
                        "name": str(tool_name),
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
