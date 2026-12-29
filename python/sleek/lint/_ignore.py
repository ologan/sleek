# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Inline suppression parser for ``# sleek: ignore[...]`` and ``// sleek: ignore[...]``."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_PY_IGNORE_RE = re.compile(
    r"#\s*sleek:\s*(ignore-file|ignore)\s*\[\s*([^\]]+?)\s*\](?:\s*(?:--|#)\s*(.+))?$",
    re.IGNORECASE,
)
_PTX_IGNORE_RE = re.compile(
    r"//\s*sleek:\s*(ignore-file|ignore)\s*\[\s*([^\]]+?)\s*\](?:\s*(?:--)\s*(.+))?$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class IgnoreDirective:
    """Single inline or file-level suppression directive."""

    line: int
    kind: str  # "ignore" | "ignore-file"
    rules: tuple[str, ...]
    reason: str = ""


@dataclass
class IgnoreTable:
    """Parsed suppression directives for one file, tracking which directives were actually matched."""

    line_directives: dict[int, list[IgnoreDirective]] = field(default_factory=dict)
    file_directives: list[IgnoreDirective] = field(default_factory=list)
    used_rules: set[tuple[int, str]] = field(default_factory=set)

    def all_directives(self) -> list[IgnoreDirective]:
        out = list(self.file_directives)
        for lst in self.line_directives.values():
            out.extend(lst)
        return out

    def reason_for(self, rule_id: str, line: int) -> str | None:
        rid = rule_id.upper()
        for d in self.line_directives.get(line, ()):
            if rid in d.rules:
                return d.reason
        for d in self.file_directives:
            if rid in d.rules:
                return d.reason
        return None

    def is_ignored(self, rule_id: str, line: int) -> bool:
        rid = rule_id.upper()
        for d in self.line_directives.get(line, ()):
            if rid in d.rules or "*" in d.rules:
                self.used_rules.add((d.line, rid if rid in d.rules else "*"))
                return True
        for d in self.file_directives:
            if rid in d.rules or "*" in d.rules:
                self.used_rules.add((d.line, rid if rid in d.rules else "*"))
                return True
        return False

    def unused(self) -> list[tuple[int, str]]:
        out: list[tuple[int, str]] = []
        for d in self.all_directives():
            for rid in d.rules:
                if (d.line, rid) not in self.used_rules:
                    out.append((d.line, rid))
        return out


def parse_ignores(text: str, *, comment_style: str = "py") -> IgnoreTable:
    """Parse ``# sleek: ignore[RULE[,RULE]] [-- reason]`` (or ``//`` for PTX) directives."""
    rx = _PTX_IGNORE_RE if comment_style == "ptx" else _PY_IGNORE_RE
    table = IgnoreTable()
    for lineno, raw in enumerate(text.splitlines(), 1):
        m = rx.search(raw)
        if not m:
            continue
        kind = m.group(1).lower()
        rules = tuple(dict.fromkeys(tok.strip().upper() for tok in m.group(2).split(",") if tok.strip()))
        reason = (m.group(3) or "").strip()
        if not rules:
            continue
        d = IgnoreDirective(line=lineno, kind=kind, rules=rules, reason=reason)
        if kind == "ignore-file":
            table.file_directives.append(d)
        else:
            table.line_directives.setdefault(lineno, []).append(d)
    return table


__all__ = [
    "IgnoreDirective",
    "IgnoreTable",
    "parse_ignores",
]
