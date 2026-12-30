# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared PTX lexical and syntactic parser. Standard library only.

Used by both ``sleek_ptx.ptx_fingerprint`` and ``sleek_ptx.fence_lint`` (and its rule modules)
so function splitting, block/line comment stripping, label/``::`` disambiguation, and opcode/operand
extraction stay consistent everywhere.
"""
from __future__ import annotations

import re

_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", flags=re.S)
_PRED_GUARD_RE = re.compile(r"^@!?%?\w+\s+")

FUNC_HEAD_RE = re.compile(
    r"^\s*(?:\.visible\s+|\.weak\s+|\.extern\s+)*\.(entry|func)\s+(?:\([^)]*\)\s*)?([A-Za-z_$][\w$]*)"
)
# A label is a bare identifier followed by a single ':' -- never a '::' opcode/state-space qualifier
# such as 'shared::cta' or 'cta_group::1'.
LABEL_RE = re.compile(r"^\s*([$\w]+):(?!:)")
BRANCH = re.compile(r"^bra(\.uni)?\s+([$\w]+)")
LABEL = re.compile(r"^([$\w]+):\s*$")

# Shared PTX instruction matchers used across multiple lint passes.
READ = re.compile(r"^(ldmatrix\b|ld\.shared\b|ld\.[a-z.:]*shared)")
FENCE = re.compile(r"^fence\.proxy\.async\b")
WARPSYNC = re.compile(r"^bar\.warp\.sync\b")
TMA_LOAD = re.compile(r"^cp\.async\.bulk\.tensor\.[^ ]*\.shared::c[a-z]*\.global\.[^ ]*mbarrier::complete_tx")
BULK_LOAD = re.compile(r"^cp\.async\.bulk\.shared::c[a-z]*\.global\.[^ ]*mbarrier::complete_tx")
BARSYNC = re.compile(r"^(bar|barrier)(\.cta)?\.sync\b")
BAR_SMEM_WRITE = re.compile(
    r"^(?:(?:st\.(?!async\b)|red\.(?!async\b)|atom\.)(?:[a-zA-Z0-9_.:]*\.)?shared\b|stmatrix\.)"
)
ARRIVE = re.compile(r"^mbarrier\.arrive(?!\.expect_tx|_drop)\b[^ ]*")
EXPECT = re.compile(r"^mbarrier\.arrive\.expect_tx\b")
TRYWAIT = re.compile(r"^mbarrier\.(try_wait|test_wait)\b")


def strip_comments(text: str) -> str:
    """Strip ``/* ... */`` block comments and ``// ...`` line comments."""
    if "/*" in text:
        text = _BLOCK_COMMENT_RE.sub("", text)
    return "\n".join(ln.split("//", 1)[0].rstrip() for ln in text.splitlines())


def split_functions(text: str):
    """Yield ``(kind, name, body_lines)`` for every ``.entry`` / ``.func`` with a body.

    Strips block and line comments before scanning so commented-out headers or braces never
    corrupt brace matching. ``body_lines`` starts at the opening ``{`` and ends at the matching ``}``.
    """
    if "/*" in text or "//" in text:
        text = strip_comments(text)
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        m = FUNC_HEAD_RE.match(lines[i])
        if not m:
            i += 1
            continue
        kind, name = m.group(1), m.group(2)
        j = i
        while j < len(lines) and "{" not in lines[j]:
            if lines[j].strip().endswith(";"):  # declaration (prototype), no body
                break
            j += 1
        if j >= len(lines) or "{" not in lines[j]:
            i = j + 1
            continue
        first = lines[j][lines[j].index("{"):]
        depth = first.count("{") - first.count("}")
        body = [first]
        k = j
        while depth > 0 and k + 1 < len(lines):
            k += 1
            depth += lines[k].count("{") - lines[k].count("}")
            body.append(lines[k])
        yield kind, name, body
        i = k + 1


def functions(text: str) -> list[tuple[str, list[str]]]:
    """Return ``[(name, body_lines), ...]`` for every ``.entry`` / ``.func`` with a body."""
    return [(name, body) for _, name, body in split_functions(text)]


def instructions(body: list[str]) -> list[tuple[int, str, str]]:
    """Return ``[(scope, kind, text), ...]`` where ``kind`` is ``'label'`` or ``'ins'``.

    Predicate guards are kept in ``text``; block and line comments are stripped; ``::``
    qualifiers are never mistaken for labels.
    """
    lines = strip_comments("\n".join(body)).splitlines() if any("/*" in ln or "//" in ln for ln in body) else body
    out: list[tuple[int, str, str]] = []
    scopes = [0]
    nxt = 1
    for raw in lines:
        ln = raw.strip()
        while ln:
            if ln.startswith("{"):
                scopes.append(nxt)
                nxt += 1
                ln = ln[1:].strip()
                continue
            if ln.startswith("}"):
                if len(scopes) > 1:
                    scopes.pop()
                ln = ln[1:].strip()
                continue
            m = LABEL_RE.match(ln)
            if m and not ln.startswith("."):
                out.append((scopes[-1], "label", m.group(1)))
                ln = ln[m.end():].strip()
                continue
            stmt, _, rest = ln.partition(";")
            stmt = stmt.strip()
            if stmt and not stmt.startswith("."):
                out.append((scopes[-1], "ins", stmt))
            ln = rest.strip()
            if stmt.count("{") != stmt.count("}"):
                break
    return out


def statements(body: list[str]) -> list[str]:
    """Instruction statements (no directives, labels or braces), one per ';'."""
    lines = strip_comments("\n".join(body)).splitlines() if any("/*" in ln or "//" in ln for ln in body) else body
    out: list[str] = []
    for line in lines:
        line = line.strip()
        if not line or line in ("{", "}"):
            continue
        lm = LABEL_RE.match(line)
        if lm:
            line = line[lm.end():].strip()
            if not line:
                continue
        for st in line.split(";"):
            st = st.strip().strip("{}").strip()
            if not st or st.startswith("."):
                continue
            out.append(st)
    return out


def opcode(stmt: str) -> tuple[str, str]:
    """Strip any leading predicate guard and return ``(unpredicated_stmt, opcode)``."""
    s = _PRED_GUARD_RE.sub("", stmt.strip())
    op = s.split(None, 1)[0].rstrip(";") if s else ""
    return s, op


def opcode_of(stmt: str) -> str:
    """Return the bare opcode of ``stmt`` with any predicate guard and trailing ``;`` removed."""
    return opcode(stmt)[1]


def operands(stmt: str) -> list[str]:
    """Return the comma-separated operand strings following the opcode of ``stmt``."""
    s, op = opcode(stmt)
    return [o.strip() for o in s[len(op):].split(",")]
