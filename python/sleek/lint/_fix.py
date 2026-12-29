# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Opt-in safe (and ``--unsafe-fixes``) deterministic AST-span autofixes for ``sleek lint``."""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

from ._config import LintConfig

_CODING_COOKIE_RE = re.compile(r"^[ \t\f]*#.*?coding[:=][ \t]*([-_.a-zA-Z0-9]+)")
_PIPE_HEAD1_RE = re.compile(r"\|\s*head\s+(?:-n\s*1|-1)\b")
_STREAM_NAMES = frozenset({"stream", "eff_stream", "stream_handle"})


def _is_pure_attr_chain(node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        return True
    if isinstance(node, ast.Attribute):
        return _is_pure_attr_chain(node.value)
    return False


def _line_starts(src: str) -> list[int]:
    starts = [0]
    for i, ch in enumerate(src):
        if ch == "\n":
            starts.append(i + 1)
    return starts


def _node_span(src: str, starts: list[int], node: ast.AST) -> tuple[int, int] | None:
    ln = getattr(node, "lineno", None)
    col = getattr(node, "col_offset", None)
    eln = getattr(node, "end_lineno", None)
    ecol = getattr(node, "end_col_offset", None)
    if ln is None or col is None or eln is None or ecol is None:
        return None
    s0 = starts[ln - 1]
    e0 = starts[ln] if ln < len(starts) else len(src)
    start = s0 + len(src[s0:e0].encode("utf-8")[:col].decode("utf-8"))
    s1 = starts[eln - 1]
    e1 = starts[eln] if eln < len(starts) else len(src)
    end = s1 + len(src[s1:e1].encode("utf-8")[:ecol].decode("utf-8"))
    return (start, end)


def _has_top_level_symbol(tree: ast.Module, name: str) -> bool:
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if (alias.asname or alias.name) == name:
                    return True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname == name or alias.name == name:
                    return True
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
            return True
    return False


def _insert_after_header_and_future(src: str, import_line: str, symbol_name: str) -> str:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src
    if _has_top_level_symbol(tree, symbol_name):
        return src

    lines = src.splitlines(keepends=True)
    insert_at = 0
    # Skip optional module docstring and all `from __future__ import ...` statements (incl. multiline).
    body_idx = 0
    if (
        tree.body
        and isinstance(tree.body[0], ast.Expr)
        and isinstance(tree.body[0].value, ast.Constant)
        and isinstance(tree.body[0].value.value, str)
    ):
        insert_at = max(insert_at, tree.body[0].end_lineno or tree.body[0].lineno)
        body_idx = 1
    while body_idx < len(tree.body):
        stmt = tree.body[body_idx]
        if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
            insert_at = max(insert_at, stmt.end_lineno or stmt.lineno)
            body_idx += 1
        else:
            break
    if insert_at == 0:
        # Preserve leading shebang, PEP 263 coding cookie, and header comments/blank lines.
        while insert_at < len(lines) and (lines[insert_at].startswith("#") or not lines[insert_at].strip()):
            insert_at += 1
    elif insert_at > 0 and insert_at <= len(lines) and not lines[insert_at - 1].endswith("\n"):
        lines[insert_at - 1] += "\n"
    lines.insert(insert_at, import_line + "\n")
    return "".join(lines)


def _prepend_spdx_preserving_headers(src: str, spdx_header: str) -> str:
    lines = src.splitlines(keepends=True)
    keep = 0
    if lines and lines[0].startswith("#!"):
        keep = 1
    # Preserve PEP 263 coding cookie on line 1 (or line 2 immediately after shebang).
    if keep < len(lines) and _CODING_COOKIE_RE.match(lines[keep]):
        keep += 1
    elif keep == 0 and len(lines) > 1 and _CODING_COOKIE_RE.match(lines[1]) and lines[0].startswith("#"):
        keep = 2
    prefix = "".join(lines[:keep])
    rest = "".join(lines[keep:])
    if prefix and not prefix.endswith("\n"):
        prefix += "\n"
    return prefix + spdx_header + rest


def _apply_shell_fixes(src: str, by_line: dict[int, set[str]]) -> tuple[str, int]:
    lines = src.splitlines(keepends=True)
    applied = 0
    for ln, rids in sorted(by_line.items()):
        if ln > len(lines):
            continue
        raw = lines[ln - 1]
        if raw.lstrip().startswith("#"):
            continue
        if "SLK-INT-010" in rids:
            new_raw, n = _PIPE_HEAD1_RE.subn("| sed -n '1p'", raw)
            if n:
                lines[ln - 1] = new_raw
                applied += n
    return "".join(lines), applied


def apply_fixes(
    path: Path,
    src: str,
    findings: list[dict[str, Any]],
    cfg: LintConfig,
    *,
    unsafe: bool = False,
) -> tuple[str, int]:
    """Apply safe (and optionally unsafe) AST-span fixes to ``src`` for ``findings`` in ``path``."""
    by_line: dict[int, set[str]] = {}
    for f in findings:
        ln = f.get("line_number")
        rid = str(f.get("rule_id", ""))
        if isinstance(ln, int) and ln >= 1:
            by_line.setdefault(ln, set()).add(rid)
    if not by_line:
        return src, 0

    if path.suffix.lower() in {".sh", ".bash"}:
        return _apply_shell_fixes(src, by_line)

    try:
        tree = ast.parse(src, filename=str(path))
    except SyntaxError:
        return src, 0

    starts = _line_starts(src)
    lines = src.splitlines()
    edits: list[tuple[int, int, str]] = []
    need_dtype_import = False
    need_stream_import = False
    prepend_spdx = False

    if 1 in by_line and "SLK-INT-005" in by_line[1] and "SPDX-License-Identifier:" not in src[:300]:
        prepend_spdx = True

    for node in ast.walk(tree):
        ln = getattr(node, "lineno", None)
        if not isinstance(ln, int) or ln not in by_line:
            continue
        rids = by_line[ln]

        # SLK-PY-012: `<expr>.dtype.name` -> `dtype_name(<expr>)` (preserving full attr chains like `self.t.dtype.name`)
        if (
            "SLK-PY-012" in rids
            and isinstance(node, ast.Attribute)
            and node.attr == "name"
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "dtype"
        ):
            full_span = _node_span(src, starts, node)
            obj_span = _node_span(src, starts, node.value.value)
            if full_span is not None and obj_span is not None:
                edits.append((full_span[0], full_span[1], f"dtype_name({src[obj_span[0]:obj_span[1]]})"))
                need_dtype_import = True
            continue

        # SLK-PY-022: `<x>.stack_bytes == 0` -> `(<x>.stack_bytes == 0 and not isinstance(<x>.stack_bytes, bool))`
        if (
            "SLK-PY-022" in rids
            and isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and isinstance(node.ops[0], ast.Eq)
            and isinstance(node.comparators[0], ast.Constant)
            and node.comparators[0].value == 0
            and type(node.comparators[0].value) is int
        ):
            lhs_attr = (
                node.left.attr
                if isinstance(node.left, ast.Attribute)
                else (node.left.id if isinstance(node.left, ast.Name) else "")
            )
            line_txt = lines[ln - 1] if 1 <= ln <= len(lines) else ""
            if (
                lhs_attr in {"stack_bytes", "local_bytes"}
                and _is_pure_attr_chain(node.left)
                and "isinstance" not in line_txt
                and "type(" not in line_txt
            ):
                cmp_span = _node_span(src, starts, node)
                lhs_span = _node_span(src, starts, node.left)
                if cmp_span is not None and lhs_span is not None:
                    lhs_src = src[lhs_span[0]:lhs_span[1]]
                    edits.append((cmp_span[0], cmp_span[1], f"({lhs_src} == 0 and not isinstance({lhs_src}, bool))"))
            continue

        # SLK-PY-010 (unsafe): `stream or 0` -> `resolve_stream(stream=stream)`
        if (
            unsafe
            and "SLK-PY-010" in rids
            and isinstance(node, ast.BoolOp)
            and isinstance(node.op, ast.Or)
            and len(node.values) == 2
            and isinstance(node.values[0], ast.Name)
            and node.values[0].id in _STREAM_NAMES
            and isinstance(node.values[1], ast.Constant)
            and node.values[1].value == 0
            and type(node.values[1].value) is int
        ):
            sp = _node_span(src, starts, node)
            if sp is not None:
                edits.append((sp[0], sp[1], f"resolve_stream(stream={node.values[0].id})"))
                need_stream_import = True

    # Greedily keep non-overlapping spans (prefer outermost span on exact ties).
    edits.sort(key=lambda e: (e[0], -(e[1] - e[0])))
    accepted: list[tuple[int, int, str]] = []
    last_end = -1
    for start, end, repl in edits:
        if start >= last_end:
            accepted.append((start, end, repl))
            last_end = end

    out = src
    for start, end, repl in reversed(accepted):
        out = out[:start] + repl + out[end:]
    applied = len(accepted)

    if need_dtype_import:
        out = _insert_after_header_and_future(out, "from sleek.ptx import dtype_name", "dtype_name")
    if need_stream_import:
        out = _insert_after_header_and_future(out, "from sleek.ptx import resolve_stream", "resolve_stream")
    if prepend_spdx:
        out = _prepend_spdx_preserving_headers(out, cfg.spdx_header)
        applied += 1

    if not applied:
        return src, 0
    try:
        ast.parse(out, filename=str(path))
    except SyntaxError:
        return src, 0
    return out, applied


__all__ = ["apply_fixes"]
