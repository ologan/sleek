# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Generic, config-driven repository rules (``SLK-INT-001..010``; zero private strings baked in)."""
from __future__ import annotations

import ast
import fnmatch
import re
import sys
from pathlib import Path
from typing import Any

from ._config import LintConfig
from ._rules import get_rule

_STDLIB = set(sys.stdlib_module_names) | {"__future__"}
_FORBIDDEN_CORE_BUILTINS = frozenset({"exec", "eval", "compile"})
_FORBIDDEN_CORE_LOADERS = frozenset({"exec_module", "spec_from_file_location"})
_FORBIDDEN_CORE_IMPORT_MODULES = frozenset({"importlib", "builtins", "runpy", "pkgutil", "_imp", "pydoc"})
_FORBIDDEN_CORE_IMPORT_ATTRS = frozenset(
    {"__import__", "import_module", "resolve_name", "run_module", "locate", "safeimport"}
)
_PIPE_HEAD_RE = re.compile(r"\|\s*head\b")


def _emit(
    out: list[dict[str, Any]],
    rule_id: str,
    path: Path,
    line: int,
    message: str,
    snippet: str = "",
) -> None:
    r = get_rule(rule_id)
    out.append({
        "rule_id": r.rule_id,
        "severity": r.default_severity,
        "function": "<module>",
        "line": snippet or None,
        "line_number": line,
        "column": 1,
        "message": message,
        "fix": r.fix,
        "source_file": str(path),
    })


def _rel_to(path: Path, base: Path) -> str | None:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return None


def _is_type_checking_if(node: ast.If) -> bool:
    t = node.test
    return (isinstance(t, ast.Name) and t.id == "TYPE_CHECKING") or (
        isinstance(t, ast.Attribute) and t.attr == "TYPE_CHECKING"
    )


def _sleek_top_imports(tree: ast.AST, mod_name: str, sym_map: dict[str, str], pkg_prefix: str = "sleek"):
    parts = mod_name.split(".") if mod_name and mod_name != "__init__" else []
    prefix_dot = pkg_prefix + "."
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith(prefix_dot):
                    yield a.name.split(".")[1], node.lineno
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module and node.module.startswith(prefix_dot):
                    yield node.module.split(".")[1], node.lineno
            else:
                base = parts[: -node.level] if node.level <= len(parts) else []
                if not base:
                    if node.module:
                        yield node.module.split(".")[0], node.lineno
                    else:
                        for a in node.names:
                            yield sym_map.get(a.name, a.name), node.lineno
                else:
                    yield base[0], node.lineno


def _compile_word_list(cfg: LintConfig) -> list[re.Pattern[str]]:
    pats: list[re.Pattern[str]] = []
    for raw in cfg.forbidden_patterns:
        try:
            pats.append(re.compile(raw))
        except re.error:
            pats.append(re.compile(re.escape(raw)))
    if cfg.word_list_file:
        wp = Path(cfg.word_list_file)
        if not wp.is_absolute():
            wp = cfg.root_dir / wp
        if wp.is_file():
            for line in wp.read_text(encoding="utf-8", errors="replace").splitlines():
                w = line.strip()
                if not w or w.startswith("#"):
                    continue
                pats.append(re.compile(r"\b" + re.escape(w) + r"\b", re.IGNORECASE))
    return pats


def _has_gpu_or_compile_marker(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> bool:
    for d in node.decorator_list:
        s = ast.dump(d)
        if "mark" in s and ("gpu" in s or "compile" in s):
            return True
    return False


def check_internal_python(
    path: Path,
    src: str,
    tree: ast.Module,
    cfg: LintConfig,
    *,
    word_patterns: list[re.Pattern[str]] | None = None,
) -> list[dict[str, Any]]:
    """Run generic config-driven ``SLK-INT-001..009`` rules on one Python file."""
    findings: list[dict[str, Any]] = []
    lines = src.splitlines()
    repo_rel = _rel_to(path, cfg.root_dir) or path.as_posix()

    def _snip(ln: int) -> str:
        return lines[ln - 1].strip() if 1 <= ln <= len(lines) else ""

    core_root_path = (cfg.root_dir / cfg.core_root) if cfg.core_root else None
    core_rel = _rel_to(path, core_root_path) if core_root_path else None
    in_core = core_rel is not None

    dsl_root_path = (cfg.root_dir / cfg.dsl_root) if cfg.dsl_root else None
    dsl_rel = _rel_to(path, dsl_root_path) if dsl_root_path else None
    in_dsl = dsl_rel is not None

    # SLK-INT-001: top-level torch or cutlass import in core package
    if in_core:
        for node in tree.body:
            if isinstance(node, ast.If) and _is_type_checking_if(node):
                continue
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod in {"torch", "cutlass"} or mod.startswith(("torch.", "cutlass.")):
                    _emit(findings, "SLK-INT-001", path, node.lineno, f"Top-level import from `{mod}` in core package.", _snip(node.lineno))
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in {"torch", "cutlass"} or a.name.startswith(("torch.", "cutlass.")):
                        _emit(findings, "SLK-INT-001", path, node.lineno, f"Top-level `import {a.name}` in core package.", _snip(node.lineno))

    # SLK-INT-002: configurable L0..L6 package DAG
    layers = cfg.layers_map()
    if in_core and core_rel and layers:
        mod = core_rel[:-3].replace("/", ".")
        if mod.endswith(".__init__"):
            mod = mod[:-9]
        top = mod.split(".")[0] if mod else "__init__"
        if top not in layers:
            _emit(findings, "SLK-INT-002", path, 1, f"Unclassified top-level module {top!r} — add to [tool.sleek.lint.layers].")
        else:
            src_layer = layers[top]
            acyclic = set(cfg.acyclic_layers)
            sym_map = cfg.symbol_map()
            for tgt, lineno in _sleek_top_imports(tree, mod, sym_map):
                tgt = sym_map.get(tgt, tgt)
                if tgt == top or tgt not in layers:
                    continue
                dst_layer = layers[tgt]
                if src_layer == dst_layer and src_layer in acyclic:
                    _emit(findings, "SLK-INT-002", path, lineno, f"Layer-{src_layer} cross-import {top!r} -> {tgt!r} is forbidden.", _snip(lineno))
                elif dst_layer > src_layer:
                    _emit(findings, "SLK-INT-002", path, lineno, f"Upward import {top!r} (L{src_layer}) -> {tgt!r} (L{dst_layer}).", _snip(lineno))

    # SLK-INT-003: DSL _core purity & _verify torch-free
    if in_dsl and dsl_rel:
        parts = dsl_rel.split("/")
        dsl_layer = parts[0] if len(parts) > 1 else ""
        fname = parts[-1]
        if dsl_layer == "_verify" and "torch" in src:
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        if a.name == "torch" or a.name.startswith("torch."):
                            _emit(findings, "SLK-INT-003", path, node.lineno, f"Forbidden `import {a.name}` in DSL `_verify`.", _snip(node.lineno))
                elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "torch":
                    _emit(findings, "SLK-INT-003", path, node.lineno, f"Forbidden `from {node.module} import ...` in DSL `_verify`.", _snip(node.lineno))
        if dsl_layer == "_core":
            allow_loader = fname in {"catalog.py", "registered.py"}
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CORE_BUILTINS:
                        _emit(findings, "SLK-INT-003", path, node.lineno, f"Forbidden dynamic call `{node.func.id}()` in DSL `_core`.", _snip(node.lineno))
                    elif not allow_loader and isinstance(node.func, ast.Attribute) and node.func.attr in _FORBIDDEN_CORE_LOADERS:
                        _emit(findings, "SLK-INT-003", path, node.lineno, f"Forbidden loader `.{node.func.attr}()` in DSL `_core`.", _snip(node.lineno))
                elif isinstance(node, ast.Import):
                    for a in node.names:
                        top_m = a.name.split(".")[0]
                        if top_m in _FORBIDDEN_CORE_IMPORT_MODULES and not (allow_loader and a.name == "importlib.util"):
                            _emit(findings, "SLK-INT-003", path, node.lineno, f"Forbidden dynamic import `{a.name}` in DSL `_core`.", _snip(node.lineno))
                        elif top_m not in _STDLIB:
                            _emit(findings, "SLK-INT-003", path, node.lineno, f"Non-stdlib import `{a.name}` in DSL `_core`.", _snip(node.lineno))
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    mod_s = node.module or ""
                    top_m = mod_s.split(".")[0] if mod_s else ""
                    if top_m in _FORBIDDEN_CORE_IMPORT_MODULES and not (allow_loader and mod_s == "importlib.util"):
                        _emit(findings, "SLK-INT-003", path, node.lineno, f"Forbidden dynamic `from {mod_s}` in DSL `_core`.", _snip(node.lineno))
                    elif top_m and top_m not in _STDLIB:
                        _emit(findings, "SLK-INT-003", path, node.lineno, f"Non-stdlib `from {mod_s}` in DSL `_core`.", _snip(node.lineno))
                elif isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_CORE_IMPORT_ATTRS:
                    _emit(findings, "SLK-INT-003", path, node.lineno, f"Forbidden dynamic import attr `.{node.attr}` in DSL `_core`.", _snip(node.lineno))

            # Internal _core L3..L5 DAG
            cmap = cfg.core_internal_map()
            if cmap and fname != "__init__.py":
                sub_parts = parts[1:-1]
                c_top = sub_parts[0] if sub_parts else fname[:-3]
                if c_top in cmap:
                    sl = cmap[c_top]
                    for node in ast.walk(tree):
                        if not isinstance(node, (ast.Import, ast.ImportFrom)):
                            continue
                        targets: list[str] = []
                        if isinstance(node, ast.Import):
                            for a in node.names:
                                if "._core." in a.name:
                                    targets.append(a.name.split("._core.", 1)[1].split(".")[0])
                        elif isinstance(node, ast.ImportFrom):
                            if node.level == 0 and "._core" in (node.module or ""):
                                tail = (node.module or "").split("._core", 1)[1]
                                if not tail:
                                    targets.extend(a.name for a in node.names if a.name != "*")
                                elif tail.startswith("."):
                                    targets.append(tail[1:].split(".")[0])
                            elif node.level > 0 and (node.level - 1) == len(sub_parts):
                                if node.module:
                                    targets.append(node.module.split(".")[0])
                                else:
                                    targets.extend(a.name for a in node.names if a.name != "*")
                        for tgt in targets:
                            if tgt in cmap and cmap[tgt] > sl:
                                _emit(findings, "SLK-INT-003", path, node.lineno, f"Upward `_core` import {c_top!r} (L{sl}) -> {tgt!r} (L{cmap[tgt]}).", _snip(node.lineno))

    # SLK-INT-005: SPDX license header
    if in_core:
        head = lines[:6]
        if not any("SPDX-License-Identifier:" in ln for ln in head):
            _emit(findings, "SLK-INT-005", path, 1, "Missing `SPDX-License-Identifier:` header.")

    # SLK-INT-006: unguarded cutlass import / pytest.importorskip("cutlass") in CPU tests
    is_test_file = ("tests/" in repo_rel or path.name.startswith("test_")) and path.suffix == ".py"
    if is_test_file and "cutlass" in src:
        mod_has_mark = False
        for stmt in tree.body:
            tgts: list[ast.expr] = []
            val: ast.expr | None = None
            if isinstance(stmt, ast.Assign):
                tgts = list(stmt.targets)
                val = stmt.value
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                tgts = [stmt.target]
                val = stmt.value
            if val is not None and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in tgts):
                for sub in ast.walk(val):
                    if isinstance(sub, ast.Attribute) and sub.attr in {"gpu", "compile"}:
                        mod_has_mark = True
                        break
                    if isinstance(sub, ast.Name) and sub.id in {"gpu", "compile"}:
                        mod_has_mark = True
                        break
        has_find_spec = False
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "importorskip"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and node.args[0].value.split(".")[0] == "cutlass"
            ):
                _emit(findings, "SLK-INT-006", path, node.lineno, "`pytest.importorskip('cutlass')` poisons xdist workers (use `importlib.util.find_spec`).", _snip(node.lineno))
            elif (
                isinstance(node, ast.Call)
                and (
                    (isinstance(node.func, ast.Name) and node.func.id == "find_spec")
                    or (isinstance(node.func, ast.Attribute) and node.func.attr == "find_spec")
                )
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and node.args[0].value.split(".")[0] == "cutlass"
            ):
                has_find_spec = True
        if not mod_has_mark and not has_find_spec:
            for node in tree.body:
                if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "cutlass":
                    _emit(findings, "SLK-INT-006", path, node.lineno, "Top-level unguarded `cutlass` import in test module.", _snip(node.lineno))
                elif isinstance(node, ast.Import) and any(a.name.split(".")[0] == "cutlass" for a in node.names):
                    _emit(findings, "SLK-INT-006", path, node.lineno, "Top-level unguarded `import cutlass` in test module.", _snip(node.lineno))
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                    if not _has_gpu_or_compile_marker(node):
                        for sub in ast.walk(node):
                            if isinstance(sub, ast.ImportFrom) and (sub.module or "").split(".")[0] == "cutlass":
                                _emit(findings, "SLK-INT-006", path, sub.lineno, "Unguarded `cutlass` import in unmarked CPU test.", _snip(sub.lineno))
                            elif isinstance(sub, ast.Import) and any(a.name.split(".")[0] == "cutlass" for a in sub.names):
                                _emit(findings, "SLK-INT-006", path, sub.lineno, "Unguarded `import cutlass` in unmarked CPU test.", _snip(sub.lineno))

    # SLK-INT-007: configured verification-boundary keywords/imports in library code
    if in_core and (cfg.forbidden_lib_keywords or cfg.forbidden_lib_imports):
        is_testing_file = any(
            repo_rel == t or (core_rel is not None and core_rel == t) or fnmatch.fnmatch(repo_rel, t)
            for t in cfg.testing_files
        )
        if not is_testing_file:
            kw_set = set(cfg.forbidden_lib_keywords)
            imp_set = set(cfg.forbidden_lib_imports)
            for node in ast.walk(tree):
                if isinstance(node, ast.keyword) and node.arg in kw_set:
                    _emit(findings, "SLK-INT-007", path, node.lineno, f"Forbidden keyword `{node.arg}=` in library code.", _snip(node.lineno))
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for arg in (*node.args.args, *node.args.kwonlyargs):
                        if arg.arg in kw_set:
                            _emit(findings, "SLK-INT-007", path, node.lineno, f"Forbidden parameter `{arg.arg}` in library code.", _snip(node.lineno))
                elif isinstance(node, ast.Import):
                    for a in node.names:
                        if a.name in imp_set:
                            _emit(findings, "SLK-INT-007", path, node.lineno, f"Forbidden import `{a.name}` in library code.", _snip(node.lineno))
                elif isinstance(node, ast.ImportFrom):
                    mod_s = node.module or ""
                    if mod_s in imp_set:
                        _emit(findings, "SLK-INT-007", path, node.lineno, f"Forbidden import from `{mod_s}` in library code.", _snip(node.lineno))
                    for a in node.names:
                        if a.name in imp_set:
                            _emit(findings, "SLK-INT-007", path, node.lineno, f"Forbidden import `{a.name}` in library code.", _snip(node.lineno))

    # SLK-INT-008: config-supplied forbidden patterns / word list
    pats = word_patterns if word_patterns is not None else _compile_word_list(cfg)
    if pats and in_core:
        for ln, raw in enumerate(lines, 1):
            for rx in pats:
                if rx.search(raw):
                    _emit(findings, "SLK-INT-008", path, ln, f"Matches configured forbidden pattern `{rx.pattern}`.", raw.strip())
                    break

    # SLK-INT-009: ResourceConstraint reading fields omitted from .fields tuple
    if "ResourceConstraint" in src:
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and ((isinstance(node.func, ast.Name) and node.func.id == "ResourceConstraint") or (isinstance(node.func, ast.Attribute) and node.func.attr == "ResourceConstraint"))):
                continue
            fields_kw = next((kw.value for kw in node.keywords if kw.arg == "fields"), None)
            if not isinstance(fields_kw, (ast.Tuple, ast.List, ast.Set)):
                continue
            declared = {e.value for e in fields_kw.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
            check_kw = next((kw.value for kw in node.keywords if kw.arg in {"fn", "check", "predicate"}), None)
            if check_kw is None:
                continue
            for sub in ast.walk(check_kw):
                if isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Constant) and isinstance(sub.slice.value, str):
                    k = sub.slice.value
                    if "." in k and k not in declared:
                        _emit(findings, "SLK-INT-009", path, sub.lineno, f"ResourceConstraint reads {k!r} omitted from `fields=` tuple.", _snip(sub.lineno))

    return findings


def check_internal_shell(path: Path, src: str) -> list[dict[str, Any]]:
    """Flag ``| head`` under ``set -euo pipefail`` (``SLK-INT-010``)."""
    if "pipefail" not in src or "| head" not in src and "|head" not in src:
        return []
    findings: list[dict[str, Any]] = []
    pipefail = False
    for ln, raw in enumerate(src.splitlines(), 1):
        s = raw.strip()
        if s.startswith("#"):
            continue
        if "set " in s and "pipefail" in s:
            pipefail = True
        if pipefail and _PIPE_HEAD_RE.search(s):
            _emit(findings, "SLK-INT-010", path, ln, "`| head` under `set -euo pipefail` risks SIGPIPE (rc=141).", s)
    return findings


__all__ = [
    "_compile_word_list",
    "check_internal_python",
    "check_internal_shell",
]
