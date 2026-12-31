# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Single-pass AST rules for ``SLK-PTX-001..004``, ``SLK-PY-001..034``, and ``SLK-AOT-002..003``."""
from __future__ import annotations

import ast
import fnmatch
import re
from pathlib import Path
from typing import Any

from ._config import LintConfig
from ._ignore import IgnoreTable
from ._rules import get_rule

# --- Shared regexes ---
_RAW_PTX_ENTRY_RE = re.compile(
    r"(?m)^\s*(?:(?:\.visible|_X)\s+)?\.entry\s+(?:[A-Za-z_$][\w$]*|%[sb]|%\([^)]+\)[sb]|\{[^{}]*\})\s*\("
)
_RAW_PTX_VERSION_RE = re.compile(r"(?m)^\s*\.version\s+\d+\.\d+")
_FORMAT_PLACEHOLDER_RE = re.compile(r"\{[^{}]*\}")
_PCT_PLACEHOLDER_RE = re.compile(r"%(?:\([^)]+\))?[#0\- +]?(?:\d+|\*)?(?:\.(?:\d+|\*))?[hlL]?[diouxXeEfFgGcrsaSb]")

_RAW_PTX_CALL_NAMES = frozenset({
    "compile_ptx_to_cubin",
    "compile_ptx_batch",
    "CompilePtxSpec",
    "ptx_header_lines",
    "get_native_kernel",
    "NativeKernel",
    "compile_ptx",
    "from_ptx",
    "typed_ptx",
})
_INLINE_PTX_CALL_NAMES = frozenset({"inline_ptx", "inline_asm", "llvm_inline_asm"})

_PTX_OPCODE_RE = re.compile(
    r"\b(?:"
    r"ld\.(?:global|shared|local|param|const)|st\.(?:global|shared|local|param)|"
    r"mov\.(?:u|s|b|f|pred)\d*|add\.(?:u|s|f)\d+|sub\.(?:u|s|f)\d+|"
    r"mul\.(?:lo|hi|wide|rn|f|u|s)|fma\.rn\.|cvt\.(?:rn|rs|rz|sat|f|bf|e\d)|"
    r"setp\.(?:eq|ne|lt|le|gt|ge)\.|shfl\.sync|redux\.sync|bar\.sync|barrier\.|"
    r"mbarrier\.|cp\.async|tcgen05\.|mma\.sync|wgmma\.|ldmatrix\.|stmatrix\.|"
    r"griddepcontrol\.|clusterlaunchcontrol\.|elect\.sync|atom\.|red\.|fence\."
    r")\b"
)
_PTX_VREG_OR_DECL_RE = re.compile(r"(?:%(?:r|rd|f|fd|p|q|h|b|u)\d+\b|\.reg\s+\.[a-z0-9]+\b)")

_STATEFUL_PTX_RE = re.compile(
    r"\b("
    r"ld\.|st\.|bar\.|barrier\.|shfl\.|redux\.|atom\.|red\.|mbarrier\.|"
    r"cp\.async|griddepcontrol\.|clusterlaunchcontrol\.|fence\.|membar\.|"
    r"tcgen05\.|wgmma\.|elect\.sync|vote\.|nanosleep|trap|brkpt|exit"
    r")\b"
)
_NAN_SWALLOW_MMA_RE = re.compile(r"\b(?:min|max)\.f32\b")
_PURE_PTX_LABEL_RE = re.compile(r"\bpure[- ]PTX\b", re.IGNORECASE)
_PURE_PTX_NEGATED_RE = re.compile(
    r"\b(?:not|no|non|zero|without|never|former|legacy|migrated\s+from|replaced|eliminat\w+)\s+(?:a\s+)?pure[- ]PTX\b",
    re.IGNORECASE,
)

_STREAM_PARAM_NAMES = frozenset({"stream", "eff_stream", "stream_handle"})
_STREAM_CTX_NAMES = frozenset({"stream", "_allocation_stream", "scoped_stream", "use_stream"})
_HOST_MUTATING_METHODS = frozenset({"copy_", "zero_", "fill_", "contiguous"})
_CAPTURE_FORBIDDEN_METHODS = frozenset({"item", "cpu", "tolist"})
_AOT_LAUNCHER_HINTS = (
    "CuteAotLauncher",
    "QuantAotLauncher",
    "ScalarAotLauncher",
    "get_cached_aot_launcher",
)
_RNG_CALL_HINTS = frozenset({"rand", "randn", "randint", "uniform", "normal", "dropout", "choice", "rng"})


# --- Hardened raw-PTX AST string folder (shared with tests/test_package_layers.py) ---

def docstring_node_ids(tree: ast.AST) -> set[int]:
    """Return object ids of docstring ``ast.Constant`` nodes across ``tree``."""
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                ids.add(id(first.value))
    return ids


def _const_str_or_bytes(node: ast.AST, doc_ids: set[int]) -> str | None:
    if isinstance(node, ast.Constant):
        if id(node) in doc_ids:
            return None
        val = node.value
        if isinstance(val, str):
            return val
        if isinstance(val, bytes):
            return val.decode("utf-8", errors="replace")
    return None


def _fold_string_expr(
    node: ast.AST,
    doc_ids: set[int],
    str_env: dict[str, str] | None = None,
    list_env: dict[str, list[str]] | None = None,
) -> str | None:
    lit = _const_str_or_bytes(node, doc_ids)
    if lit is not None:
        return lit
    if isinstance(node, ast.Name) and str_env is not None and node.id in str_env:
        return str_env[node.id]
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                parts.append(v.value)
            elif isinstance(v, ast.FormattedValue):
                sub = _fold_string_expr(v.value, doc_ids, str_env, list_env)
                parts.append(sub if sub is not None else "_X")
            else:
                parts.append("_X")
        return "".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _fold_string_expr(node.left, doc_ids, str_env, list_env)
        right = _fold_string_expr(node.right, doc_ids, str_env, list_env)
        if left is None and right is None:
            return None
        return (left if left is not None else "_X") + (right if right is not None else "_X")
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        tmpl = _fold_string_expr(node.left, doc_ids, str_env, list_env)
        if tmpl is not None:
            return _PCT_PLACEHOLDER_RE.sub("_X", tmpl.replace("%%", "%"))
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr == "join" and len(node.args) == 1 and not node.keywords:
                sep = _fold_string_expr(node.func.value, doc_ids, str_env, list_env)
                if sep is not None:
                    arg0 = node.args[0]
                    if isinstance(arg0, (ast.List, ast.Tuple)):
                        items = [
                            sub if (sub := _fold_string_expr(elt, doc_ids, str_env, list_env)) is not None else "_X"
                            for elt in arg0.elts
                        ]
                        return sep.join(items)
                    if isinstance(arg0, ast.Name) and list_env is not None and arg0.id in list_env:
                        return sep.join(list_env[arg0.id])
                    if (
                        isinstance(arg0, ast.GeneratorExp)
                        and len(arg0.generators) == 1
                        and isinstance(arg0.generators[0].iter, (ast.List, ast.Tuple))
                    ):
                        items = [
                            sub if (sub := _fold_string_expr(elt, doc_ids, str_env, list_env)) is not None else "_X"
                            for elt in arg0.generators[0].iter.elts
                        ]
                        return sep.join(items)
            elif attr in ("format", "format_map"):
                tmpl = _fold_string_expr(node.func.value, doc_ids, str_env, list_env)
                if tmpl is not None:
                    return _FORMAT_PLACEHOLDER_RE.sub("_X", tmpl.replace("{{", "{").replace("}}", "}"))
            elif attr in ("strip", "lstrip", "rstrip", "encode", "decode"):
                return _fold_string_expr(node.func.value, doc_ids, str_env, list_env)
            elif attr == "dedent" and len(node.args) == 1:
                return _fold_string_expr(node.args[0], doc_ids, str_env, list_env)
        elif isinstance(node.func, ast.Name) and node.func.id == "dedent" and len(node.args) == 1:
            return _fold_string_expr(node.args[0], doc_ids, str_env, list_env)
    return None


def _text_matches_raw_ptx(text: str | None) -> bool:
    return text is not None and bool(_RAW_PTX_ENTRY_RE.search(text) or _RAW_PTX_VERSION_RE.search(text))


def _walk_exprs_no_nested_stmts(node: ast.AST):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.stmt):
            continue
        if isinstance(child, ast.ExceptHandler):
            if child.type is not None:
                yield child.type
                yield from _walk_exprs_no_nested_stmts(child.type)
            continue
        if isinstance(child, ast.match_case):
            if child.guard is not None:
                yield child.guard
                yield from _walk_exprs_no_nested_stmts(child.guard)
            continue
        yield child
        yield from _walk_exprs_no_nested_stmts(child)


def _scan_stmt_block_raw_ptx(
    stmts: list[ast.stmt],
    doc_ids: set[int],
    str_env: dict[str, str],
    list_env: dict[str, list[str]],
    hits: list[tuple[int, str]],
    *,
    stop_at_first: bool = False,
) -> bool:
    for stmt in stmts:
        matched_stmt = False
        for sub in _walk_exprs_no_nested_stmts(stmt):
            txt = _fold_string_expr(sub, doc_ids, str_env, list_env)
            if _text_matches_raw_ptx(txt):
                hits.append((getattr(sub, "lineno", getattr(stmt, "lineno", 1)), "raw PTX `.entry`/`.version`"))
                matched_stmt = True
                if stop_at_first:
                    return True
                break
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            if isinstance(stmt.value, (ast.List, ast.Tuple)):
                list_env[name] = [
                    v if (v := _fold_string_expr(elt, doc_ids, str_env, list_env)) is not None else "_X"
                    for elt in stmt.value.elts
                ]
                str_env.pop(name, None)
            else:
                val = _fold_string_expr(stmt.value, doc_ids, str_env, list_env)
                if val is not None:
                    str_env[name] = val
                    list_env.pop(name, None)
                else:
                    str_env.pop(name, None)
                    list_env.pop(name, None)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            name = stmt.target.id
            if isinstance(stmt.value, (ast.List, ast.Tuple)):
                list_env[name] = [
                    v if (v := _fold_string_expr(elt, doc_ids, str_env, list_env)) is not None else "_X"
                    for elt in stmt.value.elts
                ]
                str_env.pop(name, None)
            else:
                val = _fold_string_expr(stmt.value, doc_ids, str_env, list_env)
                if val is not None:
                    str_env[name] = val
                    list_env.pop(name, None)
                else:
                    str_env.pop(name, None)
                    list_env.pop(name, None)
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.op, ast.Add) and isinstance(stmt.target, ast.Name):
            name = stmt.target.id
            if name in list_env and isinstance(stmt.value, (ast.List, ast.Tuple)):
                list_env[name].extend(
                    v if (v := _fold_string_expr(elt, doc_ids, str_env, list_env)) is not None else "_X"
                    for elt in stmt.value.elts
                )
            elif name in list_env and isinstance(stmt.value, ast.Name) and stmt.value.id in list_env:
                list_env[name].extend(list_env[stmt.value.id])
            else:
                rhs = _fold_string_expr(stmt.value, doc_ids, str_env, list_env)
                if rhs is not None:
                    str_env[name] = str_env.get(name, "") + rhs
                    if not matched_stmt and _text_matches_raw_ptx(str_env[name]):
                        hits.append((stmt.lineno, "raw PTX `.entry`/`.version`"))
                        if stop_at_first:
                            return True
        elif (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Attribute)
            and isinstance(stmt.value.func.value, ast.Name)
            and stmt.value.func.value.id in list_env
            and len(stmt.value.args) == 1
        ):
            name = stmt.value.func.value.id
            attr = stmt.value.func.attr
            arg0 = stmt.value.args[0]
            if attr == "append":
                v = _fold_string_expr(arg0, doc_ids, str_env, list_env)
                list_env[name].append(v if v is not None else "_X")
            elif attr == "extend":
                if isinstance(arg0, (ast.List, ast.Tuple)):
                    list_env[name].extend(
                        v if (v := _fold_string_expr(elt, doc_ids, str_env, list_env)) is not None else "_X"
                        for elt in arg0.elts
                    )
                elif isinstance(arg0, ast.Name) and arg0.id in list_env:
                    list_env[name].extend(list_env[arg0.id])

        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            child_str = dict(str_env)
            child_list = {k: list(v) for k, v in list_env.items()}
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for arg in (
                    *stmt.args.posonlyargs,
                    *stmt.args.args,
                    *stmt.args.kwonlyargs,
                    *([stmt.args.vararg] if stmt.args.vararg else []),
                    *([stmt.args.kwarg] if stmt.args.kwarg else []),
                ):
                    child_str.pop(arg.arg, None)
                    child_list.pop(arg.arg, None)
            if _scan_stmt_block_raw_ptx(
                stmt.body, doc_ids, child_str, child_list, hits, stop_at_first=stop_at_first
            ):
                if stop_at_first:
                    return True
            continue

        for child_body_attr in ("body", "orelse", "finalbody"):
            child = getattr(stmt, child_body_attr, None)
            if isinstance(child, list) and child and isinstance(child[0], ast.stmt):
                if _scan_stmt_block_raw_ptx(child, doc_ids, str_env, list_env, hits, stop_at_first=stop_at_first):
                    if stop_at_first:
                        return True
        if isinstance(stmt, (ast.Try, ast.TryStar)):
            for h in stmt.handlers:
                if _scan_stmt_block_raw_ptx(h.body, doc_ids, str_env, list_env, hits, stop_at_first=stop_at_first):
                    if stop_at_first:
                        return True
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases:
                if _scan_stmt_block_raw_ptx(
                    case.body, doc_ids, str_env, list_env, hits, stop_at_first=stop_at_first
                ):
                    if stop_at_first:
                        return True
    return bool(hits)


def find_raw_ptx_hits(tree: ast.AST, *, doc_ids: set[int] | None = None, stop_at_first: bool = False) -> list[tuple[int, str]]:
    """Return ``[(lineno, trigger)]`` for raw PTX ``.entry``/``.version`` string builders."""
    if not isinstance(tree, ast.Module):
        return []
    ids = doc_ids if doc_ids is not None else docstring_node_ids(tree)
    hits: list[tuple[int, str]] = []
    _scan_stmt_block_raw_ptx(tree.body, ids, {}, {}, hits, stop_at_first=stop_at_first)
    return hits


def source_contains_raw_ptx_entry(source: str, filename: str = "<string>") -> bool:
    """Return True if ``source`` builds a raw PTX ``.entry`` or ``.version`` string outside docstrings."""
    tree = ast.parse(source, filename=filename)
    return bool(find_raw_ptx_hits(tree, stop_at_first=True))


# --- Helpers ---

def _rel_posix(path: Path, cfg: LintConfig) -> str:
    try:
        rel = path.resolve().relative_to(cfg.root_dir.resolve()).as_posix()
    except ValueError:
        rel = path.as_posix()
    if cfg.core_root:
        cr = cfg.core_root.rstrip("/") + "/"
        if rel.startswith(cr):
            return rel[len(cr):]
    return rel


def _matches_any(rel_posix: str, core_rel: str, patterns: tuple[str, ...]) -> bool:
    for pat in patterns:
        p = pat.replace("\\", "/")
        if rel_posix == p or core_rel == p or fnmatch.fnmatch(rel_posix, p) or fnmatch.fnmatch(core_rel, p):
            return True
    return False


def _is_test_or_ptx_pkg(rel_posix: str) -> bool:
    parts = rel_posix.split("/")
    if "sleek-ptx" in parts or "sleek_ptx" in parts:
        return True
    name = parts[-1]
    return "tests" in parts or name.startswith("test_") or name.endswith("_test.py")


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _is_regex_compile_call(node: ast.Call) -> bool:
    return (
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "compile"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id in {"re", "_re", "regex"}
    )


def _const_str(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return " ".join(v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _const_str(node.left)
        right = _const_str(node.right)
        if left is not None or right is not None:
            return f"{left or ''} {right or ''}"
    return None


def _is_small_mask(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and 0 < node.value <= 63:
        return True
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        return _is_small_mask(node.args[0])
    return False


def _is_safe_shift_rhs(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and 0 <= node.value < 64:
        return True
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        fname = _call_name(node)
        if fname in {"Int32", "Uint32", "Int64", "Uint64", "Int16", "Uint16", "Int8", "Uint8", "int"}:
            return _is_safe_shift_rhs(node.args[0])
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd):
        return _is_small_mask(node.left) or _is_small_mask(node.right)
    return False


def _is_cute_decorator(dec: ast.expr) -> bool:
    if isinstance(dec, ast.Call):
        dec = dec.func
    return (isinstance(dec, ast.Attribute) and dec.attr in {"jit", "kernel"}) or (
        isinstance(dec, ast.Name) and dec.id in {"jit", "kernel"}
    )


def _is_stream_with_item(item: ast.withitem) -> bool:
    return isinstance(item.context_expr, ast.Call) and _call_name(item.context_expr) in _STREAM_CTX_NAMES


def _is_graph_capture_with_item(item: ast.withitem) -> bool:
    if not isinstance(item.context_expr, ast.Call):
        return False
    nm = _call_name(item.context_expr)
    if nm == "graph":
        fn = item.context_expr.func
        if isinstance(fn, ast.Attribute):
            return True
    return nm == "capture_graph"


def _has_stream_param(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    all_args = (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)
    return any(a.arg in _STREAM_PARAM_NAMES for a in all_args)


def _is_type_checking_if(node: ast.If) -> bool:
    t = node.test
    return (isinstance(t, ast.Name) and t.id == "TYPE_CHECKING") or (
        isinstance(t, ast.Attribute) and t.attr == "TYPE_CHECKING"
    )


def _emit(
    out: list[dict[str, Any]],
    rule_id: str,
    path: str,
    line: int,
    col: int | None,
    fn_name: str,
    message: str,
    snippet: str = "",
) -> None:
    r = get_rule(rule_id)
    out.append({
        "rule_id": r.rule_id,
        "severity": r.default_severity,
        "function": fn_name,
        "line": snippet or None,
        "line_number": line,
        "column": col,
        "message": message,
        "fix": r.fix,
        "source_file": path,
    })


def _collect_inline_ptx_str_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _call_name(node) in _INLINE_PTX_CALL_NAMES:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    ids.add(id(sub))
    return ids


def run_python_rules(
    path: Path,
    src: str,
    tree: ast.Module,
    cfg: LintConfig,
    ignores: IgnoreTable,
) -> tuple[list[dict[str, Any]], bool]:
    """Run all ``SLK-PTX-001..004``, ``SLK-PY-001..034``, and ``SLK-AOT-002..003`` rules on one AST.

    Returns ``(raw_findings, matched_raw_ptx_allowlist)``.
    """
    findings: list[dict[str, Any]] = []
    spath = str(path)
    lines = src.splitlines()
    core_rel = _rel_posix(path, cfg)
    try:
        repo_rel = path.resolve().relative_to(cfg.root_dir.resolve()).as_posix()
    except ValueError:
        repo_rel = path.as_posix()

    is_exempt_ptx_file = _is_test_or_ptx_pkg(repo_rel)
    in_raw_allow = _matches_any(repo_rel, core_rel, cfg.raw_ptx_allowlist)
    in_inline_allow = _matches_any(repo_rel, core_rel, cfg.inline_ptx_allowlist)
    doc_ids = docstring_node_ids(tree)
    inline_str_ids = _collect_inline_ptx_str_ids(tree)

    def _snip(ln: int) -> str:
        return lines[ln - 1].strip() if 1 <= ln <= len(lines) else ""

    # --- 1. Raw standalone PTX detection (SLK-PTX-001) ---
    raw_ptx_hits: list[tuple[int, str]] = []
    if (".entry" in src or ".version" in src) and not is_exempt_ptx_file:
        raw_ptx_hits = find_raw_ptx_hits(tree, doc_ids=doc_ids, stop_at_first=False)
        if not in_raw_allow:
            for ln, trig in raw_ptx_hits[:3]:
                _emit(
                    findings,
                    "SLK-PTX-001",
                    spath,
                    ln,
                    1,
                    "<module>",
                    f"Raw standalone PTX ({trig}) detected. Prefer Sleek DSL or CuTe DSL.",
                    _snip(ln),
                )

    has_raw_ptx_in_file = bool(raw_ptx_hits)
    uses_aot_launcher = any(tok in src for tok in _AOT_LAUNCHER_HINTS)
    has_l2_256b_guard = ("supports_v8_256b" in src) or ("supports_l2_256b_hint" in src)
    has_dtype_guard = "dtype_name" in src
    has_capture_guard = "_capture" in src and "depth" in src
    is_spec_file = any(fnmatch.fnmatch(path.name, g) for g in cfg.aot_spec_globs)
    has_l2_reset = False
    l2_leak_candidates: list[tuple[int, int, str, str]] = []

    # Check top-level future annotations + imports
    future_ann_lines: list[int] = []
    has_cute_or_kernel = False
    for node in tree.body:
        if isinstance(node, ast.If) and _is_type_checking_if(node):
            continue
        if isinstance(node, ast.ImportFrom) and (node.module or "") == "__future__":
            if any(a.name == "annotations" for a in node.names):
                future_ann_lines.append(node.lineno)

    # Check SLK-PTX-003 (a): SLK-PTX-001 ignores missing `-- <reason>`
    for d in ignores.all_directives():
        if "SLK-PTX-001" in d.rules and len(d.reason.strip()) < 6:
            _emit(
                findings,
                "SLK-PTX-003",
                spath,
                d.line,
                1,
                "<module>",
                "Suppression for SLK-PTX-001 requires a justification comment: -- <hardware/ABI reason>.",
                _snip(d.line),
            )

    # --- 2. Single-pass recursive AST visitor ---
    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.fn_stack: list[str] = ["<module>"]
            self.in_cute = 0
            self.in_stream_fn = 0
            self.in_stream_with = 0
            self.in_capture_with = 0
            self.in_loop = 0
            self.resolved_stream_vars: list[set[str]] = [set()]
            self.in_custom_vjp = 0
            self.in_capturable_helper = 0

        @property
        def cur_fn(self) -> str:
            return self.fn_stack[-1]

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            mod = node.module or ""
            if mod == "sleek" or mod.startswith("sleek.") or mod == "sleek_ptx" or mod.startswith("sleek_ptx."):
                if any(seg.startswith("_") for seg in mod.split(".")):
                    _emit(
                        findings,
                        "SLK-PY-020",
                        spath,
                        node.lineno,
                        node.col_offset + 1,
                        self.cur_fn,
                        f"Private import `from {mod} import ...` couples callers to internal APIs.",
                        _snip(node.lineno),
                    )
                else:
                    for alias in node.names:
                        if alias.name.startswith("_"):
                            _emit(
                                findings,
                                "SLK-PY-020",
                                spath,
                                node.lineno,
                                node.col_offset + 1,
                                self.cur_fn,
                                f"Private symbol import `from {mod} import {alias.name}`.",
                                _snip(node.lineno),
                            )

        def visit_Import(self, node: ast.Import) -> None:
            for alias in node.names:
                nm = alias.name
                if (nm.startswith("sleek.") or nm.startswith("sleek_ptx.")) and any(
                    seg.startswith("_") for seg in nm.split(".")
                ):
                    _emit(
                        findings,
                        "SLK-PY-020",
                        spath,
                        node.lineno,
                        node.col_offset + 1,
                        self.cur_fn,
                        f"Private module import `import {nm}`.",
                        _snip(node.lineno),
                    )

        def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            nonlocal has_cute_or_kernel
            is_cute = any(_is_cute_decorator(d) for d in node.decorator_list)
            is_custom_vjp = any(
                (isinstance(d, ast.Name) and d.id == "custom_vjp")
                or (isinstance(d, ast.Call) and _call_name(d) == "custom_vjp")
                or (isinstance(d, ast.Attribute) and d.attr == "custom_vjp")
                for d in node.decorator_list
            )
            if is_cute:
                has_cute_or_kernel = True
            is_stream = _has_stream_param(node) and not is_cute
            is_capturable = is_stream or any(k in node.name.lower() for k in ("capture", "step_graph", "graph_step"))
            self.fn_stack.append(node.name)
            self.resolved_stream_vars.append(set())
            self.in_cute += int(is_cute)
            self.in_custom_vjp += int(is_custom_vjp)
            self.in_capturable_helper += int(is_capturable)
            prev_with = self.in_stream_with
            if is_stream:
                self.in_stream_fn += 1
                self.in_stream_with = 0
            self.generic_visit(node)
            if is_stream:
                self.in_stream_fn -= 1
                self.in_stream_with = prev_with
            self.in_capturable_helper -= int(is_capturable)
            self.in_custom_vjp -= int(is_custom_vjp)
            self.in_cute -= int(is_cute)
            self.resolved_stream_vars.pop()
            self.fn_stack.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self._visit_fn(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self._visit_fn(node)

        def visit_For(self, node: ast.For) -> None:
            self.in_loop += 1
            self.generic_visit(node)
            self.in_loop -= 1

        def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
            self.in_loop += 1
            self.generic_visit(node)
            self.in_loop -= 1

        def visit_While(self, node: ast.While) -> None:
            self.in_loop += 1
            self.generic_visit(node)
            self.in_loop -= 1

        def visit_ListComp(self, node: ast.ListComp) -> None:
            self.in_loop += 1
            self.generic_visit(node)
            self.in_loop -= 1

        def visit_SetComp(self, node: ast.SetComp) -> None:
            self.in_loop += 1
            self.generic_visit(node)
            self.in_loop -= 1

        def visit_DictComp(self, node: ast.DictComp) -> None:
            self.in_loop += 1
            self.generic_visit(node)
            self.in_loop -= 1

        def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
            self.in_loop += 1
            self.generic_visit(node)
            self.in_loop -= 1

        def visit_With(self, node: ast.With) -> None:
            es = any(_is_stream_with_item(i) for i in node.items)
            eg = any(_is_graph_capture_with_item(i) for i in node.items)
            for i in node.items:
                self.visit(i)
            self.in_stream_with += int(es)
            self.in_capture_with += int(eg)
            for stmt in node.body:
                self.visit(stmt)
            self.in_capture_with -= int(eg)
            self.in_stream_with -= int(es)

        def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
            es = any(_is_stream_with_item(i) for i in node.items)
            eg = any(_is_graph_capture_with_item(i) for i in node.items)
            for i in node.items:
                self.visit(i)
            self.in_stream_with += int(es)
            self.in_capture_with += int(eg)
            for stmt in node.body:
                self.visit(stmt)
            self.in_capture_with -= int(eg)
            self.in_stream_with -= int(es)

        def visit_Assign(self, node: ast.Assign) -> None:
            if isinstance(node.value, ast.Call) and _call_name(node.value) in {"resolve_stream", "resolve_stream_handle"}:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        self.resolved_stream_vars[-1].add(tgt.id)
            self.generic_visit(node)

        def visit_Constant(self, node: ast.Constant) -> None:
            if not isinstance(node.value, str) or id(node) in doc_ids:
                return
            val = node.value
            # SLK-PY-005: unguarded .L2::256B
            if ".L2::256B" in val and not has_l2_256b_guard:
                _emit(
                    findings,
                    "SLK-PY-005",
                    spath,
                    node.lineno,
                    node.col_offset + 1,
                    self.cur_fn,
                    "`.L2::256B` cache hint used without `supports_l2_256b_hint(target)` / `supports_v8_256b(target)` guard.",
                    _snip(node.lineno),
                )
            # SLK-PTX-004: hand-authored PTX fragment outside inline_ptx args
            if (
                not is_exempt_ptx_file
                and not in_raw_allow
                and id(node) not in inline_str_ids
                and len(val) >= 12
                and _PTX_OPCODE_RE.search(val)
                and _PTX_VREG_OR_DECL_RE.search(val)
            ):
                _emit(
                    findings,
                    "SLK-PTX-004",
                    spath,
                    node.lineno,
                    node.col_offset + 1,
                    self.cur_fn,
                    "Hand-authored PTX fragment (opcode + virtual register) outside `inline_ptx`.",
                    _snip(node.lineno),
                )
            # SLK-AOT-003: hardcoded AOT export prefix outside *_spec() modules
            if cfg.aot_export_prefixes and not is_spec_file and not is_exempt_ptx_file:
                for pref in cfg.aot_export_prefixes:
                    if val.startswith(pref):
                        _emit(
                            findings,
                            "SLK-AOT-003",
                            spath,
                            node.lineno,
                            node.col_offset + 1,
                            self.cur_fn,
                            f"Hardcoded AOT export prefix {pref!r} outside canonical spec module.",
                            _snip(node.lineno),
                        )
                        break

        def visit_Call(self, node: ast.Call) -> None:
            nonlocal has_raw_ptx_in_file, has_l2_reset
            fn = _call_name(node)

            # SLK-PTX-001: raw standalone PTX compile/load calls
            if fn in _RAW_PTX_CALL_NAMES and not is_exempt_ptx_file:
                has_raw_ptx_in_file = True
                if not in_raw_allow:
                    _emit(
                        findings,
                        "SLK-PTX-001",
                        spath,
                        node.lineno,
                        node.col_offset + 1,
                        self.cur_fn,
                        f"Raw standalone PTX API `{fn}(...)` detected. Prefer Sleek DSL or CuTe DSL.",
                        _snip(node.lineno),
                    )

            # SLK-PTX-002 + SLK-PY-002 + SLK-PY-004: inline_ptx / inline_asm
            if fn in _INLINE_PTX_CALL_NAMES:
                if not is_exempt_ptx_file and not in_inline_allow:
                    _emit(
                        findings,
                        "SLK-PTX-002",
                        spath,
                        node.lineno,
                        node.col_offset + 1,
                        self.cur_fn,
                        f"Inline PTX intrinsic `{fn}(...)` outside allowlisted intrinsic modules.",
                        _snip(node.lineno),
                    )
                has_se_false = any(
                    kw.arg == "has_side_effects" and isinstance(kw.value, ast.Constant) and kw.value.value is False
                    for kw in node.keywords
                )
                ptx_text = _const_str(node.args[0]) if node.args else None
                if has_se_false and ptx_text and _STATEFUL_PTX_RE.search(ptx_text):
                    _emit(
                        findings,
                        "SLK-PY-002",
                        spath,
                        node.lineno,
                        node.col_offset + 1,
                        self.cur_fn,
                        "Stateful/memory/sync PTX inside `inline_ptx(..., has_side_effects=False)`.",
                        _snip(node.lineno),
                    )
                if ptx_text and _NAN_SWALLOW_MMA_RE.search(ptx_text) and ".NaN." not in ptx_text:
                    _emit(
                        findings,
                        "SLK-PY-004",
                        spath,
                        node.lineno,
                        node.col_offset + 1,
                        self.cur_fn,
                        "Inline PTX `min.f32`/`max.f32` swallows NaN (use `min.NaN.f32`/`max.NaN.f32` to propagate).",
                        _snip(node.lineno),
                    )

            # SLK-PY-011: unwrapped mutating tensor op inside stream= fn
            if (
                self.in_stream_fn > 0
                and self.in_stream_with == 0
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in _HOST_MUTATING_METHODS
            ):
                _emit(
                    findings,
                    "SLK-PY-011",
                    spath,
                    node.lineno,
                    node.col_offset + 1,
                    self.cur_fn,
                    f"`.{node.func.attr}()` inside a `stream=` function outside `with ...stream(...):`.",
                    _snip(node.lineno),
                )

            # SLK-PY-013: missing keep_tensors= on AOT launcher call/launch
            if (
                uses_aot_launcher
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"call", "launch"}
                and self.in_cute == 0
            ):
                recv_s = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
                if not recv_s and isinstance(node.func.value, ast.Attribute):
                    recv_s = node.func.value.attr
                if any(k in recv_s.lower() for k in ("launcher", "aot", "kernel", "_k")):
                    kw_names = {kw.arg for kw in node.keywords}
                    if "keep_tensors" not in kw_names and "keep" not in kw_names and (len(node.args) + len(node.keywords) >= 2):
                        _emit(
                            findings,
                            "SLK-PY-013",
                            spath,
                            node.lineno,
                            node.col_offset + 1,
                            self.cur_fn,
                            f"`{recv_s}.{node.func.attr}(...)` missing explicit `keep_tensors=`.",
                            _snip(node.lineno),
                        )

            # SLK-PY-014: host sync / compile inside CUDA Graph capture
            if self.in_capture_with > 0:
                bad_cap = False
                if isinstance(node.func, ast.Attribute) and node.func.attr in _CAPTURE_FORBIDDEN_METHODS:
                    bad_cap = True
                elif isinstance(node.func, ast.Attribute) and node.func.attr == "numpy":
                    if any(kw.arg == "force" and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in node.keywords):
                        bad_cap = True
                elif fn == "bool" and node.args:
                    bad_cap = True
                elif fn == "compile" and not _is_regex_compile_call(node):
                    bad_cap = True
                if bad_cap:
                    _emit(
                        findings,
                        "SLK-PY-014",
                        spath,
                        node.lineno,
                        node.col_offset + 1,
                        self.cur_fn,
                        f"`{fn}(...)` inside CUDA Graph capture raises CaptureError.",
                        _snip(node.lineno),
                    )

            # SLK-PY-015: upgrade_pdl_edges() without verify="auto"|"strict"
            if fn == "upgrade_pdl_edges":
                verify_kw = next((kw.value for kw in node.keywords if kw.arg == "verify"), None)
                is_verified = (
                    isinstance(verify_kw, ast.Constant)
                    and isinstance(verify_kw.value, str)
                    and verify_kw.value in {"auto", "strict"}
                )
                if not is_verified:
                    _emit(
                        findings,
                        "SLK-PY-015",
                        spath,
                        node.lineno,
                        node.col_offset + 1,
                        self.cur_fn,
                        "`upgrade_pdl_edges()` without `verify='auto'|'strict'` requires every captured node to pass `sleek-ptx` `pdl_lint`.",
                        _snip(node.lineno),
                    )

            # SLK-PY-018: persisting L2 cache carve-out without cleanup
            if fn == "reset_persisting_l2_cache_size":
                has_l2_reset = True
            elif fn == "set_persisting_l2_cache_size":
                nb_arg = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "nbytes"), None)
                nb_const = _const_number(nb_arg) if nb_arg is not None else None
                if nb_const is not None:
                    if nb_const == 0:
                        has_l2_reset = True
                    elif nb_const > 0:
                        l2_leak_candidates.append((
                            node.lineno,
                            node.col_offset + 1,
                            self.cur_fn,
                            "`set_persisting_l2_cache_size(...)` called without matching `reset_persisting_l2_cache_size()` or `set_persisting_l2_cache_size(0)` in module.",
                        ))
                elif nb_arg is not None:
                    l2_leak_candidates.append((
                        node.lineno,
                        node.col_offset + 1,
                        self.cur_fn,
                        "`set_persisting_l2_cache_size(...)` called without matching `reset_persisting_l2_cache_size()` or `set_persisting_l2_cache_size(0)` in module.",
                    ))
            elif fn == "l2_persist_window":
                restore_kw = next((kw.value for kw in node.keywords if kw.arg == "restore_limit"), None)
                auto_kw = next((kw.value for kw in node.keywords if kw.arg == "auto_limit"), None)
                hit_kw = next((kw.value for kw in node.keywords if kw.arg == "hit_ratio"), None)
                nb_arg = node.args[1] if len(node.args) >= 2 else next((kw.value for kw in node.keywords if kw.arg == "num_bytes"), None)
                has_restore = isinstance(restore_kw, ast.Constant) and restore_kw.value is True
                auto_off = isinstance(auto_kw, ast.Constant) and auto_kw.value is False
                nb_const = _const_number(nb_arg) if nb_arg is not None else None
                hr_const = _const_number(hit_kw) if hit_kw is not None else None
                zero_nb = nb_const is not None and nb_const <= 0
                zero_hr = hr_const is not None and hr_const <= 0.0
                if not has_restore and not auto_off and not zero_nb and not zero_hr:
                    l2_leak_candidates.append((
                        node.lineno,
                        node.col_offset + 1,
                        self.cur_fn,
                        "`l2_persist_window(...)` without `restore_limit=True` or module-level `reset_persisting_l2_cache_size()` leaks the persisting L2 carve-out.",
                    ))

            # SLK-PY-019: offload_blocks(..., allocator=<non-None>) inside a loop
            if self.in_loop > 0 and fn == "offload_blocks":
                alloc_kw = next((kw.value for kw in node.keywords if kw.arg == "allocator"), None)
                if alloc_kw is not None and not (isinstance(alloc_kw, ast.Constant) and alloc_kw.value is None):
                    _emit(
                        findings,
                        "SLK-PY-019",
                        spath,
                        node.lineno,
                        node.col_offset + 1,
                        self.cur_fn,
                        "`offload_blocks(..., allocator=...)` with a non-`None` allocator inside a loop causes duplicate `begin_offload` on shared multi-layer allocators.",
                        _snip(node.lineno),
                    )

            # SLK-PY-016: active_device_arch / device_attribute without _capture.depth guard
            if fn in {"active_device_arch", "device_attribute"} and self.in_capturable_helper > 0 and not has_capture_guard:
                _emit(
                    findings,
                    "SLK-PY-016",
                    spath,
                    node.lineno,
                    node.col_offset + 1,
                    self.cur_fn,
                    f"`{fn}()` reachable in capturable helper without `_capture.depth` guard.",
                    _snip(node.lineno),
                )

            # SLK-PY-017: double stream resolution passing stream=None
            if self.resolved_stream_vars[-1]:
                for kw in node.keywords:
                    if kw.arg == "stream" and isinstance(kw.value, ast.Constant) and kw.value.value is None:
                        _emit(
                            findings,
                            "SLK-PY-017",
                            spath,
                            node.lineno,
                            node.col_offset + 1,
                            self.cur_fn,
                            "Passing `stream=None` after resolving an explicit stream drops routing.",
                            _snip(node.lineno),
                        )

            # SLK-PY-021: dynamic-shape recompile traps
            if (
                self.in_loop > 0
                and fn in {"compile", "compile_program_aot", "compile_cute_factory_aot"}
                and not _is_regex_compile_call(node)
            ):
                _emit(
                    findings,
                    "SLK-PY-021",
                    spath,
                    node.lineno,
                    node.col_offset + 1,
                    self.cur_fn,
                    f"`{fn}(...)` called inside a loop; hoist compilation to avoid recompile thrash.",
                    _snip(node.lineno),
                )
            if fn == "ParameterizedGraph" and not any(kw.arg == "dynamic_dims" for kw in node.keywords):
                _emit(
                    findings,
                    "SLK-PY-021",
                    spath,
                    node.lineno,
                    node.col_offset + 1,
                    self.cur_fn,
                    "`ParameterizedGraph(...)` without `dynamic_dims=` may re-trace per shape.",
                    _snip(node.lineno),
                )

            # SLK-PY-023: sm10_family=True target collapse
            for kw in node.keywords:
                if kw.arg == "sm10_family" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    _emit(
                        findings,
                        "SLK-PY-023",
                        spath,
                        node.lineno,
                        node.col_offset + 1,
                        self.cur_fn,
                        "`sm10_family=True` collapses live `sm_103a`/`sm_100a` to `sm_100f`.",
                        _snip(node.lineno),
                    )

            # SLK-PY-030: BF16 Trainer(master_weights=False) without SR
            if fn == "Trainer":
                kws = {kw.arg: kw.value for kw in node.keywords if kw.arg}
                mw = kws.get("master_weights")
                opt = kws.get("optimizer")
                sr = kws.get("stochastic_rounding")
                if (
                    isinstance(mw, ast.Constant)
                    and mw.value is False
                    and not (isinstance(opt, ast.Constant) and isinstance(opt.value, str) and "sr" in opt.value.lower())
                    and not (isinstance(sr, ast.Constant) and sr.value is True)
                ):
                    _emit(
                        findings,
                        "SLK-PY-030",
                        spath,
                        node.lineno,
                        node.col_offset + 1,
                        self.cur_fn,
                        "`Trainer(..., master_weights=False)` without `adamw_sr` or `stochastic_rounding=True`.",
                        _snip(node.lineno),
                    )

            # SLK-PY-031: cross_entropy(softmax(...)) or sigmoid(...)
            if fn == "cross_entropy" and node.args and isinstance(node.args[0], ast.Call):
                inner = _call_name(node.args[0])
                if inner in {"softmax", "sigmoid", "log_softmax"}:
                    _emit(
                        findings,
                        "SLK-PY-031",
                        spath,
                        node.lineno,
                        node.col_offset + 1,
                        self.cur_fn,
                        f"`cross_entropy({inner}(...))` expects raw unnormalized logits.",
                        _snip(node.lineno),
                    )
                elif inner == "linear":
                    pass

            # SLK-PY-032: arena.view("master", ...) without dtype_name guard
            if (
                fn == "view"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "master"
                and not has_dtype_guard
            ):
                _emit(
                    findings,
                    "SLK-PY-032",
                    spath,
                    node.lineno,
                    node.col_offset + 1,
                    self.cur_fn,
                    "`arena.view('master', ...)` without `dtype_name != 'float32'` guard reads frozen FP32 weights.",
                    _snip(node.lineno),
                )

            # SLK-PY-033: RNG inside custom_vjp without deterministic=False
            if self.in_custom_vjp > 0 and fn.lower() in _RNG_CALL_HINTS:
                _emit(
                    findings,
                    "SLK-PY-033",
                    spath,
                    node.lineno,
                    node.col_offset + 1,
                    self.cur_fn,
                    f"RNG/stateful call `{fn}()` inside `@custom_vjp` (verify `deterministic=False` or stateless key).",
                    _snip(node.lineno),
                )

            # SLK-PY-034: optimize=False on value_and_grad / cross_entropy(linear(...))
            if fn == "value_and_grad":
                opt_kw = next((kw.value for kw in node.keywords if kw.arg == "optimize"), None)
                if isinstance(opt_kw, ast.Constant) and opt_kw.value is False and "cross_entropy" in src and "linear" in src:
                    _emit(
                        findings,
                        "SLK-PY-034",
                        spath,
                        node.lineno,
                        node.col_offset + 1,
                        self.cur_fn,
                        "`optimize=False` disables fused `linear_cross_entropy` lowering.",
                        _snip(node.lineno),
                    )

            # SLK-AOT-002: mismatched pdl flag check inside same file handled below
            self.generic_visit(node)

        def visit_Attribute(self, node: ast.Attribute) -> None:
            if (
                node.attr == "name"
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "dtype"
            ):
                _emit(
                    findings,
                    "SLK-PY-012",
                    spath,
                    node.lineno,
                    node.col_offset + 1,
                    self.cur_fn,
                    "Direct `.dtype.name` access fails on `torch.Tensor` (use `sleek.ptx.dtype_name(t)`).",
                    _snip(node.lineno),
                )
            self.generic_visit(node)

        def visit_BinOp(self, node: ast.BinOp) -> None:
            if (
                self.in_cute > 0
                and isinstance(node.op, (ast.LShift, ast.RShift))
                and not _is_safe_shift_rhs(node.right)
            ):
                _emit(
                    findings,
                    "SLK-PY-003",
                    spath,
                    node.lineno,
                    node.col_offset + 1,
                    self.cur_fn,
                    "Dynamic bit-shift inside `@cute.jit`/`@cute.kernel` (check shift < bitwidth).",
                    _snip(node.lineno),
                )
            self.generic_visit(node)

        def visit_BoolOp(self, node: ast.BoolOp) -> None:
            if self.in_stream_fn > 0 and isinstance(node.op, ast.Or) and len(node.values) == 2:
                lhs, rhs = node.values
                if (
                    isinstance(lhs, ast.Name)
                    and lhs.id in _STREAM_PARAM_NAMES
                    and isinstance(rhs, ast.Constant)
                    and rhs.value == 0
                ):
                    _emit(
                        findings,
                        "SLK-PY-010",
                        spath,
                        node.lineno,
                        node.col_offset + 1,
                        self.cur_fn,
                        f"`{lhs.id} or 0` collapses ambient `None` to stream `0`.",
                        _snip(node.lineno),
                    )
            self.generic_visit(node)

        def visit_IfExp(self, node: ast.IfExp) -> None:
            if (
                self.in_stream_fn > 0
                and isinstance(node.body, ast.Constant)
                and node.body.value == 0
                and isinstance(node.test, ast.Compare)
                and isinstance(node.test.left, ast.Name)
                and node.test.left.id in _STREAM_PARAM_NAMES
                and len(node.test.ops) == 1
                and isinstance(node.test.ops[0], ast.Is)
                and isinstance(node.test.comparators[0], ast.Constant)
                and node.test.comparators[0].value is None
            ):
                _emit(
                    findings,
                    "SLK-PY-010",
                    spath,
                    node.lineno,
                    node.col_offset + 1,
                    self.cur_fn,
                    f"`0 if {node.test.left.id} is None else ...` silently drops ambient Sleek stream.",
                    _snip(node.lineno),
                )
            self.generic_visit(node)

        def visit_Compare(self, node: ast.Compare) -> None:
            if len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
                rhs = node.comparators[0]
                if isinstance(rhs, ast.Constant) and rhs.value == 0 and type(rhs.value) is int:
                    lhs_attr = (
                        node.left.attr
                        if isinstance(node.left, ast.Attribute)
                        else (node.left.id if isinstance(node.left, ast.Name) else "")
                    )
                    if lhs_attr in {"stack_bytes", "local_bytes"}:
                        line_txt = _snip(node.lineno)
                        if "isinstance" not in line_txt and "type(" not in line_txt:
                            _emit(
                                findings,
                                "SLK-PY-022",
                                spath,
                                node.lineno,
                                node.col_offset + 1,
                                self.cur_fn,
                                f"`{lhs_attr} == 0` without `not isinstance(..., bool)` guard.",
                                line_txt,
                            )
            self.generic_visit(node)

    _Visitor().visit(tree)

    # SLK-PY-018: emit persisting L2 leak warnings if no module-level reset exists
    if l2_leak_candidates and not has_l2_reset:
        for ln, col, fn_nm, msg in l2_leak_candidates:
            _emit(findings, "SLK-PY-018", spath, ln, col, fn_nm, msg, _snip(ln))

    # SLK-PY-024: capture_*graph reads *.n_splits or caches into *_graph_cache[...] without n_splits in key/dispatch_key()
    if "n_splits" in src or "_graph_cache" in src:
        _check_slk_py_024(tree, src, spath, findings, _snip)

    # SLK-PY-001: PEP 563 + @cute.jit/@cute.kernel/@kernel
    if has_cute_or_kernel and future_ann_lines:
        for ln in future_ann_lines:
            _emit(
                findings,
                "SLK-PY-001",
                spath,
                ln,
                1,
                "<module>",
                "`from __future__ import annotations` in a file containing `@cute.jit`/`@cute.kernel`/`@kernel`.",
                _snip(ln),
            )

    # SLK-PTX-003 (b): stale "pure-PTX" module docstring label with zero raw PTX
    if (
        not is_exempt_ptx_file
        and not has_raw_ptx_in_file
        and tree.body
        and isinstance(tree.body[0], ast.Expr)
        and isinstance(tree.body[0].value, ast.Constant)
        and isinstance(tree.body[0].value.value, str)
    ):
        doc_txt = tree.body[0].value.value
        for m in _PURE_PTX_LABEL_RE.finditer(doc_txt):
            ctx_start = max(0, m.start() - 32)
            ctx_slice = doc_txt[ctx_start : m.end()]
            if _PURE_PTX_NEGATED_RE.search(ctx_slice):
                continue
            _emit(
                findings,
                "SLK-PTX-003",
                spath,
                tree.body[0].lineno,
                1,
                "<module>",
                "Docstring describes this module as 'pure-PTX' but no raw PTX kernel or compile_ptx* call was found.",
                _snip(tree.body[0].lineno),
            )
            break

    # SLK-AOT-002: detect contradictory enable_pdl=True vs enable_pdl=False in same spec/launch file
    if "enable_pdl=" in src and "enable_pdl=True" in src and "enable_pdl=False" in src and is_spec_file:
        for ln, raw in enumerate(lines, 1):
            if "enable_pdl=" in raw:
                _emit(
                    findings,
                    "SLK-AOT-002",
                    spath,
                    ln,
                    1,
                    "<module>",
                    "Mixed `enable_pdl=True` and `enable_pdl=False` in spec file — verify precompile/runtime parity.",
                    raw.strip(),
                )
                break

    return findings, (in_raw_allow and has_raw_ptx_in_file)


__all__ = [
    "docstring_node_ids",
    "find_raw_ptx_hits",
    "run_python_rules",
    "source_contains_raw_ptx_entry",
]


def _const_number(node: ast.AST) -> int | float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _const_number(node.operand)
        if inner is not None:
            return inner if isinstance(node.op, ast.UAdd) else -inner
    return None


def _ast_mentions_name(node: ast.AST, target_name: str) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id == target_name:
            return True
        if isinstance(sub, ast.Attribute) and sub.attr == target_name:
            return True
    return False


def _is_capture_graph_method_name(name: str) -> bool:
    low = name.lower()
    return low.startswith("capture_") and low.endswith("graph")


def _graph_cache_target_name(expr: ast.expr) -> str:
    if isinstance(expr, ast.Attribute):
        return expr.attr
    if isinstance(expr, ast.Name):
        return expr.id
    return ""


def _check_slk_py_024(
    tree: ast.Module,
    src: str,
    spath: str,
    findings: list[dict[str, Any]],
    snip_fn: Any,
) -> None:
    """Detect ``SLK-PY-024``: mutable ``n_splits`` omitted from ``capture_*graph`` cache key."""
    module_has_n_splits = "n_splits" in src
    module_has_dispatch_key = False
    module_dispatch_key_has_n_splits = False
    class_scopes: list[tuple[dict[str, ast.FunctionDef | ast.AsyncFunctionDef], list[ast.FunctionDef | ast.AsyncFunctionDef]]] = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "dispatch_key":
            module_has_dispatch_key = True
            if _ast_mentions_name(node, "n_splits"):
                module_dispatch_key_has_n_splits = True

    top_fns: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef):
            methods: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
            cap_fns: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods[item.name] = item
                    if _is_capture_graph_method_name(item.name):
                        cap_fns.append(item)
            if cap_fns:
                class_scopes.append((methods, cap_fns))
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_capture_graph_method_name(stmt.name):
            top_fns.append(stmt)
    if top_fns:
        class_scopes.append(({}, top_fns))

    def _expr_covers_n_splits(
        expr: ast.AST,
        local_assigns: dict[str, list[ast.expr]],
        cls_methods: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        seen_vars: set[str],
        seen_methods: set[str],
    ) -> bool:
        if _ast_mentions_name(expr, "n_splits"):
            return True
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Name) and sub.id in local_assigns and sub.id not in seen_vars:
                seen_vars.add(sub.id)
                for rhs in local_assigns[sub.id]:
                    if _expr_covers_n_splits(rhs, local_assigns, cls_methods, seen_vars, seen_methods):
                        return True
            elif isinstance(sub, ast.Call):
                cname = _call_name(sub)
                if (
                    isinstance(sub.func, ast.Attribute)
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id in {"self", "cls"}
                    and cname in cls_methods
                    and cname not in seen_methods
                ):
                    seen_methods.add(cname)
                    if _expr_covers_n_splits(cls_methods[cname], {}, cls_methods, set(), seen_methods):
                        return True
                elif cname == "dispatch_key":
                    if (not module_has_dispatch_key) or module_dispatch_key_has_n_splits:
                        return True
        return False

    for cls_methods, cap_fns in class_scopes:
        for fn_node in cap_fns:
            reads_n_splits = False
            local_assigns: dict[str, list[ast.expr]] = {}
            cache_keys: list[tuple[int, int, ast.expr]] = []
            fallback_keys: list[tuple[int, int, ast.expr]] = []

            for sub in ast.walk(fn_node):
                if isinstance(sub, ast.Attribute) and sub.attr == "n_splits":
                    reads_n_splits = True
                elif isinstance(sub, ast.Assign):
                    for tgt in sub.targets:
                        if isinstance(tgt, ast.Name):
                            local_assigns.setdefault(tgt.id, []).append(sub.value)
                elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name) and sub.value is not None:
                    local_assigns.setdefault(sub.target.id, []).append(sub.value)
                elif isinstance(sub, ast.Subscript):
                    cname = _graph_cache_target_name(sub.value)
                    if cname.endswith("_graph_cache"):
                        cache_keys.append((sub.lineno, sub.col_offset + 1, sub.slice))
                    elif isinstance(sub.ctx, ast.Store) and ("cache" in cname.lower() or "graph" in cname.lower()):
                        fallback_keys.append((sub.lineno, sub.col_offset + 1, sub.slice))
                elif (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "get"
                    and sub.args
                ):
                    cname = _graph_cache_target_name(sub.func.value)
                    if cname.endswith("_graph_cache"):
                        cache_keys.append((sub.lineno, sub.col_offset + 1, sub.args[0]))

            low_name = fn_node.name.lower()
            is_prefill = "prefill" in low_name
            active_keys = cache_keys if cache_keys else (fallback_keys if reads_n_splits else [])
            if not active_keys:
                continue
            if is_prefill and not reads_n_splits:
                continue
            if not reads_n_splits and not module_has_n_splits and "decode" not in low_name:
                continue
            uncovered = [
                (ln, col)
                for ln, col, kexpr in active_keys
                if not _expr_covers_n_splits(kexpr, local_assigns, cls_methods, set(), set())
            ]
            if uncovered:
                ln, col = uncovered[0]
                _emit(
                    findings,
                    "SLK-PY-024",
                    spath,
                    ln,
                    col,
                    fn_node.name,
                    f"`{fn_node.name}` caches a CUDA graph without `n_splits` in its cache key or `dispatch_key()`.",
                    snip_fn(ln),
                )
