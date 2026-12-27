# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Package-wide one-way import architecture guard across all of ``python/sleek/``.

Enforces the layered DAG documented in ``docs/ARCHITECTURE.md`` (complementing ``tests/dsl/test_layers.py``):

  Layer 0 (pure leaves):          _dtype, _skills, _cpu_budget, envlock
  Layer 1 (runtime core):         _native, _errors, _capture, _cuda_locality, _cuda_trace, cuda, memory_plan,
                                  _tensor, arena, io, numa, timing
  Layer 2 (compile/DSL/host/PTX): __init__, _aot, ptx, quant, dist, _tensor_checks, _kernel_store,
                                  _kernel_audit, _kernel_precompile, _prepared, kernels, runlog, dsl, graph,
                                  hosted, _hosted_launch, kernel_handle
  Layer 3 (feature libraries):    algorithms, fuse, paged_kv, mla, ssm, splitk, blockwise_fp8, tma_reduce
                                  (mutually acyclic; may import Layers 0..2 only)
  Layer 4 (models & tooling):     autotune, models, remote, testing (mutually acyclic; may import Layers 0..3 only)
  Layer 5 (compiled ops/models):  _compile, autograd, _attention, _attn_fp8 (may import Layers 0..5; never L6)
  Layer 6 (top-level surfaces):   torch, _cli, __main__ (top-level leaves; never imported by Layers 0..5)
"""
from __future__ import annotations

import ast
import os
import re
from pathlib import Path

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent / "python" / "sleek"

# Allowed intra-sleek top-level package dependencies per top-level module/subpackage.
# Names that are re-exported symbols from sleek/__init__.py (like CaptureError, float32, int64)
# are mapped to their defining modules (_errors / _dtype).
SYMBOL_TO_PKG = {
    "CaptureError": "_errors",
    "float32": "_dtype",
    "int64": "_dtype",
}

LAYER_OF = {
    # Layer 0: pure leaves
    "_dtype": 0,
    "_skills": 0,
    "_cpu_budget": 0,
    "envlock": 0,
    # Layer 1: runtime core
    "_native": 1,
    "_errors": 1,
    "_capture": 1,
    "_cuda_locality": 1,
    "_cuda_trace": 1,
    "cuda": 1,
    "memory_plan": 1,
    "_tensor": 1,
    "arena": 1,
    "io": 1,
    "numa": 1,
    "timing": 1,
    # Layer 2: compile / DSL / host / shared PTX runtime
    "__init__": 2,
    "_aot": 2,
    "ptx": 2,
    "quant": 2,
    "dist": 2,
    "_tensor_checks": 2,
    "_kernel_store": 2,
    "_kernel_audit": 2,
    "_kernel_precompile": 2,
    "_prepared": 2,
    "kernels": 2,
    "runlog": 2,
    "dsl": 2,
    "graph": 2,
    "hosted": 2,
    "_hosted_launch": 2,
    "kernel_handle": 2,
    # Layer 3: independent feature libraries (no cross-imports)
    "algorithms": 3,
    "blockwise_fp8": 3,
    "fuse": 3,
    "mla": 3,
    "paged_kv": 3,
    "splitk": 3,
    "ssm": 3,
    "tma_reduce": 3,
    # Layer 4: models, tooling, remote & autotune engines (no cross-imports)
    "autotune": 4,
    "models": 4,
    "remote": 4,
    "testing": 4,
    # Layer 5: compiled execution, attention & autograd
    "_compile": 5,
    "autograd": 5,
    "_attention": 5,
    "_attn_fp8": 5,
    # Layer 6: top-level user surfaces (PyTorch interop & CLI)
    "torch": 6,
    "_cli": 6,
    "__main__": 6,
}


def _iter_sleek_files():
    for d, dirs, files in os.walk(PKG_ROOT):
        dirs[:] = [x for x in sorted(dirs) if x not in ("__pycache__", "_dsl_data")]
        for fname in sorted(files):
            if fname.endswith(".py"):
                p = Path(d) / fname
                rel = p.relative_to(PKG_ROOT)
                mod = str(rel)[:-3].replace(os.sep, ".")
                if mod.endswith(".__init__"):
                    mod = mod[:-9]
                top = mod.split(".")[0] if mod else "__init__"
                yield top, str(rel), p


def _sleek_imports(path: Path, mod_name: str):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    parts = mod_name.split(".") if mod_name and mod_name != "__init__" else []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith("sleek."):
                    yield a.name.split(".")[1], node.lineno
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module and node.module.startswith("sleek."):
                    yield node.module.split(".")[1], node.lineno
            else:
                base = parts[:-node.level] if node.level <= len(parts) else []
                if not base:
                    if node.module:
                        yield node.module.split(".")[0], node.lineno
                    else:
                        for a in node.names:
                            yield SYMBOL_TO_PKG.get(a.name, a.name), node.lineno
                else:
                    yield base[0], node.lineno


def test_every_top_level_sleek_module_is_classified():
    seen = {top for top, _, _ in _iter_sleek_files()}
    unknown = seen - set(LAYER_OF)
    assert not unknown, f"Unclassified top-level sleek module(s) — add to LAYER_OF and docs/ARCHITECTURE.md: {sorted(unknown)}"


@pytest.mark.parametrize("top,rel,path", list(_iter_sleek_files()), ids=lambda x: str(x))
def test_package_imports_respect_layered_dag(top: str, rel: str, path: Path):
    mod = rel[:-3].replace(os.sep, ".")
    if mod.endswith(".__init__"):
        mod = mod[:-9]
    src_layer = LAYER_OF[top]
    for target, lineno in _sleek_imports(path, mod):
        target = SYMBOL_TO_PKG.get(target, target)
        if target == top or target not in LAYER_OF:
            continue
        dst_layer = LAYER_OF[target]
        # Layer 3 feature libraries must not cross-import each other.
        if src_layer == 3 and dst_layer == 3:
            pytest.fail(f"python/sleek/{rel}:{lineno}: Layer 3 cross-import {top!r} -> {target!r} is forbidden")
        # Layer 4 modules (autotune, models, remote, testing) must not cross-import each other.
        if src_layer == 4 and dst_layer == 4:
            pytest.fail(f"python/sleek/{rel}:{lineno}: Layer 4 cross-import {top!r} -> {target!r} is forbidden")
        # Strict one-way layering: no module may import a higher layer.
        assert dst_layer <= src_layer, (
            f"python/sleek/{rel}:{lineno}: upward import {top!r} (L{src_layer}) -> {target!r} (L{dst_layer})"
        )


def test_every_sleek_python_file_has_spdx_header():
    missing = []
    for _top, rel, path in _iter_sleek_files():
        head = path.read_text(encoding="utf-8").splitlines()[:6]
        if not any("SPDX-License-Identifier:" in line for line in head):
            missing.append(rel)
    assert not missing, f"Python files under python/sleek/ missing SPDX-License-Identifier header: {missing}"


# ---------------------------------------------------------------------------
# Permanent AST Guard: Exact 3 Hardware/Driver Raw-PTX Exceptions Only
# ---------------------------------------------------------------------------

RAW_PTX_ENTRY_ALLOWLIST: frozenset[str] = frozenset({
    "graph/_cond_ptx.py",
    "dist/_ptx.py",
    "remote/_cuda_driver.py",
})

_RAW_PTX_ENTRY_RE = re.compile(
    r"(?m)^\s*(?:(?:\.visible|_X)\s+)?\.entry\s+(?:[A-Za-z_$][\w$]*|%[sb]|%\([^)]+\)[sb]|\{[^{}]*\})\s*\("
)
_RAW_PTX_VERSION_RE = re.compile(r"(?m)^\s*\.version\s+\d+\.\d+")
_FORMAT_PLACEHOLDER_RE = re.compile(r"\{[^{}]*\}")
_PCT_PLACEHOLDER_RE = re.compile(r"%(?:\([^)]+\))?[#0\- +]?(?:\d+|\*)?(?:\.(?:\d+|\*))?[hlL]?[diouxXeEfFgGcrsaSb]")


def _docstring_node_ids(tree: ast.AST) -> set[int]:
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
    """Evaluate string/bytes literals, f-strings, `+`/`%`, `.format`/`.join`/`.strip`/`dedent`, and simple bindings."""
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
    """Yield expression/pattern nodes belonging directly to ``node``, without descending into child ``ast.stmt`` bodies."""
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


def _scan_stmt_block(
    stmts: list[ast.stmt],
    doc_ids: set[int],
    str_env: dict[str, str],
    list_env: dict[str, list[str]],
) -> bool:
    for stmt in stmts:
        for sub in _walk_exprs_no_nested_stmts(stmt):
            if _text_matches_raw_ptx(_fold_string_expr(sub, doc_ids, str_env, list_env)):
                return True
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
                    if _text_matches_raw_ptx(str_env[name]):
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

        # True Python scopes fork env so inner local assignments don't leak out,
        # while control-flow blocks (if/for/while/with/try/try*/match) mutate in place.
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
            if _scan_stmt_block(stmt.body, doc_ids, child_str, child_list):
                return True
            continue

        for child_body_attr in ("body", "orelse", "finalbody"):
            child = getattr(stmt, child_body_attr, None)
            if isinstance(child, list) and child and isinstance(child[0], ast.stmt):
                if _scan_stmt_block(child, doc_ids, str_env, list_env):
                    return True
        if isinstance(stmt, (ast.Try, ast.TryStar)):
            for h in stmt.handlers:
                if _scan_stmt_block(h.body, doc_ids, str_env, list_env):
                    return True
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases:
                if _scan_stmt_block(case.body, doc_ids, str_env, list_env):
                    return True
    return False


def _source_contains_raw_ptx_entry(source: str, filename: str = "<string>") -> bool:
    tree = ast.parse(source, filename=filename)
    doc_ids = _docstring_node_ids(tree)
    return _scan_stmt_block(tree.body, doc_ids, {}, {})


def _file_contains_raw_ptx_entry(path: Path) -> bool:
    return _source_contains_raw_ptx_entry(path.read_text(encoding="utf-8"), filename=str(path))


def test_no_raw_ptx_entries_outside_allowlist():
    """Enforce zero raw PTX `.entry`/`.version` strings under python/sleek/ outside the exact 3 allowlist files."""
    found: set[str] = set()
    for _top, rel, path in _iter_sleek_files():
        rel_posix = rel.replace(os.sep, "/")
        if _file_contains_raw_ptx_entry(path):
            found.add(rel_posix)

    unexpected = sorted(found - RAW_PTX_ENTRY_ALLOWLIST)
    missing = sorted(RAW_PTX_ENTRY_ALLOWLIST - found)
    assert not unexpected, (
        "Unexpected raw PTX `.entry`/`.version` found outside RAW_PTX_ENTRY_ALLOWLIST "
        f"(author kernels in CuTe DSL instead): {unexpected}"
    )
    assert not missing, f"Allowlisted raw-PTX files no longer detected by AST guard: {missing}"


def test_raw_ptx_ast_guard_catches_evasions():
    """Verify the hardened AST guard catches f-strings, concat, join, %, .format, dedent, control-flow, and list/+= builders."""
    must_catch = [
        'PTX = ".visible .entry foo(\\n    .param .u64 p\\n)"',
        'PTX = ".entry bar()"',
        'PTX = ".version 8.8\\n.target sm_120a"',
        'PTX = f".visible .entry {kname}("',
        'PTX = ".visible .entry " + name + "("',
        'PTX = "\\n".join([".version 9.5", ".target sm_100a"])',
        'PTX = "".join([".visible ", ".entry ", kname, "("])',
        'PTX = b".visible .entry raw_bytes_k("',
        'PTX = b"\\n".join([b".version 8.8", b".entry k("])',
        'PTX = ".visible .entry %s(\\n .param .u64 p\\n) { ret; }" % kname',
        'PTX = ".visible .entry %(k)s(\\n .param .u64 p\\n) { ret; }" % {"k": kname}',
        'PTX = b".visible .entry %b() { ret; }" % kname',
        'PTX = ".visible .entry {}(\\n .param .u64 p\\n) {{ ret; }}".format(kname)',
        'PTX = ".visible .entry {k}(\\n .param .u64 p\\n) {{ ret; }}".format(k=kname)',
        'PTX = ".visible .entry {k}(\\n .param .u64 p\\n) {{ ret; }}".format_map({"k": kname})',
        'PTX = textwrap.dedent("\\n    .visible .entry {k}(\\n        .param .u64 p\\n    ) {{ ret; }}\\n").format(k=kname)',
        'lines = [f".visible .entry {kname}", "(", "    .param .u64 p", ") { ret; }"]\nPTX = "\\n".join(lines)',
        'lines = []\nlines.append(f".visible .entry {kname}")\nlines.append("(")\nPTX = "\\n".join(lines)',
        'parts = [".visible ", ".entry ", kname, "("]\nPTX = "".join(parts)',
        'PTX = "".join(x for x in [".visible ", ".entry ", kname, "("])',
        'ptx = ".visible "\nptx += ".entry "\nptx += kname + "("',
        'hdr = ".visible .entry "\nptx = hdr + kname + "("',
        'vis = ".visible"\nPTX = f"{vis} .entry {kname}("',
        'lines = []\nif flag:\n    lines.append(f".visible .entry {kname}")\nlines.append("(")\nPTX = "\\n".join(lines)',
        'ptx = ".visible "\nif flag:\n    ptx += ".entry "\nptx += kname + "("',
        'a = [".visible ", ".entry "]\nb = [kname, "("]\na.extend(b)\nPTX = "".join(a)',
        'try:\n    pass\nexcept* ValueError:\n    lines = []\n    lines.append(f".visible .entry {kname}")\n    lines.append("(")\n    PTX = "\\n".join(lines)',
        'match x:\n    case 1:\n        lines = [f".visible .entry {kname}", "("]\n        PTX = "\\n".join(lines)',
    ]
    for src in must_catch:
        assert _source_contains_raw_ptx_entry(src), f"AST guard missed raw PTX evasion: {src!r}"

    must_allow = [
        '"""Docstring mentioning .visible .entry foo( and .version 8.8."""\nx = 1',
        'MSG = "inspect the .entry symbol( line in compiled output"',
        'MSG = "supported PTX target .version 8.8+ notes"',
        'HDR = f".version {ver}"',
        'hdr = ".visible .entry "\ndef g():\n    hdr = "harmless "\n    return hdr + "foo("',
    ]
    for src in must_allow:
        assert not _source_contains_raw_ptx_entry(src), f"AST guard false positive on benign source: {src!r}"
