# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Package-wide one-way import architecture guard across all of ``python/sleek/``.

Enforces the layered DAG documented in ``docs/ARCHITECTURE.md`` (complementing ``tests/dsl/test_layers.py``):

  Layer 0 (pure leaves):          _dtype, _skills, envlock
  Layer 1 (runtime core):         _native, _errors, _capture, _cuda_locality, _cuda_trace, cuda, memory_plan,
                                  _tensor, arena, io, timing
  Layer 2 (compile/DSL/host/PTX): __init__, _ptx_runtime, quant, _kernel_store, _kernel_audit, _kernel_precompile,
                                  _prepared, kernels, runlog, dsl, graph, hosted, _hosted_launch, kernel_handle
  Layer 3 (feature libraries):    algorithms, models, fuse, paged_kv (mutually acyclic; may import Layers 0..2 only)
  Layer 4 (tooling/engines):      autotune, remote, testing (mutually acyclic; may import Layers 0..2 only)
  Layer 5 (compiled ops/models):  _compile, autograd, _attention, equivariance (may import Layers 0..5; never L6)
  Layer 6 (top-level surfaces):   torch, _cli, __main__ (top-level leaves; never imported by Layers 0..5)
"""
from __future__ import annotations

import ast
import os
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
    "timing": 1,
    # Layer 2: compile / DSL / host / shared PTX runtime
    "__init__": 2,
    "_ptx_runtime": 2,
    "quant": 2,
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
    "models": 3,
    "fuse": 3,
    "paged_kv": 3,
    # Layer 4: tooling / remote / autotune engines (no cross-imports)
    "autotune": 4,
    "remote": 4,
    "testing": 4,
    # Layer 5: compiled execution, attention, autograd & equivariance
    "_compile": 5,
    "autograd": 5,
    "_attention": 5,
    "equivariance": 5,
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
        # Layer 3 feature libraries (algorithms, models, fuse, paged_kv) must not cross-import each other.
        if src_layer == 3 and dst_layer == 3:
            pytest.fail(f"python/sleek/{rel}:{lineno}: Layer 3 cross-import {top!r} -> {target!r} is forbidden")
        # Layer 4 tooling leaves (autotune, remote, testing) must not cross-import each other.
        if src_layer == 4 and dst_layer == 4:
            pytest.fail(f"python/sleek/{rel}:{lineno}: Layer 4 cross-import {top!r} -> {target!r} is forbidden")
        # equivariance stays decoupled from autograd internals.
        if top == "equivariance" and target == "autograd":
            pytest.fail(f"python/sleek/{rel}:{lineno}: equivariance must not import autograd")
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
