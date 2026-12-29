# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Guard core ``python/sleek/`` filenames and module names against project/paper/product names.

Core Sleek ships generic, domain-agnostic Blackwell primitives. Established algorithm-family
names (e.g. ``mamba2``, ``gated_deltanet``, ``mla``, ``paged_kv``) are explicitly permitted.
Excluded dev-only harnesses under ``python/sleek/remote/_dev/`` are stripped from wheels via
``[tool.maturin] exclude`` and are not scanned here.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "python" / "sleek"

# Forbidden tokens matched against underscore-/hyphen-/dot-separated path and module segments
# (leading underscores ignored; trailing digits allowed on model-family/version tokens such as hf2026).
FORBIDDEN_MODULE_TOKENS: frozenset[str] = frozenset({
    "dion",
    "muon",
    "anvil",
    "hf2026",
    "coda",
    "warpspeed",
    "zipsr",
    "deepseek",
    "qwen",
    "gemma",
    "smollm",
    "dory",
    "hnet",
    "huginn",
    "ouro",
    "llama",
    "cartesia",
    "fa4",
})

# Explicitly allowed established algorithm-family names (self-tested below).
ALLOWED_ALGORITHM_NAMES: tuple[str, ...] = (
    "mamba2",
    "mamba2_ssd",
    "gated_deltanet",
    "gated_deltaproduct",
    "mla",
    "paged_kv",
    "ssd",
    "gdn",
    "gdp",
    "select_bank",
    "rail_bank",
    "norm_arena",
    "tma_bulk_scan",
    "rmsnorm_reparam",
    "_gated_ops",
)

_SPLIT_RE = re.compile(r"[_.\-/]+")


def _find_forbidden_tokens(rel_path: str) -> list[str]:
    """Return forbidden tokens present in any directory or module-stem segment of ``rel_path``."""
    p = Path(rel_path)
    parts = list(p.parts[:-1])
    stem = p.stem
    if stem != "__init__":
        parts.append(stem)
    hits: list[str] = []
    for part in parts:
        for seg in _SPLIT_RE.split(part.lower()):
            if not seg:
                continue
            if seg in FORBIDDEN_MODULE_TOKENS:
                hits.append(seg)
    return hits


def _iter_shipped_py_relpaths(root: Path = PKG_ROOT) -> list[str]:
    out: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root)
        # Skip bytecode caches, staged DSL data, and wheel-excluded remote/_dev harnesses.
        dirnames[:] = [
            d for d in sorted(dirnames)
            if d not in ("__pycache__", "_dsl_data")
            and not (rel_dir.parts == ("remote",) and d == "_dev")
        ]
        for fname in sorted(filenames):
            if fname.endswith(".py"):
                rel = (rel_dir / fname).as_posix()
                out.append(rel)
    return out


def test_shipped_module_names_are_domain_agnostic() -> None:
    violations: list[str] = []
    for rel in _iter_shipped_py_relpaths():
        bad = _find_forbidden_tokens(rel)
        if bad:
            violations.append(f"python/sleek/{rel}: forbidden module token(s) {sorted(set(bad))}")
    assert not violations, (
        "Project/paper/product-specific module names found in core python/sleek/ "
        "(rename to descriptive domain-agnostic names):\n" + "\n".join(violations)
    )


def test_domain_agnostic_guard_catches_forbidden_and_permits_algorithms() -> None:
    # Former offending names must all be caught.
    for sample in (
        "dsl/_core/lfam/dion_bank.py",
        "dsl/_core/lfam/muon_arena.py",
        "dsl/_core/lfam/anvil_bank.py",
        "dsl/_core/emit/families/dion_bank.py",
        "dsl/_core/emit/families/muon_arena.py",
        "dsl/_core/emit/families/anvil_bank.py",
        "dsl/_core/emit/families/warpspeed.py",
        "dsl/_core/coda_reparam.py",
        "autograd/_hf2026_ops.py",
        "models/deepseek_block.py",
        "autograd/_zipsr_optim.py",
    ):
        assert _find_forbidden_tokens(sample), f"expected {sample!r} to be flagged"

    # Established algorithm-family names and renamed modules must pass cleanly.
    for allowed in ALLOWED_ALGORITHM_NAMES:
        sample = f"ops/{allowed}.py"
        assert not _find_forbidden_tokens(sample), f"expected algorithm name {sample!r} to be permitted"
