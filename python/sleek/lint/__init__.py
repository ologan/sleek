# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified zero-PyTorch static linter for Sleek kernels, Python/DSL code, PTX/CUBIN, and AOT manifests.

Public API:
    check(paths, ...)         -- scan files/dirs (with config discovery, caching, optional --fix)
    check_source(code, ...)   -- lint an in-memory Python source string
    list_rules(...)           -- list all unified SLK-* rule definitions
    get_rule(rule_id)         -- look up one rule by stable ID
    format_report(report)     -- render text, concise, json, sarif, or github annotations
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ._config import LintConfig, default_cache_dir, discover_pyproject, load_config
from ._py_engine import collect_paths, git_diff_changed_lines, lint_source_text, run_lint
from ._py_rules import docstring_node_ids, find_raw_ptx_hits, source_contains_raw_ptx_entry
from ._reporters import format_github, format_json, format_report, format_sarif, format_text
from ._rules import ALL_RULES, LINT_RULES, PROFILES, LintRule, get_rule, list_rules


def _sleek_version() -> str:
    try:
        import importlib.metadata

        return importlib.metadata.version("ologan-sleek")
    except Exception:
        return "0.3.0"


def check(
    paths: Iterable[str | Path] = (".",),
    *,
    profile: str | None = None,
    select: tuple[str, ...] | list[str] | None = None,
    ignore: tuple[str, ...] | list[str] | None = None,
    config_path: str | Path | None = None,
    max_stack: int | None = None,
    target: str | None = None,
    strict: bool = False,
    pdl_entry_wait: bool = False,
    pdl_expected: bool = False,
    anti_hack: bool = False,
    fix: bool = False,
    unsafe_fixes: bool = False,
    diff_ref: str | None = None,
    inductor_caches: Iterable[str] = (),
    baseline_entries: dict[str, Any] | None = None,
    baseline_name: str | None = None,
    cache_dir: str | None = None,
    no_cache: bool = False,
) -> dict[str, Any]:
    """Run unified ``sleek lint`` across ``paths`` and return a structured report dictionary."""
    path_list = list(paths)
    start = path_list[0] if path_list else Path.cwd()
    cfg = load_config(
        config_path=config_path,
        start_path=start,
        profile=profile,
        select=select,
        ignore=ignore,
        max_stack=max_stack,
        target=target,
        strict=strict,
        pdl_entry_wait=pdl_entry_wait,
        pdl_expected=pdl_expected,
        anti_hack=anti_hack,
        cache_dir=cache_dir,
        no_cache=no_cache,
    )
    return run_lint(
        path_list,
        cfg,
        tool_version=_sleek_version(),
        fix=fix,
        unsafe_fixes=unsafe_fixes,
        diff_ref=diff_ref,
        inductor_caches=inductor_caches,
        baseline_entries=baseline_entries,
        baseline_name=baseline_name,
    )


def check_source(
    source: str,
    *,
    filename: str = "<string>",
    profile: str = "user",
    strict: bool = False,
    select: tuple[str, ...] | list[str] | None = None,
    ignore: tuple[str, ...] | list[str] | None = None,
    config: LintConfig | None = None,
) -> list[dict[str, Any]]:
    """Run Python/DSL/PTX-usage rules on an in-memory Python source string."""
    cfg = config or LintConfig(
        profile=profile,
        strict=strict,
        select=tuple(s.upper() for s in (select or ())),
        ignore=tuple(s.upper() for s in (ignore or ())),
    )
    return lint_source_text(source, filename=filename, cfg=cfg)


__all__ = [
    "ALL_RULES",
    "LINT_RULES",
    "PROFILES",
    "LintConfig",
    "LintRule",
    "check",
    "check_source",
    "collect_paths",
    "default_cache_dir",
    "discover_pyproject",
    "docstring_node_ids",
    "find_raw_ptx_hits",
    "format_github",
    "format_json",
    "format_report",
    "format_sarif",
    "format_text",
    "get_rule",
    "git_diff_changed_lines",
    "load_config",
    "list_rules",
    "source_contains_raw_ptx_entry",
]
