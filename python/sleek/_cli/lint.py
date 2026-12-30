# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CLI subcommand for ``sleek lint`` (and deprecated alias ``sleek audit``)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sleek.lint import (
    PROFILES,
    check,
    format_report,
    get_rule,
    list_rules,
)


def _split_csv(raw: str | None) -> tuple[str, ...] | None:
    if not raw:
        return None
    return tuple(tok.strip() for tok in raw.split(",") if tok.strip()) or None


def add_lint_subparser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> argparse.ArgumentParser:
    p = sub.add_parser(
        "lint",
        help="Unified static linter for Python/DSL, PTX/CUBIN, and AOT manifests",
        description=(
            "Zero-PyTorch static verification uniting sleek-ptx's 27 PTX rules with "
            "SLK-PTX-*, SLK-PY-*, SLK-AOT-*, and config-driven SLK-INT-* rules."
        ),
    )
    p.add_argument("paths", nargs="*", default=["."], help="Files or directories to scan (default: .)")
    p.add_argument("--profile", choices=PROFILES, default=None, help="Rule profile: user (default), strict, internal")
    p.add_argument("--select", default=None, metavar="ID[,ID...]", help="Only report matching rule IDs or prefixes")
    p.add_argument("--ignore", default=None, metavar="ID[,ID...]", help="Suppress matching rule IDs")
    p.add_argument("--diff", nargs="?", const="HEAD", default=None, metavar="REF", help="Scan only lines changed vs git REF (default: HEAD)")
    p.add_argument("--format", dest="fmt", choices=("text", "concise", "json", "sarif", "github"), default="text", help="Output format")
    p.add_argument("--fix", action="store_true", help="Apply safe deterministic autofixes in place")
    p.add_argument("--unsafe-fixes", action="store_true", help="Also apply fixes that may alter semantics")
    p.add_argument("--strict", action="store_true", help="Escalate advice and warnings to errors")
    p.add_argument("--max-stack", type=int, default=None, help="Max allowed local-memory stack bytes (default: 0; -1 disables)")
    p.add_argument("--target", default=None, help="Optional target arch override (e.g. sm_100f, sm_120a)")
    p.add_argument("--pdl-entry-wait", action="store_true", help="Require unpredicated griddepcontrol.wait on PTX entry")
    p.add_argument("--pdl-expected", action="store_true", help="Fail SLK-ISA-001 when griddepcontrol.wait is absent")
    p.add_argument("--anti-hack", action="store_true", help="Enable opt-in SLK-AGENT-001/002 PTX integrity checks")
    p.add_argument("--inductor-cache", action="append", default=[], metavar="DIR", help="Recursively scan .ptx/.cubin/.fatbin cache dir")
    p.add_argument("--baseline", default=None, metavar="LOCK.json", help="Verify PTX fingerprints against baseline lockfile")
    p.add_argument("--cache-dir", default=None, help="Override lint disk cache directory")
    p.add_argument("--no-cache", action="store_true", help="Bypass the lint disk cache")
    p.add_argument("--config", default=None, help="Explicit path to pyproject.toml containing [tool.sleek.lint]")
    p.add_argument("--rules", action="store_true", help="List all unified rule IDs and exit")
    p.add_argument("--explain", default=None, metavar="RULE", help="Explain a single rule ID and exit")
    return p


def cmd_lint(args: argparse.Namespace) -> int:
    if getattr(args, "explain", None):
        try:
            r = get_rule(args.explain)
        except KeyError as exc:
            print(f"sleek lint: error: {exc}", file=sys.stderr)
            return 2
        if args.fmt == "json":
            print(json.dumps(r.to_dict(), indent=2))
        else:
            print(f"[{r.rule_id}] ({r.category}) {r.title}")
            print(f"  summary:  {r.summary}")
            print(
                f"  profiles: user={r.severity_for('user') or 'off'} | "
                f"strict={r.severity_for('strict') or 'off'} | "
                f"internal={r.severity_for('internal') or 'off'}"
            )
            if r.hardware_contract:
                print(f"  contract: {r.hardware_contract}")
            print(f"  fix:      {r.fix}")
        return 0

    if getattr(args, "rules", False):
        rules = list_rules(profile=args.profile)
        if args.fmt == "json":
            print(json.dumps({"count": len(rules), "rules": [r.to_dict() for r in rules]}, indent=2))
        else:
            for r in rules:
                prof = args.profile or "user"
                sev = r.severity_for(prof) or "off"
                fix_tag = " [fix]" if r.fixable else ""
                print(f"{r.rule_id:<18s} ({sev:<7s}) [{r.category:<10s}] {r.title}{fix_tag}")
        return 0

    baseline_entries = None
    if getattr(args, "baseline", None):
        bp = Path(args.baseline)
        if not bp.is_file():
            print(f"sleek lint: error: baseline file not found: {bp}", file=sys.stderr)
            return 2
        try:
            data = json.loads(bp.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("entries"), dict):
                raise ValueError("missing 'entries' object")
            baseline_entries = data["entries"]
        except (OSError, ValueError) as exc:
            print(f"sleek lint: error: invalid baseline {bp}: {exc}", file=sys.stderr)
            return 2

    try:
        rep = check(
            args.paths,
            profile=args.profile,
            select=_split_csv(args.select),
            ignore=_split_csv(args.ignore),
            config_path=args.config,
            max_stack=args.max_stack,
            target=args.target,
            strict=bool(args.strict),
            pdl_entry_wait=bool(args.pdl_entry_wait),
            pdl_expected=bool(args.pdl_expected),
            anti_hack=bool(args.anti_hack),
            fix=bool(args.fix),
            unsafe_fixes=bool(args.unsafe_fixes),
            diff_ref=args.diff,
            inductor_caches=args.inductor_cache or (),
            baseline_entries=baseline_entries,
            baseline_name=getattr(args, "baseline", None),
            cache_dir=args.cache_dir,
            no_cache=bool(args.no_cache),
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"sleek lint: error: {exc}", file=sys.stderr)
        return 2

    print(format_report(rep, fmt=args.fmt, tool_version=rep["version"]))
    return 0 if rep["ok"] else 1


def cmd_audit_alias(args: argparse.Namespace) -> int:
    """Deprecated alias folding ``sleek audit`` into ``sleek lint`` (use ``sleek inspect`` for stats)."""
    print(
        "[deprecated] `sleek audit` now delegates to `sleek lint` "
        "(use `sleek inspect` for single-artifact REG/STACK/SASS/GLIBC stats).",
        file=sys.stderr,
    )
    target_path = getattr(args, "path", None) or "."
    p_cand = Path(target_path)
    if getattr(args, "json", False) and (
        ":" in str(target_path)
        or (p_cand.is_file() and p_cand.suffix.lower() in (".ptx", ".cubin", ".o", ".so", ".fatbin"))
    ):
        from .local import cmd_audit

        return cmd_audit(args)
    ns = argparse.Namespace(
        paths=[target_path],
        profile="user",
        select=None,
        ignore=None,
        diff=None,
        fmt=("json" if getattr(args, "json", False) else "text"),
        fix=False,
        unsafe_fixes=False,
        strict=False,
        max_stack=(-1 if getattr(args, "allow_spill", False) else 0),
        target=getattr(args, "target", None),
        pdl_entry_wait=False,
        pdl_expected=False,
        anti_hack=False,
        inductor_cache=[],
        baseline=None,
        cache_dir=None,
        no_cache=False,
        config=None,
        rules=False,
        explain=None,
    )
    return cmd_lint(ns)


__all__ = ["add_lint_subparser", "cmd_audit_alias", "cmd_lint"]
