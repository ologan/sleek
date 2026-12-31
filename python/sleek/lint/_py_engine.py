# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Orchestrator engine for ``sleek lint``: file discovery, pre-filtering, caching, ignores, and git diff."""
from __future__ import annotations

import ast
import fnmatch
import os
import re
import subprocess
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ._aot_rules import check_aot_meta
from ._cache import LintCache
from ._config import LintConfig
from ._fix import apply_fixes
from ._ignore import parse_ignores
from ._internal import _compile_word_list, check_internal_python, check_internal_shell
from ._ptx_bridge import PTX_ARTIFACT_SUFFIXES, check_ptx_path, is_ptx_artifact
from ._py_rules import run_python_rules
from ._reporters import _default_tool_version
from ._rules import ALL_RULES, get_rule

_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")

_SCANNABLE_SUFFIXES = frozenset({".py", ".sh", ".bash", *PTX_ARTIFACT_SUFFIXES})

_USER_PY_TRIGGERS = (
    ".entry", ".version", "compile_ptx", "CompilePtxSpec", "from_ptx", "typed_ptx", "NativeKernel",
    "get_native_kernel", "ptx_header_lines", "inline_ptx", "inline_asm", "llvm_inline_asm",
    "pure-PTX", "pure PTX", "annotations", ".dtype.name", "stream", "copy_", "zero_",
    "fill_", "contiguous", "keep_tensors", "CuteAotLauncher", "ScalarAotLauncher",
    "QuantAotLauncher", "get_cached_aot_launcher", "compile_program_aot",
    "compile_cute_factory_aot", "upgrade_pdl_edges", "active_device_arch",
    "device_attribute", "ParameterizedGraph", "stack_bytes", "local_bytes", "sm10_family",
    "Trainer", "cross_entropy", "view(", "custom_vjp", "value_and_grad", ".L2::256B",
    "sleek", "sleek_ptx", "<<", ">>", "item(", "cpu(", "tolist(", "numpy(", "bool(",
    "compile(", "%r", "%rd", "%f", "%p", "%q", "%h", "%b", "%u", ".reg", "enable_pdl=",
    "set_persisting_l2_cache_size", "l2_persist_window", "offload_blocks", "n_splits", "_graph_cache",
)


def _should_skip_dir(name: str, excludes: tuple[str, ...]) -> bool:
    return name in excludes or any(fnmatch.fnmatch(name, pat) for pat in excludes)


def _is_excluded(path: Path, cfg: LintConfig) -> bool:
    try:
        rel = path.resolve().relative_to(cfg.root_dir.resolve()).as_posix()
    except ValueError:
        rel = path.as_posix()
    for part in path.parts:
        if _should_skip_dir(part, cfg.exclude):
            return True
    for pat in cfg.exclude:
        if "/" in pat or "*" in pat:
            if fnmatch.fnmatch(rel, pat) or rel.startswith(pat.rstrip("/") + "/"):
                return True
    return False


def _should_skip_file(name: str) -> bool:
    return name.endswith(".abi3.so") or ".cpython-" in name and name.endswith(".so")


def _is_scannable_file(path: Path) -> bool:
    """Return True when ``path`` has a supported ``sleek lint`` file extension or manifest name."""
    if _should_skip_file(path.name):
        return False
    return path.suffix.lower() in _SCANNABLE_SUFFIXES or path.name == "aot_meta.json"


def collect_paths(paths: Iterable[str | Path], cfg: LintConfig, *, inductor_caches: Iterable[str] = ()) -> list[Path]:
    """Expand files/directories (plus ``--inductor-cache`` dirs) in deterministic sorted order."""
    out: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        if _should_skip_file(p.name):
            return
        rp = p.resolve()
        if rp in seen:
            return
        if _is_excluded(rp, cfg):
            return
        seen.add(rp)
        out.append(rp)

    for raw in paths:
        p = Path(raw)
        if not p.exists():
            continue
        if p.is_file():
            if _is_scannable_file(p):
                _add(p)
        elif p.is_dir():
            for d, dirs, files in os.walk(p):
                dirs[:] = sorted(x for x in dirs if not _should_skip_dir(x, cfg.exclude))
                dp = Path(d)
                for fn in sorted(files):
                    fp = dp / fn
                    if _is_scannable_file(fp):
                        _add(fp)

    for cdir in inductor_caches:
        root = Path(cdir)
        if not root.is_dir():
            continue
        for fp in sorted(root.rglob("*")):
            if fp.is_file() and fp.suffix.lower() in {".ptx", ".cubin", ".fatbin"}:
                _add(fp)
    return out


def git_diff_changed_lines(repo: Path, base: str) -> dict[Path, set[int]]:
    """Return ``{abs_path: set_of_added_or_modified_lines}`` for scannable tracked + untracked files."""
    result: dict[Path, set[int]] = {}
    diff = subprocess.run(
        ["git", "-C", str(repo), "-c", "core.quotepath=false", "diff", "--unified=0", base],
        capture_output=True,
        text=True,
        check=False,
    )
    cur_file: Path | None = None
    for line in diff.stdout.splitlines():
        if line.startswith("+++ b/"):
            cand = (repo / line[6:]).resolve()
            if _is_scannable_file(cand):
                cur_file = cand
                result.setdefault(cur_file, set())
            else:
                cur_file = None
        elif line.startswith("+++ "):
            cur_file = None
        elif cur_file is not None and line.startswith("@@ "):
            m = _HUNK_RE.match(line)
            if m:
                start = int(m.group(1))
                count = int(m.group(2)) if m.group(2) is not None else 1
                if count > 0:
                    result[cur_file].update(range(start, start + count))

    untracked = subprocess.run(
        ["git", "-C", str(repo), "-c", "core.quotepath=false", "ls-files", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        check=False,
    )
    for rel in untracked.stdout.splitlines():
        rel_s = rel.strip()
        if not rel_s:
            continue
        p = (repo / rel_s).resolve()
        if p.is_file() and _is_scannable_file(p):
            try:
                n_lines = len(p.read_text(encoding="utf-8", errors="ignore").splitlines())
            except OSError:
                continue
            result[p] = set(range(1, max(n_lines, 1) + 1))
    return result


def _per_file_ignored(rule_id: str, path: Path, cfg: LintConfig) -> bool:
    if not cfg.per_file_ignores:
        return False
    try:
        rel = path.resolve().relative_to(cfg.root_dir.resolve()).as_posix()
    except ValueError:
        rel = path.as_posix()
    rid = rule_id.upper()
    for pat, rules in cfg.per_file_ignores:
        if fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(path.name, pat):
            if rid in rules or "*" in rules:
                return True
    return False


def _rule_enabled_severity(rule_id: str, cfg: LintConfig) -> str | None:
    rid = rule_id.upper()
    if rid in cfg.ignore:
        return None
    if cfg.select and rid not in cfg.select and not any(rid.startswith(sel.rstrip("*")) for sel in cfg.select):
        return None
    rule = ALL_RULES.get(rid)
    if rule is None:
        return None
    if rid in {"SLK-AGENT-001", "SLK-AGENT-002"} and cfg.anti_hack:
        return "error"
    sev = rule.severity_for(cfg.profile)
    if sev is None:
        if cfg.select and any(rid == sel or rid.startswith(sel.rstrip("*")) for sel in cfg.select):
            sev = rule.default_severity
        else:
            return None
    if cfg.strict and sev in {"advice", "warning"}:
        return "error"
    return sev


def _filter_and_score(
    raw_findings: list[dict[str, Any]],
    path: Path,
    cfg: LintConfig,
    ignores: Any,
    *,
    changed_lines: set[int] | None = None,
) -> list[dict[str, Any]]:
    final: list[dict[str, Any]] = []
    # Check unknown rule IDs in inline directives (SLK-LINT-002)
    meta_unknown_sev = _rule_enabled_severity("SLK-LINT-002", cfg)
    if ignores is not None and meta_unknown_sev is not None:
        r2 = get_rule("SLK-LINT-002")
        for d in ignores.all_directives():
            if changed_lines is not None and d.line not in changed_lines:
                continue
            for rid in d.rules:
                if rid != "*" and rid not in ALL_RULES:
                    final.append({
                        "rule_id": r2.rule_id,
                        "severity": meta_unknown_sev,
                        "function": "<module>",
                        "line": None,
                        "line_number": d.line,
                        "column": 1,
                        "message": f"Unknown rule ID {rid!r} in inline ignore directive.",
                        "fix": r2.fix,
                        "source_file": str(path),
                    })

    for f in raw_findings:
        rid = str(f.get("rule_id", "")).upper()
        ln = f.get("line_number")
        if changed_lines is not None and isinstance(ln, int) and ln not in changed_lines:
            continue
        if _per_file_ignored(rid, path, cfg):
            continue
        eff_sev = _rule_enabled_severity(rid, cfg)
        if eff_sev is None:
            continue
        if ignores is not None and isinstance(ln, int) and ignores.is_ignored(rid, ln):
            continue
        if ignores is not None and ln is None and ignores.is_ignored(rid, 0):
            continue
        item = dict(f)
        item["rule_id"] = rid
        item["severity"] = eff_sev
        final.append(item)

    # Emit SLK-LINT-001 for unused inline ignores (skip when diff-filtering partial lines)
    meta_unused_sev = _rule_enabled_severity("SLK-LINT-001", cfg)
    if ignores is not None and changed_lines is None and meta_unused_sev is not None:
        r1 = get_rule("SLK-LINT-001")
        for ln, rid in ignores.unused():
            if rid in ALL_RULES:
                final.append({
                    "rule_id": r1.rule_id,
                    "severity": meta_unused_sev,
                    "function": "<module>",
                    "line": None,
                    "line_number": ln,
                    "column": 1,
                    "message": f"Unused `# sleek: ignore[{rid}]` directive.",
                    "fix": r1.fix,
                    "source_file": str(path),
                })
    return final


def lint_source_text(
    src: str,
    *,
    filename: str = "<string>",
    cfg: LintConfig | None = None,
) -> list[dict[str, Any]]:
    """Run Python/DSL/PTX-usage/internal rules on an in-memory Python source string."""
    eff_cfg = cfg or LintConfig()
    path = Path(filename)
    try:
        tree = ast.parse(src, filename=filename)
    except SyntaxError as exc:
        return [{
            "rule_id": "SLK-LINT-002",
            "severity": "error",
            "function": "<module>",
            "line": (exc.text or "").strip() or None,
            "line_number": exc.lineno or 1,
            "column": exc.offset or 1,
            "message": f"Python SyntaxError: {exc.msg}",
            "fix": "Fix the syntax error before running sleek lint.",
            "source_file": filename,
        }]
    ignores = parse_ignores(src, comment_style="py")
    raw, _ = run_python_rules(path, src, tree, eff_cfg, ignores)
    if eff_cfg.profile == "internal":
        raw.extend(check_internal_python(path, src, tree, eff_cfg))
    return _filter_and_score(raw, path, eff_cfg, ignores)


def _needs_python_parse(src: str, cfg: LintConfig) -> bool:
    if cfg.profile == "internal":
        return True
    if "# sleek:" in src:
        return True
    if cfg.aot_export_prefixes and any(pref in src for pref in cfg.aot_export_prefixes):
        return True
    return any(tok in src for tok in _USER_PY_TRIGGERS)


def run_lint(
    paths: Iterable[str | Path],
    cfg: LintConfig,
    *,
    tool_version: str | None = None,
    fix: bool = False,
    unsafe_fixes: bool = False,
    diff_ref: str | None = None,
    inductor_caches: Iterable[str] = (),
    baseline_entries: dict[str, Any] | None = None,
    baseline_name: str | None = None,
) -> dict[str, Any]:
    """Run unified ``sleek lint`` across ``paths`` and return a structured report dict."""
    t0 = time.perf_counter()
    resolved_version = _default_tool_version() if tool_version is None else tool_version
    cache = LintCache(cfg, tool_version=resolved_version)
    word_patterns = _compile_word_list(cfg) if cfg.profile == "internal" else []

    changed_map: dict[Path, set[int]] | None = None
    if diff_ref is not None:
        changed_map = git_diff_changed_lines(cfg.root_dir, diff_ref)
        scope_roots = [Path(raw).resolve() for raw in paths if Path(raw).exists()]
        target_files = sorted(
            p
            for p, lns in changed_map.items()
            if p.is_file()
            and lns
            and _is_scannable_file(p)
            and not _is_excluded(p, cfg)
            and (
                not scope_roots
                or any(p == r or (r.is_dir() and p.is_relative_to(r)) for r in scope_roots)
            )
        )
    else:
        target_files = collect_paths(paths, cfg, inductor_caches=inductor_caches)

    all_findings: list[dict[str, Any]] = []
    cache_hits = 0
    fixes_applied = 0
    used_raw_allowlist: set[str] = set()

    # Check unknown rule IDs in config (SLK-LINT-002)
    for rid in (*cfg.select, *cfg.ignore):
        base_rid = rid.rstrip("*")
        if rid not in ALL_RULES and not any(k.startswith(base_rid) for k in ALL_RULES):
            r2 = get_rule("SLK-LINT-002")
            all_findings.append({
                "rule_id": r2.rule_id,
                "severity": "error",
                "function": "<config>",
                "line": None,
                "line_number": 1,
                "column": 1,
                "message": f"Unknown rule ID {rid!r} in lint config.",
                "fix": r2.fix,
                "source_file": str(cfg.config_path or "pyproject.toml"),
            })

    use_cache = cache.enabled and not fix and not unsafe_fixes and changed_map is None and baseline_entries is None

    for path in target_files:
        changed_lines = changed_map.get(path) if changed_map is not None else None
        if use_cache:
            cached = cache.lookup(path)
            if cached is not None:
                cache_hits += 1
                all_findings.extend(cached)
                continue

        if path.name == "aot_meta.json":
            raw = check_aot_meta(path)
            file_findings = _filter_and_score(raw, path, cfg, None, changed_lines=changed_lines)
            if use_cache:
                try:
                    cache.store(path, path.read_bytes(), file_findings)
                except OSError:
                    pass
            all_findings.extend(file_findings)
            continue

        if is_ptx_artifact(path):
            raw_ptx = check_ptx_path(
                path,
                strict=cfg.strict,
                max_stack=cfg.max_stack,
                pdl_entry_wait=cfg.pdl_entry_wait,
                pdl_expected=cfg.pdl_expected,
                anti_hack=cfg.anti_hack,
                baseline_entries=baseline_entries,
                baseline_name=baseline_name,
            )
            ignores = None
            raw_bytes = b""
            if path.suffix.lower() == ".ptx":
                try:
                    raw_bytes = path.read_bytes()
                    ignores = parse_ignores(raw_bytes.decode("utf-8", errors="replace"), comment_style="ptx")
                except OSError:
                    pass
            file_findings = _filter_and_score(raw_ptx, path, cfg, ignores, changed_lines=changed_lines)
            if use_cache and raw_bytes:
                cache.store(path, raw_bytes, file_findings)
            all_findings.extend(file_findings)
            continue

        if path.suffix.lower() in {".sh", ".bash"}:
            try:
                raw_bytes = path.read_bytes()
                src = raw_bytes.decode("utf-8", errors="replace")
            except OSError:
                continue
            ignores = parse_ignores(src, comment_style="py")
            raw = check_internal_shell(path, src) if cfg.profile == "internal" else []
            file_findings = _filter_and_score(raw, path, cfg, ignores, changed_lines=changed_lines)
            if fix or unsafe_fixes:
                new_src, n_fix = apply_fixes(path, src, file_findings, cfg, unsafe=unsafe_fixes)
                if n_fix and new_src != src:
                    path.write_text(new_src, encoding="utf-8")
                    fixes_applied += n_fix
                    file_findings = _filter_and_score(
                        check_internal_shell(path, new_src) if cfg.profile == "internal" else [],
                        path,
                        cfg,
                        parse_ignores(new_src, comment_style="py"),
                        changed_lines=changed_lines,
                    )
            if use_cache:
                cache.store(path, raw_bytes, file_findings)
            all_findings.extend(file_findings)
            continue

        # Python file
        try:
            raw_bytes = path.read_bytes()
            src = raw_bytes.decode("utf-8", errors="replace")
        except OSError:
            continue

        if not _needs_python_parse(src, cfg):
            try:
                compile(src, str(path), "exec")
            except SyntaxError as exc:
                syn_findings = _filter_and_score(
                    [{
                        "rule_id": "SLK-LINT-002",
                        "severity": "error",
                        "function": "<module>",
                        "line": (exc.text or "").strip() or None,
                        "line_number": exc.lineno or 1,
                        "column": exc.offset or 1,
                        "message": f"Python SyntaxError: {exc.msg}",
                        "fix": "Fix the syntax error before running sleek lint.",
                        "source_file": str(path),
                    }],
                    path,
                    cfg,
                    None,
                    changed_lines=changed_lines,
                )
                if use_cache:
                    cache.store(path, raw_bytes, syn_findings)
                all_findings.extend(syn_findings)
                continue
            if use_cache:
                cache.store(path, raw_bytes, [])
            continue

        try:
            tree = ast.parse(src, filename=str(path))
        except SyntaxError as exc:
            syn_findings = _filter_and_score(
                [{
                    "rule_id": "SLK-LINT-002",
                    "severity": "error",
                    "function": "<module>",
                    "line": (exc.text or "").strip() or None,
                    "line_number": exc.lineno or 1,
                    "column": exc.offset or 1,
                    "message": f"Python SyntaxError: {exc.msg}",
                    "fix": "Fix the syntax error before running sleek lint.",
                    "source_file": str(path),
                }],
                path,
                cfg,
                None,
                changed_lines=changed_lines,
            )
            if use_cache:
                cache.store(path, raw_bytes, syn_findings)
            all_findings.extend(syn_findings)
            continue

        ignores = parse_ignores(src, comment_style="py")
        raw, matched_allow = run_python_rules(path, src, tree, cfg, ignores)
        if matched_allow:
            try:
                repo_rel = path.resolve().relative_to(cfg.root_dir.resolve()).as_posix()
            except ValueError:
                repo_rel = path.as_posix()
            used_raw_allowlist.add(repo_rel)
            if cfg.core_root and repo_rel.startswith(cfg.core_root.rstrip("/") + "/"):
                used_raw_allowlist.add(repo_rel[len(cfg.core_root.rstrip("/")) + 1 :])

        if cfg.profile == "internal":
            raw.extend(check_internal_python(path, src, tree, cfg, word_patterns=word_patterns))

        file_findings = _filter_and_score(raw, path, cfg, ignores, changed_lines=changed_lines)

        if fix or unsafe_fixes:
            new_src, n_fix = apply_fixes(path, src, file_findings, cfg, unsafe=unsafe_fixes)
            if n_fix and new_src != src:
                path.write_text(new_src, encoding="utf-8")
                fixes_applied += n_fix
                try:
                    new_tree = ast.parse(new_src, filename=str(path))
                    new_ignores = parse_ignores(new_src, comment_style="py")
                    new_raw, _ = run_python_rules(path, new_src, new_tree, cfg, new_ignores)
                    if cfg.profile == "internal":
                        new_raw.extend(check_internal_python(path, new_src, new_tree, cfg, word_patterns=word_patterns))
                    file_findings = _filter_and_score(new_raw, path, cfg, new_ignores, changed_lines=changed_lines)
                except SyntaxError:
                    pass

        if use_cache:
            cache.store(path, raw_bytes, file_findings)
        all_findings.extend(file_findings)

    # Unused raw-ptx-allowlist entries when scanning the full configured core root in internal mode
    if (
        cfg.profile == "internal"
        and cfg.raw_ptx_allowlist
        and changed_map is None
        and not fix
        and cache_hits == 0
        and any(Path(p).resolve() == (cfg.root_dir / cfg.core_root).resolve() for p in paths if cfg.core_root)
    ):
        r1 = get_rule("SLK-LINT-001")
        sev1 = _rule_enabled_severity("SLK-LINT-001", cfg)
        if sev1 is not None:
            for entry in cfg.raw_ptx_allowlist:
                if entry not in used_raw_allowlist:
                    all_findings.append({
                        "rule_id": r1.rule_id,
                        "severity": sev1,
                        "function": "<config>",
                        "line": None,
                        "line_number": 1,
                        "column": 1,
                        "message": f"Allowlisted raw-PTX entry {entry!r} no longer contains raw PTX.",
                        "fix": r1.fix,
                        "source_file": str(cfg.config_path or "pyproject.toml"),
                    })

    # Persist content-verified disk cache index (mtime_ns, size, sha16).
    if use_cache:
        cache.save()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    errors = sum(1 for f in all_findings if f["severity"] == "error")
    warnings = sum(1 for f in all_findings if f["severity"] == "warning")
    advice = sum(1 for f in all_findings if f["severity"] not in {"error", "warning"})
    return {
        "ok": errors == 0,
        "profile": cfg.profile,
        "strict": cfg.strict,
        "version": resolved_version,
        "summary": {
            "files_scanned": len(target_files),
            "cache_hits": cache_hits,
            "fixes_applied": fixes_applied,
            "errors": errors,
            "warnings": warnings,
            "advice": advice,
            "elapsed_ms": round(elapsed_ms, 2),
        },
        "findings": all_findings,
    }


__all__ = [
    "collect_paths",
    "git_diff_changed_lines",
    "lint_source_text",
    "run_lint",
]
