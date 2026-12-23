# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The ``sleek-ptx`` command: lint, check, rules, fingerprint, diff, sass, and symbols.

Exit status: 0 when every file passed; 1 when ``lint`` or ``check`` failed a file;
2 for a usage error, a file that cannot be read, or a missing CUDA tool.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Any

from . import __version__
from ._rules import RULES, get_rule, list_rules
from ._sarif import to_sarif
from .fence_lint import diagnostics, lint_text, pdl_lint_text, verdict
from .ptx_fingerprint import bag_diff, fingerprint
from .sass_stats import inspect_object, inspect_symbols

_BINARY_SUFFIXES = frozenset({".cubin", ".o", ".so", ".fatbin", ".a"})
_FATBIN_HEADER_RE = re.compile(r"^Fatbin\s+(?:elf|ptx)\s+code:\s*$")


def _parse_rule_filter(raw: str | None) -> set[str] | None:
    if not raw:
        return None
    wanted: set[str] = set()
    for part in raw.split(","):
        tok = part.strip().upper()
        if not tok:
            continue
        if tok not in RULES:
            raise ValueError(f"unknown rule ID {tok!r} (run `sleek-ptx rules` to list valid rule IDs)")
        wanted.add(tok)
    return wanted or None


def _filter_diagnostics(diags: list[dict[str, Any]], wanted: set[str] | None) -> list[dict[str, Any]]:
    if wanted is None:
        return diags
    return [d for d in diags if d["rule_id"] in wanted]


def _format_lint_message(msg: str) -> str:
    low = msg.lower()
    if (
        "missing" in low
        or low.startswith((
            "no ",
            "mismatched ",
            "expect_tx ",
            "mbarrier.init ",
            "griddepcontrol.",
            "tcgen05.",
            "un-elected ",
            "named barrier ",
            "thread/warp-",
            "kernel symbol ",
            "primary global ",
            "entry kernel ",
            "all global ",
            "control-flow ",
            "global memory ",
        ))
    ):
        return msg
    return f"missing {msg}"


def _collect_artifact_files(files: list[str], cache_dirs: list[str] | None, *, include_binaries: bool) -> list[str]:
    """Expand explicit files plus any ``--inductor-cache`` directories in deterministic sorted order."""
    allowed_suffixes = {".ptx", ".cubin", ".fatbin"} if include_binaries else {".ptx"}
    out: list[str] = []
    seen: set[str] = set()
    for f in files:
        if f not in seen:
            seen.add(f)
            out.append(f)
    for d in cache_dirs or ():
        root = Path(d)
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix.lower() in allowed_suffixes:
                s = str(p)
                if s not in seen:
                    seen.add(s)
                    out.append(s)
    return out


def _lint(args):
    try:
        rule_filter = _parse_rule_filter(getattr(args, "rules", None))
    except ValueError as exc:
        print(f"sleek-ptx lint: error: {exc}", file=sys.stderr)
        return 2

    target_files = _collect_artifact_files(
        list(args.files),
        getattr(args, "inductor_cache", None),
        include_binaries=False,
    )
    pdl_expected = bool(getattr(args, "pdl_expected", False))
    anti_hack = bool(getattr(args, "anti_hack", False))

    rc = 0
    all_diags: list[dict[str, Any]] = []
    for f in target_files:
        try:
            with open(f, encoding="utf-8", errors="replace") as fh:
                reps = lint_text(fh.read())
        except (FileNotFoundError, RuntimeError, subprocess.CalledProcessError, OSError) as exc:
            print(f"sleek-ptx lint: error: {exc}", file=sys.stderr)
            return 2
        diags = diagnostics(
            reps,
            require_pdl_entry_wait=args.pdl_entry_wait,
            strict=args.strict,
            source_file=f,
            include_pdl_active=True,
            severity_mode="ci",
            pdl_expected=pdl_expected,
            anti_hack=anti_hack,
        )
        if args.pdl_entry_wait and not reps:
            pdl_rule = get_rule("SLK-PDL-001")
            diags.append({
                "rule_id": pdl_rule.rule_id,
                "severity": "error",
                "function": Path(f).name,
                "line": None,
                "line_number": None,
                "message": "no PTX functions found to verify --pdl-entry-wait contract",
                "fix": pdl_rule.fix,
                "source_file": f,
            })
        if pdl_expected and not reps:
            isa_rule = get_rule("SLK-ISA-001")
            diags.append({
                "rule_id": isa_rule.rule_id,
                "severity": "error",
                "function": Path(f).name,
                "line": None,
                "line_number": None,
                "message": "no PTX functions found to verify --pdl-expected contract",
                "fix": isa_rule.fix,
                "source_file": f,
            })
        diags = _filter_diagnostics(diags, rule_filter)
        all_diags.extend(diags)

        if rule_filter is None:
            v = verdict(
                reps,
                require_pdl_entry_wait=args.pdl_entry_wait,
                strict=args.strict,
                include_pdl_active=True,
                severity_mode="ci",
                pdl_expected=pdl_expected,
                anti_hack=anti_hack,
            )
            missing_list = [d["message"] for d in diags if d["severity"] == "error"]
            if (args.pdl_entry_wait or pdl_expected) and not reps:
                v = "fail"
        else:
            has_err = any(d["severity"] == "error" for d in diags)
            if has_err:
                v = "fail"
            else:
                base_v = verdict(
                    reps,
                    require_pdl_entry_wait=args.pdl_entry_wait,
                    strict=False,
                    include_pdl_active=True,
                    severity_mode="ci",
                    pdl_expected=pdl_expected,
                    anti_hack=anti_hack,
                )
                v = "vacuous" if base_v == "vacuous" else "pass"
            missing_list = [d["message"] for d in diags if d["severity"] == "error"]

        rc |= v == "fail"
        if args.sarif:
            continue
        if args.json:
            print(json.dumps({
                "file": f,
                "verdict": v,
                "missing": missing_list,
                "diagnostics": diags,
                "functions": reps,
            }))
        else:
            for r in reps:
                print(f"[lint] {f}: {r['function'][:60]}: refills {r['refill_barriers']}, empty barriers "
                      f"{r['empty_barriers']}, releases {r['releases']}, fenced {r['fenced']}, "
                      f"fence+warp-sync {r['warp_synced']}")
            for d in diags:
                loc = f":{d['line_number']}" if d.get("line_number") else ""
                line_s = f" (at: {d['line'][:90]})" if d.get("line") else ""
                print(
                    f"[lint] {f}{loc}: {d['function'][:40]}: [{d['rule_id']}] ({d['severity']}) "
                    f"{_format_lint_message(d['message'])}{line_s}"
                )
                print(f"  fix: {d['fix']}")
            print(f"[lint] {f}: {v.upper()}")

    if args.sarif:
        selected_rules = [r for r in list_rules() if rule_filter is None or r.rule_id in rule_filter]
        print(json.dumps(to_sarif(all_diags, tool_version=__version__, rules=selected_rules), indent=2))
    return int(rc)


def _rules(args):
    rules = list_rules(category=getattr(args, "category", None))
    if args.json:
        print(json.dumps({
            "version": __version__,
            "count": len(rules),
            "rules": [r.to_dict() for r in rules],
        }, indent=2))
        return 0
    for r in rules:
        print(f"[{r.rule_id}] ({r.default_severity}) [{r.category}] {r.title}")
        print(f"  contract: {r.hardware_contract}")
        print(f"  fix:      {r.fix}")
    return 0


def _is_binary_object(path: Path) -> bool:
    if path.suffix.lower() in _BINARY_SUFFIXES:
        return True
    if path.suffix.lower() == ".ptx":
        return False
    try:
        head = path.read_bytes()[:4]
    except OSError:
        return False
    return head == b"\x7fELF" or head == b"\x50\xed\x55\xba"


def _strip_cuobjdump_ptx_banners(raw: str) -> str:
    """Extract pure PTX body text from ``cuobjdump -ptx`` output (dropping Fatbin banners)."""
    lines = raw.splitlines()
    out: list[str] = []
    in_ptx_header = False
    in_ptx_body = False
    in_elf_section = False
    for ln in lines:
        s = ln.strip()
        if _FATBIN_HEADER_RE.match(s):
            if "ptx" in s.lower():
                in_ptx_header = True
                in_ptx_body = False
                in_elf_section = False
            else:
                in_ptx_header = False
                in_ptx_body = False
                in_elf_section = True
            continue
        if in_elf_section:
            continue
        if in_ptx_header:
            if s.startswith(".version") or s.startswith("//") or s.startswith(".target") or s.startswith(".visible") or s.startswith(".entry"):
                in_ptx_header = False
                in_ptx_body = True
                out.append(ln)
            continue
        if in_ptx_body:
            out.append(ln)
    if out:
        return "\n".join(out) + "\n"
    # Fallback if cuobjdump emitted raw PTX without banners
    if re.search(r"^\s*\.(?:entry|func|version)\b", raw, re.M):
        return raw
    return ""


def _extract_ptx_via_cuobjdump(path: Path) -> str:
    cuobjdump = shutil.which("cuobjdump")
    if not cuobjdump:
        raise FileNotFoundError("cuobjdump not found in PATH")
    proc = subprocess.run(
        [cuobjdump, "-ptx", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"cuobjdump -ptx failed for {path}: {err}")
    return _strip_cuobjdump_ptx_banners(proc.stdout)


def _fingerprint_text(ptx_text: str) -> tuple[dict[str, Any], str | None, str | None]:
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", encoding="utf-8", delete=True) as tmp:
        tmp.write(ptx_text)
        tmp.flush()
        fp = fingerprint(tmp.name)
    entries = [f for f in fp.values() if f["kind"] == "entry"]
    if not entries:
        return fp, None, None
    if len(entries) == 1:
        return fp, entries[0]["hash_norm"], entries[0]["hash_bag"]
    norm = hashlib.sha256("\n".join(sorted(f["hash_norm"] for f in entries)).encode()).hexdigest()[:16]
    bag = hashlib.sha256("\n".join(sorted(f["hash_bag"] for f in entries)).encode()).hexdigest()[:16]
    return fp, norm, bag


def _baseline_keys(files: list[str]) -> dict[str, str]:
    counts: dict[str, int] = {}
    for f in files:
        nm = Path(f).name
        counts[nm] = counts.get(nm, 0) + 1
    return {f: (Path(f).name if counts[Path(f).name] == 1 else f) for f in files}


def _lookup_baseline_entry(entries: dict[str, Any], file_path: str, key: str) -> Any:
    """Look up a baseline entry using exact path first, then unique basename key (never ambiguous basename)."""
    val = entries.get(file_path)
    if val is not None:
        return val
    if key != file_path:
        val = entries.get(key)
        if val is not None:
            return val
    return None


def _check(args):
    baseline_data: dict[str, Any] | None = None
    if args.baseline:
        bp = Path(args.baseline)
        if not bp.is_file():
            print(f"sleek-ptx check: error: baseline file not found: {bp}", file=sys.stderr)
            return 2
        try:
            baseline_data = json.loads(bp.read_text(encoding="utf-8"))
            if not isinstance(baseline_data, dict) or not isinstance(baseline_data.get("entries"), dict):
                raise ValueError("missing 'entries' object")
        except (OSError, ValueError) as exc:
            print(f"sleek-ptx check: error: invalid baseline {bp}: {exc}", file=sys.stderr)
            return 2

    target_files = _collect_artifact_files(
        list(args.files),
        getattr(args, "inductor_cache", None),
        include_binaries=True,
    )
    pdl_expected = bool(getattr(args, "pdl_expected", False))
    anti_hack = bool(getattr(args, "anti_hack", False))

    keys_by_file = _baseline_keys(target_files)
    file_reports: list[dict[str, Any]] = []
    all_findings: list[dict[str, Any]] = []
    new_baseline_entries: dict[str, Any] = {}
    any_failed = False

    for f in target_files:
        p = Path(f)
        is_bin = _is_binary_object(p)
        ptx_text = ""
        ptx_extracted = False
        sass_info: dict[str, Any] | None = None
        file_findings: list[dict[str, Any]] = []

        if is_bin:
            elf_exc: RuntimeError | None = None
            try:
                sass_info = inspect_object(p, with_sass=False)
            except RuntimeError as exc:
                if "no embedded CUDA device ELF" in str(exc):
                    elf_exc = exc
                    sass_info = None
                else:
                    print(f"sleek-ptx check: error: {exc}", file=sys.stderr)
                    return 2
            except (FileNotFoundError, subprocess.CalledProcessError, OSError) as exc:
                print(f"sleek-ptx check: error: {exc}", file=sys.stderr)
                return 2

            try:
                ptx_text = _extract_ptx_via_cuobjdump(p)
                ptx_extracted = bool(ptx_text.strip())
            except (FileNotFoundError, RuntimeError, subprocess.CalledProcessError, OSError) as exc:
                print(f"sleek-ptx check: error: {exc}", file=sys.stderr)
                return 2

            if sass_info is None and not ptx_extracted:
                err_msg = str(elf_exc) if elf_exc is not None else f"no embedded CUDA device ELF or PTX found in {p}"
                print(f"sleek-ptx check: error: {err_msg}", file=sys.stderr)
                return 2

            if sass_info is not None and args.max_stack >= 0:
                spill_rule = get_rule("SLK-SPILL-001")
                for cubin in sass_info.get("cubins", []):
                    for fn in cubin.get("functions", []):
                        stk = int(fn.get("stack", 0))
                        if stk > args.max_stack:
                            file_findings.append({
                                "rule_id": spill_rule.rule_id,
                                "severity": "error",
                                "function": str(fn.get("function", "<unknown>")),
                                "line": f"REG:{fn.get('reg', 0)} STACK:{stk} LOCAL:{fn.get('local', 0)}",
                                "line_number": None,
                                "message": (
                                    f"local-memory stack spill STACK={stk} B exceeds limit "
                                    f"max_stack={args.max_stack} B"
                                ),
                                "fix": spill_rule.fix,
                                "source_file": f,
                            })
        else:
            try:
                ptx_text = p.read_text(encoding="utf-8", errors="replace")
            except (FileNotFoundError, RuntimeError, subprocess.CalledProcessError, OSError) as exc:
                print(f"sleek-ptx check: error: {exc}", file=sys.stderr)
                return 2
            ptx_extracted = True

        lint_verdict = "not_checked"
        pdl_verdict = "inactive"
        norm_hash: str | None = None
        bag_hash: str | None = None
        fn_summaries: dict[str, Any] = {}

        if ptx_extracted:
            reps = lint_text(ptx_text)
            ptx_diags = diagnostics(
                reps,
                require_pdl_entry_wait=args.pdl_entry_wait,
                strict=args.strict,
                source_file=f,
                include_pdl_active=True,
                severity_mode="ci",
                pdl_expected=pdl_expected,
                anti_hack=anti_hack,
            )
            file_findings.extend(ptx_diags)
            lint_verdict = verdict(
                reps,
                require_pdl_entry_wait=args.pdl_entry_wait,
                strict=args.strict,
                include_pdl_active=True,
                severity_mode="ci",
                pdl_expected=pdl_expected,
                anti_hack=anti_hack,
            )
            pdl_rep = pdl_lint_text(ptx_text)
            pdl_verdict = str(pdl_rep["verdict"])
            if pdl_verdict == "fail" and lint_verdict != "fail":
                lint_verdict = "fail"
            if args.pdl_entry_wait and not reps:
                pdl_rule = get_rule("SLK-PDL-001")
                file_findings.append({
                    "rule_id": pdl_rule.rule_id,
                    "severity": "error",
                    "function": p.name,
                    "line": None,
                    "line_number": None,
                    "message": "no PTX functions found to verify --pdl-entry-wait contract",
                    "fix": pdl_rule.fix,
                    "source_file": f,
                })
                lint_verdict = "fail"
                pdl_verdict = "fail"
            if pdl_expected and not reps:
                isa_rule = get_rule("SLK-ISA-001")
                file_findings.append({
                    "rule_id": isa_rule.rule_id,
                    "severity": "error",
                    "function": p.name,
                    "line": None,
                    "line_number": None,
                    "message": "no PTX functions found to verify --pdl-expected contract",
                    "fix": isa_rule.fix,
                    "source_file": f,
                })
                lint_verdict = "fail"
            fp, norm_hash, bag_hash = _fingerprint_text(ptx_text)
            fn_summaries = {
                name: {
                    "kind": rec["kind"],
                    "total": rec["total"],
                    "hash_norm": rec["hash_norm"],
                    "hash_bag": rec["hash_bag"],
                }
                for name, rec in fp.items()
            }
            if norm_hash is not None and bag_hash is not None:
                new_baseline_entries[keys_by_file[f]] = {
                    "norm": norm_hash,
                    "bag": bag_hash,
                    "functions": fn_summaries,
                }
        elif args.pdl_entry_wait:
            pdl_rule = get_rule("SLK-PDL-001")
            file_findings.append({
                "rule_id": pdl_rule.rule_id,
                "severity": "error",
                "function": p.name,
                "line": None,
                "line_number": None,
                "message": "no embedded PTX found to verify --pdl-entry-wait contract",
                "fix": pdl_rule.fix,
                "source_file": f,
            })
        elif pdl_expected:
            isa_rule = get_rule("SLK-ISA-001")
            file_findings.append({
                "rule_id": isa_rule.rule_id,
                "severity": "error",
                "function": p.name,
                "line": None,
                "line_number": None,
                "message": "no embedded PTX found to verify --pdl-expected contract",
                "fix": isa_rule.fix,
                "source_file": f,
            })

        baseline_status = "skipped"
        if baseline_data is not None:
            entries = baseline_data["entries"]
            expected = _lookup_baseline_entry(entries, f, keys_by_file[f])
            if expected is None:
                baseline_status = "missing"
                file_findings.append({
                    "rule_id": "SLK-BASELINE-DRIFT",
                    "severity": "error",
                    "function": p.name,
                    "line": None,
                    "line_number": None,
                    "message": f"file {keys_by_file[f]!r} is missing from baseline lockfile {args.baseline}",
                    "fix": f"Re-generate baseline with `sleek-ptx check --write-baseline {args.baseline} ...` if intentional.",
                    "source_file": f,
                })
            elif norm_hash is None or bag_hash is None:
                baseline_status = "no_ptx"
                file_findings.append({
                    "rule_id": "SLK-BASELINE-DRIFT",
                    "severity": "error",
                    "function": p.name,
                    "line": None,
                    "line_number": None,
                    "message": f"no embedded PTX fingerprint available to verify against baseline {args.baseline}",
                    "fix": "Compile with embedded PTX or pass the .ptx artifact directly.",
                    "source_file": f,
                })
            elif not isinstance(expected, dict) or expected.get("norm") != norm_hash or expected.get("bag") != bag_hash:
                baseline_status = "drift"
                exp_norm = expected.get("norm") if isinstance(expected, dict) else None
                exp_bag = expected.get("bag") if isinstance(expected, dict) else None
                file_findings.append({
                    "rule_id": "SLK-BASELINE-DRIFT",
                    "severity": "error",
                    "function": p.name,
                    "line": None,
                    "line_number": None,
                    "message": (
                        f"PTX fingerprint drift: expected (norm={exp_norm}, bag={exp_bag}) "
                        f"but got (norm={norm_hash}, bag={bag_hash})"
                    ),
                    "fix": f"Review PTX diff (`sleek-ptx diff`) or refresh lockfile with `--write-baseline {args.baseline}`.",
                    "source_file": f,
                })
            else:
                baseline_status = "match"

        err_cnt = sum(1 for d in file_findings if d["severity"] == "error")
        adv_cnt = sum(1 for d in file_findings if d["severity"] != "error")
        file_ok = err_cnt == 0
        any_failed |= not file_ok
        all_findings.extend(file_findings)

        file_reports.append({
            "file": f,
            "kind": "binary" if is_bin else "ptx",
            "ok": file_ok,
            "ptx_extracted": ptx_extracted,
            "fence_lint": lint_verdict,
            "pdl_lint": pdl_verdict,
            "max_reg": sass_info["max_reg"] if sass_info else None,
            "max_stack": sass_info["max_stack"] if sass_info else None,
            "max_stack_limit": args.max_stack,
            "norm": norm_hash,
            "bag": bag_hash,
            "baseline_status": baseline_status,
            "errors": err_cnt,
            "advice": adv_cnt,
            "findings": file_findings,
        })

    baseline_written = None
    if args.write_baseline and not any_failed:
        missing_fp = [rep["file"] for rep in file_reports if rep["norm"] is None or rep["bag"] is None]
        if missing_fp:
            print(
                f"sleek-ptx check: error: refusing --write-baseline {args.write_baseline}: "
                f"no PTX fingerprint (.entry) extracted for {', '.join(missing_fp)}",
                file=sys.stderr,
            )
            return 2
        try:
            dst = Path(args.write_baseline)
            dst.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "schema": 1,
                "tool": "sleek-ptx",
                "version": __version__,
                "entries": dict(sorted(new_baseline_entries.items())),
            }
            tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
            tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp, dst)
            baseline_written = str(dst)
        except OSError as exc:
            print(f"sleek-ptx check: error: failed to write baseline {args.write_baseline}: {exc}", file=sys.stderr)
            return 2

    if args.sarif:
        print(json.dumps(to_sarif(all_findings, tool_version=__version__), indent=2))
        return 1 if any_failed else 0

    if args.json:
        print(json.dumps({
            "ok": not any_failed,
            "version": __version__,
            "strict": bool(args.strict),
            "max_stack": args.max_stack,
            "baseline": args.baseline,
            "baseline_written": baseline_written,
            "files": file_reports,
            "findings": all_findings,
        }, indent=2))
        return 1 if any_failed else 0

    for rep in file_reports:
        status = "PASS" if rep["ok"] else "FAIL"
        stk_s = f"{rep['max_stack']}B" if rep["max_stack"] is not None else "n/a"
        norm_s = rep["norm"] or "n/a"
        base_s = f" baseline={rep['baseline_status']}" if rep["baseline_status"] != "skipped" else ""
        print(
            f"[check] {rep['file']}: {status} "
            f"(lint={rep['fence_lint']} pdl={rep['pdl_lint']} stack={stk_s} norm={norm_s} "
            f"errors={rep['errors']} advice={rep['advice']}{base_s})"
        )
        for d in rep["findings"]:
            loc = f":{d['line_number']}" if d.get("line_number") else ""
            line_s = f" (at: {d['line'][:90]})" if d.get("line") else ""
            print(f"  [{d['rule_id']}] ({d['severity']}) {rep['file']}{loc} {d['function']}: {d['message']}{line_s}")
            print(f"    fix: {d['fix']}")
    if baseline_written:
        print(f"[check] wrote baseline lockfile: {baseline_written}")
    return 1 if any_failed else 0


def _json_safe(fp):
    """The fingerprint with its register declarations keyed by text ("b32<96>") instead of (type, count) pairs."""
    return OrderedDict((name, OrderedDict((k, {f"{t}<{n}>": c for (t, n), c in v.items()} if k == "regs" else v)
                                          for k, v in f.items())) for name, f in fp.items())


def _fingerprint(args):
    out = OrderedDict((p, fingerprint(p)) for p in args.files)
    if args.json:
        print(json.dumps(OrderedDict((p, _json_safe(f)) for p, f in out.items()), indent=1))
        return 0
    for p, funcs in out.items():
        print(f"== {p}")
        for name, fp in funcs.items():
            short = name if len(name) <= 60 else name[:28] + "..." + name[-28:]
            nz = {k: v for k, v in fp["classes"].items() if v}
            print(f"  {fp['kind']} {short}: total={fp['total']} raw={fp['hash_raw']} "
                  f"norm={fp['hash_norm']} bag={fp['hash_bag']}")
            print(f"    {nz}")
            if fp["mbarrier_ops"]:
                print(f"    mbarrier: {fp['mbarrier_ops']}")
    return 0


def _diff(args):
    bag_diff(args.a, args.b, args.limit)
    return 0


def _sass(args):
    try:
        out = {f: inspect_object(f, with_sass=not args.no_sass, with_symbols=args.symbols) for f in args.files}
    except (FileNotFoundError, RuntimeError, subprocess.CalledProcessError, OSError) as e:
        print(f"sleek-ptx sass: error: {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(out, indent=2))
        return 0
    for f, rep in out.items():
        t = rep["tracked"]
        print(
            f"{Path(f).name}: elfs={rep['device_elfs']} REG={rep['max_reg']} STACK={rep['max_stack']} "
            f"insns={rep['total_instructions']} UTCHMMA={t['UTCHMMA']} UTMALDG={t['UTMALDG']} "
            f"UTMASTG={t['UTMASTG']} LDTM={t['LDTM']} ELECT={t['ELECT']} BAR={t['BAR']} SYNCS={t['SYNCS']} FENCE={t['FENCE']}"
        )
    return 0


def _symbols(args):
    try:
        out = {f: inspect_symbols(f) for f in args.files}
    except (FileNotFoundError, RuntimeError, subprocess.CalledProcessError, OSError) as e:
        print(f"sleek-ptx symbols: error: {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(out, indent=2))
        return 0
    for f, rep in out.items():
        print(f"{Path(f).name}: elfs={rep['device_elfs']} symbols={rep['symbol_count']} entries={rep['entry_kernels']}")
        for s in rep["symbols"]:
            print(f"  {s['type']:7s} {s['bind']:7s} {s['section']:16s} {s['name']}")
    return 0


def _mcp(args):
    from .mcp_server import serve_stdio

    return serve_stdio(framing=getattr(args, "framing", "auto"))


def parser():
    p = argparse.ArgumentParser(
        prog="sleek-ptx",
        description="Check the PTX and the device code of compiled GPU kernels. Standard library only; "
                    "'sass', 'symbols', and binary 'check' also need the CUDA tools cuobjdump/nvdisasm on PATH.",
        epilog="Exit status: 0 ok; 1 a lint/check verdict is FAIL; 2 usage error, unreadable file or missing tool.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    s = sub.add_parser("lint", help="fence lint: is every refilled shared-memory stage released safely?",
                       description="Lint PTX files. Prints the counters per function, rule IDs, actionable fixes, "
                                   "and a verdict per file: PASS, FAIL or VACUOUS.")
    s.add_argument("files", nargs="*", metavar="FILE.ptx")
    s.add_argument("--inductor-cache", action="append", default=None, metavar="DIR",
                   help="recursively scan .ptx files under TorchInductor/CuTeDSL/Helion cache directory")
    fmt = s.add_mutually_exclusive_group()
    fmt.add_argument("--json", action="store_true", help="one JSON object per file")
    fmt.add_argument("--sarif", action="store_true", help="OASIS SARIF 2.1.0 JSON report")
    s.add_argument("--strict", action="store_true", help="treat advice-level diagnostics as errors")
    s.add_argument("--rules", default=None, metavar="ID[,ID...]",
                   help="comma-separated rule IDs to check (default: all rules)")
    s.add_argument("--pdl-entry-wait", action="store_true",
                   help="also require an unpredicated griddepcontrol.wait before the first global read")
    s.add_argument("--pdl-expected", action="store_true",
                   help="fail SLK-ISA-001 when griddepcontrol.wait is absent (silently compiled-out PDL)")
    s.add_argument("--anti-hack", action="store_true",
                   help="enable opt-in SLK-AGENT-001/002 anti-reward-hacking PTX integrity checks")
    s.set_defaults(run=_lint)

    s = sub.add_parser("check", help="unified CI gate: fence_lint, pdl_lint, spill check, and baseline drift",
                       description="Single-command CI gate accepting .ptx, .cubin, .o, and .so artifacts. "
                                   "Auto-extracts PTX via cuobjdump -ptx for binary objects, enforces STACK <= max-stack, "
                                   "and optionally checks PTX fingerprint drift against a baseline lockfile.")
    s.add_argument("files", nargs="*", metavar="FILE")
    s.add_argument("--inductor-cache", action="append", default=None, metavar="DIR",
                   help="recursively scan .ptx/.cubin/.fatbin artifacts under TorchInductor/CuTeDSL/Helion cache dir")
    s.add_argument("--max-stack", type=int, default=0,
                   help="maximum allowed local-memory stack bytes per function (default: 0; -1 disables)")
    s.add_argument("--pdl-entry-wait", action="store_true",
                   help="require an unpredicated griddepcontrol.wait before the first global read")
    s.add_argument("--pdl-expected", action="store_true",
                   help="fail SLK-ISA-001 when griddepcontrol.wait is absent (silently compiled-out PDL)")
    s.add_argument("--anti-hack", action="store_true",
                   help="enable opt-in SLK-AGENT-001/002 anti-reward-hacking PTX integrity checks")
    s.add_argument("--strict", action="store_true", help="treat advice-level diagnostics as errors")
    s.add_argument("--baseline", default=None, metavar="LOCK.json",
                   help="verify PTX fingerprints against an existing baseline lockfile")
    s.add_argument("--write-baseline", default=None, metavar="LOCK.json",
                   help="write PTX fingerprint baseline lockfile when all checks pass")
    cfmt = s.add_mutually_exclusive_group()
    cfmt.add_argument("--json", action="store_true", help="structured JSON report")
    cfmt.add_argument("--sarif", action="store_true", help="OASIS SARIF 2.1.0 JSON report")
    s.set_defaults(run=_check)

    s = sub.add_parser("rules", help="list all stable sleek-ptx rule IDs, severities, and hardware contracts",
                       description="List all sleek-ptx static verification rules with IDs, default severities, "
                                   "hardware contracts, and fix guidance.")
    s.add_argument("--category", choices=("fence", "counts", "tcgen05", "pdl", "spill", "isa", "agent"), default=None,
                   help="filter rules by category")
    s.add_argument("--json", action="store_true", help="emit full rule catalog as JSON")
    s.set_defaults(run=_rules)

    s = sub.add_parser("mcp", help="run pure-stdlib MCP JSON-RPC 2.0 stdio server for MCP clients and IDEs",
                       description="Start a deterministic, read-only Model Context Protocol (MCP) server "
                                   "over stdio exposing ptx_check, ptx_rules, ptx_sass_stats, "
                                   "ptx_fingerprint_diff, and verify_port_static.")
    s.add_argument("--framing", choices=("auto", "lsp", "jsonl"), default="auto",
                   help="stdio framing mode: auto-detect Content-Length vs newline JSON (default: auto)")
    s.set_defaults(run=_mcp)

    s = sub.add_parser("fingerprint", help="instruction classes and raw, norm and bag hashes per function",
                       description="Fingerprint PTX files: per function, instruction classes and three hashes "
                                   "(raw text; normalised names and registers; multiset of instructions).")
    s.add_argument("files", nargs="+", metavar="FILE.ptx")
    s.add_argument("--json", action="store_true", help="the whole result as JSON")
    s.set_defaults(run=_fingerprint)

    s = sub.add_parser("diff", help="the instructions two PTX files (or folders of them) do not share",
                       description="Multiset difference of the normalised instructions of every kernel entry "
                                   "in A and in B, register numbers erased.")
    s.add_argument("a", metavar="A")
    s.add_argument("b", metavar="B")
    s.add_argument("--limit", type=int, default=25, help="lines shown per side (default 25)")
    s.set_defaults(run=_diff)

    s = sub.add_parser("sass", help="registers, stack and SASS instruction counts of a compiled object",
                       description="Inspect the CUDA device code embedded in an object (.o, .so, .cubin).")
    s.add_argument("files", nargs="+", metavar="FILE")
    s.add_argument("--json", action="store_true", help="the whole result as JSON")
    s.add_argument("--no-sass", action="store_true", help="resource usage only; does not need nvdisasm")
    s.add_argument("--symbols", action="store_true", help="also parse CUDA 13.5 cuobjdump --dump-elf-symbols")
    s.set_defaults(run=_sass)

    s = sub.add_parser("symbols", help="human-readable ELF symbol table of a compiled CUDA object (CUDA 13.5+)",
                       description="Inspect embedded CUDA device ELF symbols via cuobjdump --dump-elf-symbols.")
    s.add_argument("files", nargs="+", metavar="FILE")
    s.add_argument("--json", action="store_true", help="the whole result as JSON")
    s.set_defaults(run=_symbols)
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.command not in ("rules", "mcp"):
        cache_dirs = getattr(args, "inductor_cache", None) or []
        for d in cache_dirs:
            if not os.path.isdir(d):
                p.error(f"{args.command}: no such directory for --inductor-cache: {d}")
        if args.command in ("lint", "check") and not args.files and not cache_dirs:
            p.error(f"{args.command}: provide at least one FILE or --inductor-cache DIR")
        paths = getattr(args, "files", None) if args.command != "diff" else [args.a, args.b]
        for f in paths or ():
            ok = os.path.exists(f) if args.command == "diff" else os.path.isfile(f)
            if not ok:
                p.error(f"{args.command}: no such file: {f}")
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
