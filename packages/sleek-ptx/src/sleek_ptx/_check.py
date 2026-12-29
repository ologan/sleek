# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared PTX and CUDA device-ELF artifact checker. Standard library only.

Centralizes binary detection, ``cuobjdump -ptx`` extraction, structural PTX
fingerprinting, ``SLK-*`` rule verification, ``SLK-SPILL-001`` stack-spill gating,
and baseline lockfile drift checks for ``sleek-ptx`` CLI, MCP, and downstream callers.
"""
from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ._isa import parse_target
from ._rules import RULES, get_rule, list_rules
from ._sarif import to_sarif
from .fence_lint import diagnostics, lint_text, pdl_lint_text, verdict
from .ptx_fingerprint import fingerprint
from .sass_stats import inspect_object

BINARY_SUFFIXES = frozenset({".cubin", ".o", ".so", ".fatbin", ".a"})
_FATBIN_HEADER_RE = re.compile(r"^Fatbin\s+(?:elf|ptx)\s+code:\s*$")


def parse_rule_filter(rules: str | Iterable[str] | None) -> set[str] | None:
    """Parse and validate a comma-separated string or iterable of ``SLK-*`` rule IDs."""
    if rules is None:
        return None
    if isinstance(rules, str):
        if not rules:
            return None
        items: Iterable[str] = rules.split(",")
    else:
        items = rules
    wanted: set[str] = set()
    for part in items:
        tok = str(part).strip().upper()
        if not tok:
            continue
        if tok not in RULES:
            raise ValueError(f"unknown rule ID {tok!r} (run `sleek-ptx rules` to list valid rule IDs)")
        wanted.add(tok)
    return wanted or None


def is_binary_object(path: str | Path) -> bool:
    """Return True if ``path`` is a CUDA binary artifact (`.cubin`, `.o`, `.so`, `.fatbin`, `.a`, ELF, or fatbin)."""
    p = Path(path)
    if p.suffix.lower() in BINARY_SUFFIXES:
        return True
    if p.suffix.lower() == ".ptx":
        return False
    try:
        head = p.read_bytes()[:4]
    except OSError:
        return False
    return head == b"\x7fELF" or head == b"\x50\xed\x55\xba"


def strip_cuobjdump_ptx_banners(raw: str) -> str:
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
            if s.startswith((".version", "//", ".target", ".visible", ".entry")):
                in_ptx_header = False
                in_ptx_body = True
                out.append(ln)
            continue
        if in_ptx_body:
            out.append(ln)
    if out:
        return "\n".join(out) + "\n"
    if re.search(r"^\s*\.(?:entry|func|version)\b", raw, re.M):
        return raw
    return ""


def extract_ptx(path: str | Path) -> str:
    """Return PTX text for a ``.ptx`` file or extract embedded PTX from a CUDA binary via ``cuobjdump -ptx``."""
    p = Path(path)
    if not is_binary_object(p):
        return p.read_text(encoding="utf-8", errors="replace")
    cuobjdump = shutil.which("cuobjdump")
    if not cuobjdump:
        raise FileNotFoundError("cuobjdump not found in PATH")
    proc = subprocess.run(
        [cuobjdump, "-ptx", str(p)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"cuobjdump -ptx failed for {p}: {err}")
    return strip_cuobjdump_ptx_banners(proc.stdout)


def fingerprint_text(ptx_text: str) -> tuple[dict[str, Any], str | None, str | None]:
    """Compute ``(per_function_fp, norm_hash, bag_hash)`` from inline PTX text."""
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


def baseline_keys(files: Iterable[str]) -> dict[str, str]:
    """Map each file path to a unique baseline key (basename if unique across ``files``, else full path)."""
    file_list = list(files)
    counts: dict[str, int] = {}
    for f in file_list:
        nm = Path(f).name
        counts[nm] = counts.get(nm, 0) + 1
    return {f: (Path(f).name if counts[Path(f).name] == 1 else f) for f in file_list}


def lookup_baseline_entry(entries: dict[str, Any], file_path: str, key: str) -> Any:
    """Look up a baseline entry by exact path first, then unique basename key (never ambiguous basename)."""
    val = entries.get(file_path)
    if val is not None:
        return val
    if key != file_path:
        val = entries.get(key)
        if val is not None:
            return val
    return None


def check_artifact(
    *,
    path: str | Path | None = None,
    ptx_text: str | None = None,
    strict: bool = False,
    max_stack: int = 0,
    pdl_entry_wait: bool = False,
    pdl_expected: bool = False,
    anti_hack: bool = False,
    rules: str | Iterable[str] | None = None,
    include_sarif: bool = False,
    severity_mode: str = "ci",
    baseline_entries: dict[str, Any] | None = None,
    baseline_name: str | None = None,
    baseline_key: str | None = None,
    require_tool_for_binary: bool = True,
) -> dict[str, Any]:
    """Run unified static verification on a ``.ptx``/binary file or inline PTX string.

    Provide exactly one of ``path`` or ``ptx_text``. Raises ``ValueError`` on invalid
    arguments/rule IDs, ``FileNotFoundError`` on missing files/tools, and ``RuntimeError``
    when a binary object contains no inspectable device ELF or PTX.
    """
    if (path is None) == (ptx_text is None):
        raise ValueError("provide exactly one of 'path' or 'ptx_text'")

    wanted_rules = parse_rule_filter(rules)
    source_label = str(path) if path is not None else "inline.ptx"
    is_bin = False
    sass_info: dict[str, Any] | None = None
    findings: list[dict[str, Any]] = []
    text = ""
    ptx_extracted = False

    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"artifact not found: {p}")
        is_bin = is_binary_object(p)
        if is_bin:
            elf_exc: RuntimeError | None = None
            try:
                sass_info = inspect_object(p, with_sass=False)
            except RuntimeError as exc:
                if "no embedded CUDA device ELF" in str(exc):
                    elf_exc = exc
                    sass_info = None
                else:
                    raise
            if require_tool_for_binary or sass_info is None:
                text = extract_ptx(p)
                ptx_extracted = bool(text.strip())
            if sass_info is None and not ptx_extracted:
                err_msg = str(elf_exc) if elf_exc is not None else f"no embedded CUDA device ELF or PTX found in {p}"
                raise RuntimeError(err_msg)
            if sass_info is not None and max_stack >= 0:
                spill_rule = get_rule("SLK-SPILL-001")
                for cubin in sass_info.get("cubins", []):
                    for fn in cubin.get("functions", []):
                        stk = int(fn.get("stack", 0))
                        if stk > max_stack:
                            findings.append({
                                "rule_id": spill_rule.rule_id,
                                "severity": "error",
                                "function": str(fn.get("function", "<unknown>")),
                                "line": f"REG:{fn.get('reg', 0)} STACK:{stk} LOCAL:{fn.get('local', 0)}",
                                "line_number": None,
                                "message": (
                                    f"local-memory stack spill STACK={stk} B exceeds limit "
                                    f"max_stack={max_stack} B"
                                ),
                                "fix": spill_rule.fix,
                                "source_file": source_label,
                            })
        else:
            text = p.read_text(encoding="utf-8", errors="replace")
            ptx_extracted = True
    else:
        text = str(ptx_text)
        ptx_extracted = bool(text.strip())

    target_str, _, _ = parse_target(text)
    lint_v = "not_checked"
    pdl_v = "inactive"
    norm_hash: str | None = None
    bag_hash: str | None = None
    fn_summaries: dict[str, Any] = {}

    if ptx_extracted and text.strip():
        reps = lint_text(text)
        ptx_diags = diagnostics(
            reps,
            require_pdl_entry_wait=pdl_entry_wait,
            strict=strict,
            source_file=source_label,
            include_pdl_active=True,
            severity_mode=severity_mode,
            pdl_expected=pdl_expected,
            anti_hack=anti_hack,
        )
        findings.extend(ptx_diags)
        lint_v = verdict(
            reps,
            require_pdl_entry_wait=pdl_entry_wait,
            strict=strict,
            include_pdl_active=True,
            severity_mode=severity_mode,
            pdl_expected=pdl_expected,
            anti_hack=anti_hack,
        )
        pdl_rep = pdl_lint_text(text)
        pdl_v = str(pdl_rep["verdict"])
        if pdl_v == "fail":
            if lint_v != "fail":
                lint_v = "fail"
            pdl_rule_001 = get_rule("SLK-PDL-001")
            pdl_rule_002 = get_rule("SLK-PDL-002")
            pdl_rule_003 = get_rule("SLK-PDL-003")
            for fn_name in pdl_rep.get("inactive_entries") or ():
                findings.append({
                    "rule_id": pdl_rule_001.rule_id,
                    "severity": "error",
                    "function": str(fn_name),
                    "line": None,
                    "line_number": None,
                    "message": (
                        f"PDL-inactive .entry kernel {fn_name!r} mixed with active PDL function(s) "
                        "(every .entry in a PDL module must emit griddepcontrol.wait / launch_dependents)"
                    ),
                    "fix": pdl_rule_001.fix,
                    "source_file": source_label,
                })
            # Guarantee pdl_v == "fail" always emits at least one error-severity finding.
            has_pdl_err = any(f.get("severity") == "error" and str(f.get("rule_id", "")).startswith("SLK-PDL-") for f in findings)
            if not has_pdl_err:
                for v in pdl_rep.get("violations") or ():
                    reason = str(v.get("reason", "PDL ordering violation"))
                    r_obj = pdl_rule_002 if "after griddepcontrol.launch_dependents" in reason else pdl_rule_001
                    findings.append({
                        "rule_id": r_obj.rule_id,
                        "severity": "error",
                        "function": str(v.get("function", Path(source_label).name)),
                        "line": v.get("line"),
                        "line_number": None,
                        "message": reason,
                        "fix": r_obj.fix,
                        "source_file": source_label,
                    })
                for v in pdl_rep.get("drain_violations") or ():
                    findings.append({
                        "rule_id": pdl_rule_003.rule_id,
                        "severity": "error",
                        "function": str(v.get("function", Path(source_label).name)),
                        "line": v.get("line"),
                        "line_number": None,
                        "message": str(v.get("reason", "PDL drain ordering violation")),
                        "fix": pdl_rule_003.fix,
                        "source_file": source_label,
                    })
            if not any(f.get("severity") == "error" and str(f.get("rule_id", "")).startswith("SLK-PDL-") for f in findings):
                findings.append({
                    "rule_id": pdl_rule_001.rule_id,
                    "severity": "error",
                    "function": Path(source_label).name,
                    "line": None,
                    "line_number": None,
                    "message": "PDL static verification failed without an itemized diagnostic.",
                    "fix": pdl_rule_001.fix,
                    "source_file": source_label,
                })
        if pdl_entry_wait and not reps:
            pdl_rule = get_rule("SLK-PDL-001")
            findings.append({
                "rule_id": pdl_rule.rule_id,
                "severity": "error",
                "function": Path(source_label).name,
                "line": None,
                "line_number": None,
                "message": "no PTX functions found to verify --pdl-entry-wait contract",
                "fix": pdl_rule.fix,
                "source_file": source_label,
            })
            lint_v = "fail"
            pdl_v = "fail"
        if pdl_expected and not reps:
            isa_rule = get_rule("SLK-ISA-001")
            findings.append({
                "rule_id": isa_rule.rule_id,
                "severity": "error",
                "function": Path(source_label).name,
                "line": None,
                "line_number": None,
                "message": "no PTX functions found to verify --pdl-expected contract",
                "fix": isa_rule.fix,
                "source_file": source_label,
            })
            lint_v = "fail"
        fp, norm_hash, bag_hash = fingerprint_text(text)
        fn_summaries = {
            name: {
                "kind": rec["kind"],
                "total": rec["total"],
                "hash_norm": rec["hash_norm"],
                "hash_bag": rec["hash_bag"],
            }
            for name, rec in fp.items()
        }
    else:
        if pdl_entry_wait:
            pdl_rule = get_rule("SLK-PDL-001")
            findings.append({
                "rule_id": pdl_rule.rule_id,
                "severity": "error",
                "function": Path(source_label).name,
                "line": None,
                "line_number": None,
                "message": "no embedded PTX found to verify --pdl-entry-wait contract",
                "fix": pdl_rule.fix,
                "source_file": source_label,
            })
            lint_v = "fail"
            pdl_v = "fail"
        if pdl_expected:
            isa_rule = get_rule("SLK-ISA-001")
            findings.append({
                "rule_id": isa_rule.rule_id,
                "severity": "error",
                "function": Path(source_label).name,
                "line": None,
                "line_number": None,
                "message": "no embedded PTX found to verify --pdl-expected contract",
                "fix": isa_rule.fix,
                "source_file": source_label,
            })
            lint_v = "fail"

    baseline_status = "skipped"
    if baseline_entries is not None:
        key = baseline_key if baseline_key is not None else Path(source_label).name
        bname = baseline_name or "<baseline>"
        expected = lookup_baseline_entry(baseline_entries, source_label, key)
        if expected is None:
            baseline_status = "missing"
            findings.append({
                "rule_id": "SLK-BASELINE-DRIFT",
                "severity": "error",
                "function": Path(source_label).name,
                "line": None,
                "line_number": None,
                "message": f"file {key!r} is missing from baseline lockfile {bname}",
                "fix": f"Re-generate baseline with `sleek-ptx check --write-baseline {bname} ...` if intentional.",
                "source_file": source_label,
            })
        elif norm_hash is None or bag_hash is None:
            baseline_status = "no_ptx"
            findings.append({
                "rule_id": "SLK-BASELINE-DRIFT",
                "severity": "error",
                "function": Path(source_label).name,
                "line": None,
                "line_number": None,
                "message": f"no embedded PTX fingerprint available to verify against baseline {bname}",
                "fix": "Compile with embedded PTX or pass the .ptx artifact directly.",
                "source_file": source_label,
            })
        elif not isinstance(expected, dict) or expected.get("norm") != norm_hash or expected.get("bag") != bag_hash:
            baseline_status = "drift"
            exp_norm = expected.get("norm") if isinstance(expected, dict) else None
            exp_bag = expected.get("bag") if isinstance(expected, dict) else None
            findings.append({
                "rule_id": "SLK-BASELINE-DRIFT",
                "severity": "error",
                "function": Path(source_label).name,
                "line": None,
                "line_number": None,
                "message": (
                    f"PTX fingerprint drift: expected (norm={exp_norm}, bag={exp_bag}) "
                    f"but got (norm={norm_hash}, bag={bag_hash})"
                ),
                "fix": f"Review PTX diff (`sleek-ptx diff`) or refresh lockfile with `--write-baseline {bname}`.",
                "source_file": source_label,
            })
        else:
            baseline_status = "match"

    if wanted_rules is not None:
        findings = [f for f in findings if f["rule_id"] in wanted_rules]

    err_cnt = sum(1 for d in findings if d["severity"] == "error")
    adv_cnt = sum(1 for d in findings if d["severity"] != "error")
    ok = err_cnt == 0
    if not ok:
        overall_verdict = "FAIL"
    elif lint_v == "vacuous":
        overall_verdict = "VACUOUS"
    else:
        overall_verdict = "PASS"

    out: dict[str, Any] = {
        "ok": ok,
        "verdict": overall_verdict,
        "source": source_label,
        "file": source_label,
        "kind": "binary" if is_bin else "ptx",
        "target": target_str or "",
        "ptx_extracted": ptx_extracted,
        "lint_verdict": lint_v,
        "fence_lint": lint_v,
        "pdl_verdict": pdl_v,
        "pdl_lint": pdl_v,
        "max_reg": sass_info["max_reg"] if sass_info else None,
        "max_stack": sass_info["max_stack"] if sass_info else None,
        "max_stack_limit": max_stack,
        "norm": norm_hash,
        "bag": bag_hash,
        "functions": fn_summaries,
        "baseline_status": baseline_status,
        "errors": err_cnt,
        "advice": adv_cnt,
        "findings": findings,
    }
    if include_sarif:
        selected_rules = (
            [r for r in list_rules() if r.rule_id in wanted_rules]
            if wanted_rules is not None
            else None
        )
        out["sarif"] = to_sarif(findings, rules=selected_rules)
    return out


__all__ = [
    "BINARY_SUFFIXES",
    "baseline_keys",
    "check_artifact",
    "extract_ptx",
    "fingerprint_text",
    "is_binary_object",
    "lookup_baseline_entry",
    "parse_rule_filter",
    "strip_cuobjdump_ptx_banners",
]
