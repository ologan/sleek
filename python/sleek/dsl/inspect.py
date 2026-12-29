# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU-only static PTX, SASS, spill, and GLIBC portability inspector (``sleek.dsl.inspect``).

Combines ``sleek-ptx`` fence linting, PTX fingerprinting, ``cuobjdump``/``nvdisasm`` resource &
instruction-mix inspection, and ``objdump`` GLIBC symbol verification so researchers catch spills,
missing async fences, and portability issues in milliseconds on CPU before spending on Modal.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from sleek_ptx import fence_lint as _fl
from sleek_ptx import ptx_fingerprint as _pf
from sleek_ptx import sass_stats as _ss


def _check_glibc_symbol_ceiling(binary_path: Path, max_ver: tuple[int, int] = (2, 39)) -> tuple[str, bool, str]:
    objdump = shutil.which("objdump")
    if not objdump or not binary_path.is_file():
        return ("unknown", True, "objdump not in PATH; skipping GLIBC portability check")
    try:
        out = subprocess.check_output([objdump, "-T", str(binary_path)], text=True, stderr=subprocess.DEVNULL)
    except Exception as exc:
        return ("unknown", True, f"objdump -T skipped ({exc})")
    vers = [tuple(int(x) for x in m.split(".")) for m in re.findall(r"GLIBC_([0-9]+\.[0-9]+)", out)]
    if not vers:
        return ("none", True, "")
    hi = max(vers)
    tag = f"GLIBC_{hi[0]}.{hi[1]}"
    if hi > max_ver:
        return (tag, False, f"{binary_path.name} requires {tag} > GLIBC_{max_ver[0]}.{max_ver[1]}")
    return (tag, True, "")


@dataclass(frozen=True)
class InspectionReport:
    """Structured CPU-only static analysis verdict for a compiled `.so`, `.o`, `.cubin`, or PTX."""

    path: str
    target: str = ""
    sass_available: bool = False
    device_elfs: int = 0
    regs: int | None = None
    stack_bytes: int | None = None
    total_instructions: int = 0
    tracked: dict[str, int] = field(default_factory=dict)
    ptx_norm: str = ""
    ptx_bag: str = ""
    fence_lint: str = "not_checked"
    fence_releases: int = 0
    fence_fenced: int = 0
    async_free: bool = False
    pdl_wait_count: int = 0
    pdl_launch_count: int = 0
    pdl_lint: str = "inactive"
    max_glibc: str = ""
    glibc_ok: bool = True
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    @property
    def preflight_ok(self) -> bool:
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["preflight_ok"] = self.preflight_ok
        d["warnings"] = list(self.warnings)
        d["errors"] = list(self.errors)
        return d


def _ptx_arch_from_text(txt: str) -> str:
    m = re.search(r"^\s*\.target\s+(sm_[0-9]+[a-z]?)", txt, flags=re.MULTILINE)
    return m.group(1) if m else ""


def _inspect_ptx_with_ptxas(ptx_path: Path, arch: str) -> tuple[int | None, int | None, str]:
    from ..ptx import find_ptxas, parse_ptxas_verbose

    if not arch:
        return (None, None, "ptxas not in PATH or target arch unspecified; skipped REG/STACK ptxas probe")
    try:
        ptxas = find_ptxas()
    except RuntimeError:
        return (None, None, "ptxas not in PATH or target arch unspecified; skipped REG/STACK ptxas probe")
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=True) as tmp:
        proc = subprocess.run(
            [ptxas, f"--gpu-name={arch}", "-v", str(ptx_path), "-o", tmp.name],
            capture_output=True,
            text=True,
            check=False,
        )
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        err_line = next((ln.strip() for ln in out.splitlines() if "error" in ln.lower()), out.strip()[:160])
        return (None, None, f"ptxas --gpu-name={arch} failed: {err_line}")
    blocks = re.split(r"(?=ptxas info\s*:\s*Function properties for\b)", out)
    parsed = [parse_ptxas_verbose(blk) for blk in blocks]
    regs_found = [s["regs"] for s in parsed if s["regs"] > 0]
    max_reg = max(regs_found) if regs_found else None
    if regs_found or any(s["stack_bytes"] or s["spill_stores"] or s["spill_loads"] for s in parsed):
        max_stack = max(max(s["stack_bytes"], s["spill_stores"], s["spill_loads"]) for s in parsed)
    else:
        max_stack = None
    return (max_reg, max_stack, "")


def inspect_artifact(
    path: str | Path,
    *,
    ptx_path: str | Path | None = None,
    target: str = "",
    max_stack_bytes: int = 0,
    max_glibc: tuple[int, int] = (2, 39),
    with_sass: bool = True,
    lint_info: dict[str, Any] | None = None,
    ptx_norm: str = "",
    ptx_bag: str = "",
) -> InspectionReport:
    """Inspect a compiled `.so` / `.o` / `.cubin`, raw `.ptx`, or `AotArtifact` on CPU."""
    if hasattr(path, "so_path"):
        art = path
        so_p = Path(art.so_path)
        target = target or str(getattr(art, "target", ""))
        lint_info = lint_info if lint_info is not None else getattr(art, "lint", None)
        ptx_norm = ptx_norm or str(getattr(art, "ptx_norm", ""))
        ptx_bag = ptx_bag or str(getattr(art, "ptx_bag", ""))
        if ptx_path is None:
            cand = so_p.with_suffix(".ptx")
            if cand.is_file():
                ptx_path = cand
    else:
        so_p = Path(path)

    warnings: list[str] = []
    errors: list[str] = []

    sass_avail = False
    dev_elfs = 0
    regs: int | None = None
    stack_bytes: int | None = None
    total_insns = 0
    tracked: dict[str, int] = {}

    if so_p.is_file() and so_p.suffix == ".ptx":
        if ptx_path is None and lint_info is None:
            ptx_path = so_p
        txt_head = so_p.read_text(encoding="utf-8", errors="replace")[:4096]
        ptx_arch = target or _ptx_arch_from_text(txt_head)
        target = target or ptx_arch
        if ptx_arch:
            r_reg, r_stk, ptx_msg = _inspect_ptx_with_ptxas(so_p, ptx_arch)
            regs = r_reg
            stack_bytes = r_stk
            if ptx_msg:
                warnings.append(ptx_msg)
    elif so_p.is_file() and so_p.suffix in (".so", ".o", ".cubin"):
        try:
            rep = _ss.inspect_object(so_p, with_sass=with_sass)
            sass_avail = True
            dev_elfs = int(rep.get("device_elfs", 0))
            regs = int(rep.get("max_reg", 0))
            stack_bytes = int(rep.get("max_stack", 0))
            total_insns = int(rep.get("total_instructions", 0))
            tracked = {str(k): int(v) for k, v in (rep.get("tracked") or {}).items()}
        except FileNotFoundError as exc:
            # Graceful fallback on CPU-only laptops without CUDA toolkit in PATH
            if with_sass and "nvdisasm" in str(exc) and shutil.which("cuobjdump"):
                try:
                    rep = _ss.inspect_object(so_p, with_sass=False)
                    sass_avail = True
                    dev_elfs = int(rep.get("device_elfs", 0))
                    regs = int(rep.get("max_reg", 0))
                    stack_bytes = int(rep.get("max_stack", 0))
                    warnings.append("nvdisasm not in PATH; collected cuobjdump REG/STACK without SASS opcode mix")
                except Exception as exc2:
                    warnings.append(f"static SASS inspection unavailable ({exc2})")
            else:
                warnings.append(f"static SASS inspection unavailable ({exc})")
        except Exception as exc:
            warnings.append(f"static SASS inspection skipped ({exc})")

    if stack_bytes is not None and max_stack_bytes >= 0 and stack_bytes > max_stack_bytes:
        errors.append(
            f"[SLK-SPILL-001] local-memory stack spill detected: STACK={stack_bytes} B > limit {max_stack_bytes} B "
            "(reduces Blackwell throughput; inspect register pressure or pass --allow-spill)"
        )

    fl_verdict = "not_checked"
    fl_rel = 0
    fl_fenced = 0
    fl_async_free = False
    pdl_waits = 0
    pdl_launches = 0
    pdl_status = "inactive"

    if ptx_path is not None and Path(ptx_path).is_file():
        pp = Path(ptx_path)
        fps = _pf.fingerprint(str(pp))
        entries = [rec for rec in fps.values() if rec.get("kind") == "entry"]
        if entries:
            ptx_norm = ptx_norm or str(entries[0].get("hash_norm", ""))
            ptx_bag = ptx_bag or str(entries[0].get("hash_bag", ""))
        txt = pp.read_text(encoding="utf-8", errors="replace")
        reps = _fl.lint_text(txt)
        fl_verdict = _fl.verdict(reps)
        fl_rel = sum(int(r.get("releases", 0)) for r in reps)
        fl_fenced = sum(int(r.get("fenced", 0)) for r in reps)
        fl_async_free = bool(_fl.async_free(txt))
        pdl_rep = _fl.pdl_lint_text(txt)
        pdl_waits = int(pdl_rep["wait_count"])
        pdl_launches = int(pdl_rep["launch_count"])
        pdl_status = str(pdl_rep["verdict"])
        if pdl_status == "fail":
            errors.append(
                f"[SLK-PDL-001] sleek-ptx pdl_lint FAILED (waits={pdl_waits}, launches={pdl_launches}): "
                + "; ".join(v["reason"] for v in pdl_rep["violations"][:3])
            )
    elif isinstance(lint_info, dict) and lint_info:
        fl_verdict = str(lint_info.get("lint", lint_info.get("kernel", "not_checked")))
        fl_rel = int(lint_info.get("releases", 0) or 0)
        fl_fenced = int(lint_info.get("fenced", 0) or 0)
        fl_async_free = bool(lint_info.get("async_free", False))
        pdl_waits = int(lint_info.get("pdl_wait_count", 0) or 0)
        pdl_launches = int(lint_info.get("pdl_launch_count", 0) or 0)
        pdl_status = str(lint_info.get("pdl_lint", "inactive") or "inactive")
        if pdl_status == "fail":
            errors.append(f"[SLK-PDL-001] sleek-ptx pdl_lint FAILED (waits={pdl_waits}, launches={pdl_launches})")

    if fl_verdict == "fail":
        errors.append(
            f"[SLK-FENCE-001] sleek-ptx fence_lint FAILED ({fl_fenced}/{fl_rel} async releases fenced); "
            "fix missing fence.proxy.async / fence_view_async_tmem before launching GPU"
        )

    glibc_str = ""
    glibc_ok = True
    if so_p.is_file() and so_p.suffix == ".so":
        glibc_str, glibc_ok, gmsg = _check_glibc_symbol_ceiling(so_p, max_ver=max_glibc)
        if not glibc_ok and gmsg:
            errors.append(gmsg)
        elif gmsg:
            warnings.append(gmsg)

    return InspectionReport(
        path=str(so_p),
        target=target,
        sass_available=sass_avail,
        device_elfs=dev_elfs,
        regs=regs,
        stack_bytes=stack_bytes,
        total_instructions=total_insns,
        tracked=tracked,
        ptx_norm=ptx_norm,
        ptx_bag=ptx_bag,
        fence_lint=fl_verdict,
        fence_releases=fl_rel,
        fence_fenced=fl_fenced,
        async_free=fl_async_free,
        pdl_wait_count=pdl_waits,
        pdl_launch_count=pdl_launches,
        pdl_lint=pdl_status,
        max_glibc=glibc_str,
        glibc_ok=glibc_ok,
        warnings=tuple(warnings),
        errors=tuple(errors),
    )


def format_inspection_report(rep: InspectionReport) -> str:
    """Format an ``InspectionReport`` as a concise terminal summary."""
    status = "PASS" if rep.preflight_ok else "FAIL"
    reg_s = str(rep.regs) if rep.regs is not None else "n/a"
    stk_s = f"{rep.stack_bytes} B" if rep.stack_bytes is not None else "n/a"
    lines = [
        f"[inspect] {Path(rep.path).name} (target={rep.target or '?'}): preflight={status}",
        f"  REG={reg_s} | STACK={stk_s} | insns={rep.total_instructions} | "
        f"glibc={rep.max_glibc or 'n/a'} | ptx_norm={rep.ptx_norm[:16] or 'n/a'}",
        f"  fence_lint={rep.fence_lint} (fenced={rep.fence_fenced}/{rep.fence_releases}, async_free={rep.async_free})",
        f"  pdl_lint={rep.pdl_lint} (waits={rep.pdl_wait_count}, launches={rep.pdl_launch_count})",
    ]
    if rep.tracked:
        hot = [
            f"{k}={rep.tracked[k]}"
            for k in ("UTCHMMA", "UTMALDG", "UTMASTG", "LDTM", "STTM", "MUFU", "ELECT", "BAR", "SYNCS", "FENCE")
            if rep.tracked.get(k, 0) > 0
        ]
        if hot:
            lines.append("  SASS mix: " + " ".join(hot))
    for w in rep.warnings:
        lines.append(f"  WARN: {w}")
    for e in rep.errors:
        lines.append(f"  ERROR: {e}")
    return "\n".join(lines)


__all__ = [
    "InspectionReport",
    "format_inspection_report",
    "inspect_artifact",
]
