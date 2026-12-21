# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared offline PTX / ``ptxas -v`` verification helpers for ``tests/dsl/test_tcgen05_*.py``."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def find_ptxas() -> str:
    """Locate the system ``ptxas`` binary."""
    env = os.environ.get("PTXAS")
    if env and Path(env).exists():
        return env
    w = shutil.which("ptxas")
    if w:
        return w
    cuda_root = Path(os.environ.get("CUDA_HOME", "") or (os.sep + os.path.join("usr", "local", "cuda")))
    cands = [cuda_root / "bin" / "ptxas"]
    for ver in ("13.5", "13.4", "13.3", "13.2", "13.1", "13.0"):
        cands.append(Path(os.sep, "usr", "local", f"cuda-{ver}", "bin", "ptxas"))
    for cand in cands:
        if cand.exists():
            return str(cand)
    raise FileNotFoundError("ptxas not found")


def has_nested_elect_sync(ptx_text: str) -> bool:
    """Return True if two ``elect.sync`` instructions appear in the same basic block without a branch/bar."""
    in_elect = False
    for raw in ptx_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        if line.endswith(":") or line.startswith(("bra", "@", "bar.", "ret")):
            in_elect = False
        if "elect.sync" in line:
            if in_elect:
                return True
            in_elect = True
    return False


def _run_ptxas_cmd(ptxas: str, ptx_path: str | Path, arch: str, *, work_dir: Path | None = None) -> subprocess.CompletedProcess[str]:
    r = subprocess.run(
        [ptxas, "-v", f"-arch={arch}", str(ptx_path), "-o", "/dev/null"],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0 and "Unsupported .version" in r.stderr:
        m_cur = re.search(r"current version is '(\d+\.\d+)'", r.stderr)
        ver = m_cur.group(1) if m_cur else "9.2"
        txt = Path(ptx_path).read_text(encoding="utf-8")
        patched = re.sub(r"\.version\s+\d+\.\d+", f".version {ver}", txt, count=1)
        if work_dir is not None:
            norm_p = work_dir / f"{Path(ptx_path).stem}_norm.ptx"
            norm_p.write_text(patched, encoding="utf-8")
            r = subprocess.run(
                [ptxas, "-v", f"-arch={arch}", str(norm_p), "-o", "/dev/null"],
                capture_output=True,
                text=True,
            )
        else:
            with tempfile.NamedTemporaryFile(mode="w", suffix=".ptx", encoding="utf-8", delete=True) as norm_f:
                norm_f.write(patched)
                norm_f.flush()
                r = subprocess.run(
                    [ptxas, "-v", f"-arch={arch}", norm_f.name, "-o", "/dev/null"],
                    capture_output=True,
                    text=True,
                )
    return r


def ptxas_stats(ptx_path: str | Path, arch: str = "sm_100f") -> tuple[int, int, int, int] | None:
    """Run ``ptxas -v`` on ``ptx_path`` and return ``(stack_bytes, spill_stores, spill_loads, regs)``."""
    ptxas = shutil.which("ptxas")
    if not ptxas:
        return None
    r = _run_ptxas_cmd(ptxas, ptx_path, arch)
    assert r.returncode == 0, f"ptxas failed on {ptx_path}:\n{r.stderr}"
    txt = r.stderr + "\n" + r.stdout
    m_st = re.search(
        r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads",
        txt,
    )
    m_reg = re.search(r"Used\s+(\d+)\s+registers", txt)
    regs = int(m_reg.group(1)) if m_reg else 0
    if not m_st:
        return (0, 0, 0, regs)
    return (int(m_st.group(1)), int(m_st.group(2)), int(m_st.group(3)), regs)


def run_ptxas_v_sm100a(ptx_path: Path, work_dir: Path) -> dict:
    """Run ``ptxas -v -arch=sm_100a`` and return parsed stack/spill/register stats dict."""
    ptxas = find_ptxas()
    r = _run_ptxas_cmd(ptxas, ptx_path, "sm_100a", work_dir=work_dir)
    assert r.returncode == 0, f"ptxas failed on {ptx_path}:\n{r.stderr}"
    m_sp = re.search(
        r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads",
        r.stderr,
    )
    assert m_sp is not None, f"could not parse ptxas -v spill line:\n{r.stderr}"
    m_reg = re.search(r"Used\s+(\d+)\s+registers", r.stderr)
    return {
        "stack_frame": int(m_sp.group(1)),
        "spill_stores": int(m_sp.group(2)),
        "spill_loads": int(m_sp.group(3)),
        "registers": int(m_reg.group(1)) if m_reg else 0,
        "stderr": r.stderr,
    }
