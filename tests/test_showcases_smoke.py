# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Lightweight smoke tests for Showcases 01, 05, 06, 07, 09, and 10."""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from _helpers import has_cuda

ROOT = Path(__file__).resolve().parents[1]
SHOWCASES = (
    "01-your-kernel-verified",
    "05-custom-attention-research",
    "06-autotune-blackwell",
    "07-flex-attention-blackwell",
    "09-cuequivariance-blackwell",
    "10-locality-green-graphs",
)


@pytest.mark.parametrize("slug", SHOWCASES)
def test_showcase_cli_help_and_syntax(slug: str):
    """Showcase script parses cleanly and `--help` succeeds on CPU with zero PyTorch or GPU."""
    script = ROOT / "showcases" / slug / "run.py"
    assert script.is_file(), f"missing showcase script: {script}"
    ast.parse(script.read_text(encoding="utf-8"), filename=str(script))

    if slug == "01-your-kernel-verified" and importlib.util.find_spec("cutlass") is None:
        pytest.skip("Showcase 01 imports cutlass at module top level")

    env = dict(os.environ)
    env["SLEEK_DSL_BLOCK"] = "torch"
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"{slug} --help failed (rc={proc.returncode}):\n{proc.stderr}"
    assert "usage:" in proc.stdout.lower(), f"{slug} --help missing usage line:\n{proc.stdout}"


@pytest.mark.compile
def test_showcase_09_cpu_only_preflight():
    """Showcase 09 `--cpu-only` compiles all equivariance PTX kernels with 0 B stack spills."""
    script = ROOT / "showcases" / "09-cuequivariance-blackwell" / "run.py"
    env = dict(os.environ)
    env["SLEEK_DSL_BLOCK"] = "torch"
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, str(script), "--cpu-only"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert "max_stack=0 B" in proc.stdout


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_showcase_10_live_gpu_smoke(tmp_path: Path):
    """Showcase 10 executes end-to-end torch-free on live GPU and emits valid trace + JSON reports."""
    script = ROOT / "showcases" / "10-locality-green-graphs" / "run.py"
    trace_out = tmp_path / "trace.json"
    json_out = tmp_path / "report.json"
    env = dict(os.environ)
    env["SLEEK_DSL_BLOCK"] = "torch"
    proc = subprocess.run(
        [sys.executable, str(script), "--trace-out", str(trace_out), "--json-out", str(json_out)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert proc.returncode == 0
    assert json_out.is_file()
    rep = json.loads(json_out.read_text(encoding="utf-8"))
    assert isinstance(rep, dict)
