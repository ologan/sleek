# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The CPU-only job's guard (tests/conftest.py). A test that skips for want of a GPU, unmarked, fails in a CPU-only job;
marked `gpu`, it is deselected there; outside such a job nothing changes."""
import os
import subprocess
import sys
from pathlib import Path

CONFTEST = Path(__file__).resolve().parent / "conftest.py"
CASES = '''
import pytest

def test_host():
    assert 1 + 1 == 2

def test_wants_a_gpu_unmarked():
    pytest.skip("no GPU (run where there is one)")

@pytest.mark.gpu
def test_wants_a_gpu_marked():
    pytest.skip("no GPU (run where there is one)")

def test_skips_for_torch():
    pytest.skip("needs real torch (the reference)")
'''


def _run(tmp_path, *args, host=True):
    (tmp_path / "conftest.py").write_text(CONFTEST.read_text())
    (tmp_path / "test_cases.py").write_text(CASES)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("SLEEK_TESTS_HOST", None)
    if host:
        env["SLEEK_TESTS_HOST"] = "1"
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rA", str(tmp_path), *args],
                          capture_output=True, text=True, env=env, cwd=tmp_path)


def test_a_host_job_fails_an_unmarked_gpu_skip_and_deselects_the_marked(tmp_path):
    r = _run(tmp_path, "-m", "not gpu")
    assert r.returncode == 1, r.stdout
    assert "FAILED test_cases.py::test_wants_a_gpu_unmarked" in r.stdout and "needs @pytest.mark.gpu" in r.stdout
    assert "1 failed, 1 passed, 1 skipped, 1 deselected" in r.stdout          # the torch skip stays a skip


def test_outside_a_host_job_a_gpu_skip_is_a_skip(tmp_path):
    r = _run(tmp_path, host=False)
    assert r.returncode == 0 and "1 passed, 3 skipped" in r.stdout, r.stdout


def test_a_host_job_with_the_gpu_visible_is_refused(tmp_path):
    (tmp_path / "conftest.py").write_text(CONFTEST.read_text())
    (tmp_path / "test_cases.py").write_text(CASES)
    env = dict(os.environ, SLEEK_TESTS_HOST="1", CUDA_VISIBLE_DEVICES="0")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(tmp_path)], capture_output=True,
                       text=True, env=env, cwd=tmp_path)
    assert r.returncode == 4 and "runs with CUDA hidden" in r.stderr, (r.stdout, r.stderr)
