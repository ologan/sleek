# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The ``sleek-ptx`` command: help, exit status and output of each subcommand."""
import json
import os
import subprocess
import sys
from importlib.metadata import entry_points
from pathlib import Path

import pytest

import sleek_ptx

DATA = Path(__file__).parent / "data"
TWO = str(DATA / "bulk_two_phase.ptx")
RING = str(DATA / "bulk_ring.ptx")


def run(*args, env=None):
    return subprocess.run([sys.executable, "-m", "sleek_ptx", *args], capture_output=True, text=True, env=env)


def test_the_console_script_is_declared():
    (ep,) = [e for e in entry_points(group="console_scripts") if e.name == "sleek-ptx"]
    assert ep.value == "sleek_ptx.__main__:main"


def test_help_lists_the_commands_and_each_command_has_help():
    r = run("-h")
    assert r.returncode == 0
    for cmd in ("lint", "fingerprint", "diff", "sass"):
        assert cmd in r.stdout
        h = run(cmd, "-h")
        assert h.returncode == 0 and f"usage: sleek-ptx {cmd}" in h.stdout


def test_version():
    r = run("--version")
    assert r.returncode == 0 and r.stdout.strip() == f"sleek-ptx {sleek_ptx.__version__}"


def test_no_command_is_a_usage_error():
    r = run()
    assert r.returncode == 2 and "usage:" in r.stderr


@pytest.mark.parametrize("cmd", [["lint"], ["fingerprint"], ["sass"], ["diff", TWO]])
def test_a_missing_file_is_a_usage_error(cmd, tmp_path):
    missing = str(tmp_path / "nothing.ptx")
    r = run(*cmd, missing)
    assert r.returncode == 2 and f"no such file: {missing}" in r.stderr and "Traceback" not in r.stderr


def test_lint_passes_a_good_kernel():
    r = run("lint", TWO, RING)
    assert r.returncode == 0
    assert r.stdout.splitlines()[-1] == f"[lint] {RING}: PASS"
    assert f"[lint] {TWO}: PASS" in r.stdout


def test_lint_fails_a_control_and_names_what_is_missing(tmp_path):
    bad = tmp_path / "no_fence.ptx"
    bad.write_text(Path(TWO).read_text().replace("\tfence.proxy.async.shared::cta;\n", ""))
    r = run("lint", TWO, str(bad))
    assert r.returncode == 1
    assert f"[lint] {bad}: FAIL" in r.stdout and "missing fence.proxy.async between the reads" in r.stdout


def test_lint_json_is_one_object_per_file():
    r = run("lint", "--json", TWO, RING)
    rows = [json.loads(x) for x in r.stdout.splitlines()]
    assert [(x["file"], x["verdict"], x["missing"]) for x in rows] == [(TWO, "pass", []), (RING, "pass", [])]
    assert rows[1]["functions"][0]["bulk"]["ring_refills"] == 2


def test_lint_pdl_entry_wait_is_opt_in():
    """The ring reads global memory with no griddepcontrol.wait: fine by default, refused under the PDL contract."""
    assert run("lint", RING).returncode == 0
    r = run("lint", "--pdl-entry-wait", RING)
    assert r.returncode == 1 and "griddepcontrol.wait" in r.stdout


def test_fingerprint_text_and_json():
    r = run("fingerprint", TWO)
    assert r.returncode == 0
    assert r.stdout.startswith(f"== {TWO}\n  entry bulk_two_phase: total=74 raw=b5721d1f88c52443 "
                               "norm=017a7fe2e6e6ac51 bag=06bee3045b04a77a\n")
    j = json.loads(run("fingerprint", "--json", TWO, RING).stdout)
    assert list(j) == [TWO, RING] and j[RING]["bulk_ring"]["hash_norm"] == "2ff37b5d81623f63"
    assert j[RING]["bulk_ring"]["regs"] == {"b128<2>": 1, "b32<96>": 1, "b64<48>": 1, "f32<24>": 1, "pred<24>": 1}


def test_diff_prints_both_sides():
    r = run("diff", TWO, RING, "--limit", "3")
    assert r.returncode == 0
    assert r.stdout.startswith("only in A (") and "\nonly in B (" in r.stdout
    assert len([x for x in r.stdout.splitlines() if x.startswith("  ")]) <= 6


def test_sass_without_the_cuda_tools_is_an_error_not_a_traceback(tmp_path):
    obj = tmp_path / "k.cubin"
    obj.write_bytes((DATA / "bulk_ring.ptx").read_bytes())          # any file: the tools are looked for first
    env = dict(os.environ, PATH=str(tmp_path))
    r = run("sass", str(obj), env=env)
    assert r.returncode == 2 and r.stderr.startswith("sleek-ptx sass: error:") and "Traceback" not in r.stderr
