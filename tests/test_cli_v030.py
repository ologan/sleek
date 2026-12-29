# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Smoke tests for Sleek v0.3.0 CLI subcommands, version lockstep, and stdlib-only ``import sleek``."""
from __future__ import annotations

import subprocess
import sys

import pytest


def test_import_sleek_loads_stdlib_only():
    code = (
        "import sys, sleek\n"
        "assert sleek.__version__ == '0.3.0', sleek.__version__\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'numpy', 'cutlass', 'cuda', 'sleek_ptx'))\n"
        "assert not bad, bad\n"
        "print('ok')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr


def test_v030_version_lockstep():
    import sleek
    import sleek_ptx

    assert sleek.__version__ == "0.3.0"
    assert sleek_ptx.__version__ == "0.3.0"


@pytest.mark.parametrize(
    "argv",
    [
        ["--help"],
        ["--version"],
        ["lint", "--help"],
        ["audit", "--help"],
        ["cache", "--help"],
        ["cache", "status", "--help"],
        ["cache", "gc", "--help"],
        ["cache", "push", "--help"],
        ["cache", "pull", "--help"],
        ["cache", "export", "--help"],
        ["cache", "import", "--help"],
        ["cache", "list", "--help"],
        ["cache", "prune", "--help"],
        ["remote", "--help"],
        ["remote", "preflight", "--help"],
        ["remote", "run", "--help"],
        ["run", "--help"],
        ["verify", "--help"],
        ["bench", "--help"],
        ["forecast", "--help"],
        ["aot", "--help"],
        ["mem", "--help"],
        ["mem", "show", "--help"],
        ["probe", "--help"],
        ["probe", "show", "--help"],
        ["bisect", "--help"],
        ["bisect", "snapshot", "--help"],
        ["bisect", "compare", "--help"],
        ["bisect", "run", "--help"],
        ["doctor", "--help"],
        ["inspect", "--help"],
        ["verify-port", "--help"],
        ["serve", "--help"],
        ["skills", "--help"],
        ["compare", "--help"],
    ],
)
def test_cli_subcommand_help_exits_zero(argv: list[str]):
    from sleek.__main__ import build_parser

    ap = build_parser()
    with pytest.raises(SystemExit) as exc:
        ap.parse_args(argv)
    assert exc.value.code == 0


@pytest.mark.parametrize("argv", [["cache"], ["probe"], ["bisect"]])
def test_bare_subcommand_groups_require_action(argv: list[str]):
    from sleek.__main__ import build_parser

    ap = build_parser()
    with pytest.raises(SystemExit) as exc:
        ap.parse_args(argv)
    assert exc.value.code == 2


def test_cli_bench_callable_and_run_gpu_backend(tmp_path, capsys):
    from sleek.__main__ import main as cli_main

    bench_mod = tmp_path / "b.py"
    bench_mod.write_text("def noop():\n    return 1\n", encoding="utf-8")
    rc = cli_main(["bench", f"{bench_mod}::noop", "--no-graph", "--rounds", "2", "--warmup", "1", "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "candidate" in out

    script = tmp_path / "s.py"
    script.write_text("print('hi')\n", encoding="utf-8")
    rc_local = cli_main(["run", str(script), "--gpu", "B200", "--backend", "local", "--dry-run", "--max-usd", "0.50"])
    assert rc_local == 2
    assert "--backend local" in capsys.readouterr().err

    rc_gpu = cli_main(
        ["run", str(script), "--gpu", "B200", "--dry-run", "--max-usd", "0.50", "--ledger", str(tmp_path / "ledger.md")]
    )
    assert rc_gpu == 0
    assert "modal:B200" in capsys.readouterr().out
