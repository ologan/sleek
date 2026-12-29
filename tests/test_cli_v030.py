# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Smoke tests for Sleek v0.3.0 CLI subcommands, version lockstep, and stdlib-only ``import sleek``."""
from __future__ import annotations

import importlib.metadata
import re
import subprocess
import sys

import pytest

_PEP440_VERSION_RE = re.compile(
    r"^([0-9]+)\.([0-9]+)\.[0-9]+(?:(?:a|b|rc)[0-9]+)?(?:\.post[0-9]+)?(?:\.dev[0-9]+)?(?:\+[0-9A-Za-z._-]+)?$"
)


def _parse_major_minor(version: str) -> tuple[int, int]:
    """Parse ``(major, minor)`` from a PEP 440 version string using stdlib only."""
    if not isinstance(version, str) or not version:
        raise ValueError(f"Expected non-empty version string, got {version!r}")
    match = _PEP440_VERSION_RE.fullmatch(version)
    if match is None:
        raise ValueError(f"Invalid PEP 440 version string: {version!r}")
    return int(match.group(1)), int(match.group(2))


def test_import_sleek_loads_stdlib_only():
    code = (
        "import re, sys, sleek\n"
        "ver = sleek.__version__\n"
        "assert isinstance(ver, str) and ver, repr(ver)\n"
        f"match = re.fullmatch({_PEP440_VERSION_RE.pattern!r}, ver)\n"
        "assert match is not None, ver\n"
        "assert (int(match.group(1)), int(match.group(2))) >= (0, 3), ver\n"
        "bad = sorted(\n"
        "    m for m in sys.modules\n"
        "    if m.split('.')[0] in ('torch', 'numpy', 'cutlass', 'cuda', 'sleek_ptx', 'packaging')\n"
        ")\n"
        "assert not bad, bad\n"
        "print('ok')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr


def test_v030_version_lockstep():
    import sleek
    import sleek_ptx
    from sleek import _native

    native_pep440 = _native.__version__.replace("-dev.", ".dev")
    assert (
        sleek.__version__
        == sleek_ptx.__version__
        == importlib.metadata.version("ologan-sleek")
        == importlib.metadata.version("sleek-ptx")
        == native_pep440
    )
    assert _parse_major_minor(sleek.__version__) >= (0, 3), sleek.__version__


def test_version_parser_accepts_release_and_dev_stamps():
    assert _parse_major_minor("0.3.0") == (0, 3)
    assert _parse_major_minor("0.3.1.dev202612290154") == (0, 3)
    assert _parse_major_minor("0.3.1.dev202612290154") >= (0, 3)
    assert _parse_major_minor("1.0.0") >= (0, 3)
    assert _parse_major_minor("0.2.9") < (0, 3)
    for bad in ("", "0.3", "0.3.1-dev.202612290154", "0.3.0\n", "not-a-version"):
        with pytest.raises(ValueError):
            _parse_major_minor(bad)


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
