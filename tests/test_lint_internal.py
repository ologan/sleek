# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for generic config-driven ``SLK-INT-001..010`` internal lint rules."""
from __future__ import annotations

from pathlib import Path

from sleek.lint import LintConfig, check, check_source


def test_slk_int_rules_via_generic_config(tmp_path: Path):
    core = tmp_path / "pkg"
    (core / "sub").mkdir(parents=True)
    (core / "dsl" / "_core").mkdir(parents=True)
    (core / "dsl" / "_verify").mkdir(parents=True)
    (tmp_path / "tests").mkdir()

    # SLK-INT-001 + SLK-INT-002 + SLK-INT-005
    bad_core = core / "low.py"
    bad_core.write_text("import torch\nfrom pkg.high import x\n", encoding="utf-8")
    (core / "high.py").write_text("# SPDX-License-Identifier: BSD-3-Clause\nx = 1\n", encoding="utf-8")

    # SLK-INT-003 (_core purity & _verify torch-free)
    bad_dsl = core / "dsl" / "_core" / "bad.py"
    bad_dsl.write_text("# SPDX-License-Identifier: BSD-3-Clause\nimport numpy\neval('1')\n", encoding="utf-8")
    bad_ver = core / "dsl" / "_verify" / "badv.py"
    bad_ver.write_text("# SPDX-License-Identifier: BSD-3-Clause\nimport torch\n", encoding="utf-8")

    # SLK-INT-006 (cutlass importorskip in test)
    bad_test = tmp_path / "tests" / "test_bad.py"
    bad_test.write_text('import pytest\ndef test_x():\n    pytest.importorskip("cutlass")\n', encoding="utf-8")

    # SLK-INT-007 + SLK-INT-008 + SLK-INT-009
    bad_lib = core / "lib.py"
    bad_lib.write_text(
        "# SPDX-License-Identifier: BSD-3-Clause\n"
        "from pkg.testing import helper\n"
        "TOKEN = 'SECRET_PLACEHOLDER'\n"
        "def f(a, allow_skip=False): return a\n"
        'c = ResourceConstraint(fields=("a.b",), check=lambda p: p["c.d"] > 0)\n',
        encoding="utf-8",
    )

    # SLK-INT-010 (shell | head under pipefail) + autofix
    bad_sh = tmp_path / "boot.sh"
    bad_sh.write_text("#!/usr/bin/env bash\nset -euo pipefail\nldd --version | head -n 1\n", encoding="utf-8")

    cfg = LintConfig(
        root_dir=tmp_path,
        profile="internal",
        core_root="pkg",
        dsl_root="pkg/dsl",
        layers=(("high", 3), ("lib", 2), ("low", 1)),
        testing_files=("testing.py",),
        forbidden_lib_keywords=("allow_skip",),
        forbidden_lib_imports=("pkg.testing",),
        forbidden_patterns=("SECRET_PLACEHOLDER",),
        no_cache=True,
    )
    rep = check([tmp_path], profile="internal", no_cache=True)
    assert rep["ok"] is True or rep["ok"] is False  # smoke with default config

    from sleek.lint import run_lint

    rep2 = run_lint([tmp_path], cfg)
    ids = {f["rule_id"] for f in rep2["findings"]}
    expected = {
        "SLK-INT-001", "SLK-INT-002", "SLK-INT-003", "SLK-INT-005",
        "SLK-INT-006", "SLK-INT-007", "SLK-INT-008", "SLK-INT-009", "SLK-INT-010",
    }
    assert expected <= ids, f"missing: {sorted(expected - ids)}"

    # Safe autofix for SLK-INT-005 and SLK-INT-010
    run_lint([bad_core, bad_sh], cfg, fix=True)
    assert "SPDX-License-Identifier:" in bad_core.read_text(encoding="utf-8")
    assert "| sed -n '1p'" in bad_sh.read_text(encoding="utf-8")


def test_internal_rules_disabled_in_user_profile():
    src = "import torch\n"
    f = check_source(src, filename="user_app.py", profile="user")
    assert not any(x["rule_id"].startswith("SLK-INT-") for x in f)


def test_slk_int_006_ignores_comment_and_string_find_spec_or_pytestmark():
    from pathlib import Path

    from sleek.lint import LintConfig, check_source

    src = (
        '"""Mention find_spec and pytestmark gpu in docstring only."""\n'
        "# find_spec pytestmark compile\n"
        "import cutlass\n"
        "def test_cpu():\n"
        "    assert cutlass is not None\n"
    )
    cfg = LintConfig(root_dir=Path("/tmp/fake_repo"), profile="internal", no_cache=True)
    findings = check_source(src, filename="/tmp/fake_repo/tests/test_bad_cutlass.py", config=cfg)
    assert any(x["rule_id"] == "SLK-INT-006" for x in findings)
