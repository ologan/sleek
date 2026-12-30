# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for dynamic ``sleek.lint`` tool_version, ``tokenizer`` extra, and conv1d ABI guards."""
from __future__ import annotations

import ast
import importlib.metadata
import json
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

import sleek
import sleek.lint as sleek_lint
from sleek.lint import LintConfig, format_report, format_sarif, run_lint
from sleek.lint._cache import LintCache
from sleek.ssm import _conv1d

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_lint_default_tool_version_tracks_sleek_version(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """format_sarif, format_report(..., 'sarif'), run_lint, and check track sleek.__version__."""
    sample = tmp_path / "sample.py"
    sample.write_text("x = 1\n", encoding="utf-8")
    cfg = LintConfig(root_dir=tmp_path, profile="user", no_cache=True)

    cur_ver = sleek.__version__
    rep_cur = run_lint([sample], cfg)
    assert rep_cur["version"] == cur_ver
    assert json.loads(format_sarif(rep_cur))["runs"][0]["tool"]["driver"]["version"] == cur_ver
    assert json.loads(format_report(rep_cur, "sarif"))["runs"][0]["tool"]["driver"]["version"] == cur_ver

    monkeypatch.setattr(sleek, "__version__", "9.9.9")
    assert sleek_lint._sleek_version() == "9.9.9"

    rep_mp = run_lint([sample], cfg)
    assert rep_mp["version"] == "9.9.9"
    assert json.loads(format_sarif(rep_mp))["runs"][0]["tool"]["driver"]["version"] == "9.9.9"
    assert json.loads(format_report(rep_mp, "sarif"))["runs"][0]["tool"]["driver"]["version"] == "9.9.9"

    rep_check = sleek_lint.check([sample], profile="user", no_cache=True)
    assert rep_check["version"] == "9.9.9"

    # Explicit override remains honored even when sleek.__version__ is monkeypatched.
    assert json.loads(format_sarif(rep_mp, tool_version="1.2.3"))["runs"][0]["tool"]["driver"]["version"] == "1.2.3"
    assert (
        json.loads(format_report(rep_mp, "sarif", tool_version="1.2.3"))["runs"][0]["tool"]["driver"]["version"]
        == "1.2.3"
    )
    assert run_lint([sample], cfg, tool_version="1.2.3")["version"] == "1.2.3"


def test_lint_version_fallback_to_metadata_when_attr_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sleek, "__version__", "")
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "7.8.9" if name == "ologan-sleek" else "0.0.0")
    assert sleek_lint._sleek_version() == "7.8.9"


def test_lint_cache_invalidates_on_version_change(tmp_path: Path) -> None:
    sample = tmp_path / "sample.py"
    raw = b"x = 1\n"
    sample.write_bytes(raw)
    cfg = LintConfig(root_dir=tmp_path, profile="user", cache_dir=tmp_path / "cache")

    c_old = LintCache(cfg, tool_version="0.3.0")
    c_old.store(sample, raw, [{"rule_id": "SLK-TEST", "message": "old"}])
    c_old.save()

    c_old_reload = LintCache(cfg, tool_version="0.3.0")
    assert c_old_reload.lookup(sample) == [{"rule_id": "SLK-TEST", "message": "old"}]

    c_new = LintCache(cfg, tool_version="0.3.1")
    assert c_new.lookup(sample) is None


def test_format_sarif_prefers_report_version_over_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sleek, "__version__", "9.9.9")

    rep = {"version": "2.4.6", "findings": []}
    assert json.loads(format_sarif(rep))["runs"][0]["tool"]["driver"]["version"] == "2.4.6"
    assert json.loads(format_report(rep, "sarif"))["runs"][0]["tool"]["driver"]["version"] == "2.4.6"

    # Explicit tool_version argument still overrides report["version"].
    assert json.loads(format_sarif(rep, tool_version="1.2.3"))["runs"][0]["tool"]["driver"]["version"] == "1.2.3"

    # Missing or blank report["version"] falls back to sleek.__version__.
    assert json.loads(format_sarif({"findings": []}))["runs"][0]["tool"]["driver"]["version"] == "9.9.9"
    assert json.loads(format_sarif({"version": "  ", "findings": []}))["runs"][0]["tool"]["driver"]["version"] == "9.9.9"


def test_no_hardcoded_030_in_sleek_lint_source() -> None:
    lint_dir = REPO_ROOT / "python" / "sleek" / "lint"
    hits = [
        f"{p.name}:{idx}"
        for p in sorted(lint_dir.glob("*.py"))
        for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1)
        if '"0.3.0"' in line or "'0.3.0'" in line
    ]
    assert not hits, f"Found hardcoded 0.3.0 version literals in sleek.lint: {hits}"


def test_pyproject_defines_tokenizer_extra() -> None:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = data["project"]["optional-dependencies"]
    assert extras["tokenizer"] == ["tokenizers>=0.20,<2"]
    assert "tokenizers>=0.20,<2" in extras["all"]


def test_all_conv1d_launchers_specify_expected_param_types() -> None:
    conv1d_path = REPO_ROOT / "python" / "sleek" / "ssm" / "_conv1d.py"
    tree = ast.parse(conv1d_path.read_text(encoding="utf-8"), filename=str(conv1d_path))

    # Every module-level *_EXPECTED_PARAM_TYPES tuple must be non-empty and contain valid C-ABI types.
    expected_consts: dict[str, tuple[str, ...]] = {}
    for name in dir(_conv1d):
        if name.endswith("_EXPECTED_PARAM_TYPES"):
            val = getattr(_conv1d, name)
            assert isinstance(val, tuple) and val, f"{name} must be a non-empty tuple"
            for ty in val:
                assert ty in _conv1d._PARAM_CTYPE, f"{name} has unknown C-ABI type {ty!r}"
            expected_consts[name] = val
    assert len(expected_consts) == 15, f"Expected 15 conv1d ABI tuples, got {sorted(expected_consts)}"

    checked_calls = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        callee = func.id if isinstance(func, ast.Name) else None
        if callee not in {"_get_runner", "_Conv1dAotLauncher", "_compile_conv1d_aot"}:
            continue
        if callee == "_compile_conv1d_aot":
            # Only _get_runner may call _compile_conv1d_aot directly.
            continue
        kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
        assert "expected_param_types" in kw_map, (
            f"{conv1d_path}:{node.lineno}: call to {callee} is missing expected_param_types"
        )
        expr = kw_map["expected_param_types"]
        assert not (isinstance(expr, ast.Constant) and expr.value is None), (
            f"{conv1d_path}:{node.lineno}: call to {callee} passes expected_param_types=None"
        )
        checked_calls += 1

    # 10 _get_runner helper calls + 1 _Conv1dAotLauncher call inside _get_runner.
    assert checked_calls == 11, f"Expected 11 guarded launcher/runner calls, found {checked_calls}"

    # Verify _compile_conv1d_aot is called solely inside _get_runner (no unguarded bypass).
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name != "_get_runner":
            for inner in ast.walk(node):
                if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name):
                    assert inner.func.id != "_compile_conv1d_aot", (
                        f"{conv1d_path}:{inner.lineno}: {node.name} calls _compile_conv1d_aot directly"
                    )


def test_conv1d_all_helpers_wire_expected_param_types(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify every _get_*_kernel helper rejects mismatched param types via _get_runner."""
    monkeypatch.setattr(_conv1d, "_RUNNER_CACHE", {})
    monkeypatch.setattr(
        _conv1d,
        "_compile_conv1d_aot",
        lambda qual, *, factory_kwargs, target, name: SimpleNamespace(name=name, target=target),
    )
    monkeypatch.setattr(
        _conv1d,
        "load_aot_cobject",
        lambda art: SimpleNamespace(params=["uint64_t bad", "cudaStream_t stream"], entry=lambda addr, n: None),
    )

    calls = [
        lambda: _conv1d._get_fwd_kernel("sm_120a", 4, "bfloat16", "bfloat16", False, "bfloat16", True, False),
        lambda: _conv1d._get_fwd_kernel("sm_120a", 4, "bfloat16", "bfloat16", False, "bfloat16", True, True, has_state_in=True),
        lambda: _conv1d._get_bwd_fused_kernel("sm_120a", 4, "bfloat16", "bfloat16", False, "bfloat16", True, False),
        lambda: _conv1d._get_bwd_reduce_kernel("sm_120a", 4, False, "float32", "float32"),
        lambda: _conv1d._get_bwd_dx_kernel("sm_120a", 4, "bfloat16", "bfloat16", False, "bfloat16", True, False),
        lambda: _conv1d._get_bwd_dw_kernel(
            "sm_120a", 4, "bfloat16", "bfloat16", False, "bfloat16", True, False, "float32", "float32"
        ),
        lambda: _conv1d._get_step_kernel("sm_120a", 4, "bfloat16", "bfloat16", "bfloat16", False, "bfloat16", True, False),
        lambda: _conv1d._get_step_kernel("sm_120a", 4, "bfloat16", "bfloat16", "bfloat16", False, "bfloat16", True, False, has_slot_ids=True),
        lambda: _conv1d._get_extract_state_kernel("sm_120a", "bfloat16", "bfloat16", True),
        lambda: _conv1d._get_extract_state_kernel("sm_120a", "bfloat16", "bfloat16", True, has_doc_id=True),
        lambda: _conv1d._get_conv1d_l2norm_step_kernel("sm_120a", 4, 64, True, True),
        lambda: _conv1d._get_conv1d_l2norm_step_kernel("sm_120a", 4, 64, True, True, has_slot_ids=True),
        lambda: _conv1d._get_l2_normalize_strided_kernel("sm_120a", "bfloat16", "bfloat16", 64, True),
        lambda: _conv1d._get_l2_normalize_strided_kernel("sm_120a", "bfloat16", "bfloat16", None, True),
        lambda: _conv1d._get_copy_col_slice_kernel("sm_120a", "bfloat16", True),
    ]
    for fn in calls:
        with pytest.raises(RuntimeError, match="C-ABI mismatch"):
            fn()
