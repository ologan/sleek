# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for ``sleek.lint`` Python/DSL/AOT rules, ignores, config, reporters, caching, autofix, and CLI."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

from sleek._cli.lint import add_lint_subparser, cmd_audit_alias, cmd_lint
from sleek.lint import (
    ALL_RULES,
    check,
    check_source,
    format_report,
    get_rule,
    list_rules,
    load_config,
)


def _rule_ids(findings: list[dict]) -> set[str]:
    return {f["rule_id"] for f in findings}


def test_import_sleek_lint_is_stdlib_and_sleek_ptx_only():
    import subprocess

    code = (
        "import sys, sleek, sleek.lint\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'numpy', 'cutlass', 'cuda'))\n"
        "assert not bad, bad\n"
        "print('ok')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr


def test_py_rules_detect_all_core_hazards():
    sample = """\
from __future__ import annotations
from sleek._internal_mod import helper

# CuteAotLauncher hint enables SLK-PY-013 checks
@cute.kernel
def bad_cute(x, sh):
    y = x << sh
    inline_ptx("ld.global.f32 $0, [$1];", has_side_effects=False)
    inline_ptx("max.f32 $0, $1, $2;")
    h = ".L2::256B"
    return y

def launch_fn(launcher, a, stream=None):
    s = stream or 0
    a.zero_()
    dt = a.dtype.name
    launcher.launch(a, s)
    eff_stream = resolve_stream(stream)
    other(stream=None)
    if stack_bytes == 0:
        pass
    active_device_arch()
    with sleek.cuda.graph(g):
        _ = a.item()
        sleek.compile("x")
    g.upgrade_pdl_edges()
    pg = ParameterizedGraph(fn)
    for i in range(4):
        compile_program_aot("x")
    resolve_target(sm10_family=True)
    tr = Trainer(loss, master_weights=False)
    l1 = cross_entropy(softmax(linear(h, w)), targets)
    m = arena.view("master", "w")
    step = value_and_grad(fn, optimize=False)

@custom_vjp
def rv(x):
    return randn(x)
"""
    findings = check_source(sample, filename="user_kernel.py", profile="strict")
    ids = _rule_ids(findings)
    expected = {
        "SLK-PY-001", "SLK-PY-002", "SLK-PY-003", "SLK-PY-004", "SLK-PY-005",
        "SLK-PY-010", "SLK-PY-011", "SLK-PY-012", "SLK-PY-013", "SLK-PY-014",
        "SLK-PY-015", "SLK-PY-016", "SLK-PY-017", "SLK-PY-020", "SLK-PY-021",
        "SLK-PY-022", "SLK-PY-023", "SLK-PY-030", "SLK-PY-031", "SLK-PY-032",
        "SLK-PY-033", "SLK-PY-034",
    }
    assert expected <= ids, f"missing rules: {sorted(expected - ids)}"

    # SLK-PY-020 is an ERROR by default in --profile user
    user_findings = check_source("from sleek._foo import bar\n", filename="app.py", profile="user")
    p20 = [f for f in user_findings if f["rule_id"] == "SLK-PY-020"]
    assert p20 and p20[0]["severity"] == "error"


def test_inline_ignores_and_unused_ignore_meta_rules():
    src = """\
x = t.dtype.name  # sleek: ignore[SLK-PY-012] -- torch shim
y = 1  # sleek: ignore[SLK-PY-012] -- unused
z = 2  # sleek: ignore[SLK-NOPE-999]
"""
    user_f = check_source(src, filename="a.py", profile="user")
    assert "SLK-PY-012" not in _rule_ids(user_f)
    assert "SLK-LINT-002" in _rule_ids(user_f)

    strict_f = check_source(src, filename="a.py", profile="strict")
    assert "SLK-LINT-001" in _rule_ids(strict_f)
    assert "SLK-LINT-002" in _rule_ids(strict_f)


def test_config_ignores_ruff_per_file_ignores_and_loads_sleek_table(tmp_path: Path):
    pp = tmp_path / "pyproject.toml"
    pp.write_text(
        '[tool.ruff.lint.per-file-ignores]\n'
        '"**/*.py" = ["F401", "E702", "SLK-PY-012"]\n'
        '[tool.sleek.lint]\n'
        'profile = "user"\n'
        'ignore = ["SLK-PY-034"]\n',
        encoding="utf-8",
    )
    cfg = load_config(config_path=pp)
    assert cfg.ignore == ("SLK-PY-034",)
    assert cfg.per_file_ignores == ()

    f = tmp_path / "k.py"
    f.write_text("dt = x.dtype.name\n", encoding="utf-8")
    rep = check([f], config_path=pp, no_cache=True)
    assert "SLK-PY-012" in _rule_ids(rep["findings"])


def test_safe_and_unsafe_autofixes_and_cache(tmp_path: Path):
    f = tmp_path / "fixme.py"
    f.write_text(
        '"""Docstring."""\n'
        "def launch(x, stream=None):\n"
        "    dt = x.dtype.name\n"
        "    ok = x.stack_bytes == 0\n"
        "    s = stream or 0\n"
        "    return dt, ok, s\n",
        encoding="utf-8",
    )
    # Safe fix rewrites SLK-PY-012 and SLK-PY-022, leaves SLK-PY-010 alone
    rep_safe = check([f], profile="user", fix=True, no_cache=True)
    txt = f.read_text(encoding="utf-8")
    assert "dtype_name(x)" in txt
    assert "from sleek.ptx import dtype_name" in txt
    assert "not isinstance(x.stack_bytes, bool)" in txt
    assert "stream or 0" in txt
    assert rep_safe["summary"]["fixes_applied"] >= 2

    # Unsafe fix rewrites SLK-PY-010
    check([f], profile="user", unsafe_fixes=True, no_cache=True)
    txt2 = f.read_text(encoding="utf-8")
    assert "resolve_stream(stream=stream)" in txt2
    assert "from sleek.ptx import resolve_stream" in txt2

    # Disk cache hit on second run
    cdir = tmp_path / "cache"
    r1 = check([f], profile="user", cache_dir=str(cdir))
    r2 = check([f], profile="user", cache_dir=str(cdir))
    assert r1["summary"]["cache_hits"] == 0
    assert r2["summary"]["cache_hits"] == 1


def test_reporters_aot_meta_and_cli(tmp_path: Path, capsys):
    meta = tmp_path / "aot_meta.json"
    meta.write_text('{"export_name": "k"}', encoding="utf-8")
    f = tmp_path / "bad.py"
    f.write_text("dt = x.dtype.name\n", encoding="utf-8")

    rep = check([f, meta], profile="user", no_cache=True)
    assert {"SLK-PY-012", "SLK-AOT-001"} <= _rule_ids(rep["findings"])

    assert "SLK-PY-012" in format_report(rep, "text")
    assert "SLK-PY-012" in format_report(rep, "concise")
    gh = format_report(rep, "github")
    assert "::warning" in gh and "title=SLK-PY-012" in gh
    parsed_json = json.loads(format_report(rep, "json"))
    assert parsed_json["summary"]["warnings"] >= 2
    sarif = json.loads(format_report(rep, "sarif"))
    assert sarif["version"] == "2.1.0"
    assert sarif["runs"][0]["tool"]["driver"]["name"] == "sleek-lint"

    # CLI subparser smoke: --explain, --rules, lint, audit alias
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    add_lint_subparser(sub)
    assert cmd_lint(ap.parse_args(["lint", "--explain", "SLK-PY-012"])) == 0
    assert "SLK-PY-012" in capsys.readouterr().out
    assert cmd_lint(ap.parse_args(["lint", "--rules", "--profile", "user"])) == 0
    assert "SLK-PTX-001" in capsys.readouterr().out
    assert cmd_audit_alias(argparse.Namespace(path=str(f), json=True, allow_spill=False, target=None)) == 0
    assert "deprecated" in capsys.readouterr().err

    # Unified rule catalog contains all 26 sleek-ptx rules + new families
    assert len(list_rules()) == len(ALL_RULES)
    assert get_rule("SLK-FENCE-001").rule_id == "SLK-FENCE-001"
    assert get_rule("SLK-PTX-004").rule_id == "SLK-PTX-004"


def test_dsl_kernel_opt_in_lint_hook():
    import warnings

    import sleek.dsl as dsl

    with pytest.raises(ValueError, match="SLK-PY-012"):

        @dsl.kernel(lint="error")
        def _bad_k_err(x):
            return x.dtype.name

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(dsl.EmitError):

            @dsl.kernel(lint="warn")
            def _bad_k_warn(x):
                return x.dtype.name

    assert any("SLK-PY-012" in str(w.message) for w in caught)


def test_autofix_ast_safety_prefilter_syntax_and_cache_sha(tmp_path: Path):
    import ast
    import os

    from sleek.lint import LintConfig, check_source
    from sleek.lint._cache import LintCache
    from sleek.lint._fix import apply_fixes
    from sleek.lint._py_engine import run_lint

    cfg = LintConfig(root_dir=tmp_path, profile="user", no_cache=True)

    # 1. Multiline __future__ + nested attribute chain self.t.dtype.name + import only in docstring
    src = (
        '"""from sleek.ptx import dtype_name"""\n'
        "from __future__ import (\n"
        "    annotations,\n"
        ")\n"
        "class Box:\n"
        "    def f(self):\n"
        "        return self.t.dtype.name\n"
    )
    findings = check_source(src, filename="box.py", config=cfg)
    fixed, n = apply_fixes(tmp_path / "box.py", src, findings, cfg)
    assert n >= 1
    assert "dtype_name(self.t)" in fixed
    assert "self.dtype_name(" not in fixed
    assert fixed.index("\nfrom sleek.ptx import dtype_name\n") > fixed.index(")")
    ast.parse(fixed)

    # 2. Unsafe fix never rewrites string literals
    s_src = 'def launch(stream):\n    return (stream or 0), "avoid stream or 0"\n'
    s_find = check_source(s_src, filename="s.py", config=cfg)
    s_fixed, sn = apply_fixes(tmp_path / "s.py", s_src, s_find, cfg, unsafe=True)
    assert sn == 1
    assert '(resolve_stream(stream=stream)), "avoid stream or 0"' in s_fixed
    ast.parse(s_fixed)

    # 3. SPDX prepend preserves shebang and PEP 263 line-2 coding cookie
    c_src = "#!/usr/bin/env python3\n# -*- coding: utf-8 -*-\nx = 1\n"
    c_fixed, cn = apply_fixes(
        tmp_path / "c.py",
        c_src,
        [{"rule_id": "SLK-INT-005", "line_number": 1}],
        LintConfig(root_dir=tmp_path, profile="internal", no_cache=True),
    )
    assert cn == 1
    c_lines = c_fixed.splitlines()
    assert c_lines[0].startswith("#!")
    assert "coding: utf-8" in c_lines[1]
    assert "SPDX-License-Identifier:" in c_fixed

    # 4. Trigger pre-filter covers CuteAotLauncher, compile_program_aot, %p1, aot_export_prefixes
    p_launcher = tmp_path / "launch_ok.py"
    p_launcher.write_text("def f(x):\n    launcher = CuteAotLauncher()\n    launcher.launch(0, x)\n", encoding="utf-8")
    p_aot_loop = tmp_path / "loop_aot.py"
    p_aot_loop.write_text("def f(xs):\n    for x in xs:\n        compile_program_aot(x)\n", encoding="utf-8")
    p_ptx_frag = tmp_path / "frag.py"
    p_ptx_frag.write_text('S = "setp.eq.u32 %p1, 0, 1;"\n', encoding="utf-8")
    p_pref = tmp_path / "pref.py"
    p_pref.write_text('NAME = "MYAOT_foo"\n', encoding="utf-8")
    rep_trig = run_lint(
        [p_launcher, p_aot_loop, p_ptx_frag, p_pref],
        LintConfig(root_dir=tmp_path, profile="strict", no_cache=True, aot_export_prefixes=("MYAOT_",)),
    )
    rids = {f["rule_id"] for f in rep_trig["findings"]}
    assert {"SLK-PY-013", "SLK-PY-021", "SLK-PTX-004", "SLK-AOT-003"}.issubset(rids)

    # 5. run_lint reports SLK-LINT-002 on SyntaxError and does not cache it as clean
    p_bad = tmp_path / "broken.py"
    p_bad.write_text("import sleek\ndef f(:\n    pass\n", encoding="utf-8")
    c_dir = tmp_path / "lcache"
    cfg_syn = LintConfig(root_dir=tmp_path, profile="user", cache_dir=str(c_dir))
    r_syn1 = run_lint([p_bad], cfg_syn)
    r_syn2 = run_lint([p_bad], cfg_syn)
    assert any(f["rule_id"] == "SLK-LINT-002" for f in r_syn1["findings"])
    assert any(f["rule_id"] == "SLK-LINT-002" for f in r_syn2["findings"])

    # 6. LintCache verifies sha16 even when size and mtime_ns match
    p_sha = tmp_path / "same.py"
    p_sha.write_text("def g(a):\n    return a\n", encoding="utf-8")
    st0 = p_sha.stat()
    cache = LintCache(LintConfig(root_dir=tmp_path, profile="user", cache_dir=str(c_dir)), tool_version="0.3.0")
    cache.store(p_sha, p_sha.read_bytes(), [])
    p_sha.write_text("def g(b):\n    return b\n", encoding="utf-8")
    os.utime(p_sha, ns=(st0.st_atime_ns, st0.st_mtime_ns))
    assert cache.lookup(p_sha) is None

    # 7. re.compile in capture is not SLK-PY-014; sleek_ptx_helper is not SLK-PY-020
    fp_src = (
        "import re\n"
        "import sleek_ptx_helper\n"
        "def f(g):\n"
        "    with g.capture():\n"
        "        re.compile('a')\n"
    )
    fp_rids = {f["rule_id"] for f in check_source(fp_src, filename="fp.py", config=cfg)}
    assert "SLK-PY-014" not in fp_rids
    assert "SLK-PY-020" not in fp_rids


def test_pass_v2_lint_regressions(tmp_path: Path):
    from sleek.lint import LintConfig, check_source, get_rule
    from sleek.lint._fix import apply_fixes
    from sleek.lint._py_engine import run_lint

    # 1. Non-trigger file with SyntaxError must still report SLK-LINT-002 on cold & warm runs
    p_syn = tmp_path / "no_trigger_broken.py"
    p_syn.write_text("def broken(:\n    pass\n", encoding="utf-8")
    c_dir = tmp_path / "cache_v2"
    cfg_syn = LintConfig(root_dir=tmp_path, profile="user", cache_dir=str(c_dir))
    r1 = run_lint([p_syn], cfg_syn)
    r2 = run_lint([p_syn], cfg_syn)
    assert r1["ok"] is False and any(f["rule_id"] == "SLK-LINT-002" for f in r1["findings"])
    assert r2["ok"] is False and any(f["rule_id"] == "SLK-LINT-002" for f in r2["findings"])

    # 2. All 4 previously missing triggers hit run_lint
    cases = {
        "t_spec.py": ("CompilePtxSpec('x')\n", "SLK-PTX-001"),
        "t_scalar.py": ("def f(x):\n    launcher = ScalarAotLauncher()\n    launcher.launch(0, x)\n", "SLK-PY-013"),
        "t_quant.py": ("def f(x):\n    launcher = QuantAotLauncher()\n    launcher.launch(0, x)\n", "SLK-PY-013"),
        "t_cached.py": ("def f(x):\n    launcher = get_cached_aot_launcher()\n    launcher.launch(0, x)\n", "SLK-PY-013"),
    }
    cfg_nc = LintConfig(root_dir=tmp_path, profile="user", no_cache=True)
    for fname, (code, expected_rid) in cases.items():
        fp = tmp_path / fname
        fp.write_text(code, encoding="utf-8")
        rep = run_lint([fp], cfg_nc)
        assert expected_rid in {f["rule_id"] for f in rep["findings"]}, (fname, rep["findings"])

    # 3. SLK-PY-022 autofix must not duplicate call expressions
    call_src = "def f():\n    assert get_r().stack_bytes == 0\n"
    call_find = check_source(call_src, filename="call.py", config=cfg_nc)
    call_fixed, call_n = apply_fixes(tmp_path / "call.py", call_src, call_find, cfg_nc)
    assert call_n == 0 and call_fixed == call_src

    # 4. SLK-PY-010 fix hint uses keyword stream=
    assert "resolve_stream(stream=stream)" in get_rule("SLK-PY-010").fix

    # 5. re.compile in a loop is not SLK-PY-021
    re_src = "import re\ndef f(xs):\n    return [re.compile(x) for x in xs]\n"
    re_loop = "import re\ndef f(xs):\n    for x in xs:\n        re.compile(x)\n"
    assert "SLK-PY-021" not in {f["rule_id"] for f in check_source(re_src, filename="r1.py", config=cfg_nc)}
    assert "SLK-PY-021" not in {f["rule_id"] for f in check_source(re_loop, filename="r2.py", config=cfg_nc)}

    # 6. Unrelated find_spec("foo") does not disable SLK-INT-006 for unguarded cutlass
    int_src = (
        "import importlib.util\n"
        "HAS_FOO = importlib.util.find_spec('foo') is not None\n"
        "import cutlass\n"
    )
    cfg_int = LintConfig(root_dir=tmp_path, profile="internal", no_cache=True)
    int_find = check_source(int_src, filename=str(tmp_path / "tests" / "test_cutlass_foo.py"), config=cfg_int)
    assert any(f["rule_id"] == "SLK-INT-006" for f in int_find)


def test_lint_diff_skips_non_scannable_files_and_lints_py_and_ptx(tmp_path: Path):
    """``--diff`` skips .md/.json/.toml/.rs files cleanly while still linting changed .py and .ptx files."""
    import subprocess

    from sleek.lint import LintConfig, git_diff_changed_lines
    from sleek.lint._py_engine import run_lint

    def _git(*args: str) -> None:
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True, text=True)

    _git("init")
    _git("config", "user.email", "test@example.com")
    _git("config", "user.name", "Test")

    doc_md = tmp_path / "README.md"
    meta_json = tmp_path / "meta.json"
    cfg_toml = tmp_path / "Cargo.toml"
    src_rs = tmp_path / "lib.rs"
    mod_py = tmp_path / "app.py"
    kern_ptx = tmp_path / "kernel.ptx"

    doc_md.write_text("# Init\n", encoding="utf-8")
    meta_json.write_text('{"v": 1}\n', encoding="utf-8")
    cfg_toml.write_text('[package]\nname = "demo"\n', encoding="utf-8")
    src_rs.write_text("pub fn f() -> u32 { 1 }\n", encoding="utf-8")
    mod_py.write_text("x = 1\n", encoding="utf-8")
    kern_ptx.write_text(
        ".version 8.8\n.target sm_100f\n.visible .entry k(.param .u64 p0) {\n"
        "    .reg .u64 %rd0; .reg .f32 %f0;\n"
        "    ld.param.u64 %rd0, [p0];\n"
        "    griddepcontrol.wait;\n"
        "    ld.global.f32 %f0, [%rd0];\n"
        "    st.global.f32 [%rd0], %f0;\n"
        "    griddepcontrol.launch_dependents;\n"
        "    ret;\n}\n",
        encoding="utf-8",
    )
    _git("add", ".")
    _git("-c", "commit.gpgsign=false", "commit", "-m", "init")

    # Modify non-scannable files (including prose/Unicode that would trigger SLK-LINT-002 if parsed as Python)
    # alongside real violations in .py and .ptx files.
    doc_md.write_text("# Docs — em-dash & markdown prose\n", encoding="utf-8")
    meta_json.write_text('{"v": 2, "note": "not python"}\n', encoding="utf-8")
    cfg_toml.write_text('[package]\nname = "demo"\nversion = "0.3.0"\n', encoding="utf-8")
    src_rs.write_text("pub fn f() -> u32 { 2 }\n", encoding="utf-8")
    mod_py.write_text("x = 1\nimport sleek._aot\n", encoding="utf-8")
    kern_ptx.write_text(
        ".version 8.8\n.target sm_100f\n.visible .entry k(.param .u64 p0) {\n"
        "    .reg .u64 %rd0; .reg .f32 %f0;\n"
        "    ld.param.u64 %rd0, [p0];\n"
        "    griddepcontrol.wait;\n"
        "    ld.global.f32 %f0, [%rd0];\n"
        "    st.global.f32 [%rd0], %f0;\n"
        "    griddepcontrol.launch_dependents;\n"
        "    griddepcontrol.wait;\n"
        "    ret;\n}\n",
        encoding="utf-8",
    )

    changed = git_diff_changed_lines(tmp_path, "HEAD")
    assert set(changed.keys()) == {mod_py.resolve(), kern_ptx.resolve()}

    cfg = LintConfig(root_dir=tmp_path, profile="user", no_cache=True)
    rep = run_lint([tmp_path], cfg, diff_ref="HEAD")
    assert rep["summary"]["files_scanned"] == 2
    rids = {f["rule_id"] for f in rep["findings"]}
    assert "SLK-LINT-002" not in rids
    assert "SLK-PY-020" in rids
    assert "SLK-PDL-002" in rids

    # Passing an explicit path narrows --diff to that path only.
    rep_py_only = run_lint([mod_py], cfg, diff_ref="HEAD")
    assert rep_py_only["summary"]["files_scanned"] == 1
    assert {f["rule_id"] for f in rep_py_only["findings"]} == {"SLK-PY-020"}
