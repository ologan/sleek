# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for ``sleek_ptx._check``, generalized ``to_sarif()``, and ``_target.min_target_for_ptx()``."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

import sleek_ptx
from sleek_ptx import (
    check_artifact,
    classify_ptx_target,
    extract_ptx,
    fingerprint_text,
    is_binary_object,
    min_target_for_ptx,
    to_sarif,
)

_CLEAN_PDL_PTX = """\
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_pdl(.param .u64 p0)
{
    .reg .u64 %rd<2>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [p0];
    griddepcontrol.wait;
    ld.global.f32 %f0, [%rd0];
    st.global.f32 [%rd0], %f0;
    griddepcontrol.launch_dependents;
    ret;
}
"""

_CLEAN_RING_PTX = """\
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_ring(.param .u64 p0)
{
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    .reg .pred %p<4>;
    mov.u32 %r1, 0;
    mov.u32 %r2, 64;
L_loop:
    mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r2], %r1;
    mbarrier.arrive.expect_tx.shared::cta.b64 %rd2, [%r1], 16384;
    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd1, {%r4, %r5}], [%r1];
    mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r1], %r1;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r6, %r7, %r8, %r9}, [%r3];
    fence.proxy.async.shared::cta;
    bar.warp.sync 0xffffffff;
    mbarrier.arrive.shared::cta.b64 %rd3, [%r2];
    ret;
}
"""

_EMPTY_PTX = """\
.version 8.8
.target sm_120a
.address_size 64
// no functions
"""


def test_public_exports_present():
    for name in (
        "check_artifact",
        "classify_ptx_target",
        "extract_ptx",
        "fingerprint_text",
        "is_binary_object",
        "min_target_for_ptx",
    ):
        assert hasattr(sleek_ptx, name)
        assert name in sleek_ptx.__all__


def test_check_artifact_inline_file_filter_baseline_and_sarif(tmp_path: Path):
    rep = check_artifact(ptx_text=_CLEAN_PDL_PTX, pdl_entry_wait=True, include_sarif=True)
    assert rep["ok"] is True
    assert rep["verdict"] == "VACUOUS"  # no async shared-memory ring refills
    assert rep["lint_verdict"] == "vacuous"
    assert rep["pdl_verdict"] == "pass"
    assert rep["target"] == "sm_120a"
    assert rep["kind"] == "ptx"
    assert rep["norm"] and rep["bag"]
    assert rep["sarif"]["version"] == "2.1.0"
    assert rep["baseline_status"] == "skipped"

    ring_rep = check_artifact(ptx_text=_CLEAN_RING_PTX, strict=True)
    assert ring_rep["ok"] is True
    assert ring_rep["verdict"] == "PASS"
    assert ring_rep["lint_verdict"] == "pass"

    p = tmp_path / "k_pdl.ptx"
    p.write_text(_CLEAN_PDL_PTX, encoding="utf-8")
    assert is_binary_object(p) is False
    assert extract_ptx(p) == _CLEAN_PDL_PTX

    fp, norm, bag = fingerprint_text(_CLEAN_PDL_PTX)
    assert norm == rep["norm"] and bag == rep["bag"]
    assert "k_pdl" in fp

    # Baseline match / drift / missing
    m = check_artifact(path=p, baseline_entries={"k_pdl.ptx": {"norm": norm, "bag": bag}}, baseline_name="lock.json")
    assert m["ok"] is True and m["baseline_status"] == "match"

    d = check_artifact(path=p, baseline_entries={"k_pdl.ptx": {"norm": "deadbeef", "bag": bag}}, baseline_name="lock.json")
    assert d["ok"] is False and d["baseline_status"] == "drift"
    assert any(f["rule_id"] == "SLK-BASELINE-DRIFT" for f in d["findings"])

    miss = check_artifact(path=p, baseline_entries={}, baseline_name="lock.json")
    assert miss["ok"] is False and miss["baseline_status"] == "missing"

    # Rule filter keeps only requested IDs
    filtered = check_artifact(
        path=p,
        baseline_entries={},
        baseline_name="lock.json",
        rules=["SLK-PDL-001"],
    )
    assert filtered["ok"] is True and filtered["findings"] == []

    # Invalid inputs fail loudly
    with pytest.raises(ValueError, match="exactly one"):
        check_artifact()
    with pytest.raises(ValueError, match="exactly one"):
        check_artifact(path=p, ptx_text=_CLEAN_PDL_PTX)
    with pytest.raises(ValueError, match="unknown rule ID"):
        check_artifact(ptx_text=_CLEAN_PDL_PTX, rules=["SLK-NOPE-999"])
    with pytest.raises(FileNotFoundError):
        check_artifact(path=tmp_path / "missing.ptx")

    # Empty PTX with both pdl_entry_wait and pdl_expected reports BOTH errors
    emp = check_artifact(ptx_text=_EMPTY_PTX, pdl_entry_wait=True, pdl_expected=True)
    assert emp["ok"] is False
    rids = {f["rule_id"] for f in emp["findings"]}
    assert {"SLK-PDL-001", "SLK-ISA-001"} <= rids


def test_is_binary_object_magic_bytes(tmp_path: Path):
    elf = tmp_path / "mystery.bin"
    elf.write_bytes(b"\x7fELF\x02\x01\x01\x00")
    assert is_binary_object(elf) is True

    fat = tmp_path / "fat.bin"
    fat.write_bytes(b"\x50\xed\x55\xba\x01\x00\x00\x00")
    assert is_binary_object(fat) is True

    txt = tmp_path / "notes.txt"
    txt.write_text("hello", encoding="utf-8")
    assert is_binary_object(txt) is False

    so = tmp_path / "kernel.so"
    so.write_bytes(b"")
    assert is_binary_object(so) is True


def test_generalized_to_sarif_supports_custom_non_ptx_rules():
    @dataclass(frozen=True)
    class _CustomRule:
        rule_id: str
        title: str
        summary: str
        default_severity: str
        category: str
        fix: str
        tags: tuple[str, ...] = ("python", "stream")
        help_uri: str = "https://ologan.com/docs/lint/SLK-PY-010"

    custom = _CustomRule(
        rule_id="SLK-PY-010",
        title="Stream-zero collapse",
        summary="Avoid `stream or 0`.",
        default_severity="error",
        category="streams",
        fix="Use `resolve_stream(stream)`.",
    )
    findings = [
        {
            "rule_id": "SLK-PY-010",
            "severity": "error",
            "function": "launch_fn",
            "line": "s = stream or 0",
            "line_number": 42,
            "column": 9,
            "message": "stream or 0 collapses ambient None to stream 0",
            "fix": custom.fix,
            "source_file": "my_kernel.py",
        },
        {
            "rule_id": "SLK-PY-999",
            "severity": "warning",
            "function": "helper",
            "line": "x.dtype.name",
            "line_number": 7,
            "message": "direct .dtype.name access",
            "fix": "use dtype_name(x)",
            "source_file": "my_kernel.py",
        },
    ]
    dict_rule = {
        "id": "SLK-PY-999",
        "name": "SLK-PY-999",
        "shortDescription": {"text": "Direct .dtype.name"},
        "fullDescription": {"text": "Use dtype_name(x)."},
        "help": {"text": "Fix: use dtype_name(x)."},
        "defaultConfiguration": {"level": "warning"},
        "properties": {"category": "interop", "defaultSeverity": "warning", "tags": ["python", "interop"]},
    }

    log = to_sarif(
        findings,
        tool_name="sleek-lint",
        tool_version="0.3.0",
        rules=[custom],
        extra_rules={"SLK-PY-999": dict_rule},
        default_tags=["python", "lint"],
        default_uri="inline.py",
    )
    driver = log["runs"][0]["tool"]["driver"]
    assert driver["name"] == "sleek-lint"
    assert driver["version"] == "0.3.0"
    assert len(driver["rules"]) == 2
    r0 = driver["rules"][0]
    assert r0["id"] == "SLK-PY-010"
    assert r0["properties"]["tags"] == ["python", "stream"]
    assert r0["helpUri"] == "https://ologan.com/docs/lint/SLK-PY-010"
    assert "Hardware contract:" not in r0["help"]["text"]
    assert "Fix: Use `resolve_stream(stream)`." in r0["help"]["text"]
    assert driver["rules"][1]["id"] == "SLK-PY-999"

    res0 = log["runs"][0]["results"][0]
    assert res0["locations"][0]["physicalLocation"]["region"]["startColumn"] == 9
    assert res0["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] == "my_kernel.py"

    # Empty findings preserves default_uri handling & sleek-ptx defaults remain intact
    empty_ptx_log = to_sarif([])
    assert empty_ptx_log["runs"][0]["tool"]["driver"]["name"] == "sleek-ptx"
    assert len(empty_ptx_log["runs"][0]["tool"]["driver"]["rules"]) == len(sleek_ptx.list_rules())


def _ptx_with_body(target: str, body: str) -> str:
    return f".version 9.5\n.target {target}\n.address_size 64\n.visible .entry k(.param .u64 p0)\n{{\n{body}\n    ret;\n}}\n"


@pytest.mark.parametrize(
    "declared,requested,body,block_scaled,expected",
    [
        # Plain tcgen05 collapses down to portable sm_100f
        ("sm_100a", None, "    tcgen05.mma.cta_group::1.kind::f16 [%r1], %rd1, %rd2, %r2, %p1;", None, "sm_100f"),
        ("sm_103a", "sm_103f", "    tcgen05.mma.cta_group::1.kind::f16 [%r1], %rd1, %rd2, %r2, %p1;", None, "sm_100f"),
        # Block-scaled tcgen05 MUST preserve sm_103f -> sm_103a (and sm_107f/sm_110f -> a)
        (
            "sm_103f",
            None,
            "    tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%r1], %rd1, %rd2, %r2, [%r3], [%r4], %p1;",
            None,
            "sm_103a",
        ),
        (
            "sm_100f",
            "sm_103f",
            "    tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.block32 [%r1], %rd1, %rd2, %r2, [%r3], [%r4], %p1;",
            None,
            "sm_103a",
        ),
        ("sm_103f", "sm_103f", "    mov.u32 %r1, 0;", True, "sm_103a"),
        ("sm_107f", None, "    mov.u32 %r1, 0;", True, "sm_107a"),
        ("sm_110f", None, "    mov.u32 %r1, 0;", True, "sm_110a"),
        # Portable block16/block32 on sm_100f stays portable sm_100f
        (
            "sm_100a",
            "sm_100f",
            "    tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%r1], %rd1, %rd2, %r2, [%r3], [%r4], %p1;",
            None,
            "sm_100f",
        ),
        # Arch-specific scale_vec:: without .block16/.block32 needs `a` suffix
        (
            "sm_100f",
            None,
            "    tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X [%r1], %rd1, %rd2, %r2, [%r3], [%r4], %p1;",
            None,
            "sm_100a",
        ),
        # kind::i8 -> sm_100a (or sm_110a on Thor), NOT sm_103a
        ("sm_103a", None, "    tcgen05.mma.cta_group::1.kind::i8 [%r1], %rd1, %rd2, %r2, %p1;", None, "sm_100a"),
        ("sm_110f", None, "    tcgen05.mma.cta_group::1.kind::i8 [%r1], %rd1, %rd2, %r2, %p1;", None, "sm_110a"),
        # tcgen05.ld.red -> sm_103f+
        ("sm_103a", None, "    tcgen05.ld.red.sync.aligned.32x32b.x2.max.f32 %f1, [%r1];", None, "sm_103f"),
        ("sm_107a", None, "    tcgen05.ld.red.sync.aligned.32x32b.x2.max.f32 %f1, [%r1];", None, "sm_107f"),
        # cvt.rs.* -> arch-specific (incl. cvt.rs.satfinite.e2m1x4)
        ("sm_100f", None, "    cvt.rs.bf16x2.f32 %r1, %f1, %f2, %r2;", None, "sm_100a"),
        ("sm_103f", None, "    cvt.rs.bf16x2.f32 %r1, %f1, %f2, %r2;", None, "sm_103a"),
        ("sm_100f", None, "    cvt.rs.satfinite.e2m1x4.f32 %r1, %f1, %f2, %f3, %f4, %r2;", None, "sm_100a"),
        # Orthogonal composition: ld.red (>= sm_103) + arch-specific ops -> sm_103a even with sm_100a/None hint
        (
            "sm_100a",
            None,
            "    tcgen05.ld.red.sync.aligned.32x32b.x2.max.f32 %f1, [%r1];\n    cvt.rs.bf16x2.f32 %r1, %f1, %f2, %r2;",
            None,
            "sm_103a",
        ),
        (
            "sm_100a",
            None,
            "    tcgen05.ld.red.sync.aligned.32x32b.x2.max.f32 %f1, [%r1];\n"
            "    tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X [%r1], %rd1, %rd2, %r2, [%r3], [%r4], %p1;",
            None,
            "sm_103a",
        ),
        (
            "sm_100a",
            None,
            "    trace.mark 1;\n    cvt.rs.bf16x2.f32 %r1, %f1, %f2, %r2;",
            None,
            "sm_107a",
        ),
        # trace.mark -> sm_107f (Vera Rubin)
        ("sm_107a", None, "    trace.mark 1;", None, "sm_107f"),
        # Consumer Blackwell preserves sm_120a / sm_121a
        ("sm_120a", None, "    mma.sync.aligned.m16n8k64.row.col.f32.e2m1.e2m1.f32.block_scale %r1, %r2, %r3, %r4;", None, "sm_120a"),
        ("sm_121a", None, "    ld.global.f32 %f0, [%rd0];", None, "sm_121a"),
        # Comments mentioning privileged opcodes MUST be ignored
        ("sm_100a", None, "    // tcgen05.mma.kind::i8 cvt.rs.bf16x2 trace.mark block_scale\n    mov.u32 %r1, 0;", None, "sm_100f"),
    ],
)
def test_min_target_for_ptx_classification(declared, requested, body, block_scaled, expected):
    ptx = _ptx_with_body(declared, body)
    assert min_target_for_ptx(ptx, requested_target=requested, block_scaled=block_scaled) == expected


def test_classify_ptx_target_metadata_and_validation():
    ptx = _ptx_with_body(
        "sm_103f",
        "    tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%r1], %rd1, %rd2, %r2, [%r3], [%r4], %p1;",
    )
    info = classify_ptx_target(ptx)
    assert info["min_target"] == "sm_103a"
    assert info["declared_target"] == "sm_103f"
    assert info["arch_specific"] is True
    assert "tcgen05_block_scale" in info["features"]
    with pytest.raises(ValueError, match="invalid SM target"):
        min_target_for_ptx(ptx, requested_target="hopper")


def test_parse_target_target_edge_cases_and_pdl_fail_closed():
    from sleek_ptx._isa import parse_target
    from sleek_ptx.fence_lint import pdl_lint_text

    # Block comments containing .target must not mislead parse_target / SLK-ISA-001
    commented = "/*\n.target sm_120a\n*/\n.version 9.5\n.target sm_100f\n.visible .entry k() { ret; }\n"
    assert parse_target(commented) == ("sm_100f", 100, "f")

    # tcgen05.ld.red + kind::i8 never downgrades min_sm from 103 to 100
    ld_red_i8 = _ptx_with_body(
        "sm_103a",
        "    tcgen05.ld.red.sync.aligned.32x32b.x2.max.f32 %f1, [%r1];\n"
        "    tcgen05.mma.cta_group::1.kind::i8 [%r1], %rd1, %rd2, %r2, %p1;",
    )
    assert min_target_for_ptx(ld_red_i8) == "sm_103a"

    # Bare requested_target='sm_103' with block_scaled=True resolves to sm_103a
    assert min_target_for_ptx("", requested_target="sm_103", block_scaled=True) == "sm_103a"

    # Plain .target sm_120f stays portable sm_120f
    plain_120f = _ptx_with_body("sm_120f", "    ld.global.f32 %f0, [%rd0];")
    assert min_target_for_ptx(plain_120f) == "sm_120f"

    # pdl_lint_text fails closed on mixed active + inactive .entry functions
    ok_pdl = (
        ".version 8.8\n.target sm_100f\n.visible .entry k_ok(.param .u64 p0) {\n"
        "    .reg .u64 %rd0; .reg .f32 %f0;\n"
        "    ld.param.u64 %rd0, [p0];\n"
        "    griddepcontrol.wait;\n"
        "    ld.global.f32 %f0, [%rd0];\n"
        "    st.global.f32 [%rd0], %f0;\n"
        "    griddepcontrol.launch_dependents;\n"
        "    ret;\n}\n"
    )
    inactive_entry = ".visible .entry k_bad(.param .u64 p0) { ret; }\n"
    rep_mixed = pdl_lint_text(ok_pdl + inactive_entry)
    assert rep_mixed["verdict"] == "fail"
    assert rep_mixed["entry_wait_ok"] is False
    assert rep_mixed["inactive_entries"] == ["k_bad"]

    # Inactive helper .func does not invalidate a valid PDL .entry
    inactive_func = ".func helper() { ret; }\n"
    rep_helper = pdl_lint_text(ok_pdl + inactive_func)
    assert rep_helper["verdict"] == "pass"
    assert rep_helper["entry_wait_ok"] is True

    # SLK-PDL-003 drain violation flips pdl_lint_text verdict to fail
    drain_bad = (
        ".version 8.8\n.target sm_100f\n.visible .entry k_drain(.param .u64 p0) {\n"
        "    .reg .u64 %rd0; .reg .f32 %f0;\n"
        "    ld.param.u64 %rd0, [p0];\n"
        "    griddepcontrol.wait;\n"
        "    ld.global.f32 %f0, [%rd0];\n"
        "    griddepcontrol.launch_dependents;\n"
        "    st.global.f32 [%rd0], %f0;\n"
        "    ret;\n}\n"
    )
    rep_drain = pdl_lint_text(drain_bad)
    assert rep_drain["verdict"] == "fail"
    assert rep_drain["drain_violations"]


def test_check_artifact_mixed_pdl_and_cross_block_pdl_002(tmp_path: Path):
    import json
    import subprocess
    import sys

    from sleek_ptx.fence_lint import pdl_lint_text

    ok_pdl = (
        ".version 8.8\n.target sm_100f\n.visible .entry k_ok(.param .u64 p0) {\n"
        "    .reg .u64 %rd0; .reg .f32 %f0;\n"
        "    ld.param.u64 %rd0, [p0];\n"
        "    griddepcontrol.wait;\n"
        "    ld.global.f32 %f0, [%rd0];\n"
        "    st.global.f32 [%rd0], %f0;\n"
        "    griddepcontrol.launch_dependents;\n"
        "    ret;\n}\n"
    )
    mixed_ptx = ok_pdl + ".visible .entry k_no_pdl(.param .u64 p0) { ret; }\n"
    rep = sleek_ptx.check_artifact(ptx_text=mixed_ptx)
    assert rep["ok"] is False
    assert rep["verdict"] == "FAIL"
    assert rep["lint_verdict"] == "fail"
    assert rep["pdl_verdict"] == "fail"
    assert rep["errors"] >= 1
    assert any(f["rule_id"] == "SLK-PDL-001" and f["function"] == "k_no_pdl" for f in rep["findings"])

    p_mixed = tmp_path / "mixed.ptx"
    p_mixed.write_text(mixed_ptx, encoding="utf-8")
    r_json = subprocess.run(
        [sys.executable, "-m", "sleek_ptx", "check", str(p_mixed), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_json.returncode == 1
    doc = json.loads(r_json.stdout)
    assert doc["ok"] is False and doc["files"][0]["errors"] >= 1

    r_sarif = subprocess.run(
        [sys.executable, "-m", "sleek_ptx", "check", str(p_mixed), "--sarif"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_sarif.returncode == 1
    sarif_doc = json.loads(r_sarif.stdout)
    assert len(sarif_doc["runs"][0]["results"]) >= 1

    # Cross-block SLK-PDL-002: launch_dependents -> bra L1 -> wait
    xblock_bad = (
        ".version 8.8\n.target sm_100f\n.visible .entry k_xb(.param .u64 p0) {\n"
        "    .reg .u64 %rd0; .reg .f32 %f0;\n"
        "    ld.param.u64 %rd0, [p0];\n"
        "    griddepcontrol.wait;\n"
        "    ld.global.f32 %f0, [%rd0];\n"
        "    st.global.f32 [%rd0], %f0;\n"
        "    griddepcontrol.launch_dependents;\n"
        "    bra L1;\n"
        "L1:\n"
        "    griddepcontrol.wait;\n"
        "    ret;\n}\n"
    )
    xb_rep = pdl_lint_text(xblock_bad)
    assert xb_rep["verdict"] == "fail"
    assert xb_rep["entry_wait_ok"] is False
    assert any("after griddepcontrol.launch_dependents" in v["reason"] for v in xb_rep["violations"])

    # Valid wait-before-launch loop must remain PASS
    loop_ok = (
        ".version 8.8\n.target sm_100f\n.visible .entry k_loop(.param .u64 p0, .param .u32 n) {\n"
        "    .reg .u64 %rd0; .reg .u32 %r0; .reg .f32 %f0; .reg .pred %p0;\n"
        "    ld.param.u64 %rd0, [p0];\n"
        "    ld.param.u32 %r0, [n];\n"
        "    griddepcontrol.wait;\n"
        "L_LOOP:\n"
        "    ld.global.f32 %f0, [%rd0];\n"
        "    st.global.f32 [%rd0], %f0;\n"
        "    sub.u32 %r0, %r0, 1;\n"
        "    setp.gt.u32 %p0, %r0, 0;\n"
        "    @%p0 bra L_LOOP;\n"
        "    griddepcontrol.launch_dependents;\n"
        "    ret;\n}\n"
    )
    lp_rep = pdl_lint_text(loop_ok)
    assert lp_rep["verdict"] == "pass" and lp_rep["entry_wait_ok"] is True
