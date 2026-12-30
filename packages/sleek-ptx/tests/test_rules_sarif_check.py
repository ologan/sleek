# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for sleek-ptx structured Rule catalog, diagnostics(), OASIS SARIF 2.1.0, and CLI check/rules/lint."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import sleek_ptx
from sleek_ptx import (
    RULES,
    Rule,
    diagnostics,
    get_rule,
    lint_text,
    list_rules,
    to_sarif,
    verdict,
)

DATA = Path(__file__).parent / "data"
TWO = DATA / "bulk_two_phase.ptx"
RING = DATA / "bulk_ring.ptx"

EXPECTED_RULE_IDS = [
    "SLK-FENCE-001",
    "SLK-FENCE-002",
    "SLK-FENCE-003",
    "SLK-FENCE-004",
    "SLK-COUNT-001",
    "SLK-COUNT-002",
    "SLK-TCGEN05-001",
    "SLK-TCGEN05-002",
    "SLK-TCGEN05-003",
    "SLK-TCGEN05-004",
    "SLK-TCGEN05-005",
    "SLK-TCGEN05-006",
    "SLK-PDL-001",
    "SLK-PDL-002",
    "SLK-SPILL-001",
    "SLK-TCGEN05-007",
    "SLK-FENCE-005",
    "SLK-TCGEN05-008",
    "SLK-TCGEN05-009",
    "SLK-MBAR-001",
    "SLK-FENCE-006",
    "SLK-BAR-001",
    "SLK-ISA-001",
    "SLK-PDL-003",
    "SLK-AGENT-001",
    "SLK-AGENT-002",
    "SLK-BAR-002",
]


def run_cli(*args: str, env=None):
    return subprocess.run([sys.executable, "-m", "sleek_ptx", *args], capture_output=True, text=True, env=env)


def _assert_valid_sarif_210(doc: dict) -> None:
    """Validate OASIS SARIF 2.1.0 required top-level, driver, rule, and result structure."""
    assert doc["$schema"] == "https://json.schemastore.org/sarif-2.1.0.json"
    assert doc["version"] == "2.1.0"
    assert isinstance(doc["runs"], list) and len(doc["runs"]) == 1
    run0 = doc["runs"][0]
    driver = run0["tool"]["driver"]
    assert driver["name"] == "sleek-ptx"
    assert driver["version"]
    assert driver["informationUri"].startswith("https://")
    assert isinstance(driver["rules"], list) and len(driver["rules"]) >= 1
    rule_ids = {r["id"] for r in driver["rules"]}
    for r in driver["rules"]:
        assert r["id"] and r["shortDescription"]["text"]
        assert r["defaultConfiguration"]["level"] in ("none", "note", "warning", "error")
    assert isinstance(run0["results"], list)
    for res in run0["results"]:
        assert res["ruleId"] in rule_ids
        assert res["level"] in ("none", "note", "warning", "error")
        assert isinstance(res["message"]["text"], str) and res["message"]["text"]
        assert isinstance(res["locations"], list) and len(res["locations"]) >= 1
        loc0 = res["locations"][0]
        assert "physicalLocation" in loc0
        phys = loc0["physicalLocation"]
        assert phys["artifactLocation"]["uri"]
        if "region" in phys:
            assert isinstance(phys["region"]["startLine"], int) and phys["region"]["startLine"] >= 1


def test_rule_catalog_completeness_and_lookup():
    rules = list_rules()
    assert [r.rule_id for r in rules] == EXPECTED_RULE_IDS
    assert set(RULES.keys()) == set(EXPECTED_RULE_IDS)
    for r in rules:
        assert isinstance(r, Rule)
        assert r.id == r.rule_id
        assert r.default_severity in ("error", "advice")
        assert r.category in ("fence", "counts", "tcgen05", "pdl", "spill", "isa", "agent")
        assert r.title and r.summary and r.hardware_contract and r.fix
        assert r.failing_ptx.strip() and r.fixed_ptx.strip()
        assert get_rule(r.rule_id) == r
        assert get_rule(r.rule_id.lower()) == r
    assert len(list_rules(category="tcgen05")) == 9
    assert len(list_rules(category="fence")) == 6
    assert len(list_rules(category="counts")) == 5
    assert len(list_rules(category="pdl")) == 3
    assert len(list_rules(category="isa")) == 1
    assert len(list_rules(category="agent")) == 2
    with pytest.raises(KeyError):
        get_rule("SLK-DOES-NOT-EXIST")


@pytest.mark.parametrize("rule_id", [rid for rid in EXPECTED_RULE_IDS if rid != "SLK-SPILL-001"])
def test_every_ptx_rule_failing_and_fixed_examples_self_verify(rule_id: str):
    """Every PTX rule's failing_ptx must fire that exact rule_id, and its fixed_ptx must clear it."""
    rule = get_rule(rule_id)
    req_pdl = rule.category == "pdl"
    use_anti = rule.category == "agent"

    bad_reps = lint_text(rule.failing_ptx)
    bad_diags = diagnostics(
        bad_reps,
        require_pdl_entry_wait=req_pdl,
        include_pdl_active=req_pdl,
        anti_hack=use_anti,
        source_file="bad.ptx",
    )
    fired_ids = [d["rule_id"] for d in bad_diags]
    assert rule_id in fired_ids, f"{rule_id} failing_ptx fired {fired_ids}: {bad_diags}"
    for d in bad_diags:
        assert d["rule_id"] in RULES
        assert d["severity"] in ("error", "advice")
        assert d["function"]
        assert d["message"] and d["fix"]
        assert isinstance(d["line_number"], int) and d["line_number"] >= 1

    good_reps = lint_text(rule.fixed_ptx)
    good_diags = diagnostics(
        good_reps,
        require_pdl_entry_wait=req_pdl,
        include_pdl_active=req_pdl,
        strict=True,
        anti_hack=use_anti,
        source_file="good.ptx",
    )
    assert good_diags == [], f"{rule_id} fixed_ptx unexpectedly produced diagnostics: {good_diags}"
    assert verdict(good_reps, require_pdl_entry_wait=req_pdl, strict=True, anti_hack=use_anti) in ("pass", "vacuous")


def test_diagnostics_exact_1based_line_numbers_with_multiline_block_comments():
    ptx = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        /*
         * multi-line comment
         * must not shift line numbers
         */
        .visible .entry k_lines(.param .u64 p0)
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
            bar.warp.sync 0xffffffff;
            mbarrier.arrive.shared::cta.b64 %rd3, [%r2];
            ret;
        }
    """)
    expected_line = next(
        idx for idx, ln in enumerate(ptx.splitlines(), start=1) if "mbarrier.arrive.shared::cta.b64" in ln
    )
    reps = lint_text(ptx)
    diags = diagnostics(reps, source_file="k_lines.ptx")
    assert len(diags) == 1
    assert diags[0]["rule_id"] == "SLK-FENCE-001"
    assert diags[0]["line_number"] == expected_line
    assert diags[0]["source_file"] == "k_lines.ptx"


def test_pdl_exact_line_attribution_with_multiple_waits_reads_and_stores():
    """SLK-PDL-001/002/003 attach to the exact offending instruction when identical PTX lines repeat."""
    # 1. SLK-PDL-002: two identical `griddepcontrol.wait;` lines (valid entry wait vs offending post-launch wait).
    ptx_pdl002 = textwrap.dedent("""\
        .version 8.8
        .target sm_100f
        .visible .entry k_multi_wait(.param .u64 p0)
        {
            .reg .u64 %rd0;
            .reg .f32 %f0;
            ld.param.u64 %rd0, [p0];
            griddepcontrol.wait;
            ld.global.f32 %f0, [%rd0];
            st.global.f32 [%rd0], %f0;
            griddepcontrol.launch_dependents;
            bra L_after;
        L_after:
            griddepcontrol.wait;
            ret;
        }
    """)
    wait_lines = [
        idx for idx, ln in enumerate(ptx_pdl002.splitlines(), start=1) if "griddepcontrol.wait;" in ln
    ]
    assert len(wait_lines) == 2 and wait_lines[0] < wait_lines[1]
    diags_002 = diagnostics(lint_text(ptx_pdl002), include_pdl_active=True, source_file="multi_wait.ptx")
    pdl002 = [d for d in diags_002 if d["rule_id"] == "SLK-PDL-002"]
    assert len(pdl002) == 1
    assert pdl002[0]["line_number"] == wait_lines[1], f"expected line {wait_lines[1]}, got {pdl002[0]}"
    assert pdl002[0]["line_number"] != wait_lines[0]

    # 2. SLK-PDL-001: two identical `ld.global.f32 %f0, [%rd0];` lines (waited branch vs unwaited branch).
    ptx_pdl001 = textwrap.dedent("""\
        .version 8.8
        .target sm_100f
        .visible .entry k_multi_read(.param .u64 p0, .param .u32 flag)
        {
            .reg .u64 %rd0;
            .reg .u32 %r0;
            .reg .f32 %f0;
            .reg .pred %p0;
            ld.param.u64 %rd0, [p0];
            ld.param.u32 %r0, [flag];
            setp.ne.u32 %p0, %r0, 0;
            @%p0 bra L_unwaited;
            griddepcontrol.wait;
            ld.global.f32 %f0, [%rd0];
            bra L_done;
        L_unwaited:
            ld.global.f32 %f0, [%rd0];
        L_done:
            st.global.f32 [%rd0], %f0;
            griddepcontrol.launch_dependents;
            ret;
        }
    """)
    read_lines = [
        idx for idx, ln in enumerate(ptx_pdl001.splitlines(), start=1) if "ld.global.f32 %f0, [%rd0];" in ln
    ]
    assert len(read_lines) == 2 and read_lines[0] < read_lines[1]
    diags_001 = diagnostics(lint_text(ptx_pdl001), include_pdl_active=True, source_file="multi_read.ptx")
    pdl001 = [d for d in diags_001 if d["rule_id"] == "SLK-PDL-001"]
    assert len(pdl001) == 1
    assert pdl001[0]["line_number"] == read_lines[1], f"expected line {read_lines[1]}, got {pdl001[0]}"
    assert pdl001[0]["line_number"] != read_lines[0]

    # 3. SLK-PDL-003: two identical `st.global.f32 [%rd0], %f0;` lines (pre-launch vs offending post-launch store).
    ptx_pdl003 = textwrap.dedent("""\
        .version 8.8
        .target sm_100f
        .visible .entry k_multi_store(.param .u64 p0)
        {
            .reg .u64 %rd0;
            .reg .f32 %f0;
            ld.param.u64 %rd0, [p0];
            griddepcontrol.wait;
            ld.global.f32 %f0, [%rd0];
            st.global.f32 [%rd0], %f0;
            griddepcontrol.launch_dependents;
            st.global.f32 [%rd0], %f0;
            ret;
        }
    """)
    store_lines = [
        idx for idx, ln in enumerate(ptx_pdl003.splitlines(), start=1) if "st.global.f32 [%rd0], %f0;" in ln
    ]
    assert len(store_lines) == 2 and store_lines[0] < store_lines[1]
    diags_003 = diagnostics(lint_text(ptx_pdl003), include_pdl_active=True, source_file="multi_store.ptx")
    pdl003 = [d for d in diags_003 if d["rule_id"] == "SLK-PDL-003"]
    assert len(pdl003) == 1
    assert pdl003[0]["line_number"] == store_lines[1], f"expected line {store_lines[1]}, got {pdl003[0]}"
    assert pdl003[0]["line_number"] != store_lines[0]


def test_advice_vs_strict_and_ci_mode_tcgen05_t5():
    # 1. SLK-FENCE-002 (missing bar.warp.sync) is advice by default, error under strict=True
    r_ws = get_rule("SLK-FENCE-002")
    reps_ws = lint_text(r_ws.failing_ptx)
    assert verdict(reps_ws, strict=False) == "pass"
    d_default = diagnostics(reps_ws, strict=False)
    assert len(d_default) == 1 and d_default[0]["rule_id"] == "SLK-FENCE-002" and d_default[0]["severity"] == "advice"

    assert verdict(reps_ws, strict=True) == "fail"
    d_strict = diagnostics(reps_ws, strict=True)
    assert len(d_strict) == 1 and d_strict[0]["severity"] == "error"

    # 2. SLK-TCGEN05-005 (wait::ld): BOTH missing and order subkinds default to advice (PASS)
    #    in default & ci mode and escalate to error (FAIL) under strict=True (FA4 sm_100a contract!).
    #    SLK-TCGEN05-006 (wait::st) ALWAYS stays error (FAIL).
    r_t5 = get_rule("SLK-TCGEN05-005")
    assert r_t5.default_severity == "advice"
    reps_missing = lint_text(r_t5.failing_ptx)
    assert verdict(reps_missing) == "pass"
    assert verdict(reps_missing, severity_mode="ci", strict=False) == "pass"
    assert verdict(reps_missing, strict=True) == "fail"
    assert verdict(reps_missing, severity_mode="ci", strict=True) == "fail"
    d_miss_ci = diagnostics(reps_missing, severity_mode="ci", strict=False)
    assert len(d_miss_ci) == 1 and d_miss_ci[0]["rule_id"] == "SLK-TCGEN05-005" and d_miss_ci[0]["severity"] == "advice"

    order_ptx = r_t5.fixed_ptx.replace("    tcgen05.wait::ld.sync.aligned;\n", "").replace(
        "    mbarrier.arrive.shared::cta.b64 %rd5, [%r13];",
        "    mbarrier.arrive.shared::cta.b64 %rd5, [%r13];\n    tcgen05.wait::ld.sync.aligned;",
    )
    reps_order = lint_text(order_ptx)
    assert verdict(reps_order) == "pass"
    assert verdict(reps_order, severity_mode="ci", strict=False) == "pass"
    assert verdict(reps_order, strict=True) == "fail"
    assert verdict(reps_order, severity_mode="ci", strict=True) == "fail"
    d_ci = diagnostics(reps_order, severity_mode="ci", strict=False)
    assert any(d["rule_id"] == "SLK-TCGEN05-005" and d["severity"] == "advice" for d in d_ci)

    # SLK-TCGEN05-006 (wait::st) MUST remain hard error in default & ci modes
    r_t6 = get_rule("SLK-TCGEN05-006")
    assert r_t6.default_severity == "error"
    reps_st_bad = lint_text(r_t6.failing_ptx)
    assert verdict(reps_st_bad) == "fail"
    assert verdict(reps_st_bad, severity_mode="ci", strict=False) == "fail"


def test_to_sarif_schema_valid_for_empty_and_populated_findings():
    empty_doc = to_sarif([])
    _assert_valid_sarif_210(empty_doc)
    assert empty_doc["runs"][0]["results"] == []
    assert len(empty_doc["runs"][0]["tool"]["driver"]["rules"]) == len(EXPECTED_RULE_IDS)

    r_f1 = get_rule("SLK-FENCE-001")
    r_f2 = get_rule("SLK-FENCE-002")
    diags = diagnostics(lint_text(r_f1.failing_ptx), source_file="bad_fence.ptx")
    diags += diagnostics(lint_text(r_f2.failing_ptx), source_file="no_ws.ptx")
    doc = to_sarif(diags, tool_version=sleek_ptx.__version__)
    _assert_valid_sarif_210(doc)
    results = doc["runs"][0]["results"]
    assert len(results) == 2
    assert results[0]["ruleId"] == "SLK-FENCE-001" and results[0]["level"] == "error"
    assert results[0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] == "bad_fence.ptx"
    assert results[1]["ruleId"] == "SLK-FENCE-002" and results[1]["level"] == "warning"


def test_cli_rules_human_and_json():
    r = run_cli("rules")
    assert r.returncode == 0
    for rid in EXPECTED_RULE_IDS:
        assert rid in r.stdout
    assert "contract:" in r.stdout and "fix:" in r.stdout

    rj = run_cli("rules", "--json")
    assert rj.returncode == 0
    payload = json.loads(rj.stdout)
    assert payload["count"] == len(EXPECTED_RULE_IDS)
    assert [item["rule_id"] for item in payload["rules"]] == EXPECTED_RULE_IDS

    rcat = run_cli("rules", "--category", "pdl", "--json")
    assert rcat.returncode == 0
    p_cat = json.loads(rcat.stdout)
    assert [item["rule_id"] for item in p_cat["rules"]] == ["SLK-PDL-001", "SLK-PDL-002", "SLK-PDL-003"]


def test_cli_lint_sarif_strict_rules_and_fix_lines(tmp_path: Path):
    # Advice-only PTX (missing bar.warp.sync)
    ws_ptx = tmp_path / "no_ws.ptx"
    ws_ptx.write_text(get_rule("SLK-FENCE-002").failing_ptx, encoding="utf-8")

    r_adv = run_cli("lint", str(ws_ptx))
    assert r_adv.returncode == 0
    assert "[SLK-FENCE-002]" in r_adv.stdout and "(advice)" in r_adv.stdout and "fix:" in r_adv.stdout
    assert r_adv.stdout.splitlines()[-1] == f"[lint] {ws_ptx}: PASS"

    r_strict = run_cli("lint", "--strict", str(ws_ptx))
    assert r_strict.returncode == 1
    assert "[SLK-FENCE-002]" in r_strict.stdout and "(error)" in r_strict.stdout
    assert r_strict.stdout.splitlines()[-1] == f"[lint] {ws_ptx}: FAIL"

    # SARIF output on failing PTX
    bad_ptx = tmp_path / "bad_fence.ptx"
    bad_ptx.write_text(get_rule("SLK-FENCE-001").failing_ptx, encoding="utf-8")
    r_sarif = run_cli("lint", "--sarif", str(bad_ptx))
    assert r_sarif.returncode == 1
    doc = json.loads(r_sarif.stdout)
    _assert_valid_sarif_210(doc)
    assert doc["runs"][0]["results"][0]["ruleId"] == "SLK-FENCE-001"

    # --rules filter: selecting only SLK-COUNT-001 ignores SLK-FENCE-001
    r_filt = run_cli("lint", "--rules", "SLK-COUNT-001", str(bad_ptx))
    assert r_filt.returncode == 0

    # Unknown rule ID is usage error (exit 2)
    r_unk = run_cli("lint", "--rules", "SLK-BOGUS-999", str(bad_ptx))
    assert r_unk.returncode == 2 and "unknown rule ID" in r_unk.stderr


def test_cli_check_ptx_pdl_baseline_and_sarif(tmp_path: Path):
    lock = tmp_path / "lock.json"

    # 1. Clean PTX + --write-baseline passes and creates lockfile
    r1 = run_cli("check", str(TWO), str(RING), "--write-baseline", str(lock), "--json")
    assert r1.returncode == 0, r1.stderr
    j1 = json.loads(r1.stdout)
    assert j1["ok"] is True
    assert lock.is_file()
    lock_doc = json.loads(lock.read_text(encoding="utf-8"))
    assert set(lock_doc["entries"].keys()) == {TWO.name, RING.name}

    # 2. Re-checking against matching baseline passes
    r2 = run_cli("check", str(TWO), str(RING), "--baseline", str(lock))
    assert r2.returncode == 0
    assert "baseline=match" in r2.stdout

    # 3. Mutating a literal causes PTX fingerprint drift -> exit 1
    drifted = tmp_path / RING.name
    drifted.write_text(RING.read_text(encoding="utf-8").replace("[%r20], 4112;", "[%r20], 4096;"), encoding="utf-8")
    r3 = run_cli("check", str(drifted), "--baseline", str(lock), "--sarif")
    assert r3.returncode == 1
    sarif_drift = json.loads(r3.stdout)
    _assert_valid_sarif_210(sarif_drift)
    assert any(res["ruleId"] == "SLK-BASELINE-DRIFT" for res in sarif_drift["runs"][0]["results"])

    # 4. Missing baseline file -> exit 2
    r_nobase = run_cli("check", str(RING), "--baseline", str(tmp_path / "missing.json"))
    assert r_nobase.returncode == 2

    # 5. Active PDL violation caught automatically by check (even without --pdl-entry-wait)
    pdl_bad = tmp_path / "pdl_bad.ptx"
    pdl_bad.write_text(get_rule("SLK-PDL-002").failing_ptx, encoding="utf-8")
    r_pdl = run_cli("check", str(pdl_bad), "--json")
    assert r_pdl.returncode == 1
    jp = json.loads(r_pdl.stdout)
    assert any(f["rule_id"] == "SLK-PDL-002" for f in jp["findings"])


@pytest.mark.skipif(
    not all(shutil.which(t) for t in ("ptxas", "cuobjdump", "fatbinary")),
    reason="needs ptxas, cuobjdump, and fatbinary",
)
def test_cli_check_fatbin_extracts_ptx_and_detects_stack_spills(tmp_path: Path):
    # 1. Clean fatbin with embedded PTX + 0B stack passes check
    cubin = tmp_path / "ring.cubin"
    fat = tmp_path / "ring.fatbin"
    subprocess.run(["ptxas", "-arch=sm_120a", str(RING), "-o", str(cubin)], check=True)
    subprocess.run(
        [
            "fatbinary",
            f"--create={fat}",
            f"--image3=kind=elf,sm=120a,file={cubin}",
            f"--image3=kind=ptx,sm=120a,file={RING}",
        ],
        check=True,
    )
    r_ok = run_cli("check", str(fat), "--json")
    assert r_ok.returncode == 0, r_ok.stdout + r_ok.stderr
    j_ok = json.loads(r_ok.stdout)
    assert j_ok["ok"] is True
    f0 = j_ok["files"][0]
    assert f0["kind"] == "binary"
    assert f0["ptx_extracted"] is True
    assert f0["max_stack"] == 0
    assert f0["fence_lint"] == "pass"
    assert isinstance(f0["norm"], str) and len(f0["norm"]) == 16
    assert isinstance(f0["bag"], str) and len(f0["bag"]) == 16

    # 1b. Fatbin carrying unfenced PTX fails check with SLK-FENCE-001 via cuobjdump -ptx extraction
    bad_ring = tmp_path / "ring_nofence.ptx"
    bad_ring.write_text(RING.read_text(encoding="utf-8").replace("\tfence.proxy.async.shared::cta;\n", ""), encoding="utf-8")
    bad_cubin = tmp_path / "ring_nofence.cubin"
    bad_fat = tmp_path / "ring_nofence.fatbin"
    subprocess.run(["ptxas", "-arch=sm_120a", str(bad_ring), "-o", str(bad_cubin)], check=True)
    subprocess.run(
        [
            "fatbinary",
            f"--create={bad_fat}",
            f"--image3=kind=elf,sm=120a,file={bad_cubin}",
            f"--image3=kind=ptx,sm=120a,file={bad_ring}",
        ],
        check=True,
    )
    r_bad_fat = run_cli("check", str(bad_fat), "--json")
    assert r_bad_fat.returncode == 1
    j_bad_fat = json.loads(r_bad_fat.stdout)
    assert any(f["rule_id"] == "SLK-FENCE-001" for f in j_bad_fat["findings"])

    # 2. Binary with local-memory stack frame (STACK > 0) triggers SLK-SPILL-001
    spill_ptx = tmp_path / "spill.ptx"
    spill_ptx.write_text(
        textwrap.dedent("""\
            .version 8.8
            .target sm_120a
            .address_size 64
            .visible .entry k_force_spill(.param .u64 out_ptr, .param .u32 idx)
            {
                .local .align 4 .b8 buf[128];
                .reg .u64 %rd<4>;
                .reg .u32 %r<4>;
                ld.param.u64 %rd0, [out_ptr];
                ld.param.u32 %r0, [idx];
                mul.wide.u32 %rd1, %r0, 4;
                mov.u64 %rd2, buf;
                add.u64 %rd3, %rd2, %rd1;
                st.local.u32 [%rd3], %r0;
                ld.local.u32 %r1, [%rd3];
                st.global.u32 [%rd0], %r1;
                ret;
            }
        """),
        encoding="utf-8",
    )
    spill_cubin = tmp_path / "spill.cubin"
    subprocess.run(["ptxas", "-arch=sm_120a", str(spill_ptx), "-o", str(spill_cubin)], check=True)
    r_sp = run_cli("check", str(spill_cubin), "--max-stack", "0", "--json")
    assert r_sp.returncode == 1
    j_sp = json.loads(r_sp.stdout)
    assert any(f["rule_id"] == "SLK-SPILL-001" for f in j_sp["findings"])
    assert j_sp["files"][0]["max_stack"] > 0

    # Raising --max-stack above the frame size lets check pass
    stk = j_sp["files"][0]["max_stack"]
    r_allow = run_cli("check", str(spill_cubin), "--max-stack", str(stk))
    assert r_allow.returncode == 0

    # 3. Missing cuobjdump on PATH returns exit code 2 (not traceback)
    env = dict(os.environ, PATH=str(tmp_path))
    r_notool = run_cli("check", str(cubin), env=env)
    assert r_notool.returncode == 2 and "Traceback" not in r_notool.stderr

    # 4. PTX-only .fatbin (no device ELF) succeeds cleanly in `check` (P1-9)
    ptx_only_fat = tmp_path / "ptx_only.fatbin"
    subprocess.run(
        ["fatbinary", f"--create={ptx_only_fat}", f"--image3=kind=ptx,sm=120a,file={RING}"],
        check=True,
    )
    r_ptx_only = run_cli("check", str(ptx_only_fat), "--json")
    assert r_ptx_only.returncode == 0, r_ptx_only.stdout + r_ptx_only.stderr
    j_po = json.loads(r_ptx_only.stdout)
    assert j_po["ok"] is True
    assert j_po["files"][0]["ptx_extracted"] is True
    assert j_po["files"][0]["max_stack"] is None
    assert j_po["files"][0]["fence_lint"] == "pass"

    # 5. --write-baseline refuses when a binary yields no PTX fingerprint (cubin without PTX)
    no_ptx_lock = tmp_path / "no_ptx.lock.json"
    r_refuse = run_cli("check", str(cubin), "--write-baseline", str(no_ptx_lock))
    assert r_refuse.returncode == 2
    assert not no_ptx_lock.exists()


def test_sarif_uri_encoding_bool_line_static_drift_and_dedup():
    """Regression tests for P1-7: inline.ptx, RFC-3986 URIs, bool line_number, static drift rule, dedup."""
    r1 = get_rule("SLK-FENCE-001")
    findings = [
        {
            "rule_id": "SLK-FENCE-001",
            "severity": "error",
            "function": "k_inline",
            "line": "mbarrier.arrive.shared::cta.b64 %rd1, [%r2];",
            "line_number": True,  # bool must NOT be treated as int startLine=1
            "message": "fence.proxy.async missing",
            "fix": r1.fix,
            "source_file": None,
        },
        {
            "rule_id": "SLK-BASELINE-DRIFT",
            "severity": "error",
            "function": "k_secret",
            "line": None,
            "line_number": None,
            "message": "PTX fingerprint drift for /secret/path/k.ptx: expected aaaa got bbbb",
            "fix": "Refresh baseline.",
            "source_file": "my dir/kernel #1.ptx",
        },
    ]
    doc = to_sarif(findings, rules=[r1, r1])
    _assert_valid_sarif_210(doc)
    driver_rules = doc["runs"][0]["tool"]["driver"]["rules"]
    ids = [r["id"] for r in driver_rules]
    assert ids == ["SLK-FENCE-001", "SLK-BASELINE-DRIFT"]  # deduplicated
    drift_rule = driver_rules[1]
    assert "/secret/path/k.ptx" not in drift_rule["shortDescription"]["text"]
    assert "/secret/path/k.ptx" not in drift_rule["fullDescription"]["text"]
    assert "aaaa" not in drift_rule["fullDescription"]["text"]

    res0, res1 = doc["runs"][0]["results"]
    assert res0["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] == "inline.ptx"
    assert res1["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] == "my%20dir/kernel%20%231.ptx"

    # Also verify bool line_number with line=None emits NO region at all
    doc_bool = to_sarif([{
        "rule_id": "SLK-FENCE-001",
        "severity": "error",
        "function": "k_bool",
        "line": None,
        "line_number": True,
        "message": "fence missing",
        "fix": r1.fix,
        "source_file": None,
    }])
    assert "region" not in doc_bool["runs"][0]["results"][0]["locations"][0]["physicalLocation"]


def test_lint_active_pdl_empty_pdl_comments_and_missing_prefix(tmp_path: Path):
    """Regression tests for P1-8, P1-9, and P2 in fence_lint and __main__."""
    from sleek_ptx.__main__ import _strip_cuobjdump_ptx_banners
    from sleek_ptx.fence_lint import _strip_comments_preserve_lines

    # P1-8: `sleek-ptx lint` catches active PDL violations even without --pdl-entry-wait
    for rid in ("SLK-PDL-001", "SLK-PDL-002"):
        p = tmp_path / f"{rid.lower()}.ptx"
        p.write_text(get_rule(rid).failing_ptx, encoding="utf-8")
        r = run_cli("lint", str(p), "--json")
        assert r.returncode == 1, f"{rid}: {r.stdout} {r.stderr}"
        row = json.loads(r.stdout)
        assert row["verdict"] == "fail"
        assert any(d["rule_id"] == rid for d in row["diagnostics"])
        assert row["missing"]

    # P1-9: empty/comment-only PTX fails --pdl-entry-wait in both `lint` and `check`
    empty_ptx = tmp_path / "empty.ptx"
    empty_ptx.write_text(".version 8.8\n.target sm_120a\n// no functions\n", encoding="utf-8")
    assert run_cli("lint", "--pdl-entry-wait", str(empty_ptx)).returncode == 1
    assert run_cli("check", "--pdl-entry-wait", str(empty_ptx)).returncode == 1

    # P1-9: --write-baseline refuses when a .ptx has no .entry fingerprint
    lock_empty = tmp_path / "empty_lock.json"
    r_wb = run_cli("check", str(empty_ptx), "--write-baseline", str(lock_empty))
    assert r_wb.returncode == 2
    assert not lock_empty.exists()

    # P1-9: duplicate basenames never silently fall back to single basename entry in baseline;
    # empty dict `{}` entry is treated as drift (is not None), not missing.
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    d1.mkdir()
    d2.mkdir()
    f1, f2 = d1 / "same.ptx", d2 / "same.ptx"
    f1.write_text(RING.read_text(encoding="utf-8"), encoding="utf-8")
    f2.write_text(TWO.read_text(encoding="utf-8"), encoding="utf-8")
    lock_dup = tmp_path / "dup.json"
    lock_dup.write_text(
        json.dumps({"schema": 1, "entries": {"same.ptx": {"norm": "deadbeef", "bag": "deadbeef"}}}),
        encoding="utf-8",
    )
    r_dup = run_cli("check", str(f1), str(f2), "--baseline", str(lock_dup), "--json")
    assert r_dup.returncode == 1
    j_dup = json.loads(r_dup.stdout)
    assert [x["baseline_status"] for x in j_dup["files"]] == ["missing", "missing"]

    lock_empty_entry = tmp_path / "empty_entry.json"
    lock_empty_entry.write_text(json.dumps({"schema": 1, "entries": {str(f1): {}}}), encoding="utf-8")
    r_ee = run_cli("check", str(f1), "--baseline", str(lock_empty_entry), "--json")
    assert r_ee.returncode == 1
    assert json.loads(r_ee.stdout)["files"][0]["baseline_status"] == "drift"

    # P1-9: tightened banner fallback rejects mid-line ".version" noise
    assert _strip_cuobjdump_ptx_banners("cuobjdump: file.version.cubin has no ptx\n") == ""
    assert ".entry k" in _strip_cuobjdump_ptx_banners(".version 8.8\n.entry k() { ret; }\n")

    # P2: `//` line comment takes precedence over `/*` while keeping line numbers exact
    tricky = "// start /* not a block\n.version 8.8\n/* real\nblock */\n.visible .entry k() {\n    ret;\n}\n"
    stripped = _strip_comments_preserve_lines(tricky)
    assert len(stripped.splitlines()) == len(tricky.splitlines())
    assert ".version 8.8" in stripped.splitlines()[1]
    assert ".visible .entry k()" in stripped.splitlines()[4]

    # P2: no duplicate "missing " prefix in `sleek-ptx lint` text output
    tc5_bad = tmp_path / "tc5_bad.ptx"
    tc5_bad.write_text(get_rule("SLK-TCGEN05-001").failing_ptx, encoding="utf-8")
    r_tc = run_cli("lint", str(tc5_bad))
    assert r_tc.returncode == 1
    assert "missing tcgen05.dealloc missing" not in r_tc.stdout
    assert "missing missing" not in r_tc.stdout
