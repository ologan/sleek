# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests: Blackwell sub-arch capabilities, sleek-ptx PDL lint, DSL pdl=True, and ParameterizedGraph PDL."""

import pytest

import sleek
import sleek_ptx
from sleek.dsl import BF16, dims, dt, f32, kernel, round_to
from sleek.dsl.arch import TARGETS, capability_matrix, describe_target, hardware_budget

# ---------------------------------------------------------------------------
# 1. Blackwell sub-arch capability matrix & sleek.explain(Target)
# ---------------------------------------------------------------------------


def test_r86_blackwell_capability_matrix_and_explain():
    mat = capability_matrix()
    assert set(mat.keys()) == {"sm_120a", "sm_121a", "sm_100f", "sm_100a", "sm_103f", "sm_103a"}

    # ptxas 13.5 verified: cvt.rs.bf16x2 ONLY on arch-specific sm_100a & sm_103a
    assert mat["sm_100a"]["has_cvt_rs_bf16"] is True
    assert mat["sm_103a"]["has_cvt_rs_bf16"] is True
    for tgt in ("sm_120a", "sm_121a", "sm_100f", "sm_103f"):
        assert mat[tgt]["has_cvt_rs_bf16"] is False, tgt

    # redux.sync.max.f32 on sm_100*/sm_103* only, NOT sm_120*/sm_121*
    for tgt in ("sm_100f", "sm_100a", "sm_103f", "sm_103a"):
        assert mat[tgt]["has_redux_f32"] is True, tgt
    for tgt in ("sm_120a", "sm_121a"):
        assert mat[tgt]["has_redux_f32"] is False, tgt

    # PDL + TMA reduce + block-scaled FP4 supported across all 6 Blackwell targets
    for tgt in mat:
        assert mat[tgt]["has_pdl"] is True, tgt
        assert mat[tgt]["has_tma_reduce_store"] is True, tgt
        assert mat[tgt]["has_block_scaled_fp4"] is True, tgt

    # sleek.explain(Target) surfaces capabilities cleanly
    txt_100a = sleek.explain(TARGETS["sm_100a"])
    assert "cvt.rs.bf16" in txt_100a and "PDL" in txt_100a and "TMA-reduce" in txt_100a
    txt_120a = describe_target("sm_120a")
    assert "PDL" in txt_120a and "cvt.rs.bf16" not in txt_120a
    b103 = hardware_budget("sm_103f")
    assert b103["has_ld_red_max"] is True and b103["mufu_ops_per_clk"] == 32


# ---------------------------------------------------------------------------
# 2. sleek-ptx PDL lint & griddepcontrol fingerprinting (positive + negative FAIL)
# ---------------------------------------------------------------------------


def test_r86_sleek_ptx_pdl_lint_pass_and_control_fail(tmp_path):
    good_ptx = """
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_good(.param .u64 p_in, .param .u64 p_out) {
    .reg .u64 %rd0, %rd1;
    .reg .f32 %f0;
    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out];
    griddepcontrol.wait;
    ld.global.f32 %f0, [%rd0];
    add.f32 %f0, %f0, 0f3F800000;
    st.global.f32 [%rd1], %f0;
    griddepcontrol.launch_dependents;
    ret;
}
"""
    rep_good = sleek_ptx.pdl_lint_text(good_ptx)
    assert rep_good["verdict"] == "pass", rep_good
    assert rep_good["wait_count"] == 1 and rep_good["launch_count"] == 1
    assert rep_good["entry_wait_ok"] is True and rep_good["violations"] == []

    # Fingerprint counts griddepcontrol class
    p_file = tmp_path / "good.ptx"
    p_file.write_text(good_ptx, encoding="utf-8")
    fp = sleek_ptx.fingerprint(str(p_file))
    assert fp["k_good"]["classes"]["griddepcontrol"] == 2

    # Negative control 1: global read BEFORE griddepcontrol.wait
    bad_read_first = """
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_bad_read(.param .u64 p_in, .param .u64 p_out) {
    .reg .u64 %rd0, %rd1;
    .reg .f32 %f0;
    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out];
    ld.global.f32 %f0, [%rd0];
    griddepcontrol.wait;
    st.global.f32 [%rd1], %f0;
    griddepcontrol.launch_dependents;
    ret;
}
"""
    rep_bad1 = sleek_ptx.pdl_lint_text(bad_read_first)
    assert rep_bad1["verdict"] == "fail", rep_bad1
    assert any("before first global memory read" in v["reason"] for v in rep_bad1["violations"])

    # Negative control 2: griddepcontrol.wait AFTER griddepcontrol.launch_dependents
    bad_order = """
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_bad_order(.param .u64 p_in, .param .u64 p_out) {
    .reg .u64 %rd0, %rd1;
    .reg .f32 %f0;
    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out];
    griddepcontrol.launch_dependents;
    griddepcontrol.wait;
    ld.global.f32 %f0, [%rd0];
    st.global.f32 [%rd1], %f0;
    ret;
}
"""
    rep_bad2 = sleek_ptx.pdl_lint_text(bad_order)
    assert rep_bad2["verdict"] == "fail", rep_bad2
    assert any("after griddepcontrol.launch_dependents" in v["reason"] for v in rep_bad2["violations"])


# ---------------------------------------------------------------------------
# 3. End-to-end DSL pins={"pdl": True} on map & cta_rows (CPU preflight)
# ---------------------------------------------------------------------------


@pytest.mark.compile
def test_r86_dsl_map_and_cta_rows_pdl_compile_and_inspect():
    from sleek.dsl import ex

    M, C = dims(M=256, C=1024)

    @kernel(name="r86_map_pdl", pins=[({"pdl": True}, "enable PDL")])
    def map_pdl(x: BF16[M, C]):
        return {"y": BF16(round_to(f32(x) * 2.0 + 1.0, dt.bf16))}

    @kernel(
        name="r86_cta_rows_pdl",
        pins=[({"row.cols": 1024, "row.threads": 128, "reduce.vec": 8, "pdl": True}, "single-pass PDL row norm")],
    )
    def row_pdl(x: BF16[M, C], w: BF16[C]):
        xf = f32(x)
        r = ex.rsqrt(ex.mean(xf * xf) + 1e-5)
        return {"y": BF16(round_to(xf * r * f32(w), dt.bf16))}

    for prog in (map_pdl, row_pdl):
        ck = sleek.compile(prog, target="sm_120a", fresh=True)
        rep = ck.inspect()
        assert rep.preflight_ok and rep.stack_bytes == 0, (prog.name, rep)
        assert rep.pdl_lint == "pass", (prog.name, rep)
        assert rep.pdl_wait_count >= 1 and rep.pdl_launch_count >= 1, (prog.name, rep)
        exp = sleek.explain(ck)
        assert "pdl=pass" in exp, exp
