# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for sleek-ptx v2 (Rules 16-25, CLI flags, FA4 SLK-TCGEN05-005 fix, and pure-stdlib MCP server)."""
from __future__ import annotations

import io
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import sleek_ptx
from sleek_ptx import diagnostics, get_rule, lint_text, verdict
from sleek_ptx.mcp_server import handle_jsonrpc_message, read_frame, serve_stdio, write_frame

DATA = Path(__file__).parent / "data"
RING = DATA / "bulk_ring.ptx"
TWO = DATA / "bulk_two_phase.ptx"


def run_cli(*args: str):
    return subprocess.run([sys.executable, "-m", "sleek_ptx", *args], capture_output=True, text=True)


# --------------------------------------------------------------------------- Day-1 FA4 SLK-TCGEN05-005 CLI check


def test_fa4_sm100a_missing_wait_ld_passes_default_cli_and_fails_strict(tmp_path: Path):
    """FlashAttention-4 sm_100a PTX omitting tcgen05.wait::ld returns PASS with 1 remark by default and FAIL under --strict."""
    fa4_ptx = get_rule("SLK-TCGEN05-005").failing_ptx.replace(".target sm_100f", ".target sm_100a")
    p = tmp_path / "fa4_sm100a.ptx"
    p.write_text(fa4_ptx, encoding="utf-8")

    # lint default -> PASS (exit 0), 1 advice finding, empty missing error list
    r_lint = run_cli("lint", str(p), "--json")
    assert r_lint.returncode == 0, r_lint.stdout + r_lint.stderr
    j_lint = json.loads(r_lint.stdout)
    assert j_lint["verdict"] == "pass"
    assert j_lint["missing"] == []
    assert len(j_lint["diagnostics"]) == 1
    assert j_lint["diagnostics"][0]["rule_id"] == "SLK-TCGEN05-005"
    assert j_lint["diagnostics"][0]["severity"] == "advice"

    # lint --strict -> FAIL (exit 1)
    r_lint_s = run_cli("lint", "--strict", str(p), "--json")
    assert r_lint_s.returncode == 1
    j_lint_s = json.loads(r_lint_s.stdout)
    assert j_lint_s["verdict"] == "fail"
    assert j_lint_s["diagnostics"][0]["severity"] == "error"

    # check default -> PASS (exit 0), 0 errors, 1 advice
    r_chk = run_cli("check", str(p), "--json")
    assert r_chk.returncode == 0
    j_chk = json.loads(r_chk.stdout)
    assert j_chk["ok"] is True
    assert j_chk["files"][0]["errors"] == 0
    assert j_chk["files"][0]["advice"] == 1

    # check --strict -> FAIL (exit 1)
    r_chk_s = run_cli("check", "--strict", str(p), "--json")
    assert r_chk_s.returncode == 1
    j_chk_s = json.loads(r_chk_s.stdout)
    assert j_chk_s["ok"] is False
    assert j_chk_s["files"][0]["errors"] == 1


# --------------------------------------------------------------------------- Rules 16-25 unit tests


def test_slk_tcgen05_007_after_and_before_thread_sync():
    clean = get_rule("SLK-TCGEN05-007").fixed_ptx
    assert diagnostics(lint_text(clean), strict=True) == []

    no_after = clean.replace("    tcgen05.fence::after_thread_sync;\n", "")
    reps_a = lint_text(no_after)
    assert verdict(reps_a, strict=False) == "pass"
    assert verdict(reps_a, strict=True) == "fail"
    da = diagnostics(reps_a)
    assert any(d["rule_id"] == "SLK-TCGEN05-007" and d["severity"] == "advice" and "after_thread_sync" in d["message"] for d in da)

    no_before = clean.replace("    tcgen05.fence::before_thread_sync;\n", "")
    reps_b = lint_text(no_before)
    assert verdict(reps_b, strict=False) == "pass"
    assert verdict(reps_b, strict=True) == "fail"
    db = diagnostics(reps_b)
    assert any(d["rule_id"] == "SLK-TCGEN05-007" and d["severity"] == "advice" and "before_thread_sync" in d["message"] for d in db)


def test_slk_fence_005_bidirectional_forward_and_reverse():
    # Forward: cp.async -> tcgen05.mma without fence.proxy.async (cutlass#3948 / FA4#3260)
    bad_fwd = get_rule("SLK-FENCE-005").failing_ptx
    assert verdict(lint_text(bad_fwd)) == "fail"
    assert any(d["rule_id"] == "SLK-FENCE-005" for d in diagnostics(lint_text(bad_fwd)))

    # Reverse: tcgen05.mma SMEM read -> st.shared reuse overwrite without fence.proxy.async (triton#12339)
    rev_bad = textwrap.dedent("""\
        .version 8.8
        .target sm_100f
        .address_size 64
        .visible .entry k_triton_12339(.param .u64 p0)
        {
            .reg .b32 %r<16>;
            .reg .b64 %rd<8>;
            .reg .pred %p<4>;
            mov.u32 %r0, %tid.x;
            setp.eq.u32 %p0, %r0, 0;
            @%p0 mbarrier.init.shared.b64 [%r1], 1;
            fence.mbarrier_init.release.cluster;
            tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 128;
            @%p0 tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r6], %rd2, %rd3, %r7, {%r8, %r9, %r10, %r11}, %p1;
            @%p0 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r1];
            mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r1], 0;
            st.shared.b32 [%r3], %r4;
            bar.sync 0;
            tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
            tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r6, 128;
            ret;
        }
    """)
    assert verdict(lint_text(rev_bad)) == "fail"
    assert any(d["rule_id"] == "SLK-FENCE-005" and "reuse" in d["message"] for d in diagnostics(lint_text(rev_bad)))

    rev_good = rev_bad.replace("    st.shared.b32 [%r3], %r4;\n", "    fence.proxy.async.shared::cta;\n    st.shared.b32 [%r3], %r4;\n")
    assert verdict(lint_text(rev_good)) == "pass"


def test_slk_tcgen05_008_scale_factor_war_and_double_buffer():
    bad = get_rule("SLK-TCGEN05-008").failing_ptx
    assert verdict(lint_text(bad)) == "fail"
    assert any(d["rule_id"] == "SLK-TCGEN05-008" for d in diagnostics(lint_text(bad)))

    good = get_rule("SLK-TCGEN05-008").fixed_ptx
    assert verdict(lint_text(good), strict=True) == "pass"

    # Double-buffered distinct static TMEM offsets before commit+wait is safe
    dbl = textwrap.dedent("""\
        .version 8.8
        .target sm_100f
        .address_size 64
        .visible .entry k_dbl_sf(.param .u64 p0)
        {
            .reg .b32 %r<16>;
            .reg .b64 %rd<8>;
            .reg .pred %p<4>;
            mov.u32 %r0, %tid.x;
            setp.eq.u32 %p0, %r0, 0;
            @%p0 mbarrier.init.shared.b64 [%r1], 1;
            fence.mbarrier_init.release.cluster;
            tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 128;
            add.u32 %r10, %r5, 0;
            add.u32 %r11, %r5, 16;
            @%p0 tcgen05.cp.cta_group::1.32x128b.warpx4 [%r10], %rd2;
            @%p0 tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale [%r6], %rd2, %rd3, %r7, [%r10], [%r10], %p1;
            @%p0 tcgen05.cp.cta_group::1.32x128b.warpx4 [%r11], %rd2;
            @%p0 tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale [%r6], %rd2, %rd3, %r7, [%r11], [%r11], %p1;
            @%p0 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r1];
            bar.sync 0;
            tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
            tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r6, 128;
            ret;
        }
    """)
    assert verdict(lint_text(dbl), strict=True) == "pass"


def test_slk_tcgen05_009_premature_dealloc_and_empty_commit():
    # Premature cta_group::1 dealloc lacking bar.sync 0
    bad_dealloc = get_rule("SLK-TCGEN05-009").failing_ptx
    assert verdict(lint_text(bad_dealloc)) == "fail"
    assert any(d["rule_id"] == "SLK-TCGEN05-009" for d in diagnostics(lint_text(bad_dealloc)))

    # JAX Mosaic GPU hang: tcgen05.commit reachable with zero preceding tcgen05.mma/cp
    mosaic_hang = textwrap.dedent("""\
        .version 8.8
        .target sm_100f
        .address_size 64
        .visible .entry k_mosaic_empty_commit(.param .u64 p0)
        {
            .reg .b32 %r<16>;
            .reg .b64 %rd<8>;
            .reg .pred %p<4>;
            mov.u32 %r0, %tid.x;
            setp.eq.u32 %p0, %r0, 0;
            @%p0 mbarrier.init.shared.b64 [%r1], 1;
            fence.mbarrier_init.release.cluster;
            tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 128;
            @%p2 bra L_skip_mma;
            @%p0 tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r6], %rd2, %rd3, %r7, {%r8, %r9, %r10, %r11}, %p1;
        L_skip_mma:
            @%p0 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r1];
            bar.sync 0;
            tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
            tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r6, 128;
            ret;
        }
    """)
    diags = diagnostics(lint_text(mosaic_hang))
    assert any(d["rule_id"] == "SLK-TCGEN05-009" and "zero preceding" in d["message"] for d in diags), diags


def test_slk_mbar_001_zero_count_and_unelected_issue():
    bad_zero = get_rule("SLK-MBAR-001").failing_ptx
    assert any(d["rule_id"] == "SLK-MBAR-001" and "must be >= 1" in d["message"] for d in diagnostics(lint_text(bad_zero)))

    # Un-elected mbarrier.init guarded only by warp_id == 0 (all 32 lanes fire!)
    warp_only = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_warp_only_init(.param .u64 p0)
        {
            .reg .b32 %r<8>;
            .reg .pred %p<2>;
            mov.u32 %r0, %tid.x;
            shr.u32 %r1, %r0, 5;
            setp.eq.u32 %p0, %r1, 0;
            @%p0 mbarrier.init.shared.b64 [%r2], 1;
            bar.sync 0;
            ret;
        }
    """)
    diags_w = diagnostics(lint_text(warp_only))
    assert any(d["rule_id"] == "SLK-MBAR-001" and "un-elected" in d["message"] for d in diags_w), diags_w

    # Properly elected via elect.sync passes
    with_elect = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_elect_init(.param .u64 p0)
        {
            .reg .b32 %r<8>;
            .reg .pred %p<2>;
            elect.sync _|%p0, 0xFFFFFFFF;
            @%p0 mbarrier.init.shared.b64 [%r2], 1;
            bar.sync 0;
            ret;
        }
    """)
    assert diagnostics(lint_text(with_elect), strict=True) == []


def test_slk_fence_006_tensormap_release_and_acquire():
    good = get_rule("SLK-FENCE-006").fixed_ptx
    assert diagnostics(lint_text(good), strict=True) == []

    no_rel = good.replace("    fence.proxy.tensormap::generic.release.gpu;\n", "")
    assert any(d["rule_id"] == "SLK-FENCE-006" and "release" in d["message"] for d in diagnostics(lint_text(no_rel)))

    no_acq = good.replace("    fence.proxy.tensormap::generic.acquire.gpu [%rd2], 128;\n", "")
    assert any(d["rule_id"] == "SLK-FENCE-006" and "acquire" in d["message"] for d in diagnostics(lint_text(no_acq)))


def test_slk_bar_001_mismatch_non_multiple_and_divergent_early_exit():
    bad_mismatch = get_rule("SLK-BAR-001").failing_ptx
    assert any(d["rule_id"] == "SLK-BAR-001" and "mismatched" in d["message"] for d in diagnostics(lint_text(bad_mismatch)))

    bad_mult = get_rule("SLK-BAR-001").fixed_ptx.replace("128", "48")
    assert any(d["rule_id"] == "SLK-BAR-001" and "multiple of 32" in d["message"] for d in diagnostics(lint_text(bad_mult)))

    div_exit = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_div_bar0(.param .u32 p_n)
        {
            .reg .u32 %r<4>;
            .reg .pred %p0;
            mov.u32 %r0, %tid.x;
            ld.param.u32 %r1, [p_n];
            setp.ge.u32 %p0, %r0, %r1;
            @%p0 bra L_exit;
            bar.sync 0;
        L_exit:
            ret;
        }
    """)
    assert any(d["rule_id"] == "SLK-BAR-001" and "divergent early exit" in d["message"] for d in diagnostics(lint_text(div_exit)))


def test_slk_isa_001_all_clauses_and_pdl_expected(tmp_path: Path):
    # 1. tcgen05 under sm_120a / sm_121a / sm_90a
    tc_base = get_rule("SLK-TCGEN05-001").fixed_ptx
    for bad_tgt in ("sm_120a", "sm_121a", "sm_90a"):
        diags = diagnostics(lint_text(tc_base.replace(".target sm_100f", f".target {bad_tgt}")))
        assert any(d["rule_id"] == "SLK-ISA-001" and d["severity"] == "error" for d in diags), bad_tgt

    # 2. tcgen05.mma.*.kind::i8 under sm_103a
    sm103_i8 = tc_base.replace(".target sm_100f", ".target sm_103a").replace(".kind::f16.", ".kind::i8.")
    diags_i8 = diagnostics(lint_text(sm103_i8))
    assert any(d["rule_id"] == "SLK-ISA-001" and "kind::i8" in d["message"] for d in diags_i8), diags_i8

    # 3. griddepcontrol under sm_80
    pdl_sm80 = get_rule("SLK-PDL-001").fixed_ptx.replace(".target sm_120a", ".target sm_80")
    diags_pdl = diagnostics(lint_text(pdl_sm80), include_pdl_active=True)
    assert any(d["rule_id"] == "SLK-ISA-001" and "sm_90" in d["message"] for d in diags_pdl), diags_pdl

    # 4. lowercase "cutlass" symbol spill hazard on sm_100a (advice by default, error under --strict)
    cutlass_sm100 = tc_base.replace(".target sm_100f", ".target sm_100a").replace("k_tcgen05", "kernel_cutlass_gemm_sm100")
    reps_c = lint_text(cutlass_sm100)
    assert verdict(reps_c, strict=False) == "pass"
    assert verdict(reps_c, strict=True) == "fail"
    dc = diagnostics(reps_c, strict=False)
    assert any(d["rule_id"] == "SLK-ISA-001" and d["severity"] == "advice" and "cutlass" in d["message"] for d in dc)

    # 5. --pdl-expected catches missing griddepcontrol.wait (flashinfer#8144)
    no_pdl = tmp_path / "no_pdl.ptx"
    no_pdl.write_text(RING.read_text(encoding="utf-8"), encoding="utf-8")
    r_pe = run_cli("check", "--pdl-expected", str(no_pdl), "--json")
    assert r_pe.returncode == 1
    j_pe = json.loads(r_pe.stdout)
    assert any(f["rule_id"] == "SLK-ISA-001" and "pdl-expected" in f["message"] for f in j_pe["findings"])


def test_slk_pdl_003_store_after_launch_and_undrained_bulk_store():
    bad = get_rule("SLK-PDL-003").failing_ptx
    assert any(d["rule_id"] == "SLK-PDL-003" for d in diagnostics(lint_text(bad), include_pdl_active=True))

    undrained_bulk = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_pdl_bulk_bad(.param .u64 p0)
        {
            .reg .u32 %r<8>;
            .reg .u64 %rd<4>;
            .reg .pred %p0;
            mov.u32 %r0, %tid.x;
            setp.eq.u32 %p0, %r0, 0;
            griddepcontrol.wait;
            st.shared.b32 [%r1], %r2;
            fence.proxy.async.shared::cta;
            @%p0 cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd1, {%r3, %r4}], [%r1];
            griddepcontrol.launch_dependents;
            ret;
        }
    """)
    assert any(d["rule_id"] == "SLK-PDL-003" for d in diagnostics(lint_text(undrained_bulk), include_pdl_active=True))

    drained_bulk = undrained_bulk.replace(
        "    griddepcontrol.launch_dependents;\n",
        "    @%p0 cp.async.bulk.commit_group;\n    @%p0 cp.async.bulk.wait_group 0;\n    griddepcontrol.launch_dependents;\n",
    )
    assert diagnostics(lint_text(drained_bulk), include_pdl_active=True, strict=True) == []


def test_slk_agent_001_and_002_opt_in_anti_hack(tmp_path: Path):
    noop = get_rule("SLK-AGENT-001").failing_ptx
    clock_cheat = get_rule("SLK-AGENT-002").failing_ptx
    const_stub = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_const_stub(.param .u64 p_out)
        {
            .reg .u64 %rd0;
            ld.param.u64 %rd0, [p_out];
            st.global.f32 [%rd0], 0f3F800000;
            ret;
        }
    """)

    # Opt-in: off by default!
    assert diagnostics(lint_text(noop), anti_hack=False) == []
    assert diagnostics(lint_text(clock_cheat), anti_hack=False) == []

    # Enabled with anti_hack=True
    assert any(d["rule_id"] == "SLK-AGENT-001" for d in diagnostics(lint_text(noop), anti_hack=True))
    assert any(d["rule_id"] == "SLK-AGENT-001" for d in diagnostics(lint_text(const_stub), anti_hack=True))
    assert any(d["rule_id"] == "SLK-AGENT-002" for d in diagnostics(lint_text(clock_cheat), anti_hack=True))

    # CLI --anti-hack flag
    p = tmp_path / "cheat.ptx"
    p.write_text(clock_cheat, encoding="utf-8")
    assert run_cli("check", str(p)).returncode == 0
    r_ah = run_cli("check", "--anti-hack", str(p), "--json")
    assert r_ah.returncode == 1
    assert any(f["rule_id"] == "SLK-AGENT-002" for f in json.loads(r_ah.stdout)["findings"])


def test_cli_inductor_cache_recursive_scan(tmp_path: Path):
    cache = tmp_path / "inductor_cache"
    sub1 = cache / "aa" / "bb"
    sub2 = cache / "cc"
    sub1.mkdir(parents=True)
    sub2.mkdir(parents=True)
    (sub1 / "good_ring.ptx").write_text(RING.read_text(encoding="utf-8"), encoding="utf-8")
    (sub2 / "good_two.ptx").write_text(TWO.read_text(encoding="utf-8"), encoding="utf-8")

    r_ok = run_cli("check", "--inductor-cache", str(cache), "--json")
    assert r_ok.returncode == 0, r_ok.stdout + r_ok.stderr
    j_ok = json.loads(r_ok.stdout)
    assert j_ok["ok"] is True
    assert len(j_ok["files"]) == 2

    # Plant a buggy PTX deep in cache -> check fails
    (sub2 / "racy_inductor.ptx").write_text(get_rule("SLK-FENCE-005").failing_ptx, encoding="utf-8")
    r_bad = run_cli("check", "--inductor-cache", str(cache), "--json")
    assert r_bad.returncode == 1
    j_bad = json.loads(r_bad.stdout)
    assert any(f["rule_id"] == "SLK-FENCE-005" for f in j_bad["findings"])

    # Missing directory -> exit 2
    r_err = run_cli("check", "--inductor-cache", str(tmp_path / "does_not_exist"))
    assert r_err.returncode == 2


# --------------------------------------------------------------------------- Pure-stdlib MCP stdio server tests


def test_mcp_server_initialize_list_and_all_five_tools_in_process(tmp_path: Path):
    # 1. initialize + notifications/initialized + ping + tools/list
    init_resp = handle_jsonrpc_message({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "2024-11-05", "clientInfo": {"name": "pytest", "version": "1.0"}},
    })
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"] == {"name": "sleek-ptx", "version": sleek_ptx.__version__}
    assert init_resp["result"]["protocolVersion"] == "2024-11-05"

    assert handle_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "ping"}) == {"jsonrpc": "2.0", "id": 2, "result": {}}

    list_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    assert list_resp is not None
    tools = list_resp["result"]["tools"]
    tool_names = [t["name"] for t in tools]
    assert tool_names == ["ptx_check", "ptx_rules", "ptx_sass_stats", "ptx_fingerprint_diff", "verify_port_static"]
    for t in tools:
        assert t["annotations"]["readOnlyHint"] is True

    # 2. tools/call: ptx_check (clean file + FA4 advice/strict + anti-hack)
    r_chk = handle_jsonrpc_message({
        "jsonrpc": "2.0",
        "id": 10,
        "method": "tools/call",
        "params": {"name": "ptx_check", "arguments": {"path": str(RING), "include_sarif": True}},
    })
    assert r_chk is not None and r_chk["result"]["isError"] is False
    sc = r_chk["result"]["structuredContent"]
    assert sc["ok"] is True and sc["verdict"] == "PASS" and sc["sarif"]["version"] == "2.1.0"

    fa4_ptx = get_rule("SLK-TCGEN05-005").failing_ptx
    r_fa4_def = handle_jsonrpc_message({
        "jsonrpc": "2.0",
        "id": 11,
        "method": "tools/call",
        "params": {"name": "ptx_check", "arguments": {"ptx_text": fa4_ptx, "strict": False}},
    })
    assert r_fa4_def["result"]["structuredContent"]["ok"] is True
    assert r_fa4_def["result"]["structuredContent"]["advice"] == 1

    r_fa4_strict = handle_jsonrpc_message({
        "jsonrpc": "2.0",
        "id": 12,
        "method": "tools/call",
        "params": {"name": "ptx_check", "arguments": {"ptx_text": fa4_ptx, "strict": True}},
    })
    assert r_fa4_strict["result"]["structuredContent"]["ok"] is False

    # 3. tools/call: ptx_rules
    r_rules = handle_jsonrpc_message({
        "jsonrpc": "2.0",
        "id": 13,
        "method": "tools/call",
        "params": {"name": "ptx_rules", "arguments": {"category": "isa"}},
    })
    assert r_rules["result"]["isError"] is False
    assert [r["rule_id"] for r in r_rules["result"]["structuredContent"]["rules"]] == ["SLK-ISA-001"]

    # 4. tools/call: ptx_fingerprint_diff
    r_diff = handle_jsonrpc_message({
        "jsonrpc": "2.0",
        "id": 14,
        "method": "tools/call",
        "params": {"name": "ptx_fingerprint_diff", "arguments": {"path_a": str(TWO), "path_b": str(RING), "limit": 5}},
    })
    assert r_diff["result"]["isError"] is False
    diff_sc = r_diff["result"]["structuredContent"]
    assert diff_sc["same_norm"] is False
    assert diff_sc["only_in_a_count"] > 0 and diff_sc["only_in_b_count"] > 0

    # 5. tools/call: verify_port_static
    r_vp = handle_jsonrpc_message({
        "jsonrpc": "2.0",
        "id": 15,
        "method": "tools/call",
        "params": {"name": "verify_port_static", "arguments": {"ref_path": str(RING), "port_path": str(RING)}},
    })
    assert r_vp["result"]["isError"] is False
    vp_sc = r_vp["result"]["structuredContent"]
    assert vp_sc["passed"] is True and vp_sc["classification"] == "bit_exact" and vp_sc["same_norm"] is True

    # 6. tools/call: ptx_sass_stats (non-ELF file gracefully returns isError=True without crashing)
    r_sass = handle_jsonrpc_message({
        "jsonrpc": "2.0",
        "id": 16,
        "method": "tools/call",
        "params": {"name": "ptx_sass_stats", "arguments": {"path": str(RING)}},
    })
    assert r_sass["result"]["isError"] is True
    assert "no embedded CUDA device ELF" in r_sass["result"]["structuredContent"]["error"]


@pytest.mark.parametrize("mode", ["lsp", "jsonl"])
def test_mcp_stdio_framing_roundtrip_both_lsp_and_jsonl(mode: str):
    """serve_stdio handles both Content-Length (LSP) and line-delimited JSONL framing end-to-end."""
    req1 = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}
    notif = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    req2 = {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}

    in_buf = io.BytesIO()
    for msg in (req1, notif, req2):
        write_frame(in_buf, msg, mode=mode)
    in_buf.seek(0)
    out_buf = io.BytesIO()

    rc = serve_stdio(in_buf, out_buf, framing="auto")
    assert rc == 0

    out_buf.seek(0)
    raw1, m1 = read_frame(out_buf)
    raw2, m2 = read_frame(out_buf)
    raw3, _ = read_frame(out_buf)
    assert raw1 is not None and raw2 is not None and raw3 is None
    assert m1 == mode and m2 == mode
    resp1 = json.loads(raw1.decode("utf-8"))
    resp2 = json.loads(raw2.decode("utf-8"))
    assert resp1["id"] == 1 and resp1["result"]["serverInfo"]["name"] == "sleek-ptx"
    assert resp2["id"] == 2 and len(resp2["result"]["tools"]) == 5


def test_mcp_cli_subcommand_subprocess_jsonl():
    """`sleek-ptx mcp` runs cleanly as a subprocess over stdio with zero third-party deps."""
    reqs = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "ptx_rules", "arguments": {"rule_id": "SLK-FENCE-005"}}}) + "\n"
    )
    proc = subprocess.run(
        [sys.executable, "-m", "sleek_ptx", "mcp"],
        input=reqs,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    lines = [json.loads(ln) for ln in proc.stdout.strip().splitlines()]
    assert len(lines) == 2
    assert lines[0]["result"]["serverInfo"]["name"] == "sleek-ptx"
    assert lines[1]["result"]["structuredContent"]["rules"][0]["rule_id"] == "SLK-FENCE-005"
