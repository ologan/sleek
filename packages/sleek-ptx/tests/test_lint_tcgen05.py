# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The fence lint's tcgen05 rules: clean kernels pass, every fault control fails.

Optionally, every ``*.ptx`` file with ``tcgen05.commit`` under ``$SLEEK_PTX_TCGEN05_DIR`` (a folder of tcgen05 kernels
you trust) must pass, and fail once its ``tcgen05.commit`` lines are removed.
"""
from __future__ import annotations

import os
import re
import textwrap
from pathlib import Path

import pytest

from sleek_ptx import fence_lint as fl

REFERENCE_DIR = Path(os.environ["SLEEK_PTX_TCGEN05_DIR"]) if os.environ.get("SLEEK_PTX_TCGEN05_DIR") else None

_CLEAN_1CTA_PTX = textwrap.dedent("""\
    .version 8.8
    .target sm_100f
    .address_size 64
    .visible .entry k_tcgen05_1cta(.param .u64 p0)
    {
        .reg .b32 %r<24>;
        .reg .b64 %rd<8>;
        .reg .pred %p<4>;
        mov.u32 %r0, %tid.x;
        setp.eq.u32 %p0, %r0, 0;
        @%p0 mbarrier.init.shared.b64 [%r1], 1;
        fence.mbarrier_init.release.cluster;
        tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 128;
        @%p0 cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd1, {%r4, %r5}], [%r1];
        @%p0 tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r6], %rd2, %rd3, %r7, {%r8, %r9, %r10, %r11}, %p1;
        @%p0 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r12];
        tcgen05.ld.sync.aligned.32x32b.x32.b32 {%r20}, [%r6];
        tcgen05.wait::ld.sync.aligned;
        st.shared.b32 [%r21], %r20;
        fence.proxy.async.shared::cta;
        @%p0 cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd4, {%r4, %r5}], [%r21];
        mbarrier.arrive.shared::cta.b64 %rd5, [%r13];
        bar.sync 0;
        tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
        tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r6, 128;
        ret;
    }
""")


_CLEAN_2CTA_PTX = textwrap.dedent("""\
    .version 8.8
    .target sm_100f
    .address_size 64
    .visible .entry k_tcgen05_2cta(.param .u64 p0)
    {
        .reg .b32 %r<24>;
        .reg .b64 %rd<8>;
        .reg .pred %p<4>;
        mov.u32 %r0, %tid.x;
        setp.eq.u32 %p0, %r0, 0;
        @%p0 mbarrier.init.shared.b64 [%r1], 1;
        fence.mbarrier_init.release.cluster;
        tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%r2], 256;
        @%p0 cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.cta_group::2 [%r3], [%rd1, {%r4, %r5}], [%r1];
        @%p0 tcgen05.mma.cta_group::2.kind::f16.collector::a::discard [%r6], %rd2, %rd3, %r7, {%r8, %r9, %r10, %r11}, %p1;
        @%p0 tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%r12], %h1;
        tcgen05.ld.sync.aligned.32x32b.x32.b32 {%r20}, [%r6];
        tcgen05.wait::ld.sync.aligned;
        st.shared.b32 [%r21], %r20;
        fence.proxy.async.shared::cta;
        @%p0 cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd4, {%r4, %r5}], [%r21];
        mbarrier.arrive.shared::cta.b64 %rd5, [%r13];
        barrier.cluster.arrive.relaxed.aligned;
        barrier.cluster.wait.acquire.aligned;
        tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;
        tcgen05.dealloc.cta_group::2.sync.aligned.b32 %r6, 256;
        ret;
    }
""")


def test_clean_tcgen05_1cta_and_2cta_pass():
    for txt in (_CLEAN_1CTA_PTX, _CLEAN_2CTA_PTX):
        reps = fl.lint_text(txt)
        assert fl.verdict(reps) == "pass", fl.reasons(reps)
        assert fl.verdict(reps, strict=True) == "pass", fl.diagnostics(reps, strict=True)
        assert fl.async_free(txt) is False


@pytest.mark.parametrize("name,mutator,expect_substr", [
    ("missing_commit", lambda s: re.sub(r".*tcgen05\.commit.*\n", "", s), "tcgen05.commit missing"),
    ("missing_dealloc", lambda s: re.sub(r".*tcgen05\.dealloc.*\n", "", s), "tcgen05.dealloc missing"),
    ("missing_relinquish", lambda s: re.sub(r".*tcgen05\.relinquish_alloc_permit.*\n", "", s), "relinquish_alloc_permit missing"),
    ("missing_alloc", lambda s: re.sub(r".*tcgen05\.alloc.*\n", "", s), "tcgen05.alloc missing"),
    ("missing_tma_store_fence", lambda s: re.sub(r".*fence\.proxy\.async.*\n", "", s), "fence.proxy.async.shared::cta"),
    ("missing_mbar_init_fence", lambda s: re.sub(r".*fence\.mbarrier_init.*\n", "", s), "fence.mbarrier_init.release.cluster"),
    ("mismatched_cta_group", lambda s: s.replace("tcgen05.dealloc.cta_group::1", "tcgen05.dealloc.cta_group::2"), "mismatched tcgen05 cta_group"),
])
def test_tcgen05_fault_controls_fail_1cta(name, mutator, expect_substr):
    bad = mutator(_CLEAN_1CTA_PTX)
    reps = fl.lint_text(bad)
    assert fl.verdict(reps) == "fail", f"control {name} unexpectedly passed"
    why = " | ".join(w for _, _, w in fl.reasons(reps))
    assert expect_substr in why, f"control {name}: expected {expect_substr!r} in {why!r}"


@pytest.mark.parametrize("name,mutator,expect_substr", [
    ("missing_wait_ld", lambda s: re.sub(r".*tcgen05\.wait::ld.*\n", "", s), "tcgen05.wait::ld missing"),
    ("wait_ld_after_arrive", lambda s: s.replace("tcgen05.wait::ld.sync.aligned;\n", "").replace(
        "mbarrier.arrive.shared::cta.b64 %rd5, [%r13];",
        "mbarrier.arrive.shared::cta.b64 %rd5, [%r13];\n        tcgen05.wait::ld.sync.aligned;",
    ), "tcgen05.wait::ld between tcgen05.ld and mbarrier.arrive"),
])
def test_tcgen05_wait_ld_advice_default_and_error_under_strict(name, mutator, expect_substr):
    """SLK-TCGEN05-005 defaults to advice (PASS) in default/ci mode and escalates to error (FAIL) under --strict."""
    bad = mutator(_CLEAN_1CTA_PTX)
    reps = fl.lint_text(bad)
    assert fl.verdict(reps) == "pass", f"{name} should pass as advice by default"
    assert fl.verdict(reps, severity_mode="ci") == "pass"
    diags = fl.diagnostics(reps)
    assert any(d["rule_id"] == "SLK-TCGEN05-005" and d["severity"] == "advice" and expect_substr in d["message"] for d in diags), diags

    assert fl.verdict(reps, strict=True) == "fail", f"{name} must fail under strict=True"
    assert fl.verdict(reps, severity_mode="ci", strict=True) == "fail"
    why_strict = " | ".join(w for _, _, w in fl.reasons(reps, strict=True))
    assert expect_substr in why_strict, why_strict


def test_tcgen05_2cta_missing_multicast_fails():
    bad = _CLEAN_2CTA_PTX.replace(".multicast::cluster", "")
    reps = fl.lint_text(bad)
    assert fl.verdict(reps) == "fail"
    why = " | ".join(w for _, _, w in fl.reasons(reps))
    assert "multicast::cluster" in why


def test_tcgen05_store_wait_rule_pass_and_fail():
    """Rule 6: tcgen05.st requires tcgen05.wait::st before the mbarrier.arrive that commits it."""
    clean_st = _CLEAN_1CTA_PTX.replace(
        "tcgen05.wait::ld.sync.aligned;",
        "tcgen05.wait::ld.sync.aligned;\n        tcgen05.st.sync.aligned.32x32b.x32.b32 [%r6], {%r20};\n        tcgen05.wait::st.sync.aligned;",
    )
    reps = fl.lint_text(clean_st)
    assert fl.verdict(reps) == "pass", fl.reasons(reps)
    assert reps[0]["tcgen05"]["counts"]["wait_st"] == 1

    missing_st = clean_st.replace("tcgen05.wait::st.sync.aligned;\n", "")
    reps_bad = fl.lint_text(missing_st)
    assert fl.verdict(reps_bad) == "fail"
    assert "tcgen05.wait::st" in " | ".join(w for _, _, w in fl.reasons(reps_bad))

    after_arrive = missing_st.replace(
        "mbarrier.arrive.shared::cta.b64 %rd5, [%r13];",
        "mbarrier.arrive.shared::cta.b64 %rd5, [%r13];\n        tcgen05.wait::st.sync.aligned;",
    )
    reps_order = fl.lint_text(after_arrive)
    assert fl.verdict(reps_order) == "fail"
    assert "tcgen05.wait::st between tcgen05.st and mbarrier.arrive" in " | ".join(w for _, _, w in fl.reasons(reps_order))


def test_tcgen05_1cta_named_active_exit_barrier_and_fault_controls():
    """Early-exit 1-CTA kernels using matching NamedBarrier(N) for TMEM retrieve and dealloc exit pass;
    smaller partial barriers or missing exit barriers still fail SLK-TCGEN05-009."""
    named_ok = (
        _CLEAN_1CTA_PTX.replace(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 128;",
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 128;\n        barrier.sync 2, 448;",
        ).replace(
            "bar.sync 0;",
            "bar.sync 4, 448;",
        )
    )
    reps_ok = fl.lint_text(named_ok)
    assert fl.verdict(reps_ok) == "pass", fl.reasons(reps_ok)

    # Fault control 1: smaller partial warpgroup barrier (256 < 448) MUST still fail SLK-TCGEN05-009
    bad_partial = named_ok.replace("bar.sync 4, 448;", "bar.sync 4, 256;")
    reps_partial = fl.lint_text(bad_partial)
    assert fl.verdict(reps_partial) == "fail"
    assert any(d["rule_id"] == "SLK-TCGEN05-009" for d in fl.diagnostics(reps_partial))

    # Fault control 2: removing exit barrier completely MUST fail SLK-TCGEN05-009
    bad_missing = named_ok.replace("bar.sync 4, 448;\n", "")
    reps_missing = fl.lint_text(bad_missing)
    assert fl.verdict(reps_missing) == "fail"
    assert any(d["rule_id"] == "SLK-TCGEN05-009" for d in fl.diagnostics(reps_missing))

    # Fault control 3: kernel without named TMEM retrieval barrier MUST reject bar.sync 4, 448
    bad_no_ret = _CLEAN_1CTA_PTX.replace("bar.sync 0;", "bar.sync 4, 448;")
    reps_no_ret = fl.lint_text(bad_no_ret)
    assert fl.verdict(reps_no_ret) == "fail"
    assert any(d["rule_id"] == "SLK-TCGEN05-009" for d in fl.diagnostics(reps_no_ret))


def _reference_ptx():
    if REFERENCE_DIR is None:
        return []
    return sorted(p for p in REFERENCE_DIR.rglob("*.ptx") if "tcgen05.commit" in p.read_text(encoding="utf-8", errors="replace"))


@pytest.mark.skipif(REFERENCE_DIR is None, reason="set SLEEK_PTX_TCGEN05_DIR to a folder of tcgen05 PTX builds")
def test_reference_tcgen05_ptx_pass_and_their_controls_fail():
    ptxs = _reference_ptx()
    assert ptxs, f"no PTX with tcgen05.commit under {REFERENCE_DIR}"
    for p in ptxs:
        txt = p.read_text(encoding="utf-8", errors="replace")
        reps = fl.lint_text(txt)
        assert fl.verdict(reps) == "pass", f"{p} failed the tcgen05 lint: {fl.reasons(reps)}"
        # the control: without tcgen05.commit the stages are never released
        ctl = re.sub(r".*tcgen05\.commit.*\n", "", txt)
        assert fl.verdict(fl.lint_text(ctl)) == "fail", p
