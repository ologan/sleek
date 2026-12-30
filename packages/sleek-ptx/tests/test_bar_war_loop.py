# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for SLK-BAR-002 loop back-edge shared-memory WAR race detection."""
from __future__ import annotations

import textwrap

import pytest

from sleek_ptx import diagnostics, get_rule, lint_text, verdict
from sleek_ptx.__main__ import _format_lint_message
from sleek_ptx.fence_lint import BAR_SMEM_WRITE, SMEM_WRITE, blocks_of, build_defs, instructions, lint_loop_bar_war


def _bar_war_diags(ptx: str) -> list[dict]:
    return [d for d in diagnostics(lint_text(ptx), source_file="test.ptx") if d["rule_id"] == "SLK-BAR-002"]


def test_bar_smem_write_regex_distinct_from_tcgen05_smem_write():
    # BAR_SMEM_WRITE covers st/atom/red.shared and stmatrix (excluding async) without shadowing SMEM_WRITE.
    assert BAR_SMEM_WRITE is not SMEM_WRITE
    for op in (
        "st.shared.b32 [%r1], %r2",
        "st.shared::cta.v4.b32 [%r1], {%r2, %r3, %r4, %r5}",
        "st.volatile.shared.b32 [%r1], %r2",
        "atom.shared.add.u32 %r0, [%r1], 1",
        "atom.acq_rel.cta.shared.add.u32 %r0, [%r1], 1",
        "red.shared.add.u32 [%r1], 1",
        "red.relaxed.cta.shared::cta.add.u32 [%r1], 1",
        "stmatrix.sync.aligned.m8n8.x4.shared.b16 [%r1], {%r2, %r3, %r4, %r5}",
    ):
        assert BAR_SMEM_WRITE.match(op), f"expected BAR_SMEM_WRITE to match {op!r}"
    for non_match in (
        "st.global.b32 [%rd1], %r2",
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%r1], %r2, [%r3]",
        "red.async.shared::cluster.add.u32 [%r1], %r2, [%r3]",
        "atom.global.add.u32 %r0, [%rd1], 1",
        "red.global.add.u32 [%rd1], 1",
        "ld.shared.b32 %r0, [%r1]",
        "st.shared_buf.b32 [%r1], %r2",
    ):
        assert not BAR_SMEM_WRITE.match(non_match), f"unexpected match for {non_match!r}"
    # Existing SMEM_WRITE from _tcgen05 stays untouched (does not match atom/red).
    assert SMEM_WRITE.match("st.shared.b32 [%r1], %r2")
    assert SMEM_WRITE.match("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%r1], {%r2}")
    assert not SMEM_WRITE.match("atom.shared.add.u32 %r0, [%r1], 1")


def test_catches_conditional_barrier_skip_and_passes_fix():
    ptx_bad = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_cond_bar_skip_bad(.param .u32 n_iters)
        {
            .reg .u32 %r<16>;
            .reg .pred %p<4>;
            .extern .shared .align 16 .b8 __dynamic_shmem__0[];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r2, %tid.x;
            mov.u32 %r3, 0;
            mov.u32 %r4, __dynamic_shmem__0;
            mad.lo.u32 %r12, %r2, 4, %r4;
            shr.u32 %r5, %r2, 5;
            shl.b32 %r6, %r5, 4;
            add.u32 %r1, %r4, %r6;
        $L__BB0_85:
            st.shared.b32 [%r12+2176], %r3;
            bar.sync 0;
            ld.shared.v4.b32 {%r7, %r8, %r9, %r10}, [%r1+2176];
            setp.eq.u32 %p117, %r7, 0;
            @%p117 bra $L__BB0_101;
            add.u32 %r3, %r3, 1;
            bar.sync 0;
            bar.sync 0;
        $L__BB0_101:
            setp.lt.u32 %p118, %r3, %r0;
            @%p118 bra $L__BB0_85;
            ret;
        }
    """)
    diags = _bar_war_diags(ptx_bad)
    assert len(diags) == 1
    assert diags[0]["severity"] == "error"
    assert "__dynamic_shmem__0+2176" in diags[0]["message"]
    assert "skips or predicates bar.sync 0" in diags[0]["message"]
    assert isinstance(diags[0]["line_number"], int) and diags[0]["line_number"] >= 1
    assert verdict(lint_text(ptx_bad)) == "fail"
    # _format_lint_message must not prepend "missing ".
    assert _format_lint_message(diags[0]["message"]) == diags[0]["message"]

    # Moving an unconditional bar.sync 0 to the latch clears the race.
    ptx_fixed = ptx_bad.replace(
        "    bar.sync 0;\n    bar.sync 0;\n$L__BB0_101:\n",
        "    bar.sync 0;\n$L__BB0_101:\n    bar.sync 0;\n",
    )
    assert _bar_war_diags(ptx_fixed) == []


@pytest.mark.parametrize(
    "write_stmt",
    [
        "st.shared.b32 [%r4], %r2;",
        "atom.shared.add.u32 %r8, [%r4], 1;",
        "atom.acq_rel.cta.shared.add.u32 %r8, [%r4], 1;",
        "red.shared.add.u32 [%r4], 1;",
        "stmatrix.sync.aligned.m8n8.x4.shared.b16 [%r4], {%r2, %r2, %r2, %r2};",
    ],
)
def test_catches_barrierless_backedge_for_all_bar_smem_write_ops(write_stmt: str):
    ptx = textwrap.dedent(f"""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_barrierless(.param .u32 n_iters)
        {{
            .reg .u32 %r<10>;
            .reg .pred %p<2>;
            .shared .align 16 .b8 s_data[64];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, %tid.x;
            mov.u32 %r2, 0;
            mov.u32 %r3, s_data;
            mad.lo.u32 %r4, %r1, 4, %r3;
        L_loop:
            {write_stmt}
            bar.sync 0;
            ld.shared.v4.b32 {{%r5, %r6, %r7, %r0}}, [%r3];
            add.u32 %r2, %r2, 1;
            setp.lt.u32 %p0, %r2, %r0;
            @%p0 bra L_loop;
            ret;
        }}
    """)
    diags = _bar_war_diags(ptx)
    assert len(diags) == 1
    assert "no bar.sync 0 guards the back-edge" in diags[0]["message"]


def test_catches_predicated_bar_sync_and_ldmatrix_read():
    ptx = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_pred_bar(.param .u32 n_iters)
        {
            .reg .u32 %r<10>;
            .reg .pred %p<2>;
            .shared .align 16 .b8 s_mat[256];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, %tid.x;
            mov.u32 %r2, 0;
            mov.u32 %r3, s_mat;
            mad.lo.u32 %r4, %r1, 16, %r3;
        L_loop:
            st.shared.b32 [%r4], %r2;
            bar.sync 0;
            ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r5, %r6, %r7, %r8}, [%r3];
            setp.lt.u32 %p0, %r2, %r0;
            @%p0 bar.sync 0;
            add.u32 %r2, %r2, 1;
            @%p0 bra L_loop;
            ret;
        }
    """)
    diags = _bar_war_diags(ptx)
    assert len(diags) == 1
    assert "skips or predicates bar.sync 0" in diags[0]["message"]


def test_high1_wraparound_ifelse_unrelated_bar_and_pred_only_bar():
    # 1. Back-edge wraparound TN: read -> write -> bar.sync 0 -> back-edge (no intra-iter w -> bar0 -> r).
    ptx_wrap_tn = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_wrap_tn(.param .u32 n_iters)
        {
            .reg .u32 %r<8>;
            .reg .pred %p<2>;
            .shared .align 16 .b8 s_buf[32];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, s_buf;
        L_head:
            ld.shared.b32 %r3, [%r2];
            st.shared.b32 [%r2], %r1;
            bra L_latch;
        L_latch:
            bar.sync 0;
            add.u32 %r1, %r1, 1;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_head;
            ret;
        }
    """)
    assert _bar_war_diags(ptx_wrap_tn) == []

    # 2. Valid if/else barriers in BOTH arms (plus ping-pong toggle must stay suppressed!).
    ptx_ifelse_pp = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_ifelse_pp(.param .u32 n_iters)
        {
            .reg .u32 %r<8>;
            .reg .pred %p<3>;
            .shared .align 16 .b8 s_pp[64];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, 0;
            mov.u32 %r3, s_pp;
        L_loop:
            shl.b32 %r4, %r2, 2;
            add.u32 %r5, %r3, %r4;
            st.shared.b32 [%r5], %r1;
            setp.eq.u32 %p1, %r1, 0;
            @%p1 bra L_else;
            bar.sync 0;
            bra L_after;
        L_else:
            bar.sync 0;
        L_after:
            ld.shared.b32 %r6, [%r5];
            add.u32 %r1, %r1, 1;
            xor.b32 %r2, %r2, 8;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_loop;
            ret;
        }
    """)
    assert _bar_war_diags(ptx_ifelse_pp) == []

    # 3. Unrelated branch bar.sync 0 must NOT flag a thread-private buffer with no barrier between its own w and r.
    ptx_unrelated = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_unrelated_bar(.param .u32 n_iters)
        {
            .reg .u32 %r<8>;
            .reg .pred %p<3>;
            .shared .align 16 .b8 s_priv[32];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, s_priv;
        L_loop:
            st.shared.b32 [%r2], %r1;
            ld.shared.b32 %r3, [%r2];
            setp.eq.u32 %p1, %r3, 0;
            @%p1 bra L_skip;
            bar.sync 0;
        L_skip:
            add.u32 %r1, %r1, 1;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_loop;
            ret;
        }
    """)
    assert _bar_war_diags(ptx_unrelated) == []

    # 4. Predicated-only bar.sync separating w -> r (no unconditional bar.sync 0 anywhere) IS caught.
    ptx_pred_only = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_pred_only(.param .u32 n_iters)
        {
            .reg .u32 %r<8>;
            .reg .pred %p<3>;
            .shared .align 16 .b8 s_buf[32];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, s_buf;
        L_loop:
            st.shared.b32 [%r2], %r1;
            setp.eq.u32 %p1, %r1, 0;
            @%p1 bar.sync 0;
            ld.shared.b32 %r3, [%r2];
            add.u32 %r1, %r1, 1;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_loop;
            ret;
        }
    """)
    diags = _bar_war_diags(ptx_pred_only)
    assert len(diags) == 1
    assert "skips or predicates bar.sync 0" in diags[0]["message"]


def test_high2_ping_pong_aliases_masks_rem_and_selp():
    # 1. mov alias around xor toggle.
    ptx_xor_alias = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_pp_xor_alias(.param .u32 n_iters)
        {
            .reg .u32 %r<10>;
            .reg .pred %p<2>;
            .shared .align 16 .b8 s_pp[64];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, 0;
            mov.u32 %r3, s_pp;
        L_loop:
            shl.b32 %r4, %r2, 2;
            add.u32 %r5, %r3, %r4;
            st.shared.b32 [%r5], %r1;
            bar.sync 0;
            ld.shared.b32 %r6, [%r5];
            xor.b32 %r7, %r2, 8;
            mov.b32 %r2, %r7;
            add.u32 %r1, %r1, 1;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_loop;
            ret;
        }
    """)
    assert _bar_war_diags(ptx_xor_alias) == []

    # 2. Power-of-2 mask (& 3) with both w and r resolving to root ('s_pp', 0) via setp + selp offsets.
    ptx_selp_pp = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_pp_selp(.param .u32 n_iters)
        {
            .reg .u32 %r<14>;
            .reg .pred %p<3>;
            .shared .align 16 .b8 s_pp[128];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, s_pp;
        L_loop:
            and.b32 %r4, %r1, 3;
            setp.eq.u32 %p1, %r4, 0;
            selp.b32 %r5, 0, 64, %p1;
            selp.b32 %r6, 0, 64, %p1;
            add.u32 %r8, %r2, %r5;
            add.u32 %r9, %r2, %r6;
            st.shared.b32 [%r8], %r1;
            bar.sync 0;
            ld.shared.b32 %r7, [%r9];
            add.u32 %r1, %r1, 1;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_loop;
            ret;
        }
    """)
    assert _bar_war_diags(ptx_selp_pp) == []
    # Non-toggled control (constant offsets -> no pp_regs dep) MUST fire SLK-BAR-002.
    ptx_selp_nopp = ptx_selp_pp.replace("selp.b32 %r5, 0, 64, %p1;", "mov.u32 %r5, 0;").replace(
        "selp.b32 %r6, 0, 64, %p1;", "mov.u32 %r6, 0;"
    )
    assert len(_bar_war_diags(ptx_selp_nopp)) == 1

    # 3. rem % 2 toggle with separate mov alias.
    ptx_rem_pp = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_pp_rem(.param .u32 n_iters)
        {
            .reg .u32 %r<10>;
            .reg .pred %p<2>;
            .shared .align 16 .b8 s_pp[64];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, s_pp;
        L_loop:
            rem.u32 %r3, %r1, 2;
            shl.b32 %r4, %r3, 4;
            add.u32 %r5, %r2, %r4;
            st.shared.b32 [%r5], %r1;
            bar.sync 0;
            ld.shared.b32 %r6, [%r5];
            add.u32 %r7, %r1, 1;
            mov.b32 %r1, %r7;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_loop;
            ret;
        }
    """)
    assert _bar_war_diags(ptx_rem_pp) == []


def test_high3_bar_id_variants_and_named_subgroup_barrier():
    # 1. Unpredicated 1-operand bar.sync 1 and bar.sync %r9 are recognized as full-CTA barriers.
    for bar_stmt in ("bar.sync 1;", "bar.sync %r9;"):
        ptx_bad = textwrap.dedent(f"""\
            .version 8.8
            .target sm_120a
            .address_size 64
            .visible .entry k_bar_id(.param .u32 n_iters)
            {{
                .reg .u32 %r<10>;
                .reg .pred %p<2>;
                .shared .align 16 .b8 s_buf[32];
                ld.param.u32 %r0, [n_iters];
                mov.u32 %r9, 1;
                mov.u32 %r1, 0;
                mov.u32 %r2, s_buf;
            L_loop:
                st.shared.b32 [%r2], %r1;
                {bar_stmt}
                ld.shared.b32 %r3, [%r2];
                add.u32 %r1, %r1, 1;
                setp.lt.u32 %p0, %r1, %r0;
                @%p0 bra L_loop;
                ret;
            }}
        """)
        assert len(_bar_war_diags(ptx_bad)) == 1

    # 2. Predicated 2-operand named subgroup barrier (@%p1 bar.sync 1, 128;) must NOT false-positive.
    ptx_named = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_named_subgroup(.param .u32 n_iters)
        {
            .reg .u32 %r<10>;
            .reg .pred %p<2>;
            .shared .align 16 .b8 s_buf[32];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, s_buf;
        L_loop:
            st.shared.b32 [%r2], %r1;
            bar.sync 0;
            ld.shared.b32 %r3, [%r2];
            setp.eq.u32 %p1, %r3, 0;
            @%p1 bar.sync 1, 128;
            bar.sync 0;
            add.u32 %r1, %r1, 1;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_loop;
            ret;
        }
    """)
    assert _bar_war_diags(ptx_named) == []


def test_high4_intervals_sreg_rejection_tid_base_and_cache_isolation():
    # 1. Overlapping byte interval [4, 8) vs [0, 16) caught; disjoint [16, 20) vs [0, 16) clean.
    ptx_overlap = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_overlap(.param .u32 n_iters)
        {
            .reg .u32 %r<10>;
            .reg .pred %p<2>;
            .extern .shared .align 16 .b8 __dynamic_shmem__0[];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, __dynamic_shmem__0;
        L_loop:
            st.shared.b32 [%r2+4], %r1;
            bar.sync 0;
            ld.shared.v4.b32 {%r3, %r4, %r5, %r6}, [%r2+0];
            add.u32 %r1, %r1, 1;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_loop;
            ret;
        }
    """)
    assert len(_bar_war_diags(ptx_overlap)) == 1
    assert _bar_war_diags(ptx_overlap.replace("[%r2+4]", "[%r2+16]")) == []

    # 2. Same tid-dependent non-arena base register matches across distinct offsets.
    ptx_tid_base = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_tid_base(.param .u32 n_iters)
        {
            .reg .u32 %r<10>;
            .reg .pred %p<2>;
            .shared .align 16 .b8 s_arr[64];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, %tid.x;
            mov.u32 %r2, 0;
            mov.u32 %r3, s_arr;
            mad.lo.u32 %r4, %r1, 4, %r3;
        L_loop:
            st.shared.b32 [%r4+0], %r2;
            bar.sync 0;
            ld.shared.b32 %r5, [%r4+4];
            add.u32 %r2, %r2, 1;
            setp.lt.u32 %p0, %r2, %r0;
            @%p0 bra L_loop;
            ret;
        }
    """)
    assert len(_bar_war_diags(ptx_tid_base)) == 1

    # 3. Special-register roots (%tid.x) must not match each other.
    ptx_sreg = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_sreg(.param .u32 n_iters)
        {
            .reg .u32 %r<8>;
            .reg .pred %p<2>;
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, %tid.x;
            mov.u32 %r2, 0;
        L_loop:
            st.shared.b32 [%r1], %r2;
            bar.sync 0;
            ld.shared.b32 %r3, [%r1];
            add.u32 %r2, %r2, 1;
            setp.lt.u32 %p0, %r2, %r0;
            @%p0 bra L_loop;
            ret;
        }
    """)
    assert _bar_war_diags(ptx_sreg) == []

    # 4. Caller's mad=False address cache must never be mutated by lint_loop_bar_war.
    ins = instructions(ptx_overlap.splitlines()[ptx_overlap.splitlines().index("{"):])
    defs = build_defs(ins)
    blocks, bid, preds = blocks_of(ins)
    caller_cache: dict = {}
    res = lint_loop_bar_war(ins, defs, caller_cache, blocks, bid, preds)
    assert len(res["violations"]) == 1
    assert caller_cache == {}


def test_v2_opcode_widths_mixed_bar_red_and_cvta_not_pp():
    # 1. Disjoint narrow widths (.b16 [0,2) vs [2,4); .b8 [0,1) vs [1,2)) produce 0 diags.
    for st_op, ld_op, r_off in (
        ("st.shared.b16", "ld.shared.b16", 2),
        ("st.shared.b8", "ld.shared.b8", 1),
    ):
        ptx_disj = textwrap.dedent(f"""\
            .version 8.8
            .target sm_120a
            .address_size 64
            .visible .entry k_narrow_disj(.param .u32 n_iters)
            {{
                .reg .u32 %r<8>;
                .reg .pred %p<2>;
                .shared .align 16 .b8 s_n[16];
                ld.param.u32 %r0, [n_iters];
                mov.u32 %r1, 0;
                mov.u32 %r2, s_n;
            L_loop:
                {st_op} [%r2+0], %r1;
                bar.sync 0;
                {ld_op} %r3, [%r2+{r_off}];
                add.u32 %r1, %r1, 1;
                setp.lt.u32 %p0, %r1, %r0;
                @%p0 bra L_loop;
                ret;
            }}
        """)
        assert _bar_war_diags(ptx_disj) == [], f"unexpected FP for {st_op}/{ld_op} +{r_off}"

    # 2. Overlapping wide widths (.b64 [0,8) vs [4,8); .v2.b64 [0,16) vs [8,12)) fire SLK-BAR-002.
    ptx_b64 = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_wide_ov(.param .u32 n_iters)
        {
            .reg .u32 %r<8>;
            .reg .u64 %rd<4>;
            .reg .pred %p<2>;
            .shared .align 16 .b8 s_w[32];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, s_w;
        L_loop:
            st.shared.b32 [%r2+4], %r1;
            bar.sync 0;
            ld.shared.b64 %rd1, [%r2+0];
            add.u32 %r1, %r1, 1;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_loop;
            ret;
        }
    """)
    assert len(_bar_war_diags(ptx_b64)) == 1
    ptx_v2b64 = ptx_b64.replace("[%r2+4]", "[%r2+8]").replace(
        "ld.shared.b64 %rd1, [%r2+0];", "ld.shared.v2.b64 {%rd1, %rd2}, [%r2+0];"
    )
    assert len(_bar_war_diags(ptx_v2b64)) == 1

    # 3. Unconditional bar0 elsewhere + predicated bar.sync separating w -> r (MEDIUM-1).
    ptx_mixed_bar = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_mixed_bar(.param .u32 n_iters)
        {
            .reg .u32 %r<8>;
            .reg .pred %p<3>;
            .shared .align 16 .b8 s_a[32];
            .shared .align 16 .b8 s_b[32];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, s_a;
            mov.u32 %r3, s_b;
        L_loop:
            st.shared.b32 [%r2], %r1;
            setp.eq.u32 %p1, %r1, 0;
            @%p1 bar.sync 0;
            ld.shared.b32 %r4, [%r2];
            @%p1 bra L_tail;
            bar.sync 0;
            st.shared.b32 [%r3], %r1;
        L_tail:
            add.u32 %r1, %r1, 1;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_loop;
            ret;
        }
    """)
    diags_mixed = _bar_war_diags(ptx_mixed_bar)
    assert len(diags_mixed) == 1
    assert "skips or predicates bar.sync 0" in diags_mixed[0]["message"]

    # 4. 3-operand CTA bar.red / barrier.red recognized (4-operand subgroup ignored) (MEDIUM-4).
    for red_stmt in ("bar.red.or.pred %p2, 0, %p1;", "barrier.red.popc.u32 %r4, 0, %p1;"):
        ptx_red = textwrap.dedent(f"""\
            .version 8.8
            .target sm_120a
            .address_size 64
            .visible .entry k_bar_red(.param .u32 n_iters)
            {{
                .reg .u32 %r<8>;
                .reg .pred %p<3>;
                .shared .align 16 .b8 s_buf[32];
                ld.param.u32 %r0, [n_iters];
                mov.u32 %r1, 0;
                mov.u32 %r2, s_buf;
                setp.eq.u32 %p1, %r1, 0;
            L_loop:
                st.shared.b32 [%r2], %r1;
                {red_stmt}
                ld.shared.b32 %r3, [%r2];
                add.u32 %r1, %r1, 1;
                setp.lt.u32 %p0, %r1, %r0;
                @%p0 bra L_loop;
                ret;
            }}
        """)
        assert len(_bar_war_diags(ptx_red)) == 1
    ptx_red4 = ptx_red.replace("barrier.red.popc.u32 %r4, 0, %p1;", "bar.red.or.pred %p2, 1, 128, %p1;")
    assert _bar_war_diags(ptx_red4) == []

    # 5. cvta + not inside ping-pong address chain (MEDIUM-3).
    ptx_cvta_not = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_pp_cvta_not(.param .u32 n_iters)
        {
            .reg .u32 %r<12>;
            .reg .u64 %rd<4>;
            .reg .pred %p<3>;
            .shared .align 16 .b8 s_pp[128];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, s_pp;
        L_loop:
            and.b32 %r4, %r1, 1;
            setp.eq.u32 %p1, %r4, 0;
            not.pred %p2, %p1;
            selp.b32 %r5, 0, 64, %p2;
            add.u32 %r6, %r2, %r5;
            cvta.shared.u64 %rd1, %r6;
            st.shared.b32 [%rd1], %r1;
            bar.sync 0;
            ld.shared.b32 %r7, [%rd1];
            add.u32 %r1, %r1, 1;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_loop;
            ret;
        }
    """)
    assert _bar_war_diags(ptx_cvta_not) == []


def test_medium1_multi_continue_and_medium2_atom_rmw():
    # 1. Multi-continue loop: tail_a skips bar.sync 0 while tail_b executes bar.sync 0.
    ptx_multi = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_multi_continue(.param .u32 n_iters)
        {
            .reg .u32 %r<10>;
            .reg .pred %p<3>;
            .shared .align 16 .b8 s_buf[32];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, s_buf;
        L_head:
            st.shared.b32 [%r2], %r1;
            bar.sync 0;
            ld.shared.b32 %r3, [%r2];
            add.u32 %r1, %r1, 1;
            setp.eq.u32 %p1, %r3, 0;
            @%p1 bra L_head;
            bar.sync 0;
            setp.lt.u32 %p2, %r1, %r0;
            @%p2 bra L_head;
            ret;
        }
    """)
    diags = _bar_war_diags(ptx_multi)
    assert len(diags) == 1
    assert "skips or predicates bar.sync 0" in diags[0]["message"]

    # 2. atom.shared RMW pairs with st.shared, but single atom.shared does not self-pair without intra-iter bar0.
    ptx_atom_pair = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_atom_pair(.param .u32 n_iters)
        {
            .reg .u32 %r<10>;
            .reg .pred %p<2>;
            .shared .align 16 .b8 s_cnt[32];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, s_cnt;
        L_loop:
            st.shared.b32 [%r2], %r1;
            bar.sync 0;
            atom.shared.add.u32 %r3, [%r2], 1;
            add.u32 %r1, %r1, 1;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_loop;
            ret;
        }
    """)
    assert len(_bar_war_diags(ptx_atom_pair)) == 1

    ptx_atom_self = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_atom_self(.param .u32 n_iters)
        {
            .reg .u32 %r<10>;
            .reg .pred %p<2>;
            .shared .align 16 .b8 s_cnt[32];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, s_cnt;
        L_loop:
            atom.shared.add.u32 %r3, [%r2], 1;
            add.u32 %r1, %r1, 1;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_loop;
            ret;
        }
    """)
    assert _bar_war_diags(ptx_atom_self) == []


def test_skips_mbarrier_pipeline_and_ping_pong_and_disjoint_buffers():
    # 1. mbarrier.try_wait pipeline loop is skipped.
    ptx_mbar = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_mbar_loop(.param .u32 n_iters)
        {
            .reg .u32 %r<8>;
            .reg .pred %p<2>;
            .shared .align 16 .b8 s_buf[64];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, s_buf;
        L_loop:
            st.shared.b32 [%r2], %r1;
            bar.sync 0;
            mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r2], 0;
            ld.shared.b32 %r3, [%r2];
            add.u32 %r1, %r1, 1;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_loop;
            ret;
        }
    """)
    assert _bar_war_diags(ptx_mbar) == []

    # 2. Disjoint named buffers (s_a write, s_b read).
    ptx_disjoint = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_disjoint(.param .u32 n_iters)
        {
            .reg .u32 %r<8>;
            .reg .pred %p<2>;
            .shared .align 16 .b8 s_a[32];
            .shared .align 16 .b8 s_b[32];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, s_a;
            mov.u32 %r3, s_b;
        L_loop:
            st.shared.b32 [%r2], %r1;
            bar.sync 0;
            ld.shared.b32 %r4, [%r3];
            add.u32 %r1, %r1, 1;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_loop;
            ret;
        }
    """)
    assert _bar_war_diags(ptx_disjoint) == []

    # 3. Ping-pong double buffer toggled via xor with unconditional bar.sync 0.
    ptx_pp = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_pp(.param .u32 n_iters)
        {
            .reg .u32 %r<8>;
            .reg .pred %p<2>;
            .shared .align 16 .b8 s_pp[64];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, 0;
            mov.u32 %r3, s_pp;
        L_loop:
            shl.b32 %r4, %r2, 2;
            add.u32 %r5, %r3, %r4;
            st.shared.b32 [%r5], %r1;
            bar.sync 0;
            ld.shared.b32 %r6, [%r5];
            add.u32 %r1, %r1, 1;
            xor.b32 %r2, %r2, 8;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_loop;
            ret;
        }
    """)
    assert _bar_war_diags(ptx_pp) == []

    # 4. Ping-pong buffer that STILL skips bar.sync 0 on a path to tail must fail!
    ptx_pp_cond = ptx_pp.replace(
        "    bar.sync 0;\n",
        "    setp.eq.u32 %p1, %r1, 0;\n    @%p1 bra L_skip_bar;\n    bar.sync 0;\nL_skip_bar:\n",
    )
    assert len(_bar_war_diags(ptx_pp_cond)) == 1

    # 5. Distinct offsets within a single arena (__dynamic_shmem__0+0 vs +2080).
    ptx_arena_disjoint = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_arena_disjoint(.param .u32 n_iters)
        {
            .reg .u32 %r<8>;
            .reg .pred %p<2>;
            .extern .shared .align 16 .b8 __dynamic_shmem__0[];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, __dynamic_shmem__0;
        L_loop:
            st.shared.b32 [%r2+0], %r1;
            bar.sync 0;
            ld.shared.b32 %r4, [%r2+2080];
            add.u32 %r1, %r1, 1;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_loop;
            ret;
        }
    """)
    assert _bar_war_diags(ptx_arena_disjoint) == []

    # 6. Catalog failing/fixed examples match rule definition.
    rule = get_rule("SLK-BAR-002")
    assert rule.category == "counts"
    assert rule.default_severity == "error"
    assert len(_bar_war_diags(rule.failing_ptx)) == 1
    assert _bar_war_diags(rule.fixed_ptx) == []


@pytest.mark.parametrize(
    ("step", "mask", "expect_diag"),
    [
        # Strength-reduced shifted masks: lsb(4)=4 is set in mask -> strictly toggles every iter (TN).
        (4, 4, False),
        (4, 12, False),
        (-4, 4, False),
        # Non-toggling masks: lsb(step) is absent from mask -> consecutive iters can collide (TP).
        (1, 4, True),
        (2, 1, True),
        (6, 4, True),
    ],
)
def test_strength_reduced_ping_pong_and_mask(step: int, mask: int, expect_diag: bool):
    # Matches NVVM strength-reduction of `(idx & k) << 2` into `and.b32 %r4, %r1, mask; add.s32 %r1, %r1, step;`.
    ptx = textwrap.dedent(f"""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_pp_sr_mask(.param .u32 n_iters)
        {{
            .reg .u32 %r<10>;
            .reg .pred %p<2>;
            .shared .align 16 .b8 s_red[64];
            ld.param.u32 %r0, [n_iters];
            mov.b32 %r1, 0;
            mov.u32 %r2, s_red;
            mov.u32 %r8, 0;
        L_loop:
            and.b32 %r4, %r1, {mask};
            shl.b32 %r5, %r4, 2;
            add.u32 %r6, %r2, %r5;
            st.shared.b32 [%r6], %r8;
            bar.sync 0;
            ld.shared.b32 %r7, [%r6];
            add.s32 %r1, %r1, {step};
            add.u32 %r8, %r8, 1;
            setp.lt.u32 %p0, %r8, %r0;
            @%p0 bra L_loop;
            ret;
        }}
    """)
    diags = _bar_war_diags(ptx)
    assert len(diags) == (1 if expect_diag else 0), f"step={step}, mask={mask}: {diags}"


def test_pattern_a_tile_refill_pre_write_barrier_tn_and_bypass_tp():
    # Pattern A TN: write inside periodic refill block sits strictly behind an unconditional pre-write bar.sync 0.
    ptx_tn = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_tile_refill_tn(.param .u32 n_iters)
        {
            .reg .u32 %r<10>;
            .reg .pred %p<3>;
            .shared .align 16 .b8 s_cfl[512];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, s_cfl;
        L_head:
            and.b32 %r3, %r1, 127;
            setp.ne.b32 %p1, %r3, 0;
            @%p1 bra L_read;
            bar.sync 0;
            st.shared.b32 [%r2], %r1;
            bar.sync 0;
        L_read:
            ld.shared.b32 %r4, [%r2];
            add.u32 %r1, %r1, 1;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_head;
            ret;
        }
    """)
    assert _bar_war_diags(ptx_tn) == []

    # Pattern A TP: bypassing the pre-write bar.sync 0 directly to write (e.g. `if (c > 0) bar.sync 0;`).
    ptx_tp = ptx_tn.replace(
        "    bar.sync 0;\n    st.shared.b32",
        "    setp.eq.u32 %p2, %r1, 0;\n    @%p2 bra L_write;\n    bar.sync 0;\nL_write:\n    st.shared.b32",
    )
    diags = _bar_war_diags(ptx_tp)
    assert len(diags) == 1
    assert "skips or predicates bar.sync 0" in diags[0]["message"]


def test_pattern_b_uniform_arm_ping_pong_tn_and_bugs_tp():
    # Pattern B TN: s_red ping-pong write -> bar.sync 0 -> read -> toggle inside if (p_span); else never touches s_red.
    ptx_tn = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_arm_pp_tn(.param .u32 n_iters)
        {
            .reg .u32 %r<12>;
            .reg .pred %p<3>;
            .shared .align 16 .b8 s_red[32];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, 0;
            mov.u32 %r3, s_red;
        L_head:
            and.b32 %r4, %r1, 1;
            setp.eq.b32 %p1, %r4, 0;
            @%p1 bra L_else;
            shl.b32 %r5, %r2, 2;
            add.u32 %r6, %r3, %r5;
            st.shared.b32 [%r6], %r1;
            bar.sync 0;
            ld.shared.b32 %r7, [%r6];
            sub.s32 %r2, 4, %r2;
            bra L_latch;
        L_else:
            add.u32 %r8, %r1, 1;
        L_latch:
            add.u32 %r1, %r1, 1;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_head;
            ret;
        }
    """)
    assert _bar_war_diags(ptx_tn) == []

    # Pattern B TP 1: skipping bar.sync 0 between w and r inside the arm MUST still fail.
    ptx_tp_nobar = ptx_tn.replace(
        "    bar.sync 0;\n",
        "    setp.eq.u32 %p2, %r1, 2;\n    @%p2 bra L_after_bar;\n    bar.sync 0;\nL_after_bar:\n",
    )
    assert len(_bar_war_diags(ptx_tp_nobar)) == 1

    # Pattern B TP 2: skipping the bank toggle after r inside the arm MUST still fail.
    ptx_tp_skiptoggle = ptx_tn.replace(
        "    sub.s32 %r2, 4, %r2;\n",
        "    setp.eq.u32 %p2, %r1, 2;\n    @%p2 bra L_latch;\n    sub.s32 %r2, 4, %r2;\n",
    )
    assert len(_bar_war_diags(ptx_tp_skiptoggle)) == 1

    # Pattern B TP 3: non-toggled write to s_red inside else arm MUST still fail.
    ptx_tp_else_write = ptx_tn.replace(
        "    add.u32 %r8, %r1, 1;\n",
        "    st.shared.b32 [%r3], %r1;\n",
    )
    assert len(_bar_war_diags(ptx_tp_else_write)) == 1


def test_pattern_b_high1_latch_head_and_inner_double_toggle_tp():
    base = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_arm_pp_h1(.param .u32 n_iters)
        {
            .reg .u32 %r<12>;
            .reg .pred %p<3>;
            .shared .align 16 .b8 s_red[32];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, 0;
            mov.u32 %r3, s_red;
        L_head:
            and.b32 %r4, %r1, 1;
            setp.eq.b32 %p1, %r4, 0;
            @%p1 bra L_else;
            shl.b32 %r5, %r2, 2;
            add.u32 %r6, %r3, %r5;
            st.shared.b32 [%r6], %r1;
            bar.sync 0;
            ld.shared.b32 %r7, [%r6];
            sub.s32 %r2, 4, %r2;
            bra L_latch;
        L_else:
            add.u32 %r8, %r1, 1;
        L_latch:
            add.u32 %r1, %r1, 1;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_head;
            ret;
        }
    """)
    assert _bar_war_diags(base) == []

    # 1. Toggle moved to L_latch (runs on barrier-free else iterations -> bank wraps back!).
    ptx_latch = base.replace("    sub.s32 %r2, 4, %r2;\n", "").replace(
        "L_latch:\n    add.u32 %r1, %r1, 1;\n",
        "L_latch:\n    sub.s32 %r2, 4, %r2;\n    add.u32 %r1, %r1, 1;\n",
    )
    assert len(_bar_war_diags(ptx_latch)) == 1

    # 2. Toggle moved to L_head (runs on barrier-free else iterations -> bank wraps back!).
    ptx_head = base.replace("    sub.s32 %r2, 4, %r2;\n", "").replace(
        "L_head:\n    and.b32 %r4, %r1, 1;\n",
        "L_head:\n    sub.s32 %r2, 4, %r2;\n    and.b32 %r4, %r1, 1;\n",
    )
    assert len(_bar_war_diags(ptx_head)) == 1

    # 3. Inner-loop double-toggle (toggle can reach itself along an intra-iteration barrier-free path).
    ptx_inner = base.replace(
        "    sub.s32 %r2, 4, %r2;\n",
        "L_tog:\n    sub.s32 %r2, 4, %r2;\n    setp.lt.u32 %p2, %r1, 2;\n    @%p2 bra L_tog;\n",
    )
    assert len(_bar_war_diags(ptx_inner)) == 1


def test_ping_pong_high2_predicated_and_bypassed_alias_toggles_tp():
    arm_base = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_arm_pp_h2(.param .u32 n_iters)
        {
            .reg .u32 %r<12>;
            .reg .pred %p<3>;
            .shared .align 16 .b8 s_red[32];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, 0;
            mov.u32 %r3, s_red;
        L_head:
            and.b32 %r4, %r1, 1;
            setp.eq.b32 %p1, %r4, 0;
            @%p1 bra L_else;
            setp.ne.b32 %p2, %r1, 2;
            shl.b32 %r5, %r2, 2;
            add.u32 %r6, %r3, %r5;
            st.shared.b32 [%r6], %r1;
            bar.sync 0;
            ld.shared.b32 %r7, [%r6];
            sub.s32 %r2, 4, %r2;
            bra L_latch;
        L_else:
            add.u32 %r8, %r1, 1;
        L_latch:
            add.u32 %r1, %r1, 1;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_head;
            ret;
        }
    """)
    # (a) If-converted predicated sub.s32.
    ptx_pred_sub = arm_base.replace("    sub.s32 %r2, 4, %r2;\n", "    @!%p2 sub.s32 %r2, 4, %r2;\n")
    assert len(_bar_war_diags(ptx_pred_sub)) == 1

    # (b) Predicated commit mov.b32 fed by unpredicated xor.b32.
    ptx_pred_mov = arm_base.replace(
        "    sub.s32 %r2, 4, %r2;\n",
        "    xor.b32 %r9, %r2, 4;\n    @!%p2 mov.b32 %r2, %r9;\n",
    )
    assert len(_bar_war_diags(ptx_pred_mov)) == 1

    # (c) Predicated xor.b32 feeding unpredicated mov.b32.
    ptx_pred_xor_mov = arm_base.replace(
        "    sub.s32 %r2, 4, %r2;\n",
        "    @!%p2 xor.b32 %r9, %r2, 4;\n    mov.b32 %r2, %r9;\n",
    )
    assert len(_bar_war_diags(ptx_pred_xor_mov)) == 1

    # (d) Branched-around xor.b32 (separate block) feeding unpredicated mov.b32.
    ptx_branch_xor_mov = arm_base.replace(
        "    sub.s32 %r2, 4, %r2;\n",
        "    @%p2 bra L_skip_xor;\n    xor.b32 %r9, %r2, 4;\nL_skip_xor:\n    mov.b32 %r2, %r9;\n",
    )
    assert len(_bar_war_diags(ptx_branch_xor_mov)) == 1

    # (e) Predicated @%p1 xor.b32 in an unconditional-bar.sync 0 loop.
    ptx_uncond_pred_xor = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_pp_pred_xor(.param .u32 n_iters)
        {
            .reg .u32 %r<8>;
            .reg .pred %p<2>;
            .shared .align 16 .b8 s_pp[64];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, 0;
            mov.u32 %r3, s_pp;
        L_loop:
            shl.b32 %r4, %r2, 2;
            add.u32 %r5, %r3, %r4;
            st.shared.b32 [%r5], %r1;
            bar.sync 0;
            ld.shared.b32 %r6, [%r5];
            setp.eq.u32 %p1, %r1, 0;
            @%p1 xor.b32 %r2, %r2, 8;
            add.u32 %r1, %r1, 1;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_loop;
            ret;
        }
    """)
    assert len(_bar_war_diags(ptx_uncond_pred_xor)) == 1


def test_v2_split_copy_endpoints_and_barrier_inner_toggle_cycles_tp():
    arm_base = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_arm_pp_v2(.param .u32 n_iters)
        {
            .reg .u32 %r<14>;
            .reg .pred %p<3>;
            .shared .align 16 .b8 s_red[32];
            ld.param.u32 %r0, [n_iters];
            mov.u32 %r1, 0;
            mov.u32 %r2, 0;
            mov.u32 %r3, s_red;
        L_head:
            and.b32 %r4, %r1, 1;
            setp.eq.b32 %p1, %r4, 0;
            @%p1 bra L_else;
            setp.ne.b32 %p2, %r1, 2;
            __ARM_BODY__
            bra L_latch;
        L_else:
            add.u32 %r8, %r1, 1;
        L_latch:
            add.u32 %r1, %r1, 1;
            setp.lt.u32 %p0, %r1, %r0;
            @%p0 bra L_head;
            ret;
        }
    """)
    # HIGH-1 (a): xor; st [old]; bar.sync 0; mov; ld [new].
    body_a = (
        "xor.b32 %r9, %r2, 4;\n"
        "    shl.b32 %r5, %r2, 2;\n"
        "    add.u32 %r6, %r3, %r5;\n"
        "    st.shared.b32 [%r6], %r1;\n"
        "    bar.sync 0;\n"
        "    mov.b32 %r2, %r9;\n"
        "    shl.b32 %r10, %r2, 2;\n"
        "    add.u32 %r11, %r3, %r10;\n"
        "    ld.shared.b32 %r7, [%r11];"
    )
    assert len(_bar_war_diags(arm_base.replace("__ARM_BODY__", body_a))) == 1

    # HIGH-1 (b): xor; st [old]; mov; bar.sync 0; ld [new].
    body_b = (
        "xor.b32 %r9, %r2, 4;\n"
        "    shl.b32 %r5, %r2, 2;\n"
        "    add.u32 %r6, %r3, %r5;\n"
        "    st.shared.b32 [%r6], %r1;\n"
        "    mov.b32 %r2, %r9;\n"
        "    bar.sync 0;\n"
        "    shl.b32 %r10, %r2, 2;\n"
        "    add.u32 %r11, %r3, %r10;\n"
        "    ld.shared.b32 %r7, [%r11];"
    )
    assert len(_bar_war_diags(arm_base.replace("__ARM_BODY__", body_b))) == 1

    # HIGH-1 (c): st [old]; bar.sync 0; xor; ld [temp]; mov.
    body_c = (
        "shl.b32 %r5, %r2, 2;\n"
        "    add.u32 %r6, %r3, %r5;\n"
        "    st.shared.b32 [%r6], %r1;\n"
        "    bar.sync 0;\n"
        "    xor.b32 %r9, %r2, 4;\n"
        "    shl.b32 %r10, %r9, 2;\n"
        "    add.u32 %r11, %r3, %r10;\n"
        "    ld.shared.b32 %r7, [%r11];\n"
        "    mov.b32 %r2, %r9;"
    )
    assert len(_bar_war_diags(arm_base.replace("__ARM_BODY__", body_c))) == 1

    # HIGH-2 (1-block barrier-containing inner loop): L_inner: bar.sync 0; ld; sub; bra L_inner.
    body_inner1 = (
        "shl.b32 %r5, %r2, 2;\n"
        "    add.u32 %r6, %r3, %r5;\n"
        "    st.shared.b32 [%r6], %r1;\n"
        "L_inner:\n"
        "    bar.sync 0;\n"
        "    ld.shared.b32 %r7, [%r6];\n"
        "    sub.s32 %r2, 4, %r2;\n"
        "    @%p2 bra L_inner;"
    )
    assert len(_bar_war_diags(arm_base.replace("__ARM_BODY__", body_inner1))) == 1

    # HIGH-2 (2-block barrier-containing inner loop): L_inner_bar: bar.sync 0; ld; L_inner_tog: sub; bra L_inner_bar.
    body_inner2 = (
        "shl.b32 %r5, %r2, 2;\n"
        "    add.u32 %r6, %r3, %r5;\n"
        "    st.shared.b32 [%r6], %r1;\n"
        "L_inner_bar:\n"
        "    bar.sync 0;\n"
        "    ld.shared.b32 %r7, [%r6];\n"
        "L_inner_tog:\n"
        "    sub.s32 %r2, 4, %r2;\n"
        "    @%p2 bra L_inner_bar;"
    )
    assert len(_bar_war_diags(arm_base.replace("__ARM_BODY__", body_inner2))) == 1


def test_bsearch_scalar_broadcast_backedge_war_tp_and_tn():
    # 12-iteration binary-search loop (`while it < 12:`): threads write s_hist[tid],
    # bar.sync 0, all threads broadcast-read s_hist[0], update [lo, hi), and loop back
    # without a second bar.sync 0 before s_hist[tid] is overwritten (TP -> 1 error).
    ptx_bad = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        .visible .entry k_bsearch_hist_war(.param .u32 target)
        {
            .reg .u32 %r<16>;
            .reg .pred %p<2>;
            .shared .align 16 .b8 s_hist[1024];
            ld.param.u32 %r0, [target];
            mov.u32 %r1, %tid.x;
            mov.u32 %r2, s_hist;
            mad.lo.u32 %r3, %r1, 4, %r2;
            mov.u32 %r4, 0;
            mov.u32 %r5, 4096;
            mov.u32 %r6, 0;
        L_bsearch:
            add.u32 %r7, %r4, %r5;
            shr.u32 %r8, %r7, 1;
            setp.lt.u32 %p1, %r1, %r8;
            selp.u32 %r9, 1, 0, %p1;
            st.shared.u32 [%r3], %r9;
            bar.sync 0;
            ld.shared.u32 %r10, [%r2];
            setp.lt.u32 %p1, %r10, %r0;
            selp.u32 %r4, %r8, %r4, %p1;
            selp.u32 %r5, %r5, %r8, %p1;
            add.u32 %r6, %r6, 1;
            setp.lt.u32 %p0, %r6, 12;
            @%p0 bra L_bsearch;
            ret;
        }
    """)
    diags = _bar_war_diags(ptx_bad)
    assert len(diags) == 1
    assert diags[0]["severity"] == "error"
    assert "s_hist+0" in diags[0]["message"]
    assert "no bar.sync 0 guards the back-edge" in diags[0]["message"]
    assert verdict(lint_text(ptx_bad)) == "fail"

    # Adding a second bar.sync 0 before the back-edge closes the WAR race (TN -> 0 errors).
    ptx_fixed = ptx_bad.replace(
        "    setp.lt.u32 %p0, %r6, 12;\n    @%p0 bra L_bsearch;\n",
        "    bar.sync 0;\n    setp.lt.u32 %p0, %r6, 12;\n    @%p0 bra L_bsearch;\n",
    )
    assert ptx_fixed != ptx_bad
    assert _bar_war_diags(ptx_fixed) == []


