# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for the unified PTX parser (_parse), CFG/dataflow helpers (_cfg), and split lint modules."""
from __future__ import annotations

import textwrap

import sleek_ptx
from sleek_ptx import _cfg, _forms, _parse, _pdl, fence_lint as fl, ptx_fingerprint as pf


def test_block_comments_stripped_in_fence_lint_and_fingerprint(tmp_path):
    """A /* ... */ block comment hiding a fake fence or fake .entry must never fool fence_lint or fingerprint."""
    ptx = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
        /*
         * .visible .entry commented_out_kernel(.param .u64 p0) {
         *     ret;
         * }
         */
        .visible .entry real_kernel(.param .u64 p0)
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
            /* fence.proxy.async.shared::cta; */
            bar.warp.sync 0xffffffff;
            mbarrier.arrive.shared::cta.b64 %rd3, [%r2];
            ret;
        }
    """)
    fns = fl.functions(ptx)
    assert [name for name, _ in fns] == ["real_kernel"]
    reps = fl.lint_text(ptx)
    assert len(reps) == 1
    assert fl.verdict(reps) == "fail"
    assert any("fence.proxy.async" in w for _, _, w in fl.reasons(reps))

    p = tmp_path / "commented.ptx"
    p.write_text(ptx, encoding="utf-8")
    fp = pf.fingerprint(str(p))
    assert list(fp) == ["real_kernel"]
    assert fp["real_kernel"]["classes"]["fence"] == 0


def test_double_colon_qualifiers_never_misparsed_as_labels():
    """Identifiers followed by '::' must be kept as instructions, while single ':' identifiers are labels."""
    body = [
        "{",
        "L_start:",
        "    shared::cta %r1, %r2;",
        "    L_inline: fence.proxy.async.shared::cta;",
        "    mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r1], 0;",
        "    ret;",
        "}",
    ]
    ins = _parse.instructions(body)
    labels = [txt for _, kind, txt in ins if kind == "label"]
    ops = [_parse.opcode_of(txt) for _, kind, txt in ins if kind == "ins"]
    assert labels == ["L_start", "L_inline"]
    assert ops == [
        "shared::cta",
        "fence.proxy.async.shared::cta",
        "mbarrier.try_wait.parity.shared::cta.b64",
        "ret",
    ]
    stmts = _parse.statements(body)
    assert [_parse.opcode_of(s) for s in stmts] == ops


def test_prototypes_and_same_line_braces_parse_identically(tmp_path):
    """Extern prototypes are skipped cleanly, and same-line '{' yields identical hashes to next-line '{'."""
    proto = ".extern .func (.param .b32 rv) ext_fn(.param .b32 x);\n"
    same_line = textwrap.dedent("""\
        .version 8.8
        .target sm_120a
        .address_size 64
    """) + proto + textwrap.dedent("""\
        .visible .entry k_brace(.param .u64 p0) {
            .reg .u64 %rd<2>;
            ld.param.u64 %rd0, [p0];
            ret;
        }
    """)
    next_line = same_line.replace(") {", ")\n{")

    assert [n for n, _ in fl.functions(same_line)] == ["k_brace"]
    assert [n for n, _ in fl.functions(next_line)] == ["k_brace"]
    assert fl.instructions(fl.functions(same_line)[0][1]) == fl.instructions(fl.functions(next_line)[0][1])

    p1 = tmp_path / "same.ptx"
    p2 = tmp_path / "next.ptx"
    p1.write_text(same_line, encoding="utf-8")
    p2.write_text(next_line, encoding="utf-8")
    fp1 = pf.fingerprint(str(p1))["k_brace"]
    fp2 = pf.fingerprint(str(p2))["k_brace"]
    assert (fp1["hash_raw"], fp1["hash_norm"], fp1["hash_bag"]) == (
        fp2["hash_raw"],
        fp2["hash_norm"],
        fp2["hash_bag"],
    )


def test_cfg_preds_succs_empty_and_backward_reaches():
    """Verify _preds/_succs inversion, empty CFG handling, and _backward_reaches with cycles & mid-barrier."""
    succ = [{1, 2}, {3}, {3}, {1}]
    preds = _cfg._preds(succ)
    assert preds == [set(), {0, 3}, {0}, {1, 2}]
    assert _cfg._succs(preds) == succ

    assert _cfg.blocks_of([]) == ([], {}, [])
    assert _cfg._forward([], [], [], False, lambda s, i, r: s, lambda a, b: a or b) == set()

    # Loop where one branch omits bar.warp.sync between fence and arrive, and another has no fence at all
    ins = _parse.instructions([
        "{",
        "    ld.shared.b32 %r1, [%r2];",
        "    @%p1 bra L_nofence;",
        "    fence.proxy.async.shared::cta;",
        "    @%p2 bra L_release;",
        "    bar.warp.sync 0xffffffff;",
        "    bra L_release;",
        "L_nofence:",
        "    nop;",
        "L_release:",
        "    mbarrier.arrive.shared::cta.b64 %rd1, [%r3];",
        "    ret;",
        "}",
    ])
    blocks, bid, bpreds = _cfg.blocks_of(ins)
    rel_idx = next(i for i, (_, k, st) in enumerate(ins) if k == "ins" and st.startswith("mbarrier.arrive"))
    hits, mid_missing = _cfg._backward_reaches(
        ins,
        blocks,
        bid,
        bpreds,
        rel_idx,
        barrier=_parse.FENCE.match,
        target=_parse.READ.match,
        mid=_parse.WARPSYNC.match,
    )
    assert len(hits) == 1 and ins[hits[0]][2].startswith("ld.shared")
    assert mid_missing is True


def test_forms_precomputed_bid_matches_default():
    """_forms.lint_forms produces identical output whether bid is precomputed or omitted."""
    ptx = textwrap.dedent("""\
        .visible .entry k_bulk(.param .u64 p0)
        {
            mov.b32 %r1, smem;
            add.s32 %r2, %r1, 128;
            mbarrier.arrive.expect_tx.shared.b64 %rd1, [%r1], 64;
            cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r2], [%rd2], 64, [%r1];
            mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r1], 0;
            ld.shared.b32 %r3, [%r2];
            ret;
        }
    """)
    _, body = fl.functions(ptx)[0]
    ins = fl.instructions(body)
    defs, cache = fl.build_defs(ins), {}
    blocks, bid, preds = fl.blocks_of(ins)
    full = {("smem", 0)}
    with_bid = _forms.lint_forms(ins, defs, cache, blocks, preds, full, set(), bid=bid)
    without_bid = _forms.lint_forms(ins, defs, cache, blocks, preds, full, set())
    assert with_bid == without_bid
    assert with_bid["bulk"]["fills"] == 1 and with_bid["bulk"]["violations"] == []


def test_pdl_loops_and_unreachable_blocks():
    """PDL forward dataflow accepts wait-before-loop and unreachable blocks, rejects wait-after-read in loop."""
    loop_ok = textwrap.dedent("""\
        .visible .entry k_loop_ok(.param .u64 p0) {
            griddepcontrol.wait;
        L_loop:
            ld.global.f32 %f1, [%rd1];
            @%p1 bra L_loop;
            griddepcontrol.launch_dependents;
            ret;
        L_dead:
            ld.global.f32 %f2, [%rd2];
            ret;
        }
    """)
    rep_ok = _pdl.pdl_lint_text(loop_ok)
    assert rep_ok["verdict"] == "pass" and rep_ok["entry_wait_ok"] is True

    loop_bad = textwrap.dedent("""\
        .visible .entry k_loop_bad(.param .u64 p0) {
        L_loop:
            ld.global.f32 %f1, [%rd1];
            griddepcontrol.wait;
            @%p1 bra L_loop;
            griddepcontrol.launch_dependents;
            ret;
        }
    """)
    rep_bad = _pdl.pdl_lint_text(loop_bad)
    assert rep_bad["verdict"] == "fail" and rep_bad["entry_wait_ok"] is False


def test_backwards_compatible_public_exports():
    """All public symbols on sleek_ptx and sleek_ptx.fence_lint remain exported."""
    for name in ("lint_text", "pdl_lint_text", "reasons", "verdict", "async_free", "lint_accepts"):
        assert hasattr(sleek_ptx, name), name
        assert hasattr(fl, name), name
    for name in (
        "functions",
        "instructions",
        "opcode",
        "operands",
        "blocks_of",
        "build_defs",
        "evaluate",
        "key_of",
        "Lin",
        "terms",
        "lint_forms",
        "lint_counts",
        "lint_tcgen05",
        "lint_pdl",
        "lint_function",
        "_preds",
        "_succs",
        "_forward",
        "_backward_reaches",
        "_dominators",
    ):
        assert hasattr(fl, name), name
