# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The fence lint's count rule: arrival and byte counts of mbarrier phases.

The kernels are ``data/bulk_two_phase.ptx`` (one mbarrier, two phases, two 1-D bulk copies in each, armed by thread 0
for the sum of their sizes) and ``data/bulk_ring.ptx`` (a constant byte count against a ``min()``-sized copy, elected
and per-warp arrivals), as in ``test_lint_forms.py``.  The faults are made in the text: the barrier expects 16 bytes more
than the copies deliver; it is initialised for 2 arrivals and one comes.  A count is refused only when it is provably
wrong: the same terms with another constant, or a known number of single-thread arrivals that differs from the init
count.  What the evaluator cannot equate (a size computed through ``min`` or a load, a copy of variable size missing,
an elected or cluster-wide arrival) is unproven, never refused: the lint keeps its verdict there.
"""
import os

from sleek_ptx import fence_lint as fl

HERE = os.path.join(os.path.dirname(__file__), "data")


def load(name):
    with open(os.path.join(HERE, name + ".ptx")) as f:
        return f.read()


TWO = load("bulk_two_phase")
EXPECT = "mbarrier.arrive.expect_tx.shared.b64 \t%rd12, [%r4], %r8;"       # the first phase: w1 + w2 (%r8 = %r1 + %r2)
INIT_ONE = "mov.b32 \t%r7, 1;\n\tmbarrier.init.shared.b64 \t[%r4], %r7;"


def two_report(text):
    reps = fl.lint_text(text)
    rep = next(r for r in reps if r["function"] == "bulk_two_phase")
    return rep, fl.verdict(reps), [w for _, _, w in fl.reasons(reps)]


def edit(old, new):
    assert TWO.count(old) == 1, old
    return TWO.replace(old, new)


def test_the_two_phase_counts_are_proven():
    rep, v, why = two_report(TWO)
    assert v == "pass" and why == []
    assert rep["counts"] == {"bytes": {"proven": 2, "unproven": 0}, "arrivals": {"proven": 2, "unproven": 0}, "refused": []}


def test_a_byte_count_over_the_copies_is_refused():
    rep, v, why = two_report(edit(EXPECT, "add.s32 \t%r900, %r8, 16;\n\t" + EXPECT.replace("%r8;", "%r900;")))
    assert v == "fail"
    assert [w for _, w in rep["counts"]["refused"]] == ["expect_tx byte count +16 bytes against the copies completing on the barrier"]
    assert any("+16 bytes" in w for w in why)


def test_a_byte_count_under_the_copies_is_refused():
    rep, v, _ = two_report(edit(EXPECT, "add.s32 \t%r900, %r8, -4;\n\t" + EXPECT.replace("%r8;", "%r900;")))
    assert v == "fail" and [w for _, w in rep["counts"]["refused"]][0].startswith("expect_tx byte count -4 bytes")


def test_an_arrival_count_no_phase_meets_is_refused():
    rep, v, why = two_report(edit(INIT_ONE, INIT_ONE.replace("%r7, 1;", "%r7, 2;")))
    assert v == "fail"
    assert [w for _, w in rep["counts"]["refused"]] == ["mbarrier.init arrival count 2 but 1 arrival(s) of one thread reach it in "
                                                        "a phase"] * 2       # both phases of the barrier
    assert rep["counts"]["arrivals"]["proven"] == 0


def test_terms_the_evaluator_cannot_equate_are_unproven_not_refused():
    # the expected bytes from a load: nothing to compare the copies' sizes with
    rep, v, _ = two_report(edit("add.s32 \t%r8, %r1, %r2;", "ld.shared.u32 \t%r8, [%r4];"))
    assert v == "pass" and rep["counts"]["refused"] == [] and rep["counts"]["bytes"] == {"proven": 1, "unproven": 1}
    # the second copy missing: the remainder is w2, which may be 0 (a real fault the rule cannot prove; a debug build's
    # watchdog catches it on the GPU)
    copy2 = "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes \t[%r6], [%rd10], %r2, [%r4];"
    rep, v, _ = two_report(edit(copy2, "// removed"))
    assert rep["counts"]["refused"] == [] and rep["counts"]["bytes"]["unproven"] == 1


def test_an_arrival_by_threads_not_proven_single_is_unproven():
    """The arrive moved out from under thread 0's guard: how many threads arrive is not known, so the count is not judged."""
    text = edit("@%p1 bra \t$L__first_armed;\n\tadd.s32 \t%r8, %r1, %r2;\n\t" + EXPECT,
                EXPECT.replace("%rd12, [%r4], %r8;", "%rd12, [%r4], %r900;") + "\n\t@%p1 bra \t$L__first_armed;\n\tadd.s32 \t%r8, %r1, %r2;")
    rep, _, _ = two_report(text)
    assert rep["counts"]["refused"] == [] and rep["counts"]["arrivals"]["proven"] == 1 and rep["counts"]["arrivals"]["unproven"] == 1


GUARD = "@%p1 bra \t$L__first_armed;"            # the first arming runs when %p1 (setp.ne tid.x, 0) is false


def test_a_guard_carried_through_a_phi_still_proves_one_thread():
    """A debug build that arms under `(tid == 0) & (a wait completed)` reaches ptxas as a predicate set by mov.pred on
    each exit of the bounded wait.  Every definition implying thread 0 (a constant that can never run the arming
    counts) proves it."""
    rep, v, _ = two_report(edit(GUARD, "mov.pred \t%p900, -1;\n\tmov.pred \t%p900, %p1;\n\t@%p900 bra \t$L__first_armed;"))
    assert v == "pass" and rep["counts"]["arrivals"] == {"proven": 2, "unproven": 0}


def test_a_phi_with_one_definition_that_lets_every_thread_through_is_unproven():
    rep, v, _ = two_report(edit(GUARD, "mov.pred \t%p900, 0;\n\tmov.pred \t%p900, %p1;\n\t@%p900 bra \t$L__first_armed;"))
    assert rep["counts"]["refused"] == [] and rep["counts"]["arrivals"] == {"proven": 1, "unproven": 1}


def test_the_second_phase_is_proven_through_and_pred():
    """The second arming runs under `and.pred (tid == 0), (the first wait completed)`; with the thread test dropped
    from it, that phase's arrival is unproven."""
    rep, _, _ = two_report(edit("and.pred \t%p7, %p6, %p5;", "and.pred \t%p7, %p5, %p5;"))
    assert rep["counts"]["refused"] == [] and rep["counts"]["arrivals"] == {"proven": 1, "unproven": 1}


def test_the_ring_stays_outside_the_rule():
    """The blind spot that stays: the ring's expected bytes are a constant, its copy's size is computed through min();
    its arrivals are elected (elect.sync) or by one lane of each warp. Nothing is refused, nothing proven; the order
    lint's verdict is unchanged."""
    reps = fl.lint_text(load("bulk_ring"))
    c = reps[0]["counts"]
    assert fl.verdict(reps) == "pass" and c["refused"] == []
    assert c["bytes"]["proven"] == 0 and c["arrivals"]["proven"] == 0 and c["bytes"]["unproven"] > 0
