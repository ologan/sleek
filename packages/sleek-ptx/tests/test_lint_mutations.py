# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Mutations of clean PTX: each removed fence, barrier, commit or wait is caught by the fence lint."""
import re

from sleek_ptx import fence_lint as fl

SYNTHETIC_FENCED_TMA_PTX = """
.visible .entry k_tma_test(.param .u64 p0)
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


SYNTHETIC_CP_ASYNC_PTX = """
.visible .entry k_cp_test(.param .u64 p0)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    cp.async.cg.shared.global [%r1], [%rd1], 16;
    cp.async.commit_group;
    cp.async.wait_group 0;
    bar.sync 0;
    ld.shared.b32 %r2, [%r1];
    bar.sync 0;
    cp.async.cg.shared.global [%r1], [%rd1], 16;
    cp.async.commit_group;
    cp.async.wait_group 0;
    bar.sync 0;
    ret;
}
"""


def test_every_stripped_fence_barrier_commit_or_wait_is_caught():
    """Strip each safety fence, barrier, commit or wait from clean PTX: the lint catches every one."""
    # Baseline clean TMA PTX must PASS with warp_sync
    reps_clean = fl.lint_text(SYNTHETIC_FENCED_TMA_PTX)
    assert fl.verdict(reps_clean) == "pass", f"Clean TMA PTX unexpectedly failed lint: {reps_clean}"
    assert reps_clean[0]["releases"] == 1 and reps_clean[0]["warp_synced"] == 1

    # Mutation 1: strip fence.proxy.async -> MUST FAIL!
    mut_no_fence = re.sub(r".*fence\.proxy\.async.*\n", "", SYNTHETIC_FENCED_TMA_PTX)
    assert fl.verdict(fl.lint_text(mut_no_fence)) == "fail", "fence_lint FAILED to catch stripped fence.proxy.async!"

    # Mutation 2: strip bar.warp.sync -> must flag missing warp sync
    mut_no_ws = re.sub(r".*bar\.warp\.sync.*\n", "", SYNTHETIC_FENCED_TMA_PTX)
    reps_no_ws = fl.lint_text(mut_no_ws)
    assert reps_no_ws[0]["warp_synced"] == 0, f"fence_lint FAILED to flag stripped bar.warp.sync: {reps_no_ws}"

    # Baseline clean cp.async PTX must PASS
    reps_cp = fl.lint_text(SYNTHETIC_CP_ASYNC_PTX)
    assert fl.verdict(reps_cp) == "pass", f"Clean cp.async PTX failed lint: {reps_cp}"

    # Mutation 3: strip cp.async.commit_group -> MUST FAIL!
    mut_no_commit = SYNTHETIC_CP_ASYNC_PTX.replace("cp.async.commit_group;\n", "", 1)
    assert fl.verdict(fl.lint_text(mut_no_commit)) == "fail", "fence_lint FAILED to catch stripped cp.async.commit_group!"

    # Mutation 4: strip cp.async.wait_group 0 -> MUST FAIL!
    mut_no_wait = SYNTHETIC_CP_ASYNC_PTX.replace("cp.async.wait_group 0;\n", "", 1)
    assert fl.verdict(fl.lint_text(mut_no_wait)) == "fail", "fence_lint FAILED to catch stripped cp.async.wait_group!"

    # Mutation 5: strip bar.sync 0 between wait_group and ld.shared -> MUST FAIL!
    mut_no_bar1 = SYNTHETIC_CP_ASYNC_PTX.replace("    bar.sync 0;\n", "", 1)
    assert fl.verdict(fl.lint_text(mut_no_bar1)) == "fail", "fence_lint FAILED to catch missing bar.sync before ld.shared!"

    # Mutation 6: strip bar.sync 0 between ld.shared and refill -> MUST FAIL!
    parts = SYNTHETIC_CP_ASYNC_PTX.split("    bar.sync 0;\n")
    mut_no_bar2 = parts[0] + "    bar.sync 0;\n" + parts[1] + parts[2] + "    bar.sync 0;\n" + parts[3]
    assert fl.verdict(fl.lint_text(mut_no_bar2)) == "fail", "fence_lint FAILED to catch missing bar.sync before refill!"
