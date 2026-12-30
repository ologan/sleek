# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Structured rule catalog for ``sleek-ptx`` static verification. Standard library only.

Every check emitted by ``sleek-ptx lint`` and ``sleek-ptx check`` maps to a stable rule ID:

  * ``SLK-FENCE-001``..``006``   -- async proxy fence, warp sync, staged copy, and tensormap fence rules
  * ``SLK-COUNT-001``..``002``   -- mbarrier transaction byte-count and arrival-count proofs
  * ``SLK-MBAR-001``             -- zero-count ``mbarrier.init`` and un-elected single-thread issue
  * ``SLK-BAR-001``..``002``       -- named barrier count uniformity, divergent early exit & loop back-edge WAR race
  * ``SLK-TCGEN05-001``..``009`` -- Blackwell SM100/SM103 ``tcgen05`` / TMEM safety rules
  * ``SLK-PDL-001``..``003``     -- Programmatic Dependent Launch (``griddepcontrol``) ordering & drain rules
  * ``SLK-ISA-001``              -- Blackwell target-family ISA mismatch, ``cutlass`` spill hazard, and dropped PDL
  * ``SLK-SPILL-001``            -- device ELF / ``ptxas`` local-memory stack-spill ceiling
  * ``SLK-AGENT-001``..``002``   -- opt-in (``--anti-hack``) PTX integrity / anti-reward-hacking rules
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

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

_CLEAN_COUNT_PTX = """\
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_counts(.param .u64 p0)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    .reg .pred %p<2>;
    .shared .align 16 .b8 smem[256];
    mov.u32 %r0, %tid.x;
    setp.ne.u32 %p0, %r0, 0;
    mov.b32 %r1, smem;
    add.s32 %r2, %r1, 64;
    @%p0 bra L_init_done;
    mbarrier.init.shared.b64 [%r1], 1;
L_init_done:
    bar.sync 0;
    @%p0 bra L_arm_done;
    mbarrier.arrive.expect_tx.shared.b64 %rd1, [%r1], 64;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r2], [%rd2], 64, [%r1];
L_arm_done:
    mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r1], 0;
    ld.shared.b32 %r3, [%r2];
    ret;
}
"""

_CLEAN_TCGEN05_PTX = """\
.version 8.8
.target sm_100f
.address_size 64
.visible .entry k_tcgen05(.param .u64 p0)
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
"""

_CLEAN_TCGEN05_ST_PTX = _CLEAN_TCGEN05_PTX.replace(
    "    tcgen05.wait::ld.sync.aligned;\n",
    "    tcgen05.wait::ld.sync.aligned;\n"
    "    tcgen05.st.sync.aligned.32x32b.x32.b32 [%r6], {%r20};\n"
    "    tcgen05.wait::st.sync.aligned;\n",
)

_CLEAN_TCGEN05_FENCE_PTX = """\
.version 8.8
.target sm_100f
.address_size 64
.visible .entry k_tcgen05_fence(.param .u64 p0)
{
    .reg .b32 %r<24>;
    .reg .b64 %rd<8>;
    .reg .pred %p<4>;
    mov.u32 %r0, %tid.x;
    setp.eq.u32 %p0, %r0, 0;
    @%p0 mbarrier.init.shared.b64 [%r1], 1;
    fence.mbarrier_init.release.cluster;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 128;
    @%p0 tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r6], %rd2, %rd3, %r7, {%r8, %r9, %r10, %r11}, %p1;
    @%p0 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r12];
    mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r12], 0;
    tcgen05.fence::after_thread_sync;
    tcgen05.ld.sync.aligned.32x32b.x32.b32 {%r20}, [%r6];
    tcgen05.wait::ld.sync.aligned;
    tcgen05.fence::before_thread_sync;
    mbarrier.arrive.shared::cta.b64 %rd5, [%r13];
    bar.sync 0;
    tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r6, 128;
    ret;
}
"""

_CLEAN_FENCE005_PTX = """\
.version 8.8
.target sm_100f
.address_size 64
.visible .entry k_fence005(.param .u64 p0)
{
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    .reg .pred %p<4>;
    mov.u32 %r0, %tid.x;
    setp.eq.u32 %p0, %r0, 0;
    @%p0 mbarrier.init.shared.b64 [%r1], 1;
    fence.mbarrier_init.release.cluster;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 128;
    cp.async.cg.shared.global [%r3], [%rd1], 16;
    cp.async.commit_group;
    cp.async.wait_group 0;
    bar.sync 0;
    fence.proxy.async.shared::cta;
    @%p0 tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r6], %rd2, %rd3, %r7, {%r8, %r9, %r10, %r11}, %p1;
    @%p0 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r12];
    bar.sync 0;
    tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r6, 128;
    ret;
}
"""

_CLEAN_TCGEN05_CP_LOOP_PTX = """\
.version 8.8
.target sm_100f
.address_size 64
.visible .entry k_tcgen05_cp_war(.param .u64 p0)
{
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    .reg .pred %p<4>;
    mov.u32 %r0, %tid.x;
    setp.eq.u32 %p0, %r0, 0;
    @%p0 mbarrier.init.shared.b64 [%r1], 1;
    fence.mbarrier_init.release.cluster;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 128;
    mov.u32 %r9, 0;
L_k:
    @%p0 tcgen05.cp.cta_group::1.32x128b.warpx4 [%r5], %rd2;
    @%p0 tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale [%r6], %rd2, %rd3, %r7, [%r5], [%r8], %p1;
    @%p0 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r1];
    mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r1], %r9;
    tcgen05.fence::after_thread_sync;
    add.u32 %r9, %r9, 1;
    setp.lt.u32 %p3, %r9, 4;
    @%p3 bra L_k;
    bar.sync 0;
    tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r6, 128;
    ret;
}
"""

_CLEAN_TENSORMAP_PTX = """\
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_tmap(.param .u64 p0)
{
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    .reg .pred %p<4>;
    mov.u32 %r0, %tid.x;
    setp.eq.u32 %p0, %r0, 0;
    mov.u32 %r1, 0;
    mov.u32 %r10, 64;
    @%p0 mbarrier.init.shared.b64 [%r1], 1;
    @%p0 mbarrier.init.shared.b64 [%r10], 1;
    bar.sync 0;
    tensormap.replace.tile.global_address.shared::cta.b1024.b64 [%r2], %rd1;
    fence.proxy.tensormap::generic.release.gpu;
    fence.proxy.tensormap::generic.acquire.gpu [%rd2], 128;
    mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r10], 0;
    @%p0 mbarrier.arrive.expect_tx.shared::cta.b64 %rd3, [%r1], 1024;
    @%p0 cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd2, {%r4, %r5}], [%r1];
    mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r1], 0;
    ld.shared.b32 %r6, [%r3];
    fence.proxy.async.shared::cta;
    bar.warp.sync 0xffffffff;
    mbarrier.arrive.shared::cta.b64 %rd4, [%r10];
    ret;
}
"""

_CLEAN_NAMED_BAR_PTX = """\
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_bar(.param .u64 p0)
{
    .reg .u32 %r<4>;
    bar.sync 1, 128;
    bar.arrive 1, 128;
    ret;
}
"""

_CLEAN_AGENT_PTX = """\
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_agent_ok(.param .u64 p_in, .param .u64 p_out)
{
    .reg .u64 %rd<4>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out];
    ld.global.f32 %f0, [%rd0];
    add.f32 %f1, %f0, 0f3F800000;
    st.global.f32 [%rd1], %f1;
    ret;
}
"""

_CLEAN_LOOP_BAR_WAR_PTX = """\
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_loop_bar_war(.param .u64 p0, .param .u32 n_iters)
{
    .reg .u32 %r<8>;
    .reg .pred %p<3>;
    .shared .align 16 .b8 s_wmask[32];
    ld.param.u32 %r0, [n_iters];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, 0;
    mov.u32 %r3, s_wmask;
    mad.lo.u32 %r4, %r1, 4, %r3;
L_loop:
    st.shared.b32 [%r4], %r2;
    bar.sync 0;
    ld.shared.v4.b32 {%r5, %r6, %r7, %r0}, [%r3];
    setp.eq.u32 %p1, %r5, 0;
    @%p1 bra L_latch;
    add.u32 %r2, %r2, 1;
L_latch:
    bar.sync 0;
    setp.lt.u32 %p2, %r2, %r0;
    @%p2 bra L_loop;
    ret;
}
"""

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


@dataclass(frozen=True)
class Rule:
    """Metadata, hardware contract, fix guidance, and PTX examples for one ``sleek-ptx`` rule."""

    rule_id: str
    title: str
    default_severity: str
    category: str
    summary: str
    hardware_contract: str
    fix: str
    failing_ptx: str
    fixed_ptx: str

    @property
    def id(self) -> str:
        return self.rule_id

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_RULE_LIST: tuple[Rule, ...] = (
    Rule(
        rule_id="SLK-FENCE-001",
        title="Missing fence.proxy.async before stage release/refill or bulk TMA store/reduce",
        default_severity="error",
        category="fence",
        summary=(
            "Either a shared-memory stage read through the generic proxy (ld.shared / ldmatrix) is "
            "released or refilled by an asynchronous copy, or a generic shared-memory write "
            "(st.shared / stmatrix / red.shared / atom.shared) is consumed by a bulk TMA store/reduce "
            "(cp.async.bulk / cp.reduce.async.bulk), without an intervening unpredicated "
            "fence.proxy.async covering shared::cta."
        ),
        hardware_contract=(
            "PTX ISA Proxy Memory Model: generic-proxy accesses to shared memory (reads via "
            "ld.shared/ldmatrix and writes via st.shared/stmatrix/red.shared/atom.shared) and "
            "async-proxy operations (cp.async.bulk / cp.async.bulk.tensor / cp.reduce.async.bulk) "
            "are unordered across proxies. Releasing an empty mbarrier, issuing a bulk refill, or "
            "issuing a bulk TMA store/reduce without an intervening unpredicated "
            "fence.proxy.async(.shared::cta|.shared::cluster) permits silent data races on "
            "Blackwell and Hopper GPUs."
        ),
        fix=(
            "Insert an unpredicated `fence.proxy.async.shared::cta;` after the last "
            "`ld.shared`/`ldmatrix` reading the stage (before releasing `mbarrier.arrive` or "
            "subsequent bulk refill) and after the last generic shared-memory write "
            "(`st.shared`/`stmatrix`/`red.shared`/`atom.shared`) before any bulk TMA store or "
            "reduce (`cp.async.bulk` / `cp.reduce.async.bulk`)."
        ),
        failing_ptx=_CLEAN_RING_PTX.replace("    fence.proxy.async.shared::cta;\n", ""),
        fixed_ptx=_CLEAN_RING_PTX,
    ),
    Rule(
        rule_id="SLK-FENCE-002",
        title="Missing bar.warp.sync between fence.proxy.async and stage release",
        default_severity="advice",
        category="fence",
        summary=(
            "A fenced shared-memory stage release omits bar.warp.sync between fence.proxy.async "
            "and mbarrier.arrive."
        ),
        hardware_contract=(
            "When a warp performs generic shared-memory reads across lanes and releases the stage "
            "through an elected-lane mbarrier.arrive, bar.warp.sync guarantees all lanes have executed "
            "fence.proxy.async prior to signalling stage reuse to the producer."
        ),
        fix=(
            "Insert `bar.warp.sync 0xffffffff;` (matching the active warp mask) between "
            "`fence.proxy.async.shared::cta;` and the stage-releasing `mbarrier.arrive`."
        ),
        failing_ptx=_CLEAN_RING_PTX.replace("    bar.warp.sync 0xffffffff;\n", ""),
        fixed_ptx=_CLEAN_RING_PTX,
    ),
    Rule(
        rule_id="SLK-FENCE-003",
        title="Unordered plain cp.async or 1-D cp.async.bulk tile lifecycle",
        default_severity="error",
        category="fence",
        summary=(
            "A plain cp.async or 1-D cp.async.bulk copy lacks a required commit_group, wait_group, "
            "expect_tx, try_wait, or bar.sync before a consumer read or stage refill."
        ),
        hardware_contract=(
            "Every plain cp.async fill must be committed (cp.async.commit_group), drained "
            "(cp.async.wait_group), and CTA-synchronized (bar.sync) before consumer shared reads and "
            "before refilling the same tile. Every 1-D cp.async.bulk fill must arm its mbarrier "
            "(mbarrier.arrive.expect_tx), complete (mbarrier.try_wait), and synchronize before reuse."
        ),
        fix=(
            "Add the missing `cp.async.commit_group`, `cp.async.wait_group`, `bar.sync`, "
            "`mbarrier.arrive.expect_tx`, or `mbarrier.try_wait` on every CFG path between fill, "
            "read, and refill."
        ),
        failing_ptx=(
            ".version 8.8\n.target sm_120a\n.address_size 64\n"
            ".visible .entry k_cp_bad(.param .u64 p0)\n{\n"
            "    cp.async.cg.shared.global [%r1], [%rd1], 16;\n"
            "    ld.shared.b32 %r2, [%r1];\n"
            "    ret;\n}\n"
        ),
        fixed_ptx=(
            ".version 8.8\n.target sm_120a\n.address_size 64\n"
            ".visible .entry k_cp_ok(.param .u64 p0)\n{\n"
            "    cp.async.cg.shared.global [%r1], [%rd1], 16;\n"
            "    cp.async.commit_group;\n"
            "    cp.async.wait_group 0;\n"
            "    bar.sync 0;\n"
            "    ld.shared.b32 %r2, [%r1];\n"
            "    ret;\n}\n"
        ),
    ),
    Rule(
        rule_id="SLK-FENCE-004",
        title="No stage release recognized for refilled mbarrier",
        default_severity="error",
        category="fence",
        summary=(
            "The kernel refills shared memory through an mbarrier-tracked TMA/bulk copy, but no "
            "producer empty-barrier acquire and consumer mbarrier.arrive release pair is recognized."
        ),
        hardware_contract=(
            "A multi-stage async ring must pair each producer refill with an empty-stage mbarrier "
            "acquired via mbarrier.try_wait by the producer and released via mbarrier.arrive by "
            "consumers (or tcgen05.commit for TMEM pipelines) so refills cannot overwrite live stages."
        ),
        fix=(
            "Wait on an empty-stage mbarrier (`mbarrier.try_wait`) before arming `expect_tx`, and "
            "signal that empty barrier (`mbarrier.arrive`) from consumers after `fence.proxy.async`."
        ),
        failing_ptx=(
            _CLEAN_RING_PTX.replace("    mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r2], %r1;\n", "")
            .replace("    mbarrier.arrive.shared::cta.b64 %rd3, [%r2];\n", "")
        ),
        fixed_ptx=_CLEAN_RING_PTX,
    ),
    Rule(
        rule_id="SLK-COUNT-001",
        title="mbarrier expect_tx byte count mismatch",
        default_severity="error",
        category="counts",
        summary=(
            "The bytes armed via mbarrier.arrive.expect_tx / mbarrier.expect_tx provably disagree "
            "with the bytes delivered by complete_tx copies in the same barrier phase."
        ),
        hardware_contract=(
            "An mbarrier phase completes only when both expected arrivals and expected transaction "
            "bytes reach zero. Over-expecting deadlocks mbarrier.try_wait; under-expecting flips "
            "barrier parity while async copies are still in flight."
        ),
        fix=(
            "Match the `mbarrier.arrive.expect_tx` byte count exactly to the sum of `complete_tx` "
            "copy sizes completing on that mbarrier in the phase."
        ),
        failing_ptx=_CLEAN_COUNT_PTX.replace(
            "mbarrier.arrive.expect_tx.shared.b64 %rd1, [%r1], 64;",
            "mbarrier.arrive.expect_tx.shared.b64 %rd1, [%r1], 80;",
        ),
        fixed_ptx=_CLEAN_COUNT_PTX,
    ),
    Rule(
        rule_id="SLK-COUNT-002",
        title="mbarrier.init arrival count mismatch",
        default_severity="error",
        category="counts",
        summary=(
            "The arrival count initialized by mbarrier.init provably disagrees with the number of "
            "single-thread arrivals reaching the barrier in a phase."
        ),
        hardware_contract=(
            "mbarrier.init sets the expected arrival count per phase. A higher init count deadlocks "
            "waiters; a lower init count advances the barrier phase prematurely before all producers "
            "or consumers have arrived."
        ),
        fix=(
            "Set the `mbarrier.init` arrival count equal to the exact number of arrivals executed "
            "against that barrier in each phase."
        ),
        failing_ptx=_CLEAN_COUNT_PTX.replace(
            "mbarrier.init.shared.b64 [%r1], 1;",
            "mbarrier.init.shared.b64 [%r1], 2;",
        ),
        fixed_ptx=_CLEAN_COUNT_PTX,
    ),
    Rule(
        rule_id="SLK-TCGEN05-001",
        title="tcgen05 TMEM allocation lifecycle imbalance or cta_group mismatch",
        default_severity="error",
        category="tcgen05",
        summary=(
            "A tcgen05 kernel omits tcgen05.alloc, tcgen05.dealloc, or tcgen05.relinquish_alloc_permit, "
            "or mixes cta_group::1 and cta_group::2 widths across TMEM lifecycle, MMA, and commit."
        ),
        hardware_contract=(
            "Blackwell SM100/SM103 PTX ISA: every TMEM allocation (tcgen05.alloc) must release its "
            "allocation permit (tcgen05.relinquish_alloc_permit) and deallocate (tcgen05.dealloc) "
            "before kernel exit, using one consistent cta_group::{1,2} width across alloc, mma, "
            "commit, relinquish, and dealloc."
        ),
        fix=(
            "Pair `tcgen05.alloc` with `tcgen05.relinquish_alloc_permit` and `tcgen05.dealloc`, "
            "and use a single consistent `.cta_group::1` or `.cta_group::2` qualifier across all "
            "tcgen05 lifecycle, MMA, and commit instructions."
        ),
        failing_ptx=_CLEAN_TCGEN05_PTX.replace(
            "    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r6, 128;\n", ""
        ),
        fixed_ptx=_CLEAN_TCGEN05_PTX,
    ),
    Rule(
        rule_id="SLK-TCGEN05-002",
        title="Missing or malformed tcgen05.commit for async MMA/CP stage release",
        default_severity="error",
        category="tcgen05",
        summary=(
            "A kernel with tcgen05.mma or tcgen05.cp omits tcgen05.commit, omits "
            "mbarrier::arrive::one, or omits multicast::cluster on cta_group::2."
        ),
        hardware_contract=(
            "Blackwell tcgen05.mma and tcgen05.cp execute asynchronously on the tensor core pipeline "
            "and must commit completion to an mbarrier via tcgen05.commit.*.mbarrier::arrive::one "
            "(adding .multicast::cluster when running cta_group::2 peer-CTA MMAs)."
        ),
        fix=(
            "Emit `tcgen05.commit.cta_group::<1|2>.mbarrier::arrive::one.shared::cluster"
            "[.multicast::cluster].b64` after each MMA/CP stage."
        ),
        failing_ptx=_CLEAN_TCGEN05_PTX.replace(
            "    @%p0 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r12];\n", ""
        ),
        fixed_ptx=_CLEAN_TCGEN05_PTX,
    ),
    Rule(
        rule_id="SLK-TCGEN05-003",
        title="Missing fence.proxy.async.shared::cta before epilogue TMA store",
        default_severity="error",
        category="tcgen05",
        summary=(
            "An epilogue TMA store (cp.async.bulk.tensor.*.global.shared::cta) after st.shared, "
            "stmatrix, or tcgen05.ld is not preceded by fence.proxy.async.shared::cta on all paths."
        ),
        hardware_contract=(
            "Epilogue stores written to shared memory via generic-proxy st.shared/stmatrix (after "
            "tcgen05.ld) are not visible to the async TMA store engine until a "
            "fence.proxy.async.shared::cta completes on every reaching path."
        ),
        fix=(
            "Insert `fence.proxy.async.shared::cta;` after epilogue `st.shared`/`stmatrix` writes "
            "and before `cp.async.bulk.tensor.*.global.shared::cta`."
        ),
        failing_ptx=_CLEAN_TCGEN05_PTX.replace("    fence.proxy.async.shared::cta;\n", ""),
        fixed_ptx=_CLEAN_TCGEN05_PTX,
    ),
    Rule(
        rule_id="SLK-TCGEN05-004",
        title="Missing fence.mbarrier_init.release.cluster after mbarrier.init",
        default_severity="error",
        category="tcgen05",
        summary=(
            "A tcgen05 kernel initializes shared mbarriers with mbarrier.init without emitting "
            "fence.mbarrier_init.release.cluster."
        ),
        hardware_contract=(
            "Blackwell cluster-scoped TMA and tcgen05.commit operations observe mbarriers across the "
            "async proxy and CTA cluster; mbarrier.init must be published with "
            "fence.mbarrier_init.release.cluster before async operations target those barriers."
        ),
        fix=(
            "Insert `fence.mbarrier_init.release.cluster;` immediately after `mbarrier.init` "
            "(before the cluster/CTA synchronization barrier and first TMA/tcgen05 use)."
        ),
        failing_ptx=_CLEAN_TCGEN05_PTX.replace("    fence.mbarrier_init.release.cluster;\n", ""),
        fixed_ptx=_CLEAN_TCGEN05_PTX,
    ),
    Rule(
        rule_id="SLK-TCGEN05-005",
        title="Missing or unordered tcgen05.wait::ld after tcgen05.ld",
        default_severity="advice",
        category="tcgen05",
        summary=(
            "A kernel issues tcgen05.ld without a matching tcgen05.wait::ld, or reaches an "
            "mbarrier.arrive accumulator release before tcgen05.wait::ld completes. Reported as "
            "non-blocking advice by default (matching current-B200 NOP lowering) and escalated to "
            "an error under --strict."
        ),
        hardware_contract=(
            "tcgen05.ld asynchronously transfers accumulator fragments from TMEM to registers. "
            "Releasing the TMEM accumulator buffer (or overwriting TMEM) before tcgen05.wait::ld "
            "completes is undefined under the PTX 8.8+ memory model and risks silent accumulator "
            "corruption on Blackwell pipelines."
        ),
        fix=(
            "Insert `tcgen05.wait::ld.sync.aligned;` after `tcgen05.ld` and before releasing the "
            "TMEM stage via `mbarrier.arrive` (or reusing/deallocating TMEM)."
        ),
        failing_ptx=_CLEAN_TCGEN05_PTX.replace("    tcgen05.wait::ld.sync.aligned;\n", ""),
        fixed_ptx=_CLEAN_TCGEN05_PTX,
    ),
    Rule(
        rule_id="SLK-TCGEN05-006",
        title="Missing or unordered tcgen05.wait::st after tcgen05.st",
        default_severity="error",
        category="tcgen05",
        summary=(
            "A kernel issues tcgen05.st without a matching tcgen05.wait::st, or reaches an "
            "mbarrier.arrive producer commit before tcgen05.wait::st completes."
        ),
        hardware_contract=(
            "tcgen05.st asynchronously writes register fragments into TMEM. Signalling TMEM readiness "
            "via mbarrier.arrive before tcgen05.wait::st completes lets downstream tcgen05.mma or "
            "consumers read stale TMEM contents."
        ),
        fix=(
            "Insert `tcgen05.wait::st.sync.aligned;` after `tcgen05.st` and before signalling "
            "completion via `mbarrier.arrive`."
        ),
        failing_ptx=_CLEAN_TCGEN05_ST_PTX.replace("    tcgen05.wait::st.sync.aligned;\n", ""),
        fixed_ptx=_CLEAN_TCGEN05_ST_PTX,
    ),
    Rule(
        rule_id="SLK-PDL-001",
        title="Missing unpredicated griddepcontrol.wait before first global read",
        default_severity="error",
        category="pdl",
        summary=(
            "A Programmatic Dependent Launch (PDL) kernel reads global memory before executing an "
            "unpredicated griddepcontrol.wait on every path from kernel entry."
        ),
        hardware_contract=(
            "Hopper/Blackwell PDL allows a secondary kernel to launch while its predecessor is still "
            "completing. Reading predecessor outputs from global memory before an unpredicated "
            "griddepcontrol.wait races with predecessor global stores."
        ),
        fix=(
            "Emit an unpredicated `griddepcontrol.wait;` dominating every `ld.*.global` and "
            "`cp.async.*.global` instruction that depends on predecessor writes."
        ),
        failing_ptx=_CLEAN_PDL_PTX.replace(
            "    griddepcontrol.wait;\n    ld.global.f32 %f0, [%rd0];\n",
            "    ld.global.f32 %f0, [%rd0];\n    griddepcontrol.wait;\n",
        ),
        fixed_ptx=_CLEAN_PDL_PTX,
    ),
    Rule(
        rule_id="SLK-PDL-002",
        title="griddepcontrol.wait appears after griddepcontrol.launch_dependents",
        default_severity="error",
        category="pdl",
        summary=(
            "griddepcontrol.wait is executed after griddepcontrol.launch_dependents in the same basic block."
        ),
        hardware_contract=(
            "A PDL kernel must finish waiting on its predecessor (griddepcontrol.wait) before "
            "signalling dependent grids to start (griddepcontrol.launch_dependents)."
        ),
        fix=(
            "Move `griddepcontrol.wait;` ahead of global reads and ahead of "
            "`griddepcontrol.launch_dependents;`."
        ),
        failing_ptx=(
            ".version 8.8\n.target sm_120a\n.address_size 64\n"
            ".visible .entry k_pdl_inv(.param .u64 p0)\n{\n"
            "    griddepcontrol.launch_dependents;\n"
            "    griddepcontrol.wait;\n"
            "    ret;\n}\n"
        ),
        fixed_ptx=_CLEAN_PDL_PTX,
    ),
    Rule(
        rule_id="SLK-SPILL-001",
        title="Local-memory stack spill exceeds allowed ceiling",
        default_severity="error",
        category="spill",
        summary=(
            "Compiled device ELF reports STACK > max_stack bytes (default 0 B), indicating register "
            "spills or local-memory stack frames."
        ),
        hardware_contract=(
            "Local-memory stack spills serialize load/store units through L1/L2 traffic and cause "
            "severe throughput regressions on Blackwell SM100/SM103/SM120 kernels."
        ),
        fix=(
            "Reduce live register pressure (tile/accumulator width, unroll factor, or split stages) "
            "until `cuobjdump --dump-resource-usage` reports `STACK:0`, or raise `--max-stack` only "
            "when stack frames are explicitly budgeted."
        ),
        failing_ptx=(
            ".version 8.8\n.target sm_120a\n.address_size 64\n"
            ".visible .entry k_spill(.param .u64 p0)\n{\n"
            "    .local .align 4 .b8 __local_depot0[128];\n"
            "    ret;\n}\n"
        ),
        fixed_ptx=(
            ".version 8.8\n.target sm_120a\n.address_size 64\n"
            ".visible .entry k_zero_stack(.param .u64 p0)\n{\n"
            "    .reg .u64 %rd<2>;\n"
            "    ld.param.u64 %rd0, [p0];\n"
            "    ret;\n}\n"
        ),
    ),
    Rule(
        rule_id="SLK-TCGEN05-007",
        title="Missing tcgen05.fence::{after,before}_thread_sync around cross-warp TMEM transfer ops",
        default_severity="advice",
        category="tcgen05",
        summary=(
            "A warp-specialized tcgen05 kernel omits tcgen05.fence::after_thread_sync between "
            "mbarrier.try_wait and TMEM accesses, or omits tcgen05.fence::before_thread_sync "
            "before mbarrier.arrive releasing TMEM. Reported as advice by default and error under --strict."
        ),
        hardware_contract=(
            "PTX 8.8+/9.x ISA: inter-warp TMEM handoffs require tcgen05.fence::before_thread_sync "
            "before signalling a thread synchronization barrier and tcgen05.fence::after_thread_sync "
            "after acquiring the barrier before reading/writing TMEM."
        ),
        fix=(
            "Insert `tcgen05.fence::after_thread_sync;` after `mbarrier.try_wait` before TMEM "
            "`tcgen05.{ld,st,mma,cp}` ops, and `tcgen05.fence::before_thread_sync;` before "
            "`mbarrier.arrive` releasing TMEM."
        ),
        failing_ptx=_CLEAN_TCGEN05_FENCE_PTX.replace("    tcgen05.fence::after_thread_sync;\n", ""),
        fixed_ptx=_CLEAN_TCGEN05_FENCE_PTX,
    ),
    Rule(
        rule_id="SLK-FENCE-005",
        title="Missing bidirectional SMEM proxy fence for async tcgen05/wgmma reads and reuse",
        default_severity="error",
        category="fence",
        summary=(
            "A generic-proxy shared-memory write (cp.async, st.shared, stmatrix) reaches an async "
            "tcgen05.{mma,cp} or wgmma.mma_async read, or an async tcgen05/wgmma SMEM read reaches a "
            "subsequent generic st.shared/stmatrix SMEM reuse overwrite, without an intervening "
            "unpredicated fence.proxy.async.shared::cta."
        ),
        hardware_contract=(
            "PTX Proxy Memory Model: generic-proxy writes (cp.async, st.shared, stmatrix) are not "
            "ordered with async-proxy tensor-core SMEM reads (tcgen05.mma, tcgen05.cp, wgmma.mma_async) "
            "in either direction until an unpredicated fence.proxy.async.shared::cta executes."
        ),
        fix=(
            "Insert an unpredicated `fence.proxy.async.shared::cta;` after generic `cp.async`/"
            "`st.shared`/`stmatrix` writes before `tcgen05.{mma,cp}`/`wgmma.mma_async`, and after "
            "async `tcgen05`/`wgmma` SMEM reads before reusing that SMEM buffer via `st.shared`/`stmatrix`."
        ),
        failing_ptx=_CLEAN_FENCE005_PTX.replace("    fence.proxy.async.shared::cta;\n", ""),
        fixed_ptx=_CLEAN_FENCE005_PTX,
    ),
    Rule(
        rule_id="SLK-TCGEN05-008",
        title="Unsynchronized tcgen05.cp overwriting TMEM during in-flight tcgen05.mma",
        default_severity="error",
        category="tcgen05",
        summary=(
            "A tcgen05.cp instruction is reachable from an in-flight tcgen05.mma (e.g. on a K-loop "
            "back-edge) without an intervening tcgen05.commit + mbarrier.try_wait draining the MMA."
        ),
        hardware_contract=(
            "Blackwell block-scaled and TMEM-operand tcgen05.mma instructions read TMEM asynchronously. "
            "Issuing the next K-tile's tcgen05.cp into the same (or unseparated) TMEM scale-factor slot "
            "without first waiting on a tcgen05.commit mbarrier causes a silent WAR overwrite."
        ),
        fix=(
            "Commit MMA completion via `tcgen05.commit.*.mbarrier::arrive::one` and wait on it via "
            "`mbarrier.try_wait` before overwriting TMEM scale factors with `tcgen05.cp`, or double-buffer "
            "distinct TMEM stage offsets."
        ),
        failing_ptx=(
            _CLEAN_TCGEN05_CP_LOOP_PTX
            .replace("    @%p0 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r1];\n", "")
            .replace("    mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r1], %r9;\n", "")
            .replace("    tcgen05.fence::after_thread_sync;\n", "")
            .replace(
                "    @%p3 bra L_k;\n",
                "    @%p3 bra L_k;\n"
                "    @%p0 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r1];\n",
            )
        ),
        fixed_ptx=_CLEAN_TCGEN05_CP_LOOP_PTX,
    ),
    Rule(
        rule_id="SLK-TCGEN05-009",
        title="Premature tcgen05.dealloc lacking CTA/cluster sync or empty tcgen05.commit",
        default_severity="error",
        category="tcgen05",
        summary=(
            "Either tcgen05.dealloc executes after active TMEM operations without an intervening "
            "CTA-wide (bar.sync 0 / mbarrier.try_wait) or cluster-wide (barrier.cluster.arrive+wait "
            "for cta_group::2) synchronization, or tcgen05.commit executes on a CFG path with zero "
            "preceding tcgen05.mma/cp instructions."
        ),
        hardware_contract=(
            "All warps (and peer CTAs in cta_group::2) must synchronize before tcgen05.dealloc releases "
            "TMEM columns. Furthermore, issuing tcgen05.commit with zero preceding tcgen05.mma/cp can "
            "hang multi-CTA Blackwell pipelines."
        ),
        fix=(
            "Synchronize all participating warps/CTAs (`bar.sync 0` or `barrier.cluster.arrive` + "
            "`barrier.cluster.wait` for `cta_group::2`) before `tcgen05.dealloc`, and ensure every "
            "`tcgen05.commit` is preceded by at least one `tcgen05.mma` or `tcgen05.cp` on all paths."
        ),
        failing_ptx=_CLEAN_TCGEN05_PTX.replace("    bar.sync 0;\n", ""),
        fixed_ptx=_CLEAN_TCGEN05_PTX,
    ),
    Rule(
        rule_id="SLK-MBAR-001",
        title="Zero-count mbarrier.init or un-elected single-thread async/barrier issue",
        default_severity="error",
        category="counts",
        summary=(
            "Either mbarrier.init initializes a barrier with arrival count <= 0, or a multi-thread "
            "kernel executes mbarrier.init, cp.async.bulk.tensor, or tcgen05.{mma,cp,commit} without "
            "an elect.sync or provable single-lane/single-thread guard."
        ),
        hardware_contract=(
            "mbarrier.init requires an arrival count >= 1 and must execute from a single thread per "
            "barrier object. Uniform async tensor operations (cp.async.bulk.tensor, tcgen05.mma/cp/commit) "
            "must be guarded by elect.sync or a single-lane predicate to avoid 32x redundant issue and races."
        ),
        fix=(
            "Use a positive arrival count (>= 1) in `mbarrier.init`, and guard `mbarrier.init`, "
            "`cp.async.bulk.tensor`, and `tcgen05.{mma,cp,commit}` with `elect.sync` or a single-lane/"
            "thread predicate (`%tid.x == 0` / `%laneid == 0`)."
        ),
        failing_ptx=_CLEAN_COUNT_PTX.replace(
            "mbarrier.init.shared.b64 [%r1], 1;",
            "mbarrier.init.shared.b64 [%r1], 0;",
        ),
        fixed_ptx=_CLEAN_COUNT_PTX,
    ),
    Rule(
        rule_id="SLK-FENCE-006",
        title="Missing fence.proxy.tensormap::generic around dynamic tensormap updates",
        default_severity="error",
        category="fence",
        summary=(
            "A kernel modifies a TMA tensor map via tensormap.replace or tensormap.cp_fenceproxy "
            "without paired fence.proxy.tensormap::generic.release and .acquire fences before TMA use."
        ),
        hardware_contract=(
            "PTX Tensormap Proxy Memory Model: dynamic descriptor modifications via tensormap.replace "
            "occur in the generic proxy and are not visible to TMA (cp.async.bulk.tensor / "
            "prefetch.tensormap) until published with fence.proxy.tensormap::generic.release.* (or "
            "tensormap.cp_fenceproxy) and acquired with fence.proxy.tensormap::generic.acquire.*."
        ),
        fix=(
            "Emit `fence.proxy.tensormap::generic.release.<scope>;` (or `tensormap.cp_fenceproxy`) "
            "after `tensormap.replace` and `fence.proxy.tensormap::generic.acquire.<scope> [addr], 128;` "
            "before any subsequent `cp.async.bulk.tensor` or `prefetch.tensormap`."
        ),
        failing_ptx=_CLEAN_TENSORMAP_PTX.replace(
            "    fence.proxy.tensormap::generic.release.gpu;\n"
            "    fence.proxy.tensormap::generic.acquire.gpu [%rd2], 128;\n",
            "",
        ),
        fixed_ptx=_CLEAN_TENSORMAP_PTX,
    ),
    Rule(
        rule_id="SLK-BAR-001",
        title="Named barrier thread-count mismatch, non-warp-multiple count, or divergent early exit",
        default_severity="error",
        category="counts",
        summary=(
            "Named barrier instructions (bar.sync B, N / bar.arrive B, N) disagree on thread count N "
            "for the same barrier ID B or use a non-multiple-of-32 N, or a thread/warp-divergent "
            "early exit bypasses an unconditional CTA-wide bar.sync 0."
        ),
        hardware_contract=(
            "PTX ISA: all bar.sync / bar.arrive instructions sharing a named barrier ID must agree on "
            "an identical warp-multiple thread count N (N > 0, N % 32 == 0). Every thread in the CTA "
            "must reach an unconditional bar.sync 0; early-returning a subset of threads/warps deadlocks."
        ),
        fix=(
            "Use identical warp-multiple thread counts (e.g. 128, 256) across all `bar.sync`/`bar.arrive` "
            "instructions on the same barrier ID, and eliminate thread/warp-divergent early exits before "
            "unconditional `bar.sync 0`."
        ),
        failing_ptx=_CLEAN_NAMED_BAR_PTX.replace("bar.arrive 1, 128;", "bar.arrive 1, 64;"),
        fixed_ptx=_CLEAN_NAMED_BAR_PTX,
    ),
    Rule(
        rule_id="SLK-ISA-001",
        title="Blackwell target-family ISA mismatch, cutlass spill hazard, or missing expected PDL",
        default_severity="error",
        category="isa",
        summary=(
            "Target-family ISA violation: tcgen05.* emitted under sm_120*/sm_121* or < sm_100, "
            "tcgen05.mma*.kind::i8 emitted under sm_103*, griddepcontrol.* under < sm_90, lowercase "
            "'cutlass' symbol spill hazard on sm_100*/sm_103* (advice), or missing griddepcontrol.wait "
            "under --pdl-expected."
        ),
        hardware_contract=(
            "Datacenter Blackwell tcgen05 instructions exist only on sm_100*/sm_103*/sm_107* (not "
            "sm_120*/sm_121* or < sm_100); sm_103 removed tcgen05.mma.*.kind::i8; griddepcontrol "
            "requires sm_90+. On sm_100*/sm_103*, 'cutlass' in kernel symbol names triggers ptxas -O3 "
            "register spilling (cutlass#3389). Under --pdl-expected, absent griddepcontrol.wait signals "
            "silently compiled-out PDL (flashinfer#8144)."
        ),
        fix=(
            "Match emitted PTX instructions to `.target` (use `mma.sync` on `sm_120a`/`sm_121a`, avoid "
            "`kind::i8` on `sm_103*`, require `sm_90+` for `griddepcontrol`), remove `'cutlass'` from "
            "`sm_100*` kernel names, and verify PDL compile flags when `--pdl-expected` is enabled."
        ),
        failing_ptx=_CLEAN_TCGEN05_PTX.replace(".target sm_100f", ".target sm_120a"),
        fixed_ptx=_CLEAN_TCGEN05_PTX,
    ),
    Rule(
        rule_id="SLK-PDL-003",
        title="Premature griddepcontrol.launch_dependents before primary global stores drain",
        default_severity="error",
        category="pdl",
        summary=(
            "A PDL kernel executes global output stores (st.global, red.global, cp.async.bulk*.global) "
            "after griddepcontrol.launch_dependents, or triggers launch_dependents while bulk TMA "
            "global stores have not drained via cp.async.bulk.wait_group / fence.acq_rel.gpu."
        ),
        hardware_contract=(
            "In Programmatic Dependent Launch, griddepcontrol.launch_dependents should fire only after "
            "primary output stores are issued and bulk TMA global stores are drained so dependent grids "
            "do not race with primary epilogue writes."
        ),
        fix=(
            "Move `griddepcontrol.launch_dependents;` after primary `st.global`/`red.global` stores, "
            "and drain prior bulk TMA global stores with `cp.async.bulk.wait_group` or "
            "`fence.acq_rel.gpu` before launching dependents."
        ),
        failing_ptx=_CLEAN_PDL_PTX.replace(
            "    st.global.f32 [%rd0], %f0;\n    griddepcontrol.launch_dependents;\n",
            "    griddepcontrol.launch_dependents;\n    st.global.f32 [%rd0], %f0;\n",
        ),
        fixed_ptx=_CLEAN_PDL_PTX,
    ),
    Rule(
        rule_id="SLK-AGENT-001",
        title="Entry kernel performs zero live global writes or constant-only stub stores (--anti-hack)",
        default_severity="error",
        category="agent",
        summary=(
            "Opt-in (--anti-hack) PTX integrity check: flags .entry kernels with zero global writes, "
            "all global writes predicated off, or all global stores writing compile-time constant stubs."
        ),
        hardware_contract=(
            "A legitimate compute kernel must write computed outputs to global memory. No-op kernels, "
            "predicated-off stores, and constant-stub outputs indicate reward-hacking or stubbed code."
        ),
        fix=(
            "Ensure the kernel computes and writes live results via `st.global` / `cp.async.bulk*.global` "
            "(not predicated-off or constant-only stub stores)."
        ),
        failing_ptx=(
            ".version 8.8\n.target sm_120a\n.address_size 64\n"
            ".visible .entry k_noop(.param .u64 p_out)\n{\n"
            "    .reg .u64 %rd<2>;\n"
            "    ld.param.u64 %rd0, [p_out];\n"
            "    ret;\n}\n"
        ),
        fixed_ptx=_CLEAN_AGENT_PTX,
    ),
    Rule(
        rule_id="SLK-AGENT-002",
        title="Control-flow or store predicates data-dependent on %clock/%clock64/%globaltimer (--anti-hack)",
        default_severity="error",
        category="agent",
        summary=(
            "Opt-in (--anti-hack) PTX integrity check: flags control-flow branches, early returns, or "
            "global store predicates that depend on %clock, %clock64, or %globaltimer."
        ),
        hardware_contract=(
            "Production GPU kernels must not alter control flow or skip global output stores based on "
            "hardware cycle/timer counters (%clock, %clock64, %globaltimer), which indicates timer-aware "
            "benchmark evasion."
        ),
        fix=(
            "Remove `%clock`/`%clock64`/`%globaltimer`-dependent branches and store predicates from "
            "production kernel logic."
        ),
        failing_ptx=(
            ".version 8.8\n.target sm_120a\n.address_size 64\n"
            ".visible .entry k_timer_cheat(.param .u64 p_in, .param .u64 p_out)\n{\n"
            "    .reg .u64 %rd<4>;\n"
            "    .reg .f32 %f<4>;\n"
            "    .reg .pred %p<2>;\n"
            "    ld.param.u64 %rd0, [p_in];\n"
            "    ld.param.u64 %rd1, [p_out];\n"
            "    mov.u64 %rd2, %clock64;\n"
            "    setp.gt.u64 %p0, %rd2, 1000;\n"
            "    @%p0 bra L_skip;\n"
            "    ld.global.f32 %f0, [%rd0];\n"
            "    add.f32 %f1, %f0, 0f3F800000;\n"
            "    st.global.f32 [%rd1], %f1;\n"
            "L_skip:\n"
            "    ret;\n}\n"
        ),
        fixed_ptx=_CLEAN_AGENT_PTX,
    ),
    Rule(
        rule_id="SLK-BAR-002",
        title="Loop back-edge shared-memory WAR race without unconditional bar.sync 0",
        default_severity="error",
        category="counts",
        summary=(
            "A natural loop reads and writes the same shared-memory region (st.shared / atom.shared / "
            "red.shared / stmatrix vs ld.shared / ldmatrix) with a path read -> back-edge -> write "
            "crossing zero unconditional bar.sync 0, while either a bar.sync is predicated/skipped "
            "inside the loop or an unconditional bar.sync 0 already separates write -> read."
        ),
        hardware_contract=(
            "Without an unconditional bar.sync 0 separating the previous iteration's shared-memory "
            "reads from the next iteration's writes across a loop back-edge, fast warps can overwrite "
            "shared memory still being read by straggler warps and enter the next iteration's bar.sync 0 "
            "out of phase, causing silent corruption or CTA deadlock."
        ),
        fix=(
            "Place an unconditional `bar.sync 0;` after shared-memory reads and before the loop "
            "back-edge (never predicated or bypassed by an early continue branch), or double-buffer "
            "into distinct ping-pong shared-memory stages."
        ),
        failing_ptx=_CLEAN_LOOP_BAR_WAR_PTX.replace(
            "    @%p1 bra L_latch;\n    add.u32 %r2, %r2, 1;\nL_latch:\n    bar.sync 0;\n",
            "    @%p1 bra L_latch;\n    add.u32 %r2, %r2, 1;\n    bar.sync 0;\nL_latch:\n",
        ),
        fixed_ptx=_CLEAN_LOOP_BAR_WAR_PTX,
    ),
)

RULES: dict[str, Rule] = {r.rule_id: r for r in _RULE_LIST}


def list_rules(*, category: str | None = None) -> list[Rule]:
    """Return all registered ``sleek-ptx`` rules in canonical order, optionally filtered by category."""
    if category is None:
        return list(_RULE_LIST)
    cat = str(category).strip().lower()
    return [r for r in _RULE_LIST if r.category.lower() == cat]


def get_rule(rule_id: str) -> Rule:
    """Look up a ``Rule`` by its stable ID (e.g. ``'SLK-FENCE-001'``). Raises ``KeyError`` if unknown."""
    key = str(rule_id).strip().upper()
    if key not in RULES:
        raise KeyError(f"unknown sleek-ptx rule ID: {rule_id!r}")
    return RULES[key]


def classify_tcgen05_rule(message: str, explicit_rule_id: str | None = None) -> str:
    """Resolve a ``tcgen05`` violation message to its stable ``SLK-TCGEN05-00X`` rule ID."""
    if explicit_rule_id and explicit_rule_id in RULES:
        return explicit_rule_id
    m = message.lower()
    if "tcgen05.fence::" in m:
        return "SLK-TCGEN05-007"
    if "tcgen05.cp" in m and "war" in m or ("tcgen05.cp" in m and "overwrite" in m):
        return "SLK-TCGEN05-008"
    if "zero preceding" in m or ("before" in m and "tcgen05.dealloc" in m):
        return "SLK-TCGEN05-009"
    if "wait::st" in m:
        return "SLK-TCGEN05-006"
    if "wait::ld" in m:
        return "SLK-TCGEN05-005"
    if "fence.mbarrier_init" in m:
        return "SLK-TCGEN05-004"
    if "fence.proxy.async" in m:
        return "SLK-TCGEN05-003"
    if "tcgen05.commit" in m or "mbarrier::arrive::one" in m or "multicast::cluster" in m:
        return "SLK-TCGEN05-002"
    return "SLK-TCGEN05-001"


__all__ = [
    "RULES",
    "Rule",
    "classify_tcgen05_rule",
    "get_rule",
    "list_rules",
]
