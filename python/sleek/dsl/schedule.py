# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Public warp-specialized Blackwell schedule & Peled POR verifier API (``sleek.dsl.schedule``).

Lets researchers declare a Blackwell CTA schedule (roles, register budgets, TMEM residents,
SMEM/TMEM pipeline channels, named barriers, and abstract role steps) and prove it free of
capacity overflows, register-pool mismatches, TMEM aliasing bugs, arrival-count bugs, deadlocks,
and races on CPU in milliseconds — before writing or compiling a single line of CUDA/CuTe.

Standard-library only at import time.
"""
from __future__ import annotations

from typing import Any

from ._core.base import TARGETS, EmitError, Where
from ._core.plan.schema import cta_reg_pool_ceiling
from ._core.ws.spec import (
    TCGEN05_MAX_CTA_THREADS,
    TCGEN05_MAX_REGS,
    TCGEN05_MIN_REGS,
    TCGEN05_REG_POOL,
    TCGEN05_RUBIN_EXCLUSIVE_TMEM_COLS,
    TCGEN05_RUBIN_TMEM_COLS,
    TCGEN05_VALID_TMEM_COLS,
    NamedBarrierSpec,
    RoleSchedule,
    SchedStep,
    Tcgen05Channel,
    Tcgen05Role,
    Tcgen05Spec,
    TmemResident,
    pack_roles,
    tcgen05_sf_tmem_cols,
    tmem_alloc_chunks,
    tmem_needs_exclusive,
    tmem_round_up_cols,
)


def verify_schedule(
    spec: Tcgen05Spec,
    *,
    allow_racy: bool = False,
    stage_cap: int | None = 3,
    max_states: int = 15000,
) -> dict[str, Any]:
    """Run all 9 static checks plus Peled POR explicit-state BFS interleaving verification on CPU."""
    return spec.verify(allow_racy=allow_racy, stage_cap=stage_cap, max_states=max_states)


def emit_schedule_skeleton(
    spec: Tcgen05Spec,
    *,
    include_host: bool = True,
    verify: bool = True,
) -> str:
    """Emit a verified, compile-ready Blackwell CuTe DSL warp-specialized kernel skeleton."""
    return spec.emit_skeleton(include_host=include_host, verify=verify)


def summarize_schedule(spec: Tcgen05Spec) -> str:
    """Format a compact human-readable table of roles, register pool, TMEM map, SMEM, and channels."""
    wg_thr, launch_regs, pool = cta_reg_pool_ceiling(spec.total_warps)
    reg_used = sum(r.threads * r.regs for r in spec.roles if r.regs > 0)
    lines = [
        f"Tcgen05Spec({spec.name!r}, target={spec.target}, cta_group={spec.cta_group})",
        f"  Threads: {spec.total_threads} ({spec.total_warps} warps) | "
        f"Regs: {reg_used:,}/{pool:,} (wg_threads={wg_thr}, max_launch_regs={launch_regs})",
        f"  SMEM:    {spec.smem_bytes:,} / {spec.smem_cap:,} B ({100.0 * spec.smem_bytes / max(1, spec.smem_cap):.1f}%) | "
        f"TMEM: {spec.tmem_cols} cols",
        "  Roles:",
    ]
    for r in spec.roles:
        lines.append(
            f"    - {r.name:<14s} kind={r.kind:<11s} warps={r.warps} (off={r.warp_offset:2d}) "
            f"regs={r.regs:3d} scope={r.cta_scope}"
        )
    if spec.tmem_residents:
        lines.append("  TMEM Residents:")
        for res in spec.tmem_residents:
            alias = f" alias={res.alias_group}" if res.alias_group else ""
            lines.append(
                f"    - {res.name:<12s} cols=[{res.col_start:3d}..{res.col_end:3d}) "
                f"dtype={res.dtype:<4s} layout={res.layout:<9s} stages={res.stages}{alias}"
            )
    if spec.channels:
        lines.append("  Channels:")
        for ch in spec.channels:
            one_way = " [one-way]" if ch.one_way else ""
            lines.append(
                f"    - {ch.name:<14s} {ch.kind:<18s} {ch.producer_role} -> {','.join(ch.consumer_roles)} "
                f"stages={ch.stages} scope={ch.scope}{one_way}"
            )
    return "\n".join(lines)


def _build_sm12x_auto_attn_spec(name: str, target: str, head_dim: int, block_kv: int) -> Tcgen05Spec:
    """Synthesize a verified SM12x workstation warp-MMA attention schedule (0 TMEM cols, 101 KiB SMEM)."""
    tgt = TARGETS[target]
    br = 64
    kv_bytes = block_kv * head_dim * 2
    smem_cap = tgt.smem_capacity
    # Pick highest kv_stages in {3, 2} fitting SM12x SMEM
    kv_stages = 2
    for st in (3, 2):
        need = 2 * st * kv_bytes + (br * head_dim * 2 if block_kv < 64 else 0) + 1024
        if need <= smem_cap:
            kv_stages = st
            break
    smem_bytes = 2 * kv_stages * kv_bytes + (br * head_dim * 2 if block_kv < 64 else 0) + 1024
    roles = (Tcgen05Role("compute", warps=4, regs=0, cta_scope="all", kind="epilogue", warp_offset=0),)
    channels = (
        Tcgen05Channel(
            "kv", "async_ring", "compute", ("compute",), kv_stages, "cta", 0, 1,
            resource="sKV", stage_bytes=2 * kv_bytes,
        ),
    )
    sched = RoleSchedule(
        role="compute",
        per_k=(
            SchedStep("acquire", "kv"),
            SchedStep("commit", "kv"),
            SchedStep("wait", "kv"),
            SchedStep("release", "kv"),
        ),
    )
    return Tcgen05Spec(
        name=name,
        roles=roles,
        tmem_residents=(),
        channels=channels,
        named_barriers=(),
        schedules=(sched,),
        smem_bytes=smem_bytes,
        smem_cap=smem_cap,
        tmem_cols=0,
        cta_group=1,
        target=target,
    )


def auto_attention_schedule(
    name: str,
    *,
    target: str = "sm_100f",
    head_dim: int = 128,
    block_kv: int | None = None,
    needs_online_rescale: bool = True,
    ping_pong: bool | str = "auto",
    cta_group: int | str = "auto",
    kv_stages: int | str = "auto",
    verify: bool = True,
) -> Tcgen05Spec:
    """Synthesize a verified Blackwell attention CTA schedule from high-level algorithmic intent.

    Automates ping-pong staging, role warp counts, legal ``setmaxnreg`` budgets (within 65,536
    CTA register pool), TMEM column allocation (``<= 512`` cols), max SMEM-legal KV ring depth,
    and barrier wiring — and proves the schedule deadlock/race-free via Peled POR when ``verify=True``.
    """
    if target not in TARGETS:
        raise EmitError("E-WS", f"unknown target {target!r}", Where.here(), f"one of {sorted(TARGETS)}")
    tgt = TARGETS[target]
    if head_dim not in (64, 128):
        raise EmitError("E-WS", f"auto_attention_schedule supports head_dim in (64, 128), got {head_dim}", Where.here(), "use 64 or 128")

    # SM12x workstation/edge path (warp MMA, 0 TMEM cols, 101 KiB SMEM)
    if not tgt.has("tcgen05"):
        bc = int(block_kv) if block_kv is not None else (64 if head_dim == 128 else 128)
        spec = _build_sm12x_auto_attn_spec(name, target, head_dim, bc)
        if verify:
            verify_schedule(spec, stage_cap=None)
        return spec

    bm = 128
    bc = int(block_kv) if block_kv is not None else (128 if (head_dim == 128 and needs_online_rescale) else 64)
    if bc not in (64, 128):
        raise EmitError("E-WS", f"auto_attention_schedule supports block_kv in (64, 128), got {bc}", Where.here(), "use 64 or 128")

    use_pp = (needs_online_rescale or head_dim == 128) if ping_pong == "auto" else bool(ping_pong)
    cg = (2 if (use_pp and not (head_dim == 128 and bc == 128)) else 1) if cta_group == "auto" else int(cta_group)
    if not use_pp:
        cg = 1
    if cg not in (1, 2):
        raise EmitError("E-WS", f"cta_group must be 1 or 2, got {cg}", Where.here(), "use 1, 2, or 'auto'")

    q_stage = 2 if use_pp else 1
    q_bytes = bm * head_dim * 2
    kv_bytes = (bc // cg) * head_dim * 2
    smem_cap = max(tgt.smem_capacity, tgt.max_cluster_smem_cap)
    fixed_smem = q_stage * q_bytes + (bm * 64 * 2 if (use_pp and needs_online_rescale) else 0) + 4096

    if kv_stages == "auto":
        chosen_kv = 2
        stage_cands = (6, 5, 4, 3, 2) if target.startswith("sm_107") else (4, 3, 2)
        for st in stage_cands:
            if fixed_smem + 2 * st * kv_bytes <= smem_cap:
                chosen_kv = st
                break
    else:
        chosen_kv = int(kv_stages)
    smem_bytes = fixed_smem + 2 * chosen_kv * kv_bytes

    s_reps = max(1, bc // 32)
    o_reps = max(1, head_dim // 32)
    pro_sync = (SchedStep("named_barrier", "init"),)
    tail_sync = (SchedStep("named_barrier", "exit"),)

    if not use_pp:
        # 6-warp (192 thr) single-stage schedule: 4 compute + 1 MMA + 1 TMA, 256 TMEM cols
        roles = (
            Tcgen05Role("compute", warps=4, regs=0, cta_scope="all", kind="epilogue", warp_offset=0),
            Tcgen05Role("mma", warps=1, regs=0, cta_scope="leader", kind="mma", warp_offset=4),
            Tcgen05Role("tma", warps=1, regs=0, cta_scope="leader", kind="load", warp_offset=5),
        )
        tmem_res = (
            TmemResident("tS", col_start=0, cols=bc, dtype="f32", layout="acc", stages=1, alias_group="sp0"),
            TmemResident("tP", col_start=bc // 2, cols=bc // 2, dtype="bf16", layout="operand_a", stages=1, alias_group="sp0"),
            TmemResident("tO", col_start=128, cols=head_dim, dtype="f32", layout="acc", stages=1),
        )
        channels = (
            Tcgen05Channel("q", "tma_to_mma", "tma", ("mma",), 1, "cta", q_bytes, 1, resource="sQ"),
            Tcgen05Channel("k", "tma_to_mma", "tma", ("mma",), chosen_kv, "cta", kv_bytes, 1, resource="sK"),
            Tcgen05Channel("v", "tma_to_mma", "tma", ("mma",), chosen_kv, "cta", kv_bytes, 1, resource="sV"),
            Tcgen05Channel("s", "mma_to_threads", "mma", ("compute",), 1, "cta", 0, 1, resource="tS"),
            Tcgen05Channel("p", "threads_to_mma", "compute", ("mma",), 1, "cta", 0, 1, resource="tP"),
            Tcgen05Channel("o", "mma_to_threads", "mma", ("compute",), 1, "cta", 0, 1, resource="tO"),
        )
        o_steps = (
            (
                SchedStep("wait", "o"),
                SchedStep("tmem_load", "o", multiplicity=2 * o_reps),
                SchedStep("wait_tmem_ld", "o", multiplicity=2),
                SchedStep("tmem_store", "o", multiplicity=o_reps),
                SchedStep("wait_tmem_st", "o"),
                SchedStep("release", "o"),
            )
            if needs_online_rescale
            else (
                SchedStep("wait", "o"),
                SchedStep("tmem_load", "o", multiplicity=o_reps),
                SchedStep("wait_tmem_ld", "o"),
                SchedStep("release", "o"),
            )
        )
        tma_sched = RoleSchedule(
            role="tma",
            prologue=pro_sync,
            per_tile=(SchedStep("acquire", "q"), SchedStep("issue_tma", "q", bytes=q_bytes, operand="q"), SchedStep("commit", "q")),
            per_k=(
                SchedStep("acquire", "k"), SchedStep("issue_tma", "k", bytes=kv_bytes, operand="k"), SchedStep("commit", "k"),
                SchedStep("acquire", "v"), SchedStep("issue_tma", "v", bytes=kv_bytes, operand="v"), SchedStep("commit", "v"),
            ),
            tail=(SchedStep("tail_drain", "q"), SchedStep("tail_drain", "k"), SchedStep("tail_drain", "v")) + tail_sync,
        )
        mma_sched = RoleSchedule(
            role="mma",
            prologue=pro_sync + (SchedStep("tmem_alloc", "tS"),),
            per_tile=(SchedStep("wait", "q"),),
            per_k=(
                SchedStep("wait", "k"), SchedStep("acquire", "s"), SchedStep("issue_mma", sources=("q", "k"), dest="s"),
                SchedStep("commit", "s"), SchedStep("release", "k"),
                SchedStep("wait", "v"), SchedStep("wait", "p"), SchedStep("acquire", "o"),
                SchedStep("issue_mma", sources=("p", "v"), dest="o"), SchedStep("commit", "o"),
                SchedStep("release", "p"), SchedStep("release", "v"),
            ),
            per_tile_epilogue=(SchedStep("release", "q"),),
            tail=(SchedStep("tail_drain", "s"), SchedStep("tail_drain", "o")) + tail_sync + (SchedStep("tmem_dealloc", "tS"),),
        )
        comp_sched = RoleSchedule(
            role="compute",
            prologue=pro_sync,
            per_k=(
                SchedStep("wait", "s"), SchedStep("tmem_load", "s", multiplicity=s_reps), SchedStep("wait_tmem_ld", "s"),
                SchedStep("release", "s"), SchedStep("acquire", "p"), SchedStep("tmem_store", "p", multiplicity=s_reps),
                SchedStep("wait_tmem_st", "p"), SchedStep("commit", "p"),
            ) + o_steps,
            tail=(SchedStep("tail_drain", "p"),) + tail_sync,
        )
        spec = Tcgen05Spec(
            name=name,
            roles=roles,
            tmem_residents=tmem_res,
            channels=channels,
            named_barriers=(NamedBarrierSpec(2, 192, "TMEM allocation retrieve"),),
            schedules=(tma_sched, mma_sched, comp_sched),
            smem_bytes=smem_bytes,
            smem_cap=smem_cap,
            tmem_cols=256,
            cta_group=1,
            target=target,
        )
    else:
        # 2-stage Q ping-pong schedule: 512 TMEM cols; 16 warps w/ Correction WG or 12 warps without online rescale
        pro_sync = (SchedStep("cluster_sync"), SchedStep("named_barrier", "init")) if cg == 2 else pro_sync
        tail_sync = (SchedStep("named_barrier", "exit"), SchedStep("cluster_sync")) if cg == 2 else tail_sync
        scope = "cluster" if cg == 2 else "cta"
        if needs_online_rescale:
            roles = pack_roles([
                ("softmax0", "epilogue", 4, 192),
                ("softmax1", "epilogue", 4, 192),
                ("correction", "elementwise", 4, 72),
                ("mma", "mma", 1, 56),
                ("tma", "load", 1, 56),
                ("pad", "padding", 2, 56),
            ])
            n_thr = 512
            o_consumer = ("correction",)
            sm0_name, sm1_name = "softmax0", "softmax1"
        else:
            # 12 warps (384 thr, 64,512 reg pool): 208 + 208 + 88 = 504 * 128 = 64,512 exact!
            roles = pack_roles([
                ("compute0", "epilogue", 4, 208),
                ("compute1", "epilogue", 4, 208),
                ("mma", "mma", 1, 88),
                ("tma", "load", 1, 88),
                ("pad", "padding", 2, 88),
            ])
            n_thr = 384
            o_consumer = ("compute0",)
            sm0_name, sm1_name = "compute0", "compute1"

        tmem_res = (
            TmemResident("tS0", col_start=0, cols=bc, dtype="f32", layout="acc", stages=1, alias_group="sp0"),
            TmemResident("tP0", col_start=bc // 2, cols=bc // 2, dtype="bf16", layout="operand_a", stages=1, alias_group="sp0"),
            TmemResident("tS1", col_start=128, cols=bc, dtype="f32", layout="acc", stages=1, alias_group="sp1"),
            TmemResident("tP1", col_start=128 + bc // 2, cols=bc // 2, dtype="bf16", layout="operand_a", stages=1, alias_group="sp1"),
            TmemResident("tO0", col_start=256, cols=head_dim, dtype="f32", layout="acc", stages=1),
            TmemResident("tO1", col_start=384, cols=head_dim, dtype="f32", layout="acc", stages=1),
        )
        channels = (
            Tcgen05Channel("q0", "tma_to_mma", "tma", ("mma",), 1, scope, q_bytes, cg, resource="sQ0"),
            Tcgen05Channel("q1", "tma_to_mma", "tma", ("mma",), 1, scope, q_bytes, cg, resource="sQ1"),
            Tcgen05Channel("k", "tma_to_mma", "tma", ("mma",), chosen_kv, scope, kv_bytes, cg, resource="sK"),
            Tcgen05Channel("v", "tma_to_mma", "tma", ("mma",), chosen_kv, scope, kv_bytes, cg, resource="sV"),
            Tcgen05Channel("s0", "mma_to_threads", "mma", (sm0_name,), 1, scope, 0, cg, resource="tS0"),
            Tcgen05Channel("p0", "threads_to_mma", sm0_name, ("mma",), 1, scope, 0, cg, resource="tP0"),
            Tcgen05Channel("s1", "mma_to_threads", "mma", (sm1_name,), 1, scope, 0, cg, resource="tS1"),
            Tcgen05Channel("p1", "threads_to_mma", sm1_name, ("mma",), 1, scope, 0, cg, resource="tP1"),
            Tcgen05Channel("o0", "mma_to_threads", "mma", o_consumer, 1, scope, 0, cg, resource="tO0"),
            Tcgen05Channel("o1", "mma_to_threads", "mma", ("correction",) if needs_online_rescale else (sm1_name,), 1, scope, 0, cg, resource="tO1"),
        )
        tma_sched = RoleSchedule(
            role="tma",
            prologue=pro_sync,
            per_tile=(
                SchedStep("acquire", "q0"), SchedStep("issue_tma", "q0", bytes=q_bytes, operand="q0"), SchedStep("commit", "q0"),
                SchedStep("acquire", "q1"), SchedStep("issue_tma", "q1", bytes=q_bytes, operand="q1"), SchedStep("commit", "q1"),
            ),
            per_k=(
                SchedStep("acquire", "k"), SchedStep("issue_tma", "k", bytes=kv_bytes, operand="k"), SchedStep("commit", "k"),
                SchedStep("acquire", "v"), SchedStep("issue_tma", "v", bytes=kv_bytes, operand="v"), SchedStep("commit", "v"),
            ),
            tail=(SchedStep("tail_drain", "q0"), SchedStep("tail_drain", "q1"), SchedStep("tail_drain", "k"), SchedStep("tail_drain", "v")) + tail_sync,
        )
        mma_sched = RoleSchedule(
            role="mma",
            prologue=pro_sync + (SchedStep("tmem_alloc", "tS0"),),
            per_tile=(SchedStep("wait", "q0"), SchedStep("wait", "q1")),
            per_k=(
                SchedStep("wait", "k"),
                SchedStep("acquire", "s0"), SchedStep("issue_mma", sources=("q0", "k"), dest="s0"), SchedStep("commit", "s0"),
                SchedStep("acquire", "s1"), SchedStep("issue_mma", sources=("q1", "k"), dest="s1"), SchedStep("commit", "s1"),
                SchedStep("release", "k"),
                SchedStep("wait", "v"),
                SchedStep("wait", "p0"), SchedStep("acquire", "o0"), SchedStep("issue_mma", sources=("p0", "v"), dest="o0"),
                SchedStep("commit", "o0"), SchedStep("release", "p0"),
                SchedStep("wait", "p1"), SchedStep("acquire", "o1"), SchedStep("issue_mma", sources=("p1", "v"), dest="o1"),
                SchedStep("commit", "o1"), SchedStep("release", "p1"),
                SchedStep("release", "v"),
            ),
            per_tile_epilogue=(SchedStep("release", "q0"), SchedStep("release", "q1")),
            tail=(
                SchedStep("tail_drain", "s0"), SchedStep("tail_drain", "s1"),
                SchedStep("tail_drain", "o0"), SchedStep("tail_drain", "o1"),
                SchedStep("named_barrier", "exit"),
                SchedStep("tmem_dealloc", "tS0"),
            ) + ((SchedStep("cluster_sync"),) if cg == 2 else ()),
        )
        sm0_base = (
            SchedStep("wait", "s0"), SchedStep("tmem_load", "s0", multiplicity=s_reps), SchedStep("wait_tmem_ld", "s0"),
            SchedStep("release", "s0"), SchedStep("acquire", "p0"), SchedStep("tmem_store", "p0", multiplicity=s_reps),
            SchedStep("wait_tmem_st", "p0"), SchedStep("commit", "p0"),
        )
        sm1_base = (
            SchedStep("wait", "s1"), SchedStep("tmem_load", "s1", multiplicity=s_reps), SchedStep("wait_tmem_ld", "s1"),
            SchedStep("release", "s1"), SchedStep("acquire", "p1"), SchedStep("tmem_store", "p1", multiplicity=s_reps),
            SchedStep("wait_tmem_st", "p1"), SchedStep("commit", "p1"),
        )
        pad_sched = RoleSchedule(role="pad", prologue=pro_sync, tail=tail_sync)
        if needs_online_rescale:
            sm0_sched = RoleSchedule(role=sm0_name, prologue=pro_sync, per_k=sm0_base, tail=(SchedStep("tail_drain", "p0"),) + tail_sync)
            sm1_sched = RoleSchedule(role=sm1_name, prologue=pro_sync, per_k=sm1_base, tail=(SchedStep("tail_drain", "p1"),) + tail_sync)
            corr_sched = RoleSchedule(
                role="correction",
                prologue=pro_sync,
                per_k=(
                    SchedStep("wait", "o0"), SchedStep("tmem_load", "o0", multiplicity=o_reps), SchedStep("wait_tmem_ld", "o0"),
                    SchedStep("tmem_store", "o0", multiplicity=o_reps), SchedStep("wait_tmem_st", "o0"), SchedStep("release", "o0"),
                    SchedStep("wait", "o1"), SchedStep("tmem_load", "o1", multiplicity=o_reps), SchedStep("wait_tmem_ld", "o1"),
                    SchedStep("tmem_store", "o1", multiplicity=o_reps), SchedStep("wait_tmem_st", "o1"), SchedStep("release", "o1"),
                ),
                tail=tail_sync,
            )
            scheds = (tma_sched, mma_sched, sm0_sched, sm1_sched, corr_sched, pad_sched)
        else:
            sm0_sched = RoleSchedule(
                role=sm0_name, prologue=pro_sync,
                per_k=sm0_base + (SchedStep("wait", "o0"), SchedStep("tmem_load", "o0", multiplicity=o_reps), SchedStep("wait_tmem_ld", "o0"), SchedStep("release", "o0")),
                tail=(SchedStep("tail_drain", "p0"),) + tail_sync,
            )
            sm1_sched = RoleSchedule(
                role=sm1_name, prologue=pro_sync,
                per_k=sm1_base + (SchedStep("wait", "o1"), SchedStep("tmem_load", "o1", multiplicity=o_reps), SchedStep("wait_tmem_ld", "o1"), SchedStep("release", "o1")),
                tail=(SchedStep("tail_drain", "p1"),) + tail_sync,
            )
            scheds = (tma_sched, mma_sched, sm0_sched, sm1_sched, pad_sched)
        spec = Tcgen05Spec(
            name=name,
            roles=roles,
            tmem_residents=tmem_res,
            channels=channels,
            named_barriers=(NamedBarrierSpec(9, n_thr, "TMEM allocation retrieve"),),
            schedules=scheds,
            smem_bytes=smem_bytes,
            smem_cap=smem_cap,
            tmem_cols=512,
            cta_group=cg,
            target=target,
        )

    if verify:
        verify_schedule(spec)
    return spec


def enumerate_attention_schedules(
    name: str,
    *,
    target: str = "sm_100f",
    head_dim: int = 128,
    needs_online_rescale: bool = True,
) -> list[Tcgen05Spec]:
    """Enumerate and Peled-POR-verify all legal Blackwell attention schedule variants on CPU."""
    tgt = TARGETS[target]
    if not tgt.has("tcgen05"):
        bcs = (64, 128) if head_dim == 64 else (64,)
        return [auto_attention_schedule(f"{name}_bc{bc}", target=target, head_dim=head_dim, block_kv=bc) for bc in bcs]
    specs: list[Tcgen05Spec] = []
    configs = (
        ("q1_cta1_bc64", 64, False, 1),
        ("pp_cta1_bc64", 64, True, 1),
        ("pp_cta2_bc64", 64, True, 2),
        ("pp_cta1_bc128", 128, True, 1),
        ("pp_cta2_bc128", 128, True, 2),
    )
    for tag, bc, pp, cg in configs:
        try:
            sp = auto_attention_schedule(
                f"{name}_{tag}",
                target=target,
                head_dim=head_dim,
                block_kv=bc,
                needs_online_rescale=needs_online_rescale,
                ping_pong=pp,
                cta_group=cg,
                verify=True,
            )
            specs.append(sp)
        except EmitError:
            continue
    return specs


_GEMM_DTYPE_SPEC: dict[str, tuple[int, int, int, str | None]] = {
    # dtype -> (elem_bits, default_tile_k, sf_vec_or_0, sf_dtype_or_None)
    "bf16": (16, 64, 0, None),
    "fp16": (16, 64, 0, None),
    "mx8": (8, 128, 32, "e8m0"),
    "mxfp4": (4, 256, 32, "e8m0"),
    "nvfp4": (4, 256, 16, "e4m3"),
}


def auto_gemm_schedule(
    name: str,
    *,
    target: str = "sm_100f",
    dtype: str = "bf16",
    tile_mn: tuple[int, int] | None = None,
    tile_k: int | None = None,
    cta_group: int | None = None,
    has_epilogue: bool = True,
    verify: bool = True,
) -> Tcgen05Spec:
    """Synthesize a legal, Peled-POR-verified Blackwell GEMM schedule from high-level intent.

    Eliminates manual warp counts, register budgets, SMEM staging depth, TMEM column layouts
    (including block-scaled ``tSFA``/``tSFB`` columns for MXFP8/MXFP4/NVFP4), and barrier wiring.
    """
    if target not in TARGETS:
        raise EmitError("E-TARGET", f"unknown target {target!r}", None, f"use one of {sorted(TARGETS)}")
    dt_key = str(dtype).lower()
    if dt_key not in _GEMM_DTYPE_SPEC:
        raise ValueError(f"Unsupported GEMM dtype {dtype!r}; choose from {sorted(_GEMM_DTYPE_SPEC)}")

    tgt = TARGETS[target]
    smem_cap = int(tgt.smem_capacity)
    elem_bits, def_tk, sf_vec, sf_dt = _GEMM_DTYPE_SPEC[dt_key]
    tk = int(tile_k) if tile_k is not None else def_tk
    is_blockscaled = sf_vec > 0

    # SM12x desk path (warp-MMA, 101 KiB SMEM, 0 TMEM)
    if not tgt.has("tcgen05"):
        if cta_group not in (None, 1):
            raise EmitError("E-ARCH", f"{target} has no 2-CTA tcgen05 cluster", None, "use cta_group=1 or target='sm_100f'")
        tm, tn = tile_mn if tile_mn is not None else (128, 128)
        a_b = (tm * tk * elem_bits) // 8
        b_b = (tn * tk * elem_bits) // 8
        sf_b = (tm + tn) * (tk // sf_vec) if is_blockscaled else 0
        ab_stage_b = a_b + b_b + sf_b
        epi_b = (2 * 64 * 64 * 2) if has_epilogue else 0
        ab_stages = max(1, min(3, (smem_cap - epi_b - 2048) // max(1, ab_stage_b)))
        smem_bytes = ab_stages * ab_stage_b + epi_b + 512
        if smem_bytes > smem_cap:
            raise EmitError("E-SMEM", f"tile {(tm, tn, tk)} ({smem_bytes}B) exceeds {target} SMEM ({smem_cap}B)", None, "use smaller tile_mn")
        roles = (
            Tcgen05Role("compute", "epilogue", warps=8, regs=0, cta_scope="all", warp_offset=0),
            Tcgen05Role("tma", "load", warps=1, regs=0, cta_scope="all", warp_offset=8),
        )
        ch_ab = Tcgen05Channel(
            "ab", "async_ring", "tma", ("compute",), ab_stages, "cta", 0, 1,
            resource="sAB", stage_bytes=ab_stage_b,
        )
        tma_s = RoleSchedule("tma", per_k=(SchedStep("acquire", "ab"), SchedStep("commit", "ab")), tail=(SchedStep("tail_drain", "ab"),))
        comp_s = RoleSchedule("compute", per_k=(SchedStep("wait", "ab"), SchedStep("release", "ab")))
        spec = Tcgen05Spec(
            name=name,
            roles=roles,
            tmem_residents=(),
            channels=(ch_ab,),
            named_barriers=(),
            schedules=(comp_s, tma_s),
            smem_bytes=smem_bytes,
            smem_cap=smem_cap,
            tmem_cols=0,
            cta_group=1,
            target=target,
        )
        if verify:
            verify_schedule(spec, stage_cap=None)
        return spec

    # SM10x datacenter Blackwell tcgen05 path (512-col TMEM, 227 KiB SMEM, 1-CTA or 2-CTA)
    cg = int(cta_group) if cta_group is not None else 2
    if cg not in (1, 2):
        raise ValueError(f"cta_group must be 1 or 2, got {cg}")
    mma_m, mma_n = tile_mn if tile_mn is not None else ((256, 256) if cg == 2 else (128, 128))
    cta_m = mma_m // cg
    if cta_m not in (64, 128):
        raise EmitError("E-ARCH", f"invalid cta_m={cta_m} from tile_mn={(mma_m, mma_n)}, cta_group={cg}", None, "use mma_m=128*cta_group")
    if mma_n not in (64, 128, 256):
        raise EmitError("E-ARCH", f"invalid mma_n={mma_n}", None, "use mma_n in (64, 128, 256)")

    # TMEM columns: double-buffered accumulator if it fits alongside scale factors
    sfa_cols, sfb_cols = tcgen05_sf_tmem_cols(cta_m, mma_n, tk, sf_vec) if is_blockscaled else (0, 0)
    sf_cols = sfa_cols + sfb_cols
    acc_stages = 2 if (2 * mma_n + sf_cols <= 512) else 1
    used_tmem = acc_stages * mma_n + sf_cols
    tmem_cols = next((c for c in TCGEN05_VALID_TMEM_COLS if c >= used_tmem), 0)
    if tmem_cols == 0 or used_tmem > 512:
        raise EmitError("E-TMEM", f"TMEM demand {used_tmem} cols exceeds 512", None, "reduce mma_n")

    a_b = (cta_m * tk * elem_bits) // 8
    b_b = ((mma_n // cg) * tk * elem_bits) // 8
    sfa_b = cta_m * (tk // sf_vec) if is_blockscaled else 0
    sfb_b = mma_n * (tk // sf_vec) if is_blockscaled else 0
    ab_stage_b = a_b + b_b + sfa_b + sfb_b
    epi_stages = 4 if has_epilogue else 0
    epi_b = epi_stages * min(64, cta_m) * min(64, mma_n) * 2
    ab_stages = max(1, min(6, (smem_cap - epi_b - 2048) // max(1, ab_stage_b)))
    smem_bytes = ab_stages * ab_stage_b + epi_b + 512
    if smem_bytes > smem_cap:
        raise EmitError("E-SMEM", f"GEMM tile {(mma_m, mma_n, tk)} ({smem_bytes}B) exceeds {smem_cap}B", None, "use smaller tile")

    roles = (
        Tcgen05Role("epilogue", "epilogue", warps=4, regs=192, cta_scope="all", warp_offset=0),
        Tcgen05Role("mma", "mma", warps=1, regs=72, cta_scope="leader", warp_offset=4),
        Tcgen05Role("tma", "load", warps=1, regs=72, cta_scope="all", warp_offset=5),
    )
    tmem_res: tuple[TmemResident, ...] = (
        (
            TmemResident("tAcc", col_start=0, cols=mma_n, dtype="f32", layout="acc", stages=acc_stages),
            TmemResident("tSFA", col_start=acc_stages * mma_n, cols=sfa_cols, dtype=str(sf_dt), layout="scale", stages=1),
            TmemResident("tSFB", col_start=acc_stages * mma_n + sfa_cols, cols=sfb_cols, dtype=str(sf_dt), layout="scale", stages=1),
        )
        if is_blockscaled
        else (TmemResident("tAcc", col_start=0, cols=mma_n, dtype="f32", layout="acc", stages=acc_stages),)
    )
    channels = (
        Tcgen05Channel("ab", "tma_to_mma", "tma", ("mma",), ab_stages, "cluster", ab_stage_b, cg, resource="sAB"),
        Tcgen05Channel("acc", "mma_to_threads", "mma", ("epilogue",), acc_stages, "cluster", 0, cg, resource="tAcc"),
    )
    pro_sync = (SchedStep("cluster_sync", "init"),) if cg == 2 else (SchedStep("named_barrier", "init"),)
    tail_sync = (SchedStep("named_barrier", "exit"),)
    post_dealloc = (SchedStep("cluster_sync", "done"),) if cg == 2 else ()
    epi_subtiles = max(1, (cta_m // min(128, cta_m)) * (mma_n // min(32, mma_n)))
    epi_store = (
        (SchedStep("fence_proxy", "sC", multiplicity=epi_subtiles), SchedStep("tma_store_commit", "sC", multiplicity=epi_subtiles))
        if has_epilogue else ()
    )
    epi_tail_wait = (SchedStep("tma_store_wait", "sC", wait_group=0),) if has_epilogue else ()
    epi_s = RoleSchedule(
        role="epilogue",
        prologue=pro_sync,
        per_tile_epilogue=(
            SchedStep("wait", "acc"),
            SchedStep("tmem_load", "acc", multiplicity=epi_subtiles),
            SchedStep("wait_tmem_ld", "acc"),
        ) + epi_store + (SchedStep("release", "acc"),),
        tail=epi_tail_wait + tail_sync + post_dealloc,
    )
    bs_cp = (SchedStep("tmem_copy", target="ab", dest="tSFA"), SchedStep("tmem_copy", target="ab", dest="tSFB")) if is_blockscaled else ()
    mma_s = RoleSchedule(
        role="mma",
        prologue=pro_sync + (SchedStep("tmem_alloc", "tAcc"),),
        per_tile=(SchedStep("acquire", "acc"),),
        per_k=(SchedStep("wait", "ab"),) + bs_cp + (SchedStep("issue_mma", sources=("ab",), dest="acc"), SchedStep("release", "ab")),
        per_tile_epilogue=(SchedStep("commit", "acc"),),
        tail=(SchedStep("tail_drain", "acc"),) + tail_sync + (SchedStep("tmem_dealloc", "tAcc"),) + post_dealloc,
    )
    tma_s = RoleSchedule(
        role="tma",
        prologue=pro_sync,
        per_k=(SchedStep("acquire", "ab"), SchedStep("issue_tma", "ab", bytes=ab_stage_b, operand="ab"), SchedStep("commit", "ab")),
        tail=(SchedStep("tail_drain", "ab"),) + tail_sync + post_dealloc,
    )
    spec = Tcgen05Spec(
        name=name,
        roles=roles,
        tmem_residents=tmem_res,
        channels=channels,
        named_barriers=(
            NamedBarrierSpec(1, 128, "epilogue SMEM store staging"),
            NamedBarrierSpec(2, sum(r.threads for r in roles), "TMEM allocation retrieve"),
        ),
        schedules=(epi_s, mma_s, tma_s),
        smem_bytes=smem_bytes,
        smem_cap=smem_cap,
        tmem_cols=tmem_cols,
        cta_group=cg,
        target=target,
    )
    if verify:
        verify_schedule(spec)
    return spec


def enumerate_gemm_schedules(
    name: str,
    *,
    target: str = "sm_100f",
    dtype: str = "bf16",
    has_epilogue: bool = True,
) -> list[Tcgen05Spec]:
    """Enumerate and Peled-POR-verify legal Blackwell GEMM schedule variants on CPU."""
    tgt = TARGETS[target]
    if not tgt.has("tcgen05"):
        configs: tuple[tuple[str, tuple[int, int], int], ...] = (
            ("128x128", (128, 128), 1),
            ("128x64", (128, 64), 1),
        )
    else:
        configs = (
            ("cta1_128x128", (128, 128), 1),
            ("cta1_128x256", (128, 256), 1),
            ("cta2_256x128", (256, 128), 2),
            ("cta2_256x256", (256, 256), 2),
        )
    specs: list[Tcgen05Spec] = []
    for tag, tmn, cg in configs:
        try:
            specs.append(
                auto_gemm_schedule(
                    f"{name}_{tag}",
                    target=target,
                    dtype=dtype,
                    tile_mn=tmn,
                    cta_group=cg,
                    has_epilogue=has_epilogue,
                    verify=True,
                )
            )
        except EmitError:
            continue
    return specs


def auto_attention_bwd_schedule(
    name: str = "attn_bwd",
    *,
    target: str = "sm_100f",
    head_dim: int = 128,
    cta_group: int | str = "auto",
    q_stages: int | None = None,
    nondet_dq: bool = False,
    verify: bool = True,
) -> Tcgen05Spec:
    """Synthesize a Peled-POR-verified SM10x 5-MMA KV-outer ``tcgen05`` attention backward schedule."""
    from ._core.ws.tcgen05_attn_bwd import attn_bwd_default_stages, build_tcgen05_attn_bwd_spec

    if target not in TARGETS:
        raise EmitError("E-WS", f"unknown target {target!r}", Where.here(), f"one of {sorted(TARGETS)}")
    tgt = TARGETS[target]
    if not tgt.has("tcgen05"):
        raise EmitError(
            "E-WS",
            f"auto_attention_bwd_schedule requires a tcgen05 target (sm_100f/sm_103f), got {target!r}",
            Where.here(),
            "target sm_100f or sm_103f",
        )
    d_val = int(head_dim)
    if d_val not in (64, 128, 256):
        raise EmitError("E-WS", f"auto_attention_bwd_schedule supports head_dim in (64, 128, 256), got {head_dim}", Where.here(), "use 64, 128, or 256")
    cg = (2 if d_val == 128 else 1) if cta_group == "auto" else int(cta_group)
    if cg == 2 and d_val != 128:
        raise EmitError("E-WS", f"cta_group=2 backward requires head_dim=128, got {d_val}", Where.here(), "use cta_group=1 for D=64 or D=256")
    def_qs, _ = attn_bwd_default_stages(d_val, cta_group=cg)
    qs = def_qs if q_stages is None else int(q_stages)
    spec = build_tcgen05_attn_bwd_spec(
        head_dim=d_val,
        cta_group=cg,
        q_stages=qs,
        nondet_dq=bool(nondet_dq),
        target=target,
        name=name,
    )
    if verify:
        verify_schedule(spec, stage_cap=None)
    return spec


def enumerate_attention_bwd_schedules(
    name: str = "attn_bwd",
    *,
    target: str = "sm_100f",
    head_dim: int = 128,
    nondet_dq: bool = False,
) -> list[Tcgen05Spec]:
    """Enumerate and Peled-POR-verify legal SM10x attention backward CTA schedules on CPU."""
    from ._core.ws.tcgen05_attn_bwd import attn_bwd_default_stages

    cgs = (2, 1) if int(head_dim) == 128 else (1,)
    specs: list[Tcgen05Spec] = []
    seen: set[tuple[int, int]] = set()
    for cg in cgs:
        def_qs, _ = attn_bwd_default_stages(int(head_dim), cta_group=cg)
        for qs in (def_qs, 1, 2, 3):
            if (cg, qs) in seen:
                continue
            try:
                sp = auto_attention_bwd_schedule(
                    f"{name}_{cg}cta_qs{qs}",
                    target=target,
                    head_dim=head_dim,
                    cta_group=cg,
                    q_stages=qs,
                    nondet_dq=nondet_dq,
                    verify=True,
                )
            except EmitError:
                continue
            seen.add((cg, qs))
            specs.append(sp)
    return specs


def default_attention_bwd_candidates(
    head_dim: int = 128,
    *,
    target: str = "sm_100f",
    nondet_dq: bool = False,
    causal: bool = True,
    max_candidates: int = 6,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Peled-POR-verified SM10x 3-kernel attention backward autotune candidates on CPU."""
    from ._core.ws.tcgen05_attn_bwd import attn_bwd_default_stages

    d_val = int(head_dim)
    def_cg = 2 if d_val == 128 else 1
    def_qs, _ = attn_bwd_default_stages(d_val, cta_group=def_cg)
    raw: list[tuple[str, dict[str, Any]]] = [
        ("default", {"cta_group": def_cg, "q_stages": def_qs, "use_spt": None, "nondet_dq": bool(nondet_dq)}),
    ]
    # Add Peled-POR-verified (cta_group, q_stages) alternatives
    for sp in enumerate_attention_bwd_schedules(target=target, head_dim=d_val, nondet_dq=nondet_dq):
        cg = int(sp.cta_group)
        qs = next((int(ch.stages) for ch in sp.channels if ch.name == "q"), def_qs)
        if (cg, qs) == (def_cg, def_qs):
            continue
        raw.append((f"cta{cg}_qs{qs}", {"cta_group": cg, "q_stages": qs, "use_spt": None, "nondet_dq": bool(nondet_dq)}))
    if causal:
        raw.append(("no_spt", {"cta_group": def_cg, "q_stages": def_qs, "use_spt": False, "nondet_dq": bool(nondet_dq)}))
        raw.append(("spt_on", {"cta_group": def_cg, "q_stages": def_qs, "use_spt": True, "nondet_dq": bool(nondet_dq)}))

    out: list[tuple[str, dict[str, Any]]] = []
    seen_cfg: set[tuple[Any, ...]] = set()
    for lbl, cfg in raw:
        key = (cfg["cta_group"], cfg["q_stages"], cfg["use_spt"], cfg["nondet_dq"])
        if key in seen_cfg:
            continue
        seen_cfg.add(key)
        out.append((lbl, cfg))
        if len(out) >= max_candidates:
            break
    return out


__all__ = [
    "TCGEN05_MAX_CTA_THREADS",
    "TCGEN05_MAX_REGS",
    "TCGEN05_MIN_REGS",
    "TCGEN05_REG_POOL",
    "TCGEN05_RUBIN_EXCLUSIVE_TMEM_COLS",
    "TCGEN05_RUBIN_TMEM_COLS",
    "TCGEN05_VALID_TMEM_COLS",
    "NamedBarrierSpec",
    "RoleSchedule",
    "SchedStep",
    "Tcgen05Channel",
    "Tcgen05Role",
    "Tcgen05Spec",
    "TmemResident",
    "auto_attention_bwd_schedule",
    "auto_attention_schedule",
    "auto_gemm_schedule",
    "cta_reg_pool_ceiling",
    "default_attention_bwd_candidates",
    "emit_schedule_skeleton",
    "enumerate_attention_bwd_schedules",
    "enumerate_attention_schedules",
    "enumerate_gemm_schedules",
    "pack_roles",
    "summarize_schedule",
    "tcgen05_sf_tmem_cols",
    "tmem_alloc_chunks",
    "tmem_needs_exclusive",
    "tmem_round_up_cols",
    "verify_schedule",
]
