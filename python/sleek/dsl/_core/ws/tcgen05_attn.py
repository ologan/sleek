# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarative ``Tcgen05Spec`` builders for SM100/SM103 and SM120 attention pipelines.

Strictly standard-library Python: no ``cutlass``, ``torch``, or ``numpy`` imports.
"""
from __future__ import annotations

from ..base import TARGETS, EmitError
from .spec import (
    NamedBarrierSpec,
    RoleSchedule,
    SchedStep,
    Tcgen05Channel,
    Tcgen05Role,
    Tcgen05Spec,
    TmemPacker,
    TmemResident,
    _spec_prog_name,
)


def build_tcgen05_attn_spec(prog, plan) -> Tcgen05Spec:
    """Declarative ``Tcgen05Spec`` for SM100/SM103
    online-softmax causal GQA prefill attention (``cta_group=1``, ``q_stage=1`` or ``q_stage=2`` 512-col FA4 ping-pong).

    Supports all four ``(Bc, D)`` combinations: ``(64, 64)``, ``(64, 128)``, ``(128, 64)``, ``(128, 128)``.
      - ``q_stage=1`` (6 warps = 192 threads, 256 TMEM cols):
        ``tS [0..Bc)``, ``tP [Bc//2..Bc)``, ``tO [128..128+D)``.
      - ``q_stage=2`` (16 warps = 512 threads, 512 TMEM cols, 4-warpgroup correction-WG + optional CLC scheduler):
        ``tS0 [0..Bc)``, ``tP0 [Bc//2..Bc)``, ``tS1 [128..128+Bc)``, ``tP1 [128+Bc//2..128+Bc)``,
        ``tO0 [256..256+D)``, ``tO1 [384..384+D)``.
        Shared K/V TMA loads serve both Q0 and Q1; MMA overlaps Q0/Q1 QK and PV with softmax0/softmax1.
    """
    if (
        getattr(getattr(plan, "_selected_rule", None), "skeleton", "") == "attn_lowp_tcgen05"
        or str(plan.get("mma_op", "")) == "tcgen05.mma.cta_group::1.kind::f16"
    ):
        from .tcgen05_attn_lowp import build_tcgen05_attn_lowp_spec
        return build_tcgen05_attn_lowp_spec(prog, plan)
    if bool(plan.get("tcgen05.attn_ring_pipeline", False)):
        return build_tcgen05_attn_ring_spec(prog, plan)
    if int(plan.get("tcgen05.attn_cta_group", 1)) == 2:
        return build_tcgen05_attn_2cta_spec(prog, plan)
    q_stage = int(plan.get("tcgen05.q_stage", 1))
    use_clc = (str(plan.get("tcgen05.attn_sched", "static")) == "clc")
    use_corr_wg = bool(plan.get("tcgen05.correction_wg", False))
    use_tma_o = bool(plan.get("tcgen05.use_tma_o", False))
    so_stages = int(plan.get("tcgen05.attn_so_stages", 1)) if use_tma_o else 1
    rescale_pipe = str(plan.get("tcgen05.attn_rescale_pipe", "none"))
    pack_gqa = bool(plan.get("tcgen05.pack_gqa", False))
    attn_opt = str(plan.get("tcgen05.attn_opt", "v1"))
    unified_softmax = bool(plan.get("tcgen05.attn_unified_softmax", False))
    clc_stages = int(plan.get("tcgen05.attn_clc_stages", 1)) if use_clc else 1
    so_alias_sq = bool(plan.get("tcgen05.attn_so_alias_sq", False)) and use_tma_o
    o_interior_skip = bool(plan.get("tcgen05.attn_o_interior_skip", False))
    early_q_rel = (clc_stages > 1) or so_alias_sq
    bm = 128
    bc = int(plan["attn.tile_qkv"][1])
    bd = int(plan["attn.head_dim"])
    kv_stages = int(plan.get("tcgen05.kv_stages", 2))
    tmem_cols = int(plan.get("tcgen05.tmem_cols", 512 if (q_stage == 2 or bd >= 256) else 256))
    smem_cap = int(plan.get("smem_capacity", 232448))

    q_bytes = bm * bd * 2
    kv_bytes = bc * bd * 2
    so_bytes = 0 if so_alias_sq else ((bm * 64 * 2 * so_stages) if use_tma_o else 0)
    corr_bytes = (2 * bm * 4) if use_corr_wg else 0
    fixed_smem = q_stage * q_bytes + so_bytes + corr_bytes + (2048 if use_corr_wg else 4096)
    if (
        so_alias_sq
        and kv_stages >= 3
        and (fixed_smem + 2 * kv_stages * kv_bytes > smem_cap)
        and (fixed_smem + (2 * kv_stages - 1) * kv_bytes <= smem_cap)
    ):
        k_stages = kv_stages
        v_stages = kv_stages - 1
    else:
        k_stages = kv_stages
        v_stages = kv_stages
    smem_bytes = fixed_smem + (k_stages + v_stages) * kv_bytes

    if q_stage == 1:
        roles = (
            Tcgen05Role("softmax", warps=4, regs=0, cta_scope="all", kind="epilogue", warp_offset=0),
            Tcgen05Role("mma", warps=1, regs=0, cta_scope="leader", kind="mma", warp_offset=4),
            Tcgen05Role("tma", warps=1, regs=0, cta_scope="leader", kind="load", warp_offset=5),
        )
        packer = TmemPacker(limit=512)
        packer.alloc("tS", cols=bc, dtype="f32", layout="acc", stages=1, alias_group="sp0")
        packer.alias("tP", "tS", cols=bc // 2, dtype="bf16", layout="operand_a", col_offset=bc // 2, stages=1, alias_group="sp0")
        packer.alloc("tO", cols=bd, dtype="f32", layout="acc", stages=1, align=128)
        tmem_res = packer.build()
        channels = (
            Tcgen05Channel("q", "tma_to_mma", "tma", ("mma",), 1, "cta", q_bytes, 1, resource="sQ"),
            Tcgen05Channel("k", "tma_to_mma", "tma", ("mma",), kv_stages, "cta", kv_bytes, 1, resource="sK"),
            Tcgen05Channel("v", "tma_to_mma", "tma", ("mma",), kv_stages, "cta", kv_bytes, 1, resource="sV"),
            Tcgen05Channel("s", "mma_to_threads", "mma", ("softmax",), 1, "cta", 0, 1, resource="tS"),
            Tcgen05Channel("p", "threads_to_mma", "softmax", ("mma",), 1, "cta", 0, 1, resource="tP"),
            Tcgen05Channel("o", "mma_to_threads", "mma", ("softmax",), 1, "cta", 0, 1, resource="tO"),
        )
        named_bars = (NamedBarrierSpec(2, 192, "TMEM allocation retrieve"),)
        pro_sync = (SchedStep("named_barrier", "init"),)
        tail_sync = (SchedStep("named_barrier", "exit"),)

        tma_sched = RoleSchedule(
            role="tma",
            prologue=pro_sync,
            per_tile=(
                SchedStep("acquire", "q"),
                SchedStep("issue_tma", "q", bytes=q_bytes, operand="q"),
                SchedStep("commit", "q"),
            ),
            per_k=(
                SchedStep("acquire", "k"),
                SchedStep("issue_tma", "k", bytes=kv_bytes, operand="k"),
                SchedStep("commit", "k"),
                SchedStep("acquire", "v"),
                SchedStep("issue_tma", "v", bytes=kv_bytes, operand="v"),
                SchedStep("commit", "v"),
            ),
            per_tile_epilogue=(),
            tail=(
                SchedStep("tail_drain", "q"),
                SchedStep("tail_drain", "k"),
                SchedStep("tail_drain", "v"),
            ) + tail_sync,
        )
        mma_sched = RoleSchedule(
            role="mma",
            prologue=pro_sync + (SchedStep("tmem_alloc", "tS"),),
            per_tile=(SchedStep("wait", "q"),),
            per_k=(
                SchedStep("wait", "k"),
                SchedStep("acquire", "s"),
                SchedStep("issue_mma", sources=("q", "k"), dest="s"),
                SchedStep("commit", "s"),
                SchedStep("release", "k"),
                SchedStep("wait", "v"),
                SchedStep("wait", "p"),
                SchedStep("acquire", "o"),
                SchedStep("issue_mma", sources=("p", "v"), dest="o"),
                SchedStep("commit", "o"),
                SchedStep("release", "p"),
                SchedStep("release", "v"),
            ),
            per_tile_epilogue=(SchedStep("release", "q"),),
            tail=(
                SchedStep("tail_drain", "s"),
                SchedStep("tail_drain", "o"),
            ) + tail_sync + (SchedStep("tmem_dealloc", "tS"),),
        )
        s_reps = bc // 32
        o_reps = bd // 32
        o_chunks = (bd // 64) if bd > 128 else 1
        softmax_sched = RoleSchedule(
            role="softmax",
            prologue=pro_sync,
            per_tile=(),
            per_k=(
                SchedStep("wait", "s"),
                SchedStep("tmem_load", "s", multiplicity=s_reps),
                SchedStep("wait_tmem_ld", "s"),
                SchedStep("release", "s"),
                SchedStep("acquire", "p"),
                SchedStep("tmem_store", "p", multiplicity=s_reps),
                SchedStep("wait_tmem_st", "p"),
                SchedStep("commit", "p"),
                SchedStep("wait", "o"),
                SchedStep("tmem_load", "o", multiplicity=2 * o_reps),
                SchedStep("wait_tmem_ld", "o", multiplicity=2 * o_chunks),
                SchedStep("tmem_store", "o", multiplicity=o_reps),
                SchedStep("wait_tmem_st", "o", multiplicity=o_chunks),
                SchedStep("release", "o"),
            ),
            per_tile_epilogue=(),
            tail=(SchedStep("tail_drain", "p"),) + tail_sync,
        )
        return Tcgen05Spec(
            name=prog.name,
            roles=roles,
            tmem_residents=tmem_res,
            channels=channels,
            named_barriers=named_bars,
            schedules=(softmax_sched, mma_sched, tma_sched),
            operand_provenance=(("q", "static"), ("k", "static"), ("v", "static")),
            smem_bytes=smem_bytes,
            smem_cap=smem_cap,
            tmem_cols=tmem_cols,
            target=plan["target"],
            cta_group=1,
            cluster_shape=(1, 1, 1),
            use_clc=False,
            use_pdl=False,
            allocator_role="mma",
            meta=(("attn", True), ("q_stage", 1), ("bc", bc), ("bd", bd), ("kv_stages", kv_stages)),
        )

    # ----: 512-thread 4-warpgroup Correction WG (192/192/72/56 = 65,536 == CTAPOOL(512))
    if use_corr_wg:
        if attn_opt == "v2":
            if rescale_pipe == "prefetch":
                if bc < 128:
                    regs_sm, regs_corr, regs_other = (176, 104, 56)
                elif bd >= 128:
                    if o_interior_skip:
                        regs_sm, regs_corr, regs_other = (184, 104, 40)
                    elif unified_softmax:
                        regs_sm, regs_corr, regs_other = (176, 104, 56)
                    else:
                        regs_sm, regs_corr, regs_other = (184, 96, 48)
                else:
                    regs_sm, regs_corr, regs_other = (184, 88, 56)
            elif rescale_pipe == "x64":
                regs_sm, regs_corr, regs_other = (184, 104, 40) if bc >= 128 else (168, 128, 48)
            else:
                regs_sm, regs_corr, regs_other = (184, 88, 56)
        else:
            regs_sm, regs_corr, regs_other = (192, 72, 56)
        roles_list_c: list[Tcgen05Role] = [
            Tcgen05Role("softmax0", warps=4, regs=regs_sm, cta_scope="all", kind="epilogue", warp_offset=0),
            Tcgen05Role("softmax1", warps=4, regs=regs_sm, cta_scope="all", kind="epilogue", warp_offset=4),
            Tcgen05Role("correction", warps=4, regs=regs_corr, cta_scope="all", kind="epilogue", warp_offset=8),
            Tcgen05Role("mma", warps=1, regs=regs_other, cta_scope="leader", kind="mma", warp_offset=12),
            Tcgen05Role("tma", warps=1, regs=regs_other, cta_scope="leader", kind="load", warp_offset=13),
        ]
        if use_clc:
            roles_list_c.append(Tcgen05Role("scheduler", warps=1, regs=regs_other, cta_scope="leader", kind="scheduler", warp_offset=14))
        roles_c = tuple(roles_list_c)

        tmem_res_c = (
            TmemResident("tS0", col_start=0, cols=bc, dtype="f32", layout="acc", stages=1, alias_group="sp0"),
            TmemResident("tP0", col_start=bc // 2, cols=bc // 2, dtype="bf16", layout="operand_a", stages=1, alias_group="sp0"),
            TmemResident("tS1", col_start=128, cols=bc, dtype="f32", layout="acc", stages=1, alias_group="sp1"),
            TmemResident("tP1", col_start=128 + bc // 2, cols=bc // 2, dtype="bf16", layout="operand_a", stages=1, alias_group="sp1"),
            TmemResident("tO0", col_start=256, cols=bd, dtype="f32", layout="acc", stages=1),
            TmemResident("tO1", col_start=384, cols=bd, dtype="f32", layout="acc", stages=1),
        )
        q_kind = "threads_to_mma" if pack_gqa else "tma_to_mma"
        q0_prod = "softmax0" if pack_gqa else "tma"
        q1_prod = "softmax1" if pack_gqa else "tma"
        chans_c: list[Tcgen05Channel] = [
            Tcgen05Channel("q0", q_kind, q0_prod, ("mma",), 1, "cta", 0 if pack_gqa else q_bytes, 1, resource="sQ0"),
            Tcgen05Channel("q1", q_kind, q1_prod, ("mma",), 1, "cta", 0 if pack_gqa else q_bytes, 1, resource="sQ1"),
            Tcgen05Channel("k", "tma_to_mma", "tma", ("mma",), k_stages, "cta", kv_bytes, 1, resource="sK"),
            Tcgen05Channel("v", "tma_to_mma", "tma", ("mma",), v_stages, "cta", kv_bytes, 1, resource="sV"),
            Tcgen05Channel("s0", "mma_to_threads", "mma", ("softmax0",), 1, "cta", 0, 1, resource="tS0"),
            Tcgen05Channel("p0", "threads_to_mma", "softmax0", ("mma",), 1, "cta", 0, 1, resource="tP0"),
            Tcgen05Channel("o0", "mma_to_threads", "mma", ("correction",), 1, "cta", 0, 1, resource="" if o_interior_skip else "tO0"),
            Tcgen05Channel("corr0", "threads_to_threads", "softmax0", ("correction",), 1, "cta", 0, 1, resource="sCorr0"),
            Tcgen05Channel("s1", "mma_to_threads", "mma", ("softmax1",), 1, "cta", 0, 1, resource="tS1"),
            Tcgen05Channel("p1", "threads_to_mma", "softmax1", ("mma",), 1, "cta", 0, 1, resource="tP1"),
            Tcgen05Channel("o1", "mma_to_threads", "mma", ("correction",), 1, "cta", 0, 1, resource="" if o_interior_skip else "tO1"),
            Tcgen05Channel("corr1", "threads_to_threads", "softmax1", ("correction",), 1, "cta", 0, 1, resource="sCorr1"),
        ]
        if o_interior_skip:
            chans_c.append(Tcgen05Channel("o0_res", "threads_to_threads", "correction", ("mma",), 1, "cta", 0, 1, resource="tO0"))
            chans_c.append(Tcgen05Channel("o1_res", "threads_to_threads", "correction", ("mma",), 1, "cta", 0, 1, resource="tO1"))
        if so_alias_sq:
            chans_c.append(Tcgen05Channel("so_free", "mma_to_threads", "mma", ("correction",), 1, "cta", 0, 1, resource="sO"))
            chans_c.append(Tcgen05Channel("so_done", "threads_to_threads", "correction", ("tma",), 1, "cta", 0, 1, resource="sQ0_reclaim"))
        if use_clc:
            clc_consumers_c = ("softmax0", "softmax1", "correction", "mma", "tma")
            chans_c.append(Tcgen05Channel("clc", "clc_fetch", "scheduler", clc_consumers_c, stages=clc_stages, scope="cta", tx_bytes_per_cta=16, cta_group=1, resource="clc_resp"))

        named_bars_c = (
            NamedBarrierSpec(2, sum(r.threads for r in roles_c), "TMEM allocation retrieve"),
            NamedBarrierSpec(3, 128, "Correction WG sO TMA store sync"),
        )
        pro_sync = (SchedStep("named_barrier", "init"),)
        tail_sync = (SchedStep("named_barrier", "exit"),)
        clc_wait = (SchedStep("wait", "clc"), SchedStep("clc_wait_decode", "clc"), SchedStep("release", "clc")) if use_clc else ()

        tma_tile_c = clc_wait + (() if pack_gqa else (
            SchedStep("acquire", "q0"), SchedStep("issue_tma", "q0", bytes=q_bytes, operand="q0"), SchedStep("commit", "q0"),
            SchedStep("acquire", "q1"), SchedStep("issue_tma", "q1", bytes=q_bytes, operand="q1"), SchedStep("commit", "q1"),
        ))
        tma_epi_c = (SchedStep("wait", "so_done"), SchedStep("release", "so_done")) if so_alias_sq else ()
        tma_tail_c = (() if pack_gqa else (SchedStep("tail_drain", "q0"), SchedStep("tail_drain", "q1"))) + (
            SchedStep("tail_drain", "k"), SchedStep("tail_drain", "v"),
        ) + tail_sync
        tma_sched_c = RoleSchedule(
            role="tma", prologue=pro_sync, per_tile=tma_tile_c,
            per_k=(
                SchedStep("acquire", "k"), SchedStep("issue_tma", "k", bytes=kv_bytes, operand="k"), SchedStep("commit", "k"),
                SchedStep("acquire", "v"), SchedStep("issue_tma", "v", bytes=kv_bytes, operand="v"), SchedStep("commit", "v"),
            ),
            per_tile_epilogue=tma_epi_c, tail=tma_tail_c,
        )
        q_rel_mult = 2 if early_q_rel else 1
        mma_per_tile_c = clc_wait + (SchedStep("wait", "q0"), SchedStep("wait", "q1")) + (
            (SchedStep("acquire", "o0"), SchedStep("acquire", "o1")) if o_interior_skip else ()
        )
        if o_interior_skip:
            mma_per_k_c = (
                SchedStep("wait", "k"),
                SchedStep("acquire", "s0"), SchedStep("issue_mma", sources=("q0", "k"), dest="s0"), SchedStep("commit", "s0", multiplicity=2),
                SchedStep("acquire", "s1"), SchedStep("issue_mma", sources=("q1", "k"), dest="s1"), SchedStep("commit", "s1", multiplicity=2),
                SchedStep("release", "k", multiplicity=2),
                SchedStep("wait", "v"),
                SchedStep("wait", "p0"), SchedStep("wait", "o0_res"),
                SchedStep("issue_mma", sources=("p0", "v"), dest="tO0"),
                SchedStep("release", "o0_res"), SchedStep("release", "p0"),
                SchedStep("wait", "p1"), SchedStep("wait", "o1_res"),
                SchedStep("issue_mma", sources=("p1", "v"), dest="tO1"),
                SchedStep("release", "o1_res"), SchedStep("release", "p1"),
                SchedStep("release", "v"),
            )
        else:
            mma_per_k_c = (
                SchedStep("wait", "k"),
                SchedStep("acquire", "s0"), SchedStep("issue_mma", sources=("q0", "k"), dest="s0"), SchedStep("commit", "s0", multiplicity=2),
                SchedStep("acquire", "s1"), SchedStep("issue_mma", sources=("q1", "k"), dest="s1"), SchedStep("commit", "s1", multiplicity=2),
                SchedStep("release", "k", multiplicity=2),
                SchedStep("wait", "v"),
                SchedStep("wait", "p0"), SchedStep("acquire", "o0"),
                SchedStep("issue_mma", sources=("p0", "v"), dest="o0"),
                SchedStep("commit", "o0"), SchedStep("release", "p0"),
                SchedStep("wait", "p1"), SchedStep("acquire", "o1"),
                SchedStep("issue_mma", sources=("p1", "v"), dest="o1"),
                SchedStep("commit", "o1"), SchedStep("release", "p1"),
                SchedStep("release", "v"),
            )
        mma_epi_c = (
            ((SchedStep("commit", "o0"), SchedStep("commit", "o1")) if o_interior_skip else ())
            + ((SchedStep("acquire", "so_free"), SchedStep("commit", "so_free", multiplicity=2)) if so_alias_sq else ())
            + (SchedStep("release", "q0", multiplicity=q_rel_mult), SchedStep("release", "q1", multiplicity=q_rel_mult))
        )
        mma_sched_c = RoleSchedule(
            role="mma", prologue=pro_sync + (SchedStep("tmem_alloc", "tS0"),),
            per_tile=mma_per_tile_c,
            per_k=mma_per_k_c,
            per_tile_epilogue=mma_epi_c,
            tail=(
                SchedStep("tail_drain", "s0"), SchedStep("tail_drain", "s1"),
                SchedStep("tail_drain", "o0"), SchedStep("tail_drain", "o1"),
            ) + ((SchedStep("tail_drain", "so_free"),) if so_alias_sq else ()) + tail_sync + (SchedStep("tmem_dealloc", "tS0"),),
        )
        s_reps = bc // 32
        o_reps = bd // 32
        compact_b128 = bool(plan.get("tcgen05.attn_lpt", False)) and attn_opt == "v2" and bc >= 128
        p_st_reps = 1 if compact_b128 else s_reps
        def _mk_sm_c(qi: int) -> RoleSchedule:
            q_tile = (SchedStep("acquire", f"q{qi}"), SchedStep("commit", f"q{qi}")) if pack_gqa else ()
            q_tail = (SchedStep("tail_drain", f"q{qi}"),) if pack_gqa else ()
            m_ld = (s_reps if qi == 0 else 0) if unified_softmax else s_reps
            m_wld = (1 if qi == 0 else 0) if unified_softmax else 1
            m_st = (p_st_reps if qi == 0 else 0) if unified_softmax else p_st_reps
            m_wst = (1 if qi == 0 else 0) if unified_softmax else 1
            return RoleSchedule(
                role=f"softmax{qi}", prologue=pro_sync, per_tile=clc_wait + q_tile,
                per_k=(
                    SchedStep("wait", f"s{qi}"),
                    SchedStep("tmem_load", f"s{qi}", multiplicity=m_ld),
                    SchedStep("wait_tmem_ld", f"s{qi}", multiplicity=m_wld),
                    SchedStep("release", f"s{qi}"),
                    SchedStep("acquire", f"corr{qi}"),
                    SchedStep("commit", f"corr{qi}"),
                    SchedStep("acquire", f"p{qi}"),
                    SchedStep("tmem_store", f"p{qi}", multiplicity=m_st),
                    SchedStep("wait_tmem_st", f"p{qi}", multiplicity=m_wst),
                    SchedStep("commit", f"p{qi}"),
                ),
                per_tile_epilogue=(),
                tail=(SchedStep("tail_drain", f"p{qi}"), SchedStep("tail_drain", f"corr{qi}")) + q_tail + tail_sync,
            )
        epi_chunks = bd // 64
        tma_o_steps = (
            SchedStep("fence_proxy", "sO", multiplicity=2 * epi_chunks),
            SchedStep("tma_store_commit", "sO", multiplicity=2 * epi_chunks),
            SchedStep("tma_store_wait", "sO", multiplicity=2 * epi_chunks, wait_group=(1 if so_stages == 2 else 0)),
        ) if use_tma_o else ()
        corr_o_mult = 1 if attn_opt == "v2" else 2
        if attn_opt == "v2" and rescale_pipe == "x64":
            res_ld_mult = epi_chunks
            res_wld_mult = epi_chunks
            res_st_mult = epi_chunks
            res_wst_mult = 1
            corr_ld_mult = epi_chunks + o_reps
            corr_wld_mult = epi_chunks + o_reps
            corr_st_mult = epi_chunks
            corr_wst_mult = 1
        elif attn_opt == "v2" and rescale_pipe == "prefetch":
            o16_reps = bd // 16
            res_ld_mult = o16_reps
            res_wld_mult = o16_reps
            res_st_mult = o16_reps
            res_wst_mult = 1
            corr_ld_mult = o16_reps + o_reps
            corr_wld_mult = o16_reps + o_reps
            corr_st_mult = o16_reps
            corr_wst_mult = 1
        else:
            res_ld_mult = corr_o_mult * o_reps
            res_wld_mult = corr_o_mult * o_reps
            res_st_mult = corr_o_mult * o_reps
            res_wst_mult = corr_o_mult * o_reps
            corr_ld_mult = 2 * corr_o_mult * o_reps
            corr_wld_mult = 2 * corr_o_mult * o_reps
            corr_st_mult = corr_o_mult * o_reps
            corr_wst_mult = corr_o_mult * o_reps
        if o_interior_skip:
            corr_per_k_c = (
                SchedStep("wait", "corr0"), SchedStep("release", "corr0"),
                SchedStep("acquire", "o0_res"),
                SchedStep("tmem_load", "o0_res", multiplicity=res_ld_mult),
                SchedStep("wait_tmem_ld", "o0_res", multiplicity=res_wld_mult),
                SchedStep("tmem_store", "o0_res", multiplicity=res_st_mult),
                SchedStep("wait_tmem_st", "o0_res", multiplicity=res_wst_mult),
                SchedStep("commit", "o0_res"),
                SchedStep("wait", "corr1"), SchedStep("release", "corr1"),
                SchedStep("acquire", "o1_res"),
                SchedStep("tmem_load", "o1_res", multiplicity=res_ld_mult),
                SchedStep("wait_tmem_ld", "o1_res", multiplicity=res_wld_mult),
                SchedStep("tmem_store", "o1_res", multiplicity=res_st_mult),
                SchedStep("wait_tmem_st", "o1_res", multiplicity=res_wst_mult),
                SchedStep("commit", "o1_res"),
            )
            corr_epi_c = (
                ((SchedStep("wait", "so_free"),) if so_alias_sq else ())
                + (
                    SchedStep("wait", "o0"),
                    SchedStep("tmem_load", "o0", col_start=256, cols=bd, multiplicity=o_reps),
                    SchedStep("wait_tmem_ld", "o0", multiplicity=o_reps),
                    SchedStep("release", "o0"),
                    SchedStep("wait", "o1"),
                    SchedStep("tmem_load", "o1", col_start=384, cols=bd, multiplicity=o_reps),
                    SchedStep("wait_tmem_ld", "o1", multiplicity=o_reps),
                    SchedStep("release", "o1"),
                )
                + tma_o_steps
                + ((SchedStep("release", "so_free"), SchedStep("acquire", "so_done"), SchedStep("commit", "so_done")) if so_alias_sq else ())
            )
            corr_tail_c = (
                (SchedStep("tail_drain", "o0_res"), SchedStep("tail_drain", "o1_res"))
                + ((SchedStep("tail_drain", "so_done"),) if so_alias_sq else ())
                + ((SchedStep("tma_store_wait", "sO", wait_group=0),) if use_tma_o else ())
                + tail_sync
            )
        else:
            corr_per_k_c = (
                SchedStep("wait", "o0"), SchedStep("wait", "corr0"), SchedStep("release", "corr0"),
                SchedStep("tmem_load", "o0", multiplicity=corr_ld_mult),
                SchedStep("wait_tmem_ld", "o0", multiplicity=corr_wld_mult),
                SchedStep("tmem_store", "o0", multiplicity=corr_st_mult),
                SchedStep("wait_tmem_st", "o0", multiplicity=corr_wst_mult),
                SchedStep("release", "o0"),
                SchedStep("wait", "o1"), SchedStep("wait", "corr1"), SchedStep("release", "corr1"),
                SchedStep("tmem_load", "o1", multiplicity=corr_ld_mult),
                SchedStep("wait_tmem_ld", "o1", multiplicity=corr_wld_mult),
                SchedStep("tmem_store", "o1", multiplicity=corr_st_mult),
                SchedStep("wait_tmem_st", "o1", multiplicity=corr_wst_mult),
                SchedStep("release", "o1"),
            )
            corr_epi_c = (
                ((SchedStep("wait", "so_free"),) if so_alias_sq else ())
                + tma_o_steps
                + ((SchedStep("release", "so_free"), SchedStep("acquire", "so_done"), SchedStep("commit", "so_done")) if so_alias_sq else ())
            )
            corr_tail_c = (
                ((SchedStep("tail_drain", "so_done"),) if so_alias_sq else ())
                + ((SchedStep("tma_store_wait", "sO", wait_group=0),) if use_tma_o else ())
                + tail_sync
            )
        corr_sched_c = RoleSchedule(
            role="correction", prologue=pro_sync, per_tile=clc_wait,
            per_k=corr_per_k_c,
            per_tile_epilogue=corr_epi_c,
            tail=corr_tail_c,
        )
        scheds_c: list[RoleSchedule] = [_mk_sm_c(0), _mk_sm_c(1), corr_sched_c, mma_sched_c, tma_sched_c]
        if use_clc:
            clc_fence_mult = 5 if unified_softmax else 6
            scheds_c.append(RoleSchedule(
                role="scheduler", prologue=pro_sync,
                per_tile=(
                    SchedStep("acquire", "clc"), SchedStep("clc_try_cancel", "clc"),
                    SchedStep("fence_proxy", "clc", multiplicity=clc_fence_mult), SchedStep("commit", "clc"),
                ),
                per_k=(), per_tile_epilogue=(),
                tail=(SchedStep("tail_drain", "clc"),) + tail_sync,
            ))
        return Tcgen05Spec(
            name=prog.name, roles=roles_c, tmem_residents=tmem_res_c, channels=tuple(chans_c),
            named_barriers=named_bars_c, schedules=tuple(scheds_c),
            operand_provenance=(("q0", "static"), ("q1", "static"), ("k", "static"), ("v", "static")),
            smem_bytes=smem_bytes, smem_cap=smem_cap, tmem_cols=tmem_cols,
            target=plan["target"], cta_group=1, cluster_shape=(1, 1, 1),
            use_clc=use_clc, use_pdl=False, allocator_role="mma",
            meta=(("attn", True), ("q_stage", 2), ("correction_wg", True), ("use_tma_o", use_tma_o),
                  ("pack_gqa", pack_gqa), ("use_clc", use_clc), ("clc_stages", clc_stages),
                  ("unified_softmax", unified_softmax), ("so_alias_sq", so_alias_sq),
                  ("o_interior_skip", o_interior_skip), ("bc", bc), ("bd", bd),
                  ("kv_stages", kv_stages), ("k_stages", k_stages), ("v_stages", v_stages)),
        )

    raise EmitError(
        "E-WS",
        "tcgen05.q_stage=2 requires tcgen05.correction_wg=True (384-thread q2 path retired)",
        None,
        "pin tcgen05.correction_wg=True (512-thread) or tcgen05.q_stage=1 (192-thread)",
    )


def build_tcgen05_attn_ring_spec(prog, plan) -> Tcgen05Spec:
    """Declarative ``Tcgen05Spec`` for FA4-inspired SM100/SM103 ``v5`` forward attention.

    Technique credit: FA4 SM100 forward warp/register split (192/192/72/56 = 65,536 regs exact),
    unified sKV[3] ring + full-width sO[2] + dedicated w13 epilogue warp, fused s_p_o (256-thr
    consumer arrival) + p_lastsplit (4-warp cols 96..127) + tile-end o_acc_done + per-warp
    64-thread NamedBarriers for sRho transfer. s0_s1_barrier=False.
    """
    use_clc = (str(plan.get("tcgen05.attn_sched", "static")) == "clc")
    cta_group = int(plan.get("tcgen05.attn_cta_group", 1))
    is_2cta = (cta_group == 2)
    ch_scope = "cluster" if is_2cta else "cta"
    clc_stages = int(plan.get("tcgen05.attn_clc_stages", 2)) if use_clc else 1
    clc_late_claim = bool(plan.get("tcgen05.attn_clc_late_claim", False)) and use_clc
    pack_gqa_4d = bool(plan.get("tcgen05.attn_pack_gqa_4d", False))
    pack_gqa_group = int(plan.get("tcgen05.attn_pack_gqa_group", 4)) if pack_gqa_4d else 1
    fast_softmax = bool(plan.get("attn.fast_softmax", False))
    fixed_shift = bool(plan.get("attn.fixed_shift", False))
    bm = 128
    bc = int(plan["attn.tile_qkv"][1])
    p_rel_cols = int(plan.get("tcgen05.attn_p_release_cols", 96 if bc >= 128 else 32))
    if p_rel_cols >= bc:
        p_rel_cols = bc - 32
    bd = int(plan["attn.head_dim"])
    kv_stages = int(plan.get("tcgen05.kv_stages", 3))
    tmem_cols = int(plan.get("tcgen05.tmem_cols", 512))
    smem_cap = int(plan.get("smem_capacity", 232448))

    q_bytes = bm * bd * 2
    kv_bytes = (bc // cta_group) * bd * 2
    so_bytes = 2 * bm * bd * 2  # full-width sO[2] (64 KiB for D=128)
    smem_bytes = 2 * q_bytes + kv_stages * kv_bytes + so_bytes + 3072

    # Exact 65,536-reg CTAPOOL across 4 warpgroups: 128 * (192 + 192 + 72 + 56) = 65,536
    # WG3: w12 MMA, w13 dedicated Epilogue TMA S2G, w14 TMA Load + CLC, w15 pad
    roles = (
        Tcgen05Role("softmax0", warps=4, regs=192, cta_scope="all", kind="epilogue", warp_offset=0),
        Tcgen05Role("softmax1", warps=4, regs=192, cta_scope="all", kind="epilogue", warp_offset=4),
        Tcgen05Role("correction", warps=4, regs=72, cta_scope="all", kind="epilogue", warp_offset=8),
        Tcgen05Role("mma", warps=1, regs=56, cta_scope="leader", kind="mma", warp_offset=12),
        Tcgen05Role("epilogue", warps=1, regs=56, cta_scope="all" if is_2cta else "leader", kind="epilogue", warp_offset=13),
        Tcgen05Role("tma", warps=1, regs=56, cta_scope="all" if is_2cta else "leader", kind="load", warp_offset=14),
    )

    p_half = bc // 2
    p_lo_cols = p_rel_cols // 2
    p_hi_cols = p_half - p_lo_cols
    tmem_res = (
        TmemResident("tS0", col_start=0, cols=bc, dtype="f32", layout="acc", stages=1, alias_group="sp0"),
        TmemResident("tP0_lo", col_start=p_half, cols=p_lo_cols, dtype="bf16", layout="operand_a", stages=1, alias_group="sp0"),
        TmemResident("tP0_hi", col_start=p_half + p_lo_cols, cols=p_hi_cols, dtype="bf16", layout="operand_a", stages=1, alias_group="sp0"),
        TmemResident("tS1", col_start=128, cols=bc, dtype="f32", layout="acc", stages=1, alias_group="sp1"),
        TmemResident("tP1_lo", col_start=128 + p_half, cols=p_lo_cols, dtype="bf16", layout="operand_a", stages=1, alias_group="sp1"),
        TmemResident("tP1_hi", col_start=128 + p_half + p_lo_cols, cols=p_hi_cols, dtype="bf16", layout="operand_a", stages=1, alias_group="sp1"),
        TmemResident("tO0", col_start=256, cols=bd, dtype="f32", layout="acc", stages=1),
        TmemResident("tO1", col_start=384, cols=bd, dtype="f32", layout="acc", stages=1),
    )

    chans: list[Tcgen05Channel] = [
        Tcgen05Channel("q0", "tma_to_mma", "tma", ("mma",), 1, ch_scope, q_bytes, cta_group, resource="sQ0"),
        Tcgen05Channel("q1", "tma_to_mma", "tma", ("mma",), 1, ch_scope, q_bytes, cta_group, resource="sQ1"),
        Tcgen05Channel("kv", "tma_to_mma", "tma", ("mma",), kv_stages, ch_scope, kv_bytes, cta_group, resource="sKV"),
        # Fused s_p_o[2]: warp-leader consumer arrivals (4 Softmax + 4 Correction, or 4 Softmax-only in fixed_shift)
        Tcgen05Channel("s_p_o0", "mma_to_threads", "mma", ("softmax0",) if fixed_shift else ("softmax0", "correction"), 1, ch_scope, 0, cta_group, resource=""),
        Tcgen05Channel("s_p_o1", "mma_to_threads", "mma", ("softmax1",) if fixed_shift else ("softmax1", "correction"), 1, ch_scope, 0, cta_group, resource=""),
        # Split P[0..p_rel_cols) + O-rescale logical halves of s_p_o.empty (modeled in POR for exact TMEM interval checking)
        Tcgen05Channel("p_lo0", "threads_to_mma", "softmax0", ("mma",), 1, ch_scope, 0, cta_group, resource="tP0_lo"),
        Tcgen05Channel("p_lo1", "threads_to_mma", "softmax1", ("mma",), 1, ch_scope, 0, cta_group, resource="tP1_lo"),
        *((
            Tcgen05Channel("o_free0", "threads_to_threads", "correction", ("mma",), 1, ch_scope, 0, cta_group, resource="tO0", one_way=True),
            Tcgen05Channel("o_free1", "threads_to_threads", "correction", ("mma",), 1, ch_scope, 0, cta_group, resource="tO1", one_way=True),
        ) if fixed_shift else (
            Tcgen05Channel("o_res0", "threads_to_threads", "correction", ("mma",), 1, ch_scope, 0, cta_group, resource="tO0"),
            Tcgen05Channel("o_res1", "threads_to_threads", "correction", ("mma",), 1, ch_scope, 0, cta_group, resource="tO1"),
        )),
        # Final 32 cols 96..127 (strictly ONE-WAY 4-warp mbarrier; reuse gated by enclosing s_p_o pipe)
        Tcgen05Channel("p_lastsplit0", "threads_to_mma", "softmax0", ("mma",), 1, ch_scope, 0, cta_group, resource="tP0_hi", producer_granularity="warp", one_way=True),
        Tcgen05Channel("p_lastsplit1", "threads_to_mma", "softmax1", ("mma",), 1, ch_scope, 0, cta_group, resource="tP1_hi", producer_granularity="warp", one_way=True),
        # Committed once per tile after final PV (strictly ONE-WAY; tO0/tO1 reuse ownership folded into s_p_o)
        Tcgen05Channel("o_acc_done0", "mma_to_threads", "mma", ("correction",), 1, ch_scope, 0, cta_group, resource="", one_way=True),
        Tcgen05Channel("o_acc_done1", "mma_to_threads", "mma", ("correction",), 1, ch_scope, 0, cta_group, resource="", one_way=True),
        # Full-width sO[2] transfer: Correction -> dedicated w13 Epilogue TMA S2G warp
        Tcgen05Channel("o_epi", "threads_to_threads", "correction", ("epilogue",), 2, "cta", 0, 1, resource="sO"),
        # Per-tile final denom transfer: Softmax -> Correction
        Tcgen05Channel("sm_stats_empty0", "threads_to_threads", "softmax0", ("correction",), 1, "cta", 0, 1, resource="sDfin0"),
        Tcgen05Channel("sm_stats_empty1", "threads_to_threads", "softmax1", ("correction",), 1, "cta", 0, 1, resource="sDfin1"),
    ]
    if use_clc:
        clc_consumers = ("softmax0", "softmax1", "correction", "mma", "epilogue")
        chans.append(Tcgen05Channel(
            "clc", "clc_fetch", "tma", clc_consumers,
            stages=clc_stages, scope=ch_scope, tx_bytes_per_cta=16, cta_group=cta_group, resource="clc_resp",
        ))

    # 8 per-warp 64-thread NamedBarriers (IDs 1 + stage*4 + warp_idx -> 1..8, leaving ID 0 exclusively for CTA bar.sync 0)
    # plus ID 9 for TMEM allocation retrieve (480 active threads = warps 0..14).
    named_bars = (
        () if fixed_shift else tuple(
            NamedBarrierSpec(1 + st * 4 + w_i, 64, f"v5 sRho stage{st} warp{w_i} transfer")
            for st in (0, 1)
            for w_i in range(4)
        )
    ) + (
        NamedBarrierSpec(9, sum(r.threads for r in roles), "TMEM allocation retrieve"),
        NamedBarrierSpec(10, sum(r.threads for r in roles), "Active-warp exit & sync (w15 early exit)"),
    )

    pro_sync = (SchedStep("cluster_sync", "init"),) if is_2cta else (SchedStep("named_barrier", "init"),)
    tail_sync = (SchedStep("named_barrier", "exit"),)
    post_dealloc = (SchedStep("cluster_sync", "done"),) if is_2cta else ()
    clc_wait = (SchedStep("wait", "clc"), SchedStep("clc_wait_decode", "clc"), SchedStep("release", "clc")) if use_clc else ()

    # PTX instruction multiplicities matched verbatim to emit_ring_attn (v5.2):
    # - Unified Softmax WG (1 code body): 3 static step bodies (peeled step=0 + shared leading/trailing
    #   masked edge loop + hot branchless unmasked interior superblock), each doing 1 tmem_load(x32 * s_reps),
    #   1 wait_ld, 3 chunks tmem_store(x16) + 1 wait_st (cols 0..95) + 1 chunk tmem_store(x16) + 1 wait_st (cols 96..127).
    s_reps = bc // 32
    p_lo_chunks = p_rel_cols // 32
    p_hi_chunks = s_reps - p_lo_chunks
    o16_reps = bd // 16
    o32_reps = bd // 32
    sm_phases = 2 if fixed_shift else 3  # fixed_shift: 1 masked + 1 unmasked; online: step=0 + masked edge + unmasked interior
    tma_o_boxes = bd // 64  # full-width 128xBD sO emits BD//64 TMA box instructions per copy call

    # Fused w14 TMA Load + CLC warp
    clc_fence_mult = (7 if is_2cta else 5) if use_clc else 0  # 1-CTA: sm+corr+mma+epi+tma=5; 2-CTA: +w12(non-leader)+w15=7
    tma_clc_steps = (
        SchedStep("acquire", "clc"),
        SchedStep("clc_try_cancel", "clc", scope=("leader" if is_2cta else "")),
        SchedStep("fence_proxy", "clc", multiplicity=clc_fence_mult),
        SchedStep("commit", "clc"),
    ) if use_clc else ()
    tma_sched = RoleSchedule(
        role="tma",
        prologue=pro_sync,
        per_tile=tma_clc_steps + (
            SchedStep("acquire", "q0"), SchedStep("issue_tma", "q0", bytes=q_bytes, operand="q0"), SchedStep("commit", "q0"),
            SchedStep("acquire", "q1"), SchedStep("issue_tma", "q1", bytes=q_bytes, operand="q1"), SchedStep("commit", "q1"),
        ),
        per_k=(
            SchedStep("acquire", "kv"), SchedStep("issue_tma", "kv", bytes=kv_bytes, operand="k"), SchedStep("commit", "kv"),
            SchedStep("acquire", "kv"), SchedStep("issue_tma", "kv", bytes=kv_bytes, operand="v"), SchedStep("commit", "kv"),
        ),
        per_tile_epilogue=(),
        tail=(
            SchedStep("tail_drain", "q0"),
            SchedStep("tail_drain", "q1"),
            SchedStep("tail_drain", "kv"),
        ) + ((SchedStep("tail_drain", "clc"),) if use_clc else ()) + tail_sync + post_dealloc,
    )

    # w12 MMA warp (v5.1 peeled): Q released once after hot K-loop (1 site each), unified kv release
    # (4 sites: prologue K, loop V, loop K, epilogue V), fused s_p_o commit (2 sites each: prologue QK, loop QK),
    # one-way p_lastsplit (0 releases -> -2 UTCBAR/step!), tile-end one-way o_acc_done commit (1 site each).
    mma_sched = RoleSchedule(
        role="mma",
        prologue=pro_sync + (SchedStep("tmem_alloc", "tS0"),),
        per_tile=clc_wait + (
            SchedStep("wait", "q0"),
            SchedStep("wait", "q1"),
        ) + ((SchedStep("wait", "o_free0"), SchedStep("wait", "o_free1")) if fixed_shift else ()),
        per_k=(
            SchedStep("wait", "kv"),  # K
            SchedStep("acquire", "s_p_o0"),
            SchedStep("issue_mma", sources=("q0", "kv"), dest="s_p_o0", col_start=0, cols=bc),
            SchedStep("commit", "s_p_o0", multiplicity=2),
            SchedStep("acquire", "s_p_o1"),
            SchedStep("issue_mma", sources=("q1", "kv"), dest="s_p_o1", col_start=128, cols=bc),
            SchedStep("commit", "s_p_o1", multiplicity=2),
            SchedStep("release", "kv", multiplicity=2),  # prologue K + loop K
            SchedStep("wait", "kv"),  # V
            SchedStep("wait", "p_lo0"),
            *((() if fixed_shift else (SchedStep("wait", "o_res0"),))),
            SchedStep("issue_mma", sources=("p_lo0", "kv"), dest="tO0"),
            SchedStep("wait", "p_lastsplit0"),
            SchedStep("issue_mma", sources=("p_lastsplit0", "kv"), dest="tO0"),
            *((() if fixed_shift else (SchedStep("release", "o_res0", multiplicity=0),))),
            SchedStep("release", "p_lo0", multiplicity=0),
            SchedStep("wait", "p_lo1"),
            *((() if fixed_shift else (SchedStep("wait", "o_res1"),))),
            SchedStep("issue_mma", sources=("p_lo1", "kv"), dest="tO1"),
            SchedStep("wait", "p_lastsplit1"),
            SchedStep("issue_mma", sources=("p_lastsplit1", "kv"), dest="tO1"),
            *((() if fixed_shift else (SchedStep("release", "o_res1", multiplicity=0),))),
            SchedStep("release", "p_lo1", multiplicity=0),
            SchedStep("release", "kv", multiplicity=2),  # loop V + epilogue V
        ),
        per_tile_epilogue=(
            SchedStep("commit", "o_acc_done0", multiplicity=1),
            SchedStep("commit", "o_acc_done1", multiplicity=1),
            SchedStep("release", "q0", multiplicity=1),
            SchedStep("release", "q1", multiplicity=1),
        ),
        tail=(
            SchedStep("tail_drain", "s_p_o0"),
            SchedStep("tail_drain", "s_p_o1"),
        ) + tail_sync + (SchedStep("tmem_dealloc", "tS0"),) + post_dealloc,
    )

    # WG0 & WG1: Unified Softmax code body (multiplicity on qi==0 only; one-way p_lastsplit)
    def _mk_sm_v5(qi: int) -> RoleSchedule:
        m_ld = sm_phases * s_reps if qi == 0 else 0
        m_wld = sm_phases if qi == 0 else 0
        m_st_lo = sm_phases * p_lo_chunks if qi == 0 else 0
        m_wst_lo = sm_phases if qi == 0 else 0
        m_st_hi = sm_phases * p_hi_chunks if qi == 0 else 0
        m_wst_hi = sm_phases if qi == 0 else 0
        return RoleSchedule(
            role=f"softmax{qi}",
            prologue=pro_sync,
            per_tile=clc_wait,
            per_k=(
                SchedStep("wait", f"s_p_o{qi}"),
                SchedStep("tmem_load", f"s_p_o{qi}", col_start=qi * 128, cols=bc, multiplicity=m_ld),
                SchedStep("wait_tmem_ld", f"s_p_o{qi}", multiplicity=m_wld),
                *((() if fixed_shift else (SchedStep("named_barrier", f"srho{qi}"),))),
                SchedStep("acquire", f"p_lo{qi}"),
                SchedStep("tmem_store", f"p_lo{qi}", multiplicity=m_st_lo),
                SchedStep("wait_tmem_st", f"p_lo{qi}", multiplicity=m_wst_lo),
                SchedStep("release", f"s_p_o{qi}"),
                SchedStep("commit", f"p_lo{qi}"),
                SchedStep("tmem_store", f"p_lastsplit{qi}", multiplicity=m_st_hi),
                SchedStep("wait_tmem_st", f"p_lastsplit{qi}", multiplicity=m_wst_hi),
                SchedStep("commit", f"p_lastsplit{qi}"),
            ),
            per_tile_epilogue=(
                SchedStep("acquire", f"sm_stats_empty{qi}"),
                SchedStep("commit", f"sm_stats_empty{qi}"),
            ),
            tail=(
                SchedStep("tail_drain", f"p_lo{qi}"),
                SchedStep("tail_drain", f"sm_stats_empty{qi}"),
            ) + tail_sync + post_dealloc,
        )

    corr_sched = RoleSchedule(
        role="correction",
        prologue=pro_sync + ((SchedStep("commit", "o_free0"), SchedStep("commit", "o_free1")) if fixed_shift else ()),
        per_tile=clc_wait,
        per_k=() if fixed_shift else (
            SchedStep("wait", "s_p_o0"),
            SchedStep("named_barrier", "srho0"),
            SchedStep("acquire", "o_res0"),
            SchedStep("tmem_load", "o_res0", multiplicity=o16_reps),
            SchedStep("wait_tmem_ld", "o_res0", multiplicity=o16_reps),
            SchedStep("tmem_store", "o_res0", multiplicity=o16_reps),
            SchedStep("wait_tmem_st", "o_res0", multiplicity=1),
            SchedStep("release", "s_p_o0"),
            SchedStep("commit", "o_res0"),
            SchedStep("wait", "s_p_o1"),
            SchedStep("named_barrier", "srho1"),
            SchedStep("acquire", "o_res1"),
            SchedStep("tmem_load", "o_res1", multiplicity=o16_reps),
            SchedStep("wait_tmem_ld", "o_res1", multiplicity=o16_reps),
            SchedStep("tmem_store", "o_res1", multiplicity=o16_reps),
            SchedStep("wait_tmem_st", "o_res1", multiplicity=1),
            SchedStep("release", "s_p_o1"),
            SchedStep("commit", "o_res1"),
        ),
        per_tile_epilogue=(
            SchedStep("wait", "o_acc_done0"),
            SchedStep("wait", "sm_stats_empty0"),
            SchedStep("release", "sm_stats_empty0"),
            SchedStep("acquire", "o_epi"),
            SchedStep("tmem_load", "o_acc_done0", col_start=256, cols=bd, multiplicity=o16_reps),
            SchedStep("wait_tmem_ld", "o_acc_done0", multiplicity=o16_reps),
            *((SchedStep("commit", "o_free0"),) if fixed_shift else ()),
            SchedStep("fence_proxy", "sO", multiplicity=2),  # 1 normal qi=0 + 1 zero-fill loop
            SchedStep("commit", "o_epi"),
            SchedStep("wait", "o_acc_done1"),
            SchedStep("wait", "sm_stats_empty1"),
            SchedStep("release", "sm_stats_empty1"),
            SchedStep("acquire", "o_epi"),
            SchedStep("tmem_load", "o_acc_done1", col_start=384, cols=bd, multiplicity=o16_reps),
            SchedStep("wait_tmem_ld", "o_acc_done1", multiplicity=o16_reps),
            *((SchedStep("commit", "o_free1"),) if fixed_shift else ()),
            SchedStep("fence_proxy", "sO", multiplicity=1),  # 1 normal qi=1
            SchedStep("commit", "o_epi"),
        ),
        tail=(
            *(() if fixed_shift else (SchedStep("tail_drain", "o_res0"), SchedStep("tail_drain", "o_res1"))),
            SchedStep("tail_drain", "o_epi"),
        ) + tail_sync + post_dealloc,
    )

    # w13: Dedicated Epilogue TMA S2G warp (2 full-width sO stores/tile, unrolled 2-iter -> 2 * tma_o_boxes PTX stores)
    epi_sched = RoleSchedule(
        role="epilogue",
        prologue=pro_sync,
        per_tile=clc_wait,
        per_k=(),
        per_tile_epilogue=(
            SchedStep("wait", "o_epi"),
            SchedStep("fence_proxy", "sO", multiplicity=0),
            SchedStep("tma_store_commit", "sO", multiplicity=tma_o_boxes),
            SchedStep("tma_store_wait", "sO", multiplicity=1, wait_group=1),
            SchedStep("release", "o_epi"),
            SchedStep("wait", "o_epi"),
            SchedStep("fence_proxy", "sO", multiplicity=0),
            SchedStep("tma_store_commit", "sO", multiplicity=tma_o_boxes),
            SchedStep("tma_store_wait", "sO", multiplicity=1, wait_group=1),
            SchedStep("release", "o_epi"),
        ),
        tail=(SchedStep("tma_store_wait", "sO", wait_group=0),) + tail_sync + post_dealloc,
    )

    return Tcgen05Spec(
        name=prog.name,
        roles=roles,
        tmem_residents=tmem_res,
        channels=tuple(chans),
        named_barriers=named_bars,
        schedules=(_mk_sm_v5(0), _mk_sm_v5(1), corr_sched, mma_sched, epi_sched, tma_sched),
        operand_provenance=(("q0", "static"), ("q1", "static"), ("kv", "static")),
        smem_bytes=smem_bytes,
        smem_cap=smem_cap,
        tmem_cols=tmem_cols,
        target=plan["target"],
        cta_group=cta_group,
        cluster_shape=(2, 1, 1) if is_2cta else (1, 1, 1),
        use_clc=use_clc,
        use_pdl=False,
        allocator_role="mma",
        meta=(
            ("attn", True),
            ("v5_pipeline", True),
            ("q_stage", 2),
            ("correction_wg", True),
            ("use_tma_o", True),
            ("pack_gqa_4d", pack_gqa_4d),
            ("pack_gqa_group", pack_gqa_group),
            ("use_clc", use_clc),
            ("clc_stages", clc_stages),
            ("clc_late_claim", clc_late_claim),
            ("fast_softmax", fast_softmax),
            ("s0_s1_barrier", False),
            ("bc", bc),
            ("bd", bd),
            ("kv_stages", kv_stages),
        ),
    )


def build_tcgen05_attn_2cta_spec(prog, plan) -> Tcgen05Spec:
    """Declarative ``Tcgen05Spec`` for 2-CTA (``cta_group=2``, ``cluster=(2,1,1)``) ``tcgen05`` causal GQA attention.

    Uses 512 threads/CTA (4 warpgroups: ``softmax0``, ``softmax1``, ``correction``, and infra ``mma/tma/scheduler``),
    ``q_stage=2`` (512 Q-rows/cluster), split-M Q and split-N K/V ``CtaGroup.TWO`` TMA loads (halving K/V SMEM &
    TMA traffic per CTA so ``BS=128, BD=128`` fits ``kv_stages=3..4``), and ``CtaGroup.TWO`` QK (SS) / PV (TS) MMAs.
    """
    use_clc = (str(plan.get("tcgen05.attn_sched", "static")) == "clc")
    use_tma_o = bool(plan.get("tcgen05.use_tma_o", False))
    so_stages = int(plan.get("tcgen05.attn_so_stages", 1)) if use_tma_o else 1
    rescale_pipe = str(plan.get("tcgen05.attn_rescale_pipe", "none"))
    attn_opt = str(plan.get("tcgen05.attn_opt", "v2"))
    attn_lpt = bool(plan.get("tcgen05.attn_lpt", False))
    clc_stages = int(plan.get("tcgen05.attn_clc_stages", 1)) if use_clc else 1
    so_alias_sq = bool(plan.get("tcgen05.attn_so_alias_sq", False)) and use_tma_o
    early_q_rel = (clc_stages > 1) or so_alias_sq
    bm_cta = 128
    bc = int(plan["attn.tile_qkv"][1])
    bd = int(plan["attn.head_dim"])
    kv_stages = int(plan.get("tcgen05.kv_stages", 2))
    tmem_cols = int(plan.get("tcgen05.tmem_cols", 512))
    smem_cap = int(plan.get("smem_capacity", 232448))

    q_bytes = bm_cta * bd * 2
    kv_bytes = (bc * bd * 2) // 2
    so_bytes = 0 if so_alias_sq else ((bm_cta * 64 * 2 * so_stages) if use_tma_o else 0)
    corr_bytes = 2 * bm_cta * 4
    smem_bytes = 2 * q_bytes + 2 * kv_stages * kv_bytes + so_bytes + corr_bytes + 2048

    if attn_opt == "v2" and rescale_pipe == "prefetch":
        if bc < 128:
            regs_sm, regs_corr, regs_other = (176, 104, 56)
        elif bd >= 128:
            regs_sm, regs_corr, regs_other = (184, 104, 40)
        else:
            regs_sm, regs_corr, regs_other = (184, 88, 56)
    elif attn_opt == "v2" and rescale_pipe == "x64":
        regs_sm, regs_corr, regs_other = (184, 104, 40) if bc >= 128 else (168, 128, 48)
    else:
        regs_sm, regs_corr, regs_other = (184, 88, 56)
    roles_list: list[Tcgen05Role] = [
        Tcgen05Role("softmax0", warps=4, regs=regs_sm, cta_scope="all", kind="epilogue", warp_offset=0),
        Tcgen05Role("softmax1", warps=4, regs=regs_sm, cta_scope="all", kind="epilogue", warp_offset=4),
        Tcgen05Role("correction", warps=4, regs=regs_corr, cta_scope="all", kind="epilogue", warp_offset=8),
        Tcgen05Role("mma", warps=1, regs=regs_other, cta_scope="leader", kind="mma", warp_offset=12),
        Tcgen05Role("tma", warps=1, regs=regs_other, cta_scope="all", kind="load", warp_offset=13),
    ]
    if use_clc:
        roles_list.append(Tcgen05Role("scheduler", warps=1, regs=regs_other, cta_scope="leader", kind="scheduler", warp_offset=14))
    roles = tuple(roles_list)

    tmem_res = (
        TmemResident("tS0", col_start=0, cols=bc, dtype="f32", layout="acc", stages=1, alias_group="sp0"),
        TmemResident("tP0", col_start=bc // 2, cols=bc // 2, dtype="bf16", layout="operand_a", stages=1, alias_group="sp0"),
        TmemResident("tS1", col_start=128, cols=bc, dtype="f32", layout="acc", stages=1, alias_group="sp1"),
        TmemResident("tP1", col_start=128 + bc // 2, cols=bc // 2, dtype="bf16", layout="operand_a", stages=1, alias_group="sp1"),
        TmemResident("tO0", col_start=256, cols=bd, dtype="f32", layout="acc", stages=1),
        TmemResident("tO1", col_start=384, cols=bd, dtype="f32", layout="acc", stages=1),
    )

    chans: list[Tcgen05Channel] = [
        Tcgen05Channel("q0", "tma_to_mma", "tma", ("mma",), 1, "cluster", q_bytes, 2, resource="sQ0"),
        Tcgen05Channel("q1", "tma_to_mma", "tma", ("mma",), 1, "cluster", q_bytes, 2, resource="sQ1"),
        Tcgen05Channel("k", "tma_to_mma", "tma", ("mma",), kv_stages, "cluster", kv_bytes, 2, resource="sK"),
        Tcgen05Channel("v", "tma_to_mma", "tma", ("mma",), kv_stages, "cluster", kv_bytes, 2, resource="sV"),
        Tcgen05Channel("s0", "mma_to_threads", "mma", ("softmax0",), 1, "cluster", 0, 2, resource="tS0"),
        Tcgen05Channel("p0", "threads_to_mma", "softmax0", ("mma",), 1, "cluster", 0, 2, resource="tP0"),
        Tcgen05Channel("o0", "mma_to_threads", "mma", ("correction",), 1, "cluster", 0, 2, resource="tO0"),
        Tcgen05Channel("corr0", "threads_to_threads", "softmax0", ("correction",), 1, "cta", 0, 1, resource="sCorr0"),
        Tcgen05Channel("s1", "mma_to_threads", "mma", ("softmax1",), 1, "cluster", 0, 2, resource="tS1"),
        Tcgen05Channel("p1", "threads_to_mma", "softmax1", ("mma",), 1, "cluster", 0, 2, resource="tP1"),
        Tcgen05Channel("o1", "mma_to_threads", "mma", ("correction",), 1, "cluster", 0, 2, resource="tO1"),
        Tcgen05Channel("corr1", "threads_to_threads", "softmax1", ("correction",), 1, "cta", 0, 1, resource="sCorr1"),
    ]
    if so_alias_sq:
        chans.append(Tcgen05Channel("so_free", "mma_to_threads", "mma", ("correction",), 1, "cluster", 0, 2, resource="sO"))
        chans.append(Tcgen05Channel("so_done", "threads_to_threads", "correction", ("tma",), 1, "cta", 0, 1, resource="sQ0_reclaim"))
    if use_clc:
        clc_consumers = ("softmax0", "softmax1", "correction", "mma", "tma")
        chans.append(Tcgen05Channel("clc", "clc_fetch", "scheduler", clc_consumers, stages=clc_stages, scope="cluster", tx_bytes_per_cta=16, cta_group=2, resource="clc_resp"))

    named_bars = (
        NamedBarrierSpec(2, sum(r.threads for r in roles), "TMEM allocation retrieve"),
        NamedBarrierSpec(3, 128, "Correction WG sO TMA store sync"),
    )
    pro_sync = (SchedStep("cluster_sync", "init"),)
    tail_sync = (SchedStep("named_barrier", "exit"),)
    post_dealloc = (SchedStep("cluster_sync", "done"),)
    clc_wait = (SchedStep("wait", "clc"), SchedStep("clc_wait_decode", "clc"), SchedStep("release", "clc")) if use_clc else ()

    tma_sched = RoleSchedule(
        role="tma",
        prologue=pro_sync,
        per_tile=clc_wait + (
            SchedStep("acquire", "q0"), SchedStep("issue_tma", "q0", bytes=q_bytes, operand="q0"), SchedStep("commit", "q0"),
            SchedStep("acquire", "q1"), SchedStep("issue_tma", "q1", bytes=q_bytes, operand="q1"), SchedStep("commit", "q1"),
        ),
        per_k=(
            SchedStep("acquire", "k"), SchedStep("issue_tma", "k", bytes=kv_bytes, operand="k"), SchedStep("commit", "k"),
            SchedStep("acquire", "v"), SchedStep("issue_tma", "v", bytes=kv_bytes, operand="v"), SchedStep("commit", "v"),
        ),
        per_tile_epilogue=(SchedStep("wait", "so_done"), SchedStep("release", "so_done")) if so_alias_sq else (),
        tail=(
            SchedStep("tail_drain", "q0"), SchedStep("tail_drain", "q1"),
            SchedStep("tail_drain", "k"), SchedStep("tail_drain", "v"),
        ) + tail_sync + post_dealloc,
    )
    q_rel_mult = 2 if early_q_rel else 1
    mma_sched = RoleSchedule(
        role="mma",
        prologue=pro_sync + (SchedStep("tmem_alloc", "tS0"),),
        per_tile=clc_wait + (SchedStep("wait", "q0"), SchedStep("wait", "q1")),
        per_k=(
            SchedStep("wait", "k"),
            SchedStep("acquire", "s0"), SchedStep("issue_mma", sources=("q0", "k"), dest="s0"), SchedStep("commit", "s0", multiplicity=2),
            SchedStep("acquire", "s1"), SchedStep("issue_mma", sources=("q1", "k"), dest="s1"), SchedStep("commit", "s1", multiplicity=2),
            SchedStep("release", "k", multiplicity=2),
            SchedStep("wait", "v"),
            SchedStep("wait", "p0"), SchedStep("acquire", "o0"),
            SchedStep("issue_mma", sources=("p0", "v"), dest="o0"),
            SchedStep("commit", "o0"), SchedStep("release", "p0"),
            SchedStep("wait", "p1"), SchedStep("acquire", "o1"),
            SchedStep("issue_mma", sources=("p1", "v"), dest="o1"),
            SchedStep("commit", "o1"), SchedStep("release", "p1"),
            SchedStep("release", "v"),
        ),
        per_tile_epilogue=(
            ((SchedStep("acquire", "so_free"), SchedStep("commit", "so_free", multiplicity=2)) if so_alias_sq else ())
            + (SchedStep("release", "q0", multiplicity=q_rel_mult), SchedStep("release", "q1", multiplicity=q_rel_mult))
        ),
        tail=(
            SchedStep("tail_drain", "s0"), SchedStep("tail_drain", "s1"),
            SchedStep("tail_drain", "o0"), SchedStep("tail_drain", "o1"),
        ) + ((SchedStep("tail_drain", "so_free"),) if so_alias_sq else ()) + tail_sync + (SchedStep("tmem_dealloc", "tS0"),) + post_dealloc,
    )
    s_reps = bc // 32
    o_reps = bd // 32
    compact_b128 = attn_opt == "v2" and bc >= 128
    p_st_reps = 1 if compact_b128 else s_reps
    def _mk_sm(qi: int) -> RoleSchedule:
        # Softmax WG0 and WG1 execute ONE unified emitted code body (multiplicity=0 on WG1 avoids double-counting static PTX)
        m_ld = s_reps if qi == 0 else 0
        m_wld = 1 if qi == 0 else 0
        m_st = p_st_reps if qi == 0 else 0
        m_wst = 1 if qi == 0 else 0
        return RoleSchedule(
            role=f"softmax{qi}",
            prologue=pro_sync,
            per_tile=clc_wait,
            per_k=(
                SchedStep("wait", f"s{qi}"),
                SchedStep("tmem_load", f"s{qi}", multiplicity=m_ld),
                SchedStep("wait_tmem_ld", f"s{qi}", multiplicity=m_wld),
                SchedStep("release", f"s{qi}"),
                SchedStep("acquire", f"corr{qi}"),
                SchedStep("commit", f"corr{qi}"),
                SchedStep("acquire", f"p{qi}"),
                SchedStep("tmem_store", f"p{qi}", multiplicity=m_st),
                SchedStep("wait_tmem_st", f"p{qi}", multiplicity=m_wst),
                SchedStep("commit", f"p{qi}"),
            ),
            per_tile_epilogue=(),
            tail=(SchedStep("tail_drain", f"p{qi}"), SchedStep("tail_drain", f"corr{qi}")) + tail_sync + post_dealloc,
        )
    epi_chunks = bd // 64
    tma_o_steps = (
        SchedStep("fence_proxy", "sO", multiplicity=2 * epi_chunks),
        SchedStep("tma_store_commit", "sO", multiplicity=2 * epi_chunks),
        SchedStep("tma_store_wait", "sO", multiplicity=2 * epi_chunks, wait_group=(1 if so_stages == 2 else 0)),
    ) if use_tma_o else ()
    corr_o_mult = 1 if attn_opt == "v2" else 2
    if attn_opt == "v2" and rescale_pipe == "x64":
        corr_ld_mult = epi_chunks + o_reps
        corr_wld_mult = epi_chunks + o_reps
        corr_st_mult = epi_chunks
        corr_wst_mult = 1
    elif attn_opt == "v2" and rescale_pipe == "prefetch":
        o16_reps = bd // 16
        corr_ld_mult = o16_reps + o_reps
        corr_wld_mult = o16_reps + o_reps
        corr_st_mult = o16_reps
        corr_wst_mult = 1
    else:
        corr_ld_mult = 2 * corr_o_mult * o_reps
        corr_wld_mult = 2 * corr_o_mult * o_reps
        corr_st_mult = corr_o_mult * o_reps
        corr_wst_mult = corr_o_mult * o_reps
    corr_sched = RoleSchedule(
        role="correction",
        prologue=pro_sync,
        per_tile=clc_wait,
        per_k=(
            SchedStep("wait", "o0"), SchedStep("wait", "corr0"), SchedStep("release", "corr0"),
            SchedStep("tmem_load", "o0", multiplicity=corr_ld_mult),
            SchedStep("wait_tmem_ld", "o0", multiplicity=corr_wld_mult),
            SchedStep("tmem_store", "o0", multiplicity=corr_st_mult),
            SchedStep("wait_tmem_st", "o0", multiplicity=corr_wst_mult),
            SchedStep("release", "o0"),
            SchedStep("wait", "o1"), SchedStep("wait", "corr1"), SchedStep("release", "corr1"),
            SchedStep("tmem_load", "o1", multiplicity=corr_ld_mult),
            SchedStep("wait_tmem_ld", "o1", multiplicity=corr_wld_mult),
            SchedStep("tmem_store", "o1", multiplicity=corr_st_mult),
            SchedStep("wait_tmem_st", "o1", multiplicity=corr_wst_mult),
            SchedStep("release", "o1"),
        ),
        per_tile_epilogue=(
            ((SchedStep("wait", "so_free"),) if so_alias_sq else ())
            + tma_o_steps
            + ((SchedStep("release", "so_free"), SchedStep("acquire", "so_done"), SchedStep("commit", "so_done")) if so_alias_sq else ())
        ),
        tail=(
            ((SchedStep("tail_drain", "so_done"),) if so_alias_sq else ())
            + ((SchedStep("tma_store_wait", "sO", wait_group=0),) if use_tma_o else ())
            + tail_sync
            + post_dealloc
        ),
    )
    scheds: list[RoleSchedule] = [_mk_sm(0), _mk_sm(1), corr_sched, mma_sched, tma_sched]
    if use_clc:
        scheds.append(RoleSchedule(
            role="scheduler",
            prologue=pro_sync,
            per_tile=(
                SchedStep("acquire", "clc"), SchedStep("clc_try_cancel", "clc"),
                SchedStep("fence_proxy", "clc", multiplicity=5), SchedStep("commit", "clc"),
            ),
            per_k=(),
            per_tile_epilogue=(),
            tail=(SchedStep("tail_drain", "clc"),) + tail_sync + post_dealloc,
        ))
    return Tcgen05Spec(
        name=prog.name,
        roles=roles,
        tmem_residents=tmem_res,
        channels=tuple(chans),
        named_barriers=named_bars,
        schedules=tuple(scheds),
        operand_provenance=(("q0", "static"), ("q1", "static"), ("k", "static"), ("v", "static")),
        smem_bytes=smem_bytes,
        smem_cap=smem_cap,
        tmem_cols=tmem_cols,
        target=plan["target"],
        cta_group=2,
        cluster_shape=(2, 1, 1),
        use_clc=use_clc,
        use_pdl=False,
        allocator_role="mma",
        meta=(("attn", True), ("q_stage", 2), ("cta_group", 2), ("correction_wg", True),
              ("use_tma_o", use_tma_o), ("use_clc", use_clc), ("attn_lpt", attn_lpt),
              ("bc", bc), ("bd", bd), ("kv_stages", kv_stages)),
    )


def build_desk_attn_spec(prog, plan) -> Tcgen05Spec:
    """Build the unified ``Tcgen05Spec`` for SM120 desk ``attention_prefill_tc_warp``."""
    name = _spec_prog_name(prog, "desk_attn")
    tile_qkv = plan.get("attn.tile_qkv")
    br = int(tile_qkv[0]) if tile_qkv is not None else 64
    bc = int(tile_qkv[1]) if tile_qkv is not None else int(plan["attn.softmax_order"]["block"])
    head_dim = int(plan["attn.head_dim"])
    threads = int(plan.get("threads", 128))
    warps = max(1, threads // 32)
    kv_stages = 2
    stage_bytes = 2 * bc * head_dim * 2  # K + V tile pair per stage (BF16/F16)
    sq_extra = (br * head_dim * 2) if bc < br else 0
    smem_bytes = kv_stages * stage_bytes + sq_extra

    target = str(plan.get("target", "sm_120a"))
    tgt = TARGETS.get(target)
    smem_cap = int(plan.get("smem_capacity", tgt.smem_capacity if tgt is not None else 101376))

    roles = (
        Tcgen05Role("compute", "consumer", warps=warps, regs=0, cta_scope="all", warp_offset=0),
    )
    channels = (
        Tcgen05Channel(
            name="kv_ring",
            kind="async_ring",
            producer_role="compute",
            consumer_roles=("compute",),
            stages=kv_stages,
            scope="cta",
            tx_bytes_per_cta=0,
            cta_group=1,
            resource="sKV",
            stage_bytes=stage_bytes,
        ),
    )
    named_bars = (
        NamedBarrierSpec(barrier_id=0, threads=threads, purpose="cta_kv_stage_sync"),
    )
    schedules = (
        RoleSchedule(
            role="compute",
            prologue=(SchedStep("named_barrier", "q_load"),),
            per_tile=(),
            per_k=(
                SchedStep("acquire", "kv_ring"),
                SchedStep("commit", "kv_ring"),
                SchedStep("wait", "kv_ring"),
                SchedStep("named_barrier", "kv_ready"),
                SchedStep("release", "kv_ring"),
                SchedStep("named_barrier", "kv_done"),
            ),
            per_tile_epilogue=(),
            tail=(SchedStep("tail_drain", "kv_ring"),),
        ),
    )
    return Tcgen05Spec(
        name=name,
        roles=roles,
        tmem_residents=(),
        channels=channels,
        named_barriers=named_bars,
        schedules=schedules,
        smem_bytes=smem_bytes,
        smem_cap=smem_cap,
        smem_capacity=smem_cap,
        tmem_cols=0,
        target=target,
        cta_group=1,
        cluster_shape=(1, 1, 1),
        use_clc=False,
        use_pdl=False,
        pdl_enabled=False,
        family="attention",
        meta=(("br", br), ("bc", bc), ("head_dim", head_dim), ("kv_stages", kv_stages)),
    )
