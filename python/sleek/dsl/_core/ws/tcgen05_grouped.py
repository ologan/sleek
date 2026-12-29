# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarative ``Tcgen05Spec`` builder for SM100/SM103 ``tcgen05`` persistent MoE Grouped GEMM (Layer 4).

Pure Python: zero ``cutlass``, ``numpy``, or ``torch`` imports.
"""
from __future__ import annotations

from ..base import TARGETS
from ..graph.nodes import FamilyOp, MapOp, StoreOp
from .spec import (
    NamedBarrierSpec,
    RoleSchedule,
    SchedStep,
    Tcgen05Channel,
    Tcgen05Role,
    Tcgen05Spec,
    TmemPacker,
    tcgen05_sf_tmem_cols,
)

EPI_SC_STRIDE = 72
EPI_SC_BYTES = 128 * EPI_SC_STRIDE * 2  # 18,432 B (zero-bank-conflict 128x64 BF16 staging)


def _spec_prog_name(prog, default: str = "grouped_gemm") -> str:
    if isinstance(prog, str):
        return prog
    return str(getattr(prog, "name", default))


def _grouped_meta(prog) -> tuple[str, str | None, str, bool, str]:
    """Extract ``(mode, act, prec, has_pre, y_name)`` directly from ``ProgramGraph``."""
    g = prog.graph if hasattr(prog, "graph") else prog
    mode = "var_m"
    act = None
    raw_prec: object = False
    found = False
    for op in g.ops:
        if isinstance(op, FamilyOp) and op.op_name == "grouped_matmul":
            mode, act, raw_prec = op.attr
            found = True
            break
    free_bodies = {}
    for op in g.ops:
        if isinstance(op, MapOp) and not op.is_epilogue:
            free_bodies.update(op.bodies)
    has_pre = False
    y_name = "y"
    for op in g.ops:
        if not isinstance(op, StoreOp):
            continue
        nd = free_bodies.get(op.source)
        if nd is not None and nd.op == "cast":
            nd = nd.args[0]
        if nd is not None and nd.op == "grouped_matmul":
            if not found:
                mode, act, raw_prec = nd.attr
                found = True
            y_name = op.dest
        elif nd is not None and nd.op == "out_slot":
            if nd.attr == "pre":
                has_pre = True
            elif nd.attr == "y":
                y_name = op.dest
            if not found and nd.args and nd.args[0].op == "grouped_matmul":
                mode, act, raw_prec = nd.args[0].attr
                found = True
    if not found:
        raise AssertionError("grouped_gemm family without a grouped_matmul op")
    prec = raw_prec if isinstance(raw_prec, str) else ("mxfp8" if raw_prec else "bf16")
    return str(mode), (str(act) if act is not None else None), prec, has_pre, y_name


def build_tcgen05_grouped_spec(prog, plan) -> Tcgen05Spec:
    """Build the declarative ``Tcgen05Spec`` for SM100/SM103 ``tcgen05`` grouped GEMMs (v2 TMA)."""
    name = _spec_prog_name(prog, "grouped_gemm")
    bM, bN, bK = tuple(int(x) for x in plan["grouped_gemm.tile_mnk"])
    cta_group = int(plan.get("grouped_gemm.cta_group", 1))
    use_2cta = cta_group == 2
    cta_bM = bM // cta_group
    cta_bN = bN // cta_group
    if use_2cta and (bM != 256 or bN != 256):
        raise ValueError(f"{name}: grouped_gemm.cta_group=2 requires tile_mnk=(256, 256, bK), got {(bM, bN, bK)}")
    prec = str(plan["grouped_gemm.precision"])
    is_bs = prec in ("mxfp8", "mxfp4", "nvfp4")
    is_fp4 = prec in ("mxfp4", "nvfp4")
    sf_vec = 16 if prec == "nvfp4" else 32
    sf_dt = "e4m3" if prec == "nvfp4" else "e8m0"
    mode = str(plan["grouped_gemm.mode"])
    if use_2cta and mode not in ("var_m", "var_m_nn"):
        raise ValueError(f"{name}: grouped_gemm.cta_group=2 supports mode in ('var_m', 'var_m_nn'), got {mode!r}")
    stages = int(plan["grouped_gemm.stages"])
    acc_stages = int(plan["grouped_gemm.acc_stages"])
    tmem_cols = int(plan["grouped_gemm.tmem_cols"])
    max_groups = int(plan["grouped_gemm.max_groups"])
    use_pdl = bool(plan.get("grouped_gemm.pdl", False))
    tile_sched = str(plan.get("grouped_gemm.tile_schedule", "static"))
    use_clc = tile_sched == "clc"
    threads = int(plan.get("grouped_gemm.threads", 288))
    if use_clc and use_2cta:
        raise ValueError(f"{name}: grouped_gemm.tile_schedule='clc' currently requires cta_group=1")
    if use_clc and threads != 288:
        raise ValueError(f"{name}: grouped_gemm.tile_schedule='clc' requires grouped_gemm.threads=288 (warp 8 = scheduler)")
    if is_bs and threads not in (256, 288):
        raise ValueError(f"{name}: block-scaled grouped_gemm requires threads in (256, 288), got {threads}")
    if (not is_bs) and threads not in (192, 288):
        raise ValueError(f"{name}: BF16 grouped_gemm requires threads in (192, 288), got {threads}")

    target = str(plan.get("target", "sm_100f"))
    tgt = TARGETS.get(target)
    smem_cap = int(plan.get("smem_capacity", tgt.smem_capacity if tgt is not None else 232448))

    elem_bits = 4 if is_fp4 else (8 if is_bs else 16)
    a_bytes = (cta_bM * bK * elem_bits) // 8
    b_bytes = (cta_bN * bK * elem_bits) // 8
    ch_scope = "cluster" if use_2cta else "cta"
    cluster_shape = (2, 1, 1) if use_2cta else (1, 1, 1)

    packer = TmemPacker(limit=512)
    packer.alloc("tAcc", cols=bN, dtype="f32", layout="acc", stages=acc_stages)

    if is_bs:
        sfa_cols, sfb_cols = tcgen05_sf_tmem_cols(cta_bM, bN, bK, sf_vec)
        sfa_bytes = sfa_cols * 128
        sfb_bytes = sfb_cols * 128
        packer.alloc("tSFA", cols=sfa_cols, dtype=sf_dt, layout="scale", stages=1)
        packer.alloc("tSFB", cols=sfb_cols, dtype=sf_dt, layout="scale", stages=1)
        tmem_res = packer.build()
        bs_roles: list[Tcgen05Role] = [
            Tcgen05Role("epilogue", "epilogue", warps=4, regs=0, cta_scope="all", warp_offset=0),
            Tcgen05Role("mma", "mma", warps=1, regs=0, cta_scope="leader", warp_offset=4),
            Tcgen05Role("tma", "load", warps=1, regs=0, cta_scope="all", warp_offset=5),
            Tcgen05Role("sf_load", "load", warps=2, regs=0, cta_scope="all", warp_offset=6),
        ]
        if use_clc:
            bs_roles.append(Tcgen05Role("scheduler", "scheduler", warps=1, regs=0, cta_scope="leader", warp_offset=8))
        elif threads == 288:
            bs_roles.append(Tcgen05Role("padding", "padding", warps=1, regs=0, cta_scope="all", warp_offset=8))
        roles = tuple(bs_roles)
        channels: tuple[Tcgen05Channel, ...] = (
            Tcgen05Channel(
                name="ab",
                kind="tma_to_mma",
                producer_role="tma",
                consumer_roles=("mma",),
                stages=stages,
                scope=ch_scope,
                tx_bytes_per_cta=a_bytes + b_bytes,
                cta_group=cta_group,
                resource="sAB",
                stage_bytes=a_bytes + b_bytes,
            ),
            Tcgen05Channel(
                name="sf",
                kind="threads_to_mma",
                producer_role="sf_load",
                consumer_roles=("mma",),
                stages=stages,
                scope=ch_scope,
                tx_bytes_per_cta=0,
                cta_group=cta_group,
                resource="sSF",
                stage_bytes=sfa_bytes + sfb_bytes,
            ),
            Tcgen05Channel(
                name="acc",
                kind="mma_to_threads",
                producer_role="mma",
                consumer_roles=("epilogue",),
                stages=acc_stages,
                scope=ch_scope,
                tx_bytes_per_cta=0,
                cta_group=cta_group,
                resource="tAcc",
            ),
        )
    else:
        sfa_bytes = 0
        sfb_bytes = 0
        tmem_res = packer.build()
        bf_roles: list[Tcgen05Role] = [
            Tcgen05Role("epilogue", "epilogue", warps=4, regs=0, cta_scope="all", warp_offset=0),
            Tcgen05Role("mma", "mma", warps=1, regs=0, cta_scope="leader", warp_offset=4),
            Tcgen05Role("tma", "load", warps=1, regs=0, cta_scope="all", warp_offset=5),
        ]
        if use_clc:
            bf_roles.append(Tcgen05Role("padding", "padding", warps=2, regs=0, cta_scope="all", warp_offset=6))
            bf_roles.append(Tcgen05Role("scheduler", "scheduler", warps=1, regs=0, cta_scope="leader", warp_offset=8))
        elif threads == 288:
            bf_roles.append(Tcgen05Role("padding", "padding", warps=3, regs=0, cta_scope="all", warp_offset=6))
        roles = tuple(bf_roles)
        channels = (
            Tcgen05Channel(
                name="ab",
                kind="tma_to_mma",
                producer_role="tma",
                consumer_roles=("mma",),
                stages=stages,
                scope=ch_scope,
                tx_bytes_per_cta=a_bytes + b_bytes,
                cta_group=cta_group,
                resource="sAB",
                stage_bytes=a_bytes + b_bytes,
            ),
            Tcgen05Channel(
                name="acc",
                kind="mma_to_threads",
                producer_role="mma",
                consumer_roles=("epilogue",),
                stages=acc_stages,
                scope=ch_scope,
                tx_bytes_per_cta=0,
                cta_group=cta_group,
                resource="tAcc",
            ),
        )

    if use_clc:
        clc_consumers = tuple(r.name for r in roles if r.name not in ("scheduler", "padding"))
        channels = channels + (
            Tcgen05Channel(
                "clc", "clc_fetch", "scheduler", clc_consumers,
                stages=1, scope="cta", tx_bytes_per_cta=16, cta_group=cta_group, resource="clc_resp",
            ),
        )
    named_bars = (
        NamedBarrierSpec(barrier_id=1, threads=128, purpose="epilogue sC sync"),
        NamedBarrierSpec(barrier_id=2, threads=threads, purpose="TMEM allocation retrieve"),
    )

    pdl_w = (SchedStep("pdl_wait", ""),) if use_pdl else ()
    pdl_l = (SchedStep("pdl_launch", ""),) if use_pdl else ()
    clc_w = (SchedStep("wait", "clc"), SchedStep("clc_wait_decode", "clc")) if use_clc else ()
    clc_r = (SchedStep("release", "clc"),) if use_clc else ()
    pro_sync = pdl_w + (SchedStep("cluster_sync" if use_2cta else "named_barrier", "init"),)
    tail_sync = (
        (SchedStep("named_barrier", "exit"), SchedStep("cluster_sync", "done"))
        if use_2cta
        else (SchedStep("named_barrier", "exit"),)
    )
    mma_tail_exit = (
        (SchedStep("named_barrier", "exit"), SchedStep("tmem_dealloc", "tAcc"), SchedStep("cluster_sync", "done"))
        if use_2cta
        else (SchedStep("named_barrier", "exit"), SchedStep("tmem_dealloc", "tAcc"))
    )

    # Compile-time PTX multiplicity:
    # - epilogue issues bN // 32 tcgen05.ld (Repetition.x32) and 1 tcgen05.wait::ld
    # - var_m / var_m_nn: LLVM peels k=0 + 2x-unrolls steady MMA K-loop (3 releases per channel)
    #   and 4x-unrolls both var_m sf_load K-loops (8 fence.proxy.async).
    # - var_k: tail-zeroing while-loop keeps MMA & sf_load K-loops rolled (1 release per channel,
    #   1 tail-zero fence + 1 sf_load fence for MX8).
    tmem_ld_mult = bN // 32
    wide_mx8_varm = (prec == "mxfp8") and mode == "var_m" and bN >= 256
    ab_rel_mult = 1 if (mode == "var_k" or wide_mx8_varm or is_fp4) else 3
    sf_rel_mult = 1 if (mode == "var_k" or wide_mx8_varm or is_fp4) else 3
    vark_fence = (SchedStep("fence_proxy", "ab", multiplicity=1),) if mode == "var_k" else ()
    sf_fence_mult = (2 if is_fp4 else (4 if wide_mx8_varm else 8)) if mode == "var_m" else 1

    epi_sched = RoleSchedule(
        role="epilogue",
        prologue=pro_sync,
        per_tile=clc_w,
        per_k=(),
        per_tile_epilogue=(
            SchedStep("wait", "acc"),
            SchedStep("tmem_load", "acc", multiplicity=tmem_ld_mult),
            SchedStep("wait_tmem_ld", "acc", multiplicity=1),
            SchedStep("release", "acc"),
            SchedStep("named_barrier", "epi_sc"),
        ) + clc_r,
        tail=tail_sync + pdl_l,
    )
    tma_sched = RoleSchedule(
        role="tma",
        prologue=pro_sync,
        per_tile=clc_w,
        per_k=(
            SchedStep("acquire", "ab"),
            SchedStep("issue_tma", target="ab", bytes=a_bytes, operand="a"),
            SchedStep("issue_tma", target="ab", bytes=b_bytes, operand="b"),
            SchedStep("commit", "ab"),
        ),
        per_tile_epilogue=clc_r,
        tail=(SchedStep("tail_drain", "ab"),) + tail_sync + pdl_l,
    )
    pad_sched = RoleSchedule(
        role="padding",
        prologue=pro_sync,
        per_tile=(),
        per_k=(),
        per_tile_epilogue=(),
        tail=tail_sync + pdl_l,
    )
    has_pad = any(r.name == "padding" for r in roles)
    sched_role_list: list[RoleSchedule] = []
    if use_clc:
        sched_role_list.append(RoleSchedule(
            role="scheduler",
            prologue=pro_sync,
            per_tile=(SchedStep("acquire", "clc"), SchedStep("clc_try_cancel", "clc"), SchedStep("commit", "clc")),
            per_k=(),
            per_tile_epilogue=(),
            tail=tail_sync + pdl_l,
        ))

    if is_bs:
        mma_per_k = (
            (SchedStep("wait", "ab"), SchedStep("wait", "sf"))
            + vark_fence
            + (
                SchedStep("tmem_copy", target="sf", dest="tSFA"),
                SchedStep("tmem_copy", target="sf", dest="tSFB"),
                SchedStep("issue_mma", sources=("ab",), dest="acc"),
                SchedStep("release", "ab", multiplicity=ab_rel_mult),
                SchedStep("release", "sf", multiplicity=sf_rel_mult),
            )
        )
        mma_sched = RoleSchedule(
            role="mma",
            prologue=pro_sync + (SchedStep("tmem_alloc", "tAcc"),),
            per_tile=clc_w + (SchedStep("acquire", "acc"),),
            per_k=mma_per_k,
            per_tile_epilogue=(SchedStep("commit", "acc"),) + clc_r,
            tail=(SchedStep("tail_drain", "acc"),) + mma_tail_exit + pdl_l,
        )
        sf_sched = RoleSchedule(
            role="sf_load",
            prologue=pro_sync,
            per_tile=clc_w,
            per_k=(
                SchedStep("acquire", "sf"),
                SchedStep("fence_proxy", "sf", multiplicity=sf_fence_mult),
                SchedStep("commit", "sf"),
            ),
            per_tile_epilogue=clc_r,
            tail=(SchedStep("tail_drain", "sf"),) + tail_sync + pdl_l,
        )
        schedules: tuple[RoleSchedule, ...] = tuple(
            [epi_sched, mma_sched, tma_sched, sf_sched]
            + ([pad_sched] if has_pad else [])
            + sched_role_list
        )
    else:
        mma_per_k = (
            (SchedStep("wait", "ab"),)
            + vark_fence
            + (
                SchedStep("issue_mma", sources=("ab",), dest="acc"),
                SchedStep("release", "ab", multiplicity=ab_rel_mult),
            )
        )
        mma_sched = RoleSchedule(
            role="mma",
            prologue=pro_sync + (SchedStep("tmem_alloc", "tAcc"),),
            per_tile=clc_w + (SchedStep("acquire", "acc"),),
            per_k=mma_per_k,
            per_tile_epilogue=(SchedStep("commit", "acc"),) + clc_r,
            tail=(SchedStep("tail_drain", "acc"),) + mma_tail_exit + pdl_l,
        )
        schedules = tuple(
            [epi_sched, mma_sched, tma_sched]
            + ([pad_sched] if has_pad else [])
            + sched_role_list
        )

    stage_bytes = a_bytes + b_bytes + sfa_bytes + sfb_bytes
    extra_smem = (
        (max_groups + 1) * 4 * (2 if mode in ("var_m", "var_m_nn") else 1)
        + EPI_SC_BYTES
        + 512
        + (8 if use_2cta else 0)
        + (248 if bool(plan.get("grouped_gemm.online_tma_desc", False)) else 0)
        + (80 if use_clc else 0)
    )
    bar_bytes = sum(c.bar_count * 8 for c in channels)
    smem_bytes = stages * stage_bytes + bar_bytes + extra_smem

    return Tcgen05Spec(
        name=name,
        roles=roles,
        tmem_residents=tmem_res,
        channels=channels,
        named_barriers=named_bars,
        schedules=schedules,
        operand_provenance=(("ab", "static"),),
        smem_bytes=smem_bytes,
        smem_cap=smem_cap,
        smem_capacity=smem_cap,
        tmem_cols=tmem_cols,
        target=target,
        cta_group=cta_group,
        cluster_shape=cluster_shape,
        use_clc=use_clc,
        use_pdl=use_pdl,
        pdl_enabled=use_pdl,
        allocator_role="mma",
        extra_tma_stores_per_tile=0,
        family="grouped_gemm",
        meta=(("tile_mnk", (bM, bN, bK)), ("cta_group", cta_group), ("precision", prec), ("mx8", prec == "mxfp8"), ("stages", stages), ("acc_stages", acc_stages), ("mode", mode)),
    )
