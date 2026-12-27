# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarative ``Tcgen05Spec`` builders for GEMM, chained-GEMM, warpspeed, and grouped GEMM.

Strictly standard-library Python: no ``cutlass``, ``torch``, or ``numpy`` imports.
"""
from __future__ import annotations

from ..base import TARGETS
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


def build_tcgen05_gemm_spec(prog, plan) -> Tcgen05Spec:
    """Build the declarative ``Tcgen05Spec`` for a planned dense BF16 ``tcgen05`` GEMM (incl. E3 axes)."""
    from ..graph.nodes import MapOp, QuantiseOp, ReduceOp, StoreOp
    from ..graph.program import ProgramGraph

    g = prog if isinstance(prog, ProgramGraph) else (prog.graph if hasattr(prog, "graph") else prog.core)
    cta_group = int(plan["tcgen05.cta_group"])
    mma_m, mma_n = tuple(int(x) for x in plan["tcgen05.mma_tiler_mn"])
    tile_k = int(plan["tcgen05.tile_k"])
    ab_stages = int(plan["tcgen05.ab_stages"])
    acc_stages = int(plan["tcgen05.acc_stages"])
    epi_stages = int(plan["tcgen05.epi_stages"])
    tmem_cols = int(plan["tcgen05.tmem_cols"])
    cluster_m, cluster_n = tuple(int(x) for x in plan["tcgen05.cluster_shape_mn"])
    if cluster_m < cta_group or (cluster_m % cta_group) != 0 or (cluster_m * cluster_n) > 16:
        from ..base import EmitError
        raise EmitError(
            "E-WS",
            f"{g.name}: invalid tcgen05 cluster_shape=({cluster_m}, {cluster_n}, 1) for cta_group={cta_group}",
            None,
            "use cluster_m % cta_group == 0 and cluster_m * cluster_n <= 16",
        )
    split_ab = bool(plan.get("tcgen05.split_ab", False))
    use_clc = (plan.get("tcgen05.tile_schedule", plan.get("tile_schedule", "static")) == "clc")
    use_pdl = bool(plan.get("pdl", False))
    smem_cap = int(plan.get("tcgen05.smem_cap", TARGETS[plan["target"]].smem_capacity))
    regs_epi = int(plan.get("tcgen05.regs_epi", 0))
    regs_mma = int(plan.get("tcgen05.regs_mma", 0))
    regs_load = int(plan.get("tcgen05.regs_load", 0))

    # Per-CTA operand bytes (dense BF16 = 2 B/elem; block-scaled FP8 = 1 B, FP4 = 0.5 B + scale bytes)
    pop = g.product_op()
    is_blockscaled = bool(pop.scales)
    is_sm103_k96 = (plan.get("mma_op") == "tcgen05.SM103MmaMXF4NVF4Op")
    if is_sm103_k96 and (cluster_m, cluster_n) != (cta_group, 1):
        from ..base import EmitError
        raise EmitError(
            "E-SHAPE",
            f"{g.name}: tcgen05.SM103MmaMXF4NVF4Op does not support multicast clusters "
            f"(got cluster_shape=({cluster_m}, {cluster_n}, 1) for cta_group={cta_group})",
            None,
            f"use tcgen05.cluster_shape_mn=({cta_group}, 1)",
        )
    sf_stages = int(plan.get("tcgen05.sf_stages", 4)) if is_sm103_k96 else 0
    a_bits = g.values[pop.a].vtype.dtype.width
    b_bits = g.values[pop.b].vtype.dtype.width
    if plan.get("mma_op") == "tcgen05.MmaMXF8F6F4Op":
        a_bits = max(a_bits, 8)
        b_bits = max(b_bits, 8)
    cta_m = mma_m // cta_group
    cta_n = mma_n
    if is_sm103_k96:
        # SM103 Ultra FP4 circular buffers: AB uses 256-K boxes (128 B/row), SF uses independent 192-K chunks (12 B/row)
        a_bytes_cta = cta_m * 128
        b_bytes_cta = (mma_n // cta_group) * 128
        sfa_bytes_cta = cta_m * 12
        sfb_bytes_cta = cta_n * 12
        ab_stage_bytes = a_bytes_cta + b_bytes_cta
        sf_stage_bytes = sfa_bytes_cta + sfb_bytes_cta
    elif is_blockscaled:
        sf_vec = int(plan["sf_vec"])
        a_bytes_cta = (cta_m * tile_k * a_bits) // 8
        b_bytes_cta = ((mma_n // cta_group) * tile_k * b_bits) // 8
        sfa_bytes_cta = cta_m * (tile_k // sf_vec)
        sfb_bytes_cta = cta_n * (tile_k // sf_vec)  # SFB uses CtaGroup.ONE (full N per CTA)
        ab_stage_bytes = a_bytes_cta + b_bytes_cta + sfa_bytes_cta + sfb_bytes_cta
        sf_stage_bytes = 0
    else:
        a_bytes_cta = cta_m * tile_k * 2
        b_bytes_cta = (mma_n // cta_group) * tile_k * 2
        sfa_bytes_cta = 0
        sfb_bytes_cta = 0
        ab_stage_bytes = a_bytes_cta + b_bytes_cta
        sf_stage_bytes = 0
    main_stores = [op for op in g.ops if isinstance(op, StoreOp) and not op.dest.endswith("_mirror")]
    normal_stores = [op for op in main_stores if not op.pair_mode]
    use_tma_store = bool(plan.get("tcgen05.use_tma_store", bool(normal_stores))) and bool(normal_stores)
    pair_stores = [op for op in main_stores if op.pair_mode]
    expand_pair_stores = [op for op in pair_stores if op.pair_mode == "expand"]
    compact_pair_stores = [op for op in pair_stores if op.pair_mode == "compact"]
    normal_quants = [op for op in g.ops if isinstance(op, QuantiseOp) and op.is_gemm_sink and not op.pair_mode]
    compact_quants = [op for op in g.ops if isinstance(op, QuantiseOp) and op.is_gemm_sink and op.pair_mode == "compact"]
    quant_tma_store = bool(plan.get("tcgen05.quant_tma_store", False))
    tma_quants = (
        [
            op for op in g.ops
            if isinstance(op, QuantiseOp) and op.is_gemm_sink and not op.pair_mode
            and g.values[op.out_codes].vtype.major == g.values[op.out_codes].vtype.shape[1]
            and g.values[op.out_codes].vtype.dtype.width == 8
            and g.values[op.out_scales].vtype.vec == 32
        ]
        if quant_tma_store and cta_m == 128 else []
    )
    tma_epi_names = [
        k[len("tcgen05.values."):-len(".load")]
        for k, f in (plan.fields if hasattr(plan, "fields") else ())
        if k.startswith("tcgen05.values.") and k.endswith(".load") and f.value == "tma"
    ]
    expand_pair_in_names = sorted({
        nm for op in g.ops if isinstance(op, MapOp) and op.is_epilogue
        for nm in op.inputs
        if nm != op.acc_name and getattr(g.values[nm], "pair_mode", "") == "expand"
    })
    use_expand_pair_tma = (
        not use_tma_store
        and not normal_stores
        and bool(expand_pair_stores)
        and not compact_pair_stores
        and all(op.pair_mode == "expand" for op in pair_stores)
        and bool(expand_pair_in_names)
        and not normal_quants
        and not compact_quants
        and not is_blockscaled
        and cta_m == 128
    )
    use_compact_pair_tma = (
        not use_tma_store
        and not normal_stores
        and bool(compact_pair_stores)
        and not expand_pair_stores
        and all(op.pair_mode == "compact" for op in pair_stores)
        and bool(compact_quants)
        and not normal_quants
        and cta_m == 128
        and cta_n % 64 == 0
    )
    n_tma_stores = 1
    if use_tma_store and len(normal_stores) > 1:
        _c0_vt = g.values[normal_stores[0].dest].vtype
        n_tma_stores = 1 + sum(
            1 for es in normal_stores[1:]
            if g.values[es.dest].vtype.dtype == _c0_vt.dtype and g.values[es.dest].vtype.major == _c0_vt.major
        )
    c_elem_b = max((g.values[op.dest].vtype.dtype.width // 8 for op in main_stores), default=2)
    c_major = (g.values[main_stores[0].dest].vtype.major or "N") if main_stores else "N"
    epi_m = min(128, cta_m)
    epi_n = min(32, cta_n)
    epi_subtiles = max(1, (cta_m // epi_m) * (cta_n // epi_n))
    # When C is M-major and epi_m * c_elem_b > 128 B (e.g. 128 * 2 B = 256 B), each subtile splits
    # into 2 128B swizzle boxes -> 2 tcgen05.ld + 2 TMA stores per subtile (1 fence.proxy.async per subtile).
    epi_box_split = 2 if (c_major == "M" and epi_m * c_elem_b > 128) else 1
    if use_tma_store:
        epi_bytes = epi_stages * min(64, cta_m) * min(64, cta_n) * c_elem_b
    elif use_expand_pair_tma:
        epi_bytes = (len(expand_pair_stores) + len(expand_pair_in_names)) * 2 * 128 * 64 * 2
    elif use_compact_pair_tma:
        epi_bytes = (
            sum(2 * 128 * 32 * max(2, g.values[op.dest].vtype.dtype.width // 8) for op in compact_pair_stores)
            + len(compact_quants) * 2 * 128 * 32 * 1
        )
    else:
        epi_bytes = 0
    epi_bytes += sum(
        2 * epi_m * epi_n * max(1, g.values[en].vtype.dtype.width // 8)
        for en in tma_epi_names if en in g.values
    )
    if tma_quants:
        epi_bytes += len(tma_quants) * 2 * 128 * 32 * 1
    if is_sm103_k96:
        smem_bytes = ab_stages * ab_stage_bytes + sf_stages * sf_stage_bytes + epi_bytes + 2048
    else:
        smem_bytes = ab_stages * ab_stage_bytes + epi_bytes + 512

    roles: list[Tcgen05Role] = [
        Tcgen05Role("epilogue", "epilogue", warps=4, regs=regs_epi, cta_scope="all", warp_offset=0),
        Tcgen05Role("mma", "mma", warps=1, regs=regs_mma, cta_scope="leader", warp_offset=4),
    ]
    next_warp = 5
    if split_ab:
        roles.append(Tcgen05Role("tma_a", "load", warps=1, regs=regs_load, cta_scope="all", warp_offset=next_warp))
        next_warp += 1
        roles.append(Tcgen05Role("tma_b", "load", warps=1, regs=regs_load, cta_scope="all", warp_offset=next_warp))
        next_warp += 1
    else:
        roles.append(Tcgen05Role("tma", "load", warps=1, regs=regs_load, cta_scope="all", warp_offset=next_warp))
        next_warp += 1
    if use_clc:
        roles.append(Tcgen05Role("scheduler", "scheduler", warps=1, regs=regs_load, cta_scope="leader", warp_offset=next_warp))
        next_warp += 1

    tmem_packer = TmemPacker(limit=512)
    tmem_packer.alloc("tAcc", cols=mma_n, dtype="f32", layout="acc", stages=acc_stages)
    if is_blockscaled:
        sfa_cols = int(plan["tcgen05.sfa_tmem_cols"])
        sfb_cols = int(plan["tcgen05.sfb_tmem_cols"])
        sf_dt_name = g.values[pop.tile_blocks[2][0]].vtype.dtype.name
        tmem_packer.alloc("tSFA", cols=sfa_cols, dtype=sf_dt_name, layout="scale", stages=1)
        tmem_packer.alloc("tSFB", cols=sfb_cols, dtype=sf_dt_name, layout="scale", stages=1)
    tmem_res = tmem_packer.build()

    mcast_m = cluster_m // cta_group
    mcast_n = cluster_n
    channels: list[Tcgen05Channel] = []
    if is_sm103_k96:
        channels.append(Tcgen05Channel("ab", "tma_to_mma", "tma", ("mma",), ab_stages, "cluster", ab_stage_bytes, cta_group, resource="sAB", mcast_peers=(mcast_m + mcast_n - 1)))
        channels.append(Tcgen05Channel("sf", "tma_to_mma", "tma", ("mma",), sf_stages, "cluster", sf_stage_bytes, cta_group, resource="sSF", mcast_peers=(mcast_m + mcast_n - 1)))
    elif split_ab:
        channels.append(Tcgen05Channel("a", "tma_to_mma", "tma_a", ("mma",), ab_stages, "cluster", a_bytes_cta + sfa_bytes_cta, cta_group, resource="sA", mcast_peers=mcast_n))
        channels.append(Tcgen05Channel("b", "tma_to_mma", "tma_b", ("mma",), ab_stages, "cluster", b_bytes_cta + sfb_bytes_cta, cta_group, resource="sB", mcast_peers=mcast_m))
    else:
        channels.append(Tcgen05Channel("ab", "tma_to_mma", "tma", ("mma",), ab_stages, "cluster", ab_stage_bytes, cta_group, resource="sAB", mcast_peers=(mcast_m + mcast_n - 1)))
    channels.append(Tcgen05Channel("acc", "mma_to_threads", "mma", ("epilogue",), acc_stages, "cluster", 0, cta_group, resource="tAcc"))
    if use_clc:
        clc_consumers = tuple(r.name for r in roles if r.name != "scheduler")
        channels.append(Tcgen05Channel("clc", "clc_fetch", "scheduler", clc_consumers, stages=1, scope="cta", tx_bytes_per_cta=16, cta_group=cta_group, resource="clc_resp"))

    total_threads = sum(r.threads for r in roles)
    named_bars = (
        NamedBarrierSpec(1, 128, "epilogue SMEM store staging"),
        NamedBarrierSpec(2, total_threads, "TMEM allocation retrieve"),
    )

    # Build schedules for each role
    pdl_w = (SchedStep("pdl_wait", ""),) if use_pdl else ()
    pdl_l = (SchedStep("pdl_launch", ""),) if use_pdl else ()
    pro_sync = pdl_w + ((SchedStep("cluster_sync", "init"),) if cta_group == 2 else (SchedStep("named_barrier", "init"),))
    tail_sync = (SchedStep("named_barrier", "exit"),)
    post_dealloc = (SchedStep("cluster_sync", "done"),) if cta_group == 2 else ()
    clc_wait = (SchedStep("wait", "clc"), SchedStep("clc_wait_decode", "clc")) if use_clc else ()
    clc_rel = (SchedStep("release", "clc"),) if use_clc else ()

    schedules: list[RoleSchedule] = []
    # Epilogue schedule
    tma_epi_count = len(tma_epi_names)
    bcolsum_ops = [op for op in g.ops if isinstance(op, ReduceOp) and op.kind == "col_block" and op.reduce_op == "colsum"]
    fuse_tma_q_with_c = bool(
        use_tma_store and n_tma_stores == 1 and tma_quants
        and not bcolsum_ops and not use_expand_pair_tma and not use_compact_pair_tma
    )
    fuse_epi_in_fence = bool(
        use_tma_store and n_tma_stores == 1 and tma_epi_count > 0
        and all(en in g.values and g.values[en].vtype.dtype.width <= 16 for en in tma_epi_names)
        and not bcolsum_ops and not use_expand_pair_tma
    )
    if use_tma_store:
        if fuse_tma_q_with_c:
            epi_store_steps = (
                SchedStep("fence_proxy", "sC_sQ", multiplicity=epi_subtiles),
                SchedStep("tma_store_commit", "sC_sQ", multiplicity=epi_subtiles * (epi_box_split * n_tma_stores + len(tma_quants))),
            )
        else:
            epi_store_steps = (
                SchedStep("fence_proxy", "sC", multiplicity=epi_subtiles * n_tma_stores),
                SchedStep("tma_store_commit", "sC", multiplicity=epi_subtiles * epi_box_split * n_tma_stores),
            )
    elif use_expand_pair_tma:
        epi_store_steps = (
            SchedStep("fence_proxy", "sC_ep", multiplicity=epi_subtiles * len(expand_pair_stores)),
            SchedStep("tma_store_commit", "sC_ep", multiplicity=epi_subtiles * len(expand_pair_stores)),
            SchedStep("fence_proxy", "sEpiIn_ep", multiplicity=epi_subtiles * len(expand_pair_in_names)),
        )
    elif use_compact_pair_tma:
        _n_cp_pairs = max(1, epi_subtiles // 2)
        _n_cp_tma = len(compact_pair_stores) + len(compact_quants)
        epi_store_steps = (
            SchedStep("fence_proxy", "sC_cp", multiplicity=_n_cp_pairs),
            SchedStep("tma_store_commit", "sC_cp", multiplicity=_n_cp_pairs * _n_cp_tma),
        )
    else:
        epi_store_steps = ()
    if tma_quants and not fuse_tma_q_with_c:
        epi_store_steps = epi_store_steps + (
            SchedStep("fence_proxy", "sQ", multiplicity=epi_subtiles),
            SchedStep("tma_store_commit", "sQ", multiplicity=epi_subtiles * len(tma_quants)),
        )
    if tma_epi_count and not fuse_epi_in_fence:
        epi_store_steps = epi_store_steps + (
            SchedStep("fence_proxy", "sEpiIn", multiplicity=epi_subtiles * epi_box_split * tma_epi_count),
        )
    from .. import expr as _expr
    has_prepass = any(
        any(nd.op == "spread" for nd in _expr.nodes_of(body))
        for op in g.ops
        if isinstance(op, MapOp) and op.is_epilogue
        for body in op.bodies.values()
        if body is not None
    )
    tmem_load_passes = 2 if has_prepass else 1
    wait_ld_mult = (epi_subtiles * epi_box_split) if (tma_epi_count or use_expand_pair_tma) else 1
    epi_tail_wait = (
        (SchedStep("tma_store_wait", "sC", wait_group=0),)
        if (use_tma_store or use_expand_pair_tma or use_compact_pair_tma or tma_quants) else ()
    )
    schedules.append(RoleSchedule(
        role="epilogue",
        prologue=pro_sync,
        per_tile=clc_wait,
        per_k=(),
        per_tile_epilogue=(
            SchedStep("wait", "acc"),
            SchedStep("tmem_load", "acc", multiplicity=epi_subtiles * epi_box_split * tmem_load_passes),
            SchedStep("wait_tmem_ld", "acc", multiplicity=wait_ld_mult),
        ) + epi_store_steps + (
            SchedStep("release", "acc"),
        ) + clc_rel,
        tail=epi_tail_wait + tail_sync + post_dealloc + pdl_l,
    ))
    # MMA schedule (in dense BF16 & MX8 K-loop, LLVM peels k=0 + 2x-unrolls steady loop -> 3 ab releases;
    # in FP4 tile_k=256 with larger S2T scale copies, LLVM keeps a single un-unrolled loop body -> 1 ab release)
    ab_rel_mult = 1 if (is_blockscaled and a_bits == 4) else 3
    bs_cp_ab = (
        (SchedStep("tmem_copy", target="ab", dest="tSFA"), SchedStep("tmem_copy", target="ab", dest="tSFB"))
        if is_blockscaled else ()
    )
    bs_cp_split = (
        (SchedStep("tmem_copy", target="a", dest="tSFA"), SchedStep("tmem_copy", target="b", dest="tSFB"))
        if is_blockscaled else ()
    )
    if is_sm103_k96:
        # Lockstep SM103 768-K super-tile schedule (3 AB boxes, 4 SF chunks, 8 K=96 MMAs across 4 disjoint TMEM SF slots)
        mma_k = (
            # Box0 + SF0 -> S2T slot 0 -> kb 0, 1 -> release SF0
            SchedStep("wait", "ab"),
            SchedStep("wait", "sf"),
            SchedStep("tmem_copy", target="sf", dest="tSFA"),
            SchedStep("tmem_copy", target="sf", dest="tSFB"),
            SchedStep("issue_mma", sources=("ab", "sf"), dest="acc"),
            SchedStep("release", "sf"),
            # Box1 + SF1 -> S2T slot 1 -> kb 2 -> release Box0 -> kb 3 -> release SF1
            SchedStep("wait", "ab"),
            SchedStep("wait", "sf"),
            SchedStep("tmem_copy", target="sf", dest="tSFA"),
            SchedStep("tmem_copy", target="sf", dest="tSFB"),
            SchedStep("issue_mma", sources=("ab", "sf"), dest="acc"),
            SchedStep("release", "ab"),
            SchedStep("issue_mma", sources=("ab", "sf"), dest="acc"),
            SchedStep("release", "sf"),
            # SF2 -> S2T slot 2 -> kb 4 -> wait Box2 -> kb 5 -> release Box1 -> release SF2
            SchedStep("wait", "sf"),
            SchedStep("tmem_copy", target="sf", dest="tSFA"),
            SchedStep("tmem_copy", target="sf", dest="tSFB"),
            SchedStep("issue_mma", sources=("ab", "sf"), dest="acc"),
            SchedStep("wait", "ab"),
            SchedStep("issue_mma", sources=("ab", "sf"), dest="acc"),
            SchedStep("release", "ab"),
            SchedStep("release", "sf"),
            # SF3 -> S2T slot 3 -> kb 6, 7 -> release Box2 -> release SF3
            SchedStep("wait", "sf"),
            SchedStep("tmem_copy", target="sf", dest="tSFA"),
            SchedStep("tmem_copy", target="sf", dest="tSFB"),
            SchedStep("issue_mma", sources=("ab", "sf"), dest="acc"),
            SchedStep("release", "ab"),
            SchedStep("release", "sf"),
        )
    elif split_ab:
        mma_k = (
            SchedStep("wait", "a"),
            SchedStep("wait", "b"),
        ) + bs_cp_split + (
            SchedStep("issue_mma", sources=("a", "b"), dest="acc"),
            SchedStep("release", "a", multiplicity=ab_rel_mult),
            SchedStep("release", "b", multiplicity=ab_rel_mult),
        )
    else:
        mma_k = (
            SchedStep("wait", "ab"),
        ) + bs_cp_ab + (
            SchedStep("issue_mma", sources=("ab",), dest="acc"),
            SchedStep("release", "ab", multiplicity=ab_rel_mult),
        )
    schedules.append(RoleSchedule(
        role="mma",
        prologue=pro_sync + (SchedStep("tmem_alloc", "tAcc"),),
        per_tile=clc_wait + (SchedStep("acquire", "acc"),),
        per_k=mma_k,
        per_tile_epilogue=(SchedStep("commit", "acc"),) + clc_rel,
        tail=(SchedStep("tail_drain", "acc"),) + tail_sync + (SchedStep("tmem_dealloc", "tAcc"),) + post_dealloc + pdl_l,
    ))
    # Loader schedule(s)
    if is_sm103_k96:
        ab_box_steps = (
            SchedStep("acquire", "ab"),
            SchedStep("issue_tma", "ab", bytes=a_bytes_cta, operand="a"),
            SchedStep("issue_tma", "ab", bytes=b_bytes_cta, operand="b"),
            SchedStep("commit", "ab"),
        )
        sf_chunk_steps = (
            SchedStep("acquire", "sf"),
            SchedStep("issue_tma", "sf", bytes=sfa_bytes_cta, operand="a_sf"),
            SchedStep("issue_tma", "sf", bytes=sfb_bytes_cta, operand="b_sf"),
            SchedStep("commit", "sf"),
        )
        schedules.append(RoleSchedule(
            role="tma",
            prologue=pro_sync,
            per_tile=clc_wait,
            # Deadlock-free order: (AB Box0, SF0) -> (AB Box1, SF1) -> (SF2) -> (AB Box2, SF3)
            per_k=ab_box_steps + sf_chunk_steps + ab_box_steps + sf_chunk_steps + sf_chunk_steps + ab_box_steps + sf_chunk_steps,
            per_tile_epilogue=clc_rel,
            tail=(SchedStep("tail_drain", "ab"), SchedStep("tail_drain", "sf")) + tail_sync + post_dealloc + pdl_l,
        ))
    elif split_ab:
        sfa_step = (SchedStep("issue_tma", "a", bytes=sfa_bytes_cta, operand="a_sf"),) if is_blockscaled else ()
        sfb_step = (SchedStep("issue_tma", "b", bytes=sfb_bytes_cta, operand="b_sf"),) if is_blockscaled else ()
        schedules.append(RoleSchedule(
            role="tma_a",
            prologue=pro_sync,
            per_tile=clc_wait,
            per_k=(SchedStep("acquire", "a"), SchedStep("issue_tma", "a", bytes=a_bytes_cta, operand="a")) + sfa_step + (SchedStep("commit", "a"),),
            per_tile_epilogue=clc_rel,
            tail=(SchedStep("tail_drain", "a"),) + tail_sync + post_dealloc + pdl_l,
        ))
        schedules.append(RoleSchedule(
            role="tma_b",
            prologue=pro_sync,
            per_tile=clc_wait,
            per_k=(SchedStep("acquire", "b"), SchedStep("issue_tma", "b", bytes=b_bytes_cta, operand="b")) + sfb_step + (SchedStep("commit", "b"),),
            per_tile_epilogue=clc_rel,
            tail=(SchedStep("tail_drain", "b"),) + tail_sync + post_dealloc + pdl_l,
        ))
    else:
        sf_steps = (
            (
                SchedStep("issue_tma", "ab", bytes=sfa_bytes_cta, operand="a_sf"),
                SchedStep("issue_tma", "ab", bytes=sfb_bytes_cta, operand="b_sf"),
            )
            if is_blockscaled else ()
        )
        schedules.append(RoleSchedule(
            role="tma",
            prologue=pro_sync,
            per_tile=clc_wait,
            per_k=(
                SchedStep("acquire", "ab"),
                SchedStep("issue_tma", "ab", bytes=a_bytes_cta, operand="a"),
                SchedStep("issue_tma", "ab", bytes=b_bytes_cta, operand="b"),
            ) + sf_steps + (
                SchedStep("commit", "ab"),
            ),
            per_tile_epilogue=clc_rel,
            tail=(SchedStep("tail_drain", "ab"),) + tail_sync + post_dealloc + pdl_l,
        ))
    if use_clc:
        schedules.append(RoleSchedule(
            role="scheduler",
            prologue=pro_sync,
            per_tile=(SchedStep("acquire", "clc"), SchedStep("clc_try_cancel", "clc"), SchedStep("commit", "clc")),
            per_k=(),
            per_tile_epilogue=(),
            tail=tail_sync + post_dealloc + pdl_l,
        ))

    return Tcgen05Spec(
        name=g.name,
        roles=tuple(roles),
        tmem_residents=tmem_res,
        channels=tuple(channels),
        named_barriers=named_bars,
        schedules=tuple(schedules),
        operand_provenance=(("a", "static"), ("b", "static")),
        smem_bytes=smem_bytes,
        smem_cap=smem_cap,
        tmem_cols=tmem_cols,
        target=plan["target"],
        cta_group=cta_group,
        cluster_shape=(cluster_m, cluster_n, 1),
        use_clc=use_clc,
        use_pdl=use_pdl,
        allocator_role="mma",
        meta=(("split_ab", split_ab), ("sm103_k96", True), ("sf_stages", sf_stages)) if is_sm103_k96 else (("split_ab", split_ab),),
    )


def build_tcgen05_chain_spec(prog, plan) -> Tcgen05Spec:
    """Build declarative ``Tcgen05Spec`` for stateless two-product FA4 pathfinder.

    Models both Step 1 (``q_tiles_per_cta = 1``, 256 TMEM cols) and Step 2 (``q_tiles_per_cta = 2``,
    512 TMEM cols, FA4 two-query-tile ping-pong overlap):
    - Roles: ``epilogue`` (4 warps: S->P elementwise + O epilogue), ``mma`` (1 warp: MMA1 Q@K.T + MMA2 P@V),
      ``tma`` (1 warp: Q/K/V TMA loads).
    - TMEM: ``S`` FP32 ``[qi*128 .. qi*128+128)``; ``P`` BF16 (``OperandSource.TMEM``) reuses upper half
      ``[qi*128+64 .. qi*128+128)`` strictly after ``wait_tmem_ld(S)``; ``O`` FP32 ``[q_tiles*128+qi*128 ..)``.
    - Channels: ``q``, ``k``, ``v`` (``tma_to_mma``), ``s`` (``mma_to_threads``), ``p`` (``threads_to_mma``
      with mandatory ``wait_tmem_st``), ``o`` (``mma_to_threads`` with mandatory ``wait_tmem_ld``).
    """
    q_tiles = int(plan.get("tcgen05.q_tiles_per_cta", 1))
    kv_stages = int(plan.get("tcgen05.kv_stages", 2))
    epi_stages = int(plan.get("tcgen05.epi_stages", 2))
    tmem_cols = int(plan.get("tcgen05.tmem_cols", 256 * q_tiles))
    smem_cap = int(plan.get("smem_capacity", 232448))

    tile_bytes = 128 * 128 * 2  # 32 KiB per 128x128 BF16 tile (Q, K, or V)
    epi_bytes = 128 * 32 * 2 * epi_stages  # 16 KiB for 2 stages
    smem_bytes = tile_bytes * (q_tiles + 2 * kv_stages) + epi_bytes + 4096

    roles = (
        Tcgen05Role("epilogue", warps=4, regs=0, cta_scope="all", kind="epilogue"),
        Tcgen05Role("mma", warps=1, regs=0, cta_scope="leader", kind="mma"),
        Tcgen05Role("tma", warps=1, regs=0, cta_scope="leader", kind="load"),
    )

    tmem_res_list: list[TmemResident] = []
    channels_list: list[Tcgen05Channel] = [
        Tcgen05Channel("k", "tma_to_mma", "tma", ("mma",), kv_stages, "cta", tile_bytes, 1, resource="sK"),
        Tcgen05Channel("v", "tma_to_mma", "tma", ("mma",), kv_stages, "cta", tile_bytes, 1, resource="sV"),
    ]
    for qi in range(q_tiles):
        s_off = qi * 128
        o_off = q_tiles * 128 + qi * 128
        tmem_res_list.extend([
            TmemResident(f"tS{qi}", col_start=s_off, cols=128, dtype="f32", layout="acc", stages=1, alias_group=f"sp{qi}"),
            TmemResident(f"tP{qi}", col_start=s_off + 64, cols=64, dtype="bf16", layout="operand_a", stages=1, alias_group=f"sp{qi}"),
            TmemResident(f"tO{qi}", col_start=o_off, cols=128, dtype="f32", layout="acc", stages=1),
        ])
        channels_list.extend([
            Tcgen05Channel(f"q{qi}", "tma_to_mma", "tma", ("mma",), 1, "cta", tile_bytes, 1, resource=f"sQ{qi}"),
            Tcgen05Channel(f"s{qi}", "mma_to_threads", "mma", ("epilogue",), 1, "cta", 0, 1, resource=f"tS{qi}"),
            Tcgen05Channel(f"p{qi}", "threads_to_mma", "epilogue", ("mma",), 1, "cta", 0, 1, resource=f"tP{qi}"),
            Tcgen05Channel(f"o{qi}", "mma_to_threads", "mma", ("epilogue",), 1, "cta", 0, 1, resource=f"tO{qi}"),
        ])

    named_bars = (
        NamedBarrierSpec(1, 128, "epilogue SMEM store staging"),
        NamedBarrierSpec(2, 192, "TMEM allocation retrieve"),
    )
    pro_sync = (SchedStep("named_barrier", "init"),)
    tail_sync = (SchedStep("named_barrier", "exit"),)

    # TMA loader schedule: load Q0(, Q1) once per CTA tile, then K & V per S block
    tma_per_tile = tuple(
        st for qi in range(q_tiles)
        for st in (SchedStep("acquire", f"q{qi}"), SchedStep("issue_tma", f"q{qi}", bytes=tile_bytes, operand="q"), SchedStep("commit", f"q{qi}"))
    )
    tma_per_k = (
        SchedStep("acquire", "k"),
        SchedStep("issue_tma", "k", bytes=tile_bytes, operand="k"),
        SchedStep("commit", "k"),
        SchedStep("acquire", "v"),
        SchedStep("issue_tma", "v", bytes=tile_bytes, operand="v"),
        SchedStep("commit", "v"),
    )
    tma_tail = (
        tuple(SchedStep("tail_drain", f"q{qi}") for qi in range(q_tiles))
        + (SchedStep("tail_drain", "k"), SchedStep("tail_drain", "v"))
        + tail_sync
    )

    # MMA warp schedule: acquire O0(, O1) & wait Q0(, Q1); per S block issue MMA1(q0..qN, k -> s0..sN) then MMA2(p0..pN, v -> o0..oN); release Q & commit O
    mma_per_tile = tuple(
        st for qi in range(q_tiles)
        for st in (SchedStep("wait", f"q{qi}"), SchedStep("acquire", f"o{qi}"))
    )
    mma_per_k_list: list[SchedStep] = [SchedStep("wait", "k")]
    for qi in range(q_tiles):
        mma_per_k_list.extend([
            SchedStep("acquire", f"s{qi}"),
            SchedStep("issue_mma", sources=(f"q{qi}", "k"), dest=f"s{qi}"),
            SchedStep("commit", f"s{qi}"),
        ])
    mma_per_k_list.append(SchedStep("release", "k"))
    mma_per_k_list.append(SchedStep("wait", "v"))
    for qi in range(q_tiles):
        mma_per_k_list.extend([
            SchedStep("wait", f"p{qi}"),
            SchedStep("issue_mma", sources=(f"p{qi}", "v"), dest=f"o{qi}"),
            SchedStep("release", f"p{qi}"),
        ])
    mma_per_k_list.append(SchedStep("release", "v"))
    mma_per_tile_epi = tuple(
        st for qi in range(q_tiles)
        for st in (SchedStep("release", f"q{qi}"), SchedStep("commit", f"o{qi}"))
    )
    mma_tail = (
        tuple(SchedStep("tail_drain", f"s{qi}") for qi in range(q_tiles))
        + tuple(SchedStep("tail_drain", f"o{qi}") for qi in range(q_tiles))
        + tail_sync
        + (SchedStep("tmem_dealloc", "tS0"),)
    )

    # Epilogue/elementwise 4-warp schedule: per S block transform S_qi -> relu -> BF16 -> P_qi; per tile epilogue store O_qi
    epi_per_k_list: list[SchedStep] = []
    for qi in range(q_tiles):
        epi_per_k_list.extend([
            SchedStep("wait", f"s{qi}"),
            SchedStep("tmem_load", f"s{qi}"),
            SchedStep("wait_tmem_ld", f"s{qi}"),
            SchedStep("release", f"s{qi}"),
            SchedStep("acquire", f"p{qi}"),
            SchedStep("tmem_store", f"p{qi}"),
            SchedStep("wait_tmem_st", f"p{qi}"),
            SchedStep("commit", f"p{qi}"),
        ])
    epi_per_tile_epi_list: list[SchedStep] = []
    for qi in range(q_tiles):
        epi_per_tile_epi_list.extend([
            SchedStep("wait", f"o{qi}"),
            SchedStep("tmem_load", f"o{qi}"),
            SchedStep("wait_tmem_ld", f"o{qi}"),
            SchedStep("fence_proxy", "sO"),
            SchedStep("tma_store_commit", "sO"),
            SchedStep("release", f"o{qi}"),
        ])
    epi_tail = (
        tuple(SchedStep("tail_drain", f"p{qi}") for qi in range(q_tiles))
        + (SchedStep("tma_store_wait", "sO", wait_group=0),)
        + tail_sync
    )

    schedules = (
        RoleSchedule("epilogue", pro_sync, (), tuple(epi_per_k_list), tuple(epi_per_tile_epi_list), epi_tail),
        RoleSchedule("mma", pro_sync + (SchedStep("tmem_alloc", "tS0"),), mma_per_tile, tuple(mma_per_k_list), mma_per_tile_epi, mma_tail),
        RoleSchedule("tma", pro_sync, tma_per_tile, tma_per_k, (), tma_tail),
    )

    return Tcgen05Spec(
        name=prog.name,
        roles=roles,
        tmem_residents=tuple(tmem_res_list),
        channels=tuple(channels_list),
        named_barriers=named_bars,
        schedules=schedules,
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
        meta=(("chain", True), ("q_tiles_per_cta", q_tiles)),
    )


def build_desk_gemm_spec(
    prog,
    plan,
    *,
    ch_name: str | None = None,
    tma_tx_bytes: int | None = None,
    stage_bytes: int | None = None,
    extra_smem_bytes: int = 0,
    named_barriers: tuple[NamedBarrierSpec, ...] = (),
) -> Tcgen05Spec:
    """Build the unified ``Tcgen05Spec`` for an SM120 desk GEMM plan (ping-pong or cooperative, static or CLC)."""
    name = _spec_prog_name(prog, "gemm")
    if ch_name is None:
        fields_iter = plan.fields if hasattr(plan, "fields") else plan.items()
        ch_name = next((k.split(".", 1)[1] for k, _ in fields_iter if k.startswith("stages.")), "SmemAB")

    groups = int(plan["warps.groups"])
    gw = int(plan["warps.compute"]) // groups
    load_w = int(plan["warps.load"])
    pad_w = int(plan["warps.padding"])
    mma_regs = int(plan["regs.compute"])
    load_regs = int(plan["regs.load"])
    clc = (plan["tile_schedule"] == "clc")
    stages = int(plan[f"stages.{ch_name}"])

    raw_smem = plan["smem_bytes"]
    plan_smem = int(raw_smem[0] if isinstance(raw_smem, (tuple, list)) else raw_smem)
    plan_tx = plan.get(f"tma_bytes.{ch_name}")
    if stage_bytes is None:
        stage_bytes = int(plan_tx) if plan_tx is not None else max(16, plan_smem // max(1, stages))
    if tma_tx_bytes is None:
        tma_tx_bytes = int(plan_tx) if plan_tx is not None else int(stage_bytes)

    roles_list: list[Tcgen05Role] = []
    off = 0
    for g in range(groups):
        roles_list.append(
            Tcgen05Role(f"math_{g}", "consumer", warps=gw, regs=mma_regs, cta_scope="all", warp_offset=off)
        )
        off += gw
    roles_list.append(
        Tcgen05Role("load", "load", warps=load_w, regs=load_regs, cta_scope="all", warp_offset=off)
    )
    off += load_w
    has_pad = False
    if clc:
        roles_list.append(
            Tcgen05Role("sched", "scheduler", warps=1, regs=load_regs, cta_scope="leader", warp_offset=off)
        )
        off += 1
        if pad_w > 1:
            roles_list.append(
                Tcgen05Role("pad", "padding", warps=pad_w - 1, regs=load_regs, cta_scope="all", warp_offset=off)
            )
            off += pad_w - 1
            has_pad = True
    elif pad_w > 0:
        roles_list.append(
            Tcgen05Role("pad", "padding", warps=pad_w, regs=load_regs, cta_scope="all", warp_offset=off)
        )
        off += pad_w
        has_pad = True

    math_names = tuple(f"math_{g}" for g in range(groups))
    channels: list[Tcgen05Channel] = [
        Tcgen05Channel(
            name=ch_name,
            kind="tma_to_threads",
            producer_role="load",
            consumer_roles=math_names,
            stages=stages,
            scope="cta",
            tx_bytes_per_cta=int(tma_tx_bytes),
            cta_group=1,
            resource="sAB",
            stage_bytes=int(stage_bytes),
            consumer_granularity="warp",
        ),
    ]
    if clc:
        ring_stages = int(plan["tile_schedule.ring"])
        channels.append(
            Tcgen05Channel(
                name="tile_ring",
                kind="tile_ring",
                producer_role="sched",
                consumer_roles=("load",) + math_names,
                stages=ring_stages,
                scope="cta",
                tx_bytes_per_cta=0,
                cta_group=1,
                resource="sTileRing",
                stage_bytes=16,
            )
        )

    order_bars = (groups * 2) if groups == 2 else 0
    pdl_on = bool(plan.get("pdl"))
    pdl_load = pdl_on and (plan.get("pdl.release") == "load")
    rf_val = plan["recipe.release_fence"]
    has_full_fence = (rf_val is True)

    pro_init = (SchedStep("named_barrier", "init"),)
    pdl_w = (SchedStep("pdl_wait", ""),) if pdl_on else ()
    clc_wait = (
        (
            SchedStep("wait", "tile_ring"),
            SchedStep("clc_wait_decode", "tile_ring"),
            SchedStep("release", "tile_ring"),
        )
        if clc
        else ()
    )

    schedules: list[RoleSchedule] = []
    math_k = (
        (SchedStep("wait", ch_name),)
        + ((SchedStep("fence_proxy", ch_name),) if has_full_fence else ())
        + (SchedStep("release", ch_name),)
    )
    math_tail = (SchedStep("pdl_launch", ""),) if (pdl_on and not pdl_load) else ()
    for mn in math_names:
        schedules.append(
            RoleSchedule(
                role=mn,
                prologue=pro_init + pdl_w,
                per_tile=clc_wait,
                per_k=math_k,
                per_tile_epilogue=(),
                tail=math_tail,
            )
        )

    load_tail = (SchedStep("tail_drain", ch_name),) + ((SchedStep("pdl_launch", ""),) if pdl_load else ())
    schedules.append(
        RoleSchedule(
            role="load",
            prologue=pro_init + pdl_w,
            per_tile=clc_wait,
            per_k=(
                SchedStep("acquire", ch_name),
                SchedStep("issue_tma", ch_name, bytes=int(tma_tx_bytes), operand="ab"),
                SchedStep("commit", ch_name),
            ),
            per_tile_epilogue=(),
            tail=load_tail,
        )
    )
    if clc:
        schedules.append(
            RoleSchedule(
                role="sched",
                prologue=pro_init + pdl_w,
                per_tile=(
                    SchedStep("acquire", "tile_ring"),
                    SchedStep("clc_try_cancel", "tile_ring"),
                    SchedStep("commit", "tile_ring"),
                ),
                per_k=(),
                per_tile_epilogue=(),
                tail=(SchedStep("tail_drain", "tile_ring"),),
            )
        )
    if has_pad:
        schedules.append(
            RoleSchedule(
                role="pad",
                prologue=pro_init,
                per_tile=(),
                per_k=(),
                per_tile_epilogue=(),
                tail=(),
            )
        )

    ch_smem = sum(c.stages * c.stage_bytes + c.bar_count * 8 for c in channels) + order_bars * 8
    smem_bytes = max(plan_smem, ch_smem + int(extra_smem_bytes))
    target = str(plan["target"])
    smem_cap = int(plan["smem_capacity"])
    return Tcgen05Spec(
        name=name,
        roles=tuple(roles_list),
        tmem_residents=(),
        channels=tuple(channels),
        named_barriers=named_barriers,
        schedules=tuple(schedules),
        operand_provenance=(("ab", "static"),),
        smem_bytes=smem_bytes,
        smem_cap=smem_cap,
        smem_capacity=smem_cap,
        tmem_cols=0,
        target=target,
        cta_group=1,
        cluster_shape=(1, 1, 1),
        use_clc=clc,
        use_pdl=pdl_on,
        pdl_enabled=pdl_on,
        order_bars=order_bars,
        family="gemm",
        meta=(("groups", groups), ("clc", clc), ("pdl", pdl_on)),
    )


def build_warpspeed_spec(
    prog,
    plan,
    *,
    name: str | None = None,
    consumer_warps: int | None = None,
    stages: int | None = None,
    tile_bytes: int | None = None,
    producer_regs: int = 0,
    consumer_regs: int = 0,
    use_pdl: bool | None = None,
    extra_smem_bytes: int | None = None,
    target: str | None = None,
    smem_capacity: int | None = None,
) -> Tcgen05Spec:
    """Build the unified ``Tcgen05Spec`` for a 1-D TMA bulk streaming WarpSpeed kernel."""
    spec_name = name if name is not None else _spec_prog_name(prog, "warpspeed")
    elem_bytes = 4
    vals = getattr(prog, "values", None)
    if isinstance(vals, dict):
        for gv in vals.values():
            vt = getattr(gv, "vtype", None)
            dt = getattr(vt, "dtype", None)
            if dt is not None and getattr(dt, "width", 0) >= 8 and getattr(gv, "role", "") != "scalar_in":
                elem_bytes = dt.width // 8
                break

    if consumer_warps is None:
        consumer_warps = max(1, int(plan.get("scan.threads", 256)) // 32)
    if stages is None:
        stages = int(plan.get("scan.ws_stages", 2))
    if tile_bytes is None:
        items = int(plan.get("scan.items", 16))
        tile_bytes = consumer_warps * 32 * items * elem_bytes
    if use_pdl is None:
        use_pdl = bool(plan.get("scan.pdl", False))
    if extra_smem_bytes is None:
        extra_smem_bytes = (consumer_warps + 16) * elem_bytes + 512
    if target is None:
        target = str(plan.get("target", "sm_120a"))
    tgt = TARGETS.get(target)
    if smem_capacity is None:
        smem_capacity = int(plan.get("smem_capacity", tgt.smem_capacity if tgt is not None else 101376))

    use_reg_split = (producer_regs > 0 and consumer_regs > 0 and (consumer_warps % 4) == 0)
    prod_warps = 4 if use_reg_split else 1
    roles = (
        Tcgen05Role(
            "compute", "consumer", warps=consumer_warps,
            regs=consumer_regs if use_reg_split else 0, cta_scope="all", warp_offset=0,
        ),
        Tcgen05Role(
            "load", "load", warps=prod_warps,
            regs=producer_regs if use_reg_split else 0, cta_scope="all", warp_offset=consumer_warps,
        ),
    )
    ch = Tcgen05Channel(
        name="stream_in",
        kind="tma_to_threads",
        producer_role="load",
        consumer_roles=("compute",),
        stages=stages,
        scope="cta",
        tx_bytes_per_cta=int(tile_bytes),
        cta_group=1,
        resource="sRing",
        stage_bytes=int(tile_bytes),
        consumer_granularity="thread",
    )
    nb = (NamedBarrierSpec(barrier_id=1, threads=consumer_warps * 32, purpose="compute_sync"),)

    pdl_w = (SchedStep("pdl_wait", ""),) if use_pdl else ()
    pdl_l = (SchedStep("pdl_launch", ""),) if use_pdl else ()
    pro_init = pdl_w + (SchedStep("named_barrier", "init"),)
    schedules = (
        RoleSchedule(
            role="compute",
            prologue=pro_init,
            per_tile=(),
            per_k=(
                SchedStep("wait", "stream_in"),
                SchedStep("fence_proxy", "stream_in"),
                SchedStep("release", "stream_in"),
                SchedStep("named_barrier", "compute_sync"),
            ),
            per_tile_epilogue=(),
            tail=pdl_l,
        ),
        RoleSchedule(
            role="load",
            prologue=pro_init,
            per_tile=(),
            per_k=(
                SchedStep("acquire", "stream_in"),
                SchedStep("issue_tma", "stream_in", bytes=int(tile_bytes), operand="x"),
                SchedStep("commit", "stream_in"),
            ),
            per_tile_epilogue=(),
            tail=(SchedStep("tail_drain", "stream_in"),),
        ),
    )
    smem_bytes = stages * int(tile_bytes) + ch.bar_count * 8 + int(extra_smem_bytes)
    return Tcgen05Spec(
        name=spec_name,
        roles=roles,
        tmem_residents=(),
        channels=(ch,),
        named_barriers=nb,
        schedules=schedules,
        operand_provenance=(("x", "static"),),
        smem_bytes=smem_bytes,
        smem_cap=int(smem_capacity),
        smem_capacity=int(smem_capacity),
        tmem_cols=0,
        target=target,
        cta_group=1,
        cluster_shape=(1, 1, 1),
        use_clc=False,
        use_pdl=bool(use_pdl),
        pdl_enabled=bool(use_pdl),
        family="warpspeed_1d",
        meta=(("stages", stages), ("tile_bytes", int(tile_bytes))),
    )


def build_grouped_gemm_spec(prog, plan) -> Tcgen05Spec:
    """Build the unified ``Tcgen05Spec`` for SM120 multi-stage async ``grouped_gemm``."""
    name = _spec_prog_name(prog, "grouped_gemm")
    bM, bN, bK = tuple(int(x) for x in plan["grouped_gemm.tile_mnk"])
    mx8 = (plan["grouped_gemm.precision"] == "mxfp8")
    stages = int(plan["grouped_gemm.stages"])
    threads = int(plan["grouped_gemm.threads"])
    warps = max(1, threads // 32)
    elem_bytes = 1 if mx8 else 2
    stage_bytes = (bM * bK + bN * bK) * elem_bytes + (1024 if mx8 else 0)
    max_groups = int(plan["grouped_gemm.max_groups"])
    extra_smem = (max_groups + 1) * 4 * (2 if plan["grouped_gemm.mode"] in ("var_m", "var_m_nn") else 1)
    use_pdl = bool(plan.get("grouped_gemm.pdl", False))

    target = str(plan.get("target", "sm_120a"))
    tgt = TARGETS.get(target)
    smem_cap = int(plan.get("smem_capacity", tgt.smem_capacity if tgt is not None else 101376))

    roles = (
        Tcgen05Role("compute", "consumer", warps=warps, regs=0, cta_scope="all", warp_offset=0),
    )
    ch = Tcgen05Channel(
        name="ab_async_ring",
        kind="async_ring",
        producer_role="compute",
        consumer_roles=("compute",),
        stages=stages,
        scope="cta",
        tx_bytes_per_cta=0,
        cta_group=1,
        resource="sAB",
        stage_bytes=stage_bytes,
    )
    pdl_w = (SchedStep("pdl_wait", ""),) if use_pdl else ()
    pdl_l = (SchedStep("pdl_launch", ""),) if use_pdl else ()
    schedules = (
        RoleSchedule(
            role="compute",
            prologue=pdl_w,
            per_tile=(),
            per_k=(
                SchedStep("acquire", "ab_async_ring"),
                SchedStep("commit", "ab_async_ring"),
                SchedStep("wait", "ab_async_ring"),
                SchedStep("named_barrier", "stage"),
                SchedStep("release", "ab_async_ring"),
            ),
            per_tile_epilogue=(),
            tail=(SchedStep("tail_drain", "ab_async_ring"),) + pdl_l,
        ),
    )
    smem_bytes = stages * stage_bytes + ch.bar_count * 8 + extra_smem
    return Tcgen05Spec(
        name=name,
        roles=roles,
        tmem_residents=(),
        channels=(ch,),
        named_barriers=(),
        schedules=schedules,
        smem_bytes=smem_bytes,
        smem_cap=smem_cap,
        smem_capacity=smem_cap,
        tmem_cols=0,
        target=target,
        cta_group=1,
        cluster_shape=(1, 1, 1),
        use_clc=False,
        use_pdl=use_pdl,
        pdl_enabled=use_pdl,
        family="grouped_gemm",
        meta=(("tile_mnk", (bM, bN, bK)), ("mx8", mx8), ("stages", stages)),
    )


def build_tcgen05_grouped_spec(prog, plan) -> Tcgen05Spec:
    """Build the unified ``Tcgen05Spec`` for SM100/SM103 ``tcgen05`` grouped GEMMs (v2 TMA)."""
    from .tcgen05_grouped import build_tcgen05_grouped_spec as _build_tcgen05_grouped_spec

    return _build_tcgen05_grouped_spec(prog, plan)
