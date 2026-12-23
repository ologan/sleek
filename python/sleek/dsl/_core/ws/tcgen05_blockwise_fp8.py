# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarative ``Tcgen05Spec`` builder for SM100/SM103 2-CTA ``tcgen05`` DeepSeek FP8 Blockwise GEMM.

Models the warp-specialized 2-CTA (``cta_group=2``, ``cluster=(2, 1, 1)``) schedule for DeepSeek-V3/R1
``1x128`` x ``128x128`` FP8 E4M3FN blockwise GEMM (both dense and ragged MoE grouped):

  - Tile geometry: ``BM_CL=256`` (``128`` rows/CTA), ``BN=128`` (``64`` cols/CTA for B), ``BK=128`` (1 exact 128B swizzle strip).
  - Roles (8 warps = 256 threads):
      * ``epilogue`` (warps 0..3, 128 thr, ``regs=232``, ``cta_scope="all"``): drains per-K-block ``128x128``
        TMEM inner accumulators, applies FP32 ``scale_a[row, kb] * scale_b[nb, kb]`` promotion into
        register-resident ``acc_outer[128]``, stages via ``sC`` and writes final BF16/FP32 output.
      * ``mma`` (warp 4, 32 thr, ``regs=40``, ``cta_scope="leader"``): cooperatively allocates 512 TMEM cols
        (``acc_stages x 128``), runs 4x ``tcgen05.mma.cta_group::2.kind::f8f6f4`` (``K=32`` each -> ``K=128``)
        per K-block, and multicast-commits ``ab_empty`` and ``acc_full``.
      * ``tma`` (warp 5, 32 thr, ``regs=40``, ``cta_scope="all"``): issues 2-D ``A`` (``128x128`` = 16 KiB) and
        2-D/3-D ``B`` (``64x128`` = 8 KiB) ``cp.async.bulk.tensor.*.cta_group::2`` loads into a 6-stage SMEM
        ring (144 KiB), completing on leader CTA's ``ab_full`` mbarrier (48 KiB cluster tx bytes).
      * ``padding`` (warps 6..7, 64 thr, ``regs=40``, ``cta_scope="all"``): idle register-donor warps.

Strictly standard-library Python: zero ``cutlass``, ``torch``, or ``numpy`` imports.
"""
from __future__ import annotations

from ..base import TARGETS, EmitError
from .spec import (
    TCGEN05_VALID_TMEM_COLS,
    NamedBarrierSpec,
    RoleSchedule,
    SchedStep,
    Tcgen05Channel,
    Tcgen05Role,
    Tcgen05Spec,
    TmemPacker,
)

BLOCKWISE_BM_CL = 256
BLOCKWISE_CTA_BM = 128
BLOCKWISE_BN = 128
BLOCKWISE_CTA_BN = 64
BLOCKWISE_BK = 128
BLOCKWISE_A_BYTES = BLOCKWISE_CTA_BM * BLOCKWISE_BK  # 16,384 B (16 KiB / CTA)
BLOCKWISE_B_BYTES = BLOCKWISE_CTA_BN * BLOCKWISE_BK  #  8,192 B ( 8 KiB / CTA)
BLOCKWISE_STAGE_BYTES = BLOCKWISE_A_BYTES + BLOCKWISE_B_BYTES  # 24,576 B (24 KiB / CTA)
BLOCKWISE_CLUSTER_TX_BYTES = BLOCKWISE_STAGE_BYTES * 2  # 49,152 B (48 KiB / 2-CTA cluster)
BLOCKWISE_EPI_SC_BYTES = 128 * 72 * 2  # 18,432 B (zero-bank-conflict epilogue staging)
BLOCKWISE_DEFAULT_STAGES = 6
BLOCKWISE_DEFAULT_ACC_STAGES = 4
BLOCKWISE_MAX_EXPERTS = 512

__all__ = [
    "BLOCKWISE_A_BYTES",
    "BLOCKWISE_BK",
    "BLOCKWISE_BM_CL",
    "BLOCKWISE_BN",
    "BLOCKWISE_B_BYTES",
    "BLOCKWISE_CLUSTER_TX_BYTES",
    "BLOCKWISE_CTA_BM",
    "BLOCKWISE_CTA_BN",
    "BLOCKWISE_DEFAULT_ACC_STAGES",
    "BLOCKWISE_DEFAULT_STAGES",
    "BLOCKWISE_EPI_SC_BYTES",
    "BLOCKWISE_MAX_EXPERTS",
    "BLOCKWISE_STAGE_BYTES",
    "build_tcgen05_blockwise_fp8_spec",
]


def build_tcgen05_blockwise_fp8_spec(
    *,
    grouped: bool = False,
    stages: int = BLOCKWISE_DEFAULT_STAGES,
    acc_stages: int = BLOCKWISE_DEFAULT_ACC_STAGES,
    target: str = "sm_100f",
    rubin_aux_tmem_cols: int = 0,
) -> Tcgen05Spec:
    """Build the declarative 2-CTA ``Tcgen05Spec`` for DeepSeek ``1x128`` x ``128x128`` FP8 Blockwise GEMM."""
    st = int(stages)
    ast = int(acc_stages)
    aux_cols = int(rubin_aux_tmem_cols)
    tgt_str = str(target)
    if not tgt_str.startswith(("sm_100", "sm_103", "sm_107")):
        raise EmitError(
            "E-TARGET",
            f"build_tcgen05_blockwise_fp8_spec requires sm_100*/sm_103*/sm_107*, got {tgt_str!r}",
            None,
            "target sm_100f, sm_103f, or sm_107f",
        )
    if st < 2 or st > 8:
        raise ValueError(f"build_tcgen05_blockwise_fp8_spec: stages must be in 2..8, got {st}")
    if ast not in (1, 2, 4):
        raise ValueError(f"build_tcgen05_blockwise_fp8_spec: acc_stages must be in (1, 2, 4), got {ast}")
    if aux_cols < 0:
        raise ValueError(f"build_tcgen05_blockwise_fp8_spec: rubin_aux_tmem_cols must be >= 0, got {aux_cols}")
    if aux_cols > 0:
        if not tgt_str.startswith("sm_107"):
            raise EmitError(
                "E-WS",
                f"build_tcgen05_blockwise_fp8_spec: rubin_aux_tmem_cols={aux_cols} requires sm_107*, got {tgt_str!r}",
                None,
                "set rubin_aux_tmem_cols=0 or target sm_107f/sm_107a",
            )
        if aux_cols not in TCGEN05_VALID_TMEM_COLS:
            raise EmitError(
                "E-WS",
                f"build_tcgen05_blockwise_fp8_spec: rubin_aux_tmem_cols={aux_cols} must be in {sorted(TCGEN05_VALID_TMEM_COLS)}",
                None,
                "choose rubin_aux_tmem_cols=64 (or 32)",
            )

    tgt = TARGETS.get(tgt_str)
    smem_cap = max(tgt.smem_capacity, tgt.max_cluster_smem_cap) if tgt is not None else 232448
    tmem_limit = tgt.tmem_cols if tgt is not None and tgt.tmem_cols > 0 else 512

    packer = TmemPacker(limit=tmem_limit)
    packer.alloc("tAcc", cols=BLOCKWISE_BN, dtype="f32", layout="acc", stages=ast)
    if aux_cols > 0:
        packer.alloc("tRubinAux", cols=aux_cols, dtype="f32", layout="scale", stages=1)
    tmem_res = packer.build()
    tmem_cols = packer.rounded_alloc_cols()

    roles = (
        Tcgen05Role("epilogue", "epilogue", warps=4, regs=232, cta_scope="all", warp_offset=0),
        Tcgen05Role("mma", "mma", warps=1, regs=40, cta_scope="leader", warp_offset=4),
        Tcgen05Role("tma", "load", warps=1, regs=40, cta_scope="all", warp_offset=5),
        Tcgen05Role("padding", "padding", warps=2, regs=40, cta_scope="all", warp_offset=6),
    )

    channels = (
        Tcgen05Channel(
            name="ab",
            kind="tma_to_mma",
            producer_role="tma",
            consumer_roles=("mma",),
            stages=st,
            scope="cluster",
            tx_bytes_per_cta=BLOCKWISE_STAGE_BYTES,
            cta_group=2,
            resource="sAB",
            stage_bytes=BLOCKWISE_STAGE_BYTES,
        ),
        Tcgen05Channel(
            name="acc",
            kind="mma_to_threads",
            producer_role="mma",
            consumer_roles=("epilogue",),
            stages=ast,
            scope="cluster",
            tx_bytes_per_cta=0,
            cta_group=2,
            resource="tAcc",
        ),
    )

    named_bars = (
        NamedBarrierSpec(barrier_id=1, threads=128, purpose="epilogue sC coalesced store staging"),
        NamedBarrierSpec(barrier_id=2, threads=256, purpose="TMEM allocation pointer broadcast"),
    )

    pro_sync = (SchedStep("cluster_sync", "init"),)
    tail_sync = (
        SchedStep("cluster_sync", "pre_dealloc"),
        SchedStep("cluster_sync", "done"),
    )

    epi_sched = RoleSchedule(
        role="epilogue",
        prologue=pro_sync,
        per_tile=(),
        per_k=(
            SchedStep("wait", "acc"),
            SchedStep("tmem_load", "acc", multiplicity=4),
            SchedStep("wait_tmem_ld", "acc", multiplicity=1),
            SchedStep("release", "acc"),
        ),
        per_tile_epilogue=(SchedStep("named_barrier", "epi_sc"),),
        tail=tail_sync,
    )
    mma_alloc_steps = (SchedStep("tmem_alloc", "tAcc"),)
    mma_dealloc_steps = (SchedStep("tmem_dealloc", "tAcc"),)
    mma_sched = RoleSchedule(
        role="mma",
        prologue=pro_sync + mma_alloc_steps,
        per_tile=(),
        per_k=(
            SchedStep("acquire", "acc"),
            SchedStep("wait", "ab"),
            SchedStep("issue_mma", sources=("ab",), dest="acc", multiplicity=4),
            SchedStep("release", "ab"),
            SchedStep("commit", "acc"),
        ),
        per_tile_epilogue=(),
        tail=(
            SchedStep("tail_drain", "acc"),
            SchedStep("cluster_sync", "pre_dealloc"),
            *mma_dealloc_steps,
            SchedStep("cluster_sync", "done"),
        ),
    )
    tma_sched = RoleSchedule(
        role="tma",
        prologue=pro_sync,
        per_tile=(),
        per_k=(
            SchedStep("acquire", "ab"),
            SchedStep("issue_tma", target="ab", bytes=BLOCKWISE_A_BYTES, operand="a"),
            SchedStep("issue_tma", target="ab", bytes=BLOCKWISE_B_BYTES, operand="b"),
            SchedStep("commit", "ab"),
        ),
        per_tile_epilogue=(),
        tail=(SchedStep("tail_drain", "ab"),) + tail_sync,
    )
    pad_sched = RoleSchedule(
        role="padding",
        prologue=pro_sync,
        per_tile=(),
        per_k=(),
        per_tile_epilogue=(),
        tail=tail_sync,
    )

    # Header (1024 B dense; 6144 B grouped for sOff[513] + sTileOff[513], both 1024 B aligned)
    # + stages * 24 KiB + 18 KiB epilogue sC staging buffer.
    header_bytes = 6144 if grouped else 1024
    smem_bytes = header_bytes + st * BLOCKWISE_STAGE_BYTES + BLOCKWISE_EPI_SC_BYTES
    if smem_bytes > smem_cap:
        raise EmitError(
            "E-WS",
            f"build_tcgen05_blockwise_fp8_spec: stages={st} requires {smem_bytes} B SMEM > {smem_cap} B on {tgt_str}",
            None,
            "reduce stages or target sm_107f/sm_107a",
        )

    mode = "grouped" if grouped else "dense"
    meta_items: list[tuple[str, object]] = [
        ("tile_mnk", (BLOCKWISE_BM_CL, BLOCKWISE_BN, BLOCKWISE_BK)),
        ("cta_group", 2),
        ("precision", "fp8_e4m3fn_blockwise"),
        ("grouped", bool(grouped)),
        ("stages", st),
        ("acc_stages", ast),
    ]
    if aux_cols > 0:
        meta_items.append(("rubin_aux_tmem_cols", aux_cols))
    return Tcgen05Spec(
        name=f"tcgen05_blockwise_fp8_{mode}",
        roles=roles,
        tmem_residents=tmem_res,
        channels=channels,
        named_barriers=named_bars,
        schedules=(epi_sched, mma_sched, tma_sched, pad_sched),
        operand_provenance=(("ab", "static"),),
        smem_bytes=smem_bytes,
        smem_cap=smem_cap,
        smem_capacity=smem_cap,
        tmem_cols=tmem_cols,
        target=tgt_str,
        cta_group=2,
        cluster_shape=(2, 1, 1),
        use_clc=False,
        use_pdl=False,
        pdl_enabled=False,
        allocator_role="mma",
        extra_tma_stores_per_tile=0,
        family="grouped_gemm" if grouped else "gemm",
        meta=tuple(meta_items),
    )
