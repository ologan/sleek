# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarative SM100/SM103 ``tcgen05`` 5-MMA KV-outer causal GQA attention backward
schedule & resource specification (Layer 4).

Builds a ``Tcgen05Spec`` (using the unified model and Peled POR explicit-state BFS
verifier in ``ws/``) for the 16-warp ``setmaxnreg`` engine:
  - **Stage A (1-CTA ``128x128``)** for ``D=64`` (``split_P_dS=True``) and ``D=128``
    (``split_P_dS=False``), ``cta_group=1``, ``cluster=(1, 1, 1)``.
  - **Stage B (2-CTA ``256x128``)** for ``D=128``, ``cta_group=2``, ``cluster=(2, 1, 1)``,
    with warp-14 ``relay`` peer ``sdS_xchg`` cluster bulk copy and ``tDQ[64..128)`` aliasing
    upper ``tST``.

Technique attribution (clean-room Sleek IR & POR model):
  Warp specialization (16 warps with ``dq_reduce`` + dual ``compute`` WGs + ``mma/tma/relay/empty``
  WG3), 512/512 TMEM column packing, upper-128 KiB SMEM placement of ``sLSE``/``sdPsum``/``sdQaccum``,
  hardware TMA bulk ``dQ`` reduction, and 2-CTA ``sdS_xchg`` peer relay are clean-room Sleek
  implementations inspired by FlashAttention-4 SM100 backward techniques.

Pure Python standard library only (Layer 4; zero upward imports).
"""
from __future__ import annotations

from typing import Any

from ..base import TARGETS, EmitError
from . import (
    NamedBarrierSpec,
    RoleSchedule,
    SchedStep,
    Tcgen05Channel,
    Tcgen05Role,
    Tcgen05Spec,
    TmemResident,
)

ATTN_BWD_VALID_HEAD_DIMS: frozenset[int] = frozenset({64, 128, 256})
ATTN_BWD_VALID_CTA_GROUPS: frozenset[int] = frozenset({1, 2})
ATTN_BWD_TMEM_COLS: int = 512
ATTN_BWD_TMEM_USED_COLS: int = 512
ATTN_BWD_THREADS: int = 512
ATTN_BWD_DEFAULT_Q_STAGES: int = 2
ATTN_BWD_UPPER_SMEM_FLOOR: int = 130048
ATTN_BWD_NONDET_CONTRACT: str = "attn_bwd_nondet_dq"
ATTN_BWD_FAST_EXP2_CONTRACT: str = "attn_bwd_fast_exp2"
ATTN_BWD_DQ_FP16_CONTRACT: str = "attn_bwd_dq_fp16"
ATTN_BWD_FIXED_SHIFT_CONTRACT: str = "attn_bwd_fixed_shift"
ATTN_BWD_VALID_FAST_EXP2_MODES: tuple[str, ...] = ("none", "checkerboard", "split25")


def attn_bwd_tile_shape(
    head_dim: int,
    *,
    cta_group: int = 1,
) -> tuple[int, int, int]:
    """Return ``(BM_KV_CLUSTER, BN_Q, BD)`` tile geometry for ``head_dim`` in ``{64, 128, 256}``.

    - 1-CTA ``D=64``:  ``(128, 128, 64)``
    - 1-CTA ``D=128``: ``(128, 128, 128)``
    - 2-CTA ``D=128``: ``(256, 128, 128)`` (128 KV rows per CTA across 2-CTA cluster)
    - 1-CTA ``D=256``: ``(128, 64, 256)``
    """
    d = int(head_dim)
    cg = int(cta_group)
    if d not in ATTN_BWD_VALID_HEAD_DIMS:
        raise EmitError(
            "E-SHAPE",
            f"tcgen05 attention backward supports head_dim in {{64, 128, 256}}, got {head_dim}",
            None,
            "use head_dim=64, head_dim=128, or head_dim=256",
        )
    if cg not in ATTN_BWD_VALID_CTA_GROUPS:
        raise EmitError(
            "E-WS",
            f"tcgen05 attention backward supports cta_group in {{1, 2}}, got {cta_group}",
            None,
            "use cta_group=1 or cta_group=2",
        )
    if cg == 2:
        if d != 128:
            raise EmitError(
                "E-SHAPE",
                f"tcgen05 2-CTA attention backward requires head_dim=128, got {d}",
                None,
                "use cta_group=1 for head_dim=64/256 or head_dim=128 for cta_group=2",
            )
        return (256, 128, 128)
    if d == 256:
        return (128, 64, 256)
    return (128, 128, d)


def attn_bwd_reg_budget(
    *,
    cta_group: int,
    nondet_dq: bool,
    head_dim: int = 128,
    has_score_mod: bool = False,
    has_score_bias: bool = False,
    persistent: bool = False,
) -> tuple[int, int, int, int]:
    """Return ``(regs_dq_reduce, regs_compute_0, regs_compute_1, regs_wg3_active)``.

    Warpgroup upper-bound sum equals 65,536 exactly (``128 * (dq + c0 + c1 + wg3) == 65,536``);
    the emitted kernel further releases unused WG3 warps (warp 15, plus warp 14 in 1-CTA) to
    24 registers (``0x18``), leaving 2,560–5,120 registers of CTAPOOL headroom.
    """
    cg = int(cta_group)
    d = int(head_dim)
    _ = nondet_dq
    if d == 256:
        # Exact 65,536-reg CTAPOOL for 1-CTA D=256 (128-float register dK accumulators in compute_0/1):
        # 32 + 224 + 224 + 32 = 512 (65,536 regs exact; dq_reduce & wg3 fit in 32 R-regs + UR-regs with 0 B spills,
        # giving compute_0/1 224 regs for 0 B spills across all AttentionVariant combinations!).
        return (32, 224, 224, 32)
    if has_score_bias:
        # Exact 65,536-reg CTAPOOL (88+184+184+56=512): 64-bit score_bias / d_score_bias pointer
        # arithmetic in compute_0/1 requires 184 regs to compile with 0 B local stack spills.
        return (88, 184, 184, 56)
    if persistent and d == 128 and cg == 1:
        # Exact 65,536-reg CTAPOOL (80+176+176+80=512): persistent outer-loop state in 1-CTA D=128
        # compute_0/1 needs 176 regs for 0 B local stack spills on sm_100f and sm_103f.
        return (80, 176, 176, 80)
    if has_score_mod:
        # Exact 65,536-reg CTAPOOL (128+144+144+96=512): keeps dq_reduce at default 128 regs and
        # wg3 at 96 regs while giving compute_0/1 144 regs so softcap/ALiBi/score_mod/mask_mod/
        # head_bias compile with 0 B local stack spills under ptxas 13.5+.
        return (128, 144, 144, 96)
    if cg == 2 or d == 128:
        return (136, 136, 136, 104)
    return (136, 144, 144, 88)


def attn_bwd_default_stages(head_dim: int, *, cta_group: int = 1) -> tuple[int, int]:
    """Return default ``(q_stages, do_stages)`` fitting within the SM100 232,448 B SMEM cap."""
    cg = int(cta_group)
    d = int(head_dim)
    if cg == 2 or d == 256:
        return (1, 1)
    if d == 64:
        # 1-CTA D=64 fits Q_stages=2, dO_stages=2 (128 KiB lower MMA -> 0 B upper pad!)
        return (2, 2)
    return (2, 1)


def attn_bwd_smem_layout_bytes(
    head_dim: int,
    q_stages: int | None = None,
    *,
    cta_group: int = 1,
) -> dict[str, int]:
    """Return exact SMEM byte breakdown including lower-MMA offset and upper-half offset."""
    bm_cl, bn_q, bd = attn_bwd_tile_shape(head_dim, cta_group=cta_group)
    cg = int(cta_group)
    def_qs, def_dos = attn_bwd_default_stages(bd, cta_group=cg)
    qs = def_qs if q_stages is None else int(q_stages)
    if qs < 1:
        raise EmitError(
            "E-SMEM",
            f"tcgen05 attention backward q_stages must be >= 1, got {q_stages}",
            None,
            "use q_stages in [1, 3]",
        )

    bm_cta = bm_cl // cg
    if cg == 2:
        # 2-CTA D=128: sK(32K) + sV(32K) + sKt(32K) + qs*sQ(16K) + sQt(16K) + sDO(16K) + sDOt(16K)
        # + sDS(32K) + sdS_xchg(16K) = 208 KiB (at qs=1), plus 2 KiB stats + 2x8 KiB sdQaccum (16 KiB)
        # + <=1 KiB mbarriers = 227 KiB (232,448 B exact fit!).
        do_stages = 1
        kv_tile = bm_cta * bd * 2            # 32,768 B (sK or sV)
        kt_tile = (bd // 2) * bm_cl * 2      # 32,768 B (sKt: 64 D x 256 KV)
        q_half = (bn_q // 2) * bd * 2        # 16,384 B (sQ / sDO per CTA)
        qt_half = (bd // 2) * bn_q * 2       # 16,384 B (sQt / sDOt per CTA)
        ds_tile = (bn_q // 2) * bm_cl * 2    # 32,768 B (sDS: 64 Q x 256 KV)
        ds_xchg = (bn_q // 2) * bm_cta * 2   # 16,384 B (sdS_xchg: 64 Q x 128 KV peer buffer)
        lower_mma = 2 * kv_tile + kt_tile + qs * q_half + qt_half + do_stages * q_half + qt_half + ds_tile + ds_xchg
        upper_pad_bytes = 0
        dq_stage_bytes = 128 * 16 * 4        # 8,192 B per stage (2 stages = 16 KiB; 4 chunks/step!)
        dq_stages = 2
        mbar_and_meta = 1024                 # actual mbarriers + tmem_buf = 324 B (< 512 B aligned)
    else:
        # 1-CTA D=64 (do_stages=2, 2x32 KiB sdQaccum -> 196 KiB) or D=128 (do_stages=1, 2x8 KiB sdQaccum -> 212 KiB)
        do_stages = def_dos
        kv_tile = bm_cta * bd * 2            # 16 KiB (D=64) or 32 KiB (D=128)
        q_tile = bn_q * bd * 2               # 16 KiB (D=64) or 32 KiB (D=128)
        ds_tile = bm_cta * bn_q * 2          # 32 KiB (128 x 128 BF16)
        raw_lower = 2 * kv_tile + qs * q_tile + do_stages * q_tile + ds_tile
        # Keep sLSE/sdPsum/sdQaccum strictly in upper 128 KiB SMEM half (> 130,048 B)
        upper_pad_bytes = max(0, 131072 - raw_lower)
        lower_mma = raw_lower + upper_pad_bytes
        if bd == 64:
            # Full-tile 32 KiB double-buffered sdQaccum (4x8 KiB chunks/stage x 2 stages = 64 KiB):
            # 1 bulk reduce + 2 BAR.SYNC per step instead of 4 reduces + 8 BAR.SYNC!
            dq_stage_bytes = 128 * 64 * 4    # 32,768 B per stage (2 stages = 64 KiB)
            dq_stages = 2
        elif bd == 256:
            # 1-CTA D=256 (BN_Q=64): 2 stages x (64 x 16) FP32 = 8 KiB upper-SMEM sdQaccum
            dq_stage_bytes = 64 * 16 * 4     # 4,096 B per stage (2 stages = 8 KiB)
            dq_stages = 2
        else:
            dq_stage_bytes = 128 * 16 * 4    # 8,192 B per stage (2 stages = 16 KiB)
            dq_stages = 2
        mbar_and_meta = 2048                 # mbarriers + tmem_buf + 128B alignments

    stats_bytes = 2 * 2 * bn_q * 4           # sLSE[2] (1 KiB) + sdPsum[2] (1 KiB) = 2,048 B
    dq_accum_bytes = dq_stages * dq_stage_bytes
    upper_bytes = stats_bytes + dq_accum_bytes
    total = lower_mma + upper_bytes + mbar_and_meta
    return {
        "lower_mma_bytes": lower_mma,
        "upper_pad_bytes": upper_pad_bytes,
        "upper_stats_offset": lower_mma,
        "upper_bytes": upper_bytes,
        "mbar_and_meta_bytes": mbar_and_meta,
        "total_bytes": total,
        "q_stages": qs,
        "do_stages": do_stages,
        "dq_stage_bytes": dq_stage_bytes,
        "dq_stages": dq_stages,
    }


def attn_bwd_smem_bytes(
    head_dim: int,
    q_stages: int | None = None,
    *,
    cta_group: int = 1,
) -> int:
    """Compute exact per-CTA shared memory usage (bytes) for the 5-MMA backward kernel."""
    return attn_bwd_smem_layout_bytes(
        head_dim,
        q_stages,
        cta_group=cta_group,
    )["total_bytes"]


def build_tcgen05_attn_bwd_spec(
    *,
    head_dim: int,
    cta_group: int = 1,
    q_stages: int | None = None,
    nondet_dq: bool = False,
    target: str = "sm_100f",
    name: str | None = None,
    smem_cap: int | None = None,
    has_score_mod: bool = False,
    has_score_bias: bool = False,
    persistent: bool = False,
) -> Tcgen05Spec:
    """Build the declarative ``Tcgen05Spec`` for 5-MMA KV-outer ``tcgen05`` causal GQA backward.

    Builds the 16-warp ``setmaxnreg`` specification for Stage A (1-CTA ``128x128``, ``D=64`` &
    ``D=128``) or Stage B (2-CTA ``256x128``, ``D=128``) with full 512/512 TMEM column maps,
    upper-SMEM stats/``sdQaccum`` placement, and uncapped Peled-POR verification.
    """
    bm_cl, bn_q, bd = attn_bwd_tile_shape(head_dim, cta_group=cta_group)
    cg = int(cta_group)
    def_qs, _ = attn_bwd_default_stages(bd, cta_group=cg)
    qs = def_qs if q_stages is None else int(q_stages)
    if qs < 1 or qs > 4:
        raise EmitError(
            "E-WS",
            f"tcgen05 attention backward q_stages={qs} outside legal range [1, 4]",
            None,
            "use q_stages in [1, 3]",
        )

    tgt = TARGETS.get(target)
    eff_smem_cap = (
        int(smem_cap)
        if smem_cap is not None
        else (tgt.smem_capacity if tgt is not None else 232448)
    )

    layout_info = attn_bwd_smem_layout_bytes(bd, qs, cta_group=cg)
    smem_bytes = layout_info["total_bytes"]
    do_stages = layout_info["do_stages"]
    upper_off = layout_info["upper_stats_offset"]
    if upper_off <= ATTN_BWD_UPPER_SMEM_FLOOR:
        raise EmitError(
            "E-SMEM",
            f"sLSE/sdPsum/sdQaccum offset {upper_off} B must be placed in upper 128 KiB SMEM (> {ATTN_BWD_UPPER_SMEM_FLOOR} B)",
            None,
            "place MMA operand buffers ahead of sLSE/sdPsum/sdQaccum",
        )

    split_p_ds = (cg == 1 and bd == 64)
    is_2cta = (cg == 2)
    is_d256 = (bd == 256)
    scope = "cluster" if is_2cta else "cta"
    cluster_shape = (2, 1, 1) if is_2cta else (1, 1, 1)
    spec_name = name or (
        f"attn_bwd_tc_gqa_d{bd}_{cg}cta" + ("_nondet" if nondet_dq else "_det")
    )

    regs_dq, regs_c0, regs_c1, regs_wg3 = attn_bwd_reg_budget(
        head_dim=bd,
        cta_group=cg,
        nondet_dq=nondet_dq,
        has_score_mod=has_score_mod,
        has_score_bias=has_score_bias,
        persistent=persistent,
    )

    # 16 warps (512 threads), exact 65,536-register CTAPOOL split across 4 warpgroups:
    #   WG0 (w0..3)  : dq_reduce (TMA bulk reduce-add + SPT det semaphore)
    #   WG1 (w4..7)  : compute_0 (cols q=0..63)
    #   WG2 (w8..11) : compute_1 (cols q=64..127)
    #   WG3 (w12..15): mma (w12), tma (w13), relay (w14), empty (w15) — uniform regs
    roles = (
        Tcgen05Role("dq_reduce", "epilogue", warps=4, regs=regs_dq, cta_scope="all", warp_offset=0),
        Tcgen05Role("compute_0", "epilogue", warps=4, regs=regs_c0, cta_scope="all", warp_offset=4),
        Tcgen05Role("compute_1", "epilogue", warps=4, regs=regs_c1, cta_scope="all", warp_offset=8),
        Tcgen05Role("mma", "mma", warps=1, regs=regs_wg3, cta_scope="leader", warp_offset=12),
        Tcgen05Role("tma", "load", warps=1, regs=regs_wg3, cta_scope="all", warp_offset=13),
        Tcgen05Role("relay", "producer" if is_2cta else "padding", warps=1, regs=regs_wg3, cta_scope="all", warp_offset=14),
        Tcgen05Role("empty", "padding", warps=1, regs=regs_wg3, cta_scope="all", warp_offset=15),
    )

    named_bars = (
        NamedBarrierSpec(1, 256, "compute_0 + compute_1 TMEM alias sync and sDS store sync"),
        NamedBarrierSpec(2, 512, "TMEM allocation retrieve"),
        NamedBarrierSpec(3, 128, "dq_reduce sdQaccum R->S staging before TMA bulk reduce"),
    )

    # Exact 512/512 TMEM column maps with explicit sub-residents for compute_0 & compute_1
    if is_d256:
        # 1-CTA D=256 (128x64x256): tST/tPT[0..64) + tDPT/tDST[64..128) aliased with tDQ[0..128),
        # persistent tDV[128..384) (128x256), per-step scratch tDK_step[384..512) (128x128).
        tmem_res = (
            TmemResident("tST", col_start=0, cols=64, dtype="f32", layout="acc", stages=1, alias_group="st_dpt_dq"),
            TmemResident("tPT", col_start=0, cols=32, dtype="bf16", layout="operand_a", stages=1, alias_group="st_dpt_dq"),
            TmemResident("tPT0", col_start=0, cols=16, dtype="bf16", layout="operand_a", stages=1, alias_group="st_dpt_dq"),
            TmemResident("tPT1", col_start=16, cols=16, dtype="bf16", layout="operand_a", stages=1, alias_group="st_dpt_dq"),
            TmemResident("tDPT", col_start=64, cols=64, dtype="f32", layout="acc", stages=1, alias_group="st_dpt_dq"),
            TmemResident("tDST", col_start=64, cols=32, dtype="bf16", layout="operand_a", stages=1, alias_group="st_dpt_dq"),
            TmemResident("tDST0", col_start=64, cols=16, dtype="bf16", layout="operand_a", stages=1, alias_group="st_dpt_dq"),
            TmemResident("tDST1", col_start=80, cols=16, dtype="bf16", layout="operand_a", stages=1, alias_group="st_dpt_dq"),
            TmemResident("tDQ", col_start=0, cols=128, dtype="f32", layout="acc", stages=1, alias_group="st_dpt_dq"),
            TmemResident("tDV", col_start=128, cols=256, dtype="f32", layout="acc", stages=1),
            TmemResident("tDK_step", col_start=384, cols=128, dtype="f32", layout="acc", stages=1),
        )
    elif split_p_ds:
        # 1-CTA D=64 (128x128): tST[0..128), tDV[128..192), tDPT/tDQ[192..320), tDK[320..384),
        # dedicated tPT[384..448) (tPT0[384..416), tPT1[416..448)), dedicated tDST[448..512) (tDST0[448..480), tDST1[480..512))
        tmem_res = (
            TmemResident("tST", col_start=0, cols=128, dtype="f32", layout="acc", stages=1),
            TmemResident("tDV", col_start=128, cols=64, dtype="f32", layout="acc", stages=1),
            TmemResident("tDPT", col_start=192, cols=128, dtype="f32", layout="acc", stages=1, alias_group="dpt_dq"),
            TmemResident("tDQ", col_start=192, cols=64, dtype="f32", layout="acc", stages=1, alias_group="dpt_dq"),
            TmemResident("tDK", col_start=320, cols=64, dtype="f32", layout="acc", stages=1),
            TmemResident("tPT", col_start=384, cols=64, dtype="bf16", layout="operand_a", stages=1, alias_group="pt_split"),
            TmemResident("tPT0", col_start=384, cols=32, dtype="bf16", layout="operand_a", stages=1, alias_group="pt_split"),
            TmemResident("tPT1", col_start=416, cols=32, dtype="bf16", layout="operand_a", stages=1, alias_group="pt_split"),
            TmemResident("tDST", col_start=448, cols=64, dtype="bf16", layout="operand_a", stages=1, alias_group="dst_split"),
            TmemResident("tDST0", col_start=448, cols=32, dtype="bf16", layout="operand_a", stages=1, alias_group="dst_split"),
            TmemResident("tDST1", col_start=480, cols=32, dtype="bf16", layout="operand_a", stages=1, alias_group="dst_split"),
        )
    elif not is_2cta:
        # 1-CTA D=128 (128x128): tST/tPT[0..128), tDV[128..256), tDPT/tDST/tDQ[256..384), tDK[384..512)
        tmem_res = (
            TmemResident("tST", col_start=0, cols=128, dtype="f32", layout="acc", stages=1, alias_group="st_pt"),
            TmemResident("tPT", col_start=0, cols=64, dtype="bf16", layout="operand_a", stages=1, alias_group="st_pt"),
            TmemResident("tPT0", col_start=0, cols=32, dtype="bf16", layout="operand_a", stages=1, alias_group="st_pt"),
            TmemResident("tPT1", col_start=32, cols=32, dtype="bf16", layout="operand_a", stages=1, alias_group="st_pt"),
            TmemResident("tDV", col_start=128, cols=128, dtype="f32", layout="acc", stages=1),
            TmemResident("tDPT", col_start=256, cols=128, dtype="f32", layout="acc", stages=1, alias_group="dpt_dst_dq"),
            TmemResident("tDST", col_start=256, cols=64, dtype="bf16", layout="operand_a", stages=1, alias_group="dpt_dst_dq"),
            TmemResident("tDST0", col_start=256, cols=32, dtype="bf16", layout="operand_a", stages=1, alias_group="dpt_dst_dq"),
            TmemResident("tDST1", col_start=288, cols=32, dtype="bf16", layout="operand_a", stages=1, alias_group="dpt_dst_dq"),
            TmemResident("tDQ", col_start=256, cols=128, dtype="f32", layout="acc", stages=1, alias_group="dpt_dst_dq"),
            TmemResident("tDK", col_start=384, cols=128, dtype="f32", layout="acc", stages=1),
        )
    else:
        # 2-CTA D=128 (256x128 cluster): tST/tPT[0..128) with tDQ[64..128) aliased over upper tST,
        # tDV[128..256), tDPT/tDST[256..384), tDK[384..512)
        tmem_res = (
            TmemResident("tST", col_start=0, cols=128, dtype="f32", layout="acc", stages=1, alias_group="st_pt_dq"),
            TmemResident("tPT", col_start=0, cols=64, dtype="bf16", layout="operand_a", stages=1, alias_group="st_pt_dq"),
            TmemResident("tPT0", col_start=0, cols=32, dtype="bf16", layout="operand_a", stages=1, alias_group="st_pt_dq"),
            TmemResident("tPT1", col_start=32, cols=32, dtype="bf16", layout="operand_a", stages=1, alias_group="st_pt_dq"),
            TmemResident("tDQ", col_start=64, cols=64, dtype="f32", layout="acc", stages=1, alias_group="st_pt_dq"),
            TmemResident("tDV", col_start=128, cols=128, dtype="f32", layout="acc", stages=1),
            TmemResident("tDPT", col_start=256, cols=128, dtype="f32", layout="acc", stages=1, alias_group="dpt_dst"),
            TmemResident("tDST", col_start=256, cols=64, dtype="bf16", layout="operand_a", stages=1, alias_group="dpt_dst"),
            TmemResident("tDST0", col_start=256, cols=32, dtype="bf16", layout="operand_a", stages=1, alias_group="dpt_dst"),
            TmemResident("tDST1", col_start=288, cols=32, dtype="bf16", layout="operand_a", stages=1, alias_group="dpt_dst"),
            TmemResident("tDK", col_start=384, cols=128, dtype="f32", layout="acc", stages=1),
        )

    bm_cta = bm_cl // cg
    kv_bytes = bm_cta * bd * 2
    q_bytes = (bn_q // cg) * bd * 2
    lse_bytes = bn_q * 4                     # sLSE (512 B)
    dpsum_bytes = bn_q * 4                   # sdPsum (512 B)
    ds_bytes = (bn_q // cg) * bm_cl * 2      # 32,768 B per CTA

    if is_d256:
        # 1-CTA D=256: sK folded into q(0), sV folded into do(0), async warp-13 stats,
        # per-step tDK_step scratch (dk0 -> compute_0, dk1 -> compute_1), 2-half tDQ_chunk -> dq_reduce.
        chans = [
            Tcgen05Channel("q", "tma_to_mma", "tma", ("mma",), qs, "cta", q_bytes, 1, resource="sQ"),
            Tcgen05Channel("do", "tma_to_mma", "tma", ("mma",), do_stages, "cta", q_bytes, 1, resource="sDO"),
            Tcgen05Channel("lse", "threads_to_threads", "tma", ("compute_0", "compute_1"), 2, "cta", 0, 1, resource="sLSE"),
            Tcgen05Channel("dpsum", "threads_to_threads", "tma", ("compute_0", "compute_1"), 2, "cta", 0, 1, resource="sdPsum"),
            Tcgen05Channel("st", "mma_to_threads", "mma", ("compute_0", "compute_1"), 1, "cta", 0, 1, resource="tST"),
            Tcgen05Channel("dpt", "mma_to_threads", "mma", ("compute_0", "compute_1"), 1, "cta", 0, 1, resource="tDPT"),
            Tcgen05Channel("pt0", "threads_to_mma", "compute_0", ("mma",), 1, "cta", 0, 1, resource="tPT0"),
            Tcgen05Channel("pt1", "threads_to_mma", "compute_1", ("mma",), 1, "cta", 0, 1, resource="tPT1"),
            Tcgen05Channel("dst0", "threads_to_mma", "compute_0", ("mma",), 1, "cta", 0, 1, resource="tDST0"),
            Tcgen05Channel("dst1", "threads_to_mma", "compute_1", ("mma",), 1, "cta", 0, 1, resource="tDST1"),
            Tcgen05Channel("ds0", "threads_to_mma", "compute_0", ("mma",), 1, "cta", 0, 1, resource="sDS0", stage_bytes=ds_bytes // 2),
            Tcgen05Channel("ds1", "threads_to_mma", "compute_1", ("mma",), 1, "cta", 0, 1, resource="sDS1", stage_bytes=ds_bytes // 2),
            Tcgen05Channel("dk0", "mma_to_threads", "mma", ("compute_0",), 1, "cta", 0, 1, resource="tDK_step"),
            Tcgen05Channel("dk1", "mma_to_threads", "mma", ("compute_1",), 1, "cta", 0, 1, resource="tDK_step"),
            Tcgen05Channel("dq", "mma_to_threads", "mma", ("dq_reduce",), 1, "cta", 0, 1, resource="tDQ"),
            Tcgen05Channel("dv", "mma_to_threads", "mma", ("compute_0", "compute_1"), 1, "cta", 0, 1, resource="tDV"),
        ]
    elif is_2cta:
        kt_bytes = (bd // 2) * bm_cl * 2     # 32,768 B
        qt_bytes = (bd // 2) * bn_q * 2      # 16,384 B
        # v2.4 2-CTA folded TMA pipes: sK folded into q(0), sV+sDOt folded into do, sKt folded into qt(0)
        chans: list[Tcgen05Channel] = [
            Tcgen05Channel("q", "tma_to_mma", "tma", ("mma",), qs, "cluster", q_bytes, 2, resource="sQ"),
            Tcgen05Channel("do", "tma_to_mma", "tma", ("mma",), do_stages, "cluster", q_bytes + qt_bytes, 2, resource="sDO"),
            Tcgen05Channel("qt", "tma_to_mma", "tma", ("mma",), 1, "cluster", qt_bytes, 2, resource="sQt"),
            Tcgen05Channel("lse", "tma_to_threads", "tma", ("compute_0", "compute_1"), 2, "cta", lse_bytes, 1, resource="sLSE"),
            Tcgen05Channel("dpsum", "tma_to_threads", "tma", ("compute_0", "compute_1"), 2, "cta", dpsum_bytes, 1, resource="sdPsum"),
            Tcgen05Channel("st", "mma_to_threads", "mma", ("compute_0", "compute_1"), 1, "cluster", 0, 2, resource="tST"),
            Tcgen05Channel("dpt", "mma_to_threads", "mma", ("compute_0", "compute_1"), 1, "cluster", 0, 2, resource="tDPT"),
            Tcgen05Channel("pt0", "threads_to_mma", "compute_0", ("mma",), 1, "cluster", 0, 2, resource="tPT0"),
            Tcgen05Channel("pt1", "threads_to_mma", "compute_1", ("mma",), 1, "cluster", 0, 2, resource="tPT1"),
            Tcgen05Channel("dst0", "threads_to_mma", "compute_0", ("mma",), 1, "cluster", 0, 2, resource="tDST0"),
            Tcgen05Channel("dst1", "threads_to_mma", "compute_1", ("mma",), 1, "cluster", 0, 2, resource="tDST1"),
            Tcgen05Channel("ds", "threads_to_mma", "compute_0", ("mma",), 1, "cluster", 0, 2, resource="sDS", stage_bytes=ds_bytes),
            Tcgen05Channel("ds1", "threads_to_mma", "compute_1", ("mma",), 1, "cluster", 0, 2, resource="sDS1", stage_bytes=ds_bytes // 2),
            Tcgen05Channel("ds_rx", "threads_to_threads", "compute_0", ("relay",), 1, "cta", 0, 1, resource="sdS_xchg"),
            Tcgen05Channel("ds_cl", "threads_to_mma", "relay", ("mma",), 1, "cluster", 0, 2, resource="sDS_cl"),
            Tcgen05Channel("dq", "mma_to_threads", "mma", ("dq_reduce",), 1, "cluster", 0, 2, resource="tDQ"),
            Tcgen05Channel("dv", "mma_to_threads", "mma", ("compute_0", "compute_1"), 1, "cluster", 0, 2, resource="tDV"),
            Tcgen05Channel("dk", "mma_to_threads", "mma", ("compute_0", "compute_1"), 1, "cluster", 0, 2, resource="tDK"),
        ]
    else:
        # v2.4 1-CTA folded TMA pipes: sK folded into q(0), sV folded into do(0), split lse/dpsum
        chans = [
            Tcgen05Channel("q", "tma_to_mma", "tma", ("mma",), qs, "cta", q_bytes, 1, resource="sQ"),
            Tcgen05Channel("do", "tma_to_mma", "tma", ("mma",), do_stages, "cta", q_bytes, 1, resource="sDO"),
            Tcgen05Channel("lse", "tma_to_threads", "tma", ("compute_0", "compute_1"), 2, "cta", lse_bytes, 1, resource="sLSE"),
            Tcgen05Channel("dpsum", "tma_to_threads", "tma", ("compute_0", "compute_1"), 2, "cta", dpsum_bytes, 1, resource="sdPsum"),
            Tcgen05Channel("st", "mma_to_threads", "mma", ("compute_0", "compute_1"), 1, "cta", 0, 1, resource="tST"),
            Tcgen05Channel("dpt", "mma_to_threads", "mma", ("compute_0", "compute_1"), 1, "cta", 0, 1, resource="tDPT"),
            Tcgen05Channel("pt0", "threads_to_mma", "compute_0", ("mma",), 1, "cta", 0, 1, resource="tPT0"),
            Tcgen05Channel("pt1", "threads_to_mma", "compute_1", ("mma",), 1, "cta", 0, 1, resource="tPT1"),
            Tcgen05Channel("dst0", "threads_to_mma", "compute_0", ("mma",), 1, "cta", 0, 1, resource="tDST0"),
            Tcgen05Channel("dst1", "threads_to_mma", "compute_1", ("mma",), 1, "cta", 0, 1, resource="tDST1"),
            Tcgen05Channel("ds0", "threads_to_mma", "compute_0", ("mma",), 1, "cta", 0, 1, resource="sDS0", stage_bytes=ds_bytes // 2),
            Tcgen05Channel("ds1", "threads_to_mma", "compute_1", ("mma",), 1, "cta", 0, 1, resource="sDS1", stage_bytes=ds_bytes // 2),
            Tcgen05Channel("dq", "mma_to_threads", "mma", ("dq_reduce",), 1, "cta", 0, 1, resource="tDQ"),
            Tcgen05Channel("dv", "mma_to_threads", "mma", ("compute_0", "compute_1"), 1, "cta", 0, 1, resource="tDV"),
            Tcgen05Channel("dk", "mma_to_threads", "mma", ("compute_0", "compute_1"), 1, "cta", 0, 1, resource="tDK"),
        ]

    pro_sync = (SchedStep("cluster_sync", "init"),) if is_2cta else (SchedStep("named_barrier", "init"),)
    tail_sync = (SchedStep("named_barrier", "exit"),)
    post_dealloc = (SchedStep("cluster_sync", "done"),) if is_2cta else ()

    # ---- Role 4: TMA loader (warp 13)
    if is_2cta:
        qt_bytes = (bd // 2) * bn_q * 2
        tma_per_tile: list[SchedStep] = []
        tma_per_k: list[SchedStep] = [
            SchedStep("acquire", "q"), SchedStep("issue_tma", "q", bytes=q_bytes, operand="q"), SchedStep("commit", "q"),
            SchedStep("acquire", "lse"), SchedStep("issue_tma", "lse", bytes=lse_bytes, operand="lse"), SchedStep("commit", "lse"),
            SchedStep("acquire", "do"), SchedStep("issue_tma", "do", bytes=q_bytes + qt_bytes, operand="do"), SchedStep("commit", "do"),
            SchedStep("acquire", "dpsum"), SchedStep("issue_tma", "dpsum", bytes=dpsum_bytes, operand="dpsum"), SchedStep("commit", "dpsum"),
            SchedStep("acquire", "qt"), SchedStep("issue_tma", "qt", bytes=qt_bytes, operand="qt"), SchedStep("commit", "qt"),
        ]
        tma_tail: list[SchedStep] = [
            SchedStep("tail_drain", "q"), SchedStep("tail_drain", "lse"),
            SchedStep("tail_drain", "do"), SchedStep("tail_drain", "dpsum"),
            SchedStep("tail_drain", "qt"),
        ]
    elif is_d256:
        tma_per_tile = []
        tma_per_k = [
            SchedStep("acquire", "q"), SchedStep("issue_tma", "q", bytes=q_bytes, operand="q"), SchedStep("commit", "q"),
            SchedStep("acquire", "lse"), SchedStep("commit", "lse"),
            SchedStep("acquire", "do"), SchedStep("issue_tma", "do", bytes=q_bytes, operand="do"), SchedStep("commit", "do"),
            SchedStep("acquire", "dpsum"), SchedStep("commit", "dpsum"),
        ]
        tma_tail = [
            SchedStep("tail_drain", "q"), SchedStep("tail_drain", "lse"),
            SchedStep("tail_drain", "do"), SchedStep("tail_drain", "dpsum"),
        ]
    else:
        tma_per_tile = []
        tma_per_k = [
            SchedStep("acquire", "q"), SchedStep("issue_tma", "q", bytes=q_bytes, operand="q"), SchedStep("commit", "q"),
            SchedStep("acquire", "lse"), SchedStep("issue_tma", "lse", bytes=lse_bytes, operand="lse"), SchedStep("commit", "lse"),
            SchedStep("acquire", "do"), SchedStep("issue_tma", "do", bytes=q_bytes, operand="do"), SchedStep("commit", "do"),
            SchedStep("acquire", "dpsum"), SchedStep("issue_tma", "dpsum", bytes=dpsum_bytes, operand="dpsum"), SchedStep("commit", "dpsum"),
        ]
        tma_tail = [
            SchedStep("tail_drain", "q"), SchedStep("tail_drain", "lse"),
            SchedStep("tail_drain", "do"), SchedStep("tail_drain", "dpsum"),
        ]
    tma_sched = RoleSchedule(
        role="tma",
        prologue=pro_sync,
        per_tile=tuple(tma_per_tile),
        per_k=tuple(tma_per_k),
        tail=tuple(tma_tail) + tail_sync + post_dealloc,
    )

    # ---- Role 3: MMA warp (warp 12, leader CTA only in 2-CTA)
    if is_d256:
        mma_per_tile: list[SchedStep] = [SchedStep("acquire", "dv")]
        mma_tile_epi: list[SchedStep] = [SchedStep("commit", "dv")]
        mma_per_k: tuple[SchedStep, ...] = (
            SchedStep("wait", "q"),
            SchedStep("acquire", "st"),
            SchedStep("issue_mma", sources=("q",), dest="st"),
            SchedStep("commit", "st"),
            SchedStep("wait", "do"),
            SchedStep("acquire", "dpt"),
            SchedStep("issue_mma", sources=("do",), dest="dpt"),
            SchedStep("commit", "dpt"),
            SchedStep("wait", "pt0"),
            SchedStep("wait", "pt1"),
            SchedStep("issue_mma", sources=("pt0", "pt1", "do"), dest="dv", multiplicity=2),
            SchedStep("release", "pt0"),
            SchedStep("release", "pt1"),
            SchedStep("release", "do"),
            SchedStep("wait", "dst0"),
            SchedStep("wait", "dst1"),
            SchedStep("acquire", "dk0"),
            SchedStep("issue_mma", sources=("dst0", "dst1", "q"), dest="dk0"),
            SchedStep("commit", "dk0"),
            SchedStep("tail_drain", "dk0"),
            SchedStep("acquire", "dk1"),
            SchedStep("issue_mma", sources=("dst0", "dst1", "q"), dest="dk1"),
            SchedStep("commit", "dk1"),
            SchedStep("release", "dst0"),
            SchedStep("release", "dst1"),
            SchedStep("release", "q"),
            SchedStep("wait", "ds0"),
            SchedStep("wait", "ds1"),
            SchedStep("acquire", "dq"),
            SchedStep("issue_mma", sources=("ds0", "ds1"), dest="dq"),
            SchedStep("commit", "dq"),
            SchedStep("tail_drain", "dq"),
            SchedStep("acquire", "dq"),
            SchedStep("issue_mma", sources=("ds0", "ds1"), dest="dq"),
            SchedStep("commit", "dq"),
            SchedStep("release", "ds0"),
            SchedStep("release", "ds1"),
            SchedStep("tail_drain", "dq"),
            SchedStep("tail_drain", "dk1"),
        )
        mma_tail_chans: tuple[SchedStep, ...] = (
            SchedStep("tail_drain", "st"),
            SchedStep("tail_drain", "dpt"),
            SchedStep("tail_drain", "dq"),
            SchedStep("tail_drain", "dk0"),
            SchedStep("tail_drain", "dk1"),
            SchedStep("tail_drain", "dv"),
        )
    else:
        mma_per_tile = [
            SchedStep("acquire", "dv"), SchedStep("acquire", "dk"),
        ]
        mma_tile_epi = [
            SchedStep("commit", "dv"), SchedStep("commit", "dk"),
        ]
        mma_tail_chans = (
            SchedStep("tail_drain", "st"),
            SchedStep("tail_drain", "dpt"),
            SchedStep("tail_drain", "dq"),
            SchedStep("tail_drain", "dv"),
            SchedStep("tail_drain", "dk"),
        )
    if is_d256:
        pass
    elif is_2cta:
        # v2.4 2-CTA pipelined order: dQ(t) waits ONLY on st_pipe (tST load done) + ds/ds_cl,
        # overlapping ALL 64 MUFU.EX2 of P(t+1), followed by dV(t+1) -> unified do release!
        mma_per_k: tuple[SchedStep, ...] = (
            SchedStep("wait", "q"),
            SchedStep("acquire", "st"),
            SchedStep("issue_mma", sources=("q",), dest="st"),
            SchedStep("commit", "st"),
            SchedStep("release", "q"),
            SchedStep("wait", "do"),
            SchedStep("acquire", "dpt"),
            SchedStep("issue_mma", sources=("do",), dest="dpt"),
            SchedStep("commit", "dpt"),
            SchedStep("wait", "pt0"),
            SchedStep("wait", "pt1"),
            SchedStep("issue_mma", sources=("pt0", "pt1", "do"), dest="dv"),
            SchedStep("release", "pt0"),
            SchedStep("release", "pt1"),
            SchedStep("release", "do"),
            SchedStep("wait", "dst0"),
            SchedStep("wait", "dst1"),
            SchedStep("wait", "qt"),
            SchedStep("issue_mma", sources=("dst0", "dst1", "qt"), dest="dk"),
            SchedStep("release", "dst0"),
            SchedStep("release", "dst1"),
            SchedStep("release", "qt"),
            SchedStep("wait", "ds"),
            SchedStep("wait", "ds1"),
            SchedStep("wait", "ds_cl"),
            SchedStep("acquire", "dq"),
            SchedStep("issue_mma", sources=("ds", "ds1", "ds_cl"), dest="dq"),
            SchedStep("commit", "dq"),
            SchedStep("release", "ds"),
            SchedStep("release", "ds1"),
            SchedStep("release", "ds_cl"),
            SchedStep("tail_drain", "dq"),
        )
    else:
        # 1-CTA: tail_drain("dq") models dq_pipe.producer_acquire waiting on dq_pipe's empty mbarrier
        # before next dP overwrites aliased tDPT!
        mma_per_k = (
            SchedStep("wait", "q"),
            SchedStep("acquire", "st"),
            SchedStep("issue_mma", sources=("q",), dest="st"),
            SchedStep("commit", "st"),
            SchedStep("wait", "do"),
            SchedStep("acquire", "dpt"),
            SchedStep("issue_mma", sources=("do",), dest="dpt"),
            SchedStep("commit", "dpt"),
            SchedStep("wait", "pt0"),
            SchedStep("wait", "pt1"),
            SchedStep("issue_mma", sources=("pt0", "pt1", "do"), dest="dv"),
            SchedStep("release", "pt0"),
            SchedStep("release", "pt1"),
            SchedStep("release", "do"),
            SchedStep("wait", "dst0"),
            SchedStep("wait", "dst1"),
            SchedStep("issue_mma", sources=("dst0", "dst1", "q"), dest="dk"),
            SchedStep("release", "dst0"),
            SchedStep("release", "dst1"),
            SchedStep("release", "q"),
            SchedStep("wait", "ds0"),
            SchedStep("wait", "ds1"),
            SchedStep("acquire", "dq"),
            SchedStep("issue_mma", sources=("ds0", "ds1"), dest="dq"),
            SchedStep("commit", "dq"),
            SchedStep("release", "ds0"),
            SchedStep("release", "ds1"),
            SchedStep("tail_drain", "dq"),
        )
    mma_sched = RoleSchedule(
        role="mma",
        prologue=pro_sync + (SchedStep("tmem_alloc", "tST"),),
        per_tile=tuple(mma_per_tile),
        per_k=mma_per_k,
        per_tile_epilogue=tuple(mma_tile_epi),
        tail=mma_tail_chans + tail_sync + (SchedStep("tmem_dealloc", "tST"),) + post_dealloc,
    )

    # ---- Roles 1 & 2: Compute Warpgroups 0 & 1 (warps 4..7 and 8..11)
    def _mk_compute(ci: int) -> RoleSchedule:
        pt_ch = f"pt{ci}"
        dst_ch = f"dst{ci}"
        ds_ch = ("ds" if ci == 0 else "ds1") if is_2cta else f"ds{ci}"
        m = 1 if ci == 0 else 0
        st_bar = () if split_p_ds else (SchedStep("named_barrier", "compute_st_done"),)
        dpt_bar = () if split_p_ds else (SchedStep("named_barrier", "compute_dpt_done"),)
        rx_steps = (
            (SchedStep("acquire", "ds_rx"), SchedStep("commit", "ds_rx"))
            if (is_2cta and ci == 0) else ()
        )
        rx_tail = (SchedStep("tail_drain", "ds_rx"),) if (is_2cta and ci == 0) else ()
        if is_d256:
            dk_ch = f"dk{ci}"
            per_k_steps = (
                SchedStep("wait", "lse"),
                SchedStep("wait", "st"),
                SchedStep("tmem_load", "st", multiplicity=2 * m),
                SchedStep("wait_tmem_ld", "st", multiplicity=m),
                SchedStep("release", "st"),
            ) + st_bar + (
                SchedStep("acquire", pt_ch),
                SchedStep("tmem_store", pt_ch, multiplicity=2 * m),
                SchedStep("wait_tmem_st", pt_ch, multiplicity=m),
                SchedStep("release", "lse"),
                SchedStep("commit", pt_ch),
                SchedStep("wait", "dpsum"),
                SchedStep("wait", "dpt"),
                SchedStep("tmem_load", "dpt", multiplicity=2 * m),
                SchedStep("wait_tmem_ld", "dpt", multiplicity=m),
                SchedStep("release", "dpt"),
            ) + dpt_bar + (
                SchedStep("acquire", dst_ch),
                SchedStep("acquire", ds_ch),
                SchedStep("tmem_store", dst_ch, multiplicity=2 * m),
                SchedStep("wait_tmem_st", dst_ch, multiplicity=m),
                SchedStep("fence_proxy", "sDS", multiplicity=m),
                SchedStep("release", "dpsum"),
                SchedStep("commit", dst_ch),
                SchedStep("commit", ds_ch),
                SchedStep("wait", dk_ch),
                SchedStep("tmem_load", dk_ch, multiplicity=8 * m),
                SchedStep("wait_tmem_ld", dk_ch, multiplicity=m),
                SchedStep("release", dk_ch),
            )
            epi_steps = (
                SchedStep("wait", "dv"),
                SchedStep("tmem_load", "dv", multiplicity=8 * m),
                SchedStep("wait_tmem_ld", "dv", multiplicity=m),
                SchedStep("release", "dv"),
                SchedStep("fence_proxy", "sDKV", multiplicity=m),
                SchedStep("tma_store_commit", "sDKV", multiplicity=4 * m),
            )
            return RoleSchedule(
                role=f"compute_{ci}",
                prologue=pro_sync,
                per_k=per_k_steps,
                per_tile_epilogue=epi_steps,
                tail=(
                    SchedStep("tail_drain", pt_ch),
                    SchedStep("tail_drain", dst_ch),
                    SchedStep("tail_drain", ds_ch),
                    SchedStep("tma_store_wait", "sDKV", multiplicity=m, wait_group=0),
                ) + tail_sync + post_dealloc,
            )
        per_k_steps = (
            SchedStep("wait", "lse"),
            SchedStep("wait", "st"),
            SchedStep("tmem_load", "st", multiplicity=2 * m),
            SchedStep("wait_tmem_ld", "st", multiplicity=m),
            SchedStep("release", "st"),
        ) + st_bar + (
            SchedStep("acquire", pt_ch),
            SchedStep("tmem_store", pt_ch, multiplicity=2 * m),
            SchedStep("wait_tmem_st", pt_ch, multiplicity=m),
            SchedStep("fence_proxy", "lse", multiplicity=m),
            SchedStep("release", "lse"),
            SchedStep("commit", pt_ch),
            SchedStep("wait", "dpsum"),
            SchedStep("wait", "dpt"),
            SchedStep("tmem_load", "dpt", multiplicity=2 * m),
            SchedStep("wait_tmem_ld", "dpt", multiplicity=m),
            SchedStep("release", "dpt"),
        ) + dpt_bar + (
            SchedStep("acquire", dst_ch),
            SchedStep("acquire", ds_ch),
            SchedStep("tmem_store", dst_ch, multiplicity=2 * m),
            SchedStep("wait_tmem_st", dst_ch, multiplicity=m),
            SchedStep("fence_proxy", "sDS", multiplicity=m),
            SchedStep("release", "dpsum"),
            SchedStep("commit", dst_ch),
            SchedStep("commit", ds_ch),
        ) + rx_steps
        n_ep = (bd // 32) // 2 if bd == 128 else 2
        if bd == 64:
            epi_steps = (
                SchedStep("wait", "dv"),
                SchedStep("wait", "dk"),
                SchedStep("tmem_load", "dk" if ci == 0 else "dv", multiplicity=n_ep * m),
                SchedStep("wait_tmem_ld", "dk" if ci == 0 else "dv", multiplicity=m),
                SchedStep("release", "dv"),
                SchedStep("release", "dk"),
                SchedStep("fence_proxy", "sDKV", multiplicity=m),
                SchedStep("tma_store_commit", "sDKV", multiplicity=m),
            )
        else:
            epi_steps = (
                SchedStep("wait", "dk"),
                SchedStep("tmem_load", "dk", multiplicity=n_ep * m),
                SchedStep("wait_tmem_ld", "dk", multiplicity=m),
                SchedStep("release", "dk"),
                SchedStep("fence_proxy", "sDKV", multiplicity=m),
                SchedStep("tma_store_commit", "sDKV", multiplicity=m),
                SchedStep("wait", "dv"),
                SchedStep("tmem_load", "dv", multiplicity=n_ep * m),
                SchedStep("wait_tmem_ld", "dv", multiplicity=m),
                SchedStep("release", "dv"),
                SchedStep("fence_proxy", "sDKV", multiplicity=m),
                SchedStep("tma_store_commit", "sDKV", multiplicity=m),
            )
        return RoleSchedule(
            role=f"compute_{ci}",
            prologue=pro_sync,
            per_k=per_k_steps,
            per_tile_epilogue=epi_steps,
            tail=(
                SchedStep("tail_drain", pt_ch),
                SchedStep("tail_drain", dst_ch),
                SchedStep("tail_drain", ds_ch),
            ) + rx_tail + (
                SchedStep("tma_store_wait", "sDKV", multiplicity=m, wait_group=0),
            ) + tail_sync + post_dealloc,
        )

    # ---- Role 0: Dedicated dQ reduce warpgroup (warps 0..3)
    if is_d256:
        dq_half = (
            SchedStep("wait", "dq"),
            SchedStep("tmem_load", "dq", multiplicity=4),
            SchedStep("wait_tmem_ld", "dq", multiplicity=1),
            SchedStep("release", "dq"),
            SchedStep("fence_proxy", "sdQaccum", multiplicity=8),
            SchedStep("tma_store_commit", "sdQaccum", multiplicity=8),
            SchedStep("tma_store_wait", "sdQaccum", multiplicity=1, wait_group=1),
        )
        dq_sched = RoleSchedule(
            role="dq_reduce",
            prologue=pro_sync,
            per_k=dq_half + dq_half,
            tail=(
                SchedStep("tma_store_wait", "sdQaccum", wait_group=0),
            ) + tail_sync + post_dealloc,
        )
    else:
        dq_ld_chunks = 2 if (is_2cta or bd == 64) else 4
        dq_red_chunks = 1 if (not is_2cta and bd == 64) else (4 if is_2cta else 8)
        dq_sched = RoleSchedule(
            role="dq_reduce",
            prologue=pro_sync,
            per_k=(
                SchedStep("wait", "dq"),
                SchedStep("tmem_load", "dq", multiplicity=dq_ld_chunks),
                SchedStep("wait_tmem_ld", "dq", multiplicity=1),
                SchedStep("release", "dq"),
                SchedStep("fence_proxy", "sdQaccum", multiplicity=dq_red_chunks),
                SchedStep("tma_store_commit", "sdQaccum", multiplicity=dq_red_chunks),
                SchedStep("tma_store_wait", "sdQaccum", multiplicity=1, wait_group=1),
            ),
            tail=(
                SchedStep("tma_store_wait", "sdQaccum", wait_group=0),
            ) + tail_sync + post_dealloc,
        )

    # ---- Role 5: Relay warp (warp 14; 2-CTA tiny cluster mbarrier forwarder, idle early-exit in 1-CTA)
    if is_2cta:
        relay_sched = RoleSchedule(
            role="relay",
            prologue=pro_sync,
            per_k=(
                SchedStep("wait", "ds_rx"),
                SchedStep("acquire", "ds_cl"),
                SchedStep("commit", "ds_cl"),
                SchedStep("release", "ds_rx"),
            ),
            tail=(SchedStep("tail_drain", "ds_cl"),) + tail_sync + post_dealloc,
        )
    else:
        relay_sched = RoleSchedule(
            role="relay",
            prologue=pro_sync,
            tail=tail_sync + post_dealloc,
        )

    # ---- Role 6: Empty padding warp (warp 15)
    empty_sched = RoleSchedule(
        role="empty",
        prologue=pro_sync,
        tail=tail_sync + post_dealloc,
    )

    if is_d256:
        provenance: list[tuple[str, str]] = [("q", "static"), ("do", "static")]
    else:
        provenance = [
            ("q", "static"), ("do", "static"), ("lse", "static"), ("dpsum", "static"),
        ]
        if is_2cta:
            provenance.append(("qt", "static"))

    return Tcgen05Spec(
        name=spec_name,
        roles=roles,
        tmem_residents=tmem_res,
        channels=tuple(chans),
        named_barriers=named_bars,
        schedules=(dq_sched, _mk_compute(0), _mk_compute(1), mma_sched, tma_sched, relay_sched, empty_sched),
        operand_provenance=tuple(provenance),
        smem_bytes=smem_bytes,
        smem_cap=eff_smem_cap,
        smem_capacity=eff_smem_cap,
        tmem_cols=ATTN_BWD_TMEM_COLS,
        target=target,
        cta_group=cg,
        cluster_shape=cluster_shape,
        use_clc=False,
        use_pdl=False,
        pdl_enabled=False,
        allocator_role="mma",
        extra_tma_stores_per_tile=0,
        family="attention",
        meta=(
            ("attn_bwd", True),
            ("cta_group", cg),
            ("bm_kv", bm_cl),
            ("bn_q", bn_q),
            ("bd", bd),
            ("q_stages", qs),
            ("do_stages", do_stages),
            ("split_p_ds", split_p_ds),
            ("upper_stats_offset", upper_off),
            ("nondet_dq", bool(nondet_dq)),
        ),
    )


def verify_tcgen05_attn_bwd_spec(
    *,
    head_dim: int,
    cta_group: int = 1,
    q_stages: int | None = None,
    nondet_dq: bool = False,
    target: str = "sm_100f",
    allow_racy: bool = False,
    stage_cap: int | None = None,
    max_states: int = 50000,
) -> tuple[Tcgen05Spec, dict[str, Any]]:
    """Build and run uncapped Peled-POR verification on the 5-MMA backward ``Tcgen05Spec``."""
    spec = build_tcgen05_attn_bwd_spec(
        head_dim=head_dim,
        cta_group=cta_group,
        q_stages=q_stages,
        nondet_dq=nondet_dq,
        target=target,
    )
    res = spec.verify(allow_racy=allow_racy, stage_cap=stage_cap, max_states=max_states)
    return spec, res
