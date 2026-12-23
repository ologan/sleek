# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarative Peled-POR ``Tcgen05Spec`` builder for SM100/SM103 FP8 (``E4M3``) ``tcgen05`` FlashAttention-4 forward.

Models the warp-specialized ``tcgen05.mma.kind::f8f6f4`` forward attention schedule:
  - ``BM = 128`` query rows per CTA (``256`` per 2-CTA cluster when ``cta_group=2``),
  - ``BS = block_kv`` (default ``128``), ``D in {64, 128}``,
  - ``E4M3`` (1 B/elem) Q/K/V TMA loads (halving SMEM vs BF16 -> ``kv_stages=4`` fits comfortably in 227 KiB),
  - Packed ``E4M3`` probability operand ``tP`` in ``BS // 4`` (= ``32`` for ``BS=128``) TMEM columns aliasing ``tS``,
  - Verified deadlock-free and TMEM/SMEM race-free via uncapped Peled-POR explicit-state BFS (``truncated=False``).

Pure Python: zero ``cutlass``, ``numpy``, or ``torch`` imports.
"""
from __future__ import annotations

from ..base import TARGETS, EmitError
from ..softmax_order import FP8_P_BIAS_LOG2, SoftmaxOrder
from .spec import (
    NamedBarrierSpec,
    RoleSchedule,
    SchedStep,
    Tcgen05Channel,
    Tcgen05Role,
    Tcgen05Spec,
    TmemPacker,
)

__all__ = ["build_tcgen05_attn_fp8_spec"]


def build_tcgen05_attn_fp8_spec(
    *,
    head_dim: int = 128,
    block_kv: int = 128,
    cta_group: int = 1,
    kv_stages: int = 4,
    target: str = "sm_100f",
    bf16_diagonal_band: bool = False,
    two_o_buf: bool = False,
    name: str = "",
) -> Tcgen05Spec:
    """Build the declarative ``Tcgen05Spec`` for SM100/SM103/SM107 FP8 (``E4M3``) ``tcgen05.mma.kind::f8f6f4`` FA4 forward.

    Parameters:
      - ``head_dim``: head dimension ``D`` (``64`` or ``128``).
      - ``block_kv``: KV tile size ``BS`` (``64`` or ``128``, default ``128``).
      - ``cta_group``: ``1`` (single-CTA) or ``2`` (2-CTA cluster ``(2, 1, 1)``).
      - ``kv_stages``: K/V TMA ring stage depth (default ``4``).
      - ``target``: datacenter Blackwell/Rubin target (``sm_100f`` / ``sm_103f`` / ``sm_107f`` / ``*a``).
      - ``bf16_diagonal_band``: when ``True``, models the dual-O TMEM accumulator (``tO`` + ``tO_acc``,
        512 TMEM cols for ``D=128``), the BF16 diagonal SMEM buffers (``sPdiag`` + ``sVdiag`` = 33,792 B),
        and the 128-thread diagonal staging barrier.
      - ``two_o_buf``: when ``True``, models the dual-O TMEM accumulator (``tO`` + ``tO_acc``) used for
        per-block V scaling without diagonal SMEM buffers.
    """
    bd = int(head_dim)
    bs = int(block_kv)
    cg = int(cta_group)
    stages = int(kv_stages)
    tgt_str = str(target)
    use_diag = bool(bf16_diagonal_band)
    use_two_o = bool(two_o_buf or use_diag)

    if bd not in (64, 128):
        raise EmitError(
            "E-WS",
            f"build_tcgen05_attn_fp8_spec: unsupported head_dim={bd!r}",
            None,
            "use head_dim=64 or 128",
        )
    if bs not in (64, 128):
        raise EmitError(
            "E-WS",
            f"build_tcgen05_attn_fp8_spec: unsupported block_kv={bs!r}",
            None,
            "use block_kv=64 or 128",
        )
    if cg not in (1, 2):
        raise EmitError(
            "E-WS",
            f"build_tcgen05_attn_fp8_spec: unsupported cta_group={cg!r}",
            None,
            "use cta_group=1 or 2",
        )
    if stages < 1:
        raise EmitError(
            "E-WS",
            f"build_tcgen05_attn_fp8_spec: kv_stages={stages!r} must be >= 1",
            None,
            "use kv_stages >= 1 (default 4)",
        )
    if not tgt_str.startswith(("sm_100", "sm_103", "sm_107")):
        raise EmitError(
            "E-TARGET",
            f"build_tcgen05_attn_fp8_spec requires datacenter Blackwell/Rubin target sm_100*/sm_103*/sm_107*, got {tgt_str!r}",
            None,
            "target sm_100f, sm_103f, or sm_107f",
        )

    bm = 128
    is_2cta = cg == 2
    scope = "cluster" if is_2cta else "cta"
    tgt = TARGETS.get(tgt_str)
    smem_cap = int(max(tgt.smem_capacity, tgt.max_cluster_smem_cap) if tgt is not None else 232448)
    tmem_limit = int(tgt.tmem_cols if tgt is not None and tgt.tmem_cols > 0 else 512)

    # E4M3FN = 1 byte/element (half the SMEM footprint of BF16!)
    q_bytes = bm * bd * 1
    kv_bytes = (bs * bd * 1) // cg  # 2-CTA splits K/V N-dim across both CTAs

    # 3 warp-specialized roles (6 warps = 192 threads):
    #   warps 0..3 (128 thr): softmax + E4M3 2^8 probability pack + online O rescale + epilogue
    #   warp  4    ( 32 thr): tcgen05.mma.kind::f8f6f4 QK (SS) & PV (TS) + TMEM allocator
    #   warp  5    ( 32 thr): TMA Q/K/V bulk tensor producer
    roles = (
        Tcgen05Role("softmax", "epilogue", warps=4, regs=0, cta_scope="all", warp_offset=0),
        Tcgen05Role("mma", "mma", warps=1, regs=0, cta_scope="leader", warp_offset=4),
        Tcgen05Role("tma", "load", warps=1, regs=0, cta_scope=("all" if is_2cta else "leader"), warp_offset=5),
    )

    # Packed E4M3 tP occupies only BS // 4 TMEM columns (32 cols for BS=128, 16 cols for BS=64),
    # aliasing the upper tail of tS so S (128 cols F32) + O (D cols F32) fit inside 256 TMEM cols.
    tp_cols = bs // 4
    packer = TmemPacker(limit=tmem_limit)
    packer.alloc("tS", cols=bs, dtype="f32", layout="acc", stages=1, alias_group="sp")
    packer.alias(
        "tP",
        "tS",
        cols=tp_cols,
        dtype="e4m3",
        layout="operand_a",
        col_offset=bs - tp_cols,
        stages=1,
        alias_group="sp",
    )
    packer.alloc("tO", cols=bd, dtype="f32", layout="acc", stages=1, align=128)
    if use_two_o:
        packer.alloc("tO_acc", cols=bd, dtype="f32", layout="acc", stages=1, align=bd)
    tmem_res = packer.build()
    tmem_cols = packer.rounded_alloc_cols()

    channels = (
        Tcgen05Channel("q", "tma_to_mma", "tma", ("mma",), 1, scope, q_bytes, cg, resource="sQ"),
        Tcgen05Channel("k", "tma_to_mma", "tma", ("mma",), stages, scope, kv_bytes, cg, resource="sK"),
        Tcgen05Channel("v", "tma_to_mma", "tma", ("mma",), stages, scope, kv_bytes, cg, resource="sV"),
        Tcgen05Channel("s", "mma_to_threads", "mma", ("softmax",), 1, scope, 0, cg, resource="tS"),
        Tcgen05Channel("p", "threads_to_mma", "softmax", ("mma",), 1, scope, 0, cg, resource="tP"),
        Tcgen05Channel("o", "mma_to_threads", "mma", ("softmax",), 1, scope, 0, cg, resource="tO"),
    )

    named_bars = (
        (
            NamedBarrierSpec(barrier_id=2, threads=192, purpose="TMEM allocation retrieve"),
            NamedBarrierSpec(barrier_id=3, threads=128, purpose="BF16 diagonal sPdiag/sVdiag staging"),
        )
        if use_diag
        else (NamedBarrierSpec(barrier_id=2, threads=192, purpose="TMEM allocation retrieve"),)
    )

    pro_sync = (SchedStep("cluster_sync", "init"),) if is_2cta else (SchedStep("named_barrier", "init"),)
    tail_sync = (SchedStep("named_barrier", "exit"),)
    post_dealloc = (SchedStep("cluster_sync", "done"),) if is_2cta else ()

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
        ) + tail_sync + post_dealloc,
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
        ) + tail_sync + (SchedStep("tmem_dealloc", "tS"),) + post_dealloc,
    )

    s_reps = bs // 32
    o_reps = bd // 32
    # Packed E4M3 tP is BS // 4 TMEM cols = 32 cols for BS=128 -> single tcgen05.st.32x32b.x32!
    p_st_reps = max(1, tp_cols // 32)
    if use_two_o:
        o_k_steps: list[SchedStep] = [
            SchedStep("wait", "o"),
            SchedStep("tmem_load", "o", multiplicity=o_reps),
            SchedStep("tmem_load", "tO_acc", multiplicity=o_reps),
            SchedStep("wait_tmem_ld", "o", multiplicity=o_reps),
        ]
        if use_diag:
            o_k_steps.append(SchedStep("named_barrier", "diag_v"))
        o_k_steps.extend(
            [
                SchedStep("tmem_store", "tO_acc", multiplicity=o_reps),
                SchedStep("wait_tmem_st", "tO_acc", multiplicity=o_reps),
                SchedStep("release", "o"),
            ]
        )
        softmax_o_per_k = tuple(o_k_steps)
        softmax_epi = (
            SchedStep("tmem_load", "tO_acc", multiplicity=o_reps),
            SchedStep("wait_tmem_ld", "tO_acc", multiplicity=o_reps),
        )
    else:
        softmax_o_per_k = (
            SchedStep("wait", "o"),
            SchedStep("tmem_load", "o", multiplicity=2 * o_reps),
            SchedStep("wait_tmem_ld", "o", multiplicity=2),
            SchedStep("tmem_store", "o", multiplicity=o_reps),
            SchedStep("wait_tmem_st", "o"),
            SchedStep("release", "o"),
        )
        softmax_epi = ()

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
            SchedStep("tmem_store", "p", multiplicity=p_st_reps),
            SchedStep("wait_tmem_st", "p"),
            SchedStep("commit", "p"),
        ) + softmax_o_per_k,
        per_tile_epilogue=softmax_epi,
        tail=(SchedStep("tail_drain", "p"),) + tail_sync + post_dealloc,
    )

    bar_bytes = max(1024, ((sum(c.bar_count * 8 for c in channels) + 1023) // 1024) * 1024)
    # BF16 diagonal band SMEM buffers: sPdiag (BM x BS x 2 B) + sVdiag (16 x 32 x 2 B = 1024 B)
    diag_bytes = (bm * bs * 2 + 16 * 32 * 2) if use_diag else 0
    smem_bytes = q_bytes + 2 * stages * kv_bytes + bar_bytes + diag_bytes
    order = SoftmaxOrder(block=bs, p_round="e4m3")

    spec_name = name or (
        f"tcgen05_attn_fp8_e4m3_cg{cg}_b{bs}_d{bd}" + ("_bf16diag" if use_diag else ("_twoo" if use_two_o else ""))
    )
    return Tcgen05Spec(
        name=spec_name,
        roles=roles,
        tmem_residents=tmem_res,
        channels=channels,
        named_barriers=named_bars,
        schedules=(softmax_sched, mma_sched, tma_sched),
        operand_provenance=(("q", "static"), ("k", "static"), ("v", "static")),
        smem_bytes=smem_bytes,
        smem_cap=smem_cap,
        tmem_cols=tmem_cols,
        target=tgt_str,
        cta_group=cg,
        cluster_shape=(2, 1, 1) if is_2cta else (1, 1, 1),
        use_clc=False,
        use_pdl=False,
        allocator_role="mma",
        family="attention",
        meta=(
            ("attn", True),
            ("precision", "fp8_e4m3"),
            ("mma_kind", "f8f6f4"),
            ("p_round", "e4m3"),
            ("p_bias_log2", FP8_P_BIAS_LOG2),
            ("softmax_order", order.canonical_text()),
            ("bm", bm),
            ("bs", bs),
            ("bd", bd),
            ("tp_cols", tp_cols),
            ("kv_stages", stages),
            ("cta_group", cg),
            ("two_o_buf", use_two_o),
            ("bf16_diagonal_band", use_diag),
            ("diag_smem_bytes", diag_bytes),
        ),
    )
