# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarative ``Tcgen05Spec`` builder for SM100/SM103 ``tcgen05`` tiled windowed pointer (Layer 4).

Pure Python: zero ``cutlass``, ``numpy``, or ``torch`` imports.
"""
from __future__ import annotations

import math

from ..base import TARGETS, EmitError
from ..graph.nodes import FamilyOp
from ..graph.program import ProgramGraph
from ..lfam.windowed_pointer import is_tiled_op, parse_tiled_op
from .spec import (
    NamedBarrierSpec,
    RoleSchedule,
    SchedStep,
    Tcgen05Channel,
    Tcgen05Role,
    Tcgen05Spec,
    TmemResident,
)

SCALE = 1.0 / math.sqrt(128.0)
LOG2E = math.log2(math.e)
LN2 = math.log(2.0)

BM = 128
BN = 64
BD = 128


def _as_graph(prog) -> ProgramGraph | None:
    if isinstance(prog, ProgramGraph):
        return prog
    if hasattr(prog, "graph"):
        return prog.graph
    if hasattr(prog, "core") and isinstance(prog.core, ProgramGraph):
        return prog.core
    return None


def _resolve_op(prog, plan) -> str:
    if plan is not None and hasattr(plan, "get"):
        op = plan.get("pointer.op")
        if isinstance(op, str) and op:
            return op
    g = _as_graph(prog)
    if g is not None:
        for node in g.ops:
            if isinstance(node, FamilyOp) and node.op_name == "windowed_pointer":
                return str(node.attr)
    raise EmitError(
        "E-SELECT",
        "tcgen05 windowed_pointer emitter requires a tiled pointer.op",
        getattr(prog, "where", None),
        "build the program via ex.windowed_pointer(x, 'tiled_forward|tiled_query|tiled_key')",
    )


def _prog_name(prog, default: str = "windowed_pointer") -> str:
    if isinstance(prog, str):
        return prog
    return str(getattr(prog, "name", default))


def build_tcgen05_windowed_pointer_spec(prog, plan=None) -> Tcgen05Spec:
    """Build the declarative ``Tcgen05Spec`` for SM100/SM103 ``tcgen05`` tiled windowed pointer.

    Accepts both ``(prog, plan)`` and ``(plan, prog)`` argument orders.
    """
    if plan is not None and hasattr(prog, "get") and not hasattr(plan, "get"):
        prog, plan = plan, prog

    op = _resolve_op(prog, plan)
    if not is_tiled_op(op):
        raise EmitError(
            "E-SELECT",
            f"tcgen05 windowed_pointer spec only supports tiled ops, got {op!r}",
            getattr(prog, "where", None),
            "use tiled_forward, tiled_query, or tiled_key",
        )
    mode, _bq, _bk, delta, _is_dyn = parse_tiled_op(op)
    bf16_pair = (delta == "bf16_pair")
    name = _prog_name(prog, f"windowed_pointer_{mode}")
    kv_stages = int(plan.get("tcgen05.kv_stages", 2)) if (plan is not None and hasattr(plan, "get")) else 2
    target = str(plan.get("target", "sm_100f")) if (plan is not None and hasattr(plan, "get")) else "sm_100f"
    tgt = TARGETS.get(target)
    smem_cap = int(
        plan.get("smem_capacity", tgt.smem_capacity if tgt is not None else 232448)
        if (plan is not None and hasattr(plan, "get"))
        else (tgt.smem_capacity if tgt is not None else 232448)
    )

    roles = (
        Tcgen05Role("epilogue", "epilogue", warps=4, regs=0, cta_scope="all", warp_offset=0),
        Tcgen05Role("mma", "mma", warps=1, regs=0, cta_scope="leader", warp_offset=4),
        Tcgen05Role("load", "load", warps=4, regs=0, cta_scope="all", warp_offset=5),
    )

    named_bars = (
        NamedBarrierSpec(barrier_id=1, threads=128, purpose="epilogue metadata and sink staging sync"),
        NamedBarrierSpec(barrier_id=2, threads=288, purpose="TMEM allocation retrieve"),
        NamedBarrierSpec(barrier_id=3, threads=128, purpose="loader async stage sync"),
    )

    pro_sync = (SchedStep("named_barrier", "init"),)
    tail_sync = (SchedStep("named_barrier", "exit"),)
    owned_tile_bytes = BM * BD * 2   # 32 KiB: (128, 128) BF16
    stream_tile_bytes = BN * BD * 2  # 16 KiB: (64, 128) BF16

    if mode == "forward":
        tmem_cols = 64
        tmem_res = (
            TmemResident("tS", col_start=0, cols=64, dtype="f32", layout="acc", stages=1),
        )
        channels = (
            Tcgen05Channel("k", "threads_to_mma", "load", ("mma",), kv_stages, "cta", 0, 1, resource="sK", stage_bytes=stream_tile_bytes),
            Tcgen05Channel("s", "mma_to_threads", "mma", ("epilogue",), 1, "cta", 0, 1, resource="tS"),
        )
        load_sched = RoleSchedule(
            role="load",
            prologue=(SchedStep("fence_proxy", "sQ"),) + pro_sync,
            per_tile=(),
            per_k=(
                SchedStep("acquire", "k"),
                SchedStep("named_barrier", "load_k"),
                SchedStep("fence_proxy", "k"),
                SchedStep("commit", "k"),
            ),
            per_tile_epilogue=(),
            tail=(SchedStep("tail_drain", "k"),) + tail_sync,
        )
        mma_sched = RoleSchedule(
            role="mma",
            prologue=pro_sync + (SchedStep("tmem_alloc", "tS"),),
            per_tile=(),
            per_k=(
                SchedStep("wait", "k"),
                SchedStep("acquire", "s"),
                SchedStep("issue_mma", sources=("k",), dest="s"),
                SchedStep("commit", "s"),
                SchedStep("release", "k"),
            ),
            per_tile_epilogue=(),
            tail=(SchedStep("tail_drain", "s"),) + tail_sync + (SchedStep("tmem_dealloc", "tS"),),
        )
        epi_sched = RoleSchedule(
            role="epilogue",
            prologue=pro_sync,
            per_tile=(),
            per_k=(
                SchedStep("wait", "s"),
                SchedStep("tmem_load", "s", multiplicity=2),
                SchedStep("wait_tmem_ld", "s", multiplicity=2),
                SchedStep("release", "s"),
            ),
            per_tile_epilogue=(),
            tail=tail_sync,
        )
        meta_smem = 512 + 512 + 256  # sSink[128] f32 + sKi[64] i64 + sKs[64] i32
        bar_bytes = sum(c.bar_count * 8 for c in channels) + 256
        smem_bytes = owned_tile_bytes + kv_stages * stream_tile_bytes + meta_smem + bar_bytes
        provenance = (("qk", "static"),)

    elif mode in ("query", "key"):
        is_key = (mode == "key")
        src_ch = "q" if is_key else "k"
        src_res = "sQ" if is_key else "sK"
        owned_res = "sK" if is_key else "sQ"
        s_res = "tST" if is_key else "tS"
        acc_ch = "dk" if is_key else "dq"
        acc_res = "tDK" if is_key else "tDQ"
        tmem_cols = 256
        tmem_res = (
            TmemResident(s_res, col_start=0, cols=64, dtype="f32", layout="acc", stages=1),
            TmemResident("tDS", col_start=64, cols=64 if bf16_pair else 32, dtype="bf16", layout="operand_a", stages=1),
            TmemResident(acc_res, col_start=128, cols=128, dtype="f32", layout="acc", stages=1),
        )
        channels = (
            Tcgen05Channel(src_ch, "threads_to_mma", "load", ("mma",), kv_stages, "cta", 0, 1, resource=src_res, stage_bytes=stream_tile_bytes),
            Tcgen05Channel("s", "mma_to_threads", "mma", ("epilogue",), 1, "cta", 0, 1, resource=s_res),
            Tcgen05Channel("ds", "threads_to_mma", "epilogue", ("mma",), 1, "cta", 0, 1, resource="tDS"),
            Tcgen05Channel(acc_ch, "mma_to_threads", "mma", ("epilogue",), 1, "cta", 0, 1, resource=acc_res),
        )
        load_sched = RoleSchedule(
            role="load",
            prologue=(SchedStep("fence_proxy", owned_res),) + pro_sync,
            per_tile=(),
            per_k=(
                SchedStep("acquire", src_ch),
                SchedStep("named_barrier", f"load_{src_ch}"),
                SchedStep("fence_proxy", src_ch),
                SchedStep("commit", src_ch),
            ),
            per_tile_epilogue=(),
            tail=(SchedStep("tail_drain", src_ch),) + tail_sync,
        )
        mma_sched = RoleSchedule(
            role="mma",
            prologue=pro_sync + (SchedStep("tmem_alloc", s_res),),
            per_tile=(SchedStep("acquire", acc_ch),),
            per_k=(
                SchedStep("wait", src_ch),
                SchedStep("acquire", "s"),
                SchedStep("issue_mma", sources=(src_ch,), dest="s"),
                SchedStep("commit", "s"),
                SchedStep("wait", "ds"),
                SchedStep("issue_mma", sources=("ds", src_ch), dest=acc_ch),
                SchedStep("release", "ds"),
                SchedStep("release", src_ch),
            ),
            per_tile_epilogue=(SchedStep("commit", acc_ch),),
            tail=(
                SchedStep("tail_drain", "s"),
                SchedStep("tail_drain", acc_ch),
            ) + tail_sync + (SchedStep("tmem_dealloc", s_res),),
        )
        epi_sched = RoleSchedule(
            role="epilogue",
            prologue=pro_sync,
            per_tile=(),
            per_k=(
                SchedStep("wait", "s"),
                SchedStep("acquire", "ds"),
                SchedStep("tmem_load", "s", multiplicity=2),
                SchedStep("wait_tmem_ld", "s", multiplicity=2),
                SchedStep("tmem_store", "ds", multiplicity=4 if bf16_pair else 2),
                SchedStep("wait_tmem_st", "ds", multiplicity=1),
                SchedStep("release", "s"),
                SchedStep("commit", "ds"),
            ),
            per_tile_epilogue=(
                SchedStep("wait", acc_ch),
                SchedStep("tmem_load", acc_ch, multiplicity=4),
                SchedStep("wait_tmem_ld", acc_ch, multiplicity=4),
                SchedStep("release", acc_ch),
            ),
            tail=(SchedStep("tail_drain", "ds"),) + tail_sync,
        )
        # query: sSink[128] f32 + sKi[64] i64 + sKs[64] i32 = 1280 B
        # key  : sQi[64] i64 + sQt[64] i64 + sQs[64] i32 + 4 * 64 f32 = 2304 B
        meta_smem = 2304 if is_key else 1280
        bar_bytes = sum(c.bar_count * 8 for c in channels) + 256
        smem_bytes = owned_tile_bytes + kv_stages * stream_tile_bytes + meta_smem + bar_bytes
        provenance = (("qk", "static"),)
    else:
        raise EmitError(
            "E-SELECT",
            f"unsupported tcgen05 windowed_pointer mode {mode!r}",
            getattr(prog, "where", None),
            "use tiled_forward, tiled_query, or tiled_key",
        )

    return Tcgen05Spec(
        name=name,
        roles=roles,
        tmem_residents=tmem_res,
        channels=channels,
        named_barriers=named_bars,
        schedules=(epi_sched, mma_sched, load_sched),
        operand_provenance=provenance,
        smem_bytes=smem_bytes,
        smem_cap=smem_cap,
        smem_capacity=smem_cap,
        tmem_cols=tmem_cols,
        target=target,
        cta_group=1,
        cluster_shape=(1, 1, 1),
        use_clc=False,
        use_pdl=False,
        pdl_enabled=False,
        allocator_role="mma",
        extra_tma_stores_per_tile=0,
        family="windowed_pointer",
        meta=(
            ("windowed_pointer", True),
            ("mode", mode),
            ("delta", delta),
            ("bm", BM),
            ("bn", BN),
            ("bd", BD),
            ("kv_stages", kv_stages),
        ),
    )
