# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarative ``Tcgen05Spec`` builder for SM100/SM103 low-precision D=64 FP16-MMA attention.

Pure Python: zero ``cutlass``, ``numpy``, or ``torch`` imports.
"""
from __future__ import annotations

from typing import Any

from ..base import TARGETS, EmitError, dt
from ..graph.program import ProgramGraph, opaque_lowp_spec
from .spec import (
    NamedBarrierSpec,
    RoleSchedule,
    SchedStep,
    Tcgen05Channel,
    Tcgen05Role,
    Tcgen05Spec,
    TmemResident,
)


def _as_graph(prog) -> ProgramGraph:
    if isinstance(prog, ProgramGraph):
        return prog
    if hasattr(prog, "graph"):
        return prog.graph
    return prog.core


def _resolve_lowp_spec(prog, plan=None, spec: dict[str, Any] | None = None) -> dict[str, Any]:
    if spec is not None:
        return spec
    if prog is not None and not isinstance(prog, str):
        found = opaque_lowp_spec(_as_graph(prog))
        if found is not None:
            return found
    if plan is not None and hasattr(plan, "get"):
        found = plan.get("attn.lowp_spec")
        if isinstance(found, dict):
            return found
    raise EmitError(
        "E-SELECT",
        "tcgen05 attn_lowp emitter requires a lowp_spec dict on the AttentionOp",
        getattr(prog, "where", None),
        "build the program via lowp_attention_program() or pass spec=...",
    )


def _prog_name(prog, default: str = "attn_lowp") -> str:
    if isinstance(prog, str):
        return prog
    return str(getattr(prog, "name", default))


def build_tcgen05_attn_lowp_spec(
    prog,
    plan=None,
    *,
    spec: dict[str, Any] | None = None,
) -> Tcgen05Spec:
    """Build the declarative ``Tcgen05Spec`` for SM100/SM103 ``tcgen05`` low-precision attention."""
    lowp_spec = _resolve_lowp_spec(prog, plan, spec)
    mode = str(lowp_spec["mode"])
    name = _prog_name(prog, f"attn_lowp_{mode}")
    kv_stages = int(plan.get("tcgen05.kv_stages", 4)) if (plan is not None and hasattr(plan, "get")) else 4
    target = str(plan.get("target", "sm_100f")) if (plan is not None and hasattr(plan, "get")) else "sm_100f"
    tgt = TARGETS.get(target)
    smem_cap = int(
        plan.get("smem_capacity", tgt.smem_capacity if tgt is not None else 232448)
        if (plan is not None and hasattr(plan, "get"))
        else (tgt.smem_capacity if tgt is not None else 232448)
    )

    q_tma = lowp_spec["q_dt"] == dt.f16
    k_tma = lowp_spec["k_dt"] == dt.f16
    v_tma = lowp_spec["v_dt"] == dt.f16
    do_bf16 = lowp_spec.get("do_dt") == dt.bf16
    do_tma = (mode == "dkdv") and (lowp_spec.get("do_dt") in (dt.f16, dt.bf16))
    do_tma_bf16 = do_tma and do_bf16
    do_dq_tma = (
        (mode == "dq_saved")
        and (lowp_spec.get("do_dt") in (dt.f16, dt.bf16))
        and (lowp_spec.get("out_dt") in (dt.f16, dt.bf16))
    )
    fwd_pure_tma = (mode == "forward") and q_tma and k_tma and v_tma
    dq_pure_tma = (mode == "dq_saved") and q_tma and k_tma and v_tma and do_dq_tma
    dkdv_pure_tma = (mode == "dkdv") and q_tma and k_tma and v_tma and do_tma
    pure_tma = fwd_pure_tma or dq_pure_tma or dkdv_pure_tma

    if pure_tma:
        roles = (
            Tcgen05Role("epilogue", "epilogue", warps=4, regs=0, cta_scope="all", warp_offset=0),
            Tcgen05Role("mma", "mma", warps=1, regs=0, cta_scope="leader", warp_offset=4),
            Tcgen05Role("tma", "load", warps=1, regs=0, cta_scope="leader", warp_offset=5),
        )
        named_bars = (
            NamedBarrierSpec(barrier_id=1, threads=128, purpose="epilogue staging and col-stats sync"),
            NamedBarrierSpec(barrier_id=2, threads=192, purpose="TMEM allocation retrieve"),
        )
    else:
        roles = (
            Tcgen05Role("epilogue", "epilogue", warps=4, regs=0, cta_scope="all", warp_offset=0),
            Tcgen05Role("mma", "mma", warps=1, regs=0, cta_scope="leader", warp_offset=4),
            Tcgen05Role("load", "load", warps=4, regs=0, cta_scope="all", warp_offset=5),
        )
        named_bars = (
            NamedBarrierSpec(barrier_id=1, threads=128, purpose="epilogue staging and col-stats sync"),
            NamedBarrierSpec(barrier_id=2, threads=288, purpose="TMEM allocation retrieve"),
            NamedBarrierSpec(barrier_id=3, threads=128, purpose="loader async stage sync"),
        )

    pro_sync = (SchedStep("named_barrier", "init"),)
    tail_sync = (SchedStep("named_barrier", "exit"),)
    kv_tile_bytes = 64 * 64 * 2  # 8 KiB per 64x64 Float16 tile
    q_tile_bytes = 128 * 64 * 2  # 16 KiB per 128x64 Float16 tile

    if mode == "forward":
        tmem_cols = 128
        tmem_res = (
            TmemResident("tS", col_start=0, cols=64, dtype="f32", layout="acc", stages=1, alias_group="sp"),
            TmemResident("tP", col_start=32, cols=32, dtype="f16", layout="operand_a", stages=1, alias_group="sp"),
            TmemResident("tO", col_start=64, cols=64, dtype="f32", layout="acc", stages=1),
        )
        if fwd_pure_tma:
            channels = (
                Tcgen05Channel("q", "tma_to_mma", "tma", ("mma",), 1, "cta", q_tile_bytes, 1, resource="sQ"),
                Tcgen05Channel("k", "tma_to_mma", "tma", ("mma",), kv_stages, "cta", kv_tile_bytes, 1, resource="sK"),
                Tcgen05Channel("v", "tma_to_mma", "tma", ("mma",), kv_stages, "cta", kv_tile_bytes, 1, resource="sV"),
                Tcgen05Channel("s", "mma_to_threads", "mma", ("epilogue",), 1, "cta", 0, 1, resource="tS"),
                Tcgen05Channel("p", "threads_to_mma", "epilogue", ("mma",), 1, "cta", 0, 1, resource="tP"),
                Tcgen05Channel("o", "mma_to_threads", "mma", ("epilogue",), 1, "cta", 0, 1, resource="tO"),
            )
            load_sched = RoleSchedule(
                role="tma",
                prologue=pro_sync,
                per_tile=(
                    SchedStep("acquire", "q"),
                    SchedStep("issue_tma", "q", bytes=q_tile_bytes, operand="q"),
                    SchedStep("commit", "q"),
                ),
                per_k=(
                    SchedStep("acquire", "k"),
                    SchedStep("issue_tma", "k", bytes=kv_tile_bytes, operand="k"),
                    SchedStep("commit", "k"),
                    SchedStep("acquire", "v"),
                    SchedStep("issue_tma", "v", bytes=kv_tile_bytes, operand="v"),
                    SchedStep("commit", "v"),
                ),
                per_tile_epilogue=(),
                tail=(SchedStep("tail_drain", "q"), SchedStep("tail_drain", "k"), SchedStep("tail_drain", "v")) + tail_sync,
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
                tail=(SchedStep("tail_drain", "s"), SchedStep("tail_drain", "o")) + tail_sync + (SchedStep("tmem_dealloc", "tS"),),
            )
        else:
            channels = (
                Tcgen05Channel("k", "tma_to_mma" if k_tma else "threads_to_mma", "load", ("mma",), kv_stages, "cta", kv_tile_bytes if k_tma else 0, 1, resource="sK", stage_bytes=kv_tile_bytes),
                Tcgen05Channel("v", "tma_to_mma" if v_tma else "threads_to_mma", "load", ("mma",), kv_stages, "cta", kv_tile_bytes if v_tma else 0, 1, resource="sV", stage_bytes=kv_tile_bytes),
                Tcgen05Channel("s", "mma_to_threads", "mma", ("epilogue",), 1, "cta", 0, 1, resource="tS"),
                Tcgen05Channel("p", "threads_to_mma", "epilogue", ("mma",), 1, "cta", 0, 1, resource="tP"),
                Tcgen05Channel("o", "mma_to_threads", "mma", ("epilogue",), 1, "cta", 0, 1, resource="tO"),
            )
            k_steps = (
                (SchedStep("acquire", "k"), SchedStep("issue_tma", "k", bytes=kv_tile_bytes, operand="k"), SchedStep("commit", "k"))
                if k_tma else
                (SchedStep("acquire", "k"), SchedStep("named_barrier", "load_k"), SchedStep("fence_proxy", "k"), SchedStep("commit", "k"))
            )
            v_steps = (
                (SchedStep("acquire", "v"), SchedStep("issue_tma", "v", bytes=kv_tile_bytes, operand="v"), SchedStep("commit", "v"))
                if v_tma else
                (SchedStep("acquire", "v"), SchedStep("named_barrier", "load_v"), SchedStep("fence_proxy", "v"), SchedStep("commit", "v"))
            )
            load_sched = RoleSchedule(
                role="load",
                prologue=(() if q_tma else (SchedStep("fence_proxy", "sQ"),)) + pro_sync,
                per_tile=(),
                per_k=k_steps + v_steps,
                per_tile_epilogue=(),
                tail=(SchedStep("tail_drain", "k"), SchedStep("tail_drain", "v")) + tail_sync,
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
                    SchedStep("wait", "v"),
                    SchedStep("wait", "p"),
                    SchedStep("acquire", "o"),
                    SchedStep("issue_mma", sources=("p", "v"), dest="o"),
                    SchedStep("commit", "o"),
                    SchedStep("release", "p"),
                    SchedStep("release", "v"),
                ),
                per_tile_epilogue=(),
                tail=(SchedStep("tail_drain", "s"), SchedStep("tail_drain", "o")) + tail_sync + (SchedStep("tmem_dealloc", "tS"),),
            )
        epi_pro = ((SchedStep("fence_proxy", "sV"),) if (do_tma_bf16 and lowp_spec["v_dt"] != dt.bf16) else ()) + pro_sync
        epi_sched = RoleSchedule(
            role="epilogue",
            prologue=epi_pro,
            per_tile=(),
            per_k=(
                SchedStep("wait", "s"),
                SchedStep("tmem_load", "s", multiplicity=2),
                SchedStep("wait_tmem_ld", "s", multiplicity=1),
                SchedStep("release", "s"),
                SchedStep("acquire", "p"),
                SchedStep("tmem_store", "p", multiplicity=2),
                SchedStep("wait_tmem_st", "p", multiplicity=1),
                SchedStep("commit", "p"),
                SchedStep("wait", "o"),
                SchedStep("tmem_load", "o", multiplicity=4),
                SchedStep("wait_tmem_ld", "o", multiplicity=2),
                SchedStep("tmem_store", "o", multiplicity=2),
                SchedStep("wait_tmem_st", "o", multiplicity=1),
                SchedStep("release", "o"),
            ),
            per_tile_epilogue=(),
            tail=(SchedStep("tail_drain", "p"),) + tail_sync,
        )
        bar_bytes = sum(c.bar_count * 8 for c in channels) + 256
        smem_bytes = q_tile_bytes + 2 * kv_stages * kv_tile_bytes + bar_bytes
        provenance = (("q", "static"), ("k", "static"), ("v", "static"))

    elif mode == "dq_saved":
        has_dq = bool(lowp_spec.get("has_dq", True))
        has_mx = bool(lowp_spec.get("has_mx", False))
        has_o_col = bool(lowp_spec.get("has_o_col", False))
        tmem_cols = 256
        tmem_res = (
            TmemResident("tDP", col_start=0, cols=64, dtype="f32", layout="acc", stages=1),
            TmemResident("tS", col_start=64, cols=64, dtype="f32", layout="acc", stages=1),
            TmemResident("tDQ", col_start=128, cols=64, dtype="f32", layout="acc", stages=1),
            TmemResident("tDS", col_start=192, cols=32, dtype="f16", layout="operand_a", stages=2),
        )
        load_role = "tma" if dq_pure_tma else "load"
        channels = (
            Tcgen05Channel("v", "tma_to_mma" if v_tma else "threads_to_mma", load_role, ("mma",), kv_stages, "cta", kv_tile_bytes if v_tma else 0, 1, resource="sV", stage_bytes=kv_tile_bytes),
            Tcgen05Channel("k", "tma_to_mma" if k_tma else "threads_to_mma", load_role, ("mma",), kv_stages, "cta", kv_tile_bytes if k_tma else 0, 1, resource="sK", stage_bytes=kv_tile_bytes),
            Tcgen05Channel("dp", "mma_to_threads", "mma", ("epilogue",), 1, "cta", 0, 1, resource="tDP"),
            Tcgen05Channel("s", "mma_to_threads", "mma", ("epilogue",), 1, "cta", 0, 1, resource="tS"),
            Tcgen05Channel("ds", "threads_to_mma", "epilogue", ("mma",), 2, "cta", 0, 1, resource="tDS"),
            Tcgen05Channel("dq", "mma_to_threads", "mma", ("epilogue",), 1, "cta", 0, 1, resource="tDQ"),
        )
        v_steps = (
            (SchedStep("acquire", "v"), SchedStep("issue_tma", "v", bytes=kv_tile_bytes, operand="v"), SchedStep("commit", "v"))
            if v_tma else
            (SchedStep("acquire", "v"), SchedStep("named_barrier", "load_v"), SchedStep("fence_proxy", "v"), SchedStep("commit", "v"))
        )
        k_steps = (
            (SchedStep("acquire", "k"), SchedStep("issue_tma", "k", bytes=kv_tile_bytes, operand="k"), SchedStep("commit", "k"))
            if k_tma else
            (SchedStep("acquire", "k"), SchedStep("named_barrier", "load_k"), SchedStep("fence_proxy", "k"), SchedStep("commit", "k"))
        )
        load_sched = RoleSchedule(
            role=load_role,
            prologue=(() if dq_pure_tma else (SchedStep("fence_proxy", "sQDO"),)) + pro_sync,
            per_tile=(),
            per_k=v_steps + k_steps,
            per_tile_epilogue=(),
            tail=(SchedStep("tail_drain", "v"), SchedStep("tail_drain", "k")) + tail_sync,
        )
        mma_sched = RoleSchedule(
            role="mma",
            prologue=pro_sync + (SchedStep("tmem_alloc", "tDP"),),
            per_tile=(SchedStep("acquire", "dq"),),
            per_k=(
                SchedStep("wait", "v"),
                SchedStep("acquire", "dp"),
                SchedStep("issue_mma", sources=("v",), dest="dp"),
                SchedStep("commit", "dp"),
                SchedStep("release", "v"),
                SchedStep("wait", "k"),
                SchedStep("acquire", "s"),
                SchedStep("issue_mma", sources=("k",), dest="s"),
                SchedStep("commit", "s"),
                SchedStep("wait", "ds"),
                SchedStep("issue_mma", sources=("ds", "k"), dest="dq"),
                SchedStep("release", "ds"),
                SchedStep("release", "k"),
            ),
            per_tile_epilogue=(SchedStep("commit", "dq"),),
            tail=(
                SchedStep("tail_drain", "dp"),
                SchedStep("tail_drain", "s"),
                SchedStep("tail_drain", "dq"),
            ) + tail_sync + (SchedStep("tmem_dealloc", "tDP"),),
        )
        epi_pro_steps: list[SchedStep] = []
        if dq_pure_tma:
            epi_pro_steps.append(SchedStep("fence_proxy", "sDO"))
        if has_o_col:
            epi_pro_steps.extend((
                SchedStep("fence_proxy", "sO_qc"),
                SchedStep("tma_store_commit", "sO_qc", multiplicity=1),
                SchedStep("tma_store_wait", "sO_qc", wait_group=0),
            ))
        epi_pro = tuple(epi_pro_steps) + pro_sync
        dq_epi_steps: list[SchedStep] = [
            SchedStep("wait", "dq"),
            SchedStep("tmem_load", "dq", multiplicity=2),
            SchedStep("wait_tmem_ld", "dq", multiplicity=1),
            SchedStep("release", "dq"),
        ]
        if has_mx and has_dq:
            dq_epi_steps.extend((
                SchedStep("fence_proxy", "dq_qr"),
                SchedStep("tma_store_commit", "dq_qr", multiplicity=2),
                SchedStep("fence_proxy", "dq_qc"),
                SchedStep("tma_store_commit", "dq_qc", multiplicity=1),
            ))
        elif has_mx:
            dq_epi_steps.extend((
                SchedStep("fence_proxy", "dq_qr"),
                SchedStep("tma_store_commit", "dq_qr", multiplicity=1),
                SchedStep("fence_proxy", "dq_qc"),
                SchedStep("tma_store_commit", "dq_qc", multiplicity=1),
            ))
        elif has_dq:
            dq_epi_steps.extend((
                SchedStep("fence_proxy", "dq"),
                SchedStep("tma_store_commit", "dq", multiplicity=1),
            ))
        dq_has_tma_st = has_o_col or has_mx or has_dq
        epi_sched = RoleSchedule(
            role="epilogue",
            prologue=epi_pro,
            per_tile=(),
            per_k=(
                SchedStep("wait", "dp"),
                SchedStep("wait", "s"),
                SchedStep("tmem_load", "dp", multiplicity=2),
                SchedStep("tmem_load", "s", multiplicity=2),
                SchedStep("wait_tmem_ld", "s", multiplicity=2),
                SchedStep("release", "dp"),
                SchedStep("release", "s"),
                SchedStep("acquire", "ds"),
                SchedStep("tmem_store", "ds", multiplicity=2),
                SchedStep("wait_tmem_st", "ds", multiplicity=2),
                SchedStep("commit", "ds"),
            ),
            per_tile_epilogue=tuple(dq_epi_steps),
            tail=(
                ((SchedStep("tma_store_wait", "dq_epi", wait_group=0),) if dq_has_tma_st else ())
                + (SchedStep("tail_drain", "ds"),)
                + tail_sync
            ),
        )
        bar_bytes = sum(c.bar_count * 8 for c in channels) + 256
        smem_bytes = 2 * q_tile_bytes + 2 * kv_stages * kv_tile_bytes + bar_bytes
        provenance = (("q", "static"), ("do", "static"), ("k", "static"), ("v", "static"))

    elif mode == "dkdv":
        has_dkdv = bool(lowp_spec.get("has_dkdv", True))
        has_mx = bool(lowp_spec.get("has_mx", False))
        has_dv_gain = bool(lowp_spec.get("has_dv_gain", False))
        tmem_cols = 256
        tmem_res = (
            TmemResident("tST", col_start=0, cols=64, dtype="f32", layout="acc", stages=1, alias_group="st_pt"),
            TmemResident("tPT", col_start=0, cols=32, dtype="f16", layout="operand_a", stages=1, alias_group="st_pt"),
            TmemResident("tDPT", col_start=64, cols=64, dtype="f32", layout="acc", stages=1, alias_group="dpt_dst"),
            TmemResident("tDST", col_start=64, cols=32, dtype="f16", layout="operand_a", stages=1, alias_group="dpt_dst"),
            TmemResident("tDV", col_start=128, cols=64, dtype="f32", layout="acc", stages=1),
            TmemResident("tDK", col_start=192, cols=64, dtype="f32", layout="acc", stages=1),
        )
        load_role = "tma" if dkdv_pure_tma else "load"
        channels = (
            Tcgen05Channel("q", "tma_to_mma" if q_tma else "threads_to_mma", load_role, ("mma",), kv_stages, "cta", kv_tile_bytes if q_tma else 0, 1, resource="sQ", stage_bytes=kv_tile_bytes),
            Tcgen05Channel("do", "tma_to_mma" if do_tma else "threads_to_mma", load_role, ("mma",), kv_stages, "cta", kv_tile_bytes if do_tma else 0, 1, resource="sDO", stage_bytes=kv_tile_bytes),
            Tcgen05Channel("st", "mma_to_threads", "mma", ("epilogue",), 1, "cta", 0, 1, resource="tST"),
            Tcgen05Channel("dpt", "mma_to_threads", "mma", ("epilogue",), 1, "cta", 0, 1, resource="tDPT"),
            Tcgen05Channel("pt", "threads_to_mma", "epilogue", ("mma",), 1, "cta", 0, 1, resource="tPT"),
            Tcgen05Channel("dst", "threads_to_mma", "epilogue", ("mma",), 1, "cta", 0, 1, resource="tDST"),
            Tcgen05Channel("dv", "mma_to_threads", "mma", ("epilogue",), 1, "cta", 0, 1, resource="tDV"),
            Tcgen05Channel("dk", "mma_to_threads", "mma", ("epilogue",), 1, "cta", 0, 1, resource="tDK"),
        )
        q_steps = (
            (SchedStep("acquire", "q"), SchedStep("issue_tma", "q", bytes=kv_tile_bytes, operand="q"), SchedStep("commit", "q"))
            if q_tma else
            (SchedStep("acquire", "q"), SchedStep("named_barrier", "load_q"), SchedStep("fence_proxy", "q"), SchedStep("commit", "q"))
        )
        do_steps = (
            (SchedStep("acquire", "do"), SchedStep("issue_tma", "do", bytes=kv_tile_bytes, operand="do"), SchedStep("commit", "do"))
            if do_tma else
            (SchedStep("acquire", "do"), SchedStep("named_barrier", "load_do"), SchedStep("fence_proxy", "do"), SchedStep("commit", "do"))
        )
        load_sched = RoleSchedule(
            role=load_role,
            prologue=(() if (k_tma and v_tma) else (SchedStep("fence_proxy", "sKV"),)) + pro_sync,
            per_tile=(),
            per_k=q_steps + do_steps,
            per_tile_epilogue=(),
            tail=(SchedStep("tail_drain", "q"), SchedStep("tail_drain", "do")) + tail_sync,
        )
        mma_sched = RoleSchedule(
            role="mma",
            prologue=pro_sync + (SchedStep("tmem_alloc", "tST"),),
            per_tile=(SchedStep("acquire", "dv"), SchedStep("acquire", "dk")),
            per_k=(
                SchedStep("wait", "q"),
                SchedStep("acquire", "st"),
                SchedStep("issue_mma", sources=("q",), dest="st"),
                SchedStep("commit", "st"),
                SchedStep("wait", "do"),
                SchedStep("acquire", "dpt"),
                SchedStep("issue_mma", sources=("do",), dest="dpt"),
                SchedStep("commit", "dpt"),
                SchedStep("wait", "pt"),
                SchedStep("issue_mma", sources=("pt", "do"), dest="dv"),
                SchedStep("release", "pt"),
                SchedStep("release", "do"),
                SchedStep("wait", "dst"),
                SchedStep("issue_mma", sources=("dst", "q"), dest="dk"),
                SchedStep("release", "dst"),
                SchedStep("release", "q"),
            ),
            per_tile_epilogue=(SchedStep("commit", "dv"), SchedStep("commit", "dk")),
            tail=(
                SchedStep("tail_drain", "st"),
                SchedStep("tail_drain", "dpt"),
                SchedStep("tail_drain", "dv"),
                SchedStep("tail_drain", "dk"),
            ) + tail_sync + (SchedStep("tmem_dealloc", "tST"),),
        )
        epi_pro = ((SchedStep("fence_proxy", "sV"),) if (do_tma_bf16 and lowp_spec["v_dt"] != dt.bf16) else ()) + pro_sync
        dkdv_epi_steps: list[SchedStep] = [
            SchedStep("wait", "dk"),
            SchedStep("tmem_load", "dk", multiplicity=2),
            SchedStep("wait_tmem_ld", "dk", multiplicity=1),
            SchedStep("release", "dk"),
        ]
        if has_mx and has_dkdv:
            dkdv_epi_steps.extend((
                SchedStep("fence_proxy", "dk_qr"),
                SchedStep("tma_store_commit", "dk_qr", multiplicity=2),
                SchedStep("fence_proxy", "dk_qc"),
                SchedStep("tma_store_commit", "dk_qc", multiplicity=1),
            ))
        elif has_mx:
            dkdv_epi_steps.extend((
                SchedStep("fence_proxy", "dk_qr"),
                SchedStep("tma_store_commit", "dk_qr", multiplicity=1),
                SchedStep("fence_proxy", "dk_qc"),
                SchedStep("tma_store_commit", "dk_qc", multiplicity=1),
            ))
        elif has_dkdv:
            dkdv_epi_steps.extend((
                SchedStep("fence_proxy", "dk"),
                SchedStep("tma_store_commit", "dk", multiplicity=1),
            ))
        dkdv_epi_steps.extend((
            SchedStep("wait", "dv"),
            SchedStep("tmem_load", "dv", multiplicity=2),
            SchedStep("wait_tmem_ld", "dv", multiplicity=1),
            SchedStep("release", "dv"),
        ))
        if has_mx and has_dkdv and has_dv_gain:
            dkdv_epi_steps.extend((
                SchedStep("fence_proxy", "dv"),
                SchedStep("tma_store_commit", "dv", multiplicity=1),
                SchedStep("fence_proxy", "dv_qr"),
                SchedStep("tma_store_commit", "dv_qr", multiplicity=1),
                SchedStep("fence_proxy", "dv_qc"),
                SchedStep("tma_store_commit", "dv_qc", multiplicity=1),
            ))
        elif has_mx and has_dkdv:
            dkdv_epi_steps.extend((
                SchedStep("fence_proxy", "dv_qr"),
                SchedStep("tma_store_commit", "dv_qr", multiplicity=2),
                SchedStep("fence_proxy", "dv_qc"),
                SchedStep("tma_store_commit", "dv_qc", multiplicity=1),
            ))
        elif has_mx:
            dkdv_epi_steps.extend((
                SchedStep("fence_proxy", "dv_qr"),
                SchedStep("tma_store_commit", "dv_qr", multiplicity=1),
                SchedStep("fence_proxy", "dv_qc"),
                SchedStep("tma_store_commit", "dv_qc", multiplicity=1),
            ))
        elif has_dkdv:
            dkdv_epi_steps.extend((
                SchedStep("fence_proxy", "dv"),
                SchedStep("tma_store_commit", "dv", multiplicity=1),
            ))
        dkdv_has_tma_st = has_mx or has_dkdv
        epi_sched = RoleSchedule(
            role="epilogue",
            prologue=epi_pro,
            per_tile=(),
            per_k=(
                SchedStep("wait", "st"),
                SchedStep("tmem_load", "st", multiplicity=2),
                SchedStep("wait_tmem_ld", "st", multiplicity=1),
                SchedStep("acquire", "pt"),
                SchedStep("tmem_store", "pt", multiplicity=2),
                SchedStep("wait_tmem_st", "pt", multiplicity=1),
                SchedStep("release", "st"),
                SchedStep("commit", "pt"),
                SchedStep("wait", "dpt"),
                SchedStep("acquire", "dst"),
                SchedStep("tmem_load", "dpt", multiplicity=2),
                SchedStep("wait_tmem_ld", "dpt", multiplicity=2),
                SchedStep("tmem_store", "dst", multiplicity=2),
                SchedStep("wait_tmem_st", "dst", multiplicity=1),
                SchedStep("release", "dpt"),
                SchedStep("commit", "dst"),
            ),
            per_tile_epilogue=tuple(dkdv_epi_steps),
            tail=(
                ((SchedStep("tma_store_wait", "dkdv_epi", wait_group=0),) if dkdv_has_tma_st else ())
                + (SchedStep("tail_drain", "pt"), SchedStep("tail_drain", "dst"))
                + tail_sync
            ),
        )
        bar_bytes = sum(c.bar_count * 8 for c in channels) + 1536 + 256
        smem_bytes = 2 * q_tile_bytes + 2 * kv_stages * kv_tile_bytes + bar_bytes
        provenance = (("k", "static"), ("v", "static"), ("q", "static"), ("do", "static"))

    else:
        raise EmitError(
            "E-SELECT",
            f"unsupported tcgen05 attn_lowp mode {mode!r}",
            getattr(prog, "where", None),
            "use 'forward', 'dq_saved', or 'dkdv'",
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
        family="attention",
        meta=(("attn_lowp", True), ("mode", mode), ("bm", 128), ("bn", 64), ("bd", 64), ("kv_stages", kv_stages)),
    )
