# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for Rust runtime polish (``sleek._native`` / ``sleek.cuda``) and
clean-room Blackwell 512-column TMEM accumulator buffering & overlap planning."""
from __future__ import annotations

import ctypes
import inspect
import os
import subprocess
import sys

import pytest

import sleek.cuda as scuda
import sleek.dsl as dsl
from sleek import _native
from sleek.dsl import EmitError, TmemAuxRequest, TmemBufferPlan, plan_tmem_layout
from sleek.dsl._core.ws import RoleSchedule, SchedStep, Tcgen05Channel, Tcgen05Spec, pack_roles


def test_tmem_plan_disjoint_and_overlapped_blackwell_512():
    """2-stage N=128 fits disjoint; 2-stage N=256 + 64-col SF automatically solves minimal overlap <= 512."""
    # Case 1: 2-stage 128-col accumulator + 32-col SFA + 32-col SFB -> 320 cols disjoint (alloc=512)
    p_disjoint = plan_tmem_layout(
        acc_cols=128,
        acc_stages=2,
        epilogue_subtile_cols=32,
        aux_requests=(
            TmemAuxRequest("sfa", 32, dtype="e8m0", layout="scale", align_cols=16),
            TmemAuxRequest("sfb", 32, dtype="e8m0", layout="scale", align_cols=16),
        ),
    )
    assert isinstance(p_disjoint, TmemBufferPlan)
    assert p_disjoint.mode == "disjoint" and not p_disjoint.uses_overlap
    assert p_disjoint.overlap_cols == 0 and p_disjoint.drain_subtiles_before_reuse == 0
    assert p_disjoint.acc_span_cols == 256 and p_disjoint.used_cols == 320 and p_disjoint.alloc_cols == 512
    assert p_disjoint.free_cols == 192
    res_d = p_disjoint.to_residents()
    assert [r.name for r in res_d] == ["acc", "sfa", "sfb"]
    assert res_d[1].col_start == 256 and res_d[2].col_start == 288

    # Case 2: 2-stage 256-col accumulator + 32-col SFA + 32-col SFB -> disjoint=576 > 512,
    # minimal overlap = 64 cols (2 epilogue subtiles of 32 cols) -> acc_span=448, total=512!
    p_ov = plan_tmem_layout(
        acc_cols=256,
        acc_stages=2,
        epilogue_subtile_cols=32,
        aux_requests=(
            TmemAuxRequest("sfa", 32, dtype="e8m0", layout="scale", align_cols=16),
            TmemAuxRequest("sfb", 32, dtype="e8m0", layout="scale", align_cols=16),
        ),
    )
    assert p_ov.mode == "overlapped" and p_ov.uses_overlap
    assert p_ov.overlap_cols == 64
    assert p_ov.drain_subtiles_before_reuse == 2
    assert p_ov.acc_slots[0].col_start == 0 and p_ov.acc_slots[0].col_end == 256
    assert p_ov.acc_slots[1].col_start == 192 and p_ov.acc_slots[1].col_end == 448
    assert p_ov.acc_span_cols == 448 and p_ov.used_cols == 512 and p_ov.alloc_cols == 512
    assert "drain >= 2 subtile(s)" in p_ov.explain()

    res_ov = p_ov.to_residents()
    assert [(r.name, r.col_start, r.col_end, r.alias_group) for r in res_ov] == [
        ("acc_0", 0, 256, "acc_overlap"),
        ("acc_1", 192, 448, "acc_overlap"),
        ("sfa", 448, 480, ""),
        ("sfb", 480, 512, ""),
    ]

    # Verify materialized residents pass full Tcgen05Spec structural + uncapped Peled-POR BFS!
    spec_disjoint = Tcgen05Spec(
        name="r52_disjoint_check",
        target="sm_100f",
        cta_group=2,
        cluster_shape=(2, 1, 1),
        roles=pack_roles([("epi", "epilogue", 4, 240), ("mma", "mma", 1, 24)]),
        channels=(Tcgen05Channel(name="acc_ch", kind="mma_to_threads", producer_role="mma", consumer_roles=("epi",), stages=2, resource="acc"),),
        schedules=(
            RoleSchedule(
                role="mma",
                prologue=(SchedStep("tmem_alloc", target="acc"), SchedStep("cluster_sync")),
                per_tile=(
                    SchedStep("acquire", target="acc_ch"),
                    SchedStep("issue_mma", target="acc"),
                    SchedStep("commit", target="acc_ch"),
                ),
                tail=(
                    SchedStep("tail_drain", target="acc_ch"),
                    SchedStep("cluster_sync"),
                    SchedStep("tmem_dealloc", target="acc"),
                    SchedStep("cluster_sync"),
                ),
            ),
            RoleSchedule(
                role="epi",
                prologue=(SchedStep("cluster_sync"),),
                per_tile=(
                    SchedStep("wait", target="acc_ch"),
                    SchedStep("tmem_load", target="acc"),
                    SchedStep("wait_tmem_ld"),
                    SchedStep("release", target="acc_ch"),
                ),
                tail=(SchedStep("cluster_sync"), SchedStep("cluster_sync")),
            ),
        ),
        tmem_cols=p_disjoint.alloc_cols,
        tmem_residents=res_d,
    )
    rep_d = spec_disjoint.verify()
    assert rep_d["ok"] and not rep_d["bfs"]["truncated"]

    # And overlapped residents pass with explicit stage barrier; unsynchronized 2-stage overwrite is caught by POR!
    spec_ov = Tcgen05Spec(
        name="r52_overlap_check",
        target="sm_100f",
        cta_group=2,
        cluster_shape=(2, 1, 1),
        roles=pack_roles([("epi", "epilogue", 4, 240), ("mma", "mma", 1, 24)]),
        channels=(Tcgen05Channel(name="acc_ch", kind="mma_to_threads", producer_role="mma", consumer_roles=("epi",), stages=1, resource="acc_0"),),
        schedules=(
            RoleSchedule(
                role="mma",
                prologue=(SchedStep("tmem_alloc", target="acc_0"), SchedStep("cluster_sync")),
                per_tile=(
                    SchedStep("acquire", target="acc_ch"),
                    SchedStep("issue_mma", target="acc_0"),
                    SchedStep("commit", target="acc_ch"),
                ),
                tail=(
                    SchedStep("tail_drain", target="acc_ch"),
                    SchedStep("cluster_sync"),
                    SchedStep("tmem_dealloc", target="acc_0"),
                    SchedStep("cluster_sync"),
                ),
            ),
            RoleSchedule(
                role="epi",
                prologue=(SchedStep("cluster_sync"),),
                per_tile=(
                    SchedStep("wait", target="acc_ch"),
                    SchedStep("tmem_load", target="acc_0"),
                    SchedStep("wait_tmem_ld"),
                    SchedStep("release", target="acc_ch"),
                ),
                tail=(SchedStep("cluster_sync"), SchedStep("cluster_sync")),
            ),
        ),
        tmem_cols=p_ov.alloc_cols,
        tmem_residents=res_ov,
    )
    rep_ov = spec_ov.verify()
    assert rep_ov["ok"] and not rep_ov["bfs"]["truncated"]


def test_tmem_plan_refuses_infeasible_and_disabled_overlap():
    """Refuses >512 when overlap is disabled or physically impossible even with maximum overlap."""
    with pytest.raises(EmitError, match="disjoint TMEM layout needs"):
        plan_tmem_layout(
            acc_cols=256,
            acc_stages=2,
            epilogue_subtile_cols=32,
            aux_requests=(TmemAuxRequest("sfa", 32, dtype="e8m0"),),
            allow_overlap=False,
        )
    with pytest.raises(EmitError, match="infeasible even with maximum 2-stage overlap"):
        plan_tmem_layout(
            acc_cols=256,
            acc_stages=2,
            epilogue_subtile_cols=64,
            aux_requests=(TmemAuxRequest("huge", 256, dtype="f32"),),
            allow_overlap=True,
        )
    with pytest.raises(EmitError, match="multiple of epilogue_subtile_cols"):
        plan_tmem_layout(acc_cols=100, acc_stages=2, epilogue_subtile_cols=32)


def test_tmem_plan_lazy_export_is_pure_stdlib():
    """Resolving ``plan_tmem_layout`` from ``sleek.dsl`` loads zero third-party packages."""
    code = (
        "import sys\n"
        "from sleek.dsl import TmemAuxRequest, TmemBufferPlan, plan_tmem_layout\n"
        "p = plan_tmem_layout(256, 2, epilogue_subtile_cols=32, aux_requests=(TmemAuxRequest('sf', 64),))\n"
        "assert p.uses_overlap and p.overlap_cols == 64 and p.used_cols == 512\n"
        "bad = [m for m in ('numpy', 'torch', 'cutlass', 'modal') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    env = dict(os.environ)
    env["SLEEK_DSL_BLOCK"] = "torch"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_centry_batch_executes_in_order_and_short_circuits():
    """``_native.CEntryBatch`` executes C entry points in one tight Rust loop and short-circuits on error."""
    CFUNC = ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int32)
    log: list[tuple[int, int]] = []

    def make_cb(tag: int, rc: int):
        @CFUNC
        def _cb(argv, n):
            assert n == 2
            stream_val = ctypes.cast(argv[0], ctypes.POINTER(ctypes.c_uint64)).contents.value
            ret_ptr = ctypes.cast(argv[1], ctypes.POINTER(ctypes.c_int32))
            log.append((tag, int(stream_val)))
            ret_ptr.contents.value = rc

        return _cb

    cbs = [make_cb(1, 0), make_cb(2, 0), make_cb(3, 7), make_cb(4, 0)]
    slots = []
    entries = []
    for cb in cbs:
        s_slot = ctypes.c_uint64(1234)
        r_slot = ctypes.c_int32(-1)
        argv = (ctypes.c_void_p * 2)(ctypes.addressof(s_slot), ctypes.addressof(r_slot))
        addr = ctypes.cast(cb, ctypes.c_void_p).value
        ent = _native.CEntry(addr, ctypes.addressof(argv), 2, ctypes.addressof(s_slot), ctypes.addressof(r_slot))
        slots.append((cb, s_slot, r_slot, argv))
        entries.append(ent)

    # All-OK batch
    batch_ok = _native.CEntryBatch(entries[:2])
    assert len(batch_ok) == 2
    assert batch_ok() == 0
    assert log == [(1, 0), (2, 0)]

    # Batch with failure at index 2 must short-circuit before index 3
    log.clear()
    batch_fail = _native.CEntryBatch(entries)
    assert len(batch_fail) == 4
    assert batch_fail() == 7
    assert [t for t, _ in log] == [1, 2, 3]


def test_sleek_cuda_surface_and_zero_cuda_python_l2_window():
    """``sleek.cuda`` exposes native L2 persistence (zero ``cuda-python``), ``upload``, ``replay_n``, and peak reset."""
    assert hasattr(_native, "set_l2_persist_window")
    assert hasattr(_native, "reset_l2_persist_window")
    assert hasattr(_native, "CEntryBatch")
    assert hasattr(scuda, "reset_peak_memory_stats")
    assert hasattr(scuda, "empty_cache")
    assert hasattr(scuda, "l2_persist_window")
    assert hasattr(scuda.CUDAGraph, "upload")
    assert hasattr(scuda.CUDAGraph, "replay_n")
    # Ensure l2_persist_window no longer imports cuda.bindings.driver
    src = inspect.getsource(scuda.l2_persist_window)
    assert "cuda.bindings" not in src
    assert "_native.set_l2_persist_window" in src
    # Calling l2_persist_window with num_bytes=0 is a safe CPU no-op
    with scuda.l2_persist_window(0, 0):
        pass
    # Uncaptured CUDAGraph upload/replay_n fail loudly
    g = scuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="not been captured"):
        g.upload()
    with pytest.raises(RuntimeError, match="not been captured"):
        g.replay_n(0)
    assert "plan_tmem_layout" in dsl.__all__
