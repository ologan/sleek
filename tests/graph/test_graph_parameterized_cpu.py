# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-CPU, torch-free tests for symbolic tracing, guards, liveness arena, chunking, and Modal 13.5.1."""
from __future__ import annotations

import pytest

import sleek
from sleek.graph import (
    ParameterizationError,
    ParameterizedGraph,
    SymInt,
    SymPtr,
    SymTensor,
    SymTraceContext,
    UnsafeConcretizationError,
    align_up,
    ceil_div,
    plan_liveness_arena,
    plan_progressive_chunks,
    sym_max,
    sym_min,
)
from sleek.graph.sym import (
    GUARD_DIVISIBLE,
    GUARD_EQ,
    GUARD_PTR_ALIGNED,
    SymExprCompiler,
)


def test_sym_int_arithmetic_simplification_and_guards():
    m = SymInt.input_dim(0, 128, name="M")
    n = SymInt.input_dim(1, 64, name="N")

    assert (m + 0) is m
    assert (m * 1) is m
    assert (m * 0).is_const and (m * 0).hint == 0
    assert ceil_div(m * n, 256).hint == (128 * 64 + 255) // 256
    assert align_up(m * 2, 512).hint == 512
    assert sym_min(m, n).hint == 64
    assert sym_max(m, n).hint == 128

    ctx = SymTraceContext(strict=True)
    with ctx:
        assert bool(m > 32) is True
        assert bool(n == 32) is False  # records negated guard (n != 32)
        ctx.guard_divisible(m, 16, reason="tma_tile")
        ctx.guard_int32(m * n, reason="i32_numel")

    descs = [g.describe() for g in ctx.guards]
    assert any("M > 32" in d for d in descs)
    assert any("N != 32" in d for d in descs)
    assert any("M % 16 == 0" in d for d in descs)
    assert any("int32_bounds" in d for d in descs)


def test_unsafe_concretization_detector_strict_vs_permissive():
    m = SymInt.input_dim(0, 100, name="M")
    p_dyn = SymPtr("input", 0, SymInt.const(0), 0x1000_0000, alignment=256, address_pinned=False, name="x")
    p_pin = SymPtr("input", 1, SymInt.const(0), 0x2000_0000, alignment=256, address_pinned=True, name="sym_buf")
    t_dyn = SymTensor(p_dyn, (m,), (SymInt.const(1),), sleek.float32, name="x")
    t_pin = SymTensor(p_pin, (SymInt.const(16),), (SymInt.const(1),), sleek.float32, name="sym_buf")

    # Strict mode refuses silent concretization of SymInt or non-pinned SymPtr
    strict_ctx = SymTraceContext(strict=True)
    with strict_ctx:
        with pytest.raises(UnsafeConcretizationError, match="int\\(SymInt\\)"):
            _ = int(m)
        with pytest.raises(UnsafeConcretizationError, match="index\\(SymInt\\)"):
            _ = range(m)  # type: ignore[arg-type]
        with pytest.raises(UnsafeConcretizationError, match="symbolic pointer"):
            _ = t_dyn.data_ptr()
        # StaticAddress / address_pinned buffers ARE allowed
        assert t_pin.data_ptr() == 0x2000_0000
        # Explicit guard_int succeeds and registers an equality guard
        assert strict_ctx.guard_int(m, reason="explicit") == 100
    assert any(g.kind == GUARD_EQ and g.reason == "explicit" for g in strict_ctx.guards)

    # Permissive mode specializes with a warning instead of raising
    perm_ctx = SymTraceContext(strict=False)
    with perm_ctx:
        assert int(m) == 100
    assert len(perm_ctx.warnings) == 1
    assert any(g.kind == GUARD_EQ for g in perm_ctx.guards)


def test_local_dispatch_scope_prevents_graph_cache_explosion():
    n = SymInt.input_dim(0, 1024, name="N")
    ctx = SymTraceContext(strict=True)
    with ctx:
        # Top-level meta guard
        assert bool(n > 0) is True
        # 8 independent ops with local alignment / vectorization checks stay isolated!
        scopes = []
        for k in range(8):
            with ctx.local_dispatch(f"layernorm_{k}") as scope:
                p = SymPtr("input", k, SymInt.const(0), 0x1000_0000 + k * 512, alignment=256, name=f"in{k}")
                ctx.guard_ptr_aligned(p, 32, reason="vec32")
                ctx.guard_divisible(n, 8, reason="vec8")
                scopes.append(scope)

    # Only 1 top-level graph guard (N > 0), NOT 2^8 local combinations!
    assert len(ctx.guards) == 1
    assert all(len(sc.guards) == 2 for sc in scopes)
    assert all(g.scope.startswith("local:layernorm_") for sc in scopes for g in sc.guards)
    assert any(g.kind == GUARD_PTR_ALIGNED for g in scopes[0].guards)
    assert any(g.kind == GUARD_DIVISIBLE for g in scopes[0].guards)


def test_sym_expr_compiler_two_phase_cse():
    m = SymInt.input_dim(0, 64, name="M")
    slot0 = SymInt.slot_ptr(0, 0x4000_0000, name="s0")

    comp = SymExprCompiler()
    # Emit same Phase-A subexpr twice -> CSE deduplicates to same register
    r1 = comp.emit_phase_a(align_up(m * 4, 512))
    r2 = comp.emit_phase_a(align_up(m * 4, 512))
    assert r1 == r2

    # SlotPtr forbidden in Phase A
    with pytest.raises(ParameterizationError, match="Phase-A"):
        comp.emit_phase_a(slot0 + 64)

    # SlotPtr permitted in Phase B
    ref_b = comp.emit_phase_b(slot0 + align_up(m * 4, 512))
    ops, split_idx = comp.finalize()
    resolved_b = comp.resolve(ref_b)
    assert resolved_b >= split_idx
    assert split_idx <= len(ops)
    # No SlotPtr (opcode 5) before split_idx
    assert all(op != 5 for op, _, _ in ops[:split_idx])


def test_liveness_arena_planner_reuses_disjoint_lifetimes():
    t = SymInt.input_dim(0, 1024, name="T")
    sz = t * 4  # 4096 bytes each
    # Chain of 6 intermediates: slot i written at op i, read at op i+1 -> peak live is 2 slots!
    interms = [(i, sz, i, i + 1) for i in range(6)]
    layout = plan_liveness_arena(interms, align_bytes=512)

    assert layout.color_count == 2
    assert layout.naive_hint_bytes == 6 * 4096
    assert layout.packed_hint_bytes == 2 * 4096
    assert layout.saved_pct == pytest.approx(66.666, abs=0.2)
    # Adjacent overlapping intermediates must NOT share the same offset
    for i in range(5):
        assert layout.slot_offsets[i].hint != layout.slot_offsets[i + 1].hint
    # Every offset is 512-byte aligned
    for off in layout.slot_offsets.values():
        assert off.hint % 512 == 0


def test_progressive_chunk_planner():
    assert plan_progressive_chunks(0, "auto") == []
    assert plan_progressive_chunks(8, "auto") == [(0, 8)]
    assert plan_progressive_chunks(24, "none") == [(0, 24)]
    assert plan_progressive_chunks(30, "auto") == [(0, 4), (4, 12), (12, 28), (28, 30)]
    assert plan_progressive_chunks(15, [3, 5]) == [(0, 3), (3, 8), (8, 15)]
    with pytest.raises(ValueError):
        plan_progressive_chunks(10, [0, 5])


def test_parameterized_graph_untraced_explain_and_polymorphic_dispatch():
    pg = ParameterizedGraph(lambda ctx, x: x, dynamic_dims={0: (0,)}, name="demo_pg")
    txt = sleek.explain(pg)
    assert "ParameterizedGraph('demo_pg'" in txt
    assert "not yet traced" in txt
    d = pg.to_dict()
    assert d["memory_mode"] == "liveness_arena"
    assert d["variants"] == []

    with pytest.raises(ValueError, match="memory_mode"):
        ParameterizedGraph(lambda ctx, x: x, memory_mode="static")


def test_modal_cuda_135_image_alignment():
    import importlib.util

    from sleek.remote import modal_backend

    assert modal_backend.DEFAULT_BASE_IMAGE == "nvidia/cuda:13.5.1-base-ubuntu24.04"
    if importlib.util.find_spec("sleek.remote._dev") is not None:
        from sleek.remote._dev import b200_runner, modal_harness

        assert b200_runner.B200_BASE_IMAGE == "nvidia/cuda:13.5.1-runtime-ubuntu24.04"
        assert modal_harness.DEFAULT_CUDA_IMAGE == "nvidia/cuda:13.5.1-runtime-ubuntu24.04"
