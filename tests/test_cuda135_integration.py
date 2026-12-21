# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-CPU tests for CUDA 13.5 graph integration upgrades (zero GPU, SLEEK_DSL_BLOCK=torch)."""
from __future__ import annotations

import numpy as np
import pytest

import sleek.autograd as ag
from sleek.graph import ParameterizationError
from sleek.graph.conditional import PTX_CONDITIONAL_KERNELS
from sleek.graph.parameterized import GraphTrace
from sleek.graph.sym import SymTraceContext


def test_pure_ptx_conditional_module_entries_and_sleek_ptx_clean():
    import sleek_ptx

    assert ".extern .func cudaGraphSetConditional" in PTX_CONDITIONAL_KERNELS
    for entry in (
        "sleek_set_cond_i32",
        "sleek_while_countdown",
        "sleek_while_decode_eos_init",
        "sleek_while_decode_eos",
    ):
        assert f".visible .entry {entry}" in PTX_CONDITIONAL_KERNELS
    reports = sleek_ptx.lint_text(PTX_CONDITIONAL_KERNELS)
    verdict = sleek_ptx.verdict(reports)
    assert verdict in ("pass", "vacuous"), f"unexpected sleek-ptx verdict: {verdict}"


def test_call_attention_rejects_non_compiled_attention():
    ctx = SymTraceContext(strict=True)
    trace = GraphTrace(ctx, [], {})
    with pytest.raises(ParameterizationError, match="CompiledAttention"):
        trace.call_attention(object(), None, None, None)  # type: ignore[arg-type]


def test_trainer_post_step_fn_cpu_zero_and_one_arg():
    rng = np.random.default_rng(80)
    w0 = (rng.standard_normal((8, 8)) * 0.2).astype(np.float32)
    x0 = (rng.standard_normal((4, 8)) * 0.2).astype(np.float32)

    def loss_fn(x, w):
        h = ag.linear(x, w)
        return ag.mean_all(h * h)

    # 1. 0-arg post_step_fn (re-normalises weight rows after AdamW step)
    called_0 = [0]
    w_a = w0.copy()

    def post_0():
        called_0[0] += 1
        norms = np.linalg.norm(w_a, axis=1, keepdims=True)
        w_a[:] = w_a / np.maximum(norms, 1e-12)

    tr0 = ag.Trainer(
        loss_fn,
        params={"w": w_a},
        batch_specs={"x": ((4, 8), "float32")},
        lr=1e-2,
        post_step_fn=post_0,
    )
    tr0.step({"x": x0})
    assert called_0[0] == 1
    np.testing.assert_allclose(np.linalg.norm(w_a, axis=1), np.ones(8), rtol=1e-5, atol=1e-5)

    # 2. 1-arg post_step_fn(trainer)
    called_1 = [0]
    w_b = w0.copy()

    def post_1(tr):
        assert isinstance(tr, ag.Trainer)
        called_1[0] += 1
        norms = np.linalg.norm(tr.params["w"], axis=1, keepdims=True)
        tr.params["w"][:] = tr.params["w"] / np.maximum(norms, 1e-12)

    tr1 = ag.Trainer(
        loss_fn,
        params={"w": w_b},
        batch_specs={"x": ((4, 8), "float32")},
        lr=1e-2,
        post_step_fn=post_1,
    )
    tr1.step({"x": x0})
    assert called_1[0] == 1
    np.testing.assert_allclose(w_a, w_b, rtol=1e-6, atol=1e-6)


def test_sleek_graph_lazy_exports_conditional_helpers():
    import sleek.graph as sg

    for name in (
        "SymFloat",
        "WhileGraphRunner",
        "DecodeWhileRunner",
        "build_while_graph",
        "build_decode_while_graph",
        "conditional_while_available",
    ):
        assert hasattr(sg, name), f"missing sleek.graph.{name}"
