# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for full ``sleek.autograd`` GPU op lowering, ``StepGraphRunner.replay_n``,
and vectorized 64-bit software-pipelined ``MXFP4``/``NVFP4`` grouped GEMM scale loader emission."""

import inspect

import numpy as np

import sleek.autograd as ag
from sleek.autograd import _gpu as ag_gpu
from sleek.dsl import BF16, E2M1, artefacts, dims, ex, kernel
from sleek.graph.runner import StepGraphRunner


def test_grouped_fp4_emits_u64_pipelined_sf_loader_and_keeps_fallback():
    """``MXFP4`` (``k_chunks=2``) and ``NVFP4`` (``k_chunks=4``) emit vectorized 64-bit software-pipelined
    scale loaders plus ragged ``elif ks_aligned4:`` fallback without changing ``MXFP8``."""
    TK, K = dims(TK=1024, K=512)

    @kernel(name="t_mxfp4_sf64", target="sm_100f")
    def p_mxfp4(a: E2M1[TK, K]):
        return {"y": BF16(ex.grouped_matmul(a, mode="var_m", precision="mxfp4"))}

    @kernel(name="t_nvfp4_sf64", target="sm_100f")
    def p_nvfp4(a: E2M1[TK, K]):
        return {"y": BF16(ex.grouped_matmul(a, mode="var_m", precision="nvfp4"))}

    for prog, align_mask, pad_hex, align_bytes, expect_k3 in (
        (p_mxfp4, "cutlass.Int32(7)", "0x7f7f7f7f", "assumed_align=8", False),
        (p_nvfp4, "cutlass.Int32(15)", "0x38383838", "assumed_align=16", True),
    ):
        art = artefacts(prog, check_lock=False)
        mod = art.module
        assert align_bytes in mod
        assert "cute.autovec_copy(g_v_a0, r_sf_a0)" in mod
        assert align_mask in mod
        assert pad_hex in mod
        assert "if ks_aligned_v:" in mod
        assert "elif ks_aligned4:" in mod
        assert ("r_sf_a0[3]" in mod) is expect_k3


def test_autograd_bias_matmul_sub_div_and_rmsnorm_dgamma_gradcheck():
    """Pure-CPU float64 finite-difference check for ``rms_norm`` (incl. ``d_gamma``),
    ``linear(..., bias=b)`` (incl. ``d_bias``), ``matmul``, ``sub``, and ``div``."""

    def full_fn(x, gamma, w1, b1, w2, scale_den, target):
        h = ag.rms_norm(x, gamma, eps=1e-5)
        h = ag.silu(ag.linear(h, w1, bias=b1))
        y = (ag.matmul(h, w2) - x) / scale_den
        return ag.mse_loss(y, target)

    step = ag.value_and_grad(
        full_fn,
        specs={
            "x": ((8, 12), "float32"),
            "gamma": ((12,), "float32"),
            "w1": ((16, 12), "float32"),
            "b1": ((16,), "float32"),
            "w2": ((16, 12), "float32"),
            "scale_den": ((8, 12), "float32"),
            "target": ((8, 12), "float32"),
        },
        argnums=(0, 1, 2, 3, 4, 5),
    )
    rng = np.random.default_rng(53)
    inputs = {
        "x": (rng.standard_normal((8, 12)) * 0.4).astype(np.float32),
        "gamma": (1.0 + 0.1 * rng.standard_normal((12,))).astype(np.float32),
        "w1": (rng.standard_normal((16, 12)) * 0.25).astype(np.float32),
        "b1": (rng.standard_normal((16,)) * 0.1).astype(np.float32),
        "w2": (rng.standard_normal((16, 12)) * 0.25).astype(np.float32),
        "scale_den": (1.5 + 0.3 * rng.random((8, 12))).astype(np.float32),
        "target": (rng.standard_normal((8, 12)) * 0.4).astype(np.float32),
    }
    rep = step.check_grad(inputs, eps=1e-5, rtol=1e-4, atol=1e-5, max_samples_per_param=24)
    assert rep.passed, rep.explain()


def test_step_graph_runner_uploads_graph_and_exposes_replay_n():
    """``StepGraphRunner.capture()`` pre-uploads the CUDA Graph and exposes ``replay_n``."""
    assert hasattr(StepGraphRunner, "replay_n")
    assert hasattr(ag_gpu.GpuAutogradRunner, "replay_n")
    src = inspect.getsource(StepGraphRunner.capture)
    assert "g.upload(cap)" in src
