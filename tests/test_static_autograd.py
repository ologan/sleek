# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for Sleek-style static autograd (``sleek.autograd``) and ``use_tuned`` workflow automation."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from sleek import autograd as ag
from sleek.remote.tune import TuneCache


def test_residual_swiglu_mlp_gradcheck_and_slab_savings():
    """Residual SwiGLU MLP with fan-out gradient accumulation passes float64 gradcheck and packs slabs."""

    def mlp_loss(x, gamma, w_gate, w_up, w_down, target):
        h = ag.rms_norm(x, gamma, eps=1e-5)
        act = ag.swiglu(ag.linear(h, w_gate), ag.linear(h, w_up))
        y = x + ag.linear(act, w_down)
        return ag.mse_loss(y, target)

    step = ag.value_and_grad(
        mlp_loss,
        specs={
            "x": ((8, 12), "float32"),
            "gamma": ((12,), "float32"),
            "w_gate": ((24, 12), "float32"),
            "w_up": ((24, 12), "float32"),
            "w_down": ((12, 24), "float32"),
            "target": ((8, 12), "float32"),
        },
        argnums=(0, 1, 2, 3, 4),
    )

    kinds = [m["kind"] for m in step.block_meta]
    assert "grad_accum" in kinds
    assert step.slab_plan.saved_bytes > 0
    step.slab_plan.verify_no_overlap()
    assert "AutogradStep('mlp_loss')" in step.explain()

    rng = np.random.default_rng(123)
    inputs = {
        "x": (rng.standard_normal((8, 12)) * 0.4).astype(np.float32),
        "gamma": (1.0 + 0.1 * rng.standard_normal((12,))).astype(np.float32),
        "w_gate": (rng.standard_normal((24, 12)) * 0.25).astype(np.float32),
        "w_up": (rng.standard_normal((24, 12)) * 0.25).astype(np.float32),
        "w_down": (rng.standard_normal((12, 24)) * 0.2).astype(np.float32),
        "target": (rng.standard_normal((8, 12)) * 0.4).astype(np.float32),
    }
    rep = step.check_grad(inputs, eps=1e-5, rtol=1e-4, atol=1e-5, max_samples_per_param=24)
    assert rep.passed, rep.explain()

    loss_val, grads = step.run_numpy(inputs)
    assert np.isfinite(loss_val) and loss_val > 0.0
    assert set(grads.keys()) == {"x", "gamma", "w_gate", "w_up", "w_down"}


def test_activations_broadcast_and_cross_entropy_gradcheck():
    """All elementwise activations, broadcasting, matmul, and cross-entropy pass float64 gradcheck."""

    def model_loss(x, w, b, targets):
        h = ag.gelu(ag.linear(x, w, bias=b))
        h = ag.relu2(h) + ag.silu(h) + ag.tanh(h) + ag.sigmoid(h) * 0.5
        return ag.cross_entropy(h, targets)

    step = ag.value_and_grad(
        model_loss,
        specs={
            "x": ((6, 8), "float32"),
            "w": ((10, 8), "float32"),
            "b": ((10,), "float32"),
            "targets": ((6,), "int32"),
        },
        argnums=(0, 1, 2),
    )

    rng = np.random.default_rng(7)
    inputs = {
        "x": (rng.standard_normal((6, 8)) * 0.5).astype(np.float32),
        "w": (rng.standard_normal((10, 8)) * 0.3).astype(np.float32),
        "b": (rng.standard_normal((10,)) * 0.1).astype(np.float32),
        "targets": np.array([0, 3, 7, 2, 9, 1], dtype=np.int32),
    }
    rep = step.check_grad(inputs, eps=1e-5, rtol=1e-4, atol=1e-5, max_samples_per_param=24)
    assert rep.passed, rep.explain()


def test_gqa_softcap_attention_and_custom_vjp_gradcheck():
    """4-D GQA causal softcap attention and ``custom_vjp`` compose cleanly and pass float64 gradcheck."""

    def cube_custom(x):
        xn = x.name

        def _fwd(ctx, outs):
            ctx[outs[0]][...] = (ctx[xn].astype(np.float64) ** 3).astype(ctx[outs[0]].dtype)

        def _bwd(ctx, douts, dins):
            if dins[0] is not None:
                xv = ctx[xn].astype(np.float64)
                ctx[dins[0]][...] = (ctx[douts[0]].astype(np.float64) * 3.0 * xv * xv).astype(ctx[dins[0]].dtype)

        (out,) = ag.custom_vjp(
            "cube",
            inputs=(x,),
            out_specs=(("cube", x.shape, x.dtype),),
            fwd_numpy=_fwd,
            bwd_numpy=_bwd,
        )
        return out

    def attn_loss(q, k, v):
        o = ag.attention(q, k, v, causal=True, softcap=20.0)
        return ag.mean_all(cube_custom(o))

    step = ag.value_and_grad(
        attn_loss,
        specs={
            "q": ((2, 4, 6, 8), "float32"),
            "k": ((2, 2, 6, 8), "float32"),
            "v": ((2, 2, 6, 8), "float32"),
        },
        argnums=(0, 1, 2),
    )
    rng = np.random.default_rng(19)
    inputs = {
        "q": (rng.standard_normal((2, 4, 6, 8)) * 0.4).astype(np.float32),
        "k": (rng.standard_normal((2, 2, 6, 8)) * 0.4).astype(np.float32),
        "v": (rng.standard_normal((2, 2, 6, 8)) * 0.4).astype(np.float32),
    }
    rep = step.check_grad(inputs, eps=1e-5, rtol=1e-4, atol=1e-5, max_samples_per_param=24)
    assert rep.passed, rep.explain()


def test_unused_wrt_input_gets_zero_grad():
    """An input listed in ``argnums`` that does not influence loss cleanly produces a zero gradient."""

    def f(x, unused):
        return ag.sum_all(x * x)

    step = ag.value_and_grad(f, specs={"x": ((4, 4), "float32"), "unused": ((4, 4), "float32")}, argnums=(0, 1))
    x = np.ones((4, 4), dtype=np.float32) * 3.0
    u = np.ones((4, 4), dtype=np.float32) * 5.0
    val, grads = step.run_numpy({"x": x, "unused": u})
    assert np.isclose(val, 16.0 * 9.0)
    assert np.allclose(grads["x"], 6.0)
    assert np.all(grads["unused"] == 0.0)


def test_tune_cache_find_best_and_atomic_store(tmp_path: Path):
    """``TuneCache.store`` writes atomically without stray temp files and ``find_best`` resolves winning pins."""
    tc = TuneCache(tmp_path)
    key = tc.make_key(core_hash="deadbeef1234", target="sm_100f", backend="modal:B200", dims={"M": 4096})
    tc.store(
        key,
        {
            "core_hash": "deadbeef1234",
            "target": "sm_100f",
            "backend": "modal:B200",
            "dims": {"M": 4096},
            "best_pins": {"tcgen05.cluster_shape_mn": [2, 1]},
        },
    )
    assert [p.suffix for p in tmp_path.iterdir()] == [".json"]
    hit = tc.find_best(core_hash="deadbeef1234", target="sm_100f")
    assert hit is not None and hit["best_pins"] == {"tcgen05.cluster_shape_mn": [2, 1]}
    assert tc.find_best(core_hash="deadbeef1234", target="sm_120a") is None


def test_sleek_autograd_zero_torch_isolation():
    """``import sleek.autograd`` and CPU tracing work cleanly under ``SLEEK_DSL_BLOCK=torch``."""
    code = (
        "import sys, numpy as np\n"
        "import sleek\n"
        "from sleek import autograd as ag\n"
        "s = ag.value_and_grad(lambda x: ag.sum_all(ag.silu(x)), specs={'x': ((4, 4), 'float32')})\n"
        "v, g = s.run_numpy({'x': np.ones((4, 4), dtype=np.float32)})\n"
        "assert 'torch' not in sys.modules and np.isfinite(v)\n"
    )
    env = dict(os.environ)
    env["SLEEK_DSL_BLOCK"] = "torch"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
