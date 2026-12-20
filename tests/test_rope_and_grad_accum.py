# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for sleek.autograd.rope, rope_cos_sin, and gradient accumulation APIs."""
import numpy as np
import pytest

import sleek.autograd as ag


def test_rope_cos_sin_and_inverse_property():
    cos, sin = ag.rope_cos_sin(seq_len=16, head_dim=32, theta=10000.0)
    assert cos.shape == (16, 16) and cos.dtype == np.float32
    assert sin.shape == (16, 16) and sin.dtype == np.float32
    np.testing.assert_allclose(cos**2 + sin**2, 1.0, atol=1e-6)
    np.testing.assert_allclose(cos[0], 1.0, atol=1e-6)
    np.testing.assert_allclose(sin[0], 0.0, atol=1e-6)

    rng = np.random.default_rng(600)
    x = rng.standard_normal((2, 3, 16, 32)).astype(np.float32)

    def _roundtrip_mse(x_v, c_v, s_v):
        y = ag.rope(x_v, c_v, s_v)
        x_back = ag.rope(y, c_v, -s_v)
        diff = x_back - x_v
        return ag.mean_all(diff * diff)

    step = ag.value_and_grad(
        _roundtrip_mse,
        specs={
            "x": ((2, 3, 16, 32), "float32"),
            "c": ((16, 16), "float32"),
            "s": ((16, 16), "float32"),
        },
        argnums=(0,),
        name="rope_inverse_check",
    )
    loss, grads = step.run_numpy({"x": x, "c": cos, "s": sin})
    assert float(loss) < 1e-11
    assert float(np.max(np.abs(grads["x"]))) < 1e-5

    with pytest.raises(ValueError, match="even"):
        ag.rope_cos_sin(seq_len=8, head_dim=15)


@pytest.mark.parametrize(
    "shape,seq_len,head_dim",
    [
        ((8, 16), 8, 16),
        ((2, 6, 12), 6, 12),
        ((2, 3, 5, 8), 5, 8),
    ],
)
def test_rope_cpu_gradcheck_2d_3d_4d(shape, seq_len, head_dim):
    rng = np.random.default_rng(601 + len(shape))
    x = (rng.standard_normal(shape) * 0.5).astype(np.float32)
    w = (rng.standard_normal(shape) * 0.4).astype(np.float32)
    cos, sin = ag.rope_cos_sin(seq_len, head_dim)

    def _loss(x_v, c_v, s_v, w_v):
        y = ag.rope(x_v, c_v, s_v)
        return ag.mean_all(y * w_v)

    step = ag.value_and_grad(
        _loss,
        specs={
            "x": (shape, "float32"),
            "c": ((seq_len, head_dim // 2), "float32"),
            "s": ((seq_len, head_dim // 2), "float32"),
            "w": (shape, "float32"),
        },
        argnums=(0, 1, 2),
        name=f"rope_gradcheck_{len(shape)}d",
    )
    rep = step.check_grad(
        {"x": x, "c": cos, "s": sin, "w": w},
        eps=1e-4,
        rtol=1e-3,
        atol=1e-5,
        max_samples_per_param=24,
    )
    assert rep.passed, rep.explain()


def test_grad_accum_runner_methods_exposed():
    for method in ("capture_accum_step", "accum_step", "apply_accum", "zero_accum"):
        assert hasattr(ag.GpuAutogradRunner, method), f"missing {method}"
