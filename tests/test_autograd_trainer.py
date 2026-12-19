# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for sleek.autograd.Trainer (CPU single-step, micro_steps accumulation, checkpoints, validation)."""
import numpy as np
import pytest

import sleek.autograd as ag


def test_trainer_cpu_single_step_and_checkpoint_resume(tmp_path):
    rng = np.random.default_rng(610)
    m, d, h = 8, 8, 8
    cos, sin = ag.rope_cos_sin(m, d)

    def loss_fn(x, y, cos_t, sin_t, w1, w2, b2):
        xr = ag.rope(x, cos_t, sin_t)
        u = ag.silu(ag.linear(xr, w1))
        return ag.cross_entropy(ag.linear(u, w2, b2), y)

    p0 = {
        "w1": (rng.standard_normal((h, d)) * 0.25).astype(np.float32),
        "w2": (rng.standard_normal((6, h)) * 0.25).astype(np.float32),
        "b2": np.zeros((6,), dtype=np.float32),
    }
    batches = [
        {
            "x": (rng.standard_normal((m, d)) * 0.5).astype(np.float32),
            "y": rng.integers(0, 6, size=(m,), dtype=np.int32),
        }
        for _ in range(8)
    ]

    p_ref = {k: v.copy() for k, v in p0.items()}
    tr_ref = ag.Trainer(
        loss_fn,
        params=p_ref,
        batch_specs={"x": ((m, d), "float32"), "y": ((m,), "int32")},
        static_inputs={"cos_t": cos, "sin_t": sin},
        lr=2e-2,
        max_grad_norm=1.0,
        warmup_steps=2,
        total_steps=8,
        min_lr=2e-3,
    )
    ref_losses = [tr_ref.step(b) for b in batches]
    info = tr_ref.summary()
    assert info["backend"] == "cpu" and info["step_count"] == 8 and info["num_params"] == 3

    p_res = {k: v.copy() for k, v in p0.items()}
    tr_res = ag.Trainer(
        loss_fn,
        params=p_res,
        batch_specs={"x": ((m, d), "float32"), "y": ((m,), "int32")},
        static_inputs={"cos_t": cos, "sin_t": sin},
        lr=2e-2,
        max_grad_norm=1.0,
        warmup_steps=2,
        total_steps=8,
        min_lr=2e-3,
    )
    for b in batches[:4]:
        tr_res.step(b)
    ckpt = tr_res.save(tmp_path / "tr.npz", meta={"step": 4})
    for v in p_res.values():
        v[...] = -50.0
    assert tr_res.load(ckpt) == {"step": 4}
    assert [tr_res.step(b) for b in batches[4:]] == ref_losses[4:]
    for k in p0:
        np.testing.assert_array_equal(p_res[k], p_ref[k])


def test_trainer_cpu_micro_steps_matches_full_batch_and_validation():
    rng = np.random.default_rng(611)
    m, d, h = 8, 8, 8
    cos, sin = ag.rope_cos_sin(m, d)

    def loss_fn(x, y, cos_t, sin_t, w1, w2):
        xr = ag.rope(x, cos_t, sin_t)
        return ag.cross_entropy(ag.linear(ag.silu(ag.linear(xr, w1)), w2), y)

    p0 = {
        "w1": (rng.standard_normal((h, d)) * 0.25).astype(np.float32),
        "w2": (rng.standard_normal((6, h)) * 0.25).astype(np.float32),
    }
    batches = [
        {
            "x": (rng.standard_normal((m, d)) * 0.5).astype(np.float32),
            "y": rng.integers(0, 6, size=(m,), dtype=np.int32),
        }
        for _ in range(4)
    ]

    p_full = {k: v.copy() for k, v in p0.items()}
    tr_full = ag.Trainer(
        loss_fn,
        params=p_full,
        batch_specs={"x": ((4 * m, d), "float32"), "y": ((4 * m,), "int32")},
        static_inputs={"cos_t": np.concatenate([cos] * 4, axis=0), "sin_t": np.concatenate([sin] * 4, axis=0)},
        lr=2e-2,
        max_grad_norm=1.0,
    )
    tr_full.step(
        {
            "x": np.concatenate([b["x"] for b in batches], axis=0),
            "y": np.concatenate([b["y"] for b in batches], axis=0),
        }
    )

    p_acc = {k: v.copy() for k, v in p0.items()}
    tr_acc = ag.Trainer(
        loss_fn,
        params=p_acc,
        batch_specs={"x": ((m, d), "float32"), "y": ((m,), "int32")},
        static_inputs={"cos_t": cos, "sin_t": sin},
        lr=2e-2,
        max_grad_norm=1.0,
        micro_steps=4,
    )
    tr_acc.step(batches)
    for k in p0:
        np.testing.assert_allclose(p_acc[k], p_full[k], rtol=1e-5, atol=1e-6)

    with pytest.raises(ValueError, match="not in params"):
        ag.Trainer(loss_fn, params=p0, batch_specs={"x": ((m, d), "float32")})
    with pytest.raises(ValueError, match="duplicate input"):
        ag.Trainer(loss_fn, params=p0, batch_specs={"w1": ((h, d), "float32")})
