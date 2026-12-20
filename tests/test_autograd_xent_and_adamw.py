# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for sleek.autograd reshape, log, sum_all, cross_entropy, and static-arena AdamW."""
import numpy as np

import sleek.autograd as ag


def test_cpu_reshape_log_sum_xent_and_adamw_gradcheck():
    def fn(x, w, b, targets):
        x2 = ag.reshape(x, (8, 16))
        h = ag.log(ag.exp(ag.neg(ag.neg(x2))) + 0.0 * x2)
        logits = ag.linear(h, w, b)
        return ag.scale(ag.cross_entropy(logits, targets), 1.5)

    step = ag.value_and_grad(
        fn,
        specs={
            "x": ((2, 4, 16), "float32"),
            "w": ((12, 16), "float32"),
            "b": ((12,), "float32"),
            "targets": ((8,), "int32"),
        },
        argnums=(0, 1, 2),
        name="pub_cpu_lm_check",
    )
    rng = np.random.default_rng(55)
    inp = {
        "x": (rng.standard_normal((2, 4, 16)) * 0.4).astype(np.float32),
        "w": (rng.standard_normal((12, 16)) * 0.2).astype(np.float32),
        "b": (rng.standard_normal((12,)) * 0.1).astype(np.float32),
        "targets": rng.integers(0, 12, size=(8,), dtype=np.int32),
    }
    rep = step.check_grad(inp, eps=1e-4, rtol=1e-3, atol=1e-5, max_samples_per_param=24)
    assert rep.passed, rep.explain()

    params = {"w": inp["w"].copy(), "b": inp["b"].copy()}
    opt = ag.AdamW(params, lr=5e-2, weight_decay=0.01)
    assert "AdamW(" in opt.explain()
    losses = []
    for _ in range(10):
        loss, grads = step.run_numpy({**inp, **params})
        losses.append(loss)
        opt.step(grads)
    assert losses[-1] < losses[0] * 0.5, f"expected loss drop, got {losses[0]:.4f} -> {losses[-1]:.4f}"


def test_cpu_sum_all_and_mean_all_gradcheck():
    def fn(x):
        r = ag.reshape(x, (4, -1))
        return ag.mean_all(ag.neg(ag.log(ag.exp(r))))

    step = ag.value_and_grad(fn, specs={"x": ((2, 2, 8), "float32")}, argnums=(0,), name="pub_mean_log")
    rng = np.random.default_rng(56)
    inp = {"x": (rng.standard_normal((2, 2, 8)) * 0.4).astype(np.float32)}
    rep = step.check_grad(inp, eps=1e-4, rtol=1e-3, atol=1e-5, max_samples_per_param=16)
    assert rep.passed, rep.explain()
