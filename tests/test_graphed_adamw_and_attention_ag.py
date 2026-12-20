# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for CUDA-Graph-capturable AdamW state management and sleek.autograd attention gradcheck."""
import numpy as np

import sleek.autograd as ag


def test_cpu_attention_autograd_causal_softcap_gqa_gradcheck():
    def attn_loss(q, k, v):
        o = ag.attention(q, k, v, causal=True, softcap=50.0)
        return ag.mean_all(o * o)

    step = ag.value_and_grad(
        attn_loss,
        specs={
            "q": ((1, 4, 8, 16), "float32"),
            "k": ((1, 2, 8, 16), "float32"),
            "v": ((1, 2, 8, 16), "float32"),
        },
        argnums=(0, 1, 2),
        name="pub_attn_gqa_check",
    )
    rng = np.random.default_rng(560)
    inp = {
        "q": (rng.standard_normal((1, 4, 8, 16)) * 0.3).astype(np.float32),
        "k": (rng.standard_normal((1, 2, 8, 16)) * 0.3).astype(np.float32),
        "v": (rng.standard_normal((1, 2, 8, 16)) * 0.3).astype(np.float32),
    }
    rep = step.check_grad(inp, eps=1e-4, rtol=1e-3, atol=1e-5, max_samples_per_param=24)
    assert rep.passed, rep.explain()


def test_cpu_adamw_set_lr_and_reset_step_state():
    rng = np.random.default_rng(561)
    p = {"w": (rng.standard_normal((8, 8)) * 0.2).astype(np.float32)}
    g = {"w": (rng.standard_normal((8, 8)) * 0.1).astype(np.float32)}
    opt = ag.AdamW(p, lr=1e-2)
    opt.step(g)
    assert opt.step_count == 1
    opt.set_lr(2e-3)
    assert opt.lr == 2e-3
    opt.step(g)
    assert opt.step_count == 2
    opt.reset_step_state()
    assert opt.step_count == 0
