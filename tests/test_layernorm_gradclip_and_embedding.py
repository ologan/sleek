# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for sleek.autograd layer_norm, global AdamW max_grad_norm clipping, cosine_lr, and deterministic embedding."""
import numpy as np

import sleek.autograd as ag


def test_cpu_layer_norm_with_and_without_bias_gradcheck():
    def ln_bias_loss(x, w, b):
        y = ag.layer_norm(x, w, b, eps=1e-5)
        return ag.mean_all(y * y)

    step = ag.value_and_grad(
        ln_bias_loss,
        specs={"x": ((6, 16), "float32"), "w": ((16,), "float32"), "b": ((16,), "float32")},
        argnums=(0, 1, 2),
        name="pub_ln_bias_check",
    )
    rng = np.random.default_rng(570)
    inp = {
        "x": (rng.standard_normal((6, 16)) * 0.5).astype(np.float32),
        "w": (rng.standard_normal((16,)) * 0.3 + 1.0).astype(np.float32),
        "b": (rng.standard_normal((16,)) * 0.2).astype(np.float32),
    }
    rep = step.check_grad(inp, eps=1e-4, rtol=1e-3, atol=1e-5, max_samples_per_param=24)
    assert rep.passed, rep.explain()

    def ln_nobias_loss(x, w):
        y = ag.layer_norm(x, w, eps=1e-5)
        return ag.mean_all(y * y)

    step2 = ag.value_and_grad(
        ln_nobias_loss,
        specs={"x": ((6, 16), "float32"), "w": ((16,), "float32")},
        argnums=(0, 1),
        name="pub_ln_nobias_check",
    )
    rep2 = step2.check_grad(
        {"x": inp["x"], "w": inp["w"]}, eps=1e-4, rtol=1e-3, atol=1e-5, max_samples_per_param=24
    )
    assert rep2.passed, rep2.explain()


def test_cpu_embedding_gradcheck_and_csr_segments():
    ids = np.array([3, 1, 3, 0, 5, 1, 3, 2], dtype=np.int32)
    offsets, pos = ag.prepare_embedding_segments(ids, vocab_size=8)
    assert offsets.shape == (9,) and offsets.dtype == np.int32
    assert pos.shape == (8,) and pos.dtype == np.int32
    assert int(offsets[0]) == 0 and int(offsets[-1]) == 8
    for tok in range(8):
        slice_pos = pos[offsets[tok] : offsets[tok + 1]]
        assert np.all(ids[slice_pos] == tok)

    def emb_loss(table, indices):
        h = ag.embedding(table, indices)
        return ag.mean_all(h * h)

    step = ag.value_and_grad(
        emb_loss,
        specs={"table": ((8, 12), "float32"), "indices": ((8,), "int32")},
        argnums=(0,),
        name="pub_emb_check",
    )
    rng = np.random.default_rng(571)
    inp = {
        "table": (rng.standard_normal((8, 12)) * 0.4).astype(np.float32),
        "indices": ids,
    }
    rep = step.check_grad(inp, eps=1e-4, rtol=1e-3, atol=1e-5, max_samples_per_param=32)
    assert rep.passed, rep.explain()


def test_cpu_adamw_global_max_grad_norm_and_cosine_lr():
    # Cosine LR schedule properties
    assert np.isclose(ag.cosine_lr(0, warmup_steps=4, total_steps=20, max_lr=1e-2, min_lr=1e-4), 1e-2 / 4)
    assert np.isclose(ag.cosine_lr(3, warmup_steps=4, total_steps=20, max_lr=1e-2, min_lr=1e-4), 1e-2)
    assert ag.cosine_lr(12, warmup_steps=4, total_steps=20, max_lr=1e-2, min_lr=1e-4) > ag.cosine_lr(
        19, warmup_steps=4, total_steps=20, max_lr=1e-2, min_lr=1e-4
    )
    assert np.isclose(ag.cosine_lr(20, warmup_steps=4, total_steps=20, max_lr=1e-2, min_lr=1e-4), 1e-4)

    # Clipped regime (global norm > max_grad_norm)
    rng = np.random.default_rng(572)
    p0 = {
        "a": (rng.standard_normal((4, 8)) * 0.3).astype(np.float32),
        "b": (rng.standard_normal((8,)) * 0.2).astype(np.float32),
    }
    g_big = {
        "a": (rng.standard_normal((4, 8)) * 2.0).astype(np.float32),
        "b": (rng.standard_normal((8,)) * 2.0).astype(np.float32),
    }
    raw_norm = float(np.sqrt(np.sum(g_big["a"] ** 2) + np.sum(g_big["b"] ** 2)))
    assert raw_norm > 2.0
    max_norm = 0.5
    scale = max_norm / (raw_norm + 1e-6)
    g_scaled = {k: (v * scale).astype(np.float32) for k, v in g_big.items()}

    p_clipped = {k: v.copy() for k, v in p0.items()}
    p_ref = {k: v.copy() for k, v in p0.items()}
    opt_c = ag.AdamW(p_clipped, lr=1e-2, max_grad_norm=max_norm)
    opt_r = ag.AdamW(p_ref, lr=1e-2, max_grad_norm=None)
    opt_c.step(g_big)
    opt_r.step(g_scaled)
    assert np.isclose(opt_c.grad_norm(), raw_norm, rtol=1e-5, atol=1e-6)
    for k in p0:
        np.testing.assert_allclose(p_clipped[k], p_ref[k], rtol=1e-5, atol=1e-6)

    # Unclipped regime (global norm < max_grad_norm)
    g_small = {k: (v * 0.01).astype(np.float32) for k, v in g_big.items()}
    p_unclipped = {k: v.copy() for k, v in p0.items()}
    p_ref2 = {k: v.copy() for k, v in p0.items()}
    opt_u = ag.AdamW(p_unclipped, lr=1e-2, max_grad_norm=10.0)
    opt_r2 = ag.AdamW(p_ref2, lr=1e-2, max_grad_norm=None)
    opt_u.step(g_small)
    opt_r2.step(g_small)
    for k in p0:
        np.testing.assert_allclose(p_unclipped[k], p_ref2[k], rtol=1e-5, atol=1e-6)
