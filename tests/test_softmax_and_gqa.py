# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for sleek.autograd.softmax and GQA Llama-3 block CPU gradcheck."""
import numpy as np
import pytest

import sleek.autograd as ag


@pytest.mark.parametrize("shape", [(12,), (8, 16), (2, 6, 10), (2, 3, 4, 8)])
def test_softmax_shift_stability_and_gradcheck(shape):
    rng = np.random.default_rng(640 + len(shape))
    x = (rng.standard_normal(shape) * 1.5 + 1000.0).astype(np.float32)
    w = (rng.standard_normal(shape) * 0.5).astype(np.float32)

    step = ag.value_and_grad(
        lambda a, b: ag.mean_all(ag.softmax(a) * b),
        specs={"a": (shape, "float32"), "b": (shape, "float32")},
        argnums=(0,),
        name=f"softmax_check_{len(shape)}d",
    )
    rep = step.check_grad({"a": x, "b": w}, eps=1e-4, rtol=1e-3, atol=1e-5, max_samples_per_param=24)
    assert rep.passed, rep.summary()


def test_gqa_llama3_softmax_gated_block_gradcheck():
    rng = np.random.default_rng(641)
    B, T, Hq, Hkv, Dh = 2, 4, 4, 2, 4
    Dm, Dkv, Hmlp, V = Hq * Dh, Hkv * Dh, 12, 10
    cos, sin = ag.rope_cos_sin(T, Dh)
    ids = rng.integers(0, V, size=(B * T,), dtype=np.int32)
    targets = rng.integers(0, V, size=(B * T,), dtype=np.int32)

    def gqa_loss(
        ids_v, tgt_v, cos_v, sin_v,
        emb_w, rn1_w, w_q, w_k, w_v, w_o,
        rn2_w, w_route, w_g, w_u, w_d, w_lm,
    ):
        h0 = ag.embedding(emb_w, ids_v)
        n1 = ag.rms_norm(h0, rn1_w)
        q = ag.rope(ag.transpose(ag.reshape(ag.linear(n1, w_q), (B, T, Hq, Dh)), 1, 2), cos_v, sin_v)
        k = ag.rope(ag.transpose(ag.reshape(ag.linear(n1, w_k), (B, T, Hkv, Dh)), 1, 2), cos_v, sin_v)
        v = ag.transpose(ag.reshape(ag.linear(n1, w_v), (B, T, Hkv, Dh)), 1, 2)
        ao = ag.attention(q, k, v, causal=True)
        h1 = h0 + ag.linear(ag.reshape(ag.transpose(ao, 1, 2), (B * T, Dm)), w_o)
        n2 = ag.rms_norm(h1, rn2_w)
        gate_probs = ag.softmax(ag.linear(n2, w_route))
        mlp = ag.linear(ag.swiglu(ag.linear(n2, w_g), ag.linear(n2, w_u)), w_d) * gate_probs
        return ag.cross_entropy(ag.linear(h1 + mlp, w_lm), tgt_v)

    params = {
        "emb_w": (rng.standard_normal((V, Dm)) * 0.25).astype(np.float32),
        "rn1_w": np.ones((Dm,), dtype=np.float32),
        "w_q": (rng.standard_normal((Dm, Dm)) * 0.2).astype(np.float32),
        "w_k": (rng.standard_normal((Dkv, Dm)) * 0.2).astype(np.float32),
        "w_v": (rng.standard_normal((Dkv, Dm)) * 0.2).astype(np.float32),
        "w_o": (rng.standard_normal((Dm, Dm)) * 0.2).astype(np.float32),
        "rn2_w": np.ones((Dm,), dtype=np.float32),
        "w_route": (rng.standard_normal((Dm, Dm)) * 0.2).astype(np.float32),
        "w_g": (rng.standard_normal((Hmlp, Dm)) * 0.2).astype(np.float32),
        "w_u": (rng.standard_normal((Hmlp, Dm)) * 0.2).astype(np.float32),
        "w_d": (rng.standard_normal((Dm, Hmlp)) * 0.2).astype(np.float32),
        "w_lm": (rng.standard_normal((V, Dm)) * 0.2).astype(np.float32),
    }
    specs = {
        "ids_v": ((B * T,), "int32"),
        "tgt_v": ((B * T,), "int32"),
        "cos_v": ((T, Dh // 2), "float32"),
        "sin_v": ((T, Dh // 2), "float32"),
        **{k: (v.shape, "float32") for k, v in params.items()},
    }
    step = ag.value_and_grad(
        gqa_loss,
        specs=specs,
        argnums=tuple(range(4, 4 + len(params))),
        name="gqa_llama3_check",
    )
    rep = step.check_grad(
        {"ids_v": ids, "tgt_v": targets, "cos_v": cos, "sin_v": sin, **params},
        eps=1e-4,
        rtol=2e-3,
        atol=2e-5,
        max_samples_per_param=6,
    )
    assert rep.passed, rep.summary()
