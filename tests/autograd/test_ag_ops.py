# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Sleek autograd ops tests: reshape/log/sum/xent, attention, layernorm, embedding, RoPE, transpose, softmax, GQA."""

import json
import math
import shutil

import numpy as np
import pytest
from _helpers import has_cuda, to_gpu_bf16 as _to_bf16_gpu

import sleek
import sleek.autograd as ag

_to_gpu_bf16 = _to_bf16_gpu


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
        name="r55_cpu_lm_check",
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

    # Pure-CPU AdamW decreases loss cleanly over 10 steps
    params = {"w": inp["w"].copy(), "b": inp["b"].copy()}
    opt = ag.AdamW(params, lr=5e-2, weight_decay=0.01)
    losses = []
    for _ in range(10):
        cur = {**inp, **params}
        loss, grads = step.run_numpy(cur)
        losses.append(loss)
        opt.step(grads)
    assert losses[-1] < losses[0] * 0.5, f"expected loss drop, got {losses[0]:.4f} -> {losses[-1]:.4f}"


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="requires CUDA GPU")
def test_gpu_rows_multipass_kept_regression():
    """Regression test for rows.py multi-pass row.kept + reduce.vec == 1 uninitialized register bug."""
    from sleek.dsl import F32, I32, dims, ex, f32, kernel

    M, V = dims(M=64, V=128)

    @kernel(name="r55_rows_kept_xent_reg", pins=[({"row.cols": 128}, "fixed cols")])
    def xent_k(logits: F32[M, V], targets: I32[M]):
        x = f32(logits)
        mx = ex.max(x)
        e = ex.exp(x - mx)
        s = ex.sum(e)
        p = e / s
        nll = ex.log(s) + mx - ex.at(logits, targets)
        is_t = ex.where(ex.column() == targets, 1.0, 0.0)
        return {"row_loss": F32(nll), "dx": F32((p - is_t) * (1.0 / 64.0))}

    fn = sleek.compile(xent_k)
    rng = np.random.default_rng(551)
    lg_np = (rng.standard_normal((64, 128)) * 0.7).astype(np.float32)
    tg_np = rng.integers(0, 128, size=(64,), dtype=np.int32)
    lg = sleek.from_numpy(lg_np).to("cuda")
    tg = sleek.from_numpy(tg_np).to("cuda")
    rl = sleek.empty((64,), dtype=sleek.float32, device="cuda")
    dx = sleek.empty((64, 128), dtype=sleek.float32, device="cuda")
    fn(logits=lg, targets=tg, row_loss=rl, dx=dx)
    sleek.cuda.synchronize()

    lg64 = lg_np.astype(np.float64)
    mx = lg64.max(axis=-1, keepdims=True)
    e64 = np.exp(lg64 - mx)
    s64 = e64.sum(axis=-1, keepdims=True)
    ref_nll = np.log(s64[:, 0]) + mx[:, 0] - lg64[np.arange(64), tg_np]
    ref_dx = e64 / s64
    ref_dx[np.arange(64), tg_np] -= 1.0
    ref_dx /= 64.0

    assert np.all(np.isfinite(rl.cpu().numpy())) and np.all(np.isfinite(dx.cpu().numpy()))
    assert float(np.max(np.abs(rl.cpu().numpy() - ref_nll))) < 1e-5
    assert float(np.max(np.abs(dx.cpu().numpy() - ref_dx))) < 1e-6


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="requires CUDA GPU")
def test_gpu_autograd_reshape_log_sum_mean_and_cross_entropy():
    """Verify reshape, log, neg, sum_all/mean_all, and scaled cross_entropy live on Blackwell GPU."""
    # 1. reshape + log + neg + mean_all
    def scalar_fn(x):
        r = ag.reshape(x, (32, 64))
        return ag.mean_all(ag.neg(ag.log(ag.exp(r))))

    step1 = ag.value_and_grad(scalar_fn, specs={"x": ((4, 8, 64), "float32")}, argnums=(0,), name="r55_mean_log")
    rng = np.random.default_rng(552)
    x_np = (rng.standard_normal((4, 8, 64)) * 0.4).astype(np.float32)
    loss_ref, grads_ref = step1.run_numpy({"x": x_np})

    pers1 = {"x": sleek.from_numpy(x_np).to("cuda")}
    runner1 = step1.compile_gpu(pers1, device="cuda", strict_ctx=True, poison_freed=True)
    runner1.run_eager()
    sleek.cuda.synchronize()
    assert abs(runner1.loss() - loss_ref) < 1e-4
    g1 = runner1.grads()["x"].cpu().numpy()
    assert float(np.max(np.abs(g1 - grads_ref["x"]))) < 1e-5

    # 2. Full LM head (BF16 linear + bias + scaled cross_entropy) with poison_freed=True + CUDAGraph 0-bit diff
    def lm_fn(x, w, b, targets):
        x2 = ag.reshape(x, (128, 128))
        logits = ag.linear(x2, w, b)
        return ag.scale(ag.cross_entropy(logits, targets), 2.0)

    step2 = ag.value_and_grad(
        lm_fn,
        specs={
            "x": ((2, 64, 128), "bfloat16"),
            "w": ((256, 128), "bfloat16"),
            "b": ((256,), "float32"),
            "targets": ((128,), "int32"),
        },
        argnums=(0, 1, 2),
        name="r55_gpu_xent_head",
    )
    inp2 = {
        "x": (rng.standard_normal((2, 64, 128)) * 0.3).astype(np.float32),
        "w": (rng.standard_normal((256, 128)) * 0.1).astype(np.float32),
        "b": (rng.standard_normal((256,)) * 0.05).astype(np.float32),
        "targets": rng.integers(0, 256, size=(128,), dtype=np.int32),
    }
    loss_ref2, grads_ref2 = step2.run_numpy(inp2)
    pers2 = {
        "x": _to_bf16_gpu(inp2["x"]),
        "w": _to_bf16_gpu(inp2["w"]),
        "b": sleek.from_numpy(inp2["b"]).to("cuda"),
        "targets": sleek.from_numpy(inp2["targets"]).to("cuda"),
    }
    r_eager = step2.compile_gpu(pers2, device="cuda", strict_ctx=True, poison_freed=True)
    r_eager.run_eager()
    sleek.cuda.synchronize()
    loss_gpu = r_eager.loss()
    assert abs(loss_gpu - loss_ref2) / max(abs(loss_ref2), 1.0) < 1e-2, f"loss mismatch: {loss_gpu} vs {loss_ref2}"
    eager_grads = {k: v.cpu().numpy().copy() for k, v in r_eager.grads().items()}
    for wn, ref in grads_ref2.items():
        got = eager_grads[wn]
        rel_l2 = float(np.linalg.norm(got - ref) / max(float(np.linalg.norm(ref)), 1e-12))
        assert np.all(np.isfinite(got)) and rel_l2 < 2.5e-2, f"d_{wn}: rel_l2={rel_l2}"

    # Single-CUDAGraph capture & replay -> 0-bit diff vs eager+NaN-poison
    r_cap = step2.compile_gpu(pers2, device="cuda", strict_ctx=True, poison_freed=False)
    r_cap.capture(warmup=2)
    r_cap.replay()
    sleek.cuda.synchronize()
    for wn in step2.wrt_names:
        g_gr = r_cap.grads()[wn].cpu().numpy()
        assert int(np.count_nonzero(g_gr.view(np.uint32) != eager_grads[wn].view(np.uint32))) == 0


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
        name="r56_attn_gqa_check",
    )
    rng = np.random.default_rng(560)
    inp = {
        "q": (rng.standard_normal((1, 4, 8, 16)) * 0.3).astype(np.float32),
        "k": (rng.standard_normal((1, 2, 8, 16)) * 0.3).astype(np.float32),
        "v": (rng.standard_normal((1, 2, 8, 16)) * 0.3).astype(np.float32),
    }
    rep = step.check_grad(inp, eps=1e-4, rtol=1e-3, atol=1e-5, max_samples_per_param=24)
    assert rep.passed, rep.explain()


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="requires CUDA GPU")
def test_gpu_attention_autograd_sm120_single_graph_and_d256_refusal():
    """On sm_120a, ag.attention fwd+bwd captures into one CUDAGraph with AdamW (0 allocs); D=256 bwd refuses cleanly."""
    cap = sleek.cuda.get_device_capability()
    if cap[0] == 10:
        pytest.skip("datacenter sm_10x uses tcgen05 attention backward")

    def attn_loss(q, k, v):
        return ag.mean_all(ag.attention(q, k, v, causal=True))

    B, H, T, D = 1, 2, 128, 64
    step = ag.value_and_grad(
        attn_loss,
        specs={
            "q": ((B, H, T, D), "bfloat16"),
            "k": ((B, H, T, D), "bfloat16"),
            "v": ((B, H, T, D), "bfloat16"),
        },
        argnums=(0, 1, 2),
        name="r56_attn_sm120_bwd",
    )
    rng = np.random.default_rng(563)
    pers = {
        name: _to_bf16_gpu((rng.standard_normal((B, H, T, D)) * 0.25).astype(np.float32))
        for name in ("q", "k", "v")
    }
    runner = step.compile_gpu(pers, device="cuda", strict_ctx=True, poison_freed=False)
    opt = ag.AdamW(pers, lr=1e-2, weight_decay=0.0, master_weights=True)
    runner.capture_train_step(opt, warmup=1)

    allocs0 = sleek.cuda.memory_stats()["allocations"]
    l0 = runner.loss()
    runner.train_steps(5)
    sleek.cuda.synchronize()
    l1 = runner.loss()
    allocs1 = sleek.cuda.memory_stats()["allocations"]

    assert opt.step_count == 5
    assert allocs1 == allocs0, f"expected 0 loop allocations, got {allocs1 - allocs0}"
    assert np.isfinite(l0) and np.isfinite(l1)
    assert l1 < l0, f"expected loss to decrease under AdamW, got {l0:.6f} -> {l1:.6f}"

    # Unsupported D=256 backward still fails eagerly with a clear diagnostic
    step_d256 = ag.value_and_grad(
        attn_loss,
        specs={
            "q": ((1, 2, 128, 256), "bfloat16"),
            "k": ((1, 2, 128, 256), "bfloat16"),
            "v": ((1, 2, 128, 256), "bfloat16"),
        },
        argnums=(0, 1, 2),
        name="r56_attn_sm120_d256_refusal",
    )
    pers_d256 = {
        name: sleek.zeros(1, 2, 128, 256, dtype=sleek.bfloat16, device="cuda")
        for name in ("q", "k", "v")
    }
    from sleek.dsl._core.base import EmitError

    with pytest.raises((EmitError, NotImplementedError, RuntimeError, ValueError), match="64|128|head_dim"):
        step_d256.compile_gpu(pers_d256, device="cuda")


def test_cpu_layernorm_embedding_and_cosine_lr():
    # 1. LayerNorm with & without bias + embedding gradcheck
    def fn(table, ids, ln_w, ln_b, w_out):
        x = ag.embedding(table, ids)
        h = ag.layer_norm(x, ln_w, ln_b, eps=1e-5)
        h2 = ag.layer_norm(h, ln_w, None, eps=1e-5)
        return ag.mean_all(ag.linear(h2, w_out))

    step = ag.value_and_grad(
        fn,
        specs={
            "table": ((10, 8), "float32"),
            "ids": ((6,), "int32"),
            "ln_w": ((8,), "float32"),
            "ln_b": ((8,), "float32"),
            "w_out": ((4, 8), "float32"),
        },
        argnums=(0, 2, 3, 4),
        name="r57_cpu_ln_emb",
    )
    rng = np.random.default_rng(570)
    inp = {
        "table": (rng.standard_normal((10, 8)) * 0.4).astype(np.float32),
        "ids": np.array([2, 0, 2, 7, 2, 0], dtype=np.int32),  # repeated tokens test scatter accumulation!
        "ln_w": (1.0 + 0.1 * rng.standard_normal((8,))).astype(np.float32),
        "ln_b": (0.1 * rng.standard_normal((8,))).astype(np.float32),
        "w_out": (rng.standard_normal((4, 8)) * 0.2).astype(np.float32),
    }
    rep = step.check_grad(inp, eps=1e-4, rtol=1e-3, atol=1e-5, max_samples_per_param=24)
    assert rep.passed, rep.explain()

    # 2. prepare_embedding_segments CSR invariants
    offs, pos = ag.prepare_embedding_segments(inp["ids"], 10)
    assert offs.shape == (11,) and pos.shape == (6,)
    assert pos[offs[2] : offs[3]].tolist() == [0, 2, 4]
    assert pos[offs[0] : offs[1]].tolist() == [1, 5]
    assert pos[offs[7] : offs[8]].tolist() == [3]

    # 3. cosine_lr schedule boundaries
    assert math.isclose(ag.cosine_lr(0, max_lr=1e-2, min_lr=1e-4, warmup_steps=4, total_steps=20), 2.5e-3)
    assert math.isclose(ag.cosine_lr(3, max_lr=1e-2, min_lr=1e-4, warmup_steps=4, total_steps=20), 1e-2)
    assert math.isclose(ag.cosine_lr(4, max_lr=1e-2, min_lr=1e-4, warmup_steps=4, total_steps=20), 1e-2)
    assert math.isclose(ag.cosine_lr(12, max_lr=1e-2, min_lr=1e-4, warmup_steps=4, total_steps=20), 0.5 * (1e-2 + 1e-4))
    assert math.isclose(ag.cosine_lr(20, max_lr=1e-2, min_lr=1e-4, warmup_steps=4, total_steps=20), 1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="requires CUDA GPU")
def test_gpu_layernorm_full_grads_and_cudagraph():
    """Verify LayerNorm (dx, d_weight, d_bias) on Blackwell GPU with poison_freed=True & CUDAGraph 0-bit diff."""
    M, D = 128, 128

    def ln_fn(x, w, b, target):
        y = ag.layer_norm(x, w, b, eps=1e-5)
        return ag.mse_loss(y, target)

    step = ag.value_and_grad(
        ln_fn,
        specs={
            "x": ((M, D), "bfloat16"),
            "w": ((D,), "float32"),
            "b": ((D,), "float32"),
            "target": ((M, D), "bfloat16"),
        },
        argnums=(0, 1, 2),
        name="r57_gpu_ln",
    )
    rng = np.random.default_rng(571)
    inp = {
        "x": (rng.standard_normal((M, D)) * 0.6).astype(np.float32),
        "w": (1.0 + 0.1 * rng.standard_normal((D,))).astype(np.float32),
        "b": (0.1 * rng.standard_normal((D,))).astype(np.float32),
        "target": (rng.standard_normal((M, D)) * 0.5).astype(np.float32),
    }
    _, grads_ref = step.run_numpy(inp)
    pers = {
        "x": _to_bf16_gpu(inp["x"]),
        "w": sleek.from_numpy(inp["w"]).to("cuda"),
        "b": sleek.from_numpy(inp["b"]).to("cuda"),
        "target": _to_bf16_gpu(inp["target"]),
    }
    r_eager = step.compile_gpu(pers, device="cuda", strict_ctx=True, poison_freed=True)
    r_eager.run_eager()
    sleek.cuda.synchronize()
    eager_g = {k: v.cpu().numpy().copy() for k, v in r_eager.grads().items()}
    for wn, ref in grads_ref.items():
        got = eager_g[wn]
        rel = float(np.linalg.norm(got - ref) / max(float(np.linalg.norm(ref)), 1e-12))
        assert np.all(np.isfinite(got)) and rel < 2.5e-2, f"d_{wn}: rel_l2={rel}"

    r_cap = step.compile_gpu(pers, device="cuda", strict_ctx=True, poison_freed=False)
    r_cap.capture(warmup=2)
    r_cap.replay()
    sleek.cuda.synchronize()
    for wn in step.wrt_names:
        g_gr = r_cap.grads()[wn].cpu().numpy()
        assert int(np.count_nonzero(g_gr.view(np.uint32) != eager_g[wn].view(np.uint32))) == 0


def test_cpu_rope_2d_3d_4d_gradcheck():
    cos8, sin8 = ag.rope_cos_sin(seq_len=8, head_dim=8)
    assert cos8.shape == (8, 4) and cos8.dtype == np.float32

    for tag, x_shape in (
        ("2d", (16, 16)),
        ("3d", (2, 8, 16)),
        ("4d", (2, 2, 8, 8)),
    ):
        def loss_fn(x, cos, sin, w):
            y = ag.rope(x, cos, sin)
            return ag.mean_all(y * w)

        step = ag.value_and_grad(
            loss_fn,
            specs={
                "x": (x_shape, "float32"),
                "cos": ((8, 4), "float32"),
                "sin": ((8, 4), "float32"),
                "w": (x_shape, "float32"),
            },
            argnums=(0, 1, 2),
            name=f"r60_rope_{tag}",
        )
        rng = np.random.default_rng(600 + len(x_shape))
        inp = {
            "x": (rng.standard_normal(x_shape) * 0.5).astype(np.float32),
            "cos": cos8,
            "sin": sin8,
            "w": (rng.standard_normal(x_shape) * 0.4).astype(np.float32),
        }
        rep = step.check_grad(inp, eps=1e-4, rtol=1e-3, atol=1e-5, max_samples_per_param=24)
        assert rep.passed, f"{tag}: {rep.explain()}"


@pytest.mark.gpu
def test_gpu_rope_2d_and_4d_poison_and_cudagraph():
    cos16, sin16 = ag.rope_cos_sin(seq_len=16, head_dim=64)

    for tag, x_shape in (("2d", (64, 128)), ("4d", (2, 4, 16, 64))):
        def loss_fn(x, cos, sin, w):
            y = ag.rope(x, cos, sin)
            return ag.mean_all(y * w)

        step = ag.value_and_grad(
            loss_fn,
            specs={
                "x": (x_shape, "bfloat16"),
                "cos": ((16, 32), "float32"),
                "sin": ((16, 32), "float32"),
                "w": (x_shape, "bfloat16"),
            },
            argnums=(0,),
            name=f"r60_gpu_rope_{tag}",
        )
        rng = np.random.default_rng(605 + len(x_shape))
        np_in = {
            "x": (rng.standard_normal(x_shape) * 0.5).astype(np.float32),
            "cos": cos16,
            "sin": sin16,
            "w": (rng.standard_normal(x_shape) * 0.5).astype(np.float32),
        }
        _, ref_grads = step.run_numpy(np_in)

        pers = {
            "x": _to_gpu_bf16(np_in["x"]),
            "cos": sleek.from_numpy(cos16).to("cuda"),
            "sin": sleek.from_numpy(sin16).to("cuda"),
            "w": _to_gpu_bf16(np_in["w"]),
        }
        runner = step.compile_gpu(pers, device="cuda", strict_ctx=True, poison_freed=True)
        runner.run_eager()
        sleek.cuda.synchronize()
        dx_eager = runner.grads()["x"].cpu().numpy().copy()
        diff = np.abs(dx_eager.astype(np.float64) - ref_grads["x"].astype(np.float64))
        rel_l2 = float(np.linalg.norm(diff) / max(float(np.linalg.norm(ref_grads["x"])), 1e-12))
        assert np.all(np.isfinite(dx_eager)) and rel_l2 < 1.5e-2, f"{tag}: rel_l2={rel_l2}"

        cap = step.compile_gpu(pers, device="cuda", strict_ctx=True, poison_freed=False)
        cap.capture(warmup=1)
        cap.replay()
        sleek.cuda.synchronize()
        dx_graph = cap.grads()["x"].cpu().numpy()
        np.testing.assert_array_equal(dx_graph.view(np.uint32), dx_eager.view(np.uint32))


def test_cpu_transpose_and_full_causal_transformer_block_gradcheck():
    # 1. Standalone transpose 2-D, 3-D, 4-D gradcheck
    for shape, d0, d1 in (((6, 8), 0, 1), ((2, 4, 6), 0, 1), ((2, 5, 3, 4), 1, 2)):
        rng = np.random.default_rng(620 + len(shape))
        x = (rng.standard_normal(shape) * 0.5).astype(np.float32)
        out_sh = list(shape)
        out_sh[d0], out_sh[d1] = out_sh[d1], out_sh[d0]
        w = (rng.standard_normal(tuple(out_sh)) * 0.4).astype(np.float32)

        step = ag.value_and_grad(
            lambda a, b, _d0=d0, _d1=d1: ag.mean_all(ag.transpose(a, _d0, _d1) * b),
            specs={"a": (shape, "float32"), "b": (tuple(out_sh), "float32")},
            argnums=(0,),
            name=f"r62_trans_{len(shape)}d",
        )
        rep = step.check_grad({"a": x, "b": w}, eps=1e-4, rtol=1e-3, atol=1e-5, max_samples_per_param=24)
        assert rep.passed, rep.explain()

    # 2. Full Multi-Head Causal Transformer Block CPU gradcheck
    rng = np.random.default_rng(621)
    B, T, H, Dh = 2, 4, 2, 4
    Dm = H * Dh
    Hmlp = 8
    V = 10
    cos, sin = ag.rope_cos_sin(T, Dh)
    ids = rng.integers(0, V, size=(B * T,), dtype=np.int32)
    targets = rng.integers(0, V, size=(B * T,), dtype=np.int32)

    def transformer_loss(
        ids_v, tgt_v, cos_v, sin_v,
        emb_w, ln1_w, ln1_b, w_q, w_k, w_v, w_o,
        ln2_w, ln2_b, w_g, w_u, w_d, w_lm,
    ):
        h0 = ag.embedding(emb_w, ids_v)
        n1 = ag.layer_norm(h0, ln1_w, ln1_b)
        q = ag.rope(ag.transpose(ag.reshape(ag.linear(n1, w_q), (B, T, H, Dh)), 1, 2), cos_v, sin_v)
        k = ag.rope(ag.transpose(ag.reshape(ag.linear(n1, w_k), (B, T, H, Dh)), 1, 2), cos_v, sin_v)
        v = ag.transpose(ag.reshape(ag.linear(n1, w_v), (B, T, H, Dh)), 1, 2)
        ao = ag.attention(q, k, v, causal=True)
        ao_flat = ag.reshape(ag.transpose(ao, 1, 2), (B * T, Dm))
        h1 = h0 + ag.linear(ao_flat, w_o)
        n2 = ag.layer_norm(h1, ln2_w, ln2_b)
        mlp = ag.linear(ag.swiglu(ag.linear(n2, w_g), ag.linear(n2, w_u)), w_d)
        h2 = h1 + mlp
        return ag.cross_entropy(ag.linear(h2, w_lm), tgt_v)

    param_np = {
        "emb_w": (rng.standard_normal((V, Dm)) * 0.25).astype(np.float32),
        "ln1_w": np.ones((Dm,), dtype=np.float32),
        "ln1_b": np.zeros((Dm,), dtype=np.float32),
        "w_q": (rng.standard_normal((Dm, Dm)) * 0.2).astype(np.float32),
        "w_k": (rng.standard_normal((Dm, Dm)) * 0.2).astype(np.float32),
        "w_v": (rng.standard_normal((Dm, Dm)) * 0.2).astype(np.float32),
        "w_o": (rng.standard_normal((Dm, Dm)) * 0.2).astype(np.float32),
        "ln2_w": np.ones((Dm,), dtype=np.float32),
        "ln2_b": np.zeros((Dm,), dtype=np.float32),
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
        **{k: (v.shape, "float32") for k, v in param_np.items()},
    }
    step = ag.value_and_grad(
        transformer_loss,
        specs=specs,
        argnums=tuple(range(4, 4 + len(param_np))),
        name="r62_cpu_transformer",
    )
    inp = {"ids_v": ids, "tgt_v": targets, "cos_v": cos, "sin_v": sin, **param_np}
    rep = step.check_grad(inp, eps=1e-4, rtol=2e-3, atol=2e-5, max_samples_per_param=8)
    assert rep.passed, rep.explain()


@pytest.mark.compile
def test_offline_aot_cache_relocatable_lookup_and_miss_error(tmp_path, monkeypatch):
    from sleek.dsl import F32, dims, f32, kernel
    from sleek.remote.aot_cache import compile_program_aot

    M, N = dims(M=16, N=16)

    @kernel(name="r62_offline_add1")
    def prog_a(x: F32[M, N]):
        return {"y": F32(f32(x) + 1.0)}

    @kernel(name="r62_offline_uncached")
    def prog_b(x: F32[M, N]):
        return {"y": F32(f32(x) + 2.0)}

    # Compile prog_a into dir1
    dir1 = tmp_path / "aot1"
    art1 = compile_program_aot(prog_a, target="sm_120a", cache_dir=dir1)
    assert art1.so_path.is_file()

    # Copy to dir2 and rename directory suffix to simulate a different toolchain_sig on a bare cloud container
    dir2 = tmp_path / "aot2"
    shutil.copytree(dir1, dir2)
    orig_entry = next((dir2 / "sm_120a").glob("r62_offline_add1_*"))
    moved_entry = dir2 / "sm_120a" / "r62_offline_add1_deadbeef0000"
    orig_entry.rename(moved_entry)
    meta_p = moved_entry / "aot_meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    meta["toolchain_sig"] = "simulated-bare-host-no-cutlass"
    meta_p.write_text(json.dumps(meta), encoding="utf-8")

    monkeypatch.setenv("SLEEK_AOT_OFFLINE", "1")
    art2 = compile_program_aot(prog_a, target="sm_120a", cache_dir=dir2)
    assert art2.cached is True
    assert art2.so_path == moved_entry / "r62_offline_add1.so"

    with pytest.raises(RuntimeError, match="SLEEK_AOT_OFFLINE=1"):
        compile_program_aot(prog_b, target="sm_120a", cache_dir=dir2)


@pytest.mark.gpu
def test_gpu_transpose_and_rope_4d_cudagraph():
    rng = np.random.default_rng(622)
    B, T, H, Dh = 2, 16, 4, 32
    Dm = H * Dh
    cos_np, sin_np = ag.rope_cos_sin(T, Dh)

    def loss_fn(x, cos_v, sin_v, w_proj, w_out):
        q4 = ag.transpose(ag.reshape(ag.linear(x, w_proj), (B, T, H, Dh)), 1, 2)
        qr = ag.rope(q4, cos_v, sin_v)
        back = ag.reshape(ag.transpose(qr, 1, 2), (B * T, Dm))
        return ag.mean_all(ag.linear(back, w_out))

    x_np = (rng.standard_normal((B * T, Dm)) * 0.4).astype(np.float32)
    wp_np = (rng.standard_normal((Dm, Dm)) * 0.2).astype(np.float32)
    wo_np = (rng.standard_normal((Dm, Dm)) * 0.2).astype(np.float32)

    step = ag.value_and_grad(
        loss_fn,
        specs={
            "x": ((B * T, Dm), "bfloat16"),
            "cos_v": ((T, Dh // 2), "float32"),
            "sin_v": ((T, Dh // 2), "float32"),
            "w_proj": ((Dm, Dm), "bfloat16"),
            "w_out": ((Dm, Dm), "bfloat16"),
        },
        argnums=(0, 3, 4),
        name="r62_gpu_trans_rope",
    )
    _, cpu_grads = step.run_numpy({"x": x_np, "cos_v": cos_np, "sin_v": sin_np, "w_proj": wp_np, "w_out": wo_np})

    pers = {
        "x": _to_gpu_bf16(x_np),
        "cos_v": sleek.from_numpy(cos_np).to("cuda"),
        "sin_v": sleek.from_numpy(sin_np).to("cuda"),
        "w_proj": _to_gpu_bf16(wp_np),
        "w_out": _to_gpu_bf16(wo_np),
    }
    runner = step.compile_gpu(pers, poison_freed=True)
    runner.run_eager()
    sleek.cuda.synchronize()
    eager_grads = {k: runner.grads()[k].cpu().numpy() for k in ("x", "w_proj", "w_out")}
    for k in ("x", "w_proj", "w_out"):
        ref = cpu_grads[k].astype(np.float32)
        rel = float(np.linalg.norm(eager_grads[k] - ref) / max(np.linalg.norm(ref), 1e-8))
        assert rel < 2.0e-2, f"grad {k} mismatch: rel_l2={rel:.4e}"

    runner.capture(warmup=1)
    sleek.cuda.synchronize()
    a0 = sleek.cuda.memory_stats()["allocations"]
    runner.replay()
    sleek.cuda.synchronize()
    a1 = sleek.cuda.memory_stats()["allocations"]
    assert a1 == a0, f"expected 0 GPU allocs in replay, got {a1 - a0}"
    for k in ("x", "w_proj", "w_out"):
        np.testing.assert_array_equal(runner.grads()[k].cpu().numpy(), eager_grads[k])


def _gpu_f32(t) -> np.ndarray:
    a = t.cpu().numpy()
    if t.dtype == sleek.bfloat16:
        return (a.astype(np.uint32) << 16).view(np.float32)
    return a.astype(np.float32)


def test_cpu_softmax_stability_and_gradcheck():
    for shape in ((12,), (8, 16), (2, 6, 10), (2, 3, 4, 8)):
        rng = np.random.default_rng(640 + len(shape))
        # Large shift (+1000) verifies numerical shift-invariance
        x = (rng.standard_normal(shape) * 1.5 + 1000.0).astype(np.float32)
        w = (rng.standard_normal(shape) * 0.5).astype(np.float32)

        step = ag.value_and_grad(
            lambda a, b: ag.mean_all(ag.softmax(a) * b),
            specs={"a": (shape, "float32"), "b": (shape, "float32")},
            argnums=(0,),
            name=f"r64_sm_{len(shape)}d",
        )
        rep = step.check_grad({"a": x, "b": w}, eps=1e-4, rtol=1e-3, atol=1e-5, max_samples_per_param=24)
        assert rep.passed, rep.explain()


def test_cpu_gqa_llama3_moe_router_block_gradcheck():
    """Full GQA (H_q=4, H_kv=2) Llama-3 + softmax-gated SwiGLU block CPU float64 gradcheck."""
    rng = np.random.default_rng(641)
    B, T, Hq, Hkv, Dh = 2, 4, 4, 2, 4
    Dm = Hq * Dh       # 16
    Dkv = Hkv * Dh     # 8
    Hmlp = 12
    V = 10
    cos, sin = ag.rope_cos_sin(T, Dh)
    ids = rng.integers(0, V, size=(B * T,), dtype=np.int32)
    targets = rng.integers(0, V, size=(B * T,), dtype=np.int32)

    def gqa_block_loss(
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
        h2 = h1 + mlp
        return ag.cross_entropy(ag.linear(h2, w_lm), tgt_v)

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
        gqa_block_loss,
        specs=specs,
        argnums=tuple(range(4, 4 + len(params))),
        name="r64_gqa_llama3",
    )
    rep = step.check_grad(
        {"ids_v": ids, "tgt_v": targets, "cos_v": cos, "sin_v": sin, **params},
        eps=1e-4,
        rtol=2e-3,
        atol=2e-5,
        max_samples_per_param=6,
    )
    assert rep.passed, rep.explain()


@pytest.mark.gpu
def test_gpu_softmax_2d_3d_poison_and_cudagraph():
    for tag, shape, dt_name in (
        ("2d_f32", (64, 128), "float32"),
        ("2d_bf16", (64, 128), "bfloat16"),
        ("3d_bf16", (2, 32, 64), "bfloat16"),
    ):
        rng = np.random.default_rng(642 + len(tag))
        x_np = (rng.standard_normal(shape) * 1.2 + 10.0).astype(np.float32)
        w_np = (rng.standard_normal(shape) * 0.5).astype(np.float32)

        step = ag.value_and_grad(
            lambda x, w: ag.mean_all(ag.softmax(x) * w),
            specs={"x": (shape, dt_name), "w": (shape, dt_name)},
            argnums=(0,),
            name=f"r64_gpu_sm_{tag}",
        )
        _, cpu_g = step.run_numpy({"x": x_np, "w": w_np})
        pers = {
            "x": _to_gpu_bf16(x_np) if dt_name == "bfloat16" else sleek.from_numpy(x_np).to("cuda"),
            "w": _to_gpu_bf16(w_np) if dt_name == "bfloat16" else sleek.from_numpy(w_np).to("cuda"),
        }
        runner = step.compile_gpu(pers, poison_freed=True)
        runner.run_eager()
        sleek.cuda.synchronize()
        dx_eager = _gpu_f32(runner.grads()["x"])
        ref = cpu_g["x"].astype(np.float32)
        rel = float(np.linalg.norm(dx_eager - ref) / max(np.linalg.norm(ref), 1e-8))
        tol = 2.5e-2 if dt_name == "bfloat16" else 1e-4
        assert rel < tol, f"{tag}: rel_l2={rel:.4e} (tol={tol})"

        runner.capture(warmup=1)
        sleek.cuda.synchronize()
        a0 = sleek.cuda.memory_stats()["allocations"]
        runner.replay()
        sleek.cuda.synchronize()
        a1 = sleek.cuda.memory_stats()["allocations"]
        assert a1 == a0, f"{tag}: expected 0 allocs, got {a1 - a0}"
        np.testing.assert_array_equal(_gpu_f32(runner.grads()["x"]), dx_eager)


@pytest.mark.gpu
def test_gpu_trainer_softmax_gated_swiglu_zero_allocs(tmp_path):
    rng = np.random.default_rng(643)
    m, d, h, vocab = 64, 64, 128, 128
    cos_np, sin_np = ag.rope_cos_sin(m, d)

    def loss_fn(x, targets, cos_t, sin_t, rn_w, w_route, w_g, w_u, w_d, w_lm):
        xr = ag.rope(x, cos_t, sin_t)
        xn = ag.rms_norm(xr, rn_w)
        probs = ag.softmax(ag.linear(xn, w_route))
        mlp = ag.linear(ag.swiglu(ag.linear(xn, w_g), ag.linear(xn, w_u)), w_d) * probs
        return ag.cross_entropy(ag.linear(xr + mlp, w_lm), targets)

    p0_np = {
        "rn_w": np.ones((d,), dtype=np.float32),
        "w_route": (rng.standard_normal((d, d)) * 0.15).astype(np.float32),
        "w_g": (rng.standard_normal((h, d)) * 0.15).astype(np.float32),
        "w_u": (rng.standard_normal((h, d)) * 0.15).astype(np.float32),
        "w_d": (rng.standard_normal((d, h)) * 0.15).astype(np.float32),
        "w_lm": (rng.standard_normal((vocab, d)) * 0.15).astype(np.float32),
    }
    params = {
        k: (_to_gpu_bf16(v) if v.ndim == 2 else sleek.from_numpy(v).to("cuda"))
        for k, v in p0_np.items()
    }
    batch = {
        "x": _to_gpu_bf16((rng.standard_normal((m, d)) * 0.4).astype(np.float32)),
        "targets": sleek.from_numpy(rng.integers(0, vocab, size=(m,), dtype=np.int32)).to("cuda"),
    }
    tr = ag.Trainer(
        loss_fn,
        params=params,
        batch_specs={"x": ((m, d), "bfloat16"), "targets": ((m,), "int32")},
        static_inputs={
            "cos_t": sleek.from_numpy(cos_np).to("cuda"),
            "sin_t": sleek.from_numpy(sin_np).to("cuda"),
        },
        lr=1.5e-2,
        max_grad_norm=1.0,
        warmup_steps=2,
        total_steps=10,
        min_lr=1.5e-3,
    )
    l0 = tr.step(batch)
    sleek.cuda.synchronize()
    a0 = sleek.cuda.memory_stats()["allocations"]
    l_last = l0
    for _ in range(9):
        l_last = tr.step(batch)
    sleek.cuda.synchronize()
    a1 = sleek.cuda.memory_stats()["allocations"]
    assert a1 == a0, f"expected 0 loop allocs, got {a1 - a0}"
    assert l_last < l0 * 0.5, f"expected loss drop: {l0:.4f} -> {l_last:.4f}"
    ckpt = tr.save(tmp_path / "r64.npz", meta={"ok": True})
    assert tr.load(ckpt) == {"ok": True}
