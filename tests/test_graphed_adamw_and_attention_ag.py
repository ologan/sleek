# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for single-CUDAGraph zero-overhead AdamW, capture_train_step, and static-slab attention autograd."""
import time

import numpy as np
import pytest

import sleek
import sleek.autograd as ag


def _to_bf16_gpu(arr: np.ndarray):
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    rb = ((u32 >> 16) & np.uint32(1)) + np.uint32(0x7FFF)
    bf16_u16 = ((u32 + rb) >> 16).astype(np.uint16)
    return sleek.from_numpy(bf16_u16).to("cuda").view(sleek.bfloat16).view(*arr.shape)


def _bf16_to_f32(t) -> np.ndarray:
    u16 = t.cpu().numpy()
    return (u16.astype(np.uint32) << 16).view(np.float32)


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


@pytest.mark.skipif(not sleek.cuda.is_available(), reason="requires CUDA GPU")
def test_gpu_graphed_adamw_exact_bias_correction_and_dynamic_lr():
    """Verify GPU ag_adamw_tick + single-CUDAGraph replay_n(N) matches NumPy AdamW & supports set_lr() without recapture."""
    rng = np.random.default_rng(561)
    w0 = (rng.standard_normal((64, 64)) * 0.25).astype(np.float32)
    b0 = (rng.standard_normal((64,)) * 0.15).astype(np.float32)
    gw = (rng.standard_normal((64, 64)) * 0.1).astype(np.float32)
    gb = (rng.standard_normal((64,)) * 0.1).astype(np.float32)

    # Pure-NumPy reference: 6 steps @ lr=0.02, then 4 steps @ lr=0.005
    np_p = {"w": w0.copy(), "b": b0.copy()}
    opt_np = ag.AdamW(np_p, lr=2e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

    gpu_p = {"w": _to_bf16_gpu(w0), "b": sleek.from_numpy(b0).to("cuda")}
    gpu_g = {"w": sleek.from_numpy(gw).to("cuda"), "b": sleek.from_numpy(gb).to("cuda")}
    opt_gpu = ag.AdamW(gpu_p, lr=2e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, master_weights=True)
    opt_np._np_master["w"] = _bf16_to_f32(gpu_p["w"]).astype(np.float64)

    opt_gpu.prepare(gpu_g)
    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g):
        opt_gpu.step(gpu_g)
    g.upload()
    sleek.cuda.synchronize()
    allocs0 = sleek.cuda.memory_stats()["allocations"]

    # Replay 6 steps at lr=0.02 in ONE Rust call
    g.replay_n(6)
    for _ in range(6):
        opt_np.step({"w": gw, "b": gb})

    # Dynamically change LR on device WITHOUT recapturing the graph!
    opt_gpu.set_lr(5e-3)
    opt_np.set_lr(5e-3)
    g.replay_n(4)
    for _ in range(4):
        opt_np.step({"w": gw, "b": gb})

    sleek.cuda.synchronize()
    allocs1 = sleek.cuda.memory_stats()["allocations"]
    assert allocs1 == allocs0, f"expected 0 allocations during graphed AdamW + set_lr, got {allocs1 - allocs0}"
    assert float(np.max(np.abs(gpu_p["b"].cpu().numpy() - np_p["b"]))) < 2e-5
    assert float(np.max(np.abs(_bf16_to_f32(gpu_p["w"]) - np_p["w"]))) < 2e-3


@pytest.mark.skipif(not sleek.cuda.is_available(), reason="requires CUDA GPU")
def test_gpu_single_graph_capture_train_step_lm_speed_and_zero_allocs():
    """Verify capture_train_step(opt) + train_steps(20) executes full fwd+bwd+AdamW in ONE CUDAGraph at sub-ms/step."""
    M, D, F, V = 128, 128, 256, 256

    def lm_block(x, gamma, w_gate, w_up, w_down, w_head, b_head, targets):
        h = ag.rms_norm(x, gamma, eps=1e-5)
        mlp = ag.linear(ag.swiglu(ag.linear(h, w_gate), ag.linear(h, w_up)), w_down)
        logits = ag.linear(x + mlp, w_head, b_head)
        return ag.cross_entropy(logits, targets)

    step = ag.value_and_grad(
        lm_block,
        specs={
            "x": ((M, D), "bfloat16"),
            "gamma": ((D,), "float32"),
            "w_gate": ((F, D), "bfloat16"),
            "w_up": ((F, D), "bfloat16"),
            "w_down": ((D, F), "bfloat16"),
            "w_head": ((V, D), "bfloat16"),
            "b_head": ((V,), "float32"),
            "targets": ((M,), "int32"),
        },
        argnums=(1, 2, 3, 4, 5, 6),
        name="r56_single_graph_lm",
    )
    rng = np.random.default_rng(562)
    sd, sf = 1.0 / np.sqrt(D), 1.0 / np.sqrt(F)
    pers = {
        "x": _to_bf16_gpu((rng.standard_normal((M, D)) * 0.5).astype(np.float32)),
        "gamma": sleek.from_numpy((1.0 + 0.05 * rng.standard_normal((D,))).astype(np.float32)).to("cuda"),
        "w_gate": _to_bf16_gpu((rng.standard_normal((F, D)) * sd).astype(np.float32)),
        "w_up": _to_bf16_gpu((rng.standard_normal((F, D)) * sd).astype(np.float32)),
        "w_down": _to_bf16_gpu((rng.standard_normal((D, F)) * sf).astype(np.float32)),
        "w_head": _to_bf16_gpu((rng.standard_normal((V, D)) * sd).astype(np.float32)),
        "b_head": sleek.zeros(V, dtype=sleek.float32, device="cuda"),
        "targets": sleek.from_numpy(rng.integers(0, V, size=(M,), dtype=np.int32)).to("cuda"),
    }
    runner = step.compile_gpu(pers, device="cuda", strict_ctx=True, poison_freed=False)
    trainable = {k: pers[k] for k in step.wrt_names}
    opt = ag.AdamW(trainable, lr=3e-2, weight_decay=0.01, master_weights=True)
    runner.capture_train_step(opt, warmup=1)
    assert opt.step_count == 0
    l0 = runner.loss()

    allocs0 = sleek.cuda.memory_stats()["allocations"]
    t0 = time.perf_counter()
    runner.train_steps(20)
    sleek.cuda.synchronize()
    ms_per_step = (time.perf_counter() - t0) * 1e3 / 20.0
    l1 = runner.loss()
    allocs1 = sleek.cuda.memory_stats()["allocations"]

    assert opt.step_count == 20
    assert allocs1 == allocs0, f"expected 0 loop allocations, got {allocs1 - allocs0}"
    assert l1 < l0 * 0.25, f"expected sharp loss drop, got {l0:.4f} -> {l1:.4f}"
    # Single-graph replay must be well below 1.5 ms/step on RTX 5070 Ti (vs ~3.8 ms eager AdamW)
    assert ms_per_step < 1.5, f"expected sub-1.5 ms/step single-graph train step, got {ms_per_step:.3f} ms"


@pytest.mark.skipif(not sleek.cuda.is_available(), reason="requires CUDA GPU")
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
