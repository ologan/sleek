# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests: modular sleek.autograd._gpu split and ergonomic zero-alloc ag.Trainer (CPU + RTX 5070 Ti)."""
import time

import numpy as np
import pytest
from _helpers import (
    has_cuda,
    to_gpu_bf16 as _to_gpu_bf16,
)

import sleek
import sleek.autograd as ag

_to_bf16_gpu = _to_gpu_bf16


def _gpu_f32(t) -> np.ndarray:
    return t.cpu().numpy()


def test_modular_split_exports_clean():
    from sleek.autograd import _gpu, _gpu_kernels, _gpu_runner

    assert _gpu.GpuAutogradRunner is _gpu_runner.GpuAutogradRunner
    assert _gpu._KernelCache is _gpu_kernels._KernelCache
    assert hasattr(_gpu, "compile_step_gpu")


def test_cpu_trainer_single_accum_checkpoint_and_validation(tmp_path):
    rng = np.random.default_rng(610)
    m, d, h = 8, 8, 8
    cos, sin = ag.rope_cos_sin(m, d)

    def loss_fn(x, y, cos_t, sin_t, w1, w2, b2):
        xr = ag.rope(x, cos_t, sin_t)
        u = ag.silu(ag.linear(xr, w1))
        logits = ag.linear(u, w2, b2)
        return ag.cross_entropy(logits, y)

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

    # Reference uninterrupted 8-step run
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
    assert tr_ref.step_count == 8
    assert tr_ref.summary()["backend"] == "cpu"

    # Interrupted + checkpoint resume at step 4 -> exact bit-identical trajectory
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
    ckpt = tr_res.save(tmp_path / "cpu_tr.npz", meta={"stage": "mid"})
    for v in p_res.values():
        v[...] = -123.0
    meta = tr_res.load(ckpt)
    assert meta == {"stage": "mid"} and tr_res.step_count == 4
    res_tail = [tr_res.step(b) for b in batches[4:]]
    assert res_tail == ref_losses[4:]
    for k in p0:
        np.testing.assert_array_equal(p_res[k], p_ref[k])

    # micro_steps=4 matches full-batch M=32 single step
    x_full = np.concatenate([b["x"] for b in batches[:4]], axis=0)
    y_full = np.concatenate([b["y"] for b in batches[:4]], axis=0)
    cos_full = np.concatenate([cos] * 4, axis=0)
    sin_full = np.concatenate([sin] * 4, axis=0)

    p_full = {k: v.copy() for k, v in p0.items()}
    tr_full = ag.Trainer(
        loss_fn,
        params=p_full,
        batch_specs={"x": ((4 * m, d), "float32"), "y": ((4 * m,), "int32")},
        static_inputs={"cos_t": cos_full, "sin_t": sin_full},
        lr=2e-2,
        max_grad_norm=1.0,
    )
    tr_full.step({"x": x_full, "y": y_full})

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
    tr_acc.step(batches[:4])
    for k in p0:
        np.testing.assert_allclose(p_acc[k], p_full[k], rtol=1e-5, atol=1e-6)

    # Validation errors
    with pytest.raises(ValueError, match="not in params"):
        ag.Trainer(loss_fn, params=p0, batch_specs={"x": ((m, d), "float32")})
    with pytest.raises(ValueError, match="duplicate input"):
        ag.Trainer(loss_fn, params=p0, batch_specs={"w1": ((h, d), "float32")})


@pytest.mark.gpu
def test_gpu_trainer_single_graph_zero_allocs_and_0bit_resume(tmp_path):
    rng = np.random.default_rng(611)
    m, d, h, vocab = 64, 64, 128, 128
    cos_np, sin_np = ag.rope_cos_sin(m, d)
    cos_g = sleek.from_numpy(cos_np).to("cuda")
    sin_g = sleek.from_numpy(sin_np).to("cuda")

    def loss_fn(ids, targets, offsets, pos, cos_t, sin_t, emb_w, ln_w, ln_b, w_gate, w_up, w_down, w_lm):
        h0 = ag.embedding(emb_w, ids, offsets=offsets, pos=pos)
        hr = ag.rope(h0, cos_t, sin_t)
        xn = ag.layer_norm(hr, ln_w, ln_b)
        g = ag.linear(xn, w_gate)
        u = ag.linear(xn, w_up)
        mlp = ag.linear(ag.swiglu(g, u), w_down)
        logits = ag.linear(h0 + mlp, w_lm)
        return ag.cross_entropy(logits, targets)

    p0_np = {
        "emb_w": (rng.standard_normal((vocab, d)) * 0.2).astype(np.float32),
        "ln_w": np.ones((d,), dtype=np.float32),
        "ln_b": np.zeros((d,), dtype=np.float32),
        "w_gate": (rng.standard_normal((h, d)) * 0.15).astype(np.float32),
        "w_up": (rng.standard_normal((h, d)) * 0.15).astype(np.float32),
        "w_down": (rng.standard_normal((d, h)) * 0.15).astype(np.float32),
        "w_lm": (rng.standard_normal((vocab, d)) * 0.15).astype(np.float32),
    }

    def _make_params():
        return {
            k: (_to_gpu_bf16(v) if v.ndim == 2 else sleek.from_numpy(v).to("cuda"))
            for k, v in p0_np.items()
        }

    ids_np = rng.integers(0, vocab, size=(m,), dtype=np.int32)
    tgt_np = ((ids_np + 7) % vocab).astype(np.int32)
    offsets_np, pos_np = ag.prepare_embedding_segments(ids_np, vocab)
    batch_gpu = {
        "ids": sleek.from_numpy(ids_np).to("cuda"),
        "targets": sleek.from_numpy(tgt_np).to("cuda"),
        "offsets": sleek.from_numpy(offsets_np).to("cuda"),
        "pos": sleek.from_numpy(pos_np).to("cuda"),
    }
    batch_specs = {
        "ids": ((m,), "int32"),
        "targets": ((m,), "int32"),
        "offsets": ((vocab + 1,), "int32"),
        "pos": ((m,), "int32"),
    }

    tr_ref = ag.Trainer(
        loss_fn,
        params=_make_params(),
        batch_specs=batch_specs,
        static_inputs={"cos_t": cos_g, "sin_t": sin_g},
        lr=1.5e-2,
        max_grad_norm=1.0,
        warmup_steps=2,
        total_steps=10,
        min_lr=1.5e-3,
    )
    info = tr_ref.summary()
    assert info["cuda_graph"] is True and info["slab_savings_pct"] > 25.0

    # Measure zero allocations across steady-state single-graph steps
    loss0 = tr_ref.step(batch_gpu)
    sleek.cuda.synchronize()
    alloc_before = sleek.cuda.memory_stats()["allocations"]
    losses_ref = [loss0]
    for _ in range(9):
        losses_ref.append(tr_ref.step(batch_gpu))
    sleek.cuda.synchronize()
    alloc_after = sleek.cuda.memory_stats()["allocations"]
    assert alloc_after == alloc_before, f"expected 0 GPU allocs in Trainer.step, got {alloc_after - alloc_before}"
    assert losses_ref[-1] < losses_ref[0] * 0.5, f"expected loss drop: {losses_ref[0]:.4f} -> {losses_ref[-1]:.4f}"

    # Checkpoint resume at step 5 -> 0-bit diff across all weights and loss!
    tr_res = ag.Trainer(
        loss_fn,
        params=_make_params(),
        batch_specs=batch_specs,
        static_inputs={"cos_t": cos_g, "sin_t": sin_g},
        lr=1.5e-2,
        max_grad_norm=1.0,
        warmup_steps=2,
        total_steps=10,
        min_lr=1.5e-3,
    )
    for _ in range(5):
        tr_res.step(batch_gpu)
    ckpt = tr_res.save(tmp_path / "gpu_tr.npz", meta={"step": 5})
    for p in tr_res.params.values():
        p.zero_()
    meta = tr_res.load(ckpt)
    assert meta == {"step": 5} and tr_res.step_count == 5
    sleek.cuda.synchronize()
    alloc_r0 = sleek.cuda.memory_stats()["allocations"]
    res_tail = [tr_res.step(batch_gpu) for _ in range(5)]
    sleek.cuda.synchronize()
    alloc_r1 = sleek.cuda.memory_stats()["allocations"]
    assert alloc_r1 == alloc_r0, "expected 0 GPU allocs after resume"
    assert res_tail == losses_ref[5:], f"loss mismatch after resume: {res_tail} vs {losses_ref[5:]}"
    for k in p0_np:
        if tr_ref.params[k].dtype == sleek.bfloat16:
            np.testing.assert_array_equal(
                tr_res.params[k].view(sleek.uint16).cpu().numpy(),
                tr_ref.params[k].view(sleek.uint16).cpu().numpy(),
            )
        else:
            np.testing.assert_array_equal(_gpu_f32(tr_res.params[k]), _gpu_f32(tr_ref.params[k]))


@pytest.mark.gpu
def test_gpu_trainer_micro_steps_4_zero_allocs_matches_full_batch():
    rng = np.random.default_rng(612)
    mb, k_steps, d, h, vocab = 64, 4, 64, 128, 128
    m_full = mb * k_steps
    cos_mb, sin_mb = ag.rope_cos_sin(mb, d)
    cos_mb_g = sleek.from_numpy(cos_mb).to("cuda")
    sin_mb_g = sleek.from_numpy(sin_mb).to("cuda")
    cos_full_g = sleek.from_numpy(np.concatenate([cos_mb] * k_steps, axis=0)).to("cuda")
    sin_full_g = sleek.from_numpy(np.concatenate([sin_mb] * k_steps, axis=0)).to("cuda")

    def loss_fn(x, targets, cos_t, sin_t, ln_w, ln_b, w_gate, w_up, w_down, w_lm):
        xr = ag.rope(x, cos_t, sin_t)
        xn = ag.layer_norm(xr, ln_w, ln_b)
        mlp = ag.linear(ag.swiglu(ag.linear(xn, w_gate), ag.linear(xn, w_up)), w_down)
        return ag.cross_entropy(ag.linear(xr + mlp, w_lm), targets)

    p0_np = {
        "ln_w": np.ones((d,), dtype=np.float32),
        "ln_b": np.zeros((d,), dtype=np.float32),
        "w_gate": (rng.standard_normal((h, d)) * 0.15).astype(np.float32),
        "w_up": (rng.standard_normal((h, d)) * 0.15).astype(np.float32),
        "w_down": (rng.standard_normal((d, h)) * 0.15).astype(np.float32),
        "w_lm": (rng.standard_normal((vocab, d)) * 0.15).astype(np.float32),
    }

    def _make_params():
        return {
            k: (_to_gpu_bf16(v) if v.ndim == 2 else sleek.from_numpy(v).to("cuda"))
            for k, v in p0_np.items()
        }

    x_full_np = (rng.standard_normal((m_full, d)) * 0.4).astype(np.float32)
    y_full_np = rng.integers(0, vocab, size=(m_full,), dtype=np.int32)
    micro_batches = [
        {
            "x": _to_gpu_bf16(x_full_np[i * mb : (i + 1) * mb]),
            "targets": sleek.from_numpy(y_full_np[i * mb : (i + 1) * mb]).to("cuda"),
        }
        for i in range(k_steps)
    ]

    tr_full = ag.Trainer(
        loss_fn,
        params=_make_params(),
        batch_specs={"x": ((m_full, d), "bfloat16"), "targets": ((m_full,), "int32")},
        static_inputs={"cos_t": cos_full_g, "sin_t": sin_full_g},
        lr=1e-2,
        max_grad_norm=1.0,
    )
    tr_full.step({"x": _to_gpu_bf16(x_full_np), "targets": sleek.from_numpy(y_full_np).to("cuda")})

    tr_acc = ag.Trainer(
        loss_fn,
        params=_make_params(),
        batch_specs={"x": ((mb, d), "bfloat16"), "targets": ((mb,), "int32")},
        static_inputs={"cos_t": cos_mb_g, "sin_t": sin_mb_g},
        lr=1e-2,
        max_grad_norm=1.0,
        micro_steps=k_steps,
    )
    sleek.cuda.synchronize()
    alloc0 = sleek.cuda.memory_stats()["allocations"]
    tr_acc.step(micro_batches)
    sleek.cuda.synchronize()
    alloc1 = sleek.cuda.memory_stats()["allocations"]
    assert alloc1 == alloc0, f"expected 0 GPU allocs in micro_steps=4 Trainer.step, got {alloc1 - alloc0}"

    sd_acc = tr_acc.optimizer.state_dict()
    sd_full = tr_full.optimizer.state_dict()
    for k in p0_np:
        mk = f"master.{k}"
        a = sd_acc[mk] if mk in sd_acc else _gpu_f32(tr_acc.params[k])
        b = sd_full[mk] if mk in sd_full else _gpu_f32(tr_full.params[k])
        rel = float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-8))
        assert rel < 2.5e-2, f"param {k} mismatch: rel_l2={rel:.4e}"


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="requires CUDA GPU")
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


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="requires CUDA GPU")
def test_gpu_token_to_loss_single_graph_lm_training():
    """Full Token-ID-to-Loss single-CUDAGraph LM training: embedding -> layer_norm -> SwiGLU -> xent -> clipped AdamW."""
    M, V, D, F = 128, 256, 128, 256

    def token_lm(emb, ids, offs, pos, ln_w, ln_b, w_gate, w_up, w_down, w_head, b_head, targets):
        x = ag.embedding(emb, ids, offsets=offs, pos=pos)
        h = ag.layer_norm(x, ln_w, ln_b, eps=1e-5)
        mlp = ag.linear(ag.swiglu(ag.linear(h, w_gate), ag.linear(h, w_up)), w_down)
        logits = ag.linear(x + mlp, w_head, b_head)
        return ag.cross_entropy(logits, targets)

    step = ag.value_and_grad(
        token_lm,
        specs={
            "emb": ((V, D), "bfloat16"),
            "ids": ((M,), "int32"),
            "offs": ((V + 1,), "int32"),
            "pos": ((M,), "int32"),
            "ln_w": ((D,), "float32"),
            "ln_b": ((D,), "float32"),
            "w_gate": ((F, D), "bfloat16"),
            "w_up": ((F, D), "bfloat16"),
            "w_down": ((D, F), "bfloat16"),
            "w_head": ((V, D), "bfloat16"),
            "b_head": ((V,), "float32"),
            "targets": ((M,), "int32"),
        },
        argnums=(0, 4, 5, 6, 7, 8, 9, 10),
        name="r57_token_lm",
    )
    rng = np.random.default_rng(573)
    ids_np = rng.integers(0, V, size=(M,), dtype=np.int32)
    offs_np, pos_np = ag.prepare_embedding_segments(ids_np, V)
    sd, sf = 1.0 / np.sqrt(D), 1.0 / np.sqrt(F)
    np_in = {
        "emb": (rng.standard_normal((V, D)) * 0.4).astype(np.float32),
        "ids": ids_np,
        "offs": offs_np,
        "pos": pos_np,
        "ln_w": np.ones((D,), dtype=np.float32),
        "ln_b": np.zeros((D,), dtype=np.float32),
        "w_gate": (rng.standard_normal((F, D)) * sd).astype(np.float32),
        "w_up": (rng.standard_normal((F, D)) * sd).astype(np.float32),
        "w_down": (rng.standard_normal((D, F)) * sf).astype(np.float32),
        "w_head": (rng.standard_normal((V, D)) * sd).astype(np.float32),
        "b_head": np.zeros((V,), dtype=np.float32),
        "targets": rng.integers(0, V, size=(M,), dtype=np.int32),
    }

    # Check deterministic d_emb gradient parity vs CPU float64 oracle first
    loss_ref, grads_ref = step.run_numpy(np_in)
    pers = {
        sp.name: (
            sleek.from_numpy(np_in[sp.name]).to("cuda")
            if sp.dtype in ("int32", "float32")
            else _to_bf16_gpu(np_in[sp.name])
        )
        for sp in step.input_specs
    }
    runner = step.compile_gpu(pers, device="cuda", strict_ctx=True, poison_freed=False)
    runner.run_eager()
    sleek.cuda.synchronize()
    assert abs(runner.loss() - loss_ref) / max(abs(loss_ref), 1.0) < 1.5e-2
    d_emb_gpu = runner.grads()["emb"].cpu().numpy()
    rel_emb = float(np.linalg.norm(d_emb_gpu - grads_ref["emb"]) / max(float(np.linalg.norm(grads_ref["emb"])), 1e-12))
    assert np.all(np.isfinite(d_emb_gpu)) and rel_emb < 2.5e-2, f"d_emb rel_l2={rel_emb}"

    # Capture entire token-ID-to-loss + gradient-clipped AdamW training step into ONE CUDAGraph
    trainable = {k: pers[k] for k in step.wrt_names}
    opt = ag.AdamW(trainable, lr=3e-2, max_grad_norm=1.0, weight_decay=0.01, master_weights=True)
    runner.capture_train_step(opt, warmup=1)
    l0 = runner.loss()
    allocs0 = sleek.cuda.memory_stats()["allocations"]
    for s in range(20):
        opt.set_lr(ag.cosine_lr(s, max_lr=4e-2, min_lr=4e-3, warmup_steps=3, total_steps=20))
        runner.train_step()
    sleek.cuda.synchronize()
    allocs1 = sleek.cuda.memory_stats()["allocations"]
    l1 = runner.loss()
    assert allocs1 == allocs0, f"expected 0 allocs across 20 token-LM steps, got {allocs1 - allocs0}"
    assert l1 < l0 * 0.25, f"expected sharp token-LM loss drop, got {l0:.4f} -> {l1:.4f}"


@pytest.mark.gpu
def test_gpu_grad_accum_4_microsteps_equals_full_batch_zero_allocs():
    """Verify 4x micro-batch (M=64) static-arena gradient accumulation matches a single full-batch
    (M=256) step across rope + layer_norm + SwiGLU + cross_entropy + clipped AdamW with 0 loop allocs."""
    K_ACC = 4
    MB = 64
    B_FULL = MB * K_ACC
    D, F, V = 64, 128, 64
    cos_mb, sin_mb = ag.rope_cos_sin(seq_len=MB, head_dim=64)

    def make_step(m: int, name: str):
        def fn(x, cos, sin, ln_w, ln_b, w_gate, w_up, w_down, w_head, b_head, targets):
            xr = ag.rope(x, cos, sin)
            h = ag.layer_norm(xr, ln_w, ln_b, eps=1e-5)
            mlp = ag.linear(ag.swiglu(ag.linear(h, w_gate), ag.linear(h, w_up)), w_down)
            logits = ag.linear(xr + mlp, w_head, b_head)
            return ag.cross_entropy(logits, targets)

        return ag.value_and_grad(
            fn,
            specs={
                "x": ((m, D), "bfloat16"),
                "cos": ((MB, D // 2), "float32"),
                "sin": ((MB, D // 2), "float32"),
                "ln_w": ((D,), "float32"),
                "ln_b": ((D,), "float32"),
                "w_gate": ((F, D), "bfloat16"),
                "w_up": ((F, D), "bfloat16"),
                "w_down": ((D, F), "bfloat16"),
                "w_head": ((V, D), "bfloat16"),
                "b_head": ((V,), "float32"),
                "targets": ((m,), "int32"),
            },
            argnums=(3, 4, 5, 6, 7, 8, 9),
            name=name,
        )

    rng = np.random.default_rng(609)
    sd, sf = 1.0 / np.sqrt(D), 1.0 / np.sqrt(F)
    x_full = (rng.standard_normal((B_FULL, D)) * 0.4).astype(np.float32)
    t_full = rng.integers(0, V, size=(B_FULL,), dtype=np.int32)
    base_params = {
        "ln_w": (1.0 + 0.05 * rng.standard_normal((D,))).astype(np.float32),
        "ln_b": (0.05 * rng.standard_normal((D,))).astype(np.float32),
        "w_gate": (rng.standard_normal((F, D)) * sd).astype(np.float32),
        "w_up": (rng.standard_normal((F, D)) * sd).astype(np.float32),
        "w_down": (rng.standard_normal((D, F)) * sf).astype(np.float32),
        "w_head": (rng.standard_normal((V, D)) * sd).astype(np.float32),
        "b_head": np.zeros((V,), dtype=np.float32),
    }

    def _build_pers(step_obj, x_arr, t_arr):
        all_in = {**base_params, "x": x_arr, "cos": cos_mb, "sin": sin_mb, "targets": t_arr}
        out = {}
        for sp in step_obj.input_specs:
            if sp.dtype == "int32":
                out[sp.name] = sleek.from_numpy(all_in[sp.name]).to("cuda")
            elif sp.dtype == "float32":
                out[sp.name] = sleek.from_numpy(all_in[sp.name]).to("cuda")
            else:
                out[sp.name] = _to_gpu_bf16(all_in[sp.name])
        return out

    # 1. Single full-batch step (M = 256)
    step_full = make_step(B_FULL, "r60_full_256")
    pers_full = _build_pers(step_full, x_full, t_full)
    run_full = step_full.compile_gpu(pers_full, device="cuda", strict_ctx=True, poison_freed=False)
    tr_full = {k: pers_full[k] for k in step_full.wrt_names}
    opt_full = ag.AdamW(tr_full, lr=2e-2, weight_decay=0.01, max_grad_norm=1.0, master_weights=True)
    run_full.capture_train_step(opt_full, warmup=1)
    run_full.train_step()
    sleek.cuda.synchronize()
    full_master = {k: opt_full.arena.view("master", k).cpu().numpy().copy() for k in step_full.wrt_names}
    full_gn = opt_full.grad_norm()

    # 2. 4x micro-batch (M = 64) static-arena gradient accumulation
    step_mb = make_step(MB, "r60_mb_64")
    pers_mb = _build_pers(step_mb, x_full[:MB], t_full[:MB])
    run_mb = step_mb.compile_gpu(pers_mb, device="cuda", strict_ctx=True, poison_freed=False)
    tr_mb = {k: pers_mb[k] for k in step_mb.wrt_names}
    opt_mb = ag.AdamW(tr_mb, lr=2e-2, weight_decay=0.01, max_grad_norm=1.0, master_weights=True)
    run_mb.capture_accum_step(opt_mb, micro_steps=K_ACC, warmup=1)
    assert opt_mb.step_count == 0

    # Pre-stage the 4 micro-batches on GPU so the timed loop has literally 0 allocations
    mb_xs = [_to_gpu_bf16(x_full[i * MB : (i + 1) * MB]) for i in range(K_ACC)]
    mb_ts = [sleek.from_numpy(t_full[i * MB : (i + 1) * MB]).to("cuda") for i in range(K_ACC)]

    allocs0 = sleek.cuda.memory_stats()["allocations"]
    for i in range(K_ACC):
        pers_mb["x"].copy_(mb_xs[i])
        pers_mb["targets"].copy_(mb_ts[i])
        run_mb.accum_step()
    run_mb.apply_accum()
    sleek.cuda.synchronize()
    allocs1 = sleek.cuda.memory_stats()["allocations"]
    assert allocs1 == allocs0, f"expected 0 allocations during grad accum loop, got {allocs1 - allocs0}"
    assert opt_mb.step_count == 1

    # Verify accum buffers were zeroed cleanly after apply_accum()
    for wn, buf in run_mb.accum_grads().items():
        assert float(np.max(np.abs(buf.cpu().numpy()))) == 0.0, f"accum[{wn}] not zeroed!"

    # Verify global grad norm and FP32 master weights match full-batch step!
    assert abs(opt_mb.grad_norm() - full_gn) / max(full_gn, 1e-6) < 1e-2
    for wn in step_mb.wrt_names:
        got = opt_mb.arena.view("master", wn).cpu().numpy()
        ref = full_master[wn]
        rel = float(np.linalg.norm(got - ref) / max(float(np.linalg.norm(ref)), 1e-12))
        assert rel < 1.5e-3, f"master[{wn}]: rel_l2={rel}"
