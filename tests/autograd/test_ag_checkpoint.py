# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests: zero-pickle AdamW state serialization & checkpointing (0-bit CUDAGraph resume)
and Showcase 08 --mode token-lm."""
import numpy as np
import pytest
from _helpers import to_gpu_bf16 as _to_gpu_bf16

import sleek
import sleek.autograd as ag


def test_cpu_zero_pickle_checkpoint_and_adamw_resume_exact(tmp_path):
    rng = np.random.default_rng(590)
    p0 = {
        "w": (rng.standard_normal((8, 12)) * 0.3).astype(np.float32),
        "b": (rng.standard_normal((8,)) * 0.1).astype(np.float32),
    }
    grads_seq = [
        {
            "w": (rng.standard_normal((8, 12)) * 0.4).astype(np.float32),
            "b": (rng.standard_normal((8,)) * 0.4).astype(np.float32),
        }
        for _ in range(10)
    ]

    # Uninterrupted 10-step reference
    p_ref = {k: v.copy() for k, v in p0.items()}
    opt_ref = ag.AdamW(p_ref, lr=1e-2, weight_decay=0.01, max_grad_norm=0.8)
    for idx, g in enumerate(grads_seq):
        opt_ref.set_lr(ag.cosine_lr(idx, warmup_steps=2, total_steps=10, max_lr=1e-2, min_lr=1e-3))
        opt_ref.step(g)

    # Interrupted at step 5 -> save_checkpoint -> corrupt -> load_checkpoint -> steps 5..9
    p_res = {k: v.copy() for k, v in p0.items()}
    opt_res = ag.AdamW(p_res, lr=1e-2, weight_decay=0.01, max_grad_norm=0.8)
    for idx in range(5):
        opt_res.set_lr(ag.cosine_lr(idx, warmup_steps=2, total_steps=10, max_lr=1e-2, min_lr=1e-3))
        opt_res.step(grads_seq[idx])

    ckpt = ag.save_checkpoint(tmp_path / "mid.sleekckpt", p_res, opt_res, meta={"epoch": 1, "tag": "r59"})
    assert ckpt.is_file()
    # Verify strictly allow_pickle=False readable
    with np.load(ckpt, allow_pickle=False) as z:
        assert "param.w" in z.files and "opt.m.w" in z.files and "__meta_json__" in z.files

    # Corrupt weights & reset optimizer
    p_res["w"][...] = -999.0
    p_res["b"][...] = 777.0
    opt_res.reset_step_state()
    opt_res.set_lr(0.999)

    meta = ag.load_checkpoint(ckpt, p_res, opt_res)
    assert meta == {"epoch": 1, "tag": "r59"}
    assert opt_res.step_count == 5

    for idx in range(5, 10):
        opt_res.set_lr(ag.cosine_lr(idx, warmup_steps=2, total_steps=10, max_lr=1e-2, min_lr=1e-3))
        opt_res.step(grads_seq[idx])

    for k in p0:
        np.testing.assert_array_equal(p_res[k], p_ref[k])
    assert opt_res.step_count == opt_ref.step_count


def test_cpu_checkpoint_validation_errors(tmp_path):
    p = {"w": np.zeros((4, 4), dtype=np.float32)}
    ckpt = ag.save_checkpoint(tmp_path / "p.npz", p)
    with pytest.raises(ValueError, match="shape"):
        ag.load_checkpoint(ckpt, {"w": np.zeros((4, 8), dtype=np.float32)})
    with pytest.raises(ValueError, match="missing parameter"):
        ag.load_checkpoint(ckpt, {"other": np.zeros((4, 4), dtype=np.float32)})
    with pytest.raises(ValueError, match="optimizer state"):
        ag.load_checkpoint(ckpt, p, ag.AdamW(p, lr=1e-2))


@pytest.mark.gpu
def test_gpu_cudagraph_checkpoint_resume_zero_bit_diff(tmp_path):
    """Train 6 single-CUDAGraph steps -> save_checkpoint -> train 6 more (12 total),
    then corrupt weights/optimizer, load_checkpoint in-place, and replay the SAME CUDAGraph
    6 more times -> 0-bit diff across BF16 weights, FP32 master, m, v, and loss."""
    M, D, F, V = 64, 64, 128, 64

    def lm_loss(emb, ln_w, ln_b, w_gate, w_up, w_down, w_head, b_head, token_ids, emb_offsets, emb_pos, targets):
        x = ag.embedding(emb, token_ids, offsets=emb_offsets, pos=emb_pos)
        h = ag.layer_norm(x, ln_w, ln_b, eps=1e-5)
        mlp = ag.linear(ag.swiglu(ag.linear(h, w_gate), ag.linear(h, w_up)), w_down)
        logits = ag.linear(x + mlp, w_head, b_head)
        return ag.cross_entropy(logits, targets)

    step = ag.value_and_grad(
        lm_loss,
        specs={
            "emb": ((V, D), "bfloat16"),
            "ln_w": ((D,), "float32"),
            "ln_b": ((D,), "float32"),
            "w_gate": ((F, D), "bfloat16"),
            "w_up": ((F, D), "bfloat16"),
            "w_down": ((D, F), "bfloat16"),
            "w_head": ((V, D), "bfloat16"),
            "b_head": ((V,), "float32"),
            "token_ids": ((M,), "int32"),
            "emb_offsets": ((V + 1,), "int32"),
            "emb_pos": ((M,), "int32"),
            "targets": ((M,), "int32"),
        },
        argnums=(0, 1, 2, 3, 4, 5, 6, 7),
        name="r59_gpu_ckpt_resume",
    )

    rng = np.random.default_rng(591)
    sd, sf = 1.0 / np.sqrt(D), 1.0 / np.sqrt(F)
    tok_ids = rng.integers(0, V, size=(M,), dtype=np.int32)
    offs, pos = ag.prepare_embedding_segments(tok_ids, vocab_size=V)
    np_in = {
        "emb": (rng.standard_normal((V, D)) * 0.25).astype(np.float32),
        "ln_w": np.ones((D,), dtype=np.float32),
        "ln_b": np.zeros((D,), dtype=np.float32),
        "w_gate": (rng.standard_normal((F, D)) * sd).astype(np.float32),
        "w_up": (rng.standard_normal((F, D)) * sd).astype(np.float32),
        "w_down": (rng.standard_normal((D, F)) * sf).astype(np.float32),
        "w_head": (rng.standard_normal((V, D)) * sd).astype(np.float32),
        "b_head": np.zeros((V,), dtype=np.float32),
        "token_ids": tok_ids,
        "emb_offsets": offs,
        "emb_pos": pos,
        "targets": (tok_ids + 1) % V,
    }
    pers = {
        sp.name: (
            sleek.from_numpy(np_in[sp.name]).to("cuda")
            if sp.dtype == "int32"
            else (
                sleek.from_numpy(np_in[sp.name]).to("cuda")
                if sp.dtype == "float32"
                else _to_gpu_bf16(np_in[sp.name])
            )
        )
        for sp in step.input_specs
    }
    runner = step.compile_gpu(pers, device="cuda", strict_ctx=True, poison_freed=False)
    trainable = {k: pers[k] for k in step.wrt_names}
    ptrs_before = {k: int(v.data_ptr()) for k, v in trainable.items()}
    opt = ag.AdamW(trainable, lr=2e-2, weight_decay=0.01, max_grad_norm=1.0, master_weights=True)
    runner.capture_train_step(opt, warmup=1)

    # First 6 steps -> save checkpoint
    for s_idx in range(6):
        opt.set_lr(ag.cosine_lr(s_idx, warmup_steps=2, total_steps=12, max_lr=2e-2, min_lr=2e-3))
        runner.train_step()
    ckpt_p = ag.save_checkpoint(tmp_path / "gpu_step6.npz", trainable, opt, meta={"step": opt.step_count})

    # Continue uninterrupted for steps 6..11
    for s_idx in range(6, 12):
        opt.set_lr(ag.cosine_lr(s_idx, warmup_steps=2, total_steps=12, max_lr=2e-2, min_lr=2e-3))
        runner.train_step()
    sleek.cuda.synchronize()
    ref_loss = runner.loss()
    ref_params = {k: v.cpu().numpy().copy() for k, v in trainable.items()}
    ref_opt = opt.state_dict()

    # Corrupt all GPU weights & optimizer state, then load checkpoint in-place (NO graph recapture!)
    for v in trainable.values():
        v.fill_(0.0)
    opt.reset_step_state()
    opt.arena.storage("m").fill_(123.0)
    opt.arena.storage("v").fill_(456.0)
    loaded_meta = ag.load_checkpoint(ckpt_p, trainable, opt)
    assert loaded_meta["step"] == 6
    assert opt.step_count == 6
    assert {k: int(v.data_ptr()) for k, v in trainable.items()} == ptrs_before

    # Replay the SAME captured CUDAGraph for steps 6..11
    allocs0 = sleek.cuda.memory_stats()["allocations"]
    for s_idx in range(6, 12):
        opt.set_lr(ag.cosine_lr(s_idx, warmup_steps=2, total_steps=12, max_lr=2e-2, min_lr=2e-3))
        runner.train_step()
    sleek.cuda.synchronize()
    allocs1 = sleek.cuda.memory_stats()["allocations"]
    assert allocs1 == allocs0

    assert runner.loss() == ref_loss
    for k, v in trainable.items():
        np.testing.assert_array_equal(v.cpu().numpy(), ref_params[k])
    got_opt = opt.state_dict()
    for k in ref_opt:
        np.testing.assert_array_equal(got_opt[k], ref_opt[k])


def _run_with_cpu_poison(step: ag.AutogradStep, inputs: dict[str, np.ndarray]):
    """Run CPU step with strict_ctx=True AND NaN-poisoning every freed transient slab slot."""
    plan = step.slab_plan
    plan.verify_no_overlap()
    slabs: dict[str, np.ndarray] = {
        pool: np.zeros(nbytes, dtype=np.uint8) for pool, nbytes in plan.slab_bytes.items() if nbytes > 0
    }
    ctx: dict[str, np.ndarray] = {}
    for sp in step.input_specs:
        ctx[sp.name] = np.array(inputs[sp.name], dtype=np.float64 if sp.dtype == "float64" else np.float32, copy=True)
        if sp.dtype == "int32":
            ctx[sp.name] = np.array(inputs[sp.name], dtype=np.int32, copy=True)
    # Persistent outputs (loss + wrt grads)
    for tname, sp in step.step_graph.specs.items():
        if sp.persistent and tname not in ctx:
            dt = np.float64 if sp.dtype == "float64" else np.float32
            ctx[tname] = np.zeros(sp.shape, dtype=dt)
    # Transient views inside byte slabs (exact same slab layout as StepGraphRunner)
    for name, pl in plan.placements.items():
        sp = step.step_graph.specs[name]
        dt = np.float64 if sp.dtype == "float64" else (np.int32 if sp.dtype == "int32" else np.float32)
        if sp.dtype == "bfloat16":
            # CPU reference runs float32 inside a dedicated array for bfloat16 specs
            ctx[name] = np.zeros(sp.shape, dtype=np.float32)
        else:
            raw = slabs[pl.pool][pl.slab_offset : pl.end_offset]
            ctx[name] = raw.view(dt).reshape(sp.shape)

    def _poison(_op, dead):
        for pl in dead:
            sp = step.step_graph.specs[pl.name]
            if sp.dtype == "bfloat16":
                ctx[pl.name].fill(np.nan)
            else:
                slabs[pl.pool][pl.slab_offset : pl.end_offset] = 0xFF

    step.step_graph.run(plan, ctx, strict_ctx=True, poison_fn=_poison)
    return float(np.asarray(ctx[step.loss_name]).reshape(-1)[0]), {wn: ctx[f"d_{wn}"].copy() for wn in step.wrt_names}


def test_r66_checkpoint_4layer_swiglu_vram_parity_and_poison():
    """4-layer residual SwiGLU MLP: checkpoint cuts real slab VRAM >45%, exact float64 parity & NaN-poison PASS."""
    m, d, f, layers = 64, 32, 96, 4

    def _build(use_ckpt: bool) -> ag.AutogradStep:
        def layer_fn(x, g, wg, wu, wd):
            h = ag.rms_norm(x, g, eps=1e-5)
            mlp = ag.linear(ag.swiglu(ag.linear(h, wg), ag.linear(h, wu)), wd)
            return x + mlp

        def loss_fn(*args):
            x = args[0]
            target = args[-1]
            for li in range(layers):
                g, wg, wu, wd = args[1 + 4 * li : 1 + 4 * (li + 1)]
                if use_ckpt:
                    x = ag.checkpoint(layer_fn, x, g, wg, wu, wd)
                else:
                    x = layer_fn(x, g, wg, wu, wd)
            return ag.mse_loss(x, target)

        specs: dict[str, tuple[tuple[int, ...], str]] = {"x": ((m, d), "float64")}
        for li in range(layers):
            specs[f"g{li}"] = ((d,), "float64")
            specs[f"wg{li}"] = ((f, d), "float64")
            specs[f"wu{li}"] = ((f, d), "float64")
            specs[f"wd{li}"] = ((d, f), "float64")
        specs["target"] = ((m, d), "float64")
        return ag.value_and_grad(loss_fn, specs=specs, argnums=tuple(range(1 + 4 * layers)), name=f"mlp4_{use_ckpt}")

    s_base = _build(False)
    s_ckpt = _build(True)

    # Real GPU slab VRAM MUST shrink dramatically with ag.checkpoint
    base_slab = s_base.slab_plan.planned_transient_bytes
    ckpt_slab = s_ckpt.slab_plan.planned_transient_bytes
    assert ckpt_slab < base_slab * 0.55, f"expected >45% real slab reduction: base={base_slab}, ckpt={ckpt_slab}"

    # Dead-recomputation pruning: trailing `linear(..., wd)` and `add` in each layer must NOT be recomputed!
    recomp_kinds = [m["kind"] for m in s_ckpt.block_meta if m.get("phase_mode") == "recompute"]
    assert "add" not in recomp_kinds
    # Each layer has 3 linears (wg, wu, wd); only wg & wu are recomputed (2 * 4 = 8, not 12)
    assert recomp_kinds.count("linear") == 2 * layers

    rng = np.random.default_rng(6601)
    inputs: dict[str, np.ndarray] = {"x": rng.standard_normal((m, d)) * 0.4}
    for li in range(layers):
        inputs[f"g{li}"] = 1.0 + 0.1 * rng.standard_normal((d,))
        inputs[f"wg{li}"] = rng.standard_normal((f, d)) * (1.0 / np.sqrt(d))
        inputs[f"wu{li}"] = rng.standard_normal((f, d)) * (1.0 / np.sqrt(d))
        inputs[f"wd{li}"] = rng.standard_normal((d, f)) * (1.0 / np.sqrt(f))
    inputs["target"] = rng.standard_normal((m, d)) * 0.4

    loss_b, grads_b = s_base.run_numpy(inputs)
    loss_c, grads_c = _run_with_cpu_poison(s_ckpt, inputs)

    assert np.isclose(loss_b, loss_c, rtol=1e-13, atol=1e-13)
    for k in grads_b:
        assert np.allclose(grads_b[k], grads_c[k], rtol=1e-12, atol=1e-12), f"grad mismatch on {k}"


def test_r66_checkpoint_shared_weights_multi_output_and_custom_vjp():
    """Verify tied weights across checkpoints, tuple returns, custom_vjp inside checkpoint, and finite-diff check_grad."""
    m, d = 8, 6

    def _custom_scale_sq(x: ag.Var) -> ag.Var:
        xn = x.name

        def _f(ctx, outs):
            ctx[outs[0]][...] = 0.5 * (ctx[xn] ** 2)

        def _b(ctx, douts, dins):
            if dins[0] is not None:
                ctx[dins[0]][...] = ctx[douts[0]] * ctx[xn]

        return ag.custom_vjp("half_sq", inputs=(x,), out_specs=(("hsq", x.shape, x.dtype),), fwd_numpy=_f, bwd_numpy=_b)[0]

    def block_multi(x, w_shared):
        h = ag.linear(x, w_shared)
        aux = _custom_scale_sq(ag.tanh(h))
        return x + ag.silu(h), aux

    def _build(use_ckpt: bool) -> ag.AutogradStep:
        def fn(x, w_shared, target):
            if use_ckpt:
                h1, a1 = ag.checkpoint(block_multi, x, w_shared)
                h2, a2 = ag.checkpoint(block_multi, h1, w_shared)
            else:
                h1, a1 = block_multi(x, w_shared)
                h2, a2 = block_multi(h1, w_shared)
            return ag.mse_loss(h2 + a1 + a2, target)

        return ag.value_and_grad(
            fn,
            specs={"x": ((m, d), "float64"), "w_shared": ((d, d), "float64"), "target": ((m, d), "float64")},
            argnums=(0, 1),
        )

    s_base = _build(False)
    s_ckpt = _build(True)
    rng = np.random.default_rng(6602)
    inp = {
        "x": rng.standard_normal((m, d)) * 0.5,
        "w_shared": rng.standard_normal((d, d)) * 0.3,
        "target": rng.standard_normal((m, d)) * 0.5,
    }
    lb, gb = s_base.run_numpy(inp)
    lc, gc = _run_with_cpu_poison(s_ckpt, inp)
    assert np.isclose(lb, lc, rtol=1e-13, atol=1e-13)
    for k in gb:
        assert np.allclose(gb[k], gc[k], rtol=1e-12, atol=1e-12)

    rep = s_ckpt.check_grad(inp, eps=1e-6, atol=1e-5, rtol=1e-4)
    assert rep.passed, rep.explain()


def test_r66_checkpoint_attention_softmax_rope_transpose_cpu_parity():
    """Checkpointed causal GQA attention + 4-D RoPE + transpose + softmax router matches uncheckpointed bit-tightly."""
    b, t, hq, hkv, hd = 2, 8, 4, 2, 8
    d_model = hq * hd
    d_kv = hkv * hd
    cos_np, sin_np = ag.rope_cos_sin(t, hd)

    def attn_block(x, g, wq, wk, wv, wo, wr, cos, sin):
        h = ag.rms_norm(x, g, eps=1e-5)
        q = ag.rope(ag.transpose(ag.reshape(ag.linear(h, wq), (b, t, hq, hd)), 1, 2), cos, sin)
        k = ag.rope(ag.transpose(ag.reshape(ag.linear(h, wk), (b, t, hkv, hd)), 1, 2), cos, sin)
        v = ag.transpose(ag.reshape(ag.linear(h, wv), (b, t, hkv, hd)), 1, 2)
        ao = ag.reshape(ag.transpose(ag.attention(q, k, v, causal=True), 1, 2), (b * t, d_model))
        gate = ag.softmax(ag.linear(h, wr), axis=-1)
        return x + ag.linear(ao, wo) * gate

    def _build(use_ckpt: bool) -> ag.AutogradStep:
        def fn(x, g, wq, wk, wv, wo, wr, cos, sin, target):
            y = ag.checkpoint(attn_block, x, g, wq, wk, wv, wo, wr, cos, sin) if use_ckpt else attn_block(x, g, wq, wk, wv, wo, wr, cos, sin)
            return ag.mse_loss(y, target)

        return ag.value_and_grad(
            fn,
            specs={
                "x": ((b * t, d_model), "float64"),
                "g": ((d_model,), "float64"),
                "wq": ((d_model, d_model), "float64"),
                "wk": ((d_kv, d_model), "float64"),
                "wv": ((d_kv, d_model), "float64"),
                "wo": ((d_model, d_model), "float64"),
                "wr": ((d_model, d_model), "float64"),
                "cos": ((t, hd // 2), "float64"),
                "sin": ((t, hd // 2), "float64"),
                "target": ((b * t, d_model), "float64"),
            },
            argnums=(0, 1, 2, 3, 4, 5, 6),
        )

    s_base = _build(False)
    s_ckpt = _build(True)
    # Both attention and softmax MUST be marked for recompute (GPU backward requires their outputs / lse)
    recomp_kinds = [m["kind"] for m in s_ckpt.block_meta if m.get("phase_mode") == "recompute"]
    assert "attention" in recomp_kinds
    assert "softmax" in recomp_kinds

    rng = np.random.default_rng(6603)
    sc = 1.0 / np.sqrt(d_model)
    inp = {
        "x": rng.standard_normal((b * t, d_model)) * 0.3,
        "g": 1.0 + 0.05 * rng.standard_normal((d_model,)),
        "wq": rng.standard_normal((d_model, d_model)) * sc,
        "wk": rng.standard_normal((d_kv, d_model)) * sc,
        "wv": rng.standard_normal((d_kv, d_model)) * sc,
        "wo": rng.standard_normal((d_model, d_model)) * sc,
        "wr": rng.standard_normal((d_model, d_model)) * sc,
        "cos": cos_np.astype(np.float64),
        "sin": sin_np.astype(np.float64),
        "target": rng.standard_normal((b * t, d_model)) * 0.3,
    }
    lb, gb = s_base.run_numpy(inp)
    lc, gc = _run_with_cpu_poison(s_ckpt, inp)
    assert np.isclose(lb, lc, rtol=1e-13, atol=1e-13)
    for k in gb:
        assert np.allclose(gb[k], gc[k], rtol=1e-11, atol=1e-11), f"mismatch on {k}"


def test_r66_checkpoint_error_handling_and_noop():
    """Nested checkpoint raises ValueError; outside trace raises RuntimeError; 0-op checkpoint is a no-op."""
    with pytest.raises(RuntimeError, match="sleek.autograd"):
        ag.checkpoint(lambda x: x, 1)

    with pytest.raises(ValueError, match="nested checkpoints"):
        ag.value_and_grad(
            lambda x: ag.checkpoint(lambda a: ag.checkpoint(lambda b: ag.silu(b), a), x).sum(),
            specs={"x": ((4,), "float64")},
        )

    # 0-op checkpoint is a clean no-op
    step = ag.value_and_grad(
        lambda x: ag.checkpoint(lambda a: a, x).sum(),
        specs={"x": ((4,), "float64")},
    )
    loss, grads = step.run_numpy({"x": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)})
    assert np.isclose(loss, 10.0)
    assert np.allclose(grads["x"], np.ones(4, dtype=np.float64))


@pytest.mark.gpu
def test_gpu_r66_checkpoint_4layer_trainer_vram_poison_and_bitexact():
    """Live Blackwell GPU: 4-layer SwiGLU+softmax ag.Trainer with ag.checkpoint cuts real slab VRAM >50%,
    passes poison_freed=True, runs with 0 loop allocs, and matches uncheckpointed weights 0-bit exact!"""
    import hashlib

    import sleek

    def _to_gpu(arr: np.ndarray, dt_name: str):
        if dt_name == "float32":
            return sleek.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to("cuda")
        u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
        bf16_u16 = ((u32 + ((u32 >> 16) & np.uint32(1)) + np.uint32(0x7FFF)) >> 16).astype(np.uint16)
        return sleek.from_numpy(bf16_u16).to("cuda").view(sleek.bfloat16).view(*arr.shape)

    m, d, f, v, layers, k_steps = 256, 256, 512, 256, 4, 2
    rng = np.random.default_rng(6604)
    sd, sf = 1.0 / np.sqrt(d), 1.0 / np.sqrt(f)
    cos_np, sin_np = ag.rope_cos_sin(seq_len=m, head_dim=d)

    base_params_np: dict[str, np.ndarray] = {"emb": (rng.standard_normal((v, d)) * 0.25).astype(np.float32)}
    for li in range(layers):
        base_params_np[f"g_{li}"] = (1.0 + 0.05 * rng.standard_normal((d,))).astype(np.float32)
        base_params_np[f"wg_{li}"] = (rng.standard_normal((f, d)) * sd).astype(np.float32)
        base_params_np[f"wu_{li}"] = (rng.standard_normal((f, d)) * sd).astype(np.float32)
        base_params_np[f"wd_{li}"] = (rng.standard_normal((d, f)) * sf).astype(np.float32)
        base_params_np[f"wr_{li}"] = (rng.standard_normal((f, d)) * sd).astype(np.float32)
    base_params_np["w_head"] = (rng.standard_normal((v, d)) * sd).astype(np.float32)

    mbs_np = []
    for _ in range(k_steps):
        ids = rng.integers(0, v, size=(m,), dtype=np.int32)
        off, pos = ag.prepare_embedding_segments(ids, vocab_size=v)
        mbs_np.append({"token_ids": ids, "targets": ((ids + 1) % v).astype(np.int32), "emb_offsets": off, "emb_pos": pos})

    batch_specs = {
        "token_ids": ((m,), "int32"),
        "targets": ((m,), "int32"),
        "emb_offsets": ((v + 1,), "int32"),
        "emb_pos": ((m,), "int32"),
    }

    def _layer(h, cos_t, sin_t, g, wg, wu, wd, wr):
        hr = ag.rope(h, cos_t, sin_t)
        xn = ag.rms_norm(hr, g)
        sw = ag.swiglu(ag.linear(xn, wg), ag.linear(xn, wu))
        gate = ag.softmax(ag.linear(xn, wr), axis=-1)
        return h + ag.linear(sw * gate, wd)

    def _run_mode(use_ckpt: bool):
        def loss_fn(token_ids, targets, emb_offsets, emb_pos, cos_t, sin_t, emb, **w):
            h = ag.embedding(emb, token_ids, offsets=emb_offsets, pos=emb_pos)
            for li in range(layers):
                args_l = (h, cos_t, sin_t, w[f"g_{li}"], w[f"wg_{li}"], w[f"wu_{li}"], w[f"wd_{li}"], w[f"wr_{li}"])
                h = ag.checkpoint(_layer, *args_l) if use_ckpt else _layer(*args_l)
            return ag.cross_entropy(ag.linear(h, w["w_head"]), targets)

        params = {k: _to_gpu(arr, "bfloat16" if arr.ndim == 2 else "float32") for k, arr in base_params_np.items()}
        static_in = {"cos_t": sleek.from_numpy(cos_np).to("cuda"), "sin_t": sleek.from_numpy(sin_np).to("cuda")}
        batches = [{bk: sleek.from_numpy(bv).to("cuda") for bk, bv in mb.items()} for mb in mbs_np]

        # 1. Full ag.Trainer CUDAGraph micro_steps=2 training run
        tr = ag.Trainer(
            loss_fn,
            params=params,
            batch_specs=batch_specs,
            static_inputs=static_in,
            lr=3e-2,
            weight_decay=0.01,
            max_grad_norm=1.0,
            warmup_steps=2,
            total_steps=10,
            min_lr=3e-3,
            micro_steps=k_steps,
            name=f"r66_gpu_ckpt_{use_ckpt}",
        )

        # 2. Poison-freed eager verification on real GPU memory (using cloned weights so training starts fresh)
        pers_e = {**{k: v.clone() for k, v in params.items()}, **static_in, **batches[0]}
        pr = tr.compiled.compile_gpu(pers_e, device="cuda", strict_ctx=True, poison_freed=True)
        pr.run_eager()
        sleek.cuda.synchronize()
        assert pr.poisoned_count > 0
        for wn, g in pr.grads().items():
            assert np.all(np.isfinite(g.cpu().numpy())), f"non-finite grad {wn} under poison_freed=True"
        l0 = tr.step(batches)
        sleek.cuda.synchronize()
        alloc0 = sleek.cuda.memory_stats()["allocations"]
        losses = [l0]
        for _ in range(9):
            losses.append(tr.step(batches))
        sleek.cuda.synchronize()
        alloc1 = sleek.cuda.memory_stats()["allocations"]
        assert alloc1 - alloc0 == 0, f"expected 0 loop allocs, got {alloc1 - alloc0}"
        assert losses[-1] < losses[0] * 0.5, f"expected loss drop: {losses[0]:.4f} -> {losses[-1]:.4f}"
        digests = {k: hashlib.sha256(v.cpu().numpy().tobytes()).hexdigest()[:16] for k, v in params.items()}
        return tr.summary()["slab_peak_bytes"], losses, digests

    slab_base, losses_base, dig_base = _run_mode(False)
    slab_ckpt, losses_ckpt, dig_ckpt = _run_mode(True)

    # Real GPU slab VRAM MUST drop by >50% vs already-packed uncheckpointed Sleek!
    assert slab_ckpt < slab_base * 0.50, f"expected >50% GPU slab savings: base={slab_base}, ckpt={slab_ckpt}"
    # Bit-exact 22/22 trained weight SHA-256 parity between checkpoint=True and checkpoint=False!
    assert dig_ckpt == dig_base, f"weight digest mismatch: {dig_ckpt} vs {dig_base}"
    assert np.allclose(losses_ckpt, losses_base, rtol=1e-6, atol=1e-6)
