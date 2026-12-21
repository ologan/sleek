# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests: cached norm/xent forward stats, fused add_rms_norm, and dead-save pruning."""
from __future__ import annotations

import numpy as np
import pytest

import sleek
import sleek.autograd as ag


def _to_gpu(arr: np.ndarray, dt_name: str):
    t = sleek.from_numpy(np.ascontiguousarray(arr))
    if dt_name == "bfloat16":
        t = t.to(sleek.bfloat16)
    elif dt_name == "int32":
        t = t.to(sleek.int32)
    return t.to("cuda")


def _from_gpu_f32(t) -> np.ndarray:
    c = t.cpu()
    if str(c.dtype.name) == "bfloat16":
        from sleek._dtype import bf16_u16_to_f32

        return bf16_u16_to_f32(c.numpy())
    return c.numpy().astype(np.float32, copy=False)


# --------------------------------------------------------------------------- Pure-CPU tests
def test_add_rms_norm_check_grad_all_output_modes():
    rng = np.random.default_rng(7001)
    m, d = 16, 32
    x = rng.standard_normal((m, d)).astype(np.float32) * 0.5
    res = rng.standard_normal((m, d)).astype(np.float32) * 0.5
    w = (1.0 + 0.1 * rng.standard_normal((d,))).astype(np.float32)
    ty = rng.standard_normal((m, d)).astype(np.float32) * 0.5
    th = rng.standard_normal((m, d)).astype(np.float32) * 0.5

    # Mode 1: both y and h contribute to loss
    def fn_both(x, res, w, ty, th):
        y, h = ag.add_rms_norm(x, res, w, eps=1e-5)
        return ag.mse_loss(y, ty) + ag.mse_loss(h, th)

    step1 = ag.value_and_grad(
        fn_both,
        specs={
            "x": ((m, d), "float32"),
            "res": ((m, d), "float32"),
            "w": ((d,), "float32"),
            "ty": ((m, d), "float32"),
            "th": ((m, d), "float32"),
        },
        argnums=(0, 1, 2),
        name="r70_add_rms_both",
    )
    rep1 = step1.check_grad({"x": x, "res": res, "w": w, "ty": ty, "th": th}, eps=1e-4, rtol=1e-3, atol=1e-5)
    assert rep1.passed, rep1.explain()

    # Mode 2: only y contributes to loss
    def fn_yonly(x, res, w, ty):
        y, _h = ag.add_rms_norm(x, res, w, eps=1e-5)
        return ag.mse_loss(y, ty)

    step2 = ag.value_and_grad(
        fn_yonly,
        specs={"x": ((m, d), "float32"), "res": ((m, d), "float32"), "w": ((d,), "float32"), "ty": ((m, d), "float32")},
        argnums=(0, 1, 2),
        name="r70_add_rms_yonly",
    )
    rep2 = step2.check_grad({"x": x, "res": res, "w": w, "ty": ty}, eps=1e-4, rtol=1e-3, atol=1e-5)
    assert rep2.passed, rep2.explain()

    # Mode 3: only h contributes to loss (dw must be zero, dx == dres == dh)
    def fn_honly(x, res, w, th):
        _y, h = ag.add_rms_norm(x, res, w, eps=1e-5)
        return ag.mse_loss(h, th)

    step3 = ag.value_and_grad(
        fn_honly,
        specs={"x": ((m, d), "float32"), "res": ((m, d), "float32"), "w": ((d,), "float32"), "th": ((m, d), "float32")},
        argnums=(0, 1, 2),
        name="r70_add_rms_honly",
    )
    rep3 = step3.check_grad({"x": x, "res": res, "w": w, "th": th}, eps=1e-4, rtol=1e-3, atol=1e-5)
    assert rep3.passed, rep3.explain()


def test_dead_save_pruning_rope_and_linear():
    m, d = 16, 32

    def rope_fn(x, w, cos, sin, target):
        q = ag.linear(x, w)
        qr = ag.rope(q, cos, sin)
        return ag.mse_loss(qr, target)

    step = ag.value_and_grad(
        rope_fn,
        specs={
            "x": ((m, d), "float32"),
            "w": ((d, d), "float32"),
            "cos": ((m, d // 2), "float32"),
            "sin": ((m, d // 2), "float32"),
            "target": ((m, d), "float32"),
        },
        argnums=(1,),  # only w differentiated; cos/sin fixed -> rope must NOT save q!
        name="r70_rope_prune",
    )
    rope_blocks = [b for b in step.step_graph.blocks if b.kind == "rope"]
    assert len(rope_blocks) == 1
    assert rope_blocks[0].saved == ("cos", "sin"), f"expected rope x pruned from saved, got {rope_blocks[0].saved}"

    # Linear with x non-wrt (only w differentiated): linear must NOT save w for dx!
    lin_blocks = [b for b in step.step_graph.blocks if b.kind == "linear"]
    assert len(lin_blocks) == 1
    assert "w" not in lin_blocks[0].saved, f"expected unused w pruned from linear saved, got {lin_blocks[0].saved}"

    rng = np.random.default_rng(7002)
    cos_np, sin_np = ag.rope_cos_sin(m, d)
    rep = step.check_grad(
        {
            "x": rng.standard_normal((m, d)).astype(np.float32) * 0.5,
            "w": rng.standard_normal((d, d)).astype(np.float32) * 0.2,
            "cos": cos_np,
            "sin": sin_np,
            "target": rng.standard_normal((m, d)).astype(np.float32) * 0.5,
        },
        eps=1e-4,
        rtol=1e-3,
        atol=1e-5,
    )
    assert rep.passed, rep.explain()


def test_checkpoint_add_rms_norm_cpu_parity():
    rng = np.random.default_rng(7003)
    m, d = 16, 32
    inputs = {
        "x": rng.standard_normal((m, d)).astype(np.float32) * 0.4,
        "w0": (1.0 + 0.1 * rng.standard_normal((d,))).astype(np.float32),
        "p0": rng.standard_normal((d, d)).astype(np.float32) * 0.2,
        "w1": (1.0 + 0.1 * rng.standard_normal((d,))).astype(np.float32),
        "p1": rng.standard_normal((d, d)).astype(np.float32) * 0.2,
        "t": rng.standard_normal((m, d)).astype(np.float32) * 0.4,
    }
    specs = {k: (v.shape, "float32") for k, v in inputs.items()}

    def make_fn(use_ckpt: bool):
        def _layer(h, w, p):
            sub = ag.silu(ag.linear(h, p))
            y, h_next = ag.add_rms_norm(sub, h, w, eps=1e-5)
            return y + h_next

        def fn(x, w0, p0, w1, p1, t):
            h = ag.checkpoint(_layer, x, w0, p0, name="l0") if use_ckpt else _layer(x, w0, p0)
            h = ag.checkpoint(_layer, h, w1, p1, name="l1") if use_ckpt else _layer(h, w1, p1)
            return ag.mse_loss(h, t)

        return fn

    s_base = ag.value_and_grad(make_fn(False), specs=specs, argnums=(1, 2, 3, 4), name="r70_base")
    s_ckpt = ag.value_and_grad(make_fn(True), specs=specs, argnums=(1, 2, 3, 4), name="r70_ckpt")
    l_base, g_base = s_base.run_numpy(inputs, strict_ctx=True)
    l_ckpt, g_ckpt = s_ckpt.run_numpy(inputs, strict_ctx=True)
    assert np.allclose(l_base, l_ckpt, rtol=1e-6, atol=1e-7)
    for k in g_base:
        assert np.allclose(g_base[k], g_ckpt[k], rtol=1e-5, atol=1e-6), f"mismatch on {k}"


# --------------------------------------------------------------------------- GPU tests
@pytest.mark.gpu
def test_gpu_saved_stats_rmsnorm_layernorm_xent_and_add_rmsnorm():
    rng = np.random.default_rng(7010)
    m, d, v = 128, 256, 384
    x = rng.standard_normal((m, d)).astype(np.float32) * 0.4
    res = rng.standard_normal((m, d)).astype(np.float32) * 0.4
    w = (1.0 + 0.1 * rng.standard_normal((d,))).astype(np.float32)
    b = (0.05 * rng.standard_normal((d,))).astype(np.float32)
    w_head = (rng.standard_normal((v, d)) / np.sqrt(d)).astype(np.float32)
    targets = rng.integers(0, v, size=(m,), dtype=np.int32)

    def make_model(use_ckpt: bool):
        def block(x_in, r_in, w_in, b_in):
            y, h = ag.add_rms_norm(x_in, r_in, w_in, eps=1e-5)
            z = ag.layer_norm(y, w_in, b_in, eps=1e-5)
            return ag.rms_norm(z + h, w_in, eps=1e-5)

        def loss_fn(x_in, r_in, w_in, b_in, wh, tg):
            out = ag.checkpoint(block, x_in, r_in, w_in, b_in, name="blk") if use_ckpt else block(x_in, r_in, w_in, b_in)
            logits = ag.linear(out, wh)
            return ag.cross_entropy(logits, tg)

        return loss_fn

    specs = {
        "x_in": ((m, d), "bfloat16"),
        "r_in": ((m, d), "bfloat16"),
        "w_in": ((d,), "float32"),
        "b_in": ((d,), "float32"),
        "wh": ((v, d), "bfloat16"),
        "tg": ((m,), "int32"),
    }
    cpu_in = {"x_in": x, "r_in": res, "w_in": w, "b_in": b, "wh": w_head, "tg": targets}

    for use_ckpt in (False, True):
        step = ag.value_and_grad(make_model(use_ckpt), specs=specs, argnums=(0, 1, 2, 3, 4), name=f"r70_gpu_ck{int(use_ckpt)}", optimize=False)
        cpu_loss, cpu_grads = step.run_numpy(cpu_in, strict_ctx=True)
        gpu_in = {k: _to_gpu(cpu_in[k], specs[k][1]) for k in specs}
        runner = step.compile_gpu(persistent=gpu_in, strict_ctx=True, poison_freed=True)

        # Confirm cached-stat kernels were selected (and cross_entropy backward is zero-reduction map!)
        k_keys = list(runner.compiled_kernels.keys())
        assert any(k[0] == "xent_bwd_lse" for k in k_keys), f"missing saved-lse xent bwd kernel: {k_keys}"
        assert any(k[0] == "add_rmsnorm_fwd" and k[-1] is True for k in k_keys), f"missing saved-rstd add_rmsnorm: {k_keys}"
        assert any(k[0] == "ln_fwd" and k[-1] is True for k in k_keys), f"missing saved-stats layernorm fwd: {k_keys}"
        if not use_ckpt:
            assert any(k[0] == "rmsnorm_fwd" and k[-1] is True for k in k_keys), f"missing saved-rstd rmsnorm fwd: {k_keys}"
        else:
            # Trailing rms_norm in checkpoint is dead-pruned from recompute -> cleanly uses recomputing bwd fallback
            assert any(k[0] == "rmsnorm_dx" and k[-1] is False for k in k_keys), f"expected dead-pruned rmsnorm fallback: {k_keys}"

        parity = runner.verify_graph_parity(strict=True)
        assert parity.passed, parity.explain()

        g_loss = float(_from_gpu_f32(runner.ctx[step.loss_name]).reshape(-1)[0])
        assert np.allclose(g_loss, cpu_loss, rtol=2e-2, atol=2e-2), f"loss mismatch: {g_loss} vs {cpu_loss}"
        for wn in ("x_in", "r_in", "w_in", "b_in", "wh"):
            g_arr = _from_gpu_f32(runner.ctx[f"d_{wn}"])
            assert np.allclose(g_arr, cpu_grads[wn], rtol=3e-2, atol=3e-2), (
                f"ckpt={use_ckpt} grad mismatch on {wn}: max_abs={np.max(np.abs(g_arr - cpu_grads[wn])):.3e}"
            )


import os  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from _helpers import has_cuda, to_gpu_bf16  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def test_r78_autograd_static_fusion_cpu_and_gradcheck():
    M, D, F = 8, 12, 24
    rng = np.random.default_rng(7801)

    def model_loss(x, r, w_n, w_g, w_u, w_d, target):
        _dead = ag.relu(x)  # dead pure op -> DCE
        h = x + r
        xn = ag.rms_norm(h, w_n, eps=1e-5)  # fuses with h=x+r -> add_rms_norm while preserving skip h
        g = ag.linear(xn, w_g)
        u = ag.linear(xn, w_u)
        act = ag.silu(g) * u  # fuses -> swiglu
        scaled = ag.scale(ag.scale(act, 0.5), 2.0)  # folds -> scale(1.0)
        out = h + ag.linear(scaled, w_d)
        return ag.mse_loss(out, target)

    specs = {
        "x": ((M, D), "float32"),
        "r": ((M, D), "float32"),
        "w_n": ((D,), "float32"),
        "w_g": ((F, D), "float32"),
        "w_u": ((F, D), "float32"),
        "w_d": ((D, F), "float32"),
        "target": ((M, D), "float32"),
    }
    step_opt = ag.value_and_grad(model_loss, specs=specs, argnums=(0, 1, 2, 3, 4, 5), optimize=True)
    step_raw = ag.value_and_grad(model_loss, specs=specs, argnums=(0, 1, 2, 3, 4, 5), optimize=False)

    rules = {rec.rule for rec in step_opt.optimizations}
    assert {"fuse_add_rms_norm", "fuse_swiglu", "fold_scale_scale", "dce_unused_op"}.issubset(rules), rules
    assert len(step_raw.optimizations) == 0
    assert step_opt.slab_plan.total_bytes < step_raw.slab_plan.total_bytes

    ex_txt = sleek.explain(step_opt)
    assert "optimizations:" in ex_txt and "fuse_add_rms_norm" in ex_txt and "fuse_swiglu" in ex_txt

    feed = {
        "x": rng.standard_normal((M, D)).astype(np.float32) * 0.3,
        "r": rng.standard_normal((M, D)).astype(np.float32) * 0.3,
        "w_n": (1.0 + 0.1 * rng.standard_normal((D,))).astype(np.float32),
        "w_g": rng.standard_normal((F, D)).astype(np.float32) * 0.2,
        "w_u": rng.standard_normal((F, D)).astype(np.float32) * 0.2,
        "w_d": rng.standard_normal((D, F)).astype(np.float32) * 0.2,
        "target": rng.standard_normal((M, D)).astype(np.float32) * 0.3,
    }
    lo, go = step_opt.run_numpy(feed)
    lr, gr = step_raw.run_numpy(feed)
    assert abs(lo - lr) < 1e-6
    for k in go:
        np.testing.assert_allclose(go[k], gr[k], rtol=1e-5, atol=1e-6)

    gc = step_opt.check_grad(feed, eps=1e-4, rtol=1e-3, atol=1e-5, max_samples_per_param=16)
    assert gc.passed, gc.explain()


def test_r78_autograd_fusion_respects_region_boundaries():
    def fn(x, r, w):
        with ag.region("r1", recompute=True):
            h = x + r
        with ag.region("r2", recompute=False):
            y = ag.rms_norm(h, w)
        return ag.mean_all(y)

    step = ag.value_and_grad(
        fn,
        specs={"x": ((8, 8), "float32"), "r": ((8, 8), "float32"), "w": ((8,), "float32")},
        argnums=(0, 1, 2),
        optimize=True,
    )
    assert all(rec.rule != "fuse_add_rms_norm" for rec in step.optimizations)


def test_r78_showcase08_transformer_cpu():
    env = dict(os.environ)
    env["SLEEK_DSL_BLOCK"] = "torch"
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "showcases" / "08-static-autograd-blackwell" / "run.py"),
            "--mode",
            "transformer",
            "--backend",
            "cpu",
            "--steps",
            "3",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert "fuse_add_rms_norm" in proc.stdout and "fuse_swiglu" in proc.stdout
    assert "3 Transformer steps" in proc.stdout


@pytest.mark.gpu
def test_r78_autograd_transformer_gpu_fusion_and_graph_parity():
    if not has_cuda():
        pytest.skip("local Blackwell GPU unavailable")
    rng = np.random.default_rng(7804)
    B, T, Hq, Hkv, Dh, Dff = 2, 128, 4, 2, 64, 256
    Dm = Hq * Dh

    def block_loss(wn1, wq, wk, wv, wo, wn2, wg, wu, wd, x, r, targets):
        h1 = x + r
        n1 = ag.rms_norm(h1, wn1)
        q = ag.transpose(ag.reshape(ag.linear(n1, wq), (B, T, Hq, Dh)), 1, 2)
        k = ag.transpose(ag.reshape(ag.linear(n1, wk), (B, T, Hkv, Dh)), 1, 2)
        v = ag.transpose(ag.reshape(ag.linear(n1, wv), (B, T, Hkv, Dh)), 1, 2)
        ao = ag.reshape(ag.transpose(ag.attention(q, k, v, causal=True), 1, 2), (B * T, Dm))
        h2 = h1 + ag.linear(ao, wo)
        n2 = ag.rms_norm(h2, wn2)
        mlp = ag.linear(ag.silu(ag.linear(n2, wg)) * ag.linear(n2, wu), wd)
        return ag.cross_entropy(h2 + mlp, targets)

    init_np = {
        "wn1": (np.ones((Dm,), dtype=np.float32), "float32"),
        "wq": (rng.standard_normal((Dm, Dm)).astype(np.float32) * 0.05, "bfloat16"),
        "wk": (rng.standard_normal((Hkv * Dh, Dm)).astype(np.float32) * 0.05, "bfloat16"),
        "wv": (rng.standard_normal((Hkv * Dh, Dm)).astype(np.float32) * 0.05, "bfloat16"),
        "wo": (rng.standard_normal((Dm, Dm)).astype(np.float32) * 0.05, "bfloat16"),
        "wn2": (np.ones((Dm,), dtype=np.float32), "float32"),
        "wg": (rng.standard_normal((Dff, Dm)).astype(np.float32) * 0.05, "bfloat16"),
        "wu": (rng.standard_normal((Dff, Dm)).astype(np.float32) * 0.05, "bfloat16"),
        "wd": (rng.standard_normal((Dm, Dff)).astype(np.float32) * 0.05, "bfloat16"),
    }
    batch_specs = {"x": ((B * T, Dm), "bfloat16"), "r": ((B * T, Dm), "bfloat16"), "targets": ((B * T,), "int32")}
    batch = {
        "x": rng.standard_normal((B * T, Dm)).astype(np.float32) * 0.2,
        "r": rng.standard_normal((B * T, Dm)).astype(np.float32) * 0.2,
        "targets": rng.integers(0, Dm, size=(B * T,), dtype=np.int32),
    }

    def _make_p():
        return {
            k: (sleek.from_numpy(arr).to("cuda") if dt == "float32" else to_gpu_bf16(arr))
            for k, (arr, dt) in init_np.items()
        }

    tr_opt = ag.Trainer(block_loss, params=_make_p(), batch_specs=batch_specs, lr=1e-3, optimize=True, poison_freed=True)
    tr_raw = ag.Trainer(block_loss, params=_make_p(), batch_specs=batch_specs, lr=1e-3, optimize=False, poison_freed=True)
    assert tr_opt.compiled.slab_plan.total_bytes < tr_raw.compiled.slab_plan.total_bytes

    l_opt = tr_opt.step(batch)
    l_raw = tr_raw.step(batch)
    assert abs(l_opt - l_raw) < 1e-2

    parity = tr_opt.verify_graph_parity(batch)
    assert parity.passed and parity.max_abs_diff == 0.0
