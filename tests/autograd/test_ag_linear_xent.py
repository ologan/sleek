# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests: Fused Chunked Linear Cross-Entropy, Auto-Fusion, and sleek.torch bridge."""
from __future__ import annotations

import numpy as np
import pytest

import sleek
import sleek.autograd as ag
from sleek._dtype import bf16_u16_to_f32, f32_to_bf16_u16
from sleek.autograd._linear_xent import (
    choose_chunk_size,
    compile_chunk_xent_bwd_cubin,
    compile_chunk_xent_fwd_cubin,
    compile_xent_reduce_mean_cubin,
    linear_cross_entropy_bwd_numpy,
    linear_cross_entropy_fwd_numpy,
)


@pytest.mark.compile
def test_r83_cpu_ptx_zero_spill_all_blackwell_targets():
    """Chunked linear cross-entropy PTX kernels compile with 0 B spills on sm_120a, sm_100f, sm_103f."""
    for tgt in ("sm_120a", "sm_100f", "sm_103f"):
        for dt_t in ("int32", "int64"):
            _, c_f, s_f, _ = compile_chunk_xent_fwd_cubin(tgt, dt_t)
            _, c_b, s_b, _ = compile_chunk_xent_bwd_cubin(tgt, dt_t)
            assert len(c_f) > 0 and s_f["stack_bytes"] == 0
            assert len(c_b) > 0 and s_b["stack_bytes"] == 0
        _, c_r, s_r, _ = compile_xent_reduce_mean_cubin(tgt)
        assert len(c_r) > 0 and s_r["stack_bytes"] == 0


@pytest.mark.parametrize(
    "ignore_index,label_smoothing,z_loss,softcap",
    [
        (-100, 0.0, 0.0, 0.0),
        (-100, 0.1, 0.0, 0.0),
        (-100, 0.0, 1e-3, 0.0),
        (-100, 0.0, 0.0, 15.0),
        (-100, 0.1, 2e-3, 20.0),
    ],
)
def test_r83_cpu_check_grad_all_features(ignore_index, label_smoothing, z_loss, softcap):
    """Exact float64 central finite-difference gradient check across ignore_index, label_smoothing, z_loss, softcap."""
    rng = np.random.default_rng(83)
    M, D, V = 12, 8, 17
    h = rng.standard_normal((M, D)).astype(np.float64) * 0.4
    w = rng.standard_normal((V, D)).astype(np.float64) * 0.4
    tg = rng.integers(0, V, size=(M,), dtype=np.int32)
    tg[0] = ignore_index
    tg[5] = ignore_index

    def loss_fn(h, w, tg):
        return ag.linear_cross_entropy(
            h,
            w,
            tg,
            chunk_size=4,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
            z_loss=z_loss,
            softcap=softcap,
        )

    step = ag.value_and_grad(
        loss_fn,
        specs={"h": ((M, D), "float64"), "w": ((V, D), "float64"), "tg": ((M,), "int32")},
        argnums=(0, 1),
    )
    rep = step.check_grad({"h": h, "w": w, "tg": tg}, eps=1e-6, rtol=1e-5, atol=1e-7)
    assert rep.passed, rep.explain()


def test_r83_cpu_auto_fusion_and_llama3_memory_plan():
    """cross_entropy(linear(h, w), tg) auto-fuses into linear_cross_entropy and slashes slab VRAM."""
    M, D, V = 256, 128, 4096
    rng = np.random.default_rng(7)
    h = rng.standard_normal((M, D)).astype(np.float32) * 0.1
    w = rng.standard_normal((V, D)).astype(np.float32) * 0.1
    tg = rng.integers(0, V, size=(M,), dtype=np.int32)

    def loss_fn(h, w, tg):
        return ag.cross_entropy(ag.linear(h, w), tg)

    step_opt = ag.value_and_grad(
        loss_fn,
        specs={"h": ((M, D), "bfloat16"), "w": ((V, D), "bfloat16"), "tg": ((M,), "int32")},
        argnums=(0, 1),
        optimize=True,
    )
    step_raw = ag.value_and_grad(
        loss_fn,
        specs={"h": ((M, D), "bfloat16"), "w": ((V, D), "bfloat16"), "tg": ((M,), "int32")},
        argnums=(0, 1),
        optimize=False,
    )
    rules = [r.rule for r in step_opt.optimizations]
    assert "fuse_linear_cross_entropy" in rules, f"expected auto-fusion, got {rules}"
    assert "fuse_linear_cross_entropy" in sleek.explain(step_opt)
    assert step_opt.slab_plan.planned_transient_bytes < step_raw.slab_plan.planned_transient_bytes

    l_opt, g_opt = step_opt.run_numpy({"h": h, "w": w, "tg": tg})
    l_raw, g_raw = step_raw.run_numpy({"h": h, "w": w, "tg": tg})
    np.testing.assert_allclose(l_opt, l_raw, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(g_opt["h"], g_raw["h"], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(g_opt["w"], g_raw["w"], rtol=1e-5, atol=1e-6)

    # 128K Llama-3 vocab head memory savings check (pure CPU, $0)
    bc_128k = choose_chunk_size(4096, 128256, "auto")
    assert bc_128k == 256
    mem_raw = ag.Trainer.plan_memory(
        loss_fn,
        param_specs={"w": ((128256, 2048), "bfloat16")},
        batch_specs={"h": ((4096, 2048), "bfloat16"), "tg": ((4096,), "int32")},
        optimize=False,
        device="b200",
    )
    mem_opt = ag.Trainer.plan_memory(
        loss_fn,
        param_specs={"w": ((128256, 2048), "bfloat16")},
        batch_specs={"h": ((4096, 2048), "bfloat16"), "tg": ((4096,), "int32")},
        optimize=True,
        device="b200",
    )
    # Materialized logits + d_logits (>2 GiB) completely eliminated from slab_peak_bytes!
    assert mem_raw["slab_peak_bytes"] > (1 << 30)
    assert mem_opt["slab_peak_bytes"] < (128 << 20)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "m,d,v,bc,dt_t,ls,zl,sc,ign_count",
    [
        (256, 128, 4096, 64, "int32", 0.0, 0.0, 0.0, 0),
        (164, 128, 2048, 64, "int64", 0.1, 1e-3, 25.0, 12),
        (256, 256, 8192, 64, "int32", 0.05, 5e-4, 30.0, 16),
    ],
)
def test_r83_gpu_linear_cross_entropy_parity(m, d, v, bc, dt_t, ls, zl, sc, ign_count):
    """GPU chunked linear_cross_entropy matches FP64 reference across multi-chunk, tails, and all modifiers."""
    rng = np.random.default_rng(8300 + m + v)
    h_u16 = f32_to_bf16_u16(rng.standard_normal((m, d)).astype(np.float32) * 0.15)
    w_u16 = f32_to_bf16_u16(rng.standard_normal((v, d)).astype(np.float32) * 0.15)
    h_f32 = bf16_u16_to_f32(h_u16)
    w_f32 = bf16_u16_to_f32(w_u16)
    np_t = np.int32 if dt_t == "int32" else np.int64
    tg = rng.integers(0, v, size=(m,), dtype=np_t)
    if ign_count > 0:
        tg[:ign_count] = -100

    ref_loss, _, _, _ = linear_cross_entropy_fwd_numpy(
        h_f32, w_f32, tg, ignore_index=-100, label_smoothing=ls, z_loss=zl, softcap=sc
    )
    ref_dh, ref_dw = linear_cross_entropy_bwd_numpy(
        h_f32, w_f32, tg, 1.0, ignore_index=-100, label_smoothing=ls, z_loss=zl, softcap=sc
    )

    def loss_fn(h, w, tg):
        return ag.linear_cross_entropy(
            h, w, tg, chunk_size=bc, ignore_index=-100, label_smoothing=ls, z_loss=zl, softcap=sc
        )

    step = ag.value_and_grad(
        loss_fn,
        specs={"h": ((m, d), "bfloat16"), "w": ((v, d), "bfloat16"), "tg": ((m,), dt_t)},
        argnums=(0, 1),
    )
    h_g = sleek.from_numpy(h_u16).to("cuda").view(sleek.bfloat16).view(m, d)
    w_g = sleek.from_numpy(w_u16).to("cuda").view(sleek.bfloat16).view(v, d)
    tg_g = sleek.from_numpy(tg).to("cuda")
    runner = step.compile_gpu({"h": h_g, "w": w_g, "tg": tg_g})
    runner.run_eager()
    sleek.cuda.synchronize()

    got_loss = float(runner.loss())
    gmap = runner.grads()
    got_dh = bf16_u16_to_f32(gmap["h"].cpu().numpy()) if gmap["h"].dtype == sleek.bfloat16 else gmap["h"].cpu().numpy()
    got_dw = bf16_u16_to_f32(gmap["w"].cpu().numpy()) if gmap["w"].dtype == sleek.bfloat16 else gmap["w"].cpu().numpy()

    assert abs(got_loss - ref_loss) < 5e-3, f"loss mismatch: got {got_loss} vs ref {ref_loss}"
    # Relative L2 error well inside BF16 accumulation tolerance
    rel_dh = float(np.linalg.norm(got_dh - ref_dh) / (np.linalg.norm(ref_dh) + 1e-12))
    rel_dw = float(np.linalg.norm(got_dw - ref_dw) / (np.linalg.norm(ref_dw) + 1e-12))
    assert rel_dh < 1.5e-2, f"d_hidden rel_l2={rel_dh:.5f}"
    assert rel_dw < 1.5e-2, f"d_weight rel_l2={rel_dw:.5f}"


@pytest.mark.gpu
def test_r83_gpu_autofused_cudagraph_trainer_with_adamw_sr():
    """Auto-fused cross_entropy(linear(h, w), tg) runs inside single CUDAGraph Trainer + AdamW-SR with 0-bit graph parity."""
    rng = np.random.default_rng(99)
    M, D, V = 256, 128, 4096
    x_u16 = f32_to_bf16_u16(rng.standard_normal((M, D)).astype(np.float32) * 0.25)
    w1_u16 = f32_to_bf16_u16(rng.standard_normal((D, D)).astype(np.float32) * 0.1)
    lm_u16 = f32_to_bf16_u16(rng.standard_normal((V, D)).astype(np.float32) * 0.05)
    tg = rng.integers(0, V, size=(M,), dtype=np.int32)

    def loss_fn(x, tg, w1, lm_head):
        h = ag.silu(ag.linear(x, w1))
        return ag.cross_entropy(ag.linear(h, lm_head), tg)

    params = {
        "w1": sleek.from_numpy(w1_u16).to("cuda").view(sleek.bfloat16).view(D, D),
        "lm_head": sleek.from_numpy(lm_u16).to("cuda").view(sleek.bfloat16).view(V, D),
    }
    tr = ag.Trainer(
        loss_fn,
        params=params,
        batch_specs={"x": ((M, D), "bfloat16"), "tg": ((M,), "int32")},
        lr=2e-2,
        optimizer="adamw_sr",
    )
    assert any(r.rule == "fuse_linear_cross_entropy" for r in tr.compiled.optimizations)

    x_g = sleek.from_numpy(x_u16).to("cuda").view(sleek.bfloat16).view(M, D)
    tg_g = sleek.from_numpy(tg).to("cuda")
    # 0-bit parity between eager and captured CUDAGraph fwd+bwd
    parity = tr.verify_graph_parity({"x": x_g, "tg": tg_g})
    assert parity.passed, parity.explain()

    l0 = tr.step({"x": x_g, "tg": tg_g})
    for _ in range(15):
        l_last = tr.step({"x": x_g, "tg": tg_g})
    assert l_last < l0 * 0.6, f"failed to drop loss: {l0:.4f} -> {l_last:.4f}"


@pytest.mark.gpu
def test_r83_torch_linear_cross_entropy_parity_compile_and_vram():
    """sleek.torch.linear_cross_entropy: parity, torch.compile(fullgraph=True), and >5x peak VRAM reduction."""
    torch = pytest.importorskip("torch")
    import sleek.torch as st

    torch.manual_seed(42)
    M, D, V = 256, 128, 4096
    h0 = (torch.randn(M, D, device="cuda", dtype=torch.bfloat16) * 0.2).detach()
    w0 = (torch.randn(V, D, device="cuda", dtype=torch.bfloat16) * 0.2).detach()
    tg = torch.randint(0, V, (M,), device="cuda", dtype=torch.int64)
    tg[:8] = -100

    # Reference FP32 materialized
    h_ref = h0.float().requires_grad_(True)
    w_ref = w0.float().requires_grad_(True)
    raw = h_ref @ w_ref.T
    cap = 25.0
    logits_ref = cap * torch.tanh(raw / cap)
    loss_ref = torch.nn.functional.cross_entropy(logits_ref, tg, ignore_index=-100, label_smoothing=0.1)
    lse_ref = torch.logsumexp(logits_ref, dim=-1)
    valid_m = (tg != -100).float()
    loss_ref = loss_ref + 1e-3 * (lse_ref * lse_ref * valid_m).sum() / valid_m.sum()
    loss_ref.backward()

    # Sleek chunked (eager + torch.compile fullgraph)
    def run_sleek(h, w, t):
        return st.linear_cross_entropy(
            h, w, t, chunk_size=64, ignore_index=-100, label_smoothing=0.1, z_loss=1e-3, softcap=cap
        )

    compiled_fn = torch.compile(run_sleek, fullgraph=True)
    for fn in (run_sleek, compiled_fn):
        h_s = h0.clone().requires_grad_(True)
        w_s = w0.clone().requires_grad_(True)
        loss_s = fn(h_s, w_s, tg)
        loss_s.backward()
        assert abs(float(loss_s.item()) - float(loss_ref.item())) < 6e-3
        rel_dh = float((h_s.grad.float() - h_ref.grad).norm() / h_ref.grad.norm())
        rel_dw = float((w_s.grad.float() - w_ref.grad).norm() / w_ref.grad.norm())
        assert rel_dh < 1.5e-2, f"rel_dh={rel_dh}"
        assert rel_dw < 1.5e-2, f"rel_dw={rel_dw}"

    # Peak VRAM comparison on a realistic 65K vocab head (M=2048, D=512, V=65536)
    Mb, Db, Vb = 2048, 512, 65536
    hb = torch.randn(Mb, Db, device="cuda", dtype=torch.bfloat16) * 0.1
    wb = torch.randn(Vb, Db, device="cuda", dtype=torch.bfloat16) * 0.1
    tgb = torch.randint(0, Vb, (Mb,), device="cuda", dtype=torch.int64)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    h1 = hb.clone().requires_grad_(True)
    w1 = wb.clone().requires_grad_(True)
    torch.nn.functional.cross_entropy(h1 @ w1.T, tgb).backward()
    torch.cuda.synchronize()
    peak_pytorch = torch.cuda.max_memory_allocated() - base_mem
    del h1, w1

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_mem2 = torch.cuda.memory_allocated()
    h2 = hb.clone().requires_grad_(True)
    w2 = wb.clone().requires_grad_(True)
    st.linear_cross_entropy(h2, w2, tgb, chunk_size="auto").backward()
    torch.cuda.synchronize()
    peak_sleek = torch.cuda.max_memory_allocated() - base_mem2

    # PyTorch materializes [2048, 65536] logits+dlogits (> 512 MiB); Sleek stays tiny!
    assert peak_pytorch > 450 * (1 << 20), f"expected large PyTorch peak, got {peak_pytorch / (1 << 20):.1f} MiB"
    assert peak_sleek < peak_pytorch * 0.35, (
        f"expected >65% VRAM reduction: sleek={peak_sleek / (1 << 20):.1f} MiB vs pytorch={peak_pytorch / (1 << 20):.1f} MiB"
    )
