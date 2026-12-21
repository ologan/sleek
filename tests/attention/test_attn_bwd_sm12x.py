# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Clean-room sm_120a / sm_121a warp-MMA attention backward (v2/v3), GQA fold, CSE, and PyTorch bridge tests."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
from _helpers import bf16_cuda_to_f32, bf16_round_f32, has_cuda, has_torch, to_gpu_bf16

import sleek
from sleek.autograd._fast_norms import get_gqa_fold_dkv_kernel
from sleek.dsl._core.score_mod import (
    emit_cute_expr_pair,
    shared_score_subexprs,
    simplify_score_expr,
    tanh as sm_tanh,
    trace_score_mod,
)
from sleek.dsl.attention import AttentionVariant, document_block_mask, prefix_lm_block_mask
from sleek.remote.attn_bwd import (
    _bwd_fake_calls,
    _compile_stage_cpu,
    compile_attention_bwd_aot,
    preflight_attention_bwd,
)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a64 - b64) / max(np.linalg.norm(b64), 1e-12))


# --------------------------------------------------------------------------- 1. ScoreExpr simplify & joint CSE (CPU)
def test_r78_score_expr_simplify_and_joint_cse():
    sm = trace_score_mod(lambda s, q, k, h, hq: 50.0 * sm_tanh(s / 50.0) + 0.0)
    simp_fwd, rules_fwd = simplify_score_expr(sm)
    assert rules_fwd, "expected algebraic simplification rules to fire"
    diff = sm.diff_score()
    simp_diff, _ = simplify_score_expr(diff)
    shared = shared_score_subexprs(simp_fwd, simp_diff)
    assert shared, "expected tanh(score / 50.0) to be CSE-shared between forward and backward"

    lines, f_var, d_var, cse_shared = emit_cute_expr_pair(
        simp_fwd,
        simp_diff,
        {"score": "s", "q_pos": "q", "k_pos": "k", "head": "h", "h_q": "hq"},
    )
    joined = "\n".join(lines)
    assert joined.count("_tanh_approx(") == 1, f"expected single CSE-shared _tanh_approx, got:\n{joined}"
    assert f_var and d_var and cse_shared

    var = AttentionVariant(
        name="r78_cse_softcap",
        head_dim=64,
        causal=True,
        score_mod=lambda s, q, k, h, hq: 50.0 * sm_tanh(s / 50.0),
    )
    txt = sleek.explain(var)
    assert "simplified" in txt and "CSE shared: tanh(score * 0.02)" in txt

    for tgt, expected_calls in (("sm_120a", 1), ("sm_100f", 8)):
        src, _, _ = var.backward_module(target=tgt)
        # Joint CSE computes _tanh_approx once per score site (1 loop site on sm_120a; 8 unrolled lanes on sm_100f, vs 16 without CSE)
        body_calls = [ln for ln in src.splitlines() if "_tanh_approx(" in ln and not ln.strip().startswith("def ")]
        assert len(body_calls) == expected_calls, (
            f"{tgt}: expected {expected_calls} _tanh_approx call(s) in backward body, got {len(body_calls)}"
        )


# --------------------------------------------------------------------------- 2. sm_120a & sm_100f CPU preflight + racy control
@pytest.mark.compile
@pytest.mark.parametrize(
    "target,variant",
    [
        ("sm_120a", AttentionVariant(name="r78_sm120_d64_causal", head_dim=64, causal=True, batched=True)),
        (
            "sm_120a",
            AttentionVariant(
                name="r78_sm120_d128_cap_alibi_sink",
                head_dim=128,
                causal=True,
                batched=True,
                softcap=50.0,
                alibi=True,
                sink_logit=1.5,
            ),
        ),
        (
            "sm_120a",
            AttentionVariant(
                name="r78_sm120_d64_tri",
                head_dim=64,
                causal=False,
                batched=True,
                key_mask=True,
                score_bias=True,
                score_bias_grad=True,
            ),
        ),
        (
            "sm_100f",
            AttentionVariant(
                name="r78_sm100_d64_smod_cse",
                head_dim=64,
                causal=True,
                batched=True,
                score_mod=lambda s, q, k, h, hq: 50.0 * sm_tanh(s / 50.0),
            ),
        ),
    ],
)
def test_r78_bwd_cpu_preflight_zero_spill(target: str, variant: AttentionVariant):
    art = compile_attention_bwd_aot(variant, target=target)
    pf = preflight_attention_bwd(art, allow_spill=False)
    assert pf.ok, f"preflight failed for {variant.name} ({target}): {pf.errors}"
    for st_name, st_info in art.stages.items():
        assert st_info["stack_bytes"] == 0, f"{variant.name} {st_name} spilled {st_info['stack_bytes']} B"
        if st_name == "main_bwd":
            assert st_info["fence_lint"] == "pass", f"{variant.name} {st_name} fence_lint={st_info['fence_lint']}"
        else:
            assert st_info["fence_lint"] in ("pass", "vacuous"), f"{variant.name} {st_name} fence_lint={st_info['fence_lint']}"
    if target.startswith("sm_12"):
        assert art.q_block_size == 64 and art.kv_block_size == 64


@pytest.mark.compile
def test_r78_sm120_bwd_racy_control_fails_fence_lint():
    v = AttentionVariant(name="r78_sm120_racy_ctrl", head_dim=64, causal=True, batched=True)
    src, _, _ = v.backward_module(target="sm_120a")
    fake = _bwd_fake_calls(64, 1, nondet_dq=False, t_divisibility=1)["main_bwd"]
    src_racy = src.replace(
        "def make_kernel(*, info=None, allow_racy=False):",
        "def make_kernel(*, info=None, allow_racy=True):",
    )
    assert src_racy != src
    with tempfile.TemporaryDirectory() as td:
        rep = _compile_stage_cpu(
            "main_bwd",
            src_racy,
            c_prefix="r78_racy_ctrl",
            target="sm_120a",
            fake_call=fake,
            out_dir=Path(td),
            max_glibc=(2, 39),
        )
    assert rep["fence_lint"] == "fail", f"Expected unfenced control to fail fence_lint, got {rep['fence_lint']}"


@pytest.mark.compile
def test_r84_sm12x_attn_bwd_v3_preflight_zero_spill():
    from sleek.remote.attn_bwd import compile_attention_bwd_aot, preflight_attention_bwd

    for head_dim, causal, sb in ((64, False, True), (128, True, False)):
        v = AttentionVariant(
            head_dim=head_dim,
            causal=causal,
            batched=True,
            score_bias=sb,
            score_bias_grad=sb,
        )
        for nondet in (False, True):
            art = compile_attention_bwd_aot(v, target="sm_120a", nondet_dq=nondet)
            pf = preflight_attention_bwd(art, allow_spill=False)
            assert pf.ok, (head_dim, causal, nondet, pf.errors)
            for st_name, st in art.stages.items():
                assert st["stack_bytes"] == 0, (st_name, st)


# --------------------------------------------------------------------------- 4. Live Local Blackwell GPU Tests (Torch-Free)
@pytest.mark.gpu
def test_r78_sm120_bwd_live_oracle_and_determinism():
    if not has_cuda():
        pytest.skip("local Blackwell GPU unavailable")
    cap = sleek.cuda.get_device_capability()
    if cap[0] != 12:
        pytest.skip(f"sm_12x test skipped on SM{cap[0]}{cap[1]}")

    rng = np.random.default_rng(7802)

    # Case A: Causal GQA D=128 + softcap + ALiBi + sink + bit-exact determinism
    B, Hq, Hkv, T, D = 2, 8, 2, 192, 128
    q_np = (rng.standard_normal((B, Hq, T, D)) * 0.25).astype(np.float32)
    k_np = (rng.standard_normal((B, Hkv, T, D)) * 0.25).astype(np.float32)
    v_np = (rng.standard_normal((B, Hkv, T, D)) * 0.25).astype(np.float32)
    do_np = (rng.standard_normal((B, Hq, T, D)) * 0.25).astype(np.float32)

    var_a = AttentionVariant(
        name="r78_gpu_sm120_cap_alibi_sink",
        head_dim=D,
        causal=True,
        batched=True,
        softcap=30.0,
        alibi=True,
        sink_logit=1.0,
    )
    fn_a = sleek.compile(var_a, target="sm_120a")
    q_g, k_g, v_g, do_g = to_gpu_bf16(q_np), to_gpu_bf16(k_np), to_gpu_bf16(v_np), to_gpu_bf16(do_np)
    o_g, lse_g = fn_a(q_g, k_g, v_g, return_lse=True)
    dq1, dk1, dv1 = fn_a.backward(q_g, k_g, v_g, o_g, lse_g, do_g)
    dq2, dk2, dv2 = fn_a.backward(q_g, k_g, v_g, o_g, lse_g, do_g)
    sleek.cuda.synchronize()

    # 0-bit determinism across repeated backward calls
    for t1, t2 in ((dq1, dq2), (dk1, dk2), (dv1, dv2)):
        assert np.array_equal(t1.view(sleek.uint16).to("cpu").numpy(), t2.view(sleek.uint16).to("cpu").numpy())

    ref_dq, ref_dk, ref_dv, _ = var_a.backward_oracle(q_np, k_np, v_np, do_np)
    for got, ref in ((bf16_cuda_to_f32(dq1), ref_dq), (bf16_cuda_to_f32(dk1), ref_dk), (bf16_cuda_to_f32(dv1), ref_dv)):
        rel = float(np.linalg.norm(got - ref) / max(float(np.linalg.norm(ref)), 1e-8))
        assert rel < 1.5e-2, f"sm_120a bwd mismatch: {rel}"

    # Case B: Triangle Attention zero-copy score_bias + key_mask + fused FP32 dBias
    Bt, Ht, Tt, Dt = 4, 4, 128, 64
    qt = (rng.standard_normal((Bt, Ht, Tt, Dt)) * 0.25).astype(np.float32)
    kt = (rng.standard_normal((Bt, Ht, Tt, Dt)) * 0.25).astype(np.float32)
    vt = (rng.standard_normal((Bt, Ht, Tt, Dt)) * 0.25).astype(np.float32)
    dot = (rng.standard_normal((Bt, Ht, Tt, Dt)) * 0.25).astype(np.float32)
    sb = (rng.standard_normal((1, Ht, Tt, Tt)) * 0.2).astype(np.float32)
    km = np.ones((Bt, Tt), dtype=np.uint8)
    km[:, -19:] = 0

    var_b = AttentionVariant(
        name="r78_gpu_sm120_tri",
        head_dim=Dt,
        causal=False,
        batched=True,
        key_mask=True,
        score_bias=True,
        score_bias_grad=True,
    )
    fn_b = sleek.compile(var_b, target="sm_120a")
    qt_g, kt_g, vt_g, dot_g = to_gpu_bf16(qt), to_gpu_bf16(kt), to_gpu_bf16(vt), to_gpu_bf16(dot)
    sb_g = sleek.from_numpy(sb).to("cuda")
    km_g = sleek.from_numpy(km).to("cuda")
    ot_g, lset_g = fn_b(qt_g, kt_g, vt_g, score_bias=sb_g, key_mask=km_g, return_lse=True)
    dqt, dkt, dvt, dsb = fn_b.backward(
        qt_g, kt_g, vt_g, ot_g, lset_g, dot_g, score_bias=sb_g, key_mask=km_g, return_d_score_bias=True
    )
    sleek.cuda.synchronize()
    ref_dq, ref_dk, ref_dv, _, ref_dsb = var_b.backward_oracle(
        qt, kt, vt, dot, score_bias=sb, key_mask=km.astype(bool), return_d_score_bias=True
    )
    for got, ref in (
        (bf16_cuda_to_f32(dqt), ref_dq),
        (bf16_cuda_to_f32(dkt), ref_dk),
        (bf16_cuda_to_f32(dvt), ref_dv),
        (dsb.to("cpu").numpy(), ref_dsb),
    ):
        rel = float(np.linalg.norm(got - ref) / max(float(np.linalg.norm(ref)), 1e-8))
        assert rel < 1.5e-2, f"sm_120a triangle bwd mismatch: {rel}"

    # Case C: Prefix-LM BlockMask (unaligned prefix=48!) + mask_mod + custom score_mod + document_block_mask unaligned doc_id
    bm = prefix_lm_block_mask(48, 128, batch=1, heads=4, q_block_size=64, kv_block_size=64)
    var_c = AttentionVariant(
        name="r78_gpu_sm120_prefix_smod",
        head_dim=64,
        causal=False,
        batched=True,
        block_mask=True,
        mask_mod=lambda q, k, h, hq: (k < 48) | (k <= q),
        score_mod=lambda s, q, k, h, hq: 25.0 * sm_tanh(s / 25.0),
    )
    fn_c = sleek.compile(var_c, target="sm_120a")
    qc = (rng.standard_normal((1, 4, 128, 64)) * 0.25).astype(np.float32)
    kc = (rng.standard_normal((1, 4, 128, 64)) * 0.25).astype(np.float32)
    vc = (rng.standard_normal((1, 4, 128, 64)) * 0.25).astype(np.float32)
    doc = (rng.standard_normal((1, 4, 128, 64)) * 0.25).astype(np.float32)
    qc_g, kc_g, vc_g, doc_g = to_gpu_bf16(qc), to_gpu_bf16(kc), to_gpu_bf16(vc), to_gpu_bf16(doc)
    oc_g, lsec_g = fn_c(qc_g, kc_g, vc_g, block_mask=bm, return_lse=True)
    dqc, dkc, dvc = fn_c.backward(qc_g, kc_g, vc_g, oc_g, lsec_g, doc_g, block_mask=bm)
    sleek.cuda.synchronize()
    ref_dq, ref_dk, ref_dv, _ = var_c.backward_oracle(qc, kc, vc, doc, block_mask=bm)
    for got, ref in ((bf16_cuda_to_f32(dqc), ref_dq), (bf16_cuda_to_f32(dkc), ref_dk), (bf16_cuda_to_f32(dvc), ref_dv)):
        rel = float(np.linalg.norm(got - ref) / max(float(np.linalg.norm(ref)), 1e-8))
        assert rel < 1.5e-2, f"sm_120a block_mask bwd mismatch: {rel}"

    # Verify doc_id unaligned boundaries on sm_120a
    did = np.array([[0] * 37 + [1] * 54 + [2] * 37], dtype=np.int32)
    bm_doc = document_block_mask(doc_id=did, causal=True, q_block_size=64, kv_block_size=64)
    var_d = AttentionVariant(name="r78_gpu_sm120_doc", head_dim=64, causal=True, batched=True, block_mask=True, doc_mask=True)
    fn_d = sleek.compile(var_d, target="sm_120a")
    did_g = sleek.from_numpy(did).to("cuda")
    od_g, lsed_g = fn_d(qc_g, kc_g, vc_g, block_mask=bm_doc, doc_id=did_g, return_lse=True)
    dqd, dkd, dvd = fn_d.backward(qc_g, kc_g, vc_g, od_g, lsed_g, doc_g, block_mask=bm_doc, doc_id=did_g)
    sleek.cuda.synchronize()
    ref_dq, ref_dk, ref_dv, _ = var_d.backward_oracle(qc, kc, vc, doc, block_mask=bm_doc, doc_id=did)
    for got, ref in ((bf16_cuda_to_f32(dqd), ref_dq), (bf16_cuda_to_f32(dkd), ref_dk), (bf16_cuda_to_f32(dvd), ref_dv)):
        rel = float(np.linalg.norm(got - ref) / max(float(np.linalg.norm(ref)), 1e-8))
        assert rel < 1.5e-2, f"sm_120a doc_mask bwd mismatch: {rel}"


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_r84_gqa_fold_dkv_v4_gpu_parity():
    rng = np.random.default_rng(8420)
    b, hq, hkv, t, d = 2, 8, 2, 128, 128
    ratio = hq // hkv
    dk_hq = bf16_round_f32(rng.standard_normal((b, hq, t, d)).astype(np.float32))
    dv_hq = bf16_round_f32(rng.standard_normal((b, hq, t, d)).astype(np.float32))
    dk_ref = dk_hq.astype(np.float64).reshape(b, hkv, ratio, t, d).sum(axis=2)
    dv_ref = dv_hq.astype(np.float64).reshape(b, hkv, ratio, t, d).sum(axis=2)

    dk_in = sleek.from_numpy(dk_hq).to(sleek.bfloat16).to("cuda")
    dv_in = sleek.from_numpy(dv_hq).to(sleek.bfloat16).to("cuda")
    dk_out = sleek.empty((b, hkv, t, d), dtype=sleek.bfloat16, device="cuda")
    dv_out = sleek.empty((b, hkv, t, d), dtype=sleek.bfloat16, device="cuda")

    nk = get_gqa_fold_dkv_kernel(None, False)
    td4 = (t * d) // 4
    nk.launch(
        ((td4 + 255) // 256, b * hkv, 1),
        (256, 1, 1),
        [
            ("u64", int(dk_in.data_ptr())),
            ("u64", int(dv_in.data_ptr())),
            ("u64", int(dk_out.data_ptr())),
            ("u64", int(dv_out.data_ptr())),
            ("u32", td4),
            ("u32", ratio),
        ],
    )
    sleek.cuda.synchronize()
    assert _rel_l2(dk_out.cpu().to(sleek.float32).numpy(), dk_ref) < 8e-3
    assert _rel_l2(dv_out.cpu().to(sleek.float32).numpy(), dv_ref) < 8e-3


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_r84_sm12x_gqa_bwd_v3_parity_and_determinism():
    rng = np.random.default_rng(8430)
    b, hq, hkv, t, d = 2, 8, 2, 256, 128
    q_np = bf16_round_f32(rng.standard_normal((b, hq, t, d)).astype(np.float32) * 0.3)
    k_np = bf16_round_f32(rng.standard_normal((b, hkv, t, d)).astype(np.float32) * 0.3)
    v_np = bf16_round_f32(rng.standard_normal((b, hkv, t, d)).astype(np.float32) * 0.3)
    do_np = bf16_round_f32(rng.standard_normal((b, hq, t, d)).astype(np.float32) * 0.3)

    # Exact float64 causal GQA oracle
    scale = 1.0 / np.sqrt(float(d))
    k_rep = np.repeat(k_np.astype(np.float64), hq // hkv, axis=1)
    v_rep = np.repeat(v_np.astype(np.float64), hq // hkv, axis=1)
    q64 = q_np.astype(np.float64)
    do64 = do_np.astype(np.float64)
    scores = np.einsum("bhid,bhjd->bhij", q64, k_rep) * scale
    mask = np.triu(np.ones((t, t), dtype=bool), k=1)
    scores = np.where(mask[None, None, :, :], -1e30, scores)
    p = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    p /= np.sum(p, axis=-1, keepdims=True)
    o_ref = np.einsum("bhij,bhjd->bhid", p, v_rep)
    dv_rep = np.einsum("bhij,bhid->bhjd", p, do64)
    dp = np.einsum("bhid,bhjd->bhij", do64, v_rep)
    delta = np.sum(do64 * o_ref, axis=-1, keepdims=True)
    ds = p * (dp - delta)
    dq_ref = np.einsum("bhij,bhjd->bhid", ds, k_rep) * scale
    dk_rep = np.einsum("bhij,bhid->bhjd", ds, q64) * scale
    dk_ref = dk_rep.reshape(b, hkv, hq // hkv, t, d).sum(axis=2)
    dv_ref = dv_rep.reshape(b, hkv, hq // hkv, t, d).sum(axis=2)

    q_g = sleek.from_numpy(q_np).to(sleek.bfloat16).to("cuda")
    k_g = sleek.from_numpy(k_np).to(sleek.bfloat16).to("cuda")
    v_g = sleek.from_numpy(v_np).to(sleek.bfloat16).to("cuda")
    do_g = sleek.from_numpy(do_np).to(sleek.bfloat16).to("cuda")

    ca = sleek.compile(AttentionVariant(head_dim=d, causal=True, batched=True))
    o_g, lse_g = ca(q_g, k_g, v_g, return_lse=True)
    dq1, dk1, dv1 = ca.backward(q_g, k_g, v_g, o_g, lse_g, do_g, nondet_dq=False)
    dq2, dk2, dv2 = ca.backward(q_g, k_g, v_g, o_g, lse_g, do_g, nondet_dq=False)
    sleek.cuda.synchronize()

    assert _rel_l2(o_g.cpu().to(sleek.float32).numpy(), o_ref) < 8e-3
    assert _rel_l2(dq1.cpu().to(sleek.float32).numpy(), dq_ref) < 1.5e-2
    assert _rel_l2(dk1.cpu().to(sleek.float32).numpy(), dk_ref) < 1.5e-2
    assert _rel_l2(dv1.cpu().to(sleek.float32).numpy(), dv_ref) < 1.5e-2
    # Bit-exact deterministic replay
    assert np.array_equal(dq1.view(sleek.uint16).cpu().numpy(), dq2.view(sleek.uint16).cpu().numpy())
    assert np.array_equal(dk1.view(sleek.uint16).cpu().numpy(), dk2.view(sleek.uint16).cpu().numpy())
    assert np.array_equal(dv1.view(sleek.uint16).cpu().numpy(), dv2.view(sleek.uint16).cpu().numpy())


# --------------------------------------------------------------------------- 5. Optional PyTorch Bridge GPU Tests
@pytest.mark.gpu
def test_r78_torch_sm120_attention_fused_ops_and_wrap_kernel():
    if not (has_torch() and has_cuda()):
        pytest.skip("CUDA PyTorch unavailable or blocked by SLEEK_DSL_BLOCK=torch")
    import torch
    import torch.nn.functional as F

    import sleek.torch as st
    from sleek.dsl import BF16, dims, dt, f32, kernel, round_to

    dev = torch.device("cuda")
    torch.manual_seed(7805)

    # 1. Local attention fwd+bwd (causal GQA + Triangle dBias)
    q = torch.randn((2, 8, 128, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn((2, 2, 128, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn((2, 2, 128, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    do = torch.randn((2, 8, 128, 64), device=dev, dtype=torch.bfloat16)
    o = st.attention(q, k, v, causal=True)
    o.backward(do)
    assert q.grad is not None and torch.isfinite(q.grad).all()

    # 2. Fused ops + double-softmax refusal + torch.compile(fullgraph=True)
    M, D_n, V = 128, 256, 512
    x = torch.randn((M, D_n), device=dev, dtype=torch.bfloat16, requires_grad=True)
    r = torch.randn((M, D_n), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w = torch.ones((D_n,), device=dev, dtype=torch.float32, requires_grad=True)
    g = torch.randn((M, D_n), device=dev, dtype=torch.bfloat16, requires_grad=True)
    u = torch.randn((M, D_n), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w_lm = torch.randn((V, D_n), device=dev, dtype=torch.bfloat16, requires_grad=True)
    tgts = torch.randint(0, V, (M,), device=dev, dtype=torch.int64)

    with pytest.raises(ValueError, match="raw unnormalized logits"):
        st.cross_entropy(torch.softmax(x @ w_lm.T, dim=-1), tgts)

    @torch.compile(fullgraph=True)
    def fused_block(x_, r_, w_, g_, u_, w_lm_, t_):
        y_, h_ = st.add_rms_norm(x_, r_, w_, eps=1e-5)
        y2_ = st.rms_norm(h_, w_, eps=1e-5)
        act_ = st.swiglu(g_, u_)
        return st.cross_entropy((y_ + y2_ + act_) @ w_lm_.T, t_)

    loss = fused_block(x, r, w, g, u, w_lm, tgts)
    loss.backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (x, r, w, g, u, w_lm))

    # 3. Differentiable wrap_kernel (@kernel backward + callable backward) inside torch.compile(fullgraph=True)
    Mk, Nk = dims(M=128, N=256)

    @kernel(name="r78_test_sq_fwd")
    def sq_fwd(x: BF16[Mk, Nk]):
        xf = f32(x)
        return {"y": BF16(round_to(xf * xf * 0.5, dt.bf16))}

    @kernel(name="r78_test_sq_bwd")
    def sq_bwd(x: BF16[Mk, Nk], dy: BF16[Mk, Nk]):
        return {"dx": BF16(round_to(f32(x) * f32(dy), dt.bf16))}

    sq_k = st.wrap_kernel(sq_fwd, outputs=("y",), backward=sq_bwd, op_name="sleek::r78_test_sq_k")
    sq_fn = st.wrap_kernel(
        sq_fwd,
        outputs=("y",),
        backward=lambda saved, grads: {"x": (saved["x"].float() * grads["y"].float()).to(saved["x"].dtype)},
        op_name="sleek::r78_test_sq_fn",
    )

    @torch.compile(fullgraph=True)
    def compiled_wrap(z):
        return sq_k(z).sum() + sq_fn(z).sum()

    z = torch.randn((128, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    compiled_wrap(z).backward()
    rel = (z.grad.float() - 2.0 * z.detach().float()).norm() / (2.0 * z.detach().float()).norm()
    assert rel.item() < 1e-2
    assert F.cross_entropy(torch.randn((4, 8), device=dev), torch.zeros(4, dtype=torch.long, device=dev)) >= 0
