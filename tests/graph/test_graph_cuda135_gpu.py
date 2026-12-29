# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Live RTX 5070 Ti CUDA 13.5 GPU integration tests for Verification (100% SLEEK_DSL_BLOCK=torch clean)."""

import dataclasses
import gc
import math

import numpy as np
import pytest

import sleek
import sleek.autograd as ag
import sleek.hosted as hosted
from sleek import arena, cuda
from sleek.dsl.attention import AttentionVariant
from sleek.graph import (
    ParameterizedGraph,
    build_decode_while_graph,
    build_while_graph,
    conditional_while_available,
)
from sleek.models import CausalLM, InferenceWorkspace, TransformerConfig, resolve_hf_model
from sleek.models.weights import Weights
from sleek.ptx import NativeKernel

pytestmark = pytest.mark.gpu

PTX_STEP = r"""
.version 8.0
.target sm_80
.address_size 64

// Increments cur_tok[0] by 1, appends to out[pos[0]], and increments pos[0].
.visible .entry toy_decode_step(
    .param .u64 p_cur_tok,
    .param .u64 p_pos,
    .param .u64 p_out
) {
    .reg .s32 %r<4>;
    .reg .u64 %rd<6>;

    ld.param.u64 %rd0, [p_cur_tok];
    ld.param.u64 %rd1, [p_pos];
    ld.param.u64 %rd2, [p_out];

    ld.global.s32 %r0, [%rd0];
    add.s32 %r0, %r0, 1;
    st.global.s32 [%rd0], %r0;

    ld.global.s32 %r1, [%rd1];
    mul.wide.s32 %rd3, %r1, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.s32 [%rd4], %r0;
    add.s32 %r1, %r1, 1;
    st.global.s32 [%rd1], %r1;
    ret;
}
"""


def test_child_graph_while_countdown_keep_alive_and_zero_nvcc():
    assert conditional_while_available(), f"expected conditional_nodes & child_graph_nodes: {cuda.graph_capabilities()}"
    k_step = NativeKernel(PTX_STEP, "toy_decode_step")
    cur_tok = sleek.zeros((1,), dtype=sleek.int32, device="cuda")
    pos = sleek.zeros((1,), dtype=sleek.int32, device="cuda")
    out = sleek.zeros((32,), dtype=sleek.int32, device="cuda")

    st = cuda.Stream()
    g_step = cuda.CUDAGraph()
    with cuda.graph(g_step, stream=st):
        k_step.launch((1, 1, 1), (1, 1, 1), [cur_tok, pos, out])

    runner = build_while_graph(g_step, stream=st)
    # Drop original CUDAGraph & force GC: BuiltGraph must retain child keep-alive refs!
    del g_step
    gc.collect()
    assert runner.built.kept >= 2

    # Launch the SAME BuiltGraph multiple times with different iteration counts!
    for n_steps in (1, 7, 4):
        cur_tok.fill_(10)
        pos.fill_(0)
        out.fill_(0)
        runner.run(n_steps, stream=st)
        st.synchronize()
        got = out.cpu().numpy()
        np.testing.assert_array_equal(got[:n_steps], np.arange(11, 11 + n_steps, dtype=np.int32))
        np.testing.assert_array_equal(got[n_steps:], np.zeros(32 - n_steps, dtype=np.int32))
        assert int(pos.cpu().numpy()[0]) == n_steps


def test_decode_while_eos_exact_stop_zero_overshoot_and_entry_eos():
    k_step = NativeKernel(PTX_STEP, "toy_decode_step")
    cur_tok = sleek.zeros((1,), dtype=sleek.int32, device="cuda")
    pos = sleek.zeros((1,), dtype=sleek.int32, device="cuda")
    out = sleek.zeros((32,), dtype=sleek.int32, device="cuda")

    st = cuda.Stream()
    g_step = cuda.CUDAGraph()
    with cuda.graph(g_step, stream=st):
        k_step.launch((1, 1, 1), (1, 1, 1), [cur_tok, pos, out])

    eos_runner = build_decode_while_graph(g_step, cur_tok=cur_tok, eos_ids=(15, 99), stream=st)

    # Case 1: Early EOS at step 5 (10 -> 11,12,13,14,15) with max_steps=20 -> MUST stop at exact 5, 0 overshoot!
    cur_tok.fill_(10)
    pos.fill_(0)
    out.fill_(0)
    produced = eos_runner.run(20, stream=st)
    assert produced == 5
    assert int(pos.cpu().numpy()[0]) == 5
    got = out.cpu().numpy()
    np.testing.assert_array_equal(got[:5], np.array([11, 12, 13, 14, 15], dtype=np.int32))
    np.testing.assert_array_equal(got[5:], np.zeros(27, dtype=np.int32))

    # Case 2: No EOS reached within max_steps=6 (20 -> 21..26) -> runs exact 6 steps
    cur_tok.fill_(20)
    pos.fill_(0)
    out.fill_(0)
    produced = eos_runner.run(6, stream=st)
    assert produced == 6
    np.testing.assert_array_equal(out.cpu().numpy()[:6], np.arange(21, 27, dtype=np.int32))

    # Case 3: cur_tok is ALREADY EOS (15) before loop -> entry guard executes 0 body steps!
    cur_tok.fill_(15)
    pos.fill_(0)
    out.fill_(0)
    produced = eos_runner.run(10, stream=st)
    assert produced == 0
    assert int(pos.cpu().numpy()[0]) == 0
    np.testing.assert_array_equal(out.cpu().numpy(), np.zeros(32, dtype=np.int32))


def _make_tiny_causal_lm(seed: int = 80) -> CausalLM:
    """Build a small 2-layer Llama-style CausalLM in an arena with zero HF disk dependency."""
    rng = np.random.default_rng(seed)
    cfg = TransformerConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=256,
        max_position_embeddings=128,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        bos_token_id=1,
        eos_token_id=2,
        head_dim=32,
    )
    lay = Weights.layout_for(cfg)
    ar = arena.Arena(lay, {"w": sleek.bfloat16}, device="cuda")
    views = ar.views("w")
    for name, t in views.items():
        if name == "lm_head.weight" and cfg.tie_word_embeddings:
            continue
        if "norm.weight" in name:
            arr = np.ones(tuple(t.shape), dtype=np.float32)
        else:
            scale = 0.1 if "embed_tokens" in name else 0.05
            arr = (rng.standard_normal(tuple(t.shape)) * scale).astype(np.float32)
        t.copy_(sleek.from_numpy(arr).to(sleek.bfloat16).to("cuda"))
    cuda.synchronize()
    return CausalLM(cfg, Weights(cfg, ar))


def test_causal_lm_while_eos_pdl_and_prefill_graph_parity():
    model = _make_tiny_causal_lm()
    ws = InferenceWorkspace.allocate(model.cfg, max_seq=64, max_prefill=32, n_splits=4, device="cuda")
    prompt = [5, 17, 42, 9, 3, 21]

    # 1. Verify prefill(use_graph=True) matches eager prefill bit-for-bit
    lg_eager = model.prefill(prompt, ws, use_tc=False, use_graph=False).view(sleek.uint16).cpu().numpy().copy()
    lg_graph = model.prefill(prompt, ws, use_tc=False, use_graph=True).view(sleek.uint16).cpu().numpy().copy()
    np.testing.assert_array_equal(lg_eager, lg_graph)

    # 2. Verify captured decode graph has PDL edges & rich explain()
    st = cuda.Stream()
    g_dec = model.capture_decode_graph(ws, st, use_fused=True, use_pdl=True)
    d_info = g_dec.to_dict()
    assert d_info["nodes"] == model.kernels_per_decode_token(use_fused=True)
    assert d_info["pdl_edges"] >= d_info["nodes"] - 1
    assert "pdl_edges=" in sleek.explain(g_dec)

    # 3. Verify 1-launch CUDA 13.5 WHILE matches eager AND k_replay polling identically (no EOS)
    tok_eager = model.generate(prompt, ws, max_new_tokens=16, use_graph=False, stop_on_eos=False)
    tok_poll = model.generate(prompt, ws, max_new_tokens=16, use_graph=True, use_while_graph=False, k_replay=4, stop_on_eos=False)
    tok_while = model.generate(prompt, ws, max_new_tokens=16, use_graph=True, use_while_graph=True, stop_on_eos=False)
    assert len(tok_while) == 16
    assert tok_eager == tok_poll == tok_while

    # 4. Set an early EOS id matching token #4 of the generated sequence -> WHILE must stop cleanly at len 5
    early_eos = tok_eager[4]
    model.generation_config = dataclasses.replace(model.generation_config, eos_token_ids=(early_eos,))
    tok_eos_eager = model.generate(prompt, ws, max_new_tokens=16, use_graph=False, stop_on_eos=True)
    tok_eos_while = model.generate(prompt, ws, max_new_tokens=16, use_graph=True, use_while_graph=True, stop_on_eos=True)
    assert tok_eos_while == tok_eos_eager
    assert tok_eos_while[-1] == early_eos
    assert len(tok_eos_while) <= 5


def test_smollm2_135m_while_eos_parity_if_cached():
    try:
        resolve_hf_model("HuggingFaceTB/SmolLM2-135M", local_files_only=True)
    except FileNotFoundError:
        pytest.skip("SmolLM2-135M not in local HF cache")
    model = CausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M", device="cuda", local_files_only=True)
    ws = InferenceWorkspace.allocate(model.cfg, max_seq=256, max_prefill=64, n_splits=8, device="cuda")
    prompt = [504, 3575, 282, 4649, 314, 216]
    tok_poll = model.generate(prompt, ws, max_new_tokens=24, use_graph=True, use_while_graph=False, k_replay=8, stop_on_eos=True)
    tok_while = model.generate(prompt, ws, max_new_tokens=24, use_graph=True, use_while_graph=True, stop_on_eos=True)
    assert tok_while == tok_poll
    assert len(tok_while) == 24


def test_trainer_memcpy_batch_and_single_graph_post_step_fn():
    rng = np.random.default_rng(801)
    M, K, N = 128, 128, 128
    w_np = (rng.standard_normal((N, K)) * 0.05).astype(np.float32)
    x_np = (rng.standard_normal((M, K)) * 0.2).astype(np.float32)
    y_np = (rng.standard_normal((M, N)) * 0.2).astype(np.float32)

    def loss_fn(x, target, w):
        diff = ag.linear(x, w) - target
        return ag.mean_all(diff * diff)

    # Compile a tiny zero-alloc post-step weight scale kernel (scales w by 0.999 after AdamW)
    from sleek.dsl import BF16, dims, f32, kernel

    R, C = dims(R=N, C=K)

    @kernel(name="r80_post_step_decay", inplace={"w_out": "w_in"})
    def k_post_prog(w_in: BF16[R, C]):
        return {"w_out": BF16(f32(w_in) * 0.999)}

    k_post = sleek.compile(k_post_prog, target="sm_120a")

    w_g1 = sleek.from_numpy(w_np).to(sleek.bfloat16).to("cuda")
    w_g2 = sleek.from_numpy(w_np).to(sleek.bfloat16).to("cuda")
    x_g = sleek.from_numpy(x_np).to(sleek.bfloat16).to("cuda")
    y_g = sleek.from_numpy(y_np).to(sleek.bfloat16).to("cuda")

    # Warm up compiled kernel handle outside CUDA Graph capture (CUDAGraph Law: no cold dlopen inside capture)
    k_post.prepare(w_in=w_g1, w_out=w_g1)

    # 1. Trainer with post_step_fn captured INSIDE the single CUDAGraph
    tr_fused = ag.Trainer(
        loss_fn,
        params={"w": w_g1},
        batch_specs={"x": ((M, K), "bfloat16"), "target": ((M, N), "bfloat16")},
        lr=1e-2,
        target="sm_120a",
        post_step_fn=lambda tr: k_post(w_in=tr.params["w"], w_out=tr.params["w"]),
    )
    # 2. Reference Trainer running post-step eagerly outside the graph
    tr_ref = ag.Trainer(
        loss_fn,
        params={"w": w_g2},
        batch_specs={"x": ((M, K), "bfloat16"), "target": ((M, N), "bfloat16")},
        lr=1e-2,
        target="sm_120a",
    )

    assert any(r.name == "post_step" for r in tr_fused.runner.train_graph.regions)
    for _ in range(3):
        l1 = tr_fused.step({"x": x_g, "target": y_g})
        l2 = tr_ref.step({"x": x_g, "target": y_g})
        k_post(w_in=tr_ref.params["w"], w_out=tr_ref.params["w"])
        cuda.synchronize()
        assert math.isclose(l1, l2, rel_tol=0.0, abs_tol=0.0)

    # Confirm CUDA 13.5 memcpy_batch was actually used for the 2-tensor GPU batch load!
    assert tr_fused._memcpy_batch_loads == 3
    np.testing.assert_array_equal(
        w_g1.view(sleek.uint16).cpu().numpy(),
        w_g2.view(sleek.uint16).cpu().numpy(),
    )


def test_parameterized_graph_hosted_kernel_and_triangle_attention_tier2():
    # 1. Tier-2 sleek.hosted.Kernel with SymInt scalar number args (rms_norm_bf16 + bf16_gemm)
    k_rms = hosted.kernel("rms_norm_bf16")
    k_gemm = hosted.kernel("bf16_gemm")

    def rms_linear(ctx, x, w_rms, w_proj):
        t_len, cols = x.shape[0], x.shape[1]
        out_dim = w_proj.shape[0]
        h = ctx.alloc((t_len, cols), sleek.bfloat16, name="normed")
        y = ctx.alloc((t_len, out_dim), sleek.bfloat16, name="y")
        ctx.call_kernel(k_rms, x=x, weight=w_rms, out=h, t_len=t_len, cols=cols, eps=1e-5)
        ctx.call_kernel(k_gemm, a=h, b=w_proj, c=y)
        return y

    pg_rl = ParameterizedGraph(rms_linear, memory_mode="liveness_arena", chunking="none", name="hosted_rms_gemm")
    M, K, N = 128, 128, 128
    for seed in (1, 2):
        rng = np.random.default_rng(seed)
        x = sleek.from_numpy((rng.standard_normal((M, K)) * 0.2).astype(np.float32)).to(sleek.bfloat16).to("cuda")
        wr = sleek.from_numpy(np.ones((K,), dtype=np.float32)).to(sleek.bfloat16).to("cuda")
        wp = sleek.from_numpy((rng.standard_normal((N, K)) * 0.2).astype(np.float32)).to(sleek.bfloat16).to("cuda")
        y_pg = pg_rl(x, wr, wp)
        h_ref = sleek.empty((M, K), dtype=sleek.bfloat16, device="cuda")
        y_ref = sleek.empty((M, N), dtype=sleek.bfloat16, device="cuda")
        k_rms(x=x, weight=wr, out=h_ref, t_len=M, cols=K, eps=1e-5)
        k_gemm(a=h_ref, b=wp, c=y_ref)
        cuda.synchronize()
        np.testing.assert_array_equal(y_pg.view(sleek.uint16).cpu().numpy(), y_ref.view(sleek.uint16).cpu().numpy())
    assert pg_rl.num_variants == 1

    # 2. Tier-2 CompiledAttention: 2-block zero-copy Triangle Attention (score_bias + key_mask + liveness_arena)
    var = AttentionVariant(
        name="r80_pg_tri_d64",
        head_dim=64,
        causal=False,
        batched=True,
        score_bias=True,
        key_mask=True,
    )
    fn_tri = sleek.compile(var, target="sm_120a")

    def two_block_tri(ctx, q, k, v, bias, mask):
        h = ctx.call_attention(fn_tri, q, k, v, score_bias=bias, key_mask=mask)
        out = ctx.call_attention(fn_tri, h, k, v, score_bias=bias, key_mask=mask)
        return out

    pg_tri = ParameterizedGraph(two_block_tri, memory_mode="liveness_arena", chunking="none", name="tri_2blk")
    BN, H, S, D = 8, 4, 128, 64
    for seed in (10, 20):
        rng = np.random.default_rng(seed)
        q = sleek.from_numpy((rng.standard_normal((BN, H, S, D)) * 0.25).astype(np.float32)).to(sleek.bfloat16).to("cuda")
        k = sleek.from_numpy((rng.standard_normal((BN, H, S, D)) * 0.25).astype(np.float32)).to(sleek.bfloat16).to("cuda")
        v = sleek.from_numpy((rng.standard_normal((BN, H, S, D)) * 0.25).astype(np.float32)).to(sleek.bfloat16).to("cuda")
        bias = sleek.from_numpy((rng.standard_normal((1, 1, H, S, S)) * 0.2).astype(np.float32)).to("cuda")
        mask_np = np.ones((BN, S), dtype=np.uint8)
        mask_np[:, 100:] = 0
        mask = sleek.from_numpy(mask_np).to("cuda")

        out_pg = pg_tri(q, k, v, bias, mask)
        h_ref = fn_tri(q, k, v, score_bias=bias, key_mask=mask)
        out_ref = fn_tri(h_ref, k, v, score_bias=bias, key_mask=mask)
        cuda.synchronize()
        np.testing.assert_array_equal(
            out_pg.view(sleek.uint16).cpu().numpy(),
            out_ref.view(sleek.uint16).cpu().numpy(),
        )
    assert pg_tri.num_variants == 1
    v_info = pg_tri.to_dict()["variants"][0]
    assert v_info["arena_packed_bytes"] > 0


def test_gc_drop_of_built_graph_and_native_kernel_during_capture_is_deferred():
    """Dropping a replayed BuiltGraph + NativeKernel mid-capture must defer cuModuleUnload/cuGraphExecDestroy."""
    k_tmp = NativeKernel(PTX_STEP, "toy_decode_step")
    cur_tok = sleek.zeros((1,), dtype=sleek.int32, device="cuda")
    pos = sleek.zeros((1,), dtype=sleek.int32, device="cuda")
    out = sleek.zeros((8,), dtype=sleek.int32, device="cuda")
    st = cuda.Stream()
    g_step = cuda.CUDAGraph()
    with cuda.graph(g_step, stream=st):
        k_tmp.launch((1, 1, 1), (1, 1, 1), [cur_tok, pos, out])
    runner = build_while_graph(g_step, stream=st)
    runner.run(2, stream=st)
    st.synchronize()

    k_live = NativeKernel(PTX_STEP, "toy_decode_step")
    g_outer = cuda.CUDAGraph()
    with cuda.graph(g_outer, stream=st):
        k_live.launch((1, 1, 1), (1, 1, 1), [cur_tok, pos, out])
        # Destroy replayed BuiltGraph + NativeKernel + child CUDAGraph mid-capture!
        del runner, g_step, k_tmp
        gc.collect()
    with cuda.stream(st):
        g_outer.replay()
    st.synchronize()
    assert int(pos.cpu().numpy()[0]) == 3


def test_while_graph_guards_legacy_memcpy_and_accepts_memcpy_batch():
    """Verify loud RuntimeError guard for legacy MEMCPY inside WHILE child graph while MEMCPY_BATCH passes."""
    a = sleek.from_numpy(np.arange(16, dtype=np.float32) + 3.0).to("cuda")
    b = sleek.zeros((16,), dtype=sleek.float32, device="cuda")
    st = cuda.Stream()

    # Legacy copy_() -> CU_GRAPH_NODE_TYPE_MEMCPY -> refused cleanly before cuGraphInstantiate!
    g_legacy = cuda.CUDAGraph()
    with cuda.graph(g_legacy, stream=st):
        b.copy_(a)
    with pytest.raises(RuntimeError, match="CU_GRAPH_NODE_TYPE_MEMCPY"):
        build_while_graph(g_legacy, stream=st)

    # CUDA 13.5 memcpy_batch -> CU_GRAPH_NODE_TYPE_MEMCPY_BATCH -> works cleanly inside WHILE!
    g_batch = cuda.CUDAGraph()
    with cuda.graph(g_batch, stream=st):
        cuda.memcpy_batch([b], [a], [64], stream=st)
    runner = build_while_graph(g_batch, stream=st)
    runner.run(3, stream=st)
    st.synchronize()
    np.testing.assert_array_equal(b.cpu().numpy(), a.cpu().numpy())
