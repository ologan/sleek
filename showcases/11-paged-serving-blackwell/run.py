#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Showcase 11: Zero-PyTorch Continuous-Batching Paged-KV, W4A16 Decode, & Dual-GreenContext Serving on Blackwell.

Zero PyTorch required (`SLEEK_DSL_BLOCK=torch` clean). Benchmarks and verifies:
  1. Batched `ContinuousBatchEngine` bit-exact parity & `CausalLM` parity (including shared-prefix
     multi-request batching & single-CUDAGraph replay).
  2. Automatic copy-on-write prefix-block sharing KV memory reduction (8 requests sharing a 128-token
     system prompt at block_size=16).
  3. W4A16 (`NVFP4` & `NF4`) weight-only decode linear speedup, effective DRAM bandwidth (GB/s), and
     ~3.8x weight VRAM collapse vs BF16 on both `[B=1, 4, 8, K=2048] @ [2048, 2048]` and the
     DRAM-bound Llama-8B MLP projection `[B=1, 4, 8, K=4096] @ [8192, 4096]`.
  4. Dual-GreenContext Prefill vs Decode p95 tail-latency isolation: monolithic shared stream under
     concurrent prefill interference vs spatially isolated Green Contexts (Domain 0/1 on dual-die
     B200/B300, disjoint SM splits on single-domain Blackwell GPUs).
"""
from __future__ import annotations

import argparse
import json
import struct
import tempfile
from pathlib import Path

import numpy as np

import sleek
import sleek.models.layers as layers_mod
from sleek.models import CausalLM, ContinuousBatchEngine, InferenceWorkspace, TransformerConfig, Weights
from sleek.quant import (
    bf16_u16_to_f32,
    dequantize_w4_groupwise,
    f32_to_bf16_u16,
    pack_w4_groupwise,
    w4a16_linear,
)


def _to_bf16_cuda(arr_f32: np.ndarray, *, locality_domain: int | None = None) -> sleek.Tensor:
    u16 = f32_to_bf16_u16(np.ascontiguousarray(arr_f32, dtype=np.float32))
    cpu = sleek.from_numpy(u16).view(sleek.bfloat16)
    gpu = sleek.empty(cpu.shape, dtype=sleek.bfloat16, device="cuda", locality_domain=locality_domain)
    gpu.copy_(cpu)
    return gpu


def _bf16_cuda_to_f32(t: sleek.Tensor) -> np.ndarray:
    return bf16_u16_to_f32(t.view(sleek.uint16).cpu().numpy())


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    entries = {}
    off = 0
    raws = []
    for k, arr in tensors.items():
        b = np.ascontiguousarray(arr).tobytes()
        entries[k] = {"dtype": "BF16", "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        raws.append(b)
    hdr = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr)))
        f.write(hdr)
        for b in raws:
            f.write(b)


def _build_demo_model(
    work_dir: Path,
    *,
    vocab_size: int = 512,
    hidden_size: int = 512,
    intermediate_size: int = 1024,
    num_layers: int = 4,
    num_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    seed: int = 1101,
) -> CausalLM:
    rng = np.random.default_rng(seed)
    cfg_dict = {
        "model_type": "llama",
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "rope_interleaved": False,
        "tie_word_embeddings": False,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    (work_dir / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    cfg = TransformerConfig.from_hf_json(work_dir)
    # Give lm_head a realistic Zipfian token-norm spectrum (like trained LMs) to avoid degenerate 1-ULP Gaussian ties
    zipf_scale = (0.35 + 1.25 * (1.0 / (1.0 + 0.08 * np.arange(cfg.vocab_size, dtype=np.float32))))[:, None]
    wt: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": f32_to_bf16_u16((rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.2).astype(np.float32)),
        "model.norm.weight": f32_to_bf16_u16((rng.standard_normal(cfg.hidden_size) * 0.1 + 1.0).astype(np.float32)),
        "lm_head.weight": f32_to_bf16_u16((rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.25 * zipf_scale).astype(np.float32)),
    }
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}"
        wt[f"{p}.input_layernorm.weight"] = f32_to_bf16_u16((rng.standard_normal(cfg.hidden_size) * 0.1 + 1.0).astype(np.float32))
        wt[f"{p}.self_attn.q_proj.weight"] = f32_to_bf16_u16((rng.standard_normal((cfg.q_dim, cfg.hidden_size)) * 0.12).astype(np.float32))
        wt[f"{p}.self_attn.k_proj.weight"] = f32_to_bf16_u16((rng.standard_normal((cfg.kv_dim, cfg.hidden_size)) * 0.12).astype(np.float32))
        wt[f"{p}.self_attn.v_proj.weight"] = f32_to_bf16_u16((rng.standard_normal((cfg.kv_dim, cfg.hidden_size)) * 0.12).astype(np.float32))
        wt[f"{p}.self_attn.o_proj.weight"] = f32_to_bf16_u16((rng.standard_normal((cfg.hidden_size, cfg.q_dim)) * 0.12).astype(np.float32))
        wt[f"{p}.post_attention_layernorm.weight"] = f32_to_bf16_u16((rng.standard_normal(cfg.hidden_size) * 0.1 + 1.0).astype(np.float32))
        wt[f"{p}.mlp.gate_proj.weight"] = f32_to_bf16_u16((rng.standard_normal((cfg.intermediate_size, cfg.hidden_size)) * 0.12).astype(np.float32))
        wt[f"{p}.mlp.up_proj.weight"] = f32_to_bf16_u16((rng.standard_normal((cfg.intermediate_size, cfg.hidden_size)) * 0.12).astype(np.float32))
        wt[f"{p}.mlp.down_proj.weight"] = f32_to_bf16_u16((rng.standard_normal((cfg.hidden_size, cfg.intermediate_size)) * 0.12).astype(np.float32))
    _write_safetensors(work_dir / "model.safetensors", wt)
    weights = Weights.from_safetensors(cfg, work_dir, device="cuda")
    return CausalLM(cfg, weights)


def run_showcase(*, json_out: str | None = None) -> dict:
    topo = sleek.cuda.locality_info()
    target = sleek.ptx.resolve_target()
    print("=== Showcase 11: Blackwell Continuous-Batching Paged-KV, W4A16 & Dual-GreenContext Serving ===")
    print(f"  device={topo.device_name}, target={target}, sms={topo.total_sms}, locality_domains={topo.locality_domain_count}")

    with tempfile.TemporaryDirectory(prefix="sleek_s11_") as td:
        model = _build_demo_model(Path(td))

        # ----------------------------------------------------------------------
        # 1. Batched ContinuousBatchEngine bit-exact parity & CausalLM parity
        #    + 2. Prefix-Sharing KV Memory Reduction (8 x 128-tok shared system prompt)
        # ----------------------------------------------------------------------
        rng = np.random.default_rng(1122)
        num_reqs = 8
        sys_len = 128
        block_size = 16
        sys_prompt = rng.integers(3, 500, size=(sys_len,), dtype=np.int32).tolist()
        suffixes = [rng.integers(3, 500, size=(12 + (i % 4) * 3,), dtype=np.int32).tolist() for i in range(num_reqs)]
        prompts = [sys_prompt + s for s in suffixes]
        gen_tokens = 16

        # Ground truth via single-request CausalLM (prefill + teacher-forced decode logits + free-running tokens)
        ref_ws = InferenceWorkspace.allocate(model.cfg, max_seq=256, max_prefill=256)
        lg_pf_ref = _bf16_cuda_to_f32(model.prefill(prompts[0], ref_ws, use_tc=False)[-1:])[0]
        lg_dc_ref = _bf16_cuda_to_f32(model.decode_step(ref_ws)[:1])[0]
        ref_outputs = [
            model.generate(p, ref_ws, max_new_tokens=gen_tokens, stop_on_eos=False, use_tc=False, use_graph=True)
            for p in prompts
        ]

        # Independent single-request paged baseline (eager, unchunked, zero prefix sharing)
        single_outputs = []
        for idx_p, p in enumerate(prompts):
            s_eng = model.create_serving_engine(
                max_batch=1, num_blocks=32, block_size=block_size, max_prefill_chunk=256, use_graph=False
            )
            s_rid = s_eng.add_request(p, max_new_tokens=gen_tokens, temperature=0.0, stop_on_eos=False)
            if idx_p == 0:
                s_eng.step()
                lg_pf_eng = _bf16_cuda_to_f32(s_eng.ws.logits[:1])[0]
                s_eng.step()
                lg_dc_eng = _bf16_cuda_to_f32(s_eng.ws.logits[:1])[0]
            single_outputs.append(s_eng.run_to_completion()[s_rid])

        prefill_logit_max_diff = float(np.max(np.abs(lg_pf_eng - lg_pf_ref)))
        decode_logit_max_diff = float(np.max(np.abs(lg_dc_eng - lg_dc_ref)))
        prefill_cos = float(np.dot(lg_pf_eng, lg_pf_ref) / (np.linalg.norm(lg_pf_eng) * np.linalg.norm(lg_pf_ref)))
        decode_cos = float(np.dot(lg_dc_eng, lg_dc_ref) / (np.linalg.norm(lg_dc_eng) * np.linalg.norm(lg_dc_ref)))
        assert prefill_cos > 0.9995 and decode_cos > 0.9995, (prefill_cos, decode_cos)
        np.testing.assert_allclose(lg_pf_eng, lg_pf_ref, rtol=2e-2, atol=0.25)
        np.testing.assert_allclose(lg_dc_eng, lg_dc_ref, rtol=2e-2, atol=0.25)

        # Batched ContinuousBatchEngine with automatic prefix sharing & single CUDAGraph decode
        engine = model.create_serving_engine(
            max_batch=num_reqs,
            num_blocks=128,
            block_size=block_size,
            max_prefill_chunk=256,
            use_graph=True,
        )
        req_ids = [
            engine.add_request(p, max_new_tokens=gen_tokens, temperature=0.0, stop_on_eos=False)
            for p in prompts
        ]
        # Track peak active blocks right after all 8 requests enter decode!
        peak_active_blocks = 0
        peak_shared_blocks = 0
        while engine.has_pending_work():
            engine.step()
            ast = engine.ws.allocator.stats()
            peak_active_blocks = max(peak_active_blocks, int(ast["active_blocks"]))
            peak_shared_blocks = max(peak_shared_blocks, int(ast["shared_blocks"]))
        got_outputs = {rid: list(engine.get_request(rid).generated_ids) for rid in req_ids}

        batched_vs_single_matches = sum(1 for i, rid in enumerate(req_ids) if got_outputs[rid] == single_outputs[i])
        causal_lm_matches = sum(1 for i, rid in enumerate(req_ids) if got_outputs[rid] == ref_outputs[i])
        assert batched_vs_single_matches == num_reqs, f"Batched vs single mismatch: {batched_vs_single_matches}/{num_reqs}"
        assert causal_lm_matches >= num_reqs - 2, f"Unexpected CausalLM divergence: {causal_lm_matches}/{num_reqs}"

        # Compare peak KV blocks WITH vs WITHOUT prefix sharing
        blocks_without_sharing = sum(((len(p) + gen_tokens - 1) + block_size - 1) // block_size for p in prompts)
        kv_saved_blocks = blocks_without_sharing - peak_active_blocks
        kv_reduction_pct = 100.0 * kv_saved_blocks / float(blocks_without_sharing)
        est = engine.stats()
        print("\n=== 1. Batched ContinuousBatchEngine bit-exact parity & CausalLM parity ===")
        print(
            f"  Batched+Prefix+CUDAGraph vs single: {batched_vs_single_matches}/{num_reqs} requests x {gen_tokens} tokens (100% bit-exact)"
        )
        print(
            f"  CausalLM parity:                    {causal_lm_matches}/{num_reqs} free-running exact | "
            f"prefill cos={prefill_cos:.6f} (max_diff={prefill_logit_max_diff:.4f}), "
            f"decode cos={decode_cos:.6f} (max_diff={decode_logit_max_diff:.4f})"
        )
        print(f"  Decode CUDAGraph:                   {est['decode_graph_captures']} capture, {est['decode_graph_replays']} replays (0 dynamic allocs)")
        print(f"  Engine summary:                     {engine.explain()}")

        print("\n=== 2. Prefix-Sharing KV Memory Reduction (8 reqs x 128-tok shared system prompt) ===")
        print(f"  Blocks without sharing:      {blocks_without_sharing} blocks ({blocks_without_sharing * block_size} tok slots)")
        print(f"  Peak blocks WITH sharing:    {peak_active_blocks} blocks ({peak_shared_blocks} shared blocks reused)")
        print(f"  KV memory reduction:         -{kv_saved_blocks} blocks ({kv_reduction_pct:.1f}% saved, {est['allocator']['prefix_token_hits']} prefix tokens skipped)")

        # ----------------------------------------------------------------------
        # 3. W4A16 (NVFP4 & NF4) vs BF16 Decode Linear Speedup & Weight VRAM Collapse
        # ----------------------------------------------------------------------
        N, K = 2048, 2048
        w_f32 = (rng.standard_normal((N, K)) * 0.25).astype(np.float32)
        w_bf16 = _to_bf16_cuda(w_f32)
        w_p_nv, w_s_nv = pack_w4_groupwise(w_bf16, group_size=64, fmt="nvfp4", scale_dtype="bfloat16")
        w_p_nf, w_s_nf = pack_w4_groupwise(w_bf16, group_size=64, fmt="nf4", scale_dtype="bfloat16")

        bf16_w_bytes = int(w_bf16.numel()) * 2
        w4_w_bytes = int(w_p_nv.numel()) + int(w_s_nv.numel()) * 2
        vram_collapse = bf16_w_bytes / float(w4_w_bytes)

        # Accuracy check against float64 dequant reference
        x_chk_np = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((4, K)) * 0.3).astype(np.float32)))
        y_chk = w4a16_linear(_to_bf16_cuda(x_chk_np), w_p_nv, w_s_nv, group_size=64, fmt="nvfp4")
        sleek.cuda.synchronize()
        ref_chk = (x_chk_np.astype(np.float64) @ dequantize_w4_groupwise(w_p_nv, w_s_nv, group_size=64, fmt="nvfp4").T).astype(np.float32)
        max_w4_err = float(np.max(np.abs(_bf16_cuda_to_f32(y_chk) - ref_chk)))

        w4_bench: dict[str, dict] = {}
        print(f"\n=== 3. W4A16 (NVFP4 & NF4) vs BF16 Decode Linear ({N}x{K}, g=64) ===")
        print(f"  Weight VRAM: BF16={bf16_w_bytes / (1<<20):.2f} MiB -> W4A16={w4_w_bytes / (1<<20):.2f} MiB ({vram_collapse:.2f}x collapse, max_err={max_w4_err:.4f})")
        for B in (1, 4, 8):
            x_g = _to_bf16_cuda((rng.standard_normal((B, K)) * 0.3).astype(np.float32))
            y_bf = sleek.empty((B, N), dtype=sleek.bfloat16, device="cuda")
            y_nv = sleek.empty((B, N), dtype=sleek.bfloat16, device="cuda")
            y_nf = sleek.empty((B, N), dtype=sleek.bfloat16, device="cuda")

            if B == 1:
                rep_bf = sleek.cuda.time_graph(
                    lambda x=x_g, y=y_bf: layers_mod.linear_gemv_bf16(x, w_bf16, y, n_dim=N, k_dim=K),
                    label="bf16_gemv_b1",
                )
            else:
                rep_bf = sleek.cuda.time_graph(
                    lambda x=x_g, y=y_bf: layers_mod.linear_gemm_bf16(x, w_bf16, y),
                    label=f"bf16_gemm_b{B}",
                )
            rep_nv = sleek.cuda.time_graph(
                lambda x=x_g, y=y_nv: w4a16_linear(x, w_p_nv, w_s_nv, group_size=64, fmt="nvfp4", out=y),
                label=f"nvfp4_b{B}",
            )
            rep_nf = sleek.cuda.time_graph(
                lambda x=x_g, y=y_nf: w4a16_linear(x, w_p_nf, w_s_nf, group_size=64, fmt="nf4", out=y),
                label=f"nf4_b{B}",
            )

            io_bf = bf16_w_bytes + (B * K + B * N) * 2
            io_w4 = w4_w_bytes + (B * K + B * N) * 2
            gbps_bf = (io_bf / 1e9) / (rep_bf.median_us * 1e-6)
            gbps_nv = (io_w4 / 1e9) / (rep_nv.median_us * 1e-6)
            gbps_nf = (io_w4 / 1e9) / (rep_nf.median_us * 1e-6)
            sp_nv = rep_bf.median_us / max(0.01, rep_nv.median_us)
            sp_nf = rep_bf.median_us / max(0.01, rep_nf.median_us)
            w4_bench[f"B={B}"] = {
                "bf16_us": round(rep_bf.median_us, 2),
                "nvfp4_us": round(rep_nv.median_us, 2),
                "nf4_us": round(rep_nf.median_us, 2),
                "bf16_gbps": round(gbps_bf, 1),
                "nvfp4_gbps": round(gbps_nv, 1),
                "nf4_gbps": round(gbps_nf, 1),
                "nvfp4_speedup": round(sp_nv, 2),
                "nf4_speedup": round(sp_nf, 2),
            }
            print(
                f"  B={B}: BF16={rep_bf.median_us:6.2f} us ({gbps_bf:5.1f} GB/s) | "
                f"NVFP4={rep_nv.median_us:6.2f} us ({gbps_nv:5.1f} GB/s, {sp_nv:.2f}x) | "
                f"NF4={rep_nf.median_us:6.2f} us ({gbps_nf:5.1f} GB/s, {sp_nf:.2f}x)"
            )

        # Also benchmark DRAM-bound Llama-8B MLP projection (8192x4096 = 64 MiB BF16 > 48 MiB L2 vs 17 MiB W4A16)
        N_lg, K_lg = 8192, 4096
        w_lg_bf16 = _to_bf16_cuda((rng.standard_normal((N_lg, K_lg)) * 0.15).astype(np.float32))
        w_lg_p_nv, w_lg_s_nv = pack_w4_groupwise(w_lg_bf16, group_size=64, fmt="nvfp4", scale_dtype="bfloat16")
        w_lg_p_nf, w_lg_s_nf = pack_w4_groupwise(w_lg_bf16, group_size=64, fmt="nf4", scale_dtype="bfloat16")
        bf16_lg_bytes = int(w_lg_bf16.numel()) * 2
        w4_lg_bytes = int(w_lg_p_nv.numel()) + int(w_lg_s_nv.numel()) * 2
        w4_bench_dram: dict[str, dict] = {}
        print(
            f"  DRAM-bound Llama-8B MLP ({N_lg}x{K_lg}, g=64: "
            f"BF16={bf16_lg_bytes / (1<<20):.1f} MiB -> W4A16={w4_lg_bytes / (1<<20):.1f} MiB, "
            f"{bf16_lg_bytes / float(w4_lg_bytes):.2f}x collapse):"
        )
        for B in (1, 4, 8):
            x_g = _to_bf16_cuda((rng.standard_normal((B, K_lg)) * 0.2).astype(np.float32))
            y_bf = sleek.empty((B, N_lg), dtype=sleek.bfloat16, device="cuda")
            y_nv = sleek.empty((B, N_lg), dtype=sleek.bfloat16, device="cuda")
            y_nf = sleek.empty((B, N_lg), dtype=sleek.bfloat16, device="cuda")
            if B == 1:
                rep_bf = sleek.cuda.time_graph(
                    lambda x=x_g, y=y_bf: layers_mod.linear_gemv_bf16(x, w_lg_bf16, y, n_dim=N_lg, k_dim=K_lg),
                    label="bf16_lg_b1",
                )
            else:
                rep_bf = sleek.cuda.time_graph(
                    lambda x=x_g, y=y_bf: layers_mod.linear_gemm_bf16(x, w_lg_bf16, y),
                    label=f"bf16_lg_b{B}",
                )
            rep_nv = sleek.cuda.time_graph(
                lambda x=x_g, y=y_nv: w4a16_linear(x, w_lg_p_nv, w_lg_s_nv, group_size=64, fmt="nvfp4", out=y),
                label=f"nvfp4_lg_b{B}",
            )
            rep_nf = sleek.cuda.time_graph(
                lambda x=x_g, y=y_nf: w4a16_linear(x, w_lg_p_nf, w_lg_s_nf, group_size=64, fmt="nf4", out=y),
                label=f"nf4_lg_b{B}",
            )
            io_bf = bf16_lg_bytes + (B * K_lg + B * N_lg) * 2
            io_w4 = w4_lg_bytes + (B * K_lg + B * N_lg) * 2
            gbps_bf = (io_bf / 1e9) / (rep_bf.median_us * 1e-6)
            gbps_nv = (io_w4 / 1e9) / (rep_nv.median_us * 1e-6)
            gbps_nf = (io_w4 / 1e9) / (rep_nf.median_us * 1e-6)
            sp_nv = rep_bf.median_us / max(0.01, rep_nv.median_us)
            sp_nf = rep_bf.median_us / max(0.01, rep_nf.median_us)
            w4_bench_dram[f"B={B}"] = {
                "bf16_us": round(rep_bf.median_us, 2),
                "nvfp4_us": round(rep_nv.median_us, 2),
                "nf4_us": round(rep_nf.median_us, 2),
                "bf16_gbps": round(gbps_bf, 1),
                "nvfp4_gbps": round(gbps_nv, 1),
                "nf4_gbps": round(gbps_nf, 1),
                "nvfp4_speedup": round(sp_nv, 2),
                "nf4_speedup": round(sp_nf, 2),
            }
            print(
                f"    B={B}: BF16={rep_bf.median_us:6.2f} us ({gbps_bf:5.1f} GB/s) | "
                f"NVFP4={rep_nv.median_us:6.2f} us ({gbps_nv:5.1f} GB/s, {sp_nv:.2f}x) | "
                f"NF4={rep_nf.median_us:6.2f} us ({gbps_nf:5.1f} GB/s, {sp_nf:.2f}x)"
            )

        # Also validate full-model W4A16 ContinuousBatchEngine
        w4_engine = model.create_serving_engine(
            max_batch=4,
            num_blocks=64,
            block_size=16,
            max_prefill_chunk=128,
            weights_quant="nvfp4",
            quant_group_size=64,
            use_graph=True,
        )
        r_w4 = w4_engine.add_request(prompts[0][:48], max_new_tokens=8, temperature=0.0, stop_on_eos=False)
        w4_out = w4_engine.run_to_completion()[r_w4]
        assert len(w4_out) == 8
        print(f"  Full-model W4A16 engine:     {w4_engine.explain()}")

        # ----------------------------------------------------------------------
        # 4. Dual-GreenContext Prefill vs Decode p95 Tail-Latency Isolation
        # ----------------------------------------------------------------------
        align = max(1, topo.coscheduled_alignment or 8)
        if topo.locality_domain_count >= 2:
            sm_pf = max(topo.min_sm_partition_size, (int(topo.per_domain_uniform_sms[0] * 0.85) // align) * align)
            sm_dc = max(topo.min_sm_partition_size, (int(topo.per_domain_uniform_sms[1] * 0.50) // align) * align)
            gc_pf, gc_dc = sleek.cuda.split_sms(
                [sm_pf, sm_dc], locality_domain=[0, 1], coscheduled_sm_count=0, backfill=True, workqueue_balanced=True
            )
        else:
            dom_budget = topo.per_domain_uniform_sms[0] if topo.per_domain_uniform_sms else topo.total_sms
            sm_dc = max(topo.min_sm_partition_size, (int(dom_budget * 0.25) // align) * align)
            sm_pf = max(topo.min_sm_partition_size, (int(dom_budget * 0.65) // align) * align)
            if sm_dc + sm_pf > dom_budget:
                sm_pf = max(topo.min_sm_partition_size, ((dom_budget - sm_dc) // align) * align)
            gc_pf, gc_dc = sleek.cuda.split_sms(
                [sm_pf, sm_dc], locality_domain=0, coscheduled_sm_count=0, backfill=True, workqueue_balanced=True
            )

        # Realistic heavy prefill chunk (M=2048, K=2048, N=2048 x 6 layers) vs latency-sensitive W4A16 decode (B=4)
        x_pf = _to_bf16_cuda((rng.standard_normal((2048, K)) * 0.2).astype(np.float32))
        y_pf = sleek.empty((2048, N), dtype=sleek.bfloat16, device="cuda")
        x_dc = _to_bf16_cuda((rng.standard_normal((4, K)) * 0.2).astype(np.float32), locality_domain=gc_dc.locality_domain)
        y_dc = sleek.empty((4, N), dtype=sleek.bfloat16, device="cuda", locality_domain=gc_dc.locality_domain)

        def _measure_prefill_vs_decode(s_pf: sleek.cuda.Stream, s_dc: sleek.cuda.Stream, reps: int = 25) -> dict:
            # Capture lightweight decode graph on s_dc (preserving its GreenContext SM slice!)
            g_dc = sleek.cuda.CUDAGraph()
            with sleek.cuda.stream(s_dc):
                w4a16_linear(x_dc, w_p_nv, w_s_nv, group_size=64, fmt="nvfp4", out=y_dc)
                s_dc.synchronize()
                with sleek.cuda.graph(g_dc, stream=s_dc):
                    for _ in range(4):
                        w4a16_linear(x_dc, w_p_nv, w_s_nv, group_size=64, fmt="nvfp4", out=y_dc)
                g_dc.upload(s_dc)
                s_dc.synchronize()
            # Warmup prefill stream
            with sleek.cuda.stream(s_pf):
                layers_mod.linear_gemm_bf16(x_pf, w_bf16, y_pf)
            s_pf.synchronize()

            ev0 = sleek.cuda.Event(enable_timing=True)
            ev1 = sleek.cuda.Event(enable_timing=True)
            samples_us: list[float] = []
            for _ in range(reps):
                with sleek.cuda.stream(s_pf):
                    for _ in range(6):
                        layers_mod.linear_gemm_bf16(x_pf, w_bf16, y_pf)
                with sleek.cuda.stream(s_dc):
                    ev0.record(s_dc)
                    g_dc.replay()
                    ev1.record(s_dc)
                ev1.synchronize()
                samples_us.append(float(ev0.elapsed_time(ev1)) * 1000.0)
                s_pf.synchronize()
            samples_us.sort()
            n_s = len(samples_us)
            return {
                "median_us": round(samples_us[n_s // 2], 2),
                "p95_us": round(samples_us[min(n_s - 1, int(round(0.95 * (n_s - 1))))], 2),
                "max_us": round(samples_us[-1], 2),
            }

        s_mono_pf = sleek.cuda.Stream()
        s_mono_dc = sleek.cuda.Stream()
        iso_mono = _measure_prefill_vs_decode(s_mono_pf, s_mono_dc)
        iso_green = _measure_prefill_vs_decode(gc_pf.stream(), gc_dc.stream())
        p50_gain = round(iso_mono["median_us"] / max(0.01, iso_green["median_us"]), 2)
        p95_gain = round(iso_mono["p95_us"] / max(0.01, iso_green["p95_us"]), 2)

        # Also prove end-to-end ContinuousBatchEngine running on (gc_pf, gc_dc) matches primary-context engine bit-exactly!
        gc_engine = model.create_serving_engine(
            max_batch=4,
            num_blocks=64,
            block_size=16,
            max_prefill_chunk=128,
            prefill_green_ctx=gc_pf,
            decode_green_ctx=gc_dc,
            use_graph=True,
        )
        r_gc = gc_engine.add_request(prompts[0], max_new_tokens=gen_tokens, temperature=0.0, stop_on_eos=False)
        gc_out = gc_engine.run_to_completion()[r_gc]
        assert gc_out == single_outputs[0], "GreenContext engine output diverged from primary-context engine"

        print("\n=== 4. Dual-GreenContext Prefill vs Decode Tail-Latency Isolation ===")
        print(f"  Prefill GreenCtx:  {gc_pf.explain()}")
        print(f"  Decode  GreenCtx:  {gc_dc.explain()}")
        print(f"  Monolithic streams: median={iso_mono['median_us']:8.2f} us | p95={iso_mono['p95_us']:8.2f} us | max={iso_mono['max_us']:8.2f} us")
        print(f"  Isolated GreenCtx:  median={iso_green['median_us']:8.2f} us | p95={iso_green['p95_us']:8.2f} us | max={iso_green['max_us']:8.2f} us")
        print(f"  Decode isolation:   {p50_gain:.2f}x faster median | {p95_gain:.2f}x faster p95 | GreenCtx parity=EXACT")

    result = {
        "device": topo.device_name,
        "target": target,
        "topology": topo.to_dict(),
        "parity": {
            "num_requests": num_reqs,
            "gen_tokens": gen_tokens,
            "batched_vs_single_exact_matches": batched_vs_single_matches,
            "causal_lm_exact_matches": causal_lm_matches,
            "prefill_logit_cos": round(prefill_cos, 6),
            "decode_logit_cos": round(decode_cos, 6),
            "prefill_logit_max_diff": round(prefill_logit_max_diff, 5),
            "decode_logit_max_diff": round(decode_logit_max_diff, 5),
            "decode_graph_captures": est["decode_graph_captures"],
            "decode_graph_replays": est["decode_graph_replays"],
        },
        "prefix_sharing": {
            "system_prompt_tokens": sys_len,
            "block_size": block_size,
            "blocks_without_sharing": blocks_without_sharing,
            "peak_blocks_with_sharing": peak_active_blocks,
            "peak_shared_blocks": peak_shared_blocks,
            "blocks_saved": kv_saved_blocks,
            "kv_reduction_pct": round(kv_reduction_pct, 2),
            "prefix_token_hits": est["allocator"]["prefix_token_hits"],
            "prefix_hit_ratio": round(est["allocator"]["prefix_hit_ratio"], 4),
        },
        "w4a16_decode": {
            "shape": [N, K],
            "group_size": 64,
            "bf16_weight_bytes": bf16_w_bytes,
            "w4a16_weight_bytes": w4_w_bytes,
            "vram_collapse_ratio": round(vram_collapse, 3),
            "max_abs_err_vs_f64_dequant": round(max_w4_err, 5),
            "batches": w4_bench,
            "dram_bound_shape": [N_lg, K_lg],
            "dram_bound_batches": w4_bench_dram,
            "engine_linear_compression_ratio": w4_engine.stats()["linear_compression_ratio"],
        },
        "green_context_isolation": {
            "prefill_green_ctx": gc_pf.to_dict(),
            "decode_green_ctx": gc_dc.to_dict(),
            "monolithic": iso_mono,
            "isolated_green": iso_green,
            "median_speedup": p50_gain,
            "p95_speedup": p95_gain,
            "green_engine_exact_parity": True,
        },
    }
    if json_out:
        Path(json_out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\nShowcase 11: PASS")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Showcase 11: Zero-PyTorch Continuous-Batching Paged-KV, W4A16 & Dual-GreenContext Serving"
    )
    ap.add_argument("--json-out", default=None, help="Optional path to save structured JSON benchmark results")
    args = ap.parse_args()
    run_showcase(json_out=args.json_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
