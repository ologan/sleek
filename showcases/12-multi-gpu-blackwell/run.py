#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Showcase 12: Zero-PyTorch Multi-GPU Blackwell TP=2 Serving & Static-Slab DDP Training.

100% torch-free (`SLEEK_DSL_BLOCK=torch` clean). Supports two modes:
  - ``--mode local`` (default on 1-GPU machines):
      (a) 2-rank simulated ``TP=2`` continuous-batching serving parity check using
          ``Weights.shard_from``, ``SimulatedTPTeam`` (fused ``AllReduce+Residual+RMSNorm``),
          and ``ContinuousBatchEngine(..., tp_group=...)``, plus single-rank ``CUDAGraph`` decode
          capture with ``TPGroup.simulated_single_rank_graph`` (0 loop allocations).
      (b) 2-rank static-slab DDP ``ag.Trainer`` parity check via ``SimulatedDDPTeam(2)`` on both
          CPU and GPU over 10 steps vs. a single-rank double-batch ``ag.Trainer`` (proving bit-identical
          rank-0 == rank-1 weights and exact convergence), plus single-GPU ``CUDAGraph`` capture with
          ``NoOpDDPGroup(world_size=2)`` confirming ``ddp_pack`` / ``ddp_all_reduce`` /
          ``ddp_unpack_avg`` graph regions and 0 loop allocations.
  - ``--mode multi-gpu`` (live on >= 2 Blackwell GPUs via ``multiprocessing`` ``spawn``):
      Runs live ``TP=2`` serving (NVLink 5 ``multimem`` 1-shot fused ``AllReduce+Residual+RMSNorm``
      and/or dynamic ``dlopen(libnccl)``) and live ``2x`` GPU static-slab DDP ``ag.Trainer``
      (single ``CUDAGraph`` per rank, 0 loop allocations).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import struct
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

import sleek
import sleek.autograd as ag
from sleek._dtype import bf16_u16_to_f32, f32_to_bf16_u16


# ------------------------------------------------------------------------------ Shared Helpers


def _to_gpu_bf16(arr_f32: np.ndarray) -> sleek.Tensor:
    u16 = f32_to_bf16_u16(np.ascontiguousarray(arr_f32, dtype=np.float32))
    cpu = sleek.from_numpy(u16).view(sleek.bfloat16)
    gpu = sleek.empty(cpu.shape, dtype=sleek.bfloat16, device="cuda")
    gpu.copy_(cpu)
    return gpu


def _param_to_f32(val: Any) -> np.ndarray:
    if getattr(val, "is_cuda", False):
        if val.dtype == sleek.bfloat16:
            return bf16_u16_to_f32(val.view(sleek.uint16).cpu().numpy())
        return np.asarray(val.cpu().numpy(), dtype=np.float32)
    return np.asarray(val, dtype=np.float32)


def _param_raw_bytes(val: Any) -> np.ndarray:
    if getattr(val, "is_cuda", False):
        arr = val.view(sleek.uint16).cpu().numpy() if val.dtype == sleek.bfloat16 else val.cpu().numpy()
        return np.ascontiguousarray(arr).view(np.uint8).copy()
    return np.ascontiguousarray(val).view(np.uint8).copy()


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    entries: dict[str, Any] = {}
    off = 0
    raws: list[bytes] = []
    for k, arr in tensors.items():
        b = np.ascontiguousarray(arr).tobytes()
        entries[k] = {"dtype": "BF16", "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        raws.append(b)
    hdr = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr)))
        fh.write(hdr)
        for b in raws:
            fh.write(b)


def _write_demo_llama_dir(
    work_dir: Path,
    *,
    vocab_size: int = 256,
    hidden_size: int = 512,
    intermediate_size: int = 1024,
    num_layers: int = 2,
    num_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    seed: int = 1201,
) -> dict[str, Any]:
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
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "rope_interleaved": False,
        "tie_word_embeddings": False,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    (work_dir / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    zipf = (0.35 + 1.25 / (1.0 + 0.08 * np.arange(vocab_size, dtype=np.float32)))[:, None]
    wt: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": f32_to_bf16_u16((rng.standard_normal((vocab_size, hidden_size)) * 0.2).astype(np.float32)),
        "model.norm.weight": f32_to_bf16_u16((rng.standard_normal(hidden_size) * 0.1 + 1.0).astype(np.float32)),
        "lm_head.weight": f32_to_bf16_u16((rng.standard_normal((vocab_size, hidden_size)) * 0.25 * zipf).astype(np.float32)),
    }
    for i in range(num_layers):
        p = f"model.layers.{i}"
        wt[f"{p}.input_layernorm.weight"] = f32_to_bf16_u16((rng.standard_normal(hidden_size) * 0.1 + 1.0).astype(np.float32))
        wt[f"{p}.self_attn.q_proj.weight"] = f32_to_bf16_u16((rng.standard_normal((q_dim, hidden_size)) * 0.12).astype(np.float32))
        wt[f"{p}.self_attn.k_proj.weight"] = f32_to_bf16_u16((rng.standard_normal((kv_dim, hidden_size)) * 0.12).astype(np.float32))
        wt[f"{p}.self_attn.v_proj.weight"] = f32_to_bf16_u16((rng.standard_normal((kv_dim, hidden_size)) * 0.12).astype(np.float32))
        wt[f"{p}.self_attn.o_proj.weight"] = f32_to_bf16_u16((rng.standard_normal((hidden_size, q_dim)) * 0.12).astype(np.float32))
        wt[f"{p}.post_attention_layernorm.weight"] = f32_to_bf16_u16((rng.standard_normal(hidden_size) * 0.1 + 1.0).astype(np.float32))
        wt[f"{p}.mlp.gate_proj.weight"] = f32_to_bf16_u16((rng.standard_normal((intermediate_size, hidden_size)) * 0.12).astype(np.float32))
        wt[f"{p}.mlp.up_proj.weight"] = f32_to_bf16_u16((rng.standard_normal((intermediate_size, hidden_size)) * 0.12).astype(np.float32))
        wt[f"{p}.mlp.down_proj.weight"] = f32_to_bf16_u16((rng.standard_normal((hidden_size, intermediate_size)) * 0.12).astype(np.float32))
    _write_safetensors(work_dir / "model.safetensors", wt)
    return cfg_dict


def _ddp_loss_fn(x, targets, w_gate, w_up, w_down, w_head, b_head):
    mlp = ag.linear(ag.swiglu(ag.linear(x, w_gate), ag.linear(x, w_up)), w_down)
    logits = ag.linear(x + mlp, w_head, b_head)
    return ag.cross_entropy(logits, targets)


def _make_ddp_problem(
    *,
    per_rank_batch: int = 32,
    world_size: int = 2,
    d: int = 64,
    f: int = 128,
    v: int = 64,
    steps: int = 10,
    seed: int = 1202,
) -> tuple[dict[str, np.ndarray], list[list[dict[str, np.ndarray]]], list[dict[str, np.ndarray]]]:
    rng = np.random.default_rng(seed)
    sd, sf = 1.0 / np.sqrt(d), 1.0 / np.sqrt(f)
    p0 = {
        "w_gate": (rng.standard_normal((f, d)) * sd).astype(np.float32),
        "w_up": (rng.standard_normal((f, d)) * sd).astype(np.float32),
        "w_down": (rng.standard_normal((d, f)) * sf).astype(np.float32),
        "w_head": (rng.standard_normal((v, d)) * sd).astype(np.float32),
        "b_head": np.zeros((v,), dtype=np.float32),
    }
    w_teacher = rng.standard_normal((d, v)).astype(np.float32)
    rank_batches: list[list[dict[str, np.ndarray]]] = [[] for _ in range(world_size)]
    full_batches: list[dict[str, np.ndarray]] = []
    for _ in range(steps):
        xs = [(rng.standard_normal((per_rank_batch, d)) * 0.6).astype(np.float32) for _ in range(world_size)]
        ys = [np.argmax(xr @ w_teacher, axis=-1).astype(np.int32) for xr in xs]
        for r in range(world_size):
            rank_batches[r].append({"x": xs[r], "targets": ys[r]})
        full_batches.append({"x": np.concatenate(xs, axis=0), "targets": np.concatenate(ys, axis=0)})
    return p0, rank_batches, full_batches


# ------------------------------------------------------------------------------ Local Mode: TP=2 Serving


def _run_local_tp_demo(*, world_size: int = 2) -> dict[str, Any]:
    if not sleek.cuda.is_available():
        print("[TP=2 Serving] skipped (CUDA GPU not available)")
        return {"skipped": True, "reason": "no CUDA GPU"}

    # Lazy import so Showcase 12 cleanly binds to sleek.models TP APIs
    from sleek.models import (
        CausalLM,
        ContinuousBatchEngine,
        SimulatedTPTeam,
        TPGroup,
        TransformerConfig,
        Weights,
    )

    prompts = [
        [1, 17, 42, 91, 13, 64, 88, 5, 29, 77, 102, 44],
        [1, 17, 42, 91, 13, 64, 88, 5, 199, 12, 83, 61],
    ]
    gen_tokens = 8
    max_tokens = 128

    with tempfile.TemporaryDirectory(prefix="sleek_s12_tp_") as td:
        work_dir = Path(td)
        cfg_dict = _write_demo_llama_dir(work_dir)
        cfg = TransformerConfig.from_hf_json(work_dir)
        full_weights = Weights.from_safetensors(cfg, work_dir, device="cuda")
        full_model = CausalLM(cfg, full_weights)

        # Unsharded 1-GPU baseline
        ref_eng = ContinuousBatchEngine(
            full_model, max_batch=4, num_blocks=64, block_size=16, max_prefill_chunk=max_tokens, use_graph=False
        )
        ref_ids = [ref_eng.add_request(p, max_new_tokens=gen_tokens, temperature=0.0, stop_on_eos=False) for p in prompts]
        ref_out = ref_eng.run_to_completion()
        ref_tokens = [ref_out[rid] for rid in ref_ids]

        # 2-rank simulated TP=2 with fused AllReduce+Residual+RMSNorm
        sharded_models = [
            CausalLM(cfg.sharded_for_tp(r, world_size), Weights.shard_from(full_weights, r, world_size, device="cuda"))
            for r in range(world_size)
        ]
        team = SimulatedTPTeam(
            world_size=world_size,
            fused_rms_norm=True,
            max_tokens=max_tokens,
            hidden_size=cfg.hidden_size,
            device="cuda",
        )

        def _tp_worker(rank: int, tp_group: TPGroup) -> list[list[int]]:
            eng = ContinuousBatchEngine(
                sharded_models[rank],
                max_batch=4,
                num_blocks=64,
                block_size=16,
                max_prefill_chunk=max_tokens,
                tp_group=tp_group,
                use_graph=False,
            )
            rids = [eng.add_request(p, max_new_tokens=gen_tokens, temperature=0.0, stop_on_eos=False) for p in prompts]
            done = eng.run_to_completion()
            return [done[rid] for rid in rids]

        tp_rank_tokens = team.run(_tp_worker)
        ranks_match = all(tp_rank_tokens[r] == tp_rank_tokens[0] for r in range(1, world_size))
        matches_unsharded = tp_rank_tokens[0] == ref_tokens
        if not ranks_match:
            raise AssertionError(f"TP={world_size} ranks diverged: {tp_rank_tokens}")
        if not matches_unsharded:
            raise AssertionError(f"TP={world_size} output mismatch vs 1-GPU baseline: {tp_rank_tokens[0]} != {ref_tokens}")

        # Single-rank CUDAGraph decode capture verification (fused multimem-shape path, 0 loop allocs)
        g_tp = TPGroup.simulated_single_rank_graph(
            rank=0,
            world_size=world_size,
            fused_rms_norm=True,
            max_tokens=max_tokens,
            hidden_size=cfg.hidden_size,
            device="cuda",
        )
        g_eng = ContinuousBatchEngine(
            sharded_models[0],
            max_batch=4,
            num_blocks=64,
            block_size=16,
            max_prefill_chunk=max_tokens,
            tp_group=g_tp,
            use_graph=True,
        )
        for p in prompts:
            g_eng.add_request(p, max_new_tokens=gen_tokens, temperature=0.0, stop_on_eos=False)
        # Step once for prefill + graph capture, then measure decode loop allocations
        g_eng.step()
        g_eng.step()
        sleek.cuda.synchronize()
        alloc0 = sleek.cuda.memory_stats()["allocations"]
        g_eng.run_to_completion()
        sleek.cuda.synchronize()
        alloc1 = sleek.cuda.memory_stats()["allocations"]
        decode_allocs = int(alloc1 - alloc0)
        if decode_allocs != 0:
            raise AssertionError(f"TP=2 CUDAGraph decode allocated {decode_allocs} times during steady state")

        print(
            f"[TP={world_size} Serving | local] PASS | fused_ar_rmsnorm=True | "
            f"ranks_bit_exact={ranks_match} | matches_1gpu_baseline={matches_unsharded} | "
            f"graph_decode_allocs={decode_allocs} | hidden={cfg_dict['hidden_size']}"
        )
        return {
            "skipped": False,
            "world_size": world_size,
            "fused_rms_norm": True,
            "ranks_bit_exact": ranks_match,
            "matches_unsharded_baseline": matches_unsharded,
            "single_rank_graph_decode_allocs": decode_allocs,
            "tokens_rank0": tp_rank_tokens[0],
        }


# ------------------------------------------------------------------------------ Local Mode: DDP Training


def _run_local_ddp_demo(*, world_size: int = 2, steps: int = 10) -> dict[str, Any]:
    mb, d, f, v = 32, 64, 128, 64
    p0, rank_batches, full_batches = _make_ddp_problem(
        per_rank_batch=mb, world_size=world_size, d=d, f=f, v=v, steps=steps
    )
    param_specs = {k: (arr.shape, "float32") for k, arr in p0.items()}
    batch_specs = {"x": ((mb, d), "float32"), "targets": ((mb,), "int32")}
    full_batch_specs = {"x": ((mb * world_size, d), "float32"), "targets": ((mb * world_size,), "int32")}

    # 0. Pure-CPU plan_memory check (with world_size=2 static DDP bucket)
    mem_plan = ag.Trainer.plan_memory(
        _ddp_loss_fn,
        param_specs=param_specs,
        batch_specs=batch_specs,
        device="b200",
        world_size=world_size,
    )

    # 1. CPU 2-thread SimulatedDDPTeam(2) vs single-rank double-batch Trainer
    tr_cpu_ref = ag.Trainer(
        _ddp_loss_fn,
        params={k: v_arr.copy() for k, v_arr in p0.items()},
        batch_specs=full_batch_specs,
        lr=1.5e-2,
        weight_decay=0.01,
    )
    cpu_ref_losses = [tr_cpu_ref.step(b) for b in full_batches]

    cpu_team = ag.SimulatedDDPTeam(world_size)

    def _cpu_worker(rank: int, dg: Any) -> tuple[list[float], dict[str, np.ndarray]]:
        tr = ag.Trainer(
            _ddp_loss_fn,
            params={k: v_arr.copy() for k, v_arr in p0.items()},
            batch_specs=batch_specs,
            lr=1.5e-2,
            weight_decay=0.01,
            dist_group=dg,
        )
        losses = [tr.step(b) for b in rank_batches[rank]]
        return losses, {k: v_arr.copy() for k, v_arr in tr.params.items()}

    cpu_res = cpu_team.run(_cpu_worker)
    cpu_rank_bit_exact = all(
        np.array_equal(cpu_res[r][1][k], cpu_res[0][1][k])
        for r in range(1, world_size)
        for k in p0
    )
    cpu_max_param_diff = max(
        float(np.max(np.abs(cpu_res[0][1][k] - tr_cpu_ref.params[k]))) for k in p0
    )
    cpu_mean_losses = [float(np.mean([cpu_res[r][0][s] for r in range(world_size)])) for s in range(steps)]
    cpu_max_loss_diff = max(abs(a - b) for a, b in zip(cpu_mean_losses, cpu_ref_losses, strict=True))
    if not cpu_rank_bit_exact or cpu_max_param_diff > 1e-5:
        raise AssertionError(
            f"CPU DDP parity failed: bit_exact={cpu_rank_bit_exact}, max_param_diff={cpu_max_param_diff:.3e}"
        )
    print(
        f"[DDP Trainer | CPU {world_size}-thread] PASS | steps={steps} | "
        f"loss {cpu_mean_losses[0]:.4f}->{cpu_mean_losses[-1]:.4f} | "
        f"rank0==rank1 bit-exact={cpu_rank_bit_exact} | max_diff_vs_2x_batch={cpu_max_param_diff:.2e} | "
        f"ddp_bucket={mem_plan['ddp_bucket_bytes']:,} B"
    )

    out: dict[str, Any] = {
        "world_size": world_size,
        "steps": steps,
        "plan_memory_ddp_bucket_bytes": int(mem_plan["ddp_bucket_bytes"]),
        "cpu_rank_bit_exact": cpu_rank_bit_exact,
        "cpu_max_param_diff": cpu_max_param_diff,
        "cpu_max_loss_diff": cpu_max_loss_diff,
        "cpu_loss_start": cpu_mean_losses[0],
        "cpu_loss_end": cpu_mean_losses[-1],
    }

    if not sleek.cuda.is_available():
        print("[DDP Trainer | GPU local] skipped (CUDA GPU not available)")
        out["gpu_skipped"] = True
        return out

    # 2. GPU 2-thread SimulatedDDPTeam(2) parity vs single-rank double-batch GPU Trainer (BF16 Tensor Core linear)
    gpu_batch_specs = {"x": ((mb, d), "bfloat16"), "targets": ((mb,), "int32")}
    gpu_full_batch_specs = {"x": ((mb * world_size, d), "bfloat16"), "targets": ((mb * world_size,), "int32")}

    def _make_gpu_params(offset: float = 0.0) -> dict[str, sleek.Tensor]:
        return {
            k: (
                _to_gpu_bf16((v_arr + offset).astype(np.float32))
                if v_arr.ndim == 2
                else sleek.from_numpy((v_arr + offset).astype(np.float32)).to("cuda")
            )
            for k, v_arr in p0.items()
        }

    gpu_full_batches = [
        {
            "x": _to_gpu_bf16(b["x"]),
            "targets": sleek.from_numpy(b["targets"]).to("cuda"),
        }
        for b in full_batches
    ]
    gpu_rank_batches = [
        [
            {
                "x": _to_gpu_bf16(b["x"]),
                "targets": sleek.from_numpy(b["targets"]).to("cuda"),
            }
            for b in rank_batches[r]
        ]
        for r in range(world_size)
    ]

    tr_gpu_ref = ag.Trainer(
        _ddp_loss_fn,
        params=_make_gpu_params(0.0),
        batch_specs=gpu_full_batch_specs,
        lr=1.5e-2,
        weight_decay=0.01,
    )
    gpu_ref_losses = [tr_gpu_ref.step(b) for b in gpu_full_batches]
    sleek.cuda.synchronize()
    gpu_ref_params = {k: _param_to_f32(v_t) for k, v_t in tr_gpu_ref.params.items()}

    gpu_team = ag.SimulatedDDPTeam(world_size)

    def _gpu_worker(rank: int, dg: Any) -> tuple[list[float], dict[str, np.ndarray], dict[str, np.ndarray]]:
        # Perturb rank > 0 initial weights to prove broadcast_init=True syncs from rank 0
        tr = ag.Trainer(
            _ddp_loss_fn,
            params=_make_gpu_params(0.0 if rank == 0 else 7.0),
            batch_specs=gpu_batch_specs,
            lr=1.5e-2,
            weight_decay=0.01,
            dist_group=dg,
            broadcast_init=True,
        )
        losses = [tr.step(b) for b in gpu_rank_batches[rank]]
        with dg._gpu_lock:
            sleek.cuda.synchronize()
            f32_map = {k: _param_to_f32(v_t) for k, v_t in tr.params.items()}
            raw_map = {k: _param_raw_bytes(v_t) for k, v_t in tr.params.items()}
        return losses, f32_map, raw_map

    gpu_res = gpu_team.run(_gpu_worker)
    gpu_rank_bit_exact = all(
        np.array_equal(gpu_res[r][2][k], gpu_res[0][2][k])
        for r in range(1, world_size)
        for k in p0
    )
    gpu_max_param_diff = max(
        float(np.max(np.abs(gpu_res[0][1][k] - gpu_ref_params[k]))) for k in p0
    )
    gpu_mean_losses = [float(np.mean([gpu_res[r][0][s] for r in range(world_size)])) for s in range(steps)]
    if not gpu_rank_bit_exact or gpu_max_param_diff > 5e-2:
        raise AssertionError(
            f"GPU DDP parity failed: bit_exact={gpu_rank_bit_exact}, max_param_diff={gpu_max_param_diff:.3e}"
        )

    # 3. Single-GPU CUDAGraph capture & replay with NoOpDDPGroup(world_size=2)
    noop = ag.NoOpDDPGroup(world_size=world_size)
    tr_graph = ag.Trainer(
        _ddp_loss_fn,
        params=_make_gpu_params(0.0),
        batch_specs=gpu_batch_specs,
        lr=1.5e-2,
        weight_decay=0.01,
        dist_group=noop,
    )
    region_names = [r.name for r in tr_graph.runner.train_graph.regions]
    for req_reg in ("fwd_bwd", "ddp_pack", "ddp_all_reduce", "ddp_unpack_avg", "adamw_step"):
        if req_reg not in region_names:
            raise AssertionError(f"Missing CUDAGraph region {req_reg!r}; got {region_names}")

    # Warm one step, then confirm 0 dynamic allocations over 10 captured graph replays
    tr_graph.step(gpu_rank_batches[0][0])
    sleek.cuda.synchronize()
    alloc0 = sleek.cuda.memory_stats()["allocations"]
    t0 = time.perf_counter()
    for s in range(steps):
        tr_graph.step(gpu_rank_batches[0][s % len(gpu_rank_batches[0])])
    sleek.cuda.synchronize()
    ms_per_step = (time.perf_counter() - t0) * 1e3 / float(steps)
    alloc1 = sleek.cuda.memory_stats()["allocations"]
    graph_allocs = int(alloc1 - alloc0)
    if graph_allocs != 0:
        raise AssertionError(f"DDP CUDAGraph allocated {graph_allocs} times during replay")
    gsumm = tr_graph.summary()

    print(
        f"[DDP Trainer | GPU {world_size}-thread] PASS | steps={steps} | "
        f"loss {gpu_mean_losses[0]:.4f}->{gpu_mean_losses[-1]:.4f} | "
        f"rank0==rank1 bit-exact={gpu_rank_bit_exact} | max_diff_vs_2x_batch={gpu_max_param_diff:.2e}"
    )
    print(
        f"[DDP Trainer | GPU CUDAGraph] PASS | regions={region_names} | "
        f"graph_nodes={gsumm['graph_nodes']} | ddp_bucket={gsumm['ddp_bucket_bytes']:,} B | "
        f"loop_allocs={graph_allocs} | {ms_per_step:.3f} ms/step"
    )

    out.update(
        {
            "gpu_skipped": False,
            "gpu_rank_bit_exact": gpu_rank_bit_exact,
            "gpu_max_param_diff": gpu_max_param_diff,
            "gpu_loss_start": gpu_mean_losses[0],
            "gpu_loss_end": gpu_mean_losses[-1],
            "gpu_ref_loss_end": gpu_ref_losses[-1],
            "graph_regions": region_names,
            "graph_nodes": int(gsumm["graph_nodes"]),
            "graph_ddp_bucket_bytes": int(gsumm["ddp_bucket_bytes"]),
            "graph_loop_allocs": graph_allocs,
            "graph_ms_per_step": round(ms_per_step, 4),
        }
    )
    return out


# ------------------------------------------------------------------------------ Multi-GPU Live Mode (spawn)


def _multi_gpu_worker(
    rank: int,
    world_size: int,
    model_dir: str,
    mc_tp_sock: str,
    mc_ddp_sock: str,
    nccl_uid_tp: bytes | None,
    nccl_uid_ddp: bytes | None,
    use_multimem: bool,
    steps: int,
    out_q: Any,
) -> None:
    os.environ["SLEEK_CUDA_DEVICE"] = str(rank)
    import traceback as _tb

    try:
        _multi_gpu_worker_inner(
            rank,
            world_size,
            model_dir,
            mc_tp_sock,
            mc_ddp_sock,
            nccl_uid_tp,
            nccl_uid_ddp,
            use_multimem,
            steps,
            out_q,
        )
    except BaseException:
        out_q.put({"_error": f"[rank {rank}]\n{_tb.format_exc()}"})
        raise


def _multi_gpu_worker_inner(
    rank: int,
    world_size: int,
    model_dir: str,
    mc_tp_sock: str,
    mc_ddp_sock: str,
    nccl_uid_tp: bytes | None,
    nccl_uid_ddp: bytes | None,
    use_multimem: bool,
    steps: int,
    out_q: Any,
) -> None:
    import sleek as _sleek
    import sleek.autograd as _ag
    import sleek.dist as _dist
    from sleek.models import ContinuousBatchEngine, TPGroup, TransformerConfig, Weights

    prompts = [
        [1, 17, 42, 91, 13, 64, 88, 5, 29, 77, 102, 44],
        [1, 17, 42, 91, 13, 64, 88, 5, 199, 12, 83, 61],
    ]
    gen_tokens = 16
    max_tokens = 128

    cfg = TransformerConfig.from_hf_json(Path(model_dir))
    shard_cfg = cfg.sharded_for_tp(rank, world_size)
    shard_weights = Weights.from_safetensors(cfg, Path(model_dir), device="cuda", tp_rank=rank, tp_world_size=world_size)

    tp_results: dict[str, Any] = {}

    # A1. Live TP=2 serving via NVLink 5 multimem (1-shot fused AllReduce+Residual+RMSNorm)
    if use_multimem:
        comm_bytes = max_tokens * cfg.hidden_size * 2
        with _dist.init_multicast_rank_ipc(rank, world_size, comm_bytes, sock_path=mc_tp_sock) as mc_tp:
            tp_grp = TPGroup.from_multicast_rank(mc_tp, rank, max_tokens=max_tokens, hidden_size=cfg.hidden_size)
            with ContinuousBatchEngine.from_weights(
                shard_cfg,
                shard_weights,
                max_batch=4,
                num_blocks=64,
                block_size=16,
                max_prefill_chunk=max_tokens,
                tp_group=tp_grp,
                use_graph=True,
            ) as eng:
                rids = [eng.add_request(p, max_new_tokens=gen_tokens, temperature=0.0, stop_on_eos=False) for p in prompts]
                t0 = time.perf_counter()
                done = eng.run_to_completion()
                _sleek.cuda.synchronize()
                dt_s = time.perf_counter() - t0
                tp_results["multimem"] = {
                    "tokens": [done[rid] for rid in rids],
                    "elapsed_ms": round(dt_s * 1e3, 3),
                    "tok_per_s": round((len(prompts) * gen_tokens) / max(dt_s, 1e-9), 1),
                }

    # A2. Live TP=2 serving via dynamic dlopen(libnccl) ProcessGroup
    if nccl_uid_tp is not None:
        with _dist.ProcessGroup.init_rank(world_size, nccl_uid_tp, rank, device=rank) as pg_tp:
            tp_grp = TPGroup.from_process_group(pg_tp)
            with ContinuousBatchEngine.from_weights(
                shard_cfg,
                shard_weights,
                max_batch=4,
                num_blocks=64,
                block_size=16,
                max_prefill_chunk=max_tokens,
                tp_group=tp_grp,
                use_graph=True,
            ) as eng:
                rids = [eng.add_request(p, max_new_tokens=gen_tokens, temperature=0.0, stop_on_eos=False) for p in prompts]
                t0 = time.perf_counter()
                done = eng.run_to_completion()
                _sleek.cuda.synchronize()
                dt_s = time.perf_counter() - t0
                tp_results["nccl"] = {
                    "tokens": [done[rid] for rid in rids],
                    "elapsed_ms": round(dt_s * 1e3, 3),
                    "tok_per_s": round((len(prompts) * gen_tokens) / max(dt_s, 1e-9), 1),
                }

    # B. Live 2x GPU static-slab DDP ag.Trainer (single CUDAGraph per rank)
    mb, d, f, v = 64, 128, 256, 128
    p0, rank_batches, _ = _make_ddp_problem(
        per_rank_batch=mb, world_size=world_size, d=d, f=f, v=v, steps=steps, seed=1209
    )
    param_specs = {k: (arr.shape, "bfloat16" if arr.ndim == 2 else "float32") for k, arr in p0.items()}
    batch_specs = {"x": ((mb, d), "bfloat16"), "targets": ((mb,), "int32")}
    gpu_batches = [
        {"x": _to_gpu_bf16(b["x"]), "targets": _sleek.from_numpy(b["targets"]).to("cuda")}
        for b in rank_batches[rank]
    ]

    def _make_worker_params(offset: float = 0.0) -> dict[str, Any]:
        return {
            k: (
                _to_gpu_bf16((arr + offset).astype(np.float32))
                if arr.ndim == 2
                else _sleek.from_numpy((arr + offset).astype(np.float32)).to("cuda")
            )
            for k, arr in p0.items()
        }

    ddp_results: dict[str, Any] = {}
    if nccl_uid_ddp is not None:
        with _dist.ProcessGroup.init_rank(world_size, nccl_uid_ddp, rank, device=rank) as pg_ddp:
            with _ag.Trainer(
                _ddp_loss_fn,
                params=_make_worker_params(0.0 if rank == 0 else 5.0),
                batch_specs=batch_specs,
                lr=1.5e-2,
                weight_decay=0.01,
                dist_group=pg_ddp,
                broadcast_init=True,
            ) as tr:
                tr.step(gpu_batches[0])
                _sleek.cuda.synchronize()
                alloc0 = _sleek.cuda.memory_stats()["allocations"]
                t0 = time.perf_counter()
                losses = [tr.step(gpu_batches[s % len(gpu_batches)]) for s in range(steps)]
                _sleek.cuda.synchronize()
                ms_per_step = (time.perf_counter() - t0) * 1e3 / float(steps)
                alloc1 = _sleek.cuda.memory_stats()["allocations"]
                summ = tr.summary()
                ddp_results["nccl"] = {
                    "loss_start": losses[0],
                    "loss_end": losses[-1],
                    "ms_per_step": round(ms_per_step, 4),
                    "loop_allocs": int(alloc1 - alloc0),
                    "graph_nodes": int(summ["graph_nodes"]),
                    "ddp_bucket_bytes": int(summ["ddp_bucket_bytes"]),
                    "param_raw": {k: _param_raw_bytes(t).tobytes() for k, t in tr.params.items()},
                }

    if use_multimem:
        mem = _ag.Trainer.plan_memory(
            _ddp_loss_fn, param_specs=param_specs, batch_specs=batch_specs, world_size=world_size
        )
        bucket_bytes = max(4096, int(mem["ddp_bucket_bytes"]))
        with _dist.init_multicast_rank_ipc(rank, world_size, bucket_bytes, sock_path=mc_ddp_sock) as mc_ddp:
            with _ag.Trainer(
                _ddp_loss_fn,
                params=_make_worker_params(0.0),
                batch_specs=batch_specs,
                lr=1.5e-2,
                weight_decay=0.01,
                dist_group=mc_ddp,
                broadcast_init=False,
            ) as tr:
                tr.step(gpu_batches[0])
                _sleek.cuda.synchronize()
                alloc0 = _sleek.cuda.memory_stats()["allocations"]
                t0 = time.perf_counter()
                losses = [tr.step(gpu_batches[s % len(gpu_batches)]) for s in range(steps)]
                _sleek.cuda.synchronize()
                ms_per_step = (time.perf_counter() - t0) * 1e3 / float(steps)
                alloc1 = _sleek.cuda.memory_stats()["allocations"]
                summ = tr.summary()
                ddp_results["multimem"] = {
                    "loss_start": losses[0],
                    "loss_end": losses[-1],
                    "ms_per_step": round(ms_per_step, 4),
                    "loop_allocs": int(alloc1 - alloc0),
                    "graph_nodes": int(summ["graph_nodes"]),
                    "ddp_bucket_bytes": int(summ["ddp_bucket_bytes"]),
                    "param_raw": {k: _param_raw_bytes(t).tobytes() for k, t in tr.params.items()},
                }

    out_q.put({"rank": rank, "tp": tp_results, "ddp": ddp_results})


def _run_multi_gpu_demo(*, world_size: int = 2, steps: int = 10) -> dict[str, Any]:
    import sleek.dist as dist

    topo = dist.topology_info()
    if topo.device_count < world_size:
        raise RuntimeError(
            f"--mode multi-gpu requires >= {world_size} Blackwell GPUs, found {topo.device_count}. "
            "Run with --mode local on a single-GPU machine."
        )
    use_multimem = bool(topo.nvlink_multimem_ready)
    use_nccl = bool(dist.nccl_available())
    if not use_multimem and not use_nccl:
        raise RuntimeError("Neither NVLink multimem nor libnccl is available for --mode multi-gpu")

    nccl_uid_tp = dist.nccl_get_unique_id() if use_nccl else None
    nccl_uid_ddp = dist.nccl_get_unique_id() if use_nccl else None

    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="sleek_s12_mgpu_") as td:
        work = Path(td)
        _write_demo_llama_dir(work)
        mc_tp_sock = str(work / "mc_tp.sock")
        mc_ddp_sock = str(work / "mc_ddp.sock")
        q = ctx.Queue()
        procs = [
            ctx.Process(
                target=_multi_gpu_worker,
                args=(r, world_size, str(work), mc_tp_sock, mc_ddp_sock, nccl_uid_tp, nccl_uid_ddp, use_multimem, steps, q),
            )
            for r in range(world_size)
        ]
        import queue as _queue

        for p in procs:
            p.start()
        deadline = time.monotonic() + 180.0
        collected: list[dict[str, Any]] = []
        while len(collected) < world_size:
            try:
                item = q.get(timeout=0.25)
            except _queue.Empty:
                for r, p in enumerate(procs):
                    if p.exitcode is not None and p.exitcode != 0:
                        for op in procs:
                            if op.is_alive():
                                op.terminate()
                        raise RuntimeError(f"multi-gpu rank {r} exited with code {p.exitcode}") from None
                if time.monotonic() > deadline:
                    for op in procs:
                        if op.is_alive():
                            op.terminate()
                    raise TimeoutError("multi-gpu showcase timed out waiting for worker ranks") from None
                continue
            if isinstance(item, dict) and "_error" in item:
                for op in procs:
                    if op.is_alive():
                        op.terminate()
                raise RuntimeError(f"multi-gpu worker failed:\n{item['_error']}")
            collected.append(item)
        for r, p in enumerate(procs):
            p.join(timeout=30)
            if p.exitcode != 0:
                raise RuntimeError(f"multi-gpu rank {r} exited with code {p.exitcode}")

        rank_out = sorted(collected, key=lambda x: x["rank"])
        for backend in ("multimem", "nccl"):
            if backend in rank_out[0]["tp"]:
                tok0 = rank_out[0]["tp"][backend]["tokens"]
                if not all(rank_out[r]["tp"][backend]["tokens"] == tok0 for r in range(1, world_size)):
                    raise AssertionError(f"Live TP={world_size} ({backend}) rank token mismatch")
                print(
                    f"[TP={world_size} Serving | live {backend}] PASS | "
                    f"tok/s={rank_out[0]['tp'][backend]['tok_per_s']} | ranks_identical=True"
                )
            if backend in rank_out[0]["ddp"]:
                raw0 = rank_out[0]["ddp"][backend]["param_raw"]
                bit_exact = all(
                    rank_out[r]["ddp"][backend]["param_raw"] == raw0 for r in range(1, world_size)
                )
                if not bit_exact:
                    raise AssertionError(f"Live DDP ({backend}) rank weights are not bit-exact")
                d0 = rank_out[0]["ddp"][backend]
                print(
                    f"[DDP Trainer | live {backend}] PASS | {d0['ms_per_step']:.3f} ms/step | "
                    f"graph_nodes={d0['graph_nodes']} | loop_allocs={d0['loop_allocs']} | "
                    f"rank0==rank1_bit_exact=True"
                )
        # Strip raw binary payloads before optional JSON serialization
        for entry in rank_out:
            for bk_d in entry["ddp"].values():
                bk_d.pop("param_raw", None)
                bk_d["rank0_eq_rank1_bit_exact"] = True
        return {
            "mode": "multi-gpu",
            "world_size": world_size,
            "nvlink_multimem_ready": use_multimem,
            "nccl_available": use_nccl,
            "ranks": rank_out,
        }


# ------------------------------------------------------------------------------ CLI Entry Point


def main() -> int:
    ap = argparse.ArgumentParser(description="Showcase 12: Zero-PyTorch Multi-GPU Blackwell TP=2 Serving & DDP Training")
    ap.add_argument("--mode", choices=("local", "multi-gpu"), default="local")
    ap.add_argument("--world-size", type=int, default=2)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--json-out", type=str, default=None)
    args = ap.parse_args()

    print("=== Showcase 12: Zero-PyTorch Multi-GPU Blackwell (TP=2 Serving + Static-Slab DDP Trainer) ===")
    if args.mode == "multi-gpu":
        report = _run_multi_gpu_demo(world_size=args.world_size, steps=args.steps)
    else:
        tp_rep = _run_local_tp_demo(world_size=args.world_size)
        ddp_rep = _run_local_ddp_demo(world_size=args.world_size, steps=args.steps)
        report = {"mode": "local", "tp": tp_rep, "ddp": ddp_rep}

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote JSON report -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
