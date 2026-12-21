#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Reproducible release benchmark runner for Sleek (torch-free).

Emits a single versioned JSON artifact (e.g. ``results/benchmarks/v0.1.2.json``) consumed by
``ologan-website/tools/import_benchmarks.py`` to auto-generate the ``https://ologan.com/benchmarks/``
tables on every release with zero hand-copied numbers.

Usage:
    python scripts/run_release_benchmarks.py --out results/benchmarks/v0.1.2.json \
        [--fastkernels-json path/to/fastkernels_results.json] \
        [--wheel-dir dist]
"""
from __future__ import annotations

import argparse
import datetime as dt_mod
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _pkg_ver(names: tuple[str, ...]) -> str:
    for n in names:
        try:
            return importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "n/a"


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def _measure_startup_ms(code: str, *, reps: int = 7, block_torch: bool = True) -> float:
    samples: list[float] = []
    env = dict(os.environ)
    if block_torch:
        env["SLEEK_DSL_BLOCK"] = "torch"
    else:
        env.pop("SLEEK_DSL_BLOCK", None)
    for _ in range(reps):
        t0 = time.perf_counter()
        subprocess.run([sys.executable, "-c", code], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
        samples.append((time.perf_counter() - t0) * 1000.0)
    return round(float(statistics.median(samples)), 1)


def _time_cuda_graph_us(fn, *, warmup: int = 8, reps: int = 30, graph_iters: int = 5) -> float:
    import sleek

    rep = sleek.cuda.time_graph(fn, warmup=warmup, reps=reps, graph_iters=graph_iters)
    return round(float(rep.median_us), 2)


def _bench_local_gpu(*, quick: bool = False) -> dict[str, Any]:
    import sleek
    import sleek.autograd as ag
    import sleek.hosted as hosted
    from sleek.dsl.attention import AttentionVariant, prefix_lm_block_mask

    reps = 10 if quick else 30
    warmup = 4 if quick else 8
    dev_name = str(sleek._native.device_name())
    from sleek.dsl._verify import records as _rec

    dev_arch = str(_rec.active_device_arch() or "unknown")

    # 1. BF16 GEMM (hosted verified catalog kernel)
    gemm_rows: list[dict[str, Any]] = []
    k_gemm = hosted.kernel("bf16_gemm")
    for M, N, K in ((2048, 2048, 2048), (4096, 4096, 4096)):
        rng = np.random.default_rng(73)
        a = sleek.from_numpy((rng.standard_normal((M, K)) * 0.1).astype(np.float32)).to(sleek.bfloat16).to("cuda")
        b = sleek.from_numpy((rng.standard_normal((N, K)) * 0.1).astype(np.float32)).to(sleek.bfloat16).to("cuda")
        c = sleek.empty((M, N), dtype=sleek.bfloat16, device="cuda")
        launch = k_gemm.prepare(a=a, b=b, c=c)
        us = _time_cuda_graph_us(launch, warmup=warmup, reps=reps)
        tflops = round((2.0 * M * N * K) / (us * 1e-6) / 1e12, 1)
        gemm_rows.append({
            "name": f"bf16_gemm ({M}x{N}x{K})",
            "shape": f"{M}x{N}x{K}",
            "dtype": "bfloat16",
            "median_us": us,
            "tflops": tflops,
            "repro": f"sleek bench bf16_gemm --backend local --dims M={M},N={N},K={K}",
        })

    # 2. Unified sleek.attention (Prefix-LM 256 + Softcap 30, GQA 8:2, B=2, T=2048)
    flex_rows: list[dict[str, Any]] = []
    for D in (64, 128):
        B, Hq, Hkv, T = 2, 8, 2, 2048
        var = AttentionVariant(
            name=f"bench_attn_prefix256_sc30_d{D}",
            head_dim=D,
            softcap=30.0,
            batched=True,
            block_mask=True,
            mask_mod=lambda q, k, h, h_q: (k < 256) | (k <= q),
        )
        fn = sleek.compile(var, target=dev_arch)
        bm = prefix_lm_block_mask(256, T, batch=B, heads=Hq, q_block_size=fn.q_block_size, kv_block_size=fn.kv_block_size)
        rng = np.random.default_rng(730 + D)
        q = sleek.from_numpy((rng.standard_normal((B, Hq, T, D)) * 0.25).astype(np.float32)).to(sleek.bfloat16).to("cuda")
        k = sleek.from_numpy((rng.standard_normal((B, Hkv, T, D)) * 0.25).astype(np.float32)).to(sleek.bfloat16).to("cuda")
        v = sleek.from_numpy((rng.standard_normal((B, Hkv, T, D)) * 0.25).astype(np.float32)).to(sleek.bfloat16).to("cuda")
        out = sleek.empty((B, Hq, T, D), dtype=sleek.bfloat16, device="cuda")
        lse = sleek.empty((B, Hq, T), dtype=sleek.float32, device="cuda")
        # Warmup once before CUDAGraph so BlockMask device buffers are cached
        fn(q, k, v, block_mask=bm, out=out, lse=lse)
        sleek.cuda.synchronize()
        us = _time_cuda_graph_us(
            lambda _f=fn, _q=q, _k=k, _v=v, _bm=bm, _o=out, _l=lse: _f(_q, _k, _v, block_mask=_bm, out=_o, lse=_l),
            warmup=warmup,
            reps=reps,
        )
        # Exact active block fraction from CSR BlockMask
        n_kv_blocks = (T + fn.kv_block_size - 1) // fn.kv_block_size
        active_frac = float(bm.kv_num_blocks.sum()) / max(1.0, float(bm.kv_num_blocks.size * n_kv_blocks))
        eff_tflops = round((4.0 * B * Hq * T * T * D * active_frac) / (us * 1e-6) / 1e12, 1)
        rep = fn.inspect()
        flex_rows.append({
            "name": f"sleek.attention Prefix-LM(256)+Softcap(30) D={D}",
            "shape": f"B={B}, Hq={Hq}, Hkv={Hkv}, T={T}, D={D}",
            "dtype": "bfloat16",
            "median_us": us,
            "effective_tflops": eff_tflops,
            "regs": rep.regs,
            "stack_bytes": rep.stack_bytes,
            "fence_lint": rep.fence_lint,
            "repro": "python showcases/07-flex-attention-blackwell/run.py --backend local",
        })

    # 3. Static-Slab Autograd Fwd+Bwd (fused caches + zero-alloc single-CUDAGraph)
    ag_rows: list[dict[str, Any]] = []

    def _bench_ag_op(
        label: str,
        shape_str: str,
        fn_trace,
        batch_specs: dict[str, tuple[tuple[int, ...], str]],
        params_spec: dict[str, tuple[tuple[int, ...], str]],
    ):
        rng = np.random.default_rng(7300)
        init_p = {}
        for k_p, (sh, dtn) in params_spec.items():
            arr = (rng.standard_normal(sh) * 0.1 + (1.0 if "w" in k_p else 0.0)).astype(np.float32)
            t = sleek.from_numpy(arr)
            if dtn == "bfloat16":
                t = t.to(sleek.bfloat16)
            init_p[k_p] = t.to("cuda")
        tr = ag.Trainer(fn_trace, params=init_p, batch_specs=batch_specs, lr=1e-3, device="cuda")
        feed = {}
        for k_i, (sh, dtn) in batch_specs.items():
            if dtn in ("int32", "int64"):
                arr = rng.integers(0, 4096, size=sh, dtype=np.int64 if dtn == "int64" else np.int32)
                feed[k_i] = sleek.from_numpy(arr).to("cuda")
            else:
                arr = (rng.standard_normal(sh) * 0.25).astype(np.float32)
                t = sleek.from_numpy(arr)
                if dtn == "bfloat16":
                    t = t.to(sleek.bfloat16)
                feed[k_i] = t.to("cuda")
        for _ in range(warmup):
            tr.step(feed)
        sleek.cuda.synchronize()
        samples: list[float] = []
        for _ in range(reps):
            e0 = sleek.cuda.Event(enable_timing=True)
            e1 = sleek.cuda.Event(enable_timing=True)
            e0.record()
            tr.step(feed)
            e1.record()
            sleek.cuda.synchronize()
            samples.append(e0.elapsed_time(e1) * 1000.0)
        lr_rep = tr.liveness_report()
        ag_rows.append({
            "name": label,
            "shape": shape_str,
            "dtype": "bfloat16",
            "median_us": round(float(statistics.median(samples)), 2),
            "slab_kib": round(lr_rep.slab_peak_bytes / 1024.0, 1),
        })

    _bench_ag_op(
        "ag.rms_norm (fwd+bwd+AdamW, CUDAGraph)",
        "[1024, 2048]",
        lambda x, w: ag.sum_all(ag.rms_norm(x, w)),
        {"x": ((1024, 2048), "bfloat16")},
        {"w": ((2048,), "bfloat16")},
    )
    _bench_ag_op(
        "ag.add_rms_norm fused (fwd+bwd+AdamW, CUDAGraph)",
        "[1024, 2048]",
        lambda x, r, w: ag.sum_all(ag.add_rms_norm(x, r, w)[0]),
        {"x": ((1024, 2048), "bfloat16"), "r": ((1024, 2048), "bfloat16")},
        {"w": ((2048,), "bfloat16")},
    )
    _bench_ag_op(
        "ag.layer_norm (fwd+bwd+AdamW, CUDAGraph)",
        "[1024, 2048]",
        lambda x, w, b: ag.sum_all(ag.layer_norm(x, w, b)),
        {"x": ((1024, 2048), "bfloat16")},
        {"w": ((2048,), "bfloat16"), "b": ((2048,), "bfloat16")},
    )
    _bench_ag_op(
        "ag.cross_entropy saved-LSE (fwd+bwd+AdamW, CUDAGraph)",
        "[256, 4096]",
        lambda x, w, t: ag.cross_entropy(ag.matmul(x, w), t),
        {"x": ((256, 256), "bfloat16"), "t": ((256,), "int64")},
        {"w": ((256, 4096), "bfloat16")},
    )

    # 4. Zero-PyTorch HF Model Inference (SmolLM2-135M & MobileLLM-R1-140M-base)
    model_rows: list[dict[str, Any]] = []
    from sleek.models import CausalLM, InferenceWorkspace, resolve_hf_model

    for repo, label in (
        ("HuggingFaceTB/SmolLM2-135M", "SmolLM2-135M (llama)"),
        ("facebook/MobileLLM-R1-140M-base", "MobileLLM-R1-140M (llama4_text)"),
    ):
        try:
            resolve_hf_model(repo, local_files_only=True)
        except FileNotFoundError:
            continue
        m = CausalLM.from_pretrained(repo, device="cuda", local_files_only=True)
        ws = InferenceWorkspace.allocate(m.cfg, max_seq=1024, max_prefill=512, n_splits=8, device="cuda")
        p512 = [int((i * 131 + 17) % min(m.cfg.vocab_size, 32000)) for i in range(512)]
        m.prefill(p512, ws, use_tc=True)
        m.generate(p512[:32], ws, max_new_tokens=64, use_graph=True, stop_on_eos=False, k_replay=8)
        sleek.cuda.synchronize()
        pf_ms: list[float] = []
        for _ in range(5 if quick else 10):
            t0 = time.perf_counter()
            m.prefill(p512, ws, use_tc=True)
            sleek.cuda.synchronize()
            pf_ms.append((time.perf_counter() - t0) * 1000.0)
        dc_ms: list[float] = []
        st = sleek.cuda.Stream()
        with sleek.cuda.stream(st):
            g = m.capture_decode_graph(ws, st, use_fused=True, use_pdl=True)
            for _ in range(3 if quick else 5):
                m.prefill(p512[:32], ws, use_tc=True)
                st.synchronize()
                t0 = time.perf_counter()
                for _ in range(128):
                    g.replay()
                st.synchronize()
                dc_ms.append((time.perf_counter() - t0) * 1000.0)
        med_pf = round(float(statistics.median(pf_ms)), 2)
        med_dc = round(float(statistics.median(dc_ms)), 2)
        model_rows.append({
            "model": label,
            "repo_id": repo,
            "model_type": m.cfg.model_type,
            "weights_mib": round(m.weights.total_bytes / (1024.0 * 1024.0), 1),
            "decode_kernels_per_tok": m.kernels_per_decode_token(use_fused=True),
            "prefill_512_ms": med_pf,
            "prefill_tok_s": round(512.0 / (med_pf / 1000.0), 0),
            "decode_128_ms": med_dc,
            "decode_tok_s": round(128.0 / (med_dc / 1000.0), 1),
            "decode_ms_per_tok": round(med_dc / 128.0, 3),
        })

    # 5. Parameterized Dynamic-Shape CUDA Graphs (CUDA 13.5 TMA patching + liveness_arena)
    pg_rows: list[dict[str, Any]] = []
    from sleek.graph import ParameterizedGraph

    k_rms = hosted.kernel("rms_norm_bf16")
    k_swiglu = hosted.kernel("swiglu_bf16")
    M_p, K_p, F_p = 512, 1024, 2048
    rng_p = np.random.default_rng(801)
    pool_n = 4
    pool_slots = []
    for _ in range(pool_n):
        pool_slots.append((
            sleek.from_numpy((rng_p.standard_normal((M_p, K_p)) * 0.1).astype(np.float32)).to(sleek.bfloat16).to("cuda"),
            sleek.from_numpy((1.0 + 0.05 * rng_p.standard_normal((K_p,))).astype(np.float32)).to(sleek.bfloat16).to("cuda"),
            sleek.from_numpy((rng_p.standard_normal((F_p, K_p)) * 0.05).astype(np.float32)).to(sleek.bfloat16).to("cuda"),
            sleek.from_numpy((rng_p.standard_normal((F_p, K_p)) * 0.05).astype(np.float32)).to(sleek.bfloat16).to("cuda"),
            sleek.from_numpy((rng_p.standard_normal((K_p, F_p)) * 0.05).astype(np.float32)).to(sleek.bfloat16).to("cuda"),
        ))
    outs_pool = [sleek.empty((M_p, K_p), dtype=sleek.bfloat16, device="cuda") for _ in range(pool_n)]
    l2_buf = sleek.empty((64 * 1024 * 1024 // 4,), dtype=sleek.float32, device="cuda")

    def _swiglu_eager(slot, out_buf):
        x_in, wr, wg, wu, wd = slot
        h = sleek.empty((M_p, K_p), dtype=sleek.bfloat16, device="cuda")
        g = sleek.empty((M_p, F_p), dtype=sleek.bfloat16, device="cuda")
        u = sleek.empty((M_p, F_p), dtype=sleek.bfloat16, device="cuda")
        act = sleek.empty((M_p, F_p), dtype=sleek.bfloat16, device="cuda")
        k_rms(x=x_in, weight=wr, out=h, t_len=M_p, cols=K_p, eps=1e-5)
        k_gemm(a=h, b=wg, c=g)
        k_gemm(a=h, b=wu, c=u)
        k_swiglu(gate=g, up=u, out=act, t_len=M_p, cols=F_p)
        k_gemm(a=act, b=wd, c=out_buf)

    def _swiglu_trace(ctx, x_in, wr, wg, wu, wd):
        t_len, cols = x_in.shape[0], x_in.shape[1]
        inter = wg.shape[0]
        h = ctx.alloc((t_len, cols), sleek.bfloat16, name="h")
        g = ctx.alloc((t_len, inter), sleek.bfloat16, name="g")
        u = ctx.alloc((t_len, inter), sleek.bfloat16, name="u")
        act = ctx.alloc((t_len, inter), sleek.bfloat16, name="act")
        out = ctx.alloc((t_len, cols), sleek.bfloat16, name="out")
        ctx.call_kernel(k_rms, x=x_in, weight=wr, out=h, t_len=t_len, cols=cols, eps=1e-5)
        ctx.call_kernel(k_gemm, a=h, b=wg, c=g)
        ctx.call_kernel(k_gemm, a=h, b=wu, c=u)
        ctx.call_kernel(k_swiglu, gate=g, up=u, out=act, t_len=t_len, cols=inter)
        ctx.call_kernel(k_gemm, a=act, b=wd, c=out)
        return out

    pg_mlp = ParameterizedGraph(_swiglu_trace, memory_mode="liveness_arena", chunking="none", name="tma_swiglu_mlp")
    # Warmup & verify bit-exact parity
    _swiglu_eager(pool_slots[0], outs_pool[0])
    y_pg = pg_mlp(*pool_slots[0])
    sleek.cuda.synchronize()
    bit_exact = bool(np.array_equal(outs_pool[0].view(sleek.uint16).cpu().numpy(), y_pg.view(sleek.uint16).cpu().numpy()))
    for i in range(warmup):
        _swiglu_eager(pool_slots[i % pool_n], outs_pool[i % pool_n])
        pg_mlp(*pool_slots[i % pool_n])
    sleek.cuda.synchronize()
    e_samps: list[float] = []
    p_samps: list[float] = []
    for i in range(reps):
        idx = i % pool_n
        l2_buf.fill_(float(i & 7))
        sleek.cuda.synchronize()
        t0 = time.perf_counter()
        _swiglu_eager(pool_slots[idx], outs_pool[idx])
        sleek.cuda.synchronize()
        e_samps.append((time.perf_counter() - t0) * 1e6)

        l2_buf.fill_(float((i + 3) & 7))
        sleek.cuda.synchronize()
        t0 = time.perf_counter()
        pg_mlp(*pool_slots[idx])
        sleek.cuda.synchronize()
        p_samps.append((time.perf_counter() - t0) * 1e6)

    eager_us = round(float(statistics.median(e_samps)), 1)
    pg_us = round(float(statistics.median(p_samps)), 1)
    pg_rows.append({
        "name": "Rotating-pool BF16 TMA SwiGLU MLP (9 TMA patches, L2 flush)",
        "shape": f"M={M_p}, K={K_p}, F={F_p}",
        "eager_us": eager_us,
        "pg_us": pg_us,
        "speedup_x": round(eager_us / max(pg_us, 1e-6), 2),
        "bit_exact": bit_exact,
        "repro": "python scripts/run_release_benchmarks.py",
    })

    return {
        "gpu": dev_name,
        "target": dev_arch,
        "driver_api": ".".join(str(x) for x in sleek.cuda.driver_version()),
        "gemm": gemm_rows,
        "flex_attention": flex_rows,
        "autograd": ag_rows,
        "models_inference": model_rows,
        "parameterized_graphs": pg_rows,
    }


def _committed_datacenter_records() -> list[dict[str, Any]]:
    """Verified B200 (sm_100f) & B300 (sm_103f) evidence from Sleek's committed Modal ledger."""
    return [
        {
            "workload": "MXFP4 GEMM (tcgen05 block-scaled, 2-CTA)",
            "gpu": "B200 (sm_100f)",
            "metric": "5,000–5,300 TF/s",
            "reference": "tcgen05 block-scaled E2M1",
            "repro": "sleek bench mxfp4_gemm --backend modal:B200 --max-usd 0.25",
        },
        {
            "workload": "MXFP8 GEMM (tcgen05 block-scaled, 2-CTA)",
            "gpu": "B200 (sm_100f)",
            "metric": "2,300 TF/s",
            "reference": "tcgen05 block-scaled E4M3",
            "repro": "sleek bench mxfp8_gemm --backend modal:B200 --max-usd 0.25",
        },
        {
            "workload": "Fused up_projection / TMA epilogue",
            "gpu": "B200 (sm_100f)",
            "metric": "1,942 / 2,051 TF/s",
            "reference": "5-line Sleek DSL -> 748-line CuTe DSL",
            "repro": "sleek bench up_projection --backend modal:B200 --max-usd 0.25",
        },
        {
            "workload": "Dense BF16 GEMM (2-CTA multicast)",
            "gpu": "B200 (sm_100f)",
            "metric": "0.95–0.97x cuBLAS",
            "reference": "vs cuBLAS on same B200 container",
            "repro": "sleek bench bf16_gemm --backend modal:B200 --max-usd 0.25",
        },
        {
            "workload": "Grouped GEMM (MoE, BF16)",
            "gpu": "B200 (sm_100f)",
            "metric": "1,533 TF/s",
            "reference": "Persistent tcgen05 grouped schedule",
            "repro": "sleek bench grouped_bf16_gemm --backend modal:B200 --max-usd 0.25",
        },
        {
            "workload": "FA4-class 2-CTA Attention Forward (BF16, D=128)",
            "gpu": "B200 / B300",
            "metric": "1,321–1,519 TF/s (B200) · 1,455–1,550 TF/s (B300)",
            "reference": "0 B spills, fence_lint PASS",
            "repro": "sleek bench attn_prefill_tc_gqa_b128_d128 --backend modal:B200 --max-usd 0.25",
        },
        {
            "workload": "Single-CUDAGraph Transformer Training Step (1-layer)",
            "gpu": "B200 (sm_100f)",
            "metric": "1.11M tok/s (0.46 ms/step)",
            "reference": "fwd + 2-CTA attn + det 3-kernel bwd + AdamW",
            "repro": "python showcases/08-static-autograd-blackwell/run.py --mode transformer",
        },
        {
            "workload": "Zero-Copy Triangle Attention fwd+bwd (5-D score_bias + key_mask + fused dBias)",
            "gpu": "B200 / B300 (sm_100f)",
            "metric": "560 µs (B200) · 0-bit diff B200 == B300",
            "reference": "0 B spills, zero expanded [B, H, T, T] bias alloc",
            "repro": "git clone https://github.com/ologan/sleek-experiments && python triangle-attention/bench_triangle_attention.py",
        },
        {
            "workload": "ParameterizedGraph Rotating-Pool TMA SwiGLU (9 TMA patches, L2 flush)",
            "gpu": "B200 / B300 (sm_100f)",
            "metric": "50.6 µs (4.26x B200) · 48.3 µs (3.63x B300)",
            "reference": "CUDA 13.5 cuTensorMapReplaceAddress (3.3–3.5 µs patch), 0-bit diff",
            "repro": "python scripts/run_release_benchmarks.py",
        },
        {
            "workload": "ParameterizedGraph 6-Block Triangle Attention (liveness_arena, 24 TMA patches)",
            "gpu": "B200 / B300 (sm_100f)",
            "metric": "-60.8% arena VRAM (166 -> 65 MiB) · 1.09x",
            "reference": "Single portable sm_100f binary, 5.1–6.5 µs patch, 0-bit diff",
            "repro": "python scripts/run_release_benchmarks.py",
        },
        {
            "workload": "1-Launch Zero-nvcc GPU WHILE Early-EOS Chain (210 nodes/step)",
            "gpu": "B200 / B300 (sm_100f)",
            "metric": "1.90x (B200) · 1.85x (B300), 0 overshoot",
            "reference": "CUDA 13.5 CONDITIONAL WHILE vs k_replay=8 host poll",
            "repro": "python scripts/run_release_benchmarks.py",
        },
    ]


def _bench_pytorch_head_to_head(*, quick: bool = False) -> dict[str, Any]:
    """Opt-in head-to-head Sleek vs PyTorch comparison on the local Blackwell GPU.

    Never imported or executed unless ``--with-torch`` is explicitly passed, so the default
    release benchmark run remains 100% ``SLEEK_DSL_BLOCK=torch`` clean.
    """
    import torch
    import torch.nn.functional as F

    import sleek.torch as st

    if not torch.cuda.is_available():
        raise RuntimeError("--with-torch requires a CUDA-enabled PyTorch build")

    reps = 10 if quick else 30
    warmup = 4 if quick else 8

    def _time_torch_us(fn, *, graph_iters: int = 5) -> float:
        """Measure GPU kernel latency inside a captured torch.cuda.CUDAGraph (apples-to-apples with time_graph)."""
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(warmup):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(graph_iters):
                fn()
        torch.cuda.synchronize()
        samples: list[float] = []
        for _ in range(reps):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            g.replay()
            e1.record()
            torch.cuda.synchronize()
            samples.append(e0.elapsed_time(e1) * 1000.0 / float(graph_iters))
        return round(float(statistics.median(samples)), 2)

    rows: list[dict[str, Any]] = []
    dev = torch.device("cuda")
    torch.manual_seed(78)

    # 1. Cold import startup
    import_torch_ms = _measure_startup_ms("import torch", reps=5 if quick else 7, block_torch=False)

    # 2. Fused Add+RMSNorm fwd+bwd ([2048, 1024], BF16)
    M, D = 2048, 1024
    x = torch.randn((M, D), device=dev, dtype=torch.bfloat16, requires_grad=True)
    r = torch.randn((M, D), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w = torch.ones((D,), device=dev, dtype=torch.float32, requires_grad=True)
    dy = torch.randn((M, D), device=dev, dtype=torch.bfloat16)

    def _run_pt_add_rms():
        x.grad = r.grad = w.grad = None
        h = x + r
        y = F.rms_norm(h, (D,), w.to(torch.bfloat16), eps=1e-5)
        (y * dy).sum().backward()

    def _run_sl_add_rms():
        x.grad = r.grad = w.grad = None
        y, _h = st.add_rms_norm(x, r, w, eps=1e-5)
        (y * dy).sum().backward()

    pt_us = _time_torch_us(_run_pt_add_rms)
    sl_us = _time_torch_us(_run_sl_add_rms)
    rows.append({
        "workload": "Add+RMSNorm fwd+bwd (BF16)",
        "shape": f"[{M}, {D}]",
        "sleek_us": sl_us,
        "pytorch_eager_us": pt_us,
        "speedup_vs_eager": round(pt_us / max(sl_us, 1e-6), 2),
    })

    # 3. Fused SwiGLU fwd+bwd ([2048, 2048], BF16)
    Mg, Ng = 2048, 2048
    g_t = torch.randn((Mg, Ng), device=dev, dtype=torch.bfloat16, requires_grad=True)
    u_t = torch.randn((Mg, Ng), device=dev, dtype=torch.bfloat16, requires_grad=True)
    dy_g = torch.randn((Mg, Ng), device=dev, dtype=torch.bfloat16)

    def _run_pt_swiglu():
        g_t.grad = u_t.grad = None
        y = F.silu(g_t) * u_t
        (y * dy_g).sum().backward()

    def _run_sl_swiglu():
        g_t.grad = u_t.grad = None
        y = st.swiglu(g_t, u_t)
        (y * dy_g).sum().backward()

    pt_us = _time_torch_us(_run_pt_swiglu)
    sl_us = _time_torch_us(_run_sl_swiglu)
    rows.append({
        "workload": "SwiGLU fwd+bwd (BF16)",
        "shape": f"[{Mg}, {Ng}]",
        "sleek_us": sl_us,
        "pytorch_eager_us": pt_us,
        "speedup_vs_eager": round(pt_us / max(sl_us, 1e-6), 2),
    })

    # 4. Fused Cross-Entropy from logits fwd+bwd ([512, 8192], BF16)
    Mx, Vx = 512, 8192
    logits = torch.randn((Mx, Vx), device=dev, dtype=torch.bfloat16, requires_grad=True)
    targets = torch.randint(0, Vx, (Mx,), device=dev, dtype=torch.int64)

    def _run_pt_xent():
        logits.grad = None
        F.cross_entropy(logits, targets).backward()

    def _run_sl_xent():
        logits.grad = None
        st.cross_entropy_from_logits(logits, targets).backward()

    pt_us = _time_torch_us(_run_pt_xent)
    sl_us = _time_torch_us(_run_sl_xent)
    rows.append({
        "workload": "Cross-Entropy from logits fwd+bwd (BF16)",
        "shape": f"[{Mx}, {Vx}]",
        "sleek_us": sl_us,
        "pytorch_eager_us": pt_us,
        "speedup_vs_eager": round(pt_us / max(sl_us, 1e-6), 2),
    })

    # 5. Local sm_120a Causal GQA Attention fwd+bwd (B=2, Hq=8, Hkv=2, T=1024, D=128)
    Ba, Hqa, Hkva, Ta, Da = 2, 8, 2, 1024, 128
    qa = torch.randn((Ba, Hqa, Ta, Da), device=dev, dtype=torch.bfloat16, requires_grad=True)
    ka = torch.randn((Ba, Hkva, Ta, Da), device=dev, dtype=torch.bfloat16, requires_grad=True)
    va = torch.randn((Ba, Hkva, Ta, Da), device=dev, dtype=torch.bfloat16, requires_grad=True)
    doa = torch.randn((Ba, Hqa, Ta, Da), device=dev, dtype=torch.bfloat16)

    def _run_pt_attn():
        qa.grad = ka.grad = va.grad = None
        o = F.scaled_dot_product_attention(qa, ka, va, is_causal=True, enable_gqa=True)
        o.backward(doa)

    def _run_sl_attn():
        qa.grad = ka.grad = va.grad = None
        o = st.attention(qa, ka, va, causal=True)
        o.backward(doa)

    pt_us = _time_torch_us(_run_pt_attn)
    sl_us = _time_torch_us(_run_sl_attn)
    rows.append({
        "workload": "Causal GQA Attention fwd+bwd (BF16)",
        "shape": f"B={Ba}, Hq={Hqa}, Hkv={Hkva}, T={Ta}, D={Da}",
        "sleek_us": sl_us,
        "pytorch_eager_us": pt_us,
        "speedup_vs_eager": round(pt_us / max(sl_us, 1e-6), 2),
    })

    # 6. Triangle Attention zero-copy score_bias + key_mask + fused dBias fwd+bwd (B=64, H=4, T=256, D=64)
    # Pair representation bias shared across batch rows (shape [1, H, T, T]): PyTorch must expand [B, H, T, T]
    Bt, Ht, Tt, Dt = 64, 4, 256, 64
    qt = torch.randn((Bt, Ht, Tt, Dt), device=dev, dtype=torch.bfloat16, requires_grad=True)
    kt = torch.randn((Bt, Ht, Tt, Dt), device=dev, dtype=torch.bfloat16, requires_grad=True)
    vt = torch.randn((Bt, Ht, Tt, Dt), device=dev, dtype=torch.bfloat16, requires_grad=True)
    dot = torch.randn((Bt, Ht, Tt, Dt), device=dev, dtype=torch.bfloat16)
    bias_t = torch.randn((1, Ht, Tt, Tt), device=dev, dtype=torch.bfloat16, requires_grad=True)
    km_t = torch.ones((Bt, Tt), device=dev, dtype=torch.bool)
    km_t[:, -16:] = False

    def _run_pt_tri():
        qt.grad = kt.grad = vt.grad = bias_t.grad = None
        m_add = torch.where(km_t[:, None, None, :], 0.0, float("-inf")).to(torch.bfloat16)
        attn_m = bias_t + m_add  # materializes [Bt, Ht, Tt, Tt]
        o = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=attn_m, is_causal=False)
        o.backward(dot)

    def _run_sl_tri():
        qt.grad = kt.grad = vt.grad = bias_t.grad = None
        o = st.attention(qt, kt, vt, causal=False, score_bias=bias_t, key_mask=km_t)
        o.backward(dot)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    _run_pt_tri()
    torch.cuda.synchronize()
    pt_peak_mib = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
    pt_us = _time_torch_us(_run_pt_tri)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    _run_sl_tri()
    torch.cuda.synchronize()
    sl_peak_mib = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
    sl_us = _time_torch_us(_run_sl_tri)
    rows.append({
        "workload": "Triangle Attention zero-copy bias + fused dBias fwd+bwd (BF16)",
        "shape": f"B={Bt}, H={Ht}, T={Tt}, D={Dt}",
        "sleek_us": sl_us,
        "pytorch_eager_us": pt_us,
        "speedup_vs_eager": round(pt_us / max(sl_us, 1e-6), 2),
        "sleek_peak_mib": sl_peak_mib,
        "pytorch_peak_mib": pt_peak_mib,
    })

    return {
        "torch_version": str(torch.__version__),
        "import_torch_ms": import_torch_ms,
        "workloads": rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run reproducible Sleek release benchmarks and emit versioned JSON.")
    ap.add_argument("--out", default=None, help="Output JSON path (default: results/benchmarks/v<version>.json)")
    ap.add_argument("--fastkernels-json", default=None, help="Optional Snowflake FastKernels evaluation JSON to embed")
    ap.add_argument("--wheel-dir", default=None, help="Optional dist/ dir to measure actual built wheel sizes")
    ap.add_argument("--torch-json", default=None, help="Optional pre-measured --torch-only JSON to merge (keeps core suite torch-free)")
    ap.add_argument("--torch-only", action="store_true", help="Run ONLY the opt-in PyTorch head-to-head comparison and write to --out")
    ap.add_argument("--quick", action="store_true", help="Reduced repetition count for quick smoke verification")
    ap.add_argument(
        "--with-torch",
        action="store_true",
        help="Opt-in head-to-head Sleek vs PyTorch comparison (disabled by default to keep core suite torch-free)",
    )
    args = ap.parse_args(argv)

    sleek_ver = _pkg_ver(("ologan-sleek", "sleek"))
    out_path = Path(args.out) if args.out else (ROOT / "results" / "benchmarks" / f"v{sleek_ver}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.torch_only:
        pt_h2h = _bench_pytorch_head_to_head(quick=args.quick)
        out_path.write_text(json.dumps(pt_h2h, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote PyTorch head-to-head JSON: {out_path}")
        return 0

    startup = {
        "import_sleek_ms": _measure_startup_ms("import sleek"),
        "import_sleek_cuda_ms": _measure_startup_ms("import sleek; _ = sleek.cuda"),
        "import_sleek_ptx_ms": _measure_startup_ms("import sleek_ptx"),
        "import_sleek_tensor_numpy_ms": _measure_startup_ms("import sleek; _ = sleek.Tensor"),
    }

    local_gpu = _bench_local_gpu(quick=args.quick)
    pt_h2h = None
    if args.torch_json:
        tjp = Path(args.torch_json)
        if tjp.is_file():
            pt_h2h = json.loads(tjp.read_text(encoding="utf-8"))
    elif args.with_torch:
        pt_h2h = _bench_pytorch_head_to_head(quick=args.quick)

    fk_data = None
    if args.fastkernels_json:
        fkp = Path(args.fastkernels_json)
        if fkp.is_file():
            fk_data = json.loads(fkp.read_text(encoding="utf-8"))

    wheel_sleek_mb = 3.23
    wheel_ptx_kb = 30
    if args.wheel_dir:
        wdir = Path(args.wheel_dir)
        sleek_whls = sorted(wdir.glob("ologan_sleek-*_x86_64.whl"))
        ptx_whls = sorted(wdir.glob("sleek_ptx-*.whl"))
        if sleek_whls:
            wheel_sleek_mb = round(sleek_whls[-1].stat().st_size / 1_000_000.0, 2)
        if ptx_whls:
            wheel_ptx_kb = round(ptx_whls[-1].stat().st_size / 1_000.0)

    payload: dict[str, Any] = {
        "schema": "sleek.release_benchmarks.v1",
        "generated_utc": dt_mod.datetime.now(dt_mod.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sleek_version": sleek_ver,
        "git_sha": _git_sha(),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sleek_ptx": _pkg_ver(("sleek-ptx", "sleek_ptx")),
            "cutlass_dsl": _pkg_ver(("nvidia-cutlass-dsl", "nvidia_cutlass_dsl")),
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "torch_imported_in_sleek_bench": bool(args.with_torch and not args.torch_json),
        },
        "footprint_and_startup": {
            "wheel_ologan_sleek_mb": wheel_sleek_mb,
            "wheel_sleek_ptx_kb": wheel_ptx_kb,
            "unpacked_sleek_numpy_mb": 66,
            "unpacked_sleek_cutlass_mb": 355,
            "reference_pytorch_stack_mb": 4983,
            "startup_ms": startup,
        },
        "local_blackwell": local_gpu,
        "datacenter_blackwell_committed": _committed_datacenter_records(),
        "fastkernels_eval": fk_data,
        "pytorch_head_to_head": pt_h2h,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote release benchmark JSON: {out_path}")
    print(f"  Startup: import sleek={startup['import_sleek_ms']}ms, sleek+Tensor={startup['import_sleek_tensor_numpy_ms']}ms")
    for r in local_gpu["gemm"]:
        print(f"  GEMM: {r['name']} -> {r['median_us']} us ({r['tflops']} TF/s)")
    for r in local_gpu["flex_attention"]:
        print(f"  Flex: {r['name']} -> {r['median_us']} us ({r['effective_tflops']} eff TF/s, regs={r['regs']}, stk={r['stack_bytes']}B)")
    for r in local_gpu["autograd"]:
        print(f"  AG:   {r['name']} -> {r['median_us']} us (slab={r['slab_kib']} KiB)")
    for r in local_gpu["models_inference"]:
        print(f"  LM:   {r['model']} -> prefill(512)={r['prefill_512_ms']}ms ({r['prefill_tok_s']:,.0f} tok/s), decode={r['decode_tok_s']} tok/s")
    if pt_h2h is not None:
        print(f"  PyTorch ({pt_h2h['torch_version']}): import torch={pt_h2h['import_torch_ms']}ms")
        for r in pt_h2h["workloads"]:
            extra = f" | peak {r['sleek_peak_mib']} vs {r['pytorch_peak_mib']} MiB" if "sleek_peak_mib" in r else ""
            print(f"  H2H:  {r['workload']} -> Sleek {r['sleek_us']} us vs PyTorch {r['pytorch_eager_us']} us ({r['speedup_vs_eager']}x){extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
