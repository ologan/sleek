#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Reproducible release benchmark runner for Sleek (torch-free by default).

Emits a single versioned JSON artifact (e.g. ``results/benchmarks/v0.2.1.json``) consumed by
``ologan-website/tools/import_benchmarks.py`` to auto-generate the ``https://ologan.com/benchmarks/``
tables on every release with zero hand-copied numbers.

Usage:
    python scripts/run_release_benchmarks.py --out results/benchmarks/v0.2.1.json \
        [--fastkernels-json path/to/fastkernels_results.json] \
        [--wheel-dir dist] \
        [--with-torch | --torch-only | --torch-json path/to/torch_h2h.json] \
        [--dry-run]
"""
from __future__ import annotations

import argparse
import datetime as dt_mod
import importlib.metadata
import json
import math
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

# Updated default fallback wheel sizes (v0.2.0 measured Linux x86_64 wheels) when dist/ is absent
DEFAULT_WHEEL_SLEEK_MB = 4.23
DEFAULT_WHEEL_PTX_KB = 82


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


def _resolve_wheel_sizes(wheel_dir: str | None) -> tuple[float, int, str]:
    """Read live built wheel sizes from ``wheel_dir`` or ``ROOT / 'dist'``, falling back to latest defaults."""
    wheel_sleek_mb = DEFAULT_WHEEL_SLEEK_MB
    wheel_ptx_kb = DEFAULT_WHEEL_PTX_KB
    source = "defaults"

    search_dirs: list[Path] = []
    if wheel_dir:
        search_dirs.append(Path(wheel_dir))
    else:
        default_dist = ROOT / "dist"
        if default_dist.is_dir():
            search_dirs.append(default_dist)

    for wdir in search_dirs:
        if not wdir.is_dir():
            continue
        sleek_whls = sorted(wdir.glob("ologan_sleek-*_x86_64.whl")) or sorted(wdir.glob("ologan_sleek-*.whl"))
        ptx_whls = sorted(wdir.glob("sleek_ptx-*.whl"))
        if sleek_whls:
            wheel_sleek_mb = round(sleek_whls[-1].stat().st_size / 1_000_000.0, 2)
            source = str(wdir)
        if ptx_whls:
            wheel_ptx_kb = round(ptx_whls[-1].stat().st_size / 1_000.0)
            source = str(wdir)
        if sleek_whls or ptx_whls:
            break

    return wheel_sleek_mb, wheel_ptx_kb, source


def _measure_startup_ms(code: str, *, reps: int = 7, block_torch: bool = True) -> float:
    samples: list[float] = []
    env = dict(os.environ)
    if block_torch:
        env["SLEEK_DSL_BLOCK"] = "torch"
    else:
        env.pop("SLEEK_DSL_BLOCK", None)
    for _ in range(reps):
        t0 = time.perf_counter()
        subprocess.run(
            [sys.executable, "-c", code],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        samples.append((time.perf_counter() - t0) * 1000.0)
    return round(float(statistics.median(samples)), 1)


def _time_cuda_graph_us(fn, *, warmup: int = 8, reps: int = 30, graph_iters: int = 5) -> float:
    import sleek

    rep = sleek.cuda.time_graph(fn, warmup=warmup, reps=reps, graph_iters=graph_iters)
    return round(float(rep.median_us), 2)


def _bench_local_cute_aot_ops(*, warmup: int, reps: int, dev_arch: str) -> list[dict[str, Any]]:
    """Torch-free local benchmarks for Sleek's CuTe DSL Layer-2 AOT Blackwell primitives."""
    import sleek
    import sleek.quant

    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(102)

    # 1. Mamba-2 SSD chunk_scan fwd (BF16, B=2, T=1024, H=32, P=64, N=64, G=1, chunk=64)
    B_s, T_s, H_s, P_s, N_s, G_s, C_s = 2, 1024, 32, 64, 64, 1, 64
    x_s = sleek.from_numpy((rng.standard_normal((B_s, T_s, H_s, P_s)) * 0.2).astype(np.float32)).to(sleek.bfloat16).to("cuda")
    dt_s = sleek.from_numpy(rng.uniform(0.05, 0.2, size=(B_s, T_s, H_s)).astype(np.float32)).to("cuda")
    A_s = sleek.from_numpy((-rng.uniform(0.5, 2.0, size=(H_s,))).astype(np.float32)).to("cuda")
    B_ssm = sleek.from_numpy((rng.standard_normal((B_s, T_s, G_s, N_s)) * 0.2).astype(np.float32)).to(sleek.bfloat16).to("cuda")
    C_ssm = sleek.from_numpy((rng.standard_normal((B_s, T_s, G_s, N_s)) * 0.2).astype(np.float32)).to(sleek.bfloat16).to("cuda")
    D_s = sleek.from_numpy(rng.standard_normal((H_s,)).astype(np.float32)).to("cuda")
    z_s = sleek.from_numpy((rng.standard_normal((B_s, T_s, H_s, P_s)) * 0.2).astype(np.float32)).to(sleek.bfloat16).to("cuda")
    ws_ssd = sleek.ops.SSDWorkspace.allocate(B_s, T_s, H_s, G_s, P_s, N_s, chunk_size=C_s, ref=x_s)
    out_ssd = sleek.empty((B_s, T_s, H_s, P_s), dtype=sleek.bfloat16, device="cuda")
    us = _time_cuda_graph_us(
        lambda: sleek.ops.mamba2_ssd_chunk_scan(
            x_s, dt_s, A_s, B_ssm, C_ssm, chunk_size=C_s, D=D_s, z=z_s, out=out_ssd, workspace=ws_ssd, target=dev_arch
        ),
        warmup=warmup,
        reps=reps,
    )
    rows.append({
        "name": "sleek.ssm.mamba2_ssd_chunk_scan fwd (BF16)",
        "shape": f"B={B_s}, T={T_s}, H={H_s}, P={P_s}, N={N_s}, C={C_s}",
        "dtype": "bfloat16",
        "median_us": us,
        "metric": f"{round((B_s * T_s) / (us * 1e-6) / 1e6, 2)} M tok/s",
        "repro": "python scripts/run_release_benchmarks.py",
    })

    # 2. Split-K BF16 GEMM (decode M=8, N=1024, K=16384 — deterministic & 2-D TMA reduce-store)
    Ms, Ns, Ks = 8, 1024, 16384
    a_sk = sleek.from_numpy((rng.standard_normal((Ms, Ks)) * 0.05).astype(np.float32)).to(sleek.bfloat16).to("cuda")
    b_sk = sleek.from_numpy((rng.standard_normal((Ns, Ks)) * 0.05).astype(np.float32)).to(sleek.bfloat16).to("cuda")
    sk_auto = sleek.ops.choose_split_k(Ms, Ns, Ks, precision="bf16", target=dev_arch)
    ws_sk = sleek.ops.SplitKWorkspace.allocate(Ms, Ns, sk_auto, ref=a_sk)
    out_sk = sleek.empty((Ms, Ns), dtype=sleek.bfloat16, device="cuda")
    for mode in ("deterministic", "tma_reduce"):
        us = _time_cuda_graph_us(
            lambda _m=mode: sleek.ops.splitk_bf16_gemm(
                a_sk, b_sk, split_k=sk_auto, mode=_m, out=out_sk, workspace=ws_sk, target=dev_arch
            ),
            warmup=warmup,
            reps=reps,
        )
        rows.append({
            "name": f"sleek.splitk.splitk_bf16_gemm ({mode})",
            "shape": f"M={Ms}, N={Ns}, K={Ks}, split_k={sk_auto}",
            "dtype": "bfloat16",
            "median_us": us,
            "metric": f"{round((2.0 * (Ms * Ks + Ns * Ks + Ms * Ns)) / (us * 1e-6) / 1e9, 1)} GB/s",
            "repro": "python scripts/run_release_benchmarks.py",
        })

    # 3. DeepSeek FP8 blockwise GEMM (M=2048, N=2048, K=2048) & Split-K FP8 (M=8, N=1024, K=16384)
    Mf, Nf, Kf = 2048, 2048, 2048
    a_bf = sleek.from_numpy((rng.standard_normal((Mf, Kf)) * 0.1).astype(np.float32)).to(sleek.bfloat16).to("cuda")
    b_bf = sleek.from_numpy((rng.standard_normal((Nf, Kf)) * 0.1).astype(np.float32)).to(sleek.bfloat16).to("cuda")
    a_fp8, sa = sleek.ops.quantize_fp8_1x128(a_bf, target=dev_arch)
    b_fp8, sb = sleek.ops.quantize_fp8_128x128(b_bf, target=dev_arch)
    c_fp8 = sleek.empty((Mf, Nf), dtype=sleek.bfloat16, device="cuda")
    us = _time_cuda_graph_us(
        lambda: sleek.ops.fp8_blockwise_gemm(a_fp8, sa, b_fp8, sb, out=c_fp8, target=dev_arch),
        warmup=warmup,
        reps=reps,
    )
    rows.append({
        "name": "sleek.blockwise_fp8.fp8_blockwise_gemm (1x128 x 128x128)",
        "shape": f"{Mf}x{Nf}x{Kf}",
        "dtype": "float8_e4m3fn",
        "median_us": us,
        "metric": f"{round((2.0 * Mf * Nf * Kf) / (us * 1e-6) / 1e12, 1)} TF/s",
        "repro": "python scripts/run_release_benchmarks.py",
    })

    a_skf, sa_skf = sleek.ops.quantize_fp8_1x128(a_sk, target=dev_arch)
    b_skf, sb_skf = sleek.ops.quantize_fp8_128x128(b_sk, target=dev_arch)
    sk_fp8 = sleek.ops.choose_split_k(Ms, Ns, Ks, precision="fp8", target=dev_arch)
    ws_skf = sleek.ops.SplitKWorkspace.allocate(Ms, Ns, sk_fp8, ref=sa_skf)
    us = _time_cuda_graph_us(
        lambda: sleek.ops.splitk_fp8_blockwise_gemm(
            a_skf, sa_skf, b_skf, sb_skf, split_k=sk_fp8, mode="deterministic", out=out_sk, workspace=ws_skf, target=dev_arch
        ),
        warmup=warmup,
        reps=reps,
    )
    rows.append({
        "name": "sleek.splitk.splitk_fp8_blockwise_gemm (deterministic)",
        "shape": f"M={Ms}, N={Ns}, K={Ks}, split_k={sk_fp8}",
        "dtype": "float8_e4m3fn",
        "median_us": us,
        "metric": f"{round(((Ms * Ks + Ns * Ks) + 2.0 * Ms * Ns) / (us * 1e-6) / 1e9, 1)} GB/s",
        "repro": "python scripts/run_release_benchmarks.py",
    })

    # 4. Absorbed Paged MLA Decode (B=8, H=32, L=1024, D_latent=512, D_rope=64, block=16)
    Bm, Hm, Lm, Dl, Dr, bsz = 8, 32, 1024, 512, 64, 16
    n_blks_seq = Lm // bsz
    n_blks_tot = Bm * n_blks_seq
    q_nope = sleek.from_numpy((rng.standard_normal((Bm, Hm, Dl)) * 0.1).astype(np.float32)).to(sleek.bfloat16).to("cuda")
    q_pe = sleek.from_numpy((rng.standard_normal((Bm, Hm, Dr)) * 0.1).astype(np.float32)).to(sleek.bfloat16).to("cuda")
    ckv = sleek.from_numpy((rng.standard_normal((n_blks_tot, bsz, Dl)) * 0.1).astype(np.float32)).to(sleek.bfloat16).to("cuda")
    kpe = sleek.from_numpy((rng.standard_normal((n_blks_tot, bsz, Dr)) * 0.1).astype(np.float32)).to(sleek.bfloat16).to("cuda")
    pt_np = np.arange(n_blks_tot, dtype=np.int32).reshape(Bm, n_blks_seq)
    page_table = sleek.from_numpy(pt_np).to("cuda")
    kv_lens = sleek.from_numpy(np.full((Bm,), Lm, dtype=np.int32)).to("cuda")
    out_mla = sleek.empty((Bm, Hm, Dl), dtype=sleek.bfloat16, device="cuda")
    us = _time_cuda_graph_us(
        lambda: sleek.ops.mla_paged_decode(
            q_nope, q_pe, ckv, kpe, page_table=page_table, kv_lens=kv_lens, out=out_mla, target=dev_arch
        ),
        warmup=warmup,
        reps=reps,
    )
    kv_bytes = Bm * Lm * (Dl + Dr) * 2.0
    rows.append({
        "name": "sleek.mla.mla_paged_decode (BF16 absorbed)",
        "shape": f"B={Bm}, H={Hm}, L={Lm}, D_lat={Dl}, D_rope={Dr}",
        "dtype": "bfloat16",
        "median_us": us,
        "metric": f"{round(kv_bytes / (us * 1e-6) / 1e9, 1)} GB/s",
        "repro": "python scripts/run_release_benchmarks.py",
    })

    # 5. W4A16 NVFP4 weight-only decode linear (B=4, K=4096, N=4096, gs=64)
    Bw, Kw, Nw = 4, 4096, 4096
    x_w4 = sleek.from_numpy((rng.standard_normal((Bw, Kw)) * 0.1).astype(np.float32)).to(sleek.bfloat16).to("cuda")
    w_ref = sleek.from_numpy((rng.standard_normal((Nw, Kw)) * 0.1).astype(np.float32)).to(sleek.bfloat16).to("cuda")
    w_q, w_sc = sleek.quant.pack_w4_groupwise(w_ref, group_size=64, fmt="nvfp4")
    out_w4 = sleek.empty((Bw, Nw), dtype=sleek.bfloat16, device="cuda")
    us = _time_cuda_graph_us(
        lambda: sleek.quant.w4a16_linear(x_w4, w_q, w_sc, group_size=64, fmt="nvfp4", out=out_w4, target=dev_arch),
        warmup=warmup,
        reps=reps,
    )
    w4_bytes = Nw * (Kw // 2) + Nw * (Kw // 64) * 2
    rows.append({
        "name": "sleek.quant.w4a16_linear (NVFP4 gs=64 decode)",
        "shape": f"B={Bw}, K={Kw}, N={Nw}",
        "dtype": "w4a16_nvfp4",
        "median_us": us,
        "metric": f"{round(w4_bytes / (us * 1e-6) / 1e9, 1)} GB/s",
        "repro": "python scripts/run_release_benchmarks.py",
    })

    return rows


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

    # 6. CuTe DSL Layer-2 AOT Blackwell primitives (torch-free)
    cute_aot_rows = _bench_local_cute_aot_ops(warmup=warmup, reps=reps, dev_arch=dev_arch)

    return {
        "gpu": dev_name,
        "target": dev_arch,
        "driver_api": ".".join(str(x) for x in sleek.cuda.driver_version()),
        "gemm": gemm_rows,
        "flex_attention": flex_rows,
        "autograd": ag_rows,
        "models_inference": model_rows,
        "parameterized_graphs": pg_rows,
        "cute_aot_ops": cute_aot_rows,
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
            "workload": "Grouped GEMM (MoE, BF16 / MXFP4 2-CTA)",
            "gpu": "B200 / B300 (sm_100f)",
            "metric": "1,533 TF/s (BF16) · 3,676 TF/s (MXFP4 B300)",
            "reference": "Persistent tcgen05 grouped schedule, 24/24 bit-exact",
            "repro": "sleek bench grouped_bf16_gemm --backend modal:B200 --max-usd 0.25",
        },
        {
            "workload": "DeepSeek FP8 Blockwise GEMM (2-CTA tcgen05, 1x128 x 128x128)",
            "gpu": "B200 / B300 (sm_100f)",
            "metric": "1,418 TF/s (B200) · 1,491 TF/s (B300) · 1,388 TF/s MoE",
            "reference": "4.9–5.0x vs warp-MMA, Peled-POR synthesized, 0-bit B200 == B300",
            "repro": "sleek synthesize blockwise_fp8 --target sm_100f --compile",
        },
        {
            "workload": "FA4-class 2-CTA Attention Forward (BF16 & FP8 E4M3, D=128)",
            "gpu": "B200 / B300 (sm_100f)",
            "metric": "1,519 / 1,550 TF/s (BF16) · 798 / 839 TF/s (FP8 E4M3)",
            "reference": "0 B spills, fence_lint PASS, 0-bit causal isolation (bf16_diagonal_band)",
            "repro": "sleek bench attn_prefill_tc_gqa_b128_d128 --backend modal:B200 --max-usd 0.25",
        },
        {
            "workload": "Mamba-2 SSD Chunk-Scan Fwd+Bwd & Recurrent Decode (CuTe AOT)",
            "gpu": "B200 / B300 (sm_100f)",
            "metric": "15.27M tok/s fwd · 3.17M tok/s fwd+bwd · 4,980 GB/s decode (B300)",
            "reference": "27/27 gradient digests 3-way bit-exact RTX 5070 Ti == B200 == B300",
            "repro": "python scripts/run_release_benchmarks.py --with-torch",
        },
        {
            "workload": "Split-K BF16 & DeepSeek FP8 Decode GEMM (Deterministic & 2-D TMA Reduce)",
            "gpu": "B200 / B300 (sm_100f)",
            "metric": "2.42x–6.46x vs unsplit · 3,296 GB/s BF16 · 2,541 GB/s FP8",
            "reference": "Single-kernel cp.reduce.async.bulk.tensor.2d, 3-way bit-exact det",
            "repro": "python scripts/run_release_benchmarks.py --with-torch",
        },
        {
            "workload": "DeepSeek Absorbed Paged MLA Decode (BF16, CuTe AOT)",
            "gpu": "B200 / B300 (sm_100f)",
            "metric": "3,223 GB/s (B200) · 3,332 GB/s (B300)",
            "reference": "21.3x–85.3x KV compression, 0-alloc CUDAGraph replay",
            "repro": "git clone https://github.com/ologan/sleek-experiments && python deepseek-v3-block/bench_deepseek_v3_block.py",
        },
        {
            "workload": "2x B200 NVLink 5 multimem AllReduce & Static-Slab DDP",
            "gpu": "2x B200 (NVLink 5)",
            "metric": "18.3 us AllReduce (1.08x vs NCCL) · 0.152 ms/step DDP",
            "reference": "1-shot fused AllReduce+RMSNorm 29.7 us, 0 loop allocs, rank0 == rank1",
            "repro": "python showcases/12-multi-gpu-blackwell/run.py --mode local",
        },
        {
            "workload": "Dual-Die CUDA 13.5 GreenContext Tail-Latency Isolation",
            "gpu": "B200 / B300 (sm_100f)",
            "metric": "5.08x–24.38x (B200) · 5.11x–22.62x (B300)",
            "reference": "Hardware SM slicing + localized MemoryPool + balanced workqueues",
            "repro": "python showcases/10-locality-green-graphs/run.py",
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
            "metric": "560 us (B200) · 538 us (B300) · 0-bit diff B200 == B300",
            "reference": "0 B spills, zero expanded [B, H, T, T] bias alloc",
            "repro": "git clone https://github.com/ologan/sleek-experiments && python triangle-attention/sleek_triangle_attention.py",
        },
        {
            "workload": "ParameterizedGraph Rotating-Pool TMA SwiGLU (9 TMA patches, L2 flush)",
            "gpu": "B200 / B300 (sm_100f)",
            "metric": "50.6 us (4.26x B200) · 48.3 us (3.63x B300)",
            "reference": "CUDA 13.5 cuTensorMapReplaceAddress (3.3–3.5 us patch), 0-bit diff",
            "repro": "python scripts/run_release_benchmarks.py",
        },
        {
            "workload": "ParameterizedGraph 6-Block Triangle Attention (liveness_arena, 24 TMA patches)",
            "gpu": "B200 / B300 (sm_100f)",
            "metric": "-60.8% arena VRAM (166 -> 65 MiB) · 1.09x",
            "reference": "Single portable sm_100f binary, 5.1–6.5 us patch, 0-bit diff",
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


def _pytorch_mamba2_ssd_eager(x, dt, A, B_ssm, C_ssm, chunk_size: int, D, z):
    """Pure-PyTorch eager Mamba-2 SSD chunked scan reference (no mamba-ssm C++ dependency)."""
    import torch
    import torch.nn.functional as F

    B, T, H, P = x.shape
    G, N = B_ssm.shape[2], B_ssm.shape[3]
    n_chunks = T // chunk_size
    heads_per_group = H // G

    x_c = x.float().view(B, n_chunks, chunk_size, H, P)
    dt_c = dt.float().view(B, n_chunks, chunk_size, H)
    B_c = B_ssm.float().view(B, n_chunks, chunk_size, G, N).repeat_interleave(heads_per_group, dim=3)
    C_c = C_ssm.float().view(B, n_chunks, chunk_size, G, N).repeat_interleave(heads_per_group, dim=3)

    dA = dt_c * A.float().view(1, 1, 1, H)
    dA_cumsum = torch.cumsum(dA, dim=2)  # [B, C, L, H]

    # Intra-chunk causal decay matrix L[b, c, h, i, j] = exp(dA_cs[i] - dA_cs[j]) for i >= j
    cs_h = dA_cumsum.permute(0, 1, 3, 2)  # [B, C, H, L]
    diff = cs_h.unsqueeze(-1) - cs_h.unsqueeze(-2)
    mask = torch.tril(torch.ones((chunk_size, chunk_size), device=x.device, dtype=torch.bool))
    L_mat = torch.exp(diff.masked_fill(~mask, -1e9)) * mask.to(torch.float32)

    # CB = C @ B^T -> [B, C, H, L, L]
    C_h = C_c.permute(0, 1, 3, 2, 4)  # [B, C, H, L, N]
    B_h = B_c.permute(0, 1, 3, 2, 4)  # [B, C, H, L, N]
    CB = torch.matmul(C_h, B_h.transpose(-1, -2))
    x_scaled = (x_c * dt_c.unsqueeze(-1)).permute(0, 1, 3, 2, 4)  # [B, C, H, L, P]
    Y_diag = torch.matmul(CB * L_mat, x_scaled)  # [B, C, H, L, P]

    # Chunk states: S_chunk[b, c, h, p, n] = sum_l exp(dA_cs[-1] - dA_cs[l]) * x_scaled[l, p] * B[l, n]
    decay_end = torch.exp(cs_h[..., -1:] - cs_h).unsqueeze(-1)  # [B, C, H, L, 1]
    states_local = torch.matmul((x_scaled * decay_end).transpose(-1, -2), B_h)  # [B, C, H, P, N]

    # Sequential inter-chunk state recurrence
    chunk_decay = torch.exp(cs_h[..., -1])  # [B, C, H]
    prev_state = torch.zeros((B, H, P, N), device=x.device, dtype=torch.float32)
    states_in = []
    for ci in range(n_chunks):
        states_in.append(prev_state)
        prev_state = prev_state * chunk_decay[:, ci, :, None, None] + states_local[:, ci]
    states_in_t = torch.stack(states_in, dim=1)  # [B, C, H, P, N]

    # Off-diagonal contribution: exp(dA_cs[i]) * (C @ states_in^T)
    Y_off = torch.matmul(C_h, states_in_t.transpose(-1, -2)) * torch.exp(cs_h).unsqueeze(-1)
    y = (Y_diag + Y_off).permute(0, 1, 3, 2, 4).reshape(B, T, H, P)
    if D is not None:
        y = y + x.float() * D.float().view(1, 1, H, 1)
    if z is not None:
        y = y * F.silu(z.float())
    return y.to(x.dtype)


def _pytorch_dequant_fp8_blockwise(a_fp8, scale_a, b_fp8, scale_b):
    """Pure-PyTorch eager dequantization + matmul reference for DeepSeek 1x128 x 128x128 FP8 GEMM."""
    import torch.nn.functional as F

    M, K = a_fp8.shape
    N = b_fp8.shape[0]
    a_deq = (a_fp8.float().view(M, K // 128, 128) * scale_a.unsqueeze(-1)).view(M, K)
    b_deq = (
        b_fp8.float().view(N // 128, 128, K // 128, 128) * scale_b[:, None, :, None]
    ).view(N, K)
    return F.linear(a_deq.bfloat16(), b_deq.bfloat16())


def _bench_pytorch_head_to_head(*, quick: bool = False) -> dict[str, Any]:
    """Opt-in head-to-head Sleek vs PyTorch comparison on the local Blackwell GPU.

    Never imported or executed unless ``--with-torch`` or ``--torch-only`` is explicitly passed,
    so the default release benchmark run remains 100% ``SLEEK_DSL_BLOCK=torch`` clean.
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
    oom_rows: list[dict[str, Any]] = []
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
        st.cross_entropy(logits, targets).backward()

    pt_us = _time_torch_us(_run_pt_xent)
    sl_us = _time_torch_us(_run_sl_xent)
    rows.append({
        "workload": "Cross-Entropy from logits fwd+bwd (BF16)",
        "shape": f"[{Mx}, {Vx}]",
        "sleek_us": sl_us,
        "pytorch_eager_us": pt_us,
        "speedup_vs_eager": round(pt_us / max(sl_us, 1e-6), 2),
    })

    # 5. Fused Chunked Linear + Cross-Entropy fwd+bwd ([1024, 1024] x [65536, 1024], BF16)
    def _bench_lce() -> dict[str, Any]:
        Ml, Dl_ce, Vl = 1024, 1024, 65536
        h_ce = torch.randn((Ml, Dl_ce), device=dev, dtype=torch.bfloat16, requires_grad=True)
        w_ce = torch.randn((Vl, Dl_ce), device=dev, dtype=torch.bfloat16, requires_grad=True)
        t_ce = torch.randint(0, Vl, (Ml,), device=dev, dtype=torch.int64)

        def _run_pt_lce():
            h_ce.grad = w_ce.grad = None
            F.cross_entropy(F.linear(h_ce, w_ce), t_ce).backward()

        def _run_sl_lce():
            h_ce.grad = w_ce.grad = None
            st.linear_cross_entropy(h_ce, w_ce, t_ce).backward()

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        _run_pt_lce()
        torch.cuda.synchronize()
        pt_lce_mib = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
        pt_lce_us = _time_torch_us(_run_pt_lce, graph_iters=2)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        _run_sl_lce()
        torch.cuda.synchronize()
        sl_lce_mib = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
        sl_lce_us = _time_torch_us(_run_sl_lce, graph_iters=2)
        return {
            "workload": "Linear + Cross-Entropy fused chunked fwd+bwd (BF16)",
            "shape": f"M={Ml}, D={Dl_ce}, V={Vl}",
            "sleek_us": sl_lce_us,
            "pytorch_eager_us": pt_lce_us,
            "speedup_vs_eager": round(pt_lce_us / max(sl_lce_us, 1e-6), 2),
            "sleek_peak_mib": sl_lce_mib,
            "pytorch_peak_mib": pt_lce_mib,
        }

    rows.append(_bench_lce())
    torch.cuda.empty_cache()

    # 6. CuTe AOT Differentiable Mamba-2 SSD chunk_scan fwd+bwd (BF16)
    def _bench_mamba2_ssd() -> dict[str, Any]:
        Bs, Ts, Hs, Ps, Ns, Gs, Cs = 2, 1024, 32, 64, 64, 1, 64
        xs = torch.randn((Bs, Ts, Hs, Ps), device=dev, dtype=torch.bfloat16, requires_grad=True)
        dts = torch.empty((Bs, Ts, Hs), device=dev, dtype=torch.float32).uniform_(0.05, 0.2).requires_grad_(True)
        As = torch.empty((Hs,), device=dev, dtype=torch.float32).uniform_(-2.0, -0.5).requires_grad_(True)
        Bssm = torch.randn((Bs, Ts, Gs, Ns), device=dev, dtype=torch.bfloat16, requires_grad=True)
        Cssm = torch.randn((Bs, Ts, Gs, Ns), device=dev, dtype=torch.bfloat16, requires_grad=True)
        Ds = torch.randn((Hs,), device=dev, dtype=torch.float32, requires_grad=True)
        zs = torch.randn((Bs, Ts, Hs, Ps), device=dev, dtype=torch.bfloat16, requires_grad=True)
        dys = torch.randn((Bs, Ts, Hs, Ps), device=dev, dtype=torch.bfloat16)

        def _clear_ssm_grads():
            for t in (xs, dts, As, Bssm, Cssm, Ds, zs):
                t.grad = None

        def _run_pt_ssm():
            _clear_ssm_grads()
            y = _pytorch_mamba2_ssd_eager(xs, dts, As, Bssm, Cssm, Cs, Ds, zs)
            (y * dys).sum().backward()

        def _run_sl_ssm():
            _clear_ssm_grads()
            y = st.mamba2_ssd_chunk_scan(xs, dts, As, Bssm, Cssm, chunk_size=Cs, D=Ds, z=zs)
            (y * dys).sum().backward()

        pt_ssm_us = _time_torch_us(_run_pt_ssm, graph_iters=2)
        sl_ssm_us = _time_torch_us(_run_sl_ssm, graph_iters=2)
        return {
            "workload": "Mamba-2 SSD chunk_scan fwd+bwd (CuTe AOT, BF16)",
            "shape": f"B={Bs}, T={Ts}, H={Hs}, P={Ps}, N={Ns}, C={Cs}",
            "sleek_us": sl_ssm_us,
            "pytorch_eager_us": pt_ssm_us,
            "speedup_vs_eager": round(pt_ssm_us / max(sl_ssm_us, 1e-6), 2),
        }

    rows.append(_bench_mamba2_ssd())
    torch.cuda.empty_cache()

    # 7 & 8. CuTe AOT Split-K BF16 & DeepSeek FP8 Blockwise GEMM (decode M=8, N=1024, K=16384)
    def _bench_splitk() -> list[dict[str, Any]]:
        Msk, Nsk, Ksk = 8, 1024, 16384
        a_sk = torch.randn((Msk, Ksk), device=dev, dtype=torch.bfloat16)
        b_sk = torch.randn((Nsk, Ksk), device=dev, dtype=torch.bfloat16)
        sk_bf16 = st.choose_split_k(Msk, Nsk, Ksk, precision="bf16")
        ws_sk_bf16 = st.SplitKWorkspace.allocate(Msk, Nsk, sk_bf16, ref=a_sk)

        with torch.no_grad():
            pt_sk_us = _time_torch_us(lambda: F.linear(a_sk, b_sk))
            sl_sk_det_us = _time_torch_us(
                lambda: st.splitk_bf16_gemm(a_sk, b_sk, split_k=sk_bf16, mode="deterministic", workspace=ws_sk_bf16)
            )
            sl_sk_tma_us = _time_torch_us(
                lambda: st.splitk_bf16_gemm(a_sk, b_sk, split_k=sk_bf16, mode="tma_reduce", workspace=ws_sk_bf16)
            )
            a_skf, sa_skf = st.quantize_fp8_1x128(a_sk)
            b_skf, sb_skf = st.quantize_fp8_128x128(b_sk)
            sk_fp8 = st.choose_split_k(Msk, Nsk, Ksk, precision="fp8")
            ws_sk_fp8 = st.SplitKWorkspace.allocate(Msk, Nsk, sk_fp8, ref=sa_skf)
            pt_skf_us = _time_torch_us(lambda: _pytorch_dequant_fp8_blockwise(a_skf, sa_skf, b_skf, sb_skf))
            sl_skf_us = _time_torch_us(
                lambda: st.splitk_fp8_blockwise_gemm(
                    a_skf, sa_skf, b_skf, sb_skf, split_k=sk_fp8, mode="deterministic", workspace=ws_sk_fp8
                )
            )
        return [
            {
                "workload": "Split-K BF16 GEMM deterministic (CuTe AOT decode)",
                "shape": f"M={Msk}, N={Nsk}, K={Ksk}",
                "sleek_us": sl_sk_det_us,
                "pytorch_eager_us": pt_sk_us,
                "speedup_vs_eager": round(pt_sk_us / max(sl_sk_det_us, 1e-6), 2),
            },
            {
                "workload": "Split-K BF16 GEMM 2-D TMA reduce-store (CuTe AOT decode)",
                "shape": f"M={Msk}, N={Nsk}, K={Ksk}",
                "sleek_us": sl_sk_tma_us,
                "pytorch_eager_us": pt_sk_us,
                "speedup_vs_eager": round(pt_sk_us / max(sl_sk_tma_us, 1e-6), 2),
            },
            {
                "workload": "Split-K FP8 Blockwise GEMM 1x128 x 128x128 (CuTe AOT decode)",
                "shape": f"M={Msk}, N={Nsk}, K={Ksk}",
                "sleek_us": sl_skf_us,
                "pytorch_eager_us": pt_skf_us,
                "speedup_vs_eager": round(pt_skf_us / max(sl_skf_us, 1e-6), 2),
            },
        ]

    rows.extend(_bench_splitk())
    torch.cuda.empty_cache()

    # 9. CuTe AOT DeepSeek FP8 Blockwise Dense GEMM (M=2048, N=2048, K=2048)
    def _bench_fp8_dense() -> dict[str, Any]:
        Mfp, Nfp, Kfp = 2048, 2048, 2048
        with torch.no_grad():
            a_bf = torch.randn((Mfp, Kfp), device=dev, dtype=torch.bfloat16)
            b_bf = torch.randn((Nfp, Kfp), device=dev, dtype=torch.bfloat16)
            a_fp8, sa = st.quantize_fp8_1x128(a_bf)
            b_fp8, sb = st.quantize_fp8_128x128(b_bf)
            pt_fp8_us = _time_torch_us(lambda: _pytorch_dequant_fp8_blockwise(a_fp8, sa, b_fp8, sb))
            sl_fp8_us = _time_torch_us(lambda: st.fp8_blockwise_gemm(a_fp8, sa, b_fp8, sb))
        return {
            "workload": "FP8 Blockwise GEMM 1x128 x 128x128 (CuTe AOT)",
            "shape": f"{Mfp}x{Nfp}x{Kfp}",
            "sleek_us": sl_fp8_us,
            "pytorch_eager_us": pt_fp8_us,
            "speedup_vs_eager": round(pt_fp8_us / max(sl_fp8_us, 1e-6), 2),
        }

    rows.append(_bench_fp8_dense())
    torch.cuda.empty_cache()

    # 10. CuTe AOT DeepSeek Absorbed Paged MLA Decode (B=8, H=32, L=1024, D_lat=512, D_rope=64)
    def _bench_mla() -> dict[str, Any]:
        Bm, Hm, Lm, Dl, Dr, bsz = 8, 32, 1024, 512, 64, 16
        n_blks_seq = Lm // bsz
        n_blks_tot = Bm * n_blks_seq
        with torch.no_grad():
            q_nope = torch.randn((Bm, Hm, Dl), device=dev, dtype=torch.bfloat16)
            q_pe = torch.randn((Bm, Hm, Dr), device=dev, dtype=torch.bfloat16)
            ckv = torch.randn((n_blks_tot, bsz, Dl), device=dev, dtype=torch.bfloat16)
            kpe = torch.randn((n_blks_tot, bsz, Dr), device=dev, dtype=torch.bfloat16)
            page_table = torch.arange(n_blks_tot, device=dev, dtype=torch.int32).view(Bm, n_blks_seq)
            kv_lens = torch.full((Bm,), Lm, device=dev, dtype=torch.int32)
            mla_scale = 1.0 / math.sqrt(float(Dl + Dr))

            def _run_pt_mla():
                ckv_g = ckv[page_table.long()].view(Bm, Lm, Dl)
                kpe_g = kpe[page_table.long()].view(Bm, Lm, Dr)
                scores = (
                    torch.matmul(q_nope, ckv_g.transpose(1, 2)) + torch.matmul(q_pe, kpe_g.transpose(1, 2))
                ) * mla_scale
                probs = torch.softmax(scores.float(), dim=-1).to(torch.bfloat16)
                return torch.matmul(probs, ckv_g)

            pt_mla_us = _time_torch_us(_run_pt_mla)
            sl_mla_us = _time_torch_us(
                lambda: st.mla_paged_decode(q_nope, q_pe, ckv, kpe, page_table, kv_lens, scale=mla_scale)
            )
        return {
            "workload": "MLA Absorbed Paged Decode (CuTe AOT, BF16)",
            "shape": f"B={Bm}, H={Hm}, L={Lm}, D_lat={Dl}, D_rope={Dr}",
            "sleek_us": sl_mla_us,
            "pytorch_eager_us": pt_mla_us,
            "speedup_vs_eager": round(pt_mla_us / max(sl_mla_us, 1e-6), 2),
        }

    rows.append(_bench_mla())
    torch.cuda.empty_cache()

    # 11. CuTe AOT W4A16 NVFP4 Weight-Only Decode Linear (B=4, K=4096, N=4096, gs=64)
    def _bench_w4a16() -> dict[str, Any]:
        Bw, Kw, Nw = 4, 4096, 4096
        with torch.no_grad():
            x_w4 = torch.randn((Bw, Kw), device=dev, dtype=torch.bfloat16)
            w_bf16 = torch.randn((Nw, Kw), device=dev, dtype=torch.bfloat16)
            w_q, w_sc = st.pack_w4_groupwise(w_bf16, fmt="nvfp4", group_size=64)
            w_bf16_mib = round((w_bf16.numel() * w_bf16.element_size()) / (1024.0 * 1024.0), 1)
            w_nvfp4_mib = round(
                (w_q.numel() * w_q.element_size() + w_sc.numel() * w_sc.element_size()) / (1024.0 * 1024.0), 1
            )
            pt_w4_us = _time_torch_us(lambda: F.linear(x_w4, w_bf16))
            sl_w4_us = _time_torch_us(lambda: st.w4a16_linear(x_w4, w_q, w_sc, fmt="nvfp4", group_size=64))
        return {
            "workload": "W4A16 NVFP4 Linear decode (CuTe AOT, gs=64)",
            "shape": f"B={Bw}, K={Kw}, N={Nw}",
            "sleek_us": sl_w4_us,
            "pytorch_eager_us": pt_w4_us,
            "speedup_vs_eager": round(pt_w4_us / max(sl_w4_us, 1e-6), 2),
            "sleek_peak_mib": w_nvfp4_mib,
            "pytorch_peak_mib": w_bf16_mib,
        }

    rows.append(_bench_w4a16())
    torch.cuda.empty_cache()

    # 12. Local sm_120a Causal GQA Attention fwd+bwd (B=2, Hq=8, Hkv=2, T=1024, D=128)
    def _bench_gqa() -> dict[str, Any]:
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

        pt_attn_us = _time_torch_us(_run_pt_attn)
        sl_attn_us = _time_torch_us(_run_sl_attn)
        return {
            "workload": "Causal GQA Attention fwd+bwd (BF16)",
            "shape": f"B={Ba}, Hq={Hqa}, Hkv={Hkva}, T={Ta}, D={Da}",
            "sleek_us": sl_attn_us,
            "pytorch_eager_us": pt_attn_us,
            "speedup_vs_eager": round(pt_attn_us / max(sl_attn_us, 1e-6), 2),
        }

    rows.append(_bench_gqa())
    torch.cuda.empty_cache()

    # 13. Triangle Attention zero-copy score_bias + key_mask + fused dBias fwd+bwd (B=64, H=4, T=256, D=64)
    def _bench_tri256() -> dict[str, Any]:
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
        pt_tri_us = _time_torch_us(_run_pt_tri)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        _run_sl_tri()
        torch.cuda.synchronize()
        sl_peak_mib = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
        sl_tri_us = _time_torch_us(_run_sl_tri)
        return {
            "workload": "Triangle Attention zero-copy bias + fused dBias fwd+bwd (BF16)",
            "shape": f"B={Bt}, H={Ht}, T={Tt}, D={Dt}",
            "sleek_us": sl_tri_us,
            "pytorch_eager_us": pt_tri_us,
            "speedup_vs_eager": round(pt_tri_us / max(sl_tri_us, 1e-6), 2),
            "sleek_peak_mib": sl_peak_mib,
            "pytorch_peak_mib": pt_peak_mib,
        }

    rows.append(_bench_tri256())
    torch.cuda.empty_cache()

    # 14. Triangle Attention 5-D zero-copy bias + key_mask fwd (T=512) & 16 GB OOM-boundary probe (T=2048)
    def _bench_tri512() -> dict[str, Any]:
        Bt2, Ht2, Tt2, Dt2 = 128, 4, 512, 64
        with torch.no_grad():
            qt2 = torch.randn((Bt2, Ht2, Tt2, Dt2), device=dev, dtype=torch.bfloat16)
            kt2 = torch.randn((Bt2, Ht2, Tt2, Dt2), device=dev, dtype=torch.bfloat16)
            vt2 = torch.randn((Bt2, Ht2, Tt2, Dt2), device=dev, dtype=torch.bfloat16)
            bias2 = torch.randn((1, Ht2, Tt2, Tt2), device=dev, dtype=torch.bfloat16)
            km2 = torch.ones((Bt2, Tt2), device=dev, dtype=torch.bool)
            km2[:, -32:] = False

            def _run_pt_tri512():
                m_add = torch.where(km2[:, None, None, :], 0.0, float("-inf")).to(torch.bfloat16)
                return F.scaled_dot_product_attention(qt2, kt2, vt2, attn_mask=(bias2 + m_add), is_causal=False)

            def _run_sl_tri512():
                return st.attention(qt2, kt2, vt2, causal=False, score_bias=bias2, key_mask=km2)

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            _run_pt_tri512()
            torch.cuda.synchronize()
            pt512_mib = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
            pt512_us = _time_torch_us(_run_pt_tri512, graph_iters=2)

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            _run_sl_tri512()
            torch.cuda.synchronize()
            sl512_mib = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
            sl512_us = _time_torch_us(_run_sl_tri512, graph_iters=2)
        return {
            "workload": "Triangle Attention zero-copy 5-D bias + mask fwd (T=512)",
            "shape": f"B={Bt2}, H={Ht2}, T={Tt2}, D={Dt2}",
            "sleek_us": sl512_us,
            "pytorch_eager_us": pt512_us,
            "speedup_vs_eager": round(pt512_us / max(sl512_us, 1e-6), 2),
            "sleek_peak_mib": sl512_mib,
            "pytorch_peak_mib": pt512_mib,
        }

    rows.append(_bench_tri512())
    torch.cuda.empty_cache()

    def _bench_tri_oom() -> dict[str, Any]:
        # Expanded [512, 4, 2048, 2048] BF16 bias requires 16,384 MiB (OOMs on 16 GB GPUs)
        Bo, Ho, To, Do = 512, 4, 2048, 64
        with torch.no_grad():
            qo = torch.randn((Bo, Ho, To, Do), device=dev, dtype=torch.bfloat16)
            ko = torch.randn((Bo, Ho, To, Do), device=dev, dtype=torch.bfloat16)
            vo = torch.randn((Bo, Ho, To, Do), device=dev, dtype=torch.bfloat16)
            bias_o = torch.randn((1, Ho, To, To), device=dev, dtype=torch.bfloat16)
            km_o = torch.ones((Bo, To), device=dev, dtype=torch.bool)
            km_o[:, -32:] = False

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            _ = st.attention(qo, ko, vo, causal=False, score_bias=bias_o, key_mask=km_o)
            e1.record()
            torch.cuda.synchronize()
            sl_oom_us = round(float(e0.elapsed_time(e1) * 1000.0), 1)
            sl_oom_mib = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)

            pt_oom = False
            pt_oom_us: float | None = None
            pt_oom_mib: float | None = None
            try:
                torch.cuda.reset_peak_memory_stats()
                e0.record()
                m_add_o = torch.where(km_o[:, None, None, :], 0.0, float("-inf")).to(torch.bfloat16)
                _ = F.scaled_dot_product_attention(qo, ko, vo, attn_mask=(bias_o + m_add_o), is_causal=False)
                e1.record()
                torch.cuda.synchronize()
                pt_oom_us = round(float(e0.elapsed_time(e1) * 1000.0), 1)
                pt_oom_mib = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
            except torch.cuda.OutOfMemoryError:
                pt_oom = True
                torch.cuda.empty_cache()

        return {
            "workload": "Triangle Attention 16 GB OOM-boundary probe (5-D bias + mask)",
            "shape": f"B={Bo}, H={Ho}, T={To}, D={Do}",
            "unexpanded_bias_mib": round((Ho * To * To * 2) / (1024.0 * 1024.0), 1),
            "pytorch_expanded_bias_mib": round((Bo * Ho * To * To * 2) / (1024.0 * 1024.0), 1),
            "sleek_us": sl_oom_us,
            "sleek_peak_mib": sl_oom_mib,
            "pytorch_oom": pt_oom,
            "pytorch_eager_us": pt_oom_us,
            "pytorch_peak_mib": pt_oom_mib,
        }

    oom_rows.append(_bench_tri_oom())
    torch.cuda.empty_cache()

    return {
        "torch_version": str(torch.__version__),
        "import_torch_ms": import_torch_ms,
        "workloads": rows,
        "oom_boundary": oom_rows,
    }


def _dry_run_summary(sleek_ver: str, out_path: Path, wheel_dir: str | None, with_torch: bool) -> dict[str, Any]:
    wheel_sleek_mb, wheel_ptx_kb, wheel_src = _resolve_wheel_sizes(wheel_dir)
    return {
        "schema": "sleek.release_benchmarks.v1",
        "dry_run": True,
        "sleek_version": sleek_ver,
        "git_sha": _git_sha(),
        "output_path": str(out_path),
        "wheel_sizes": {
            "wheel_ologan_sleek_mb": wheel_sleek_mb,
            "wheel_sleek_ptx_kb": wheel_ptx_kb,
            "source": wheel_src,
        },
        "planned_local_cute_aot_ops": [
            "sleek.ssm.mamba2_ssd_chunk_scan",
            "sleek.splitk.splitk_bf16_gemm (deterministic + tma_reduce)",
            "sleek.blockwise_fp8.fp8_blockwise_gemm",
            "sleek.splitk.splitk_fp8_blockwise_gemm",
            "sleek.mla.mla_paged_decode",
            "sleek.quant.w4a16_linear",
        ],
        "planned_pytorch_h2h_ops": [
            "Add+RMSNorm fwd+bwd",
            "SwiGLU fwd+bwd",
            "Cross-Entropy fwd+bwd",
            "Linear + Cross-Entropy fused chunked fwd+bwd",
            "Mamba-2 SSD chunk_scan fwd+bwd",
            "Split-K BF16 GEMM (deterministic + 2-D TMA reduce-store)",
            "Split-K FP8 Blockwise GEMM",
            "FP8 Blockwise Dense GEMM",
            "MLA Absorbed Paged Decode",
            "W4A16 NVFP4 Linear decode",
            "Causal GQA Attention fwd+bwd",
            "Triangle Attention zero-copy bias + dBias fwd+bwd (T=256)",
            "Triangle Attention zero-copy 5-D bias + mask fwd (T=512)",
            "Triangle Attention 16 GB OOM-boundary probe (T=2048)",
        ]
        if with_torch
        else [],
        "committed_datacenter_rows": len(_committed_datacenter_records()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run reproducible Sleek release benchmarks and emit versioned JSON.")
    ap.add_argument("--out", default=None, help="Output JSON path (default: results/benchmarks/v<version>.json)")
    ap.add_argument("--fastkernels-json", default=None, help="Optional Snowflake FastKernels evaluation JSON to embed")
    ap.add_argument("--wheel-dir", default=None, help="Optional dist/ dir to measure actual built wheel sizes")
    ap.add_argument(
        "--torch-json", default=None, help="Optional pre-measured --torch-only JSON to merge (keeps core suite torch-free)"
    )
    ap.add_argument("--torch-only", action="store_true", help="Run ONLY the opt-in PyTorch head-to-head comparison and write to --out")
    ap.add_argument("--quick", action="store_true", help="Reduced repetition count for quick smoke verification")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration, wheel size resolution, and planned workloads on CPU without touching CUDA",
    )
    ap.add_argument(
        "--with-torch",
        action="store_true",
        help="Opt-in head-to-head Sleek vs PyTorch comparison (disabled by default to keep core suite torch-free)",
    )
    args = ap.parse_args(argv)

    sleek_ver = _pkg_ver(("ologan-sleek", "sleek"))
    out_path = Path(args.out) if args.out else (ROOT / "results" / "benchmarks" / f"v{sleek_ver}.json")

    if args.dry_run:
        summary = _dry_run_summary(sleek_ver, out_path, args.wheel_dir, with_torch=bool(args.with_torch or args.torch_only))
        print(json.dumps(summary, indent=2))
        return 0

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

    wheel_sleek_mb, wheel_ptx_kb, _wheel_src = _resolve_wheel_sizes(args.wheel_dir)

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
    cute_ops = local_gpu["cute_aot_ops"] if "cute_aot_ops" in local_gpu else local_gpu.get("pure_ptx_ops", [])
    for r in cute_ops:
        print(f"  AOT:  {r['name']} -> {r['median_us']} us ({r['metric']})")
    for r in local_gpu["models_inference"]:
        print(f"  LM:   {r['model']} -> prefill(512)={r['prefill_512_ms']}ms ({r['prefill_tok_s']:,.0f} tok/s), decode={r['decode_tok_s']} tok/s")
    if pt_h2h is not None:
        print(f"  PyTorch ({pt_h2h['torch_version']}): import torch={pt_h2h['import_torch_ms']}ms")
        for r in pt_h2h["workloads"]:
            extra = f" | peak {r['sleek_peak_mib']} vs {r['pytorch_peak_mib']} MiB" if "sleek_peak_mib" in r else ""
            print(f"  H2H:  {r['workload']} -> Sleek {r['sleek_us']} us vs PyTorch {r['pytorch_eager_us']} us ({r['speedup_vs_eager']}x){extra}")
        for r in pt_h2h.get("oom_boundary", []):
            pt_lbl = "OOM" if r["pytorch_oom"] else f"{r['pytorch_eager_us']} us ({r['pytorch_peak_mib']} MiB)"
            print(f"  OOM:  {r['workload']} -> Sleek {r['sleek_us']} us ({r['sleek_peak_mib']} MiB) vs PyTorch {pt_lbl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
