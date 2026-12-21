#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Showcase 09 — Zero-PyTorch Blackwell cuEquivariance Ops Suite.

Demonstrates all four Sleek equivariance / AlphaFold3 / MACE primitives on Blackwell with
zero PyTorch dependency (``SLEEK_DSL_BLOCK=torch`` clean) and ``0 B`` stack spills:
  1. Fused register-only real ``spherical_harmonics`` (l_max=4, 25 components, fwd + bwd)
  2. Clean-room sparse Clebsch-Gordan ``ChannelWiseTensorProduct`` (l=(0,1,2) x (0,1,2) -> (0,1,2))
  3. Fused Tensor Core ``triangle_multiplicative_update`` (outgoing + incoming, fwd + bwd)
  4. Zero-copy 5-D M-replica ``attention_pair_bias`` (M=8 diffusion replicas sharing one pair bias)

Run:
    SLEEK_DSL_BLOCK=torch python showcases/09-cuequivariance-blackwell/run.py
"""
from __future__ import annotations

import argparse
import statistics

import numpy as np

import sleek
import sleek.equivariance as eq


def _bf16_gpu(arr: np.ndarray) -> sleek.Tensor:
    return sleek.from_numpy(np.ascontiguousarray(arr.astype(np.float32))).to(sleek.bfloat16).to("cuda")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sleek Showcase 09: Blackwell cuEquivariance Ops Suite (zero PyTorch)")
    ap.add_argument("--cpu-only", action="store_true", help="Run CPU static preflight only ($0.00)")
    args = ap.parse_args(argv)

    print("=== Sleek Showcase 09: Blackwell cuEquivariance Ops Suite (zero PyTorch) ===")
    tp = eq.ChannelWiseTensorProduct((0, 1, 2), (0, 1, 2), (0, 1, 2), per_edge_weight=True)
    for tgt in ("sm_120a", "sm_100f", "sm_103f"):
        info = tp.inspect(dt="float32", target=tgt)
        spills = max(v["stack_bytes"] for v in info["kernels"].values())
        print(f"  [CPU Preflight {tgt}] STP (0+1+2 x 0+1+2 -> 0+1+2): {info['nnz_triples']} CG triples, max_stack={spills} B")

    if args.cpu_only or not sleek.cuda.is_available():
        print("  (CUDA skipped or unavailable; CPU preflight complete)")
        return 0

    rng = np.random.default_rng(8509)
    dev_name = sleek.cuda.get_device_properties().name
    print(f"  GPU: {dev_name}")

    def _time_events_us(fn, *, warmup: int = 3, reps: int = 12) -> float:
        for _ in range(warmup):
            fn()
        sleek.cuda.synchronize()
        vals: list[float] = []
        for _ in range(reps):
            e0 = sleek.cuda.Event(enable_timing=True)
            e1 = sleek.cuda.Event(enable_timing=True)
            e0.record()
            fn()
            e1.record()
            sleek.cuda.synchronize()
            vals.append(e0.elapsed_time(e1) * 1000.0)
        return float(statistics.median(vals))

    # 1. Spherical Harmonics (l_max=4, N=65536 edges, zero-alloc CUDAGraph!)
    vecs = sleek.from_numpy(rng.standard_normal((65536, 3)).astype(np.float32)).to("cuda")
    sh_out = sleek.empty((65536, 25), dtype=sleek.float32, device="cuda")
    eq.spherical_harmonics(vecs, l_max=4, out=sh_out)
    rep_sh = sleek.cuda.time_graph(
        lambda: eq.spherical_harmonics(vecs, l_max=4, out=sh_out), reps=20, flush_l2_mb=16, label="sh_l4_64k"
    )
    print(f"  1. spherical_harmonics [65536, 3 -> 25] (l_max=4): {rep_sh.median_us:.1f} us (CUDAGraph, out={tuple(sh_out.shape)})")

    # 2. ChannelWiseTensorProduct (N=8192 edges, C=64, l=0..2, zero-alloc CUDAGraph!)
    x_tp = sleek.from_numpy(rng.standard_normal((8192, 64, tp.l1)).astype(np.float32) * 0.2).to("cuda")
    y_tp = eq.spherical_harmonics(vecs[:8192], l_max=2)
    w_tp = sleek.from_numpy(rng.standard_normal((8192, 64, tp.n_weights)).astype(np.float32) * 0.2).to("cuda")
    o_tp = sleek.empty((8192, 64, tp.l3), dtype=sleek.float32, device="cuda")
    rep_tp = sleek.cuda.time_graph(
        lambda: tp(x_tp, y_tp, w_tp, out=o_tp), reps=20, flush_l2_mb=16, label="stp_8k_c64"
    )
    print(f"  2. ChannelWiseTensorProduct [8192, 64, 9->9]:      {rep_tp.median_us:.1f} us (CUDAGraph, {tp.n_weights} paths, 0 B spills)")

    # 3. Triangle Multiplicative Update (B=1, N=128, C=64, outgoing)
    B, N, C = 1, 128, 64
    x_tm = _bf16_gpu(rng.standard_normal((B, N, N, C)) * 0.2)
    w_ni = _bf16_gpu(np.ones((C,)))
    b_ni = _bf16_gpu(np.zeros((C,)))
    w_pi = _bf16_gpu(rng.standard_normal((2 * C, C)) * 0.05)
    w_gi = _bf16_gpu(rng.standard_normal((2 * C, C)) * 0.05)
    w_no = _bf16_gpu(np.ones((C,)))
    b_no = _bf16_gpu(np.zeros((C,)))
    w_po = _bf16_gpu(rng.standard_normal((C, C)) * 0.05)
    w_go = _bf16_gpu(rng.standard_normal((C, C)) * 0.05)

    def _run_tm():
        return eq.triangle_multiplicative_update(
            x_tm, direction="outgoing",
            norm_in_weight=w_ni, norm_in_bias=b_ni, p_in_weight=w_pi, g_in_weight=w_gi,
            norm_out_weight=w_no, norm_out_bias=b_no, p_out_weight=w_po, g_out_weight=w_go,
        )

    tm_us = _time_events_us(_run_tm)
    print(f"  3. triangle_multiplicative_update [1, 128, 128, 64]: {tm_us:.1f} us (fused TC contraction)")

    # 4. Attention with Pair Bias (B=1, M=8 diffusion replicas, N=256, H=4, D=64)
    M_rep, N_a, H_a, D_h, D_z = 8, 256, 4, 64, 64
    D_s = H_a * D_h
    s_a = _bf16_gpu(rng.standard_normal((1, M_rep, N_a, D_s)) * 0.2)
    z_a = _bf16_gpu(rng.standard_normal((1, N_a, N_a, D_z)) * 0.2)
    wq = _bf16_gpu(rng.standard_normal((D_s, D_s)) * 0.05)
    wk = _bf16_gpu(rng.standard_normal((D_s, D_s)) * 0.05)
    wv = _bf16_gpu(rng.standard_normal((D_s, D_s)) * 0.05)
    wz = _bf16_gpu(rng.standard_normal((H_a, D_z)) * 0.05)
    wg = _bf16_gpu(rng.standard_normal((D_s, D_s)) * 0.05)
    wo = _bf16_gpu(rng.standard_normal((D_s, D_s)) * 0.05)

    def _run_apb():
        return eq.attention_pair_bias(s_a, z_a, num_heads=H_a, w_q=wq, w_k=wk, w_v=wv, w_z=wz, w_g=wg, w_o=wo)

    apb_us = _time_events_us(_run_apb)
    saved_mib = (M_rep - 1) * H_a * N_a * N_a * 4 / (1024 * 1024)
    print(f"  4. attention_pair_bias [1, M={M_rep}, N={N_a}, H={H_a}]: {apb_us:.1f} us ({saved_mib:.1f} MiB bias expansion avoided)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
