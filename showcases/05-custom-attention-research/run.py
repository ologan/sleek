#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Showcase 5: Custom Attention Research on Blackwell — Concise 3-Tier Reuse.

  - Tier 1 (``AttentionVariant`` + ``attention_shape``): Gemma Softcap+Sink and ALiBi in 6 lines.
  - Tier 2 (``auto_attention_schedule``): Sleek synthesizes & Peled-POR-proves a Sigmoid Attention
    Blackwell CTA schedule from algorithmic intent (no manual warps/TMEM/barriers).
  - Tier 3 (``ExternalKernel.from_cute``): Hand-written CuTe DSL Sigmoid Attention batched with
    Tier-1 variants into ONE local or Modal B200/B300 container via ``sleek.remote``.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from sleek.dsl.arch import describe_target
from sleek.dsl.attention import AttentionVariant, attention_shape, log2
from sleek.dsl.external import ExternalKernel
from sleek.dsl.inspect import format_inspection_report, inspect_artifact
from sleek.dsl.schedule import auto_attention_bwd_schedule, auto_attention_schedule, summarize_schedule
from sleek.remote import Executor, compile_attention_bwd_aot, compile_program_aot, preflight_attention_bwd


# --------------------------------------------------------------------------- Tier 3: Custom Sigmoid Attention
def build_sigmoid_attn_host():
    """Return a clean-room causal Sigmoid Self-Attention @cute.jit host launcher (D=64)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    @cute.kernel
    def _k(q: cute.Tensor, k: cute.Tensor, v: cute.Tensor, o: cute.Tensor,
           t_len: cutlass.Int32, tkv: cutlass.Int32, h_q: cutlass.Int32, h_kv: cutlass.Int32,
           scale: cutlass.Float32, bias: cutlass.Float32):
        I32, F32 = cutlass.Int32, cutlass.Float32
        tid, _, _ = cute.arch.thread_idx()
        qi, h, _ = cute.arch.block_idx()
        if qi < t_len and h < h_q and tid < I32(64):
            q_col, kv_col = h * I32(64) + tid, (h // (h_q // h_kv)) * I32(64) + tid
            q_val, acc = q[qi, q_col], F32(0.0)
            s = cutlass.utils.SmemAllocator().allocate_tensor(F32, cute.make_layout((64,)), byte_alignment=16)
            for kj in range(I32(0), cutlass.min(qi + I32(1), tkv), I32(1)):
                s[tid] = q_val * k[kj, kv_col]
                cute.arch.barrier()
                for stride in cutlass.range_constexpr(5):
                    half = 32 >> stride
                    if tid < I32(half):
                        s[tid] = s[tid] + s[tid + I32(half)]
                    cute.arch.barrier()
                if tid == I32(0):
                    z = (s[0] + s[1]) * scale + bias
                    s[0] = F32(1.0) / (F32(1.0) + cute.math.exp(-z))
                cute.arch.barrier()
                acc = acc + s[0] * v[kj, kv_col]
            o[qi, q_col] = acc

    @cute.jit
    def _host(q: cute.Tensor, k: cute.Tensor, v: cute.Tensor, o: cute.Tensor,
              t_len: cutlass.Int32, tkv: cutlass.Int32, h_q: cutlass.Int32, h_kv: cutlass.Int32,
              scale: cutlass.Float32, bias: cutlass.Float32, stream: cuda_driver.CUstream):
        _k(q, k, v, o, t_len, tkv, h_q, h_kv, scale, bias).launch(grid=(t_len, h_q, 1), block=(64, 1, 1), stream=stream)

    return _host


def sigmoid_attn_oracle(inputs, dims, scalars):
    T, TKV, Hq, Hkv = int(scalars["t_len"]), int(scalars["tkv"]), int(scalars["h_q"]), int(scalars["h_kv"])
    D, gqa = int(dims["HQD"]) // Hq, Hq // Hkv
    q = inputs["q"].astype(np.float64).reshape(T, Hq, D)
    k = inputs["k"].astype(np.float64).reshape(TKV, Hkv, D)
    v = inputs["v"].astype(np.float64).reshape(TKV, Hkv, D)
    causal = np.arange(TKV)[None, :] <= np.arange(T)[:, None]
    o = np.zeros((T, Hq, D), dtype=np.float64)
    for h in range(Hq):
        z = (q[:, h] @ k[:, h // gqa].T) * float(scalars["scale"]) + float(scalars["bias"])
        o[:, h] = np.where(causal, 1.0 / (1.0 + np.exp(-z)), 0.0) @ v[:, h // gqa]
    return {"o": o.reshape(T, Hq * D).astype(np.float32)}, {"o": {"mode": "tol", "rtol": 1e-4, "atol": 1e-4}}


SIGMOID_ATTN_EXT = ExternalKernel.from_cute(
    "sigmoid_attn_ext",
    build_sigmoid_attn_host,
    args=[
        ("q", "f32", ("R", "HQD"), "in"), ("k", "f32", ("TKV", "HKVD"), "in"),
        ("v", "f32", ("TKV", "HKVD"), "in"), ("o", "f32", ("R", "HQD"), "out"),
        ("t_len", "i32", ()), ("tkv", "i32", ()), ("h_q", "i32", ()), ("h_kv", "i32", ()),
        ("scale", "f32", ()), ("bias", "f32", ()),
    ],
    oracle_fn=sigmoid_attn_oracle,
    default_dims={"R": 128, "TKV": 128, "HQD": 256, "HKVD": 128},
    default_scalars={"t_len": 128, "tkv": 128, "h_q": 4, "h_kv": 2, "scale": 0.125, "bias": -math.log(128.0)},
)


# --------------------------------------------------------------------------- Tier 1: Declarative Variants
def make_tier1_variants(target: str):
    base = "attn_prefill_tc_gqa_b128_d128" if target.startswith(("sm_100", "sm_103")) else "attn_prefill_tc_gqa_d128"
    gemma_sink = AttentionVariant(name="gemma_softcap_sink", head_dim=128, softcap=50.0, sink_logit=0.5)
    alibi = AttentionVariant(name="alibi_causal", head_dim=128, alibi=True)
    log_decay = AttentionVariant(
        name="log_decay_attn",
        head_dim=128,
        score_mod=lambda s, q, k, h, h_q: s - 0.1 * log2(1.0 + abs(q - k)),
    )
    return base, gemma_sink, alibi, log_decay


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Showcase 5: Custom Attention Research (3-Tier Reuse)")
    ap.add_argument("--backend", default="cpu", help="'cpu', 'local', 'modal:B200', or 'modal:B300'")
    ap.add_argument("--target", default=None)
    ap.add_argument("--max-usd", type=float, default=0.50)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--runtime-lib", default=None)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--backward", action="store_true", help="Also compile/verify SM10x 3-kernel attention backward pipeline")
    ap.add_argument("--tune", action="store_true", help="Also run single-container schedule autotune (with --backward tunes 3-kernel bwd)")
    ap.add_argument("--show-stats", action="store_true", help="Print wall-time and phase breakdown stats")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    target = args.target or ("sm_120a" if args.backend == "local" else "sm_100f")
    print(describe_target(target))

    # Tier 2: 1-line automatic schedule synthesis + Peled POR verification (fwd + SM10x bwd!)
    ts0 = time.perf_counter()
    spec = auto_attention_schedule("sigmoid_attn_auto", target=target, head_dim=64, needs_online_rescale=False)
    bwd_spec = auto_attention_bwd_schedule("log_decay_bwd", target=("sm_103f" if target.startswith("sm_103") else "sm_100f"), head_dim=128)
    t_synth = time.perf_counter() - ts0
    print("\n--- Tier 2: Synthesized & Peled-POR-Verified Schedules ($0.00) ---")
    print(summarize_schedule(spec))
    print(f"  Backward SM10x schedule: {bwd_spec.name} thr={bwd_spec.total_threads} tmem={bwd_spec.tmem_cols} cg={bwd_spec.cta_group} (POR verified)")

    base, gemma_sink, alibi, log_decay = make_tier1_variants(target)
    tier1_progs = (base, gemma_sink.program(target=target), alibi.program(target=target), log_decay.program(target=target))
    dims, scalars = attention_shape(seq=512, heads=8, kv_heads=2, head_dim=128)

    if args.backend == "cpu":
        print("\n--- Tier 1 & 3: CPU-Only AOT Compile & Preflight ($0.00) ---")
        tc0 = time.perf_counter()
        reports = {}
        for obj in (*tier1_progs, SIGMOID_ATTN_EXT):
            art = compile_program_aot(obj, target=target)
            rep = inspect_artifact(art)
            print(format_inspection_report(rep))
            assert rep.preflight_ok, rep.errors
            reports[art.name] = rep.to_dict()
        # Verify Tier-1 backward module emission (and optional 3-kernel AOT preflight) on CPU
        bwd_tgt = "sm_103f" if target.startswith("sm_103") else "sm_100f"
        bwd_src, _, bwd_plan = log_decay.backward_module(target=bwd_tgt)
        print(f"  [bwd emit] {log_decay.name}_bwd: {len(bwd_src.splitlines())} lines, plan={bwd_plan.hash()[:12]}")
        if args.backward:
            bwd_art = compile_attention_bwd_aot(gemma_sink, target=bwd_tgt)
            pf = preflight_attention_bwd(bwd_art, allow_spill=False)
            print(f"  [bwd AOT]  {bwd_art.name} ({bwd_tgt}): REG={bwd_art.regs} STACK={bwd_art.stack_bytes}B preflight={'OK' if pf.ok else 'FAIL'}")
            if args.tune:
                ex_dry = Executor(backend="local", target=bwd_tgt)
                rep_t = ex_dry.autotune_attention_bwd(gemma_sink, dims={"T": 512}, bench_dims={"T": 1024}, dry_run=True, jobs=3)
                print(rep_t.format_table())
        t_cpu = time.perf_counter() - tc0
        if args.json_out:
            Path(args.json_out).write_text(json.dumps({"target": target, "reports": reports}, indent=2) + "\n")
        if args.show_stats:
            print(
                f"\n[stats] showcase=05 wall={time.perf_counter() - t0:.2f}s "
                f"(por_synth={t_synth:.2f}s, cpu_compile_inspect={t_cpu:.2f}s) | backend=cpu target={target} kernels=5"
            )
        return 0

    print(f"\n--- Tier 1 & 3: Single-Container Execution on {args.backend} ({target}) ---")
    te0 = time.perf_counter()
    ex = Executor(backend=args.backend, target=target, max_usd=args.max_usd, runtime_lib=args.runtime_lib)
    with ex.session(job="showcase05-custom-attn", ref_kernel=base, jobs=5, require_oracle=True) as sess:
        for obj in tier1_progs:
            sess.add(obj, dims=dims, scalars=scalars, reps=args.reps, warmup=args.warmup)
        sess.add(SIGMOID_ATTN_EXT, reps=args.reps, warmup=args.warmup)
        if args.backward and target.startswith(("sm_100", "sm_103")):
            sess.add_attention_bwd(gemma_sink, target=target, dims={"T": 512}, bench_dims={"T": 1024}, reps=args.reps, warmup=args.warmup)
    t_exec = time.perf_counter() - te0

    rows = sess.comparison_table()
    for row in rows:
        spd = f"{row['speedup_vs_ref']:.3f}x" if row["speedup_vs_ref"] is not None else "1.000x"
        ci = f" [{row['ci95_low_us']:.1f},{row['ci95_high_us']:.1f}]" if row.get("ci95_low_us") is not None else ""
        print(
            f"  {row['name']:<30s} {row['median_us']:8.2f} us{ci} ({spd:>7s}) REG={row['regs']} "
            f"STACK={row['stack_bytes']}B oracle={row['oracle_pass']} err={row['max_abs_err']} digest={row['digest']}"
        )
        assert row["status"] == "ok" and row["oracle_pass"], row

    if args.tune and args.backward and target.startswith(("sm_100", "sm_103")):
        rep_t = ex.autotune_attention_bwd(gemma_sink, dims={"T": 512}, bench_dims={"T": 1024}, reps=args.reps, warmup=args.warmup)
        print("\n--- Backward 3-Kernel Schedule Autotune (ONE Container) ---")
        print(rep_t.format_table())
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"rows": rows, "verdict": sess.verdicts[0].to_dict()}, indent=2) + "\n")
    if args.show_stats:
        print(
            f"\n[stats] showcase=05 wall={time.perf_counter() - t0:.2f}s "
            f"(por_synth={t_synth:.2f}s, compile_and_exec={t_exec:.2f}s) | backend={args.backend} target={target} kernels={len(rows)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
