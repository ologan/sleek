#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Showcase 6: Blackwell Schedule Synthesis & Single-Container Autotuning.

Automates Blackwell schedule choices across GEMM + fused epilogue, MoE Grouped GEMM, and custom
Attention without hand-tuning tiles, stages, CTA clustering, or register splits:
  1. CPU ($0.00): Peled-POR-verified schedule synthesis (`auto_gemm_schedule`, `enumerate_attention_schedules`)
  2. CPU ($0.00): Parallel compile + spill/fence/duplicate-PTX pruning (`Executor.autotune`)
  3. ONE GPU container: Apples-to-apples timing + persistent `TuneCache` reuse (`--use-tuned`)
"""
import argparse
import json
import time
from pathlib import Path

from sleek.dsl import BF16, dims, f32, gelu, kernel
from sleek.dsl.attention import AttentionVariant, attention_shape
from sleek.dsl.schedule import auto_gemm_schedule, enumerate_attention_schedules
from sleek.remote import Executor

M, N, K = dims(M=None, N=None, K=None)


@kernel(name="bf16_gelu_res", target="sm_100f")
def bf16_gelu_res(a: BF16[M, K], b: BF16[N, K], r: BF16[M, N]):
    return {"c": BF16(gelu(a @ b.T) + f32(r))}


def _run_workloads(args) -> dict:
    t0 = time.perf_counter()
    target = args.target or ("sm_120a" if args.backend == "local" else "sm_100f")
    is_dc = target != "sm_120a"

    # 1. Zero-cost CPU schedule synthesis preview (Peled POR verified!)
    ts0 = time.perf_counter()
    print(f"=== 1. Peled-POR-Verified Schedule Synthesis for {target} ($0.00) ===")
    for dt in ("bf16", "mx8"):
        sp = auto_gemm_schedule(f"gemm_{dt}", target=target, dtype=dt)
        print(f"  GEMM [{dt:<4s}]: {sp.name:<16s} thr={sp.total_threads:3d} tmem={sp.tmem_cols:3d} smem={sp.smem_bytes:,}B cg={sp.cta_group}")
    attn_specs = enumerate_attention_schedules("gemma_softcap_sink", target=target, head_dim=128, needs_online_rescale=True)
    print(f"  Attention: synthesized {len(attn_specs)} Peled-POR-verified schedule(s) (max cg={max(s.cta_group for s in attn_specs)})")
    t_synth = time.perf_counter() - ts0

    ex = Executor(backend=args.backend, target=target, max_usd=args.max_usd, runtime_lib=args.runtime_lib)
    if args.compare_native:
        return _run_compare_native(args, ex, t0, t_synth)

    selected = ("gemm", "moe", "attention", "norm") if args.workload == "all" else (args.workload,)
    results: dict = {"backend": args.backend, "target": target, "workloads": {}}
    phase_s: dict[str, float] = {}
    n_eval, n_pruned = 0, 0

    for w in selected:
        tw0 = time.perf_counter()
        if w == "gemm":
            prog = bf16_gelu_res
            w_dims = {"M": 4096, "N": 4096, "K": 4096} if is_dc else {"M": 1024, "N": 1024, "K": 1024}
            w_scalars, mode = None, ("minimal" if is_dc else "oracle")
        elif w == "moe":
            prog = "grouped_bf16_gemm"
            e = 8
            n_exp = 2048 if is_dc else 512
            w_dims = {"R": 4096 if is_dc else 1024, "C": 2048 if is_dc else 512, "N": n_exp, "E1": e + 1, "EN": e * n_exp}
            w_scalars, mode = None, "minimal"
        elif w == "norm":
            prog = "rms_norm_bf16"
            w_dims = {"R": 4096 if is_dc else 1024, "C": 4096 if is_dc else 1024}
            w_scalars, mode = None, "oracle"
        else:
            prog = AttentionVariant(name="gemma_softcap_sink", head_dim=128, softcap=50.0, sink_logit=0.5)
            seq = args.seq or (4096 if is_dc else 512)
            w_dims, w_scalars = attention_shape(seq=seq, heads=8, kv_heads=2, head_dim=128)
            mode = "oracle" if seq <= 512 else "minimal"

        print(f"\n=== 2. Autotuning [{w}] on {args.backend} ({target}) ===")
        rep = ex.autotune(
            prog,
            max_candidates=args.max_candidates,
            dims=w_dims,
            scalars=w_scalars,
            reps=args.reps,
            warmup=args.warmup,
            jobs=args.jobs,
            input_mode=args.input_mode or mode,
            dry_run=args.dry_run,
            save=True,
        )
        print(rep.format_table())
        entry = rep.to_dict()
        n_eval += len(rep.candidates)
        n_pruned += len(rep.pruned)

        # Demonstrate TuneCache reuse on the custom @kernel GEMM workload
        if w == "gemm" and not args.dry_run and rep.best_label:
            v = ex.bench(prog, dims=w_dims, reps=args.reps, warmup=args.warmup, use_tuned=True, use_verdict_cache=False)
            kv = v.kernels[0]
            print(f"  [bench --use-tuned] {kv.name}: median={kv.median_us:.2f} us (reused pins={rep.best_pins})")
            entry["bench_use_tuned_us"] = kv.median_us
        phase_s[w] = round(time.perf_counter() - tw0, 3)
        results["workloads"][w] = entry

    wall = time.perf_counter() - t0
    results["stats"] = {"wall_s": round(wall, 3), "por_synth_s": round(t_synth, 3), "workloads_s": phase_s, "evaluated": n_eval, "pruned_on_cpu": n_pruned}
    if args.show_stats:
        w_parts = ", ".join(f"{k}={v:.2f}s" for k, v in phase_s.items())
        print(f"\n[stats] showcase=06 wall={wall:.2f}s (por_synth={t_synth:.2f}s, {w_parts}) | backend={args.backend} target={target} evaluated={n_eval} pruned_on_cpu={n_pruned}")
    return results


def _run_compare_native(args, ex: Executor, t0: float, t_synth: float) -> dict:
    """Compare portable ``sm_100f`` vs native ``sm_103f`` across 5 families in ONE interleaved B300 container."""
    seq = args.seq or 4096
    attn_dims, attn_scalars = attention_shape(seq=seq, heads=8, kv_heads=2, head_dim=128)
    gemma_cap = AttentionVariant(name="gemma_softcap", head_dim=128, softcap=50.0)
    workloads = [
        ("attn_fwd", "attn_prefill_tc_gqa_b128_d128", attn_dims, attn_scalars),
        ("gemma_softcap", gemma_cap, attn_dims, attn_scalars),
        ("bf16_gemm", bf16_gelu_res, {"M": 4096, "N": 4096, "K": 4096}, None),
        ("moe_grouped", "grouped_bf16_gemm", {"R": 4096, "C": 2048, "N": 2048, "E1": 9, "EN": 8 * 2048}, None),
        ("rms_norm", "rms_norm_bf16", {"R": 4096, "C": 4096}, None),
    ]
    print(f"\n=== 2. Portable sm_100f vs Native sm_103f (1 Interleaved Container on {args.backend}) ===")
    with ex.session(
        job="showcase06-portable-vs-native",
        input_mode=args.input_mode or "minimal",
        jobs=args.jobs,
        dry_run=args.dry_run,
        interleaved=True,
        cuda_graph=True,
    ) as sess:
        for grp, prog, w_dims, w_scalars in workloads:
            for tgt in ("sm_100f", "sm_103f"):
                sess.add(
                    prog,
                    label=f"{grp}[{tgt}]",
                    target=tgt,
                    interleave_group=grp,
                    dims=w_dims,
                    scalars=w_scalars,
                    reps=args.reps,
                    warmup=args.warmup,
                )
    wall = time.perf_counter() - t0
    if args.dry_run:
        b_bytes = len(sess.bundles[0].archive_bytes) if sess.bundles else 0
        print(f"  [dry-run] {len(sess.artifacts)} kernels (5 pairs), bundle={b_bytes / 1024:.1f} KiB")
        return {"dry_run": True, "backend": args.backend, "kernels": len(sess.artifacts), "bundle_bytes": b_bytes}
    rows = sess.comparison_table()
    by_name = {r["name"]: r for r in rows}
    for grp, *_ in workloads:
        r0, r3 = by_name[f"{grp}[sm_100f]"], by_name[f"{grp}[sm_103f]"]
        spd = (r0["median_us"] / r3["median_us"]) if (r0["median_us"] and r3["median_us"]) else 0.0
        print(
            f"  {grp:<14s} sm_100f={r0['median_us']:7.2f} us [{r0['ci95_low_us']:6.2f},{r0['ci95_high_us']:6.2f}] | "
            f"sm_103f={r3['median_us']:7.2f} us [{r3['ci95_low_us']:6.2f},{r3['ci95_high_us']:6.2f}] | "
            f"ratio={spd:.3f}x bit_eq={r0['digest'] == r3['digest']}"
        )
    if args.show_stats:
        print(f"\n[stats] showcase=06 compare-native wall={wall:.2f}s (por_synth={t_synth:.2f}s) | backend={args.backend} pairs={len(workloads)}")
    return {"backend": args.backend, "mode": "compare_native", "rows": rows, "verdict": sess.verdicts[0].to_dict(), "stats": {"wall_s": round(wall, 3)}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Showcase 6: Blackwell Schedule Synthesis & Autotuning")
    ap.add_argument("--backend", default="local", help="'local', 'modal:B200', or 'modal:B300'")
    ap.add_argument("--target", default=None)
    ap.add_argument("--workload", choices=("gemm", "moe", "attention", "norm", "all"), default="all")
    ap.add_argument("--compare-native", action="store_true", help="Compare sm_100f portable vs sm_103f native in 1 interleaved container")
    ap.add_argument("--seq", type=int, default=None, help="Override attention sequence length")
    ap.add_argument("--max-candidates", type=int, default=6)
    ap.add_argument("--max-usd", type=float, default=0.50)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--input-mode", choices=("minimal", "oracle"), default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--runtime-lib", default=None)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--show-stats", action="store_true", help="Print wall-time and phase breakdown stats")
    args = ap.parse_args(argv)
    out = _run_workloads(args)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
