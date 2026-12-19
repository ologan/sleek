#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Showcase 7: Blackwell FlexAttention — BlockMask, Unaligned Docs, Prefix-LM, & Score Mods.

Demonstrates Sleek's 4-D ``(B, H, T, D)`` Blackwell attention with CSR ``BlockMask`` O(1)
sparse block-skipping, symbolic ``mask_mod`` / ``score_mod``, unaligned multi-document
``doc_id`` masking, and captured per-head ``head_bias[H_q]`` across:

  1. ``dense_4d``              — 4-D batched causal GQA baseline
  2. ``doc_packed_unaligned``  — multi-document packed causal with unaligned ``cu_seqlens`` + ``doc_id``
  3. ``prefix_lm_softcap``     — prefix-LM ``BlockMask`` + ``softcap=50.0``
  4. ``block_sparse_75pct``    — 75%-sparse strided ``BlockMask`` (O(1) block skipping)
  5. ``head_bias_smod``        — custom ``score_mod`` with captured per-head ``head_bias[H_q]``

Supports ``--backend cpu`` (CPU AOT preflight + float64 oracle), ``--backend local`` (desk
``sm_120a`` live execution), and ``--backend modal:B200|modal:B300`` (single-container
batched forward + deterministic backward execution via ``sleek.remote``).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from sleek.dsl.arch import describe_target
from sleek.dsl.attention import (
    AttentionVariant,
    causal_block_mask,
    document_block_mask,
    prefix_lm_block_mask,
    strided_block_mask,
)
from sleek.dsl.inspect import inspect_artifact
from sleek.remote import (
    Executor,
    compile_attention_bwd_aot,
    compile_program_aot,
    preflight_attention_bwd,
)


def _doc_ids_from_cu(cu_seqlens: list[int], batch: int, seq_len: int) -> np.ndarray:
    row = np.zeros((seq_len,), dtype=np.int32)
    for d_i in range(len(cu_seqlens) - 1):
        lo, hi = cu_seqlens[d_i], min(seq_len, cu_seqlens[d_i + 1])
        if lo < hi:
            row[lo:hi] = d_i
    return np.broadcast_to(row[None, :], (batch, seq_len)).copy()


def _make_cu_seqlens(seq_len: int) -> list[int]:
    """Unaligned 4-document boundaries summing to ``seq_len`` (never aligned to 128)."""
    if seq_len <= 256:
        pts = [0, 53, 131, 197, seq_len]
    else:
        pts = [0, int(seq_len * 0.19) + 7, int(seq_len * 0.47) + 13, int(seq_len * 0.73) + 5, seq_len]
    out = [0]
    for p in pts[1:-1]:
        p = max(out[-1] + 1, min(seq_len - 1, p))
        out.append(p)
    out.append(seq_len)
    return out


def _build_workloads(
    *,
    batch: int,
    h_q: int,
    h_kv: int,
    seq_len: int,
    head_dim: int,
    q_blk: int,
    kv_blk: int,
) -> list[dict[str, Any]]:
    cu = _make_cu_seqlens(seq_len)
    doc_id = _doc_ids_from_cu(cu, batch, seq_len)
    prefix_len = max(64, seq_len // 4)
    head_bias = np.linspace(-0.25, 0.25, h_q, dtype=np.float32)

    bm_doc = document_block_mask(cu, seq_len, batch=batch, heads=1, q_block_size=q_blk, kv_block_size=kv_blk)
    bm_prefix = prefix_lm_block_mask(prefix_len, seq_len, batch=batch, heads=1, q_block_size=q_blk, kv_block_size=kv_blk)
    sparse_kv_blk = 256 if kv_blk >= 128 else kv_blk
    bm_sparse = strided_block_mask(seq_len, stride=4, causal=True, batch=batch, heads=1, q_block_size=q_blk, kv_block_size=sparse_kv_blk)
    bm_dense = causal_block_mask(seq_len, batch=batch, heads=1, q_block_size=q_blk, kv_block_size=kv_blk)

    v_dense = AttentionVariant(
        name="flex_dense_4d",
        head_dim=head_dim,
        causal=True,
        batched=True,
    )
    v_doc = AttentionVariant(
        name="flex_doc_packed",
        head_dim=head_dim,
        causal=True,
        batched=True,
        block_mask=True,
        doc_mask=True,
    )
    v_prefix = AttentionVariant(
        name="flex_prefix_softcap",
        head_dim=head_dim,
        causal=False,
        softcap=50.0,
        batched=True,
        block_mask=True,
        mask_mod=lambda q_pos, k_pos, h, h_q: (k_pos <= q_pos) | (k_pos < prefix_len),
    )
    v_sparse = AttentionVariant(
        name="flex_sparse_75pct",
        head_dim=head_dim,
        causal=True,
        batched=True,
        block_mask=True,
    )
    v_bias = AttentionVariant(
        name="flex_head_bias",
        head_dim=head_dim,
        causal=True,
        batched=True,
        head_bias=True,
        score_mod=lambda s, q, k, h, h_q, hb: s + hb,
    )

    return [
        {"key": "dense_4d", "variant": v_dense, "bm": bm_dense, "use_bm": False, "doc_id": None, "head_bias": None},
        {"key": "doc_packed_unaligned", "variant": v_doc, "bm": bm_doc, "use_bm": True, "doc_id": doc_id, "head_bias": None},
        {"key": "prefix_lm_softcap", "variant": v_prefix, "bm": bm_prefix, "use_bm": True, "doc_id": None, "head_bias": None},
        {"key": "block_sparse_75pct", "variant": v_sparse, "bm": bm_sparse, "use_bm": True, "doc_id": None, "head_bias": None},
        {"key": "head_bias_smod", "variant": v_bias, "bm": None, "use_bm": False, "doc_id": None, "head_bias": head_bias},
    ]


def _default_target_for_backend(backend: str, explicit: str | None) -> str:
    if explicit:
        return explicit
    b = backend.lower()
    if b == "modal:b300":
        return "sm_103f"
    if b.startswith("modal:b200") or b == "cpu":
        return "sm_100f"
    return "sm_120a"


def _make_seeded_4d(batch: int, h_q: int, h_kv: int, seq_len: int, head_dim: int, seed: int = 48):
    rng = np.random.default_rng(seed)
    q = rng.normal(0.0, 0.25, size=(batch, h_q, seq_len, head_dim)).astype(np.float32)
    k = rng.normal(0.0, 0.25, size=(batch, h_kv, seq_len, head_dim)).astype(np.float32)
    v = rng.normal(0.0, 0.25, size=(batch, h_kv, seq_len, head_dim)).astype(np.float32)
    return q, k, v


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Showcase 7: Blackwell FlexAttention (BlockMask + score_mod + bwd)")
    ap.add_argument("--backend", default="cpu", help="'cpu', 'local', 'modal:B200', or 'modal:B300'")
    ap.add_argument("--target", default=None, help="Target architecture override (e.g. sm_120a, sm_100f, sm_103f)")
    ap.add_argument("--batch", type=int, default=2, help="Batch size B (default: 2)")
    ap.add_argument("--h-q", type=int, default=8, help="Query heads H_q (default: 8)")
    ap.add_argument("--h-kv", type=int, default=4, help="KV heads H_kv (default: 4)")
    ap.add_argument("--seq-len", type=int, default=512, help="Verification sequence length T (default: 512)")
    ap.add_argument("--bench-seq-len", type=int, default=2048, help="Benchmark sequence length T for timing (default: 2048)")
    ap.add_argument("--head-dim", type=int, default=128, choices=(64, 128), help="Head dimension D (default: 128)")
    ap.add_argument("--backward", action="store_true", help="Include deterministic 3-kernel tcgen05 backward (SM10x)")
    ap.add_argument("--max-usd", type=float, default=1.00, help="Hard USD spend cap for Modal (default: 1.00)")
    ap.add_argument("--reps", type=int, default=20, help="Timed repetitions (default: 20)")
    ap.add_argument("--warmup", type=int, default=5, help="Warmup launches (default: 5)")
    ap.add_argument("--json-out", default=None, help="Optional JSON report output path")
    ap.add_argument("--show-stats", action="store_true", help="Print compact wall-time & compile summary")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    target = _default_target_for_backend(args.backend, args.target)
    is_sm10x = target.startswith(("sm_100", "sm_103"))
    q_blk = 256 if is_sm10x else 64
    kv_blk = 128 if is_sm10x else 64

    print(f"=== Showcase 7: Blackwell FlexAttention ({args.backend} / {target}) ===")
    print(describe_target(target))

    workloads = _build_workloads(
        batch=args.batch,
        h_q=args.h_q,
        h_kv=args.h_kv,
        seq_len=args.seq_len,
        head_dim=args.head_dim,
        q_blk=q_blk,
        kv_blk=kv_blk,
    )

    report: dict[str, Any] = {
        "backend": args.backend,
        "target": target,
        "shape": {"B": args.batch, "H_q": args.h_q, "H_kv": args.h_kv, "T": args.seq_len, "D": args.head_dim},
        "bench_seq_len": args.bench_seq_len,
        "backward": bool(args.backward and is_sm10x),
        "workloads": {},
    }

    # Step 1: CPU AOT compilation & static preflight (0 B stack + fence_lint == pass)
    t_compile0 = time.perf_counter()
    for wl in workloads:
        key = wl["key"]
        var: AttentionVariant = wl["variant"]
        prog = var.program(target=target)
        art = compile_program_aot(prog, target=target)
        rep = inspect_artifact(art, max_stack_bytes=0)
        wl["fwd_art"] = art
        wl["fwd_rep"] = rep
        sp_s = f"sparsity={wl['bm'].sparsity * 100:.1f}%" if (wl["use_bm"] and wl["bm"] is not None) else "dense"
        print(
            f"  [preflight fwd] {key:<22s} REG={rep.regs} STACK={rep.stack_bytes}B "
            f"lint={rep.fence_lint} ({sp_s})"
        )
        if not rep.preflight_ok:
            raise RuntimeError(f"Forward preflight failed for {key}: {rep.errors}")
        entry: dict[str, Any] = {
            "fwd_preflight": rep.to_dict(),
            "sparsity": float(wl["bm"].sparsity) if (wl["use_bm"] and wl["bm"] is not None) else 0.0,
        }
        if args.backward and is_sm10x:
            bwd_art = compile_attention_bwd_aot(var, target=target, from_thd=False)
            bwd_rep = preflight_attention_bwd(bwd_art, allow_spill=False)
            wl["bwd_art"] = bwd_art
            entry["bwd_preflight"] = bwd_rep.to_dict() if hasattr(bwd_rep, "to_dict") else {"ok": bool(bwd_rep.ok)}
            print(
                f"  [preflight bwd] {key:<22s} STACK={bwd_art.stack_bytes}B "
                f"lint={(bwd_art.lint or {}).get('lint', '?')} det={not bwd_art.nondet_dq}"
            )
            if not bwd_rep.ok:
                raise RuntimeError(f"Backward preflight failed for {key}: {bwd_rep}")
        report["workloads"][key] = entry
    compile_s = time.perf_counter() - t_compile0

    if args.backend == "cpu":
        # Quick float64 oracle sanity check on CPU
        q_np, k_np, v_np = _make_seeded_4d(1, 2, 1, 128, args.head_dim)
        cu_small = _make_cu_seqlens(128)
        doc_small = _doc_ids_from_cu(cu_small, 1, 128)
        hb_small = np.linspace(-0.2, 0.2, 2, dtype=np.float32)
        for wl in workloads:
            var = wl["variant"]
            bm_small = None
            if wl["use_bm"]:
                if wl["key"] == "doc_packed_unaligned":
                    bm_small = document_block_mask(cu_small, 128, batch=1, heads=1, q_block_size=64, kv_block_size=64)
                elif wl["key"] == "prefix_lm_softcap":
                    bm_small = prefix_lm_block_mask(32, 128, batch=1, heads=1, q_block_size=64, kv_block_size=64)
                else:
                    bm_small = strided_block_mask(128, stride=4, causal=True, batch=1, heads=1, q_block_size=64, kv_block_size=64)
            o_ref, lse_ref = var.oracle(
                q_np, k_np, v_np,
                block_mask=bm_small,
                doc_id=(doc_small if wl["doc_id"] is not None else None),
                head_bias=(hb_small if wl["head_bias"] is not None else None),
            )
            assert np.all(np.isfinite(o_ref)) and o_ref.shape == q_np.shape
            report["workloads"][wl["key"]]["cpu_oracle_ok"] = True
        print("  [cpu] all 5 float64 oracles & static preflights PASS ($0.00)")

    elif args.backend == "local":
        import sleek

        q_np, k_np, v_np = _make_seeded_4d(args.batch, args.h_q, args.h_kv, args.seq_len, args.head_dim)
        q_cpu = sleek.from_numpy(q_np).to(sleek.bfloat16)
        k_cpu = sleek.from_numpy(k_np).to(sleek.bfloat16)
        v_cpu = sleek.from_numpy(v_np).to(sleek.bfloat16)
        q_dev = q_cpu.to("cuda")
        k_dev = k_cpu.to("cuda")
        v_dev = v_cpu.to("cuda")
        q_bf16_np = q_cpu.to(sleek.float32).numpy()
        k_bf16_np = k_cpu.to(sleek.float32).numpy()
        v_bf16_np = v_cpu.to(sleek.float32).numpy()

        for wl in workloads:
            key = wl["key"]
            var = wl["variant"]
            fn = var.compile(target=target)
            bm_arg = wl["bm"] if wl["use_bm"] else None
            doc_dev = sleek.from_numpy(wl["doc_id"]).to("cuda") if wl["doc_id"] is not None else None
            hb_dev = sleek.from_numpy(wl["head_bias"]).to("cuda") if wl["head_bias"] is not None else None
            o_dev, lse_dev = fn(q_dev, k_dev, v_dev, block_mask=bm_arg, doc_id=doc_dev, head_bias=hb_dev, return_lse=True)
            sleek.cuda.synchronize()
            o_got = o_dev.to("cpu").to(sleek.float32).numpy()
            lse_got = lse_dev.to("cpu").numpy()
            o_ref, lse_ref = var.oracle(
                q_bf16_np, k_bf16_np, v_bf16_np,
                block_mask=bm_arg,
                doc_id=wl["doc_id"],
                head_bias=wl["head_bias"],
            )
            o_err = float(np.max(np.abs(o_got - o_ref)))
            lse_mask = np.isfinite(lse_ref)
            lse_err = float(np.max(np.abs(lse_got[lse_mask] - lse_ref[lse_mask]))) if np.any(lse_mask) else 0.0
            ok = o_err <= 2e-2 and lse_err <= 2e-2
            report["workloads"][key]["local"] = {"passed": ok, "o_max_err": o_err, "lse_max_err": lse_err}
            print(f"  [local {target}] {key:<22s} {'PASS' if ok else 'FAIL'}  o_err={o_err:.5f}  lse_err={lse_err:.5f}")
            if not ok:
                raise RuntimeError(f"Local verification failed for {key}: o_err={o_err}, lse_err={lse_err}")

    else:
        # Batched single-container Modal run (forward + deterministic backward)
        ex = Executor(backend=args.backend, target=target, max_usd=args.max_usd, use_verdict_cache=False)
        bench_workloads = _build_workloads(
            batch=args.batch,
            h_q=args.h_q,
            h_kv=args.h_kv,
            seq_len=args.bench_seq_len,
            head_dim=args.head_dim,
            q_blk=q_blk,
            kv_blk=kv_blk,
        )
        b_map = {w["key"]: w for w in bench_workloads}
        with ex.session(job=f"showcase07_flex_{target}") as sess:
            for wl in workloads:
                key = wl["key"]
                var = wl["variant"]
                bwl = b_map[key]
                v_dims = {"B": args.batch, "Hq": args.h_q, "Hkv": args.h_kv, "T": args.seq_len, "D": args.head_dim}
                b_dims = {"B": args.batch, "Hq": args.h_q, "Hkv": args.h_kv, "T": args.bench_seq_len, "D": args.head_dim}
                sess.add_attention_fwd_bwd(
                    var,
                    label=key,
                    dims=v_dims,
                    bench_dims=b_dims,
                    block_mask=(wl["bm"] if wl["use_bm"] else None),
                    bench_block_mask=(bwl["bm"] if bwl["use_bm"] else None),
                    doc_id=wl["doc_id"],
                    bench_doc_id=bwl["doc_id"],
                    head_bias=wl["head_bias"],
                    reps=args.reps,
                    warmup=args.warmup,
                )

        verdict = sess.verdicts[0]
        by_name = {kv.name: kv for kv in verdict.kernels}
        v_dict = verdict.to_dict()
        report["verdict"] = v_dict
        report["remote_status"] = str(verdict.status)
        report["device_name"] = str(getattr(verdict.hardware, "device_name", "") if verdict.hardware else "")
        report["stages_s"] = dict(verdict.stages_s)
        dense_fwd_us = None
        dense_bwd_us = None
        failed_msgs: list[str] = []
        for wl in workloads:
            key = wl["key"]
            kr = by_name.get(key)
            if kr is None:
                failed_msgs.append(f"{key}: missing from verdict")
                print(f"  [{args.backend}] {key:<22s} MISSING")
                continue
            from dataclasses import asdict

            report["workloads"][key]["remote"] = asdict(kr)
            st_m = kr.stage_metrics or {}
            ph = st_m.get("phases_us") or {}
            fwd_us = ph.get("fwd")
            bwd_us = ph.get("bwd")
            tot_us = kr.median_us
            if fwd_us is None and tot_us is not None:
                fwd_us = tot_us
            if key == "dense_4d":
                dense_fwd_us = fwd_us
                dense_bwd_us = bwd_us
            fwd_sp = (dense_fwd_us / fwd_us) if (dense_fwd_us and fwd_us) else 1.0
            bwd_sp = (dense_bwd_us / bwd_us) if (dense_bwd_us and bwd_us) else None
            bwd_s = f" | bwd={bwd_us / 1000.0:.3f}ms ({bwd_sp:.2f}x)" if (bwd_us and bwd_sp) else ""
            ok = kr.status == "ok"
            err_s = f"  err={kr.error}" if kr.error else ""
            print(
                f"  [{args.backend}] {key:<22s} {'PASS' if ok else kr.status.upper():<8s}  "
                f"fwd={(fwd_us or 0.0) / 1000.0:.3f}ms ({fwd_sp:.2f}x){bwd_s}  "
                f"rel_l2={kr.rel_l2_err}  det={kr.deterministic}  dig={kr.digest[:12]}{err_s}"
            )
            if not ok:
                failed_msgs.append(f"{key}: status={kr.status} err={kr.error}")

        if args.json_out:
            out_p = Path(args.json_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"[saved] {out_p}")
        if failed_msgs:
            raise RuntimeError("Remote verification failed: " + "; ".join(failed_msgs))

    total_s = time.perf_counter() - t0
    report["compile_s"] = round(compile_s, 3)
    report["total_s"] = round(total_s, 3)
    if args.show_stats:
        print(f"[stats] backend={args.backend} target={target} compile_s={compile_s:.2f}s total_s={total_s:.2f}s")
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[saved] {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
