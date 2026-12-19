#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2022-2026 Tri Dao and the FlashAttention contributors. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Isolated reference benchmark helper for Showcase 4 (``--compare-fa4``).

Attribution & Licensing (Tier 2):
  This standalone helper dynamically loads unmodified upstream ``flash_attn.cute`` in an isolated
  process and runs same-session interleaved ``A,B,A,B`` timing and ``rel_l2`` parity against Sleek
  attention forward and backward kernels on Blackwell GPUs (B200/B300 ``sm_100f``/``sm_103a``, or
  local ``sm_120a`` where supported). It carries explicit FlashAttention BSD-3-Clause attribution
  (see ``docs/dsl/FLASH-ATTENTION-BSD-3-Clause.txt`` and ``docs/dsl/LICENSING.md``) and contains
  zero copied lines from upstream FlashAttention.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import statistics
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np

import sleek
import sleek.hosted as hosted
from sleek.dsl import Catalog
from sleek.dsl._oracle.formats import round_bf16
from sleek.dsl._oracle.model_oracles import attention_prefill_oracle, attn_bwd_gqa_f64
from sleek.dsl._verify import records as verify_records


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(vb))
    err = float(np.linalg.norm(va - vb))
    return err if denom == 0.0 else err / denom


def _causal_flops(batch: int, seq_len: int, h_q: int, head_dim: int, *, is_bwd: bool = False) -> float:
    return (5.0 if is_bwd else 2.0) * float(batch) * float(h_q) * float(seq_len) * float(seq_len) * float(head_dim)


def _load_flash_attn_cute(fa4_root: str | None) -> tuple[Any, str]:
    """Dynamically import ``flash_attn.cute.interface`` from ``fa4_root``, ``FLASH_ATTN_ROOT``, or site-packages."""
    root_str = fa4_root or os.environ.get("FLASH_ATTN_ROOT")
    if root_str:
        root_p = Path(root_str).resolve()
        cute_dir = root_p / "flash_attn" / "cute"
        if not cute_dir.is_dir():
            raise FileNotFoundError(f"Expected flash_attn/cute directory under {root_p}")
        for mod_name in [m for m in list(sys.modules) if m == "flash_attn" or m.startswith("flash_attn.")]:
            sys.modules.pop(mod_name, None)
        pkg = types.ModuleType("flash_attn")
        pkg.__path__ = [str(root_p / "flash_attn")]
        sys.modules["flash_attn"] = pkg
        if str(root_p) not in sys.path:
            sys.path.insert(0, str(root_p))
        iface = importlib.import_module("flash_attn.cute.interface")
        return iface, str(cute_dir)

    iface = importlib.import_module("flash_attn.cute.interface")
    return iface, str(Path(getattr(iface, "__file__", "installed")).resolve())


def _interleaved_ab_cuda_ms(
    fn_a,
    fn_b,
    torch_mod: Any,
    *,
    warmup: int = 3,
    pairs: int = 6,
    replays: int = 8,
) -> tuple[float, float, list[float], list[float]]:
    """Run interleaved A,B,A,B timing pairs using CUDA events and return medians (ms)."""
    for _ in range(warmup):
        fn_a()
        fn_b()
    torch_mod.cuda.synchronize()

    a_samples: list[float] = []
    b_samples: list[float] = []
    for pair_idx in range(pairs):
        order = ("a", "b") if (pair_idx % 2 == 0) else ("b", "a")
        for tag in order:
            ev0 = torch_mod.cuda.Event(enable_timing=True)
            ev1 = torch_mod.cuda.Event(enable_timing=True)
            ev0.record()
            target_fn = fn_a if tag == "a" else fn_b
            for _ in range(replays):
                target_fn()
            ev1.record()
            ev1.synchronize()
            per_call_ms = float(ev0.elapsed_time(ev1)) / float(replays)
            if tag == "a":
                a_samples.append(per_call_ms)
            else:
                b_samples.append(per_call_ms)
    return float(statistics.median(a_samples)), float(statistics.median(b_samples)), a_samples, b_samples


def _compare_forward_shape(
    fa_iface: Any,
    torch_mod: Any,
    *,
    sleek_program: str,
    seq_len: int,
    h_q: int,
    h_kv: int,
    head_dim: int,
    seed: int = 901,
) -> dict[str, Any]:
    """Run interleaved A,B,A,B forward timing and float64/FA4 rel_l2 parity on one shape."""
    rng = np.random.default_rng(seed)
    scale = 1.0 / math.sqrt(float(head_dim))

    q_np = round_bf16((rng.standard_normal((1, seq_len, h_q, head_dim)) * 0.25).astype(np.float32))
    k_np = round_bf16((rng.standard_normal((1, seq_len, h_kv, head_dim)) * 0.25).astype(np.float32))
    v_np = round_bf16((rng.standard_normal((1, seq_len, h_kv, head_dim)) * 0.25).astype(np.float32))

    # Sleek tensors (R, HQD) / (TKV, HKVD)
    q_sk = sleek.from_numpy(np.ascontiguousarray(q_np.reshape(seq_len, h_q * head_dim))).to(sleek.bfloat16).to("cuda")
    k_sk = sleek.from_numpy(np.ascontiguousarray(k_np.reshape(seq_len, h_kv * head_dim))).to(sleek.bfloat16).to("cuda")
    v_sk = sleek.from_numpy(np.ascontiguousarray(v_np.reshape(seq_len, h_kv * head_dim))).to(sleek.bfloat16).to("cuda")
    o_sk = sleek.zeros((seq_len, h_q * head_dim), dtype=sleek.bfloat16, device="cuda")
    lse_sk = sleek.zeros((seq_len, h_q), dtype=sleek.float32, device="cuda")

    prep_sk = hosted.kernel(sleek_program).prepare(
        q=q_sk,
        k=k_sk,
        v=v_sk,
        o=o_sk,
        lse=lse_sk,
        t_len=seq_len,
        tkv=seq_len,
        h_q=h_q,
        h_kv=h_kv,
        q_offset=0,
        window=0,
        scale=scale,
    )

    # Upstream flash_attn.cute tensors: (B, T, H, D) BF16
    q_fa = torch_mod.from_numpy(q_np).to(dtype=torch_mod.bfloat16, device="cuda")
    k_fa = torch_mod.from_numpy(k_np).to(dtype=torch_mod.bfloat16, device="cuda")
    v_fa = torch_mod.from_numpy(v_np).to(dtype=torch_mod.bfloat16, device="cuda")

    def _run_fa4():
        return fa_iface.flash_attn_func(q_fa, k_fa, v_fa, softmax_scale=scale, causal=True, return_lse=True)

    # Parity check
    prep_sk()
    o_fa_t, _ = _run_fa4()
    torch_mod.cuda.synchronize()
    sleek.cuda.synchronize()

    o_sk_f32 = (o_sk.view(sleek.uint16).to("cpu").numpy().astype(np.uint32) << np.uint32(16)).view(np.float32)
    o_sk_4d = o_sk_f32.reshape(1, seq_len, h_q, head_dim)
    o_fa_4d = o_fa_t.detach().float().cpu().numpy()

    rel_l2_vs_fa4 = _rel_l2(o_sk_4d, o_fa_4d)
    oracle_rel_l2_sk: float | None = None
    oracle_rel_l2_fa4: float | None = None
    if seq_len <= 1024:
        o_ref, _ = attention_prefill_oracle(
            q_np.reshape(seq_len, h_q * head_dim),
            k_np.reshape(seq_len, h_kv * head_dim),
            v_np.reshape(seq_len, h_kv * head_dim),
            h_q=h_q,
            h_kv=h_kv,
            head_dim=head_dim,
            scale=scale,
            q_offset=0,
            window=0,
        )
        o_ref_4d = o_ref.reshape(1, seq_len, h_q, head_dim)
        oracle_rel_l2_sk = _rel_l2(o_sk_4d, o_ref_4d)
        oracle_rel_l2_fa4 = _rel_l2(o_fa_4d, o_ref_4d)

    # Interleaved A,B,A,B timing
    sk_ms, fa_ms, _, _ = _interleaved_ab_cuda_ms(prep_sk, _run_fa4, torch_mod)
    flops = _causal_flops(1, seq_len, h_q, head_dim, is_bwd=False)
    sk_tflops = (flops / (sk_ms * 1e-3)) / 1e12 if sk_ms > 0.0 else 0.0
    fa_tflops = (flops / (fa_ms * 1e-3)) / 1e12 if fa_ms > 0.0 else 0.0
    pct_of_fa4 = (100.0 * sk_tflops / fa_tflops) if fa_tflops > 0.0 else 0.0

    return {
        "direction": "forward",
        "sleek_program": sleek_program,
        "shape": {"B": 1, "T": seq_len, "Hq": h_q, "Hkv": h_kv, "D": head_dim},
        "sleek_ms": round(sk_ms, 4),
        "fa4_ms": round(fa_ms, 4),
        "sleek_tflops": round(sk_tflops, 2),
        "fa4_tflops": round(fa_tflops, 2),
        "pct_of_fa4": round(pct_of_fa4, 2),
        "rel_l2_sleek_vs_fa4": round(rel_l2_vs_fa4, 6),
        "rel_l2_sleek_vs_f64": round(oracle_rel_l2_sk, 6) if oracle_rel_l2_sk is not None else None,
        "rel_l2_fa4_vs_f64": round(oracle_rel_l2_fa4, 6) if oracle_rel_l2_fa4 is not None else None,
    }


def _compare_backward_if_available(
    fa_iface: Any,
    torch_mod: Any,
    *,
    mode: str,
    seq_len: int,
    h_q: int,
    h_kv: int,
    head_dim: int,
) -> dict[str, Any] | None:
    """Compare catalog-registered Sleek backward vs unmodified upstream ``flash_attn.cute`` backward."""
    cat = Catalog()
    prog_name = (
        f"attn_bwd_tc_gqa_d{head_dim}_nondet"
        if mode == "fast" and f"attn_bwd_tc_gqa_d{head_dim}_nondet" in cat.names()
        else f"attn_bwd_tc_gqa_d{head_dim}"
    )
    if prog_name not in cat.names():
        return None

    rng = np.random.default_rng(950 + head_dim)
    scale = 1.0 / math.sqrt(float(head_dim))
    q_np = round_bf16((rng.standard_normal((1, h_q, seq_len, head_dim)) * 0.25).astype(np.float32))
    k_np = round_bf16((rng.standard_normal((1, h_kv, seq_len, head_dim)) * 0.25).astype(np.float32))
    v_np = round_bf16((rng.standard_normal((1, h_kv, seq_len, head_dim)) * 0.25).astype(np.float32))
    do_np = round_bf16((rng.standard_normal((1, h_q, seq_len, head_dim)) * 0.25).astype(np.float32))

    # Upstream FA4 forward + backward via PyTorch autograd over unmodified flash_attn_func
    q_t = torch_mod.from_numpy(np.transpose(q_np, (0, 2, 1, 3)).copy()).to(dtype=torch_mod.bfloat16, device="cuda").requires_grad_(True)
    k_t = torch_mod.from_numpy(np.transpose(k_np, (0, 2, 1, 3)).copy()).to(dtype=torch_mod.bfloat16, device="cuda").requires_grad_(True)
    v_t = torch_mod.from_numpy(np.transpose(v_np, (0, 2, 1, 3)).copy()).to(dtype=torch_mod.bfloat16, device="cuda").requires_grad_(True)
    do_t = torch_mod.from_numpy(np.transpose(do_np, (0, 2, 1, 3)).copy()).to(dtype=torch_mod.bfloat16, device="cuda")

    o_fa, lse_fa = fa_iface.flash_attn_func(q_t, k_t, v_t, softmax_scale=scale, causal=True, return_lse=True)
    dq_fa, dk_fa, dv_fa = torch_mod.autograd.grad(o_fa, (q_t, k_t, v_t), do_t, retain_graph=True)
    torch_mod.cuda.synchronize()

    # Prepare Sleek backward inputs
    delta_np = np.sum(
        do_t.detach().float().cpu().numpy() * o_fa.detach().float().cpu().numpy(),
        axis=-1,
    )  # (1, T, Hq) -> (1, Hq, T)
    delta_bht = np.ascontiguousarray(np.transpose(delta_np, (0, 2, 1)), dtype=np.float32)
    lse_bht = np.ascontiguousarray(lse_fa.detach().float().cpu().numpy(), dtype=np.float32)

    q_sk = sleek.from_numpy(np.ascontiguousarray(q_np)).to(sleek.bfloat16).to("cuda")
    k_sk = sleek.from_numpy(np.ascontiguousarray(k_np)).to(sleek.bfloat16).to("cuda")
    v_sk = sleek.from_numpy(np.ascontiguousarray(v_np)).to(sleek.bfloat16).to("cuda")
    do_sk = sleek.from_numpy(np.ascontiguousarray(do_np)).to(sleek.bfloat16).to("cuda")
    lse_sk = sleek.from_numpy(lse_bht).to("cuda")
    delta_sk = sleek.from_numpy(delta_bht).to("cuda")
    dq_sk = sleek.zeros(q_np.shape, dtype=sleek.bfloat16, device="cuda")
    dk_sk = sleek.zeros(k_np.shape, dtype=sleek.bfloat16, device="cuda")
    dv_sk = sleek.zeros(v_np.shape, dtype=sleek.bfloat16, device="cuda")

    try:
        prep_sk = hosted.kernel(prog_name).prepare(
            q=q_sk, k=k_sk, v=v_sk, do=do_sk, lse=lse_sk, delta=delta_sk,
            dq=dq_sk, dk=dk_sk, dv=dv_sk, scale=scale,
        )
    except Exception as exc:
        return {
            "direction": "backward",
            "sleek_program": prog_name,
            "status": "abi_mismatch_skipped",
            "detail": str(exc),
        }

    def _run_fa4_bwd():
        torch_mod.autograd.grad(o_fa, (q_t, k_t, v_t), do_t, retain_graph=True)

    prep_sk()
    sleek.cuda.synchronize()

    dq_sk_f32 = (dq_sk.view(sleek.uint16).to("cpu").numpy().astype(np.uint32) << np.uint32(16)).view(np.float32)
    dk_sk_f32 = (dk_sk.view(sleek.uint16).to("cpu").numpy().astype(np.uint32) << np.uint32(16)).view(np.float32)
    dv_sk_f32 = (dv_sk.view(sleek.uint16).to("cpu").numpy().astype(np.uint32) << np.uint32(16)).view(np.float32)

    dq_fa_np = np.transpose(dq_fa.detach().float().cpu().numpy(), (0, 2, 1, 3))
    dk_fa_np = np.transpose(dk_fa.detach().float().cpu().numpy(), (0, 2, 1, 3))
    dv_fa_np = np.transpose(dv_fa.detach().float().cpu().numpy(), (0, 2, 1, 3))

    sk_ms, fa_ms, _, _ = _interleaved_ab_cuda_ms(prep_sk, _run_fa4_bwd, torch_mod)
    flops = _causal_flops(1, seq_len, h_q, head_dim, is_bwd=True)
    sk_tflops = (flops / (sk_ms * 1e-3)) / 1e12 if sk_ms > 0.0 else 0.0
    fa_tflops = (flops / (fa_ms * 1e-3)) / 1e12 if fa_ms > 0.0 else 0.0

    out: dict[str, Any] = {
        "direction": "backward",
        "sleek_program": prog_name,
        "shape": {"B": 1, "T": seq_len, "Hq": h_q, "Hkv": h_kv, "D": head_dim},
        "sleek_ms": round(sk_ms, 4),
        "fa4_ms": round(fa_ms, 4),
        "sleek_tflops": round(sk_tflops, 2),
        "fa4_tflops": round(fa_tflops, 2),
        "pct_of_fa4": round((100.0 * sk_tflops / fa_tflops) if fa_tflops > 0.0 else 0.0, 2),
        "dq_rel_l2_vs_fa4": round(_rel_l2(dq_sk_f32, dq_fa_np), 6),
        "dk_rel_l2_vs_fa4": round(_rel_l2(dk_sk_f32, dk_fa_np), 6),
        "dv_rel_l2_vs_fa4": round(_rel_l2(dv_sk_f32, dv_fa_np), 6),
    }
    if seq_len <= 512:
        dq_r, dk_r, dv_r, _ = attn_bwd_gqa_f64(q_np, k_np, v_np, do_np, scale=scale, causal=True)
        out["dq_rel_l2_vs_f64"] = round(_rel_l2(dq_sk_f32, dq_r), 6)
        out["dk_rel_l2_vs_f64"] = round(_rel_l2(dk_sk_f32, dk_r), 6)
        out["dv_rel_l2_vs_f64"] = round(_rel_l2(dv_sk_f32, dv_r), 6)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Isolated FlashAttention-4 (flash_attn.cute) head-to-head comparison helper for Showcase 4"
    )
    ap.add_argument("--mode", choices=("exact", "fast", "all"), default="all")
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--fa4-root", type=str, default=None, help="Path containing flash_attn/cute")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)

    try:
        torch_mod = importlib.import_module("torch")
    except Exception as exc:
        payload = {"status": "unavailable", "reason": f"PyTorch is required for --compare-fa4: {exc}"}
        if args.json:
            args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(payload["reason"], file=sys.stderr)
        return 1

    try:
        fa_iface, fa_src = _load_flash_attn_cute(args.fa4_root)
    except Exception as exc:
        payload = {
            "status": "unavailable",
            "reason": f"flash_attn.cute is not importable (pass --fa4-root or set FLASH_ATTN_ROOT): {exc}",
        }
        if args.json:
            args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(payload["reason"], file=sys.stderr)
        return 1

    arch = verify_records.active_device_arch() or "unknown"
    is_sm100 = arch.startswith(("sm_100", "sm_103"))
    sleek_fwd = "attn_prefill_tc_gqa_b128_d128" if is_sm100 else "attn_prefill_tc_gqa_d128"

    rows: list[dict[str, Any]] = []
    rows.append(
        _compare_forward_shape(
            fa_iface,
            torch_mod,
            sleek_program=sleek_fwd,
            seq_len=args.seq_len,
            h_q=32,
            h_kv=8,
            head_dim=128,
        )
    )

    if is_sm100:
        for head_dim in (64, 128):
            bwd_row = _compare_backward_if_available(
                fa_iface,
                torch_mod,
                mode=args.mode,
                seq_len=args.seq_len,
                h_q=32,
                h_kv=8,
                head_dim=head_dim,
            )
            if bwd_row is not None:
                rows.append(bwd_row)

    payload = {
        "status": "ok",
        "active_arch": arch,
        "flash_attn_cute_source": fa_src,
        "mode": args.mode,
        "comparisons": rows,
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    for r in rows:
        if "sleek_tflops" in r:
            print(
                f"  [{r['direction']:<8}] {r['sleek_program']:<30} "
                f"Sleek={r['sleek_tflops']:.2f} TF/s vs FA4={r['fa4_tflops']:.2f} TF/s "
                f"({r['pct_of_fa4']:.1f}% FA4)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
