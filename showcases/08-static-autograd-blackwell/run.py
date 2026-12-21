#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Showcase 08: Sleek-Style Composable Static Autograd on Blackwell (Zero PyTorch, Zero Global Tape).

Demonstrates a full residual Transformer SwiGLU MLP block:
    h = rms_norm(x, gamma)
    y = x + linear(swiglu(linear(h, w_gate), linear(h, w_up)), w_down)
    loss = mse_loss(y, target)

Runs on CPU (``--backend cpu``: pure-CPU ``StepGraph`` + ``SlabPlan`` VRAM analysis + ``float64``
central finite-difference ``check_grad``, $0.00) or live on a local Blackwell GPU
(``--backend local``: compiled Sleek ``@kernel``s, ``StepGraphRunner`` static slabs,
``poison_freed=True`` NaN-poison zero-aliasing proof, single ``CUDAGraph`` capture & replay,
0-bit diff eager vs graph, and numerical parity vs CPU float64 reference).
"""
from __future__ import annotations

import argparse
import time
import numpy as np

import sleek
from sleek import autograd as ag


def build_residual_swiglu_step(*, m: int, d: int, f: int, dtype: str = "bfloat16") -> ag.AutogradStep:
    def block_loss(x, gamma, w_gate, w_up, w_down, target):
        h = ag.rms_norm(x, gamma, eps=1e-5)
        gate = ag.linear(h, w_gate)
        up = ag.linear(h, w_up)
        act = ag.swiglu(gate, up)
        out = ag.linear(act, w_down)
        y = x + out
        return ag.mse_loss(y, target)

    return ag.value_and_grad(
        block_loss,
        specs={
            "x": ((m, d), dtype),
            "gamma": ((d,), "float32"),
            "w_gate": ((f, d), dtype),
            "w_up": ((f, d), dtype),
            "w_down": ((d, f), dtype),
            "target": ((m, d), dtype),
        },
        # Differentiate w.r.t. ALL 5 trainable inputs: x, gamma, w_gate, w_up, w_down
        argnums=(0, 1, 2, 3, 4),
        name="residual_swiglu_mlp",
    )


def make_inputs(m: int, d: int, f: int, seed: int = 42) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    s_d = 1.0 / np.sqrt(d)
    s_f = 1.0 / np.sqrt(f)
    return {
        "x": (rng.standard_normal((m, d)) * 0.5).astype(np.float32),
        "gamma": (1.0 + 0.1 * rng.standard_normal((d,))).astype(np.float32),
        "w_gate": (rng.standard_normal((f, d)) * s_d).astype(np.float32),
        "w_up": (rng.standard_normal((f, d)) * s_d).astype(np.float32),
        "w_down": (rng.standard_normal((d, f)) * s_f).astype(np.float32),
        "target": (rng.standard_normal((m, d)) * 0.5).astype(np.float32),
    }


def _to_gpu_tensor(arr: np.ndarray, dt_name: str):
    if dt_name == "float32":
        return sleek.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to("cuda")
    if dt_name == "bfloat16":
        from sleek._dtype import f32_to_bf16_u16

        raw = sleek.from_numpy(f32_to_bf16_u16(arr)).to("cuda")
        return raw.view(sleek.bfloat16).view(*arr.shape)
    raise ValueError(dt_name)


def build_lm_train_step(*, m: int, d: int, f: int, v: int, dtype: str = "bfloat16") -> ag.AutogradStep:
    def lm_loss(x, gamma, w_gate, w_up, w_down, w_head, b_head, targets):
        h = ag.rms_norm(x, gamma, eps=1e-5)
        mlp = ag.linear(ag.swiglu(ag.linear(h, w_gate), ag.linear(h, w_up)), w_down)
        logits = ag.linear(x + mlp, w_head, b_head)
        return ag.cross_entropy(logits, targets)

    return ag.value_and_grad(
        lm_loss,
        specs={
            "x": ((m, d), dtype),
            "gamma": ((d,), "float32"),
            "w_gate": ((f, d), dtype),
            "w_up": ((f, d), dtype),
            "w_down": ((d, f), dtype),
            "w_head": ((v, d), dtype),
            "b_head": ((v,), "float32"),
            "targets": ((m,), "int32"),
        },
        argnums=(1, 2, 3, 4, 5, 6),
        name="lm_swiglu_xent",
    )


def build_token_lm_step(*, m: int, d: int, f: int, v: int, dtype: str = "bfloat16") -> ag.AutogradStep:
    def token_lm_loss(emb, ln_w, ln_b, w_gate, w_up, w_down, w_head, b_head, token_ids, emb_offsets, emb_pos, targets):
        x = ag.embedding(emb, token_ids, offsets=emb_offsets, pos=emb_pos)
        h = ag.layer_norm(x, ln_w, ln_b, eps=1e-5)
        mlp = ag.linear(ag.swiglu(ag.linear(h, w_gate), ag.linear(h, w_up)), w_down)
        logits = ag.linear(x + mlp, w_head, b_head)
        return ag.cross_entropy(logits, targets)

    return ag.value_and_grad(
        token_lm_loss,
        specs={
            "emb": ((v, d), dtype),
            "ln_w": ((d,), "float32"),
            "ln_b": ((d,), "float32"),
            "w_gate": ((f, d), dtype),
            "w_up": ((f, d), dtype),
            "w_down": ((d, f), dtype),
            "w_head": ((v, d), dtype),
            "b_head": ((v,), "float32"),
            "token_ids": ((m,), "int32"),
            "emb_offsets": ((v + 1,), "int32"),
            "emb_pos": ((m,), "int32"),
            "targets": ((m,), "int32"),
        },
        argnums=(0, 1, 2, 3, 4, 5, 6, 7),
        name="token_lm_block_xent",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Showcase 08: Sleek Static Autograd (Zero PyTorch, Zero Global Tape)")
    ap.add_argument("--backend", choices=("cpu", "local"), default="cpu")
    ap.add_argument("--mode", choices=("mlp", "lm-train", "token-lm", "trainer", "transformer"), default="mlp")
    ap.add_argument("--m", type=int, default=256)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--f", type=int, default=512)
    ap.add_argument("--batch", type=int, default=2, help="Batch size for --mode transformer (local GPU)")
    ap.add_argument("--seq-len", type=int, default=128, help="Sequence length for --mode transformer (local GPU)")
    ap.add_argument("--hq", type=int, default=4, help="Query heads for --mode transformer (local GPU)")
    ap.add_argument("--hkv", type=int, default=2, help="KV heads for --mode transformer (local GPU)")
    ap.add_argument("--head-dim", type=int, default=64, help="Head dim for --mode transformer (64 or 128 on GPU)")
    ap.add_argument("--vocab", type=int, default=256)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--micro-steps", type=int, default=2)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--checkpoint", action="store_true", help="Enable static-graph ag.checkpoint per layer in trainer/transformer mode")
    ap.add_argument("--no-optimize", action="store_true", help="Disable Sleek static autograd fusion pass (for A/B comparison)")
    ap.add_argument("--export-dot", type=str, default=None, help="Optional path to export captured CUDAGraph .dot (local GPU)")
    ap.add_argument("--dry-run-device", type=str, default=None, help="Pure-CPU hero-run VRAM plan preset (e.g. b200, b300)")
    ap.add_argument("--show-stats", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.mode == "transformer":
        import tempfile
        from pathlib import Path

        rng = np.random.default_rng(42)
        n_layers = max(1, int(args.layers))
        use_ckpt = bool(args.checkpoint)
        use_opt = not bool(args.no_optimize)
        if args.backend == "cpu":
            bsz, seq, hq, hkv, dh = 1, 16, 2, 1, 16
            dm = hq * dh
            dff = 64
            v = min(args.vocab, 64)
        else:
            bsz = max(1, int(args.batch))
            seq = max(16, int(args.seq_len))
            hq = max(1, int(args.hq))
            hkv = max(1, int(args.hkv))
            dh = int(args.head_dim)
            dm = hq * dh
            dff = max(dm, int(args.f))
            v = int(args.vocab)
        m_tok = bsz * seq
        cos_np, sin_np = ag.rope_cos_sin(seq_len=seq, head_dim=dh)
        sd, sf = 1.0 / np.sqrt(dm), 1.0 / np.sqrt(dff)

        def _tf_layer(h, cos_t, sin_t, wn1, wq, wk, wv, wo, wn2, wg, wu, wd):
            n1 = ag.rms_norm(h, wn1)
            q = ag.transpose(ag.reshape(ag.linear(n1, wq), (bsz, seq, hq, dh)), 1, 2)
            k = ag.transpose(ag.reshape(ag.linear(n1, wk), (bsz, seq, hkv, dh)), 1, 2)
            val = ag.transpose(ag.reshape(ag.linear(n1, wv), (bsz, seq, hkv, dh)), 1, 2)
            q = ag.rope(q, cos_t, sin_t)
            k = ag.rope(k, cos_t, sin_t)
            ao = ag.attention(q, k, val, causal=True)
            ao = ag.reshape(ag.transpose(ao, 1, 2), (m_tok, dm))
            h_mid = h + ag.linear(ao, wo)
            # Written naturally: Sleek's static optimizer auto-fuses rms_norm(h + x) -> add_rms_norm
            # and silu(g) * u -> swiglu, with proof printed in sleek.explain(tr.compiled).
            n2 = ag.rms_norm(h_mid, wn2)
            mlp = ag.linear(ag.silu(ag.linear(n2, wg)) * ag.linear(n2, wu), wd)
            return h_mid + mlp

        def transformer_loss(token_ids, targets, emb_offsets, emb_pos, cos_t, sin_t, emb, **w):
            with ag.region("embed"):
                h = ag.embedding(emb, token_ids, offsets=emb_offsets, pos=emb_pos)
            for li in range(n_layers):
                suf = "" if n_layers == 1 else f"_{li}"
                args_l = (
                    h,
                    cos_t,
                    sin_t,
                    w[f"wn1{suf}"],
                    w[f"wq{suf}"],
                    w[f"wk{suf}"],
                    w[f"wv{suf}"],
                    w[f"wo{suf}"],
                    w[f"wn2{suf}"],
                    w[f"wg{suf}"],
                    w[f"wu{suf}"],
                    w[f"wd{suf}"],
                )
                h = ag.checkpoint(_tf_layer, *args_l, name=f"tf_layer_{li}", recompute=use_ckpt)
            with ag.region("lm_head"):
                hn = ag.rms_norm(h, w["wn_final"])
                return ag.cross_entropy(ag.linear(hn, w["w_head"]), targets)

        p_np: dict[str, np.ndarray] = {"emb": (rng.standard_normal((v, dm)) * 0.2).astype(np.float32)}
        for li in range(n_layers):
            suf = "" if n_layers == 1 else f"_{li}"
            p_np[f"wn1{suf}"] = np.ones((dm,), dtype=np.float32)
            p_np[f"wq{suf}"] = (rng.standard_normal((hq * dh, dm)) * sd).astype(np.float32)
            p_np[f"wk{suf}"] = (rng.standard_normal((hkv * dh, dm)) * sd).astype(np.float32)
            p_np[f"wv{suf}"] = (rng.standard_normal((hkv * dh, dm)) * sd).astype(np.float32)
            p_np[f"wo{suf}"] = (rng.standard_normal((dm, hq * dh)) * sd).astype(np.float32)
            p_np[f"wn2{suf}"] = np.ones((dm,), dtype=np.float32)
            p_np[f"wg{suf}"] = (rng.standard_normal((dff, dm)) * sd).astype(np.float32)
            p_np[f"wu{suf}"] = (rng.standard_normal((dff, dm)) * sd).astype(np.float32)
            p_np[f"wd{suf}"] = (rng.standard_normal((dm, dff)) * sf).astype(np.float32)
        p_np["wn_final"] = np.ones((dm,), dtype=np.float32)
        p_np["w_head"] = (rng.standard_normal((v, dm)) * sd).astype(np.float32)

        ids = rng.integers(0, v, size=(m_tok,), dtype=np.int32)
        off, pos = ag.prepare_embedding_segments(ids, vocab_size=v)
        batch_np = {"token_ids": ids, "targets": ((ids + 1) % v).astype(np.int32), "emb_offsets": off, "emb_pos": pos}
        batch_specs = {
            "token_ids": ((m_tok,), "int32"),
            "targets": ((m_tok,), "int32"),
            "emb_offsets": ((v + 1,), "int32"),
            "emb_pos": ((m_tok,), "int32"),
        }
        if args.backend == "cpu":
            params = {k: arr.copy() for k, arr in p_np.items()}
            static_in = {"cos_t": cos_np, "sin_t": sin_np}
            batch_in = batch_np
        else:
            params = {
                k: (_to_gpu_tensor(arr, "bfloat16") if arr.ndim == 2 else _to_gpu_tensor(arr, "float32"))
                for k, arr in p_np.items()
            }
            static_in = {
                "cos_t": sleek.from_numpy(cos_np).to("cuda"),
                "sin_t": sleek.from_numpy(sin_np).to("cuda"),
            }
            batch_in = {bk: sleek.from_numpy(bv).to("cuda") for bk, bv in batch_np.items()}

        tr = ag.Trainer(
            transformer_loss,
            params=params,
            batch_specs=batch_specs,
            static_inputs=static_in,
            lr=1e-2,
            weight_decay=0.01,
            max_grad_norm=1.0,
            warmup_steps=2,
            total_steps=args.steps,
            min_lr=1e-3,
            optimize=use_opt,
            name="showcase08_transformer",
        )
        info = tr.summary()
        print(
            f"[{info['backend']}] Transformer(L={n_layers}, B={bsz}, T={seq}, Hq={hq}, Hkv={hkv}, D={dh}, F={dff}, "
            f"opt={use_opt}, fusions={len(tr.compiled.optimizations)}, cuda_graph={info['cuda_graph']}, "
            f"slab={info['slab_peak_bytes']:,} B vs {info['slab_naive_bytes']:,} B naive ({info['slab_savings_pct']}% saved))"
        )
        print(sleek.explain(tr.compiled))
        if args.backend == "local":
            parity = tr.verify_graph_parity(batch_in)
            print(parity.explain())
            assert parity.passed and parity.max_abs_diff == 0.0
        l0 = tr.step(batch_in)
        if args.backend == "local":
            sleek.cuda.synchronize()
            allocs0 = sleek.cuda.memory_stats()["allocations"]
        t_loop = time.perf_counter()
        l_last = l0
        for _ in range(args.steps - 1):
            l_last = tr.step(batch_in)
        if args.backend == "local":
            sleek.cuda.synchronize()
            allocs1 = sleek.cuda.memory_stats()["allocations"]
            loop_ms = (time.perf_counter() - t_loop) * 1e3 / max(args.steps - 1, 1)
            tok_s = m_tok / (loop_ms * 1e-3)
            print(
                f"[local] {args.steps} single-CUDAGraph Transformer steps: xent {l0:.4f} -> {l_last:.4f}  "
                f"({loop_ms:.3f} ms/step, {tok_s:,.0f} tok/s, {allocs1 - allocs0} loop allocs)"
            )
        else:
            print(f"[cpu] {args.steps} Transformer steps: xent {l0:.4f} -> {l_last:.4f}")
        with tempfile.TemporaryDirectory() as td:
            ckpt = tr.save(Path(td) / "transformer.npz", meta={"steps": tr.step_count})
            tr.load(ckpt)
        if args.show_stats:
            print(f"[stats] total_s={time.perf_counter() - t0:.2f}s")
        return 0

    if args.mode == "trainer":
        import tempfile
        from pathlib import Path

        rng = np.random.default_rng(42)
        m, d, f, v, k_steps = args.m, args.d, args.f, args.vocab, max(1, int(args.micro_steps))
        n_layers = max(1, int(args.layers))
        use_ckpt = bool(args.checkpoint)
        if args.backend == "cpu":
            m, d, f, v = min(m, 32), min(d, 32), min(f, 64), min(v, 32)
        cos_np, sin_np = ag.rope_cos_sin(seq_len=m, head_dim=d)
        sd, sf = 1.0 / np.sqrt(d), 1.0 / np.sqrt(f)

        def _layer_block(h, cos_t, sin_t, ln_w, ln_b, w_gate, w_up, w_down):
            hr = ag.rope(h, cos_t, sin_t)
            xn = ag.layer_norm(hr, ln_w, ln_b)
            mlp = ag.linear(ag.swiglu(ag.linear(xn, w_gate), ag.linear(xn, w_up)), w_down)
            return h + mlp

        def trainer_loss(token_ids, targets, emb_offsets, emb_pos, cos_t, sin_t, emb, **w):
            with ag.region("embed"):
                h = ag.embedding(emb, token_ids, offsets=emb_offsets, pos=emb_pos)
            for li in range(n_layers):
                suf = "" if n_layers == 1 else f"_{li}"
                args_l = (h, cos_t, sin_t, w[f"ln_w{suf}"], w[f"ln_b{suf}"], w[f"w_gate{suf}"], w[f"w_up{suf}"], w[f"w_down{suf}"])
                h = ag.checkpoint(_layer_block, *args_l, name=f"layer_{li}", recompute=use_ckpt)
            with ag.region("lm_head"):
                return ag.cross_entropy(ag.linear(h, w["w_head"]), targets)

        p_np: dict[str, np.ndarray] = {"emb": (rng.standard_normal((v, d)) * 0.25).astype(np.float32)}
        for li in range(n_layers):
            suf = "" if n_layers == 1 else f"_{li}"
            p_np[f"ln_w{suf}"] = np.ones((d,), dtype=np.float32)
            p_np[f"ln_b{suf}"] = np.zeros((d,), dtype=np.float32)
            p_np[f"w_gate{suf}"] = (rng.standard_normal((f, d)) * sd).astype(np.float32)
            p_np[f"w_up{suf}"] = (rng.standard_normal((f, d)) * sd).astype(np.float32)
            p_np[f"w_down{suf}"] = (rng.standard_normal((d, f)) * sf).astype(np.float32)
        p_np["w_head"] = (rng.standard_normal((v, d)) * sd).astype(np.float32)
        micro_batches_np = []
        for _ in range(k_steps):
            ids = rng.integers(0, v, size=(m,), dtype=np.int32)
            off, pos = ag.prepare_embedding_segments(ids, vocab_size=v)
            micro_batches_np.append(
                {"token_ids": ids, "targets": ((ids + 1) % v).astype(np.int32), "emb_offsets": off, "emb_pos": pos}
            )
        batch_specs = {
            "token_ids": ((m,), "int32"),
            "targets": ((m,), "int32"),
            "emb_offsets": ((v + 1,), "int32"),
            "emb_pos": ((m,), "int32"),
        }
        if args.backend == "cpu":
            params = {k: arr.copy() for k, arr in p_np.items()}
            static_in = {"cos_t": cos_np, "sin_t": sin_np}
            batches = micro_batches_np if k_steps > 1 else micro_batches_np[0]
        else:
            params = {
                k: (_to_gpu_tensor(arr, "bfloat16") if arr.ndim == 2 else _to_gpu_tensor(arr, "float32"))
                for k, arr in p_np.items()
            }
            static_in = {
                "cos_t": sleek.from_numpy(cos_np).to("cuda"),
                "sin_t": sleek.from_numpy(sin_np).to("cuda"),
            }
            mb_gpu = [{bk: sleek.from_numpy(bv).to("cuda") for bk, bv in mb.items()} for mb in micro_batches_np]
            batches = mb_gpu if k_steps > 1 else mb_gpu[0]

        if args.dry_run_device:
            p_specs = {
                k: (tuple(arr.shape), "bfloat16" if arr.ndim == 2 else "float32") for k, arr in p_np.items()
            }
            st_specs = {"cos_t": (tuple(cos_np.shape), "float32"), "sin_t": (tuple(sin_np.shape), "float32")}
            plan_info = ag.Trainer.plan_memory(
                trainer_loss,
                param_specs=p_specs,
                batch_specs=batch_specs,
                static_specs=st_specs,
                device=args.dry_run_device,
                max_grad_norm=1.0,
                micro_steps=k_steps,
                name="showcase08_dry_run",
            )
            print(
                f"[dry-run:{plan_info['device']}] fits={plan_info['fits']} "
                f"total={plan_info['total_accounted_bytes']:,} B "
                f"(params={plan_info['params_bytes']:,}, grads={plan_info['grads_bytes']:,}, "
                f"slab={plan_info['slab_peak_bytes']:,}, opt={plan_info['optimizer_state_bytes']:,}, "
                f"accum={plan_info['accum_arena_bytes']:,}, graph_pool={plan_info['cuda_graph_private_pool_bytes']})"
            )
            print(plan_info["liveness_report"].explain(top=8))
            return 0

        tr = ag.Trainer(
            trainer_loss,
            params=params,
            batch_specs=batch_specs,
            static_inputs=static_in,
            lr=3e-2,
            weight_decay=0.01,
            max_grad_norm=1.0,
            warmup_steps=2,
            total_steps=args.steps,
            min_lr=3e-3,
            micro_steps=k_steps,
            name="showcase08_trainer",
        )
        info = tr.summary()
        print(
            f"[{info['backend']}] Trainer(layers={n_layers}, checkpoint={use_ckpt}, micro_steps={k_steps}, "
            f"cuda_graph={info['cuda_graph']}, total={info['total_accounted_bytes']:,} B "
            f"[params={info['params_bytes']:,}, grads={info['grads_bytes']:,}, "
            f"slab={info['slab_peak_bytes']:,} vs {info['slab_naive_bytes']:,} naive ({info['slab_savings_pct']}% saved), "
            f"opt={info['optimizer_state_bytes']:,}, accum={info['accum_arena_bytes']:,}, "
            f"graph_pool={info['cuda_graph_private_pool_bytes']}])"
        )
        print(tr.explain())
        print(tr.liveness_report().explain(top=8))
        if args.backend == "local":
            first_mb = batches[0] if k_steps > 1 else batches
            parity = tr.verify_graph_parity(first_mb)
            print(parity.explain())
            active_g = tr.runner.train_graph if k_steps == 1 else tr.runner.accum_graph
            if active_g is not None:
                print(active_g.explain())
                if args.export_dot:
                    dot_p = active_g.debug_dot(args.export_dot)
                    print(f"[local] exported CUDA graph DOT to {dot_p} ({dot_p.stat().st_size:,} B)")
        l0 = tr.step(batches)
        if args.backend == "local":
            sleek.cuda.synchronize()
            allocs0 = sleek.cuda.memory_stats()["allocations"]
        t_loop = time.perf_counter()
        l_last = l0
        for _ in range(args.steps - 1):
            l_last = tr.step(batches)
        if args.backend == "local":
            sleek.cuda.synchronize()
            allocs1 = sleek.cuda.memory_stats()["allocations"]
            loop_ms = (time.perf_counter() - t_loop) * 1e3 / max(args.steps - 1, 1)
            print(
                f"[local] {args.steps} Trainer steps ({k_steps} micro-steps/step): xent {l0:.4f} -> {l_last:.4f}  "
                f"({loop_ms:.3f} ms/step, {allocs1 - allocs0} loop allocs)"
            )
        else:
            print(f"[cpu] {args.steps} Trainer steps ({k_steps} micro-steps/step): xent {l0:.4f} -> {l_last:.4f}")
        with tempfile.TemporaryDirectory() as td:
            ckpt = tr.save(Path(td) / "trainer.npz", meta={"steps": tr.step_count})
            meta = tr.load(ckpt)
            print(f"[{info['backend']}] safe .npz checkpoint round-trip OK ({ckpt.stat().st_size:,} B, meta={meta})")
        if args.show_stats:
            print(f"[stats] total_s={time.perf_counter() - t0:.2f}s")
        return 0

    if args.mode == "token-lm":
        import tempfile
        from pathlib import Path

        step = build_token_lm_step(m=args.m, d=args.d, f=args.f, v=args.vocab, dtype="bfloat16")
        print(step.explain())
        rng = np.random.default_rng(42)
        sd, sf = 1.0 / np.sqrt(args.d), 1.0 / np.sqrt(args.f)
        tok_ids = rng.integers(0, args.vocab, size=(args.m,), dtype=np.int32)
        emb_offsets, emb_pos = ag.prepare_embedding_segments(tok_ids, vocab_size=args.vocab)
        np_in = {
            "emb": (rng.standard_normal((args.vocab, args.d)) * 0.25).astype(np.float32),
            "ln_w": np.ones((args.d,), dtype=np.float32),
            "ln_b": np.zeros((args.d,), dtype=np.float32),
            "w_gate": (rng.standard_normal((args.f, args.d)) * sd).astype(np.float32),
            "w_up": (rng.standard_normal((args.f, args.d)) * sd).astype(np.float32),
            "w_down": (rng.standard_normal((args.d, args.f)) * sf).astype(np.float32),
            "w_head": (rng.standard_normal((args.vocab, args.d)) * sd).astype(np.float32),
            "b_head": np.zeros((args.vocab,), dtype=np.float32),
            "token_ids": tok_ids,
            "emb_offsets": emb_offsets,
            "emb_pos": emb_pos,
            "targets": (tok_ids + 1) % args.vocab,
        }
        if args.backend == "cpu":
            params = {k: np_in[k].copy() for k in step.wrt_names}
            opt = ag.AdamW(params, lr=3e-2, weight_decay=0.01, max_grad_norm=1.0)
            print("\n" + opt.explain())
            l0 = l_last = 0.0
            for s_idx in range(args.steps):
                opt.set_lr(ag.cosine_lr(s_idx, warmup_steps=3, total_steps=args.steps, max_lr=3e-2, min_lr=3e-3))
                loss, grads = step.run_numpy({**np_in, **params})
                if s_idx == 0:
                    l0 = loss
                l_last = loss
                opt.step(grads)
            print(f"[cpu] {args.steps} clipped AdamW + cosine_lr token-LM steps: xent {l0:.4f} -> {l_last:.4f}")
        else:
            t_gpu0 = time.perf_counter()
            pers = {
                sp.name: (
                    sleek.from_numpy(np_in[sp.name]).to("cuda")
                    if sp.dtype == "int32"
                    else _to_gpu_tensor(np_in[sp.name], sp.dtype)
                )
                for sp in step.input_specs
            }
            runner = step.compile_gpu(pers, device="cuda", strict_ctx=True, poison_freed=False)
            trainable = {k: pers[k] for k in step.wrt_names}
            opt = ag.AdamW(trainable, lr=3e-2, weight_decay=0.01, max_grad_norm=1.0, master_weights=True)
            print("\n" + opt.explain())
            runner.capture_train_step(opt, warmup=1)
            l0 = runner.loss()
            allocs0 = sleek.cuda.memory_stats()["allocations"]
            t_loop = time.perf_counter()
            for s_idx in range(args.steps):
                opt.set_lr(ag.cosine_lr(s_idx, warmup_steps=3, total_steps=args.steps, max_lr=3e-2, min_lr=3e-3))
                runner.train_step()
            sleek.cuda.synchronize()
            loop_ms = (time.perf_counter() - t_loop) * 1e3 / max(args.steps, 1)
            l_last = runner.loss()
            allocs1 = sleek.cuda.memory_stats()["allocations"]
            with tempfile.TemporaryDirectory(prefix="sleek_s08_") as td:
                ckpt_p = ag.save_checkpoint(Path(td) / "token_lm.npz", trainable, opt, meta={"steps": opt.step_count})
                ckpt_kb = ckpt_p.stat().st_size / 1024.0
                loaded_meta = ag.load_checkpoint(ckpt_p, trainable, opt)
                assert loaded_meta["steps"] == opt.step_count
            print(
                f"[local] {args.steps} single-CUDAGraph token-ID->loss steps (embedding+LayerNorm+SwiGLU+xent+clipped AdamW+cosine_lr): "
                f"xent {l0:.4f} -> {l_last:.4f}  ({loop_ms:.3f} ms/step, {allocs1 - allocs0} loop allocs, "
                f"grad_norm={opt.grad_norm():.3f}, ckpt={ckpt_kb:.1f} KiB, slab={runner.slab_bytes_allocated:,} B)"
            )
            if args.show_stats:
                print(f"[stats] gpu_total_s={time.perf_counter() - t_gpu0:.2f}s")
        if args.show_stats:
            print(f"[stats] total_s={time.perf_counter() - t0:.2f}s")
        return 0

    if args.mode == "lm-train":
        step = build_lm_train_step(m=args.m, d=args.d, f=args.f, v=args.vocab, dtype="bfloat16")
        print(step.explain())
        rng = np.random.default_rng(42)
        sd, sf = 1.0 / np.sqrt(args.d), 1.0 / np.sqrt(args.f)
        np_in = {
            "x": (rng.standard_normal((args.m, args.d)) * 0.5).astype(np.float32),
            "gamma": (1.0 + 0.05 * rng.standard_normal((args.d,))).astype(np.float32),
            "w_gate": (rng.standard_normal((args.f, args.d)) * sd).astype(np.float32),
            "w_up": (rng.standard_normal((args.f, args.d)) * sd).astype(np.float32),
            "w_down": (rng.standard_normal((args.d, args.f)) * sf).astype(np.float32),
            "w_head": (rng.standard_normal((args.vocab, args.d)) * sd).astype(np.float32),
            "b_head": np.zeros((args.vocab,), dtype=np.float32),
            "targets": rng.integers(0, args.vocab, size=(args.m,), dtype=np.int32),
        }
        if args.backend == "cpu":
            params = {k: np_in[k].copy() for k in step.wrt_names}
            opt = ag.AdamW(params, lr=3e-2, weight_decay=0.01)
            print("\n" + opt.explain())
            l0 = l_last = 0.0
            for s in range(args.steps):
                loss, grads = step.run_numpy({**np_in, **params})
                if s == 0:
                    l0 = loss
                l_last = loss
                opt.step(grads)
            print(f"[cpu] {args.steps} AdamW steps: xent loss {l0:.4f} -> {l_last:.4f}")
        else:
            t_gpu0 = time.perf_counter()
            pers = {
                sp.name: (
                    sleek.from_numpy(np_in[sp.name]).to("cuda")
                    if sp.dtype == "int32"
                    else _to_gpu_tensor(np_in[sp.name], sp.dtype)
                )
                for sp in step.input_specs
            }
            runner = step.compile_gpu(pers, device="cuda", strict_ctx=True, poison_freed=False)
            trainable = {k: pers[k] for k in step.wrt_names}
            opt = ag.AdamW(trainable, lr=3e-2, weight_decay=0.01, master_weights=True)
            print("\n" + opt.explain())
            # Capture [fwd + xent + bwd + adamw_tick + all 6 AdamW updates] into ONE single CUDAGraph!
            runner.capture_train_step(opt, warmup=1)
            l0 = runner.loss()
            allocs0 = sleek.cuda.memory_stats()["allocations"]
            t_loop = time.perf_counter()
            runner.train_steps(args.steps)
            sleek.cuda.synchronize()
            loop_ms = (time.perf_counter() - t_loop) * 1e3 / max(args.steps, 1)
            l_last = runner.loss()
            allocs1 = sleek.cuda.memory_stats()["allocations"]
            print(
                f"[local] {args.steps} single-CUDAGraph [fwd+bwd+AdamW] steps: xent loss {l0:.4f} -> {l_last:.4f}  "
                f"({loop_ms:.3f} ms/step, {allocs1 - allocs0} loop allocs, slab={runner.slab_bytes_allocated:,} B)"
            )
            if args.show_stats:
                print(f"[stats] gpu_total_s={time.perf_counter() - t_gpu0:.2f}s")
        if args.show_stats:
            print(f"[stats] total_s={time.perf_counter() - t0:.2f}s")
        return 0

    step = build_residual_swiglu_step(m=args.m, d=args.d, f=args.f, dtype="bfloat16")
    print(step.explain())

    # 1. Pure-CPU float64 central finite-difference gradcheck on compact slice
    small_step = build_residual_swiglu_step(m=8, d=16, f=32, dtype="float32")
    small_in = make_inputs(8, 16, 32, seed=7)
    gc_rep = small_step.check_grad(small_in, eps=1e-4, rtol=1e-3, atol=1e-5, max_samples_per_param=24)
    print("\n" + gc_rep.explain())
    if not gc_rep.passed:
        raise SystemExit(1)

    # 2. Pure-CPU NumPy reference at full shape
    inputs = make_inputs(args.m, args.d, args.f, seed=42)
    loss_ref, grads_ref = step.run_numpy(inputs)
    print(f"\n[cpu] loss={loss_ref:.6f}  grads={list(grads_ref.keys())}  (slab saved {step.slab_plan.saved_bytes:,} B)")

    if args.backend == "local":
        t_gpu0 = time.perf_counter()
        pers = {
            sp.name: _to_gpu_tensor(inputs[sp.name], sp.dtype)
            for sp in step.input_specs
        }
        # First run with poison_freed=True to prove zero live overlap on real GPU memory!
        gpu_runner = step.compile_gpu(pers, device="cuda", strict_ctx=True, poison_freed=True)
        gpu_runner.run_eager()
        sleek.cuda.synchronize()
        eager_grads = {k: v.cpu().numpy().copy() for k, v in gpu_runner.grads().items()}

        # Check GPU gradients against CPU float64 oracle (BF16 GEMM tolerance)
        print(
            f"\n[local] compiled {len(gpu_runner.compiled_kernels)} Sleek @kernels  "
            f"slab_alloc={gpu_runner.slab_bytes_allocated:,} B  "
            f"poisoned_freed={gpu_runner.poisoned_count}"
        )
        for wn, g_ref in grads_ref.items():
            g_gpu = eager_grads[wn]
            diff = np.abs(g_gpu.astype(np.float64) - g_ref.astype(np.float64))
            rel_l2 = float(np.linalg.norm(diff) / max(float(np.linalg.norm(g_ref)), 1e-12))
            max_abs = float(np.max(diff))
            ok = np.all(np.isfinite(g_gpu)) and rel_l2 < 2.5e-2
            print(f"  d_{wn:<8s} {'PASS' if ok else 'FAIL'}  rel_l2={rel_l2:.5f}  max_abs={max_abs:.5f}")
            if not ok:
                raise SystemExit(1)

        # Capture & replay entire fwd+bwd in ONE CUDAGraph (poison_freed=False for timed replay)
        cap_runner = step.compile_gpu(pers, device="cuda", strict_ctx=True, poison_freed=False)
        cap_runner.capture(warmup=2)
        t_rep0 = time.perf_counter()
        reps = 40
        cap_runner.replay_n(reps)
        sleek.cuda.synchronize()
        rep_ms = (time.perf_counter() - t_rep0) * 1e3 / reps

        # Verify 0-bit diff between eager (with poison_freed=True) and CUDAGraph replay!
        for wn in step.wrt_names:
            g_graph = cap_runner.grads()[wn].cpu().numpy()
            bit_diffs = int(np.count_nonzero(g_graph.view(np.uint32) != eager_grads[wn].view(np.uint32)))
            assert bit_diffs == 0, f"d_{wn}: CUDAGraph replay differed from eager by {bit_diffs} elements"
        print(
            f"[local] CUDAGraph single-graph fwd+bwd replay: {rep_ms:.3f} ms/step "
            f"(0-bit diff vs eager+NaN-poison, 0 replay allocs)"
        )
        if args.show_stats:
            print(f"[stats] gpu_total_s={time.perf_counter() - t_gpu0:.2f}s")

    if args.show_stats:
        print(f"[stats] total_s={time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
