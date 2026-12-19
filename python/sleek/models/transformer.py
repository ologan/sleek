# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Minimalistic, data-flow Llama / SmolLM2 / Qwen2 transformer with CUDAGraph k-replay decode (zero PyTorch)."""
from __future__ import annotations

import itertools
import math
import os
from dataclasses import dataclass, field

import numpy as np
import sleek
import sleek.hosted as hosted
from . import attention as attn_mod
from . import layers as layers_mod
from .config import TransformerConfig
from .weights import Weights

_WS_GEN = itertools.count(1)


def build_rope_cos_sin(max_seq: int, head_dim: int, theta: float, *, device: str = "cuda") -> sleek.Tensor:
    """Precompute exact float64-derived ``[max_seq, head_dim]`` packed ``[cos(0..D/2), sin(0..D/2)]`` table."""
    inv_freq = 1.0 / (float(theta) ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)))
    angles = np.arange(max_seq, dtype=np.float64)[:, None] * inv_freq[None, :]
    table = np.concatenate([np.cos(angles), np.sin(angles)], axis=-1).astype(np.float32)
    return sleek.from_numpy(np.ascontiguousarray(table)).to(device)


@dataclass
class InferenceWorkspace:
    """Pre-allocated static workspace for prefill (up to ``max_prefill``) and CUDAGraph decode (zero per-step allocs)."""
    kv_cache: attn_mod.KVCache
    cos_sin: sleek.Tensor
    max_prefill: int
    n_splits: int
    # Ping-pong hidden states and projections (allocated at max_prefill capacity; slices used at live T)
    h0: sleek.Tensor
    h1: sleek.Tensor
    normed: sleek.Tensor
    qkv_buf: sleek.Tensor
    q_proj: sleek.Tensor
    q_rot: sleek.Tensor
    k_proj: sleek.Tensor
    v_proj: sleek.Tensor
    attn_out: sleek.Tensor
    lse_buf: sleek.Tensor
    o_proj: sleek.Tensor
    gate: sleek.Tensor
    up: sleek.Tensor
    swiglu: sleek.Tensor
    down: sleek.Tensor
    logits: sleek.Tensor
    # Split-KV decode scratch
    part_o: sleek.Tensor
    part_ml: sleek.Tensor
    # Device-resident generation state (100% CUDAGraph-safe k-replay loop)
    cur_tok: sleek.Tensor
    pos_dev: sleek.Tensor
    out_tokens: sleek.Tensor
    prompt_buf: sleek.Tensor
    generation: int = field(default_factory=lambda: next(_WS_GEN))
    _graph_cache: dict[tuple[int, int, bool], sleek.cuda.CUDAGraph] = field(default_factory=dict, repr=False)

    @classmethod
    def allocate(cls, cfg: TransformerConfig, *, max_seq: int = 512, max_prefill: int = 256,
                 n_splits: int = 8, device: str = "cuda") -> "InferenceWorkspace":
        bf16 = sleek.bfloat16
        return cls(
            kv_cache=attn_mod.KVCache.allocate(cfg.num_hidden_layers, max_seq, cfg.num_key_value_heads, cfg.head_dim, device=device),
            cos_sin=build_rope_cos_sin(max_seq, cfg.head_dim, cfg.rope_theta, device=device),
            max_prefill=max_prefill,
            n_splits=n_splits,
            h0=sleek.empty((max_prefill, cfg.hidden_size), dtype=bf16, device=device),
            h1=sleek.empty((max_prefill, cfg.hidden_size), dtype=bf16, device=device),
            normed=sleek.empty((max_prefill, cfg.hidden_size), dtype=bf16, device=device),
            qkv_buf=sleek.empty((1, cfg.q_dim + 2 * cfg.kv_dim), dtype=bf16, device=device),
            q_proj=sleek.empty((max_prefill, cfg.q_dim), dtype=bf16, device=device),
            q_rot=sleek.empty((max_prefill, cfg.q_dim), dtype=bf16, device=device),
            k_proj=sleek.empty((max_prefill, cfg.kv_dim), dtype=bf16, device=device),
            v_proj=sleek.empty((max_prefill, cfg.kv_dim), dtype=bf16, device=device),
            attn_out=sleek.empty((max_prefill, cfg.q_dim), dtype=bf16, device=device),
            lse_buf=sleek.empty((max_prefill, cfg.num_attention_heads), dtype=sleek.float32, device=device),
            o_proj=sleek.empty((max_prefill, cfg.hidden_size), dtype=bf16, device=device),
            gate=sleek.empty((max_prefill, cfg.intermediate_size), dtype=bf16, device=device),
            up=sleek.empty((max_prefill, cfg.intermediate_size), dtype=bf16, device=device),
            swiglu=sleek.empty((max_prefill, cfg.intermediate_size), dtype=bf16, device=device),
            down=sleek.empty((max_prefill, cfg.hidden_size), dtype=bf16, device=device),
            logits=sleek.empty((max_prefill, cfg.vocab_size), dtype=bf16, device=device),
            part_o=sleek.empty((cfg.num_attention_heads * n_splits, cfg.head_dim), dtype=sleek.float32, device=device),
            part_ml=sleek.empty((cfg.num_attention_heads * n_splits, 2), dtype=sleek.float32, device=device),
            cur_tok=sleek.zeros((1,), dtype=sleek.int32, device=device),
            pos_dev=sleek.zeros((1,), dtype=sleek.int32, device=device),
            out_tokens=sleek.zeros((max_seq,), dtype=sleek.int32, device=device),
            prompt_buf=sleek.zeros((max_prefill,), dtype=sleek.int32, device=device),
        )


class LlamaModel:
    """Minimalistic, zero-PyTorch Llama / SmolLM2 transformer over Sleek DSL kernels."""

    _PDL_CATALOG_DECODE = frozenset({
        "embed_gather_bf16",
        "rms_gemv_bf16",
        "rope_kv_write_bf16",
        "gemv_residual_bf16",
        "rms_swiglu_gemv_bf16",
        "argmax_step_bf16",
        "attn_decode_gqa_split",
        "attn_decode_gqa_merge",
    })

    @classmethod
    def _nopdl_kernel(cls, prog_name: str) -> hosted.Kernel:
        """Load the verified non-PDL decode switch-back kernel from the catalog (``SLEEK_DECODE_PDL=0``)."""
        if prog_name not in cls._PDL_CATALOG_DECODE:
            return hosted.kernel(prog_name)
        return hosted.kernel(f"{prog_name}_nopdl")

    @staticmethod
    def _resolve_pdl(use_pdl: bool | None) -> bool:
        if use_pdl is not None:
            return bool(use_pdl)
        return os.environ.get("SLEEK_DECODE_PDL", "1").strip().lower() not in ("0", "false", "no")

    def __init__(self, cfg: TransformerConfig, weights: Weights):
        self.cfg = cfg
        self.weights = weights
        self._k_embed = hosted.kernel("embed_gather_bf16")
        self._k_rms = hosted.kernel("rms_norm_bf16")
        self._k_rope = hosted.kernel("rope_kv_write_bf16")
        self._k_swiglu = hosted.kernel("swiglu_bf16")
        self._k_add = hosted.kernel("residual_add_bf16")
        self._k_gemm = hosted.kernel("bf16_gemm")
        self._k_gemv = hosted.kernel("bf16_gemv")
        self._k_rms_gemv = hosted.kernel("rms_gemv_bf16")
        self._k_rms_swiglu_gemv = hosted.kernel("rms_swiglu_gemv_bf16")
        self._k_gemv_res = hosted.kernel("gemv_residual_bf16")
        self._k_argmax = hosted.kernel("argmax_step_bf16")
        self._k_attn_split = hosted.kernel("attn_decode_gqa_split")
        self._k_attn_merge = hosted.kernel("attn_decode_gqa_merge")
        self._k_attn_sc = hosted.kernel("attn_prefill_gqa")
        self._k_attn_tc = (
            hosted.kernel("attn_prefill_tc_gqa_d64")
            if cfg.head_dim == 64
            else (hosted.kernel("attn_prefill_tc_gqa_d128") if cfg.head_dim == 128 else None)
        )
        self._lcache = hosted.LaunchCache(limit=2048)

    @classmethod
    def from_pretrained(cls, path: str | os.PathLike[str], *, device: str = "cuda") -> "LlamaModel":
        cfg = TransformerConfig.from_hf_json(path)
        w = Weights.from_safetensors(cfg, path, device=device)
        return cls(cfg, w)

    def kernels_per_decode_token(self, *, use_fused: bool = True) -> int:
        """Exact CUDA kernel launch count per decoded token."""
        if use_fused:
            # embed(1) + L * [rms_qkv, rope, attn_split, attn_merge, o_res, rms_swiglu, down_res](7) + final_rms_lm(1) + argmax(1)
            return 1 + 7 * self.cfg.num_hidden_layers + 2
        # embed(1) + L * [rms, q, k, v, rope, split, merge, o, add, rms, gate, up, swiglu, down, add](15) + rms(1) + lm(1) + argmax(1)
        return 1 + 15 * self.cfg.num_hidden_layers + 3

    def _run_cached(self, tag: tuple, kern: hosted.Kernel, **kwargs) -> None:
        self._lcache.run(tag, lambda: kern.prepare(**kwargs))

    def _prefill_linear(self, tag_prefix: tuple, x: sleek.Tensor, w: sleek.Tensor, y: sleek.Tensor) -> None:
        """Proposal 3.1: prefill ALWAYS calls the matrix-multiply kernel explicitly (no silent M == 1 switch)."""
        layers_mod.linear_gemm_bf16(x, w, y, cache=self._lcache, tag=("gemm",) + tag_prefix)

    def prefill(self, token_ids: np.ndarray | list[int], ws: InferenceWorkspace, *,
                use_tc: bool = True, window: int = 0) -> sleek.Tensor:
        """Run full causal prefill over ``token_ids`` (length ``T <= ws.max_prefill``), populating ``ws.kv_cache``.

        Returns view ``ws.logits[:T]`` (``BF16[T, vocab_size]``) and initializes ``ws.pos_dev = T`` and
        ``ws.cur_tok = argmax(logits[T - 1])`` ready for CUDAGraph decode steps!
        """
        cfg = self.cfg
        toks_np = np.asarray(token_ids, dtype=np.int32).reshape(-1)
        t_len = int(toks_np.shape[0])
        if t_len <= 0 or t_len > ws.max_prefill or t_len > ws.kv_cache.max_seq:
            raise ValueError(f"prompt length {t_len} outside [1, min({ws.max_prefill}, {ws.kv_cache.max_seq})]")
        ws.prompt_buf[:t_len].copy_(sleek.from_numpy(toks_np))
        ws.pos_dev.zero_()

        wg, wsg = self.weights.generation, ws.generation
        h0 = ws.h0[:t_len]
        h1 = ws.h1[:t_len]
        normed = ws.normed[:t_len]
        qp = ws.q_proj[:t_len]
        qr = ws.q_rot[:t_len]
        kp = ws.k_proj[:t_len]
        vp = ws.v_proj[:t_len]
        ao = ws.attn_out[:t_len]
        lse = ws.lse_buf[:t_len]
        op = ws.o_proj[:t_len]
        gt = ws.gate[:t_len]
        up = ws.up[:t_len]
        sw = ws.swiglu[:t_len]
        dn = ws.down[:t_len]
        lg = ws.logits[:t_len]

        layers_mod.embed_gather_bf16(
            ws.prompt_buf[:t_len], self.weights.embed_tokens, h0,
            t_len=t_len, cols=cfg.hidden_size, cache=self._lcache, tag=("pf_emb", wg, wsg, t_len),
        )
        inter = cfg.rope_interleaved
        sc = 1.0 / math.sqrt(cfg.head_dim)
        use_tc_eff = bool(use_tc and self._k_attn_tc is not None)
        if not use_tc_eff and window != 0:
            raise ValueError(f"scalar prefill switch-back does not support window={window}")
        for i, lw in enumerate(self.weights.layers):
            layers_mod.rms_norm_infer(
                h0, lw.input_layernorm, normed, eps=cfg.rms_norm_eps,
                t_len=t_len, cols=cfg.hidden_size, cache=self._lcache, tag=("pf_rms0", wg, wsg, t_len, i),
            )
            self._prefill_linear(("pf_q", wg, wsg, t_len, i), normed, lw.q_proj, qp)
            self._prefill_linear(("pf_k", wg, wsg, t_len, i), normed, lw.k_proj, kp)
            self._prefill_linear(("pf_v", wg, wsg, t_len, i), normed, lw.v_proj, vp)
            layers_mod.rope_kv_write_bf16(
                qp, kp, vp, ws.cos_sin, ws.pos_dev, qr, ws.kv_cache.k[i], ws.kv_cache.v[i],
                h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads, head_dim=cfg.head_dim,
                interleaved=inter, t_len=t_len, cache=self._lcache, tag=("pf_rope", wg, wsg, t_len, i),
            )
            if use_tc_eff:
                self._run_cached(
                    ("pf_attn_tc", wg, wsg, t_len, i, window), self._k_attn_tc,
                    q=qr, k=ws.kv_cache.k[i][:t_len], v=ws.kv_cache.v[i][:t_len], o=ao, lse=lse,
                    t_len=t_len, tkv=t_len, h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads,
                    q_offset=0, window=int(window), scale=sc,
                )
            else:
                self._run_cached(
                    ("pf_attn_sc", wg, wsg, t_len, i), self._k_attn_sc,
                    q=qr, k=ws.kv_cache.k[i][:t_len], v=ws.kv_cache.v[i][:t_len], o=ao,
                    t_len=t_len, tkv=t_len, h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads,
                    head_dim=cfg.head_dim, q_offset=0, scale=sc,
                )
            self._prefill_linear(("pf_o", wg, wsg, t_len, i), ao, lw.o_proj, op)
            layers_mod.residual_add_bf16(
                h0, op, h1, t_len=t_len, cols=cfg.hidden_size, cache=self._lcache, tag=("pf_add0", wg, wsg, t_len, i),
            )
            layers_mod.rms_norm_infer(
                h1, lw.post_attention_layernorm, normed, eps=cfg.rms_norm_eps,
                t_len=t_len, cols=cfg.hidden_size, cache=self._lcache, tag=("pf_rms1", wg, wsg, t_len, i),
            )
            self._prefill_linear(("pf_gate", wg, wsg, t_len, i), normed, lw.gate_proj, gt)
            self._prefill_linear(("pf_up", wg, wsg, t_len, i), normed, lw.up_proj, up)
            layers_mod.swiglu_bf16(
                gt, up, sw, t_len=t_len, cols=cfg.intermediate_size, cache=self._lcache, tag=("pf_swiglu", wg, wsg, t_len, i),
            )
            self._prefill_linear(("pf_down", wg, wsg, t_len, i), sw, lw.down_proj, dn)
            layers_mod.residual_add_bf16(
                h1, dn, h0, t_len=t_len, cols=cfg.hidden_size, cache=self._lcache, tag=("pf_add1", wg, wsg, t_len, i),
            )

        layers_mod.rms_norm_infer(
            h0, self.weights.norm, normed, eps=cfg.rms_norm_eps,
            t_len=t_len, cols=cfg.hidden_size, cache=self._lcache, tag=("pf_rms_f", wg, wsg, t_len),
        )
        self._prefill_linear(("pf_lm", wg, wsg, t_len), normed, self.weights.lm_head, lg)
        # Seed device decode state from last prompt token's logits: writes cur_tok & out_tokens[t_len-1], sets pos_dev = t_len
        ws.pos_dev.copy_(sleek.from_numpy(np.array([t_len - 1], dtype=np.int32)))
        layers_mod.argmax_step_bf16(
            lg[t_len - 1:t_len], ws.cur_tok, ws.pos_dev, ws.out_tokens,
            vocab_size=cfg.vocab_size, max_out=ws.kv_cache.max_seq,
            cache=self._lcache, tag=("pf_argmax", wg, wsg, t_len),
        )
        return lg

    def decode_step(self, ws: InferenceWorkspace, *, use_fused: bool = True,
                    use_pdl: bool | None = None) -> sleek.Tensor:
        """One 100% CUDAGraph-capturable autoregressive decode step (reads ``ws.cur_tok[0]`` and ``ws.pos_dev[0]``).

        When ``use_fused=True`` (default), executes 7 kernels/layer (213 total for 30-layer SmolLM2):
        ``rms_gemv(QKV)``, ``rope_kv_write``, ``attn_split``, ``attn_merge``, ``gemv_residual(O+res)``,
        ``rms_swiglu_gemv(gate+up+SwiGLU)``, ``gemv_residual(down+res)``.
        Set ``use_fused=False`` for the 15-kernel/layer (454 total) switch-back path.
        Set ``use_pdl=True`` (or ``SLEEK_DECODE_PDL=1``) to enable Blackwell PDL overlap on decode kernels.
        """
        pdl = self._resolve_pdl(use_pdl)
        kfn = hosted.kernel if pdl else self._nopdl_kernel
        k_split = self._k_attn_split if pdl else self._nopdl_kernel("attn_decode_gqa_split")
        k_merge = self._k_attn_merge if pdl else self._nopdl_kernel("attn_decode_gqa_merge")
        pt = 1 if pdl else 0
        cfg = self.cfg
        wg, wsg = self.weights.generation, ws.generation
        h0 = ws.h0[:1]
        h1 = ws.h1[:1]
        normed = ws.normed[:1]
        qr = ws.q_rot[:1]
        ao = ws.attn_out[:1]
        sw = ws.swiglu[:1]
        lg = ws.logits[:1]
        inter = 1 if cfg.rope_interleaved else 0
        sc = 1.0 / math.sqrt(cfg.head_dim)

        layers_mod.embed_gather_bf16(
            ws.cur_tok, self.weights.embed_tokens, h0,
            t_len=1, cols=cfg.hidden_size, kernel_fn=kfn, cache=self._lcache, tag=("dc_emb", wg, wsg, pt),
        )
        if use_fused:
            qkv1 = ws.qkv_buf
            qkv_flat = qkv1.view(cfg.q_dim + 2 * cfg.kv_dim)
            qp = qkv_flat[:cfg.q_dim].view(1, cfg.q_dim)
            kp = qkv_flat[cfg.q_dim:cfg.q_dim + cfg.kv_dim].view(1, cfg.kv_dim)
            vp = qkv_flat[cfg.q_dim + cfg.kv_dim:].view(1, cfg.kv_dim)
            qkv_dim = cfg.q_dim + 2 * cfg.kv_dim
            for i, lw in enumerate(self.weights.layers):
                layers_mod.rms_linear_gemv_bf16(
                    h0, lw.input_layernorm, lw.qkv_proj, qkv1, eps=cfg.rms_norm_eps,
                    n_dim=qkv_dim, k_dim=cfg.hidden_size, kernel_fn=kfn, cache=self._lcache, tag=("dcf_qkv", wg, wsg, i, pt),
                )
                layers_mod.rope_kv_write_bf16(
                    qp, kp, vp, ws.cos_sin, ws.pos_dev, qr, ws.kv_cache.k[i], ws.kv_cache.v[i],
                    h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads, head_dim=cfg.head_dim,
                    interleaved=bool(inter), t_len=1, kernel_fn=kfn, cache=self._lcache, tag=("dcf_rope", wg, wsg, i, pt),
                )
                self._run_cached(
                    ("dcf_as", wg, wsg, i, pt), k_split,
                    q=qr, k_cache=ws.kv_cache.k[i], v_cache=ws.kv_cache.v[i], pos_dev=ws.pos_dev,
                    part_o=ws.part_o, part_ml=ws.part_ml,
                    h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads,
                    head_dim=cfg.head_dim, n_splits=ws.n_splits, scale=sc,
                )
                self._run_cached(
                    ("dcf_am", wg, wsg, i, pt), k_merge,
                    part_o=ws.part_o, part_ml=ws.part_ml, o=ao,
                    h_q=cfg.num_attention_heads, head_dim=cfg.head_dim, n_splits=ws.n_splits,
                )
                layers_mod.linear_gemv_residual_bf16(
                    ao, lw.o_proj, h0, h1, n_dim=cfg.hidden_size, k_dim=cfg.q_dim,
                    kernel_fn=kfn, cache=self._lcache, tag=("dcf_ores", wg, wsg, i, pt),
                )
                layers_mod.rms_swiglu_gemv_bf16(
                    h1, lw.post_attention_layernorm, lw.gate_up_proj, sw, eps=cfg.rms_norm_eps,
                    inter_dim=cfg.intermediate_size, k_dim=cfg.hidden_size,
                    kernel_fn=kfn, cache=self._lcache, tag=("dcf_mlp", wg, wsg, i, pt),
                )
                layers_mod.linear_gemv_residual_bf16(
                    sw, lw.down_proj, h1, h0, n_dim=cfg.hidden_size, k_dim=cfg.intermediate_size,
                    kernel_fn=kfn, cache=self._lcache, tag=("dcf_dres", wg, wsg, i, pt),
                )
            layers_mod.rms_linear_gemv_bf16(
                h0, self.weights.norm, self.weights.lm_head, lg, eps=cfg.rms_norm_eps,
                n_dim=cfg.vocab_size, k_dim=cfg.hidden_size, kernel_fn=kfn, cache=self._lcache, tag=("dcf_lm", wg, wsg, pt),
            )
        else:
            qp = ws.q_proj[:1]
            kp = ws.k_proj[:1]
            vp = ws.v_proj[:1]
            op = ws.o_proj[:1]
            gt = ws.gate[:1]
            up = ws.up[:1]
            dn = ws.down[:1]
            for i, lw in enumerate(self.weights.layers):
                layers_mod.rms_norm_infer(
                    h0, lw.input_layernorm, normed, eps=cfg.rms_norm_eps,
                    t_len=1, cols=cfg.hidden_size, kernel_fn=kfn, cache=self._lcache, tag=("dcu_rms0", wg, wsg, i, pt),
                )
                layers_mod.linear_gemv_bf16(normed, lw.q_proj, qp, n_dim=cfg.q_dim, k_dim=cfg.hidden_size, kernel_fn=kfn, cache=self._lcache, tag=("dcu_q", wg, wsg, i, pt))
                layers_mod.linear_gemv_bf16(normed, lw.k_proj, kp, n_dim=cfg.kv_dim, k_dim=cfg.hidden_size, kernel_fn=kfn, cache=self._lcache, tag=("dcu_k", wg, wsg, i, pt))
                layers_mod.linear_gemv_bf16(normed, lw.v_proj, vp, n_dim=cfg.kv_dim, k_dim=cfg.hidden_size, kernel_fn=kfn, cache=self._lcache, tag=("dcu_v", wg, wsg, i, pt))
                layers_mod.rope_kv_write_bf16(
                    qp, kp, vp, ws.cos_sin, ws.pos_dev, qr, ws.kv_cache.k[i], ws.kv_cache.v[i],
                    h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads, head_dim=cfg.head_dim,
                    interleaved=bool(inter), t_len=1, kernel_fn=kfn, cache=self._lcache, tag=("dcu_rope", wg, wsg, i, pt),
                )
                self._run_cached(
                    ("dcu_as", wg, wsg, i, pt), k_split,
                    q=qr, k_cache=ws.kv_cache.k[i], v_cache=ws.kv_cache.v[i], pos_dev=ws.pos_dev,
                    part_o=ws.part_o, part_ml=ws.part_ml,
                    h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads,
                    head_dim=cfg.head_dim, n_splits=ws.n_splits, scale=sc,
                )
                self._run_cached(
                    ("dcu_am", wg, wsg, i, pt), k_merge,
                    part_o=ws.part_o, part_ml=ws.part_ml, o=ao,
                    h_q=cfg.num_attention_heads, head_dim=cfg.head_dim, n_splits=ws.n_splits,
                )
                layers_mod.linear_gemv_bf16(ao, lw.o_proj, op, n_dim=cfg.hidden_size, k_dim=cfg.q_dim, kernel_fn=kfn, cache=self._lcache, tag=("dcu_o", wg, wsg, i, pt))
                layers_mod.residual_add_bf16(h0, op, h1, t_len=1, cols=cfg.hidden_size, kernel_fn=kfn, cache=self._lcache, tag=("dcu_add0", wg, wsg, i, pt))
                layers_mod.rms_norm_infer(
                    h1, lw.post_attention_layernorm, normed, eps=cfg.rms_norm_eps,
                    t_len=1, cols=cfg.hidden_size, kernel_fn=kfn, cache=self._lcache, tag=("dcu_rms1", wg, wsg, i, pt),
                )
                layers_mod.linear_gemv_bf16(normed, lw.gate_proj, gt, n_dim=cfg.intermediate_size, k_dim=cfg.hidden_size, kernel_fn=kfn, cache=self._lcache, tag=("dcu_gate", wg, wsg, i, pt))
                layers_mod.linear_gemv_bf16(normed, lw.up_proj, up, n_dim=cfg.intermediate_size, k_dim=cfg.hidden_size, kernel_fn=kfn, cache=self._lcache, tag=("dcu_up", wg, wsg, i, pt))
                layers_mod.swiglu_bf16(gt, up, sw, t_len=1, cols=cfg.intermediate_size, kernel_fn=kfn, cache=self._lcache, tag=("dcu_sw", wg, wsg, i, pt))
                layers_mod.linear_gemv_bf16(sw, lw.down_proj, dn, n_dim=cfg.hidden_size, k_dim=cfg.intermediate_size, kernel_fn=kfn, cache=self._lcache, tag=("dcu_down", wg, wsg, i, pt))
                layers_mod.residual_add_bf16(h1, dn, h0, t_len=1, cols=cfg.hidden_size, kernel_fn=kfn, cache=self._lcache, tag=("dcu_add1", wg, wsg, i, pt))
            layers_mod.rms_norm_infer(
                h0, self.weights.norm, normed, eps=cfg.rms_norm_eps,
                t_len=1, cols=cfg.hidden_size, kernel_fn=kfn, cache=self._lcache, tag=("dcu_rms_f", wg, wsg, pt),
            )
            layers_mod.linear_gemv_bf16(normed, self.weights.lm_head, lg, n_dim=cfg.vocab_size, k_dim=cfg.hidden_size, kernel_fn=kfn, cache=self._lcache, tag=("dcu_lm", wg, wsg, pt))

        layers_mod.argmax_step_bf16(
            lg, ws.cur_tok, ws.pos_dev, ws.out_tokens,
            vocab_size=cfg.vocab_size, max_out=ws.kv_cache.max_seq,
            kernel_fn=kfn, cache=self._lcache, tag=("dc_argmax", wg, wsg, pt),
        )
        return lg

    def decode_step_teacher_forced(self, token_id: int, ws: InferenceWorkspace, *,
                                   use_fused: bool = True, use_pdl: bool | None = None) -> sleek.Tensor:
        """Overwrite ``ws.cur_tok`` with ``token_id`` and run one decode step (for teacher-forced evaluation)."""
        ws.cur_tok.copy_(sleek.from_numpy(np.array([int(token_id)], dtype=np.int32)))
        return self.decode_step(ws, use_fused=use_fused, use_pdl=use_pdl)

    def capture_decode_graph(self, ws: InferenceWorkspace, stream: sleek.cuda.Stream, *,
                             use_fused: bool = True, use_pdl: bool | None = None) -> sleek.cuda.CUDAGraph:
        """Capture (or retrieve from generation-keyed cache) one full decode step into a ``sleek.cuda.CUDAGraph``."""
        pdl = self._resolve_pdl(use_pdl)
        key = (self.weights.generation, ws.generation, bool(use_fused), pdl)
        cached = ws._graph_cache.get(key)
        if cached is not None:
            return cached
        g = sleek.cuda.CUDAGraph()
        with sleek.cuda.stream(stream):
            saved_pos = ws.pos_dev.cpu().numpy().copy()
            saved_tok = ws.cur_tok.cpu().numpy().copy()
            self.decode_step(ws, use_fused=use_fused, use_pdl=pdl)
            stream.synchronize()
            with sleek.cuda.graph(g, stream=stream):
                self.decode_step(ws, use_fused=use_fused, use_pdl=pdl)
            ws.pos_dev.copy_(sleek.from_numpy(saved_pos))
            ws.cur_tok.copy_(sleek.from_numpy(saved_tok))
            stream.synchronize()
        ws._graph_cache[key] = g
        return g

    def generate(self, prompt_ids: list[int] | np.ndarray, ws: InferenceWorkspace, *,
                 max_new_tokens: int = 32, use_graph: bool = True, stop_on_eos: bool = True,
                 k_replay: int = 8, use_tc: bool = True, use_fused: bool = True,
                 use_pdl: bool | None = None) -> list[int]:
        """Prefill + greedy autoregressive generation (k-replay CUDAGraph chunks, 1 host read per chunk)."""
        prompt = [int(x) for x in prompt_ids]
        t_len = len(prompt)
        if max_new_tokens <= 0:
            return []
        st = sleek.cuda.Stream()
        with sleek.cuda.stream(st):
            self.prefill(prompt, ws, use_tc=use_tc)
            if max_new_tokens == 1:
                st.synchronize()
                return [int(ws.out_tokens[t_len - 1:t_len].cpu().numpy()[0])]
            g = self.capture_decode_graph(ws, st, use_fused=use_fused, use_pdl=use_pdl) if use_graph else None
            generated = 1  # first token already produced at out_tokens[t_len - 1]
            while generated < max_new_tokens:
                chunk = min(k_replay, max_new_tokens - generated)
                for _ in range(chunk):
                    if g is not None:
                        g.replay()
                    else:
                        self.decode_step(ws, use_fused=use_fused, use_pdl=use_pdl)
                generated += chunk
                if stop_on_eos:
                    st.synchronize()
                    toks = ws.out_tokens[t_len - 1:t_len - 1 + generated].cpu().numpy().tolist()
                    if self.cfg.eos_token_id in toks:
                        cut = toks.index(self.cfg.eos_token_id) + 1
                        return [int(x) for x in toks[:cut]]
            st.synchronize()
            return [int(x) for x in ws.out_tokens[t_len - 1:t_len - 1 + max_new_tokens].cpu().numpy().tolist()]
