# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Minimalistic, data-flow Llama / SmolLM2 / Qwen2 transformer with CUDAGraph k-replay decode (zero PyTorch)."""
from __future__ import annotations

import itertools
import math
import os
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
import sleek
import sleek.hosted as hosted
from . import attention as attn_mod
from . import layers as layers_mod
from .config import TransformerConfig
from .hf import GenerationConfig, resolve_hf_model, sample_next_token
from .weights import Weights

_WS_GEN = itertools.count(1)


def compute_rope_inv_freq(
    head_dim: int,
    theta: float,
    *,
    rope_scaling: dict | None = None,
    max_position_embeddings: int | None = None,
) -> tuple[np.ndarray, float]:
    """Compute float64 RoPE ``(inv_freq[D/2], attention_factor)`` matching HF ``modeling_rope_utils``."""
    base = float(theta)
    dim = int(head_dim)
    pos_freqs = base ** (np.arange(0, dim, 2, dtype=np.float64) / float(dim))
    inv_freq = 1.0 / pos_freqs
    if rope_scaling is None:
        return inv_freq, 1.0

    rt = rope_scaling.get("rope_type", rope_scaling.get("type", "default"))
    if rt in (None, "default"):
        return inv_freq, 1.0

    if rt == "linear":
        factor = float(rope_scaling["factor"])
        return inv_freq / factor, 1.0

    if rt == "llama3":
        factor = float(rope_scaling["factor"])
        low_freq_factor = float(rope_scaling["low_freq_factor"])
        high_freq_factor = float(rope_scaling["high_freq_factor"])
        old_ctx = float(rope_scaling["original_max_position_embeddings"])
        low_freq_wavelen = old_ctx / low_freq_factor
        high_freq_wavelen = old_ctx / high_freq_factor
        wavelen = (2.0 * math.pi) / inv_freq
        inv_freq_llama = np.where(wavelen > low_freq_wavelen, inv_freq / factor, inv_freq)
        smooth_factor = (old_ctx / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
        smoothed = (1.0 - smooth_factor) * inv_freq_llama / factor + smooth_factor * inv_freq_llama
        is_medium = (~(wavelen < high_freq_wavelen)) & (~(wavelen > low_freq_wavelen))
        return np.where(is_medium, smoothed, inv_freq_llama), 1.0

    if rt == "yarn":
        orig_max_pos = float(rope_scaling["original_max_position_embeddings"])
        factor_raw = rope_scaling.get("factor")
        if factor_raw is None:
            if max_position_embeddings is None:
                raise ValueError("yarn rope_scaling without 'factor' requires max_position_embeddings")
            factor = float(max_position_embeddings) / orig_max_pos
        else:
            factor = float(factor_raw)
        attention_factor_raw = rope_scaling.get("attention_factor")
        mscale = rope_scaling.get("mscale")
        mscale_all_dim = rope_scaling.get("mscale_all_dim")

        def _get_mscale(scale: float, ms: float = 1.0) -> float:
            if scale <= 1.0:
                return 1.0
            return 0.1 * float(ms) * math.log(scale) + 1.0

        if attention_factor_raw is None:
            if mscale and mscale_all_dim:
                attention_factor = float(_get_mscale(factor, float(mscale)) / _get_mscale(factor, float(mscale_all_dim)))
            else:
                attention_factor = float(_get_mscale(factor))
        else:
            attention_factor = float(attention_factor_raw)

        beta_fast = float(rope_scaling.get("beta_fast") or 32.0)
        beta_slow = float(rope_scaling.get("beta_slow") or 1.0)
        truncate = bool(rope_scaling.get("truncate", True))

        def _find_correction_dim(num_rot: float) -> float:
            return (dim * math.log(orig_max_pos / (num_rot * 2.0 * math.pi))) / (2.0 * math.log(base))

        low = _find_correction_dim(beta_fast)
        high = _find_correction_dim(beta_slow)
        if truncate:
            low = float(math.floor(low))
            high = float(math.ceil(high))
        low = max(low, 0.0)
        high = min(high, float(dim - 1))
        if low == high:
            high += 0.001
        ramp = np.clip((np.arange(dim // 2, dtype=np.float64) - low) / (high - low), 0.0, 1.0)
        extrap_factor = 1.0 - ramp
        inv_freq_extrap = 1.0 / pos_freqs
        inv_freq_interp = 1.0 / (factor * pos_freqs)
        inv_freq_yarn = inv_freq_interp * (1.0 - extrap_factor) + inv_freq_extrap * extrap_factor
        return inv_freq_yarn, attention_factor

    raise ValueError(f"unsupported rope_type {rt!r}")


def build_rope_cos_sin(
    max_seq: int,
    head_dim: int,
    theta: float,
    *,
    rope_scaling: dict | None = None,
    max_position_embeddings: int | None = None,
    device: str = "cuda",
) -> sleek.Tensor:
    """Precompute exact float64-derived ``[max_seq, head_dim]`` packed ``[cos(0..D/2), sin(0..D/2)]`` table."""
    inv_freq, attn_factor = compute_rope_inv_freq(
        head_dim,
        theta,
        rope_scaling=rope_scaling,
        max_position_embeddings=max_position_embeddings,
    )
    angles = np.arange(max_seq, dtype=np.float64)[:, None] * inv_freq[None, :]
    table = np.concatenate([np.cos(angles) * attn_factor, np.sin(angles) * attn_factor], axis=-1).astype(np.float32)
    return sleek.from_numpy(np.ascontiguousarray(table)).to(device)


def build_nope_cos_sin(max_seq: int, head_dim: int, *, device: str = "cuda") -> sleek.Tensor:
    """Identity ``[max_seq, head_dim]`` RoPE table (``cos=1, sin=0``) for zero-rotation NoPE layers."""
    half = head_dim // 2
    table = np.empty((max_seq, head_dim), dtype=np.float32)
    table[:, :half] = 1.0
    table[:, half:] = 0.0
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
    nope_cos_sin: sleek.Tensor | None = None
    ones_hd: sleek.Tensor | None = None
    rope_attention_factor: float = 1.0
    last_token_only: bool = False
    generation: int = field(default_factory=lambda: next(_WS_GEN))
    _graph_cache: dict[tuple[int, int, bool, bool, int, int, int], sleek.cuda.CUDAGraph] = field(
        default_factory=dict, repr=False
    )
    _while_graph_cache: dict[tuple, object] = field(default_factory=dict, repr=False)
    _prefill_graph_cache: dict[tuple[int, int, int, bool, int, bool], sleek.cuda.CUDAGraph] = field(
        default_factory=dict, repr=False
    )

    @classmethod
    def allocate(
        cls,
        cfg: TransformerConfig,
        *,
        max_seq: int = 512,
        max_prefill: int = 256,
        n_splits: int = 8,
        device: str = "cuda",
        last_token_only: bool = False,
    ) -> "InferenceWorkspace":
        bf16 = sleek.bfloat16
        if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 1:
            raise ValueError(f"n_splits must be a positive integer (not bool), got {n_splits!r}")
        last_tok_only = bool(last_token_only)
        logits_rows = 1 if last_tok_only else max_prefill
        _, attn_factor = compute_rope_inv_freq(
            cfg.head_dim,
            cfg.rope_theta,
            rope_scaling=cfg.rope_scaling,
            max_position_embeddings=cfg.max_position_embeddings,
        )
        has_nope = cfg.use_rope_layers is not None and not all(cfg.use_rope_layers)
        nope_tbl = build_nope_cos_sin(max_seq, cfg.head_dim, device=device) if has_nope else None
        ones_hd = (
            sleek.from_numpy(np.ones((cfg.head_dim,), dtype=np.float32)).to(bf16).to(device)
            if cfg.qk_norm == "l2_post_rope"
            else None
        )
        return cls(
            kv_cache=attn_mod.KVCache.allocate(cfg.num_hidden_layers, max_seq, cfg.num_key_value_heads, cfg.head_dim, device=device),
            cos_sin=build_rope_cos_sin(
                max_seq,
                cfg.head_dim,
                cfg.rope_theta,
                rope_scaling=cfg.rope_scaling,
                max_position_embeddings=cfg.max_position_embeddings,
                device=device,
            ),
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
            logits=sleek.empty((logits_rows, cfg.vocab_size), dtype=bf16, device=device),
            part_o=sleek.empty((cfg.num_attention_heads * n_splits, cfg.head_dim), dtype=sleek.float32, device=device),
            part_ml=sleek.empty((cfg.num_attention_heads * n_splits, 2), dtype=sleek.float32, device=device),
            cur_tok=sleek.zeros((1,), dtype=sleek.int32, device=device),
            pos_dev=sleek.zeros((1,), dtype=sleek.int32, device=device),
            out_tokens=sleek.zeros((max_seq,), dtype=sleek.int32, device=device),
            prompt_buf=sleek.zeros((max_prefill,), dtype=sleek.int32, device=device),
            nope_cos_sin=nope_tbl,
            ones_hd=ones_hd,
            rope_attention_factor=float(attn_factor),
            last_token_only=last_tok_only,
        )


class CausalLM:
    """Minimalistic, zero-PyTorch causal transformer over Sleek DSL kernels.

    Supports Llama / SmolLM2, SmolLM3 (NoPE), dense Llama4 / MobileLLM-R1 (interleaved RoPE + QK L2 norm),
    Qwen2 (QKV biases), Qwen3 (learned QK RMSNorm + explicit head_dim), and Mistral (sliding window).
    """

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

    def __init__(
        self,
        cfg: TransformerConfig,
        weights: Weights,
        *,
        generation_config: GenerationConfig | None = None,
        model_dir: str | os.PathLike[str] | None = None,
    ):
        if weights.lm_head is None:
            raise ValueError(
                "CausalLM requires lm_head weights; load weights with include_lm_head=True "
                "or use a backbone-only model class"
            )
        self.cfg = cfg
        self.weights = weights
        self.generation_config = generation_config or GenerationConfig(
            bos_token_id=cfg.bos_token_id,
            eos_token_ids=cfg.eos_token_ids,
        )
        self.model_dir = os.fspath(model_dir) if model_dir is not None else None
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
        self._lcache = hosted.LaunchCache(limit=4096)

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str | os.PathLike[str],
        *,
        device: str = "cuda",
        revision: str | None = None,
        local_files_only: bool = False,
        cache_dir: str | os.PathLike[str] | None = None,
        cast_dtypes: bool = True,
    ) -> "CausalLM":
        """Load a Hugging Face model from a local directory OR Hub repo ID (zero PyTorch / transformers)."""
        resolved = resolve_hf_model(
            repo_or_dir,
            revision=revision,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )
        cfg = TransformerConfig.from_hf_json(resolved)
        gen_cfg = GenerationConfig.from_hf_dir(resolved, local_files_only=True)
        w = Weights.from_safetensors(cfg, resolved, device=device, cast_dtypes=cast_dtypes)
        return cls(cfg, w, generation_config=gen_cfg, model_dir=resolved)

    def kernels_per_decode_token(self, *, use_fused: bool = True) -> int:
        """Exact CUDA kernel launch count per decoded token."""
        extra_per_layer = 0
        if self.cfg.has_qkv_bias:
            extra_per_layer += 1 if use_fused else 3
        if self.cfg.qk_norm is not None:
            extra_per_layer += 2
        if use_fused:
            # embed(1) + L * [rms_qkv, (bias), (qk_norm), rope, attn_split, attn_merge, o_res, rms_swiglu, down_res] + final_rms_lm(1) + argmax(1)
            return 1 + (7 + extra_per_layer) * self.cfg.num_hidden_layers + 2
        # embed(1) + L * [rms, q, k, v, (bias), (qk_norm), rope, split, merge, o, add, rms, gate, up, swiglu, down, add] + rms(1) + lm(1) + argmax(1)
        return 1 + (15 + extra_per_layer) * self.cfg.num_hidden_layers + 3

    def _run_cached(self, tag: tuple, kern: hosted.Kernel, **kwargs) -> None:
        self._lcache.run(tag, lambda: kern.prepare(**kwargs))

    def _prefill_linear(self, tag_prefix: tuple, x: sleek.Tensor, w: sleek.Tensor, y: sleek.Tensor) -> None:
        """Proposal 3.1: prefill ALWAYS calls the matrix-multiply kernel explicitly (no silent M == 1 switch)."""
        layers_mod.linear_gemm_bf16(x, w, y, cache=self._lcache, tag=("gemm",) + tag_prefix)

    @staticmethod
    def _validate_prefill_logits_capacity(
        t_len: int,
        ws: InferenceWorkspace,
        *,
        last_token_only: bool,
    ) -> None:
        logits_rows = int(ws.logits.shape[0])
        if not last_token_only and t_len > 1 and (ws.last_token_only or logits_rows < t_len):
            raise ValueError(
                f"prefill with last_token_only=False and prompt length {t_len} requires workspace logits "
                f"capacity >= {t_len}, but workspace has logits shape {tuple(ws.logits.shape)} "
                f"(last_token_only={ws.last_token_only}); pass last_token_only=True or allocate "
                f"InferenceWorkspace(..., last_token_only=False)"
            )
        required_rows = 1 if last_token_only else t_len
        if logits_rows < required_rows:
            raise ValueError(
                f"workspace logits capacity {logits_rows} is smaller than required rows {required_rows} "
                f"(last_token_only={last_token_only})"
            )

    def _prefill_body(
        self,
        t_len: int,
        ws: InferenceWorkspace,
        *,
        use_tc: bool = True,
        window: int = 0,
        last_token_only: bool = False,
    ) -> sleek.Tensor:
        """100% CUDAGraph-capturable prefill body assuming ``ws.prompt_buf[:t_len]`` is already populated."""
        cfg = self.cfg
        last_tok_only = bool(last_token_only)
        self._validate_prefill_logits_capacity(t_len, ws, last_token_only=last_tok_only)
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
        lg = ws.logits[:1] if last_tok_only else ws.logits[:t_len]

        layers_mod.embed_gather_bf16(
            ws.prompt_buf[:t_len], self.weights.embed_tokens, h0,
            t_len=t_len, cols=cfg.hidden_size, cache=self._lcache, tag=("pf_emb", wg, wsg, t_len),
        )
        inter = cfg.rope_interleaved
        sc = 1.0 / math.sqrt(cfg.head_dim)
        use_tc_eff = bool(use_tc and self._k_attn_tc is not None)
        for i, lw in enumerate(self.weights.layers):
            layer_win = int(window) if window != 0 else cfg.layer_sliding_window(i)
            if not use_tc_eff and layer_win != 0:
                raise ValueError(
                    f"scalar prefill switch-back does not support sliding window={layer_win} (requires head_dim in (64, 128) with use_tc=True)"
                )
            layers_mod.rms_norm_infer(
                h0, lw.input_layernorm, normed, eps=cfg.rms_norm_eps,
                t_len=t_len, cols=cfg.hidden_size, cache=self._lcache, tag=("pf_rms0", wg, wsg, t_len, i),
            )
            self._prefill_linear(("pf_q", wg, wsg, t_len, i), normed, lw.q_proj, qp)
            self._prefill_linear(("pf_k", wg, wsg, t_len, i), normed, lw.k_proj, kp)
            self._prefill_linear(("pf_v", wg, wsg, t_len, i), normed, lw.v_proj, vp)
            if cfg.has_qkv_bias:
                assert lw.q_bias is not None and lw.k_bias is not None and lw.v_bias is not None
                layers_mod.row_bias_add_bf16(qp, lw.q_bias, qp, cache=self._lcache, tag=("pf_qb", wg, wsg, t_len, i))
                layers_mod.row_bias_add_bf16(kp, lw.k_bias, kp, cache=self._lcache, tag=("pf_kb", wg, wsg, t_len, i))
                layers_mod.row_bias_add_bf16(vp, lw.v_bias, vp, cache=self._lcache, tag=("pf_vb", wg, wsg, t_len, i))
            if cfg.qk_norm == "rmsnorm_learned":
                assert lw.q_norm is not None and lw.k_norm is not None
                qp_h = qp.view(t_len * cfg.num_attention_heads, cfg.head_dim)
                kp_h = kp.view(t_len * cfg.num_key_value_heads, cfg.head_dim)
                layers_mod.rms_norm_infer(
                    qp_h, lw.q_norm, qp_h, eps=cfg.rms_norm_eps,
                    t_len=t_len * cfg.num_attention_heads, cols=cfg.head_dim,
                    cache=self._lcache, tag=("pf_qnorm", wg, wsg, t_len, i),
                )
                layers_mod.rms_norm_infer(
                    kp_h, lw.k_norm, kp_h, eps=cfg.rms_norm_eps,
                    t_len=t_len * cfg.num_key_value_heads, cols=cfg.head_dim,
                    cache=self._lcache, tag=("pf_knorm", wg, wsg, t_len, i),
                )
            cos_sin_l = ws.cos_sin if cfg.layer_uses_rope(i) else ws.nope_cos_sin
            if cos_sin_l is None:
                raise RuntimeError("NoPE layer requires workspace allocated with nope_cos_sin")
            layers_mod.rope_kv_write_bf16(
                qp, kp, vp, cos_sin_l, ws.pos_dev, qr, ws.kv_cache.k[i], ws.kv_cache.v[i],
                h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads, head_dim=cfg.head_dim,
                interleaved=inter, t_len=t_len, cache=self._lcache, tag=("pf_rope", wg, wsg, t_len, i),
            )
            if cfg.qk_norm == "l2_post_rope":
                if ws.ones_hd is None:
                    raise RuntimeError("l2_post_rope requires workspace allocated with ones_hd")
                qr_h = qr.view(t_len * cfg.num_attention_heads, cfg.head_dim)
                k_written_h = ws.kv_cache.k[i][:t_len].view(t_len * cfg.num_key_value_heads, cfg.head_dim)
                layers_mod.rms_norm_infer(
                    qr_h, ws.ones_hd, qr_h, eps=cfg.rms_norm_eps,
                    t_len=t_len * cfg.num_attention_heads, cols=cfg.head_dim,
                    cache=self._lcache, tag=("pf_ql2", wg, wsg, t_len, i),
                )
                layers_mod.rms_norm_infer(
                    k_written_h, ws.ones_hd, k_written_h, eps=cfg.rms_norm_eps,
                    t_len=t_len * cfg.num_key_value_heads, cols=cfg.head_dim,
                    cache=self._lcache, tag=("pf_kl2", wg, wsg, t_len, i),
                )
            if use_tc_eff:
                self._run_cached(
                    ("pf_attn_tc", wg, wsg, t_len, i, layer_win), self._k_attn_tc,
                    q=qr, k=ws.kv_cache.k[i][:t_len], v=ws.kv_cache.v[i][:t_len], o=ao, lse=lse,
                    t_len=t_len, tkv=t_len, h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads,
                    q_offset=0, window=int(layer_win), scale=sc,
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

        lm_head = self.weights.lm_head
        if lm_head is None:
            raise ValueError("CausalLM requires lm_head weights; load weights with include_lm_head=True")
        if last_tok_only:
            h_last = h0[t_len - 1 : t_len]
            layers_mod.rms_linear_gemv_bf16(
                h_last, self.weights.norm, lm_head, lg, eps=cfg.rms_norm_eps,
                n_dim=cfg.vocab_size, k_dim=cfg.hidden_size,
                cache=self._lcache, tag=("pf_lm_last", wg, wsg, t_len),
            )
            last_logits = lg
            argmax_tag: tuple = ("pf_argmax_last", wg, wsg)
        else:
            layers_mod.rms_norm_infer(
                h0, self.weights.norm, normed, eps=cfg.rms_norm_eps,
                t_len=t_len, cols=cfg.hidden_size, cache=self._lcache, tag=("pf_rms_f", wg, wsg, t_len),
            )
            self._prefill_linear(("pf_lm", wg, wsg, t_len), normed, lm_head, lg)
            last_logits = lg[t_len - 1 : t_len]
            argmax_tag = ("pf_argmax", wg, wsg, t_len)
        # Seed device decode state from last prompt token's logits: writes cur_tok & out_tokens[t_len-1], sets pos_dev = t_len
        ws.pos_dev.fill_(t_len - 1)
        layers_mod.argmax_step_bf16(
            last_logits, ws.cur_tok, ws.pos_dev, ws.out_tokens,
            vocab_size=cfg.vocab_size, max_out=ws.kv_cache.max_seq,
            cache=self._lcache, tag=argmax_tag,
        )
        return lg

    def capture_prefill_graph(
        self,
        t_len: int,
        ws: InferenceWorkspace,
        stream: sleek.cuda.Stream,
        *,
        use_tc: bool = True,
        window: int = 0,
        last_token_only: bool = False,
    ) -> sleek.cuda.CUDAGraph:
        """Capture (or retrieve from cache) a prefill ``CUDAGraph`` for prompt length ``t_len``."""
        t_len_i = int(t_len)
        if t_len_i <= 0 or t_len_i > ws.max_prefill or t_len_i > ws.kv_cache.max_seq:
            raise ValueError(f"prompt length {t_len_i} outside [1, min({ws.max_prefill}, {ws.kv_cache.max_seq})]")
        last_tok_only = bool(last_token_only)
        self._validate_prefill_logits_capacity(t_len_i, ws, last_token_only=last_tok_only)
        key = (self.weights.generation, ws.generation, t_len_i, bool(use_tc), int(window), last_tok_only)
        cached = ws._prefill_graph_cache.get(key)
        if cached is not None:
            return cached
        g = sleek.cuda.CUDAGraph()
        with sleek.cuda.stream(stream):
            self._prefill_body(t_len_i, ws, use_tc=use_tc, window=window, last_token_only=last_tok_only)
            stream.synchronize()
            with sleek.cuda.graph(g, stream=stream):
                self._prefill_body(t_len_i, ws, use_tc=use_tc, window=window, last_token_only=last_tok_only)
            g.upload(stream)
            stream.synchronize()
        ws._prefill_graph_cache[key] = g
        return g

    def prefill(
        self,
        token_ids: np.ndarray | list[int],
        ws: InferenceWorkspace,
        *,
        use_tc: bool = True,
        window: int = 0,
        use_graph: bool = False,
        last_token_only: bool = False,
    ) -> sleek.Tensor:
        """Run full causal prefill over ``token_ids`` (length ``T <= ws.max_prefill``), populating ``ws.kv_cache``.

        When ``last_token_only=False`` (default), projects all ``T`` positions and returns view
        ``ws.logits[:T]`` (``BF16[T, vocab_size]``). When ``last_token_only=True``, projects only the
        final token's post-norm hidden state into ``ws.logits[:1]`` (``BF16[1, vocab_size]``), avoiding
        ``[T, H] @ lm_head.T`` compute and enabling 1-row logits workspaces. In both modes, initializes
        ``ws.pos_dev = T`` and ``ws.cur_tok = argmax(last_logits)`` ready for CUDAGraph decode steps.
        Set ``use_graph=True`` to capture/replay the prefill body as an uploaded ``CUDAGraph`` (helpful on
        launch-bound short prompts).
        """
        toks_np = np.asarray(token_ids, dtype=np.int32).reshape(-1)
        t_len = int(toks_np.shape[0])
        if t_len <= 0 or t_len > ws.max_prefill or t_len > ws.kv_cache.max_seq:
            raise ValueError(f"prompt length {t_len} outside [1, min({ws.max_prefill}, {ws.kv_cache.max_seq})]")
        last_tok_only = bool(last_token_only)
        self._validate_prefill_logits_capacity(t_len, ws, last_token_only=last_tok_only)
        ws.prompt_buf[:t_len].copy_(sleek.from_numpy(toks_np))
        if use_graph:
            cur_s = sleek.cuda.current_stream()
            if cur_s.cuda_stream == 0:
                cap_s = sleek.cuda.Stream()
                g = self.capture_prefill_graph(
                    t_len, ws, cap_s, use_tc=use_tc, window=window, last_token_only=last_tok_only
                )
            else:
                g = self.capture_prefill_graph(
                    t_len, ws, cur_s, use_tc=use_tc, window=window, last_token_only=last_tok_only
                )
            g.replay()
            return ws.logits[:1] if last_tok_only else ws.logits[:t_len]
        return self._prefill_body(t_len, ws, use_tc=use_tc, window=window, last_token_only=last_tok_only)

    def _validate_decode_splits(self, ws: InferenceWorkspace) -> tuple[int, int, int]:
        """Pure-integer, capture-safe validation of ``ws.n_splits`` against ``ws.part_o``/``ws.part_ml``."""
        raw_ns = ws.n_splits
        if isinstance(raw_ns, bool) or not isinstance(raw_ns, int) or raw_ns < 1:
            raise ValueError(f"ws.n_splits must be a positive integer (not bool), got {raw_ns!r}")
        ns = int(raw_ns)
        if ws.part_o is None or ws.part_ml is None:
            raise ValueError("ws.part_o and ws.part_ml must be allocated for decode_step")
        need_rows = int(self.cfg.num_attention_heads) * ns
        po_shape = tuple(int(d) for d in ws.part_o.shape)
        pml_shape = tuple(int(d) for d in ws.part_ml.shape)
        if len(po_shape) < 2 or po_shape[0] < need_rows or po_shape[1] < int(self.cfg.head_dim):
            raise ValueError(
                f"ws.part_o shape {po_shape} too small for n_splits={ns} "
                f"(need >= ({need_rows}, {int(self.cfg.head_dim)}))"
            )
        if len(pml_shape) < 2 or pml_shape[0] < need_rows or pml_shape[1] < 2:
            raise ValueError(
                f"ws.part_ml shape {pml_shape} too small for n_splits={ns} (need >= ({need_rows}, 2))"
            )
        return ns, int(ws.part_o.data_ptr()), int(ws.part_ml.data_ptr())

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
        ns, po_ptr, pml_ptr = self._validate_decode_splits(ws)
        h0 = ws.h0[:1]
        h1 = ws.h1[:1]
        normed = ws.normed[:1]
        qr = ws.q_rot[:1]
        ao = ws.attn_out[:1]
        sw = ws.swiglu[:1]
        lg = ws.logits[:1]
        inter = 1 if cfg.rope_interleaved else 0
        sc = 1.0 / math.sqrt(cfg.head_dim)
        if cfg.qk_norm == "l2_post_rope" and abs(ws.rope_attention_factor - 1.0) > 1e-6:
            raise NotImplementedError(
                "decode_step with qk_norm='l2_post_rope' and rope attention_factor != 1.0 is not yet supported"
            )
        for i in range(cfg.num_hidden_layers):
            lw_win = cfg.layer_sliding_window(i)
            if lw_win > 0 and ws.kv_cache.max_seq > lw_win:
                raise NotImplementedError(
                    f"decode attention does not yet support sliding_window={lw_win} < max_seq={ws.kv_cache.max_seq}; "
                    f"allocate workspace with max_seq <= {lw_win} or use prefill"
                )

        lm_head = self.weights.lm_head
        if lm_head is None:
            raise ValueError("CausalLM requires lm_head weights; load weights with include_lm_head=True")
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
                if cfg.has_qkv_bias:
                    assert lw.qkv_bias is not None
                    layers_mod.row_bias_add_bf16(qkv1, lw.qkv_bias, qkv1, cache=self._lcache, tag=("dcf_qkvb", wg, wsg, i, pt))
                if cfg.qk_norm == "rmsnorm_learned":
                    assert lw.q_norm is not None and lw.k_norm is not None
                    qp_h = qp.view(cfg.num_attention_heads, cfg.head_dim)
                    kp_h = kp.view(cfg.num_key_value_heads, cfg.head_dim)
                    layers_mod.rms_norm_infer(
                        qp_h, lw.q_norm, qp_h, eps=cfg.rms_norm_eps,
                        t_len=cfg.num_attention_heads, cols=cfg.head_dim,
                        kernel_fn=kfn, cache=self._lcache, tag=("dcf_qnorm", wg, wsg, i, pt),
                    )
                    layers_mod.rms_norm_infer(
                        kp_h, lw.k_norm, kp_h, eps=cfg.rms_norm_eps,
                        t_len=cfg.num_key_value_heads, cols=cfg.head_dim,
                        kernel_fn=kfn, cache=self._lcache, tag=("dcf_knorm", wg, wsg, i, pt),
                    )
                elif cfg.qk_norm == "l2_post_rope":
                    # Orthogonal RoPE (attention_factor=1.0) commutes with scalar L2Norm: L2Norm(R(x)) == R(L2Norm(x))
                    if ws.ones_hd is None:
                        raise RuntimeError("l2_post_rope requires workspace allocated with ones_hd")
                    qp_h = qp.view(cfg.num_attention_heads, cfg.head_dim)
                    kp_h = kp.view(cfg.num_key_value_heads, cfg.head_dim)
                    layers_mod.rms_norm_infer(
                        qp_h, ws.ones_hd, qp_h, eps=cfg.rms_norm_eps,
                        t_len=cfg.num_attention_heads, cols=cfg.head_dim,
                        kernel_fn=kfn, cache=self._lcache, tag=("dcf_ql2", wg, wsg, i, pt),
                    )
                    layers_mod.rms_norm_infer(
                        kp_h, ws.ones_hd, kp_h, eps=cfg.rms_norm_eps,
                        t_len=cfg.num_key_value_heads, cols=cfg.head_dim,
                        kernel_fn=kfn, cache=self._lcache, tag=("dcf_kl2", wg, wsg, i, pt),
                    )
                cos_sin_l = ws.cos_sin if cfg.layer_uses_rope(i) else ws.nope_cos_sin
                if cos_sin_l is None:
                    raise RuntimeError("NoPE layer requires workspace allocated with nope_cos_sin")
                layers_mod.rope_kv_write_bf16(
                    qp, kp, vp, cos_sin_l, ws.pos_dev, qr, ws.kv_cache.k[i], ws.kv_cache.v[i],
                    h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads, head_dim=cfg.head_dim,
                    interleaved=bool(inter), t_len=1, kernel_fn=kfn, cache=self._lcache, tag=("dcf_rope", wg, wsg, i, pt),
                )
                self._run_cached(
                    ("dcf_as", wg, wsg, i, pt, ns, po_ptr, pml_ptr), k_split,
                    q=qr, k_cache=ws.kv_cache.k[i], v_cache=ws.kv_cache.v[i], pos_dev=ws.pos_dev,
                    part_o=ws.part_o, part_ml=ws.part_ml,
                    h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads,
                    head_dim=cfg.head_dim, n_splits=ns, scale=sc,
                )
                self._run_cached(
                    ("dcf_am", wg, wsg, i, pt, ns, po_ptr, pml_ptr), k_merge,
                    part_o=ws.part_o, part_ml=ws.part_ml, o=ao,
                    h_q=cfg.num_attention_heads, head_dim=cfg.head_dim, n_splits=ns,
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
                h0, self.weights.norm, lm_head, lg, eps=cfg.rms_norm_eps,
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
                if cfg.has_qkv_bias:
                    assert lw.q_bias is not None and lw.k_bias is not None and lw.v_bias is not None
                    layers_mod.row_bias_add_bf16(qp, lw.q_bias, qp, cache=self._lcache, tag=("dcu_qb", wg, wsg, i, pt))
                    layers_mod.row_bias_add_bf16(kp, lw.k_bias, kp, cache=self._lcache, tag=("dcu_kb", wg, wsg, i, pt))
                    layers_mod.row_bias_add_bf16(vp, lw.v_bias, vp, cache=self._lcache, tag=("dcu_vb", wg, wsg, i, pt))
                if cfg.qk_norm == "rmsnorm_learned":
                    assert lw.q_norm is not None and lw.k_norm is not None
                    qp_h = qp.view(cfg.num_attention_heads, cfg.head_dim)
                    kp_h = kp.view(cfg.num_key_value_heads, cfg.head_dim)
                    layers_mod.rms_norm_infer(
                        qp_h, lw.q_norm, qp_h, eps=cfg.rms_norm_eps,
                        t_len=cfg.num_attention_heads, cols=cfg.head_dim,
                        kernel_fn=kfn, cache=self._lcache, tag=("dcu_qnorm", wg, wsg, i, pt),
                    )
                    layers_mod.rms_norm_infer(
                        kp_h, lw.k_norm, kp_h, eps=cfg.rms_norm_eps,
                        t_len=cfg.num_key_value_heads, cols=cfg.head_dim,
                        kernel_fn=kfn, cache=self._lcache, tag=("dcu_knorm", wg, wsg, i, pt),
                    )
                elif cfg.qk_norm == "l2_post_rope":
                    if ws.ones_hd is None:
                        raise RuntimeError("l2_post_rope requires workspace allocated with ones_hd")
                    qp_h = qp.view(cfg.num_attention_heads, cfg.head_dim)
                    kp_h = kp.view(cfg.num_key_value_heads, cfg.head_dim)
                    layers_mod.rms_norm_infer(
                        qp_h, ws.ones_hd, qp_h, eps=cfg.rms_norm_eps,
                        t_len=cfg.num_attention_heads, cols=cfg.head_dim,
                        kernel_fn=kfn, cache=self._lcache, tag=("dcu_ql2", wg, wsg, i, pt),
                    )
                    layers_mod.rms_norm_infer(
                        kp_h, ws.ones_hd, kp_h, eps=cfg.rms_norm_eps,
                        t_len=cfg.num_key_value_heads, cols=cfg.head_dim,
                        kernel_fn=kfn, cache=self._lcache, tag=("dcu_kl2", wg, wsg, i, pt),
                    )
                cos_sin_l = ws.cos_sin if cfg.layer_uses_rope(i) else ws.nope_cos_sin
                if cos_sin_l is None:
                    raise RuntimeError("NoPE layer requires workspace allocated with nope_cos_sin")
                layers_mod.rope_kv_write_bf16(
                    qp, kp, vp, cos_sin_l, ws.pos_dev, qr, ws.kv_cache.k[i], ws.kv_cache.v[i],
                    h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads, head_dim=cfg.head_dim,
                    interleaved=bool(inter), t_len=1, kernel_fn=kfn, cache=self._lcache, tag=("dcu_rope", wg, wsg, i, pt),
                )
                self._run_cached(
                    ("dcu_as", wg, wsg, i, pt, ns, po_ptr, pml_ptr), k_split,
                    q=qr, k_cache=ws.kv_cache.k[i], v_cache=ws.kv_cache.v[i], pos_dev=ws.pos_dev,
                    part_o=ws.part_o, part_ml=ws.part_ml,
                    h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads,
                    head_dim=cfg.head_dim, n_splits=ns, scale=sc,
                )
                self._run_cached(
                    ("dcu_am", wg, wsg, i, pt, ns, po_ptr, pml_ptr), k_merge,
                    part_o=ws.part_o, part_ml=ws.part_ml, o=ao,
                    h_q=cfg.num_attention_heads, head_dim=cfg.head_dim, n_splits=ns,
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
            layers_mod.linear_gemv_bf16(normed, lm_head, lg, n_dim=cfg.vocab_size, k_dim=cfg.hidden_size, kernel_fn=kfn, cache=self._lcache, tag=("dcu_lm", wg, wsg, pt))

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

    def _decode_all_kernels_pdl_safe(self, *, use_fused: bool, pdl: bool) -> bool:
        """True iff every kernel launched by ``decode_step`` emits explicit ``griddepcontrol.wait``."""
        return bool(pdl and use_fused and not self.cfg.has_qkv_bias and self.cfg.qk_norm is None)

    def capture_decode_graph(self, ws: InferenceWorkspace, stream: sleek.cuda.Stream, *,
                             use_fused: bool = True, use_pdl: bool | None = None) -> sleek.cuda.CUDAGraph:
        """Capture (or retrieve from generation-keyed cache) one full decode step into an uploaded ``CUDAGraph``."""
        pdl = self._resolve_pdl(use_pdl)
        n_splits, po_ptr, pml_ptr = self._validate_decode_splits(ws)
        key = (self.weights.generation, ws.generation, bool(use_fused), pdl, n_splits, po_ptr, pml_ptr)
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
            # Only upgrade PDL edges when every single captured kernel emits explicit griddepcontrol.wait
            if self._decode_all_kernels_pdl_safe(use_fused=use_fused, pdl=pdl):
                if sleek.cuda.graph_capabilities().get("pdl_edges"):
                    g.upgrade_pdl_edges()
            g.upload(stream)
            ws.pos_dev.copy_(sleek.from_numpy(saved_pos))
            ws.cur_tok.copy_(sleek.from_numpy(saved_tok))
            stream.synchronize()
        ws._graph_cache[key] = g
        return g

    def capture_decode_while_graph(
        self,
        ws: InferenceWorkspace,
        stream: sleek.cuda.Stream,
        *,
        eos_ids: set[int] | tuple[int, ...] | list[int] = (),
        use_fused: bool = True,
        use_pdl: bool | None = None,
    ):
        """Capture/retrieve a single-launch CUDA 12.4+/13.5 ``WHILE`` EOS-stopping decode loop graph."""
        from sleek.graph.conditional import build_decode_while_graph

        pdl = self._resolve_pdl(use_pdl)
        n_splits, po_ptr, pml_ptr = self._validate_decode_splits(ws)
        eos_key = tuple(sorted({int(x) for x in eos_ids}))
        key = (self.weights.generation, ws.generation, bool(use_fused), pdl, n_splits, po_ptr, pml_ptr, eos_key)
        cached = ws._while_graph_cache.get(key)
        if cached is not None:
            return cached
        g_step = self.capture_decode_graph(ws, stream, use_fused=use_fused, use_pdl=pdl)
        runner = build_decode_while_graph(g_step, cur_tok=ws.cur_tok, eos_ids=eos_key, stream=stream)
        ws._while_graph_cache[key] = runner
        return runner

    @staticmethod
    def _bf16_row_to_f32(t: sleek.Tensor) -> np.ndarray:
        u16 = t.view(sleek.uint16).cpu().numpy().reshape(-1)
        return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)

    def _resolve_gen_params(
        self,
        *,
        generation_config: GenerationConfig | None,
        max_new_tokens: int | None,
        do_sample: bool | None,
        temperature: float | None,
        top_k: int | None,
        top_p: float | None,
        repetition_penalty: float | None,
    ) -> tuple[int, bool, float, int, float, float, set[int]]:
        gc = generation_config if generation_config is not None else self.generation_config
        eff_max = int(gc.max_new_tokens if max_new_tokens is None else max_new_tokens)
        eff_sample = bool(gc.do_sample if do_sample is None else do_sample)
        eff_temp = float(gc.temperature if temperature is None else temperature)
        eff_topk = int(gc.top_k if top_k is None else top_k)
        eff_topp = float(gc.top_p if top_p is None else top_p)
        eff_rep = float(gc.repetition_penalty if repetition_penalty is None else repetition_penalty)
        eos_ids = set(gc.eos_token_ids or self.cfg.eos_token_ids)
        return eff_max, eff_sample, eff_temp, eff_topk, eff_topp, eff_rep, eos_ids

    def generate_stream(
        self,
        prompt_ids: list[int] | np.ndarray,
        ws: InferenceWorkspace,
        *,
        max_new_tokens: int | None = 32,
        generation_config: GenerationConfig | None = None,
        do_sample: bool | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float | None = None,
        seed: int | None = None,
        use_graph: bool = True,
        stop_on_eos: bool = True,
        use_tc: bool = True,
        use_fused: bool = True,
        use_pdl: bool | None = None,
    ) -> Iterator[int]:
        """Stream generated token IDs one by one (supports greedy, temperature, top-k, top-p, repetition penalty)."""
        prompt = [int(x) for x in prompt_ids]
        t_len = len(prompt)
        eff_max, eff_sample, eff_temp, eff_topk, eff_topp, eff_rep, eos_ids = self._resolve_gen_params(
            generation_config=generation_config,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )
        if eff_max <= 0:
            return
        need_host_select = bool(eff_sample or eff_rep != 1.0)
        rng = np.random.default_rng(seed) if need_host_select else None
        history = list(prompt)

        st = sleek.cuda.Stream()
        with sleek.cuda.stream(st):
            lg = self.prefill(prompt, ws, use_tc=use_tc, last_token_only=True)
            st.synchronize()
            if need_host_select:
                first_tok = sample_next_token(
                    self._bf16_row_to_f32(lg[:1]),
                    do_sample=eff_sample,
                    temperature=eff_temp,
                    top_k=eff_topk,
                    top_p=eff_topp,
                    repetition_penalty=eff_rep,
                    past_tokens=history,
                    rng=rng,
                )
                ws.cur_tok.copy_(sleek.from_numpy(np.array([first_tok], dtype=np.int32)))
                st.synchronize()
            else:
                first_tok = int(ws.out_tokens[t_len - 1 : t_len].cpu().numpy()[0])
            history.append(first_tok)
            yield first_tok
            if eff_max == 1 or (stop_on_eos and first_tok in eos_ids):
                return

            g = self.capture_decode_graph(ws, st, use_fused=use_fused, use_pdl=use_pdl) if use_graph else None
            for step in range(1, eff_max):
                if g is not None:
                    g.replay()
                else:
                    self.decode_step(ws, use_fused=use_fused, use_pdl=use_pdl)
                st.synchronize()
                if need_host_select:
                    tok = sample_next_token(
                        self._bf16_row_to_f32(ws.logits[:1]),
                        do_sample=eff_sample,
                        temperature=eff_temp,
                        top_k=eff_topk,
                        top_p=eff_topp,
                        repetition_penalty=eff_rep,
                        past_tokens=history,
                        rng=rng,
                    )
                    ws.cur_tok.copy_(sleek.from_numpy(np.array([tok], dtype=np.int32)))
                    st.synchronize()
                else:
                    tok = int(ws.out_tokens[t_len - 1 + step : t_len + step].cpu().numpy()[0])
                history.append(tok)
                yield tok
                if stop_on_eos and tok in eos_ids:
                    return

    def generate(
        self,
        prompt_ids: list[int] | np.ndarray,
        ws: InferenceWorkspace,
        *,
        max_new_tokens: int | None = 32,
        generation_config: GenerationConfig | None = None,
        do_sample: bool | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float | None = None,
        seed: int | None = None,
        use_graph: bool = True,
        use_while_graph: bool | None = None,
        stop_on_eos: bool = True,
        k_replay: int = 8,
        use_tc: bool = True,
        use_fused: bool = True,
        use_pdl: bool | None = None,
    ) -> list[int]:
        """Prefill + autoregressive generation.

        Greedy mode uses a single-launch CUDA 12.4+/13.5 ``WHILE`` conditional graph with exact GPU-side EOS
        stopping (0 host syncs during decode, 0 wasted overshoot tokens) when supported by the active driver,
        falling back cleanly to Rust ``replay_n`` k-replay chunks on older drivers or ``use_while_graph=False``.
        Sampling uses ``generate_stream``.
        """
        prompt = [int(x) for x in prompt_ids]
        t_len = len(prompt)
        eff_max, eff_sample, eff_temp, eff_topk, eff_topp, eff_rep, eos_ids = self._resolve_gen_params(
            generation_config=generation_config,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )
        if eff_max <= 0:
            return []
        if eff_sample or eff_rep != 1.0:
            return list(
                self.generate_stream(
                    prompt,
                    ws,
                    max_new_tokens=eff_max,
                    generation_config=generation_config,
                    do_sample=eff_sample,
                    temperature=eff_temp,
                    top_k=eff_topk,
                    top_p=eff_topp,
                    repetition_penalty=eff_rep,
                    seed=seed,
                    use_graph=use_graph,
                    stop_on_eos=stop_on_eos,
                    use_tc=use_tc,
                    use_fused=use_fused,
                    use_pdl=use_pdl,
                )
            )
        st = sleek.cuda.Stream()
        with sleek.cuda.stream(st):
            self.prefill(prompt, ws, use_tc=use_tc, last_token_only=True)
            if eff_max == 1:
                st.synchronize()
                return [int(ws.out_tokens[t_len - 1 : t_len].cpu().numpy()[0])]
            from sleek.graph.conditional import conditional_while_available

            want_while = (
                bool(use_graph and conditional_while_available())
                if use_while_graph is None
                else bool(use_graph and use_while_graph)
            )
            if want_while:
                while_runner = self.capture_decode_while_graph(
                    ws,
                    st,
                    eos_ids=(eos_ids if stop_on_eos else ()),
                    use_fused=use_fused,
                    use_pdl=use_pdl,
                )
                produced = while_runner.run(eff_max - 1, stream=st)
                total = 1 + produced
                return [int(x) for x in ws.out_tokens[t_len - 1 : t_len - 1 + total].cpu().numpy().tolist()]

            g = self.capture_decode_graph(ws, st, use_fused=use_fused, use_pdl=use_pdl) if use_graph else None
            generated = 1  # first token already produced at out_tokens[t_len - 1]
            while generated < eff_max:
                chunk = min(k_replay, eff_max - generated)
                if g is not None:
                    g.replay_n(chunk, stream=st)
                else:
                    for _ in range(chunk):
                        self.decode_step(ws, use_fused=use_fused, use_pdl=use_pdl)
                generated += chunk
                if stop_on_eos:
                    st.synchronize()
                    toks = ws.out_tokens[t_len - 1 : t_len - 1 + generated].cpu().numpy().tolist()
                    for idx, tok in enumerate(toks):
                        if int(tok) in eos_ids:
                            return [int(x) for x in toks[: idx + 1]]
            st.synchronize()
            return [int(x) for x in ws.out_tokens[t_len - 1 : t_len - 1 + eff_max].cpu().numpy().tolist()]

    def create_serving_engine(
        self,
        *,
        max_batch: int = 8,
        num_blocks: int = 256,
        block_size: int = 16,
        max_prefill_chunk: int = 256,
        max_seq: int | None = None,
        weights_quant: str | None = None,
        quant_group_size: int = 64,
        quantize_lm_head: bool | None = None,
        prefill_green_ctx=None,
        decode_green_ctx=None,
        locality_domain: int | None = None,
        use_graph: bool = True,
        target: str | None = None,
    ):
        """Wrap this ``CausalLM`` in a zero-PyTorch ``ContinuousBatchEngine`` with paged KV & prefix sharing."""
        from .serve import ContinuousBatchEngine

        return ContinuousBatchEngine(
            self,
            max_batch=max_batch,
            num_blocks=num_blocks,
            block_size=block_size,
            max_prefill_chunk=max_prefill_chunk,
            max_seq=max_seq,
            weights_quant=weights_quant,
            quant_group_size=quant_group_size,
            quantize_lm_head=quantize_lm_head,
            prefill_green_ctx=prefill_green_ctx,
            decode_green_ctx=decode_green_ctx,
            locality_domain=locality_domain,
            use_graph=use_graph,
            target=target,
        )


LlamaModel = CausalLM
