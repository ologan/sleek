# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Comprehensive torch-free GPU unit, parity, memory, offline-AOT, and latency suite for Sleek embeddings & rerankers.

Zero PyTorch or ``transformers`` required (``SLEEK_DSL_BLOCK=torch`` clean):
  1. Kernel-level GPU parity vs pure-NumPy float64 oracles:
     - ``qkv_qknorm_rope_varlen_bf16`` (D=32/64/128, qk_norm_mode=0/1/2, bias=0/1, apply_rope=0/1, pos<0 zeroing)
     - ``swiglu_packed_bf16`` (aligned & odd widths)
     - ``pool_slice_l2norm`` (f32 & bf16, last_token/mean/cls, Matryoshka before L2, empty/zero-row 0.0, CUDAGraph)
     - ``varlen_gqa_attn_bf16`` (D=32/64/128, causal=0/1, GQA/MHA, zero cross-seq & padded-tail leakage)
     - ``encoder_embed_layernorm_bf16``, ``res_add_bias_layernorm_bf16``, ``bias_gelu_bf16``
  2. Tier 1 ``TextEmbeddingModel`` & ``EmbeddingWorkspace`` synthetic GPU tests (100% offline-first):
     - Tiny ``qwen3`` (D=64, bare prefix, no ``lm_head``) & ``llama`` (D=128, ``model.`` prefix, extra ``lm_head`` ignored)
     - ``B=1`` CUDAGraph vs ``B=1`` eager vs ``B>1`` packed varlen, all poolings, Matryoshka, ``return_device``,
       non-aliasing, zero-alloc ``out=``, batch/token chunking, empty ``[]`` input
     - CPU ``sleek.memory.planning`` vs live ``sleek.cuda.memory_allocated()`` (0 KVCache, 0 full logits)
  3. Tier 2.1 ``CausalLM.prefill(..., last_token_only=True)`` & ``CrossEncoderReranker`` synthetic GPU tests
  4. Tier 2.2 ``BidirectionalEncoder`` / ``TextEmbeddingModel`` on synthetic ``bert`` (D=32 portable & D=64 TC)
  5. Optional cached real-checkpoint GPU tests (``Qwen3-Embedding-0.6B``, ``Qwen3-Reranker-0.6B``, ``bge-small-en-v1.5``)
  6. Offline AOT subprocess test (``SLEEK_AOT_OFFLINE=1`` + ``SLEEK_DSL_BLOCK=torch``, zero ``cutlass``/``torch`` imports)
"""
from __future__ import annotations

import gc
import json
import math
import os
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _helpers import bf16_cuda_to_f32, bf16_u16_to_f64, f32_to_bf16_u16, to_gpu_bf16

import sleek
from sleek.models import (
    BidirectionalEncoder,
    CausalLM,
    CrossEncoderReranker,
    EmbeddingWorkspace,
    EncoderConfig,
    EncoderWeights,
    EncoderWorkspace,
    InferenceWorkspace,
    TextEmbeddingModel,
    TransformerConfig,
    Weights,
    build_rope_cos_sin,
    load_lm_head_rows,
    resolve_hf_model,
)
from sleek.models._dsl_ops import (
    bias_gelu_bf16,
    encoder_embed_layernorm_bf16 as dsl_encoder_embed_layernorm_bf16,
    res_add_bias_layernorm_bf16,
)
from sleek.models._embed_cute import (
    encoder_embed_layernorm_bf16,
    pool_slice_l2norm,
    pool_slice_l2norm_bf16,
    pool_slice_l2norm_f32,
    qkv_qknorm_rope_varlen_bf16,
    swiglu_packed_bf16,
    varlen_gqa_attn_bf16,
)

# ---------------------------------------------------------------------------
# Shared Pure-NumPy Helpers, Checkpoints & Float64 Oracles (Torch-Free)
# ---------------------------------------------------------------------------


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64).reshape(-1)
    b64 = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    assert denom > 0.0, "cosine similarity undefined for zero vector"
    return float(np.dot(a64, b64) / denom)


def _row_cosines(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    assert a64.shape == b64.shape and a64.ndim == 2
    out = np.empty((a64.shape[0],), dtype=np.float64)
    for i in range(a64.shape[0]):
        out[i] = _cosine_sim(a64[i], b64[i])
    return out


def _make_bf16_pair(
    rng: np.random.Generator,
    shape: tuple[int, ...],
    *,
    scale: float = 0.5,
    offset: float = 0.0,
) -> tuple[sleek.Tensor, np.ndarray]:
    """Return ``(cuda_bf16_tensor, exact_bf16_rounded_float64_array)``."""
    raw = (rng.standard_normal(shape) * scale + offset).astype(np.float32)
    u16 = f32_to_bf16_u16(raw)
    gpu = sleek.from_numpy(np.ascontiguousarray(u16)).to("cuda").view(sleek.bfloat16).view(*shape)
    return gpu, bf16_u16_to_f64(u16)


def _gpu_i32(vals: list[int] | np.ndarray) -> sleek.Tensor:
    return sleek.from_numpy(np.ascontiguousarray(vals, dtype=np.int32)).to("cuda")


def _bf16_u16_from_gpu(t: sleek.Tensor) -> np.ndarray:
    return t.view(sleek.uint16).cpu().numpy().copy().reshape(t.shape)


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """Write a valid safetensors file from ``{name: (st_dtype, raw_numpy_array)}``."""
    entries: dict[str, Any] = {}
    offset = 0
    payloads: list[bytes] = []
    for name, (st_dtype, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        entries[name] = {
            "dtype": st_dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        payloads.append(raw)
    header = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(header)))
        fh.write(header)
        for chunk in payloads:
            fh.write(chunk)


def _write_bytelevel_bpe_tokenizer(path: Path, *, vocab_size: int = 272) -> tuple[int, int]:
    """Write a minimal Hugging Face ByteLevel BPE ``tokenizer.json`` where ``'yes'`` and ``'no'`` are single tokens.

    Compatible with both ``SimpleJsonTokenizer`` and Rust ``tokenizers``; returns ``(no_id, yes_id)``.
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs, strict=True)}

    vocab: dict[str, int] = {b2u[b]: b for b in range(256)}
    vocab["ye"] = 256
    vocab["yes"] = 257
    vocab["no"] = 258
    specials = [
        ("<|endoftext|>", 259),
        ("<|im_start|>", 260),
        ("<|im_end|>", 261),
        ("<think>", 262),
        ("</think>", 263),
    ]
    for tok, tid in specials:
        vocab[tok] = tid
    for extra_id in range(264, vocab_size):
        vocab[f"<unused_{extra_id}>"] = extra_id

    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": tid,
                "content": tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for tok, tid in specials
        ],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": True,
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": ["y e", "ye s", "n o"],
        },
    }
    (path / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (path / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<|endoftext|>", "pad_token": "<|endoftext|>"}),
        encoding="utf-8",
    )
    return 258, 257


def _is_hf_snapshot_cached(repo_id: str) -> bool:
    """Return True iff ``repo_id`` has a local safetensors snapshot cached under ``HF_HOME`` / Hub cache."""
    try:
        resolved = resolve_hf_model(repo_id, local_files_only=True)
    except FileNotFoundError:
        return False
    snap = resolved.parent if resolved.is_file() else resolved
    if not (snap / "config.json").is_file():
        return False
    if (snap / "model.safetensors").is_file():
        return True
    idx_path = snap / "model.safetensors.index.json"
    if idx_path.is_file():
        try:
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            wmap = idx.get("weight_map")
            return isinstance(wmap, dict) and bool(wmap) and all(
                (snap / s).is_file() for s in dict.fromkeys(wmap.values())
            )
        except (OSError, ValueError):
            return False
    return False


# ---------------------------------------------------------------------------
# Pure-NumPy Float64 Reference Oracles
# ---------------------------------------------------------------------------


def _ref_rms_norm(x: np.ndarray, weight: np.ndarray | None, eps: float) -> np.ndarray:
    rstd = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    y = x * rstd
    return y * weight if weight is not None else y


def _ref_layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    diff = x - mean
    var = np.mean(diff * diff, axis=-1, keepdims=True)
    return diff / np.sqrt(var + eps) * weight + bias


def _ref_gelu_erf(x: np.ndarray) -> np.ndarray:
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    flat = x.reshape(-1)
    erf_vals = np.fromiter((math.erf(float(v) * inv_sqrt2) for v in flat), dtype=np.float64, count=flat.size)
    return (0.5 * x * (1.0 + erf_vals.reshape(x.shape))).astype(np.float64)


def _ref_qkv_qknorm_rope_varlen(
    qkv: np.ndarray,
    *,
    hq: int,
    hkv: int,
    hd: int,
    qkv_bias: np.ndarray | None,
    q_norm_w: np.ndarray | None,
    k_norm_w: np.ndarray | None,
    qk_norm_mode: int,
    positions: np.ndarray | None,
    cos_sin: np.ndarray | None,
    eps: float,
    apply_rope: bool,
    interleaved: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    total_T = qkv.shape[0]
    x = qkv + qkv_bias[None, :] if qkv_bias is not None else qkv.copy()
    q_dim = hq * hd
    kv_dim = hkv * hd
    q = x[:, :q_dim].reshape(total_T, hq, hd).copy()
    k = x[:, q_dim : q_dim + kv_dim].reshape(total_T, hkv, hd).copy()
    v = x[:, q_dim + kv_dim :].reshape(total_T, hkv, hd).copy()

    if qk_norm_mode == 1:
        assert q_norm_w is not None and k_norm_w is not None
        q = _ref_rms_norm(q, q_norm_w[None, None, :], eps)
        k = _ref_rms_norm(k, k_norm_w[None, None, :], eps)

    if apply_rope:
        assert positions is not None and cos_sin is not None
        max_pos = cos_sin.shape[0]
        half = hd // 2
        pos_clamped = np.clip(positions, 0, max_pos - 1)
        c = cos_sin[pos_clamped, :half]
        s = cos_sin[pos_clamped, half:]

        def _rot(arr: np.ndarray) -> np.ndarray:
            out = np.empty_like(arr)
            if interleaved:
                u0, u1 = arr[..., 0::2], arr[..., 1::2]
                out[..., 0::2] = u0 * c[:, None, :] - u1 * s[:, None, :]
                out[..., 1::2] = u0 * s[:, None, :] + u1 * c[:, None, :]
            else:
                u0, u1 = arr[..., :half], arr[..., half:]
                out[..., :half] = u0 * c[:, None, :] - u1 * s[:, None, :]
                out[..., half:] = u0 * s[:, None, :] + u1 * c[:, None, :]
            return out

        q = _rot(q)
        k = _rot(k)

    if qk_norm_mode == 2:
        q = _ref_rms_norm(q, None, eps)
        k = _ref_rms_norm(k, None, eps)

    if positions is not None:
        neg = positions < 0
        q[neg] = 0.0
        k[neg] = 0.0
        v[neg] = 0.0
    return q, k, v


def _ref_pool_slice_l2norm(
    hidden: np.ndarray,
    cu_seqlens: np.ndarray,
    *,
    pool_mode: str,
    normalize: bool,
    out_dim: int,
    eps: float = 1e-12,
) -> np.ndarray:
    B = len(cu_seqlens) - 1
    out = np.zeros((B, out_dim), dtype=np.float64)
    for b in range(B):
        s, e = int(cu_seqlens[b]), int(cu_seqlens[b + 1])
        if e <= s:
            continue
        if pool_mode == "last_token":
            vec = hidden[e - 1, :out_dim].copy()
        elif pool_mode == "cls":
            vec = hidden[s, :out_dim].copy()
        elif pool_mode == "mean":
            vec = np.mean(hidden[s:e, :out_dim], axis=0)
        else:
            raise ValueError(pool_mode)
        if normalize:
            norm = float(np.sqrt(np.sum(vec * vec)))
            if norm > 0.0:
                vec = vec / max(norm, eps)
            else:
                vec[:] = 0.0
        out[b] = vec
    return out


def _ref_varlen_gqa_attn(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    cu_seqlens: np.ndarray,
    *,
    causal: bool,
    scale: float | None = None,
) -> np.ndarray:
    total_T, hq, hd = q.shape
    hkv = k.shape[1]
    gqa = hq // hkv
    sc = (1.0 / math.sqrt(float(hd))) if scale is None else float(scale)
    out = np.zeros((total_T, hq, hd), dtype=np.float64)
    for b in range(len(cu_seqlens) - 1):
        s, e = int(cu_seqlens[b]), int(cu_seqlens[b + 1])
        if e <= s:
            continue
        seq_len = e - s
        mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1) if causal else None
        for h in range(hq):
            kh = h // gqa
            scores = (q[s:e, h, :] @ k[s:e, kh, :].T) * sc
            if mask is not None:
                scores[mask] = -1e30
            scores -= scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=-1, keepdims=True)
            out[s:e, h, :] = probs @ v[s:e, kh, :]
    return out


def _ref_causal_transformer_hidden(
    cfg: TransformerConfig,
    weights_u16: dict[str, np.ndarray],
    token_ids: list[int],
    *,
    prefix: str,
) -> np.ndarray:
    """Float64 NumPy oracle returning post-final-RMSNorm hidden states ``[T, H]`` for a causal transformer."""
    T = len(token_ids)
    h = bf16_u16_to_f64(weights_u16[f"{prefix}embed_tokens.weight"][token_ids])
    inv_f = 1.0 / (cfg.rope_theta ** (np.arange(0, cfg.head_dim, 2, dtype=np.float64) / cfg.head_dim))
    ang = np.arange(T, dtype=np.float64)[:, None] * inv_f[None, :]
    cos, sin = np.cos(ang), np.sin(ang)
    half = cfg.head_dim // 2
    gqa = cfg.num_attention_heads // cfg.num_key_value_heads
    sc = 1.0 / math.sqrt(float(cfg.head_dim))
    q_idx = np.arange(T)[:, None]
    k_idx = np.arange(T)[None, :]
    base_causal_mask = k_idx > q_idx

    for i in range(cfg.num_hidden_layers):
        lp = f"{prefix}layers.{i}"
        win = cfg.layer_sliding_window(i)
        causal_mask = base_causal_mask | ((q_idx - k_idx) >= win) if win > 0 else base_causal_mask
        xn = _ref_rms_norm(h, bf16_u16_to_f64(weights_u16[f"{lp}.input_layernorm.weight"]), cfg.rms_norm_eps)
        q = (xn @ bf16_u16_to_f64(weights_u16[f"{lp}.self_attn.q_proj.weight"]).T).reshape(
            T, cfg.num_attention_heads, cfg.head_dim
        )
        k = (xn @ bf16_u16_to_f64(weights_u16[f"{lp}.self_attn.k_proj.weight"]).T).reshape(
            T, cfg.num_key_value_heads, cfg.head_dim
        )
        v = (xn @ bf16_u16_to_f64(weights_u16[f"{lp}.self_attn.v_proj.weight"]).T).reshape(
            T, cfg.num_key_value_heads, cfg.head_dim
        )
        if cfg.has_learned_qk_norm:
            qn = bf16_u16_to_f64(weights_u16[f"{lp}.self_attn.q_norm.weight"])
            kn = bf16_u16_to_f64(weights_u16[f"{lp}.self_attn.k_norm.weight"])
            q = _ref_rms_norm(q, qn[None, None, :], cfg.rms_norm_eps)
            k = _ref_rms_norm(k, kn[None, None, :], cfg.rms_norm_eps)
        q_r = np.concatenate(
            [
                q[..., :half] * cos[:, None, :] - q[..., half:] * sin[:, None, :],
                q[..., half:] * cos[:, None, :] + q[..., :half] * sin[:, None, :],
            ],
            axis=-1,
        )
        k_r = np.concatenate(
            [
                k[..., :half] * cos[:, None, :] - k[..., half:] * sin[:, None, :],
                k[..., half:] * cos[:, None, :] + k[..., :half] * sin[:, None, :],
            ],
            axis=-1,
        )
        ao = np.zeros_like(q_r)
        for hi in range(cfg.num_attention_heads):
            khi = hi // gqa
            s = (q_r[:, hi, :] @ k_r[:, khi, :].T) * sc
            s[causal_mask] = -1e30
            s -= s.max(axis=-1, keepdims=True)
            pr = np.exp(s)
            pr /= pr.sum(axis=-1, keepdims=True)
            ao[:, hi, :] = pr @ v[:, khi, :]
        h = h + ao.reshape(T, cfg.q_dim) @ bf16_u16_to_f64(weights_u16[f"{lp}.self_attn.o_proj.weight"]).T

        xn2 = _ref_rms_norm(
            h, bf16_u16_to_f64(weights_u16[f"{lp}.post_attention_layernorm.weight"]), cfg.rms_norm_eps
        )
        g = xn2 @ bf16_u16_to_f64(weights_u16[f"{lp}.mlp.gate_proj.weight"]).T
        u = xn2 @ bf16_u16_to_f64(weights_u16[f"{lp}.mlp.up_proj.weight"]).T
        sw = (g / (1.0 + np.exp(-g))) * u
        h = h + sw @ bf16_u16_to_f64(weights_u16[f"{lp}.mlp.down_proj.weight"]).T

    return _ref_rms_norm(h, bf16_u16_to_f64(weights_u16[f"{prefix}norm.weight"]), cfg.rms_norm_eps)


def _ref_bert_encoder_hidden(
    cfg: EncoderConfig,
    weights_u16: dict[str, np.ndarray],
    token_ids: list[int],
    *,
    prefix: str,
    token_type_ids: list[int] | None = None,
) -> np.ndarray:
    """Float64 NumPy oracle returning final hidden states ``[T, H]`` for a bidirectional BERT encoder."""
    T = len(token_ids)
    tt_ids = [0] * T if token_type_ids is None else list(token_type_ids)
    w_emb = bf16_u16_to_f64(weights_u16[f"{prefix}embeddings.word_embeddings.weight"])[token_ids]
    p_emb = bf16_u16_to_f64(weights_u16[f"{prefix}embeddings.position_embeddings.weight"])[np.arange(T)]
    t_emb = bf16_u16_to_f64(weights_u16[f"{prefix}embeddings.token_type_embeddings.weight"])[tt_ids]
    h = _ref_layer_norm(
        w_emb + p_emb + t_emb,
        bf16_u16_to_f64(weights_u16[f"{prefix}embeddings.LayerNorm.weight"]),
        bf16_u16_to_f64(weights_u16[f"{prefix}embeddings.LayerNorm.bias"]),
        cfg.layer_norm_eps,
    )
    sc = 1.0 / math.sqrt(float(cfg.head_dim))
    for i in range(cfg.num_hidden_layers):
        lp = f"{prefix}encoder.layer.{i}"
        q = (
            h @ bf16_u16_to_f64(weights_u16[f"{lp}.attention.self.query.weight"]).T
            + bf16_u16_to_f64(weights_u16[f"{lp}.attention.self.query.bias"])
        ).reshape(T, cfg.num_attention_heads, cfg.head_dim)
        k = (
            h @ bf16_u16_to_f64(weights_u16[f"{lp}.attention.self.key.weight"]).T
            + bf16_u16_to_f64(weights_u16[f"{lp}.attention.self.key.bias"])
        ).reshape(T, cfg.num_attention_heads, cfg.head_dim)
        v = (
            h @ bf16_u16_to_f64(weights_u16[f"{lp}.attention.self.value.weight"]).T
            + bf16_u16_to_f64(weights_u16[f"{lp}.attention.self.value.bias"])
        ).reshape(T, cfg.num_attention_heads, cfg.head_dim)
        ao = np.zeros_like(q)
        for hi in range(cfg.num_attention_heads):
            scores = (q[:, hi, :] @ k[:, hi, :].T) * sc
            scores -= scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=-1, keepdims=True)
            ao[:, hi, :] = probs @ v[:, hi, :]
        proj = (
            ao.reshape(T, cfg.hidden_size)
            @ bf16_u16_to_f64(weights_u16[f"{lp}.attention.output.dense.weight"]).T
            + bf16_u16_to_f64(weights_u16[f"{lp}.attention.output.dense.bias"])
        )
        h = _ref_layer_norm(
            proj + h,
            bf16_u16_to_f64(weights_u16[f"{lp}.attention.output.LayerNorm.weight"]),
            bf16_u16_to_f64(weights_u16[f"{lp}.attention.output.LayerNorm.bias"]),
            cfg.layer_norm_eps,
        )
        inter = (
            h @ bf16_u16_to_f64(weights_u16[f"{lp}.intermediate.dense.weight"]).T
            + bf16_u16_to_f64(weights_u16[f"{lp}.intermediate.dense.bias"])
        )
        act = _ref_gelu_erf(inter)
        ffn_out = (
            act @ bf16_u16_to_f64(weights_u16[f"{lp}.output.dense.weight"]).T
            + bf16_u16_to_f64(weights_u16[f"{lp}.output.dense.bias"])
        )
        h = _ref_layer_norm(
            ffn_out + h,
            bf16_u16_to_f64(weights_u16[f"{lp}.output.LayerNorm.weight"]),
            bf16_u16_to_f64(weights_u16[f"{lp}.output.LayerNorm.bias"]),
            cfg.layer_norm_eps,
        )
    return h


def _make_synthetic_causal_ckpt(
    root: Path,
    *,
    model_type: str,
    prefix: str,
    head_dim: int,
    hidden_size: int,
    num_heads: int,
    num_kv_heads: int,
    intermediate_size: int,
    num_layers: int = 2,
    vocab_size: int = 272,
    max_position_embeddings: int = 512,
    tie_word_embeddings: bool = True,
    include_lm_head_file: bool = False,
    sliding_window: int | None = None,
    seed: int = 42,
    with_tokenizer: bool = False,
) -> tuple[TransformerConfig, dict[str, np.ndarray], tuple[int, int] | None]:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    cfg_dict: dict[str, Any] = {
        "model_type": model_type,
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": max_position_embeddings,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": tie_word_embeddings,
        "bos_token_id": 1,
        "eos_token_id": 259 if with_tokenizer else 2,
    }
    if sliding_window is not None:
        cfg_dict["sliding_window"] = int(sliding_window)
    (root / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    cfg = TransformerConfig.from_hf_json(root)

    w_u16: dict[str, np.ndarray] = {
        f"{prefix}embed_tokens.weight": f32_to_bf16_u16(
            rng.standard_normal((vocab_size, hidden_size)).astype(np.float32) * 0.25
        ),
        f"{prefix}norm.weight": f32_to_bf16_u16(
            (rng.standard_normal(hidden_size) * 0.1 + 1.0).astype(np.float32)
        ),
    }
    if include_lm_head_file or not tie_word_embeddings:
        w_u16["lm_head.weight"] = f32_to_bf16_u16(
            rng.standard_normal((vocab_size, hidden_size)).astype(np.float32) * 0.25
        )
    for i in range(num_layers):
        lp = f"{prefix}layers.{i}"
        w_u16[f"{lp}.input_layernorm.weight"] = f32_to_bf16_u16(
            (rng.standard_normal(hidden_size) * 0.1 + 1.0).astype(np.float32)
        )
        w_u16[f"{lp}.self_attn.q_proj.weight"] = f32_to_bf16_u16(
            rng.standard_normal((cfg.q_dim, hidden_size)).astype(np.float32) * 0.12
        )
        w_u16[f"{lp}.self_attn.k_proj.weight"] = f32_to_bf16_u16(
            rng.standard_normal((cfg.kv_dim, hidden_size)).astype(np.float32) * 0.12
        )
        w_u16[f"{lp}.self_attn.v_proj.weight"] = f32_to_bf16_u16(
            rng.standard_normal((cfg.kv_dim, hidden_size)).astype(np.float32) * 0.12
        )
        w_u16[f"{lp}.self_attn.o_proj.weight"] = f32_to_bf16_u16(
            rng.standard_normal((hidden_size, cfg.q_dim)).astype(np.float32) * 0.12
        )
        if cfg.has_learned_qk_norm:
            w_u16[f"{lp}.self_attn.q_norm.weight"] = f32_to_bf16_u16(
                (rng.standard_normal(head_dim) * 0.1 + 1.0).astype(np.float32)
            )
            w_u16[f"{lp}.self_attn.k_norm.weight"] = f32_to_bf16_u16(
                (rng.standard_normal(head_dim) * 0.1 + 1.0).astype(np.float32)
            )
        w_u16[f"{lp}.post_attention_layernorm.weight"] = f32_to_bf16_u16(
            (rng.standard_normal(hidden_size) * 0.1 + 1.0).astype(np.float32)
        )
        w_u16[f"{lp}.mlp.gate_proj.weight"] = f32_to_bf16_u16(
            rng.standard_normal((intermediate_size, hidden_size)).astype(np.float32) * 0.12
        )
        w_u16[f"{lp}.mlp.up_proj.weight"] = f32_to_bf16_u16(
            rng.standard_normal((intermediate_size, hidden_size)).astype(np.float32) * 0.12
        )
        w_u16[f"{lp}.mlp.down_proj.weight"] = f32_to_bf16_u16(
            rng.standard_normal((hidden_size, intermediate_size)).astype(np.float32) * 0.12
        )

    _write_safetensors(root / "model.safetensors", {k: ("BF16", v) for k, v in w_u16.items()})
    tok_pair = _write_bytelevel_bpe_tokenizer(root, vocab_size=vocab_size) if with_tokenizer else None
    return cfg, w_u16, tok_pair


def _make_synthetic_bert_ckpt(
    root: Path,
    *,
    prefix: str,
    hidden_size: int,
    num_heads: int,
    intermediate_size: int,
    num_layers: int = 2,
    vocab_size: int = 256,
    max_position_embeddings: int = 128,
    include_ignored_keys: bool = True,
    seed: int = 77,
) -> tuple[EncoderConfig, dict[str, np.ndarray]]:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    cfg_dict = {
        "model_type": "bert",
        "architectures": ["BertModel"],
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "intermediate_size": intermediate_size,
        "max_position_embeddings": max_position_embeddings,
        "type_vocab_size": 2,
        "layer_norm_eps": 1e-12,
        "hidden_act": "gelu",
        "position_embedding_type": "absolute",
        "pad_token_id": 0,
    }
    (root / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    cfg = EncoderConfig.from_json(root)

    w_u16: dict[str, np.ndarray] = {
        f"{prefix}embeddings.word_embeddings.weight": f32_to_bf16_u16(
            rng.standard_normal((vocab_size, hidden_size)).astype(np.float32) * 0.25
        ),
        f"{prefix}embeddings.position_embeddings.weight": f32_to_bf16_u16(
            rng.standard_normal((max_position_embeddings, hidden_size)).astype(np.float32) * 0.1
        ),
        f"{prefix}embeddings.token_type_embeddings.weight": f32_to_bf16_u16(
            rng.standard_normal((2, hidden_size)).astype(np.float32) * 0.35
        ),
        f"{prefix}embeddings.LayerNorm.weight": f32_to_bf16_u16(
            (rng.standard_normal(hidden_size) * 0.1 + 1.0).astype(np.float32)
        ),
        f"{prefix}embeddings.LayerNorm.bias": f32_to_bf16_u16(
            (rng.standard_normal(hidden_size) * 0.05).astype(np.float32)
        ),
    }
    for i in range(num_layers):
        lp = f"{prefix}encoder.layer.{i}"
        for sub in ("query", "key", "value"):
            w_u16[f"{lp}.attention.self.{sub}.weight"] = f32_to_bf16_u16(
                rng.standard_normal((hidden_size, hidden_size)).astype(np.float32) * 0.12
            )
            w_u16[f"{lp}.attention.self.{sub}.bias"] = f32_to_bf16_u16(
                rng.standard_normal(hidden_size).astype(np.float32) * 0.05
            )
        w_u16[f"{lp}.attention.output.dense.weight"] = f32_to_bf16_u16(
            rng.standard_normal((hidden_size, hidden_size)).astype(np.float32) * 0.12
        )
        w_u16[f"{lp}.attention.output.dense.bias"] = f32_to_bf16_u16(
            rng.standard_normal(hidden_size).astype(np.float32) * 0.05
        )
        w_u16[f"{lp}.attention.output.LayerNorm.weight"] = f32_to_bf16_u16(
            (rng.standard_normal(hidden_size) * 0.1 + 1.0).astype(np.float32)
        )
        w_u16[f"{lp}.attention.output.LayerNorm.bias"] = f32_to_bf16_u16(
            (rng.standard_normal(hidden_size) * 0.05).astype(np.float32)
        )
        w_u16[f"{lp}.intermediate.dense.weight"] = f32_to_bf16_u16(
            rng.standard_normal((intermediate_size, hidden_size)).astype(np.float32) * 0.12
        )
        w_u16[f"{lp}.intermediate.dense.bias"] = f32_to_bf16_u16(
            rng.standard_normal(intermediate_size).astype(np.float32) * 0.05
        )
        w_u16[f"{lp}.output.dense.weight"] = f32_to_bf16_u16(
            rng.standard_normal((hidden_size, intermediate_size)).astype(np.float32) * 0.12
        )
        w_u16[f"{lp}.output.dense.bias"] = f32_to_bf16_u16(
            rng.standard_normal(hidden_size).astype(np.float32) * 0.05
        )
        w_u16[f"{lp}.output.LayerNorm.weight"] = f32_to_bf16_u16(
            (rng.standard_normal(hidden_size) * 0.1 + 1.0).astype(np.float32)
        )
        w_u16[f"{lp}.output.LayerNorm.bias"] = f32_to_bf16_u16(
            (rng.standard_normal(hidden_size) * 0.05).astype(np.float32)
        )

    st_map: dict[str, tuple[str, np.ndarray]] = {k: ("BF16", v) for k, v in w_u16.items()}
    if include_ignored_keys:
        st_map[f"{prefix}embeddings.position_ids"] = (
            "I64",
            np.arange(max_position_embeddings, dtype=np.int64).reshape(1, max_position_embeddings),
        )
        st_map[f"{prefix}pooler.dense.weight"] = (
            "F32",
            rng.standard_normal((hidden_size, hidden_size)).astype(np.float32) * 0.05,
        )
        st_map[f"{prefix}pooler.dense.bias"] = ("F32", np.zeros((hidden_size,), dtype=np.float32))
    _write_safetensors(root / "model.safetensors", st_map)
    return cfg, w_u16


# ===========================================================================
# 1. Kernel-Level GPU Parity vs Pure-NumPy Float64 Oracle
# ===========================================================================


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [32, 64, 128])
@pytest.mark.parametrize("qk_norm_mode", [0, 1, 2])
@pytest.mark.parametrize("has_bias", [0, 1])
@pytest.mark.parametrize("apply_rope", [0, 1])
def test_kernel_qkv_qknorm_rope_varlen_bf16_parity(
    head_dim: int,
    qk_norm_mode: int,
    has_bias: int,
    apply_rope: int,
):
    """Parity across D=32/64/128, qk_norm_mode=0/1/2, bias=0/1, apply_rope=0/1, and exact pos<0 zeroing."""
    rng = np.random.default_rng(1000 + head_dim * 13 + qk_norm_mode * 7 + has_bias * 3 + apply_rope)
    hq, hkv = 6, 2
    total_T = 11
    eps = 1e-6
    qkv_cols = (hq + 2 * hkv) * head_dim

    qkv_g, qkv_ref = _make_bf16_pair(rng, (total_T, qkv_cols), scale=0.6)
    bias_g, bias_ref = _make_bf16_pair(rng, (qkv_cols,), scale=0.2) if has_bias else (None, None)
    qw_g, qw_ref = _make_bf16_pair(rng, (head_dim,), scale=0.2, offset=1.0) if qk_norm_mode == 1 else (None, None)
    kw_g, kw_ref = _make_bf16_pair(rng, (head_dim,), scale=0.2, offset=1.0) if qk_norm_mode == 1 else (None, None)

    pos_np = np.array([0, 1, 2, -1, 0, 1, 3, -5, 0, 2, 4], dtype=np.int32)
    pos_g = _gpu_i32(pos_np)
    cos_sin_g = build_rope_cos_sin(32, head_dim, 10000.0, device="cuda") if apply_rope else None
    cos_sin_ref = cos_sin_g.cpu().numpy().astype(np.float64) if cos_sin_g is not None else None

    # Pre-poison outputs so pos < 0 must actively zero them out
    q_out = to_gpu_bf16(np.full((total_T, hq, head_dim), 9.5, dtype=np.float32))
    k_out = to_gpu_bf16(np.full((total_T, hkv, head_dim), -7.25, dtype=np.float32))
    v_out = to_gpu_bf16(np.full((total_T, hkv, head_dim), 4.75, dtype=np.float32))

    interleaved = 1 if (apply_rope and head_dim == 64 and qk_norm_mode == 2) else 0
    qkv_qknorm_rope_varlen_bf16(
        qkv_g,
        q_out,
        k_out,
        v_out,
        qkv_bias=bias_g,
        q_norm_w=qw_g,
        k_norm_w=kw_g,
        qk_norm_mode=qk_norm_mode,
        positions=pos_g,
        cos_sin=cos_sin_g,
        eps=eps,
        apply_rope=apply_rope,
        interleaved=interleaved,
    )
    sleek.cuda.synchronize()

    q_ref, k_ref, v_ref = _ref_qkv_qknorm_rope_varlen(
        qkv_ref,
        hq=hq,
        hkv=hkv,
        hd=head_dim,
        qkv_bias=bias_ref,
        q_norm_w=qw_ref,
        k_norm_w=kw_ref,
        qk_norm_mode=qk_norm_mode,
        positions=pos_np,
        cos_sin=cos_sin_ref,
        eps=eps,
        apply_rope=bool(apply_rope),
        interleaved=bool(interleaved),
    )

    neg_mask = pos_np < 0
    for name, out_g, ref in (("q", q_out, q_ref), ("k", k_out, k_ref), ("v", v_out, v_ref)):
        bits = _bf16_u16_from_gpu(out_g)
        assert np.all(bits[neg_mask] == 0), f"{name}: pos < 0 rows not bit-exact zero"
        got = bf16_cuda_to_f32(out_g)
        np.testing.assert_allclose(got, ref, rtol=2.5e-2, atol=2.5e-2, err_msg=f"{name} mismatch")


@pytest.mark.gpu
@pytest.mark.parametrize("inter", [1, 7, 37, 64, 131, 255, 512, 3072])
def test_kernel_swiglu_packed_bf16_parity(inter: int):
    """Parity for aligned and odd widths on ``swiglu_packed_bf16`` vs float64 oracle."""
    rng = np.random.default_rng(2000 + inter)
    total_T = 9
    gu_g, gu_ref = _make_bf16_pair(rng, (total_T, 2 * inter), scale=1.1)

    out_alloc = swiglu_packed_bf16(gu_g)
    out_pre = sleek.empty((total_T, inter), dtype=sleek.bfloat16, device="cuda")
    swiglu_packed_bf16(gu_g, out=out_pre)
    sleek.cuda.synchronize()

    gate = gu_ref[:, :inter]
    up = gu_ref[:, inter:]
    ref = (gate / (1.0 + np.exp(-gate))) * up

    got_alloc = bf16_cuda_to_f32(out_alloc)
    assert np.array_equal(_bf16_u16_from_gpu(out_alloc), _bf16_u16_from_gpu(out_pre))
    np.testing.assert_allclose(got_alloc, ref, rtol=2.5e-2, atol=2.5e-2)
    if inter >= 8:
        assert _cosine_sim(got_alloc, ref) > 0.9999


@pytest.mark.gpu
@pytest.mark.parametrize("out_dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("pool_mode", ["last_token", "mean", "cls"])
def test_kernel_pool_slice_l2norm_parity_and_edges(out_dtype: str, pool_mode: str):
    """Test f32/bf16, all 3 pooling modes, Matryoshka slice BEFORE L2 norm, empty slice & zero-row 0.0."""
    rng = np.random.default_rng(3000 + hash((out_dtype, pool_mode)) % 1000)
    H = 384
    out_dim = 131
    # Sequences: [len=4 normal, len=0 empty, len=3 exact-zero rows, len=5 normal] -> total_T=12
    cu_np = np.array([0, 4, 4, 7, 12], dtype=np.int32)
    h_raw = (rng.standard_normal((12, H)) * 0.4).astype(np.float32)
    # Give tail dims [out_dim:H] huge values (100x) to prove Matryoshka slicing occurs BEFORE L2 norm
    h_raw[:, out_dim:] = 80.0
    h_raw[4:7, :] = 0.0  # zero-row sequence
    u16 = f32_to_bf16_u16(h_raw)
    h_g = sleek.from_numpy(u16).to("cuda").view(sleek.bfloat16).view(12, H)
    h_ref = bf16_u16_to_f64(u16)
    cu_g = _gpu_i32(cu_np)

    fn = pool_slice_l2norm_f32 if out_dtype == "float32" else pool_slice_l2norm_bf16
    out_norm = fn(h_g, cu_g, pool_mode=pool_mode, normalize=True, out_dim=out_dim)
    out_raw = pool_slice_l2norm(
        h_g, cu_g, pool_mode=pool_mode, normalize=False, out_dim=out_dim, out_dtype=out_dtype
    )
    sleek.cuda.synchronize()

    ref_norm = _ref_pool_slice_l2norm(h_ref, cu_np, pool_mode=pool_mode, normalize=True, out_dim=out_dim)
    ref_raw = _ref_pool_slice_l2norm(h_ref, cu_np, pool_mode=pool_mode, normalize=False, out_dim=out_dim)

    got_norm = out_norm.cpu().numpy() if out_dtype == "float32" else bf16_cuda_to_f32(out_norm)
    got_raw = out_raw.cpu().numpy() if out_dtype == "float32" else bf16_cuda_to_f32(out_raw)

    assert np.all(np.isfinite(got_norm)) and np.all(np.isfinite(got_raw))
    # Empty slice (row 1) and zero-row sequence (row 2) must be exact 0.0
    assert np.all(got_norm[1] == 0.0) and np.all(got_norm[2] == 0.0)
    assert np.all(got_raw[1] == 0.0) and np.all(got_raw[2] == 0.0)

    # Non-empty rows must have unit L2 norm (~1.0), proving tail=80.0 was sliced off BEFORE L2 norm
    for idx in (0, 3):
        l2 = float(np.linalg.norm(got_norm[idx].astype(np.float64)))
        assert abs(l2 - 1.0) < (1e-5 if out_dtype == "float32" else 1e-2)

    tol = 1e-5 if out_dtype == "float32" else 2e-2
    np.testing.assert_allclose(got_norm, ref_norm, rtol=tol, atol=tol)
    np.testing.assert_allclose(got_raw, ref_raw, rtol=tol, atol=tol)

    # Also verify total_T == 0 with B == 2 writes exact 0.0
    h_empty = sleek.empty((0, H), dtype=sleek.bfloat16, device="cuda")
    cu_empty = _gpu_i32([0, 0, 0])
    out_empty = pool_slice_l2norm(
        h_empty, cu_empty, pool_mode=pool_mode, normalize=True, out_dim=64, out_dtype=out_dtype
    )
    sleek.cuda.synchronize()
    got_empty = out_empty.cpu().numpy() if out_dtype == "float32" else bf16_cuda_to_f32(out_empty)
    assert got_empty.shape == (2, 64) and np.all(got_empty == 0.0)


@pytest.mark.gpu
def test_kernel_pool_slice_l2norm_cudagraph_inplace_cu_seqlens():
    """Capture ``pool_slice_l2norm`` in a ``CUDAGraph`` and update ``cu_seqlens`` in place between replays."""
    rng = np.random.default_rng(3141)
    total_T, H, out_dim, B = 16, 256, 128, 3
    h_g, h_ref = _make_bf16_pair(rng, (total_T, H), scale=0.7)
    cu_g = _gpu_i32([0, 5, 11, 16])
    out_g = sleek.empty((B, out_dim), dtype=sleek.float32, device="cuda")

    stream = sleek.cuda.Stream()
    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.stream(stream):
        pool_slice_l2norm(h_g, cu_g, out=out_g, pool_mode="mean", normalize=True, out_dim=out_dim, stream=stream)
        stream.synchronize()
        with sleek.cuda.graph(g, stream=stream):
            pool_slice_l2norm(h_g, cu_g, out=out_g, pool_mode="mean", normalize=True, out_dim=out_dim, stream=stream)
        g.upload(stream)
        stream.synchronize()

    for cu_list in ([0, 5, 11, 16], [0, 3, 3, 14], [0, 1, 7, 10]):
        cu_np = np.array(cu_list, dtype=np.int32)
        with sleek.cuda.stream(stream):
            cu_g.copy_(sleek.from_numpy(cu_np))
            g.replay(stream=stream)
            stream.synchronize()
        got = out_g.cpu().numpy()
        ref = _ref_pool_slice_l2norm(h_ref, cu_np, pool_mode="mean", normalize=True, out_dim=out_dim)
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [32, 64, 128])
@pytest.mark.parametrize("causal", [0, 1])
@pytest.mark.parametrize("hq_hkv", [(8, 2), (4, 4)])
def test_kernel_varlen_gqa_attn_bf16_parity_and_isolation(
    head_dim: int,
    causal: int,
    hq_hkv: tuple[int, int],
):
    """Test D=32/64/128, causal=0/1, GQA/MHA, zero cross-sequence leakage, and zero padded-tail leakage."""
    hq, hkv = hq_hkv
    rng = np.random.default_rng(4000 + head_dim * 17 + causal * 5 + hq)
    # 4 sequences: len=3, len=0 (empty), len=7, len=5 -> active_T=15; padded tail rows 15..19 -> total_T=20
    active_T, total_T = 15, 20
    cu_np = np.array([0, 3, 3, 10, 15], dtype=np.int32)
    cu_g = _gpu_i32(cu_np)

    q_g, q_ref = _make_bf16_pair(rng, (total_T, hq, head_dim), scale=0.45)
    k_g, k_ref = _make_bf16_pair(rng, (total_T, hkv, head_dim), scale=0.45)
    v_g, v_ref = _make_bf16_pair(rng, (total_T, hkv, head_dim), scale=0.45)

    # Pre-poison output to prove padded tail rows [active_T:total_T] are actively zeroed
    out_g = to_gpu_bf16(np.full((total_T, hq, head_dim), 11.25, dtype=np.float32))
    varlen_gqa_attn_bf16(q_g, k_g, v_g, cu_g, out=out_g, causal=bool(causal))
    sleek.cuda.synchronize()

    ref = _ref_varlen_gqa_attn(q_ref, k_ref, v_ref, cu_np, causal=bool(causal))
    got_bits = _bf16_u16_from_gpu(out_g)
    got_f32 = bf16_cuda_to_f32(out_g)

    assert np.all(got_bits[active_T:] == 0), "padded tail rows must be bit-exact zero"
    np.testing.assert_allclose(got_f32[:active_T], ref[:active_T], rtol=2e-2, atol=2e-2)
    assert _cosine_sim(got_f32[:active_T], ref[:active_T]) > 0.9998

    # Cross-sequence AND padded-tail isolation: massively perturb sequence 2 [3:10] and tail [15:20]
    k_pert = k_ref.astype(np.float32).copy()
    v_pert = v_ref.astype(np.float32).copy()
    k_pert[3:10] = 60.0
    v_pert[3:10] = -80.0
    k_pert[active_T:] = -90.0
    v_pert[active_T:] = 90.0
    out_pert = to_gpu_bf16(np.full((total_T, hq, head_dim), -6.5, dtype=np.float32))
    varlen_gqa_attn_bf16(q_g, to_gpu_bf16(k_pert), to_gpu_bf16(v_pert), cu_g, out=out_pert, causal=bool(causal))
    sleek.cuda.synchronize()

    pert_bits = _bf16_u16_from_gpu(out_pert)
    assert np.array_equal(pert_bits[0:3], got_bits[0:3]), "cross-sequence leakage into seq 0"
    assert np.array_equal(pert_bits[10:15], got_bits[10:15]), "cross-sequence leakage into seq 3"
    assert np.all(pert_bits[active_T:] == 0), "padded tail must remain bit-exact zero"


@pytest.mark.gpu
def test_kernel_encoder_embed_res_layernorm_bias_gelu_parity():
    """Parity for ``encoder_embed_layernorm_bf16``, ``res_add_bias_layernorm_bf16``, and ``bias_gelu_bf16``."""
    rng = np.random.default_rng(5050)
    M, V, P, TT, D = 13, 128, 32, 2, 384
    eps = 1e-12

    # 1. encoder_embed_layernorm_bf16: tensor token_type_ids, None, scalar int, and OOB clamping
    word_g, word_ref = _make_bf16_pair(rng, (V, D), scale=0.3)
    pos_g, pos_ref = _make_bf16_pair(rng, (P, D), scale=0.2)
    type_g, type_ref = _make_bf16_pair(rng, (TT, D), scale=0.4)
    lnw_g, lnw_ref = _make_bf16_pair(rng, (D,), scale=0.15, offset=1.0)
    lnb_g, lnb_ref = _make_bf16_pair(rng, (D,), scale=0.1)

    tok_np = np.array([0, 5, 17, 127, -2, 300, 12, 44, 63, 7, 88, 99, 1], dtype=np.int32)
    pos_np = np.array([0, 1, 2, 3, -1, 99, 0, 1, 2, 3, 4, 5, 6], dtype=np.int32)
    tt_np = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0], dtype=np.int32)
    tok_g, pos_ids_g, tt_g = _gpu_i32(tok_np), _gpu_i32(pos_np), _gpu_i32(tt_np)

    tok_c = np.where((tok_np >= 0) & (tok_np < V), tok_np, 0)
    pos_c = np.where((pos_np >= 0) & (pos_np < P), pos_np, 0)

    for mode_tt, tt_arg, tt_eff in (
        ("tensor", tt_g, tt_np),
        ("none", None, np.zeros(M, dtype=np.int32)),
        ("scalar1", 1, np.ones(M, dtype=np.int32)),
    ):
        out_cute = encoder_embed_layernorm_bf16(
            tok_g, pos_ids_g, tt_arg, word_g, pos_g, type_g, lnw_g, lnb_g, eps=eps
        )
        out_dsl = dsl_encoder_embed_layernorm_bf16(
            tok_g, pos_ids_g, tt_arg, word_g, pos_g, type_g, lnw_g, lnb_g, eps=eps
        )
        sleek.cuda.synchronize()
        ref = _ref_layer_norm(word_ref[tok_c] + pos_ref[pos_c] + type_ref[tt_eff], lnw_ref, lnb_ref, eps)
        np.testing.assert_allclose(bf16_cuda_to_f32(out_cute), ref, rtol=2e-2, atol=2e-2, err_msg=mode_tt)
        assert np.array_equal(_bf16_u16_from_gpu(out_cute), _bf16_u16_from_gpu(out_dsl))

    # 2. res_add_bias_layernorm_bf16 (with bias, bias=None, and in-place out=residual)
    x_g, x_ref = _make_bf16_pair(rng, (M, D), scale=0.5)
    res_g, res_ref = _make_bf16_pair(rng, (M, D), scale=0.5)
    bias_g, bias_ref = _make_bf16_pair(rng, (D,), scale=0.2)

    out_with_b = res_add_bias_layernorm_bf16(x_g, res_g, bias_g, lnw_g, lnb_g, eps=eps)
    out_no_b = res_add_bias_layernorm_bf16(x_g, res_g, None, lnw_g, lnb_g, eps=eps)
    res_inplace = res_g.clone()
    res_add_bias_layernorm_bf16(x_g, res_inplace, bias_g, lnw_g, lnb_g, out=res_inplace, eps=eps)
    sleek.cuda.synchronize()

    ref_with_b = _ref_layer_norm(x_ref + bias_ref[None, :] + res_ref, lnw_ref, lnb_ref, eps)
    ref_no_b = _ref_layer_norm(x_ref + res_ref, lnw_ref, lnb_ref, eps)
    np.testing.assert_allclose(bf16_cuda_to_f32(out_with_b), ref_with_b, rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(bf16_cuda_to_f32(out_no_b), ref_no_b, rtol=2e-2, atol=2e-2)
    assert np.array_equal(_bf16_u16_from_gpu(out_with_b), _bf16_u16_from_gpu(res_inplace))

    # 3. bias_gelu_bf16 (aligned & odd widths, with bias, bias=None, in-place)
    for width in (131, 384, 1536):
        gx_g, gx_ref = _make_bf16_pair(rng, (M, width), scale=1.2)
        gb_g, gb_ref = _make_bf16_pair(rng, (width,), scale=0.3)
        o_b = bias_gelu_bf16(gx_g, gb_g)
        o_nb = bias_gelu_bf16(gx_g, None)
        gx_in = gx_g.clone()
        bias_gelu_bf16(gx_in, gb_g, out=gx_in)
        sleek.cuda.synchronize()

        np.testing.assert_allclose(bf16_cuda_to_f32(o_b), _ref_gelu_erf(gx_ref + gb_ref[None, :]), rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(bf16_cuda_to_f32(o_nb), _ref_gelu_erf(gx_ref), rtol=2e-2, atol=2e-2)
        assert np.array_equal(_bf16_u16_from_gpu(o_b), _bf16_u16_from_gpu(gx_in))


# ===========================================================================
# 2. Tier 1 TextEmbeddingModel & EmbeddingWorkspace Synthetic GPU Tests
# ===========================================================================


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("model_type", "prefix", "head_dim", "num_heads", "num_kv_heads", "include_lm_head_file"),
    [
        ("qwen3", "", 64, 4, 2, False),
        ("llama", "model.", 128, 2, 1, True),
    ],
)
def test_tier1_text_embedding_synthetic_oracle_modes_device_and_chunking(
    tmp_path: Path,
    model_type: str,
    prefix: str,
    head_dim: int,
    num_heads: int,
    num_kv_heads: int,
    include_lm_head_file: bool,
):
    """End-to-end Tier 1 parity vs float64 oracle on synthetic qwen3 (D=64) & llama (D=128)."""
    hidden_size = num_heads * head_dim
    ckpt_dir = tmp_path / f"synth_{model_type}"
    cfg, w_u16, _ = _make_synthetic_causal_ckpt(
        ckpt_dir,
        model_type=model_type,
        prefix=prefix,
        head_dim=head_dim,
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        intermediate_size=hidden_size * 2,
        num_layers=2,
        vocab_size=256,
        max_position_embeddings=256,
        tie_word_embeddings=not include_lm_head_file,
        include_lm_head_file=include_lm_head_file,
        seed=600 + head_dim,
    )

    model = TextEmbeddingModel.from_pretrained(
        ckpt_dir,
        load_tokenizer=False,
        max_tokens=128,
        max_seq=128,
        max_batch=16,
        graph_buckets=(8, 16, 32, 64),
        use_graph=True,
    )
    assert model.weights.lm_head is None
    assert not model.is_encoder

    # Multi-length batch with total_T >= 16 (triggers TC doc_mask=True) + short seqs (T < 16)
    seqs = [
        [3, 14, 25, 9, 41],
        [7, 18, 29, 30, 51, 62, 73, 84, 95, 106, 117, 128],
        [11, 22, 33, 44, 55, 66, 77, 88],
        [5, 19, 2],
    ]
    h_oracles = [_ref_causal_transformer_hidden(cfg, w_u16, s, prefix=prefix) for s in seqs]

    # 1. All pooling modes + B=1 graph vs B=1 eager vs B>1 packed varlen vs float64 oracle
    for pooling in ("last_token", "mean", "cls"):
        b1_graph = np.vstack([model.encode([s], pooling=pooling, use_graph=True) for s in seqs])
        b1_eager = np.vstack([model.encode([s], pooling=pooling, use_graph=False) for s in seqs])
        varlen = model.encode(seqs, pooling=pooling, use_graph=True)
        oracle = np.vstack(
            [
                _ref_pool_slice_l2norm(
                    h_o, np.array([0, len(s)], dtype=np.int32), pool_mode=pooling, normalize=True, out_dim=hidden_size
                )
                for h_o, s in zip(h_oracles, seqs, strict=True)
            ]
        )

        assert float(_row_cosines(b1_graph, oracle).min()) > 0.999
        assert float(_row_cosines(b1_eager, oracle).min()) > 0.999
        assert float(_row_cosines(varlen, oracle).min()) > 0.999
        assert float(_row_cosines(b1_graph, b1_eager).min()) > 0.999
        assert float(_row_cosines(b1_graph, varlen).min()) > 0.999

    # Also exercise short packed varlen (total_T < 16 -> portable varlen fallback)
    short_seqs = [[4, 8, 12], [9, 13, 17, 21]]
    short_varlen = model.encode(short_seqs, pooling="last_token")
    short_b1 = np.vstack([model.encode([s], pooling="last_token", use_graph=True) for s in short_seqs])
    assert float(_row_cosines(short_varlen, short_b1).min()) > 0.999

    # 2. Matryoshka dim strictly BEFORE L2 norm (normalize=True & False)
    mrl_dim = hidden_size // 2
    full_unnorm = model.encode(seqs, pooling="last_token", normalize=False)
    mrl_unnorm = model.encode(seqs, pooling="last_token", normalize=False, dim=mrl_dim)
    mrl_norm = model.encode(seqs, pooling="last_token", normalize=True, dim=mrl_dim)
    np.testing.assert_allclose(mrl_unnorm, full_unnorm[:, :mrl_dim], rtol=1e-5, atol=1e-5)

    oracle_mrl = np.vstack(
        [
            _ref_pool_slice_l2norm(
                h_o, np.array([0, len(s)], dtype=np.int32), pool_mode="last_token", normalize=True, out_dim=mrl_dim
            )
            for h_o, s in zip(h_oracles, seqs, strict=True)
        ]
    )
    assert float(_row_cosines(mrl_norm, oracle_mrl).min()) > 0.999
    for row in mrl_norm:
        assert abs(float(np.linalg.norm(row.astype(np.float64))) - 1.0) < 1e-4

    # 3. return_device=True (float32 & bfloat16): non-aliasing across repeated calls + zero-alloc out=
    for dt_name, sleek_dt in (("float32", sleek.float32), ("bfloat16", sleek.bfloat16)):
        t1 = model.encode([seqs[0]], return_device=True, dtype=dt_name, dim=mrl_dim)
        assert isinstance(t1, sleek.Tensor) and t1.is_cuda and t1.dtype is sleek_dt and tuple(t1.shape) == (1, mrl_dim)
        snap1 = t1.cpu().numpy().copy() if dt_name == "float32" else bf16_cuda_to_f32(t1).copy()

        t2 = model.encode([seqs[1]], return_device=True, dtype=dt_name, dim=mrl_dim)
        assert int(t1.data_ptr()) != int(t2.data_ptr())
        snap1_after = t1.cpu().numpy() if dt_name == "float32" else bf16_cuda_to_f32(t1)
        assert np.array_equal(snap1, snap1_after), f"return_device=True ({dt_name}) aliased previous call"

        out_buf = sleek.empty((len(seqs), mrl_dim), dtype=sleek_dt, device="cuda")
        # Warm once so any lazy kernel compilation settles before measuring 0-alloc delta
        ret_warm = model.encode(seqs, return_device=True, dtype=dt_name, dim=mrl_dim, out=out_buf)
        assert int(ret_warm.data_ptr()) == int(out_buf.data_ptr())
        del ret_warm
        sleek.cuda.synchronize()
        gc.collect()
        sleek.cuda.reset_peak_memory_stats()
        alloc_before = sleek.cuda.memory_allocated()
        ret = model.encode(seqs, return_device=True, dtype=dt_name, dim=mrl_dim, out=out_buf)
        sleek.cuda.synchronize()
        alloc_after = sleek.cuda.memory_allocated()
        peak_after = sleek.cuda.max_memory_allocated()
        assert int(ret.data_ptr()) == int(out_buf.data_ptr())
        assert alloc_after == alloc_before, f"out= path changed live alloc by {alloc_after - alloc_before} B"
        assert peak_after == alloc_before, f"out= path had transient alloc +{peak_after - alloc_before} B"
        got_out = out_buf.cpu().numpy() if dt_name == "float32" else bf16_cuda_to_f32(out_buf)
        assert float(_row_cosines(got_out, mrl_norm).min()) > 0.9999
        del ret, out_buf, t1, t2

    # 4. Batch & token chunking (both tight batch_size=2 and tight max_tokens=16 workspace)
    chunked_bs = model.encode(seqs, batch_size=2)
    ref_full = model.encode(seqs, batch_size=16)
    assert float(_row_cosines(chunked_bs, ref_full).min()) > 0.9999

    tight_ws = EmbeddingWorkspace.allocate(cfg, max_tokens=16, max_seq=32, max_batch=2, device="cuda")
    tight_model = TextEmbeddingModel(cfg, model.weights, tight_ws, graph_buckets=(8, 16), use_graph=True)
    chunked_tok = tight_model.encode(seqs, batch_size=8)
    assert float(_row_cosines(chunked_tok, ref_full).min()) > 0.999

    # 5. Empty [] input on host and device
    empty_np = model.encode([])
    assert isinstance(empty_np, np.ndarray) and empty_np.shape == (0, hidden_size) and empty_np.dtype == np.float32
    empty_dev = model.encode([], dim=mrl_dim, return_device=True, dtype="bfloat16")
    assert isinstance(empty_dev, sleek.Tensor) and empty_dev.is_cuda and tuple(empty_dev.shape) == (0, mrl_dim)
    assert empty_dev.dtype is sleek.bfloat16


@pytest.mark.gpu
def test_tier1_memory_planning_matches_live_gpu_zero_kv_zero_logits():
    """CPU ``sleek.memory.planning`` matches live ``sleek.cuda.memory_allocated()`` with 0 KVCache & 0 logits."""
    cfg_kwargs = dict(
        model_type="qwen3",
        vocab_size=32000,
        hidden_size=512,
        intermediate_size=1536,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=64,
        max_position_embeddings=4096,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        tie_word_embeddings=True,
    )
    max_tokens, max_seq, max_batch = 512, 2048, 32

    # Run CPU-only sleek.memory.planning in a clean child process (CUDA_VISIBLE_DEVICES="")
    plan_script = f"""
import json, sleek
from sleek.models import EmbeddingWorkspace, TransformerConfig, Weights

cfg = TransformerConfig(**{cfg_kwargs!r})
with sleek.memory.planning(sleek.memory.preset("rtx5070ti")) as plan:
    w = Weights.allocate_empty(cfg, device="cuda", include_lm_head=False)
    ws = EmbeddingWorkspace.allocate(
        cfg, max_tokens={max_tokens}, max_seq={max_seq}, max_batch={max_batch}, device="cuda"
    )
    live = plan.live_bytes
    peak = plan.peak_bytes
    req_shapes = [list(r.shape) for r in plan.requests]

assert w.lm_head is None
assert not hasattr(ws, "kv_cache")
assert not hasattr(ws, "logits")
# Confirm no [T, vocab_size] logits tensor or multi-layer KV cache was requested
for sh in req_shapes:
    assert not (len(sh) == 2 and sh[1] == cfg.vocab_size and sh[0] != cfg.vocab_size)

print(json.dumps({{
    "live_bytes": live,
    "peak_bytes": peak,
    "weights_bytes": w.total_bytes,
    "ws_bytes": ws.vram_bytes,
    "ws_plan_bytes": sleek.memory.plan(ws).total_bytes,
}}))
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["SLEEK_DSL_BLOCK"] = "torch"
    proc = subprocess.run(
        [sys.executable, "-c", plan_script],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    planned = json.loads(proc.stdout.strip().splitlines()[-1])

    # Compare against live GPU allocation in this process
    cfg = TransformerConfig(**cfg_kwargs)
    gc.collect()
    sleek.cuda.synchronize()
    before = sleek.cuda.memory_allocated()
    w_live = None
    ws_live = None
    try:
        w_live = Weights.allocate_empty(cfg, device="cuda", include_lm_head=False)
        ws_live = EmbeddingWorkspace.allocate(
            cfg, max_tokens=max_tokens, max_seq=max_seq, max_batch=max_batch, device="cuda"
        )
        sleek.cuda.synchronize()
        after = sleek.cuda.memory_allocated()
        live_delta = after - before
        reported = w_live.total_bytes + ws_live.vram_bytes

        assert w_live.lm_head is None
        assert planned["live_bytes"] == reported
        assert planned["live_bytes"] == live_delta
        assert planned["weights_bytes"] == w_live.total_bytes
        assert planned["ws_bytes"] == ws_live.vram_bytes
        assert "KVCache=0 B, logits=0 B" in ws_live.explain()
    finally:
        del ws_live, w_live
        gc.collect()


# ===========================================================================
# 3. Tier 2.1 CausalLM.prefill(last_token_only=True) & CrossEncoderReranker
# ===========================================================================


@pytest.mark.gpu
def test_tier21_causal_lm_prefill_last_token_only_and_generate(tmp_path: Path):
    """Test ``last_token_only=True`` eager/graph parity, workspace guardrails, and ``generate`` on 1-row ws."""
    ckpt_dir = tmp_path / "synth_lm_last_tok"
    cfg, _, _ = _make_synthetic_causal_ckpt(
        ckpt_dir,
        model_type="qwen3",
        prefix="model.",
        head_dim=64,
        hidden_size=128,
        num_heads=2,
        num_kv_heads=1,
        intermediate_size=256,
        num_layers=2,
        vocab_size=256,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        seed=701,
    )

    # Backbone-only Weights (lm_head=None) must be rejected by CausalLM
    w_no_head = Weights.allocate_empty(cfg, device="cuda", include_lm_head=False)
    with pytest.raises(ValueError, match="lm_head"):
        CausalLM(cfg, w_no_head)
    del w_no_head

    lm = CausalLM.from_pretrained(ckpt_dir, local_files_only=True)
    ws_full = InferenceWorkspace.allocate(cfg, max_seq=64, max_prefill=32, device="cuda", last_token_only=False)
    ws_last = InferenceWorkspace.allocate(cfg, max_seq=64, max_prefill=32, device="cuda", last_token_only=True)
    assert tuple(ws_full.logits.shape) == (32, cfg.vocab_size)
    assert tuple(ws_last.logits.shape) == (1, cfg.vocab_size)

    prompt = [3, 17, 42, 88, 12, 99, 7, 51, 64, 23, 19, 5, 111, 14, 28, 36, 45, 71]
    full_lg = lm.prefill(prompt, ws_full, last_token_only=False, use_graph=False)
    last_eager = lm.prefill(prompt, ws_last, last_token_only=True, use_graph=False)
    last_graph = lm.prefill(prompt, ws_last, last_token_only=True, use_graph=True)
    sleek.cuda.synchronize()

    assert tuple(full_lg.shape) == (len(prompt), cfg.vocab_size)
    assert tuple(last_eager.shape) == (1, cfg.vocab_size)
    assert tuple(last_graph.shape) == (1, cfg.vocab_size)

    full_last_f32 = bf16_cuda_to_f32(full_lg[-1:])
    eager_f32 = bf16_cuda_to_f32(last_eager)
    graph_f32 = bf16_cuda_to_f32(last_graph)

    assert int(np.argmax(eager_f32)) == int(np.argmax(full_last_f32))
    assert int(np.argmax(graph_f32)) == int(np.argmax(full_last_f32))
    assert _cosine_sim(eager_f32, full_last_f32) > 0.999
    assert np.array_equal(_bf16_u16_from_gpu(last_eager), _bf16_u16_from_gpu(last_graph))
    assert int(ws_last.cur_tok.cpu().numpy()[0]) == int(ws_full.cur_tok.cpu().numpy()[0])
    assert int(ws_last.pos_dev.cpu().numpy()[0]) == len(prompt)

    # Guardrail: ws_last rejects last_token_only=False for T > 1, but permits T == 1
    with pytest.raises(ValueError, match="logits"):
        lm.prefill(prompt, ws_last, last_token_only=False, use_graph=False)
    with pytest.raises(ValueError, match="logits"):
        lm.prefill(prompt, ws_last, last_token_only=False, use_graph=True)
    single_lg = lm.prefill([prompt[0]], ws_last, last_token_only=False, use_graph=False)
    assert tuple(single_lg.shape) == (1, cfg.vocab_size)

    # generate() works seamlessly with 1-row ws_last and matches ws_full exactly
    gen_full = lm.generate(prompt, ws_full, max_new_tokens=8, do_sample=False, stop_on_eos=False)
    gen_last = lm.generate(prompt, ws_last, max_new_tokens=8, do_sample=False, stop_on_eos=False)
    assert len(gen_last) == 8
    assert gen_last == gen_full


@pytest.mark.gpu
@pytest.mark.parametrize("tie_word_embeddings", [True, False])
def test_tier21_cross_encoder_reranker_synthetic_tied_and_untied(tmp_path: Path, tie_word_embeddings: bool):
    """Test ``CrossEncoderReranker`` on tied & untied checkpoints vs ``CausalLM.prefill(last_token_only=True)``."""
    ckpt_dir = tmp_path / f"synth_reranker_tie_{int(tie_word_embeddings)}"
    cfg, w_u16, tok_pair = _make_synthetic_causal_ckpt(
        ckpt_dir,
        model_type="qwen3",
        prefix="model.",
        head_dim=64,
        hidden_size=128,
        num_heads=2,
        num_kv_heads=1,
        intermediate_size=256,
        num_layers=2,
        vocab_size=272,
        max_position_embeddings=512,
        tie_word_embeddings=tie_word_embeddings,
        include_lm_head_file=not tie_word_embeddings,
        seed=800 + int(tie_word_embeddings),
        with_tokenizer=True,
    )
    assert tok_pair is not None
    expected_no_id, expected_yes_id = tok_pair

    # Verify load_lm_head_rows extracts exact [no, yes] rows directly
    head_rows = load_lm_head_rows(ckpt_dir, cfg, [expected_no_id, expected_yes_id], device="cuda")
    expected_src = w_u16["model.embed_tokens.weight"] if tie_word_embeddings else w_u16["lm_head.weight"]
    assert np.array_equal(
        _bf16_u16_from_gpu(head_rows),
        expected_src[[expected_no_id, expected_yes_id]],
    )

    reranker = CrossEncoderReranker.from_pretrained(
        ckpt_dir,
        local_files_only=True,
        max_tokens=1024,
        max_seq=512,
        max_batch=16,
        graph_buckets=(32, 64, 128, 256),
        use_graph=True,
        system_prompt="Judge yes or no.",
    )
    assert reranker.no_token_id == expected_no_id
    assert reranker.yes_token_id == expected_yes_id
    assert reranker.backbone.weights.lm_head is None
    assert tuple(reranker.head_rows.shape) == (2, cfg.hidden_size)

    query = "capital of France"
    docs = [
        "Paris is the capital of France.",
        "Bananas are yellow tropical fruit.",
        "The Eiffel Tower stands in Paris, France.",
    ]
    pairs = [(query, d) for d in docs]

    # Compare CrossEncoderReranker against CausalLM.prefill(..., last_token_only=True)
    lm = CausalLM.from_pretrained(ckpt_dir, local_files_only=True)
    ws_lm = InferenceWorkspace.allocate(cfg, max_seq=512, max_prefill=512, device="cuda", last_token_only=True)
    ref_probs = []
    for doc in docs:
        tids = reranker.tokenize_pair(query, doc)
        lg = lm.prefill(tids, ws_lm, last_token_only=True, use_graph=False)
        sleek.cuda.synchronize()
        lg_f32 = bf16_cuda_to_f32(lg)[0]
        diff = float(lg_f32[expected_yes_id]) - float(lg_f32[expected_no_id])
        ref_probs.append(1.0 / (1.0 + math.exp(-diff)))
    ref_probs_arr = np.asarray(ref_probs, dtype=np.float32)

    # B>1 varlen vs B=1 graph vs CausalLM reference
    scores_varlen = reranker.score(query, docs, use_graph=False)
    scores_pairs = reranker.score_pairs(pairs, use_graph=False)
    scores_b1_graph = np.array(
        [float(reranker.score_pairs([p], use_graph=True)[0]) for p in pairs],
        dtype=np.float32,
    )
    logits_varlen = reranker.score(query, docs, return_logits=True, use_graph=False)

    assert scores_varlen.shape == (len(docs),) and scores_varlen.dtype == np.float32
    np.testing.assert_allclose(scores_varlen, scores_pairs, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(scores_varlen, ref_probs_arr, atol=1e-2)
    np.testing.assert_allclose(scores_b1_graph, ref_probs_arr, atol=1e-2)
    np.testing.assert_allclose(scores_b1_graph, scores_varlen, atol=5e-3)
    np.testing.assert_allclose(1.0 / (1.0 + np.exp(-logits_varlen.astype(np.float64))), scores_varlen, atol=1e-5)

    # rerank(top_k=...) ordering & edge cases
    ranked_all = reranker.rerank(query, docs)
    ranked_top2 = reranker.rerank(query, docs, top_k=2)
    assert len(ranked_all) == len(docs)
    assert ranked_top2 == ranked_all[:2]
    assert [sc for _, sc in ranked_all] == sorted((sc for _, sc in ranked_all), reverse=True)
    assert reranker.rerank(query, docs, top_k=0) == []
    assert reranker.rerank(query, []) == []
    assert reranker.score(query, []).shape == (0,)


# ===========================================================================
# 4. Tier 2.2 BidirectionalEncoder / TextEmbeddingModel on Synthetic BERT
# ===========================================================================


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("head_dim", "num_heads", "prefix"),
    [
        (32, 4, ""),
        (64, 4, "bert."),
    ],
)
def test_tier22_bidirectional_bert_synthetic_oracle_bucket_reuse_and_pairs(
    tmp_path: Path,
    head_dim: int,
    num_heads: int,
    prefix: str,
):
    """Test synthetic ``bert`` (D=32 portable varlen & D=64 TC doc_mask), bucket pad isolation, pairs & device out."""
    hidden_size = head_dim * num_heads
    ckpt_dir = tmp_path / f"synth_bert_d{head_dim}"
    cfg, w_u16 = _make_synthetic_bert_ckpt(
        ckpt_dir,
        prefix=prefix,
        hidden_size=hidden_size,
        num_heads=num_heads,
        intermediate_size=hidden_size * 2,
        num_layers=2,
        vocab_size=256,
        max_position_embeddings=128,
        include_ignored_keys=True,
        seed=900 + head_dim,
    )

    weights = EncoderWeights.from_safetensors(cfg, ckpt_dir, device="cuda")
    ws = EncoderWorkspace.allocate(cfg, max_tokens=128, max_seq=128, max_batch=16, device="cuda")
    assert (ws.doc_block_mask is not None) == (head_dim in (64, 128))
    enc = BidirectionalEncoder(cfg, weights, ws, graph_buckets=(8, 16, 32, 64), use_graph=True)

    # Batch with total_T = 23 (>= 16 so D=64 executes TC AttentionVariant(causal=False, doc_mask=True))
    seqs = [
        [101, 15, 28, 44, 102],
        [101, 7, 19, 31, 52, 63, 74, 85, 96, 11, 22, 102],
        [101, 9, 48, 72, 81, 102],
    ]
    h_oracles = [_ref_bert_encoder_hidden(cfg, w_u16, s, prefix=prefix) for s in seqs]

    for pooling in ("cls", "mean", "last_token"):
        oracle = np.vstack(
            [
                _ref_pool_slice_l2norm(
                    h_o, np.array([0, len(s)], dtype=np.int32), pool_mode=pooling, normalize=True, out_dim=hidden_size
                )
                for h_o, s in zip(h_oracles, seqs, strict=True)
            ]
        )
        varlen = enc.encode_token_ids(seqs, pooling=pooling, use_graph=True)
        b1_graph = np.vstack([enc.encode_token_ids([s], pooling=pooling, use_graph=True) for s in seqs])
        b1_eager = np.vstack([enc.encode_token_ids([s], pooling=pooling, use_graph=False) for s in seqs])
        assert float(_row_cosines(varlen, oracle).min()) > 0.999
        assert float(_row_cosines(b1_graph, oracle).min()) > 0.999
        assert float(_row_cosines(b1_eager, oracle).min()) > 0.999
        assert float(_row_cosines(varlen, b1_graph).min()) > 0.999

    # B=1 bucket reuse zero pad leakage: long seq (T=15) then short seq (T=4) in the SAME bucket (16)
    long_seq = [101, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 102]
    short_seq = [101, 5, 19, 102]
    alt_long_seq = [101, 199, 198, 197, 196, 195, 194, 193, 192, 191, 190, 189, 188, 187, 102]

    _ = enc.encode_token_ids([long_seq], pooling="mean", use_graph=True)
    short_after_long = enc.encode_token_ids([short_seq], pooling="mean", use_graph=True)
    _ = enc.encode_token_ids([alt_long_seq], pooling="mean", use_graph=True)
    short_after_alt = enc.encode_token_ids([short_seq], pooling="mean", use_graph=True)
    short_eager = enc.encode_token_ids([short_seq], pooling="mean", use_graph=False)

    np.testing.assert_allclose(short_after_long, short_after_alt, rtol=0.0, atol=0.0)
    assert _cosine_sim(short_after_long, short_eager) > 0.9999

    # token_type_seqs pair encoding matches float64 oracle and differs from all-zero segment IDs
    pair_seqs = [
        [101, 14, 29, 102, 55, 66, 77, 102],
        [101, 33, 44, 55, 102, 88, 99, 110, 121, 102],
    ]
    pair_types = [
        [0, 0, 0, 0, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
    ]
    pair_oracles = [
        _ref_pool_slice_l2norm(
            _ref_bert_encoder_hidden(cfg, w_u16, s, prefix=prefix, token_type_ids=tt),
            np.array([0, len(s)], dtype=np.int32),
            pool_mode="cls",
            normalize=True,
            out_dim=hidden_size,
        )
        for s, tt in zip(pair_seqs, pair_types, strict=True)
    ]
    pair_ref = np.vstack(pair_oracles)
    pair_varlen = enc.encode_token_ids(pair_seqs, pooling="cls", token_type_seqs=pair_types)
    pair_b1_graph = np.vstack(
        [
            enc.encode_token_ids([s], pooling="cls", token_type_seqs=[tt], use_graph=True)
            for s, tt in zip(pair_seqs, pair_types, strict=True)
        ]
    )
    pair_no_type = enc.encode_token_ids(pair_seqs, pooling="cls")
    assert float(_row_cosines(pair_varlen, pair_ref).min()) > 0.999
    assert float(_row_cosines(pair_b1_graph, pair_ref).min()) > 0.999
    assert float(_row_cosines(pair_varlen, pair_no_type).max()) < 0.999

    # TextEmbeddingModel auto-delegation & return_device=True non-aliasing + zero-alloc out= (f32 & bf16)
    model = TextEmbeddingModel.from_pretrained(ckpt_dir, load_tokenizer=False, max_tokens=128, max_batch=16)
    assert model.is_encoder and model.default_pooling == "cls"
    ref_cls = model.encode(seqs, pooling="cls")
    for dt_name, sleek_dt in (("float32", sleek.float32), ("bfloat16", sleek.bfloat16)):
        d1 = model.encode([seqs[0]], return_device=True, dtype=dt_name)
        assert isinstance(d1, sleek.Tensor) and d1.is_cuda and d1.dtype is sleek_dt
        snap1 = d1.cpu().numpy().copy() if dt_name == "float32" else bf16_cuda_to_f32(d1).copy()
        d2 = model.encode([seqs[1]], return_device=True, dtype=dt_name)
        assert int(d1.data_ptr()) != int(d2.data_ptr())
        snap1_after = d1.cpu().numpy() if dt_name == "float32" else bf16_cuda_to_f32(d1)
        assert np.array_equal(snap1, snap1_after)

        out_buf = sleek.empty((len(seqs), hidden_size), dtype=sleek_dt, device="cuda")
        ret_warm = model.encode(seqs, return_device=True, dtype=dt_name, out=out_buf)
        assert int(ret_warm.data_ptr()) == int(out_buf.data_ptr())
        del ret_warm
        sleek.cuda.synchronize()
        gc.collect()
        sleek.cuda.reset_peak_memory_stats()
        alloc_before = sleek.cuda.memory_allocated()
        ret = model.encode(seqs, return_device=True, dtype=dt_name, out=out_buf)
        sleek.cuda.synchronize()
        assert int(ret.data_ptr()) == int(out_buf.data_ptr())
        assert sleek.cuda.memory_allocated() == alloc_before
        assert sleek.cuda.max_memory_allocated() == alloc_before
        got_out = out_buf.cpu().numpy() if dt_name == "float32" else bf16_cuda_to_f32(out_buf)
        assert float(_row_cosines(got_out, ref_cls).min()) > 0.9999
        del ret, out_buf, d1, d2


# ===========================================================================
# 5. Cached Real-Checkpoint GPU Tests (Skip Cleanly When Not Cached)
# ===========================================================================

_HAS_QWEN3_EMB = _is_hf_snapshot_cached("Qwen/Qwen3-Embedding-0.6B")
_HAS_QWEN3_RERANK = _is_hf_snapshot_cached("Qwen/Qwen3-Reranker-0.6B")
_HAS_BGE_SMALL = _is_hf_snapshot_cached("BAAI/bge-small-en-v1.5")


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_QWEN3_EMB, reason="Qwen/Qwen3-Embedding-0.6B snapshot not cached under HF_HOME")
def test_real_qwen3_embedding_06b_parity_mrl_vram_and_latency():
    """Live RTX Blackwell test on ``Qwen/Qwen3-Embedding-0.6B``: parity, MRL, instructions, VRAM, latency."""
    gc.collect()
    sleek.cuda.synchronize()
    alloc_before = sleek.cuda.memory_allocated()
    model = None
    try:
        model = TextEmbeddingModel.from_pretrained(
            "Qwen/Qwen3-Embedding-0.6B",
            local_files_only=True,
            max_tokens=2048,
            max_seq=8192,
            max_batch=64,
            use_graph=True,
        )
        sleek.cuda.synchronize()
        alloc_delta = sleek.cuda.memory_allocated() - alloc_before
        assert not model.is_encoder
        assert model.default_pooling == "last_token"
        assert model.weights.lm_head is None

        vram_limit = int(1.35 * (1 << 30))
        assert model.vram_bytes < vram_limit, f"vram_bytes={model.vram_bytes / (1 << 30):.3f} GiB >= 1.35 GiB"
        assert alloc_delta < vram_limit, f"live alloc_delta={alloc_delta / (1 << 30):.3f} GiB >= 1.35 GiB"

        task = "Given a web search query, retrieve relevant passages that answer the query"
        query = "What is the capital of France?"
        relevant = "Paris is the capital and most populous city of France."
        irrelevant = "Photosynthesis converts sunlight into chemical energy inside plant chloroplasts."
        texts = [query, relevant, irrelevant]

        # B=1 graph == B=1 eager == B>1 varlen (cos > 0.999)
        b1_graph = np.vstack([model.encode(t, use_graph=True) for t in texts])
        b1_eager = np.vstack([model.encode(t, use_graph=False) for t in texts])
        varlen = model.encode(texts, use_graph=True)
        assert float(_row_cosines(b1_graph, b1_eager).min()) > 0.999
        assert float(_row_cosines(b1_graph, varlen).min()) > 0.999
        assert float(_row_cosines(b1_eager, varlen).min()) > 0.999

        # Matryoshka 256 / 512 / 1024 (slice strictly before L2 norm)
        raw_full = model.encode(texts, normalize=False)
        for mrl_dim in (256, 512, 1024):
            embs = model.encode(texts, dim=mrl_dim, normalize=True)
            assert embs.shape == (len(texts), mrl_dim)
            for idx in range(len(texts)):
                assert abs(float(np.linalg.norm(embs[idx].astype(np.float64))) - 1.0) < 1e-4
                ref_slice = raw_full[idx, :mrl_dim].astype(np.float64)
                ref_slice /= np.linalg.norm(ref_slice)
                assert _cosine_sim(embs[idx], ref_slice) > 0.9999

        # Instruction formatting + semantic separation
        q_inst = model.encode(query, instruction=task)[0]
        q_plain = model.encode(query)[0]
        assert _cosine_sim(q_inst, q_plain) < 0.999, "instruction formatting had no effect"
        doc_embs = model.encode([relevant, irrelevant])
        cos_rel = _cosine_sim(q_inst, doc_embs[0])
        cos_irrel = _cosine_sim(q_inst, doc_embs[1])
        assert cos_rel > cos_irrel + 0.15, f"weak separation: rel={cos_rel:.4f}, irrel={cos_irrel:.4f}"

        # B=1 CUDAGraph short-query median latency (< 2.5 ms soft guard)
        for _ in range(5):
            model.encode(query, use_graph=True)
        sleek.cuda.synchronize()
        samples_ms: list[float] = []
        for _ in range(25):
            t0 = time.perf_counter()
            model.encode(query, use_graph=True)
            samples_ms.append((time.perf_counter() - t0) * 1000.0)
        median_ms = float(np.median(samples_ms))
        print(
            f"[METRIC] Qwen3-Embedding-0.6B: vram={model.vram_bytes / (1 << 20):.2f} MiB, "
            f"cos_rel={cos_rel:.4f}, cos_irrel={cos_irrel:.4f}, b1_graph_median={median_ms:.3f} ms"
        )
        assert median_ms < 2.5, f"Qwen3-Embedding-0.6B B=1 graph median {median_ms:.3f} ms >= 2.5 ms"
    finally:
        del model
        gc.collect()


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_QWEN3_RERANK, reason="Qwen/Qwen3-Reranker-0.6B snapshot not cached under HF_HOME")
def test_real_qwen3_reranker_06b_parity_and_ranking():
    """Live RTX Blackwell test on ``Qwen/Qwen3-Reranker-0.6B`` vs ``CausalLM.prefill(last_token_only=True)``."""
    query = "What is the capital of France?"
    docs = [
        "Bananas are elongated, edible fruits produced by large herbaceous flowering plants.",
        "Paris is the capital and largest city of France, situated on the Seine River.",
        "The Pacific Ocean is the largest and deepest of Earth's oceanic divisions.",
    ]

    gc.collect()
    sleek.cuda.synchronize()
    reranker = None
    try:
        reranker = CrossEncoderReranker.from_pretrained(
            "Qwen/Qwen3-Reranker-0.6B",
            local_files_only=True,
            max_tokens=2048,
            max_seq=2048,
            max_batch=16,
            use_graph=True,
        )
        assert reranker.backbone.weights.lm_head is None
        scores_varlen = reranker.score(query, docs, use_graph=False)
        scores_b1 = np.array(
            [float(reranker.score_pairs([(query, d)], use_graph=True)[0]) for d in docs],
            dtype=np.float32,
        )
        ranked = reranker.rerank(query, docs)
        ranked_top2 = reranker.rerank(query, docs, top_k=2)
        yes_id, no_id = reranker.yes_token_id, reranker.no_token_id
        tokenized = [reranker.tokenize_pair(query, d) for d in docs]
    finally:
        del reranker
        gc.collect()

    # Run CausalLM.prefill(..., last_token_only=True) sequentially to keep peak VRAM small
    lm = None
    ws = None
    try:
        lm = CausalLM.from_pretrained("Qwen/Qwen3-Reranker-0.6B", local_files_only=True)
        ws = InferenceWorkspace.allocate(lm.cfg, max_seq=256, max_prefill=256, device="cuda", last_token_only=True)
        lm_probs = []
        for tids in tokenized:
            lg = lm.prefill(tids, ws, last_token_only=True, use_graph=False)
            sleek.cuda.synchronize()
            lg_f32 = bf16_cuda_to_f32(lg)[0]
            lm_probs.append(1.0 / (1.0 + math.exp(-(float(lg_f32[yes_id]) - float(lg_f32[no_id])))))
        lm_probs_arr = np.asarray(lm_probs, dtype=np.float32)
    finally:
        del ws, lm
        gc.collect()

    max_diff = float(np.max(np.abs(scores_varlen - lm_probs_arr)))
    print(
        f"[METRIC] Qwen3-Reranker-0.6B: relevant={scores_varlen[1]:.4f}, "
        f"irrel0={scores_varlen[0]:.4f}, irrel2={scores_varlen[2]:.4f}, max_abs_vs_causallm={max_diff:.5f}"
    )
    assert max_diff < 1e-2, f"CrossEncoderReranker vs CausalLM max diff {max_diff:.5f} >= 1e-2"
    assert float(np.max(np.abs(scores_b1 - lm_probs_arr))) < 1e-2
    assert float(scores_varlen[1]) > 0.8, f"relevant prob {scores_varlen[1]:.4f} <= 0.8"
    assert float(scores_varlen[0]) < 0.2 and float(scores_varlen[2]) < 0.2
    assert ranked[0][0] == 1
    assert ranked_top2 == ranked[:2]


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_BGE_SMALL, reason="BAAI/bge-small-en-v1.5 snapshot not cached under HF_HOME")
def test_real_bge_small_en_v15_autodetect_vram_parity_and_latency():
    """Live RTX Blackwell test on ``BAAI/bge-small-en-v1.5``: bert/cls auto-detect, VRAM, parity, latency."""
    gc.collect()
    sleek.cuda.synchronize()
    alloc_before = sleek.cuda.memory_allocated()
    model = None
    try:
        model = TextEmbeddingModel.from_pretrained("BAAI/bge-small-en-v1.5", local_files_only=True)
        sleek.cuda.synchronize()
        alloc_delta = sleek.cuda.memory_allocated() - alloc_before

        assert model.is_encoder is True
        assert model.config.model_type == "bert"
        assert model.default_pooling == "cls"

        vram_limit = 150 * (1 << 20)
        assert model.vram_bytes < vram_limit, f"vram_bytes={model.vram_bytes / (1 << 20):.2f} MiB >= 150 MiB"
        assert alloc_delta < vram_limit, f"live alloc_delta={alloc_delta / (1 << 20):.2f} MiB >= 150 MiB"

        query = "What is the capital of France?"
        relevant = "Paris is the capital and most populous city of France."
        irrelevant = "Mitochondria generate most of the cell's supply of adenosine triphosphate."
        texts = [query, relevant, irrelevant]

        b1_graph = np.vstack([model.encode(t, use_graph=True) for t in texts])
        varlen = model.encode(texts, use_graph=True)
        min_cos = float(_row_cosines(b1_graph, varlen).min())
        assert min_cos > 0.9999, f"B=1 graph vs B>1 varlen min_cos={min_cos:.6f}"

        q_emb = model.encode(query, instruction="Represent this sentence for searching relevant passages: ")[0]
        doc_embs = model.encode([relevant, irrelevant])
        cos_rel = _cosine_sim(q_emb, doc_embs[0])
        cos_irrel = _cosine_sim(q_emb, doc_embs[1])
        assert cos_rel > cos_irrel + 0.15, f"weak separation: rel={cos_rel:.4f}, irrel={cos_irrel:.4f}"

        # B=1 CUDAGraph median latency (< 1.5 ms soft guard)
        for _ in range(5):
            model.encode(query, use_graph=True)
        sleek.cuda.synchronize()
        samples_ms: list[float] = []
        for _ in range(30):
            t0 = time.perf_counter()
            model.encode(query, use_graph=True)
            samples_ms.append((time.perf_counter() - t0) * 1000.0)
        median_ms = float(np.median(samples_ms))
        print(
            f"[METRIC] bge-small-en-v1.5: vram={model.vram_bytes / (1 << 20):.2f} MiB, "
            f"min_cos={min_cos:.6f}, cos_rel={cos_rel:.4f}, cos_irrel={cos_irrel:.4f}, "
            f"b1_graph_median={median_ms:.3f} ms"
        )
        assert median_ms < 1.5, f"bge-small-en-v1.5 B=1 graph median {median_ms:.3f} ms >= 1.5 ms"
    finally:
        del model
        gc.collect()


# ===========================================================================
# 6. Offline AOT Subprocess Test (SLEEK_AOT_OFFLINE=1 + SLEEK_DSL_BLOCK=torch)
# ===========================================================================


@pytest.mark.gpu
def test_offline_aot_embedding_kernels_no_cutlass_or_torch():
    """Verify embedding kernels execute cleanly with ``SLEEK_AOT_OFFLINE=1`` & ``SLEEK_DSL_BLOCK=torch`` (0 cutlass/torch)."""
    # Ensure AOT artifacts for the active target are populated in cache before strict offline execution
    qkv_warm = to_gpu_bf16(np.ones((4, 8 * 64), dtype=np.float32) * 0.2)
    q_w = sleek.empty((4, 4, 64), dtype=sleek.bfloat16, device="cuda")
    k_w = sleek.empty((4, 2, 64), dtype=sleek.bfloat16, device="cuda")
    v_w = sleek.empty((4, 2, 64), dtype=sleek.bfloat16, device="cuda")
    pos_w = _gpu_i32([0, 1, 2, 3])
    cs_w = build_rope_cos_sin(16, 64, 10000.0, device="cuda")
    qkv_qknorm_rope_varlen_bf16(qkv_warm, q_w, k_w, v_w, positions=pos_w, cos_sin=cs_w)
    swiglu_packed_bf16(to_gpu_bf16(np.ones((4, 128), dtype=np.float32) * 0.2))
    cu_w = _gpu_i32([0, 2, 4])
    pool_slice_l2norm_f32(to_gpu_bf16(np.ones((4, 64), dtype=np.float32) * 0.5), cu_w)
    pool_slice_l2norm_bf16(to_gpu_bf16(np.ones((4, 64), dtype=np.float32) * 0.5), cu_w)
    varlen_gqa_attn_bf16(q_w, k_w, v_w, cu_w, causal=True)
    emb_w = to_gpu_bf16(np.ones((16, 64), dtype=np.float32) * 0.2)
    ln_w = to_gpu_bf16(np.ones((64,), dtype=np.float32))
    ln_b = to_gpu_bf16(np.zeros((64,), dtype=np.float32))
    encoder_embed_layernorm_bf16(pos_w, pos_w, None, emb_w, emb_w, emb_w, ln_w, ln_b)
    x_w = to_gpu_bf16(np.ones((4, 64), dtype=np.float32) * 0.3)
    res_add_bias_layernorm_bf16(x_w, x_w, ln_b, ln_w, ln_b)
    bias_gelu_bf16(x_w, ln_b)
    sleek.cuda.synchronize()

    offline_script = """
import sys
import numpy as np
import sleek
from sleek._dtype import f32_to_bf16_u16
from sleek.models import build_rope_cos_sin
from sleek.models._dsl_ops import bias_gelu_bf16, res_add_bias_layernorm_bf16
from sleek.models._embed_cute import (
    encoder_embed_layernorm_bf16,
    pool_slice_l2norm_bf16,
    pool_slice_l2norm_f32,
    qkv_qknorm_rope_varlen_bf16,
    swiglu_packed_bf16,
    varlen_gqa_attn_bf16,
)

def bf16(arr):
    u16 = f32_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32))
    return sleek.from_numpy(u16).to("cuda").view(sleek.bfloat16).view(*arr.shape)

rng = np.random.default_rng(1234)
qkv = bf16(rng.standard_normal((6, 8 * 64)) * 0.3)
q = sleek.empty((6, 4, 64), dtype=sleek.bfloat16, device="cuda")
k = sleek.empty((6, 2, 64), dtype=sleek.bfloat16, device="cuda")
v = sleek.empty((6, 2, 64), dtype=sleek.bfloat16, device="cuda")
pos = sleek.from_numpy(np.array([0, 1, 2, 0, 1, 2], dtype=np.int32)).to("cuda")
cu = sleek.from_numpy(np.array([0, 3, 6], dtype=np.int32)).to("cuda")
cs = build_rope_cos_sin(16, 64, 10000.0, device="cuda")

qkv_qknorm_rope_varlen_bf16(qkv, q, k, v, positions=pos, cos_sin=cs)
attn = varlen_gqa_attn_bf16(q, k, v, cu, causal=True)
sw = swiglu_packed_bf16(bf16(rng.standard_normal((6, 256)) * 0.4))
pf32 = pool_slice_l2norm_f32(attn.view((6, 256)), cu, pool_mode="last_token", out_dim=128)
pbf16 = pool_slice_l2norm_bf16(attn.view((6, 256)), cu, pool_mode="mean", out_dim=128)

w_emb = bf16(rng.standard_normal((32, 64)) * 0.3)
p_emb = bf16(rng.standard_normal((16, 64)) * 0.2)
t_emb = bf16(rng.standard_normal((2, 64)) * 0.2)
ln_w = bf16(np.ones((64,), dtype=np.float32))
ln_b = bf16(np.zeros((64,), dtype=np.float32))
enc_h = encoder_embed_layernorm_bf16(pos, pos, None, w_emb, p_emb, t_emb, ln_w, ln_b)
enc_ln = res_add_bias_layernorm_bf16(enc_h, enc_h, ln_b, ln_w, ln_b)
enc_g = bias_gelu_bf16(enc_ln, ln_b)
sleek.cuda.synchronize()

out_np = pf32.cpu().numpy()
assert out_np.shape == (2, 128) and np.all(np.isfinite(out_np))
assert abs(float(np.linalg.norm(out_np[0])) - 1.0) < 1e-4
assert tuple(pbf16.shape) == (2, 128) and tuple(sw.shape) == (6, 128) and tuple(enc_g.shape) == (6, 64)

bad = [m for m in sys.modules if m == "cutlass" or m.startswith("cutlass.") or m == "torch" or m.startswith("torch.")]
assert not bad, f"forbidden modules loaded under SLEEK_AOT_OFFLINE=1: {bad}"
print("OFFLINE_AOT_OK")
"""
    env = dict(os.environ)
    env["SLEEK_AOT_OFFLINE"] = "1"
    env["SLEEK_DSL_BLOCK"] = "torch"
    proc = subprocess.run(
        [sys.executable, "-c", offline_script],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Offline AOT subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "OFFLINE_AOT_OK" in proc.stdout


# ===========================================================================
# 7. Pass v1 Adversarial Regression Tests (#304, #306, #308)
# ===========================================================================


@pytest.mark.gpu
def test_regression_swiglu_neginf_nan_and_aliasing_guards():
    """Regression (#304): ``swiglu_packed_bf16`` ``gate=-inf -> 0.0`` (vector & odd tail, NaN preserved) + aliasing guards."""
    # 1. swiglu_packed_bf16: gate=-inf -> exact 0.0 (both aligned v4.b32 and odd scalar tail), NaN preserved
    for inter in (32, 13, 5):
        gate = np.full((2, inter), 0.75, dtype=np.float32)
        up = np.full((2, inter), 1.5, dtype=np.float32)
        # Put -inf in both vectorized lane (col 0) and tail lane (col -1)
        gate[0, 0] = -np.inf
        up[0, 0] = 2.0
        gate[0, -1] = -np.inf
        up[0, -1] = -3.0
        # Preserve +inf and NaN propagation
        gate[1, 0] = np.inf
        up[1, 0] = 2.0
        gate[1, 1] = np.nan
        up[1, 1] = 1.0
        gate[1, 2] = 1.0
        up[1, 2] = np.nan

        gu_np = np.concatenate([gate, up], axis=1)
        gu_g = to_gpu_bf16(gu_np)
        out_g = swiglu_packed_bf16(gu_g)
        sleek.cuda.synchronize()
        got = bf16_cuda_to_f32(out_g)

        assert np.isfinite(got[0, 0]) and got[0, 0] == 0.0, f"inter={inter}: SiLU(-inf) vec lane gave {got[0, 0]}"
        assert np.isfinite(got[0, -1]) and got[0, -1] == 0.0, f"inter={inter}: SiLU(-inf) tail lane gave {got[0, -1]}"
        assert np.isposinf(got[1, 0]), f"inter={inter}: SiLU(+inf)*2 gave {got[1, 0]}"
        assert np.isnan(got[1, 1]), f"inter={inter}: NaN gate was not propagated"
        assert np.isnan(got[1, 2]), f"inter={inter}: NaN up was not propagated"
        # Normal finite entries remain accurate
        expected_finite = (0.75 / (1.0 + math.exp(-0.75))) * 1.5
        assert abs(float(got[0, 1]) - expected_finite) < 2e-2

    # 2. Complete aliasing guards across _embed_cute & _dsl_ops
    slab = sleek.empty((4096,), dtype=sleek.bfloat16, device="cuda")

    # swiglu_packed_bf16: out overlapping gate_up
    gu = slab[: 4 * 32].view((4, 32))
    with pytest.raises(ValueError, match="overlap"):
        swiglu_packed_bf16(gu, out=slab[: 4 * 16].view((4, 16)))

    # qkv_qknorm_rope_varlen_bf16: out overlapping qkv, bias, q/k_norm_w, positions, cos_sin, and sibling outputs
    T, hq, hkv, hd = 2, 2, 1, 32
    qkv_cols = (hq + 2 * hkv) * hd
    qkv = sleek.empty((T, qkv_cols), dtype=sleek.bfloat16, device="cuda")
    q_o = sleek.empty((T, hq, hd), dtype=sleek.bfloat16, device="cuda")
    k_o = sleek.empty((T, hkv, hd), dtype=sleek.bfloat16, device="cuda")
    v_o = sleek.empty((T, hkv, hd), dtype=sleek.bfloat16, device="cuda")
    bias = slab[:qkv_cols]
    qnw = slab[qkv_cols : qkv_cols + hd]
    knw = slab[qkv_cols + hd : qkv_cols + 2 * hd]
    pos_slab = sleek.zeros((64,), dtype=sleek.int32, device="cuda")
    pos = pos_slab[:T]
    cs_slab = sleek.zeros((8, hd), dtype=sleek.float32, device="cuda")

    with pytest.raises(ValueError, match="overlap"):
        qkv_qknorm_rope_varlen_bf16(qkv, qkv.view((-1,))[: T * hq * hd].view((T, hq, hd)), k_o, v_o, apply_rope=0)
    with pytest.raises(ValueError, match="overlap"):
        qkv_qknorm_rope_varlen_bf16(qkv, q_o, k_o, k_o, apply_rope=0)
    with pytest.raises(ValueError, match="overlap"):
        qkv_qknorm_rope_varlen_bf16(
            qkv, slab[: T * hq * hd].view((T, hq, hd)), k_o, v_o, qkv_bias=bias, apply_rope=0
        )
    with pytest.raises(ValueError, match="overlap"):
        qkv_qknorm_rope_varlen_bf16(
            qkv,
            q_o,
            slab[qkv_cols : qkv_cols + T * hkv * hd].view((T, hkv, hd)),
            v_o,
            q_norm_w=qnw,
            k_norm_w=knw,
            qk_norm_mode=1,
            apply_rope=0,
        )
    with pytest.raises(ValueError, match="overlap"):
        qkv_qknorm_rope_varlen_bf16(
            qkv,
            q_o,
            pos_slab.view(sleek.bfloat16)[: T * hkv * hd].view((T, hkv, hd)),
            v_o,
            positions=pos,
            cos_sin=cs_slab,
            apply_rope=1,
        )
    with pytest.raises(ValueError, match="overlap"):
        qkv_qknorm_rope_varlen_bf16(
            qkv,
            q_o,
            k_o,
            cs_slab.view(sleek.bfloat16).view((-1,))[: T * hkv * hd].view((T, hkv, hd)),
            positions=pos,
            cos_sin=cs_slab,
            apply_rope=1,
        )

    # pool_slice_l2norm: out overlapping hidden or cu_seqlens
    hid = slab[: 4 * 64].view((4, 64))
    cu_slab = sleek.zeros((128,), dtype=sleek.int32, device="cuda")
    cu = cu_slab[:3]
    with pytest.raises(ValueError, match="overlap"):
        pool_slice_l2norm_bf16(hid, cu, out=slab[: 2 * 64].view((2, 64)))
    with pytest.raises(ValueError, match="overlap"):
        pool_slice_l2norm_f32(hid, cu, out=cu_slab.view(sleek.float32)[: 2 * 64].view((2, 64)))

    # varlen_gqa_attn_bf16: out overlapping q/k/v/cu_seqlens
    qa = sleek.empty((4, 2, 32), dtype=sleek.bfloat16, device="cuda")
    ka = sleek.empty((4, 2, 32), dtype=sleek.bfloat16, device="cuda")
    va = sleek.empty((4, 2, 32), dtype=sleek.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="overlap"):
        varlen_gqa_attn_bf16(qa, ka, va, cu, out=qa)
    with pytest.raises(ValueError, match="overlap"):
        varlen_gqa_attn_bf16(qa, ka, va, cu, out=ka)

    # encoder_embed_layernorm_bf16: out overlapping word_emb, pos_emb, type_emb, ln_w, ln_b, token_ids
    M_e, D_e = 2, 32
    w_emb = slab[: 8 * D_e].view((8, D_e))
    p_emb = slab[8 * D_e : 16 * D_e].view((8, D_e))
    t_emb = slab[16 * D_e : 18 * D_e].view((2, D_e))
    ln_w = slab[18 * D_e : 19 * D_e]
    ln_b = slab[19 * D_e : 20 * D_e]
    tids_e = pos_slab[:M_e]
    for bad_out in (
        w_emb[:M_e],
        p_emb[:M_e],
        t_emb[:M_e],
        slab[18 * D_e : 20 * D_e].view((M_e, D_e)),
        pos_slab.view(sleek.bfloat16)[: M_e * D_e].view((M_e, D_e)),
    ):
        with pytest.raises(ValueError, match="overlap"):
            encoder_embed_layernorm_bf16(tids_e, tids_e, tids_e, w_emb, p_emb, t_emb, ln_w, ln_b, out=bad_out)

    # _dsl_ops: res_add_bias_layernorm_bf16 & bias_gelu_bf16 reject broadcast overlap and partial overlap
    x_buf = slab[: 8 * 32].view((8, 32))
    res_buf = slab[10 * 32 : 18 * 32].view((8, 32))
    x_partial = slab[1 * 32 : 9 * 32].view((8, 32))
    res_partial = slab[11 * 32 : 19 * 32].view((8, 32))
    b_vec = slab[20 * 32 : 21 * 32]
    lw_vec = slab[21 * 32 : 22 * 32]
    lb_vec = slab[22 * 32 : 23 * 32]
    bcast_alias = slab[20 * 32 : 28 * 32].view((8, 32))

    for bad_out in (x_partial, res_partial, bcast_alias):
        with pytest.raises(ValueError, match="overlap"):
            res_add_bias_layernorm_bf16(x_buf, res_buf, b_vec, lw_vec, lb_vec, out=bad_out)
    for bad_out in (x_partial, bcast_alias):
        with pytest.raises(ValueError, match="overlap"):
            bias_gelu_bf16(x_buf, b_vec, out=bad_out)


@pytest.mark.gpu
def test_regression_out_overlap_rejection_workspace_and_weights(tmp_path: Path):
    """Regression (#306, #308): ``TextEmbeddingModel`` & ``BidirectionalEncoder`` reject ``out=`` overlapping ws or weights."""
    # 1. Causal TextEmbeddingModel: reject overlap against cos_sin, qkv_or_gu, splitk_ws.partials, doc_block_mask, weights
    q_dir = tmp_path / "overlap_qwen3"
    _make_synthetic_causal_ckpt(
        q_dir,
        model_type="qwen3",
        prefix="",
        head_dim=64,
        hidden_size=256,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=512,
        num_layers=1,
        vocab_size=256,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        seed=1101,
    )
    c_model = TextEmbeddingModel.from_pretrained(q_dir, load_tokenizer=False, max_tokens=64, max_seq=64, max_batch=8)
    c_ws = c_model.workspace
    assert isinstance(c_ws, EmbeddingWorkspace)
    assert c_ws.splitk_ws is not None and c_ws.doc_block_mask is not None
    c_seq = [[1, 2, 3, 4]]

    c_f32_aliases = [
        c_ws.cos_sin.view((-1,))[:256].view((1, 256)),
        c_ws.splitk_ws.partials.view((-1,))[:256].view((1, 256)),
        c_ws.out_emb_f32[:1],
    ]
    for alias in c_f32_aliases:
        with pytest.raises(ValueError, match="overlap"):
            c_model.encode(c_seq, return_device=True, dtype="float32", out=alias)

    c_bf16_aliases = [
        c_ws.qkv_or_gu.view((-1,))[:256].view((1, 256)),
        c_ws.h0[:1],
        c_model.weights.embed_tokens[:1],
    ]
    for alias in c_bf16_aliases:
        with pytest.raises(ValueError, match="overlap"):
            c_model.encode(c_seq, return_device=True, dtype="bfloat16", out=alias)

    # Check doc_block_mask overlap using a small Matryoshka dim that fits inside kv_indices
    bm_alias = c_ws.doc_block_mask.kv_indices.view(sleek.float32).view((-1,))[:1].view((1, 1))
    with pytest.raises(ValueError, match="overlap"):
        c_model.encode(c_seq, dim=1, return_device=True, dtype="float32", out=bm_alias)

    # out= with return_device=False must fail loud
    valid_out = sleek.empty((1, 256), dtype=sleek.float32, device="cuda")
    with pytest.raises(ValueError, match="return_device=True"):
        c_model.encode(c_seq, return_device=False, out=valid_out)

    # 2. BidirectionalEncoder: reject overlap against qkv_or_ffn, splitk_ws.partials, out_emb, weights
    b_dir = tmp_path / "overlap_bert"
    b_cfg, _ = _make_synthetic_bert_ckpt(
        b_dir,
        prefix="",
        hidden_size=256,
        num_heads=4,
        intermediate_size=512,
        num_layers=1,
        vocab_size=256,
        max_position_embeddings=128,
        seed=1102,
    )
    b_weights = EncoderWeights.from_safetensors(b_cfg, b_dir, device="cuda")
    b_ws = EncoderWorkspace.allocate(b_cfg, max_tokens=64, max_seq=64, max_batch=8, device="cuda")
    assert b_ws.splitk_ws is not None
    enc = BidirectionalEncoder(b_cfg, b_weights, b_ws)
    b_seq = [[101, 5, 6, 102]]

    for alias in (
        b_ws.splitk_ws.partials.view((-1,))[:256].view((1, 256)),
        b_ws.out_emb_f32[:1],
    ):
        with pytest.raises(ValueError, match="overlap"):
            enc.encode_token_ids(b_seq, return_device=True, dtype="float32", out=alias)

    for alias in (
        b_ws.qkv_or_ffn.view((-1,))[:256].view((1, 256)),
        b_ws.h0[:1],
        b_weights.word_emb[:1],
    ):
        with pytest.raises(ValueError, match="overlap"):
            enc.encode_token_ids(b_seq, return_device=True, dtype="bfloat16", out=alias)

    with pytest.raises(ValueError, match="return_device=True"):
        enc.encode_token_ids(b_seq, return_device=False, out=valid_out)


@pytest.mark.gpu
@pytest.mark.parametrize("sliding_window", [4096, 4])
def test_regression_mistral_sliding_window_short_varlen(tmp_path: Path, sliding_window: int):
    """Regression (#306): Mistral sliding-window (4096 and 4) works accurately on ``B=2, total_T=6 < 16``."""
    ckpt_dir = tmp_path / f"synth_mistral_sw{sliding_window}"
    cfg, w_u16, _ = _make_synthetic_causal_ckpt(
        ckpt_dir,
        model_type="mistral",
        prefix="model.",
        head_dim=64,
        hidden_size=256,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=512,
        num_layers=2,
        vocab_size=256,
        max_position_embeddings=256,
        tie_word_embeddings=True,
        sliding_window=sliding_window,
        seed=1200 + sliding_window,
    )
    assert cfg.layer_sliding_window(0) == sliding_window
    model = TextEmbeddingModel.from_pretrained(
        ckpt_dir,
        load_tokenizer=False,
        max_tokens=128,
        max_seq=128,
        max_batch=8,
        graph_buckets=(8, 16, 32),
        use_graph=True,
    )

    # Both B=2, total_T=6 < 16 batches: equal lengths (3+3) and asymmetric (5+1 where 5 > window=4)
    for seqs in ([[3, 14, 25], [7, 18, 29]], [[3, 14, 25, 41, 52], [7]]):
        assert len(seqs) == 2 and sum(len(s) for s in seqs) == 6
        varlen = model.encode(seqs, pooling="last_token", use_graph=True)
        b1_graph = np.vstack([model.encode([s], pooling="last_token", use_graph=True) for s in seqs])
        b1_eager = np.vstack([model.encode([s], pooling="last_token", use_graph=False) for s in seqs])
        oracle = np.vstack(
            [
                _ref_pool_slice_l2norm(
                    _ref_causal_transformer_hidden(cfg, w_u16, s, prefix="model."),
                    np.array([0, len(s)], dtype=np.int32),
                    pool_mode="last_token",
                    normalize=True,
                    out_dim=cfg.hidden_size,
                )
                for s in seqs
            ]
        )

        assert float(_row_cosines(varlen, oracle).min()) > 0.999
        assert float(_row_cosines(b1_graph, oracle).min()) > 0.999
        assert float(_row_cosines(b1_eager, oracle).min()) > 0.999
        assert float(_row_cosines(varlen, b1_graph).min()) > 0.999


@pytest.mark.gpu
def test_regression_cross_stream_async_safety(tmp_path: Path):
    """Regression (#306, #308): cross-stream ``s1``/``s2`` alternating ``return_device=True`` + empty-seq zeroing."""
    s1 = sleek.cuda.Stream()
    s2 = sleek.cuda.Stream()

    # 1. Causal TextEmbeddingModel
    q_dir = tmp_path / "xstream_qwen3"
    _make_synthetic_causal_ckpt(
        q_dir,
        model_type="qwen3",
        prefix="",
        head_dim=64,
        hidden_size=256,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=512,
        num_layers=2,
        vocab_size=256,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        seed=1301,
    )
    c_model = TextEmbeddingModel.from_pretrained(q_dir, load_tokenizer=False, max_tokens=128, max_seq=128, max_batch=8)
    seq_a = [3, 17, 29, 44, 58, 71]
    seq_b = [9, 22, 35, 61, 88, 99, 104, 118, 127, 131]
    ref_a = c_model.encode([seq_a], pooling="last_token")
    ref_b = c_model.encode([seq_b], pooling="last_token")
    ref_pair = c_model.encode([seq_a, seq_b], pooling="last_token")

    c_held: list[tuple[sleek.Tensor, sleek.Tensor, sleek.Tensor, sleek.Tensor]] = []
    for _ in range(8):
        oa = c_model.encode([seq_a], return_device=True, stream=s1)
        ob = c_model.encode([seq_b], return_device=True, stream=s2)
        oz = c_model.encode([[]], return_device=True, stream=s1)
        op = c_model.encode([seq_a, seq_b], return_device=True, stream=s2)
        c_held.append((oa, ob, oz, op))
    s1.synchronize()
    s2.synchronize()
    for oa, ob, oz, op in c_held:
        assert _cosine_sim(oa.cpu().numpy(), ref_a) > 0.9999
        assert _cosine_sim(ob.cpu().numpy(), ref_b) > 0.9999
        assert np.all(oz.cpu().numpy() == 0.0)
        assert float(_row_cosines(op.cpu().numpy(), ref_pair).min()) > 0.9999

    # 2. BidirectionalEncoder (+ TextEmbeddingModel encoder multi-batch side-stream delegation)
    b_dir = tmp_path / "xstream_bert"
    b_cfg, _ = _make_synthetic_bert_ckpt(
        b_dir,
        prefix="",
        hidden_size=128,
        num_heads=4,
        intermediate_size=256,
        num_layers=2,
        vocab_size=256,
        max_position_embeddings=128,
        seed=1302,
    )
    b_model = TextEmbeddingModel.from_pretrained(b_dir, load_tokenizer=False, max_tokens=128, max_batch=8)
    enc = b_model._encoder
    assert isinstance(enc, BidirectionalEncoder)
    b_seq_a = [101, 12, 24, 36, 48, 102]
    b_seq_b = [101, 7, 19, 31, 43, 55, 67, 79, 91, 102]
    b_ref_a = enc.encode_token_ids([b_seq_a], pooling="cls")
    b_ref_b = enc.encode_token_ids([b_seq_b], pooling="cls")
    b_ref_pair = enc.encode_token_ids([b_seq_a, b_seq_b], pooling="cls")

    b_held: list[tuple[sleek.Tensor, sleek.Tensor, sleek.Tensor, sleek.Tensor, sleek.Tensor]] = []
    for _ in range(8):
        oa = enc.encode_token_ids([b_seq_a], pooling="cls", return_device=True, stream=s1)
        ob = enc.encode_token_ids([b_seq_b], pooling="cls", return_device=True, stream=s2)
        oz = enc.encode_token_ids([[]], pooling="cls", return_device=True, stream=s1)
        op = enc.encode_token_ids([b_seq_a, b_seq_b], pooling="cls", return_device=True, stream=s2)
        om = b_model.encode([b_seq_a, b_seq_b], batch_size=1, return_device=True, stream=s1)
        b_held.append((oa, ob, oz, op, om))
    s1.synchronize()
    s2.synchronize()
    for oa, ob, oz, op, om in b_held:
        assert _cosine_sim(oa.cpu().numpy(), b_ref_a) > 0.9999
        assert _cosine_sim(ob.cpu().numpy(), b_ref_b) > 0.9999
        assert np.all(oz.cpu().numpy() == 0.0)
        assert float(_row_cosines(op.cpu().numpy(), b_ref_pair).min()) > 0.9999
        assert float(_row_cosines(om.cpu().numpy(), b_ref_pair).min()) > 0.9999


@pytest.mark.gpu
def test_regression_external_cudagraph_capture_guards_and_replay(tmp_path: Path):
    """Regression (#306, #308): external ``CUDAGraph`` capture rejects unsafe calls and replays warmed single-chunk cleanly."""
    cap_s = sleek.cuda.Stream()
    other_s = sleek.cuda.Stream()

    # 1. Causal TextEmbeddingModel
    q_dir = tmp_path / "extcap_qwen3"
    _make_synthetic_causal_ckpt(
        q_dir,
        model_type="qwen3",
        prefix="",
        head_dim=64,
        hidden_size=256,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=512,
        num_layers=2,
        vocab_size=256,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        seed=1401,
    )
    c_model = TextEmbeddingModel.from_pretrained(q_dir, load_tokenizer=False, max_tokens=128, max_seq=128, max_batch=8)
    c_seqs = [[3, 11, 22, 33, 44, 55, 66, 77], [5, 19, 28, 37, 46, 55, 64, 73, 82]]
    c_ref = c_model.encode(c_seqs, pooling="last_token")
    c_out = sleek.empty((len(c_seqs), 256), dtype=sleek.float32, device="cuda")

    # Warm single-chunk varlen kernels on cap_s before capture
    with sleek.cuda.stream(cap_s):
        c_model.encode(c_seqs, pooling="last_token", return_device=True, out=c_out, stream=cap_s)
        cap_s.synchronize()

    # Guardrails inside capture: return_device=False, out=None, multi-chunk
    with sleek.cuda.graph(sleek.cuda.CUDAGraph(), stream=cap_s):
        with pytest.raises(sleek.CaptureError):
            c_model.encode(c_seqs, return_device=False, stream=cap_s)
        with pytest.raises(sleek.CaptureError):
            c_model.encode(c_seqs, return_device=True, out=None, stream=cap_s)
        with pytest.raises(sleek.CaptureError):
            c_model.encode(c_seqs, batch_size=1, return_device=True, out=c_out, stream=cap_s)

    # Guardrail: cross-stream pending async work -> CaptureError
    _ = c_model.encode([c_seqs[0]], return_device=True, stream=other_s)
    with sleek.cuda.graph(sleek.cuda.CUDAGraph(), stream=cap_s):
        with pytest.raises(sleek.CaptureError):
            c_model.encode(c_seqs, return_device=True, out=c_out, stream=cap_s)
    other_s.synchronize()
    # Clear cross-stream marker with one warmed sync call on cap_s, then capture & replay cleanly
    with sleek.cuda.stream(cap_s):
        c_model.encode(c_seqs, pooling="last_token", return_device=True, out=c_out, stream=cap_s)
        cap_s.synchronize()

    g_causal = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g_causal, stream=cap_s):
        c_model.encode(c_seqs, pooling="last_token", return_device=True, out=c_out, stream=cap_s)
    with sleek.cuda.stream(cap_s):
        c_out.zero_()
        g_causal.replay(cap_s)
        cap_s.synchronize()
    assert float(_row_cosines(c_out.cpu().numpy(), c_ref).min()) > 0.9999

    # 2. BidirectionalEncoder (D=64 TC doc_mask=True path)
    b_dir = tmp_path / "extcap_bert"
    b_cfg, _ = _make_synthetic_bert_ckpt(
        b_dir,
        prefix="",
        hidden_size=256,
        num_heads=4,
        intermediate_size=512,
        num_layers=2,
        vocab_size=256,
        max_position_embeddings=128,
        seed=1402,
    )
    b_weights = EncoderWeights.from_safetensors(b_cfg, b_dir, device="cuda")
    b_ws = EncoderWorkspace.allocate(b_cfg, max_tokens=128, max_seq=128, max_batch=4, device="cuda")
    enc = BidirectionalEncoder(b_cfg, b_weights, b_ws)
    b_seqs = [[101, 10, 20, 30, 40, 50, 60, 70, 102], [101, 15, 25, 35, 45, 55, 65, 75, 102]]
    b_ref = enc.encode_token_ids(b_seqs, pooling="cls")
    b_out = sleek.empty((len(b_seqs), 256), dtype=sleek.float32, device="cuda")

    # Warm on cap_s
    with sleek.cuda.stream(cap_s):
        enc.encode_token_ids(b_seqs, pooling="cls", return_device=True, out=b_out, stream=cap_s)
        cap_s.synchronize()

    # Guardrails: return_device=False, out=None, multi-chunk (5 seqs > max_batch=4)
    b_out_5 = sleek.empty((5, 256), dtype=sleek.float32, device="cuda")
    b_seqs_5 = [b_seqs[0], b_seqs[1], b_seqs[0], b_seqs[1], b_seqs[0]]
    with sleek.cuda.graph(sleek.cuda.CUDAGraph(), stream=cap_s):
        with pytest.raises(sleek.CaptureError):
            enc.encode_token_ids(b_seqs, return_device=False, stream=cap_s)
        with pytest.raises(sleek.CaptureError):
            enc.encode_token_ids(b_seqs, return_device=True, out=None, stream=cap_s)
        with pytest.raises(sleek.CaptureError):
            enc.encode_token_ids(b_seqs_5, return_device=True, out=b_out_5, stream=cap_s)

    # Guardrail: cross-stream pending async work -> CaptureError
    _ = enc.encode_token_ids([b_seqs[0]], pooling="cls", return_device=True, stream=other_s)
    with sleek.cuda.graph(sleek.cuda.CUDAGraph(), stream=cap_s):
        with pytest.raises(sleek.CaptureError):
            enc.encode_token_ids(b_seqs, pooling="cls", return_device=True, out=b_out, stream=cap_s)
    other_s.synchronize()

    with sleek.cuda.stream(cap_s):
        enc.encode_token_ids(b_seqs, pooling="cls", return_device=True, out=b_out, stream=cap_s)
        cap_s.synchronize()

    g_bert = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g_bert, stream=cap_s):
        enc.encode_token_ids(b_seqs, pooling="cls", return_device=True, out=b_out, stream=cap_s)
    with sleek.cuda.stream(cap_s):
        b_out.zero_()
        g_bert.replay(cap_s)
        cap_s.synchronize()
    assert float(_row_cosines(b_out.cpu().numpy(), b_ref).min()) > 0.9999
