# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Arena-backed model weights loaded directly from Hugging Face ``safetensors`` (zero PyTorch, zero pickle)."""
from __future__ import annotations

import itertools
import os
from dataclasses import dataclass

import sleek
from sleek import arena, io as sleek_io
from .config import TransformerConfig

_WEIGHTS_GEN = itertools.count(1)


@dataclass(frozen=True)
class LayerWeights:
    input_layernorm: sleek.Tensor
    qkv_proj: sleek.Tensor
    q_proj: sleek.Tensor
    k_proj: sleek.Tensor
    v_proj: sleek.Tensor
    o_proj: sleek.Tensor
    post_attention_layernorm: sleek.Tensor
    gate_up_proj: sleek.Tensor
    gate_proj: sleek.Tensor
    up_proj: sleek.Tensor
    down_proj: sleek.Tensor
    qkv_bias: sleek.Tensor | None = None
    q_bias: sleek.Tensor | None = None
    k_bias: sleek.Tensor | None = None
    v_bias: sleek.Tensor | None = None
    q_norm: sleek.Tensor | None = None
    k_norm: sleek.Tensor | None = None


class Weights:
    """Immutable parameter container backed by a single contiguous ``sleek.arena.Arena``.

    ``qkv_proj`` (``[q_dim + 2*kv_dim, hidden]``) and ``gate_up_proj`` (``[2*inter, hidden]``) are
    packed contiguously inside the arena so fused decode GEMVs read them in one pass with zero extra
    memory, while ``q_proj``/``k_proj``/``v_proj`` and ``gate_proj``/``up_proj`` remain zero-copy
    contiguous slices for strict HF loading and unfused switch-back.

    Each instance gets a process-monotonic ``generation`` counter for safe graph caching (never ``id()``).
    """

    def __init__(self, cfg: TransformerConfig, ar: arena.Arena):
        self.cfg = cfg
        self.arena = ar
        self.generation: int = next(_WEIGHTS_GEN)
        views = ar.views("w")
        self.embed_tokens: sleek.Tensor = views["model.embed_tokens.weight"]
        self.lm_head: sleek.Tensor = views["lm_head.weight"]
        self.norm: sleek.Tensor = views["model.norm.weight"]
        q_dim, kv_dim, inter = cfg.q_dim, cfg.kv_dim, cfg.intermediate_size
        layers = []
        for i in range(cfg.num_hidden_layers):
            p = f"model.layers.{i}"
            qkv = views[f"{p}.self_attn.qkv_proj.weight"]
            gu = views[f"{p}.mlp.gate_up_proj.weight"]
            qkv_b = views[f"{p}.self_attn.qkv_proj.bias"] if cfg.has_qkv_bias else None
            q_b = qkv_b[:q_dim] if qkv_b is not None else None
            k_b = qkv_b[q_dim:q_dim + kv_dim] if qkv_b is not None else None
            v_b = qkv_b[q_dim + kv_dim:] if qkv_b is not None else None
            q_n = views[f"{p}.self_attn.q_norm.weight"] if cfg.has_learned_qk_norm else None
            k_n = views[f"{p}.self_attn.k_norm.weight"] if cfg.has_learned_qk_norm else None
            layers.append(LayerWeights(
                input_layernorm=views[f"{p}.input_layernorm.weight"],
                qkv_proj=qkv,
                q_proj=qkv[:q_dim],
                k_proj=qkv[q_dim:q_dim + kv_dim],
                v_proj=qkv[q_dim + kv_dim:],
                o_proj=views[f"{p}.self_attn.o_proj.weight"],
                post_attention_layernorm=views[f"{p}.post_attention_layernorm.weight"],
                gate_up_proj=gu,
                gate_proj=gu[:inter],
                up_proj=gu[inter:],
                down_proj=views[f"{p}.mlp.down_proj.weight"],
                qkv_bias=qkv_b,
                q_bias=q_b,
                k_bias=k_b,
                v_bias=v_b,
                q_norm=q_n,
                k_norm=k_n,
            ))
        self.layers: tuple[LayerWeights, ...] = tuple(layers)

    @property
    def total_bytes(self) -> int:
        return int(self.arena.storage("w").numel() * self.arena.storage("w").element_size())

    @staticmethod
    def layout_for(cfg: TransformerConfig) -> arena.Layout:
        groups: list[tuple[str, list[tuple[str, tuple[int, ...]]]]] = [
            ("embed", [("model.embed_tokens.weight", (cfg.vocab_size, cfg.hidden_size))]),
        ]
        qkv_rows = cfg.q_dim + 2 * cfg.kv_dim
        gu_rows = 2 * cfg.intermediate_size
        for i in range(cfg.num_hidden_layers):
            p = f"model.layers.{i}"
            items: list[tuple[str, tuple[int, ...]]] = [
                (f"{p}.input_layernorm.weight", (cfg.hidden_size,)),
                (f"{p}.self_attn.qkv_proj.weight", (qkv_rows, cfg.hidden_size)),
            ]
            if cfg.has_qkv_bias:
                items.append((f"{p}.self_attn.qkv_proj.bias", (qkv_rows,)))
            if cfg.has_learned_qk_norm:
                items.append((f"{p}.self_attn.q_norm.weight", (cfg.head_dim,)))
                items.append((f"{p}.self_attn.k_norm.weight", (cfg.head_dim,)))
            items.extend([
                (f"{p}.self_attn.o_proj.weight", (cfg.hidden_size, cfg.q_dim)),
                (f"{p}.post_attention_layernorm.weight", (cfg.hidden_size,)),
                (f"{p}.mlp.gate_up_proj.weight", (gu_rows, cfg.hidden_size)),
                (f"{p}.mlp.down_proj.weight", (cfg.hidden_size, cfg.intermediate_size)),
            ])
            groups.append((f"layer_{i}", items))
        tail = [("model.norm.weight", (cfg.hidden_size,))]
        aliases = {}
        if cfg.tie_word_embeddings:
            aliases["lm_head.weight"] = "model.embed_tokens.weight"
        else:
            tail.append(("lm_head.weight", (cfg.vocab_size, cfg.hidden_size)))
        groups.append(("head", tail))
        return arena.Layout(groups, align=64, aliases=aliases)

    @classmethod
    def from_safetensors(
        cls,
        cfg: TransformerConfig,
        path: str | os.PathLike[str],
        *,
        device: str = "cuda",
        threads: int = 8,
        cast_dtypes: bool = True,
    ) -> "Weights":
        lay = cls.layout_for(cfg)
        ar = arena.Arena(lay, {"w": sleek.bfloat16}, device=device)
        views = ar.views("w")
        q_dim, kv_dim, inter = cfg.q_dim, cfg.kv_dim, cfg.intermediate_size
        mlp_pfx = cfg.mlp_key_prefix
        dst: dict[str, sleek.Tensor] = {
            "model.embed_tokens.weight": views["model.embed_tokens.weight"],
            "model.norm.weight": views["model.norm.weight"],
        }
        if not cfg.tie_word_embeddings:
            dst["lm_head.weight"] = views["lm_head.weight"]
        for i in range(cfg.num_hidden_layers):
            p = f"model.layers.{i}"
            qkv = views[f"{p}.self_attn.qkv_proj.weight"]
            gu = views[f"{p}.mlp.gate_up_proj.weight"]
            dst[f"{p}.input_layernorm.weight"] = views[f"{p}.input_layernorm.weight"]
            dst[f"{p}.self_attn.q_proj.weight"] = qkv[:q_dim]
            dst[f"{p}.self_attn.k_proj.weight"] = qkv[q_dim:q_dim + kv_dim]
            dst[f"{p}.self_attn.v_proj.weight"] = qkv[q_dim + kv_dim:]
            if cfg.has_qkv_bias:
                qkv_b = views[f"{p}.self_attn.qkv_proj.bias"]
                dst[f"{p}.self_attn.q_proj.bias"] = qkv_b[:q_dim]
                dst[f"{p}.self_attn.k_proj.bias"] = qkv_b[q_dim:q_dim + kv_dim]
                dst[f"{p}.self_attn.v_proj.bias"] = qkv_b[q_dim + kv_dim:]
            if cfg.has_learned_qk_norm:
                dst[f"{p}.self_attn.q_norm.weight"] = views[f"{p}.self_attn.q_norm.weight"]
                dst[f"{p}.self_attn.k_norm.weight"] = views[f"{p}.self_attn.k_norm.weight"]
            dst[f"{p}.self_attn.o_proj.weight"] = views[f"{p}.self_attn.o_proj.weight"]
            dst[f"{p}.post_attention_layernorm.weight"] = views[f"{p}.post_attention_layernorm.weight"]
            dst[f"{p}.{mlp_pfx}.gate_proj.weight"] = gu[:inter]
            dst[f"{p}.{mlp_pfx}.up_proj.weight"] = gu[inter:]
            dst[f"{p}.{mlp_pfx}.down_proj.weight"] = views[f"{p}.mlp.down_proj.weight"]
        sleek_io.load_safetensors_dir(
            path,
            into=dst,
            threads=threads,
            strict_align=False,
            strict=True,
            allow_tied_aliases=dict(lay.aliases),
            cast_dtypes=cast_dtypes,
        )
        return cls(cfg, ar)
