# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Minimalistic, explicit model configurations parsed directly from Hugging Face ``config.json``."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class TransformerConfig:
    """Explicit Llama / SmolLM decoder-only transformer configuration matching HF ``LlamaConfig`` defaults."""
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int = 2048
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_interleaved: bool = False
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    mlp_bias: bool = False
    hidden_act: str = "silu"
    rope_scaling: dict | None = None
    bos_token_id: int = 1
    eos_token_id: int = 2
    model_type: str = "llama"

    def __post_init__(self) -> None:
        if self.model_type != "llama":
            raise ValueError(f"unsupported model_type {self.model_type!r} (only 'llama' is supported)")
        if self.attention_bias:
            raise ValueError("attention_bias=True is not supported by sleek.models.LlamaModel")
        if self.mlp_bias:
            raise ValueError("mlp_bias=True is not supported by sleek.models.LlamaModel")
        if self.hidden_act != "silu":
            raise ValueError(f"unsupported hidden_act {self.hidden_act!r} (only 'silu' is supported)")
        if self.rope_scaling is not None:
            rt = self.rope_scaling.get("rope_type", self.rope_scaling.get("type"))
            extra = {k for k in self.rope_scaling if k not in ("rope_type", "type", "rope_theta")}
            if rt not in (None, "default") or extra:
                raise ValueError(
                    f"unsupported rope_scaling {self.rope_scaling!r} "
                    f"(only default/unscaled RoPE is supported; non-default scaling requires verified inv_freq parity)"
                )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if self.head_dim <= 0 or self.head_dim > 128 or self.head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even and in (0, 128], got {self.head_dim}")

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @classmethod
    def from_hf_json(cls, path: str | os.PathLike[str]) -> "TransformerConfig":
        p = os.fspath(path)
        if os.path.isdir(p):
            p = os.path.join(p, "config.json")
        raw = json.loads(open(p, encoding="utf-8").read())
        hidden = int(raw["hidden_size"])
        n_heads = int(raw["num_attention_heads"])
        n_kv = int(raw.get("num_key_value_heads", n_heads))
        # Derive head_dim only when absent (Qwen3 can have head_dim != hidden_size // n_heads)
        hd = int(raw["head_dim"]) if raw.get("head_dim") is not None else (hidden // n_heads)

        # Proposal 2.2: support both legacy rope_theta/rope_scaling and transformers 5.x rope_parameters dict;
        # refuse loudly if both forms are present and disagree!
        rope_params = raw.get("rope_parameters")
        rope_scaling_raw = raw.get("rope_scaling")
        if rope_params is not None and not isinstance(rope_params, dict):
            raise ValueError(f"rope_parameters must be a dict or None, got {type(rope_params).__name__}")
        if rope_scaling_raw is not None and not isinstance(rope_scaling_raw, dict):
            raise ValueError(f"rope_scaling must be a dict or None, got {type(rope_scaling_raw).__name__}")

        top_theta = raw.get("rope_theta")
        param_theta = rope_params.get("rope_theta") if rope_params else None
        if top_theta is not None and param_theta is not None and float(top_theta) != float(param_theta):
            raise ValueError(
                f"conflicting rope_theta={top_theta} and rope_parameters['rope_theta']={param_theta}"
            )
        if param_theta is not None:
            rope_theta = float(param_theta)
        elif top_theta is not None:
            rope_theta = float(top_theta)
        else:
            rope_theta = 10000.0

        # Merge/check rope_scaling vs rope_parameters scaling metadata
        effective_scaling: dict | None = None
        if rope_scaling_raw is not None and rope_params is not None:
            t1 = rope_scaling_raw.get("rope_type", rope_scaling_raw.get("type", "default"))
            t2 = rope_params.get("rope_type", rope_params.get("type", "default"))
            if t1 != t2:
                raise ValueError(f"conflicting rope_scaling ({t1!r}) and rope_parameters ({t2!r})")
            merged = dict(rope_scaling_raw)
            for k, v in rope_params.items():
                if k in merged and merged[k] != v:
                    raise ValueError(f"conflicting key {k!r} in rope_scaling ({merged[k]!r}) and rope_parameters ({v!r})")
                merged[k] = v
            effective_scaling = merged
        elif rope_params is not None:
            effective_scaling = dict(rope_params)
        elif rope_scaling_raw is not None:
            effective_scaling = dict(rope_scaling_raw)

        # Normalize pure-default rope_parameters/rope_scaling to None
        if effective_scaling is not None:
            rt = effective_scaling.get("rope_type", effective_scaling.get("type"))
            extra = {k for k in effective_scaling if k not in ("rope_type", "type", "rope_theta")}
            if rt in (None, "default") and not extra:
                effective_scaling = None

        bos = 1 if raw.get("bos_token_id") is None else int(raw["bos_token_id"])
        eos = 2 if raw.get("eos_token_id") is None else int(raw["eos_token_id"])
        return cls(
            vocab_size=int(raw["vocab_size"]),
            hidden_size=hidden,
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            head_dim=hd,
            max_position_embeddings=int(raw.get("max_position_embeddings", 2048)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=rope_theta,
            rope_interleaved=bool(raw.get("rope_interleaved", False)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
            attention_bias=bool(raw.get("attention_bias", False)),
            mlp_bias=bool(raw.get("mlp_bias", False)),
            hidden_act=str(raw.get("hidden_act", "silu")),
            rope_scaling=effective_scaling,
            bos_token_id=bos,
            eos_token_id=eos,
            model_type=str(raw.get("model_type", "llama")),
        )
