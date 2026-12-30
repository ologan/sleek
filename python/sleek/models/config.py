# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Minimalistic, explicit model configurations parsed directly from Hugging Face ``config.json``."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, replace
from pathlib import Path


SUPPORTED_MODEL_TYPES: frozenset[str] = frozenset({
    "llama",
    "llama4_text",
    "smollm3",
    "qwen2",
    "qwen3",
    "mistral",
})

SUPPORTED_ENCODER_MODEL_TYPES: tuple[str, ...] = ("bert", "roberta", "xlm-roberta")

_ENCODER_FIELD_DEFAULTS: dict[str, dict[str, int]] = {
    "bert": {
        "pad_token_id": 0,
        "cls_token_id": 101,
        "sep_token_id": 102,
        "type_vocab_size": 2,
    },
    "roberta": {
        "pad_token_id": 1,
        "cls_token_id": 0,
        "sep_token_id": 2,
        "type_vocab_size": 1,
    },
    "xlm-roberta": {
        "pad_token_id": 1,
        "cls_token_id": 0,
        "sep_token_id": 2,
        "type_vocab_size": 1,
    },
}

SUPPORTED_ROPE_TYPES: frozenset[str] = frozenset({
    "default",
    "linear",
    "llama3",
    "yarn",
})

SUPPORTED_QK_NORMS: frozenset[str | None] = frozenset({
    None,
    "rmsnorm_learned",
    "l2_post_rope",
})


def _resolve_config_json_path(path: str | os.PathLike[str]) -> Path:
    from .hf import resolve_hf_model

    raw_p = os.fspath(path)
    resolved = resolve_hf_model(path, local_files_only=True) if not os.path.exists(raw_p) else Path(raw_p)
    p = Path(os.fspath(resolved))
    if p.is_dir():
        p = p / "config.json"
    if not p.is_file():
        raise FileNotFoundError(f"config.json not found at {p}")
    return p


def detect_model_type(path: str | os.PathLike[str]) -> str | None:
    """Return ``model_type`` from ``config.json`` at ``path`` (dir, file, or cached HF repo), or ``None`` if absent."""
    cfg_path = _resolve_config_json_path(path)
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{cfg_path}: config.json must be a JSON object, got {type(raw).__name__}")
    mt = raw.get("model_type")
    if mt is None:
        return None
    if not isinstance(mt, str) or not mt.strip():
        raise ValueError(f"{cfg_path}: invalid model_type {mt!r}")
    return mt


def is_encoder_config_dir(path: str | os.PathLike[str]) -> bool:
    """Return ``True`` iff ``path`` resolves to a ``config.json`` with a supported bidirectional encoder ``model_type``."""
    try:
        mt = detect_model_type(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    return mt in SUPPORTED_ENCODER_MODEL_TYPES


def _strict_int(val, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an int, got {val!r}")
    return int(val)


def _strict_float(val, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite float, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return f


def _parse_eos_ids(raw_val) -> tuple[int, tuple[int, ...]]:
    if raw_val is None:
        return 2, (2,)
    if isinstance(raw_val, (list, tuple)):
        ids = tuple(int(x) for x in raw_val if x is not None)
        if not ids:
            return 2, (2,)
        return ids[0], ids
    v = int(raw_val)
    return v, (v,)


def _validate_rope_scaling(rs: dict | None) -> None:
    if rs is None:
        return
    rt = rs.get("rope_type", rs.get("type", "default"))
    if rt is None:
        rt = "default"
    if rt not in SUPPORTED_ROPE_TYPES:
        raise ValueError(
            f"unsupported rope_scaling {rs!r} (supported rope_type: {sorted(SUPPORTED_ROPE_TYPES)})"
        )
    if rt == "default":
        extra = {k for k in rs if k not in ("rope_type", "type", "rope_theta", "partial_rotary_factor")}
        if extra:
            raise ValueError(f"unexpected keys {sorted(extra)} in default rope_scaling {rs!r}")
        if float(rs.get("partial_rotary_factor", 1.0)) != 1.0:
            raise ValueError("partial_rotary_factor != 1.0 is not supported by sleek.models")
        return
    if float(rs.get("partial_rotary_factor", 1.0)) != 1.0:
        raise ValueError("partial_rotary_factor != 1.0 is not supported by sleek.models")
    if rt == "linear":
        if rs.get("factor") is None or float(rs["factor"]) <= 0.0:
            raise ValueError(f"linear rope_scaling requires positive 'factor', got {rs!r}")
    elif rt == "llama3":
        for req in ("factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings"):
            if rs.get(req) is None:
                raise ValueError(f"llama3 rope_scaling missing required key {req!r}: {rs!r}")
        if float(rs["high_freq_factor"]) == float(rs["low_freq_factor"]):
            raise ValueError(f"llama3 rope_scaling requires high_freq_factor != low_freq_factor: {rs!r}")
    elif rt == "yarn":
        if rs.get("original_max_position_embeddings") is None:
            raise ValueError(f"yarn rope_scaling requires 'original_max_position_embeddings': {rs!r}")
        if rs.get("factor") is not None and float(rs["factor"]) <= 0.0:
            raise ValueError(f"yarn rope_scaling requires positive 'factor': {rs!r}")


@dataclass(frozen=True)
class TransformerConfig:
    """Explicit decoder-only transformer configuration parsed directly from Hugging Face ``config.json``.

    Supports ``llama`` (Llama / SmolLM2), ``smollm3`` (NoPE layers), ``llama4_text`` (dense MobileLLM-R1
    with interleaved RoPE & parameter-free QK L2 norm), ``qwen2`` (QKV biases), ``qwen3`` (learned QK
    RMSNorm & explicit ``head_dim``), and ``mistral`` (sliding window).
    """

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
    eos_token_ids: tuple[int, ...] = ()
    model_type: str = "llama"
    qk_norm: str | None = None
    use_rope_layers: tuple[bool, ...] | None = None
    mlp_key_prefix: str = "mlp"
    sliding_window: int | None = None
    layer_types: tuple[str, ...] | None = None
    pad_token_id: int | None = None

    def __post_init__(self) -> None:
        if self.model_type not in SUPPORTED_MODEL_TYPES:
            raise ValueError(
                f"unsupported model_type {self.model_type!r} (supported: {sorted(SUPPORTED_MODEL_TYPES)})"
            )
        if not self.eos_token_ids:
            object.__setattr__(self, "eos_token_ids", (int(self.eos_token_id),))
        if self.pad_token_id is not None and (
            isinstance(self.pad_token_id, bool)
            or not isinstance(self.pad_token_id, int)
            or self.pad_token_id < 0
        ):
            raise ValueError(f"pad_token_id must be a non-negative int or None, got {self.pad_token_id!r}")
        if (
            isinstance(self.rms_norm_eps, bool)
            or not isinstance(self.rms_norm_eps, (int, float))
            or not math.isfinite(float(self.rms_norm_eps))
            or float(self.rms_norm_eps) <= 0.0
        ):
            raise ValueError(f"rms_norm_eps must be a positive finite float, got {self.rms_norm_eps!r}")
        if self.mlp_bias:
            raise ValueError("mlp_bias=True is not supported by sleek.models.CausalLM")
        if self.hidden_act != "silu":
            raise ValueError(f"unsupported hidden_act {self.hidden_act!r} (only 'silu' is supported)")
        if self.qk_norm not in SUPPORTED_QK_NORMS:
            raise ValueError(f"unsupported qk_norm {self.qk_norm!r}")
        if self.mlp_key_prefix not in ("mlp", "feed_forward"):
            raise ValueError(f"unsupported mlp_key_prefix {self.mlp_key_prefix!r}")
        if self.use_rope_layers is not None and len(self.use_rope_layers) != self.num_hidden_layers:
            raise ValueError(
                f"use_rope_layers length ({len(self.use_rope_layers)}) != num_hidden_layers ({self.num_hidden_layers})"
            )
        if self.layer_types is not None and len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"layer_types length ({len(self.layer_types)}) != num_hidden_layers ({self.num_hidden_layers})"
            )
        _validate_rope_scaling(self.rope_scaling)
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

    @property
    def has_qkv_bias(self) -> bool:
        return bool(self.attention_bias)

    @property
    def has_learned_qk_norm(self) -> bool:
        return self.qk_norm == "rmsnorm_learned"

    def layer_uses_rope(self, layer_idx: int) -> bool:
        if self.use_rope_layers is None:
            return True
        return bool(self.use_rope_layers[layer_idx])

    def layer_sliding_window(self, layer_idx: int) -> int:
        if self.sliding_window is None or int(self.sliding_window) <= 0:
            return 0
        if self.layer_types is not None:
            lt = self.layer_types[layer_idx]
            if lt != "sliding_attention":
                return 0
        return int(self.sliding_window)

    def sharded_for_tp(self, tp_rank: int, tp_world_size: int) -> "TransformerConfig":
        """Return a tensor-parallel sharded ``TransformerConfig`` for ``tp_rank`` of ``tp_world_size``.

        Shards ``num_attention_heads``, ``num_key_value_heads``, and ``intermediate_size`` evenly
        across ``tp_world_size`` ranks (Megatron-LM column/row-parallel layout). All other fields
        (``hidden_size``, ``head_dim``, ``vocab_size``, ``num_hidden_layers``, RoPE, norms) stay
        unchanged.
        """
        if isinstance(tp_world_size, bool) or not isinstance(tp_world_size, int) or tp_world_size < 1:
            raise ValueError(f"tp_world_size must be an int >= 1, got {tp_world_size!r}")
        if isinstance(tp_rank, bool) or not isinstance(tp_rank, int) or not (0 <= tp_rank < tp_world_size):
            raise ValueError(
                f"tp_rank must satisfy 0 <= tp_rank < tp_world_size ({tp_world_size}), got {tp_rank!r}"
            )
        if tp_world_size == 1:
            return self
        if self.num_attention_heads % tp_world_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) is not divisible by "
                f"tp_world_size ({tp_world_size})"
            )
        if self.num_key_value_heads % tp_world_size != 0:
            raise ValueError(
                f"num_key_value_heads ({self.num_key_value_heads}) is not divisible by "
                f"tp_world_size ({tp_world_size})"
            )
        if self.intermediate_size % tp_world_size != 0:
            raise ValueError(
                f"intermediate_size ({self.intermediate_size}) is not divisible by "
                f"tp_world_size ({tp_world_size})"
            )
        return replace(
            self,
            num_attention_heads=self.num_attention_heads // tp_world_size,
            num_key_value_heads=self.num_key_value_heads // tp_world_size,
            intermediate_size=self.intermediate_size // tp_world_size,
        )

    @classmethod
    def from_hf_json(cls, path: str | os.PathLike[str]) -> "TransformerConfig":
        cfg_path = _resolve_config_json_path(path)
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"{cfg_path}: config.json must be a JSON object, got {type(raw).__name__}")
        model_type = str(raw.get("model_type", "llama"))
        if model_type not in SUPPORTED_MODEL_TYPES:
            raise ValueError(
                f"unsupported model_type {model_type!r} (supported: {sorted(SUPPORTED_MODEL_TYPES)})"
            )
        hidden = int(raw["hidden_size"])
        n_heads = int(raw["num_attention_heads"])
        n_kv = int(raw.get("num_key_value_heads", n_heads))
        n_layers = int(raw["num_hidden_layers"])
        # Derive head_dim only when absent (Qwen3 / MobileLLM-R1 can specify head_dim explicitly)
        hd = int(raw["head_dim"]) if raw.get("head_dim") is not None else (hidden // n_heads)

        # Support both legacy rope_theta/rope_scaling and transformers 5.x rope_parameters dict;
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
        default_theta = 2000000.0 if model_type == "smollm3" else 10000.0
        if param_theta is not None:
            rope_theta = float(param_theta)
        elif top_theta is not None:
            rope_theta = float(top_theta)
        else:
            rope_theta = default_theta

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

        # Per-architecture specifics
        inter_size = int(raw["intermediate_size"])
        mlp_prefix = "mlp"
        qk_norm: str | None = None
        rope_interleaved = bool(raw.get("rope_interleaved", False))
        attn_bias_raw = raw.get("attention_bias")
        attention_bias = (True if model_type == "qwen2" else False) if attn_bias_raw is None else bool(attn_bias_raw)
        use_rope_layers: tuple[bool, ...] | None = None
        layer_types_raw = raw.get("layer_types")
        layer_types = tuple(str(x) for x in layer_types_raw) if isinstance(layer_types_raw, list) else None
        sw_raw = raw.get("sliding_window")
        use_sw = raw.get("use_sliding_window")
        sliding_window: int | None = None
        if sw_raw is not None and (use_sw is None or bool(use_sw)):
            sliding_window = int(sw_raw)

        if model_type == "qwen3":
            qk_norm = "rmsnorm_learned"
        elif model_type == "llama4_text":
            moe_layers = raw.get("moe_layers") or []
            n_exp = int(raw.get("num_local_experts", 0) or 0)
            if moe_layers or n_exp > 0:
                raise ValueError(
                    f"MoE llama4_text (moe_layers={len(moe_layers)}, num_local_experts={n_exp}) is not yet supported "
                    "by sleek.models.CausalLM (dense llama4_text such as MobileLLM-R1 is supported)"
                )
            if bool(raw.get("attn_temperature_tuning", False)):
                raise ValueError("llama4_text attn_temperature_tuning=True is not yet supported")
            if raw.get("intermediate_size_mlp") is not None:
                inter_size = int(raw["intermediate_size_mlp"])
            mlp_prefix = "feed_forward"
            qk_norm = "l2_post_rope" if bool(raw.get("use_qk_norm", False)) else None
            rope_interleaved = bool(raw.get("rope_interleaved", True))
            nrl = raw.get("no_rope_layers")
            if isinstance(nrl, list):
                use_rope_layers = tuple(bool(x) for x in nrl)
        elif model_type == "smollm3":
            nrl = raw.get("no_rope_layers")
            if isinstance(nrl, list):
                use_rope_layers = tuple(bool(x) for x in nrl)
            else:
                interval = int(raw.get("no_rope_layer_interval", 4) or 4)
                if interval > 0:
                    use_rope_layers = tuple(((i + 1) % interval) != 0 for i in range(n_layers))

        bos = 1 if raw.get("bos_token_id") is None else int(raw["bos_token_id"])
        eos_first, eos_all = _parse_eos_ids(raw.get("eos_token_id"))
        pad_raw = raw.get("pad_token_id")
        pad_token_id = None if pad_raw is None else _strict_int(pad_raw, "pad_token_id")
        return cls(
            vocab_size=int(raw["vocab_size"]),
            hidden_size=hidden,
            intermediate_size=inter_size,
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            head_dim=hd,
            max_position_embeddings=int(raw.get("max_position_embeddings", 2048)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=rope_theta,
            rope_interleaved=rope_interleaved,
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
            attention_bias=attention_bias,
            mlp_bias=bool(raw.get("mlp_bias", False)),
            hidden_act=str(raw.get("hidden_act", "silu")),
            rope_scaling=effective_scaling,
            bos_token_id=bos,
            eos_token_id=eos_first,
            eos_token_ids=eos_all,
            model_type=model_type,
            qk_norm=qk_norm,
            use_rope_layers=use_rope_layers,
            mlp_key_prefix=mlp_prefix,
            sliding_window=sliding_window,
            layer_types=layer_types,
            pad_token_id=pad_token_id,
        )


@dataclass(frozen=True)
class EncoderConfig:
    """Explicit bidirectional encoder configuration parsed directly from Hugging Face ``config.json``.

    Supports ``bert``, ``roberta``, and ``xlm-roberta`` encoders with absolute position embeddings.
    """

    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    intermediate_size: int
    max_position_embeddings: int = 512
    type_vocab_size: int | None = None
    layer_norm_eps: float = 1e-12
    hidden_act: str = "gelu"
    pad_token_id: int | None = None
    cls_token_id: int | None = None
    sep_token_id: int | None = None
    position_embedding_type: str = "absolute"
    model_type: str = "bert"

    def __post_init__(self) -> None:
        if self.model_type not in SUPPORTED_ENCODER_MODEL_TYPES:
            raise ValueError(
                f"unsupported encoder model_type {self.model_type!r} "
                f"(supported: {list(SUPPORTED_ENCODER_MODEL_TYPES)})"
            )
        defaults = _ENCODER_FIELD_DEFAULTS[self.model_type]
        for fname in ("type_vocab_size", "pad_token_id", "cls_token_id", "sep_token_id"):
            if getattr(self, fname) is None:
                object.__setattr__(self, fname, defaults[fname])
        for fname in (
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "intermediate_size",
            "max_position_embeddings",
            "type_vocab_size",
        ):
            val = getattr(self, fname)
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{fname} must be a positive int, got {val!r}")
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        if self.position_embedding_type != "absolute":
            raise ValueError(
                f"unsupported position_embedding_type {self.position_embedding_type!r} "
                "(only 'absolute' is supported)"
            )
        if self.hidden_act != "gelu":
            raise ValueError(
                f"unsupported encoder hidden_act {self.hidden_act!r} (only 'gelu' is supported)"
            )
        if (
            isinstance(self.layer_norm_eps, bool)
            or not isinstance(self.layer_norm_eps, (int, float))
            or not math.isfinite(float(self.layer_norm_eps))
            or float(self.layer_norm_eps) <= 0.0
        ):
            raise ValueError(f"layer_norm_eps must be a positive finite float, got {self.layer_norm_eps!r}")
        for tok_field in ("pad_token_id", "cls_token_id", "sep_token_id"):
            val = getattr(self, tok_field)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"{tok_field} must be a non-negative int, got {val!r}")
        if self.max_sequence_length < 1:
            raise ValueError(
                f"max_position_embeddings ({self.max_position_embeddings}) must be > "
                f"position_id_offset ({self.position_id_offset}) for model_type={self.model_type!r}"
            )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def position_id_offset(self) -> int:
        """Starting position ID for non-padding tokens (``pad_token_id + 1`` for RoBERTa/XLM-RoBERTa, ``0`` for BERT)."""
        if self.model_type in ("roberta", "xlm-roberta"):
            assert self.pad_token_id is not None
            return int(self.pad_token_id) + 1
        return 0

    @property
    def max_sequence_length(self) -> int:
        """Maximum usable sequence length given ``position_id_offset``."""
        return self.max_position_embeddings - self.position_id_offset

    @classmethod
    def from_json(cls, path: str | os.PathLike[str]) -> "EncoderConfig":
        cfg_path = _resolve_config_json_path(path)
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"{cfg_path}: config.json must be a JSON object, got {type(raw).__name__}")
        raw_mt = raw.get("model_type", "bert")
        if not isinstance(raw_mt, str):
            raise ValueError(f"{cfg_path}: invalid model_type {raw_mt!r}")
        model_type = raw_mt
        if model_type not in SUPPORTED_ENCODER_MODEL_TYPES:
            raise ValueError(
                f"unsupported encoder model_type {model_type!r} "
                f"(supported: {list(SUPPORTED_ENCODER_MODEL_TYPES)})"
            )
        for req in ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size"):
            if raw.get(req) is None:
                raise ValueError(f"{cfg_path}: missing required field {req!r}")
        raw_act = raw.get("hidden_act")
        if raw_act is not None and not isinstance(raw_act, str):
            raise ValueError(f"{cfg_path}: hidden_act must be a string, got {raw_act!r}")
        raw_pos_type = raw.get("position_embedding_type")
        if raw_pos_type is not None and not isinstance(raw_pos_type, str):
            raise ValueError(f"{cfg_path}: position_embedding_type must be a string, got {raw_pos_type!r}")
        defaults = _ENCODER_FIELD_DEFAULTS[model_type]
        raw_cls = raw.get("cls_token_id")
        if raw_cls is not None:
            cls_token_id = _strict_int(raw_cls, "cls_token_id")
        elif model_type in ("roberta", "xlm-roberta"):
            raw_bos = raw.get("bos_token_id")
            cls_token_id = (
                _strict_int(raw_bos, "bos_token_id")
                if raw_bos is not None and not isinstance(raw_bos, (list, tuple))
                else defaults["cls_token_id"]
            )
        else:
            cls_token_id = defaults["cls_token_id"]
        raw_sep = raw.get("sep_token_id")
        if raw_sep is not None:
            sep_token_id = _strict_int(raw_sep, "sep_token_id")
        elif model_type in ("roberta", "xlm-roberta"):
            raw_eos = raw.get("eos_token_id")
            sep_token_id = (
                _strict_int(raw_eos, "eos_token_id")
                if raw_eos is not None and not isinstance(raw_eos, (list, tuple))
                else defaults["sep_token_id"]
            )
        else:
            sep_token_id = defaults["sep_token_id"]
        return cls(
            model_type=model_type,
            vocab_size=_strict_int(raw["vocab_size"], "vocab_size"),
            hidden_size=_strict_int(raw["hidden_size"], "hidden_size"),
            num_hidden_layers=_strict_int(raw["num_hidden_layers"], "num_hidden_layers"),
            num_attention_heads=_strict_int(raw["num_attention_heads"], "num_attention_heads"),
            intermediate_size=_strict_int(raw["intermediate_size"], "intermediate_size"),
            max_position_embeddings=(
                512
                if raw.get("max_position_embeddings") is None
                else _strict_int(raw["max_position_embeddings"], "max_position_embeddings")
            ),
            type_vocab_size=(
                defaults["type_vocab_size"]
                if raw.get("type_vocab_size") is None
                else _strict_int(raw["type_vocab_size"], "type_vocab_size")
            ),
            layer_norm_eps=(
                1e-12
                if raw.get("layer_norm_eps") is None
                else _strict_float(raw["layer_norm_eps"], "layer_norm_eps")
            ),
            hidden_act="gelu" if raw_act is None else raw_act,
            pad_token_id=(
                defaults["pad_token_id"]
                if raw.get("pad_token_id") is None
                else _strict_int(raw["pad_token_id"], "pad_token_id")
            ),
            cls_token_id=cls_token_id,
            sep_token_id=sep_token_id,
            position_embedding_type="absolute" if not raw_pos_type else raw_pos_type,
        )

    from_hf_json = from_json
