# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU-only unit & contract test suite for native embeddings, rerankers, and encoders.

Strictly torch-free (``SLEEK_DSL_BLOCK=torch``) and zero-GPU (``CUDA_VISIBLE_DEVICES=``):
  1. ``sleek.io.load_safetensors_dir(ignore_keys=...)``, ``Weights`` lm_head flags & prefix
     auto-detection, ``load_lm_head_rows``, ``EncoderConfig``, and ``EncoderWeights``.
  2. ``EmbeddingWorkspace``, ``EncoderWorkspace``, and ``InferenceWorkspace(last_token_only=True)``
     static CPU memory planning via ``sleek.memory.planning(...)`` & ``sleek.memory.Workspace``.
  3. ``SimpleJsonTokenizer`` WordPiece & ``Sequence([ByteLevel, TemplateProcessing])``,
     ``sleek.models.hf`` resolution/metadata helpers (synthetic + optional cached snapshots),
     ``TextEmbeddingModel`` & ``CrossEncoderReranker`` pure-Python helpers/validation, public
     exports, and stdlib-only ``import sleek``.
  4. ``sleek.aot._registry`` (``"models_embedding"``) & ``scripts/warm_aot_cache.py`` registration
     with zero ``cutlass`` or ``torch`` imports.
"""
from __future__ import annotations

import importlib.util
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import sleek
import sleek.aot
import sleek.aot._registry as aot_registry
import sleek.cuda
import sleek.io as sleek_io
import sleek.memory
import sleek.models as sleek_models
from sleek.models import (
    SUPPORTED_ENCODER_MODEL_TYPES,
    BidirectionalEncoder,
    CausalLM,
    CrossEncoderReranker,
    EmbeddingWorkspace,
    EncoderConfig,
    EncoderLayerWeights,
    EncoderWeights,
    EncoderWorkspace,
    InferenceWorkspace,
    SimpleJsonTokenizer,
    TextEmbeddingModel,
    TransformerConfig,
    Weights,
    hf,
    load_lm_head_rows,
)
from sleek.models._embed_cute import list_embedding_aot_specs
from sleek.models.config import detect_model_type, is_encoder_config_dir
from sleek.models.embedding import _format_instruction_text
from sleek.models.reranker import (
    DEFAULT_RERANK_INSTRUCTION,
    DEFAULT_RERANK_SUFFIX,
    DEFAULT_RERANK_SYSTEM_PROMPT,
    _stable_sigmoid,
    format_rerank_body,
    format_rerank_prefix,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Shared Synthetic Helpers (100% CPU, zero GPU, zero torch)
# ---------------------------------------------------------------------------


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> BF16 raw uint16 bits (matching ``sleek.io._cast_host_for_copy``)."""
    u = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rb = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return np.where(is_nan, ((u >> np.uint32(16)) | np.uint32(0x0040)), (u + rb) >> np.uint32(16)).astype(np.uint16)


def _tensor_bf16_bits(t: sleek.Tensor) -> np.ndarray:
    assert t.dtype is sleek.bfloat16
    return np.ascontiguousarray(t.numpy()).view(np.uint16)


def _write_safetensors_file(
    path: Path,
    tensors: dict[str, tuple[str, np.ndarray]],
    *,
    metadata: dict[str, str] | None = None,
    pad_4096: bool = False,
) -> Path:
    """Write a valid safetensors file from ``{name: (st_dtype, raw_numpy_array)}``."""
    entries: dict[str, Any] = {}
    chunks: list[bytes] = []
    off = 0
    for name, (st_dtype, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        entries[name] = {
            "dtype": st_dtype,
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [off, off + len(raw)],
        }
        off += len(raw)
        chunks.append(raw)
    if metadata is not None:
        entries["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    hdr = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    if pad_4096:
        hdr += b" " * ((-(8 + len(hdr))) % 4096)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr)))
        fh.write(hdr)
        for chunk in chunks:
            fh.write(chunk)
    return path


def _write_sharded_safetensors(
    root: Path,
    shards: dict[str, dict[str, tuple[str, np.ndarray]]],
) -> Path:
    """Write a sharded HF safetensors directory with ``model.safetensors.index.json``."""
    root.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {}
    for shard_name, tensors in shards.items():
        _write_safetensors_file(root / shard_name, tensors)
        for key in tensors:
            weight_map[key] = shard_name
    index = {"metadata": {"total_size": 0}, "weight_map": weight_map}
    (root / "model.safetensors.index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    return root


def _tiny_qwen3_cfg(*, tie_word_embeddings: bool = True) -> TransformerConfig:
    return TransformerConfig(
        model_type="qwen3",
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        tie_word_embeddings=tie_word_embeddings,
        qk_norm="rmsnorm_learned",
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )


def _qwen3_06b_cfg(*, tie_word_embeddings: bool = True) -> TransformerConfig:
    return TransformerConfig(
        model_type="qwen3",
        vocab_size=151669,
        hidden_size=1024,
        intermediate_size=3072,
        num_hidden_layers=28,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=32768,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        tie_word_embeddings=tie_word_embeddings,
        qk_norm="rmsnorm_learned",
        bos_token_id=151643,
        eos_token_id=151643,
    )


def _tiny_bert_cfg(*, hidden_size: int = 32, num_heads: int = 4, num_layers: int = 2) -> EncoderConfig:
    return EncoderConfig(
        model_type="bert",
        vocab_size=64,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        intermediate_size=hidden_size * 2,
        max_position_embeddings=32,
        type_vocab_size=2,
        layer_norm_eps=1e-12,
        hidden_act="gelu",
        pad_token_id=0,
        cls_token_id=101,
        sep_token_id=102,
    )


def _bge_small_cfg() -> EncoderConfig:
    return EncoderConfig(
        model_type="bert",
        vocab_size=30522,
        hidden_size=384,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=1536,
        max_position_embeddings=512,
        type_vocab_size=2,
        layer_norm_eps=1e-12,
        hidden_act="gelu",
        pad_token_id=0,
        cls_token_id=101,
        sep_token_id=102,
    )


def _make_causal_ckpt_tensors(
    cfg: TransformerConfig,
    *,
    prefix: str = "model.",
    include_lm_head: bool = False,
    seed: int = 11,
) -> dict[str, tuple[str, np.ndarray]]:
    rng = np.random.default_rng(seed)

    def bf(shape: tuple[int, ...]) -> tuple[str, np.ndarray]:
        return ("BF16", _f32_to_bf16_u16(rng.standard_normal(shape).astype(np.float32) * 0.25))

    tensors: dict[str, tuple[str, np.ndarray]] = {
        f"{prefix}embed_tokens.weight": bf((cfg.vocab_size, cfg.hidden_size)),
        f"{prefix}norm.weight": bf((cfg.hidden_size,)),
    }
    if include_lm_head:
        tensors["lm_head.weight"] = bf((cfg.vocab_size, cfg.hidden_size))
    for i in range(cfg.num_hidden_layers):
        lp = f"{prefix}layers.{i}"
        tensors[f"{lp}.input_layernorm.weight"] = bf((cfg.hidden_size,))
        tensors[f"{lp}.self_attn.q_proj.weight"] = bf((cfg.q_dim, cfg.hidden_size))
        tensors[f"{lp}.self_attn.k_proj.weight"] = bf((cfg.kv_dim, cfg.hidden_size))
        tensors[f"{lp}.self_attn.v_proj.weight"] = bf((cfg.kv_dim, cfg.hidden_size))
        if cfg.has_qkv_bias:
            tensors[f"{lp}.self_attn.q_proj.bias"] = bf((cfg.q_dim,))
            tensors[f"{lp}.self_attn.k_proj.bias"] = bf((cfg.kv_dim,))
            tensors[f"{lp}.self_attn.v_proj.bias"] = bf((cfg.kv_dim,))
        if cfg.has_learned_qk_norm:
            tensors[f"{lp}.self_attn.q_norm.weight"] = bf((cfg.head_dim,))
            tensors[f"{lp}.self_attn.k_norm.weight"] = bf((cfg.head_dim,))
        tensors[f"{lp}.self_attn.o_proj.weight"] = bf((cfg.hidden_size, cfg.q_dim))
        tensors[f"{lp}.post_attention_layernorm.weight"] = bf((cfg.hidden_size,))
        tensors[f"{lp}.{cfg.mlp_key_prefix}.gate_proj.weight"] = bf((cfg.intermediate_size, cfg.hidden_size))
        tensors[f"{lp}.{cfg.mlp_key_prefix}.up_proj.weight"] = bf((cfg.intermediate_size, cfg.hidden_size))
        tensors[f"{lp}.{cfg.mlp_key_prefix}.down_proj.weight"] = bf((cfg.hidden_size, cfg.intermediate_size))
    return tensors


def _make_encoder_ckpt_tensors(
    cfg: EncoderConfig,
    *,
    prefix: str = "",
    legacy_ln: bool = False,
    dtype: str = "F32",
    include_ignored: bool = True,
    seed: int = 23,
) -> dict[str, tuple[str, np.ndarray]]:
    rng = np.random.default_rng(seed)

    def mk(shape: tuple[int, ...]) -> tuple[str, np.ndarray]:
        vals = (rng.standard_normal(shape) * 0.25).astype(np.float32)
        if dtype == "BF16":
            return ("BF16", _f32_to_bf16_u16(vals))
        return ("F32", vals)

    w_suf = "gamma" if legacy_ln else "weight"
    b_suf = "beta" if legacy_ln else "bias"
    h = cfg.hidden_size
    inter = cfg.intermediate_size
    tensors: dict[str, tuple[str, np.ndarray]] = {
        f"{prefix}embeddings.word_embeddings.weight": mk((cfg.vocab_size, h)),
        f"{prefix}embeddings.position_embeddings.weight": mk((cfg.max_position_embeddings, h)),
        f"{prefix}embeddings.token_type_embeddings.weight": mk((cfg.type_vocab_size, h)),
        f"{prefix}embeddings.LayerNorm.{w_suf}": mk((h,)),
        f"{prefix}embeddings.LayerNorm.{b_suf}": mk((h,)),
    }
    for i in range(cfg.num_hidden_layers):
        lp = f"{prefix}encoder.layer.{i}"
        tensors[f"{lp}.attention.self.query.weight"] = mk((h, h))
        tensors[f"{lp}.attention.self.query.bias"] = mk((h,))
        tensors[f"{lp}.attention.self.key.weight"] = mk((h, h))
        tensors[f"{lp}.attention.self.key.bias"] = mk((h,))
        tensors[f"{lp}.attention.self.value.weight"] = mk((h, h))
        tensors[f"{lp}.attention.self.value.bias"] = mk((h,))
        tensors[f"{lp}.attention.output.dense.weight"] = mk((h, h))
        tensors[f"{lp}.attention.output.dense.bias"] = mk((h,))
        tensors[f"{lp}.attention.output.LayerNorm.{w_suf}"] = mk((h,))
        tensors[f"{lp}.attention.output.LayerNorm.{b_suf}"] = mk((h,))
        tensors[f"{lp}.intermediate.dense.weight"] = mk((inter, h))
        tensors[f"{lp}.intermediate.dense.bias"] = mk((inter,))
        tensors[f"{lp}.output.dense.weight"] = mk((h, inter))
        tensors[f"{lp}.output.dense.bias"] = mk((h,))
        tensors[f"{lp}.output.LayerNorm.{w_suf}"] = mk((h,))
        tensors[f"{lp}.output.LayerNorm.{b_suf}"] = mk((h,))
    if include_ignored:
        tensors[f"{prefix}embeddings.position_ids"] = (
            "I64",
            np.arange(cfg.max_position_embeddings, dtype=np.int64).reshape(1, -1),
        )
        tensors[f"{prefix}pooler.dense.weight"] = mk((h, h))
        tensors[f"{prefix}pooler.dense.bias"] = mk((h,))
        tensors["cls.predictions.bias"] = mk((cfg.vocab_size,))
    return tensors


def _cached_snapshot_or_none(repo_id: str) -> Path | None:
    try:
        return hf.resolve_hf_model(repo_id, local_files_only=True)
    except FileNotFoundError:
        return None


# ===========================================================================
# 1. io.py & weights.py & config.py CPU tests
# ===========================================================================


def test_load_safetensors_dir_ignore_keys_exact_glob_predicate_and_i64(tmp_path: Path) -> None:
    w_arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    b_arr = np.array([1.0, -2.0, 3.0], dtype=np.float32)
    pos_ids = np.arange(8, dtype=np.int64).reshape(1, 8)
    pool_w = np.ones((4, 4), dtype=np.float32)
    pool_b = np.zeros((4,), dtype=np.float32)
    cls_b = np.zeros((5,), dtype=np.float32)

    ckpt_dir = tmp_path / "single"
    _write_safetensors_file(
        ckpt_dir / "model.safetensors",
        {
            "encoder.weight": ("F32", w_arr),
            "encoder.bias": ("F32", b_arr),
            "embeddings.position_ids": ("I64", pos_ids),
            "pooler.dense.weight": ("F32", pool_w),
            "pooler.dense.bias": ("F32", pool_b),
            "cls.predictions.bias": ("F32", cls_b),
        },
    )

    # 1) into=None omits matched exact names, globs, and predicates
    loaded_glob = sleek_io.load_safetensors_dir(
        ckpt_dir,
        into=None,
        ignore_keys=("embeddings.position_ids", "pooler.*", "cls.*"),
    )
    assert sorted(loaded_glob) == ["encoder.bias", "encoder.weight"]

    loaded_pred = sleek_io.load_safetensors_dir(
        ckpt_dir,
        into=None,
        ignore_keys=lambda k: k.startswith(("pooler.", "cls.")) or k.endswith(".position_ids"),
    )
    assert sorted(loaded_pred) == ["encoder.bias", "encoder.weight"]

    # 2) into={...} with strict=True & cast_dtypes=False skips I64 ignored keys before strict/dtype checks
    dst = {
        "encoder.weight": sleek.empty((3, 4), dtype=sleek.float32, device="cpu"),
        "encoder.bias": sleek.empty((3,), dtype=sleek.float32, device="cpu"),
    }
    out = sleek_io.load_safetensors_dir(
        ckpt_dir,
        into=dst,
        strict=True,
        cast_dtypes=False,
        ignore_keys=("embeddings.position_ids", "pooler.*", "cls.*"),
    )
    assert out is dst
    np.testing.assert_array_equal(dst["encoder.weight"].numpy(), w_arr)
    np.testing.assert_array_equal(dst["encoder.bias"].numpy(), b_arr)

    # 3) cast_dtypes=True into BF16 targets also skips I64 ignored keys cleanly (I64 would fail float cast if not skipped)
    dst_bf16 = {
        "encoder.weight": sleek.empty((3, 4), dtype=sleek.bfloat16, device="cpu"),
        "encoder.bias": sleek.empty((3,), dtype=sleek.bfloat16, device="cpu"),
    }
    sleek_io.load_safetensors_dir(
        ckpt_dir,
        into=dst_bf16,
        strict=True,
        cast_dtypes=True,
        ignore_keys=lambda name: not name.startswith("encoder."),
    )
    np.testing.assert_array_equal(_tensor_bf16_bits(dst_bf16["encoder.weight"]), _f32_to_bf16_u16(w_arr))

    # 4) Non-ignored extra key still fails loud under strict=True
    with pytest.raises(sleek_io.FlatFileError, match="unexpected tensor"):
        sleek_io.load_safetensors_dir(
            ckpt_dir,
            into=dst,
            strict=True,
            ignore_keys=("embeddings.position_ids", "pooler.*"),
        )

    # 5) Sharded safetensors directory honors ignore_keys across shards
    sharded_dir = tmp_path / "sharded"
    _write_sharded_safetensors(
        sharded_dir,
        {
            "model-00001-of-00002.safetensors": {
                "encoder.weight": ("F32", w_arr),
                "embeddings.position_ids": ("I64", pos_ids),
            },
            "model-00002-of-00002.safetensors": {
                "encoder.bias": ("F32", b_arr),
                "pooler.dense.weight": ("F32", pool_w),
            },
        },
    )
    loaded_sharded = sleek_io.load_safetensors_dir(
        sharded_dir,
        into=None,
        ignore_keys=("embeddings.position_ids", "pooler.*"),
    )
    assert sorted(loaded_sharded) == ["encoder.bias", "encoder.weight"]


def test_load_safetensors_dir_ignore_keys_rejects_bad_types(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt"
    _write_safetensors_file(ckpt_dir / "model.safetensors", {"a": ("F32", np.zeros((2,), dtype=np.float32))})

    with pytest.raises(TypeError, match="ignore_keys"):
        sleek_io.load_safetensors_dir(ckpt_dir, ignore_keys="pooler.*")
    with pytest.raises(TypeError, match="ignore_keys"):
        sleek_io.load_safetensors_dir(ckpt_dir, ignore_keys=b"pooler.*")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ignore_keys"):
        sleek_io.load_safetensors_dir(ckpt_dir, ignore_keys=[123])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="ignore_keys"):
        sleek_io.load_safetensors_dir(ckpt_dir, ignore_keys=42)  # type: ignore[arg-type]


def test_weights_layout_and_allocate_empty_lm_head_flags() -> None:
    untied_cfg = _tiny_qwen3_cfg(tie_word_embeddings=False)
    tied_cfg = _tiny_qwen3_cfg(tie_word_embeddings=True)

    lay_with = Weights.layout_for(untied_cfg)
    lay_no_inc = Weights.layout_for(untied_cfg, include_lm_head=False)
    lay_skip = Weights.layout_for(untied_cfg, skip_lm_head=True)
    lay_consistent_true = Weights.layout_for(untied_cfg, include_lm_head=True, skip_lm_head=False)
    lay_consistent_false = Weights.layout_for(untied_cfg, include_lm_head=False, skip_lm_head=True)

    assert "lm_head.weight" in {r.name for r in lay_with.regions}
    assert "lm_head.weight" not in {r.name for r in lay_no_inc.regions}
    assert lay_no_inc.total == lay_skip.total == lay_consistent_false.total
    assert lay_with.total == lay_consistent_true.total
    assert (lay_with.total - lay_no_inc.total) >= untied_cfg.vocab_size * untied_cfg.hidden_size

    # Tied config: lm_head alias is dropped when include_lm_head=False
    lay_tied_with = Weights.layout_for(tied_cfg, include_lm_head=True)
    lay_tied_without = Weights.layout_for(tied_cfg, include_lm_head=False)
    assert "lm_head.weight" in lay_tied_with.aliases
    assert "lm_head.weight" not in lay_tied_without.aliases

    # Contradictory arguments fail loud
    with pytest.raises(ValueError, match="conflicting arguments"):
        Weights.layout_for(untied_cfg, include_lm_head=True, skip_lm_head=True)
    with pytest.raises(ValueError, match="conflicting arguments"):
        Weights.layout_for(untied_cfg, include_lm_head=False, skip_lm_head=False)
    with pytest.raises(TypeError, match="include_lm_head"):
        Weights.layout_for(untied_cfg, include_lm_head=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="skip_lm_head"):
        Weights.layout_for(untied_cfg, skip_lm_head="yes")  # type: ignore[arg-type]

    # CPU memory planning: allocate_empty(include_lm_head=False) allocates zero lm_head bytes
    with sleek.memory.planning(sleek.memory.preset("rtx5070ti")) as plan_with:
        w_with = Weights.allocate_empty(untied_cfg, device="cuda", include_lm_head=True)
        assert w_with.lm_head is not None
        assert w_with.embed_tokens.is_cuda

    with sleek.memory.planning(sleek.memory.preset("rtx5070ti")) as plan_without:
        w_without = Weights.allocate_empty(untied_cfg, device="cuda", include_lm_head=False)
        assert w_without.lm_head is None
        assert w_without.embed_tokens.is_cuda
        assert plan_without.peak_bytes == w_without.total_bytes
        sharded = Weights.shard_from(w_without, tp_rank=0, tp_world_size=2)
        assert sharded.lm_head is None

    expected_lm_bytes = untied_cfg.vocab_size * untied_cfg.hidden_size * 2
    assert (plan_with.peak_bytes - w_without.total_bytes) >= expected_lm_bytes
    assert not sleek.cuda.is_initialized()


def test_weights_prefix_autodetect_and_strict_lm_head_ignore(tmp_path: Path) -> None:
    cfg_tied = _tiny_qwen3_cfg(tie_word_embeddings=True)
    cfg_untied = _tiny_qwen3_cfg(tie_word_embeddings=False)

    # 1) "model." prefix
    model_dir = tmp_path / "prefixed"
    t_model = _make_causal_ckpt_tensors(cfg_tied, prefix="model.", include_lm_head=False, seed=1)
    _write_safetensors_file(model_dir / "model.safetensors", t_model)
    w_model = Weights.from_safetensors(cfg_tied, model_dir, device="cpu", include_lm_head=False)
    assert w_model.lm_head is None
    np.testing.assert_array_equal(
        _tensor_bf16_bits(w_model.embed_tokens), t_model["model.embed_tokens.weight"][1]
    )
    np.testing.assert_array_equal(
        _tensor_bf16_bits(w_model.layers[0].q_proj), t_model["model.layers.0.self_attn.q_proj.weight"][1]
    )
    np.testing.assert_array_equal(
        _tensor_bf16_bits(w_model.layers[1].q_norm), t_model["model.layers.1.self_attn.q_norm.weight"][1]
    )

    # 2) Bare "" prefix (like Qwen3-Embedding-0.6B)
    bare_dir = tmp_path / "bare"
    t_bare = _make_causal_ckpt_tensors(cfg_tied, prefix="", include_lm_head=False, seed=2)
    _write_safetensors_file(bare_dir / "model.safetensors", t_bare)
    w_bare = Weights.from_safetensors_dir(cfg_tied, bare_dir, device="cpu", skip_lm_head=True)
    assert w_bare.lm_head is None
    np.testing.assert_array_equal(_tensor_bf16_bits(w_bare.embed_tokens), t_bare["embed_tokens.weight"][1])
    np.testing.assert_array_equal(
        _tensor_bf16_bits(w_bare.layers[0].gate_proj), t_bare["layers.0.mlp.gate_proj.weight"][1]
    )

    # 3) Neither prefix -> fail-loud ValueError
    neither_dir = tmp_path / "neither"
    _write_safetensors_file(
        neither_dir / "model.safetensors",
        {"unrelated.weight": ("BF16", np.zeros((4, 4), dtype=np.uint16))},
    )
    with pytest.raises(ValueError, match="cannot detect safetensors key prefix"):
        Weights.from_safetensors(cfg_tied, neither_dir, device="cpu", include_lm_head=False)

    # 4) Both prefixes simultaneously -> fail-loud ValueError
    both_dir = tmp_path / "both"
    t_both = dict(t_model)
    t_both["embed_tokens.weight"] = t_model["model.embed_tokens.weight"]
    _write_safetensors_file(both_dir / "model.safetensors", t_both)
    with pytest.raises(ValueError, match="ambiguous safetensors key prefix"):
        Weights.from_safetensors(cfg_tied, both_dir, device="cpu", include_lm_head=False)

    # 5) Ignoring lm_head.weight when include_lm_head=False while still rejecting genuinely unexpected keys
    with_head_dir = tmp_path / "with_head"
    t_with_head = _make_causal_ckpt_tensors(cfg_untied, prefix="model.", include_lm_head=True, seed=3)
    _write_safetensors_file(with_head_dir / "model.safetensors", t_with_head)
    w_no_head = Weights.from_safetensors(cfg_untied, with_head_dir, device="cpu", include_lm_head=False)
    assert w_no_head.lm_head is None

    # TP=2 also ignores lm_head.weight cleanly when include_lm_head=False
    w_tp = Weights.from_safetensors(
        cfg_untied, with_head_dir, device="cpu", tp_rank=1, tp_world_size=2, include_lm_head=False
    )
    assert w_tp.lm_head is None
    assert w_tp.cfg.num_attention_heads == cfg_untied.num_attention_heads // 2

    # Adding a genuinely unexpected key MUST still fail strict loading for both TP=1 and TP=2
    rogue_dir = tmp_path / "rogue"
    t_rogue = dict(t_with_head)
    t_rogue["rogue.unexpected.weight"] = ("BF16", np.zeros((4,), dtype=np.uint16))
    _write_safetensors_file(rogue_dir / "model.safetensors", t_rogue)
    with pytest.raises(sleek_io.FlatFileError, match="unexpected tensor"):
        Weights.from_safetensors(cfg_untied, rogue_dir, device="cpu", include_lm_head=False)
    with pytest.raises(sleek_io.FlatFileError, match="unexpected tensor"):
        Weights.from_safetensors(
            cfg_untied, rogue_dir, device="cpu", tp_rank=0, tp_world_size=2, include_lm_head=False
        )


@pytest.mark.parametrize("st_dtype", ["BF16", "F16", "F32"])
def test_load_lm_head_rows_single_file_dtypes_no_full_alloc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    st_dtype: str,
) -> None:
    cfg = _tiny_qwen3_cfg(tie_word_embeddings=False)
    rng = np.random.default_rng(100 + len(st_dtype))
    base_f32 = (rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.5).astype(np.float32)

    if st_dtype == "BF16":
        stored = _f32_to_bf16_u16(base_f32)
        expected_u16 = stored
    elif st_dtype == "F16":
        stored = base_f32.astype(np.float16)
        expected_u16 = _f32_to_bf16_u16(stored.astype(np.float32))
    else:
        stored = base_f32
        expected_u16 = _f32_to_bf16_u16(base_f32)

    ckpt_dir = tmp_path / f"single_{st_dtype}"
    _write_safetensors_file(
        ckpt_dir / "model.safetensors",
        {
            "model.embed_tokens.weight": ("BF16", np.zeros((cfg.vocab_size, cfg.hidden_size), dtype=np.uint16)),
            "lm_head.weight": (st_dtype, stored),
        },
    )

    # Prove load_lm_head_rows NEVER loads the entire file into host memory via sleek.io.read
    def _forbid_full_read(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("load_lm_head_rows must seek requested rows without calling sleek.io.read")

    monkeypatch.setattr(sleek_io, "read", _forbid_full_read)

    ids = [5, 0, cfg.vocab_size - 1, 17]
    rows_cpu = load_lm_head_rows(ckpt_dir, cfg, ids, device="cpu")
    assert rows_cpu.dtype is sleek.bfloat16
    assert tuple(rows_cpu.shape) == (len(ids), cfg.hidden_size)
    np.testing.assert_array_equal(_tensor_bf16_bits(rows_cpu), expected_u16[ids])

    # Inside CPU memory planning, verify ONLY [len(ids), hidden_size] BF16 is allocated (never [vocab_size, H])
    with sleek.memory.planning(sleek.memory.preset("rtx5070ti")) as plan:
        rows_dev = load_lm_head_rows(ckpt_dir, cfg, ids, device="cuda")
        assert rows_dev.is_cuda
        assert tuple(rows_dev.shape) == (len(ids), cfg.hidden_size)
        assert plan.peak_bytes == len(ids) * cfg.hidden_size * 2
        assert plan.peak_bytes < cfg.vocab_size * cfg.hidden_size * 2
        np.testing.assert_array_equal(_tensor_bf16_bits(rows_dev.cpu()), expected_u16[ids])


def test_load_lm_head_rows_sharded_tied_fallback_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_untied = _tiny_qwen3_cfg(tie_word_embeddings=False)
    cfg_tied = _tiny_qwen3_cfg(tie_word_embeddings=True)
    rng = np.random.default_rng(77)

    # 1) Sharded untied safetensors across BF16, F16, F32
    def _forbid_full_read(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("load_lm_head_rows must not invoke sleek.io.read")

    monkeypatch.setattr(sleek_io, "read", _forbid_full_read)

    for st_dtype in ("BF16", "F16", "F32"):
        raw_f32 = (rng.standard_normal((cfg_untied.vocab_size, cfg_untied.hidden_size)) * 0.4).astype(np.float32)
        if st_dtype == "BF16":
            stored = _f32_to_bf16_u16(raw_f32)
            want = stored
        elif st_dtype == "F16":
            stored = raw_f32.astype(np.float16)
            want = _f32_to_bf16_u16(stored.astype(np.float32))
        else:
            stored = raw_f32
            want = _f32_to_bf16_u16(raw_f32)

        sdir = tmp_path / f"sharded_{st_dtype}"
        _write_sharded_safetensors(
            sdir,
            {
                "model-00001-of-00002.safetensors": {
                    "model.embed_tokens.weight": ("BF16", np.zeros((cfg_untied.vocab_size, cfg_untied.hidden_size), dtype=np.uint16)),
                },
                "model-00002-of-00002.safetensors": {
                    "lm_head.weight": (st_dtype, stored),
                },
            },
        )
        ids = [3, 42]
        got = load_lm_head_rows(sdir, cfg_untied, ids, device="cpu")
        np.testing.assert_array_equal(_tensor_bf16_bits(got), want[ids])

    # 2) Tied embed_tokens fallback from in-memory tensor (path=None)
    emb_u16 = _f32_to_bf16_u16(rng.standard_normal((cfg_tied.vocab_size, cfg_tied.hidden_size)).astype(np.float32))
    emb_tensor = sleek.from_numpy(emb_u16).view(sleek.bfloat16)
    got_mem = load_lm_head_rows(None, cfg_tied, [11, 2], device="cpu", embed_tokens=emb_tensor)
    np.testing.assert_array_equal(_tensor_bf16_bits(got_mem), emb_u16[[11, 2]])

    # 3) Tied embed_tokens fallback directly from disk (both "model." and bare "" prefix, lm_head absent)
    for tag, pfx in (("prefixed", "model."), ("bare", "")):
        tdir = tmp_path / f"tied_{tag}"
        _write_safetensors_file(
            tdir / "model.safetensors",
            {f"{pfx}embed_tokens.weight": ("BF16", emb_u16)},
        )
        got_disk = load_lm_head_rows(tdir, cfg_tied, [7, 63], device="cpu")
        np.testing.assert_array_equal(_tensor_bf16_bits(got_disk), emb_u16[[7, 63]])

        # Untied config when lm_head.weight is absent also falls back cleanly to embed_tokens
        got_fallback = load_lm_head_rows(tdir, cfg_untied, [7, 63], device="cpu")
        np.testing.assert_array_equal(_tensor_bf16_bits(got_fallback), emb_u16[[7, 63]])

    # 4) Empty token_ids + validation errors
    empty_rows = load_lm_head_rows(None, cfg_tied, [], device="cpu", embed_tokens=emb_tensor)
    assert tuple(empty_rows.shape) == (0, cfg_tied.hidden_size)
    assert empty_rows.dtype is sleek.bfloat16

    with pytest.raises(ValueError, match="out of range"):
        load_lm_head_rows(None, cfg_tied, [cfg_tied.vocab_size], device="cpu", embed_tokens=emb_tensor)
    with pytest.raises(ValueError, match="out of range"):
        load_lm_head_rows(None, cfg_tied, [-1], device="cpu", embed_tokens=emb_tensor)
    with pytest.raises(TypeError, match="integers"):
        load_lm_head_rows(None, cfg_tied, [True], device="cpu", embed_tokens=emb_tensor)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="requires 'path' or 'embed_tokens'"):
        load_lm_head_rows(None, cfg_tied, [0], device="cpu")

    bad_shape_dir = tmp_path / "bad_shape"
    _write_safetensors_file(
        bad_shape_dir / "model.safetensors",
        {"lm_head.weight": ("BF16", np.zeros((4, cfg_untied.hidden_size), dtype=np.uint16))},
    )
    with pytest.raises(sleek_io.FlatFileError, match="lm_head.weight"):
        load_lm_head_rows(bad_shape_dir, cfg_untied, [0], device="cpu")


def test_encoder_config_parsing_detection_and_validation(tmp_path: Path) -> None:
    assert "bert" in SUPPORTED_ENCODER_MODEL_TYPES

    bert_dir = tmp_path / "bert_model"
    bert_dir.mkdir()
    bert_json = {
        "model_type": "bert",
        "vocab_size": 30522,
        "hidden_size": 384,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "intermediate_size": 1536,
        "max_position_embeddings": 512,
        "type_vocab_size": 2,
        "layer_norm_eps": 1e-12,
        "hidden_act": "gelu",
        "pad_token_id": 0,
        "position_embedding_type": "absolute",
    }
    (bert_dir / "config.json").write_text(json.dumps(bert_json), encoding="utf-8")

    cfg = EncoderConfig.from_json(bert_dir)
    cfg_alias = EncoderConfig.from_hf_json(bert_dir / "config.json")
    assert cfg == cfg_alias
    assert cfg.head_dim == 32
    assert cfg.cls_token_id == 101
    assert cfg.sep_token_id == 102
    assert detect_model_type(bert_dir) == "bert"
    assert detect_model_type(bert_dir / "config.json") == "bert"
    assert is_encoder_config_dir(bert_dir) is True

    # Non-encoder config dir
    qwen_dir = tmp_path / "qwen_model"
    qwen_dir.mkdir()
    (qwen_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "pad_token_id": 0,
            }
        ),
        encoding="utf-8",
    )
    assert detect_model_type(qwen_dir) == "qwen3"
    assert is_encoder_config_dir(qwen_dir) is False
    assert is_encoder_config_dir(tmp_path / "nonexistent") is False

    # TransformerConfig.pad_token_id parsing & bool rejection
    qcfg = TransformerConfig.from_hf_json(qwen_dir)
    assert qcfg.pad_token_id == 0
    with pytest.raises(ValueError, match="pad_token_id"):
        TransformerConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            pad_token_id=True,  # type: ignore[arg-type]
        )

    # Absent / invalid model_type in detect_model_type
    no_mt = tmp_path / "no_mt"
    no_mt.mkdir()
    (no_mt / "config.json").write_text(json.dumps({"hidden_size": 32}), encoding="utf-8")
    assert detect_model_type(no_mt) is None
    assert is_encoder_config_dir(no_mt) is False

    bad_mt = tmp_path / "bad_mt"
    bad_mt.mkdir()
    (bad_mt / "config.json").write_text(json.dumps({"model_type": "   "}), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid model_type"):
        detect_model_type(bad_mt)

    # Validation errors on EncoderConfig
    with pytest.raises(ValueError, match="divisible"):
        EncoderConfig(
            vocab_size=100, hidden_size=385, num_hidden_layers=2, num_attention_heads=12, intermediate_size=512
        )
    with pytest.raises(ValueError, match="position_embedding_type"):
        EncoderConfig(
            vocab_size=100,
            hidden_size=384,
            num_hidden_layers=2,
            num_attention_heads=12,
            intermediate_size=512,
            position_embedding_type="relative_key",
        )
    with pytest.raises(ValueError, match="hidden_act"):
        EncoderConfig(
            vocab_size=100,
            hidden_size=384,
            num_hidden_layers=2,
            num_attention_heads=12,
            intermediate_size=512,
            hidden_act="silu",
        )
    with pytest.raises(ValueError, match="unsupported encoder model_type"):
        EncoderConfig(
            vocab_size=100,
            hidden_size=384,
            num_hidden_layers=2,
            num_attention_heads=12,
            intermediate_size=512,
            model_type="deberta",
        )
    with pytest.raises(ValueError, match="positive int"):
        EncoderConfig(
            vocab_size=100, hidden_size=True, num_hidden_layers=2, num_attention_heads=1, intermediate_size=64  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="layer_norm_eps"):
        EncoderConfig(
            vocab_size=100,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=64,
            layer_norm_eps=0.0,
        )
    with pytest.raises(ValueError, match="pad_token_id"):
        EncoderConfig(
            vocab_size=100,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=64,
            pad_token_id=-1,
        )


def test_encoder_weights_prefixes_legacy_ln_ignores_strict_and_planning(tmp_path: Path) -> None:
    cfg = _tiny_bert_cfg()

    # 1) Bare "" prefix with F32 tensors + I64 position_ids + pooler.* + cls.*
    bare_dir = tmp_path / "enc_bare"
    t_bare = _make_encoder_ckpt_tensors(cfg, prefix="", legacy_ln=False, dtype="F32", include_ignored=True, seed=10)
    _write_safetensors_file(bare_dir / "model.safetensors", t_bare)
    w_bare = EncoderWeights.from_safetensors(cfg, bare_dir, device="cpu", cast_dtypes=True)
    assert isinstance(w_bare.layers[0], EncoderLayerWeights)
    np.testing.assert_array_equal(
        _tensor_bf16_bits(w_bare.word_emb),
        _f32_to_bf16_u16(t_bare["embeddings.word_embeddings.weight"][1]),
    )
    np.testing.assert_array_equal(
        _tensor_bf16_bits(w_bare.layers[0].q_proj),
        _f32_to_bf16_u16(t_bare["encoder.layer.0.attention.self.query.weight"][1]),
    )
    np.testing.assert_array_equal(
        _tensor_bf16_bits(w_bare.layers[0].k_bias),
        _f32_to_bf16_u16(t_bare["encoder.layer.0.attention.self.key.bias"][1]),
    )
    np.testing.assert_array_equal(
        _tensor_bf16_bits(w_bare.layers[1].v_proj),
        _f32_to_bf16_u16(t_bare["encoder.layer.1.attention.self.value.weight"][1]),
    )

    # cast_dtypes=False fails loud on F32 checkpoint
    with pytest.raises(sleek_io.FlatFileError, match="expected bfloat16"):
        EncoderWeights.from_safetensors(cfg, bare_dir, device="cpu", cast_dtypes=False)

    # 2) "bert." prefix + legacy LayerNorm.gamma / beta
    bert_leg_dir = tmp_path / "enc_bert_legacy"
    t_leg = _make_encoder_ckpt_tensors(cfg, prefix="bert.", legacy_ln=True, dtype="BF16", include_ignored=True, seed=11)
    _write_safetensors_file(bert_leg_dir / "model.safetensors", t_leg)
    w_leg = EncoderWeights.from_safetensors_dir(cfg, bert_leg_dir, device="cpu", cast_dtypes=False)
    np.testing.assert_array_equal(_tensor_bf16_bits(w_leg.embed_ln_w), t_leg["bert.embeddings.LayerNorm.gamma"][1])
    np.testing.assert_array_equal(_tensor_bf16_bits(w_leg.embed_ln_b), t_leg["bert.embeddings.LayerNorm.beta"][1])
    np.testing.assert_array_equal(
        _tensor_bf16_bits(w_leg.layers[0].attn_ln_w),
        t_leg["bert.encoder.layer.0.attention.output.LayerNorm.gamma"][1],
    )

    # Ambiguous LayerNorm.weight + LayerNorm.gamma -> ValueError
    amb_ln_dir = tmp_path / "enc_amb_ln"
    t_amb_ln = dict(t_leg)
    t_amb_ln["bert.embeddings.LayerNorm.weight"] = t_leg["bert.embeddings.LayerNorm.gamma"]
    _write_safetensors_file(amb_ln_dir / "model.safetensors", t_amb_ln)
    with pytest.raises(ValueError, match="ambiguous LayerNorm"):
        EncoderWeights.from_safetensors(cfg, amb_ln_dir, device="cpu")

    # 3) Ambiguous prefix (both "" and "bert.") & missing prefix
    amb_pfx_dir = tmp_path / "enc_amb_pfx"
    t_amb_pfx = dict(t_leg)
    t_amb_pfx["embeddings.word_embeddings.weight"] = t_leg["bert.embeddings.word_embeddings.weight"]
    _write_safetensors_file(amb_pfx_dir / "model.safetensors", t_amb_pfx)
    with pytest.raises(ValueError, match="ambiguous safetensors key prefix"):
        EncoderWeights.from_safetensors(cfg, amb_pfx_dir, device="cpu")

    no_pfx_dir = tmp_path / "enc_no_pfx"
    _write_safetensors_file(
        no_pfx_dir / "model.safetensors",
        {"foo.weight": ("BF16", np.zeros((4, 4), dtype=np.uint16))},
    )
    with pytest.raises(ValueError, match="cannot detect safetensors key prefix"):
        EncoderWeights.from_safetensors(cfg, no_pfx_dir, device="cpu")

    # 4) Strict rejection of unexpected keys (even with ignored keys present)
    rogue_dir = tmp_path / "enc_rogue"
    t_rogue = dict(t_bare)
    t_rogue["unexpected.head.weight"] = ("F32", np.zeros((4,), dtype=np.float32))
    _write_safetensors_file(rogue_dir / "model.safetensors", t_rogue)
    with pytest.raises(sleek_io.FlatFileError, match="unexpected tensor"):
        EncoderWeights.from_safetensors(cfg, rogue_dir, device="cpu")

    # 5) allocate_empty inside CPU sleek.memory.planning(...)
    with sleek.memory.planning(sleek.memory.preset("rtx5070ti")) as plan:
        w_plan = EncoderWeights.allocate_empty(cfg, device="cuda")
        assert w_plan.word_emb.is_cuda
        assert plan.peak_bytes == w_plan.total_bytes
        assert plan.summary()["fits"] is True
    assert not sleek.cuda.is_initialized()


# ===========================================================================
# 2. EmbeddingWorkspace, EncoderWorkspace & InferenceWorkspace(last_token_only)
# ===========================================================================


def test_qwen3_06b_embedding_vs_inference_workspace_planning() -> None:
    cfg = _qwen3_06b_cfg(tie_word_embeddings=True)
    preset = sleek.memory.preset("rtx5070ti")

    with sleek.memory.planning(preset) as emb_plan:
        w_emb = Weights.allocate_empty(cfg, device="cuda", include_lm_head=False)
        ws_emb = EmbeddingWorkspace.allocate(cfg, max_tokens=2048, max_seq=8192, max_batch=64, device="cuda")
        assert w_emb.lm_head is None
        assert not hasattr(ws_emb, "kv_cache")
        assert not hasattr(ws_emb, "logits")
        emb_summary = emb_plan.summary()
        assert emb_summary["fits"] is True
        # Expect massive headroom (> 13 GiB free on a 16 GiB RTX 5070 Ti)
        assert emb_summary["headroom_bytes"] > 13 << 30
        assert emb_plan.peak_bytes == w_emb.total_bytes + ws_emb.vram_bytes
        assert emb_plan.peak_bytes < 1500 << 20
        assert "KVCache=0 B, logits=0 B" in ws_emb.explain()
        combined_mp = sleek.memory.plan(w_emb.arena, ws_emb, device="rtx5070ti")
        assert combined_mp.fits is True
        assert combined_mp.headroom_bytes is not None and combined_mp.headroom_bytes > 13 << 30

    # Compare against InferenceWorkspace (which allocates KVCache + full [max_prefill, V] logits)
    with sleek.memory.planning(preset) as inf_plan:
        w_inf = Weights.allocate_empty(cfg, device="cuda", include_lm_head=True)
        ws_inf = InferenceWorkspace.allocate(
            cfg, max_seq=8192, max_prefill=2048, device="cuda", last_token_only=False
        )
        assert w_inf.lm_head is not None
        assert len(ws_inf.kv_cache.k) == cfg.num_hidden_layers
        assert tuple(ws_inf.logits.shape) == (2048, cfg.vocab_size)

    # KVCache (~896 MiB) + full logits (~592 MiB) make InferenceWorkspace > 1.4 GiB larger
    assert (inf_plan.peak_bytes - emb_plan.peak_bytes) > 1400 << 20
    assert not sleek.cuda.is_initialized()


def test_bge_small_encoder_memory_planning_under_150_mib() -> None:
    cfg = _bge_small_cfg()
    preset = sleek.memory.preset("rtx5070ti")

    with sleek.memory.planning(preset) as plan:
        w = EncoderWeights.allocate_empty(cfg, device="cuda")
        ws = EncoderWorkspace.allocate(cfg, max_tokens=2048, max_seq=512, max_batch=64, device="cuda")
        assert isinstance(ws, EncoderWorkspace)
        assert ws.lse_buf is None
        assert ws.doc_block_mask is None
        assert w.total_bytes + ws.vram_bytes < 150 << 20
        assert plan.peak_bytes == w.total_bytes + ws.vram_bytes
        assert plan.peak_bytes < 150 << 20
        assert plan.summary()["fits"] is True

    # EmbeddingWorkspace.allocate delegates EncoderConfig cleanly to EncoderWorkspace
    with sleek.memory.planning(preset):
        ws_delegated = EmbeddingWorkspace.allocate(cfg, max_tokens=512, max_seq=512, max_batch=16, device="cuda")
        assert isinstance(ws_delegated, EncoderWorkspace)

    # Encoder with head_dim=64 allocates lse_buf + GpuDocumentBlockMask
    cfg_d64 = _tiny_bert_cfg(hidden_size=128, num_heads=2, num_layers=1)
    assert cfg_d64.head_dim == 64
    with sleek.memory.planning(preset):
        ws_d64 = EncoderWorkspace.allocate(cfg_d64, max_tokens=128, max_seq=32, max_batch=8, device="cuda")
        assert ws_d64.lse_buf is not None
        assert ws_d64.doc_block_mask is not None
        assert "GpuDocumentBlockMask" in ws_d64.explain()


def test_workspace_protocol_spec_bind_vram_bytes_and_explain() -> None:
    q_cfg = _qwen3_06b_cfg(tie_word_embeddings=True)
    e_cfg = _bge_small_cfg()
    preset = sleek.memory.preset("rtx5070ti")

    # Class-level spec() works statically with zero allocations
    q_spec_cls = EmbeddingWorkspace.spec(cfg=q_cfg, max_tokens=2048, max_seq=8192, max_batch=64)
    e_spec_cls = EncoderWorkspace.spec(cfg=e_cfg, max_tokens=2048, max_seq=512, max_batch=64)
    e_spec_via_emb = EmbeddingWorkspace.spec(cfg=e_cfg, max_tokens=2048, max_seq=512, max_batch=64)
    assert isinstance(q_spec_cls, sleek.memory.Layout) and q_spec_cls.total > 0
    assert isinstance(e_spec_cls, sleek.memory.Layout) and e_spec_cls.total > 0
    assert e_spec_via_emb.total == e_spec_cls.total

    with sleek.memory.planning(preset):
        q_ws = EmbeddingWorkspace.allocate(q_cfg, max_tokens=2048, max_seq=8192, max_batch=64, device="cuda")
        e_ws = EncoderWorkspace.allocate(e_cfg, max_tokens=2048, max_seq=512, max_batch=64, device="cuda")

        for ws, cls_layout in ((q_ws, q_spec_cls), (e_ws, e_spec_cls)):
            assert isinstance(ws, sleek.memory.Workspace)
            inst_layout = ws.spec()
            assert isinstance(inst_layout, sleek.memory.Layout)
            assert inst_layout.total == cls_layout.total
            assert ws.vram_bytes > 0

            # slek.memory.plan(...) integrates with Workspace.spec()
            mp = sleek.memory.plan(ws, device="rtx5070ti")
            assert mp.fits is True
            assert mp.total_bytes >= inst_layout.total * 4

            # bind(Region) records externally placed region without error
            reg = sleek.memory.Region(
                name="test_region",
                shape=(inst_layout.total,),
                offset=0,
                extent=inst_layout.total,
                group="workspace",
            )
            ws.bind(reg)
            assert ws._bound_region is reg

            exp = ws.explain()
            assert isinstance(exp, str) and len(exp) > 40
            assert type(ws).__name__ in exp


def test_inference_workspace_last_token_only_saves_over_2gib_and_causal_lm_guard() -> None:
    cfg = _qwen3_06b_cfg(tie_word_embeddings=True)
    preset = sleek.memory.preset("rtx5070ti")

    with sleek.memory.planning(preset) as plan_full:
        ws_full = InferenceWorkspace.allocate(
            cfg, max_seq=8192, max_prefill=8192, device="cuda", last_token_only=False
        )
        assert tuple(ws_full.logits.shape) == (8192, cfg.vocab_size)
        assert ws_full.last_token_only is False

    with sleek.memory.planning(preset) as plan_last:
        ws_last = InferenceWorkspace.allocate(
            cfg, max_seq=8192, max_prefill=8192, device="cuda", last_token_only=True
        )
        assert tuple(ws_last.logits.shape) == (1, cfg.vocab_size)
        assert ws_last.last_token_only is True

        # Capacity guardrail: last_token_only=False with T > 1 fails loud; T == 1 and last_token_only=True pass
        with pytest.raises(ValueError, match="last_token_only=True"):
            CausalLM._validate_prefill_logits_capacity(16, ws_last, last_token_only=False)
        CausalLM._validate_prefill_logits_capacity(1, ws_last, last_token_only=False)
        CausalLM._validate_prefill_logits_capacity(16, ws_last, last_token_only=True)

    saved_bytes = plan_full.peak_bytes - plan_last.peak_bytes
    assert saved_bytes == (8192 - 1) * cfg.vocab_size * 2
    assert saved_bytes > 2 << 30

    # CausalLM rejects weights without lm_head loudly
    tiny_cfg = _tiny_qwen3_cfg(tie_word_embeddings=False)
    w_no_head = Weights.allocate_empty(tiny_cfg, device="cpu", include_lm_head=False)
    assert w_no_head.lm_head is None
    with pytest.raises(ValueError, match="lm_head"):
        CausalLM(tiny_cfg, w_no_head)


# ===========================================================================
# 3. Tokenizer & HF resolver & API validation CPU tests
# ===========================================================================


def _write_synthetic_wordpiece_tokenizer(root: Path, *, use_bert_processing: bool = False) -> Path:
    vocab = {
        "[PAD]": 0,
        "[UNK]": 100,
        "[CLS]": 101,
        "[SEP]": 102,
        "hello": 10,
        "world": 11,
        "play": 12,
        "##ing": 13,
        "cafe": 14,
        ",": 15,
        "!": 16,
        ".": 17,
        "世": 18,
        "界": 19,
        "un": 20,
        "##believ": 21,
        "##able": 22,
    }
    post_proc: dict[str, Any]
    if use_bert_processing:
        post_proc = {"type": "BertProcessing", "sep": ["[SEP]", 102], "cls": ["[CLS]", 101]}
    else:
        post_proc = {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
            ],
            "pair": [
                {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}},
                {"SpecialToken": {"id": "[SEP]", "type_id": 1}},
            ],
            "special_tokens": {
                "[CLS]": {"id": "[CLS]", "ids": [101], "tokens": ["[CLS]"]},
                "[SEP]": {"id": "[SEP]", "ids": [102], "tokens": ["[SEP]"]},
            },
        }

    tok_json = {
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "[PAD]", "special": True},
            {"id": 100, "content": "[UNK]", "special": True},
            {"id": 101, "content": "[CLS]", "special": True},
            {"id": 102, "content": "[SEP]", "special": True},
        ],
        "normalizer": {
            "type": "BertNormalizer",
            "clean_text": True,
            "handle_chinese_chars": True,
            "strip_accents": None,
            "lowercase": True,
        },
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "post_processor": post_proc,
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": True},
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 20,
            "vocab": vocab,
        },
    }
    root.mkdir(parents=True, exist_ok=True)
    tok_path = root / "tokenizer.json"
    tok_path.write_text(json.dumps(tok_json), encoding="utf-8")
    return tok_path


def test_simple_json_tokenizer_wordpiece_normalizer_pretokenizer_and_templates(tmp_path: Path) -> None:
    tok_path = _write_synthetic_wordpiece_tokenizer(tmp_path / "wp_template")
    tok = SimpleJsonTokenizer.from_file(tok_path)

    # BertNormalizer (lowercase, strip accents, clean control/FFFD, CJK isolation) + BertPreTokenizer + ## subwords
    assert tok.encode("Hello, CAFÉ! playing\x00\ufffd", add_special_tokens=True) == [
        101, 10, 15, 14, 16, 12, 13, 102
    ]
    assert tok.encode("Hello, CAFÉ! playing", add_special_tokens=False) == [10, 15, 14, 16, 12, 13]
    assert tok.encode("hello世界 unbelievable", add_special_tokens=True) == [101, 10, 18, 19, 20, 21, 22, 102]

    # Unknown token & max_input_chars_per_word -> whole word [UNK]
    assert tok.encode("xyzzy " + ("a" * 25), add_special_tokens=False) == [100, 100]

    # Empty string with/without specials
    assert tok.encode("", add_special_tokens=True) == [101, 102]
    assert tok.encode("", add_special_tokens=False) == []

    # Pair encoding with TemplateProcessing
    assert tok.encode_pair("Hello", "world!", add_special_tokens=True) == [101, 10, 102, 11, 16, 102]
    assert tok.encode_pair("Hello", "world!", add_special_tokens=False) == [10, 11, 16]

    # WordPiece decoder merges ## subwords and cleans punctuation spacing
    assert tok.decode([101, 10, 15, 12, 13, 16, 102], skip_special_tokens=True) == "hello, playing!"

    # BertProcessing post-processor variant
    bp_tok = SimpleJsonTokenizer.from_file(
        _write_synthetic_wordpiece_tokenizer(tmp_path / "wp_bertproc", use_bert_processing=True)
    )
    assert bp_tok.encode("hello", add_special_tokens=True) == [101, 10, 102]
    assert bp_tok.encode_pair("hello", "world", add_special_tokens=True) == [101, 10, 102, 11, 102]


def test_simple_json_tokenizer_sequence_bytelevel_template_processing(tmp_path: Path) -> None:
    vocab = {
        "h": 0,
        "e": 1,
        "l": 2,
        "o": 3,
        "w": 4,
        "r": 5,
        "d": 6,
        "Ġ": 7,
        "he": 8,
        "ll": 9,
        "hello": 10,
        "Ġworld": 11,
        "world": 12,
    }
    tok_json = {
        "version": "1.0",
        "added_tokens": [
            {"id": 151643, "content": "<|endoftext|>", "special": True},
        ],
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": r" ?\p{L}+| ?\p{N}+"},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
            ],
        },
        "post_processor": {
            "type": "Sequence",
            "processors": [
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
                {
                    "type": "TemplateProcessing",
                    "single": [
                        {"Sequence": {"id": "A", "type_id": 0}},
                        {"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}},
                    ],
                    "pair": [
                        {"Sequence": {"id": "A", "type_id": 0}},
                        {"Sequence": {"id": "B", "type_id": 0}},
                        {"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}},
                    ],
                    "special_tokens": {
                        "<|endoftext|>": {"id": "<|endoftext|>", "ids": [151643], "tokens": ["<|endoftext|>"]},
                    },
                },
            ],
        },
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": [
                "h e",
                "l l",
                "he ll",
                "hell o",
                "w o",
                "wo r",
                "wor l",
                "worl d",
                "Ġ world",
            ],
        },
    }
    # Add intermediate merged tokens so BPE merges reach "hello" and "Ġworld"
    tok_json["model"]["vocab"].update({"hell": 13, "wo": 14, "wor": 15, "worl": 16})
    p = tmp_path / "bpe_seq" / "tokenizer.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(tok_json), encoding="utf-8")

    tok = SimpleJsonTokenizer.from_file(p)
    assert tok.encode("hello world", add_special_tokens=True) == [10, 11, 151643]
    assert tok.encode("hello world", add_special_tokens=False) == [10, 11]
    assert tok.encode_pair("hello", "world", add_special_tokens=True) == [10, 12, 151643]
    assert tok.encode_pair("hello", "world", add_special_tokens=False) == [10, 12]
    assert tok.decode([10, 11, 151643], skip_special_tokens=True) == "hello world"


def test_hf_resolver_modules_and_pooling_synthetic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Build synthetic HF cache with two snapshots: partial (config-only) vs complete (config + safetensors)
    hub_root = tmp_path / "hf_home" / "hub"
    repo_dir = hub_root / "models--Acme--TestEmbed"
    snap_partial = repo_dir / "snapshots" / "aaa111"
    snap_full = repo_dir / "snapshots" / "bbb222"
    snap_partial.mkdir(parents=True)
    snap_full.mkdir(parents=True)

    (snap_partial / "config.json").write_text(json.dumps({"model_type": "bert"}), encoding="utf-8")
    (snap_full / "config.json").write_text(json.dumps({"model_type": "bert"}), encoding="utf-8")
    _write_safetensors_file(
        snap_full / "model.safetensors",
        {"a": ("F32", np.zeros((2,), dtype=np.float32))},
    )
    (snap_full / "modules.json").write_text(
        json.dumps(
            [
                {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
                {"idx": 1, "name": "1", "path": "custom_pool", "type": "sentence_transformers.models.Pooling"},
                {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"},
            ]
        ),
        encoding="utf-8",
    )
    (snap_full / "custom_pool").mkdir()
    (snap_full / "custom_pool" / "config.json").write_text(
        json.dumps({"word_embedding_dimension": 384, "pooling_mode_cls_token": True}),
        encoding="utf-8",
    )
    (repo_dir / "refs").mkdir(parents=True)
    (repo_dir / "refs" / "main").write_text("aaa111\n", encoding="utf-8")

    # Direct local path
    assert hf.resolve_hf_model(snap_full, local_files_only=True) == snap_full

    # Cache lookup prefers complete safetensors snapshot over config-only ref snapshot
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    assert hf.resolve_hf_model("Acme/TestEmbed", local_files_only=True) == snap_full
    assert hf.resolve_hf_model("Acme/TestEmbed", local_files_only=True, cache_dir=tmp_path / "hf_home") == snap_full
    assert hf.resolve_hf_model("Acme/TestEmbed", local_files_only=True, cache_dir=hub_root) == snap_full

    # read_modules_json & read_pooling_config via modules.json custom path
    mods = hf.read_modules_json("Acme/TestEmbed", local_files_only=True)
    assert mods is not None and len(mods) == 3
    pcfg = hf.read_pooling_config("Acme/TestEmbed", local_files_only=True)
    assert pcfg == {"word_embedding_dimension": 384, "pooling_mode_cls_token": True}

    # Fallback to 1_Pooling/config.json when modules.json is absent
    fallback_dir = tmp_path / "fallback_pool"
    (fallback_dir / "1_Pooling").mkdir(parents=True)
    (fallback_dir / "1_Pooling" / "config.json").write_text(
        json.dumps({"pooling_mode_lasttoken": True, "word_embedding_dimension": 1024}),
        encoding="utf-8",
    )
    assert hf.read_modules_json(fallback_dir) is None
    assert hf.read_pooling_config(fallback_dir) == {"pooling_mode_lasttoken": True, "word_embedding_dimension": 1024}

    # Absent pooling config returns None; malformed JSON raises ValueError
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    assert hf.read_modules_json(empty_dir) is None
    assert hf.read_pooling_config(empty_dir) is None

    bad_mod_dir = tmp_path / "bad_mod"
    bad_mod_dir.mkdir()
    (bad_mod_dir / "modules.json").write_text(json.dumps({"not": "a list"}), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON list"):
        hf.read_modules_json(bad_mod_dir)

    bad_pool_dir = tmp_path / "bad_pool"
    (bad_pool_dir / "1_Pooling").mkdir(parents=True)
    (bad_pool_dir / "1_Pooling" / "config.json").write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        hf.read_pooling_config(bad_pool_dir)

    # Validation & default ignore patterns
    with pytest.raises(TypeError, match="ignore_patterns"):
        hf.resolve_hf_model("Acme/TestEmbed", local_files_only=True, ignore_patterns="*.bin")
    with pytest.raises(TypeError, match="ignore_patterns"):
        hf.resolve_hf_model("Acme/TestEmbed", local_files_only=True, ignore_patterns=b"*.bin")  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError, match="Could not resolve"):
        hf.resolve_hf_model("Acme/DoesNotExist", local_files_only=True, cache_dir=tmp_path / "empty_cache")
    assert "*.bin" in hf.DEFAULT_HF_IGNORE_PATTERNS
    assert "onnx/*" in hf.DEFAULT_HF_IGNORE_PATTERNS
    assert "modules.json" not in hf.DEFAULT_HF_IGNORE_PATTERNS


_QWEN3_EMB_SNAP = _cached_snapshot_or_none("Qwen/Qwen3-Embedding-0.6B")
_QWEN3_RERANK_SNAP = _cached_snapshot_or_none("Qwen/Qwen3-Reranker-0.6B")
_BGE_SMALL_SNAP = _cached_snapshot_or_none("BAAI/bge-small-en-v1.5")


@pytest.mark.skipif(_QWEN3_EMB_SNAP is None, reason="Qwen/Qwen3-Embedding-0.6B not cached in HF_HOME")
def test_cached_qwen3_embedding_snapshot_cpu() -> None:
    snap = hf.resolve_hf_model("Qwen/Qwen3-Embedding-0.6B", local_files_only=True)
    assert is_encoder_config_dir(snap) is False
    cfg = TransformerConfig.from_hf_json(snap)
    assert cfg.model_type == "qwen3"
    assert cfg.hidden_size == 1024
    assert cfg.vocab_size == 151669
    assert cfg.eos_token_id == 151643

    mods = hf.read_modules_json(snap)
    assert mods is not None and len(mods) == 3
    pcfg = hf.read_pooling_config(snap)
    assert pcfg is not None and pcfg.get("pooling_mode_lasttoken") is True

    tok = SimpleJsonTokenizer.from_pretrained(snap, local_files_only=True)
    ids_with = tok.encode("hello world", add_special_tokens=True)
    ids_without = tok.encode("hello world", add_special_tokens=False)
    assert ids_with[-1] == 151643
    assert ids_without == ids_with[:-1]


@pytest.mark.skipif(_QWEN3_RERANK_SNAP is None, reason="Qwen/Qwen3-Reranker-0.6B not cached in HF_HOME")
def test_cached_qwen3_reranker_snapshot_cpu() -> None:
    snap = hf.resolve_hf_model("Qwen/Qwen3-Reranker-0.6B", local_files_only=True)
    assert is_encoder_config_dir(snap) is False
    cfg = TransformerConfig.from_hf_json(snap)
    assert cfg.model_type == "qwen3"
    assert cfg.eos_token_id == 151645

    mods = hf.read_modules_json(snap)
    assert mods is not None and len(mods) == 2
    assert hf.read_pooling_config(snap) is None

    tok = SimpleJsonTokenizer.from_pretrained(snap, local_files_only=True)
    assert tok.encode("yes", add_special_tokens=False) == [9693]
    assert tok.encode("no", add_special_tokens=False) == [2152]


@pytest.mark.skipif(_BGE_SMALL_SNAP is None, reason="BAAI/bge-small-en-v1.5 not cached in HF_HOME")
def test_cached_bge_small_snapshot_cpu() -> None:
    snap = hf.resolve_hf_model("BAAI/bge-small-en-v1.5", local_files_only=True)
    assert is_encoder_config_dir(snap) is True
    cfg = EncoderConfig.from_json(snap)
    assert cfg.model_type == "bert"
    assert cfg.hidden_size == 384
    assert cfg.num_hidden_layers == 12
    assert cfg.head_dim == 32

    mods = hf.read_modules_json(snap)
    assert mods is not None and len(mods) == 3
    pcfg = hf.read_pooling_config(snap)
    assert pcfg is not None and pcfg.get("pooling_mode_cls_token") is True

    tok = SimpleJsonTokenizer.from_pretrained(snap, local_files_only=True)
    single = tok.encode("What is Sleek?", add_special_tokens=True)
    assert single[0] == 101 and single[-1] == 102
    pair = tok.encode_pair("What is Sleek?", "Blackwell kernel framework.", add_special_tokens=True)
    assert pair[0] == 101 and pair[-1] == 102 and pair.count(102) == 2


class _StubTokenizer:
    """Deterministic char/word-level tokenizer for pure-Python helper tests."""

    def __init__(self, *, append_id: int | None = None, prefix_id: int | None = None) -> None:
        self._append_id = append_id
        self._prefix_id = prefix_id

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        ids = [10 + (ord(ch) % 40) for ch in text]
        if add_special_tokens:
            if self._prefix_id is not None:
                ids = [self._prefix_id] + ids
            if self._append_id is not None:
                ids = ids + [self._append_id]
        return ids


def test_text_embedding_model_helpers_truncation_and_validation() -> None:
    # 1) Instruction formatting
    assert _format_instruction_text("cats", None, is_encoder=False) == "cats"
    assert (
        _format_instruction_text("cats", "Find docs", is_encoder=False)
        == "Instruct: Find docs\nQuery:cats"
    )
    assert _format_instruction_text("cats", "", is_encoder=True) == "cats"
    assert _format_instruction_text("cats", "Represent: ", is_encoder=True) == "Represent: cats"
    assert _format_instruction_text("cats", "Represent:", is_encoder=True) == "Represent: cats"
    with pytest.raises(TypeError, match="instruction"):
        _format_instruction_text("cats", 123, is_encoder=False)  # type: ignore[arg-type]

    # Build meta-device causal and encoder TextEmbeddingModel instances (100% CPU, 0 VRAM)
    q_cfg = _tiny_qwen3_cfg(tie_word_embeddings=True)
    q_w = Weights.allocate_empty(q_cfg, device="meta", include_lm_head=False)
    q_ws = EmbeddingWorkspace.allocate(q_cfg, max_tokens=32, max_seq=16, max_batch=8, device="meta")
    q_tok = _StubTokenizer(append_id=None)
    q_model = TextEmbeddingModel(q_cfg, q_w, q_ws, tokenizer=q_tok, default_pooling="last_token")

    # 2) Causal EOS-preserving truncation vs pre-tokenized no-mutation
    eos = q_cfg.eos_token_id
    # Raw text shorter than max_length gets EOS appended under last_token pooling
    seqs_short = q_model._prepare_token_sequences(
        "abcd", pooling="last_token", max_length=10, instruction=None, add_eos=None
    )
    assert len(seqs_short) == 1 and len(seqs_short[0]) == 5 and seqs_short[0][-1] == eos

    # Raw text longer than max_length truncates to [..., eos] preserving EOS at final slot
    seqs_trunc = q_model._prepare_token_sequences(
        "abcdefghijklmnop", pooling="last_token", max_length=6, instruction=None, add_eos=None
    )
    assert len(seqs_trunc[0]) == 6 and seqs_trunc[0][-1] == eos

    # Mean pooling or add_eos=False does NOT append EOS
    seqs_mean = q_model._prepare_token_sequences(
        "abcd", pooling="mean", max_length=10, instruction=None, add_eos=None
    )
    assert seqs_mean[0][-1] != eos and len(seqs_mean[0]) == 4
    seqs_no_eos = q_model._prepare_token_sequences(
        "abcd", pooling="last_token", max_length=10, instruction=None, add_eos=False
    )
    assert seqs_no_eos[0][-1] != eos and len(seqs_no_eos[0]) == 4

    # Pre-tokenized sequences are NEVER mutated (no EOS appended) unless add_eos=True
    pre_in = [[5, 6, 7], [8, 9]]
    pre_out = q_model._prepare_token_sequences(
        pre_in, pooling="last_token", max_length=10, instruction=None, add_eos=None
    )
    assert pre_out == [[5, 6, 7], [8, 9]]
    pre_with_eos = q_model._prepare_token_sequences(
        pre_in, pooling="last_token", max_length=10, instruction=None, add_eos=True
    )
    assert pre_with_eos == [[5, 6, 7, eos], [8, 9, eos]]

    # Pre-tokenized + instruction raises ValueError
    with pytest.raises(ValueError, match="instruction"):
        q_model._prepare_token_sequences(
            [[5, 6]], pooling="last_token", max_length=10, instruction="Search", add_eos=None
        )
    # Out-of-range token IDs, bool tokens, mixed inputs, and sequence > workspace.max_seq raise loudly
    with pytest.raises(ValueError, match="out of range"):
        q_model._prepare_token_sequences(
            [[q_cfg.vocab_size]], pooling="last_token", max_length=10, instruction=None, add_eos=None
        )
    with pytest.raises(TypeError, match="token ID must be an int"):
        q_model._prepare_token_sequences(
            [[True, 1]], pooling="last_token", max_length=10, instruction=None, add_eos=None  # type: ignore[list-item]
        )
    with pytest.raises(TypeError, match="mixed input types"):
        q_model._prepare_token_sequences(
            ["hi", [1, 2]], pooling="last_token", max_length=10, instruction=None, add_eos=None  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="max_seq"):
        q_model._prepare_token_sequences(
            [[1] * 17], pooling="last_token", max_length=32, instruction=None, add_eos=None
        )

    # 3) Encoder [SEP]-preserving truncation
    e_cfg_small_vocab = EncoderConfig(
        vocab_size=200,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=32,
        cls_token_id=101,
        sep_token_id=102,
    )
    e_w = EncoderWeights.allocate_empty(e_cfg_small_vocab, device="meta")
    e_ws = EncoderWorkspace.allocate(e_cfg_small_vocab, max_tokens=32, max_seq=16, max_batch=8, device="meta")
    e_model = TextEmbeddingModel(
        e_cfg_small_vocab,
        e_w,
        e_ws,
        tokenizer=_StubTokenizer(prefix_id=101, append_id=102),
        default_pooling="cls",
    )
    e_trunc = e_model._prepare_token_sequences(
        "abcdefghijklmnop", pooling="cls", max_length=6, instruction=None, add_eos=None
    )
    assert len(e_trunc[0]) == 6 and e_trunc[0][0] == 101 and e_trunc[0][-1] == 102

    # 4) encode() API validation (pooling / dim / dtype / out / empty batch)
    empty_res = q_model.encode([], dim=16)
    assert isinstance(empty_res, np.ndarray) and empty_res.shape == (0, 16) and empty_res.dtype == np.float32

    for bad_pool in ("max", "avg", "invalid"):
        with pytest.raises(ValueError, match="pooling"):
            q_model.encode([], pooling=bad_pool)
    for bad_dim in (0, -4, True, q_cfg.hidden_size + 1, "16"):
        with pytest.raises(ValueError, match="dim"):
            q_model.encode([], dim=bad_dim)  # type: ignore[arg-type]
    for bad_dt in ("float16", "int8", sleek.int32):
        with pytest.raises(ValueError, match="dtype"):
            q_model.encode([], dtype=bad_dt)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="out="):
        q_model.encode([], return_device=False, out=sleek.empty((0, q_cfg.hidden_size), dtype=sleek.float32))
    with pytest.raises(ValueError, match="max_length"):
        q_model.encode([], max_length=0)
    with pytest.raises(ValueError, match="batch_size"):
        q_model.encode([], batch_size=0)

    # Constructor validation
    with pytest.raises(ValueError, match="default_pooling"):
        TextEmbeddingModel(q_cfg, q_w, q_ws, default_pooling="bogus")
    with pytest.raises(TypeError, match="EmbeddingWorkspace"):
        TextEmbeddingModel(q_cfg, q_w, e_ws)

    # BidirectionalEncoder pure-Python validation (meta device, zero CUDA)
    enc = BidirectionalEncoder(e_cfg_small_vocab, e_w, e_ws)
    enc_empty = enc.encode_token_ids([], dim=16)
    assert isinstance(enc_empty, np.ndarray) and enc_empty.shape == (0, 16) and enc_empty.dtype == np.float32
    with pytest.raises(ValueError, match="unsupported pooling"):
        enc.encode_token_ids([], pooling="bogus")
    with pytest.raises(ValueError, match="exceeds hidden_size"):
        enc.encode_token_ids([], dim=e_cfg_small_vocab.hidden_size + 1)
    with pytest.raises(ValueError, match="unsupported output dtype"):
        enc.encode_token_ids([], dtype="float16")
    with pytest.raises(ValueError, match="token_type_seqs length"):
        enc.encode_token_ids([[1, 2]], token_type_seqs=[[0, 0], [0, 0]])
    with pytest.raises(ValueError, match="token ID outside"):
        enc.encode_token_ids([[e_cfg_small_vocab.vocab_size]])


def test_cross_encoder_reranker_helpers_truncation_scoring_and_validation() -> None:
    # 1) Prompt formatters & stable sigmoid
    pref = format_rerank_prefix()
    assert pref.startswith("<|im_start|>system\n") and DEFAULT_RERANK_SYSTEM_PROMPT in pref
    assert pref.endswith("<|im_start|>user\n")
    body = format_rerank_body("what is sleek?", "a blackwell framework")
    assert body == (
        f"<Instruct>: {DEFAULT_RERANK_INSTRUCTION}\n"
        "<Query>: what is sleek?\n"
        "<Document>: a blackwell framework"
    )
    sig = _stable_sigmoid(np.array([-1000.0, 0.0, 1000.0], dtype=np.float64))
    assert sig.dtype == np.float32
    assert np.all(np.isfinite(sig))
    assert sig[0] == 0.0 and sig[1] == pytest.approx(0.5) and sig[2] == 1.0

    # 2) Build a lightweight CPU stub backbone to test CrossEncoderReranker pure-Python & scoring logic
    cfg = TransformerConfig(
        model_type="qwen3",
        vocab_size=256,
        hidden_size=4,
        intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=2,
        max_position_embeddings=256,
        qk_norm="rmsnorm_learned",
    )

    class _StubBackbone:
        is_encoder = False
        config = cfg
        device = "cpu"
        model_dir = None
        vram_bytes = 0

        def __init__(self, tok: Any) -> None:
            self.tokenizer = tok
            self.workspace = type("_WS", (), {"max_seq": 64})()
            self.last_token_id_seqs: list[list[int]] = []

        def encode(self, token_id_seqs: list[list[int]], **kwargs: Any) -> np.ndarray:
            assert kwargs["pooling"] == "last_token"
            assert kwargs["normalize"] is False
            assert kwargs["add_eos"] is False
            self.last_token_id_seqs = list(token_id_seqs)
            # Encode deterministic hidden vectors proportional to sequence index & length
            out = np.zeros((len(token_id_seqs), cfg.hidden_size), dtype=np.float32)
            for idx, seq in enumerate(token_id_seqs):
                out[idx] = np.array([1.0, float(idx - 1), 0.5, float(len(seq)) * 0.01], dtype=np.float32)
            return out

    tok = _StubTokenizer(append_id=None)
    backbone = _StubBackbone(tok)
    head_np = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],  # no_token row
            [0.0, 2.0, 0.0, 0.0],   # yes_token row -> diff = 3.0 * hidden[:, 1]
        ],
        dtype=np.float32,
    )
    head_rows = sleek.from_numpy(head_np)
    rr = CrossEncoderReranker(
        backbone,  # type: ignore[arg-type]
        head_rows,
        yes_token_id=200,
        no_token_id=100,
        prefix_text="PRE",
        suffix_text="SUF",
    )

    # Prefix + suffix preserving truncation
    assert rr.prefix_token_ids == tuple(tok.encode("PRE", add_special_tokens=False))
    assert rr.suffix_token_ids == tuple(tok.encode("SUF", add_special_tokens=False))
    assert rr.format_pair("q", "d", instruction="inst") == "PRE<Instruct>: inst\n<Query>: q\n<Document>: dSUF"

    tight = rr.tokenize_pair("query", "x" * 200, instruction="inst", max_length=12)
    assert len(tight) == 12
    assert tuple(tight[: len(rr.prefix_token_ids)]) == rr.prefix_token_ids
    assert tuple(tight[-len(rr.suffix_token_ids) :]) == rr.suffix_token_ids

    # Even when max_length < len(prefix) + len(suffix), prefix + suffix stay 100% intact (body_budget=0)
    tiny_budget = rr.tokenize_pair("query", "doc", instruction="inst", max_length=2)
    assert tuple(tiny_budget) == rr.prefix_token_ids + rr.suffix_token_ids

    # Exact scoring & rerank ordering
    docs = ["doc0", "doc1", "doc2"]
    logits = rr.score("q", docs, return_logits=True)
    probs = rr.score("q", docs, return_logits=False)
    # hidden[:, 1] = [-1, 0, +1] -> logit_diff = [-3.0, 0.0, +3.0]
    np.testing.assert_allclose(logits, np.array([-3.0, 0.0, 3.0], dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(probs, _stable_sigmoid(logits), atol=1e-6)

    ranked_all = rr.rerank("q", docs)
    assert [idx for idx, _ in ranked_all] == [2, 1, 0]
    assert rr.rerank("q", docs, top_k=2) == ranked_all[:2]
    assert rr.rerank("q", docs, top_k=0) == []
    assert rr.score_pairs([]).shape == (0,)
    assert rr.score_pairs([]).dtype == np.float32

    # Validation errors
    enc_backbone = type("_EncBB", (), {"is_encoder": True, "config": _tiny_bert_cfg(), "tokenizer": tok})()
    with pytest.raises(ValueError, match="causal decoder backbone"):
        CrossEncoderReranker(enc_backbone, head_rows, yes_token_id=2, no_token_id=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="distinct"):
        CrossEncoderReranker(backbone, head_rows, yes_token_id=5, no_token_id=5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="head_rows shape"):
        CrossEncoderReranker(
            backbone, sleek.empty((3, cfg.hidden_size), dtype=sleek.float32), yes_token_id=2, no_token_id=1  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="floating-point"):
        CrossEncoderReranker(
            backbone, sleek.empty((2, cfg.hidden_size), dtype=sleek.int32), yes_token_id=2, no_token_id=1  # type: ignore[arg-type]
        )
    no_tok_bb = _StubBackbone(None)
    with pytest.raises(ValueError, match="requires a tokenizer"):
        CrossEncoderReranker(no_tok_bb, head_rows, yes_token_id=2, no_token_id=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="pairs"):
        rr.score_pairs("not pairs")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="documents"):
        rr.score("q", "not a list of docs")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="top_k"):
        rr.rerank("q", docs, top_k=-1)
    assert DEFAULT_RERANK_SUFFIX.endswith("</think>\n\n")


def test_public_exports_and_import_sleek_stdlib_only() -> None:
    expected_exports = (
        "BidirectionalEncoder",
        "CrossEncoderReranker",
        "EmbeddingWorkspace",
        "EncoderConfig",
        "EncoderLayerWeights",
        "EncoderWeights",
        "EncoderWorkspace",
        "SUPPORTED_ENCODER_MODEL_TYPES",
        "TextEmbeddingModel",
        "embedding",
        "encoder",
        "load_lm_head_rows",
        "reranker",
    )
    exported = set(sleek_models.__all__)
    listed_dir = set(dir(sleek_models))
    for name in expected_exports:
        assert name in exported, f"{name!r} missing from sleek.models.__all__"
        assert name in listed_dir, f"{name!r} missing from dir(sleek.models)"
        assert getattr(sleek_models, name) is not None

    # Verify ``import sleek`` in a fresh torch-blocked subprocess loads ONLY stdlib / builtins / sleek
    probe = (
        "import json, sys; "
        "import sleek; "
        "loaded = sorted(sys.modules); "
        "forbidden = [m for m in ('numpy', 'torch', 'cutlass', 'tokenizers', 'sleek.models', "
        "'sleek.models.embedding', 'sleek.models.encoder', 'sleek.models.reranker', "
        "'sleek.models._embed_cute') if m in sys.modules]; "
        "non_stdlib = [m for m in loaded if m.split('.', 1)[0] not in sys.stdlib_module_names "
        "and m.split('.', 1)[0] not in sys.builtin_module_names "
        "and m.split('.', 1)[0] not in ('sleek', '__main__', '_frozen_importlib', '_frozen_importlib_external') "
        "and not m.startswith('_pytest')]; "
        "print(json.dumps({'forbidden': forbidden, 'non_stdlib': non_stdlib}))"
    )
    env = dict(os.environ)
    env["SLEEK_DSL_BLOCK"] = "torch"
    env["CUDA_VISIBLE_DEVICES"] = ""
    res = subprocess.run(
        [sys.executable, "-S", "-c", f"import sys; sys.path.insert(0, {str(REPO_ROOT / 'python')!r}); {probe}"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    payload = json.loads(res.stdout.strip())
    assert payload["forbidden"] == [], f"import sleek eagerly loaded forbidden modules: {payload['forbidden']}"
    assert payload["non_stdlib"] == [], f"import sleek loaded non-stdlib modules: {payload['non_stdlib']}"


# ===========================================================================
# 4. AOT registry & scripts/warm_aot_cache.py registration test
# ===========================================================================


def _load_warm_aot_cache_module() -> Any:
    script_path = REPO_ROOT / "scripts" / "warm_aot_cache.py"
    spec = importlib.util.spec_from_file_location("_sleek_warm_aot_cache_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_aot_registry_and_warm_aot_cache_embedding_registration() -> None:
    # 1) "models_embedding" is registered in sleek.aot._registry
    registered_names = {e.name for e in sleek.aot.list_registered()}
    assert "models_embedding" in registered_names
    entry = aot_registry._REGISTRY["models_embedding"]
    assert entry.module == "sleek.models._embed_cute"
    assert entry.specs_attr == "list_embedding_aot_specs"
    assert entry.precompile_attr == "precompile_embedding_kernels"

    expected_qualnames = [
        "make_qkv_qknorm_rope_varlen_kernel",
        "make_swiglu_packed_kernel",
        "make_pool_slice_l2norm_kernel",
        "make_pool_slice_l2norm_kernel",
        "make_varlen_gqa_attn_kernel",
        "make_encoder_embed_layernorm_kernel",
    ]
    expected_name_prefixes = [
        "sleek_embed_qkv_qknorm_rope_varlen",
        "sleek_embed_swiglu_packed",
        "sleek_embed_pool_slice_l2norm_f32",
        "sleek_embed_pool_slice_l2norm_bf16",
        "sleek_embed_varlen_gqa_attn",
        "sleek_embed_encoder_embed_layernorm",
    ]

    for target in ("sm_120a", "sm_100f", "sm_103f"):
        direct_specs = list_embedding_aot_specs(target)
        reg_specs = sleek.aot.list_specs(["models_embedding"], target=target)
        assert len(direct_specs) == 6
        assert len(reg_specs) == 6
        assert [s["qualname"] for s in direct_specs] == expected_qualnames
        assert [s["qualname"] for s in reg_specs] == expected_qualnames
        for sp, pfx in zip(direct_specs, expected_name_prefixes, strict=True):
            assert sp["mod_name"] == "sleek.models._embed_cute"
            assert sp["target"] == target
            assert sp["allow_spill"] is False
            assert sp["name"].startswith(pfx)

    # 2) scripts/warm_aot_cache.py registers "embedding" suite and collects all 6 specs per target
    warm_mod = _load_warm_aot_cache_module()
    assert "embedding" in warm_mod.ALL_SUITES
    inferred = warm_mod.infer_suites_from_paths(["tests/models/test_embedding_cpu.py"])
    assert "embedding" in inferred
    collected = warm_mod.collect_aot_specs(suites=("embedding",), targets=("sm_120a", "sm_100f", "sm_103f"))
    assert len(collected) == 18

    # 3) Clean subprocess verification: zero cutlass or torch imports when listing specs
    probe = (
        "import importlib.util, json, sys; "
        "from pathlib import Path; "
        "import sleek.aot, sleek.aot._registry; "
        "from sleek.models._embed_cute import list_embedding_aot_specs; "
        "s1 = sleek.aot.list_specs(['models_embedding'], target='sm_120a'); "
        "s2 = list_embedding_aot_specs('sm_120a'); "
        f"sp = importlib.util.spec_from_file_location('_w', {str(REPO_ROOT / 'scripts' / 'warm_aot_cache.py')!r}); "
        "wm = importlib.util.module_from_spec(sp); sp.loader.exec_module(wm); "
        "s3 = wm.collect_aot_specs(suites=('embedding',), targets=('sm_120a',)); "
        "bad = [m for m in sys.modules if m == 'cutlass' or m.startswith('cutlass.') "
        "or m == 'torch' or m.startswith('torch.')]; "
        "print(json.dumps({'counts': [len(s1), len(s2), len(s3)], 'bad': bad}))"
    )
    env = dict(os.environ)
    env["SLEEK_DSL_BLOCK"] = "torch"
    env["CUDA_VISIBLE_DEVICES"] = ""
    res = subprocess.run(
        [sys.executable, "-c", probe],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    out = json.loads(res.stdout.strip())
    assert out["counts"] == [6, 6, 6]
    assert out["bad"] == [], f"listing embedding AOT specs imported forbidden modules: {out['bad']}"


# ===========================================================================
# 5. Pass v1 Adversarial Regression Tests
# ===========================================================================


def test_regression_path_traversal_malformed_json_blob_symlinks_and_revision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    enc_cfg = _tiny_bert_cfg()

    # 1) io.py & encoder.py: reject path traversal, absolute paths, NUL, non-str shards, malformed/non-dict index.json
    bad_indices: list[tuple[str, str]] = [
        ("traversal_dotdot", json.dumps({"weight_map": {"a": "../escape.safetensors"}})),
        ("traversal_nested", json.dumps({"weight_map": {"a": "sub/../../escape.safetensors"}})),
        ("absolute_path", json.dumps({"weight_map": {"a": "/etc/passwd"}})),
        ("nul_byte", json.dumps({"weight_map": {"a": "shard\x00.safetensors"}})),
        ("non_str_shard", json.dumps({"weight_map": {"a": 123}})),
        ("empty_key", json.dumps({"weight_map": {"": "shard.safetensors"}})),
        ("malformed_json", "{not valid json"),
        ("non_object_json", json.dumps(["not", "a", "dict"])),
    ]
    for tag, content in bad_indices:
        d = tmp_path / f"bad_idx_{tag}"
        d.mkdir()
        (d / "model.safetensors.index.json").write_text(content, encoding="utf-8")
        with pytest.raises(sleek_io.FlatFileError):
            sleek_io.load_safetensors_dir(d)
        with pytest.raises(sleek_io.FlatFileError):
            EncoderWeights.from_safetensors(enc_cfg, d, device="cpu")

    # 2) Preserve valid HF Hub ../../blobs/<sha256> symlinks across io.py, encoder.py, and hf.py
    hub_root = tmp_path / "sym_hf" / "hub"
    repo_dir = hub_root / "models--Acme--SymModel"
    blobs_dir = repo_dir / "blobs"
    snap_dir = repo_dir / "snapshots" / "rev111"
    refs_dir = repo_dir / "refs"
    blobs_dir.mkdir(parents=True)
    snap_dir.mkdir(parents=True)
    refs_dir.mkdir(parents=True)

    enc_tensors = _make_encoder_ckpt_tensors(enc_cfg, prefix="", dtype="BF16", include_ignored=True, seed=91)
    blob_path = blobs_dir / "deadbeef0123456789"
    _write_safetensors_file(blob_path, enc_tensors)
    os.symlink(os.path.join("..", "..", "blobs", blob_path.name), snap_dir / "shard-00001.safetensors")
    (snap_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "shard-00001.safetensors" for k in enc_tensors}}),
        encoding="utf-8",
    )
    (snap_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "bert",
                "vocab_size": enc_cfg.vocab_size,
                "hidden_size": enc_cfg.hidden_size,
                "num_hidden_layers": enc_cfg.num_hidden_layers,
                "num_attention_heads": enc_cfg.num_attention_heads,
                "intermediate_size": enc_cfg.intermediate_size,
                "max_position_embeddings": enc_cfg.max_position_embeddings,
            }
        ),
        encoding="utf-8",
    )
    (refs_dir / "main").write_text("rev111\n", encoding="utf-8")

    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "sym_hf"))

    resolved_sym = hf.resolve_hf_model("Acme/SymModel", local_files_only=True)
    assert resolved_sym == snap_dir
    loaded_sym = sleek_io.load_safetensors_dir(resolved_sym, into=None)
    assert "embeddings.word_embeddings.weight" in loaded_sym
    w_sym = EncoderWeights.from_safetensors(enc_cfg, resolved_sym, device="cpu", cast_dtypes=False)
    np.testing.assert_array_equal(
        _tensor_bf16_bits(w_sym.word_emb), enc_tensors["embeddings.word_embeddings.weight"][1]
    )

    # 3) hf.py: read_pooling_config rejects unsafe modules.json paths; _snapshot_has_safetensors handles bad index.json
    for bad_mpath in ("../escape", "/abs/pool", "pool\x00dir", "a/../../b"):
        bad_pool_dir = tmp_path / f"bad_mod_path_{abs(hash(bad_mpath))}"
        bad_pool_dir.mkdir(parents=True, exist_ok=True)
        (bad_pool_dir / "modules.json").write_text(
            json.dumps([{"idx": 1, "name": "1", "path": bad_mpath, "type": "sentence_transformers.models.Pooling"}]),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="unsafe pooling module path"):
            hf.read_pooling_config(bad_pool_dir, local_files_only=True)

    bad_snap = tmp_path / "bad_snap"
    bad_snap.mkdir()
    (bad_snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "../outside.safetensors"}}), encoding="utf-8"
    )
    assert hf._snapshot_has_safetensors(bad_snap) is False
    (bad_snap / "model.safetensors.index.json").write_text("{corrupt", encoding="utf-8")
    assert hf._snapshot_has_safetensors(bad_snap) is False
    (bad_snap / "model.safetensors.index.json").write_text("[1, 2]", encoding="utf-8")
    assert hf._snapshot_has_safetensors(bad_snap) is False

    # 4) hf.py: unsafe revision rejected with ValueError; explicit missing revision NEVER falls back to main
    for bad_rev in ("../other", "/etc/passwd", "", "rev\x00x"):
        with pytest.raises(ValueError, match="invalid revision"):
            hf.resolve_hf_model("Acme/SymModel", revision=bad_rev, local_files_only=True)

    assert hf.resolve_hf_model("Acme/SymModel", revision="main", local_files_only=True) == snap_dir
    assert hf.resolve_hf_model("Acme/SymModel", revision="rev111", local_files_only=True) == snap_dir
    with pytest.raises(FileNotFoundError, match="Could not resolve"):
        hf.resolve_hf_model("Acme/SymModel", revision="nonexistent_rev_999", local_files_only=True)

    # Unsafe refs/<name> target containing '..' is ignored rather than traversed
    (refs_dir / "evilref").write_text("../../outside\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Could not resolve"):
        hf.resolve_hf_model("Acme/SymModel", revision="evilref", local_files_only=True)


def test_regression_tokenizer_specials_encoder_config_nan_bool_and_meta_lm_head_dtype(tmp_path: Path) -> None:
    # 1) SimpleJsonTokenizer: literal [SEP] & whitespace-only parity under TemplateProcessing
    wp_path = _write_synthetic_wordpiece_tokenizer(tmp_path / "wp_lit_sep")
    wp_tok = SimpleJsonTokenizer.from_file(wp_path)
    assert wp_tok.encode("hello [SEP]", add_special_tokens=True) == [101, 10, 102, 102]
    assert wp_tok.encode("[CLS] hello [SEP]", add_special_tokens=True) == [101, 101, 10, 102, 102]
    assert wp_tok.encode("   ", add_special_tokens=True) == [101, 102]
    assert wp_tok.encode("   ", add_special_tokens=False) == []

    # prefix == suffix without a post_processor compares against pre-prefix orig_ids (not mutating prefix into suffix)
    sym_tok = SimpleJsonTokenizer(
        vocab={"<eos>": 99, "a": 1, "b": 2},
        byte_level=False,
        prefix_special_ids=(99,),
        suffix_special_ids=(99,),
    )
    assert sym_tok.encode("", add_special_tokens=True) == [99, 99]
    assert sym_tok.encode("a", add_special_tokens=True) == [99, 1, 99]

    # Explicit max_input_chars_per_word=0 and continuing_subword_prefix="" are preserved
    wp_zero_data = json.loads(wp_path.read_text(encoding="utf-8"))
    wp_zero_data["model"]["max_input_chars_per_word"] = 0
    wp_zero_data["model"]["continuing_subword_prefix"] = ""
    wp_zero_data["decoder"] = None
    wp_zero_path = tmp_path / "wp_zero" / "tokenizer.json"
    wp_zero_path.parent.mkdir()
    wp_zero_path.write_text(json.dumps(wp_zero_data), encoding="utf-8")
    wp_zero_tok = SimpleJsonTokenizer.from_file(wp_zero_path)
    assert wp_zero_tok._max_input_chars_per_word == 0
    assert wp_zero_tok._continuing_subword_prefix == ""
    assert wp_zero_tok.encode("hello", add_special_tokens=False) == [100]

    # Malformed tokenizer.json structures raise ValueError
    for tag, payload in (("list_root", [1, 2]), ("bad_model", {"model": "oops"}), ("bad_added", {"model": {"vocab": {"a": 0}}, "added_tokens": "oops"})):
        bp = tmp_path / f"bad_tok_{tag}" / "tokenizer.json"
        bp.parent.mkdir()
        bp.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            SimpleJsonTokenizer.from_file(bp)

    # 2) EncoderConfig & TransformerConfig NaN / Inf / bool rejection
    for bad_eps in (float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError, match="layer_norm_eps"):
            EncoderConfig(
                vocab_size=64,
                hidden_size=32,
                num_hidden_layers=1,
                num_attention_heads=4,
                intermediate_size=64,
                layer_norm_eps=bad_eps,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="rms_norm_eps"):
            TransformerConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                rms_norm_eps=bad_eps,  # type: ignore[arg-type]
            )

    # EncoderConfig.from_json rejects JSON bools for int/float fields and wrong types
    base_json = {
        "model_type": "bert",
        "vocab_size": 64,
        "hidden_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "intermediate_size": 64,
        "layer_norm_eps": 1e-12,
    }
    for bad_key, bad_val in (
        ("hidden_size", True),
        ("pad_token_id", False),
        ("layer_norm_eps", True),
        ("hidden_act", 123),
        ("position_embedding_type", 42),
    ):
        d = tmp_path / f"enc_bad_{bad_key}"
        d.mkdir()
        mutated = dict(base_json)
        mutated[bad_key] = bad_val
        (d / "config.json").write_text(json.dumps(mutated), encoding="utf-8")
        with pytest.raises(ValueError):
            EncoderConfig.from_json(d)

    # 3) load_lm_head_rows(..., device="meta") validates BOTH shape and dtype (rejecting I32/I64)
    cfg_untied = _tiny_qwen3_cfg(tie_word_embeddings=False)
    cfg_tied = _tiny_qwen3_cfg(tie_word_embeddings=True)

    bad_untied_dir = tmp_path / "meta_bad_untied"
    _write_safetensors_file(
        bad_untied_dir / "model.safetensors",
        {"lm_head.weight": ("I32", np.zeros((cfg_untied.vocab_size, cfg_untied.hidden_size), dtype=np.int32))},
    )
    with pytest.raises(sleek_io.FlatFileError, match="unsupported dtype"):
        load_lm_head_rows(bad_untied_dir, cfg_untied, [0, 1], device="meta")

    bad_tied_dir = tmp_path / "meta_bad_tied"
    _write_safetensors_file(
        bad_tied_dir / "model.safetensors",
        {"model.embed_tokens.weight": ("I64", np.zeros((cfg_tied.vocab_size, cfg_tied.hidden_size), dtype=np.int64))},
    )
    with pytest.raises(sleek_io.FlatFileError, match="unsupported dtype"):
        load_lm_head_rows(bad_tied_dir, cfg_tied, [0], device="meta")

    good_untied_dir = tmp_path / "meta_good_untied"
    _write_safetensors_file(
        good_untied_dir / "model.safetensors",
        {"lm_head.weight": ("F16", np.zeros((cfg_untied.vocab_size, cfg_untied.hidden_size), dtype=np.float16))},
    )
    meta_rows = load_lm_head_rows(good_untied_dir, cfg_untied, [0, 5], device="meta")
    assert str(meta_rows.device) == "meta"
    assert meta_rows.dtype is sleek.bfloat16
    assert tuple(meta_rows.shape) == (2, cfg_untied.hidden_size)


def test_regression_3000_token_truncation_and_reranker_max_tokens_guard() -> None:
    # 1) TextEmbeddingModel with default max_tokens=2048 cleanly truncates 3000-token raw docs preserving EOS
    tx_cfg = TransformerConfig(
        model_type="qwen3",
        vocab_size=256,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=8192,
        qk_norm="rmsnorm_learned",
        eos_token_id=2,
    )
    tx_w = Weights.allocate_empty(tx_cfg, device="meta", include_lm_head=False)
    tx_ws = EmbeddingWorkspace.allocate(tx_cfg, max_tokens=2048, max_seq=8192, max_batch=16, device="meta")
    tok = _StubTokenizer(append_id=None)
    emb_model = TextEmbeddingModel(tx_cfg, tx_w, tx_ws, tokenizer=tok, default_pooling="last_token")

    long_doc = "a" * 3000
    seqs = emb_model._prepare_token_sequences(
        [long_doc], pooling="last_token", max_length=8192, instruction=None, add_eos=None
    )
    assert len(seqs) == 1
    assert len(seqs[0]) == 2048
    assert seqs[0][-1] == tx_cfg.eos_token_id

    # Encoder sibling: max_tokens=256 < max_seq=512 truncates 400-token raw doc cleanly preserving [CLS] + [SEP]
    enc_cfg = EncoderConfig(
        vocab_size=256,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=512,
        cls_token_id=101,
        sep_token_id=102,
    )
    enc_w = EncoderWeights.allocate_empty(enc_cfg, device="meta")
    enc_ws = EncoderWorkspace.allocate(enc_cfg, max_tokens=256, max_seq=512, max_batch=8, device="meta")
    enc_model = TextEmbeddingModel(
        enc_cfg,
        enc_w,
        enc_ws,
        tokenizer=_StubTokenizer(prefix_id=101, append_id=102),
        default_pooling="cls",
    )
    enc_seqs = enc_model._prepare_token_sequences(
        ["b" * 400], pooling="cls", max_length=512, instruction=None, add_eos=None
    )
    assert len(enc_seqs[0]) == 256
    assert enc_seqs[0][0] == 101 and enc_seqs[0][-1] == 102

    # 2) CrossEncoderReranker with default max_tokens=2048 truncates 3000-token docs preserving prefix + suffix
    class _StubRerankBackbone:
        is_encoder = False
        config = tx_cfg
        device = "cpu"
        model_dir = None
        vram_bytes = 0

        def __init__(self, *, max_tokens: int, max_seq: int) -> None:
            self.tokenizer = tok
            self.workspace = type("_WS", (), {"max_tokens": max_tokens, "max_seq": max_seq})()
            self.seen_lens: list[int] = []

        def encode(self, token_id_seqs: list[list[int]], **kwargs: Any) -> np.ndarray:
            del kwargs
            self.seen_lens = [len(s) for s in token_id_seqs]
            return np.ones((len(token_id_seqs), tx_cfg.hidden_size), dtype=np.float32)

    head_rows = sleek.from_numpy(np.zeros((2, tx_cfg.hidden_size), dtype=np.float32))
    bb_2048 = _StubRerankBackbone(max_tokens=2048, max_seq=8192)
    pref_str = "P" * 39
    suff_str = "S" * 9
    rr = CrossEncoderReranker(
        bb_2048,  # type: ignore[arg-type]
        head_rows,
        yes_token_id=200,
        no_token_id=100,
        prefix_text=pref_str,
        suffix_text=suff_str,
    )
    assert len(rr.prefix_token_ids) == 39 and len(rr.suffix_token_ids) == 9

    tok_ids = rr.tokenize_pair("query", "d" * 3500, max_length=8192)
    assert len(tok_ids) == 2048
    assert tuple(tok_ids[:39]) == rr.prefix_token_ids
    assert tuple(tok_ids[-9:]) == rr.suffix_token_ids

    scores = rr.score_pairs([("query", "d" * 3500)], max_length=8192)
    assert scores.shape == (1,) and bb_2048.seen_lens == [2048]

    # 3) max_tokens < template_len and max_seq < template_len fail loud up front in __init__
    bb_small_toks = _StubRerankBackbone(max_tokens=32, max_seq=8192)
    with pytest.raises(ValueError, match="exceeds workspace max_tokens"):
        CrossEncoderReranker(
            bb_small_toks,  # type: ignore[arg-type]
            head_rows,
            yes_token_id=200,
            no_token_id=100,
            prefix_text=pref_str,
            suffix_text=suff_str,
        )

    bb_small_seq = _StubRerankBackbone(max_tokens=2048, max_seq=32)
    with pytest.raises(ValueError, match="exceeds workspace max_seq"):
        CrossEncoderReranker(
            bb_small_seq,  # type: ignore[arg-type]
            head_rows,
            yes_token_id=200,
            no_token_id=100,
            prefix_text=pref_str,
            suffix_text=suff_str,
        )


def test_regression_bidirectional_encoder_int32_overflow_bool_and_out_return_device() -> None:
    enc_cfg = EncoderConfig(
        vocab_size=200,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=32,
        type_vocab_size=2,
    )
    enc_w = EncoderWeights.allocate_empty(enc_cfg, device="meta")
    enc_ws = EncoderWorkspace.allocate(enc_cfg, max_tokens=32, max_seq=16, max_batch=8, device="meta")
    enc = BidirectionalEncoder(enc_cfg, enc_w, enc_ws)

    # 1) Reject bool in seqs and token_type_seqs (Python lists & numpy bool arrays)
    for bad_seq in ([[True, 1]], [[False]], [np.array([True, False], dtype=np.bool_)]):
        with pytest.raises(TypeError, match="bool"):
            enc.encode_token_ids(bad_seq)  # type: ignore[arg-type]

    for bad_tseq in ([[True, 0]], [np.array([False, True], dtype=np.bool_)]):
        with pytest.raises(TypeError, match="bool"):
            enc.encode_token_ids([[1, 2]], token_type_seqs=bad_tseq)  # type: ignore[arg-type]

    # 2) Reject 2**32 + 5 (would wrap to valid token 5 under int32 truncation!) before int32 cast
    for overflow_seq in (
        [[(1 << 32) + 5]],
        [[-(1 << 32) + 1]],
        [np.array([(1 << 32) + 5], dtype=np.int64)],
    ):
        with pytest.raises(ValueError, match="token ID outside"):
            enc.encode_token_ids(overflow_seq)

    for overflow_tseq in (
        [[(1 << 32) + 1]],
        [np.array([(1 << 32) + 1], dtype=np.int64)],
    ):
        with pytest.raises(ValueError, match="token_type_id outside"):
            enc.encode_token_ids([[5]], token_type_seqs=overflow_tseq)

    # 3) Reject out is not None and not return_device
    dummy_out = sleek.empty((0, enc_cfg.hidden_size), dtype=sleek.float32, device="cpu")
    with pytest.raises(ValueError, match="out= requires return_device=True"):
        enc.encode_token_ids([], return_device=False, out=dummy_out)

