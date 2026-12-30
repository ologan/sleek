# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU and GPU tests for RoBERTa / XLM-RoBERTa support and tokenizers>=1.0 compile-once behavior."""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import sleek
from sleek.models import (
    SUPPORTED_ENCODER_MODEL_TYPES,
    BidirectionalEncoder,
    CrossEncoderReranker,
    EncoderConfig,
    EncoderWeights,
    EncoderWorkspace,
    TextEmbeddingModel,
    TransformerConfig,
)
from sleek.models.config import is_encoder_config_dir
from sleek.models.encoder import _compute_position_ids
from sleek.models.serve.tokenizer import SimpleJsonTokenizer

# ---------------------------------------------------------------------------
# Pure-NumPy helpers (torch-free)
# ---------------------------------------------------------------------------


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> uint16 BF16 bit pattern."""
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)


def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    return (np.asarray(arr_u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, (dtype_str, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dtype_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    header_bytes += b" " * pad
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in chunks:
            fh.write(chunk)


def _make_roberta_cfg(
    *,
    model_type: str = "roberta",
    vocab_size: int = 64,
    hidden_size: int = 32,
    num_layers: int = 2,
    num_heads: int = 4,
    intermediate_size: int = 64,
    max_position_embeddings: int = 514,
    type_vocab_size: int = 1,
    layer_norm_eps: float = 1e-5,
    pad_token_id: int = 1,
    cls_token_id: int = 0,
    sep_token_id: int = 2,
) -> EncoderConfig:
    return EncoderConfig(
        model_type=model_type,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        intermediate_size=intermediate_size,
        max_position_embeddings=max_position_embeddings,
        type_vocab_size=type_vocab_size,
        layer_norm_eps=layer_norm_eps,
        pad_token_id=pad_token_id,
        cls_token_id=cls_token_id,
        sep_token_id=sep_token_id,
    )


def _make_roberta_ckpt(
    cfg: EncoderConfig,
    *,
    prefix: str = "roberta.",
    include_ignored: bool = True,
    seed: int = 7,
) -> dict[str, tuple[str, np.ndarray]]:
    """Build synthetic BF16 checkpoint tensors with pronounced position embeddings."""
    rng = np.random.default_rng(seed)
    h = cfg.hidden_size
    inter = cfg.intermediate_size

    def _bf16(shape: tuple[int, ...], scale: float = 0.08) -> tuple[str, np.ndarray]:
        vals = rng.normal(0.0, scale, size=shape).astype(np.float32)
        return ("BF16", _f32_to_bf16_u16(vals))

    def _ln_w() -> tuple[str, np.ndarray]:
        vals = (1.0 + rng.normal(0.0, 0.05, size=(h,))).astype(np.float32)
        return ("BF16", _f32_to_bf16_u16(vals))

    tensors: dict[str, tuple[str, np.ndarray]] = {
        f"{prefix}embeddings.word_embeddings.weight": _bf16((cfg.vocab_size, h), scale=0.2),
        # Deliberately large position embeddings so an off-by-2 bug produces unmistakable error.
        f"{prefix}embeddings.position_embeddings.weight": _bf16((cfg.max_position_embeddings, h), scale=0.6),
        f"{prefix}embeddings.token_type_embeddings.weight": _bf16((cfg.type_vocab_size, h), scale=0.1),
        f"{prefix}embeddings.LayerNorm.weight": _ln_w(),
        f"{prefix}embeddings.LayerNorm.bias": _bf16((h,), scale=0.05),
    }
    for i in range(cfg.num_hidden_layers):
        p = f"{prefix}encoder.layer.{i}"
        tensors[f"{p}.attention.self.query.weight"] = _bf16((h, h))
        tensors[f"{p}.attention.self.query.bias"] = _bf16((h,), scale=0.02)
        tensors[f"{p}.attention.self.key.weight"] = _bf16((h, h))
        tensors[f"{p}.attention.self.key.bias"] = _bf16((h,), scale=0.02)
        tensors[f"{p}.attention.self.value.weight"] = _bf16((h, h))
        tensors[f"{p}.attention.self.value.bias"] = _bf16((h,), scale=0.02)
        tensors[f"{p}.attention.output.dense.weight"] = _bf16((h, h))
        tensors[f"{p}.attention.output.dense.bias"] = _bf16((h,), scale=0.02)
        tensors[f"{p}.attention.output.LayerNorm.weight"] = _ln_w()
        tensors[f"{p}.attention.output.LayerNorm.bias"] = _bf16((h,), scale=0.02)
        tensors[f"{p}.intermediate.dense.weight"] = _bf16((inter, h))
        tensors[f"{p}.intermediate.dense.bias"] = _bf16((inter,), scale=0.02)
        tensors[f"{p}.output.dense.weight"] = _bf16((h, inter))
        tensors[f"{p}.output.dense.bias"] = _bf16((h,), scale=0.02)
        tensors[f"{p}.output.LayerNorm.weight"] = _ln_w()
        tensors[f"{p}.output.LayerNorm.bias"] = _bf16((h,), scale=0.02)

    if include_ignored:
        tensors[f"{prefix}embeddings.position_ids"] = (
            "I64",
            np.arange(cfg.max_position_embeddings, dtype=np.int64)[None, :],
        )
        tensors[f"{prefix}pooler.dense.weight"] = _bf16((h, h))
        tensors[f"{prefix}pooler.dense.bias"] = _bf16((h,), scale=0.02)
        tensors["lm_head.bias"] = _bf16((cfg.vocab_size,), scale=0.01)
        tensors["lm_head.dense.weight"] = _bf16((h, h))
        tensors["lm_head.layer_norm.weight"] = _ln_w()
    return tensors


def _write_hf_dir(
    out_dir: Path,
    cfg: EncoderConfig,
    *,
    prefix: str = "roberta.",
    include_ignored: bool = True,
    seed: int = 7,
) -> dict[str, tuple[str, np.ndarray]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_json = {
        "model_type": cfg.model_type,
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "intermediate_size": cfg.intermediate_size,
        "max_position_embeddings": cfg.max_position_embeddings,
        "type_vocab_size": cfg.type_vocab_size,
        "layer_norm_eps": cfg.layer_norm_eps,
        "pad_token_id": cfg.pad_token_id,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg_json), encoding="utf-8")
    tensors = _make_roberta_ckpt(cfg, prefix=prefix, include_ignored=include_ignored, seed=seed)
    _write_safetensors(out_dir / "model.safetensors", tensors)
    return tensors


_VEC_ERF = np.frompyfunc(math.erf, 1, 1)


def _layernorm_f32(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def _gelu_erf_f32(x: np.ndarray) -> np.ndarray:
    erf_vals = _VEC_ERF(x / math.sqrt(2.0)).astype(np.float64)
    return (0.5 * x * (1.0 + erf_vals)).astype(np.float32)


def _roberta_ref_forward(
    cfg: EncoderConfig,
    tensors: dict[str, tuple[str, np.ndarray]],
    seqs: list[list[int]],
    *,
    prefix: str = "roberta.",
    pooling: str = "cls",
    normalize: bool = True,
    dim: int | None = None,
) -> np.ndarray:
    """Pure-NumPy FP32 reference matching HF RoBERTa/XLM-RoBERTa (exact BF16->FP32 weights)."""

    def _w(key: str) -> np.ndarray:
        return _bf16_u16_to_f32(tensors[f"{prefix}{key}"][1])

    word_emb = _w("embeddings.word_embeddings.weight")
    pos_emb = _w("embeddings.position_embeddings.weight")
    type_emb = _w("embeddings.token_type_embeddings.weight")
    emb_ln_w = _w("embeddings.LayerNorm.weight")
    emb_ln_b = _w("embeddings.LayerNorm.bias")

    eff_dim = cfg.hidden_size if dim is None else dim
    n_heads = cfg.num_attention_heads
    hd = cfg.head_dim
    scale = 1.0 / math.sqrt(float(hd))
    pad_id = int(cfg.pad_token_id)

    outs: list[np.ndarray] = []
    for seq in seqs:
        ids = np.asarray(seq, dtype=np.int32)
        t_len = int(ids.shape[0])
        # Exact HF create_position_ids_from_input_ids
        mask = (ids != pad_id).astype(np.int32)
        pos_ids = np.cumsum(mask, dtype=np.int32) * mask + pad_id
        x = word_emb[ids] + pos_emb[pos_ids] + type_emb[np.zeros(t_len, dtype=np.int32)]
        x = _layernorm_f32(x, emb_ln_w, emb_ln_b, cfg.layer_norm_eps)

        for i in range(cfg.num_hidden_layers):
            p = f"encoder.layer.{i}"
            q = (x @ _w(f"{p}.attention.self.query.weight").T + _w(f"{p}.attention.self.query.bias")).reshape(
                t_len, n_heads, hd
            )
            k = (x @ _w(f"{p}.attention.self.key.weight").T + _w(f"{p}.attention.self.key.bias")).reshape(
                t_len, n_heads, hd
            )
            v = (x @ _w(f"{p}.attention.self.value.weight").T + _w(f"{p}.attention.self.value.bias")).reshape(
                t_len, n_heads, hd
            )
            scores = np.einsum("thd,shd->hts", q, k) * scale
            scores -= scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=-1, keepdims=True)
            attn = np.einsum("hts,shd->thd", probs, v).reshape(t_len, cfg.hidden_size)
            proj = attn @ _w(f"{p}.attention.output.dense.weight").T + _w(f"{p}.attention.output.dense.bias")
            x = _layernorm_f32(
                proj + x,
                _w(f"{p}.attention.output.LayerNorm.weight"),
                _w(f"{p}.attention.output.LayerNorm.bias"),
                cfg.layer_norm_eps,
            )
            inter = _gelu_erf_f32(x @ _w(f"{p}.intermediate.dense.weight").T + _w(f"{p}.intermediate.dense.bias"))
            ffn_out = inter @ _w(f"{p}.output.dense.weight").T + _w(f"{p}.output.dense.bias")
            x = _layernorm_f32(
                ffn_out + x,
                _w(f"{p}.output.LayerNorm.weight"),
                _w(f"{p}.output.LayerNorm.bias"),
                cfg.layer_norm_eps,
            )

        if pooling == "cls":
            pooled = x[0]
        elif pooling == "mean":
            pooled = x.mean(axis=0)
        elif pooling == "last_token":
            pooled = x[-1]
        else:
            raise ValueError(pooling)

        vec = pooled[:eff_dim].astype(np.float32)
        if normalize:
            denom = float(np.sqrt(np.sum(vec.astype(np.float64) ** 2) + 1e-12))
            vec = (vec / denom).astype(np.float32)
        outs.append(vec)
    return np.stack(outs, axis=0)


# ---------------------------------------------------------------------------
# Mock uncompiled tokenizers>=1.0 object
# ---------------------------------------------------------------------------


class _MockCompiledV1Tokenizer:
    def __init__(self, *, prefix_id: int | None = None, append_id: int | None = None) -> None:
        self._prefix_id = prefix_id
        self._append_id = append_id
        self.encode_calls = 0

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        self.encode_calls += 1
        ids = [10 + (ord(ch) % 20) for ch in text]
        if add_special_tokens:
            if self._prefix_id is not None:
                ids = [self._prefix_id] + ids
            if self._append_id is not None:
                ids = ids + [self._append_id]
        return ids


class _MockRawV1Tokenizer:
    """Mimics ``tokenizers>=1.0`` uncompiled ``Tokenizer`` (no ``.encode``, has ``.compile``)."""

    def __init__(self, *, prefix_id: int | None = None, append_id: int | None = None) -> None:
        self.compile_calls = 0
        self.compiled = _MockCompiledV1Tokenizer(prefix_id=prefix_id, append_id=append_id)

    def compile(self) -> _MockCompiledV1Tokenizer:
        self.compile_calls += 1
        return self.compiled


# ---------------------------------------------------------------------------
# CPU tests (always run without GPU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_type", ("roberta", "xlm-roberta"))
def test_encoder_config_roberta_defaults_and_offsets(tmp_path: Path, model_type: str) -> None:
    assert SUPPORTED_ENCODER_MODEL_TYPES == ("bert", "roberta", "xlm-roberta")

    d = tmp_path / model_type
    d.mkdir()
    (d / "config.json").write_text(
        json.dumps(
            {
                "model_type": model_type,
                "vocab_size": 50265,
                "hidden_size": 768,
                "num_hidden_layers": 12,
                "num_attention_heads": 12,
                "intermediate_size": 3072,
                "max_position_embeddings": 514,
            }
        ),
        encoding="utf-8",
    )

    assert is_encoder_config_dir(d) is True
    cfg = EncoderConfig.from_json(d)
    assert cfg.model_type == model_type
    assert cfg.pad_token_id == 1
    assert cfg.cls_token_id == 0
    assert cfg.sep_token_id == 2
    assert cfg.type_vocab_size == 1
    assert cfg.position_id_offset == 2
    assert cfg.max_position_embeddings == 514
    assert cfg.max_sequence_length == 512

    # Custom pad_token_id shifts position_id_offset and max_sequence_length accordingly.
    d_custom = tmp_path / f"{model_type}_custom"
    d_custom.mkdir()
    (d_custom / "config.json").write_text(
        json.dumps(
            {
                "model_type": model_type,
                "vocab_size": 128,
                "hidden_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "intermediate_size": 64,
                "max_position_embeddings": 10,
                "pad_token_id": 3,
                "cls_token_id": 4,
                "sep_token_id": 5,
                "type_vocab_size": 2,
            }
        ),
        encoding="utf-8",
    )
    ccfg = EncoderConfig.from_json(d_custom)
    assert ccfg.pad_token_id == 3
    assert ccfg.cls_token_id == 4
    assert ccfg.sep_token_id == 5
    assert ccfg.type_vocab_size == 2
    assert ccfg.position_id_offset == 4
    assert ccfg.max_sequence_length == 6

    # Minimal valid boundary: max_position_embeddings == pad_token_id + 2 -> max_sequence_length == 1
    edge_ok = _make_roberta_cfg(model_type=model_type, max_position_embeddings=3, pad_token_id=1)
    assert edge_ok.max_sequence_length == 1

    # Invalid: max_position_embeddings <= pad_token_id + 1
    with pytest.raises(ValueError, match="position_id_offset"):
        _make_roberta_cfg(model_type=model_type, max_position_embeddings=2, pad_token_id=1)
    with pytest.raises(ValueError, match="position_id_offset"):
        _make_roberta_cfg(model_type=model_type, max_position_embeddings=1, pad_token_id=1)


def test_encoder_config_bert_defaults_unchanged(tmp_path: Path) -> None:
    d = tmp_path / "bert"
    d.mkdir()
    (d / "config.json").write_text(
        json.dumps(
            {
                "model_type": "bert",
                "vocab_size": 30522,
                "hidden_size": 768,
                "num_hidden_layers": 12,
                "num_attention_heads": 12,
                "intermediate_size": 3072,
            }
        ),
        encoding="utf-8",
    )
    cfg = EncoderConfig.from_json(d)
    assert cfg.pad_token_id == 0
    assert cfg.cls_token_id == 101
    assert cfg.sep_token_id == 102
    assert cfg.type_vocab_size == 2
    assert cfg.position_id_offset == 0
    assert cfg.max_position_embeddings == 512
    assert cfg.max_sequence_length == 512


@pytest.mark.parametrize("model_type", ("roberta", "xlm-roberta"))
def test_encoder_config_direct_init_defaults_and_override(model_type: str) -> None:
    cfg = EncoderConfig(
        vocab_size=50265,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        max_position_embeddings=514,
        model_type=model_type,
    )
    assert cfg.pad_token_id == 1
    assert cfg.cls_token_id == 0
    assert cfg.sep_token_id == 2
    assert cfg.type_vocab_size == 1
    assert cfg.position_id_offset == 2
    assert cfg.max_sequence_length == 512

    override = EncoderConfig(
        vocab_size=50265,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        max_position_embeddings=514,
        model_type=model_type,
        pad_token_id=0,
    )
    assert override.pad_token_id == 0
    assert override.cls_token_id == 0
    assert override.sep_token_id == 2
    assert override.type_vocab_size == 1
    assert override.position_id_offset == 1
    assert override.max_sequence_length == 513

    bert = EncoderConfig(
        vocab_size=30522,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        model_type="bert",
    )
    assert bert.pad_token_id == 0
    assert bert.cls_token_id == 101
    assert bert.sep_token_id == 102
    assert bert.type_vocab_size == 2
    assert bert.position_id_offset == 0
    assert bert.max_sequence_length == 512


@pytest.mark.parametrize("model_type", ("roberta", "xlm-roberta"))
def test_encoder_config_from_json_bos_eos_fallback(tmp_path: Path, model_type: str) -> None:
    base = {
        "model_type": model_type,
        "vocab_size": 50265,
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "intermediate_size": 128,
        "max_position_embeddings": 514,
    }

    # Absent cls_token_id / sep_token_id fall back to scalar bos_token_id / eos_token_id.
    d_fb = tmp_path / f"{model_type}_bos_eos"
    d_fb.mkdir()
    (d_fb / "config.json").write_text(json.dumps({**base, "bos_token_id": 5, "eos_token_id": 6}), encoding="utf-8")
    cfg_fb = EncoderConfig.from_json(d_fb)
    assert cfg_fb.cls_token_id == 5
    assert cfg_fb.sep_token_id == 6

    # Explicit cls_token_id / sep_token_id take precedence over bos_token_id / eos_token_id.
    d_exp = tmp_path / f"{model_type}_explicit"
    d_exp.mkdir()
    (d_exp / "config.json").write_text(
        json.dumps({**base, "bos_token_id": 5, "eos_token_id": 6, "cls_token_id": 7, "sep_token_id": 8}),
        encoding="utf-8",
    )
    cfg_exp = EncoderConfig.from_json(d_exp)
    assert cfg_exp.cls_token_id == 7
    assert cfg_exp.sep_token_id == 8

    # Non-scalar list bos/eos fall back to defaults.
    d_list = tmp_path / f"{model_type}_list"
    d_list.mkdir()
    (d_list / "config.json").write_text(
        json.dumps({**base, "bos_token_id": [5, 9], "eos_token_id": [6, 10]}), encoding="utf-8"
    )
    cfg_list = EncoderConfig.from_json(d_list)
    assert cfg_list.cls_token_id == 0
    assert cfg_list.sep_token_id == 2

    # Non-int scalar bos_token_id / eos_token_id fail strictly.
    for bad_key, bad_val in (("bos_token_id", True), ("bos_token_id", "5"), ("eos_token_id", False), ("eos_token_id", 2.5)):
        d_bad = tmp_path / f"{model_type}_bad_{bad_key}_{type(bad_val).__name__}"
        d_bad.mkdir()
        (d_bad / "config.json").write_text(json.dumps({**base, bad_key: bad_val}), encoding="utf-8")
        with pytest.raises(ValueError, match=bad_key):
            EncoderConfig.from_json(d_bad)

    # BERT does not consult bos_token_id / eos_token_id.
    d_bert = tmp_path / f"{model_type}_bert_unchanged"
    d_bert.mkdir()
    (d_bert / "config.json").write_text(
        json.dumps({**base, "model_type": "bert", "bos_token_id": 5, "eos_token_id": 6}), encoding="utf-8"
    )
    cfg_bert = EncoderConfig.from_json(d_bert)
    assert cfg_bert.cls_token_id == 101
    assert cfg_bert.sep_token_id == 102


def test_simple_json_tokenizer_roberta_processing(tmp_path: Path) -> None:
    tok_json = {
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<s>", "special": True},
            {"id": 1, "content": "<pad>", "special": True},
            {"id": 2, "content": "</s>", "special": True},
            {"id": 3, "content": "<unk>", "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True},
        "post_processor": {
            "type": "RobertaProcessing",
            "sep": ["</s>", 2],
            "cls": ["<s>", 0],
            "trim_offsets": True,
            "add_prefix_space": True,
        },
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {
            "type": "BPE",
            "unk_token": "<unk>",
            "vocab": {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "hello": 4, "Ġworld": 5, "world": 6},
            "merges": [],
        },
    }
    tok_path = tmp_path / "tokenizer.json"
    tok_path.write_text(json.dumps(tok_json), encoding="utf-8")
    tok = SimpleJsonTokenizer.from_file(tok_path)

    assert tok.encode("hello world") == [0, 4, 5, 2]
    assert tok.encode("hello world", add_special_tokens=False) == [4, 5]
    # Because RobertaProcessing registers has_post_processor=True, leading <s> is still framed.
    assert tok.encode("<s>hello") == [0, 0, 4, 2]
    # HF RobertaProcessing pair template: <s> A </s></s> B </s>
    assert tok.encode_pair("hello", "world") == [0, 4, 2, 2, 6, 2]
    assert tok.encode_pair("hello", "world", add_special_tokens=False) == [4, 6]
    assert tok.decode([0, 4, 5, 2], skip_special_tokens=True) == "hello world"
    assert tok.decode([0, 4, 2, 2, 5, 2], skip_special_tokens=True) == "hello world"


@pytest.mark.parametrize("model_type", ("roberta", "xlm-roberta"))
@pytest.mark.parametrize("prefix", ("roberta.", ""))
def test_encoder_weights_prefix_and_ignore_keys(tmp_path: Path, model_type: str, prefix: str) -> None:
    cfg = _make_roberta_cfg(model_type=model_type)
    ckpt_dir = tmp_path / f"{model_type}_{'prefixed' if prefix else 'bare'}"
    tensors = _write_hf_dir(ckpt_dir, cfg, prefix=prefix, include_ignored=True, seed=17)

    w = EncoderWeights.from_safetensors(cfg, ckpt_dir, device="cpu", cast_dtypes=False)
    np.testing.assert_array_equal(
        w.word_emb.view(sleek.uint16).numpy(),
        tensors[f"{prefix}embeddings.word_embeddings.weight"][1],
    )
    np.testing.assert_array_equal(
        w.pos_emb.view(sleek.uint16).numpy(),
        tensors[f"{prefix}embeddings.position_embeddings.weight"][1],
    )
    np.testing.assert_array_equal(
        w.type_emb.view(sleek.uint16).numpy(),
        tensors[f"{prefix}embeddings.token_type_embeddings.weight"][1],
    )
    assert w.pos_emb.shape == (cfg.max_position_embeddings, cfg.hidden_size)
    assert w.type_emb.shape == (1, cfg.hidden_size)

    # TextEmbeddingModel.from_pretrained delegates cleanly for roberta / xlm-roberta
    model = TextEmbeddingModel.from_pretrained(
        ckpt_dir,
        device="cpu",
        local_files_only=True,
        load_tokenizer=False,
        max_tokens=64,
    )
    assert model.is_encoder is True
    assert model.config == cfg
    assert model.default_pooling == "cls"
    assert model.workspace.max_seq == 512


def test_encoder_weights_ambiguous_prefix_and_workspace_cap(tmp_path: Path) -> None:
    cfg = _make_roberta_cfg(model_type="roberta", max_position_embeddings=514, pad_token_id=1)

    # Ambiguous roberta. + bare
    amb_bare_dir = tmp_path / "amb_bare"
    t = _make_roberta_ckpt(cfg, prefix="roberta.", include_ignored=False)
    t["embeddings.word_embeddings.weight"] = t["roberta.embeddings.word_embeddings.weight"]
    _write_safetensors(amb_bare_dir / "model.safetensors", t)
    with pytest.raises(ValueError, match="ambiguous safetensors key prefix"):
        EncoderWeights.from_safetensors(cfg, amb_bare_dir, device="cpu")

    # Ambiguous roberta. + bert.
    amb_bert_dir = tmp_path / "amb_bert"
    t2 = _make_roberta_ckpt(cfg, prefix="roberta.", include_ignored=False)
    t2["bert.embeddings.word_embeddings.weight"] = t2["roberta.embeddings.word_embeddings.weight"]
    _write_safetensors(amb_bert_dir / "model.safetensors", t2)
    with pytest.raises(ValueError, match="ambiguous safetensors key prefix"):
        EncoderWeights.from_safetensors(cfg, amb_bert_dir, device="cpu")

    # Missing prefix
    no_pfx_dir = tmp_path / "no_pfx"
    _write_safetensors(no_pfx_dir / "model.safetensors", {"foo.bar": ("BF16", np.zeros((2, 2), dtype=np.uint16))})
    with pytest.raises(ValueError, match="cannot detect safetensors key prefix"):
        EncoderWeights.from_safetensors(cfg, no_pfx_dir, device="cpu")

    # Unexpected key still fails loudly (not swallowed by ignore list)
    extra_dir = tmp_path / "extra_key"
    t3 = _make_roberta_ckpt(cfg, prefix="roberta.", include_ignored=True)
    t3["roberta.unexpected_head.weight"] = ("BF16", np.zeros((4, 4), dtype=np.uint16))
    _write_safetensors(extra_dir / "model.safetensors", t3)
    with pytest.raises(Exception, match="unexpected_head"):
        EncoderWeights.from_safetensors(cfg, extra_dir, device="cpu")

    # EncoderWorkspace spec & allocate cap max_seq at cfg.max_sequence_length (512, NOT 514)
    _ = EncoderWorkspace.spec(cfg=cfg, max_tokens=64)
    _ = EncoderWorkspace.spec(cfg=cfg, max_tokens=64, max_seq=512)
    with pytest.raises(ValueError, match="max_sequence_length"):
        EncoderWorkspace.spec(cfg=cfg, max_tokens=64, max_seq=513)

    ws = EncoderWorkspace.allocate(cfg, max_tokens=64, device="meta")
    assert ws.max_seq == 512
    ws_512 = EncoderWorkspace.allocate(cfg, max_tokens=64, max_seq=512, device="meta")
    assert ws_512.max_seq == 512
    with pytest.raises(ValueError, match="max_sequence_length"):
        EncoderWorkspace.allocate(cfg, max_tokens=64, max_seq=513, device="meta")


def test_compute_position_ids_and_token_type_validation() -> None:
    bert_cfg = EncoderConfig(
        model_type="bert",
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=512,
        pad_token_id=0,
    )
    np.testing.assert_array_equal(
        _compute_position_ids(np.array([10, 0, 20, 30], dtype=np.int32), bert_cfg),
        np.array([0, 1, 2, 3], dtype=np.int32),
    )

    rob_cfg = _make_roberta_cfg(model_type="roberta", max_position_embeddings=514, pad_token_id=1)
    # Without pad tokens: arange(L) + 2
    np.testing.assert_array_equal(
        _compute_position_ids(np.array([0, 10, 20, 2], dtype=np.int32), rob_cfg),
        np.array([2, 3, 4, 5], dtype=np.int32),
    )
    # With embedded pad tokens: exact HF create_position_ids_from_input_ids
    np.testing.assert_array_equal(
        _compute_position_ids(np.array([0, 10, 1, 20, 1, 30, 2], dtype=np.int32), rob_cfg),
        np.array([2, 3, 1, 4, 1, 5, 6], dtype=np.int32),
    )
    # Max length hits exact max_position_embeddings - 1 == 513
    full_seq = np.full((512,), 10, dtype=np.int32)
    full_pos = _compute_position_ids(full_seq, rob_cfg)
    assert int(full_pos[0]) == 2 and int(full_pos[-1]) == 513
    # Over max_sequence_length fails loud
    with pytest.raises(ValueError, match="outside"):
        _compute_position_ids(np.full((513,), 10, dtype=np.int32), rob_cfg)

    # token_type_id >= type_vocab_size fails loud when type_vocab_size == 1
    w = EncoderWeights.allocate_empty(rob_cfg, device="meta")
    ws = EncoderWorkspace.allocate(rob_cfg, max_tokens=16, device="meta")
    enc = BidirectionalEncoder(rob_cfg, w, ws)
    toks, types = enc._prepare_sequences([[0, 10, 2]], [[0, 0, 0]])
    assert len(toks) == 1 and types is not None
    with pytest.raises(ValueError, match="token_type_id outside"):
        enc._prepare_sequences([[0, 10, 2]], [[0, 1, 0]])


def test_tokenizer_v1_compile_once_in_embedding_and_reranker() -> None:
    # 1) TextEmbeddingModel (RoBERTa encoder) compiles raw tokenizers>=1.0 once in __init__
    e_cfg = _make_roberta_cfg(model_type="roberta", max_position_embeddings=32)
    e_w = EncoderWeights.allocate_empty(e_cfg, device="meta")
    e_ws = EncoderWorkspace.allocate(e_cfg, max_tokens=32, device="meta")
    raw_enc_tok = _MockRawV1Tokenizer(prefix_id=0, append_id=2)
    e_model = TextEmbeddingModel(e_cfg, e_w, e_ws, tokenizer=raw_enc_tok, default_pooling="cls")
    assert raw_enc_tok.compile_calls == 1
    assert e_model.tokenizer is raw_enc_tok.compiled

    s1 = e_model._prepare_token_sequences("hello", pooling="cls", max_length=16, instruction=None, add_eos=None)
    s2 = e_model._prepare_token_sequences(
        "abcdefghijklmnopqrstuv", pooling="cls", max_length=6, instruction=None, add_eos=None
    )
    assert s1[0][0] == 0 and s1[0][-1] == 2
    assert len(s2[0]) == 6 and s2[0][0] == 0 and s2[0][-1] == 2  # sep_token_id=2 preserved
    assert raw_enc_tok.compile_calls == 1

    # 2) CrossEncoderReranker compiles raw tokenizers>=1.0 once in __init__ (both direct & backbone.tokenizer)
    q_cfg = TransformerConfig(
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
        config = q_cfg
        device = "cpu"
        model_dir = None
        vram_bytes = 0

        def __init__(self, tok: Any) -> None:
            self.tokenizer = tok
            self.workspace = type("_WS", (), {"max_seq": 64, "max_tokens": 128})()

        def encode(self, token_id_seqs: list[list[int]], **kwargs: Any) -> np.ndarray:
            del kwargs
            out = np.zeros((len(token_id_seqs), q_cfg.hidden_size), dtype=np.float32)
            for idx in range(len(token_id_seqs)):
                out[idx, 1] = float(idx - 1)
            return out

    head_rows = sleek.from_numpy(np.array([[0.0, -1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32))

    # Passed explicitly via tokenizer=
    raw_rr_tok = _MockRawV1Tokenizer()
    rr = CrossEncoderReranker(
        _StubBackbone(None),  # type: ignore[arg-type]
        head_rows,
        yes_token_id=200,
        no_token_id=100,
        tokenizer=raw_rr_tok,
        prefix_text="PRE",
        suffix_text="SUF",
    )
    assert raw_rr_tok.compile_calls == 1
    assert rr.tokenizer is raw_rr_tok.compiled
    _ = rr.tokenize_pair("q", "d", max_length=24)
    _ = rr.score("q", ["d1", "d2"])
    _ = rr.rerank("q", ["d1", "d2"])
    assert raw_rr_tok.compile_calls == 1

    # Inherited from backbone.tokenizer
    raw_bb_tok = _MockRawV1Tokenizer()
    rr2 = CrossEncoderReranker(
        _StubBackbone(raw_bb_tok),  # type: ignore[arg-type]
        head_rows,
        yes_token_id=200,
        no_token_id=100,
        prefix_text="PRE",
        suffix_text="SUF",
    )
    assert raw_bb_tok.compile_calls == 1
    assert rr2.tokenizer is raw_bb_tok.compiled
    _ = rr2.score_pairs([("q1", "d1"), ("q2", "d2")])
    assert raw_bb_tok.compile_calls == 1


# ---------------------------------------------------------------------------
# GPU parity tests (exact HF RoBERTa / XLM-RoBERTa reference)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("model_type", ("roberta", "xlm-roberta"))
def test_roberta_gpu_parity_b1_varlen_pad_and_boundary(tmp_path: Path, model_type: str) -> None:
    cfg = _make_roberta_cfg(model_type=model_type, max_position_embeddings=514, pad_token_id=1)
    ckpt_dir = tmp_path / f"{model_type}_gpu"
    tensors = _write_hf_dir(ckpt_dir, cfg, prefix="roberta.", include_ignored=True, seed=29)

    model = TextEmbeddingModel.from_pretrained(
        ckpt_dir,
        device="cuda",
        local_files_only=True,
        load_tokenizer=False,
        max_tokens=1024,
        use_graph=True,
    )
    assert model.is_encoder is True
    assert model.workspace.max_seq == 512

    # 1) B=1 CUDAGraph bucket path: cls & mean, with and without Matryoshka dim slice
    seq_b1 = [0, 11, 22, 33, 44, 55, 2]
    for pooling in ("cls", "mean"):
        for dim in (None, 16):
            for normalize in (True, False):
                ref = _roberta_ref_forward(
                    cfg, tensors, [seq_b1], pooling=pooling, normalize=normalize, dim=dim
                )
                got_g1 = model.encode([seq_b1], pooling=pooling, normalize=normalize, dim=dim, use_graph=True)
                got_g2 = model.encode([seq_b1], pooling=pooling, normalize=normalize, dim=dim, use_graph=True)
                got_e = model.encode([seq_b1], pooling=pooling, normalize=normalize, dim=dim, use_graph=False)
                np.testing.assert_allclose(got_g1, ref, atol=3e-2, rtol=3e-2)
                np.testing.assert_allclose(got_g2, got_g1, atol=0.0, rtol=0.0)
                np.testing.assert_allclose(got_e, ref, atol=3e-2, rtol=3e-2)

    # 2) Packed-varlen multi-sequence batch path (B=3 variable lengths)
    batch_seqs = [
        [0, 5, 6, 7, 2],
        [0, 12, 13, 14, 15, 16, 17, 18, 19, 2],
        [0, 31, 32, 33, 34, 35, 36, 2],
    ]
    for pooling in ("cls", "mean"):
        ref_b = _roberta_ref_forward(cfg, tensors, batch_seqs, pooling=pooling, normalize=True)
        got_b = model.encode(batch_seqs, pooling=pooling, normalize=True, use_graph=False)
        np.testing.assert_allclose(got_b, ref_b, atol=3e-2, rtol=3e-2)

    # 3) Explicit embedded pad_token_id=1 inside sequence (both B=1 graph bucket & packed B=3)
    seq_with_pad = [0, 10, 1, 20, 1, 30, 2]
    ref_pad = _roberta_ref_forward(cfg, tensors, [seq_with_pad], pooling="mean", normalize=True)
    got_pad_g = model.encode([seq_with_pad], pooling="mean", normalize=True, use_graph=True)
    got_pad_e = model.encode([seq_with_pad], pooling="mean", normalize=True, use_graph=False)
    np.testing.assert_allclose(got_pad_g, ref_pad, atol=3e-2, rtol=3e-2)
    np.testing.assert_allclose(got_pad_e, ref_pad, atol=3e-2, rtol=3e-2)

    batch_with_pad = [seq_with_pad, [0, 7, 8, 9, 2], [0, 40, 1, 41, 42, 2]]
    ref_bp = _roberta_ref_forward(cfg, tensors, batch_with_pad, pooling="cls", normalize=True)
    got_bp = model.encode(batch_with_pad, pooling="cls", normalize=True, use_graph=False)
    np.testing.assert_allclose(got_bp, ref_bp, atol=3e-2, rtol=3e-2)

    # 4) Boundary length L == max_sequence_length (512) passes & uses pos_emb[513]; L == 513 raises ValueError
    seq_512 = [0] + [10 + (i % 40) for i in range(510)] + [2]
    assert len(seq_512) == 512
    ref_512 = _roberta_ref_forward(cfg, tensors, [seq_512], pooling="mean", normalize=True)
    got_512 = model.encode([seq_512], pooling="mean", normalize=True, use_graph=False)
    np.testing.assert_allclose(got_512, ref_512, atol=3e-2, rtol=3e-2)

    seq_513 = [0] + [10 + (i % 40) for i in range(511)] + [2]
    assert len(seq_513) == 513
    with pytest.raises(ValueError, match="max_seq"):
        model.encode([seq_513], pooling="mean", normalize=True, max_length=1024)

    # 5) Prove position_id_offset=2 is actually active: corrupting pos_emb[0:2] changes nothing for pad-free input.
    raw_pos_np = model.weights.pos_emb.view(sleek.uint16).cpu().numpy().copy()
    raw_pos_np[:2] = _f32_to_bf16_u16(np.full((2, cfg.hidden_size), 50.0, dtype=np.float32))
    model.weights.pos_emb.view(sleek.uint16).copy_(sleek.from_numpy(raw_pos_np))
    got_after_corrupt = model.encode([seq_b1], pooling="cls", normalize=True, use_graph=True)
    ref_b1_cls = _roberta_ref_forward(cfg, tensors, [seq_b1], pooling="cls", normalize=True)
    np.testing.assert_allclose(got_after_corrupt, ref_b1_cls, atol=3e-2, rtol=3e-2)
