# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch bidirectional transformer encoder (BERT / RoBERTa / XLM-RoBERTa) on Sleek Blackwell kernels.

Provides:
  - :class:`EncoderLayerWeights` & :class:`EncoderWeights`: single contiguous BF16
    ``sleek.arena.Arena`` weight container packing ``query``/``key``/``value`` projections and
    biases into contiguous ``qkv_proj [3*H, H]`` and ``qkv_bias [3*H]`` for one fused QKV
    ``linear_bf16`` call per layer, with strict safetensors loading (auto-detecting ``""``,
    ``"bert."``, or ``"roberta."`` prefix and legacy ``LayerNorm.{gamma,beta}`` keys, ignoring
    ``position_ids`` / ``pooler.*`` / ``cls.*`` / ``lm_head.*``).
  - :class:`EncoderWorkspace`: pre-allocated static-slab workspace implementing the L1
    :class:`sleek.memory.Workspace` protocol (``spec()``, ``bind()``, ``vram_bytes``, ``explain()``)
    and fully compatible with CPU-only ``sleek.memory.planning(...)``.
  - :class:`BidirectionalEncoder`: bidirectional packed-varlen and bucketed ``B=1`` uploaded
    ``CUDAGraph`` encoder with zero pad leakage, Matryoshka dimension slicing before FP32 L2
    normalization, and automatic batch chunking.
"""
from __future__ import annotations

import functools
import itertools
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

import sleek
from sleek import _capture, arena, io as sleek_io, memory, splitk
from sleek._tensor_checks import _ranges_overlap
from sleek.dsl.block_mask import (
    GpuDocumentBlockMask,
    allocate_document_block_mask_gpu,
    build_document_block_mask_gpu,
)
from sleek.ptx import dtype_name, resolve_stream, resolve_target, supports_pdl

from ._dsl_ops import (
    bias_gelu_bf16,
    encoder_embed_layernorm_bf16,
    linear_bf16,
    res_add_bias_layernorm_bf16,
)
from ._embed_cute import (
    POOL_MODE_CLS,
    POOL_MODE_LAST_TOKEN,
    POOL_MODE_MEAN,
    pool_slice_l2norm,
    qkv_qknorm_rope_varlen_bf16,
    varlen_gqa_attn_bf16,
)
from .config import EncoderConfig

__all__ = [
    "BidirectionalEncoder",
    "EncoderLayerWeights",
    "EncoderWeights",
    "EncoderWorkspace",
]

_ENCODER_WEIGHTS_GEN = itertools.count(1)
_ENCODER_WS_GEN = itertools.count(1)

_ENCODER_IGNORE_KEYS: tuple[str, ...] = (
    "embeddings.position_ids",
    "bert.embeddings.position_ids",
    "roberta.embeddings.position_ids",
    "pooler.*",
    "bert.pooler.*",
    "roberta.pooler.*",
    "cls.*",
    "lm_head.*",
)

_POOL_NAME_TO_MODE: dict[str, int] = {
    "last_token": POOL_MODE_LAST_TOKEN,
    "mean": POOL_MODE_MEAN,
    "cls": POOL_MODE_CLS,
}


# ---------------------------------------------------------------------------
# Validation & Safetensors Inspection Helpers
# ---------------------------------------------------------------------------


def _require_positive_int(val: Any, name: str, fn: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{fn}: {name} must be an int, got {type(val).__name__} ({val!r})")
    ival = int(val)
    if ival <= 0:
        raise ValueError(f"{fn}: {name} must be > 0, got {ival}")
    return ival


def _is_cuda_device_spec(device: Any) -> bool:
    if isinstance(device, str):
        return device.strip().lower().startswith("cuda")
    return getattr(device, "type", None) == "cuda"


def _inspect_encoder_safetensors_headers(path: str | os.PathLike[str]) -> set[str]:
    """Read safetensors headers only (zero tensor payload read) and return all tensor keys."""
    shard_files = sleek_io._safetensors_shard_files(path)
    all_keys: set[str] = set()
    for sf in shard_files:
        entries, _, _ = sleek_io.read_header(sf, strict_align=False)
        for k in entries:
            if k in all_keys:
                raise sleek_io.FlatFileError(sf, k, "duplicate tensor across shards")
            all_keys.add(k)
    return all_keys


def _detect_encoder_key_prefix(path: str | os.PathLike[str], ckpt_keys: set[str]) -> str:
    """Auto-detect ``'bert.'``, ``'roberta.'``, or bare ``''`` encoder key prefix; fail loud if ambiguous or missing."""
    has_bert = (
        "bert.embeddings.word_embeddings.weight" in ckpt_keys
        or "bert.embeddings.LayerNorm.weight" in ckpt_keys
        or "bert.embeddings.LayerNorm.gamma" in ckpt_keys
        or any(k.startswith("bert.encoder.layer.") for k in ckpt_keys)
    )
    has_roberta = (
        "roberta.embeddings.word_embeddings.weight" in ckpt_keys
        or "roberta.embeddings.LayerNorm.weight" in ckpt_keys
        or "roberta.embeddings.LayerNorm.gamma" in ckpt_keys
        or any(k.startswith("roberta.encoder.layer.") for k in ckpt_keys)
    )
    has_bare = (
        "embeddings.word_embeddings.weight" in ckpt_keys
        or "embeddings.LayerNorm.weight" in ckpt_keys
        or "embeddings.LayerNorm.gamma" in ckpt_keys
        or any(k.startswith("encoder.layer.") for k in ckpt_keys)
    )
    matched = [pfx for flag, pfx in ((has_bert, "bert."), (has_roberta, "roberta."), (has_bare, "")) if flag]
    if len(matched) > 1:
        labels = ", ".join(repr(p) if p else "bare ('embeddings'/'encoder')" for p in matched)
        raise ValueError(
            f"{os.fspath(path)}: ambiguous safetensors key prefix: checkpoint contains multiple prefixes ({labels})"
        )
    if not matched:
        raise ValueError(
            f"{os.fspath(path)}: cannot detect safetensors key prefix: none of 'bert.*', 'roberta.*', or "
            "bare ('embeddings'/'encoder') encoder keys found"
        )
    return matched[0]


def _compute_position_ids(seq_arr: np.ndarray, cfg: EncoderConfig) -> np.ndarray:
    """Compute exact HF encoder position IDs (supporting RoBERTa/XLM-RoBERTa ``pad_token_id`` offset)."""
    ln = int(seq_arr.shape[0])
    if ln == 0:
        return np.empty((0,), dtype=np.int32)
    pos_offset = cfg.position_id_offset
    if pos_offset == 0:
        pos = np.arange(ln, dtype=np.int32)
    else:
        # Matches HF create_position_ids_from_input_ids: pad -> pad_id, non-pad -> pad_id + 1, pad_id + 2, ...
        pad_id = int(cfg.pad_token_id)
        mask = (seq_arr != pad_id).astype(np.int32)
        pos = np.cumsum(mask, dtype=np.int32) * mask + pad_id
    pos_min = int(pos.min())
    pos_max = int(pos.max())
    if pos_min < 0 or pos_max >= cfg.max_position_embeddings:
        raise ValueError(
            f"BidirectionalEncoder: computed position ID outside [0, {cfg.max_position_embeddings}) "
            f"(min={pos_min}, max={pos_max}, len={ln}, position_id_offset={pos_offset})"
        )
    return pos


def _resolve_layernorm_keys(
    path: str | os.PathLike[str],
    site_prefix: str,
    ckpt_keys: set[str],
) -> tuple[str, str]:
    """Resolve ``(.weight/.bias)`` vs legacy ``(.gamma/.beta)`` for one LayerNorm site (fail loud if both exist)."""
    w_std = f"{site_prefix}.weight"
    w_leg = f"{site_prefix}.gamma"
    b_std = f"{site_prefix}.bias"
    b_leg = f"{site_prefix}.beta"
    if w_std in ckpt_keys and w_leg in ckpt_keys:
        raise ValueError(
            f"{os.fspath(path)}: ambiguous LayerNorm scale keys: both {w_std!r} and {w_leg!r} exist"
        )
    if b_std in ckpt_keys and b_leg in ckpt_keys:
        raise ValueError(
            f"{os.fspath(path)}: ambiguous LayerNorm bias keys: both {b_std!r} and {b_leg!r} exist"
        )
    w_key = w_leg if (w_leg in ckpt_keys and w_std not in ckpt_keys) else w_std
    b_key = b_leg if (b_leg in ckpt_keys and b_std not in ckpt_keys) else b_std
    return w_key, b_key


def _normalize_pooling(pooling: str) -> tuple[str, int]:
    if not isinstance(pooling, str):
        raise TypeError(f"pooling must be a str ('cls', 'mean', or 'last_token'), got {type(pooling).__name__}")
    norm = pooling.strip().lower()
    mode = _POOL_NAME_TO_MODE.get(norm)
    if mode is None:
        raise ValueError(f"unsupported pooling {pooling!r}; expected one of 'cls', 'mean', 'last_token'")
    return norm, mode


def _normalize_output_dtype(dtype: str | sleek.dtype) -> tuple[str, sleek.dtype]:
    if dtype is sleek.float32:
        return "float32", sleek.float32
    if dtype is sleek.bfloat16:
        return "bfloat16", sleek.bfloat16
    if dtype is np.float32 or dtype == np.dtype(np.float32):
        return "float32", sleek.float32
    if isinstance(dtype, str):
        norm = dtype.strip().lower()
        if norm in ("float32", "f32", "fp32"):
            return "float32", sleek.float32
        if norm in ("bfloat16", "bf16"):
            return "bfloat16", sleek.bfloat16
    raise ValueError(f"unsupported output dtype {dtype!r}; expected 'float32'/sleek.float32 or 'bfloat16'/sleek.bfloat16")


def _tensor_nbytes(t: sleek.Tensor | None) -> int:
    if t is None:
        return 0
    return int(t.numel()) * int(t.element_size())


def _block_mask_nbytes(bm: GpuDocumentBlockMask | None) -> int:
    if bm is None:
        return 0
    return (
        _tensor_nbytes(bm.kv_num_blocks)
        + _tensor_nbytes(bm.kv_indices)
        + _tensor_nbytes(bm.q_num_blocks)
        + _tensor_nbytes(bm.q_indices)
        + _tensor_nbytes(bm.q_sem_ranks)
        + _tensor_nbytes(bm.block_state)
        + _tensor_nbytes(bm.rank_grid)
    )


def _validate_int_sequence(
    seq: Any,
    *,
    upper_bound: int,
    kind: str,
    label: str,
    idx: int,
    fn: str,
) -> np.ndarray:
    """Validate a 1-D integer sequence (rejecting ``bool`` and checking bounds BEFORE ``int32`` cast)."""
    if isinstance(seq, (str, bytes, bool, int, np.integer)):
        raise TypeError(f"{fn}: {kind}[{idx}] must be a sequence of ints, got {type(seq).__name__}")
    if isinstance(seq, np.ndarray):
        if seq.ndim != 1:
            raise ValueError(f"{fn}: {kind}[{idx}] must be 1-D, got shape {seq.shape}")
        if seq.dtype == np.bool_ or not np.issubdtype(seq.dtype, np.integer):
            raise TypeError(f"{fn}: {kind}[{idx}] must contain integers (not bool), got dtype {seq.dtype}")
        if seq.size == 0:
            return np.empty((0,), dtype=np.int32)
        lo = int(seq.min())
        hi = int(seq.max())
        if lo < 0 or hi >= upper_bound:
            raise ValueError(
                f"{fn}: {kind}[{idx}] contains {label} outside [0, {upper_bound}) (min={lo}, max={hi})"
            )
        return np.ascontiguousarray(seq, dtype=np.int32)

    vals: list[int] = []
    for elem in seq:
        if isinstance(elem, bool) or not isinstance(elem, (int, np.integer)):
            raise TypeError(
                f"{fn}: {kind}[{idx}] must contain integers (not bool), got {type(elem).__name__}"
            )
        iv = int(elem)
        if iv < 0 or iv >= upper_bound:
            raise ValueError(f"{fn}: {kind}[{idx}] contains {label} outside [0, {upper_bound}) (got {iv})")
        vals.append(iv)
    return np.asarray(vals, dtype=np.int32)


def _compute_splitk_shape(cfg: EncoderConfig, max_tokens: int) -> tuple[int, int, int]:
    """Choose ``(M, N, split_k)`` for the shared BF16 ``SplitKWorkspace`` sized for ``min(max_tokens, 512)``."""
    h = cfg.hidden_size
    inter = cfg.intermediate_size
    sk_m = min(max_tokens, 512)
    sk_n = max(3 * h, inter)
    eff_target = str(resolve_target(None, fallback="sm_120a") or "sm_120a")

    projs = ((3 * h, h), (h, h), (inter, h), (h, inter))
    m_probes = sorted({m for m in (8, 16, 32, 64, 128, 256, sk_m) if 8 <= m <= sk_m})
    max_elems = 0
    for n_dim, k_dim in projs:
        if n_dim < 512 or k_dim < 64 or (n_dim % 16) != 0 or (k_dim % 64) != 0:
            continue
        for m in m_probes:
            sk = splitk.choose_split_k(m, n_dim, k_dim, precision="bf16", target=eff_target)
            if sk > 1:
                max_elems = max(max_elems, sk * m * n_dim)

    base_elems = sk_m * sk_n
    sk_splits = max(1, (max_elems + base_elems - 1) // base_elems) if max_elems > 0 else 1
    return sk_m, sk_n, sk_splits


# ---------------------------------------------------------------------------
# 1. Arena-Backed Bidirectional Encoder Weights
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EncoderLayerWeights:
    """Zero-copy BF16 arena views for one bidirectional encoder transformer layer."""

    qkv_proj: sleek.Tensor
    qkv_bias: sleek.Tensor
    o_proj: sleek.Tensor
    o_bias: sleek.Tensor
    attn_ln_w: sleek.Tensor
    attn_ln_b: sleek.Tensor
    fc1_proj: sleek.Tensor
    fc1_bias: sleek.Tensor
    fc2_proj: sleek.Tensor
    fc2_bias: sleek.Tensor
    ffn_ln_w: sleek.Tensor
    ffn_ln_b: sleek.Tensor

    @property
    def q_proj(self) -> sleek.Tensor:
        h = int(self.o_proj.shape[0])
        return self.qkv_proj[:h]

    @property
    def k_proj(self) -> sleek.Tensor:
        h = int(self.o_proj.shape[0])
        return self.qkv_proj[h : 2 * h]

    @property
    def v_proj(self) -> sleek.Tensor:
        h = int(self.o_proj.shape[0])
        return self.qkv_proj[2 * h :]

    @property
    def q_bias(self) -> sleek.Tensor:
        h = int(self.o_proj.shape[0])
        return self.qkv_bias[:h]

    @property
    def k_bias(self) -> sleek.Tensor:
        h = int(self.o_proj.shape[0])
        return self.qkv_bias[h : 2 * h]

    @property
    def v_bias(self) -> sleek.Tensor:
        h = int(self.o_proj.shape[0])
        return self.qkv_bias[2 * h :]


class EncoderWeights:
    """Immutable bidirectional encoder parameter container backed by a single contiguous BF16 ``Arena``.

    Packs ``query``/``key``/``value`` weights into ``qkv_proj [3*H, H]`` and biases into
    ``qkv_bias [3*H]`` so every layer's QKV projection executes as a single ``linear_bf16`` call.
    Each instance carries a process-monotonic ``generation`` counter for safe graph caching.
    """

    def __init__(self, cfg: EncoderConfig, ar: arena.Arena) -> None:
        if not isinstance(cfg, EncoderConfig):
            raise TypeError(f"EncoderWeights requires an EncoderConfig, got {type(cfg).__name__}")
        self.cfg: EncoderConfig = cfg
        self.arena: arena.Arena = ar
        self.generation: int = next(_ENCODER_WEIGHTS_GEN)
        views = ar.views("w")
        self.word_emb: sleek.Tensor = views["embeddings.word_embeddings.weight"]
        self.pos_emb: sleek.Tensor = views["embeddings.position_embeddings.weight"]
        self.type_emb: sleek.Tensor = views["embeddings.token_type_embeddings.weight"]
        self.embed_ln_w: sleek.Tensor = views["embeddings.LayerNorm.weight"]
        self.embed_ln_b: sleek.Tensor = views["embeddings.LayerNorm.bias"]

        layers: list[EncoderLayerWeights] = []
        for i in range(cfg.num_hidden_layers):
            p = f"encoder.layer.{i}"
            layers.append(
                EncoderLayerWeights(
                    qkv_proj=views[f"{p}.attention.self.qkv.weight"],
                    qkv_bias=views[f"{p}.attention.self.qkv.bias"],
                    o_proj=views[f"{p}.attention.output.dense.weight"],
                    o_bias=views[f"{p}.attention.output.dense.bias"],
                    attn_ln_w=views[f"{p}.attention.output.LayerNorm.weight"],
                    attn_ln_b=views[f"{p}.attention.output.LayerNorm.bias"],
                    fc1_proj=views[f"{p}.intermediate.dense.weight"],
                    fc1_bias=views[f"{p}.intermediate.dense.bias"],
                    fc2_proj=views[f"{p}.output.dense.weight"],
                    fc2_bias=views[f"{p}.output.dense.bias"],
                    ffn_ln_w=views[f"{p}.output.LayerNorm.weight"],
                    ffn_ln_b=views[f"{p}.output.LayerNorm.bias"],
                )
            )
        self.layers: tuple[EncoderLayerWeights, ...] = tuple(layers)

    @property
    def total_bytes(self) -> int:
        st = self.arena.storage("w")
        return int(st.numel()) * int(st.element_size())

    @staticmethod
    def layout_for(cfg: EncoderConfig) -> arena.Layout:
        """Build the contiguous 64-element-aligned BF16 ``sleek.arena.Layout`` for ``cfg``."""
        if not isinstance(cfg, EncoderConfig):
            raise TypeError(f"EncoderWeights.layout_for requires an EncoderConfig, got {type(cfg).__name__}")
        h = cfg.hidden_size
        inter = cfg.intermediate_size
        groups: list[tuple[str, list[tuple[str, tuple[int, ...]]]]] = [
            (
                "embed",
                [
                    ("embeddings.word_embeddings.weight", (cfg.vocab_size, h)),
                    ("embeddings.position_embeddings.weight", (cfg.max_position_embeddings, h)),
                    ("embeddings.token_type_embeddings.weight", (cfg.type_vocab_size, h)),
                    ("embeddings.LayerNorm.weight", (h,)),
                    ("embeddings.LayerNorm.bias", (h,)),
                ],
            )
        ]
        for i in range(cfg.num_hidden_layers):
            p = f"encoder.layer.{i}"
            groups.append(
                (
                    f"layer_{i}",
                    [
                        (f"{p}.attention.self.qkv.weight", (3 * h, h)),
                        (f"{p}.attention.self.qkv.bias", (3 * h,)),
                        (f"{p}.attention.output.dense.weight", (h, h)),
                        (f"{p}.attention.output.dense.bias", (h,)),
                        (f"{p}.attention.output.LayerNorm.weight", (h,)),
                        (f"{p}.attention.output.LayerNorm.bias", (h,)),
                        (f"{p}.intermediate.dense.weight", (inter, h)),
                        (f"{p}.intermediate.dense.bias", (inter,)),
                        (f"{p}.output.dense.weight", (h, inter)),
                        (f"{p}.output.dense.bias", (h,)),
                        (f"{p}.output.LayerNorm.weight", (h,)),
                        (f"{p}.output.LayerNorm.bias", (h,)),
                    ],
                )
            )
        return arena.Layout(groups, align=64)

    @classmethod
    def allocate_empty(cls, cfg: EncoderConfig, *, device: str = "cuda") -> EncoderWeights:
        """Allocate a zero-filled ``EncoderWeights`` arena with zero disk I/O (supports ``sleek.memory.planning(...)``)."""
        lay = cls.layout_for(cfg)
        ar = arena.Arena(lay, {"w": sleek.bfloat16}, device=device)
        return cls(cfg, ar)

    @classmethod
    def from_safetensors(
        cls,
        cfg: EncoderConfig,
        path: str | os.PathLike[str],
        *,
        device: str = "cuda",
        threads: int = 8,
        cast_dtypes: bool = True,
    ) -> EncoderWeights:
        """Strictly load bidirectional encoder weights from Hugging Face ``safetensors`` into one BF16 arena."""
        if not isinstance(cfg, EncoderConfig):
            raise TypeError(f"EncoderWeights.from_safetensors requires an EncoderConfig, got {type(cfg).__name__}")
        ckpt_keys = _inspect_encoder_safetensors_headers(path)
        kp = _detect_encoder_key_prefix(path, ckpt_keys)

        lay = cls.layout_for(cfg)
        ar = arena.Arena(lay, {"w": sleek.bfloat16}, device=device)
        views = ar.views("w")
        h = cfg.hidden_size

        emb_ln_w_k, emb_ln_b_k = _resolve_layernorm_keys(path, f"{kp}embeddings.LayerNorm", ckpt_keys)
        dst: dict[str, sleek.Tensor] = {
            f"{kp}embeddings.word_embeddings.weight": views["embeddings.word_embeddings.weight"],
            f"{kp}embeddings.position_embeddings.weight": views["embeddings.position_embeddings.weight"],
            f"{kp}embeddings.token_type_embeddings.weight": views["embeddings.token_type_embeddings.weight"],
            emb_ln_w_k: views["embeddings.LayerNorm.weight"],
            emb_ln_b_k: views["embeddings.LayerNorm.bias"],
        }
        for i in range(cfg.num_hidden_layers):
            vp = f"encoder.layer.{i}"
            sp = f"{kp}encoder.layer.{i}"
            qkv = views[f"{vp}.attention.self.qkv.weight"]
            qkv_b = views[f"{vp}.attention.self.qkv.bias"]
            attn_ln_w_k, attn_ln_b_k = _resolve_layernorm_keys(path, f"{sp}.attention.output.LayerNorm", ckpt_keys)
            ffn_ln_w_k, ffn_ln_b_k = _resolve_layernorm_keys(path, f"{sp}.output.LayerNorm", ckpt_keys)

            dst[f"{sp}.attention.self.query.weight"] = qkv[:h]
            dst[f"{sp}.attention.self.key.weight"] = qkv[h : 2 * h]
            dst[f"{sp}.attention.self.value.weight"] = qkv[2 * h :]
            dst[f"{sp}.attention.self.query.bias"] = qkv_b[:h]
            dst[f"{sp}.attention.self.key.bias"] = qkv_b[h : 2 * h]
            dst[f"{sp}.attention.self.value.bias"] = qkv_b[2 * h :]
            dst[f"{sp}.attention.output.dense.weight"] = views[f"{vp}.attention.output.dense.weight"]
            dst[f"{sp}.attention.output.dense.bias"] = views[f"{vp}.attention.output.dense.bias"]
            dst[attn_ln_w_k] = views[f"{vp}.attention.output.LayerNorm.weight"]
            dst[attn_ln_b_k] = views[f"{vp}.attention.output.LayerNorm.bias"]
            dst[f"{sp}.intermediate.dense.weight"] = views[f"{vp}.intermediate.dense.weight"]
            dst[f"{sp}.intermediate.dense.bias"] = views[f"{vp}.intermediate.dense.bias"]
            dst[f"{sp}.output.dense.weight"] = views[f"{vp}.output.dense.weight"]
            dst[f"{sp}.output.dense.bias"] = views[f"{vp}.output.dense.bias"]
            dst[ffn_ln_w_k] = views[f"{vp}.output.LayerNorm.weight"]
            dst[ffn_ln_b_k] = views[f"{vp}.output.LayerNorm.bias"]

        sleek_io.load_safetensors_dir(
            path,
            into=dst,
            threads=threads,
            strict_align=False,
            strict=True,
            cast_dtypes=cast_dtypes,
            ignore_keys=_ENCODER_IGNORE_KEYS,
        )
        return cls(cfg, ar)

    from_safetensors_dir = from_safetensors


# ---------------------------------------------------------------------------
# 2. Static-Slab Encoder Workspace (L1 sleek.memory.Workspace Protocol)
# ---------------------------------------------------------------------------


def _words4(nbytes: int) -> int:
    return max(1, (int(nbytes) + 3) // 4)


def _encoder_workspace_layout(
    cfg: EncoderConfig,
    *,
    max_tokens: int = 2048,
    max_seq: int | None = None,
    max_batch: int = 64,
) -> arena.Layout:
    """Build a CPU-only 4-byte-word :class:`sleek.memory.Layout` describing ``EncoderWorkspace`` VRAM."""
    if not isinstance(cfg, EncoderConfig):
        raise TypeError(f"EncoderWorkspace.spec requires an EncoderConfig, got {type(cfg).__name__}")
    mt = _require_positive_int(max_tokens, "max_tokens", "EncoderWorkspace.spec")
    mb = _require_positive_int(max_batch, "max_batch", "EncoderWorkspace.spec")
    max_seq_cap = cfg.max_sequence_length
    ms = max_seq_cap if max_seq is None else _require_positive_int(max_seq, "max_seq", "EncoderWorkspace.spec")
    if ms > max_seq_cap:
        raise ValueError(
            f"EncoderWorkspace.spec: max_seq={ms} exceeds cfg.max_sequence_length={max_seq_cap} "
            f"(max_position_embeddings={cfg.max_position_embeddings}, position_id_offset={cfg.position_id_offset})"
        )

    h = cfg.hidden_size
    inter = cfg.intermediate_size
    qkv_or_ffn_dim = max(3 * h, inter)
    sk_m, sk_n, sk_splits = _compute_splitk_shape(cfg, mt)

    groups: list[tuple[str, list[tuple[str, tuple[int, ...]]]]] = [
        (
            "activations",
            [
                ("h0", (_words4(mt * h * 2),)),
                ("h1", (_words4(mt * h * 2),)),
                ("qkv_or_ffn", (_words4(mt * qkv_or_ffn_dim * 2),)),
                ("q_buf", (_words4(mt * h * 2),)),
                ("k_buf", (_words4(mt * h * 2),)),
                ("v_buf", (_words4(mt * h * 2),)),
                ("attn_out", (_words4(mt * h * 2),)),
                ("proj_out", (_words4(mt * h * 2),)),
            ],
        ),
    ]
    if cfg.head_dim in (64, 128):
        nq = (mt + 63) // 64
        nkv = nq
        bm_bytes = nq * 4 + nq * nkv * 4 + nkv * 4 + nkv * nq * 4 + nkv * nq * 4 + nq * nkv + nq * nkv * 4
        groups.append(
            (
                "attention",
                [
                    ("lse_buf", (_words4(mt * cfg.num_attention_heads * 4),)),
                    ("doc_block_mask", (_words4(bm_bytes),)),
                ],
            )
        )
    groups.extend(
        [
            ("splitk", [("splitk_partials", (_words4(sk_splits * sk_m * sk_n * 4),))]),
            (
                "metadata",
                [
                    ("token_ids_dev", (mt,)),
                    ("positions_dev", (mt,)),
                    ("token_type_ids_dev", (mt,)),
                    ("cu_seqlens_dev", (mb + 1,)),
                    ("doc_ids_dev", (mt,)),
                ],
            ),
            (
                "outputs",
                [
                    ("out_emb_f32", (mb * h,)),
                    ("out_emb_bf16", (_words4(mb * h * 2),)),
                ],
            ),
        ]
    )
    return arena.Layout(groups, align=16)


class _WorkspaceSpecDescriptor:
    """Allow ``EncoderWorkspace.spec(cfg=...)`` on the class AND ``ws.spec()`` on live instances."""

    def __get__(self, obj: Any, cls: type[Any] | None = None) -> Any:
        if obj is None:
            return functools.partial(self._call_cls, cls)
        return functools.partial(self._call_inst, obj)

    @staticmethod
    def _call_cls(cls: type[Any], **shape: Any) -> arena.Layout:
        del cls
        if not shape:
            return arena.Layout([("workspace", ())])
        cfg = shape.pop("cfg", None)
        if cfg is None:
            cfg = shape.pop("config", None)
        if cfg is None:
            raise ValueError("EncoderWorkspace.spec(...) requires cfg=EncoderConfig (or no args for empty layout)")
        max_tokens = shape.pop("max_tokens", 2048)
        max_seq = shape.pop("max_seq", None)
        max_batch = shape.pop("max_batch", 64)
        if shape:
            raise ValueError(f"EncoderWorkspace.spec: unexpected keyword argument(s): {sorted(shape)}")
        return _encoder_workspace_layout(cfg, max_tokens=max_tokens, max_seq=max_seq, max_batch=max_batch)

    @staticmethod
    def _call_inst(obj: EncoderWorkspace, **shape: Any) -> arena.Layout:
        if not shape:
            return _encoder_workspace_layout(
                obj.cfg,
                max_tokens=obj.max_tokens,
                max_seq=obj.max_seq,
                max_batch=obj.max_batch,
            )
        cfg = shape.pop("cfg", obj.cfg)
        max_tokens = shape.pop("max_tokens", obj.max_tokens)
        max_seq = shape.pop("max_seq", obj.max_seq)
        max_batch = shape.pop("max_batch", obj.max_batch)
        if shape:
            raise ValueError(f"EncoderWorkspace.spec: unexpected keyword argument(s): {sorted(shape)}")
        return _encoder_workspace_layout(cfg, max_tokens=max_tokens, max_seq=max_seq, max_batch=max_batch)


@dataclass
class EncoderWorkspace:
    """Pre-allocated static-slab workspace for bidirectional encoder inference (zero per-call allocs).

    Implements the L1 :class:`sleek.memory.Workspace` protocol (``spec()`` and ``bind()``) and
    supports CPU-only memory planning inside ``with sleek.memory.planning(...) as plan:``.
    """

    cfg: EncoderConfig
    max_tokens: int
    max_seq: int
    max_batch: int
    device: str
    # Ping-pong hidden states and single-layer scratch
    h0: sleek.Tensor
    h1: sleek.Tensor
    qkv_or_ffn: sleek.Tensor
    q_buf: sleek.Tensor
    k_buf: sleek.Tensor
    v_buf: sleek.Tensor
    attn_out: sleek.Tensor
    proj_out: sleek.Tensor
    # Split-K GEMM partials workspace (sized for min(max_tokens, 512))
    splitk_ws: splitk.SplitKWorkspace | None
    # Optional TC bidirectional varlen attention scratch (only when head_dim in (64, 128))
    lse_buf: sleek.Tensor | None
    doc_block_mask: GpuDocumentBlockMask | None
    # Device metadata buffers
    token_ids_dev: sleek.Tensor
    positions_dev: sleek.Tensor
    token_type_ids_dev: sleek.Tensor
    cu_seqlens_dev: sleek.Tensor
    doc_ids_dev: sleek.Tensor
    # Pinned host staging buffers for asynchronous H2D metadata updates
    token_ids_host: sleek.Tensor
    positions_host: sleek.Tensor
    token_type_ids_host: sleek.Tensor
    cu_seqlens_host: sleek.Tensor
    doc_ids_host: sleek.Tensor
    # Device output staging buffers
    out_emb_f32: sleek.Tensor
    out_emb_bf16: sleek.Tensor
    generation: int = field(default_factory=lambda: next(_ENCODER_WS_GEN))
    _bound_region: memory.Region | None = field(default=None, repr=False)
    _graph_cache: dict[tuple[Any, ...], sleek.cuda.CUDAGraph] = field(default_factory=dict, repr=False)
    _h2d_event: sleek.cuda.Event = field(default_factory=sleek.cuda.Event, repr=False)
    _compute_done_event: sleek.cuda.Event = field(default_factory=sleek.cuda.Event, repr=False)
    _last_stream_handle: int | None = field(default=None, repr=False)

    spec = _WorkspaceSpecDescriptor()

    @classmethod
    def allocate(
        cls,
        cfg: EncoderConfig,
        *,
        max_tokens: int = 2048,
        max_seq: int | None = None,
        max_batch: int = 64,
        device: str = "cuda",
    ) -> EncoderWorkspace:
        """Allocate all static device and pinned host buffers for ``cfg`` (CPU ``planning()`` safe)."""
        fn = "EncoderWorkspace.allocate"
        if not isinstance(cfg, EncoderConfig):
            raise TypeError(f"{fn}: cfg must be an EncoderConfig, got {type(cfg).__name__}")
        mt = _require_positive_int(max_tokens, "max_tokens", fn)
        mb = _require_positive_int(max_batch, "max_batch", fn)
        max_seq_cap = cfg.max_sequence_length
        ms = max_seq_cap if max_seq is None else _require_positive_int(max_seq, "max_seq", fn)
        if ms > max_seq_cap:
            raise ValueError(
                f"{fn}: max_seq={ms} exceeds cfg.max_sequence_length={max_seq_cap} "
                f"(max_position_embeddings={cfg.max_position_embeddings}, position_id_offset={cfg.position_id_offset})"
            )

        h = cfg.hidden_size
        n_heads = cfg.num_attention_heads
        hd = cfg.head_dim
        qkv_or_ffn_dim = max(3 * h, cfg.intermediate_size)
        bf16 = sleek.bfloat16
        i32 = sleek.int32
        f32 = sleek.float32
        is_cuda = _is_cuda_device_spec(device)

        h0 = sleek.empty((mt, h), dtype=bf16, device=device)
        h1 = sleek.empty((mt, h), dtype=bf16, device=device)
        qkv_or_ffn = sleek.empty((mt, qkv_or_ffn_dim), dtype=bf16, device=device)
        q_buf = sleek.empty((mt, n_heads, hd), dtype=bf16, device=device)
        k_buf = sleek.empty((mt, n_heads, hd), dtype=bf16, device=device)
        v_buf = sleek.empty((mt, n_heads, hd), dtype=bf16, device=device)
        attn_out = sleek.empty((mt, h), dtype=bf16, device=device)
        proj_out = sleek.empty((mt, h), dtype=bf16, device=device)

        sk_m, sk_n, sk_splits = _compute_splitk_shape(cfg, mt)
        splitk_ws = splitk.SplitKWorkspace.allocate(sk_m, sk_n, sk_splits) if is_cuda else None

        lse_buf: sleek.Tensor | None = None
        doc_block_mask: GpuDocumentBlockMask | None = None
        if hd in (64, 128):
            lse_buf = sleek.empty((mt, n_heads), dtype=f32, device=device)
            doc_block_mask = allocate_document_block_mask_gpu(
                1,
                mt,
                q_block_size=64,
                kv_block_size=64,
                causal=False,
                device=device,
            )

        token_ids_dev = sleek.zeros((mt,), dtype=i32, device=device)
        positions_dev = sleek.zeros((mt,), dtype=i32, device=device)
        token_type_ids_dev = sleek.zeros((mt,), dtype=i32, device=device)
        cu_seqlens_dev = sleek.zeros((mb + 1,), dtype=i32, device=device)
        doc_ids_dev = sleek.zeros((mt,), dtype=i32, device=device)

        token_ids_host = sleek.zeros((mt,), dtype=i32, device="cpu", pin_memory=is_cuda)
        positions_host = sleek.zeros((mt,), dtype=i32, device="cpu", pin_memory=is_cuda)
        token_type_ids_host = sleek.zeros((mt,), dtype=i32, device="cpu", pin_memory=is_cuda)
        cu_seqlens_host = sleek.zeros((mb + 1,), dtype=i32, device="cpu", pin_memory=is_cuda)
        doc_ids_host = sleek.zeros((mt,), dtype=i32, device="cpu", pin_memory=is_cuda)

        out_emb_f32 = sleek.empty((mb, h), dtype=f32, device=device)
        out_emb_bf16 = sleek.empty((mb, h), dtype=bf16, device=device)

        return cls(
            cfg=cfg,
            max_tokens=mt,
            max_seq=ms,
            max_batch=mb,
            device=str(device),
            h0=h0,
            h1=h1,
            qkv_or_ffn=qkv_or_ffn,
            q_buf=q_buf,
            k_buf=k_buf,
            v_buf=v_buf,
            attn_out=attn_out,
            proj_out=proj_out,
            splitk_ws=splitk_ws,
            lse_buf=lse_buf,
            doc_block_mask=doc_block_mask,
            token_ids_dev=token_ids_dev,
            positions_dev=positions_dev,
            token_type_ids_dev=token_type_ids_dev,
            cu_seqlens_dev=cu_seqlens_dev,
            doc_ids_dev=doc_ids_dev,
            token_ids_host=token_ids_host,
            positions_host=positions_host,
            token_type_ids_host=token_type_ids_host,
            cu_seqlens_host=cu_seqlens_host,
            doc_ids_host=doc_ids_host,
            out_emb_f32=out_emb_f32,
            out_emb_bf16=out_emb_bf16,
        )

    def bind(self, region: memory.Region) -> None:
        """Record an externally placed L1 :class:`sleek.memory.Region` (implements ``sleek.memory.Workspace``)."""
        self._bound_region = region

    def _device_tensors(self) -> tuple[sleek.Tensor, ...]:
        bufs: list[sleek.Tensor] = [
            self.h0,
            self.h1,
            self.qkv_or_ffn,
            self.q_buf,
            self.k_buf,
            self.v_buf,
            self.attn_out,
            self.proj_out,
            self.token_ids_dev,
            self.positions_dev,
            self.token_type_ids_dev,
            self.cu_seqlens_dev,
            self.doc_ids_dev,
            self.out_emb_f32,
            self.out_emb_bf16,
        ]
        if self.splitk_ws is not None:
            bufs.append(self.splitk_ws.partials)
        if self.lse_buf is not None:
            bufs.append(self.lse_buf)
        if self.doc_block_mask is not None:
            bm = self.doc_block_mask
            bufs.extend(
                (
                    bm.kv_num_blocks,
                    bm.kv_indices,
                    bm.q_num_blocks,
                    bm.q_indices,
                    bm.q_sem_ranks,
                    bm.block_state,
                    bm.rank_grid,
                )
            )
        return tuple(bufs)

    @property
    def vram_bytes(self) -> int:
        """Total device bytes owned by this workspace (exact sum across activations, Split-K, attention, metadata, outputs)."""
        return sum(_tensor_nbytes(t) for t in self._device_tensors())

    @property
    def pinned_host_bytes(self) -> int:
        """Total host staging bytes owned by this workspace."""
        return (
            _tensor_nbytes(self.token_ids_host)
            + _tensor_nbytes(self.positions_host)
            + _tensor_nbytes(self.token_type_ids_host)
            + _tensor_nbytes(self.cu_seqlens_host)
            + _tensor_nbytes(self.doc_ids_host)
        )

    def _slice_doc_block_mask(self, total_t: int, q_block_size: int, kv_block_size: int) -> GpuDocumentBlockMask:
        """Return a zero-allocation contiguous ``GpuDocumentBlockMask`` view over pre-allocated buffers for ``total_t``."""
        base = self.doc_block_mask
        if base is None:
            raise RuntimeError("doc_block_mask was not allocated for this EncoderWorkspace")
        nq = (total_t + q_block_size - 1) // q_block_size
        nkv = (total_t + kv_block_size - 1) // kv_block_size
        if (
            nq > int(base.kv_num_blocks.numel())
            or nkv > int(base.q_num_blocks.numel())
            or (nq * nkv) > int(base.kv_indices.numel())
        ):
            raise ValueError(
                f"EncoderWorkspace.doc_block_mask capacity ({base.n_q_blocks}x{base.n_kv_blocks}) "
                f"cannot fit ({nq}x{nkv}) for total_T={total_t}, tile=({q_block_size}, {kv_block_size})"
            )
        return GpuDocumentBlockMask(
            batch_size=1,
            num_heads=1,
            q_len=total_t,
            kv_len=total_t,
            q_block_size=q_block_size,
            kv_block_size=kv_block_size,
            kv_num_blocks=base.kv_num_blocks.reshape((-1,))[:nq].reshape((1, 1, nq)),
            kv_indices=base.kv_indices.reshape((-1,))[: nq * nkv].reshape((1, 1, nq, nkv)),
            q_num_blocks=base.q_num_blocks.reshape((-1,))[:nkv].reshape((1, 1, nkv)),
            q_indices=base.q_indices.reshape((-1,))[: nkv * nq].reshape((1, 1, nkv, nq)),
            q_sem_ranks=base.q_sem_ranks.reshape((-1,))[: nkv * nq].reshape((1, 1, nkv, nq)),
            block_state=base.block_state.reshape((-1,))[: nq * nkv].reshape((1, 1, nq, nkv)),
            rank_grid=base.rank_grid.reshape((-1,))[: nq * nkv].reshape((1, 1, nq, nkv)),
            doc_causal=False,
            doc_window=0,
        )

    def explain(self) -> str:
        """Render a human- and agent-readable VRAM breakdown for this workspace."""
        act_b = (
            _tensor_nbytes(self.h0)
            + _tensor_nbytes(self.h1)
            + _tensor_nbytes(self.qkv_or_ffn)
            + _tensor_nbytes(self.q_buf)
            + _tensor_nbytes(self.k_buf)
            + _tensor_nbytes(self.v_buf)
            + _tensor_nbytes(self.attn_out)
            + _tensor_nbytes(self.proj_out)
        )
        attn_b = _tensor_nbytes(self.lse_buf) + _block_mask_nbytes(self.doc_block_mask)
        sk_b = self.splitk_ws.nbytes if self.splitk_ws is not None else 0
        meta_b = (
            _tensor_nbytes(self.token_ids_dev)
            + _tensor_nbytes(self.positions_dev)
            + _tensor_nbytes(self.token_type_ids_dev)
            + _tensor_nbytes(self.cu_seqlens_dev)
            + _tensor_nbytes(self.doc_ids_dev)
        )
        out_b = _tensor_nbytes(self.out_emb_f32) + _tensor_nbytes(self.out_emb_bf16)
        tot = self.vram_bytes
        mib = float(1 << 20)
        cfg = self.cfg
        tc_note = (
            f"{attn_b:,} B ({attn_b / mib:.3f} MiB) [lse + GpuDocumentBlockMask]"
            if self.doc_block_mask is not None
            else f"0 B (portable varlen attention; head_dim={cfg.head_dim} not in {{64, 128}})"
        )
        lines = [
            f"EncoderWorkspace(model_type={cfg.model_type!r}, H={cfg.hidden_size}, inter={cfg.intermediate_size}, "
            f"L={cfg.num_hidden_layers}, heads={cfg.num_attention_heads}, D={cfg.head_dim}, device={self.device!r})",
            f"  capacity    : max_tokens={self.max_tokens}, max_seq={self.max_seq}, max_batch={self.max_batch}",
            f"  total VRAM  : {tot:,} B ({tot / mib:.3f} MiB) | pinned_host={self.pinned_host_bytes:,} B "
            "| cuda_graph_private_pool=0 B",
            f"  activations : {act_b:,} B ({act_b / mib:.3f} MiB) [h0, h1, qkv_or_ffn, q/k/v, attn_out, proj_out]",
            f"  tc_attn_aux : {tc_note}",
            f"  splitk_ws   : {sk_b:,} B ({sk_b / mib:.3f} MiB)",
            f"  metadata    : {meta_b:,} B ({meta_b / mib:.3f} MiB)",
            f"  outputs     : {out_b:,} B ({out_b / mib:.3f} MiB) [out_emb_f32 + out_emb_bf16]",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Bidirectional Encoder Runtime
# ---------------------------------------------------------------------------


class BidirectionalEncoder:
    """Bidirectional transformer encoder with packed varlen and bucketed ``B=1`` ``CUDAGraph`` execution."""

    def __init__(
        self,
        cfg: EncoderConfig,
        weights: EncoderWeights,
        workspace: EncoderWorkspace,
        *,
        graph_buckets: Sequence[int] = (8, 16, 32, 64, 128, 256, 512),
        use_graph: bool = True,
        target: str | None = None,
    ) -> None:
        if not isinstance(cfg, EncoderConfig):
            raise TypeError(f"BidirectionalEncoder requires an EncoderConfig, got {type(cfg).__name__}")
        if not isinstance(weights, EncoderWeights):
            raise TypeError(f"BidirectionalEncoder requires EncoderWeights, got {type(weights).__name__}")
        if not isinstance(workspace, EncoderWorkspace):
            raise TypeError(f"BidirectionalEncoder requires an EncoderWorkspace, got {type(workspace).__name__}")
        if weights.cfg != cfg:
            raise ValueError(f"BidirectionalEncoder: weights.cfg ({weights.cfg}) != cfg ({cfg})")
        if workspace.cfg != cfg:
            raise ValueError(f"BidirectionalEncoder: workspace.cfg ({workspace.cfg}) != cfg ({cfg})")
        if cfg.head_dim > 128:
            raise ValueError(f"BidirectionalEncoder supports head_dim <= 128, got head_dim={cfg.head_dim}")
        if isinstance(use_graph, bool):
            self._use_graph = use_graph
        else:
            raise TypeError(f"use_graph must be a bool, got {type(use_graph).__name__}")
        if target is not None:
            if not isinstance(target, str) or not target.strip():
                raise ValueError(f"target must be a non-empty SM architecture string or None, got {target!r}")
            target = target.strip()

        if isinstance(graph_buckets, (str, bytes)):
            raise TypeError("graph_buckets must be a sequence of positive ints")
        parsed_buckets: list[int] = []
        for b in graph_buckets:
            bi = _require_positive_int(b, "graph_buckets entry", "BidirectionalEncoder.__init__")
            if bi <= workspace.max_tokens:
                parsed_buckets.append(bi)
        self._graph_buckets: tuple[int, ...] = tuple(sorted(set(parsed_buckets)))

        self.config: EncoderConfig = cfg
        self.weights: EncoderWeights = weights
        self.workspace: EncoderWorkspace = workspace
        self._raw_target: str | None = target
        self._resolved_target: str | None = None
        self._tc_attn_cache: dict[str, Any] = {}
        self._capture_stream: sleek.cuda.Stream | None = None

    @property
    def cfg(self) -> EncoderConfig:
        return self.config

    @property
    def hidden_size(self) -> int:
        return self.config.hidden_size

    @property
    def device(self) -> str:
        return str(self.weights.word_emb.device)

    @property
    def vram_bytes(self) -> int:
        return self.weights.total_bytes + self.workspace.vram_bytes

    @property
    def graph_buckets(self) -> tuple[int, ...]:
        return self._graph_buckets

    @property
    def use_graph(self) -> bool:
        return self._use_graph

    def _eff_target(self) -> str:
        """Lazily resolve and cache the effective SM target outside capture (keeping ``_raw_target`` intact)."""
        if self._resolved_target is not None:
            return self._resolved_target
        if self._raw_target is not None:
            self._resolved_target = str(resolve_target(self._raw_target, fallback="sm_120a") or "sm_120a")
            return self._resolved_target
        if _capture.depth > 0:
            raise sleek.CaptureError(
                "BidirectionalEncoder: target was not resolved before CUDA Graph capture; "
                "warm up eagerly outside sleek.cuda.graph(...) first"
            )
        self._resolved_target = str(resolve_target(None, fallback="sm_120a") or "sm_120a")
        return self._resolved_target

    def _get_tc_attention(self, eff_target: str) -> Any:
        hit = self._tc_attn_cache.get(eff_target)
        if hit is not None:
            return hit
        if _capture.depth > 0:
            raise sleek.CaptureError(
                f"BidirectionalEncoder: bidirectional TC attention (head_dim={self.config.head_dim}, "
                f"target={eff_target!r}) was not compiled before CUDA Graph capture; "
                "warm up eagerly outside sleek.cuda.graph(...) first"
            )
        from sleek.dsl.attention import AttentionVariant

        variant = AttentionVariant(head_dim=self.config.head_dim, causal=False, doc_mask=True)
        compiled = sleek.compile(variant, target=eff_target)
        self._tc_attn_cache[eff_target] = compiled
        return compiled

    def _select_graph_bucket(self, seq_len: int) -> int | None:
        if seq_len <= 0:
            return None
        for b in self._graph_buckets:
            if b >= seq_len:
                return b
        return None

    def _validate_out_tensor(
        self,
        out: sleek.Tensor,
        *,
        expected_shape: tuple[int, int],
        expected_dtype: sleek.dtype,
    ) -> None:
        fn = "BidirectionalEncoder.encode_token_ids"
        if not isinstance(out, sleek.Tensor):
            raise TypeError(f"{fn}: out must be a sleek.Tensor, got {type(out).__name__}")
        if not out.is_cuda:
            raise TypeError(f"{fn}: out must live on CUDA, got device={out.device!r}")
        if not out.is_contiguous():
            raise ValueError(f"{fn}: out must be contiguous")
        if out.is_readonly:
            raise ValueError(f"{fn}: out must be writable")
        if out.dtype is not expected_dtype:
            raise TypeError(f"{fn}: out dtype {dtype_name(out)!r} != requested {dtype_name(expected_dtype)!r}")
        if tuple(int(d) for d in out.shape) != expected_shape:
            raise ValueError(f"{fn}: out shape {tuple(out.shape)} != expected {expected_shape}")
        for buf in self.workspace._device_tensors():
            if _ranges_overlap(out, buf):
                raise ValueError(f"{fn}: out must not alias or overlap EncoderWorkspace buffers")
        if _ranges_overlap(out, self.weights.arena.storage("w")):
            raise ValueError(f"{fn}: out must not alias or overlap EncoderWeights storage")

    def _prepare_sequences(
        self,
        seqs: Sequence[Sequence[int]],
        token_type_seqs: Sequence[Sequence[int]] | None,
    ) -> tuple[list[np.ndarray], list[np.ndarray] | None]:
        fn = "BidirectionalEncoder.encode_token_ids"
        if isinstance(seqs, (str, bytes)):
            raise TypeError(f"{fn}: seqs must be a sequence of token-ID sequences, not {type(seqs).__name__}")
        cfg = self.config
        ws = self.workspace
        tok_arrays: list[np.ndarray] = []
        for idx, seq in enumerate(seqs):
            arr_i32 = _validate_int_sequence(
                seq, upper_bound=cfg.vocab_size, kind="seqs", label="token ID", idx=idx, fn=fn
            )
            seq_len = int(arr_i32.shape[0])
            if seq_len > ws.max_seq:
                raise ValueError(
                    f"{fn}: seqs[{idx}] length {seq_len} exceeds workspace max_seq={ws.max_seq} "
                    f"(model max_sequence_length={cfg.max_sequence_length}, "
                    f"max_position_embeddings={cfg.max_position_embeddings}); truncate inputs to <= {ws.max_seq}"
                )
            if seq_len > ws.max_tokens:
                raise ValueError(
                    f"{fn}: seqs[{idx}] length {seq_len} exceeds workspace max_tokens={ws.max_tokens}; "
                    f"reallocate EncoderWorkspace with max_tokens >= {seq_len} or truncate inputs"
                )
            tok_arrays.append(arr_i32)

        type_arrays: list[np.ndarray] | None = None
        if token_type_seqs is not None:
            if isinstance(token_type_seqs, (str, bytes)):
                raise TypeError(f"{fn}: token_type_seqs must be a sequence of int sequences")
            if len(token_type_seqs) != len(tok_arrays):
                raise ValueError(
                    f"{fn}: token_type_seqs length ({len(token_type_seqs)}) != seqs length ({len(tok_arrays)})"
                )
            type_arrays = []
            for idx, (tseq, tok_arr) in enumerate(zip(token_type_seqs, tok_arrays, strict=True)):
                tarr_i32 = _validate_int_sequence(
                    tseq,
                    upper_bound=cfg.type_vocab_size,
                    kind="token_type_seqs",
                    label="token_type_id",
                    idx=idx,
                    fn=fn,
                )
                if int(tarr_i32.shape[0]) != int(tok_arr.shape[0]):
                    raise ValueError(
                        f"{fn}: token_type_seqs[{idx}] length ({int(tarr_i32.shape[0])}) != "
                        f"seqs[{idx}] length ({int(tok_arr.shape[0])})"
                    )
                type_arrays.append(tarr_i32)
        return tok_arrays, type_arrays

    def _pack_chunks(self, tok_arrays: list[np.ndarray]) -> list[tuple[int, int]]:
        ws = self.workspace
        chunks: list[tuple[int, int]] = []
        n = len(tok_arrays)
        start = 0
        while start < n:
            end = start
            tok_sum = 0
            while end < n and (end - start) < ws.max_batch:
                nxt = int(tok_arrays[end].shape[0])
                if end > start and (tok_sum + nxt) > ws.max_tokens:
                    break
                tok_sum += nxt
                end += 1
            chunks.append((start, end))
            start = end
        return chunks

    def _run_forward_body(
        self,
        total_t: int,
        batch_b: int,
        *,
        out_buf: sleek.Tensor,
        pool_mode: int,
        normalize: bool,
        out_dim: int,
        out_dtype_name: str,
        has_type_ids: bool,
        use_tc_attn: bool,
        tc_attn: Any,
        eff_target: str,
        eff_stream: sleek.cuda.Stream | None,
        use_pdl: bool,
    ) -> None:
        """Execute embeddings -> L transformer layers -> pooling on GPU (100% CUDAGraph-capturable when ``use_tc_attn=False``)."""
        cfg = self.config
        w = self.weights
        ws = self.workspace
        h = cfg.hidden_size
        inter = cfg.intermediate_size
        n_heads = cfg.num_attention_heads
        hd = cfg.head_dim
        eps = float(cfg.layer_norm_eps)
        attn_scale = 1.0 / math.sqrt(float(hd))
        linear_target = eff_target if _capture.depth > 0 else self._raw_target

        tok_ids = ws.token_ids_dev[:total_t]
        pos_ids = ws.positions_dev[:total_t]
        type_ids: sleek.Tensor | None = ws.token_type_ids_dev[:total_t] if has_type_ids else None
        cu_view = ws.cu_seqlens_dev[: batch_b + 1]

        h0 = ws.h0[:total_t]
        h1 = ws.h1[:total_t]
        qkv_buf = ws.qkv_or_ffn.reshape((-1,))[: total_t * (3 * h)].reshape((total_t, 3 * h))
        ffn_buf = ws.qkv_or_ffn.reshape((-1,))[: total_t * inter].reshape((total_t, inter))
        q = ws.q_buf[:total_t]
        k = ws.k_buf[:total_t]
        v = ws.v_buf[:total_t]
        attn_out_2d = ws.attn_out[:total_t]
        attn_out_3d = attn_out_2d.view((total_t, n_heads, hd))
        proj_out = ws.proj_out[:total_t]
        sk_partials = ws.splitk_ws.partials if ws.splitk_ws is not None else None

        bm_view: Any = None
        doc_ids_2d: sleek.Tensor | None = None
        lse_view: sleek.Tensor | None = None
        if use_tc_attn:
            if tc_attn is None:
                tc_attn = self._get_tc_attention(eff_target)
            doc_ids_2d = ws.doc_ids_dev[:total_t].view((1, total_t))
            bm_slice = ws._slice_doc_block_mask(total_t, tc_attn.q_block_size, tc_attn.kv_block_size)
            build_document_block_mask_gpu(
                doc_ids_2d,
                workspace=bm_slice,
                q_block_size=tc_attn.q_block_size,
                kv_block_size=tc_attn.kv_block_size,
                causal=False,
                stream=eff_stream,
                target=eff_target,
            )
            bm_view = bm_slice.to_block_mask(host=False)
            assert ws.lse_buf is not None
            lse_view = ws.lse_buf[:total_t]

        encoder_embed_layernorm_bf16(
            tok_ids,
            pos_ids,
            type_ids,
            w.word_emb,
            w.pos_emb,
            w.type_emb,
            w.embed_ln_w,
            w.embed_ln_b,
            out=h0,
            eps=eps,
            target=eff_target,
            stream=eff_stream,
            pdl=use_pdl,
        )

        for lw in w.layers:
            linear_bf16(
                h0,
                lw.qkv_proj,
                out=qkv_buf,
                workspace=sk_partials,
                target=linear_target,
                stream=eff_stream,
                pdl=use_pdl,
            )
            qkv_qknorm_rope_varlen_bf16(
                qkv_buf,
                q,
                k,
                v,
                qkv_bias=lw.qkv_bias,
                qk_norm_mode=0,
                positions=pos_ids,
                apply_rope=0,
                target=eff_target,
                stream=eff_stream,
                pdl=use_pdl,
            )
            if use_tc_attn:
                tc_attn(
                    q,
                    k,
                    v,
                    scale=attn_scale,
                    block_mask=bm_view,
                    doc_id=doc_ids_2d,
                    out=attn_out_3d,
                    lse=lse_view,
                    stream=eff_stream,
                )
            else:
                varlen_gqa_attn_bf16(
                    q,
                    k,
                    v,
                    cu_view,
                    out=attn_out_3d,
                    scale=attn_scale,
                    causal=False,
                    target=eff_target,
                    stream=eff_stream,
                    pdl=use_pdl,
                )
            linear_bf16(
                attn_out_2d,
                lw.o_proj,
                out=proj_out,
                workspace=sk_partials,
                target=linear_target,
                stream=eff_stream,
                pdl=use_pdl,
            )
            res_add_bias_layernorm_bf16(
                proj_out,
                h0,
                lw.o_bias,
                lw.attn_ln_w,
                lw.attn_ln_b,
                out=h1,
                eps=eps,
                target=eff_target,
                stream=eff_stream,
                pdl=use_pdl,
            )
            linear_bf16(
                h1,
                lw.fc1_proj,
                out=ffn_buf,
                workspace=sk_partials,
                target=linear_target,
                stream=eff_stream,
                pdl=use_pdl,
            )
            bias_gelu_bf16(
                ffn_buf,
                lw.fc1_bias,
                out=ffn_buf,
                target=eff_target,
                stream=eff_stream,
                pdl=use_pdl,
            )
            linear_bf16(
                ffn_buf,
                lw.fc2_proj,
                out=proj_out,
                workspace=sk_partials,
                target=linear_target,
                stream=eff_stream,
                pdl=use_pdl,
            )
            res_add_bias_layernorm_bf16(
                proj_out,
                h1,
                lw.fc2_bias,
                lw.ffn_ln_w,
                lw.ffn_ln_b,
                out=h0,
                eps=eps,
                target=eff_target,
                stream=eff_stream,
                pdl=use_pdl,
            )

        pool_slice_l2norm(
            h0,
            cu_view,
            out=out_buf,
            pool_mode=pool_mode,
            normalize=normalize,
            eps=1e-12,
            out_dim=out_dim,
            out_dtype=out_dtype_name,
            target=eff_target,
            stream=eff_stream,
            pdl=use_pdl,
        )

    def _get_or_capture_bucket_graph(
        self,
        bucket_t: int,
        *,
        out_buf: sleek.Tensor,
        pool_mode: int,
        normalize: bool,
        out_dim: int,
        out_dtype_name: str,
        has_type_ids: bool,
        eff_target: str,
        eff_stream: sleek.cuda.Stream | None,
        use_pdl: bool,
    ) -> sleek.cuda.CUDAGraph:
        """Capture (or retrieve from cache) an uploaded ``B=1`` bucket ``CUDAGraph`` sharing ``workspace`` (0 B extra VRAM).

        Fail-closed PDL policy: ``linear_bf16`` may dispatch to hosted ``bf16_gemm`` (or
        ``splitk_bf16_gemm(..., pdl=False)``) which do not emit ``griddepcontrol.wait``, so graph
        edges remain standard dependency edges (never calling ``upgrade_pdl_edges()`` on mixed graphs).
        """
        ws = self.workspace
        key = (
            self.weights.generation,
            ws.generation,
            bucket_t,
            pool_mode,
            bool(normalize),
            out_dim,
            out_dtype_name,
            bool(has_type_ids),
            eff_target,
            bool(use_pdl),
        )
        cached = ws._graph_cache.get(key)
        if cached is not None:
            return cached
        if _capture.depth > 0:
            raise sleek.CaptureError(
                "BidirectionalEncoder: cannot capture a bucket CUDAGraph inside an active CUDA Graph capture"
            )

        active_stream = sleek.cuda.current_stream() if eff_stream is None else eff_stream
        if active_stream.cuda_stream != 0:
            cap_stream = active_stream
        else:
            if self._capture_stream is None:
                self._capture_stream = sleek.cuda.Stream()
            cap_stream = self._capture_stream

        cap_handle = int(cap_stream.cuda_stream)
        if cap_handle != int(active_stream.cuda_stream):
            # Ensure both the just-enqueued H2D copies on active_stream and any prior cross-stream
            # workspace compute have completed before warmup/capture touches workspace buffers on cap_stream.
            ev = sleek.cuda.Event()
            ev.record(active_stream)
            cap_stream.wait_event(ev)
        if ws._last_stream_handle is not None and ws._last_stream_handle != cap_handle:
            cap_stream.wait_event(ws._compute_done_event)

        g = sleek.cuda.CUDAGraph()
        with sleek.cuda.stream(cap_stream):
            # Eager warmup compiles and loads every AOT kernel before entering capture.
            self._run_forward_body(
                bucket_t,
                1,
                out_buf=out_buf,
                pool_mode=pool_mode,
                normalize=normalize,
                out_dim=out_dim,
                out_dtype_name=out_dtype_name,
                has_type_ids=has_type_ids,
                use_tc_attn=False,
                tc_attn=None,
                eff_target=eff_target,
                eff_stream=cap_stream,
                use_pdl=use_pdl,
            )
            cap_stream.synchronize()
            with sleek.cuda.graph(g, stream=cap_stream):
                self._run_forward_body(
                    bucket_t,
                    1,
                    out_buf=out_buf,
                    pool_mode=pool_mode,
                    normalize=normalize,
                    out_dim=out_dim,
                    out_dtype_name=out_dtype_name,
                    has_type_ids=has_type_ids,
                    use_tc_attn=False,
                    tc_attn=None,
                    eff_target=eff_target,
                    eff_stream=cap_stream,
                    use_pdl=use_pdl,
                )
            # Fail-closed PDL: keep standard graph dependency edges because linear_bf16 can
            # dispatch to Split-K/hosted TC GEMM kernels without griddepcontrol.wait.
            g.upload(cap_stream)
            cap_stream.synchronize()
        ws._last_stream_handle = None
        ws._graph_cache[key] = g
        return g

    def _run_chunk(
        self,
        chunk_toks: list[np.ndarray],
        chunk_types: list[np.ndarray] | None,
        *,
        dst_dev: sleek.Tensor,
        pool_mode: int,
        normalize: bool,
        out_dim: int,
        out_dtype_name: str,
        use_graph_eff: bool,
        eff_target: str,
        eff_stream: sleek.cuda.Stream | None,
        use_pdl: bool,
    ) -> None:
        ws = self.workspace
        cfg = self.config
        batch_b = len(chunk_toks)
        total_t = sum(int(a.shape[0]) for a in chunk_toks)
        capturing = _capture.depth > 0

        with sleek.cuda.stream(eff_stream):
            active_stream = sleek.cuda.current_stream() if eff_stream is None else eff_stream
            active_handle = int(active_stream.cuda_stream)

            # Enforce cross-stream ordering BEFORE any workspace write, zeroing, or capture.
            # NOTE: Under CU_STREAM_CAPTURE_MODE_GLOBAL (Sleek's default), CUDA forbids both
            # cuStreamWaitEvent on an external event and cuEventQuery (CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED).
            # Fail closed with CaptureError whenever prior un-synchronized work ran on a different stream.
            if ws._last_stream_handle is not None and ws._last_stream_handle != active_handle:
                if capturing:
                    raise sleek.CaptureError(
                        "BidirectionalEncoder.encode_token_ids: workspace has prior async work on stream "
                        f"{ws._last_stream_handle:#x} which differs from capture stream {active_handle:#x}; "
                        "warm up on the capture stream (or complete a synchronous return_device=False call) "
                        "before entering sleek.cuda.graph(...)"
                    )
                active_stream.wait_event(ws._compute_done_event)

            if total_t == 0:
                dst_dev.zero_()
                if not capturing:
                    ws._compute_done_event.record(active_stream)
                    ws._last_stream_handle = active_handle
                return

            has_type_ids = chunk_types is not None
            bucket_t = self._select_graph_bucket(total_t) if (batch_b == 1 and use_graph_eff) else None
            use_tc_attn = bool(
                bucket_t is None and cfg.head_dim in (64, 128) and total_t >= 16 and ws.doc_block_mask is not None
            )
            # Compile/check TC attention BEFORE any host buffer mutation or H2D copy so a cold miss
            # during CUDA Graph capture aborts cleanly without half-capturing H2D nodes.
            tc_attn = self._get_tc_attention(eff_target) if use_tc_attn else None

            # Wait for any prior async H2D metadata DMA to finish reading pinned host buffers before overwriting them.
            if not capturing:
                ws._h2d_event.synchronize()

            if bucket_t is not None:
                # Bucketed B=1 uploaded CUDAGraph fast path (zero pad leakage via cu_seqlens=[0, T];
                # tail pad slots use pos=cfg.pad_token_id when position_id_offset > 0, else pos=-1).
                seq0 = chunk_toks[0]
                t_len = int(seq0.shape[0])
                tok_np = ws.token_ids_host.numpy()
                pos_np = ws.positions_host.numpy()
                cu_np = ws.cu_seqlens_host.numpy()
                tok_np[:t_len] = seq0
                if t_len < bucket_t:
                    tok_np[t_len:bucket_t] = int(cfg.pad_token_id)
                pos_np[:t_len] = _compute_position_ids(seq0, cfg)
                if t_len < bucket_t:
                    pos_np[t_len:bucket_t] = int(cfg.pad_token_id) if cfg.position_id_offset > 0 else -1
                cu_np[0] = 0
                cu_np[1] = t_len

                ws.token_ids_dev[:bucket_t].copy_(ws.token_ids_host[:bucket_t], non_blocking=True)
                ws.positions_dev[:bucket_t].copy_(ws.positions_host[:bucket_t], non_blocking=True)
                ws.cu_seqlens_dev[:2].copy_(ws.cu_seqlens_host[:2], non_blocking=True)
                if has_type_ids:
                    assert chunk_types is not None
                    tt_np = ws.token_type_ids_host.numpy()
                    tt_np[:t_len] = chunk_types[0]
                    if t_len < bucket_t:
                        tt_np[t_len:bucket_t] = 0
                    ws.token_type_ids_dev[:bucket_t].copy_(ws.token_type_ids_host[:bucket_t], non_blocking=True)
                if not capturing:
                    ws._h2d_event.record(active_stream)

                ws_out_base = ws.out_emb_f32 if out_dtype_name == "float32" else ws.out_emb_bf16
                ws_out_view = ws_out_base.reshape((-1,))[:out_dim].reshape((1, out_dim))

                g = self._get_or_capture_bucket_graph(
                    bucket_t,
                    out_buf=ws_out_view,
                    pool_mode=pool_mode,
                    normalize=normalize,
                    out_dim=out_dim,
                    out_dtype_name=out_dtype_name,
                    has_type_ids=has_type_ids,
                    eff_target=eff_target,
                    eff_stream=eff_stream,
                    use_pdl=use_pdl,
                )
                g.replay(eff_stream)
                if int(dst_dev.data_ptr()) != int(ws_out_view.data_ptr()):
                    dst_dev.copy_(ws_out_view)
                if not capturing:
                    ws._compute_done_event.record(active_stream)
                    ws._last_stream_handle = active_handle
                return

            # Eager varlen path (packed exact total_T tokens, zero padding).
            tok_np = ws.token_ids_host.numpy()
            pos_np = ws.positions_host.numpy()
            cu_np = ws.cu_seqlens_host.numpy()
            tt_np = ws.token_type_ids_host.numpy() if has_type_ids else None
            doc_np = ws.doc_ids_host.numpy() if use_tc_attn else None

            cu_np[0] = 0
            off = 0
            for b_idx, seq_arr in enumerate(chunk_toks):
                ln = int(seq_arr.shape[0])
                if ln > 0:
                    tok_np[off : off + ln] = seq_arr
                    pos_np[off : off + ln] = _compute_position_ids(seq_arr, cfg)
                    if tt_np is not None:
                        assert chunk_types is not None
                        tt_np[off : off + ln] = chunk_types[b_idx]
                    if doc_np is not None:
                        doc_np[off : off + ln] = b_idx
                    off += ln
                cu_np[b_idx + 1] = off

            ws.token_ids_dev[:total_t].copy_(ws.token_ids_host[:total_t], non_blocking=True)
            ws.positions_dev[:total_t].copy_(ws.positions_host[:total_t], non_blocking=True)
            ws.cu_seqlens_dev[: batch_b + 1].copy_(ws.cu_seqlens_host[: batch_b + 1], non_blocking=True)
            if has_type_ids:
                ws.token_type_ids_dev[:total_t].copy_(ws.token_type_ids_host[:total_t], non_blocking=True)
            if use_tc_attn:
                ws.doc_ids_dev[:total_t].copy_(ws.doc_ids_host[:total_t], non_blocking=True)
            if not capturing:
                ws._h2d_event.record(active_stream)

            self._run_forward_body(
                total_t,
                batch_b,
                out_buf=dst_dev,
                pool_mode=pool_mode,
                normalize=normalize,
                out_dim=out_dim,
                out_dtype_name=out_dtype_name,
                has_type_ids=has_type_ids,
                use_tc_attn=use_tc_attn,
                tc_attn=tc_attn,
                eff_target=eff_target,
                eff_stream=eff_stream,
                use_pdl=use_pdl,
            )
            if not capturing:
                ws._compute_done_event.record(active_stream)
                ws._last_stream_handle = active_handle

    def encode_token_ids(
        self,
        seqs: Sequence[Sequence[int]],
        *,
        pooling: str = "cls",
        normalize: bool = True,
        dim: int | None = None,
        dtype: str | sleek.dtype = "float32",
        return_device: bool = False,
        out: sleek.Tensor | None = None,
        use_graph: bool | None = None,
        stream: Any = None,
        token_type_seqs: Sequence[Sequence[int]] | None = None,
    ) -> np.ndarray | sleek.Tensor:
        """Encode pre-tokenized integer sequences into pooled (and optionally Matryoshka-sliced & L2-normalized) embeddings."""
        cfg = self.config
        ws = self.workspace
        _, pool_mode = _normalize_pooling(pooling)
        out_dtype_name, sleek_dt = _normalize_output_dtype(dtype)
        eff_dim = cfg.hidden_size if dim is None else _require_positive_int(dim, "dim", "encode_token_ids")
        if eff_dim > cfg.hidden_size:
            raise ValueError(f"encode_token_ids: dim={eff_dim} exceeds hidden_size={cfg.hidden_size}")
        if out is not None and not return_device:
            raise ValueError("encode_token_ids: out= requires return_device=True")

        tok_arrays, type_arrays = self._prepare_sequences(seqs, token_type_seqs)
        batch_total = len(tok_arrays)

        if out is not None:
            self._validate_out_tensor(out, expected_shape=(batch_total, eff_dim), expected_dtype=sleek_dt)

        capturing = _capture.depth > 0
        if capturing and not return_device:
            raise sleek.CaptureError(
                "BidirectionalEncoder.encode_token_ids: return_device=False requires host synchronization "
                "which is disallowed during CUDA Graph capture; pass return_device=True and pre-allocated out="
            )
        if capturing and out is None:
            raise sleek.CaptureError(
                "BidirectionalEncoder.encode_token_ids: out= must be pre-allocated during CUDA Graph capture"
            )

        if batch_total == 0:
            if return_device:
                if out is not None:
                    return out
                if ws.h0.is_cuda:
                    eff_stream_empty = resolve_stream(ref=ws.h0, stream=stream)
                    with sleek.cuda.stream(eff_stream_empty):
                        return sleek.empty((0, eff_dim), dtype=sleek_dt, device=self.device)
                return sleek.empty((0, eff_dim), dtype=sleek_dt, device=self.device)
            return np.empty((0, eff_dim), dtype=np.float32)

        if not self.weights.word_emb.is_cuda or not ws.h0.is_cuda:
            raise RuntimeError(
                f"BidirectionalEncoder.encode_token_ids requires CUDA weights and workspace, "
                f"got weights={self.weights.word_emb.device!r}, workspace={ws.h0.device!r}"
            )

        chunks = self._pack_chunks(tok_arrays)
        if capturing and len(chunks) > 1:
            raise sleek.CaptureError(
                f"BidirectionalEncoder.encode_token_ids: batch splits into {len(chunks)} chunks "
                f"(max_tokens={ws.max_tokens}, max_batch={ws.max_batch}), which cannot be captured inside "
                "one CUDA Graph because chunks share pinned staging buffers; increase EncoderWorkspace capacity "
                "or capture single-chunk batches"
            )

        eff_stream = resolve_stream(ref=ws.h0, stream=stream)
        eff_target = self._eff_target()
        use_pdl = supports_pdl(eff_target)
        use_graph_req = self._use_graph if use_graph is None else bool(use_graph)
        use_graph_eff = bool(use_graph_req and not capturing)

        with sleek.cuda.stream(eff_stream):
            if out is not None:
                result_dev = out
            elif return_device:
                # Never alias ws.out_emb_f32 / ws.out_emb_bf16 when returning a device tensor to caller.
                result_dev = sleek.empty((batch_total, eff_dim), dtype=sleek_dt, device=self.device)
            elif len(chunks) == 1:
                ws_out_base = ws.out_emb_f32 if out_dtype_name == "float32" else ws.out_emb_bf16
                result_dev = ws_out_base.reshape((-1,))[: batch_total * eff_dim].reshape((batch_total, eff_dim))
            else:
                result_dev = None

            if result_dev is not None:
                for c_start, c_end in chunks:
                    c_toks = tok_arrays[c_start:c_end]
                    c_types = type_arrays[c_start:c_end] if type_arrays is not None else None
                    dst_slice = result_dev if (c_start == 0 and c_end == batch_total) else result_dev[c_start:c_end]
                    self._run_chunk(
                        c_toks,
                        c_types,
                        dst_dev=dst_slice,
                        pool_mode=pool_mode,
                        normalize=bool(normalize),
                        out_dim=eff_dim,
                        out_dtype_name=out_dtype_name,
                        use_graph_eff=use_graph_eff,
                        eff_target=eff_target,
                        eff_stream=eff_stream,
                        use_pdl=use_pdl,
                    )
                if return_device:
                    return result_dev
                out_np = np.array(result_dev.cpu().numpy(dtype=np.float32), dtype=np.float32, copy=True)
                ws._last_stream_handle = None
                return out_np

            # Multi-chunk host output: reuse workspace staging slice chunk-by-chunk with zero extra GPU allocation.
            ws_out_base = ws.out_emb_f32 if out_dtype_name == "float32" else ws.out_emb_bf16
            host_out = np.empty((batch_total, eff_dim), dtype=np.float32)
            for c_start, c_end in chunks:
                c_b = c_end - c_start
                c_toks = tok_arrays[c_start:c_end]
                c_types = type_arrays[c_start:c_end] if type_arrays is not None else None
                ws_slice = ws_out_base.reshape((-1,))[: c_b * eff_dim].reshape((c_b, eff_dim))
                self._run_chunk(
                    c_toks,
                    c_types,
                    dst_dev=ws_slice,
                    pool_mode=pool_mode,
                    normalize=bool(normalize),
                    out_dim=eff_dim,
                    out_dtype_name=out_dtype_name,
                    use_graph_eff=use_graph_eff,
                    eff_target=eff_target,
                    eff_stream=eff_stream,
                    use_pdl=use_pdl,
                )
                host_out[c_start:c_end] = ws_slice.cpu().numpy(dtype=np.float32)
            ws._last_stream_handle = None
            return host_out
