# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch native text embeddings (``EmbeddingWorkspace`` and ``TextEmbeddingModel``).

Supports both causal decoder-backbone embedding models (``qwen3``, ``qwen2``, ``llama``,
``mistral``, ``smollm3``, ``llama4_text`` — with zero ``KVCache`` and zero ``[T, vocab_size]``
logits allocation) and bidirectional encoder models (``bert``, ``roberta``, ``xlm-roberta`` via lazy delegation to
:mod:`sleek.models.encoder`).

Layer invariant (L4): imports strictly L0–L4 modules (never ``sleek._attention``,
``sleek._compile``, or ``torch``). Packed varlen Tensor-Core FlashAttention is compiled lazily
via top-level ``sleek.compile(AttentionVariant(...), target=...)``.
"""
from __future__ import annotations

import functools
import itertools
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

import sleek
from sleek import _capture, splitk
from sleek._errors import CaptureError
from sleek._tensor_checks import _check_writable, _ranges_overlap
from sleek.dsl.attention import AttentionVariant
from sleek.dsl.block_mask import (
    GpuDocumentBlockMask,
    allocate_document_block_mask_gpu,
    build_document_block_mask_gpu,
)
from sleek.memory import Layout
from sleek.ptx import dtype_name, resolve_stream, resolve_target, supports_pdl

from ._dsl_ops import (
    _try_hosted_tc_kernel,
    embed_gather_bf16,
    linear_bf16,
    res_add_rmsnorm_bf16,
    rms_norm_bf16,
)
from ._embed_cute import (
    QK_NORM_L2_POST_ROPE,
    QK_NORM_NONE,
    QK_NORM_RMSNORM_LEARNED,
    pool_slice_l2norm,
    qkv_qknorm_rope_varlen_bf16,
    swiglu_packed_bf16,
    varlen_gqa_attn_bf16,
)
from .config import EncoderConfig, TransformerConfig, is_encoder_config_dir
from .hf import _compile_rust_tokenizer, read_pooling_config, resolve_hf_model
from .serve.tokenizer import load_serving_tokenizer
from .transformer import build_rope_cos_sin
from .weights import Weights

__all__ = [
    "EmbeddingWorkspace",
    "TextEmbeddingModel",
]

_EWS_GEN = itertools.count(1)
_DEFAULT_GRAPH_BUCKETS: tuple[int, ...] = (8, 16, 32, 64, 128, 256)
_VALID_POOLINGS: frozenset[str] = frozenset({"last_token", "mean", "cls"})
_DOC_BM_TILE_MIN = 64


def _validate_positive_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) <= 0:
        raise ValueError(f"{name} must be a positive int, got {val!r}")
    return int(val)


def _splitk_dims(cfg: TransformerConfig, max_tokens: int) -> tuple[int, int, int]:
    """Compute compact ``(split_k, M, N)`` FP32 partial-sum capacity for ``min(max_tokens, 512)``."""
    sk_m = min(int(max_tokens), 512)
    qkv_dim = cfg.q_dim + 2 * cfg.kv_dim
    sk_n = max(qkv_dim, 2 * cfg.intermediate_size, cfg.hidden_size)
    sk_k = 1 if sk_m >= 256 else (2 if sk_m >= 64 else 4)
    return sk_k, sk_m, sk_n


def _doc_block_mask_bytes(max_tokens: int, *, tile: int = _DOC_BM_TILE_MIN) -> int:
    nq = (int(max_tokens) + tile - 1) // tile
    nkv = nq
    return (
        nq * 4          # kv_num_blocks (int32)
        + nq * nkv * 4  # kv_indices (int32)
        + nkv * 4       # q_num_blocks (int32)
        + nkv * nq * 4  # q_indices (int32)
        + nkv * nq * 4  # q_sem_ranks (int32)
        + nq * nkv      # block_state (int8)
        + nq * nkv * 4  # rank_grid (int32)
    )


def _words_for_bytes(nbytes: int) -> int:
    return max(1, (int(nbytes) + 3) // 4)


def _layout_for_causal_workspace(
    cfg: TransformerConfig,
    *,
    max_tokens: int,
    max_seq: int,
    max_batch: int,
) -> Layout:
    mt = _validate_positive_int(max_tokens, "max_tokens")
    ms = _validate_positive_int(max_seq, "max_seq")
    mb = _validate_positive_int(max_batch, "max_batch")
    h = int(cfg.hidden_size)
    hq = int(cfg.num_attention_heads)
    hkv = int(cfg.num_key_value_heads)
    hd = int(cfg.head_dim)
    qkv_or_gu_cols = max(cfg.q_dim + 2 * cfg.kv_dim, 2 * cfg.intermediate_size)
    inter = int(cfg.intermediate_size)
    sk_k, sk_m, sk_n = _splitk_dims(cfg, mt)

    # Regions are expressed in 4-byte words (align=16 -> 64 B) so `sleek.memory.plan(ws)`
    # (`layout.total * 4`) matches exact workspace VRAM bytes.
    groups: list[tuple[str, list[tuple[str, tuple[int, ...]]]]] = [
        (
            "activations",
            [
                ("h0", (_words_for_bytes(mt * h * 2),)),
                ("h1", (_words_for_bytes(mt * h * 2),)),
                ("normed", (_words_for_bytes(mt * h * 2),)),
                ("qkv_or_gu", (_words_for_bytes(mt * qkv_or_gu_cols * 2),)),
                ("q_rot", (_words_for_bytes(mt * hq * hd * 2),)),
                ("k_rot", (_words_for_bytes(mt * hkv * hd * 2),)),
                ("v_buf", (_words_for_bytes(mt * hkv * hd * 2),)),
                ("attn_out", (_words_for_bytes(mt * hq * hd * 2),)),
                ("lse_buf", (_words_for_bytes(mt * hq * 4),)),
                ("o_or_down", (_words_for_bytes(mt * h * 2),)),
                ("swiglu", (_words_for_bytes(mt * inter * 2),)),
            ],
        ),
        (
            "rope",
            [("cos_sin", (_words_for_bytes(ms * hd * 4),))],
        ),
        (
            "splitk",
            [("splitk_partials", (_words_for_bytes(sk_k * sk_m * sk_n * 4),))],
        ),
        (
            "metadata",
            [
                ("token_ids_dev", (_words_for_bytes(mt * 4),)),
                ("positions_dev", (_words_for_bytes(mt * 4),)),
                ("b1_positions_dev", (_words_for_bytes(mt * 4),)),
                ("cu_seqlens_dev", (_words_for_bytes((mb + 1) * 4),)),
                ("doc_ids_dev", (_words_for_bytes(mt * 4),)),
            ],
        ),
        (
            "outputs",
            [
                ("out_emb_f32", (_words_for_bytes(mb * h * 4),)),
                ("out_emb_bf16", (_words_for_bytes(mb * h * 2),)),
            ],
        ),
    ]
    if hd in (64, 128):
        groups.append(("doc_block_mask", [("doc_block_mask", (_words_for_bytes(_doc_block_mask_bytes(mt)),))]))
    return Layout(groups, align=16)


class _DualSpecMethod:
    """Descriptor supporting both ``EmbeddingWorkspace.spec(cfg=..., ...)`` and zero-arg ``ws.spec()``."""

    def __init__(self, cls_fn: Any, inst_fn: Any) -> None:
        self._cls_fn = cls_fn
        self._inst_fn = inst_fn

    def __get__(self, obj: Any, objtype: type | None = None) -> Any:
        if obj is None:
            return functools.partial(self._cls_fn, objtype)
        return functools.partial(self._inst_fn, obj)


def _spec_class(
    cls: type,
    *,
    cfg: TransformerConfig | EncoderConfig | None = None,
    config: TransformerConfig | EncoderConfig | None = None,
    max_tokens: int = 2048,
    max_seq: int | None = None,
    max_batch: int = 64,
) -> Layout:
    del cls
    eff_cfg = cfg if cfg is not None else config
    if eff_cfg is None:
        return Layout([("workspace", ())])
    if isinstance(eff_cfg, EncoderConfig):
        from .encoder import EncoderWorkspace

        return EncoderWorkspace.spec(
            cfg=eff_cfg,
            max_tokens=max_tokens,
            max_seq=max_seq,
            max_batch=max_batch,
        )
    if not isinstance(eff_cfg, TransformerConfig):
        raise TypeError(f"cfg must be a TransformerConfig or EncoderConfig, got {type(eff_cfg).__name__}")
    eff_max_seq = 8192 if max_seq is None else int(max_seq)
    return _layout_for_causal_workspace(eff_cfg, max_tokens=max_tokens, max_seq=eff_max_seq, max_batch=max_batch)


def _spec_instance(
    self: "EmbeddingWorkspace",
    *,
    cfg: TransformerConfig | None = None,
    max_tokens: int | None = None,
    max_seq: int | None = None,
    max_batch: int | None = None,
) -> Layout:
    return _layout_for_causal_workspace(
        self.cfg if cfg is None else cfg,
        max_tokens=self.max_tokens if max_tokens is None else max_tokens,
        max_seq=self.max_seq if max_seq is None else max_seq,
        max_batch=self.max_batch if max_batch is None else max_batch,
    )


def _tensor_nbytes(t: sleek.Tensor | None) -> int:
    if t is None:
        return 0
    return int(t.numel()) * int(t.element_size())


def _doc_bm_actual_nbytes(bm: GpuDocumentBlockMask | None) -> int:
    if bm is None:
        return 0
    return sum(
        _tensor_nbytes(buf)
        for buf in (
            bm.kv_num_blocks,
            bm.kv_indices,
            bm.q_num_blocks,
            bm.q_indices,
            bm.q_sem_ranks,
            bm.block_state,
            bm.rank_grid,
        )
    )


@dataclass
class EmbeddingWorkspace:
    """Static VRAM workspace for causal-backbone text embeddings (zero ``KVCache``, zero ``[T, V]`` logits).

    Reuses single-layer ``k_rot``/``v_buf`` scratch across all layers, shares ``qkv_or_gu`` across
    QKV and Gate/Up projections, and pre-allocates pinned host metadata buffers, a compact
    ``SplitKWorkspace`` (sized for ``min(max_tokens, 512)``), and a reusable ``GpuDocumentBlockMask``
    (for ``head_dim in (64, 128)``).

    Implements the L1 :class:`sleek.memory.Workspace` protocol (``spec()`` / ``bind()``) and works
    100% on CPU inside ``with sleek.memory.planning(sleek.memory.preset(...)) as plan:``.
    """

    cfg: TransformerConfig
    max_tokens: int
    max_seq: int
    max_batch: int
    device: str
    # Ping-pong hidden states and shared scratch (BF16 / FP32)
    h0: sleek.Tensor
    h1: sleek.Tensor
    normed: sleek.Tensor
    qkv_or_gu: sleek.Tensor
    q_rot: sleek.Tensor
    k_rot: sleek.Tensor
    v_buf: sleek.Tensor
    attn_out: sleek.Tensor
    lse_buf: sleek.Tensor
    o_or_down: sleek.Tensor
    swiglu: sleek.Tensor
    cos_sin: sleek.Tensor
    doc_block_mask: GpuDocumentBlockMask | None
    splitk_ws: splitk.SplitKWorkspace | None
    # Device-resident metadata buffers (CUDAGraph-safe static addresses)
    token_ids_dev: sleek.Tensor
    positions_dev: sleek.Tensor
    b1_positions_dev: sleek.Tensor
    cu_seqlens_dev: sleek.Tensor
    doc_ids_dev: sleek.Tensor
    # Pinned host staging buffers for async H2D metadata & D2H readout
    token_ids_host: sleek.Tensor
    positions_host: sleek.Tensor
    cu_seqlens_host: sleek.Tensor
    doc_ids_host: sleek.Tensor
    out_emb_f32: sleek.Tensor
    out_emb_bf16: sleek.Tensor
    out_emb_f32_host: sleek.Tensor
    out_emb_bf16_host: sleek.Tensor
    _splitk_fallback_bytes: int = field(default=0, repr=False)
    generation: int = field(default_factory=lambda: next(_EWS_GEN))
    _graph_cache: dict[tuple[Any, ...], sleek.cuda.CUDAGraph] = field(default_factory=dict, repr=False)
    _bound_region: Any = field(default=None, repr=False)
    _h2d_done_event: sleek.cuda.Event = field(
        default_factory=lambda: sleek.cuda.Event(enable_timing=False), repr=False
    )
    _compute_done_event: sleek.cuda.Event = field(
        default_factory=lambda: sleek.cuda.Event(enable_timing=False), repr=False
    )
    _h2d_in_flight: bool = field(default=False, repr=False)
    _last_stream_handle: int | None = field(default=None, repr=False)

    spec = _DualSpecMethod(_spec_class, _spec_instance)

    def bind(self, region: Any) -> None:
        """Record an externally allocated L1 :class:`sleek.memory.Region` associated with this workspace."""
        self._bound_region = region

    @classmethod
    def allocate(
        cls,
        cfg: TransformerConfig | EncoderConfig,
        *,
        max_tokens: int = 2048,
        max_seq: int | None = None,
        max_batch: int = 64,
        device: str = "cuda",
    ) -> Any:
        """Allocate static scratch buffers for ``cfg`` (delegates ``EncoderConfig`` to ``EncoderWorkspace``)."""
        if isinstance(cfg, EncoderConfig):
            from .encoder import EncoderWorkspace

            return EncoderWorkspace.allocate(
                cfg,
                max_tokens=max_tokens,
                max_seq=max_seq,
                max_batch=max_batch,
                device=device,
            )
        if not isinstance(cfg, TransformerConfig):
            raise TypeError(
                f"EmbeddingWorkspace.allocate expects TransformerConfig or EncoderConfig, got {type(cfg).__name__}"
            )
        mt = _validate_positive_int(max_tokens, "max_tokens")
        ms = _validate_positive_int(8192 if max_seq is None else max_seq, "max_seq")
        mb = _validate_positive_int(max_batch, "max_batch")

        bf16 = sleek.bfloat16
        f32 = sleek.float32
        i32 = sleek.int32
        is_meta = str(device) == "meta"

        h = int(cfg.hidden_size)
        hq = int(cfg.num_attention_heads)
        hkv = int(cfg.num_key_value_heads)
        hd = int(cfg.head_dim)
        qkv_or_gu_cols = max(cfg.q_dim + 2 * cfg.kv_dim, 2 * cfg.intermediate_size)
        inter = int(cfg.intermediate_size)

        h0 = sleek.empty((mt, h), dtype=bf16, device=device)
        h1 = sleek.empty((mt, h), dtype=bf16, device=device)
        normed = sleek.empty((mt, h), dtype=bf16, device=device)
        qkv_or_gu = sleek.empty((mt, qkv_or_gu_cols), dtype=bf16, device=device)
        q_rot = sleek.empty((mt, hq, hd), dtype=bf16, device=device)
        k_rot = sleek.empty((mt, hkv, hd), dtype=bf16, device=device)
        v_buf = sleek.empty((mt, hkv, hd), dtype=bf16, device=device)
        attn_out = sleek.empty((mt, hq, hd), dtype=bf16, device=device)
        lse_buf = sleek.empty((mt, hq), dtype=f32, device=device)
        o_or_down = sleek.empty((mt, h), dtype=bf16, device=device)
        swiglu = sleek.empty((mt, inter), dtype=bf16, device=device)

        cos_sin = sleek.empty((ms, hd), dtype=f32, device=device)
        if not is_meta:
            cos_sin_cpu = build_rope_cos_sin(
                ms,
                hd,
                cfg.rope_theta,
                rope_scaling=cfg.rope_scaling,
                max_position_embeddings=cfg.max_position_embeddings,
                device="cpu",
            )
            cos_sin.copy_(cos_sin_cpu)

        doc_block_mask = (
            allocate_document_block_mask_gpu(
                1,
                mt,
                q_block_size=_DOC_BM_TILE_MIN,
                kv_block_size=_DOC_BM_TILE_MIN,
                causal=True,
                device=device,
            )
            if hd in (64, 128)
            else None
        )

        sk_k, sk_m, sk_n = _splitk_dims(cfg, mt)
        splitk_ws: splitk.SplitKWorkspace | None
        splitk_fallback_bytes = 0
        if h0.is_cuda:
            splitk_ws = splitk.SplitKWorkspace.allocate(sk_m, sk_n, sk_k, ref=h0)
        else:
            splitk_ws = None
            splitk_fallback_bytes = sk_k * sk_m * sk_n * 4

        token_ids_dev = sleek.zeros((mt,), dtype=i32, device=device)
        positions_dev = sleek.zeros((mt,), dtype=i32, device=device)
        b1_positions_dev = sleek.empty((mt,), dtype=i32, device=device)
        if not is_meta:
            b1_positions_dev.copy_(sleek.from_numpy(np.arange(mt, dtype=np.int32)))
        cu_seqlens_dev = sleek.zeros((mb + 1,), dtype=i32, device=device)
        doc_ids_dev = sleek.zeros((mt,), dtype=i32, device=device)

        pin = bool(h0.is_cuda)
        token_ids_host = sleek.empty((mt,), dtype=i32, device="cpu", pin_memory=pin)
        positions_host = sleek.empty((mt,), dtype=i32, device="cpu", pin_memory=pin)
        cu_seqlens_host = sleek.empty((mb + 1,), dtype=i32, device="cpu", pin_memory=pin)
        doc_ids_host = sleek.empty((mt,), dtype=i32, device="cpu", pin_memory=pin)

        out_emb_f32 = sleek.empty((mb, h), dtype=f32, device=device)
        out_emb_bf16 = sleek.empty((mb, h), dtype=bf16, device=device)
        out_emb_f32_host = sleek.empty((mb, h), dtype=f32, device="cpu", pin_memory=pin)
        out_emb_bf16_host = sleek.empty((mb, h), dtype=bf16, device="cpu", pin_memory=pin)

        return cls(
            cfg=cfg,
            max_tokens=mt,
            max_seq=ms,
            max_batch=mb,
            device=str(device),
            h0=h0,
            h1=h1,
            normed=normed,
            qkv_or_gu=qkv_or_gu,
            q_rot=q_rot,
            k_rot=k_rot,
            v_buf=v_buf,
            attn_out=attn_out,
            lse_buf=lse_buf,
            o_or_down=o_or_down,
            swiglu=swiglu,
            cos_sin=cos_sin,
            doc_block_mask=doc_block_mask,
            splitk_ws=splitk_ws,
            token_ids_dev=token_ids_dev,
            positions_dev=positions_dev,
            b1_positions_dev=b1_positions_dev,
            cu_seqlens_dev=cu_seqlens_dev,
            doc_ids_dev=doc_ids_dev,
            token_ids_host=token_ids_host,
            positions_host=positions_host,
            cu_seqlens_host=cu_seqlens_host,
            doc_ids_host=doc_ids_host,
            out_emb_f32=out_emb_f32,
            out_emb_bf16=out_emb_bf16,
            out_emb_f32_host=out_emb_f32_host,
            out_emb_bf16_host=out_emb_bf16_host,
            _splitk_fallback_bytes=splitk_fallback_bytes,
        )

    def _device_tensors(self) -> tuple[sleek.Tensor, ...]:
        """Return every device tensor owned by this workspace (for overlap and residency checks)."""
        bufs: list[sleek.Tensor] = [
            self.h0,
            self.h1,
            self.normed,
            self.qkv_or_gu,
            self.q_rot,
            self.k_rot,
            self.v_buf,
            self.attn_out,
            self.lse_buf,
            self.o_or_down,
            self.swiglu,
            self.cos_sin,
            self.token_ids_dev,
            self.positions_dev,
            self.b1_positions_dev,
            self.cu_seqlens_dev,
            self.doc_ids_dev,
            self.out_emb_f32,
            self.out_emb_bf16,
        ]
        if self.splitk_ws is not None:
            bufs.append(self.splitk_ws.partials)
        if self.doc_block_mask is not None:
            bm = self.doc_block_mask
            bufs.extend((
                bm.kv_num_blocks,
                bm.kv_indices,
                bm.q_num_blocks,
                bm.q_indices,
                bm.q_sem_ranks,
                bm.block_state,
                bm.rank_grid,
            ))
        return tuple(bufs)

    @property
    def activation_bytes(self) -> int:
        return sum(
            _tensor_nbytes(t)
            for t in (
                self.h0,
                self.h1,
                self.normed,
                self.qkv_or_gu,
                self.q_rot,
                self.k_rot,
                self.v_buf,
                self.attn_out,
                self.lse_buf,
                self.o_or_down,
                self.swiglu,
            )
        )

    @property
    def metadata_bytes(self) -> int:
        return sum(
            _tensor_nbytes(t)
            for t in (
                self.token_ids_dev,
                self.positions_dev,
                self.b1_positions_dev,
                self.cu_seqlens_dev,
                self.doc_ids_dev,
                self.out_emb_f32,
                self.out_emb_bf16,
            )
        )

    @property
    def vram_bytes(self) -> int:
        sk_b = int(self.splitk_ws.nbytes) if self.splitk_ws is not None else int(self._splitk_fallback_bytes)
        return (
            self.activation_bytes
            + _tensor_nbytes(self.cos_sin)
            + _doc_bm_actual_nbytes(self.doc_block_mask)
            + sk_b
            + self.metadata_bytes
        )

    def explain(self) -> str:
        """Render a human-readable summary of static VRAM buffers (zero KVCache, zero logits)."""
        mib = 1.0 / float(1 << 20)
        act_m = self.activation_bytes * mib
        rope_m = _tensor_nbytes(self.cos_sin) * mib
        bm_m = _doc_bm_actual_nbytes(self.doc_block_mask) * mib
        sk_b = int(self.splitk_ws.nbytes) if self.splitk_ws is not None else int(self._splitk_fallback_bytes)
        sk_m = sk_b * mib
        meta_m = self.metadata_bytes * mib
        tot_m = self.vram_bytes * mib
        return (
            f"EmbeddingWorkspace(model_type={self.cfg.model_type!r}, H={self.cfg.hidden_size}, "
            f"Hq={self.cfg.num_attention_heads}, Hkv={self.cfg.num_key_value_heads}, D={self.cfg.head_dim}, "
            f"max_tokens={self.max_tokens}, max_seq={self.max_seq}, max_batch={self.max_batch})\n"
            f"  vram_total  : {tot_m:.2f} MiB ({self.vram_bytes:,} B) [KVCache=0 B, logits=0 B]\n"
            f"  activations : {act_m:.2f} MiB (single-layer K/V scratch, shared qkv_or_gu & o_or_down)\n"
            f"  rope_table  : {rope_m:.2f} MiB (max_seq={self.max_seq})\n"
            f"  splitk_ws   : {sk_m:.2f} MiB | doc_block_mask: {bm_m:.3f} MiB | meta+out: {meta_m:.3f} MiB"
        )

    def __repr__(self) -> str:
        return (
            f"EmbeddingWorkspace(max_tokens={self.max_tokens}, max_seq={self.max_seq}, "
            f"max_batch={self.max_batch}, vram={self.vram_bytes / float(1 << 20):.2f} MiB)"
        )


def _resolve_pooling_from_config(pool_cfg: dict[str, Any] | None, *, is_encoder: bool) -> str:
    if isinstance(pool_cfg, dict):
        if pool_cfg.get("pooling_mode_lasttoken"):
            return "last_token"
        if pool_cfg.get("pooling_mode_cls_token"):
            return "cls"
        if pool_cfg.get("pooling_mode_mean_tokens"):
            return "mean"
    return "cls" if is_encoder else "last_token"


def _normalize_output_dtype(dtype: str | sleek.dtype) -> tuple[str, sleek.dtype]:
    if dtype is sleek.float32:
        return "float32", sleek.float32
    if dtype is sleek.bfloat16:
        return "bfloat16", sleek.bfloat16
    if isinstance(dtype, str):
        norm = dtype.strip().lower()
        if norm == "float32":
            return "float32", sleek.float32
        if norm == "bfloat16":
            return "bfloat16", sleek.bfloat16
    raise ValueError(
        f"dtype must be 'float32', 'bfloat16', sleek.float32, or sleek.bfloat16, got {dtype!r}"
    )


def _normalize_graph_buckets(
    graph_buckets: Sequence[int],
    *,
    max_cap: int,
) -> tuple[int, ...]:
    if isinstance(graph_buckets, (str, bytes)):
        raise TypeError("graph_buckets must be a sequence of positive ints, not str/bytes")
    vals: set[int] = set()
    for b in graph_buckets:
        bi = _validate_positive_int(b, "graph_buckets element")
        if bi <= max_cap:
            vals.add(bi)
    return tuple(sorted(vals))


def _bf16_tensor_to_f32_numpy(host_bf16: sleek.Tensor) -> np.ndarray:
    u16 = host_bf16.view(sleek.uint16).numpy()
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _format_instruction_text(text: str, instruction: str | None, *, is_encoder: bool) -> str:
    if instruction is None:
        return text
    if not isinstance(instruction, str):
        raise TypeError(f"instruction must be a str or None, got {type(instruction).__name__}")
    if is_encoder:
        if not instruction:
            return text
        return f"{instruction}{text}" if instruction[-1].isspace() else f"{instruction} {text}"
    return f"Instruct: {instruction}\nQuery:{text}"


def _tokenizer_encode(tokenizer: Any, text: str, *, add_special_tokens: bool = True) -> list[int]:
    if not callable(getattr(tokenizer, "encode", None)) and callable(getattr(tokenizer, "compile", None)):
        tokenizer = _compile_rust_tokenizer(tokenizer)
    try:
        enc = tokenizer.encode(text, add_special_tokens=add_special_tokens)
    except TypeError:
        enc = tokenizer.encode(text)
    ids = enc.ids if hasattr(enc, "ids") else enc
    return [int(x) for x in ids]


def _qk_norm_mode_int(qk_norm: str | None) -> int:
    if qk_norm is None:
        return QK_NORM_NONE
    if qk_norm == "rmsnorm_learned":
        return QK_NORM_RMSNORM_LEARNED
    if qk_norm == "l2_post_rope":
        return QK_NORM_L2_POST_ROPE
    raise ValueError(f"unsupported qk_norm {qk_norm!r}")


def _view_doc_block_mask(
    base: GpuDocumentBlockMask,
    *,
    total_T: int,
    q_block_size: int,
    kv_block_size: int,
    causal: bool = True,
    window: int = 0,
) -> GpuDocumentBlockMask:
    """Zero-allocation contiguous view over pre-allocated ``GpuDocumentBlockMask`` storage."""
    qb = int(q_block_size)
    kb = int(kv_block_size)
    nq = (int(total_T) + qb - 1) // qb
    nkv = (int(total_T) + kb - 1) // kb
    nq_nkv = nq * nkv
    if (
        nq > int(base.kv_num_blocks.numel())
        or nkv > int(base.q_num_blocks.numel())
        or nq_nkv > int(base.kv_indices.numel())
        or nq_nkv > int(base.q_indices.numel())
        or nq_nkv > int(base.q_sem_ranks.numel())
        or nq_nkv > int(base.block_state.numel())
        or nq_nkv > int(base.rank_grid.numel())
    ):
        raise ValueError(
            f"GpuDocumentBlockMask capacity too small for total_T={total_T}, tile=({qb}, {kb}); "
            f"allocate EmbeddingWorkspace with larger max_tokens"
        )
    return GpuDocumentBlockMask(
        batch_size=1,
        num_heads=1,
        q_len=int(total_T),
        kv_len=int(total_T),
        q_block_size=qb,
        kv_block_size=kb,
        kv_num_blocks=base.kv_num_blocks.view((-1,))[:nq].view((1, 1, nq)),
        kv_indices=base.kv_indices.view((-1,))[:nq_nkv].view((1, 1, nq, nkv)),
        q_num_blocks=base.q_num_blocks.view((-1,))[:nkv].view((1, 1, nkv)),
        q_indices=base.q_indices.view((-1,))[:nq_nkv].view((1, 1, nkv, nq)),
        q_sem_ranks=base.q_sem_ranks.view((-1,))[:nq_nkv].view((1, 1, nkv, nq)),
        block_state=base.block_state.view((-1,))[:nq_nkv].view((1, 1, nq, nkv)),
        rank_grid=base.rank_grid.view((-1,))[:nq_nkv].view((1, 1, nq, nkv)),
        mask_mod=base.mask_mod,
        doc_id=None,
        doc_causal=bool(causal),
        doc_window=int(window),
    )


class TextEmbeddingModel:
    """Zero-PyTorch text embedding model supporting causal decoder backbones and bidirectional encoders.

    - Causal backbones (``qwen3``, ``qwen2``, ``llama``, ``mistral``, ``smollm3``, ``llama4_text``):
      uses a 9-op fused layer loop with zero ``KVCache`` and zero ``[T, vocab_size]`` logits,
      bucketed ``B=1`` uploaded ``CUDAGraph`` replay, and packed varlen Tensor-Core FlashAttention
      (``AttentionVariant(causal=True, doc_mask=True)``) for ``B > 1`` batches.
    - Bidirectional encoders (``bert``, ``roberta``, ``xlm-roberta``): delegates cleanly to :class:`sleek.models.encoder.BidirectionalEncoder`.
    """

    def __init__(
        self,
        config: TransformerConfig | EncoderConfig,
        weights: Any,
        workspace: Any,
        *,
        tokenizer: Any = None,
        default_pooling: str | None = None,
        model_dir: str | os.PathLike[str] | None = None,
        graph_buckets: Sequence[int] = _DEFAULT_GRAPH_BUCKETS,
        use_graph: bool = True,
        encoder: Any = None,
        target: str | None = None,
    ) -> None:
        is_enc = isinstance(config, EncoderConfig)
        if not is_enc and not isinstance(config, TransformerConfig):
            raise TypeError(
                f"TextEmbeddingModel config must be TransformerConfig or EncoderConfig, got {type(config).__name__}"
            )
        if default_pooling is None:
            eff_pool = "cls" if is_enc else "last_token"
        else:
            eff_pool = str(default_pooling)
            if eff_pool not in _VALID_POOLINGS:
                raise ValueError(
                    f"default_pooling must be one of {sorted(_VALID_POOLINGS)}, got {default_pooling!r}"
                )

        if (
            tokenizer is not None
            and not callable(getattr(tokenizer, "encode", None))
            and callable(getattr(tokenizer, "compile", None))
        ):
            tokenizer = _compile_rust_tokenizer(tokenizer)
        self.config: TransformerConfig | EncoderConfig = config
        self.weights: Any = weights
        self.workspace: Any = workspace
        self.tokenizer: Any = tokenizer
        self.default_pooling: str = eff_pool
        self.hidden_size: int = int(config.hidden_size)
        self.is_encoder: bool = is_enc
        self.model_dir: Path | None = Path(os.fspath(model_dir)) if model_dir is not None else None
        self.use_graph: bool = bool(use_graph)
        self._raw_target: str | None = target
        self._resolved_target: str | None = None

        if is_enc:
            if encoder is None:
                from .encoder import BidirectionalEncoder

                encoder = BidirectionalEncoder(
                    config,
                    weights,
                    workspace,
                    graph_buckets=graph_buckets,
                    use_graph=use_graph,
                )
            self._encoder: Any = encoder
            self.device: str = str(getattr(encoder, "device", getattr(workspace, "device", "cuda")))
            self._graph_buckets: tuple[int, ...] = _normalize_graph_buckets(
                graph_buckets, max_cap=min(int(workspace.max_tokens), int(workspace.max_seq))
            )
        else:
            if not isinstance(workspace, EmbeddingWorkspace):
                raise TypeError(
                    f"causal TextEmbeddingModel requires EmbeddingWorkspace, got {type(workspace).__name__}"
                )
            self._encoder = None
            self.device = str(workspace.device)
            self._graph_buckets = _normalize_graph_buckets(
                graph_buckets, max_cap=min(workspace.max_tokens, workspace.max_seq)
            )
            self._qk_norm_mode: int = _qk_norm_mode_int(config.qk_norm)
            self._attn_scale: float = 1.0 / math.sqrt(float(config.head_dim))

        w_cfg = getattr(weights, "cfg", None)
        if w_cfg is not None and w_cfg != config:
            raise ValueError(f"TextEmbeddingModel: weights.cfg ({w_cfg}) does not match config ({config})")
        ws_cfg = getattr(workspace, "cfg", None)
        if ws_cfg is not None and ws_cfg != config:
            raise ValueError(f"TextEmbeddingModel: workspace.cfg ({ws_cfg}) does not match config ({config})")

        self._doc_attn_kernel: Any = None
        self._b1_tc_attn_kernel: Any = None
        self._capture_stream: sleek.cuda.Stream | None = None

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_dir: str | os.PathLike[str],
        *,
        device: str = "cuda",
        local_files_only: bool = False,
        cache_dir: str | os.PathLike[str] | None = None,
        load_tokenizer: bool = True,
        max_tokens: int = 2048,
        max_seq: int | None = None,
        max_batch: int = 64,
        graph_buckets: Sequence[int] = _DEFAULT_GRAPH_BUCKETS,
        use_graph: bool = True,
    ) -> "TextEmbeddingModel":
        """Load a causal or bidirectional embedding checkpoint from a local dir or Hugging Face repo ID."""
        resolved = resolve_hf_model(
            model_id_or_dir,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )
        model_dir = resolved.parent if resolved.is_file() else resolved
        is_enc = is_encoder_config_dir(model_dir)
        pool_cfg = read_pooling_config(model_dir, local_files_only=True)
        default_pooling = _resolve_pooling_from_config(pool_cfg, is_encoder=is_enc)

        if is_enc:
            from .encoder import BidirectionalEncoder, EncoderWeights, EncoderWorkspace

            enc_cfg = EncoderConfig.from_json(model_dir)
            enc_weights = EncoderWeights.from_safetensors(enc_cfg, model_dir, device=device)
            enc_ws = EncoderWorkspace.allocate(
                enc_cfg,
                max_tokens=max_tokens,
                max_seq=max_seq,
                max_batch=max_batch,
                device=device,
            )
            encoder = BidirectionalEncoder(
                enc_cfg,
                enc_weights,
                enc_ws,
                graph_buckets=graph_buckets,
                use_graph=use_graph,
            )
            cfg: TransformerConfig | EncoderConfig = enc_cfg
            weights: Any = enc_weights
            ws: Any = enc_ws
        else:
            tx_cfg = TransformerConfig.from_hf_json(model_dir)
            eff_max_tokens = _validate_positive_int(max_tokens, "max_tokens")
            eff_max_seq = (
                min(eff_max_tokens, 8192, int(tx_cfg.max_position_embeddings))
                if max_seq is None
                else _validate_positive_int(max_seq, "max_seq")
            )
            tx_weights = Weights.from_safetensors(
                tx_cfg,
                model_dir,
                device=device,
                include_lm_head=False,
            )
            tx_ws = EmbeddingWorkspace.allocate(
                tx_cfg,
                max_tokens=eff_max_tokens,
                max_seq=eff_max_seq,
                max_batch=max_batch,
                device=device,
            )
            cfg = tx_cfg
            weights = tx_weights
            ws = tx_ws
            encoder = None

        tok = load_serving_tokenizer(model_dir, local_files_only=True) if load_tokenizer else None
        return cls(
            cfg,
            weights,
            ws,
            tokenizer=tok,
            default_pooling=default_pooling,
            model_dir=model_dir,
            graph_buckets=graph_buckets,
            use_graph=use_graph,
            encoder=encoder,
        )

    @property
    def vram_bytes(self) -> int:
        return int(self.weights.total_bytes) + int(self.workspace.vram_bytes)

    @property
    def graph_buckets(self) -> tuple[int, ...]:
        return self._graph_buckets

    def explain(self) -> str:
        w_m = int(self.weights.total_bytes) / float(1 << 20)
        ws_m = int(self.workspace.vram_bytes) / float(1 << 20)
        tot_m = self.vram_bytes / float(1 << 20)
        kind = "encoder" if self.is_encoder else "causal"
        return (
            f"TextEmbeddingModel(kind={kind}, model_type={self.config.model_type!r}, "
            f"hidden_size={self.hidden_size}, default_pooling={self.default_pooling!r}, "
            f"device={self.device!r}, use_graph={self.use_graph}, buckets={self._graph_buckets})\n"
            f"  vram_total : {tot_m:.2f} MiB (weights={w_m:.2f} MiB, workspace={ws_m:.2f} MiB)"
        )

    def __repr__(self) -> str:
        return (
            f"TextEmbeddingModel(model_type={self.config.model_type!r}, is_encoder={self.is_encoder}, "
            f"hidden_size={self.hidden_size}, default_pooling={self.default_pooling!r}, "
            f"vram={self.vram_bytes / float(1 << 20):.2f} MiB)"
        )

    # ------------------------------------------------------------------ Internal kernel & stream helpers

    def _eff_target(self) -> str:
        if self._resolved_target is not None:
            return self._resolved_target
        if _capture.depth > 0:
            if self._raw_target is not None and str(self._raw_target).strip():
                self._resolved_target = str(self._raw_target).strip()
                return self._resolved_target
            raise CaptureError(
                "TextEmbeddingModel: target was not resolved before CUDA Graph capture; "
                "run one eager warm-up call or pass target=... outside sleek.cuda.graph(...)"
            )
        self._resolved_target = str(resolve_target(self._raw_target))
        return self._resolved_target

    def _get_capture_stream(self) -> sleek.cuda.Stream:
        if self._capture_stream is None:
            self._capture_stream = sleek.cuda.Stream()
        return self._capture_stream

    def _get_b1_tc_attn_kernel(self) -> tuple[str, Any] | None:
        if self._b1_tc_attn_kernel is not None:
            return self._b1_tc_attn_kernel
        cfg = self.config
        assert isinstance(cfg, TransformerConfig)
        if cfg.head_dim not in (64, 128):
            return None
        kname = "attn_prefill_tc_gqa_d64" if cfg.head_dim == 64 else "attn_prefill_tc_gqa_d128"
        hk = _try_hosted_tc_kernel(kname, self._raw_target)
        if hk is not None:
            self._b1_tc_attn_kernel = ("hosted", hk)
            return self._b1_tc_attn_kernel
        if _capture.depth > 0:
            return None
        ca = sleek.compile(
            AttentionVariant(head_dim=cfg.head_dim, causal=True, doc_mask=False),
            target=self._eff_target(),
        )
        self._b1_tc_attn_kernel = ("compiled", ca)
        return self._b1_tc_attn_kernel

    def _get_doc_attn_kernel(self) -> Any:
        if self._doc_attn_kernel is None:
            if _capture.depth > 0:
                raise CaptureError(
                    "TextEmbeddingModel: packed varlen doc_mask attention must be warmed outside "
                    "CUDA Graph capture"
                )
            cfg = self.config
            assert isinstance(cfg, TransformerConfig)
            self._doc_attn_kernel = sleek.compile(
                AttentionVariant(head_dim=cfg.head_dim, causal=True, doc_mask=True),
                target=self._eff_target(),
            )
        return self._doc_attn_kernel

    def _bucket_for_len(self, seq_len: int) -> int | None:
        if seq_len <= 0:
            return None
        for b in self._graph_buckets:
            if seq_len <= b:
                return b
        return None

    # ------------------------------------------------------------------ Input parsing & tokenization

    def _prepare_token_sequences(
        self,
        texts_or_token_ids: str | Sequence[str] | Sequence[Sequence[int]],
        *,
        pooling: str,
        max_length: int,
        instruction: str | None,
        add_eos: bool | None,
    ) -> list[list[int]]:
        if isinstance(texts_or_token_ids, bytes):
            raise TypeError("texts_or_token_ids must be str, Sequence[str], or Sequence[Sequence[int]], not bytes")

        is_raw_text: bool
        raw_texts: list[str] = []
        raw_seqs: list[list[int]] = []

        if isinstance(texts_or_token_ids, str):
            is_raw_text = True
            raw_texts = [texts_or_token_ids]
        elif isinstance(texts_or_token_ids, Sequence):
            items = list(texts_or_token_ids)
            if not items:
                return []
            first = items[0]
            if isinstance(first, str):
                is_raw_text = True
                for idx, item in enumerate(items):
                    if not isinstance(item, str):
                        raise TypeError(
                            f"texts_or_token_ids[{idx}]: mixed input types (expected str, got {type(item).__name__})"
                        )
                raw_texts = items
            else:
                is_raw_text = False
                for idx, item in enumerate(items):
                    if isinstance(item, (str, bytes)):
                        raise TypeError(
                            f"texts_or_token_ids[{idx}]: mixed input types (expected token ID sequence, got {type(item).__name__})"
                        )
                    if isinstance(item, np.ndarray):
                        if item.ndim != 1 or not np.issubdtype(item.dtype, np.integer):
                            raise TypeError(
                                f"texts_or_token_ids[{idx}]: numpy token ID sequence must be 1-D integer array, "
                                f"got shape={item.shape} dtype={item.dtype}"
                            )
                        seq = [int(t) for t in item.tolist()]
                    elif isinstance(item, Sequence):
                        seq = []
                        for j, tok in enumerate(item):
                            if isinstance(tok, bool) or not isinstance(tok, (int, np.integer)):
                                raise TypeError(
                                    f"texts_or_token_ids[{idx}][{j}]: token ID must be an int, got {type(tok).__name__}"
                                )
                            seq.append(int(tok))
                    else:
                        raise TypeError(
                            f"texts_or_token_ids[{idx}] must be a Sequence[int], got {type(item).__name__}"
                        )
                    raw_seqs.append(seq)
        else:
            raise TypeError(
                f"texts_or_token_ids must be str, Sequence[str], or Sequence[Sequence[int]], "
                f"got {type(texts_or_token_ids).__name__}"
            )

        vocab_size = int(self.config.vocab_size)
        eff_max_len = min(int(max_length), int(self.workspace.max_seq), int(self.workspace.max_tokens))

        if is_raw_text:
            if self.tokenizer is None:
                raise RuntimeError(
                    "TextEmbeddingModel.encode: tokenizer is not loaded; pass load_tokenizer=True "
                    "to from_pretrained(...) or pass pre-tokenized Sequence[Sequence[int]]"
                )
            enc_tok = self.tokenizer
            if not callable(getattr(enc_tok, "encode", None)) and callable(getattr(enc_tok, "compile", None)):
                enc_tok = _compile_rust_tokenizer(enc_tok)
            out_seqs: list[list[int]] = []
            if self.is_encoder:
                enc_cfg = self.config
                assert isinstance(enc_cfg, EncoderConfig)
                sep_id = int(enc_cfg.sep_token_id)
                for text in raw_texts:
                    fmt = _format_instruction_text(text, instruction, is_encoder=True)
                    ids = _tokenizer_encode(enc_tok, fmt, add_special_tokens=True)
                    if len(ids) > eff_max_len:
                        if ids[-1] == sep_id and eff_max_len >= 2:
                            ids = ids[: eff_max_len - 1] + [sep_id]
                        else:
                            ids = ids[:eff_max_len]
                    out_seqs.append(ids)
            else:
                tx_cfg = self.config
                assert isinstance(tx_cfg, TransformerConfig)
                eos_id = int(tx_cfg.eos_token_id)
                want_eos = (pooling == "last_token") if add_eos is None else bool(add_eos)
                for text in raw_texts:
                    fmt = _format_instruction_text(text, instruction, is_encoder=False)
                    ids = _tokenizer_encode(enc_tok, fmt, add_special_tokens=True)
                    if len(ids) > eff_max_len:
                        if want_eos:
                            ids = ids[: eff_max_len - 1] + [eos_id]
                        else:
                            ids = ids[:eff_max_len]
                    elif want_eos and (not ids or ids[-1] != eos_id):
                        if len(ids) >= eff_max_len:
                            ids = ids[: eff_max_len - 1] + [eos_id]
                        else:
                            ids = ids + [eos_id]
                    out_seqs.append(ids)
            seqs = out_seqs
        else:
            if instruction is not None:
                raise ValueError(
                    "TextEmbeddingModel.encode: instruction= cannot be applied to pre-tokenized token IDs"
                )
            seqs = []
            if not self.is_encoder and add_eos is True:
                tx_cfg = self.config
                assert isinstance(tx_cfg, TransformerConfig)
                eos_id = int(tx_cfg.eos_token_id)
                for s in raw_seqs:
                    if len(s) > eff_max_len:
                        s = s[: eff_max_len - 1] + [eos_id]
                    elif not s or s[-1] != eos_id:
                        if len(s) >= eff_max_len:
                            s = s[: eff_max_len - 1] + [eos_id]
                        else:
                            s = s + [eos_id]
                    seqs.append(s)
            else:
                # Never mutate or append EOS to pre-tokenized sequences unless add_eos=True.
                for s in raw_seqs:
                    seqs.append(s[: int(max_length)] if len(s) > int(max_length) else s)

        ws_max_tokens = int(self.workspace.max_tokens)
        ws_max_seq = int(self.workspace.max_seq)
        for idx, s in enumerate(seqs):
            if len(s) > ws_max_tokens:
                raise ValueError(
                    f"sequence {idx} length ({len(s)}) exceeds workspace max_tokens={ws_max_tokens}; "
                    f"raise max_tokens when creating EmbeddingWorkspace/TextEmbeddingModel or lower max_length"
                )
            if len(s) > ws_max_seq:
                raise ValueError(
                    f"sequence {idx} length ({len(s)}) exceeds workspace max_seq={ws_max_seq}; "
                    f"raise max_seq when creating EmbeddingWorkspace/TextEmbeddingModel or lower max_length"
                )
            for tid in s:
                if tid < 0 or tid >= vocab_size:
                    raise ValueError(f"sequence {idx}: token id {tid} out of range [0, {vocab_size})")
        return seqs

    # ------------------------------------------------------------------ 9-op Causal Forward Pass

    def _causal_forward_body(
        self,
        total_T: int,
        batch_len: int,
        *,
        is_b1: bool,
        positions_dev: sleek.Tensor,
        cu_seqlens_dev: sleek.Tensor,
        doc_ids_dev: sleek.Tensor | None,
        out_buf: sleek.Tensor,
        pooling: str,
        normalize: bool,
        out_dim: int,
        out_dtype: str,
        stream: sleek.cuda.Stream,
    ) -> sleek.Tensor:
        """Execute the 9-op causal transformer layer loop + fused pooling/slice/L2-norm."""
        cfg = self.config
        assert isinstance(cfg, TransformerConfig)
        ws = self.workspace
        assert isinstance(ws, EmbeddingWorkspace)
        weights = self.weights

        eff_target = self._eff_target()
        lin_target = eff_target if _capture.depth > 0 else self._raw_target
        use_pdl = supports_pdl(eff_target)
        qkv_dim = cfg.q_dim + 2 * cfg.kv_dim
        two_inter = 2 * cfg.intermediate_size
        q_dim = cfg.q_dim
        kv_dim = cfg.kv_dim
        num_layers = cfg.num_hidden_layers
        has_window = any(cfg.layer_sliding_window(i) != 0 for i in range(num_layers))
        eps = float(cfg.rms_norm_eps)
        sc = self._attn_scale
        qk_mode = self._qk_norm_mode
        interleaved = 1 if cfg.rope_interleaved else 0
        sk_partials = ws.splitk_ws.partials if ws.splitk_ws is not None else None

        # Contiguous zero-copy views over static workspace buffers
        h0 = ws.h0[:total_T]
        h1 = ws.h1[:total_T]
        normed = ws.normed[:total_T]
        qkv_out = ws.qkv_or_gu.view((-1,))[: total_T * qkv_dim].view((total_T, qkv_dim))
        gu_out = ws.qkv_or_gu.view((-1,))[: total_T * two_inter].view((total_T, two_inter))
        q_rot = ws.q_rot[:total_T]
        k_rot = ws.k_rot[:total_T]
        v_buf = ws.v_buf[:total_T]
        attn_out = ws.attn_out[:total_T]
        q_rot_2d = q_rot.view((total_T, q_dim))
        k_rot_2d = k_rot.view((total_T, kv_dim))
        v_buf_2d = v_buf.view((total_T, kv_dim))
        attn_out_2d = attn_out.view((total_T, q_dim))
        lse = ws.lse_buf[:total_T]
        o_or_down = ws.o_or_down[:total_T]
        swiglu = ws.swiglu[:total_T]

        # Resolve attention backend once before layer loop
        b1_tc_pair: tuple[str, Any] | None = None
        doc_ca: Any = None
        cached_doc_bm: dict[int, Any] = {}
        doc_ids_2d: sleek.Tensor | None = None

        if is_b1:
            if cfg.head_dim in (64, 128):
                b1_tc_pair = self._get_b1_tc_attn_kernel()
        elif (
            cfg.head_dim in (64, 128)
            and (total_T >= 16 or has_window)
            and ws.doc_block_mask is not None
            and doc_ids_dev is not None
        ):
            ca = self._get_doc_attn_kernel()
            if ca.fwd_kernel.refusal(t_len=total_T, tkv=total_T) is None:
                doc_ca = ca
                doc_ids_2d = doc_ids_dev.view((1, total_T))

        # Initial embedding gather + layer-0 pre-norm
        embed_gather_bf16(
            ws.token_ids_dev[:total_T],
            weights.embed_tokens,
            h0,
            target=eff_target,
            stream=stream,
            pdl=use_pdl,
        )
        if num_layers > 0:
            rms_norm_bf16(
                h0,
                weights.layers[0].input_layernorm,
                normed,
                eps=eps,
                target=eff_target,
                stream=stream,
                pdl=use_pdl,
            )
        else:
            rms_norm_bf16(
                h0,
                weights.norm,
                normed,
                eps=eps,
                target=eff_target,
                stream=stream,
                pdl=use_pdl,
            )

        for i, lw in enumerate(weights.layers):
            layer_win = cfg.layer_sliding_window(i)

            # 1. Packed QKV projection
            linear_bf16(
                normed,
                lw.qkv_proj,
                out=qkv_out,
                workspace=sk_partials,
                target=lin_target,
                stream=stream,
                pdl=use_pdl,
            )

            # 2. Fused unpack + optional bias + optional QK-norm + per-token RoPE
            qkv_qknorm_rope_varlen_bf16(
                qkv_out,
                q_rot,
                k_rot,
                v_buf,
                num_heads=cfg.num_attention_heads,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                qkv_bias=lw.qkv_bias,
                q_norm_w=lw.q_norm,
                k_norm_w=lw.k_norm,
                qk_norm_mode=qk_mode,
                positions=positions_dev,
                cos_sin=ws.cos_sin,
                eps=eps,
                apply_rope=(1 if cfg.layer_uses_rope(i) else 0),
                interleaved=interleaved,
                target=eff_target,
                stream=stream,
                pdl=use_pdl,
            )

            # 3. Causal attention (B=1 TC / B>1 packed varlen doc_mask TC / portable varlen fallback)
            if is_b1:
                use_b1_tc = b1_tc_pair is not None and (total_T >= 16 or layer_win != 0)
                if use_b1_tc:
                    assert b1_tc_pair is not None
                    kind, kern = b1_tc_pair
                    if kind == "hosted":
                        kern(
                            q=q_rot_2d,
                            k=k_rot_2d,
                            v=v_buf_2d,
                            o=attn_out_2d,
                            lse=lse,
                            t_len=total_T,
                            tkv=total_T,
                            h_q=cfg.num_attention_heads,
                            h_kv=cfg.num_key_value_heads,
                            q_offset=0,
                            window=layer_win,
                            scale=sc,
                            stream=stream,
                        )
                    else:
                        kern(
                            q_rot,
                            k_rot,
                            v_buf,
                            scale=sc,
                            window=layer_win,
                            out=attn_out,
                            lse=lse,
                            stream=stream,
                        )
                else:
                    if layer_win != 0 and total_T > layer_win:
                        raise ValueError(
                            f"sliding_window={layer_win} (with total_T={total_T}) requires head_dim in (64, 128) "
                            "with TC FlashAttention"
                        )
                    varlen_gqa_attn_bf16(
                        q_rot,
                        k_rot,
                        v_buf,
                        cu_seqlens_dev,
                        out=attn_out,
                        scale=sc,
                        causal=True,
                        target=eff_target,
                        stream=stream,
                        pdl=use_pdl,
                    )
            elif doc_ca is not None:
                assert ws.doc_block_mask is not None and doc_ids_2d is not None
                bm = cached_doc_bm.get(layer_win)
                if bm is None:
                    bm_view = _view_doc_block_mask(
                        ws.doc_block_mask,
                        total_T=total_T,
                        q_block_size=doc_ca.q_block_size,
                        kv_block_size=doc_ca.kv_block_size,
                        causal=True,
                        window=layer_win,
                    )
                    build_document_block_mask_gpu(
                        doc_ids_2d,
                        workspace=bm_view,
                        q_block_size=doc_ca.q_block_size,
                        kv_block_size=doc_ca.kv_block_size,
                        causal=True,
                        window=layer_win,
                        stream=stream,
                        target=eff_target,
                    )
                    bm = bm_view.to_block_mask(host=False)
                    # Cache only when all layers reuse the same window; if a second window
                    # overwrites the shared workspace buffers, don't keep a stale entry.
                    if cached_doc_bm:
                        cached_doc_bm.clear()
                    cached_doc_bm[layer_win] = bm
                doc_ca(
                    q_rot,
                    k_rot,
                    v_buf,
                    scale=sc,
                    window=layer_win,
                    block_mask=bm,
                    doc_id=doc_ids_2d,
                    out=attn_out,
                    lse=lse,
                    stream=stream,
                )
            else:
                if layer_win != 0 and total_T > layer_win:
                    raise ValueError(
                        f"packed varlen sliding_window={layer_win} (with total_T={total_T}) requires "
                        "head_dim in (64, 128) with TC FlashAttention"
                    )
                varlen_gqa_attn_bf16(
                    q_rot,
                    k_rot,
                    v_buf,
                    cu_seqlens_dev,
                    out=attn_out,
                    scale=sc,
                    causal=True,
                    target=eff_target,
                    stream=stream,
                    pdl=use_pdl,
                )

            # 4. Output projection
            linear_bf16(
                attn_out_2d,
                lw.o_proj,
                out=o_or_down,
                workspace=sk_partials,
                target=lin_target,
                stream=stream,
                pdl=use_pdl,
            )

            # 5. Fused residual add + post-attention RMSNorm
            res_add_rmsnorm_bf16(
                h0,
                o_or_down,
                lw.post_attention_layernorm,
                out_res=h1,
                out_norm=normed,
                eps=eps,
                target=eff_target,
                stream=stream,
                pdl=use_pdl,
            )

            # 6. Packed Gate+Up projection
            linear_bf16(
                normed,
                lw.gate_up_proj,
                out=gu_out,
                workspace=sk_partials,
                target=lin_target,
                stream=stream,
                pdl=use_pdl,
            )

            # 7. Fused packed SwiGLU
            swiglu_packed_bf16(
                gu_out,
                out=swiglu,
                target=eff_target,
                stream=stream,
                pdl=use_pdl,
            )

            # 8. Down projection
            linear_bf16(
                swiglu,
                lw.down_proj,
                out=o_or_down,
                workspace=sk_partials,
                target=lin_target,
                stream=stream,
                pdl=use_pdl,
            )

            # 9. Fused residual add + next-layer RMSNorm (or final model norm on last layer)
            next_norm = weights.layers[i + 1].input_layernorm if (i + 1) < num_layers else weights.norm
            res_add_rmsnorm_bf16(
                h1,
                o_or_down,
                next_norm,
                out_res=h0,
                out_norm=normed,
                eps=eps,
                target=eff_target,
                stream=stream,
                pdl=use_pdl,
            )

        # Final fused pooling + Matryoshka slice + FP32 L2-norm
        del batch_len
        pool_slice_l2norm(
            normed,
            cu_seqlens_dev,
            out=out_buf,
            pool_mode=pooling,
            normalize=normalize,
            eps=1e-12,
            out_dim=out_dim,
            out_dtype=out_dtype,
            target=eff_target,
            stream=stream,
            pdl=use_pdl,
        )
        return out_buf

    def _capture_b1_graph(
        self,
        bucket_t: int,
        *,
        pooling: str,
        normalize: bool,
        out_dim: int,
        out_dtype: str,
        active_stream: sleek.cuda.Stream,
    ) -> sleek.cuda.CUDAGraph:
        ws = self.workspace
        assert isinstance(ws, EmbeddingWorkspace)
        eff_target = self._eff_target()
        use_pdl = supports_pdl(eff_target)
        key = (
            self.weights.generation,
            ws.generation,
            eff_target,
            bool(use_pdl),
            int(bucket_t),
            pooling,
            bool(normalize),
            int(out_dim),
            out_dtype,
        )
        cached = ws._graph_cache.get(key)
        if cached is not None:
            return cached

        cap_s = self._get_capture_stream() if active_stream.cuda_stream == 0 else active_stream
        base_out = ws.out_emb_f32 if out_dtype == "float32" else ws.out_emb_bf16
        ws_out = base_out.view((-1,))[:out_dim].view((1, out_dim))
        pos_b1 = ws.b1_positions_dev[:bucket_t]
        cu_b1 = ws.cu_seqlens_dev[:2]

        # Seed valid metadata for warmup/capture (token 0, seq len = bucket_t)
        if ws._h2d_in_flight:
            ws._h2d_done_event.synchronize()
            ws._h2d_in_flight = False
        tok_np = ws.token_ids_host.numpy()
        tok_np[:bucket_t] = 0
        cu_np = ws.cu_seqlens_host.numpy()
        cu_np[0] = 0
        cu_np[1] = int(bucket_t)

        g = sleek.cuda.CUDAGraph()
        with sleek.cuda.stream(cap_s):
            if ws._last_stream_handle is not None and ws._last_stream_handle != cap_s.cuda_stream:
                cap_s.wait_event(ws._compute_done_event)
            ws.token_ids_dev[:bucket_t].copy_(ws.token_ids_host[:bucket_t], non_blocking=True)
            cu_b1.copy_(ws.cu_seqlens_host[:2], non_blocking=True)
            # Warmup once eagerly so every AOT/DSL kernel is compiled & loaded before capture
            self._causal_forward_body(
                bucket_t,
                1,
                is_b1=True,
                positions_dev=pos_b1,
                cu_seqlens_dev=cu_b1,
                doc_ids_dev=None,
                out_buf=ws_out,
                pooling=pooling,
                normalize=normalize,
                out_dim=out_dim,
                out_dtype=out_dtype,
                stream=cap_s,
            )
            cap_s.synchronize()
            with sleek.cuda.graph(g, stream=cap_s):
                self._causal_forward_body(
                    bucket_t,
                    1,
                    is_b1=True,
                    positions_dev=pos_b1,
                    cu_seqlens_dev=cu_b1,
                    doc_ids_dev=None,
                    out_buf=ws_out,
                    pooling=pooling,
                    normalize=normalize,
                    out_dim=out_dim,
                    out_dtype=out_dtype,
                    stream=cap_s,
                )
            # Fail-closed PDL policy: bucketed B=1 graphs mix PDL-enabled DSL/CuTe ops with
            # Split-K GEMM (M >= 8) and hosted TC prefill attention (T >= 16) that do not emit
            # explicit griddepcontrol.wait, so keep standard CUDA Graph dependency edges.
            g.upload(cap_s)
            cap_s.synchronize()
        ws._graph_cache[key] = g
        ws._h2d_in_flight = False
        ws._last_stream_handle = None
        return g

    def _run_causal_chunk(
        self,
        chunk: list[list[int]],
        *,
        pooling: str,
        normalize: bool,
        out_dim: int,
        out_dtype: str,
        dst_dev: sleek.Tensor | None,
        use_graph: bool,
        active_stream: sleek.cuda.Stream,
    ) -> sleek.Tensor:
        """Run one packed causal chunk on ``active_stream``; return device tensor ``[B_chunk, out_dim]``."""
        ws = self.workspace
        assert isinstance(ws, EmbeddingWorkspace)
        b_chunk = len(chunk)
        total_T = sum(len(s) for s in chunk)
        base_out = ws.out_emb_f32 if out_dtype == "float32" else ws.out_emb_bf16
        ws_out = base_out.view((-1,))[: b_chunk * out_dim].view((b_chunk, out_dim))

        capturing = _capture.depth > 0
        if capturing:
            # Validate target, cross-stream isolation, and pre-warmed doc attention BEFORE
            # mutating pinned staging buffers or recording any H2D memcpy nodes. Never call
            # cuEventQuery / cuStreamWaitEvent on external events during global stream capture
            # (both raise CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED / ISOLATION).
            self._eff_target()
            if ws._last_stream_handle is not None and ws._last_stream_handle != active_stream.cuda_stream:
                raise CaptureError(
                    "TextEmbeddingModel.encode: workspace was last used asynchronously on a different stream; "
                    "warm up on the capture stream or run a synchronous encode before sleek.cuda.graph(...)"
                )
            if total_T > 0 and b_chunk > 1:
                cfg = self.config
                assert isinstance(cfg, TransformerConfig)
                has_window = any(cfg.layer_sliding_window(i) != 0 for i in range(cfg.num_hidden_layers))
                if (
                    cfg.head_dim in (64, 128)
                    and (total_T >= 16 or has_window)
                    and ws.doc_block_mask is not None
                ):
                    self._get_doc_attn_kernel()
        else:
            # Guard cross-stream workspace reuse BEFORE zeroing ws_out or issuing H2D copies.
            if ws._last_stream_handle is not None and ws._last_stream_handle != active_stream.cuda_stream:
                active_stream.wait_event(ws._compute_done_event)

        if total_T == 0:
            target_buf = dst_dev if dst_dev is not None else ws_out
            target_buf.zero_()
            if dst_dev is None and not capturing:
                ws._compute_done_event.record(active_stream)
                ws._last_stream_handle = active_stream.cuda_stream
            return target_buf

        # Fast path: B=1 bucketed uploaded CUDAGraph
        if b_chunk == 1 and use_graph and not capturing:
            seq = chunk[0]
            seq_len = len(seq)
            bucket_t = self._bucket_for_len(seq_len)
            if bucket_t is not None:
                g = self._capture_b1_graph(
                    bucket_t,
                    pooling=pooling,
                    normalize=normalize,
                    out_dim=out_dim,
                    out_dtype=out_dtype,
                    active_stream=active_stream,
                )
                if ws._h2d_in_flight:
                    ws._h2d_done_event.synchronize()
                    ws._h2d_in_flight = False
                tok_np = ws.token_ids_host.numpy()
                tok_np[:seq_len] = seq
                if seq_len < bucket_t:
                    tok_np[seq_len:bucket_t] = 0
                cu_np = ws.cu_seqlens_host.numpy()
                cu_np[0] = 0
                cu_np[1] = seq_len

                ws.token_ids_dev[:bucket_t].copy_(ws.token_ids_host[:bucket_t], non_blocking=True)
                ws.cu_seqlens_dev[:2].copy_(ws.cu_seqlens_host[:2], non_blocking=True)
                ws._h2d_done_event.record(active_stream)
                ws._h2d_in_flight = True

                g.replay(stream=active_stream)

                if dst_dev is not None:
                    dst_dev.copy_(ws_out, non_blocking=True)
                    result_buf = dst_dev
                else:
                    result_buf = ws_out
                ws._compute_done_event.record(active_stream)
                ws._last_stream_handle = active_stream.cuda_stream
                return result_buf

        # Eager path (B=1 unbucketed or B>1 packed varlen)
        if ws._h2d_in_flight and _capture.depth == 0:
            ws._h2d_done_event.synchronize()
            ws._h2d_in_flight = False

        tok_np = ws.token_ids_host.numpy()
        pos_np = ws.positions_host.numpy()
        cu_np = ws.cu_seqlens_host.numpy()
        doc_np = ws.doc_ids_host.numpy() if b_chunk > 1 else None

        off = 0
        cu_np[0] = 0
        for b_idx, seq in enumerate(chunk):
            slen = len(seq)
            if slen > 0:
                end = off + slen
                tok_np[off:end] = seq
                pos_np[off:end] = np.arange(slen, dtype=np.int32)
                if doc_np is not None:
                    doc_np[off:end] = b_idx
                off = end
            cu_np[b_idx + 1] = off

        ws.token_ids_dev[:total_T].copy_(ws.token_ids_host[:total_T], non_blocking=True)
        ws.cu_seqlens_dev[: b_chunk + 1].copy_(ws.cu_seqlens_host[: b_chunk + 1], non_blocking=True)
        if b_chunk == 1:
            pos_dev = ws.b1_positions_dev[:total_T]
            doc_dev = None
        else:
            ws.positions_dev[:total_T].copy_(ws.positions_host[:total_T], non_blocking=True)
            ws.doc_ids_dev[:total_T].copy_(ws.doc_ids_host[:total_T], non_blocking=True)
            pos_dev = ws.positions_dev[:total_T]
            doc_dev = ws.doc_ids_dev[:total_T]

        if _capture.depth == 0:
            ws._h2d_done_event.record(active_stream)
            ws._h2d_in_flight = True

        target_buf = dst_dev if dst_dev is not None else ws_out
        self._causal_forward_body(
            total_T,
            b_chunk,
            is_b1=(b_chunk == 1),
            positions_dev=pos_dev,
            cu_seqlens_dev=ws.cu_seqlens_dev[: b_chunk + 1],
            doc_ids_dev=doc_dev,
            out_buf=target_buf,
            pooling=pooling,
            normalize=normalize,
            out_dim=out_dim,
            out_dtype=out_dtype,
            stream=active_stream,
        )
        if _capture.depth == 0:
            ws._compute_done_event.record(active_stream)
            ws._last_stream_handle = active_stream.cuda_stream
        return target_buf

    # ------------------------------------------------------------------ Public encode()

    def encode(
        self,
        texts_or_token_ids: str | Sequence[str] | Sequence[Sequence[int]],
        *,
        pooling: str | None = None,
        normalize: bool = True,
        dim: int | None = None,
        max_length: int = 8192,
        batch_size: int = 32,
        instruction: str | None = None,
        return_device: bool = False,
        dtype: str | sleek.dtype = "float32",
        out: sleek.Tensor | None = None,
        add_eos: bool | None = None,
        use_graph: bool | None = None,
        stream: Any = None,
    ) -> np.ndarray | sleek.Tensor:
        """Encode raw text(s) or pre-tokenized ID sequences into ``[B, dim]`` embeddings."""
        eff_pooling = self.default_pooling if pooling is None else str(pooling)
        if eff_pooling not in _VALID_POOLINGS:
            raise ValueError(f"pooling must be one of {sorted(_VALID_POOLINGS)}, got {pooling!r}")

        if dim is None:
            eff_dim = self.hidden_size
        else:
            if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)):
                raise ValueError(f"dim must be an int in [1, {self.hidden_size}], got {dim!r}")
            eff_dim = int(dim)
            if not (1 <= eff_dim <= self.hidden_size):
                raise ValueError(f"dim={eff_dim} out of range [1, {self.hidden_size}]")

        dt_name, dt_obj = _normalize_output_dtype(dtype)
        eff_max_len = _validate_positive_int(max_length, "max_length")
        eff_batch_size = _validate_positive_int(batch_size, "batch_size")
        eff_use_graph = self.use_graph if use_graph is None else bool(use_graph)

        if out is not None and not return_device:
            raise ValueError("TextEmbeddingModel.encode: out= is only supported when return_device=True")

        seqs = self._prepare_token_sequences(
            texts_or_token_ids,
            pooling=eff_pooling,
            max_length=eff_max_len,
            instruction=instruction,
            add_eos=add_eos,
        )
        total_b = len(seqs)

        if out is not None:
            if not isinstance(out, sleek.Tensor):
                raise TypeError(f"out must be a sleek.Tensor, got {type(out).__name__}")
            if not out.is_cuda:
                raise TypeError("out must be a CUDA sleek.Tensor")
            if not out.is_contiguous():
                raise ValueError("out must be contiguous")
            if tuple(int(v) for v in out.shape) != (total_b, eff_dim):
                raise ValueError(f"out shape {tuple(out.shape)} != expected {(total_b, eff_dim)}")
            if dtype_name(out) != dt_name:
                raise ValueError(f"out dtype {dtype_name(out)!r} != requested dtype {dt_name!r}")
            _check_writable("out", out, "TextEmbeddingModel.encode")

        if _capture.depth > 0:
            if not return_device:
                raise CaptureError(
                    "TextEmbeddingModel.encode(return_device=False) synchronizes host; pass return_device=True "
                    "and pre-allocated out= during CUDA Graph capture"
                )
            if out is None:
                raise CaptureError(
                    "TextEmbeddingModel.encode: pass pre-allocated out= during CUDA Graph capture"
                )

        if total_b == 0:
            if return_device:
                if out is not None:
                    return out
                empty_stream = resolve_stream(ref=self.workspace.h0, stream=stream)
                with sleek.cuda.stream(empty_stream):
                    return sleek.empty((0, eff_dim), dtype=dt_obj, device=self.device)
            return np.empty((0, eff_dim), dtype=np.float32)

        if str(self.device) == "meta":
            raise RuntimeError("cannot run TextEmbeddingModel.encode on a meta-device model")

        # Delegate bidirectional encoder models cleanly to BidirectionalEncoder
        if self.is_encoder:
            if total_b <= eff_batch_size:
                return self._encoder.encode_token_ids(
                    seqs,
                    pooling=eff_pooling,
                    normalize=normalize,
                    dim=eff_dim,
                    dtype=dt_name,
                    return_device=return_device,
                    out=out,
                    use_graph=eff_use_graph,
                    stream=stream,
                )
            if _capture.depth > 0:
                raise CaptureError(
                    "TextEmbeddingModel.encode: multi-batch encoder execution cannot be captured into a "
                    "CUDA Graph because batches share pinned metadata staging buffers; raise batch_size or "
                    "capture a single batch"
                )
            if return_device:
                enc_stream = resolve_stream(ref=self.workspace.h0, stream=stream)
                with sleek.cuda.stream(enc_stream):
                    result_dev = (
                        out
                        if out is not None
                        else sleek.empty((total_b, eff_dim), dtype=dt_obj, device=self.device)
                    )
                    for start in range(0, total_b, eff_batch_size):
                        sub = seqs[start : start + eff_batch_size]
                        self._encoder.encode_token_ids(
                            sub,
                            pooling=eff_pooling,
                            normalize=normalize,
                            dim=eff_dim,
                            dtype=dt_name,
                            return_device=True,
                            out=result_dev[start : start + len(sub)],
                            use_graph=eff_use_graph,
                            stream=enc_stream,
                        )
                    return result_dev
            result_np = np.empty((total_b, eff_dim), dtype=np.float32)
            for start in range(0, total_b, eff_batch_size):
                sub = seqs[start : start + eff_batch_size]
                part = self._encoder.encode_token_ids(
                    sub,
                    pooling=eff_pooling,
                    normalize=normalize,
                    dim=eff_dim,
                    dtype=dt_name,
                    return_device=False,
                    use_graph=eff_use_graph,
                    stream=stream,
                )
                result_np[start : start + len(sub)] = part
            return result_np

        ws = self.workspace
        assert isinstance(ws, EmbeddingWorkspace)
        if out is not None:
            for ws_buf in ws._device_tensors():
                if _ranges_overlap(out, ws_buf):
                    raise ValueError(
                        "TextEmbeddingModel.encode: caller-supplied out= must not overlap workspace buffers"
                    )
            w_arena = getattr(self.weights, "arena", None)
            if w_arena is not None:
                w_storage = w_arena.storage("w")
                if _ranges_overlap(out, w_storage):
                    raise ValueError(
                        "TextEmbeddingModel.encode: caller-supplied out= must not overlap model weights"
                    )

        # Partition sequences into packed chunks honoring BOTH batch_size/max_batch and max_tokens
        max_chunk_b = min(eff_batch_size, ws.max_batch)
        max_toks = ws.max_tokens
        chunks: list[list[list[int]]] = []
        cur_chunk: list[list[int]] = []
        cur_toks = 0
        for s in seqs:
            slen = len(s)
            if cur_chunk and (len(cur_chunk) >= max_chunk_b or cur_toks + slen > max_toks):
                chunks.append(cur_chunk)
                cur_chunk = []
                cur_toks = 0
            cur_chunk.append(s)
            cur_toks += slen
        if cur_chunk:
            chunks.append(cur_chunk)

        if _capture.depth > 0 and len(chunks) > 1:
            raise CaptureError(
                f"TextEmbeddingModel.encode: multi-chunk execution ({len(chunks)} chunks) cannot be "
                "captured into a CUDA Graph because chunks share static pinned metadata staging buffers; "
                "raise max_tokens/max_batch/batch_size or capture a single chunk"
            )

        exec_stream = resolve_stream(ref=ws.h0, stream=stream)
        with sleek.cuda.stream(exec_stream):
            active_stream = exec_stream if exec_stream is not None else sleek.cuda.current_stream()

            if return_device:
                result_dev = (
                    out
                    if out is not None
                    else sleek.empty((total_b, eff_dim), dtype=dt_obj, device=self.device)
                )
                row_off = 0
                for chunk in chunks:
                    b_c = len(chunk)
                    dst_slice = result_dev[row_off : row_off + b_c]
                    self._run_causal_chunk(
                        chunk,
                        pooling=eff_pooling,
                        normalize=normalize,
                        out_dim=eff_dim,
                        out_dtype=dt_name,
                        dst_dev=dst_slice,
                        use_graph=eff_use_graph,
                        active_stream=active_stream,
                    )
                    row_off += b_c
                return result_dev

            result_np = np.empty((total_b, eff_dim), dtype=np.float32)
            base_host = ws.out_emb_f32_host if dt_name == "float32" else ws.out_emb_bf16_host
            row_off = 0
            for chunk in chunks:
                b_c = len(chunk)
                dev_out = self._run_causal_chunk(
                    chunk,
                    pooling=eff_pooling,
                    normalize=normalize,
                    out_dim=eff_dim,
                    out_dtype=dt_name,
                    dst_dev=None,
                    use_graph=eff_use_graph,
                    active_stream=active_stream,
                )
                host_view = base_host.view((-1,))[: b_c * eff_dim].view((b_c, eff_dim))
                host_view.copy_(dev_out, non_blocking=True)
                active_stream.synchronize()
                ws._h2d_in_flight = False
                ws._last_stream_handle = None
                if dt_name == "float32":
                    result_np[row_off : row_off + b_c] = host_view.numpy()
                else:
                    result_np[row_off : row_off + b_c] = _bf16_tensor_to_f32_numpy(host_view)
                row_off += b_c
            return result_np
