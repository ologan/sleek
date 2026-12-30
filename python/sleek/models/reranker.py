# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Torch-free causal cross-encoder reranker backed by ``TextEmbeddingModel`` and a 2-row LM head slice.

Allocates zero ``KVCache`` and zero full ``[vocab_size, hidden_size]`` ``lm_head``: only the two
classification rows ``[no_token_id, yes_token_id]`` (``BF16[2, H]``, e.g. 4 KiB at ``H=1024``)
are extracted via :func:`sleek.models.weights.load_lm_head_rows`.
"""
from __future__ import annotations

import math
import os
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

import sleek
from .config import TransformerConfig, is_encoder_config_dir
from .hf import _compile_rust_tokenizer
from .weights import load_lm_head_rows

if TYPE_CHECKING:
    from .embedding import TextEmbeddingModel

DEFAULT_RERANK_INSTRUCTION: str = (
    "Given a web search query, retrieve relevant passages that answer the query"
)
DEFAULT_RERANK_SYSTEM_PROMPT: str = (
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    'Note that the answer can only be "yes" or "no".'
)
DEFAULT_RERANK_SUFFIX: str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

__all__ = [
    "CrossEncoderReranker",
    "DEFAULT_RERANK_INSTRUCTION",
    "DEFAULT_RERANK_SUFFIX",
    "DEFAULT_RERANK_SYSTEM_PROMPT",
    "format_rerank_body",
    "format_rerank_prefix",
]


def format_rerank_prefix(system_prompt: str = DEFAULT_RERANK_SYSTEM_PROMPT) -> str:
    """Format the ChatML system/user prompt prefix for causal yes/no cross-encoder reranking."""
    if not isinstance(system_prompt, str):
        raise TypeError(f"system_prompt must be a str, got {type(system_prompt).__name__}")
    return f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n"


def format_rerank_body(
    query: str,
    document: str,
    *,
    instruction: str | None = DEFAULT_RERANK_INSTRUCTION,
) -> str:
    """Format the ``<Instruct>`` / ``<Query>`` / ``<Document>`` prompt body for one pair."""
    if not isinstance(query, str):
        raise TypeError(f"query must be a str, got {type(query).__name__}")
    if not isinstance(document, str):
        raise TypeError(f"document must be a str, got {type(document).__name__}")
    if instruction is not None and not isinstance(instruction, str):
        raise TypeError(f"instruction must be a str or None, got {type(instruction).__name__}")
    eff_inst = DEFAULT_RERANK_INSTRUCTION if instruction is None else instruction
    return f"<Instruct>: {eff_inst}\n<Query>: {query}\n<Document>: {document}"


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    if not callable(getattr(tokenizer, "encode", None)) and callable(getattr(tokenizer, "compile", None)):
        tokenizer = _compile_rust_tokenizer(tokenizer)
    enc = tokenizer.encode(text, add_special_tokens=False)
    ids = enc.ids if hasattr(enc, "ids") else enc
    return [int(x) for x in ids]


def _validate_positive_int(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) <= 0:
        raise ValueError(f"{name} must be a positive int, got {val!r}")
    return int(val)


def _validate_token_id(token_id: int, *, vocab_size: int, label: str) -> int:
    if isinstance(token_id, bool) or not isinstance(token_id, (int, np.integer)):
        raise TypeError(f"{label}_id must be an int, got {type(token_id).__name__}")
    tid = int(token_id)
    if not (0 <= tid < vocab_size):
        raise ValueError(f"{label}_id {tid} out of range [0, {vocab_size})")
    return tid


def _resolve_token_id(
    tokenizer: Any,
    token: str,
    token_id: int | None,
    *,
    vocab_size: int,
    label: str,
) -> int:
    if token_id is not None:
        return _validate_token_id(token_id, vocab_size=vocab_size, label=label)
    if not isinstance(token, str) or not token:
        raise ValueError(f"{label} must be a non-empty str, got {token!r}")
    ids = _encode_no_special(tokenizer, token)
    if len(ids) != 1:
        raise ValueError(
            f"{label} {token!r} must encode to exactly 1 token ID (with add_special_tokens=False), "
            f"got {len(ids)} token(s): {ids!r}"
        )
    return _validate_token_id(ids[0], vocab_size=vocab_size, label=label)


def _stable_sigmoid(x: np.ndarray) -> np.ndarray:
    """Overflow-free elementwise ``1 / (1 + exp(-x))`` computed in float64 and returned as float32."""
    x64 = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x64, dtype=np.float64)
    pos = x64 >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-x64[pos]))
    exp_neg = np.exp(x64[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out.astype(np.float32)


def _materialize_pairs(pairs: Sequence[tuple[str, str]] | Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    if isinstance(pairs, (str, bytes)):
        raise TypeError("pairs must be a sequence of (query, document) string pairs, not str/bytes")
    out: list[tuple[str, str]] = []
    for idx, item in enumerate(pairs):
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 2:
            raise TypeError(
                f"pairs[{idx}] must be a 2-element (query, document) sequence of strings, got {item!r}"
            )
        q, d = item[0], item[1]
        if not isinstance(q, str) or not isinstance(d, str):
            raise TypeError(
                f"pairs[{idx}] elements must both be str, got ({type(q).__name__}, {type(d).__name__})"
            )
        out.append((q, d))
    return out


def _materialize_documents(documents: Sequence[str] | Iterable[str]) -> list[str]:
    if isinstance(documents, (str, bytes)):
        raise TypeError("documents must be a sequence of strings, not str/bytes")
    out: list[str] = []
    for idx, doc in enumerate(documents):
        if not isinstance(doc, str):
            raise TypeError(f"documents[{idx}] must be a str, got {type(doc).__name__}")
        out.append(doc)
    return out


class CrossEncoderReranker:
    """Zero-PyTorch causal cross-encoder reranker (``yes`` vs ``no`` logit scoring).

    Runs a causal decoder backbone via :class:`sleek.models.TextEmbeddingModel` with zero
    ``KVCache`` and zero full vocabulary projection, multiplying only the final post-norm hidden
    state against the extracted ``[2, H]`` ``[no_token_id, yes_token_id]`` rows of ``lm_head``.
    """

    def __init__(
        self,
        backbone: TextEmbeddingModel,
        head_rows: sleek.Tensor,
        *,
        yes_token_id: int,
        no_token_id: int,
        tokenizer: Any | None = None,
        system_prompt: str = DEFAULT_RERANK_SYSTEM_PROMPT,
        prefix_text: str | None = None,
        suffix_text: str = DEFAULT_RERANK_SUFFIX,
    ) -> None:
        if getattr(backbone, "is_encoder", False):
            raise ValueError(
                "CrossEncoderReranker requires a causal decoder backbone, got a bidirectional encoder"
            )
        cfg = backbone.config
        if not isinstance(cfg, TransformerConfig):
            raise TypeError(
                f"CrossEncoderReranker requires a TransformerConfig backbone, got {type(cfg).__name__}"
            )
        yes_id = _validate_token_id(yes_token_id, vocab_size=cfg.vocab_size, label="yes_token")
        no_id = _validate_token_id(no_token_id, vocab_size=cfg.vocab_size, label="no_token")
        if yes_id == no_id:
            raise ValueError(f"yes_token_id and no_token_id must be distinct, both are {yes_id}")

        if not isinstance(head_rows, sleek.Tensor):
            raise TypeError(f"head_rows must be a sleek.Tensor, got {type(head_rows).__name__}")
        expected_shape = (2, cfg.hidden_size)
        if tuple(head_rows.shape) != expected_shape:
            raise ValueError(
                f"head_rows shape {tuple(head_rows.shape)} != expected {expected_shape} ([no, yes] x hidden_size)"
            )
        if head_rows.dtype not in (sleek.bfloat16, sleek.float16, sleek.float32, sleek.float64):
            raise ValueError(
                f"head_rows dtype must be a floating-point type (bfloat16/float16/float32/float64), "
                f"got {sleek.ptx.dtype_name(head_rows)}"
            )

        tok = tokenizer if tokenizer is not None else getattr(backbone, "tokenizer", None)
        if tok is None:
            raise ValueError(
                "CrossEncoderReranker requires a tokenizer (load backbone with load_tokenizer=True "
                "or pass tokenizer=...)"
            )
        if not callable(getattr(tok, "encode", None)) and callable(getattr(tok, "compile", None)):
            tok = _compile_rust_tokenizer(tok)

        if prefix_text is None:
            pref = format_rerank_prefix(system_prompt)
        else:
            if not isinstance(prefix_text, str):
                raise TypeError(f"prefix_text must be a str or None, got {type(prefix_text).__name__}")
            pref = prefix_text
        if not isinstance(suffix_text, str):
            raise TypeError(f"suffix_text must be a str, got {type(suffix_text).__name__}")

        self._backbone: TextEmbeddingModel = backbone
        self._head_rows: sleek.Tensor = head_rows
        self._head_rows_f64: np.ndarray | None = (
            None
            if str(head_rows.device) == "meta"
            else np.ascontiguousarray(head_rows.cpu().numpy(dtype=np.float64), dtype=np.float64)
        )
        self._tokenizer: Any = tok
        self._yes_token_id: int = yes_id
        self._no_token_id: int = no_id
        self._system_prompt: str = system_prompt
        self._prefix_text: str = pref
        self._suffix_text: str = suffix_text
        self._prefix_ids: tuple[int, ...] = tuple(_encode_no_special(tok, pref))
        self._suffix_ids: tuple[int, ...] = tuple(_encode_no_special(tok, suffix_text))

        template_len = len(self._prefix_ids) + len(self._suffix_ids)
        if template_len > int(cfg.max_position_embeddings):
            raise ValueError(
                f"reranker prompt template length ({template_len} tokens) exceeds "
                f"model max_position_embeddings ({cfg.max_position_embeddings})"
            )
        ws = getattr(backbone, "workspace", None)
        ws_max_seq = getattr(ws, "max_seq", None)
        if ws_max_seq is not None and template_len > int(ws_max_seq):
            raise ValueError(
                f"reranker prompt template length ({template_len} tokens) exceeds "
                f"workspace max_seq ({int(ws_max_seq)})"
            )
        ws_max_tokens = getattr(ws, "max_tokens", None)
        if ws_max_tokens is not None and template_len > int(ws_max_tokens):
            raise ValueError(
                f"reranker prompt template length ({template_len} tokens) exceeds "
                f"workspace max_tokens ({int(ws_max_tokens)})"
            )

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_dir: str | os.PathLike[str],
        *,
        device: str = "cuda",
        local_files_only: bool = False,
        cache_dir: str | os.PathLike[str] | None = None,
        max_tokens: int = 2048,
        max_seq: int | None = None,
        max_batch: int = 64,
        graph_buckets: Sequence[int] = (8, 16, 32, 64, 128, 256),
        use_graph: bool = True,
        yes_token: str = "yes",
        no_token: str = "no",
        yes_token_id: int | None = None,
        no_token_id: int | None = None,
        system_prompt: str = DEFAULT_RERANK_SYSTEM_PROMPT,
    ) -> CrossEncoderReranker:
        """Load a causal reranker checkpoint with zero ``KVCache`` and only a ``[2, H]`` head slice."""
        if is_encoder_config_dir(model_id_or_dir):
            raise ValueError(
                f"CrossEncoderReranker requires a causal decoder backbone, but {os.fspath(model_id_or_dir)!r} "
                "is a bidirectional encoder checkpoint"
            )
        from .embedding import TextEmbeddingModel

        backbone = TextEmbeddingModel.from_pretrained(
            model_id_or_dir,
            device=device,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
            load_tokenizer=True,
            max_tokens=max_tokens,
            max_seq=max_seq,
            max_batch=max_batch,
            graph_buckets=graph_buckets,
            use_graph=use_graph,
        )
        if backbone.is_encoder:
            raise ValueError(
                f"CrossEncoderReranker requires a causal decoder backbone, but {os.fspath(model_id_or_dir)!r} "
                "loaded as a bidirectional encoder"
            )
        tok = backbone.tokenizer
        if tok is None:
            raise ValueError("CrossEncoderReranker requires a tokenizer on the loaded backbone")

        cfg = backbone.config
        if not isinstance(cfg, TransformerConfig):
            raise TypeError(
                f"CrossEncoderReranker requires a TransformerConfig backbone, got {type(cfg).__name__}"
            )
        no_id = _resolve_token_id(tok, no_token, no_token_id, vocab_size=cfg.vocab_size, label="no_token")
        yes_id = _resolve_token_id(tok, yes_token, yes_token_id, vocab_size=cfg.vocab_size, label="yes_token")
        if yes_id == no_id:
            raise ValueError(f"yes_token_id and no_token_id must be distinct, both resolved to {yes_id}")

        head_rows = load_lm_head_rows(
            backbone.model_dir,
            cfg,
            [no_id, yes_id],
            device=device,
            embed_tokens=backbone.weights.embed_tokens,
        )
        return cls(
            backbone,
            head_rows,
            yes_token_id=yes_id,
            no_token_id=no_id,
            tokenizer=tok,
            system_prompt=system_prompt,
        )

    @property
    def backbone(self) -> TextEmbeddingModel:
        return self._backbone

    @property
    def config(self) -> TransformerConfig:
        return self._backbone.config  # type: ignore[return-value]

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    @property
    def yes_token_id(self) -> int:
        return self._yes_token_id

    @property
    def no_token_id(self) -> int:
        return self._no_token_id

    @property
    def head_rows(self) -> sleek.Tensor:
        """Extracted ``BF16[2, hidden_size]`` rows ordered ``[no_token_id, yes_token_id]``."""
        return self._head_rows

    @property
    def device(self) -> Any:
        return self._backbone.device

    @property
    def model_dir(self) -> Any:
        return self._backbone.model_dir

    @property
    def prefix_token_ids(self) -> tuple[int, ...]:
        return self._prefix_ids

    @property
    def suffix_token_ids(self) -> tuple[int, ...]:
        return self._suffix_ids

    @property
    def vram_bytes(self) -> int:
        base = int(self._backbone.vram_bytes)
        if self._head_rows.is_cuda or str(self._head_rows.device) == "meta":
            base += int(self._head_rows.numel() * self._head_rows.element_size())
        return base

    def __repr__(self) -> str:
        cfg = self.config
        return (
            f"CrossEncoderReranker(model_type={cfg.model_type!r}, hidden_size={cfg.hidden_size}, "
            f"yes_token_id={self._yes_token_id}, no_token_id={self._no_token_id}, "
            f"device={self.device!r})"
        )

    def _effective_max_length(self, max_length: int) -> tuple[int, int]:
        req = _validate_positive_int(max_length, "max_length")
        cfg = self.config
        template_len = len(self._prefix_ids) + len(self._suffix_ids)
        if template_len > int(cfg.max_position_embeddings):
            raise ValueError(
                f"reranker prompt template length ({template_len} tokens) exceeds "
                f"model max_position_embeddings ({cfg.max_position_embeddings})"
            )
        eff = min(req, int(cfg.max_position_embeddings))
        ws = getattr(self._backbone, "workspace", None)
        ws_max_seq = getattr(ws, "max_seq", None)
        if ws_max_seq is not None:
            ws_max_seq_i = int(ws_max_seq)
            if template_len > ws_max_seq_i:
                raise ValueError(
                    f"reranker prompt template length ({template_len} tokens) exceeds "
                    f"workspace max_seq ({ws_max_seq_i})"
                )
            eff = min(eff, ws_max_seq_i)
        ws_max_tokens = getattr(ws, "max_tokens", None)
        if ws_max_tokens is not None:
            ws_max_tokens_i = int(ws_max_tokens)
            if template_len > ws_max_tokens_i:
                raise ValueError(
                    f"reranker prompt template length ({template_len} tokens) exceeds "
                    f"workspace max_tokens ({ws_max_tokens_i})"
                )
            eff = min(eff, ws_max_tokens_i)
        return eff, max(eff, template_len)

    def format_pair(
        self,
        query: str,
        document: str,
        *,
        instruction: str | None = DEFAULT_RERANK_INSTRUCTION,
    ) -> str:
        """Render the complete prompt text (prefix + body + suffix) for one ``(query, document)`` pair."""
        return self._prefix_text + format_rerank_body(query, document, instruction=instruction) + self._suffix_text

    def tokenize_pair(
        self,
        query: str,
        document: str,
        *,
        instruction: str | None = DEFAULT_RERANK_INSTRUCTION,
        max_length: int = 8192,
    ) -> list[int]:
        """Tokenize one ``(query, document)`` pair, truncating only the body so prefix and suffix stay intact."""
        eff_max_len, _ = self._effective_max_length(max_length)
        body_text = format_rerank_body(query, document, instruction=instruction)
        body_ids = _encode_no_special(self._tokenizer, body_text)
        body_budget = max(0, eff_max_len - len(self._prefix_ids) - len(self._suffix_ids))
        return list(self._prefix_ids) + body_ids[:body_budget] + list(self._suffix_ids)

    def score_pairs(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        instruction: str | None = DEFAULT_RERANK_INSTRUCTION,
        max_length: int = 8192,
        batch_size: int = 32,
        return_logits: bool = False,
        use_graph: bool | None = None,
        stream: Any = None,
    ) -> np.ndarray:
        """Score ``(query, document)`` pairs, returning ``float32[B]`` probabilities (or ``yes - no`` logits)."""
        eff_max_len, encode_max_len = self._effective_max_length(max_length)
        bs = _validate_positive_int(batch_size, "batch_size")
        if instruction is not None and not isinstance(instruction, str):
            raise TypeError(f"instruction must be a str or None, got {type(instruction).__name__}")
        pair_list = _materialize_pairs(pairs)
        if not pair_list:
            return np.empty((0,), dtype=np.float32)

        if self._head_rows_f64 is None:
            raise RuntimeError("cannot run CrossEncoderReranker.score_pairs on a meta-device model")

        prefix = list(self._prefix_ids)
        suffix = list(self._suffix_ids)
        body_budget = max(0, eff_max_len - len(prefix) - len(suffix))
        enc_tok = self._tokenizer
        if not callable(getattr(enc_tok, "encode", None)) and callable(getattr(enc_tok, "compile", None)):
            enc_tok = _compile_rust_tokenizer(enc_tok)
        token_id_seqs: list[list[int]] = []
        for query, document in pair_list:
            body_text = format_rerank_body(query, document, instruction=instruction)
            body_ids = _encode_no_special(enc_tok, body_text)
            token_id_seqs.append(prefix + body_ids[:body_budget] + suffix)

        hidden = self._backbone.encode(
            token_id_seqs,
            pooling="last_token",
            normalize=False,
            dtype="float32",
            return_device=False,
            batch_size=bs,
            max_length=encode_max_len,
            add_eos=False,
            use_graph=use_graph,
            stream=stream,
        )
        hidden_arr = np.asarray(hidden, dtype=np.float64)
        expected_shape = (len(pair_list), self.config.hidden_size)
        if hidden_arr.shape != expected_shape:
            raise RuntimeError(
                f"backbone.encode returned shape {hidden_arr.shape}, expected {expected_shape}"
            )

        logits_2 = hidden_arr @ self._head_rows_f64.T  # [B, 2]: col 0 = no, col 1 = yes
        logit_diff = logits_2[:, 1] - logits_2[:, 0]
        if return_logits:
            return np.ascontiguousarray(logit_diff, dtype=np.float32)
        return np.ascontiguousarray(_stable_sigmoid(logit_diff), dtype=np.float32)

    def score(
        self,
        query: str,
        documents: Sequence[str],
        *,
        instruction: str | None = DEFAULT_RERANK_INSTRUCTION,
        max_length: int = 8192,
        batch_size: int = 32,
        return_logits: bool = False,
        use_graph: bool | None = None,
        stream: Any = None,
    ) -> np.ndarray:
        """Score a single ``query`` against each document in ``documents``, returning ``float32[N]``."""
        if not isinstance(query, str):
            raise TypeError(f"query must be a str, got {type(query).__name__}")
        doc_list = _materialize_documents(documents)
        return self.score_pairs(
            [(query, doc) for doc in doc_list],
            instruction=instruction,
            max_length=max_length,
            batch_size=batch_size,
            return_logits=return_logits,
            use_graph=use_graph,
            stream=stream,
        )

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_k: int | None = None,
        instruction: str | None = DEFAULT_RERANK_INSTRUCTION,
        max_length: int = 8192,
        batch_size: int = 32,
        return_logits: bool = False,
        use_graph: bool | None = None,
        stream: Any = None,
    ) -> list[tuple[int, float]]:
        """Rank ``documents`` by relevance to ``query``, returning ``[(doc_index, score), ...]`` descending."""
        if top_k is not None:
            if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or int(top_k) < 0:
                raise ValueError(f"top_k must be a non-negative int or None, got {top_k!r}")
            top_k = int(top_k)
        if not isinstance(query, str):
            raise TypeError(f"query must be a str, got {type(query).__name__}")
        self._effective_max_length(max_length)
        _validate_positive_int(batch_size, "batch_size")
        if instruction is not None and not isinstance(instruction, str):
            raise TypeError(f"instruction must be a str or None, got {type(instruction).__name__}")
        doc_list = _materialize_documents(documents)
        if not doc_list or top_k == 0:
            return []

        scores = self.score(
            query,
            doc_list,
            instruction=instruction,
            max_length=max_length,
            batch_size=batch_size,
            return_logits=return_logits,
            use_graph=use_graph,
            stream=stream,
        )
        ranked = sorted(
            ((idx, float(sc)) for idx, sc in enumerate(scores.tolist())),
            key=lambda item: (math.isnan(item[1]), -item[1] if not math.isnan(item[1]) else 0.0, item[0]),
        )
        if top_k is not None:
            return ranked[:top_k]
        return ranked
