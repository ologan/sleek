# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch, stdlib-only OpenAI-compatible HTTP/SSE serving server for ``ContinuousBatchEngine``.

Provides:
  - ``SimpleJsonTokenizer`` & ``load_serving_tokenizer``: pure-stdlib Hugging Face ``tokenizer.json``
    ByteLevel/Metaspace BPE fallback when the Rust ``tokenizers`` extra is not installed.
  - ``ServerConfig`` & ``SleekServingServer``: ``ThreadingHTTPServer`` frontend backed by a single
    dedicated background GPU scheduler thread that exclusively owns ``engine.add_request(...)``,
    ``engine.step()``, ``engine.stats()``, and optional ``engine.close()``.
  - OpenAI-compatible endpoints: ``GET /health``, ``GET /v1/models``, ``GET /metrics`` (Prometheus
    text or ``?format=json``), ``POST /v1/completions``, and ``POST /v1/chat/completions`` with
    UTF-8-safe incremental SSE streaming, exact stop-sequence holdback, client-disconnect
    cancellation, and optional constant-time Bearer API-key authentication.
  - ``create_server_from_pretrained``: one-call loader wiring ``CausalLM``, tokenizer, optional
    W4A16 quantisation (``bf16`` / ``nvfp4`` / ``nf4``), and optional ``--dual-die`` Green Context
    partitioning into a ready ``SleekServingServer``.
"""
from __future__ import annotations

from sleek import cuda as sleek_cuda  # noqa: F401

from ._server import (
    _BYTE_TO_UNI as _BYTE_TO_UNI,
    _DIGIT_SPLIT_RE as _DIGIT_SPLIT_RE,
    _GPT2_PRETOK_RE as _GPT2_PRETOK_RE,
    _HEX_BYTES as _HEX_BYTES,
    _MAX_STOP_SEQUENCES as _MAX_STOP_SEQUENCES,
    _MAX_U32 as _MAX_U32,
    _UNI_TO_BYTE as _UNI_TO_BYTE,
    ServerConfig as ServerConfig,
    SimpleJsonTokenizer as SimpleJsonTokenizer,
    SleekServingServer as SleekServingServer,
    TokenizerProtocol as TokenizerProtocol,
    _build_gpt2_byte_tables as _build_gpt2_byte_tables,
    _configure_dual_die_contexts as _configure_dual_die_contexts,
    _extract_post_processor_specials as _extract_post_processor_specials,
    _extract_special_str as _extract_special_str,
    _flatten_decoders as _flatten_decoders,
    _flatten_post_processors as _flatten_post_processors,
    _flatten_pretokenizers as _flatten_pretokenizers,
    _HttpRequestError as _HttpRequestError,
    _IncrementalTextDecoder as _IncrementalTextDecoder,
    _is_strict_int as _is_strict_int,
    _is_strict_number as _is_strict_number,
    _normalize_chat_messages as _normalize_chat_messages,
    _normalize_chat_template_value as _normalize_chat_template_value,
    _PendingSubmission as _PendingSubmission,
    _safe_finite_float as _safe_finite_float,
    _SleekHTTPServer as _SleekHTTPServer,
    _SleekRequestHandler as _SleekRequestHandler,
    _StatsRequest as _StatsRequest,
    _tok_apply_chat_template as _tok_apply_chat_template,
    _tok_decode as _tok_decode,
    _tok_encode as _tok_encode,
    _TokenEvent as _TokenEvent,
    _validate_generation_params as _validate_generation_params,
    _validate_utf8_text as _validate_utf8_text,
    create_server_from_pretrained as create_server_from_pretrained,
    load_serving_tokenizer as load_serving_tokenizer,
)
from ._serving import ContinuousBatchEngine as ContinuousBatchEngine
from .hf import Tokenizer as Tokenizer, resolve_hf_model as resolve_hf_model
from .transformer import CausalLM as CausalLM

__all__ = [
    "ServerConfig",
    "SimpleJsonTokenizer",
    "SleekServingServer",
    "TokenizerProtocol",
    "create_server_from_pretrained",
    "load_serving_tokenizer",
]
