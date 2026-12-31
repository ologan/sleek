# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified serving & OpenAI-compatible SSE server package (``sleek.models.serve``)."""
from __future__ import annotations

from ..hf import Tokenizer as Tokenizer, resolve_hf_model as resolve_hf_model
from ..tp import SimulatedTPTeam, TPGroup
from ..transformer import CausalLM as CausalLM
from ._engine import ContinuousBatchEngine
from ._sampler import (
    GpuSampler,
    argmax_batch,
    argmax_scratch_blocks,
    argmax_step,
    pos_add_i32,
)
from ._sampling_state import (
    GpuSamplingConfig,
    GpuSamplingState,
    SamplingSlotSnapshot,
    SlotStateProtocol,
    compute_inv_temperature_f32,
    derive_request_seed,
    lowbias32_u32,
    sample_top_k_p_step_cpu,
    validate_sampling_params,
)
from ._speculative import (
    SERVING_AOT_TARGETS,
    list_serving_aot_specs,
    precompile_serving_kernels,
    spec_prepare_verify,
)
from ._workspace import (
    _PWS_GEN,
    PagedWorkspace,
    RequestState,
    _QuantLayer,
    _QuantLinear,
)
from .engine import (
    SleekServingServer,
    _configure_dual_die_contexts,
    create_server_from_pretrained,
)
from .http import (
    _HEX_BYTES,
    _MAX_STOP_SEQUENCES,
    _MAX_U32,
    ServerConfig,
    _EmbeddingSubmission,
    _HttpRequestError,
    _PendingSubmission,
    _SleekHTTPServer,
    _SleekRequestHandler,
    _StatsRequest,
    _TokenEvent,
    _is_strict_int,
    _is_strict_number,
    _normalize_chat_messages,
    _safe_finite_float,
    _validate_generation_params,
    _validate_utf8_text,
)
from .tokenizer import (
    _BYTE_TO_UNI,
    _DIGIT_SPLIT_RE,
    _GPT2_PRETOK_RE,
    _UNI_TO_BYTE,
    SimpleJsonTokenizer,
    TokenizerProtocol,
    _IncrementalTextDecoder,
    _build_gpt2_byte_tables,
    _extract_post_processor_specials,
    _extract_special_str,
    _flatten_decoders,
    _flatten_post_processors,
    _flatten_pretokenizers,
    _normalize_chat_template_value,
    _tok_apply_chat_template,
    _tok_decode,
    _tok_encode,
    load_serving_tokenizer,
)

__all__ = [
    "CausalLM",
    "ContinuousBatchEngine",
    "GpuSampler",
    "GpuSamplingConfig",
    "GpuSamplingState",
    "PagedWorkspace",
    "RequestState",
    "SERVING_AOT_TARGETS",
    "SamplingSlotSnapshot",
    "ServerConfig",
    "SimpleJsonTokenizer",
    "SimulatedTPTeam",
    "SleekServingServer",
    "SlotStateProtocol",
    "TPGroup",
    "Tokenizer",
    "TokenizerProtocol",
    "argmax_batch",
    "argmax_scratch_blocks",
    "argmax_step",
    "compute_inv_temperature_f32",
    "create_server_from_pretrained",
    "derive_request_seed",
    "list_serving_aot_specs",
    "load_serving_tokenizer",
    "lowbias32_u32",
    "pos_add_i32",
    "precompile_serving_kernels",
    "resolve_hf_model",
    "sample_top_k_p_step_cpu",
    "spec_prepare_verify",
    "validate_sampling_params",
]
