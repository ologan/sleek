# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``sleek.models``: Minimalistic, torch-free, data-flow models built on ``sleek.arena``, ``sleek.io``,
and ``sleek.dsl`` kernels (reusing Rust Hugging Face ``tokenizers`` without ``transformers`` or ``torch``)."""
from __future__ import annotations

import importlib
import os
from typing import Any

from . import attention, hf, layers, serve, tp, training
from .config import SUPPORTED_ENCODER_MODEL_TYPES, EncoderConfig, TransformerConfig
from .hf import GenerationConfig, Tokenizer, resolve_hf_model, sample_next_token
from .serve import (
    ContinuousBatchEngine,
    GpuSampler,
    PagedWorkspace,
    RequestState,
    ServerConfig,
    SimpleJsonTokenizer,
    SleekServingServer,
    TokenizerProtocol,
    create_server_from_pretrained,
    load_serving_tokenizer,
)
from .tp import SimulatedTPTeam, TPGroup
from .transformer import (
    CausalLM,
    InferenceWorkspace,
    LlamaModel,
    build_nope_cos_sin,
    build_rope_cos_sin,
    compute_rope_inv_freq,
)
from .weights import LayerWeights, Weights, load_lm_head_rows

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "BidirectionalEncoder": (".encoder", "BidirectionalEncoder"),
    "CrossEncoderReranker": (".reranker", "CrossEncoderReranker"),
    "EmbeddingWorkspace": (".embedding", "EmbeddingWorkspace"),
    "EncoderLayerWeights": (".encoder", "EncoderLayerWeights"),
    "EncoderWeights": (".encoder", "EncoderWeights"),
    "EncoderWorkspace": (".encoder", "EncoderWorkspace"),
    "TextEmbeddingModel": (".embedding", "TextEmbeddingModel"),
    "embedding": (".embedding", None),
    "encoder": (".encoder", None),
    "reranker": (".reranker", None),
}

__all__ = [
    "BidirectionalEncoder",
    "CausalLM",
    "ContinuousBatchEngine",
    "CrossEncoderReranker",
    "EmbeddingWorkspace",
    "EncoderConfig",
    "EncoderLayerWeights",
    "EncoderWeights",
    "EncoderWorkspace",
    "GenerationConfig",
    "GpuSampler",
    "InferenceWorkspace",
    "LayerWeights",
    "LlamaModel",
    "PagedWorkspace",
    "RequestState",
    "SUPPORTED_ENCODER_MODEL_TYPES",
    "ServerConfig",
    "SimpleJsonTokenizer",
    "SimulatedTPTeam",
    "SleekServingServer",
    "TPGroup",
    "TextEmbeddingModel",
    "Tokenizer",
    "TokenizerProtocol",
    "TransformerConfig",
    "Weights",
    "attention",
    "build_nope_cos_sin",
    "build_rope_cos_sin",
    "compute_rope_inv_freq",
    "create_server_from_pretrained",
    "embedding",
    "encoder",
    "hf",
    "layers",
    "load_lm_head_rows",
    "load_serving_tokenizer",
    "load_tokenizer",
    "reranker",
    "resolve_hf_model",
    "sample_next_token",
    "serve",
    "tp",
    "training",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name, __name__)
    val = mod if attr_name is None else getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


def load_tokenizer(path: str | os.PathLike[str]):
    """Load a Hugging Face ``tokenizer.json`` via the Rust ``tokenizers`` crate (zero torch / transformers).

    Returns an executable Rust tokenizer on both ``tokenizers`` 0.x (``Tokenizer``) and 1.0+
    (``CompiledTokenizer`` via ``.compile()``).
    """
    from tokenizers import Tokenizer as _RustTokenizer

    resolved = resolve_hf_model(path, local_files_only=True) if not os.path.exists(os.fspath(path)) else path
    p = os.fspath(resolved)
    if os.path.isdir(p):
        p = os.path.join(p, "tokenizer.json")
    return hf._compile_rust_tokenizer(_RustTokenizer.from_file(p))
