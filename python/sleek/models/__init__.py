# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``sleek.models``: Minimalistic, torch-free, data-flow models built on ``sleek.arena``, ``sleek.io``,
and ``sleek.dsl`` kernels (reusing Rust Hugging Face ``tokenizers`` without ``transformers`` or ``torch``)."""
from __future__ import annotations

import os

from . import attention, hf, layers, server, serving, tp, training
from .config import TransformerConfig
from .hf import GenerationConfig, Tokenizer, resolve_hf_model, sample_next_token
from .server import (
    ServerConfig,
    SimpleJsonTokenizer,
    SleekServingServer,
    TokenizerProtocol,
    create_server_from_pretrained,
    load_serving_tokenizer,
)
from .serving import ContinuousBatchEngine, GpuSampler, PagedWorkspace, RequestState
from .tp import SimulatedTPTeam, TPGroup
from .transformer import (
    CausalLM,
    InferenceWorkspace,
    LlamaModel,
    build_nope_cos_sin,
    build_rope_cos_sin,
    compute_rope_inv_freq,
)
from .weights import LayerWeights, Weights

__all__ = [
    "CausalLM",
    "ContinuousBatchEngine",
    "GenerationConfig",
    "GpuSampler",
    "InferenceWorkspace",
    "LayerWeights",
    "LlamaModel",
    "PagedWorkspace",
    "RequestState",
    "ServerConfig",
    "SimpleJsonTokenizer",
    "SimulatedTPTeam",
    "SleekServingServer",
    "TPGroup",
    "Tokenizer",
    "TokenizerProtocol",
    "TransformerConfig",
    "Weights",
    "attention",
    "build_nope_cos_sin",
    "build_rope_cos_sin",
    "compute_rope_inv_freq",
    "create_server_from_pretrained",
    "hf",
    "layers",
    "load_serving_tokenizer",
    "load_tokenizer",
    "resolve_hf_model",
    "sample_next_token",
    "server",
    "serving",
    "tp",
    "training",
]


def load_tokenizer(path: str | os.PathLike[str]):
    """Load a Hugging Face ``tokenizer.json`` via the Rust ``tokenizers`` crate (zero torch / transformers)."""
    from tokenizers import Tokenizer as _RustTokenizer

    resolved = resolve_hf_model(path, local_files_only=True) if not os.path.exists(os.fspath(path)) else path
    p = os.fspath(resolved)
    if os.path.isdir(p):
        p = os.path.join(p, "tokenizer.json")
    return _RustTokenizer.from_file(p)
