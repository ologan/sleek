# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``sleek.models``: Minimalistic, torch-free, data-flow models built on ``sleek.arena``, ``sleek.io``,
and ``sleek.dsl`` kernels (reusing Rust Hugging Face ``tokenizers`` without ``transformers`` or ``torch``)."""
from __future__ import annotations

import os

from . import attention, hf, layers, training
from .config import TransformerConfig
from .hf import GenerationConfig, Tokenizer, resolve_hf_model, sample_next_token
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
    "GenerationConfig",
    "InferenceWorkspace",
    "LayerWeights",
    "LlamaModel",
    "Tokenizer",
    "TransformerConfig",
    "Weights",
    "attention",
    "build_nope_cos_sin",
    "build_rope_cos_sin",
    "compute_rope_inv_freq",
    "hf",
    "layers",
    "load_tokenizer",
    "resolve_hf_model",
    "sample_next_token",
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
