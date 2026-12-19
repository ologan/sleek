# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``sleek.models``: Minimalistic, torch-free, data-flow models built on ``sleek.arena``, ``sleek.io``,
and ``sleek.dsl`` kernels (reusing Rust Hugging Face ``tokenizers`` without ``transformers`` or ``torch``)."""
from __future__ import annotations

import os

from . import attention, layers, training
from .config import TransformerConfig
from .transformer import InferenceWorkspace, LlamaModel, build_rope_cos_sin
from .weights import LayerWeights, Weights

__all__ = [
    "InferenceWorkspace",
    "LayerWeights",
    "LlamaModel",
    "TransformerConfig",
    "Weights",
    "attention",
    "build_rope_cos_sin",
    "layers",
    "load_tokenizer",
    "training",
]


def load_tokenizer(path: str | os.PathLike[str]):
    """Load a Hugging Face ``tokenizer.json`` via the Rust ``tokenizers`` crate (zero torch / transformers)."""
    from tokenizers import Tokenizer
    p = os.fspath(path)
    if os.path.isdir(p):
        p = os.path.join(p, "tokenizer.json")
    return Tokenizer.from_file(p)
