# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Optional PyTorch integration package for Sleek (``import sleek.torch``).

Core Sleek has zero PyTorch dependency; this package is loaded only when explicitly imported.
Provides:
  - ``sleek.torch.attention(q, k, v, ...)`` & ``PagedKVCache``: unified 4-D ``(B, H, T, D)`` /
    3-D ``(T, H, D)`` Blackwell attention (``sm_120a``/``sm_121a`` and ``sm_100f``/``sm_103f``
    forward & deterministic backward, FlexAttention-style ``BlockMask`` / ``score_mod`` /
    ``mask_mod``, ``doc_id``, ``key_mask``, ``head_bias``, zero-copy ``score_bias`` + fused
    FP32 ``dBias``, and Paged-KV decode via ``page_table`` / ``kv_lens``), registered via
    ``torch.library.custom_op`` for ``loss.backward()`` and ``torch.compile(fullgraph=True)``.
  - Fused Blackwell drop-in ops (``rms_norm``, ``add_rms_norm``, ``swiglu``, ``cross_entropy``,
    ``linear_cross_entropy``): cached-stat / chunked forward & single-pass backward, zero graph breaks.
  - ``CUDAGraph``-capturable Blackwell optimizer (``AdamW``): masterless BF16-SR / FP32-master
    with pure-PTX GPU ``tick_u32`` (zero host syncs), global L2 grad-norm clipping, and automatic
    hardware ``cvt.rs.bf16x2.f32`` on datacenter Blackwell (B200/B300).
  - ``sleek.torch.wrap_kernel(...)``: wrap any ``@sleek.dsl.kernel`` or ``CompiledKernel`` as a
    differentiable ``torch.library.custom_op`` in one line.
  - All 4 equivariance ops (``spherical_harmonics``, ``segmented_tensor_product``,
    ``triangle_multiplicative_update``, ``attention_pair_bias``) registered as fullgraph
    ``torch.library.custom_op``s.
  - ``BlockMask`` / ``create_block_mask`` / ``causal_block_mask`` / ``sliding_window_block_mask`` /
    ``prefix_lm_block_mask`` / ``document_block_mask`` / ``strided_block_mask`` re-exports.
"""
from __future__ import annotations

from ._attention import (
    BlockMask,
    PagedKVCache,
    attention,
    causal_block_mask,
    create_block_mask,
    document_block_mask,
    prefix_lm_block_mask,
    sliding_window_block_mask,
    strided_block_mask,
)
from ._common import from_sleek_tensor, to_sleek_tensor
from ._equivariance import (
    attention_pair_bias,
    segmented_tensor_product,
    spherical_harmonics,
    triangle_multiplicative_update,
)
from ._fused import (
    add_rms_norm,
    cross_entropy,
    linear_cross_entropy,
    rms_norm,
    swiglu,
)
from ._optim import AdamW
from ._wrap import wrap_kernel

__all__ = [
    "attention",
    "PagedKVCache",
    "rms_norm",
    "add_rms_norm",
    "swiglu",
    "cross_entropy",
    "linear_cross_entropy",
    "AdamW",
    "spherical_harmonics",
    "segmented_tensor_product",
    "triangle_multiplicative_update",
    "attention_pair_bias",
    "wrap_kernel",
    "to_sleek_tensor",
    "from_sleek_tensor",
    "BlockMask",
    "create_block_mask",
    "causal_block_mask",
    "sliding_window_block_mask",
    "prefix_lm_block_mask",
    "document_block_mask",
    "strided_block_mask",
]
