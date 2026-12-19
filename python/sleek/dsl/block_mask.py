# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Public facade for FlexAttention-style CSR ``BlockMask`` (``sleek.dsl.block_mask``)."""
from __future__ import annotations

from ._oracle.block_mask import (
    FULL_BLOCK_BIT_U32,
    INDEX_MASK_I32,
    BlockMask,
    causal_block_mask,
    create_block_mask,
    document_block_mask,
    prefix_lm_block_mask,
    sliding_window_block_mask,
    strided_block_mask,
)

__all__ = [
    "FULL_BLOCK_BIT_U32",
    "INDEX_MASK_I32",
    "BlockMask",
    "causal_block_mask",
    "create_block_mask",
    "document_block_mask",
    "prefix_lm_block_mask",
    "sliding_window_block_mask",
    "strided_block_mask",
]
