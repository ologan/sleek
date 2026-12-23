# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Public facade for FlexAttention-style CSR ``BlockMask`` (``sleek.dsl.block_mask``).

Standard-library only at import time (NumPy and CUDA/PTX helpers are loaded lazily inside
constructors and GPU launchers).

Note on negative ``doc_id < 0`` padded slots:
  - GPU-side :func:`build_document_block_mask_gpu` and its CPU reference
    :func:`document_block_mask_state_numpy` treat ``doc_id < 0`` as unconditionally masked
    (inactive/padded positions never attend or receive attention, so all-padded tiles become
    ``0=EMPTY``).
  - Existing CPU :func:`document_block_mask` / :func:`create_block_mask` evaluates
    ``doc_id[q] == doc_id[k]`` directly (matching GPU bit-for-bit for all ``doc_id >= 0``).
"""
from __future__ import annotations

from ._device.block_mask_gpu import (
    GpuDocumentBlockMask,
    allocate_document_block_mask_gpu,
    build_document_block_mask_gpu,
)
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
from ._oracle.block_mask_gpu import (
    DOC_BLOCK_MASK_PTX_ENTRIES,
    document_block_mask_csr_numpy,
    document_block_mask_state_numpy,
    emit_doc_block_csr_bwd_pack_ptx,
    emit_doc_block_csr_bwd_rank_ptx,
    emit_doc_block_csr_fwd_ptx,
    emit_doc_block_state_ptx,
)

__all__ = [
    "DOC_BLOCK_MASK_PTX_ENTRIES",
    "FULL_BLOCK_BIT_U32",
    "GpuDocumentBlockMask",
    "INDEX_MASK_I32",
    "BlockMask",
    "allocate_document_block_mask_gpu",
    "build_document_block_mask_gpu",
    "causal_block_mask",
    "create_block_mask",
    "document_block_mask",
    "document_block_mask_csr_numpy",
    "document_block_mask_state_numpy",
    "emit_doc_block_csr_bwd_pack_ptx",
    "emit_doc_block_csr_bwd_rank_ptx",
    "emit_doc_block_csr_fwd_ptx",
    "emit_doc_block_state_ptx",
    "prefix_lm_block_mask",
    "sliding_window_block_mask",
    "strided_block_mask",
]
