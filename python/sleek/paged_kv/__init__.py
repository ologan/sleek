# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell Paged-KV Decode/Prefill kernels, ``BlockAllocator``, and ``PagedKVCache`` (pure PTX 8.8, 0 B spills).

Provides:
  - ``BlockAllocator``: physical block free pool with content-hashed, reference-counted prefix-block
    caching and copy-on-write sharing (``allocate``, ``free``, ``acquire_prefix``, ``cache_prefix_blocks``,
    ``release``, ``stats``, ``explain``).
  - ``PagedKVCache``: pre-allocated paged KV block pool ``[num_blocks, block_size, Hkv, D]`` with
    optional CUDA 13.5 ``locality_domain`` co-location and zero-spill PTX kernels.
  - ``rope_and_write_paged_kv(q, k, v, cos_sin, positions, k_cache, v_cache, slot_mapping)``: fused
    pure-PTX RoPE rotation of Q/K + paged K/V cache scatter in a single kernel launch (CUDAGraph-safe).
  - ``paged_kv_prefill(q, k_cache, v_cache, page_table, q_lens, kv_lens, ...)``: chunked causal
    paged-KV prefill supporting prefix-cache hits (``kv_len > q_len``), GQA/MQA/MHA, and softcap.
  - ``paged_kv_decode(q, k_cache, v_cache, page_table=..., kv_lens=..., ...)``: 8-warp-per-head
    online-softmax Blackwell PTX 8.8 decode attention supporting ``D in {64, 128}``,
    ``block_size in {16, 32, 64}``, GQA/MQA/MHA, optional logit ``softcap``, arbitrary per-sequence
    ``kv_lens[B]``, empty-row finite ``0.0`` guard, 100% bit-exact determinism, and zero-recompilation
    ``CUDAGraph`` replay as ``kv_lens`` grows in-place on GPU.
"""
from __future__ import annotations

from ._allocator import _BLOCK_SHIFT as _BLOCK_SHIFT, BlockAllocator
from ._cache import PagedKVCache, plan_kv_layer_vram, resolve_kv_layer
from ._kernels import (
    _alloc_like as _alloc_like,
    _check_cuda_tensor as _check_cuda_tensor,
    _dtype_str as _dtype_str,
    _get_decode_kernel as _get_decode_kernel,
    _get_prefill_kernel as _get_prefill_kernel,
    _get_rope_write_kernel as _get_rope_write_kernel,
    _get_write_kernel as _get_write_kernel,
    paged_kv_decode,
    paged_kv_prefill,
    rope_and_write_paged_kv,
)
from ._ptx_decode import paged_kv_decode_ptx
from ._ptx_prefill import paged_kv_prefill_ptx
from ._ptx_write import (
    _LN2_HEX as _LN2_HEX,
    _LOG2E_HEX as _LOG2E_HEX,
    _NEG_INF_HEX as _NEG_INF_HEX,
    _TWO_LOG2E_HEX as _TWO_LOG2E_HEX,
    paged_kv_write_ptx,
    rope_and_write_paged_kv_ptx,
)

__all__ = [
    "BlockAllocator",
    "PagedKVCache",
    "paged_kv_decode",
    "paged_kv_decode_ptx",
    "paged_kv_prefill",
    "paged_kv_prefill_ptx",
    "paged_kv_write_ptx",
    "plan_kv_layer_vram",
    "resolve_kv_layer",
    "rope_and_write_paged_kv",
    "rope_and_write_paged_kv_ptx",
]
