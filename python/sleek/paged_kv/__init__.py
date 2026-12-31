# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell Paged-KV Decode/Prefill kernels, ``BlockAllocator``, and ``PagedKVCache`` (CuTe DSL AOT, 0 B spills).

Provides:
  - ``BlockAllocator``: physical block free pool with content-hashed, reference-counted prefix-block
    caching and copy-on-write sharing (``allocate``, ``free``, ``acquire_prefix``, ``cache_prefix_blocks``,
    ``release``, ``stats``, ``explain``).
  - ``PagedKVCache``: pre-allocated paged KV block pool ``[num_blocks, block_size, Hkv, D]`` with
    optional CUDA 13.5 ``locality_domain`` co-location and zero-spill CuTe DSL AOT kernels.
  - ``rope_and_write_paged_kv(q, k, v, cos_sin, positions, k_cache, v_cache, slot_mapping)``: fused
    CuTe DSL RoPE rotation of Q/K + paged K/V cache scatter in a single kernel launch (CUDAGraph-safe).
  - ``paged_kv_prefill(q, k_cache, v_cache, page_table, q_lens, kv_lens, ...)``: chunked causal
    paged-KV prefill supporting prefix-cache hits (``kv_len > q_len``), GQA/MQA/MHA, and softcap.
  - ``paged_kv_decode(q, k_cache, v_cache, page_table=..., kv_lens=..., ...)``: 8-warp-per-head
    online-softmax Blackwell decode attention supporting ``D in {64, 128}``, ``block_size in {16, 32, 64}``,
    GQA/MQA/MHA, optional logit ``softcap``, arbitrary per-sequence ``kv_lens[B]``, empty-row finite
    ``0.0`` guard, 100% bit-exact determinism, and zero-recompilation ``CUDAGraph`` replay as ``kv_lens``
    grows in-place on GPU.
  - ``precompile_paged_kv_kernels`` / ``list_paged_kv_aot_specs``: parallel CPU precompilation & audit.
"""
from __future__ import annotations

from ._allocator import _BLOCK_SHIFT as _BLOCK_SHIFT, BlockAllocator
from ._cache import PagedKVCache, plan_kv_layer_vram, resolve_kv_layer
from ._kernels import (
    PAGED_KV_AOT_TARGETS,
    _alloc_like as _alloc_like,
    _check_cuda_tensor as _check_cuda_tensor,
    _dtype_str as _dtype_str,
    _get_decode_kernel as _get_decode_kernel,
    _get_prefill_kernel as _get_prefill_kernel,
    _get_rope_write_kernel as _get_rope_write_kernel,
    _get_write_kernel as _get_write_kernel,
    gather_paged_kv,
    list_paged_kv_aot_specs,
    list_paged_kv_extended_aot_specs,
    paged_kv_decode,
    paged_kv_decode_scratch_shapes,
    paged_kv_prefill,
    precompile_paged_kv_extended_kernels,
    precompile_paged_kv_kernels,
    resolve_paged_kv_splits,
    rope_and_write_paged_kv,
    write_and_decode_paged_kv,
)
from ._offload import (
    HostBlockPool,
    OffloadHandle,
    list_paged_kv_offload_aot_specs,
    offload_blocks,
    offload_layer_blocks,
    precompile_paged_kv_offload_kernels,
    reload_blocks,
    reload_layer_blocks,
)

__all__ = [
    "BlockAllocator",
    "HostBlockPool",
    "OffloadHandle",
    "PAGED_KV_AOT_TARGETS",
    "PagedKVCache",
    "gather_paged_kv",
    "list_paged_kv_aot_specs",
    "list_paged_kv_extended_aot_specs",
    "list_paged_kv_offload_aot_specs",
    "offload_blocks",
    "offload_layer_blocks",
    "paged_kv_decode",
    "paged_kv_decode_scratch_shapes",
    "paged_kv_prefill",
    "plan_kv_layer_vram",
    "precompile_paged_kv_extended_kernels",
    "precompile_paged_kv_kernels",
    "precompile_paged_kv_offload_kernels",
    "reload_blocks",
    "reload_layer_blocks",
    "resolve_kv_layer",
    "resolve_paged_kv_splits",
    "rope_and_write_paged_kv",
    "write_and_decode_paged_kv",
]
