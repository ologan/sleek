# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Continuous-Batching Paged-KV, W4A16, & Dual-Die Serving Core for ``sleek.models``.

Provides:
  - ``GpuSampler``: pure-PTX 8.8 zero-spill GPU token sampler (``sample_greedy`` and
    ``sample_top_k_p`` with temperature + exact 2-level BF16 radix top-k/top-p + deterministic
    ``lowbias32`` counter PRNG) returning ``int32[B]`` into pre-allocated device & pinned host buffers
    (zero ``[B, V]`` BF16->FP32 CPU transfer per token).
  - ``PagedWorkspace``: explicit static VRAM workspace holding per-layer ``PagedKVCache`` pools
    (with shared content-hashed ``BlockAllocator`` prefix sharing and optional CUDA 13.5
    ``locality_domain`` co-location), static scratch activations, and pinned host readback buffers.
  - ``ContinuousBatchEngine``: wraps ``CausalLM`` (BF16 or optional W4A16 ``nf4``/``nvfp4`` linear
    weights) with continuous batching, chunked paged prefill, automatic copy-on-write prefix-block
    sharing, single-``CUDAGraph`` batched paged decode with zero per-step allocations, and optional
    dual-``GreenContext`` prefill/decode SM & locality-domain isolation.
"""
from __future__ import annotations

from ._serving import (
    _INV_2POW24_HEX,
    _LOG2E_HEX,
    _NEG_INF_HEX,
    _PWS_GEN,
    _SCALE_2POW24_HEX,
    ContinuousBatchEngine,
    GpuSampler,
    PagedWorkspace,
    RequestState,
    SimulatedTPTeam,
    TPGroup,
    _QuantLayer,
    _QuantLinear,
    _get_greedy_sampler_kernel,
    _get_topkp_sampler_kernel,
    gpu_sample_greedy_ptx,
    gpu_sample_top_k_p_ptx,
)
from .server import (
    ServerConfig,
    SimpleJsonTokenizer,
    SleekServingServer,
    TokenizerProtocol,
    create_server_from_pretrained,
    load_serving_tokenizer,
)

__all__ = [
    "ContinuousBatchEngine",
    "GpuSampler",
    "PagedWorkspace",
    "RequestState",
    "ServerConfig",
    "SimpleJsonTokenizer",
    "SimulatedTPTeam",
    "SleekServingServer",
    "TPGroup",
    "TokenizerProtocol",
    "create_server_from_pretrained",
    "gpu_sample_greedy_ptx",
    "gpu_sample_top_k_p_ptx",
    "load_serving_tokenizer",
]
