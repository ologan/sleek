# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Continuous-Batching Paged-KV, W4A16, Argmax, & Speculative Serving Core for ``sleek.models``.

Provides:
  - ``GpuSampler``: Unified CuTe DSL Layer-2 AOT zero-spill GPU token sampler (``sample_greedy``
    backed by the 2-stage 128-bit batched argmax for ``V >= 4096``, and ``sample_top_k_p`` with
    temperature + exact 2-level BF16 radix top-k/top-p + deterministic ``lowbias32`` counter PRNG)
    returning ``int32[B]`` into pre-allocated device & pinned host buffers (zero ``[B, V]``
    BF16->FP32 CPU transfer per token).
  - ``argmax_step``, ``argmax_batch``, ``argmax_scratch_blocks``, ``pos_add_i32``: CUDAGraph-safe
    2-stage 128-bit batched ``B >= 1`` BF16 argmax and device-side counter updates supporting both
    per-sequence ``pos_dev[B]`` and race-free lockstep ``pos_dev[1]``.
  - ``spec_prepare_verify``, ``list_serving_aot_specs``, & ``precompile_serving_kernels``:
    zero-host-sync device-side draft->verify ``prompt_buf`` gather + ``pos_dev`` rewind and
    offline CuTe AOT inventory/precompilation for multi-target bundling.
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
    _PWS_GEN,
    SERVING_AOT_TARGETS,
    ContinuousBatchEngine,
    GpuSampler,
    PagedWorkspace,
    RequestState,
    SimulatedTPTeam,
    TPGroup,
    _QuantLayer,
    _QuantLinear,
    argmax_batch,
    argmax_scratch_blocks,
    argmax_step,
    list_serving_aot_specs,
    pos_add_i32,
    precompile_serving_kernels,
    spec_prepare_verify,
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
    "SERVING_AOT_TARGETS",
    "ServerConfig",
    "SimpleJsonTokenizer",
    "SimulatedTPTeam",
    "SleekServingServer",
    "TPGroup",
    "TokenizerProtocol",
    "argmax_batch",
    "argmax_scratch_blocks",
    "argmax_step",
    "create_server_from_pretrained",
    "list_serving_aot_specs",
    "load_serving_tokenizer",
    "pos_add_i32",
    "precompile_serving_kernels",
    "spec_prepare_verify",
]
