# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Optional PyTorch integration package for Sleek (``import sleek.torch``).

Core Sleek has zero PyTorch dependency; this package is loaded only when explicitly imported.
Provides:
  - ``sleek.torch.attention(q, k, v, ...)`` & ``PagedKVCache``: unified 4-D ``(B, H, T, D)`` /
    3-D ``(T, H, D)`` Blackwell attention (``sm_120a``/``sm_121a`` and ``sm_100f``/``sm_103f``
    BF16 forward & deterministic backward, FP8 ``E4M3`` forward with causal V-scale safety and
    ``bf16_diagonal_band``, FlexAttention-style ``BlockMask`` / ``score_mod`` / ``mask_mod``,
    ``doc_id``, ``key_mask``, ``head_bias``, zero-copy ``score_bias`` + fused FP32 ``dBias``, and
    Paged-KV decode via ``page_table`` / ``kv_lens``), registered via ``torch.library.custom_op``
    for ``loss.backward()``, ``torch.compile(fullgraph=True)``, and ``CUDAGraph``.
  - Blackwell inference, training & MoE custom_op drop-ins (``mla_paged_decode``, ``MLACache``,
    ``mamba2_ssd_chunk_scan`` [differentiable via ``loss.backward()``], ``mamba2_ssd_chunk_scan_bwd``,
    ``mamba2_ssd_step``, ``SSDWorkspace``, ``SSDBwdWorkspace``, ``gated_ema_scan`` [differentiable
    via ``loss.backward()``], ``gated_ema_scan_bwd``, ``gated_ema_step``, ``EMABwdWorkspace``,
    ``causal_conv1d`` [differentiable via ``loss.backward()``], ``causal_conv1d_bwd``,
    ``causal_conv1d_step``, ``Conv1dBwdWorkspace``, ``splitk_bf16_gemm``,
    ``splitk_fp8_blockwise_gemm``, ``SplitKWorkspace``, ``choose_split_k``, ``quantize_fp8_1x128``,
    ``quantize_fp8_128x128``, ``fp8_blockwise_gemm``, ``fp8_blockwise_grouped_gemm``,
    ``w4a16_linear``, ``tma_reduce_add_rows``) — all ``torch.compile(fullgraph=True)`` and
    ``CUDAGraph`` safe — plus the offline ``pack_w4_groupwise`` quantization helper
    (``torch.compile``-safe, not ``CUDAGraph``-capturable due to host staging).
  - Fused Blackwell drop-in ops (``rms_norm``, ``add_rms_norm``, ``swiglu``, ``cross_entropy``,
    ``linear_cross_entropy``): cached-stat / chunked forward & single-pass backward, zero graph breaks.
  - ``CUDAGraph``-capturable Blackwell optimizer (``AdamW``): masterless BF16-SR / FP32-master
    with CuTe DSL Layer-2 AOT GPU ``tick_u32`` (zero host syncs), global L2 grad-norm clipping, and automatic
    hardware ``cvt.rs.bf16x2.f32`` on datacenter Blackwell (B200/B300).
  - ``sleek.torch.wrap_kernel(...)``: wrap any ``@sleek.dsl.kernel`` or ``CompiledKernel`` as a
    differentiable ``torch.library.custom_op`` in one line.
  - ``enable_batch_invariance`` / ``is_batch_invariant_enabled`` / ``set_batch_invariant``:
    thread-safe batch-invariant deterministic dispatch context across Sleek PyTorch ops.
  - ``ParameterizedGraphModule`` / ``parameterized_graph`` / ``StaticBufferSpec`` / ``eager_on_graph``:
    single-graph dynamic-shape ``nn.Module`` wrapper around ``sleek.graph.ParameterizedGraph``.
  - ``SleekInductorPass`` / ``install_inductor_pass`` / ``uninstall_inductor_pass``:
    official TorchInductor ``CustomGraphPass`` lowering eligible FX ops to ``sleek.torch``.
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
from ._batch_invariant import (
    enable_batch_invariance,
    is_batch_invariant_enabled,
    set_batch_invariant,
)
from ._common import from_sleek_tensor, to_sleek_tensor
from ._fused import (
    add_rms_norm,
    cross_entropy,
    linear_cross_entropy,
    rms_norm,
    swiglu,
)
from ._inductor import (
    ALL_INDUCTOR_OPS,
    SleekInductorPass,
    get_installed_inductor_pass,
    inductor_pass_context,
    install_inductor_pass,
    uninstall_inductor_pass,
)
from ._optim import AdamW
from ._param_graph import (
    GraphExecutionPlan,
    GraphSegment,
    ParameterizedGraphModule,
    StaticBufferSpec,
    eager_on_graph,
    is_eager_on_graph,
    parameterized_graph,
    plan_parameterized_module,
)
from ._primitives import (
    Conv1dBwdWorkspace,
    EMABwdWorkspace,
    MLACache,
    SplitKWorkspace,
    SSDBwdWorkspace,
    SSDWorkspace,
    causal_conv1d,
    causal_conv1d_bwd,
    causal_conv1d_step,
    choose_split_k,
    fp8_blockwise_gemm,
    fp8_blockwise_grouped_gemm,
    gated_ema_scan,
    gated_ema_scan_bwd,
    gated_ema_step,
    mamba2_ssd_chunk_scan,
    mamba2_ssd_chunk_scan_bwd,
    mamba2_ssd_step,
    mla_paged_decode,
    pack_w4_groupwise,
    quantize_fp8_1x128,
    quantize_fp8_128x128,
    splitk_bf16_gemm,
    splitk_fp8_blockwise_gemm,
    tma_reduce_add_rows,
    w4a16_linear,
)
from ._wrap import wrap_kernel

__all__ = [
    "attention",
    "PagedKVCache",
    "MLACache",
    "mla_paged_decode",
    "SSDWorkspace",
    "SSDBwdWorkspace",
    "mamba2_ssd_chunk_scan",
    "mamba2_ssd_chunk_scan_bwd",
    "mamba2_ssd_step",
    "EMABwdWorkspace",
    "gated_ema_scan",
    "gated_ema_scan_bwd",
    "gated_ema_step",
    "Conv1dBwdWorkspace",
    "causal_conv1d",
    "causal_conv1d_bwd",
    "causal_conv1d_step",
    "SplitKWorkspace",
    "choose_split_k",
    "splitk_bf16_gemm",
    "splitk_fp8_blockwise_gemm",
    "quantize_fp8_1x128",
    "quantize_fp8_128x128",
    "fp8_blockwise_gemm",
    "fp8_blockwise_grouped_gemm",
    "pack_w4_groupwise",
    "w4a16_linear",
    "tma_reduce_add_rows",
    "rms_norm",
    "add_rms_norm",
    "swiglu",
    "cross_entropy",
    "linear_cross_entropy",
    "AdamW",
    "wrap_kernel",
    "enable_batch_invariance",
    "is_batch_invariant_enabled",
    "set_batch_invariant",
    "ParameterizedGraphModule",
    "StaticBufferSpec",
    "GraphSegment",
    "GraphExecutionPlan",
    "eager_on_graph",
    "is_eager_on_graph",
    "parameterized_graph",
    "plan_parameterized_module",
    "ALL_INDUCTOR_OPS",
    "SleekInductorPass",
    "install_inductor_pass",
    "uninstall_inductor_pass",
    "get_installed_inductor_pass",
    "inductor_pass_context",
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
