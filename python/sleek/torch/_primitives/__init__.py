# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""PyTorch ``torch.library.custom_op`` drop-ins for Blackwell MLA, Mamba-2 SSD, Gated EMA, Causal Conv1d, Split-K GEMM, FP8 blockwise, W4A16, and TMA reduce primitives.

All ops register ``register_fake`` implementations and normalize the active PyTorch CUDA stream via
``_resolve_torch_stream``, making all GPU-kernel primitives safe for both ``torch.compile(fullgraph=True)``
(zero graph breaks) and ``torch.cuda.CUDAGraph`` capture/replay:
  - ``mla_paged_decode`` & ``MLACache`` (absorbed DeepSeek-V3/R1 paged MLA decode)
  - ``mamba2_ssd_chunk_scan``, ``mamba2_ssd_chunk_scan_bwd``, ``mamba2_ssd_step``, ``SSDWorkspace``,
    & ``SSDBwdWorkspace`` (differentiable Blackwell Mamba-2 SSD prefill/training & recurrent decode)
  - ``gated_ema_scan``, ``gated_ema_scan_bwd``, ``gated_ema_step``, & ``EMABwdWorkspace``
    (differentiable segmented causal 1st-order gated EMA scan, deterministic backward, & O(1) step)
  - ``causal_conv1d``, ``causal_conv1d_bwd``, ``causal_conv1d_step``, & ``Conv1dBwdWorkspace``
    (differentiable channel-last causal depthwise 1-D convolution, deterministic backward, & O(1) step)
  - ``splitk_bf16_gemm``, ``splitk_fp8_blockwise_gemm``, ``SplitKWorkspace``, & ``choose_split_k``
    (Blackwell Split-K BF16 & DeepSeek FP8 blockwise decode GEMMs: deterministic & 2-D TMA reduce-store)
  - ``quantize_fp8_1x128`` & ``quantize_fp8_128x128`` (row-wise & 2-D/3-D block-wise E4M3FN quantizers)
  - ``fp8_blockwise_gemm`` & ``fp8_blockwise_grouped_gemm`` (dense & ragged MoE FP8 blockwise GEMM)
  - ``w4a16_linear`` (NF4 / NVFP4 groupwise 4-bit weight-only decode linear)
  - ``tma_reduce_add_rows`` (in-place hardware TMA bulk-atomic 1-D / 2-D / indexed FP32 row reduction)
  - ``pack_w4_groupwise`` (offline 4-bit weight packing helper: ``torch.compile``-safe, not
    ``CUDAGraph``-capturable because packing uses host staging)
"""
from __future__ import annotations

from ...algorithms._ema import EMABwdWorkspace as EMABwdWorkspace
from ...mla import MLACache as MLACache
from ...ptx import dtype_name as _sleek_dtype_name  # noqa: F401
from ...quant import _normalize_w4_fmt as _normalize_w4_fmt
from ...splitk import SplitKWorkspace as SplitKWorkspace, choose_split_k as choose_split_k
from ...ssm import SSDBwdWorkspace as SSDBwdWorkspace, SSDWorkspace as SSDWorkspace
from ...ssm._conv1d import Conv1dBwdWorkspace as Conv1dBwdWorkspace
from .._batch_invariant import (
    batch_invariant_extra_kwargs as batch_invariant_extra_kwargs,
    enable_batch_invariance as enable_batch_invariance,
    is_batch_invariant_enabled as is_batch_invariant_enabled,
    resolve_batch_invariant as resolve_batch_invariant,
    resolve_blockwise_batch_invariant as resolve_blockwise_batch_invariant,
    resolve_splitk_batch_invariant as resolve_splitk_batch_invariant,
)
from .._common import (
    _CACHE_LOCK as _CACHE_LOCK,
    _allow_meta_device as _allow_meta_device,
    _assume_const as _assume_const,
    _check_cuda_same_device as _check_cuda_same_device,
    _register_forward_only_autograd as _register_forward_only_autograd,
    _resolve_torch_stream as _resolve_torch_stream,
    from_sleek_tensor as from_sleek_tensor,
    torch as torch,
)
from ._common import (
    _F32_OVERFLOW_THRESHOLD as _F32_OVERFLOW_THRESHOLD,
    _FP8_E4M3_DT as _FP8_E4M3_DT,
    _MAX_CUDA_GRID_X as _MAX_CUDA_GRID_X,
    _PRIMITIVE_OPS_READY as _PRIMITIVE_OPS_READY,
    _any_requires_grad as _any_requires_grad,
    _as_torch_tensor as _as_torch_tensor,
    _check_fp8_input_dtype as _check_fp8_input_dtype,
    _check_no_byte_overlap as _check_no_byte_overlap,
    _ensure_primitive_custom_ops as _ensure_primitive_custom_ops,
    _is_exact_same_torch_buffer as _is_exact_same_torch_buffer,
    _is_sleek_tensor as _is_sleek_tensor,
    _normalize_gemm_out_dtype as _normalize_gemm_out_dtype,
    _NoSyncDLPackProxy as _NoSyncDLPackProxy,
    _tensor_byte_range as _tensor_byte_range,
    _tensor_storage_byte_range as _tensor_storage_byte_range,
    _validate_encoded_pos_int as _validate_encoded_pos_int,
    _validate_opt_pos_int as _validate_opt_pos_int,
    _wrap_sleek_or_torch as _wrap_sleek_or_torch,
    _ws_buf_dtype_name as _ws_buf_dtype_name,
)
from ._conv1d import (
    _CONV1D_BWD_WS_AUTOGRAD_ERR as _CONV1D_BWD_WS_AUTOGRAD_ERR,
    _CONV1D_OUT_AUTOGRAD_ERR as _CONV1D_OUT_AUTOGRAD_ERR,
    _CONV1D_STEP_AUTOGRAD_ERR as _CONV1D_STEP_AUTOGRAD_ERR,
    _MAX_CONV1D_CHANNELS as _MAX_CONV1D_CHANNELS,
    _VALID_CONV1D_KERNEL_SIZES as _VALID_CONV1D_KERNEL_SIZES,
    _validate_causal_conv1d as _validate_causal_conv1d,
    _validate_causal_conv1d_bwd as _validate_causal_conv1d_bwd,
    _validate_causal_conv1d_step as _validate_causal_conv1d_step,
    _validate_conv1d_bwd_workspace as _validate_conv1d_bwd_workspace,
    causal_conv1d as causal_conv1d,
    causal_conv1d_bwd as causal_conv1d_bwd,
    causal_conv1d_step as causal_conv1d_step,
)
from ._ema import (
    _EMA_BWD_OUT_AUTOGRAD_ERR as _EMA_BWD_OUT_AUTOGRAD_ERR,
    _EMA_BWD_WS_AUTOGRAD_ERR as _EMA_BWD_WS_AUTOGRAD_ERR,
    _EMA_OUT_AUTOGRAD_ERR as _EMA_OUT_AUTOGRAD_ERR,
    _EMA_STEP_AUTOGRAD_ERR as _EMA_STEP_AUTOGRAD_ERR,
    _validate_ema_bwd_workspace as _validate_ema_bwd_workspace,
    _validate_gated_ema_scan as _validate_gated_ema_scan,
    _validate_gated_ema_scan_bwd as _validate_gated_ema_scan_bwd,
    _validate_gated_ema_step as _validate_gated_ema_step,
    gated_ema_scan as gated_ema_scan,
    gated_ema_scan_bwd as gated_ema_scan_bwd,
    gated_ema_step as gated_ema_step,
)
from ._fp8 import (
    _VALID_BLOCKWISE_BACKENDS as _VALID_BLOCKWISE_BACKENDS,
    _cast_fp8_grad as _cast_fp8_grad,
    _ceil_div_128 as _ceil_div_128,
    _expand_scale_a as _expand_scale_a,
    _expand_scale_b_2d as _expand_scale_b_2d,
    _expand_scale_b_3d as _expand_scale_b_3d,
    _fp8_as_f32 as _fp8_as_f32,
    _fp8_blockwise_gemm_bwd_impl as _fp8_blockwise_gemm_bwd_impl,
    _fp8_blockwise_grouped_gemm_bwd_impl as _fp8_blockwise_grouped_gemm_bwd_impl,
    _pad_2d_to_128 as _pad_2d_to_128,
    _pad_3d_to_128 as _pad_3d_to_128,
    _validate_blockwise_backend as _validate_blockwise_backend,
    _validate_fp8_blockwise_gemm as _validate_fp8_blockwise_gemm,
    _validate_fp8_blockwise_grouped_gemm as _validate_fp8_blockwise_grouped_gemm,
    _validate_quantize_fp8_1x128 as _validate_quantize_fp8_1x128,
    _validate_quantize_fp8_128x128 as _validate_quantize_fp8_128x128,
    fp8_blockwise_gemm as fp8_blockwise_gemm,
    fp8_blockwise_grouped_gemm as fp8_blockwise_grouped_gemm,
    quantize_fp8_1x128 as quantize_fp8_1x128,
    quantize_fp8_128x128 as quantize_fp8_128x128,
)
from ._mla import (
    _VALID_MLA_BLOCK_SIZES as _VALID_MLA_BLOCK_SIZES,
    _VALID_MLA_D_LATENT as _VALID_MLA_D_LATENT,
    _VALID_MLA_D_ROPE as _VALID_MLA_D_ROPE,
    _validate_mla_paged_decode as _validate_mla_paged_decode,
    mla_paged_decode as mla_paged_decode,
)
from ._splitk import (
    _MAX_SPLITK_GRID_Z as _MAX_SPLITK_GRID_Z,
    _VALID_SPLITK_MODES as _VALID_SPLITK_MODES,
    _encode_split_k as _encode_split_k,
    _validate_encoded_split_k as _validate_encoded_split_k,
    _validate_splitk_bf16_gemm as _validate_splitk_bf16_gemm,
    _validate_splitk_fp8_blockwise_gemm as _validate_splitk_fp8_blockwise_gemm,
    _validate_splitk_mode as _validate_splitk_mode,
    _validate_splitk_workspace as _validate_splitk_workspace,
    splitk_bf16_gemm as splitk_bf16_gemm,
    splitk_fp8_blockwise_gemm as splitk_fp8_blockwise_gemm,
)
from ._ssm import (
    _MAMBA2_BWD_WS_AUTOGRAD_ERR as _MAMBA2_BWD_WS_AUTOGRAD_ERR,
    _MAMBA2_STEP_AUTOGRAD_ERR as _MAMBA2_STEP_AUTOGRAD_ERR,
    _MAMBA2_WS_AUTOGRAD_ERR as _MAMBA2_WS_AUTOGRAD_ERR,
    _VALID_SSM_CHUNK_SIZES as _VALID_SSM_CHUNK_SIZES,
    _VALID_SSM_DSTATES as _VALID_SSM_DSTATES,
    _VALID_SSM_HEADDIMS as _VALID_SSM_HEADDIMS,
    _unpack_dt_limit as _unpack_dt_limit,
    _validate_mamba2_ssd_chunk_scan as _validate_mamba2_ssd_chunk_scan,
    _validate_mamba2_ssd_chunk_scan_bwd as _validate_mamba2_ssd_chunk_scan_bwd,
    _validate_mamba2_ssd_step as _validate_mamba2_ssd_step,
    _validate_ssd_bwd_workspace as _validate_ssd_bwd_workspace,
    _validate_ssd_workspace as _validate_ssd_workspace,
    _validate_ssm_dt_limit as _validate_ssm_dt_limit,
    mamba2_ssd_chunk_scan as mamba2_ssd_chunk_scan,
    mamba2_ssd_chunk_scan_bwd as mamba2_ssd_chunk_scan_bwd,
    mamba2_ssd_step as mamba2_ssd_step,
)
from ._tma_reduce import (
    _TMA_REDUCE_AUTOGRAD_ERR as _TMA_REDUCE_AUTOGRAD_ERR,
    _validate_tma_reduce_add_rows as _validate_tma_reduce_add_rows,
    tma_reduce_add_rows as tma_reduce_add_rows,
)
from ._w4a16 import (
    _VALID_W4_GROUP_SIZES as _VALID_W4_GROUP_SIZES,
    _normalize_w4_scale_dtype as _normalize_w4_scale_dtype,
    _validate_group_size as _validate_group_size,
    _validate_pack_w4_groupwise as _validate_pack_w4_groupwise,
    _validate_w4a16_linear as _validate_w4a16_linear,
    pack_w4_groupwise as pack_w4_groupwise,
    w4a16_linear as w4a16_linear,
)

__all__ = [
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
]
