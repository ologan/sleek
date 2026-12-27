# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Domain-modular GPU lowering handlers and unified IO planner for ``sleek.autograd``."""
from __future__ import annotations

from typing import Any

from ._common import (
    _bwd_gid_of,
    _CompileQueue,
    _GpuLowerState,
    _lower_binary,
    _lower_cast,
    _lower_custom_vjp,
    _lower_grad_accum,
    _lower_loss_seed,
    _lower_reshape,
    _lower_shift,
    _lower_stop_gradient,
    _orig_name,
    _plan_noop,
    _recomp_gid_of,
)
from .activations import (
    _can_use_fast_geglu_fwd_mx8,
    _can_use_fast_geglu_packed_fwd_mx8,
    _can_use_fast_gelu_tanh_fwd_mx8,
    _can_use_fast_swiglu_fwd_mx8,
    _can_use_fast_swiglu_packed_fwd_mx8,
    _lower_geglu,
    _lower_geglu_packed,
    _lower_swiglu,
    _lower_swiglu_packed,
    _lower_unary,
)
from .attn import (
    _attn_bwd_sem_shape,
    _lower_attention,
    _lower_qk_norm_rope,
    _lower_qkv_split_transpose,
    _lower_rope,
    _lower_transpose,
)
from .linear import (
    _choose_dw_split_k,
    _dw_splitk_tile_config,
    _get_dw_splitk_reducer,
    _lower_embedding,
    _lower_linear,
    _lower_matmul,
    _lower_mxfp8_linear,
    _prepare_fast_colsum,
)
from .loss import (
    _lower_cross_entropy,
    _lower_linear_cross_entropy,
    _lower_linear_logprobs,
    _lower_mse_loss,
    _lower_softmax,
    _lower_sum_all,
)
from .moe import (
    LOWER_MOE_DISPATCH,
    predeclare_moe_scratches,
)
from .norms import (
    LOWER_HF2026_DISPATCH,
    _can_use_fast_layernorm_bwd,
    _can_use_fast_layernorm_fwd,
    _can_use_fast_layernorm_fwd_mx8,
    _can_use_fast_rmsnorm_bwd,
    _can_use_fast_rmsnorm_fwd,
    _can_use_fast_rmsnorm_fwd_mx8,
    _lower_add_layer_norm,
    _lower_add_rms_norm,
    _lower_layer_norm,
    _lower_rms_norm,
    _lower_rms_norm_gated,
)
from .nvfp4 import (
    LOWER_NVFP4_DISPATCH,
    emit_hoisted_nvfp4_weight_blocks,
    predeclare_nvfp4_scratches,
)
from .seq import (
    _compile_or_load_seq_kernel,
    _lower_causal_shift,
    _lower_gated_ema_scan,
    _lower_gather_rows,
    _lower_l2_normalize,
    _lower_reduce_last,
    _lower_resize_channels,
    _lower_segment_broadcast,
)
from .ssm import (
    _lower_causal_conv1d,
    _lower_gated_deltanet_chunk_scan,
    _lower_mamba2_ssd_chunk_scan,
)

_OP_HANDLERS = {
    "_loss_seed": _lower_loss_seed,
    "grad_accum": _lower_grad_accum,
    "stop_gradient": _lower_stop_gradient,
    "add": _lower_binary,
    "sub": _lower_binary,
    "mul": _lower_binary,
    "div": _lower_binary,
    "relu": _lower_unary,
    "relu2": _lower_unary,
    "silu": _lower_unary,
    "gelu": _lower_unary,
    "sigmoid": _lower_unary,
    "tanh": _lower_unary,
    "exp": _lower_unary,
    "log": _lower_unary,
    "scale": _lower_unary,
    "shift": _lower_shift,
    "cast": _lower_cast,
    "swiglu": _lower_swiglu,
    "swiglu_packed": _lower_swiglu_packed,
    "rms_norm": _lower_rms_norm,
    "add_rms_norm": _lower_add_rms_norm,
    "layer_norm": _lower_layer_norm,
    "add_layer_norm": _lower_add_layer_norm,
    "embedding": _lower_embedding,
    "matmul": _lower_matmul,
    "linear": _lower_linear,
    "mxfp8_linear": _lower_mxfp8_linear,
    "reshape": _lower_reshape,
    "sum_all": _lower_sum_all,
    "sum_last": _lower_reduce_last,
    "mean_last": _lower_reduce_last,
    "softmax": _lower_softmax,
    "cross_entropy": _lower_cross_entropy,
    "linear_cross_entropy": _lower_linear_cross_entropy,
    "linear_logprobs": _lower_linear_logprobs,
    "mamba2_ssd_chunk_scan": _lower_mamba2_ssd_chunk_scan,
    "gated_deltanet_chunk_scan": _lower_gated_deltanet_chunk_scan,
    "gated_ema_scan": _lower_gated_ema_scan,
    "causal_conv1d": _lower_causal_conv1d,
    "gather_rows": _lower_gather_rows,
    "segment_broadcast": _lower_segment_broadcast,
    "pad_channels": _lower_resize_channels,
    "slice_channels": _lower_resize_channels,
    "l2_normalize": _lower_l2_normalize,
    "causal_shift": _lower_causal_shift,
    "attention": _lower_attention,
    "rope": _lower_rope,
    "qk_norm_rope": _lower_qk_norm_rope,
    "transpose": _lower_transpose,
    "qkv_split_transpose": _lower_qkv_split_transpose,
    "mse_loss": _lower_mse_loss,
    **LOWER_MOE_DISPATCH,
    **LOWER_NVFP4_DISPATCH,
    **LOWER_HF2026_DISPATCH,
}


def lower_op_to_gpu(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    """Dispatch one ``AutogradStep`` op metadata record to its GPU forward/backward lowering handler."""
    kind = meta["kind"]
    eff_plan = bool(plan_only or st.plan_only)
    if kind.startswith("custom:"):
        return _lower_custom_vjp(st, meta, plan_only=eff_plan)
    handler = _OP_HANDLERS.get(kind)
    if handler is None:
        if eff_plan:
            phase_mode = meta.get("phase_mode", "both")
            bwd_outs = meta["bwd_outputs"]
            bwd_targets = meta.get("bwd_targets", ())
            has_fwd = phase_mode != "bwd_only"
            has_bwd = bool(bwd_outs) and (not bwd_targets or any(t is not None for t in bwd_targets))
            return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], [], []
        raise NotImplementedError(f"sleek.autograd GPU backend does not yet support op kind {kind!r}")
    return handler(st, meta, plan_only=eff_plan)


def describe_op_gpu_io(
    st: _GpuLowerState,
    meta: dict[str, Any],
) -> tuple[bool, bool, tuple[str, ...], list[str], list[str]]:
    """Single-source-of-truth IO & transient scratch declaration shared by planning and lowering.

    Executes the exact same domain lowerer as ``lower_op_to_gpu`` in zero-compile ``plan_only=True``
    mode, guaranteeing byte-exact parity between ``Trainer.plan_memory()`` and ``compile_step_gpu()``.
    """
    fwd_fn, bwd_fn, saved, extra_fwd_writes, extra_bwd_writes = lower_op_to_gpu(st, meta, plan_only=True)
    return fwd_fn is not None, bwd_fn is not None, saved, extra_fwd_writes, extra_bwd_writes


plan_op_gpu_io = describe_op_gpu_io


__all__ = [
    "_CompileQueue",
    "_GpuLowerState",
    "_OP_HANDLERS",
    "_attn_bwd_sem_shape",
    "_bwd_gid_of",
    "_can_use_fast_geglu_fwd_mx8",
    "_can_use_fast_geglu_packed_fwd_mx8",
    "_can_use_fast_gelu_tanh_fwd_mx8",
    "_can_use_fast_layernorm_bwd",
    "_can_use_fast_layernorm_fwd",
    "_can_use_fast_layernorm_fwd_mx8",
    "_can_use_fast_rmsnorm_bwd",
    "_can_use_fast_rmsnorm_fwd",
    "_can_use_fast_rmsnorm_fwd_mx8",
    "_can_use_fast_swiglu_fwd_mx8",
    "_can_use_fast_swiglu_packed_fwd_mx8",
    "_choose_dw_split_k",
    "_compile_or_load_seq_kernel",
    "_dw_splitk_tile_config",
    "_get_dw_splitk_reducer",
    "_lower_add_layer_norm",
    "_lower_add_rms_norm",
    "_lower_attention",
    "_lower_binary",
    "_lower_cast",
    "_lower_causal_conv1d",
    "_lower_causal_shift",
    "_lower_cross_entropy",
    "_lower_custom_vjp",
    "_lower_embedding",
    "_lower_gated_deltanet_chunk_scan",
    "_lower_gated_ema_scan",
    "_lower_gather_rows",
    "_lower_geglu",
    "_lower_geglu_packed",
    "_lower_grad_accum",
    "_lower_l2_normalize",
    "_lower_layer_norm",
    "_lower_linear",
    "_lower_linear_cross_entropy",
    "_lower_linear_logprobs",
    "_lower_loss_seed",
    "_lower_mamba2_ssd_chunk_scan",
    "_lower_matmul",
    "_lower_mse_loss",
    "_lower_mxfp8_linear",
    "_lower_qkv_split_transpose",
    "_lower_qk_norm_rope",
    "_lower_reduce_last",
    "_lower_reshape",
    "_lower_resize_channels",
    "_lower_rms_norm",
    "_lower_rms_norm_gated",
    "_lower_rope",
    "_lower_segment_broadcast",
    "_lower_shift",
    "_lower_softmax",
    "_lower_stop_gradient",
    "_lower_sum_all",
    "_lower_swiglu",
    "_lower_swiglu_packed",
    "_lower_transpose",
    "_lower_unary",
    "_orig_name",
    "_plan_noop",
    "_prepare_fast_colsum",
    "_recomp_gid_of",
    "describe_op_gpu_io",
    "emit_hoisted_nvfp4_weight_blocks",
    "lower_op_to_gpu",
    "plan_op_gpu_io",
    "predeclare_moe_scratches",
    "predeclare_nvfp4_scratches",
]
