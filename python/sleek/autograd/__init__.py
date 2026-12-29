# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``sleek.autograd``: Sleek-style composable static reverse-mode autograd.

Zero hidden global tape, zero ``requires_grad`` flags on ``sleek.Tensor``, zero PyTorch imports.
Traces a pure-Python forward function on CPU into a static ``StepGraph`` + ``SlabPlan`` (exact peak
VRAM, proven zero-aliasing transient slab packing, ``float64`` central finite-difference gradient
verification, and single-``CUDAGraph`` GPU replay with zero allocations).
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from .._aot import AotArtifact

from ..dsl._core.graph.slabs import CheckpointRegionSummary, LivenessReport, TensorLivenessEntry
from ._checkpoint import load_checkpoint, save_checkpoint
from ._compiled import AutogradStep, GradCheckEntry, GradCheckReport
from ._config import Runtime, optim, schedule, spec
from ._ddp import NoOpDDPGroup, SimulatedDDPRank, SimulatedDDPTeam, StaticDDPBucket
from ._gdp_ops import gated_deltaproduct_chunk_scan
from ._gpu import GpuAutogradRunner
from ._gpu_kernels import clear_autograd_kernel_cache
from ._gpu_runner import GraphParityReport
from ._grad_scaler import GradScaler
from ._lower import _OP_HANDLERS as _LOWER_OP_HANDLERS
from ._lower.ssm import _lower_gated_deltaproduct_chunk_scan
from ._ops import (
    add,
    add_layer_norm,
    add_rms_norm,
    attention,
    cast,
    causal_conv1d,
    causal_shift,
    cosine_lr,
    cross_entropy,
    div,
    embedding,
    exp,
    gated_deltanet_chunk_scan,
    gated_ema_scan,
    gather_rows,
    geglu,
    geglu_packed,
    gelu,
    grouped_linear,
    l2_normalize,
    layer_norm,
    linear,
    linear_cross_entropy,
    linear_logprobs,
    log,
    mamba2_ssd_chunk_scan,
    matmul,
    mean_all,
    mean_last,
    moe_load_balance_loss,
    moe_permute,
    moe_router_topk,
    moe_unpermute,
    moe_update_bias_,
    mse_loss,
    mul,
    mxfp8_linear,
    neg,
    nvfp4_linear,
    pad_channels,
    prepare_embedding_segments,
    qk_norm_rope,
    qkv_split_transpose,
    relu,
    relu2,
    reshape,
    rms_norm,
    rms_norm_gated,
    rope,
    rope_cos_sin,
    scale,
    segment_broadcast,
    sigmoid,
    silu,
    slice_channels,
    softmax,
    stop_gradient,
    sub,
    sum_all,
    sum_last,
    swiglu,
    swiglu_packed,
    tanh,
    transpose,
    wsd_lr,
)
from ._opt import OptimizationRecord
from ._optim import AdamW
from ._optim_base import StaticArenaOptimizer
from ._sr_cute import compile_adamw_bf16_sr_cubin, compile_tick_u32_cubin
from ._tracer import (
    Var,
    build_autograd_step,
    checkpoint,
    current_region,
    custom_vjp,
    fold_in,
    in_checkpoint_region,
    is_recomputing,
    region,
    rng_key,
    split_key,
)
from ._trainer import Trainer, TrainerRuntimeConfig

_LOWER_OP_HANDLERS.setdefault("gated_deltaproduct_chunk_scan", _lower_gated_deltaproduct_chunk_scan)


def precompile_moe_update_bias(
    target: str,
    *,
    pdl: bool = True,
    allow_spill: bool = False,
) -> AotArtifact:
    """Precompile and return the Layer-2 CuTe AOT artifact for ``moe_update_bias_``."""
    from ..ptx import resolve_target, supports_pdl
    from ._kernels._moe import _aot_moe_artifact

    eff_target = str(resolve_target(target))
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    pdl_tag = "_pdl" if use_pdl else ""
    return _aot_moe_artifact(
        "make_moe_update_bias",
        {"pdl": use_pdl},
        target=eff_target,
        export_name=f"sleek_moe_update_bias{pdl_tag}",
        allow_spill=bool(allow_spill),
    )


def value_and_grad(
    fn: Callable[..., Var | tuple[Var, Mapping[str, Var]]],
    *,
    specs: dict[str, tuple[tuple[int, ...], str]] | list[tuple[str, tuple[int, ...], str]],
    argnums: tuple[int, ...] | list[int] | None = None,
    name: str | None = None,
    optimize: bool = True,
    act_grad_dtype: str | None = "float32",
) -> AutogradStep:
    """Lower ``fn`` into a static ``AutogradStep`` (``StepGraph`` + ``SlabPlan``) for forward value & gradients."""
    return build_autograd_step(
        fn,
        specs=specs,
        argnums=argnums,
        name=name or getattr(fn, "__name__", "autograd_step"),
        optimize=optimize,
        act_grad_dtype=act_grad_dtype,
    )


__all__ = [
    "AutogradStep",
    "Runtime",
    "optim",
    "schedule",
    "spec",
    "OptimizationRecord",
    "AdamW",
    "GradScaler",
    "StaticArenaOptimizer",
    "Trainer",
    "TrainerRuntimeConfig",
    "StaticDDPBucket",
    "NoOpDDPGroup",
    "SimulatedDDPRank",
    "SimulatedDDPTeam",
    "save_checkpoint",
    "load_checkpoint",
    "GpuAutogradRunner",
    "clear_autograd_kernel_cache",
    "compile_adamw_bf16_sr_cubin",
    "compile_tick_u32_cubin",
    "GraphParityReport",
    "GradCheckEntry",
    "GradCheckReport",
    "LivenessReport",
    "TensorLivenessEntry",
    "CheckpointRegionSummary",
    "Var",
    "region",
    "checkpoint",
    "current_region",
    "in_checkpoint_region",
    "is_recomputing",
    "rng_key",
    "fold_in",
    "split_key",
    "value_and_grad",
    "custom_vjp",
    "add",
    "add_layer_norm",
    "add_rms_norm",
    "sub",
    "mul",
    "div",
    "neg",
    "scale",
    "cast",
    "relu",
    "relu2",
    "reshape",
    "transpose",
    "qkv_split_transpose",
    "qk_norm_rope",
    "silu",
    "gelu",
    "geglu",
    "geglu_packed",
    "sigmoid",
    "softmax",
    "tanh",
    "exp",
    "log",
    "swiglu",
    "swiglu_packed",
    "matmul",
    "linear",
    "grouped_linear",
    "mxfp8_linear",
    "nvfp4_linear",
    "rms_norm",
    "rms_norm_gated",
    "layer_norm",
    "rope",
    "rope_cos_sin",
    "moe_router_topk",
    "moe_load_balance_loss",
    "moe_permute",
    "moe_unpermute",
    "moe_update_bias_",
    "precompile_moe_update_bias",
    "embedding",
    "prepare_embedding_segments",
    "cosine_lr",
    "wsd_lr",
    "attention",
    "sum_all",
    "mean_all",
    "sum_last",
    "mean_last",
    "mse_loss",
    "cross_entropy",
    "linear_cross_entropy",
    "linear_logprobs",
    "mamba2_ssd_chunk_scan",
    "gated_deltanet_chunk_scan",
    "gated_deltaproduct_chunk_scan",
    "gated_ema_scan",
    "causal_conv1d",
    "gather_rows",
    "segment_broadcast",
    "pad_channels",
    "slice_channels",
    "l2_normalize",
    "causal_shift",
    "stop_gradient",
]
