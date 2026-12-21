# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``sleek.autograd``: Sleek-style composable static reverse-mode autograd.

Zero hidden global tape, zero ``requires_grad`` flags on ``sleek.Tensor``, zero PyTorch imports.
Traces a pure-Python forward function on CPU into a static ``StepGraph`` + ``SlabPlan`` (exact peak
VRAM, proven zero-aliasing transient slab packing, ``float64`` central finite-difference gradient
verification, and single-``CUDAGraph`` GPU replay with zero allocations).
"""
from __future__ import annotations

from typing import Callable

from ..dsl._core.graph.slabs import CheckpointRegionSummary, LivenessReport, TensorLivenessEntry
from ._compiled import AutogradStep, GradCheckEntry, GradCheckReport
from ._gpu import GpuAutogradRunner
from ._gpu_runner import GraphParityReport
from ._ops import (
    add,
    add_rms_norm,
    attention,
    cosine_lr,
    cross_entropy,
    cross_entropy_from_logits,
    div,
    embedding,
    exp,
    gelu,
    layer_norm,
    linear,
    log,
    matmul,
    mean_all,
    mse_loss,
    mul,
    neg,
    prepare_embedding_segments,
    relu,
    relu2,
    reshape,
    rms_norm,
    rope,
    rope_cos_sin,
    scale,
    sigmoid,
    silu,
    softmax,
    sub,
    sum_all,
    swiglu,
    tanh,
    transpose,
)
from ._opt import OptimizationRecord
from ._optim import AdamW, load_checkpoint, save_checkpoint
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
from ._trainer import Trainer


def value_and_grad(
    fn: Callable[..., Var],
    *,
    specs: dict[str, tuple[tuple[int, ...], str]] | list[tuple[str, tuple[int, ...], str]],
    argnums: tuple[int, ...] | list[int] | None = None,
    name: str | None = None,
    optimize: bool = True,
) -> AutogradStep:
    """Lower ``fn`` into a static ``AutogradStep`` (``StepGraph`` + ``SlabPlan``) for forward value & gradients."""
    return build_autograd_step(
        fn,
        specs=specs,
        argnums=argnums,
        name=name or getattr(fn, "__name__", "autograd_step"),
        optimize=optimize,
    )


def grad(
    fn: Callable[..., Var],
    *,
    specs: dict[str, tuple[tuple[int, ...], str]] | list[tuple[str, tuple[int, ...], str]],
    argnums: tuple[int, ...] | list[int] | None = None,
    name: str | None = None,
    optimize: bool = True,
) -> AutogradStep:
    """Alias for ``value_and_grad`` returning a static ``AutogradStep``."""
    return value_and_grad(fn, specs=specs, argnums=argnums, name=name, optimize=optimize)


__all__ = [
    "AutogradStep",
    "OptimizationRecord",
    "AdamW",
    "Trainer",
    "save_checkpoint",
    "load_checkpoint",
    "GpuAutogradRunner",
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
    "grad",
    "custom_vjp",
    "add",
    "add_rms_norm",
    "sub",
    "mul",
    "div",
    "neg",
    "scale",
    "relu",
    "relu2",
    "reshape",
    "transpose",
    "silu",
    "gelu",
    "sigmoid",
    "softmax",
    "tanh",
    "exp",
    "log",
    "swiglu",
    "matmul",
    "linear",
    "rms_norm",
    "layer_norm",
    "rope",
    "rope_cos_sin",
    "embedding",
    "prepare_embedding_segments",
    "cosine_lr",
    "attention",
    "sum_all",
    "mean_all",
    "mse_loss",
    "cross_entropy",
    "cross_entropy_from_logits",
]
