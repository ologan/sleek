# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Grouped v0.3.0 configuration objects for :class:`sleek.autograd.Trainer`.

Exposes:
  - :func:`spec`: ``(shape, dtype)`` helper normalizing ``sleek.dtype`` objects.
  - :class:`Runtime`: consolidated runtime/locality/PDL/NUMA/compile knobs.
  - :data:`optim`: ``optim.AdamW(...)`` and ``optim.AdamWSR(...)`` optimizer specs.
  - :data:`schedule`: ``schedule.wsd(...)``, ``schedule.cosine(...)``, ``schedule.constant(...)``.
"""
from __future__ import annotations

import types
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ._ops import cosine_lr, wsd_lr


def normalize_dtype_name(dt: Any) -> str:
    """Accept a ``sleek.dtype`` object (preferred) or a dtype name string (I/O boundaries)."""
    if isinstance(dt, str):
        return dt
    nm = getattr(dt, "name", None)
    if isinstance(nm, str) and nm:
        return nm
    raise TypeError(f"Expected sleek.dtype or dtype name str, got {type(dt).__name__}: {dt!r}")


def spec(shape: tuple[int, ...] | list[int], dtype: Any) -> tuple[tuple[int, ...], str]:
    """Declare a tensor spec ``(shape, dtype)`` using a canonical ``sleek.dtype``."""
    return (tuple(int(d) for d in shape), normalize_dtype_name(dtype))


def normalize_specs(specs: Mapping[str, tuple[Any, Any]] | None) -> dict[str, tuple[tuple[int, ...], str]] | None:
    """Normalize a mapping of ``{name: (shape, sleek.dtype | str)}`` specs."""
    if specs is None:
        return None
    return {str(k): spec(v[0], v[1]) for k, v in specs.items()}


@dataclass(frozen=True)
class Runtime:
    """Consolidated runtime, PDL, attention, locality, Green Context, NUMA, and graph options."""

    pdl: bool = True
    attn_nondet_dq: bool = False
    attn_fwd_cta_group: int | None = None
    attn_bwd_persistent: bool | None = False
    single_graph_micro_steps: bool = False
    locality_domain: int | None = None
    green_ctx: Any = None
    numa: bool | str = False
    strict_ctx: bool = True
    poison_freed: bool = False
    allow_spill: bool = False
    optimize: bool = True
    act_grad_dtype: Any = "float32"

    def to_runtime_config(self) -> Any:
        from ._trainer import TrainerRuntimeConfig

        return TrainerRuntimeConfig(
            enable_pdl=bool(self.pdl),
            attn_nondet_dq=bool(self.attn_nondet_dq),
            attn_fwd_cta_group=self.attn_fwd_cta_group,
            attn_bwd_persistent=self.attn_bwd_persistent,
            single_graph_micro_steps=bool(self.single_graph_micro_steps),
            locality_domain=self.locality_domain,
            green_ctx=self.green_ctx,
            numa_bind=self.numa,
        )


@dataclass(frozen=True)
class OptimizerConfig:
    """Declarative optimizer configuration consumed by :class:`Trainer`."""

    kind: str = "adamw"
    lr: float = 1e-3
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.01
    master_weights: bool = True
    stochastic_rounding: bool | None = None
    max_grad_norm: float | None = None
    param_lr_scales: Mapping[str, float] | None = None
    param_wd_scales: Mapping[str, float] | None = None
    extra: Mapping[str, Any] | None = None


def _adamw_cfg(
    *,
    lr: float = 1e-3,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    master_weights: bool = True,
    stochastic_rounding: bool | None = None,
    max_grad_norm: float | None = None,
    param_lr_scales: Mapping[str, float] | None = None,
    param_wd_scales: Mapping[str, float] | None = None,
    **extra: Any,
) -> OptimizerConfig:
    return OptimizerConfig(
        kind="adamw",
        lr=float(lr),
        betas=(float(betas[0]), float(betas[1])),
        eps=float(eps),
        weight_decay=float(weight_decay),
        master_weights=bool(master_weights),
        stochastic_rounding=stochastic_rounding,
        max_grad_norm=max_grad_norm,
        param_lr_scales=param_lr_scales,
        param_wd_scales=param_wd_scales,
        extra=dict(extra) if extra else None,
    )


def _adamw_sr_cfg(
    *,
    lr: float = 1e-3,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    max_grad_norm: float | None = None,
    param_lr_scales: Mapping[str, float] | None = None,
    param_wd_scales: Mapping[str, float] | None = None,
    **extra: Any,
) -> OptimizerConfig:
    return OptimizerConfig(
        kind="adamw_sr",
        lr=float(lr),
        betas=(float(betas[0]), float(betas[1])),
        eps=float(eps),
        weight_decay=float(weight_decay),
        master_weights=False,
        stochastic_rounding=True,
        max_grad_norm=max_grad_norm,
        param_lr_scales=param_lr_scales,
        param_wd_scales=param_wd_scales,
        extra=dict(extra) if extra else None,
    )


optim = types.SimpleNamespace(
    OptimizerConfig=OptimizerConfig,
    AdamW=_adamw_cfg,
    AdamWSR=_adamw_sr_cfg,
)


@dataclass(frozen=True)
class ScheduleConfig:
    """Declarative LR schedule specification consumed by :class:`Trainer`."""

    warmup_steps: int = 0
    total_steps: int | None = None
    min_lr: float = 0.0
    fn: Callable[[int], float] | None = None
    lr: float | None = None


def _wsd_cfg(
    *,
    lr: float = 1e-3,
    warmup: int = 0,
    total: int,
    decay: int | None = None,
    min_lr: float = 0.0,
    decay_style: str = "1-sqrt",
) -> ScheduleConfig:
    total_i = int(total)
    if total_i <= 0:
        raise ValueError(f"schedule.wsd: total must be > 0, got {total!r}")
    if decay is None:
        decay_frac = 0.1
    else:
        decay_i = int(decay)
        if decay_i < 0 or decay_i > total_i:
            raise ValueError(f"schedule.wsd: decay must be in [0, {total_i}], got {decay!r}")
        decay_frac = float(decay_i) / float(total_i)
    return ScheduleConfig(
        warmup_steps=int(warmup),
        total_steps=total_i,
        min_lr=float(min_lr),
        lr=float(lr),
        fn=lambda step: float(
            wsd_lr(
                step,
                max_lr=float(lr),
                warmup_steps=int(warmup),
                total_steps=total_i,
                min_lr=float(min_lr),
                decay_fraction=decay_frac,
                decay_style=decay_style,
            )
        ),
    )


def _cosine_cfg(*, lr: float = 1e-3, warmup: int = 0, total: int, min_lr: float = 0.0) -> ScheduleConfig:
    return ScheduleConfig(
        warmup_steps=int(warmup),
        total_steps=int(total),
        min_lr=float(min_lr),
        lr=float(lr),
        fn=lambda step: float(
            cosine_lr(
                step,
                max_lr=float(lr),
                warmup_steps=int(warmup),
                total_steps=int(total),
                min_lr=float(min_lr),
            )
        ),
    )


def _constant_cfg(*, lr: float = 1e-3, warmup: int = 0) -> ScheduleConfig:
    return ScheduleConfig(warmup_steps=int(warmup), total_steps=None, min_lr=float(lr), fn=None, lr=float(lr))


schedule = types.SimpleNamespace(
    ScheduleConfig=ScheduleConfig,
    wsd=_wsd_cfg,
    cosine=_cosine_cfg,
    constant=_constant_cfg,
)

__all__ = [
    "OptimizerConfig",
    "Runtime",
    "ScheduleConfig",
    "normalize_dtype_name",
    "normalize_specs",
    "optim",
    "schedule",
    "spec",
]
