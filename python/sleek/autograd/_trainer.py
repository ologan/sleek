# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Ergonomic zero-PyTorch ``Trainer`` wrapping ``value_and_grad``, static slabs, ``AdamW``, and checkpoints."""
from __future__ import annotations

import contextlib
import inspect
import math
import os
import weakref
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .._cuda_trace import ChromeTraceBuilder
from .._dtype import by_name as _dtype_by_name, f32_to_bf16_u16
from ..arena import Layout
from ..dsl._core.graph.slabs import LivenessReport
from ._checkpoint import (
    _copy_host_array_into_param,
    _param_to_host_array,
    load_checkpoint,
    save_checkpoint,
)
from ._compiled import AutogradStep
from ._config import (
    OptimizerConfig,
    Runtime,
    ScheduleConfig,
    normalize_dtype_name,
    normalize_specs,
)
from ._ddp import (
    _f64_to_orig_dtype,
    _np_to_f64,
    dist_backend_name,
    estimate_ddp_bucket_bytes,
    validate_dist_group,
)
from ._gpu import plan_step_gpu_slabs
from ._grad_scaler import GRAD_SCALER_ARENA_BYTES, GradScaler
from ._ops import cosine_lr
from ._optim import AdamW
from ._optim_base import StaticArenaOptimizer, _normalize_param_scales
from ._tracer import Var, build_autograd_step


def _dtype_name_of(val: Any) -> str:
    dt = getattr(val, "dtype", None)
    if dt is None:
        raise TypeError(f"expected sleek.Tensor or np.ndarray, got {type(val).__name__}")
    return str(getattr(dt, "name", dt))


def _is_gpu_tensor(val: Any) -> bool:
    return bool(getattr(val, "is_cuda", False))


def _bind_loss_fn(
    loss_fn: Callable[..., Var | tuple[Var, Mapping[str, Var]]],
    *,
    param_specs: dict[str, tuple[tuple[int, ...], str]],
    batch_specs: dict[str, tuple[tuple[int, ...], str]],
    static_specs: dict[str, tuple[tuple[int, ...], str]],
) -> tuple[
    Callable[..., Var | tuple[Var, Mapping[str, Var]]],
    dict[str, tuple[tuple[int, ...], str]],
    tuple[int, ...],
]:
    """Validate disjoint input maps and match ``loss_fn`` positional/``**kwargs`` order once."""
    overlap = (
        (set(param_specs) & set(batch_specs))
        | (set(param_specs) & set(static_specs))
        | (set(batch_specs) & set(static_specs))
    )
    if overlap:
        raise ValueError(f"duplicate input names across params/batch_specs/static_inputs: {sorted(overlap)}")

    sig = inspect.signature(loss_fn)
    fn_pos_names = [
        p.name
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.POSITIONAL_ONLY)
    ]
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    all_known = set(param_specs) | set(batch_specs) | set(static_specs)
    missing = [n for n in fn_pos_names if n not in all_known]
    if missing:
        raise ValueError(f"loss_fn expects parameter(s) not in params/batch_specs/static_inputs: {missing}")
    pos_set = set(fn_pos_names)
    if has_var_kw:
        kw_names = [n for n in (*batch_specs.keys(), *static_specs.keys(), *param_specs.keys()) if n not in pos_set]
        fn_arg_names = [*fn_pos_names, *kw_names]
        n_pos = len(fn_pos_names)

        def _traced_loss(*args):
            return loss_fn(*args[:n_pos], **dict(zip(kw_names, args[n_pos:], strict=True)))

    else:
        extra = sorted(all_known - pos_set)
        if extra:
            raise ValueError(f"inputs not accepted by loss_fn({', '.join(fn_pos_names)}): {extra}")
        fn_arg_names = fn_pos_names
        _traced_loss = loss_fn

    specs: dict[str, tuple[tuple[int, ...], str]] = {}
    argnums: list[int] = []
    for idx, arg_name in enumerate(fn_arg_names):
        if arg_name in param_specs:
            specs[arg_name] = param_specs[arg_name]
            argnums.append(idx)
        elif arg_name in batch_specs:
            specs[arg_name] = batch_specs[arg_name]
        else:
            specs[arg_name] = static_specs[arg_name]
    return _traced_loss, specs, tuple(argnums)


_NP_SLOT_DTYPE: dict[str, Any] = {
    "float32": np.float32,
    "float16": np.float16,
    "float64": np.float64,
    "int32": np.int32,
    "int64": np.int64,
    "int16": np.int16,
    "int8": np.int8,
    "uint8": np.uint8,
    "uint16": np.uint16,
    "uint32": np.uint32,
    "uint64": np.uint64,
    "bool": np.bool_,
}


def _copy_into_gpu_slot(slot: Any, src: Any, dt_name: str, *, non_blocking: bool = False) -> None:
    import sleek

    if isinstance(src, sleek.Tensor):
        if tuple(src.shape) != tuple(slot.shape):
            raise ValueError(f"batch tensor shape mismatch: expected {tuple(slot.shape)}, got {tuple(src.shape)}")
        if src.is_cuda and src.data_ptr() == slot.data_ptr():
            return
        if src.dtype == slot.dtype:
            slot.copy_(src, non_blocking=bool(non_blocking or src.is_cuda or src._is_pinned()))
            return
        if src.is_cuda:
            slot.copy_(src, non_blocking=bool(non_blocking))
            return
        src = src.numpy()

    arr = np.asarray(src)
    if tuple(arr.shape) != tuple(slot.shape):
        raise ValueError(f"batch array shape mismatch: expected {tuple(slot.shape)}, got {tuple(arr.shape)}")
    if dt_name == "bfloat16":
        if arr.dtype == np.uint16:
            host = sleek.from_numpy(np.ascontiguousarray(arr, dtype=np.uint16)).view(sleek.bfloat16).view(*slot.shape)
        else:
            host = (
                sleek.from_numpy(f32_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32)))
                .view(sleek.bfloat16)
                .view(*slot.shape)
            )
    else:
        np_dt = _NP_SLOT_DTYPE.get(dt_name)
        arr_c = np.ascontiguousarray(arr, dtype=np_dt) if np_dt is not None else np.ascontiguousarray(arr)
        host = sleek.from_numpy(arr_c)
    slot.copy_(host)


def _target_from_device_record(dev_rec: Mapping[str, Any]) -> str:
    """Map a ``memory_plan`` device record ``(major, minor)`` to its canonical Blackwell SM target."""
    major = int(dev_rec.get("major", 10))
    minor = int(dev_rec.get("minor", 0))
    if major == 10 and minor == 7:
        return "sm_107f"
    if major == 11 and minor == 0:
        return "sm_110f"
    if major == 10 and minor == 3:
        return "sm_103f"
    if major == 10 and minor == 0:
        return "sm_100f"
    if major == 10:
        return f"sm_10{minor}f"
    return f"sm_{major}{minor}a"


def _compute_vram_breakdown(
    *,
    sg_specs: dict[str, Any],
    plan: Any,
    compiled: AutogradStep,
    param_keys: Sequence[str],
    static_keys: Sequence[str],
    batch_keys: Sequence[str],
    opt_bytes: int,
    accum_bytes: int,
    ddp_bucket_bytes: int = 0,
    extra_batch_slots_bytes: int = 0,
    grad_scaler_bytes: int = 0,
) -> dict[str, Any]:
    """Compute the canonical 100%-accounted VRAM breakdown shared by ``Trainer.plan_memory`` and ``summary``."""
    planned = int(plan.planned_transient_bytes)
    naive = int(plan.naive_transient_bytes)
    params_b = sum(sg_specs[k].nbytes for k in param_keys)
    grads_b = sum(sg_specs[f"d_{wn}"].nbytes for wn in compiled.wrt_names)
    loss_b = sg_specs[compiled.loss_name].nbytes
    static_b = sum(sg_specs[k].nbytes for k in static_keys)
    batch_b = sum(sg_specs[k].nbytes for k in batch_keys) + int(extra_batch_slots_bytes)
    already_counted = (
        set(param_keys)
        | set(static_keys)
        | set(batch_keys)
        | {compiled.loss_name}
        | {f"d_{wn}" for wn in compiled.wrt_names}
    )
    aux_b = sum(
        sg_specs[tname].nbytes
        for tname in set(compiled.aux_names.values())
        if tname not in already_counted and tname in sg_specs
    )
    opt_b = int(opt_bytes)
    accum_b = int(accum_bytes)
    ddp_b = int(ddp_bucket_bytes)
    gs_b = int(grad_scaler_bytes)
    total_b = int(plan.persistent_bytes) + planned + opt_b + accum_b + ddp_b + int(extra_batch_slots_bytes) + gs_b
    return {
        "num_params": len(param_keys),
        "params_bytes": params_b,
        "grads_bytes": grads_b,
        "loss_bytes": loss_b,
        "aux_bytes": aux_b,
        "static_inputs_bytes": static_b,
        "batch_slots_bytes": batch_b,
        "slab_peak_bytes": planned,
        "slab_naive_bytes": naive,
        "slab_savings_pct": round(100.0 * (1.0 - planned / max(1, naive)), 1),
        "optimizer_state_bytes": opt_b,
        "accum_arena_bytes": accum_b,
        "ddp_bucket_bytes": ddp_b,
        "grad_scaler_bytes": gs_b,
        "cuda_graph_private_pool_bytes": 0,
        "total_accounted_bytes": total_b,
        "checkpoint_regions": [r.name for r in compiled.checkpoint_regions],
    }


def _normalize_grad_scaler(val: GradScaler | bool | None, *, context: str) -> GradScaler | None:
    if val is None or val is False:
        return None
    if val is True:
        return GradScaler()
    if isinstance(val, GradScaler):
        return val
    raise TypeError(f"{context}: grad_scaler must be GradScaler, bool, or None, got {type(val).__name__}")


_UNSET: Any = object()

_NUMA_BIND_FALSE = frozenset({"", "0", "false", "no", "off", "none", "disable", "disabled"})
_NUMA_BIND_LOCAL = frozenset({"1", "true", "yes", "on", "local", "gpu", "feeder", "gpu_feeder"})


def _normalize_numa_bind(val: bool | str) -> str:
    """Normalize ``numa_bind`` into ``'off'``, ``'local'``, ``'auto'``, or ``'strict'``."""
    if isinstance(val, bool):
        return "local" if val else "off"
    if isinstance(val, str):
        key = val.strip().lower()
        if key in _NUMA_BIND_FALSE:
            return "off"
        if key in _NUMA_BIND_LOCAL:
            return "local"
        if key == "auto":
            return "auto"
        if key == "strict":
            return "strict"
        raise ValueError(f"Invalid numa_bind={val!r}; expected False, True, 'local', 'auto', or 'strict'")
    raise TypeError(f"numa_bind must be bool or str, got {type(val).__name__}")


@dataclass(frozen=True)
class TrainerRuntimeConfig:
    """Typed low-level runtime, PDL, attention, locality, Green Context, and NUMA options for :class:`Trainer`.

    Passing ``runtime_config`` groups tuning knobs cleanly while preserving 100% backwards compatibility
    with individual keyword arguments on ``Trainer(...)`` and ``Trainer.plan_memory(...)``. Any
    explicitly provided keyword argument overrides the corresponding field on ``runtime_config``.
    """

    enable_pdl: bool = True
    attn_nondet_dq: bool = False
    attn_fwd_cta_group: int | None = None
    attn_bwd_persistent: bool | None = False
    single_graph_micro_steps: bool = False
    locality_domain: int | None = None
    green_ctx: Any = None
    numa_bind: bool | str = False

    def __post_init__(self) -> None:
        if self.attn_fwd_cta_group is not None and int(self.attn_fwd_cta_group) not in (1, 2):
            raise ValueError(f"attn_fwd_cta_group must be None, 1, or 2, got {self.attn_fwd_cta_group!r}")
        if self.locality_domain is not None:
            dom = int(self.locality_domain)
            if dom < 0 or dom > 255:
                raise ValueError(f"locality_domain must be in 0..255 or None, got {self.locality_domain!r}")
        if self.green_ctx is not None and not callable(getattr(self.green_ctx, "stream", None)):
            raise TypeError(
                f"green_ctx must expose a callable .stream() method (e.g. sleek.cuda.GreenContext), "
                f"got {type(self.green_ctx).__name__}"
            )
        _normalize_numa_bind(self.numa_bind)


def _resolve_runtime_options(
    *,
    runtime_config: TrainerRuntimeConfig | None,
    enable_pdl: Any,
    attn_nondet_dq: Any,
    attn_fwd_cta_group: Any,
    attn_bwd_persistent: Any,
    single_graph_micro_steps: Any,
    locality_domain: Any,
    green_ctx: Any,
    numa_bind: Any,
) -> dict[str, Any]:
    if runtime_config is not None and not isinstance(runtime_config, TrainerRuntimeConfig):
        raise TypeError(
            f"runtime_config must be TrainerRuntimeConfig or None, got {type(runtime_config).__name__}"
        )
    base_pdl = runtime_config.enable_pdl if runtime_config is not None else False
    base_nondet = runtime_config.attn_nondet_dq if runtime_config is not None else False
    base_cg = runtime_config.attn_fwd_cta_group if runtime_config is not None else None
    base_bwd_pers = runtime_config.attn_bwd_persistent if runtime_config is not None else None
    base_sg_ms = runtime_config.single_graph_micro_steps if runtime_config is not None else False
    base_loc = runtime_config.locality_domain if runtime_config is not None else None
    base_gc = runtime_config.green_ctx if runtime_config is not None else None
    base_numa = runtime_config.numa_bind if runtime_config is not None else False

    eff_pdl = bool(base_pdl if enable_pdl is _UNSET else enable_pdl)
    eff_nondet = bool(base_nondet if attn_nondet_dq is _UNSET else attn_nondet_dq)
    raw_cg = base_cg if attn_fwd_cta_group is _UNSET else attn_fwd_cta_group
    eff_cg = None if raw_cg is None else int(raw_cg)
    if eff_cg is not None and eff_cg not in (1, 2):
        raise ValueError(f"attn_fwd_cta_group must be None, 1, or 2, got {raw_cg!r}")
    raw_bwd_pers = base_bwd_pers if attn_bwd_persistent is _UNSET else attn_bwd_persistent
    eff_bwd_pers = None if raw_bwd_pers is None else bool(raw_bwd_pers)
    eff_sg_ms = bool(base_sg_ms if single_graph_micro_steps is _UNSET else single_graph_micro_steps)
    raw_gc = base_gc if green_ctx is _UNSET else green_ctx
    if raw_gc is not None and not callable(getattr(raw_gc, "stream", None)):
        raise TypeError(
            f"green_ctx must expose a callable .stream() method (e.g. sleek.cuda.GreenContext), "
            f"got {type(raw_gc).__name__}"
        )
    raw_loc = base_loc if locality_domain is _UNSET else locality_domain
    eff_loc = None if raw_loc is None else int(raw_loc)
    if eff_loc is not None and (eff_loc < 0 or eff_loc > 255):
        raise ValueError(f"locality_domain must be in 0..255 or None, got {raw_loc!r}")
    if raw_gc is not None:
        gc_dom = getattr(raw_gc, "locality_domain", None)
        if gc_dom is not None and int(gc_dom) >= 0:
            if eff_loc is None:
                eff_loc = int(gc_dom)
            elif eff_loc != int(gc_dom):
                raise ValueError(
                    f"Trainer: locality_domain={eff_loc} conflicts with green_ctx.locality_domain={int(gc_dom)}"
                )
    raw_numa = base_numa if numa_bind is _UNSET else numa_bind
    numa_mode = _normalize_numa_bind(raw_numa)
    return {
        "enable_pdl": eff_pdl,
        "attn_nondet_dq": eff_nondet,
        "attn_fwd_cta_group": eff_cg,
        "attn_bwd_persistent": eff_bwd_pers,
        "single_graph_micro_steps": eff_sg_ms,
        "locality_domain": eff_loc,
        "green_ctx": raw_gc,
        "numa_bind": raw_numa,
        "numa_mode": numa_mode,
    }


def _resolve_numa_device_index(device: str | None) -> int:
    if isinstance(device, str):
        s = device.strip().lower()
        if s.startswith("cuda:"):
            tail = s[5:].strip()
            if tail.isdigit():
                return int(tail)
    try:
        from .. import cuda

        if cuda.is_initialized():
            return int(cuda.current_device())
    except Exception:
        pass
    raw = os.environ.get("SLEEK_CUDA_DEVICE", "0").strip()
    return int(raw) if raw.isdigit() else 0


def _apply_trainer_numa_bind(numa_mode: str, *, device: str | None) -> Any:
    if numa_mode == "off":
        return None
    from .. import numa as _numa

    dev_idx = _resolve_numa_device_index(device)
    if numa_mode == "local":
        return _numa.apply(device=dev_idx, role="gpu_feeder", strict=False)
    if numa_mode == "strict":
        return _numa.apply(device=dev_idx, role="gpu_feeder", strict=True)
    # numa_mode == "auto": bind if SLEEK_NUMA_AUTO env is enabled or saved config matches live topology
    raw_env = os.environ.get("SLEEK_NUMA_AUTO")
    env_key = (raw_env or "").strip().lower()
    if env_key in ("0", "false", "no", "off", "disable", "disabled"):
        return None
    if env_key in ("1", "true", "yes", "on", "auto", "gpu", "feeder", "gpu_feeder", "cpu", "offload", "cpu_offload"):
        return _numa.auto_configure(device=dev_idx, role="gpu_feeder", strict=False, only_if_env=True)
    try:
        cfg = _numa.load_config()
    except Exception:
        cfg = None
    if cfg is not None:
        topo = _numa.detect_topology()
        if cfg.topology_fingerprint == topo.fingerprint and dev_idx in cfg.gpu_feeders:
            return _numa.apply(cfg.gpu_feeders[dev_idx], strict=False)
    return None


class Trainer:
    """Zero-PyTorch, static-slab, single-``CUDAGraph`` trainer for ``sleek.autograd``.

    Wires ``value_and_grad`` -> ``compile_gpu`` (on CUDA) -> ``AdamW`` / custom ``StaticArenaOptimizer`` ->
    ``capture_train_step`` (or static-arena ``capture_accum_step`` when ``micro_steps > 1``) ->
    optional ``cosine_lr`` -> safe zero-pickle ``save`` / ``load`` checkpoints while exposing every
    underlying object (``.compiled``, ``.runner``, ``.optimizer``, ``.params``, ``.batch_slots``).
    """

    def __init__(
        self,
        loss_fn: Callable[..., Var | tuple[Var, Mapping[str, Var]]],
        *,
        params: dict[str, Any],
        batch_specs: dict[str, tuple[tuple[int, ...], Any]] | None = None,
        batch: dict[str, tuple[tuple[int, ...], Any]] | None = None,
        static_inputs: dict[str, Any] | None = None,
        lr: float = _UNSET,
        betas: tuple[float, float] = _UNSET,
        eps: float = _UNSET,
        weight_decay: float = _UNSET,
        param_lr_scales: Mapping[str, float] | None = _UNSET,
        param_wd_scales: Mapping[str, float] | None = _UNSET,
        max_grad_norm: float | None = _UNSET,
        master_weights: bool = _UNSET,
        stochastic_rounding: bool | None = _UNSET,
        optimizer: str | Any = "adamw",
        optimizer_kwargs: dict[str, Any] | None = _UNSET,
        warmup_steps: int = _UNSET,
        total_steps: int | None = _UNSET,
        min_lr: float = _UNSET,
        lr_schedule: Callable[[int], float] | None = _UNSET,
        schedule: ScheduleConfig | None = None,
        micro_steps: int = 1,
        single_graph_micro_steps: bool = _UNSET,
        device: str | None = None,
        target: str | None = None,
        locality_domain: int | None = _UNSET,
        green_ctx: Any = _UNSET,
        numa_bind: bool | str = _UNSET,
        strict_ctx: bool = _UNSET,
        poison_freed: bool = _UNSET,
        allow_spill: bool = _UNSET,
        allow_unused_params: bool = False,
        optimize: bool = _UNSET,
        act_grad_dtype: Any = _UNSET,
        grad_scaler: GradScaler | bool | None = None,
        enable_pdl: bool = _UNSET,
        attn_nondet_dq: bool = _UNSET,
        attn_fwd_cta_group: int | None = _UNSET,
        attn_bwd_persistent: bool | None = _UNSET,
        runtime_config: TrainerRuntimeConfig | None = _UNSET,
        runtime: Runtime | None = None,
        post_step_fn: Callable[[], None] | None = None,
        dist_group: Any = None,
        broadcast_init: bool = True,
        name: str | None = None,
    ) -> None:
        if batch is not None and batch_specs is not None:
            raise ValueError("Trainer: pass either batch= or batch_specs=, not both")
        raw_batch = batch if batch is not None else batch_specs
        if raw_batch is None:
            raise TypeError("Trainer: missing required keyword argument 'batch' (or legacy 'batch_specs')")
        norm_batch_specs = normalize_specs(raw_batch)
        assert norm_batch_specs is not None
        raw_flat_lr = lr
        opt_cfg_lr: float | None = None
        if isinstance(optimizer, OptimizerConfig):
            flat_opt = {
                "lr": lr,
                "betas": betas,
                "eps": eps,
                "weight_decay": weight_decay,
                "param_lr_scales": param_lr_scales,
                "param_wd_scales": param_wd_scales,
                "max_grad_norm": max_grad_norm,
                "master_weights": master_weights,
                "stochastic_rounding": stochastic_rounding,
                "optimizer_kwargs": optimizer_kwargs,
            }
            conflicts = sorted(k for k, v in flat_opt.items() if v is not _UNSET)
            if conflicts:
                raise ValueError(
                    f"Trainer: cannot combine grouped optimizer=OptimizerConfig with flat kwarg(s) {conflicts}; "
                    "pass them on ag.optim.AdamW(...)/AdamWSR(...) instead"
                )
            opt_cfg_lr = float(optimizer.lr)
            lr = optimizer.lr
            betas = optimizer.betas
            eps = optimizer.eps
            weight_decay = optimizer.weight_decay
            master_weights = optimizer.master_weights
            stochastic_rounding = optimizer.stochastic_rounding
            max_grad_norm = optimizer.max_grad_norm
            param_lr_scales = optimizer.param_lr_scales
            param_wd_scales = optimizer.param_wd_scales
            optimizer_kwargs = dict(optimizer.extra) if optimizer.extra else None
            optimizer = optimizer.kind
        else:
            lr = 1e-3 if lr is _UNSET else lr
            betas = (0.9, 0.999) if betas is _UNSET else betas
            eps = 1e-8 if eps is _UNSET else eps
            weight_decay = 0.01 if weight_decay is _UNSET else weight_decay
            param_lr_scales = None if param_lr_scales is _UNSET else param_lr_scales
            param_wd_scales = None if param_wd_scales is _UNSET else param_wd_scales
            max_grad_norm = None if max_grad_norm is _UNSET else max_grad_norm
            master_weights = True if master_weights is _UNSET else master_weights
            stochastic_rounding = None if stochastic_rounding is _UNSET else stochastic_rounding
            optimizer_kwargs = None if optimizer_kwargs is _UNSET else optimizer_kwargs
        if isinstance(schedule, ScheduleConfig):
            flat_sched = {
                "warmup_steps": warmup_steps,
                "total_steps": total_steps,
                "min_lr": min_lr,
                "lr_schedule": lr_schedule,
            }
            if schedule.lr is not None:
                flat_sched["lr"] = raw_flat_lr
            conflicts = sorted(k for k, v in flat_sched.items() if v is not _UNSET)
            if conflicts:
                raise ValueError(
                    f"Trainer: cannot combine grouped schedule=ScheduleConfig with flat kwarg(s) {conflicts}; "
                    "pass them on ag.schedule.*(...) instead"
                )
            if opt_cfg_lr is not None and schedule.lr is not None and opt_cfg_lr != float(schedule.lr):
                raise ValueError(
                    f"Trainer: conflicting lr between optimizer={opt_cfg_lr!r} and schedule={float(schedule.lr)!r}; "
                    "pass matching lr= values"
                )
            warmup_steps = schedule.warmup_steps
            total_steps = schedule.total_steps
            min_lr = schedule.min_lr
            if schedule.lr is not None:
                lr = float(schedule.lr)
            lr_schedule = schedule.fn
        else:
            warmup_steps = 0 if warmup_steps is _UNSET else warmup_steps
            total_steps = None if total_steps is _UNSET else total_steps
            min_lr = 0.0 if min_lr is _UNSET else min_lr
            lr_schedule = None if lr_schedule is _UNSET else lr_schedule
        if isinstance(runtime, Runtime):
            flat_rt = {
                "runtime_config": runtime_config,
                "strict_ctx": strict_ctx,
                "poison_freed": poison_freed,
                "allow_spill": allow_spill,
                "optimize": optimize,
                "act_grad_dtype": act_grad_dtype,
                "enable_pdl": enable_pdl,
                "attn_nondet_dq": attn_nondet_dq,
                "attn_fwd_cta_group": attn_fwd_cta_group,
                "attn_bwd_persistent": attn_bwd_persistent,
                "single_graph_micro_steps": single_graph_micro_steps,
                "locality_domain": locality_domain,
                "green_ctx": green_ctx,
                "numa_bind": numa_bind,
            }
            conflicts = sorted(k for k, v in flat_rt.items() if v is not _UNSET)
            if conflicts:
                raise ValueError(
                    f"Trainer: cannot combine grouped runtime=Runtime(...) with flat kwarg(s) {conflicts}; "
                    "pass them on ag.Runtime(...) instead"
                )
            runtime_config = runtime.to_runtime_config()
            strict_ctx = runtime.strict_ctx
            poison_freed = runtime.poison_freed
            allow_spill = runtime.allow_spill
            optimize = runtime.optimize
            act_grad_dtype = runtime.act_grad_dtype
        else:
            runtime_config = None if runtime_config is _UNSET else runtime_config
            strict_ctx = True if strict_ctx is _UNSET else strict_ctx
            poison_freed = False if poison_freed is _UNSET else poison_freed
            allow_spill = False if allow_spill is _UNSET else allow_spill
            optimize = True if optimize is _UNSET else optimize
            act_grad_dtype = "float32" if act_grad_dtype is _UNSET else act_grad_dtype
        act_grad_dtype = normalize_dtype_name(act_grad_dtype) if act_grad_dtype is not None else None
        batch_specs = norm_batch_specs
        if not params:
            raise ValueError("Trainer requires a non-empty params dict")
        k_steps = int(micro_steps)
        if k_steps < 1:
            raise ValueError(f"micro_steps must be >= 1, got {k_steps}")
        if total_steps is not None and int(total_steps) < 1:
            raise ValueError(f"total_steps must be >= 1 when set, got {total_steps}")
        if lr_schedule is not None and not callable(lr_schedule):
            raise TypeError(f"Trainer: lr_schedule must be callable(step: int) -> float or None, got {type(lr_schedule).__name__}")

        rt = _resolve_runtime_options(
            runtime_config=runtime_config,
            enable_pdl=enable_pdl,
            attn_nondet_dq=attn_nondet_dq,
            attn_fwd_cta_group=attn_fwd_cta_group,
            attn_bwd_persistent=attn_bwd_persistent,
            single_graph_micro_steps=single_graph_micro_steps,
            locality_domain=locality_domain,
            green_ctx=green_ctx,
            numa_bind=numa_bind,
        )

        self.rank, self.world_size = validate_dist_group(dist_group)
        self.dist_group: Any = dist_group
        self.dist_backend: str | None = dist_backend_name(dist_group)

        static_map = dict(static_inputs or {})

        gpu_flags = {_is_gpu_tensor(v) for v in params.values()}
        if len(gpu_flags) > 1:
            raise ValueError("all params must live on the same backend (all CUDA sleek.Tensor or all CPU np.ndarray)")
        self.is_gpu: bool = next(iter(gpu_flags))
        self.locality_domain: int | None = rt["locality_domain"]
        self.green_ctx: Any = rt["green_ctx"]
        self.numa_bind: bool | str = rt["numa_bind"]
        self.numa_binding: Any = _apply_trainer_numa_bind(rt["numa_mode"], device=device)

        try:
            self._init_body(
                loss_fn=loss_fn,
                params=params,
                batch_specs=batch_specs,
                static_map=static_map,
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                param_lr_scales=param_lr_scales,
                param_wd_scales=param_wd_scales,
                max_grad_norm=max_grad_norm,
                master_weights=master_weights,
                stochastic_rounding=stochastic_rounding,
                optimizer=optimizer,
                optimizer_kwargs=optimizer_kwargs,
                warmup_steps=warmup_steps,
                total_steps=total_steps,
                min_lr=min_lr,
                lr_schedule=lr_schedule,
                k_steps=k_steps,
                device=device,
                target=target,
                strict_ctx=strict_ctx,
                poison_freed=poison_freed,
                allow_spill=allow_spill,
                allow_unused_params=allow_unused_params,
                optimize=optimize,
                act_grad_dtype=act_grad_dtype,
                grad_scaler=grad_scaler,
                rt=rt,
                post_step_fn=post_step_fn,
                broadcast_init=broadcast_init,
                name=name,
            )
        except BaseException:
            if self.numa_binding is not None:
                b = self.numa_binding
                self.numa_binding = None
                b.restore()
            raise

    def _init_body(
        self,
        *,
        loss_fn: Callable[..., Var | tuple[Var, Mapping[str, Var]]],
        params: dict[str, Any],
        batch_specs: dict[str, tuple[tuple[int, ...], str]],
        static_map: dict[str, Any],
        lr: float,
        betas: tuple[float, float],
        eps: float,
        weight_decay: float,
        param_lr_scales: Mapping[str, float] | None,
        param_wd_scales: Mapping[str, float] | None,
        max_grad_norm: float | None,
        master_weights: bool,
        stochastic_rounding: bool | None,
        optimizer: str | Any,
        optimizer_kwargs: dict[str, Any] | None,
        warmup_steps: int,
        total_steps: int | None,
        min_lr: float,
        lr_schedule: Callable[[int], float] | None,
        k_steps: int,
        device: str | None,
        target: str | None,
        strict_ctx: bool,
        poison_freed: bool,
        allow_spill: bool,
        allow_unused_params: bool,
        optimize: bool,
        act_grad_dtype: str | None,
        grad_scaler: GradScaler | bool | None,
        rt: dict[str, Any],
        post_step_fn: Callable[[], None] | None,
        broadcast_init: bool,
        name: str | None,
    ) -> None:
        p_specs = {k: (tuple(int(d) for d in v.shape), _dtype_name_of(v)) for k, v in params.items()}
        b_specs = {k: (tuple(int(d) for d in sh), str(dt)) for k, (sh, dt) in batch_specs.items()}
        s_specs = {k: (tuple(int(d) for d in v.shape), _dtype_name_of(v)) for k, v in static_map.items()}
        _traced_loss, specs, argnums = _bind_loss_fn(
            loss_fn,
            param_specs=p_specs,
            batch_specs=b_specs,
            static_specs=s_specs,
        )

        self.params: dict[str, Any] = dict(params)
        self.batch_specs: dict[str, tuple[tuple[int, ...], str]] = b_specs
        self.static_inputs: dict[str, Any] = static_map
        self.micro_steps: int = k_steps
        self.single_graph_micro_steps: bool = bool(self.is_gpu and rt["single_graph_micro_steps"] and k_steps > 1)
        self.base_lr: float = float(lr)
        self.min_lr: float = float(min_lr)
        self.warmup_steps: int = int(warmup_steps)
        self.total_steps: int | None = int(total_steps) if total_steps is not None else None
        self.lr_schedule: Callable[[int], float] | None = lr_schedule
        eff_act_grad_dt = "float32" if act_grad_dtype is None else str(getattr(act_grad_dtype, "name", act_grad_dtype))
        if eff_act_grad_dt not in ("float32", "bfloat16", "float16"):
            raise ValueError(
                f"Trainer: act_grad_dtype must be 'float32', 'bfloat16', or 'float16', got {act_grad_dtype!r}"
            )
        self.act_grad_dtype: str = eff_act_grad_dt
        self.grad_scaler: GradScaler | None = _normalize_grad_scaler(grad_scaler, context="Trainer")
        self.enable_pdl: bool = bool(rt["enable_pdl"])
        self.attn_nondet_dq: bool = bool(rt["attn_nondet_dq"])
        self.attn_fwd_cta_group: int | None = rt["attn_fwd_cta_group"]
        self.attn_bwd_persistent: bool | None = rt["attn_bwd_persistent"]
        self.runtime_config: TrainerRuntimeConfig = TrainerRuntimeConfig(
            enable_pdl=self.enable_pdl,
            attn_nondet_dq=self.attn_nondet_dq,
            attn_fwd_cta_group=self.attn_fwd_cta_group,
            attn_bwd_persistent=self.attn_bwd_persistent,
            single_graph_micro_steps=self.single_graph_micro_steps,
            locality_domain=self.locality_domain,
            green_ctx=self.green_ctx,
            numa_bind=self.numa_bind,
        )
        self._last_cpu_aux: dict[str, np.ndarray] = {}
        self._micro_stage_ring: tuple[dict[Any, Any], dict[Any, Any]] = ({}, {})
        self._micro_stage_events: list[Any] = [None, None]
        self._micro_stage_idx: int = 0

        self.compiled: AutogradStep = build_autograd_step(
            _traced_loss,
            specs=specs,
            argnums=argnums,
            name=name or getattr(loss_fn, "__name__", "train_step"),
            optimize=optimize,
            act_grad_dtype=self.act_grad_dtype,
        )
        if self.compiled.unused_wrt_names and not allow_unused_params:
            raise ValueError(
                f"Trainer: parameter(s) in params do not contribute to the traced loss: "
                f"{list(self.compiled.unused_wrt_names)}. Wire them into loss_fn, remove them from params, "
                "or pass allow_unused_params=True"
            )

        # Broadcast initial parameters from root=0 BEFORE optimizer construction so any FP32 master
        # weights copied by AdamW start bit-identical across every rank (supports both GPU and CPU).
        broadcast_skipped_warning: str | None = None
        if self.world_size > 1 and bool(broadcast_init):
            bcast_fn = getattr(self.dist_group, "broadcast", None)
            if callable(bcast_fn):
                ordered_keys = list(self.compiled.wrt_names) + sorted(
                    k for k in self.params if k not in self.compiled.wrt_names
                )
                if self.is_gpu:
                    import sleek

                    bcast_stream = sleek.cuda.Stream()
                    sleek.cuda.synchronize()
                    with sleek.cuda.stream(bcast_stream):
                        for pk in ordered_keys:
                            bcast_fn(self.params[pk], root=0, stream=bcast_stream)
                    with self._gpu_lock():
                        bcast_stream.synchronize()
                else:
                    for pk in ordered_keys:
                        bcast_fn(self.params[pk], root=0)
            else:
                broadcast_skipped_warning = (
                    f"Trainer(broadcast_init=True) with {type(self.dist_group).__name__} "
                    "(no .broadcast() method): skipped initial parameter broadcast; ensure all ranks "
                    "initialize weights identically or pass broadcast_init=False."
                )

        with self._gpu_lock():
            opt_kw = dict(optimizer_kwargs or {})
            if isinstance(optimizer, str):
                if param_lr_scales is not None and "param_lr_scales" in opt_kw:
                    raise ValueError(
                        "Trainer: specify param_lr_scales either directly or in optimizer_kwargs, not both"
                    )
                if param_wd_scales is not None and "param_wd_scales" in opt_kw:
                    raise ValueError(
                        "Trainer: specify param_wd_scales either directly or in optimizer_kwargs, not both"
                    )
                eff_lr_scales = opt_kw.pop("param_lr_scales", param_lr_scales)
                eff_wd_scales = opt_kw.pop("param_wd_scales", param_wd_scales)
                opt_kind = optimizer.strip().lower()
                opt_kw.setdefault("locality_domain", self.locality_domain)
                opt_kw.setdefault("enable_pdl", self.enable_pdl)
                if opt_kind == "adamw":
                    eff_sr = False if stochastic_rounding is None else bool(stochastic_rounding)
                    opt_kw.setdefault("stochastic_rounding", eff_sr)
                    self.optimizer: Any = AdamW(
                        self.params,
                        lr=self.base_lr,
                        betas=betas,
                        eps=eps,
                        weight_decay=weight_decay,
                        param_lr_scales=eff_lr_scales,
                        param_wd_scales=eff_wd_scales,
                        max_grad_norm=max_grad_norm,
                        master_weights=master_weights,
                        target=target,
                        allow_spill=allow_spill,
                        **opt_kw,
                    )
                elif opt_kind == "adamw_sr":
                    opt_kw.setdefault("stochastic_rounding", True)
                    self.optimizer = AdamW(
                        self.params,
                        lr=self.base_lr,
                        betas=betas,
                        eps=eps,
                        weight_decay=weight_decay,
                        param_lr_scales=eff_lr_scales,
                        param_wd_scales=eff_wd_scales,
                        max_grad_norm=max_grad_norm,
                        master_weights=False,
                        target=target,
                        allow_spill=allow_spill,
                        **opt_kw,
                    )
                else:
                    raise ValueError(
                        f"Trainer: unknown optimizer {optimizer!r}; expected 'adamw', 'adamw_sr', "
                        "a StaticArenaOptimizer instance, or a callable(params) -> optimizer"
                    )
            else:
                is_factory = isinstance(optimizer, type) or (
                    callable(optimizer)
                    and not isinstance(optimizer, StaticArenaOptimizer)
                    and not hasattr(optimizer, "step")
                )
                if not is_factory:
                    if opt_kw:
                        raise ValueError(
                            "Trainer: optimizer_kwargs cannot be passed alongside an already-instantiated "
                            "optimizer; configure those arguments on the optimizer directly or pass an "
                            "optimizer class/factory instead"
                        )
                    if param_lr_scales is not None or param_wd_scales is not None:
                        raise ValueError(
                            "Trainer: param_lr_scales / param_wd_scales cannot be passed alongside a custom "
                            "optimizer instance; configure per-parameter scales on the optimizer directly"
                        )
                    self.optimizer = optimizer
                elif isinstance(optimizer, type):
                    if param_lr_scales is not None and "param_lr_scales" in opt_kw:
                        raise ValueError(
                            "Trainer: specify param_lr_scales either directly or in optimizer_kwargs, not both"
                        )
                    if param_wd_scales is not None and "param_wd_scales" in opt_kw:
                        raise ValueError(
                            "Trainer: specify param_wd_scales either directly or in optimizer_kwargs, not both"
                        )
                    sig = inspect.signature(optimizer)
                    accepted_kw = {
                        nm
                        for nm, p in sig.parameters.items()
                        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
                    }
                    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                    fwd_kw: dict[str, Any] = {}
                    for k, v in (
                        ("lr", self.base_lr),
                        ("betas", betas),
                        ("eps", eps),
                        ("weight_decay", weight_decay),
                        ("max_grad_norm", max_grad_norm),
                        ("target", target),
                        ("allow_spill", allow_spill),
                        ("locality_domain", self.locality_domain),
                        ("enable_pdl", self.enable_pdl),
                    ):
                        if k in accepted_kw and k not in opt_kw:
                            fwd_kw[k] = v
                    if param_lr_scales is not None:
                        if "param_lr_scales" in accepted_kw or has_var_kw:
                            fwd_kw["param_lr_scales"] = param_lr_scales
                        else:
                            raise ValueError(
                                f"Trainer: custom optimizer class {optimizer.__name__} does not accept param_lr_scales"
                            )
                    if param_wd_scales is not None:
                        if "param_wd_scales" in accepted_kw or has_var_kw:
                            fwd_kw["param_wd_scales"] = param_wd_scales
                        else:
                            raise ValueError(
                                f"Trainer: custom optimizer class {optimizer.__name__} does not accept param_wd_scales"
                            )
                    fwd_kw.update(opt_kw)
                    self.optimizer = optimizer(self.params, **fwd_kw)
                else:
                    if param_lr_scales is not None or param_wd_scales is not None:
                        raise ValueError(
                            "Trainer: param_lr_scales / param_wd_scales cannot be passed alongside a custom "
                            "optimizer factory; configure per-parameter scales inside the factory or pass an "
                            "optimizer class instead"
                        )
                    self.optimizer = optimizer(self.params, **opt_kw) if opt_kw else optimizer(self.params)

            if self.grad_scaler is not None:
                self.grad_scaler.bind(
                    device="cuda" if self.is_gpu else "cpu",
                    locality_domain=self.locality_domain if self.is_gpu else None,
                )
                bind_fn = getattr(self.optimizer, "bind_grad_scaler", None)
                if callable(bind_fn):
                    bind_fn(self.grad_scaler)
                elif self.grad_scaler.enabled:
                    raise TypeError(
                        f"Trainer: optimizer {type(self.optimizer).__name__} does not support bind_grad_scaler(...)"
                    )

        if (not self.is_gpu) and self.grad_scaler is not None and self.grad_scaler.enabled:
            for _blk in self.compiled.step_graph.blocks:
                if _blk.kind == "_loss_seed" or _blk.name == "_loss_seed":
                    _sg_name = _blk.bwd_outputs[0]
                    _unused_gs = _blk.bwd_outputs[1:]
                    _sc_ref = self.grad_scaler

                    def _cpu_scaled_seed(ctx, _sg=_sg_name, _un=_unused_gs, _sc=_sc_ref) -> None:
                        ctx[_sg].fill(_sc.scale if _sc.enabled else 1.0)
                        for _ug in _un:
                            ctx[_ug].fill(0.0)

                    self.compiled.step_graph.bind(_blk.name, backward_fn=_cpu_scaled_seed)
                    break

        diag_warnings: list[str] = list(getattr(self.compiled, "warnings", ()))
        if broadcast_skipped_warning is not None:
            diag_warnings.append(broadcast_skipped_warning)
        if isinstance(self.optimizer, AdamW) and (not self.optimizer.master_weights):
            if not self.optimizer.stochastic_rounding:
                bf16_params = [k for k, (_sh, dt_nm) in p_specs.items() if dt_nm == "bfloat16"]
                if bf16_params:
                    shown = ", ".join(bf16_params[:4]) + ("..." if len(bf16_params) > 4 else "")
                    diag_warnings.append(
                        f"BF16 parameter(s) [{shown}] configured with AdamW(master_weights=False, "
                        "stochastic_rounding=False): small updates (< 2^-8 * |w|) will silently underflow to zero "
                        "under round-to-nearest-even (weight stalling). Pass stochastic_rounding=True "
                        "(optimizer='adamw_sr') or master_weights=True."
                    )
            f16_params = [k for k, (_sh, dt_nm) in p_specs.items() if dt_nm == "float16"]
            if f16_params:
                shown = ", ".join(f16_params[:4]) + ("..." if len(f16_params) > 4 else "")
                diag_warnings.append(
                    f"FP16 parameter(s) [{shown}] configured with AdamW(master_weights=False): "
                    "small updates (< 2^-11 * |w|) will silently underflow to zero under round-to-nearest-even "
                    "(weight stalling). Pass master_weights=True (recommended with grad_scaler=True)."
                )
        self.warnings: tuple[str, ...] = tuple(diag_warnings)

        self.batch_slots: dict[str, Any] = {}
        self.micro_batch_slots: list[dict[str, Any]] = []
        self.runner: Any = None
        if post_step_fn is not None:
            n_pos = sum(
                1
                for p in inspect.signature(post_step_fn).parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                and p.default is inspect.Parameter.empty
            )
            if n_pos == 1:
                self_ref = weakref.ref(self)

                def _bound_post_step(_fn=post_step_fn, _ref=self_ref) -> None:
                    obj = _ref()
                    if obj is not None:
                        _fn(obj)

                self._post_step_fn = _bound_post_step
            else:
                self._post_step_fn = post_step_fn
        else:
            self._post_step_fn = None
        self._can_memcpy_batch: bool = False
        self._memcpy_batch_loads: int = 0
        if self.is_gpu:
            import sleek

            dev = device or "cuda"
            with self._gpu_lock():
                self._can_memcpy_batch = bool(sleek.cuda.graph_capabilities().get("memcpy_batch", False))
                for bk, (sh, dt_name) in self.batch_specs.items():
                    self.batch_slots[bk] = sleek.zeros(
                        sh,
                        dtype=_dtype_by_name(dt_name),
                        device=dev,
                        locality_domain=self.locality_domain,
                    )
                if self.single_graph_micro_steps:
                    self.micro_batch_slots = [self.batch_slots]
                    for _ in range(1, self.micro_steps):
                        slot_i = {
                            bk: sleek.zeros(
                                sh,
                                dtype=_dtype_by_name(dt_name),
                                device=dev,
                                locality_domain=self.locality_domain,
                            )
                            for bk, (sh, dt_name) in self.batch_specs.items()
                        }
                        self.micro_batch_slots.append(slot_i)

                persistent: dict[str, Any] = {}
                persistent.update(self.params)
                persistent.update(self.static_inputs)
                persistent.update(self.batch_slots)
                extra_attn_kw: dict[str, Any] = {}
                if self.attn_nondet_dq:
                    extra_attn_kw["attn_nondet_dq"] = True
                if self.attn_fwd_cta_group is not None:
                    extra_attn_kw["attn_fwd_cta_group"] = self.attn_fwd_cta_group
                if self.attn_bwd_persistent is not None:
                    extra_attn_kw["attn_bwd_persistent"] = self.attn_bwd_persistent
                if (
                    self.grad_scaler is not None
                    and self.grad_scaler.enabled
                    and "loss_scale_name" in inspect.signature(self.compiled.compile_gpu).parameters
                ):
                    extra_attn_kw["loss_scale_name"] = "_sleek_grad_scaler_scale"
                    persistent["_sleek_grad_scaler_scale"] = self.grad_scaler._s_scale
                self.runner = self.compiled.compile_gpu(
                    persistent,
                    device=dev,
                    target=target,
                    strict_ctx=strict_ctx,
                    poison_freed=poison_freed,
                    allow_spill=allow_spill,
                    locality_domain=self.locality_domain,
                    enable_pdl=self.enable_pdl,
                    **extra_attn_kw,
                )
                self.runner._enable_pdl = self.enable_pdl
                if self.grad_scaler is not None and self.grad_scaler.enabled:
                    self.runner.bind_grad_scaler(self.grad_scaler)
                if self.green_ctx is not None:
                    self.runner.set_green_ctx(self.green_ctx)
            if self.micro_steps == 1:
                self.runner.capture_train_step(
                    self.optimizer, post_step_fn=self._post_step_fn, dist_group=self.dist_group
                )
            elif self.single_graph_micro_steps:
                self.runner.capture_single_accum_step(
                    self.optimizer,
                    micro_batch_slots=self.micro_batch_slots,
                    post_step_fn=self._post_step_fn,
                    dist_group=self.dist_group,
                )
            else:
                self.runner.capture_accum_step(
                    self.optimizer,
                    micro_steps=self.micro_steps,
                    post_step_fn=self._post_step_fn,
                    dist_group=self.dist_group,
                )

    def _exec_stream(self) -> Any:
        if self.runner is None:
            return None
        st = getattr(self.runner, "exec_stream", None)
        return st if st is not None else getattr(self.runner, "ddp_stream", None)

    def _gpu_lock(self):
        lock = getattr(self.dist_group, "_gpu_lock", None) if self.is_gpu else None
        return lock if lock is not None else contextlib.nullcontext()

    def close(self) -> None:
        """Destroy captured training ``CUDAGraph``s and restore any active NUMA binding (safe before closing ``dist_group``)."""
        if self.runner is not None and hasattr(self.runner, "close"):
            self.runner.close()
        for buf_map in self._micro_stage_ring:
            buf_map.clear()
        self._micro_stage_events = [None, None]
        self._micro_stage_idx = 0
        self.micro_batch_slots.clear()
        binding = getattr(self, "numa_binding", None)
        if binding is not None:
            self.numa_binding = None
            binding.restore()

    def __enter__(self) -> "Trainer":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _all_reduce_cpu_grads(self, grads: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if callable(getattr(self.dist_group, "all_reduce_numpy", None)):
            return self.dist_group.all_reduce_numpy(grads)
        if callable(getattr(self.dist_group, "all_reduce", None)):
            inv_w = 1.0 / float(self.world_size)
            out: dict[str, np.ndarray] = {}
            for wn in sorted(grads.keys()):
                orig_dt = np.asarray(grads[wn]).dtype
                buf = _np_to_f64(grads[wn]).copy()
                self.dist_group.all_reduce(buf, op="sum")
                out[wn] = _f64_to_orig_dtype(buf * inv_w, orig_dt)
            return out
        raise TypeError("CPU DDP Trainer requires dist_group.all_reduce_numpy(...) or dist_group.all_reduce(...)")

    @property
    def step_count(self) -> int:
        return int(self.optimizer.step_count)

    @property
    def lr(self) -> float:
        return float(self.optimizer.lr)

    @property
    def aux_names(self) -> tuple[str, ...]:
        """Ordered names of persistent auxiliary outputs declared by ``loss_fn``."""
        return tuple(self.compiled.aux_names.keys())

    def last_aux(self) -> dict[str, np.ndarray]:
        """Return host NumPy copies of the most recent ``step()`` or ``eval_step()`` auxiliary outputs."""
        if self.is_gpu and self.runner is not None:
            import sleek

            exec_st = self._exec_stream()
            with self._gpu_lock():
                with sleek.cuda.stream(exec_st) if exec_st is not None else contextlib.nullcontext():
                    return self.runner.aux_numpy()
        return {k: v.copy() for k, v in self._last_cpu_aux.items()}

    def _update_scheduled_lr(self) -> None:
        if self.lr_schedule is not None:
            new_lr = float(self.lr_schedule(int(self.optimizer.step_count)))
            if not math.isfinite(new_lr) or new_lr < 0.0:
                raise ValueError(
                    f"Trainer.lr_schedule({self.optimizer.step_count}) returned invalid lr={new_lr!r}"
                )
            if new_lr != float(self.optimizer.lr):
                self.optimizer.set_lr(new_lr)
        elif self.total_steps is not None:
            new_lr = cosine_lr(
                self.optimizer.step_count,
                warmup_steps=self.warmup_steps,
                total_steps=self.total_steps,
                max_lr=self.base_lr,
                min_lr=self.min_lr,
            )
            if new_lr != float(self.optimizer.lr):
                self.optimizer.set_lr(new_lr)

    def _stage_numpy_into_pinned_ring(
        self,
        ring_map: dict[Any, Any],
        stage_key: Any,
        slot: Any,
        src: Any,
        dt_name: str,
    ) -> Any:
        import sleek

        arr = np.asarray(src)
        if tuple(arr.shape) != tuple(slot.shape):
            raise ValueError(f"batch array shape mismatch: expected {tuple(slot.shape)}, got {tuple(arr.shape)}")
        stage = ring_map.get(stage_key)
        if stage is None:
            stage = sleek.empty(slot.shape, dtype=slot.dtype, device="cpu", pin_memory=True)
            ring_map[stage_key] = stage
        if dt_name == "bfloat16":
            dst_u16 = stage.view(sleek.uint16).numpy()
            if arr.dtype == np.uint16:
                np.copyto(dst_u16, np.ascontiguousarray(arr, dtype=np.uint16))
            else:
                np.copyto(dst_u16, f32_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32)))
        else:
            np_dt = _NP_SLOT_DTYPE.get(dt_name)
            dst_np = stage.numpy()
            np.copyto(dst_np, arr.astype(np_dt, copy=False) if np_dt is not None else arr)
        return stage

    def _load_slots_gpu(
        self,
        slot_batch_pairs: Sequence[tuple[dict[str, Any], dict[str, Any], Any]],
    ) -> None:
        """Stage and transfer one or more ``(slot_dict, batch_dict, key_tag)`` pairs using 2-slot double-buffered pinned HtoD staging."""
        import sleek

        batch_dsts: list[Any] = []
        batch_srcs: list[Any] = []
        batch_sizes: list[int] = []
        async_copies: list[tuple[Any, Any]] = []
        fallback_items: list[tuple[Any, Any, str]] = []
        capturing = sleek.cuda.is_capturing()

        ring_idx = self._micro_stage_idx
        ring_map = self._micro_stage_ring[ring_idx]
        ring_ev = self._micro_stage_events[ring_idx]
        used_pinned_stage = False
        waited_ring_ev = False

        for slot_dict, mb, key_tag in slot_batch_pairs:
            for bk, (_, dt_name) in self.batch_specs.items():
                slot = slot_dict[bk]
                src = mb[bk]
                if isinstance(src, sleek.Tensor):
                    if tuple(src.shape) != tuple(slot.shape):
                        raise ValueError(
                            f"batch tensor shape mismatch: expected {tuple(slot.shape)}, got {tuple(src.shape)}"
                        )
                    if src.is_cuda and src.data_ptr() == slot.data_ptr():
                        continue
                    is_fast_src = (
                        (src.is_cuda or src._is_pinned())
                        and src.is_contiguous()
                        and slot.is_contiguous()
                        and src.dtype == slot.dtype
                    )
                    if is_fast_src:
                        nbytes = int(slot.numel()) * int(slot.dtype.itemsize)
                        if nbytes > 0:
                            if self._can_memcpy_batch:
                                batch_dsts.append(slot)
                                batch_srcs.append(src)
                                batch_sizes.append(nbytes)
                            else:
                                async_copies.append((slot, src))
                    else:
                        fallback_items.append((slot, src, dt_name))
                elif slot.is_contiguous() and not capturing:
                    if not waited_ring_ev and ring_ev is not None:
                        ring_ev.synchronize()
                        waited_ring_ev = True
                    stage = self._stage_numpy_into_pinned_ring(ring_map, (key_tag, bk), slot, src, dt_name)
                    used_pinned_stage = True
                    nbytes = int(slot.numel()) * int(slot.dtype.itemsize)
                    if nbytes > 0:
                        if self._can_memcpy_batch:
                            batch_dsts.append(slot)
                            batch_srcs.append(stage)
                            batch_sizes.append(nbytes)
                        else:
                            async_copies.append((slot, stage))
                else:
                    fallback_items.append((slot, src, dt_name))

        if len(batch_dsts) >= 2:
            sleek.cuda.memcpy_batch(batch_dsts, batch_srcs, batch_sizes)
            self._memcpy_batch_loads += 1
        elif len(batch_dsts) == 1:
            batch_dsts[0].copy_(batch_srcs[0], non_blocking=True)

        for dst, src in async_copies:
            dst.copy_(src, non_blocking=True)

        if used_pinned_stage:
            ev = self._micro_stage_events[ring_idx]
            if ev is None:
                ev = sleek.cuda.Event()
                self._micro_stage_events[ring_idx] = ev
            ev.record()
            self._micro_stage_idx = ring_idx ^ 1

        for slot, src, dt_name in fallback_items:
            _copy_into_gpu_slot(slot, src, dt_name)

    def _load_batch_gpu(self, batch: dict[str, Any] | None, *, slot_idx: int | None = None) -> None:
        if batch is None:
            return
        if set(batch) != set(self.batch_specs):
            missing = sorted(set(self.batch_specs) - set(batch))
            extra = sorted(set(batch) - set(self.batch_specs))
            raise ValueError(f"batch keys mismatch (missing={missing}, unexpected={extra})")
        _ = slot_idx
        self._load_slots_gpu([(self.batch_slots, batch, "single")])

    def _load_micro_batches_gpu(self, batches: Sequence[dict[str, Any]]) -> None:
        """Stage and transfer all ``K x n_inputs`` micro-batch tensors into GPU slots in ONE ``memcpy_batch``."""
        expected_keys = set(self.batch_specs)
        for mb_i, mb in enumerate(batches):
            if not isinstance(mb, dict) or set(mb) != expected_keys:
                got_keys = set(mb) if isinstance(mb, dict) else set()
                missing = sorted(expected_keys - got_keys)
                extra = sorted(got_keys - expected_keys)
                raise ValueError(f"micro-batch[{mb_i}] keys mismatch (missing={missing}, unexpected={extra})")
        self._load_slots_gpu(
            [(self.micro_batch_slots[mb_i], mb, ("micro", mb_i)) for mb_i, mb in enumerate(batches)]
        )

    def step(
        self,
        batch: dict[str, Any] | Sequence[dict[str, Any]] | None = None,
        *,
        return_loss: bool = True,
    ) -> float | None:
        """Execute one full optimizer step (``micro_steps=1`` or ``micro_steps>1``) and optionally return scalar loss.

        Pass ``batch=None`` on GPU when inputs were pre-filled directly in ``trainer.batch_slots``
        (``micro_steps=1``) or ``trainer.micro_batch_slots`` (``single_graph_micro_steps=True``).
        Pass ``return_loss=False`` on non-logging steps to execute with zero GPU-to-CPU synchronization.
        """
        if self.micro_steps == 1:
            if batch is not None and not isinstance(batch, dict):
                raise TypeError("when micro_steps == 1, batch must be a dict[str, Tensor | ndarray] or None")
            if self.is_gpu:
                import sleek

                exec_st = self._exec_stream()
                with self._gpu_lock():
                    with sleek.cuda.stream(exec_st) if exec_st is not None else contextlib.nullcontext():
                        self._update_scheduled_lr()
                        self._load_batch_gpu(batch)
                self.runner.train_step()
                if not return_loss:
                    return None
                with self._gpu_lock():
                    with sleek.cuda.stream(exec_st) if exec_st is not None else contextlib.nullcontext():
                        return float(self.runner.loss())
            self._update_scheduled_lr()
            if batch is None:
                raise ValueError("CPU Trainer.step(batch) requires a batch dict")
            inputs = {**self.params, **self.static_inputs, **batch}
            if self.compiled.aux_names:
                loss, grads, aux = self.compiled.run_numpy(inputs, return_aux=True)
                self._last_cpu_aux = aux
            else:
                loss, grads = self.compiled.run_numpy(inputs)
            if self.world_size > 1:
                grads = self._all_reduce_cpu_grads(grads)
            self.optimizer.step(grads)
            if self._post_step_fn is not None:
                self._post_step_fn()
            return float(loss) if return_loss else None

        if self.is_gpu and self.single_graph_micro_steps:
            if batch is not None and (isinstance(batch, dict) or len(batch) != self.micro_steps):
                raise ValueError(
                    f"when micro_steps == {self.micro_steps} and single_graph_micro_steps=True, "
                    f"batch must be a sequence of {self.micro_steps} dicts or None"
                )
            import sleek

            exec_st = self._exec_stream()
            with self._gpu_lock():
                with sleek.cuda.stream(exec_st) if exec_st is not None else contextlib.nullcontext():
                    self._update_scheduled_lr()
                    if batch is not None:
                        self._load_micro_batches_gpu(batch)
            self.runner.full_accum_step()
            if not return_loss:
                return None
            with self._gpu_lock():
                with sleek.cuda.stream(exec_st) if exec_st is not None else contextlib.nullcontext():
                    return float(self.runner.accum_loss())

        if batch is None or isinstance(batch, dict) or len(batch) != self.micro_steps:
            raise ValueError(f"when micro_steps == {self.micro_steps}, batch must be a sequence of {self.micro_steps} dicts")
        if self.is_gpu:
            import sleek

            exec_st = self._exec_stream()
            for mb_i, mb in enumerate(batch):
                with self._gpu_lock():
                    with sleek.cuda.stream(exec_st) if exec_st is not None else contextlib.nullcontext():
                        self._load_batch_gpu(mb, slot_idx=mb_i)
                self.runner.accum_step()
            with self._gpu_lock():
                with sleek.cuda.stream(exec_st) if exec_st is not None else contextlib.nullcontext():
                    self._update_scheduled_lr()
            self.runner.apply_accum()
            if not return_loss:
                return None
            with self._gpu_lock():
                with sleek.cuda.stream(exec_st) if exec_st is not None else contextlib.nullcontext():
                    return float(self.runner.accum_loss())

        total_loss = 0.0
        acc_grads: dict[str, np.ndarray] = {}
        for mb in batch:
            inputs = {**self.params, **self.static_inputs, **mb}
            if self.compiled.aux_names:
                loss, grads, aux = self.compiled.run_numpy(inputs, return_aux=True)
                self._last_cpu_aux = aux
            else:
                loss, grads = self.compiled.run_numpy(inputs)
            total_loss += float(loss)
            for wn, g in grads.items():
                gf64 = _np_to_f64(g)
                if wn not in acc_grads:
                    acc_grads[wn] = gf64.copy()
                else:
                    acc_grads[wn] += gf64
        inv_k = 1.0 / float(self.micro_steps)
        has_active_scaler = self.grad_scaler is not None and self.grad_scaler.enabled
        avg_grads = {
            wn: (
                (g * inv_k).astype(np.float32)
                if (has_active_scaler and np.asarray(self.params[wn]).dtype == np.float16)
                else _f64_to_orig_dtype(g * inv_k, np.asarray(self.params[wn]).dtype)
            )
            for wn, g in acc_grads.items()
        }
        if self.world_size > 1:
            avg_grads = self._all_reduce_cpu_grads(avg_grads)
        self._update_scheduled_lr()
        self.optimizer.step(avg_grads)
        if self._post_step_fn is not None:
            self._post_step_fn()
        return (total_loss / float(self.micro_steps)) if return_loss else None

    def eval_step(
        self,
        batch: dict[str, Any] | None = None,
        *,
        return_aux: bool = False,
    ) -> float | tuple[float, dict[str, np.ndarray]]:
        """Execute forward-only evaluation (captured ``CUDAGraph`` on GPU) without mutating params, grads, LR, or optimizer."""
        if batch is not None and not isinstance(batch, dict):
            raise TypeError("Trainer.eval_step: batch must be a dict[str, Tensor | ndarray] or None")
        if self.is_gpu:
            import sleek

            exec_st = self._exec_stream()
            with self._gpu_lock():
                with sleek.cuda.stream(exec_st) if exec_st is not None else contextlib.nullcontext():
                    self._load_batch_gpu(batch)
                if self.runner.eval_graph is None:
                    self.runner.capture_eval_step(warmup=1)
            self.runner.eval_step()
            with self._gpu_lock():
                with sleek.cuda.stream(exec_st) if exec_st is not None else contextlib.nullcontext():
                    loss_val = float(self.runner.loss())
                    if return_aux:
                        return loss_val, self.runner.aux_numpy()
                    return loss_val
        if batch is None:
            raise ValueError("CPU Trainer.eval_step(batch) requires a batch dict")
        inputs = {**self.params, **self.static_inputs, **batch}
        loss_val, aux = self.compiled.run_forward_numpy(inputs, return_aux=True)
        self._last_cpu_aux = aux
        if return_aux:
            return float(loss_val), {k: v.copy() for k, v in aux.items()}
        return float(loss_val)

    def state_dict(self) -> dict[str, np.ndarray]:
        """Serialize parameters, optimizer state, and optional ``GradScaler`` state into flat NumPy arrays."""
        if self.is_gpu:
            import sleek

            sleek.cuda.synchronize()
        out: dict[str, np.ndarray] = {}
        for nm, val in self.params.items():
            arr, _ = _param_to_host_array(val)
            out[f"param.{nm}"] = arr
        for k, v in self.optimizer.state_dict().items():
            out[f"opt.{k}"] = np.ascontiguousarray(v)
        if self.grad_scaler is not None:
            for k, v in self.grad_scaler.state_dict().items():
                out[f"grad_scaler.{k}"] = np.ascontiguousarray(v)
        return out

    def load_state_dict(self, state: Mapping[str, np.ndarray]) -> None:
        """Restore parameters, optimizer state, and optional ``GradScaler`` state in-place (CUDAGraph-safe)."""
        for nm, target in self.params.items():
            pk = f"param.{nm}"
            if pk not in state:
                raise ValueError(f"Trainer.load_state_dict: missing parameter {pk!r}")
            _copy_host_array_into_param(target, np.asarray(state[pk]), name=nm)
        opt_state = {k[4:]: np.asarray(v) for k, v in state.items() if k.startswith("opt.")}
        if opt_state:
            self.optimizer.load_state_dict(opt_state)
        if self.grad_scaler is not None:
            gs_state = {k[12:]: np.asarray(v) for k, v in state.items() if k.startswith("grad_scaler.")}
            if gs_state:
                self.grad_scaler.load_state_dict(gs_state)
        if self.is_gpu:
            import sleek

            sleek.cuda.synchronize()

    def save(self, path: str | Path, *, meta: dict[str, Any] | None = None) -> Path:
        """Save parameters and optimizer state into a zero-pickle ``.npz`` checkpoint."""
        return save_checkpoint(path, self.params, self.optimizer, meta=meta)

    def load(self, path: str | Path) -> dict[str, Any]:
        """Restore parameters and optimizer state in-place (preserving captured ``CUDAGraph`` addresses)."""
        return load_checkpoint(path, self.params, self.optimizer)

    def reset_weights(
        self,
        params: Mapping[str, Any],
        *,
        reset_optimizer: bool = True,
        lr: float | None = None,
        lr_schedule: Callable[[int], float] | None = None,
        seed: int | None = None,
    ) -> None:
        """Load fresh parameter values in-place and optionally reset optimizer state without recapturing ``CUDAGraph``.

        Preserves every persistent device buffer address so repeated seeds or sweeps reuse the
        existing compiled kernels, slab arena, and captured ``CUDAGraph`` with zero re-trace or
        re-capture overhead. Updates ``base_lr`` when ``lr`` is given (preventing built-in
        ``cosine_lr`` from clobbering it on step 0), optionally swaps ``lr_schedule`` and updates
        device stochastic-rounding ``seed`` in-place, zeros accumulated gradients (``micro_steps > 1``),
        and zeros persistent GPU ``loss`` / ``grads`` / ``aux`` buffers.
        """
        if set(params) != set(self.params):
            missing = sorted(set(self.params) - set(params))
            extra = sorted(set(params) - set(self.params))
            raise ValueError(f"Trainer.reset_weights: parameter key mismatch (missing={missing}, unexpected={extra})")
        if lr_schedule is not None and not callable(lr_schedule):
            raise TypeError(
                f"Trainer.reset_weights: lr_schedule must be callable(step: int) -> float or None, "
                f"got {type(lr_schedule).__name__}"
            )
        if lr_schedule is not None:
            self.lr_schedule = lr_schedule
        if lr is not None:
            self.base_lr = float(lr)

        set_seed_fn = getattr(self.optimizer, "set_seed", None)
        if self.is_gpu:
            import sleek

            exec_st = self._exec_stream()
            with self._gpu_lock():
                with sleek.cuda.stream(exec_st) if exec_st is not None else contextlib.nullcontext():
                    for nm, dst in self.params.items():
                        _copy_into_gpu_slot(dst, params[nm], str(dst.dtype.name))
                    if self.runner is not None:
                        self.runner.loss_tensor().fill_(0.0)
                        for g in self.runner.grads().values():
                            g.fill_(0.0)
                        protected = set(self.params) | set(self.static_inputs) | set(self.batch_slots)
                        for aux_tname in set(self.compiled.aux_names.values()):
                            if aux_tname not in protected and aux_tname in self.runner.ctx:
                                t = self.runner.ctx[aux_tname]
                                t.fill_(0 if str(t.dtype.name).startswith(("int", "uint", "bool")) else 0.0)
                        if self.micro_steps > 1 and getattr(self.runner, "_accum_arena", None) is not None:
                            self.runner.zero_accum()
                    if seed is not None and callable(set_seed_fn):
                        set_seed_fn(int(seed))
                    if reset_optimizer:
                        self.optimizer.reset_state()
                        self.optimizer.set_lr(self.base_lr)
                        if self.grad_scaler is not None:
                            self.grad_scaler.reset()
                    elif lr is not None:
                        self.optimizer.set_lr(self.base_lr)
                sleek.cuda.synchronize()
        else:
            for nm, dst in self.params.items():
                src_arr = np.asarray(params[nm])
                if tuple(src_arr.shape) != tuple(dst.shape):
                    raise ValueError(
                        f"Trainer.reset_weights: param {nm!r} shape {src_arr.shape} != expected {tuple(dst.shape)}"
                    )
                if dst.dtype == np.uint16 and src_arr.dtype != np.uint16:
                    dst.reshape(-1)[:] = f32_to_bf16_u16(src_arr.astype(np.float32, copy=False).reshape(-1))
                else:
                    dst[...] = src_arr.astype(dst.dtype, copy=False)
            if seed is not None and callable(set_seed_fn):
                set_seed_fn(int(seed))
            if reset_optimizer:
                self.optimizer.reset_state()
                self.optimizer.set_lr(self.base_lr)
                if self.grad_scaler is not None:
                    self.grad_scaler.reset()
            elif lr is not None:
                self.optimizer.set_lr(self.base_lr)
        self._last_cpu_aux = {}

    def liveness_report(self) -> LivenessReport:
        """Return the plan-time ``LivenessReport`` answering why each transient tensor is alive."""
        if self.runner is not None:
            return self.runner.slab_plan.liveness_report(
                specs=self.runner.runner.graph.specs,
                checkpoint_regions=self.compiled.checkpoint_regions,
            )
        return self.compiled.liveness_report()

    def verify_graph_parity(
        self,
        batch: dict[str, Any] | None = None,
        *,
        strict: bool = True,
    ):
        """Verify 0-bit-diff parity between eager ``fwd+bwd`` and captured ``CUDAGraph`` replay on GPU."""
        if not self.is_gpu or self.runner is None:
            raise RuntimeError("Trainer.verify_graph_parity() requires a CUDA Trainer")
        if batch is not None:
            self._load_batch_gpu(batch)
        return self.runner.verify_graph_parity(strict=strict)

    @classmethod
    def spec(cls, **shape: Any) -> Any:
        """Return a minimal L1 :class:`sleek.memory.Layout` describing this trainer's named state regions."""
        from ..memory import Layout

        if not shape:
            return Layout([("state", ())])
        groups: list[tuple[str, tuple[tuple[str, tuple[int, ...]], ...]]] = []
        for k, v in shape.items():
            name = str(k)
            if isinstance(v, (list, tuple)):
                dims = tuple(v)
            elif isinstance(v, int) and not isinstance(v, bool):
                dims = (v,)
            else:
                raise ValueError(
                    f"Trainer.spec({name}=...): expected a positive int or shape tuple, got {v!r}"
                )
            groups.append((name, ((name, dims),)))
        return Layout(groups)

    def bind(self, region: Any) -> None:
        """Record an externally allocated L1 :class:`sleek.memory.Region` associated with this trainer."""
        self._bound_region = region

    @classmethod
    def plan_memory(
        cls,
        loss_fn: Callable[..., Var | tuple[Var, Mapping[str, Var]]],
        *,
        param_specs: dict[str, tuple[tuple[int, ...], Any]],
        batch_specs: dict[str, tuple[tuple[int, ...], Any]] | None = None,
        batch: dict[str, tuple[tuple[int, ...], Any]] | None = None,
        static_specs: dict[str, tuple[tuple[int, ...], Any]] | None = None,
        device: str | dict[str, Any] = "b200",
        master_weights: bool = True,
        stochastic_rounding: bool = False,
        optimizer: str | Any = "adamw",
        optimizer_state_bytes_per_param: float | None = None,
        param_lr_scales: Mapping[str, float] | None = None,
        param_wd_scales: Mapping[str, float] | None = None,
        max_grad_norm: float | None = None,
        micro_steps: int = 1,
        single_graph_micro_steps: bool = _UNSET,
        world_size: int = 1,
        allow_unused_params: bool = False,
        optimize: bool = True,
        act_grad_dtype: str | None = "float32",
        grad_scaler: GradScaler | bool | None = None,
        enable_pdl: bool = _UNSET,
        attn_nondet_dq: bool = _UNSET,
        attn_fwd_cta_group: int | None = _UNSET,
        attn_bwd_persistent: bool | None = _UNSET,
        locality_domain: int | None = _UNSET,
        green_ctx: Any = _UNSET,
        numa_bind: bool | str = _UNSET,
        runtime_config: TrainerRuntimeConfig | None = None,
        reserve_bytes: int = 512 << 20,
        target: str | None = None,
        name: str | None = None,
    ) -> dict[str, Any]:
        """Pure-CPU, $0.00 hero-run VRAM predictor for a ``Trainer`` configuration on a target Blackwell GPU.

        Traces ``loss_fn`` on CPU, runs the exact GPU-lowered static ``SlabPlan`` and ``LivenessReport``
        (including ``_lce_buf``, FA4 ``_attn_*``, MXFP8 ``_mx8_*``, Split-K ``_dwsk_*``, and norm/colsum
        scratches without compiling kernels or touching CUDA), optimizer arena bytes, optional
        gradient-accumulation arena bytes, optional static FP32 DDP bucket bytes, persistent
        params/grads/batch/static bytes, and ``cuda_graph_private_pool_bytes = 0``, and checks
        headroom against ``device`` (a ``memory_plan.device_preset(...)`` name such as ``"b200"`` /
        ``"b300"`` or a ``device_record()`` dict).
        """
        if batch is not None and batch_specs is not None:
            raise ValueError("Trainer.plan_memory: pass either batch= or batch_specs=, not both")
        raw_batch = batch if batch is not None else batch_specs
        if raw_batch is None:
            raise TypeError("Trainer.plan_memory: missing required argument batch= (or batch_specs=)")
        param_specs = normalize_specs(param_specs) or {}
        batch_specs = normalize_specs(raw_batch) or {}
        static_specs = normalize_specs(static_specs)
        if isinstance(optimizer, OptimizerConfig):
            master_weights = optimizer.master_weights
            stochastic_rounding = bool(optimizer.stochastic_rounding)
            param_lr_scales = optimizer.param_lr_scales
            optimizer = optimizer.kind

        from .. import memory_plan

        if not param_specs:
            raise ValueError("Trainer.plan_memory requires non-empty param_specs")
        k_steps = int(micro_steps)
        if k_steps < 1:
            raise ValueError(f"micro_steps must be >= 1, got {k_steps}")
        ws = int(world_size)
        if isinstance(world_size, bool) or ws < 1:
            raise ValueError(f"world_size must be >= 1, got {world_size!r}")
        rt = _resolve_runtime_options(
            runtime_config=runtime_config,
            enable_pdl=enable_pdl,
            attn_nondet_dq=attn_nondet_dq,
            attn_fwd_cta_group=attn_fwd_cta_group,
            attn_bwd_persistent=attn_bwd_persistent,
            single_graph_micro_steps=single_graph_micro_steps,
            locality_domain=locality_domain,
            green_ctx=green_ctx,
            numa_bind=numa_bind,
        )
        eff_enable_pdl = bool(rt["enable_pdl"])
        eff_nondet_dq = bool(rt["attn_nondet_dq"])
        eff_fwd_cg = rt["attn_fwd_cta_group"]
        eff_bwd_pers = rt["attn_bwd_persistent"]
        eff_sg_ms = bool(rt["single_graph_micro_steps"])
        static_map = {k: (tuple(int(d) for d in sh), str(dt)) for k, (sh, dt) in (static_specs or {}).items()}
        p_specs = {k: (tuple(int(d) for d in sh), str(dt)) for k, (sh, dt) in param_specs.items()}
        b_specs = {k: (tuple(int(d) for d in sh), str(dt)) for k, (sh, dt) in batch_specs.items()}
        if (
            not isinstance(optimizer, str)
            and not isinstance(optimizer, type)
            and (param_lr_scales is not None or param_wd_scales is not None)
        ):
            raise ValueError(
                "Trainer.plan_memory: param_lr_scales / param_wd_scales cannot be passed alongside "
                "a custom pre-instantiated optimizer"
            )
        _normalize_param_scales(
            tuple(p_specs.keys()),
            param_lr_scales=param_lr_scales,
            param_wd_scales=param_wd_scales,
            name="Trainer.plan_memory",
        )
        _traced_loss, specs, argnums = _bind_loss_fn(
            loss_fn,
            param_specs=p_specs,
            batch_specs=b_specs,
            static_specs=static_map,
        )

        eff_act_grad_dt = "float32" if act_grad_dtype is None else str(getattr(act_grad_dtype, "name", act_grad_dtype))
        if eff_act_grad_dt not in ("float32", "bfloat16", "float16"):
            raise ValueError(
                f"Trainer.plan_memory: act_grad_dtype must be 'float32', 'bfloat16', or 'float16', got {act_grad_dtype!r}"
            )
        eff_scaler = _normalize_grad_scaler(grad_scaler, context="Trainer.plan_memory")
        has_active_scaler = eff_scaler is not None and eff_scaler.enabled
        compiled = build_autograd_step(
            _traced_loss,
            specs=specs,
            argnums=argnums,
            name=name or getattr(loss_fn, "__name__", "train_step"),
            optimize=optimize,
            act_grad_dtype=eff_act_grad_dt,
        )
        if compiled.unused_wrt_names and not allow_unused_params:
            raise ValueError(
                f"Trainer.plan_memory: parameter(s) do not contribute to traced loss: "
                f"{list(compiled.unused_wrt_names)}"
            )

        dev_rec = memory_plan.device_preset(device) if isinstance(device, str) else dict(device)
        plan_target = str(target) if target is not None else _target_from_device_record(dev_rec)
        plan_sms = int(dev_rec["multi_processor_count"]) if dev_rec.get("multi_processor_count") else None
        extra_attn_kw: dict[str, Any] = {}
        if eff_nondet_dq:
            extra_attn_kw["attn_nondet_dq"] = True
        if eff_fwd_cg is not None:
            extra_attn_kw["attn_fwd_cta_group"] = int(eff_fwd_cg)
        if eff_bwd_pers is not None:
            extra_attn_kw["attn_bwd_persistent"] = bool(eff_bwd_pers)
        if "enable_pdl" in inspect.signature(plan_step_gpu_slabs).parameters:
            extra_attn_kw["enable_pdl"] = eff_enable_pdl
        gpu_sg, plan = plan_step_gpu_slabs(compiled, target=plan_target, num_sms=plan_sms, **extra_attn_kw)
        sg_specs = gpu_sg.specs
        total_param_elems = sum(int(math.prod(sh)) if sh else 1 for sh, _dt in p_specs.values())
        opt_kind: str | None = optimizer.strip().lower() if isinstance(optimizer, str) else None
        if optimizer_state_bytes_per_param is not None:
            sc_bytes = StaticArenaOptimizer.estimate_scalar_and_clip_bytes(
                p_specs, max_grad_norm=max_grad_norm, has_step_u32=True, has_grad_scaler=has_active_scaler
            )
            opt_b = int(math.ceil(float(optimizer_state_bytes_per_param) * total_param_elems)) + sc_bytes
        elif not isinstance(optimizer, str):
            if not isinstance(optimizer, type) and hasattr(optimizer, "state_bytes"):
                opt_b = int(optimizer.state_bytes)
            elif hasattr(optimizer, "estimate_state_bytes") and callable(optimizer.estimate_state_bytes):
                opt_b = int(optimizer.estimate_state_bytes(p_specs, max_grad_norm=max_grad_norm))
            elif hasattr(optimizer, "bytes_per_param") and not isinstance(optimizer.bytes_per_param, property):
                sc_bytes = StaticArenaOptimizer.estimate_scalar_and_clip_bytes(
                    p_specs, max_grad_norm=max_grad_norm, has_step_u32=True, has_grad_scaler=has_active_scaler
                )
                opt_b = int(math.ceil(float(optimizer.bytes_per_param) * total_param_elems)) + sc_bytes
            else:
                raise TypeError(
                    "Trainer.plan_memory: custom optimizer must provide .state_bytes, "
                    ".estimate_state_bytes(param_specs, max_grad_norm=...), or pass "
                    "optimizer_state_bytes_per_param"
                )
        elif opt_kind == "adamw_sr":
            opt_b = AdamW.estimate_state_bytes(
                p_specs,
                master_weights=False,
                max_grad_norm=max_grad_norm,
                stochastic_rounding=True,
                has_grad_scaler=has_active_scaler,
            )
        elif opt_kind == "adamw":
            opt_b = AdamW.estimate_state_bytes(
                p_specs,
                master_weights=master_weights,
                max_grad_norm=max_grad_norm,
                stochastic_rounding=stochastic_rounding,
                has_grad_scaler=has_active_scaler,
            )
        else:
            raise ValueError(
                f"Trainer.plan_memory: unknown optimizer {optimizer!r}; expected 'adamw', 'adamw_sr', "
                "a StaticArenaOptimizer instance/class, or pass optimizer_state_bytes_per_param"
            )
        accum_b = 0
        if k_steps > 1:
            acc_items = [(wn, tuple(int(d) for d in sg_specs[f"d_{wn}"].shape)) for wn in compiled.wrt_names]
            accum_b = int(Layout([("accum", acc_items)], align=16).total) * 4
        ddp_b = estimate_ddp_bucket_bytes(sg_specs, compiled.wrt_names, ws)
        gs_b = GRAD_SCALER_ARENA_BYTES if has_active_scaler else 0

        extra_batch_b = (
            (k_steps - 1) * sum(sg_specs[k].nbytes for k in b_specs)
            if (eff_sg_ms and k_steps > 1)
            else 0
        )
        breakdown = _compute_vram_breakdown(
            sg_specs=sg_specs,
            plan=plan,
            compiled=compiled,
            param_keys=tuple(p_specs.keys()),
            static_keys=tuple(static_map.keys()),
            batch_keys=tuple(b_specs.keys()),
            opt_bytes=opt_b,
            accum_bytes=accum_b,
            ddp_bucket_bytes=ddp_b,
            extra_batch_slots_bytes=extra_batch_b,
            grad_scaler_bytes=gs_b,
        )
        dev_total = int(dev_rec["total_memory"])
        usable = max(0, dev_total - int(reserve_bytes))
        headroom = usable - breakdown["total_accounted_bytes"]
        live_rep = plan.liveness_report(
            specs=sg_specs,
            checkpoint_regions=compiled.checkpoint_regions,
        )
        plan_warnings: list[str] = list(getattr(compiled, "warnings", ()))
        if optimizer_state_bytes_per_param is None and opt_kind in ("adamw", "adamw_sr"):
            eff_mw = False if opt_kind == "adamw_sr" else bool(master_weights)
            eff_sr = True if opt_kind == "adamw_sr" else bool(stochastic_rounding)
            if not eff_mw:
                if not eff_sr:
                    bf16_params = [k for k, (_sh, dt_nm) in p_specs.items() if dt_nm == "bfloat16"]
                    if bf16_params:
                        plan_warnings.append(
                            f"BF16 parameter(s) [{', '.join(bf16_params[:4])}] with optimizer='adamw' and "
                            "master_weights=False requires stochastic_rounding=True (optimizer='adamw_sr') "
                            "or master_weights=True to avoid silent BF16 weight stalling."
                        )
                f16_params = [k for k, (_sh, dt_nm) in p_specs.items() if dt_nm == "float16"]
                if f16_params:
                    plan_warnings.append(
                        f"FP16 parameter(s) [{', '.join(f16_params[:4])}] with optimizer={opt_kind!r} and "
                        "master_weights=False will silently underflow small updates (< 2^-11 * |w|) "
                        "(weight stalling); pass master_weights=True (recommended with grad_scaler=True)."
                    )
        return {
            "name": compiled.name,
            "device": str(dev_rec["name"]),
            "device_total_memory": dev_total,
            "reserve_bytes": int(reserve_bytes),
            "micro_steps": k_steps,
            "single_graph_micro_steps": bool(eff_sg_ms and k_steps > 1),
            "enable_pdl": eff_enable_pdl,
            "world_size": ws,
            "act_grad_dtype": eff_act_grad_dt,
            "grad_scaler": bool(has_active_scaler),
            "slab_bytes_by_pool": dict(plan.slab_bytes),
            **breakdown,
            "headroom_bytes": headroom,
            "fits": headroom >= 0,
            "liveness_report": live_rep,
            "warnings": plan_warnings,
        }

    def graph_info(self) -> dict[str, Any]:
        """Return captured ``CUDAGraph`` node counts, PDL edge counts, and per-graph metadata."""
        graphs: dict[str, Any] = {}
        graph_nodes: int | None = None
        pdl_edges = 0
        has_graph = False
        if self.runner is not None:
            if self.runner.train_graph is not None:
                td = self.runner.train_graph.to_dict()
                graphs["train"] = td
                graph_nodes = int(td["nodes"])
                pdl_edges = int(td.get("pdl_edges", 0))
                has_graph = True
            elif self.runner.full_accum_graph is not None:
                fd = self.runner.full_accum_graph.to_dict()
                graphs["full_accum"] = fd
                graph_nodes = int(fd["nodes"])
                pdl_edges = int(fd.get("pdl_edges", 0))
                has_graph = True
            elif self.runner.accum_graph is not None and self.runner.apply_graph is not None:
                ad = self.runner.accum_graph.to_dict()
                pd = self.runner.apply_graph.to_dict()
                graphs["accum"] = ad
                graphs["apply"] = pd
                graph_nodes = int(ad["nodes"]) + int(pd["nodes"])
                pdl_edges = int(ad.get("pdl_edges", 0)) + int(pd.get("pdl_edges", 0))
                wq_g = getattr(self.runner, "weight_quant_graph", None)
                if wq_g is not None:
                    wd = wq_g.to_dict()
                    graphs["weight_quant"] = wd
                    graph_nodes += int(wd["nodes"])
                    pdl_edges += int(wd.get("pdl_edges", 0))
                has_graph = True
            if self.runner.eval_graph is not None:
                graphs["eval"] = self.runner.eval_graph.to_dict()
        return {
            "cuda_graph": has_graph,
            "enable_pdl": self.enable_pdl,
            "graph_nodes": graph_nodes,
            "pdl_edges": pdl_edges,
            "graphs": graphs,
        }

    def summary(self) -> dict[str, Any]:
        """Return a 100%-accounted summary of backend, VRAM components, static slabs, and graph configuration."""
        plan = self.runner.slab_plan if self.runner is not None else self.compiled.slab_plan
        sg_specs = self.runner.runner.graph.specs if self.runner is not None else self.compiled.step_graph.specs
        accum_b = 0
        if self.runner is not None and self.runner._accum_arena is not None:
            accum_b = int(self.runner._accum_arena.storage("acc").numel()) * 4
        elif self.micro_steps > 1 and not self.is_gpu:
            accum_b = sum(int(self.params[wn].size) * 8 for wn in self.compiled.wrt_names)
        ddp_b = (
            int(self.runner.ddp_bucket_bytes)
            if self.runner is not None
            else estimate_ddp_bucket_bytes(sg_specs, self.compiled.wrt_names, self.world_size)
        )
        ddp_vmm_b = (
            int(getattr(self.dist_group, "aligned_size", 0))
            if (self.is_gpu and self.dist_backend == "multimem" and self.dist_group is not None)
            else 0
        )
        gi = self.graph_info()
        graph_nodes: int | None = gi["graph_nodes"]
        has_graph = bool(gi["cuda_graph"])
        pdl_edges = int(gi["pdl_edges"])
        extra_batch_b = (
            (self.micro_steps - 1) * sum(sg_specs[k].nbytes for k in self.batch_specs)
            if (self.is_gpu and self.single_graph_micro_steps and self.micro_steps > 1)
            else 0
        )
        has_active_scaler = self.grad_scaler is not None and self.grad_scaler.enabled
        gs_b = GRAD_SCALER_ARENA_BYTES if has_active_scaler else 0
        breakdown = _compute_vram_breakdown(
            sg_specs=sg_specs,
            plan=plan,
            compiled=self.compiled,
            param_keys=tuple(self.params.keys()),
            static_keys=tuple(self.static_inputs.keys()),
            batch_keys=tuple(self.batch_specs.keys()),
            opt_bytes=int(self.optimizer.state_bytes),
            accum_bytes=accum_b,
            ddp_bucket_bytes=ddp_b,
            extra_batch_slots_bytes=extra_batch_b,
            grad_scaler_bytes=gs_b,
        )
        return {
            "name": self.compiled.name,
            "backend": "cuda" if self.is_gpu else "cpu",
            "micro_steps": self.micro_steps,
            "single_graph_micro_steps": bool(self.is_gpu and self.single_graph_micro_steps),
            "hoisted_mx8_weights": (
                bool(getattr(self.runner, "hoisted_mx8_weights", False)) if self.runner is not None else False
            ),
            "grad_accum_launches_per_micro": (
                int(self.runner.grad_accum_launches_per_micro) if self.runner is not None else 0
            ),
            "grad_scale_launches": int(self.runner.grad_scale_launches) if self.runner is not None else 0,
            "uses_fused_grad_scale": bool(self.runner.uses_fused_grad_scale) if self.runner is not None else False,
            "world_size": self.world_size,
            "rank": self.rank,
            "dist_backend": self.dist_backend,
            "step_count": self.step_count,
            "lr": self.lr,
            "grad_scaler": bool(has_active_scaler),
            **breakdown,
            "ddp_vmm_aligned_bytes": ddp_vmm_b,
            "cuda_graph": has_graph,
            "graph_nodes": graph_nodes,
            "act_grad_dtype": self.act_grad_dtype,
            "enable_pdl": self.enable_pdl,
            "pdl_edges": pdl_edges,
            "numa_binding": self.numa_binding.to_dict() if self.numa_binding is not None else None,
            "green_ctx": (
                self.green_ctx.to_dict()
                if (self.green_ctx is not None and hasattr(self.green_ctx, "to_dict"))
                else None
            ),
            "warnings": list(self.warnings),
        }

    def export_chrome_trace(
        self,
        path: str | Path,
        *,
        profile: bool = True,
        warmup: int = 2,
        iters: int = 5,
    ) -> Path:
        """Export a zero-PyTorch Perfetto / Chrome trace for this ``Trainer`` (GPU timed or CPU plan)."""
        if self.is_gpu and self.runner is not None:
            return self.runner.export_chrome_trace(path, profile=profile, warmup=warmup, iters=iters)

        plan = self.compiled.slab_plan
        live_rep = self.compiled.liveness_report()
        tb = ChromeTraceBuilder(f"Sleek Trainer({self.compiled.name})")
        tb.add_thread(1, "Static Schedule (CPU Plan)")
        tb.add_thread(2, "Static Slab VRAM")
        for idx, op in enumerate(plan.schedule):
            ts_us = float(idx) * 10.0
            tb.add_duration(
                f"{op.phase}/{op.block.name}",
                cat=op.phase,
                tid=1,
                ts_us=ts_us,
                dur_us=10.0,
                args={
                    "index": idx,
                    "reads": list(op.reads),
                    "writes": list(op.writes),
                    "region": op.block.region,
                },
            )
            live_b = sum(e.nbytes for e in live_rep.entries if e.birth <= idx <= e.death)
            tb.add_vram_counter(tid=2, ts_us=ts_us, live_bytes=int(live_b), op=op.block.name)
        tb.set_other_data("trainer", self.summary())
        return tb.write(path)

    def explain(self) -> str:
        """Human- and agent-readable summary of backend, 100%-accounted VRAM, and captured graph nodes."""
        s = self.summary()
        nodes_s = f", graph_nodes={s['graph_nodes']}" if s["graph_nodes"] is not None else ""
        pdl_s = f", pdl_edges={s['pdl_edges']}" if (s.get("pdl_edges", 0) > 0 or self.enable_pdl) else ""
        regs_s = f", regions={s['checkpoint_regions']}" if s["checkpoint_regions"] else ""
        dist_s = (
            f", world_size={s['world_size']}, rank={s['rank']}, dist={s['dist_backend']}"
            if s["world_size"] > 1 or s["dist_backend"] is not None
            else f", world_size={s['world_size']}, rank={s['rank']}"
        )
        aux_s = f", aux={s['aux_bytes']:,} B" if s.get("aux_bytes", 0) > 0 else ""
        lines = [
            f"Trainer({s['name']!r}, backend={s['backend']}, micro_steps={s['micro_steps']}, "
            f"step={s['step_count']}, lr={s['lr']:g}, cuda_graph={s['cuda_graph']}{nodes_s}{pdl_s}{regs_s}{dist_s})",
            f"  total VRAM  : {s['total_accounted_bytes']:,} B ({s['total_accounted_bytes'] / (1 << 20):.3f} MiB) "
            f"| graph_private_pool=0 B",
            f"  breakdown   : params={s['params_bytes']:,} B, grads={s['grads_bytes']:,} B, "
            f"slab={s['slab_peak_bytes']:,} B ({s['slab_savings_pct']}% vs {s['slab_naive_bytes']:,} B naive), "
            f"opt={s['optimizer_state_bytes']:,} B, accum={s['accum_arena_bytes']:,} B, "
            f"ddp_bucket={s['ddp_bucket_bytes']:,} B, "
            f"batch+static={s['batch_slots_bytes'] + s['static_inputs_bytes']:,} B{aux_s}",
        ]
        for w in self.warnings:
            lines.append(f"  WARN        : {w}")
        return "\n".join(lines)
