# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Ergonomic zero-PyTorch ``Trainer`` wrapping ``value_and_grad``, static slabs, ``AdamW``, and checkpoints."""
from __future__ import annotations

import contextlib
import inspect
import math
import weakref
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .._cuda_trace import ChromeTraceBuilder
from .._dtype import by_name as _dtype_by_name, f32_to_bf16_u16
from ..arena import Layout
from ..dsl._core.graph.slabs import LivenessReport
from ._checkpoint import load_checkpoint, save_checkpoint
from ._compiled import AutogradStep
from ._ddp import (
    _f64_to_orig_dtype,
    _np_to_f64,
    dist_backend_name,
    estimate_ddp_bucket_bytes,
    validate_dist_group,
)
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


def _copy_into_gpu_slot(slot: Any, src: Any, dt_name: str) -> None:
    import sleek

    if isinstance(src, sleek.Tensor):
        if tuple(src.shape) != tuple(slot.shape):
            raise ValueError(f"batch tensor shape mismatch: expected {tuple(slot.shape)}, got {tuple(src.shape)}")
        if src.is_cuda and src.data_ptr() == slot.data_ptr():
            return
        slot.copy_(src)
        return

    arr = np.asarray(src)
    if tuple(arr.shape) != tuple(slot.shape):
        raise ValueError(f"batch array shape mismatch: expected {tuple(slot.shape)}, got {tuple(arr.shape)}")
    if dt_name == "bfloat16":
        if arr.dtype == np.uint16:
            host = sleek.from_numpy(np.ascontiguousarray(arr, dtype=np.uint16)).view(sleek.bfloat16).view(*slot.shape)
        else:
            host = sleek.from_numpy(f32_to_bf16_u16(arr)).view(sleek.bfloat16).view(*slot.shape)
    else:
        host = sleek.from_numpy(np.ascontiguousarray(arr))
    slot.copy_(host)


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
) -> dict[str, Any]:
    """Compute the canonical 100%-accounted VRAM breakdown shared by ``Trainer.plan_memory`` and ``summary``."""
    planned = int(plan.planned_transient_bytes)
    naive = int(plan.naive_transient_bytes)
    params_b = sum(sg_specs[k].nbytes for k in param_keys)
    grads_b = sum(sg_specs[f"d_{wn}"].nbytes for wn in compiled.wrt_names)
    loss_b = sg_specs[compiled.loss_name].nbytes
    static_b = sum(sg_specs[k].nbytes for k in static_keys)
    batch_b = sum(sg_specs[k].nbytes for k in batch_keys)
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
    total_b = int(plan.persistent_bytes) + planned + opt_b + accum_b + ddp_b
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
        "cuda_graph_private_pool_bytes": 0,
        "total_accounted_bytes": total_b,
        "checkpoint_regions": [r.name for r in compiled.checkpoint_regions],
    }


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
        batch_specs: dict[str, tuple[tuple[int, ...], str]],
        static_inputs: dict[str, Any] | None = None,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        param_lr_scales: Mapping[str, float] | None = None,
        param_wd_scales: Mapping[str, float] | None = None,
        max_grad_norm: float | None = None,
        master_weights: bool = True,
        stochastic_rounding: bool | None = None,
        optimizer: str | Any = "adamw",
        optimizer_kwargs: dict[str, Any] | None = None,
        warmup_steps: int = 0,
        total_steps: int | None = None,
        min_lr: float = 0.0,
        lr_schedule: Callable[[int], float] | None = None,
        micro_steps: int = 1,
        device: str | None = None,
        target: str | None = None,
        locality_domain: int | None = None,
        strict_ctx: bool = True,
        poison_freed: bool = False,
        allow_spill: bool = False,
        allow_unused_params: bool = False,
        optimize: bool = True,
        post_step_fn: Callable[[], None] | None = None,
        dist_group: Any = None,
        broadcast_init: bool = True,
        name: str | None = None,
    ) -> None:
        if not params:
            raise ValueError("Trainer requires a non-empty params dict")
        k_steps = int(micro_steps)
        if k_steps < 1:
            raise ValueError(f"micro_steps must be >= 1, got {k_steps}")
        if total_steps is not None and int(total_steps) < 1:
            raise ValueError(f"total_steps must be >= 1 when set, got {total_steps}")
        if lr_schedule is not None and not callable(lr_schedule):
            raise TypeError(f"Trainer: lr_schedule must be callable(step: int) -> float or None, got {type(lr_schedule).__name__}")

        self.rank, self.world_size = validate_dist_group(dist_group)
        self.dist_group: Any = dist_group
        self.dist_backend: str | None = dist_backend_name(dist_group)

        static_map = dict(static_inputs or {})

        gpu_flags = {_is_gpu_tensor(v) for v in params.values()}
        if len(gpu_flags) > 1:
            raise ValueError("all params must live on the same backend (all CUDA sleek.Tensor or all CPU np.ndarray)")
        self.is_gpu: bool = next(iter(gpu_flags))
        self.locality_domain: int | None = locality_domain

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
        self.base_lr: float = float(lr)
        self.min_lr: float = float(min_lr)
        self.warmup_steps: int = int(warmup_steps)
        self.total_steps: int | None = int(total_steps) if total_steps is not None else None
        self.lr_schedule: Callable[[int], float] | None = lr_schedule
        self._last_cpu_aux: dict[str, np.ndarray] = {}

        self.compiled: AutogradStep = build_autograd_step(
            _traced_loss,
            specs=specs,
            argnums=argnums,
            name=name or getattr(loss_fn, "__name__", "train_step"),
            optimize=optimize,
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
                if param_lr_scales is not None or param_wd_scales is not None:
                    raise ValueError(
                        "Trainer: param_lr_scales / param_wd_scales cannot be passed alongside a custom "
                        "optimizer instance or factory; configure per-parameter scales on the optimizer directly"
                    )
                if isinstance(optimizer, type) or (
                    callable(optimizer) and not isinstance(optimizer, StaticArenaOptimizer) and not hasattr(optimizer, "step")
                ):
                    self.optimizer = optimizer(self.params)
                else:
                    self.optimizer = optimizer

        diag_warnings: list[str] = list(getattr(self.compiled, "warnings", ()))
        if broadcast_skipped_warning is not None:
            diag_warnings.append(broadcast_skipped_warning)
        if isinstance(self.optimizer, AdamW) and (not self.optimizer.master_weights) and (not self.optimizer.stochastic_rounding):
            bf16_params = [k for k, (_sh, dt_nm) in p_specs.items() if dt_nm == "bfloat16"]
            if bf16_params:
                shown = ", ".join(bf16_params[:4]) + ("..." if len(bf16_params) > 4 else "")
                diag_warnings.append(
                    f"BF16 parameter(s) [{shown}] configured with AdamW(master_weights=False, "
                    "stochastic_rounding=False): small updates (< 2^-8 * |w|) will silently underflow to zero "
                    "under round-to-nearest-even (weight stalling). Pass stochastic_rounding=True "
                    "(optimizer='adamw_sr') or master_weights=True."
                )
        self.warnings: tuple[str, ...] = tuple(diag_warnings)

        self.batch_slots: dict[str, Any] = {}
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

                persistent: dict[str, Any] = {}
                persistent.update(self.params)
                persistent.update(self.static_inputs)
                persistent.update(self.batch_slots)
                self.runner = self.compiled.compile_gpu(
                    persistent,
                    device=dev,
                    target=target,
                    strict_ctx=strict_ctx,
                    poison_freed=poison_freed,
                    allow_spill=allow_spill,
                    locality_domain=self.locality_domain,
                )
            if self.micro_steps == 1:
                self.runner.capture_train_step(
                    self.optimizer, post_step_fn=self._post_step_fn, dist_group=self.dist_group
                )
            else:
                self.runner.capture_accum_step(
                    self.optimizer,
                    micro_steps=self.micro_steps,
                    post_step_fn=self._post_step_fn,
                    dist_group=self.dist_group,
                )

    def _gpu_lock(self):
        lock = getattr(self.dist_group, "_gpu_lock", None) if self.is_gpu else None
        return lock if lock is not None else contextlib.nullcontext()

    def close(self) -> None:
        """Destroy captured training ``CUDAGraph``s immediately (safe before closing ``dist_group``)."""
        if self.runner is not None and hasattr(self.runner, "close"):
            self.runner.close()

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

            ddp_st = getattr(self.runner, "ddp_stream", None)
            with self._gpu_lock():
                with sleek.cuda.stream(ddp_st) if ddp_st is not None else contextlib.nullcontext():
                    return self.runner.aux_numpy()
        return {k: v.copy() for k, v in self._last_cpu_aux.items()}

    def _update_scheduled_lr(self) -> None:
        if self.lr_schedule is not None:
            new_lr = float(self.lr_schedule(int(self.optimizer.step_count)))
            if not math.isfinite(new_lr) or new_lr < 0.0:
                raise ValueError(
                    f"Trainer.lr_schedule({self.optimizer.step_count}) returned invalid lr={new_lr!r}"
                )
            self.optimizer.set_lr(new_lr)
        elif self.total_steps is not None:
            new_lr = cosine_lr(
                self.optimizer.step_count,
                warmup_steps=self.warmup_steps,
                total_steps=self.total_steps,
                max_lr=self.base_lr,
                min_lr=self.min_lr,
            )
            self.optimizer.set_lr(new_lr)

    def _load_batch_gpu(self, batch: dict[str, Any] | None) -> None:
        if batch is None:
            return
        if set(batch) != set(self.batch_specs):
            missing = sorted(set(self.batch_specs) - set(batch))
            extra = sorted(set(batch) - set(self.batch_specs))
            raise ValueError(f"batch keys mismatch (missing={missing}, unexpected={extra})")
        import sleek

        batch_dsts: list[Any] = []
        batch_srcs: list[Any] = []
        batch_sizes: list[int] = []
        fallback_items: list[tuple[Any, Any, str]] = []
        for bk, (_, dt_name) in self.batch_specs.items():
            slot = self.batch_slots[bk]
            src = batch[bk]
            if (
                self._can_memcpy_batch
                and isinstance(src, sleek.Tensor)
                and src.is_cuda
                and src.is_contiguous()
                and slot.is_contiguous()
                and tuple(src.shape) == tuple(slot.shape)
                and src.dtype == slot.dtype
            ):
                if src.data_ptr() != slot.data_ptr():
                    nbytes = int(slot.numel()) * int(slot.dtype.itemsize)
                    if nbytes > 0:
                        batch_dsts.append(slot)
                        batch_srcs.append(src)
                        batch_sizes.append(nbytes)
            else:
                fallback_items.append((slot, src, dt_name))

        if len(batch_dsts) >= 2:
            sleek.cuda.memcpy_batch(batch_dsts, batch_srcs, batch_sizes)
            self._memcpy_batch_loads += 1
        elif len(batch_dsts) == 1:
            batch_dsts[0].copy_(batch_srcs[0])

        for slot, src, dt_name in fallback_items:
            _copy_into_gpu_slot(slot, src, dt_name)

    def step(self, batch: dict[str, Any] | Sequence[dict[str, Any]] | None = None) -> float:
        """Execute one full optimizer step (``micro_steps=1`` or ``micro_steps>1``) and return scalar loss."""
        if self.micro_steps == 1:
            if batch is not None and not isinstance(batch, dict):
                raise TypeError("when micro_steps == 1, batch must be a dict[str, Tensor | ndarray] or None")
            if self.is_gpu:
                import sleek

                ddp_st = getattr(self.runner, "ddp_stream", None)
                with self._gpu_lock():
                    with sleek.cuda.stream(ddp_st) if ddp_st is not None else contextlib.nullcontext():
                        self._update_scheduled_lr()
                        self._load_batch_gpu(batch)
                self.runner.train_step()
                with self._gpu_lock():
                    with sleek.cuda.stream(ddp_st) if ddp_st is not None else contextlib.nullcontext():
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
            return float(loss)

        if batch is None or isinstance(batch, dict) or len(batch) != self.micro_steps:
            raise ValueError(f"when micro_steps == {self.micro_steps}, batch must be a sequence of {self.micro_steps} dicts")
        if self.is_gpu:
            import sleek

            ddp_st = getattr(self.runner, "ddp_stream", None)
            total_loss = 0.0
            for mb in batch:
                with self._gpu_lock():
                    with sleek.cuda.stream(ddp_st) if ddp_st is not None else contextlib.nullcontext():
                        self._load_batch_gpu(mb)
                self.runner.accum_step()
                with self._gpu_lock():
                    with sleek.cuda.stream(ddp_st) if ddp_st is not None else contextlib.nullcontext():
                        total_loss += float(self.runner.loss())
            with self._gpu_lock():
                with sleek.cuda.stream(ddp_st) if ddp_st is not None else contextlib.nullcontext():
                    self._update_scheduled_lr()
            self.runner.apply_accum()
            return total_loss / float(self.micro_steps)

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
        avg_grads = {wn: _f64_to_orig_dtype(g * inv_k, np.asarray(self.params[wn]).dtype) for wn, g in acc_grads.items()}
        if self.world_size > 1:
            avg_grads = self._all_reduce_cpu_grads(avg_grads)
        self._update_scheduled_lr()
        self.optimizer.step(avg_grads)
        if self._post_step_fn is not None:
            self._post_step_fn()
        return total_loss / float(self.micro_steps)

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

            ddp_st = getattr(self.runner, "ddp_stream", None)
            with self._gpu_lock():
                with sleek.cuda.stream(ddp_st) if ddp_st is not None else contextlib.nullcontext():
                    self._load_batch_gpu(batch)
                if self.runner.eval_graph is None:
                    self.runner.capture_eval_step(warmup=1)
            self.runner.eval_step()
            with self._gpu_lock():
                with sleek.cuda.stream(ddp_st) if ddp_st is not None else contextlib.nullcontext():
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

    def save(self, path: str | Path, *, meta: dict[str, Any] | None = None) -> Path:
        """Save parameters and optimizer state into a zero-pickle ``.npz`` checkpoint."""
        return save_checkpoint(path, self.params, self.optimizer, meta=meta)

    def load(self, path: str | Path) -> dict[str, Any]:
        """Restore parameters and optimizer state in-place (preserving captured ``CUDAGraph`` addresses)."""
        return load_checkpoint(path, self.params, self.optimizer)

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
    def plan_memory(
        cls,
        loss_fn: Callable[..., Var | tuple[Var, Mapping[str, Var]]],
        *,
        param_specs: dict[str, tuple[tuple[int, ...], str]],
        batch_specs: dict[str, tuple[tuple[int, ...], str]],
        static_specs: dict[str, tuple[tuple[int, ...], str]] | None = None,
        device: str | dict[str, Any] = "b200",
        master_weights: bool = True,
        stochastic_rounding: bool = False,
        optimizer: str | Any = "adamw",
        optimizer_state_bytes_per_param: float | None = None,
        param_lr_scales: Mapping[str, float] | None = None,
        param_wd_scales: Mapping[str, float] | None = None,
        max_grad_norm: float | None = None,
        micro_steps: int = 1,
        world_size: int = 1,
        allow_unused_params: bool = False,
        optimize: bool = True,
        reserve_bytes: int = 512 << 20,
        name: str | None = None,
    ) -> dict[str, Any]:
        """Pure-CPU, $0.00 hero-run VRAM predictor for a ``Trainer`` configuration on a target Blackwell GPU.

        Traces ``loss_fn`` on CPU, computes the exact static ``SlabPlan``, ``LivenessReport``, optimizer
        arena bytes, optional gradient-accumulation arena bytes, optional static FP32 DDP bucket bytes,
        persistent params/grads/batch/static bytes, and ``cuda_graph_private_pool_bytes = 0``, and checks
        headroom against ``device`` (a ``memory_plan.device_preset(...)`` name such as ``"b200"`` /
        ``"b300"`` or a ``device_record()`` dict).
        """
        from .. import memory_plan

        if not param_specs:
            raise ValueError("Trainer.plan_memory requires non-empty param_specs")
        k_steps = int(micro_steps)
        if k_steps < 1:
            raise ValueError(f"micro_steps must be >= 1, got {k_steps}")
        ws = int(world_size)
        if isinstance(world_size, bool) or ws < 1:
            raise ValueError(f"world_size must be >= 1, got {world_size!r}")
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

        compiled = build_autograd_step(
            _traced_loss,
            specs=specs,
            argnums=argnums,
            name=name or getattr(loss_fn, "__name__", "train_step"),
            optimize=optimize,
        )
        if compiled.unused_wrt_names and not allow_unused_params:
            raise ValueError(
                f"Trainer.plan_memory: parameter(s) do not contribute to traced loss: "
                f"{list(compiled.unused_wrt_names)}"
            )

        dev_rec = memory_plan.device_preset(device) if isinstance(device, str) else dict(device)
        sg_specs = compiled.step_graph.specs
        plan = compiled.slab_plan
        total_param_elems = sum(int(math.prod(sh)) if sh else 1 for sh, _dt in p_specs.values())
        opt_kind: str | None = optimizer.strip().lower() if isinstance(optimizer, str) else None
        if optimizer_state_bytes_per_param is not None:
            sc_bytes = StaticArenaOptimizer.estimate_scalar_and_clip_bytes(
                p_specs, max_grad_norm=max_grad_norm, has_step_u32=True
            )
            opt_b = int(math.ceil(float(optimizer_state_bytes_per_param) * total_param_elems)) + sc_bytes
        elif not isinstance(optimizer, str):
            if not isinstance(optimizer, type) and hasattr(optimizer, "state_bytes"):
                opt_b = int(optimizer.state_bytes)
            elif hasattr(optimizer, "estimate_state_bytes") and callable(optimizer.estimate_state_bytes):
                opt_b = int(optimizer.estimate_state_bytes(p_specs, max_grad_norm=max_grad_norm))
            elif hasattr(optimizer, "bytes_per_param") and not isinstance(optimizer.bytes_per_param, property):
                sc_bytes = StaticArenaOptimizer.estimate_scalar_and_clip_bytes(
                    p_specs, max_grad_norm=max_grad_norm, has_step_u32=True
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
            )
        elif opt_kind == "adamw":
            opt_b = AdamW.estimate_state_bytes(
                p_specs,
                master_weights=master_weights,
                max_grad_norm=max_grad_norm,
                stochastic_rounding=stochastic_rounding,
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
        )
        dev_total = int(dev_rec["total_memory"])
        usable = max(0, dev_total - int(reserve_bytes))
        headroom = usable - breakdown["total_accounted_bytes"]
        live_rep = compiled.liveness_report()
        plan_warnings: list[str] = list(getattr(compiled, "warnings", ()))
        if (
            optimizer_state_bytes_per_param is None
            and opt_kind == "adamw"
            and (not master_weights)
            and (not stochastic_rounding)
        ):
            bf16_params = [k for k, (_sh, dt_nm) in p_specs.items() if dt_nm == "bfloat16"]
            if bf16_params:
                plan_warnings.append(
                    f"BF16 parameter(s) [{', '.join(bf16_params[:4])}] with optimizer='adamw' and "
                    "master_weights=False requires stochastic_rounding=True (optimizer='adamw_sr') "
                    "or master_weights=True to avoid silent BF16 weight stalling."
                )
        return {
            "name": compiled.name,
            "device": str(dev_rec["name"]),
            "device_total_memory": dev_total,
            "reserve_bytes": int(reserve_bytes),
            "micro_steps": k_steps,
            "world_size": ws,
            **breakdown,
            "headroom_bytes": headroom,
            "fits": headroom >= 0,
            "liveness_report": live_rep,
            "warnings": plan_warnings,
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
        graph_nodes: int | None = None
        has_graph = False
        if self.runner is not None:
            if self.runner.train_graph is not None:
                graph_nodes = int(self.runner.train_graph.nodes)
                has_graph = True
            elif self.runner.accum_graph is not None and self.runner.apply_graph is not None:
                graph_nodes = int(self.runner.accum_graph.nodes) + int(self.runner.apply_graph.nodes)
                has_graph = True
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
        )
        return {
            "name": self.compiled.name,
            "backend": "cuda" if self.is_gpu else "cpu",
            "micro_steps": self.micro_steps,
            "world_size": self.world_size,
            "rank": self.rank,
            "dist_backend": self.dist_backend,
            "step_count": self.step_count,
            "lr": self.lr,
            **breakdown,
            "ddp_vmm_aligned_bytes": ddp_vmm_b,
            "cuda_graph": has_graph,
            "graph_nodes": graph_nodes,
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
        regs_s = f", regions={s['checkpoint_regions']}" if s["checkpoint_regions"] else ""
        dist_s = (
            f", world_size={s['world_size']}, rank={s['rank']}, dist={s['dist_backend']}"
            if s["world_size"] > 1 or s["dist_backend"] is not None
            else f", world_size={s['world_size']}, rank={s['rank']}"
        )
        aux_s = f", aux={s['aux_bytes']:,} B" if s.get("aux_bytes", 0) > 0 else ""
        lines = [
            f"Trainer({s['name']!r}, backend={s['backend']}, micro_steps={s['micro_steps']}, "
            f"step={s['step_count']}, lr={s['lr']:g}, cuda_graph={s['cuda_graph']}{nodes_s}{regs_s}{dist_s})",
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
