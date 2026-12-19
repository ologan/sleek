# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Ergonomic zero-PyTorch ``Trainer`` wrapping ``value_and_grad``, static slabs, ``AdamW``, and checkpoints."""
from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from ._compiled import AutogradStep
from ._ops import cosine_lr
from ._optim import AdamW, load_checkpoint, save_checkpoint
from ._tracer import Var, build_autograd_step


def _dtype_name_of(val: Any) -> str:
    dt = getattr(val, "dtype", None)
    if dt is None:
        raise TypeError(f"expected sleek.Tensor or np.ndarray, got {type(val).__name__}")
    return str(getattr(dt, "name", dt))


def _is_gpu_tensor(val: Any) -> bool:
    return bool(getattr(val, "is_cuda", False))


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    rb = ((u32 >> 16) & np.uint32(1)) + np.uint32(0x7FFF)
    return ((u32 + rb) >> 16).astype(np.uint16)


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
            host = sleek.from_numpy(_f32_to_bf16_u16(arr)).view(sleek.bfloat16).view(*slot.shape)
    else:
        host = sleek.from_numpy(np.ascontiguousarray(arr))
    slot.copy_(host)


class Trainer:
    """Zero-PyTorch, static-slab, single-``CUDAGraph`` trainer for ``sleek.autograd``.

    Wires ``value_and_grad`` -> ``compile_gpu`` (on CUDA) -> ``AdamW`` -> ``capture_train_step`` (or
    static-arena ``capture_accum_step`` when ``micro_steps > 1``) -> optional ``cosine_lr`` -> safe
    zero-pickle ``save`` / ``load`` checkpoints while exposing every underlying object (``.compiled``,
    ``.runner``, ``.optimizer``, ``.params``, ``.batch_slots``).
    """

    def __init__(
        self,
        loss_fn: Callable[..., Var],
        *,
        params: dict[str, Any],
        batch_specs: dict[str, tuple[tuple[int, ...], str]],
        static_inputs: dict[str, Any] | None = None,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        max_grad_norm: float | None = None,
        master_weights: bool = True,
        warmup_steps: int = 0,
        total_steps: int | None = None,
        min_lr: float = 0.0,
        micro_steps: int = 1,
        device: str | None = None,
        target: str | None = None,
        strict_ctx: bool = True,
        poison_freed: bool = False,
        allow_spill: bool = False,
        name: str | None = None,
    ) -> None:
        if not params:
            raise ValueError("Trainer requires a non-empty params dict")
        k_steps = int(micro_steps)
        if k_steps < 1:
            raise ValueError(f"micro_steps must be >= 1, got {k_steps}")
        if total_steps is not None and int(total_steps) < 1:
            raise ValueError(f"total_steps must be >= 1 when set, got {total_steps}")

        static_map = dict(static_inputs or {})
        overlap_pb = set(params) & set(batch_specs)
        overlap_ps = set(params) & set(static_map)
        overlap_bs = set(batch_specs) & set(static_map)
        if overlap_pb or overlap_ps or overlap_bs:
            raise ValueError(
                f"duplicate input names across params/batch_specs/static_inputs: "
                f"{sorted(overlap_pb | overlap_ps | overlap_bs)}"
            )

        # Match loss_fn parameter order cleanly (supports explicit args and/or **kwargs for multi-layer models)
        sig = inspect.signature(loss_fn)
        fn_pos_names = [
            p.name
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.POSITIONAL_ONLY)
        ]
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        all_known = set(params) | set(batch_specs) | set(static_map)
        missing = [n for n in fn_pos_names if n not in all_known]
        if missing:
            raise ValueError(f"loss_fn expects parameter(s) not in params/batch_specs/static_inputs: {missing}")
        pos_set = set(fn_pos_names)
        if has_var_kw:
            kw_names = [
                n for n in (*batch_specs.keys(), *static_map.keys(), *params.keys()) if n not in pos_set
            ]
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

        # Determine CPU vs GPU backend from params
        gpu_flags = {_is_gpu_tensor(v) for v in params.values()}
        if len(gpu_flags) > 1:
            raise ValueError("all params must live on the same backend (all CUDA sleek.Tensor or all CPU np.ndarray)")
        self.is_gpu: bool = next(iter(gpu_flags))

        specs: dict[str, tuple[tuple[int, ...], str]] = {}
        argnums: list[int] = []
        for idx, arg_name in enumerate(fn_arg_names):
            if arg_name in params:
                v = params[arg_name]
                specs[arg_name] = (tuple(int(d) for d in v.shape), _dtype_name_of(v))
                argnums.append(idx)
            elif arg_name in batch_specs:
                sh, dt = batch_specs[arg_name]
                specs[arg_name] = (tuple(int(d) for d in sh), str(dt))
            else:
                v = static_map[arg_name]
                specs[arg_name] = (tuple(int(d) for d in v.shape), _dtype_name_of(v))

        self.params: dict[str, Any] = dict(params)
        self.batch_specs: dict[str, tuple[tuple[int, ...], str]] = {
            k: (tuple(int(d) for d in sh), str(dt)) for k, (sh, dt) in batch_specs.items()
        }
        self.static_inputs: dict[str, Any] = static_map
        self.micro_steps: int = k_steps
        self.base_lr: float = float(lr)
        self.min_lr: float = float(min_lr)
        self.warmup_steps: int = int(warmup_steps)
        self.total_steps: int | None = int(total_steps) if total_steps is not None else None

        self.compiled: AutogradStep = build_autograd_step(
            _traced_loss,
            specs=specs,
            argnums=tuple(argnums),
            name=name or getattr(loss_fn, "__name__", "train_step"),
        )
        self.optimizer: AdamW = AdamW(
            self.params,
            lr=self.base_lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            max_grad_norm=max_grad_norm,
            master_weights=master_weights,
            target=target,
            allow_spill=allow_spill,
        )

        self.batch_slots: dict[str, Any] = {}
        self.runner: Any = None
        if self.is_gpu:
            import sleek

            from ._gpu_kernels import _sleek_dt

            dev = device or "cuda"
            for bk, (sh, dt_name) in self.batch_specs.items():
                self.batch_slots[bk] = sleek.zeros(sh, dtype=_sleek_dt(dt_name), device=dev)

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
            )
            if self.micro_steps == 1:
                self.runner.capture_train_step(self.optimizer)
            else:
                self.runner.capture_accum_step(self.optimizer, micro_steps=self.micro_steps)

    @property
    def step_count(self) -> int:
        return int(self.optimizer.step_count)

    @property
    def lr(self) -> float:
        return float(self.optimizer.lr)

    def _update_scheduled_lr(self) -> None:
        if self.total_steps is not None:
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
        for bk, (_, dt_name) in self.batch_specs.items():
            _copy_into_gpu_slot(self.batch_slots[bk], batch[bk], dt_name)

    def step(self, batch: dict[str, Any] | Sequence[dict[str, Any]] | None = None) -> float:
        """Execute one full optimizer step (``micro_steps=1`` or ``micro_steps>1``) and return scalar loss."""
        if self.micro_steps == 1:
            if batch is not None and not isinstance(batch, dict):
                raise TypeError("when micro_steps == 1, batch must be a dict[str, Tensor | ndarray] or None")
            self._update_scheduled_lr()
            if self.is_gpu:
                self._load_batch_gpu(batch)
                self.runner.train_step()
                return float(self.runner.loss())
            if batch is None:
                raise ValueError("CPU Trainer.step(batch) requires a batch dict")
            inputs = {**self.params, **self.static_inputs, **batch}
            loss, grads = self.compiled.run_numpy(inputs)
            self.optimizer.step(grads)
            return float(loss)

        # micro_steps > 1
        if batch is None or isinstance(batch, dict) or len(batch) != self.micro_steps:
            raise ValueError(f"when micro_steps == {self.micro_steps}, batch must be a sequence of {self.micro_steps} dicts")
        if self.is_gpu:
            total_loss = 0.0
            for mb in batch:
                self._load_batch_gpu(mb)
                self.runner.accum_step()
                total_loss += float(self.runner.loss())
            self._update_scheduled_lr()
            self.runner.apply_accum()
            return total_loss / float(self.micro_steps)

        total_loss = 0.0
        acc_grads: dict[str, np.ndarray] = {}
        for mb in batch:
            inputs = {**self.params, **self.static_inputs, **mb}
            loss, grads = self.compiled.run_numpy(inputs)
            total_loss += float(loss)
            for wn, g in grads.items():
                if wn not in acc_grads:
                    acc_grads[wn] = np.array(g, dtype=np.float64, copy=True)
                else:
                    acc_grads[wn] += np.asarray(g, dtype=np.float64)
        inv_k = 1.0 / float(self.micro_steps)
        avg_grads = {wn: (g * inv_k).astype(self.params[wn].dtype) for wn, g in acc_grads.items()}
        self._update_scheduled_lr()
        self.optimizer.step(avg_grads)
        return total_loss / float(self.micro_steps)

    def save(self, path: str | Path, *, meta: dict[str, Any] | None = None) -> Path:
        """Save parameters and optimizer state into a zero-pickle ``.npz`` checkpoint."""
        return save_checkpoint(path, self.params, self.optimizer, meta=meta)

    def load(self, path: str | Path) -> dict[str, Any]:
        """Restore parameters and optimizer state in-place (preserving captured ``CUDAGraph`` addresses)."""
        return load_checkpoint(path, self.params, self.optimizer)

    def summary(self) -> dict[str, Any]:
        """Return a structured summary of backend, static slab VRAM savings, and graph configuration."""
        plan = self.runner.slab_plan if self.runner is not None else self.compiled.slab_plan
        planned = int(plan.planned_transient_bytes)
        naive = int(plan.naive_transient_bytes)
        out: dict[str, Any] = {
            "name": self.compiled.name,
            "backend": "cuda" if self.is_gpu else "cpu",
            "micro_steps": self.micro_steps,
            "step_count": self.step_count,
            "lr": self.lr,
            "num_params": len(self.params),
            "slab_peak_bytes": planned,
            "slab_naive_bytes": naive,
            "slab_savings_pct": round(100.0 * (1.0 - planned / max(1, naive)), 1),
            "cuda_graph": bool(self.is_gpu),
        }
        return out
