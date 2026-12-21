# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Ergonomic zero-PyTorch ``Trainer`` wrapping ``value_and_grad``, static slabs, ``AdamW``, and checkpoints."""
from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .._dtype import f32_to_bf16_u16
from ..arena import Layout
from ..dsl._core.graph.slabs import LivenessReport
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


def _bind_loss_fn(
    loss_fn: Callable[..., Var],
    *,
    param_specs: dict[str, tuple[tuple[int, ...], str]],
    batch_specs: dict[str, tuple[tuple[int, ...], str]],
    static_specs: dict[str, tuple[tuple[int, ...], str]],
) -> tuple[Callable[..., Var], dict[str, tuple[tuple[int, ...], str]], tuple[int, ...]]:
    """Validate disjoint input maps and match ``loss_fn`` positional/``**kwargs`` order once."""
    overlap = (set(param_specs) & set(batch_specs)) | (set(param_specs) & set(static_specs)) | (
        set(batch_specs) & set(static_specs)
    )
    if overlap:
        raise ValueError(
            f"duplicate input names across params/batch_specs/static_inputs: {sorted(overlap)}"
        )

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
        kw_names = [
            n for n in (*batch_specs.keys(), *static_specs.keys(), *param_specs.keys()) if n not in pos_set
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
        allow_unused_params: bool = False,
        optimize: bool = True,
        post_step_fn: Callable[[], None] | None = None,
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

        # Determine CPU vs GPU backend from params
        gpu_flags = {_is_gpu_tensor(v) for v in params.values()}
        if len(gpu_flags) > 1:
            raise ValueError("all params must live on the same backend (all CUDA sleek.Tensor or all CPU np.ndarray)")
        self.is_gpu: bool = next(iter(gpu_flags))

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
        if post_step_fn is not None:
            n_pos = sum(
                1
                for p in inspect.signature(post_step_fn).parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                and p.default is inspect.Parameter.empty
            )
            self._post_step_fn: Callable[[], None] | None = (
                (lambda _fn=post_step_fn: _fn(self)) if n_pos == 1 else post_step_fn
            )
        else:
            self._post_step_fn = None
        self._can_memcpy_batch: bool = False
        self._memcpy_batch_loads: int = 0
        if self.is_gpu:
            import sleek

            from ._gpu_kernels import _sleek_dt

            self._can_memcpy_batch = bool(sleek.cuda.graph_capabilities().get("memcpy_batch", False))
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
                self.runner.capture_train_step(self.optimizer, post_step_fn=self._post_step_fn)
            else:
                self.runner.capture_accum_step(
                    self.optimizer, micro_steps=self.micro_steps, post_step_fn=self._post_step_fn
                )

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
            if self._post_step_fn is not None:
                self._post_step_fn()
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
        if self._post_step_fn is not None:
            self._post_step_fn()
        return total_loss / float(self.micro_steps)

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
        loss_fn: Callable[..., Var],
        *,
        param_specs: dict[str, tuple[tuple[int, ...], str]],
        batch_specs: dict[str, tuple[tuple[int, ...], str]],
        static_specs: dict[str, tuple[tuple[int, ...], str]] | None = None,
        device: str | dict[str, Any] = "b200",
        master_weights: bool = True,
        max_grad_norm: float | None = None,
        micro_steps: int = 1,
        allow_unused_params: bool = False,
        optimize: bool = True,
        reserve_bytes: int = 512 << 20,
        name: str | None = None,
    ) -> dict[str, Any]:
        """Pure-CPU, $0.00 hero-run VRAM predictor for a ``Trainer`` configuration on a target Blackwell GPU.

        Traces ``loss_fn`` on CPU, computes the exact static ``SlabPlan``, ``LivenessReport``, ``AdamW``
        arena bytes, optional gradient-accumulation arena bytes, persistent params/grads/batch/static
        bytes, and ``cuda_graph_private_pool_bytes = 0``, and checks headroom against ``device`` (a
        ``memory_plan.device_preset(...)`` name such as ``"b200"`` / ``"b300"`` or a ``device_record()`` dict).
        """
        from .. import memory_plan

        if not param_specs:
            raise ValueError("Trainer.plan_memory requires non-empty param_specs")
        k_steps = int(micro_steps)
        if k_steps < 1:
            raise ValueError(f"micro_steps must be >= 1, got {k_steps}")
        static_map = {k: (tuple(int(d) for d in sh), str(dt)) for k, (sh, dt) in (static_specs or {}).items()}
        p_specs = {k: (tuple(int(d) for d in sh), str(dt)) for k, (sh, dt) in param_specs.items()}
        b_specs = {k: (tuple(int(d) for d in sh), str(dt)) for k, (sh, dt) in batch_specs.items()}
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
        params_b = sum(sg_specs[k].nbytes for k in p_specs)
        grads_b = sum(sg_specs[f"d_{wn}"].nbytes for wn in compiled.wrt_names)
        loss_b = sg_specs[compiled.loss_name].nbytes
        static_b = sum(sg_specs[k].nbytes for k in static_map)
        batch_b = sum(sg_specs[k].nbytes for k in b_specs)
        opt_b = AdamW.estimate_state_bytes(
            p_specs,
            master_weights=master_weights,
            max_grad_norm=max_grad_norm,
        )
        accum_b = 0
        if k_steps > 1:
            acc_items = [(wn, tuple(int(d) for d in sg_specs[f"d_{wn}"].shape)) for wn in compiled.wrt_names]
            accum_b = int(Layout([("accum", acc_items)], align=16).total) * 4
        planned_slab = int(plan.planned_transient_bytes)
        naive_slab = int(plan.naive_transient_bytes)
        total_b = int(plan.persistent_bytes) + planned_slab + opt_b + accum_b
        dev_total = int(dev_rec["total_memory"])
        usable = max(0, dev_total - int(reserve_bytes))
        headroom = usable - total_b
        live_rep = compiled.liveness_report()
        return {
            "name": compiled.name,
            "device": str(dev_rec["name"]),
            "device_total_memory": dev_total,
            "reserve_bytes": int(reserve_bytes),
            "micro_steps": k_steps,
            "num_params": len(p_specs),
            "params_bytes": params_b,
            "grads_bytes": grads_b,
            "loss_bytes": loss_b,
            "static_inputs_bytes": static_b,
            "batch_slots_bytes": batch_b,
            "slab_peak_bytes": planned_slab,
            "slab_naive_bytes": naive_slab,
            "slab_savings_pct": round(100.0 * (1.0 - planned_slab / max(1, naive_slab)), 1),
            "optimizer_state_bytes": opt_b,
            "accum_arena_bytes": accum_b,
            "cuda_graph_private_pool_bytes": 0,
            "total_accounted_bytes": total_b,
            "headroom_bytes": headroom,
            "fits": headroom >= 0,
            "checkpoint_regions": [r.name for r in compiled.checkpoint_regions],
            "liveness_report": live_rep,
        }

    def summary(self) -> dict[str, Any]:
        """Return a 100%-accounted summary of backend, VRAM components, static slabs, and graph configuration."""
        plan = self.runner.slab_plan if self.runner is not None else self.compiled.slab_plan
        sg_specs = self.runner.runner.graph.specs if self.runner is not None else self.compiled.step_graph.specs
        planned = int(plan.planned_transient_bytes)
        naive = int(plan.naive_transient_bytes)
        params_b = sum(sg_specs[k].nbytes for k in self.params)
        grads_b = sum(sg_specs[f"d_{wn}"].nbytes for wn in self.compiled.wrt_names)
        loss_b = sg_specs[self.compiled.loss_name].nbytes
        static_b = sum(sg_specs[k].nbytes for k in self.static_inputs)
        batch_b = sum(sg_specs[k].nbytes for k in self.batch_specs)
        opt_b = int(self.optimizer.state_bytes)
        accum_b = 0
        if self.runner is not None and self.runner._accum_arena is not None:
            accum_b = int(self.runner._accum_arena.storage("acc").numel()) * 4
        elif self.micro_steps > 1 and not self.is_gpu:
            accum_b = sum(int(self.params[wn].size) * 8 for wn in self.compiled.wrt_names)
        graph_nodes: int | None = None
        if self.runner is not None:
            if self.runner.train_graph is not None:
                graph_nodes = int(self.runner.train_graph.nodes)
            elif self.runner.accum_graph is not None and self.runner.apply_graph is not None:
                graph_nodes = int(self.runner.accum_graph.nodes) + int(self.runner.apply_graph.nodes)
        total_b = int(plan.persistent_bytes) + planned + opt_b + accum_b
        out: dict[str, Any] = {
            "name": self.compiled.name,
            "backend": "cuda" if self.is_gpu else "cpu",
            "micro_steps": self.micro_steps,
            "step_count": self.step_count,
            "lr": self.lr,
            "num_params": len(self.params),
            "params_bytes": params_b,
            "grads_bytes": grads_b,
            "loss_bytes": loss_b,
            "static_inputs_bytes": static_b,
            "batch_slots_bytes": batch_b,
            "slab_peak_bytes": planned,
            "slab_naive_bytes": naive,
            "slab_savings_pct": round(100.0 * (1.0 - planned / max(1, naive)), 1),
            "optimizer_state_bytes": opt_b,
            "accum_arena_bytes": accum_b,
            "cuda_graph_private_pool_bytes": 0,
            "total_accounted_bytes": total_b,
            "checkpoint_regions": [r.name for r in self.compiled.checkpoint_regions],
            "cuda_graph": bool(self.is_gpu),
            "graph_nodes": graph_nodes,
        }
        return out

    def explain(self) -> str:
        """Human- and agent-readable summary of backend, 100%-accounted VRAM, and captured graph nodes."""
        s = self.summary()
        nodes_s = f", graph_nodes={s['graph_nodes']}" if s["graph_nodes"] is not None else ""
        regs_s = f", regions={s['checkpoint_regions']}" if s["checkpoint_regions"] else ""
        return (
            f"Trainer({s['name']!r}, backend={s['backend']}, micro_steps={s['micro_steps']}, "
            f"step={s['step_count']}, lr={s['lr']:g}, cuda_graph={s['cuda_graph']}{nodes_s}{regs_s})\n"
            f"  total VRAM  : {s['total_accounted_bytes']:,} B ({s['total_accounted_bytes'] / (1 << 20):.3f} MiB) "
            f"| graph_private_pool=0 B\n"
            f"  breakdown   : params={s['params_bytes']:,} B, grads={s['grads_bytes']:,} B, "
            f"slab={s['slab_peak_bytes']:,} B ({s['slab_savings_pct']}% vs {s['slab_naive_bytes']:,} B naive), "
            f"opt={s['optimizer_state_bytes']:,} B, accum={s['accum_arena_bytes']:,} B, "
            f"batch+static={s['batch_slots_bytes'] + s['static_inputs_bytes']:,} B"
        )
