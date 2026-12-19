# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Static-slab, single-``CUDAGraph`` GPU runner for ``sleek.autograd``."""
from __future__ import annotations

from typing import Any

from ..dsl._core.graph.slabs import SlabPlan
from ..graph.runner import StepGraphRunner
from ._gpu_kernels import _make_accum_add_kernel, _make_accum_scale_kernel, _to_2d


class GpuAutogradRunner:
    """Static-slab, single-``CUDAGraph`` GPU runner for an ``AutogradStep`` (zero PyTorch)."""

    def __init__(
        self,
        step,
        runner: StepGraphRunner,
        *,
        compiled_kernels: dict[str, Any],
    ) -> None:
        self.step = step
        self.runner = runner
        self.compiled_kernels = compiled_kernels
        self._train_graph: Any = None
        self._train_opt: Any = None
        self._accum_arena: Any = None
        self._accum_grads: dict[str, Any] = {}
        self._accum_graph: Any = None
        self._apply_graph: Any = None
        self._accum_opt: Any = None
        self._accum_kernels: dict[tuple[Any, ...], Any] = {}
        self._accum_micro_steps: int = 0
        self._target: str | None = None
        self._allow_spill: bool = False

    @property
    def ctx(self) -> dict[str, Any]:
        return self.runner.ctx

    @property
    def slab_plan(self) -> SlabPlan:
        return self.runner.plan

    @property
    def slab_bytes_allocated(self) -> int:
        return self.runner.slab_bytes_allocated

    @property
    def poisoned_count(self) -> int:
        return self.runner.poisoned_count

    def run_eager(self) -> None:
        self.runner.run_eager()

    def capture(self, *, warmup: int = 1) -> None:
        self.runner.capture(warmup=warmup)

    def replay(self) -> None:
        self.runner.replay()

    def replay_n(self, count: int) -> None:
        self.runner.replay_n(count)

    def grads(self) -> dict[str, Any]:
        return {wn: self.runner.ctx[f"d_{wn}"] for wn in self.step.wrt_names}

    def loss_tensor(self):
        """Return the device scalar loss tensor (no host sync)."""
        return self.runner.ctx[self.step.loss_name]

    def loss(self) -> float:
        """Synchronize and return the scalar FP32 loss value on host."""
        return float(self.runner.ctx[self.step.loss_name].cpu().numpy().reshape(-1)[0])

    def capture_train_step(self, opt, *, warmup: int = 1) -> None:
        """Capture ``[forward + backward + opt.step(grads)]`` into ONE single ``CUDAGraph``.

        Pre-binds optimizer kernels without mutating weights or bias-correction step counters during
        warmup, then captures the full training step and uploads the graph via ``cuGraphUpload``.
        """
        import sleek

        grads = self.grads()
        opt.prepare(grads)
        for _ in range(int(warmup)):
            self.runner.run_eager()
        sleek.cuda.synchronize()
        saved_count = int(opt.step_count)
        g = sleek.cuda.CUDAGraph()
        with sleek.cuda.graph(g):
            self.runner.run_eager()
            opt.step(grads)
        # Capture records the GPU kernels without executing them; restore host counter cleanly
        opt.step_count = saved_count
        g.upload()
        sleek.cuda.synchronize()
        self._train_graph = g
        self._train_opt = opt

    def train_step(self) -> None:
        """Replay the captured single-graph ``[fwd + bwd + opt.step]`` once."""
        if self._train_graph is None:
            raise RuntimeError("capture_train_step(opt) must be called before train_step()")
        self._train_graph.replay()
        self._train_opt.step_count += 1

    def train_steps(self, count: int) -> None:
        """Replay ``count`` complete ``[fwd + bwd + opt.step]`` iterations in tight Rust (zero host syncs/allocs)."""
        if self._train_graph is None:
            raise RuntimeError("capture_train_step(opt) must be called before train_steps()")
        n = int(count)
        if n <= 0:
            return
        self._train_graph.replay_n(n)
        self._train_opt.step_count += n

    def accum_grads(self) -> dict[str, Any]:
        """Return static-arena FP32 accumulated gradient buffers (available after ``capture_accum_step``)."""
        if not self._accum_grads:
            raise RuntimeError("capture_accum_step(opt, micro_steps=...) must be called before accum_grads()")
        return dict(self._accum_grads)

    def zero_accum(self) -> None:
        """Zero the static-arena gradient accumulation buffers on GPU (0 allocations)."""
        if self._accum_arena is None:
            raise RuntimeError("capture_accum_step(opt, micro_steps=...) must be called before zero_accum()")
        self._accum_arena.storage("acc").fill_(0.0)

    def capture_accum_step(self, opt, *, micro_steps: int, warmup: int = 1) -> None:
        """Capture zero-allocation static-arena gradient accumulation into two uploaded ``CUDAGraph``s.

        Allocates ONE static 16-byte-aligned FP32 ``Arena`` for accumulated gradients across all
        trainable parameters, then captures:
          - ``accum_step()``: ``[fwd + bwd + accum[p] += grads[p]]`` (replay ``micro_steps`` times)
          - ``apply_accum()``: ``[accum[p] *= 1/micro_steps + opt.step(accum) + zero accum]``
        Zero weights or optimizer moments are mutated during capture; ``0`` allocations occur during replay.
        """
        import sleek

        from ..arena import Arena, Layout

        k_steps = int(micro_steps)
        if k_steps <= 0:
            raise ValueError(f"micro_steps must be > 0, got {micro_steps}")

        grads = self.grads()
        layout_items = [(wn, tuple(int(d) for d in grads[wn].shape)) for wn in self.step.wrt_names]
        acc_layout = Layout([("accum", layout_items)], align=16)
        self._accum_arena = Arena(acc_layout, {"acc": sleek.float32}, device="cuda")
        self._accum_arena.storage("acc").fill_(0.0)
        accum_views = {wn: self._accum_arena.view("acc", wn) for wn in self.step.wrt_names}
        self._accum_grads = accum_views

        inv_k = 1.0 / float(k_steps)
        add_ops: list[Any] = []
        scale_ops: list[Any] = []
        for wn in self.step.wrt_names:
            a2 = _to_2d(accum_views[wn])
            g2 = _to_2d(grads[wn])
            narrow = (int(a2.shape[1]) % 4) != 0
            k_add = _make_accum_add_kernel(
                self._accum_kernels,
                str(grads[wn].dtype.name),
                narrow,
                target=self._target,
                allow_spill=self._allow_spill,
            )
            add_ops.append(k_add.prepare(acc=a2, g=g2, acc_out=a2))
            if k_steps > 1:
                k_sc = _make_accum_scale_kernel(
                    self._accum_kernels,
                    narrow,
                    target=self._target,
                    allow_spill=self._allow_spill,
                )
                scale_ops.append(k_sc.prepare(acc=a2, scale=inv_k, acc_out=a2))

        opt.prepare(accum_views)
        for _ in range(int(warmup)):
            self.runner.run_eager()
        sleek.cuda.synchronize()
        self._accum_arena.storage("acc").fill_(0.0)

        g_acc = sleek.cuda.CUDAGraph()
        with sleek.cuda.graph(g_acc):
            self.runner.run_eager()
            for op in add_ops:
                op()
        g_acc.upload()

        saved_count = int(opt.step_count)
        g_app = sleek.cuda.CUDAGraph()
        with sleek.cuda.graph(g_app):
            for op in scale_ops:
                op()
            opt.step(accum_views)
            self._accum_arena.storage("acc").fill_(0.0)
        opt.step_count = saved_count
        g_app.upload()
        sleek.cuda.synchronize()

        self._accum_graph = g_acc
        self._apply_graph = g_app
        self._accum_opt = opt
        self._accum_micro_steps = k_steps

    def accum_step(self) -> None:
        """Replay one captured micro-batch ``[fwd + bwd + grad_accum += grads]`` step (0 allocations)."""
        if self._accum_graph is None:
            raise RuntimeError("capture_accum_step(opt, micro_steps=...) must be called before accum_step()")
        self._accum_graph.replay()

    def apply_accum(self) -> None:
        """Scale accumulated gradients by ``1/micro_steps``, apply ``AdamW``, and zero accumulators (0 allocs)."""
        if self._apply_graph is None:
            raise RuntimeError("capture_accum_step(opt, micro_steps=...) must be called before apply_accum()")
        self._apply_graph.replay()
        self._accum_opt.step_count += 1


