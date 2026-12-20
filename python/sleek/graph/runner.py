# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``sleek.graph.runner``: GPU-executable ``StepGraphRunner`` and pre-launch memory budget guard."""
from __future__ import annotations

import math

from sleek.dsl._core.graph.slabs import SlabPlan, StepGraph


def check_step_graph_budget(
    plan: SlabPlan,
    *,
    device_total_bytes: int,
    extra_persistent_bytes: int = 0,
    reserve_bytes: int = 512 << 20,
) -> int:
    """Pre-launch OOM guard for a ``StepGraph`` ``SlabPlan`` (returns headroom bytes or raises ``MemoryError``)."""
    required = plan.total_bytes + extra_persistent_bytes
    usable = device_total_bytes - reserve_bytes
    if required > usable:
        raise MemoryError(
            f"StepGraph planned memory ({required / (1 << 30):.2f} GiB) exceeds device budget "
            f"({usable / (1 << 30):.2f} GiB of {device_total_bytes / (1 << 30):.2f} GiB)"
        )
    return usable - required


class StepGraphRunner:
    """GPU-executable ``StepGraph`` runner with static slab materialization and single-``CUDAGraph`` capture.

    Materializes all transient tensors declared in ``graph`` into disjoint byte slabs planned by
    ``plan`` (verified zero live overlap via ``plan.verify_no_overlap()``), binds caller-provided
    persistent tensors, and supports both eager execution and single-``CUDAGraph`` capture/replay.
    """

    def __init__(
        self,
        graph: StepGraph,
        plan: SlabPlan,
        persistent: dict[str, object] | None = None,
        *,
        device: str = "cuda",
        materialize_slabs: bool = True,
        post_backward_fn=None,
        strict_ctx: bool = False,
        poison_freed: bool = False,
    ):
        import sleek

        plan.verify_no_overlap()
        self.graph = graph
        self.plan = plan
        self.device = device
        self.post_backward_fn = post_backward_fn
        self.strict_ctx = bool(strict_ctx)
        self.poison_freed = bool(poison_freed)
        self.poisoned_count: int = 0
        self.slabs: dict[str, object] = {}
        self.views: dict[str, object] = {}
        if materialize_slabs and plan.planned_transient_bytes > 0:
            dt_map = {
                "bfloat16": sleek.bfloat16,
                "float16": sleek.float16,
                "float32": sleek.float32,
                "uint8": sleek.uint8,
                "int32": sleek.int32,
                "int64": sleek.int64,
                "float8_e4m3fn": sleek.float8_e4m3fn,
            }

            def _view(slab, off, shape, dt_name):
                td = dt_map[dt_name]
                nbytes = math.prod(shape) * td.itemsize
                return slab[off:off + nbytes].view(td).view(*shape)

            self.slabs, self.views = graph.allocate_views(
                plan,
                alloc_u8=lambda n: sleek.zeros(n, dtype=sleek.uint8, device=device),
                view_fn=_view,
            )
        self.ctx: dict[str, object] = dict(self.views)
        if persistent:
            self.ctx.update(persistent)
        self._cuda_graph = None

    @property
    def cuda_graph(self):
        """The captured ``sleek.cuda.CUDAGraph`` (or ``None`` before ``capture()``)."""
        return self._cuda_graph

    @property
    def slab_bytes_allocated(self) -> int:
        """Actual byte size of materialized uint8 device slabs."""
        return sum(int(t.numel()) for t in self.slabs.values())

    def _poison_dead(self, _op, dead_placements) -> None:
        for pl in dead_placements:
            slab = self.slabs.get(pl.pool)
            if slab is not None:
                # 0xFF byte pattern = NaN in FP32/BF16/FP16/FP8-E4M3, -1 in int32/int64, 255 in uint8
                slab[pl.slab_offset:pl.end_offset].fill_(255)
                self.poisoned_count += 1

    def run_eager(self, *, region_hook=None, annotate_regions: bool = True) -> None:
        """Execute forward + backward blocks (and optional ``post_backward_fn``) eagerly on the current CUDA stream."""
        hook = region_hook
        if hook is None and annotate_regions:
            import sleek

            if sleek.cuda.is_capturing():
                hook = sleek.cuda.graph_region
        self.graph.run(
            self.plan,
            self.ctx,
            strict_ctx=self.strict_ctx,
            poison_fn=self._poison_dead if self.poison_freed else None,
            region_hook=hook,
        )
        if self.post_backward_fn is not None:
            if hook is not None:
                with hook("post_backward"):
                    self.post_backward_fn(self.ctx)
            else:
                self.post_backward_fn(self.ctx)

    def capture(self, *, warmup: int = 1, before_capture=None, after_capture=None) -> None:
        """Warm and capture the entire ``StepGraph`` into one ``sleek.cuda.CUDAGraph``."""
        import sleek

        for _ in range(max(0, int(warmup))):
            self.run_eager()
        sleek.cuda.synchronize()
        cap = sleek.cuda.Stream()
        cap.wait_stream(sleek.cuda.current_stream())
        g = sleek.cuda.CUDAGraph()
        if before_capture is not None:
            before_capture()
        try:
            with sleek.cuda.graph(g, stream=cap):
                self.run_eager()
            g.upload(cap)
        finally:
            if after_capture is not None:
                after_capture()
        sleek.cuda.current_stream().wait_stream(cap)
        self._cuda_graph = g

    def replay(self) -> None:
        """Replay the captured ``CUDAGraph`` on the current CUDA stream (zero allocations)."""
        if self._cuda_graph is None:
            raise RuntimeError("StepGraphRunner.capture() must be called before replay()")
        self._cuda_graph.replay()

    def replay_n(self, count: int) -> None:
        """Replay the captured ``CUDAGraph`` ``count`` times back-to-back in tight Rust (zero allocations)."""
        if self._cuda_graph is None:
            raise RuntimeError("StepGraphRunner.capture() must be called before replay_n()")
        self._cuda_graph.replay_n(int(count))


__all__ = [
    "StepGraphRunner",
    "check_step_graph_budget",
]
