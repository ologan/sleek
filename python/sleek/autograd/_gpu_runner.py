# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Static-slab, single-``CUDAGraph`` GPU runner for ``sleek.autograd``."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .._dtype import bf16_u16_to_f32
from ..dsl._core.graph.slabs import SlabPlan
from ..graph.runner import StepGraphRunner
from ._ddp import StaticDDPBucket, validate_dist_group
from ._gpu_kernels import _make_accum_add_kernel, _make_accum_scale_kernel, _to_2d


def _gpu_lock_for(dist_group: Any):
    lock = getattr(dist_group, "_gpu_lock", None)
    return lock if lock is not None else contextlib.nullcontext()


@dataclass(frozen=True)
class GraphParityReport:
    """Bit-exact parity result comparing one eager ``fwd+bwd`` run against one captured ``CUDAGraph`` replay."""

    passed: bool
    loss_bit_exact: bool
    mismatched_grads: tuple[str, ...]
    max_abs_diff: float
    nodes: int

    def explain(self) -> str:
        """Human- and agent-readable explanation of eager-vs-graph parity verification."""
        status = "PASS" if self.passed else "FAIL"
        if self.passed:
            return (
                f"[graph_parity] {status} (0-bit diff across loss + all grads, "
                f"max_abs_diff=0.0, graph_nodes={self.nodes})"
            )
        return (
            f"[graph_parity] {status} (loss_bit_exact={self.loss_bit_exact}, "
            f"mismatched_grads={list(self.mismatched_grads)}, "
            f"max_abs_diff={self.max_abs_diff:.3e}, graph_nodes={self.nodes})"
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable dictionary of eager-vs-graph parity verification."""
        return {
            "passed": self.passed,
            "loss_bit_exact": self.loss_bit_exact,
            "mismatched_grads": list(self.mismatched_grads),
            "max_abs_diff": self.max_abs_diff,
            "nodes": self.nodes,
        }

    def __str__(self) -> str:
        return self.explain()


def _tensor_raw_and_f32(t) -> tuple[np.ndarray, np.ndarray]:
    """Copy a GPU tensor to host returning ``(raw_u8_bytes, float32_values)``."""
    arr = np.ascontiguousarray(t.cpu().numpy())
    raw = arr.view(np.uint8).copy()
    if str(t.dtype.name) == "bfloat16":
        f32 = bf16_u16_to_f32(arr)
    else:
        f32 = arr.astype(np.float32, copy=False)
    return raw, f32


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
        self._eval_graph: Any = None
        self._accum_opt: Any = None
        self._accum_kernels: dict[tuple[Any, ...], Any] = {}
        self._accum_micro_steps: int = 0
        self._target: str | None = None
        self._allow_spill: bool = False
        self._locality_domain: int | None = None
        self._ddp_bucket: StaticDDPBucket | None = None
        self._ddp_stream: Any = None
        self._ddp_eager_train: bool = False
        self._ddp_eager_accum: bool = False
        self._train_post_step_fn: Any = None
        self._accum_post_step_fn: Any = None
        self._accum_add_ops: list[Any] = []

    def close(self) -> None:
        """Destroy captured training/accumulation/eval ``CUDAGraph``s immediately (safe before closing ``dist_group``)."""
        for attr in ("_train_graph", "_accum_graph", "_apply_graph", "_eval_graph"):
            g = getattr(self, attr, None)
            setattr(self, attr, None)
            if g is not None:
                g.reset()
        if self.runner.cuda_graph is not None:
            self.runner.cuda_graph.reset()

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

    @property
    def cuda_graph(self):
        """Captured standalone ``fwd+bwd`` ``CUDAGraph`` (or ``None`` before ``capture()``)."""
        return self.runner.cuda_graph

    @property
    def train_graph(self):
        """Captured single-graph ``[fwd+bwd+opt]`` ``CUDAGraph`` (or ``None`` before ``capture_train_step()``)."""
        return self._train_graph

    @property
    def accum_graph(self):
        """Captured ``[fwd+bwd+grad_accum]`` ``CUDAGraph`` (or ``None`` before ``capture_accum_step()``)."""
        return self._accum_graph

    @property
    def apply_graph(self):
        """Captured ``[scale+opt+zero_accum]`` ``CUDAGraph`` (or ``None`` before ``capture_accum_step()``)."""
        return self._apply_graph

    @property
    def eval_graph(self):
        """Captured forward-only ``CUDAGraph`` (or ``None`` before ``capture_eval_step()``)."""
        return self._eval_graph

    @property
    def ddp_bucket(self) -> StaticDDPBucket | None:
        """Static address-pinned FP32 DDP gradient bucket (or ``None`` when single-rank)."""
        return self._ddp_bucket

    @property
    def ddp_stream(self) -> Any:
        """Dedicated persistent non-blocking stream used for DDP warmup/capture/replay (or ``None``)."""
        return self._ddp_stream

    @property
    def ddp_bucket_bytes(self) -> int:
        """Allocated byte size of the static FP32 DDP gradient bucket (``0`` when single-rank)."""
        return int(self._ddp_bucket.nbytes) if self._ddp_bucket is not None else 0

    def run_eager(self) -> None:
        self.runner.run_eager()

    def capture(self, *, warmup: int = 1) -> None:
        self.runner.capture(warmup=warmup)

    def replay(self) -> None:
        self.runner.replay()

    def replay_n(self, count: int) -> None:
        self.runner.replay_n(count)

    def verify_graph_parity(self, *, strict: bool = True) -> GraphParityReport:
        """Verify bit-exact parity (0-bit diff) between eager ``fwd+bwd`` and captured ``CUDAGraph`` replay.

        Zeroes ``loss`` and every gradient buffer on GPU between the eager snapshot and the graph
        replay so stale eager outputs can never falsely pass. Never mutates parameters or optimizer state.
        """
        import sleek

        # 1. Run eager fwd+bwd and capture host bit snapshots
        self.runner.run_eager()
        sleek.cuda.synchronize()
        loss_name = self.step.loss_name
        eager_loss_raw, eager_loss_f32 = _tensor_raw_and_f32(self.runner.ctx[loss_name])
        eager_grads: dict[str, tuple[np.ndarray, np.ndarray]] = {
            wn: _tensor_raw_and_f32(self.runner.ctx[f"d_{wn}"]) for wn in self.step.wrt_names
        }

        # 2. Ensure standalone fwd+bwd CUDA graph is captured (already warmed by eager run above)
        if self.runner.cuda_graph is None:
            self.runner.capture(warmup=0)

        # 3. Clear loss & grad outputs on GPU, then replay captured graph
        self.runner.ctx[loss_name].fill_(0.0)
        for wn in self.step.wrt_names:
            self.runner.ctx[f"d_{wn}"].fill_(0.0)
        self.runner.replay()
        sleek.cuda.synchronize()

        # 4. Compare raw bytes bit-for-bit
        graph_loss_raw, graph_loss_f32 = _tensor_raw_and_f32(self.runner.ctx[loss_name])
        loss_exact = bool(np.array_equal(eager_loss_raw, graph_loss_raw))
        max_diff = 0.0 if loss_exact else float(np.max(np.abs(eager_loss_f32 - graph_loss_f32)))
        mismatched: list[str] = []
        for wn in self.step.wrt_names:
            g_raw, g_f32 = _tensor_raw_and_f32(self.runner.ctx[f"d_{wn}"])
            e_raw, e_f32 = eager_grads[wn]
            if not np.array_equal(e_raw, g_raw):
                mismatched.append(wn)
                d = float(np.max(np.abs(e_f32 - g_f32))) if e_f32.size else 0.0
                if d > max_diff:
                    max_diff = d

        nodes = int(self.runner.cuda_graph.nodes) if self.runner.cuda_graph is not None else 0
        report = GraphParityReport(
            passed=(loss_exact and not mismatched),
            loss_bit_exact=loss_exact,
            mismatched_grads=tuple(mismatched),
            max_abs_diff=max_diff,
            nodes=nodes,
        )
        if strict and not report.passed:
            raise AssertionError(report.explain())
        return report

    def profile_regions(self, *, warmup: int = 3, iters: int = 10) -> dict[str, Any]:
        """Measure per-region eager GPU latency vs. single-``CUDAGraph`` ``replay_n`` latency.

        Uses paired CUDA ``Event(enable_timing=True)`` timestamps around contiguous ``(phase, region)``
        spans (zero CUPTI overhead) and reports launch-overhead savings from graph replay.
        """
        import sleek

        n_warm = max(0, int(warmup))
        n_iters = max(1, int(iters))
        for _ in range(n_warm):
            self.runner.run_eager()
        if self.runner.cuda_graph is None:
            self.runner.capture(warmup=0)
        sleek.cuda.synchronize()

        # Eager per-region CUDA event timing
        recorded: list[tuple[str, Any, Any]] = []
        region_order: list[str] = []

        @contextlib.contextmanager
        def _event_hook(label: str):
            if label not in region_order:
                region_order.append(label)
            ev0 = sleek.cuda.Event(enable_timing=True)
            ev1 = sleek.cuda.Event(enable_timing=True)
            ev0.record()
            try:
                yield
            finally:
                ev1.record()
                recorded.append((label, ev0, ev1))

        ev_e0 = sleek.cuda.Event(enable_timing=True)
        ev_e1 = sleek.cuda.Event(enable_timing=True)
        ev_e0.record()
        for _ in range(n_iters):
            self.runner.run_eager(region_hook=_event_hook)
        ev_e1.record()
        sleek.cuda.synchronize()

        eager_total_ms = float(ev_e0.elapsed_time(ev_e1)) / float(n_iters)
        totals: dict[str, float] = {k: 0.0 for k in region_order}
        for label, ev0, ev1 in recorded:
            totals[label] += float(ev0.elapsed_time(ev1))

        # Full captured CUDA graph replay timing
        for _ in range(n_warm):
            self.runner.replay()
        sleek.cuda.synchronize()
        ev_g0 = sleek.cuda.Event(enable_timing=True)
        ev_g1 = sleek.cuda.Event(enable_timing=True)
        ev_g0.record()
        self.runner.replay_n(n_iters)
        ev_g1.record()
        sleek.cuda.synchronize()
        graph_replay_ms = float(ev_g0.elapsed_time(ev_g1)) / float(n_iters)

        sum_reg_ms = sum(v / float(n_iters) for v in totals.values())
        denom = max(sum_reg_ms, 1e-9)
        regions_out = [
            {
                "name": label,
                "ms": round(totals[label] / float(n_iters), 4),
                "pct": round(100.0 * (totals[label] / float(n_iters)) / denom, 1),
            }
            for label in region_order
        ]
        speedup = eager_total_ms / max(graph_replay_ms, 1e-9)
        return {
            "iters": n_iters,
            "graph_nodes": int(self.runner.cuda_graph.nodes),
            "eager_total_ms": round(eager_total_ms, 4),
            "graph_replay_ms": round(graph_replay_ms, 4),
            "graph_speedup_x": round(speedup, 2),
            "launch_overhead_saved_ms": round(max(0.0, eager_total_ms - graph_replay_ms), 4),
            "regions": regions_out,
        }

    def export_chrome_trace(
        self,
        path: str | Path,
        *,
        profile: bool = True,
        warmup: int = 2,
        iters: int = 5,
    ) -> Path:
        """Export a zero-PyTorch Perfetto / Chrome trace combining real GPU region timings and
        the static-slab live-VRAM counter track (``ph='C'``)."""
        if self.train_graph is not None:
            g = self.train_graph
        else:
            if self.runner.cuda_graph is None:
                self.runner.capture(warmup=1)
            g = self.runner.cuda_graph

        prof: dict[str, Any] | None = None
        reg_timings_us: dict[str, float] | None = None
        total_us = max(10.0, float(len(self.slab_plan.schedule)) * 10.0)
        if profile:
            prof = self.profile_regions(warmup=warmup, iters=iters)
            reg_timings_us = {r["name"]: float(r["ms"]) * 1000.0 for r in prof["regions"]}
            if reg_timings_us:
                total_us = max(1.0, sum(reg_timings_us.values()))

        # Build exact live-slab-bytes counter trajectory across every scheduled step
        live_rep = self.slab_plan.liveness_report(
            specs=self.runner.graph.specs,
            checkpoint_regions=self.step.checkpoint_regions,
        )
        n_steps = max(1, len(self.slab_plan.schedule))
        slab_events: list[tuple[float, int, str]] = []
        for idx, op in enumerate(self.slab_plan.schedule):
            live_b = sum(e.nbytes for e in live_rep.entries if e.birth <= idx <= e.death)
            ts_us = (float(idx) / float(n_steps)) * total_us
            slab_events.append((ts_us, int(live_b), f"{op.phase}:{op.block.name}"))

        return g.export_chrome_trace(
            path,
            region_timings_us=reg_timings_us,
            slab_events=slab_events,
            name=f"AutogradStep({self.step.name})",
            other_data={
                "step_name": self.step.name,
                "slab_peak_bytes": int(self.slab_plan.planned_transient_bytes),
                "slab_naive_bytes": int(self.slab_plan.naive_transient_bytes),
                "persistent_bytes": int(self.slab_plan.persistent_bytes),
                "profile": prof,
            },
        )

    def grads(self) -> dict[str, Any]:
        return {wn: self.runner.ctx[f"d_{wn}"] for wn in self.step.wrt_names}

    def loss_tensor(self):
        """Return the device scalar loss tensor (no host sync)."""
        return self.runner.ctx[self.step.loss_name]

    def loss(self) -> float:
        """Synchronize and return the scalar FP32 loss value on host."""
        return float(self.runner.ctx[self.step.loss_name].cpu().numpy().reshape(-1)[0])

    def aux_tensors(self) -> dict[str, Any]:
        """Return device views of all persistent auxiliary output tensors (zero host sync)."""
        return {k: self.runner.ctx[tname] for k, tname in self.step.aux_names.items()}

    def aux_numpy(self) -> dict[str, np.ndarray]:
        """Copy all persistent auxiliary outputs to host as NumPy arrays.

        ``bfloat16`` tensors are converted to ``float32``; other dtypes preserve their native NumPy dtype.
        """
        out: dict[str, np.ndarray] = {}
        for k, tname in self.step.aux_names.items():
            t = self.runner.ctx[tname]
            arr = np.ascontiguousarray(t.cpu().numpy())
            if str(t.dtype.name) == "bfloat16":
                out[k] = bf16_u16_to_f32(arr)
            else:
                out[k] = arr.copy()
        return out

    def capture_eval_step(self, *, warmup: int = 1) -> None:
        """Capture forward-only evaluation into a standalone uploaded ``CUDAGraph`` (zero param/grad/opt mutation)."""
        import sleek

        if self._eval_graph is not None:
            self._eval_graph.reset()
            self._eval_graph = None

        st = self._ddp_stream
        n_warm = max(0, int(warmup))
        if st is not None:
            sleek.cuda.synchronize()
            with sleek.cuda.stream(st):
                for _ in range(n_warm):
                    self.runner.run_forward_eager()
            st.synchronize()
        else:
            for _ in range(n_warm):
                self.runner.run_forward_eager()
            sleek.cuda.synchronize()

        g = sleek.cuda.CUDAGraph()
        with sleek.cuda.graph(g, stream=st, capture_error_mode="thread_local"):
            with sleek.cuda.graph_region("eval_fwd"):
                self.runner.run_forward_eager()
        g.upload(st)
        if st is not None:
            st.synchronize()
        else:
            sleek.cuda.synchronize()
        self._eval_graph = g

    def eval_step(self) -> None:
        """Replay the captured forward-only ``CUDAGraph`` once (zero allocations, zero param/grad/opt mutation)."""
        if self._eval_graph is None:
            raise RuntimeError("capture_eval_step() must be called before eval_step()")
        self._eval_graph.replay(self._ddp_stream)

    def capture_train_step(self, opt, *, warmup: int = 1, post_step_fn=None, dist_group=None) -> None:
        """Capture ``[forward + backward[ + ddp] + opt.step(grads)[ + post_step_fn()]]`` into ONE ``CUDAGraph``.

        Pre-binds optimizer kernels without mutating weights or bias-correction step counters during
        warmup, then captures the full training step and uploads the graph via ``cuGraphUpload``.
        When ``dist_group`` has ``world_size > 1``, allocates ONE static address-pinned FP32
        :class:`StaticDDPBucket` and captures ``ddp_pack``, ``ddp_all_reduce``, and ``ddp_unpack_avg``
        regions directly between ``fwd_bwd`` and ``adamw_step`` (0 allocations, 0 host syncs).
        When ``post_step_fn`` is provided (e.g. hyperspherical weight retraction), its zero-allocation
        pre-compiled GPU kernels are captured right after ``opt.step(grads)`` inside the same graph.
        """
        import sleek

        grads = self.grads()
        _rank, world_size = validate_dist_group(dist_group)
        has_ddp = dist_group is not None and world_size > 1
        self._train_post_step_fn = post_step_fn

        if not has_ddp:
            self._ddp_bucket = None
            self._ddp_eager_train = False
            opt.prepare(grads)
            for _ in range(int(warmup)):
                self.runner.run_eager()
            sleek.cuda.synchronize()
            saved_count = int(opt.step_count)
            g = sleek.cuda.CUDAGraph()
            try:
                with sleek.cuda.graph(g, capture_error_mode="thread_local"):
                    with sleek.cuda.graph_region("fwd_bwd"):
                        self.runner.run_eager()
                    with sleek.cuda.graph_region("adamw_step"):
                        opt.step(grads)
                    if post_step_fn is not None:
                        with sleek.cuda.graph_region("post_step"):
                            post_step_fn()
            finally:
                # Capture records the GPU kernels without executing them; restore host counter cleanly
                opt.step_count = saved_count
            g.upload()
            sleek.cuda.synchronize()
            self._train_graph = g
            self._train_opt = opt
            return

        lock = _gpu_lock_for(dist_group)
        capturable = bool(getattr(dist_group, "graph_capturable", True))
        if capturable and self._ddp_stream is None:
            self._ddp_stream = sleek.cuda.Stream()
        ddp_st = self._ddp_stream if capturable else None
        with lock:
            opt.prepare(grads)
            self._ddp_bucket = StaticDDPBucket(
                grads,
                self.step.wrt_names,
                dist_group,
                locality_domain=self._locality_domain,
                target=self._target,
                allow_spill=self._allow_spill,
            )
            # Ensure bucket/arena init on stream 0 finishes before non-blocking ddp_st runs
            sleek.cuda.synchronize()
            st_ctx = sleek.cuda.stream(ddp_st) if ddp_st is not None else contextlib.nullcontext()
            with st_ctx:
                for _ in range(int(warmup)):
                    self.runner.run_eager()
                # Warm pack, collective, and unpack once outside capture (never touching opt.step / weights)
                self._ddp_bucket.run_pack(stream=ddp_st)
                if ddp_st is None:
                    sleek.cuda.synchronize()
        if ddp_st is not None:
            with sleek.cuda.stream(ddp_st):
                self._ddp_bucket.run_collective(stream=ddp_st)
                self._ddp_bucket.run_unpack_avg(stream=ddp_st)
            ddp_st.synchronize()
        else:
            self._ddp_bucket.run_collective()
            with lock:
                self._ddp_bucket.run_unpack_avg()
                sleek.cuda.synchronize()

        if not capturable:
            self._train_graph = None
            self._train_opt = opt
            self._ddp_eager_train = True
            return

        saved_count = int(opt.step_count)
        g = sleek.cuda.CUDAGraph()
        try:
            with sleek.cuda.graph(g, stream=ddp_st, capture_error_mode="thread_local"):
                with sleek.cuda.graph_region("fwd_bwd"):
                    self.runner.run_eager()
                with sleek.cuda.graph_region("ddp_pack"):
                    self._ddp_bucket.run_pack(stream=ddp_st)
                with sleek.cuda.graph_region("ddp_all_reduce"):
                    self._ddp_bucket.run_collective(stream=ddp_st)
                with sleek.cuda.graph_region("ddp_unpack_avg"):
                    self._ddp_bucket.run_unpack_avg(stream=ddp_st)
                with sleek.cuda.graph_region("adamw_step"):
                    opt.step(grads)
                if post_step_fn is not None:
                    with sleek.cuda.graph_region("post_step"):
                        post_step_fn()
        finally:
            opt.step_count = saved_count
        g.upload(ddp_st)
        if ddp_st is not None:
            ddp_st.synchronize()
        else:
            sleek.cuda.synchronize()
        self._train_graph = g
        self._train_opt = opt
        self._ddp_eager_train = False

    def train_step(self) -> None:
        """Replay the captured single-graph ``[fwd + bwd[ + ddp] + opt.step]`` once."""
        if self._ddp_eager_train:
            import sleek

            assert self._ddp_bucket is not None and self._train_opt is not None
            lock = _gpu_lock_for(self._ddp_bucket.dist_group)
            with lock:
                self.runner.run_eager()
                self._ddp_bucket.run_pack()
                sleek.cuda.synchronize()
            self._ddp_bucket.run_collective()
            with lock:
                self._ddp_bucket.run_unpack_avg()
                self._train_opt.step(self.grads())
                if self._train_post_step_fn is not None:
                    self._train_post_step_fn()
                sleek.cuda.synchronize()
            return
        if self._train_graph is None:
            raise RuntimeError("capture_train_step(opt) must be called before train_step()")
        self._train_graph.replay(self._ddp_stream)
        self._train_opt.step_count += 1

    def train_steps(self, count: int) -> None:
        """Replay ``count`` complete ``[fwd + bwd[ + ddp] + opt.step]`` iterations in tight Rust (0 syncs/allocs)."""
        n = int(count)
        if n <= 0:
            return
        if self._ddp_eager_train:
            for _ in range(n):
                self.train_step()
            return
        if self._train_graph is None:
            raise RuntimeError("capture_train_step(opt) must be called before train_steps()")
        self._train_graph.replay_n(n, self._ddp_stream)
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

    def capture_accum_step(
        self,
        opt,
        *,
        micro_steps: int,
        warmup: int = 1,
        post_step_fn=None,
        dist_group=None,
    ) -> None:
        """Capture zero-allocation static-arena gradient accumulation into two uploaded ``CUDAGraph``s.

        Allocates ONE static 16-byte-aligned FP32 ``Arena`` for accumulated gradients across all
        trainable parameters, then captures:
          - ``accum_step()``: ``[fwd + bwd + accum[p] += grads[p]]`` (replay ``micro_steps`` times)
          - ``apply_accum()``: ``[scale (or ddp_pack + ddp_all_reduce + ddp_unpack_avg) + opt.step + zero_accum]``
        When ``dist_group`` has ``world_size > 1``, gradients are communicated ONCE per optimizer step
        inside ``apply_graph`` with combined scale ``1 / (micro_steps * world_size)``.
        Zero weights or optimizer moments are mutated during capture; ``0`` allocations occur during replay.
        """
        import sleek

        from ..arena import Arena, Layout

        k_steps = int(micro_steps)
        if k_steps <= 0:
            raise ValueError(f"micro_steps must be > 0, got {micro_steps}")

        _rank, world_size = validate_dist_group(dist_group)
        has_ddp = dist_group is not None and world_size > 1
        lock = _gpu_lock_for(dist_group)
        capturable = bool(getattr(dist_group, "graph_capturable", True)) if has_ddp else True

        grads = self.grads()
        layout_items = [(wn, tuple(int(d) for d in grads[wn].shape)) for wn in self.step.wrt_names]
        acc_layout = Layout([("accum", layout_items)], align=16)

        with lock:
            self._accum_arena = Arena(
                acc_layout,
                {"acc": sleek.float32},
                device="cuda",
                locality_domain=self._locality_domain,
            )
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
                if (not has_ddp) and k_steps > 1:
                    k_sc = _make_accum_scale_kernel(
                        self._accum_kernels,
                        narrow,
                        target=self._target,
                        allow_spill=self._allow_spill,
                    )
                    scale_ops.append(k_sc.prepare(acc=a2, scale=inv_k, acc_out=a2))

            opt.prepare(accum_views)
            if has_ddp:
                self._ddp_bucket = StaticDDPBucket(
                    accum_views,
                    self.step.wrt_names,
                    dist_group,
                    scale=1.0 / float(k_steps * world_size),
                    locality_domain=self._locality_domain,
                    target=self._target,
                    allow_spill=self._allow_spill,
                )
            else:
                self._ddp_bucket = None

            for _ in range(int(warmup)):
                self.runner.run_eager()
            sleek.cuda.synchronize()
            self._accum_arena.storage("acc").fill_(0.0)
            if has_ddp:
                assert self._ddp_bucket is not None
                self._ddp_bucket.run_pack()
                sleek.cuda.synchronize()

        if has_ddp and capturable and self._ddp_stream is None:
            self._ddp_stream = sleek.cuda.Stream()
        ddp_st = self._ddp_stream if (has_ddp and capturable) else None

        if has_ddp:
            assert self._ddp_bucket is not None
            if ddp_st is not None:
                with sleek.cuda.stream(ddp_st):
                    self._ddp_bucket.run_collective(stream=ddp_st)
                    self._ddp_bucket.run_unpack_avg(stream=ddp_st)
                    self._accum_arena.storage("acc").fill_(0.0)
                ddp_st.synchronize()
            else:
                self._ddp_bucket.run_collective()
                with lock:
                    self._ddp_bucket.run_unpack_avg()
                    self._accum_arena.storage("acc").fill_(0.0)
                    sleek.cuda.synchronize()

        self._accum_add_ops = add_ops
        self._accum_post_step_fn = post_step_fn
        if has_ddp and not capturable:
            self._accum_graph = None
            self._apply_graph = None
            self._accum_opt = opt
            self._accum_micro_steps = k_steps
            self._ddp_eager_accum = True
            return

        g_acc = sleek.cuda.CUDAGraph()
        with sleek.cuda.graph(g_acc, stream=ddp_st, capture_error_mode="thread_local"):
            with sleek.cuda.graph_region("fwd_bwd"):
                self.runner.run_eager()
            with sleek.cuda.graph_region("grad_accum"):
                for op in add_ops:
                    op()
        g_acc.upload(ddp_st)

        saved_count = int(opt.step_count)
        g_app = sleek.cuda.CUDAGraph()
        try:
            with sleek.cuda.graph(g_app, stream=ddp_st, capture_error_mode="thread_local"):
                if has_ddp:
                    assert self._ddp_bucket is not None
                    with sleek.cuda.graph_region("ddp_pack"):
                        self._ddp_bucket.run_pack(stream=ddp_st)
                    with sleek.cuda.graph_region("ddp_all_reduce"):
                        self._ddp_bucket.run_collective(stream=ddp_st)
                    with sleek.cuda.graph_region("ddp_unpack_avg"):
                        self._ddp_bucket.run_unpack_avg(stream=ddp_st)
                elif scale_ops:
                    with sleek.cuda.graph_region("grad_scale"):
                        for op in scale_ops:
                            op()
                with sleek.cuda.graph_region("adamw_step"):
                    opt.step(accum_views)
                if post_step_fn is not None:
                    with sleek.cuda.graph_region("post_step"):
                        post_step_fn()
                with sleek.cuda.graph_region("zero_accum"):
                    self._accum_arena.storage("acc").fill_(0.0)
        finally:
            opt.step_count = saved_count
        g_app.upload(ddp_st)
        if ddp_st is not None:
            ddp_st.synchronize()
        else:
            sleek.cuda.synchronize()

        self._accum_graph = g_acc
        self._apply_graph = g_app
        self._accum_opt = opt
        self._accum_micro_steps = k_steps
        self._ddp_eager_accum = False

    def accum_step(self) -> None:
        """Replay one captured micro-batch ``[fwd + bwd + grad_accum += grads]`` step (0 allocations)."""
        if self._ddp_eager_accum:
            import sleek

            assert self._ddp_bucket is not None
            with _gpu_lock_for(self._ddp_bucket.dist_group):
                self.runner.run_eager()
                for op in self._accum_add_ops:
                    op()
                sleek.cuda.synchronize()
            return
        if self._accum_graph is None:
            raise RuntimeError("capture_accum_step(opt, micro_steps=...) must be called before accum_step()")
        self._accum_graph.replay(self._ddp_stream)

    def apply_accum(self) -> None:
        """Scale (and optionally AllReduce) accumulated gradients, apply ``AdamW``, and zero accumulators."""
        if self._ddp_eager_accum:
            import sleek

            assert self._ddp_bucket is not None and self._accum_opt is not None
            lock = _gpu_lock_for(self._ddp_bucket.dist_group)
            with lock:
                self._ddp_bucket.run_pack()
                sleek.cuda.synchronize()
            self._ddp_bucket.run_collective()
            with lock:
                self._ddp_bucket.run_unpack_avg()
                self._accum_opt.step(self._accum_grads)
                if self._accum_post_step_fn is not None:
                    self._accum_post_step_fn()
                self._accum_arena.storage("acc").fill_(0.0)
                sleek.cuda.synchronize()
            return
        if self._apply_graph is None:
            raise RuntimeError("capture_accum_step(opt, micro_steps=...) must be called before apply_accum()")
        self._apply_graph.replay(self._ddp_stream)
        self._accum_opt.step_count += 1


