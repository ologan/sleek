# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Static-slab, single-``CUDAGraph`` GPU runner for ``sleek.autograd``."""
from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .._dtype import bf16_u16_to_f32
from ..dsl._core.graph.slabs import SlabPlan
from ..graph.runner import StepGraphRunner
from ..ptx import resolve_target, supports_pdl
from ._ddp import StaticDDPBucket, validate_dist_group
from ._gpu_kernels import _make_accum_add_kernel, _make_accum_scale_kernel, _to_2d
from ._kernels._common import load_named_cubin_kernel
from ._mt_desc import (
    MT_THREADS,
    can_use_mt_descriptors,
    pack_mt_descriptors,
    upload_mt_descriptors,
)
from ._optim_base import StaticArenaOptimizer, _optim_device_id
from ._sr_cute import (
    compile_loss_accum_f32_cubin,
    compile_mt_grad_accum_f32_cubin,
    compile_mt_grad_scale_f32_cubin,
)

_MT_ACCUM_MAX_BLOCKS = 1536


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
        self._full_accum_graph: Any = None
        self._weight_quant_graph: Any = None
        self._eval_graph: Any = None
        self._accum_opt: Any = None
        self._accum_kernels: dict[tuple[Any, ...], Any] = {}
        self._accum_micro_steps: int = 0
        self._accum_micro_idx: int = 0
        self._hoisted_mx8_weights: bool = False
        self._accum_loss_buf: Any = None
        self._accum_loss_add_op: Any = None
        self._accum_loss_finalize_op: Any = None
        self._accum_loss_single_first_op: Any = None
        self._accum_loss_single_add_op: Any = None
        self._mt_accum_desc_buf: Any = None
        self._mt_accum_ends_buf: Any = None
        self._mt_scale_desc_buf: Any = None
        self._mt_scale_ends_buf: Any = None
        self._micro_batch_slots: list[dict[str, Any]] = []
        self._single_graph_micro_steps: bool = False
        self._grad_accum_launches_per_micro: int = 0
        self._grad_scale_launches: int = 0
        self._uses_fused_grad_scale: bool = False
        self._accum_scale_ops: list[Any] = []
        self._target: str | None = None
        self._allow_spill: bool = False
        self._locality_domain: int | None = None
        self._enable_pdl: bool = True
        self._green_ctx: Any = None
        self._exec_stream: Any = None
        self._ddp_bucket: StaticDDPBucket | None = None
        self._ddp_stream: Any = None
        self._ddp_eager_train: bool = False
        self._ddp_eager_accum: bool = False
        self._train_post_step_fn: Any = None
        self._accum_post_step_fn: Any = None
        self._accum_add_ops: list[Any] = []
        self._grad_scaler: Any = None
        self._loss_seed_reset_found_inf: bool = True
        self._orig_loss_seed_bwd: Any = None
        self._loss_seed_bound_scaler: bool = False
        sg_aliases = dict(getattr(runner.graph, "_reshape_aliases", {}) or {})
        self.reshape_aliases: dict[str, str] = sg_aliases
        self.eliminated_reshape_copies: int = int(getattr(runner.graph, "_eliminated_reshape_copies", 0) or 0)
        for alias_name, root_name in sg_aliases.items():
            if alias_name not in runner.ctx and root_name in runner.ctx:
                sp = runner.graph.specs.get(alias_name)
                if sp is not None:
                    runner.ctx[alias_name] = runner.ctx[root_name].view(*sp.shape)

    def close(self) -> None:
        """Destroy captured training/accumulation/eval ``CUDAGraph``s immediately (safe before closing ``dist_group``)."""
        for attr in (
            "_train_graph",
            "_accum_graph",
            "_apply_graph",
            "_full_accum_graph",
            "_weight_quant_graph",
            "_eval_graph",
        ):
            g = getattr(self, attr, None)
            setattr(self, attr, None)
            if g is not None:
                g.reset()
        self._micro_batch_slots.clear()
        self._hoisted_mx8_weights = False
        self._accum_micro_idx = 0
        self._exec_stream = None
        if self.runner.cuda_graph is not None:
            self.runner.cuda_graph.reset()

    def set_green_ctx(self, green_ctx: Any) -> None:
        """Bind a ``GreenContext`` so graph warmups, captures, and replays execute on its stream."""
        self._green_ctx = green_ctx
        self._exec_stream = green_ctx.stream() if green_ctx is not None else None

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
    def full_accum_graph(self):
        """Captured single full-step ``K x [fwd+bwd+grad_accum] + opt + zero_accum`` ``CUDAGraph`` (or ``None``)."""
        return self._full_accum_graph

    @property
    def grad_accum_launches_per_micro(self) -> int:
        """Number of ``grad_accum`` kernel launches executed per micro-step (``1`` when MT PTX path is active)."""
        return int(self._grad_accum_launches_per_micro)

    @property
    def grad_scale_launches(self) -> int:
        """Number of standalone ``grad_scale`` kernel launches per optimizer step (``0`` when tick-folded)."""
        return int(self._grad_scale_launches)

    @property
    def uses_fused_grad_scale(self) -> bool:
        """Return True when ``1 / micro_steps`` scaling is folded into the optimizer tick/clip kernel."""
        return bool(self._uses_fused_grad_scale)

    @property
    def single_graph_micro_steps(self) -> bool:
        """Return True when all ``micro_steps`` + optimizer step are captured in ONE ``CUDAGraph``."""
        return bool(self._single_graph_micro_steps)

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
    def green_ctx(self) -> Any:
        """Bound ``GreenContext`` partitioning execution SMs (or ``None``)."""
        return self._green_ctx

    @property
    def exec_stream(self) -> Any:
        """Active non-blocking execution stream (DDP stream or ``GreenContext`` stream, else ``None``)."""
        return self._ddp_stream if self._ddp_stream is not None else self._exec_stream

    @property
    def weight_quant_graph(self):
        """Captured leading hoisted MXFP8 weight-quantization ``CUDAGraph`` for 2-graph accumulation (or ``None``)."""
        return self._weight_quant_graph

    @property
    def hoisted_mx8_weights(self) -> bool:
        """Return True when leading ``mx8_quant_w`` blocks are hoisted outside the ``micro_steps`` loop."""
        return bool(self._hoisted_mx8_weights)

    @property
    def ddp_bucket_bytes(self) -> int:
        """Allocated byte size of the static FP32 DDP gradient bucket (``0`` when single-rank)."""
        return int(self._ddp_bucket.nbytes) if self._ddp_bucket is not None else 0

    @property
    def grad_scaler(self) -> Any:
        """Bound :class:`GradScaler` driving device-side loss scaling (or ``None``)."""
        return self._grad_scaler

    def bind_grad_scaler(self, scaler: Any) -> None:
        """Bind (or detach when ``None``) a zero-host-sync :class:`GradScaler` to the ``_loss_seed`` block."""
        self._grad_scaler = scaler
        loss_seed_blk = None
        for blk in self.runner.graph.blocks:
            if blk.kind == "_loss_seed" or blk.name == "_loss_seed":
                loss_seed_blk = blk
                break

        if scaler is None or not bool(getattr(scaler, "enabled", False)):
            if self._orig_loss_seed_bwd is not None and loss_seed_blk is not None:
                self.runner.graph.bind(loss_seed_blk.name, backward_fn=self._orig_loss_seed_bwd)
            self._loss_seed_bound_scaler = False
            return

        scaler.bind(device="cuda", locality_domain=self._locality_domain)
        loss_scale_name = getattr(self.runner.graph, "_loss_scale_name", None)
        found_inf_name = getattr(self.runner.graph, "_found_inf_name", None)
        if loss_scale_name and loss_scale_name in self.runner.ctx:
            self.runner.ctx[loss_scale_name] = scaler._s_scale
            if found_inf_name and found_inf_name in self.runner.ctx:
                self.runner.ctx[found_inf_name] = scaler._s_found_inf
                self._loss_seed_bound_scaler = True
            else:
                self._loss_seed_bound_scaler = False
            return

        if loss_seed_blk is not None and loss_seed_blk.bwd_outputs:
            if self._orig_loss_seed_bwd is None:
                self._orig_loss_seed_bwd = loss_seed_blk.backward_fn
            seed_g = loss_seed_blk.bwd_outputs[0]
            unused_gs = loss_seed_blk.bwd_outputs[1:]

            def _scaled_seed_gpu(ctx, _sg=seed_g, _un=unused_gs, _sc=scaler, _runner=self):
                _sc.seed_loss_scale(
                    ctx[_sg],
                    reset_found_inf=_runner._loss_seed_reset_found_inf,
                    target=_runner._target,
                    pdl=_runner._enable_pdl,
                    allow_spill=_runner._allow_spill,
                )
                for u in _un:
                    ctx[u].fill_(0.0)

            self.runner.graph.bind(loss_seed_blk.name, backward_fn=_scaled_seed_gpu)
            self._loss_seed_bound_scaler = True

    def _sync_opt_grad_scaler(self, opt: Any, *, external_reset: bool) -> Any:
        """Synchronize ``GradScaler`` attachment between this runner and ``opt`` before capture."""
        scaler = (
            self._grad_scaler
            if (self._grad_scaler is not None and bool(getattr(self._grad_scaler, "enabled", False)))
            else getattr(opt, "grad_scaler", None)
        )
        if scaler is not None and bool(getattr(scaler, "enabled", False)):
            if getattr(opt, "grad_scaler", None) is not scaler and callable(getattr(opt, "bind_grad_scaler", None)):
                opt.bind_grad_scaler(scaler)
            self.bind_grad_scaler(scaler)
            if hasattr(opt, "_scaler_reset_externally"):
                opt._scaler_reset_externally = bool(external_reset and self._loss_seed_bound_scaler)
            return scaler
        if hasattr(opt, "_scaler_reset_externally"):
            opt._scaler_reset_externally = False
        return None

    def _hoisted_mx8_ops(self) -> tuple[Any, ...]:
        return tuple(
            op
            for op in self.runner.plan.schedule
            if op.phase == "fwd" and op.block.kind in ("mx8_quant_w", "nvfp4_quant_w")
        )

    def _can_hoist_mx8_weights_across_micro_steps(self) -> bool:
        """Return True when leading ``mx8_quant_w`` blocks exist and their outputs never alias any other slab buffer."""
        hoisted_ops = self._hoisted_mx8_ops()
        if not hoisted_ops:
            return False
        plan = self.runner.plan
        hoisted_outs: set[str] = set()
        for op in hoisted_ops:
            hoisted_outs.update(op.writes)
        for name in hoisted_outs:
            pl = plan.placements.get(name)
            if pl is None:
                continue
            for other_name, opl in plan.placements.items():
                if other_name == name or opl.pool != pl.pool:
                    continue
                if pl.slab_offset < opl.end_offset and opl.slab_offset < pl.end_offset:
                    return False
        return True

    def run_eager_hoisted_prefix(self) -> int:
        """Execute only leading hoisted ``mx8_quant_w`` weight-quantization blocks eagerly on the current stream."""
        blocks_by_name = {b.name: b for b in self.runner.graph.blocks}
        strict_ctx = bool(self.runner.strict_ctx)
        ctx = self.runner.ctx
        count = 0
        for op in self.runner.plan.schedule:
            if op.phase != "fwd" or op.block.kind not in ("mx8_quant_w", "nvfp4_quant_w"):
                continue
            blk = blocks_by_name.get(op.block.name, op.block)
            fn = blk.forward_fn
            if fn is not None:
                if strict_ctx:
                    allowed = dict.fromkeys((*op.reads, *op.writes))
                    fn({k: ctx[k] for k in allowed if k in ctx})
                else:
                    fn(ctx)
                count += 1
        return count

    def run_eager(self, *, skip_hoisted_weights: bool = False) -> None:
        """Execute forward + backward blocks eagerly, optionally skipping leading ``mx8_quant_w`` blocks."""
        if not skip_hoisted_weights:
            self.runner.run_eager()
            return
        import sleek

        from ..dsl._core.graph.slabs import _RUN_TLS

        plan = self.runner.plan
        ctx = self.runner.ctx
        strict_ctx = bool(self.runner.strict_ctx)
        blocks_by_name = {b.name: b for b in self.runner.graph.blocks}
        hoisted_outs: set[str] = set()
        ops_to_run = []
        for op in plan.schedule:
            if op.phase == "fwd" and op.block.kind in ("mx8_quant_w", "nvfp4_quant_w"):
                hoisted_outs.update(op.writes)
                continue
            ops_to_run.append(op)

        poison_fn = self.runner._poison_dead if self.runner.poison_freed else None
        dying_at: dict[int, list[Any]] = {}
        if poison_fn is not None:
            for pl in plan.placements.values():
                if pl.name not in hoisted_outs:
                    dying_at.setdefault(pl.death, []).append(pl)

        hook = sleek.cuda.graph_region if sleek.cuda.is_capturing() else None

        def _exec_one(op, blk, fn) -> None:
            if fn is not None:
                prev_rc = bool(getattr(_RUN_TLS, "recomputing", False))
                if blk.is_recompute:
                    _RUN_TLS.recomputing = True
                try:
                    if strict_ctx:
                        allowed = dict.fromkeys((*op.reads, *op.writes))
                        fn({k: ctx[k] for k in allowed if k in ctx})
                    else:
                        fn(ctx)
                finally:
                    if blk.is_recompute:
                        _RUN_TLS.recomputing = prev_rc
            if poison_fn is not None:
                dead = dying_at.get(op.index)
                if dead:
                    poison_fn(op, tuple(dead))

        if hook is None:
            for op in ops_to_run:
                blk = blocks_by_name.get(op.block.name, op.block)
                fn = blk.forward_fn if op.phase == "fwd" else blk.backward_fn
                _exec_one(op, blk, fn)
        else:
            active_label: str | None = None
            active_cm: Any = None
            try:
                for op in ops_to_run:
                    blk = blocks_by_name.get(op.block.name, op.block)
                    fn = blk.forward_fn if op.phase == "fwd" else blk.backward_fn
                    if fn is not None:
                        ptag = "recompute" if blk.is_recompute else op.phase
                        label = f"{ptag}/{blk.region}" if blk.region else ptag
                        if label != active_label:
                            if active_cm is not None:
                                active_cm.__exit__(None, None, None)
                                active_cm = None
                            active_cm = hook(label)
                            active_cm.__enter__()
                            active_label = label
                    _exec_one(op, blk, fn)
            finally:
                if active_cm is not None:
                    active_cm.__exit__(None, None, None)

        if self.runner.post_backward_fn is not None:
            if hook is not None:
                with hook("post_backward"):
                    self.runner.post_backward_fn(ctx)
            else:
                self.runner.post_backward_fn(ctx)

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
        elif self._full_accum_graph is not None:
            g = self._full_accum_graph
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

    def accum_loss_tensor(self):
        """Return the device scalar FP32 accumulated average loss tensor for the completed step (zero host sync)."""
        if self._accum_loss_buf is None:
            raise RuntimeError("capture_accum_step/capture_single_accum_step must be called before accum_loss_tensor()")
        return self._accum_loss_buf[1:2]

    def accum_loss(self) -> float:
        """Synchronize once and return the completed multi-micro-step average FP32 loss on host."""
        return float(self.accum_loss_tensor().cpu().numpy().reshape(-1)[0])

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

        st = self.exec_stream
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
        self._eval_graph.replay(self.exec_stream)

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
        if getattr(opt, "grad_scale", 1.0) != 1.0 and callable(getattr(opt, "set_grad_scale", None)):
            opt.set_grad_scale(1.0)
        self._loss_seed_reset_found_inf = True
        self._sync_opt_grad_scaler(opt, external_reset=True)
        _rank, world_size = validate_dist_group(dist_group)
        has_ddp = dist_group is not None and world_size > 1
        self._train_post_step_fn = post_step_fn

        if not has_ddp:
            self._ddp_bucket = None
            self._ddp_eager_train = False
            st = self.exec_stream
            opt.prepare(grads)
            if st is not None:
                sleek.cuda.synchronize()
                with sleek.cuda.stream(st):
                    for _ in range(int(warmup)):
                        self.runner.run_eager()
                st.synchronize()
            else:
                for _ in range(int(warmup)):
                    self.runner.run_eager()
                sleek.cuda.synchronize()
            saved_count = int(opt.step_count)
            g = sleek.cuda.CUDAGraph()
            try:
                with sleek.cuda.graph(g, stream=st, capture_error_mode="thread_local"):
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
            g.upload(st)
            if st is not None:
                st.synchronize()
            else:
                sleek.cuda.synchronize()
            self._train_graph = g
            self._train_opt = opt
            return

        lock = _gpu_lock_for(dist_group)
        capturable = bool(getattr(dist_group, "graph_capturable", True))
        if capturable and self._ddp_stream is None:
            self._ddp_stream = self._exec_stream if self._exec_stream is not None else sleek.cuda.Stream()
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
        self._train_graph.replay(self.exec_stream)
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
        self._train_graph.replay_n(n, self.exec_stream)
        self._train_opt.step_count += n

    def accum_grads(self) -> dict[str, Any]:
        """Return static-arena FP32 accumulated gradient buffers (available after ``capture_accum_step``)."""
        if not self._accum_grads:
            raise RuntimeError("capture_accum_step(opt, micro_steps=...) must be called before accum_grads()")
        return dict(self._accum_grads)

    def zero_accum(self) -> None:
        """Zero the static-arena gradient accumulation and scalar loss accumulator buffers on GPU (0 allocations)."""
        if self._accum_arena is None:
            raise RuntimeError("capture_accum_step(opt, micro_steps=...) must be called before zero_accum()")
        self._accum_arena.storage("acc").fill_(0.0)
        if self._accum_loss_buf is not None:
            self._accum_loss_buf.fill_(0.0)
        self._accum_micro_idx = 0

    def _build_mt_grad_accum_ops(
        self,
        accum_views: dict[str, Any],
        grads: dict[str, Any],
    ) -> list[Any]:
        """Build 1-launch multi-tensor FP32 ``grad_accum`` op (with automatic fallback for exotic dtypes)."""
        accum_list = [accum_views[wn] for wn in self.step.wrt_names]
        grad_list = [grads[wn] for wn in self.step.wrt_names]
        if can_use_mt_descriptors(
            accum_list,
            grad_list,
            allowed_primary_dtypes=("float32",),
            allowed_secondary_dtypes=("float32", "bfloat16", "float16"),
        ):
            eff_target = str(resolve_target(self._target))
            layout = pack_mt_descriptors(
                accum_list,
                grad_list,
                max_blocks=_MT_ACCUM_MAX_BLOCKS,
                blocks_per_sm=8,
                target=eff_target,
            )
            if layout.total_chunks == 0:
                self._mt_accum_desc_buf = None
                self._mt_accum_ends_buf = None
                return []

            desc_gpu, ends_gpu = upload_mt_descriptors(layout, locality_domain=self._locality_domain)
            self._mt_accum_desc_buf = desc_gpu
            self._mt_accum_ends_buf = ends_gpu

            use_pdl = bool(self._enable_pdl) and supports_pdl(eff_target)
            dev_id = _optim_device_id()
            acc_name, acc_cubin, _, _ = compile_mt_grad_accum_f32_cubin(
                eff_target,
                pdl=use_pdl,
                allow_spill=self._allow_spill,
            )
            nk_acc = load_named_cubin_kernel(
                "autograd",
                ("mt_grad_accum_f32", eff_target, use_pdl, dev_id),
                acc_name,
                acc_cubin,
            )
            acc_args: list[Any] = [
                desc_gpu,
                ends_gpu,
                ("u32", layout.n_tensors),
                ("u32", layout.total_chunks),
            ]
            return [
                lambda _nk=nk_acc, _nb=layout.num_blocks, _a=acc_args, _pdl=use_pdl: _nk.launch(
                    (_nb, 1, 1), (MT_THREADS, 1, 1), _a, pdl=_pdl
                )
            ]

        self._mt_accum_desc_buf = None
        self._mt_accum_ends_buf = None
        add_ops: list[Any] = []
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
        return add_ops

    def _build_mt_grad_scale_ops(
        self,
        accum_views: dict[str, Any],
        inv_k: float,
    ) -> list[Any]:
        """Build 1-launch multi-tensor FP32 ``grad_scale`` fallback op for non-fused optimizers."""
        accum_list = [accum_views[wn] for wn in self.step.wrt_names]
        if can_use_mt_descriptors(accum_list, allowed_primary_dtypes=("float32",)):
            eff_target = str(resolve_target(self._target))
            layout = pack_mt_descriptors(
                accum_list,
                max_blocks=_MT_ACCUM_MAX_BLOCKS,
                blocks_per_sm=8,
                target=eff_target,
            )
            if layout.total_chunks == 0:
                self._mt_scale_desc_buf = None
                self._mt_scale_ends_buf = None
                return []

            desc_gpu, ends_gpu = upload_mt_descriptors(layout, locality_domain=self._locality_domain)
            self._mt_scale_desc_buf = desc_gpu
            self._mt_scale_ends_buf = ends_gpu

            use_pdl = bool(self._enable_pdl) and supports_pdl(eff_target)
            dev_id = _optim_device_id()
            sc_name, sc_cubin, _, _ = compile_mt_grad_scale_f32_cubin(
                eff_target,
                pdl=use_pdl,
                allow_spill=self._allow_spill,
            )
            nk_sc = load_named_cubin_kernel(
                "autograd",
                ("mt_grad_scale_f32", eff_target, use_pdl, dev_id),
                sc_name,
                sc_cubin,
            )
            sc_args: list[Any] = [
                desc_gpu,
                ends_gpu,
                ("u32", layout.n_tensors),
                ("u32", layout.total_chunks),
                ("f32", float(inv_k)),
            ]
            return [
                lambda _nk=nk_sc, _nb=layout.num_blocks, _a=sc_args, _pdl=use_pdl: _nk.launch(
                    (_nb, 1, 1), (MT_THREADS, 1, 1), _a, pdl=_pdl
                )
            ]

        self._mt_scale_desc_buf = None
        self._mt_scale_ends_buf = None
        scale_ops: list[Any] = []
        for wn in self.step.wrt_names:
            a2 = _to_2d(accum_views[wn])
            narrow = (int(a2.shape[1]) % 4) != 0
            k_sc = _make_accum_scale_kernel(
                self._accum_kernels,
                narrow,
                target=self._target,
                allow_spill=self._allow_spill,
            )
            scale_ops.append(k_sc.prepare(acc=a2, scale=inv_k, acc_out=a2))
        return scale_ops

    def _setup_accum_resources(
        self,
        opt: Any,
        *,
        k_steps: int,
        has_ddp: bool,
        world_size: int,
        dist_group: Any,
    ) -> tuple[dict[str, Any], list[Any], list[Any]]:
        """Allocate static accum/loss buffers, build 1-launch MT accum + tick-folded/fallback scale, and prepare opt."""
        import sleek

        from ..arena import Arena, Layout

        for attr in ("_accum_graph", "_apply_graph", "_full_accum_graph", "_weight_quant_graph"):
            g = getattr(self, attr, None)
            setattr(self, attr, None)
            if g is not None:
                g.reset()
        self._hoisted_mx8_weights = False
        self._accum_micro_idx = 0

        grads = self.grads()
        layout_items = [(wn, tuple(int(d) for d in grads[wn].shape)) for wn in self.step.wrt_names]
        acc_layout = Layout([("accum", layout_items)], align=16)

        self._accum_arena = Arena(
            acc_layout,
            {"acc": sleek.float32},
            device="cuda",
            locality_domain=self._locality_domain,
        )
        self._accum_arena.storage("acc").fill_(0.0)
        self._accum_loss_buf = sleek.zeros(
            (2,),
            dtype=sleek.float32,
            device="cuda",
            locality_domain=self._locality_domain,
        )
        accum_views = {wn: self._accum_arena.view("acc", wn) for wn in self.step.wrt_names}
        self._accum_grads = accum_views

        inv_k = 1.0 / float(k_steps)
        add_ops = self._build_mt_grad_accum_ops(accum_views, grads)
        self._grad_accum_launches_per_micro = len(add_ops)

        scale_ops: list[Any] = []
        self._mt_scale_desc_buf = None
        self._mt_scale_ends_buf = None
        fused_scale = False

        if has_ddp or k_steps == 1:
            if getattr(opt, "grad_scale", 1.0) != 1.0 and callable(getattr(opt, "set_grad_scale", None)):
                opt.set_grad_scale(1.0)
            opt.prepare(accum_views)
        else:
            if bool(getattr(opt, "supports_fused_grad_scale", False)) and callable(getattr(opt, "set_grad_scale", None)):
                opt.set_grad_scale(inv_k)
                opt.prepare(accum_views)
                if isinstance(opt, StaticArenaOptimizer):
                    fused_scale = bool(opt.tick_uses_grad_scale)
                    if not fused_scale:
                        opt.set_grad_scale(1.0)
                        opt.prepare(accum_views)
                else:
                    fused_scale = True
            else:
                opt.prepare(accum_views)
                if isinstance(opt, StaticArenaOptimizer) and opt.can_use_fused_grad_scale_after_prepare():
                    opt.set_grad_scale(inv_k)
                    if opt.tick_uses_grad_scale:
                        fused_scale = True
                    else:
                        opt.set_grad_scale(1.0)

            if not fused_scale:
                scale_ops = self._build_mt_grad_scale_ops(accum_views, inv_k)

        self._uses_fused_grad_scale = bool(fused_scale)
        self._grad_scale_launches = len(scale_ops)
        self._accum_scale_ops = scale_ops

        # 1-thread GPU scalar loss accumulator (zero per-microstep host syncs)
        eff_target = str(resolve_target(self._target))
        use_pdl = bool(self._enable_pdl) and supports_pdl(eff_target)
        dev_id = _optim_device_id()
        la_name, la_cubin, _, _ = compile_loss_accum_f32_cubin(
            eff_target,
            pdl=use_pdl,
            allow_spill=self._allow_spill,
        )
        nk_la = load_named_cubin_kernel(
            "autograd",
            ("loss_accum_f32", eff_target, use_pdl, dev_id),
            la_name,
            la_cubin,
        )
        loss_t = self.loss_tensor()
        loss_dt = str(loss_t.dtype.name)
        bf16_flag = 4 if loss_dt == "bfloat16" else (8 if loss_dt == "float16" else 0)
        loss_acc_slot = self._accum_loss_buf[0:1]
        loss_out_slot = self._accum_loss_buf[1:2]

        la_add_args: list[Any] = [loss_acc_slot, loss_t, ("f32", float(inv_k)), ("u32", 0 | bf16_flag)]
        la_fin_args: list[Any] = [loss_acc_slot, loss_out_slot, ("f32", 0.0), ("u32", 2)]
        la_s0_args: list[Any] = [loss_out_slot, loss_t, ("f32", float(inv_k)), ("u32", 1 | bf16_flag)]
        la_sn_args: list[Any] = [loss_out_slot, loss_t, ("f32", float(inv_k)), ("u32", 0 | bf16_flag)]

        self._accum_loss_add_op = lambda _nk=nk_la, _a=la_add_args, _pdl=use_pdl: _nk.launch(
            (1, 1, 1), (1, 1, 1), _a, pdl=_pdl
        )
        self._accum_loss_finalize_op = lambda _nk=nk_la, _a=la_fin_args, _pdl=use_pdl: _nk.launch(
            (1, 1, 1), (1, 1, 1), _a, pdl=_pdl
        )
        self._accum_loss_single_first_op = lambda _nk=nk_la, _a=la_s0_args, _pdl=use_pdl: _nk.launch(
            (1, 1, 1), (1, 1, 1), _a, pdl=_pdl
        )
        self._accum_loss_single_add_op = lambda _nk=nk_la, _a=la_sn_args, _pdl=use_pdl: _nk.launch(
            (1, 1, 1), (1, 1, 1), _a, pdl=_pdl
        )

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

        return accum_views, add_ops, scale_ops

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
        trainable parameters, collapses per-tensor ``grad_accum`` into a 1-launch CuTe DSL Layer-2 AOT PDL
        multi-tensor kernel, folds ``1 / micro_steps`` directly into the optimizer tick/clip scale
        when supported (with a 1-launch MT scale fallback otherwise), accumulates scalar loss on GPU
        with zero per-microstep host syncs, and captures:
          - ``accum_step()``: ``[fwd + bwd + mt_grad_accum + loss_accum]`` (replay ``micro_steps`` times)
          - ``apply_accum()``: ``[(optional ddp / fallback mt_scale) + opt.step + zero_accum + loss_finalize]``
        """
        import sleek

        k_steps = int(micro_steps)
        if k_steps <= 0:
            raise ValueError(f"micro_steps must be > 0, got {micro_steps}")

        _rank, world_size = validate_dist_group(dist_group)
        has_ddp = dist_group is not None and world_size > 1
        lock = _gpu_lock_for(dist_group)
        capturable = bool(getattr(dist_group, "graph_capturable", True)) if has_ddp else True

        with lock:
            self._loss_seed_reset_found_inf = False
            self._sync_opt_grad_scaler(opt, external_reset=False)
            accum_views, add_ops, scale_ops = self._setup_accum_resources(
                opt,
                k_steps=k_steps,
                has_ddp=has_ddp,
                world_size=world_size,
                dist_group=dist_group,
            )

            for _ in range(int(warmup)):
                self.runner.run_eager()
            sleek.cuda.synchronize()
            self._accum_arena.storage("acc").fill_(0.0)
            self._accum_loss_buf.fill_(0.0)
            if has_ddp:
                assert self._ddp_bucket is not None
                self._ddp_bucket.run_pack()
                sleek.cuda.synchronize()

        if has_ddp and capturable and self._ddp_stream is None:
            self._ddp_stream = self._exec_stream if self._exec_stream is not None else sleek.cuda.Stream()
        st = self._ddp_stream if (has_ddp and capturable) else self._exec_stream

        if has_ddp:
            assert self._ddp_bucket is not None
            if st is not None:
                with sleek.cuda.stream(st):
                    self._ddp_bucket.run_collective(stream=st)
                    self._ddp_bucket.run_unpack_avg(stream=st)
                    self._accum_arena.storage("acc").fill_(0.0)
                st.synchronize()
            else:
                self._ddp_bucket.run_collective()
                with lock:
                    self._ddp_bucket.run_unpack_avg()
                    self._accum_arena.storage("acc").fill_(0.0)
                    sleek.cuda.synchronize()
        elif st is not None:
            sleek.cuda.synchronize()

        hoist_mx8 = (k_steps > 1) and self._can_hoist_mx8_weights_across_micro_steps()
        self._hoisted_mx8_weights = bool(hoist_mx8)
        self._accum_micro_idx = 0
        self._accum_add_ops = add_ops
        self._accum_post_step_fn = post_step_fn
        self._micro_batch_slots = []
        self._single_graph_micro_steps = False
        if has_ddp and not capturable:
            self._accum_graph = None
            self._apply_graph = None
            self._full_accum_graph = None
            self._weight_quant_graph = None
            self._accum_opt = opt
            self._accum_micro_steps = k_steps
            self._ddp_eager_accum = True
            return

        g_wq = None
        if hoist_mx8:
            g_wq = sleek.cuda.CUDAGraph()
            with sleek.cuda.graph(g_wq, stream=st, capture_error_mode="thread_local"):
                with sleek.cuda.graph_region("mx8_weight_quant"):
                    self.run_eager_hoisted_prefix()
            g_wq.upload(st)

        g_acc = sleek.cuda.CUDAGraph()
        with sleek.cuda.graph(g_acc, stream=st, capture_error_mode="thread_local"):
            with sleek.cuda.graph_region("fwd_bwd"):
                self.run_eager(skip_hoisted_weights=hoist_mx8)
            with sleek.cuda.graph_region("grad_accum"):
                for op in add_ops:
                    op()
                self._accum_loss_add_op()
        g_acc.upload(st)

        saved_count = int(opt.step_count)
        g_app = sleek.cuda.CUDAGraph()
        try:
            with sleek.cuda.graph(g_app, stream=st, capture_error_mode="thread_local"):
                if has_ddp:
                    assert self._ddp_bucket is not None
                    with sleek.cuda.graph_region("ddp_pack"):
                        self._ddp_bucket.run_pack(stream=st)
                    with sleek.cuda.graph_region("ddp_all_reduce"):
                        self._ddp_bucket.run_collective(stream=st)
                    with sleek.cuda.graph_region("ddp_unpack_avg"):
                        self._ddp_bucket.run_unpack_avg(stream=st)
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
                    self._accum_loss_finalize_op()
        finally:
            opt.step_count = saved_count
        g_app.upload(st)
        if st is not None:
            st.synchronize()
        else:
            sleek.cuda.synchronize()

        self._weight_quant_graph = g_wq
        self._accum_graph = g_acc
        self._apply_graph = g_app
        self._full_accum_graph = None
        self._accum_opt = opt
        self._accum_micro_steps = k_steps
        self._ddp_eager_accum = False

    def _resolve_alias_bindings(self, batch_keys: tuple[str, ...]) -> list[tuple[str, str, tuple[int, ...]]]:
        """Return ``(alias_name, root_batch_key, shape)`` for every reshape alias rooted at ``batch_keys``."""
        key_set = set(batch_keys)
        bindings: list[tuple[str, str, tuple[int, ...]]] = []
        for alias_name, root_name in self.reshape_aliases.items():
            if alias_name not in self.runner.ctx:
                continue
            cur = root_name
            seen: set[str] = {alias_name}
            while cur in self.reshape_aliases and cur not in seen:
                seen.add(cur)
                cur = self.reshape_aliases[cur]
            if cur in key_set:
                sp = self.runner.graph.specs.get(alias_name)
                if sp is not None:
                    bindings.append((alias_name, cur, tuple(int(d) for d in sp.shape)))
        return bindings

    def capture_single_accum_step(
        self,
        opt,
        *,
        micro_batch_slots: Sequence[dict[str, Any]],
        warmup: int = 1,
        post_step_fn=None,
        dist_group=None,
    ) -> None:
        """Capture ALL ``K`` micro-steps + optimizer update into ONE single uploaded ``CUDAGraph``.

        Binds each pre-allocated GPU slot dict ``micro_batch_slots[i]`` directly into ``runner.ctx``
        (including any zero-copy ``reshape_aliases``) while unrolling ``i = 0..K-1`` during capture,
        avoiding any extra GPU-to-GPU input copies. One ``full_accum_step()`` executes the entire
        ``K``-micro-step + optimizer + zero-accum pipeline in a single ``cuGraphLaunch``.
        """
        import sleek

        k_steps = len(micro_batch_slots)
        if k_steps <= 0:
            raise ValueError(f"micro_batch_slots must be non-empty, got length {k_steps}")
        slots = [dict(s) for s in micro_batch_slots]
        batch_keys = tuple(slots[0].keys())
        for idx, sd in enumerate(slots):
            if set(sd.keys()) != set(batch_keys):
                raise ValueError(f"micro_batch_slots[{idx}] keys {sorted(sd.keys())} != expected {sorted(batch_keys)}")
            for bk in batch_keys:
                if bk not in self.runner.ctx:
                    raise KeyError(f"micro_batch_slots[{idx}][{bk!r}] not present in runner.ctx")
                ref = self.runner.ctx[bk]
                cur = sd[bk]
                if tuple(cur.shape) != tuple(ref.shape) or str(cur.dtype.name) != str(ref.dtype.name):
                    raise ValueError(
                        f"micro_batch_slots[{idx}][{bk!r}] spec ({tuple(cur.shape)}, {cur.dtype.name}) "
                        f"!= expected ({tuple(ref.shape)}, {ref.dtype.name})"
                    )

        _rank, world_size = validate_dist_group(dist_group)
        has_ddp = dist_group is not None and world_size > 1
        lock = _gpu_lock_for(dist_group)
        capturable = bool(getattr(dist_group, "graph_capturable", True)) if has_ddp else True

        with lock:
            self._loss_seed_reset_found_inf = True
            self._sync_opt_grad_scaler(opt, external_reset=True)
            accum_views, add_ops, scale_ops = self._setup_accum_resources(
                opt,
                k_steps=k_steps,
                has_ddp=has_ddp,
                world_size=world_size,
                dist_group=dist_group,
            )

            for _ in range(int(warmup)):
                self.runner.run_eager()
            sleek.cuda.synchronize()
            self._accum_arena.storage("acc").fill_(0.0)
            self._accum_loss_buf.fill_(0.0)
            if has_ddp:
                assert self._ddp_bucket is not None
                self._ddp_bucket.run_pack()
                sleek.cuda.synchronize()

        if has_ddp and capturable and self._ddp_stream is None:
            self._ddp_stream = self._exec_stream if self._exec_stream is not None else sleek.cuda.Stream()
        st = self._ddp_stream if (has_ddp and capturable) else self._exec_stream

        if has_ddp:
            assert self._ddp_bucket is not None
            if st is not None:
                with sleek.cuda.stream(st):
                    self._ddp_bucket.run_collective(stream=st)
                    self._ddp_bucket.run_unpack_avg(stream=st)
                    self._accum_arena.storage("acc").fill_(0.0)
                st.synchronize()
            else:
                self._ddp_bucket.run_collective()
                with lock:
                    self._ddp_bucket.run_unpack_avg()
                    self._accum_arena.storage("acc").fill_(0.0)
                    sleek.cuda.synchronize()
        elif st is not None:
            sleek.cuda.synchronize()

        hoist_mx8 = (k_steps > 1) and self._can_hoist_mx8_weights_across_micro_steps()
        self._hoisted_mx8_weights = bool(hoist_mx8)
        self._accum_micro_idx = 0
        self._accum_add_ops = add_ops
        self._accum_post_step_fn = post_step_fn
        self._micro_batch_slots = slots
        self._single_graph_micro_steps = True

        if has_ddp and not capturable:
            self._accum_graph = None
            self._apply_graph = None
            self._full_accum_graph = None
            self._weight_quant_graph = None
            self._accum_opt = opt
            self._accum_micro_steps = k_steps
            self._ddp_eager_accum = True
            return

        alias_bindings = self._resolve_alias_bindings(batch_keys)
        saved_ctx = {bk: self.runner.ctx[bk] for bk in batch_keys}
        saved_aliases = {an: self.runner.ctx[an] for an, _, _ in alias_bindings}

        def _bind_slot(sd: dict[str, Any]) -> None:
            for bk in batch_keys:
                self.runner.ctx[bk] = sd[bk]
            for an, rn, sh in alias_bindings:
                self.runner.ctx[an] = sd[rn].view(*sh)

        def _restore_slot() -> None:
            for bk, orig in saved_ctx.items():
                self.runner.ctx[bk] = orig
            for an, orig in saved_aliases.items():
                self.runner.ctx[an] = orig

        saved_count = int(opt.step_count)
        g_full = sleek.cuda.CUDAGraph()
        try:
            with sleek.cuda.graph(g_full, stream=st, capture_error_mode="thread_local"):
                if hoist_mx8:
                    with sleek.cuda.graph_region("mx8_weight_quant"):
                        self.run_eager_hoisted_prefix()
                for mb_i, sd in enumerate(slots):
                    _bind_slot(sd)
                    self._loss_seed_reset_found_inf = mb_i == 0
                    with sleek.cuda.graph_region(f"mb{mb_i}_fwd_bwd"):
                        self.run_eager(skip_hoisted_weights=hoist_mx8)
                    with sleek.cuda.graph_region(f"mb{mb_i}_grad_accum"):
                        for op in add_ops:
                            op()
                        if mb_i == 0:
                            self._accum_loss_single_first_op()
                        else:
                            self._accum_loss_single_add_op()
                if has_ddp:
                    assert self._ddp_bucket is not None
                    with sleek.cuda.graph_region("ddp_pack"):
                        self._ddp_bucket.run_pack(stream=st)
                    with sleek.cuda.graph_region("ddp_all_reduce"):
                        self._ddp_bucket.run_collective(stream=st)
                    with sleek.cuda.graph_region("ddp_unpack_avg"):
                        self._ddp_bucket.run_unpack_avg(stream=st)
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
            _restore_slot()
            opt.step_count = saved_count

        g_full.upload(st)
        if st is not None:
            st.synchronize()
        else:
            sleek.cuda.synchronize()

        self._weight_quant_graph = None
        self._accum_graph = None
        self._apply_graph = None
        self._full_accum_graph = g_full
        self._accum_opt = opt
        self._accum_micro_steps = k_steps
        self._ddp_eager_accum = False

    def full_accum_step(self) -> None:
        """Replay the captured single full-step ``K``-micro-step + optimizer ``CUDAGraph`` once."""
        if self._ddp_eager_accum and self._single_graph_micro_steps:
            import sleek

            assert self._ddp_bucket is not None and self._accum_opt is not None
            batch_keys = tuple(self._micro_batch_slots[0].keys())
            alias_bindings = self._resolve_alias_bindings(batch_keys)
            saved_ctx = {bk: self.runner.ctx[bk] for bk in batch_keys}
            saved_aliases = {an: self.runner.ctx[an] for an, _, _ in alias_bindings}
            lock = _gpu_lock_for(self._ddp_bucket.dist_group)
            try:
                with lock:
                    if self._hoisted_mx8_weights:
                        self.run_eager_hoisted_prefix()
                    for mb_i, sd in enumerate(self._micro_batch_slots):
                        for bk in batch_keys:
                            self.runner.ctx[bk] = sd[bk]
                        for an, rn, sh in alias_bindings:
                            self.runner.ctx[an] = sd[rn].view(*sh)
                        self._loss_seed_reset_found_inf = mb_i == 0
                        self.run_eager(skip_hoisted_weights=self._hoisted_mx8_weights)
                        for op in self._accum_add_ops:
                            op()
                        if mb_i == 0:
                            self._accum_loss_single_first_op()
                        else:
                            self._accum_loss_single_add_op()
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
            finally:
                for bk, orig in saved_ctx.items():
                    self.runner.ctx[bk] = orig
                for an, orig in saved_aliases.items():
                    self.runner.ctx[an] = orig
            return
        if self._full_accum_graph is None:
            raise RuntimeError("capture_single_accum_step(opt, micro_batch_slots=...) must be called before full_accum_step()")
        self._full_accum_graph.replay(self.exec_stream)
        self._accum_opt.step_count += 1

    def accum_step(self) -> None:
        """Replay one captured micro-batch ``[fwd + bwd + grad_accum + loss_accum]`` step (0 allocations)."""
        if self._ddp_eager_accum:
            import sleek

            assert self._ddp_bucket is not None
            with _gpu_lock_for(self._ddp_bucket.dist_group):
                if self._hoisted_mx8_weights and self._accum_micro_idx == 0:
                    self.run_eager_hoisted_prefix()
                self.run_eager(skip_hoisted_weights=self._hoisted_mx8_weights)
                for op in self._accum_add_ops:
                    op()
                if self._accum_loss_add_op is not None:
                    self._accum_loss_add_op()
                sleek.cuda.synchronize()
            self._accum_micro_idx += 1
            return
        if self._accum_graph is None:
            raise RuntimeError("capture_accum_step(opt, micro_steps=...) must be called before accum_step()")
        st = self.exec_stream
        if self._accum_micro_idx == 0 and self._weight_quant_graph is not None:
            self._weight_quant_graph.replay(st)
        self._accum_graph.replay(st)
        self._accum_micro_idx += 1

    def apply_accum(self) -> None:
        """Scale (and optionally AllReduce) accumulated gradients, apply optimizer, and zero accumulators."""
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
                if self._accum_loss_finalize_op is not None:
                    self._accum_loss_finalize_op()
                sleek.cuda.synchronize()
            self._accum_micro_idx = 0
            return
        if self._apply_graph is None:
            raise RuntimeError("capture_accum_step(opt, micro_steps=...) must be called before apply_accum()")
        self._apply_graph.replay(self.exec_stream)
        self._accum_opt.step_count += 1
        self._accum_micro_idx = 0


