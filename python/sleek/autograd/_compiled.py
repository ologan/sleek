# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``AutogradStep``: inspectable, CPU-verifiable, CUDA-Graph-capturable static forward+backward artifact."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..dsl._core.graph.slabs import (
    CheckpointRegionSummary,
    LivenessReport,
    SlabPlan,
    StepGraph,
    TensorSpec,
)

_NP_DTYPE = {
    "float32": np.float32,
    "float64": np.float64,
    "float16": np.float16,
    "bfloat16": np.float32,  # NumPy reference stores BF16 inputs/activations in float32 unless rounded
    "int32": np.int32,
    "int64": np.int64,
    "uint32": np.uint32,
    "uint8": np.uint8,
    "float4_e2m1fn_x2": np.uint8,
}


@dataclass(frozen=True)
class GradCheckEntry:
    name: str
    passed: bool
    max_abs_err: float
    rel_l2_err: float
    numel_checked: int


@dataclass(frozen=True)
class GradCheckReport:
    passed: bool
    eps: float
    rtol: float
    atol: float
    entries: tuple[GradCheckEntry, ...]

    def explain(self) -> str:
        """Human- and agent-readable summary of numerical gradient verification."""
        status = "PASS" if self.passed else "FAIL"
        lines = [f"[gradcheck] {status} (eps={self.eps:g}, rtol={self.rtol:g}, atol={self.atol:g})"]
        for e in self.entries:
            tag = "OK" if e.passed else "FAIL"
            lines.append(
                f"  {e.name:<16s} {tag:<4s} max_abs={e.max_abs_err:.3e} rel_l2={e.rel_l2_err:.3e} "
                f"(checked={e.numel_checked})"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable dictionary of numerical gradient verification results."""
        return {
            "passed": self.passed,
            "eps": self.eps,
            "rtol": self.rtol,
            "atol": self.atol,
            "entries": [
                {
                    "name": e.name,
                    "passed": e.passed,
                    "max_abs_err": e.max_abs_err,
                    "rel_l2_err": e.rel_l2_err,
                    "numel_checked": e.numel_checked,
                }
                for e in self.entries
            ],
        }

    def __str__(self) -> str:
        return self.explain()


class AutogradStep:
    """Static, zero-tape forward+backward step backed by ``StepGraph`` and ``SlabPlan``."""

    def __init__(
        self,
        *,
        name: str,
        input_specs: tuple[TensorSpec, ...],
        wrt_names: tuple[str, ...],
        loss_name: str,
        step_graph: StepGraph,
        slab_plan: SlabPlan,
        block_meta: tuple[dict[str, Any], ...],
        unused_wrt_names: tuple[str, ...] = (),
        checkpoint_regions: tuple[CheckpointRegionSummary, ...] = (),
        optimizations: tuple[Any, ...] = (),
        warnings: tuple[str, ...] = (),
        aux_names: Mapping[str, str] | None = None,
    ) -> None:
        self.name = name
        self.input_specs = input_specs
        self.wrt_names = wrt_names
        self.loss_name = loss_name
        self.step_graph = step_graph
        self.slab_plan = slab_plan
        self.block_meta = block_meta
        self.unused_wrt_names = tuple(unused_wrt_names)
        self.checkpoint_regions = tuple(checkpoint_regions)
        self.optimizations = tuple(optimizations)
        self.warnings = tuple(warnings)
        self.aux_names: dict[str, str] = dict(aux_names or {})

    def liveness_report(self) -> LivenessReport:
        """Pure-CPU plan-time report explaining why each transient tensor is alive and what drives peak VRAM."""
        return self.slab_plan.liveness_report(
            specs=self.step_graph.specs,
            checkpoint_regions=self.checkpoint_regions,
        )

    def explain(self, *, liveness: bool = False) -> str:
        """Pure-CPU explanation of ops, liveness, slab byte savings, and exact peak VRAM ($0.00)."""
        p = self.slab_plan
        n_fwd = sum(1 for op in p.schedule if op.phase == "fwd" and op.block.forward_fn is not None)
        n_bwd = sum(1 for op in p.schedule if op.phase == "bwd" and op.block.backward_fn is not None)
        saved_pct = (100.0 * p.saved_bytes / p.naive_transient_bytes) if p.naive_transient_bytes > 0 else 0.0
        lines = [
            f"AutogradStep({self.name!r})",
            f"  inputs      : {', '.join(f'{s.name}:{list(s.shape)}[{s.dtype}]' for s in self.input_specs)}",
            f"  wrt         : {', '.join(self.wrt_names)}",
        ]
        if self.aux_names:
            aux_parts = []
            for k, tname in self.aux_names.items():
                sp = self.step_graph.specs.get(tname)
                aux_parts.append(f"{k}:{list(sp.shape)}[{sp.dtype}]" if sp is not None else f"{k}->{tname}")
            lines.append(f"  aux         : {', '.join(aux_parts)}")
        lines.extend(
            [
                f"  schedule    : {n_fwd} fwd + {n_bwd} bwd ops ({len(p.schedule)} scheduled entries)",
                f"  persistent  : {p.persistent_bytes:,} B ({p.persistent_bytes / (1 << 20):.3f} MiB)",
                f"  transients  : {p.planned_transient_bytes:,} B planned vs {p.naive_transient_bytes:,} B naive "
                f"(saved {p.saved_bytes:,} B, {saved_pct:.1f}%)",
                f"  total VRAM  : {p.total_bytes:,} B ({p.total_bytes / (1 << 20):.3f} MiB) — zero overlap verified",
            ]
        )
        if self.optimizations:
            tot_opt_b = sum(int(o.est_bytes_saved) for o in self.optimizations)
            lines.append(
                f"  optimizations: {len(self.optimizations)} applied "
                f"(~{tot_opt_b / (1 << 20):.3f} MiB est. slab/grad saved)"
            )
            for opt_rec in self.optimizations:
                lines.append(f"    - {opt_rec.format_line()}")
        for w in self.warnings:
            lines.append(f"  WARN        : {w}")
        if self.checkpoint_regions:
            reg_s = ", ".join(
                f"{r.name}[{'recompute' if r.recompute else 'save'}]" for r in self.checkpoint_regions
            )
            lines.append(f"  regions     : {reg_s}")
        for op in p.schedule:
            if (op.phase == "fwd" and op.block.forward_fn is None) or (
                op.phase == "bwd" and op.block.backward_fn is None
            ):
                continue
            ptag = "rc " if op.block.is_recompute else f"{op.phase:<3s}"
            reg_tag = f" @{op.block.region}" if op.block.region else ""
            lines.append(
                f"  [{op.index:02d}] {ptag} {op.block.name:<22s} "
                f"reads={list(op.reads)} -> writes={list(op.writes)}{reg_tag}"
            )
        if liveness:
            lines.append("")
            lines.append(self.liveness_report().explain())
        return "\n".join(lines)

    def _allocate_numpy_ctx(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        ctx: dict[str, np.ndarray] = {}
        for sp in self.input_specs:
            if sp.name not in inputs:
                raise KeyError(f"AutogradStep({self.name!r}): missing input {sp.name!r}")
            arr = np.asarray(inputs[sp.name])
            if tuple(arr.shape) != tuple(sp.shape):
                raise ValueError(f"input {sp.name!r}: expected shape {sp.shape}, got {arr.shape}")
            ctx[sp.name] = np.ascontiguousarray(arr, dtype=_NP_DTYPE.get(sp.dtype, np.float32))
        for tname, sp in self.step_graph.specs.items():
            if tname not in ctx:
                ctx[tname] = np.zeros(sp.shape, dtype=_NP_DTYPE.get(sp.dtype, np.float32))
        return ctx

    def run_numpy(
        self,
        inputs: dict[str, np.ndarray],
        *,
        strict_ctx: bool = True,
        return_aux: bool = False,
    ) -> tuple[float, dict[str, np.ndarray]] | tuple[float, dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Execute the full static ``StepGraph`` (forward + backward) on CPU in NumPy."""
        ctx = self._allocate_numpy_ctx(inputs)
        self.step_graph.run(self.slab_plan, ctx, strict_ctx=strict_ctx)
        loss_val = float(ctx[self.loss_name].reshape(-1)[0])
        grads = {wn: ctx[f"d_{wn}"].copy() for wn in self.wrt_names}
        if return_aux:
            aux = {k: ctx[tname].copy() for k, tname in self.aux_names.items()}
            return loss_val, grads, aux
        return loss_val, grads

    def run_forward_numpy(
        self,
        inputs: dict[str, np.ndarray],
        *,
        strict_ctx: bool = True,
        return_aux: bool = False,
    ) -> float | tuple[float, dict[str, np.ndarray]]:
        """Execute only the forward schedule of the static ``StepGraph`` on CPU in NumPy."""
        ctx = self._allocate_numpy_ctx(inputs)
        self.step_graph.run(self.slab_plan, ctx, strict_ctx=strict_ctx, forward_only=True)
        loss_val = float(ctx[self.loss_name].reshape(-1)[0])
        if return_aux:
            aux = {k: ctx[tname].copy() for k, tname in self.aux_names.items()}
            return loss_val, aux
        return loss_val

    def check_grad(
        self,
        inputs: dict[str, np.ndarray],
        *,
        eps: float = 1e-4,
        rtol: float = 2e-2,
        atol: float = 1e-3,
        max_samples_per_param: int = 32,
        seed: int = 0,
    ) -> GradCheckReport:
        """Verify analytical backward gradients on CPU against float64 central finite differences."""
        # Execute analytical pass in float64 precision for finite-diff comparison
        f64_inputs = {
            sp.name: np.ascontiguousarray(
                inputs[sp.name],
                dtype=(np.int64 if sp.dtype in ("int32", "int64") else np.float64),
            )
            for sp in self.input_specs
        }

        def _run_f64(inp_map: dict[str, np.ndarray]) -> tuple[float, dict[str, np.ndarray]]:
            ctx: dict[str, np.ndarray] = dict(inp_map)
            for tname, sp in self.step_graph.specs.items():
                if tname not in ctx:
                    dt = np.int64 if sp.dtype in ("int32", "int64") else np.float64
                    ctx[tname] = np.zeros(sp.shape, dtype=dt)
            self.step_graph.run(self.slab_plan, ctx, strict_ctx=True)
            return float(ctx[self.loss_name].reshape(-1)[0]), {wn: ctx[f"d_{wn}"].copy() for wn in self.wrt_names}

        _, ana_grads = _run_f64(f64_inputs)
        rng = np.random.default_rng(seed)
        entries: list[GradCheckEntry] = []
        all_ok = True

        for wn in self.wrt_names:
            arr = f64_inputs[wn]
            if not np.issubdtype(arr.dtype, np.floating):
                continue
            n = arr.size
            idxs = np.arange(n) if n <= max_samples_per_param else rng.choice(n, size=max_samples_per_param, replace=False)
            num_vals = np.empty(len(idxs), dtype=np.float64)
            ana_flat = ana_grads[wn].reshape(-1)
            ana_vals = ana_flat[idxs]
            for k_i, flat_i in enumerate(idxs):
                p_arr = arr.copy()
                m_arr = arr.copy()
                p_arr.reshape(-1)[flat_i] += eps
                m_arr.reshape(-1)[flat_i] -= eps
                inp_p = dict(f64_inputs, **{wn: p_arr})
                inp_m = dict(f64_inputs, **{wn: m_arr})
                lp, _ = _run_f64(inp_p)
                lm, _ = _run_f64(inp_m)
                num_vals[k_i] = (lp - lm) / (2.0 * eps)
            diff = np.abs(ana_vals - num_vals)
            max_abs = float(np.max(diff)) if diff.size else 0.0
            denom = float(np.linalg.norm(num_vals))
            rel_l2 = float(np.linalg.norm(ana_vals - num_vals) / max(denom, 1e-12))
            ok = bool(np.allclose(ana_vals, num_vals, rtol=rtol, atol=atol))
            all_ok = all_ok and ok
            entries.append(GradCheckEntry(wn, ok, max_abs, rel_l2, int(len(idxs))))

        return GradCheckReport(
            passed=all_ok,
            eps=eps,
            rtol=rtol,
            atol=atol,
            entries=tuple(entries),
        )

    def compile_gpu(
        self,
        persistent: dict[str, Any],
        *,
        device: str = "cuda",
        target: str | None = None,
        strict_ctx: bool = True,
        poison_freed: bool = False,
        allow_spill: bool = False,
        locality_domain: int | None = None,
        enable_pdl: bool = False,
        attn_nondet_dq: bool = False,
        attn_fwd_cta_group: int | None = None,
        attn_bwd_persistent: bool | None = None,
    ):
        """Compile Sleek GPU kernels and bind them into a static-slab ``StepGraphRunner`` (zero PyTorch)."""
        from ._gpu import compile_step_gpu

        runner = compile_step_gpu(
            self,
            persistent=persistent,
            device=device,
            target=target,
            strict_ctx=strict_ctx,
            poison_freed=poison_freed,
            allow_spill=allow_spill,
            locality_domain=locality_domain,
            enable_pdl=enable_pdl,
            attn_nondet_dq=attn_nondet_dq,
            attn_fwd_cta_group=attn_fwd_cta_group,
            attn_bwd_persistent=attn_bwd_persistent,
        )
        runner._enable_pdl = bool(enable_pdl)
        return runner

    def precompile(
        self,
        target: str,
        *,
        micro_steps: int = 1,
        allow_spill: bool = False,
        enable_pdl: bool = False,
        attn_nondet_dq: bool = False,
        attn_fwd_cta_group: int | None = None,
        attn_bwd_persistent: bool | None = None,
    ) -> dict[str, tuple[tuple[int, ...], str]]:
        """Precompile all GPU ``.so`` kernels on CPU for ``target`` without touching any GPU.

        When ``micro_steps > 1``, also precompiles static-arena gradient accumulation kernels.
        Returns ``{wrt_name: (shape, dtype)}`` gradient specs for chaining with ``AdamW.precompile_kernels``.
        """
        from ._gpu import compile_step_gpu

        return compile_step_gpu(
            self,
            persistent=None,
            target=target,
            allow_spill=allow_spill,
            precompile_only=True,
            micro_steps=int(micro_steps),
            enable_pdl=enable_pdl,
            attn_nondet_dq=attn_nondet_dq,
            attn_fwd_cta_group=attn_fwd_cta_group,
            attn_bwd_persistent=attn_bwd_persistent,
        )
