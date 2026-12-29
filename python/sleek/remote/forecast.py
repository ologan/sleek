# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU-only performance, VRAM, regression, and cost forecaster (``sleek forecast --to b200``).

Combines static ``sm_100f``/``sm_103f`` PTX/resource statistics (spills, ``tcgen05`` vs
``warp_mma``, regs/smem), optional local ``sm_120a`` step timings, hardware roofline &
VRAM presets (``B200``, ``B300``, ``RTX5090``, ``RTX5070Ti``), and backend billing rates
to estimate step time, VRAM fit/OOM risk, regressions, and ``$`` per run BEFORE renting a GPU.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from sleek.dsl._core.base import CARDS

from .budget import estimate_job_cost_usd


@dataclass(frozen=True)
class DevicePreset:
    """Hardware roofline and memory specification for one GPU preset."""

    key: str
    name: str
    arch: str
    num_sms: int
    vram_gb: float
    hbm_bw_tb_s: float
    bf16_tflops: float
    fp8_tflops: float
    fp32_tflops: float
    l2_mb: float
    smem_per_sm_kb: int
    regs_per_sm: int
    supports_tcgen05: bool


DEVICE_PRESETS: dict[str, DevicePreset] = {
    "B200": DevicePreset(
        key="B200",
        name="NVIDIA B200",
        arch="sm_100f",
        num_sms=CARDS["b200"].num_sms,
        vram_gb=192.0,
        hbm_bw_tb_s=8.0,
        bf16_tflops=2250.0,
        fp8_tflops=4500.0,
        fp32_tflops=90.0,
        l2_mb=round(CARDS["b200"].l2_bytes / (1024 * 1024), 1),
        smem_per_sm_kb=228,
        regs_per_sm=65536,
        supports_tcgen05=True,
    ),
    "B300": DevicePreset(
        key="B300",
        name="NVIDIA B300",
        arch="sm_103f",
        num_sms=CARDS["b300"].num_sms,
        vram_gb=288.0,
        hbm_bw_tb_s=8.0,
        bf16_tflops=3375.0,
        fp8_tflops=6750.0,
        fp32_tflops=100.0,
        l2_mb=round(CARDS["b300"].l2_bytes / (1024 * 1024), 1),
        smem_per_sm_kb=228,
        regs_per_sm=65536,
        supports_tcgen05=True,
    ),
    "RTX5090": DevicePreset(
        key="RTX5090",
        name="NVIDIA RTX 5090",
        arch="sm_120a",
        num_sms=170,
        vram_gb=32.0,
        hbm_bw_tb_s=1.792,
        bf16_tflops=419.0,
        fp8_tflops=838.0,
        fp32_tflops=105.0,
        l2_mb=96.0,
        smem_per_sm_kb=100,
        regs_per_sm=65536,
        supports_tcgen05=False,
    ),
    "RTX5070Ti": DevicePreset(
        key="RTX5070Ti",
        name="NVIDIA RTX 5070 Ti",
        arch="sm_120a",
        num_sms=CARDS["rtx5070ti"].num_sms,
        vram_gb=16.0,
        hbm_bw_tb_s=0.896,
        bf16_tflops=176.0,
        fp8_tflops=352.0,
        fp32_tflops=44.0,
        l2_mb=round(CARDS["rtx5070ti"].l2_bytes / (1024 * 1024), 1),
        smem_per_sm_kb=100,
        regs_per_sm=65536,
        supports_tcgen05=False,
    ),
}


def resolve_device_preset(name: str) -> DevicePreset:
    """Resolve case-insensitive GPU preset name to ``DevicePreset``."""
    raw = (name or "").strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    aliases = {
        "b200": "B200",
        "sm100": "B200",
        "sm100a": "B200",
        "sm100f": "B200",
        "b300": "B300",
        "sm103": "B300",
        "sm103a": "B300",
        "sm103f": "B300",
        "rtx5090": "RTX5090",
        "5090": "RTX5090",
        "rtx5070ti": "RTX5070Ti",
        "5070ti": "RTX5070Ti",
        "sm120": "RTX5070Ti",
        "sm120a": "RTX5070Ti",
    }
    key = aliases.get(raw)
    if key is None:
        known = ", ".join(DEVICE_PRESETS)
        raise ValueError(f"Unknown device preset {name!r}; expected one of: {known}")
    return DEVICE_PRESETS[key]


@dataclass(frozen=True)
class KernelForecastStats:
    """Static PTX / resource statistics for one compiled kernel."""

    name: str
    regs: int | None = None
    stack_bytes: int | None = None
    smem_bytes: int | None = None
    has_tcgen05: bool = False
    has_warp_mma: bool = False
    min_target: str = ""
    fence_lint: str = "unknown"
    pdl_lint: str = "unknown"


@dataclass(frozen=True)
class ForecastReport:
    """Structured CPU-only forecast report produced before allocating a remote GPU."""

    target_device: str
    target_arch: str
    backend: str
    steps: int
    predicted_step_ms: float
    compute_bound_ms: float
    memory_bound_ms: float
    bottleneck: str
    scaled_from_local_ms: float | None
    vram_estimated_gb: float
    vram_capacity_gb: float
    vram_headroom_gb: float
    oom_risk: bool
    estimated_wall_s: float
    estimated_cost_usd: float
    cost_breakdown: dict[str, Any]
    budget_ok: bool
    regression_flags: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    kernels: tuple[KernelForecastStats, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_device": self.target_device,
            "target_arch": self.target_arch,
            "backend": self.backend,
            "steps": self.steps,
            "predicted_step_ms": self.predicted_step_ms,
            "compute_bound_ms": self.compute_bound_ms,
            "memory_bound_ms": self.memory_bound_ms,
            "bottleneck": self.bottleneck,
            "scaled_from_local_ms": self.scaled_from_local_ms,
            "vram_estimated_gb": self.vram_estimated_gb,
            "vram_capacity_gb": self.vram_capacity_gb,
            "vram_headroom_gb": self.vram_headroom_gb,
            "oom_risk": self.oom_risk,
            "estimated_wall_s": self.estimated_wall_s,
            "estimated_cost_usd": self.estimated_cost_usd,
            "cost_breakdown": dict(self.cost_breakdown),
            "budget_ok": self.budget_ok,
            "regression_flags": list(self.regression_flags),
            "warnings": list(self.warnings),
            "kernels": [
                {
                    "name": k.name,
                    "regs": k.regs,
                    "stack_bytes": k.stack_bytes,
                    "smem_bytes": k.smem_bytes,
                    "has_tcgen05": k.has_tcgen05,
                    "has_warp_mma": k.has_warp_mma,
                    "min_target": k.min_target,
                    "fence_lint": k.fence_lint,
                    "pdl_lint": k.pdl_lint,
                }
                for k in self.kernels
            ],
        }

    def format_table(self) -> str:
        flags = ", ".join(self.regression_flags) if self.regression_flags else "none"
        lines = [
            f"Forecast: {self.target_device} ({self.target_arch}) via {self.backend}",
            f"  step time   : {self.predicted_step_ms:.3f} ms (compute={self.compute_bound_ms:.3f} ms, mem={self.memory_bound_ms:.3f} ms, {self.bottleneck})",
            f"  vram        : {self.vram_estimated_gb:.2f} / {self.vram_capacity_gb:.1f} GB (headroom={self.vram_headroom_gb:+.2f} GB, oom_risk={self.oom_risk})",
            f"  run cost    : ${self.estimated_cost_usd:.4f} for {self.steps} step(s) (~{self.estimated_wall_s:.1f}s billed, budget_ok={self.budget_ok})",
            f"  regressions : {flags}",
        ]
        if self.warnings:
            lines.append("  warnings    : " + "; ".join(self.warnings))
        for k in self.kernels:
            mma = "tcgen05" if k.has_tcgen05 else ("warp_mma" if k.has_warp_mma else "scalar")
            lines.append(
                f"    kernel {k.name:<28s} mma={mma:<8s} regs={k.regs} stack={k.stack_bytes}B "
                f"smem={k.smem_bytes}B lint={k.fence_lint} pdl={k.pdl_lint}"
            )
        return "\n".join(lines)


def analyze_ptx_stats(name: str, ptx_text: str, *, regs: int | None = None, stack_bytes: int | None = None, smem_bytes: int | None = None) -> KernelForecastStats:
    """Analyze PTX text using pure-stdlib ``sleek_ptx`` helpers (zero GPU required)."""
    from sleek_ptx import classify_ptx_target, lint_text, pdl_lint_text, verdict

    cls = classify_ptx_target(ptx_text)
    feats = set(cls.get("features") or ())
    has_tcgen05 = ("tcgen05" in feats) or ("tcgen05." in ptx_text)
    has_warp_mma = ("warp_mma_blockscaled" in feats) or ("mma.sync." in ptx_text)
    lint_v = str(verdict(lint_text(ptx_text)))
    pdl_v = str(pdl_lint_text(ptx_text).get("verdict", "inactive"))
    return KernelForecastStats(
        name=name,
        regs=regs,
        stack_bytes=stack_bytes,
        smem_bytes=smem_bytes,
        has_tcgen05=has_tcgen05,
        has_warp_mma=has_warp_mma,
        min_target=str(cls.get("min_target") or ""),
        fence_lint=lint_v,
        pdl_lint=pdl_v,
    )


def _is_non_bool_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def forecast_run(
    *,
    target_device: str = "B200",
    backend: str = "modal",
    kernels: Sequence[KernelForecastStats] = (),
    ptx_texts: dict[str, str] | None = None,
    total_flops: float = 0.0,
    total_bytes: float = 0.0,
    vram_bytes: int | None = None,
    model_params: int = 0,
    seq_len: int = 0,
    batch_size: int = 0,
    hidden_dim: int = 0,
    n_layers: int = 1,
    dtype_bytes: int = 2,
    precision: str = "bf16",
    compute_eff: float = 0.55,
    bw_eff: float = 0.72,
    local_step_ms: float | None = None,
    local_device: str = "RTX5070Ti",
    steps: int = 1,
    baseline_step_ms: float | None = None,
    regression_threshold_pct: float = 10.0,
    max_usd: float | None = None,
    include_startup: bool = True,
) -> ForecastReport:
    """Predict step time, VRAM fit/OOM risk, regression flags, and USD cost entirely on CPU."""
    preset = resolve_device_preset(target_device)
    local_preset = resolve_device_preset(local_device)
    n_steps = max(1, int(steps))
    kstats: list[KernelForecastStats] = list(kernels)
    for nm, txt in (ptx_texts or {}).items():
        kstats.append(analyze_ptx_stats(nm, txt))

    flags: list[str] = []
    warnings: list[str] = []

    for nm, val in (
        ("total_flops", total_flops),
        ("total_bytes", total_bytes),
        ("compute_eff", compute_eff),
        ("bw_eff", bw_eff),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or float(val) < 0.0:
            raise ValueError(f"{nm} must be a finite non-negative number, got {val!r}")
    for nm, opt_val in (("local_step_ms", local_step_ms), ("baseline_step_ms", baseline_step_ms)):
        if opt_val is not None and (isinstance(opt_val, bool) or not isinstance(opt_val, (int, float)) or not math.isfinite(opt_val) or float(opt_val) < 0.0):
            raise ValueError(f"{nm} must be a finite non-negative number, got {opt_val!r}")

    has_any_spill = False
    has_non_tcgen05_mma = False
    has_lint_fail = False
    for k in kstats:
        if not _is_non_bool_int(k.stack_bytes):
            has_any_spill = True
            flags.append(f"INVALID_STACK_BYTES:{k.name}")
            warnings.append(f"{k.name} has invalid or missing stack_bytes={k.stack_bytes!r}")
        elif int(k.stack_bytes) > 0:
            has_any_spill = True
            flags.append(f"SPILL:{k.name}")
            warnings.append(f"{k.name} has {k.stack_bytes} B stack spill")
        if preset.supports_tcgen05 and k.has_warp_mma and not k.has_tcgen05:
            has_non_tcgen05_mma = True
            flags.append(f"NO_TCGEN05_ON_SM10X:{k.name}")
            warnings.append(f"{k.name} uses warp_mma instead of tcgen05 on {preset.key}")
        if k.fence_lint.lower() not in ("pass", "vacuous"):
            has_lint_fail = True
            flags.append(f"FENCE_LINT_FAIL:{k.name}")
        if k.pdl_lint.lower() not in ("pass", "inactive"):
            has_lint_fail = True
            flags.append(f"PDL_LINT_FAIL:{k.name}")
        if _is_non_bool_int(k.smem_bytes) and int(k.smem_bytes) > preset.smem_per_sm_kb * 1024:
            flags.append(f"SMEM_OVERFLOW:{k.name}")
            warnings.append(f"{k.name} smem {k.smem_bytes} B exceeds {preset.smem_per_sm_kb} KiB/SM")

    # Roofline model (penalize compute efficiency when targeting SM10x with warp_mma or spills).
    eff_compute = max(0.05, float(compute_eff))
    eff_bw = max(0.05, float(bw_eff))
    if has_non_tcgen05_mma:
        eff_compute *= 0.45
    if has_any_spill:
        eff_bw *= 0.70

    prec = precision.strip().lower()
    peak_tflops = preset.fp8_tflops if prec in ("fp8", "mxfp8") else (preset.fp32_tflops if prec == "fp32" else preset.bf16_tflops)
    compute_ms = (max(0.0, float(total_flops)) / (peak_tflops * 1e12 * eff_compute)) * 1000.0
    mem_ms = (max(0.0, float(total_bytes)) / (preset.hbm_bw_tb_s * 1e12 * eff_bw)) * 1000.0

    # Optional scaling from measured local step time.
    scaled_local_ms: float | None = None
    if local_step_ms is not None and float(local_step_ms) > 0:
        local_peak = (
            local_preset.fp8_tflops
            if prec in ("fp8", "mxfp8")
            else (local_preset.fp32_tflops if prec == "fp32" else local_preset.bf16_tflops)
        )
        c_ratio = local_peak / peak_tflops
        m_ratio = local_preset.hbm_bw_tb_s / preset.hbm_bw_tb_s
        if total_flops > 0 or total_bytes > 0:
            blend = c_ratio if compute_ms >= mem_ms else m_ratio
        else:
            blend = 0.5 * (c_ratio + m_ratio)
        scaled_local_ms = float(local_step_ms) * blend
        if has_non_tcgen05_mma:
            scaled_local_ms *= 1.8
        if has_any_spill:
            scaled_local_ms *= 1.25

    roofline_ms = max(compute_ms, mem_ms)
    if roofline_ms > 0.0 and scaled_local_ms is not None:
        pred_ms = max(roofline_ms, scaled_local_ms)
        bottleneck = "compute" if compute_ms >= mem_ms else "memory"
    elif scaled_local_ms is not None:
        pred_ms = scaled_local_ms
        bottleneck = "scaled_local"
    elif roofline_ms > 0.0:
        pred_ms = roofline_ms
        bottleneck = "compute" if compute_ms >= mem_ms else "memory"
    else:
        pred_ms = 0.0
        bottleneck = "unspecified"

    # VRAM estimation (explicit bytes or conservative training-footprint heuristic).
    if vram_bytes is not None:
        est_vram_bytes = max(0, int(vram_bytes))
    else:
        # Mixed-precision AdamW: weights + grads + FP32 master weights (when dtype < 4 B) + m/v states.
        bytes_per_param = (int(dtype_bytes) * 2 + (4 if int(dtype_bytes) < 4 else 0) + 8)
        param_bytes = max(0, int(model_params)) * bytes_per_param
        act_bytes = max(0, int(batch_size)) * max(0, int(seq_len)) * max(0, int(hidden_dim)) * max(1, int(n_layers)) * max(1, int(dtype_bytes)) * 8
        est_vram_bytes = param_bytes + act_bytes
    est_vram_gb = est_vram_bytes / float(1024**3)
    headroom_gb = preset.vram_gb - est_vram_gb
    oom_risk = est_vram_gb > preset.vram_gb
    if oom_risk:
        flags.append("VRAM_OOM")
        warnings.append(f"Estimated VRAM {est_vram_gb:.2f} GB exceeds {preset.key} capacity {preset.vram_gb:.1f} GB")

    if baseline_step_ms is not None and float(baseline_step_ms) > 0 and pred_ms > 0:
        pct = ((pred_ms - float(baseline_step_ms)) / float(baseline_step_ms)) * 100.0
        if pct > float(regression_threshold_pct):
            flags.append("STEP_TIME_REGRESSION")
            warnings.append(f"Predicted step time {pred_ms:.3f} ms regresses {pct:.1f}% vs baseline {float(baseline_step_ms):.3f} ms")

    run_seconds = (pred_ms * n_steps) / 1000.0
    cost_info = estimate_job_cost_usd(preset.key, run_seconds, backend=backend, include_startup=include_startup)
    est_cost = float(cost_info["cost_usd"])
    budget_ok = True
    if max_usd is not None:
        if isinstance(max_usd, bool) or not math.isfinite(max_usd) or float(max_usd) <= 0:
            raise ValueError(f"max_usd must be a positive finite number, got {max_usd!r}")
        budget_ok = est_cost <= float(max_usd)
        if not budget_ok:
            flags.append("BUDGET_EXCEEDED")
            warnings.append(f"Estimated cost ${est_cost:.4f} exceeds cap ${float(max_usd):.4f}")

    if has_lint_fail and "LINT_FAIL" not in flags:
        flags.append("LINT_FAIL")

    return ForecastReport(
        target_device=preset.key,
        target_arch=preset.arch,
        backend=str(cost_info["backend"]),
        steps=n_steps,
        predicted_step_ms=round(pred_ms, 4),
        compute_bound_ms=round(compute_ms, 4),
        memory_bound_ms=round(mem_ms, 4),
        bottleneck=bottleneck,
        scaled_from_local_ms=round(scaled_local_ms, 4) if scaled_local_ms is not None else None,
        vram_estimated_gb=round(est_vram_gb, 3),
        vram_capacity_gb=preset.vram_gb,
        vram_headroom_gb=round(headroom_gb, 3),
        oom_risk=oom_risk,
        estimated_wall_s=float(cost_info["billed_s"]),
        estimated_cost_usd=est_cost,
        cost_breakdown=cost_info,
        budget_ok=budget_ok,
        regression_flags=tuple(flags),
        warnings=tuple(warnings),
        kernels=tuple(kstats),
    )


__all__ = [
    "DEVICE_PRESETS",
    "DevicePreset",
    "ForecastReport",
    "KernelForecastStats",
    "analyze_ptx_stats",
    "forecast_run",
    "resolve_device_preset",
]
