# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``sleek.bench``: Interleaved A/B benchmarking with confidence intervals, roofline, and SVG output.

Works on arbitrary Python callables, Sleek kernel handles, and CUDA-Graphed GPU launches.
Strictly PyTorch-free (Layer 5).
"""
from __future__ import annotations

import dataclasses
import html
import math
import os
import random
import statistics
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from . import target as _target

__all__ = [
    "BenchReport",
    "DeviceRoofline",
    "TimingStats",
    "WorkSpec",
    "bench",
    "device_roofline",
]


@dataclasses.dataclass(frozen=True)
class DeviceRoofline:
    """Nominal peak memory bandwidth and tensor-core compute roofline for an SM target."""

    target: str
    name: str
    hbm_tb_s: float
    peak_tflops_fp32: float
    peak_tflops_bf16: float
    peak_tflops_fp8: float
    peak_tflops_nvfp4: float
    l2_bytes: int
    sm_count: int

    def peak_tflops_for(self, precision: str) -> float:
        p = str(precision or "bf16").strip().lower()
        if p in ("fp32", "f32", "float32", "tf32"):
            return self.peak_tflops_fp32
        if p in ("fp8", "f8", "float8", "e4m3", "e5m2", "float8_e4m3fn", "float8_e5m2", "mxfp8"):
            return self.peak_tflops_fp8
        if p in ("fp4", "nvfp4", "e2m1", "float4_e2m1fn_x2"):
            return self.peak_tflops_nvfp4
        return self.peak_tflops_bf16

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def device_roofline(target: str | None = None, *, num_sms: int | None = None) -> DeviceRoofline:
    """Return nominal peak bandwidth/compute roofline estimates for ``target``."""
    eff = str(_target.resolve_target(target, fallback="sm_100f") or "sm_100f").strip().lower()
    sms = int(_target.resolve_sm_count(eff, num_sms=num_sms))
    if eff.startswith("sm_103"):
        return DeviceRoofline(
            target=eff,
            name="B300 (nominal)",
            hbm_tb_s=8.0,
            peak_tflops_fp32=75.0,
            peak_tflops_bf16=2250.0,
            peak_tflops_fp8=4500.0,
            peak_tflops_nvfp4=13500.0,
            l2_bytes=128 * 1024 * 1024,
            sm_count=sms,
        )
    if eff.startswith("sm_100"):
        return DeviceRoofline(
            target=eff,
            name="B200 (nominal)",
            hbm_tb_s=8.0,
            peak_tflops_fp32=75.0,
            peak_tflops_bf16=2250.0,
            peak_tflops_fp8=4500.0,
            peak_tflops_nvfp4=9000.0,
            l2_bytes=128 * 1024 * 1024,
            sm_count=sms,
        )
    if eff.startswith("sm_107") or eff.startswith("sm_110"):
        return DeviceRoofline(
            target=eff,
            name="Next-Gen Datacenter (nominal)",
            hbm_tb_s=8.0,
            peak_tflops_fp32=80.0,
            peak_tflops_bf16=2500.0,
            peak_tflops_fp8=5000.0,
            peak_tflops_nvfp4=10000.0,
            l2_bytes=128 * 1024 * 1024,
            sm_count=sms,
        )
    if eff.startswith("sm_121"):
        return DeviceRoofline(
            target=eff,
            name="GB10 (nominal)",
            hbm_tb_s=0.273,
            peak_tflops_fp32=31.0,
            peak_tflops_bf16=250.0,
            peak_tflops_fp8=500.0,
            peak_tflops_nvfp4=1000.0,
            l2_bytes=24 * 1024 * 1024,
            sm_count=sms,
        )
    if eff.startswith("sm_120"):
        if sms >= 140:
            return DeviceRoofline(
                target=eff,
                name="RTX 5090 (nominal)",
                hbm_tb_s=1.792,
                peak_tflops_fp32=104.8,
                peak_tflops_bf16=419.0,
                peak_tflops_fp8=838.0,
                peak_tflops_nvfp4=1676.0,
                l2_bytes=96 * 1024 * 1024,
                sm_count=sms,
            )
        return DeviceRoofline(
            target=eff,
            name="RTX 5070 Ti (nominal)",
            hbm_tb_s=0.896,
            peak_tflops_fp32=44.0,
            peak_tflops_bf16=176.0,
            peak_tflops_fp8=352.0,
            peak_tflops_nvfp4=704.0,
            l2_bytes=48 * 1024 * 1024,
            sm_count=sms,
        )
    if eff.startswith("sm_90"):
        return DeviceRoofline(
            target=eff,
            name="H100/H200 (nominal)",
            hbm_tb_s=3.35,
            peak_tflops_fp32=67.0,
            peak_tflops_bf16=989.0,
            peak_tflops_fp8=1979.0,
            peak_tflops_nvfp4=1979.0,
            l2_bytes=50 * 1024 * 1024,
            sm_count=sms,
        )
    return DeviceRoofline(
        target=eff,
        name=f"{eff} (nominal)",
        hbm_tb_s=1.0,
        peak_tflops_fp32=40.0,
        peak_tflops_bf16=160.0,
        peak_tflops_fp8=320.0,
        peak_tflops_nvfp4=640.0,
        l2_bytes=32 * 1024 * 1024,
        sm_count=sms,
    )


@dataclasses.dataclass(frozen=True)
class WorkSpec:
    """Analytical work volume per invocation for roofline utilisation calculations."""

    bytes: int = 0
    flops: int = 0
    precision: str = "bf16"

    @classmethod
    def coerce(cls, work: WorkSpec | dict[str, Any] | None) -> WorkSpec:
        if work is None:
            return cls()
        if isinstance(work, WorkSpec):
            return work
        if isinstance(work, dict):
            return cls(
                bytes=int(work.get("bytes", 0)),
                flops=int(work.get("flops", 0)),
                precision=str(work.get("precision", "bf16")),
            )
        raise TypeError(f"work must be WorkSpec, dict, or None, got {type(work).__name__}")


def _median_ci95(samples: Sequence[float], *, seed: int = 0, boot: int = 512) -> tuple[float, float]:
    """Deterministic percentile bootstrap 95% confidence interval for the sample median."""
    if not samples:
        return (float("nan"), float("nan"))
    if len(samples) == 1:
        v = float(samples[0])
        return (v, v)
    vals = sorted(float(x) for x in samples)
    n = len(vals)
    if n <= 3:
        return (vals[0], vals[-1])
    rng = random.Random(seed)
    meds: list[float] = []
    for _ in range(boot):
        draw = [vals[rng.randrange(n)] for _ in range(n)]
        meds.append(statistics.median(draw))
    meds.sort()
    lo_i = max(0, int(0.025 * (len(meds) - 1)))
    hi_i = min(len(meds) - 1, int(math.ceil(0.975 * (len(meds) - 1))))
    return (meds[lo_i], meds[hi_i])


def _ratio_ci95(base_samples: Sequence[float], cand_samples: Sequence[float], *, seed: int = 1) -> tuple[float, float]:
    """95% CI on speedup = median(baseline) / median(candidate)."""
    if not base_samples or not cand_samples:
        return (float("nan"), float("nan"))
    if any(x <= 0.0 for x in cand_samples):
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    nb, nc = len(base_samples), len(cand_samples)
    ratios: list[float] = []
    for _ in range(512):
        mb = statistics.median(base_samples[rng.randrange(nb)] for _ in range(nb))
        mc = statistics.median(cand_samples[rng.randrange(nc)] for _ in range(nc))
        if mc > 0.0:
            ratios.append(mb / mc)
    if not ratios:
        return (float("nan"), float("nan"))
    ratios.sort()
    lo_i = max(0, int(0.025 * (len(ratios) - 1)))
    hi_i = min(len(ratios) - 1, int(math.ceil(0.975 * (len(ratios) - 1))))
    return (ratios[lo_i], ratios[hi_i])


def _stats_from_samples(
    name: str,
    samples_us: Sequence[float],
    *,
    launches: int,
    work: WorkSpec,
    roofline: DeviceRoofline,
    error: str = "",
) -> TimingStats:
    if error or not samples_us:
        return TimingStats(name=name, launches=launches, error=error or "no samples collected")
    vals = sorted(float(x) for x in samples_us)
    n = len(vals)
    med = float(statistics.median(vals))
    q25 = vals[max(0, (n - 1) // 4)]
    q75 = vals[min(n - 1, (3 * (n - 1)) // 4)]
    p95 = vals[min(n - 1, int(round(0.95 * (n - 1))))]
    ci_lo, ci_hi = _median_ci95(vals)

    tb_s: float | None = None
    tflops: float | None = None
    bw_pct: float | None = None
    cmp_pct: float | None = None
    bottleneck = "unknown"

    if med > 0.0:
        if work.bytes > 0:
            # bytes / (us * 1e-6) / 1e12 == bytes / (us * 1e6)
            tb_s = float(work.bytes) / (med * 1e6)
            if roofline.hbm_tb_s > 0.0:
                bw_pct = 100.0 * tb_s / roofline.hbm_tb_s
        if work.flops > 0:
            tflops = float(work.flops) / (med * 1e6)
            peak_tf = roofline.peak_tflops_for(work.precision)
            if peak_tf > 0.0:
                cmp_pct = 100.0 * tflops / peak_tf
        if bw_pct is not None and cmp_pct is not None:
            if abs(bw_pct - cmp_pct) < 5.0:
                bottleneck = "balanced"
            else:
                bottleneck = "memory-bound" if bw_pct > cmp_pct else "compute-bound"
        elif bw_pct is not None:
            bottleneck = "memory-bound"
        elif cmp_pct is not None:
            bottleneck = "compute-bound"

    return TimingStats(
        name=name,
        median_us=med,
        min_us=vals[0],
        max_us=vals[-1],
        p95_us=p95,
        iqr_us=q75 - q25,
        ci95_low_us=ci_lo,
        ci95_high_us=ci_hi,
        samples_us=tuple(vals),
        launches=launches,
        achieved_tb_s=tb_s,
        achieved_tflops=tflops,
        bw_pct_roofline=bw_pct,
        compute_pct_roofline=cmp_pct,
        bottleneck=bottleneck,
        error="",
    )


@dataclasses.dataclass(frozen=True)
class TimingStats:
    """Distribution and roofline utilisation summary for one benchmarked callable."""

    name: str
    median_us: float = float("nan")
    min_us: float = float("nan")
    max_us: float = float("nan")
    p95_us: float = float("nan")
    iqr_us: float = float("nan")
    ci95_low_us: float = float("nan")
    ci95_high_us: float = float("nan")
    samples_us: tuple[float, ...] = ()
    launches: int = 0
    achieved_tb_s: float | None = None
    achieved_tflops: float | None = None
    bw_pct_roofline: float | None = None
    compute_pct_roofline: float | None = None
    bottleneck: str = "unknown"
    error: str = ""

    @property
    def median_ms(self) -> float:
        return self.median_us / 1000.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "median_us": self.median_us,
            "min_us": self.min_us,
            "max_us": self.max_us,
            "p95_us": self.p95_us,
            "iqr_us": self.iqr_us,
            "ci95_low_us": self.ci95_low_us,
            "ci95_high_us": self.ci95_high_us,
            "samples_us": list(self.samples_us),
            "launches": self.launches,
            "achieved_tb_s": self.achieved_tb_s,
            "achieved_tflops": self.achieved_tflops,
            "bw_pct_roofline": self.bw_pct_roofline,
            "compute_pct_roofline": self.compute_pct_roofline,
            "bottleneck": self.bottleneck,
            "error": self.error,
        }


@dataclasses.dataclass(frozen=True)
class BenchReport:
    """Complete A/B benchmark report with median, 95% CI, roofline stats, and SVG rendering."""

    candidate: TimingStats
    baseline: TimingStats | None
    speedup: float | None
    speedup_ci95: tuple[float, float] | None
    target: str
    roofline: DeviceRoofline
    graph: bool
    l2_flush: bool
    rotate: bool
    rounds: int
    warmup: int
    work: WorkSpec

    def explain(self) -> str:
        mode = (
            f"graph={self.graph} l2_flush={self.l2_flush} rotate={self.rotate} "
            f"rounds={self.rounds} warmup={self.warmup}"
        )
        lines = [f"BenchReport(target={self.target!r} [{self.roofline.name}], {mode})"]
        entries = [self.candidate] + ([self.baseline] if self.baseline is not None else [])
        for st in entries:
            if st.error:
                lines.append(f"  {st.name:<22s} ERROR: {st.error}")
                continue
            parts = [
                f"median={st.median_us:.3f} us",
                f"95%CI=[{st.ci95_low_us:.3f}, {st.ci95_high_us:.3f}]",
                f"min={st.min_us:.3f}",
                f"p95={st.p95_us:.3f}",
            ]
            if st.achieved_tb_s is not None:
                pct = f" ({st.bw_pct_roofline:.1f}%)" if st.bw_pct_roofline is not None else ""
                parts.append(f"bw={st.achieved_tb_s:.3f} TB/s{pct}")
            if st.achieved_tflops is not None:
                pct = f" ({st.compute_pct_roofline:.1f}%)" if st.compute_pct_roofline is not None else ""
                parts.append(f"compute={st.achieved_tflops:.2f} TF/s{pct}")
            if st.bottleneck != "unknown":
                parts.append(f"[{st.bottleneck}]")
            lines.append(f"  {st.name:<22s} " + " | ".join(parts))
        if self.speedup is not None and math.isfinite(self.speedup):
            ci_s = ""
            if self.speedup_ci95 is not None and all(math.isfinite(x) for x in self.speedup_ci95):
                ci_s = f" (95%CI=[{self.speedup_ci95[0]:.3f}x, {self.speedup_ci95[1]:.3f}x])"
            lines.append(f"  speedup vs baseline : {self.speedup:.3f}x{ci_s}")
        return "\n".join(lines)

    def svg(self, *, width: int = 720, height: int = 260, title: str | None = None) -> str:
        """Render a self-contained SVG latency + 95% CI bar chart (with optional roofline strip)."""
        w = max(360, int(width))
        h = max(180, int(height))
        hdr = html.escape(title or f"Sleek Bench — {self.target} ({self.roofline.name})")
        rows = [self.candidate] + ([self.baseline] if self.baseline is not None else [])
        valid = [r for r in rows if not r.error and math.isfinite(r.median_us)]
        max_val = max(
            (max(r.median_us, r.ci95_high_us if math.isfinite(r.ci95_high_us) else r.median_us) for r in valid),
            default=1.0,
        )
        max_val = max(max_val, 1e-9) * 1.2
        bar_left = 180
        bar_right = w - 150
        bar_span = max(80, bar_right - bar_left)

        parts: list[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            'font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="12">',
            f'<rect width="{w}" height="{h}" fill="#0f172a" rx="8"/>',
            f'<text x="20" y="30" fill="#f8fafc" font-size="15" font-weight="600">{hdr}</text>',
        ]
        sub = f"graph={self.graph} · l2_flush={self.l2_flush} · rotate={self.rotate} · rounds={self.rounds}"
        if self.speedup is not None and math.isfinite(self.speedup):
            sub += f" · speedup={self.speedup:.3f}x"
        parts.append(f'<text x="20" y="49" fill="#94a3b8" font-size="11">{html.escape(sub)}</text>')

        y = 78
        colors = ("#38bdf8", "#94a3b8")
        for idx, st in enumerate(rows):
            label = html.escape(st.name[:22])
            parts.append(f'<text x="20" y="{y + 20}" fill="#e2e8f0" font-size="12">{label}</text>')
            if st.error or not math.isfinite(st.median_us):
                err_txt = html.escape((st.error or "error")[:45])
                parts.append(f'<text x="{bar_left}" y="{y + 20}" fill="#f87171">{err_txt}</text>')
                y += 54
                continue
            bw = max(2.0, bar_span * (st.median_us / max_val))
            col = colors[idx % len(colors)]
            parts.append(
                f'<rect x="{bar_left}" y="{y}" width="{bw:.2f}" height="28" rx="4" fill="{col}" opacity="0.9"/>'
            )
            if math.isfinite(st.ci95_low_us) and math.isfinite(st.ci95_high_us):
                x_lo = bar_left + bar_span * (st.ci95_low_us / max_val)
                x_hi = bar_left + bar_span * (st.ci95_high_us / max_val)
                cy = y + 14
                parts.append(
                    f'<line x1="{x_lo:.2f}" y1="{cy}" x2="{x_hi:.2f}" y2="{cy}" '
                    'stroke="#f8fafc" stroke-width="2"/>'
                )
                parts.append(
                    f'<line x1="{x_lo:.2f}" y1="{cy - 6}" x2="{x_lo:.2f}" y2="{cy + 6}" '
                    'stroke="#f8fafc" stroke-width="2"/>'
                )
                parts.append(
                    f'<line x1="{x_hi:.2f}" y1="{cy - 6}" x2="{x_hi:.2f}" y2="{cy + 6}" '
                    'stroke="#f8fafc" stroke-width="2"/>'
                )
            parts.append(
                f'<text x="{bar_right + 12}" y="{y + 19}" fill="#f8fafc" font-size="12">'
                f'{st.median_us:.3f} us</text>'
            )
            y += 54

        # Roofline utilisation strip
        c = self.candidate
        if not c.error and (c.bw_pct_roofline is not None or c.compute_pct_roofline is not None):
            ry = max(y + 10, h - 54)
            esc_cname = html.escape(c.name, quote=True)
            parts.append(
                f'<text x="20" y="{ry}" fill="#94a3b8" font-size="11">Roofline utilisation ({esc_cname})</text>'
            )
            ry += 10
            strip_x = 20
            strip_w = (w - 60) / 2.0
            if c.bw_pct_roofline is not None:
                pct = min(100.0, max(0.0, c.bw_pct_roofline))
                parts.append(f'<rect x="{strip_x}" y="{ry}" width="{strip_w:.1f}" height="12" rx="3" fill="#1e293b"/>')
                parts.append(
                    f'<rect x="{strip_x}" y="{ry}" width="{strip_w * pct / 100.0:.1f}" height="12" '
                    'rx="3" fill="#22c55e"/>'
                )
                parts.append(
                    f'<text x="{strip_x}" y="{ry + 26}" fill="#cbd5e1" font-size="11">'
                    f'HBM {c.achieved_tb_s:.2f}/{self.roofline.hbm_tb_s:.2f} TB/s ({c.bw_pct_roofline:.1f}%)</text>'
                )
                strip_x += strip_w + 20
            if c.compute_pct_roofline is not None:
                peak_tf = self.roofline.peak_tflops_for(self.work.precision)
                esc_prec = html.escape(self.work.precision.upper(), quote=True)
                pct = min(100.0, max(0.0, c.compute_pct_roofline))
                parts.append(f'<rect x="{strip_x}" y="{ry}" width="{strip_w:.1f}" height="12" rx="3" fill="#1e293b"/>')
                parts.append(
                    f'<rect x="{strip_x}" y="{ry}" width="{strip_w * pct / 100.0:.1f}" height="12" '
                    'rx="3" fill="#f59e0b"/>'
                )
                parts.append(
                    f'<text x="{strip_x}" y="{ry + 26}" fill="#cbd5e1" font-size="11">'
                    f'{esc_prec} {c.achieved_tflops:.1f}/{peak_tf:.1f} TF/s '
                    f'({c.compute_pct_roofline:.1f}%)</text>'
                )

        parts.append("</svg>")
        return "\n".join(parts)

    def save_svg(self, path: str | Path, **kwargs: Any) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{out.stem}.", suffix=".tmp.svg", dir=str(out.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(self.svg(**kwargs))
            os.replace(tmp_name, out)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "roofline": self.roofline.to_dict(),
            "graph": self.graph,
            "l2_flush": self.l2_flush,
            "rotate": self.rotate,
            "rounds": self.rounds,
            "warmup": self.warmup,
            "work": dataclasses.asdict(self.work),
            "candidate": self.candidate.to_dict(),
            "baseline": None if self.baseline is None else self.baseline.to_dict(),
            "speedup": self.speedup,
            "speedup_ci95": list(self.speedup_ci95) if self.speedup_ci95 is not None else None,
        }

    def __str__(self) -> str:
        return self.explain()


def _label_of(obj: Any, fallback: str) -> str:
    nm = getattr(obj, "name", None) or getattr(obj, "__name__", None)
    return str(nm) if nm else fallback


def _run_cpu_interleaved(
    entries: list[tuple[str, Callable[[], Any]]],
    *,
    rounds: int,
    warmup: int,
    launches: int,
    rotate: bool,
) -> tuple[dict[str, list[float]], dict[str, str]]:
    samples: dict[str, list[float]] = {nm: [] for nm, _ in entries}
    errors: dict[str, str] = {}
    live: list[tuple[str, Callable[[], Any]]] = []
    for nm, call in entries:
        try:
            for _ in range(warmup):
                call()
            live.append((nm, call))
        except Exception as exc:
            errors[nm] = f"{type(exc).__name__}: {exc}"
    if not live:
        return samples, errors
    for r in range(rounds):
        order = (live[r % len(live):] + live[:r % len(live)]) if rotate else live
        for nm, call in order:
            t0 = time.perf_counter_ns()
            try:
                for _ in range(launches):
                    call()
            except Exception as exc:
                errors[nm] = f"{type(exc).__name__}: {exc}"
                continue
            dt_us = (time.perf_counter_ns() - t0) / 1000.0 / float(launches)
            samples[nm].append(dt_us)
    return samples, errors


def _run_gpu_graph_interleaved(
    entries: list[tuple[str, Callable[[], Any]]],
    *,
    rounds: int,
    warmup: int,
    launches: int,
    l2_flush: bool,
    flush_l2_mb: int | None,
    rotate: bool,
    stream: Any,
) -> tuple[dict[str, list[float]], dict[str, str]]:
    from . import cuda
    from ._errors import CaptureError

    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        raise RuntimeError(
            "sleek.bench: CUDA_VISIBLE_DEVICES is empty for graph=True; "
            "pass graph=False to benchmark CPU callables."
        )
    try:
        props = cuda.get_device_properties()
    except Exception as exc:
        raise RuntimeError(
            f"sleek.bench: CUDA device unavailable for graph=True ({exc}); "
            "pass graph=False to benchmark CPU callables."
        ) from exc

    s = stream if stream is not None else cuda.Stream()
    flush_buf = None
    if l2_flush:
        import sleek

        if flush_l2_mb is not None:
            flush_bytes = max(1, int(flush_l2_mb)) * 1024 * 1024
        else:
            l2_b = int(getattr(props, "L2_cache_size", 48 * 1024 * 1024))
            flush_bytes = max(16 * 1024 * 1024, 2 * l2_b)
        flush_buf = sleek.empty((flush_bytes,), dtype=sleek.uint8, device="cuda")

    graphs: dict[str, Any] = {}
    errors: dict[str, str] = {}
    samples: dict[str, list[float]] = {nm: [] for nm, _ in entries}
    for nm, call in entries:
        try:
            with cuda.stream(s):
                for _ in range(warmup):
                    call()
            s.synchronize()
            g = cuda.CUDAGraph()
            with cuda.graph(g, stream=s):
                for _ in range(launches):
                    call()
            g.upload(s)
            graphs[nm] = g
        except CaptureError as exc:
            errors[nm] = f"allocates during capture: {exc}"
        except Exception as exc:
            errors[nm] = f"{type(exc).__name__}: {exc}"

    names = list(graphs)
    if not names:
        return samples, errors

    with cuda.stream(s):
        for g in graphs.values():
            g.replay()
        s.synchronize()
        pairs: list[tuple[str, Any, Any]] = []
        for r in range(rounds):
            order = (names[r % len(names):] + names[:r % len(names)]) if rotate else names
            for nm in order:
                if flush_buf is not None:
                    flush_buf.fill_(0)
                a = cuda.Event(enable_timing=True)
                b = cuda.Event(enable_timing=True)
                a.record(s)
                graphs[nm].replay()
                b.record(s)
                pairs.append((nm, a, b))
        s.synchronize()

    for nm, a, b in pairs:
        samples[nm].append(float(a.elapsed_time(b)) * 1000.0 / float(launches))
    return samples, errors


def bench(
    fn_or_kernel: Callable[..., Any],
    *args: Any,
    baseline: Callable[..., Any] | None = None,
    graph: bool = True,
    l2_flush: bool = True,
    rotate: bool = True,
    work: WorkSpec | dict[str, Any] | None = None,
    rounds: int = 7,
    warmup: int = 2,
    launches: int | None = None,
    flush_l2_mb: int | None = None,
    target: str | None = None,
    roofline: DeviceRoofline | None = None,
    name: str | None = None,
    baseline_name: str | None = None,
    timer: Callable[..., Sequence[float]] | None = None,
    stream: Any = None,
) -> BenchReport:
    """Benchmark ``fn_or_kernel(*args)`` (optionally interleaved A/B against ``baseline(*args)``).

    Returns a :class:`BenchReport` containing median latency, 95% bootstrap confidence interval,
    achieved TB/s & TFLOP/s vs :func:`device_roofline`, speedup + 95% CI, ``.explain()``, and ``.svg()``.
    """
    if not callable(fn_or_kernel):
        raise TypeError(f"sleek.bench expects a callable, got {type(fn_or_kernel).__name__}")
    if baseline is not None and not callable(baseline):
        raise TypeError(f"sleek.bench baseline must be callable or None, got {type(baseline).__name__}")
    n_rounds = int(rounds)
    if n_rounds < 1:
        raise ValueError(f"sleek.bench rounds must be >= 1, got {rounds!r}")
    n_warm = max(0, int(warmup))
    work_spec = WorkSpec.coerce(work)
    eff_target = str(_target.resolve_target(target, fallback="sm_100f") or "sm_100f")
    roof = roofline if roofline is not None else device_roofline(eff_target)
    n_launches = max(1, int(launches)) if launches is not None else (1 if (graph and l2_flush) else 5)

    cand_name = name or _label_of(fn_or_kernel, "candidate")
    base_name = (baseline_name or _label_of(baseline, "baseline")) if baseline is not None else None

    entries: list[tuple[str, Callable[[], Any]]] = [(cand_name, lambda: fn_or_kernel(*args))]
    if baseline is not None and base_name is not None:
        if base_name == cand_name:
            base_name = f"{base_name}_baseline"
        entries.append((base_name, lambda: baseline(*args)))

    if timer is not None:
        samples_map: dict[str, list[float]] = {nm: [] for nm, _ in entries}
        errors_map: dict[str, str] = {}
        for r in range(n_rounds):
            order = (entries[r % len(entries):] + entries[:r % len(entries)]) if rotate else entries
            for nm, call in order:
                if nm in errors_map:
                    continue
                try:
                    out = timer(call, rounds=1, warmup=n_warm if r == 0 else 0, launches=n_launches)
                    samples_map[nm].extend(float(x) for x in out)
                except Exception as exc:
                    errors_map[nm] = f"{type(exc).__name__}: {exc}"
    elif graph:
        samples_map, errors_map = _run_gpu_graph_interleaved(
            entries,
            rounds=n_rounds,
            warmup=max(1, n_warm),
            launches=n_launches,
            l2_flush=bool(l2_flush),
            flush_l2_mb=flush_l2_mb,
            rotate=bool(rotate),
            stream=stream,
        )
    else:
        samples_map, errors_map = _run_cpu_interleaved(
            entries,
            rounds=n_rounds,
            warmup=n_warm,
            launches=n_launches,
            rotate=bool(rotate),
        )

    cand_stats = _stats_from_samples(
        cand_name,
        samples_map[cand_name],
        launches=n_launches,
        work=work_spec,
        roofline=roof,
        error=errors_map.get(cand_name, ""),
    )
    base_stats: TimingStats | None = None
    speedup: float | None = None
    speedup_ci: tuple[float, float] | None = None
    if baseline is not None and base_name is not None:
        base_stats = _stats_from_samples(
            base_name,
            samples_map[base_name],
            launches=n_launches,
            work=work_spec,
            roofline=roof,
            error=errors_map.get(base_name, ""),
        )
        if not cand_stats.error and not base_stats.error and cand_stats.median_us > 0.0:
            speedup = base_stats.median_us / cand_stats.median_us
            speedup_ci = _ratio_ci95(base_stats.samples_us, cand_stats.samples_us)

    return BenchReport(
        candidate=cand_stats,
        baseline=base_stats,
        speedup=speedup,
        speedup_ci95=speedup_ci,
        target=eff_target,
        roofline=roof,
        graph=bool(graph),
        l2_flush=bool(l2_flush),
        rotate=bool(rotate),
        rounds=n_rounds,
        warmup=n_warm,
        work=work_spec,
    )
