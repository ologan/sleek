# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU-only tests for ``sleek.remote.forecast`` (``sleek forecast --to b200``)."""
from __future__ import annotations

import pytest

from sleek.remote.forecast import (
    DEVICE_PRESETS,
    KernelForecastStats,
    analyze_ptx_stats,
    forecast_run,
    resolve_device_preset,
)

_WARP_MMA_PTX = """\
.version 8.8
.target sm_120a
.address_size 64
.visible .entry matmul_k(.param .u64 p0) {
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f0, %f1, %f2, %f3}, {%r0, %r1, %r2, %r3}, {%r4, %r5}, {%f0, %f1, %f2, %f3};
    ret;
}
"""

_TCGEN05_PTX = """\
.version 9.1
.target sm_100f
.address_size 64
.visible .entry matmul_tc(.param .u64 p0) {
    tcgen05.mma.cta_group::1.kind::f16 [%r0], %rd0, %rd1, %r1, {%r2, %r3};
    ret;
}
"""


def test_device_presets_and_aliases():
    assert set(DEVICE_PRESETS) == {"B200", "B300", "RTX5090", "RTX5070Ti"}
    assert resolve_device_preset("b200").num_sms == 148
    assert resolve_device_preset("sm_103f").vram_gb == 288.0
    assert resolve_device_preset("rtx-5090").vram_gb == 32.0
    assert resolve_device_preset("5070ti").num_sms == 70
    with pytest.raises(ValueError):
        resolve_device_preset("unknown_gpu")


def test_forecast_roofline_tcgen05_vs_warp_mma_and_cost():
    tc_rep = forecast_run(
        target_device="B200",
        backend="modal",
        ptx_texts={"matmul_tc": _TCGEN05_PTX},
        total_flops=1e14,
        total_bytes=1e11,
        vram_bytes=40 * (1024**3),
        steps=100,
    )
    wm_rep = forecast_run(
        target_device="B200",
        backend="modal",
        ptx_texts={"matmul_k": _WARP_MMA_PTX},
        total_flops=1e14,
        total_bytes=1e11,
        vram_bytes=40 * (1024**3),
        steps=100,
    )
    assert tc_rep.oom_risk is False
    assert tc_rep.bottleneck == "compute"
    assert not any("NO_TCGEN05" in f for f in tc_rep.regression_flags)
    assert any("NO_TCGEN05_ON_SM10X" in f for f in wm_rep.regression_flags)
    assert wm_rep.predicted_step_ms > tc_rep.predicted_step_ms
    assert tc_rep.estimated_cost_usd > 0.0
    assert "Forecast: B200" in tc_rep.format_table()


def test_forecast_oom_spill_regression_and_budget_flags():
    k_spill = KernelForecastStats(name="spilled_k", regs=255, stack_bytes=32, smem_bytes=256 * 1024, has_tcgen05=True)
    rep = forecast_run(
        target_device="RTX5070Ti",
        backend="vastai",
        kernels=[k_spill],
        total_flops=2e13,
        total_bytes=5e10,
        vram_bytes=24 * (1024**3),
        baseline_step_ms=50.0,
        steps=500,
        max_usd=0.01,
    )
    assert rep.oom_risk is True
    assert "VRAM_OOM" in rep.regression_flags
    assert "SPILL:spilled_k" in rep.regression_flags
    assert "SMEM_OVERFLOW:spilled_k" in rep.regression_flags
    assert "STEP_TIME_REGRESSION" in rep.regression_flags
    assert "BUDGET_EXCEEDED" in rep.regression_flags
    assert rep.budget_ok is False


def test_forecast_local_step_scaling():
    stats = analyze_ptx_stats("matmul_tc", _TCGEN05_PTX, regs=80, stack_bytes=0, smem_bytes=65536)
    assert stats.has_tcgen05 is True
    rep = forecast_run(
        target_device="B300",
        backend="verda",
        kernels=[stats],
        local_step_ms=100.0,
        local_device="RTX5070Ti",
        steps=10,
    )
    assert rep.scaled_from_local_ms is not None
    assert rep.predicted_step_ms < 100.0
    assert rep.cost_breakdown["billing_step_s"] == 60.0


def test_forecast_nan_and_mixed_precision_vram():
    with pytest.raises(ValueError, match="finite"):
        forecast_run(target_device="B200", local_step_ms=float("inf"))
    # BF16 mixed-precision AdamW = 16 B/param (2 w + 2 g + 4 master + 8 m/v).
    rep = forecast_run(target_device="B200", model_params=1024**3, dtype_bytes=2)
    assert rep.vram_estimated_gb == pytest.approx(16.0)
    k_bad = KernelForecastStats(name="bad_sb", stack_bytes="0")  # type: ignore[arg-type]
    rep_bad = forecast_run(target_device="B200", kernels=[k_bad])
    assert "INVALID_STACK_BYTES:bad_sb" in rep_bad.regression_flags
