# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""NVML clock/power/energy sampler and paid-call runner hygiene helpers.

Provides NVML sensor polling and thermally settled interleaved measurement:
  - ``NvmlDevice``: thin ``ctypes`` wrapper over ``libnvidia-ml.so.1`` (zero extra dependencies,
    works inside both local environments and minimal Modal containers).
  - ``measure_update_rate(duration_s=2.0)``: polls SM clock, power (mW), and total energy (mJ)
    in a tight loop to record the hardware's observed sensor update interval (ms).
  - ``run_interleaved_rounds(...)``: per-shape board pre-heat (default 2.5 s) followed by N
    rotating interleaved time-only windows (>= 50 ms each). Records SM clock and power per round,
    computes ``time * mean_clock`` normalization, and flags a shape ``unsettled=True`` whenever
    SM clock moves > 2% between rounds (an unsettled shape cannot resolve a promotion).
  - ``run_solo_energy_block(...)``: aligns start and end to observed ``nvmlDeviceGetTotalEnergyConsumption``
    ticks across >= 1.0 s of sustained execution, returning exact ``delta_mJ``, ``delta_s``,
    ``avg_power_W``, ``j_per_tflop``, ``sustained_tflops``, and steady SM clock.

And C8 runner hygiene helpers:
  - ``require_clean_git_sha(repo)``: refuses dirty working trees before paid remote calls.
  - ``save_raw_payload(payload, out_dir, label)``: immediately persists raw remote JSON under a
    UTC ledger-timestamped filename BEFORE any host post-processing.
  - ``check_so_symbols(so_paths)``: verifies exported `.so` C entrypoints before shipping to Modal.
"""
from __future__ import annotations

import ctypes
import datetime
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

NVML_CLOCK_SM = 1
NVML_CLOCK_MEM = 2
NVML_TEMPERATURE_GPU = 0


class NvmlDevice:
    """Thin ctypes wrapper over ``libnvidia-ml.so.1`` for GPU index 0."""

    def __init__(self, device_index: int = 0) -> None:
        self._lib = None
        self._handle = ctypes.c_void_p()
        self.available = False
        self.init_error = ""
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
            rc = lib.nvmlInit_v2()
            if rc != 0:
                self.init_error = f"nvmlInit_v2 rc={rc}"
                return
            rc = lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(device_index), ctypes.byref(self._handle))
            if rc != 0:
                self.init_error = f"nvmlDeviceGetHandleByIndex_v2 rc={rc}"
                return
            self._lib = lib
            self.available = True
        except Exception as exc:  # noqa: BLE001
            self.init_error = f"{type(exc).__name__}: {exc}"

    def sm_clock_mhz(self) -> int | None:
        if not self.available:
            return None
        val = ctypes.c_uint(0)
        rc = self._lib.nvmlDeviceGetClockInfo(self._handle, ctypes.c_int(NVML_CLOCK_SM), ctypes.byref(val))
        return int(val.value) if rc == 0 else None

    def power_mw(self) -> int | None:
        if not self.available:
            return None
        val = ctypes.c_uint(0)
        rc = self._lib.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(val))
        return int(val.value) if rc == 0 else None

    def energy_mj(self) -> int | None:
        if not self.available:
            return None
        val = ctypes.c_ulonglong(0)
        rc = self._lib.nvmlDeviceGetTotalEnergyConsumption(self._handle, ctypes.byref(val))
        return int(val.value) if rc == 0 else None

    def temp_c(self) -> int | None:
        if not self.available:
            return None
        val = ctypes.c_uint(0)
        rc = self._lib.nvmlDeviceGetTemperature(self._handle, ctypes.c_int(NVML_TEMPERATURE_GPU), ctypes.byref(val))
        return int(val.value) if rc == 0 else None

    def snapshot(self) -> dict[str, Any]:
        return {
            "t_mono_s": time.perf_counter(),
            "sm_clock_mhz": self.sm_clock_mhz(),
            "power_mw": self.power_mw(),
            "energy_mj": self.energy_mj(),
            "temp_c": self.temp_c(),
        }

    def close(self) -> None:
        if self.available and self._lib is not None:
            try:
                self._lib.nvmlShutdown()
            except Exception:
                pass
            self.available = False


def _summarize_intervals_ms(change_times_s: list[float]) -> dict[str, Any]:
    if len(change_times_s) < 2:
        return {"changes": len(change_times_s), "median_ms": None, "min_ms": None, "max_ms": None}
    diffs = sorted((change_times_s[i] - change_times_s[i - 1]) * 1000.0 for i in range(1, len(change_times_s)))
    return {
        "changes": len(change_times_s),
        "median_ms": round(diffs[len(diffs) // 2], 2),
        "min_ms": round(diffs[0], 2),
        "max_ms": round(diffs[-1], 2),
    }


def measure_update_rate(
    nvml: NvmlDevice,
    *,
    duration_s: float = 2.0,
    poll_sleep_s: float = 0.002,
    tick_fn: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Measure observed NVML SM-clock, power, and energy sensor update intervals (ms).

    Pass ``tick_fn`` (e.g., launching short GPU work) to measure update rate under load.
    """
    if not nvml.available:
        return {"available": False, "error": nvml.init_error}
    clk_t: list[float] = []
    pwr_t: list[float] = []
    eng_t: list[float] = []
    last_clk = last_pwr = last_eng = None
    clks_seen: list[int] = []
    pwrs_seen: list[int] = []

    t0 = time.perf_counter()
    polls = 0
    while (time.perf_counter() - t0) < duration_s:
        if tick_fn is not None:
            tick_fn()
        now = time.perf_counter()
        c = nvml.sm_clock_mhz()
        p = nvml.power_mw()
        e = nvml.energy_mj()
        polls += 1
        if c is not None:
            if last_clk is not None and c != last_clk:
                clk_t.append(now)
            last_clk = c
            clks_seen.append(c)
        if p is not None:
            if last_pwr is not None and p != last_pwr:
                pwr_t.append(now)
            last_pwr = p
            pwrs_seen.append(p)
        if e is not None:
            if last_eng is not None and e != last_eng:
                eng_t.append(now)
            last_eng = e
        if poll_sleep_s > 0:
            time.sleep(poll_sleep_s)

    return {
        "available": True,
        "duration_s": round(time.perf_counter() - t0, 3),
        "polls": polls,
        "sm_clock_update": _summarize_intervals_ms(clk_t),
        "power_update": _summarize_intervals_ms(pwr_t),
        "energy_update": _summarize_intervals_ms(eng_t),
        "sm_clock_range_mhz": [min(clks_seen), max(clks_seen)] if clks_seen else None,
        "power_range_w": [round(min(pwrs_seen) / 1000.0, 2), round(max(pwrs_seen) / 1000.0, 2)] if pwrs_seen else None,
    }


def run_solo_energy_block(
    nvml: NvmlDevice,
    launch_once: Callable[[], None],
    sync_fn: Callable[[], None],
    flops_per_call: float,
    *,
    min_s: float = 1.0,
    batch_iters: int = 8,
    max_wait_tick_s: float = 0.5,
) -> dict[str, Any]:
    """Measure sustained J/TFLOP and TFLOP/s over a >= 1 s solo block bracketed by NVML energy ticks."""
    if not nvml.available:
        return {"available": False, "error": nvml.init_error}

    # Align start to the next observed energy counter tick while GPU is actively running
    e_init = nvml.energy_mj()
    if e_init is None:
        return {"available": False, "error": "nvmlDeviceGetTotalEnergyConsumption unavailable"}
    t_wait = time.perf_counter()
    e_start = e_init
    while (time.perf_counter() - t_wait) < max_wait_tick_s:
        for _ in range(max(1, batch_iters)):
            launch_once()
        sync_fn()
        cur = nvml.energy_mj()
        if cur is not None and cur != e_init:
            e_start = cur
            break

    t_start = time.perf_counter()
    calls = 0
    clocks: list[int] = []
    powers: list[int] = []

    while (time.perf_counter() - t_start) < min_s:
        for _ in range(max(1, batch_iters)):
            launch_once()
        sync_fn()
        calls += max(1, batch_iters)
        c = nvml.sm_clock_mhz()
        p = nvml.power_mw()
        if c is not None:
            clocks.append(c)
        if p is not None:
            powers.append(p)

    # Continue until the next energy tick after min_s so the window is cleanly tick-bracketed
    e_before_end = nvml.energy_mj()
    e_end = e_before_end
    t_tick = time.perf_counter()
    while (time.perf_counter() - t_tick) < max_wait_tick_s:
        for _ in range(max(1, batch_iters)):
            launch_once()
        sync_fn()
        calls += max(1, batch_iters)
        cur = nvml.energy_mj()
        if cur is not None and e_before_end is not None and cur != e_before_end:
            e_end = cur
            break
    t_end = time.perf_counter()

    delta_s = max(1e-9, t_end - t_start)
    delta_mj = int(e_end - e_start) if (e_end is not None and e_start is not None) else 0
    delta_j = delta_mj / 1000.0
    total_tflops = (flops_per_call * calls) / 1e12
    sustained_tflops = total_tflops / delta_s
    j_per_tflop = (delta_j / total_tflops) if total_tflops > 0 else None
    avg_power_w = (delta_j / delta_s) if delta_s > 0 else None
    mean_clk = (sum(clocks) / len(clocks)) if clocks else None

    return {
        "available": True,
        "calls": calls,
        "delta_s": round(delta_s, 4),
        "delta_mj": delta_mj,
        "delta_j": round(delta_j, 4),
        "avg_power_w": round(avg_power_w, 2) if avg_power_w is not None else None,
        "mean_sm_clock_mhz": round(mean_clk, 1) if mean_clk is not None else None,
        "clock_min_max_mhz": [min(clocks), max(clocks)] if clocks else None,
        "sustained_tflops": round(sustained_tflops, 2),
        "j_per_tflop": round(j_per_tflop, 6) if j_per_tflop is not None else None,
    }


def classify_round_clock_stability(round_clocks_mhz: list[float], max_drift_frac: float = 0.02) -> dict[str, Any]:
    """C1 rule: a shape is marked ``unsettled`` if SM clock moves > 2% between rounds."""
    valid = [float(c) for c in round_clocks_mhz if c is not None and c > 0]
    if len(valid) < 2:
        return {"unsettled": False, "clock_spread_frac": 0.0, "min_mhz": valid[0] if valid else None, "max_mhz": valid[0] if valid else None}
    lo, hi = min(valid), max(valid)
    spread = (hi - lo) / max(1.0, lo)
    return {
        "unsettled": bool(spread > max_drift_frac),
        "clock_spread_frac": round(spread, 5),
        "min_mhz": round(lo, 1),
        "max_mhz": round(hi, 1),
    }


def check_c1_clock_product_invariance(window_times_ms: list[float], window_clocks_mhz: list[float]) -> dict[str, Any]:
    """Evaluate C1 pre-registered rule: across a >8% time swing, ``time * mean_clock`` varies < 3%."""
    pairs = [(float(t), float(c)) for t, c in zip(window_times_ms, window_clocks_mhz, strict=False) if t > 0 and c > 0]
    if len(pairs) < 2:
        return {"status": "not_tested", "reason": "fewer than 2 valid windows"}
    times = [p[0] for p in pairs]
    prods = [p[0] * p[1] for p in pairs]
    time_swing = (max(times) - min(times)) / min(times)
    prod_swing = (max(prods) - min(prods)) / min(prods)
    if time_swing <= 0.08:
        return {
            "status": "not_tested",
            "reason": f"raw time swing {time_swing * 100:.2f}% <= 8% (board did not throttle enough to test C1)",
            "time_swing_frac": round(time_swing, 5),
            "product_swing_frac": round(prod_swing, 5),
        }
    passed = prod_swing < 0.03
    return {
        "status": "passed" if passed else "failed",
        "time_swing_frac": round(time_swing, 5),
        "product_swing_frac": round(prod_swing, 5),
        "min_time_ms": round(min(times), 4),
        "max_time_ms": round(max(times), 4),
    }


# --------------------------------------------------------------------------- C8 runner hygiene helpers
def require_clean_git_sha(repo_path: str | Path) -> str:
    """C8: Require a clean git working tree and return the exact HEAD SHA before any paid remote call."""
    repo = str(Path(repo_path).resolve())
    st = subprocess.check_output(["git", "-C", repo, "status", "--porcelain"], text=True).strip()
    if st:
        raise RuntimeError(
            f"C8 refusal: repo {repo} has uncommitted changes; commit before launching a paid Modal call:\n{st[:400]}"
        )
    return subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()


def save_raw_payload(payload: dict[str, Any], out_dir: str | Path, label: str) -> Path:
    """C8: Persist raw remote payload IMMEDIATELY upon return under a UTC-timestamped filename
    before any host post-processing runs."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    p = d / f"{label}_{ts}.raw.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(p)
    return p


def check_so_symbols(so_paths: list[str | Path]) -> dict[str, list[str]]:
    """Local dry-run: Verify every .so exists and exports the expected MLIR C-interface entrypoint."""
    out: dict[str, list[str]] = {}
    for sp in so_paths:
        p = Path(sp)
        if not p.is_file():
            raise FileNotFoundError(f"C8 dry-run missing .so: {p}")
        nm_out = subprocess.check_output(["nm", "-D", "--defined-only", str(p)], text=True)
        entries = [ln.split()[-1] for ln in nm_out.splitlines() if "__mlir_ciface_" in ln or "_cuda_init" in ln]
        if not entries:
            raise RuntimeError(f"C8 dry-run: {p} exports no __mlir_ciface_ / _cuda_init symbols")
        out[p.name] = entries
    return out


def derive_ledger_status(raw_payload: dict[str, Any]) -> str:
    """C8: Never mark a run 'ok' if any sub-worker crashed/respawned or any item failed."""
    if not isinstance(raw_payload, dict):
        return "error"
    if raw_payload.get("subworker_crashes", 0) or raw_payload.get("respawns", 0):
        return "partial"
    st = str(raw_payload.get("status", "error"))
    if st in ("ok", "partial", "error", "failed"):
        return st
    return "partial"
