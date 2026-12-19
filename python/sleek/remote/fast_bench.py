# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Fast CUDA-driver benchmarking & adaptive watchdog harness for ``sleek.remote``.

Uses ONLY Python stdlib + ``ctypes`` + ``numpy`` + ``libcuda.so.1`` (ZERO PyTorch, ZERO CuTe DSL, ZERO nvcc).

Provides:
  - ``AdaptiveWatchdogRunner``: Persistent GPU child worker with adaptive timeouts
    (``smoke_timeout_s`` for small probes ``<= 1_000_000`` elements, ``timed_timeout_s`` for
    large shapes), instant ``SIGKILL`` recovery on hang/crash, and automatic worker respawn.
  - ``interleaved_graph_bench``: CUDA-Graph interleaved ``A,B,A,B,A,B`` timer via
    ``libcuda.so.1`` (``cuStreamBeginCapture_v2`` / ``cuStreamEndCapture`` /
    ``cuGraphInstantiateWithFlags`` / ``cuGraphLaunch`` / ``cuEventRecord`` / ``cuEventElapsedTime``),
    shared GPU thermal pre-heat, rotating L2-flush buffer slots, and mandatory in-loop
    ``FastGpuOps.checksum_stats`` output integrity verification.
"""
from __future__ import annotations

import ctypes
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from .fast_kernels import DT_F32, FastGpuOps
from .runner import (
    CU_STREAM_CAPTURE_MODE_RELAXED,
    CU_STREAM_NON_BLOCKING,
    _configure_graph_driver_api,
    _CudaDriver,
    _instantiate_graph,
    _kill_process_group,
    _read_json_line,
    _read_json_line_ex,
)


@dataclass(frozen=True)
class WatchdogTask:
    """Single GPU kernel task executed inside ``AdaptiveWatchdogRunner``."""

    name: str
    ptx: str
    entry: str
    grid: tuple[int, int, int] = (1, 1, 1)
    block: tuple[int, int, int] = (256, 1, 1)
    smem_bytes: int = 0
    n_elems: int = 0
    is_timed: bool = False
    timeout_s: float | None = None
    out_bytes: int = 0
    pass_out_ptr: bool = True
    scalar_args: tuple[tuple[str, int | float], ...] = ()
    fill_seed: int | None = None
    fill_mode: int = 0
    checksum_dtype: int | None = None
    expected_stats: tuple[int, int, int, int] | None = None


@dataclass(frozen=True)
class WatchdogResult:
    """Per-task outcome from ``AdaptiveWatchdogRunner``."""

    name: str
    status: str  # "ok" | "timeout" | "mismatch" | "error" | "crash" | "respawn_exhausted"
    elapsed_s: float
    timeout_used_s: float
    stats: tuple[int, int, int, int] | None = None
    error: str = ""
    worker_pid: int = 0
    respawned_before: bool = False


@dataclass(frozen=True)
class GraphBenchResult:
    """Outcome of ``interleaved_graph_bench``."""

    median_ms_a: float
    median_ms_b: float
    spread_pct_a: float
    spread_pct_b: float
    speedup_b_over_a: float
    settled: bool
    output_check_ok: bool
    windows_a_ms: tuple[float, ...]
    windows_b_ms: tuple[float, ...]
    window_stats_a: tuple[tuple[int, int, int, int] | None, ...]
    window_stats_b: tuple[tuple[int, int, int, int] | None, ...]
    error: str = ""
    replays_per_window: int = 1
    n_pairs: int = 3
    n_slots: int = 2


def _make_scalar_ctype(kind: str, val: int | float) -> Any:
    if kind == "u64":
        return ctypes.c_uint64(int(val) & 0xFFFFFFFFFFFFFFFF)
    if kind == "i64":
        return ctypes.c_int64(int(val))
    if kind == "u32":
        return ctypes.c_uint32(int(val) & 0xFFFFFFFF)
    if kind == "i32":
        return ctypes.c_int32(int(val))
    if kind == "f32":
        return ctypes.c_float(float(val))
    if kind == "f64":
        return ctypes.c_double(float(val))
    raise ValueError(f"unsupported scalar arg type {kind!r}")


def _is_cuda_error_text(msg: str) -> bool:
    low = msg.lower()
    return "curesult=" in low or "cuda" in low or "cuinit" in low or "culaunch" in low


# Graph driver ctypes setup & instantiation shared from sleek.remote.runner


def _capture_slot_graph(
    drv: _CudaDriver,
    stream: ctypes.c_void_p,
    launch_fn: Callable[[int, int], None],
    start_slot: int,
    n_slots: int,
    replays_per_window: int,
) -> tuple[ctypes.c_void_p, ctypes.c_void_p]:
    cu = drv.cu
    stream_int = int(stream.value or 0)
    drv._chk(cu.cuStreamBeginCapture_v2(stream, CU_STREAM_CAPTURE_MODE_RELAXED), "cuStreamBeginCapture_v2")
    graph = ctypes.c_void_p()
    try:
        for r in range(replays_per_window):
            launch_fn((start_slot + r) % n_slots, stream_int)
    except Exception:
        # Always attempt to end capture so the stream is not left in capture mode.
        try:
            cu.cuStreamEndCapture(stream, ctypes.byref(graph))
            if graph.value:
                cu.cuGraphDestroy(graph)
        except Exception:
            pass
        raise
    drv._chk(cu.cuStreamEndCapture(stream, ctypes.byref(graph)), "cuStreamEndCapture")
    try:
        gexec = _instantiate_graph(drv, graph)
    except Exception:
        if graph.value:
            cu.cuGraphDestroy(graph)
        raise
    return graph, gexec


def interleaved_graph_bench(
    ops: FastGpuOps,
    launch_a: Callable[[int, int], None],
    launch_b: Callable[[int, int], None],
    *,
    n_slots: int = 2,
    n_pairs: int = 3,
    replays_per_window: int = 10,
    preheat_s: float = 0.2,
    out_ptrs_a: Sequence[int] | None = None,
    out_ptrs_b: Sequence[int] | None = None,
    out_bytes: int = 0,
    checksum_dtype: int = DT_F32,
    expected_stats_a: tuple[int, int, int, int] | None = None,
    expected_stats_b: tuple[int, int, int, int] | None = None,
    allow_nonfinite: bool = False,
    post_window_hook: Callable[[str, int, int, int], None] | None = None,
) -> GraphBenchResult:
    """Time two GPU variants A and B via interleaved CUDA-Graph ``A,B,A,B,A,B`` windows.

    Features:
      - Captures ``n_slots`` rotating CUDA graphs per variant (each graph executing
        ``replays_per_window`` launches across distinct buffer slots to avoid L2 reuse).
      - Performs one shared GPU thermal pre-heat (``preheat_s``) before timed windows.
      - Runs ``n_pairs`` interleaved ``(A, B)`` pairs (default 3 -> 6 windows), timing each
        window with ``cuEventRecord`` / ``cuEventElapsedTime``.
      - Runs ``ops.checksum_stats`` in-loop after every window on every touched output slot;
        immediately flags ``output_check_ok=False`` and aborts on expected-stats mismatch,
        unexpected NaN/Inf, or cross-window drift.
    """
    if n_slots < 2:
        raise ValueError(f"n_slots must be >= 2 for L2 slot rotation, got {n_slots}")
    if n_pairs < 1:
        raise ValueError(f"n_pairs must be >= 1, got {n_pairs}")
    if replays_per_window < 1:
        raise ValueError(f"replays_per_window must be >= 1, got {replays_per_window}")
    if out_ptrs_a is not None and len(out_ptrs_a) < n_slots:
        raise ValueError(f"out_ptrs_a has {len(out_ptrs_a)} entries, need >= n_slots={n_slots}")
    if out_ptrs_b is not None and len(out_ptrs_b) < n_slots:
        raise ValueError(f"out_ptrs_b has {len(out_ptrs_b)} entries, need >= n_slots={n_slots}")
    if expected_stats_a is not None and (out_ptrs_a is None or out_bytes <= 0):
        raise ValueError("expected_stats_a requires out_ptrs_a and out_bytes > 0")
    if expected_stats_b is not None and (out_ptrs_b is None or out_bytes <= 0):
        raise ValueError("expected_stats_b requires out_ptrs_b and out_bytes > 0")

    drv = ops.drv
    cu = drv.cu
    _configure_graph_driver_api(cu)

    stream = ctypes.c_void_p()
    ev_start = ctypes.c_void_p()
    ev_end = ctypes.c_void_p()
    graphs_a: list[tuple[ctypes.c_void_p, ctypes.c_void_p]] = []
    graphs_b: list[tuple[ctypes.c_void_p, ctypes.c_void_p]] = []

    try:
        drv._chk(cu.cuStreamCreate(ctypes.byref(stream), CU_STREAM_NON_BLOCKING), "cuStreamCreate")
        drv._chk(cu.cuEventCreate(ctypes.byref(ev_start), 0), "cuEventCreate(start)")
        drv._chk(cu.cuEventCreate(ctypes.byref(ev_end), 0), "cuEventCreate(end)")
        stream_int = int(stream.value or 0)

        # Warm up both launchables once outside capture so any lazy driver state is ready.
        launch_a(0, stream_int)
        launch_b(0, stream_int)
        drv._chk(cu.cuStreamSynchronize(stream), "cuStreamSynchronize(pre-capture)")

        # Capture rotating graphs for A and B.
        for s in range(n_slots):
            graphs_a.append(_capture_slot_graph(drv, stream, launch_a, s, n_slots, replays_per_window))
            graphs_b.append(_capture_slot_graph(drv, stream, launch_b, s, n_slots, replays_per_window))

        # Shared GPU thermal pre-heat (at least 1 replay of each graph).
        t_heat = time.perf_counter()
        heat_iters = 0
        while True:
            drv._chk(cu.cuGraphLaunch(graphs_a[heat_iters % n_slots][1], stream), "cuGraphLaunch(preheat A)")
            drv._chk(cu.cuGraphLaunch(graphs_b[heat_iters % n_slots][1], stream), "cuGraphLaunch(preheat B)")
            drv._chk(cu.cuStreamSynchronize(stream), "cuStreamSynchronize(preheat)")
            heat_iters += 1
            if preheat_s <= 0.0 or (time.perf_counter() - t_heat) >= preheat_s:
                break

        windows_a: list[float] = []
        windows_b: list[float] = []
        stats_a: list[tuple[int, int, int, int] | None] = []
        stats_b: list[tuple[int, int, int, int] | None] = []
        first_stats_a: tuple[int, int, int, int] | None = None
        first_stats_b: tuple[int, int, int, int] | None = None
        output_check_ok = True
        error_msg = ""

        def _time_and_check(
            variant: str,
            pair_idx: int,
            slot: int,
            gexec: ctypes.c_void_p,
            out_ptrs: Sequence[int] | None,
            expected: tuple[int, int, int, int] | None,
            first_seen: tuple[int, int, int, int] | None,
        ) -> tuple[float, tuple[int, int, int, int] | None, tuple[int, int, int, int] | None, bool, str]:
            drv._chk(cu.cuEventRecord(ev_start, stream), f"cuEventRecord(start {variant})")
            drv._chk(cu.cuGraphLaunch(gexec, stream), f"cuGraphLaunch({variant})")
            drv._chk(cu.cuEventRecord(ev_end, stream), f"cuEventRecord(end {variant})")
            drv._chk(cu.cuEventSynchronize(ev_end), f"cuEventSynchronize({variant})")
            elapsed_ms = ctypes.c_float(0.0)
            drv._chk(cu.cuEventElapsedTime(ctypes.byref(elapsed_ms), ev_start, ev_end), "cuEventElapsedTime")
            per_launch_ms = float(elapsed_ms.value) / float(replays_per_window)

            last_slot = (slot + replays_per_window - 1) % n_slots
            if post_window_hook is not None:
                post_window_hook(variant, pair_idx, last_slot, stream_int)

            if out_ptrs is None or out_bytes <= 0:
                return per_launch_ms, None, first_seen, True, ""

            touched_slots = []
            seen_set: set[int] = set()
            for r in range(min(replays_per_window, n_slots)):
                ts = (slot + r) % n_slots
                if ts not in seen_set:
                    seen_set.add(ts)
                    touched_slots.append(ts)

            recorded_st: tuple[int, int, int, int] | None = None
            for ts in touched_slots:
                st = ops.checksum_stats(out_ptrs[ts], out_bytes, checksum_dtype, stream=stream_int)
                if ts == last_slot or recorded_st is None:
                    recorded_st = st
                if expected is not None and st != expected:
                    return (
                        per_launch_ms,
                        st,
                        first_seen,
                        False,
                        f"variant {variant} window {pair_idx} slot {ts}: checksum mismatch got {st}, expected {expected}",
                    )
                if not allow_nonfinite and (st[2] != 0 or st[3] != 0):
                    return (
                        per_launch_ms,
                        st,
                        first_seen,
                        False,
                        f"variant {variant} window {pair_idx} slot {ts}: non-finite output detected (nan={st[2]}, inf={st[3]})",
                    )
                if first_seen is None:
                    first_seen = st
                elif st != first_seen:
                    return (
                        per_launch_ms,
                        st,
                        first_seen,
                        False,
                        f"variant {variant} window {pair_idx} slot {ts}: output drift got {st}, first window was {first_seen}",
                    )
            return per_launch_ms, recorded_st, first_seen, True, ""

        for pair_idx in range(n_pairs):
            slot = pair_idx % n_slots

            ms_a, st_a, first_stats_a, ok_a, err_a = _time_and_check(
                "A", pair_idx, slot, graphs_a[slot][1], out_ptrs_a, expected_stats_a, first_stats_a
            )
            windows_a.append(ms_a)
            stats_a.append(st_a)
            if not ok_a:
                output_check_ok = False
                error_msg = err_a
                break

            ms_b, st_b, first_stats_b, ok_b, err_b = _time_and_check(
                "B", pair_idx, slot, graphs_b[slot][1], out_ptrs_b, expected_stats_b, first_stats_b
            )
            windows_b.append(ms_b)
            stats_b.append(st_b)
            if not ok_b:
                output_check_ok = False
                error_msg = err_b
                break

        med_a = float(statistics.median(windows_a)) if windows_a else 0.0
        med_b = float(statistics.median(windows_b)) if windows_b else 0.0
        spread_a = ((max(windows_a) - min(windows_a)) / med_a * 100.0) if (windows_a and med_a > 0.0) else 0.0
        spread_b = ((max(windows_b) - min(windows_b)) / med_b * 100.0) if (windows_b and med_b > 0.0) else 0.0
        speedup = (med_a / med_b) if (med_a > 0.0 and med_b > 0.0) else 0.0
        settled = bool(
            output_check_ok
            and speedup > 0.0
            and abs(speedup - 1.0) > max(spread_a, spread_b) / 100.0
        )

        return GraphBenchResult(
            median_ms_a=med_a,
            median_ms_b=med_b,
            spread_pct_a=spread_a,
            spread_pct_b=spread_b,
            speedup_b_over_a=speedup,
            settled=settled,
            output_check_ok=output_check_ok,
            windows_a_ms=tuple(windows_a),
            windows_b_ms=tuple(windows_b),
            window_stats_a=tuple(stats_a),
            window_stats_b=tuple(stats_b),
            error=error_msg,
            replays_per_window=replays_per_window,
            n_pairs=n_pairs,
            n_slots=n_slots,
        )
    finally:
        for g, ge in graphs_a:
            if ge.value:
                cu.cuGraphExecDestroy(ge)
            if g.value:
                cu.cuGraphDestroy(g)
        for g, ge in graphs_b:
            if ge.value:
                cu.cuGraphExecDestroy(ge)
            if g.value:
                cu.cuGraphDestroy(g)
        if ev_start.value:
            cu.cuEventDestroy_v2(ev_start)
        if ev_end.value:
            cu.cuEventDestroy_v2(ev_end)
        if stream.value:
            cu.cuStreamDestroy_v2(stream)


class AdaptiveWatchdogRunner:
    """Persistent GPU worker with adaptive per-kernel timeouts and instant SIGKILL recovery.

    Timeout policy:
      - Small smoke probes (``not task.is_timed and task.n_elems <= smoke_max_elems``):
        ``smoke_timeout_s`` (default ``2.5`` s).
      - Large shapes / timed runs: ``timed_timeout_s`` (default ``15.0`` s).
      - Explicit ``task.timeout_s`` always overrides the automatic selection.
    """

    def __init__(
        self,
        *,
        smoke_timeout_s: float = 2.5,
        timed_timeout_s: float = 15.0,
        smoke_max_elems: int = 1_000_000,
        init_timeout_s: float = 15.0,
        max_respawns: int = 5,
        env: dict[str, str] | None = None,
    ) -> None:
        self.smoke_timeout_s = float(smoke_timeout_s)
        self.timed_timeout_s = float(timed_timeout_s)
        self.smoke_max_elems = int(smoke_max_elems)
        self.init_timeout_s = float(init_timeout_s)
        self.max_respawns = int(max_respawns)

        run_env = dict(env) if env is not None else dict(os.environ)
        pkg_root = str(Path(__file__).resolve().parents[2])
        cur_pp = run_env.get("PYTHONPATH", "")
        if pkg_root not in cur_pp.split(os.pathsep):
            run_env["PYTHONPATH"] = f"{pkg_root}{os.pathsep}{cur_pp}" if cur_pp else pkg_root
        self._env = run_env

        self._proc: subprocess.Popen | None = None
        self._stderr_file = None
        self._worker_pid: int = 0
        self.respawns: int = 0
        self.last_kill_s: float = 0.0
        self.last_respawn_s: float = 0.0

    def select_timeout_s(self, task: WatchdogTask) -> float:
        if task.timeout_s is not None:
            return float(task.timeout_s)
        if task.is_timed or task.n_elems > self.smoke_max_elems:
            return self.timed_timeout_s
        return self.smoke_timeout_s

    def _close_stderr(self) -> str:
        tail = ""
        if self._stderr_file is not None:
            try:
                self._stderr_file.flush()
                self._stderr_file.seek(0)
                tail = self._stderr_file.read().strip()[-400:]
            except Exception:
                pass
            try:
                self._stderr_file.close()
            except Exception:
                pass
            self._stderr_file = None
        return tail

    def _spawn(self) -> None:
        self._close_stderr()
        self._stderr_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
        t0 = time.perf_counter()
        p = subprocess.Popen(
            [sys.executable, "-u", "-m", "sleek.remote.fast_bench", "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_file,
            text=True,
            env=self._env,
            start_new_session=True,
        )
        msg = _read_json_line(p, self.init_timeout_s)
        if msg is None or msg.get("event") != "ready":
            _kill_process_group(p, wait_s=5.0)
            tail = self._close_stderr()
            err = msg.get("error", "") if isinstance(msg, dict) else ""
            raise RuntimeError(
                f"AdaptiveWatchdogRunner worker failed to initialize within {self.init_timeout_s:.1f}s"
                + (f": {err}" if err else "")
                + (f" ({tail})" if tail else "")
            )
        self.last_respawn_s = time.perf_counter() - t0
        self._proc = p
        self._worker_pid = int(msg.get("pid", p.pid))

    def _kill_worker(self) -> None:
        if self._proc is not None:
            tk = time.perf_counter()
            _kill_process_group(self._proc, wait_s=5.0)
            self.last_kill_s = time.perf_counter() - tk
            self._proc = None
            self._worker_pid = 0
        self._close_stderr()

    def ensure_started(self) -> bool:
        """Ensure a live worker subprocess exists; returns ``True`` if a respawn occurred."""
        if self._proc is not None and self._proc.poll() is None:
            return False
        if self.respawns > self.max_respawns:
            return False
        had_prior = self.respawns > 0 or self._worker_pid != 0
        self._spawn()
        if had_prior:
            return True
        return False

    def run_task(self, task: WatchdogTask) -> WatchdogResult:
        timeout_s = self.select_timeout_s(task)
        respawned = False

        if self._proc is None or self._proc.poll() is not None:
            if self.respawns >= self.max_respawns:
                return WatchdogResult(
                    name=task.name,
                    status="respawn_exhausted",
                    elapsed_s=0.0,
                    timeout_used_s=timeout_s,
                    error=f"worker respawn cap ({self.max_respawns}) exhausted",
                )
            if self.respawns > 0:
                respawned = True
            self._spawn()

        assert self._proc is not None and self._proc.stdin is not None
        pid = self._worker_pid
        payload = {"cmd": "run", "task": asdict(task)}

        t0 = time.perf_counter()
        timed_out = False
        try:
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()
        except BrokenPipeError:
            msg = None
        else:
            timed_out, msg = _read_json_line_ex(self._proc, timeout_s)

        if msg is None:
            if not timed_out:
                try:
                    self._proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
            rc = self._proc.poll()
            tk = time.perf_counter()
            _kill_process_group(self._proc, wait_s=5.0)
            self.last_kill_s = time.perf_counter() - tk
            self._proc = None
            self._worker_pid = 0
            tail = self._close_stderr()
            self.respawns += 1
            elapsed = time.perf_counter() - t0
            if timed_out:
                return WatchdogResult(
                    name=task.name,
                    status="timeout",
                    elapsed_s=elapsed,
                    timeout_used_s=timeout_s,
                    error=f"adaptive watchdog SIGKILLed hung worker after {timeout_s:.2f}s"
                    + (f": {tail}" if tail else ""),
                    worker_pid=pid,
                    respawned_before=respawned,
                )
            return WatchdogResult(
                name=task.name,
                status="crash",
                elapsed_s=elapsed,
                timeout_used_s=timeout_s,
                error=f"worker crashed with rc={rc}" + (f": {tail}" if tail else ""),
                worker_pid=pid,
                respawned_before=respawned,
            )

        elapsed = time.perf_counter() - t0
        status = str(msg.get("status", "error"))
        err = str(msg.get("error", ""))
        raw_stats = msg.get("stats")
        stats = tuple(int(x) for x in raw_stats) if raw_stats is not None else None

        # Sticky CUDA error protection: recycle worker before next task
        if status == "error" and _is_cuda_error_text(err):
            self._kill_worker()
            self.respawns += 1

        return WatchdogResult(
            name=task.name,
            status=status,
            elapsed_s=elapsed,
            timeout_used_s=timeout_s,
            stats=stats,
            error=err,
            worker_pid=pid,
            respawned_before=respawned,
        )

    def run_batch(self, tasks: Sequence[WatchdogTask]) -> list[WatchdogResult]:
        # Pre-start the worker once so the first task does not include cold init latency.
        if self._proc is None or self._proc.poll() is not None:
            self._spawn()
        return [self.run_task(t) for t in tasks]

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None and self._proc.stdin is not None:
            try:
                self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=3.0)
            except Exception:
                _kill_process_group(self._proc, wait_s=5.0)
        elif self._proc is not None:
            _kill_process_group(self._proc, wait_s=5.0)
        self._proc = None
        self._worker_pid = 0
        self._close_stderr()

    def __enter__(self) -> "AdaptiveWatchdogRunner":
        if self._proc is None or self._proc.poll() is not None:
            self._spawn()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _worker_run_one(drv: _CudaDriver, ops: FastGpuOps, stream: ctypes.c_void_p, task: dict[str, Any]) -> dict[str, Any]:
    cu = drv.cu
    stream_int = int(stream.value or 0)
    mod = ctypes.c_void_p()
    d_out = 0
    try:
        ptx_src = str(task["ptx"]).encode("ascii") + b"\x00"
        drv._chk(cu.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(ptx_src)), "cuModuleLoadData(task)")
        fn = ctypes.c_void_p()
        entry = str(task["entry"]).encode("ascii")
        drv._chk(cu.cuModuleGetFunction(ctypes.byref(fn), mod, entry), f"cuModuleGetFunction({task['entry']})")

        out_bytes = int(task.get("out_bytes", 0))
        if out_bytes > 0:
            d_out = drv.malloc(out_bytes)
            fill_seed = task.get("fill_seed")
            if fill_seed is not None:
                if out_bytes % 4 != 0:
                    raise ValueError(f"fill_seed requires out_bytes divisible by 4, got {out_bytes}")
                ops.fill_u32(d_out, out_bytes // 4, int(fill_seed), int(task.get("fill_mode", 0)), stream=stream_int)
            else:
                drv._chk(cu.cuMemsetD8Async(ctypes.c_uint64(d_out), 0, out_bytes, stream), "cuMemsetD8Async(out)")

        c_args: list[Any] = []
        if out_bytes > 0 and bool(task.get("pass_out_ptr", True)):
            c_args.append(ctypes.c_uint64(d_out))
        for kind, val in task.get("scalar_args", ()):
            c_args.append(_make_scalar_ctype(str(kind), val))

        if c_args:
            params = (ctypes.c_void_p * len(c_args))(*(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in c_args))
        else:
            params = None

        gx, gy, gz = (int(x) for x in task.get("grid", (1, 1, 1)))
        bx, by, bz = (int(x) for x in task.get("block", (256, 1, 1)))
        smem = int(task.get("smem_bytes", 0))

        drv._chk(
            cu.cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, smem, stream, params, None),
            f"cuLaunchKernel({task['entry']})",
        )
        drv._chk(cu.cuStreamSynchronize(stream), f"cuStreamSynchronize({task['entry']})")

        stats = None
        chk_dt = task.get("checksum_dtype")
        if chk_dt is not None and out_bytes > 0:
            stats = ops.checksum_stats(d_out, out_bytes, int(chk_dt), stream=stream_int)

        expected = task.get("expected_stats")
        if expected is not None:
            exp_t = tuple(int(x) for x in expected)
            if stats != exp_t:
                return {
                    "event": "done",
                    "status": "mismatch",
                    "stats": list(stats) if stats is not None else None,
                    "error": f"checksum mismatch: got {stats}, expected {exp_t}",
                }

        return {
            "event": "done",
            "status": "ok",
            "stats": list(stats) if stats is not None else None,
            "error": "",
        }
    except Exception as exc:
        return {
            "event": "done",
            "status": "error",
            "stats": None,
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        if d_out:
            try:
                drv.free(d_out)
            except Exception:
                pass
        if mod.value:
            try:
                cu.cuModuleUnload(mod)
            except Exception:
                pass


def _worker_main() -> int:
    try:
        drv = _CudaDriver()
        ops = FastGpuOps(drv)
        _configure_graph_driver_api(drv.cu)
        stream = ctypes.c_void_p()
        drv._chk(drv.cu.cuStreamCreate(ctypes.byref(stream), CU_STREAM_NON_BLOCKING), "cuStreamCreate(worker)")
    except Exception as exc:
        sys.stdout.write(json.dumps({"event": "init_error", "error": f"{type(exc).__name__}: {exc}"}) + "\n")
        sys.stdout.flush()
        return 1

    sys.stdout.write(json.dumps({"event": "ready", "pid": os.getpid()}) + "\n")
    sys.stdout.flush()

    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "quit":
                break
            if cmd == "run":
                reply = _worker_run_one(drv, ops, stream, req["task"])
                sys.stdout.write(json.dumps(reply) + "\n")
                sys.stdout.flush()
    finally:
        if stream.value:
            try:
                drv.cu.cuStreamDestroy_v2(stream)
            except Exception:
                pass
        ops.close()
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--worker":
        raise SystemExit(_worker_main())
    raise SystemExit("usage: python -m sleek.remote.fast_bench --worker")
