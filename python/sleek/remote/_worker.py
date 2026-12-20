# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Standalone external-watchdog worker process manager for ``sleek.remote.runner``.

Pure Python stdlib (zero ``sleek`` / ``torch`` / ``cutlass`` imports) so it ships cleanly beside
``runner.py`` inside bare Modal B200/B300 containers.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import select
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import asdict, replace as _dc_replace
from pathlib import Path
from typing import Any

if __package__:
    from ._cuda_driver import HardwareInfo, KernelVerdict, Verdict, _CudaDriver
else:
    _dir = str(Path(__file__).resolve().parent)
    if _dir not in sys.path:
        sys.path.insert(0, _dir)
    from _cuda_driver import HardwareInfo, KernelVerdict, Verdict, _CudaDriver  # type: ignore[no-redef]


def _read_json_line_ex(proc: subprocess.Popen, timeout_s: float) -> tuple[bool, dict[str, Any] | None]:
    """Read one JSON line from ``proc.stdout`` within ``timeout_s`` seconds.

    Returns ``(timed_out, parsed_dict_or_None)``. On clean EOF, returns ``(False, None)``
    so callers never confuse an immediate worker crash with a timeout.
    """
    if proc.stdout is None:
        return False, None
    fd = proc.stdout.fileno()
    r, _, _ = select.select([fd], [], [], timeout_s)
    if not r:
        return True, None
    line = proc.stdout.readline()
    if not line:
        return False, None
    return False, json.loads(line)


def _read_json_line(proc: subprocess.Popen, timeout_s: float) -> dict[str, Any] | None:
    """Read one JSON line from ``proc.stdout`` within ``timeout_s`` seconds; returns ``None`` on timeout/EOF."""
    _, msg = _read_json_line_ex(proc, timeout_s)
    return msg


def _kill_process_group(p: subprocess.Popen | None, wait_s: float = 15.0) -> None:
    """Kill a child worker and its entire process group from outside (SIGKILL), even if blocked in CUDA."""
    if p is None:
        return
    if p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                p.kill()
            except OSError:
                pass
        try:
            p.wait(timeout=wait_s)
        except subprocess.TimeoutExpired:
            pass


class WatchedWorker:
    """Parent-managed external watchdog for GPU worker subprocesses.

    Unlike in-process ``signal.alarm()`` (whose Python handler cannot fire while blocked inside
    a CUDA driver call such as ``cuStreamSynchronize``), ``WatchedWorker`` runs the GPU kernel
    inside a child process in its own session (``start_new_session=True``), waits with
    ``select.select`` on the child's JSON stdout pipe, and sends ``SIGKILL`` to the child's
    process group from outside if ``timeout_s`` expires.
    """

    def __init__(
        self,
        cmd: list[str],
        *,
        env: dict[str, str] | None = None,
        init_timeout_s: float = 30.0,
        max_respawns: int = 3,
    ) -> None:
        self.cmd = list(cmd)
        self.env = dict(env) if env is not None else dict(os.environ)
        self.init_timeout_s = float(init_timeout_s)
        self.max_respawns = int(max_respawns)
        self.proc: subprocess.Popen | None = None
        self._stderr_file = None
        self.respawns = 0
        self.init_msg: dict[str, Any] | None = None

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

    def start(self) -> dict[str, Any]:
        self._close_stderr()
        self._stderr_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
        p = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_file,
            text=True,
            env=self.env,
            start_new_session=True,
        )
        msg = _read_json_line(p, self.init_timeout_s)
        if msg is None:
            _kill_process_group(p)
            tail = self._close_stderr()
            raise RuntimeError(
                f"watched worker failed to initialize within {self.init_timeout_s:.1f}s"
                + (f": {tail}" if tail else "")
            )
        self.proc = p
        self.init_msg = msg
        return msg

    def request(self, payload: dict[str, Any], *, timeout_s: float) -> tuple[str, dict[str, Any] | None, str]:
        """Send one JSON request and wait up to ``timeout_s`` seconds.

        Returns ``(state, msg, error_str)`` where ``state`` is ``"ok"``, ``"timeout"``,
        ``"crash"``, or ``"respawn_exhausted"``.
        """
        if self.proc is None or self.proc.poll() is not None:
            if self.respawns >= self.max_respawns:
                return "respawn_exhausted", None, f"worker respawn cap ({self.max_respawns}) exhausted"
            self.respawns += 1
            self.start()

        assert self.proc is not None and self.proc.stdin is not None
        timed_out = False
        try:
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
        except BrokenPipeError:
            msg = None
        else:
            timed_out, msg = _read_json_line_ex(self.proc, float(timeout_s))

        if msg is None:
            err_tail = ""
            if not timed_out:
                try:
                    self.proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
            rc = self.proc.poll()
            _kill_process_group(self.proc)
            self.proc = None
            err_tail = self._close_stderr()
            if timed_out:
                return "timeout", None, f"external watchdog SIGKILLed hung worker after {timeout_s:.1f}s" + (
                    f": {err_tail}" if err_tail else ""
                )
            return "crash", None, f"worker crashed with rc={rc}" + (f": {err_tail}" if err_tail else "")
        return "ok", msg, ""

    def reset(self) -> None:
        """Terminate current worker so the next request respawns a clean CUDA context."""
        _kill_process_group(self.proc)
        self.proc = None
        self._close_stderr()

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None and self.proc.stdin is not None:
            try:
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                _kill_process_group(self.proc)
        else:
            _kill_process_group(self.proc)
        self.proc = None
        self._close_stderr()


def run_worker_loop(
    work_dir: str,
    *,
    load_runtime_libs,
    kernel_targets_ok,
    execute_one_kernel,
    execute_interleaved_group,
) -> int:
    """Persistent GPU worker loop reading kernel indices on stdin and writing JSON-line verdicts on stdout."""
    work = Path(work_dir)
    meta = json.loads((work / "bundle.json").read_text())
    target = meta["target"]
    try:
        _rt = load_runtime_libs()
        drv = _CudaDriver()
        hw = drv.hardware_info()
    except Exception as exc:
        sys.stdout.write(json.dumps({"event": "init_error", "error": f"{type(exc).__name__}: {exc}"}) + "\n")
        sys.stdout.flush()
        return 1
    ok_cc = kernel_targets_ok(meta, (hw.cc_major, hw.cc_minor))
    sys.stdout.write(json.dumps({"event": "ready", "hardware": asdict(hw), "cc_ok": ok_cc}) + "\n")
    sys.stdout.flush()
    if not ok_cc:
        return 0
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req.get("cmd")
        if cmd == "quit":
            break
        if cmd == "interleaved_bench":
            idxs = [int(i) for i in req["indices"]]
            try:
                updated, dt_s = execute_interleaved_group(drv, hw, work, [(i, meta["kernels"][i]) for i in idxs])
                sys.stdout.write(json.dumps({"event": "interleaved", "results": {str(k): v for k, v in updated.items()}, "run_s": dt_s}) + "\n")
            except Exception as exc:
                sys.stdout.write(json.dumps({"event": "interleaved_error", "error": f"{type(exc).__name__}: {exc}"}) + "\n")
            sys.stdout.flush()
            continue
        idx = int(req["index"])
        skip_t = bool(req.get("skip_timing", False))
        kspec = meta["kernels"][idx]
        kv, tm = execute_one_kernel(drv, hw, work, kspec, bundle_target=target, skip_timing=skip_t)
        sys.stdout.write(json.dumps({"event": "verdict", "index": idx, "verdict": asdict(kv), "timings": tm}) + "\n")
        sys.stdout.flush()
    return 0


def run_bundle_watched_impl(
    bundle_bytes: bytes,
    *,
    runner_script: Path,
    is_cuda_error_msg,
    bundle_interleave_groups,
    timeout_s: float = 30.0,
    runtime_libs: list[str] | None = None,
    max_respawns: int = 3,
    on_verdict=None,
) -> Verdict:
    """Execute a bundle through a persistent GPU worker with per-kernel watchdog & sticky-CUDA-error respawn."""
    bid = hashlib.sha256(bundle_bytes).hexdigest()
    stages: dict[str, float] = {}
    t_u = time.perf_counter()
    work = Path(tempfile.mkdtemp(prefix="sleek-watch-"))
    proc: subprocess.Popen | None = None
    try:
        with tarfile.open(fileobj=io.BytesIO(bundle_bytes), mode="r:gz") as tf:
            tf.extractall(work, filter="data")
        meta = json.loads((work / "bundle.json").read_text())
        target = meta["target"]
        kernels = meta["kernels"]
        stages["unpack_s"] = round(time.perf_counter() - t_u, 4)

        env = dict(os.environ)
        if runtime_libs:
            env["SLEEK_REMOTE_RUNTIME_LIB"] = runtime_libs[0]

        hw: HardwareInfo | None = None
        respawns = 0

        def _spawn() -> tuple[subprocess.Popen, dict[str, Any]]:
            stderr_fh = open(work / f"worker_stderr_{respawns}.log", "w+", encoding="utf-8", errors="replace")
            p = subprocess.Popen(
                [sys.executable, "-u", str(runner_script), "--worker", str(work)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr_fh,
                text=True,
                env=env,
                start_new_session=True,
            )
            p._sleek_stderr_fh = stderr_fh  # type: ignore[attr-defined]
            msg = _read_json_line(p, max(15.0, float(timeout_s)))
            if msg is None:
                _kill_process_group(p)
                stderr_fh.close()
                raise RuntimeError("worker failed to initialize before timeout")
            return p, msg

        def _kill(p: subprocess.Popen | None) -> None:
            _kill_process_group(p)
            fh = getattr(p, "_sleek_stderr_fh", None) if p is not None else None
            if fh is not None:
                try:
                    fh.close()
                except Exception:
                    pass

        t_i = time.perf_counter()
        proc, init_msg = _spawn()
        stages["driver_init_s"] = round(time.perf_counter() - t_i, 4)
        if init_msg.get("event") == "init_error":
            _kill(proc)
            return Verdict(bid, target, "failed", None, stages, (), init_msg.get("error", "worker init error"))

        hw = HardwareInfo(**init_msg["hardware"])
        if not init_msg.get("cc_ok", False):
            _kill(proc)
            ks = tuple(
                KernelVerdict(
                    k["name"], "hardware_mismatch", k["plan_hash"], "", False, None, None, None, 0, 0, 0,
                    f"bundle targets {target} but host GPU is {hw.device_name} (CC {hw.cc_major}.{hw.cc_minor})",
                    deterministic=bool(k.get("deterministic", True)),
                )
                for k in kernels
            )
            return Verdict(bid, target, "hardware_mismatch", hw, stages, ks,
                           f"hardware mismatch: expected {target}, found {hw.sm_arch} ({hw.device_name})")

        has_inter = bool(meta.get("interleaved")) or any(k.get("interleave_group") for k in kernels)
        load_total = alloc_total = run_total = dig_total = 0.0
        verdicts: list[KernelVerdict] = []
        kfields = set(KernelVerdict.__dataclass_fields__)

        for idx, kspec in enumerate(kernels):
            if proc is None or proc.poll() is not None:
                if respawns >= max_respawns:
                    kv = KernelVerdict(
                        kspec["name"], "error", kspec["plan_hash"], "", False, None, None, None, 0, 0, 0,
                        f"worker respawn cap ({max_respawns}) exhausted",
                        deterministic=bool(kspec.get("deterministic", True)),
                    )
                    verdicts.append(kv)
                    if on_verdict:
                        on_verdict(kv)
                    continue
                respawns += 1
                proc, _ = _spawn()

            k_timeout = float(kspec["watchdog_s"]) if kspec.get("watchdog_s") is not None else float(timeout_s)
            skip_t = has_inter and bool(kspec.get("interleave_group") or meta.get("interleaved"))
            assert proc.stdin is not None
            timed_out = False
            try:
                proc.stdin.write(json.dumps({"cmd": "run", "index": idx, "skip_timing": skip_t}) + "\n")
                proc.stdin.flush()
            except BrokenPipeError:
                msg = None
            else:
                timed_out, msg = _read_json_line_ex(proc, k_timeout)

            if msg is None:
                if not timed_out:
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        pass
                rc = proc.poll()
                _kill(proc)
                proc = None
                if timed_out:
                    kv = KernelVerdict(
                        kspec["name"], "timeout", kspec["plan_hash"], "", False, None, None, None, 0, 0, 0,
                        f"per-kernel watchdog SIGKILLed hung worker after {k_timeout:.1f}s",
                        deterministic=bool(kspec.get("deterministic", True)),
                    )
                else:
                    kv = KernelVerdict(
                        kspec["name"], "error", kspec["plan_hash"], "", False, None, None, None, 0, 0, 0,
                        f"worker crashed with rc={rc}",
                        deterministic=bool(kspec.get("deterministic", True)),
                    )
                verdicts.append(kv)
                if on_verdict:
                    on_verdict(kv)
                continue

            kd = msg["verdict"]
            kv = KernelVerdict(**{k: v for k, v in kd.items() if k in kfields})
            tm = msg.get("timings") or {}
            load_total += float(tm.get("load_s", 0.0))
            alloc_total += float(tm.get("alloc_s", 0.0))
            run_total += float(tm.get("run_s", 0.0))
            dig_total += float(tm.get("digest_s", 0.0))
            verdicts.append(kv)
            if on_verdict and not skip_t:
                on_verdict(kv)

            if kv.status == "error" and is_cuda_error_msg(kv.error):
                _kill(proc)
                proc = None

        if has_inter:
            p2_spawned = False
            for _grp, idxs in bundle_interleave_groups(meta, verdicts).items():
                if proc is None or proc.poll() is not None:
                    if respawns < max_respawns or not p2_spawned:
                        if respawns < max_respawns:
                            respawns += 1
                        p2_spawned = True
                        proc, _ = _spawn()
                if proc is None or proc.stdin is None:
                    continue
                if len(idxs) >= 2:
                    grp_timeout = sum(
                        float(kernels[i]["watchdog_s"]) if kernels[i].get("watchdog_s") is not None else float(timeout_s)
                        for i in idxs
                    )
                    try:
                        proc.stdin.write(json.dumps({"cmd": "interleaved_bench", "indices": idxs}) + "\n")
                        proc.stdin.flush()
                        t_out, imsg = _read_json_line_ex(proc, grp_timeout)
                    except BrokenPipeError:
                        t_out, imsg = False, None
                    if imsg is not None and imsg.get("event") == "interleaved":
                        run_total += float(imsg.get("run_s", 0.0))
                        res_map = imsg.get("results") or {}
                        for i in idxs:
                            upd = res_map.get(str(i))
                            if upd:
                                verdicts[i] = _dc_replace(verdicts[i], **upd)
                            if on_verdict:
                                on_verdict(verdicts[i])
                    else:
                        if t_out or imsg is None:
                            _kill(proc)
                            proc = None
                        for i in idxs:
                            if proc is None or proc.poll() is not None:
                                if respawns >= max_respawns:
                                    break
                                respawns += 1
                                proc, _ = _spawn()
                            assert proc.stdin is not None
                            k_to = float(kernels[i]["watchdog_s"]) if kernels[i].get("watchdog_s") is not None else float(timeout_s)
                            proc.stdin.write(json.dumps({"cmd": "run", "index": i, "skip_timing": False}) + "\n")
                            proc.stdin.flush()
                            _, rmsg = _read_json_line_ex(proc, k_to)
                            if rmsg and rmsg.get("event") == "verdict":
                                verdicts[i] = KernelVerdict(**{k: v for k, v in rmsg["verdict"].items() if k in kfields})
                                run_total += float((rmsg.get("timings") or {}).get("run_s", 0.0))
                            if on_verdict:
                                on_verdict(verdicts[i])
                elif len(idxs) == 1:
                    i = idxs[0]
                    k_to = float(kernels[i]["watchdog_s"]) if kernels[i].get("watchdog_s") is not None else float(timeout_s)
                    proc.stdin.write(json.dumps({"cmd": "run", "index": i, "skip_timing": False}) + "\n")
                    proc.stdin.flush()
                    _, rmsg = _read_json_line_ex(proc, k_to)
                    if rmsg and rmsg.get("event") == "verdict":
                        verdicts[i] = KernelVerdict(**{k: v for k, v in rmsg["verdict"].items() if k in kfields})
                        run_total += float((rmsg.get("timings") or {}).get("run_s", 0.0))
                    if on_verdict:
                        on_verdict(verdicts[i])

        if proc is not None and proc.poll() is None and proc.stdin is not None:
            try:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=5)
            except Exception:
                _kill(proc)

        stages["load_s"] = round(load_total, 4)
        stages["alloc_s"] = round(alloc_total, 4)
        stages["run_s"] = round(run_total, 4)
        stages["digest_s"] = round(dig_total, 4)
        stages["worker_respawns"] = float(respawns)
        ref_k = str(meta.get("ref_kernel", "") or "")
        if ref_k:
            ref_us = next((v.median_us for v in verdicts if v.name == ref_k and v.median_us and v.median_us > 0), None)
            if ref_us is not None:
                verdicts = [
                    _dc_replace(v, ratio_to_ref=round(v.median_us / ref_us, 4)) if v.median_us is not None else v
                    for v in verdicts
                ]
        overall = "ok" if all(v.status == "ok" for v in verdicts) else (
            "timeout" if any(v.status == "timeout" for v in verdicts) and all(v.status in ("ok", "timeout") for v in verdicts) else "failed"
        )
        return Verdict(bid, target, overall, hw, stages, tuple(verdicts), ref_kernel=ref_k)
    finally:
        _kill(proc)
        shutil.rmtree(work, ignore_errors=True)
