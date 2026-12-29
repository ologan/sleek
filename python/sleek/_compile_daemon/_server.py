# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unix-socket compile daemon ``sleekd`` sharing warm workers across processes and pytest-xdist."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import signal
import socket
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import _cpu_budget
from .._cas import load_build_times, record_build_time
from ..dsl._core.paths import sleek_home

_OFFLINE_TRUTHY = frozenset({"1", "true", "yes", "on"})
_MAX_REQUEST_BYTES = 1024 * 1024
_CLIENT_TIMEOUT_S = 30.0
_MAX_CLIENT_CONNS = 64


def daemon_offline_guard(action: str = "sleekd") -> None:
    """Fail loud if ``SLEEK_AOT_OFFLINE=1`` or ``SLEEK_PRECOMPILED_ONLY=1`` is active."""
    if os.environ.get("SLEEK_AOT_OFFLINE", "").strip().lower() in _OFFLINE_TRUTHY:
        raise RuntimeError(f"SLEEK_AOT_OFFLINE=1: {action} is disabled in offline mode")
    if os.environ.get("SLEEK_PRECOMPILED_ONLY", "").strip().lower() in _OFFLINE_TRUTHY:
        raise RuntimeError(f"SLEEK_PRECOMPILED_ONLY=1: {action} is disabled in offline mode")


def default_socket_path() -> Path:
    """Default Unix domain socket path (``$SLEEK_DAEMON_SOCKET`` or ``<sleek_home()>/sleekd.sock``)."""
    env = os.environ.get("SLEEK_DAEMON_SOCKET", "").strip()
    if env:
        return Path(env).expanduser()
    return Path(sleek_home()) / "sleekd.sock"


@dataclass(frozen=True)
class DaemonConfig:
    """Configuration for :class:`CompileDaemon`."""

    socket_path: Path | None = None
    max_workers: int | None = None
    max_recent: int = 512
    watch_interval_s: float = 0.0
    cas_root: Path | None = None

    def effective_socket(self) -> Path:
        return Path(self.socket_path) if self.socket_path is not None else default_socket_path()

    def effective_max_workers(self) -> int:
        return _cpu_budget.max_workers(requested=self.max_workers)


def _spec_recent_key(spec: Mapping[str, Any]) -> str:
    payload = {
        "mod_name": spec.get("mod_name", ""),
        "qualname": spec.get("qualname", ""),
        "target": spec.get("target", ""),
        "name": spec.get("name", ""),
        "factory_kwargs": spec.get("factory_kwargs") or {},
        "arg_specs": spec.get("arg_specs"),
        "max_regs": spec.get("max_regs"),
        "min_blocks_per_mp": spec.get("min_blocks_per_mp"),
        "nofma": bool(spec.get("nofma", False)),
        "frontend_next": bool(spec.get("frontend_next", True)),
        "mod_file": str(spec["mod_file"]) if spec.get("mod_file") is not None else "",
        "dep_files": [str(p) for p in (spec.get("dep_files") or ())],
        "cache_dir": str(spec["cache_dir"]) if spec.get("cache_dir") is not None else "",
        "spill_free_fallback": spec.get("spill_free_fallback", False),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:24]


def _spec_duration_key(spec: Mapping[str, Any]) -> str:
    return f"{spec.get('mod_name', '')}:{spec.get('qualname', '')}@{spec.get('target', '')}"


def _default_compiler(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Compile one cute_factory spec via ``sleek._aot`` (imported lazily, never at module load)."""
    daemon_offline_guard("sleekd compile")
    from .._aot import compile_cute_factory_aot

    kw = {k: v for k, v in spec.items() if k != "_last_sig"}
    mod_name = kw.pop("mod_name")
    qualname = kw.pop("qualname")
    t0 = time.perf_counter()
    art = compile_cute_factory_aot(mod_name, qualname, **kw)
    dt = round(time.perf_counter() - t0, 4)
    return {
        "name": art.name,
        "target": art.target,
        "cache_key": art.cache_key,
        "cached": bool(art.cached),
        "stack_bytes": art.stack_bytes,
        "regs": art.regs,
        "so_path": str(art.so_path),
        "compile_s": dt,
    }


def _default_stale_check(spec: Mapping[str, Any]) -> bool:
    """Return True if ``spec`` is invalidated relative to its last-recorded source/dep digest."""
    from .._aot import _normalized_source_sha256, _resolve_ast_deps, _resolve_module_source_bytes

    mod_name = spec.get("mod_name")
    if not mod_name:
        return False
    raw, resolved = _resolve_module_source_bytes(str(mod_name), mod_file=spec.get("mod_file"))
    mod_sha = _normalized_source_sha256(raw, filename=resolved or str(mod_name))
    _, deps_sha = _resolve_ast_deps(resolved, dep_files=spec.get("dep_files"), root_bytes=raw)
    cur_sig = f"{mod_sha}:{deps_sha}"
    prev_sig = spec.get("_last_sig")
    if prev_sig is None:
        return False
    return cur_sig != prev_sig


def _current_spec_sig(spec: Mapping[str, Any]) -> str | None:
    try:
        from .._aot import _normalized_source_sha256, _resolve_ast_deps, _resolve_module_source_bytes

        mod_name = spec.get("mod_name")
        if not mod_name:
            return None
        raw, resolved = _resolve_module_source_bytes(str(mod_name), mod_file=spec.get("mod_file"))
        mod_sha = _normalized_source_sha256(raw, filename=resolved or str(mod_name))
        _, deps_sha = _resolve_ast_deps(resolved, dep_files=spec.get("dep_files"), root_bytes=raw)
        return f"{mod_sha}:{deps_sha}"
    except Exception:
        return None


class CompileDaemon:
    """Single machine-wide Unix-socket compile daemon enforcing global CPU limits & longest-first order."""

    def __init__(
        self,
        config: DaemonConfig | None = None,
        *,
        compile_fn: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None,
        stale_fn: Callable[[Mapping[str, Any]], bool] | None = None,
    ) -> None:
        self.config = config or DaemonConfig()
        self.socket_path = self.config.effective_socket()
        self._compile_fn = compile_fn or _default_compiler
        self._stale_fn = stale_fn or _default_stale_check
        self._lock = threading.Lock()
        self._recent: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._build_times: dict[str, float] = load_build_times(self.config.cas_root)
        self._compiled_count = 0
        self._failed_count = 0
        self._stopped = threading.Event()
        self._sock: socket.socket | None = None
        self._serve_thread: threading.Thread | None = None
        self._watch_thread: threading.Thread | None = None
        # Global machine-wide semaphore shared across ALL client connections.
        self._max_workers = self.config.effective_max_workers()
        self._sem = threading.Semaphore(self._max_workers)
        self._conn_sem = threading.Semaphore(_MAX_CLIENT_CONNS)
        self._active_workers = 0
        self._started_at = time.time()

    def _record_recent_unlocked(self, spec: Mapping[str, Any], *, sig: str | None = None) -> None:
        key = _spec_recent_key(spec)
        entry = dict(spec)
        if sig is not None:
            entry["_last_sig"] = sig
        elif "_last_sig" not in entry and self._compile_fn is _default_compiler:
            cur = _current_spec_sig(spec)
            if cur is not None:
                entry["_last_sig"] = cur
        self._recent[key] = entry
        self._recent.move_to_end(key)
        while len(self._recent) > max(1, int(self.config.max_recent)):
            self._recent.popitem(last=False)

    def _run_batch(self, specs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        daemon_offline_guard("sleekd batch compile")
        if not specs:
            return []
        # Longest-first scheduling using persisted EMA build times (unknown specs run first).
        indexed: list[tuple[float, int, Mapping[str, Any]]] = []
        with self._lock:
            for idx, sp in enumerate(specs):
                est = self._build_times.get(_spec_duration_key(sp), 1e9)
                indexed.append((-est, idx, sp))
        indexed.sort(key=lambda item: (item[0], item[1]))

        eff_cap = min(self._max_workers, _cpu_budget.effective_cpu_limit(default=self._max_workers), len(specs))
        eff_cap = max(1, eff_cap)

        def _exec_one(item: tuple[float, int, Mapping[str, Any]]) -> tuple[int, dict[str, Any]]:
            _neg, orig_idx, sp = item
            self._sem.acquire()
            with self._lock:
                self._active_workers += 1
            t0 = time.perf_counter()
            try:
                res = dict(self._compile_fn(sp))
                dt = float(res.get("compile_s", time.perf_counter() - t0))
                dkey = _spec_duration_key(sp)
                if not res.get("cached", False) and dt > 0.0:
                    record_build_time(dkey, dt, self.config.cas_root)
                with self._lock:
                    self._compiled_count += 1
                    if not res.get("cached", False) and dt > 0.0:
                        prev = self._build_times.get(dkey)
                        self._build_times[dkey] = round(dt if prev is None else (0.6 * dt + 0.4 * prev), 4)
                    self._record_recent_unlocked(sp)
                res.setdefault("ok", True)
                return orig_idx, res
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._failed_count += 1
                return orig_idx, {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            finally:
                with self._lock:
                    self._active_workers -= 1
                self._sem.release()

        results: list[dict[str, Any]] = [{} for _ in specs]
        if eff_cap <= 1 or len(indexed) <= 1:
            for item in indexed:
                oi, r = _exec_one(item)
                results[oi] = r
        else:
            with ThreadPoolExecutor(max_workers=eff_cap) as pool:
                for oi, r in pool.map(_exec_one, indexed):
                    results[oi] = r
        return results

    def _rebuild_stale(self) -> dict[str, Any]:
        daemon_offline_guard("sleekd rebuild_stale")
        with self._lock:
            snapshot = list(self._recent.values())
        stale: list[dict[str, Any]] = []
        for sp in snapshot:
            try:
                if self._stale_fn(sp):
                    clean = {k: v for k, v in sp.items() if k != "_last_sig"}
                    stale.append(clean)
            except Exception:
                continue
        if not stale:
            return {"ok": True, "checked": len(snapshot), "rebuilt": 0, "results": []}
        res = self._run_batch(stale)
        return {"ok": all(r.get("ok", False) for r in res), "checked": len(snapshot), "rebuilt": len(res), "results": res}

    def handle_request(self, req: Mapping[str, Any]) -> dict[str, Any]:
        cmd = str(req.get("cmd", "")).strip()
        if cmd == "ping":
            return {"ok": True, "pid": os.getpid(), "socket": str(self.socket_path)}
        if cmd == "status":
            with self._lock:
                return {
                    "ok": True,
                    "pid": os.getpid(),
                    "socket": str(self.socket_path),
                    "uptime_s": round(time.time() - self._started_at, 2),
                    "max_workers": self._max_workers,
                    "effective_cpu_limit": _cpu_budget.effective_cpu_limit(default=self._max_workers),
                    "active_workers": self._active_workers,
                    "recent_specs": len(self._recent),
                    "compiled_count": self._compiled_count,
                    "failed_count": self._failed_count,
                }
        if cmd == "record_recent":
            spec = req.get("spec")
            if not isinstance(spec, Mapping):
                return {"ok": False, "error": "record_recent requires mapping 'spec'"}
            with self._lock:
                self._record_recent_unlocked(spec)
            return {"ok": True}
        if cmd == "compile":
            spec = req.get("spec")
            if not isinstance(spec, Mapping):
                return {"ok": False, "error": "compile requires mapping 'spec'"}
            res = self._run_batch([spec])[0]
            return res
        if cmd == "compile_batch":
            specs = req.get("specs")
            if not isinstance(specs, list):
                return {"ok": False, "error": "compile_batch requires list 'specs'"}
            res = self._run_batch(specs)
            return {"ok": all(r.get("ok", False) for r in res), "results": res}
        if cmd == "rebuild_stale":
            return self._rebuild_stale()
        if cmd == "shutdown":
            self._stopped.set()
            return {"ok": True, "stopping": True}
        return {"ok": False, "error": f"unknown command: {cmd!r}"}

    def _serve_client(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(_CLIENT_TIMEOUT_S)
            with conn.makefile("rwb") as fh:
                line = fh.readline(_MAX_REQUEST_BYTES + 1)
                if not line:
                    return
                if len(line) > _MAX_REQUEST_BYTES:
                    raise ValueError(f"sleekd request exceeds {_MAX_REQUEST_BYTES} bytes")
                req = json.loads(line.decode("utf-8"))
                resp = self.handle_request(req)
                fh.write((json.dumps(resp) + "\n").encode("utf-8"))
                fh.flush()
        except Exception as exc:  # noqa: BLE001
            with contextlib.suppress(OSError):
                conn.sendall((json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}) + "\n").encode("utf-8"))
        finally:
            with contextlib.suppress(OSError):
                conn.close()
            self._conn_sem.release()

    def _watch_loop(self) -> None:
        interval = max(0.2, float(self.config.watch_interval_s))
        while not self._stopped.wait(timeout=interval):
            with contextlib.suppress(Exception):
                self._rebuild_stale()

    def start(self) -> None:
        """Bind the Unix domain socket (0600 permissions) and begin accepting connections."""
        daemon_offline_guard("sleekd start")
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        if self.socket_path.exists():
            if is_running(self.socket_path):
                raise RuntimeError(f"sleekd already running at {self.socket_path}")
            self.socket_path.unlink(missing_ok=True)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old_umask = os.umask(0o077)
        try:
            sock.bind(str(self.socket_path))
        finally:
            os.umask(old_umask)
        os.chmod(self.socket_path, 0o600)
        sock.listen(64)
        sock.settimeout(0.25)
        self._sock = sock

        def _accept_loop() -> None:
            while not self._stopped.is_set():
                try:
                    conn, _ = sock.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                if not self._conn_sem.acquire(blocking=False):
                    with contextlib.suppress(OSError):
                        conn.sendall(
                            (json.dumps({"ok": False, "error": "sleekd busy: too many concurrent connections"}) + "\n").encode(
                                "utf-8"
                            )
                        )
                    with contextlib.suppress(OSError):
                        conn.close()
                    continue
                t = threading.Thread(target=self._serve_client, args=(conn,), daemon=True)
                try:
                    t.start()
                except BaseException:
                    self._conn_sem.release()
                    with contextlib.suppress(OSError):
                        conn.close()
                    raise

        self._serve_thread = threading.Thread(target=_accept_loop, daemon=True)
        self._serve_thread.start()
        if self.config.watch_interval_s > 0.0:
            self._watch_thread = threading.Thread(target=self._watch_loop, daemon=True)
            self._watch_thread.start()

    def stop(self) -> None:
        """Stop serving and clean up socket file + worker pool."""
        self._stopped.set()
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.close()
            self._sock = None
        if self._serve_thread is not None:
            self._serve_thread.join(timeout=2.0)
            self._serve_thread = None
        if self._watch_thread is not None:
            self._watch_thread.join(timeout=2.0)
            self._watch_thread = None
        with contextlib.suppress(OSError):
            self.socket_path.unlink(missing_ok=True)

    def serve_forever(self) -> None:
        """Run daemon loop until SIGINT/SIGTERM or RPC ``shutdown``."""
        self.start()
        prev_int = signal.getsignal(signal.SIGINT)
        prev_term = signal.getsignal(signal.SIGTERM)

        def _handle(_sig: int, _frame: Any) -> None:
            self._stopped.set()

        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, _handle)
            signal.signal(signal.SIGTERM, _handle)
        try:
            while not self._stopped.wait(timeout=0.25):
                pass
        finally:
            if threading.current_thread() is threading.main_thread():
                signal.signal(signal.SIGINT, prev_int)
                signal.signal(signal.SIGTERM, prev_term)
            self.stop()


def send_request(
    payload: Mapping[str, Any],
    *,
    socket_path: str | Path | None = None,
    timeout_s: float = 300.0,
    allow_offline: bool = False,
) -> dict[str, Any]:
    """Send one JSON-lines RPC request to ``sleekd`` (strictly refuses offline compile calls)."""
    cmd = str(payload.get("cmd", ""))
    if (not allow_offline) and cmd in ("compile", "compile_batch", "rebuild_stale"):
        daemon_offline_guard(f"sleekd {cmd}")
    sp = Path(socket_path) if socket_path is not None else default_socket_path()
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(float(timeout_s))
    try:
        sock.connect(str(sp))
        sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        _MAX_RESPONSE_BYTES = 16 * 1024 * 1024
        chunks: list[bytes] = []
        total = 0
        while True:
            buf = sock.recv(65536)
            if not buf:
                break
            total += len(buf)
            if total > _MAX_RESPONSE_BYTES:
                raise RuntimeError(f"sleekd response exceeds {_MAX_RESPONSE_BYTES} bytes")
            chunks.append(buf)
            if b"\n" in buf:
                break
        lines = b"".join(chunks).splitlines()
        if not lines:
            raise RuntimeError("sleekd closed connection without response")
        return dict(json.loads(lines[0].decode("utf-8")))
    finally:
        with contextlib.suppress(OSError):
            sock.close()


def is_running(socket_path: str | Path | None = None) -> bool:
    sp = Path(socket_path) if socket_path is not None else default_socket_path()
    if not sp.exists():
        return False
    try:
        resp = send_request({"cmd": "ping"}, socket_path=sp, timeout_s=1.0, allow_offline=True)
        return bool(resp.get("ok"))
    except OSError:
        return False


def ping(socket_path: str | Path | None = None) -> dict[str, Any]:
    return send_request({"cmd": "ping"}, socket_path=socket_path, timeout_s=2.0, allow_offline=True)


def status(socket_path: str | Path | None = None) -> dict[str, Any]:
    return send_request({"cmd": "status"}, socket_path=socket_path, timeout_s=2.0, allow_offline=True)


def record_recent(spec: Mapping[str, Any], *, socket_path: str | Path | None = None) -> dict[str, Any]:
    return send_request({"cmd": "record_recent", "spec": dict(spec)}, socket_path=socket_path, timeout_s=2.0)


def submit_batch(
    specs: Sequence[Mapping[str, Any]],
    *,
    socket_path: str | Path | None = None,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    daemon_offline_guard("sleekd submit_batch")
    return send_request(
        {"cmd": "compile_batch", "specs": [dict(s) for s in specs]},
        socket_path=socket_path,
        timeout_s=timeout_s,
    )


def rebuild_stale(*, socket_path: str | Path | None = None, timeout_s: float = 600.0) -> dict[str, Any]:
    daemon_offline_guard("sleekd rebuild_stale")
    return send_request({"cmd": "rebuild_stale"}, socket_path=socket_path, timeout_s=timeout_s)


def shutdown_daemon(*, socket_path: str | Path | None = None) -> dict[str, Any]:
    return send_request({"cmd": "shutdown"}, socket_path=socket_path, timeout_s=5.0, allow_offline=True)
