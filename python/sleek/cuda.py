# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""`sleek.cuda`: streams, events, CUDA graphs, synchronisation, device and memory queries (one device, 0).

Spelled as `torch.cuda` where the meaning is the same. Differences: allocation during graph capture raises
`CaptureError` (torch would allocate from a private pool); memory statistics are Sleek's own live bytes and the
driver pool's reserved bytes (Sleek allocates stream-ordered from the device's default pool).
"""
import contextlib
import ctypes
import functools
import itertools
import math
import threading
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from . import _capture, _native
from ._cuda_locality import (
    GreenContext,
    LocalityTopology,
    MemoryPool,
    audit_locality,
    discover_sm_split,
    fork_join,
    locality_info,
    localized_mempool,
    partition_by_locality,
    split_sms,
)
from ._cuda_trace import ChromeTraceBuilder
from ._errors import CaptureError, LocalityMismatchError

__all__ = ["Stream", "Event", "CUDAGraph", "GraphRegion", "TimingReport", "GraphBuilder", "BuiltGraph", "VmmArena",
           "GreenContext", "MemoryPool", "LocalityTopology", "LocalityMismatchError",
           "locality_info", "localized_mempool", "discover_sm_split", "split_sms", "partition_by_locality",
           "audit_locality", "fork_join",
           "graph", "graph_region", "current_graph_region", "time_graph", "nvtx_range", "stream",
           "current_stream", "current_stream_handle", "default_stream", "current_device", "set_device",
           "is_capturing", "synchronize", "is_available", "is_initialized", "driver_version",
           "graph_capabilities", "memcpy_batch", "get_device_capability", "get_device_properties",
           "mem_get_info", "memory_stats", "memory_allocated", "max_memory_allocated", "memory_reserved",
           "max_memory_reserved", "reset_peak_memory_stats", "empty_cache", "l2_persist_window",
           "set_persisting_l2_cache_size", "get_persisting_l2_cache_size", "reset_persisting_l2_cache_size",
           "device_graph_mem_trim", "max_active_clusters"]

_REGION_TLS = threading.local()
_CAPTURE_GEN = itertools.count(1)


@functools.cache
def _nvtx_backend():
    """Lazily detect an optional NVTX provider (Python ``nvtx`` package or ``libnvToolsExt.so.1``)."""
    try:
        import nvtx  # type: ignore[import-not-found]

        return ("py", nvtx.annotate)
    except (ImportError, OSError):
        pass
    for libname in ("libnvToolsExt.so.1", "libnvToolsExt.so"):
        try:
            lib = ctypes.CDLL(libname)
            push = lib.nvtxRangePushA
            push.argtypes = [ctypes.c_char_p]
            push.restype = ctypes.c_int
            pop = lib.nvtxRangePop
            pop.argtypes = []
            pop.restype = ctypes.c_int
            return ("c", (push, pop))
        except (OSError, AttributeError):
            continue
    return None


@contextlib.contextmanager
def nvtx_range(name: str):
    """Optional NVTX range marker (bridges to ``nvtx`` / ``libnvToolsExt`` when installed; no-op otherwise)."""
    backend = _nvtx_backend()
    if backend is None:
        yield
        return
    kind, impl = backend
    if kind == "py":
        with impl(str(name)):
            yield
        return
    push, pop = impl
    push(str(name).encode("utf-8"))
    try:
        yield
    finally:
        pop()


@dataclass(frozen=True)
class GraphRegion:
    """One named region recorded inside a captured ``CUDAGraph`` with exact CUDA node range & locality metadata."""

    name: str
    depth: int
    start_node: int
    end_node: int
    green_ctx_id: int | None = None
    sm_count: int | None = None
    locality_domain: int | None = None

    @property
    def node_count(self) -> int:
        return max(0, self.end_node - self.start_node)


def _active_graph():
    """Return the thread's currently capturing ``CUDAGraph``, or ``None``."""
    return getattr(_REGION_TLS, "active_graph", None)


def current_graph_region() -> str | None:
    """Return the active hierarchical ``sleek.cuda.graph_region`` path on this thread, or ``None``."""
    stack = getattr(_REGION_TLS, "region_stack", None)
    if not stack:
        return None
    return "/".join(stack)


@contextlib.contextmanager
def graph_region(name: str):
    """Annotate a named region for ``CUDAGraph.regions``, ``sleek.memory_plan``, and optional NVTX traces.

    Outside graph capture this makes zero CUDA driver calls, so it is safe on CPU-only machines and
    inside ``sleek.memory_plan.planning(...)``. Inside ``with sleek.cuda.graph(g):``, it records exact
    ``[start_node, end_node)`` CUDA graph node spans and active Green Context metadata into ``g.regions``.
    """
    label = str(name)
    stack = getattr(_REGION_TLS, "region_stack", None)
    if stack is None:
        stack = []
        _REGION_TLS.region_stack = stack
    depth = len(stack)
    stack.append(label)

    active_g = getattr(_REGION_TLS, "active_graph", None)
    slot: int | None = None
    start_n = 0
    gc_id: int | None = None
    sm_cnt: int | None = None
    loc_dom: int | None = None
    nvtx_label = label
    if active_g is not None and _capture.depth > 0:
        cur = _native.capturing_node_count()
        start_n = int(cur) if cur is not None else 0
        slot = len(active_g._regions)
        active_g._regions.append(None)
        cs = _native.current_stream()
        gc_id = cs.green_ctx_id
        sm_cnt = cs.sm_count
        loc_dom = cs.locality_domain
        if gc_id is not None:
            dom_tag = f",dom={loc_dom}" if loc_dom is not None else ""
            nvtx_label = f"{label} [gc={gc_id},{sm_cnt}SM{dom_tag}]"

    try:
        with nvtx_range(nvtx_label):
            yield
    finally:
        if active_g is not None and slot is not None:
            cur_end = _native.capturing_node_count() if _capture.depth > 0 else None
            end_n = int(cur_end) if cur_end is not None else start_n
            active_g._regions[slot] = GraphRegion(
                name=label,
                depth=depth,
                start_node=start_n,
                end_node=max(start_n, end_n),
                green_ctx_id=gc_id,
                sm_count=sm_cnt,
                locality_domain=loc_dom,
            )
        stack.pop()


class Stream:
    """A CUDA stream. `Stream()` creates a non-blocking stream; `Stream(handle=h)` wraps one Sleek does not own."""
    __slots__ = ("_s",)

    def __init__(self, device=None, priority=0, handle=None, _native_stream=None):
        if _native_stream is not None:
            self._s = _native_stream
        elif handle is not None:
            self._s = _native.Stream.external(int(handle))
        else:
            from . import memory_plan
            plan = memory_plan.active()
            self._s = _native.Stream(priority) if plan is None else plan._stream()   # planning: no CUDA

    @property
    def cuda_stream(self):
        """The CUstream handle as an integer (0: the legacy default stream), as torch's."""
        return self._s.handle

    @property
    def green_ctx_id(self) -> int | None:
        """Unique green-context ID if this stream is bound to a CUDA Green Context, else ``None``."""
        return getattr(self._s, "green_ctx_id", None)

    @property
    def sm_count(self) -> int | None:
        """SM count of this stream's Green Context, or ``None`` for regular primary-context streams."""
        return getattr(self._s, "sm_count", None)

    @property
    def locality_domain(self) -> int | None:
        """Locality domain ID of this stream's Green Context, if localized, else ``None``."""
        return getattr(self._s, "locality_domain", None)

    def wait_stream(self, other):
        self._s.wait_stream(other._s)

    def wait_event(self, event):
        event.wait(self)

    def synchronize(self):
        self._s.synchronize()

    def __eq__(self, other):
        return isinstance(other, Stream) and other._s.handle == self._s.handle

    def __hash__(self):
        return hash(self._s.handle)

    def __repr__(self):
        gc = self.green_ctx_id
        if gc is not None:
            return (
                f"sleek.cuda.Stream(handle={self._s.handle:#x}, green_ctx_id={gc}, "
                f"sm_count={self.sm_count}, locality_domain={self.locality_domain})"
            )
        return f"sleek.cuda.Stream(handle={self._s.handle:#x})"


def _raw_stream_handle(stream) -> int | None:
    """Extract an integer CUstream handle from a ``Stream``, ``int``, foreign stream, or ``None``."""
    if stream is None:
        return None
    if isinstance(stream, int) and not isinstance(stream, bool):
        return int(stream)
    cs = getattr(stream, "cuda_stream", None)
    if cs is not None:
        return int(cs)
    h = getattr(stream, "handle", None)
    if h is not None:
        return int(h)
    raise TypeError(f"Expected Stream, int, or None, got {type(stream).__name__}")


def _native_stream(stream):
    """Normalize a ``Stream``, ``_native.Stream``, ``int``, foreign stream, or ``None`` for native calls."""
    if stream is None:
        return None
    if isinstance(stream, Stream):
        return stream._s
    if isinstance(stream, _native.Stream):
        return stream
    if isinstance(stream, int) and not isinstance(stream, bool):
        h = int(stream)
        return None if h == 0 else _native.Stream.external(h)
    cs = getattr(stream, "cuda_stream", None)
    if cs is not None:
        h = int(cs)
        return None if h == 0 else _native.Stream.external(h)
    raise TypeError(f"Expected Stream, int, or None, got {type(stream).__name__}")


def current_stream(device=None):
    s = object.__new__(Stream)
    s._s = _native.current_stream()
    return s


def current_stream_handle():
    """The current stream's raw handle, as `current_stream().cuda_stream` without the object (0.08 against 0.3 us,
    for callers that resolve `stream=None` on every call; torch's counterpart is private, `torch._C._cuda_getCurrentRawStream`)."""
    return _native.current_stream_handle()


def default_stream(device=None):
    """The legacy default stream (handle 0), as torch's `default_stream`."""
    return Stream(_native_stream=_native.Stream.external(0))


def current_device():
    """Active primary CUDA device ordinal for this process (default 0; configurable via ``SLEEK_CUDA_DEVICE``)."""
    return int(_native.primary_device_ordinal())


def set_device(device):
    """Validate ``device`` matches this process's primary CUDA device (``current_device()``); other indices raise."""
    cur = current_device()
    if isinstance(device, bool):
        raise ValueError(f"set_device needs a CUDA device, not {device!r}")
    if isinstance(device, int):
        if device != cur:
            raise ValueError(f"sleek drives one CUDA device ({cur}) in this process, not {device}")
        return
    if isinstance(device, str):
        t, sep, idx_s = device.strip().partition(":")
        if t != "cuda":
            raise ValueError(f"set_device needs a CUDA device, not {device!r}")
        if sep:
            try:
                idx = int(idx_s)
            except ValueError as exc:
                raise ValueError(f"invalid CUDA device specification: {device!r}") from exc
            if idx != cur:
                raise ValueError(f"sleek drives one CUDA device ({cur}) in this process, not {idx}")
        return
    dev_type = getattr(device, "type", None)
    if dev_type is not None:
        if dev_type != "cuda":
            raise ValueError(f"set_device needs a CUDA device, not {device!r}")
        idx = getattr(device, "index", None)
        if idx is not None and int(idx) != cur:
            raise ValueError(f"sleek drives one CUDA device ({cur}) in this process, not {idx}")
        return
    raise ValueError(f"set_device needs a CUDA device, not {device!r}")


@contextlib.contextmanager
def stream(s):
    """Make `s` the current stream of this thread inside the block (None: leave it)."""
    if s is None:
        yield
        return
    prev = s._s.set_current()
    try:
        yield
    finally:
        prev.set_current()


def is_capturing() -> bool:
    """Return True if a CUDA Graph capture is currently active in this process."""
    return _capture.depth > 0


class Event:
    """A CUDA event. As torch's, constructing one touches no CUDA: the driver event is created when it is first
    recorded (waiting on or synchronising an event that was never recorded does nothing)."""
    __slots__ = ("_e", "_timing")

    def __init__(self, enable_timing=False, blocking=False, interprocess=False):
        if interprocess:
            raise NotImplementedError("interprocess events")
        self._timing = enable_timing
        self._e = None

    def record(self, stream=None):
        e = self._e
        if e is None:
            e = self._e = _native.Event(self._timing)
        e.record(None if stream is None else stream._s)

    def wait(self, stream=None):
        if self._e is not None:
            self._e.wait(None if stream is None else stream._s)

    def synchronize(self):
        if self._e is not None:
            self._e.synchronize()

    def query(self):
        """True when the work recorded before the event has completed (an event never recorded: True), as torch's."""
        return True if self._e is None else self._e.query()

    def elapsed_time(self, end):
        if self._e is None or end._e is None:
            raise RuntimeError("elapsed_time needs two recorded events")
        return self._e.elapsed_time(end._e)


class CUDAGraph:
    """A captured CUDA graph. Capture with `with sleek.cuda.graph(g, stream=s): ...`; `replay()` launches it on
    the current stream.

    The graph keeps alive everything its captured work touches: every Sleek tensor handed to a kernel during the
    capture, the tensors of Sleek's own copies and fills, and every `PreparedCall` launched in it. Dropping the
    last reference to the graph releases them (after waiting for the device if the graph was replayed)."""
    __slots__ = ("_g", "_stream", "_regions", "_capture_gen", "_pdl_launches", "__weakref__")

    def __init__(self):
        self._g = _native.Graph()
        self._stream = None
        self._regions = []
        self._capture_gen = 0
        self._pdl_launches: tuple[tuple[str, bool, str], ...] | None = None

    def _capture_begin(self, stream, capture_error_mode="global"):
        mode = {"global": 0, "thread_local": 1, "relaxed": 2}[capture_error_mode]
        self._stream = stream
        self._regions = []
        self._pdl_launches = None
        self._g.begin(stream._s, mode)
        try:
            cap_id = _native.stream_capture_id(int(stream.cuda_stream))
        except (RuntimeError, ValueError):
            cap_id = None
        self._capture_gen = next(_CAPTURE_GEN)
        _capture.depth += 1
        _capture.begin_capture_audit(capture_id=cap_id)
        gstack = getattr(_REGION_TLS, "graph_stack", None)
        if gstack is None:
            gstack = []
            _REGION_TLS.graph_stack = gstack
        gstack.append(self)
        _REGION_TLS.active_graph = self

    def _capture_end(self):
        was = self._g.capturing
        ended_ok = False
        try:
            res = self._g.end()     # raises, leaving the capture as it is, on another thread than the one that began it
            ended_ok = True
            return res
        finally:
            if was and not self._g.capturing:
                self._capture_gen = 0
                _capture.depth -= 1
                recorded = _capture.end_capture_audit()
                self._pdl_launches = recorded if ended_ok else None
                gstack = getattr(_REGION_TLS, "graph_stack", None)
                if gstack:
                    for idx in range(len(gstack) - 1, -1, -1):
                        if gstack[idx] is self:
                            gstack.pop(idx)
                            break
                    _REGION_TLS.active_graph = gstack[-1] if gstack else None
                elif getattr(_REGION_TLS, "active_graph", None) is self:
                    _REGION_TLS.active_graph = None

    def reset(self) -> None:
        """Destroy the captured ``CUgraphExec`` and ``CUgraph`` immediately (idempotent).

        Safe to call before closing a ``sleek.dist.ProcessGroup`` (releases NCCL persistent graph
        references so ``ncclCommDestroy`` never deadlocks) or ``MulticastRank``.
        """
        self._g.reset()
        self._stream = None
        self._regions = []
        self._capture_gen = 0
        self._pdl_launches = None

    def close(self) -> None:
        """Alias for :meth:`reset`."""
        self.reset()

    def upload(self, stream=None):
        """Pre-upload the instantiated graph executable to the GPU (eliminates first-replay cold spike)."""
        self._g.upload(_native_stream(stream))

    def replay(self, stream=None):
        """Launch the instantiated graph on ``stream`` (or the current stream when ``None``)."""
        self._g.replay(_native_stream(stream))

    def replay_n(self, count: int, stream=None):
        """Launch the instantiated graph ``count`` times back-to-back in tight Rust (zero per-replay Python overhead)."""
        self._g.replay_n(int(count), _native_stream(stream))

    @property
    def nodes(self):
        return self._g.nodes

    @property
    def regions(self) -> tuple[GraphRegion, ...]:
        """Named regions recorded during capture via ``sleek.cuda.graph_region(...)``."""
        return tuple(r for r in self._regions if r is not None)

    def debug_dot(self, path, *, verbose: bool = False, flags: int = 0) -> Path:
        """Export this captured CUDA graph's topology to a Graphviz ``.dot`` file (``cuGraphDebugDotPrint``)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        eff_flags = int(flags) | (1 if verbose else 0)
        self._g.debug_dot(str(out), eff_flags)
        return out

    def node_summary(self) -> dict[str, int]:
        """Return captured node counts grouped by CUDA node type (`kernel`, `memcpy`, `memcpy_batch`, ...)."""
        return dict(self._g.node_summary())

    def edges(self) -> list[dict[str, int | bool]]:
        """Return captured dependency edges with PDL (`CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC`) metadata."""
        return [
            {
                "from_node": int(f),
                "to_node": int(t),
                "from_port": int(fp),
                "to_port": int(tp),
                "edge_type": int(et),
                "pdl": (int(et) == 1),
            }
            for f, t, fp, tp, et in self._g.edges()
        ]

    def pdl_audit(self) -> tuple[bool, list[str]]:
        """Fail-closed PDL safety audit for this captured ``CUDAGraph``.

        Returns ``(True, [])`` only when:
          1. A capture-time launch log was recorded on this graph, AND
          2. Every recorded kernel launch passed PDL verification (``pdl_safe=True``), AND
          3. ``len(recorded_launches) == self.node_summary().get("kernel", 0)`` (catching any
             untracked PyTorch/Triton/cuBLAS/custom or unhooked sub-launches).

        Otherwise returns ``(False, reasons)`` describing every offending or untracked kernel.
        """
        if self._pdl_launches is None:
            return (False, ["no capture audit log attached (graph not captured via sleek.cuda.graph)"])
        try:
            summary = self.node_summary()
        except (RuntimeError, ValueError) as exc:
            return (False, [f"failed to inspect captured graph nodes: {exc}"])
        kernel_nodes = int(summary.get("kernel", 0))
        reasons: list[str] = []
        for name, pdl_safe, reason in self._pdl_launches:
            if not pdl_safe:
                detail = reason or "pdl=False"
                reasons.append(f"{name}: {detail}")
        n_recorded = len(self._pdl_launches)
        if n_recorded != kernel_nodes:
            reasons.append(
                f"kernel node count mismatch: captured graph has {kernel_nodes} kernel node(s) "
                f"but audit recorded {n_recorded} tracked launch(es)"
            )
        return (len(reasons) == 0, reasons)

    def upgrade_pdl_edges(self, *, verify: Literal["none", "auto", "strict"] = "none") -> int:
        """Upgrade kernel->kernel edges to CUDA Programmatic Dependent Launch (PDL) edges; returns upgraded count.

        Modes for ``verify``:
          - ``"none"`` (default): legacy unverified upgrade (backward compatible).
          - ``"auto"``: calls :meth:`pdl_audit`; upgrades iff audit passes, else returns ``0`` safely.
          - ``"strict"``: calls :meth:`pdl_audit`; raises ``RuntimeError`` listing offending kernels
            if audit fails, else upgrades.

        Safety contract: a PDL edge permits a dependent kernel to start launching before its producer
        finishes; global-memory visibility from the producer is ONLY guaranteed after ``griddepcontrol.wait``
        inside the dependent kernel.
        """
        if not isinstance(verify, str) or verify not in ("none", "auto", "strict"):
            raise ValueError(
                f"CUDAGraph.upgrade_pdl_edges: verify must be 'none', 'auto', or 'strict', got {verify!r}"
            )
        if verify == "auto":
            ok, _reasons = self.pdl_audit()
            if not ok:
                return 0
        elif verify == "strict":
            ok, reasons = self.pdl_audit()
            if not ok:
                raise RuntimeError(
                    "CUDAGraph.upgrade_pdl_edges(verify='strict') failed PDL audit: "
                    + "; ".join(reasons)
                )
        return int(self._g.upgrade_pdl_edges())  # sleek: ignore[SLK-PY-015] -- gated by verify mode above

    def exec_update_from(self, other: "CUDAGraph") -> int:
        """Update this executable graph in-place from another ``CUDAGraph`` with identical topology (`0` = success)."""
        return int(self._g.exec_update_from(other._g))

    def to_dict(self) -> dict:
        """JSON-serializable summary of captured nodes, node types, PDL edges, zero private-pool bytes, and regions."""
        node_types: dict[str, int] = {}
        pdl_edges = 0
        if int(self.nodes) > 0:
            try:
                node_types = self.node_summary()
            except (RuntimeError, ValueError):  # best-effort summary on driver versions lacking graph inspection
                node_types = {}
            try:
                pdl_edges = sum(1 for e in self.edges() if e["pdl"])
            except (RuntimeError, ValueError):  # best-effort PDL edge count
                pdl_edges = 0
        return {
            "nodes": int(self.nodes),
            "node_types": node_types,
            "pdl_edges": int(pdl_edges),
            "kept_objects": int(self._g.kept),
            "private_pool_bytes": 0,
            "regions": [
                {
                    "name": r.name,
                    "depth": r.depth,
                    "start_node": r.start_node,
                    "end_node": r.end_node,
                    "node_count": r.node_count,
                    "green_ctx_id": r.green_ctx_id,
                    "sm_count": r.sm_count,
                    "locality_domain": r.locality_domain,
                }
                for r in self.regions
            ],
        }

    def explain(self) -> str:
        """Human- and agent-readable explanation of captured nodes, PDL edges, Green Context partitions, and regions."""
        d = self.to_dict()
        regs = self.regions
        nt = d["node_types"]
        nt_s = (", types=" + ",".join(f"{k}:{v}" for k, v in sorted(nt.items()))) if nt else ""
        pdl_s = f", pdl_edges={d['pdl_edges']}" if d["pdl_edges"] else ""
        gc_ids = sorted({r.green_ctx_id for r in regs if r.green_ctx_id is not None})
        gc_s = f", green_contexts={len(gc_ids)}" if gc_ids else ""
        lines = [
            f"CUDAGraph(nodes={self.nodes}{nt_s}{pdl_s}{gc_s}, kept_objects={self._g.kept}, "
            f"private_pool_bytes=0, regions={len(regs)})"
        ]
        for r in regs:
            indent = "  " * (r.depth + 1)
            loc_s = ""
            if r.green_ctx_id is not None:
                dom_s = f", domain={r.locality_domain}" if r.locality_domain is not None else ""
                loc_s = f"  [green_ctx={r.green_ctx_id}, {r.sm_count} SMs{dom_s}]"
            lines.append(f"{indent}- {r.name:<28s} nodes={r.node_count} ([{r.start_node}..{r.end_node})){loc_s}")
        return "\n".join(lines)

    def export_chrome_trace(
        self,
        path,
        *,
        region_timings_us: dict[str, float] | None = None,
        slab_events: list[tuple[float, int, str]] | None = None,
        name: str = "CUDAGraph",
        other_data: dict | None = None,
    ) -> Path:
        """Export this captured CUDA graph's semantic regions, per-Green-Context spatial lanes, and
        optional static-slab VRAM timeline to a Perfetto / ``chrome://tracing`` JSON file (zero PyTorch).
        """
        d = self.to_dict()
        tb = ChromeTraceBuilder(f"Sleek {name}")
        tb.add_thread(1, "GPU Graph Regions")
        regs = self.regions
        if regs:
            cursor_us = 0.0
            for idx, r in enumerate(regs):
                if r.green_ctx_id is not None:
                    tid = tb.ensure_green_ctx_lane(
                        r.green_ctx_id,
                        sm_count=r.sm_count,
                        locality_domain=r.locality_domain,
                    )
                else:
                    tid = 1
                if region_timings_us is not None and r.name in region_timings_us:
                    dur = max(0.01, float(region_timings_us[r.name]))
                    if r.green_ctx_id is not None:
                        ts = tb.advance_green_ctx_cursor(r.green_ctx_id, dur)
                    else:
                        ts = cursor_us
                        cursor_us += dur
                    timed = True
                else:
                    ts = float(r.start_node) * 10.0
                    dur = max(1.0, float(r.node_count) * 10.0)
                    timed = False
                tb.add_duration(
                    r.name,
                    cat=(r.name.split("/", 1)[0] if "/" in r.name else "graph_region"),
                    tid=tid,
                    ts_us=ts,
                    dur_us=dur,
                    args={
                        "index": idx,
                        "depth": r.depth,
                        "start_node": r.start_node,
                        "end_node": r.end_node,
                        "node_count": r.node_count,
                        "timed_us": timed,
                        "pdl_edges": d["pdl_edges"],
                        "green_ctx_id": r.green_ctx_id,
                        "sm_count": r.sm_count,
                        "locality_domain": r.locality_domain,
                        "private_pool_bytes": 0,
                    },
                )
        else:
            dur = (
                max(0.01, sum(float(v) for v in region_timings_us.values()))
                if region_timings_us
                else max(1.0, float(d["nodes"]) * 10.0)
            )
            tb.add_duration(
                name,
                cat="cuda_graph",
                tid=1,
                ts_us=0.0,
                dur_us=dur,
                args={
                    "nodes": d["nodes"],
                    "node_types": d["node_types"],
                    "pdl_edges": d["pdl_edges"],
                    "kept_objects": d["kept_objects"],
                    "private_pool_bytes": 0,
                },
            )
        if slab_events:
            tb.add_thread(2, "Static Slab VRAM")
            for ts_us, live_bytes, op_label in slab_events:
                tb.add_vram_counter(tid=2, ts_us=ts_us, live_bytes=live_bytes, op=op_label)
        tb.set_other_data("graph", d)
        if other_data:
            tb.update_other_data(other_data)
        return tb.write(path)


@contextlib.contextmanager
def graph(cuda_graph, pool=None, stream=None, capture_error_mode="global"):
    """Capture the block into `cuda_graph` on `stream` (a new side stream if None), which is the current stream
    inside the block. As torch: the device is synchronised first. `pool` is not supported (Sleek allocates
    nothing during capture)."""
    if pool is not None:
        raise NotImplementedError("graph memory pools: Sleek refuses allocation during capture instead")
    synchronize()
    s = stream if stream is not None else Stream()
    prev = s._s.set_current()
    try:
        cuda_graph._capture_begin(s, capture_error_mode)
        try:
            yield cuda_graph
        finally:
            cuda_graph._capture_end()
    finally:
        prev.set_current()


def synchronize(device=None):
    _native.synchronize()


def is_initialized():
    return _native.is_initialized()


def driver_version() -> tuple[int, int]:
    """Return CUDA driver API version as ``(major, minor)`` (e.g. ``(13, 5)``)."""
    major, minor = _native.driver_version()
    return (int(major), int(minor))


def graph_capabilities() -> dict[str, bool]:
    """Return runtime availability of CUDA 12.x/13.5 graph features dynamically resolved from ``libcuda.so.1``."""
    return {str(k): bool(v) for k, v in _native.graph_capabilities().items()}


def memcpy_batch(dsts, srcs, sizes, *, stream=None) -> None:
    """CUDA 13.5 batched 1D copies (``cuMemcpyBatchAsync_v2``).

    Accepts sequences of either ``sleek.Tensor`` objects or integer device pointers plus per-copy byte sizes.
    Inside ``sleek.cuda.graph(...)`` this captures natively into a ``CU_GRAPH_NODE_TYPE_MEMCPY_BATCH`` node.
    """
    dst_ptrs: list[int] = []
    src_ptrs: list[int] = []
    keep: list[object] = []
    for d in dsts:
        if hasattr(d, "data_ptr"):
            keep.append(d)
            dst_ptrs.append(int(d.data_ptr()))
        else:
            dst_ptrs.append(int(d))
    for s in srcs:
        if hasattr(s, "data_ptr"):
            keep.append(s)
            src_ptrs.append(int(s.data_ptr()))
        else:
            src_ptrs.append(int(s))
    sz_list = [int(x) for x in sizes]
    if _capture.depth and keep:
        _capture.keep(*keep)
    raw_stream = _raw_stream_handle(stream)
    _native.memcpy_batch(dst_ptrs, src_ptrs, sz_list, raw_stream)


GraphBuilder = _native.GraphBuilder
BuiltGraph = _native.BuiltGraph
VmmArena = _native.VmmArena


@functools.cache
def is_available():
    return _native.device_count() > 0


@functools.cache
def _native_device_capability() -> tuple[int, int]:
    return (_native.device_attribute(75), _native.device_attribute(76))  # COMPUTE_CAPABILITY_MAJOR / _MINOR


def get_device_capability(device=None):
    from . import memory_plan
    plan = memory_plan.active()
    if plan is not None:                     # planning: the plan's device, no CUDA call; never cache presets
        return (plan.device.major, plan.device.minor)
    return _native_device_capability()


class _DeviceProperties:
    @staticmethod
    def _safe_attr(getter, attr_id: int) -> int | None:
        try:
            val = getter(attr_id)
            return int(val) if val is not None else None
        except (RuntimeError, ValueError, TypeError, KeyError):  # optional driver attribute unsupported on this GPU/driver
            return None

    def __init__(self):
        a = _native.device_attribute
        self.name = _native.device_name()
        self.major, self.minor = get_device_capability()
        self.total_memory = _native.total_memory()
        self.multi_processor_count = a(16)
        self.L2_cache_size = a(38)
        self.max_threads_per_multi_processor = a(39)
        self.shared_memory_per_block_optin = a(97)
        self.persisting_l2_cache_max_size = a(108)
        self.access_policy_max_window_size = a(109)
        self.warp_size = a(10)
        self.clock_rate = a(13)
        self.pci_domain_id = self._safe_attr(a, 50)
        self.pci_bus_id = self._safe_attr(a, 33)
        self.pci_device_id = self._safe_attr(a, 34)
        if (
            self.pci_domain_id is not None
            and self.pci_bus_id is not None
            and self.pci_device_id is not None
        ):
            self.pci_bus_id_str = (
                f"{self.pci_domain_id:04x}:{self.pci_bus_id:02x}:{self.pci_device_id:02x}.0"
            )
        else:
            self.pci_bus_id_str = ""

    def __repr__(self):
        return (f"_DeviceProperties(name='{self.name}', major={self.major}, minor={self.minor}, "
                f"total_memory={self.total_memory >> 20}MB, multi_processor_count={self.multi_processor_count})")


def get_device_properties(device=None):
    from . import memory_plan
    plan = memory_plan.active()
    if plan is not None:                     # planning: the plan's device (never cached)
        return plan.device
    return _device_properties()


@functools.cache
def _device_properties():
    return _DeviceProperties()


def mem_get_info(device=None):
    return _native.mem_get_info()


def memory_stats(device=None):
    return _native.memory_stats()


def memory_allocated(device=None):
    return _native.memory_stats()["allocated"]


def max_memory_allocated(device=None):
    return _native.memory_stats()["peak_allocated"]


def memory_reserved(device=None):
    return _native.memory_stats().get("reserved", 0)


def max_memory_reserved(device=None):
    return _native.memory_stats().get("peak_reserved", 0)


def reset_peak_memory_stats(device=None):
    """Reset peak allocated and pool-reserved memory counters (torch.cuda.reset_peak_memory_stats counterpart)."""
    _native.reset_peak_memory()


def empty_cache():
    """Return the pool's unused memory to the device (torch.cuda.empty_cache's counterpart). Sleek's pool keeps what is freed
    (its release threshold is the maximum), so `mem_get_info` counts it as used until this call: a device synchronize (the frees
    that queued work orders complete), then the pool trimmed to nothing it does not hold."""
    synchronize()
    _native.trim_pool(0)


def max_active_clusters(
    cluster_m: int,
    cluster_n: int,
    *,
    threads: int = 192,
    smem_bytes: int | None = None,
) -> int:
    """Hardware GPC-aware maximum concurrent active clusters via ``cuOccupancyMaxActiveClusters``.

    When ``smem_bytes`` is ``None`` (the default), probes at 1 CTA/SM dynamic shared memory so the
    returned count reflects the exact GPC-binned persistent cluster capacity for warp-specialized
    kernels (preventing Wave-2 tail serialization on ``(2, 2)`` / ``(2, 4)`` multicast clusters).
    Results are cached per ``(cluster_m, cluster_n, threads, smem_bytes)`` in ``sleek._native``.
    """
    return int(_native.max_active_clusters(int(cluster_m), int(cluster_n), int(threads), smem_bytes))


def set_persisting_l2_cache_size(nbytes: int) -> int:
    """Configure the primary context's persisting L2 cache carve-out (``CU_LIMIT_PERSISTING_L2_CACHE_SIZE``).

    Clamps ``nbytes`` to ``get_device_properties().persisting_l2_cache_max_size`` and returns the
    effective limit read back via ``cuCtxGetLimit``. Without a non-zero carve-out, stream L2 access
    policy windows silently persist ``0 B``.
    """
    nb = int(nbytes)
    if nb < 0:
        raise ValueError(f"set_persisting_l2_cache_size: nbytes must be >= 0, got {nb}")
    return int(_native.set_persisting_l2_cache_size(nb))


def get_persisting_l2_cache_size() -> int:
    """Return the primary CUDA context's current persisting L2 cache carve-out in bytes."""
    return int(_native.get_persisting_l2_cache_size())


def reset_persisting_l2_cache_size(*, sync: bool = True) -> int:
    """Reset the primary CUDA context's persisting L2 cache carve-out to ``0 B`` and return the previous limit.

    Safe no-op returning ``0`` when CUDA is not initialized or the device reports
    ``persisting_l2_cache_max_size == 0``. Raises :class:`CaptureError` if called during
    CUDA Graph capture.
    """
    if _capture.depth > 0:
        raise CaptureError(
            "reset_persisting_l2_cache_size: cannot reset persisting L2 cache limit during CUDA Graph capture"
        )
    if not is_initialized():
        return 0
    prop = get_device_properties()
    max_persist = int(getattr(prop, "persisting_l2_cache_max_size", 0) or 0)
    if max_persist <= 0:
        return 0
    prev = get_persisting_l2_cache_size()
    if sync:
        synchronize()
    set_persisting_l2_cache_size(0)
    return prev


def device_graph_mem_trim() -> bool:
    """Trim unused device memory reserved for CUDA graph memory nodes (``cuDeviceGraphMemTrim``).

    Returns ``True`` if trimmed, or ``False`` gracefully on older drivers lacking ``cuDeviceGraphMemTrim``.
    """
    return bool(_native.device_graph_mem_trim())


_L2_MISS_PROP_MAP: dict[str, int] = {
    "normal": 0,     # CU_ACCESS_PROPERTY_NORMAL
    "streaming": 1,  # CU_ACCESS_PROPERTY_STREAMING
}


def _resolve_l2_miss_prop(miss_prop: str | int) -> int:
    if isinstance(miss_prop, bool):
        raise ValueError(f"l2_persist_window miss_prop must be 'normal' or 'streaming', got {miss_prop!r}")
    if isinstance(miss_prop, int):
        if miss_prop in (0, 1):
            return int(miss_prop)
        raise ValueError(
            f"l2_persist_window miss_prop must be 0 (CU_ACCESS_PROPERTY_NORMAL) or "
            f"1 (CU_ACCESS_PROPERTY_STREAMING), got {miss_prop!r}"
        )
    key = str(miss_prop).strip().lower()
    if key not in _L2_MISS_PROP_MAP:
        raise ValueError(f"l2_persist_window miss_prop must be 'normal' or 'streaming', got {miss_prop!r}")
    return _L2_MISS_PROP_MAP[key]


@contextlib.contextmanager
def l2_persist_window(
    ptr: int,
    num_bytes: int,
    *,
    hit_ratio: float = 1.0,
    miss_prop: str | int = "normal",
    auto_limit: bool = True,
    restore_limit: bool = False,
    stream=None,
):
    """Stream-scoped L2 persistence window (`CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW`).

    Pins up to ``num_bytes`` at device address ``ptr`` with ``CU_ACCESS_PROPERTY_PERSISTING`` on the
    active stream for the duration of the block, then resets the stream's policy window to normal.
    Set ``miss_prop="streaming"`` (``CU_ACCESS_PROPERTY_STREAMING``) so non-pinned streaming accesses
    avoid thrashing the persisted L2 carve-out.

    When ``auto_limit=True`` (the default), automatically raises the context persisting L2 limit
    (``CU_LIMIT_PERSISTING_L2_CACHE_SIZE``) to at least ``min(num_bytes, persisting_l2_cache_max_size)``
    (fixing the silent ``0 B`` persistence trap) and clamps ``num_bytes`` to
    ``access_policy_max_window_size`` with a warning if exceeded. Pass ``restore_limit=True`` to
    restore the previous context limit on exit when outside CUDA Graph capture; graph-capture callers
    that keep ``restore_limit=False`` should call :func:`reset_persisting_l2_cache_size` in ``close()``.
    Implemented directly in ``sleek._native`` and graph-safe when called outside or inside capture on
    the same stream.
    """
    miss_code = _resolve_l2_miss_prop(miss_prop)
    ratio = float(hit_ratio)
    if not math.isfinite(ratio):
        raise ValueError(f"l2_persist_window hit_ratio must be finite, got {hit_ratio!r}")
    eff_bytes = int(num_bytes)
    if eff_bytes <= 0 or ratio <= 0.0:
        yield
        return
    prev_limit: int | None = None
    if auto_limit:
        prop = get_device_properties()
        max_window = int(getattr(prop, "access_policy_max_window_size", 0) or 0)
        if max_window > 0 and eff_bytes > max_window:
            warnings.warn(
                f"l2_persist_window: requested {eff_bytes} B exceeds hardware "
                f"access_policy_max_window_size ({max_window} B); clamping window to {max_window} B.",
                RuntimeWarning,
                stacklevel=2,
            )
            eff_bytes = max_window
        max_persist = int(getattr(prop, "persisting_l2_cache_max_size", 0) or 0)
        want_limit = min(eff_bytes, max_persist) if max_persist > 0 else 0
        if want_limit > 0:
            cur_limit = get_persisting_l2_cache_size()
            if cur_limit < want_limit:
                if _capture.depth > 0:
                    warnings.warn(
                        f"l2_persist_window: persisting L2 limit ({cur_limit} B) is below requested "
                        f"{want_limit} B during CUDA graph capture; call "
                        f"sleek.cuda.set_persisting_l2_cache_size({want_limit}) before capture.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                else:
                    prev_limit = cur_limit
                    set_persisting_l2_cache_size(want_limit)
    try:
        raw = _raw_stream_handle(stream)
        _native.set_l2_persist_window(int(ptr), eff_bytes, float(min(1.0, ratio)), raw, miss_code)
        try:
            yield
        finally:
            _native.reset_l2_persist_window(raw)
    finally:
        if restore_limit and prev_limit is not None and _capture.depth == 0:
            set_persisting_l2_cache_size(prev_limit)


@dataclass(frozen=True)
class TimingReport:
    """CUDA-Graphed, CUDA-Event timing summary returned by ``sleek.cuda.time_graph``."""

    median_us: float
    min_us: float
    max_us: float
    p95_us: float
    iqr_us: float
    reps: int
    graph_iters: int
    graph_nodes: int
    flush_l2_mb: int = 0
    label: str = ""

    @property
    def median_ms(self) -> float:
        return self.median_us / 1000.0

    def explain(self) -> str:
        hdr = f"TimingReport({self.label!r})" if self.label else "TimingReport"
        l2_s = f", flush_l2={self.flush_l2_mb} MiB" if self.flush_l2_mb > 0 else ""
        return (
            f"{hdr}: median={self.median_us:.2f} us ({self.median_ms:.4f} ms) | "
            f"min={self.min_us:.2f} us | p95={self.p95_us:.2f} us | iqr={self.iqr_us:.2f} us | "
            f"reps={self.reps} x {self.graph_iters} iters/graph (nodes={self.graph_nodes}{l2_s})"
        )

    def to_dict(self) -> dict[str, float | int | str]:
        return {
            "label": self.label,
            "median_us": self.median_us,
            "median_ms": round(self.median_ms, 6),
            "min_us": self.min_us,
            "max_us": self.max_us,
            "p95_us": self.p95_us,
            "iqr_us": self.iqr_us,
            "reps": self.reps,
            "graph_iters": self.graph_iters,
            "graph_nodes": self.graph_nodes,
            "flush_l2_mb": self.flush_l2_mb,
        }

    def __str__(self) -> str:
        return self.explain()


def time_graph(
    fn,
    *,
    warmup: int = 8,
    reps: int = 30,
    graph_iters: int | None = None,
    flush_l2_mb: int = 0,
    stream: Stream | None = None,
    label: str = "",
) -> TimingReport:
    """Measure GPU latency of ``fn()`` using warmup, single-``CUDAGraph`` replay, and paired CUDA Events.

    Eliminates async wall-clock benchmarking traps (host launch overhead and missing synchronization).
    Set ``flush_l2_mb`` (e.g. ``128`` on B200 or ``64`` on RTX 5070 Ti) to flush L2 between timed replays;
    when ``graph_iters`` is ``None``, defaults to ``1`` if ``flush_l2_mb > 0`` (cold-L2 per replay)
    or ``5`` otherwise (amortizing event overhead on sub-10 us kernels).

    Note: for interleaved A/B timing with 95% confidence intervals, device roofline utilisation,
    and SVG reports, prefer ``sleek.bench.bench(...)`` (Layer 5; ``sleek.cuda`` remains Layer 1).
    """
    n_warm = max(1, int(warmup))
    n_reps = max(1, int(reps))
    flush_mb = max(0, int(flush_l2_mb))
    n_iters = max(1, int(graph_iters)) if graph_iters is not None else (1 if flush_mb > 0 else 5)
    if not callable(fn):
        raise TypeError(f"sleek.cuda.time_graph expects a zero-argument callable, got {type(fn).__name__}")

    flush_buf = None
    if flush_mb > 0:
        import sleek

        flush_buf = sleek.empty((flush_mb * 1024 * 1024,), dtype=sleek.uint8, device="cuda")

    s_ctx = stream if stream is not None else Stream()
    with globals()["stream"](s_ctx):
        for _ in range(n_warm):
            fn()
    synchronize()

    g = CUDAGraph()
    with graph(g, stream=s_ctx):
        for _ in range(n_iters):
            fn()
    g.upload(s_ctx)
    with globals()["stream"](s_ctx):
        g.replay()
    synchronize()

    samples: list[float] = []
    ev0 = Event(enable_timing=True)
    ev1 = Event(enable_timing=True)
    for _ in range(n_reps):
        if flush_buf is not None:
            with globals()["stream"](s_ctx):
                flush_buf.fill_(0)
        with globals()["stream"](s_ctx):
            ev0.record(s_ctx)
            g.replay()
            ev1.record(s_ctx)
        ev1.synchronize()
        samples.append(float(ev0.elapsed_time(ev1)) * 1000.0 / float(n_iters))

    samples.sort()
    n = len(samples)
    med = samples[n // 2] if (n % 2 == 1) else 0.5 * (samples[n // 2 - 1] + samples[n // 2])
    q25 = samples[max(0, (n - 1) // 4)]
    q75 = samples[min(n - 1, (3 * (n - 1)) // 4)]
    p95 = samples[min(n - 1, int(round(0.95 * (n - 1))))]
    return TimingReport(
        median_us=round(med, 3),
        min_us=round(samples[0], 3),
        max_us=round(samples[-1], 3),
        p95_us=round(p95, 3),
        iqr_us=round(q75 - q25, 3),
        reps=n_reps,
        graph_iters=n_iters,
        graph_nodes=int(g.nodes),
        flush_l2_mb=flush_mb,
        label=str(label),
    )
