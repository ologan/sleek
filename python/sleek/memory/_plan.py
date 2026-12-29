# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Device memory planned before any allocation.

    with sleek.memory_plan.planning(device) as plan:     # device: the GPU's properties (a dict; device_record())
        program = build(...)                      # the program's own constructors, unchanged (device="cuda")
    plan.peak_bytes, plan.live_bytes, plan.by_site()

Inside `planning()`, a request for CUDA memory (`sleek.empty` and every factory built on it) returns a planned tensor: a CUDA
tensor of that shape and dtype whose storage is a `PlannedStorage`, at a distinct address that is not memory (so a program's device,
aliasing and offset checks see what they would), and no CUDA context. Copies and fills of planned tensors act on a host shadow of
the allocation (made at its first use, zero-filled), so host logic that writes initial values and reads them back computes what it
would; only kernels cannot run. Using a planned tensor after its plan raises. The plan records each request (bytes, shape, dtype, and the caller: the
first frame outside Sleek) and follows its lifetime through a weak reference to the allocation's base, so `peak_bytes` is the
high-water mark of the live planned bytes, the planned counterpart of `sleek.cuda.max_memory_allocated()` for the requests made in
the block. Sizes are those the allocator would be asked for (Sleek's allocator adds nothing to a request).

Also inside the block: pinned host memory becomes ordinary host memory (its bytes in `pinned_bytes`), and
`sleek.cuda.get_device_capability()` and `get_device_properties()` answer from the plan's device (programs size buffers from the L2
size or the SM count; `device_record()` gives the dict on a machine with the GPU, once). A planned tensor cannot be exported (DLPack refuses it),
so a library cannot launch on one. Sleek's own launches would take its address: `planning()` refuses to start once CUDA is
initialized in the process, and a plan is made where no GPU is visible (a child process with CUDA_VISIBLE_DEVICES empty) or
before the program launches anything. What a plan does not see: memory a kernel library allocates through the DLPack exchange allocator, and the
memory of calls not made in the block (a workspace that grows at its first launch).
"""
import contextlib
import sys
import threading
import weakref
from dataclasses import dataclass, field

import numpy as np

_PLAN = None
_LOCK = threading.RLock()     # reentrant: a collection inside a locked region can run a finalizer (_release)
_SLEEK_DIR = __file__.rsplit("/", 2)[0] + "/"
ADDRESS = 0xFA00_0000_0000      # planned addresses start here: above the device's virtual addresses, never dereferenced


@dataclass
class Request:
    nbytes: int
    shape: tuple
    dtype: str
    site: str                       # "file:line function" of the first caller outside Sleek
    live: bool = True
    region: str | None = None       # active sleek.cuda.graph_region() / ag.region() label, if any


DEVICE_FIELDS = ("name", "major", "minor", "total_memory", "multi_processor_count", "L2_cache_size",
                 "max_threads_per_multi_processor", "shared_memory_per_block_optin", "warp_size", "clock_rate")

# Nominal published Blackwell device profiles for $0.00 CPU-only dry-run planning.
# Run `device_record()` on the live GPU when you need exact machine-specific hardware numbers.
DEVICE_PRESETS: dict[str, dict[str, int | str]] = {
    "b200": {
        "name": "NVIDIA B200 (nominal preset)",
        "major": 10,
        "minor": 0,
        "total_memory": 192_000_000_000,
        "multi_processor_count": 148,
        "L2_cache_size": 134_217_728,
        "max_threads_per_multi_processor": 2048,
        "shared_memory_per_block_optin": 232_448,
        "warp_size": 32,
        "clock_rate": 1_837_000,
    },
    "b300": {
        "name": "NVIDIA B300 (nominal preset)",
        "major": 10,
        "minor": 3,
        "total_memory": 288_000_000_000,
        "multi_processor_count": 160,
        "L2_cache_size": 134_217_728,
        "max_threads_per_multi_processor": 2048,
        "shared_memory_per_block_optin": 232_448,
        "warp_size": 32,
        "clock_rate": 2_000_000,
    },
    "rtx6000pro": {
        "name": "NVIDIA RTX PRO 6000 Blackwell (nominal preset)",
        "major": 12,
        "minor": 0,
        "total_memory": 96 << 30,
        "multi_processor_count": 188,
        "L2_cache_size": 134_217_728,
        "max_threads_per_multi_processor": 1536,
        "shared_memory_per_block_optin": 101_376,
        "warp_size": 32,
        "clock_rate": 2_617_000,
    },
    "rtx5090": {
        "name": "NVIDIA GeForce RTX 5090 (nominal preset)",
        "major": 12,
        "minor": 0,
        "total_memory": 32 << 30,
        "multi_processor_count": 170,
        "L2_cache_size": 100_663_296,
        "max_threads_per_multi_processor": 1536,
        "shared_memory_per_block_optin": 101_376,
        "warp_size": 32,
        "clock_rate": 2_407_000,
    },
    "rtx5070ti": {
        "name": "NVIDIA GeForce RTX 5070 Ti (nominal preset)",
        "major": 12,
        "minor": 0,
        "total_memory": 16 << 30,
        "multi_processor_count": 70,
        "L2_cache_size": 50_331_648,
        "max_threads_per_multi_processor": 1536,
        "shared_memory_per_block_optin": 101_376,
        "warp_size": 32,
        "clock_rate": 2_452_000,
    },
}

_PRESET_ALIASES = {
    "b200": "b200",
    "b300": "b300",
    "rtx6000pro": "rtx6000pro",
    "rtxpro6000": "rtx6000pro",
    "6000pro": "rtx6000pro",
    "rtx5090": "rtx5090",
    "5090": "rtx5090",
    "rtx5070ti": "rtx5070ti",
    "5070ti": "rtx5070ti",
}


def device_preset(name: str) -> dict[str, int | str]:
    """Return a nominal Blackwell device-record dict for CPU-only ``planning()`` / ``Trainer.plan_memory()``.

    Supported names: ``b200``, ``b300``, ``rtx6000pro``, ``rtx5090``, ``rtx5070ti`` (case- and hyphen-insensitive).
    """
    norm = "".join(ch for ch in str(name).lower() if ch.isalnum())
    key = _PRESET_ALIASES.get(norm)
    if key is None:
        supported = ", ".join(sorted(DEVICE_PRESETS))
        raise ValueError(f"unknown device preset {name!r}; expected one of: {supported}")
    return dict(DEVICE_PRESETS[key])


def _active_region_tag() -> str | None:
    from .. import cuda

    return cuda.current_graph_region()


def device_record():
    """The current GPU's properties as `planning()` takes them (needs CUDA: run it once where the GPU is, and keep the dict)."""
    from .. import cuda
    p = cuda.get_device_properties()
    return {k: getattr(p, k) for k in DEVICE_FIELDS}


class _Device:
    def __init__(self, d):
        missing = [k for k in DEVICE_FIELDS if k not in d]
        if missing:
            raise ValueError(f"the plan's device lacks {missing}")
        for k in DEVICE_FIELDS:
            setattr(self, k, d[k])

    def __repr__(self):
        return f"planned _DeviceProperties(name='{self.name}', major={self.major}, minor={self.minor})"


@dataclass
class Plan:
    device: _Device
    requests: list = field(default_factory=list)
    live_bytes: int = 0
    peak_bytes: int = 0
    pinned_bytes: int = 0
    _next: int = ADDRESS
    _streams: int = 0

    def _request(self, nbytes, shape, dtype):
        """Record a request; its storage, at a planned address (distinct, 512-byte aligned, never memory)."""
        r = Request(int(nbytes), tuple(shape), dtype.name, _site(), region=_active_region_tag())
        with _LOCK:
            self.requests.append(r)
            self.live_bytes += r.nbytes
            self.peak_bytes = max(self.peak_bytes, self.live_bytes)
            ptr, self._next = self._next, self._next + max(512, -(-r.nbytes // 512) * 512)
        st = PlannedStorage(ptr, r.nbytes)
        weakref.finalize(st, self._release, r)
        return st

    def _stream(self):
        """A stream made while planning: a distinct handle that is not a stream; waits and synchronization do nothing."""
        with _LOCK:
            self._streams += 1
            return _PlannedStream(ADDRESS - self._streams)

    def _release(self, r):
        with _LOCK:
            if r.live:
                r.live = False
                self.live_bytes -= r.nbytes

    def by_site(self, live_only=False):
        """{site: (requests, bytes)}, largest first."""
        out = {}
        for r in self.requests:
            if live_only and not r.live:
                continue
            n, b = out.get(r.site, (0, 0))
            out[r.site] = (n + 1, b + r.nbytes)
        return dict(sorted(out.items(), key=lambda kv: -kv[1][1]))

    def by_region(self, live_only=False):
        """{region_or_unlabeled: (requests, bytes)}, largest first."""
        out = {}
        for r in self.requests:
            if live_only and not r.live:
                continue
            tag = r.region or "<unlabeled>"
            n, b = out.get(tag, (0, 0))
            out[tag] = (n + 1, b + r.nbytes)
        return dict(sorted(out.items(), key=lambda kv: -kv[1][1]))

    def summary(self, *, reserve_bytes: int = 512 << 20) -> dict:
        """Structured summary of planned VRAM, headroom, and zero hidden CUDA graph pool bytes."""
        total = int(self.device.total_memory)
        usable = max(0, total - int(reserve_bytes))
        headroom = usable - int(self.peak_bytes)
        return {
            "device": self.device.name,
            "device_total_memory": total,
            "reserve_bytes": int(reserve_bytes),
            "peak_bytes": int(self.peak_bytes),
            "live_bytes": int(self.live_bytes),
            "pinned_bytes": int(self.pinned_bytes),
            "cuda_graph_private_pool_bytes": 0,
            "headroom_bytes": headroom,
            "fits": headroom >= 0,
            "requests": len(self.requests),
        }

    def explain(self, *, top: int = 10, reserve_bytes: int = 512 << 20) -> str:
        """Human- and agent-readable summary of planned VRAM by region and allocation site."""
        s = self.summary(reserve_bytes=reserve_bytes)
        status = "FITS" if s["fits"] else "OOM"
        lines = [
            f"MemoryPlan({s['device']}, {status})",
            f"  peak VRAM   : {s['peak_bytes']:,} B ({s['peak_bytes'] / (1 << 20):.3f} MiB) "
            f"| live={s['live_bytes']:,} B | pinned={s['pinned_bytes']:,} B "
            f"| cuda_graph_private_pool=0 B",
            f"  headroom    : {s['headroom_bytes']:,} B ({s['headroom_bytes'] / (1 << 30):.2f} GiB) "
            f"of {s['device_total_memory'] / (1 << 30):.2f} GiB (reserve={s['reserve_bytes'] >> 20} MiB)",
        ]
        by_reg = self.by_region()
        if any(k != "<unlabeled>" for k in by_reg):
            lines.append("  by region:")
            for reg, (cnt, nb) in list(by_reg.items())[: max(0, int(top))]:
                lines.append(f"    - {reg:<26s} {nb:>12,} B ({cnt} allocs)")
        by_s = self.by_site()
        if by_s:
            lines.append(f"  top sites (up to {min(top, len(by_s))}):")
            for site, (cnt, nb) in list(by_s.items())[: max(0, int(top))]:
                lines.append(f"    - {site:<42s} {nb:>12,} B ({cnt} allocs)")
        return "\n".join(lines)


class PlannedStorage:
    """The storage of a planned allocation: its planned address and size, and its host shadow (made at first use)."""
    __slots__ = ("ptr", "nbytes", "_shadow", "__weakref__")
    is_pinned = False

    def __init__(self, ptr, nbytes):
        self.ptr, self.nbytes, self._shadow = ptr, nbytes, None

    def shadow(self):
        if _PLAN is None:
            raise RuntimeError("a planned tensor used after its plan (it stands for memory that was never allocated)")
        if self._shadow is None:
            self._shadow = np.zeros(max(self.nbytes, 1), np.uint8)
        return self._shadow


class _PlannedStream:
    __slots__ = ("handle",)

    def __init__(self, handle):
        self.handle = handle

    def wait_stream(self, other):
        pass

    def wait_event(self, event):
        pass

    def synchronize(self):
        pass


def _site():
    f = sys._getframe(2)
    while f is not None and f.f_code.co_filename.startswith(_SLEEK_DIR):
        f = f.f_back
    if f is None:
        return "?"
    return f"{f.f_code.co_filename}:{f.f_lineno} {f.f_code.co_name}"


def active():
    """The plan being made, or None."""
    return _PLAN


@contextlib.contextmanager
def planning(device):
    """Plan the device memory of the code in the block (see the module's doc); `device`: the GPU's properties (a dict of
    DEVICE_FIELDS, from device_record()). Not reentrant."""
    global _PLAN
    if _PLAN is not None:
        raise RuntimeError("a memory plan is already being made")
    from .. import cuda
    if cuda.is_initialized():
        raise RuntimeError("CUDA is initialized in this process: a launch could take a planned address; plan first, or in a "
                           "process without a visible GPU")
    _PLAN = Plan(_Device(device))
    try:
        yield _PLAN
    finally:
        _PLAN = None
