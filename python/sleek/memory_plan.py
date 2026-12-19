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
_SLEEK_DIR = __file__.rsplit("/", 1)[0] + "/"
ADDRESS = 0xFA00_0000_0000      # planned addresses start here: above the device's virtual addresses, never dereferenced


@dataclass
class Request:
    nbytes: int
    shape: tuple
    dtype: str
    site: str                       # "file:line function" of the first caller outside Sleek
    live: bool = True


DEVICE_FIELDS = ("name", "major", "minor", "total_memory", "multi_processor_count", "L2_cache_size",
                 "max_threads_per_multi_processor", "shared_memory_per_block_optin", "warp_size", "clock_rate")


def device_record():
    """The current GPU's properties as `planning()` takes them (needs CUDA: run it once where the GPU is, and keep the dict)."""
    from . import cuda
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
        r = Request(int(nbytes), tuple(shape), dtype.name, _site())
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
    from . import cuda
    if cuda.is_initialized():
        raise RuntimeError("CUDA is initialized in this process: a launch could take a planned address; plan first, or in a "
                           "process without a visible GPU")
    _PLAN = Plan(_Device(device))
    try:
        yield _PLAN
    finally:
        _PLAN = None
