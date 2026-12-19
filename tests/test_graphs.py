# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CUDA graphs: at least 100 launches of a small kernel captured on one stream and on two (fork and join by
events, as a training step's overlap does); replay equals eager bit for bit; nothing is allocated during capture or replay."""
import numpy as np
import pytest

import sleek

from _kernels import N, axpy

pytestmark = pytest.mark.gpu


def native_allocs():
    return sleek._native.memory_stats()["allocations"]


def inputs():
    rng = np.random.default_rng(1)
    x = sleek.from_numpy(rng.standard_normal(N).astype(np.float32)).to("cuda")
    y0 = rng.standard_normal(N).astype(np.float32)
    return x, y0


def eager(f, x, y0, launches, a=0.999):
    y = sleek.from_numpy(y0.copy()).to("cuda")
    for _ in range(launches):
        f(x, y, a)
    return y.cpu().numpy()


def test_one_stream_100_launches():
    f = axpy()
    x, y0 = inputs()
    want = eager(f, x, y0, 128)
    y = sleek.from_numpy(y0.copy()).to("cuda")
    g = sleek.cuda.CUDAGraph()
    n0 = native_allocs()
    with sleek.cuda.graph(g):
        for _ in range(128):
            f(x, y, 0.999)
    assert g.nodes == 128
    assert native_allocs() == n0
    y.copy_(sleek.from_numpy(y0.copy()))  # capture did not run the kernels: restore the input anyway
    g.replay()
    sleek.cuda.synchronize()
    assert native_allocs() == n0
    assert np.array_equal(y.cpu().numpy(), want)
    # replays accumulate exactly like eager launches
    g.replay()
    sleek.cuda.synchronize()
    assert np.array_equal(y.cpu().numpy(), eager(f, x, y0, 256))


def test_two_streams_fork_join():
    """64 launches on the capture stream, 64 on a side stream forked and joined by events, as in
    a backward overlap: side work reads x and writes z; the main branch writes y; then main adds z into y."""
    f = axpy()
    x, y0 = inputs()
    side = sleek.cuda.Stream()
    ev_fork, ev_join = sleek.cuda.Event(), sleek.cuda.Event()

    def step(y, z):
        ev_fork.record()
        ev_fork.wait(side)
        with sleek.cuda.stream(side):
            for _ in range(64):
                f(x, z, 0.5)
            ev_join.record()
        for _ in range(64):
            f(x, y, 0.999)
        ev_join.wait()
        f(z, y, 1.0)

    ye = sleek.from_numpy(y0.copy()).to("cuda")
    ze = sleek.zeros(N, device="cuda")
    step(ye, ze)
    sleek.cuda.synchronize()
    want = ye.cpu().numpy()

    y = sleek.from_numpy(y0.copy()).to("cuda")
    z = sleek.zeros(N, device="cuda")
    cap = sleek.cuda.Stream()
    cap.wait_stream(sleek.cuda.current_stream())
    g = sleek.cuda.CUDAGraph()
    n0 = native_allocs()
    with sleek.cuda.graph(g, stream=cap):
        step(y, z)
    sleek.cuda.current_stream().wait_stream(cap)
    assert g.nodes >= 129
    g.replay()
    sleek.cuda.synchronize()
    assert native_allocs() == n0
    assert np.array_equal(y.cpu().numpy(), want)


def test_replay_on_current_stream():
    f = axpy()
    x, y0 = inputs()
    y = sleek.from_numpy(y0.copy()).to("cuda")
    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g):
        f(x, y, 0.5)
    s = sleek.cuda.Stream()
    with sleek.cuda.stream(s):
        g.replay()
    s.synchronize()
    assert np.array_equal(y.cpu().numpy(), eager(f, x, y0, 1, 0.5))


def test_capture_refuses_allocation_and_defers_frees():
    g = sleek.cuda.CUDAGraph()
    tmp = sleek.zeros(1024, device="cuda")
    import pytest
    with pytest.raises(sleek.CaptureError):
        with sleek.cuda.graph(g):
            del tmp  # a free during capture is deferred, not captured
            sleek.empty(16, device="cuda")
    st = sleek._native.memory_stats()
    assert st["captures_active"] == 0 and st["deferred_frees"] == 0


def _live():
    return sleek.cuda.memory_allocated()


def test_graph_keeps_its_buffers():
    """Drop every user reference to the tensors a graph's kernels, copies and fills touch, and to the
    PreparedCalls it launched; replay still gives eager's bits; dropping the graph then releases the memory."""
    f = axpy()
    rng = np.random.default_rng(5)
    x0 = rng.standard_normal(N).astype(np.float32)
    y0 = rng.standard_normal(N).astype(np.float32)
    # eager reference: copy x into a scratch tensor, fill the bias, three axpys (direct, prepared, direct)
    xe, ye, be = (sleek.from_numpy(a.copy()).to("cuda") for a in (x0, y0, np.zeros(N, np.float32)))
    sc = sleek.empty(N, device="cuda")
    sc.copy_(xe)
    be.fill_(0.25)
    f(sc, ye, 0.5)
    f(be, ye, 1.0)
    f(sc, ye, 2.0)
    sleek.cuda.synchronize()
    want = ye.cpu().numpy()
    del xe, ye, be, sc

    sleek.cuda.synchronize()
    live0 = _live()
    x, y, b = (sleek.from_numpy(a.copy()).to("cuda") for a in (x0, y0, np.zeros(N, np.float32)))
    sc = sleek.empty(N, device="cuda")
    out = sleek.empty(N, device="cuda")
    p = sleek.PreparedCall(f, b, y, 1.0)
    s = sleek.cuda.Stream()
    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g, stream=s):
        sc.copy_(x)           # Sleek's own copy
        b.fill_(0.25)        # Sleek's own fill
        f(sc, y, 0.5)         # a kernel handed Sleek tensors (the DLPack exchange table)
        p()                   # a PreparedCall
        f(sc, y, 2.0)
        out.copy_(y)
    assert g._g.kept >= 6     # x, sc, b, y, out and the PreparedCall
    held = _live() - live0
    assert held >= 5 * N * 4
    # drop every user reference; a fresh allocation of the same size must not reuse the graph's memory
    del x, b, sc, y, p
    import gc
    gc.collect()
    junk = [sleek.full((N,), 7.0, device="cuda") for _ in range(8)]
    sleek.cuda.synchronize()
    g.replay()
    sleek.cuda.synchronize()
    assert np.array_equal(out.cpu().numpy(), want)
    for t in junk:
        assert np.all(t.cpu().numpy() == 7.0)
    del junk, out, t
    gc.collect()
    sleek.cuda.synchronize()
    assert _live() - live0 == held            # the graph holds all five, out included (its copy is captured)
    del g
    gc.collect()
    sleek.cuda.synchronize()
    assert _live() == live0                   # dropping the graph released everything it kept


def test_event_is_lazy_like_torch():
    """Constructing an event touches no CUDA (torch's events are created on first record); waiting on or
    synchronising one that was never recorded does nothing."""
    import subprocess
    import sys
    code = ("import sleek; e = sleek.cuda.Event(enable_timing=True); e.wait(); e.synchronize(); "
            "assert not sleek.cuda.is_initialized(); print('ok')")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin"})
    assert r.stdout.strip() == "ok", r.stderr
    a, b = sleek.cuda.Event(enable_timing=True), sleek.cuda.Event(enable_timing=True)
    a.record()
    b.record()
    b.synchronize()
    assert a.elapsed_time(b) >= 0


def test_pinned_free_during_capture_is_deferred():
    """Dropping a page-locked host tensor while a graph captures must not invalidate the capture (cuMemFreeHost
    synchronises): its free waits for the capture's end, like device frees (found with a GC'd pinned ring)."""
    import gc
    f = axpy()
    x, y0 = inputs()
    y = sleek.from_numpy(y0.copy()).to("cuda")
    pinned = sleek.empty(4096, dtype=sleek.float32, device="cpu", pin_memory=True)
    before = sleek._native.memory_stats()["pinned"]
    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g):
        f(x, y, 0.5)
        del pinned
        gc.collect()
    assert sleek._native.memory_stats()["pinned"] == before - 4096 * 4
    assert sleek._native.memory_stats()["deferred_frees"] == 0
    g.replay()
    sleek.cuda.synchronize()


def test_stream_handle_as_torch_spells_it():
    s = sleek.cuda.Stream()
    assert isinstance(s.cuda_stream, int) and s.cuda_stream == s._s.handle != 0
    assert sleek.cuda.current_stream().cuda_stream == 0 == sleek.cuda.current_stream_handle()
    w = sleek.cuda.Stream(handle=s.cuda_stream)
    assert w == s
    with sleek.cuda.stream(w):
        assert sleek.cuda.current_stream_handle() == s.cuda_stream == sleek.cuda.current_stream().cuda_stream
        assert sleek.cuda.current_stream() == s
    assert sleek.cuda.current_stream_handle() == 0


def test_default_stream_device_and_event_query():
    """torch's names: the legacy default stream, the one device, and an event's completion query."""
    import pytest
    assert sleek.cuda.default_stream().cuda_stream == 0 and sleek.cuda.current_device() == 0
    sleek.cuda.set_device(0)
    sleek.cuda.set_device("cuda:0")
    with pytest.raises(ValueError):
        sleek.cuda.set_device(1)
    e = sleek.cuda.Event()
    assert e.query()                  # never recorded
    e.record()
    e.synchronize()
    assert e.query()


def test_a_capture_ends_only_on_the_thread_that_began_it():
    """What a capture must keep alive is noted on the capturing thread. `end()`
    on another thread took that thread's empty list instead: the graph kept nothing (a replay could read freed memory) and the
    first thread stayed marked as capturing. It raises now and leaves the capture as it was; ended on its own thread, the
    graph keeps its tensors and replays as eager."""
    import gc
    import threading
    f = axpy()
    x, y0 = inputs()
    want = eager(f, x, y0, 1, a=0.5)
    y = sleek.from_numpy(y0.copy()).to("cuda")
    s = sleek.cuda.Stream()
    g = sleek.cuda.CUDAGraph()
    sleek.cuda.synchronize()
    prev = s._s.set_current()
    errors = []

    def end_elsewhere():
        try:
            g._capture_end()
        except RuntimeError as e:
            errors.append(str(e))
    try:
        g._capture_begin(s, "relaxed")      # (relaxed: the other thread may call the driver during the capture)
        f(x, y, 0.5)
        t = threading.Thread(target=end_elsewhere)
        t.start()
        t.join()
        assert errors and "thread that began it" in errors[0], errors
        assert g._g.capturing and sleek._capture.depth == 1
        g._capture_end()
    finally:
        prev.set_current()
    assert not g._g.capturing and sleek._capture.depth == 0
    assert g._g.kept >= 2                    # x and y, handed to the kernel during the capture
    y.copy_(sleek.from_numpy(y0.copy()).to("cuda"))
    del x
    gc.collect()
    sleek.cuda.synchronize()
    g.replay()
    sleek.cuda.synchronize()
    assert np.array_equal(y.cpu().numpy(), want)
