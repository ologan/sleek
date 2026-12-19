# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Lifetime: create and destroy 100,000 tensors and views without growth (device memory, pinned memory, Python
objects)."""
import gc
import tracemalloc

import pytest

import sleek

pytestmark = pytest.mark.gpu


def stats():
    s = sleek._native.memory_stats()
    return s["allocated"], s["pinned"]


def test_100k_tensors_and_views():
    sleek.zeros(1, device="cuda")
    sleek.cuda.synchronize()
    gc.collect()
    base = stats()
    tracemalloc.start()
    snap0 = tracemalloc.take_snapshot()
    for i in range(100_000):
        t = sleek.empty(64, dtype=sleek.float32, device="cuda")
        v = t[8:].view(8, 7)[1:, ::2].T
        w = t.view(sleek.int32).unsqueeze(0)
        if i % 1000 == 0:
            h = sleek.empty(32, dtype=sleek.int64, pin_memory=True)
            del h
        del t, v, w
    sleek.cuda.synchronize()
    gc.collect()
    snap1 = tracemalloc.take_snapshot()
    tracemalloc.stop()
    assert stats() == base
    grown = sum(s.size_diff for s in snap1.compare_to(snap0, "filename"))
    assert grown < 256 * 1024, f"Python memory grew by {grown} bytes"
    st = sleek._native.memory_stats()
    assert st["allocations"] - st["frees"] >= 0


def test_views_keep_storage_alive():
    t = sleek.full((1000,), 3.0, device="cuda")
    v = t[500:]
    ptr = v.data_ptr()
    del t
    gc.collect()
    assert v.data_ptr() == ptr and v.tolist()[0] == 3.0
    h = sleek.empty(10, pin_memory=True)
    a = h.numpy()
    del h
    gc.collect()
    a[:] = 1.0  # the array keeps the pinned buffer alive
    assert float(a.sum()) == 10.0
