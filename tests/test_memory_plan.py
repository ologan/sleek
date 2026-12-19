# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""sleek.memory_plan: device memory planned before any allocation. Host only: nothing here touches CUDA."""
import gc

import numpy as np
import pytest

import sleek
import sleek._tensor
import sleek.cuda
from sleek import memory_plan

DEVICE = {"name": "a planned GPU", "major": 12, "minor": 0, "total_memory": 16 << 30, "multi_processor_count": 70,
          "L2_cache_size": 48 << 20, "max_threads_per_multi_processor": 1536, "shared_memory_per_block_optin": 101376,
          "warp_size": 32, "clock_rate": 2482000}


@pytest.fixture(autouse=True)
def no_cuda(monkeypatch):
    """A plan never initializes CUDA; these tests prove it by making every native CUDA entry fail."""
    def refuse(*a, **k):
        raise AssertionError("a CUDA call while planning")
    for name in ("device_storage", "pinned_storage", "device_attribute", "device_name", "total_memory", "Stream"):
        monkeypatch.setattr(sleek._tensor._native, name, refuse, raising=False)
    monkeypatch.setattr(sleek.cuda, "is_initialized", lambda: False)


def test_requests_are_recorded_with_their_lifetimes_and_the_peak():
    with memory_plan.planning(DEVICE) as plan:
        a = sleek.empty(1000, dtype=sleek.float32, device="cuda")          # 4000 B
        b = sleek.zeros(256, 4, dtype=sleek.bfloat16, device="cuda")       # 2048 B
        assert (plan.live_bytes, plan.peak_bytes) == (6048, 6048)
        del a
        gc.collect()
        c = sleek.empty(10, dtype=sleek.int64, device="cuda")              # 80 B
        assert (plan.live_bytes, plan.peak_bytes) == (2128, 6048)
    assert [(r.nbytes, r.shape, r.dtype, r.live) for r in plan.requests] == [
        (4000, (1000,), "float32", False), (2048, (256, 4), "bfloat16", True), (80, (10,), "int64", True)]
    assert all(r.site.split(":")[0].endswith("test_memory_plan.py") for r in plan.requests)   # the caller, not Sleek
    assert list(plan.by_site(live_only=True).values()) == [(1, 2048), (1, 80)]          # by caller line, largest first
    del b, c


def test_planned_tensors_look_like_cuda_tensors_at_distinct_addresses():
    with memory_plan.planning(DEVICE):
        a = sleek.empty(100, 8, dtype=sleek.float32, device="cuda")
        b = sleek.empty(3, dtype=sleek.float32, device="cuda")
        assert a.is_cuda and a.device.type == "cuda" and a.data_ptr() != b.data_ptr()
        assert a.data_ptr() >= memory_plan.ADDRESS and a.data_ptr() % 512 == 0
        v = a[10:20]
        assert v.data_ptr() == a.data_ptr() + 10 * 8 * 4 and v._storage_offset() == 80  # offsets as a real allocation's
        assert a.to("cuda") is a                                                        # no copy, as on a real tensor
        assert a.clone().data_ptr() not in (a.data_ptr(), b.data_ptr())                 # a new planned allocation
        assert sleek.empty_like(b).is_cuda


def test_copies_and_fills_act_on_a_host_shadow():
    with memory_plan.planning(DEVICE) as plan:
        host = sleek.tensor(np.arange(12, dtype=np.float32).reshape(3, 4))
        d = sleek.empty(3, 4, dtype=sleek.float32, device="cuda")
        d.copy_(host)
        d[1].fill_(7.0)
        e = d.clone()                                                      # planned to planned
        assert e.cpu().numpy().tolist() == [[0, 1, 2, 3], [7, 7, 7, 7], [8, 9, 10, 11]]
        assert sleek.zeros(2, device="cuda").cpu().numpy().tolist() == [0, 0]
        assert plan.peak_bytes == 2 * 48 + 8                              # d, e and the zeros; the host tensor is not planned


def test_a_planned_tensor_is_never_exported_and_raises_after_its_plan():
    with memory_plan.planning(DEVICE):
        t = sleek.empty(4, device="cuda")
        with pytest.raises(BufferError):
            t.__dlpack__()
        with pytest.raises(BufferError):
            t.__dlpack_device__()
    with pytest.raises(RuntimeError, match="after its plan"):
        t.cpu()


def test_the_device_is_the_plans_and_nothing_is_cached():
    with memory_plan.planning(DEVICE):
        assert sleek.cuda.get_device_capability() == (12, 0)
        assert sleek.cuda.get_device_properties().L2_cache_size == 48 << 20
        s = sleek.cuda.Stream()
        s.wait_stream(s)
        assert s.cuda_stream != sleek.cuda.Stream().cuda_stream
        pinned = sleek.zeros(6, dtype=sleek.float32).pin_memory()
        assert not pinned.is_cuda
    assert sleek.cuda._device_properties.cache_info().currsize == 0
    with pytest.raises(ValueError, match="lacks"):
        with memory_plan.planning({"name": "x"}):
            pass


def test_a_plan_is_refused_once_cuda_is_initialized(monkeypatch):
    monkeypatch.setattr(sleek.cuda, "is_initialized", lambda: True)
    with pytest.raises(RuntimeError, match="CUDA is initialized"):
        with memory_plan.planning(DEVICE):
            pass
    assert memory_plan.active() is None
