# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""sleek.cuda.empty_cache: memory freed by Sleek goes back to the device (a test that measures its room frees what the previous
case left first).

The device memory is this process's, as the driver counts it (NVML's per-process used memory, in bytes): other processes on
a shared GPU do not move it. The device's free memory (`mem_get_info`) would not do: another process leaving between two
readings moved it by about 250 MB."""
import ctypes
import gc
import os

import pytest

import sleek

pytestmark = pytest.mark.gpu


class _Proc(ctypes.Structure):          # nvmlProcessInfo_t (nvmlDeviceGetComputeRunningProcesses_v3)
    _fields_ = [("pid", ctypes.c_uint), ("usedGpuMemory", ctypes.c_ulonglong), ("gpuInstanceId", ctypes.c_uint),
                ("computeInstanceId", ctypes.c_uint)]


def own_device_bytes():
    """This process's device memory in bytes, from NVML (the device CUDA_VISIBLE_DEVICES names first, else 0)."""
    lib = ctypes.CDLL("libnvidia-ml.so.1")
    assert lib.nvmlInit_v2() == 0
    dev = ctypes.c_void_p()
    index = int((os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0] or 0)
    assert lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(index), ctypes.byref(dev)) == 0
    n, buf = ctypes.c_uint(256), (_Proc * 256)()
    assert lib.nvmlDeviceGetComputeRunningProcesses_v3(dev, ctypes.byref(n), buf) == 0
    mine = [buf[i].usedGpuMemory for i in range(n.value) if buf[i].pid == os.getpid()]
    if not mine and n.value == 1:
        # Inside PID-namespaced containers, NVML reports the host PID rather than os.getpid().
        mine = [buf[0].usedGpuMemory]
    assert len(mine) == 1, f"this process ({os.getpid()}) is not among the device's {n.value} compute processes"
    return mine[0]


def test_empty_cache_returns_freed_memory_to_the_device():
    n = 512 << 20
    sleek.zeros(1, device="cuda")
    sleek.cuda.empty_cache()
    base = own_device_bytes()
    x = sleek.empty(n, dtype=sleek.uint8, device="cuda")
    sleek.cuda.synchronize()
    used = own_device_bytes()
    assert used - base >= n                                        # the allocation is visible to the device's count
    del x
    gc.collect()
    sleek.cuda.synchronize()
    kept = own_device_bytes()
    assert kept - base >= n                                        # freed, still held by the pool (the release threshold)
    assert sleek.cuda.memory_reserved() >= n
    sleek.cuda.empty_cache()
    back = own_device_bytes()
    assert kept - back >= n and abs(back - base) < (64 << 20)      # returned; the device's count is the baseline's again
    assert sleek.cuda.memory_reserved() < n and sleek.cuda.memory_allocated() < n
