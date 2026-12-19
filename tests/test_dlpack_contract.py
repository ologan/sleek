# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Torch-free DLPack 1.0+ contract and misuse tests."""
from __future__ import annotations

import ctypes

import numpy as np
import pytest

import sleek


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLPackVersion(ctypes.Structure):
    _fields_ = [("major", ctypes.c_uint32), ("minor", ctypes.c_uint32)]


class _DLManagedTensorVersioned(ctypes.Structure):
    _fields_ = [
        ("version", _DLPackVersion),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
        ("flags", ctypes.c_uint64),
        ("dl_tensor", _DLTensor),
    ]


def _peek_versioned_flags(cap) -> int:
    ctypes.pythonapi.PyCapsule_GetPointer.restype = ctypes.c_void_p
    ctypes.pythonapi.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    ptr = ctypes.pythonapi.PyCapsule_GetPointer(cap, b"dltensor_versioned")
    assert ptr, "expected dltensor_versioned capsule"
    mt = ctypes.cast(ptr, ctypes.POINTER(_DLManagedTensorVersioned)).contents
    return int(mt.flags)


def test_numpy_dlpack_roundtrip_and_readonly():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    t = sleek.from_dlpack(a)
    assert not t.is_readonly
    assert t.data_ptr() == a.__array_interface__["data"][0]
    back = np.from_dlpack(t)
    assert back.__array_interface__["data"][0] == t.data_ptr()
    assert np.array_equal(back, a)

    # Read-only NumPy array -> read-only Sleek tensor -> mutating refused + READ_ONLY flag exported
    ro = a.copy()
    ro.flags.writeable = False
    t_ro = sleek.from_dlpack(ro)
    assert t_ro.is_readonly
    assert t_ro[1:].is_readonly  # view preserves read_only
    with pytest.raises(ValueError, match="read-only"):
        t_ro.zero_()
    with pytest.raises(ValueError, match="read-only"):
        t_ro.fill_(1.0)
    with pytest.raises(ValueError, match="read-only"):
        t_ro.copy_(t)

    cap = t_ro.__dlpack__(max_version=(1, 3))
    flags = _peek_versioned_flags(cap)
    assert flags & 1, f"expected DLPACK_FLAG_BITMASK_READ_ONLY (1), got {flags}"
    # Consuming capsule cleans up
    t2 = sleek.from_dlpack(cap)
    assert t2.is_readonly

    # Legacy DLPack (max_version=None or < 1.0): writable succeeds, read-only refuses (matching NumPy) unless copy=True
    cap_legacy_w = t.__dlpack__()
    t_lw = sleek.from_dlpack(cap_legacy_w)
    assert t_lw.data_ptr() == t.data_ptr() and not t_lw.is_readonly
    with pytest.raises(BufferError, match="legacy DLPack"):
        t_ro.__dlpack__()
    with pytest.raises(BufferError, match="legacy DLPack"):
        t_ro.__dlpack__(max_version=(0, 8))
    cap_legacy_copy = t_ro.__dlpack__(copy=True)
    t_lc = sleek.from_dlpack(cap_legacy_copy)
    assert t_lc.data_ptr() != t_ro.data_ptr() and not t_lc.is_readonly
    t_lc.zero_()


def test_dlpack_copy_and_is_copied_flag():
    a = sleek.from_numpy(np.arange(8, dtype=np.int32))
    cap = a.__dlpack__(max_version=(1, 3), copy=True)
    flags = _peek_versioned_flags(cap)
    assert flags & 2, f"expected DLPACK_FLAG_BITMASK_IS_COPIED (2), got {flags}"
    b = sleek.from_dlpack(cap)
    assert b.data_ptr() != a.data_ptr()
    assert b.tolist() == a.tolist()

    # copy=True on read-only tensor yields a writable copy (IS_COPIED=1, READ_ONLY=0)
    ro_np = np.arange(8, dtype=np.int32)
    ro_np.flags.writeable = False
    t_ro = sleek.from_dlpack(ro_np)
    cap_c = t_ro.__dlpack__(max_version=(1, 3), copy=True)
    fl_c = _peek_versioned_flags(cap_c)
    assert (fl_c & 2) and not (fl_c & 1)
    b_w = sleek.from_dlpack(cap_c)
    assert not b_w.is_readonly
    b_w.zero_()


def test_dlpack_dl_device_validation_cpu():
    a = sleek.from_numpy(np.arange(4, dtype=np.float32))
    assert a.__dlpack_device__() == (1, 0)
    # Cross-device with copy=False must raise BufferError
    with pytest.raises(BufferError):
        a.__dlpack__(max_version=(1, 3), dl_device=(2, 0), copy=False)
    # Unsupported device id raises BufferError
    with pytest.raises(BufferError):
        a.__dlpack__(max_version=(1, 3), dl_device=(2, 1))
    # Same device with copy=False succeeds zero-copy
    cap = a.__dlpack__(max_version=(1, 3), dl_device=(1, 0), copy=False)
    b = sleek.from_dlpack(cap)
    assert b.data_ptr() == a.data_ptr()


def test_dlpack_canonical_fp4_import():
    """DLPack 1.3 canonical FP4 (code=17, bits=4, lanes=1) imports into float4_e2m1fn_x2."""
    raw = (ctypes.c_uint8 * 8)(*range(8))
    shape = (ctypes.c_int64 * 2)(2, 8)    # 2x8 4-bit elements = 2x4 packed bytes
    strides = (ctypes.c_int64 * 2)(8, 1)
    mt = _DLManagedTensorVersioned()
    mt.version = _DLPackVersion(1, 3)
    mt.manager_ctx = None
    mt.deleter = None
    mt.flags = 1  # READ_ONLY
    mt.dl_tensor.data = ctypes.addressof(raw)
    mt.dl_tensor.device = _DLDevice(1, 0)
    mt.dl_tensor.ndim = 2
    mt.dl_tensor.dtype = _DLDataType(17, 4, 1)
    mt.dl_tensor.shape = shape
    mt.dl_tensor.strides = strides
    mt.dl_tensor.byte_offset = 0

    ctypes.pythonapi.PyCapsule_New.restype = ctypes.py_object
    ctypes.pythonapi.PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    cap = ctypes.pythonapi.PyCapsule_New(ctypes.addressof(mt), b"dltensor_versioned", None)
    t = sleek.from_dlpack(cap)
    assert t.dtype is sleek.float4_e2m1fn_x2
    assert t.shape == (2, 4)
    assert t.is_readonly
    assert list(t.numpy().reshape(-1)) == list(range(8))


@pytest.mark.gpu
def test_dlpack_cuda_stream_none_and_per_thread_and_readonly():
    # Regression test for stream=None (legacy default stream) and stream=2 (per-thread default stream)
    s = sleek.cuda.Stream()
    with sleek.cuda.stream(s):
        x = sleek.full((1 << 20,), 3.0, dtype=sleek.float32, device="cuda")
        # stream=None MUST synchronize legacy default stream against `s`
        cap_none = x.__dlpack__(stream=None, max_version=(1, 3))
        # stream=2 MUST use per-thread default stream (not fail or alias 0)
        cap_ptds = x.__dlpack__(stream=2, max_version=(1, 3))
        # stream=-1 explicitly skips sync
        cap_nosync = x.__dlpack__(stream=-1, max_version=(1, 3))
    y_none = sleek.from_dlpack(cap_none)
    y_ptds = sleek.from_dlpack(cap_ptds)
    y_nosync = sleek.from_dlpack(cap_nosync)
    assert y_none.data_ptr() == x.data_ptr()
    assert y_ptds.data_ptr() == x.data_ptr()
    assert y_nosync.data_ptr() == x.data_ptr()
    sleek.cuda.synchronize()
    assert float(y_none.cpu().numpy()[0]) == 3.0

    # Cross-device export via dl_device=(1, 0) copies CUDA -> CPU with IS_COPIED flag
    cap_cpu = x.__dlpack__(max_version=(1, 3), dl_device=(1, 0))
    assert _peek_versioned_flags(cap_cpu) & 2
    x_cpu = sleek.from_dlpack(cap_cpu)
    assert not x_cpu.is_cuda and float(x_cpu.numpy()[0]) == 3.0

    # Pinned host memory exports as kDLCUDAHost (3, 0) and accepts dl_device=(1, 0) zero-copy
    pin = sleek.empty((16,), dtype=sleek.float32, device="cpu", pin_memory=True)
    pin.fill_(7.0)
    assert pin.__dlpack_device__() == (3, 0)
    cap_pin = pin.__dlpack__(max_version=(1, 3))
    pin2 = sleek.from_dlpack(cap_pin)
    assert pin2.data_ptr() == pin.data_ptr()

    # CUDA read-only enforcement
    ro_cap = x.__dlpack__(max_version=(1, 3))
    # Mark flags |= READ_ONLY on the exported capsule before importing to simulate a read-only CUDA producer
    ctypes.pythonapi.PyCapsule_GetPointer.restype = ctypes.c_void_p
    ctypes.pythonapi.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    ptr = ctypes.pythonapi.PyCapsule_GetPointer(ro_cap, b"dltensor_versioned")
    ctypes.cast(ptr, ctypes.POINTER(_DLManagedTensorVersioned)).contents.flags |= 1
    x_ro = sleek.from_dlpack(ro_cap)
    assert x_ro.is_readonly
    with pytest.raises(ValueError, match="read-only"):
        x_ro.zero_()
    with pytest.raises(BufferError, match="legacy DLPack"):
        x_ro.__dlpack__()
    cap_ro_legacy_copy = x_ro.__dlpack__(copy=True)
    x_ro_cp = sleek.from_dlpack(cap_ro_legacy_copy)
    assert not x_ro_cp.is_readonly and x_ro_cp.data_ptr() != x_ro.data_ptr()
