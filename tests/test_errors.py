# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Every documented failure raises what the docstrings say."""
import numpy as np
import pytest

import sleek

pytestmark = pytest.mark.gpu


def test_no_kernel_cases():
    d = sleek.zeros(4, 6, device="cuda")
    with pytest.raises(sleek.NoKernelError):
        d.to(sleek.float64)                       # dtype change on the device
    with pytest.raises(sleek.NoKernelError):
        d.T.reshape(-1)                           # reshape that would copy a device tensor
    with pytest.raises(sleek.NoKernelError):
        d.T.contiguous()                          # strided device copy, not 2-D pitched
    with pytest.raises(sleek.NoKernelError):
        sleek.zeros(4, dtype=sleek.int64, device="cuda")[::2].fill_(5)   # strided 8-byte fill
    with pytest.raises(sleek.NoKernelError):
        sleek.zeros(4, dtype=sleek.float8_e4m3fn, device="cuda").fill_(1.0)  # no FP8 encoder
    with pytest.raises(sleek.NoKernelError):
        d[sleek.tensor([0, 1])]                   # advanced indexing
    assert issubclass(sleek.NoKernelError, RuntimeError)


def test_type_value_index_errors():
    d = sleek.zeros(4, 6, device="cuda")
    with pytest.raises(TypeError):
        d.numpy()                                 # as torch: copy to the host first
    with pytest.raises(TypeError):
        d.copy_(np.zeros((4, 6)))
    with pytest.raises(ValueError):
        d.copy_(sleek.zeros(3, 6, device="cuda"))  # no broadcasting (one-element sources fill)
    with pytest.raises(IndexError):
        d[4]
    with pytest.raises(IndexError):
        d[0, 0, 0]
    with pytest.raises(RuntimeError):
        d.view(5, 5)
    with pytest.raises(RuntimeError):
        d.item()
    with pytest.raises(ValueError):
        sleek.device("cuda:1")
    with pytest.raises(TypeError):
        sleek.tensor([1.0], dtype=sleek.bfloat16)  # no NumPy type for BF16: build the bits explicitly


def test_cuda_errors():
    with pytest.raises(sleek.OutOfMemoryError) as e:
        sleek.empty(1 << 46, dtype=sleek.uint8, device="cuda")   # 64 TiB
    assert isinstance(e.value, sleek.CudaError) and e.value.args[1] == "CUDA_ERROR_OUT_OF_MEMORY"
    with pytest.raises(sleek.CaptureError):
        with sleek.cuda.graph(sleek.cuda.CUDAGraph()):
            sleek.zeros(8, device="cuda")
    with pytest.raises(ValueError):
        sleek._native.Graph().begin(sleek._native.Stream.external(0))   # legacy stream cannot be captured
    g = sleek.cuda.CUDAGraph()
    with pytest.raises(RuntimeError):
        g.replay()                                # not captured


_ALLOC_PROBE = r'''
import ctypes, json, sleek

class DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]

class DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]

class DLTensor(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("device", DLDevice), ("ndim", ctypes.c_int32), ("dtype", DLDataType),
                ("shape", ctypes.POINTER(ctypes.c_int64)), ("strides", ctypes.POINTER(ctypes.c_int64)), ("byte_offset", ctypes.c_uint64)]

get = ctypes.pythonapi.PyCapsule_GetPointer
get.restype, get.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
api = get(sleek.Tensor.__dlpack_c_exchange_api__, b"dlpack_exchange_api")
SetError = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p)
Alloc = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.POINTER(DLTensor), ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, SetError)
alloc = Alloc(ctypes.c_void_p.from_address(api + 16).value)     # (after the header: a DLPack version and a pointer)
out = {}
for case, device, ndim in (("cpu", 1, 1), ("panic", 2, -1)):
    errors = []
    cb = SetError(lambda ctx, kind, msg: errors.append([kind.decode(), msg.decode()]))
    shape = (ctypes.c_int64 * 1)(4)
    t = DLTensor(None, DLDevice(device, 0), ndim, DLDataType(2, 32, 1), shape, None, 0)
    res = ctypes.c_void_p()
    out[case] = {"rc": alloc(ctypes.byref(t), ctypes.byref(res), None, cb), "errors": errors}
print(json.dumps(out))
'''


def test_the_allocator_reports_a_panic_through_set_error():
    """The DLPack exchange table's allocator once caught a panic and returned
    -1 without calling `set_error`, so its caller (TVM-FFI) saw a failure with no message. A prototype with a negative ndim makes it
    panic before any CUDA call; the message is set now, as for its ordinary errors. CPU only, in a fresh process."""
    import json
    import os
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-c", _ALLOC_PROBE], capture_output=True, text=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["cpu"] == {"rc": -1, "errors": [["RuntimeError", "sleek allocates CUDA tensors only"]]}
    assert out["panic"]["rc"] == -1 and len(out["panic"]["errors"]) == 1, out
    assert out["panic"]["errors"][0][0] == "RuntimeError" and "panic" in out["panic"]["errors"][0][1]
