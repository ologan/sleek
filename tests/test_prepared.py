# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""`sleek.PreparedCall`: bound once, launched many times on the current stream; same bits as direct calls."""
import numpy as np
import pytest

import sleek

from _kernels import N, axpy

pytestmark = pytest.mark.gpu


def test_prepared_equals_direct_and_follows_the_current_stream():
    f = axpy()
    rng = np.random.default_rng(2)
    x = sleek.from_numpy(rng.standard_normal(N).astype(np.float32)).to("cuda")
    y0 = rng.standard_normal(N).astype(np.float32)
    yd = sleek.from_numpy(y0.copy()).to("cuda")
    yp = sleek.from_numpy(y0.copy()).to("cuda")
    p = sleek.PreparedCall(f, x, yp, 0.75)
    s = sleek.cuda.Stream()
    for _ in range(50):
        f(x, yd, 0.75)
    with sleek.cuda.stream(s):
        for _ in range(50):
            p()
    s.synchronize()
    sleek.cuda.synchronize()
    assert np.array_equal(yd.cpu().numpy(), yp.cpu().numpy()) and p.launches == 50
    # captured like any launch
    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g):
        p()
    g.replay()
    sleek.cuda.synchronize()
    f(x, yd, 0.75)
    sleek.cuda.synchronize()
    assert np.array_equal(yd.cpu().numpy(), yp.cpu().numpy())


def test_prepared_plain_python_callable():
    seen = []
    p = sleek.PreparedCall(lambda a, b: seen.append(a + b), 1, 2)
    p()
    p()
    assert seen == [3, 3]


def test_stream_hook_detected_and_used(monkeypatch):
    """PreparedCall's launch stream goes through a private TVM-FFI function. It is checked once (set,
    get) and a missing hook fails with a clear message; during a call TVM-FFI's environment stream is Sleek's
    current stream, and the previous one is restored afterwards."""
    import pytest
    import tvm_ffi

    from sleek import _prepared

    seen = []
    probe = tvm_ffi.convert(lambda: seen.append(tvm_ffi.core._env_get_current_stream(2, 0)))
    s = sleek.cuda.Stream()
    before = tvm_ffi.core._env_get_current_stream(2, 0)
    p = sleek.PreparedCall(probe)
    with sleek.cuda.stream(s):
        p()
    p()
    assert seen == [s._s.handle, sleek.cuda.current_stream()._s.handle]
    assert tvm_ffi.core._env_get_current_stream(2, 0) == before

    monkeypatch.setattr(_prepared, "_hook", None)
    monkeypatch.delattr(tvm_ffi.core, "_env_set_current_stream")
    with pytest.raises(RuntimeError, match="environment-stream hook"):
        sleek.PreparedCall(probe)
