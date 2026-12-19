# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Real torch beside Sleek: zero-copy DLPack both ways, stream ordering, release in any order."""
import numpy as np
import pytest

import sleek

from conftest import needs_torch

pytestmark = [needs_torch, pytest.mark.gpu]
torch = pytest.importorskip("torch")


def test_torch_to_sleek_zero_copy():
    t = torch.arange(12, dtype=torch.float32, device="cuda").view(3, 4)[:, 1:]
    s = sleek.from_dlpack(t)
    assert s.data_ptr() == t.data_ptr() and s.shape == tuple(t.shape) and s.stride() == t.stride()
    t.add_(100)
    torch.cuda.synchronize()
    assert s.tolist() == t.tolist()          # the same memory
    del t
    assert s.tolist()[0][0] == 101.0         # Sleek keeps torch's memory alive


def test_sleek_to_torch_zero_copy():
    s = sleek.full((4, 5), 2.0, dtype=sleek.bfloat16, device="cuda")
    t = torch.from_dlpack(s[1:, 2:])
    assert t.data_ptr() == s[1:, 2:].data_ptr() and t.dtype == torch.bfloat16 and t.stride() == (5, 1)
    t.mul_(3)
    torch.cuda.synchronize()
    assert s.tolist()[3][4] == 6.0 and s.tolist()[0][0] == 2.0
    for dt in ("float8_e4m3fn", "float8_e8m0fnu", "int16", "uint8", "bool", "float4_e2m1fn_x2"):
        x = sleek.zeros(8, dtype=getattr(sleek, dt), device="cuda")
        assert torch.from_dlpack(x).dtype == getattr(torch, dt)
    h = sleek.from_numpy(np.arange(6, dtype=np.int32))
    assert torch.from_dlpack(h).tolist() == list(range(6))


def test_stream_ordering_at_exchange():
    """Sleek's stream work is visible to torch's current stream after from_dlpack (DLPack's stream argument)."""
    s = sleek.cuda.Stream()
    with sleek.cuda.stream(s):
        x = sleek.full((1 << 22,), 5.0, device="cuda")
        t = torch.from_dlpack(x)   # torch passes its current stream: Sleek makes it wait for `s`
    assert float(t.sum()) == 5.0 * (1 << 22)


def test_round_trip_released_in_any_order():
    """Sleek -> torch -> Sleek on the same memory, released in every order. Released last, the
    second Sleek tensor runs torch's deleter, which destroys the first export with the GIL released: Sleek's
    export deleter must take the GIL itself (it crashed with SIGSEGV before)."""
    import itertools
    import subprocess
    import sys

    import pytest
    pytest.importorskip("torch")
    code = ("import gc, sys, torch, sleek; "
            "A = sleek.zeros((4,), device='cuda'); T = torch.from_dlpack(A); B = sleek.from_dlpack(T.detach()); "
            "[(globals().pop(n), gc.collect()) for n in sys.argv[1]]; print('ok')")
    for order in itertools.permutations("ATB"):
        r = subprocess.run([sys.executable, "-c", code, "".join(order)], capture_output=True, text=True)
        assert r.returncode == 0 and r.stdout.strip() == "ok", ("".join(order), r.returncode, r.stderr[-500:])


def test_torch_readonly_and_all_dtypes_and_bidirectional_stream():
    """DLPack 1.0+ contract: inbound ReadOnlyTensorWrapper, float8_e5m2/f16/u32/i64, and bidirectional stream sync."""
    import pytest
    # Full dtype round-trip including float8_e5m2 and float16
    for dt in ("float16", "bfloat16", "float32", "float64", "int8", "int16", "int32", "int64",
               "uint8", "uint16", "uint32", "uint64", "bool", "float8_e4m3fn", "float8_e5m2",
               "float8_e8m0fnu", "float4_e2m1fn_x2"):
        if not hasattr(torch, dt):
            continue
        x = sleek.zeros(8, dtype=getattr(sleek, dt), device="cuda")
        tx = torch.from_dlpack(x)
        assert tx.dtype == getattr(torch, dt)
        back = sleek.from_dlpack(tx)
        assert back.dtype is getattr(sleek, dt) and back.data_ptr() == x.data_ptr()

    # Inbound ReadOnlyTensorWrapper (if available in this PyTorch version)
    ro_cls = getattr(getattr(torch, "_subclasses", None), "ReadOnlyTensorWrapper", None)
    if ro_cls is None:
        try:
            from torch.utils._python_dispatch import _disable_current_modes  # noqa: F401
        except Exception:
            pass
        try:
            from torch.testing._internal.common_utils import ReadOnlyTensorWrapper as ro_cls  # type: ignore
        except Exception:
            ro_cls = None
    if ro_cls is not None:
        base = torch.ones((16,), dtype=torch.float32, device="cuda")
        s_ro = sleek.from_dlpack(ro_cls(base))
        assert s_ro.is_readonly
        with pytest.raises(ValueError, match="read-only"):
            s_ro.zero_()

    # Bidirectional non-default CUDA stream exchange (torch stream -> sleek stream -> torch default stream via stream=None)
    ts = torch.cuda.Stream()
    with torch.cuda.stream(ts):
        t = torch.full((1 << 20,), 9.0, dtype=torch.float32, device="cuda")
    ss = sleek.cuda.Stream()
    with sleek.cuda.stream(ss):
        st = sleek.from_dlpack(t)
        st2 = st.clone()
        # Export with stream=None (legacy default stream) MUST synchronize default stream against `ss`
        t_back = torch.from_dlpack(st2.__dlpack__(stream=None, max_version=(1, 3)))
    assert float(t_back.sum()) == 9.0 * (1 << 20)
