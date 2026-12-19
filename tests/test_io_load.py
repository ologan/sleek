# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""`sleek.io.load`, the device loader: every method puts each tensor's bytes on the device unchanged, into new tensors or
into the caller's; `names` loads a subset; a destination of the wrong kind is refused before anything is read.

The file holds tensors of several dtypes and sizes that are not multiples of the chunk or of 4096 bytes, and one empty
tensor. Small chunks and few buffers make the pipelined methods recycle their buffers many times."""
import os

import numpy as np
import pytest

import sleek
from sleek import io

pytestmark = pytest.mark.gpu

METHODS = ("read", "mmap", "pinned", "direct", "parallel")


def arrays():
    rng = np.random.default_rng(7)
    return {
        "w_bf16": (sleek.bfloat16, rng.integers(0, 1 << 16, size=(37, 129), dtype=np.uint16)),
        "b_f32": (sleek.float32, rng.standard_normal(1001).astype(np.float32)),
        "codes": (sleek.uint8, rng.integers(0, 256, size=4099, dtype=np.uint8)),
        "empty": (sleek.float16, np.zeros((0, 8), np.float16)),
        "steps": (sleek.int64, rng.integers(-(1 << 62), 1 << 62, size=(3, 5), dtype=np.int64)),
    }


@pytest.fixture
def flat(tmp_path):
    want = arrays()
    host = {n: sleek.from_numpy(a).view(dt) if not dt.native else sleek.from_numpy(a) for n, (dt, a) in want.items()}
    path = tmp_path / "t.flat"
    io.save(path, host)
    return path, want


def bits(t):
    return t.cpu().numpy().view(np.uint8).tobytes()


def direct_supported(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    except OSError:
        return False
    os.close(fd)
    return True


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("chunk", [8192, 64 << 20])
def test_every_method_loads_the_bytes(flat, method, chunk):
    path, want = flat
    if method == "direct" and not direct_supported(path):
        pytest.skip("the temporary directory's file system refuses O_DIRECT (set TMPDIR to a disk)")
    out = io.load(path, method=method, chunk=chunk, nbuf=2, threads=2)
    stats = out.pop(None)
    assert set(out) == set(want)
    for name, (dt, a) in want.items():
        t = out[name]
        assert t.is_cuda and t.dtype is dt and t.shape == a.shape and t.is_contiguous()
        assert bits(t) == a.view(np.uint8).tobytes(), (method, name)
    assert stats["bytes"] == sum(a.nbytes for _, a in want.values())


def test_into_fills_the_callers_tensors_and_names_selects(flat):
    path, want = flat
    into = {n: sleek.zeros(a.shape, dtype=dt, device="cuda") for n, (dt, a) in want.items() if n != "codes"}
    out = io.load(path, into=into, method="pinned", names=set(into))
    out.pop(None)
    assert set(out) == set(into)
    for name, t in into.items():
        assert out[name] is t
        assert bits(t) == want[name][1].view(np.uint8).tobytes()


def test_a_wrong_destination_is_refused(flat):
    path, want = flat
    dt, a = want["b_f32"]
    wrong = {
        "dtype": sleek.zeros(a.shape, dtype=sleek.int32, device="cuda"),
        "shape": sleek.zeros((a.shape[0] - 1,), dtype=dt, device="cuda"),
        "host": sleek.zeros(a.shape, dtype=dt),
        "strided": sleek.zeros((a.shape[0] * 2,), dtype=dt, device="cuda")[::2],
    }
    for why, t in wrong.items():
        with pytest.raises(ValueError, match="destination must be a contiguous CUDA float32"):
            io.load(path, into={"b_f32": t}, names={"b_f32"})
        assert np.all(t.cpu().numpy() == 0), why


def test_an_unknown_method_is_refused(flat):
    path, _ = flat
    with pytest.raises(OSError, match="unknown method"):
        io.load(path, method="telepathy")


def test_residency_and_evict(flat):
    path, _ = flat
    io.read(path)
    r = io.residency(path)
    assert 0.0 <= r <= 1.0
    io.evict(path)
    assert 0.0 <= io.residency(path) <= r
