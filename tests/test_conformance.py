# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Conformance against real torch (the oracle): values, dtype, shape, strides and aliasing of every
operation Sleek spells as torch does. Same inputs on both sides, on the device and on the host."""
import numpy as np
import pytest

import sleek

from conftest import needs_torch

pytestmark = [needs_torch, pytest.mark.gpu]
torch = pytest.importorskip("torch")

DEVS = ["cuda", "cpu"]
DTS = ["float32", "bfloat16", "float16", "int64", "int32", "int16", "uint8", "float64", "bool"]
rng = np.random.default_rng(0)


def pair(shape, dt, dev):
    """The same values as a torch tensor and a Sleek tensor."""
    if dt == "bool":
        a = rng.random(shape) > 0.5
    elif dt.startswith(("int", "uint")):
        a = rng.integers(0, 100, size=shape)
    else:
        a = rng.uniform(-4, 4, size=shape)
    t = torch.tensor(a).to(getattr(torch, dt))
    s = sleek.from_dlpack(t.contiguous()).clone()  # exact bits, independent memory
    return t.to(dev), s.to(dev)


def bits(x):
    """Raw bytes of a tensor's elements in logical order (torch or Sleek)."""
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().contiguous()
        return x.view(torch.uint8).numpy().tobytes() if x.numel() else b""
    if x.is_cuda:  # read a device view through torch's DLPack view of the same memory (zero-copy)
        return bits(torch.from_dlpack(x))
    return np.ascontiguousarray(x.numpy()).tobytes()


def same(t, s):
    assert isinstance(s, sleek.Tensor)
    assert tuple(t.shape) == tuple(s.shape)
    assert str(t.dtype).split(".")[-1] == s.dtype.name
    assert tuple(t.stride()) == tuple(s.stride()), (t.stride(), s.stride())
    assert t.is_contiguous() == s.is_contiguous()
    assert t.numel() == s.numel() and t.dim() == s.dim() and t.ndim == s.ndim
    assert t.element_size() == s.element_size() and t.nbytes == s.numel() * s.element_size()
    assert t.storage_offset() == s._storage_offset()
    assert bits(t) == bits(s)


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("dt", DTS)
def test_factories(dev, dt):
    tdt, sdt = getattr(torch, dt), getattr(sleek, dt)
    same(torch.zeros(3, 5, dtype=tdt, device=dev), sleek.zeros(3, 5, dtype=sdt, device=dev))
    same(torch.zeros((2, 0, 4), dtype=tdt, device=dev), sleek.zeros((2, 0, 4), dtype=sdt, device=dev))
    v = True if dt == "bool" else (7 if dt.startswith(("int", "uint")) else 1.5)
    same(torch.full((4, 3), v, dtype=tdt, device=dev), sleek.full((4, 3), v, dtype=sdt, device=dev))
    e = sleek.empty(2, 3, dtype=sdt, device=dev)
    assert e.shape == (2, 3) and e.stride() == (3, 1) and e.dtype is sdt
    el = sleek.empty_like(e)
    assert el.shape == e.shape and el.dtype is sdt and el.device == e.device and el.data_ptr() != e.data_ptr()


def test_tensor_and_from_numpy():
    same(torch.tensor([1, 2, 3]), sleek.tensor([1, 2, 3]))
    same(torch.tensor([1.5, -2.0]), sleek.tensor([1.5, -2.0]))
    same(torch.tensor([[1, 2]], dtype=torch.int32), sleek.tensor([[1, 2]], dtype=sleek.int32))
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    s = sleek.from_numpy(a)
    same(torch.from_numpy(a), s)
    a[0, 0] = 42  # zero-copy
    assert s.tolist()[0][0] == 42
    assert s.data_ptr() == a.__array_interface__["data"][0]
    same(torch.tensor([1, 2]).to("cuda"), sleek.tensor([1, 2], device="cuda"))


VIEWS = [
    lambda x: x.view(6, 4), lambda x: x.view(-1), lambda x: x.view(2, 3, 4), lambda x: x[1], lambda x: x[-1, 1:],
    lambda x: x[:, ::2], lambda x: x[1:3, 2:], lambda x: x[..., 1], lambda x: x[None], lambda x: x[:, None, 1:3],
    lambda x: x[1, ..., None], lambda x: x.T, lambda x: x.mT, lambda x: x.transpose(0, 1), lambda x: x.t()
    if hasattr(x, "t") else x.T, lambda x: x.unsqueeze(0), lambda x: x.unsqueeze(-1), lambda x: x.unsqueeze(1),
    lambda x: x.as_strided((2, 2), (1, 4)), lambda x: x.as_strided((3,), (5,), 2), lambda x: x.reshape(12, 2),
    lambda x: x.detach(), lambda x: x.permute(1, 0), lambda x: x.split(2, 1)[1], lambda x: x.split([1, 3, 2], 1)[2], lambda x: x.unbind(0)[2],
    lambda x: x.unbind(1)[5], lambda x: x[2:].reshape(-1), lambda x: x.T.unbind(0)[1], lambda x: x[::2],
]


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("dt", ["float32", "bfloat16", "int64", "uint8"])
@pytest.mark.parametrize("k", range(len(VIEWS)))
def test_views(k, dt, dev):
    t, s = pair((4, 6), dt, dev)
    tv, sv = VIEWS[k](t), VIEWS[k](s)
    same(tv, sv)
    # aliasing: a view shares memory with its base
    assert (sv.data_ptr() - s.data_ptr()) == (tv.data_ptr() - t.data_ptr())
    assert sv.untyped_storage().data_ptr() == s.untyped_storage().data_ptr()


@pytest.mark.parametrize("dev", DEVS)
def test_view_dtype_unbind_split(dev):
    t, s = pair((4, 8), "float32", dev)
    same(t.view(torch.int32), s.view(sleek.int32))
    same(t.view(torch.int16), s.view(sleek.int16))
    same(t.view(torch.uint8), s.view(sleek.uint8))
    same(t.view(torch.int64), s.view(sleek.int64))
    for a, b in zip(t.unbind(0), s.unbind(0)):
        same(a, b)
    for a, b in zip(t.unbind(1), s.unbind(1)):
        same(a, b)
    for a, b in zip(t.split(3, 1), s.split(3, 1)):
        same(a, b)
    for a, b in zip(t.split([1, 3], 0), s.split([1, 3], 0)):
        same(a, b)
    h, hs = pair((4, 8), "bfloat16", dev)
    same(h.view(torch.int16), hs.view(sleek.int16))


@pytest.mark.parametrize("src_dev", DEVS)
@pytest.mark.parametrize("dst_dev", DEVS)
@pytest.mark.parametrize("layout", ["contig", "rows", "cols", "elements", "transposed_rows"])
def test_copy(layout, dst_dev, src_dev):
    t, s = pair((6, 8), "float32", src_dev)
    pick = {"contig": lambda x: x, "rows": lambda x: x[1:5, 2:7], "cols": lambda x: x[:, 3],
            "elements": lambda x: x[::2, 1], "transposed_rows": lambda x: x[2:4].T}[layout]
    ts, ss = pick(t), pick(s)
    td = torch.zeros(ts.shape, dtype=torch.float32, device=dst_dev)
    sd = sleek.zeros(ss.shape, dtype=sleek.float32, device=dst_dev)
    if layout == "transposed_rows" and src_dev == "cuda":
        # a transposed device source is neither contiguous nor 2-D pitched: no copy kernel
        with pytest.raises(sleek.NoKernelError):
            sd.copy_(ss)
        return
    td.copy_(ts)
    sd.copy_(ss)
    same(td, sd)
    # into a strided destination
    td2 = torch.zeros(8, 6, device=dst_dev)
    sd2 = sleek.zeros(8, 6, device=dst_dev)
    if ts.dim() == 2 and ts.shape[0] + 1 <= 8 and ts.shape[1] <= 6:
        dv_t, dv_s = td2[1:1 + ts.shape[0], :ts.shape[1]], sd2[1:1 + ss.shape[0], :ss.shape[1]]
        dv_t.copy_(ts)
        dv_s.copy_(ss)
        same(td2, sd2)


@pytest.mark.parametrize("dev", DEVS)
def test_copy_methods(dev):
    t, s = pair((3, 4), "float32", dev)
    same(t.clone(), s.clone())
    assert s.clone().data_ptr() != s.data_ptr()
    same(t.cpu(), s.cpu())
    same(t.to("cuda"), s.to("cuda"))
    if dev == "cpu":
        same(t.T.contiguous(), s.T.contiguous())
    else:
        with pytest.raises(sleek.NoKernelError):
            s.T.contiguous()
    assert s.contiguous() is s
    assert s.tolist() == t.tolist()
    assert s[1, 2].item() == t[1, 2].item()
    same(t.fill_(2.5), s.fill_(2.5))
    same(t.zero_(), s.zero_())


def test_host_conversions():
    t, s = pair((5, 7), "float32", "cpu")
    for a, b in ((t.double(), s.double()), (t.half(), s.to(sleek.float16)), (t.bfloat16(), s.to(sleek.bfloat16)),
                 (t.int(), s.to(sleek.int32)), (t.long(), s.to(sleek.int64)),
                 (t.bfloat16().float(), s.to(sleek.bfloat16).float())):
        same(a, b)
    special = torch.tensor([0.0, -0.0, 1e-40, 3.4e38, float("inf"), -float("inf"), 1.00390625, 1.01171875])
    same(special.bfloat16(), sleek.from_dlpack(special).to(sleek.bfloat16))


def test_device_conversions_refused():
    s = sleek.zeros(4, device="cuda")
    with pytest.raises(sleek.NoKernelError):
        s.to(sleek.bfloat16)
    with pytest.raises(sleek.NoKernelError):
        sleek.zeros(4, dtype=sleek.bfloat16, device="cuda").copy_(s)


@pytest.mark.parametrize("dt", ["float32", "bfloat16", "float16", "int64", "int32", "int16", "uint8", "float64"])
def test_fills_on_device(dt):
    tdt, sdt = getattr(torch, dt), getattr(sleek, dt)
    for v in ([3, -1, 0] if dt.startswith("int") else [0, 1] if dt == "uint8" else [0.0, -1.25, 3.0e3]):
        t = torch.empty(5, 6, dtype=tdt, device="cuda")
        s = sleek.empty(5, 6, dtype=sdt, device="cuda")
        same(t.fill_(v), s.fill_(v))
        if s.element_size() == 8:  # a strided 8-byte fill has no kernel (documented)
            with pytest.raises(sleek.NoKernelError):
                s[1:4, 1:3].fill_(v + 1)
            continue
        same(t[1:4, 1:3].fill_(v + 1), s[1:4, 1:3].fill_(v + 1))
        same(t, s)


def test_version_counter():
    t = torch.zeros(4, device="cuda")
    s = sleek.zeros(4, device="cuda")
    v0t, v0s = t._version, s._version
    for x in (t, s):
        x.copy_(x.clone())
        (x[1:].fill_(1) if x is t else x[1:].fill_(1))
        x.zero_()
    assert t._version - v0t == s._version - v0s == 3
    assert s[1:]._version == s._version  # views share the counter


def test_pinned():
    p = sleek.empty(16, dtype=sleek.int64, pin_memory=True)
    assert p._is_pinned() and not p.is_cuda
    q = sleek.zeros(16, dtype=sleek.int64).pin_memory()
    assert q._is_pinned()
    p.numpy()[:] = np.arange(16)
    d = sleek.empty(16, dtype=sleek.int64, device="cuda")
    d.copy_(p, non_blocking=True)
    sleek.cuda.synchronize()
    assert d.tolist() == list(range(16))
    assert torch.empty(1).pin_memory().is_pinned()


def test_device_and_dtype_objects():
    assert sleek.device("cuda") == sleek.device("cuda:0") == "cuda" and sleek.device("cpu") != "cuda"
    assert str(sleek.zeros(1, device="cuda").device) == "cuda:0" == str(torch.zeros(1, device="cuda").device)
    for name in ("float32", "bfloat16", "float8_e4m3fn", "float8_e8m0fnu", "int64", "float4_e2m1fn_x2"):
        assert getattr(sleek, name).itemsize == getattr(torch, name).itemsize
        assert getattr(sleek, name).is_floating_point == getattr(torch, name).is_floating_point
    import pickle
    assert pickle.loads(pickle.dumps(sleek.bfloat16)) is sleek.bfloat16


@pytest.mark.parametrize("name", ["float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu"])
def test_fp8_host_values(name):
    b = torch.arange(256, dtype=torch.uint8)
    t = b.view(getattr(torch, name)).float()
    s = sleek.from_dlpack(b).view(getattr(sleek, name))
    got, want = np.array(s.tolist(), dtype=np.float32), t.numpy()
    assert np.array_equal(np.isnan(got), np.isnan(want))
    assert np.array_equal(got[~np.isnan(got)], want[~np.isnan(want)])
