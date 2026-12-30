# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unit and GPU tests for AOT ``.load()``/``preload=True``, capture guards, and wheel-safe ``worker_limit()``."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import sleek
import sleek.hosted as hosted
from sleek import _capture, _cpu_budget, _hosted_launch, _kernel_store, _native, cuda
from sleek._compile import CompiledAttention, CompiledKernel
from sleek._errors import CaptureError
from sleek.kernel._handle import DSLKernelHandle

REPO_ROOT = Path(__file__).resolve().parent.parent


def _fake_compiled_kernel() -> CompiledKernel:
    art = SimpleNamespace(
        name="dummy_op",
        target="sm_120a",
        regs=16,
        stack_bytes=0,
        load_manifest=lambda: {
            "manifest_schema": next(iter(_hosted_launch.MANIFEST_SCHEMAS)),
            "launch_arguments": [],
            "inputs": [],
            "outputs": [],
        },
    )
    return CompiledKernel(art)


def test_compiled_kernel_load_cpu_noop_stream_check_and_capture_guard(monkeypatch):
    ck = _fake_compiled_kernel()
    called = []
    monkeypatch.setattr(ck, "_ensure_loaded", lambda: called.append(True) or SimpleNamespace())

    # CPU-only host: no-op returning self
    monkeypatch.setattr(_native, "device_count", lambda: 0)
    assert ck.load() is ck
    assert called == []

    # Invalid stream rejected even on CPU-only host
    with pytest.raises(TypeError, match="Unsupported stream type"):
        ck.load(stream="not-a-stream")

    # Capture guard fires before device_count check
    monkeypatch.setattr(cuda, "is_capturing", lambda: True)
    with pytest.raises(CaptureError):
        ck.load()
    monkeypatch.setattr(cuda, "is_capturing", lambda: False)

    # With a device visible: calls _native.init() and _ensure_loaded() directly
    init_calls = []
    monkeypatch.setattr(_native, "device_count", lambda: 1)
    monkeypatch.setattr(_native, "init", lambda: init_calls.append(True))
    assert ck.load(stream=0) is ck
    assert init_calls == [True]
    assert called == [True]

    # CPU-only host does not call _native.init()
    monkeypatch.setattr(_native, "device_count", lambda: 0)
    assert ck.load() is ck
    assert init_calls == [True]


def test_compiled_attention_load_behavior(monkeypatch):
    fwd = _fake_compiled_kernel()
    fwd_calls = []
    bwd_calls = []
    monkeypatch.setattr(fwd, "load", lambda stream=None: fwd_calls.append(stream) or fwd)
    attn = CompiledAttention(
        variant=SimpleNamespace(name="dummy_attn"),
        target="sm_120a",
        fwd_kernel=fwd,
        plan={"attn.tile_qkv": (64, 64, 128), "mma_op": "mma.sync"},
    )
    monkeypatch.setattr(attn, "_ensure_bwd", lambda **kw: bwd_calls.append(kw))

    monkeypatch.setattr(_native, "device_count", lambda: 0)
    assert attn.load(backward=True) is attn
    assert fwd_calls == [None]
    assert bwd_calls == []

    monkeypatch.setattr(_native, "device_count", lambda: 1)
    assert attn.load(stream=0, backward=False) is attn
    assert fwd_calls == [None, 0]
    assert bwd_calls == []

    assert attn.load(stream=0, backward=True, nondet_dq=True) is attn
    assert bwd_calls == [{"load_objects": True, "nondet_dq": True}]

    monkeypatch.setattr(cuda, "is_capturing", lambda: True)
    with pytest.raises(CaptureError):
        attn.load()


def test_dsl_kernel_handle_load_and_hosted_kernel_capture_guard(monkeypatch):
    h = DSLKernelHandle("dummy_prog")
    monkeypatch.setattr(_native, "device_count", lambda: 0)
    assert h.load() is h
    assert h._hosted is None

    loaded_calls = []
    fake_ck = SimpleNamespace(load=lambda stream=None: loaded_calls.append(stream))
    h._hosted = fake_ck
    monkeypatch.setattr(_native, "device_count", lambda: 1)
    assert h.load(stream=0) is h
    assert loaded_calls == [0]

    monkeypatch.setattr(cuda, "is_capturing", lambda: True)
    with pytest.raises(CaptureError):
        h.load()
    monkeypatch.setattr(cuda, "is_capturing", lambda: False)

    # hosted.Kernel.__init__ must refuse construction while capturing before calling hosted.ensure
    ensured = []
    monkeypatch.setattr(hosted, "ensure", lambda *a, **k: ensured.append((a, k)))
    monkeypatch.setattr(_capture, "depth", 1)
    try:
        with pytest.raises(CaptureError):
            _hosted_launch.Kernel("rms_norm")
    finally:
        monkeypatch.setattr(_capture, "depth", 0)
    assert ensured == []

    # hosted.Kernel.load() validates stream, enforces capture guard, and returns self
    k_inst = object.__new__(_hosted_launch.Kernel)
    k_inst.name = "rms_norm"
    assert k_inst.load() is k_inst
    assert k_inst.load(stream=0) is k_inst
    with pytest.raises(TypeError, match="Unsupported stream type"):
        k_inst.load(stream="bad")
    monkeypatch.setattr(cuda, "is_capturing", lambda: True)
    with pytest.raises(CaptureError):
        k_inst.load()
    monkeypatch.setattr(cuda, "is_capturing", lambda: False)

    # hosted.kernel() checks capture before resolve_target() on miss, yet serves cache hits cleanly
    rt_calls = []
    monkeypatch.setattr(hosted, "resolve_target", lambda t=None: rt_calls.append(t) or (t or "sm_120a"))
    cached_key = ("_cached_test_prog", None, "sm_120a")
    monkeypatch.setitem(hosted._KERNELS, cached_key, k_inst)
    monkeypatch.setattr(_capture, "depth", 1)
    try:
        assert hosted.kernel("_cached_test_prog") is k_inst
        assert rt_calls == []
        with pytest.raises(CaptureError):
            hosted.kernel("_uncached_test_prog")
        assert rt_calls == []
        with pytest.raises(CaptureError):
            hosted.kernel("_uncached_test_prog", target="sm_120a")
        assert rt_calls == []
    finally:
        monkeypatch.setattr(_capture, "depth", 0)


def test_load_warms_launch_mac_and_capture_refuses_uncached_queries(monkeypatch):
    def _make_mac_ck(cshape):
        art = SimpleNamespace(
            name="mac_op",
            target="sm_120a",
            regs=64,
            stack_bytes=0,
            load_manifest=lambda: {
                "manifest_schema": next(iter(_hosted_launch.MANIFEST_SCHEMAS)),
                "program": "mac_op",
                "threads": 192,
                "arguments": [],
                "launch_arguments": [{"name": "max_active_clusters", "cluster_shape": cshape}],
                "inputs": [],
                "outputs": [],
            },
        )
        return CompiledKernel(art)

    monkeypatch.setattr(_hosted_launch, "_SM", [])
    monkeypatch.setattr(_hosted_launch, "_MAC_CACHE", {})
    mac_calls = []
    sm_calls = []
    monkeypatch.setattr(_native, "device_count", lambda: 1)
    monkeypatch.setattr(_native, "init", lambda: None)
    monkeypatch.setattr(_native, "primary_device_ordinal", lambda: 0)
    monkeypatch.setattr(_native, "max_active_clusters", lambda cm, cn, th, st: mac_calls.append((cm, cn, th)) or 12)
    monkeypatch.setattr(_native, "device_attribute", lambda attr: sm_calls.append(attr) or 70)

    # Uncached driver queries inside capture fail closed with CaptureError
    ck_cold = _make_mac_ck([2, 1])
    monkeypatch.setattr(_capture, "depth", 1)
    try:
        with pytest.raises(CaptureError):
            _hosted_launch._sm_count()
        with pytest.raises(CaptureError):
            _hosted_launch._launch_mac(ck_cold.manifest)
    finally:
        monkeypatch.setattr(_capture, "depth", 0)

    # Clustered load() warms max_active_clusters; prepare() during capture makes zero driver queries
    import ctypes

    _noop_entry = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int32)(lambda _p, _n: None)
    ck_cl = _make_mac_ck([2, 1])
    monkeypatch.setattr(ck_cl, "_ensure_loaded", lambda: setattr(ck_cl, "_obj", SimpleNamespace(params=[], entry=_noop_entry)))
    assert ck_cl.load() is ck_cl
    assert ck_cl._mac_val == 24
    assert mac_calls == [(2, 1, 192)]
    monkeypatch.setattr(_capture, "depth", 1)
    try:
        launch_cl = ck_cl.prepare()
    finally:
        monkeypatch.setattr(_capture, "depth", 0)
    assert ctypes.c_int32.from_address(launch_cl._base_ptrs[0]).value == 24
    assert mac_calls == [(2, 1, 192)]
    assert sm_calls == []

    # Unclustered load() warms _SM; prepare() during capture makes zero driver queries
    ck_sm = _make_mac_ck([1, 1])
    monkeypatch.setattr(ck_sm, "_ensure_loaded", lambda: setattr(ck_sm, "_obj", SimpleNamespace(params=[], entry=_noop_entry)))
    assert ck_sm.load() is ck_sm
    assert ck_sm._mac_val == 70
    assert sm_calls == [16]
    monkeypatch.setattr(_capture, "depth", 1)
    try:
        launch_sm = ck_sm.prepare()
    finally:
        monkeypatch.setattr(_capture, "depth", 0)
    assert ctypes.c_int32.from_address(launch_sm._base_ptrs[0]).value == 70
    assert sm_calls == [16]


@pytest.mark.compile
def test_compile_preload_flag(monkeypatch):
    from sleek.dsl import BF16, dims, f32, kernel

    M, D = dims(M=None, D=256)

    @kernel(target="sm_120a")
    def scale_two(x: BF16[M, D]):
        return {"y": BF16(f32(x) * 2.0)}

    load_calls = []
    orig_load = CompiledKernel.load

    def _spy(self, stream=None):
        load_calls.append((self.name, stream))
        return orig_load(self, stream=stream)

    monkeypatch.setattr(CompiledKernel, "load", _spy)
    monkeypatch.setattr(_native, "device_count", lambda: 0)

    ck_lazy = sleek.compile(scale_two, target="sm_120a", preload=False)
    assert load_calls == []
    assert ck_lazy._obj is None

    ck_pre = sleek.compile(scale_two, target="sm_120a", preload=True)
    assert load_calls == [("scale_two", None)]
    assert ck_pre._obj is None  # CPU-only no-op when device_count == 0


def test_worker_limit_identity_and_malformed_env(monkeypatch):
    assert _kernel_store.worker_limit is _cpu_budget.worker_limit
    assert _kernel_store.MAX_WORKERS_OUTSIDE_CPU_HOLD is _cpu_budget.MAX_WORKERS_OUTSIDE_CPU_HOLD

    monkeypatch.delenv("SLEEK_CPU_LIMIT", raising=False)
    assert _cpu_budget.worker_limit() == (7, "default CPU worker limit")

    monkeypatch.setenv("SLEEK_CPU_LIMIT", "12")
    assert _cpu_budget.worker_limit() == (12, "SLEEK_CPU_LIMIT=12")

    for bad in ("", "0", "-4", "abc", "²", "٣"):
        monkeypatch.setenv("SLEEK_CPU_LIMIT", bad)
        with pytest.raises(RuntimeError, match="SLEEK_CPU_LIMIT"):
            _cpu_budget.worker_limit()


def test_worker_limit_and_ensure_many_in_simulated_wheel():
    """Verify ``worker_limit()`` and ``hosted.ensure_many`` work standalone without dev-only helpers."""
    script = """
import json, os, sys
sys.modules["sleek._kernel_precompile"] = None
os.environ.pop("SLEEK_CPU_LIMIT", None)

from sleek._kernel_store import MAX_WORKERS_OUTSIDE_CPU_HOLD, worker_limit
import sleek.hosted as hosted

out_lim = worker_limit()
os.environ["SLEEK_CPU_LIMIT"] = "10"
in_lim = worker_limit()

bad_err = None
os.environ["SLEEK_CPU_LIMIT"] = "nope"
try:
    worker_limit()
except RuntimeError as e:
    bad_err = str(e)

os.environ.pop("SLEEK_CPU_LIMIT", None)
empty = hosted.ensure_many([])
hosted.ensure = lambda prog, catalog=None, target=None: ("ok", prog, target)
ensured = hosted.ensure_many(["alpha", "beta"], jobs=2)
print(json.dumps({
    "max_outside": MAX_WORKERS_OUTSIDE_CPU_HOLD,
    "out_lim": list(out_lim),
    "in_lim": list(in_lim),
    "bad_err": bad_err,
    "empty": empty,
    "ensured": {k: list(v) for k, v in ensured.items()},
}))
"""
    env = dict(os.environ, SLEEK_DSL_BLOCK="torch", CUDA_VISIBLE_DEVICES="")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data["max_outside"] == 7
    assert data["out_lim"] == [7, "default CPU worker limit"]
    assert data["in_lim"] == [10, "SLEEK_CPU_LIMIT=10"]
    assert data["bad_err"] and "SLEEK_CPU_LIMIT" in data["bad_err"]
    assert data["empty"] == {}
    assert data["ensured"] == {"alpha": ["ok", "alpha", None], "beta": ["ok", "beta", None]}


@pytest.mark.gpu
def test_compile_preload_fresh_process_direct_cuda_graph():
    """Fresh process: ``sleek.compile(..., preload=True)`` with zero prior tensors enters ``cuda.graph`` directly."""
    script = """
import json
import numpy as np
import sleek
from sleek.dsl import BF16, dims, f32, kernel

M, D = dims(M=None, D=256)

@kernel(target="sm_120a")
def preload_scale_add(x: BF16[M, D]):
    return {"y": BF16(f32(x) * 3.0 + 1.0)}

# Zero prior CUDA tensors allocated before preload=True.
ck = sleek.compile(preload_scale_add, target="sm_120a", preload=True)
assert ck._obj is not None, "preload=True must eagerly load _CObject onto device"

rng = np.random.default_rng(7)
x_np = rng.standard_normal((4, 256)).astype(np.float32)
x_dev = sleek.from_numpy(x_np).to(sleek.bfloat16).to("cuda")
y_dev = sleek.zeros((4, 256), dtype=sleek.bfloat16, device="cuda")

# First ever launch of ck happens directly inside CUDA Graph capture (no prior eager warmup launch).
with sleek.cuda.graph(sleek.cuda.CUDAGraph()) as g:
    ck(x=x_dev, y=y_dev)
g.replay()
sleek.cuda.synchronize()

got = y_dev.cpu().to(sleek.float32).numpy()
x_bf16 = x_dev.cpu().to(sleek.float32).numpy()
want = (x_bf16 * 3.0 + 1.0).astype(np.float32)
max_err = float(np.max(np.abs(got - want)))
print(json.dumps({"max_err": max_err, "loaded": ck._obj is not None}))
"""
    env = dict(os.environ, SLEEK_DSL_BLOCK="torch")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data["loaded"] is True
    assert data["max_err"] <= 0.1
