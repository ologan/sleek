# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unit and GPU tests for public Layer-2 ``sleek.ptx`` and ``sleek.quant`` BF16 helpers."""
from __future__ import annotations

import numpy as np
import pytest
from _helpers import has_cuda, has_torch

import sleek
import sleek.ptx as spx
import sleek.quant as sq


def test_public_ptx_exports_and_no_equivariance():
    assert hasattr(sleek, "ptx")
    assert not hasattr(sleek, "NativeKernel")
    assert not hasattr(sleek, "compile_ptx_to_cubin")
    assert hasattr(spx, "NativeKernel")
    assert hasattr(spx, "compile_ptx_to_cubin")
    assert not hasattr(sleek, "equivariance")
    for name in (
        "NativeKernel",
        "alloc_like",
        "compile_ptx_to_cubin",
        "dtype_name",
        "emit_cta_reduce_sum_256",
        "emit_ld_elem",
        "emit_st_elem",
        "emit_warp_reduce_sum",
        "f32_hex",
        "find_ptxas",
        "get_native_kernel",
        "parse_ptxas_verbose",
        "parse_ptxas_version",
        "resolve_acf_provenance",
        "resolve_stream",
        "resolve_target",
    ):
        assert hasattr(spx, name), f"sleek.ptx missing {name}"


def test_dtype_name_and_quant_bf16_roundtrip():
    assert spx.dtype_name(sleek.bfloat16) == "bfloat16"
    assert spx.dtype_name("bf16") == "bfloat16"
    assert spx.dtype_name("torch.float32") == "float32"
    assert spx.dtype_name("sleek.uint8") == "uint8"
    assert spx.dtype_name(sleek.empty((2,), dtype=sleek.float32, device="cpu")) == "float32"
    with pytest.raises(TypeError):
        spx.dtype_name("not_a_dtype")

    vals = np.array([-3.5, -0.0, 0.0, 1.0, 1.5, 42.25], dtype=np.float32)
    bits = sq.f32_to_bf16_u16(vals)
    assert bits.dtype == np.uint16
    rt = sq.bf16_u16_to_f32(bits)
    assert rt.dtype == np.float32
    np.testing.assert_allclose(rt, vals, rtol=1e-2, atol=1e-5)


@pytest.mark.compile
def test_ptx_compile_and_emitters():
    ptx = "\n".join(
        [
            ".version 8.8",
            ".target sm_100f",
            ".address_size 64",
            ".visible .entry sleek_ptx_smoke(.param .u64 p_in, .param .u64 p_out) {",
            "    .reg .b16 %h0;",
            "    .reg .f32 %v;",
            "    .reg .u64 %pi, %po;",
            "    ld.param.u64 %pi, [p_in];",
            "    ld.param.u64 %po, [p_out];",
            *spx.emit_ld_elem("bfloat16", "%v", "%pi"),
            f"    add.f32 %v, %v, {spx.f32_hex(1.0)};",
            *spx.emit_st_elem("bfloat16", "%v", "%po"),
            "    ret;",
            "}",
        ]
    )
    cubin, stats = spx.compile_ptx_to_cubin(ptx, target="sm_100f", allow_spill=False)
    assert len(cubin) > 0
    assert stats["stack_bytes"] == 0
    assert stats["spill_stores"] == 0 and stats["spill_loads"] == 0


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_alloc_like_and_native_kernel_gpu():
    ref = sleek.empty((4,), dtype=sleek.bfloat16, device="cuda")
    out_bf16 = spx.alloc_like(ref, (2, 3))
    out_f32 = spx.alloc_like(ref, (2, 3), "float32")
    assert isinstance(out_bf16, sleek.Tensor) and out_bf16.dtype is sleek.bfloat16 and tuple(out_bf16.shape) == (2, 3)
    assert isinstance(out_f32, sleek.Tensor) and out_f32.dtype is sleek.float32 and tuple(out_f32.shape) == (2, 3)

    if has_torch():
        import torch

        t_ref = torch.empty((4,), dtype=torch.bfloat16, device="cuda")
        t_out = spx.alloc_like(t_ref, (3, 5), "float32")
        assert isinstance(t_out, torch.Tensor) and t_out.dtype == torch.float32 and tuple(t_out.shape) == (3, 5)
        assert spx.dtype_name(t_ref) == "bfloat16"


def test_find_ptxas_guard_blocks_before_path_and_cuda_fallback(monkeypatch, tmp_path):
    """SLEEK_PTXAS_GUARD=1/on fails loud in find_ptxas() even when ptxas exists on PATH or CUDA_HOME."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_ptxas = fake_bin / "ptxas"
    fake_ptxas.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_ptxas.chmod(0o755)
    monkeypatch.setenv("PATH", str(fake_bin))
    monkeypatch.setenv("CUDA_HOME", str(tmp_path))
    assert spx.find_ptxas() == str(fake_ptxas)
    for truthy in ("1", "true", "yes", "on"):
        monkeypatch.setenv("SLEEK_PTXAS_GUARD", truthy)
        with pytest.raises(RuntimeError, match="SLEEK_PTXAS_GUARD=1"):
            spx.find_ptxas()


def test_ptxas_cache_key_folds_version_and_strict_spill_and_cas_errors(monkeypatch, tmp_path):
    """ptxas_ver invalidates cubin cache; non-bool int spill stats enforced; CAS integrity errors propagate."""
    from sleek.ptx import _ptxas

    cache_dir = tmp_path / "cubins"
    cache_dir.mkdir()
    monkeypatch.setenv("SLEEK_PTX_CUBIN_CACHE", str(cache_dir))
    monkeypatch.delenv("SLEEK_PTX_OFFLINE", raising=False)
    monkeypatch.delenv("SLEEK_PTXAS_GUARD", raising=False)

    # Strict spill guard rejects missing fields and bool values.
    for bad in (
        {"stack_bytes": False, "spill_stores": 0, "spill_loads": 0},
        {"stack_bytes": 0, "spill_stores": False, "spill_loads": 0},
        {"stack_bytes": 0},
        {"stack_bytes": "0", "spill_stores": 0, "spill_loads": 0},
    ):
        with pytest.raises(RuntimeError, match="missing or invalid"):
            _ptxas._check_spill_guard(bad, target="sm_120a", allow_spill=False, cached=True)

    # _try_read_cubin_cache rejects bool/missing stats JSON.
    (cache_dir / "bad.cubin").write_bytes(b"ELF")
    (cache_dir / "bad.json").write_text('{"regs": 16, "stack_bytes": false, "spill_stores": 0, "spill_loads": 0}')
    assert _ptxas._try_read_cubin_cache(str(cache_dir), "bad") is None
    (cache_dir / "bad.json").write_text('{"regs": 16, "stack_bytes": 0}')
    assert _ptxas._try_read_cubin_cache(str(cache_dir), "bad") is None

    # ptxas_ver change invalidates both memory and disk caches.
    ptx = ".version 9.0\n.target sm_120a\n.visible .entry k_ver() { ret; }\n"
    calls = [0]
    cur_ver = ["13.1/13.1.10"]
    monkeypatch.setattr(_ptxas, "find_ptxas", lambda: "/fake/ptxas")
    monkeypatch.setattr(
        _ptxas,
        "parse_ptxas_version",
        lambda *_a, **_kw: {"found": True, "short": cur_ver[0], "raw": cur_ver[0], "path": "/fake/ptxas"},
    )

    def _fake_run(cmd, **_kw):
        import subprocess
        from pathlib import Path

        calls[0] += 1
        out_p = Path(cmd[cmd.index("-o") + 1])
        out_p.write_bytes(f"CUBIN_{calls[0]}".encode())
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="Used 8 registers, 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads")

    monkeypatch.setattr(_ptxas.subprocess, "run", _fake_run)
    c1, _ = _ptxas.compile_ptx_to_cubin(ptx, "sm_120a")
    c1_hit, _ = _ptxas.compile_ptx_to_cubin(ptx, "sm_120a")
    assert c1 == c1_hit and calls[0] == 1
    cur_ver[0] = "13.5/13.5.79"
    c2, _ = _ptxas.compile_ptx_to_cubin(ptx, "sm_120a")
    assert c2 != c1 and calls[0] == 2

    # CAS integrity RuntimeError propagates instead of falling back silently.
    import sleek._cas as _cas

    monkeypatch.delenv("SLEEK_PTX_CUBIN_CACHE", raising=False)
    monkeypatch.setenv("SLEEK_CACHE_DIR", str(tmp_path / "home_cache"))
    monkeypatch.setenv("SLEEK_CAS_ENABLED", "1")
    monkeypatch.setattr(_cas.CasStore, "get_l2", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("blob SHA-256 corruption detected")))
    with pytest.raises(RuntimeError, match="SHA-256 corruption"):
        _ptxas.compile_ptx_to_cubin(ptx + "// trigger cas\n", "sm_120a")


def test_get_native_kernel_device_ordinal_scoping(monkeypatch):
    """get_native_kernel separates cached NativeKernel instances by active CUDA device ordinal."""
    from sleek.ptx import _ptxas

    created = []

    class _FakeNK:
        def __init__(self, image, name):
            self.image = image
            self.name = name
            created.append((image, name))

    monkeypatch.setattr(_ptxas, "NativeKernel", _FakeNK)
    monkeypatch.setattr(_ptxas, "_NATIVE_KERNEL_CACHE", {})
    cur_dev = [0]
    monkeypatch.setattr(_ptxas, "_active_device_ordinal", lambda: cur_dev[0])

    nk0 = _ptxas.get_native_kernel("adv_dev_ns", ("k",), "k", lambda: b"img0")
    nk0_b = _ptxas.get_native_kernel("adv_dev_ns", ("k",), "k", lambda: b"img0b")
    assert nk0 is nk0_b and len(created) == 1
    cur_dev[0] = 1
    nk1 = _ptxas.get_native_kernel("adv_dev_ns", ("k",), "k", lambda: b"img1")
    assert nk1 is not nk0 and len(created) == 2


def test_typed_ptx_validation_body_sha_and_stream_record(monkeypatch):
    """TypedPtxKernel validates pow2 align, strided no_alias, device match, body SHA, and records streams."""
    import sleek._hosted_launch as hl
    from sleek.ptx import _helpers, _native_kernel, _ptxas

    with pytest.raises(ValueError, match="positive power of 2"):
        _native_kernel.In("float32", align=3)
    with pytest.raises(ValueError, match="positive power of 2"):
        _native_kernel.Out("float32", align=0)

    class _FakeDev:
        def __init__(self, idx):
            self.index = idx

    class _FakeTensor:
        def __init__(self, ptr, shape, strides, *, dev=0, dtype="float32", eb=4):
            self._ptr = ptr
            self.shape = shape
            self._strides = strides
            self.dtype = dtype
            self.device = _FakeDev(dev)
            self.is_cuda = True
            self._eb = eb

        def data_ptr(self):
            return self._ptr

        def stride(self):
            return self._strides

        def element_size(self):
            return self._eb

        def numel(self):
            n = 1
            for d in self.shape:
                n *= d
            return n

        def is_contiguous(self):
            return True

    # Strided no_alias overlap detection (out covers [1000, 1020), inp covers [1016, 1036)).
    sig = _native_kernel.Sig(x=_native_kernel.In("float32"), y=_native_kernel.Out("float32", no_alias=("x",)))
    x_strided = _FakeTensor(1008, (2,), (4,))  # [1008, 1028)
    y_strided = _FakeTensor(1024, (2,), (1,))  # [1024, 1032)
    with pytest.raises(ValueError, match="must not alias"):
        sig.validate_and_bind((x_strided, y_strided), {}, fn_name="k_alias")

    # Device ordinal mismatch rejected.
    with pytest.raises(ValueError, match="cuda:1, expected cuda:0"):
        sig.validate_and_bind(
            (_FakeTensor(1024, (4,), (1,), dev=0), _FakeTensor(2048, (4,), (1,), dev=1)),
            {},
            fn_name="k_dev",
        )

    # Same-name TypedPtxKernel with different PTX body does not collide in get_native_kernel cache,
    # and __call__ invokes _record_torch_tensors_stream.
    compiled_bodies = []
    recorded_streams = []
    monkeypatch.setattr(_ptxas, "_NATIVE_KERNEL_CACHE", {})
    monkeypatch.setattr(_ptxas, "NativeKernel", lambda image, name: type("NK", (), {"image": image, "name": name, "launch": lambda *a, **kw: None})())
    monkeypatch.setattr(
        _ptxas,
        "compile_ptx_to_cubin",
        lambda src, **_kw: (compiled_bodies.append(src) or src.encode(), {"stack_bytes": 0, "spill_stores": 0, "spill_loads": 0}),
    )
    monkeypatch.setattr(
        hl,
        "_record_torch_tensors_stream",
        lambda objs, h, device=None: recorded_streams.append((len(objs), h)),
    )
    import sleek.ptx as _spx
    from sleek import cuda as _cuda

    monkeypatch.setattr(_spx, "resolve_stream", lambda *_a, **_kw: _cuda.Stream(handle=42))

    def _mk_kernel(tag: str):
        def _body(target: str) -> str:
            return f".version 9.0\n.target {target}\n.visible .entry same_k() {{ // {tag}\n ret; }}\n"

        return _native_kernel.TypedPtxKernel(
            _body,
            name="same_k",
            sig=_native_kernel.Sig(x=_native_kernel.In("float32"), y=_native_kernel.Out("float32")),
            launch=lambda _b: ((1, 1, 1), (32, 1, 1)),
            lint=False,
        )

    k1 = _mk_kernel("body_one")
    k2 = _mk_kernel("body_two")
    x_ok = _FakeTensor(4096, (4,), (1,), dev=0)
    y_ok = _FakeTensor(8192, (4,), (1,), dev=0)
    k1(x_ok, y_ok, target="sm_120a")
    k2(x_ok, y_ok, target="sm_120a")
    assert len(compiled_bodies) == 2 and "body_one" in compiled_bodies[0] and "body_two" in compiled_bodies[1]
    assert recorded_streams == [(2, 42), (2, 42)]

    # alloc_like preserves non-zero CUDA device ordinal when delegating to sleek._tensor.empty.
    import sleek as _sl
    import sleek._tensor as _st

    seen_devs = []
    monkeypatch.setattr(_st, "empty", lambda shape, dtype, device: (seen_devs.append(device) or object()))
    _helpers.alloc_like(type("T", (), {"device": "cuda:2", "dtype": _sl.float32})(), (4,))
    assert seen_devs == ["cuda:2"]


def test_pass_v2_guarded_cache_hit_align_types_and_stream_none_record(monkeypatch, tmp_path):
    """Pass v2: online-keyed cubin hits under SLEEK_PTXAS_GUARD=1; strict align; stream=None safe with torch."""
    import subprocess
    import sys
    from pathlib import Path

    import sleek._hosted_launch as hl
    from sleek.ptx import _native_kernel, _ptxas

    # 1. _validate_align rejects bool and float.
    for bad in (True, False, 16.0, 16.9, "16"):
        with pytest.raises(ValueError, match="power of 2 int"):
            _native_kernel._validate_align(bad)  # type: ignore[arg-type]
    assert _native_kernel._validate_align(16) == 16

    # 2. _is_cas_integrity_error catches "corrupt" without over-matching generic "invalid"/"unsafe".
    assert _ptxas._is_cas_integrity_error(RuntimeError("data corrupt")) is True
    assert _ptxas._is_cas_integrity_error(RuntimeError("blob SHA-256 mismatch")) is True
    assert _ptxas._is_cas_integrity_error(ValueError("invalid option")) is False
    assert _ptxas._is_cas_integrity_error(ValueError("unsafe filename")) is False

    # 3. Online-keyed cubin hits 100% under SLEEK_PTXAS_GUARD=1 and SLEEK_PTX_OFFLINE=1 without calling find_ptxas().
    cache_dir = tmp_path / "cubins_v2"
    cache_dir.mkdir()
    monkeypatch.setenv("SLEEK_PTX_CUBIN_CACHE", str(cache_dir))
    monkeypatch.delenv("SLEEK_PTX_OFFLINE", raising=False)
    monkeypatch.delenv("SLEEK_PTXAS_GUARD", raising=False)

    ptx = ".version 9.0\n.target sm_120a\n.visible .entry k_guard_v2() { ret; }\n"
    monkeypatch.setattr(_ptxas, "find_ptxas", lambda: "/fake/ptxas")
    monkeypatch.setattr(
        _ptxas,
        "parse_ptxas_version",
        lambda *_a, **_kw: {"found": True, "short": "13.5/13.5.79", "raw": "13.5/13.5.79", "path": "/fake/ptxas"},
    )
    monkeypatch.setattr(
        _ptxas.subprocess,
        "run",
        lambda cmd, **_kw: (
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"CUBIN_GUARD_OK"),
            subprocess.CompletedProcess(
                cmd,
                0,
                stdout="",
                stderr="Used 8 registers, 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads",
            ),
        )[1],
    )
    c_online, _ = _ptxas.compile_ptx_to_cubin(ptx, "sm_120a")
    assert c_online == b"CUBIN_GUARD_OK"

    # Drop mem cache and forbid find_ptxas completely.
    _ptxas._CUBIN_MEM_CACHE.clear()
    monkeypatch.setattr(_ptxas, "find_ptxas", lambda: (_ for _ in ()).throw(AssertionError("find_ptxas called!")))
    monkeypatch.setenv("SLEEK_PTXAS_GUARD", "1")
    c_guard, st_guard = _ptxas.compile_ptx_to_cubin(ptx, "sm_120a")
    assert c_guard == c_online and st_guard["stack_bytes"] == 0
    monkeypatch.setenv("SLEEK_PTX_OFFLINE", "1")
    c_off, _ = _ptxas.compile_ptx_to_cubin(ptx, "sm_120a")
    assert c_off == c_online

    # Tampered <content_key>.ref.json pointing to a different valid 24-hex cubin must fail loud.
    import hashlib
    import json as _json

    content_key = hashlib.sha256(f"sm_120a\n{ptx}".encode()).hexdigest()[:24]
    evil_key = "0" * 24
    (cache_dir / f"{evil_key}.cubin").write_bytes(b"EVIL_CUBIN")
    (cache_dir / f"{evil_key}.json").write_text(
        '{"regs": 8, "stack_bytes": 0, "spill_stores": 0, "spill_loads": 0}', encoding="utf-8"
    )
    (cache_dir / f"{content_key}.ref.json").write_text(
        _json.dumps({"content_key": content_key, "cache_key": evil_key, "ptxas_ver": "13.5/13.5.79"}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="tampered PTX cache ref"):
        _ptxas.compile_ptx_to_cubin(ptx, "sm_120a")

    # 4. _record_torch_tensors_stream guards None, records default_stream(dev) on 0, and TypedPtxKernel resolves active stream handle.
    recorded = []

    class _FakeCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def ExternalStream(h, device=None):
            return ("ext", h, device)

        @staticmethod
        def default_stream(device=None):
            return ("default", device)

    class _FakeTensor:
        is_cuda = True
        device = "cuda:0"
        dtype = "float32"
        shape = (4,)

        def data_ptr(self):
            return 4096

        def stride(self):
            return (1,)

        def element_size(self):
            return 4

        def numel(self):
            return 4

        def is_contiguous(self):
            return True

        def record_stream(self, s):
            recorded.append(s)

    fake_torch = type("FakeTorch", (), {"cuda": _FakeCuda})()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    t_obj = _FakeTensor()
    hl._record_torch_tensors_stream((t_obj,), None, device="cuda:0")
    assert recorded == []
    hl._record_torch_tensors_stream((t_obj,), 0, device="cuda:0")
    assert recorded == [("default", "cuda:0")]
    recorded.clear()

    import sleek._native as _sn

    monkeypatch.setattr(_ptxas, "_NATIVE_KERNEL_CACHE", {})
    monkeypatch.setattr(
        _ptxas,
        "NativeKernel",
        lambda image, name: type("NK", (), {"launch": lambda *a, **kw: None})(),
    )
    monkeypatch.setattr(
        _ptxas,
        "compile_ptx_to_cubin",
        lambda src, **_kw: (b"CUBIN", {"stack_bytes": 0, "spill_stores": 0, "spill_loads": 0}),
    )
    monkeypatch.setattr(_native_kernel, "resolve_stream", lambda **_kw: None)
    monkeypatch.setattr(_sn, "current_stream_handle", lambda: 0)
    k = _native_kernel.TypedPtxKernel(
        lambda tgt: f".version 9.0\n.target {tgt}\n.visible .entry k_sn() {{ ret; }}\n",
        name="k_sn",
        sig=_native_kernel.Sig(x=_native_kernel.In("float32"), y=_native_kernel.Out("float32")),
        launch=lambda _b: ((1, 1, 1), (32, 1, 1)),
        lint=False,
    )
    y_obj = _FakeTensor()
    y_obj.data_ptr = lambda: 8192
    k(t_obj, y_obj, target="sm_120a")
    assert recorded == [("default", "cuda:0"), ("default", "cuda:0")]
    recorded.clear()

    monkeypatch.setattr(_sn, "current_stream_handle", lambda: 77)
    k(t_obj, y_obj, target="sm_120a")
    assert recorded == [("ext", 77, "cuda:0"), ("ext", 77, "cuda:0")]


def test_pass_v3_real_cuda_stream_parity_and_cas_hit_ref(monkeypatch, tmp_path):
    """Pass v3: real sleek.cuda.Stream parity across S1b/c, S4, S5, mixed refs; CAS L2 hit writes .ref.json."""
    import sys

    import sleek._cas as _cas
    import sleek._hosted_launch as hl
    import sleek._native as _sn
    from sleek import cuda as _cuda
    from sleek.ptx import _native_kernel, _ptxas

    recorded: list[tuple] = []
    launched: list[int | None] = []
    torch_cur = [777]
    sleek_cur = [0]

    class _FakeTorchTensor:
        def __init__(self, ptr):
            self._ptr = ptr
            self.is_cuda = True
            self.device = "cuda:0"
            self.dtype = "float32"
            self.shape = (4,)

        def data_ptr(self):
            return self._ptr

        def stride(self):
            return (1,)

        def element_size(self):
            return 4

        def numel(self):
            return 4

        def is_contiguous(self):
            return True

        def record_stream(self, s):
            recorded.append(s)

    class _FakeSleekTensor:
        def __init__(self, ptr):
            self._ptr = ptr
            self.is_cuda = True
            self.device = "cuda:0"
            self.dtype = "float32"
            self.shape = (4,)

        def data_ptr(self):
            return self._ptr

        def stride(self):
            return (1,)

        def element_size(self):
            return 4

        def numel(self):
            return 4

        def is_contiguous(self):
            return True

    class _FakeCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def current_stream(_dev=None):
            return type("TS", (), {"cuda_stream": torch_cur[0]})()

        @staticmethod
        def ExternalStream(h, device=None):
            return ("ext", h, device)

        @staticmethod
        def default_stream(device=None):
            return ("default", device)

    fake_torch = type("FakeTorch", (), {"Tensor": _FakeTorchTensor, "cuda": _FakeCuda})()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(hl, "_is_torch_tensor", lambda obj: type(obj) is _FakeTorchTensor)
    monkeypatch.setattr(_sn, "current_stream_handle", lambda: sleek_cur[0])
    monkeypatch.setattr(_ptxas, "_NATIVE_KERNEL_CACHE", {})

    class _SpyNK:
        def __init__(self, image, name):
            pass

        def launch(self, grid, block, args, *, smem=0, stream=None, pdl=False, cluster=None):
            launched.append(_native_kernel._stream_handle_or_none(stream))

    with monkeypatch.context() as mp:
        mp.setattr(_ptxas, "NativeKernel", _SpyNK)
        mp.setattr(
            _ptxas,
            "compile_ptx_to_cubin",
            lambda src, **_kw: (b"CUBIN", {"stack_bytes": 0, "spill_stores": 0, "spill_loads": 0}),
        )

        k = _native_kernel.TypedPtxKernel(
            lambda tgt: f".version 9.0\n.target {tgt}\n.visible .entry k_v3() {{ ret; }}\n",
            name="k_v3",
            sig=_native_kernel.Sig(x=_native_kernel.In("float32"), y=_native_kernel.Out("float32")),
            launch=lambda _b: ((1, 1, 1), (32, 1, 1)),
            lint=False,
        )
        tx = _FakeTorchTensor(4096)
        ty = _FakeTorchTensor(8192)
        sx = _FakeSleekTensor(4096)

        # S1b/c: explicit stream=0 while Sleek current is 555 -> both record_stream and launch use 0.
        sleek_cur[0] = 555
        recorded.clear()
        launched.clear()
        k(tx, ty, target="sm_120a", stream=0)
        assert launched == [0] and recorded == [("default", "cuda:0"), ("default", "cuda:0")]

        recorded.clear()
        launched.clear()
        k(tx, ty, target="sm_120a", stream=_cuda.Stream(handle=0))
        assert launched == [0] and recorded == [("default", "cuda:0"), ("default", "cuda:0")]

        # S4: explicit stream=888 while Sleek current is 555 -> both use 888.
        recorded.clear()
        launched.clear()
        k(tx, ty, target="sm_120a", stream=_cuda.Stream(handle=888))
        assert launched == [888] and recorded == [("ext", 888, "cuda:0"), ("ext", 888, "cuda:0")]

        # S5: stream=None, Sleek current=0, PyTorch current=777 -> both use 777.
        sleek_cur[0] = 0
        torch_cur[0] = 777
        recorded.clear()
        launched.clear()
        k(tx, ty, target="sm_120a", stream=None)
        assert launched == [777] and recorded == [("ext", 777, "cuda:0"), ("ext", 777, "cuda:0")]

        # Mixed (sleek_input, torch_output): stream=None, Sleek=0, PyTorch=777 -> both use 777.
        recorded.clear()
        launched.clear()
        k(sx, ty, target="sm_120a", stream=None)
        assert launched == [777] and recorded == [("ext", 777, "cuda:0")]

    # _HEX24_RE uses \Z (rejects trailing newline).
    assert _ptxas._HEX24_RE.match("a" * 24 + "\n") is None

    # CAS L2 hit writes <content_key>.ref.json so subsequent SLEEK_PTXAS_GUARD=1 hits cleanly.
    home_cache = tmp_path / "cas_home"
    monkeypatch.delenv("SLEEK_PTX_CUBIN_CACHE", raising=False)
    monkeypatch.delenv("SLEEK_PTX_OFFLINE", raising=False)
    monkeypatch.delenv("SLEEK_PTXAS_GUARD", raising=False)
    monkeypatch.setenv("SLEEK_CACHE_DIR", str(home_cache))
    monkeypatch.setenv("SLEEK_CAS_ENABLED", "1")
    ptx = ".version 9.0\n.target sm_120a\n.visible .entry k_cas_ref() { ret; }\n"
    pver = "13.5/13.5.79"
    monkeypatch.setattr(
        _ptxas,
        "parse_ptxas_version",
        lambda *_a, **_kw: {"found": True, "short": pver, "raw": pver, "path": "/fake/ptxas"},
    )
    p_sha = _cas.ptx_norm_sha256(ptx)
    k2 = _cas.level2_key(ptx_norm_sha=p_sha, ptxas_flags=(), target="sm_120a", ptxas_ver=pver)
    _cas.CasStore().put_l2(
        k2,
        blob_bytes={"cubin": b"CAS_CUBIN", "ptx": ptx.encode("utf-8")},
        target="sm_120a",
        ptx_norm_sha=p_sha,
        regs=8,
        stack_bytes=0,
        ptxas_ver=pver,
        extra={"spill_stores": 0, "spill_loads": 0, "smem_bytes": 0, "cmem_bytes": 0},
    )
    _ptxas._CUBIN_MEM_CACHE.clear()
    c_cas, _ = _ptxas.compile_ptx_to_cubin(ptx, "sm_120a")
    assert c_cas == b"CAS_CUBIN"
    assert list((home_cache / "ptx_cubins").glob("*.ref.json")), "CAS L2 hit must write .ref.json"
    _ptxas._CUBIN_MEM_CACHE.clear()
    monkeypatch.setattr(_ptxas, "find_ptxas", lambda: (_ for _ in ()).throw(AssertionError("find_ptxas called!")))
    monkeypatch.setenv("SLEEK_PTXAS_GUARD", "1")
    c_guarded, _ = _ptxas.compile_ptx_to_cubin(ptx, "sm_120a")
    assert c_guarded == b"CAS_CUBIN"
