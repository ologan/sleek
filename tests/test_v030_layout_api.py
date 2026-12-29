# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Contract tests for the v0.3.0 Wave 2a layout, namespace diet, and front-door API."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import sleek

REPO = Path(__file__).resolve().parents[1]


def test_top_level_import_is_stdlib_only_and_trimmed() -> None:
    code = (
        "import sys; before = set(sys.modules); import sleek; after = set(sys.modules); "
        "added = sorted(m for m in after - before if not m.startswith('sleek') "
        "and m.split('.', 1)[0] not in sys.stdlib_module_names and not m.startswith('_')); "
        "assert not added, added; "
        "assert len(sleek.__all__) == 57, len(sleek.__all__); "
        "assert {'aot', 'bench', 'bisect', 'check', 'lint', 'memory', 'probe'} <= set(sleek.__all__)"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    for removed in (
        "mamba2_ssd_chunk_scan",
        "gated_deltanet_chunk_scan",
        "gated_deltaproduct_chunk_scan",
        "mla_paged_decode",
        "MLACache",
        "PagedKVCache",
        "SplitKWorkspace",
        "fp8_blockwise_gemm",
        "tma_reduce_add_rows",
        "encode_tma_2d_f32",
        "NativeKernel",
        "compile_ptx_to_cubin",
        "PreparedCall",
        "kernels",
        "kernel_handle",
    ):
        assert removed not in sleek.__all__, f"{removed} should not be in sleek.__all__"
        assert not hasattr(sleek, removed)


def test_sleek_ops_is_lazy_and_exposes_promoted_primitives() -> None:
    code = (
        "import sys; before = set(sys.modules); import sleek.ops; after = set(sys.modules); "
        "added = sorted(m for m in after - before if not m.startswith('sleek') "
        "and m.split('.', 1)[0] not in sys.stdlib_module_names and not m.startswith('_')); "
        "assert not added, added"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    import sleek.ops as ops

    for name in (
        "ssm",
        "splitk",
        "blockwise_fp8",
        "tma_reduce",
        "mla",
        "paged_kv",
        "algorithms",
        "cast",
        "copy_strided",
        "gather_rows",
        "mamba2_ssd_chunk_scan",
        "gated_deltanet_chunk_scan",
        "gated_deltaproduct_chunk_scan",
        "mla_paged_decode",
        "MLACache",
        "PagedKVCache",
        "fp8_blockwise_gemm",
        "tma_reduce_add_rows",
        "encode_tma_2d_f32",
    ):
        assert name in ops.__all__, f"{name} missing from sleek.ops.__all__"


def test_sleek_target_and_kernel_callable_front_door() -> None:
    import sleek.kernel as kmod
    import sleek.target as tgt

    assert tgt.resolve is tgt.resolve_target
    for fn in (
        "is_sm10x_target",
        "ptx_version_for",
        "resolve_sm_count",
        "resolve_target",
        "supports_clc",
        "supports_f32x2",
        "supports_pdl",
        "supports_v8_256b",
    ):
        assert hasattr(tgt, fn), f"sleek.target missing {fn}"

    assert callable(sleek.kernel)
    assert callable(kmod)
    assert hasattr(kmod, "compile")
    assert hasattr(kmod, "Kernel")
    assert hasattr(kmod, "DSLKernelHandle")
    assert hasattr(kmod, "ExternalKernelHandle")
    assert hasattr(kmod, "CompiledKernel")
    assert hasattr(kmod, "CompiledAttention")
    with pytest.raises(TypeError, match="requires either"):
        sleek.kernel()


def test_target_default_sms_matches_cards_and_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lock ``sleek.target._TARGET_DEFAULT_SMS`` in 1:1 agreement with ``CARDS`` and ``TARGETS``."""
    import sleek.target as tgt
    from sleek.dsl._core.base import CARDS, TARGETS

    assert CARDS["b300"].num_sms == 148
    assert tgt._TARGET_DEFAULT_SMS["sm_103"] == 148
    for card_key, card in CARDS.items():
        prefix = card.arch[:6]
        assert prefix in tgt._TARGET_DEFAULT_SMS, f"missing prefix {prefix!r} for card {card_key!r}"
        assert tgt._TARGET_DEFAULT_SMS[prefix] == card.num_sms, (
            f"_TARGET_DEFAULT_SMS[{prefix!r}]={tgt._TARGET_DEFAULT_SMS[prefix]} != "
            f"CARDS[{card_key!r}].num_sms={card.num_sms}"
        )

    monkeypatch.setattr(tgt, "_probe_live_device_cap_and_sms", lambda: None)
    monkeypatch.delenv("SLEEK_TARGET", raising=False)
    for arch, target_obj in TARGETS.items():
        prefix = arch[:6]
        assert tgt._TARGET_DEFAULT_SMS[prefix] == target_obj.num_sms, (arch, target_obj.num_sms)
        assert tgt.resolve_sm_count(arch) == target_obj.num_sms, (arch, target_obj.num_sms)


def test_deduped_graph_exports_and_models_serve() -> None:
    import sleek.dsl as dsl
    import sleek.graph as graph
    import sleek.models.serve as serve
    import sleek.models.training as tr

    for sym in ("StepGraph", "SlabPlan", "TensorSpec"):
        assert sym in graph.__all__
        assert sym not in dsl.__all__
        assert sym not in tr.__all__
    assert "NativeKernel" not in graph.__all__
    assert "ContinuousBatchEngine" in serve.__all__
    assert "SleekServingServer" in serve.__all__
    assert "GpuSampler" in serve.__all__


def test_tensor_host_bf16_roundtrip_and_typed_ptx_validation() -> None:
    arr = np.array([1.0, -2.5, 0.33333334, 42.0], dtype=np.float32)
    t = sleek.tensor(arr, dtype=sleek.bfloat16)
    assert t.dtype is sleek.bfloat16
    decoded = t.numpy(dtype=np.float32)
    assert decoded.dtype == np.float32
    np.testing.assert_allclose(decoded, arr, rtol=1e-2, atol=1e-3)

    from sleek.ptx import In, Out, Sig, f32, grid, u32

    sig = Sig(a=In(sleek.bfloat16), out=Out(sleek.bfloat16, like="a"), n=u32.numel("a"), scale=f32)
    hdr = sig.param_header_lines()
    assert len(hdr) == 4
    assert ".param .u64 p_a" in hdr[0]
    assert ".param .u32 p_n" in hdr[2]
    g, b = grid.elementwise("n", block=256)({"n": 513})
    assert g == (3, 1, 1) and b == (256, 1, 1)

    host_t = sleek.zeros((4,), dtype=sleek.bfloat16)
    with pytest.raises(TypeError, match="must reside on CUDA"):
        sig.validate_and_bind((host_t, host_t, 1.0), {}, fn_name="demo")

    # Enforce no_alias overlap detection and verify TypedPtxKernel passes smem= (not shared_mem=).
    class _FakeCudaT:
        is_cuda = True
        dtype = sleek.bfloat16
        shape = (4,)
        _ro = False

        def __init__(self, ptr: int) -> None:
            self._ptr = ptr

        def is_contiguous(self) -> bool:
            return True

        def stride(self) -> tuple[int, ...]:
            return (1,)

        def numel(self) -> int:
            return 4

        def element_size(self) -> int:
            return 2

        def data_ptr(self) -> int:
            return self._ptr

    sig_na = Sig(a=In(sleek.bfloat16), out=Out(sleek.bfloat16, like="a", no_alias=("a",)), n=u32.numel("a"), scale=f32)
    with pytest.raises(ValueError, match="must not alias a"):
        sig_na.validate_and_bind((_FakeCudaT(0x1000), _FakeCudaT(0x1000), 1.0), {}, fn_name="demo")

    from sleek.ptx import typed_ptx

    seen_launch: dict[str, object] = {}

    class _FakeNK:
        def launch(self, *, grid, block, args, smem=0, stream=None, **_kw):
            seen_launch.update(grid=grid, block=block, args=args, smem=smem, stream=stream)

    @typed_ptx(sig=sig_na, launch=grid.elementwise("n", block=256), shared_mem=128)
    def _dummy_k(target: str) -> str:
        return ""

    _dummy_k._compile_for = lambda _tgt: _FakeNK()  # type: ignore[method-assign]
    out_buf = _FakeCudaT(0x2000)
    res = _dummy_k(_FakeCudaT(0x1000), out_buf, 1.5, target="sm_120a", stream=0)
    assert res is out_buf
    assert seen_launch["smem"] == 128
    assert seen_launch["grid"] == (1, 1, 1) and seen_launch["block"] == (256, 1, 1)


@pytest.mark.compile
def test_ops_cast_and_copy_strided_compile_zero_spills() -> None:
    """Verify sleek.ops.{cast,copy_strided} CuTe DSL AOT factories compile with 0 B spills."""
    from sleek._aot import compile_cute_factory_aot

    for src_dt, dst_dt in (("float32", "bfloat16"), ("bfloat16", "float32")):
        art = compile_cute_factory_aot(
            "sleek.ops._basic_cute",
            "make_cast_kernel",
            factory_kwargs={"src_dt": src_dt, "dst_dt": dst_dt},
            target="sm_120a",
            name=f"ops_cast_{src_dt}_to_{dst_dt}",
        )
        assert isinstance(art.stack_bytes, int) and not isinstance(art.stack_bytes, bool)
        assert art.stack_bytes == 0, f"{art.name} spilled {art.stack_bytes} B"

    for eb in (2, 4):
        art = compile_cute_factory_aot(
            "sleek.ops._basic_cute",
            "make_copy_strided_2d_kernel",
            factory_kwargs={"elem_bytes": eb},
            target="sm_120a",
            name=f"ops_copy_strided_2d_{eb}b",
        )
        assert isinstance(art.stack_bytes, int) and not isinstance(art.stack_bytes, bool)
        assert art.stack_bytes == 0, f"{art.name} spilled {art.stack_bytes} B"


def test_migration_ledger_and_compile_target_no_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = json.loads((REPO / "docs" / "v030_migration_ledger.json").read_text(encoding="utf-8"))
    assert ledger["target_version"] == "0.3.0"
    assert "sleek.mamba2_ssd_chunk_scan" in ledger["renames"]
    assert "sleek.ops.cast" in ledger["added"]

    # Ensure _compile.compile(..., use_tuned=True) never leaks probe_prog.target and never swallows RuntimeError.
    from sleek import _compile
    from sleek.dsl._verify import autotune_core

    class _FakeProg:
        graph = object()

    prog = _FakeProg()

    def _boom(_p):
        raise RuntimeError("boom-unexpected")

    monkeypatch.setattr("sleek.dsl._core.plan.core.make_plan", _boom)
    monkeypatch.setattr(autotune_core, "TuneCache", lambda *_a, **_k: None)
    with pytest.raises(RuntimeError, match="boom-unexpected"):
        _compile.compile(prog, target="sm_100f", use_tuned=True)
    assert not hasattr(prog, "target")


def test_ops_out_validation_and_foreign_stream_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject CPU/strided ``out`` and avoid Sleek-context ``out.copy_`` on foreign tensors."""
    import sleek.ops._basic as basic_mod

    class _FakeT:
        def __init__(self, *, ptr: int, shape: tuple[int, ...], is_cuda: bool, contig: bool, ro: bool = False) -> None:
            self._ptr = ptr
            self.shape = shape
            self.is_cuda = is_cuda
            self._contig = contig
            self.dtype = sleek.float32
            self._ro = ro
            self.copied = False

        def is_contiguous(self) -> bool:
            return self._contig

        def stride(self) -> tuple[int, ...]:
            return (self.shape[-1], 1) if self._contig else (self.shape[-1] * 2, 2)

        def numel(self) -> int:
            n = 1
            for d in self.shape:
                n *= d
            return n

        def element_size(self) -> int:
            return 4

        def data_ptr(self) -> int:
            return self._ptr

        def copy_(self, _src) -> None:
            self.copied = True

    cuda_x = _FakeT(ptr=0x1000, shape=(4, 4), is_cuda=True, contig=True)
    cpu_out = _FakeT(ptr=0x2000, shape=(4, 4), is_cuda=False, contig=True)
    strided_out = _FakeT(ptr=0x3000, shape=(4, 4), is_cuda=True, contig=False)
    cuda_out = _FakeT(ptr=0x4000, shape=(4, 4), is_cuda=True, contig=True)

    with pytest.raises(TypeError, match="out tensor must reside on CUDA"):
        basic_mod.cast(cuda_x, sleek.float32, out=cpu_out, target="sm_120a")
    with pytest.raises(ValueError, match="out tensor must be contiguous"):
        basic_mod.cast(cuda_x, sleek.float32, out=strided_out, target="sm_120a")
    with pytest.raises(TypeError, match="out tensor must reside on CUDA"):
        basic_mod.copy_strided(cuda_x, out=cpu_out, target="sm_120a")

    launched: list[tuple[int, tuple, tuple]] = []
    recorded: list[tuple[tuple, int, int | None]] = []

    class _FakeLauncher:
        def launch(self, stream_handle, *values, keep_tensors=()):
            launched.append((stream_handle, values, keep_tensors))

    monkeypatch.setattr(basic_mod, "_get_cast_launcher", lambda *_a: _FakeLauncher())
    monkeypatch.setattr(basic_mod, "_get_copy_strided_launcher", lambda *_a: _FakeLauncher())
    monkeypatch.setattr(basic_mod, "resolve_stream", lambda **_k: 777)
    monkeypatch.setattr(basic_mod, "resolve_stream_handle", lambda **_k: 777)
    monkeypatch.setattr(basic_mod, "_check_primary_cuda_device", lambda *_a: None)
    monkeypatch.setattr(basic_mod, "_check_same_cuda_device", lambda *_a: 0)
    monkeypatch.setattr(
        basic_mod,
        "_record_torch_tensors_stream",
        lambda ts, h, device=None: recorded.append((ts, h, device)),
    )
    res = basic_mod.cast(cuda_x, sleek.float32, out=cuda_out, stream=777, target="sm_120a")
    assert res is cuda_out
    assert not cuda_out.copied
    assert launched == [(777, (0x1000, 0x4000, 16), (cuda_x, cuda_out))]

    launched.clear()
    res_self = basic_mod.cast(cuda_x, sleek.float32, out=cuda_x, stream=777, target="sm_120a")
    assert res_self is cuda_x and launched == []

    # Overlap & alignment & int32-limit refusals
    overlap_x = _FakeT(ptr=0x1000, shape=(4, 4), is_cuda=True, contig=True)
    overlap_y = _FakeT(ptr=0x1004, shape=(4, 4), is_cuda=True, contig=True)
    with pytest.raises(ValueError, match="overlapping"):
        basic_mod.cast(overlap_x, sleek.float32, out=overlap_y, stream=777, target="sm_120a")

    unaligned = _FakeT(ptr=0x1001, shape=(4, 4), is_cuda=True, contig=True)
    with pytest.raises(ValueError, match="aligned"):
        basic_mod.cast(unaligned, sleek.float32, out=cuda_out, stream=777, target="sm_120a")

    transposed = _FakeT(ptr=0x1000, shape=(4, 4), is_cuda=True, contig=False)
    transposed.stride = lambda: (1, 4)
    with pytest.raises(ValueError, match="overlapping"):
        basic_mod.copy_strided(transposed, out=overlap_x, stream=777, target="sm_120a")

    # Strided non-tight overlap repros (#129 & #131)
    # Repro 1 (#129): (16, 16) f32 buf[:, :2] vs buf[4:6, :]
    s_wide = _FakeT(ptr=0x10000, shape=(16, 2), is_cuda=True, contig=False)
    s_wide.stride = lambda: (16, 1)
    o_mid = _FakeT(ptr=0x10000 + 4 * 16 * 4, shape=(16, 2), is_cuda=True, contig=True)
    with pytest.raises(ValueError, match="overlapping"):
        basic_mod.copy_strided(s_wide, out=o_mid, stream=777, target="sm_120a")

    # Repro 2 (#131): (4, 4) stride (100, 1) at 0x10000 vs (4, 4) stride (4, 1) at 0x10190
    s_gap = _FakeT(ptr=0x10000, shape=(4, 4), is_cuda=True, contig=False)
    s_gap.stride = lambda: (100, 1)
    o_gap = _FakeT(ptr=0x10190, shape=(4, 4), is_cuda=True, contig=True)
    with pytest.raises(ValueError, match="overlapping"):
        basic_mod.copy_strided(s_gap, out=o_gap, stream=777, target="sm_120a")

    # Bool rejected for dims / strides
    b_dims = _FakeT(ptr=0x20000, shape=(True, 4), is_cuda=True, contig=False)
    b_dims.stride = lambda: (4, 1)
    with pytest.raises(TypeError, match="bool"):
        basic_mod.copy_strided(b_dims, out=cuda_out, stream=777, target="sm_120a")
    b_stride = _FakeT(ptr=0x20000, shape=(4, 4), is_cuda=True, contig=False)
    b_stride.stride = lambda: (True, 1)
    with pytest.raises(TypeError, match="bool"):
        basic_mod.copy_strided(b_stride, out=cuda_out, stream=777, target="sm_120a")

    huge = _FakeT(ptr=0x1000, shape=(0x80000000,), is_cuda=True, contig=True)
    with pytest.raises(ValueError, match="int32 grid limit"):
        basic_mod.cast(huge, sleek.float32, out=cuda_out, stream=777, target="sm_120a")

    # Capture guard when out is None even for n == 0
    monkeypatch.setattr(basic_mod._capture, "depth", 1)
    empty_x = _FakeT(ptr=0x1000, shape=(0,), is_cuda=True, contig=True)
    with pytest.raises(sleek.CaptureError):
        basic_mod.cast(empty_x, sleek.bfloat16, stream=777, target="sm_120a")
    monkeypatch.setattr(basic_mod._capture, "depth", 0)


def test_kernel_handle_inspect_bind_and_check_cpu(monkeypatch) -> None:
    from sleek.kernel import kernel

    h = kernel("rms_norm")
    seen: list[tuple[str, object]] = []

    monkeypatch.setattr(h, "_get_program", lambda target=None, dims=None: seen.append(("prog", target)) or "P")
    monkeypatch.setattr(
        h,
        "_load",
        lambda: seen.append(("load", None))
        or type("_FakeHosted", (), {"prepare": lambda self, *a, **kw: ("prepared", a, kw)})(),
    )
    import sleek._aot as aot_mod
    import sleek.dsl.inspect as insp_mod

    monkeypatch.setattr(aot_mod, "compile_program_aot", lambda prog, target=None: ("ART", prog, target))
    monkeypatch.setattr(insp_mod, "inspect_artifact", lambda art, target=None, **kw: (art, target))
    assert h.inspect(target="sm_120a") == (("ART", "P", "sm_120a"), "sm_120a")
    assert h.bind(1, x=2) == ("prepared", (1,), {"x": 2})
    assert ("prog", "sm_120a") in seen and ("load", None) in seen

    # Zero-size exact oracle in ExternalKernelHandle._sleek_oracle must not crash on np.max
    import numpy as np

    eh = kernel(
        name="ext_empty",
        external=lambda *_a, **_kw: None,
        reference=lambda x: x,
        probe=lambda: ({"x": np.zeros((0,), dtype=np.float32)}, {"y": ((0,), "float32")}),
    )
    import sleek.dsl._verify._cuda as vcuda

    monkeypatch.setattr(vcuda, "from_np", lambda a, *_x: a)
    monkeypatch.setattr(vcuda, "zeros", lambda sh, dt: np.zeros(sh, dtype=dt))
    monkeypatch.setattr(vcuda, "to_np", lambda a: np.asarray(a))
    monkeypatch.setattr(vcuda, "synchronize", lambda: None)
    b = type("_B", (), {"compiled": staticmethod(lambda x, y: None)})()
    rep = eh._sleek_oracle(b)
    assert rep["class"] == "exact"


def test_torch_check_preserves_bf16_callable_dtype_and_optim_keys(monkeypatch) -> None:
    import ast
    import importlib.util
    import sys
    import types
    from pathlib import Path

    import numpy as np

    # Load torch/_check.py without importing sleek.torch/__init__.py (which requires real torch).
    pkg_stub = types.ModuleType("sleek.torch")
    pkg_stub.__path__ = [str(Path(__file__).resolve().parents[1] / "python" / "sleek" / "torch")]
    monkeypatch.setitem(sys.modules, "sleek.torch", pkg_stub)
    check_path = Path(__file__).resolve().parents[1] / "python" / "sleek" / "torch" / "_check.py"
    spec = importlib.util.spec_from_file_location("sleek.torch._check_unit", check_path)
    assert spec is not None and spec.loader is not None
    tc = importlib.util.module_from_spec(spec)
    tc.__package__ = "sleek.torch"
    spec.loader.exec_module(tc)

    class _FakeTorchT:
        __module__ = "torch"

        def __init__(self, arr_u16):
            self._arr = arr_u16
            self.dtype = "torch.bfloat16"
            self.device = type("_D", (), {"type": "cpu"})()

    monkeypatch.setattr(tc, "_is_torch_tensor", lambda x: isinstance(x, _FakeTorchT))
    monkeypatch.setattr(
        tc,
        "to_numpy_with_dtype",
        lambda x: (x._arr, x.dtype.removeprefix("torch.")) if isinstance(x, _FakeTorchT) else (x, None),
    )
    a_u16 = sleek.tensor(np.array([1.0, -2.5, 0.25], dtype=np.float32)).to(sleek.bfloat16).numpy()
    b_u16 = sleek.tensor(np.array([1.0, -2.5, 0.25], dtype=np.float32)).to(sleek.bfloat16).numpy()
    rep = tc.check_torch(lambda x: _FakeTorchT(x), lambda x: _FakeTorchT(b_u16), inputs=a_u16, tol="exact")
    assert rep.passed and rep.dtype == "bfloat16"

    # Regression 1: probes=0 with input_factory must raise ValueError
    with pytest.raises(ValueError, match="probes=0"):
        tc.check_torch(lambda x: _FakeTorchT(x), lambda x: _FakeTorchT(x), input_factory=lambda sz: np.zeros((sz,), np.uint16), probes=0)

    # Regression 2: raising probe is caught and recorded as failed ProbeCaseResult
    def _maybe_boom(x):
        if len(x) == 1:
            raise RuntimeError("boom on size 1")
        return _FakeTorchT(x)

    rep_err = tc.check_torch(
        _maybe_boom,
        lambda x: _FakeTorchT(x),
        input_factory=lambda sz: np.zeros((sz,), np.uint16),
        probes=3,
        tol="exact",
    )
    assert not rep_err.passed and any("boom on size 1" in p.error for p in rep_err.probe_results)

    # Regression 3: mixed-dtype callables (float32 vs bfloat16, dtype=None) track each dtype independently
    def _f32_t(arr):
        t = _FakeTorchT(arr.astype(np.float32))
        t.dtype = "torch.float32"
        return t

    rep_mix = tc.check_torch(
        lambda x: _f32_t(np.array([1.0, -2.5, 0.25], np.float32)),
        lambda x: _FakeTorchT(b_u16),
        inputs=a_u16,
        tol="bf16",
    )
    assert rep_mix.passed and rep_mix.dtype == "float32"

    # Regression 4: probes > 8 is NOT truncated
    rep_12 = tc.check_torch(
        lambda x: _FakeTorchT(x),
        lambda x: _FakeTorchT(x),
        input_factory=lambda sz: np.zeros((sz,), np.uint16),
        probes=12,
        tol="exact",
    )
    assert rep_12.passed and len(rep_12.probe_results) == 12

    # Regression 5: inputs= AND input_factory= both execute
    seen_shapes: list[int] = []

    def _rec_fn(x):
        seen_shapes.append(len(x))
        return _FakeTorchT(x)

    rep_both = tc.check_torch(
        _rec_fn,
        lambda x: _FakeTorchT(x),
        inputs=a_u16,
        input_factory=lambda sz: np.zeros((sz,), np.uint16),
        probes=2,
        tol="exact",
    )
    assert rep_both.passed and len(a_u16) in seen_shapes and len(rep_both.probe_results) == 2

    # Verify torch/_optim.py keys include dev_id and allow_spill and fallback DSL calls pass stream=raw_stream
    opt_src = (Path(__file__).resolve().parents[1] / "python" / "sleek" / "torch" / "_optim.py").read_text(encoding="utf-8")
    tree = ast.parse(opt_src)
    assert "dev_id" in opt_src and "bool(self.allow_spill)" in opt_src
    assert opt_src.count("stream=raw_stream") >= 3, "expected stream=raw_stream on nk.launch and both DSL k(...) calls"
    del tree


@pytest.mark.gpu
def test_ops_cast_and_copy_strided_live_gpu() -> None:
    import numpy as np

    import sleek.ops as ops

    rng = np.random.default_rng(123)
    # 1. ops.cast across f32 <-> bf16 and f32 <-> f16 (bit-exact vs host conversion)
    x_f32_np = rng.standard_normal((137,)).astype(np.float32)
    x_f32 = sleek.tensor(x_f32_np).to("cuda")
    for dst_dt in (sleek.bfloat16, sleek.float16):
        got = ops.cast(x_f32, dst_dt)
        want = sleek.tensor(x_f32_np).to(dst_dt).numpy()
        assert np.array_equal(got.cpu().numpy(), want), f"cast f32->{dst_dt.name} mismatch"
        rt = ops.cast(got, sleek.float32)
        want_rt = sleek.tensor(x_f32_np).to(dst_dt).to(sleek.float32).numpy()
        assert np.array_equal(rt.cpu().numpy(), want_rt), f"cast {dst_dt.name}->f32 mismatch"

    # 2. ops.copy_strided across 1/2/4/8 byte widths on transposed 2-D tensors
    for np_dt, sk_dt in (
        (np.uint8, sleek.uint8),
        (np.uint16, sleek.uint16),
        (np.float32, sleek.float32),
        (np.float64, sleek.float64),
    ):
        arr = rng.integers(0, 100, size=(19, 23)).astype(np_dt) if np.issubdtype(np_dt, np.integer) else rng.standard_normal((19, 23)).astype(np_dt)
        dev_t = sleek.tensor(arr, dtype=sk_dt).to("cuda").T
        assert not dev_t.is_contiguous()
        got = ops.copy_strided(dev_t)
        assert got.is_contiguous()
        assert np.array_equal(got.cpu().numpy(), np.ascontiguousarray(arr.T)), f"copy_strided {sk_dt.name} mismatch"

    # 3. Overlap refusals on real CUDA tensors
    full = sleek.tensor(x_f32_np).to("cuda")
    with pytest.raises(ValueError, match="overlapping"):
        ops.cast(full[:-1], sleek.float32, out=full[1:])
    mat = sleek.tensor(rng.standard_normal((16, 16)).astype(np.float32)).to("cuda")
    with pytest.raises(ValueError, match="overlapping"):
        ops.copy_strided(mat.T, out=mat)
