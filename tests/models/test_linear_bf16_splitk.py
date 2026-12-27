# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU contract and GPU parity tests for ``sleek.models.layers.linear_bf16`` Split-K TC dispatch."""
from __future__ import annotations

import numpy as np
import pytest

import sleek
from sleek import cuda, splitk
from sleek.models import _dsl_ops as D, layers


def _has_cuda() -> bool:
    try:
        return bool(cuda.is_available())
    except Exception:
        return False


def _bf16_cuda(arr_f32: np.ndarray) -> sleek.Tensor:
    return sleek.from_numpy(arr_f32.astype(np.float32)).to(sleek.bfloat16).to("cuda")


def _to_f32_np(t: sleek.Tensor) -> np.ndarray:
    return t.to("cpu").to(sleek.float32).numpy()


def test_linear_bf16_splitk_dispatch_and_workspace_validation_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Split-K vs hosted vs GEMV selection, workspace clamping, and overlap fail-loud on CPU."""

    class _FakeCuda:
        is_cuda = True

        def __init__(self, shape: tuple[int, ...], dt: str, addr: int, *, dev: int = 0) -> None:
            self.shape = shape
            self.dtype = dt
            self._addr = addr
            self._dev = dev

        def is_contiguous(self) -> bool:
            return True

        def numel(self) -> int:
            n = 1
            for d in self.shape:
                n *= d
            return n

        def element_size(self) -> int:
            return 4 if self.dtype == "float32" else 2

        def data_ptr(self) -> int:
            return self._addr

        def reshape(self, *args):
            sh = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list)) else args
            if sh == (-1,):
                return _FakeCuda((self.numel(),), self.dtype, self._addr, dev=self._dev)
            return _FakeCuda(tuple(sh), self.dtype, self._addr, dev=self._dev)

        def __getitem__(self, slc):
            if isinstance(slc, slice):
                stop = self.shape[0] if slc.stop is None else slc.stop
                return _FakeCuda((stop,), self.dtype, self._addr, dev=self._dev)
            raise TypeError(slc)

    calls: list[tuple[str, int, bool]] = []

    monkeypatch.setattr(D, "_check_cuda_contig", lambda name, t, dt, fn: None)
    monkeypatch.setattr(D, "_check_cuda_tensor", lambda name, t, dts, fn: None)
    monkeypatch.setattr(D, "_check_writable", lambda name, t, fn: None)
    monkeypatch.setattr(D, "_check_same_cuda_device", lambda items, fn: 0)
    monkeypatch.setattr(D, "resolve_stream", lambda ref=None, stream=None: None)
    monkeypatch.setattr(D, "_resolve_target_pdl", lambda tgt, pdl: (tgt or "sm_120a", True))
    monkeypatch.setattr(
        splitk,
        "splitk_bf16_gemm",
        lambda a, b, *, split_k, mode, out, workspace, target, stream: (
            calls.append(("splitk", int(split_k), workspace is not None)) or out
        ),
    )
    monkeypatch.setattr(
        D,
        "bf16_gemv_dsl",
        lambda x, w, out, **kw: calls.append(("gemv", 0, False)) or out,
    )
    monkeypatch.setattr(
        D,
        "_try_hosted_kernel",
        lambda name, tgt: (lambda *, a, b, c, stream=None: calls.append(("hosted", 0, False))),
    )
    monkeypatch.setattr(D.hosted, "resolve_target", lambda tgt=None: tgt or "sm_120a")
    class _FakeWS:
        def __init__(self, *, M: int, N: int, split_k: int, partials) -> None:
            self.M = M
            self.N = N
            self.split_k = split_k
            self.partials = partials

        def validate(self, M: int, N: int, sk: int, *, ref=None) -> None:
            _ = (M, N, sk, ref)

    monkeypatch.setattr(splitk, "SplitKWorkspace", _FakeWS)

    # 1. M=16, N=3072, K=12288 on sm_120a with flat workspace -> Split-K TC
    x = _FakeCuda((16, 12288), "bfloat16", 0x1000_0000)
    w = _FakeCuda((3072, 12288), "bfloat16", 0x2000_0000)
    out = _FakeCuda((16, 3072), "bfloat16", 0x3000_0000)
    ws = _FakeCuda((16 * 3072 * 8,), "float32", 0x4000_0000)
    calls.clear()
    layers.linear_bf16(x, w, out, workspace=ws, target="sm_120a")
    assert len(calls) == 1 and calls[0][0] == "splitk" and calls[0][1] > 1 and calls[0][2] is True

    # 2. Small flat workspace clamps split_k to capacity (or 1) without error
    ws_tiny = _FakeCuda((16 * 3072 * 2,), "float32", 0x4000_0000)
    calls.clear()
    layers.linear_bf16(x, w, out, workspace=ws_tiny, target="sm_120a")
    assert calls == [("splitk", 2, True)]

    # 3. use_hosted_gemm=False forces bf16_gemv_dsl (homogeneous PDL graphs)
    calls.clear()
    layers.linear_bf16(x, w, out, use_hosted_gemm=False, workspace=ws, target="sm_120a")
    assert calls == [("gemv", 0, False)]

    # 4. Large prefill M=256, N=3072 on sm_100a defers to 2-CTA tcgen05 hosted bf16_gemm
    x_big = _FakeCuda((256, 3072), "bfloat16", 0x1000_0000)
    w_big = _FakeCuda((3072, 3072), "bfloat16", 0x2000_0000)
    o_big = _FakeCuda((256, 3072), "bfloat16", 0x3000_0000)
    calls.clear()
    layers.linear_bf16(x_big, w_big, o_big, workspace=ws, target="sm_100a")
    assert calls == [("hosted", 0, False)]

    # 5. Workspace overlapping out fails loud
    ws_overlap = _FakeCuda((16 * 3072 * 4,), "float32", 0x3000_0000)
    with pytest.raises(ValueError, match="overlap"):
        layers.linear_bf16(x, w, out, workspace=ws_overlap, target="sm_120a")

    # 6. Pre-launch validation: bad epilogue_vec / partial res_add overlap / out-bias overlap NEVER launch GEMM
    calls.clear()
    with pytest.raises(ValueError, match="row_mul"):
        layers.linear_bf16(x, w, out, epilogue="row_mul", epilogue_vec=None, workspace=ws, target="sm_120a")
    assert calls == []

    stray = _FakeCuda((3072,), "bfloat16", 0x5000_0000)
    with pytest.raises(ValueError, match="epilogue_vec is only valid"):
        layers.linear_bf16(x, w, out, epilogue="none", epilogue_vec=stray, workspace=ws, target="sm_120a")
    assert calls == []

    bias_overlap = _FakeCuda((3072,), "bfloat16", 0x3000_0000)
    with pytest.raises(ValueError, match="overlap"):
        layers.linear_bf16(x, w, out, bias=bias_overlap, workspace=ws, target="sm_120a")
    assert calls == []

    # Partial overlap between out and res_add epilogue_vec must fail loud (distinct base pointers)
    res_partial = _FakeCuda((16, 3072), "bfloat16", 0x3000_0000 + 8 * 3072 * 2)
    with pytest.raises(ValueError, match="overlap"):
        layers.linear_bf16(x, w, out, epilogue="res_add", epilogue_vec=res_partial, workspace=ws, target="sm_120a")
    assert calls == []

    # Exact in-place res_add (same pointer) routes safely to bf16_gemv_dsl
    res_exact = _FakeCuda((16, 3072), "bfloat16", 0x3000_0000)
    calls.clear()
    layers.linear_bf16(x, w, out, epilogue="res_add", epilogue_vec=res_exact, workspace=ws, target="sm_120a")
    assert calls == [("gemv", 0, False)]


def test_linear_bf16_unified_stream_and_foreign_alloc_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify S1-S5 unified stream propagation between Split-K/hosted GEMM, alloc_like, and post-epilogue."""
    import contextlib

    class _FakeCuda:
        is_cuda = True

        def __init__(self, shape: tuple[int, ...], dt: str, addr: int, *, foreign: bool = False) -> None:
            self.shape = shape
            self.dtype = dt
            self._addr = addr
            self.foreign = foreign
            self.recorded_streams: list[object] = []

        def is_contiguous(self) -> bool:
            return True

        def numel(self) -> int:
            n = 1
            for d in self.shape:
                n *= d
            return n

        def element_size(self) -> int:
            return 4 if self.dtype == "float32" else 2

        def data_ptr(self) -> int:
            return self._addr

        def record_stream(self, st: object) -> None:
            self.recorded_streams.append(st)

    events: list[tuple[str, object]] = []
    sentinel_stream = object()
    sentinel_ext = object()

    @contextlib.contextmanager
    def _fake_alloc_stream(ref, eff_st):
        events.append(("alloc_stream", eff_st))
        yield sentinel_ext

    monkeypatch.setattr(D, "_check_cuda_contig", lambda name, t, dt, fn: None)
    monkeypatch.setattr(D, "_check_writable", lambda name, t, fn: None)
    monkeypatch.setattr(D, "_check_same_cuda_device", lambda items, fn: 0)
    monkeypatch.setattr(D, "_pick_stream_ref", lambda items: next((t for _, t in items if getattr(t, "foreign", False)), items[0][1]))
    monkeypatch.setattr(D, "resolve_stream", lambda ref=None, stream=None: sentinel_stream if (stream is None and getattr(ref, "foreign", False)) else stream)
    monkeypatch.setattr(D, "_allocation_stream", _fake_alloc_stream)
    monkeypatch.setattr(D, "alloc_like", lambda ref, shape, dtype="bfloat16": _FakeCuda(shape, dtype, 0x3000_0000, foreign=getattr(ref, "foreign", False)))
    monkeypatch.setattr(D, "_resolve_target_pdl", lambda tgt, pdl: (tgt or "sm_120a", True))
    monkeypatch.setattr(
        splitk,
        "splitk_bf16_gemm",
        lambda a, b, *, split_k, mode, out, workspace, target, stream: events.append(("splitk", stream)) or out,
    )
    monkeypatch.setattr(
        D,
        "row_bias_add_bf16",
        lambda x, b, out, *, target=None, stream=None, pdl=True: events.append(("bias", stream)) or out,
    )
    monkeypatch.setattr(
        D,
        "relu2_bf16",
        lambda x, out, *, target=None, stream=None, pdl=True: events.append(("relu2", stream)) or out,
    )

    x = _FakeCuda((16, 1024), "bfloat16", 0x1000_0000, foreign=False)
    w_foreign = _FakeCuda((1024, 1024), "bfloat16", 0x2000_0000, foreign=True)
    b = _FakeCuda((1024,), "bfloat16", 0x5000_0000, foreign=False)

    out = layers.linear_bf16(x, w_foreign, None, bias=b, epilogue="relu2", target="sm_120a")
    assert events == [
        ("alloc_stream", sentinel_stream),
        ("splitk", sentinel_stream),
        ("bias", sentinel_stream),
        ("relu2", sentinel_stream),
    ]
    assert out.recorded_streams == [sentinel_ext]


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("M", [1, 8, 16, 64])
@pytest.mark.parametrize("epilogue", ["none", "relu2", "row_mul", "res_add"])
def test_linear_bf16_splitk_gpu_parity_and_cudagraph(M: int, epilogue: str) -> None:
    """Verify numerical parity and 0-alloc CUDAGraph capture for linear_bf16 Split-K dispatch."""
    N, K = 1024, 1024
    rng = np.random.default_rng(70100 + M * 19 + len(epilogue))
    x_np = (rng.standard_normal((M, K)) * 0.25).astype(np.float32)
    w_np = (rng.standard_normal((N, K)) * 0.25).astype(np.float32)
    b_np = (rng.standard_normal((N,)) * 0.1).astype(np.float32)

    x_d = _bf16_cuda(x_np)
    w_d = _bf16_cuda(w_np)
    b_d = _bf16_cuda(b_np)
    ws_d = sleek.zeros((M * N * 16,), dtype=sleek.float32, device="cuda")

    x_f64 = _to_f32_np(x_d).astype(np.float64)
    w_f64 = _to_f32_np(w_d).astype(np.float64)
    b_f64 = _to_f32_np(b_d).astype(np.float64)[None, :]
    ref = x_f64 @ w_f64.T + b_f64

    epi_vec = None
    if epilogue == "relu2":
        ref = np.maximum(0.0, ref) ** 2
    elif epilogue == "row_mul":
        g_d = _bf16_cuda((rng.standard_normal((N,)) * 0.5).astype(np.float32))
        epi_vec = g_d
        ref = ref * _to_f32_np(g_d).astype(np.float64)[None, :]
    elif epilogue == "res_add":
        r_d = _bf16_cuda((rng.standard_normal((M, N)) * 0.2).astype(np.float32))
        epi_vec = r_d
        ref = ref + _to_f32_np(r_d).astype(np.float64)

    out_d = sleek.empty((M, N), dtype=sleek.bfloat16, device="cuda")
    # Warmup outside capture
    layers.linear_bf16(x_d, w_d, out_d, bias=b_d, epilogue=epilogue, epilogue_vec=epi_vec, workspace=ws_d)
    cuda.synchronize()

    # Zero-alloc CUDAGraph capture & replay
    g = cuda.CUDAGraph()
    st = cuda.Stream()
    with cuda.graph(g, stream=st):
        layers.linear_bf16(x_d, w_d, out_d, bias=b_d, epilogue=epilogue, epilogue_vec=epi_vec, workspace=ws_d, stream=st)
    out_d.zero_()
    g.replay(st)
    st.synchronize()

    got = _to_f32_np(out_d).astype(np.float64)
    rel_l2 = float(np.linalg.norm(got - ref) / max(1e-12, float(np.linalg.norm(ref))))
    assert rel_l2 < 1.5e-2, f"M={M} epi={epilogue} rel_l2={rel_l2:.5f}"
