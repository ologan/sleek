# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU, compile/PTX/spill, and GPU parity/CUDAGraph tests for ``multi_linear_gemm``."""
from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import sleek
import sleek.quant as Q
import sleek.quant._cute_ops as _cute_ops
import sleek.quant._gemm as G
import sleek_ptx
from sleek import _capture, _native
from sleek._aot import dsl_ptx_for, precompile_cute_factories
from sleek._errors import CaptureError
from sleek.cuda import CUDAGraph, Event, graph, synchronize
from sleek.ptx import supports_l2_256b_hint

_COMPILE_TARGETS = ("sm_120a", "sm_100f")


def _has_cuda() -> bool:
    try:
        return bool(sleek.cuda.is_available())
    except Exception:
        return False


class _DummyCuda:
    is_cuda = True

    def __init__(self, shape: tuple[int, ...], dt: str, addr: int) -> None:
        self.shape = shape
        self.dtype = sleek._dtype.by_name(dt)
        self.device = "cuda:0"
        self._addr = addr
        self._base = types.SimpleNamespace(version=0)

    def is_contiguous(self) -> bool:
        return True

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def element_size(self) -> int:
        return int(self.dtype.itemsize)

    def data_ptr(self) -> int:
        return self._addr


def _to_cuda_bf16(arr: np.ndarray):
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    u16 = (
        (u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
    ).astype(np.uint16)
    return sleek.from_numpy(u16).view(sleek.bfloat16).to("cuda")


def _bf16_cuda_to_f32(t) -> np.ndarray:
    u16 = t.view(sleek.uint16).cpu().numpy()
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _f32_np_to_bf16_f32(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    u16 = (
        (u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
    ).astype(np.uint16)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _rel_l2(got: np.ndarray, ref: np.ndarray) -> float:
    diff = np.linalg.norm((got.astype(np.float64) - ref.astype(np.float64)).ravel())
    denom = np.linalg.norm(ref.astype(np.float64).ravel())
    return float(diff / max(denom, 1e-12))


def _check_ptx_strict(art, label: str, *, expect_pdl: bool = True) -> str:
    ptx_src = dsl_ptx_for(art)
    assert type(art.stack_bytes) is int and art.stack_bytes == 0, f"spill in {label}: {art.stack_bytes!r}"
    assert "atom." not in ptx_src, f"unexpected atomic in {label}"
    reports = sleek_ptx.lint_text(ptx_src)
    assert reports, f"empty lint report for {label}"
    v = sleek_ptx.verdict(reports)
    assert v in ("pass", "vacuous"), f"lint_text failed for {label}: {v} {sleek_ptx.reasons(reports)}"
    for fn in reports:
        for sec in (
            "mbar_elect",
            "barriers",
            "pdl",
            "tcgen05",
            "isa",
            "cp_async",
            "bulk",
            "proxy_fence",
            "tensormap",
        ):
            viols = fn.get(sec, {}).get("violations", [])
            assert not viols, f"{sec} violation in {label}: {viols}"
    pdl_rep = sleek_ptx.pdl_lint_text(ptx_src)
    if expect_pdl:
        assert pdl_rep.get("verdict") == "pass", f"pdl_lint failed for {label}: {pdl_rep}"
        assert pdl_rep.get("entry_wait_ok") is True, f"pdl entry_wait_ok=False for {label}: {pdl_rep}"

    # Verify strict CLI check including SLK-BAR-002 & SLK-PDL-003
    art_path = Path(str(art.ptx_path)) if getattr(art, "ptx_path", None) else None
    if art_path is not None and art_path.exists():
        cmd = [sys.executable, "-m", "sleek_ptx", "check", "--max-stack", "0", "--strict"]
        if expect_pdl:
            cmd.extend(["--pdl-entry-wait", "--pdl-expected"])
        cmd.append(str(art_path))
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"sleek-ptx check failed for {label}:\n{res.stdout}\n{res.stderr}"
    else:
        chk = sleek_ptx.check_artifact(
            ptx_text=ptx_src,
            strict=True,
            max_stack=0,
            pdl_entry_wait=expect_pdl,
            pdl_expected=expect_pdl,
        )
        errs = [f for f in chk.get("findings", []) if f.get("severity") == "error"]
        assert chk.get("ok") is True and not errs, f"sleek_ptx.check_artifact failed for {label}: {chk}"
    return ptx_src


# ---------------------------------------------------------------------------
# 1. CPU Descriptor, Scratch Shape, Spec, Validation & CUDAGraph Tests
# ---------------------------------------------------------------------------


def test_build_multi_linear_desc_rows_per_cta_and_fmt_ids():
    """Preserve fmt_id mapping (0=BF16, 1=MXFP8, 2=NVFP4) and support rows_per_cta in (4, 32, 64)."""
    assert Q._MULTI_FMT_TO_ID["bf16"] == 0
    assert Q._MULTI_FMT_TO_ID["bfloat16"] == 0
    assert Q._MULTI_FMT_TO_ID["mxfp8"] == 1
    assert Q._MULTI_FMT_TO_ID["nvfp4"] == 2

    segs = [
        {"fmt": "bf16", "N": 12, "w_ptr": 0x10000, "out_ptr": 0x50000, "out_col_offset": 3, "out_stride": 201},
        {"fmt": "mxfp8", "N": 96, "w_ptr": 0x20000, "sc_ptr": 0x28000, "out_ptr": 0x50000, "out_col_offset": 15, "out_stride": 201},
        {"fmt": "nvfp4", "N": 4, "w_ptr": 0x30000, "sc_ptr": 0x38000, "s2_ptr": 0x39000, "out_ptr": 0x50000, "out_col_offset": 111, "out_stride": 201},
    ]
    d4, t4 = Q.build_multi_linear_desc(segs)
    assert t4 == 3 + 24 + 1
    assert int(d4[0, 1] & 0xFFFFFFFF) == 0 and int(d4[0, 1] >> 32) == 12
    assert int(d4[1, 1] & 0xFFFFFFFF) == 1 and int(d4[1, 1] >> 32) == 96
    assert int(d4[2, 1] & 0xFFFFFFFF) == 2 and int(d4[2, 1] >> 32) == 4
    assert int(d4[0, 6]) == 0x50000 + 3 * 2
    assert int(d4[1, 6]) == 0x50000 + 15 * 2
    assert int(d4[2, 6]) == 0x50000 + 111 * 2
    assert int(d4[0, 2]) == 201

    d32, t32 = Q.build_multi_linear_desc(segs, rows_per_cta=32)
    assert t32 == 1 + 3 + 1
    assert (int(d32[0, 0] & 0xFFFFFFFF), int(d32[0, 0] >> 32)) == (0, 1)
    assert (int(d32[1, 0] & 0xFFFFFFFF), int(d32[1, 0] >> 32)) == (1, 4)
    assert (int(d32[2, 0] & 0xFFFFFFFF), int(d32[2, 0] >> 32)) == (4, 5)

    d64, t64 = Q.build_multi_linear_desc(segs, rows_per_cta=64)
    assert t64 == 1 + 2 + 1
    assert (int(d64[0, 0] & 0xFFFFFFFF), int(d64[0, 0] >> 32)) == (0, 1)
    assert (int(d64[1, 0] & 0xFFFFFFFF), int(d64[1, 0] >> 32)) == (1, 3)
    assert (int(d64[2, 0] & 0xFFFFFFFF), int(d64[2, 0] >> 32)) == (3, 4)

    for bad in (0, -4, 16, 128):
        with pytest.raises(ValueError, match="rows_per_cta"):
            Q.build_multi_linear_desc(segs, rows_per_cta=bad)
    with pytest.raises(TypeError, match="rows_per_cta"):
        Q.build_multi_linear_desc(segs, rows_per_cta=True)  # type: ignore[arg-type]


def test_multi_linear_gemm_scratch_shape_and_aot_specs_cpu():
    """Verify scratch shape, 12-spec bundle, pre-Hopper PDL clamp, L2::256B gating, and dedup under include_gemm."""
    assert Q.multi_linear_gemm_scratch_shape(7, 16, 4) == (4, 16, 448)
    assert Q.multi_linear_gemm_scratch_shape(7, 16, 4, rows_per_cta=32) == (4, 16, 224)
    with pytest.raises(ValueError, match="total_ctas"):
        Q.multi_linear_gemm_scratch_shape(0, 16, 2)
    with pytest.raises(TypeError, match="split_k"):
        Q.multi_linear_gemm_scratch_shape(4, 16, True)  # type: ignore[arg-type]

    for tgt in ("sm_80", "sm_89", "sm_100f", "sm_100a", "sm_103f", "sm_120a"):
        specs = Q.list_multi_linear_gemm_aot_specs(tgt, pdl=True)
        assert len(specs) == 12
        names = [s["name"] for s in specs]
        assert len(set(names)) == 12
        want_l2 = supports_l2_256b_hint(tgt)
        for s in specs:
            assert s["allow_spill"] is False
            if s["qualname"] == "make_multi_linear_gemm_kernel":
                assert s["factory_kwargs"]["l2_256b"] is want_l2
            if tgt in ("sm_80", "sm_89"):
                assert s["factory_kwargs"]["pdl"] is False
                assert s["name"].endswith("_nopdl")
            else:
                assert s["factory_kwargs"]["pdl"] is True
                assert not s["name"].endswith("_nopdl")

        gemm_bundle = Q.list_quant_gemm_aot_specs(tgt)
        assert len(gemm_bundle) == 94
        gemm_names = [s["name"] for s in gemm_bundle]
        assert len(set(gemm_names)) == 94
        assert set(names).issubset(set(gemm_names))

    # precompile_quant_kernels includes multi_linear_gemm ONLY under include_gemm=True
    captured: list[str] = []
    orig_pc = Q.precompile_cute_factories
    try:
        Q.precompile_cute_factories = lambda specs, max_workers=None: (captured.extend(s["name"] for s in specs) or [])  # type: ignore[assignment]
        Q.precompile_quant_kernels("sm_120a", include_gemm=False, include_gemv=False, include_multi_linear=True)
        assert not any(n.startswith("sleek_multi_linear_gemm") for n in captured)
        captured.clear()
        Q.precompile_quant_kernels("sm_120a", include_gemm=True, include_gemv=False, include_multi_linear=False)
        assert sum(n.startswith("sleek_multi_linear_gemm") for n in captured) == 10
        assert sum(n.startswith("sleek_multi_linear_splitk_reduce") for n in captured) == 2
        assert len(captured) == len(set(captured))
    finally:
        Q.precompile_cute_factories = orig_pc  # type: ignore[assignment]


def test_multi_linear_gemm_validation_device_key_and_capture_safety_cpu(monkeypatch: pytest.MonkeyPatch):
    """Verify split_k/alignment/overlap guards, per-device cache keys, pre-launch runner resolution, and capture keep."""
    x = _DummyCuda((16, 128), "bfloat16", 0x10000)
    desc = _DummyCuda((3, 8), "uint64", 0x20000)
    ws = _DummyCuda((2, 16, 256), "float32", 0x30000)
    keep_out = _DummyCuda((16, 200), "bfloat16", 0x40000)

    # Explicit split_k > 1 rejected for K % 64 != 0 or K < split_k * 64
    with pytest.raises(ValueError, match="K % 64 == 0"):
        Q.multi_linear_gemm(_DummyCuda((16, 96), "bfloat16", 0x10000), desc, 4, 3, split_k=2, scratch=ws)
    with pytest.raises(ValueError, match="K >= 256"):
        Q.multi_linear_gemm(x, desc, 4, 3, split_k=4, scratch=_DummyCuda((4, 16, 256), "float32", 0x30000))
    with pytest.raises(TypeError, match="split_k"):
        Q.multi_linear_gemm(x, desc, 4, 3, split_k=True)  # type: ignore[arg-type]

    # bool rejected on M, total_ctas, n_segs, split_k; empty M=0 skips x alignment check
    with pytest.raises(TypeError, match="M must be an int"):
        Q.multi_linear_gemm(x, desc, 4, 3, M=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="total_ctas must be an int"):
        Q.multi_linear_gemm(x, desc, True, 3)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="n_segs must be an int"):
        Q.multi_linear_gemm(x, desc, 4, False)  # type: ignore[arg-type]
    Q.multi_linear_gemm(_DummyCuda((16, 128), "bfloat16", 0x10008), desc, 4, 3, M=0)
    Q.multi_linear_gemm(x, _DummyCuda((0, 8), "uint64", 0x20004), 4, 0)

    # Alignment, overlap, undersized scratch, grid_y OOB
    with pytest.raises(ValueError, match="16-byte aligned"):
        Q.multi_linear_gemm(_DummyCuda((16, 128), "bfloat16", 0x10008), desc, 4, 3)
    with pytest.raises(ValueError, match="8-byte aligned"):
        Q.multi_linear_gemm(x, _DummyCuda((3, 8), "uint64", 0x20004), 4, 3)
    with pytest.raises(ValueError, match="4-byte aligned"):
        Q.multi_linear_gemm(x, desc, 4, 3, split_k=2, scratch=_DummyCuda((2, 16, 256), "float32", 0x30002))
    with pytest.raises(ValueError, match="requires at least"):
        Q.multi_linear_gemm(x, desc, 4, 3, split_k=2, scratch=_DummyCuda((2, 16, 64), "float32", 0x30000))
    with pytest.raises(ValueError, match="overlap"):
        Q.multi_linear_gemm(
            x, desc, 4, 3, split_k=2, scratch=_DummyCuda((2, 16, 256), "float32", 0x40000), keep_tensors=(keep_out,)
        )
    with pytest.raises(ValueError, match="launch grid"):
        Q.multi_linear_gemm(_DummyCuda((65535 * 64 + 1, 128), "bfloat16", 0x100000), desc, 4, 3)

    # Per-device cache keying inside _gemm.py (leaving _cute_ops.py untouched!)
    seen_keys: list[tuple] = []
    monkeypatch.setattr(G, "get_quant_runner", lambda key, *a, **kw: (seen_keys.append(key) or object()))
    monkeypatch.setattr(_native, "primary_device_ordinal", lambda: 0, raising=False)
    G._get_multi_linear_gemm_runner("sm_120a", 16, split_k=False, pdl=True)
    G._get_multi_linear_splitk_reduce_runner("sm_120a", pdl=True)
    monkeypatch.setattr(_native, "primary_device_ordinal", lambda: 1, raising=False)
    G._get_multi_linear_gemm_runner("sm_120a", 16, split_k=False, pdl=True)
    G._get_multi_linear_splitk_reduce_runner("sm_120a", pdl=True)
    assert seen_keys[0][1] == 0 and seen_keys[2][1] == 1 and seen_keys[0] != seen_keys[2]
    assert seen_keys[1][1] == 0 and seen_keys[3][1] == 1 and seen_keys[1] != seen_keys[3]

    # CUDAGraph capture safety checks
    monkeypatch.setattr(_native, "primary_device_ordinal", lambda: 0, raising=False)
    monkeypatch.setattr(G, "resolve_stream", lambda ref=None, stream=None: None)
    monkeypatch.setattr(G, "resolve_stream_handle", lambda ref=None, stream=None: 0)
    monkeypatch.setattr(G, "_check_primary_cuda_device", lambda dev_idx, fn: None)
    monkeypatch.setattr(G, "get_quant_runner", _cute_ops.get_quant_runner)

    kept: list[object] = []
    rec_streams: list[object] = []
    monkeypatch.setattr(_capture, "depth", 1)
    monkeypatch.setattr(_capture, "keep", lambda *objs: kept.extend(objs))
    monkeypatch.setattr(G, "_record_foreign_stream", lambda buf, ext: rec_streams.append(buf))

    saved = dict(_cute_ops._QUANT_RUNNER_CACHE)
    launches: list[str] = []

    def _mk_launcher(tag: str):
        cobj = types.SimpleNamespace(tag=tag)

        class _L:
            def launch(self, sh, *args, keep_tensors=()):
                launches.append(tag)
                kept.append(cobj)

        return _L(), cobj

    try:
        _cute_ops.clear_quant_runner_cache()
        # split_k > 1 with scratch=None raises CaptureError during capture
        with pytest.raises(CaptureError, match="scratch"):
            Q.multi_linear_gemm(x, desc, 4, 3, split_k=2, scratch=None, target="sm_120a")

        # Cold Stage-1 miss raises CaptureError
        with pytest.raises(CaptureError):
            Q.multi_linear_gemm(x, desc, 4, 3, split_k=1, target="sm_120a")

        # Warm Stage-1 Split-K, cold Stage-2 reducer: must raise CaptureError BEFORE Stage-1 launch!
        l_sk, c_sk = _mk_launcher("sk")
        l_red, c_red = _mk_launcher("red")
        _cute_ops._QUANT_RUNNER_CACHE[("multi_linear_gemm", 0, "sm_120a", 16, True, True, True)] = l_sk
        launches.clear()
        with pytest.raises(CaptureError):
            Q.multi_linear_gemm(x, desc, 4, 3, split_k=2, scratch=ws, keep_tensors=(keep_out,), target="sm_120a")
        assert launches == [], f"Stage-1 must not launch when Stage-2 misses cache, got {launches}"

        # Warm both: pins Stage-1, Stage-2, keep_tensors, desc_gpu, x, scratch + calls _record_foreign_stream
        _cute_ops._QUANT_RUNNER_CACHE[("multi_linear_splitk_reduce", 0, "sm_120a", True)] = l_red
        kept.clear()
        rec_streams.clear()
        launches.clear()
        Q.multi_linear_gemm(x, desc, 4, 3, split_k=2, scratch=ws, keep_tensors=(keep_out,), target="sm_120a")
        assert launches == ["sk", "red"]
        for obj in (c_sk, c_red, keep_out, desc, x, ws):
            assert obj in kept
        for obj in (keep_out, desc, x, ws):
            assert obj in rec_streams

        # HIGH fix: _allocation_stream & alloc_like both receive stream_ref (foreign tensor from keep_tensors)
        import contextlib

        monkeypatch.setattr(_capture, "depth", 0)
        foreign_keep = _DummyCuda((16, 200), "bfloat16", 0x50000)
        foreign_keep.cuda_stream = 12345  # type: ignore[attr-defined]
        monkeypatch.setattr(G, "_pick_stream_ref", lambda items: foreign_keep)
        alloc_stream_refs: list[object] = []
        alloc_refs: list[object] = []

        @contextlib.contextmanager
        def _fake_alloc_stream(ref, eff_st):
            del eff_st
            alloc_stream_refs.append(ref)
            yield object()

        def _fake_alloc_like(ref, shape, dtype="float32"):
            alloc_refs.append(ref)
            return _DummyCuda(shape, dtype, 0x60000)

        monkeypatch.setattr(G, "_allocation_stream", _fake_alloc_stream)
        monkeypatch.setattr(G, "alloc_like", _fake_alloc_like)
        rec_streams.clear()
        launches.clear()
        Q.multi_linear_gemm(x, desc, 4, 3, split_k=2, scratch=None, keep_tensors=(foreign_keep,), target="sm_120a")
        assert alloc_stream_refs == [foreign_keep], f"expected _allocation_stream(foreign_keep), got {alloc_stream_refs}"
        assert alloc_refs == [foreign_keep], f"expected alloc_like(stream_ref=foreign_keep), got {alloc_refs}"
        assert launches == ["sk", "red"]
        assert foreign_keep in rec_streams
    finally:
        _cute_ops._QUANT_RUNNER_CACHE.clear()
        _cute_ops._QUANT_RUNNER_CACHE.update(saved)


# ---------------------------------------------------------------------------
# 2. CPU Compile / Zero-Spill / sleek-ptx --strict (sm_120a & sm_100f)
# ---------------------------------------------------------------------------


@pytest.mark.compile
def test_multi_linear_gemm_compile_zero_spill_and_ptx_strict():
    """Compile all 12 multi_linear_gemm specs on sm_120a & sm_100f (0 B spills, SLK-BAR-002 & SLK-PDL-003 clean)."""
    all_specs: list[dict] = []
    for tgt in _COMPILE_TARGETS:
        specs = Q.list_multi_linear_gemm_aot_specs(tgt, pdl=True)
        assert len(specs) == 12
        all_specs.extend(specs)

    arts = precompile_cute_factories(all_specs)
    assert len(arts) == 24
    for sp, art in zip(all_specs, arts, strict=True):
        label = f"{sp['target']}:{sp['name']}"
        ptx = _check_ptx_strict(art, label, expect_pdl=True)
        if sp["qualname"] == "make_multi_linear_gemm_kernel":
            if supports_l2_256b_hint(sp["target"]):
                assert "L2::256B" in ptx, f"expected L2::256B in {label}"
            else:
                assert "L2::256B" not in ptx, f"unexpected L2::256B in {label}"


# ---------------------------------------------------------------------------
# 3. GPU Parity, Edge Cases, CUDAGraph & RTX 5070 Ti Microbenchmark
# ---------------------------------------------------------------------------


def _build_mixed_segments(rng: np.random.Generator, K: int, spec: list[tuple[str, int, bool]], *, out_col_offset_odd: bool = False):
    """Allocate BF16/MXFP8/NVFP4 weights, optional biases, and packed output buffer on CUDA."""
    segs = []
    refs = []
    keep = []
    extra = 1 if out_col_offset_odd else 0
    total_cols = sum(n for _, n, _ in spec) + extra
    out_stride = total_cols + (1 if out_col_offset_odd else 0)
    col_cur = extra
    for fmt, N_s, with_bias in spec:
        w_f32 = (rng.standard_normal((N_s, K)) * 0.25).astype(np.float32)
        seg: dict[str, object] = {"fmt": fmt, "N": N_s, "out_col_offset": col_cur, "out_stride": out_stride}
        if fmt == "bf16":
            w_d = _to_cuda_bf16(w_f32)
            w_ref = _f32_np_to_bf16_f32(w_f32).astype(np.float64)
            seg["w_ptr"] = w_d
            keep.append(w_d)
        elif fmt == "mxfp8":
            w_e4, sc_u8 = Q.pack_mxfp8_np(w_f32)
            w_d = sleek.from_numpy(w_e4).view(sleek.float8_e4m3fn).to("cuda")
            sc_d = sleek.from_numpy(sc_u8).to("cuda")
            w_ref = Q.dequantize_mxfp8_np(w_e4, sc_u8)
            seg["w_ptr"] = w_d
            seg["sc_ptr"] = sc_d
            keep.extend([w_d, sc_d])
        else:
            w_u8, sc_e4, s2 = Q.pack_nvfp4_modelopt_np(w_f32)
            w_d = sleek.from_numpy(w_u8).to("cuda")
            sc_d = sleek.from_numpy(sc_e4).view(sleek.float8_e4m3fn).to("cuda")
            s2_d = sleek.from_numpy(np.array([s2], dtype=np.float32)).to("cuda")
            w_ref = Q.dequantize_nvfp4_modelopt_np(w_u8, sc_e4, s2)
            seg["w_ptr"] = w_d
            seg["sc_ptr"] = sc_d
            seg["s2_ptr"] = s2_d
            keep.extend([w_d, sc_d, s2_d])

        b_ref = None
        if with_bias:
            b_f32 = (rng.standard_normal((N_s,)) * 0.1).astype(np.float32)
            b_d = _to_cuda_bf16(b_f32)
            b_ref = _f32_np_to_bf16_f32(b_f32).astype(np.float64)
            seg["bias_ptr"] = b_d
            keep.append(b_d)

        segs.append(seg)
        refs.append((col_cur, N_s, w_ref, b_ref))
        col_cur += N_s
    return segs, refs, keep, out_stride


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("M", [9, 12, 16, 24, 32, 48, 64])
@pytest.mark.parametrize("split_k", [1, 2, 4])
def test_multi_linear_gemm_gpu_mixed_6proj_parity_and_edges(M: int, split_k: int):
    """Parity across 6-proj mixed BF16+MXFP8+NVFP4 shapes (N_s=96,4,12,65,13,128, odd offset/stride, biases)."""
    rng = np.random.default_rng(7000 + M * 10 + split_k)
    K = 256
    spec = [
        ("bf16", 96, True),
        ("mxfp8", 4, False),
        ("nvfp4", 12, True),
        ("bf16", 65, False),
        ("mxfp8", 13, True),
        ("nvfp4", 128, False),
    ]
    x_d = _to_cuda_bf16((rng.standard_normal((M, K)) * 0.25).astype(np.float32))
    x_f64 = _bf16_cuda_to_f32(x_d).astype(np.float64)
    segs, refs, keep, out_stride = _build_mixed_segments(rng, K, spec, out_col_offset_odd=True)
    out_d = sleek.from_numpy(np.full((M, out_stride), -768.0, dtype=np.float32)).to(sleek.bfloat16).to("cuda")
    for s in segs:
        s["out_ptr"] = out_d
    desc_np, total_ctas = Q.build_multi_linear_desc(segs, rows_per_cta=64)
    desc_d = sleek.from_numpy(desc_np).to("cuda")
    scratch_d = None
    if split_k > 1:
        scratch_d = sleek.empty(
            Q.multi_linear_gemm_scratch_shape(total_ctas, M, split_k), dtype=sleek.float32, device="cuda"
        )
    Q.multi_linear_gemm(
        x_d,
        desc_d,
        total_ctas,
        len(segs),
        split_k=split_k,
        scratch=scratch_d,
        keep_tensors=(*keep, out_d),
    )
    synchronize()
    got = _bf16_cuda_to_f32(out_d)
    # Leading sentinel col 0 & trailing sentinel col must be untouched!
    assert np.all(got[:, 0] == -768.0)
    assert np.all(got[:, -1] == -768.0)
    for col0, N_s, w_ref, b_ref in refs:
        ref = x_f64 @ w_ref.T
        if b_ref is not None:
            ref = ref + b_ref[None, :]
        assert _rel_l2(got[:, col0 : col0 + N_s], ref) < 1.5e-2, f"M={M} sk={split_k} col0={col0} N_s={N_s}"


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("K", [32, 96, 160])
def test_multi_linear_gemm_gpu_tail32_direct(K: int):
    """Verify K % 64 == 32 tail32 in direct mode across BF16, MXFP8, and NVFP4."""
    rng = np.random.default_rng(8100 + K)
    M = 20
    spec = [("bf16", 64, False), ("mxfp8", 64, False), ("nvfp4", 64, False)]
    x_d = _to_cuda_bf16((rng.standard_normal((M, K)) * 0.25).astype(np.float32))
    x_f64 = _bf16_cuda_to_f32(x_d).astype(np.float64)
    segs, refs, keep, out_stride = _build_mixed_segments(rng, K, spec, out_col_offset_odd=False)
    out_d = sleek.empty((M, out_stride), dtype=sleek.bfloat16, device="cuda")
    for s in segs:
        s["out_ptr"] = out_d
    desc_np, total_ctas = Q.build_multi_linear_desc(segs, rows_per_cta=64)
    desc_d = sleek.from_numpy(desc_np).to("cuda")
    Q.multi_linear_gemm(x_d, desc_d, total_ctas, len(segs), split_k=1, keep_tensors=(*keep, out_d))
    synchronize()
    got = _bf16_cuda_to_f32(out_d)
    for col0, N_s, w_ref, _ in refs:
        assert _rel_l2(got[:, col0 : col0 + N_s], x_f64 @ w_ref.T) < 1.5e-2


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("K", [32, 96])
def test_multi_linear_gemm_gpu_tail32_narrow_odd_offset(K: int):
    """Verify tail32 (K=32, 96) with N_s=1, 13, 65 and odd out_col_offset/out_stride."""
    rng = np.random.default_rng(8300 + K)
    M = 18
    spec = [("bf16", 1, True), ("mxfp8", 13, False), ("nvfp4", 65, True)]
    x_d = _to_cuda_bf16((rng.standard_normal((M, K)) * 0.25).astype(np.float32))
    x_f64 = _bf16_cuda_to_f32(x_d).astype(np.float64)
    segs, refs, keep, out_stride = _build_mixed_segments(rng, K, spec, out_col_offset_odd=True)
    out_d = sleek.from_numpy(np.full((M, out_stride), -512.0, dtype=np.float32)).to(sleek.bfloat16).to("cuda")
    for s in segs:
        s["out_ptr"] = out_d
    desc_np, total_ctas = Q.build_multi_linear_desc(segs, rows_per_cta=64)
    desc_d = sleek.from_numpy(desc_np).to("cuda")
    Q.multi_linear_gemm(x_d, desc_d, total_ctas, len(segs), split_k=1, keep_tensors=(*keep, out_d))
    synchronize()
    got = _bf16_cuda_to_f32(out_d)
    assert np.all(got[:, 0] == -512.0)
    assert np.all(got[:, -1] == -512.0)
    for col0, N_s, w_ref, b_ref in refs:
        ref = x_f64 @ w_ref.T
        if b_ref is not None:
            ref = ref + b_ref[None, :]
        assert _rel_l2(got[:, col0 : col0 + N_s], ref) < 1.5e-2


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("split_k", [3, 4])
def test_multi_linear_gemm_gpu_splitk_remainder_and_4b_scratch(split_k: int):
    """Verify K=320 split_k=3/4 (remainder tiles + odd kb0 NVFP4) and 4B-not-8B-aligned scratch."""
    rng = np.random.default_rng(8500 + split_k)
    M, K = 24, 320
    spec = [("bf16", 96, True), ("mxfp8", 4, False), ("nvfp4", 12, True), ("nvfp4", 65, True), ("mxfp8", 13, False)]
    x_d = _to_cuda_bf16((rng.standard_normal((M, K)) * 0.25).astype(np.float32))
    x_f64 = _bf16_cuda_to_f32(x_d).astype(np.float64)
    segs, refs, keep, out_stride = _build_mixed_segments(rng, K, spec, out_col_offset_odd=True)
    out_d = sleek.from_numpy(np.full((M, out_stride), -384.0, dtype=np.float32)).to(sleek.bfloat16).to("cuda")
    for s in segs:
        s["out_ptr"] = out_d
    desc_np, total_ctas = Q.build_multi_linear_desc(segs, rows_per_cta=64)
    desc_d = sleek.from_numpy(desc_np).to("cuda")

    sc_shape = Q.multi_linear_gemm_scratch_shape(total_ctas, M, split_k)
    need_elems = sc_shape[0] * sc_shape[1] * sc_shape[2]
    raw_sc = sleek.from_numpy(np.full((need_elems + 1,), -999.0, dtype=np.float32)).to("cuda")
    scratch_4b = raw_sc[1:]
    assert (int(scratch_4b.data_ptr()) & 7) == 4

    Q.multi_linear_gemm(
        x_d,
        desc_d,
        total_ctas,
        len(segs),
        split_k=split_k,
        scratch=scratch_4b,
        keep_tensors=(*keep, out_d),
    )
    synchronize()
    assert float(raw_sc[:1].cpu().numpy()[0]) == -999.0
    got = _bf16_cuda_to_f32(out_d)
    assert np.all(got[:, 0] == -384.0)
    assert np.all(got[:, -1] == -384.0)
    for col0, N_s, w_ref, b_ref in refs:
        ref = x_f64 @ w_ref.T
        if b_ref is not None:
            ref = ref + b_ref[None, :]
        assert _rel_l2(got[:, col0 : col0 + N_s], ref) < 1.5e-2


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("split_k", [1, 4])
def test_multi_linear_gemm_gpu_cudagraph_replay_and_qkv_bench(split_k: int):
    """CUDAGraph capture/replay parity & timing proof for 3-proj QKV / 6-proj mixed GEMM vs separate launches."""
    rng = np.random.default_rng(9200 + split_k)
    M, K = 32, 2048
    spec = [
        ("nvfp4", 2048, False),
        ("nvfp4", 512, False),
        ("nvfp4", 512, False),
    ]
    x_d = _to_cuda_bf16((rng.standard_normal((M, K)) * 0.25).astype(np.float32))
    segs, refs, keep, out_stride = _build_mixed_segments(rng, K, spec, out_col_offset_odd=False)
    out_eager = sleek.empty((M, out_stride), dtype=sleek.bfloat16, device="cuda")
    out_graph = sleek.empty((M, out_stride), dtype=sleek.bfloat16, device="cuda")
    for s in segs:
        s["out_ptr"] = out_eager
    desc_np, total_ctas = Q.build_multi_linear_desc(segs, rows_per_cta=64)
    desc_e = sleek.from_numpy(desc_np).to("cuda")
    for s in segs:
        s["out_ptr"] = out_graph
    desc_np_g, _ = Q.build_multi_linear_desc(segs, rows_per_cta=64)
    desc_g = sleek.from_numpy(desc_np_g).to("cuda")
    scratch_d = (
        sleek.empty(Q.multi_linear_gemm_scratch_shape(total_ctas, M, split_k), dtype=sleek.float32, device="cuda")
        if split_k > 1
        else None
    )

    # Warmup outside capture
    Q.multi_linear_gemm(x_d, desc_e, total_ctas, len(segs), split_k=split_k, scratch=scratch_d, keep_tensors=(*keep, out_eager))
    synchronize()

    g = CUDAGraph()
    with graph(g):
        Q.multi_linear_gemm(
            x_d, desc_g, total_ctas, len(segs), split_k=split_k, scratch=scratch_d, keep_tensors=(*keep, out_graph)
        )
    g.replay()
    synchronize()
    np.testing.assert_array_equal(
        out_eager.view(sleek.uint16).cpu().numpy(),
        out_graph.view(sleek.uint16).cpu().numpy(),
    )

    # Microbenchmark vs 3 separate nvfp4_modelopt_linear calls
    e_s, e_e = Event(enable_timing=True), Event(enable_timing=True)
    iters = 50
    for _ in range(10):
        g.replay()
    synchronize()
    e_s.record()
    for _ in range(iters):
        g.replay()
    e_e.record()
    synchronize()
    ms_fused = e_s.elapsed_time(e_e) / iters

    sep_outs = [sleek.empty((M, n), dtype=sleek.bfloat16, device="cuda") for _, n, _ in spec]
    for seg, o in zip(segs, sep_outs, strict=True):
        Q.nvfp4_modelopt_linear(x_d, seg["w_ptr"], seg["sc_ptr"], seg["s2_ptr"], out=o, split_k=split_k)
    synchronize()
    e_s.record()
    for _ in range(iters):
        for seg, o in zip(segs, sep_outs, strict=True):
            Q.nvfp4_modelopt_linear(x_d, seg["w_ptr"], seg["sc_ptr"], seg["s2_ptr"], out=o, split_k=split_k)
    e_e.record()
    synchronize()
    ms_sep = e_s.elapsed_time(e_e) / iters
    print(f"multi_linear_gemm M={M} K={K} sk={split_k}: fused={ms_fused*1e3:.2f}us sep={ms_sep*1e3:.2f}us speedup={ms_sep/ms_fused:.2f}x")
    x_f64 = _bf16_cuda_to_f32(x_d).astype(np.float64)
    got = _bf16_cuda_to_f32(out_graph)
    for col0, N_s, w_ref, _ in refs:
        assert _rel_l2(got[:, col0 : col0 + N_s], x_f64 @ w_ref.T) < 1.5e-2
