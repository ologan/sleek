# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Wave 3 Quantization & Mixed-Format Multi-Linear Test Suite (CPU, Compile/PTX, and Live GPU).

Covers:
  - P1-3: ``supports_l2_256b_hint`` vs ``supports_v8_256b`` separation (``sm_120a`` never emits ``v8_256b=True``)
  - W3-6 Part A: ``MULTI_LINEAR_GEMV_MAX_M=4``, ``choose_multi_linear_rows_per_cta``, MXFP8 ``M=5..8`` TC routing
    (preserving ``split_k=1`` verify parity), and 1-stage BF16/MXFP8 ``multi_linear_gemv(b_tile=8)``
  - P1-1: ``.minnctapersm`` occupancy hints across ``BN=64`` (4/3 CTAs/SM) and ``BN=32`` (8/6 CTAs/SM)
  - P1-2: Full-warp ``shfl.sync.bfly(2)`` NVFP4 dequant with 0-ULP bit-exact parity (incl. ``K % 64 == 32`` tail)
  - P1-4: ``build_multi_linear_desc(..., sort_heaviest_first=True)`` LPT stable-sort with original-index validation
  - P1-5: Capture-safe ``choose_multi_linear_split_k`` (``sk=3`` for ``attn_qkv`` ``BN=64`` & ``BN=32``, ``sk=2`` for ``gdp_vkqzab`` ``M=17..31``)
  - S1: ``BN=32`` small-M / narrow-N decode tiler across ``quant_gemm`` and ``multi_linear_gemm`` (direct + Split-K)
  - T2-2: ``MultiLinearGroup`` capture-safe descriptor prebuilding, ``verify_parity``, and ``CUDAGraph`` replay
  - T1-4: ``linear_bf16(..., split_k=..., batch_invariant=...)`` hosted-deferral gating and batch invariance
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import sleek
import sleek.models._dsl_ops as _dsl_ops
import sleek.ptx as P
import sleek.quant as Q
import sleek.quant._gemm as G
import sleek.quant._gemv as V
import sleek.target as T
import sleek_ptx
from sleek import _capture
from sleek._aot import dsl_ptx_for, precompile_cute_factories
from sleek._errors import CaptureError
from sleek.cuda import CUDAGraph, graph, synchronize


def _has_cuda() -> bool:
    try:
        return bool(sleek.cuda.is_available())
    except Exception:
        return False


def _bf16_tensor(arr: np.ndarray):
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    u16 = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
    return sleek.from_numpy(u16).view(sleek.bfloat16).to("cuda")


def _bf16_to_u16(t) -> np.ndarray:
    return t.view(sleek.uint16).cpu().numpy()


def _bf16_to_f32(t) -> np.ndarray:
    u16 = _bf16_to_u16(t)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _rel_l2(got: np.ndarray, ref: np.ndarray) -> float:
    diff = np.linalg.norm((got.astype(np.float64) - ref.astype(np.float64)).ravel())
    denom = np.linalg.norm(ref.astype(np.float64).ravel())
    return float(diff / max(denom, 1e-12))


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

    def reshape(self, shape: tuple[int, ...]) -> _DummyCuda:
        return _DummyCuda(shape, P.dtype_name(self), self._addr)

    def __getitem__(self, item: object) -> _DummyCuda:
        return self


# ---------------------------------------------------------------------------
# 1. CPU Unit Tests (Cutlass-free, No GPU Required)
# ---------------------------------------------------------------------------


def test_p1_3_supports_l2_256b_hint_vs_supports_v8_256b_cpu():
    """Verify ``supports_l2_256b_hint`` (sm_100+/sm_120+) is cleanly decoupled from ``supports_v8_256b`` (SM10x-only)."""
    assert "supports_l2_256b_hint" in T.__all__
    assert "supports_l2_256b_hint" in P.__all__
    assert P.supports_l2_256b_hint is T.supports_l2_256b_hint

    for sm_false in ("sm_80", "sm_89", "sm_90", "sm_90a", None, "", "bogus"):
        assert T.supports_l2_256b_hint(sm_false) is False, f"expected False for {sm_false!r}"
        assert T.supports_v8_256b(sm_false) is False, f"expected False for {sm_false!r}"

    for sm10 in ("sm_100f", "sm_100a", "sm_103f", "sm_103a", "sm_107f", "sm_110f"):
        assert T.supports_l2_256b_hint(sm10) is True, f"expected True for {sm10!r}"
        assert T.supports_v8_256b(sm10) is True, f"expected True for {sm10!r}"

    for sm12 in ("sm_120a", "sm_121a"):
        assert T.supports_l2_256b_hint(sm12) is True, f"expected l2_256b=True for {sm12!r}"
        assert T.supports_v8_256b(sm12) is False, f"supports_v8_256b MUST stay False for {sm12!r}"


def test_p1_3_gemv_strict_has_v8_vs_l2_split_cpu():
    """sm_120a must emit l2_256b=True while NEVER emitting v8_256b=True specs."""
    with pytest.raises(ValueError, match="v8_256b=True requires SM10x"):
        V._validate_gemv_args("test", "sm_120a", "bfloat16", "none", 1, "none", 1, 32, False, v8_256b=True)

    specs_120 = Q.list_quant_gemv_aot_specs("sm_120a")
    gemv_120 = [s for s in specs_120 if s["qualname"].endswith("_gemv_kernel")]
    assert len(gemv_120) > 0
    assert all(s["factory_kwargs"]["l2_256b"] is True for s in gemv_120)
    assert not any(s["factory_kwargs"].get("v8_256b", False) for s in gemv_120)

    specs_100 = Q.list_quant_gemv_aot_specs("sm_100a")
    gemv_100 = [s for s in specs_100 if s["qualname"].endswith("_gemv_kernel")]
    assert all(s["factory_kwargs"]["l2_256b"] is True for s in gemv_100)
    assert any(s["factory_kwargs"].get("v8_256b", False) for s in gemv_100)

    specs_89 = Q.list_quant_gemv_aot_specs("sm_89")
    gemv_89 = [s for s in specs_89 if s["qualname"].endswith("_gemv_kernel")]
    assert all(s["factory_kwargs"]["l2_256b"] is False for s in gemv_89)
    assert not any(s["factory_kwargs"].get("v8_256b", False) for s in gemv_89)

    ml_120 = Q.list_multi_linear_aot_specs("sm_120a")
    assert len(ml_120) == 3
    assert all(s["factory_kwargs"]["l2_256b"] is True and s["factory_kwargs"]["use_clc"] is False for s in ml_120)
    # Match _cute_gemv.py exemption for float32 bt=8 l2_256b=True to avoid redundant ptxas retry
    assert V._nvfp4_gemv_max_regs(8, "float32", 1, 32, use_l2=True) is None
    assert V._nvfp4_gemv_max_regs(8, "bfloat16", 1, 32, use_l2=True) == 64


def test_w3_6_part_a_routing_and_rows_per_cta_cpu():
    """Verify MULTI_LINEAR_GEMV_MAX_M, choose_multi_linear_rows_per_cta, and MXFP8 M=5..8 crossover."""
    assert Q.MULTI_LINEAR_GEMV_MAX_M == 4
    for sym in (
        "MULTI_LINEAR_GEMV_MAX_M",
        "choose_multi_linear_rows_per_cta",
        "choose_multi_linear_split_k",
        "choose_quant_gemm_tile_n",
        "MultiLinearGroup",
    ):
        assert hasattr(Q, sym) and sym in Q.__all__, f"{sym} missing from sleek.quant.__all__"

    for m in (1, 2, 4):
        assert Q.choose_multi_linear_rows_per_cta(m) == 4
        assert Q.choose_multi_linear_rows_per_cta(m, verify=True, total_n=5120) == 4
    for m in (5, 6, 8):
        assert Q.choose_multi_linear_rows_per_cta(m, verify=True, total_n=5120) == 4
        assert Q.choose_multi_linear_rows_per_cta(m, verify=False) == 64
        assert Q.choose_multi_linear_rows_per_cta(m, verify=False, total_n=5120) == 32
        assert Q.choose_multi_linear_rows_per_cta(m, verify=False, total_n=14720) == 32
        assert Q.choose_multi_linear_rows_per_cta(m, verify=False, total_n=20480) == 64

    assert Q.choose_multi_linear_rows_per_cta(12, total_n=14720) == 64
    assert Q.choose_multi_linear_rows_per_cta(32, total_n=5120) == 32
    assert Q.choose_multi_linear_rows_per_cta(33, total_n=5120) == 64
    assert Q.choose_multi_linear_rows_per_cta(64, total_n=256) == 32
    assert Q.choose_multi_linear_rows_per_cta(65, total_n=256) == 64

    with pytest.raises(TypeError, match="M must be"):
        Q.choose_multi_linear_rows_per_cta(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="M must be"):
        Q.choose_multi_linear_rows_per_cta(0)
    with pytest.raises(TypeError, match="verify must be"):
        Q.choose_multi_linear_rows_per_cta(6, verify=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="total_n must be"):
        Q.choose_multi_linear_rows_per_cta(6, total_n=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="total_n must be"):
        Q.choose_multi_linear_rows_per_cta(6, total_n=0)

    # Both NVFP4 and MXFP8 route M=5..8 to TC GEMM under auto while preserving split_k=1 verify parity
    for kind in ("nvfp4_modelopt", "mxfp8"):
        assert Q._should_use_quant_gemv(4, 3072, 3072, "auto", can_split_k=True, kind=kind, x_dt="bfloat16") is True
        assert Q._should_use_quant_gemv(5, 3072, 3072, "auto", can_split_k=True, kind=kind, x_dt="bfloat16") is False
        assert Q._should_use_quant_gemv(8, 12288, 3072, "auto", can_split_k=True, kind=kind, x_dt="bfloat16") is False
        assert Q._should_use_quant_gemv(8, 12288, 3072, 1, can_split_k=True, kind=kind, x_dt="bfloat16") is True
        assert Q._should_use_quant_gemv(6, 128, 3072, "auto", can_split_k=True, kind=kind, x_dt="bfloat16") is True


def test_p1_4_lpt_sort_and_original_index_validation_cpu():
    """build_multi_linear_desc validates with original input idx BEFORE LPT stable-sorting BF16 -> MXFP8 -> NVFP4."""
    segs = [
        {"fmt": "nvfp4", "N": 64, "w_ptr": 0x10000, "sc_ptr": 0x18000, "s2_ptr": 0x19000, "out_ptr": 0x90000, "out_col_offset": 0, "out_stride": 512},
        {"fmt": "mxfp8", "N": 96, "w_ptr": 0x20000, "sc_ptr": 0x28000, "out_ptr": 0x90000, "out_col_offset": 64, "out_stride": 512},
        {"fmt": "bf16", "N": 32, "w_ptr": 0x30000, "out_ptr": 0x90000, "out_col_offset": 160, "out_stride": 512},
        {"fmt": "nvfp4", "N": 128, "w_ptr": 0x40000, "sc_ptr": 0x48000, "s2_ptr": 0x49000, "out_ptr": 0x90000, "out_col_offset": 192, "out_stride": 512},
        {"fmt": "mxfp8", "N": 64, "w_ptr": 0x50000, "sc_ptr": 0x58000, "out_ptr": 0x90000, "out_col_offset": 320, "out_stride": 512},
        {"fmt": "bf16", "N": 128, "w_ptr": 0x60000, "out_ptr": 0x90000, "out_col_offset": 384, "out_stride": 512},
    ]
    d_sorted, t_sorted = Q.build_multi_linear_desc(segs, rows_per_cta=32, sort_heaviest_first=True)
    d_raw, t_raw = Q.build_multi_linear_desc(segs, rows_per_cta=32, sort_heaviest_first=False)
    assert t_sorted == t_raw == (2 + 3 + 1 + 4 + 2 + 4)

    # Expect stable LPT order: bf16(0x30000), bf16(0x60000), mxfp8(0x20000), mxfp8(0x50000), nvfp4(0x10000), nvfp4(0x40000)
    fmt_ids = [int(d_sorted[i, 1] & 0xFFFFFFFF) for i in range(6)]
    w_ptrs = [int(d_sorted[i, 3]) for i in range(6)]
    assert fmt_ids == [0, 0, 1, 1, 2, 2]
    assert w_ptrs == [0x30000, 0x60000, 0x20000, 0x50000, 0x10000, 0x40000]

    # Contiguous CTA ranges [start, end)
    cur = 0
    for i in range(6):
        s_cta = int(d_sorted[i, 0] & 0xFFFFFFFF)
        e_cta = int(d_sorted[i, 0] >> 32)
        assert s_cta == cur and e_cta > s_cta
        cur = e_cta
    assert cur == t_sorted

    # Validation MUST report ORIGINAL input index (2) even though bf16 would sort to row 0!
    bad_segs = [dict(s) for s in segs]
    bad_segs[2]["w_ptr"] = 0x30008  # misaligned BF16 at original index 2
    with pytest.raises(ValueError, match="segment 2"):
        Q.build_multi_linear_desc(bad_segs, rows_per_cta=64, sort_heaviest_first=True)

    with pytest.raises(TypeError, match="sort_heaviest_first"):
        Q.build_multi_linear_desc(segs, sort_heaviest_first=1)  # type: ignore[arg-type]


def test_p1_5_and_s1_split_k_and_tile_n_capture_safe_cpu(monkeypatch: pytest.MonkeyPatch):
    """choose_multi_linear_split_k never probes driver during capture, selects sk=3 on attn_qkv BN=64 & BN=32."""
    # Capture safety: driver probe must NEVER run while _capture.depth > 0
    def _boom(*args, **kwargs):
        raise AssertionError("driver probe must not be called during CUDA Graph capture")

    saved_cache = dict(G._SM_COUNT_CACHE)
    try:
        G._SM_COUNT_CACHE.clear()
        with monkeypatch.context() as mc:
            mc.setattr(G, "resolve_sm_count", _boom)
            mc.setattr(G, "resolve_target", _boom)
            mc.setattr(_capture, "depth", 1)

            assert Q.choose_multi_linear_split_k(80, 16, 3072, target="sm_120a", rows_per_cta=64) == 3
            assert Q.choose_multi_linear_split_k(80, 16, 3072, target=None, rows_per_cta=64) == 3
            assert Q.choose_multi_linear_split_k(160, 16, 3072, target="sm_120a", rows_per_cta=32) == 3
            assert Q.choose_multi_linear_split_k(231, 16, 3072, target="sm_120a", rows_per_cta=64) == 1
            assert Q.choose_multi_linear_split_k(231, 24, 3072, target="sm_120a", rows_per_cta=64) == 2
            assert Q.choose_multi_linear_split_k(462, 6, 3072, target="sm_120a", rows_per_cta=32) == 1
            assert Q.choose_multi_linear_split_k(80, 16, 3072, target="sm_120a", rows_per_cta=64, scratch_numel=2 * 16 * 80 * 64) == 2
            assert Q.choose_multi_linear_split_k(80, 16, 3040, target="sm_120a", rows_per_cta=64) == 1  # K % 64 != 0
    finally:
        G._SM_COUNT_CACHE.clear()
        G._SM_COUNT_CACHE.update(saved_cache)

    # _SM_COUNT_CACHE is keyed by (dev_ord, target) outside capture (multi-GPU safe)
    saved_cache2 = dict(G._SM_COUNT_CACHE)
    try:
        G._SM_COUNT_CACHE.clear()
        probe_vals = iter([70, 148])
        monkeypatch.setattr(G, "resolve_sm_count", lambda tgt=None: next(probe_vals))
        monkeypatch.setattr(G, "_active_device_ordinal", lambda: 0)
        assert G._resolve_sm_count_capture_safe("sm_120a") == 70
        monkeypatch.setattr(G, "_active_device_ordinal", lambda: 1)
        assert G._resolve_sm_count_capture_safe("sm_120a") == 148
        monkeypatch.setattr(G, "_active_device_ordinal", lambda: 0)
        assert G._resolve_sm_count_capture_safe("sm_120a") == 70
    finally:
        G._SM_COUNT_CACHE.clear()
        G._SM_COUNT_CACHE.update(saved_cache2)

    # S1 choose_quant_gemm_tile_n routing checks
    assert Q.choose_quant_gemm_tile_n(16, 256, 3072, kind="mxfp8") == 32
    assert Q.choose_quant_gemm_tile_n(64, 512, 3072, kind="nvfp4_modelopt") == 32
    assert Q.choose_quant_gemm_tile_n(16, 3072, 256, kind="mxfp8") == 32
    assert Q.choose_quant_gemm_tile_n(16, 6656, 256, kind="nvfp4_modelopt") == 32
    assert Q.choose_quant_gemm_tile_n(16, 3072, 12288, kind="nvfp4_modelopt") == 32
    assert Q.choose_quant_gemm_tile_n(16, 3072, 12288, kind="mxfp8") == 64
    assert Q.choose_quant_gemm_tile_n(16, 131072, 3072, kind="mxfp8", is_split_k=False) == 32
    assert Q.choose_quant_gemm_tile_n(24, 131072, 3072, kind="mxfp8", is_split_k=False) == 32
    assert Q.choose_quant_gemm_tile_n(6, 131072, 3072, kind="mxfp8", is_split_k=False) == 64
    assert Q.choose_quant_gemm_tile_n(16, 131072, 3072, kind="mxfp8", is_split_k=True) == 64
    assert Q.choose_quant_gemm_tile_n(16, 12288, 3072, kind="nvfp4_modelopt") == 64
    assert Q.choose_quant_gemm_tile_n(32, 3072, 12288, kind="nvfp4_modelopt") == 64
    # Offline AOT guard: direct non-none bias or res_add stays BN=64; Split-K allows BN=32
    assert Q.choose_quant_gemm_tile_n(16, 256, 3072, kind="nvfp4_modelopt", bias_dt="bfloat16", is_split_k=False) == 64
    assert Q.choose_quant_gemm_tile_n(16, 256, 3072, kind="nvfp4_modelopt", epilogue="res_add", is_split_k=False) == 64
    assert Q.choose_quant_gemm_tile_n(16, 256, 3072, kind="nvfp4_modelopt", bias_dt="bfloat16", epilogue="res_add", is_split_k=True) == 32
    assert Q.choose_quant_gemm_tile_n(16, 256, 3072, kind="nvfp4_modelopt", x_dt="float16", is_split_k=True) == 64

    # Strict non-bool positive int validation on choose_quant_gemm_tile_n
    for bad_args in ((True, 256, 3072), (16, False, 3072), (16, 256, True), (16.0, 256, 3072)):
        with pytest.raises(TypeError, match="must be an int"):
            Q.choose_quant_gemm_tile_n(*bad_args)  # type: ignore[arg-type]
    for bad_args in ((0, 256, 3072), (16, 0, 3072), (16, 256, -1)):
        with pytest.raises(ValueError, match="must be >= 1"):
            Q.choose_quant_gemm_tile_n(*bad_args)

    # CRITICAL-1 regression: launch_quant_gemm picks identical BN=32 tile across eager, capture-without-ws,
    # eager-with-ws, and capture-with-ws for large-N MXFP8 (M=16/24, N=131072, K=3072, split_k="auto")
    seen_dispatches: list[tuple[int, int, bool, int, int]] = []

    class _CaptureProbeRunner:
        def __init__(self, tm: int, tn: int, is_sk: bool) -> None:
            self._cfg = (tm, tn, is_sk)

        def launch(self, _st, _x, _w, _sc, _s2p, _s2v, _o, _b, _e, _m, _n, _k, _sk, gx, gy, _gz, keep_tensors=()):
            del keep_tensors
            seen_dispatches.append((*self._cfg, int(gx), int(gy)))

    for m_lm, expect_tm in ((16, 16), (24, 32)):
        N_lm, K_lm = 131072, 3072
        x_lm = _DummyCuda((m_lm, K_lm), "bfloat16", 0x10000000)
        w_lm = _DummyCuda((N_lm, K_lm), "float8_e4m3fn", 0x20000000)
        sc_lm = _DummyCuda((N_lm, K_lm // 32), "uint8", 0x50000000)
        out_lm = _DummyCuda((m_lm, N_lm), "bfloat16", 0x60000000)
        ws_lm = _DummyCuda((2, m_lm, N_lm), "float32", 0x70000000)
        seen_dispatches.clear()

        with monkeypatch.context() as mc:
            mc.setattr(G, "resolve_sm_count", lambda tgt=None: 70)
            mc.setattr(G, "_get_quant_gemm_runner", lambda kind, tgt, xdt, bdt, pdl, epilogue="none", tile_m=64, tile_n=64, split_k=False: _CaptureProbeRunner(tile_m, tile_n, split_k))
            mc.setattr(G, "resolve_stream", lambda ref=None, stream=None: None)
            mc.setattr(G, "resolve_stream_handle", lambda ref=None, stream=None: 0)
            mc.setattr(_capture, "keep", lambda *objs: None)
            for cap_depth in (0, 1):
                for ws_arg in (None, ws_lm):
                    mc.setattr(_capture, "depth", cap_depth)
                    G.launch_quant_gemm(
                        "mxfp8",
                        x=x_lm,
                        w=w_lm,
                        sc=sc_lm,
                        s2_ptr=None,
                        s2_val=1.0,
                        out=out_lm,
                        M=m_lm,
                        N=N_lm,
                        K=K_lm,
                        x_dt="bfloat16",
                        bias=None,
                        bias_dt="none",
                        epi="none",
                        epi_arg=None,
                        eff_target="sm_120a",
                        eff_stream=None,
                        use_pdl=True,
                        workspace=ws_arg,
                        split_k="auto",
                    )
        assert seen_dispatches == [(expect_tm, 32, False, N_lm // 32, 1)] * 4

    # Symmetric 32 -> 64 downgrade check at M=48 (tile_m restores 32 -> 64 when direct bias+res_add forces BN=64)
    x_dg = _DummyCuda((48, 256), "bfloat16", 0x10000000)
    w_dg = _DummyCuda((256, 256), "float8_e4m3fn", 0x20000000)
    sc_dg = _DummyCuda((256, 8), "uint8", 0x30000000)
    b_dg = _DummyCuda((256,), "bfloat16", 0x40000000)
    r_dg = _DummyCuda((48, 256), "bfloat16", 0x50000000)
    o_dg = _DummyCuda((48, 256), "bfloat16", 0x60000000)
    ws_tiny = _DummyCuda((48 * 256,), "float32", 0x70000000)  # cap_sk == 1 -> forces sk == 1
    seen_dispatches.clear()
    with monkeypatch.context() as mc:
        mc.setattr(G, "resolve_sm_count", lambda tgt=None: 70)
        mc.setattr(G, "_get_quant_gemm_runner", lambda kind, tgt, xdt, bdt, pdl, epilogue="none", tile_m=64, tile_n=64, split_k=False: _CaptureProbeRunner(tile_m, tile_n, split_k))
        mc.setattr(G, "resolve_stream", lambda ref=None, stream=None: None)
        mc.setattr(G, "resolve_stream_handle", lambda ref=None, stream=None: 0)
        mc.setattr(_capture, "keep", lambda *objs: None)
        mc.setattr(_capture, "depth", 1)
        G.launch_quant_gemm(
            "mxfp8",
            x=x_dg,
            w=w_dg,
            sc=sc_dg,
            s2_ptr=None,
            s2_val=1.0,
            out=o_dg,
            M=48,
            N=256,
            K=256,
            x_dt="bfloat16",
            bias=b_dg,
            bias_dt="bfloat16",
            epi="res_add",
            epi_arg=r_dg,
            eff_target="sm_120a",
            eff_stream=None,
            use_pdl=True,
            workspace=ws_tiny,
            split_k="auto",
        )
    assert seen_dispatches == [(64, 64, False, 256 // 64, 1)]


def test_t2_2_multi_linear_group_cpu_validation_and_dispatch(monkeypatch: pytest.MonkeyPatch):
    """Verify MultiLinearGroup capture guard, metadata, scratch_shape/dispatch alignment, and validation errors."""
    segs = [
        {"fmt": "nvfp4", "N": 3072, "w_ptr": 0x10000, "sc_ptr": 0x18000, "s2_ptr": 0x19000, "out_ptr": 0x90000, "out_col_offset": 0, "out_stride": 5120},
        {"fmt": "mxfp8", "N": 1024, "w_ptr": 0x20000, "sc_ptr": 0x28000, "out_ptr": 0x90000, "out_col_offset": 3072, "out_stride": 5120},
        {"fmt": "bf16", "N": 1024, "w_ptr": 0x30000, "out_ptr": 0x90000, "out_col_offset": 4096, "out_stride": 5120},
    ]
    # CaptureError inside capture
    with monkeypatch.context() as mc:
        mc.setattr(_capture, "depth", 1)
        with pytest.raises(CaptureError):
            Q.MultiLinearGroup.from_segments(segs, target="sm_120a")

    with pytest.raises(ValueError, match="non-empty"):
        Q.MultiLinearGroup.from_segments([], target="sm_120a")
    with pytest.raises(TypeError, match="include_gemm"):
        Q.MultiLinearGroup.from_segments(segs, target="sm_120a", include_gemm=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="include_gemv"):
        Q.MultiLinearGroup.from_segments(segs, target="sm_120a", include_gemv=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="include_gemm or include_gemv"):
        Q.MultiLinearGroup.from_segments(segs, target="sm_120a", include_gemm=False, include_gemv=False)

    grp = Q.MultiLinearGroup.from_segments(segs, target="sm_120a")
    assert grp.n_segs == 3
    assert grp.total_n == 5120
    assert grp.has_nvfp4 is True
    assert grp.available_rpcs == (4, 32, 64)
    assert grp.total_ctas(4) == 5120 // 4
    assert grp.total_ctas(32) == 5120 // 32
    assert grp.total_ctas(64) == 5120 // 64
    # LPT order applied in prebuilt descriptor
    assert [int(grp.desc_np(64)[i, 1] & 0xFFFFFFFF) for i in range(3)] == [0, 1, 2]

    # Scratch shape matches dispatch across M=1..48, verify_parity, explicit split_k=2 at M=4
    assert grp.scratch_shape(1, "auto", K=3072) is None
    assert grp.scratch_shape(4, "auto", K=3072) is None
    assert grp.scratch_shape(6, "auto", K=3072, verify_parity=True) is None
    assert grp.scratch_shape(16, "auto", K=3072) == (3, 16, 5120)  # rpc=32, sk=3
    assert grp.scratch_shape(48, "auto", K=3072) == (2, 48, 5120)  # rpc=64, sk=2 (80*1=80 -> wave=210, sk=2)
    assert grp.scratch_shape(4, 2, K=3072) == (2, 4, 5120)  # explicit split_k=2 at M=4 uses rpc=32

    grp_gemm_only = Q.MultiLinearGroup.from_segments(segs, target="sm_120a", include_gemv=False)
    assert grp_gemm_only.available_rpcs == (32, 64)
    assert grp_gemm_only.scratch_shape(4, "auto", K=3072) == (3, 4, 5120)

    # MEDIUM-1 regression: shared _choose_multi_linear_gemm_rpc keeps M<=8, total_n<=16384 on rpc=32
    # even when GEMV is skipped (include_gemv=False, explicit split_k>1 at M<=4, or verify_parity=True).
    segs_14720 = [
        {"fmt": "nvfp4", "N": 12288, "w_ptr": 0x10000, "sc_ptr": 0x18000, "s2_ptr": 0x19000, "out_ptr": 0x90000, "out_col_offset": 0, "out_stride": 14720},
        {"fmt": "mxfp8", "N": 2432, "w_ptr": 0x20000, "sc_ptr": 0x28000, "out_ptr": 0x90000, "out_col_offset": 12288, "out_stride": 14720},
    ]
    grp_14720_full = Q.MultiLinearGroup.from_segments(segs_14720, target="sm_120a")
    grp_14720_gemm = Q.MultiLinearGroup.from_segments(segs_14720, target="sm_120a", include_gemv=False)
    assert grp_14720_gemm._resolve_dispatch(4, "auto", False) == (False, 32)
    assert grp_14720_gemm._resolve_dispatch(6, "auto", False) == (False, 32)
    assert grp_14720_gemm._resolve_dispatch(12, "auto", False) == (False, 64)
    assert grp_14720_full._resolve_dispatch(4, 2, False) == (False, 32)
    assert grp_14720_gemm._resolve_dispatch(6, "auto", True) == (False, 32)

    with pytest.raises(ValueError, match="verify_parity=True"):
        grp.scratch_shape(16, 2, K=3072, verify_parity=True)
    with pytest.raises(ValueError, match="rows_per_cta"):
        grp.scratch_shape(16, 2, K=3072, rows_per_cta=16)

    x_dummy = _DummyCuda((8, 3072), "bfloat16", 0x100000)
    with pytest.raises(ValueError, match="verify_parity=True"):
        grp.forward(x_dummy, split_k=2, verify_parity=True)
    with pytest.raises(TypeError, match="verify_parity"):
        grp.forward(x_dummy, verify_parity=1)  # type: ignore[arg-type]
    grp_gemv_only = Q.MultiLinearGroup.from_segments(segs, target="sm_120a", include_gemm=False)
    with pytest.raises(ValueError, match="include_gemm=True"):
        grp_gemv_only.scratch_shape(16, 2, K=3072)
    with pytest.raises(ValueError, match="include_gemm=True"):
        grp_gemv_only.forward(x_dummy, split_k=2)

    # multi_linear_gemv forwards keep_tensors into _capture.keep, _record_foreign_stream, and runner.launch
    import contextlib

    desc_dummy = _DummyCuda((3, 8), "uint64", 0x200000)
    keep_w = _DummyCuda((5120, 3072), "uint8", 0x300000)
    keep_out = _DummyCuda((4, 5120), "bfloat16", 0x400000)
    kept_objs: list[object] = []
    rec_objs: list[object] = []
    launch_keeps: list[tuple[object, ...]] = []
    stream_ref_seen: list[object] = []

    class _FakeGemvRunner:
        def launch(self, *args, keep_tensors=()):
            del args
            launch_keeps.append(tuple(keep_tensors))

    @contextlib.contextmanager
    def _fake_alloc_stream(ref, eff_st):
        del eff_st
        stream_ref_seen.append(ref)
        yield "ext_stream"

    with monkeypatch.context() as mc:
        mc.setattr(Q, "_check_primary_cuda_device", lambda dev_idx, fn: None)
        mc.setattr(Q, "_get_multi_linear_gemv_runner", lambda *a, **kw: _FakeGemvRunner())
        mc.setattr(Q, "resolve_stream", lambda ref=None, stream=None: None)
        mc.setattr(Q, "resolve_stream_handle", lambda ref=None, stream=None: 0)
        mc.setattr(Q, "_allocation_stream", _fake_alloc_stream)
        mc.setattr(Q, "_record_foreign_stream", lambda t, ext: rec_objs.append((t, ext)))
        mc.setattr(_capture, "depth", 1)
        mc.setattr(_capture, "keep", lambda *objs: kept_objs.extend(objs))
        x_m4 = _DummyCuda((4, 3072), "bfloat16", 0x100000)
        Q.multi_linear_gemv(x_m4, desc_dummy, 80, 3, keep_tensors=(keep_w, keep_out), target="sm_120a")
        for obj in (keep_w, keep_out, desc_dummy, x_m4):
            assert obj in kept_objs
            assert (obj, "ext_stream") in rec_objs
            assert obj in launch_keeps[0]
        assert len(stream_ref_seen) == 1


def test_t1_4_linear_bf16_split_k_and_batch_invariant_cpu(monkeypatch: pytest.MonkeyPatch):
    """linear_bf16 explicit split_k and batch_invariant=True bypass hosted bf16_gemm deferral even at large M."""
    calls: list[tuple[str, dict]] = []

    def _fake_splitk_gemm(x, w, *, split_k, mode, out, workspace, target, stream, batch_invariant=False):
        calls.append(("splitk", dict(split_k=split_k, batch_invariant=batch_invariant, target=target)))
        return out

    def _fake_choose_sk(M, N, K, *, precision, target, batch_invariant=False):
        return 1 if batch_invariant else 2

    def _fake_hosted(a, b, c, stream=None):
        calls.append(("hosted", {}))

    monkeypatch.setattr(_dsl_ops.splitk, "splitk_bf16_gemm", _fake_splitk_gemm)
    monkeypatch.setattr(_dsl_ops.splitk, "choose_split_k", _fake_choose_sk)
    monkeypatch.setattr(_dsl_ops, "_try_hosted_tc_kernel", lambda name, target: _fake_hosted)
    monkeypatch.setattr(_dsl_ops, "_resolve_target_pdl", lambda target, pdl: (str(target or "sm_120a"), bool(pdl)))
    monkeypatch.setattr(_dsl_ops, "_validate_bf16_linear_operands", lambda x, w, out, **kw: (x.shape[0], w.shape[0], x.shape[1], "none", out, None, False))

    x_512 = _DummyCuda((512, 3072), "bfloat16", 0x10000)
    w_3072 = _DummyCuda((3072, 3072), "bfloat16", 0x20000)
    out_512 = _DummyCuda((512, 3072), "bfloat16", 0x30000)

    # sm_100f hosted_m_thresh=256: M=512 auto defers to hosted, explicit split_k=1 & batch_invariant=True stay on splitk
    calls.clear()
    _dsl_ops.linear_bf16(x_512, w_3072, out_512, target="sm_100f")
    assert calls == [("hosted", {})]

    calls.clear()
    _dsl_ops.linear_bf16(x_512, w_3072, out_512, split_k=1, target="sm_100f")
    assert calls == [("splitk", {"split_k": 1, "batch_invariant": False, "target": "sm_100f"})]

    calls.clear()
    _dsl_ops.linear_bf16(x_512, w_3072, out_512, batch_invariant=True, target="sm_100f")
    assert calls == [("splitk", {"split_k": 1, "batch_invariant": True, "target": "sm_100f"})]

    # sm_120a hosted_m_thresh=513: M=640 auto defers to hosted, explicit split_k=1 stays on splitk
    x_640 = _DummyCuda((640, 3072), "bfloat16", 0x10000)
    out_640 = _DummyCuda((640, 3072), "bfloat16", 0x30000)
    calls.clear()
    _dsl_ops.linear_bf16(x_640, w_3072, out_640, target="sm_120a")
    assert calls == [("hosted", {})]

    calls.clear()
    _dsl_ops.linear_bf16(x_640, w_3072, out_640, split_k=1, target="sm_120a")
    assert calls == [("splitk", {"split_k": 1, "batch_invariant": False, "target": "sm_120a"})]

    # M=1..7 routes through splitk_bf16_gemm when batch_invariant=True or explicit split_k is set
    x_4 = _DummyCuda((4, 3072), "bfloat16", 0x10000)
    out_4 = _DummyCuda((4, 3072), "bfloat16", 0x30000)
    calls.clear()
    _dsl_ops.linear_bf16(x_4, w_3072, out_4, batch_invariant=True, target="sm_120a")
    assert calls == [("splitk", {"split_k": 1, "batch_invariant": True, "target": "sm_120a"})]

    calls.clear()
    _dsl_ops.linear_bf16(x_4, w_3072, out_4, split_k=2, target="sm_120a")
    assert calls == [("splitk", {"split_k": 2, "batch_invariant": False, "target": "sm_120a"})]

    # Explicit split_k > 1 on unsupported shape or use_hosted_gemm=False raises ValueError instead of silent fallback
    w_small = _DummyCuda((256, 3072), "bfloat16", 0x20000)
    out_small = _DummyCuda((16, 256), "bfloat16", 0x30000)
    with pytest.raises(ValueError, match="explicit split_k=2"):
        _dsl_ops.linear_bf16(_DummyCuda((16, 3072), "bfloat16", 0x10000), w_small, out_small, split_k=2, target="sm_120a")
    with pytest.raises(ValueError, match="use_hosted_gemm=True"):
        _dsl_ops.linear_bf16(x_512, w_3072, out_512, split_k=2, use_hosted_gemm=False, target="sm_120a")

    # Under not bi + auto + workspace=None + capture: short-circuit sk=1 BEFORE calling choose_split_k
    with monkeypatch.context() as mc:
        mc.setattr(_capture, "depth", 1)
        mc.setattr(_dsl_ops.splitk, "choose_split_k", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no probe in capture")))
        calls.clear()
        _dsl_ops.linear_bf16(x_512, w_3072, out_512, target="sm_120a")
        assert calls == [("splitk", {"split_k": 1, "batch_invariant": False, "target": "sm_120a"})]

    # Under bi=True and chosen sk > 1: hard invariant (ValueError on small workspace; CaptureError on workspace=None in capture)
    with monkeypatch.context() as mc:
        mc.setattr(_dsl_ops.splitk, "choose_split_k", lambda *a, **kw: 2)
        small_ws = _DummyCuda((1, 4, 3072), "float32", 0x20000000)
        with pytest.raises(ValueError, match="batch-invariant split_k=2"):
            _dsl_ops.linear_bf16(x_4, w_3072, out_4, workspace=small_ws, batch_invariant=True, target="sm_120a")
        mc.setattr(_capture, "depth", 1)
        with pytest.raises(CaptureError, match="batch-invariant split_k=2"):
            _dsl_ops.linear_bf16(x_4, w_3072, out_4, batch_invariant=True, target="sm_120a")

    # Explicit split_k > 1 without workspace during capture raises CaptureError
    with monkeypatch.context() as mc:
        mc.setattr(_capture, "depth", 1)
        with pytest.raises(CaptureError, match="workspace"):
            _dsl_ops.linear_bf16(x_512, w_3072, out_512, split_k=4, target="sm_120a")

    # Invalid arguments
    with pytest.raises(ValueError, match="exceeds available K-blocks"):
        _dsl_ops.linear_bf16(x_512, w_3072, out_512, split_k=49, target="sm_120a")
    for bad_sk in (0, -1, "bogus"):
        with pytest.raises(ValueError, match="split_k"):
            _dsl_ops.linear_bf16(x_512, w_3072, out_512, split_k=bad_sk, target="sm_120a")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="split_k"):
        _dsl_ops.linear_bf16(x_512, w_3072, out_512, split_k=True, target="sm_120a")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="batch_invariant"):
        _dsl_ops.linear_bf16(x_512, w_3072, out_512, batch_invariant=1, target="sm_120a")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Offline Compile / Zero-Spill / PTX Invariant Verification (sm_120a & sm_100f)
# ---------------------------------------------------------------------------


@pytest.mark.compile
def test_wave3_ptx_p1_1_p1_2_p1_3_s1_invariants_compile():
    """Verify .minnctapersm, shfl.sync.bfly, L2::256B, 0 B spills, and strict sleek-ptx audit across sm_120a, sm_100f & sm_107f."""
    if importlib.util.find_spec("cutlass") is None:
        pytest.skip("cutlass required")
    specs: list[dict] = []
    meta: list[tuple[str, str, int | None, bool, bool]] = []  # (label, kind, min_cta, expect_shfl, expect_l2)

    for tgt in ("sm_120a", "sm_100f", "sm_107f"):
        for kind in ("nvfp4_modelopt", "mxfp8"):
            for tm, tn, min_cta in ((16, 64, 4), (32, 64, 4), (64, 64, 3), (16, 32, 8), (32, 32, 6)):
                fk = dict(
                    kind=kind,
                    x_dtype="bfloat16",
                    bias_dtype="none",
                    pdl=True,
                    epilogue="none",
                    tile_m=tm,
                    split_k=False,
                    l2_256b=True,
                )
                if tn != 64:
                    fk["tile_n"] = tn
                specs.append(
                    dict(
                        mod_name=G._CUTE_GEMM_MOD,
                        qualname="make_quant_gemm_kernel",
                        factory_kwargs=fk,
                        target=tgt,
                        name=G._gemm_export_name(kind, "bfloat16", "none", "none", tm, False, True, tile_n=tn),
                        allow_spill=False,
                        mod_file=str(G._CUTE_GEMM_FILE),
                    )
                )
                meta.append((f"{kind}_m{tm}_n{tn}@{tgt}", kind, min_cta, kind == "nvfp4_modelopt", True))

        for tm, tn, min_cta in ((16, 64, 4), (16, 32, 8), (32, 32, 6)):
            fk = dict(tile_m=tm, split_k=False, pdl=True, l2_256b=True)
            if tn != 64:
                fk["tile_n"] = tn
            specs.append(
                dict(
                    mod_name=G._CUTE_GEMM_MOD,
                    qualname="make_multi_linear_gemm_kernel",
                    factory_kwargs=fk,
                    target=tgt,
                    name=G._multi_linear_gemm_export_name(tm, False, True, tile_n=tn),
                    allow_spill=False,
                    mod_file=str(G._CUTE_GEMM_FILE),
                )
            )
            meta.append((f"ml_gemm_m{tm}_n{tn}@{tgt}", "ml_gemm", min_cta, True, True))

        specs.append(
            dict(
                mod_name=G._CUTE_GEMM_MOD,
                qualname="make_multi_linear_splitk_reduce_kernel",
                factory_kwargs=dict(pdl=True, rows_per_cta=32),
                target=tgt,
                name=G._multi_linear_splitk_reduce_export_name(True, rows_per_cta=32),
                allow_spill=False,
                mod_file=str(G._CUTE_GEMM_FILE),
            )
        )
        meta.append((f"ml_red_n32@{tgt}", "ml_red", None, False, False))

        specs.append(
            dict(
                mod_name=V._CUTE_GEMV_MOD,
                qualname="make_multi_linear_gemv_kernel",
                factory_kwargs=dict(b_tile=8, use_clc=False, pdl=True, l2_256b=True),
                target=tgt,
                name=f"sleek_multi_linear_gemv_bt8_pdl_{tgt}",
                max_regs=64,
                allow_spill=False,
                mod_file=str(V._CUTE_GEMV_FILE),
            )
        )
        meta.append((f"ml_gemv_bt8@{tgt}", "ml_gemv", None, False, True))

    arts = precompile_cute_factories(specs)
    assert len(arts) == len(specs)
    for (lbl, kind, min_cta, expect_shfl, expect_l2), art in zip(meta, arts, strict=True):
        assert isinstance(art.stack_bytes, int) and not isinstance(art.stack_bytes, bool) and art.stack_bytes == 0, (
            f"spill in {lbl}: {art}"
        )
        if kind == "ml_gemv":
            assert art.regs is not None and art.regs <= 64, f"ml_gemv_bt8 regs > 64 in {lbl}: {art.regs}"
        ptx = dsl_ptx_for(art)
        if min_cta is not None:
            assert f".minnctapersm {min_cta}" in ptx, f"missing .minnctapersm {min_cta} in {lbl}"
        if expect_shfl:
            assert "shfl.sync.bfly" in ptx, f"missing P1-2 shfl.sync.bfly in {lbl}"
        if expect_l2:
            assert "L2::256B" in ptx, f"missing P1-3 L2::256B in {lbl}"
        reports = sleek_ptx.lint_text(ptx)
        assert reports and sleek_ptx.verdict(reports) in ("pass", "vacuous"), (
            f"lint_text failed in {lbl}: {sleek_ptx.reasons(reports)}"
        )
        pdl_rep = sleek_ptx.pdl_lint_text(ptx)
        assert pdl_rep.get("verdict") == "pass" and pdl_rep.get("entry_wait_ok") is True, f"pdl_lint fail {lbl}"
        art_path = Path(str(art.ptx_path)) if getattr(art, "ptx_path", None) else None
        if art_path is not None and art_path.exists():
            proc = subprocess.run(
                [sys.executable, "-m", "sleek_ptx", "check", "--max-stack", "0", "--strict", "--pdl-entry-wait", "--pdl-expected", str(art_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"sleek_ptx check --strict failed in {lbl}:\n{proc.stdout}\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 3. Live GPU Parity, 0-ULP Bit-Exactness, MultiLinearGroup & CUDAGraph Tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required")
@pytest.mark.parametrize("kind", ["nvfp4_modelopt", "mxfp8"])
@pytest.mark.parametrize("K", [32, 96, 256, 3072])
def test_gpu_p1_2_and_s1_bn32_vs_bn64_zero_ulp_parity(kind: str, K: int):
    """BN=32 and BN=64 produce 0-ULP bit-exact identical BF16 outputs across K tails and full K."""
    rng = np.random.default_rng(1000 + K + (0 if kind == "nvfp4_modelopt" else 7))
    M, N = 16, 133  # non-multiple-of-32/64 N tests OOB tail masking
    x_np = (rng.standard_normal((M, K)) * 0.5).astype(np.float32)
    w_np = (rng.standard_normal((N, K)) * 0.25).astype(np.float32)
    x_gpu = _bf16_tensor(x_np)
    x_bf16_f32 = _bf16_to_f32(x_gpu)

    tgt = str(P.resolve_target(None))
    if kind == "nvfp4_modelopt":
        w_u8, sc_u8, s2 = Q.pack_nvfp4_modelopt_np(w_np)
        w_dq = Q.dequantize_nvfp4_modelopt_np(w_u8, sc_u8, s2)
        w_gpu = sleek.from_numpy(w_u8).to("cuda")
        sc_gpu = sleek.from_numpy(sc_u8).view(sleek.float8_e4m3fn).to("cuda")
        s2_gpu = sleek.from_numpy(np.array([s2], dtype=np.float32)).to("cuda")
    else:
        w_u8, sc_u8 = Q.pack_mxfp8_np(w_np)
        w_dq = Q.dequantize_mxfp8_np(w_u8, sc_u8)
        w_gpu = sleek.from_numpy(w_u8).view(sleek.float8_e4m3fn).to("cuda")
        sc_gpu = sleek.from_numpy(sc_u8).to("cuda")
        s2_gpu = None
        s2 = 1.0

    ref = x_bf16_f32 @ w_dq.T
    out_64 = sleek.zeros((M, N), dtype=sleek.bfloat16, device="cuda")
    out_32 = sleek.zeros((M, N), dtype=sleek.bfloat16, device="cuda")

    r64 = G._get_quant_gemm_runner(kind, tgt, "bfloat16", "none", True, epilogue="none", tile_m=16, tile_n=64, split_k=False)
    r32 = G._get_quant_gemm_runner(kind, tgt, "bfloat16", "none", True, epilogue="none", tile_m=16, tile_n=32, split_k=False)
    sh = G.resolve_stream_handle(ref=x_gpu)
    s2_u64 = s2_gpu.data_ptr() if s2_gpu is not None else 0
    for runner, out_buf, tn in ((r64, out_64, 64), (r32, out_32, 32)):
        gx = (N + tn - 1) // tn
        gy = (M + 16 - 1) // 16
        runner.launch(
            sh,
            x_gpu.data_ptr(),
            w_gpu.data_ptr(),
            sc_gpu.data_ptr(),
            s2_u64,
            float(s2),
            out_buf.data_ptr(),
            0,
            0,
            M,
            N,
            K,
            1,
            gx,
            gy,
            1,
        )
    synchronize()

    u64 = _bf16_to_u16(out_64)
    u32 = _bf16_to_u16(out_32)
    assert np.array_equal(u64, u32), f"{kind} K={K}: {int(np.count_nonzero(u64 != u32))} bit diffs between BN=64 and BN=32"
    assert _rel_l2(_bf16_to_f32(out_32), ref) < 0.005


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required")
@pytest.mark.parametrize("epi", ["none", "relu2", "row_mul", "res_add"])
@pytest.mark.parametrize("M,N,K,sk", [(16, 256, 3072, 1), (16, 256, 3072, 4), (32, 256, 3072, 2), (64, 256, 3072, 1)])
def test_gpu_s1_bn32_public_linear_epilogues_and_splitk(epi: str, M: int, N: int, K: int, sk: int):
    """Public nvfp4_modelopt_linear & mxfp8_linear_infer route narrow-N shapes through BN=32 with exact parity."""
    rng = np.random.default_rng(2026 + M + N + sk + len(epi))
    x_np = (rng.standard_normal((M, K)) * 0.4).astype(np.float32)
    w_np = (rng.standard_normal((N, K)) * 0.25).astype(np.float32)
    b_np = (rng.standard_normal((N,)) * 0.1).astype(np.float32)
    e_np = (rng.standard_normal((M, N) if epi == "res_add" else (N,)) * 0.5).astype(np.float32)

    x_gpu = _bf16_tensor(x_np)
    b_gpu = _bf16_tensor(b_np) if sk > 1 or epi == "res_add" else None
    e_gpu = _bf16_tensor(e_np) if epi in ("row_mul", "res_add") else None
    x_f32 = _bf16_to_f32(x_gpu)
    b_f32 = _bf16_to_f32(b_gpu) if b_gpu is not None else None
    e_f32 = _bf16_to_f32(e_gpu) if e_gpu is not None else None

    for kind in ("nvfp4_modelopt", "mxfp8"):
        if kind == "nvfp4_modelopt":
            w_u8, sc_u8, s2 = Q.pack_nvfp4_modelopt_np(w_np)
            w_dq = Q.dequantize_nvfp4_modelopt_np(w_u8, sc_u8, s2)
            out = Q.nvfp4_modelopt_linear(
                x_gpu,
                sleek.from_numpy(w_u8).to("cuda"),
                sleek.from_numpy(sc_u8).view(sleek.float8_e4m3fn).to("cuda"),
                sleek.from_numpy(np.array([s2], dtype=np.float32)).to("cuda"),
                bias=b_gpu,
                epilogue=epi,
                epilogue_vec=e_gpu,
                split_k=sk,
            )
        else:
            w_u8, sc_u8 = Q.pack_mxfp8_np(w_np)
            w_dq = Q.dequantize_mxfp8_np(w_u8, sc_u8)
            out = Q.mxfp8_linear_infer(
                x_gpu,
                sleek.from_numpy(w_u8).view(sleek.float8_e4m3fn).to("cuda"),
                sleek.from_numpy(sc_u8).to("cuda"),
                bias=b_gpu,
                epilogue=epi,
                epilogue_vec=e_gpu,
                split_k=sk,
            )
        synchronize()
        ref = x_f32 @ w_dq.T
        if b_f32 is not None:
            ref = ref + b_f32[None, :]
        if epi == "relu2":
            r = np.maximum(ref, 0.0)
            ref = r * r
        elif epi == "row_mul":
            ref = ref * e_f32[None, :]
        elif epi == "res_add":
            ref = ref + e_f32
        assert _rel_l2(_bf16_to_f32(out), ref) < 0.006, f"{kind} epi={epi} M={M} sk={sk}"


def _make_gpu_mixed_segments(rng: np.random.Generator, K: int, spec: list[tuple[str, int, bool]], *, odd_offset: bool = False):
    """Allocate CUDA mixed-format segments + FP32 dequant references + shared BF16 output buffer."""
    extra = 1 if odd_offset else 0
    total_n = sum(n for _, n, _ in spec)
    out_stride = total_n + extra + (1 if odd_offset else 0)
    col_cur = extra
    segs: list[dict] = []
    refs: list[tuple[int, int, np.ndarray, np.ndarray | None]] = []
    keep: list[object] = []

    for fmt, N_s, has_bias in spec:
        w_f32 = (rng.standard_normal((N_s, K)) * 0.25).astype(np.float32)
        seg: dict[str, object] = {"fmt": fmt, "N": N_s, "out_col_offset": col_cur, "out_stride": out_stride}
        if fmt == "bf16":
            w_gpu = _bf16_tensor(w_f32)
            w_dq = _bf16_to_f32(w_gpu)
            seg["weight"] = w_gpu
            keep.append(w_gpu)
        elif fmt == "mxfp8":
            w_u8, sc_u8 = Q.pack_mxfp8_np(w_f32)
            w_dq = Q.dequantize_mxfp8_np(w_u8, sc_u8)
            w_gpu = sleek.from_numpy(w_u8).view(sleek.float8_e4m3fn).to("cuda")
            sc_gpu = sleek.from_numpy(sc_u8).to("cuda")
            seg["weight"] = w_gpu
            seg["weight_scale"] = sc_gpu
            keep.extend((w_gpu, sc_gpu))
        else:
            w_u8, sc_u8, s2 = Q.pack_nvfp4_modelopt_np(w_f32)
            w_dq = Q.dequantize_nvfp4_modelopt_np(w_u8, sc_u8, s2)
            w_gpu = sleek.from_numpy(w_u8).to("cuda")
            sc_gpu = sleek.from_numpy(sc_u8).view(sleek.float8_e4m3fn).to("cuda")
            s2_gpu = sleek.from_numpy(np.array([s2], dtype=np.float32)).to("cuda")
            seg["weight"] = w_gpu
            seg["weight_scale"] = sc_gpu
            seg["weight_scale_2"] = s2_gpu
            keep.extend((w_gpu, sc_gpu, s2_gpu))
        b_f32 = None
        if has_bias:
            b_gpu = _bf16_tensor((rng.standard_normal((N_s,)) * 0.1).astype(np.float32))
            b_f32 = _bf16_to_f32(b_gpu)
            seg["bias"] = b_gpu
            keep.append(b_gpu)
        segs.append(seg)
        refs.append((col_cur, N_s, w_dq, b_f32))
        col_cur += N_s
    return segs, refs, keep, out_stride


def _eval_mixed_ref(x_f32: np.ndarray, refs: list[tuple[int, int, np.ndarray, np.ndarray | None]], out_stride: int) -> np.ndarray:
    M = x_f32.shape[0]
    ref = np.zeros((M, out_stride), dtype=np.float32)
    for col, n_s, w_dq, b_f32 in refs:
        y = x_f32 @ w_dq.T
        if b_f32 is not None:
            y = y + b_f32[None, :]
        ref[:, col : col + n_s] = y
    return ref


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required")
@pytest.mark.parametrize("M", [5, 6, 8])
def test_gpu_w3_6_multi_linear_gemv_bt8_1stage_bit_exact_parity(M: int):
    """1-stage BF16/MXFP8 + 2-stage NVFP4 multi_linear_gemv(b_tile=8) matches single-row M=1 bit-for-bit."""
    rng = np.random.default_rng(3000 + M)
    K = 512
    spec = [("nvfp4", 96, True), ("mxfp8", 84, True), ("bf16", 76, False)]
    segs, _, keep, out_stride = _make_gpu_mixed_segments(rng, K, spec, odd_offset=True)
    out_bt8 = sleek.zeros((M, out_stride), dtype=sleek.bfloat16, device="cuda")

    segs_bt8 = [dict(s, out=out_bt8) for s in segs]
    d_np, t_ctas = Q.build_multi_linear_desc(segs_bt8, rows_per_cta=4)
    d_gpu = sleek.from_numpy(d_np).to("cuda")

    x_np = (rng.standard_normal((M, K)) * 0.4).astype(np.float32)
    x_gpu = _bf16_tensor(x_np)
    Q.multi_linear_gemv(x_gpu, d_gpu, t_ctas, len(segs), use_clc=False)

    # Row-by-row M=1 reference
    for r in range(M):
        x_row = _bf16_tensor(x_np[r : r + 1])
        out_row = sleek.zeros((1, out_stride), dtype=sleek.bfloat16, device="cuda")
        segs_row = [dict(s, out=out_row) for s in segs]
        dr_np, tr = Q.build_multi_linear_desc(segs_row, rows_per_cta=4)
        dr_gpu = sleek.from_numpy(dr_np).to("cuda")
        Q.multi_linear_gemv(x_row, dr_gpu, tr, len(segs), use_clc=False)
        synchronize()
        out_bt1_r = _bf16_to_u16(out_row)[0]
        got_r = _bf16_to_u16(out_bt8)[r]
        assert np.array_equal(got_r, out_bt1_r), f"M={M} row={r}: b_tile=8 diverged from M=1"
    del keep


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required")
@pytest.mark.parametrize("K", [96, 256, 3072])
def test_gpu_p1_4_p1_5_bn32_multi_linear_gemm_parity(K: int):
    """Verify LPT sort bit-exactness, BN=32 vs BN=64 bit-exactness, and Split-K auto parity on mixed segments."""
    rng = np.random.default_rng(4000 + K)
    M = 16
    spec = [("nvfp4", 133, True), ("mxfp8", 97, True), ("bf16", 71, False)]
    segs, refs, keep, out_stride = _make_gpu_mixed_segments(rng, K, spec, odd_offset=True)
    x_gpu = _bf16_tensor((rng.standard_normal((M, K)) * 0.4).astype(np.float32))
    ref = _eval_mixed_ref(_bf16_to_f32(x_gpu), refs, out_stride)

    outs = {}
    for tag, rpc, sort_flag, sk in (
        ("n64_lpt", 64, True, 1),
        ("n64_raw", 64, False, 1),
        ("n32_lpt", 32, True, 1),
        ("n32_auto", 32, True, "auto"),
        ("n64_auto", 64, True, "auto"),
    ):
        out = sleek.zeros((M, out_stride), dtype=sleek.bfloat16, device="cuda")
        s_list = [dict(s, out=out) for s in segs]
        d_np, t_ctas = Q.build_multi_linear_desc(s_list, rows_per_cta=rpc, sort_heaviest_first=sort_flag)
        d_gpu = sleek.from_numpy(d_np).to("cuda")
        Q.multi_linear_gemm(x_gpu, d_gpu, t_ctas, len(segs), split_k=sk, rows_per_cta=rpc, keep_tensors=(*keep, out))
        synchronize()
        outs[tag] = out

    # 0-ULP bit-exact across LPT sort and BN=32 vs BN=64 at sk=1
    assert np.array_equal(_bf16_to_u16(outs["n64_lpt"]), _bf16_to_u16(outs["n64_raw"]))
    assert np.array_equal(_bf16_to_u16(outs["n64_lpt"]), _bf16_to_u16(outs["n32_lpt"]))
    for tag, out in outs.items():
        assert _rel_l2(_bf16_to_f32(out), ref) < 0.005, f"K={K} tag={tag}"


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required")
def test_gpu_t2_2_multi_linear_group_e2e_verify_and_cudagraph():
    """Verify MultiLinearGroup across M=1..48, verify_parity=True bit-exactness, and CUDAGraph capture/replay."""
    rng = np.random.default_rng(5050)
    K = 512
    spec = [("nvfp4", 256, True), ("mxfp8", 128, False), ("bf16", 128, True)]
    segs, refs, keep, out_stride = _make_gpu_mixed_segments(rng, K, spec, odd_offset=False)
    max_m = 48
    out_buf = sleek.zeros((max_m, out_stride), dtype=sleek.bfloat16, device="cuda")
    segs_bound = [dict(s, out=out_buf) for s in segs]

    grp = Q.MultiLinearGroup.from_segments(segs_bound)
    assert grp.available_rpcs == (4, 32, 64)

    # Sweep decode + BN=32 + BN=64 regimes
    for m in (1, 4, 6, 12, 16, 24, 32, 48):
        out_buf.fill_(0.0)
        x_gpu = _bf16_tensor((rng.standard_normal((m, K)) * 0.4).astype(np.float32))
        ws_shape = grp.scratch_shape(m, "auto", K=K)
        ws = sleek.zeros(ws_shape, dtype=sleek.float32, device="cuda") if ws_shape is not None else None
        grp.forward(x_gpu, split_k="auto", workspace=ws)
        synchronize()
        ref = _eval_mixed_ref(_bf16_to_f32(x_gpu), refs, out_stride)
        got = _bf16_to_f32(out_buf)[:m]
        assert _rel_l2(got, ref) < 0.005, f"MultiLinearGroup M={m}"

    # verify_parity=True at M=6 must match M=1 row-by-row bit-for-bit
    x6_np = (rng.standard_normal((6, K)) * 0.4).astype(np.float32)
    x6 = _bf16_tensor(x6_np)
    out_buf.fill_(0.0)
    grp.forward(x6, verify_parity=True)
    synchronize()
    got6_u16 = _bf16_to_u16(out_buf)[:6].copy()
    for r in range(6):
        out_buf.fill_(0.0)
        grp.forward(_bf16_tensor(x6_np[r : r + 1]), verify_parity=True)
        synchronize()
        assert np.array_equal(got6_u16[r], _bf16_to_u16(out_buf)[0]), f"verify_parity mismatch at row {r}"

    # CUDAGraph capture & replay for M=1 (GEMV rpc=4) and M=16 (BN=32 TC GEMM + auto Split-K)
    for m_cap in (1, 16):
        x_cap = _bf16_tensor((rng.standard_normal((m_cap, K)) * 0.4).astype(np.float32))
        ws_shape = grp.scratch_shape(m_cap, "auto", K=K)
        ws_cap = sleek.zeros(ws_shape, dtype=sleek.float32, device="cuda") if ws_shape is not None else None
        # Warm runner cache outside capture
        grp.forward(x_cap, split_k="auto", workspace=ws_cap)
        synchronize()

        g = CUDAGraph()
        with graph(g):
            grp.forward(x_cap, split_k="auto", workspace=ws_cap)
        assert g.node_summary().get("kernel", 0) >= 1

        # Update input in-place and replay
        x_new = _bf16_tensor((rng.standard_normal((m_cap, K)) * 0.5).astype(np.float32))
        x_cap.copy_(x_new)
        out_buf.fill_(0.0)
        g.replay()
        synchronize()
        ref_new = _eval_mixed_ref(_bf16_to_f32(x_cap), refs, out_stride)
        assert _rel_l2(_bf16_to_f32(out_buf)[:m_cap], ref_new) < 0.005, f"CUDAGraph replay M={m_cap}"
    del keep


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required")
def test_gpu_t1_4_linear_bf16_split_k_and_batch_invariant():
    """linear_bf16 explicit split_k=1/2 and batch_invariant=True match FP32 ref and preserve 0-bit identity for M in {1, 4, 8, 16}."""
    rng = np.random.default_rng(6060)
    N, K = 512, 512
    x16_np = (rng.standard_normal((16, K)) * 0.4).astype(np.float32)
    w_np = (rng.standard_normal((N, K)) * 0.25).astype(np.float32)
    x16 = _bf16_tensor(x16_np)
    w = _bf16_tensor(w_np)
    ref16 = _bf16_to_f32(x16) @ _bf16_to_f32(w).T

    out_sk1_16 = _dsl_ops.linear_bf16(x16, w, split_k=1, batch_invariant=True)
    out_sk2_16 = _dsl_ops.linear_bf16(x16, w, split_k=2)
    out_bi_auto_16 = _dsl_ops.linear_bf16(x16, w, split_k="auto", batch_invariant=True)
    synchronize()

    assert _rel_l2(_bf16_to_f32(out_sk1_16), ref16) < 0.004
    assert _rel_l2(_bf16_to_f32(out_sk2_16), ref16) < 0.004
    assert _rel_l2(_bf16_to_f32(out_bi_auto_16), ref16) < 0.004
    u16_sk1_ref = _bf16_to_u16(out_sk1_16)
    u16_auto_ref = _bf16_to_u16(out_bi_auto_16)
    for m_sub in (1, 4, 8):
        xm = _bf16_tensor(x16_np[:m_sub])
        out_m_sk1 = _dsl_ops.linear_bf16(xm, w, split_k=1, batch_invariant=True)
        out_m_auto = _dsl_ops.linear_bf16(xm, w, split_k="auto", batch_invariant=True)
        synchronize()
        assert np.array_equal(u16_sk1_ref[:m_sub], _bf16_to_u16(out_m_sk1)), f"split_k=1 batch_invariant mismatch at M={m_sub}"
        assert np.array_equal(u16_auto_ref[:m_sub], _bf16_to_u16(out_m_auto)), f"auto batch_invariant mismatch at M={m_sub}"
