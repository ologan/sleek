# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for Blackwell non-deterministic Stream-K GEMM (sleek.splitk)."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from sleek.splitk import (
    list_streamk_aot_specs,
    splitk_bf16_reference_f64,
    splitk_f16_reference_f64,
    streamk_bf16_gemm,
    streamk_f16_gemm,
)


def test_streamk_deterministic_true_fails_loud():
    class _Dummy:
        shape = (16, 64)

    with pytest.raises(ValueError, match="mode='deterministic'"):
        streamk_bf16_gemm(_Dummy(), _Dummy(), deterministic=True)
    with pytest.raises(ValueError, match="mode='deterministic'"):
        streamk_f16_gemm(_Dummy(), _Dummy(), deterministic=True)


def test_streamk_aot_specs_cover_targets():
    for tgt in ("sm_120a", "sm_100f", "sm_103f"):
        specs = list_streamk_aot_specs(tgt)
        assert len(specs) == 4
        assert {s["name"] for s in specs} == {
            "sleek_streamk_bf16_m16",
            "sleek_streamk_bf16_m64",
            "sleek_streamk_f16_m16",
            "sleek_streamk_f16_m64",
        }
        assert all(s["allow_spill"] is False for s in specs)


@pytest.mark.compile
def test_streamk_cpu_aot_zero_spill_and_fence_lint():
    from sleek._aot import precompile_cute_factories

    for tgt in ("sm_120a", "sm_100f", "sm_103f"):
        arts = precompile_cute_factories(list_streamk_aot_specs(tgt, cache_dir=Path(tempfile.mkdtemp())))
        assert len(arts) == 4
        for art in arts:
            assert int(art.stack_bytes or 0) == 0, f"{art.name}@{tgt} stack={art.stack_bytes}"
            assert art.lint and art.lint.get("lint") == "pass", f"{art.name}@{tgt} lint={art.lint}"


@pytest.mark.gpu
def test_streamk_gpu_oracle_parity_bf16_and_f16():
    from _helpers import bf16_cuda_to_f32, bf16_round_f32, to_bf16_cuda

    import sleek

    rng = np.random.default_rng(2026)
    shapes = [
        (7, 80, 192, 5),     # tail M, tail N (<64), partial K split
        (16, 128, 512, 12),  # tile_m=16, forced boundary splits
        (64, 256, 512, 16),  # tile_m=64, forced boundary splits
        (37, 192, 256, 1),   # single CTA full-tile direct st.global.v2.f32 path
    ]
    for M, N, K, n_ctas in shapes:
        a_np = (rng.standard_normal((M, K)) * 0.25).astype(np.float32)
        b_np = (rng.standard_normal((N, K)) * 0.25).astype(np.float32)

        # BF16
        a_bf_np = bf16_round_f32(a_np)
        b_bf_np = bf16_round_f32(b_np)
        a_bf = to_bf16_cuda(a_bf_np)
        b_bf = to_bf16_cuda(b_bf_np)
        ref_bf = splitk_bf16_reference_f64(a_bf_np, b_bf_np)
        y_bf32 = streamk_bf16_gemm(a_bf, b_bf, num_ctas=n_ctas, out_dtype="float32")
        sleek.cuda.synchronize()
        got_bf32 = y_bf32.cpu().numpy()
        max_abs = float(np.max(np.abs(got_bf32 - ref_bf)))
        assert max_abs < 5e-3, f"BF16 f32 shape={(M, N, K)} ctas={n_ctas} max_abs={max_abs}"

        y_bf16 = streamk_bf16_gemm(a_bf, b_bf, num_ctas=n_ctas, out_dtype="bfloat16")
        sleek.cuda.synchronize()
        got_bf16 = bf16_cuda_to_f32(y_bf16)
        max_rel_bf16 = float(np.max(np.abs(got_bf16 - ref_bf)) / max(1e-3, float(np.max(np.abs(ref_bf)))))
        assert max_rel_bf16 < 2e-2, f"BF16 bf16 shape={(M, N, K)} ctas={n_ctas} max_rel={max_rel_bf16}"

        # FP16
        a_f16_np = a_np.astype(np.float16)
        b_f16_np = b_np.astype(np.float16)
        a_f16 = sleek.from_numpy(a_f16_np).to("cuda")
        b_f16 = sleek.from_numpy(b_f16_np).to("cuda")
        ref_f16 = splitk_f16_reference_f64(a_f16_np, b_f16_np)
        y_f32 = streamk_f16_gemm(a_f16, b_f16, num_ctas=n_ctas, out_dtype="float32")
        sleek.cuda.synchronize()
        got_f32 = y_f32.cpu().numpy()
        max_abs_f16 = float(np.max(np.abs(got_f32 - ref_f16)))
        assert max_abs_f16 < 5e-3, f"FP16 f32 shape={(M, N, K)} ctas={n_ctas} max_abs={max_abs_f16}"


def test_streamk_hoists_stage1_runner_above_async_zero_during_capture(monkeypatch):
    """Pass v2 regression: cold _get_streamk_runner under _capture.depth=1 fails BEFORE _async_zero_f32."""
    import sleek.splitk as sk
    from sleek import _capture

    zero_called = {"n": 0}

    class _FakeDtype:
        name = "bfloat16"

    class _FakeTensor:
        def __init__(self, shape):
            self.shape = shape
            self.dtype = _FakeDtype()
            self.is_cuda = True

        def is_contiguous(self):
            return True

        def data_ptr(self):
            return 4096

        def __getitem__(self, _idx):
            return self

    class _FakeWs:
        partials = _FakeTensor((1, 16, 64))

    monkeypatch.setattr(sk, "_check_same_cuda_device", lambda *_a, **_kw: 0)
    monkeypatch.setattr(sk, "_check_primary_cuda_device", lambda *_a, **_kw: None)
    monkeypatch.setattr(sk, "_pick_stream_ref", lambda *_a, **_kw: None)
    monkeypatch.setattr(sk, "resolve_stream", lambda **_kw: 0)
    monkeypatch.setattr(sk, "_check_cuda_tensor", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        sk,
        "_prepare_out_and_workspace",
        lambda **_kw: (_FakeTensor((16, 64)), _FakeWs(), "bfloat16"),
    )
    monkeypatch.setattr(sk, "_async_zero_f32", lambda *_a, **_kw: zero_called.__setitem__("n", zero_called["n"] + 1))
    monkeypatch.setattr(
        sk,
        "_get_streamk_runner",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("cold streamk compile")),
    )
    monkeypatch.setattr(sk, "_get_f32_to_lowp_runner", lambda *_a, **_kw: object())

    prev_depth = _capture.depth
    _capture.depth = 1
    try:
        with pytest.raises(RuntimeError, match="cold streamk compile"):
            # total_work=1*1*2=2 with num_ctas=3 clamped to 2, or num_ctas=2 -> whole_tiles=True;
            # pick K=192 (k_blocks=3), num_ctas=2 -> whole_tiles=False so _async_zero_f32 WOULD run if not hoisted!
            sk.streamk_bf16_gemm(
                _FakeTensor((16, 192)),
                _FakeTensor((64, 192)),
                num_ctas=2,
                out=_FakeTensor((16, 64)),
                workspace=_FakeWs(),
                target="sm_100f",
            )
    finally:
        _capture.depth = prev_depth
    assert zero_called["n"] == 0, "Stage-1 cold miss must raise before mutating accum_buf via _async_zero_f32"
