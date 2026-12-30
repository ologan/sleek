# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for Zero-PyTorch Blackwell Mamba-2 SSD Chunk-Scan & Recurrent Decode (``sleek.ssm``)."""
from __future__ import annotations

import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
from _helpers import bf16_cuda_to_f32, bf16_round_f32, has_cuda, to_bf16_cuda

import sleek
import sleek_ptx
from sleek._aot import dsl_ptx_for
from sleek.ptx import compile_ptx_to_cubin
from sleek.ssm import (
    SSDWorkspace,
    mamba2_ssd_chunk_scan,
    mamba2_ssd_reference_f64,
    mamba2_ssd_step,
    precompile_ssm_kernels,
    ssd_aot_spec,
)


def _rel_l2(got: np.ndarray, ref: np.ndarray) -> float:
    diff = np.linalg.norm((got.astype(np.float64) - ref.astype(np.float64)).ravel())
    denom = np.linalg.norm(ref.astype(np.float64).ravel())
    return float(diff / max(denom, 1e-12))


def _make_ssd_inputs_np(
    rng: np.random.Generator,
    B: int,
    T: int,
    H: int,
    G: int,
    P: int,
    N: int,
    *,
    dt_dtype: str = "float32",
    with_D: bool = False,
    d_dtype: str = "float32",
    with_z: bool = False,
    with_dt_bias: bool = False,
    dt_bias_dtype: str = "float32",
    dt_softplus: bool = False,
    with_init: bool = False,
    large_dt: bool = False,
):
    x = bf16_round_f32((rng.standard_normal((B, T, H, P)) * 0.4).astype(np.float32))
    B_ssm = bf16_round_f32((rng.standard_normal((B, T, G, N)) * 0.35).astype(np.float32))
    C_ssm = bf16_round_f32((rng.standard_normal((B, T, G, N)) * 0.35).astype(np.float32))
    A = (-rng.uniform(0.1, 1.5, size=(H,))).astype(np.float32)

    if dt_softplus:
        dt = rng.uniform(-3.0, 2.0, size=(B, T, H)).astype(np.float32)
        if large_dt:
            dt[:, 0, :] = 28.5
            if T > 1:
                dt[:, -1, :] = -14.0
    else:
        dt = rng.uniform(0.02, 0.25, size=(B, T, H)).astype(np.float32)
    if dt_dtype == "bfloat16":
        dt = bf16_round_f32(dt)

    dt_bias = None
    if with_dt_bias:
        dt_bias = rng.uniform(-0.8, 0.8, size=(H,)).astype(np.float32)
        if dt_bias_dtype == "bfloat16":
            dt_bias = bf16_round_f32(dt_bias)

    D = None
    if with_D:
        D = rng.uniform(-1.0, 1.5, size=(H,)).astype(np.float32)
        if d_dtype == "bfloat16":
            D = bf16_round_f32(D)

    z = None
    if with_z:
        z = bf16_round_f32((rng.standard_normal((B, T, H, P)) * 1.2).astype(np.float32))

    init = None
    if with_init:
        init = (rng.standard_normal((B, H, P, N)) * 0.3).astype(np.float32)

    return x, dt, A, B_ssm, C_ssm, D, z, dt_bias, init


def _to_cuda_opt(arr: np.ndarray | None, dt: str):
    if arr is None:
        return None
    if dt == "bfloat16":
        return to_bf16_cuda(arr)
    return sleek.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to("cuda")


# ---------------------------------------------------------------------------
# 1. CPU Preflight: 0 B Spills + fence_lint across sm_120a, sm_100f, sm_103f, sm_107f
# ---------------------------------------------------------------------------


@pytest.mark.compile
@pytest.mark.parametrize("target", ["sm_120a", "sm_100f", "sm_103f", "sm_107f"])
def test_ssm_all_six_kernels_zero_spills_and_fence_lint_all_targets(target):
    """Compile all 6 Unified CuTe-DSL SSM kernels across Blackwell + Rubin targets with 0 B spills & clean lint."""
    labeled_specs: list[tuple[str, dict[str, object]]] = [
        ("state_passing", ssd_aot_spec("state_passing", target)),
    ]

    # Stage 1: chunk_cumsum across Q, dt_dtype, bias, softplus, dt_limit
    for Q in (32, 64):
        for dt_dt, has_b, sp, lim in (
            ("float32", False, False, False),
            ("bfloat16", True, True, True),
        ):
            labeled_specs.append(
                (
                    f"cumsum_q{Q}_{dt_dt}_b{int(has_b)}_sp{int(sp)}_lim{int(lim)}",
                    ssd_aot_spec(
                        "chunk_cumsum",
                        target,
                        chunk_size=Q,
                        dt_dtype=dt_dt,
                        has_dt_bias=has_b,
                        dt_bias_dtype="bfloat16" if has_b else "float32",
                        dt_softplus=sp,
                        has_dt_limit=lim,
                    ),
                )
            )

    # Stage 2, 4a, 4b, Step across representative (Q, P, N) matrix covering every tiling branch
    for Q, P, N in (
        (32, 32, 16),
        (32, 64, 32),
        (64, 64, 64),
        (64, 128, 128),
    ):
        labeled_specs.append(
            (f"chunk_state_q{Q}_p{P}_n{N}", ssd_aot_spec("chunk_state", target, chunk_size=Q, headdim=P, dstate=N))
        )
        labeled_specs.append((f"chunk_cb_q{Q}_n{N}", ssd_aot_spec("chunk_cb", target, chunk_size=Q, dstate=N)))
        labeled_specs.append(
            (
                f"chunk_scan_out_q{Q}_p{P}_n{N}_full",
                ssd_aot_spec(
                    "chunk_scan_output",
                    target,
                    chunk_size=Q,
                    headdim=P,
                    dstate=N,
                    has_D=True,
                    d_dtype="bfloat16",
                    has_z=True,
                ),
            )
        )
        labeled_specs.append(
            (
                f"step_p{P}_n{N}_full",
                ssd_aot_spec(
                    "step",
                    target,
                    headdim=P,
                    dstate=N,
                    dt_dtype="bfloat16",
                    has_dt_bias=True,
                    dt_bias_dtype="bfloat16",
                    dt_softplus=True,
                    has_dt_limit=True,
                    has_D=True,
                    d_dtype="bfloat16",
                    has_z=True,
                ),
            )
        )

    arts = precompile_ssm_kernels(specs=[sp for _, sp in labeled_specs])
    for (label, _sp), art in zip(labeled_specs, arts, strict=True):
        assert art.stack_bytes is not None and art.stack_bytes == 0, (target, label, art.stack_bytes)
        ptx = dsl_ptx_for(art)
        reports = sleek_ptx.lint_text(ptx)
        verdict = sleek_ptx.verdict(reports)
        assert verdict in ("pass", "vacuous"), (target, label, verdict, sleek_ptx.reasons(reports))
        cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        assert len(cubin) > 0
        assert stats["stack_bytes"] == 0, (target, label, stats)
        assert stats["spill_stores"] == 0, (target, label, stats)
        assert stats["spill_loads"] == 0, (target, label, stats)


def test_ssm_lazy_exports_and_zero_torch_import():
    """Verify top-level lazy exports work cleanly with SLEEK_DSL_BLOCK=torch."""
    import sleek.ops as _ops
    assert _ops.ssm is sys.modules["sleek.ssm"]
    assert _ops.SSDWorkspace is SSDWorkspace
    assert _ops.mamba2_ssd_chunk_scan is mamba2_ssd_chunk_scan
    assert _ops.mamba2_ssd_step is mamba2_ssd_step
    assert "torch" not in sys.modules


def test_ssm_reference_f64_invariants():
    """Verify independent float64 oracle semigroup split, analytical 2-step, softplus stability, and GQA."""
    rng = np.random.default_rng(9901)
    B, T1, T2, H, G, P, N = 2, 11, 17, 4, 2, 8, 6
    T = T1 + T2
    x = rng.standard_normal((B, T, H, P))
    dt = rng.uniform(-2.0, 2.0, size=(B, T, H))
    dt[:, 0, :] = 35.0  # Large positive dt for softplus overflow stability
    dt[:, 1, :] = -35.0  # Large negative dt
    A = -rng.uniform(0.1, 1.0, size=(H,))
    B_ssm = rng.standard_normal((B, T, G, N))
    C_ssm = rng.standard_normal((B, T, G, N))
    D = rng.standard_normal((H,))
    z = rng.standard_normal((B, T, H, P)) * 2.0
    dt_bias = rng.uniform(-0.5, 0.5, size=(H,))
    init = rng.standard_normal((B, H, P, N))

    y_full, s_full = mamba2_ssd_reference_f64(
        x,
        dt,
        A,
        B_ssm,
        C_ssm,
        D=D,
        z=z,
        dt_bias=dt_bias,
        dt_softplus=True,
        dt_limit=(0.01, 2.0),
        initial_states=init,
        return_final_states=True,
    )
    assert np.all(np.isfinite(y_full)) and np.all(np.isfinite(s_full))

    # Semigroup split property: [0:T1] -> s1 -> [T1:T] must match full [0:T] to machine epsilon
    y1, s1 = mamba2_ssd_reference_f64(
        x[:, :T1],
        dt[:, :T1],
        A,
        B_ssm[:, :T1],
        C_ssm[:, :T1],
        D=D,
        z=z[:, :T1],
        dt_bias=dt_bias,
        dt_softplus=True,
        dt_limit=(0.01, 2.0),
        initial_states=init,
        return_final_states=True,
    )
    y2, s2 = mamba2_ssd_reference_f64(
        x[:, T1:],
        dt[:, T1:],
        A,
        B_ssm[:, T1:],
        C_ssm[:, T1:],
        D=D,
        z=z[:, T1:],
        dt_bias=dt_bias,
        dt_softplus=True,
        dt_limit=(0.01, 2.0),
        initial_states=s1,
        return_final_states=True,
    )
    np.testing.assert_allclose(np.concatenate([y1, y2], axis=1), y_full, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(s2, s_full, rtol=1e-13, atol=1e-13)

    # Exact closed-form 2-step check
    x2 = np.array([[[[2.0]], [[3.0]]]])  # [1, 2, 1, 1]
    dt2 = np.array([[[0.5], [0.25]]])  # [1, 2, 1]
    A2 = np.array([-2.0])
    B2 = np.array([[[[4.0]], [[5.0]]]])
    C2 = np.array([[[[6.0]], [[7.0]]]])
    s0 = np.array([[[[1.5]]]])
    y_ex, s_ex = mamba2_ssd_reference_f64(x2, dt2, A2, B2, C2, initial_states=s0, return_final_states=True)
    s_t0 = np.exp(0.5 * -2.0) * 1.5 + 0.5 * 2.0 * 4.0
    s_t1 = np.exp(0.25 * -2.0) * s_t0 + 0.25 * 3.0 * 5.0
    np.testing.assert_allclose(y_ex[0, 0, 0, 0], s_t0 * 6.0, rtol=1e-14)
    np.testing.assert_allclose(y_ex[0, 1, 0, 0], s_t1 * 7.0, rtol=1e-14)
    np.testing.assert_allclose(s_ex[0, 0, 0, 0], s_t1, rtol=1e-14)


def test_ssm_cpu_validation_errors(monkeypatch):
    """Verify AOT spec builders, reference oracle, and CPU-side tensor checks reject invalid arguments cleanly."""
    import sleek.ssm._fwd as _fwd_mod
    with pytest.raises(ValueError, match="chunk_size"):
        ssd_aot_spec("chunk_cumsum", "sm_120a", chunk_size=16)
    with pytest.raises(ValueError, match="headdim"):
        ssd_aot_spec("chunk_state", "sm_120a", chunk_size=64, headdim=48, dstate=64)
    with pytest.raises(ValueError, match="dstate"):
        ssd_aot_spec("chunk_cb", "sm_120a", chunk_size=64, dstate=96)
    with pytest.raises(TypeError, match="dt_dtype"):
        ssd_aot_spec("chunk_cumsum", "sm_120a", dt_dtype="int32")
    with pytest.raises(TypeError, match="d_dtype"):
        ssd_aot_spec("chunk_scan_output", "sm_120a", d_dtype="int32")
    with pytest.raises(ValueError, match="target"):
        ssd_aot_spec("state_passing", "   ")

    # L10: reject bool and float dimensions cleanly
    for bad_q in (True, False, 64.0, 32.5):
        with pytest.raises(TypeError, match="chunk_size"):
            ssd_aot_spec("chunk_cumsum", "sm_120a", chunk_size=bad_q)  # type: ignore[arg-type]
    for bad_p in (True, False, 64.0, 32.5):
        with pytest.raises(TypeError, match="headdim"):
            ssd_aot_spec("chunk_state", "sm_120a", chunk_size=64, headdim=bad_p, dstate=64)  # type: ignore[arg-type]
    for bad_n in (True, False, 64.0, 16.5):
        with pytest.raises(TypeError, match="dstate"):
            ssd_aot_spec("chunk_cb", "sm_120a", chunk_size=64, dstate=bad_n)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="dstate"):
            ssd_aot_spec("step", "sm_120a", headdim=64, dstate=bad_n)  # type: ignore[arg-type]
    for bad_args in (
        (True, 64, 4, 2, 32, 16),
        (1.0, 64, 4, 2, 32, 16),
        (1, False, 4, 2, 32, 16),
        (1, 64.0, 4, 2, 32, 16),
        (1, 64, True, 2, 32, 16),
        (1, 64, 4, 2.0, 32, 16),
    ):
        with pytest.raises(TypeError, match="must be an integer"):
            SSDWorkspace.allocate(*bad_args)  # type: ignore[arg-type]

    # Reference oracle validation + M5 FP32 dt_limit overflow rejection
    x_np = np.ones((1, 4, 3, 8))
    dt_np = np.ones((1, 4, 3))
    A_np = -np.ones((3,))
    B_np = np.ones((1, 4, 2, 4))  # 3 % 2 != 0
    C_np = np.ones((1, 4, 2, 4))
    with pytest.raises(ValueError, match="H % G"):
        mamba2_ssd_reference_f64(x_np, dt_np, A_np, B_np, C_np)
    for bad_lim in (
        (2.0, 1.0),
        (float("nan"), 1.0),
        (0.0, float("nan")),
        (float("inf"), float("inf")),
        (float("-inf"), float("-inf")),
        (1e39, 1e40),
        (-1e40, -1e39),
        (0.0, 1e39),
        (-1e39, 1.0),
    ):
        with pytest.raises(ValueError, match="dt_limit"):
            mamba2_ssd_reference_f64(
                x_np[:, :, :2], dt_np[:, :, :2], A_np[:2], B_np, C_np, dt_limit=bad_lim
            )

    # Host (CPU) sleek.Tensor must fail with TypeError("must live on CUDA")
    xh = sleek.zeros((1, 8, 4, 32), dtype=sleek.bfloat16, device="cpu")
    dth = sleek.zeros((1, 8, 4), dtype=sleek.float32, device="cpu")
    Ah = sleek.zeros((4,), dtype=sleek.float32, device="cpu")
    Bh = sleek.zeros((1, 8, 2, 16), dtype=sleek.bfloat16, device="cpu")
    Ch = sleek.zeros((1, 8, 2, 16), dtype=sleek.bfloat16, device="cpu")
    with pytest.raises(TypeError, match="CUDA"):
        mamba2_ssd_chunk_scan(xh, dth, Ah, Bh, Ch)
    with pytest.raises(TypeError, match="CUDA"):
        SSDWorkspace.allocate(1, 8, 4, 2, 32, 16, ref=xh)

    sh = sleek.zeros((1, 4, 32, 16), dtype=sleek.float32, device="cpu")
    with pytest.raises(TypeError, match="CUDA"):
        mamba2_ssd_step(xh[:, 0].contiguous(), dth[:, 0].contiguous(), Ah, Bh[:, 0].contiguous(), Ch[:, 0].contiguous(), sh)

    # T=0 / B=0 / H%G!=0 / mismatched shapes error paths (CPU-safe, no GPU required)
    with pytest.raises(ValueError, match="B, T, H, G must all be >= 1"):
        mamba2_ssd_chunk_scan(
            sleek.zeros((1, 0, 4, 32), dtype=sleek.bfloat16, device="cpu"),
            sleek.zeros((1, 0, 4), dtype=sleek.float32, device="cpu"),
            Ah,
            sleek.zeros((1, 0, 2, 16), dtype=sleek.bfloat16, device="cpu"),
            sleek.zeros((1, 0, 2, 16), dtype=sleek.bfloat16, device="cpu"),
        )
    with pytest.raises(ValueError, match="B, T, H, G must all be >= 1"):
        mamba2_ssd_chunk_scan(
            sleek.zeros((0, 8, 4, 32), dtype=sleek.bfloat16, device="cpu"),
            sleek.zeros((0, 8, 4), dtype=sleek.float32, device="cpu"),
            Ah,
            sleek.zeros((0, 8, 2, 16), dtype=sleek.bfloat16, device="cpu"),
            sleek.zeros((0, 8, 2, 16), dtype=sleek.bfloat16, device="cpu"),
        )
    with pytest.raises(ValueError, match="divisible by ngroups"):
        mamba2_ssd_chunk_scan(
            sleek.zeros((1, 8, 3, 32), dtype=sleek.bfloat16, device="cpu"),
            sleek.zeros((1, 8, 3), dtype=sleek.float32, device="cpu"),
            sleek.zeros((3,), dtype=sleek.float32, device="cpu"),
            Bh,
            Ch,
        )
    with pytest.raises(ValueError, match="dt must have shape"):
        mamba2_ssd_chunk_scan(xh, sleek.zeros((1, 7, 4), dtype=sleek.float32, device="cpu"), Ah, Bh, Ch)
    with pytest.raises(ValueError, match="A must have shape"):
        mamba2_ssd_chunk_scan(xh, dth, sleek.zeros((3,), dtype=sleek.float32, device="cpu"), Bh, Ch)
    with pytest.raises(ValueError, match="B_ssm/C_ssm shape mismatch"):
        mamba2_ssd_chunk_scan(xh, dth, Ah, Bh, sleek.zeros((1, 8, 2, 32), dtype=sleek.bfloat16, device="cpu"))
    with pytest.raises(ValueError, match="B, T, H, G must all be >= 1"):
        mamba2_ssd_step(
            sleek.zeros((0, 4, 32), dtype=sleek.bfloat16, device="cpu"),
            sleek.zeros((0, 4), dtype=sleek.float32, device="cpu"),
            Ah,
            sleek.zeros((0, 2, 16), dtype=sleek.bfloat16, device="cpu"),
            sleek.zeros((0, 2, 16), dtype=sleek.bfloat16, device="cpu"),
            sleek.zeros((0, 4, 32, 16), dtype=sleek.float32, device="cpu"),
        )
    with pytest.raises(ValueError, match="state must have shape"):
        mamba2_ssd_step(
            xh[:, 0].contiguous(),
            dth[:, 0].contiguous(),
            Ah,
            Bh[:, 0].contiguous(),
            Ch[:, 0].contiguous(),
            sleek.zeros((1, 4, 32, 32), dtype=sleek.float32, device="cpu"),
        )

    # H4 & L10: Same-CUDA-device validation + gridDim.x <= 2**31 - 1 guard (CPU-only via lightweight mock)
    class _MockCuda:
        def __init__(self, shape, dt, ptr, dev_idx=0):
            self.shape = tuple(shape)
            self.dtype = dt
            self.is_cuda = True
            self.device = SimpleNamespace(type="cuda", index=dev_idx)
            self._ptr = ptr
            self._es = 4 if dt == "float32" else 2

        def data_ptr(self):
            return self._ptr

        def numel(self):
            n = 1
            for d in self.shape:
                n *= d
            return n

        def element_size(self):
            return self._es

        def is_contiguous(self):
            return True

    # H2 & H1 & M6: strict _cuda_device_index, T <= 2**31 - 64 bound, 4B alignment on dt_eff/dA_cumsum
    for bad_obj in (
        SimpleNamespace(is_cuda=False, device=SimpleNamespace(type="mps", index=0)),
        SimpleNamespace(device=SimpleNamespace(type="xpu", index=0)),
        SimpleNamespace(is_cuda=True, device="cpu:0"),
        SimpleNamespace(is_cuda=True, device=SimpleNamespace(type="cpu", index=0)),
    ):
        with pytest.raises(TypeError, match="CUDA"):
            _fwd_mod._cuda_device_index(bad_obj)

    too_long_T = (1 << 31) - 63
    with pytest.raises(ValueError, match="seq_len"):
        SSDWorkspace.allocate(1, too_long_T, 4, 2, 32, 16, chunk_size=64)

    # M6: 2B-aligned dt_eff / dA_cumsum rejected in SSDWorkspace.validate
    with pytest.raises(ValueError, match="dt_eff.*4-byte aligned"):
        SSDWorkspace(
            batch_size=1,
            seq_len=32,
            nheads=4,
            ngroups=2,
            headdim=32,
            dstate=16,
            chunk_size=32,
            dt_eff=_MockCuda((1, 1, 4, 32), "float32", 0x10002, dev_idx=0),
            dA_cumsum=_MockCuda((1, 1, 4, 32), "float32", 0x20000, dev_idx=0),
            chunk_states=_MockCuda((1, 1, 4, 32, 16), "float32", 0x30000, dev_idx=0),
            cb=_MockCuda((1, 1, 2, 32, 32), "float32", 0x40000, dev_idx=0),
        )
    with pytest.raises(ValueError, match="dA_cumsum.*4-byte aligned"):
        SSDWorkspace(
            batch_size=1,
            seq_len=32,
            nheads=4,
            ngroups=2,
            headdim=32,
            dstate=16,
            chunk_size=32,
            dt_eff=_MockCuda((1, 1, 4, 32), "float32", 0x10000, dev_idx=0),
            dA_cumsum=_MockCuda((1, 1, 4, 32), "float32", 0x20002, dev_idx=0),
            chunk_states=_MockCuda((1, 1, 4, 32, 16), "float32", 0x30000, dev_idx=0),
            cb=_MockCuda((1, 1, 2, 32, 32), "float32", 0x40000, dev_idx=0),
        )

    # SSDWorkspace device mismatch
    with pytest.raises(ValueError, match="same device"):
        SSDWorkspace(
            batch_size=1,
            seq_len=32,
            nheads=4,
            ngroups=2,
            headdim=32,
            dstate=16,
            chunk_size=32,
            dt_eff=_MockCuda((1, 1, 4, 32), "float32", 0x10000, dev_idx=0),
            dA_cumsum=_MockCuda((1, 1, 4, 32), "float32", 0x20000, dev_idx=0),
            chunk_states=_MockCuda((1, 1, 4, 32, 16), "float32", 0x30000, dev_idx=0),
            cb=_MockCuda((1, 1, 2, 32, 32), "float32", 0x40000, dev_idx=1),
        )

    # H2: primary-context CUDA device refusal even when all tensors share cuda:1
    monkeypatch.setattr(_fwd_mod.cuda, "is_available", lambda: True)
    monkeypatch.setattr(_fwd_mod.cuda, "current_device", lambda: 0)
    with pytest.raises(ValueError, match="active primary CUDA device"):
        SSDWorkspace(
            batch_size=1,
            seq_len=32,
            nheads=4,
            ngroups=2,
            headdim=32,
            dstate=16,
            chunk_size=32,
            dt_eff=_MockCuda((1, 1, 4, 32), "float32", 0x700000, dev_idx=1),
            dA_cumsum=_MockCuda((1, 1, 4, 32), "float32", 0x800000, dev_idx=1),
            chunk_states=_MockCuda((1, 1, 4, 32, 16), "float32", 0x900000, dev_idx=1),
            cb=_MockCuda((1, 1, 2, 32, 32), "float32", 0xA00000, dev_idx=1),
        )
    with pytest.raises(ValueError, match="active primary CUDA device"):
        SSDWorkspace.allocate(
            1, 32, 4, 2, 32, 16, chunk_size=32, ref=_MockCuda((1, 32, 4, 32), "bfloat16", 0x100000, dev_idx=1)
        )
    with pytest.raises(ValueError, match="active primary CUDA device"):
        mamba2_ssd_chunk_scan(
            _MockCuda((1, 32, 4, 32), "bfloat16", 0x100000, dev_idx=1),
            _MockCuda((1, 32, 4), "float32", 0x200000, dev_idx=1),
            _MockCuda((4,), "float32", 0x300000, dev_idx=1),
            _MockCuda((1, 32, 2, 16), "bfloat16", 0x400000, dev_idx=1),
            _MockCuda((1, 32, 2, 16), "bfloat16", 0x500000, dev_idx=1),
            chunk_size=32,
        )
    with pytest.raises(ValueError, match="active primary CUDA device"):
        mamba2_ssd_step(
            _MockCuda((1, 4, 32), "bfloat16", 0x10000, dev_idx=1),
            _MockCuda((1, 4), "float32", 0x20000, dev_idx=1),
            _MockCuda((4,), "float32", 0x30000, dev_idx=1),
            _MockCuda((1, 2, 16), "bfloat16", 0x40000, dev_idx=1),
            _MockCuda((1, 2, 16), "bfloat16", 0x50000, dev_idx=1),
            _MockCuda((1, 4, 32, 16), "float32", 0x60000, dev_idx=1),
        )

    # chunk_scan device mismatch (x on cuda:0 vs dt on cuda:1, vs out on cuda:1, and vs workspace on cuda:1)
    mx = _MockCuda((1, 32, 4, 32), "bfloat16", 0x100000, dev_idx=0)
    mdt = _MockCuda((1, 32, 4), "float32", 0x200000, dev_idx=0)
    mA = _MockCuda((4,), "float32", 0x300000, dev_idx=0)
    mB = _MockCuda((1, 32, 2, 16), "bfloat16", 0x400000, dev_idx=0)
    mC = _MockCuda((1, 32, 2, 16), "bfloat16", 0x500000, dev_idx=0)
    mout = _MockCuda((1, 32, 4, 32), "bfloat16", 0x600000, dev_idx=0)
    with pytest.raises(ValueError, match="same device"):
        mamba2_ssd_chunk_scan(mx, _MockCuda((1, 32, 4), "float32", 0x200000, dev_idx=1), mA, mB, mC, chunk_size=32)
    with pytest.raises(ValueError, match="same device"):
        mamba2_ssd_chunk_scan(
            mx, mdt, mA, mB, mC, chunk_size=32, out=_MockCuda((1, 32, 4, 32), "bfloat16", 0x600000, dev_idx=1)
        )
    monkeypatch.setattr(_fwd_mod.cuda, "is_available", lambda: False)
    mws_d1 = SSDWorkspace(
        batch_size=1,
        seq_len=32,
        nheads=4,
        ngroups=2,
        headdim=32,
        dstate=16,
        chunk_size=32,
        dt_eff=_MockCuda((1, 1, 4, 32), "float32", 0x700000, dev_idx=1),
        dA_cumsum=_MockCuda((1, 1, 4, 32), "float32", 0x800000, dev_idx=1),
        chunk_states=_MockCuda((1, 1, 4, 32, 16), "float32", 0x900000, dev_idx=1),
        cb=_MockCuda((1, 1, 2, 32, 32), "float32", 0xA00000, dev_idx=1),
    )
    with pytest.raises(ValueError, match="same device"):
        mamba2_ssd_chunk_scan(mx, mdt, mA, mB, mC, chunk_size=32, out=mout, workspace=mws_d1)

    # step device mismatch
    with pytest.raises(ValueError, match="same device"):
        mamba2_ssd_step(
            _MockCuda((1, 4, 32), "bfloat16", 0x10000, dev_idx=0),
            _MockCuda((1, 4), "float32", 0x20000, dev_idx=0),
            _MockCuda((4,), "float32", 0x30000, dev_idx=0),
            _MockCuda((1, 2, 16), "bfloat16", 0x40000, dev_idx=0),
            _MockCuda((1, 2, 16), "bfloat16", 0x50000, dev_idx=0),
            _MockCuda((1, 4, 32, 16), "float32", 0x60000, dev_idx=1),
        )

    # gridDim.x > 2**31 - 1 guard
    huge_B = 1 << 30
    with pytest.raises(ValueError, match="gridDim.x"):
        mamba2_ssd_chunk_scan(
            _MockCuda((huge_B, 64, 4, 64), "bfloat16", 0x10000),
            _MockCuda((huge_B, 64, 4), "float32", 0x20000),
            _MockCuda((4,), "float32", 0x30000),
            _MockCuda((huge_B, 64, 2, 64), "bfloat16", 0x40000),
            _MockCuda((huge_B, 64, 2, 64), "bfloat16", 0x50000),
            chunk_size=64,
        )
    with pytest.raises(ValueError, match="gridDim.x"):
        mamba2_ssd_step(
            _MockCuda((huge_B, 4, 64), "bfloat16", 0x10000),
            _MockCuda((huge_B, 4), "float32", 0x20000),
            _MockCuda((4,), "float32", 0x30000),
            _MockCuda((huge_B, 2, 64), "bfloat16", 0x40000),
            _MockCuda((huge_B, 2, 64), "bfloat16", 0x50000),
            _MockCuda((huge_B, 4, 64, 64), "float32", 0x60000),
        )


# ---------------------------------------------------------------------------
# 2. Live GPU Parity vs Float64 Oracle (All Shapes, GQA, Non-Multiple T, Options)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize(
    "B,T,H,G,P,N,Q",
    [
        (2, 1, 4, 1, 32, 16, 32),
        (2, 17, 4, 2, 32, 32, 32),
        (2, 63, 4, 4, 64, 64, 64),
        (2, 64, 6, 2, 64, 16, 64),
        (2, 197, 8, 2, 64, 128, 64),
        (1, 131, 4, 1, 128, 32, 32),
        (1, 145, 4, 4, 128, 64, 64),
        (1, 193, 4, 2, 128, 128, 64),
    ],
)
def test_ssm_chunk_scan_float64_parity_matrix(B, T, H, G, P, N, Q):
    """Verify mamba2_ssd_chunk_scan matches unchunked float64 oracle across (P, N, Q, G, non-multiple T)."""
    rng = np.random.default_rng(9910 + B + T + H + G + P + N + Q)
    x_np, dt_np, A_np, B_np, C_np, D_np, z_np, bias_np, init_np = _make_ssd_inputs_np(
        rng,
        B,
        T,
        H,
        G,
        P,
        N,
        dt_dtype="float32",
        with_D=True,
        with_z=True,
        with_dt_bias=True,
        dt_softplus=True,
        with_init=True,
    )

    ref_out, ref_fin = mamba2_ssd_reference_f64(
        x_np,
        dt_np,
        A_np,
        B_np,
        C_np,
        D=D_np,
        z=z_np,
        dt_bias=bias_np,
        dt_softplus=True,
        initial_states=init_np,
        return_final_states=True,
    )

    out_g, fin_g = mamba2_ssd_chunk_scan(
        to_bf16_cuda(x_np),
        _to_cuda_opt(dt_np, "float32"),
        _to_cuda_opt(A_np, "float32"),
        to_bf16_cuda(B_np),
        to_bf16_cuda(C_np),
        chunk_size=Q,
        D=_to_cuda_opt(D_np, "float32"),
        z=to_bf16_cuda(z_np),
        dt_bias=_to_cuda_opt(bias_np, "float32"),
        dt_softplus=True,
        initial_states=_to_cuda_opt(init_np, "float32"),
        return_final_states=True,
    )
    sleek.cuda.synchronize()

    got_out = bf16_cuda_to_f32(out_g)
    got_fin = fin_g.cpu().numpy()
    assert np.all(np.isfinite(got_out)) and np.all(np.isfinite(got_fin))

    rel_out = _rel_l2(got_out, ref_out)
    rel_fin = _rel_l2(got_fin, ref_fin)
    assert rel_out < 0.015, f"out rel_l2={rel_out:.5f} for {(B, T, H, G, P, N, Q)}"
    assert rel_fin < 0.015, f"final_states rel_l2={rel_fin:.5f} for {(B, T, H, G, P, N, Q)}"


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_ssm_chunk_scan_dtypes_softplus_large_dt_limit_and_poisoned_workspace():
    """Verify BF16 dt/D/dt_bias, large dt>25 softplus stability, dt_limit, and NaN-poisoned workspace."""
    rng = np.random.default_rng(9925)
    B, T, H, G, P, N, Q = 2, 137, 8, 2, 64, 64, 64
    x_np, dt_np, A_np, B_np, C_np, D_np, z_np, bias_np, init_np = _make_ssd_inputs_np(
        rng,
        B,
        T,
        H,
        G,
        P,
        N,
        dt_dtype="bfloat16",
        with_D=True,
        d_dtype="bfloat16",
        with_z=True,
        with_dt_bias=True,
        dt_bias_dtype="bfloat16",
        dt_softplus=True,
        with_init=True,
        large_dt=True,
    )
    # Include extreme positive/negative z values to verify overflow-free SiLU
    z_np[0, 0, 0, :8] = bf16_round_f32(np.array([-60.0, -30.0, -10.0, 0.0, 10.0, 30.0, 60.0, 100.0], dtype=np.float32))
    dt_limit = (0.01, 0.75)

    ref_out, ref_fin = mamba2_ssd_reference_f64(
        x_np,
        dt_np,
        A_np,
        B_np,
        C_np,
        D=D_np,
        z=z_np,
        dt_bias=bias_np,
        dt_softplus=True,
        dt_limit=dt_limit,
        initial_states=init_np,
        return_final_states=True,
    )

    # Poison EVERY buffer in SSDWorkspace with NaN before launch to prove upper-right CB skip is NaN-safe!
    ws = SSDWorkspace.allocate(B, T, H, G, P, N, chunk_size=Q)
    assert ws.nbytes > 0 and "SSDWorkspace" in repr(ws)
    for buf in (ws.dt_eff, ws.dA_cumsum, ws.chunk_states, ws.cb):
        nan_np = np.full(buf.shape, np.nan, dtype=np.float32)
        buf.copy_(sleek.from_numpy(nan_np))

    out_g, fin_g = mamba2_ssd_chunk_scan(
        to_bf16_cuda(x_np),
        to_bf16_cuda(dt_np),
        _to_cuda_opt(A_np, "float32"),
        to_bf16_cuda(B_np),
        to_bf16_cuda(C_np),
        chunk_size=Q,
        D=to_bf16_cuda(D_np),
        z=to_bf16_cuda(z_np),
        dt_bias=to_bf16_cuda(bias_np),
        dt_softplus=True,
        dt_limit=dt_limit,
        initial_states=_to_cuda_opt(init_np, "float32"),
        return_final_states=True,
        workspace=ws,
    )
    sleek.cuda.synchronize()

    got_out = bf16_cuda_to_f32(out_g)
    got_fin = fin_g.cpu().numpy()
    assert np.all(np.isfinite(got_out)) and np.all(np.isfinite(got_fin))
    assert _rel_l2(got_out, ref_out) < 0.015
    assert _rel_l2(got_fin, ref_fin) < 0.015

    # Also test large dt > 25 with NO upper dt_limit (unclamped softplus(28.5) == 28.5, no exp overflow!)
    ref_out2, ref_fin2 = mamba2_ssd_reference_f64(
        x_np, dt_np, A_np, B_np, C_np, dt_bias=bias_np, dt_softplus=True, return_final_states=True
    )
    out_g2, fin_g2 = mamba2_ssd_chunk_scan(
        to_bf16_cuda(x_np),
        to_bf16_cuda(dt_np),
        _to_cuda_opt(A_np, "float32"),
        to_bf16_cuda(B_np),
        to_bf16_cuda(C_np),
        chunk_size=Q,
        dt_bias=to_bf16_cuda(bias_np),
        dt_softplus=True,
        return_final_states=True,
        workspace=ws,
    )
    sleek.cuda.synchronize()
    assert np.all(np.isfinite(bf16_cuda_to_f32(out_g2))) and np.all(np.isfinite(fin_g2.cpu().numpy()))
    assert _rel_l2(bf16_cuda_to_f32(out_g2), ref_out2) < 0.015
    assert _rel_l2(fin_g2.cpu().numpy(), ref_fin2) < 0.015


# ---------------------------------------------------------------------------
# 3. Exact Equivalence: mamba2_ssd_chunk_scan == Sequential mamba2_ssd_step x T
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize(
    "P,N,Q",
    [
        (32, 16, 32),
        (64, 32, 32),
        (64, 64, 64),
        (64, 128, 64),
        (128, 64, 64),
        (128, 128, 64),
    ],
)
def test_ssm_chunk_scan_equals_sequential_step_and_float64(P, N, Q):
    """Running mamba2_ssd_step T times sequentially must match both mamba2_ssd_chunk_scan AND float64."""
    rng = np.random.default_rng(9940 + P + N + Q)
    B, T, H, G = 2, Q + 19, 8, 2  # Deliberately non-multiple of chunk_size!
    x_np, dt_np, A_np, B_np, C_np, D_np, z_np, bias_np, init_np = _make_ssd_inputs_np(
        rng,
        B,
        T,
        H,
        G,
        P,
        N,
        dt_dtype="float32",
        with_D=True,
        with_z=True,
        with_dt_bias=True,
        dt_softplus=True,
        with_init=True,
    )
    dt_limit = (0.005, 1.0)

    ref_out, ref_fin = mamba2_ssd_reference_f64(
        x_np,
        dt_np,
        A_np,
        B_np,
        C_np,
        D=D_np,
        z=z_np,
        dt_bias=bias_np,
        dt_softplus=True,
        dt_limit=dt_limit,
        initial_states=init_np,
        return_final_states=True,
    )

    x_g = to_bf16_cuda(x_np)
    dt_g = _to_cuda_opt(dt_np, "float32")
    A_g = _to_cuda_opt(A_np, "float32")
    B_g = to_bf16_cuda(B_np)
    C_g = to_bf16_cuda(C_np)
    D_g = _to_cuda_opt(D_np, "float32")
    z_g = to_bf16_cuda(z_np)
    bias_g = _to_cuda_opt(bias_np, "float32")
    init_g = _to_cuda_opt(init_np, "float32")

    scan_out_g, scan_fin_g = mamba2_ssd_chunk_scan(
        x_g,
        dt_g,
        A_g,
        B_g,
        C_g,
        chunk_size=Q,
        D=D_g,
        z=z_g,
        dt_bias=bias_g,
        dt_softplus=True,
        dt_limit=dt_limit,
        initial_states=init_g,
        return_final_states=True,
    )

    # Sequential single-token recurrent decode across all T tokens
    state_g = _to_cuda_opt(init_np, "float32")
    step_out_list = []
    out_buf = sleek.empty((B, H, P), dtype=sleek.bfloat16, device="cuda")
    for t in range(T):
        mamba2_ssd_step(
            to_bf16_cuda(x_np[:, t]),
            _to_cuda_opt(dt_np[:, t], "float32"),
            A_g,
            to_bf16_cuda(B_np[:, t]),
            to_bf16_cuda(C_np[:, t]),
            state_g,
            D=D_g,
            z=to_bf16_cuda(z_np[:, t]),
            dt_bias=bias_g,
            dt_softplus=True,
            dt_limit=dt_limit,
            out=out_buf,
        )
        sleek.cuda.synchronize()
        step_out_list.append(bf16_cuda_to_f32(out_buf).copy())

    step_out = np.stack(step_out_list, axis=1)
    step_fin = state_g.cpu().numpy()
    scan_out = bf16_cuda_to_f32(scan_out_g)
    scan_fin = scan_fin_g.cpu().numpy()

    assert _rel_l2(step_out, ref_out) < 0.005, f"step vs f64 out rel_l2={_rel_l2(step_out, ref_out)}"
    assert _rel_l2(step_fin, ref_fin) < 0.002, f"step vs f64 fin rel_l2={_rel_l2(step_fin, ref_fin)}"
    assert _rel_l2(scan_out, ref_out) < 0.015, f"scan vs f64 out rel_l2={_rel_l2(scan_out, ref_out)}"
    assert _rel_l2(scan_fin, ref_fin) < 0.015, f"scan vs f64 fin rel_l2={_rel_l2(scan_fin, ref_fin)}"
    assert _rel_l2(scan_out, step_out) < 0.015, f"scan vs step out rel_l2={_rel_l2(scan_out, step_out)}"
    assert _rel_l2(scan_fin, step_fin) < 0.015, f"scan vs step fin rel_l2={_rel_l2(scan_fin, step_fin)}"


# ---------------------------------------------------------------------------
# 4. 0-Bit Determinism & Zero-Alloc CUDAGraph Capture / Replay
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_ssm_determinism_and_zero_alloc_cudagraph():
    """Verify 0-bit determinism, CaptureError guards, and 0 B replay allocs in CUDAGraph for scan + step."""
    rng = np.random.default_rng(9977)
    B, T, H, G, P, N, Q = 2, 135, 8, 2, 64, 64, 64
    x_np, dt_np, A_np, B_np, C_np, D_np, z_np, bias_np, init_np = _make_ssd_inputs_np(
        rng, B, T, H, G, P, N, with_D=True, with_z=True, with_dt_bias=True, dt_softplus=True, with_init=True
    )

    x_g = to_bf16_cuda(x_np)
    dt_g = _to_cuda_opt(dt_np, "float32")
    A_g = _to_cuda_opt(A_np, "float32")
    B_g = to_bf16_cuda(B_np)
    C_g = to_bf16_cuda(C_np)
    D_g = _to_cuda_opt(D_np, "float32")
    z_g = to_bf16_cuda(z_np)
    bias_g = _to_cuda_opt(bias_np, "float32")
    init_g = _to_cuda_opt(init_np, "float32")

    ws = SSDWorkspace.allocate(B, T, H, G, P, N, chunk_size=Q, ref=x_g)
    out1 = sleek.empty((B, T, H, P), dtype=sleek.bfloat16, device="cuda")
    out2 = sleek.empty((B, T, H, P), dtype=sleek.bfloat16, device="cuda")
    fin1 = sleek.empty((B, H, P, N), dtype=sleek.float32, device="cuda")
    fin2 = sleek.empty((B, H, P, N), dtype=sleek.float32, device="cuda")

    # 1. 0-bit determinism for chunk_scan
    mamba2_ssd_chunk_scan(
        x_g, dt_g, A_g, B_g, C_g, chunk_size=Q, D=D_g, z=z_g, dt_bias=bias_g, dt_softplus=True,
        initial_states=init_g, return_final_states=True, out=out1, final_states_out=fin1, workspace=ws,
    )
    mamba2_ssd_chunk_scan(
        x_g, dt_g, A_g, B_g, C_g, chunk_size=Q, D=D_g, z=z_g, dt_bias=bias_g, dt_softplus=True,
        initial_states=init_g, return_final_states=True, out=out2, final_states_out=fin2, workspace=ws,
    )
    sleek.cuda.synchronize()
    out_eager_u16 = out1.view(sleek.uint16).cpu().numpy()
    fin_eager_u32 = fin1.view(sleek.uint32).cpu().numpy()
    assert np.array_equal(out_eager_u16, out2.view(sleek.uint16).cpu().numpy())
    assert np.array_equal(fin_eager_u32, fin2.view(sleek.uint32).cpu().numpy())

    # 2. CaptureError when workspace, out, final_states_out, or SSDWorkspace.allocate is invoked during capture
    s_cap = sleek.cuda.Stream()
    g_bad = sleek.cuda.CUDAGraph()
    with pytest.raises(sleek.CaptureError, match="workspace"):
        with sleek.cuda.graph(g_bad, stream=s_cap):
            mamba2_ssd_chunk_scan(
                x_g, dt_g, A_g, B_g, C_g, chunk_size=Q, D=D_g, z=z_g, dt_bias=bias_g, dt_softplus=True,
                initial_states=init_g, return_final_states=True, out=out2, final_states_out=fin2, stream=s_cap,
            )

    g_bad_out = sleek.cuda.CUDAGraph()
    with pytest.raises(sleek.CaptureError, match="out"):
        with sleek.cuda.graph(g_bad_out, stream=s_cap):
            mamba2_ssd_chunk_scan(
                x_g, dt_g, A_g, B_g, C_g, chunk_size=Q, D=D_g, z=z_g, dt_bias=bias_g, dt_softplus=True,
                initial_states=init_g, return_final_states=True, out=None, final_states_out=fin2,
                workspace=ws, stream=s_cap,
            )

    g_bad_fin = sleek.cuda.CUDAGraph()
    with pytest.raises(sleek.CaptureError, match="final_states_out"):
        with sleek.cuda.graph(g_bad_fin, stream=s_cap):
            mamba2_ssd_chunk_scan(
                x_g, dt_g, A_g, B_g, C_g, chunk_size=Q, D=D_g, z=z_g, dt_bias=bias_g, dt_softplus=True,
                initial_states=init_g, return_final_states=True, out=out2, final_states_out=None,
                workspace=ws, stream=s_cap,
            )

    g_bad_ws_alloc = sleek.cuda.CUDAGraph()
    with pytest.raises(sleek.CaptureError, match="SSDWorkspace.allocate"):
        with sleek.cuda.graph(g_bad_ws_alloc, stream=s_cap):
            SSDWorkspace.allocate(B, T, H, G, P, N, chunk_size=Q, ref=x_g)

    g_bad_ws_alloc_foreign = sleek.cuda.CUDAGraph()
    with pytest.raises(sleek.CaptureError, match="SSDWorkspace.allocate"):
        with sleek.cuda.graph(g_bad_ws_alloc_foreign, stream=s_cap):
            SSDWorkspace.allocate(
                B, T, H, G, P, N, chunk_size=Q, ref=SimpleNamespace(is_cuda=True)
            )

    # 3. Zero-alloc CUDAGraph capture & replay for chunk_scan (5 kernel nodes, 0 B replay allocs, 0-bit parity)
    out_g_cap = sleek.empty((B, T, H, P), dtype=sleek.bfloat16, device="cuda")
    fin_g_cap = sleek.empty((B, H, P, N), dtype=sleek.float32, device="cuda")
    g_scan = sleek.cuda.CUDAGraph()
    alloc_before_cap = int(sleek.cuda.memory_allocated())
    with sleek.cuda.graph(g_scan, stream=s_cap):
        mamba2_ssd_chunk_scan(
            x_g, dt_g, A_g, B_g, C_g, chunk_size=Q, D=D_g, z=z_g, dt_bias=bias_g, dt_softplus=True,
            initial_states=init_g, return_final_states=True, out=out_g_cap, final_states_out=fin_g_cap,
            workspace=ws, stream=s_cap,
        )
    assert g_scan.nodes == 5
    assert int(sleek.cuda.memory_allocated()) == alloc_before_cap

    alloc_before_replay = int(sleek.cuda.memory_allocated())
    g_scan.replay()
    s_cap.synchronize()
    assert int(sleek.cuda.memory_allocated()) == alloc_before_replay
    assert np.array_equal(out_g_cap.view(sleek.uint16).cpu().numpy(), out_eager_u16)
    assert np.array_equal(fin_g_cap.view(sleek.uint32).cpu().numpy(), fin_eager_u32)

    # 4. 0-bit determinism & Zero-alloc CUDAGraph capture & replay for mamba2_ssd_step
    xs_g = to_bf16_cuda(x_np[:, 0])
    dts_g = _to_cuda_opt(dt_np[:, 0], "float32")
    Bs_g = to_bf16_cuda(B_np[:, 0])
    Cs_g = to_bf16_cuda(C_np[:, 0])
    zs_g = to_bf16_cuda(z_np[:, 0])
    st1 = _to_cuda_opt(init_np, "float32")
    st2 = _to_cuda_opt(init_np, "float32")
    os1 = sleek.empty((B, H, P), dtype=sleek.bfloat16, device="cuda")
    os2 = sleek.empty((B, H, P), dtype=sleek.bfloat16, device="cuda")

    mamba2_ssd_step(
        xs_g, dts_g, A_g, Bs_g, Cs_g, st1, D=D_g, z=zs_g, dt_bias=bias_g, dt_softplus=True, out=os1
    )
    mamba2_ssd_step(
        xs_g, dts_g, A_g, Bs_g, Cs_g, st2, D=D_g, z=zs_g, dt_bias=bias_g, dt_softplus=True, out=os2
    )
    sleek.cuda.synchronize()
    step_o_u16 = os1.view(sleek.uint16).cpu().numpy()
    step_s_u32 = st1.view(sleek.uint32).cpu().numpy()
    assert np.array_equal(step_o_u16, os2.view(sleek.uint16).cpu().numpy())
    assert np.array_equal(step_s_u32, st2.view(sleek.uint32).cpu().numpy())

    # CaptureError when out is omitted in step
    g_bad_step = sleek.cuda.CUDAGraph()
    with pytest.raises(sleek.CaptureError, match="out"):
        with sleek.cuda.graph(g_bad_step, stream=s_cap):
            mamba2_ssd_step(
                xs_g, dts_g, A_g, Bs_g, Cs_g, st2, D=D_g, z=zs_g, dt_bias=bias_g, dt_softplus=True, stream=s_cap
            )

    st_cap = _to_cuda_opt(init_np, "float32")
    os_cap = sleek.empty((B, H, P), dtype=sleek.bfloat16, device="cuda")
    g_step = sleek.cuda.CUDAGraph()
    alloc_before_step_cap = int(sleek.cuda.memory_allocated())
    with sleek.cuda.graph(g_step, stream=s_cap):
        mamba2_ssd_step(
            xs_g, dts_g, A_g, Bs_g, Cs_g, st_cap, D=D_g, z=zs_g, dt_bias=bias_g, dt_softplus=True,
            out=os_cap, stream=s_cap,
        )
    assert g_step.nodes == 1
    assert int(sleek.cuda.memory_allocated()) == alloc_before_step_cap

    # Reset st_cap to initial_states and replay
    st_cap.copy_(init_g)
    sleek.cuda.synchronize()
    alloc_before_step_rep = int(sleek.cuda.memory_allocated())
    g_step.replay()
    s_cap.synchronize()
    assert int(sleek.cuda.memory_allocated()) == alloc_before_step_rep
    assert np.array_equal(os_cap.view(sleek.uint16).cpu().numpy(), step_o_u16)
    assert np.array_equal(st_cap.view(sleek.uint32).cpu().numpy(), step_s_u32)


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_ssm_gpu_workspace_and_tensor_validation():
    """Verify workspace shape/chunk/dtype mismatch and non-contiguous tensor refusal on GPU."""
    B, T, H, G, P, N, Q = 1, 64, 4, 2, 32, 16, 64
    x = sleek.zeros((B, T, H, P), dtype=sleek.bfloat16, device="cuda")
    dt = sleek.zeros((B, T, H), dtype=sleek.float32, device="cuda")
    A = sleek.full((H,), -0.5, dtype=sleek.float32, device="cuda")
    B_ssm = sleek.zeros((B, T, G, N), dtype=sleek.bfloat16, device="cuda")
    C_ssm = sleek.zeros((B, T, G, N), dtype=sleek.bfloat16, device="cuda")

    ws_wrong_q = SSDWorkspace.allocate(B, T, H, G, P, N, chunk_size=32)
    with pytest.raises(ValueError, match="workspace.dt_eff"):
        mamba2_ssd_chunk_scan(x, dt, A, B_ssm, C_ssm, chunk_size=Q, workspace=ws_wrong_q)

    ws_wrong_n = SSDWorkspace.allocate(B, T, H, G, P, 32, chunk_size=Q)
    with pytest.raises(ValueError, match="workspace.chunk_states"):
        mamba2_ssd_chunk_scan(x, dt, A, B_ssm, C_ssm, chunk_size=Q, workspace=ws_wrong_n)

    with pytest.raises(TypeError, match="SSDWorkspace"):
        mamba2_ssd_chunk_scan(x, dt, A, B_ssm, C_ssm, chunk_size=Q, workspace="not-a-ws")  # type: ignore[arg-type]

    # Non-contiguous tensor rejected
    x_nc = x.transpose(1, 2)
    with pytest.raises(ValueError, match="contiguous"):
        mamba2_ssd_chunk_scan(
            x_nc,
            sleek.zeros((B, H, T), dtype=sleek.float32, device="cuda"),
            sleek.full((T,), -0.5, dtype=sleek.float32, device="cuda"),
            sleek.zeros((B, H, G, N), dtype=sleek.bfloat16, device="cuda"),
            sleek.zeros((B, H, G, N), dtype=sleek.bfloat16, device="cuda"),
            chunk_size=32,
        )

    # M5: FP32 dt_limit overflow rejected on GPU entry points too
    with pytest.raises(ValueError, match="dt_limit"):
        mamba2_ssd_chunk_scan(x, dt, A, B_ssm, C_ssm, chunk_size=Q, dt_limit=(1e39, 1e40))
    state0 = sleek.zeros((B, H, P, N), dtype=sleek.float32, device="cuda")
    with pytest.raises(ValueError, match="dt_limit"):
        mamba2_ssd_step(
            x[:, 0].contiguous(),
            dt[:, 0].contiguous(),
            A,
            B_ssm[:, 0].contiguous(),
            C_ssm[:, 0].contiguous(),
            state0,
            dt_limit=(1e39, 1e40),
        )


# ---------------------------------------------------------------------------
# 4b. Audit Regression Suite (C1, H2, H3, M5, M6, M8, L9)
# ---------------------------------------------------------------------------


def _make_2b_aligned_bf16(arr_f32: np.ndarray):
    """Allocate a contiguous CUDA BF16 view whose data_ptr() % 4 == 2."""
    flat = np.ascontiguousarray(arr_f32, dtype=np.float32).ravel()
    padded = np.empty((flat.size + 1,), dtype=np.float32)
    padded[0] = 0.0
    padded[1:] = flat
    buf = to_bf16_cuda(padded)
    view = buf[1:].view(arr_f32.shape)
    assert view.is_contiguous()
    assert int(view.data_ptr()) % 4 == 2
    return view


def _make_readonly_view(t):
    v = t.view(t.shape)
    v._ro = True
    assert v.is_readonly
    return v


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("dt_dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize(
    "dt_softplus,dt_limit",
    [
        (True, (0.0, float("inf"))),
        (False, (0.01, 1.0)),
        (True, (0.01, 1.0)),
    ],
)
def test_ssm_nan_propagation_softplus_and_dt_limit(dt_dtype, dt_softplus, dt_limit):
    """H2 & H3: NaN in dt must propagate honestly through softplus and dt_limit in both chunk_scan and step."""
    rng = np.random.default_rng(9981 + int(dt_softplus) + (1 if dt_dtype == "bfloat16" else 0))
    B, T, H, G, P, N, Q = 2, 70, 4, 2, 32, 16, 64
    x_np, dt_np, A_np, B_np, C_np, D_np, z_np, bias_np, init_np = _make_ssd_inputs_np(
        rng,
        B,
        T,
        H,
        G,
        P,
        N,
        dt_dtype=dt_dtype,
        with_D=True,
        with_z=True,
        with_dt_bias=True,
        dt_softplus=dt_softplus,
        with_init=True,
    )
    # Inject NaN in batch=0, head=1 at t=5 (chunk 0); batch=1 and other heads remain finite
    t_nan, h_nan = 5, 1
    dt_np[0, t_nan, h_nan] = np.nan

    ref_out, ref_fin = mamba2_ssd_reference_f64(
        x_np,
        dt_np,
        A_np,
        B_np,
        C_np,
        D=D_np,
        z=z_np,
        dt_bias=bias_np,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        initial_states=init_np,
        return_final_states=True,
    )

    out_g, fin_g = mamba2_ssd_chunk_scan(
        to_bf16_cuda(x_np),
        _to_cuda_opt(dt_np, dt_dtype),
        _to_cuda_opt(A_np, "float32"),
        to_bf16_cuda(B_np),
        to_bf16_cuda(C_np),
        chunk_size=Q,
        D=_to_cuda_opt(D_np, "float32"),
        z=to_bf16_cuda(z_np),
        dt_bias=_to_cuda_opt(bias_np, "float32"),
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        initial_states=_to_cuda_opt(init_np, "float32"),
        return_final_states=True,
    )
    sleek.cuda.synchronize()
    got_out = bf16_cuda_to_f32(out_g)
    got_fin = fin_g.cpu().numpy()

    # Poisoned lane (b=0, h=1) must propagate NaN at and after t_nan and into final_states
    assert np.all(np.isnan(got_out[0, t_nan:, h_nan, :]))
    assert np.all(np.isnan(got_fin[0, h_nan, :, :]))
    # Independent batch/head lanes must remain finite and match float64 oracle
    assert np.all(np.isfinite(got_out[1])) and np.all(np.isfinite(got_fin[1]))
    assert _rel_l2(got_out[1], ref_out[1]) < 0.015
    assert _rel_l2(got_fin[1], ref_fin[1]) < 0.015

    # Single-token step NaN propagation at t=t_nan
    st_g = _to_cuda_opt(init_np, "float32")
    step_out_g = mamba2_ssd_step(
        to_bf16_cuda(x_np[:, t_nan]),
        _to_cuda_opt(dt_np[:, t_nan], dt_dtype),
        _to_cuda_opt(A_np, "float32"),
        to_bf16_cuda(B_np[:, t_nan]),
        to_bf16_cuda(C_np[:, t_nan]),
        st_g,
        D=_to_cuda_opt(D_np, "float32"),
        z=to_bf16_cuda(z_np[:, t_nan]),
        dt_bias=_to_cuda_opt(bias_np, "float32"),
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
    )
    sleek.cuda.synchronize()
    step_out = bf16_cuda_to_f32(step_out_g)
    step_st = st_g.cpu().numpy()

    assert np.all(np.isnan(step_out[0, h_nan, :]))
    assert np.all(np.isnan(step_st[0, h_nan, :, :]))
    assert np.all(np.isfinite(step_out[1])) and np.all(np.isfinite(step_st[1]))


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_ssm_aliasing_guards_and_safe_inplace():
    """C1: Reject hazardous buffer overlaps in workspace/chunk_scan/step; allow safe exact in-place buffers."""
    rng = np.random.default_rng(9982)
    B, T, H, G, P, N, Q = 2, 70, 4, 4, 32, 32, 32
    x_np, dt_np, A_np, B_np, C_np, D_np, z_np, bias_np, init_np = _make_ssd_inputs_np(
        rng, B, T, H, G, P, N, with_D=True, with_z=True, with_dt_bias=True, dt_softplus=True, with_init=True
    )

    x_g = to_bf16_cuda(x_np)
    dt_g = _to_cuda_opt(dt_np, "float32")
    A_g = _to_cuda_opt(A_np, "float32")
    B_g = to_bf16_cuda(B_np)
    C_g = to_bf16_cuda(C_np)
    D_g = _to_cuda_opt(D_np, "float32")
    z_g = to_bf16_cuda(z_np)
    bias_g = _to_cuda_opt(bias_np, "float32")
    init_g = _to_cuda_opt(init_np, "float32")
    ws = SSDWorkspace.allocate(B, T, H, G, P, N, chunk_size=Q, ref=x_g)

    # 1. Aliased / partially overlapping SSDWorkspace buffers refused
    with pytest.raises(ValueError, match="alias or overlap"):
        SSDWorkspace(
            batch_size=B,
            seq_len=T,
            nheads=H,
            ngroups=G,
            headdim=P,
            dstate=N,
            chunk_size=Q,
            dt_eff=ws.dt_eff,
            dA_cumsum=ws.dt_eff,
            chunk_states=ws.chunk_states,
            cb=ws.cb,
        )
    flat_ws = sleek.zeros((ws.dt_eff.numel() + 16,), dtype=sleek.float32, device="cuda")
    dt_a = flat_ws[: ws.dt_eff.numel()].view(ws.dt_eff.shape)
    da_b = flat_ws[8 : 8 + ws.dA_cumsum.numel()].view(ws.dA_cumsum.shape)
    with pytest.raises(ValueError, match="alias or overlap"):
        SSDWorkspace(
            batch_size=B,
            seq_len=T,
            nheads=H,
            ngroups=G,
            headdim=P,
            dstate=N,
            chunk_size=Q,
            dt_eff=dt_a,
            dA_cumsum=da_b,
            chunk_states=ws.chunk_states,
            cb=ws.cb,
        )

    # 2. chunk_scan aliasing refusals: out=x, out=z, out overlapping workspace, partial init/final overlap
    with pytest.raises(ValueError, match="alias or overlap"):
        mamba2_ssd_chunk_scan(x_g, dt_g, A_g, B_g, C_g, chunk_size=Q, out=x_g, workspace=ws)
    with pytest.raises(ValueError, match="alias or overlap"):
        mamba2_ssd_chunk_scan(x_g, dt_g, A_g, B_g, C_g, chunk_size=Q, z=z_g, out=z_g, workspace=ws)
    out_from_ws = ws.chunk_states.view(sleek.bfloat16).reshape((-1,))[: x_g.numel()].view(x_g.shape)
    with pytest.raises(ValueError, match="alias or overlap"):
        mamba2_ssd_chunk_scan(x_g, dt_g, A_g, B_g, C_g, chunk_size=Q, out=out_from_ws, workspace=ws)

    # Partial overlap between initial_states and final_states_out MUST be rejected
    flat_st = sleek.zeros((init_g.numel() + 8,), dtype=sleek.float32, device="cuda")
    init_part = flat_st[: init_g.numel()].view(init_g.shape)
    fin_part = flat_st[4 : 4 + init_g.numel()].view(init_g.shape)
    with pytest.raises(ValueError, match="alias or overlap"):
        mamba2_ssd_chunk_scan(
            x_g, dt_g, A_g, B_g, C_g, chunk_size=Q,
            initial_states=init_part, final_states_out=fin_part, return_final_states=True, workspace=ws,
        )

    # 3. SAFE exact in-place final_states_out == initial_states in chunk_scan (0-bit exact!)
    out_ref = sleek.empty(x_g.shape, dtype=sleek.bfloat16, device="cuda")
    fin_ref = sleek.empty(init_g.shape, dtype=sleek.float32, device="cuda")
    mamba2_ssd_chunk_scan(
        x_g, dt_g, A_g, B_g, C_g, chunk_size=Q, D=D_g, z=z_g, dt_bias=bias_g, dt_softplus=True,
        initial_states=init_g, final_states_out=fin_ref, return_final_states=True, out=out_ref, workspace=ws,
    )
    init_inplace = init_g.clone()
    out_ip = sleek.empty(x_g.shape, dtype=sleek.bfloat16, device="cuda")
    v_before = init_inplace._version
    ret_o, ret_f = mamba2_ssd_chunk_scan(
        x_g, dt_g, A_g, B_g, C_g, chunk_size=Q, D=D_g, z=z_g, dt_bias=bias_g, dt_softplus=True,
        initial_states=init_inplace, final_states_out=init_inplace, return_final_states=True,
        out=out_ip, workspace=ws,
    )
    sleek.cuda.synchronize()
    assert ret_f is init_inplace
    assert init_inplace._version == v_before + 1
    assert np.array_equal(ret_o.view(sleek.uint16).cpu().numpy(), out_ref.view(sleek.uint16).cpu().numpy())
    assert np.array_equal(init_inplace.view(sleek.uint32).cpu().numpy(), fin_ref.view(sleek.uint32).cpu().numpy())

    # 4. step aliasing refusals: out=B_ssm, out=C_ssm, state overlapping inputs/out, partial out/x overlap
    xs = to_bf16_cuda(x_np[:, 0])
    dts = _to_cuda_opt(dt_np[:, 0], "float32")
    Bs = to_bf16_cuda(B_np[:, 0])  # shape == (B, H, P) since H==G and P==N
    Cs = to_bf16_cuda(C_np[:, 0])
    zs = to_bf16_cuda(z_np[:, 0])
    st = _to_cuda_opt(init_np, "float32")

    with pytest.raises(ValueError, match="alias or partially overlap"):
        mamba2_ssd_step(xs, dts, A_g, Bs, Cs, st, out=Bs)
    with pytest.raises(ValueError, match="alias or partially overlap"):
        mamba2_ssd_step(xs, dts, A_g, Bs, Cs, st, out=Cs)
    out_in_st = st.view(sleek.bfloat16).reshape((-1,))[: xs.numel()].view(xs.shape)
    with pytest.raises(ValueError, match="alias or overlap"):
        mamba2_ssd_step(xs, dts, A_g, Bs, Cs, st, out=out_in_st)
    x_in_st = st.view(sleek.bfloat16).reshape((-1,))[: xs.numel()].view(xs.shape)
    with pytest.raises(ValueError, match="alias or overlap"):
        mamba2_ssd_step(x_in_st, dts, A_g, Bs, Cs, st)

    flat_bf16 = sleek.zeros((xs.numel() + 8,), dtype=sleek.bfloat16, device="cuda")
    x_part = flat_bf16[: xs.numel()].view(xs.shape)
    o_part = flat_bf16[4 : 4 + xs.numel()].view(xs.shape)
    with pytest.raises(ValueError, match="alias or partially overlap"):
        mamba2_ssd_step(x_part, dts, A_g, Bs, Cs, st, out=o_part)
    with pytest.raises(ValueError, match="alias or partially overlap"):
        mamba2_ssd_step(xs, dts, A_g, Bs, Cs, st, z=x_part, out=o_part)

    # 5. SAFE exact in-place out == x and out == z in step (0-bit exact!)
    st_ref = _to_cuda_opt(init_np, "float32")
    o_ref = sleek.empty(xs.shape, dtype=sleek.bfloat16, device="cuda")
    mamba2_ssd_step(xs, dts, A_g, Bs, Cs, st_ref, D=D_g, z=zs, dt_bias=bias_g, dt_softplus=True, out=o_ref)

    st_ip_x = _to_cuda_opt(init_np, "float32")
    x_ip = xs.clone()
    mamba2_ssd_step(x_ip, dts, A_g, Bs, Cs, st_ip_x, D=D_g, z=zs, dt_bias=bias_g, dt_softplus=True, out=x_ip)

    st_ip_z = _to_cuda_opt(init_np, "float32")
    z_ip = zs.clone()
    mamba2_ssd_step(xs, dts, A_g, Bs, Cs, st_ip_z, D=D_g, z=z_ip, dt_bias=bias_g, dt_softplus=True, out=z_ip)
    sleek.cuda.synchronize()

    assert np.array_equal(x_ip.view(sleek.uint16).cpu().numpy(), o_ref.view(sleek.uint16).cpu().numpy())
    assert np.array_equal(st_ip_x.view(sleek.uint32).cpu().numpy(), st_ref.view(sleek.uint32).cpu().numpy())
    assert np.array_equal(z_ip.view(sleek.uint16).cpu().numpy(), o_ref.view(sleek.uint16).cpu().numpy())
    assert np.array_equal(st_ip_z.view(sleek.uint32).cpu().numpy(), st_ref.view(sleek.uint32).cpu().numpy())


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_ssm_readonly_refusal_and_version_bumps():
    """M6: Refuse _ro=True sleek.Tensor on all written buffers and bump _base.version on mutation."""
    B, T, H, G, P, N, Q = 1, 32, 4, 2, 32, 16, 32
    x = sleek.zeros((B, T, H, P), dtype=sleek.bfloat16, device="cuda")
    dt = sleek.full((B, T, H), 0.1, dtype=sleek.float32, device="cuda")
    A = sleek.full((H,), -0.5, dtype=sleek.float32, device="cuda")
    B_ssm = sleek.zeros((B, T, G, N), dtype=sleek.bfloat16, device="cuda")
    C_ssm = sleek.zeros((B, T, G, N), dtype=sleek.bfloat16, device="cuda")
    out = sleek.empty((B, T, H, P), dtype=sleek.bfloat16, device="cuda")
    fin = sleek.empty((B, H, P, N), dtype=sleek.float32, device="cuda")
    ws = SSDWorkspace.allocate(B, T, H, G, P, N, chunk_size=Q, ref=x)

    # Read-only refusal on out, final_states_out, and every SSDWorkspace buffer
    with pytest.raises(RuntimeError, match="read-only"):
        mamba2_ssd_chunk_scan(x, dt, A, B_ssm, C_ssm, chunk_size=Q, out=_make_readonly_view(out), workspace=ws)
    with pytest.raises(RuntimeError, match="read-only"):
        mamba2_ssd_chunk_scan(
            x, dt, A, B_ssm, C_ssm, chunk_size=Q, out=out,
            final_states_out=_make_readonly_view(fin), return_final_states=True, workspace=ws,
        )
    for field in ("dt_eff", "dA_cumsum", "chunk_states", "cb"):
        kw = {
            "dt_eff": ws.dt_eff,
            "dA_cumsum": ws.dA_cumsum,
            "chunk_states": ws.chunk_states,
            "cb": ws.cb,
        }
        kw[field] = _make_readonly_view(kw[field])
        with pytest.raises(RuntimeError, match="read-only"):
            SSDWorkspace(
                batch_size=B, seq_len=T, nheads=H, ngroups=G, headdim=P, dstate=N, chunk_size=Q, **kw
            )

    # Version bumps on chunk_scan
    v_out = out._version
    v_fin = fin._version
    v_ws = (ws.dt_eff._version, ws.dA_cumsum._version, ws.chunk_states._version, ws.cb._version)
    mamba2_ssd_chunk_scan(
        x, dt, A, B_ssm, C_ssm, chunk_size=Q, out=out, final_states_out=fin, return_final_states=True, workspace=ws
    )
    sleek.cuda.synchronize()
    assert out._version == v_out + 1
    assert fin._version == v_fin + 1
    assert (ws.dt_eff._version, ws.dA_cumsum._version, ws.chunk_states._version, ws.cb._version) == tuple(
        v + 1 for v in v_ws
    )

    # Read-only refusal on state & out in step, plus version bumps
    xs = x[:, 0].contiguous()
    dts = dt[:, 0].contiguous()
    Bs = B_ssm[:, 0].contiguous()
    Cs = C_ssm[:, 0].contiguous()
    state = sleek.full((B, H, P, N), 1.0, dtype=sleek.float32, device="cuda")
    step_out = sleek.empty((B, H, P), dtype=sleek.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="read-only"):
        mamba2_ssd_step(xs, dts, A, Bs, Cs, _make_readonly_view(state), out=step_out)
    with pytest.raises(RuntimeError, match="read-only"):
        mamba2_ssd_step(xs, dts, A, Bs, Cs, state, out=_make_readonly_view(step_out))
    sleek.cuda.synchronize()
    assert np.all(state.cpu().numpy() == 1.0)

    v_st = state._version
    v_so = step_out._version
    mamba2_ssd_step(xs, dts, A, Bs, Cs, state, out=step_out)
    sleek.cuda.synchronize()
    assert state._version == v_st + 1
    assert step_out._version == v_so + 1


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_ssm_2byte_bf16_alignment_step_accepts_scan_refuses():
    """L9: 2-byte aligned BF16 views work bit-exact in mamba2_ssd_step and fail cleanly in mamba2_ssd_chunk_scan."""
    rng = np.random.default_rng(9983)
    B, T, H, G, P, N, Q = 1, 32, 4, 2, 32, 16, 32
    x_np, dt_np, A_np, B_np, C_np, D_np, z_np, bias_np, init_np = _make_ssd_inputs_np(
        rng,
        B,
        T,
        H,
        G,
        P,
        N,
        dt_dtype="bfloat16",
        with_D=True,
        d_dtype="bfloat16",
        with_z=True,
        with_dt_bias=True,
        dt_bias_dtype="bfloat16",
        dt_softplus=True,
        with_init=True,
    )

    # 1. mamba2_ssd_step accepts 2-byte aligned BF16 views on EVERY BF16 tensor (0-bit exact vs 4B-aligned!)
    A_g = _to_cuda_opt(A_np, "float32")
    st_ref = _to_cuda_opt(init_np, "float32")
    o_ref = sleek.empty((B, H, P), dtype=sleek.bfloat16, device="cuda")
    mamba2_ssd_step(
        to_bf16_cuda(x_np[:, 0]),
        to_bf16_cuda(dt_np[:, 0]),
        A_g,
        to_bf16_cuda(B_np[:, 0]),
        to_bf16_cuda(C_np[:, 0]),
        st_ref,
        D=to_bf16_cuda(D_np),
        z=to_bf16_cuda(z_np[:, 0]),
        dt_bias=to_bf16_cuda(bias_np),
        dt_softplus=True,
        out=o_ref,
    )

    st_2b = _to_cuda_opt(init_np, "float32")
    o_2b = _make_2b_aligned_bf16(np.zeros((B, H, P), dtype=np.float32))
    mamba2_ssd_step(
        _make_2b_aligned_bf16(x_np[:, 0]),
        _make_2b_aligned_bf16(dt_np[:, 0]),
        A_g,
        _make_2b_aligned_bf16(B_np[:, 0]),
        _make_2b_aligned_bf16(C_np[:, 0]),
        st_2b,
        D=_make_2b_aligned_bf16(D_np),
        z=_make_2b_aligned_bf16(z_np[:, 0]),
        dt_bias=_make_2b_aligned_bf16(bias_np),
        dt_softplus=True,
        out=o_2b,
    )
    sleek.cuda.synchronize()
    assert np.array_equal(o_2b.view(sleek.uint16).cpu().numpy(), o_ref.view(sleek.uint16).cpu().numpy())
    assert np.array_equal(st_2b.view(sleek.uint32).cpu().numpy(), st_ref.view(sleek.uint32).cpu().numpy())

    # 2. mamba2_ssd_chunk_scan still enforces 4-byte alignment on B_ssm, C_ssm, z, out (ld/st.global.b32)
    x_4b = to_bf16_cuda(x_np)
    dt_4b = to_bf16_cuda(dt_np)
    B_4b = to_bf16_cuda(B_np)
    C_4b = to_bf16_cuda(C_np)
    with pytest.raises(ValueError, match="4-byte aligned"):
        mamba2_ssd_chunk_scan(x_4b, dt_4b, A_g, _make_2b_aligned_bf16(B_np), C_4b, chunk_size=Q)
    with pytest.raises(ValueError, match="4-byte aligned"):
        mamba2_ssd_chunk_scan(x_4b, dt_4b, A_g, B_4b, _make_2b_aligned_bf16(C_np), chunk_size=Q)
    with pytest.raises(ValueError, match="4-byte aligned"):
        mamba2_ssd_chunk_scan(x_4b, dt_4b, A_g, B_4b, C_4b, chunk_size=Q, z=_make_2b_aligned_bf16(z_np))
    with pytest.raises(ValueError, match="4-byte aligned"):
        mamba2_ssd_chunk_scan(
            x_4b, dt_4b, A_g, B_4b, C_4b, chunk_size=Q, out=_make_2b_aligned_bf16(np.zeros_like(x_np))
        )


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("T", [31, 32, 33, 63, 64, 65])
@pytest.mark.parametrize("Q", [32, 64])
def test_ssm_chunk_boundary_lengths(T, Q):
    """M8: Exact chunk-boundary parity for T in {31, 32, 33, 63, 64, 65} across Q in {32, 64}."""
    rng = np.random.default_rng(9984 + T * 7 + Q)
    B, H, G, P, N = 2, 4, 2, 32, 16
    x_np, dt_np, A_np, B_np, C_np, D_np, z_np, bias_np, init_np = _make_ssd_inputs_np(
        rng, B, T, H, G, P, N, with_D=True, with_z=True, with_dt_bias=True, dt_softplus=True, with_init=True
    )
    ref_out, ref_fin = mamba2_ssd_reference_f64(
        x_np, dt_np, A_np, B_np, C_np, D=D_np, z=z_np, dt_bias=bias_np, dt_softplus=True,
        initial_states=init_np, return_final_states=True,
    )
    out_g, fin_g = mamba2_ssd_chunk_scan(
        to_bf16_cuda(x_np),
        _to_cuda_opt(dt_np, "float32"),
        _to_cuda_opt(A_np, "float32"),
        to_bf16_cuda(B_np),
        to_bf16_cuda(C_np),
        chunk_size=Q,
        D=_to_cuda_opt(D_np, "float32"),
        z=to_bf16_cuda(z_np),
        dt_bias=_to_cuda_opt(bias_np, "float32"),
        dt_softplus=True,
        initial_states=_to_cuda_opt(init_np, "float32"),
        return_final_states=True,
    )
    sleek.cuda.synchronize()
    got_out = bf16_cuda_to_f32(out_g)
    got_fin = fin_g.cpu().numpy()
    assert np.all(np.isfinite(got_out)) and np.all(np.isfinite(got_fin))
    assert _rel_l2(got_out, ref_out) < 0.015
    assert _rel_l2(got_fin, ref_fin) < 0.015


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_ssm_extreme_dt_and_zero_positive_A():
    """M8: Verify extreme dt=(+50, -50, 0, -inf) with softplus, A=0.0, and small A>0 in chunk_scan and step."""
    rng = np.random.default_rng(9985)
    B, T, H, G, P, N, Q = 1, 16, 4, 2, 32, 16, 32
    x_np, _dt, _A, B_np, C_np, D_np, z_np, _bias, init_np = _make_ssd_inputs_np(
        rng, B, T, H, G, P, N, with_D=True, with_z=True, with_init=True
    )

    # 1. Extreme dt = (+50.0, -50.0, 0.0, -inf) under dt_softplus=True
    dt_ext = np.empty((B, T, H), dtype=np.float32)
    dt_ext[:, :, 0] = 50.0
    dt_ext[:, :, 1] = -50.0
    dt_ext[:, :, 2] = 0.0
    dt_ext[:, :, 3] = -np.inf
    A_neg = np.array([-0.4, -0.5, -0.3, -0.8], dtype=np.float32)

    ref_out, ref_fin = mamba2_ssd_reference_f64(
        x_np, dt_ext, A_neg, B_np, C_np, D=D_np, z=z_np, dt_softplus=True,
        initial_states=init_np, return_final_states=True,
    )
    out_g, fin_g = mamba2_ssd_chunk_scan(
        to_bf16_cuda(x_np),
        _to_cuda_opt(dt_ext, "float32"),
        _to_cuda_opt(A_neg, "float32"),
        to_bf16_cuda(B_np),
        to_bf16_cuda(C_np),
        chunk_size=Q,
        D=_to_cuda_opt(D_np, "float32"),
        z=to_bf16_cuda(z_np),
        dt_softplus=True,
        initial_states=_to_cuda_opt(init_np, "float32"),
        return_final_states=True,
    )
    st_ext = _to_cuda_opt(init_np, "float32")
    step_ext = mamba2_ssd_step(
        to_bf16_cuda(x_np[:, 0]),
        _to_cuda_opt(dt_ext[:, 0], "float32"),
        _to_cuda_opt(A_neg, "float32"),
        to_bf16_cuda(B_np[:, 0]),
        to_bf16_cuda(C_np[:, 0]),
        st_ext,
        D=_to_cuda_opt(D_np, "float32"),
        z=to_bf16_cuda(z_np[:, 0]),
        dt_softplus=True,
    )
    sleek.cuda.synchronize()
    got_out = bf16_cuda_to_f32(out_g)
    got_fin = fin_g.cpu().numpy()
    assert np.all(np.isfinite(got_out)) and np.all(np.isfinite(got_fin))
    assert _rel_l2(got_out, ref_out) < 0.015
    assert _rel_l2(got_fin, ref_fin) < 0.015

    ref_step_out, ref_step_fin = mamba2_ssd_reference_f64(
        x_np[:, :1], dt_ext[:, :1], A_neg, B_np[:, :1], C_np[:, :1], D=D_np, z=z_np[:, :1],
        dt_softplus=True, initial_states=init_np, return_final_states=True,
    )
    assert np.all(np.isfinite(bf16_cuda_to_f32(step_ext))) and np.all(np.isfinite(st_ext.cpu().numpy()))
    assert _rel_l2(bf16_cuda_to_f32(step_ext), ref_step_out[:, 0]) < 0.01
    assert _rel_l2(st_ext.cpu().numpy(), ref_step_fin) < 0.005

    # 2. A = 0.0 (undiscounted sum) and small positive A > 0 (mildly growing recurrence)
    dt_small = rng.uniform(0.02, 0.12, size=(B, T, H)).astype(np.float32)
    for A_case in (
        np.zeros((H,), dtype=np.float32),
        np.array([0.04, 0.08, 0.02, 0.05], dtype=np.float32),
    ):
        r_o, r_f = mamba2_ssd_reference_f64(
            x_np, dt_small, A_case, B_np, C_np, D=D_np, z=z_np, initial_states=init_np, return_final_states=True
        )
        g_o, g_f = mamba2_ssd_chunk_scan(
            to_bf16_cuda(x_np),
            _to_cuda_opt(dt_small, "float32"),
            _to_cuda_opt(A_case, "float32"),
            to_bf16_cuda(B_np),
            to_bf16_cuda(C_np),
            chunk_size=Q,
            D=_to_cuda_opt(D_np, "float32"),
            z=to_bf16_cuda(z_np),
            initial_states=_to_cuda_opt(init_np, "float32"),
            return_final_states=True,
        )
        st_a = _to_cuda_opt(init_np, "float32")
        s_o = mamba2_ssd_step(
            to_bf16_cuda(x_np[:, 0]),
            _to_cuda_opt(dt_small[:, 0], "float32"),
            _to_cuda_opt(A_case, "float32"),
            to_bf16_cuda(B_np[:, 0]),
            to_bf16_cuda(C_np[:, 0]),
            st_a,
            D=_to_cuda_opt(D_np, "float32"),
            z=to_bf16_cuda(z_np[:, 0]),
        )
        sleek.cuda.synchronize()
        assert np.all(np.isfinite(bf16_cuda_to_f32(g_o))) and np.all(np.isfinite(g_f.cpu().numpy()))
        assert _rel_l2(bf16_cuda_to_f32(g_o), r_o) < 0.015
        assert _rel_l2(g_f.cpu().numpy(), r_f) < 0.015
        rs_o, rs_f = mamba2_ssd_reference_f64(
            x_np[:, :1], dt_small[:, :1], A_case, B_np[:, :1], C_np[:, :1], D=D_np, z=z_np[:, :1],
            initial_states=init_np, return_final_states=True,
        )
        assert _rel_l2(bf16_cuda_to_f32(s_o), rs_o[:, 0]) < 0.01
        assert _rel_l2(st_a.cpu().numpy(), rs_f) < 0.005


    # 3. z = -inf / +inf / NaN parity in chunk_scan and step (H3: silu(-inf)=0, silu(+inf)=+inf, silu(NaN)=NaN)
    z_inf = z_np.copy()
    z_inf[0, 0, 0, :4] = -np.inf
    z_inf[0, 0, 1, :4] = np.inf
    z_inf[0, 0, 2, :4] = np.nan
    x_nz = np.where(np.abs(x_np) < 0.2, 0.5, x_np).astype(np.float32)
    D_pos = np.full((H,), 1.0, dtype=np.float32)
    ref_z = mamba2_ssd_reference_f64(
        x_nz, dt_small, A_neg, B_np, C_np, D=D_pos, z=z_inf, initial_states=init_np
    )
    got_z = mamba2_ssd_chunk_scan(
        to_bf16_cuda(x_nz),
        _to_cuda_opt(dt_small, "float32"),
        _to_cuda_opt(A_neg, "float32"),
        to_bf16_cuda(B_np),
        to_bf16_cuda(C_np),
        chunk_size=Q,
        D=_to_cuda_opt(D_pos, "float32"),
        z=to_bf16_cuda(z_inf),
        initial_states=_to_cuda_opt(init_np, "float32"),
    )
    st_z = _to_cuda_opt(init_np, "float32")
    step_z = mamba2_ssd_step(
        to_bf16_cuda(x_nz[:, 0]),
        _to_cuda_opt(dt_small[:, 0], "float32"),
        _to_cuda_opt(A_neg, "float32"),
        to_bf16_cuda(B_np[:, 0]),
        to_bf16_cuda(C_np[:, 0]),
        st_z,
        D=_to_cuda_opt(D_pos, "float32"),
        z=to_bf16_cuda(z_inf[:, 0]),
    )
    sleek.cuda.synchronize()
    got_z_np = bf16_cuda_to_f32(got_z)
    step_z_np = bf16_cuda_to_f32(step_z)
    # silu(-inf) == 0.0 (not NaN!)
    assert np.all(got_z_np[0, 0, 0, :4] == 0.0)
    assert np.all(step_z_np[0, 0, :4] == 0.0)
    assert np.all(ref_z[0, 0, 0, :4] == 0.0)
    # silu(+inf) == +inf -> +/-inf with matching sign
    assert np.all(np.isinf(got_z_np[0, 0, 1, :4]))
    assert np.array_equal(np.sign(got_z_np[0, 0, 1, :4]), np.sign(ref_z[0, 0, 1, :4]))
    assert np.all(np.isinf(step_z_np[0, 1, :4]))
    assert np.array_equal(np.sign(step_z_np[0, 1, :4]), np.sign(ref_z[0, 0, 1, :4]))
    # silu(NaN) == NaN
    assert np.all(np.isnan(got_z_np[0, 0, 2, :4]))
    assert np.all(np.isnan(step_z_np[0, 2, :4]))
    assert np.all(np.isnan(ref_z[0, 0, 2, :4]))
    # Independent head 3 stays completely finite and matches oracle
    assert np.all(np.isfinite(got_z_np[:, :, 3, :]))
    assert _rel_l2(got_z_np[:, :, 3, :], ref_z[:, :, 3, :]) < 0.015


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("P", [32, 64, 128])
@pytest.mark.parametrize("N", [16, 32, 64, 128])
def test_ssm_step_full_pn_matrix_parity(P, N):
    """M8: Full 12-shape (P in {32,64,128} x N in {16,32,64,128}) parity check for mamba2_ssd_step."""
    rng = np.random.default_rng(9986 + P * 13 + N)
    B, H, G = 2, 4, 2
    x_np, dt_np, A_np, B_np, C_np, D_np, z_np, bias_np, init_np = _make_ssd_inputs_np(
        rng,
        B,
        1,
        H,
        G,
        P,
        N,
        dt_dtype="bfloat16" if (P + N) % 48 == 0 else "float32",
        with_D=True,
        d_dtype="bfloat16" if P == 128 else "float32",
        with_z=True,
        with_dt_bias=True,
        dt_bias_dtype="bfloat16" if N == 32 else "float32",
        dt_softplus=True,
        with_init=True,
    )
    dt_dt = "bfloat16" if (P + N) % 48 == 0 else "float32"
    d_dt = "bfloat16" if P == 128 else "float32"
    b_dt = "bfloat16" if N == 32 else "float32"
    dt_limit = (0.01, 1.25)

    ref_out, ref_fin = mamba2_ssd_reference_f64(
        x_np, dt_np, A_np, B_np, C_np, D=D_np, z=z_np, dt_bias=bias_np,
        dt_softplus=True, dt_limit=dt_limit, initial_states=init_np, return_final_states=True,
    )
    st_g = _to_cuda_opt(init_np, "float32")
    out_g = mamba2_ssd_step(
        to_bf16_cuda(x_np[:, 0]),
        _to_cuda_opt(dt_np[:, 0], dt_dt),
        _to_cuda_opt(A_np, "float32"),
        to_bf16_cuda(B_np[:, 0]),
        to_bf16_cuda(C_np[:, 0]),
        st_g,
        D=_to_cuda_opt(D_np, d_dt),
        z=to_bf16_cuda(z_np[:, 0]),
        dt_bias=_to_cuda_opt(bias_np, b_dt),
        dt_softplus=True,
        dt_limit=dt_limit,
    )
    sleek.cuda.synchronize()
    got_out = bf16_cuda_to_f32(out_g)
    got_fin = st_g.cpu().numpy()
    assert np.all(np.isfinite(got_out)) and np.all(np.isfinite(got_fin))
    assert _rel_l2(got_out, ref_out[:, 0]) < 0.008
    assert _rel_l2(got_fin, ref_fin) < 0.003


# ---------------------------------------------------------------------------
# 5. RTX 5070 Ti Throughput Sanity Benchmark
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_ssm_rtx5070ti_throughput_sanity(capsys):
    """Quick RTX 5070 Ti throughput sanity benchmark for Mamba-2 SSD prefill & recurrent decode."""
    rng = np.random.default_rng(9999)

    # Prefill benchmark: B=2, T=2048, H=32, G=4, P=64, N=128, Q=64
    B, T, H, G, P, N, Q = 2, 2048, 32, 4, 64, 128, 64
    x_g = to_bf16_cuda((rng.standard_normal((B, T, H, P)) * 0.25).astype(np.float32))
    dt_g = sleek.from_numpy(rng.uniform(0.02, 0.2, size=(B, T, H)).astype(np.float32)).to("cuda")
    A_g = sleek.from_numpy((-rng.uniform(0.1, 1.0, size=(H,))).astype(np.float32)).to("cuda")
    B_g = to_bf16_cuda((rng.standard_normal((B, T, G, N)) * 0.25).astype(np.float32))
    C_g = to_bf16_cuda((rng.standard_normal((B, T, G, N)) * 0.25).astype(np.float32))
    D_g = sleek.from_numpy(rng.uniform(0.1, 1.0, size=(H,)).astype(np.float32)).to("cuda")
    z_g = to_bf16_cuda((rng.standard_normal((B, T, H, P)) * 0.5).astype(np.float32))
    ws = SSDWorkspace.allocate(B, T, H, G, P, N, chunk_size=Q, ref=x_g)
    out_g = sleek.empty((B, T, H, P), dtype=sleek.bfloat16, device="cuda")

    # Warmup
    for _ in range(3):
        mamba2_ssd_chunk_scan(x_g, dt_g, A_g, B_g, C_g, chunk_size=Q, D=D_g, z=z_g, out=out_g, workspace=ws)
    sleek.cuda.synchronize()

    iters = 20
    t0 = time.perf_counter()
    for _ in range(iters):
        mamba2_ssd_chunk_scan(x_g, dt_g, A_g, B_g, C_g, chunk_size=Q, D=D_g, z=z_g, out=out_g, workspace=ws)
    sleek.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0 / iters
    # Approximate Tensor-Core FLOPs:
    # chunk_state: 2*B*T*H*P*N; chunk_cb: 2*B*nchunks*G*Q*Q*N*(3/4);
    # chunk_scan inter: 2*B*T*H*P*N; chunk_scan intra: 2*B*T*H*P*Q*(3/4)
    nchunks = T // Q
    flops = (
        2.0 * B * T * H * P * N
        + 1.5 * B * nchunks * G * Q * Q * N
        + 2.0 * B * T * H * P * N
        + 1.5 * B * T * H * P * Q
    )
    prefill_tflops = (flops / (prefill_ms * 1e-3)) / 1e12

    # Decode benchmark: B=64, H=64, G=8, P=64, N=128
    Bd, Hd, Gd, Pd, Nd = 64, 64, 8, 64, 128
    xd = sleek.zeros((Bd, Hd, Pd), dtype=sleek.bfloat16, device="cuda")
    dtd = sleek.full((Bd, Hd), 0.1, dtype=sleek.float32, device="cuda")
    Ad = sleek.full((Hd,), -0.5, dtype=sleek.float32, device="cuda")
    Bd_ssm = sleek.zeros((Bd, Gd, Nd), dtype=sleek.bfloat16, device="cuda")
    Cd_ssm = sleek.zeros((Bd, Gd, Nd), dtype=sleek.bfloat16, device="cuda")
    state_d = sleek.zeros((Bd, Hd, Pd, Nd), dtype=sleek.float32, device="cuda")
    out_d = sleek.empty((Bd, Hd, Pd), dtype=sleek.bfloat16, device="cuda")

    for _ in range(5):
        mamba2_ssd_step(xd, dtd, Ad, Bd_ssm, Cd_ssm, state_d, out=out_d)
    sleek.cuda.synchronize()

    iters_d = 50
    t1 = time.perf_counter()
    for _ in range(iters_d):
        mamba2_ssd_step(xd, dtd, Ad, Bd_ssm, Cd_ssm, state_d, out=out_d)
    sleek.cuda.synchronize()
    decode_ms = (time.perf_counter() - t1) * 1000.0 / iters_d
    # State read + write dominates bytes: 2 * Bd * Hd * Pd * Nd * 4 bytes
    state_rw_bytes = 2.0 * Bd * Hd * Pd * Nd * 4.0 + 2.0 * Bd * Hd * Pd * 2.0
    decode_gbps = (state_rw_bytes / (decode_ms * 1e-3)) / 1e9

    with capsys.disabled():
        print(
            f"\n[RTX 5070 Ti sanity] prefill (B={B},T={T},H={H},G={G},P={P},N={N},Q={Q}): "
            f"{prefill_ms:.3f} ms ({prefill_tflops:.2f} TFLOPS) | "
            f"decode (B={Bd},H={Hd},P={Pd},N={Nd}): {decode_ms:.3f} ms ({decode_gbps:.1f} GB/s)"
        )
    assert prefill_ms > 0.0 and decode_ms > 0.0


# ---------------------------------------------------------------------------
# 6. Causal Conv1D Zero-Copy conv_state_in & In-Place Extract State GPU Suite
# ---------------------------------------------------------------------------


def _to_cuda_conv_dtype(arr: np.ndarray, dt: str):
    if dt == "bfloat16":
        return to_bf16_cuda(arr.astype(np.float32))
    if dt == "float16":
        return sleek.from_numpy(np.ascontiguousarray(arr, dtype=np.float16)).to("cuda")
    return sleek.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to("cuda")


def _from_cuda_conv_f32(t, dt: str) -> np.ndarray:
    if dt == "bfloat16":
        return bf16_cuda_to_f32(t)
    if dt == "float16":
        return t.cpu().numpy().astype(np.float32)
    return t.cpu().numpy().astype(np.float32)


def _round_conv_dtype(arr: np.ndarray, dt: str) -> np.ndarray:
    if dt == "bfloat16":
        return bf16_round_f32(arr.astype(np.float32))
    if dt == "float16":
        return arr.astype(np.float16).astype(np.float32)
    return arr.astype(np.float32)


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("K", [2, 3, 4])
@pytest.mark.parametrize("B,D", [(1, 63), (1, 128), (8, 128)])
@pytest.mark.parametrize("silu,with_bias", [(True, False), (True, True), (False, True)])
def test_causal_conv1d_state_in_chunked_parity_gpu(K, B, D, silu, with_bias):
    """Chunked causal_conv1d over T < K-1 splits matches single-shot, float64 oracle, and step on GPU."""
    from sleek.ssm import (
        causal_conv1d,
        causal_conv1d_reference_f64,
        causal_conv1d_step,
    )

    rng = np.random.default_rng(60600 + K * 97 + B * 31 + D + int(silu) * 7 + int(with_bias) * 3)
    splits = [1, 1, 2, 1, 3, 7, 1, 64]
    T = sum(splits)

    x_np = _round_conv_dtype(rng.standard_normal((B, T, D)) * 0.6, "bfloat16")
    w_np = _round_conv_dtype(rng.standard_normal((D, K)) * 0.5, "bfloat16")
    b_np = _round_conv_dtype(rng.standard_normal((D,)) * 0.3, "bfloat16") if with_bias else None

    ref_y, ref_st = causal_conv1d_reference_f64(
        x_np, w_np, bias=b_np, silu=silu, return_final_state=True
    )

    x_g = _to_cuda_conv_dtype(x_np, "bfloat16")
    w_g = _to_cuda_conv_dtype(w_np, "bfloat16")
    b_g = _to_cuda_conv_dtype(b_np, "bfloat16") if with_bias else None

    # Single-shot reference on GPU
    st_single = sleek.empty((B, K - 1, D), dtype=sleek.bfloat16, device="cuda")
    y_single = causal_conv1d(x_g, w_g, b_g, silu=silu, conv_state_out=st_single)

    # Chunked in-place: conv_state_in=st_ip, conv_state_out=st_ip
    st_ip = sleek.zeros((B, K - 1, D), dtype=sleek.bfloat16, device="cuda")
    ys_ip = []
    pos = 0
    for slen in splits:
        xc = _to_cuda_conv_dtype(x_np[:, pos : pos + slen, :], "bfloat16")
        yc = causal_conv1d(xc, w_g, b_g, silu=silu, conv_state_in=st_ip, conv_state_out=st_ip)
        ys_ip.append(yc)
        pos += slen

    # Chunked out-of-place + read-only check on first chunk
    st_oop = sleek.zeros((B, K - 1, D), dtype=sleek.bfloat16, device="cuda")
    ys_oop = []
    pos = 0
    for slen in splits:
        xc = _to_cuda_conv_dtype(x_np[:, pos : pos + slen, :], "bfloat16")
        st_ro_snap = st_oop.clone()
        yc_ro = causal_conv1d(xc, w_g, b_g, silu=silu, conv_state_in=st_ro_snap, conv_state_out=None)
        st_next = sleek.empty((B, K - 1, D), dtype=sleek.bfloat16, device="cuda")
        yc = causal_conv1d(xc, w_g, b_g, silu=silu, conv_state_in=st_oop, conv_state_out=st_next)
        sleek.cuda.synchronize()
        assert np.array_equal(
            st_ro_snap.view(sleek.uint16).cpu().numpy(),
            st_oop.view(sleek.uint16).cpu().numpy(),
        )
        assert np.array_equal(
            yc_ro.view(sleek.uint16).cpu().numpy(),
            yc.view(sleek.uint16).cpu().numpy(),
        )
        ys_oop.append(yc)
        st_oop = st_next
        pos += slen

    # Sequential single-token causal_conv1d_step
    st_step = sleek.zeros((B, K - 1, D), dtype=sleek.bfloat16, device="cuda")
    ys_step = []
    for t in range(T):
        xt = _to_cuda_conv_dtype(x_np[:, t, :], "bfloat16")
        yt = causal_conv1d_step(xt, w_g, st_step, b_g, silu=silu)
        sleek.cuda.synchronize()
        ys_step.append(yt.view(sleek.uint16).cpu().numpy())

    sleek.cuda.synchronize()
    y_single_u16 = y_single.view(sleek.uint16).cpu().numpy()
    y_ip_u16 = np.concatenate([y.view(sleek.uint16).cpu().numpy() for y in ys_ip], axis=1)
    y_oop_u16 = np.concatenate([y.view(sleek.uint16).cpu().numpy() for y in ys_oop], axis=1)
    y_step_u16 = np.stack(ys_step, axis=1)

    st_single_u16 = st_single.view(sleek.uint16).cpu().numpy()
    st_ip_u16 = st_ip.view(sleek.uint16).cpu().numpy()
    st_oop_u16 = st_oop.view(sleek.uint16).cpu().numpy()
    st_step_u16 = st_step.view(sleek.uint16).cpu().numpy()

    # Exact 0-bit parity between single-shot, in-place chunked, out-of-place chunked, and step!
    assert np.array_equal(y_ip_u16, y_single_u16)
    assert np.array_equal(y_oop_u16, y_single_u16)
    assert np.array_equal(y_step_u16, y_single_u16)
    assert np.array_equal(st_ip_u16, st_single_u16)
    assert np.array_equal(st_oop_u16, st_single_u16)
    assert np.array_equal(st_step_u16, st_single_u16)

    # Parity vs independent float64 oracle
    y_ip_f32 = np.concatenate([_from_cuda_conv_f32(y, "bfloat16") for y in ys_ip], axis=1)
    st_ip_f32 = _from_cuda_conv_f32(st_ip, "bfloat16")
    assert _rel_l2(y_ip_f32, ref_y) < 0.01
    assert _rel_l2(st_ip_f32, ref_st) < 1e-6


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize(
    "x_dt,st_dt",
    [
        ("bfloat16", "float32"),
        ("float16", "float32"),
        ("float16", "float16"),
        ("float32", "bfloat16"),
        ("float32", "float32"),
    ],
)
def test_causal_conv1d_state_in_mixed_dtypes_views_and_extract_t0_gpu(x_dt, st_dt):
    """Verify mixed x/state dtypes, 2D/3D B=1 aliasing, 2B-aligned state fallback, and T==0 extract_state."""
    from sleek.ssm import (
        causal_conv1d,
        causal_conv1d_extract_state,
        causal_conv1d_reference_f64,
    )

    rng = np.random.default_rng(60700 + len(x_dt) * 17 + len(st_dt))
    B, K, D = 1, 4, 64
    splits = [1, 2, 1, 5]
    T = sum(splits)

    x_np = _round_conv_dtype(rng.standard_normal((B, T, D)) * 0.5, x_dt)
    w_np = _round_conv_dtype(rng.standard_normal((D, K)) * 0.5, x_dt)
    b_np = _round_conv_dtype(rng.standard_normal((D,)) * 0.25, x_dt)
    st0_np = _round_conv_dtype(rng.standard_normal((B, K - 1, D)) * 0.4, st_dt)

    ref_y, ref_st = causal_conv1d_reference_f64(
        x_np, w_np, bias=b_np, silu=True, conv_state_in=st0_np, return_final_state=True
    )

    w_g = _to_cuda_conv_dtype(w_np, x_dt)
    b_g = _to_cuda_conv_dtype(b_np, x_dt)
    st_3d = _to_cuda_conv_dtype(st0_np, st_dt)
    st_2d_view = st_3d.view((K - 1, D))

    # Chunked with alternating (1, K-1, D) and (K-1, D) aliased views
    ys = []
    pos = 0
    for idx, slen in enumerate(splits):
        xc = _to_cuda_conv_dtype(x_np[:, pos : pos + slen, :], x_dt)
        st_in_v = st_3d if (idx % 2 == 0) else st_2d_view
        st_out_v = st_2d_view if (idx % 2 == 0) else st_3d
        yc = causal_conv1d(xc, w_g, b_g, silu=True, conv_state_in=st_in_v, conv_state_out=st_out_v)
        ys.append(yc)
        pos += slen
    sleek.cuda.synchronize()

    got_y = np.concatenate([_from_cuda_conv_f32(y, x_dt) for y in ys], axis=1)
    got_st = _from_cuda_conv_f32(st_3d, st_dt)
    tol = 0.012 if "bfloat16" in (x_dt, st_dt) else 0.003
    assert _rel_l2(got_y, ref_y) < tol
    assert _rel_l2(got_st, ref_st) < tol

    # extract_state with T == 0: out-of-place copy, in-place no-op, and K/dtype inference
    x_empty = sleek.empty((1, 0, D), dtype=getattr(sleek, x_dt), device="cuda")
    st_snap = _from_cuda_conv_f32(st_3d, st_dt).copy()
    st_copied = causal_conv1d_extract_state(x_empty, conv_state_in=st_3d)
    assert sleek.ptx.dtype_name(st_copied) == st_dt and tuple(st_copied.shape) == (1, K - 1, D)
    causal_conv1d_extract_state(x_empty, st_2d_view, conv_state_in=st_3d)
    sleek.cuda.synchronize()
    np.testing.assert_array_equal(_from_cuda_conv_f32(st_copied, st_dt), st_snap)
    np.testing.assert_array_equal(_from_cuda_conv_f32(st_3d, st_dt), st_snap)

    # T == 0 without conv_state_in zeroes conv_state
    st_zero = _to_cuda_conv_dtype(st0_np, st_dt)
    causal_conv1d_extract_state(x_empty, st_zero, kernel_size=K)
    sleek.cuda.synchronize()
    assert np.all(_from_cuda_conv_f32(st_zero, st_dt) == 0.0)

    # 2B-aligned BF16 conv_state_in forces vec2=False fallback safely without misalignment
    if x_dt == "bfloat16" and st_dt == "float32":
        st_2b = _make_2b_aligned_bf16(bf16_round_f32(st0_np))
        x_g0 = _to_cuda_conv_dtype(x_np[:, :2, :], "bfloat16")
        y_2b = causal_conv1d(x_g0, w_g, b_g, silu=True, conv_state_in=st_2b)
        y_4b = causal_conv1d(x_g0, w_g, b_g, silu=True, conv_state_in=to_bf16_cuda(bf16_round_f32(st0_np)))
        sleek.cuda.synchronize()
        assert np.array_equal(y_2b.view(sleek.uint16).cpu().numpy(), y_4b.view(sleek.uint16).cpu().numpy())


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("T_chunk", [1, 2, 16])
def test_causal_conv1d_state_in_cudagraph_zero_alloc_and_pdl_gpu(T_chunk):
    """Zero-alloc CUDAGraph capture & replay (with PDL edge upgrade) for in-place conv_state_in -> conv_state_out."""
    from sleek.ssm import causal_conv1d, causal_conv1d_reference_f64

    rng = np.random.default_rng(60800 + T_chunk)
    B, K, D = 4, 4, 128
    n_steps = 4
    T_total = T_chunk * n_steps

    x_np = bf16_round_f32((rng.standard_normal((B, T_total, D)) * 0.5).astype(np.float32))
    w_np = bf16_round_f32((rng.standard_normal((D, K)) * 0.4).astype(np.float32))

    ref_y, ref_st = causal_conv1d_reference_f64(x_np, w_np, silu=True, return_final_state=True)

    x_buf = sleek.empty((B, T_chunk, D), dtype=sleek.bfloat16, device="cuda")
    w_g = to_bf16_cuda(w_np)
    st_buf = sleek.zeros((B, K - 1, D), dtype=sleek.bfloat16, device="cuda")
    out_buf = sleek.empty((B, T_chunk, D), dtype=sleek.bfloat16, device="cuda")
    s_cap = sleek.cuda.Stream()

    # Warm up both Stage-1 and Stage-2 outside capture
    causal_conv1d(x_buf, w_g, silu=True, conv_state_in=st_buf, conv_state_out=st_buf, out=out_buf, stream=s_cap)
    s_cap.synchronize()

    # Capture 2-node graph (fwd + extract_state in-place) with 0 allocations
    g = sleek.cuda.CUDAGraph()
    alloc_before_cap = int(sleek.cuda.memory_allocated())
    with sleek.cuda.graph(g, stream=s_cap):
        causal_conv1d(x_buf, w_g, silu=True, conv_state_in=st_buf, conv_state_out=st_buf, out=out_buf, stream=s_cap)
    assert g.nodes == 2
    assert int(sleek.cuda.memory_allocated()) == alloc_before_cap
    if hasattr(g, "upgrade_pdl_edges"):
        g.upgrade_pdl_edges()  # sleek: ignore[SLK-PY-015] -- fwd & extract_state pass pdl_lint

    # Replay n_steps chunks sequentially through the captured graph
    st_buf.zero_()
    sleek.cuda.synchronize()
    ys_graph = []
    for step in range(n_steps):
        chunk_g = to_bf16_cuda(x_np[:, step * T_chunk : (step + 1) * T_chunk, :])
        x_buf.copy_(chunk_g)
        sleek.cuda.synchronize()
        g.replay(s_cap)
        s_cap.synchronize()
        ys_graph.append(out_buf.view(sleek.uint16).cpu().numpy().copy())
    # Compare against eager single-shot GPU result (0-bit exact!)
    st_eager = sleek.empty((B, K - 1, D), dtype=sleek.bfloat16, device="cuda")
    y_eager = causal_conv1d(to_bf16_cuda(x_np), w_g, silu=True, conv_state_out=st_eager)
    sleek.cuda.synchronize()
    assert np.array_equal(np.concatenate(ys_graph, axis=1), y_eager.view(sleek.uint16).cpu().numpy())
    assert np.array_equal(st_buf.view(sleek.uint16).cpu().numpy(), st_eager.view(sleek.uint16).cpu().numpy())
    assert _rel_l2(bf16_cuda_to_f32(st_buf), ref_st) < 1e-6
    assert _rel_l2(bf16_cuda_to_f32(y_eager), ref_y) < 0.01
    # Replay-only alloc check (after pre-existing buffers)
    alloc_rep2 = int(sleek.cuda.memory_allocated())
    g.replay(s_cap)
    s_cap.synchronize()
    assert int(sleek.cuda.memory_allocated()) == alloc_rep2


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("K", [2, 3, 4])
@pytest.mark.parametrize("D", [63, 128])
def test_causal_conv1d_state_in_multi_cta_split_t_gpu(K, D):
    """MINOR-1: Multi-CTA Split-T (T=257 >= 128, split_t > 1) with conv_state_in matches single-shot & FP64."""
    from sleek.ssm import _conv1d, causal_conv1d, causal_conv1d_reference_f64

    B = 2
    T_prefix = 5
    T_chunk = 257  # >= 128 -> forces split_t > 1 so st == 0 reads state_in while st >= 1 reads halo from x
    block_d = 64 if (D % 2 == 0) else _conv1d._BLOCK_D
    split_t, _tile_t = _conv1d._choose_fwd_split_t(B, T_chunk, D, block_d=block_d)
    assert split_t > 1, f"Expected multi-CTA Split-T for (B={B}, T={T_chunk}, D={D}), got split_t={split_t}"

    rng = np.random.default_rng(60900 + K * 71 + D * 13)
    x_np = _round_conv_dtype(rng.standard_normal((B, T_prefix + T_chunk, D)) * 0.5, "bfloat16")
    w_np = _round_conv_dtype(rng.standard_normal((D, K)) * 0.4, "bfloat16")
    b_np = _round_conv_dtype(rng.standard_normal((D,)) * 0.25, "bfloat16")

    ref_y, ref_st = causal_conv1d_reference_f64(
        x_np, w_np, bias=b_np, silu=True, return_final_state=True
    )

    x_full_g = _to_cuda_conv_dtype(x_np, "bfloat16")
    x_pre_g = _to_cuda_conv_dtype(x_np[:, :T_prefix, :], "bfloat16")
    x_chk_g = _to_cuda_conv_dtype(x_np[:, T_prefix:, :], "bfloat16")
    w_g = _to_cuda_conv_dtype(w_np, "bfloat16")
    b_g = _to_cuda_conv_dtype(b_np, "bfloat16")

    # Single-shot GPU reference over full [T_prefix + T_chunk]
    st_single = sleek.empty((B, K - 1, D), dtype=sleek.bfloat16, device="cuda")
    y_single = causal_conv1d(x_full_g, w_g, b_g, silu=True, conv_state_out=st_single)

    # Prefix chunk -> initial state, then multi-CTA Split-T chunk (both out-of-place and in-place)
    st_pre = sleek.empty((B, K - 1, D), dtype=sleek.bfloat16, device="cuda")
    y_pre = causal_conv1d(x_pre_g, w_g, b_g, silu=True, conv_state_out=st_pre)

    st_oop = sleek.empty((B, K - 1, D), dtype=sleek.bfloat16, device="cuda")
    y_chk_oop = causal_conv1d(x_chk_g, w_g, b_g, silu=True, conv_state_in=st_pre, conv_state_out=st_oop)

    st_ip = st_pre.clone()
    y_chk_ip = causal_conv1d(x_chk_g, w_g, b_g, silu=True, conv_state_in=st_ip, conv_state_out=st_ip)
    sleek.cuda.synchronize()

    y_single_u16 = y_single.view(sleek.uint16).cpu().numpy()
    y_oop_u16 = np.concatenate(
        [y_pre.view(sleek.uint16).cpu().numpy(), y_chk_oop.view(sleek.uint16).cpu().numpy()], axis=1
    )
    y_ip_u16 = np.concatenate(
        [y_pre.view(sleek.uint16).cpu().numpy(), y_chk_ip.view(sleek.uint16).cpu().numpy()], axis=1
    )

    assert np.array_equal(y_oop_u16, y_single_u16)
    assert np.array_equal(y_ip_u16, y_single_u16)
    assert np.array_equal(st_oop.view(sleek.uint16).cpu().numpy(), st_single.view(sleek.uint16).cpu().numpy())
    assert np.array_equal(st_ip.view(sleek.uint16).cpu().numpy(), st_single.view(sleek.uint16).cpu().numpy())

    got_y_f32 = np.concatenate(
        [_from_cuda_conv_f32(y_pre, "bfloat16"), _from_cuda_conv_f32(y_chk_ip, "bfloat16")], axis=1
    )
    assert _rel_l2(got_y_f32, ref_y) < 0.01
    assert _rel_l2(_from_cuda_conv_f32(st_ip, "bfloat16"), ref_st) < 1e-6
