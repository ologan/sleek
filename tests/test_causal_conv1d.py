# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU-only verification tests for Unified CuTe-DSL Causal Depthwise 1-D Convolution (``sleek.ssm._conv1d``)."""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import numpy as np
import pytest

import sleek.ssm as ssm
import sleek_ptx
from sleek import _capture
from sleek._aot import dsl_ptx_for
from sleek._errors import CaptureError
from sleek.ptx import compile_ptx_to_cubin
from sleek.ssm import _conv1d, conv1d_aot_spec, list_ssm_aot_specs, precompile_ssm_kernels
from sleek.ssm._conv1d import (
    Conv1dBwdWorkspace,
    causal_conv1d,
    causal_conv1d_bwd,
    causal_conv1d_bwd_reference_f64,
    causal_conv1d_extract_state,
    causal_conv1d_reference_f64,
    causal_conv1d_step,
    causal_conv1d_step_reference_f64,
)

_ALL_TARGETS = ("sm_120a", "sm_100a", "sm_100f", "sm_103f", "sm_107f")
_ALL_6_TARGETS = ("sm_120a", "sm_100a", "sm_100f", "sm_103a", "sm_103f", "sm_107f")
_ENTRY_RE = re.compile(r"\.visible\s+\.entry\s+([A-Za-z0-9_]+)\s*\(")


class _FakeCudaTensor:
    """Lightweight CPU stub mimicking a contiguous CUDA tensor for pure-CPU host-guard tests."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: str,
        *,
        ptr: int = 0x100000,
        device: str = "cuda:0",
        readonly: bool = False,
        contiguous: bool = True,
    ) -> None:
        self.shape = tuple(int(v) for v in shape)
        self.dtype = dtype
        self._ptr = int(ptr)
        self.device = device
        self.is_cuda = device.startswith("cuda")
        self._ro = bool(readonly)
        self._contiguous = bool(contiguous)

    def data_ptr(self) -> int:
        return self._ptr

    def numel(self) -> int:
        out = 1
        for d in self.shape:
            out *= d
        return out

    def element_size(self) -> int:
        return 4 if self.dtype in ("float32", "int32") else 2

    def is_contiguous(self) -> bool:
        return self._contiguous


# ---------------------------------------------------------------------------
# 1. Module Hygiene: Exports & Zero-Torch Invariant
# ---------------------------------------------------------------------------


def test_conv1d_exports_and_zero_torch_import():
    """Verify all required symbols are exported, retired ``*_ptx`` symbols are removed, and torch is never imported."""
    expected = {
        "Conv1dBwdWorkspace",
        "causal_conv1d",
        "causal_conv1d_bwd",
        "causal_conv1d_step",
        "causal_conv1d_reference_f64",
        "causal_conv1d_bwd_reference_f64",
        "causal_conv1d_step_reference_f64",
    }
    assert expected.issubset(set(_conv1d.__all__))
    for name in expected:
        assert hasattr(_conv1d, name)
    for retired in (
        "causal_conv1d_fwd_ptx",
        "causal_conv1d_bwd_dx_ptx",
        "causal_conv1d_bwd_dw_ptx",
        "causal_conv1d_step_ptx",
    ):
        assert retired not in _conv1d.__all__
        assert retired not in ssm.__all__
    for pub_aot in ("conv1d_aot_spec", "list_ssm_aot_specs", "precompile_ssm_kernels"):
        assert pub_aot in ssm.__all__
        assert hasattr(ssm, pub_aot)
    assert conv1d_aot_spec is ssm.conv1d_aot_spec
    assert list_ssm_aot_specs is ssm.list_ssm_aot_specs
    assert precompile_ssm_kernels is ssm.precompile_ssm_kernels
    assert "torch" not in sys.modules


def test_conv1d_zero_raw_ptx_entries():
    """AST guard: all 11 Conv1D/L2Norm/ColSlice kernels are CuTe DSL with zero raw PTX strings."""
    ssm_dir = Path(_conv1d.__file__).resolve().parent
    for fname in ("_conv1d_cute.py", "_conv1d_aot.py", "_conv1d.py"):
        fpath = ssm_dir / fname
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        raw = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and ".visible .entry" in node.value
        ]
        assert not raw, f"{fname} contains raw PTX entry string literal(s) at lines {raw}"


# ---------------------------------------------------------------------------
# 2. CPU Preflight: 0 B Spills + fence_lint + Zero Atomics Across All 5 Targets
# ---------------------------------------------------------------------------


@pytest.mark.compile
@pytest.mark.parametrize("target", _ALL_TARGETS)
@pytest.mark.parametrize("K", (2, 3, 4))
def test_conv1d_all_kernels_zero_spills_and_fence_lint_all_targets(target, K):
    """Compile every conv1d CuTe-DSL kernel across K in {2,3,4}, silu in {False,True}, dtype in {f32,bf16}."""
    labeled_specs: list[tuple[str, dict[str, object]]] = []

    for dt in ("float32", "bfloat16"):
        for silu in (False, True):
            # Full feature flags (bias + doc_id / reset_flag)
            labeled_specs.append(
                (
                    f"fwd_k{K}_{dt}_silu{int(silu)}_full",
                    conv1d_aot_spec(
                        "fwd",
                        target,
                        kernel_size=K,
                        dtype=dt,
                        has_bias=True,
                        silu=silu,
                        has_doc_id=True,
                    ),
                )
            )
            labeled_specs.append(
                (
                    f"bwd_dx_k{K}_{dt}_silu{int(silu)}_full",
                    conv1d_aot_spec(
                        "bwd_dx",
                        target,
                        kernel_size=K,
                        dtype=dt,
                        has_bias=True,
                        silu=silu,
                        has_doc_id=True,
                    ),
                )
            )
            labeled_specs.append(
                (
                    f"bwd_dw_k{K}_{dt}_silu{int(silu)}_full",
                    conv1d_aot_spec(
                        "bwd_dw",
                        target,
                        kernel_size=K,
                        dtype=dt,
                        has_bias=True,
                        silu=silu,
                        has_doc_id=True,
                    ),
                )
            )
            labeled_specs.append(
                (
                    f"step_k{K}_{dt}_silu{int(silu)}_full",
                    conv1d_aot_spec(
                        "step",
                        target,
                        kernel_size=K,
                        dtype=dt,
                        has_bias=True,
                        silu=silu,
                        has_reset=True,
                    ),
                )
            )

            # Minimal feature flags (no bias, no doc_id / reset_flag)
            labeled_specs.append(
                (
                    f"fwd_k{K}_{dt}_silu{int(silu)}_bare",
                    conv1d_aot_spec(
                        "fwd",
                        target,
                        kernel_size=K,
                        dtype=dt,
                        has_bias=False,
                        silu=silu,
                        has_doc_id=False,
                    ),
                )
            )
            labeled_specs.append(
                (
                    f"bwd_dx_k{K}_{dt}_silu{int(silu)}_bare",
                    conv1d_aot_spec(
                        "bwd_dx",
                        target,
                        kernel_size=K,
                        dtype=dt,
                        has_bias=False,
                        silu=silu,
                        has_doc_id=False,
                    ),
                )
            )
            labeled_specs.append(
                (
                    f"bwd_dw_k{K}_{dt}_silu{int(silu)}_bare",
                    conv1d_aot_spec(
                        "bwd_dw",
                        target,
                        kernel_size=K,
                        dtype=dt,
                        has_bias=False,
                        silu=silu,
                        has_doc_id=False,
                    ),
                )
            )
            labeled_specs.append(
                (
                    f"step_k{K}_{dt}_silu{int(silu)}_bare",
                    conv1d_aot_spec(
                        "step",
                        target,
                        kernel_size=K,
                        dtype=dt,
                        has_bias=False,
                        silu=silu,
                        has_reset=False,
                    ),
                )
            )

    # Also test mixed-precision (bf16 activations + fp32 weights/state, and bf16 dw/dbias outputs)
    if K in (2, 4):
        labeled_specs.extend(
            [
                (
                    f"fwd_k{K}_mixed",
                    conv1d_aot_spec(
                        "fwd",
                        target,
                        kernel_size=K,
                        dtype="bfloat16",
                        weight_dtype="float32",
                        has_bias=True,
                        bias_dtype="float32",
                        silu=True,
                        has_doc_id=True,
                    ),
                ),
                (
                    f"bwd_dx_k{K}_mixed",
                    conv1d_aot_spec(
                        "bwd_dx",
                        target,
                        kernel_size=K,
                        dtype="bfloat16",
                        weight_dtype="float32",
                        has_bias=True,
                        bias_dtype="float32",
                        silu=True,
                        has_doc_id=True,
                    ),
                ),
                (
                    f"bwd_dw_k{K}_mixed_bf16out",
                    conv1d_aot_spec(
                        "bwd_dw",
                        target,
                        kernel_size=K,
                        dtype="bfloat16",
                        weight_dtype="float32",
                        has_bias=True,
                        bias_dtype="float32",
                        silu=True,
                        has_doc_id=True,
                        dw_dtype="bfloat16",
                        dbias_dtype="bfloat16",
                    ),
                ),
                (
                    f"step_k{K}_mixed",
                    conv1d_aot_spec(
                        "step",
                        target,
                        kernel_size=K,
                        dtype="bfloat16",
                        state_dtype="float32",
                        weight_dtype="float32",
                        has_bias=True,
                        bias_dtype="float32",
                        silu=True,
                        has_reset=True,
                    ),
                ),
            ]
        )

    arts = precompile_ssm_kernels(specs=[sp for _, sp in labeled_specs])
    for (label, _sp), art in zip(labeled_specs, arts, strict=True):
        assert art.stack_bytes is not None and art.stack_bytes == 0, (target, label, art.stack_bytes)
        ptx = dsl_ptx_for(art)
        assert ".version " in ptx, (target, label)
        assert f".target {target}" in ptx, (target, label)
        # Strict 0-bit determinism invariant: zero atomic instructions anywhere
        assert "atom." not in ptx, (target, label, "forbidden atomic instruction found")
        assert "cutlass" not in ptx.lower(), (target, label, "#3389 symbol leak")
        assert _ENTRY_RE.search(ptx) is not None, (target, label)

        reports = sleek_ptx.lint_text(ptx)
        verdict = sleek_ptx.verdict(reports)
        assert verdict in ("pass", "vacuous"), (target, label, verdict, sleek_ptx.reasons(reports))

        cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        assert len(cubin) > 0, (target, label)
        assert stats["stack_bytes"] == 0, (target, label, stats)
        assert stats["spill_stores"] == 0, (target, label, stats)
        assert stats["spill_loads"] == 0, (target, label, stats)


@pytest.mark.compile
@pytest.mark.parametrize("target", _ALL_TARGETS)
def test_conv1d_auxiliary_and_fused_step_kernels_all_targets(target):
    """Audit fused bwd, reduce, extract_state, l2norm_step, strided l2norm (warp+CTA), and copy_col_slice."""
    labeled_specs = [
        ("bwd_fused_v2", conv1d_aot_spec("bwd_fused", target, kernel_size=4, dtype="bfloat16", has_bias=True, silu=True, has_doc_id=False, vec2=True)),
        ("bwd_reduce", conv1d_aot_spec("bwd_reduce", target, kernel_size=4, has_bias=True, dw_dtype="float32", dbias_dtype="float32")),
        ("extract_state", conv1d_aot_spec("extract_state", target, dtype="bfloat16", state_dtype="bfloat16", pdl=True)),
        ("l2norm_step_dk64", conv1d_aot_spec("l2norm_step", target, kernel_size=4, dk=64, silu=True, pdl=True)),
        ("l2norm_strided_warp128", conv1d_aot_spec("l2norm_strided", target, dtype="bfloat16", head_dim=128, pdl=True)),
        ("l2norm_strided_cta", conv1d_aot_spec("l2norm_strided", target, dtype="bfloat16", head_dim=None, pdl=True)),
        ("copy_col_slice", conv1d_aot_spec("copy_col_slice", target, dtype="bfloat16", pdl=True)),
    ]
    arts = precompile_ssm_kernels(specs=[sp for _, sp in labeled_specs])
    for (label, _sp), art in zip(labeled_specs, arts, strict=True):
        assert art.stack_bytes is not None and art.stack_bytes == 0, (target, label, art.stack_bytes)
        ptx = dsl_ptx_for(art)
        assert ".version " in ptx, (target, label)
        assert f".target {target}" in ptx, (target, label)
        assert "atom." not in ptx, (target, label)
        assert "cutlass" not in ptx.lower(), (target, label)
        pdl = sleek_ptx.pdl_lint_text(ptx)
        assert pdl["verdict"] == "pass" and pdl["entry_wait_ok"], (target, label, pdl)
        reps = sleek_ptx.lint_text(ptx)
        assert sleek_ptx.verdict(reps) in ("pass", "vacuous"), (target, label, sleek_ptx.reasons(reps))
        cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        assert len(cubin) > 0
        assert stats["stack_bytes"] == 0 and stats["spill_stores"] == 0 and stats["spill_loads"] == 0, (target, label, stats)


@pytest.mark.compile
def test_conv1d_ptx_version_sm110_and_entry_name_consistency():
    """Verify sm_110f compilation and clean #3389 CuTe-DSL entry symbols across AOT specs."""
    import importlib.util
    if importlib.util.find_spec("cutlass") is None:
        pytest.skip("cutlass not installed")
    specs = [
        conv1d_aot_spec("fwd", "sm_110f", kernel_size=4, dtype="bfloat16", has_bias=True, silu=True),
        conv1d_aot_spec("fwd", "sm_120a", kernel_size=3, dtype="bfloat16", weight_dtype="float32", has_bias=True, bias_dtype="float32", silu=True, has_doc_id=True),
        conv1d_aot_spec("bwd_dx", "sm_120a", kernel_size=4, dtype="float32", has_bias=False, silu=False, has_doc_id=True),
        conv1d_aot_spec("bwd_dw", "sm_120a", kernel_size=2, dtype="bfloat16", has_bias=True, silu=True, has_doc_id=False),
        conv1d_aot_spec("step", "sm_120a", kernel_size=4, dtype="bfloat16", state_dtype="float32", has_bias=True, silu=True, has_reset=True),
    ]
    ptx_110, ptx_fwd, ptx_dx, ptx_dw, ptx_st = (dsl_ptx_for(a) for a in precompile_ssm_kernels(specs=specs))
    assert ".version " in ptx_110
    assert ".target sm_110f" in ptx_110
    assert "cutlass" not in ptx_110.lower()

    # Check entry symbols emitted by every CuTe-AOT kernel are clean and match their kernel family
    m_fwd = _ENTRY_RE.search(ptx_fwd)
    assert m_fwd is not None
    assert "_conv1d_fwd_kernel" in m_fwd.group(1)
    assert "cutlass" not in m_fwd.group(1).lower()

    m_dx = _ENTRY_RE.search(ptx_dx)
    assert m_dx is not None
    assert "_conv1d_bwd_dx_kernel" in m_dx.group(1)
    assert "cutlass" not in m_dx.group(1).lower()

    m_dw = _ENTRY_RE.search(ptx_dw)
    assert m_dw is not None
    assert "_conv1d_bwd_dw_kernel" in m_dw.group(1)
    assert "cutlass" not in m_dw.group(1).lower()

    m_st = _ENTRY_RE.search(ptx_st)
    assert m_st is not None
    assert "_conv1d_step_kernel" in m_st.group(1)
    assert "cutlass" not in m_st.group(1).lower()


# ---------------------------------------------------------------------------
# 3. CPU Float64 Central Finite-Difference Gradient Proof
# ---------------------------------------------------------------------------


def _make_doc_id(mode: str, B: int, T: int) -> np.ndarray | None:
    if mode == "none":
        return None
    doc = np.zeros((B, T), dtype=np.int32)
    if mode == "packed":
        for b in range(B):
            for t in range(T):
                # Multiple docs of varying lengths (including length 1 and length 2)
                if b % 2 == 0:
                    doc[b, t] = 0 if t < 3 else (1 if t == 3 else (2 if t < 7 else 3))
                else:
                    doc[b, t] = 0 if t < 2 else (1 if t < 5 else 2)
        return doc
    if mode == "packed_with_neg_tail":
        for b in range(B):
            for t in range(T):
                if t >= max(1, T - (2 if b == 0 else 3)):
                    doc[b, t] = -1 if (t % 2 == 0) else -2
                elif t < 3:
                    doc[b, t] = 0
                elif t < 6:
                    doc[b, t] = 1
                else:
                    doc[b, t] = 2
        return doc
    if mode == "non_monotonic":
        pattern = [0, 1, 0, 2, -1, 2, 0, 1, 1, -1, 3]
        for b in range(B):
            for t in range(T):
                doc[b, t] = pattern[(t + b * 3) % len(pattern)]
        return doc
    raise ValueError(f"Unknown doc mode: {mode}")


@pytest.mark.parametrize("K", [2, 3, 4])
@pytest.mark.parametrize("T", [1, 3, 10])
@pytest.mark.parametrize("silu", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("doc_mode", ["none", "packed", "packed_with_neg_tail", "non_monotonic"])
def test_conv1d_bwd_reference_f64_central_finite_diff(K, T, silu, with_bias, doc_mode):
    """Verify causal_conv1d_bwd_reference_f64 matches central finite differences (eps=1e-6) to < 1e-7."""
    seed = 20260 + K * 101 + T * 17 + int(silu) * 7 + int(with_bias) * 3 + len(doc_mode)
    rng = np.random.default_rng(seed)
    B, D = 2, 5

    x = rng.standard_normal((B, T, D)) * 0.7
    weight = rng.standard_normal((D, K)) * 0.6
    bias = rng.standard_normal((D,)) * 0.4 if with_bias else None
    dy = rng.standard_normal((B, T, D)) * 0.5
    doc_id = _make_doc_id(doc_mode, B, T)

    grads = causal_conv1d_bwd_reference_f64(
        dy, x, weight, bias=bias, silu=silu, doc_id=doc_id
    )

    eps = 1e-6

    def _loss(x_in, w_in, b_in):
        y = causal_conv1d_reference_f64(x_in, w_in, bias=b_in, silu=silu, doc_id=doc_id)
        return float(np.sum(y * dy))

    # 1. Check dx
    fd_dx = np.empty_like(x)
    for idx in np.ndindex(x.shape):
        x_p = x.copy()
        x_m = x.copy()
        x_p[idx] += eps
        x_m[idx] -= eps
        fd_dx[idx] = (_loss(x_p, weight, bias) - _loss(x_m, weight, bias)) / (2.0 * eps)
    err_dx = float(np.max(np.abs(grads["dx"] - fd_dx)))
    assert err_dx < 1e-7, f"dx FD mismatch: max_abs_err={err_dx}"

    # 2. Check dw
    fd_dw = np.empty_like(weight)
    for idx in np.ndindex(weight.shape):
        w_p = weight.copy()
        w_m = weight.copy()
        w_p[idx] += eps
        w_m[idx] -= eps
        fd_dw[idx] = (_loss(x, w_p, bias) - _loss(x, w_m, bias)) / (2.0 * eps)
    err_dw = float(np.max(np.abs(grads["dw"] - fd_dw)))
    assert err_dw < 1e-7, f"dw FD mismatch: max_abs_err={err_dw}"

    # 3. Check dbias
    if with_bias:
        assert grads["dbias"] is not None
        fd_db = np.empty_like(bias)
        for idx in np.ndindex(bias.shape):
            b_p = bias.copy()
            b_m = bias.copy()
            b_p[idx] += eps
            b_m[idx] -= eps
            fd_db[idx] = (_loss(x, weight, b_p) - _loss(x, weight, b_m)) / (2.0 * eps)
        err_db = float(np.max(np.abs(grads["dbias"] - fd_db)))
        assert err_db < 1e-7, f"dbias FD mismatch: max_abs_err={err_db}"
    else:
        assert grads["dbias"] is None


def test_conv1d_reference_doc_id_nan_isolation_and_silu_extremes():
    """Verify doc_id < 0 isolates NaNs in both fwd and bwd, and SiLU handles extreme inputs."""
    rng = np.random.default_rng(7711)
    B, T, D, K = 2, 8, 6, 4
    x = rng.standard_normal((B, T, D))
    w = rng.standard_normal((D, K))
    b = rng.standard_normal((D,))
    dy = rng.standard_normal((B, T, D))
    doc_id = np.array(
        [
            [0, 0, 0, 1, 1, -1, -1, -1],
            [0, 0, 1, 1, 1, 2, -1, -1],
        ],
        dtype=np.int32,
    )

    y_clean = causal_conv1d_reference_f64(x, w, bias=b, silu=True, doc_id=doc_id)
    g_clean = causal_conv1d_bwd_reference_f64(dy, x, w, bias=b, silu=True, doc_id=doc_id)

    # Poison masked tail positions with NaN
    x_nan = x.copy()
    dy_nan = dy.copy()
    x_nan[doc_id < 0] = np.nan
    dy_nan[doc_id < 0] = np.nan

    y_nan = causal_conv1d_reference_f64(x_nan, w, bias=b, silu=True, doc_id=doc_id)
    g_nan = causal_conv1d_bwd_reference_f64(dy_nan, x_nan, w, bias=b, silu=True, doc_id=doc_id)

    assert np.all(y_nan[doc_id < 0] == 0.0)
    assert np.all(g_nan["dx"][doc_id < 0] == 0.0)
    np.testing.assert_allclose(y_nan, y_clean, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(g_nan["dx"], g_clean["dx"], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(g_nan["dw"], g_clean["dw"], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(g_nan["dbias"], g_clean["dbias"], atol=0.0, rtol=0.0)

    # Extreme SiLU stability (large +/- finite and +/- inf)
    x_ext = np.array([[[1e4, -1e4, np.inf, -np.inf]]], dtype=np.float64)
    w_ext = np.array([[0.0, 1.0]] * 4, dtype=np.float64)
    y_ext = causal_conv1d_reference_f64(x_ext, w_ext, silu=True)
    assert y_ext[0, 0, 0] == 1e4
    assert y_ext[0, 0, 1] == 0.0
    assert np.isposinf(y_ext[0, 0, 2])
    assert y_ext[0, 0, 3] == 0.0

    g_ext = causal_conv1d_bwd_reference_f64(np.ones_like(x_ext), x_ext, w_ext, silu=True)
    assert np.isfinite(g_ext["dx"]).all()
    assert g_ext["dx"][0, 0, 0] == 1.0
    assert g_ext["dx"][0, 0, 1] == 0.0
    assert g_ext["dx"][0, 0, 2] == 1.0
    assert g_ext["dx"][0, 0, 3] == 0.0


# ---------------------------------------------------------------------------
# 4. Prefill == Recurrent Step Causality Proof (< 1e-13)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("K", [2, 3, 4])
@pytest.mark.parametrize("T", [1, 2, 4, 15])
@pytest.mark.parametrize("silu", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
def test_conv1d_prefill_equals_recurrent_step_no_reset(K, T, silu, with_bias):
    """Token-by-token causal_conv1d_step_reference_f64 matches prefill to < 1e-13."""
    rng = np.random.default_rng(30300 + K * 31 + T * 7 + int(silu) * 3 + int(with_bias))
    B, D = 3, 11
    x = rng.standard_normal((B, T, D))
    w = rng.standard_normal((D, K))
    b = rng.standard_normal((D,)) if with_bias else None

    y_prefill = causal_conv1d_reference_f64(x, w, bias=b, silu=silu)

    state = np.zeros((B, K - 1, D), dtype=np.float64)
    ys = []
    for t in range(T):
        state_before = state.copy()
        y_t, next_state = causal_conv1d_step_reference_f64(x[:, t, :], w, state, bias=b, silu=silu)
        # Verify pure reference does not mutate caller's state array
        np.testing.assert_array_equal(state, state_before)
        state = next_state
        ys.append(y_t)
    y_step = np.stack(ys, axis=1)

    max_err = float(np.max(np.abs(y_step - y_prefill)))
    assert max_err < 1e-13, f"prefill vs step mismatch: max_err={max_err}"


@pytest.mark.parametrize("K", [2, 3, 4])
@pytest.mark.parametrize("silu", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
def test_conv1d_prefill_equals_recurrent_step_with_doc_boundaries_and_nan_reset(K, silu, with_bias):
    """Mid-sequence reset_flag matches doc_id boundaries to < 1e-13 (even with NaN-poisoned stale state)."""
    rng = np.random.default_rng(40400 + K * 19 + int(silu) * 5 + int(with_bias))
    B, T, D = 3, 16, 9
    x = rng.standard_normal((B, T, D))
    w = rng.standard_normal((D, K))
    b = rng.standard_normal((D,)) if with_bias else None

    # Contiguous packed documents with distinct boundaries per batch row (including 1-token docs)
    doc_id = np.array(
        [
            [0, 0, 0, 0, 1, 2, 2, 2, 2, 2, 3, 3, 4, 4, 4, 4],
            [0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 5, 5, 6, 6, 6],
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],
        ],
        dtype=np.int32,
    )

    y_prefill = causal_conv1d_reference_f64(x, w, bias=b, silu=silu, doc_id=doc_id)

    # Start from NaN-poisoned state and reset at t=0 and whenever doc_id changes!
    state = np.full((B, K - 1, D), np.nan, dtype=np.float64)
    ys = []
    for t in range(T):
        if t == 0:
            rst = np.ones((B,), dtype=np.int32)
        else:
            rst = (doc_id[:, t] != doc_id[:, t - 1]).astype(np.int32)
            # Also poison stale state right before reset to prove NaN-safe reset
            state_in = state.copy()
            state_in[rst != 0] = np.nan
            state = state_in
        y_t, state = causal_conv1d_step_reference_f64(
            x[:, t, :], w, state, bias=b, silu=silu, reset_flag=rst
        )
        ys.append(y_t)
    y_step = np.stack(ys, axis=1)

    assert np.isfinite(y_step).all()
    assert np.isfinite(state).all()
    max_err = float(np.max(np.abs(y_step - y_prefill)))
    assert max_err < 1e-13, f"doc_id prefill vs reset_flag step mismatch: max_err={max_err}"


# ---------------------------------------------------------------------------
# 5. Pure-CPU Host Argument Validation, Aliasing & CaptureError Guards
# ---------------------------------------------------------------------------


def test_conv1d_emitter_and_reference_validation_errors():
    """Verify strict input validation in AOT spec builders and NumPy reference oracles."""
    for bad_k in (0, 1, 5, -1, True, 3.0):
        with pytest.raises((ValueError, TypeError)):
            conv1d_aot_spec("fwd", "sm_120a", kernel_size=bad_k)
        with pytest.raises((ValueError, TypeError)):
            conv1d_aot_spec("bwd_dx", "sm_120a", kernel_size=bad_k)
        with pytest.raises((ValueError, TypeError)):
            conv1d_aot_spec("bwd_dw", "sm_120a", kernel_size=bad_k)
        with pytest.raises((ValueError, TypeError)):
            conv1d_aot_spec("step", "sm_120a", kernel_size=bad_k)

    with pytest.raises(TypeError):
        conv1d_aot_spec("fwd", "sm_120a", dtype="int32")
    with pytest.raises(ValueError):
        conv1d_aot_spec("fwd", "   ")

    x = np.zeros((2, 4, 3), dtype=np.float64)
    w = np.zeros((3, 4), dtype=np.float64)
    with pytest.raises(TypeError):
        causal_conv1d_reference_f64(x, w, doc_id=np.zeros((2, 4), dtype=np.float32))
    with pytest.raises(TypeError):
        causal_conv1d_reference_f64(x, w, doc_id=np.zeros((2, 4), dtype=np.bool_))
    with pytest.raises(ValueError):
        causal_conv1d_reference_f64(x, w, doc_id=np.zeros((2, 5), dtype=np.int32))
    with pytest.raises(ValueError):
        causal_conv1d_step_reference_f64(
            np.zeros((2, 3)), w, np.zeros((2, 2, 3))  # wrong K-1
        )


def test_conv1d_host_aliasing_readonly_and_capture_guards(monkeypatch):
    """Verify aliasing, readonly, shape, dtype, and CaptureError guards purely on CPU."""
    from sleek import cuda as sleek_cuda

    # Ensure host guards run deterministically without probing live GPU device state
    monkeypatch.setattr(sleek_cuda, "is_available", lambda: False)

    x = _FakeCudaTensor((2, 8, 16), "bfloat16", ptr=0x100000)
    w = _FakeCudaTensor((16, 4), "bfloat16", ptr=0x200000)
    b = _FakeCudaTensor((16,), "float32", ptr=0x300000)
    dy = _FakeCudaTensor((2, 8, 16), "bfloat16", ptr=0x400000)
    out_alias_x = _FakeCudaTensor((2, 8, 16), "bfloat16", ptr=0x100000)
    out_ro = _FakeCudaTensor((2, 8, 16), "bfloat16", ptr=0x500000, readonly=True)
    doc_bad_dt = _FakeCudaTensor((2, 8), "float32", ptr=0x600000)

    # Readonly & aliasing & dtype guards in causal_conv1d
    with pytest.raises(RuntimeError, match="read-only"):
        causal_conv1d(x, w, bias=b, out=out_ro)
    with pytest.raises(ValueError, match="alias or overlap"):
        causal_conv1d(x, w, bias=b, out=out_alias_x)
    with pytest.raises(TypeError, match="int32"):
        causal_conv1d(x, w, doc_id=doc_bad_dt)

    # Aliasing guards in causal_conv1d_step
    x_t = _FakeCudaTensor((2, 16), "bfloat16", ptr=0x100000)
    st_alias_x = _FakeCudaTensor((2, 3, 16), "bfloat16", ptr=0x100000)
    st_ro = _FakeCudaTensor((2, 3, 16), "bfloat16", ptr=0x700000, readonly=True)
    with pytest.raises(ValueError, match="alias or overlap"):
        causal_conv1d_step(x_t, w, st_alias_x)
    with pytest.raises(RuntimeError, match="read-only"):
        causal_conv1d_step(x_t, w, st_ro)

    # Conv1dBwdWorkspace overlap and explain/nbytes checks
    dx_buf = _FakeCudaTensor((2, 8, 16), "bfloat16", ptr=0x800000)
    dw_buf = _FakeCudaTensor((16, 4), "float32", ptr=0x900000)
    db_buf = _FakeCudaTensor((16,), "float32", ptr=0xA00000)
    bws = Conv1dBwdWorkspace(
        batch_size=2,
        seq_len=8,
        channels=16,
        kernel_size=4,
        x_dtype="bfloat16",
        has_bias=True,
        dx=dx_buf,
        dw=dw_buf,
        dbias=db_buf,
    )
    assert bws.nbytes == (2 * 8 * 16 * 2) + (16 * 4 * 4) + (16 * 4)
    assert "Conv1dBwdWorkspace(" in repr(bws)

    # Workspace aliasing with input x rejected in causal_conv1d_bwd
    bws_bad = Conv1dBwdWorkspace(
        batch_size=2,
        seq_len=8,
        channels=16,
        kernel_size=4,
        x_dtype="bfloat16",
        has_bias=False,
        dx=out_alias_x,
        dw=dw_buf,
    )
    with pytest.raises(ValueError, match="alias or overlap"):
        causal_conv1d_bwd(dy, x, w, bwd_workspace=bws_bad)

    # CaptureError guards when _capture.depth > 0
    monkeypatch.setattr(_capture, "depth", 1)
    with pytest.raises(CaptureError, match="pre-allocated"):
        causal_conv1d(x, w, bias=b)
    with pytest.raises(CaptureError, match="pre-allocated"):
        causal_conv1d_bwd(dy, x, w, bias=b)
    st_ok = _FakeCudaTensor((2, 3, 16), "bfloat16", ptr=0xB00000)
    with pytest.raises(CaptureError, match="pre-allocated"):
        causal_conv1d_step(x_t, w, st_ok, bias=b)
    with pytest.raises(CaptureError, match="CUDA Graph capture"):
        Conv1dBwdWorkspace.allocate(2, 8, 16, 4, x_dtype="bfloat16", has_bias=True)


# ---------------------------------------------------------------------------
# 6. Workstream 1: Zero-Copy conv_state_in & In-Place Extract State Audit
# ---------------------------------------------------------------------------


@pytest.mark.compile
@pytest.mark.parametrize("target", _ALL_6_TARGETS)
def test_conv1d_state_in_zero_spills_and_lint_all_6_targets(target):
    """Verify 0 B spills, fence_lint, and pdl_lint across all 6 Blackwell targets for state_in + extract_state."""
    labeled_specs: list[tuple[str, dict[str, object]]] = []

    # High-register-pressure vec2 + bias + K=4 across 16-bit x_dt and all st_dt (incl. float32)
    for x_dt in ("bfloat16", "float16"):
        for st_dt in ("bfloat16", "float16", "float32"):
            labeled_specs.append(
                (
                    f"fwd_k4_v2_bias_{x_dt}_si{st_dt}",
                    conv1d_aot_spec(
                        "fwd",
                        target,
                        kernel_size=4,
                        dtype=x_dt,
                        has_bias=True,
                        silu=True,
                        has_state_in=True,
                        state_in_dtype=st_dt,
                        vec2=True,
                    ),
                )
            )

    # Full K in {2, 3, 4}, vec2 in {False, True}, has_bias in {False, True}, float32 & bfloat16 coverage
    for K in (2, 3, 4):
        for vec2 in (False, True):
            labeled_specs.append(
                (
                    f"fwd_k{K}_v{int(vec2)}_bf16_nobias",
                    conv1d_aot_spec(
                        "fwd",
                        target,
                        kernel_size=K,
                        dtype="bfloat16",
                        has_bias=False,
                        silu=True,
                        has_state_in=True,
                        state_in_dtype="bfloat16",
                        vec2=vec2,
                    ),
                )
            )
            labeled_specs.append(
                (
                    f"fwd_k{K}_v{int(vec2)}_f32_bias",
                    conv1d_aot_spec(
                        "fwd",
                        target,
                        kernel_size=K,
                        dtype="float32",
                        has_bias=True,
                        silu=True,
                        has_state_in=True,
                        state_in_dtype="float32",
                        vec2=vec2,
                    ),
                )
            )

    # Mixed float32 x + 16-bit state_in
    labeled_specs.append(
        (
            "fwd_k4_v2_f32_sibf16",
            conv1d_aot_spec(
                "fwd",
                target,
                kernel_size=4,
                dtype="float32",
                has_bias=True,
                silu=True,
                has_state_in=True,
                state_in_dtype="bfloat16",
                vec2=True,
            ),
        )
    )

    # extract_state with has_state_in=True (same-dtype fast paths + mixed dtype conversion)
    for x_dt, st_dt, st_in_dt in (
        ("bfloat16", "bfloat16", "bfloat16"),
        ("float16", "float16", "float16"),
        ("float32", "float32", "float32"),
        ("bfloat16", "float32", "float32"),
        ("bfloat16", "bfloat16", "float32"),
        ("float16", "float32", "bfloat16"),
    ):
        labeled_specs.append(
            (
                f"extract_state_{x_dt}_st{st_dt}_si{st_in_dt}",
                conv1d_aot_spec(
                    "extract_state",
                    target,
                    dtype=x_dt,
                    state_dtype=st_dt,
                    has_state_in=True,
                    state_in_dtype=st_in_dt,
                    pdl=True,
                ),
            )
        )

    arts = precompile_ssm_kernels(specs=[sp for _, sp in labeled_specs])
    for (label, _sp), art in zip(labeled_specs, arts, strict=True):
        assert isinstance(art.stack_bytes, int) and not isinstance(art.stack_bytes, bool) and art.stack_bytes == 0, (
            target,
            label,
            art.stack_bytes,
        )
        ptx = dsl_ptx_for(art)
        assert ".version " in ptx, (target, label)
        assert f".target {target}" in ptx, (target, label)
        assert "atom." not in ptx, (target, label)
        assert "cutlass" not in ptx.lower(), (target, label)
        pdl = sleek_ptx.pdl_lint_text(ptx)
        assert pdl["verdict"] == "pass" and pdl["entry_wait_ok"], (target, label, pdl)
        reps = sleek_ptx.lint_text(ptx)
        assert sleek_ptx.verdict(reps) in ("pass", "vacuous"), (target, label, sleek_ptx.reasons(reps))
        cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        assert len(cubin) > 0
        sb = stats["stack_bytes"]
        assert isinstance(sb, int) and not isinstance(sb, bool) and sb == 0, (target, label, stats)
        assert stats["spill_stores"] == 0, (target, label, stats)
        assert stats["spill_loads"] == 0, (target, label, stats)


def test_conv1d_state_in_aot_specs_and_list_inventory():
    """Verify AOT spec canonicalization, validation, doc_id rejection, and list_ssm_aot_specs coverage."""
    from sleek.ssm._conv1d_cute import make_causal_conv1d_fwd_kernel

    # Varlen doc_id + state_in / extract_state specs are now supported with distinct export names
    sp_doc_si = conv1d_aot_spec("fwd", "sm_120a", has_doc_id=True, has_state_in=True)
    assert "_doc_si" in sp_doc_si["name"]
    assert sp_doc_si["factory_kwargs"]["has_doc_id"] is True
    assert sp_doc_si["factory_kwargs"]["has_state_in"] is True
    _launch_ds, _fake_ds, meta_ds = make_causal_conv1d_fwd_kernel(has_doc_id=True, has_state_in=True)
    assert meta_ds["has_doc_id"] is True and meta_ds["has_state_in"] is True
    assert len(_fake_ds) == 16  # 15 user args + CUstream
    sp_ext_doc = conv1d_aot_spec("extract_state", "sm_120a", dtype="bfloat16", has_doc_id=True, has_state_in=True)
    assert "_doc_si" in sp_ext_doc["name"]
    assert sp_ext_doc["factory_kwargs"]["has_doc_id"] is True

    # Validate state_in_dtype even when has_state_in=False
    with pytest.raises(TypeError, match="state_in_dtype"):
        conv1d_aot_spec("fwd", "sm_120a", has_state_in=False, state_in_dtype="int32")
    with pytest.raises(TypeError, match="state_in_dtype"):
        conv1d_aot_spec("extract_state", "sm_120a", has_state_in=False, state_in_dtype="int32")

    # Canonicalization when has_state_in=False matches state_in_dtype=None
    sp_fwd_a = conv1d_aot_spec("fwd", "sm_120a", dtype="bfloat16", has_state_in=False, state_in_dtype="float32")
    sp_fwd_b = conv1d_aot_spec("fwd", "sm_120a", dtype="bfloat16", has_state_in=False)
    assert sp_fwd_a["name"] == sp_fwd_b["name"]
    assert sp_fwd_a["factory_kwargs"] == sp_fwd_b["factory_kwargs"]
    assert "_sifloat" not in sp_fwd_a["name"] and "_sibfloat" not in sp_fwd_a["name"]

    sp_ext_a = conv1d_aot_spec(
        "extract_state", "sm_120a", dtype="bfloat16", state_dtype="float16", has_state_in=False, state_in_dtype="float32"
    )
    sp_ext_b = conv1d_aot_spec("extract_state", "sm_120a", dtype="bfloat16", state_dtype="float16", has_state_in=False)
    assert sp_ext_a["name"] == sp_ext_b["name"]
    assert sp_ext_a["factory_kwargs"] == sp_ext_b["factory_kwargs"]
    assert "_si" not in sp_ext_a["name"]

    # Distinct _si{eff_st_in_dt} suffix when has_state_in=True
    sp_fwd_si = conv1d_aot_spec("fwd", "sm_120a", dtype="bfloat16", has_state_in=True, state_in_dtype="float32")
    assert "_sifloat32" in sp_fwd_si["name"]
    sp_ext_si = conv1d_aot_spec("extract_state", "sm_120a", dtype="bfloat16", has_state_in=True)
    assert "_sibfloat16" in sp_ext_si["name"]
    assert sp_ext_si["name"] != conv1d_aot_spec("extract_state", "sm_120a", dtype="bfloat16")["name"]

    # list_ssm_aot_specs includes fwd(has_bias=False, has_state_in=True, vec2 in {False, True}) + extract_state(has_state_in=True)
    conv_specs = list_ssm_aot_specs("sm_120a", pdl=True, families=("conv1d",))
    conv_names = {sp["name"] for sp in conv_specs}
    for v2 in (False, True):
        want_fwd = conv1d_aot_spec(
            "fwd",
            "sm_120a",
            kernel_size=4,
            dtype="bfloat16",
            has_bias=False,
            silu=True,
            has_state_in=True,
            vec2=v2,
            pdl=True,
        )
        assert want_fwd["name"] in conv_names
    want_ext = conv1d_aot_spec("extract_state", "sm_120a", dtype="bfloat16", has_state_in=True, pdl=True)
    assert want_ext["name"] in conv_names
    step_names = {sp["name"] for sp in list_ssm_aot_specs("sm_120a", pdl=True, families=("step",))}
    assert want_ext["name"] in step_names


@pytest.mark.parametrize("K", [2, 3, 4])
@pytest.mark.parametrize("B", [1, 3])
@pytest.mark.parametrize("silu", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
def test_conv1d_reference_f64_state_in_chunked_parity(K, B, silu, with_bias):
    """Chunked causal_conv1d_reference_f64 with T < K - 1 splits matches single-shot & step to < 1e-13."""
    rng = np.random.default_rng(50500 + K * 41 + B * 13 + int(silu) * 5 + int(with_bias))
    splits = [1, 1, 2, 1, 3, 7, 1, 9]
    T = sum(splits)
    D = 7
    x = rng.standard_normal((B, T, D))
    w = rng.standard_normal((D, K))
    b = rng.standard_normal((D,)) if with_bias else None

    y_full, st_full = causal_conv1d_reference_f64(x, w, bias=b, silu=silu, return_final_state=True)

    # Chunked with state carry-over (also exercise 2D state_in when B == 1)
    st = np.zeros((B, K - 1, D), dtype=np.float64)
    ys = []
    pos = 0
    for i, slen in enumerate(splits):
        st_arg = st[0] if (B == 1 and (i % 2 == 1)) else st
        yc, st = causal_conv1d_reference_f64(
            x[:, pos : pos + slen, :],
            w,
            bias=b,
            silu=silu,
            conv_state_in=st_arg,
            return_final_state=True,
        )
        ys.append(yc)
        pos += slen
    y_chunked = np.concatenate(ys, axis=1)
    assert float(np.max(np.abs(y_chunked - y_full))) < 1e-13
    assert float(np.max(np.abs(st - st_full))) < 1e-13

    # Verify against token-by-token step oracle
    st_step = np.zeros((B, K - 1, D), dtype=np.float64)
    ys_step = []
    for t in range(T):
        yt, st_step = causal_conv1d_step_reference_f64(x[:, t, :], w, st_step, bias=b, silu=silu)
        ys_step.append(yt)
    assert float(np.max(np.abs(np.stack(ys_step, axis=1) - y_full))) < 1e-13
    assert float(np.max(np.abs(st_step - st_full))) < 1e-13


def test_conv1d_reference_f64_state_in_validation_and_k1():
    """Verify doc_id rejections, 2D shape checks, and K=1 edge case in causal_conv1d_reference_f64."""
    x = np.ones((2, 4, 3), dtype=np.float64)
    w = np.ones((3, 4), dtype=np.float64)
    doc = np.zeros((2, 4), dtype=np.int32)
    st = np.zeros((2, 3, 3), dtype=np.float64)

    # Sharper doc_id + conv_state guards (invalid doc_slot_ids dtype/shape/OOB, non-unique slots)
    with pytest.raises(ValueError, match="doc_slot_ids requires"):
        causal_conv1d_reference_f64(x, w, doc_slot_ids=np.array([0], dtype=np.int32), conv_state_in=st)
    with pytest.raises(TypeError, match="doc_slot_ids"):
        causal_conv1d_reference_f64(
            x, w, doc_id=doc, doc_slot_ids=np.array([0.0], dtype=np.float32), conv_state_in=st
        )
    with pytest.raises(ValueError, match="doc_slot_ids"):
        causal_conv1d_reference_f64(
            x, w, doc_id=doc, doc_slot_ids=np.zeros((1, 1), dtype=np.int32), conv_state_in=st
        )
    with pytest.raises(ValueError, match="out of bounds"):
        causal_conv1d_reference_f64(
            x, w, doc_id=doc, doc_slot_ids=np.array([2], dtype=np.int32), conv_state_in=st
        )
    with pytest.raises(ValueError, match="duplicate active slot"):
        causal_conv1d_reference_f64(x, w, doc_id=doc, conv_state_in=st)
    with pytest.raises(ValueError, match="conv_state_in"):
        causal_conv1d_reference_f64(x, w, conv_state_in=np.zeros((3, 3), dtype=np.float64))

    # K=1 must return empty (B, 0, D) state cleanly (no -(K-1) == -0 slice bug)
    w1 = np.full((3, 1), 2.0, dtype=np.float64)
    y1, st1 = causal_conv1d_reference_f64(x, w1, silu=False, return_final_state=True)
    assert y1.shape == (2, 4, 3)
    assert st1.shape == (2, 0, 3)
    np.testing.assert_allclose(y1, 2.0)


def test_conv1d_state_in_host_guards_atomic_capture_and_torch_hook(monkeypatch):
    """Verify state_in aliasing/bounds/K-inference, atomic capture resolution, and torch stream hook on CPU."""
    from types import SimpleNamespace

    from sleek import cuda as sleek_cuda

    monkeypatch.setattr(sleek_cuda, "is_available", lambda: False)

    x1 = _FakeCudaTensor((1, 4, 16), "bfloat16", ptr=0x100000)
    w = _FakeCudaTensor((16, 4), "bfloat16", ptr=0x200000)
    out1 = _FakeCudaTensor((1, 4, 16), "bfloat16", ptr=0x300000)
    doc1 = _FakeCudaTensor((1, 4), "int32", ptr=0x400000)
    st_3d = _FakeCudaTensor((1, 3, 16), "bfloat16", ptr=0x500000)
    st_2d_same = _FakeCudaTensor((3, 16), "bfloat16", ptr=0x500000)
    st_part = _FakeCudaTensor((1, 3, 16), "bfloat16", ptr=0x500010)
    st_f16_same = _FakeCudaTensor((1, 3, 16), "float16", ptr=0x500000)
    st_ro = _FakeCudaTensor((1, 3, 16), "bfloat16", ptr=0x500000, readonly=True)

    # Sharper doc_id + conv_state host guards (doc_slot_ids without doc_id, dtype/shape, pool mismatch, overlap)
    ds_ok = _FakeCudaTensor((2,), "int32", ptr=0x410000)
    ds_bad_dt = _FakeCudaTensor((2,), "float32", ptr=0x410000)
    ds_bad_sh = _FakeCudaTensor((2, 1), "int32", ptr=0x410000)
    st_pool2 = _FakeCudaTensor((2, 3, 16), "bfloat16", ptr=0x510000)
    ds_ov_out = _FakeCudaTensor((2,), "int32", ptr=0x300000)
    with pytest.raises(ValueError, match="doc_slot_ids requires doc_id"):
        causal_conv1d(x1, w, doc_slot_ids=ds_ok, conv_state_in=st_3d, out=out1)
    with pytest.raises(ValueError, match="doc_slot_ids requires conv_state"):
        causal_conv1d(x1, w, doc_id=doc1, doc_slot_ids=ds_ok, out=out1)
    with pytest.raises(TypeError, match="doc_slot_ids"):
        causal_conv1d(x1, w, doc_id=doc1, doc_slot_ids=ds_bad_dt, conv_state_in=st_3d, out=out1)
    with pytest.raises(ValueError, match="doc_slot_ids"):
        causal_conv1d(x1, w, doc_id=doc1, doc_slot_ids=ds_bad_sh, conv_state_in=st_3d, out=out1)
    with pytest.raises(ValueError, match="num_slots"):
        causal_conv1d(x1, w, doc_id=doc1, conv_state_in=st_3d, conv_state_out=st_pool2, out=out1)
    with pytest.raises(ValueError, match="alias or overlap"):
        causal_conv1d(x1, w, doc_id=doc1, doc_slot_ids=ds_ov_out, conv_state_in=st_3d, out=out1)
    # Reject out overlapping conv_state_in
    out_alias_st = _FakeCudaTensor((1, 4, 16), "bfloat16", ptr=0x500000)
    with pytest.raises(ValueError, match="alias or overlap"):
        causal_conv1d(x1, w, conv_state_in=st_3d, out=out_alias_st)
    # Reject partial overlap or dtype mismatch between conv_state_in and conv_state_out
    with pytest.raises(ValueError, match="alias or overlap"):
        causal_conv1d(x1, w, conv_state_in=st_3d, conv_state_out=st_part, out=out1)
    with pytest.raises(ValueError, match="alias or overlap"):
        causal_conv1d(x1, w, conv_state_in=st_3d, conv_state_out=st_f16_same, out=out1)
    # Reject read-only conv_state_out even when aliasing conv_state_in
    with pytest.raises(RuntimeError, match="read-only"):
        causal_conv1d(x1, w, conv_state_in=st_3d, conv_state_out=st_ro, out=out1)

    # _is_same_state_buffer allows (1, K-1, D) vs (K-1, D) same-dtype views
    assert _conv1d._is_same_state_buffer(st_3d, st_2d_same)
    assert not _conv1d._is_same_state_buffer(st_3d, st_part)
    assert not _conv1d._is_same_state_buffer(st_3d, st_f16_same)

    # extract_state: T > 0x7FFFFFFF and D > 0x7FFFFFFF rejected
    with pytest.raises(ValueError, match="seq_len"):
        causal_conv1d_extract_state(
            _FakeCudaTensor((1, 0x80000000, 16), "bfloat16", ptr=0x100000), kernel_size=4
        )
    with pytest.raises(ValueError, match="channels"):
        causal_conv1d_extract_state(
            _FakeCudaTensor((1, 4, 0x80000000), "bfloat16", ptr=0x100000), kernel_size=4
        )
    # extract_state: partial overlap and dtype mismatch rejected
    with pytest.raises(ValueError, match="overlap"):
        causal_conv1d_extract_state(x1, st_part, conv_state_in=st_3d)
    with pytest.raises(ValueError, match="overlap"):
        causal_conv1d_extract_state(x1, st_f16_same, conv_state_in=st_3d)

    # extract_state: infers K from conv_state_in when both kernel_size and conv_state are None
    launched_ext: list[tuple[object, ...]] = []

    class _MockLauncher:
        def launch(self, sh, *args, keep_tensors=()):
            launched_ext.append((sh, args, keep_tensors))

    st_f32 = _FakeCudaTensor((1, 2, 16), "float32", ptr=0x600000)  # K - 1 == 2 -> K == 3
    alloc_calls: list[tuple[object, ...]] = []

    def _fake_alloc_like(ref, shape, dtype):
        alloc_calls.append((ref, shape, dtype))
        return _FakeCudaTensor(shape, dtype, ptr=0x700000)

    monkeypatch.setattr(_conv1d, "alloc_like", _fake_alloc_like)
    monkeypatch.setattr(_conv1d, "_get_extract_state_kernel", lambda *a, **kw: _MockLauncher())
    monkeypatch.setattr(_conv1d, "resolve_target", lambda t: "sm_120a")
    out_st = causal_conv1d_extract_state(x1, conv_state_in=st_f32)
    assert out_st.shape == (1, 2, 16) and out_st.dtype == "float32"
    assert alloc_calls[-1][1:] == ((1, 2, 16), "float32")
    assert launched_ext[-1][1][6] == 2  # Km1 == 2
    assert launched_ext[-1][2] == (x1, st_f32, out_st)

    # Atomic pre-Stage-1 capture guard: if Stage 2 raises CaptureError, Stage 1 is NEVER launched
    fwd_launched: list[int] = []

    class _MockFwd:
        def launch(self, *a, **kw):
            fwd_launched.append(1)

    def _raise_capture(*a, **kw):
        raise CaptureError("cold extract_state")

    monkeypatch.setattr(_conv1d, "_get_fwd_kernel", lambda *a, **kw: _MockFwd())
    monkeypatch.setattr(_conv1d, "_get_extract_state_kernel", _raise_capture)
    monkeypatch.setattr(_capture, "depth", 1)
    with pytest.raises(CaptureError, match="cold extract_state"):
        causal_conv1d(x1, w, conv_state_in=st_3d, conv_state_out=st_2d_same, out=out1)
    assert fwd_launched == []

    # _Conv1dAotLauncher.launch torch stream recording hook (mocked without importing real torch)
    recorded: list[tuple[object, ...]] = []

    class _FakeTorchTensor:
        __module__ = "torch"
        is_cuda = True
        device = "cuda:0"

        def data_ptr(self):
            return 0x800000

    fake_torch_mod = SimpleNamespace(Tensor=_FakeTorchTensor)
    monkeypatch.setitem(sys.modules, "torch", fake_torch_mod)
    monkeypatch.setattr(_conv1d, "_record_torch_tensors_stream", lambda ts, sh, dev: recorded.append((ts, sh, dev)))
    monkeypatch.setattr(_capture, "depth", 0)

    art = SimpleNamespace(name="mock_conv1d", target="sm_120a")
    cobj = SimpleNamespace(params=["uint64_t x", "cudaStream_t stream"], entry=lambda addr, n: None)
    launcher = _conv1d._Conv1dAotLauncher(art, cobj)  # type: ignore[arg-type]
    ft = _FakeTorchTensor()
    launcher.launch(0x1234, 0x800000, keep_tensors=(ft, ft, None, x1))
    assert len(recorded) == 1
    assert recorded[0][0] == (ft,)
    assert recorded[0][1] == 0x1234
    assert recorded[0][2] == "cuda:0"

    # MINOR-2: B == 1 shape error messages include both 3-D and 2-D shapes
    bad_st = _FakeCudaTensor((1, 2, 16), "bfloat16", ptr=0x900000)
    with pytest.raises(ValueError, match=r"\(1, 3, 16\) or \(3, 16\)"):
        causal_conv1d(x1, w, conv_state_in=bad_st, out=out1)
    with pytest.raises(ValueError, match=r"\(1, 3, 16\) or \(3, 16\)"):
        causal_conv1d(x1, w, conv_state_out=bad_st, out=out1)
    with pytest.raises(ValueError, match=r"\(1, 3, 16\) or \(3, 16\)"):
        causal_conv1d_extract_state(x1, conv_state_in=bad_st, kernel_size=4)
    with pytest.raises(ValueError, match=r"\(1, 3, 16\) or \(3, 16\)"):
        causal_conv1d_extract_state(x1, bad_st, kernel_size=4)


def test_conv1d_pointer_alignment_guards_all_entrypoints(monkeypatch):
    """HIGH-1: Verify natural element alignment guards across all _conv1d.py entry points on CPU."""
    from sleek import cuda as sleek_cuda
    from sleek.ssm._conv1d import (
        causal_conv1d_l2norm_step,
        copy_col_slice,
        l2_normalize_strided,
    )

    monkeypatch.setattr(sleek_cuda, "is_available", lambda: False)

    # 1. causal_conv1d: misaligned x, weight, bias, doc_id, conv_state_in, conv_state_out, out
    x = _FakeCudaTensor((2, 8, 16), "bfloat16", ptr=0x100000)
    w = _FakeCudaTensor((16, 4), "bfloat16", ptr=0x200000)
    b_f32 = _FakeCudaTensor((16,), "float32", ptr=0x300000)
    st_in = _FakeCudaTensor((2, 3, 16), "bfloat16", ptr=0x500000)
    st_out = _FakeCudaTensor((2, 3, 16), "bfloat16", ptr=0x600000)
    out = _FakeCudaTensor((2, 8, 16), "bfloat16", ptr=0x700000)

    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d(_FakeCudaTensor((2, 8, 16), "bfloat16", ptr=0x100001), w, out=out)
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d(_FakeCudaTensor((2, 8, 16), "float32", ptr=0x100002), w)
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d(x, _FakeCudaTensor((16, 4), "bfloat16", ptr=0x200001), out=out)
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d(x, _FakeCudaTensor((16, 4), "float32", ptr=0x200002), out=out)
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d(x, w, bias=_FakeCudaTensor((16,), "bfloat16", ptr=0x300001), out=out)
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d(x, w, bias=_FakeCudaTensor((16,), "float32", ptr=0x300002), out=out)
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d(x, w, doc_id=_FakeCudaTensor((2, 8), "int32", ptr=0x400002), out=out)
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d(x, w, conv_state_in=_FakeCudaTensor((2, 3, 16), "bfloat16", ptr=0x500001), out=out)
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d(x, w, conv_state_in=_FakeCudaTensor((2, 3, 16), "float32", ptr=0x500002), out=out)
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d(x, w, conv_state_out=_FakeCudaTensor((2, 3, 16), "bfloat16", ptr=0x600001), out=out)
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d(x, w, conv_state_out=_FakeCudaTensor((2, 3, 16), "float32", ptr=0x600002), out=out)
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d(x, w, out=_FakeCudaTensor((2, 8, 16), "bfloat16", ptr=0x700001))

    # 2B-aligned BF16 conv_state_in MUST stay valid and force vec2=False fallback cleanly!
    seen_vec2: list[bool] = []

    class _MockRunner:
        def launch(self, *args, **kwargs):
            pass

    def _mock_get_fwd(*args, **kwargs):
        seen_vec2.append(bool(kwargs.get("vec2", False)))
        return _MockRunner()

    monkeypatch.setattr(_conv1d, "_get_fwd_kernel", _mock_get_fwd)
    monkeypatch.setattr(_conv1d, "_get_extract_state_kernel", lambda *a, **kw: _MockRunner())
    monkeypatch.setattr(_conv1d, "resolve_target", lambda t: "sm_120a")
    st_in_2b = _FakeCudaTensor((2, 3, 16), "bfloat16", ptr=0x500002)
    causal_conv1d(x, w, conv_state_in=st_in_2b, out=out)
    assert seen_vec2 == [False]

    # 2. causal_conv1d_extract_state: misaligned x, conv_state_in, conv_state; 0-numel odd ptr skipped
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d_extract_state(_FakeCudaTensor((2, 8, 16), "bfloat16", ptr=0x100001), st_out)
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d_extract_state(x, st_out, conv_state_in=_FakeCudaTensor((2, 3, 16), "float32", ptr=0x500002))
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d_extract_state(x, _FakeCudaTensor((2, 3, 16), "bfloat16", ptr=0x600001))
    # 0-numel x with odd pointer (T=0) must NOT raise alignment error
    x_empty_odd = _FakeCudaTensor((2, 0, 16), "bfloat16", ptr=0x100001)
    causal_conv1d_extract_state(x_empty_odd, st_out, conv_state_in=st_in)

    # 3. Conv1dBwdWorkspace.validate: misaligned dx, dw, dbias, dw_part, db_part
    dx_ok = _FakeCudaTensor((2, 8, 16), "bfloat16", ptr=0x800000)
    dw_ok = _FakeCudaTensor((16, 4), "float32", ptr=0x900000)
    db_ok = _FakeCudaTensor((16,), "float32", ptr=0xA00000)
    dwp_ok = _FakeCudaTensor((2, 4, 16), "float32", ptr=0xB00000)
    dbp_ok = _FakeCudaTensor((2, 16), "float32", ptr=0xC00000)
    bws_kw = dict(
        batch_size=2,
        seq_len=8,
        channels=16,
        kernel_size=4,
        x_dtype="bfloat16",
        has_bias=True,
        dx=dx_ok,
        dw=dw_ok,
        dbias=db_ok,
        dw_part=dwp_ok,
        db_part=dbp_ok,
    )
    for field, bad_buf in (
        ("dx", _FakeCudaTensor((2, 8, 16), "bfloat16", ptr=0x800001)),
        ("dw", _FakeCudaTensor((16, 4), "float32", ptr=0x900002)),
        ("dbias", _FakeCudaTensor((16,), "float32", ptr=0xA00002)),
        ("dw_part", _FakeCudaTensor((2, 4, 16), "float32", ptr=0xB00002)),
        ("db_part", _FakeCudaTensor((2, 16), "float32", ptr=0xC00002)),
    ):
        kw_bad = dict(bws_kw)
        kw_bad[field] = bad_buf
        with pytest.raises(ValueError, match="aligned"):
            Conv1dBwdWorkspace(**kw_bad)  # type: ignore[arg-type]

    # 4. causal_conv1d_bwd: misaligned x, dy, weight, bias, doc_id
    dy = _FakeCudaTensor((2, 8, 16), "bfloat16", ptr=0xD00000)
    bws_ok = Conv1dBwdWorkspace(**bws_kw)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d_bwd(dy, _FakeCudaTensor((2, 8, 16), "bfloat16", ptr=0x100001), w, b_f32, bwd_workspace=bws_ok)
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d_bwd(_FakeCudaTensor((2, 8, 16), "bfloat16", ptr=0xD00001), x, w, b_f32, bwd_workspace=bws_ok)
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d_bwd(dy, x, _FakeCudaTensor((16, 4), "float32", ptr=0x200002), b_f32, bwd_workspace=bws_ok)
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d_bwd(dy, x, w, _FakeCudaTensor((16,), "float32", ptr=0x300002), bwd_workspace=bws_ok)
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d_bwd(
            dy, x, w, b_f32, doc_id=_FakeCudaTensor((2, 8), "int32", ptr=0x400002), bwd_workspace=bws_ok
        )

    # 5. causal_conv1d_step: misaligned x_t, weight, conv_state, bias, reset_flag, out
    x_t = _FakeCudaTensor((2, 16), "bfloat16", ptr=0x100000)
    rst = _FakeCudaTensor((2,), "int32", ptr=0x400000)
    out_step = _FakeCudaTensor((2, 16), "bfloat16", ptr=0x700000)
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d_step(_FakeCudaTensor((2, 16), "bfloat16", ptr=0x100001), w, st_in, out=out_step)
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d_step(x_t, _FakeCudaTensor((16, 4), "bfloat16", ptr=0x200001), st_in, out=out_step)
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d_step(x_t, w, _FakeCudaTensor((2, 3, 16), "float32", ptr=0x500002), out=out_step)
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d_step(x_t, w, st_in, bias=_FakeCudaTensor((16,), "float32", ptr=0x300002), out=out_step)
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d_step(
            x_t, w, st_in, reset_flag=_FakeCudaTensor((2,), "int32", ptr=0x400002), out=out_step
        )
    with pytest.raises(ValueError, match="aligned"):
        causal_conv1d_step(x_t, w, st_in, reset_flag=rst, out=_FakeCudaTensor((2, 16), "bfloat16", ptr=0x700001))

    # 6. causal_conv1d_l2norm_step: K==3 conv_w 2B + vkq_in, conv_state, v_out, k_out, q_out
    vkq = _FakeCudaTensor((2, 192), "bfloat16", ptr=0x100000)
    cw3 = _FakeCudaTensor((192, 3), "bfloat16", ptr=0x200000)
    cst3 = _FakeCudaTensor((2, 2, 192), "bfloat16", ptr=0x300000)
    v_o = _FakeCudaTensor((2, 64), "bfloat16", ptr=0x400000)
    k_o = _FakeCudaTensor((2, 64), "bfloat16", ptr=0x500000)
    q_o = _FakeCudaTensor((2, 64), "bfloat16", ptr=0x600000)
    for bad_args in (
        (_FakeCudaTensor((2, 192), "bfloat16", ptr=0x100001), cw3, cst3, v_o, k_o, q_o),
        (vkq, _FakeCudaTensor((192, 3), "bfloat16", ptr=0x200001), cst3, v_o, k_o, q_o),
        (vkq, cw3, _FakeCudaTensor((2, 2, 192), "bfloat16", ptr=0x300001), v_o, k_o, q_o),
        (vkq, cw3, cst3, _FakeCudaTensor((2, 64), "bfloat16", ptr=0x400001), k_o, q_o),
        (vkq, cw3, cst3, v_o, _FakeCudaTensor((2, 64), "bfloat16", ptr=0x500001), q_o),
        (vkq, cw3, cst3, v_o, k_o, _FakeCudaTensor((2, 64), "bfloat16", ptr=0x600001)),
    ):
        with pytest.raises(ValueError, match="aligned"):
            causal_conv1d_l2norm_step(*bad_args, dk=64)

    # 7. l2_normalize_strided: misaligned src, dst (bf16 1B & fp32 2B) + 0-numel skip
    src_l2 = _FakeCudaTensor((2, 64), "bfloat16", ptr=0x100000)
    dst_l2 = _FakeCudaTensor((2, 1, 64), "bfloat16", ptr=0x200000)
    with pytest.raises(ValueError, match="aligned"):
        l2_normalize_strided(_FakeCudaTensor((2, 64), "bfloat16", ptr=0x100001), dst_l2, num_heads=1, head_dim=64)
    with pytest.raises(ValueError, match="aligned"):
        l2_normalize_strided(
            _FakeCudaTensor((2, 64), "float32", ptr=0x100002), num_heads=1, head_dim=64
        )
    with pytest.raises(ValueError, match="aligned"):
        l2_normalize_strided(
            src_l2, _FakeCudaTensor((2, 1, 64), "bfloat16", ptr=0x200001), num_heads=1, head_dim=64
        )
    with pytest.raises(ValueError, match="aligned"):
        l2_normalize_strided(
            src_l2, _FakeCudaTensor((2, 1, 64), "float32", ptr=0x200002), num_heads=1, head_dim=64
        )
    # 0-numel M=0 with odd pointers must skip alignment check cleanly
    l2_normalize_strided(
        _FakeCudaTensor((0, 64), "bfloat16", ptr=0x100001),
        _FakeCudaTensor((0, 1, 64), "bfloat16", ptr=0x200001),
        num_heads=1,
        head_dim=64,
    )

    # 8. copy_col_slice: misaligned src, dst (bf16 1B & fp32 2B) + 0-numel skip
    src_cp = _FakeCudaTensor((2, 64), "bfloat16", ptr=0x100000)
    dst_cp = _FakeCudaTensor((2, 32), "bfloat16", ptr=0x200000)
    with pytest.raises(ValueError, match="aligned"):
        copy_col_slice(_FakeCudaTensor((2, 64), "bfloat16", ptr=0x100001), dst_cp, col_offset=0, width=32)
    with pytest.raises(ValueError, match="aligned"):
        copy_col_slice(_FakeCudaTensor((2, 64), "float32", ptr=0x100002), col_offset=0, width=32)
    with pytest.raises(ValueError, match="aligned"):
        copy_col_slice(src_cp, _FakeCudaTensor((2, 32), "bfloat16", ptr=0x200001), col_offset=0, width=32)
    with pytest.raises(ValueError, match="aligned"):
        copy_col_slice(
            _FakeCudaTensor((2, 64), "float32", ptr=0x100000),
            _FakeCudaTensor((2, 32), "float32", ptr=0x200002),
            col_offset=0,
            width=32,
        )
    # 0-numel width=0 with odd dst pointer must skip alignment check cleanly
    copy_col_slice(
        src_cp,
        _FakeCudaTensor((2, 0), "bfloat16", ptr=0x200001),
        col_offset=0,
        width=0,
    )


def test_conv1d_launcher_abi_guard_and_offline_stale_index_rejection(tmp_path, monkeypatch):
    """MEDIUM-1: Verify C-ABI param type validation & pure-CPU SLEEK_AOT_OFFLINE=1 stale entry rejection."""
    import json
    from types import SimpleNamespace

    from sleek import _aot
    from sleek.dsl._device.compile import cute_ext_compile_disabled, divmod_semantics

    # --- Part A: _Conv1dAotLauncher & _get_runner C-ABI parameter type validation ---
    old_ext_params = [
        "uint64_t x_ptr",
        "uint64_t state_ptr",
        "uint32_t B",
        "uint32_t T",
        "uint32_t D",
        "uint32_t Km1",
        "int32_t grid_x",
        "int32_t grid_y",
        "int32_t grid_z",
        "cudaStream_t stream",
    ]
    new_ext_params = [
        "uint64_t x_ptr",
        "uint64_t state_in_ptr",
        "uint64_t state_ptr",
        "uint32_t B",
        "uint32_t T",
        "uint32_t D",
        "uint32_t Km1",
        "int32_t grid_x",
        "int32_t grid_z",
        "cudaStream_t stream",
    ]
    old_fwd_params = [
        "uint64_t x_ptr",
        "uint64_t w_ptr",
        "uint64_t bias_ptr",
        "uint64_t doc_ptr",
        "uint64_t out_ptr",
        "uint32_t T",
        "uint32_t D",
        "uint32_t tile_t",
        "int32_t grid_x",
        "int32_t grid_y",
        "int32_t grid_z",
        "cudaStream_t stream",
    ]
    new_fwd_params = [
        "uint64_t x_ptr",
        "uint64_t w_ptr",
        "uint64_t bias_ptr",
        "uint64_t doc_ptr",
        "uint64_t state_in_ptr",
        "uint64_t out_ptr",
        "uint32_t T",
        "uint32_t D",
        "uint32_t tile_t",
        "int32_t grid_x",
        "int32_t grid_y",
        "int32_t grid_z",
        "cudaStream_t stream",
    ]
    mock_art = SimpleNamespace(name="mock_conv1d_abi", target="sm_120a")

    # Old 10-arg extract_state has the SAME arg count (9 user + stream) but DIFFERENT C types -> MUST fail!
    with pytest.raises(RuntimeError, match="C-ABI mismatch"):
        _conv1d._Conv1dAotLauncher(
            mock_art,  # type: ignore[arg-type]
            SimpleNamespace(params=old_ext_params, entry=lambda addr, n: None),
            expected_param_types=_conv1d._EXTRACT_STATE_EXPECTED_PARAM_TYPES,
        )
    # Old 11-user-arg fwd (missing state_in_ptr) -> MUST fail!
    with pytest.raises(RuntimeError, match="C-ABI mismatch"):
        _conv1d._Conv1dAotLauncher(
            mock_art,  # type: ignore[arg-type]
            SimpleNamespace(params=old_fwd_params, entry=lambda addr, n: None),
            expected_param_types=_conv1d._FWD_EXPECTED_PARAM_TYPES,
        )

    # Verify _get_fwd_kernel and _get_extract_state_kernel wire expected_param_types through _get_runner
    monkeypatch.setattr(_conv1d, "_RUNNER_CACHE", {})
    monkeypatch.setattr(_conv1d, "_compile_conv1d_aot", lambda qual, *, factory_kwargs, target, name: SimpleNamespace(name=name, target=target))

    monkeypatch.setattr(_conv1d, "load_aot_cobject", lambda art: SimpleNamespace(params=old_ext_params, entry=lambda addr, n: None))
    with pytest.raises(RuntimeError, match="C-ABI mismatch"):
        _conv1d._get_extract_state_kernel("sm_120a", "bfloat16", "bfloat16", True, has_state_in=False)

    monkeypatch.setattr(_conv1d, "load_aot_cobject", lambda art: SimpleNamespace(params=old_fwd_params, entry=lambda addr, n: None))
    with pytest.raises(RuntimeError, match="C-ABI mismatch"):
        _conv1d._get_fwd_kernel("sm_120a", 4, "bfloat16", "bfloat16", False, "bfloat16", True, False, vec2=True)

    # Valid new C-ABI signatures succeed
    monkeypatch.setattr(_conv1d, "load_aot_cobject", lambda art: SimpleNamespace(params=new_ext_params, entry=lambda addr, n: None))
    r_ext = _conv1d._get_extract_state_kernel("sm_120a", "bfloat16", "bfloat16", True, has_state_in=False)
    assert r_ext._n_user_args == len(_conv1d._EXTRACT_STATE_EXPECTED_PARAM_TYPES)

    monkeypatch.setattr(_conv1d, "load_aot_cobject", lambda art: SimpleNamespace(params=new_fwd_params, entry=lambda addr, n: None))
    r_fwd = _conv1d._get_fwd_kernel("sm_120a", 4, "bfloat16", "bfloat16", False, "bfloat16", True, False, vec2=True)
    assert r_fwd._n_user_args == len(_conv1d._FWD_EXPECTED_PARAM_TYPES)

    # --- Part B: Pure-CPU SLEEK_AOT_OFFLINE=1 rejection of stale pre-Workstream-1 cache entries ---
    monkeypatch.setenv("SLEEK_AOT_OFFLINE", "1")
    monkeypatch.delenv("SLEEK_PRECOMPILED_ONLY", raising=False)
    target = "sm_120a"

    mod_file = Path(_conv1d.__file__).resolve().with_name("_conv1d_cute.py")
    mod_bytes, resolved_mod_file = _aot._resolve_module_source_bytes("sleek.ssm._conv1d_cute", mod_file=mod_file)
    cur_mod_sha = _aot._normalized_source_sha256(mod_bytes, filename=resolved_mod_file or "_conv1d_cute.py")
    _deps, cur_deps_sha = _aot._resolve_ast_deps(resolved_mod_file, root_bytes=mod_bytes)
    _cver, _pver, _tc_sig, acf_tag = _aot._toolchain_info_no_import()
    eff_divmod = divmod_semantics()
    ext_disabled = cute_ext_compile_disabled()

    test_specs = [
        (
            "fwd",
            conv1d_aot_spec(
                "fwd",
                target,
                kernel_size=4,
                dtype="bfloat16",
                has_bias=False,
                silu=True,
                has_doc_id=False,
                has_state_in=False,
                vec2=True,
                pdl=True,
            ),
        ),
        (
            "extract_state",
            conv1d_aot_spec(
                "extract_state",
                target,
                dtype="bfloat16",
                state_dtype="bfloat16",
                has_state_in=False,
                pdl=True,
            ),
        ),
    ]

    def _write_fake_entry(
        cache_root: Path,
        ename: str,
        mod_name: str,
        qualname: str,
        ckey: str,
        meta_fk_json: str,
    ) -> str:
        edir_name = f"{ename}_{ckey}"
        edir = cache_root / target / edir_name
        edir.mkdir(parents=True, exist_ok=True)
        (edir / f"{ename}.so").write_bytes(b"")
        (edir / f"{ename}.h").write_text("", encoding="utf-8")
        (edir / f"{ename}.manifest.json").write_text("{}", encoding="utf-8")
        meta_obj = {
            "schema": "sleek.aot.v2",
            "kind": "cute_factory",
            "name": ename,
            "mod_name": mod_name,
            "qualname": qualname,
            "factory_kwargs_json": meta_fk_json,
            "arg_specs_json": "null",
            "target": target,
            "cache_key": ckey,
            "min_blocks_per_mp": None,
            "nofma": False,
            "frontend_next": True,
            "stack_bytes": 0,
            "regs": 32,
        }
        (edir / "aot_meta.json").write_text(json.dumps(meta_obj, sort_keys=True), encoding="utf-8")
        return edir_name

    def _assert_stale_offline_rejected(label: str, sp: dict[str, object]) -> None:
        ename = str(sp["name"])
        qualname = str(sp["qualname"])
        mod_name = str(sp["mod_name"])
        cur_fk = dict(sp["factory_kwargs"])  # type: ignore[arg-type]
        pre_w1_fk = {k: v for k, v in cur_fk.items() if k not in ("has_state_in", "state_in_dtype")}
        assert "has_state_in" in cur_fk and "has_state_in" not in pre_w1_fk

        cur_fk_json = _aot._canonical_json(cur_fk)
        pre_w1_fk_json = _aot._canonical_json(pre_w1_fk)
        cur_lk = _aot._factory_logical_key(
            name=ename,
            mod_name=mod_name,
            qualname=qualname,
            factory_kwargs_json=cur_fk_json,
            arg_specs_json="null",
            target=target,
            max_regs=None,
            min_blocks_per_mp=None,
            nofma=False,
            frontend_next=True,
            acf_tag=acf_tag,
            divmod_semantics_mode=eff_divmod,
            disable_ext_compile=ext_disabled,
        )
        pre_w1_lk = _aot._factory_logical_key(
            name=ename,
            mod_name=mod_name,
            qualname=qualname,
            factory_kwargs_json=pre_w1_fk_json,
            arg_specs_json="null",
            target=target,
            max_regs=None,
            min_blocks_per_mp=None,
            nofma=False,
            frontend_next=True,
            acf_tag=acf_tag,
            divmod_semantics_mode=eff_divmod,
            disable_ext_compile=ext_disabled,
        )
        assert pre_w1_lk != cur_lk

        # Case 1: Pre-Workstream-1 offline_index.json keyed without has_state_in -> MUST fail loudly!
        c1 = tmp_path / f"{label}_pre_w1_key"
        ckey1 = "111111111111111111111111"
        edir1 = _write_fake_entry(c1, ename, mod_name, qualname, ckey1, pre_w1_fk_json)
        _aot.pin_offline_index(
            c1,
            target,
            {
                pre_w1_lk: {
                    "kind": "cute_factory",
                    "name": ename,
                    "mod_name": mod_name,
                    "qualname": qualname,
                    "cache_key": ckey1,
                    "entry_dir": edir1,
                    "mod_sha256": cur_mod_sha,
                    "deps_sha256": cur_deps_sha,
                }
            },
        )
        with pytest.raises(RuntimeError, match="precompiled AOT artifact not found"):
            _aot.compile_cute_factory_aot(**{**sp, "cache_dir": c1})

        # Case 2: Current logical_key but stale pre-Workstream-1 mod_sha256 -> MUST fail loudly!
        c2 = tmp_path / f"{label}_stale_mod_sha"
        ckey2 = "222222222222222222222222"
        edir2 = _write_fake_entry(c2, ename, mod_name, qualname, ckey2, cur_fk_json)
        _aot.pin_offline_index(
            c2,
            target,
            {
                cur_lk: {
                    "kind": "cute_factory",
                    "name": ename,
                    "mod_name": mod_name,
                    "qualname": qualname,
                    "cache_key": ckey2,
                    "entry_dir": edir2,
                    "mod_sha256": "0" * 64,
                    "deps_sha256": cur_deps_sha,
                }
            },
        )
        with pytest.raises(RuntimeError, match="does not match current source/dependency hashes"):
            _aot.compile_cute_factory_aot(**{**sp, "cache_dir": c2})

        # Case 3: Current logical_key + current mod_sha256, but aot_meta.json missing has_state_in -> MUST fail!
        c3 = tmp_path / f"{label}_stale_meta_fk"
        ckey3 = "333333333333333333333333"
        edir3 = _write_fake_entry(c3, ename, mod_name, qualname, ckey3, pre_w1_fk_json)
        _aot.pin_offline_index(
            c3,
            target,
            {
                cur_lk: {
                    "kind": "cute_factory",
                    "name": ename,
                    "mod_name": mod_name,
                    "qualname": qualname,
                    "cache_key": ckey3,
                    "entry_dir": edir3,
                    "mod_sha256": cur_mod_sha,
                    "deps_sha256": cur_deps_sha,
                }
            },
        )
        with pytest.raises(RuntimeError, match="precompiled AOT artifact not found"):
            _aot.compile_cute_factory_aot(**{**sp, "cache_dir": c3})

    _assert_stale_offline_rejected(*test_specs[0])
    _assert_stale_offline_rejected(*test_specs[1])
