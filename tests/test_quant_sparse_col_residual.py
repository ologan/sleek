# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for general massive-activation column protection in ``sleek.quant``."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import sleek
import sleek.quant as sq
import sleek_ptx
from sleek._dtype import bf16_u16_to_f32, by_name as _dtype_by_name, f32_to_bf16_u16
from sleek.dsl._core.blockscaled import MXFP8_E4M3 as MXFP8, NVFP4, NVFP4_MODELOPT, NVFP4_SM103, BlockScaled
from sleek.ptx import dtype_name, pdl_tag
from sleek.quant import (
    BlockScaledTensor,
    ColumnQuantAudit,
    SparseColumnResidual,
    add_sparse_col_residual,
    audit_quant_columns,
    compute_smooth_scales,
    extract_sparse_col_residual,
    list_sparse_col_residual_aot_specs,
    pack_mxfp8_np,
    pack_nvfp4_modelopt_np,
    precompile_quant_kernels,
    precompile_sparse_col_residual_kernels,
)
from sleek.quant._sparse_col import (
    _EXPECTED_PARAM_TYPES,
    _get_sparse_col_residual_runner,
    _verify_param_types,
)
from sleek.target import resolve_target


def _swizzle_scales_1d(sc_2d: np.ndarray, fmt: BlockScaled) -> np.ndarray:
    """Reference encoder matching ``BlockScaled.scale_offset`` for tests."""
    n_rows, groups = sc_2d.shape
    g_tiles = (groups + 3) // 4
    total_bytes = ((n_rows + 127) // 128) * g_tiles * 512
    buf = np.zeros((total_bytes,), dtype=np.uint8)
    for m in range(n_rows):
        for kg in range(groups):
            buf[fmt.scale_offset(m, kg, groups)] = sc_2d[m, kg]
    return buf


def _to_sleek_bf16_cpu(arr_f32: np.ndarray):
    u16 = np.ascontiguousarray(f32_to_bf16_u16(np.asarray(arr_f32, dtype=np.float32)))
    return sleek.from_numpy(u16).view(_dtype_by_name("bfloat16"))


def _sleek_to_f64_cpu(t) -> np.ndarray:
    dt = dtype_name(t)
    t_cpu = t.cpu()
    if dt == "bfloat16":
        return bf16_u16_to_f32(t_cpu.view(_dtype_by_name("uint16")).numpy()).astype(np.float64)
    return t_cpu.numpy().astype(np.float64)


def _to_sleek_cuda(arr_f32: np.ndarray, dtype: str):
    if dtype == "bfloat16":
        return _to_sleek_bf16_cpu(arr_f32).to("cuda")
    np_dt = np.float16 if dtype == "float16" else np.float32
    return sleek.from_numpy(np.ascontiguousarray(arr_f32, dtype=np_dt)).to("cuda")


def _ref_sparse_col(
    out_init: np.ndarray,
    x: np.ndarray,
    col_idx: np.ndarray,
    dw: np.ndarray,
    *,
    epilogue: str = "none",
    out_col_offset: int = 0,
) -> np.ndarray:
    res = np.array(out_init, dtype=np.float64, copy=True)
    M, K = x.shape
    N = dw.shape[1]
    acc = res[:, out_col_offset : out_col_offset + N].copy()
    for j, c in enumerate(col_idx.tolist()):
        if 0 <= c < K:
            acc = acc + x[:, c : c + 1].astype(np.float64) * dw[j : j + 1, :].astype(np.float64)
    if epilogue == "relu2":
        acc = np.where(np.isnan(acc), np.nan, np.maximum(acc, 0.0))
        acc = acc * acc
    res[:, out_col_offset : out_col_offset + N] = acc
    return res


def test_public_exports_and_lazy_imports():
    expected = {
        "ColumnQuantAudit",
        "SparseColumnResidual",
        "audit_quant_columns",
        "compute_smooth_scales",
        "extract_sparse_col_residual",
        "add_sparse_col_residual",
        "list_sparse_col_residual_aot_specs",
        "precompile_sparse_col_residual_kernels",
    }
    assert expected.issubset(set(sq.__all__))
    for name in expected:
        assert hasattr(sq, name)

    # Subprocess verifies zero top-level cutlass/cuda/torch imports
    code = (
        "import sys, sleek.quant, sleek.quant._sparse_col_cute, sleek.quant._sparse_col; "
        "bad = [m for m in ('cutlass', 'cuda', 'torch') if m in sys.modules]; "
        "assert not bad, f'unexpected top-level imports: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_audit_quant_columns_raw_and_bf16_tensor():
    rng = np.random.default_rng(7)
    w_ref = rng.standard_normal((16, 12)).astype(np.float32)
    w_ref[:, 0] = 0.0  # zero reference column
    w_q = w_ref.copy()
    w_q[:, 3] = 0.0  # 100% column error
    w_q[:, 5] += 0.25
    act_rms = np.linspace(0.5, 4.0, 12, dtype=np.float32)
    act_rms[5] = 100.0  # makes column 5 dominate weighted_err

    audit = audit_quant_columns(
        _to_sleek_bf16_cpu(w_ref),
        _to_sleek_bf16_cpu(w_q),
        act_rms=_to_sleek_bf16_cpu(act_rms),
        col_err_thresh=0.20,
        top_k=3,
    )
    assert isinstance(audit, ColumnQuantAudit)
    assert audit.col_rel_err.dtype == np.float64
    assert audit.col_w_norm.shape == (12,)
    assert audit.col_rel_err[0] == 0.0
    assert np.isclose(audit.col_rel_err[3], 1.0, rtol=1e-6)
    assert audit.top_k_indices.dtype == np.int32
    assert audit.flagged_indices.dtype == np.int32
    assert int(audit.top_k_indices[0]) == 5
    assert 3 in audit.flagged_indices.tolist()
    assert audit.weighted_err is not None and audit.weighted_out_rel_err is not None
    assert audit.total_rel_frob_err > 0.0 and audit.weighted_out_rel_err > 0.0

    # Zero ref + zero q -> exact 0.0; zero ref + nonzero q -> inf
    z = np.zeros((4, 6), dtype=np.float32)
    a_z = audit_quant_columns(z, z, act_rms=np.ones(6, dtype=np.float32))
    assert np.all(a_z.col_rel_err == 0.0)
    assert a_z.total_rel_frob_err == 0.0
    assert a_z.weighted_out_rel_err == 0.0

    z_bad = z.copy()
    z_bad[0, 2] = 1.0
    a_inf = audit_quant_columns(z, z_bad, act_rms=np.ones(6, dtype=np.float32))
    assert np.isinf(a_inf.col_rel_err[2])
    assert np.isinf(a_inf.total_rel_frob_err)
    assert np.isinf(a_inf.weighted_out_rel_err)

    # Without act_rms
    a_no_act = audit_quant_columns(w_ref, w_q, top_k=2)
    assert a_no_act.weighted_err is None
    assert a_no_act.weighted_out_rel_err is None
    assert int(a_no_act.top_k_indices[0]) == 3


@pytest.mark.parametrize("layout", ["cutlass_128x4", "sm103_8x4x4", "flat_2d"])
@pytest.mark.parametrize("scale_mode", ["scalar", "per_row_1d", "per_row_2d"])
def test_audit_and_extract_blockscaled_nvfp4(layout: str, scale_mode: str):
    rng = np.random.default_rng(19)
    n_rows, k_cols = 130, 64  # crosses 128-row tile boundary
    w_ref = rng.standard_normal((n_rows, k_cols)).astype(np.float32)
    w_ref[:, 11] *= 25.0  # outlier column

    packed, sc_2d, s2_scalar = pack_nvfp4_modelopt_np(w_ref)
    if scale_mode == "scalar":
        t_scale: np.ndarray = np.array([s2_scalar], dtype=np.float32)
        s2_mul = float(s2_scalar)
    elif scale_mode == "per_row_1d":
        t_scale = np.linspace(0.5, 2.0, n_rows, dtype=np.float32) * float(s2_scalar)
        s2_mul = t_scale[:, None].astype(np.float64)
    else:
        t_scale = (np.linspace(0.5, 2.0, n_rows, dtype=np.float32) * float(s2_scalar)).reshape(n_rows, 1)
        s2_mul = t_scale.astype(np.float64)

    fmt_base = NVFP4 if layout == "cutlass_128x4" else (NVFP4_SM103 if layout == "sm103_8x4x4" else NVFP4_MODELOPT)
    sc_buf = sc_2d if layout == "flat_2d" else _swizzle_scales_1d(sc_2d, fmt_base)
    bst = BlockScaledTensor(
        codes=sleek.from_numpy(packed).view(_dtype_by_name("float4_e2m1fn_x2")),
        scales=sleek.from_numpy(sc_buf).view(_dtype_by_name("float8_e4m3fn")),
        format=fmt_base,
        logical_shape=(n_rows, k_cols),
        block_axis=-1,
        tensor_scale=sleek.from_numpy(t_scale),
    )
    w_q_oracle = sq.dequantize_nvfp4_modelopt_np(packed, sc_2d, 1.0) * s2_mul
    a_bst = audit_quant_columns(w_ref, bst, top_k=4)
    a_raw = audit_quant_columns(w_ref, w_q_oracle, top_k=4)
    np.testing.assert_allclose(a_bst.col_err_l2, a_raw.col_err_l2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(a_bst.col_rel_err, a_raw.col_rel_err, rtol=1e-12, atol=1e-12)

    cols = [3, 11, 63]
    res = extract_sparse_col_residual(w_ref, bst, cols, dtype="float32")
    assert res.k_hot == 3 and res.out_features == n_rows and res.in_features == k_cols
    assert dtype_name(res.col_indices) == "int32"
    assert res.delta_w.shape == (3, n_rows)
    assert res.nbytes == 3 * 4 + 3 * n_rows * 4

    w_repaired = w_q_oracle.copy()
    w_repaired[:, cols] += res.delta_w.numpy().T.astype(np.float64)
    a_rep = audit_quant_columns(w_ref, w_repaired)
    assert float(np.max(a_rep.col_rel_err[cols])) < 1e-6


def test_audit_packed_tuples_and_mxfp8_blockscaled_and_inv_scale():
    rng = np.random.default_rng(23)
    n_rows, k_cols = 40, 64
    w_ref = rng.standard_normal((n_rows, k_cols)).astype(np.float32)

    # 3-tuple ModelOpt NVFP4
    nv_pack = pack_nvfp4_modelopt_np(w_ref)
    w_nv = sq.dequantize_nvfp4_modelopt_np(*nv_pack)
    np.testing.assert_allclose(
        audit_quant_columns(w_ref, nv_pack).col_err_l2,
        audit_quant_columns(w_ref, w_nv).col_err_l2,
        rtol=1e-12,
        atol=1e-12,
    )

    # 2-tuple MXFP8
    mx_pack = pack_mxfp8_np(w_ref)
    w_mx = sq.dequantize_mxfp8_np(*mx_pack)
    np.testing.assert_allclose(
        audit_quant_columns(w_ref, mx_pack).col_err_l2,
        audit_quant_columns(w_ref, w_mx).col_err_l2,
        rtol=1e-12,
        atol=1e-12,
    )

    # MXFP8 BlockScaledTensor (cutlass_128x4)
    mx_sc_1d = _swizzle_scales_1d(mx_pack[1], MXFP8)
    bst_mx = BlockScaledTensor(
        codes=sleek.from_numpy(mx_pack[0]).view(_dtype_by_name("float8_e4m3fn")),
        scales=sleek.from_numpy(mx_sc_1d).view(_dtype_by_name("float8_e8m0fnu")),
        format=MXFP8,
        logical_shape=(n_rows, k_cols),
        block_axis=-1,
    )
    np.testing.assert_allclose(
        audit_quant_columns(w_ref, bst_mx).col_err_l2,
        audit_quant_columns(w_ref, w_mx).col_err_l2,
        rtol=1e-12,
        atol=1e-12,
    )

    # NVFP4 BlockScaledTensor with inv_tensor_scale only
    nv_sc_1d = _swizzle_scales_1d(nv_pack[1], NVFP4)
    bst_inv = BlockScaledTensor(
        codes=nv_pack[0],
        scales=nv_sc_1d,
        format=NVFP4,
        logical_shape=(n_rows, k_cols),
        block_axis=-1,
        tensor_scale=None,
        inv_tensor_scale=np.array(1.0 / nv_pack[2], dtype=np.float64),
    )
    np.testing.assert_allclose(
        audit_quant_columns(w_ref, bst_inv).col_err_l2,
        audit_quant_columns(w_ref, w_nv).col_err_l2,
        rtol=1e-12,
        atol=1e-12,
    )

    # Reject MN-major BlockScaledTensor
    bst_mn = BlockScaledTensor(
        codes=mx_pack[0],
        scales=mx_sc_1d,
        format=MXFP8,
        logical_shape=(n_rows, k_cols),
        block_axis=-2,
    )
    with pytest.raises(NotImplementedError, match="MN-major"):
        audit_quant_columns(w_ref, bst_mn)

    # HIGH-4: scalar inv_tensor_scale == 0.0 must not raise ZeroDivisionError
    bst_inv_zero = BlockScaledTensor(
        codes=nv_pack[0],
        scales=nv_sc_1d,
        format=NVFP4,
        logical_shape=(n_rows, k_cols),
        block_axis=-1,
        tensor_scale=None,
        inv_tensor_scale=0.0,
    )
    a_inv_zero = audit_quant_columns(w_ref, bst_inv_zero)
    assert np.all(np.isinf(a_inv_zero.col_rel_err) | np.isnan(a_inv_zero.col_rel_err))

    # HIGH-3: NaN-corrupted columns MUST appear in flagged_indices
    w_nan = w_ref.copy()
    w_nan[0, 5] = np.nan
    a_nan = audit_quant_columns(w_ref, w_nan, col_err_thresh=0.20)
    assert 5 in a_nan.flagged_indices.tolist()


def test_audit_and_smooth_scales_validation_and_math():
    w = np.array([[1.0, -4.0, 0.0, 2.0], [3.0, 2.0, 0.0, -1.0]], dtype=np.float32)
    w2 = np.array([[-5.0, 1.0, 0.0, 0.5]], dtype=np.float32)
    act = np.array([9.0, 4.0, 0.0, 16.0], dtype=np.float32)

    s = compute_smooth_scales([_to_sleek_bf16_cpu(w), w2], _to_sleek_bf16_cpu(act), alpha=0.5, eps=1e-5, clamp=(1e-2, 1e2))
    assert s.dtype == np.float32 and s.flags["C_CONTIGUOUS"]
    want = np.clip(np.maximum(act, 1e-5) ** 0.5 / np.maximum([5.0, 4.0, 0.0, 2.0], 1e-5) ** 0.5, 1e-2, 1e2).astype(np.float32)
    np.testing.assert_allclose(s, want, rtol=1e-5, atol=1e-5)

    # Rejections for audit_quant_columns
    with pytest.raises(ValueError, match="non-zero"):
        audit_quant_columns(np.zeros((0, 4), dtype=np.float32), np.zeros((0, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="non-zero"):
        audit_quant_columns(np.zeros((4, 0), dtype=np.float32), np.zeros((4, 0), dtype=np.float32))
    with pytest.raises(TypeError, match="non-bool"):
        audit_quant_columns(w, w, col_err_thresh=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="non-bool"):
        audit_quant_columns(w, w, top_k=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        audit_quant_columns(w, w, act_rms=np.array([1.0, np.nan, 1.0, 1.0], dtype=np.float32))
    with pytest.raises(ValueError, match="non-negative"):
        audit_quant_columns(w, w, act_rms=np.array([1.0, -0.1, 1.0, 1.0], dtype=np.float32))
    with pytest.raises(ValueError, match="length 2"):
        audit_quant_columns(w, (w,))

    # Rejections for compute_smooth_scales
    with pytest.raises(ValueError, match="empty"):
        compute_smooth_scales([], act)
    with pytest.raises(ValueError, match="non-zero"):
        compute_smooth_scales(np.zeros((0, 4), dtype=np.float32), act)
    with pytest.raises(TypeError, match="non-bool"):
        compute_smooth_scales(w, act, alpha=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="non-bool"):
        compute_smooth_scales(w, act, eps=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="alpha"):
        compute_smooth_scales(w, act, alpha=1.2)
    with pytest.raises(ValueError, match="eps"):
        compute_smooth_scales(w, act, eps=0.0)
    with pytest.raises(ValueError, match="clamp"):
        compute_smooth_scales(w, act, clamp=(0.0, 10.0))
    with pytest.raises(ValueError, match="clamp"):
        compute_smooth_scales(w, act, clamp=(5.0, 1.0))
    with pytest.raises(ValueError, match="finite"):
        compute_smooth_scales(w, np.array([1.0, np.inf, 1.0, 1.0], dtype=np.float32))
    with pytest.raises(ValueError, match="non-negative"):
        compute_smooth_scales(w, np.array([1.0, -1.0, 1.0, 1.0], dtype=np.float32))
    with pytest.raises(ValueError, match="does not match"):
        compute_smooth_scales([w, np.ones((2, 3), dtype=np.float32)], act)


def test_extract_sparse_col_residual_and_io_roundtrip(tmp_path: Path):
    rng = np.random.default_rng(101)
    w_ref = rng.standard_normal((16, 32)).astype(np.float32)
    w_q = w_ref.copy()
    w_q[:, [2, 17, 31]] = 0.0

    res = extract_sparse_col_residual(w_ref, w_q, [2, 17, 31], dtype="bfloat16")
    assert isinstance(res, SparseColumnResidual)
    assert res.k_hot == 3 and res.out_features == 16 and res.in_features == 32
    assert res.nbytes == 3 * 4 + 3 * 16 * 2
    np.testing.assert_array_equal(res.col_indices.numpy(), np.array([2, 17, 31], dtype=np.int32))
    got_dw = _sleek_to_f64_cpu(res.delta_w)
    want_dw = bf16_u16_to_f32(f32_to_bf16_u16(w_ref[:, [2, 17, 31]].T)).astype(np.float64)
    np.testing.assert_allclose(got_dw, want_dw, rtol=0.0, atol=0.0)

    # sleek.io.save / read round-trip
    st_path = tmp_path / "residual.safetensors"
    sleek.io.save(st_path, {"col_indices": res.col_indices, "delta_w": res.delta_w})
    loaded = sleek.io.read(st_path)
    np.testing.assert_array_equal(loaded.array("col_indices").numpy(), res.col_indices.numpy())
    np.testing.assert_array_equal(
        loaded.array("delta_w").view(_dtype_by_name("uint16")).numpy(),
        res.delta_w.view(_dtype_by_name("uint16")).numpy(),
    )

    # Rejections
    with pytest.raises(ValueError, match="at least 1"):
        extract_sparse_col_residual(w_ref, w_q, [])
    with pytest.raises(ValueError, match="duplicate"):
        extract_sparse_col_residual(w_ref, w_q, [5, 5])
    with pytest.raises(ValueError, match="out of bounds"):
        extract_sparse_col_residual(w_ref, w_q, [32])
    with pytest.raises(ValueError, match="out of bounds"):
        extract_sparse_col_residual(w_ref, w_q, [-1])
    with pytest.raises(TypeError, match="non-bool"):
        extract_sparse_col_residual(w_ref, w_q, [True])
    with pytest.raises(TypeError, match="integer"):
        extract_sparse_col_residual(w_ref, w_q, np.array([1.0], dtype=np.float32))
    with pytest.raises(TypeError, match="non-bool"):
        SparseColumnResidual(res.col_indices, res.delta_w, in_features=True)  # type: ignore[arg-type]

    # HIGH-2: strict integer whitelist rejects FP8/FP4 raw-byte tensors & > int32 max
    for bad_dt in ("float8_e4m3fn", "float8_e8m0fnu", "float4_e2m1fn_x2"):
        bad_idx = sleek.from_numpy(np.array([0], dtype=np.uint8)).view(_dtype_by_name(bad_dt))
        with pytest.raises(TypeError, match="integer dtype"):
            extract_sparse_col_residual(w_ref, w_q, bad_idx)
    with pytest.raises(ValueError, match="out of bounds"):
        extract_sparse_col_residual(w_ref, w_q, np.array([0x80000000], dtype=np.int64))
    with pytest.raises(ValueError, match="int32 max"):
        from sleek.quant._sparse_col import _normalize_col_indices

        _normalize_col_indices(np.array([0x80000000], dtype=np.int64), 0x80000001, "test")

    # MEDIUM-2: SparseColumnResidual.nbytes works with np.ndarray payloads
    res_np = SparseColumnResidual(
        np.array([1, 3], dtype=np.int32),
        np.zeros((2, 10), dtype=np.float32),
        in_features=16,
    )
    assert res_np.nbytes == 2 * 4 + 2 * 10 * 4


def test_torch_like_duck_typed_inputs_without_importing_torch(monkeypatch):
    """HIGH-5: verify detach/view/cpu handling for torch.Tensor without importing torch."""
    import types

    class _FakeTorchMod(types.ModuleType):
        uint8 = "fake_u8"
        uint16 = "fake_u16"

    fake_torch = _FakeTorchMod("torch")

    class _FakeTorchTensor:
        def __init__(self, arr: np.ndarray, dt_name: str, *, grad: bool = False):
            self._arr = arr
            self.dtype = dt_name
            self.shape = arr.shape
            self._grad = grad
            self.detached = False

        def data_ptr(self):
            return 0

        def detach(self):
            out = _FakeTorchTensor(self._arr, self.dtype, grad=False)
            out.detached = True
            return out

        def cpu(self):
            assert not self._grad, "must detach before cpu()"
            return self

        def is_contiguous(self):
            return True

        def view(self, target_dt):
            if target_dt == fake_torch.uint16:
                return _FakeTorchTensor(self._arr.view(np.uint16), "uint16")
            if target_dt == fake_torch.uint8:
                return _FakeTorchTensor(self._arr.view(np.uint8), "uint8")
            raise AssertionError(f"unexpected view dtype {target_dt!r}")

        def numpy(self):
            assert not self._grad, "must detach before numpy()"
            return self._arr

    fake_torch.Tensor = _FakeTorchTensor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    w_f32 = np.array([[1.0, -2.0], [3.0, 4.0]], dtype=np.float32)
    w_bf16_bits = f32_to_bf16_u16(w_f32)
    w_ref_t = _FakeTorchTensor(w_bf16_bits, "bfloat16", grad=True)
    w_q_t = _FakeTorchTensor(w_bf16_bits.copy(), "bfloat16", grad=True)
    audit = audit_quant_columns(w_ref_t, w_q_t)
    assert float(audit.total_rel_frob_err) == 0.0

    # Raw byte torch.float8_e4m3fn + torch.int64 col_indices
    rng = np.random.default_rng(11)
    w32 = rng.standard_normal((8, 32)).astype(np.float32)
    mx_w, mx_s = pack_mxfp8_np(w32)
    a_mx = audit_quant_columns(
        w32,
        (_FakeTorchTensor(mx_w, "float8_e4m3fn", grad=True), _FakeTorchTensor(mx_s, "uint8", grad=True)),
    )
    assert a_mx.col_rel_err.shape == (32,)
    res = extract_sparse_col_residual(w32, w32, _FakeTorchTensor(np.array([0, 5], dtype=np.int64), "int64", grad=True))
    assert res.k_hot == 2
    with pytest.raises(TypeError, match="integer dtype"):
        extract_sparse_col_residual(w32, w32, _FakeTorchTensor(np.array([0], dtype=np.uint8), "float8_e4m3fn"))


def test_precompile_quant_kernels_default_counts_preserved(monkeypatch):
    seen: list[str] = []

    def _fake_precompile(specs, max_workers=None):
        _ = max_workers
        seen.extend(sp["name"] for sp in specs)
        return [SimpleNamespace(name=sp["name"]) for sp in specs]

    monkeypatch.setattr(sq, "precompile_cute_factories", _fake_precompile)

    base_expected = (
        len(sq.list_quant_gemv_aot_specs("sm_120a"))
        + len(sq.list_multi_linear_aot_specs("sm_120a"))
        + len(sq.list_quant_gemm_aot_specs("sm_120a"))
    )
    arts_def = precompile_quant_kernels("sm_120a")
    assert len(arts_def) == base_expected
    assert not any("sparse_col_res" in n for n in seen)

    seen.clear()
    sp_specs = list_sparse_col_residual_aot_specs("sm_120a")
    assert len(sp_specs) == 2
    arts_ext = precompile_quant_kernels("sm_120a", include_sparse_col_residual=True)
    assert len(arts_ext) == base_expected + len(sp_specs)
    assert sum("sparse_col_res" in n for n in seen) == len(sp_specs)

    # sm_89 clamps pdl=True -> False
    sp_89 = list_sparse_col_residual_aot_specs("sm_89", pdl=True)
    assert all(sp["factory_kwargs"]["pdl"] is False for sp in sp_89)

    with pytest.raises(TypeError):
        list_sparse_col_residual_aot_specs("sm_120a", dtypes="bfloat16")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        list_sparse_col_residual_aot_specs("sm_120a", epilogues="none")  # type: ignore[arg-type]


def test_registry_public_exports_and_warm_script_wiring():
    import importlib.util
    import os

    # 1. stdlib-only sleek.aot lazy registration of "quant_sparse_col" + lazy sleek.quant public re-exports
    code = (
        "import sys\n"
        "import sleek\n"
        "assert 'torch' not in sys.modules and 'cutlass' not in sys.modules\n"
        "import sleek.aot as aot\n"
        "assert 'torch' not in sys.modules and 'cutlass' not in sys.modules and 'sleek.quant' not in sys.modules\n"
        "entries = {e.name: e for e in aot.list_registered()}\n"
        "assert 'quant_sparse_col' in entries\n"
        "entry = entries['quant_sparse_col']\n"
        "assert entry.module == 'sleek.quant'\n"
        "assert entry.specs_attr == 'list_sparse_col_residual_aot_specs'\n"
        "assert entry.precompile_attr == 'precompile_sparse_col_residual_kernels'\n"
        "specs = aot.list_specs(names=['quant_sparse_col'], target='sm_120a')\n"
        "assert len(specs) == 2\n"
        "assert all(sp['family'] == 'quant_sparse_col' and sp['allow_spill'] is False for sp in specs)\n"
        "warm_res = aot.warm(targets='sm_120a', names=['quant_sparse_col'], dry_run=True)\n"
        "assert warm_res['count'] == 1 and warm_res['results'][0]['status'] == 'would_warm'\n"
        "import sleek.quant as q\n"
        "assert 'cutlass' not in sys.modules and 'cuda' not in sys.modules and 'torch' not in sys.modules\n"
        "assert 'sleek.quant._blockscaled._nvfp4_cute' not in sys.modules\n"
        "q_dir = dir(q)\n"
        "assert 'list_nvfp4_quant_aot_specs' in q_dir and 'list_nvfp4_quant_per_row_aot_specs' in q_dir\n"
        "for attr in ('list_nvfp4_quant_aot_specs', 'list_nvfp4_quant_per_row_aot_specs', 'list_sparse_col_residual_aot_specs'):\n"
        "    assert attr in q.__all__ and hasattr(q, attr)\n"
        "assert len(q.list_nvfp4_quant_per_row_aot_specs('sm_120a')) == 1\n"
        "assert len(q.list_nvfp4_quant_aot_specs('sm_120a')) == 10\n"
        "assert len(q.list_nvfp4_quant_aot_specs('sm_120a', include_per_row=True)) == 11\n"
        "assert 'cutlass' not in sys.modules and 'cuda' not in sys.modules and 'torch' not in sys.modules\n"
        "print('ok')\n"
    )
    env = os.environ.copy()
    env["SLEEK_DSL_BLOCK"] = "torch"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert proc.stdout.strip() == "ok"

    # 2. scripts/warm_aot_cache.py maps new test files and includes per-row & sparse-col specs
    warm_path = Path(__file__).resolve().parent.parent / "scripts" / "warm_aot_cache.py"
    spec = importlib.util.spec_from_file_location("_sleek_warm_aot_cache_quant_test", warm_path)
    assert spec is not None and spec.loader is not None
    warm_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(warm_mod)

    assert warm_mod.infer_suites_from_paths(["tests/test_nvfp4_per_row_quant.py"]) == ("quant", "splitk")
    assert warm_mod.infer_suites_from_paths(["tests/test_quant_sparse_col_residual.py"]) == ("quant",)

    quant_names = {s["name"] for s in warm_mod.collect_aot_specs(suites=("quant",), targets=("sm_120a",))}
    assert "sleek_nvfp4_qrow_perrow_bfloat16_pdl" in quant_names
    assert "sleek_sparse_col_res_bf16_none" in quant_names
    assert "sleek_sparse_col_res_bf16_relu2" in quant_names

    splitk_names = {s["name"] for s in warm_mod.collect_aot_specs(suites=("splitk",), targets=("sm_120a",))}
    rowsa_names = {n for n in splitk_names if "rowsa" in n}
    assert len(rowsa_names) == 6


def test_add_sparse_col_residual_host_validation():
    class _FakeCuda:
        def __init__(self, shape, dtype, ptr, *, ro=False):
            self.shape = tuple(shape)
            self.dtype = dtype
            self._ptr = ptr
            self._ro = ro
            self.is_cuda = True
            self.device = SimpleNamespace(type="cuda", index=0)

        def data_ptr(self):
            return self._ptr

        def numel(self):
            n = 1
            for d in self.shape:
                n *= d
            return n

        def is_contiguous(self):
            return True

    out = _FakeCuda((4, 32), "bfloat16", 0x100000)
    x = _FakeCuda((4, 64), "bfloat16", 0x200000)
    idx = _FakeCuda((3,), "int32", 0x300000)
    dw = _FakeCuda((3, 16), "bfloat16", 0x400000)

    with pytest.raises(TypeError, match="non-bool"):
        add_sparse_col_residual(out, x, idx, dw, out_col_offset=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="non-bool"):
        add_sparse_col_residual(out, x, idx, dw, out_stride=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="does not match out.shape"):
        add_sparse_col_residual(out, x, idx, dw, out_stride=16)
    with pytest.raises(ValueError, match="out_col_offset"):
        add_sparse_col_residual(out, x, idx, dw, out_col_offset=20)
    with pytest.raises(ValueError, match="out.shape\\[0\\]"):
        add_sparse_col_residual(_FakeCuda((3, 32), "bfloat16", 0x100000), x, idx, dw)
    with pytest.raises(ValueError, match="k_hot"):
        add_sparse_col_residual(
            out, x, _FakeCuda((0,), "int32", 0x300000), _FakeCuda((0, 16), "bfloat16", 0x400000)
        )
    with pytest.raises(ValueError, match="overlap"):
        add_sparse_col_residual(out, x, idx, _FakeCuda((3, 16), "bfloat16", 0x100010))
    with pytest.raises(RuntimeError, match="read-only"):
        add_sparse_col_residual(_FakeCuda((4, 32), "bfloat16", 0x100000, ro=True), x, idx, dw)
    with pytest.raises(ValueError, match="aligned"):
        add_sparse_col_residual(_FakeCuda((4, 32), "bfloat16", 0x100001), x, idx, dw)
    with pytest.raises(ValueError, match="int32 max"):
        add_sparse_col_residual(out, _FakeCuda((4, 0x80000000), "bfloat16", 0x200000), idx, dw)
    with pytest.raises(ValueError, match="int32 max"):
        add_sparse_col_residual(
            out,
            x,
            _FakeCuda((0x80000000,), "int32", 0x300000),
            _FakeCuda((0x80000000, 16), "bfloat16", 0x400000),
        )
    # Alignment checks for x, col_indices, delta_w, plus numel == 0 early return skipping alignment
    with pytest.raises(ValueError, match="aligned"):
        add_sparse_col_residual(out, _FakeCuda((4, 64), "bfloat16", 0x200001), idx, dw)
    with pytest.raises(ValueError, match="aligned"):
        add_sparse_col_residual(out, x, _FakeCuda((3,), "int32", 0x300002), dw)
    with pytest.raises(ValueError, match="aligned"):
        add_sparse_col_residual(out, x, idx, _FakeCuda((3, 16), "bfloat16", 0x400001))
    empty_out = _FakeCuda((0, 32), "bfloat16", 0x100001)
    assert add_sparse_col_residual(empty_out, _FakeCuda((0, 64), "bfloat16", 0x200001), idx, dw) is empty_out
    with pytest.raises(ValueError, match="epilogue"):
        add_sparse_col_residual(out, x, idx, dw, epilogue="silu")


@pytest.mark.compile
@pytest.mark.parametrize("target", ["sm_120a", "sm_100f"])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
@pytest.mark.parametrize("epilogue", ["none", "relu2"])
@pytest.mark.parametrize("pdl", [True, False])
def test_sparse_col_residual_compile_ptx_strict(target: str, dtype: str, epilogue: str, pdl: bool):
    from sleek._aot import compile_cute_factory_aot

    dt_tag = {"bfloat16": "bf16", "float16": "f16", "float32": "f32"}[dtype]
    pdl_s = pdl_tag(pdl)
    art = compile_cute_factory_aot(
        "sleek.quant._sparse_col_cute",
        "make_sparse_col_residual_kernel",
        factory_kwargs=dict(dtype=dtype, epilogue=epilogue, pdl=pdl),
        target=target,
        name=f"sleek_sparse_col_res_{dt_tag}_{epilogue}{pdl_s}",
        allow_spill=False,
        frontend_next=True,
    )
    assert type(art.stack_bytes) is int and art.stack_bytes == 0
    ptx_src = Path(art.ptx_path).read_text(encoding="utf-8")
    # Only the single 256 B sm_x buffer (no sm_idx integer array in SMEM)
    assert "st.shared.u32" not in ptx_src and "st.shared.s32" not in ptx_src and "st.shared.b32" not in ptx_src
    reports = sleek_ptx.lint_text(ptx_src)
    assert sleek_ptx.verdict(reports) in ("pass", "vacuous"), sleek_ptx.reasons(reports)
    assert not any(r.get("rule") == "SLK-BAR-002" for r in reports), reports
    if pdl:
        pdl_rep = sleek_ptx.pdl_lint_text(ptx_src)
        assert pdl_rep.get("entry_wait_ok") is True, pdl_rep
        assert not any(r.get("rule") == "SLK-PDL-003" for r in pdl_rep.get("findings", [])), pdl_rep
    chk_ptx = sleek_ptx.check_artifact(
        path=art.ptx_path,
        max_stack=0,
        strict=True,
        pdl_entry_wait=pdl,
        pdl_expected=pdl,
    )
    assert chk_ptx.get("ok") is True, chk_ptx
    assert art.device_elfs >= 1


@pytest.mark.compile
def test_sparse_col_residual_offline_aot_hit(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("SLEEK_HOME", str(tmp_path))
    monkeypatch.delenv("SLEEK_AOT_OFFLINE", raising=False)
    arts = precompile_sparse_col_residual_kernels(
        "sm_120a",
        dtypes=("bfloat16",),
        epilogues=("none", "relu2"),
        pdl=True,
    )
    assert len(arts) == 2
    assert all(type(a.stack_bytes) is int and a.stack_bytes == 0 for a in arts)

    monkeypatch.setenv("SLEEK_AOT_OFFLINE", "1")
    from sleek._aot import compile_cute_factory_aot

    art_hit = compile_cute_factory_aot(
        "sleek.quant._sparse_col_cute",
        "make_sparse_col_residual_kernel",
        factory_kwargs=dict(dtype="bfloat16", epilogue="relu2", pdl=True),
        target="sm_120a",
        name=f"sleek_sparse_col_res_bf16_relu2{pdl_tag(True)}",
        allow_spill=False,
        frontend_next=True,
    )
    assert art_hit.cached is True
    assert type(art_hit.stack_bytes) is int and art_hit.stack_bytes == 0


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
@pytest.mark.parametrize("epilogue", ["none", "relu2"])
@pytest.mark.parametrize("k_hot", [1, 4, 16, 20])
@pytest.mark.parametrize("M", [1, 3, 4, 16, 65])
def test_add_sparse_col_residual_gpu_parity(dtype: str, epilogue: str, k_hot: int, M: int):
    rng = np.random.default_rng(1000 + k_hot * 17 + M)
    K = 96
    N = 259  # odd tail across 256-col tile boundary -> exercises scalar fallback
    out_np = (rng.standard_normal((M, N)) * 0.5).astype(np.float32)
    x_np = rng.standard_normal((M, K)).astype(np.float32)
    idx_np = rng.choice(K, size=k_hot, replace=False).astype(np.int32)
    dw_np = (rng.standard_normal((k_hot, N)) * 0.25).astype(np.float32)

    out_g = _to_sleek_cuda(out_np, dtype)
    x_g = _to_sleek_cuda(x_np, dtype)
    idx_g = sleek.from_numpy(idx_np).to("cuda")
    dw_g = _to_sleek_cuda(dw_np, dtype)

    add_sparse_col_residual(out_g, x_g, idx_g, dw_g, epilogue=epilogue, pdl=True)
    sleek.cuda.synchronize()

    got = _sleek_to_f64_cpu(out_g)
    want = _ref_sparse_col(
        _sleek_to_f64_cpu(_to_sleek_cuda(out_np, dtype)),
        _sleek_to_f64_cpu(x_g),
        idx_np,
        _sleek_to_f64_cpu(dw_g),
        epilogue=epilogue,
    )
    rtol, atol = (1e-2, 2e-2) if dtype == "bfloat16" else ((2e-3, 3e-3) if dtype == "float16" else (1e-5, 1e-5))
    np.testing.assert_allclose(got, want, rtol=rtol, atol=atol)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
@pytest.mark.parametrize("vec2_case", ["aligned_slice", "odd_offset", "unaligned_ptr"])
def test_add_sparse_col_residual_gpu_slices_and_alignment(dtype: str, vec2_case: str):
    rng = np.random.default_rng(77)
    M, K, k_hot = 9, 64, 18
    if vec2_case == "aligned_slice":
        N, out_stride, col_off, ptr_shift = 256, 320, 32, 0
    elif vec2_case == "odd_offset":
        N, out_stride, col_off, ptr_shift = 128, 193, 7, 0
    else:
        # shift base pointer by 1 element (2 B BF16/FP16, 4 B FP32) to force scalar fallback
        N, out_stride, col_off, ptr_shift = 256, 256, 0, 1

    out_full_np = rng.standard_normal((M, out_stride + ptr_shift)).astype(np.float32)
    x_np = rng.standard_normal((M, K)).astype(np.float32)
    idx_np = rng.choice(K, size=k_hot, replace=False).astype(np.int32)
    dw_np = (rng.standard_normal((k_hot, N)) * 0.2).astype(np.float32)

    out_backing = _to_sleek_cuda(out_full_np, dtype)
    if ptr_shift > 0:
        # Build genuine misaligned contiguous view from flat 1-D slice
        flat = _to_sleek_cuda(out_full_np.reshape(-1), dtype)
        out_g = flat[ptr_shift : ptr_shift + M * out_stride].view(M, out_stride)
        out_init_cpu = _sleek_to_f64_cpu(out_g)
    else:
        out_g = out_backing
        out_init_cpu = _sleek_to_f64_cpu(out_backing)

    x_g = _to_sleek_cuda(x_np, dtype)
    idx_g = sleek.from_numpy(idx_np).to("cuda")
    dw_g = _to_sleek_cuda(dw_np, dtype)

    add_sparse_col_residual(
        out_g,
        x_g,
        idx_g,
        dw_g,
        epilogue="relu2",
        out_col_offset=col_off,
        out_stride=out_stride,
        pdl=False,
    )
    sleek.cuda.synchronize()

    got = _sleek_to_f64_cpu(out_g)
    want = _ref_sparse_col(
        out_init_cpu,
        _sleek_to_f64_cpu(x_g),
        idx_np,
        _sleek_to_f64_cpu(dw_g),
        epilogue="relu2",
        out_col_offset=col_off,
    )
    # Untouched columns must be bit-identical
    if col_off > 0:
        np.testing.assert_array_equal(got[:, :col_off], out_init_cpu[:, :col_off])
    if col_off + N < out_stride:
        np.testing.assert_array_equal(got[:, col_off + N :], out_init_cpu[:, col_off + N :])
    rtol, atol = (1e-2, 2e-2) if dtype == "bfloat16" else ((2e-3, 3e-3) if dtype == "float16" else (1e-5, 1e-5))
    np.testing.assert_allclose(got, want, rtol=rtol, atol=atol)


@pytest.mark.gpu
def test_add_sparse_col_residual_gpu_nan_oob_zero_and_cudagraph():
    # 1a. Finite relu2 & NaN propagation in `out` (under relu2, NaN stays NaN, negatives clamp to 0.0)
    out_np = np.array([[-2.0, np.nan, 3.0, -0.5]], dtype=np.float32)
    x_fin = np.array([[1.0, 2.0, 1.5, 4.0]], dtype=np.float32)
    idx_np = np.array([0, 2], dtype=np.int32)
    dw_np = np.array([[0.5, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    out_g = _to_sleek_cuda(out_np, "float32")
    add_sparse_col_residual(
        out_g,
        _to_sleek_cuda(x_fin, "float32"),
        sleek.from_numpy(idx_np).to("cuda"),
        _to_sleek_cuda(dw_np, "float32"),
        epilogue="relu2",
    )
    sleek.cuda.synchronize()
    got = _sleek_to_f64_cpu(out_g)
    assert got[0, 0] == 0.0
    assert np.isnan(got[0, 1])
    assert got[0, 2] == 20.25
    assert got[0, 3] == 0.0

    # 1b. NaN propagation in `x[m, hot_col]` under relu2 (IEEE: NaN * dw + out = NaN -> relu2 = NaN)
    out_nan_x = _to_sleek_cuda(np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32), "float32")
    x_nan = np.array([[1.0, 2.0, np.nan, 4.0]], dtype=np.float32)
    add_sparse_col_residual(
        out_nan_x,
        _to_sleek_cuda(x_nan, "float32"),
        sleek.from_numpy(idx_np).to("cuda"),
        _to_sleek_cuda(dw_np, "float32"),
        epilogue="relu2",
    )
    sleek.cuda.synchronize()
    assert np.all(np.isnan(_sleek_to_f64_cpu(out_nan_x)))

    # 1c. BF16 & FP16 NaN, -0.0, +Inf, -Inf under relu2
    special = np.array([[np.nan, -0.0, np.inf, -np.inf]], dtype=np.float32)
    x_zero = np.zeros((1, 4), dtype=np.float32)
    idx_s = np.array([0], dtype=np.int32)
    dw_zero = np.zeros((1, 4), dtype=np.float32)
    for dt_s in ("bfloat16", "float16"):
        out_sp = _to_sleek_cuda(special, dt_s)
        add_sparse_col_residual(
            out_sp,
            _to_sleek_cuda(x_zero, dt_s),
            sleek.from_numpy(idx_s).to("cuda"),
            _to_sleek_cuda(dw_zero, dt_s),
            epilogue="relu2",
        )
        sleek.cuda.synchronize()
        got_sp = _sleek_to_f64_cpu(out_sp)
        assert np.isnan(got_sp[0, 0])
        assert got_sp[0, 1] == 0.0
        assert np.isposinf(got_sp[0, 2])
        assert got_sp[0, 3] == 0.0

    # 2. OOB col_indices contribute 0.0 with zero illegal memory access
    out_oob_np = np.full((5, 258), 1.5, dtype=np.float32)
    x_oob_np = np.full((5, 32), 7.0, dtype=np.float32)
    idx_oob = np.array([-1, -2147483648, 32, 999999, 0x7FFFFFFF], dtype=np.int32)
    dw_oob = np.ones((5, 258), dtype=np.float32) * 3.0
    out_oob_g = _to_sleek_cuda(out_oob_np, "bfloat16")
    add_sparse_col_residual(
        out_oob_g,
        _to_sleek_cuda(x_oob_np, "bfloat16"),
        sleek.from_numpy(idx_oob).to("cuda"),
        _to_sleek_cuda(dw_oob, "bfloat16"),
        epilogue="none",
    )
    sleek.cuda.synchronize()
    np.testing.assert_allclose(_sleek_to_f64_cpu(out_oob_g), out_oob_np, rtol=0.0, atol=0.0)

    # 3. Zero-row & zero-col early return
    out_empty = sleek.empty((0, 64), dtype=sleek.bfloat16, device="cuda")
    x_empty = sleek.empty((0, 32), dtype=sleek.bfloat16, device="cuda")
    ret = add_sparse_col_residual(
        out_empty,
        x_empty,
        sleek.from_numpy(np.array([0], dtype=np.int32)).to("cuda"),
        _to_sleek_cuda(np.ones((1, 64), dtype=np.float32), "bfloat16"),
    )
    assert ret is out_empty
    out_zero_n = sleek.empty((4, 0), dtype=sleek.bfloat16, device="cuda")
    ret_n = add_sparse_col_residual(
        out_zero_n,
        _to_sleek_cuda(np.ones((4, 16), dtype=np.float32), "bfloat16"),
        sleek.from_numpy(np.array([0], dtype=np.int32)).to("cuda"),
        sleek.empty((1, 0), dtype=sleek.bfloat16, device="cuda"),
    )
    assert ret_n is out_zero_n

    # 4. CUDAGraph capture & replay (after warm-up)
    rng = np.random.default_rng(313)
    M, N, K, k_hot = 8, 256, 64, 17
    base_np = rng.standard_normal((M, N)).astype(np.float32)
    x_np = rng.standard_normal((M, K)).astype(np.float32)
    idx_np = rng.choice(K, size=k_hot, replace=False).astype(np.int32)
    dw_np = rng.standard_normal((k_hot, N)).astype(np.float32) * 0.25

    out_cap = _to_sleek_cuda(base_np, "bfloat16")
    x_cap = _to_sleek_cuda(x_np, "bfloat16")
    idx_cap = sleek.from_numpy(idx_np).to("cuda")
    dw_cap = _to_sleek_cuda(dw_np, "bfloat16")

    # Warm-up
    add_sparse_col_residual(out_cap, x_cap, idx_cap, dw_cap, epilogue="none", pdl=True)
    sleek.cuda.synchronize()

    # Record graph
    out_cap.copy_(_to_sleek_cuda(base_np, "bfloat16"))
    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g):
        add_sparse_col_residual(out_cap, x_cap, idx_cap, dw_cap, epilogue="none", pdl=True)
    g.replay()
    sleek.cuda.synchronize()
    got_g = _sleek_to_f64_cpu(out_cap)

    out_eag = _to_sleek_cuda(base_np, "bfloat16")
    add_sparse_col_residual(out_eag, x_cap, idx_cap, dw_cap, epilogue="none", pdl=True)
    sleek.cuda.synchronize()
    np.testing.assert_array_equal(
        out_cap.view(_dtype_by_name("uint16")).cpu().numpy(),
        out_eag.view(_dtype_by_name("uint16")).cpu().numpy(),
    )
    want_g = _ref_sparse_col(_sleek_to_f64_cpu(_to_sleek_cuda(base_np, "bfloat16")), _sleek_to_f64_cpu(x_cap), idx_np, _sleek_to_f64_cpu(dw_cap))
    np.testing.assert_allclose(got_g, want_g, rtol=1e-2, atol=2e-2)

    # 5. Live runner ABI verification, PDL metadata check & cold miss during CUDAGraph capture
    from sleek._errors import CaptureError
    from sleek.quant import _sparse_col as sc

    eff_tgt = str(resolve_target(None))
    runner_pdl = _get_sparse_col_residual_runner(eff_tgt, "bfloat16", "none", True)
    _verify_param_types(runner_pdl._cobj, _EXPECTED_PARAM_TYPES, f"sleek_sparse_col_res_bf16_none{pdl_tag(True)}")
    assert runner_pdl.pdl is True
    runner_nopdl = _get_sparse_col_residual_runner(eff_tgt, "bfloat16", "none", False)
    _verify_param_types(runner_nopdl._cobj, _EXPECTED_PARAM_TYPES, f"sleek_sparse_col_res_bf16_none{pdl_tag(False)}")
    assert runner_nopdl.pdl is False
    with sc._RUNNER_CACHE_LOCK:
        sc._RUNNER_CACHE.clear()
    out_cm = _to_sleek_cuda(base_np, "float16")
    x_cm = _to_sleek_cuda(x_np, "float16")
    dw_cm = _to_sleek_cuda(dw_np, "float16")
    g_cm = sleek.cuda.CUDAGraph()
    with pytest.raises(CaptureError):
        with sleek.cuda.graph(g_cm):
            add_sparse_col_residual(out_cm, x_cm, idx_cap, dw_cm, epilogue="relu2", pdl=False)


@pytest.mark.gpu
def test_nvfp4_audit_extract_add_sparse_col_residual_gpu():
    rng = np.random.default_rng(2026)
    M, N, K = 13, 256, 64
    w_ref = rng.standard_normal((N, K)).astype(np.float32) * 0.2
    w_ref[:, [7, 19, 45]] *= 30.0  # massive outlier columns
    x_np = rng.standard_normal((M, K)).astype(np.float32) * 0.1
    x_np[:, [7, 19, 45]] *= 50.0  # massive activations on those columns

    nv_pack = pack_nvfp4_modelopt_np(w_ref)
    w_q = sq.dequantize_nvfp4_modelopt_np(*nv_pack).astype(np.float32)
    act_rms = np.sqrt(np.mean(x_np.astype(np.float64) ** 2, axis=0)).astype(np.float32)

    audit = audit_quant_columns(w_ref, nv_pack, act_rms=act_rms, top_k=3)
    hot_cols = sorted(int(c) for c in audit.top_k_indices.tolist())
    assert hot_cols == [7, 19, 45]

    res = extract_sparse_col_residual(w_ref, nv_pack, hot_cols, dtype="float32")
    y_ref = x_np.astype(np.float64) @ w_ref.astype(np.float64).T
    y_q = (x_np.astype(np.float64) @ w_q.astype(np.float64).T).astype(np.float32)

    out_g = _to_sleek_cuda(y_q, "float32")
    x_g = _to_sleek_cuda(x_np, "float32")
    add_sparse_col_residual(out_g, x_g, res.col_indices.to("cuda"), res.delta_w.to("cuda"), epilogue="none")
    sleek.cuda.synchronize()
    y_rep = _sleek_to_f64_cpu(out_g)

    err_before = float(np.linalg.norm(y_q.astype(np.float64) - y_ref) / np.linalg.norm(y_ref))
    err_after = float(np.linalg.norm(y_rep - y_ref) / np.linalg.norm(y_ref))
    assert err_after < err_before * 0.1
    # Exact match against replacing only hot_cols with w_ref
    w_exact_hot = w_q.astype(np.float64).copy()
    w_exact_hot[:, hot_cols] = w_ref[:, hot_cols].astype(np.float64)
    np.testing.assert_allclose(y_rep, x_np.astype(np.float64) @ w_exact_hot.T, rtol=1e-4, atol=1e-4)
