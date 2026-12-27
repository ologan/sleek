# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU unit & 5-target CuTe AOT compile tests for Layer-2/3 block-scaled kernel factories & guards."""
from __future__ import annotations

import ast
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

import sleek_ptx
from sleek import _capture
from sleek._aot import compile_cute_factory_aot, dsl_ptx_for
from sleek._errors import CaptureError
from sleek.quant._blockscaled import (
    cutlass_128x4_scale_bytes,
    list_fp8_block_quant_aot_specs,
    list_nvfp4_quant_aot_specs,
    nvfp4_amax_dual_grid,
    nvfp4_amax_grid_x,
    nvfp4_quant_col_spec,
    nvfp4_quant_row_spec,
    nvfp4_quant_weight_2d_spec,
    nvfp4_scale_buffer_bytes,
    supports_hw_e2m1_sr,
    validate_fp8_1x128_quant,
    validate_fp8_128x128_quant,
    validate_mx8_col_quant,
    validate_mx8_dual_quant,
    validate_mx8_row_quant,
    validate_nvfp4_amax,
    validate_nvfp4_col_quant,
    validate_nvfp4_dual_amax,
    validate_nvfp4_layout,
    validate_nvfp4_row_quant,
    validate_nvfp4_weight_2d_quant,
    validate_splitk_reduce_scaled,
)
from sleek.splitk._reduce_cute import (
    list_splitk_reduce_scaled_aot_specs,
    make_nvfp4_splitk_reduce,
    make_splitk_reduce_scaled_kernel,
    splitk_reduce_scaled_spec,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_ROOT = REPO_ROOT / "python" / "sleek"
FIVE_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100a", "sm_100f", "sm_103f", "sm_107f")
_ENTRY_PARAMS_RE = re.compile(r"\.entry\s+[A-Za-z0-9_.$]+\s*\((.*?)\)", re.S)


class _MockCudaTensor:
    """Mock CUDA tensor supporting shape, dtype, data_ptr, contiguity, strides, device, and _ro."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: str = "bfloat16",
        ptr: int = 0x100000,
        *,
        is_cuda: bool = True,
        contiguous: bool = True,
        strides: tuple[int, ...] | None = None,
        device: str | None = None,
        readonly: bool = False,
    ) -> None:
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self._ptr = int(ptr)
        self.is_cuda = is_cuda
        self._contiguous = contiguous
        self._strides = strides
        self.device = device
        self._ro = bool(readonly)

    def data_ptr(self) -> int:
        return self._ptr

    def is_contiguous(self) -> bool:
        return self._contiguous

    def stride(self) -> tuple[int, ...]:
        if self._strides is not None:
            return self._strides
        st: list[int] = []
        acc = 1
        for d in reversed(self.shape):
            st.append(acc)
            acc *= max(1, int(d))
        return tuple(reversed(st))


class _BareFakeTensor:
    """Minimal fake tensor WITHOUT ``is_contiguous``, ``dtype``, or ``device``."""

    def __init__(
        self,
        ptr: int,
        shape: tuple[int, ...] = (16, 64),
        *,
        readonly: bool = False,
    ) -> None:
        self._ptr = int(ptr)
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        if readonly:
            self._ro = True

    def data_ptr(self) -> int:
        return self._ptr


# ---------------------------------------------------------------------------
# 1. Hygiene, SPDX, No-Future-Annotations, No-Raw-PTX & Strict Layer-DAG Audits
# ---------------------------------------------------------------------------


def test_new_modules_spdx_clean_imports_and_strict_dag() -> None:
    l2_files = [
        PKG_ROOT / "quant" / "_blockscaled" / "__init__.py",
        PKG_ROOT / "quant" / "_blockscaled" / "_nvfp4_cute.py",
        PKG_ROOT / "quant" / "_blockscaled" / "_fp8_block_cute.py",
        PKG_ROOT / "quant" / "_blockscaled" / "_validation.py",
    ]
    l3_files = [
        PKG_ROOT / "splitk" / "_reduce_cute.py",
    ]
    cute_factory_files = [
        PKG_ROOT / "quant" / "_blockscaled" / "_nvfp4_cute.py",
        PKG_ROOT / "quant" / "_blockscaled" / "_fp8_block_cute.py",
        PKG_ROOT / "splitk" / "_reduce_cute.py",
    ]

    forbidden_top = {"cutlass", "cuda", "torch", "numpy"}
    forbidden_l2_sleek = {
        "algorithms",
        "blockwise_fp8",
        "fuse",
        "mla",
        "paged_kv",
        "splitk",
        "ssm",
        "tma_reduce",
        "autotune",
        "models",
        "remote",
        "testing",
        "_compile",
        "autograd",
        "_attention",
        "_attn_fp8",
        "torch",
        "_cli",
        "__main__",
    }
    forbidden_l3_sleek = forbidden_l2_sleek  # splitk/_reduce_cute.py must import Layer 0..2 only

    for path in (*l2_files, *l3_files):
        text = path.read_text(encoding="utf-8")
        head = text.splitlines()[:6]
        assert any("SPDX-License-Identifier: BSD-3-Clause" in line for line in head), path
        assert any("SPDX-FileCopyrightText:" in line for line in head), path

        tree = ast.parse(text, filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_top, (path, alias.name)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                assert node.module.split(".")[0] not in forbidden_top, (path, node.module)

        forbidden_pkgs = forbidden_l3_sleek if path in l3_files else forbidden_l2_sleek
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("sleek."):
                        pkg = alias.name.split(".")[1]
                        assert pkg not in forbidden_pkgs, (path, node.lineno, alias.name)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module.startswith("sleek."):
                    pkg = node.module.split(".")[1]
                    assert pkg not in forbidden_pkgs, (path, node.lineno, node.module)

    for path in cute_factory_files:
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                names = [a.name for a in node.names]
                assert "annotations" not in names, f"{path} must NOT use from __future__ import annotations"
        assert ".entry" not in text, f"{path} contains forbidden .entry string"
        assert ".version" not in text, f"{path} contains forbidden .version string"

    assert make_nvfp4_splitk_reduce is make_splitk_reduce_scaled_kernel


def test_helper_sizing_and_specs() -> None:
    assert cutlass_128x4_scale_bytes(0, 4) == 0
    assert cutlass_128x4_scale_bytes(1, 1) == 512
    assert cutlass_128x4_scale_bytes(128, 4) == 512
    assert cutlass_128x4_scale_bytes(129, 5) == 2048
    assert nvfp4_scale_buffer_bytes(0, 16) == 0
    assert nvfp4_scale_buffer_bytes(128, 64) == 512
    assert nvfp4_amax_grid_x(0) == 1
    assert nvfp4_amax_grid_x(4096, rht_mode="row") == 2
    assert nvfp4_amax_grid_x(4096, rht_mode="col", rows=64, cols=256) == 8
    assert nvfp4_amax_dual_grid(0, 0) == (1, 1)
    assert nvfp4_amax_dual_grid(4096, 50304) == (1, (50304 + 127) // 128)
    assert supports_hw_e2m1_sr("sm_100a") is True
    assert supports_hw_e2m1_sr("sm_120a") is False
    assert supports_hw_e2m1_sr("sm_100f") is False

    # Bool-as-int rejection on public sizing helpers (HIGH-4 + MINOR-2 numpy.bool_)
    import numpy as np

    for bad_call in (
        lambda: cutlass_128x4_scale_bytes(True, 4),  # type: ignore[arg-type]
        lambda: cutlass_128x4_scale_bytes(128, False),  # type: ignore[arg-type]
        lambda: cutlass_128x4_scale_bytes(np.bool_(True), 4),  # type: ignore[arg-type]
        lambda: nvfp4_scale_buffer_bytes(True, 16),  # type: ignore[arg-type]
        lambda: nvfp4_scale_buffer_bytes(16, True),  # type: ignore[arg-type]
        lambda: nvfp4_scale_buffer_bytes(np.bool_(True), 16),  # type: ignore[arg-type]
        lambda: nvfp4_amax_grid_x(True),  # type: ignore[arg-type]
        lambda: nvfp4_amax_grid_x(np.bool_(False)),  # type: ignore[arg-type]
        lambda: nvfp4_amax_grid_x(64, rht_mode="col", rows=True, cols=16),  # type: ignore[arg-type]
        lambda: nvfp4_amax_grid_x(64, rht_mode="col", rows=16, cols=False),  # type: ignore[arg-type]
        lambda: nvfp4_amax_dual_grid(True, 16),  # type: ignore[arg-type]
        lambda: nvfp4_amax_dual_grid(16, False),  # type: ignore[arg-type]
        lambda: nvfp4_amax_dual_grid(np.bool_(True), 16),  # type: ignore[arg-type]
        lambda: nvfp4_amax_dual_grid(16, 16, max_ctas=True),  # type: ignore[arg-type]
        lambda: nvfp4_amax_dual_grid(16, 16, max_gx_m=True),  # type: ignore[arg-type]
    ):
        with pytest.raises(TypeError, match="not bool"):
            bad_call()

    # FP8 block specs explicitly include frontend_next=True (MINOR)
    fp8_specs = list_fp8_block_quant_aot_specs("sm_120a")
    assert len(fp8_specs) == 4
    assert all(sp["mod_name"] == "sleek.quant._blockscaled._fp8_block_cute" for sp in fp8_specs)
    assert all(sp.get("frontend_next") is True for sp in fp8_specs)
    assert all("cutlass" not in sp["name"].lower() for sp in fp8_specs)

    # NVFP4 specs default + optional include_rht/include_sr/include_single_emit (MEDIUM-2)
    nv_specs_default = list_nvfp4_quant_aot_specs("sm_120a", in_dtypes=("bfloat16",))
    assert len(nv_specs_default) == 10
    assert all(sp["mod_name"] == "sleek.quant._blockscaled._nvfp4_cute" for sp in nv_specs_default)

    nv_specs_full_120 = list_nvfp4_quant_aot_specs(
        "sm_120a", in_dtypes=("bfloat16",), include_rht=True, include_sr=True, include_single_emit=True
    )
    assert len(nv_specs_full_120) == 18
    names_120 = [sp["name"] for sp in nv_specs_full_120]
    assert len(set(names_120)) == 18
    assert any("_rht1_sr_" in nm for nm in names_120)
    assert any("_r_" in nm and "qw2d" in nm for nm in names_120)
    assert any("_c_" in nm and "qw2d" in nm for nm in names_120)

    nv_specs_full_100a = list_nvfp4_quant_aot_specs("sm_100a", in_dtypes=("bfloat16",), include_sr=True)
    assert any("_hwsr" in sp["name"] for sp in nv_specs_full_100a)

    sk_specs = list_splitk_reduce_scaled_aot_specs("sm_120a")
    assert len(sk_specs) == 6
    assert all(sp["mod_name"] == "sleek.splitk._reduce_cute" for sp in sk_specs)


# ---------------------------------------------------------------------------
# 2. Complete §3.2 Up-Front Precondition Guard Matrix Unit Tests
# ---------------------------------------------------------------------------


def test_validate_mx8_row_quant_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    for dt in ("bfloat16", "float16", "float32"):
        x = _MockCudaTensor((1, 32), dt, 0x100000)
        q = _MockCudaTensor((1, 32), "float8_e4m3fn", 0x200000)
        q_sf = _MockCudaTensor((512,), "float8_e8m0fnu", 0x300000)
        assert validate_mx8_row_quant(x, q, q_sf, sf_layout="cutlass_128x4") == (1, 32, dt)
        assert validate_mx8_row_quant(x, None, None, sf_layout="cutlass_128x4") == (1, 32, dt)

    # MXFP8_FLAT at K=32 has 1 B row stride on q_sf -> MUST BE ALLOWED
    x_flat = _MockCudaTensor((5, 32), "bfloat16", 0x100000)
    q_flat = _MockCudaTensor((5, 32), "float8_e4m3fn", 0x200000)
    sf_flat_2d = _MockCudaTensor((5, 1), "uint8", 0x300000, strides=(1, 1))
    sf_flat_1d = _MockCudaTensor((5,), "uint8", 0x300000)
    assert validate_mx8_row_quant(x_flat, q_flat, sf_flat_2d, sf_layout="flat_2d") == (5, 32, "bfloat16")
    assert validate_mx8_row_quant(x_flat, q_flat, sf_flat_1d, sf_layout="flat_2d") == (5, 32, "bfloat16")

    # MX8_E5M2 via dtype_name
    q_e5m2 = _MockCudaTensor((5, 32), "float8_e5m2", 0x200000)
    assert validate_mx8_row_quant(x_flat, q_e5m2, sf_flat_2d, sf_layout="flat_2d", dtype_name="float8_e5m2") == (
        5,
        32,
        "bfloat16",
    )
    assert validate_mx8_row_quant(x_flat, q_flat, sf_flat_2d, sf_layout="flat_2d", dtype_name="bfloat16") == (
        5,
        32,
        "bfloat16",
    )
    with pytest.raises(TypeError, match="float8_e5m2"):
        validate_mx8_row_quant(x_flat, q_flat, sf_flat_2d, sf_layout="flat_2d", dtype_name="float8_e5m2")

    with pytest.raises(ValueError, match="sf_layout"):
        validate_mx8_row_quant(x_flat, q_flat, sf_flat_2d, sf_layout="sm103_8x4x4")

    for bad_shape in ((32,), (0, 32), (-1, 32), (4, 0), (4, 16), (4, 48), (4, -32)):
        with pytest.raises(ValueError):
            validate_mx8_row_quant(_MockCudaTensor(bad_shape, "bfloat16", 0x100000))

    # HIGH-1: M > 0x7FFFFFFF, K > 0x7FFFFFFF, M*(K//32) > 2**31-128, scale_bytes > 0x7FFFFFFF
    with pytest.raises(ValueError, match="Int32"):
        validate_mx8_row_quant(_MockCudaTensor((0x80000000, 32), "bfloat16", 0x100000))
    with pytest.raises(ValueError, match="Int32"):
        validate_mx8_row_quant(_MockCudaTensor((1, 0x80000000), "bfloat16", 0x100000))
    with pytest.raises(ValueError, match="Int32"):
        validate_mx8_row_quant(_MockCudaTensor((1 << 25, 2048), "bfloat16", 0x100000))
    # M = 1<<29, K = 32: M*(K//32) = 536M <= 2**31-128, BUT cutlass_128x4 scale_bytes = 2**31 > 0x7FFFFFFF!
    with pytest.raises(ValueError, match="scale_bytes"):
        validate_mx8_row_quant(_MockCudaTensor((1 << 29, 32), "bfloat16", 0x100000), sf_layout="cutlass_128x4")

    # HIGH-2: non-CUDA, cross-device CUDA, read-only outputs
    with pytest.raises(TypeError, match="CUDA"):
        validate_mx8_row_quant(_MockCudaTensor((4, 32), "bfloat16", 0x100000, is_cuda=False))
    with pytest.raises(TypeError):
        validate_mx8_row_quant(_MockCudaTensor((4, 32), "int8", 0x100000))
    with pytest.raises(TypeError):
        validate_mx8_row_quant(x_flat, q_flat, sf_flat_2d, sf_layout="flat_2d", dtype_name="int8")
    with pytest.raises(ValueError, match="same device"):
        validate_mx8_row_quant(
            _MockCudaTensor((5, 32), "bfloat16", 0x100000, device="cuda:0"),
            _MockCudaTensor((5, 32), "float8_e4m3fn", 0x200000, device="cuda:1"),
            _MockCudaTensor((5, 1), "uint8", 0x300000, device="cuda:0"),
            sf_layout="flat_2d",
        )
    with pytest.raises(RuntimeError, match="read-only"):
        validate_mx8_row_quant(
            x_flat, _MockCudaTensor((5, 32), "float8_e4m3fn", 0x200000, readonly=True), sf_flat_2d, sf_layout="flat_2d"
        )
    with pytest.raises(RuntimeError, match="read-only"):
        validate_mx8_row_quant(
            x_flat, q_flat, _MockCudaTensor((5, 1), "uint8", 0x300000, readonly=True), sf_layout="flat_2d"
        )

    # HIGH-3: input/output & output/output overlap (exact & partial byte range)
    with pytest.raises(ValueError, match="alias or overlap"):
        validate_mx8_row_quant(x_flat, _MockCudaTensor((5, 32), "float8_e4m3fn", 0x100020), sf_flat_2d, sf_layout="flat_2d")
    with pytest.raises(ValueError, match="alias or overlap"):
        validate_mx8_row_quant(x_flat, q_flat, _MockCudaTensor((5, 1), "uint8", 0x200020), sf_layout="flat_2d")

    # Contiguity & alignment
    with pytest.raises(ValueError, match="contiguous"):
        validate_mx8_row_quant(_MockCudaTensor((4, 32), "bfloat16", 0x100000, contiguous=False))
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_mx8_row_quant(_MockCudaTensor((4, 32), "bfloat16", 0x100008))
    with pytest.raises(ValueError, match="row stride"):
        validate_mx8_row_quant(_MockCudaTensor((4, 32), "bfloat16", 0x100000, strides=(34, 1)))
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_mx8_row_quant(x_flat, _MockCudaTensor((5, 32), "float8_e4m3fn", 0x200008), sf_flat_2d, sf_layout="flat_2d")
    with pytest.raises(ValueError, match="row stride"):
        validate_mx8_row_quant(
            x_flat, _MockCudaTensor((5, 32), "float8_e4m3fn", 0x200000, strides=(40, 1)), sf_flat_2d, sf_layout="flat_2d"
        )
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_mx8_row_quant(x_flat, q_flat, _MockCudaTensor((5, 1), "uint8", 0x300008), sf_layout="flat_2d")

    # CaptureError
    with pytest.raises(CaptureError, match="'q'"):
        validate_mx8_row_quant(x_flat, None, sf_flat_2d, sf_layout="flat_2d", capturing=True)
    with pytest.raises(CaptureError, match="'q_sf'"):
        validate_mx8_row_quant(x_flat, q_flat, None, sf_layout="flat_2d", capturing=True)
    monkeypatch.setattr(_capture, "depth", 1)
    with pytest.raises(CaptureError, match="'q'"):
        validate_mx8_row_quant(x_flat, None, sf_flat_2d, sf_layout="flat_2d")


def test_validate_mx8_col_quant_matrix() -> None:
    for dt in ("bfloat16", "float16", "float32"):
        x = _MockCudaTensor((32, 16), dt, 0x100000)
        q = _MockCudaTensor((32, 16), "float8_e4m3fn", 0x200000)
        q_sf = _MockCudaTensor((512,), "float8_e8m0fnu", 0x300000)
        assert validate_mx8_col_quant(x, q, q_sf, sf_layout="cutlass_128x4") == (32, 16, dt)

    x_ok = _MockCudaTensor((32, 16), "bfloat16", 0x100000)
    q_ok = _MockCudaTensor((32, 16), "float8_e5m2", 0x200000)
    sf_ok = _MockCudaTensor((512,), "uint8", 0x300000)
    assert validate_mx8_col_quant(x_ok, q_ok, sf_ok) == (32, 16, "bfloat16")

    with pytest.raises(ValueError, match="cutlass_128x4"):
        validate_mx8_col_quant(x_ok, q_ok, sf_ok, sf_layout="flat_2d")

    for bad_shape in ((0, 16), (16, 16), (48, 16), (-32, 16), (32, 0), (32, 8), (32, 24), (32, -16)):
        with pytest.raises(ValueError):
            validate_mx8_col_quant(_MockCudaTensor(bad_shape, "bfloat16", 0x100000))

    # HIGH-1: M > 0x7FFFFFFF, K > 0x7FFFFFFF, (M//32)*K > 2**31-128, scale_bytes > 0x7FFFFFFF
    with pytest.raises(ValueError, match="Int32"):
        validate_mx8_col_quant(_MockCudaTensor((0x80000000, 16), "bfloat16", 0x100000))
    with pytest.raises(ValueError, match="Int32"):
        validate_mx8_col_quant(_MockCudaTensor((32, 0x80000000), "bfloat16", 0x100000))
    with pytest.raises(ValueError, match="Int32"):
        validate_mx8_col_quant(_MockCudaTensor((1 << 25, 2048), "bfloat16", 0x100000))
    # M = 32, K = 1<<29: (M//32)*K = 536M <= 2**31-128, BUT cutlass_128x4(K, 1) = 2**31 > 0x7FFFFFFF!
    with pytest.raises(ValueError, match="scale_bytes"):
        validate_mx8_col_quant(_MockCudaTensor((32, 1 << 29), "bfloat16", 0x100000))

    # HIGH-2 & HIGH-3: read-only, cross-device, overlap
    with pytest.raises(RuntimeError, match="read-only"):
        validate_mx8_col_quant(x_ok, _MockCudaTensor((32, 16), "float8_e4m3fn", 0x200000, readonly=True), sf_ok)
    with pytest.raises(RuntimeError, match="read-only"):
        validate_mx8_col_quant(x_ok, q_ok, _MockCudaTensor((512,), "uint8", 0x300000, readonly=True))
    with pytest.raises(ValueError, match="same device"):
        validate_mx8_col_quant(
            _MockCudaTensor((32, 16), "bfloat16", 0x100000, device="cuda:0"),
            _MockCudaTensor((32, 16), "float8_e4m3fn", 0x200000, device="cuda:1"),
            sf_ok,
        )
    with pytest.raises(ValueError, match="alias or overlap"):
        validate_mx8_col_quant(x_ok, _MockCudaTensor((32, 16), "float8_e4m3fn", 0x100010), sf_ok)
    with pytest.raises(ValueError, match="alias or overlap"):
        validate_mx8_col_quant(x_ok, q_ok, _MockCudaTensor((512,), "uint8", 0x200010))

    # Alignment & contiguity & CaptureError
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_mx8_col_quant(_MockCudaTensor((32, 16), "bfloat16", 0x100008), q_ok, sf_ok)
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_mx8_col_quant(x_ok, _MockCudaTensor((32, 16), "float8_e4m3fn", 0x200008), sf_ok)
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_mx8_col_quant(x_ok, q_ok, _MockCudaTensor((512,), "uint8", 0x300008))
    with pytest.raises(ValueError, match="contiguous"):
        validate_mx8_col_quant(_MockCudaTensor((32, 16), "bfloat16", 0x100000, contiguous=False), q_ok, sf_ok)
    with pytest.raises(CaptureError, match="'q'"):
        validate_mx8_col_quant(x_ok, None, sf_ok, capturing=True)
    with pytest.raises(CaptureError, match="'q_sf'"):
        validate_mx8_col_quant(x_ok, q_ok, None, capturing=True)


def test_validate_mx8_dual_quant_matrix() -> None:
    for dt in ("bfloat16", "float16"):
        x = _MockCudaTensor((32, 32), dt, 0x100000)
        qr = _MockCudaTensor((32, 32), "float8_e4m3fn", 0x200000)
        qc = _MockCudaTensor((32, 32), "float8_e4m3fn", 0x300000)
        qr_sf = _MockCudaTensor((512,), "float8_e8m0fnu", 0x400000)
        qc_sf = _MockCudaTensor((512,), "float8_e8m0fnu", 0x500000)
        assert validate_mx8_dual_quant(x, qr, qc, qr_sf, qc_sf) == (32, 32, dt)

    x_ok = _MockCudaTensor((32, 32), "bfloat16", 0x100000)
    qr_ok = _MockCudaTensor((32, 32), "float8_e4m3fn", 0x200000)
    qc_ok = _MockCudaTensor((32, 32), "float8_e4m3fn", 0x300000)
    qrsf_ok = _MockCudaTensor((512,), "uint8", 0x400000)
    qcsf_ok = _MockCudaTensor((512,), "uint8", 0x500000)

    # FP32 MUST be rejected on MX8 dual (bf16/f16 ONLY)
    with pytest.raises(TypeError):
        validate_mx8_dual_quant(_MockCudaTensor((32, 32), "float32", 0x100000), qr_ok, qc_ok, qrsf_ok, qcsf_ok)

    # HIGH-3: Mismatched explicit FP8 dtypes between qr and qc MUST raise TypeError
    with pytest.raises(TypeError, match="matching FP8 dtypes"):
        validate_mx8_dual_quant(
            x_ok,
            _MockCudaTensor((32, 32), "float8_e4m3fn", 0x200000),
            _MockCudaTensor((32, 32), "float8_e5m2", 0x300000),
            qrsf_ok,
            qcsf_ok,
        )
    # Matching e5m2 or raw uint8 is allowed
    assert validate_mx8_dual_quant(
        x_ok,
        _MockCudaTensor((32, 32), "float8_e5m2", 0x200000),
        _MockCudaTensor((32, 32), "float8_e5m2", 0x300000),
        qrsf_ok,
        qcsf_ok,
    ) == (32, 32, "bfloat16")
    assert validate_mx8_dual_quant(
        x_ok,
        _MockCudaTensor((32, 32), "float8_e4m3fn", 0x200000),
        _MockCudaTensor((32, 32), "uint8", 0x300000),
        qrsf_ok,
        qcsf_ok,
    ) == (32, 32, "bfloat16")

    with pytest.raises(ValueError, match="cutlass_128x4"):
        validate_mx8_dual_quant(x_ok, qr_ok, qc_ok, qrsf_ok, qcsf_ok, sf_layout="flat_2d")

    for bad_shape in ((0, 32), (16, 32), (32, 0), (32, 16), (32, 48), (-32, 32)):
        with pytest.raises(ValueError):
            validate_mx8_dual_quant(_MockCudaTensor(bad_shape, "bfloat16", 0x100000))

    # HIGH-1: M > 0x7FFFFFFF, K > 0x7FFFFFFF, block overflow, BOTH qr_sf and qc_sf scale_bytes > 0x7FFFFFFF
    with pytest.raises(ValueError, match="Int32"):
        validate_mx8_dual_quant(_MockCudaTensor((0x80000000, 32), "bfloat16", 0x100000))
    with pytest.raises(ValueError, match="Int32"):
        validate_mx8_dual_quant(_MockCudaTensor((32, 0x80000000), "bfloat16", 0x100000))
    with pytest.raises(ValueError, match="Int32"):
        validate_mx8_dual_quant(_MockCudaTensor((1 << 27, 65536), "bfloat16", 0x100000))
    # qr_sf_bytes overflow: M = 1<<29, K = 32 -> qr_sf = 2**31 > 0x7FFFFFFF
    with pytest.raises(ValueError, match="scale_bytes"):
        validate_mx8_dual_quant(_MockCudaTensor((1 << 29, 32), "bfloat16", 0x100000))
    # qc_sf_bytes overflow: M = 32, K = 1<<29 -> qc_sf = 2**31 > 0x7FFFFFFF
    with pytest.raises(ValueError, match="scale_bytes"):
        validate_mx8_dual_quant(_MockCudaTensor((32, 1 << 29), "bfloat16", 0x100000))

    # HIGH-2 & HIGH-3: read-only outputs, cross-device, aliasing/overlap
    with pytest.raises(RuntimeError, match="read-only"):
        validate_mx8_dual_quant(x_ok, _MockCudaTensor((32, 32), "float8_e4m3fn", 0x200000, readonly=True), qc_ok, qrsf_ok, qcsf_ok)
    with pytest.raises(RuntimeError, match="read-only"):
        validate_mx8_dual_quant(x_ok, qr_ok, qc_ok, qrsf_ok, _MockCudaTensor((512,), "uint8", 0x500000, readonly=True))
    with pytest.raises(ValueError, match="same device"):
        validate_mx8_dual_quant(
            _MockCudaTensor((32, 32), "bfloat16", 0x100000, device="cuda:0"),
            qr_ok,
            _MockCudaTensor((32, 32), "float8_e4m3fn", 0x300000, device="cuda:1"),
            qrsf_ok,
            qcsf_ok,
        )
    with pytest.raises(ValueError, match="alias or overlap"):
        validate_mx8_dual_quant(x_ok, qr_ok, qr_ok, qrsf_ok, qcsf_ok)
    with pytest.raises(ValueError, match="alias or overlap"):
        validate_mx8_dual_quant(x_ok, qr_ok, qc_ok, qrsf_ok, qrsf_ok)

    # Misaligned 8B sub-views on ALL 5 buffers
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_mx8_dual_quant(_MockCudaTensor((32, 32), "bfloat16", 0x100008), qr_ok, qc_ok, qrsf_ok, qcsf_ok)
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_mx8_dual_quant(x_ok, _MockCudaTensor((32, 32), "float8_e4m3fn", 0x200008), qc_ok, qrsf_ok, qcsf_ok)
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_mx8_dual_quant(x_ok, qr_ok, _MockCudaTensor((32, 32), "float8_e4m3fn", 0x300008), qrsf_ok, qcsf_ok)
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_mx8_dual_quant(x_ok, qr_ok, qc_ok, _MockCudaTensor((512,), "uint8", 0x400008), qcsf_ok)
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_mx8_dual_quant(x_ok, qr_ok, qc_ok, qrsf_ok, _MockCudaTensor((512,), "uint8", 0x500008))

    for idx, name in enumerate(("qr", "qc", "qr_sf", "qc_sf")):
        outs: list[Any] = [qr_ok, qc_ok, qrsf_ok, qcsf_ok]
        outs[idx] = None
        with pytest.raises(CaptureError, match=name):
            validate_mx8_dual_quant(x_ok, *outs, capturing=True)


def test_validate_fp8_1x128_and_128x128_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    # Distinct non-overlapping address ranges!
    x_bf16 = _MockCudaTensor((4, 128), "bfloat16", 0x100008)  # 8B aligned valid for BF16
    x_f32 = _MockCudaTensor((4, 128), "float32", 0x100000)
    x_q = _MockCudaTensor((4, 128), "float8_e4m3fn", 0x200004)  # 4B aligned valid
    x_sc = _MockCudaTensor((4, 1), "float32", 0x300004)
    assert validate_fp8_1x128_quant(x_bf16, x_q, x_sc)[:4] == (4, 128, 1, "bfloat16")
    assert validate_fp8_1x128_quant(x_f32, x_q, x_sc)[:4] == (4, 128, 1, "float32")
    assert validate_fp8_1x128_quant(_MockCudaTensor((1, 65535 * 128), "bfloat16", 0x100000))[:3] == (1, 65535 * 128, 65535)
    with pytest.raises(ValueError, match="65535"):
        validate_fp8_1x128_quant(_MockCudaTensor((1, 65536 * 128), "bfloat16", 0x100000))
    # HIGH-1: FP8 1x128 M > 0xFFFFFFFF
    with pytest.raises(ValueError, match="Uint32"):
        validate_fp8_1x128_quant(_MockCudaTensor((0x100000000, 128), "bfloat16", 0x100000))

    # HIGH-4 + MINOR-2: bool / numpy.bool_ eps rejected
    import numpy as np

    with pytest.raises(TypeError, match="not bool"):
        validate_fp8_1x128_quant(x_bf16, x_q, x_sc, eps=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="not bool"):
        validate_fp8_1x128_quant(x_bf16, x_q, x_sc, eps=np.bool_(True))  # type: ignore[arg-type]

    # Exact error substrings from tests/test_blockwise_fp8.py:145-198
    with pytest.raises(ValueError, match="M >= 1"):
        validate_fp8_1x128_quant(_MockCudaTensor((0, 128), "bfloat16"))
    with pytest.raises(ValueError, match="K >= 128"):
        validate_fp8_1x128_quant(_MockCudaTensor((4, 64), "bfloat16"))
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_fp8_1x128_quant(_MockCudaTensor((4, 128), "float32", 0x100008), x_q, x_sc)
    with pytest.raises(ValueError, match="8-byte aligned"):
        validate_fp8_1x128_quant(_MockCudaTensor((4, 128), "bfloat16", 0x100004), x_q, x_sc)
    with pytest.raises(ValueError, match="4-byte aligned"):
        validate_fp8_1x128_quant(x_bf16, _MockCudaTensor((4, 128), "float8_e4m3fn", 0x200002), x_sc)
    with pytest.raises(ValueError, match="4-byte aligned"):
        validate_fp8_1x128_quant(x_bf16, x_q, _MockCudaTensor((4, 1), "float32", 0x300002))
    with pytest.raises(TypeError):
        validate_fp8_1x128_quant(_MockCudaTensor((4, 128), "float16", 0x100000))
    with pytest.raises(ValueError, match="contiguous"):
        validate_fp8_1x128_quant(_MockCudaTensor((4, 128), "bfloat16", 0x100000, contiguous=False))
    # MEDIUM-1: FP32 normal range check for eps (reject subnormal 1e-40, underflow 1e-50, overflow 1e300)
    for bad_eps in (0.0, -1e-6, float("nan"), float("inf"), 1e-50, 1e-40, 1e300, 3.5e38):
        with pytest.raises(ValueError, match="eps"):
            validate_fp8_1x128_quant(x_bf16, x_q, x_sc, eps=bad_eps)
    for ok_eps in (2.0**-126, 1e-12, 3.4028234663852886e38):
        assert validate_fp8_1x128_quant(x_bf16, x_q, x_sc, eps=ok_eps)[4] == ok_eps

    # HIGH-2 & HIGH-3 on FP8 1x128: read-only, cross-device, overlap
    with pytest.raises(RuntimeError, match="read-only"):
        validate_fp8_1x128_quant(x_bf16, _MockCudaTensor((4, 128), "float8_e4m3fn", 0x200004, readonly=True), x_sc)
    with pytest.raises(RuntimeError, match="read-only"):
        validate_fp8_1x128_quant(x_bf16, x_q, _MockCudaTensor((4, 1), "float32", 0x300004, readonly=True))
    with pytest.raises(ValueError, match="alias or overlap"):
        validate_fp8_1x128_quant(x_bf16, _MockCudaTensor((4, 128), "float8_e4m3fn", 0x100010), x_sc)
    with pytest.raises(ValueError, match="alias or overlap"):
        validate_fp8_1x128_quant(x_bf16, x_q, _MockCudaTensor((4, 1), "float32", 0x200010))

    # 128x128: both 2-D and 3-D MoE stacks (cleanly non-overlapping base ptrs)
    w2d = _MockCudaTensor((128, 128), "bfloat16", 0x1000008)
    w2d_q = _MockCudaTensor((128, 128), "float8_e4m3fn", 0x2000004)
    w2d_sc = _MockCudaTensor((1, 1), "float32", 0x3000004)
    assert validate_fp8_128x128_quant(w2d, w2d_q, w2d_sc)[:6] == (1, 128, 128, 1, 1, (1, 1))

    w3d = _MockCudaTensor((3, 256, 128), "float32", 0x1000000)
    w3d_q = _MockCudaTensor((3, 256, 128), "uint8", 0x2000004)
    w3d_sc = _MockCudaTensor((3, 2, 1), "float32", 0x3000004)
    assert validate_fp8_128x128_quant(w3d, w3d_q, w3d_sc)[:6] == (3, 256, 128, 6, 1, (3, 2, 1))

    assert validate_fp8_128x128_quant(_MockCudaTensor((65535, 128, 128), "bfloat16", 0x1000000))[3] == 65535
    with pytest.raises(ValueError, match="65535"):
        validate_fp8_128x128_quant(_MockCudaTensor((65536, 128, 128), "bfloat16", 0x1000000))
    # HIGH-1: FP8 128x128 K > 0xFFFFFF80
    with pytest.raises(ValueError, match="0xFFFFFF80"):
        validate_fp8_128x128_quant(_MockCudaTensor((128, 0x100000000), "bfloat16", 0x1000000))
    with pytest.raises(TypeError, match="not bool"):
        validate_fp8_128x128_quant(w2d, w2d_q, w2d_sc, eps=False)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="not bool"):
        validate_fp8_128x128_quant(w2d, w2d_q, w2d_sc, eps=np.bool_(False))  # type: ignore[arg-type]
    for bad_eps in (0.0, -1e-6, float("nan"), float("inf"), 1e-50, 1e-40, 1e300, 3.5e38):
        with pytest.raises(ValueError, match="eps"):
            validate_fp8_128x128_quant(w2d, w2d_q, w2d_sc, eps=bad_eps)
    for ok_eps in (2.0**-126, 1e-12, 3.4028234663852886e38):
        assert validate_fp8_128x128_quant(w2d, w2d_q, w2d_sc, eps=ok_eps)[7] == ok_eps

    with pytest.raises(ValueError, match="E >= 1"):
        validate_fp8_128x128_quant(_MockCudaTensor((0, 128, 128), "bfloat16"))
    with pytest.raises(ValueError, match="N, K >= 128"):
        validate_fp8_128x128_quant(_MockCudaTensor((64, 128), "bfloat16"))
    with pytest.raises(ValueError, match="N, K >= 128"):
        validate_fp8_128x128_quant(_MockCudaTensor((128, 64), "bfloat16"))
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_fp8_128x128_quant(_MockCudaTensor((128, 128), "float32", 0x1000008), w2d_q, w2d_sc)
    with pytest.raises(ValueError, match="8-byte aligned"):
        validate_fp8_128x128_quant(_MockCudaTensor((128, 128), "bfloat16", 0x1000004), w2d_q, w2d_sc)
    with pytest.raises(ValueError, match="4-byte aligned"):
        validate_fp8_128x128_quant(w2d, _MockCudaTensor((128, 128), "float8_e4m3fn", 0x2000002), w2d_sc)
    with pytest.raises(ValueError, match="4-byte aligned"):
        validate_fp8_128x128_quant(w2d, w2d_q, _MockCudaTensor((1, 1), "float32", 0x3000002))
    with pytest.raises(TypeError):
        validate_fp8_128x128_quant(_MockCudaTensor((128, 128), "float16", 0x1000000))
    with pytest.raises(RuntimeError, match="read-only"):
        validate_fp8_128x128_quant(w2d, _MockCudaTensor((128, 128), "float8_e4m3fn", 0x2000004, readonly=True), w2d_sc)
    with pytest.raises(ValueError, match="alias or overlap"):
        validate_fp8_128x128_quant(w2d, _MockCudaTensor((128, 128), "float8_e4m3fn", 0x1000100), w2d_sc)

    # CaptureError via both explicit capturing=True and _capture.depth=1
    with pytest.raises(CaptureError, match="out_fp8"):
        validate_fp8_1x128_quant(x_bf16, None, x_sc, capturing=True)
    with pytest.raises(CaptureError, match="out_scale"):
        validate_fp8_1x128_quant(x_bf16, x_q, None, capturing=True)
    with pytest.raises(CaptureError, match="out_fp8"):
        validate_fp8_128x128_quant(w2d, None, w2d_sc, capturing=True)
    with pytest.raises(CaptureError, match="out_scale"):
        validate_fp8_128x128_quant(w2d, w2d_q, None, capturing=True)

    monkeypatch.setattr(_capture, "depth", 1)
    with pytest.raises(CaptureError, match="out_fp8"):
        validate_fp8_1x128_quant(x_bf16, None, x_sc)
    with pytest.raises(CaptureError, match="out_scale"):
        validate_fp8_128x128_quant(w2d, w2d_q, None)


def test_validate_nvfp4_and_splitk_reduce_matrix() -> None:
    with pytest.raises(NotImplementedError, match="flat_2d"):
        validate_nvfp4_layout("flat_2d")
    assert validate_nvfp4_layout("cutlass_128x4") == "cutlass_128x4"
    assert validate_nvfp4_layout("sm103_8x4x4") == "sm103_8x4x4"
    with pytest.raises(ValueError, match="sf_layout"):
        validate_nvfp4_layout("unknown_layout")

    # Bare fake tensors WITHOUT is_contiguous, dtype, or device (distinct non-overlapping ptrs)
    bx = _BareFakeTensor(0x100000, (16, 64))
    bq = _BareFakeTensor(0x200004, (64,))
    bsf = _BareFakeTensor(0x300000, (512,))
    bsb = _BareFakeTensor(0x400008, (2,))
    bseed = _BareFakeTensor(0x500004, (1,))

    # --- Row quant ---
    assert validate_nvfp4_row_quant(bx, bq, bsf, bsb, m=16, k=64, seed_tensor=bseed) == (16, 64, 1, 1)
    assert validate_nvfp4_row_quant(
        _BareFakeTensor(0x100000, (1, 65535 * 64)), bq, bsf, bsb, m=1, k=65535 * 64
    ) == (1, 65535 * 64, 1, 65535)
    # Ordering: dims, bounds & gridDim.y checked FIRST even when buffers are None
    for m_bad, k_bad in ((0, 16), (-1, 16), (16, 0), (16, 8), (16, 24), (16, 65536 * 64), (0x100000000, 16)):
        with pytest.raises(ValueError):
            validate_nvfp4_row_quant(None, None, None, None, m=m_bad, k=k_bad)
    # HIGH-4: partial explicit dims & required x=None & bool dims
    with pytest.raises(ValueError, match="both m and k"):
        validate_nvfp4_row_quant(bx, bq, bsf, bsb, m=16, k=None)
    with pytest.raises(ValueError, match="both m and k"):
        validate_nvfp4_row_quant(bx, bq, bsf, bsb, m=None, k=64)
    with pytest.raises(ValueError, match="'x' must not be None"):
        validate_nvfp4_row_quant(None, bq, bsf, bsb, m=16, k=64)
    with pytest.raises(TypeError, match="not bool"):
        validate_nvfp4_row_quant(bx, bq, bsf, bsb, m=True, k=64)  # type: ignore[arg-type]
    import numpy as np

    with pytest.raises(TypeError, match="not bool"):
        validate_nvfp4_row_quant(bx, bq, bsf, bsb, m=np.bool_(True), k=64)  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError, match="flat_2d"):
        validate_nvfp4_row_quant(bx, bq, bsf, bsb, m=16, k=64, sf_layout="flat_2d")
    # HIGH-2 + MINOR-3: CPU tensor (is_cuda=False/0/None), cross-device, read-only output
    with pytest.raises(TypeError, match="CUDA"):
        validate_nvfp4_row_quant(_MockCudaTensor((16, 64), "bfloat16", 0x100000, is_cuda=False), bq, bsf, bsb, m=16, k=64)
    for falsy_cuda in (0, None):
        bad_cuda = _BareFakeTensor(0x100000, (16, 64))
        bad_cuda.is_cuda = falsy_cuda  # type: ignore[attr-defined]
        with pytest.raises(TypeError, match="CUDA"):
            validate_nvfp4_row_quant(bad_cuda, bq, bsf, bsb, m=16, k=64)
    with pytest.raises(RuntimeError, match="read-only"):
        validate_nvfp4_row_quant(bx, _BareFakeTensor(0x200004, readonly=True), bsf, bsb, m=16, k=64)
    with pytest.raises(RuntimeError, match="read-only"):
        validate_nvfp4_row_quant(bx, bq, _BareFakeTensor(0x300000, readonly=True), bsb, m=16, k=64)
    with pytest.raises(ValueError, match="same device"):
        validate_nvfp4_row_quant(
            _MockCudaTensor((16, 64), "bfloat16", 0x100000, device="cuda:0"),
            _MockCudaTensor((16, 32), "uint8", 0x200004, device="cuda:1"),
            bsf,
            bsb,
            m=16,
            k=64,
        )
    # HIGH-3 + MEDIUM-2: aliasing & partial interior overlap (including typed-vs-bare in both directions!)
    with pytest.raises(ValueError, match="alias or overlap"):
        validate_nvfp4_row_quant(bx, _BareFakeTensor(0x100000), bsf, bsb, m=16, k=64)
    with pytest.raises(ValueError, match="alias or overlap"):
        validate_nvfp4_row_quant(bx, _BareFakeTensor(0x300000), bsf, bsb, m=16, k=64)
    # Typed input [0x100000, 0x100800) vs bare output at interior offset 0x100020
    typed_x = _MockCudaTensor((16, 64), "bfloat16", 0x100000)
    with pytest.raises(ValueError, match="alias or overlap"):
        validate_nvfp4_row_quant(typed_x, _BareFakeTensor(0x100020), bsf, bsb, m=16, k=64)
    # Bare input at interior offset 0x200020 vs typed output [0x200000, 0x200200)
    typed_q = _MockCudaTensor((16, 32), "uint8", 0x200000)
    with pytest.raises(ValueError, match="alias or overlap"):
        validate_nvfp4_row_quant(_BareFakeTensor(0x200020, (16, 64)), typed_q, bsf, bsb, m=16, k=64)
    # Adjacent non-overlapping typed [0x100000, 0x100800) vs bare at 0x100800 MUST pass
    assert validate_nvfp4_row_quant(typed_x, _BareFakeTensor(0x100800), bsf, bsb, m=16, k=64) == (16, 64, 1, 1)
    # MEDIUM-1: input dtype mismatch, unsupported input dtype, undersized input
    with pytest.raises(TypeError, match="does not match in_dtype"):
        validate_nvfp4_row_quant(_MockCudaTensor((16, 64), "float16", 0x100000), bq, bsf, bsb, m=16, k=64, in_dtype="bfloat16")
    with pytest.raises(TypeError, match="must have dtype"):
        validate_nvfp4_row_quant(_MockCudaTensor((16, 64), "int8", 0x100000), bq, bsf, bsb, m=16, k=64)
    with pytest.raises(ValueError, match="fewer than required"):
        validate_nvfp4_row_quant(_MockCudaTensor((4, 64), "bfloat16", 0x100000), bq, bsf, bsb, m=16, k=64)
    # Exact per-buffer alignment & contiguity
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_nvfp4_row_quant(_BareFakeTensor(0x100008), bq, bsf, bsb, m=16, k=64)
    with pytest.raises(ValueError, match="4-byte aligned"):
        validate_nvfp4_row_quant(bx, _BareFakeTensor(0x200002), bsf, bsb, m=16, k=64)
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_nvfp4_row_quant(bx, bq, _BareFakeTensor(0x300008), bsb, m=16, k=64)
    with pytest.raises(ValueError, match="8-byte aligned"):
        validate_nvfp4_row_quant(bx, bq, bsf, _BareFakeTensor(0x400004), m=16, k=64)
    with pytest.raises(ValueError, match="4-byte aligned"):
        validate_nvfp4_row_quant(bx, bq, bsf, bsb, m=16, k=64, seed_tensor=_BareFakeTensor(0x500002))
    with pytest.raises(ValueError, match="contiguous"):
        validate_nvfp4_row_quant(_MockCudaTensor((16, 64), "bfloat16", 0x100000, contiguous=False), bq, bsf, bsb, m=16, k=64)
    with pytest.raises(CaptureError, match="'q_out'"):
        validate_nvfp4_row_quant(bx, None, bsf, bsb, m=16, k=64, capturing=True)

    # --- Col quant ---
    assert validate_nvfp4_col_quant(bx, bq, bsf, bsb, m=16, k=64, seed_tensor=bseed) == (16, 64, 2, 1)
    assert validate_nvfp4_col_quant(
        _BareFakeTensor(0x100000, (65535 * 64, 16)), bq, bsf, bsb, m=65535 * 64, k=16
    ) == (65535 * 64, 16, 2, 65535)
    for m_bad, k_bad in (
        (0, 16),
        (8, 16),
        (-16, 16),
        (16, 0),
        (16, 8),
        (16, 24),
        (65536 * 64, 16),
        (16, 0xFFFFFF90),  # HIGH-1: k > 0xFFFFFF80
    ):
        with pytest.raises(ValueError):
            validate_nvfp4_col_quant(None, None, None, None, m=m_bad, k=k_bad)
    with pytest.raises(ValueError, match="both m and k"):
        validate_nvfp4_col_quant(bx, bq, bsf, bsb, m=None, k=64)
    with pytest.raises(ValueError, match="'x' must not be None"):
        validate_nvfp4_col_quant(None, bq, bsf, bsb, m=16, k=64)
    with pytest.raises(NotImplementedError, match="flat_2d"):
        validate_nvfp4_col_quant(bx, bq, bsf, bsb, m=16, k=64, sf_layout="flat_2d")
    with pytest.raises(RuntimeError, match="read-only"):
        validate_nvfp4_col_quant(bx, _BareFakeTensor(0x200004, readonly=True), bsf, bsb, m=16, k=64)
    with pytest.raises(ValueError, match="alias or overlap"):
        validate_nvfp4_col_quant(bx, _BareFakeTensor(0x100000), bsf, bsb, m=16, k=64)
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_nvfp4_col_quant(_BareFakeTensor(0x100008), bq, bsf, bsb, m=16, k=64)
    with pytest.raises(ValueError, match="4-byte aligned"):
        validate_nvfp4_col_quant(bx, _BareFakeTensor(0x200002), bsf, bsb, m=16, k=64)
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_nvfp4_col_quant(bx, bq, _BareFakeTensor(0x300008), bsb, m=16, k=64)
    with pytest.raises(ValueError, match="8-byte aligned"):
        validate_nvfp4_col_quant(bx, bq, bsf, _BareFakeTensor(0x400004), m=16, k=64)

    # --- 2D weight quant (codes MUST be >= 8B aligned) ---
    bw = _BareFakeTensor(0x100000, (64, 64))
    bwq = _BareFakeTensor(0x200008)
    bwqt = _BareFakeTensor(0x600008)
    bwsft = _BareFakeTensor(0x700000)
    assert validate_nvfp4_weight_2d_quant(bw, bwq, bsf, bwqt, bwsft, bsb, n=64, k=64) == (64, 64, 2, 2)
    assert validate_nvfp4_weight_2d_quant(
        _BareFakeTensor(0x100000, (65535 * 64, 64)), None, None, bwqt, bwsft, bsb, n=65535 * 64, k=64, emit_row=False, emit_col=True
    ) == (65535 * 64, 64, 2, 65535)
    with pytest.raises(ValueError, match="65535"):
        validate_nvfp4_weight_2d_quant(
            None, None, None, None, None, None, n=65535 * 64, k=64, emit_row=True, emit_col=False
        )
    with pytest.raises(ValueError, match="65535"):
        validate_nvfp4_weight_2d_quant(
            None, None, None, None, None, None, n=65536 * 64, k=64, emit_row=False, emit_col=True
        )
    # HIGH-1: k > 0xFFFFFF80
    with pytest.raises(ValueError, match="0xFFFFFF80"):
        validate_nvfp4_weight_2d_quant(None, None, None, None, None, None, n=64, k=0xFFFFFF90)
    with pytest.raises(ValueError, match="both n and k"):
        validate_nvfp4_weight_2d_quant(bw, bwq, bsf, bwqt, bwsft, bsb, n=64, k=None)
    with pytest.raises(ValueError, match="'w' must not be None"):
        validate_nvfp4_weight_2d_quant(None, bwq, bsf, bwqt, bwsft, bsb, n=64, k=64)
    with pytest.raises(ValueError, match="emit_row=True or emit_col=True"):
        validate_nvfp4_weight_2d_quant(bw, bwq, bsf, bwqt, bwsft, bsb, n=64, k=64, emit_row=False, emit_col=False)
    with pytest.raises(NotImplementedError, match="flat_2d"):
        validate_nvfp4_weight_2d_quant(bw, bwq, bsf, bwqt, bwsft, bsb, n=64, k=64, sf_layout="flat_2d")
    with pytest.raises(RuntimeError, match="read-only"):
        validate_nvfp4_weight_2d_quant(bw, _BareFakeTensor(0x200008, readonly=True), bsf, bwqt, bwsft, bsb, n=64, k=64)
    with pytest.raises(ValueError, match="alias or overlap"):
        validate_nvfp4_weight_2d_quant(bw, bwq, bsf, bwq, bwsft, bsb, n=64, k=64)
    with pytest.raises(ValueError, match="fewer than required"):
        validate_nvfp4_weight_2d_quant(_MockCudaTensor((16, 64), "bfloat16", 0x100000), bwq, bsf, bwqt, bwsft, bsb, n=64, k=64)
    # 4B-aligned w_q / w_qt / s_buf MUST be rejected (8B required)
    with pytest.raises(ValueError, match="8-byte aligned"):
        validate_nvfp4_weight_2d_quant(bw, _BareFakeTensor(0x200004), bsf, bwqt, bwsft, bsb, n=64, k=64)
    with pytest.raises(ValueError, match="8-byte aligned"):
        validate_nvfp4_weight_2d_quant(bw, bwq, bsf, _BareFakeTensor(0x600004), bwsft, bsb, n=64, k=64)
    with pytest.raises(ValueError, match="8-byte aligned"):
        validate_nvfp4_weight_2d_quant(bw, bwq, bsf, bwqt, bwsft, _BareFakeTensor(0x400004), n=64, k=64)
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_nvfp4_weight_2d_quant(_BareFakeTensor(0x100008, (64, 64)), bwq, bsf, bwqt, bwsft, bsb, n=64, k=64)
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_nvfp4_weight_2d_quant(bw, bwq, _BareFakeTensor(0x300008), bwqt, bwsft, bsb, n=64, k=64)
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_nvfp4_weight_2d_quant(bw, bwq, bsf, bwqt, _BareFakeTensor(0x700008), bsb, n=64, k=64)

    # --- Dual amax & single amax (distinct non-overlapping buffers!) ---
    bp_n = _BareFakeTensor(0x200004, (256,))
    bp_c = _BareFakeTensor(0x210004, (256,))
    bsb_n = _BareFakeTensor(0x400008, (2,))
    bsb_c = _BareFakeTensor(0x410008, (2,))
    bcs = _BareFakeTensor(0x500004, (16, 64))
    assert validate_nvfp4_dual_amax(None, bp_n, bp_c, bsb_n, bsb_c, rows=0, cols=0) == (0, 0, 0, 1)
    assert validate_nvfp4_dual_amax(
        _BareFakeTensor(0x100000, (16, 65535 * 128)), bp_n, bp_c, bsb_n, bsb_c, rows=16, cols=65535 * 128
    ) == (16, 65535 * 128, 16 * 65535 * 128, 65535)
    # colsum_part=None is allowed during capture, while part_*/sbuf_* raise CaptureError!
    assert validate_nvfp4_dual_amax(bx, bp_n, bp_c, bsb_n, bsb_c, rows=16, cols=64, colsum_part=None, capturing=True) == (
        16,
        64,
        1024,
        1,
    )
    with pytest.raises(CaptureError, match="'part_none'"):
        validate_nvfp4_dual_amax(bx, None, bp_c, bsb_n, bsb_c, rows=16, cols=64, capturing=True)
    with pytest.raises(CaptureError, match="'sbuf_col'"):
        validate_nvfp4_dual_amax(bx, bp_n, bp_c, bsb_n, None, rows=16, cols=64, capturing=True)

    # Negative dims (including both negative so rows*cols > 0) caught BEFORE numel
    for r_bad, c_bad in ((-16, 16), (16, -8), (-16, -8)):
        with pytest.raises(ValueError, match="rows >= 0 and cols >= 0"):
            validate_nvfp4_dual_amax(bx, bp_n, bp_n, bsb_n, bsb_n, rows=r_bad, cols=c_bad)
    # Divisibility checked FIRST even with None buffers (test_r120_nvfp4_opt.py:268-277)
    with pytest.raises(ValueError, match="rows % 16 == 0"):
        validate_nvfp4_dual_amax(None, None, None, None, None, rows=24, cols=64)
    with pytest.raises(ValueError, match="cols % 8 == 0"):
        validate_nvfp4_dual_amax(None, None, None, None, None, rows=32, cols=12)
    with pytest.raises(ValueError, match="65535"):
        validate_nvfp4_dual_amax(None, None, None, None, None, rows=16, cols=65536 * 128)
    # HIGH-1 dual amax bounds: r > 0xFFFFFFFF, gx_m > 0x7FFFFFFF, (r>>4)+gx_m > 0x7FFFFFFF, gx_m*gy_k > 0xFFFFFFFF
    with pytest.raises(ValueError, match="Uint32"):
        validate_nvfp4_dual_amax(None, bp_n, bp_c, bsb_n, bsb_c, rows=0x100000000, cols=16)
    with pytest.raises(ValueError, match="gx_m"):
        validate_nvfp4_dual_amax(bx, bp_n, bp_c, bsb_n, bsb_c, rows=16, cols=64, gx_m=0x80000000)
    with pytest.raises(ValueError, match="Int32"):
        validate_nvfp4_dual_amax(bx, bp_n, bp_c, bsb_n, bsb_c, rows=0xFFFFFFF0, cols=128, gx_m=0x70000001)
    with pytest.raises(ValueError, match="Uint32"):
        validate_nvfp4_dual_amax(bx, bp_n, bp_c, bsb_n, bsb_c, rows=16, cols=512, gx_m=0x40000000)
    # HIGH-4: x=None when numel > 0 & bool rows/cols/gx_m
    with pytest.raises(ValueError, match="'x' must not be None"):
        validate_nvfp4_dual_amax(None, bp_n, bp_c, bsb_n, bsb_c, rows=16, cols=16)
    with pytest.raises(TypeError, match="not bool"):
        validate_nvfp4_dual_amax(bx, bp_n, bp_c, bsb_n, bsb_c, rows=True, cols=16)  # type: ignore[arg-type]
    # Ordering preserved for test_wave2_bugfixes.py:707-725 (aliased outputs + bad ndim/alignment report ndim/alignment FIRST!)
    with pytest.raises(ValueError, match="ndim >= 2"):
        validate_nvfp4_dual_amax(_BareFakeTensor(0x100000, (256,)), bp_n, bp_n, bsb_n, bsb_n, rows=16, cols=16)
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_nvfp4_dual_amax(_BareFakeTensor(0x100008, (16, 16)), bp_n, bp_n, bsb_n, bsb_n, rows=16, cols=16)
    # Valid dims/alignment with aliased outputs -> HIGH-3 catches aliasing!
    with pytest.raises(ValueError, match="alias or overlap"):
        validate_nvfp4_dual_amax(bx, bp_n, bp_n, bsb_n, bsb_c, rows=16, cols=64)
    with pytest.raises(ValueError, match="alias or overlap"):
        validate_nvfp4_dual_amax(bx, bp_n, bp_c, bsb_n, bsb_n, rows=16, cols=64)
    with pytest.raises(RuntimeError, match="read-only"):
        validate_nvfp4_dual_amax(bx, bp_n, bp_c, bsb_n, bsb_c, rows=16, cols=64, colsum_part=_BareFakeTensor(0x500004, readonly=True))
    with pytest.raises(ValueError, match="8-byte aligned"):
        validate_nvfp4_dual_amax(None, bp_n, bp_c, _BareFakeTensor(0x400004), bsb_c, rows=0, cols=0)
    with pytest.raises(ValueError, match="4-byte aligned"):
        validate_nvfp4_dual_amax(bx, _BareFakeTensor(0x200002), bp_c, bsb_n, bsb_c, rows=16, cols=64)
    with pytest.raises(ValueError, match="gx_m >= 1"):
        validate_nvfp4_dual_amax(bx, bp_n, bp_c, bsb_n, bsb_c, rows=16, cols=64, gx_m=0)
    assert validate_nvfp4_dual_amax(bx, bp_n, bp_c, bsb_n, bsb_c, rows=16, cols=64, colsum_part=bcs) == (16, 64, 1024, 1)

    # Single amax: HIGH-1 bounds, HIGH-2 none-mode alignment & read-only, HIGH-4 x=None & capturing
    assert validate_nvfp4_amax(bx, bp_n, bsb_n, rows=16, cols=64, rht_mode="col") == (16, 64, 1024, "col")
    assert validate_nvfp4_amax(None, bp_n, bsb_n, rows=0, cols=0, rht_mode="none") == (0, 0, 0, "none")
    with pytest.raises(ValueError, match="rows >= 0 and cols >= 0"):
        validate_nvfp4_amax(bx, bp_n, bsb_n, rows=-1, cols=16)
    with pytest.raises(ValueError, match="numel % 16 == 0"):
        validate_nvfp4_amax(bx, bp_n, bsb_n, rows=3, cols=5, rht_mode="row")
    with pytest.raises(ValueError, match="Int32"):
        validate_nvfp4_amax(bx, bp_n, bsb_n, rows=0x7FFF8001, cols=16, rht_mode="row")
    with pytest.raises(ValueError, match="required"):
        validate_nvfp4_amax(bx, bp_n, bsb_n, rows=0x100000000, cols=16, rht_mode="col")
    with pytest.raises(ValueError, match="required"):
        validate_nvfp4_amax(bx, bp_n, bsb_n, rows=16, cols=0xFFFFFF90, rht_mode="col")
    # MINOR-1: rht_mode="none" Uint64 byte-offset cap (f32 shift=2, bf16/f16 shift=1)
    max_u64 = (1 << 64) - 1
    max_none_f32 = (max_u64 >> 2) - (256 * 512)
    max_none_bf16 = (max_u64 >> 1) - (256 * 512)
    assert validate_nvfp4_amax(
        _BareFakeTensor(0x100000, (1, max_none_f32)), bp_n, bsb_n, rows=1, cols=max_none_f32, rht_mode="none", in_dtype="float32"
    ) == (1, max_none_f32, max_none_f32, "none")
    with pytest.raises(ValueError, match="Uint64"):
        validate_nvfp4_amax(
            _MockCudaTensor((16, 64), "float32", 0x100000), bp_n, bsb_n, rows=1, cols=max_none_f32 + 1, rht_mode="none"
        )
    assert validate_nvfp4_amax(
        _BareFakeTensor(0x100000, (1, max_none_bf16)), bp_n, bsb_n, rows=1, cols=max_none_bf16, rht_mode="none", in_dtype="bfloat16"
    ) == (1, max_none_bf16, max_none_bf16, "none")
    with pytest.raises(ValueError, match="Uint64"):
        validate_nvfp4_amax(
            _MockCudaTensor((16, 64), "bfloat16", 0x100000), bp_n, bsb_n, rows=1, cols=max_none_bf16 + 1, rht_mode="none"
        )
    with pytest.raises(ValueError, match="Uint64"):
        validate_nvfp4_amax(bx, bp_n, bsb_n, rows=1 << 32, cols=1 << 32, rht_mode="none")
    with pytest.raises(ValueError, match="'x' must not be None"):
        validate_nvfp4_amax(None, bp_n, bsb_n, rows=16, cols=16, rht_mode="none")
    # MINOR-3: falsy is_cuda (0 / None) rejected in rht_mode="none"
    for falsy_cuda in (0, None):
        bad_x = _BareFakeTensor(0x100000, (16, 64))
        bad_x.is_cuda = falsy_cuda  # type: ignore[attr-defined]
        with pytest.raises(TypeError, match="CUDA"):
            validate_nvfp4_amax(bad_x, bp_n, bsb_n, rows=16, cols=64, rht_mode="none")
    # HIGH-2: rht_mode="none" alignment (4B for float32, 2B for bfloat16/float16)
    assert validate_nvfp4_amax(_MockCudaTensor((16, 64), "float32", 0x100004), bp_n, bsb_n, rows=16, cols=64, rht_mode="none") == (
        16,
        64,
        1024,
        "none",
    )
    with pytest.raises(ValueError, match="4-byte aligned"):
        validate_nvfp4_amax(_MockCudaTensor((16, 64), "float32", 0x100002), bp_n, bsb_n, rows=16, cols=64, rht_mode="none")
    with pytest.raises(ValueError, match="2-byte aligned"):
        validate_nvfp4_amax(_MockCudaTensor((16, 64), "bfloat16", 0x100001), bp_n, bsb_n, rows=16, cols=64, rht_mode="none")
    with pytest.raises(CaptureError, match="'s_buf'"):
        validate_nvfp4_amax(bx, bp_n, None, rows=16, cols=64, capturing=True)
    with pytest.raises(RuntimeError, match="read-only"):
        validate_nvfp4_amax(bx, bp_n, _BareFakeTensor(0x400008, readonly=True), rows=16, cols=64)
    with pytest.raises(ValueError, match="alias or overlap"):
        validate_nvfp4_amax(bx, _BareFakeTensor(0x200000, (256,)), _BareFakeTensor(0x200000, (2,)), rows=16, cols=64)
    with pytest.raises(ValueError, match="alias or overlap"):
        validate_nvfp4_amax(
            bx,
            _MockCudaTensor((256,), "float32", 0x200004),
            _MockCudaTensor((2,), "float32", 0x200008),
            rows=16,
            cols=64,
        )

    # --- Split-K reduce scaled (distinct non-overlapping buffers; read-only s_a is s_b ALLOWED!) ---
    b_part = _BareFakeTensor(0x100004, (4, 1024))
    b_out_bf16 = _BareFakeTensor(0x200002, (1024,))
    b_out_f32 = _BareFakeTensor(0x200004, (1024,))
    b_sa = _BareFakeTensor(0x300004, (2,))
    b_sb = _BareFakeTensor(0x310004, (2,))
    assert validate_splitk_reduce_scaled(b_part, b_out_bf16, b_sa, b_sb, split_k=4, numel=0, dt_out="bfloat16") == (4, 0, 0)
    assert validate_splitk_reduce_scaled(b_part, b_out_bf16, b_sa, b_sb, split_k=4, numel=1024, dt_out="bfloat16") == (4, 1024, 1)
    # Read-only aliasing s_a is s_b MUST be allowed!
    assert validate_splitk_reduce_scaled(b_part, b_out_f32, b_sa, b_sa, split_k=4, numel=1024, dt_out="float32") == (4, 1024, 1)
    assert validate_splitk_reduce_scaled(
        _BareFakeTensor(0x100004, (4, 0xFFFFFFFC)),
        _BareFakeTensor(0x200004, (0xFFFFFFFC,)),
        b_sa,
        b_sb,
        split_k=4,
        numel=0xFFFFFFFC,
        dt_out="float32",
    )[:2] == (
        4,
        0xFFFFFFFC,
    )
    # HIGH-2: split_k * numel * 4 > Uint64 limit (both split_k and numel individually in-bounds!)
    # 0x40000001 * 0xFFFFFFFC * 4 = 2**64 - 16 <= _MAX_U64 (passes); 0x40000002 overflows Uint64!
    assert validate_splitk_reduce_scaled(
        _BareFakeTensor(0x100004, (0x40000001, 0xFFFFFFFC)),
        _BareFakeTensor(0x200004, (0xFFFFFFFC,)),
        b_sa,
        b_sb,
        split_k=0x40000001,
        numel=0xFFFFFFFC,
        dt_out="float32",
    )[:2] == (0x40000001, 0xFFFFFFFC)
    with pytest.raises(ValueError, match="Uint64"):
        validate_splitk_reduce_scaled(b_part, b_out_f32, b_sa, b_sb, split_k=0x40000002, numel=0xFFFFFFFC, dt_out="float32")
    with pytest.raises(ValueError, match="Uint64"):
        validate_splitk_reduce_scaled(b_part, b_out_f32, b_sa, b_sb, split_k=0x7FFFFFFF, numel=0xFFFFFFFC, dt_out="float32")
    with pytest.raises(ValueError, match="0xFFFFFFFC"):
        validate_splitk_reduce_scaled(b_part, b_out_f32, b_sa, b_sb, split_k=4, numel=0xFFFFFFFD, dt_out="float32")
    with pytest.raises(ValueError, match="numel >= 0"):
        validate_splitk_reduce_scaled(b_part, b_out_f32, b_sa, b_sb, split_k=4, numel=-1)
    with pytest.raises(ValueError, match="split_k >= 0"):
        validate_splitk_reduce_scaled(b_part, b_out_f32, b_sa, b_sb, split_k=-1, numel=64)
    # HIGH-2: typed buffer dtype & numel validation (while preserving bare fake tensors above)
    t_part = _MockCudaTensor((4, 64), "float32", 0x100004)
    t_out_bf16 = _MockCudaTensor((64,), "bfloat16", 0x200002)
    t_out_f32 = _MockCudaTensor((64,), "float32", 0x200004)
    t_sa = _MockCudaTensor((1,), "float32", 0x300004)
    t_sb = _MockCudaTensor((1,), "float32", 0x310004)
    assert validate_splitk_reduce_scaled(t_part, t_out_bf16, t_sa, t_sb, split_k=4, numel=64, dt_out="bfloat16") == (4, 64, 1)
    assert validate_splitk_reduce_scaled(t_part, t_out_f32, t_sa, t_sb, split_k=4, numel=64, dt_out="float32") == (4, 64, 1)
    with pytest.raises(TypeError, match="partials_f32"):
        validate_splitk_reduce_scaled(_MockCudaTensor((4, 64), "bfloat16", 0x100004), t_out_f32, t_sa, t_sb, split_k=4, numel=64)
    with pytest.raises(TypeError, match="s_a"):
        validate_splitk_reduce_scaled(t_part, t_out_f32, _MockCudaTensor((1,), "bfloat16", 0x300004), t_sb, split_k=4, numel=64)
    with pytest.raises(TypeError, match="s_b"):
        validate_splitk_reduce_scaled(t_part, t_out_f32, t_sa, _MockCudaTensor((1,), "float16", 0x310004), split_k=4, numel=64)
    with pytest.raises(TypeError, match="out"):
        validate_splitk_reduce_scaled(t_part, t_out_f32, t_sa, t_sb, split_k=4, numel=64, dt_out="bfloat16")
    with pytest.raises(TypeError, match="out"):
        validate_splitk_reduce_scaled(t_part, t_out_bf16, t_sa, t_sb, split_k=4, numel=64, dt_out="float32")
    with pytest.raises(ValueError, match="fewer than required"):
        validate_splitk_reduce_scaled(_MockCudaTensor((2, 64), "float32", 0x100004), t_out_f32, t_sa, t_sb, split_k=4, numel=64)
    with pytest.raises(ValueError, match="fewer than required"):
        validate_splitk_reduce_scaled(t_part, t_out_f32, _MockCudaTensor((0,), "float32", 0x300004), t_sb, split_k=4, numel=64)
    with pytest.raises(ValueError, match="fewer than required"):
        validate_splitk_reduce_scaled(t_part, t_out_f32, t_sa, _MockCudaTensor((0,), "float32", 0x310004), split_k=4, numel=64)
    with pytest.raises(ValueError, match="fewer than required"):
        validate_splitk_reduce_scaled(t_part, _MockCudaTensor((32,), "float32", 0x200004), t_sa, t_sb, split_k=4, numel=64)
    # HIGH-4 + MINOR-2: required inputs None & capturing=True & bool / numpy.bool_
    with pytest.raises(ValueError, match="'partials_f32' must not be None"):
        validate_splitk_reduce_scaled(None, b_out_f32, b_sa, b_sb, split_k=4, numel=64)
    with pytest.raises(ValueError, match="'s_a' must not be None"):
        validate_splitk_reduce_scaled(b_part, b_out_f32, None, b_sb, split_k=4, numel=64)
    with pytest.raises(ValueError, match="'s_b' must not be None"):
        validate_splitk_reduce_scaled(b_part, b_out_f32, b_sa, None, split_k=4, numel=64)
    with pytest.raises(CaptureError, match="'out'"):
        validate_splitk_reduce_scaled(b_part, None, b_sa, b_sb, split_k=4, numel=64, capturing=True)
    with pytest.raises(TypeError, match="not bool"):
        validate_splitk_reduce_scaled(b_part, b_out_f32, b_sa, b_sb, split_k=True, numel=64)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="not bool"):
        validate_splitk_reduce_scaled(b_part, b_out_f32, b_sa, b_sb, split_k=np.bool_(True), numel=64)  # type: ignore[arg-type]
    # HIGH-2 & HIGH-3: CPU, read-only out, cross-device, input-vs-output overlap
    with pytest.raises(TypeError, match="CUDA"):
        validate_splitk_reduce_scaled(
            _MockCudaTensor((4, 64), "float32", 0x100004, is_cuda=False), b_out_f32, b_sa, b_sb, split_k=4, numel=64
        )
    with pytest.raises(RuntimeError, match="read-only"):
        validate_splitk_reduce_scaled(b_part, _BareFakeTensor(0x200004, readonly=True), b_sa, b_sb, split_k=4, numel=64)
    with pytest.raises(ValueError, match="alias or overlap"):
        validate_splitk_reduce_scaled(b_part, _BareFakeTensor(0x100004), b_sa, b_sb, split_k=4, numel=64)
    with pytest.raises(ValueError, match="alias or overlap"):
        validate_splitk_reduce_scaled(b_part, _BareFakeTensor(0x300004), b_sa, b_sb, split_k=4, numel=64)
    with pytest.raises(ValueError, match="4-byte aligned"):
        validate_splitk_reduce_scaled(b_part, _BareFakeTensor(0x200002), b_sa, b_sb, split_k=4, numel=64, dt_out="float32")
    with pytest.raises(ValueError, match="2-byte aligned"):
        validate_splitk_reduce_scaled(b_part, _BareFakeTensor(0x200001), b_sa, b_sb, split_k=4, numel=64, dt_out="bfloat16")
    with pytest.raises(ValueError, match="4-byte aligned"):
        validate_splitk_reduce_scaled(_BareFakeTensor(0x100002), b_out_f32, b_sa, b_sb, split_k=4, numel=64, dt_out="float32")
    with pytest.raises(ValueError, match="dt_out"):
        validate_splitk_reduce_scaled(b_part, b_out_f32, b_sa, b_sb, split_k=4, numel=64, dt_out="int8")


# ---------------------------------------------------------------------------
# 3. 5-Target CuTe AOT Compilation, 0 B Spills, fence_lint & pdl_lint Audits
# ---------------------------------------------------------------------------


_SHL9_RE = re.compile(r"shl\.b64\s+(%rd\d+),\s*(%rd\d+),\s*9;")
_REG_DEF_RE = re.compile(r"^\s*([a-z0-9_.]+)\s+(%rd\d+),\s*(.+);")


def _assert_wide_u64_sf_tile_math(ptx: str, target: str, name: str) -> None:
    """Assert every 512B scale-tile offset ``shl.b64 ..., 9`` comes from 64-bit mul/mad.wide.u32 (not 32-bit mad.lo)."""
    defs: dict[str, tuple[str, str]] = {}
    shl9_srcs: list[str] = []
    for raw in ptx.splitlines():
        line = raw.strip()
        m_shl = _SHL9_RE.search(line)
        if m_shl:
            shl9_srcs.append(m_shl.group(2))
        m_def = _REG_DEF_RE.match(line)
        if m_def:
            defs[m_def.group(2)] = (m_def.group(1), m_def.group(3))

    assert shl9_srcs, (target, name, "expected at least one shl.b64 ..., 9 scale-tile offset")
    for src in shl9_srcs:
        assert src in defs, (target, name, f"missing defining instruction for {src}")
        op, operands = defs[src]
        assert not op.startswith("cvt."), (target, name, f"32-bit overflow risk: {src} came from {op} {operands}")
        if op in ("mul.wide.u32", "mad.wide.u32"):
            continue
        assert op in ("add.s64", "add.u64"), (target, name, f"unexpected 64-bit tile op {op} {operands}")
        # At least one 64-bit operand of add.[su]64 must come from mul.wide.u32 / mad.wide.u32
        op_regs = re.findall(r"%rd\d+", operands)
        assert any(defs.get(r, ("", ""))[0] in ("mul.wide.u32", "mad.wide.u32") for r in op_regs), (
            target,
            name,
            f"scale-tile {src} ({op} {operands}) lacks 64-bit mul.wide.u32 / mad.wide.u32 producer",
        )


def _assert_artifact_clean(
    art: Any,
    *,
    expect_pdl: bool,
    expect_e4m3_cvt: bool = False,
    expect_no_div_u32: bool = False,
    expect_param_count: int | None = None,
    expect_wide_sf_tile: bool = False,
) -> str:
    assert art.stack_bytes == 0, (art.target, art.name, art.stack_bytes)
    assert art.regs is not None and art.regs > 0, (art.target, art.name, art.regs)
    assert "cutlass" not in art.name.lower(), art.name

    ptx = dsl_ptx_for(art)
    assert ptx and ".visible .entry" in ptx, (art.target, art.name)
    assert "atom.global.add.f32" not in ptx and "red.global.add.f32" not in ptx, (art.target, art.name)

    reports = sleek_ptx.lint_text(ptx)
    diags = sleek_ptx.diagnostics(reports, strict=True)
    verdict = sleek_ptx.verdict(
        reports,
        strict=True,
        require_pdl_entry_wait=expect_pdl,
        pdl_expected=expect_pdl,
    )
    assert verdict != "fail" and not diags, (art.target, art.name, verdict, diags)

    pdl = sleek_ptx.pdl_lint_text(ptx)
    if expect_pdl:
        assert pdl["verdict"] == "pass" and pdl["entry_wait_ok"], (art.target, art.name, pdl)
    else:
        assert "griddepcontrol" not in ptx, (art.target, art.name)

    if expect_e4m3_cvt:
        assert "cvt.rn.satfinite.e4m3x2.f32" in ptx, (art.target, art.name)
    if expect_no_div_u32:
        assert "div.u32" not in ptx and "rem.u32" not in ptx, (art.target, art.name)
    if expect_param_count is not None:
        m = _ENTRY_PARAMS_RE.search(ptx)
        assert m is not None
        got_params = len(re.findall(r"\.param\b", m.group(1)))
        assert got_params == expect_param_count, (art.target, art.name, got_params, expect_param_count)
    if expect_wide_sf_tile:
        _assert_wide_u64_sf_tile_math(ptx, art.target, art.name)
    return ptx


@pytest.mark.compile
@pytest.mark.parametrize("target", FIVE_TARGETS)
def test_all_extracted_blockscaled_and_splitk_factories_five_targets_zero_spills(target: str) -> None:
    """Compile every extracted CuTe factory across all 5 Blackwell/Rubin targets with 0 B spills & clean lints."""
    jobs: list[tuple[dict[str, Any], dict[str, Any]]] = []

    for sp in list_nvfp4_quant_aot_specs(target, in_dtypes=("bfloat16",), pdl=True):
        meta: dict[str, Any] = {"expect_pdl": True}
        if sp["qualname"] == "make_nvfp4_amax_dual_part":
            meta["expect_no_div_u32"] = True
        elif sp["qualname"] in ("make_nvfp4_quant_row_1x16", "make_nvfp4_quant_col_1x16"):
            meta["expect_param_count"] = 9
            meta["expect_wide_sf_tile"] = True
        elif sp["qualname"] == "make_nvfp4_quant_weight_2d_16x16":
            meta["expect_param_count"] = 8
            meta["expect_wide_sf_tile"] = True
        jobs.append((sp, meta))

    for sp in list_fp8_block_quant_aot_specs(target):
        jobs.append((sp, {"expect_pdl": False, "expect_e4m3_cvt": True}))

    for dt_out, accum in (("float32", False), ("bfloat16", True)):
        kw, name = splitk_reduce_scaled_spec(target, dt_out=dt_out, accum=accum, pdl=True)
        jobs.append(
            (
                {
                    "mod_name": "sleek.splitk._reduce_cute",
                    "qualname": "make_splitk_reduce_scaled_kernel",
                    "factory_kwargs": kw,
                    "target": target,
                    "name": name,
                    "allow_spill": False,
                    "mod_file": PKG_ROOT / "splitk" / "_reduce_cute.py",
                    "frontend_next": True,
                },
                {"expect_pdl": True},
            )
        )

    assert len(jobs) == 16

    def _run_one(item: tuple[dict[str, Any], dict[str, Any]]):
        sp, meta = item
        art = compile_cute_factory_aot(
            sp["mod_name"],
            sp["qualname"],
            factory_kwargs=sp["factory_kwargs"],
            target=sp["target"],
            name=sp["name"],
            allow_spill=sp["allow_spill"],
            mod_file=sp["mod_file"],
            frontend_next=sp.get("frontend_next", True),
        )
        return art, meta

    workers = 1 if os.environ.get("PYTEST_XDIST_WORKER") else 8
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_run_one, jobs))

    for art, meta in results:
        _assert_artifact_clean(art, **meta)


@pytest.mark.compile
def test_nvfp4_and_splitk_extra_variants_abi_and_sr_paths() -> None:
    """Verify RHT, SW-SR, HW-SR (sm_100a), single-emit 2D weight, f16/f32 dtypes, and pdl=False variants."""
    nv_file = PKG_ROOT / "quant" / "_blockscaled" / "_nvfp4_cute.py"
    sk_file = PKG_ROOT / "splitk" / "_reduce_cute.py"

    jobs: list[tuple[dict[str, Any], dict[str, Any]]] = []

    for tgt, hw_sr in (("sm_120a", False), ("sm_100a", True)):
        kw_r, nm_r = nvfp4_quant_row_spec(tgt, "float16", use_rht=True, use_sr=True, hw_sr=hw_sr, pdl=True)
        jobs.append(
            (
                {
                    "mod_name": "sleek.quant._blockscaled._nvfp4_cute",
                    "qualname": "make_nvfp4_quant_row_1x16",
                    "factory_kwargs": kw_r,
                    "target": tgt,
                    "name": nm_r,
                    "mod_file": nv_file,
                },
                {"expect_pdl": True, "expect_param_count": 9, "expect_wide_sf_tile": True},
            )
        )
        kw_c, nm_c = nvfp4_quant_col_spec(tgt, "float32", use_rht=True, use_sr=True, hw_sr=hw_sr, pdl=True)
        jobs.append(
            (
                {
                    "mod_name": "sleek.quant._blockscaled._nvfp4_cute",
                    "qualname": "make_nvfp4_quant_col_1x16",
                    "factory_kwargs": kw_c,
                    "target": tgt,
                    "name": nm_c,
                    "mod_file": nv_file,
                },
                {"expect_pdl": True, "expect_param_count": 9, "expect_wide_sf_tile": True},
            )
        )

    for er, ec, pdl in ((True, False, True), (False, True, False)):
        kw_w, nm_w = nvfp4_quant_weight_2d_spec("sm_120a", "float32", emit_row=er, emit_col=ec, pdl=pdl)
        jobs.append(
            (
                {
                    "mod_name": "sleek.quant._blockscaled._nvfp4_cute",
                    "qualname": "make_nvfp4_quant_weight_2d_16x16",
                    "factory_kwargs": kw_w,
                    "target": "sm_120a",
                    "name": nm_w,
                    "mod_file": nv_file,
                },
                {"expect_pdl": pdl, "expect_param_count": 8, "expect_wide_sf_tile": True},
            )
        )

    kw_sk, nm_sk = splitk_reduce_scaled_spec("sm_120a", dt_out="float16", accum=True, pdl=False)
    jobs.append(
        (
            {
                "mod_name": "sleek.splitk._reduce_cute",
                "qualname": "make_splitk_reduce_scaled_kernel",
                "factory_kwargs": kw_sk,
                "target": "sm_120a",
                "name": nm_sk,
                "mod_file": sk_file,
            },
            {"expect_pdl": False},
        )
    )

    def _run_one(item: tuple[dict[str, Any], dict[str, Any]]):
        sp, meta = item
        art = compile_cute_factory_aot(
            sp["mod_name"],
            sp["qualname"],
            factory_kwargs=sp["factory_kwargs"],
            target=sp["target"],
            name=sp["name"],
            allow_spill=False,
            mod_file=sp["mod_file"],
            frontend_next=True,
        )
        return art, meta

    workers = 1 if os.environ.get("PYTEST_XDIST_WORKER") else 8
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_run_one, jobs))

    for art, meta in results:
        ptx = _assert_artifact_clean(art, **meta)
        if "_hwsr" in art.name:
            assert "cvt.rs.satfinite.e2m1x4.f32" in ptx, (art.target, art.name)
