# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Comprehensive Wave 5B integration test suite for unified BlockScaled, _aot.py, quantize_blockscaled & epilogues."""

import dataclasses
import importlib.util
import json
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import sleek
import sleek_ptx
from sleek import _aot, _capture, _dtype
from sleek._errors import CaptureError
from sleek.blockwise_fp8 import (
    fp8_e4m3fn_u8_to_f32,
    list_blockwise_fp8_aot_specs,
    quantize_fp8_1x128,
    quantize_fp8_128x128,
)
from sleek.dsl import (
    BF16,
    F32,
    FP8_BLOCK_1X128,
    FP8_BLOCK_128X128,
    MX8,
    MX8_E5M2,
    MXFP4,
    MXFP8_E4M3,
    MXFP8_E5M2,
    MXFP8_FLAT,
    NVFP4,
    NVFP4_MODELOPT,
    NVFP4_RNE,
    BlockScaled,
    EmitError,
    QuantPolicy,
    dims,
    dt,
    ex,
    kernel,
    make_plan,
    round_to,
)
from sleek.dsl._core.artefacts import artefacts
from sleek.dsl._oracle import formats as F
from sleek.quant import (
    BlockScaled as QuantBlockScaled,
    BlockScaledTensor,
    QuantPolicy as QuantQuantPolicy,
    quantize_blockscaled,
)
from sleek.quant._blockscaled import (
    build_mx8_program,
    clear_mx8_launcher_cache,
    launch_nvfp4_amax_dual,
    launch_nvfp4_quant_col_1x16,
    launch_nvfp4_quant_row_1x16,
    launch_nvfp4_quant_weight_2d_16x16,
    list_fp8_block_quant_aot_specs,
    list_nvfp4_quant_aot_specs,
    nvfp4_scale_buffer_bytes,
)
from sleek.splitk import (
    list_splitk_reduce_scaled_aot_specs,
    splitk_reduce_scaled,
)

FIVE_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100a", "sm_100f", "sm_103f", "sm_107f")


def _has_cuda() -> bool:
    try:
        return bool(sleek.cuda.is_available())
    except Exception:
        return False


def _to_cuda_bf16(arr_f32: np.ndarray):
    u16 = _dtype.f32_to_bf16_u16(np.asarray(arr_f32, dtype=np.float32))
    return sleek.from_numpy(u16).view(sleek.bfloat16).to("cuda")


def _bf16_round_np(arr_f32: np.ndarray) -> np.ndarray:
    return _dtype.bf16_u16_to_f32(_dtype.f32_to_bf16_u16(np.asarray(arr_f32, dtype=np.float32)))


def _assert_zero_spills(art: Any, label: str = "") -> None:
    sb = art.stack_bytes
    assert isinstance(sb, int) and not isinstance(sb, bool) and sb == 0, f"{label}: stack_bytes={sb!r}"
    assert isinstance(art.regs, int) and not isinstance(art.regs, bool) and art.regs > 0, f"{label}: regs={art.regs!r}"


def _assert_clean_lint(art: Any, label: str = "") -> None:
    ptx = _aot.dsl_ptx_for(art)
    assert isinstance(ptx, str) and len(ptx) > 0, f"{label}: missing PTX"
    reps = sleek_ptx.lint_text(ptx)
    assert sleek_ptx.verdict(reps) in ("pass", "vacuous"), (label, sleek_ptx.reasons(reps))
    assert isinstance(art.lint, dict), f"{label}: art.lint must be dict, got {art.lint!r}"
    assert art.lint.get("lint") in ("pass", "vacuous"), (label, art.lint)
    assert art.lint.get("pdl_lint") in ("pass", "inactive", "vacuous"), (label, art.lint)


class _FakeCudaTensor:
    """Minimal mock CUDA tensor for CPU validation & capture tests."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: str = "bfloat16",
        ptr: int = 0x100000,
        *,
        is_cuda: bool = True,
        contiguous: bool = True,
        strides: tuple[int, ...] | None = None,
    ) -> None:
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self._ptr = int(ptr)
        self.is_cuda = is_cuda
        self._contiguous = contiguous
        self._strides = strides
        self.device = "cuda:0" if is_cuda else "cpu"

    def data_ptr(self) -> int:
        return self._ptr

    def is_contiguous(self) -> bool:
        return self._contiguous

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= int(d)
        return n

    def element_size(self) -> int:
        return int(_dtype.by_name(self.dtype).itemsize)

    def stride(self) -> tuple[int, ...]:
        if self._strides is not None:
            return self._strides
        st: list[int] = []
        acc = 1
        for d in reversed(self.shape):
            st.append(acc)
            acc *= max(1, int(d))
        return tuple(reversed(st))


def _unswizzle_cutlass_128x4_u8(sf_flat: np.ndarray, mn: int, groups: int) -> np.ndarray:
    """Unpack 1-D ``cutlass_128x4`` uint8 buffer into ``[mn, groups]`` using ``BlockScaled.scale_offset``."""
    raw = np.asarray(sf_flat, dtype=np.uint8).ravel()
    out = np.empty((mn, groups), dtype=np.uint8)
    for m in range(mn):
        for g in range(groups):
            out[m, g] = raw[MX8.scale_offset(m, g, groups)]
    return out


# ---------------------------------------------------------------------------
# 1. CuTe 4.9.0 Scale-Factor Layouts (cutlass_128x4, sm103_8x4x4, unpack_scale_factors)
# ---------------------------------------------------------------------------


def test_cute49_scale_factor_layouts_in_cute_jit_cpu(tmp_path: Path) -> None:
    """Verify cutlass_128x4 and sm103_8x4x4 offsets & 3-D batch stride inside live @cute.jit (isolated subprocess)."""
    import importlib.util
    if importlib.util.find_spec("cutlass") is None:
        pytest.skip("cutlass not installed")
    script = """
import dataclasses, json
import cutlass
import cutlass.cute as cute
from cutlass.utils.blockscaled_layout import (
    BlockScaledBasicChunk,
    Sm103BlockScaledBasicChunk,
    tile_atom_to_shape_SF,
)
from sleek.dsl import MX8

bs_100 = MX8
bs_103 = dataclasses.replace(MX8, layout="sm103_8x4x4")
results = {}

@cute.jit
def _probe():
    c100 = BlockScaledBasicChunk(32)
    c103 = Sm103BlockScaledBasicChunk(32)
    lay_3d = tile_atom_to_shape_SF((256, 512, 3), 32)
    results["cosize_3d"] = int(cute.cosize(lay_3d))
    off_100 = []
    off_103 = []
    for m in cutlass.range_constexpr(128):
        for g in cutlass.range_constexpr(4):
            off_100.append((m, g, int(cute.crd2idx((m, g * 32), c100.layout))))
            off_103.append((m, g, int(cute.crd2idx((m, g * 32), c103.layout))))
    results["off_100"] = off_100
    results["off_103"] = off_103
    b_offs = []
    for l_idx in (0, 1, 2):
        for m in (0, 31, 32, 127, 128, 255):
            for g in (0, 3, 4, 15):
                b_offs.append((l_idx, m, g, int(cute.crd2idx((m, g * 32, l_idx), lay_3d))))
    results["b_offs"] = b_offs

_probe()
assert results["cosize_3d"] == bs_100.scale_bytes((3, 256, 512)) == 12288
assert bs_100.scale_batch_stride((3, 256, 512)) == 4096
for m, g, want in results["off_100"]:
    assert bs_100.scale_offset(m, g, 4) == want, (m, g, want)
for m, g, want in results["off_103"]:
    assert bs_103.scale_offset(m, g, 4) == want, (m, g, want)
for l_idx, m, g, want in results["b_offs"]:
    assert bs_100.scale_offset(m, g, 16, batch=l_idx, mn=256) == want, (l_idx, m, g, want)
print("CUTE49_LAYOUT_OK")
"""
    probe_py = tmp_path / "probe_cute49_layout.py"
    probe_py.write_text(script, encoding="utf-8")
    proc = subprocess.run([sys.executable, str(probe_py)], capture_output=True, text=True)
    assert proc.returncode == 0, f"CuTe 4.9 layout probe failed:\n{proc.stdout}\n{proc.stderr}"
    assert "CUTE49_LAYOUT_OK" in proc.stdout


def test_cute49_unpack_scale_factors_torch_parity() -> None:
    """Verify BlockScaled.scale_offset & BlockScaledTensor.padded_scale_shape match CuTe unpack_scale_factors."""
    torch = pytest.importorskip("torch")
    import importlib.util
    if importlib.util.find_spec("cutlass") is None:
        pytest.skip("cutlass not installed")
    from cutlass.utils.gemm.tensor_utils import unpack_scale_factors

    for bs, vec, mn, k, L in (
        (MX8, 32, 140, 192, 1),
        (MX8, 32, 256, 512, 3),
        (NVFP4, 16, 130, 80, 2),
    ):
        groups = k // vec
        logical = (L, mn, k) if L > 1 else (mn, k)
        pad_shape = bs.padded_scale_shape(logical, is_k_major=True)
        nbytes = bs.scale_bytes(logical, is_k_major=True)
        assert nbytes == int(np.prod(pad_shape))

        # Populate unique deterministic scale values per (l, m, g) using BlockScaled.scale_offset
        packed = torch.zeros(nbytes, dtype=torch.float32)
        expected = torch.zeros((mn, k, L), dtype=torch.float32)
        for l_idx in range(L):
            for m in range(mn):
                for g in range(groups):
                    val = float(1 + ((l_idx * 97 + m * 17 + g * 3) % 251))
                    off = bs.scale_offset(m, g, groups, batch=l_idx, mn=mn)
                    packed[off] = val
                    expected[m, g * vec : (g + 1) * vec, l_idx] = val

        sf_3d = packed.view(L, pad_shape[-2], pad_shape[-1])
        unpacked = unpack_scale_factors(sf_3d, vec, mn, k, L)
        assert torch.equal(unpacked, expected), (bs.name, mn, k, L)

        # Also verify BlockScaledTensor 3-D block_axis -1 vs -2 padded_scale_shape
        bst_k = BlockScaledTensor(codes=packed, scales=packed, format=bs, logical_shape=(L, mn, k), block_axis=-1)
        bst_mn = BlockScaledTensor(codes=packed, scales=packed, format=bs, logical_shape=(L, k, mn), block_axis=-2)
        assert bst_k.is_k_major is True and bst_mn.is_k_major is False
        assert bst_k.padded_scale_shape == bst_mn.padded_scale_shape == (L, pad_shape[-2], pad_shape[-1])


# ---------------------------------------------------------------------------
# 2. BlockScaled, QuantPolicy, BlockScaledTensor & Re-Exports
# ---------------------------------------------------------------------------


def test_blockscaled_replace_legacy_2d_and_3d_block_axis() -> None:
    """Verify dataclasses.replace, legacy positional BlockScaled, 2-D .flat/.along/realisable, and 3-D block_axis."""
    # Re-exports in sleek.quant match canonical Layer-0 classes & blockwise_fp8 delegates quant specs down to Layer-2
    assert QuantBlockScaled is BlockScaled
    assert QuantQuantPolicy is QuantPolicy
    for name in ("BlockScaled", "QuantPolicy", "BlockScaledTensor", "quantize_blockscaled"):
        assert name in sleek.quant.__all__
    assert MXFP8_E4M3 is MX8 and MXFP8_E5M2 is MX8_E5M2
    bf8_specs = list_blockwise_fp8_aot_specs("sm_120a")
    assert len(bf8_specs) == 8
    quant_specs = [sp for sp in bf8_specs if "make_quantize_fp8_" in sp["qualname"]]
    assert len(quant_specs) == 4
    assert all(sp["mod_name"] == "sleek.quant._blockscaled._fp8_block_cute" for sp in quant_specs)

    # dataclasses.replace including NVFP4_MODELOPT block=32 and bool rejection
    r_mopt = dataclasses.replace(NVFP4_MODELOPT, block=32)
    assert r_mopt.block_shape == (1, 32) and r_mopt.block == 32 and r_mopt.tensor_scale == dt.f32
    assert r_mopt.layout == "flat_2d" and r_mopt.rule == "nv_rne"
    with pytest.raises(TypeError):
        dataclasses.replace(NVFP4_MODELOPT, block=True)
    with pytest.raises(TypeError):
        BlockScaled(dt.e4m3, dt.e8m0, True)

    # Legacy positional 3-arg and 8-arg BlockScaled constructors + pickle round-trip
    leg3 = BlockScaled(dt.e4m3, dt.e8m0, 32)
    assert leg3 == MX8 and hash(leg3) == hash(MX8)
    leg8 = BlockScaled(dt.e2m1, dt.e4m3, 16, "nv", "rn_satfinite", "cutlass_128x4", None, "NVFP4")
    assert leg8 == NVFP4 and pickle.loads(pickle.dumps(leg8)) == NVFP4

    # 2-D BlockScaled: .flat() / .along() preserve block_shape without reading .block; realisable() -> E-BLOCK
    M, N = dims(M=128, N=128)
    assert FP8_BLOCK_128X128.is_2d_block is True
    with pytest.raises(ValueError):
        _ = FP8_BLOCK_128X128.block
    with pytest.raises(ValueError):
        _ = FP8_BLOCK_128X128.sf_vec_size
    f2d = FP8_BLOCK_128X128.flat()
    assert f2d.block_shape == (128, 128) and f2d.layout == "flat_2d"
    a2d = FP8_BLOCK_128X128.along(M)
    assert a2d.block_shape == (128, 128) and a2d.blocked is M
    for role in ("input", "output"):
        with pytest.raises(EmitError) as ei:
            FP8_BLOCK_128X128.realisable(None, role)
        assert ei.value.code == "E-BLOCK"

    # BlockScaledTensor 3-D block_axis -1 vs -2, strict validation, and properties
    c_tok = _FakeCudaTensor((3, 128, 256), "float8_e4m3fn", 0x10000)
    s_tok = _FakeCudaTensor((3 * 1024,), "uint8", 0x20000)
    bst_k = BlockScaledTensor(codes=c_tok, scales=s_tok, format=MX8, logical_shape=(3, 128, 256), block_axis=-1)
    assert bst_k.is_k_major is True
    assert bst_k.sf_vec_size == 32
    assert bst_k.padded_scale_shape == (3, 128, 8)

    bst_mn = BlockScaledTensor(codes=c_tok, scales=s_tok, format=MX8, logical_shape=(3, 128, 256), block_axis=-2)
    assert bst_mn.is_k_major is False
    assert bst_mn.padded_scale_shape == (3, 256, 4)

    bst_pos = BlockScaledTensor(codes=c_tok, scales=s_tok, format=MX8, logical_shape=(3, 128, 256), block_axis=1)
    assert bst_pos.is_k_major is False and bst_pos.padded_scale_shape == (3, 256, 4)

    # Reject batch axis (0 / -3), out-of-range axis, bool axis/shape, non-tuple shape, zero dims, None buffers
    for bad_ax in (0, -3, 3, -4):
        with pytest.raises(ValueError):
            BlockScaledTensor(codes=c_tok, scales=s_tok, format=MX8, logical_shape=(3, 128, 256), block_axis=bad_ax)
    with pytest.raises(TypeError):
        BlockScaledTensor(codes=c_tok, scales=s_tok, format=MX8, logical_shape=(128, 256), block_axis=True)
    with pytest.raises(TypeError):
        BlockScaledTensor(codes=c_tok, scales=s_tok, format=MX8, logical_shape=(True, 256))
    with pytest.raises(TypeError):
        BlockScaledTensor(codes=c_tok, scales=s_tok, format=MX8, logical_shape=[128, 256])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        BlockScaledTensor(codes=c_tok, scales=s_tok, format=MX8, logical_shape=(128,))
    with pytest.raises(ValueError):
        BlockScaledTensor(codes=c_tok, scales=s_tok, format=MX8, logical_shape=(0, 256))
    with pytest.raises(TypeError):
        BlockScaledTensor(codes=c_tok, scales=s_tok, format="MX8", logical_shape=(128, 256))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        BlockScaledTensor(codes=None, scales=s_tok, format=MX8, logical_shape=(128, 256))
    with pytest.raises(ValueError):
        BlockScaledTensor(codes=c_tok, scales=None, format=MX8, logical_shape=(128, 256))


# ---------------------------------------------------------------------------
# 3. _aot.py AST-Transitive Dependency Invalidation (+ shutdown_aot_worker_pool)
# ---------------------------------------------------------------------------


@pytest.mark.compile
def test_aot_ast_transitive_dep_invalidation_with_worker_shutdown(tmp_path: Path) -> None:
    """Mutating a transitive dependency + shutdown_aot_worker_pool() must invalidate cache key and recompile."""
    # 1. Pure AST-transitive graph invalidation inside an isolated fake package root
    fake_pkg = tmp_path / "sleek"
    fake_pkg.mkdir()
    leaf = fake_pkg / "_leaf_const.py"
    mid = fake_pkg / "_mid_helper.py"
    fac = fake_pkg / "_top_factory.py"
    leaf.write_text("SCALE_VAL = 1.25\n", encoding="utf-8")
    mid.write_text("from sleek._leaf_const import SCALE_VAL\n", encoding="utf-8")
    fac.write_text(
        "def make_k():\n"
        "    from sleek._mid_helper import SCALE_VAL\n"
        "    return SCALE_VAL\n",
        encoding="utf-8",
    )
    deps1, sha1 = _aot._resolve_ast_deps(fac, pkg_root=fake_pkg)
    assert leaf.resolve() in deps1 and mid.resolve() in deps1 and len(sha1) == 64

    leaf.write_text("SCALE_VAL = 2.75\n", encoding="utf-8")
    _aot.shutdown_aot_worker_pool()
    deps2, sha2 = _aot._resolve_ast_deps(fac, pkg_root=fake_pkg)
    assert deps2 == deps1 and sha2 != sha1

    # 2. Live compile_cute_factory_aot invalidation via dep_files + shutdown_aot_worker_pool()
    helper_py = tmp_path / "dep_const_mod.py"
    kernel_py = tmp_path / "dep_kernel_mod.py"
    cache_dir = tmp_path / "aot_cache"
    helper_py.write_text("MAGIC_IMM = 0x11223344\n", encoding="utf-8")
    kernel_py.write_text(
        "import importlib.util\n"
        "from pathlib import Path\n"
        f"_HELPER = Path({str(helper_py)!r})\n"
        "def _load_magic():\n"
        "    spec = importlib.util.spec_from_file_location('_dep_const_mod_dyn', _HELPER)\n"
        "    mod = importlib.util.module_from_spec(spec)\n"
        "    spec.loader.exec_module(mod)\n"
        "    return int(mod.MAGIC_IMM)\n"
        "def make_magic_store():\n"
        "    import cuda.bindings.driver as cuda_driver\n"
        "    import cutlass\n"
        "    import cutlass.cute as cute\n"
        "    import cutlass.cute.arch as arch\n"
        "    magic = _load_magic()\n"
        "    @cute.kernel\n"
        "    def _k(dst: cutlass.Uint64):\n"
        "        arch.inline_ptx('st.global.u32 [{$r0}], {$r1};', read_only_args=[cutlass.Uint64(dst), cutlass.Uint32(magic)])\n"
        "    @cute.jit\n"
        "    def _launch(dst: cutlass.Uint64, stream: cuda_driver.CUstream):\n"
        "        _k(dst).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)\n"
        "    return _launch, (cutlass.Uint64(0), cuda_driver.CUstream(0))\n",
        encoding="utf-8",
    )

    art1 = _aot.compile_cute_factory_aot(
        "dep_kernel_mod",
        "make_magic_store",
        target="sm_120a",
        name="sleek_test_dep_inv",
        cache_dir=cache_dir,
        mod_file=kernel_py,
        dep_files=[helper_py],
        allow_spill=False,
    )
    ptx1 = _aot.dsl_ptx_for(art1)
    assert "287454020" in ptx1 or "0x11223344" in ptx1.lower()

    # Mutate dependency and shut down worker pool before recompiling
    helper_py.write_text("MAGIC_IMM = 0x55667788\n", encoding="utf-8")
    _aot.shutdown_aot_worker_pool()

    art2 = _aot.compile_cute_factory_aot(
        "dep_kernel_mod",
        "make_magic_store",
        target="sm_120a",
        name="sleek_test_dep_inv",
        cache_dir=cache_dir,
        mod_file=kernel_py,
        dep_files=[helper_py],
        allow_spill=False,
    )
    ptx2 = _aot.dsl_ptx_for(art2)
    assert art2.cache_key != art1.cache_key
    assert art2.cached is False
    assert "1432778632" in ptx2 or "0x55667788" in ptx2.lower()


# ---------------------------------------------------------------------------
# 4. Complete Fail-Loud Unsupported Matrix & CaptureError Guards (CPU)
# ---------------------------------------------------------------------------


def test_quantize_blockscaled_complete_fail_loud_matrix_cpu() -> None:
    """Exhaustively verify every unsupported format, policy knob, zero-extent, alignment, grid limit & DSL guard."""
    x_ok = _FakeCudaTensor((64, 128), "bfloat16", 0x100000)

    # 1. Unsupported formats: NVFP4_MODELOPT (flat_2d), MXFP4, sm103_8x4x4
    with pytest.raises(NotImplementedError, match="NVFP4_MODELOPT|flat_2d"):
        quantize_blockscaled(x_ok, NVFP4_MODELOPT, target="sm_120a")
    with pytest.raises(NotImplementedError, match="MXFP4"):
        quantize_blockscaled(x_ok, MXFP4, target="sm_120a")
    with pytest.raises(NotImplementedError, match="sm103_8x4x4"):
        quantize_blockscaled(x_ok, dataclasses.replace(MX8, layout="sm103_8x4x4"), target="sm_120a")

    # 2. Unsupported QuantPolicy knobs & fail-loud nv_ceil / FP8_BLOCK_128X128 axis=-2
    with pytest.raises(NotImplementedError, match="nv_rne"):
        quantize_blockscaled(x_ok, NVFP4, target="sm_120a")
    with pytest.raises(NotImplementedError, match="nv_rne"):
        quantize_blockscaled(x_ok, NVFP4, QuantPolicy(scale_rule="nv_ceil"), target="sm_120a")
    with pytest.raises(NotImplementedError, match="nv_rne"):
        quantize_blockscaled(x_ok, NVFP4_RNE, QuantPolicy(scale_rule="nv_ceil"), target="sm_120a")
    with pytest.raises(NotImplementedError, match="FP8_BLOCK_128X128"):
        quantize_blockscaled(x_ok, FP8_BLOCK_128X128, axis=-2, target="sm_120a")
    with pytest.raises(NotImplementedError, match="nan_policy"):
        quantize_blockscaled(x_ok, MX8, QuantPolicy(nan_policy="quiet_saturate"), target="sm_120a")
    with pytest.raises(NotImplementedError, match="two_level"):
        quantize_blockscaled(x_ok, NVFP4_RNE, QuantPolicy(two_level=False), target="sm_120a")
    with pytest.raises(NotImplementedError, match="two_level"):
        quantize_blockscaled(x_ok, MX8, QuantPolicy(two_level=True), target="sm_120a")
    with pytest.raises(NotImplementedError, match="two_level"):
        quantize_blockscaled(x_ok, FP8_BLOCK_1X128, QuantPolicy(two_level=True), target="sm_120a")
    with pytest.raises(NotImplementedError, match="rounding"):
        quantize_blockscaled(x_ok, MX8, QuantPolicy(rounding="rs_satfinite"), target="sm_120a")
    with pytest.raises(NotImplementedError, match="rounding"):
        quantize_blockscaled(x_ok, FP8_BLOCK_1X128, QuantPolicy(rounding="rs_satfinite"), target="sm_120a")
    with pytest.raises(NotImplementedError, match="rounding"):
        quantize_blockscaled(
            x_ok, NVFP4_RNE, QuantPolicy(quant_block_shape=(16, 16), rounding="rs_satfinite"), target="sm_120a"
        )
    with pytest.raises(NotImplementedError, match="transform"):
        quantize_blockscaled(x_ok, MX8, QuantPolicy(transform="h16_rht"), target="sm_120a")
    with pytest.raises(NotImplementedError, match="transform"):
        quantize_blockscaled(x_ok, FP8_BLOCK_1X128, QuantPolicy(transform="h16_rht"), target="sm_120a")
    with pytest.raises(NotImplementedError, match="transform"):
        quantize_blockscaled(
            x_ok, NVFP4_RNE, QuantPolicy(quant_block_shape=(16, 16), transform="h16_rht"), target="sm_120a"
        )
    with pytest.raises(ValueError, match="scale_rule"):
        quantize_blockscaled(x_ok, NVFP4, QuantPolicy(scale_rule="mx"), target="sm_120a")
    with pytest.raises(ValueError, match="scale_rule"):
        quantize_blockscaled(x_ok, MX8, QuantPolicy(scale_rule="nv_ceil"), target="sm_120a")
    with pytest.raises(ValueError, match="scale_rule"):
        quantize_blockscaled(x_ok, FP8_BLOCK_1X128, QuantPolicy(scale_rule="mx"), target="sm_120a")
    with pytest.raises(ValueError, match="eps"):
        quantize_blockscaled(x_ok, MX8, QuantPolicy(eps=1e-6), target="sm_120a")
    with pytest.raises(ValueError, match="eps"):
        quantize_blockscaled(x_ok, NVFP4_RNE, QuantPolicy(eps=1e-6), target="sm_120a")
    with pytest.raises(ValueError, match="quant_block_shape"):
        quantize_blockscaled(x_ok, MX8, QuantPolicy(quant_block_shape=(16, 16)), target="sm_120a")
    with pytest.raises(NotImplementedError, match="dual"):
        quantize_blockscaled(x_ok, FP8_BLOCK_1X128, dual=True, target="sm_120a")

    # 3. CPU tensor rejected
    with pytest.raises(TypeError, match="CUDA"):
        quantize_blockscaled(_FakeCudaTensor((64, 128), "bfloat16", 0x100000, is_cuda=False), MX8, target="sm_120a")
    with pytest.raises(TypeError, match="CUDA"):
        quantize_blockscaled(_FakeCudaTensor((64, 128), "bfloat16", 0x100000, is_cuda=False), NVFP4_RNE, target="sm_120a")

    # 4. Zero-extent M=0 / K=0 / N=0 / E=0 across MX8, FP8_BLOCK, NVFP4_RNE
    for zshape in ((0, 128), (64, 0)):
        zt = _FakeCudaTensor(zshape, "bfloat16", 0x100000)
        for fmt in (MX8, FP8_BLOCK_1X128, NVFP4_RNE):
            with pytest.raises(ValueError):
                quantize_blockscaled(zt, fmt, target="sm_120a")
    for zshape3 in ((0, 128, 128), (2, 0, 128), (2, 128, 0)):
        with pytest.raises(ValueError):
            quantize_blockscaled(_FakeCudaTensor(zshape3, "bfloat16", 0x100000), FP8_BLOCK_128X128, target="sm_120a")

    # 5. MXFP8_FLAT col & dual rejected; MX8 col K=8/K=24 & 8B unaligned sub-views rejected
    with pytest.raises(ValueError, match="cutlass_128x4"):
        quantize_blockscaled(x_ok, MXFP8_FLAT, axis=-2, target="sm_120a")
    with pytest.raises(ValueError, match="cutlass_128x4"):
        quantize_blockscaled(x_ok, MXFP8_FLAT, dual=True, target="sm_120a")
    for bad_k in (8, 24):
        with pytest.raises(ValueError, match="divisible by 16"):
            quantize_blockscaled(_FakeCudaTensor((64, bad_k), "bfloat16", 0x100000), MX8, axis=-2, target="sm_120a")
    with pytest.raises(ValueError, match="16-byte aligned"):
        quantize_blockscaled(_FakeCudaTensor((64, 64), "bfloat16", 0x100008), MX8, axis=-1, target="sm_120a")
    with pytest.raises(ValueError, match="16-byte aligned"):
        quantize_blockscaled(_FakeCudaTensor((64, 64), "bfloat16", 0x100008), MX8, axis=-2, target="sm_120a")
    with pytest.raises(TypeError, match="bfloat16|float16"):
        quantize_blockscaled(_FakeCudaTensor((64, 64), "float32", 0x100000), MX8, dual=True, target="sm_120a")

    # 6. FP8 1x128 & 128x128 unaligned sub-views & gridDim.y > 65535
    with pytest.raises(ValueError, match="8-byte aligned"):
        quantize_blockscaled(_FakeCudaTensor((4, 128), "bfloat16", 0x100004), FP8_BLOCK_1X128, target="sm_120a")
    with pytest.raises(ValueError, match="16-byte aligned"):
        quantize_blockscaled(_FakeCudaTensor((4, 128), "float32", 0x100008), FP8_BLOCK_1X128, target="sm_120a")
    with pytest.raises(ValueError, match="65535"):
        quantize_blockscaled(_FakeCudaTensor((4, 65536 * 128), "bfloat16", 0x100000), FP8_BLOCK_1X128, target="sm_120a")
    with pytest.raises(ValueError, match="8-byte aligned"):
        quantize_blockscaled(_FakeCudaTensor((128, 128), "bfloat16", 0x100004), FP8_BLOCK_128X128, target="sm_120a")
    with pytest.raises(ValueError, match="65535"):
        quantize_blockscaled(
            _FakeCudaTensor((65536, 128, 128), "bfloat16", 0x100000), FP8_BLOCK_128X128, target="sm_120a"
        )

    # 7. NVFP4 col K % 16 != 0, 0-elem seed_tensor, 4B-aligned 2D weight codes / s_buf, and gridDim.y > 65535
    with pytest.raises(ValueError, match="multiples of 16"):
        quantize_blockscaled(_FakeCudaTensor((64, 24), "bfloat16", 0x100000), NVFP4_RNE, axis=-2, target="sm_120a")
    with pytest.raises(ValueError, match="seed_tensor"):
        launch_nvfp4_quant_row_1x16(
            _FakeCudaTensor((64, 64), "bfloat16", 0x100000),
            _FakeCudaTensor((64, 32), "uint8", 0x200000),
            _FakeCudaTensor((512,), "uint8", 0x300000),
            _FakeCudaTensor((2,), "float32", 0x400000),
            m=64,
            k=64,
            use_sr=True,
            seed_tensor=_FakeCudaTensor((0,), "int32", 0x500000),
        )
    with pytest.raises(ValueError, match="seed_tensor"):
        launch_nvfp4_quant_col_1x16(
            _FakeCudaTensor((64, 64), "bfloat16", 0x100000),
            _FakeCudaTensor((64, 32), "uint8", 0x200000),
            _FakeCudaTensor((512,), "uint8", 0x300000),
            _FakeCudaTensor((2,), "float32", 0x400000),
            m=64,
            k=64,
            use_sr=True,
            seed_tensor=_FakeCudaTensor((0,), "int32", 0x500000),
        )
    with pytest.raises(ValueError, match="8-byte aligned"):
        launch_nvfp4_quant_weight_2d_16x16(
            _FakeCudaTensor((64, 64), "bfloat16", 0x100000),
            _FakeCudaTensor((64, 32), "uint8", 0x200004),  # 4B aligned, needs 8B!
            _FakeCudaTensor((512,), "uint8", 0x300000),
            None,
            None,
            _FakeCudaTensor((2,), "float32", 0x400000),
            n=64,
            k=64,
            emit_row=True,
            emit_col=False,
        )
    with pytest.raises(ValueError, match="8-byte aligned"):
        launch_nvfp4_quant_weight_2d_16x16(
            _FakeCudaTensor((64, 64), "bfloat16", 0x100000),
            _FakeCudaTensor((64, 32), "uint8", 0x200000),
            _FakeCudaTensor((512,), "uint8", 0x300000),
            None,
            None,
            _FakeCudaTensor((2,), "float32", 0x400004),  # 4B aligned s_buf, needs 8B!
            n=64,
            k=64,
            emit_row=True,
            emit_col=False,
        )
    # gridDim.y > 65535 across ALL 4 NVFP4 modes
    with pytest.raises(ValueError, match="65535"):
        launch_nvfp4_quant_row_1x16(
            _FakeCudaTensor((16, 65536 * 64), "bfloat16", 0x100000),
            _FakeCudaTensor((16, 65536 * 32), "uint8", 0x20000000),
            _FakeCudaTensor((512,), "uint8", 0x30000000),
            _FakeCudaTensor((2,), "float32", 0x40000000),
            m=16,
            k=65536 * 64,
        )
    with pytest.raises(ValueError, match="65535"):
        launch_nvfp4_quant_col_1x16(
            _FakeCudaTensor((65536 * 64, 16), "bfloat16", 0x100000),
            _FakeCudaTensor((16, 65536 * 32), "uint8", 0x20000000),
            _FakeCudaTensor((512,), "uint8", 0x30000000),
            _FakeCudaTensor((2,), "float32", 0x40000000),
            m=65536 * 64,
            k=16,
        )
    with pytest.raises(ValueError, match="65535"):
        launch_nvfp4_quant_weight_2d_16x16(
            _FakeCudaTensor((65536 * 64, 16), "bfloat16", 0x100000),
            _FakeCudaTensor((65536 * 64, 8), "uint8", 0x20000000),
            _FakeCudaTensor((512,), "uint8", 0x30000000),
            None,
            None,
            _FakeCudaTensor((2,), "float32", 0x40000000),
            n=65536 * 64,
            k=16,
            emit_row=True,
            emit_col=False,
        )
    with pytest.raises(ValueError, match="65535"):
        launch_nvfp4_amax_dual(
            _FakeCudaTensor((16, 65536 * 128), "bfloat16", 0x100000),
            _FakeCudaTensor((256,), "float32", 0x20000000),
            _FakeCudaTensor((256,), "float32", 0x20010000),
            _FakeCudaTensor((2,), "float32", 0x20020000),
            _FakeCudaTensor((2,), "float32", 0x20030000),
            rows=16,
            cols=65536 * 128,
        )

    # 8. DSL compile-time fail-loud guards
    M, N, K = dims(M=128, N=128, K=128)
    # MXFP8_FLAT in rows -> EmitError
    with pytest.raises(EmitError) as ei_flat_row:
        @kernel
        def _bad_flat_rows(x: BF16[M, N]):
            r = ex.rsqrt(ex.mean(x * x) + 1e-6)
            return {"q": MXFP8_FLAT(x * r)}
    assert ei_flat_row.value.code == "E-BLOCK"

    # MX8_E5M2 in rows -> EmitError("E-BLOCK")
    with pytest.raises(EmitError) as ei_e5_row:
        @kernel
        def _bad_e5m2_rows(x: BF16[M, N]):
            r = ex.rsqrt(ex.mean(x * x) + 1e-6)
            return {"q": MX8_E5M2(x * r)}
    assert ei_e5_row.value.code == "E-BLOCK"

    # NVFP4(y, norm_const=inv_s) -> EmitError("E-TYPE")
    with pytest.raises(EmitError) as ei_nv_nc:
        @kernel
        def _bad_nv_nc(a: BF16[M, K], b: BF16[N, K], inv_s: F32.device_scalar):
            return {"q": NVFP4(a @ b.T, norm_const=inv_s)}
    assert ei_nv_nc.value.code == "E-TYPE"

    # NVFP4_RNE.compact_pairs(y, norm_const=inv_s) -> EmitError("E-TYPE")
    with pytest.raises(EmitError) as ei_cp_nc:
        @kernel
        def _bad_cp_nc(a: BF16[M, K], b: BF16[N, K], inv_s: F32.device_scalar):
            g0, u0 = ex.pairs(a @ b.T)
            return {"q": NVFP4_RNE.compact_pairs(g0 * u0, norm_const=inv_s)}
    assert ei_cp_nc.value.code == "E-TYPE"

    # 4-bit FP4 orientation guard on BOTH sm_120a and sm_100f -> EmitError("E-QUANT-VIA")
    def _run_orient(t: str, spec: Any) -> None:
        @kernel(target=t)
        def _k(a: BF16[M, K], b: BF16[N, K]):
            return {"q": spec(a @ b.T)}

        make_plan(_k)

    for tgt in ("sm_120a", "sm_100f"):
        for bad_spec in (NVFP4_RNE[M, N].major(M), NVFP4_RNE.along(N)[M, N].major(M), MXFP4[M, N].major(M)):
            with pytest.raises(EmitError) as ei_qvia:
                _run_orient(tgt, bad_spec)
            assert ei_qvia.value.code == "E-QUANT-VIA", (tgt, bad_spec)


def test_capture_error_before_alloc_and_cold_cache_miss_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """CaptureError must be raised BEFORE any allocation when out/workspace is omitted or cache is cold."""
    import sleek.quant._blockscaled as bs_mod
    import sleek.quant._blockscaled._mx_dispatch as mx_mod

    monkeypatch.setattr(_capture, "depth", 1)
    monkeypatch.setattr(
        bs_mod,
        "alloc_like",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("alloc_like must NOT run during capture")),
    )
    monkeypatch.setattr(
        mx_mod,
        "alloc_like",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("mx alloc_like must NOT run during capture")),
    )

    x = _FakeCudaTensor((128, 128), "bfloat16", 0x100000)

    # Omitted out during capture -> CaptureError across all families
    for fmt, kw in (
        (MX8, {"axis": -1}),
        (MX8, {"axis": -2}),
        (MX8, {"dual": True}),
        (MXFP8_FLAT, {"axis": -1}),
        (FP8_BLOCK_1X128, {"axis": -1}),
        (FP8_BLOCK_128X128, {"axis": -1}),
        (NVFP4_RNE, {"axis": -1}),
        (NVFP4_RNE, {"axis": -2}),
        (NVFP4_RNE, {"policy": QuantPolicy(quant_block_shape=(16, 16))}),
    ):
        with pytest.raises(CaptureError):
            quantize_blockscaled(x, fmt, target="sm_120a", **kw)

    # Cold MX8 / FP8 / NVFP4 launcher misses + NVFP4 out provided with workspace=None during capture -> CaptureError
    clear_mx8_launcher_cache()
    q_mx = _FakeCudaTensor((128, 128), "float8_e4m3fn", 0x200000)
    sf_mx = _FakeCudaTensor((512,), "uint8", 0x300000)
    bst_mx = BlockScaledTensor(codes=q_mx, scales=sf_mx, format=MX8, logical_shape=(128, 128), block_axis=-1)
    with pytest.raises(CaptureError, match="not cached during CUDA Graph capture"):
        quantize_blockscaled(x, MX8, out=bst_mx, target="sm_120a")

    with bs_mod._FP8_RUNNER_LOCK:
        bs_mod._FP8_RUNNER_CACHE.clear()
    q_fp8 = _FakeCudaTensor((128, 128), "float8_e4m3fn", 0x200000)
    s_fp8 = _FakeCudaTensor((128, 1), "float32", 0x300000)
    bst_fp8 = BlockScaledTensor(codes=q_fp8, scales=s_fp8, format=FP8_BLOCK_1X128, logical_shape=(128, 128), block_axis=-1)
    with pytest.raises(CaptureError, match="not cached during CUDA Graph capture"):
        quantize_blockscaled(x, FP8_BLOCK_1X128, out=bst_fp8, target="sm_120a")

    q_nv = _FakeCudaTensor((128, 64), "uint8", 0x200000)
    sf_nv = _FakeCudaTensor((nvfp4_scale_buffer_bytes(128, 128),), "uint8", 0x300000)
    ts_nv = _FakeCudaTensor((1,), "float32", 0x400000)
    inv_nv = _FakeCudaTensor((1,), "float32", 0x400004)
    bst_nv = BlockScaledTensor(
        codes=q_nv,
        scales=sf_nv,
        format=NVFP4_RNE,
        logical_shape=(128, 128),
        block_axis=-1,
        tensor_scale=ts_nv,
        inv_tensor_scale=inv_nv,
    )
    # Missing workspace during capture even when out is pre-allocated -> CaptureError
    with pytest.raises(CaptureError, match="workspace"):
        quantize_blockscaled(x, NVFP4_RNE, out=bst_nv, workspace=None, target="sm_120a")

    # Cold NVFP4 launcher miss during capture (both out and workspace pre-allocated) -> CaptureError
    with bs_mod._NVFP4_RUNNER_LOCK:
        bs_mod._NVFP4_RUNNER_CACHE.clear()
    ws_nv = _FakeCudaTensor((256,), "float32", 0x500000)
    with pytest.raises(CaptureError, match="not cached during CUDA Graph capture"):
        quantize_blockscaled(x, NVFP4_RNE, out=bst_nv, workspace=ws_nv, target="sm_120a")

    # splitk_reduce_scaled with out=None during capture -> CaptureError
    partials = _FakeCudaTensor((4, 32, 64), "float32", 0x100000)
    sa = _FakeCudaTensor((1,), "float32", 0x200000)
    sb = _FakeCudaTensor((1,), "float32", 0x200100)
    with pytest.raises(CaptureError):
        splitk_reduce_scaled(partials, sa, sb, target="sm_120a")


def test_adversarial_v1_mx_stream0_and_bad_out_type_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: stream=0 never collapses to None in memset; bad out raises TypeError; stack_bytes=None fails closed."""
    import sleek._native as native_mod
    import sleek.quant._blockscaled._mx_dispatch as mx_mod

    # 1. stream=0 passed unconditionally to _native.memset (NEVER None!) + _capture.keep during capture
    memset_calls: list[tuple[int, int, int, int, Any]] = []
    kept: list[Any] = []
    monkeypatch.setattr(
        native_mod,
        "memset",
        lambda ptr, val, elem_sz, count, *, stream=None: memset_calls.append((ptr, val, elem_sz, count, stream)),
    )
    monkeypatch.setattr(_capture, "keep", lambda *objs: kept.extend(objs))

    buf = _FakeCudaTensor((512,), "uint8", 0x123000)
    mx_mod._zero_fresh_scale_buf(buf, 0)
    assert len(memset_calls) == 1
    assert memset_calls[0] == (0x123000, 0, 1, 512, 0)
    assert type(memset_calls[0][4]) is int and memset_calls[0][4] == 0

    monkeypatch.setattr(_capture, "depth", 1)
    mx_mod._zero_fresh_scale_buf(buf, 0)
    assert buf in kept
    monkeypatch.setattr(_capture, "depth", 0)

    # 2. Non-BlockScaledTensor out raises TypeError BEFORE checking len(x.shape) == 2
    x1d = _FakeCudaTensor((64,), "bfloat16", 0x100000)
    with pytest.raises(TypeError, match="BlockScaledTensor"):
        mx_mod.quantize_mx8_row(x1d, MX8, out="not_a_bst", target="sm_120a")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="BlockScaledTensor"):
        mx_mod.quantize_mx8_col(x1d, MX8, out=123, target="sm_120a")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="BlockScaledTensor"):
        mx_mod.quantize_mx8_dual(x1d, MX8, out_row="bad", target="sm_120a")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="BlockScaledTensor"):
        mx_mod.quantize_mx8_dual(x1d, MX8, out_col=object(), target="sm_120a")  # type: ignore[arg-type]

    # 3. _compile_mx_program_adapter fails closed when art.stack_bytes is None or bool or > 0
    for bad_sb in (None, False, True, 16):
        fake_art = type("FakeArt", (), {"stack_bytes": bad_sb, "lint": {"lint": "pass", "pdl_lint": "pass"}})()
        monkeypatch.setattr(mx_mod, "compile_program_aot", lambda prog, target, cache_dir=None, _a=fake_art: _a)
        with pytest.raises(RuntimeError, match="stack spill"):
            mx_mod._compile_mx_program_adapter(
                mx_mod.__name__,
                "build_mx8_program",
                factory_kwargs={
                    "mode": "row",
                    "in_dtype": "bfloat16",
                    "code_dt": "float8_e4m3fn",
                    "layout": "cutlass_128x4",
                    "pdl": True,
                },
                target="sm_120a",
                name="test_bad_sb",
                allow_spill=False,
            )


def test_adversarial_v1_nvfp4_workspace_and_scale_hardening_cpu() -> None:
    """Regression: strict NVFP4 workspace (1-D / dict), non-adjacent/ro/overlapping scales, and dual mismatch guards."""
    x = _FakeCudaTensor((128, 128), "bfloat16", 0x100000)
    q = _FakeCudaTensor((128, 64), "uint8", 0x200000)
    sf = _FakeCudaTensor((nvfp4_scale_buffer_bytes(128, 128),), "uint8", 0x300000)
    ts = _FakeCudaTensor((1,), "float32", 0x400000)
    inv = _FakeCudaTensor((1,), "float32", 0x400004)
    bst_ok = BlockScaledTensor(
        codes=q, scales=sf, format=NVFP4_RNE, logical_shape=(128, 128), block_axis=-1, tensor_scale=ts, inv_tensor_scale=inv
    )

    # 1. Bad dict workspaces fail BEFORE kernel fetch / allocation
    with pytest.raises(TypeError, match="float32"):
        quantize_blockscaled(
            x, NVFP4_RNE, out=bst_ok, workspace={"part_buf": _FakeCudaTensor((4,), "uint8", 0x500000)}, target="sm_120a"
        )
    with pytest.raises(TypeError, match="float32"):
        quantize_blockscaled(
            x, NVFP4_RNE, out=bst_ok, workspace={"s_buf": _FakeCudaTensor((4,), "uint8", 0x500000)}, target="sm_120a"
        )
    with pytest.raises(ValueError, match="256"):
        quantize_blockscaled(
            x, NVFP4_RNE, out=bst_ok, workspace={"part_buf": _FakeCudaTensor((128,), "float32", 0x500000)}, target="sm_120a"
        )
    with pytest.raises(ValueError, match="match out.tensor_scale"):
        quantize_blockscaled(
            x,
            NVFP4_RNE,
            out=bst_ok,
            workspace={
                "part_buf": _FakeCudaTensor((256,), "float32", 0x500000),
                "s_buf": _FakeCudaTensor((2,), "float32", 0x600000),
            },
            target="sm_120a",
        )

    # 2. 2-D tensor workspace (2, 129) AND 2-D dict workspace['s_buf'] (1, 2) / (2, 2) rejected!
    with pytest.raises(ValueError, match="1-D"):
        quantize_blockscaled(x, NVFP4_RNE, workspace=_FakeCudaTensor((2, 129), "float32", 0x500000), target="sm_120a")
    for bad_sbuf_shape in ((1, 2), (2, 2)):
        with pytest.raises(ValueError, match="1-D"):
            quantize_blockscaled(
                x,
                NVFP4_RNE,
                workspace={
                    "part_buf": _FakeCudaTensor((256,), "float32", 0x500000),
                    "s_buf": _FakeCudaTensor(bad_sbuf_shape, "float32", 0x600000),
                },
                target="sm_120a",
            )
    with pytest.raises(TypeError, match="CUDA tensor"):
        quantize_blockscaled(x, NVFP4_RNE, workspace=12345, target="sm_120a")

    # 3. Missing, non-adjacent, unaligned, read-only, overlapping, or wrong-format-rule scales fail loud!
    bst_missing_sc = BlockScaledTensor(codes=q, scales=sf, format=NVFP4_RNE, logical_shape=(128, 128), block_axis=-1)
    with pytest.raises(ValueError, match="tensor_scale"):
        quantize_blockscaled(x, NVFP4_RNE, out=bst_missing_sc, target="sm_120a")

    bst_nonadj = BlockScaledTensor(
        codes=q,
        scales=sf,
        format=NVFP4_RNE,
        logical_shape=(128, 128),
        block_axis=-1,
        tensor_scale=_FakeCudaTensor((1,), "float32", 0x400000),
        inv_tensor_scale=_FakeCudaTensor((1,), "float32", 0x400008),  # +8 != +4!
    )
    with pytest.raises(ValueError, match="immediately follow"):
        quantize_blockscaled(x, NVFP4_RNE, out=bst_nonadj, target="sm_120a")

    inv_ro = _FakeCudaTensor((1,), "float32", 0x400004)
    inv_ro._ro = True
    bst_ro = BlockScaledTensor(
        codes=q, scales=sf, format=NVFP4_RNE, logical_shape=(128, 128), block_axis=-1, tensor_scale=ts, inv_tensor_scale=inv_ro
    )
    with pytest.raises(RuntimeError, match="read-only"):
        quantize_blockscaled(x, NVFP4_RNE, out=bst_ro, target="sm_120a")

    # inv_tensor_scale overlaps x (at 0x100004) -> must raise ValueError!
    bst_ov = BlockScaledTensor(
        codes=q,
        scales=sf,
        format=NVFP4_RNE,
        logical_shape=(128, 128),
        block_axis=-1,
        tensor_scale=_FakeCudaTensor((1,), "float32", 0x100000),
        inv_tensor_scale=_FakeCudaTensor((1,), "float32", 0x100004),
    )
    with pytest.raises(ValueError, match="overlap"):
        quantize_blockscaled(x, NVFP4_RNE, out=bst_ov, target="sm_120a")

    # out.format.rule == "nv" rejected when quantize_blockscaled runs nv_rne!
    bst_bad_rule = BlockScaledTensor(
        codes=q, scales=sf, format=NVFP4, logical_shape=(128, 128), block_axis=-1, tensor_scale=ts, inv_tensor_scale=inv
    )
    with pytest.raises(ValueError, match="format"):
        quantize_blockscaled(x, NVFP4, QuantPolicy(scale_rule="nv_rne"), out=bst_bad_rule, target="sm_120a")

    # 4. dual=True mismatched scale pairs between out_row and out_col fail loud!
    qc = _FakeCudaTensor((128, 64), "uint8", 0x600000)
    sfc = _FakeCudaTensor((nvfp4_scale_buffer_bytes(128, 128),), "uint8", 0x700000)
    bst_col_mismatch = BlockScaledTensor(
        codes=qc,
        scales=sfc,
        format=NVFP4_RNE,
        logical_shape=(128, 128),
        block_axis=-2,
        tensor_scale=_FakeCudaTensor((1,), "float32", 0x800000),
        inv_tensor_scale=_FakeCudaTensor((1,), "float32", 0x800004),
    )
    with pytest.raises(ValueError, match="share the same"):
        quantize_blockscaled(
            x,
            NVFP4_RNE,
            QuantPolicy(quant_block_shape=(16, 16)),
            dual=True,
            out=(bst_ok, bst_col_mismatch),
            target="sm_120a",
        )


def test_adversarial_v1_s5_unified_stream_and_keeps_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: Scenario S5 unified stream across alloc/Stage-1/Stage-2, blockwise_fp8 checks, quant keep_tensors, and _nvfp4 lint."""
    import contextlib
    from types import SimpleNamespace

    import sleek._native as native_mod
    import sleek.autograd._kernels._nvfp4 as nvfp4_facade
    import sleek.blockwise_fp8 as bf8_mod
    import sleek.quant as q_mod
    import sleek.quant._blockscaled as bs_mod
    import sleek.quant._blockscaled._mx_dispatch as mx_mod
    import sleek.splitk as sk_mod

    TORCH_STREAM_H = 0xCAFE

    class _FakeTorchStream:
        def __init__(self, h: int, device: Any = None) -> None:
            self.cuda_stream = int(h)
            self.device = device

    fake_torch_mod = SimpleNamespace(
        Tensor=type("_FakeTorchTensorBase", (), {}),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            current_stream=lambda dev=None: _FakeTorchStream(TORCH_STREAM_H, dev),
            ExternalStream=lambda h, device=None: _FakeTorchStream(h, device),
            default_stream=lambda dev=None: _FakeTorchStream(0, dev),
            stream=lambda s: contextlib.nullcontext(),
        ),
    )

    class _FakeTorchTensor(_FakeCudaTensor):
        def __init__(self, shape, dtype="float32", ptr=0x900000):
            super().__init__(shape, dtype, ptr)
            self.recorded_streams: list[int] = []

        def record_stream(self, s: Any) -> None:
            self.recorded_streams.append(int(s.cuda_stream))

    _FakeTorchTensor.__module__ = "torch"

    class _FakeSleekTensor(_FakeCudaTensor):
        pass

    _FakeSleekTensor.__module__ = "sleek._tensor"

    monkeypatch.setitem(sys.modules, "torch", fake_torch_mod)
    monkeypatch.setattr(native_mod, "current_stream_handle", lambda: 0)

    # 1. launch_nvfp4_amax: Sleek x/part_buf + foreign torch s_buf -> Stage-1 and Stage-2 share 0xCAFE!
    amax_streams: list[int | None] = []

    class _RecRunner:
        def call(self, *args, stream=None, ref=None, keep_tensors=()):
            amax_streams.append(None if stream is None else int(stream.cuda_stream))

    bs_mod.launch_nvfp4_amax(
        _FakeSleekTensor((16, 64), "bfloat16", 0x100000),
        _FakeSleekTensor((256,), "float32", 0x200000),
        _FakeTorchTensor((2,), "float32", 0x300000),
        rows=16,
        cols=64,
        nk_part=_RecRunner(),
        nk_fin=_RecRunner(),
    )
    assert amax_streams == [TORCH_STREAM_H, TORCH_STREAM_H]

    # 2. quantize_fp8_1x128: Sleek x + foreign torch out_scale (out_fp8=None) -> alloc stream == launch stream == 0xCAFE!
    fp8_streams: list[tuple[str, int | None]] = []

    @contextlib.contextmanager
    def _rec_alloc_stream(ref_t: Any, eff_st: Any):
        fp8_streams.append(("alloc", None if eff_st is None else int(eff_st.cuda_stream)))
        yield None

    class _Fp8Runner:
        def call(self, *args, stream=None, ref=None, keep_tensors=()):
            fp8_streams.append(("launch", None if stream is None else int(stream.cuda_stream)))

    monkeypatch.setattr(bs_mod, "_allocation_stream", _rec_alloc_stream)
    monkeypatch.setattr(bs_mod, "get_fp8_1x128_runner", lambda *a, **kw: _Fp8Runner())
    bs_mod.quantize_fp8_1x128(
        _FakeSleekTensor((4, 128), "bfloat16", 0x100000),
        out_fp8=None,
        out_scale=_FakeTorchTensor((4, 1), "float32", 0x300000),
        target="sm_120a",
        _alloc_fn=lambda ref, sh, dtype="float8_e4m3fn": _FakeSleekTensor(sh, dtype, 0x200000),
    )
    assert fp8_streams == [("alloc", TORCH_STREAM_H), ("launch", TORCH_STREAM_H)]

    # 3. quantize_mx8_row: Sleek x + padded foreign torch out -> memset stream == launch stream == 0xCAFE!
    mx_events: list[tuple[str, int]] = []
    monkeypatch.setattr(
        native_mod,
        "memset",
        lambda ptr, val, es, cnt, *, stream=None: mx_events.append(("memset", int(stream))),
    )

    class _MxRunner:
        def launch(self, st_h, *args, keep_tensors=()):
            mx_events.append(("launch", int(st_h)))

    monkeypatch.setattr(mx_mod, "get_mx8_launcher", lambda *a, **kw: _MxRunner())
    out_mx_t = BlockScaledTensor(
        codes=_FakeTorchTensor((144, 96), "float8_e4m3fn", 0x200000),
        scales=_FakeTorchTensor((mx_mod.cutlass_128x4_scale_bytes(144, 3),), "uint8", 0x300000),
        format=MX8,
        logical_shape=(144, 96),
        block_axis=-1,
    )
    mx_mod.quantize_mx8_row(_FakeSleekTensor((144, 96), "bfloat16", 0x100000), MX8, out=out_mx_t, target="sm_120a")
    assert mx_events == [("memset", TORCH_STREAM_H), ("launch", TORCH_STREAM_H)]

    # 4. splitk_reduce_scaled: Sleek partials + foreign torch s_a -> alloc stream == launch stream == 0xCAFE!
    sk_events: list[tuple[str, int | None]] = []

    @contextlib.contextmanager
    def _rec_sk_alloc(ref_t: Any, eff_st: Any):
        sk_events.append(("alloc", None if eff_st is None else int(eff_st.cuda_stream)))
        yield None

    class _SkRunner:
        def call(self, *args, stream=None, ref=None, keep_tensors=()):
            sk_events.append(("launch", None if stream is None else int(stream.cuda_stream)))

    monkeypatch.setattr(sk_mod, "_allocation_stream", _rec_sk_alloc)
    monkeypatch.setattr(sk_mod, "alloc_like", lambda ref, sh, dtype="float32": _FakeSleekTensor(sh, dtype, 0x400000))
    monkeypatch.setattr(sk_mod, "get_splitk_reduce_scaled_kernel", lambda *a, **kw: _SkRunner())
    sk_mod.splitk_reduce_scaled(
        _FakeSleekTensor((2, 16, 16), "float32", 0x100000),
        _FakeTorchTensor((1,), "float32", 0x200000),
        _FakeSleekTensor((1,), "float32", 0x300000),
        target="sm_120a",
    )
    assert sk_events == [("alloc", TORCH_STREAM_H), ("launch", TORCH_STREAM_H)]

    # 5. fp8_blockwise_gemm: alloc inside _allocation_stream == launch stream; overlap/ro guards; (dev_idx, smem) key
    bf8_events: list[tuple[str, int | None]] = []

    @contextlib.contextmanager
    def _rec_bf8_alloc(ref_t: Any, eff_st: Any):
        bf8_events.append(("alloc", None if eff_st is None else int(eff_st.cuda_stream)))
        yield None

    class _Bf8Runner:
        def call(self, *args, stream=None, ref=None, keep_tensors=()):
            bf8_events.append(("launch", None if stream is None else int(stream.cuda_stream)))

    monkeypatch.setattr(bf8_mod, "_allocation_stream", _rec_bf8_alloc)
    monkeypatch.setattr(bf8_mod, "alloc_like", lambda ref, sh, dtype="bfloat16": _FakeSleekTensor(sh, dtype, 0x500000))
    monkeypatch.setattr(bf8_mod, "_get_gemm_runner", lambda *a, **kw: _Bf8Runner())
    a_f8 = _FakeSleekTensor((16, 128), "float8_e4m3fn", 0x100000)
    sa_f8 = _FakeTorchTensor((16, 1), "float32", 0x200000)
    b_f8 = _FakeSleekTensor((128, 128), "float8_e4m3fn", 0x300000)
    sb_f8 = _FakeSleekTensor((1, 1), "float32", 0x400000)
    bf8_mod.fp8_blockwise_gemm(a_f8, sa_f8, b_f8, sb_f8, backend="warp_mma", target="sm_120a")
    assert bf8_events == [("alloc", TORCH_STREAM_H), ("launch", TORCH_STREAM_H)]

    # Overlap & read-only out rejected in fp8_blockwise_gemm
    with pytest.raises(ValueError, match="overlap"):
        bf8_mod.fp8_blockwise_gemm(
            a_f8, sa_f8, b_f8, sb_f8, out=_FakeSleekTensor((16, 128), "bfloat16", 0x100000), backend="warp_mma", target="sm_120a"
        )
    out_ro = _FakeSleekTensor((16, 128), "bfloat16", 0x600000)
    out_ro._ro = True
    with pytest.raises(RuntimeError, match="read-only"):
        bf8_mod.fp8_blockwise_gemm(a_f8, sa_f8, b_f8, sb_f8, out=out_ro, backend="warp_mma", target="sm_120a")

    # _MAX_2CTA_CLUSTERS_CACHE keyed by (dev_idx, smem_bytes)
    monkeypatch.setattr(bf8_mod, "_MAX_2CTA_CLUSTERS_CACHE", {})
    monkeypatch.setattr(native_mod, "max_active_clusters", lambda *a: 12)
    assert bf8_mod._max_2cta_clusters(65536, dev_idx=0) == 12
    assert (0, 65536) in bf8_mod._MAX_2CTA_CLUSTERS_CACHE
    assert bf8_mod._max_2cta_clusters(65536, dev_idx=1) == 12
    assert (1, 65536) in bf8_mod._MAX_2CTA_CLUSTERS_CACHE

    # 6. sleek.quant runner.launch calls pass keep_tensors containing BOTH inputs and out!
    q_keeps: list[tuple[Any, ...]] = []

    class _QuantRunnerRec:
        def launch(self, st_h, *args, keep_tensors=()):
            q_keeps.append(tuple(keep_tensors))

    monkeypatch.setattr(q_mod, "_get_mxfp8_dequant_runner", lambda *a, **kw: _QuantRunnerRec())
    monkeypatch.setattr(q_mod, "_get_multi_linear_gemv_runner", lambda *a, **kw: _QuantRunnerRec())
    w_mxfp8 = _FakeTorchTensor((16, 32), "float8_e4m3fn", 0x100000)
    ws_mxfp8 = _FakeTorchTensor((16, 1), "uint8", 0x200000)
    out_deq = _FakeTorchTensor((16, 32), "bfloat16", 0x300000)
    q_mod.mxfp8_dequant_bf16(w_mxfp8, ws_mxfp8, out=out_deq, target="sm_120a", stream=0x1234)
    assert len(q_keeps) == 1 and w_mxfp8 in q_keeps[0] and ws_mxfp8 in q_keeps[0] and out_deq in q_keeps[0]

    x_ml = _FakeTorchTensor((1, 64), "bfloat16", 0x400000)
    desc_ml = _FakeTorchTensor((8,), "uint64", 0x500000)
    q_mod.multi_linear_gemv(x_ml, desc_ml, 1, 1, target="sm_120a", stream=0x1234)
    assert len(q_keeps) == 2 and x_ml in q_keeps[1] and desc_ml in q_keeps[1]

    # 7. _nvfp4._compile_factory_cubin forwards lint=bool(lint) into compile_ptx_to_cubin fallback
    lint_seen: list[bool] = []
    fake_art = SimpleNamespace(so_path=Path("/nonexistent.so"), regs=None, stack_bytes=None, insn_counts=None)
    monkeypatch.setattr(nvfp4_facade, "_compile_factory_artifact", lambda *a, **kw: fake_art)
    monkeypatch.setattr(nvfp4_facade, "dsl_ptx_for", lambda art: ".entry dummy_k() { ret; }")
    monkeypatch.setattr("sleek_ptx.sass_stats.extract_device_elfs", lambda p: [])
    monkeypatch.setattr(
        nvfp4_facade,
        "compile_ptx_to_cubin",
        lambda ptx, tgt, *, allow_spill=False, lint=False, extra_flags=(): (
            lint_seen.append(lint) or b"CUBIN",
            {"regs": 32, "stack_bytes": 0},
        ),
    )
    nvfp4_facade.compile_nvfp4_amax_part_cubin.cache_clear()
    nvfp4_facade.compile_nvfp4_amax_part_cubin("sm_120a", lint=False)
    nvfp4_facade.compile_nvfp4_amax_part_cubin.cache_clear()
    nvfp4_facade.compile_nvfp4_amax_part_cubin("sm_120a", lint=True)
    nvfp4_facade.compile_nvfp4_amax_part_cubin.cache_clear()
    assert lint_seen == [False, True]


def test_adversarial_v2_real_launcher_record_stream_and_s5_workspace_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression (v2): real CuteAotLauncher calls record_stream on quant GEMM/W4A16 & S5 routes foreign workspace."""
    import contextlib
    import ctypes
    from types import SimpleNamespace

    import sleek._native as native_mod
    import sleek.quant as q_mod
    import sleek.quant._common as qc_mod
    import sleek.quant._gemm as qg_mod

    TORCH_STREAM_H = 0xBEEF
    EXPLICIT_H = 0x4321

    class _FakeTorchStream:
        def __init__(self, h: int, device: Any = None) -> None:
            self.cuda_stream = int(h)
            self.device = device

    fake_torch_mod = SimpleNamespace(
        Tensor=type("_FakeTorchTensorBase2", (), {}),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            current_stream=lambda dev=None: _FakeTorchStream(TORCH_STREAM_H, dev),
            ExternalStream=lambda h, device=None: _FakeTorchStream(h, device),
            default_stream=lambda dev=None: _FakeTorchStream(0, dev),
            stream=lambda s: contextlib.nullcontext(),
        ),
    )

    class _FakeTorchTensor(_FakeCudaTensor):
        def __init__(self, shape, dtype="float32", ptr=0x900000):
            super().__init__(shape, dtype, ptr)
            self.recorded_streams: list[int] = []

        def record_stream(self, s: Any) -> None:
            self.recorded_streams.append(int(s.cuda_stream))

    _FakeTorchTensor.__module__ = "torch"

    class _FakeSleekTensor(_FakeCudaTensor):
        pass

    _FakeSleekTensor.__module__ = "sleek._tensor"

    monkeypatch.setitem(sys.modules, "torch", fake_torch_mod)
    monkeypatch.setattr(native_mod, "current_stream_handle", lambda: 0)

    def _make_real_launcher(name: str, param_types: list[str], stream_log: list[int]) -> _aot.CuteAotLauncher:
        def _fake_entry(args_ptr: int, n_args: int) -> None:
            st_slot_ptr = ctypes.c_void_p.from_address(args_ptr + (n_args - 2) * ctypes.sizeof(ctypes.c_void_p)).value
            assert st_slot_ptr is not None
            st_val = ctypes.c_void_p.from_address(st_slot_ptr).value or 0
            stream_log.append(int(st_val))

        cobj = SimpleNamespace(
            library=ctypes.c_void_p(0),
            structs={},
            params=[f"{ty} a{i}" for i, ty in enumerate(param_types)] + ["CUstream stream"],
            entry=_fake_entry,
        )
        art = SimpleNamespace(name=name, target="sm_120a")
        return _aot.CuteAotLauncher(art, cobj)

    gemm_params = [
        "uint64_t", "uint64_t", "uint64_t", "uint64_t", "float", "uint64_t", "uint64_t", "uint64_t",
        "int32_t", "int32_t", "int32_t", "int32_t", "int32_t", "int32_t", "int32_t",
    ]
    red_params = [
        "uint64_t", "uint64_t", "float", "uint64_t", "uint64_t", "uint64_t",
        "int32_t", "int32_t", "int32_t", "int32_t",
    ]
    w4_params = [
        "uint64_t", "uint64_t", "uint64_t", "uint64_t", "int32_t", "int32_t", "int32_t", "int32_t", "int32_t",
    ]

    launched_streams: list[int] = []
    monkeypatch.setattr(
        qg_mod,
        "_get_quant_gemm_runner",
        lambda *a, **kw: _make_real_launcher("fake_qgemm", gemm_params, launched_streams),
    )
    monkeypatch.setattr(
        qg_mod,
        "_get_quant_splitk_reduce_runner",
        lambda *a, **kw: _make_real_launcher("fake_qred", red_params, launched_streams),
    )
    monkeypatch.setattr(
        qc_mod,
        "_get_w4a16_runner",
        lambda *a, **kw: _make_real_launcher("fake_w4", w4_params, launched_streams),
    )

    # 1. nvfp4_modelopt_linear(M=16, split_k=1) with torch tensors -> real CuteAotLauncher records EXPLICIT_H on all!
    x_nv = _FakeTorchTensor((16, 64), "bfloat16", 0x100000)
    w_nv = _FakeTorchTensor((64, 32), "uint8", 0x200000)
    sc_nv = _FakeTorchTensor((64, 4), "float8_e4m3fn", 0x300000)
    s2_nv = _FakeTorchTensor((1,), "float32", 0x400000)
    out_nv = _FakeTorchTensor((16, 64), "bfloat16", 0x500000)
    q_mod.nvfp4_modelopt_linear(x_nv, w_nv, sc_nv, s2_nv, out=out_nv, split_k=1, target="sm_120a", stream=EXPLICIT_H)
    assert launched_streams[-1] == EXPLICIT_H
    for t in (x_nv, w_nv, sc_nv, s2_nv, out_nv):
        assert EXPLICIT_H in t.recorded_streams

    # 2. mxfp8_linear_infer(M=16, split_k=2) with Sleek x/w/sc/out=None + foreign torch workspace -> S5 routes ALL to TORCH_STREAM_H!
    alloc_streams: list[int | None] = []

    @contextlib.contextmanager
    def _rec_q_alloc(ref_t: Any, eff_st: Any):
        alloc_streams.append(None if eff_st is None else int(eff_st.cuda_stream))
        yield None

    monkeypatch.setattr(q_mod, "_allocation_stream", _rec_q_alloc)
    monkeypatch.setattr(q_mod, "alloc_like", lambda ref, sh, dtype="bfloat16": _FakeSleekTensor(sh, dtype, 0x600000))
    x_mx = _FakeSleekTensor((16, 128), "bfloat16", 0x100000)
    w_mx = _FakeSleekTensor((64, 128), "float8_e4m3fn", 0x200000)
    sc_mx = _FakeSleekTensor((64, 4), "uint8", 0x300000)
    ws_t = _FakeTorchTensor((2 * 16 * 64,), "float32", 0x700000)
    launched_streams.clear()
    q_mod.mxfp8_linear_infer(x_mx, w_mx, sc_mx, workspace=ws_t, split_k=2, target="sm_120a")
    assert alloc_streams == [TORCH_STREAM_H]
    assert launched_streams == [TORCH_STREAM_H, TORCH_STREAM_H]
    assert ws_t.recorded_streams == [TORCH_STREAM_H, TORCH_STREAM_H]

    # 3. w4a16_linear with torch tensors -> real CuteAotLauncher records EXPLICIT_H on all 4 tensors!
    x_w4 = _FakeTorchTensor((4, 64), "bfloat16", 0x100000)
    w_w4 = _FakeTorchTensor((32, 32), "uint8", 0x200000)
    sc_w4 = _FakeTorchTensor((32, 2), "bfloat16", 0x300000)
    out_w4 = _FakeTorchTensor((4, 32), "bfloat16", 0x400000)
    launched_streams.clear()
    q_mod.w4a16_linear(x_w4, w_w4, sc_w4, group_size=32, fmt="nvfp4", out=out_w4, target="sm_120a", stream=EXPLICIT_H)
    assert launched_streams == [EXPLICIT_H]
    for t in (x_w4, w_w4, sc_w4, out_w4):
        assert EXPLICIT_H in t.recorded_streams


# ---------------------------------------------------------------------------
# 5. NVFP4_RNE + norm_const (9 Cases, sm_100f CPU Compile & example_args Smoke)
#    & MX8_E5M2 GEMM Epilogue + compact_pairs SMEM Budget
# ---------------------------------------------------------------------------


def _prog_nvfp4_rne_id(target: str = "sm_120a", *, name: str = "bs_nvfp4_rne_id"):
    M, N, K = dims(M=256, N=256, K=128)

    @kernel(name=name, target=target)
    def p(a: BF16[M, K], b: BF16[N, K], inv_s: F32.device_scalar):
        return {"q": NVFP4_RNE(a @ b.T, norm_const=inv_s)}

    return p


def _prog_nvfp4_rne_fused(target: str = "sm_120a", *, name: str = "bs_nvfp4_rne_fused"):
    M, N, K = dims(M=256, N=256, K=128)

    @kernel(name=name, target=target)
    def p(a: BF16[M, K], b: BF16[N, K], inv_s: F32.device_scalar, alpha: F32.scalar):
        return {"q": NVFP4_RNE((a @ b.T) * alpha, norm_const=inv_s)}

    return p


def _prog_nvfp4_rne_probe(target: str = "sm_120a"):
    M, N, K = dims(M=128, N=128, K=64)

    @kernel(name="bs_nvfp4_rne_probe", target=target)
    def p(a: BF16[M, K], b: BF16[N, K], x_in: F32[M, N], sgn: F32[N], inv_s: F32.device_scalar):
        return {"q": NVFP4_RNE(((a @ b.T) + x_in) * sgn, norm_const=inv_s)}

    return p


def _prog_mx8_e5m2_probe(target: str = "sm_120a"):
    M, N, K = dims(M=128, N=128, K=64)

    @kernel(name="bs_mx8_e5m2_probe", target=target)
    def p(a: BF16[M, K], b: BF16[N, K], x_in: F32[M, N], sgn: F32[N]):
        return {"q": MX8_E5M2(((a @ b.T) + x_in) * sgn)}

    return p


def _prog_mx8_e5m2_cp(target: str = "sm_120a"):
    M, N2, K = dims(M=256, N2=256, K=128)

    @kernel(name=f"bs_mx8_e5m2_cp_{target}", target=target)
    def p(a: MX8[M, K], b: MX8[N2, K], r: F32[M]):
        g0, u0 = ex.pairs(a @ b.T)
        g = g0 * r
        u = u0 * r
        o = round_to((g / (1.0 + ex.exp(-g))) * u, dt.bf16)
        return {"o": BF16.compact_pairs(o), "q": MX8_E5M2.compact_pairs(o)}

    return p


def test_nvfp4_rne_9_cases_oracle_and_mx8_e5m2_compact_pairs_smem_cpu() -> None:
    """Verify all 9 NVFP4_RNE + norm_const edge cases in oracle & MX8_E5M2 compact_pairs SMEM budget."""
    fmt = F.FORMATS["nvfp4_rne"]

    # 1. Normal RNE (differs from ceil)
    v_norm = np.zeros((1, 16), dtype=np.float32)
    v_norm[0, 0] = np.float32(6.0 * 1.05)
    v_norm[0, 1] = np.float32(-3.0)
    c1, s1 = fmt.quantise(v_norm, axis=1, norm_const=1.0)
    assert int(s1[0, 0]) == 0x38 and int(c1[0, 0]) == 0x7 and int(c1[0, 1]) == 0xD

    # 2. Finite tiny subnormal (< 0.00586) -> 0x00 NOT 0x7F
    v_tiny = np.full((1, 16), np.float32(0.004), dtype=np.float32)
    c2, s2 = fmt.quantise(v_tiny, axis=1, norm_const=1.0)
    assert int(s2[0, 0]) == 0x00 and np.all(c2 == 0)

    # 3. Zero block -> 0x00
    v_zero = np.zeros((1, 16), dtype=np.float32)
    c3, s3 = fmt.quantise(v_zero, axis=1, norm_const=1.0)
    assert int(s3[0, 0]) == 0x00 and np.all(c3 == 0)

    # 4. +Inf block with finite nc > 0 -> 0x7E satfinite
    v_inf = np.zeros((1, 16), dtype=np.float32)
    v_inf[0, 0] = np.float32(np.inf)
    v_inf[0, 1] = np.float32(-np.inf)
    c4, s4 = fmt.quantise(v_inf, axis=1, norm_const=2.0)
    assert int(s4[0, 0]) == 0x7E and int(c4[0, 0]) == 0x7 and int(c4[0, 1]) == 0xF

    # 5. +Inf block with nc = 0 -> 0x7F
    c5, s5 = fmt.quantise(v_inf, axis=1, norm_const=0.0)
    assert int(s5[0, 0]) == 0x7F and np.all(c5 == 0)

    # 6. NaN block -> 0x7F
    v_nan = np.ones((1, 16), dtype=np.float32)
    v_nan[0, 4] = np.float32(np.nan)
    c6, s6 = fmt.quantise(v_nan, axis=1, norm_const=1.0)
    assert int(s6[0, 0]) == 0x7F and np.all(c6 == 0)

    # 7. nc < 0 on zero & non-zero -> 0x7F
    for v_blk in (v_zero, v_norm):
        c7, s7 = fmt.quantise(v_blk, axis=1, norm_const=-1.0)
        assert int(s7[0, 0]) == 0x7F and np.all(c7 == 0)

    # 8. nc = +Inf -> 0x7F
    for v_blk in (v_zero, v_norm):
        c8, s8 = fmt.quantise(v_blk, axis=1, norm_const=np.inf)
        assert int(s8[0, 0]) == 0x7F and np.all(c8 == 0)

    # 9. nc / s_dec overflow -> 0x7F
    v_ovf = np.full((1, 16), np.float32(1e-38), dtype=np.float32)
    c9, s9 = fmt.quantise(v_ovf, axis=1, norm_const=1e38)
    assert int(s9[0, 0]) == 0x7F and np.all(c9 == 0)

    # MX8_E5M2 compact_pairs SMEM budget check: fast_shuffle=True (2 KiB SMEM on sm_120a) + valid plan on sm_100f
    from sleek.dsl._core.emit.sm12x.gemm import emit as _emit_sm12x, lower as _lower_sm12x

    prog_cp_120 = _prog_mx8_e5m2_cp("sm_120a")
    plan_cp_120 = make_plan(prog_cp_120)
    _, _, _, _, _, _, sinks_cp = _lower_sm12x(prog_cp_120, plan_cp_120)
    pq = next(s for s in sinks_cp if type(s).__name__ == "PairQuantL")
    assert pq.fast_shuffle is True
    assert pq.fmt.is_e5m2 is True
    assert pq.fmt.max_kw == ", nan=False"
    mod_cp_120 = _emit_sm12x(prog_cp_120, plan_cp_120)
    assert "0x7F7FFFFF" in mod_cp_120 and "nan=False" in mod_cp_120 and "Float8E5M2" in mod_cp_120

    prog_cp_100 = _prog_mx8_e5m2_cp("sm_100f")
    mod_cp_100 = artefacts(prog_cp_100, check_lock=False).module
    assert "0x7F7FFFFF" in mod_cp_100 and "nan=False" in mod_cp_100 and "Float8E5M2" in mod_cp_100


@pytest.mark.compile
def test_nvfp4_rne_norm_const_sm100f_cpu_compile_and_zero_spills() -> None:
    """Compile identity & fused-scalar NVFP4_RNE + norm_const GEMMs on sm_100f with 0 B spills & clean lint."""
    for prog in (
        _prog_nvfp4_rne_id("sm_100f", name="bs_nvfp4_rne_id_sm100f"),
        _prog_nvfp4_rne_fused("sm_100f", name="bs_nvfp4_rne_fs_sm100f"),
    ):
        art = _aot.compile_program_aot(prog, target="sm_100f")
        _assert_zero_spills(art, f"{prog.name}:sm_100f")
        assert isinstance(art.lint, dict) and art.lint.get("lint") == "pass", art.lint
        assert art.lint.get("pdl_lint") != "fail", art.lint


@pytest.mark.compile
def test_nvfp4_rne_example_args_frontend_next_torch_smoke(tmp_path: Path) -> None:
    """Verify emitted example_args() with F32.device_scalar compiles under cute.compile[FrontendNext]."""
    pytest.importorskip("torch")
    import cuda.bindings.driver as cuda_driver
    import cutlass.cute as cute

    for prog in (
        _prog_nvfp4_rne_id("sm_120a", name="bs_ex_id_nc"),
        _prog_nvfp4_rne_fused("sm_120a", name="bs_ex_fs_nc"),
    ):
        emitted = artefacts(prog, check_lock=False)
        mod_path = tmp_path / f"{prog.name}.py"
        mod_path.write_text(emitted.module, encoding="utf-8")
        spec = importlib.util.spec_from_file_location(prog.name, str(mod_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        host_fn = mod.make_kernel()
        args = mod.example_args(256, 256, 128)
        mac = mod.MAX_ACTIVE_CLUSTERS
        compiled = cute.compile[cute.FrontendNext](host_fn, *args, mac, cuda_driver.CUstream(0))
        assert compiled is not None


# ---------------------------------------------------------------------------
# 6. 5-Target 0 B Spills + pdl_lint + fence_lint Audit (MX8 + NVFP4 + FP8 + Split-K)
# ---------------------------------------------------------------------------


@pytest.mark.compile
@pytest.mark.parametrize("target", FIVE_TARGETS)
def test_five_target_zero_spills_pdl_and_fence_lint(target: str) -> None:
    """Audit 0 B spills, pdl_lint != fail, and fence_lint != fail across all 5 Blackwell+ targets."""
    # 1. Representative MX8 DSL Programs (row c128x4, row flat_2d, col, dual, E5M2)
    for mode, in_dt, fmt in (
        ("row", "bfloat16", MX8),
        ("row", "bfloat16", MXFP8_FLAT),
        ("row", "bfloat16", MX8_E5M2),
        ("col", "bfloat16", MX8),
        ("dual", "bfloat16", MX8),
    ):
        prog = build_mx8_program(mode, in_dt, fmt, pdl=True)
        art = _aot.compile_program_aot(prog, target=target)
        _assert_zero_spills(art, f"mx8:{mode}:{fmt.name}:{target}")
        _assert_clean_lint(art, f"mx8:{mode}:{fmt.name}:{target}")

    # 2. Layer-2 FP8 blockwise quantizers (from sleek.quant._blockscaled._fp8_block_cute)
    for sp in list_fp8_block_quant_aot_specs(target):
        kw = dict(sp)
        art = _aot.compile_cute_factory_aot(kw.pop("mod_name"), kw.pop("qualname"), **kw)
        _assert_zero_spills(art, f"fp8:{art.name}:{target}")
        _assert_clean_lint(art, f"fp8:{art.name}:{target}")

    # 3. Layer-3 scaled Split-K reducer + Layer-2 NVFP4 core quantizer/amax specs
    for sp in list_splitk_reduce_scaled_aot_specs(target, dt_outs=("float32", "bfloat16")):
        kw = dict(sp)
        art = _aot.compile_cute_factory_aot(kw.pop("mod_name"), kw.pop("qualname"), **kw)
        _assert_zero_spills(art, f"splitk_red:{art.name}:{target}")
        _assert_clean_lint(art, f"splitk_red:{art.name}:{target}")

    nv_specs = [
        sp
        for sp in list_nvfp4_quant_aot_specs(target, in_dtypes=("bfloat16",))
        if sp["qualname"]
        in (
            "make_nvfp4_amax_part",
            "make_nvfp4_amax_finalize",
            "make_nvfp4_quant_row_1x16",
            "make_nvfp4_quant_col_1x16",
            "make_nvfp4_quant_weight_2d_16x16",
        )
        and sp["factory_kwargs"].get("rht_mode", "none") == "none"
        and not sp["factory_kwargs"].get("use_rht", False)
        and not sp["factory_kwargs"].get("use_sr", False)
    ]
    assert len(nv_specs) >= 5
    for sp in nv_specs:
        kw = dict(sp)
        art = _aot.compile_cute_factory_aot(kw.pop("mod_name"), kw.pop("qualname"), **kw)
        _assert_zero_spills(art, f"nvfp4:{art.name}:{target}")
        _assert_clean_lint(art, f"nvfp4:{art.name}:{target}")


# ---------------------------------------------------------------------------
# 7. Live GPU Tests: quantize_blockscaled, CUDAGraph 0-Alloc & Epilogues
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_gpu_quantize_blockscaled_mxfp8_row_col_dual_and_flat_k32() -> None:
    """Verify quantize_blockscaled across MX8, MX8_E5M2, and MXFP8_FLAT (incl. K=32 2-D (1,0) numel!)."""
    rng = np.random.default_rng(5051)

    # 1. MXFP8_FLAT at K=32 -> 2-D q_sf shape (M, 1) with 1-byte row stride packed as (1, 0) numel()!
    x32_np = _bf16_round_np((rng.standard_normal((137, 32)) * 2.5).astype(np.float32))
    x32_g = _to_cuda_bf16(x32_np)
    bst_flat32 = quantize_blockscaled(x32_g, MXFP8_FLAT)
    sleek.cuda.synchronize()
    assert bst_flat32.codes.shape == (137, 32)
    assert bst_flat32.scales.shape == (137, 1)
    assert bst_flat32.is_k_major is True
    assert bst_flat32.padded_scale_shape == (137, 1)
    want_c, want_s = F.FORMATS["mxfp8"].quantise(x32_np, axis=1)
    assert np.array_equal(bst_flat32.codes.view(sleek.uint8).cpu().numpy(), want_c)
    assert np.array_equal(bst_flat32.scales.cpu().numpy(), want_s)

    # 2. MX8 & MX8_E5M2 row, col, and dual bit-exact vs _oracle/formats.py
    M, K = 160, 128
    x_np = _bf16_round_np((rng.standard_normal((M, K)) * 3.0).astype(np.float32))
    x_g = _to_cuda_bf16(x_np)

    for fmt, oracle_key in ((MX8, "mxfp8"), (MX8_E5M2, "mxfp8_e5m2")):
        want_rc, want_rs = F.FORMATS[oracle_key].quantise(x_np, axis=1)
        want_cc, want_cs = F.FORMATS[oracle_key].quantise(x_np, axis=0)

        bst_r = quantize_blockscaled(x_g, fmt, axis=-1)
        bst_c = quantize_blockscaled(x_g, fmt, axis=-2)
        bst_dr, bst_dc = quantize_blockscaled(x_g, fmt, dual=True)
        sleek.cuda.synchronize()

        assert bst_r.is_k_major is True and bst_c.is_k_major is False
        assert bst_r.scales.shape == (fmt.scale_bytes((M, K), is_k_major=True),)
        assert bst_c.scales.shape == (fmt.scale_bytes((M, K), is_k_major=False),)

        got_rc = bst_r.codes.view(sleek.uint8).cpu().numpy()
        got_rs = _unswizzle_cutlass_128x4_u8(bst_r.scales.cpu().numpy(), M, K // 32)
        assert np.array_equal(got_rc, want_rc)
        assert np.array_equal(got_rs, want_rs)

        got_cc = bst_c.codes.view(sleek.uint8).cpu().numpy()
        got_cs = _unswizzle_cutlass_128x4_u8(bst_c.scales.cpu().numpy(), K, M // 32)
        assert np.array_equal(got_cc, want_cc)
        assert np.array_equal(got_cs, want_cs)

        # Dual matches single row + single col bit-identically
        assert np.array_equal(bst_dr.codes.view(sleek.uint8).cpu().numpy(), want_rc)
        assert np.array_equal(_unswizzle_cutlass_128x4_u8(bst_dr.scales.cpu().numpy(), M, K // 32), want_rs)
        assert np.array_equal(bst_dc.codes.view(sleek.uint8).cpu().numpy(), want_cc)
        assert np.array_equal(_unswizzle_cutlass_128x4_u8(bst_dc.scales.cpu().numpy(), K, M // 32), want_cs)


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_gpu_quantize_blockscaled_nvfp4_and_fp8_blockwise() -> None:
    """Verify quantize_blockscaled for NVFP4 (QuantPolicy() & scale_rule='nv_ceil'), NVFP4_RNE, and FP8_BLOCK_*."""
    from sleek.autograd._nvfp4_ops import (
        e2m1_decode_np,
        e2m1_unpack_u8_np,
        nvfp4_quant_dequant_2d_np,
        nvfp4_quant_dequant_col_np,
        nvfp4_quant_dequant_row_np,
        ue4m3_decode_np,
        unswizzle_nvfp4_scales_np,
    )

    rng = np.random.default_rng(5052)
    M, K = 128, 128
    x_np = _bf16_round_np((rng.standard_normal((M, K)) * 1.5).astype(np.float32))
    x_g = _to_cuda_bf16(x_np)

    # 1. NVFP4_RNE & NVFP4+scale_rule="nv_rne" (format.rule truthfully normalized to "nv_rne"); nv_ceil fails loud
    with pytest.raises(NotImplementedError, match="nv_rne"):
        quantize_blockscaled(x_g, NVFP4)
    with pytest.raises(NotImplementedError, match="nv_rne"):
        quantize_blockscaled(x_g, NVFP4_RNE, QuantPolicy(scale_rule="nv_ceil"))

    ref_row = nvfp4_quant_dequant_row_np(x_np)
    for fmt, pol in (
        (NVFP4_RNE, None),
        (NVFP4_RNE, QuantPolicy(scale_rule="nv_rne")),
        (NVFP4, QuantPolicy(scale_rule="nv_rne")),
    ):
        bst = quantize_blockscaled(x_g, fmt, pol)
        sleek.cuda.synchronize()
        assert bst.format.rule == "nv_rne"
        assert bst.codes.shape == (M, K // 2)
        assert bst.scales.shape == (nvfp4_scale_buffer_bytes(M, K),)
        assert bst.tensor_scale is not None and bst.inv_tensor_scale is not None
        codes_u8 = e2m1_unpack_u8_np(bst.codes.view(sleek.uint8).cpu().numpy())
        sf_u8 = unswizzle_nvfp4_scales_np(bst.scales.cpu().numpy(), M, K)
        s_t = float(bst.tensor_scale.cpu().numpy().reshape(-1)[0])
        deq = e2m1_decode_np(codes_u8).reshape(M, K // 16, 16) * ue4m3_decode_np(sf_u8)[:, :, None] * s_t
        np.testing.assert_allclose(deq.reshape(M, K), ref_row, rtol=1e-5, atol=1e-5)

    # 2. NVFP4_RNE col (axis=-2) with H16-RHT & 2D weight (16, 16) dual=True
    bst_col = quantize_blockscaled(x_g, NVFP4_RNE, QuantPolicy(transform="h16_rht"), axis=-2)
    bst_w2r, bst_w2c = quantize_blockscaled(x_g, NVFP4_RNE, QuantPolicy(quant_block_shape=(16, 16)), dual=True)
    sleek.cuda.synchronize()
    assert bst_col.codes.shape == (K, M // 2) and bst_col.is_k_major is False
    ref_col = nvfp4_quant_dequant_col_np(x_np, use_rht=True)
    c_col = e2m1_unpack_u8_np(bst_col.codes.view(sleek.uint8).cpu().numpy())
    sf_col = unswizzle_nvfp4_scales_np(bst_col.scales.cpu().numpy(), K, M)
    st_col = float(bst_col.tensor_scale.cpu().numpy().reshape(-1)[0])
    deq_col = (e2m1_decode_np(c_col).reshape(K, M // 16, 16) * ue4m3_decode_np(sf_col)[:, :, None] * st_col).reshape(
        K, M
    )
    np.testing.assert_allclose(deq_col, ref_col, rtol=1e-5, atol=1e-5)

    ref_w2 = nvfp4_quant_dequant_2d_np(x_np)
    c_wr = e2m1_unpack_u8_np(bst_w2r.codes.view(sleek.uint8).cpu().numpy())
    sf_wr = unswizzle_nvfp4_scales_np(bst_w2r.scales.cpu().numpy(), M, K)
    st_w = float(bst_w2r.tensor_scale.cpu().numpy().reshape(-1)[0])
    deq_wr = (e2m1_decode_np(c_wr).reshape(M, K // 16, 16) * ue4m3_decode_np(sf_wr)[:, :, None] * st_w).reshape(M, K)
    np.testing.assert_allclose(deq_wr, ref_w2, rtol=1e-5, atol=1e-5)

    c_wc = e2m1_unpack_u8_np(bst_w2c.codes.view(sleek.uint8).cpu().numpy())
    sf_wc = unswizzle_nvfp4_scales_np(bst_w2c.scales.cpu().numpy(), K, M)
    deq_wc = (e2m1_decode_np(c_wc).reshape(K, M // 16, 16) * ue4m3_decode_np(sf_wc)[:, :, None] * st_w).reshape(K, M)
    np.testing.assert_array_equal(deq_wc, deq_wr.T)  # Bit-exact W == W^T!

    # 3. FP8_BLOCK_1X128 & FP8_BLOCK_128X128 (2-D & 3-D MoE) bit-exact parity vs sleek.blockwise_fp8
    bst_1x128 = quantize_blockscaled(x_g, FP8_BLOCK_1X128)
    q_ref1, s_ref1 = quantize_fp8_1x128(x_g)
    sleek.cuda.synchronize()
    assert np.array_equal(bst_1x128.codes.view(sleek.uint8).cpu().numpy(), q_ref1.view(sleek.uint8).cpu().numpy())
    assert np.array_equal(bst_1x128.scales.cpu().numpy(), s_ref1.cpu().numpy())

    w3_np = _bf16_round_np((rng.standard_normal((3, 128, 256)) * 1.2).astype(np.float32))
    w3_g = _to_cuda_bf16(w3_np)
    bst_128 = quantize_blockscaled(w3_g, FP8_BLOCK_128X128)
    q_ref2, s_ref2 = quantize_fp8_128x128(w3_g)
    sleek.cuda.synchronize()
    assert bst_128.logical_shape == (3, 128, 256)
    assert bst_128.scales.shape == (3, 1, 2)
    assert np.array_equal(bst_128.codes.view(sleek.uint8).cpu().numpy(), q_ref2.view(sleek.uint8).cpu().numpy())
    assert np.array_equal(bst_128.scales.cpu().numpy(), s_ref2.cpu().numpy())
    # Sanity check dequant accuracy
    q_f32 = fp8_e4m3fn_u8_to_f32(bst_1x128.codes.view(sleek.uint8).cpu().numpy())
    deq_fp8 = q_f32 * np.repeat(bst_1x128.scales.cpu().numpy(), 128, axis=1)
    np.testing.assert_allclose(deq_fp8, x_np, rtol=0.08, atol=0.15)


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_gpu_cudagraph_zero_alloc_blockscaled_and_splitk_reduce_scaled() -> None:
    """Verify 0-alloc CUDAGraph capture & replay across MX8, FP8_BLOCK, NVFP4, and splitk_reduce_scaled."""
    rng = np.random.default_rng(5053)
    M, K = 128, 128
    x1 = _to_cuda_bf16((rng.standard_normal((M, K)) * 2.0).astype(np.float32))
    x2 = _to_cuda_bf16((rng.standard_normal((M, K)) * 3.5).astype(np.float32))
    x_buf = x1.clone()

    # Warm up and pre-allocate outputs + NVFP4 workspace outside capture
    out_mx = quantize_blockscaled(x_buf, MX8)
    out_fp8 = quantize_blockscaled(x_buf, FP8_BLOCK_1X128)
    ws_nv = sleek.empty((256,), dtype=sleek.float32, device="cuda")
    out_nv = quantize_blockscaled(x_buf, NVFP4_RNE, workspace=ws_nv)

    partials_np = rng.standard_normal((4, 32, 64)).astype(np.float32)
    partials_g = sleek.from_numpy(partials_np).to("cuda")
    sa_g = sleek.from_numpy(np.array([0.75], dtype=np.float32)).to("cuda")
    sb_g = sleek.from_numpy(np.array([1.25], dtype=np.float32)).to("cuda")
    out_sk = splitk_reduce_scaled(partials_g, sa_g, sb_g, out_dtype="float32")
    sleek.cuda.synchronize()

    # Verify splitk_reduce_scaled numerical exactness
    want_sk = partials_np.sum(axis=0) * (0.75 * 1.25)
    np.testing.assert_allclose(out_sk.cpu().numpy(), want_sk, rtol=1e-5, atol=1e-5)

    # Capture all 4 ops into one CUDA Graph with ZERO allocations
    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g):
        quantize_blockscaled(x_buf, MX8, out=out_mx)
        quantize_blockscaled(x_buf, FP8_BLOCK_1X128, out=out_fp8)
        quantize_blockscaled(x_buf, NVFP4_RNE, out=out_nv, workspace=ws_nv)
        splitk_reduce_scaled(partials_g, sa_g, sb_g, out=out_sk)

    # Mutate input buffer in place and replay graph; compare bit-identically with eager!
    x_buf.copy_(x2)
    g.replay()
    sleek.cuda.synchronize()

    ref_mx = quantize_blockscaled(x2, MX8)
    ref_fp8 = quantize_blockscaled(x2, FP8_BLOCK_1X128)
    ref_nv = quantize_blockscaled(x2, NVFP4_RNE)
    sleek.cuda.synchronize()

    assert np.array_equal(out_mx.codes.view(sleek.uint8).cpu().numpy(), ref_mx.codes.view(sleek.uint8).cpu().numpy())
    assert np.array_equal(out_mx.scales.cpu().numpy(), ref_mx.scales.cpu().numpy())
    assert np.array_equal(out_fp8.codes.view(sleek.uint8).cpu().numpy(), ref_fp8.codes.view(sleek.uint8).cpu().numpy())
    assert np.array_equal(out_fp8.scales.cpu().numpy(), ref_fp8.scales.cpu().numpy())
    assert np.array_equal(out_nv.codes.view(sleek.uint8).cpu().numpy(), ref_nv.codes.view(sleek.uint8).cpu().numpy())
    assert np.array_equal(out_nv.scales.cpu().numpy(), ref_nv.scales.cpu().numpy())
    assert np.array_equal(out_nv.tensor_scale.cpu().numpy(), ref_nv.tensor_scale.cpu().numpy())
    assert np.array_equal(out_nv.inv_tensor_scale.cpu().numpy(), ref_nv.inv_tensor_scale.cpu().numpy())

    # Padded (144, 96) MXFP8 CUDAGraph with pre-allocated out.scales poisoned with 0xFF -> padding zeroed, bit-identical!
    Mp, Kp = 144, 96
    xp1 = _to_cuda_bf16((rng.standard_normal((Mp, Kp)) * 2.0).astype(np.float32))
    xp2 = _to_cuda_bf16((rng.standard_normal((Mp, Kp)) * 3.0).astype(np.float32))
    xp_buf = xp1.clone()
    pad_sf_bytes = MX8.scale_bytes((Mp, Kp), is_k_major=True)
    out_pad = BlockScaledTensor(
        codes=sleek.empty((Mp, Kp), dtype=sleek.float8_e4m3fn, device="cuda"),
        scales=sleek.from_numpy(np.full((pad_sf_bytes,), 0xFF, dtype=np.uint8)).to("cuda"),
        format=MX8,
        logical_shape=(Mp, Kp),
        block_axis=-1,
    )
    # Warm up and capture padded MX8 into CUDAGraph
    quantize_blockscaled(xp_buf, MX8, out=out_pad)
    sleek.cuda.synchronize()
    gp = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(gp):
        quantize_blockscaled(xp_buf, MX8, out=out_pad)

    # Re-poison out_pad.scales with 0xFF before replay to prove the captured graph zeroes tail padding!
    out_pad.scales.copy_(sleek.from_numpy(np.full((pad_sf_bytes,), 0xFF, dtype=np.uint8)).to("cuda"))
    xp_buf.copy_(xp2)
    gp.replay()
    sleek.cuda.synchronize()

    ref_pad = quantize_blockscaled(xp2, MX8)
    sleek.cuda.synchronize()
    assert np.array_equal(out_pad.codes.view(sleek.uint8).cpu().numpy(), ref_pad.codes.view(sleek.uint8).cpu().numpy())
    assert np.array_equal(out_pad.scales.cpu().numpy(), ref_pad.scales.cpu().numpy())


def _build_dsl_prog_subproc(prog_expr: str, out_dir: Path) -> None:
    from sleek.dsl._device.compile import compile_subprocess_env

    env = compile_subprocess_env("sm_120a")
    repo_root = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = repo_root + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    script = (
        "import os\n"
        "from sleek.dsl._device.compile import build\n"
        "import tests.test_blockscaled as m\n"
        f"prog = {prog_expr}\n"
        f"out_dir = {str(out_dir)!r}\n"
        "os.makedirs(out_dir, exist_ok=True)\n"
        "build(prog, out_dir, check_lock=False)\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env)
    assert proc.returncode == 0, f"build failed ({prog_expr}):\n{proc.stderr[-1500:]}"


def _load_dsl_compiled(out_dir: Path, name: str):
    import cutlass.cute as cute

    entry = json.loads((out_dir / f"{name}.meta.json").read_text(encoding="utf-8"))
    fn = getattr(cute.runtime.load_module(str(out_dir / entry["obj"])), entry["prefix"])
    return entry, fn


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_gpu_nvfp4_rne_all_9_cases_and_mx8_e5m2_gemm_epilogue() -> None:
    """Verify all 9 NVFP4_RNE + norm_const cases and MX8_E5M2 specials bit-exact on live GPU."""
    from sleek.dsl._device.launch import launch_args
    from sleek.dsl._device.tensors import extents
    from sleek.dsl._verify import _cuda as C
    from sleek.dsl._verify.operands import read_outputs
    from sleek.dsl._verify.tensors import Tensors

    stream = C.current_stream_cu()
    M, N, K = 128, 128, 64
    rng = np.random.default_rng(5054)

    with tempfile.TemporaryDirectory(prefix="bs_epi_gpu_") as td:
        out_dir = Path(td)

        # 1. NVFP4_RNE + norm_const all 9 edge cases on live GPU
        prog_nv = _prog_nvfp4_rne_probe("sm_120a")
        _build_dsl_prog_subproc("m._prog_nvfp4_rne_probe('sm_120a')", out_dir)
        entry_nv, fn_nv = _load_dsl_compiled(out_dir, prog_nv.name)

        a_np = np.zeros((M, K), dtype=np.float32)
        b_np = np.zeros((N, K), dtype=np.float32)
        x_np = rng.uniform(-8.0, 8.0, size=(M, N)).astype(np.float32)
        sgn_np = np.ones((N,), dtype=np.float32)
        sgn_np[1] = np.float32(-1.0)
        x_np[0, :16] = np.float32(0.0)
        x_np[0, 0] = np.float32(6.0 * 1.05)  # RNE -> 0x38 (not ceil 0x39)
        x_np[1, :16] = np.float32(0.004)     # tiny subnormal < 0.00586 -> 0x00
        x_np[2, :16] = np.float32(0.0)       # all-zero block
        x_np[3, :16] = np.float32(10.0)
        x_np[3, 0] = np.float32(np.inf)      # +Inf -> 0x7E (or 0x7F when nc=0)
        x_np[4, :16] = np.float32(2.0)
        x_np[4, 3] = np.float32(np.nan)      # NaN -> 0x7F
        x_np[5, :16] = np.float32(1e-38)     # nc / s_dec overflow when nc=1e38

        y_ref = (x_np * sgn_np[None, :]).astype(np.float32)
        ext_nv = extents(prog_nv, M, N, K)
        dev_base = {
            "a": C.from_np(a_np, "bfloat16").unsqueeze(-1),
            "b": C.from_np(b_np, "bfloat16").unsqueeze(-1),
            "x_in": C.from_np(x_np, "float32").unsqueeze(-1),
            "sgn": C.from_np(sgn_np, "float32").unsqueeze(-1),
        }
        for nc_val in (1.0, 2.0, 0.0, -1.0, np.inf, 1e38):
            dev = dict(dev_base)
            dev["inv_s"] = C.from_np(np.array([nc_val], dtype=np.float32), "float32")
            ts = Tensors(prog_nv, ext_nv, dev, fill=0xA5)
            ts.refill()
            fn_nv(*ts.args(), *launch_args(entry_nv), stream=stream)
            C.synchronize()
            got = read_outputs(prog_nv, ts)["q"]
            wc, ws = F.FORMATS["nvfp4_rne"].quantise(y_ref, axis=1, norm_const=nc_val)
            assert np.array_equal(got["scales"], ws), nc_val
            assert np.array_equal(got["codes"], wc), nc_val

        # 2. MX8_E5M2 GEMM epilogue (+Inf, -Inf, NaN, +0.0, -0.0) bit-exact vs _oracle/formats.py
        prog_e5 = _prog_mx8_e5m2_probe("sm_120a")
        _build_dsl_prog_subproc("m._prog_mx8_e5m2_probe('sm_120a')", out_dir)
        entry_e5, fn_e5 = _load_dsl_compiled(out_dir, prog_e5.name)

        xe = rng.standard_normal((M, N)).astype(np.float32) * 50.0
        xe[0, :32] = np.float32(1.0)
        xe[0, 0] = np.float32(np.inf)
        xe[0, 1] = np.float32(np.inf)  # * sgn(-1) = -Inf
        xe[0, 2] = np.float32(np.nan)
        xe[0, 3] = np.float32(0.0)
        xe[1, :32] = np.float32(0.0)
        ye_ref = (xe * sgn_np[None, :]).astype(np.float32)
        ext_e5 = extents(prog_e5, M, N, K)
        dev_e5 = {
            "a": dev_base["a"],
            "b": dev_base["b"],
            "x_in": C.from_np(xe, "float32").unsqueeze(-1),
            "sgn": dev_base["sgn"],
        }
        ts_e5 = Tensors(prog_e5, ext_e5, dev_e5, fill=0xA5)
        ts_e5.refill()
        fn_e5(*ts_e5.args(), *launch_args(entry_e5), stream=stream)
        C.synchronize()
        got_e5 = read_outputs(prog_e5, ts_e5)["q"]
        wce, wse = F.FORMATS["mxfp8_e5m2"].quantise(ye_ref, axis=1)
        assert np.array_equal(got_e5["scales"], wse)
        assert np.array_equal(got_e5["codes"], wce)
        assert int(got_e5["scales"][0, 0]) == 255
        assert int(got_e5["codes"][0, 0]) == 0x7B  # +Inf -> +57344
        assert int(got_e5["codes"][0, 1]) == 0xFB  # -Inf -> -57344
        assert int(got_e5["codes"][0, 2]) == 0x7F  # NaN -> 0x7F
        assert int(got_e5["codes"][0, 3]) == 0x00  # +0.0 -> 0x00
        assert int(got_e5["scales"][1, 0]) == 0    # all-zero block


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_gpu_quantize_blockscaled_torch_interop() -> None:
    """Verify zero-copy CUDA torch.Tensor interop & unpack_scale_factors on GPU quantize_blockscaled outputs."""
    torch = pytest.importorskip("torch")
    from cutlass.utils.gemm.tensor_utils import unpack_scale_factors

    if not torch.cuda.is_available():
        pytest.skip("torch CUDA unavailable")

    torch.manual_seed(5055)
    M, K = 144, 128
    x_t = torch.randn((M, K), dtype=torch.bfloat16, device="cuda") * 2.0

    bst_mx = quantize_blockscaled(x_t, MX8)
    bst_flat = quantize_blockscaled(x_t[:, :32].contiguous(), MXFP8_FLAT)
    bst_nv = quantize_blockscaled(x_t, NVFP4, QuantPolicy(scale_rule="nv_rne"))
    bst_fp8 = quantize_blockscaled(x_t, FP8_BLOCK_1X128)
    torch.cuda.synchronize()

    assert isinstance(bst_mx.codes, torch.Tensor) and bst_mx.codes.is_cuda
    assert isinstance(bst_flat.scales, torch.Tensor) and tuple(bst_flat.scales.shape) == (M, 1)
    assert bst_nv.format.rule == "nv_rne"
    assert isinstance(bst_nv.codes, torch.Tensor) and isinstance(bst_nv.tensor_scale, torch.Tensor)
    assert isinstance(bst_fp8.codes, torch.Tensor) and tuple(bst_fp8.scales.shape) == (M, K // 128)

    # Unpack GPU MX8 scales with CuTe 4.9.0 unpack_scale_factors and compare to oracle!
    pad_m, pad_g = bst_mx.padded_scale_shape
    sf_unpacked = unpack_scale_factors(
        bst_mx.scales.to(torch.float32).view(1, pad_m, pad_g), 32, M, K, 1
    )[:, ::32, 0].to(torch.uint8).cpu().numpy()
    _, want_s = F.FORMATS["mxfp8"].quantise(x_t.float().cpu().numpy(), axis=1)
    assert np.array_equal(sf_unpacked, want_s)
