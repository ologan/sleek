# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Regression tests for ``[M, 1]`` row-broadcast auxiliary inputs across Sleek DSL families."""

import os
import sys

import numpy as np
import pytest

import sleek
from sleek.dsl import BF16, F32, I32, MX8, EmitError, dims, dt, ex, f32, kernel, make_plan, round_to
from sleek.dsl._core.artefacts import artefacts
from sleek.dsl._core.paths import locks_of


def _gen(prog, target: str = "sm_120a") -> str:
    prog.target = target
    return artefacts(prog, check_lock=False).module


@pytest.mark.compile
def test_broadcast_row_input_map_emits_row0_and_compiles_sm120a():
    """A ``[M, 1]`` integer broadcast mask cast inside conditional ``where`` compiles cleanly on ``sm_120a``."""
    M, D, ONE = dims(M=None, D=256, ONE=1)

    @kernel(target="sm_120a")
    def masked_row_bcast(x: BF16[M, D], flag: I32[M, ONE]):
        w = ex.where(f32(flag) > 0.0, 1.0, 0.0)
        y = f32(x) * w
        return {"y": BF16(y)}

    assert make_plan(masked_row_bcast)["family"] == "map"
    src = _gen(masked_row_bcast, "sm_120a")
    assert "rv_flag = flag[row, 0]" in src
    assert "ld_flag" not in src
    assert "rx_flag" not in src
    assert '"K": 1' in src

    ck = sleek.compile(masked_row_bcast, target="sm_120a")
    assert not isinstance(ck.artifact.stack_bytes, bool) and ck.artifact.stack_bytes == 0


@pytest.mark.compile
def test_broadcast_row_input_map_tail_and_cols():
    """``map.tail`` and ``emit_map_cols`` lower ``[M, 1]`` inputs as ``rv_<name> = <name>[row, 0]``."""
    M, D, ONE = dims(M=None, D=256, ONE=1)

    @kernel(target="sm_120a", pins=[({"map.tail": True}, "tail path coverage")])
    def masked_tail(x: BF16[M, D], flag: I32[M, ONE]):
        w = ex.where(f32(flag) > 0.0, 1.0, 0.0)
        y = f32(x) * w
        return {"y": BF16(y)}

    src_tail = _gen(masked_tail, "sm_120a")
    assert "rv_flag = flag[row, 0]" in src_tail
    assert "ld_flag" not in src_tail
    assert "rx_flag" not in src_tail
    ck_tail = sleek.compile(masked_tail, target="sm_120a")
    assert not isinstance(ck_tail.artifact.stack_bytes, bool) and ck_tail.artifact.stack_bytes == 0

    @kernel(target="sm_120a")
    def masked_col_mx8(x: BF16[M, D], flag: I32[M, ONE]):
        w = ex.where(f32(flag) > 0.0, 1.0, 0.0)
        y = round_to(f32(x) * w, dt.bf16)
        return {"qc": MX8.along(M)(y)}

    src_col = _gen(masked_col_mx8, "sm_120a")
    assert "rv_flag = flag[row, 0]" in src_col
    assert "ld_flag" not in src_col
    assert "rx_flag" not in src_col
    ck_col = sleek.compile(masked_col_mx8, target="sm_120a")
    assert not isinstance(ck_col.artifact.stack_bytes, bool) and ck_col.artifact.stack_bytes == 0


@pytest.mark.compile
def test_broadcast_row_input_rows_cta_rows_cta_reduce_and_dual():
    """All remaining family emitters (``rows``, ``cta_rows``, ``cta_reduce``, ``dual_quantize``) lower ``[M, 1]`` to ``[row, 0]``."""
    M, D, ONE = dims(M=None, D=256, ONE=1)

    @kernel(target="sm_120a")
    def row_masked(x: BF16[M, D], flag: I32[M, ONE]):
        w = ex.where(f32(flag) > 0.0, 1.0, 0.0)
        s = ex.sum(f32(x), axis=-1)
        y = f32(x) * (w / (s + 1.0))
        return {"y": BF16(y)}

    src_row = _gen(row_masked, "sm_120a")
    assert "rv_flag = flag[row, 0]" in src_row
    assert "ld_flag" not in src_row
    ck_row = sleek.compile(row_masked, target="sm_120a")
    assert not isinstance(ck_row.artifact.stack_bytes, bool) and ck_row.artifact.stack_bytes == 0

    @kernel(
        target="sm_120a",
        pins=[({"row.threads": 64, "row.cols": 256, "reduce.vec": 4}, "fixed cta_rows coverage")],
    )
    def cta_rows_fixed(x: BF16[M, D], flag: I32[M, ONE]):
        w = ex.where(f32(flag) > 0.0, 1.0, 0.0)
        s = ex.sum(f32(x), axis=-1)
        return {"o": F32(s * w)}

    src_cr_fix = _gen(cta_rows_fixed, "sm_120a")
    assert "rv_flag = flag[row, 0].to(cutlass.Int32)" in src_cr_fix
    assert "ld_flag" not in src_cr_fix
    ck_cr_fix = sleek.compile(cta_rows_fixed, target="sm_120a")
    assert not isinstance(ck_cr_fix.artifact.stack_bytes, bool) and ck_cr_fix.artifact.stack_bytes == 0

    @kernel(
        target="sm_120a",
        pins=[({"row.threads": 128, "row.cols": None, "reduce.vec": 4}, "dynamic cta_rows coverage")],
    )
    def cta_rows_dyn(x: BF16[M, D], flag: I32[M, ONE]):
        w = ex.where(f32(flag) > 0.0, 1.0, 0.0)
        s = ex.sum(f32(x), axis=-1)
        return {"o": F32(s * w)}

    src_cr_dyn = _gen(cta_rows_dyn, "sm_120a")
    assert "rv_flag = flag[row, 0].to(I32)" in src_cr_dyn
    assert "ld_flag" not in src_cr_dyn
    ck_cr_dyn = sleek.compile(cta_rows_dyn, target="sm_120a")
    assert not isinstance(ck_cr_dyn.artifact.stack_bytes, bool) and ck_cr_dyn.artifact.stack_bytes == 0

    @kernel(
        target="sm_120a",
        pins=[({"row.threads": 128, "row.stream": True, "reduce.vec": 4}, "cta_reduce stream coverage")],
    )
    def cta_stream(x: BF16[M, D], flag: I32[M, ONE]):
        w = ex.where(f32(flag) > 0.0, 1.0, 0.0)
        s = ex.sum(f32(x), axis=-1)
        return {"o": F32(s * w)}

    src_stream = _gen(cta_stream, "sm_120a")
    assert "rv_flag = flag[row, 0]" in src_stream
    assert "ld_flag" not in src_stream
    ck_stream = sleek.compile(cta_stream, target="sm_120a")
    assert not isinstance(ck_stream.artifact.stack_bytes, bool) and ck_stream.artifact.stack_bytes == 0

    @kernel(
        target="sm_120a",
        pins=[({"row.threads": 128, "row.stream": True, "reduce.tile": 16, "reduce.vec": 4}, "cta_tile coverage")],
    )
    def cta_tile(x: F32[M, D], flag: I32[M, ONE]):
        w = ex.where(f32(flag) > 0.0, 1.0, 0.0)
        s = ex.sum(x, axis=-1)
        return {"o": F32(s * w)}

    src_tile = _gen(cta_tile, "sm_120a")
    assert "rv_flag = flag[row, 0]" in src_tile
    assert "ld_flag" not in src_tile
    ck_tile = sleek.compile(cta_tile, target="sm_120a")
    assert not isinstance(ck_tile.artifact.stack_bytes, bool) and ck_tile.artifact.stack_bytes == 0

    @kernel(target="sm_120a")
    def dual_masked(x: BF16[M, D], flag: I32[M, ONE]):
        w = ex.where(f32(flag) > 0.0, 1.0, 0.0)
        y = round_to(f32(x) * w, dt.bf16)
        return {"qr": MX8.along(D)(y), "qc": MX8.along(M)(y)}

    src_dual = _gen(dual_masked, "sm_120a")
    assert "rv_flag = flag[row, 0].to(cutlass.Int32)" in src_dual
    assert "ld_flag" not in src_dual
    ck_dual = sleek.compile(dual_masked, target="sm_120a")
    assert not isinstance(ck_dual.artifact.stack_bytes, bool) and ck_dual.artifact.stack_bytes == 0


@pytest.mark.compile
def test_primary_2d_input_with_col_extent_1_not_treated_as_row_broadcast():
    """A primary ``[M, 1]`` tensor (dims ``('R', 'C')`` with ``C=1``) stays ``rx_<name>``, never ``rv_<name>``."""
    M, ONE = dims(M=None, ONE=1)

    @kernel(target="sm_120a")
    def scale_c1(x: F32[M, ONE]):
        return {"y": F32(x * 2.0)}

    src = _gen(scale_c1, "sm_120a")
    assert "rv_x" not in src
    assert "rx_x" in src
    ck = sleek.compile(scale_c1, target="sm_120a")
    assert not isinstance(ck.artifact.stack_bytes, bool) and ck.artifact.stack_bytes == 0


@pytest.mark.compile
def test_gemm_epilogue_n1_and_multiple_row_broadcast_inputs():
    """``a[M, K] @ b[N, K].T + f32(c[M, N])`` with ``N=1`` keeps ``c`` as ``'in'``, and multiple ``[M, ONE]`` work."""
    M, N, K = dims(M=128, N=1, K=128)

    @kernel(target="sm_120a")
    def gemm_n1(a: BF16[M, K], b: BF16[N, K], c: BF16[M, N]):
        return {"out": BF16((a @ b.T) + f32(c))}

    c_gv = gemm_n1.graph.values["c"]
    assert c_gv.vtype.shape == ("M", "N")

    R, D, ONE = dims(R=None, D=256, ONE=1)

    @kernel(target="sm_120a")
    def multi_bcast(x: BF16[R, D], f1: I32[R, ONE], f2: F32[R, ONE]):
        w = ex.where(f32(f1) > 0.0, f2, 0.0)
        return {"y": BF16(f32(x) * w)}

    src = _gen(multi_bcast, "sm_120a")
    assert "rv_f1 = f1[row, 0]" in src
    assert "rv_f2 = f2[row, 0]" in src
    ck = sleek.compile(multi_bcast, target="sm_120a")
    assert not isinstance(ck.artifact.stack_bytes, bool) and ck.artifact.stack_bytes == 0


@pytest.mark.compile
def test_broadcast_row_input_rejects_trailing_dim_gt_1_and_gather_example_args():
    """Manifest extent rules reject ``flag.shape == (8, 4)``; gather + ``[M, 1]`` keeps ``\"K\": 1`` in ``example_args``."""
    from types import SimpleNamespace

    from sleek._hosted_launch import ExtentError, check_arguments, extent_refusal

    M, D, ONE, V = dims(M=None, D=256, ONE=1, V=64)

    @kernel(target="sm_120a")
    def bcast_extent(x: BF16[M, D], flag: I32[M, ONE]):
        w = ex.where(f32(flag) > 0.0, 1.0, 0.0)
        return {"y": BF16(f32(x) * w)}

    ck = sleek.compile(bcast_extent, target="sm_120a")
    assert extent_refusal(ck.manifest, {"M": 8, "D": 256, "ONE": 1}) is None
    bad_why = extent_refusal(ck.manifest, {"M": 8, "D": 256, "ONE": 4})
    assert bad_why is not None and "ONE" in bad_why

    def _fake_dev(shape, dt_name):
        return SimpleNamespace(
            is_cuda=True,
            is_readonly=False,
            shape=shape,
            dtype=SimpleNamespace(name=dt_name, itemsize=2 if dt_name == "bfloat16" else 4),
            data_ptr=lambda: 0x10000,
            stride=lambda: (shape[1], 1) if len(shape) == 2 else (1,),
            dim=lambda: len(shape),
            numel=lambda: int(np.prod(shape)),
        )

    with pytest.raises(ExtentError, match="ONE"):
        check_arguments(
            ck.manifest,
            {
                "x": _fake_dev((8, 256), "bfloat16"),
                "flag": _fake_dev((8, 4), "int32"),
                "y": _fake_dev((8, 256), "bfloat16"),
            },
        )

    @kernel(target="sm_120a")
    def gather_bcast(x: BF16[M, D], tok: I32[M], table: BF16[V, D].by("tok"), flag: I32[M, ONE]):
        w = ex.where(f32(flag) > 0.0, 1.0, 0.0)
        return {"y": BF16((f32(x) + f32(table)) * w)}

    src_g = _gen(gather_bcast, "sm_120a")
    assert 'ext.update({"K": 1})' in src_g
    assert '"K": rows' not in src_g


def test_unhandled_2d_aux_input_fails_closed():
    """Direct elementwise read of a ``[M, K]`` auxiliary input with ``K > 1`` raises ``EmitError``."""
    M, D, K = dims(M=None, D=256, K=4)

    @kernel(target="sm_120a")
    def bad_aux(x: BF16[M, D], tbl: F32[M, K]):
        return {"y": BF16(f32(x) + tbl)}

    with pytest.raises(EmitError) as ei:
        _gen(bad_aux, "sm_120a")
    assert ei.value.code == "E-FAMILY"
    assert "tbl" in ei.value.message


def test_small_row_table_k_gt_1_remains_intact():
    """``K > 1`` small-row-table reads via ``ex.at(stats, k)`` remain untouched."""
    M, D, K = dims(M=None, D=256, K=4)

    @kernel(target="sm_120a")
    def good_aux(x: BF16[M, D], stats: F32[M, K]):
        a = ex.at(stats, 0)
        b = ex.at(stats, 2)
        return {"y": BF16(f32(x) + (a - b))}

    src = _gen(good_aux, "sm_120a")
    assert "stats[row, 0].to(cutlass.Float32)" in src
    assert "stats[row, 2].to(cutlass.Float32)" in src
    assert "ld_stats" not in src
    assert "rv_stats" not in src


def test_existing_catalog_core_hashes_and_locks_unchanged():
    """Verify every shipped catalog program still matches its committed lock file (zero hash drift)."""
    dsl_tests_dir = os.path.dirname(os.path.abspath(__file__))
    if dsl_tests_dir not in sys.path:
        sys.path.insert(0, dsl_tests_dir)
    import catalog as cat_mod

    checked = 0
    ld = locks_of(cat_mod)
    for nm in cat_mod.names():
        prog = cat_mod.program(nm)
        artefacts(prog, lock_dir=ld, check_lock=True)
        checked += 1
    assert checked > 0


@pytest.mark.gpu
def test_broadcast_row_input_gpu_parity():
    """Verify ``[M, 1]`` integer broadcast mask kernel matches NumPy reference on GPU."""
    M, D, ONE = dims(M=None, D=256, ONE=1)

    @kernel(target="sm_120a")
    def masked_row_bcast_gpu(x: BF16[M, D], flag: I32[M, ONE]):
        w = ex.where(f32(flag) > 0.0, 1.0, 0.0)
        y = f32(x) * w
        return {"y": BF16(y)}

    ck = sleek.compile(masked_row_bcast_gpu, target="sm_120a", preload=True)
    rng = np.random.default_rng(17)
    x_np = rng.standard_normal((8, 256)).astype(np.float32)
    flag_np = np.array([[1], [0], [1], [1], [0], [0], [2], [-1]], dtype=np.int32)
    x_dev = sleek.from_numpy(x_np).to(sleek.bfloat16).to("cuda")
    flag_dev = sleek.from_numpy(flag_np).to("cuda")
    y_dev = sleek.zeros((8, 256), dtype=sleek.bfloat16, device="cuda")

    ck(x=x_dev, flag=flag_dev, y=y_dev)
    sleek.cuda.synchronize()
    got = y_dev.cpu().to(sleek.float32).numpy()
    x_bf16 = x_dev.cpu().to(sleek.float32).numpy()
    want = x_bf16 * (flag_np > 0).astype(np.float32)
    np.testing.assert_array_equal(got, want)
