# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU verification suite for B300 Native Ultra FP4 (SM103 K=96) and first-class sm_100a/sm_103a targets.

NOTE: Do NOT add ``from __future__ import annotations`` — this file contains ``@kernel`` definitions
whose parameter annotations must remain live evaluated ``Spec`` objects.
"""

import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace

import pytest

from sleek import _capture, hosted
from sleek.blockwise_fp8 import BLOCKWISE_FP8_AOT_TARGETS
from sleek.dsl import (
    BF16,
    F32,
    MX8,
    MX8_E5M2,
    NVFP4,
    NVFP4_RNE,
    NVFP4_SM103,
    EmitError,
    arch as A,
    artefacts,
    dims,
    dt,
    ex,
    explain,
    kernel,
    make_plan,
    round_to,
)
from sleek.dsl._core import target_caps
from sleek.dsl._core.base import MMA_OPS, TARGETS, resolve_compile_target
from sleek.dsl._core.ws import build_tcgen05_gemm_spec
from sleek.mla import MLA_AOT_TARGETS
from sleek.models import _dsl_ops as D, attention as ma
from sleek.models._adapter_cute import ADAPTER_AOT_TARGETS
from sleek.models._attn_cute import ATTENTION_AOT_TARGETS
from sleek.models._serving import SERVING_AOT_TARGETS
from sleek.paged_kv import PAGED_KV_AOT_TARGETS
from sleek.quant import QuantPolicy, quantize_blockscaled
from sleek.quant._blockscaled._validation import (
    validate_nvfp4_col_quant,
    validate_nvfp4_layout,
    validate_nvfp4_row_quant,
    validate_nvfp4_weight_2d_quant,
)
from sleek.splitk import SPLITK_AOT_TARGETS
from sleek.tma_reduce import TMA_REDUCE_AOT_TARGETS

# ---------------------------------------------------------------------------
# 1. Target capabilities, MMA_OPS, and sleek.dsl.arch
# ---------------------------------------------------------------------------


def test_sm103_ultra_fp4_target_caps_and_arch_policy():
    sm103_targets = ("sm_103a", "sm_103f", "sm_107a", "sm_107f")
    non_sm103_targets = ("sm_100a", "sm_100f", "sm_110a", "sm_110f", "sm_120a", "sm_121a")

    for t in sm103_targets:
        assert target_caps.form_assembles(t, "tcgen05_mma_sm103_mxf4nvf4_k96_1cta") is True
        assert target_caps.form_assembles(t, "tcgen05_mma_sm103_mxf4nvf4_k96_2cta") is True
        assert TARGETS[t].has("tcgen05_mma_sm103_mxf4nvf4_k96_1cta") is True
        assert TARGETS[t].has("tcgen05_mma_sm103_mxf4nvf4_k96_2cta") is True
        assert A.arch_for_target(t).has_ultra_fp4_k96 is True
        assert A.hardware_budget(t)["has_ultra_fp4_k96"] is True
        assert "FP4-K96" in A.describe_target(t)

    for t in non_sm103_targets:
        assert target_caps.form_assembles(t, "tcgen05_mma_sm103_mxf4nvf4_k96_1cta") is False
        assert target_caps.form_assembles(t, "tcgen05_mma_sm103_mxf4nvf4_k96_2cta") is False
        assert TARGETS[t].has("tcgen05_mma_sm103_mxf4nvf4_k96_1cta") is False
        assert TARGETS[t].has("tcgen05_mma_sm103_mxf4nvf4_k96_2cta") is False
        assert A.arch_for_target(t).has_ultra_fp4_k96 is False
        assert A.hardware_budget(t)["has_ultra_fp4_k96"] is False
        assert "FP4-K96" not in A.describe_target(t)

    mat = A.capability_matrix(include_nextgen=True)
    for t in sm103_targets:
        assert mat[t]["has_ultra_fp4_k96"] is True
    for t in non_sm103_targets:
        assert mat[t]["has_ultra_fp4_k96"] is False

    assert MMA_OPS["tcgen05.SM103MmaMXF4NVF4Op"] == (
        {dt.e2m1},
        dt.f32,
        (128, 128, 96),
        "tcgen05_mma_sm103_mxf4nvf4_k96_1cta",
    )


# ---------------------------------------------------------------------------
# 2. NVFP4_SM103 format & scale math bit-identity vs cutlass_128x4 + quantizer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("K", (96, 192, 256, 384, 768, 1536, 3072, 12288))
def test_nvfp4_sm103_scale_layout_identity_vs_cutlass_128x4(K):
    assert NVFP4_SM103.layout == "sm103_8x4x4"
    assert NVFP4_SM103.elem == dt.e2m1
    assert NVFP4_SM103.scale == dt.e4m3
    assert NVFP4_SM103.block == 16
    assert NVFP4_SM103.rule == "nv"

    for M in (16, 128, 256, 300):
        for k_maj in (True, False):
            assert NVFP4_SM103.padded_scale_shape((M, K), is_k_major=k_maj) == NVFP4.padded_scale_shape(
                (M, K), is_k_major=k_maj
            )
            assert NVFP4_SM103.scale_bytes((M, K), is_k_major=k_maj) == NVFP4.scale_bytes((M, K), is_k_major=k_maj)
            assert NVFP4_SM103.scale_shape((M, K), is_k_major=k_maj) == NVFP4.scale_shape((M, K), is_k_major=k_maj)

    num_groups = (K + 15) // 16
    sample_rows = (0, 1, 7, 8, 15, 31, 32, 63, 64, 95, 127, 128, 135, 255)
    sample_kgs = sorted({0, 1, 2, 3, 4, 5, num_groups // 2, num_groups - 1})
    for m in sample_rows:
        for kg in sample_kgs:
            assert NVFP4_SM103.scale_offset(m, kg, num_groups) == NVFP4.scale_offset(m, kg, num_groups)


def test_nvfp4_sm103_validation_and_quantize_acceptance():
    assert validate_nvfp4_layout("cutlass_128x4") == "cutlass_128x4"
    assert validate_nvfp4_layout("sm103_8x4x4") == "sm103_8x4x4"
    with pytest.raises(NotImplementedError, match="flat_2d"):
        validate_nvfp4_layout("flat_2d")
    with pytest.raises(ValueError, match="sf_layout"):
        validate_nvfp4_layout("bogus_layout")

    class _BareTensor:
        def __init__(self, ptr, shape, *, is_cuda=True):
            self._ptr = ptr
            self.shape = shape
            self.is_cuda = is_cuda

        def data_ptr(self):
            return self._ptr

    bx = _BareTensor(0x100000, (16, 96), is_cuda=True)
    bq = _BareTensor(0x200008, (16, 48), is_cuda=True)
    bsf = _BareTensor(0x300000, (1024,), is_cuda=True)
    bsb = _BareTensor(0x400008, (2,), is_cuda=True)
    assert validate_nvfp4_row_quant(bx, bq, bsf, bsb, m=16, k=96, sf_layout="sm103_8x4x4") == (16, 96, 1, 2)
    assert validate_nvfp4_col_quant(bx, bq, bsf, bsb, m=16, k=96, sf_layout="sm103_8x4x4") == (16, 96, 2, 1)
    assert validate_nvfp4_weight_2d_quant(
        bx, bq, bsf, None, None, bsb, n=16, k=96, emit_row=True, emit_col=False, sf_layout="sm103_8x4x4"
    )[:2] == (16, 96)

    # quantize_blockscaled accepts NVFP4 with sm103_8x4x4 past layout checks (fails only on CPU tensor),
    # while non-NVFP4 (MX8) with sm103_8x4x4 still raises NotImplementedError.
    bx_cpu = _BareTensor(0x100000, (16, 96), is_cuda=False)
    nvfp4_rne_sm103 = replace(NVFP4_RNE, layout="sm103_8x4x4", name="NVFP4_RNE_SM103")
    with pytest.raises(TypeError, match="CUDA"):
        quantize_blockscaled(bx_cpu, nvfp4_rne_sm103)
    with pytest.raises(TypeError, match="CUDA"):
        quantize_blockscaled(bx_cpu, NVFP4_SM103, QuantPolicy(scale_rule="nv_rne"))
    with pytest.raises(NotImplementedError, match="sm103_8x4x4"):
        quantize_blockscaled(bx_cpu, replace(MX8, layout="sm103_8x4x4"))

    # BlockScaled.realisable accepts NVFP4_SM103, still rejects MX8 with sm103_8x4x4
    NVFP4_SM103.realisable(None, "input")
    NVFP4_SM103.realisable(None, "output")
    with pytest.raises(EmitError) as ei:
        replace(MX8, layout="sm103_8x4x4").realisable(None, "input")
    assert ei.value.code == "E-BLOCK"


# ---------------------------------------------------------------------------
# 3. Planner selection, E-ARCH refusal, mma_op pinning, SMEM/TMEM, Tcgen05Spec
# ---------------------------------------------------------------------------


def _make_nvfp4_gemm(name, fmt, target, *, k_typ=None, pins=None):
    M, N, K = dims(M=None, N=None, K=k_typ)

    @kernel(name=name, target=target, pins=pins or [])
    def p(a: fmt[M, K], b: fmt[N, K]):
        return {"c": BF16(a @ b.T)}

    return p


def _make_nvfp4_fused(name, fmt, target, *, pins=None):
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name=name, target=target, pins=pins or [])
    def p(a: fmt[M, K], b: fmt[N, K], bias: BF16[N], r: BF16[M, N]):
        return {"c": BF16(a @ b.T + bias + r)}

    return p


def test_sm103_mma_selection_dynamic_and_static_k_rules():
    # 1. Explicit NVFP4_SM103 selects SM103 K=96 even with dynamic K=None on sm_103a/f & sm_107a/f
    for tgt in ("sm_103a", "sm_103f", "sm_107a", "sm_107f"):
        p = _make_nvfp4_gemm(f"sm103_dyn_{tgt}", NVFP4_SM103, tgt)
        pl = make_plan(p)
        assert pl["mma_op"] == "tcgen05.SM103MmaMXF4NVF4Op"
        assert pl["tile_mnk"] == (256, 256, 768)
        assert pl["tcgen05.cta_group"] == 2
        assert pl["tcgen05.ab_stages"] == 6
        assert pl["tcgen05.sf_stages"] == 3
        assert pl["tcgen05.epi_stages"] == 2
        assert pl["tcgen05.acc_stages"] == 1
        assert pl["tcgen05.sfa_tmem_cols"] == 48
        assert pl["tcgen05.sfb_tmem_cols"] == 96
        assert pl["tcgen05.tmem_cols"] == 512
        k_ext = next(e for e in pl["extents"] if e[0] == "K")
        assert k_ext[2] == 96 and "SM103 Ultra FP4 K=96" in k_ext[3]

    # 2. Dynamic NVFP4 (cutlass_128x4, K=None) stays safe on K=64 MmaMXF4NVF4Op on sm_103a/f
    for tgt in ("sm_103a", "sm_103f"):
        p_dyn = _make_nvfp4_gemm(f"nvfp4_dyn_{tgt}", NVFP4, tgt, k_typ=None)
        pl_dyn = make_plan(p_dyn)
        assert pl_dyn["mma_op"] == "tcgen05.MmaMXF4NVF4Op"
        assert pl_dyn["tcgen05.tile_k"] == 256
        assert "tcgen05.sf_stages" not in dict(pl_dyn.fields)

    # 3. Static K % 96 == 0 with NVFP4 selects SM103 K=96 on sm_103a/f; K=256 stays on K=64
    for k_ok in (96, 192, 768, 3072):
        p_k = _make_nvfp4_gemm(f"nvfp4_k{k_ok}", NVFP4, "sm_103a", k_typ=k_ok)
        assert make_plan(p_k)["mma_op"] == "tcgen05.SM103MmaMXF4NVF4Op"

    p_k256 = _make_nvfp4_gemm("nvfp4_k256", NVFP4, "sm_103a", k_typ=256)
    assert make_plan(p_k256)["mma_op"] == "tcgen05.MmaMXF4NVF4Op"

    # 4. Retargeting via with_target updates mma_op cleanly
    p_re = _make_nvfp4_gemm("nvfp4_retarget", NVFP4_SM103, "sm_100f")
    assert make_plan(p_re)["mma_op"] == "tcgen05.MmaMXF4NVF4Op"
    p_re.target = "sm_103a"
    assert make_plan(p_re)["mma_op"] == "tcgen05.SM103MmaMXF4NVF4Op"
    assert resolve_compile_target(p_re, "sm_103f") == "sm_103a"


def test_sm103_e_arch_refusal_and_mma_op_pinning_without_e_pin():
    # 1. Explicit pin to SM103 op on SM100/SM110/SM120 raises E-ARCH
    for bad_tgt in ("sm_100f", "sm_100a", "sm_110a", "sm_110f", "sm_120a", "sm_121a"):
        p = _make_nvfp4_gemm(
            f"bad_{bad_tgt}",
            NVFP4,
            bad_tgt,
            pins=[({"mma_op": "tcgen05.SM103MmaMXF4NVF4Op"}, "force sm103 on unsupported target")],
        )
        with pytest.raises(EmitError) as ei:
            make_plan(p)
        assert ei.value.code == "E-ARCH", (bad_tgt, ei.value)

    # 2. On sm_103a/f, pinning mma_op between MmaMXF4NVF4Op and SM103MmaMXF4NVF4Op works WITHOUT E-PIN
    p_opt_in = _make_nvfp4_gemm(
        "pin_opt_in",
        NVFP4,
        "sm_103a",
        pins=[({"mma_op": "tcgen05.SM103MmaMXF4NVF4Op"}, "explicit K=96 opt-in")],
    )
    pl_in = make_plan(p_opt_in)
    assert pl_in["mma_op"] == "tcgen05.SM103MmaMXF4NVF4Op"
    assert dict(pl_in.fields)["mma_op"].provenance == "pinned"
    assert pl_in["tcgen05.tile_k"] == 768

    p_opt_out = _make_nvfp4_gemm(
        "pin_opt_out",
        NVFP4_SM103,
        "sm_103a",
        pins=[({"mma_op": "tcgen05.MmaMXF4NVF4Op"}, "explicit K=64 fallback")],
    )
    pl_out = make_plan(p_opt_out)
    assert pl_out["mma_op"] == "tcgen05.MmaMXF4NVF4Op"
    assert dict(pl_out.fields)["mma_op"].provenance == "pinned"
    assert pl_out["tcgen05.tile_k"] == 256

    # 3. Non-NVFP4 programs keep mma_op non-pinnable (E-PIN)
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name="bf16_nonpin", target="sm_103a", pins=[({"mma_op": "tcgen05.MmaF16BF16Op"}, "test")])
    def p_bf16(a: BF16[M, K], b: BF16[N, K]):
        return {"c": BF16(a @ b.T)}

    with pytest.raises(EmitError) as ei:
        make_plan(p_bf16)
    assert ei.value.code == "E-PIN"

    # 4. SMEM budget enforcement: 256x256 ab_stages=6 + sf_stages=4 = 233,472 B > 232,448 B -> E-SMEM
    p_over = _make_nvfp4_gemm(
        "sm103_smem_over",
        NVFP4_SM103,
        "sm_103a",
        pins=[({"tcgen05.sf_stages": 4}, "over-budget sf4 on 256x256 ab6")],
    )
    with pytest.raises(EmitError) as ei:
        make_plan(p_over)
    assert ei.value.code == "E-SMEM"


def test_sm103_all_four_tiles_fused_clc_pdl_specs_and_emission():
    tile_configs = [
        ("256x256", [], (256, 256, 768), 2, 6, 3, 2, 1, 48, 96, True),
        ("256x128", [({"tcgen05.mma_tiler_mn": (256, 128)}, "t")], (256, 128, 768), 2, 6, 4, 4, 2, 48, 48, False),
        ("128x256", [({"tcgen05.cta_group": 1, "tcgen05.mma_tiler_mn": (128, 256)}, "t")], (128, 256, 768), 1, 3, 4, 4, 1, 48, 96, False),
        ("128x128", [({"tcgen05.cta_group": 1, "tcgen05.mma_tiler_mn": (128, 128)}, "t")], (128, 128, 768), 1, 6, 4, 2, 2, 48, 48, False),
    ]
    for lbl, pins, exp_mnk, exp_cg, exp_ab, exp_sf, exp_epi, exp_acc, exp_sfa, exp_sfb, exp_mcast_sfb in tile_configs:
        p = _make_nvfp4_gemm(f"sm103_{lbl}", NVFP4_SM103, "sm_103a", pins=pins)
        pl = make_plan(p)
        assert pl["tile_mnk"] == exp_mnk, lbl
        assert pl["tcgen05.cta_group"] == exp_cg, lbl
        assert pl["tcgen05.ab_stages"] == exp_ab, lbl
        assert pl["tcgen05.sf_stages"] == exp_sf, lbl
        assert pl["tcgen05.epi_stages"] == exp_epi, lbl
        assert pl["tcgen05.acc_stages"] == exp_acc, lbl
        assert pl["tcgen05.sfa_tmem_cols"] == exp_sfa, lbl
        assert pl["tcgen05.sfb_tmem_cols"] == exp_sfb, lbl

        spec = build_tcgen05_gemm_spec(p, pl)
        ver = spec.verify()
        assert ver["ok"] is True, lbl
        assert "sm103" in explain(p).lower() or "SM103MmaMXF4NVF4Op" in explain(p)

        art = artefacts(p)
        src = art.module
        assert "sm103_make_blockscaled_trivial_tiled_mma" in src
        assert "cexp.dot_block_scaled" in src
        assert "CopyBulkTensorTileG2SMulticastOp" in src if exp_mcast_sfb else "CopyBulkTensorTileG2SMulticastOp" not in src
        if exp_ab == 6:
            assert "is_h0 = (ab_cons.index == 0)" in src
            assert "(ks & 1)" not in src
        else:
            assert "sA_h1" not in src

    # Non-plain fused epilogue (bias + res_add) defaults to 2-CTA 256x128 acc_stages=2, non-multicast SFB
    p_fused = _make_nvfp4_fused("sm103_fused", NVFP4_SM103, "sm_103a")
    pl_f = make_plan(p_fused)
    assert pl_f["tile_mnk"] == (256, 128, 768)
    assert pl_f["tcgen05.acc_stages"] == 2
    assert pl_f["tcgen05.ab_stages"] == 6
    assert pl_f["tcgen05.sf_stages"] == 4
    spec_f = build_tcgen05_gemm_spec(p_fused, pl_f)
    assert spec_f.verify()["ok"] is True
    assert spec_f.smem_bytes == 210944
    assert "CopyBulkTensorTileG2SMulticastOp" not in artefacts(p_fused).module

    # CLC + PDL compose cleanly and pass Peled POR BFS verification
    p_clc_pdl = _make_nvfp4_gemm(
        "sm103_clc_pdl",
        NVFP4_SM103,
        "sm_103a",
        pins=[({"tcgen05.tile_schedule": "clc", "pdl": True}, "clc+pdl")],
    )
    pl_cp = make_plan(p_clc_pdl)
    assert build_tcgen05_gemm_spec(p_clc_pdl, pl_cp).verify()["ok"] is True
    src_cp = artefacts(p_clc_pdl).module
    assert "PipelineClcFetchAsync" in src_cp and "use_pdl=True" in src_cp


def test_sm103_illegal_cta_group_mma_tiler_pairs_rejected():
    # All 4 illegal (cta_group, mma_tiler_mn) combinations where mma_m != 128 * cta_group
    # must fail loudly in make_plan() rather than reaching CuTe emission.
    bad_pairs = [
        (2, (128, 128)),
        (2, (128, 256)),
        (1, (256, 128)),
        (1, (256, 256)),
    ]
    for cg, mn in bad_pairs:
        p = _make_nvfp4_gemm(
            f"sm103_bad_cg{cg}_{mn[0]}x{mn[1]}",
            NVFP4_SM103,
            "sm_103a",
            pins=[({"tcgen05.cta_group": cg, "tcgen05.mma_tiler_mn": mn}, "illegal pair")],
        )
        with pytest.raises(EmitError) as ei:
            make_plan(p)
        assert ei.value.code == "E-PIN", (cg, mn, ei.value)
        assert "128 * tcgen05.cta_group" in str(ei.value), (cg, mn, ei.value)

    # Implicit default cta_group=2 with pinned mma_tiler_mn=(128, 128) is also rejected
    p_imp = _make_nvfp4_gemm(
        "sm103_bad_implicit_cg2",
        NVFP4_SM103,
        "sm_103a",
        pins=[({"tcgen05.mma_tiler_mn": (128, 128)}, "mismatched M for default 2CTA")],
    )
    with pytest.raises(EmitError) as ei:
        make_plan(p_imp)
    assert ei.value.code == "E-PIN"

    # Feasible search space only advertises legal tiles matching cta_group
    pl_2cta = make_plan(_make_nvfp4_gemm("sm103_feas_2cta", NVFP4_SM103, "sm_103a"))
    assert set(pl_2cta.feasible_for("tcgen05.mma_tiler_mn")) == {(256, 128), (256, 256)}
    pl_1cta = make_plan(
        _make_nvfp4_gemm("sm103_feas_1cta", NVFP4_SM103, "sm_103a", pins=[({"tcgen05.cta_group": 1}, "1cta")])
    )
    assert set(pl_1cta.feasible_for("tcgen05.mma_tiler_mn")) == {(128, 128), (128, 256)}


def test_sm103_rejects_1cta_cluster_2x1_and_belt_suspenders():
    from sleek.dsl._core.emit.sm10x.gemm import emit_tcgen05_from_spec

    # 1-CTA with cluster_shape_mn=(2, 1) must fail loudly with E-PIN
    p_bad_1cta = _make_nvfp4_gemm(
        "sm103_bad_1cta_cl21",
        NVFP4_SM103,
        "sm_103a",
        pins=[({"tcgen05.cta_group": 1, "tcgen05.cluster_shape_mn": (2, 1)}, "illegal 1cta multicast")],
    )
    with pytest.raises(EmitError) as ei:
        make_plan(p_bad_1cta)
    assert ei.value.code == "E-PIN", ei.value

    # Explicit mma_op opt-in on dynamic NVFP4 with 1-CTA cluster_shape_mn=(2, 1) also raises E-PIN
    p_bad_optin = _make_nvfp4_gemm(
        "sm103_bad_optin_1cta_cl21",
        NVFP4,
        "sm_103a",
        pins=[
            (
                {
                    "mma_op": "tcgen05.SM103MmaMXF4NVF4Op",
                    "tcgen05.cta_group": 1,
                    "tcgen05.cluster_shape_mn": (2, 1),
                },
                "illegal opt-in 1cta multicast",
            )
        ],
    )
    with pytest.raises(EmitError) as ei:
        make_plan(p_bad_optin)
    assert ei.value.code == "E-PIN", ei.value

    # 2-CTA with cluster_shape_mn=(1, 1) is also rejected with E-PIN
    p_bad_2cta = _make_nvfp4_gemm(
        "sm103_bad_2cta_cl11",
        NVFP4_SM103,
        "sm_103a",
        pins=[({"tcgen05.cta_group": 2, "tcgen05.cluster_shape_mn": (1, 1)}, "illegal 2cta 1x1")],
    )
    with pytest.raises(EmitError) as ei:
        make_plan(p_bad_2cta)
    assert ei.value.code == "E-PIN", ei.value

    # Legal 1-CTA (1, 1) and 2-CTA (2, 1) pass cleanly and never advertise illegal cluster shapes
    p_1cta = _make_nvfp4_gemm(
        "sm103_ok_1cta_cl11",
        NVFP4_SM103,
        "sm_103a",
        pins=[({"tcgen05.cta_group": 1, "tcgen05.cluster_shape_mn": (1, 1)}, "legal 1cta")],
    )
    pl_1cta = make_plan(p_1cta)
    assert pl_1cta["tcgen05.cluster_shape_mn"] == (1, 1)
    assert pl_1cta.feasible_for("tcgen05.cluster_shape_mn") == ()
    spec_1cta = build_tcgen05_gemm_spec(p_1cta, pl_1cta)
    assert spec_1cta.verify()["ok"] is True
    assert "CopyBulkTensorTileG2SMulticastOp" not in artefacts(p_1cta, check_lock=False).module

    p_2cta = _make_nvfp4_gemm(
        "sm103_ok_2cta_cl21",
        NVFP4_SM103,
        "sm_103a",
        pins=[({"tcgen05.cta_group": 2, "tcgen05.cluster_shape_mn": (2, 1)}, "legal 2cta")],
    )
    pl_2cta = make_plan(p_2cta)
    assert pl_2cta["tcgen05.cluster_shape_mn"] == (2, 1)
    assert pl_2cta.feasible_for("tcgen05.cluster_shape_mn") == ()
    assert build_tcgen05_gemm_spec(p_2cta, pl_2cta).verify()["ok"] is True
    # 2-CTA 256x256 with mcast_sfb must NOT be blocked
    assert "CopyBulkTensorTileG2SMulticastOp" in artefacts(p_2cta, check_lock=False).module

    # Belt-and-suspenders: emitter and spec builder both reject SM103 multicast with E-SHAPE
    bad_spec = replace(spec_1cta, cluster_shape=(2, 1, 1))
    with pytest.raises(EmitError) as ei:
        emit_tcgen05_from_spec(p_1cta, pl_1cta, bad_spec, _bypass_verify_for_test=True)
    assert ei.value.code == "E-SHAPE", ei.value

    forged_plan = {k: f.value for k, f in pl_1cta.fields}
    forged_plan["tcgen05.cluster_shape_mn"] = (2, 1)
    with pytest.raises(EmitError) as ei:
        build_tcgen05_gemm_spec(p_1cta, forged_plan)
    assert ei.value.code == "E-SHAPE", ei.value


def test_sm103_compact_pairs_swiglu_and_col_tmp_smem_budget():
    def _make_swiglu_compact(name: str, pins=None):
        M, N2, K = dims(M=None, N2=None, K=None)

        @kernel(name=name, target="sm_103a", pins=pins or [])
        def p(a: NVFP4_SM103[M, K], b: NVFP4_SM103[N2, K]):
            g0, u0 = ex.pairs(a @ b.T)
            o = round_to((g0 / (1.0 + ex.exp(-g0))) * u0, dt.bf16)
            return {"c": BF16.compact_pairs(o), "q": MX8.compact_pairs(o)}

        return p

    # All 4 legal SM103 tile configs must plan, verify, stay <= 232448 B SMEM, and emit cleanly
    tile_cases = [
        ("128x128_1cta", [({"tcgen05.cta_group": 1, "tcgen05.mma_tiler_mn": (128, 128)}, "t")], 6, 3),
        ("256x256_2cta", [({"tcgen05.cta_group": 2, "tcgen05.mma_tiler_mn": (256, 256)}, "t")], 3, 4),
        ("128x256_1cta", [({"tcgen05.cta_group": 1, "tcgen05.mma_tiler_mn": (128, 256)}, "t")], 3, 4),
        ("256x128_2cta", [({"tcgen05.cta_group": 2, "tcgen05.mma_tiler_mn": (256, 128)}, "t")], 6, 4),
    ]
    for lbl, pins, exp_ab, exp_sf in tile_cases:
        p = _make_swiglu_compact(f"sm103_cp_{lbl}", pins=pins)
        pl = make_plan(p)
        assert pl["mma_op"] == "tcgen05.SM103MmaMXF4NVF4Op", lbl
        assert pl["tcgen05.ab_stages"] == exp_ab, (lbl, pl["tcgen05.ab_stages"])
        assert pl["tcgen05.sf_stages"] == exp_sf, (lbl, pl["tcgen05.sf_stages"])
        spec = build_tcgen05_gemm_spec(p, pl)
        ver = spec.verify()
        assert ver["ok"] is True, (lbl, ver)
        assert spec.smem_bytes <= 232448, (lbl, spec.smem_bytes)
        art = artefacts(p, check_lock=False)
        compile(art.module, f"<{p.name}>", "exec")

    # Over-budget compact_pairs pins fail loudly with E-SMEM in make_plan()
    p_over_256 = _make_swiglu_compact(
        "sm103_cp_over_256",
        pins=[({"tcgen05.cta_group": 2, "tcgen05.mma_tiler_mn": (256, 256), "tcgen05.ab_stages": 6, "tcgen05.sf_stages": 3}, "over")],
    )
    with pytest.raises(EmitError) as ei:
        make_plan(p_over_256)
    assert ei.value.code == "E-SMEM"

    p_over_128 = _make_swiglu_compact(
        "sm103_cp_over_128",
        pins=[({"tcgen05.cta_group": 1, "tcgen05.mma_tiler_mn": (128, 128), "tcgen05.ab_stages": 6, "tcgen05.sf_stages": 4}, "over")],
    )
    with pytest.raises(EmitError) as ei:
        make_plan(p_over_128)
    assert ei.value.code == "E-SMEM"

    # Column-blocked MX8 quant_tma_store reserves 8 KiB col_tmp in SM103 SMEM budget
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(
        name="sm103_col_tmp_256x256",
        target="sm_103a",
        pins=[
            (
                {
                    "tcgen05.cta_group": 2,
                    "tcgen05.mma_tiler_mn": (256, 256),
                    "tcgen05.quant_tma_store": True,
                    "tcgen05.ab_stages": 6,
                    "tcgen05.sf_stages": 4,
                },
                "over-budget with 8 KiB col_tmp + 8 KiB q_tma",
            )
        ],
    )
    def p_col_over(a: NVFP4_SM103[M, K], b: NVFP4_SM103[N, K]):
        return {"q": MX8.along(M)(round_to(a @ b.T, dt.bf16))}

    # 6*32KiB + 4*4608 + 8KiB(q_tma) + 8KiB(col_tmp) + 2KiB = 233,472 B > 232,448 B -> E-SMEM
    with pytest.raises(EmitError) as ei:
        make_plan(p_col_over)
    assert ei.value.code == "E-SMEM"

    @kernel(
        name="sm103_col_tmp_256x256_ok",
        target="sm_103a",
        pins=[({"tcgen05.cta_group": 2, "tcgen05.mma_tiler_mn": (256, 256), "tcgen05.quant_tma_store": True}, "default stages")],
    )
    def p_col_ok(a: NVFP4_SM103[M, K], b: NVFP4_SM103[N, K]):
        return {"q": MX8.along(M)(round_to(a @ b.T, dt.bf16))}

    pl_col = make_plan(p_col_ok)
    assert pl_col["tcgen05.ab_stages"] == 6 and pl_col["tcgen05.sf_stages"] == 3
    spec_col = build_tcgen05_gemm_spec(p_col_ok, pl_col)
    assert spec_col.verify()["ok"] is True
    assert spec_col.smem_bytes + 8192 <= 232448


def test_sm103_smem_parity_f32_compact_e5m2_unrounded_and_joint_col_cap():
    from sleek.dsl._core.emit.sm10x.gemm import emit_tcgen05_from_spec

    # 1. F32.compact_pairs + MX8.compact_pairs: ws/plan/emit all account for 4 B/elem (32 KiB sCp)
    M, N2, K = dims(M=None, N2=None, K=None)

    @kernel(
        name="sm103_cp_f32_256x256",
        target="sm_103a",
        pins=[({"tcgen05.cta_group": 2, "tcgen05.mma_tiler_mn": (256, 256)}, "256x256 f32 compact pairs")],
    )
    def p_cp_f32(a: NVFP4_SM103[M, K], b: NVFP4_SM103[N2, K]):
        g0, u0 = ex.pairs(a @ b.T)
        o = (g0 / (1.0 + ex.exp(-g0))) * u0
        return {"c": F32.compact_pairs(o), "q": MX8.compact_pairs(o)}

    pl_f32 = make_plan(p_cp_f32)
    assert pl_f32["tcgen05.ab_stages"] == 3 and pl_f32["tcgen05.sf_stages"] == 4
    spec_f32 = build_tcgen05_gemm_spec(p_cp_f32, pl_f32)
    assert spec_f32.verify()["ok"] is True
    assert spec_f32.smem_bytes == 159744
    art_f32 = artefacts(p_cp_f32, check_lock=False)
    assert "sCp_c" in art_f32.module
    compile(art_f32.module, f"<{p_cp_f32.name}>", "exec")

    # 2. MX8_E5M2.along(M) and unrounded MX8.along(M) do NOT allocate 8 KiB sQColTmp -> ab6 sf4 fits cleanly
    M2, N, K2 = dims(M=None, N=None, K=None)
    ab6_sf4_pins = [
        (
            {
                "tcgen05.cta_group": 2,
                "tcgen05.mma_tiler_mn": (256, 256),
                "tcgen05.quant_tma_store": True,
                "tcgen05.ab_stages": 6,
                "tcgen05.sf_stages": 4,
            },
            "no col tmp buffer -> ab6 sf4 fits",
        )
    ]

    @kernel(name="sm103_e5m2_col_ab6_sf4", target="sm_103a", pins=ab6_sf4_pins)
    def p_e5m2_col(a: NVFP4_SM103[M2, K2], b: NVFP4_SM103[N, K2]):
        return {"q": MX8_E5M2.along(M2)(round_to(a @ b.T, dt.bf16))}

    @kernel(name="sm103_unrounded_mx8_col_ab6_sf4", target="sm_103a", pins=ab6_sf4_pins)
    def p_unrounded_col(a: NVFP4_SM103[M2, K2], b: NVFP4_SM103[N, K2]):
        return {"q": MX8.along(M2)(a @ b.T)}

    for prog in (p_e5m2_col, p_unrounded_col):
        pl_q = make_plan(prog)
        assert pl_q["tcgen05.ab_stages"] == 6 and pl_q["tcgen05.sf_stages"] == 4, prog.name
        spec_q = build_tcgen05_gemm_spec(prog, pl_q)
        assert spec_q.verify()["ok"] is True, prog.name
        assert spec_q.smem_bytes == 225280, (prog.name, spec_q.smem_bytes)
        art_q = artefacts(prog, check_lock=False)
        assert "sQColTmp:" not in art_q.module, prog.name

    # 3. Joint sQColTmp (8192 B) + sColVec (1024 B) SMEM cap and ctas_per_sm division
    @kernel(
        name="sm103_col_tmp_plus_col_vec_roomy",
        target="sm_103a",
        pins=[
            (
                {
                    "tcgen05.cta_group": 2,
                    "tcgen05.mma_tiler_mn": (256, 256),
                    "tcgen05.quant_tma_store": True,
                },
                "default cap 232448 fits both col tmp and col vec",
            )
        ],
    )
    def p_joint_roomy(a: NVFP4_SM103[M2, K2], b: NVFP4_SM103[N, K2], bias: BF16[N]):
        return {"q": MX8.along(M2)(round_to(a @ b.T + bias, dt.bf16))}

    pl_roomy = make_plan(p_joint_roomy)
    spec_roomy = build_tcgen05_gemm_spec(p_joint_roomy, pl_roomy)
    assert spec_roomy.smem_bytes == 220672
    art_roomy = artefacts(p_joint_roomy, check_lock=False)
    assert "sQColTmp:" in art_roomy.module and "sColVec_bias:" in art_roomy.module

    # Cap = 229376: 220672 + 8192 = 228864 <= 229376 and 220672 + 1024 = 221696 <= 229376,
    # yet jointly 220672 + 8192 + 1024 = 229888 > 229376 -> sColVec MUST be withheld.
    @kernel(
        name="sm103_col_tmp_plus_col_vec_tight",
        target="sm_103a",
        pins=[
            (
                {
                    "tcgen05.cta_group": 2,
                    "tcgen05.mma_tiler_mn": (256, 256),
                    "tcgen05.quant_tma_store": True,
                    "tcgen05.smem_cap": 229376,
                },
                "tight cap where col tmp + col vec jointly overflow",
            )
        ],
    )
    def p_joint_tight(a: NVFP4_SM103[M2, K2], b: NVFP4_SM103[N, K2], bias: BF16[N]):
        return {"q": MX8.along(M2)(round_to(a @ b.T + bias, dt.bf16))}

    pl_tight = make_plan(p_joint_tight)
    spec_tight = build_tcgen05_gemm_spec(p_joint_tight, pl_tight)
    assert spec_tight.smem_bytes == 220672 and spec_tight.smem_cap == 229376
    art_tight = artefacts(p_joint_tight, check_lock=False)
    assert "sQColTmp:" in art_tight.module
    assert "sColVec_bias:" not in art_tight.module

    # Also verify ctas_per_sm=2 divides spec.smem_cap before admitting sQColTmp / sColVec
    @kernel(
        name="sm103_col_tmp_plus_col_vec_cps2",
        target="sm_103a",
        pins=[
            (
                {
                    "tcgen05.cta_group": 2,
                    "tcgen05.mma_tiler_mn": (256, 128),
                    "tcgen05.acc_stages": 1,
                    "tcgen05.ctas_per_sm": 2,
                    "tcgen05.quant_tma_store": True,
                    "tcgen05.smem_cap": 209408,
                },
                "2 CTAs/SM cap//2=104704 fits sQColTmp (104448) but not +sColVec (104960)",
            )
        ],
    )
    def p_joint_cps2(a: NVFP4_SM103[M2, K2], b: NVFP4_SM103[N, K2], bias: BF16[N]):
        return {"q": MX8.along(M2)(round_to(a @ b.T + bias, dt.bf16))}

    pl_cps2 = make_plan(p_joint_cps2)
    assert pl_cps2["tcgen05.ctas_per_sm"] == 2
    spec_cps2_real = build_tcgen05_gemm_spec(p_joint_cps2, pl_cps2)
    assert spec_cps2_real.verify()["ok"] is True
    assert spec_cps2_real.smem_bytes == 96256
    art_cps2 = artefacts(p_joint_cps2, check_lock=False)
    # 96256 + 8192 = 104448 <= 104704 (fits), +512 = 104960 > 104704 (sColVec withheld!)
    assert "sQColTmp:" in art_cps2.module
    assert "sColVec_bias:" not in art_cps2.module

    spec_cps2_no_tmp = replace(spec_cps2_real, smem_bytes=110000, smem_cap=232448)
    src_cps2_no_tmp = emit_tcgen05_from_spec(p_joint_cps2, pl_cps2, spec_cps2_no_tmp, _bypass_verify_for_test=True)
    # 110000 + 8192 = 118192 > 232448 // 2 (116224) -> sQColTmp withheld; 110000 + 512 <= 116224 -> sColVec fits
    assert "sQColTmp:" not in src_cps2_no_tmp
    assert "sColVec_bias:" in src_cps2_no_tmp

    spec_cps2_tight = replace(spec_cps2_real, smem_bytes=116000, smem_cap=232448)
    src_cps2_tight = emit_tcgen05_from_spec(p_joint_cps2, pl_cps2, spec_cps2_tight, _bypass_verify_for_test=True)
    # 116000 + 512 = 116512 > 116224 -> both sQColTmp and sColVec withheld
    assert "sQColTmp:" not in src_cps2_tight
    assert "sColVec_bias:" not in src_cps2_tight


def test_nvfp4_sm103_gemm_output_epilogue_consistency():
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name="sm103_nvfp4_out_from_nvfp4", target="sm_103a")
    def p_nv(a: NVFP4_SM103[M, K], b: NVFP4_SM103[N, K]):
        return {"q": NVFP4_SM103(a @ b.T)}

    @kernel(name="sm103_nvfp4_out_from_bf16", target="sm_103a")
    def p_bf16(a: BF16[M, K], b: BF16[N, K]):
        return {"q": NVFP4_SM103(a @ b.T)}

    for prog in (p_nv, p_bf16):
        pl = make_plan(prog)
        spec = build_tcgen05_gemm_spec(prog, pl)
        assert spec.verify()["ok"] is True, prog.name
        art = artefacts(prog, check_lock=False)
        compile(art.module, f"<{prog.name}>", "exec")

    # Negative controls: flat_2d NVFP4_SM103 and sm103_8x4x4 on non-NVFP4 (MX8) are still refused
    @kernel(name="sm103_nvfp4_flat_bad", target="sm_103a")
    def p_flat(a: NVFP4_SM103[M, K], b: NVFP4_SM103[N, K]):
        return {"q": NVFP4_SM103.flat()(a @ b.T)}

    with pytest.raises(EmitError) as ei:
        make_plan(p_flat)
    assert ei.value.code == "E-QUANT-SCALES"

    mx8_bad = replace(MX8, layout="sm103_8x4x4")
    with pytest.raises(EmitError) as ei:
        @kernel(name="sm103_mx8_layout_bad", target="sm_103a")
        def _p_mx8_bad(a: BF16[M, K], b: BF16[N, K]):
            return {"q": mx8_bad(a @ b.T)}
    assert ei.value.code == "E-BLOCK"


# ---------------------------------------------------------------------------
# 4. First-class sm_100a / sm_103a hosted TC target resolution & AOT allowlists
# ---------------------------------------------------------------------------


def test_hosted_tc_target_chain_precedence_and_unverified_graceful_fallback(monkeypatch):
    # Target chain walks htgt -> TARGETS[t].parent without premature downgrade
    assert D._hosted_target_chain("sm_103a") == ("sm_103a", "sm_103f", "sm_100f")
    assert D._hosted_target_chain("sm_103f") == ("sm_103f", "sm_100f")
    assert D._hosted_target_chain("sm_100a") == ("sm_100a", "sm_100f")
    assert D._hosted_target_chain("sm_100f") == ("sm_100f",)
    assert D._hosted_target_chain("sm_121a") == ("sm_121a", "sm_120a")
    assert D._hosted_target_chain("sm_120a") == ("sm_120a",)

    # 1. Exact sm_103a hit wins immediately before checking sm_103f / sm_100f
    seen: list[str] = []
    sent_103a = object()
    sent_103f = object()
    sent_100f = object()

    def _lookup_all(name, tgt):
        seen.append(tgt)
        return {"sm_103a": sent_103a, "sm_103f": sent_103f, "sm_100f": sent_100f}.get(tgt)

    monkeypatch.setattr(D, "_try_hosted_kernel", _lookup_all)
    monkeypatch.setattr(ma, "_try_hosted_kernel", _lookup_all)
    seen.clear()
    assert D._try_hosted_tc_kernel("bf16_gemm", "sm_103a") is sent_103a
    assert seen == ["sm_103a"]
    seen.clear()
    assert ma._try_hosted_tc_kernel("attn_prefill_tc_gqa_d128", "sm_103a") is sent_103a
    assert seen == ["sm_103a"]

    # 2. Missing sm_103a falls through to sm_103f, then sm_100f
    def _lookup_103f_only(name, tgt):
        seen.append(tgt)
        return sent_103f if tgt == "sm_103f" else None

    monkeypatch.setattr(D, "_try_hosted_kernel", _lookup_103f_only)
    monkeypatch.setattr(ma, "_try_hosted_kernel", _lookup_103f_only)
    seen.clear()
    assert D._try_hosted_tc_kernel("bf16_gemm", "sm_103a") is sent_103f
    assert seen == ["sm_103a", "sm_103f"]
    seen.clear()
    assert ma._try_hosted_tc_kernel("attn_prefill_tc_gqa_d128", "sm_103a") is sent_103f
    assert seen == ["sm_103a", "sm_103f"]

    def _lookup_100f_only(name, tgt):
        seen.append(tgt)
        return sent_100f if tgt == "sm_100f" else None

    monkeypatch.setattr(D, "_try_hosted_kernel", _lookup_100f_only)
    monkeypatch.setattr(ma, "_try_hosted_kernel", _lookup_100f_only)
    seen.clear()
    assert D._try_hosted_tc_kernel("bf16_gemm", "sm_103a") is sent_100f
    assert seen == ["sm_103a", "sm_103f", "sm_100f"]
    seen.clear()
    assert D._try_hosted_tc_kernel("bf16_gemm", "sm_100a") is sent_100f
    assert seen == ["sm_100a", "sm_100f"]

    # 3. Live B300 UnverifiedError safety: parent sm_100f raising UnverifiedError MUST return None cleanly
    def _lookup_b300_unverified(name, tgt):
        seen.append(tgt)
        if tgt == "sm_100f":
            raise hosted.UnverifiedError("card unverified: b300 not in verified_on=['b200']")
        return None

    monkeypatch.setattr(D, "_try_hosted_kernel", _lookup_b300_unverified)
    monkeypatch.setattr(ma, "_try_hosted_kernel", _lookup_b300_unverified)
    seen.clear()
    assert D._try_hosted_tc_kernel("bf16_gemm", "sm_103a") is None
    assert seen == ["sm_103a", "sm_103f", "sm_100f"]
    seen.clear()
    assert ma._try_hosted_tc_kernel("attn_prefill_tc_gqa_d128", "sm_103a") is None
    assert seen == ["sm_103a", "sm_103f", "sm_100f"]

    # Also verify underlying _try_hosted_kernel catches hosted.UnverifiedError directly from hosted.kernel()
    monkeypatch.undo()
    monkeypatch.setattr(D, "_HOSTED_CACHE", {})
    monkeypatch.setattr(ma, "_HOSTED_KERNEL_CACHE", {})
    monkeypatch.setattr(
        hosted,
        "kernel",
        lambda *_a, **_kw: (_ for _ in ()).throw(hosted.UnverifiedError("card unverified: b300")),
    )
    assert D._try_hosted_kernel("bf16_gemm", "sm_100f") is None
    assert ma._try_hosted_kernel("attn_prefill_tc_gqa_d128", "sm_100f") is None


def test_hosted_target_chain_none_preserves_live_device_arch(monkeypatch):
    from sleek.dsl._verify import records as _rec

    monkeypatch.delenv("SLEEK_TARGET", raising=False)
    cases = [
        ("sm_103a", ("sm_103a", "sm_103f", "sm_100f")),
        ("sm_100a", ("sm_100a", "sm_100f")),
        ("sm_121a", ("sm_121a", "sm_120a")),
        ("sm_120a", ("sm_120a",)),
        (None, ()),
    ]
    for dev_arch, expected in cases:
        monkeypatch.setattr(_rec, "active_device_arch", lambda a=dev_arch: a)
        assert D._hosted_target_chain(None) == expected, dev_arch

    # Both _dsl_ops and models.attention probe full arch-specific chain when raw_target=None on live B300
    seen: list[str] = []
    monkeypatch.setattr(_rec, "active_device_arch", lambda: "sm_103a")
    monkeypatch.setattr(D, "_try_hosted_kernel", lambda _name, tgt: seen.append(tgt) or None)
    monkeypatch.setattr(ma, "_try_hosted_kernel", lambda _name, tgt: seen.append(tgt) or None)

    seen.clear()
    assert D._try_hosted_tc_kernel("bf16_gemm", None) is None
    assert seen == ["sm_103a", "sm_103f", "sm_100f"]

    seen.clear()
    assert ma._try_hosted_tc_kernel("attn_prefill_tc_gqa_d128", None) is None
    assert seen == ["sm_103a", "sm_103f", "sm_100f"]


def test_hosted_target_chain_zero_driver_queries_during_capture(monkeypatch):
    from sleek.dsl._verify import records as _rec

    monkeypatch.delenv("SLEEK_TARGET", raising=False)
    calls: list[str] = []

    def _fake_active_arch():
        calls.append("query")
        return "sm_103a"

    seen: list[str] = []
    sent = object()
    monkeypatch.setattr(_rec, "active_device_arch", _fake_active_arch)
    monkeypatch.setattr(D, "_try_hosted_kernel", lambda _name, tgt: seen.append(tgt) or (sent if tgt == "sm_103a" else None))
    monkeypatch.setattr(ma, "_try_hosted_kernel", lambda _name, tgt: seen.append(tgt) or (sent if tgt == "sm_103a" else None))

    try:
        # 1. Cold capture (cache cleared, never queried eagerly): ZERO driver queries, returns () / None safely
        D.clear_dsl_op_cache()
        monkeypatch.setattr(_capture, "depth", 1)
        calls.clear()
        seen.clear()
        assert D._hosted_target_chain(None) == ()
        assert D._try_hosted_tc_kernel("bf16_gemm", None) is None
        assert ma._try_hosted_tc_kernel("attn_prefill_tc_gqa_d128", None) is None
        assert calls == []
        assert seen == []

        # 2. Warm capture (queried once eagerly when depth == 0, then depth == 1): ZERO driver queries, cached arch reused
        monkeypatch.setattr(_capture, "depth", 0)
        calls.clear()
        assert D._hosted_target_chain(None) == ("sm_103a", "sm_103f", "sm_100f")
        assert len(calls) == 1

        monkeypatch.setattr(_capture, "depth", 1)
        calls.clear()
        seen.clear()
        assert D._hosted_target_chain(None) == ("sm_103a", "sm_103f", "sm_100f")
        assert D._try_hosted_tc_kernel("bf16_gemm", None) is sent
        assert seen == ["sm_103a"]
        seen.clear()
        assert ma._try_hosted_tc_kernel("attn_prefill_tc_gqa_d128", None) is sent
        assert seen == ["sm_103a"]
        assert calls == []

        # 3. clear_dsl_op_cache() clears _LAST_LIVE_DEVICE_ARCH under _HOSTED_LOCK
        D.clear_dsl_op_cache()
        assert D._hosted_target_chain(None) == ()
        assert calls == []
    finally:
        D.clear_dsl_op_cache()


def test_aot_target_allowlists_include_sm100a_and_sm103a():
    for name, allowlist in (
        ("ATTENTION_AOT_TARGETS", ATTENTION_AOT_TARGETS),
        ("ADAPTER_AOT_TARGETS", ADAPTER_AOT_TARGETS),
        ("SERVING_AOT_TARGETS", SERVING_AOT_TARGETS),
        ("SPLITK_AOT_TARGETS", SPLITK_AOT_TARGETS),
        ("PAGED_KV_AOT_TARGETS", PAGED_KV_AOT_TARGETS),
        ("MLA_AOT_TARGETS", MLA_AOT_TARGETS),
        ("TMA_REDUCE_AOT_TARGETS", TMA_REDUCE_AOT_TARGETS),
        ("BLOCKWISE_FP8_AOT_TARGETS", BLOCKWISE_FP8_AOT_TARGETS),
    ):
        assert "sm_100a" in allowlist, (name, allowlist)
        assert "sm_103a" in allowlist, (name, allowlist)


# ---------------------------------------------------------------------------
# 5. Live CPU sm_103a / sm_103f compile + nvdisasm SASS & sleek-ptx audit
# ---------------------------------------------------------------------------


_AUDIT_WORKER = r'''
import json, re, subprocess, sys
from pathlib import Path
import sleek_ptx
from sleek.dsl import BF16, NVFP4_SM103, build, dims, kernel, make_plan

lbl, out_dir_s = sys.argv[1], sys.argv[2]
out_dir = Path(out_dir_s)

def make_plain(name, target="sm_103a", pins=None):
    M, N, K = dims(M=None, N=None, K=None)
    @kernel(name=name, target=target, pins=pins or [])
    def p(a: NVFP4_SM103[M, K], b: NVFP4_SM103[N, K]):
        return {"c": BF16(a @ b.T)}
    return p

def make_fused(name, target="sm_103a", pins=None):
    M, N, K = dims(M=None, N=None, K=None)
    @kernel(name=name, target=target, pins=pins or [])
    def p(a: NVFP4_SM103[M, K], b: NVFP4_SM103[N, K], bias: BF16[N], r: BF16[M, N]):
        return {"c": BF16(a @ b.T + bias + r)}
    return p

builders = {
    "256x256_2cta": lambda: make_plain("sm103_256x256", "sm_103a"),
    "256x128_2cta": lambda: make_plain("sm103_256x128", "sm_103a", [({"tcgen05.mma_tiler_mn": (256, 128)}, "t")]),
    "128x256_1cta": lambda: make_plain("sm103_128x256", "sm_103a", [({"tcgen05.cta_group": 1, "tcgen05.mma_tiler_mn": (128, 256)}, "t")]),
    "128x128_1cta": lambda: make_plain("sm103_128x128", "sm_103a", [({"tcgen05.cta_group": 1, "tcgen05.mma_tiler_mn": (128, 128)}, "t")]),
    "fused_bias_res": lambda: make_fused("sm103_fused", "sm_103a"),
    "sm103f_promote": lambda: make_plain("sm103f_promote", "sm_103f"),
}

prog = builders[lbl]()
pl = make_plan(prog)
build(prog, out_dir=out_dir, check_lock=False)
ptx_path = next(p for p in out_dir.rglob("*.ptx") if p.is_file())
ptx_txt = ptx_path.read_text()

reps = sleek_ptx.lint_text(ptx_txt)
verdict = sleek_ptx.verdict(reps)
tc008 = [d for d in sleek_ptx.diagnostics(reps) if d.get("rule_id") == "SLK-TCGEN05-008"]

cubin_path = out_dir / f"{lbl}.cubin"
p_as = subprocess.run(
    ["ptxas", "-v", "--gpu-name=sm_103a", str(ptx_path), "-o", str(cubin_path)],
    capture_output=True, text=True, check=True,
)
m_frame = re.search(r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", p_as.stderr)
frame, spill_st, spill_ld = (int(m_frame.group(1)), int(m_frame.group(2)), int(m_frame.group(3))) if m_frame else (-1, -1, -1)
sass = subprocess.run(["nvdisasm", str(cubin_path)], capture_output=True, text=True, check=True).stdout

utcomma = re.findall(r"UTCOMMA[^\n;]*", sass)
utccp = re.findall(r"UTCCP[^\n;]*", sass)
stl = len(re.findall(r"\bSTL(?:\.\w+)?\b", sass))
ldl = len(re.findall(r"\bLDL(?:\.\w+)?\b", sass))
idesc_hex = sorted({
    f"0x{int(m.group(1), 16):08x}"
    for m in re.finditer(r"0x([89a-fA-F][0-9a-fA-F]{7})", sass)
    if (int(m.group(1), 16) & 0x80000000) and ((int(m.group(1), 16) >> 7) & 0x7) == 1
})
# Check odd-kb sf_id=2 bit-31 TMEM pointer offset (-21474833xx -> 0x800001xx) in PTX
has_sf_id_0 = bool(re.search(r"add\.s32\s+%r\d+,\s+%r\d+,\s+256;", ptx_txt))
has_sf_id_2 = bool(re.search(r"add\.s32\s+%r\d+,\s+%r\d+,\s+-2147483\d+;", ptx_txt))

print(json.dumps({
    "label": lbl,
    "verdict": verdict,
    "tc008": len(tc008),
    "frame": frame,
    "spill_st": spill_st,
    "spill_ld": spill_ld,
    "stl": stl,
    "ldl": ldl,
    "utcomma": len(utcomma),
    "utccp": len(utccp),
    "utcomma_block16": any("BLOCK16" in u for u in utcomma),
    "utcomma_2cta": any(".2CTA." in u for u in utcomma),
    "utccp_32x128": any("4x32dp128bit" in u for u in utccp),
    "idesc_hex": idesc_hex,
    "has_sf_id_0": has_sf_id_0,
    "has_sf_id_2": has_sf_id_2,
}))
'''


@pytest.mark.compile
@pytest.mark.parametrize(
    ("label", "expect_2cta", "expect_idesc"),
    [
        ("256x256_2cta", True, "0x90400480"),
        ("256x128_2cta", True, "0x90200480"),
        ("128x256_1cta", False, "0x88400480"),
        ("128x128_1cta", False, "0x88200480"),
        ("fused_bias_res", True, "0x90200480"),
        ("sm103f_promote", True, "0x90400480"),
    ],
)
def test_sm103_live_cpu_compile_sass_and_ptx_audit(label, expect_2cta, expect_idesc, tmp_path):
    if shutil.which("ptxas") is None or shutil.which("nvdisasm") is None:
        pytest.skip("ptxas / nvdisasm not available in PATH")
    worker = tmp_path / "worker.py"
    worker.write_text(_AUDIT_WORKER, encoding="utf-8")
    out_dir = tmp_path / label
    env = os.environ.copy()
    env["SLEEK_DSL_BLOCK"] = "torch"
    proc = subprocess.run(
        [sys.executable, str(worker), label, str(out_dir)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, f"compile failed for {label}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data["verdict"] == "pass", data
    assert data["tc008"] == 0, data
    assert data["frame"] == 0 and data["spill_st"] == 0 and data["spill_ld"] == 0, data
    assert data["stl"] == 0 and data["ldl"] == 0, data
    assert data["utcomma"] >= 8 and data["utccp"] >= 8, data
    assert data["utcomma_block16"] is True, data
    assert data["utcomma_2cta"] is expect_2cta, data
    assert data["utccp_32x128"] is True, data
    assert expect_idesc in data["idesc_hex"], data
    assert data["has_sf_id_0"] is True and data["has_sf_id_2"] is True, data
