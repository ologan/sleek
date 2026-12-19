# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for 2-CTA (cta_group=2, cluster=(2,1,1)) tcgen05 MoE grouped GEMM and aligned FP4 scale loader."""
import pytest

from sleek.dsl import BF16, E2M1, E4M3, artefacts, dims, ex, kernel, make_plan
from sleek.dsl._core.base import EmitError
from sleek.dsl._core.ws.tcgen05_grouped import build_tcgen05_grouped_spec
from sleek.dsl._device.manifest import describe as describe_manifest


def test_fp4_grouped_gemm_wide_defaults_and_aligned_sf_loader():
    TK, K = dims(TK=4096, K=2048)

    @kernel(name="pub_nvfp4_gg", target="sm_100f")
    def p_nv(a: E2M1[TK, K]):
        return {"y": BF16(ex.grouped_matmul(a, mode="var_m", precision="nvfp4"))}

    pl = make_plan(p_nv)
    assert pl["grouped_gemm.cta_group"] == 1
    assert tuple(pl["grouped_gemm.tile_mnk"]) == (128, 256, 256)
    assert pl["grouped_gemm.acc_stages"] == 1
    assert pl["grouped_gemm.stages"] == 3
    art = artefacts(p_nv, check_lock=False)
    assert "assumed_align=16" in art.module
    assert "cute.autovec_copy(g_v_a0, r_sf_a0)" in art.module


def test_2cta_grouped_gemm_plan_por_emit_and_manifest_cluster_shape():
    TK, K = dims(TK=4096, K=2048)

    @kernel(name="pub_mxfp4_gg_2cta", target="sm_100f", pins=[({"grouped_gemm.cta_group": 2}, "2cta")])
    def p_mx4(a: E2M1[TK, K]):
        return {"y": BF16(ex.grouped_matmul(a, mode="var_m", precision="mxfp4"))}

    @kernel(name="pub_mxfp8_gg_2cta", target="sm_100f", pins=[({"grouped_gemm.cta_group": 2}, "2cta")])
    def p_mx8(a: E4M3[TK, K]):
        return {"y": BF16(ex.grouped_matmul(a, mode="var_m", precision="mxfp8"))}

    for prog, tile, stages in ((p_mx4, (256, 256, 256), 5), (p_mx8, (256, 256, 128), 4)):
        pl = make_plan(prog)
        assert pl["grouped_gemm.cta_group"] == 2
        assert tuple(pl["grouped_gemm.tile_mnk"]) == tile
        assert pl["grouped_gemm.stages"] == stages
        assert pl["grouped_gemm.acc_stages"] == 1

        spec = build_tcgen05_grouped_spec(prog.graph, pl)
        assert spec.cta_group == 2 and spec.cluster_shape == (2, 1, 1)
        por = spec.verify(stage_cap=None)
        assert por["ok"] is True and por["bfs"]["truncated"] is False

        art = artefacts(prog, check_lock=False)
        assert "tcgen05.CtaGroup.TWO" in art.module
        assert "cluster=(2, 1, 1)" in art.module

        man = describe_manifest(
            prog,
            {"obj": f"{prog.name}.o", "header": f"{prog.name}.h", "prefix": prog.name, "mac": "launch", "plan": pl},
        )
        mac = next(la for la in man["launch_arguments"] if la["name"] == "max_active_clusters")
        assert mac.get("cluster_shape") == [2, 1]


def test_2cta_grouped_gemm_refused_on_vark():
    TK, K = dims(TK=4096, K=2048)

    @kernel(name="pub_bad_vark_2cta", target="sm_100f", pins=[({"grouped_gemm.cta_group": 2}, "bad")])
    def p_bad(a: BF16[TK, K]):
        return {"y": BF16(ex.grouped_matmul(a, mode="var_k", precision="bf16"))}

    with pytest.raises(EmitError):
        make_plan(p_bad)
