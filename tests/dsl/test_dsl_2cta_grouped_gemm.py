# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for 2-CTA (cta_group=2, cluster=(2,1,1)) tcgen05 MoE Grouped GEMM,
aligned LDG.E.128/LDG.E.64 FP4 scale loader, promoted 128x256x256 FP4 defaults,
manifest cluster_shape=[2, 1], and Session.add(..., input_mode=...) override."""

import pytest

from sleek.dsl import BF16, E2M1, E4M3, artefacts, dims, ex, kernel, make_plan
from sleek.dsl._core.base import EmitError
from sleek.dsl._core.ws.tcgen05_grouped import build_tcgen05_grouped_spec
from sleek.dsl._device.manifest import describe as describe_manifest


def test_r58_fp4_promoted_wide_defaults_and_aligned_vector_sf_loader():
    TK, K = dims(TK=4096, K=2048)

    @kernel(name="t_r58_mxfp4_def", target="sm_100f")
    def p_mx(a: E2M1[TK, K]):
        return {"y": BF16(ex.grouped_matmul(a, mode="var_m", precision="mxfp4"))}

    @kernel(name="t_r58_nvfp4_def", target="sm_100f")
    def p_nv(a: E2M1[TK, K]):
        return {"y": BF16(ex.grouped_matmul(a, mode="var_m", precision="nvfp4"))}

    pl_mx = make_plan(p_mx)
    assert pl_mx["grouped_gemm.cta_group"] == 1
    assert tuple(pl_mx["grouped_gemm.tile_mnk"]) == (128, 256, 256)
    assert pl_mx["grouped_gemm.acc_stages"] == 1
    assert pl_mx["grouped_gemm.stages"] == 4
    assert pl_mx["grouped_gemm.tmem_cols"] == 512

    pl_nv = make_plan(p_nv)
    assert pl_nv["grouped_gemm.cta_group"] == 1
    assert tuple(pl_nv["grouped_gemm.tile_mnk"]) == (128, 256, 256)
    assert pl_nv["grouped_gemm.acc_stages"] == 1
    assert pl_nv["grouped_gemm.stages"] == 3
    assert pl_nv["grouped_gemm.tmem_cols"] == 512

    art_nv = artefacts(p_nv, check_lock=False)
    assert "assumed_align=16" in art_nv.module
    assert "cute.autovec_copy(g_v_a0, r_sf_a0)" in art_nv.module
    assert "cluster=(1, 1, 1)" in art_nv.module


def test_r58_2cta_grouped_gemm_plan_por_emit_and_manifest_cluster_shape():
    TK, K = dims(TK=4096, K=2048)

    @kernel(name="t_r58_nvfp4_c2", target="sm_100f", pins=[({"grouped_gemm.cta_group": 2}, "2cta")])
    def p_nv2(a: E2M1[TK, K]):
        return {"y": BF16(ex.grouped_matmul(a, mode="var_m", precision="nvfp4"))}

    @kernel(name="t_r58_nvfp4_c2_relu2", target="sm_100f", pins=[({"grouped_gemm.cta_group": 2}, "2cta")])
    def p_nv2_r(a: E2M1[TK, K]):
        pre, y = ex.grouped_matmul(a, mode="var_m", act="relu2", precision="nvfp4")
        return {"pre": BF16(pre), "y": BF16(y)}

    @kernel(name="t_r58_mxfp4_c2", target="sm_100f", pins=[({"grouped_gemm.cta_group": 2}, "2cta")])
    def p_mx2(a: E2M1[TK, K]):
        return {"y": BF16(ex.grouped_matmul(a, mode="var_m", precision="mxfp4"))}

    @kernel(name="t_r58_mxfp8_c2", target="sm_100f", pins=[({"grouped_gemm.cta_group": 2}, "2cta")])
    def p_m8(a: E4M3[TK, K]):
        return {"y": BF16(ex.grouped_matmul(a, mode="var_m", precision="mxfp8"))}

    @kernel(name="t_r58_bf16_c2", target="sm_100f", pins=[({"grouped_gemm.cta_group": 2}, "2cta")])
    def p_bf(a: BF16[TK, K]):
        return {"y": BF16(ex.grouped_matmul(a, mode="var_m", precision="bf16"))}

    expected = [
        (p_nv2, (256, 256, 256), 5, 512, True),
        (p_nv2_r, (256, 256, 256), 5, 512, True),
        (p_mx2, (256, 256, 256), 5, 512, True),
        (p_m8, (256, 256, 128), 4, 512, True),
        (p_bf, (256, 256, 64), 4, 256, False),
    ]
    for prog, tile, stages, tmem, is_bs in expected:
        pl = make_plan(prog)
        assert pl["grouped_gemm.cta_group"] == 2
        assert tuple(pl["grouped_gemm.tile_mnk"]) == tile
        assert pl["grouped_gemm.stages"] == stages
        assert pl["grouped_gemm.acc_stages"] == 1
        assert pl["grouped_gemm.tmem_cols"] == tmem

        spec = build_tcgen05_grouped_spec(prog.graph, pl)
        assert spec.cta_group == 2 and spec.cluster_shape == (2, 1, 1)
        por = spec.verify(stage_cap=None)
        assert por["ok"] is True and por["bfs"]["truncated"] is False, por

        art = artefacts(prog, check_lock=False)
        mod = art.module
        assert "tcgen05.CtaGroup.TWO" in mod
        assert "cluster=(2, 1, 1)" in mod
        assert "tmem_dealloc_mbar" in mod
        assert "cluster_arrive_relaxed()" in mod
        assert ("tiled_mma_sfb" in mod) is is_bs

        man = describe_manifest(
            prog,
            {"obj": f"{prog.name}.o", "header": f"{prog.name}.h", "prefix": prog.name, "mac": "launch", "plan": pl},
        )
        mac = next(la for la in man["launch_arguments"] if la["name"] == "max_active_clusters")
        assert mac.get("cluster_shape") == [2, 1]


def test_r58_2cta_refused_on_non_varm_mode():
    TK, K = dims(TK=4096, K=2048)

    @kernel(name="t_r58_bad_vark_c2", target="sm_100f", pins=[({"grouped_gemm.cta_group": 2}, "bad")])
    def p_vark(a: BF16[TK, K]):
        return {"y": BF16(ex.grouped_matmul(a, mode="var_k", precision="bf16"))}

    with pytest.raises(EmitError):
        make_plan(p_vark)


def test_r58_remote_session_add_per_entry_input_mode():
    from sleek.remote import Executor

    ex_loc = Executor(backend="local", target="sm_100f")
    with ex_loc.session(job="r58-mode-check", input_mode="oracle", dry_run=True) as s:
        s.add("bf16_gemm", label="m_min", dims={"M": 128, "N": 128, "K": 128}, input_mode="minimal")
        assert s._queued[-1]["input_mode"] == "minimal"
        s._queued.clear()


def test_grouped_fp4_emits_u64_pipelined_sf_loader_and_keeps_fallback():
    """``MXFP4`` (``k_chunks=2``) and ``NVFP4`` (``k_chunks=4``) emit vectorized 64-bit software-pipelined
    scale loaders plus ragged ``elif ks_aligned4:`` fallback without changing ``MXFP8``."""
    TK, K = dims(TK=1024, K=512)

    @kernel(name="t_r53_mxfp4", target="sm_100f")
    def p_mxfp4(a: E2M1[TK, K]):
        return {"y": BF16(ex.grouped_matmul(a, mode="var_m", precision="mxfp4"))}

    @kernel(name="t_r53_nvfp4", target="sm_100f")
    def p_nvfp4(a: E2M1[TK, K]):
        return {"y": BF16(ex.grouped_matmul(a, mode="var_m", precision="nvfp4"))}

    for prog, align_mask, pad_hex, align_bytes, expect_k3 in (
        (p_mxfp4, "cutlass.Int32(7)", "0x7f7f7f7f", "assumed_align=8", False),
        (p_nvfp4, "cutlass.Int32(15)", "0x38383838", "assumed_align=16", True),
    ):
        art = artefacts(prog, check_lock=False)
        mod = art.module
        assert align_bytes in mod
        assert "cute.autovec_copy(g_v_a0, r_sf_a0)" in mod
        assert align_mask in mod
        assert pad_hex in mod
        assert "if ks_aligned_v:" in mod
        assert "elif ks_aligned4:" in mod
        assert ("r_sf_a0[3]" in mod) is expect_k3
