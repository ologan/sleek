# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""GEMM epilogue fixes, MX8_E5M2, flat_2d/4-bit orientation guards, and NVFP4_RNE + norm_const."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from sleek.dsl import (
    BF16,
    F16,
    F32,
    I32,
    MX8,
    MX8_E5M2,
    MXFP4,
    NVFP4,
    EmitError,
    dims,
    dt,
    ex,
    f32,
    kernel,
    make_plan,
    round_to,
)
from sleek.dsl._core.artefacts import artefacts
from sleek.dsl._core.emit.sinks._quant import QFmt
from sleek.dsl._core.emit.sm12x.gemm import emit, lower
from sleek.dsl._core.explain import explain
from sleek.dsl._core.graph.nodes import GraphValue
from sleek.dsl._core.lang import NVFP4_RNE
from sleek.dsl._core.types import ValueType
from sleek.dsl._oracle import formats as F, interp
from sleek.dsl._oracle.graph_interp import eval_graph

ALL_5_TARGETS = ("sm_120a", "sm_100a", "sm_100f", "sm_103f", "sm_107f")


# --------------------------------------------------------------------------- Helpers: program factories
def _prog_nvfp4_rne_identity(target: str = "sm_120a", *, with_nc: bool = True, name: str | None = None):
    M, N, K = dims(M=256, N=256, K=128)
    if with_nc:
        @kernel(name=name or "nvfp4_rne_id_nc", target=target)
        def p(a: BF16[M, K], b: BF16[N, K], inv_s: F32.device_scalar):
            return {"q": NVFP4_RNE(a @ b.T, norm_const=inv_s)}
        return p

    @kernel(name=name or "nvfp4_rne_id", target=target)
    def p(a: BF16[M, K], b: BF16[N, K]):
        return {"q": NVFP4_RNE(a @ b.T)}
    return p


def _prog_nvfp4_rne_fused_scalar(target: str = "sm_120a", *, name: str | None = None):
    """inv_s declared BEFORE alpha to verify %param0 slot resolution on sm_100f and sm_120a."""
    M, N, K = dims(M=256, N=256, K=128)

    @kernel(name=name or "nvfp4_rne_fused_sc", target=target)
    def p(a: BF16[M, K], b: BF16[N, K], inv_s: F32.device_scalar, alpha: F32.scalar):
        y = (a @ b.T) * alpha
        return {"q": NVFP4_RNE(y, norm_const=inv_s)}
    return p


def _prog_nvfp4_rne_prepass(target: str = "sm_100f", *, name: str | None = None):
    M, N, K = dims(M=256, N=256, K=128)

    @kernel(name=name or "pre_nvfp4_rne", target=target)
    def p(a: BF16[M, K], b: BF16[N, K], inv_s: F32.device_scalar):
        acc = a @ b.T
        r = ex.block_rstd(ex.blocks(acc * acc, 128), eps=1e-6)
        y = acc * ex.spread(r)
        return {"q": NVFP4_RNE(y, norm_const=inv_s)}
    return p


def _prog_nvfp4_rne_probe(target: str = "sm_120a"):
    """Inject arbitrary FP32 values (incl. +Inf, -Inf, NaN, -0.0, tiny subnormals) via x_in * sgn."""
    M, N, K = dims(M=128, N=128, K=64)

    @kernel(name="nvfp4_rne_probe", target=target)
    def p(a: BF16[M, K], b: BF16[N, K], x_in: F32[M, N], sgn: F32[N], inv_s: F32.device_scalar):
        y = ((a @ b.T) + x_in) * sgn
        return {"q": NVFP4_RNE(y, norm_const=inv_s)}
    return p


def _prog_mx8_e5m2_row(target: str = "sm_120a", *, name: str | None = None):
    M, N, K = dims(M=256, N=256, K=128)

    @kernel(name=name or "mx8_e5m2_row", target=target)
    def p(a: BF16[M, K], b: BF16[N, K]):
        return {"q": MX8_E5M2(a @ b.T)}
    return p


def _prog_mx8_e5m2_col(target: str = "sm_120a", *, name: str | None = None):
    M, N, K = dims(M=256, N=256, K=128)

    @kernel(name=name or "mx8_e5m2_col", target=target)
    def p(a: BF16[M, K], b: BF16[N, K]):
        return {"q": MX8_E5M2.along(M)(a @ b.T)}
    return p


def _prog_mx8_e5m2_probe(target: str = "sm_120a"):
    M, N, K = dims(M=128, N=128, K=64)

    @kernel(name="mx8_e5m2_probe", target=target)
    def p(a: BF16[M, K], b: BF16[N, K], x_in: F32[M, N], sgn: F32[N]):
        y = ((a @ b.T) + x_in) * sgn
        return {"q": MX8_E5M2(y)}
    return p


def _prog_mx8_e5m2_compact_pairs(target: str = "sm_120a"):
    M, N2, K = dims(M=256, N2=256, K=128)

    @kernel(name="mx8_e5m2_cpairs", target=target)
    def p(a: MX8[M, K], b: MX8[N2, K], r: F32[M]):
        g0, u0 = ex.pairs(a @ b.T)
        g = g0 * r
        u = u0 * r
        o = round_to((g / (1.0 + ex.exp(-g))) * u, dt.bf16)
        return {
            "o": BF16.compact_pairs(o),
            "q": MX8_E5M2.compact_pairs(o),
        }
    return p


# --------------------------------------------------------------------------- 1. Oracle 9-case nv_rne contract
def test_oracle_nvfp4_rne_all_9_cases():
    fmt = F.FORMATS["nvfp4_rne"]
    nv_ceil = F.FORMATS["nvfp4"]

    # Case 1: Normal finite block -- RNE scale (NOT ceil), differs from NVFP4 ceil on non-exact scales
    # amax = 6.0 * 1.05 -> p = 1.05: E4M3 codes around 1.05 are 1.0 (0x38) and 1.125 (0x39).
    # RNE picks 1.0 (dist 0.05 < 0.075), ceil picks 1.125 (0x39).
    v1 = np.zeros((1, 16), dtype=np.float32)
    v1[0, 0] = 6.0 * 1.05
    v1[0, 1] = -3.0
    c1, s1 = fmt.quantise(v1, axis=1, norm_const=1.0)
    _, s1_ceil = nv_ceil.quantise(v1, axis=1)
    assert int(s1[0, 0]) == 0x38 and int(s1_ceil[0, 0]) == 0x39
    assert int(c1[0, 0]) == 0x7  # 6.3 / 1.0 saturates to +6 (0x7)
    assert int(c1[0, 1]) == (5 | 8)  # -3.0 / 1.0 = -3.0 -> 0xD

    # With norm_const = 2.0: p = (6.3 / 6) * 2.0 = 2.1 -> RNE E4M3 = 2.0 (0x40), rescale = 2.0 / 2.0 = 1.0
    c1_nc, s1_nc = fmt.quantise(v1, axis=1, norm_const=2.0)
    assert int(s1_nc[0, 0]) == 0x40
    assert np.array_equal(c1_nc, c1)

    # Case 2: Finite tiny subnormal underflow (< 6 * 2^-10 = 0.005859375 at nc=1.0) -> 0x00 NOT 0x7F
    v2 = np.full((1, 16), 0.004, dtype=np.float32)
    c2, s2 = fmt.quantise(v2, axis=1, norm_const=1.0)
    assert int(s2[0, 0]) == 0x00
    assert np.all(c2 == 0)

    # Case 3: All-zero block (with nc=1.0 and nc=0.0) -> 0x00, codes 0
    v3 = np.zeros((1, 16), dtype=np.float32)
    v3[0, 3] = np.float32(-0.0)
    for nc in (1.0, 2.5, 0.0):
        c3, s3 = fmt.quantise(v3, axis=1, norm_const=nc)
        assert int(s3[0, 0]) == 0x00 and np.all(c3 == 0)
    # Finite non-zero block with nc=0.0 -> p = 0.0 -> 0x00, codes 0
    c3b, s3b = fmt.quantise(v1, axis=1, norm_const=0.0)
    assert int(s3b[0, 0]) == 0x00 and np.all(c3b == 0)

    # Case 4: +Inf block with finite nc > 0 and finite nc / 448 -> 0x7E satfinite contract!
    v4 = np.zeros((1, 16), dtype=np.float32)
    v4[0, 0] = np.float32(np.inf)
    v4[0, 1] = np.float32(-np.inf)
    v4[0, 2] = np.float32(448.0)  # 448 * (2.0 / 448.0) = 2.0 -> code 4
    c4, s4 = fmt.quantise(v4, axis=1, norm_const=2.0)
    assert int(s4[0, 0]) == 0x7E
    assert int(c4[0, 0]) == 0x7   # +Inf -> +6
    assert int(c4[0, 1]) == 0xF   # -Inf -> -6
    assert int(c4[0, 2]) == 0x4   # 448 * (2 / 448) = 2.0 -> 0x4
    # Contrast with NVFP4 (rule="nv"): +Inf -> 0x7F and codes 0
    c4_nv, s4_nv = nv_ceil.quantise(v4, axis=1)
    assert int(s4_nv[0, 0]) == 0x7F and np.all(c4_nv == 0)

    # Case 5: +Inf block with nc = 0.0 -> 0x7F and codes 0
    c5, s5 = fmt.quantise(v4, axis=1, norm_const=0.0)
    assert int(s5[0, 0]) == 0x7F and np.all(c5 == 0)

    # Case 6: NaN in block (any nc) -> 0x7F and codes 0
    v6 = np.ones((1, 16), dtype=np.float32)
    v6[0, 7] = np.float32(np.nan)
    for nc in (1.0, 2.0, 0.0, -1.0, np.inf):
        c6, s6 = fmt.quantise(v6, axis=1, norm_const=nc)
        assert int(s6[0, 0]) == 0x7F and np.all(c6 == 0)

    # Case 7: nc < 0 on BOTH zero and non-zero blocks -> 0x7F and codes 0
    for v_blk in (v3, v1, v2):
        c7, s7 = fmt.quantise(v_blk, axis=1, norm_const=-1.0)
        assert int(s7[0, 0]) == 0x7F and np.all(c7 == 0)

    # Case 8: nc = +Inf / -Inf / NaN on BOTH zero and non-zero blocks -> 0x7F and codes 0
    for nc in (np.inf, -np.inf, np.nan):
        for v_blk in (v3, v1):
            c8, s8 = fmt.quantise(v_blk, axis=1, norm_const=nc)
            assert int(s8[0, 0]) == 0x7F and np.all(c8 == 0)

    # Case 9: nc / s_dec overflow -> 0x7F and codes 0
    # a = 1e-38, nc = 1e38 -> p = (1e-38 / 6) * 1e38 ~ 0.1667 -> s_dec = 0.15625 -> nc / s_dec = +Inf
    v9 = np.full((1, 16), 1e-38, dtype=np.float32)
    c9, s9 = fmt.quantise(v9, axis=1, norm_const=1e38)
    assert int(s9[0, 0]) == 0x7F and np.all(c9 == 0)

    # Extra oracle boundary checks: -0.0 norm_const, subnormal 1e-40 input, ultra-tiny nc, large-finite overflow
    c_neg0, s_neg0 = fmt.quantise(v1, axis=1, norm_const=np.float32(-0.0))
    assert int(s_neg0[0, 0]) == 0x00 and np.all(c_neg0 == 0)
    c_neg0_inf, s_neg0_inf = fmt.quantise(v4, axis=1, norm_const=np.float32(-0.0))
    assert int(s_neg0_inf[0, 0]) == 0x7F and np.all(c_neg0_inf == 0)

    v_sub = np.full((1, 16), np.float32(1e-40), dtype=np.float32)
    c_sub, s_sub = fmt.quantise(v_sub, axis=1, norm_const=1.0)
    assert int(s_sub[0, 0]) == 0x00 and np.all(c_sub == 0)

    # Large-finite product (1e38 * 1/6) * 1e10 overflows p to +Inf -> 0x7E satfinite when nc / 448 is finite
    v_huge = np.full((1, 16), np.float32(1e38), dtype=np.float32)
    v_huge[0, 1] = np.float32(-1e38)
    c_huge, s_huge = fmt.quantise(v_huge, axis=1, norm_const=np.float32(1e10))
    assert int(s_huge[0, 0]) == 0x7E
    assert int(c_huge[0, 0]) == 0x7 and int(c_huge[0, 1]) == 0xF

    # Ultra-tiny subnormal nc < 448 * 2^-150 on +Inf block: fl32(nc / 448.0) == 0.0 (finite) -> 0x7E
    c_tiny_nc, s_tiny_nc = fmt.quantise(v4, axis=1, norm_const=np.float32(1e-45))
    assert int(s_tiny_nc[0, 0]) == 0x7E
    assert int(c_tiny_nc[0, 2]) == 0x0  # 448.0 * 0.0 == 0.0


def test_oracle_graph_interp_and_bound_nvfp4_rne():
    p = _prog_nvfp4_rne_fused_scalar("sm_120a")
    assert interp.fmt_of(p.graph.decl("q")) is F.FORMATS["nvfp4_rne"]

    rng = np.random.default_rng(7)
    a = interp.round_bf16(rng.standard_normal((64, 64)).astype(np.float32))
    b = interp.round_bf16(rng.standard_normal((64, 64)).astype(np.float32))
    acc = (a @ b.T).astype(np.float32)
    nc = np.array([1.75], dtype=np.float32)
    alpha = 0.5
    given = {"a": a, "b": b, "inv_s": nc, "alpha": alpha}

    ex_out = eval_graph(p, given, "exact", acc=acc)
    want_c, want_s = F.FORMATS["nvfp4_rne"].quantise((acc * np.float32(alpha)).astype(np.float32), axis=1, norm_const=1.75)
    assert np.array_equal(ex_out["q"]["codes"], want_c)
    assert np.array_equal(ex_out["q"]["scales"], want_s)

    # Verify _verify/harness._bound handles nvfp4_rne + norm_const + subnormal floor
    from sleek.dsl._verify.harness import _bound
    over = _bound(p, {"q": ex_out["q"]}, given, None)
    assert over == {"q": 0}, over

    # Also test subnormal underflow block under _bound (must pass thanks to 6 * 2^-10 floor)
    p_id = _prog_nvfp4_rne_identity("sm_120a", with_nc=True)
    a_tiny = np.zeros((32, 64), dtype=np.float32)
    b_tiny = np.zeros((32, 64), dtype=np.float32)
    a_tiny[:, 0] = interp.round_bf16(np.full(32, 0.002, dtype=np.float32))
    b_tiny[:, 0] = np.float32(1.0)
    acc_tiny = (a_tiny @ b_tiny.T).astype(np.float32)
    given_tiny = {"a": a_tiny, "b": b_tiny, "inv_s": np.array([1.0], dtype=np.float32)}
    ex_tiny = eval_graph(p_id, given_tiny, "exact", acc=acc_tiny)
    assert np.all(ex_tiny["q"]["scales"] == 0x00)
    assert _bound(p_id, {"q": ex_tiny["q"]}, given_tiny, None) == {"q": 0}


# --------------------------------------------------------------------------- 2. Fail-loud guards & metadata
def test_norm_const_fail_loud_guards():
    M, N, K = dims(M=128, N=128, K=64)

    # NVFP4 (rule="nv") with norm_const -> EmitError("E-TYPE", hint="use NVFP4_RNE(..., norm_const=...)")
    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_nvfp4(a: BF16[M, K], b: BF16[N, K], inv_s: F32.device_scalar):
            return {"q": NVFP4(a @ b.T, norm_const=inv_s)}
    assert ei.value.code == "E-TYPE"
    assert "use NVFP4_RNE(..., norm_const=...)" in ei.value.fix

    # Spec.__call__ path: NVFP4[M, N](y, norm_const=inv_s) -> EmitError("E-TYPE")
    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_nvfp4_spec(a: BF16[M, K], b: BF16[N, K], inv_s: F32.device_scalar):
            return {"q": NVFP4[M, N](a @ b.T, norm_const=inv_s)}
    assert ei.value.code == "E-TYPE"
    assert "use NVFP4_RNE(..., norm_const=...)" in ei.value.fix

    # Proxy expression norm_const (must raise E-TYPE, never E-EXPR-BOOL!)
    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_proxy_nc(a: BF16[M, K], b: BF16[N, K], inv_s: F32.device_scalar):
            return {"q": NVFP4_RNE(a @ b.T, norm_const=inv_s * 2.0)}
    assert ei.value.code == "E-TYPE"

    # Falsy / literal norm_const values (must trigger `is not None` check -> E-TYPE!)
    for bad_lit in (0, 0.0, False, "", 1.5):
        def _make_bad_lit(lit):
            @kernel
            def bad_lit_nc(a: BF16[M, K], b: BF16[N, K]):
                return {"q": NVFP4_RNE(a @ b.T, norm_const=lit)}
            return bad_lit_nc
        with pytest.raises(EmitError) as ei:
            _make_bad_lit(bad_lit)
        assert ei.value.code == "E-TYPE", bad_lit

    # Host by-value F32.scalar (not device_scalar) -> E-TYPE
    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_host_scalar(a: BF16[M, K], b: BF16[N, K], alpha: F32.scalar):
            return {"q": NVFP4_RNE(a @ b.T, norm_const=alpha)}
    assert ei.value.code == "E-TYPE"

    # Non-existent param name string -> E-TYPE
    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_missing_str(a: BF16[M, K], b: BF16[N, K]):
            return {"q": NVFP4_RNE(a @ b.T, norm_const="no_such_param")}
    assert ei.value.code == "E-TYPE"

    # Dense Spec.__call__ with norm_const -> E-TYPE
    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_bf16_nc(a: BF16[M, K], b: BF16[N, K], inv_s: F32.device_scalar):
            return {"y": BF16[M, N](a @ b.T, norm_const=inv_s)}
    assert ei.value.code == "E-TYPE"

    # NVFP4_RNE.compact_pairs with and without norm_const, and NVFP4.compact_pairs -> E-TYPE
    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_cp_nc(a: BF16[M, K], b: BF16[N, K], inv_s: F32.device_scalar):
            g0, u0 = ex.pairs(a @ b.T)
            return {"q": NVFP4_RNE.compact_pairs(g0 * u0, norm_const=inv_s)}
    assert ei.value.code == "E-TYPE"

    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_cp_nvfp4_rne(a: BF16[M, K], b: BF16[N, K]):
            g0, u0 = ex.pairs(a @ b.T)
            return {"q": NVFP4_RNE.compact_pairs(g0 * u0)}
    assert ei.value.code == "E-TYPE"

    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_cp_nvfp4(a: BF16[M, K], b: BF16[N, K]):
            g0, u0 = ex.pairs(a @ b.T)
            return {"q": NVFP4.compact_pairs(g0 * u0)}
    assert ei.value.code == "E-TYPE"

    # Free program with norm_const -> E-TYPE
    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_free_nc(x: BF16[M, N], inv_s: F32.device_scalar):
            return {"q": MX8[M, N](x, norm_const=inv_s)}
    assert ei.value.code == "E-TYPE"

    # QFmt defensive guards
    cgv = GraphValue("q", ValueType(dt.e2m1, ("M", "N"), major="N"), "output")
    sgv_ok = GraphValue("q_sf", ValueType(dt.e4m3, ("M", "N"), major="N", vec=16), "output", kind="scale", of="q", along="N")
    sgv_flat = GraphValue("q_sf", ValueType(dt.e4m3, ("M", "N"), major="N", vec=16), "output", kind="scale", of="q", along="N", sf_layout="flat_2d")
    with pytest.raises(EmitError) as ei:
        QFmt(cgv, sgv_flat, rule="nv_rne")
    assert ei.value.code == "E-QUANT-SCALES"
    with pytest.raises(EmitError) as ei:
        QFmt(cgv, sgv_ok, rule="nv", norm_const="inv_s")
    assert ei.value.code == "E-TYPE"


@pytest.mark.parametrize("target", ["sm_120a", "sm_100f", "sm_103f", "sm_107f"])
def test_fp4_4bit_orientation_guards(target):
    M, N, K = dims(M=256, N=256, K=128)

    @kernel(target=target)
    def bad_nvfp4_rne_m_major(a: BF16[M, K], b: BF16[N, K]):
        return {"q": NVFP4_RNE[M, N].major(M)(a @ b.T)}

    @kernel(target=target)
    def bad_nvfp4_rne_along_n_major_m(a: BF16[M, K], b: BF16[N, K]):
        return {"q": NVFP4_RNE.along(N)[M, N].major(M)(a @ b.T)}

    @kernel(target=target)
    def bad_mxfp4_m_major(a: BF16[M, K], b: BF16[N, K]):
        return {"q": MXFP4[M, N].major(M)(a @ b.T)}

    @kernel(target=target)
    def bad_nvfp4_along_m(a: BF16[M, K], b: BF16[N, K]):
        return {"q": NVFP4.along(M)(a @ b.T)}

    for prog in (bad_nvfp4_rne_m_major, bad_nvfp4_rne_along_n_major_m, bad_mxfp4_m_major, bad_nvfp4_along_m):
        with pytest.raises(EmitError) as ei:
            make_plan(prog)
        assert ei.value.code == "E-QUANT-VIA", (prog.name, target, ei.value)


def test_mx8_e5m2_row_and_flat_2d_guards():
    M, C = dims(M=128, C=256)
    K = dims(K=128)

    # MX8_E5M2 on fam == "row" -> E-BLOCK
    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_row_e5m2(x: BF16[M, C]):
            m = ex.mean(f32(x), axis=-1)
            y = round_to(f32(x) - m, dt.bf16)
            return {"q": MX8_E5M2(y)}
    assert ei.value.code == "E-BLOCK"

    # flat_2d on fam == "row" -> E-BLOCK
    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_row_flat(x: BF16[M, C]):
            m = ex.mean(f32(x), axis=-1)
            y = round_to(f32(x) - m, dt.bf16)
            return {"q": MX8.flat()(y)}
    assert ei.value.code == "E-BLOCK"

    # flat_2d on fam == "map" col image -> E-BLOCK
    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_col_flat(x: BF16[M, C]):
            return {"q": MX8.flat().along(M)(x)}
    assert ei.value.code == "E-BLOCK"

    # flat_2d on fam == "map" dual image -> E-BLOCK
    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_dual_flat(x: BF16[M, C]):
            return {"qr": MX8.flat().along(C)(x), "qc": MX8.along(M)(x)}
    assert ei.value.code == "E-BLOCK"

    # flat_2d on GEMM -> E-QUANT-SCALES on both sm_120a and sm_100f
    for tgt in ("sm_120a", "sm_100f"):
        @kernel(target=tgt)
        def bad_gemm_flat(a: BF16[M, K], b: BF16[C, K]):
            return {"q": MX8.flat()(a @ b.T)}
        with pytest.raises(EmitError) as ei:
            make_plan(bad_gemm_flat)
        assert ei.value.code == "E-QUANT-SCALES"

    # Single-orientation row-blocked flat_2d on fam == "map" IS allowed!
    @kernel
    def ok_map_flat(x: BF16[M, C]):
        return {"q": MX8.flat()(x)}
    pl = make_plan(ok_map_flat)
    assert pl["family"] == "map"


def test_storespec_field_order_and_hashes_and_explain():
    M, H, T = dims(M=128, H=64, T=1)
    ev = F32[H].even("v")
    od = F32[H].odd("v")
    tot = F32[T].total("v")
    assert (ev.column, ev.parity, ev.total, ev.norm_const) == (-1, 0, False, "")
    assert (od.column, od.parity, od.total, od.norm_const) == (-1, 1, False, "")
    assert (tot.column, tot.parity, tot.total, tot.norm_const) == (-1, -1, True, "")

    # Hashes distinguish NVFP4 vs NVFP4_RNE vs NVFP4_RNE(..., norm_const=inv_s)
    M2, N2, K2 = dims(M2=256, N2=256, K2=128)
    @kernel(name="h_nv")
    def p_nv(a: BF16[M2, K2], b: BF16[N2, K2]):
        return {"q": NVFP4(a @ b.T)}

    @kernel(name="h_nv_rne")
    def p_rne(a: BF16[M2, K2], b: BF16[N2, K2]):
        return {"q": NVFP4_RNE(a @ b.T)}

    @kernel(name="h_nv_rne_nc")
    def p_rne_nc(a: BF16[M2, K2], b: BF16[N2, K2], inv_s: F32.device_scalar):
        return {"q": NVFP4_RNE(a @ b.T, norm_const=inv_s)}

    assert len({p_nv.core_hash(), p_rne.core_hash(), p_rne_nc.core_hash()}) == 3
    assert len({p_nv.graph.structural_hash(), p_rne.graph.structural_hash(), p_rne_nc.graph.structural_hash()}) == 3
    assert "norm_const=inv_s" in p_rne_nc.core_text()
    assert "rule='nv_rne'" in p_rne.graph.canonical_text()
    assert "rule=" not in p_nv.graph.canonical_text()

    # explain() mentions nv_rne / e5m2 rules
    exp_nc = explain(p_rne_nc)
    assert "cvt.rn.satfinite.e4m3(amax * fl32(1/6) * inv_s)" in exp_nc
    assert "0x7E satfinite" in exp_nc

    p_e5 = _prog_mx8_e5m2_row("sm_120a")
    exp_e5 = explain(p_e5)
    assert "1/57344" in exp_e5 and "e5m2" in exp_e5 and "+FLT_MAX" in exp_e5


def test_codegen_invariants_sm120_and_sm100():
    # 1. sm_120a example_args emits from_dlpack(torch.ones(1, dtype=torch.float32), assumed_align=4) for dscalar
    p120 = _prog_nvfp4_rne_fused_scalar("sm_120a")
    mod120 = artefacts(p120, check_lock=False).module
    assert "from_dlpack(torch.ones(1, dtype=torch.float32), assumed_align=4),  # inv_s" in mod120
    assert "0.0,  # alpha" in mod120
    assert "s_dv_inv_s = self.vals.p_inv_s[cutlass.Int32(0)]" in mod120

    # 2. sm_100f %param0 slot resolution when inv_s is declared BEFORE alpha (host scalar hoisted to s_sc_*)
    p100 = _prog_nvfp4_rne_fused_scalar("sm_100f")
    mod100 = artefacts(p100, check_lock=False).module
    assert "def epi_value_0(acc_vec, s_alpha):" in mod100
    assert "s_dv_inv_s = inv_s[cutlass.Int32(0)]" in mod100
    assert "s_sc_alpha = cutlass.Float32(alpha)" in mod100
    assert "epi_value_0(acc_vec, s_sc_alpha)" in mod100
    assert "((sn) * 32" in mod100 or "(sn) * 32" in mod100

    # 3. MX8_E5M2.compact_pairs uses fast_shuffle (2 KiB SMEM matching plan/sm12x_gemm.py:697)
    p_cp = _prog_mx8_e5m2_compact_pairs("sm_120a")
    pl_cp = make_plan(p_cp)
    _, _, _, _, _, _, sinks = lower(p_cp, pl_cp)
    pq = next(s for s in sinks if type(s).__name__ == "PairQuantL")
    assert pq.fast_shuffle is True
    assert pq.fmt.is_e5m2 is True
    assert pq.fmt.max_kw == ", nan=False"
    mod_cp = emit(p_cp, pl_cp)
    assert "0x7F7FFFFF" in mod_cp and "nan=False" in mod_cp and "Float8E5M2" in mod_cp

    # 4. sm_100f prepass (block_rstd) + NVFP4_RNE uses parenthesized ({sn_expr}) without bare `sn *`
    p_pre = _prog_nvfp4_rne_prepass("sm_100f")
    mod_pre = artefacts(p_pre, check_lock=False).module
    assert "((gb * 4 + sb)) * 32 + 16 * _sub" in mod_pre
    assert "((gb * 4 + sb)) * 2 + _sub" in mod_pre
    assert "sn * 32" not in mod_pre


def test_redteam_pass1_pair_chain_shadow_and_multi_output_guards():
    from sleek.dsl._core.emit.sinks._reduce import PairQuantL
    from sleek.dsl._core.graph.nodes import QuantiseOp

    M, N, K = dims(M=256, N=256, K=128)

    # (a) Block-scaled .paired and 4-bit .compact_pairs rejected uniformly (both _PairStoreType and indexed Spec)
    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_nvfp4_rne_paired_nc(a: BF16[M, K], b: BF16[N, K], inv_s: F32.device_scalar):
            acc = a @ b.T
            return {"q": NVFP4_RNE.paired(ex.pack_pairs(acc, acc), norm_const=inv_s)}
    assert ei.value.code == "E-TYPE" and ".paired does not support norm_const" in str(ei.value)

    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_nvfp4_rne_paired(a: BF16[M, K], b: BF16[N, K]):
            acc = a @ b.T
            return {"q": NVFP4_RNE.paired(ex.pack_pairs(acc, acc))}
    assert ei.value.code == "E-TYPE" and ".paired" in str(ei.value)

    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_mx8_paired(a: BF16[M, K], b: BF16[N, K]):
            acc = a @ b.T
            return {"q": MX8.paired(ex.pack_pairs(acc, acc))}
    assert ei.value.code == "E-TYPE" and ".paired" in str(ei.value)

    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_mx8_paired_spec(a: BF16[M, K], b: BF16[N, K]):
            acc = a @ b.T
            return {"q": MX8.paired[M, N](ex.pack_pairs(acc, acc))}
    assert ei.value.code == "E-TYPE" and ".paired" in str(ei.value)

    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_mxfp4_cp(a: BF16[M, K], b: BF16[N, K]):
            g0, u0 = ex.pairs(a @ b.T)
            return {"q": MXFP4.compact_pairs(g0 * u0)}
    assert ei.value.code == "E-TYPE" and ".compact_pairs" in str(ei.value)

    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_mxfp4_cp_spec(a: BF16[M, K], b: BF16[N, K]):
            g0, u0 = ex.pairs(a @ b.T)
            return {"q": MXFP4.compact_pairs[M, N](g0 * u0)}
    assert ei.value.code == "E-TYPE" and ".compact_pairs" in str(ei.value)

    # Defensive PairQuantL & checks.check_program guards on 4-bit or non-compact pair_mode
    from sleek.dsl._core import checks as _checks
    from sleek.dsl._core.base import TARGETS as _TARGETS
    from sleek.dsl._core.plan.core import _product_check_view

    cgv4 = GraphValue("q", ValueType(dt.e2m1, ("M", "N"), major="N"), "output")
    sgv4 = GraphValue("q_sf", ValueType(dt.e4m3, ("M", "N"), major="N", vec=16), "output", kind="scale", of="q", along="N")
    q_bad4 = QuantiseOp(op_id="q0", source="v0", out_codes="q", out_scales="q_sf", axis="N", vec=16, pair_mode="compact", rule="nv_rne")
    with pytest.raises(EmitError) as ei:
        PairQuantL(q_bad4, cgv4, sgv4, None, {"atom_layout": (2, 2, 1), "tile_mnk": (128, 128, 64)}, None)
    assert ei.value.code == "E-QUANT-VIA"

    # checks.check_program rejects hand-crafted 4-bit compact and 8-bit expand QuantiseOps
    p_base4 = _prog_nvfp4_rne_identity("sm_120a", with_nc=False)
    cv4 = _product_check_view(p_base4.graph, _TARGETS["sm_120a"])
    cv4.quantizes()[0].pair_mode = "compact"
    with pytest.raises(EmitError) as ei:
        _checks.check_program(cv4, _TARGETS["sm_120a"])
    assert ei.value.code == "E-QUANT-VIA"

    p_base8 = _prog_mx8_e5m2_row("sm_120a")
    cv8 = _product_check_view(p_base8.graph, _TARGETS["sm_120a"])
    cv8.quantizes()[0].pair_mode = "expand"
    with pytest.raises(EmitError) as ei:
        _checks.check_program(cv8, _TARGETS["sm_120a"])
    assert ei.value.code == "E-QUANT-VIA"

    # build_product_graph rejects unknown/non-block norm_consts keys
    from sleek.dsl._core import expr as _expr
    from sleek.dsl._core.graph.product import build_product_graph
    from sleek.dsl._core.lang import Tensor, Value
    t_a = Tensor("a", BF16[M, K], "input", None)
    t_b = Tensor("b", BF16[N, K], "input", None)
    t_c = Tensor("c", BF16[M, N], "output", None)
    t_s = Tensor("inv_s", F32.device_scalar, "input", None)
    v_acc = Value("v0", _expr.Node("in", (), dt.f32, "full", (0, "acc"), None), (), None)
    for bad_key in ("no_such_out", "c"):
        with pytest.raises(EmitError) as ei:
            build_product_graph(
                name="bad_nc_key", target="sm_120a", where=None, dim_list=[M, N, K],
                tensors=[t_a, t_b, t_s, t_c], a_tensor=t_a, b_tensor=t_b, matmul_where=None,
                chain=None, epi_inputs=(), values_dict={"v0": v_acc}, stores=[(v_acc, t_c, None)],
                taps=[], blockreds=[], picks=[], inplace_pairs=[], pins_list=[],
                norm_consts={bad_key: "inv_s"},
            )
        assert ei.value.code == "E-TYPE" and "norm_const" in str(ei.value)

    # (b) sm_100f scalar param named `p` / `s0` / `r_raw` is NOT shadowed by nv_rne locals
    @kernel(name="shadow_p_sm100f", target="sm_100f")
    def k_shadow(a: BF16[M, K], b: BF16[N, K], p: F32.scalar, s0: F32.scalar, inv_s: F32.device_scalar):
        return {"q": NVFP4_RNE((a @ b.T) * p + s0, norm_const=inv_s)}
    mod_sh = artefacts(k_shadow, check_lock=False).module
    assert "s_sc_p = cutlass.Float32(p)" in mod_sh
    assert "s_sc_s0 = cutlass.Float32(s0)" in mod_sh
    assert "_q_p = " in mod_sh and "_q_s0 = " in mod_sh
    assert "\n                p = " not in mod_sh and "\n                s0 = " not in mod_sh
    assert "epi_value_0(acc_vec, s_sc_p, s_sc_s0)" in mod_sh

    # (c) Chained GEMM with norm_const rejected with E-TYPE (no StopIteration)
    L_m, L_s, L_d = dims(L_m=256, L_s=256, L_d=128)
    with pytest.raises(EmitError) as ei:
        @kernel(target="sm_100f")
        def bad_chain_nc(q: BF16[L_m, L_d], k: BF16[L_s, L_d], v: BF16[L_s, L_d], inv_s: F32.device_scalar):
            p_mid = round_to(ex.max(q @ k.T, 0.0), dt.bf16)
            return {"o": NVFP4_RNE(p_mid @ v, norm_const=inv_s)}
    assert ei.value.code == "E-TYPE" and "chained GEMM" in str(ei.value)

    # (d) Multi-output NVFP4_RNE (same norm_const, distinct s1/s2, and norm_const reused in epilogue arithmetic)
    for tgt in ("sm_120a", "sm_100f"):
        @kernel(name=f"multi_same_{tgt}", target=tgt)
        def p_same(a: BF16[M, K], b: BF16[N, K], inv_s: F32.device_scalar):
            acc = a @ b.T
            return {
                "q1": NVFP4_RNE(acc, norm_const=inv_s),
                "q2": NVFP4_RNE(acc * inv_s, norm_const=inv_s),
            }
        m_same = artefacts(p_same, check_lock=False).module
        assert "s_dv_inv_s =" in m_same

        @kernel(name=f"multi_dist_{tgt}", target=tgt)
        def p_dist(a: BF16[M, K], b: BF16[N, K], s1: F32.device_scalar, s2: F32.device_scalar):
            acc = a @ b.T
            return {
                "q1": NVFP4_RNE(acc, norm_const=s1),
                "q2": NVFP4_RNE(acc + 1.0, norm_const=s2),
            }
        m_dist = artefacts(p_dist, check_lock=False).module
        assert "s_dv_s1 =" in m_dist and "s_dv_s2 =" in m_dist

    # Verify oracle eval_graph + _bound on multi-output + epilogue-reused norm_const
    from sleek.dsl._verify.harness import _bound
    rng = np.random.default_rng(19)
    a_np = interp.round_bf16(rng.standard_normal((64, 64)).astype(np.float32))
    b_np = interp.round_bf16(rng.standard_normal((64, 64)).astype(np.float32))
    acc_np = (a_np @ b_np.T).astype(np.float32)
    given = {"a": a_np, "b": b_np, "inv_s": np.array([1.5], dtype=np.float32)}
    ex_same = eval_graph(p_same, given, "exact", acc=acc_np)
    w1_c, w1_s = F.FORMATS["nvfp4_rne"].quantise(acc_np, axis=1, norm_const=1.5)
    w2_c, w2_s = F.FORMATS["nvfp4_rne"].quantise((acc_np * np.float32(1.5)).astype(np.float32), axis=1, norm_const=1.5)
    assert np.array_equal(ex_same["q1"]["codes"], w1_c) and np.array_equal(ex_same["q1"]["scales"], w1_s)
    assert np.array_equal(ex_same["q2"]["codes"], w2_c) and np.array_equal(ex_same["q2"]["scales"], w2_s)
    assert _bound(p_same, ex_same, given, None) == {"q1": 0, "q2": 0}


def test_redteam_pass2_i32_scalar_collisions_and_compact_pairs_guards():
    from sleek.dsl._core import checks as _checks
    from sleek.dsl._core.base import TARGETS as _TARGETS
    from sleek.dsl._core.emit.sinks._reduce import PairQuantL
    from sleek.dsl._core.graph.nodes import QuantiseOp
    from sleek.dsl._core.plan.core import _product_check_view

    M, N, K = dims(M=256, N=256, K=128)

    # 1. [HIGH #1] I32.scalar comparison in sm_100f GEMM epilogue preserves cutlass.Int32 (NOT Float32!)
    @kernel(name="i32_sc_sm100f", target="sm_100f")
    def k_i32(a: BF16[M, K], b: BF16[N, K], ids: I32[M], flag: I32.scalar):
        acc = a @ b.T
        return {"c": BF16(ex.where(ids == flag, acc, 0.0))}
    mod_i32 = artefacts(k_i32, check_lock=False).module
    assert "s_sc_flag = cutlass.Int32(flag)" in mod_i32
    assert "cutlass.Float32(flag)" not in mod_i32
    assert "s_sc_flag)" in mod_i32

    # 2. [HIGH #2] Collision-free host/device scalar hoisting on sm_100f:
    # 2a. (p: F32.scalar, s_sc_p: F32.scalar)
    @kernel(name="col_sc_sc_sm100f", target="sm_100f")
    def k_col1(a: BF16[M, K], b: BF16[N, K], p: F32.scalar, s_sc_p: F32.scalar, inv_s: F32.device_scalar):
        return {"q": NVFP4_RNE((a @ b.T) * p + s_sc_p, norm_const=inv_s)}
    m_col1 = artefacts(k_col1, check_lock=False).module
    assert "_slk_sc_p = cutlass.Float32(p)" in m_col1
    assert "s_sc_s_sc_p = cutlass.Float32(s_sc_p)" in m_col1
    assert "\n                s_sc_p = " not in m_col1
    assert "epi_value_0(acc_vec, _slk_sc_p, s_sc_s_sc_p)" in m_col1

    # 2b. (p: F32.scalar, s_sc_p: F32[M]) -- 1D tensor param named s_sc_p is NOT clobbered
    @kernel(name="col_sc_1d_sm100f", target="sm_100f")
    def k_col2(a: BF16[M, K], b: BF16[N, K], p: F32.scalar, s_sc_p: F32[M], inv_s: F32.device_scalar):
        return {"q": NVFP4_RNE((a @ b.T) * p + s_sc_p, norm_const=inv_s)}
    m_col2 = artefacts(k_col2, check_lock=False).module
    assert "_slk_sc_p = cutlass.Float32(p)" in m_col2
    assert "ext_s_sc_p = cute.size(s_sc_p, mode=[0])" in m_col2
    assert "\n                s_sc_p = " not in m_col2
    assert "_slk_sc_p)" in m_col2

    # 2c. (p: F32.device_scalar, s_dv_p: F32.device_scalar) -- dscalar param named s_dv_p is NOT clobbered
    @kernel(name="col_dv_dv_sm100f", target="sm_100f")
    def k_col3(a: BF16[M, K], b: BF16[N, K], p: F32.device_scalar, s_dv_p: F32.device_scalar):
        acc = a @ b.T
        return {
            "q1": NVFP4_RNE(acc, norm_const=p),
            "q2": NVFP4_RNE(acc * s_dv_p, norm_const=s_dv_p),
        }
    m_col3 = artefacts(k_col3, check_lock=False).module
    assert "_slk_dv_p = p[cutlass.Int32(0)]" in m_col3
    assert "s_dv_s_dv_p = s_dv_p[cutlass.Int32(0)]" in m_col3
    assert "\n                s_dv_p = " not in m_col3
    assert "_slk_dv_p" in m_col3 and "s_dv_s_dv_p" in m_col3

    # 3. [MEDIUM #1] Column-blocked .compact_pairs rejected at mathform, checks, and PairQuantL
    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_col_cp(a: BF16[M, K], b: BF16[N, K]):
            g0, u0 = ex.pairs(a @ b.T)
            return {"q": MX8_E5M2.along(M).compact_pairs(g0 * u0)}
    assert ei.value.code == "E-QUANT-VIA"

    # Defensive checks.py + PairQuantL rejection on column-blocked 8-bit compact_pairs
    p_col8 = _prog_mx8_e5m2_col("sm_120a")
    cv_col8 = _product_check_view(p_col8.graph, _TARGETS["sm_120a"])
    cv_col8.quantizes()[0].pair_mode = "compact"
    with pytest.raises(EmitError) as ei:
        _checks.check_program(cv_col8, _TARGETS["sm_120a"])
    assert ei.value.code == "E-QUANT-VIA"

    cgv8 = GraphValue("q", ValueType(dt.e5m2, ("M", "N"), major="N"), "output")
    sgv8_col = GraphValue("q_sf", ValueType(dt.e8m0, ("M", "N"), major="M", vec=32), "output", kind="scale", of="q", along="M")
    q_col_cp = QuantiseOp(op_id="q0", source="v0", out_codes="q", out_scales="q_sf", axis="M", vec=32, pair_mode="compact", rule="mx")
    with pytest.raises(EmitError) as ei:
        PairQuantL(q_col_cp, cgv8, sgv8_col, None, {"atom_layout": (2, 2, 1), "tile_mnk": (128, 128, 64)}, None)
    assert ei.value.code == "E-QUANT-VIA"

    # 4. [MEDIUM #2] Indexed MX8.compact_pairs[M, N](non_pair) raises E-EXPR-PAIR
    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_indexed_cp_nonpair(a: BF16[M, K], b: BF16[N, K]):
            return {"q": MX8.compact_pairs[M, N](a @ b.T)}
    assert ei.value.code == "E-EXPR-PAIR"

    # 5. [MINOR #1] Indexed MX8.compact_pairs[M, N](y, norm_const=inv_s) reports norm_const + .compact_pairs message
    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_indexed_cp_nc(a: BF16[M, K], b: BF16[N, K], inv_s: F32.device_scalar):
            g0, u0 = ex.pairs(a @ b.T)
            return {"q": MX8.compact_pairs[M, N](g0 * u0, norm_const=inv_s)}
    assert ei.value.code == "E-TYPE" and "norm_const='inv_s' is not supported with .compact_pairs" in str(ei.value)

    # 6. [MINOR #2] QFmt rejects norm_const on non-NVFP4 format even if rule="nv_rne" is passed directly
    sgv8_row = GraphValue("q_sf", ValueType(dt.e8m0, ("M", "N"), major="N", vec=32), "output", kind="scale", of="q", along="N")
    with pytest.raises(EmitError) as ei:
        QFmt(cgv8, sgv8_row, rule="nv_rne", norm_const="inv_s")
    assert ei.value.code == "E-TYPE"


def test_redteam_pass3_spec_major_preserves_metadata_and_sm12x_i32_scalar():
    M, N, K, G = dims(M=256, N=256, K=128, G=4)

    # 1. [HIGH #1] Spec.major() preserves pair_mode, batch, seg, gather, per, device
    assert BF16[M, N].paired().major(M).pair_mode == "expand"
    assert F16[M, N].batched(G).major(M).batch == G
    assert MX8.compact_pairs[M, N].major(M).pair_mode == "compact"

    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_cp_major_m_pair(a: BF16[M, K], b: BF16[N, K]):
            g0, u0 = ex.pairs(a @ b.T)
            return {"q": MX8.compact_pairs[M, N].major(M)(g0 * u0)}
    assert ei.value.code == "E-QUANT-VIA"

    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_cp_major_m_nonpair(a: BF16[M, K], b: BF16[N, K]):
            return {"q": MX8.compact_pairs[M, N].major(M)(a @ b.T)}
    assert ei.value.code == "E-QUANT-VIA"

    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_cp_along_n_major_m(a: BF16[M, K], b: BF16[N, K]):
            g0, u0 = ex.pairs(a @ b.T)
            return {"q": MX8.along(N).compact_pairs[M, N].major(M)(g0 * u0)}
    assert ei.value.code == "E-QUANT-VIA"

    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_nvfp4_rne_cp_major_m_nc(a: BF16[M, K], b: BF16[N, K], inv_s: F32.device_scalar):
            return {"q": NVFP4_RNE.compact_pairs[M, N].major(M)(a @ b.T, norm_const=inv_s)}
    assert ei.value.code == "E-TYPE"

    # 2. [OPTIONAL MEDIUM] sm_120a I32.scalar preserves cutlass.Int32 in ValuesL & 0 in example_args
    @kernel(name="i32_sc_sm120a", target="sm_120a")
    def k_i32_120(a: BF16[M, K], b: BF16[N, K], ids: I32[M], flag: I32.scalar):
        return {"c": BF16(ex.where(ids == flag, a @ b.T, 0.0))}
    mod_i32_120 = artefacts(k_i32_120, check_lock=False).module
    assert "p_flag: cutlass.Int32" in mod_i32_120
    assert "0,  # flag:" in mod_i32_120


# --------------------------------------------------------------------------- 3. 5-target CPU compile + 0 B spills
def _compile_and_audit_subprocess(prog_factory_expr: str, target: str, out_dir: Path) -> dict:
    """Compile a program in a fresh subprocess (clean CUTE_DSL_DUMP_DIR) and run fence_lint, pdl_lint, ptxas -v."""
    script = f"""
import glob, json, os, subprocess, sys
from sleek.dsl._device.compile import build, fingerprint_and_lint, ptx_files
from sleek.ptx import find_ptxas, parse_ptxas_verbose
import tests.dsl.test_blockscaled_epilogue_wave5b as m

prog = {prog_factory_expr}
out_dir = {str(out_dir)!r}
os.makedirs(out_dir, exist_ok=True)
meta = build(prog, out_dir, check_lock=False)
ptxs = ptx_files(out_dir, prog.name)
assert ptxs, f"no PTX dumped for {{prog.name}} on {{prog.target}}"
fl = fingerprint_and_lint(out_dir, prog.name)
ptxas_bin = find_ptxas()
spills = []
for ptx in ptxs:
    r = subprocess.run([ptxas_bin, "-arch={target}", "-v", ptx, "-o", os.devnull], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    st = parse_ptxas_verbose(r.stderr)
    spills.append(st)
print("AUDIT_JSON:" + json.dumps({{
    "name": prog.name,
    "target": prog.target,
    "lint": fl["lint"],
    "pdl_lint": fl["pdl_lint"],
    "expected_ptx_match": fl.get("tcgen05", {{}}).get("expected_ptx_match", True),
    "spills": spills,
    "ptx_count": len(ptxs),
}}))
"""
    from sleek.dsl._device.compile import compile_subprocess_env
    env = compile_subprocess_env(target)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2]) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env)
    assert r.returncode == 0, f"compile failed ({target}):\nSTDOUT:\n{r.stdout[-2000:]}\nSTDERR:\n{r.stderr[-2000:]}"
    line = next(ln for ln in reversed(r.stdout.splitlines()) if ln.startswith("AUDIT_JSON:"))
    return json.loads(line[len("AUDIT_JSON:"):])


def _assert_clean_audit(res: dict, tag: str) -> None:
    assert res["lint"] == "pass", (tag, res)
    assert res["pdl_lint"] != "fail", (tag, res)
    assert res["expected_ptx_match"] is True, (tag, res)
    for st in res["spills"]:
        assert st["stack_bytes"] == 0 and st["spill_stores"] == 0 and st["spill_loads"] == 0, (tag, st)


@pytest.mark.compile
@pytest.mark.parametrize("target", ALL_5_TARGETS)
def test_5target_compile_nvfp4_rne_norm_const_zero_spills(target, tmp_path):
    res = _compile_and_audit_subprocess(
        f"m._prog_nvfp4_rne_identity({target!r}, with_nc=True, name='nvfp4_rne_id_{target}')",
        target,
        tmp_path,
    )
    _assert_clean_audit(res, f"nvfp4_rne_id_{target}")


@pytest.mark.compile
@pytest.mark.parametrize("target", ["sm_120a", "sm_100f"])
def test_compile_nvfp4_rne_fused_scalar_zero_spills(target, tmp_path):
    res = _compile_and_audit_subprocess(
        f"m._prog_nvfp4_rne_fused_scalar({target!r}, name='nvfp4_rne_fs_{target}')",
        target,
        tmp_path,
    )
    _assert_clean_audit(res, f"nvfp4_rne_fs_{target}")


@pytest.mark.compile
def test_compile_nvfp4_rne_prepass_sm100f_zero_spills(tmp_path):
    res = _compile_and_audit_subprocess(
        "m._prog_nvfp4_rne_prepass('sm_100f', name='nvfp4_rne_pre_sm_100f')",
        "sm_100f",
        tmp_path,
    )
    _assert_clean_audit(res, "nvfp4_rne_pre_sm_100f")


@pytest.mark.compile
@pytest.mark.parametrize("target", ALL_5_TARGETS)
def test_5target_compile_mx8_e5m2_zero_spills(target, tmp_path):
    res = _compile_and_audit_subprocess(
        f"m._prog_mx8_e5m2_row({target!r}, name='mx8_e5m2_r_{target}')",
        target,
        tmp_path,
    )
    _assert_clean_audit(res, f"mx8_e5m2_r_{target}")


@pytest.mark.compile
@pytest.mark.parametrize("target", ["sm_120a", "sm_100f"])
def test_compile_mx8_e5m2_col_and_compact_pairs_zero_spills(target, tmp_path):
    for expr_s in (
        f"m._prog_mx8_e5m2_col({target!r}, name='mx8_e5m2_c_{target}')",
        f"m._prog_mx8_e5m2_compact_pairs({target!r})",
    ):
        res = _compile_and_audit_subprocess(expr_s, target, tmp_path)
        _assert_clean_audit(res, f"{target}:{expr_s}")


@pytest.mark.compile
def test_example_args_frontend_next_smoke_sm120(tmp_path):
    """Verify emitted example_args() compiles cleanly under cute.compile[cute.FrontendNext] with dscalar."""
    pytest.importorskip("torch")
    import cuda.bindings.driver as cuda_driver
    import cutlass.cute as cute

    for prog in (
        _prog_nvfp4_rne_identity("sm_120a", with_nc=True, name="ex_id_nc"),
        _prog_nvfp4_rne_fused_scalar("sm_120a", name="ex_fs_nc"),
    ):
        art = artefacts(prog, check_lock=False)
        mod_path = tmp_path / f"{prog.name}.py"
        mod_path.write_text(art.module, encoding="utf-8")
        ns: dict = {}
        exec(compile(art.module, str(mod_path), "exec"), ns)
        host_fn = ns["make_kernel"]()
        args = ns["example_args"](256, 256, 128)
        mac = ns["MAX_ACTIVE_CLUSTERS"]
        compiled = cute.compile[cute.FrontendNext](host_fn, *args, mac, cuda_driver.CUstream(0))
        assert compiled is not None


# --------------------------------------------------------------------------- 4. Live sm_120a GPU verification
def _build_in_subproc(prog_expr: str, out_dir: Path, *, also_sibling: bool = False) -> None:
    from sleek.dsl._device.compile import compile_subprocess_env
    env = compile_subprocess_env("sm_120a")
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2]) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    targets = [prog_expr]
    if also_sibling:
        targets.append(f"interp.sibling({prog_expr})")
    for expr in targets:
        script = f"""
import os
from sleek.dsl._device.compile import build
from sleek.dsl._oracle import interp
import tests.dsl.test_blockscaled_epilogue_wave5b as m

prog = {expr}
out_dir = {str(out_dir)!r}
os.makedirs(out_dir, exist_ok=True)
build(prog, out_dir, check_lock=False)
"""
        r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env)
        assert r.returncode == 0, f"build failed ({expr}):\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}"


def _load_compiled(out_dir: Path, name: str):
    import cutlass.cute as cute
    entry = json.loads((out_dir / f"{name}.meta.json").read_text(encoding="utf-8"))
    fn = getattr(cute.runtime.load_module(str(out_dir / entry["obj"])), entry["prefix"])
    return entry, fn


@pytest.mark.gpu
def test_gpu_nvfp4_rne_all_9_cases_bit_exact():
    from sleek.dsl._device.launch import launch_args
    from sleek.dsl._device.tensors import extents
    from sleek.dsl._verify import _cuda as C
    from sleek.dsl._verify.operands import read_outputs
    from sleek.dsl._verify.tensors import Tensors

    prog = _prog_nvfp4_rne_probe("sm_120a")
    with tempfile.TemporaryDirectory(prefix="wave5b_nvfp4_9_") as td:
        out_dir = Path(td)
        _build_in_subproc("m._prog_nvfp4_rne_probe('sm_120a')", out_dir)
        entry, fn = _load_compiled(out_dir, prog.name)

        M, N, K = 128, 128, 64
        ext = extents(prog, M, N, K)
        rng = np.random.default_rng(123)
        a_np = np.zeros((M, K), dtype=np.float32)
        b_np = np.zeros((N, K), dtype=np.float32)
        x_np = np.zeros((M, N), dtype=np.float32)
        sgn_np = np.ones((N,), dtype=np.float32)
        sgn_np[1] = np.float32(-1.0)  # produces -0.0 when x_in == +0.0

        # Populate distinct blocks across rows/columns covering all data edge cases:
        # Row 0: block 0 has exact amax = 6.0 * 1.05 (RNE picks 0x38, ceil picks 0x39); rest random
        x_np[0, :] = rng.uniform(-12.0, 12.0, size=(N,)).astype(np.float32)
        x_np[0, :16] = np.float32(0.0)
        x_np[0, 0] = np.float32(6.0 * 1.05)  # RNE picks 0x38 (1.0), ceil would pick 0x39
        x_np[0, 1] = np.float32(3.0)         # * sgn(-1) = -3.0 -> code 0xD
        # Row 1: tiny subnormal underflow (< 6 * 2^-10 = 0.005859375 at nc=1.0) -> 0x00 NOT 0x7F
        x_np[1, :] = np.float32(0.004)
        # Row 2: all-zero block (incl. -0.0 at col 1 via sgn_np[1] = -1)
        x_np[2, :] = np.float32(0.0)
        # Row 3: +Inf and -Inf mixed with finite values (tests +Inf -> 0x7E satfinite AND +Inf with nc=0 -> 0x7F)
        x_np[3, :] = np.float32(10.0)
        x_np[3, 0] = np.float32(np.inf)
        x_np[3, 1] = np.float32(np.inf)  # * sgn(-1) = -Inf
        x_np[3, 2] = np.float32(448.0)
        x_np[3, 16] = np.float32(-np.inf)
        # Row 4: NaN mixed with finite values
        x_np[4, :] = np.float32(2.0)
        x_np[4, 5] = np.float32(np.nan)
        x_np[4, 32:48] = np.float32(np.nan)
        # Row 5: ultra-small 1e-38 values (triggers nc / s_dec overflow when nc = 1e38)
        x_np[5, :] = np.float32(1e-38)
        # Rows 6..127: varied random magnitudes
        x_np[6:, :] = (rng.standard_normal((M - 6, N)) * np.exp(rng.uniform(-5, 4, (M - 6, 1)))).astype(np.float32)

        y_expected = (x_np * sgn_np[None, :]).astype(np.float32)
        stream = C.current_stream_cu()

        dev_base = {
            "a": C.from_np(a_np, "bfloat16").unsqueeze(-1),
            "b": C.from_np(b_np, "bfloat16").unsqueeze(-1),
            "x_in": C.from_np(x_np, "float32").unsqueeze(-1),
            "sgn": C.from_np(sgn_np, "float32").unsqueeze(-1),
        }

        # Run ONE compiled kernel across ALL norm_const regimes without recompiling!
        for nc_val in (1.0, 2.0, 0.0, -1.0, np.inf, -np.inf, np.nan, 1e38):
            nc_arr = np.array([nc_val], dtype=np.float32)
            dev = dict(dev_base)
            dev["inv_s"] = C.from_np(nc_arr, "float32")
            ts = Tensors(prog, ext, dev, fill=0xA5)
            ts.refill()
            fn(*ts.args(), *launch_args(entry), stream=stream)
            C.synchronize()
            got = read_outputs(prog, ts)["q"]
            want_c, want_s = F.FORMATS["nvfp4_rne"].quantise(y_expected, axis=1, norm_const=nc_val)
            assert np.array_equal(got["scales"], want_s), f"scale mismatch for nc={nc_val!r}"
            assert np.array_equal(got["codes"], want_c), f"code mismatch for nc={nc_val!r}"

            # Spot-check key invariants directly on GPU output
            if nc_val == 1.0:
                assert int(got["scales"][0, 0]) == 0x38   # RNE, not ceil
                assert int(got["scales"][1, 0]) == 0x00   # subnormal underflow -> 0x00 NOT 0x7F
                assert int(got["scales"][2, 0]) == 0x00   # all-zero
                assert int(got["scales"][3, 0]) == 0x7E   # +Inf satfinite -> 0x7E
                assert int(got["scales"][4, 0]) == 0x7F   # NaN -> 0x7F
            elif nc_val == 0.0:
                assert int(got["scales"][2, 0]) == 0x00
                assert int(got["scales"][3, 0]) == 0x7F   # +Inf * 0.0 = NaN -> 0x7F
            elif nc_val == -1.0 or not np.isfinite(nc_val):
                assert np.all(got["scales"] == 0x7F) and np.all(got["codes"] == 0)
            elif nc_val == 1e38:
                assert int(got["scales"][5, 0]) == 0x7F and np.all(got["codes"][5, :16] == 0)


@pytest.mark.gpu
def test_gpu_nvfp4_rne_identity_and_fused_scalar_harness():
    from sleek.dsl._device.launch import launch_args
    from sleek.dsl._device.tensors import extents
    from sleek.dsl._verify import _cuda as C
    from sleek.dsl._verify.harness import _bound, _exact
    from sleek.dsl._verify.operands import make_inputs, read_outputs
    from sleek.dsl._verify.tensors import Tensors

    stream = C.current_stream_cu()
    cases = [
        ("m._prog_nvfp4_rne_identity('sm_120a', with_nc=True)", _prog_nvfp4_rne_identity("sm_120a", with_nc=True)),
        ("m._prog_nvfp4_rne_fused_scalar('sm_120a')", _prog_nvfp4_rne_fused_scalar("sm_120a")),
    ]
    with tempfile.TemporaryDirectory(prefix="wave5b_nvfp4_h_") as td:
        out_dir = Path(td)
        for expr_s, prog in cases:
            _build_in_subproc(expr_s, out_dir, also_sibling=True)
            entry, fn = _load_compiled(out_dir, prog.name)
            sib = interp.sibling(prog)
            sentry, fs = _load_compiled(out_dir, sib.name)

            m_e, n_e, k_e = 256, 256, 128
            ext = extents(prog, m_e, n_e, k_e)
            host, dev = make_inputs(prog, ext, seed=77)
            ts = Tensors(prog, ext, dev, fill=0xA5)
            ts.refill()
            fn(*ts.args(), *launch_args(entry), stream=stream)
            C.synchronize()
            got = read_outputs(prog, ts)

            so = Tensors(sib, extents(sib, m_e, n_e, k_e), {"a": dev["a"], "b": dev["b"]}, fill=0)
            fs(*so.args(), *launch_args(sentry), stream=stream)
            C.synchronize()
            parts = [C.to_np(so.t[p], raw_bf16_u16=True)[..., 0] for p in ("acc_hi", "acc_mid", "acc_lo")]
            acc_hw = interp.reconstruct(*parts)

            plan = make_plan(prog)
            model = interp.plan_order(plan)
            blocks = interp.block_order(plan, prog)
            ex_diff = _exact(prog, got, host, acc_hw, model, blocks)
            assert ex_diff == {"q": 0, "q_sf": 0}, (prog.name, ex_diff)
            bd_over = _bound(prog, got, host, None)
            assert bd_over == {"q": 0}, (prog.name, bd_over)


@pytest.mark.gpu
def test_gpu_mx8_e5m2_specials_and_compact_pairs():
    from sleek.dsl._device.launch import launch_args
    from sleek.dsl._device.tensors import extents
    from sleek.dsl._verify import _cuda as C
    from sleek.dsl._verify.harness import _bound
    from sleek.dsl._verify.operands import make_inputs, read_outputs
    from sleek.dsl._verify.tensors import Tensors

    stream = C.current_stream_cu()
    with tempfile.TemporaryDirectory(prefix="wave5b_e5m2_") as td:
        out_dir = Path(td)

        # 1. Crafted +Inf / -Inf / NaN / +0.0 / -0.0 / mixed finite bit-exact test
        prog = _prog_mx8_e5m2_probe("sm_120a")
        _build_in_subproc("m._prog_mx8_e5m2_probe('sm_120a')", out_dir)
        entry, fn = _load_compiled(out_dir, prog.name)

        M, N, K = 128, 128, 64
        ext = extents(prog, M, N, K)
        rng = np.random.default_rng(456)
        a_np = np.zeros((M, K), dtype=np.float32)
        b_np = np.zeros((N, K), dtype=np.float32)
        x_np = rng.standard_normal((M, N)).astype(np.float32) * 100.0
        sgn_np = np.ones((N,), dtype=np.float32)
        sgn_np[3] = np.float32(-1.0)

        # Row 0 block 0: +Inf, -Inf, NaN, +0.0, -0.0, finite -> scale 255 (+FLT_MAX rescale)
        x_np[0, :32] = np.float32(1.0)
        x_np[0, 0] = np.float32(np.inf)
        x_np[0, 1] = np.float32(-np.inf)
        x_np[0, 2] = np.float32(np.nan)
        x_np[0, 3] = np.float32(0.0)   # * sgn(-1) = -0.0 -> 0x80
        x_np[0, 4] = np.float32(0.0)   # +0.0 -> 0x00
        # Row 1 block 0: finite + NaN (NaN-quiet max ignores NaN -> finite scale, NaN stays 0x7F)
        x_np[1, :32] = np.float32(4.0)
        x_np[1, 5] = np.float32(np.nan)
        # Row 2 block 0: all NaN -> scale 0, codes 0x7F
        x_np[2, :32] = np.float32(np.nan)
        # Row 3 block 0: all zeros (incl. -0.0 at col 3) -> scale 0
        x_np[3, :32] = np.float32(0.0)

        y_ref = (x_np * sgn_np[None, :]).astype(np.float32)
        dev = {
            "a": C.from_np(a_np, "bfloat16").unsqueeze(-1),
            "b": C.from_np(b_np, "bfloat16").unsqueeze(-1),
            "x_in": C.from_np(x_np, "float32").unsqueeze(-1),
            "sgn": C.from_np(sgn_np, "float32").unsqueeze(-1),
        }
        ts = Tensors(prog, ext, dev, fill=0xA5)
        ts.refill()
        fn(*ts.args(), *launch_args(entry), stream=stream)
        C.synchronize()
        got = read_outputs(prog, ts)["q"]
        want_c, want_s = F.FORMATS["mxfp8_e5m2"].quantise(y_ref, axis=1)
        assert np.array_equal(got["scales"], want_s)
        assert np.array_equal(got["codes"], want_c)
        assert int(got["scales"][0, 0]) == 255
        assert int(got["codes"][0, 0]) == 0x7B  # +Inf -> +57344
        assert int(got["codes"][0, 1]) == 0xFB  # -Inf -> -57344
        assert int(got["codes"][0, 2]) == 0x7F  # NaN -> 0x7F
        assert int(got["codes"][0, 3]) == 0x80  # -0.0 -> 0x80
        assert int(got["codes"][0, 4]) == 0x00  # +0.0 -> 0x00
        assert int(got["scales"][1, 0]) < 255 and int(got["codes"][1, 5]) == 0x7F

        # 2. MX8_E5M2.compact_pairs live GPU exact + bound verification
        p_cp = _prog_mx8_e5m2_compact_pairs("sm_120a")
        _build_in_subproc("m._prog_mx8_e5m2_compact_pairs('sm_120a')", out_dir, also_sibling=True)
        ecp, fcp = _load_compiled(out_dir, p_cp.name)
        sib_cp = interp.sibling(p_cp)
        scp_e, fscp = _load_compiled(out_dir, sib_cp.name)

        m_e, n_e, k_e = 256, 256, 128
        ext_cp = extents(p_cp, m_e, n_e, k_e)
        host_cp, dev_cp = make_inputs(p_cp, ext_cp, seed=88)
        ts_cp = Tensors(p_cp, ext_cp, dev_cp, fill=0xA5)
        ts_cp.refill()
        fcp(*ts_cp.args(), *launch_args(ecp), stream=stream)
        C.synchronize()
        got_cp = read_outputs(p_cp, ts_cp)

        so_cp = Tensors(
            sib_cp,
            extents(sib_cp, m_e, n_e, k_e),
            {"a": dev_cp["a"], "a_sf": dev_cp["a_sf"], "b": dev_cp["b"], "b_sf": dev_cp["b_sf"]},
            fill=0,
        )
        fscp(*so_cp.args(), *launch_args(scp_e), stream=stream)
        C.synchronize()
        # Note: SwiGLU has exp -> non-exact transcendental; verify bound mode on both o and q,
        # AND verify exact MX8_E5M2 quantisation of the GPU's BF16 output o!
        bd_cp = _bound(p_cp, got_cp, host_cp, None)
        assert bd_cp == {"o": 0, "q": 0}, bd_cp
        o_f32 = interp.bf16_value(got_cp["o"]).astype(np.float32)
        wc_cp, ws_cp = F.FORMATS["mxfp8_e5m2"].quantise(o_f32, axis=1)
        assert np.array_equal(got_cp["q"]["scales"], ws_cp)
        assert np.array_equal(got_cp["q"]["codes"], wc_cp)
