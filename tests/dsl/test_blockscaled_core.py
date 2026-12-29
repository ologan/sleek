# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unit and graph-builder regression tests for ``sleek.dsl._core.blockscaled``."""

import dataclasses
import pickle

import numpy as np
import pytest

import sleek.dsl as dsl
from sleek.dsl import (
    BF16,
    F32,
    FP8_BLOCK_1X128,
    FP8_BLOCK_128X128,
    I32,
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
    f32,
    kernel,
    round_to,
)
from sleek.dsl._core import expr as _expr
from sleek.dsl._core.graph.free import build_free_graph
from sleek.dsl._core.graph.macro import build_opaque_op_graph, build_prefill_attention_graph
from sleek.dsl._core.graph.nodes import TensorDecl
from sleek.dsl._core.graph.product import build_pre_mapped_product_graph, build_product_graph
from sleek.dsl._core.lang import Tensor, Value
from sleek.dsl._oracle import formats as F, interp


def test_blockscaled_presets_replace_pickle_and_validation():
    assert set(dsl._LAZY.keys()) | {"build", "interpret", "kernel", "verify"} == set(dsl.__all__)
    assert MXFP8_E4M3 is MX8
    assert MXFP8_E5M2 is MX8_E5M2
    assert NVFP4.rule == "nv" and NVFP4.tensor_scale is None
    assert NVFP4_RNE.rule == "nv_rne" and NVFP4_RNE.tensor_scale is None
    assert (dt.e2m1, dt.e4m3, 16, "nv_rne") in BlockScaled.OPERANDS
    assert (dt.e2m1, dt.e4m3, 16, "nv_rne") in BlockScaled.OUTPUTS

    # dataclasses.replace preserves fields and overrides block/block_shape
    r1 = dataclasses.replace(NVFP4_MODELOPT, block=32)
    assert r1.block_shape == (1, 32) and r1.block == 32 and r1.tensor_scale == dt.f32
    r2 = dataclasses.replace(NVFP4_MODELOPT, layout="cutlass_128x4")
    assert r2.layout == "cutlass_128x4" and r2.block_shape == (1, 16) and r2.tensor_scale == dt.f32
    r3 = dataclasses.replace(FP8_BLOCK_128X128, block=32)
    assert r3.block_shape == (1, 32) and not r3.is_2d_block

    # block_shape=None and invalid block_shape alongside explicit block= are rejected
    for fn in (
        lambda: dataclasses.replace(NVFP4, block_shape=None),
        lambda: BlockScaled(dt.e4m3, block_shape=None),
        lambda: BlockScaled(dt.e4m3, block=16, block_shape="garbage"),
        lambda: BlockScaled(dt.e4m3, block=16, block_shape=(1, True)),
        lambda: BlockScaled(dt.e4m3, block=True),
        lambda: BlockScaled(dt.e4m3, block=int),
    ):
        with pytest.raises(TypeError):
            fn()
    with pytest.raises(ValueError):
        BlockScaled(dt.e4m3, block=16, block_shape=(0, 32))

    # realisable() rejects 2-D blocks and tensor_scale on both input and output roles
    for bad_bs in (FP8_BLOCK_128X128, FP8_BLOCK_1X128, NVFP4_MODELOPT, dataclasses.replace(NVFP4_MODELOPT, layout="cutlass_128x4")):
        for role in ("input", "output"):
            with pytest.raises(EmitError) as ei:
                bad_bs.realisable(None, role)
            assert ei.value.code == "E-BLOCK"

    # Pickle round-trip across all presets
    for preset in (MX8, MX8_E5M2, MXFP8_FLAT, MXFP4, NVFP4, NVFP4_RNE, NVFP4_MODELOPT, FP8_BLOCK_1X128, FP8_BLOCK_128X128):
        rt = pickle.loads(pickle.dumps(preset))
        assert rt == preset and hash(rt) == hash(preset)

    # Blocked scale layouts reject non-8-bit scales consistently across all 5 layout methods
    for lay in ("cutlass_128x4", "sm103_8x4x4"):
        bad_f32 = BlockScaled(dt.e4m3, scale=dt.f32, block=32, layout=lay, name="BAD_F32")
        for method, args in (
            (bad_f32.padded_scale_shape, ((128, 128),)),
            (bad_f32.scale_batch_stride, ((128, 128),)),
            (bad_f32.scale_bytes, ((128, 128),)),
            (bad_f32.scale_shape, ((128, 128),)),
            (bad_f32.scale_offset, (0, 0, 4)),
        ):
            with pytest.raises(ValueError, match="8-bit scales"):
                method(*args)

    # QuantPolicy strict validation (incl. huge int eps -> ValueError, bool/np.bool_ -> TypeError)
    assert QuantPolicy(eps=0).eps == 0.0
    for big in (10**400, -(10**400), float("nan"), float("inf"), -1e-12):
        with pytest.raises(ValueError):
            QuantPolicy(eps=big)
    for bad_bool in (True, np.bool_(True)):
        with pytest.raises(TypeError):
            QuantPolicy(eps=bad_bool)


def test_build_free_graph_direct_rejects_unrealisable_blockscaled():
    M, C = dims(M=128, C=256)
    x_t = Tensor("x", BF16[M, C], "input", None)
    x_node = _expr.Node("in", (), dt.bf16, "full", (0, "x"), None)
    val = Value("v0", x_node, (x_t,), None)
    flags = {"column": None, "parity": None, "total": False, "cta": False, "bins": False, "mean": False}

    # Stored non-realisable outputs: FP8_BLOCK_1X128, FP8_BLOCK_128X128, NVFP4_MODELOPT, rs_satfinite, sm103_8x4x4
    for bad_bs in (
        FP8_BLOCK_1X128,
        FP8_BLOCK_128X128,
        NVFP4_MODELOPT,
        dataclasses.replace(MX8, rounding="rs_satfinite"),
        dataclasses.replace(MX8, layout="sm103_8x4x4"),
    ):
        q_t = Tensor("q", bad_bs[M, C], "output", None)
        with pytest.raises(EmitError) as ei:
            build_free_graph(
                name="t_free",
                target="sm_120a",
                where=None,
                dim_list=[M, C],
                tensors=[x_t, q_t],
                shape=(M, C),
                batch_dim=None,
                epi_inputs=(x_t,),
                values_dict={"v0": val},
                store_items=[(val, q_t, None, flags)],
                inplace_pairs=[],
                domains_dict={},
                pins_list=[],
            )
        assert ei.value.code == "E-BLOCK", bad_bs

    # Unstored non-realisable block tensor in `tensors` must also fail loud with EmitError("E-BLOCK")
    y_t = Tensor("y", BF16[M, C], "output", None)
    for bad_bs in (FP8_BLOCK_128X128, FP8_BLOCK_1X128, NVFP4_MODELOPT):
        extra_t = Tensor("dead_q", bad_bs[M, C], "output", None)
        with pytest.raises(EmitError) as ei:
            build_free_graph(
                name="t_free_unstored",
                target="sm_120a",
                where=None,
                dim_list=[M, C],
                tensors=[x_t, y_t, extra_t],
                shape=(M, C),
                batch_dim=None,
                epi_inputs=(x_t,),
                values_dict={"v0": val},
                store_items=[(val, y_t, None, flags)],
                inplace_pairs=[],
                domains_dict={},
                pins_list=[],
            )
        assert ei.value.code == "E-BLOCK", bad_bs

    # MXFP4 output without a product still preserves exact E-BLOCK message
    q_fp4 = Tensor("q", MXFP4[M, C], "output", None)
    with pytest.raises(EmitError) as ei:
        build_free_graph(
            name="t_free_fp4",
            target="sm_120a",
            where=None,
            dim_list=[M, C],
            tensors=[x_t, q_fp4],
            shape=(M, C),
            batch_dim=None,
            epi_inputs=(x_t,),
            values_dict={"v0": val},
            store_items=[(val, q_fp4, None, flags)],
            inplace_pairs=[],
            domains_dict={},
            pins_list=[],
        )
    assert ei.value.code == "E-BLOCK" and "MXFP4 output without a product is not built" in ei.value.message


def test_build_product_graph_direct_rejects_unrealisable_and_sets_input_sf_layout():
    M, N, K = dims(M=128, N=128, K=128)
    acc_node = _expr.Node("acc", (), dt.f32, "full", None, None)
    val = Value("v0", acc_node, (), None)
    out_bf16 = Tensor("c", BF16[M, N], "output", None)

    # Direct build_product_graph rejects non-realisable operands (incl. 2-D, flat_2d, fp32_amax, tensor_scale)
    for bad_bs in (FP8_BLOCK_128X128, FP8_BLOCK_1X128, NVFP4_MODELOPT, MXFP8_FLAT):
        a_bad = Tensor("a", bad_bs[M, K], "input", None)
        b_bad = Tensor("b", bad_bs[N, K], "input", None)
        with pytest.raises(EmitError) as ei:
            build_product_graph(
                name="t_prod_bad_in",
                target="sm_120a",
                where=None,
                dim_list=[M, N, K],
                tensors=[a_bad, b_bad, out_bf16],
                a_tensor=a_bad,
                b_tensor=b_bad,
                matmul_where=None,
                chain=None,
                epi_inputs=(),
                values_dict={"v0": val},
                stores=[(val, out_bf16, None)],
                taps=[],
                blockreds=[],
                picks=[],
                inplace_pairs=[],
                pins_list=[],
            )
        assert ei.value.code == "E-BLOCK", bad_bs

    # Direct build_product_graph rejects non-realisable outputs (incl. 2-D & tensor_scale with cutlass_128x4)
    a_ok = Tensor("a", BF16[M, K], "input", None)
    b_ok = Tensor("b", BF16[N, K], "input", None)
    for bad_out in (FP8_BLOCK_128X128, FP8_BLOCK_1X128, NVFP4_MODELOPT, dataclasses.replace(NVFP4_MODELOPT, layout="cutlass_128x4")):
        q_bad = Tensor("q", bad_out[M, N], "output", None)
        with pytest.raises(EmitError) as ei:
            build_product_graph(
                name="t_prod_bad_out",
                target="sm_120a",
                where=None,
                dim_list=[M, N, K],
                tensors=[a_ok, b_ok, q_bad],
                a_tensor=a_ok,
                b_tensor=b_ok,
                matmul_where=None,
                chain=None,
                epi_inputs=(),
                values_dict={"v0": val},
                stores=[(val, q_bad, None)],
                taps=[],
                blockreds=[],
                picks=[],
                inplace_pairs=[],
                pins_list=[],
            )
        assert ei.value.code == "E-BLOCK", bad_out

    # Valid MX8 product populates sf_layout on BOTH input scale GraphValues
    a_mx = Tensor("a", MX8[M, K], "input", None)
    b_mx = Tensor("b", MX8[N, K], "input", None)
    g = build_product_graph(
        name="t_prod_ok",
        target="sm_120a",
        where=None,
        dim_list=[M, N, K],
        tensors=[a_mx, b_mx, out_bf16],
        a_tensor=a_mx,
        b_tensor=b_mx,
        matmul_where=None,
        chain=None,
        epi_inputs=(),
        values_dict={"v0": val},
        stores=[(val, out_bf16, None)],
        taps=[],
        blockreds=[],
        picks=[],
        inplace_pairs=[],
        pins_list=[],
    )
    assert g.values["a_sf"].sf_layout == "cutlass_128x4"
    assert g.values["b_sf"].sf_layout == "cutlass_128x4"


def test_mathform_compact_pairs_and_specialized_builders_reject_unrealisable():
    M, N, K = dims(M=128, N=128, K=128)

    # FP8_BLOCK_128X128.compact_pairs must raise EmitError("E-TYPE"), never raw ValueError
    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_2d_compact_pairs(a: BF16[M, K], b: BF16[N, K]):
            g0, u0 = ex.pairs(a @ b.T)
            return {"q": FP8_BLOCK_128X128.compact_pairs(g0 * u0)}
    assert ei.value.code == "E-TYPE"

    # _build_pre_mapped_product via @kernel with non-realisable block output & direct build_pre_mapped_product_graph
    R1 = dims(R1=1)
    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_pre_mapped(x: BF16[R1, K], rms_w: BF16[K], w: BF16[N, K], eps: F32.scalar):
            xf = f32(x)
            rstd = ex.rsqrt(ex.mean(xf * xf, axis=-1) + eps)
            xn = round_to((xf * rstd) * f32(rms_w), dt.bf16)
            return {"y": FP8_BLOCK_128X128(xn @ w.T)}
    assert ei.value.code == "E-BLOCK"

    x_t = Tensor("x", BF16[R1, K], "input", None)
    w_t = Tensor("w", FP8_BLOCK_128X128[N, K], "input", None)
    y_t = Tensor("y", BF16[R1, N], "output", None)
    dummy = _expr.Node("in", (), dt.f32, "full", (0, "prod_acc"), None)
    with pytest.raises(EmitError) as ei:
        build_pre_mapped_product_graph(
            name="bad_pm",
            target="sm_120a",
            where=None,
            dim_list=[R1, N, K],
            in_tensors=[x_t, w_t],
            w_name="w",
            x_name="x",
            out_tensor=y_t,
            pre_node=dummy,
            post_node=dummy,
            pins_list=[],
        )
    assert ei.value.code == "E-BLOCK"

    # build_prefill_attention_graph & build_opaque_op_graph reject non-realisable BlockScaled specs
    T, HQ, HKV, D = dims(T=128, HQ=8, HKV=2, D=128)
    q_bad = Tensor("q", FP8_BLOCK_128X128[T, HQ, D], "input", None)
    k_ok = Tensor("k", BF16[T, HKV, D], "input", None)
    v_ok = Tensor("v", BF16[T, HKV, D], "input", None)
    o_ok = Tensor("o", BF16[T, HQ, D], "output", None)
    score_n = _expr.Node("in", (), dt.f32, "full", (0, "s"), None)
    with pytest.raises(EmitError) as ei:
        build_prefill_attention_graph(
            name="bad_attn",
            target="sm_120a",
            where=None,
            dim_list=[T, HQ, HKV, D],
            q_tensor=q_bad,
            k_tensor=k_ok,
            v_tensor=v_ok,
            scalar_tensors=[],
            o_tensor=o_ok,
            lse_tensor=None,
            score_body=score_n,
            softmax_order=None,
            p_round_bf16=True,
            pins_list=[],
        )
    assert ei.value.code == "E-BLOCK"

    call = _expr.OpaqueCall("model_op", "argmax_step", "fwd", {}, (), ())
    with pytest.raises(EmitError) as ei:
        build_opaque_op_graph(
            name="bad_opaque",
            target="sm_120a",
            where=None,
            dim_list=[M, N],
            in_tensors=[Tensor("x", NVFP4_MODELOPT[M, N], "input", None)],
            out_tensors=[Tensor("y", BF16[M, N], "output", None)],
            call=call,
            pins_list=[],
        )
    assert ei.value.code == "E-BLOCK"

    # @kernel GQA prefill attention with non-realisable BlockScaled input or output rejects with E-BLOCK
    TKV = dims(TKV=128)
    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_gqa_block_out(
            q: BF16[T, HQ, D],
            k: BF16[TKV, HKV, D],
            v: BF16[TKV, HKV, D],
            q_offset: I32.scalar,
            scale: F32.scalar,
        ):
            s = q @ k.T
            sm = ex.where(ex.causal_mask(s, q_offset), s * scale, float("-inf"))
            p = ex.row_softmax(sm)
            o = p @ v
            return {"o": FP8_BLOCK_128X128(o)}
    assert ei.value.code == "E-BLOCK"

    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_gqa_block_in(
            q: BF16[T, HQ, D],
            k: BF16[TKV, HKV, D],
            v: BF16[TKV, HKV, D],
            head_bias: FP8_BLOCK_128X128[T, HQ],
            q_offset: I32.scalar,
            scale: F32.scalar,
        ):
            s = q @ k.T
            sm = ex.where(ex.causal_mask(s, q_offset), s * scale, float("-inf"))
            p = ex.row_softmax(sm)
            o = p @ v
            return {"o": BF16(o)}
    assert ei.value.code == "E-BLOCK"

    # @kernel _build_opaque_op rejects non-realisable BlockScaled inputs and outputs with E-BLOCK
    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_opaque_in(x: NVFP4_MODELOPT[M, N]):
            return _expr.OpaqueCall("model_op", "argmax_step", "fwd", {}, (x,), (("y", BF16[M, N]),))
    assert ei.value.code == "E-BLOCK"

    with pytest.raises(EmitError) as ei:
        @kernel
        def bad_opaque_out(x: BF16[M, N]):
            return _expr.OpaqueCall("model_op", "argmax_step", "fwd", {}, (x,), (("y", FP8_BLOCK_128X128[M, N]),))
    assert ei.value.code == "E-BLOCK"


def test_oracle_fmt_of_guards_and_rule_dispatch():
    assert interp.fmt_of(MX8) is F.FORMATS["mxfp8"]
    assert interp.fmt_of(MX8_E5M2) is F.FORMATS["mxfp8_e5m2"]
    assert interp.fmt_of(MXFP8_FLAT) is F.FORMATS["mxfp8"]
    assert interp.fmt_of(MXFP4) is F.FORMATS["mxfp4"]
    assert interp.fmt_of(NVFP4) is F.FORMATS["nvfp4"]
    assert interp.fmt_of(NVFP4_RNE) is F.FORMATS["nvfp4_rne"]

    # Legacy TensorDecl with empty bs_rule defaults to "nv" for E4M3 scales else "mx"
    td_nv = TensorDecl(name="q", role="output", kind="block", dtype=dt.e2m1, dims=("M", "N"), bs_name="NVFP4", bs_elem=dt.e2m1, bs_scale=dt.e4m3, bs_block=16, bs_rule="")
    td_mx = TensorDecl(name="q", role="output", kind="block", dtype=dt.e4m3, dims=("M", "N"), bs_name="MX8", bs_elem=dt.e4m3, bs_scale=dt.e8m0, bs_block=32, bs_rule="")
    td_rne = TensorDecl(name="q", role="output", kind="block", dtype=dt.e2m1, dims=("M", "N"), bs_name="NVFP4_RNE", bs_elem=dt.e2m1, bs_scale=dt.e4m3, bs_block=16, bs_rule="nv_rne")
    td_bad = TensorDecl(name="q", role="output", kind="block", dtype=dt.e4m3, dims=("M", "N"), bs_name="FP8_BLOCK_1X128", bs_elem=dt.e4m3, bs_scale=dt.f32, bs_block=128, bs_rule="fp32_amax")
    assert interp.fmt_of(td_nv) is F.FORMATS["nvfp4"]
    assert interp.fmt_of(td_mx) is F.FORMATS["mxfp8"]
    assert interp.fmt_of(td_rne) is F.FORMATS["nvfp4_rne"]

    # Reject 2-D blocks, tensor_scale, fp32_amax, and bogus rule with EmitError("E-INTERP")
    for bad in (
        FP8_BLOCK_128X128,
        FP8_BLOCK_1X128,
        NVFP4_MODELOPT,
        dataclasses.replace(NVFP4_MODELOPT, layout="cutlass_128x4"),
        dataclasses.replace(MX8, rule="bogus"),
        dataclasses.replace(NVFP4, rule="nv_bogus"),
        td_bad,
    ):
        with pytest.raises(EmitError) as ei:
            interp.fmt_of(bad)
        assert ei.value.code == "E-INTERP", bad
