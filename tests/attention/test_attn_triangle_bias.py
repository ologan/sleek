# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests: zero-copy key_mask, fused zero-copy dBias (score_bias_grad),
and D=128 block_mask+score_bias 0 B stack-spill elimination across sm_120a / sm_100f / sm_103f."""
from __future__ import annotations

import math

import numpy as np
import pytest

import sleek
from sleek.dsl.attention import AttentionVariant
from sleek.dsl.inspect import inspect_artifact
from sleek.remote.aot_cache import compile_program_aot
from sleek.remote.attn_bwd import compile_attention_bwd_aot, preflight_attention_bwd


# ---------------------------------------------------------------------------
# 1. Pure-CPU float64 oracle + central finite-difference tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "sb_shape,softcap",
    [
        ((2, 1, 4, 16, 16), 0.0),   # 5-D Triangle Attention broadcast (B_outer=2, N=3 -> sb_b_div=3)
        ((1, 1, 1, 16), 0.0),       # 4-D broadcast across B, H, Q
        ((2, 1, 4, 16, 16), 20.0),  # 5-D broadcast + softcap derivative chain rule
    ],
)
def test_oracle_key_mask_and_dbias_finite_diff(sb_shape: tuple[int, ...], softcap: float) -> None:
    rng = np.random.default_rng(7601)
    B_outer, N, H, S, D = 2, 3, 4, 16, 8
    B = B_outer * N
    q = rng.standard_normal((B, H, S, D)) * 0.3
    k = rng.standard_normal((B, H, S, D)) * 0.3
    v = rng.standard_normal((B, H, S, D)) * 0.3
    do = rng.standard_normal((B, H, S, D)) * 0.3
    sb = rng.standard_normal(sb_shape) * 0.25

    # 5-D (B_outer, N, 1, 1, S) ragged key mask INCLUDING one all-masked row!
    km = np.ones((B_outer, N, 1, 1, S), dtype=bool)
    km[0, 0, 0, 0, 10:] = False
    km[0, 1, 0, 0, :] = False  # all-masked row: must yield O=0, LSE=-inf, dQ=dK=dV=dBias=0 (0 NaN!)
    km[1, 2, 0, 0, 7:] = False

    var = AttentionVariant(
        head_dim=64,
        causal=False,
        batched=True,
        softcap=softcap,
        score_bias=True,
        score_bias_grad=True,
        key_mask=True,
    )
    sc = 1.0 / math.sqrt(D)
    o, lse = var.oracle(q, k, v, scale=sc, key_mask=km, score_bias=sb)
    dq, dk, dv, _delta, dsb = var.backward_oracle(
        q, k, v, do, scale=sc, key_mask=km, score_bias=sb, return_d_score_bias=True,
    )

    assert dsb.shape == sb_shape
    assert np.all(np.isfinite(o))
    assert np.all(np.isfinite(dq))
    assert np.all(np.isfinite(dk))
    assert np.all(np.isfinite(dv))
    assert np.all(np.isfinite(dsb))

    # All-masked batch row b=1 (B_outer=0, N=1) must be exact 0.0 / -inf
    assert np.all(o[1] == 0.0)
    assert np.all(lse[1] == -np.inf)
    assert np.all(dq[1] == 0.0)
    assert np.all(dk[1] == 0.0)
    assert np.all(dv[1] == 0.0)
    # Masked key positions must have exact 0.0 dK and dV
    assert np.all(dk[0, :, 10:, :] == 0.0)
    assert np.all(dv[0, :, 10:, :] == 0.0)

    # Central finite difference check on random elements of score_bias
    eps = 1e-6
    flat_sb = sb.reshape(-1)
    flat_dsb = dsb.reshape(-1)
    check_idxs = rng.choice(flat_sb.size, size=min(24, flat_sb.size), replace=False)
    for idx in check_idxs:
        sb_p = sb.copy()
        sb_m = sb.copy()
        sb_p.reshape(-1)[idx] += eps
        sb_m.reshape(-1)[idx] -= eps
        o_p, _ = var.oracle(q, k, v, scale=sc, key_mask=km, score_bias=sb_p)
        o_m, _ = var.oracle(q, k, v, scale=sc, key_mask=km, score_bias=sb_m)
        num_g = float(np.sum((o_p - o_m) * do) / (2.0 * eps))
        assert abs(num_g - float(flat_dsb[idx])) < 1e-7, (
            f"dBias finite-diff mismatch at idx={idx}: analytic={flat_dsb[idx]}, numeric={num_g}"
        )


def test_explain_reports_key_mask_and_fused_dbias() -> None:
    var = AttentionVariant(
        head_dim=64,
        causal=False,
        batched=True,
        score_bias=True,
        score_bias_grad=True,
        key_mask=True,
    )
    txt = sleek.explain(var, target="sm_100f")
    assert "key_mask" in txt
    assert "dBias" in txt
    assert "red.global.add" in txt
    assert "score_bias" in txt


def test_score_bias_grad_requires_score_bias() -> None:
    from sleek.dsl._core.base import EmitError

    with pytest.raises(EmitError, match="score_bias_grad=True requires score_bias=True"):
        AttentionVariant(head_dim=64, score_bias=False, score_bias_grad=True)


# ---------------------------------------------------------------------------
# 2. CPU static preflight: 0 B spills + fence_lint=pass on sm_100f & sm_103f
# ---------------------------------------------------------------------------
@pytest.mark.compile
@pytest.mark.parametrize("target", ["sm_100f", "sm_103f"])
def test_preflight_triangle_attention_key_mask_dbias_d64(target: str) -> None:
    var = AttentionVariant(
        head_dim=64,
        causal=False,
        batched=True,
        score_bias=True,
        score_bias_grad=True,
        key_mask=True,
        name="r76_tri_d64",
    )
    fwd_art = compile_program_aot(var, target=target)
    fwd_rep = inspect_artifact(fwd_art, max_stack_bytes=0)
    assert fwd_rep.preflight_ok, f"{target} fwd preflight failed: {fwd_rep.errors}"
    assert fwd_rep.stack_bytes == 0
    assert fwd_rep.fence_lint == "pass"

    bwd_art = compile_attention_bwd_aot(var, target=target, cta_group=1)
    pf = preflight_attention_bwd(bwd_art, allow_spill=False, raise_on_fail=False)
    assert pf.ok, f"{target} bwd preflight failed: {pf.errors}"
    assert bwd_art.stack_bytes == 0
    assert pf.fence_lint == "pass"


@pytest.mark.compile
@pytest.mark.parametrize(
    "cta_group,softcap,score_bias_grad",
    [
        (1, 0.0, False),
        (2, 0.0, False),
        (2, 0.0, True),
        (2, 50.0, False),
    ],
)
def test_preflight_d128_block_mask_score_bias_zero_spill(
    cta_group: int, softcap: float, score_bias_grad: bool
) -> None:
    var = AttentionVariant(
        head_dim=128,
        causal=False,
        batched=True,
        block_mask=True,
        score_bias=True,
        score_bias_grad=score_bias_grad,
        softcap=softcap,
        name=f"r76_d128_bm_sb_cg{cta_group}_sc{int(softcap)}_g{int(score_bias_grad)}",
    )
    bwd_art = compile_attention_bwd_aot(var, target="sm_100f", cta_group=cta_group)
    pf = preflight_attention_bwd(bwd_art, allow_spill=False, raise_on_fail=False)
    assert pf.ok, f"D=128 cg={cta_group} sc={softcap} sbg={score_bias_grad} preflight failed: {pf.errors}"
    assert bwd_art.stack_bytes == 0, f"Expected 0 B stack, got {bwd_art.stack_bytes} B"
    assert pf.fence_lint == "pass"


# ---------------------------------------------------------------------------
# 3. Local RTX 5070 Ti (sm_120a) GPU verification (zero PyTorch!)
# ---------------------------------------------------------------------------
@pytest.mark.gpu
def test_gpu_sm120a_triangle_key_mask_and_all_masked_row() -> None:
    rng = np.random.default_rng(7602)
    B_outer, N, H, S, D = 2, 4, 4, 192, 64
    B = B_outer * N
    q_np = (rng.standard_normal((B, H, S, D)) * 0.25).astype(np.float32)
    k_np = (rng.standard_normal((B, H, S, D)) * 0.25).astype(np.float32)
    v_np = (rng.standard_normal((B, H, S, D)) * 0.25).astype(np.float32)
    sb_np = (rng.standard_normal((B_outer, 1, H, S, S)) * 0.2).astype(np.float32)
    km_np = np.ones((B_outer, N, 1, 1, S), dtype=np.uint8)
    km_np[0, 0, 0, 0, 130:] = 0
    km_np[0, 1, 0, 0, :] = 0  # all-masked row -> O=0, LSE=-inf, 0 NaN
    km_np[1, 3, 0, 0, 95:] = 0

    q_d = sleek.from_numpy(q_np).to(dtype=sleek.bfloat16, device="cuda")
    k_d = sleek.from_numpy(k_np).to(dtype=sleek.bfloat16, device="cuda")
    v_d = sleek.from_numpy(v_np).to(dtype=sleek.bfloat16, device="cuda")
    sb_d = sleek.from_numpy(sb_np).to("cuda")
    km_d = sleek.from_numpy(km_np).to("cuda")

    var = AttentionVariant(
        head_dim=D,
        causal=False,
        batched=True,
        score_bias=True,
        key_mask=True,
    )
    ca = sleek.compile(var, target="sm_120a")
    rep = ca.inspect()
    assert rep.stack_bytes == 0
    assert rep.fence_lint == "pass"

    o_d, lse_d = ca(q_d, k_d, v_d, score_bias=sb_d, key_mask=km_d, return_lse=True)
    sleek.cuda.synchronize()
    o_got = o_d.cpu().to(dtype=sleek.float32).numpy()
    lse_got = lse_d.cpu().numpy()

    # Compare against exact float64 oracle using the exact BF16-rounded inputs
    q_ref = q_d.cpu().to(dtype=sleek.float32).numpy()
    k_ref = k_d.cpu().to(dtype=sleek.float32).numpy()
    v_ref = v_d.cpu().to(dtype=sleek.float32).numpy()
    o_ref, lse_ref = var.oracle(q_ref, k_ref, v_ref, score_bias=sb_np, key_mask=km_np)

    assert np.all(np.isfinite(o_got))
    assert not np.any(np.isnan(lse_got))
    # All-masked row b=1
    assert np.all(o_got[1] == 0.0)
    assert np.all(lse_got[1] == -np.inf)

    # Non-empty rows match float64 oracle tightly
    valid_b = [0, 2, 3, 4, 5, 6, 7]
    rel_o = np.linalg.norm(o_got[valid_b] - o_ref[valid_b]) / max(1e-12, np.linalg.norm(o_ref[valid_b]))
    max_lse = float(np.max(np.abs(lse_got[valid_b] - lse_ref[valid_b])))
    assert rel_o < 5e-3, f"O rel_l2 too high: {rel_o}"
    assert max_lse < 5e-4, f"LSE max_abs too high: {max_lse}"

    # Also verify top-level sleek.attention zero-PyTorch dispatch!
    o_attn = sleek.attention(q_d, k_d, v_d, causal=False, score_bias=sb_d, key_mask=km_d)
    sleek.cuda.synchronize()
    np.testing.assert_array_equal(o_attn.cpu().to(dtype=sleek.float32).numpy(), o_got)
