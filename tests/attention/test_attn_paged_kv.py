# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified Paged-KV Decode + PagedKVCache tests (CPU PTX preflight & Blackwell GPU parity/CUDAGraph)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from _helpers import bf16_cuda_to_f32, bf16_u16_to_f32, f32_to_bf16_u16, has_cuda, to_bf16_cuda

import sleek
from sleek._ptx_runtime import compile_ptx_to_cubin
from sleek.paged_kv import PagedKVCache, paged_kv_decode_ptx, paged_kv_write_ptx


def _ref_paged_decode_f64(
    q_f32: np.ndarray,
    k_cache_f32: np.ndarray,
    v_cache_f32: np.ndarray,
    page_table: np.ndarray,
    kv_lens: np.ndarray,
    *,
    causal: bool = True,
    softcap: float = 0.0,
    scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Float64 NumPy reference oracle for paged-KV GQA decode."""
    squeeze_tq = q_f32.ndim == 3
    if squeeze_tq:
        q = q_f32[:, :, None, :].astype(np.float64)
    else:
        q = q_f32.astype(np.float64)
    B, Hq, Tq, D = q.shape
    _nb, bs, Hkv, _ = k_cache_f32.shape
    grp = Hq // Hkv
    sc = (1.0 / math.sqrt(float(D))) if scale is None else float(scale)

    out = np.zeros((B, Hq, Tq, D), dtype=np.float64)
    lse = np.full((B, Hq, Tq), -np.inf, dtype=np.float64)
    for b in range(B):
        kvl = max(0, int(kv_lens[b]))
        for tq in range(Tq):
            eff_len = max(0, kvl - (Tq - 1 - tq)) if causal else kvl
            if eff_len == 0:
                continue
            # Gather K, V for positions 0..eff_len-1
            ks = np.empty((eff_len, Hkv, D), dtype=np.float64)
            vs = np.empty((eff_len, Hkv, D), dtype=np.float64)
            for pos in range(eff_len):
                pblk = int(page_table[b, pos // bs])
                off = pos % bs
                ks[pos] = k_cache_f32[pblk, off]
                vs[pos] = v_cache_f32[pblk, off]
            for hq in range(Hq):
                hkv = hq // grp
                scores = (ks[:, hkv, :] @ q[b, hq, tq, :]) * sc
                if softcap > 0.0:
                    scores = softcap * np.tanh(scores / softcap)
                m = np.max(scores)
                ex = np.exp(scores - m)
                s = np.sum(ex)
                out[b, hq, tq] = (ex[:, None] * vs[:, hkv, :]).sum(axis=0) / s
                lse[b, hq, tq] = m + np.log(s)
    if squeeze_tq:
        return out[:, :, 0, :].astype(np.float32), lse[:, :, 0].astype(np.float32)
    return out.astype(np.float32), lse.astype(np.float32)


# ---------------------------------------------------------------------------
# 1. CPU Preflight: 0 B spills across sm_120a, sm_100f, sm_103f
# ---------------------------------------------------------------------------


@pytest.mark.compile
@pytest.mark.parametrize("target", ["sm_120a", "sm_100f", "sm_103f"])
def test_r87_paged_kv_ptx_zero_spills_all_blackwell_targets(target):
    for head_dim in (64, 128):
        for bs in (16, 32, 64):
            w_ptx = paged_kv_write_ptx(target, head_dim=head_dim, block_size=bs)
            _, w_stats = compile_ptx_to_cubin(w_ptx, target=target, allow_spill=False)
            assert w_stats["stack_bytes"] == 0, (target, head_dim, bs, w_stats)
            for has_sc in (False, True):
                d_ptx = paged_kv_decode_ptx(target, head_dim=head_dim, block_size=bs, has_softcap=has_sc)
                _, d_stats = compile_ptx_to_cubin(d_ptx, target=target, allow_spill=False)
                assert d_stats["stack_bytes"] == 0, (target, head_dim, bs, has_sc, d_stats)
                assert d_stats["regs"] <= 64, (target, head_dim, bs, has_sc, d_stats)


# ---------------------------------------------------------------------------
# 2. Live GPU Unified Paged-KV Decode + PagedKVCache + CUDAGraph dynamic growth
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("head_dim,block_size,softcap", [(64, 16, 0.0), (128, 32, 0.0), (128, 64, 30.0)])
def test_r87_paged_kv_decode_parity_determinism_and_empty_row(head_dim, block_size, softcap):
    rng = np.random.default_rng(8700 + head_dim + block_size)
    B, Hq, Hkv = 6, 8, 2
    max_blocks = 4
    num_blocks = 32
    kv_lens_np = np.array([0, 1, 7, block_size + 3, 2 * block_size + 5, 3 * block_size + 1], dtype=np.int32)
    # Permute physical blocks randomly across the pool (non-contiguous block allocation!)
    perm = rng.permutation(num_blocks).astype(np.int32)
    pt_np = np.zeros((B, max_blocks), dtype=np.int32)
    cursor = 0
    for b in range(B):
        n_need = (int(kv_lens_np[b]) + block_size - 1) // block_size
        for bi in range(n_need):
            pt_np[b, bi] = perm[cursor]
            cursor += 1

    cache = PagedKVCache.allocate(num_blocks, block_size, Hkv, head_dim)
    assert "PagedKVCache" in sleek.explain(cache)

    # Populate cache via PagedKVCache.write_tokens (testing negative pad slot skip too!)
    all_k_list, all_v_list, slots_list = [], [], []
    k_cache_ref = np.zeros((num_blocks, block_size, Hkv, head_dim), dtype=np.float32)
    v_cache_ref = np.zeros((num_blocks, block_size, Hkv, head_dim), dtype=np.float32)
    for b in range(B):
        for pos in range(int(kv_lens_np[b])):
            k_tok = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((Hkv, head_dim)) * 0.35).astype(np.float32)))
            v_tok = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((Hkv, head_dim)) * 0.35).astype(np.float32)))
            pblk = int(pt_np[b, pos // block_size])
            off = pos % block_size
            k_cache_ref[pblk, off] = k_tok
            v_cache_ref[pblk, off] = v_tok
            all_k_list.append(k_tok)
            all_v_list.append(v_tok)
            slots_list.append(pblk * block_size + off)
    # Add a dummy padded token with slot=-1 (must be skipped safely)
    all_k_list.append(np.full((Hkv, head_dim), 99.0, dtype=np.float32))
    all_v_list.append(np.full((Hkv, head_dim), 99.0, dtype=np.float32))
    slots_list.append(-1)

    k_in = to_bf16_cuda(np.stack(all_k_list, axis=0))
    v_in = to_bf16_cuda(np.stack(all_v_list, axis=0))
    slots_g = sleek.from_numpy(np.array(slots_list, dtype=np.int32)).to("cuda")
    cache.write_tokens(k_in, v_in, slots_g)

    # Test 4-D single-token decode (B, Hq, 1, D) + return_lse=True
    q_np = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((B, Hq, 1, head_dim)) * 0.4).astype(np.float32)))
    q_g = to_bf16_cuda(q_np)
    pt_g = sleek.from_numpy(pt_np).to("cuda")
    kvl_g = sleek.from_numpy(kv_lens_np).to("cuda")

    out_g, lse_g = sleek.attention(
        q_g,
        cache.k_cache,
        cache.v_cache,
        page_table=pt_g,
        kv_lens=kvl_g,
        softcap=softcap,
        return_lse=True,
    )
    out_g2, lse_g2 = sleek.attention(
        q_g,
        cache.k_cache,
        cache.v_cache,
        page_table=pt_g,
        kv_lens=kvl_g,
        softcap=softcap,
        return_lse=True,
    )
    sleek.cuda.synchronize()

    # 100% bit-exact determinism
    assert np.array_equal(out_g.view(sleek.uint16).cpu().numpy(), out_g2.view(sleek.uint16).cpu().numpy())
    assert np.array_equal(lse_g.view(sleek.uint32).cpu().numpy(), lse_g2.view(sleek.uint32).cpu().numpy())

    ref_o, ref_lse = _ref_paged_decode_f64(q_np, k_cache_ref, v_cache_ref, pt_np, kv_lens_np, softcap=softcap)
    got_o = bf16_cuda_to_f32(out_g)
    got_lse = lse_g.cpu().numpy()

    # Empty row (b=0, kv_len=0) -> exact finite 0.0 and -inf LSE
    assert np.all(got_o[0] == 0.0) and np.all(np.isfinite(got_o[0]))
    assert np.all(np.isneginf(got_lse[0]))

    # Non-empty rows match float64 oracle tightly
    np.testing.assert_allclose(got_o[1:], ref_o[1:], rtol=1.5e-2, atol=1.5e-2)
    np.testing.assert_allclose(got_lse[1:], ref_lse[1:], rtol=5e-3, atol=5e-3)

    # Multi-token causal speculative decode (Tq=3) + 3-D (B, Hq, D) shorthand
    q3_np = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((B, Hq, 3, head_dim)) * 0.4).astype(np.float32)))
    out3_g = sleek.attention(
        to_bf16_cuda(q3_np),
        cache.k_cache,
        cache.v_cache,
        page_table=pt_g,
        kv_lens=kvl_g,
        causal=True,
        softcap=softcap,
    )
    sleek.cuda.synchronize()
    ref3_o, _ = _ref_paged_decode_f64(q3_np, k_cache_ref, v_cache_ref, pt_np, kv_lens_np, causal=True, softcap=softcap)
    np.testing.assert_allclose(bf16_cuda_to_f32(out3_g), ref3_o, rtol=1.5e-2, atol=1.5e-2)

    q_3d = to_bf16_cuda(q_np[:, :, 0, :])
    out_3d = sleek.attention(q_3d, cache.k_cache, cache.v_cache, page_table=pt_g, kv_lens=kvl_g, softcap=softcap)
    sleek.cuda.synchronize()
    assert tuple(out_3d.shape) == (B, Hq, head_dim)
    assert np.array_equal(out_3d.view(sleek.uint16).cpu().numpy(), out_g.view(sleek.uint16).cpu().numpy()[:, :, 0, :])


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_r87_paged_kv_decode_cudagraph_dynamic_kv_lens_growth():
    """ONE captured CUDAGraph serves growing kv_lens across decode steps with 0 recompiles & 0 allocs."""
    rng = np.random.default_rng(8742)
    B, Hq, Hkv, D = 2, 8, 2, 64
    bs = 16
    cache = PagedKVCache.allocate(24, bs, Hkv, D)

    pt_np = np.array([[5, 2, 9, 1, 14, 7, 3, 11], [0, 8, 4, 12, 6, 15, 10, 13]], dtype=np.int32)
    pt_g = sleek.from_numpy(pt_np).to("cuda")
    kvl_g = sleek.from_numpy(np.array([16, 12], dtype=np.int32)).to("cuda")
    q_np = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((B, Hq, 1, D)) * 0.4).astype(np.float32)))
    q_g = to_bf16_cuda(q_np)
    out_g = sleek.empty((B, Hq, 1, D), dtype=sleek.bfloat16, device="cuda")

    # Fill full cache with deterministic random tokens
    k_ref = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((24, bs, Hkv, D)) * 0.3).astype(np.float32)))
    v_ref = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((24, bs, Hkv, D)) * 0.3).astype(np.float32)))
    cache.k_cache.copy_(to_bf16_cuda(k_ref))
    cache.v_cache.copy_(to_bf16_cuda(v_ref))

    # Warmup & capture ONE CUDAGraph
    sleek.attention(q_g, cache.k_cache, cache.v_cache, page_table=pt_g, kv_lens=kvl_g, out=out_g)
    sleek.cuda.synchronize()

    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g):
        with sleek.cuda.graph_region("decode/paged_kv_attn"):
            sleek.attention(q_g, cache.k_cache, cache.v_cache, page_table=pt_g, kv_lens=kvl_g, out=out_g)
    assert g.nodes == 1

    # Replay exact same graph while mutating kv_lens in-place across 5 decode steps (crossing block boundaries!)
    for step_lens in ([16, 12], [25, 31], [48, 49], [77, 64], [112, 95]):
        kvl_np = np.array(step_lens, dtype=np.int32)
        kvl_g.copy_(sleek.from_numpy(kvl_np))
        g.replay()
        sleek.cuda.synchronize()
        ref_o, _ = _ref_paged_decode_f64(q_np, k_ref, v_ref, pt_np, kvl_np)
        np.testing.assert_allclose(bf16_cuda_to_f32(out_g), ref_o, rtol=1.5e-2, atol=1.5e-2)

    # Validation guardrails: missing kv_lens or unsupported modifier fails loudly
    with pytest.raises(ValueError, match="BOTH page_table"):
        sleek.attention(q_g, cache.k_cache, cache.v_cache, page_table=pt_g)
    with pytest.raises(ValueError, match="does not support"):
        sleek.attention(q_g, cache.k_cache, cache.v_cache, page_table=pt_g, kv_lens=kvl_g, alibi=True)
