# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU AOT, offline fail-closed, and GPU verification for batched GQA prefill, ``GDPWorkspace.slice_for``, and 100K+ retrieval.

Zero PyTorch required (``SLEEK_DSL_BLOCK=torch`` clean):
  1. 6-target Blackwell CuTe AOT compile & audit of ``make_gqa_prefill_kernel`` across
     ``sm_120a``, ``sm_100a``, ``sm_100f``, ``sm_103a``, ``sm_103f``, and ``sm_107f``
     (``0 B`` spills, ``fence_lint`` & ``pdl_lint`` clean, ``len(list_attention_aot_specs(t)) == 6``).
  2. ``SLEEK_AOT_OFFLINE=1`` fail-closed verification against stale pre-change ``offline_index.json`` entries.
  3. GPU 4D ``bhsd`` & ``bshd`` ``attention.prefill`` with variable per-sequence ``pos_dev[B]``
     (``B in {1, 4, 16}``, ``T in {1, 8, 32}``, including ``H_q == 1`` disambiguation), FP64 parity,
     validation contracts, and ``CUDAGraph`` capture/replay with in-place ``pos_dev`` mutation.
  4. GPU ``GDPWorkspace.slice_for`` for ``B=1`` (``2048 -> 512, 128, 32, 8, 4``) and ``B=16`` (``T=64``)
     with zero allocations inside ``CUDAGraph`` capture and 0-bit scan parity.
  5. GPU ``batched_topk`` (``B=16, N=131072, k=32``) + ``gather_rows_bounded`` (``N=131072, D=1024``,
     BF16 & FP32) inside and outside ``CUDAGraph`` against exact NumPy reference.
"""
from __future__ import annotations

import gc
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

import sleek
from sleek import algorithms as alg, ssm
from sleek._aot import (
    compile_cute_factory_aot,
    dsl_ptx_for,
    offline_index_path,
    pin_offline_index,
    precompile_cute_factories,
)
from sleek.models import _attn_cute, attention as attn_mod
from sleek.ptx import supports_pdl
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16
from sleek_ptx import lint_text, pdl_lint_text

SIX_BLACKWELL_TARGETS = (
    "sm_120a",
    "sm_100a",
    "sm_100f",
    "sm_103a",
    "sm_103f",
    "sm_107f",
)


def _to_bf16_gpu(arr_f32: np.ndarray) -> sleek.Tensor:
    u16 = f32_to_bf16_u16(np.ascontiguousarray(arr_f32, dtype=np.float32))
    return sleek.from_numpy(u16).to("cuda").view(sleek.bfloat16)


def _bf16_bits(t: sleek.Tensor) -> np.ndarray:
    return t.view(sleek.uint16).cpu().numpy().copy()


def _bf16_to_f32(t: sleek.Tensor) -> np.ndarray:
    return bf16_u16_to_f32(_bf16_bits(t))


def _ref_batched_prefill_f64(
    q_f64: np.ndarray,
    k_bshd_f64: np.ndarray,
    v_bshd_f64: np.ndarray,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_offsets: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Exact FP64 batched causal GQA prefill: q[B, T, H_q, D], k/v[B, TKV, H_kv, D] -> out[B, T, H_q, D]."""
    B, T = q_f64.shape[0], q_f64.shape[1]
    tkv_cap = k_bshd_f64.shape[1]
    gqa = num_heads // num_kv_heads
    out = np.zeros((B, T, num_heads, head_dim), dtype=np.float64)
    for b in range(B):
        qoff = max(0, int(q_offsets[b]))
        for r in range(T):
            k_end = min(qoff + r + 1, tkv_cap)
            if k_end <= 0:
                continue
            for hq in range(num_heads):
                hkv = hq // gqa
                scores = (k_bshd_f64[b, :k_end, hkv, :] @ q_f64[b, r, hq]) * scale
                m = float(np.max(scores))
                ex = np.exp(scores - m)
                w = ex / float(np.sum(ex))
                out[b, r, hq] = w @ v_bshd_f64[b, :k_end, hkv, :]
    return out


# ---------------------------------------------------------------------------
# 1. CPU Compile Audit: 6 Blackwell Targets (0 B Spills, fence_lint, pdl_lint)
# ---------------------------------------------------------------------------


@pytest.mark.compile
def test_gqa_prefill_six_blackwell_targets_zero_spills_and_lint():
    """Compile ``make_gqa_prefill_kernel`` across all 6 Blackwell targets with 0 B spills and clean lint."""
    all_pf_specs: list[dict[str, object]] = []
    meta_rows: list[tuple[str, bool]] = []
    for target in SIX_BLACKWELL_TARGETS:
        for use_pdl in (True, False):
            specs = attn_mod.list_attention_aot_specs(target, pdl=use_pdl)
            assert len(specs) == 6, f"{target} (pdl={use_pdl}): expected 6 AOT specs, got {len(specs)}"
            pf_specs = [s for s in specs if s["qualname"] == "make_gqa_prefill_kernel"]
            assert len(pf_specs) == 1
            eff_pdl_spec = bool(use_pdl) and supports_pdl(target)
            expected_name = f"sleek_attn_gqa_prefill_v2{'' if eff_pdl_spec else '_nopdl'}"
            assert pf_specs[0]["name"] == expected_name, (
                f"{target} (pdl={use_pdl}): expected export_name={expected_name!r}, got {pf_specs[0]['name']!r}"
            )
            all_pf_specs.append(pf_specs[0])
            meta_rows.append((target, use_pdl))

    arts = precompile_cute_factories(all_pf_specs, max_workers=4)
    assert len(arts) == len(all_pf_specs)
    for (target, use_pdl), art in zip(meta_rows, arts, strict=True):
        assert not isinstance(art.stack_bytes, bool) and art.stack_bytes == 0, (
            f"{target}/{art.name} (pdl={use_pdl}): stack_bytes={art.stack_bytes}"
        )
        assert art.regs is not None and art.regs > 0, f"{target}/{art.name}: regs={art.regs}"
        assert art.so_path.is_file(), f"{target}/{art.name}: missing .so"
        assert "cutlass" not in art.name.lower(), f"symbol leak: {art.name}"

        ptx_src = dsl_ptx_for(art)
        assert ".visible .entry" in ptx_src
        eff_pdl = bool(use_pdl) and supports_pdl(target)
        if eff_pdl:
            pdl_rep = pdl_lint_text(ptx_src)
            assert pdl_rep.get("verdict") == "pass", f"{target}/{art.name}: pdl_lint failed: {pdl_rep}"
            assert pdl_rep.get("entry_wait_ok") is True, f"{target}/{art.name}: entry_wait_ok != True"

        fence_reps = lint_text(ptx_src)
        assert fence_reps, f"{target}/{art.name}: lint_text returned empty report"
        for rep in fence_reps:
            for sub_key in (
                "mbar_elect",
                "barriers",
                "pdl",
                "tcgen05",
                "isa",
                "anti_hack",
                "cp_async",
                "bulk",
                "proxy_fence",
                "tensormap",
            ):
                viols = rep.get(sub_key, {}).get("violations", [])
                assert not viols, f"{target}/{art.name} (pdl={use_pdl}): {sub_key} violations: {viols}"
            if eff_pdl:
                assert rep.get("pdl", {}).get("entry_wait_ok") is True


# ---------------------------------------------------------------------------
# 2. CPU: SLEEK_AOT_OFFLINE=1 Fail-Closed on Stale Pre-Change offline_index.json
# ---------------------------------------------------------------------------


@pytest.mark.compile
def test_gqa_prefill_offline_index_stale_entry_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify ``SLEEK_AOT_OFFLINE=1`` loads fresh pinned artifacts and fails closed on stale pre-change entries."""
    target = "sm_120a"
    fresh_cache = tmp_path / "fresh_cache"
    specs = attn_mod.list_attention_aot_specs(target, pdl=True, cache_dir=fresh_cache)
    pf_spec = [s for s in specs if s["qualname"] == "make_gqa_prefill_kernel"][0]

    # 1. Online compile into fresh_cache -> creates valid artifact + offline_index.json
    monkeypatch.delenv("SLEEK_AOT_OFFLINE", raising=False)
    monkeypatch.delenv("SLEEK_PRECOMPILED_ONLY", raising=False)
    art = compile_cute_factory_aot(**pf_spec)
    assert not isinstance(art.stack_bytes, bool) and art.stack_bytes == 0

    idx_path = offline_index_path(fresh_cache, target)
    assert idx_path.is_file(), f"missing offline_index.json at {idx_path}"
    idx_doc = json.loads(idx_path.read_text(encoding="utf-8"))
    entries = idx_doc.get("entries", {})
    assert len(entries) == 1
    logical_key, fresh_entry = next(iter(entries.items()))

    # 2. Offline mode against the valid fresh cache succeeds
    monkeypatch.setenv("SLEEK_AOT_OFFLINE", "1")
    art_offline = compile_cute_factory_aot(**pf_spec)
    assert art_offline.so_path == art.so_path

    # 3. Build a stale pre-change cache dir: old cache_key directory + stale mod_sha256 in offline_index.json
    stale_cache = tmp_path / "stale_cache"
    stale_ckey = "0123456789abcdef01234567"
    stale_dir_name = f"{art.name}_{stale_ckey}"
    stale_entry_dir = stale_cache / target / stale_dir_name
    shutil.copytree(art.so_path.parent, stale_entry_dir)

    meta_path = stale_entry_dir / "aot_meta.json"
    meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_obj["cache_key"] = stale_ckey
    meta_path.write_text(json.dumps(meta_obj, indent=1, sort_keys=True), encoding="utf-8")

    stale_entry = dict(fresh_entry)
    stale_entry["cache_key"] = stale_ckey
    stale_entry["entry_dir"] = stale_dir_name
    stale_entry["mod_sha256"] = "0" * 64  # Simulates pre-change _attn_cute.py source hash
    pin_offline_index(stale_cache, target, {logical_key: stale_entry})

    stale_spec = dict(pf_spec)
    stale_spec["cache_dir"] = stale_cache
    with pytest.raises(RuntimeError, match="does not match current source/dependency hashes"):
        compile_cute_factory_aot(**stale_spec)


# ---------------------------------------------------------------------------
# 3. GPU: Batched 4D bhsd/bshd attention.prefill, Variable pos_dev[B], H_q==1, CUDAGraph
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("B", [1, 4, 16])
@pytest.mark.parametrize("T", [1, 8, 32])
@pytest.mark.parametrize("kv_layout", ["bhsd", "bshd"])
def test_prefill_batched_4d_variable_pos_dev_fp64_parity_gpu(B: int, T: int, kv_layout: str):
    """Verify 4D batched ``attention.prefill`` (bhsd & bshd) with variable per-sequence ``pos_dev[B]`` vs FP64."""
    rng = np.random.default_rng(7000 + B * 53 + T * 13 + (100 if kv_layout == "bshd" else 0))
    hq, hkv, hd = 8, 2, 64
    max_seq = 96
    scale = 1.0 / math.sqrt(float(hd))

    pos_np = np.array([(b * 11 + 3) % (max_seq - T - 2) for b in range(B)], dtype=np.int32)
    kc_bshd_np = rng.standard_normal((B, max_seq, hkv, hd)).astype(np.float32) * 0.3
    vc_bshd_np = rng.standard_normal((B, max_seq, hkv, hd)).astype(np.float32) * 0.3
    q_np = rng.standard_normal((B, T, hq, hd)).astype(np.float32) * 0.35

    cache = attn_mod.KVCache.allocate(1, max_seq, hkv, hd, batch_size=B, layout=kv_layout, device="cuda")
    if kv_layout == "bhsd":
        cache.k[0].copy_(_to_bf16_gpu(np.transpose(kc_bshd_np, (0, 2, 1, 3))))
        cache.v[0].copy_(_to_bf16_gpu(np.transpose(vc_bshd_np, (0, 2, 1, 3))))
    else:
        cache.k[0].copy_(_to_bf16_gpu(kc_bshd_np))
        cache.v[0].copy_(_to_bf16_gpu(vc_bshd_np))

    q_3d = _to_bf16_gpu(q_np.reshape(B, T, hq * hd))
    q_4d = q_3d.view(B, T, hq, hd)
    pos_g = sleek.from_numpy(pos_np).to("cuda")
    out_3d = sleek.empty((B, T, hq * hd), dtype=sleek.bfloat16, device="cuda")
    out_4d = sleek.empty((B, T, hq, hd), dtype=sleek.bfloat16, device="cuda")

    attn_mod.prefill(
        q_3d,
        cache.k[0],
        cache.v[0],
        out_3d,
        num_heads=hq,
        num_kv_heads=hkv,
        head_dim=hd,
        pos_dev=pos_g,
        kv_layout=kv_layout,
        scale=scale,
    )
    attn_mod.prefill(
        q_4d,
        cache.k[0],
        cache.v[0],
        out_4d,
        num_heads=hq,
        num_kv_heads=hkv,
        head_dim=hd,
        pos_dev=pos_g,
        kv_layout=kv_layout,
        scale=scale,
    )
    sleek.cuda.synchronize()

    # 3D and 4D q/out views must be 0-bit identical
    np.testing.assert_array_equal(_bf16_bits(out_3d).reshape(B, T, hq, hd), _bf16_bits(out_4d))

    q_f64 = bf16_u16_to_f32(_bf16_bits(q_3d)).reshape(B, T, hq, hd).astype(np.float64)
    kc_bits = _bf16_bits(cache.k[0])
    vc_bits = _bf16_bits(cache.v[0])
    if kv_layout == "bhsd":
        k_f64 = bf16_u16_to_f32(np.transpose(kc_bits, (0, 2, 1, 3))).astype(np.float64)
        v_f64 = bf16_u16_to_f32(np.transpose(vc_bits, (0, 2, 1, 3))).astype(np.float64)
    else:
        k_f64 = bf16_u16_to_f32(kc_bits).astype(np.float64)
        v_f64 = bf16_u16_to_f32(vc_bits).astype(np.float64)

    ref = _ref_batched_prefill_f64(
        q_f64,
        k_f64,
        v_f64,
        num_heads=hq,
        num_kv_heads=hkv,
        head_dim=hd,
        q_offsets=pos_np,
        scale=scale,
    )
    got = _bf16_to_f32(out_3d).reshape(B, T, hq, hd)
    max_err = float(np.max(np.abs(got - ref)))
    assert max_err < 2.0e-2, f"B={B} T={T} layout={kv_layout} max_err={max_err}"


@pytest.mark.gpu
def test_prefill_hq1_disambiguation_and_layout_parity_gpu():
    """Verify ``H_q == 1`` disambiguation strictly by ``k_cache.ndim`` (2D/3D vs 4D bhsd/bshd) + lockstep/scalar."""
    rng = np.random.default_rng(7404)
    B, T, hq, hkv, hd, max_seq = 4, 8, 1, 1, 64, 48
    scale = 1.0 / math.sqrt(float(hd))
    pos_np = np.array([2, 11, 20, 31], dtype=np.int32)

    kc_bshd_np = rng.standard_normal((B, max_seq, hkv, hd)).astype(np.float32) * 0.35
    vc_bshd_np = rng.standard_normal((B, max_seq, hkv, hd)).astype(np.float32) * 0.35
    q_np = rng.standard_normal((B, T, hq, hd)).astype(np.float32) * 0.35

    c_bhsd = attn_mod.KVCache.allocate(1, max_seq, hkv, hd, batch_size=B, layout="bhsd", device="cuda")
    c_bshd = attn_mod.KVCache.allocate(1, max_seq, hkv, hd, batch_size=B, layout="bshd", device="cuda")
    c_bhsd.k[0].copy_(_to_bf16_gpu(np.transpose(kc_bshd_np, (0, 2, 1, 3))))
    c_bhsd.v[0].copy_(_to_bf16_gpu(np.transpose(vc_bshd_np, (0, 2, 1, 3))))
    c_bshd.k[0].copy_(_to_bf16_gpu(kc_bshd_np))
    c_bshd.v[0].copy_(_to_bf16_gpu(vc_bshd_np))

    # Ambiguous 3D shape (4, 8, 64): with 4D k_cache, MUST be interpreted as (B=4, T=8, H_q*D=64)!
    q_3d = _to_bf16_gpu(q_np.reshape(B, T, hd))
    q_4d = q_3d.view(B, T, 1, hd)
    pos_g = sleek.from_numpy(pos_np).to("cuda")
    o_bhsd = sleek.empty((B, T, hd), dtype=sleek.bfloat16, device="cuda")
    o_bshd = sleek.empty((B, T, 1, hd), dtype=sleek.bfloat16, device="cuda")

    attn_mod.prefill(
        q_3d, c_bhsd.k[0], c_bhsd.v[0], o_bhsd, num_heads=1, num_kv_heads=1, head_dim=hd, pos_dev=pos_g, kv_layout="bhsd", scale=scale
    )
    attn_mod.prefill(
        q_4d, c_bshd.k[0], c_bshd.v[0], o_bshd, num_heads=1, num_kv_heads=1, head_dim=hd, pos_dev=pos_g, kv_layout="bshd", scale=scale
    )
    sleek.cuda.synchronize()
    np.testing.assert_array_equal(_bf16_bits(o_bhsd), _bf16_bits(o_bshd).reshape(B, T, hd))

    q_f64 = bf16_u16_to_f32(_bf16_bits(q_3d)).reshape(B, T, 1, hd).astype(np.float64)
    k_f64 = bf16_u16_to_f32(_bf16_bits(c_bshd.k[0])).astype(np.float64)
    v_f64 = bf16_u16_to_f32(_bf16_bits(c_bshd.v[0])).astype(np.float64)
    ref = _ref_batched_prefill_f64(q_f64, k_f64, v_f64, num_heads=1, num_kv_heads=1, head_dim=hd, q_offsets=pos_np, scale=scale)
    assert float(np.max(np.abs(_bf16_to_f32(o_bhsd).reshape(B, T, 1, hd) - ref))) < 2.0e-2

    # 2D/3D B=1 cache with H_q == 1: 3D q=(T, 1, HD) MUST be interpreted as (T=8, H_q=1, HD=64)!
    k_2d = _to_bf16_gpu(kc_bshd_np[0].reshape(max_seq, hd))
    v_2d = _to_bf16_gpu(vc_bshd_np[0].reshape(max_seq, hd))
    k_3d = k_2d.view(max_seq, 1, hd)
    v_3d = v_2d.view(max_seq, 1, hd)
    q1_2d = _to_bf16_gpu(q_np[0].reshape(T, hd))
    q1_3d = q1_2d.view(T, 1, hd)
    p1 = sleek.from_numpy(np.array([pos_np[0]], dtype=np.int32)).to("cuda")
    o1_2d = sleek.empty((T, hd), dtype=sleek.bfloat16, device="cuda")
    o1_3d = sleek.empty((T, 1, hd), dtype=sleek.bfloat16, device="cuda")
    attn_mod.prefill(q1_2d, k_2d, v_2d, o1_2d, num_heads=1, num_kv_heads=1, head_dim=hd, pos_dev=p1, scale=scale)
    attn_mod.prefill(q1_3d, k_3d, v_3d, o1_3d, num_heads=1, num_kv_heads=1, head_dim=hd, pos_dev=p1, scale=scale)
    sleek.cuda.synchronize()
    np.testing.assert_array_equal(_bf16_bits(o1_2d), _bf16_bits(o1_3d).reshape(T, hd))
    np.testing.assert_array_equal(_bf16_bits(o1_2d), _bf16_bits(o_bhsd)[0])

    # Scalar q_offset + lockstep pos_dev[1] on 4D cache
    o_scalar = sleek.empty((B, T, hd), dtype=sleek.bfloat16, device="cuda")
    o_lockstep = sleek.empty((B, T, hd), dtype=sleek.bfloat16, device="cuda")
    p_lock = sleek.from_numpy(np.array([9], dtype=np.int32)).to("cuda")
    attn_mod.prefill(
        q_3d, c_bhsd.k[0], c_bhsd.v[0], o_scalar, num_heads=1, num_kv_heads=1, head_dim=hd, q_offset=9, kv_layout="bhsd", scale=scale
    )
    attn_mod.prefill(
        q_3d, c_bhsd.k[0], c_bhsd.v[0], o_lockstep, num_heads=1, num_kv_heads=1, head_dim=hd, pos_dev=p_lock, kv_layout="bhsd", scale=scale
    )
    sleek.cuda.synchronize()
    np.testing.assert_array_equal(_bf16_bits(o_scalar), _bf16_bits(o_lockstep))


@pytest.mark.gpu
@pytest.mark.parametrize("kv_layout", ["bhsd", "bshd"])
def test_prefill_batched_4d_cudagraph_replay_inplace_pos_dev_gpu(kv_layout: str):
    """Capture ``kv_write`` + 4D ``attention.prefill(pos_dev=pos_dev)`` in CUDAGraph and replay across in-place pos_dev mutations."""
    rng = np.random.default_rng(7555 + (1 if kv_layout == "bshd" else 0))
    B, T, hq, hkv, hd, max_seq = 8, 8, 12, 4, 128, 96
    scale = 1.0 / math.sqrt(float(hd))

    kc_bshd_np = rng.standard_normal((B, max_seq, hkv, hd)).astype(np.float32) * 0.25
    vc_bshd_np = rng.standard_normal((B, max_seq, hkv, hd)).astype(np.float32) * 0.25
    q_chunk = _to_bf16_gpu(rng.standard_normal((B, T, hq * hd)).astype(np.float32) * 0.3)
    k_chunk = _to_bf16_gpu(rng.standard_normal((B, T, hkv * hd)).astype(np.float32) * 0.3)
    v_chunk = _to_bf16_gpu(rng.standard_normal((B, T, hkv * hd)).astype(np.float32) * 0.3)

    c_e = attn_mod.KVCache.allocate(1, max_seq, hkv, hd, batch_size=B, layout=kv_layout, device="cuda")
    c_g = attn_mod.KVCache.allocate(1, max_seq, hkv, hd, batch_size=B, layout=kv_layout, device="cuda")
    init_k = _to_bf16_gpu(np.transpose(kc_bshd_np, (0, 2, 1, 3)) if kv_layout == "bhsd" else kc_bshd_np)
    init_v = _to_bf16_gpu(np.transpose(vc_bshd_np, (0, 2, 1, 3)) if kv_layout == "bhsd" else vc_bshd_np)
    c_e.k[0].copy_(init_k)
    c_e.v[0].copy_(init_v)
    c_g.k[0].copy_(init_k)
    c_g.v[0].copy_(init_v)

    pos_steps = (
        np.array([0, 4, 8, 12, 16, 20, 24, 28], dtype=np.int32),
        np.array([8, 12, 16, 20, 24, 28, 32, 36], dtype=np.int32),
        np.array([16, 20, 24, 28, 32, 36, 40, 44], dtype=np.int32),
    )
    pos_g = sleek.from_numpy(pos_steps[0]).to("cuda")
    out_e = sleek.empty((B, T, hq * hd), dtype=sleek.bfloat16, device="cuda")
    out_g = sleek.empty((B, T, hq * hd), dtype=sleek.bfloat16, device="cuda")

    # Warm up AOT kernels before capture
    st = sleek.cuda.Stream()
    with sleek.cuda.stream(st):
        attn_mod.kv_write(k_chunk, v_chunk, pos_g, c_e.k[0], c_e.v[0], kv_layout=kv_layout, stream=st)
        attn_mod.prefill(
            q_chunk,
            c_e.k[0],
            c_e.v[0],
            out_e,
            num_heads=hq,
            num_kv_heads=hkv,
            head_dim=hd,
            pos_dev=pos_g,
            kv_layout=kv_layout,
            scale=scale,
            stream=st,
        )
    st.synchronize()
    # Reset c_e back to init before comparing steps
    c_e.k[0].copy_(init_k)
    c_e.v[0].copy_(init_v)

    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g, stream=st):
        attn_mod.kv_write(k_chunk, v_chunk, pos_g, c_g.k[0], c_g.v[0], kv_layout=kv_layout, stream=st)
        attn_mod.prefill(
            q_chunk,
            c_g.k[0],
            c_g.v[0],
            out_g,
            num_heads=hq,
            num_kv_heads=hkv,
            head_dim=hd,
            pos_dev=pos_g,
            kv_layout=kv_layout,
            scale=scale,
            stream=st,
        )

    for step_pos in pos_steps:
        pos_g.copy_(sleek.from_numpy(step_pos))
        attn_mod.kv_write(k_chunk, v_chunk, pos_g, c_e.k[0], c_e.v[0], kv_layout=kv_layout)
        attn_mod.prefill(
            q_chunk,
            c_e.k[0],
            c_e.v[0],
            out_e,
            num_heads=hq,
            num_kv_heads=hkv,
            head_dim=hd,
            pos_dev=pos_g,
            kv_layout=kv_layout,
            scale=scale,
        )
        sleek.cuda.synchronize()
        g.replay(st)
        st.synchronize()
        np.testing.assert_array_equal(_bf16_bits(out_g), _bf16_bits(out_e))


@pytest.mark.gpu
def test_prefill_validation_contracts_and_empty_early_return_gpu():
    """Verify strict int/bool validation, pos_dev+q_offset rejection, transposed 3D rejection, overlap, bounds, and empty early-return."""
    B, T, hq, hkv, hd, max_seq = 2, 4, 4, 2, 64, 16
    q_2d = sleek.zeros((T, hq * hd), dtype=sleek.bfloat16, device="cuda")
    k_2d = sleek.zeros((max_seq, hkv * hd), dtype=sleek.bfloat16, device="cuda")
    v_2d = sleek.zeros((max_seq, hkv * hd), dtype=sleek.bfloat16, device="cuda")
    o_2d = sleek.zeros((T, hq * hd), dtype=sleek.bfloat16, device="cuda")
    pos_1 = sleek.from_numpy(np.array([0], dtype=np.int32)).to("cuda")

    # 1. bool / non-int rejection unconditionally BEFORE pos_dev + q_offset check
    for fn_call in (attn_mod.prefill, _attn_cute.gqa_prefill_launch):
        for bad_kw in (
            {"num_heads": True, "num_kv_heads": 1, "head_dim": 64},
            {"num_heads": 4, "num_kv_heads": True, "head_dim": 64},
            {"num_heads": 4, "num_kv_heads": 2, "head_dim": True},
            {"num_heads": 4, "num_kv_heads": 2, "head_dim": 64, "q_offset": True},
            {"num_heads": 4, "num_kv_heads": 2, "head_dim": 64, "q_offset": False, "pos_dev": pos_1},
            {"num_heads": 4, "num_kv_heads": 2, "head_dim": 64, "q_offset": 1.0, "pos_dev": pos_1},
        ):
            with pytest.raises(ValueError, match="must be an int"):
                fn_call(q_2d, k_2d, v_2d, o_2d, **bad_kw)

        # 2. pos_dev is not None and q_offset != 0 rejected in BOTH functions
        with pytest.raises(ValueError, match="q_offset must be 0"):
            fn_call(q_2d, k_2d, v_2d, o_2d, num_heads=hq, num_kv_heads=hkv, head_dim=hd, q_offset=2, pos_dev=pos_1)

        # 3. Transposed 3D k_cache (max_seq, HD, hkv) rejected
        k_bad_3d = sleek.zeros((max_seq, hd, hkv), dtype=sleek.bfloat16, device="cuda")
        v_bad_3d = sleek.zeros((max_seq, hd, hkv), dtype=sleek.bfloat16, device="cuda")
        with pytest.raises(ValueError, match="2D/3D k_cache shape"):
            fn_call(q_2d, k_bad_3d, v_bad_3d, o_2d, num_heads=hq, num_kv_heads=hkv, head_dim=hd)

        # 4. 4D k_cache with 2D q rejected; 2D k_cache with 4D q rejected
        k_4d = sleek.zeros((B, hkv, max_seq, hd), dtype=sleek.bfloat16, device="cuda")
        v_4d = sleek.zeros((B, hkv, max_seq, hd), dtype=sleek.bfloat16, device="cuda")
        q_4d = sleek.zeros((B, T, hq, hd), dtype=sleek.bfloat16, device="cuda")
        o_4d = sleek.zeros((B, T, hq, hd), dtype=sleek.bfloat16, device="cuda")
        with pytest.raises(ValueError, match="4D k_cache expects"):
            fn_call(q_2d, k_4d, v_4d, o_4d, num_heads=hq, num_kv_heads=hkv, head_dim=hd)
        with pytest.raises(ValueError, match="2D/3D k_cache expects"):
            fn_call(q_4d, k_2d, v_2d, o_2d, num_heads=hq, num_kv_heads=hkv, head_dim=hd)

        # 5. Aliasing / overlap rejection (out vs q, k_cache, v_cache, pos_dev)
        with pytest.raises(ValueError, match="overlap"):
            fn_call(q_2d, k_2d, v_2d, q_2d, num_heads=hq, num_kv_heads=hkv, head_dim=hd)
        k_alias_o = k_2d[:T].view(T, hkv * hd)
        q_alias_2 = sleek.zeros((T, hkv * hd), dtype=sleek.bfloat16, device="cuda")
        with pytest.raises(ValueError, match="overlap"):
            fn_call(q_alias_2, k_2d, v_2d, k_alias_o, num_heads=hkv, num_kv_heads=hkv, head_dim=hd)
        v_alias_o = v_2d[:T].view(T, hkv * hd)
        with pytest.raises(ValueError, match="overlap"):
            fn_call(q_alias_2, k_2d, v_2d, v_alias_o, num_heads=hkv, num_kv_heads=hkv, head_dim=hd)
        # Overlap between out and pos_dev (2 elements of bf16 == 4 bytes == 1 int32)
        shared_u8 = sleek.zeros((16,), dtype=sleek.uint8, device="cuda")
        pos_shared = shared_u8[:4].view(sleek.int32)
        out_shared = shared_u8[:4].view(sleek.bfloat16).view(1, 2)
        q_small = sleek.zeros((1, 2), dtype=sleek.bfloat16, device="cuda")
        k_small = sleek.zeros((4, 2), dtype=sleek.bfloat16, device="cuda")
        v_small = sleek.zeros((4, 2), dtype=sleek.bfloat16, device="cuda")
        with pytest.raises(ValueError, match="overlap"):
            fn_call(q_small, k_small, v_small, out_shared, num_heads=1, num_kv_heads=1, head_dim=2, pos_dev=pos_shared)

        # 6. Bounds: hq > 0x7FFFFFFF, q_offset > 0x7FFFFFFF, T > 65535, B > 65535
        with pytest.raises(ValueError, match="exceeds|in \\[0"):
            fn_call(q_2d, k_2d, v_2d, o_2d, num_heads=hq, num_kv_heads=hkv, head_dim=hd, q_offset=0x80000000)

    with pytest.raises(ValueError, match="exceeds"):
        _attn_cute.gqa_prefill_launch(q_2d, k_2d, v_2d, o_2d, num_heads=0x80000000, num_kv_heads=1, head_dim=1)

    q_big_t = sleek.empty((65536, 1, 1), dtype=sleek.bfloat16, device="cuda")
    k_big_t = sleek.empty((65536, 1, 1), dtype=sleek.bfloat16, device="cuda")
    v_big_t = sleek.empty((65536, 1, 1), dtype=sleek.bfloat16, device="cuda")
    o_big_t = sleek.empty((65536, 1, 1), dtype=sleek.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="65535"):
        attn_mod.prefill(q_big_t, k_big_t, v_big_t, o_big_t, num_heads=1, num_kv_heads=1, head_dim=1)

    q_big_b = sleek.empty((65536, 1, 1, 1), dtype=sleek.bfloat16, device="cuda")
    k_big_b = sleek.empty((65536, 1, 1, 1), dtype=sleek.bfloat16, device="cuda")
    v_big_b = sleek.empty((65536, 1, 1, 1), dtype=sleek.bfloat16, device="cuda")
    o_big_b = sleek.empty((65536, 1, 1, 1), dtype=sleek.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="65535"):
        attn_mod.prefill(q_big_b, k_big_b, v_big_b, o_big_b, num_heads=1, num_kv_heads=1, head_dim=1)

    # 7. Early return when B == 0 or T == 0 (after validation)
    q_t0 = sleek.empty((B, 0, hq * hd), dtype=sleek.bfloat16, device="cuda")
    o_t0 = sleek.empty((B, 0, hq * hd), dtype=sleek.bfloat16, device="cuda")
    k_4d_ok = sleek.zeros((B, hkv, max_seq, hd), dtype=sleek.bfloat16, device="cuda")
    v_4d_ok = sleek.zeros((B, hkv, max_seq, hd), dtype=sleek.bfloat16, device="cuda")
    ret_t0 = attn_mod.prefill(q_t0, k_4d_ok, v_4d_ok, o_t0, num_heads=hq, num_kv_heads=hkv, head_dim=hd)
    assert ret_t0 is o_t0

    q_b0 = sleek.empty((0, T, hq * hd), dtype=sleek.bfloat16, device="cuda")
    o_b0 = sleek.empty((0, T, hq * hd), dtype=sleek.bfloat16, device="cuda")
    k_b0 = sleek.empty((0, hkv, max_seq, hd), dtype=sleek.bfloat16, device="cuda")
    v_b0 = sleek.empty((0, hkv, max_seq, hd), dtype=sleek.bfloat16, device="cuda")
    ret_b0 = attn_mod.prefill(q_b0, k_b0, v_b0, o_b0, num_heads=hq, num_kv_heads=hkv, head_dim=hd, pos_dev=pos_1)
    assert ret_b0 is o_b0


@pytest.mark.gpu
@pytest.mark.parametrize("kv_layout", ["bhsd", "bshd"])
def test_prefill_batched_4d_pos_dev_clamping_gpu(kv_layout: str):
    """Verify negative ``pos_dev[b]`` clamps to 0 and ``pos_dev[b] >= max_seq`` clamps to ``max_seq`` cleanly."""
    rng = np.random.default_rng(7711 + (1 if kv_layout == "bshd" else 0))
    hq, hkv, hd, T, max_seq = 8, 2, 64, 4, 32
    pos_raw = np.array([-5, -1, 0, max_seq - 1, max_seq, max_seq + 100, 0x7FFFFFFF], dtype=np.int32)
    pos_clamped_ref = np.array([0, 0, 0, max_seq - 1, max_seq - 1, max_seq - 1, max_seq - 1], dtype=np.int32)
    B = int(pos_raw.size)
    scale = 1.0 / math.sqrt(float(hd))

    kc_bshd_np = rng.standard_normal((B, max_seq, hkv, hd)).astype(np.float32) * 0.3
    vc_bshd_np = rng.standard_normal((B, max_seq, hkv, hd)).astype(np.float32) * 0.3
    q_np = rng.standard_normal((B, T, hq, hd)).astype(np.float32) * 0.35

    cache = attn_mod.KVCache.allocate(1, max_seq, hkv, hd, batch_size=B, layout=kv_layout, device="cuda")
    if kv_layout == "bhsd":
        cache.k[0].copy_(_to_bf16_gpu(np.transpose(kc_bshd_np, (0, 2, 1, 3))))
        cache.v[0].copy_(_to_bf16_gpu(np.transpose(vc_bshd_np, (0, 2, 1, 3))))
    else:
        cache.k[0].copy_(_to_bf16_gpu(kc_bshd_np))
        cache.v[0].copy_(_to_bf16_gpu(vc_bshd_np))

    q_g = _to_bf16_gpu(q_np.reshape(B, T, hq * hd))
    out_raw = sleek.empty((B, T, hq * hd), dtype=sleek.bfloat16, device="cuda")
    out_ref = sleek.empty((B, T, hq * hd), dtype=sleek.bfloat16, device="cuda")
    pos_raw_g = sleek.from_numpy(pos_raw).to("cuda")
    pos_ref_g = sleek.from_numpy(pos_clamped_ref).to("cuda")

    attn_mod.prefill(
        q_g, cache.k[0], cache.v[0], out_raw,
        num_heads=hq, num_kv_heads=hkv, head_dim=hd, pos_dev=pos_raw_g, kv_layout=kv_layout, scale=scale,
    )
    attn_mod.prefill(
        q_g, cache.k[0], cache.v[0], out_ref,
        num_heads=hq, num_kv_heads=hkv, head_dim=hd, pos_dev=pos_ref_g, kv_layout=kv_layout, scale=scale,
    )
    sleek.cuda.synchronize()

    # Exact 0-bit parity with clamped positions + finite values + FP64 oracle parity
    np.testing.assert_array_equal(_bf16_bits(out_raw), _bf16_bits(out_ref))
    got = _bf16_to_f32(out_raw).reshape(B, T, hq, hd)
    assert bool(np.all(np.isfinite(got)))

    q_f64 = bf16_u16_to_f32(_bf16_bits(q_g)).reshape(B, T, hq, hd).astype(np.float64)
    kc_bits = _bf16_bits(cache.k[0])
    vc_bits = _bf16_bits(cache.v[0])
    if kv_layout == "bhsd":
        k_f64 = bf16_u16_to_f32(np.transpose(kc_bits, (0, 2, 1, 3))).astype(np.float64)
        v_f64 = bf16_u16_to_f32(np.transpose(vc_bits, (0, 2, 1, 3))).astype(np.float64)
    else:
        k_f64 = bf16_u16_to_f32(kc_bits).astype(np.float64)
        v_f64 = bf16_u16_to_f32(vc_bits).astype(np.float64)
    ref = _ref_batched_prefill_f64(
        q_f64, k_f64, v_f64, num_heads=hq, num_kv_heads=hkv, head_dim=hd, q_offsets=pos_raw, scale=scale
    )
    assert float(np.max(np.abs(got - ref))) < 2.0e-2


@pytest.mark.gpu
def test_prefill_lse_and_sibling_aliasing_rejection_gpu():
    """Verify ``attention.prefill`` ``lse`` aliasing rejection + sibling overlap guards across ``_attn_cute``."""
    # 1. attention.prefill hosted-TC lse aliasing against ALL of (out, q, k, v)
    T, hq, hkv, hd = 16, 4, 2, 64
    q_tc = sleek.zeros((T, hq * hd), dtype=sleek.bfloat16, device="cuda")
    k_tc = sleek.zeros((T, hkv * hd), dtype=sleek.bfloat16, device="cuda")
    v_tc = sleek.zeros((T, hkv * hd), dtype=sleek.bfloat16, device="cuda")
    o_tc = sleek.zeros((T, hq * hd), dtype=sleek.bfloat16, device="cuda")
    lse_nbytes = T * hq * 4
    for alias_src in (o_tc, q_tc, k_tc, v_tc):
        lse_front = alias_src.view(sleek.uint8).reshape(-1)[:lse_nbytes].view(sleek.float32).view(T, hq)
        lse_mid = alias_src.view(sleek.uint8).reshape(-1)[64 : 64 + lse_nbytes].view(sleek.float32).view(T, hq)
        for bad_lse in (lse_front, lse_mid):
            with pytest.raises(ValueError, match="lse.*overlap"):
                attn_mod.prefill(
                    q_tc, k_tc, v_tc, o_tc,
                    num_heads=hq, num_kv_heads=hkv, head_dim=hd, lse=bad_lse, use_tc=True,
                )

    # 2. kv_write overlap guards: k_cache/v_cache pairwise and vs k_in/v_in/pos_dev
    max_seq = 8
    kv_dim = hkv * hd
    k_in = sleek.zeros((1, kv_dim), dtype=sleek.bfloat16, device="cuda")
    v_in = sleek.zeros((1, kv_dim), dtype=sleek.bfloat16, device="cuda")
    kc = sleek.zeros((max_seq, kv_dim), dtype=sleek.bfloat16, device="cuda")
    vc = sleek.zeros((max_seq, kv_dim), dtype=sleek.bfloat16, device="cuda")
    pos_1 = sleek.from_numpy(np.array([0], dtype=np.int32)).to("cuda")
    with pytest.raises(ValueError, match="overlap"):
        attn_mod.kv_write(k_in, v_in, pos_1, kc, kc)
    with pytest.raises(ValueError, match="overlap"):
        attn_mod.kv_write(kc[:1], v_in, pos_1, kc, vc)
    with pytest.raises(ValueError, match="overlap"):
        attn_mod.kv_write(k_in, vc[:1], pos_1, kc, vc)
    pos_in_kc = kc.view(sleek.uint8).reshape(-1)[:4].view(sleek.int32)
    with pytest.raises(ValueError, match="overlap"):
        attn_mod.kv_write(k_in, v_in, pos_in_kc, kc, vc)
    pos_in_vc = vc.view(sleek.uint8).reshape(-1)[:4].view(sleek.int32)
    with pytest.raises(ValueError, match="overlap"):
        attn_mod.kv_write(k_in, v_in, pos_in_vc, kc, vc)

    # 3. decode_fused overlap guards: k_cache/v_cache/out pairwise and vs q/k_cur/v_cur/pos_dev
    q_d = sleek.zeros((1, hq * hd), dtype=sleek.bfloat16, device="cuda")
    o_d = sleek.zeros((1, hq * hd), dtype=sleek.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="overlap"):
        attn_mod.decode_fused(q_d, k_in, v_in, kc, kc, pos_1, o_d, num_heads=hq, num_kv_heads=hkv, head_dim=hd)
    with pytest.raises(ValueError, match="overlap"):
        attn_mod.decode_fused(q_d, k_in, v_in, kc, vc, pos_1, q_d, num_heads=hq, num_kv_heads=hkv, head_dim=hd)
    o_in_kc = kc[:2].view(1, hq * hd)
    with pytest.raises(ValueError, match="overlap"):
        attn_mod.decode_fused(q_d, k_in, v_in, kc, vc, pos_1, o_in_kc, num_heads=hq, num_kv_heads=hkv, head_dim=hd)
    o_in_vc = vc[:2].view(1, hq * hd)
    with pytest.raises(ValueError, match="overlap"):
        attn_mod.decode_fused(q_d, k_in, v_in, kc, vc, pos_1, o_in_vc, num_heads=hq, num_kv_heads=hkv, head_dim=hd)
    with pytest.raises(ValueError, match="overlap"):
        attn_mod.decode_fused(q_d, kc[:1], v_in, kc, vc, pos_1, o_d, num_heads=hq, num_kv_heads=hkv, head_dim=hd)
    with pytest.raises(ValueError, match="overlap"):
        attn_mod.decode_fused(q_d, k_in, vc[:1], kc, vc, pos_1, o_d, num_heads=hq, num_kv_heads=hkv, head_dim=hd)
    pos_in_o = o_d.view(sleek.uint8).reshape(-1)[:4].view(sleek.int32)
    with pytest.raises(ValueError, match="overlap"):
        attn_mod.decode_fused(q_d, k_in, v_in, kc, vc, pos_in_o, o_d, num_heads=hq, num_kv_heads=hkv, head_dim=hd)

    # 4. decode (split-KV) overlap guards: part_o/part_ml/out pairwise and vs q/k_cache/v_cache/pos_dev
    n_splits = 4
    part_o = sleek.zeros((hq * n_splits, hd), dtype=sleek.float32, device="cuda")
    part_ml = sleek.zeros((hq * n_splits, 2), dtype=sleek.float32, device="cuda")
    pml_in_po = part_o.view(-1)[: hq * n_splits * 2].view(hq * n_splits, 2)
    with pytest.raises(ValueError, match="overlap"):
        attn_mod.decode(q_d, kc, vc, pos_1, part_o, pml_in_po, o_d, num_heads=hq, num_kv_heads=hkv, head_dim=hd, n_splits=n_splits)
    o_in_po = part_o.view(sleek.uint8).reshape(-1)[: hq * hd * 2].view(sleek.bfloat16).view(1, hq * hd)
    with pytest.raises(ValueError, match="overlap"):
        attn_mod.decode(q_d, kc, vc, pos_1, part_o, part_ml, o_in_po, num_heads=hq, num_kv_heads=hkv, head_dim=hd, n_splits=n_splits)
    with pytest.raises(ValueError, match="overlap"):
        attn_mod.decode(q_d, kc, vc, pos_1, part_o, part_ml, q_d, num_heads=hq, num_kv_heads=hkv, head_dim=hd, n_splits=n_splits)
    with pytest.raises(ValueError, match="overlap"):
        attn_mod.decode(q_d, kc, vc, pos_in_o, part_o, part_ml, o_d, num_heads=hq, num_kv_heads=hkv, head_dim=hd, n_splits=n_splits)
    pos_in_pml = part_ml.view(sleek.uint8).reshape(-1)[:4].view(sleek.int32)
    with pytest.raises(ValueError, match="overlap"):
        attn_mod.decode(q_d, kc, vc, pos_in_pml, part_o, part_ml, o_d, num_heads=hq, num_kv_heads=hkv, head_dim=hd, n_splits=n_splits)


@pytest.mark.gpu
def test_attention_misaligned_sliced_view_rejection_gpu():
    """Verify 2B/4B pointer alignment checks reject misaligned sliced views across all ``_attn_cute`` launchers."""
    T, hq, hkv, hd, max_seq, n_splits = 2, 4, 2, 64, 8, 4

    def _misaligned_bf16(shape: tuple[int, ...]) -> sleek.Tensor:
        n_el = 1
        for d in shape:
            n_el *= d
        raw = sleek.zeros((n_el * 2 + 16,), dtype=sleek.uint8, device="cuda")
        t = raw[1 : 1 + n_el * 2].view(sleek.bfloat16).view(*shape)
        assert (int(t.data_ptr()) & 1) == 1 and t.is_contiguous()
        return t

    def _misaligned_i32(shape: tuple[int, ...]) -> sleek.Tensor:
        n_el = 1
        for d in shape:
            n_el *= d
        raw = sleek.zeros((n_el * 4 + 16,), dtype=sleek.uint8, device="cuda")
        t = raw[2 : 2 + n_el * 4].view(sleek.int32).view(*shape)
        assert (int(t.data_ptr()) & 3) == 2 and t.is_contiguous()
        return t

    def _misaligned_f32(shape: tuple[int, ...]) -> sleek.Tensor:
        n_el = 1
        for d in shape:
            n_el *= d
        raw = sleek.zeros((n_el * 4 + 16,), dtype=sleek.uint8, device="cuda")
        t = raw[2 : 2 + n_el * 4].view(sleek.float32).view(*shape)
        assert (int(t.data_ptr()) & 3) == 2 and t.is_contiguous()
        return t

    q_ok = sleek.zeros((T, hq * hd), dtype=sleek.bfloat16, device="cuda")
    k_ok = sleek.zeros((max_seq, hkv * hd), dtype=sleek.bfloat16, device="cuda")
    v_ok = sleek.zeros((max_seq, hkv * hd), dtype=sleek.bfloat16, device="cuda")
    o_ok = sleek.zeros((T, hq * hd), dtype=sleek.bfloat16, device="cuda")
    pos_ok = sleek.from_numpy(np.array([0], dtype=np.int32)).to("cuda")
    pos_bad = _misaligned_i32((1,))

    # 1. gqa_prefill_launch / attention.prefill
    for q_t, k_t, v_t, o_t, p_t in (
        (_misaligned_bf16((T, hq * hd)), k_ok, v_ok, o_ok, pos_ok),
        (q_ok, _misaligned_bf16((max_seq, hkv * hd)), v_ok, o_ok, pos_ok),
        (q_ok, k_ok, _misaligned_bf16((max_seq, hkv * hd)), o_ok, pos_ok),
        (q_ok, k_ok, v_ok, _misaligned_bf16((T, hq * hd)), pos_ok),
        (q_ok, k_ok, v_ok, o_ok, pos_bad),
    ):
        with pytest.raises(ValueError, match="aligned"):
            attn_mod.prefill(q_t, k_t, v_t, o_t, num_heads=hq, num_kv_heads=hkv, head_dim=hd, pos_dev=p_t)

    # Empty (0-numel) odd-aligned sliced view must be allowed on T == 0 early return
    raw_empty = sleek.zeros((16,), dtype=sleek.uint8, device="cuda")
    q_empty_odd = raw_empty[1:1].view(sleek.bfloat16).view(0, hq * hd)
    o_empty_odd = raw_empty[3:3].view(sleek.bfloat16).view(0, hq * hd)
    assert attn_mod.prefill(
        q_empty_odd, k_ok, v_ok, o_empty_odd, num_heads=hq, num_kv_heads=hkv, head_dim=hd, pos_dev=pos_ok
    ) is o_empty_odd

    # 2. kv_write
    kin_ok = sleek.zeros((1, hkv * hd), dtype=sleek.bfloat16, device="cuda")
    vin_ok = sleek.zeros((1, hkv * hd), dtype=sleek.bfloat16, device="cuda")
    for ki_t, vi_t, p_t, kc_t, vc_t in (
        (_misaligned_bf16((1, hkv * hd)), vin_ok, pos_ok, k_ok, v_ok),
        (kin_ok, _misaligned_bf16((1, hkv * hd)), pos_ok, k_ok, v_ok),
        (kin_ok, vin_ok, pos_bad, k_ok, v_ok),
        (kin_ok, vin_ok, pos_ok, _misaligned_bf16((max_seq, hkv * hd)), v_ok),
        (kin_ok, vin_ok, pos_ok, k_ok, _misaligned_bf16((max_seq, hkv * hd))),
    ):
        with pytest.raises(ValueError, match="aligned"):
            attn_mod.kv_write(ki_t, vi_t, p_t, kc_t, vc_t)

    # 3. decode_fused (missing 4B check on pos_dev)
    q1_ok = sleek.zeros((1, hq * hd), dtype=sleek.bfloat16, device="cuda")
    o1_ok = sleek.zeros((1, hq * hd), dtype=sleek.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="aligned"):
        attn_mod.decode_fused(q1_ok, kin_ok, vin_ok, k_ok, v_ok, pos_bad, o1_ok, num_heads=hq, num_kv_heads=hkv, head_dim=hd)

    # 4. decode (split-KV): 2B on q/k_cache/v_cache/out, 4B on pos_dev/part_o/part_ml
    po_ok = sleek.zeros((hq * n_splits, hd), dtype=sleek.float32, device="cuda")
    pml_ok = sleek.zeros((hq * n_splits, 2), dtype=sleek.float32, device="cuda")
    for q_t, kc_t, vc_t, p_t, po_t, pml_t, o_t in (
        (_misaligned_bf16((1, hq * hd)), k_ok, v_ok, pos_ok, po_ok, pml_ok, o1_ok),
        (q1_ok, _misaligned_bf16((max_seq, hkv * hd)), v_ok, pos_ok, po_ok, pml_ok, o1_ok),
        (q1_ok, k_ok, _misaligned_bf16((max_seq, hkv * hd)), pos_ok, po_ok, pml_ok, o1_ok),
        (q1_ok, k_ok, v_ok, pos_bad, po_ok, pml_ok, o1_ok),
        (q1_ok, k_ok, v_ok, pos_ok, _misaligned_f32((hq * n_splits, hd)), pml_ok, o1_ok),
        (q1_ok, k_ok, v_ok, pos_ok, po_ok, _misaligned_f32((hq * n_splits, 2)), o1_ok),
        (q1_ok, k_ok, v_ok, pos_ok, po_ok, pml_ok, _misaligned_bf16((1, hq * hd))),
    ):
        with pytest.raises(ValueError, match="aligned"):
            attn_mod.decode(
                q_t, kc_t, vc_t, p_t, po_t, pml_t, o_t,
                num_heads=hq, num_kv_heads=hkv, head_dim=hd, n_splits=n_splits,
            )


# ---------------------------------------------------------------------------
# 4. GPU: GDPWorkspace.slice_for (B=1 2048->512,128,32,8,4 & B=16 T=64 + CUDAGraph)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_gdp_workspace_slice_for_b1_b16_cudagraph_and_parity_gpu():
    """Verify zero-copy ``GDPWorkspace.slice_for`` for B=1 and B=16 with 0 allocs in CUDAGraph + 0-bit scan parity."""
    rng = np.random.default_rng(8100)
    Hk, Hv, DK, DV, nh, C = 2, 4, 64, 64, 3, 64

    # Master workspace: B=1, T=2048 -> nchunks = (2048 * 3 + 63) // 64 = 96
    master = ssm.GDPWorkspace.allocate(1, 2048, Hv, DK, DV, n_h=nh, chunk_size=C, io_dtype="bfloat16")
    assert master.nchunks == 96

    def _run_parity(ws_master: ssm.GDPWorkspace, B: int, T: int, seed: int) -> None:
        r = np.random.default_rng(seed)
        q_g = _to_bf16_gpu(r.standard_normal((B, T, Hk, DK)).astype(np.float32) * 0.25)
        k_raw = r.standard_normal((B, T, nh, Hk, DK)).astype(np.float32)
        k_raw = k_raw / (np.linalg.norm(k_raw, axis=-1, keepdims=True) + 1e-6)
        k_g = _to_bf16_gpu(k_raw)
        v_g = _to_bf16_gpu(r.standard_normal((B, T, nh, Hv, DV)).astype(np.float32) * 0.25)
        g_g = sleek.from_numpy((-np.abs(r.standard_normal((B, T, Hv)).astype(np.float32)) * 0.2)).to("cuda")
        beta_g = sleek.from_numpy((r.uniform(0.05, 0.9, size=(B, T, nh, Hv)).astype(np.float32))).to("cuda")
        init_st = sleek.from_numpy((r.standard_normal((B, Hv, DK, DV)).astype(np.float32) * 0.1)).to("cuda")

        ws_sliced = ws_master.slice_for(B, T)
        expected_nc = (T * nh + C - 1) // C
        assert ws_sliced.batch_size == B
        assert ws_sliced.seq_len == T
        assert ws_sliced.nchunks == expected_nc
        for (_, b_orig), (_, b_sl) in zip(ws_master._named_buffers(), ws_sliced._named_buffers(), strict=True):
            assert int(b_sl.data_ptr()) == int(b_orig.data_ptr())
            assert b_sl.is_contiguous()

        ws_fresh = ssm.GDPWorkspace.allocate(B, T, Hv, DK, DV, n_h=nh, chunk_size=C, io_dtype="bfloat16")
        out_sl = sleek.empty((B, T, Hv, DV), dtype=sleek.bfloat16, device="cuda")
        fin_sl = sleek.empty((B, Hv, DK, DV), dtype=sleek.float32, device="cuda")
        out_fr = sleek.empty((B, T, Hv, DV), dtype=sleek.bfloat16, device="cuda")
        fin_fr = sleek.empty((B, Hv, DK, DV), dtype=sleek.float32, device="cuda")

        ssm.gated_deltaproduct_chunk_scan(
            q_g, k_g, v_g, g_g, beta_g,
            n_h=nh, initial_state=init_st, chunk_size=C,
            workspace=ws_sliced, out=out_sl, final_state=fin_sl, return_final_state=True,
        )
        ssm.gated_deltaproduct_chunk_scan(
            q_g, k_g, v_g, g_g, beta_g,
            n_h=nh, initial_state=init_st, chunk_size=C,
            workspace=ws_fresh, out=out_fr, final_state=fin_fr, return_final_state=True,
        )
        sleek.cuda.synchronize()
        np.testing.assert_array_equal(_bf16_bits(out_sl), _bf16_bits(out_fr))
        np.testing.assert_array_equal(fin_sl.cpu().numpy(), fin_fr.cpu().numpy())

    # 1. B=1: 2048 -> 512, 128, 32, 8, 4
    for idx, T in enumerate((512, 128, 32, 8, 4)):
        _run_parity(master, 1, T, 8200 + idx)

    # 2. B=16, T=64 (16 * 3 = 48 <= 96 chunks) from BOTH (1, 2048) and flat (96, 1) masters
    _run_parity(master, 16, 64, 8300)
    master_flat = ssm.GDPWorkspace.allocate(96, 1, Hv, DK, DV, n_h=nh, chunk_size=C, io_dtype="bfloat16")
    assert master_flat.batch_size == 96 and master_flat.nchunks == 1
    _run_parity(master_flat, 16, 64, 8301)

    # 3. Zero allocations inside CUDAGraph capture calling slice_for directly during capture!
    B_g, T_g = 16, 64
    q_g = _to_bf16_gpu(rng.standard_normal((B_g, T_g, Hk, DK)).astype(np.float32) * 0.25)
    k_raw = rng.standard_normal((B_g, T_g, nh, Hk, DK)).astype(np.float32)
    k_raw = k_raw / (np.linalg.norm(k_raw, axis=-1, keepdims=True) + 1e-6)
    k_g = _to_bf16_gpu(k_raw)
    v_g = _to_bf16_gpu(rng.standard_normal((B_g, T_g, nh, Hv, DV)).astype(np.float32) * 0.25)
    g_g = sleek.from_numpy((-np.abs(rng.standard_normal((B_g, T_g, Hv)).astype(np.float32)) * 0.2)).to("cuda")
    beta_g = sleek.from_numpy((rng.uniform(0.05, 0.9, size=(B_g, T_g, nh, Hv)).astype(np.float32))).to("cuda")
    init_st = sleek.from_numpy((rng.standard_normal((B_g, Hv, DK, DV)).astype(np.float32) * 0.1)).to("cuda")

    out_e = sleek.empty((B_g, T_g, Hv, DV), dtype=sleek.bfloat16, device="cuda")
    fin_e = sleek.empty((B_g, Hv, DK, DV), dtype=sleek.float32, device="cuda")
    out_c = sleek.empty((B_g, T_g, Hv, DV), dtype=sleek.bfloat16, device="cuda")
    fin_c = sleek.empty((B_g, Hv, DK, DV), dtype=sleek.float32, device="cuda")

    st = sleek.cuda.Stream()
    ssm.gated_deltaproduct_chunk_scan(
        q_g, k_g, v_g, g_g, beta_g,
        n_h=nh, initial_state=init_st, chunk_size=C,
        workspace=master.slice_for(B_g, T_g), out=out_e, final_state=fin_e,
        return_final_state=True, stream=st,
    )
    st.synchronize()

    gr = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(gr, stream=st):
        ws_in_graph = master.slice_for(B_g, T_g)
        ssm.gated_deltaproduct_chunk_scan(
            q_g, k_g, v_g, g_g, beta_g,
            n_h=nh, initial_state=init_st, chunk_size=C,
            workspace=ws_in_graph, out=out_c, final_state=fin_c,
            return_final_state=True, stream=st,
        )
    gr.replay(st)
    st.synchronize()
    np.testing.assert_array_equal(_bf16_bits(out_c), _bf16_bits(out_e))
    np.testing.assert_array_equal(fin_c.cpu().numpy(), fin_e.cpu().numpy())

    # 4. Capacity & argument validation
    with pytest.raises(ValueError, match="exceeds workspace capacity"):
        master.slice_for(16, 129)  # 16 * ceil(129*3/64) = 16 * 7 = 112 > 96
    with pytest.raises(ValueError):
        master.slice_for(0, 64)
    with pytest.raises((ValueError, TypeError)):
        master.slice_for(True, 64)
    with pytest.raises((ValueError, TypeError)):
        master.slice_for(1, False)

    # 5. Non-contiguous buffer rejection BEFORE reshape (fail-closed zero-copy)
    ws_noncontig = master.slice_for(1, 64)
    ws_noncontig.g_cumsum = ws_noncontig.g_cumsum.transpose(2, 3)
    with pytest.raises(ValueError, match="contiguous"):
        ws_noncontig.slice_for(1, 32)


# ---------------------------------------------------------------------------
# 5. GPU: batched_topk (B=16, N=131072, k=32) + gather_rows_bounded (N=131072, D=1024)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("table_dtype", ["bfloat16", "float32"])
def test_batched_topk_and_gather_rows_bounded_131k_cudagraph_gpu(table_dtype: str):
    """Verify 100K+ multi-tenant ``batched_topk`` + ``gather_rows_bounded`` inside & outside CUDAGraph vs NumPy."""
    B, N, k, D = 16, 131072, 32, 1024
    total_k = B * k
    seed_base = 9200 + (0 if table_dtype == "bfloat16" else 10)

    # Build scores with distinct top-k values per row so tie ordering is unique
    def _make_scores(seed_offset: int) -> np.ndarray:
        r = np.random.default_rng(seed_base + seed_offset)
        base = r.uniform(-5.0, 5.0, size=(B, N)).astype(np.float32)
        # Inject strictly unique high scores at random positions per batch row so top-k indices are uniquely determined
        for b in range(B):
            top_pos = r.choice(N, size=k, replace=False)
            base[b, top_pos] = np.linspace(20.0, 50.0, k, dtype=np.float32)
        return base

    scores0_np = _make_scores(0)
    scores1_np = _make_scores(1)

    # Compactly build (N, D) table on host with deterministic verifiable pattern, transfer once
    if table_dtype == "bfloat16":
        row_ids = np.arange(N, dtype=np.uint32)
        col_ids = np.arange(D, dtype=np.uint32)
        table_u16 = ((row_ids[:, None] * np.uint32(131) + col_ids[None, :] * np.uint32(17)) & np.uint32(0x7FFF)).astype(np.uint16)
        # Avoid NaN bit patterns (exponent all 1s = 0x7F80)
        table_u16 = np.where((table_u16 & np.uint16(0x7F80)) == np.uint16(0x7F80), np.uint16(0x3F80), table_u16)
        table_g = sleek.from_numpy(table_u16).to("cuda").view(sleek.bfloat16)
    else:
        row_f = (np.arange(N, dtype=np.float32) * np.float32(1e-3))[:, None]
        col_f = (np.arange(D, dtype=np.float32) * np.float32(1e-4))[None, :]
        table_f32 = (row_f + col_f).astype(np.float32)
        table_g = sleek.from_numpy(table_f32).to("cuda")

    scores_g = sleek.from_numpy(scores0_np).to("cuda")
    # Exact (B, k) pre-allocated buffers for batched_topk
    scores_out = sleek.empty((B, k), dtype=sleek.float32, device="cuda")
    topk_idx = sleek.empty((B, k), dtype=sleek.int32, device="cuda")
    count_dev = sleek.from_numpy(np.array([total_k], dtype=np.int32)).to("cuda")
    out_dt = sleek.bfloat16 if table_dtype == "bfloat16" else sleek.float32
    gathered_eager = sleek.empty((total_k, D), dtype=out_dt, device="cuda")
    gathered_graph = sleek.empty((total_k, D), dtype=out_dt, device="cuda")

    def _ref_topk(sc_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        part = np.argpartition(-sc_np, k - 1, axis=1)[:, :k]
        row_ar = np.arange(B)[:, None]
        part_vals = sc_np[row_ar, part]
        order = np.argsort(-part_vals, axis=1)
        idx = part[row_ar, order].astype(np.int32)
        vals = part_vals[row_ar, order].astype(np.float32)
        return vals, idx

    def _assert_topk_matches_numpy(
        sc_np: np.ndarray, got_vals: np.ndarray, got_idx: np.ndarray
    ) -> None:
        ref_vals, ref_idx = _ref_topk(sc_np)
        for b in range(B):
            np.testing.assert_array_equal(np.sort(got_vals[b])[::-1], ref_vals[b])
            assert bool(np.all((got_idx[b] >= 0) & (got_idx[b] < N)))
            assert len(set(got_idx[b].tolist())) == k
            np.testing.assert_array_equal(sc_np[b, got_idx[b]], got_vals[b])
            assert set(got_idx[b].tolist()) == set(ref_idx[b].tolist())

    # 1. Eager run (also warms hosted topk + gather kernels on capture stream)
    st = sleek.cuda.Stream()
    with sleek.cuda.stream(st):
        alg.batched_topk(
            scores_g,
            k,
            largest=True,
            indices=True,
            index_dtype=sleek.int32,
            out=scores_out,
            values_out=topk_idx,
        )
        alg.gather_rows_bounded(
            table_g,
            topk_idx.view(-1),
            count_dev,
            out=gathered_eager,
            stream=st,
        )
    st.synchronize()

    got_vals0 = scores_out.cpu().numpy()
    got_idx0 = topk_idx.cpu().numpy()
    _assert_topk_matches_numpy(scores0_np, got_vals0, got_idx0)
    if table_dtype == "bfloat16":
        np.testing.assert_array_equal(_bf16_bits(gathered_eager), table_u16[got_idx0.reshape(-1)])
    else:
        np.testing.assert_array_equal(gathered_eager.cpu().numpy(), table_f32[got_idx0.reshape(-1)])

    # 2. CUDAGraph capture + replay #1 (full count = B * k = 512)
    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g, stream=st):
        alg.batched_topk(
            scores_g,
            k,
            largest=True,
            indices=True,
            index_dtype=sleek.int32,
            out=scores_out,
            values_out=topk_idx,
        )
        alg.gather_rows_bounded(
            table_g,
            topk_idx.view(-1),
            count_dev,
            out=gathered_graph,
            stream=st,
        )
    g.replay(st)
    st.synchronize()

    got_vals0_gr = scores_out.cpu().numpy()
    got_idx0_gr = topk_idx.cpu().numpy()
    _assert_topk_matches_numpy(scores0_np, got_vals0_gr, got_idx0_gr)
    if table_dtype == "bfloat16":
        np.testing.assert_array_equal(_bf16_bits(gathered_graph), table_u16[got_idx0_gr.reshape(-1)])
    else:
        np.testing.assert_array_equal(gathered_graph.cpu().numpy(), table_f32[got_idx0_gr.reshape(-1)])

    # 3. CUDAGraph replay #2: mutate scores AND ragged count in-place (count = 200 < 512)
    ragged_cnt = 200
    scores_g.copy_(sleek.from_numpy(scores1_np))
    count_dev.copy_(sleek.from_numpy(np.array([ragged_cnt], dtype=np.int32)))
    if table_dtype == "bfloat16":
        gathered_graph.view(sleek.uint16).fill_(0x1234)
    else:
        gathered_graph.fill_(-777.0)
    sleek.cuda.synchronize()

    g.replay(st)
    st.synchronize()

    got_vals1 = scores_out.cpu().numpy()
    got_idx1 = topk_idx.cpu().numpy()
    _assert_topk_matches_numpy(scores1_np, got_vals1, got_idx1)
    if table_dtype == "bfloat16":
        got_bits = _bf16_bits(gathered_graph)
        np.testing.assert_array_equal(got_bits[:ragged_cnt], table_u16[got_idx1.reshape(-1)[:ragged_cnt]])
        assert bool(np.all(got_bits[ragged_cnt:] == np.uint16(0x1234)))
    else:
        got_f32 = gathered_graph.cpu().numpy()
        np.testing.assert_array_equal(got_f32[:ragged_cnt], table_f32[got_idx1.reshape(-1)[:ragged_cnt]])
        assert bool(np.all(got_f32[ragged_cnt:] == np.float32(-777.0)))

    # Free 256-512 MiB table promptly between parametrizations to keep peak VRAM well under 2 GiB
    del table_g, scores_g, scores_out, topk_idx, count_dev, gathered_eager, gathered_graph, g
    gc.collect()
