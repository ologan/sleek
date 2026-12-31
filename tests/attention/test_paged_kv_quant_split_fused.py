# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Phase 2 Stream 2A tests: A1 FP8/INT8/asymmetric PagedKVCache, A2 Split-KV, fused write+decode, BTHD prefill & gather."""
from __future__ import annotations

import contextlib
import math
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _helpers import bf16_cuda_to_f32, bf16_u16_to_f32, f32_to_bf16_u16, has_cuda, to_bf16_cuda

import sleek
import sleek._capture as _capture
import sleek._native as _native
import sleek.aot as sleek_aot
import sleek.ops as sleek_ops
import sleek.paged_kv as pkv
import sleek.paged_kv._kernels as pkv_kernels
from sleek._aot import compile_cute_factory_aot, dsl_ptx_for
from sleek._errors import CaptureError
from sleek.models.transformer import build_rope_cos_sin
from sleek.paged_kv import (
    PagedKVCache,
    list_paged_kv_aot_specs,
    list_paged_kv_extended_aot_specs,
    paged_kv_decode,
    paged_kv_decode_scratch_shapes,
    plan_kv_layer_vram,
    precompile_paged_kv_extended_kernels,
    precompile_paged_kv_kernels,
    resolve_paged_kv_splits,
    rope_and_write_paged_kv,
    write_and_decode_paged_kv,
)
from sleek_ptx import lint_text, pdl_lint_text


def _e8m0_to_f32_np(u8: np.ndarray) -> np.ndarray:
    b = u8.astype(np.uint32)
    bits = np.where(b == 0, np.uint32(0x00400000), b << np.uint32(23))
    bits = np.where(b == 255, np.uint32(0x7FC00000), bits)
    return bits.view(np.float32)


def _e4m3fn_to_f32_np(u8: np.ndarray) -> np.ndarray:
    b = u8.astype(np.uint32)
    sign = ((b >> 7) & 1).astype(np.float32)
    exp = ((b >> 3) & 0xF).astype(np.int32)
    mant = (b & 0x7).astype(np.float32)
    sgn = np.where(sign > 0, -1.0, 1.0)
    val = np.where(exp == 0, (mant / 8.0) * (2.0 ** -6), (1.0 + mant / 8.0) * (2.0 ** (exp - 7)))
    out = (sgn * val).astype(np.float32)
    is_nan = (b & 0x7F) == 0x7F
    return np.where(is_nan, np.float32(np.nan), out)


def _decode_cache_to_f32_np(cache: PagedKVCache, side: str) -> np.ndarray:
    t = cache.k_cache if side == "k" else cache.v_cache
    dt = cache.k_dtype if side == "k" else cache.v_dtype
    sc = cache.k_scale if side == "k" else cache.v_scale
    if dt == "bfloat16":
        return bf16_cuda_to_f32(t)
    raw = t.view(sleek.uint8).cpu().numpy() if dt == "float8_e4m3fn" else t.cpu().numpy()
    vals = _e4m3fn_to_f32_np(raw) if dt == "float8_e4m3fn" else raw.astype(np.float32)
    if cache.scale_dtype == "float8_e8m0fnu":
        sc_f = _e8m0_to_f32_np(sc.view(sleek.uint8).cpu().numpy())
    else:
        sc_f = sc.cpu().numpy().astype(np.float32)
    if cache.scale_mode == "per_token_head":
        return vals * sc_f[..., None]
    return vals * sc_f[None, None, :, None]


def _ref_paged_attn_f64(
    q_f32: np.ndarray,
    k_cache_f32: np.ndarray,
    v_cache_f32: np.ndarray,
    page_table: np.ndarray,
    kv_lens: np.ndarray,
    *,
    causal: bool = True,
    softcap: float = 0.0,
    scale: float | None = None,
    q_layout: str = "bhsd",
    q_lens: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if q_layout == "bthd":
        q = np.transpose(q_f32, (0, 2, 1, 3)).astype(np.float64)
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
        ql = Tq if q_lens is None else max(0, int(q_lens[b]))
        for tq in range(min(Tq, ql)):
            eff_len = max(0, kvl - (ql - 1 - tq)) if causal else kvl
            if eff_len == 0:
                continue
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
    if q_layout == "bthd":
        return np.transpose(out, (0, 2, 1, 3)).astype(np.float32), np.transpose(lse, (0, 2, 1)).astype(np.float32)
    return out.astype(np.float32), lse.astype(np.float32)


def _fake_cuda_tensor(shape: tuple[int, ...], dt: str, ptr: int = 0x10000):
    return types.SimpleNamespace(
        shape=shape,
        dtype=getattr(sleek, dt),
        is_cuda=True,
        device=types.SimpleNamespace(type="cuda", index=0),
        _ro=False,
        is_contiguous=lambda: True,
        data_ptr=lambda: ptr,
        element_size=lambda: getattr(sleek, dt).itemsize,
        numel=lambda: int(np.prod(shape)) if shape else 1,
    )


# ---------------------------------------------------------------------------
# 1. CPU Unit & Contract Tests
# ---------------------------------------------------------------------------


def test_plan_kv_layer_vram_quant_asymmetric_and_scales():
    p_bf16 = plan_kv_layer_vram(4, 16, 32, 8, 128, dtype="bfloat16")
    assert p_bf16["scale_bytes_per_layer"] == 0
    assert p_bf16["per_layer_bytes"] == 2 * 16 * 32 * 8 * 128 * 2

    p_fp8 = plan_kv_layer_vram(4, 16, 32, 8, 128, dtype="float8_e4m3fn", scale_mode="per_token_head", scale_dtype="float32")
    slots = 16 * 32
    assert p_fp8["data_bytes_per_layer"] == slots * 8 * 128 * 2
    assert p_fp8["scale_bytes_per_layer"] == 2 * slots * 8 * 4
    assert p_fp8["per_layer_bytes"] == p_fp8["data_bytes_per_layer"] + p_fp8["scale_bytes_per_layer"]

    p_e8m0 = plan_kv_layer_vram(4, 16, 32, 8, 128, dtype="float8_e4m3fn", scale_mode="per_token_head", scale_dtype="float8_e8m0fnu")
    assert p_e8m0["scale_bytes_per_layer"] == 2 * slots * 8 * 1

    p_asym = plan_kv_layer_vram(
        4, 16, 32, 8, 128, dtype="bfloat16", k_dtype="bfloat16", v_dtype="int8", scale_mode="per_token_head"
    )
    assert p_asym["k_dtype"] == "bfloat16" and p_asym["v_dtype"] == "int8"
    assert p_asym["data_bytes_per_layer"] == slots * 8 * 128 * 3
    assert p_asym["scale_bytes_per_layer"] == slots * 8 * 4

    p_ph = plan_kv_layer_vram(4, 16, 32, 8, 128, dtype="int8", scale_mode="per_head", scale_dtype="float32")
    assert p_ph["scale_bytes_per_layer"] == 2 * 8 * 4

    with pytest.raises(ValueError, match="scale_dtype='float32'"):
        plan_kv_layer_vram(4, 16, 32, 8, 128, dtype="int8", scale_mode="per_head", scale_dtype="float8_e8m0fnu")
    with pytest.raises(ValueError, match="k_dtype"):
        plan_kv_layer_vram(4, 16, 32, 8, 128, k_dtype="float16")


def test_split_kv_helpers_and_registry_and_ops_exports():
    po, pm = paged_kv_decode_scratch_shapes(4, 16, 3, 128, 8)
    assert po == (4, 16, 3, 8, 128)
    assert pm == (4, 16, 3, 8, 2)
    with pytest.raises(ValueError, match="head_dim"):
        paged_kv_decode_scratch_shapes(1, 8, 1, 96, 4)
    with pytest.raises(ValueError, match="n_splits"):
        paged_kv_decode_scratch_shapes(1, 8, 1, 128, True)  # type: ignore[arg-type]

    assert resolve_paged_kv_splits(0, 8, 4096, sms=48) == 1
    assert resolve_paged_kv_splits(1, 8, 32, sms=48) == 1
    assert resolve_paged_kv_splits(16, 16, 4096, sms=48) == 1
    assert resolve_paged_kv_splits(1, 8, 4096, sms=48) == 12
    assert resolve_paged_kv_splits(1, 1, 100000, sms=132) == 32

    # Core list_paged_kv_aot_specs MUST stay exact 10 BF16 specs!
    core_specs = list_paged_kv_aot_specs("sm_120a")
    assert len(core_specs) == 10
    ext_specs = list_paged_kv_extended_aot_specs("sm_120a")
    assert len(ext_specs) == 126
    assert len({s["name"] for s in ext_specs}) == len(ext_specs)
    assert all("phf32" not in s["name"] for s in ext_specs)
    assert all("e4m3_bf16" not in s["name"] and "i8_bf16" not in s["name"] for s in ext_specs)

    ext_all = list_paged_kv_extended_aot_specs(
        "sm_120a",
        scale_modes=("per_token_head", "per_head"),
        include_all_asym=True,
    )
    all_names = {s["name"] for s in ext_all}
    assert len(all_names) == len(ext_all)
    assert len(ext_all) > len(ext_specs)
    # Default specs must be a strict subset of expanded specs.
    assert {s["name"] for s in ext_specs} <= all_names
    # Confirm phf32 and asymmetric K-quant/V-BF16 spec names match runtime dispatch tags.
    for expected in (
        "sleek_paged_kv_write_q_e4m3_e4m3_phf32_d128",
        "sleek_paged_kv_write_q_i8_i8_phf32_d128",
        "sleek_paged_kv_write_q_e4m3_bf16_pthf32_ns_d128",
        "sleek_paged_kv_write_q_e4m3_bf16_phf32_ns_d128",
        "sleek_paged_kv_write_q_i8_bf16_pthf32_ns_d128",
        "sleek_paged_kv_write_q_i8_bf16_phf32_ns_d128",
        "sleek_rope_write_q_paged_kv_e4m3_bf16_phf32_ns_d128_ni",
        "sleek_paged_kv_decode_ext_e4m3_bf16_phf32_ns_sp_mq_d128",
        "sleek_write_and_decode_paged_kv_i8_bf16_pthf32_ns_s1_d64",
        "sleek_paged_kv_prefill_ext_e4m3_bf16_phf32_ns_d128",
        "sleek_gather_paged_kv_i8_bf16_phf32_ns_d64",
    ):
        assert expected in all_names, f"missing expected AOT spec {expected!r}"
    # Check BF16 specs remain deduplicated across scale_modes.
    bf16_prefill = [s["name"] for s in ext_all if s["name"] == "sleek_paged_kv_prefill_ext_bf16_d128"]
    assert len(bf16_prefill) == 1
    # Check unknown scale_mode and bare str are rejected loudly.
    with pytest.raises(ValueError, match="unknown scale_mode"):
        list_paged_kv_extended_aot_specs("sm_120a", scale_modes=("per_channel",))
    with pytest.raises(ValueError, match="sequence"):
        list_paged_kv_extended_aot_specs("sm_120a", scale_modes="per_head")
    with pytest.raises(ValueError, match="must not be empty"):
        list_paged_kv_extended_aot_specs("sm_120a", scale_modes=())

    entries = {e.name: e for e in sleek_aot.list_registered()}
    assert "paged_kv_extended" in entries
    ent = entries["paged_kv_extended"]
    assert ent.specs_attr == "list_paged_kv_extended_aot_specs"
    assert ent.precompile_attr == "precompile_paged_kv_extended_kernels"

    for sym in (
        "gather_paged_kv",
        "paged_kv_decode",
        "paged_kv_decode_scratch_shapes",
        "paged_kv_prefill",
        "resolve_paged_kv_splits",
        "rope_and_write_paged_kv",
        "write_and_decode_paged_kv",
    ):
        assert sym in sleek_ops.__all__
        assert sym in pkv.__all__


def test_attention_paged_dispatch_rejects_unsupported_quant_modifiers_loudly():
    q = _fake_cuda_tensor((1, 4, 1, 64), "bfloat16")
    k = _fake_cuda_tensor((2, 16, 2, 64), "bfloat16")
    v = _fake_cuda_tensor((2, 16, 2, 64), "bfloat16")
    pt = _fake_cuda_tensor((1, 2), "int32")
    kvl = _fake_cuda_tensor((1,), "int32")
    sc = _fake_cuda_tensor((2, 16, 2), "float32")

    with pytest.raises(ValueError, match="q_scale"):
        sleek.attention(q, k, v, page_table=pt, kv_lens=kvl, q_scale=sc)
    with pytest.raises(ValueError, match="precision"):
        sleek.attention(q, k, v, page_table=pt, kv_lens=kvl, precision="fp8_e4m3")
    with pytest.raises(ValueError, match="v_scale_granularity"):
        sleek.attention(q, k, v, page_table=pt, kv_lens=kvl, v_scale_granularity="per_channel")
    with pytest.raises(ValueError, match="bf16_diagonal_band"):
        sleek.attention(q, k, v, page_table=pt, kv_lens=kvl, bf16_diagonal_band=True)
    with pytest.raises(ValueError, match="k_scale must be None"):
        sleek.attention(q, k, v, page_table=pt, kv_lens=kvl, k_scale=sc)


def test_runner_cache_device_key_and_validation_and_capture_guards(monkeypatch: pytest.MonkeyPatch):
    # Verify _get_runner keys by primary_device_ordinal and preserves 5-positional call
    seen_keys: list[tuple[Any, ...]] = []
    monkeypatch.setattr(_native, "primary_device_ordinal", lambda: 0)
    fake_cobj = types.SimpleNamespace(params=("uint64_t a", "cudaStream_t s"), entry=lambda *_: None)
    monkeypatch.setattr(pkv_kernels, "compile_cute_factory_aot", lambda *a, **kw: object())
    monkeypatch.setattr(pkv_kernels, "load_aot_cobject", lambda _art: fake_cobj)
    monkeypatch.setattr(pkv_kernels, "_ScalarAotRunner", lambda obj, name: types.SimpleNamespace(_cobj=obj, _name=name))
    base_key = ("__test_dev_key__",)
    try:
        r0 = pkv_kernels._get_runner(base_key, "fake", {}, "fake_dev", "sm_120a")
        seen_keys.extend([k for k in pkv_kernels._RUNNER_CACHE if len(k) > 1 and k[1] == "__test_dev_key__"])
        monkeypatch.setattr(_native, "primary_device_ordinal", lambda: 1)
        r1 = pkv_kernels._get_runner(base_key, "fake", {}, "fake_dev", "sm_120a")
        assert r0 is not r1
        with pytest.raises(RuntimeError, match="ABI mismatch"):
            pkv_kernels._get_runner(
                base_key, "fake", {}, "fake_dev", "sm_120a", expected_param_types=("int32_t", "cudaStream_t")
            )
    finally:
        monkeypatch.setattr(_native, "primary_device_ordinal", lambda: 0)
        for dk in [k for k in list(pkv_kernels._RUNNER_CACHE) if len(k) > 1 and k[1] == "__test_dev_key__"]:
            pkv_kernels._RUNNER_CACHE.pop(dk, None)
    assert seen_keys == [(0, "__test_dev_key__")]

    # Validation guards on CPU fake tensors (zero GPU needed)
    q_b = _fake_cuda_tensor((2, 4, 1, 64), "bfloat16", 0x10000)
    k_c = _fake_cuda_tensor((4, 16, 2, 64), "float8_e4m3fn", 0x20000)
    v_c = _fake_cuda_tensor((4, 16, 2, 64), "bfloat16", 0x30000)
    k_sc = _fake_cuda_tensor((4, 16, 2), "float32", 0x40000)
    pt = _fake_cuda_tensor((2, 2), "int32", 0x50000)
    kvl = _fake_cuda_tensor((2,), "int32", 0x60000)
    out = _fake_cuda_tensor((2, 4, 1, 64), "bfloat16", 0x70000)
    k_new = _fake_cuda_tensor((2, 1, 2, 64), "bfloat16", 0x80000)
    v_new = _fake_cuda_tensor((2, 1, 2, 64), "bfloat16", 0x90000)

    # Missing k_scale for FP8 cache
    with pytest.raises(ValueError, match="k_scale is required"):
        paged_kv_decode(q_b, k_c, v_c, page_table=pt, kv_lens=kvl, out=out)
    # Misaligned pointer
    q_bad = _fake_cuda_tensor((2, 4, 1, 64), "bfloat16", 0x10002)
    with pytest.raises(ValueError, match="aligned"):
        paged_kv_decode(q_bad, k_c, v_c, k_scale=k_sc, page_table=pt, kv_lens=kvl, out=out)
    # Bad q_layout
    with pytest.raises(ValueError, match="q_layout"):
        paged_kv_decode(q_b, k_c, v_c, k_scale=k_sc, page_table=pt, kv_lens=kvl, q_layout="bhwd", out=out)
    # Tq > 8 rejected in write_and_decode_paged_kv
    q_9 = _fake_cuda_tensor((1, 9, 4, 64), "bfloat16", 0x10000)
    with pytest.raises(ValueError, match="Tq in 1..8"):
        write_and_decode_paged_kv(q_9, k_new, v_new, k_c, v_c, None, pt, kvl, k_scale=k_sc, q_layout="bthd")

    # CaptureError when n_splits > 1 and scratch omitted during capture (with warmed runners mocked)
    fake_runner = types.SimpleNamespace(launch_scalar=lambda *a, **kw: None)
    monkeypatch.setattr(pkv_kernels, "_get_decode_ext_kernel", lambda *a, **kw: fake_runner)
    monkeypatch.setattr(pkv_kernels, "_get_write_and_decode_kernel", lambda *a, **kw: fake_runner)
    monkeypatch.setattr(pkv_kernels, "_get_split_reduce_kernel", lambda *a, **kw: fake_runner)
    monkeypatch.setattr(_capture, "depth", 1)
    with pytest.raises(CaptureError, match="pre-allocate 'part_o'"):
        paged_kv_decode(q_b, k_c, v_c, k_scale=k_sc, page_table=pt, kv_lens=kvl, n_splits=4, out=out)
    with pytest.raises(CaptureError, match="pre-allocate 'part_o'"):
        write_and_decode_paged_kv(
            q_b, k_new, v_new, k_c, v_c, None, pt, kvl, k_scale=k_sc, n_splits=4, out=out
        )


# ---------------------------------------------------------------------------
# 2. CPU Compile / PTX / Spill / Load-Width / PDL / BAR-002 Tests
# ---------------------------------------------------------------------------


@pytest.mark.compile
@pytest.mark.parametrize("target", ("sm_120a", "sm_100f"))
def test_paged_kv_extended_ptx_zero_spills_and_load_widths(target: str, tmp_path: Path):
    # Core 10 specs intact (+ NaN propagation check on the 4 core decode/prefill kernels)
    core_arts = precompile_paged_kv_kernels(target, pdl=True)
    assert len(core_arts) == 10
    for art in core_arts:
        assert type(art.stack_bytes) is int and art.stack_bytes == 0
        assert art.regs is not None and art.regs <= 64
        if ("decode_" in art.name) or ("prefill_" in art.name):
            ptx = dsl_ptx_for(art)
            assert "\tmax.f32" not in ptx and " max.f32" not in ptx, (target, art.name)
            assert "setp.leu.f32" not in ptx, (target, art.name)
            assert "max.NaN.f32" in ptx, (target, art.name)
            assert ("setp.eq.f32" in ptx) or ("setp.neu.f32" in ptx), (target, art.name)

    # Full extended suite (incl. rope_write_q and bf16/bf16 s1 single-query for Tq > 8!)
    ext_specs = list_paged_kv_extended_aot_specs(target, pdl=True)
    assert any("rope_write_q" in s["name"] for s in ext_specs)
    assert any("decode_ext_bf16_s1_d128" in s["name"] for s in ext_specs)
    ext_arts = precompile_paged_kv_extended_kernels(target, pdl=True)
    assert len(ext_arts) == len(ext_specs)
    ptx_dir_checked = 0
    for art in ext_arts:
        assert type(art.stack_bytes) is int and art.stack_bytes == 0, (target, art.name, art.stack_bytes)
        assert art.regs is not None and art.regs <= 64, (target, art.name, art.regs)
        ptx = dsl_ptx_for(art)
        pdl_rep = pdl_lint_text(ptx)
        assert pdl_rep.get("verdict") == "pass", (target, art.name, pdl_rep)
        assert pdl_rep.get("entry_wait_ok") is True, (target, art.name, pdl_rep)
        for rep in lint_text(ptx):
            assert rep.get("verdict") != "fail", (target, art.name, rep)
        # NaN propagation check: zero standalone max.f32 outside safe_scale_and_inv_f32's explicit setp.nan.f32 guard
        if any(tag in art.name for tag in ("decode_ext_", "split_reduce_", "write_and_decode_", "prefill_ext_")):
            assert "\tmax.f32" not in ptx, (target, art.name)
            for line in ptx.splitlines():
                if "max.f32" in line:
                    assert "setp.nan.f32" in line and "selp.f32" in line, (target, art.name, line)
            assert "max.NaN.f32" in ptx, (target, art.name)
            if "split_reduce_" in art.name or "_s1_" in art.name or "prefill_ext_" in art.name:
                assert ("setp.eq.f32" in ptx) or ("setp.neu.f32" in ptx), (target, art.name)
        # Check load width invariant for 1B quantized decode/gather kernels
        if "decode_ext_e4m3_e4m3" in art.name or "decode_ext_i8_i8" in art.name:
            if "_d128" in art.name:
                assert ".b32" in ptx and "ld.global" in ptx, (target, art.name)
            elif "_d64" in art.name:
                assert ".u16" in ptx and "ld.global" in ptx, (target, art.name)
        ptx_dir_checked += 1
    assert ptx_dir_checked == len(ext_arts)

    # Also compile e8m0, per_head, rope_write_quant, and pdl=False spot checks + sleek-ptx CLI strict gate
    spot_specs = [
        ("make_paged_kv_write_quant_kernel", {"head_dim": 128, "k_dtype": "float8_e4m3fn", "v_dtype": "int8", "k_scale_kind": 2, "v_scale_kind": 2, "pdl": True}, f"spot_wq_e8m0_{target}"),
        ("make_rope_and_write_paged_kv_quant_kernel", {"head_dim": 128, "interleaved": False, "k_dtype": "float8_e4m3fn", "v_dtype": "int8", "k_scale_kind": 1, "v_scale_kind": 1, "pdl": True}, f"spot_rwq_ni_{target}"),
        ("make_rope_and_write_paged_kv_quant_kernel", {"head_dim": 64, "interleaved": True, "k_dtype": "int8", "v_dtype": "float8_e4m3fn", "k_scale_kind": 3, "v_scale_kind": 2, "pdl": True}, f"spot_rwq_iv_{target}"),
        ("make_paged_kv_decode_ext_kernel", {"head_dim": 128, "k_dtype": "float8_e4m3fn", "v_dtype": "int8", "k_scale_kind": 2, "v_scale_kind": 3, "split_kv": True, "multi_q": True, "pdl": True}, f"spot_dec_mix_{target}"),
        ("make_write_and_decode_paged_kv_kernel", {"head_dim": 128, "k_dtype": "float8_e4m3fn", "v_dtype": "int8", "k_scale_kind": 2, "v_scale_kind": 3, "split_kv": True, "multi_q": True, "pdl": False}, f"spot_wad_nopdl_{target}"),
        ("make_gather_paged_kv_kernel", {"head_dim": 64, "k_dtype": "int8", "v_dtype": "float8_e4m3fn", "k_scale_kind": 2, "v_scale_kind": 3, "pdl": False}, f"spot_gath_nopdl_{target}"),
    ]
    cute_file = Path(pkv_kernels._CUTE_FILE)
    for qname, fkw, nm in spot_specs:
        art = compile_cute_factory_aot(
            "sleek.paged_kv._cute_kernels",
            qname,
            factory_kwargs=fkw,
            target=target,
            name=nm,
            allow_spill=False,
            mod_file=cute_file,
        )
        assert type(art.stack_bytes) is int and art.stack_bytes == 0, (target, nm, art.stack_bytes)
        ptx = dsl_ptx_for(art)
        if fkw.get("pdl", True):
            pdl_rep = pdl_lint_text(ptx)
            assert pdl_rep.get("verdict") == "pass" and pdl_rep.get("entry_wait_ok") is True, (target, nm, pdl_rep)
        for rep in lint_text(ptx):
            assert rep.get("verdict") != "fail", (target, nm, rep)

    # CLI sleek-ptx check --max-stack 0 --strict on representative PTX (using pytest tmp_path!)
    sample_ptx = tmp_path / f"sleek_paged_kv_wad_check_{target}.ptx"
    sample_ptx.write_text(dsl_ptx_for(ext_arts[-1]), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "sleek_ptx", "check", "--max-stack", "0", "--strict", str(sample_ptx)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


# ---------------------------------------------------------------------------
# 3. Live GPU Parity, Determinism, CUDAGraph & Edge-Case Tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize(
    "head_dim,k_dtype,v_dtype,scale_mode,scale_dtype",
    [
        (128, "float8_e4m3fn", "float8_e4m3fn", "per_token_head", "float32"),
        (64, "float8_e4m3fn", "float8_e4m3fn", "per_token_head", "float8_e8m0fnu"),
        (128, "int8", "int8", "per_token_head", "float32"),
        (64, "int8", "int8", "per_token_head", "float8_e8m0fnu"),
        (128, "bfloat16", "float8_e4m3fn", "per_token_head", "float32"),
        (128, "bfloat16", "int8", "per_token_head", "float32"),
        (128, "float8_e4m3fn", "int8", "per_head", "float32"),
    ],
)
def test_a1_quant_asymmetric_kv_write_rope_decode_prefill_gather_gpu(
    head_dim: int, k_dtype: str, v_dtype: str, scale_mode: str, scale_dtype: str
):
    rng = np.random.default_rng(2026 + head_dim)
    B, Hq, Hkv, bs, num_blocks = 3, 8, 2, 16, 16
    cache = PagedKVCache.allocate(
        num_blocks, bs, Hkv, head_dim, k_dtype=k_dtype, v_dtype=v_dtype, scale_mode=scale_mode, scale_dtype=scale_dtype
    )
    plan = plan_kv_layer_vram(
        1, num_blocks, bs, Hkv, head_dim, k_dtype=k_dtype, v_dtype=v_dtype, scale_mode=scale_mode, scale_dtype=scale_dtype
    )
    assert cache.nbytes == plan["per_layer_bytes"]

    if scale_mode == "per_head":
        if cache.k_scale is not None:
            cache.k_scale.copy_(sleek.from_numpy(np.full((Hkv,), 0.02, dtype=np.float32)))
        if cache.v_scale is not None:
            cache.v_scale.copy_(sleek.from_numpy(np.full((Hkv,), 0.025, dtype=np.float32)))

    kv_lens_np = np.array([0, 19, 37], dtype=np.int32)
    pt_np = np.array([[1, 2, 3], [5, 0, 9], [11, 7, 4]], dtype=np.int32)
    pt_g = sleek.from_numpy(pt_np).to("cuda")
    kvl_g = sleek.from_numpy(kv_lens_np).to("cuda")

    k_list, v_list, slots = [], [], []
    for b in range(B):
        for pos in range(int(kv_lens_np[b])):
            k_list.append(bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((Hkv, head_dim)) * 0.5).astype(np.float32))))
            v_list.append(bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((Hkv, head_dim)) * 0.5).astype(np.float32))))
            pblk = int(pt_np[b, pos // bs])
            slots.append(pblk * bs + (pos % bs))
    k_in_np = np.stack(k_list, axis=0)
    v_in_np = np.stack(v_list, axis=0)
    cache.write_tokens(to_bf16_cuda(k_in_np), to_bf16_cuda(v_in_np), sleek.from_numpy(np.array(slots, dtype=np.int32)).to("cuda"))
    sleek.cuda.synchronize()

    # Exact dequantized cache contents match oracle within tight tolerance of BF16 input
    kc_dec = _decode_cache_to_f32_np(cache, "k")
    vc_dec = _decode_cache_to_f32_np(cache, "v")
    tol_q = 0.08 if any("float8" in d for d in (k_dtype, v_dtype)) else 0.02
    for idx, sl in enumerate(slots):
        pblk, off = sl // bs, sl % bs
        np.testing.assert_allclose(kc_dec[pblk, off], k_in_np[idx], rtol=tol_q, atol=tol_q)
        np.testing.assert_allclose(vc_dec[pblk, off], v_in_np[idx], rtol=tol_q, atol=tol_q)

    # Decode (both n_splits=1 and n_splits=4) & Gather & Prefill parity against exact dequantized cache
    q_np = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((B, Hq, 1, head_dim)) * 0.4).astype(np.float32)))
    q_g = to_bf16_cuda(q_np)
    ref_o, ref_lse = _ref_paged_attn_f64(q_np, kc_dec, vc_dec, pt_np, kv_lens_np)
    for ns in (1, 4):
        out_g, lse_g = cache.decode_attention(q_g, pt_g, kvl_g, n_splits=ns, return_lse=True)
        sleek.cuda.synchronize()
        got_o = bf16_cuda_to_f32(out_g)
        got_lse = lse_g.cpu().numpy()
        assert np.all(got_o[0] == 0.0) and np.all(np.isneginf(got_lse[0]))
        np.testing.assert_allclose(got_o[1:], ref_o[1:], rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(got_lse[1:], ref_lse[1:], rtol=1e-2, atol=1e-2)

    # Gather check for seq_idx=2 (37 tokens)
    ok = sleek.empty((40, Hkv * head_dim), dtype=sleek.bfloat16, device="cuda")
    ov = sleek.empty((40, Hkv * head_dim), dtype=sleek.bfloat16, device="cuda")
    cache.gather_tokens(pt_g, ok, ov, num_tokens=37, seq_idx=2)
    sleek.cuda.synchronize()
    ok_np = bf16_cuda_to_f32(ok)[:37].reshape(37, Hkv, head_dim)
    ov_np = bf16_cuda_to_f32(ov)[:37].reshape(37, Hkv, head_dim)
    for pos in range(37):
        pblk, off = int(pt_np[2, pos // bs]), pos % bs
        np.testing.assert_allclose(ok_np[pos], kc_dec[pblk, off], rtol=1.5e-2, atol=1.5e-2)
        np.testing.assert_allclose(ov_np[pos], vc_dec[pblk, off], rtol=1.5e-2, atol=1.5e-2)

    # Prefill BTHD check (Tq=4)
    qp_np = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((B, 4, Hq, head_dim)) * 0.4).astype(np.float32)))
    ql_np = np.array([0, 3, 4], dtype=np.int32)
    ref_pf, ref_pf_lse = _ref_paged_attn_f64(qp_np, kc_dec, vc_dec, pt_np, kv_lens_np, q_layout="bthd", q_lens=ql_np)
    out_pf, lse_pf = cache.prefill_attention(
        to_bf16_cuda(qp_np), pt_g, sleek.from_numpy(ql_np).to("cuda"), kvl_g, q_layout="bthd", return_lse=True
    )
    sleek.cuda.synchronize()
    assert tuple(out_pf.shape) == (B, 4, Hq, head_dim)
    assert tuple(lse_pf.shape) == (B, 4, Hq)
    np.testing.assert_allclose(bf16_cuda_to_f32(out_pf), ref_pf, rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(lse_pf.cpu().numpy()[1:], ref_pf_lse[1:], rtol=1e-2, atol=1e-2)

    # RoPE + quantized write smoke & causal-isolation check (future token cannot alter prior token's scale)
    if scale_mode == "per_token_head":
        cs = build_rope_cos_sin(64, head_dim, 10000.0, device="cuda")
        qr = to_bf16_cuda((rng.standard_normal((2, Hq, head_dim)) * 0.3).astype(np.float32))
        kr = to_bf16_cuda(np.vstack([k_in_np[0:1], np.full((1, Hkv, head_dim), 20.0, dtype=np.float32)]))
        vr = to_bf16_cuda(np.vstack([v_in_np[0:1], np.full((1, Hkv, head_dim), 20.0, dtype=np.float32)]))
        pos_r = sleek.from_numpy(np.array([3, 4], dtype=np.int32)).to("cuda")
        sl_r = sleek.from_numpy(np.array([12 * bs, 12 * bs + 1], dtype=np.int32)).to("cuda")
        rope_and_write_paged_kv(qr, kr, vr, cs, pos_r, cache.k_cache, cache.v_cache, sl_r, k_scale=cache.k_scale, v_scale=cache.v_scale)
        sleek.cuda.synchronize()
        kr_small = to_bf16_cuda(np.vstack([k_in_np[0:1], np.zeros((1, Hkv, head_dim), dtype=np.float32)]))
        vr_small = to_bf16_cuda(np.vstack([v_in_np[0:1], np.zeros((1, Hkv, head_dim), dtype=np.float32)]))
        sl_r2 = sleek.from_numpy(np.array([13 * bs, 13 * bs + 1], dtype=np.int32)).to("cuda")
        rope_and_write_paged_kv(qr, kr_small, vr_small, cs, pos_r, cache.k_cache, cache.v_cache, sl_r2, k_scale=cache.k_scale, v_scale=cache.v_scale)
        sleek.cuda.synchronize()
        # Token 0 in block 12 and block 13 MUST be bit-identical despite token 1 changing from 20.0 -> 0.0
        assert np.array_equal(cache.k_cache.view(sleek.uint8).cpu().numpy()[12, 0], cache.k_cache.view(sleek.uint8).cpu().numpy()[13, 0])
        assert np.array_equal(cache.v_cache.view(sleek.uint8).cpu().numpy()[12, 0], cache.v_cache.view(sleek.uint8).cpu().numpy()[13, 0])


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("head_dim,dtype,Tq,n_splits,q_layout,use_slot_none", [
    (128, "bfloat16", 1, 1, "bhsd", True),
    (128, "bfloat16", 1, 4, "bhsd", True),
    (128, "bfloat16", 4, 4, "bthd", True),
    (128, "bfloat16", 7, 4, "bhsd", False),
    (64, "float8_e4m3fn", 4, 4, "bthd", True),
    (128, "int8", 1, 4, "bhsd", True),
    (128, "int8", 8, 4, "bthd", True),
])
def test_a2_write_and_decode_fused_0bit_parity_and_boundary_safety_gpu(
    head_dim: int, dtype: str, Tq: int, n_splits: int, q_layout: str, use_slot_none: bool
):
    rng = np.random.default_rng(7700 + head_dim + Tq + n_splits)
    B, Hq, Hkv, bs, num_blocks = 4, 8, 2, 16, 20
    max_blocks = 4
    # b=0: kvl=0 (empty history!), b=1: block-boundary crossing, b=2: mid-block, b=3: pad/OOB row
    kv_lens_np = np.array([0, bs - 1, bs + 5, -1 if use_slot_none else 4], dtype=np.int32)
    pt_np = np.array(
        [
            [0, 1, -1, -1],
            [2, 3, 4, -1],
            [5, 6, 7, -1],
            [-1, -1, -1, -1] if use_slot_none else [8, 9, -1, -1],
        ],
        dtype=np.int32,
    )

    c_fused = PagedKVCache.allocate(num_blocks, bs, Hkv, head_dim, dtype=dtype)
    c_ref = PagedKVCache.allocate(num_blocks, bs, Hkv, head_dim, dtype=dtype)

    # Fill historical tokens identically in both caches
    hist_k, hist_v, hist_sl = [], [], []
    for b in range(B):
        kvl = max(0, int(kv_lens_np[b]))
        for pos in range(kvl):
            pblk = int(pt_np[b, pos // bs])
            if pblk < 0:
                continue
            hist_k.append(bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((Hkv, head_dim)) * 0.4).astype(np.float32))))
            hist_v.append(bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((Hkv, head_dim)) * 0.4).astype(np.float32))))
            hist_sl.append(pblk * bs + (pos % bs))
    if hist_sl:
        hk_g = to_bf16_cuda(np.stack(hist_k, axis=0))
        hv_g = to_bf16_cuda(np.stack(hist_v, axis=0))
        hsl_g = sleek.from_numpy(np.array(hist_sl, dtype=np.int32)).to("cuda")
        c_fused.write_tokens(hk_g, hv_g, hsl_g)
        c_ref.write_tokens(hk_g, hv_g, hsl_g)

    if q_layout == "bthd":
        q_np = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((B, Tq, Hq, head_dim)) * 0.35).astype(np.float32)))
    else:
        q_np = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((B, Hq, Tq, head_dim)) * 0.35).astype(np.float32)))
    kn_np = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((B, Tq, Hkv, head_dim)) * 0.45).astype(np.float32)))
    vn_np = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((B, Tq, Hkv, head_dim)) * 0.45).astype(np.float32)))

    slots_np = np.full((B, Tq), -1, dtype=np.int32)
    for b in range(B):
        kvl = int(kv_lens_np[b])
        if kvl < 0:
            continue
        for tq in range(Tq):
            pos = kvl + tq
            if (pos // bs) < max_blocks and pt_np[b, pos // bs] >= 0:
                slots_np[b, tq] = int(pt_np[b, pos // bs]) * bs + (pos % bs)

    pt_g = sleek.from_numpy(pt_np).to("cuda")
    kvl_g = sleek.from_numpy(kv_lens_np).to("cuda")
    q_g = to_bf16_cuda(q_np)
    kn_g = to_bf16_cuda(kn_np)
    vn_g = to_bf16_cuda(vn_np)
    sm_g = None if use_slot_none else sleek.from_numpy(slots_np.reshape(-1)).to("cuda")

    # Reference: write_tokens then paged_kv_decode with kv_lens + Tq
    c_ref.write_tokens(
        kn_g.reshape(B * Tq, Hkv, head_dim),
        vn_g.reshape(B * Tq, Hkv, head_dim),
        sleek.from_numpy(slots_np.reshape(-1)).to("cuda"),
    )
    kvl_after = np.where(kv_lens_np >= 0, kv_lens_np + Tq, 0).astype(np.int32)
    out_ref, lse_ref = c_ref.decode_attention(
        q_g, pt_g, sleek.from_numpy(kvl_after).to("cuda"), n_splits=n_splits, q_layout=q_layout, return_lse=True
    )

    po_sh, pm_sh = paged_kv_decode_scratch_shapes(B, Hq, Tq, head_dim, n_splits)
    part_o = sleek.empty(po_sh, dtype=sleek.float32, device="cuda") if n_splits > 1 else None
    part_ml = sleek.empty(pm_sh, dtype=sleek.float32, device="cuda") if n_splits > 1 else None
    out_f = sleek.empty(tuple(q_g.shape), dtype=sleek.bfloat16, device="cuda")
    lse_sh = (B, Tq, Hq) if q_layout == "bthd" else (B, Hq, Tq)
    lse_f = sleek.empty(lse_sh, dtype=sleek.float32, device="cuda")

    c_fused.write_and_decode(
        q_g, kn_g, vn_g, sm_g, pt_g, kvl_g, n_splits=n_splits, part_o=part_o, part_ml=part_ml, q_layout=q_layout, return_lse=True, out=out_f, lse=lse_f
    )
    sleek.cuda.synchronize()

    # Written cache bytes & scales MUST be 0-bit identical!
    assert np.array_equal(c_fused.k_cache.view(sleek.uint8).cpu().numpy(), c_ref.k_cache.view(sleek.uint8).cpu().numpy())
    assert np.array_equal(c_fused.v_cache.view(sleek.uint8).cpu().numpy(), c_ref.v_cache.view(sleek.uint8).cpu().numpy())
    if c_fused.k_scale is not None:
        assert np.array_equal(c_fused.k_scale.view(sleek.uint8).cpu().numpy(), c_ref.k_scale.view(sleek.uint8).cpu().numpy())
    if c_fused.v_scale is not None:
        assert np.array_equal(c_fused.v_scale.view(sleek.uint8).cpu().numpy(), c_ref.v_scale.view(sleek.uint8).cpu().numpy())

    # Valid rows match reference tightly (and 0-bit exact when Tq==1 & n_splits==1, or tight FP32 reduction order when n_splits>1)
    got_f = bf16_cuda_to_f32(out_f)
    got_ref = bf16_cuda_to_f32(out_ref)
    for b in range(B):
        if kv_lens_np[b] < 0:
            assert np.all(got_f[b] == 0.0) and np.all(np.isneginf(lse_f.cpu().numpy()[b]))
        else:
            np.testing.assert_allclose(got_f[b], got_ref[b], rtol=1.5e-2, atol=1.5e-2)
            np.testing.assert_allclose(lse_f.cpu().numpy()[b], lse_ref.cpu().numpy()[b], rtol=5e-3, atol=5e-3)


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_a2_split_kv_and_fused_cudagraph_replay_n_across_block_boundary():
    """Single CUDAGraph replays write_and_decode (slot_mapping=None, n_splits=4) across block boundaries."""
    rng = np.random.default_rng(9944)
    B, Hq, Hkv, D, bs = 2, 8, 2, 128, 16
    cache = PagedKVCache.allocate(16, bs, Hkv, D, dtype="float8_e4m3fn")
    pt_np = np.array([[0, 2, 4, 6], [1, 3, 5, 7]], dtype=np.int32)
    pt_g = sleek.from_numpy(pt_np).to("cuda")
    kvl_g = sleek.from_numpy(np.array([14, 15], dtype=np.int32)).to("cuda")
    q_g = to_bf16_cuda((rng.standard_normal((B, Hq, 1, D)) * 0.3).astype(np.float32))
    kn_g = to_bf16_cuda((rng.standard_normal((B, 1, Hkv, D)) * 0.3).astype(np.float32))
    vn_g = to_bf16_cuda((rng.standard_normal((B, 1, Hkv, D)) * 0.3).astype(np.float32))
    out_g = sleek.empty((B, Hq, 1, D), dtype=sleek.bfloat16, device="cuda")
    po_sh, pm_sh = paged_kv_decode_scratch_shapes(B, Hq, 1, D, 4)
    part_o = sleek.empty(po_sh, dtype=sleek.float32, device="cuda")
    part_ml = sleek.empty(pm_sh, dtype=sleek.float32, device="cuda")

    cache.write_and_decode(q_g, kn_g, vn_g, None, pt_g, kvl_g, n_splits=4, part_o=part_o, part_ml=part_ml, out=out_g)
    sleek.cuda.synchronize()

    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g):
        cache.write_and_decode(q_g, kn_g, vn_g, None, pt_g, kvl_g, n_splits=4, part_o=part_o, part_ml=part_ml, out=out_g)
    assert g.nodes == 2  # Stage-1 + Stage-2

    for pos_step in (15, 16, 17, 31, 32):
        kvl_g.copy_(sleek.from_numpy(np.array([pos_step, pos_step], dtype=np.int32)))
        g.replay()
    sleek.cuda.synchronize()
    assert np.all(np.isfinite(bf16_cuda_to_f32(out_g)))


def test_review_fixes_cpu_overlap_primary_dev_stream_ref_grid_and_sm_cache(monkeypatch: pytest.MonkeyPatch):
    # HIGH-2: _validate_knew_layout disambiguates Tq == Hkv == 4 by q_layout
    kn_amb = _fake_cuda_tensor((2, 4, 4, 128), "bfloat16", 0x10000)
    vn_amb = _fake_cuda_tensor((2, 4, 4, 128), "bfloat16", 0x20000)
    assert pkv_kernels._validate_knew_layout(kn_amb, vn_amb, 2, 4, 4, 128, "bhsd", "t") == 0
    assert pkv_kernels._validate_knew_layout(kn_amb, vn_amb, 2, 4, 4, 128, "bthd", "t") == 1

    # HIGH-3: BF16 pdl=False and Tq=1 bthd route to core decode kernel; core exports stay distinct
    orig_primary_chk = pkv_kernels._check_primary_cuda_device
    called_core: list[tuple[Any, ...]] = []
    fake_runner = types.SimpleNamespace(launch_scalar=lambda *a, **kw: None)
    monkeypatch.setattr(pkv_kernels, "_get_decode_kernel", lambda *a, **kw: called_core.append((a, kw)) or fake_runner)
    monkeypatch.setattr(pkv_kernels, "_get_decode_ext_kernel", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should hit core")))
    monkeypatch.setattr(pkv_kernels, "resolve_target", lambda t=None, **kw: "sm_120a")
    monkeypatch.setattr(pkv_kernels, "resolve_stream", lambda **kw: None)
    monkeypatch.setattr(pkv_kernels, "_check_primary_cuda_device", lambda *a, **kw: None)
    q_bthd1 = _fake_cuda_tensor((1, 1, 4, 64), "bfloat16", 0x10000)
    kc = _fake_cuda_tensor((2, 16, 2, 64), "bfloat16", 0x20000)
    vc = _fake_cuda_tensor((2, 16, 2, 64), "bfloat16", 0x30000)
    pt = _fake_cuda_tensor((1, 2), "int32", 0x40000)
    kvl = _fake_cuda_tensor((1,), "int32", 0x50000)
    out = _fake_cuda_tensor((1, 1, 4, 64), "bfloat16", 0x60000)
    paged_kv_decode(q_bthd1, kc, vc, page_table=pt, kv_lens=kvl, q_layout="bthd", pdl=False, out=out)
    assert len(called_core) == 1 and called_core[0][1].get("pdl") is False

    # HIGH-4: overlap rejection, empty numel==0 alignment skip, and primary device check
    out_ov = _fake_cuda_tensor((1, 1, 4, 64), "bfloat16", 0x10000)
    with pytest.raises(ValueError, match="must not overlap"):
        paged_kv_decode(q_bthd1, kc, vc, page_table=pt, kv_lens=kvl, q_layout="bthd", out=out_ov)
    with pytest.raises(ValueError, match="must not overlap"):
        paged_kv_decode(q_bthd1, kc, vc, page_table=pt, kv_lens=kvl, q_layout="bthd", out=q_bthd1)
    q_rw = _fake_cuda_tensor((1, 4, 64), "bfloat16", 0x100000)
    k_rw = _fake_cuda_tensor((1, 2, 64), "bfloat16", 0x110000)
    v_rw = _fake_cuda_tensor((1, 2, 64), "bfloat16", 0x120000)
    cs_rw = _fake_cuda_tensor((16, 64), "float32", 0x130000)
    pos_rw = _fake_cuda_tensor((1,), "int32", 0x140000)
    slot_rw = _fake_cuda_tensor((1,), "int32", 0x150000)
    k_rw_out = _fake_cuda_tensor((1, 4, 64), "bfloat16", 0x110000)
    with pytest.raises(ValueError, match="must not overlap"):
        rope_and_write_paged_kv(q_rw, k_rw, v_rw, cs_rw, pos_rw, kc, vc, slot_rw, q_out=k_rw_out)
    monkeypatch.setattr(pkv_kernels, "_get_rope_write_kernel", lambda *a, **kw: fake_runner)
    rope_and_write_paged_kv(q_rw, k_rw, v_rw, cs_rw, pos_rw, kc, vc, slot_rw, q_out=q_rw)
    q_wad = _fake_cuda_tensor((1, 2, 1, 64), "bfloat16", 0x200000)
    kn_wad = _fake_cuda_tensor((1, 2, 1, 64), "bfloat16", 0x210000)
    vn_wad = _fake_cuda_tensor((1, 2, 1, 64), "bfloat16", 0x220000)
    with pytest.raises(ValueError, match="must not overlap"):
        write_and_decode_paged_kv(q_wad, kn_wad, vn_wad, kc, vc, None, pt, kvl, out=kn_wad)
    # Softcap FP32 finite bound check
    with pytest.raises(ValueError, match="softcap"):
        paged_kv_decode(q_bthd1, kc, vc, page_table=pt, kv_lens=kvl, q_layout="bthd", softcap=3.5e38, out=out)
    # Cache bool rejection + per_head scale init to 1.0 (no sleek.ones!)
    with pytest.raises(ValueError, match="num_blocks"):
        plan_kv_layer_vram(1, True, 16, 2, 64)
    with pytest.raises(ValueError, match="num_blocks"):
        PagedKVCache(num_blocks=4, block_size=16, num_kv_heads=True, head_dim=64)
    c_ph_cpu = PagedKVCache(
        num_blocks=2, block_size=16, num_kv_heads=3, head_dim=64, k_dtype="float8_e4m3fn", v_dtype="int8", scale_mode="per_head", device="cpu"
    )
    assert np.array_equal(c_ph_cpu.k_scale.numpy(), np.ones((3,), dtype=np.float32))
    assert np.array_equal(c_ph_cpu.v_scale.numpy(), np.ones((3,), dtype=np.float32))
    q_empty_mis = _fake_cuda_tensor((0, 4, 1, 64), "bfloat16", 0x10002)
    pkv_kernels._check_ptr_align("q_empty", q_empty_mis, 8, "t")
    with pytest.raises(ValueError, match="primary CUDA device"):
        monkeypatch.setattr(pkv_kernels, "_check_primary_cuda_device", orig_primary_chk)
        monkeypatch.setattr(sleek.cuda, "is_available", lambda: True)
        monkeypatch.setattr(sleek.cuda, "current_device", lambda: 1)
        paged_kv_decode(q_bthd1, kc, vc, page_table=pt, kv_lens=kvl, q_layout="bthd", out=out)

    # HIGH-5: alloc_like receives stream_ref (foreign tensor) when q is sleek-like
    monkeypatch.setattr(pkv_kernels, "_check_primary_cuda_device", lambda *a, **kw: None)
    foreign_pt = types.SimpleNamespace(
        shape=(1, 2),
        dtype=sleek.int32,
        is_cuda=True,
        cuda_stream=12345,
        device=types.SimpleNamespace(type="cuda", index=0),
        _ro=False,
        is_contiguous=lambda: True,
        data_ptr=lambda: 0x40000,
        element_size=lambda: 4,
        numel=lambda: 2,
    )
    alloc_refs: list[Any] = []
    ctx_refs: list[Any] = []

    @contextlib.contextmanager
    def _fake_alloc_stream(ref, _es):
        ctx_refs.append(ref)
        yield None

    def _fake_alloc_like(ref, shape, **kw):
        alloc_refs.append(ref)
        return _fake_cuda_tensor(shape, kw.get("dtype", "bfloat16"), 0x80000 + len(alloc_refs) * 0x10000)

    monkeypatch.setattr(pkv_kernels, "_pick_stream_ref", lambda _items: foreign_pt)
    monkeypatch.setattr(pkv_kernels, "_allocation_stream", _fake_alloc_stream)
    monkeypatch.setattr(pkv_kernels, "alloc_like", _fake_alloc_like)
    monkeypatch.setattr(pkv_kernels, "_get_decode_ext_kernel", lambda *a, **kw: fake_runner)
    monkeypatch.setattr(pkv_kernels, "_get_split_reduce_kernel", lambda *a, **kw: fake_runner)
    paged_kv_decode(q_bthd1, kc, vc, page_table=foreign_pt, kv_lens=kvl, q_layout="bthd", n_splits=2)
    assert ctx_refs == [foreign_pt]
    assert alloc_refs == [foreign_pt, foreign_pt, foreign_pt]

    # MEDIUM-2: n_splits > 65535 rejected
    with pytest.raises(ValueError, match="CUDA limit"):
        paged_kv_decode_scratch_shapes(1, 8, 1, 128, 65536)

    # MEDIUM-3: resolve_paged_kv_splits caches SM count per device across capture
    monkeypatch.setattr(_native, "primary_device_ordinal", lambda: 77)
    monkeypatch.setattr(_native, "device_count", lambda: 1)
    monkeypatch.setattr(_native, "device_attribute", lambda _attr: 148)
    monkeypatch.setattr(_capture, "depth", 0)
    try:
        sp_eager = resolve_paged_kv_splits(1, 8, 4096)
        monkeypatch.setattr(_capture, "depth", 1)
        sp_cap = resolve_paged_kv_splits(1, 8, 4096)
        assert sp_eager == sp_cap == 32
    finally:
        pkv_kernels._SM_COUNT_CACHE.pop(77, None)


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_review_fixes_nan_propagation_and_tq_eq_hkv_bhsd_gpu():
    rng = np.random.default_rng(4960)
    B, Hq, Hkv, Tq, D, bs = 2, 8, 4, 4, 128, 16

    # HIGH-1: NaN in Q/K/V propagates across decode_ext, split_reduce, write_and_decode, and prefill_ext!
    cache = PagedKVCache.allocate(8, bs, Hkv, D, dtype="bfloat16")
    pt_g = sleek.from_numpy(np.array([[0, 1], [2, 3]], dtype=np.int32)).to("cuda")
    kvl_g = sleek.from_numpy(np.array([10, 10], dtype=np.int32)).to("cuda")
    q_np = np.zeros((B, Hq, 1, D), dtype=np.float32)
    q_np[0, 0, 0, 0] = float("nan")
    q_g = to_bf16_cuda(q_np)
    for ns in (1, 4):
        o_d, l_d = cache.decode_attention(q_g, pt_g, kvl_g, n_splits=ns, return_lse=True)
        sleek.cuda.synchronize()
        assert np.all(np.isnan(bf16_cuda_to_f32(o_d)[0, 0]))
        assert np.isnan(l_d.cpu().numpy()[0, 0, 0])
        assert np.all(np.isfinite(bf16_cuda_to_f32(o_d)[1]))
    kn_z = sleek.zeros((B, 1, Hkv, D), dtype=sleek.bfloat16, device="cuda")
    vn_z = sleek.zeros((B, 1, Hkv, D), dtype=sleek.bfloat16, device="cuda")
    o_w, l_w = cache.write_and_decode(q_g, kn_z, vn_z, None, pt_g, kvl_g, n_splits=4, return_lse=True)
    sleek.cuda.synchronize()
    assert np.all(np.isnan(bf16_cuda_to_f32(o_w)[0, 0]))
    assert np.isnan(l_w.cpu().numpy()[0, 0, 0])
    ql_g = sleek.from_numpy(np.array([1, 1], dtype=np.int32)).to("cuda")
    o_p, l_p = cache.prefill_attention(
        q_g.transpose(1, 2).contiguous(), pt_g, ql_g, kvl_g, q_layout="bthd", return_lse=True
    )
    sleek.cuda.synchronize()
    assert np.all(np.isnan(bf16_cuda_to_f32(o_p)[0, 0, 0]))
    assert np.isnan(l_p.cpu().numpy()[0, 0, 0])
    # Core BF16 bhsd prefill NaN propagation
    o_pc, l_pc = cache.prefill_attention(q_g, pt_g, ql_g, kvl_g, q_layout="bhsd", return_lse=True)
    sleek.cuda.synchronize()
    assert np.all(np.isnan(bf16_cuda_to_f32(o_pc)[0, 0, 0]))
    assert np.isnan(l_pc.cpu().numpy()[0, 0, 0])
    # Single NaN key in cache propagates through core BF16 decode & prefill
    c_nk = PagedKVCache.allocate(4, bs, Hkv, D, dtype="bfloat16")
    k_nan_np = np.zeros((1, Hkv, D), dtype=np.float32)
    k_nan_np[0, 0, 0] = float("nan")
    c_nk.write_tokens(
        to_bf16_cuda(k_nan_np),
        sleek.zeros((1, Hkv, D), dtype=sleek.bfloat16, device="cuda"),
        sleek.from_numpy(np.array([0], dtype=np.int32)).to("cuda"),
    )
    q_ok = sleek.zeros((1, Hq, 1, D), dtype=sleek.bfloat16, device="cuda")
    pt_ok = sleek.from_numpy(np.array([[0]], dtype=np.int32)).to("cuda")
    ql_ok = sleek.from_numpy(np.array([1], dtype=np.int32)).to("cuda")
    kvl_ok = sleek.from_numpy(np.array([1], dtype=np.int32)).to("cuda")
    o_dk, l_dk = c_nk.decode_attention(q_ok, pt_ok, kvl_ok, return_lse=True)
    o_pk, l_pk = c_nk.prefill_attention(q_ok, pt_ok, ql_ok, kvl_ok, q_layout="bhsd", return_lse=True)
    sleek.cuda.synchronize()
    assert np.all(np.isnan(bf16_cuda_to_f32(o_dk)[0, : Hq // Hkv]))
    assert np.all(np.isnan(l_dk.cpu().numpy()[0, : Hq // Hkv, 0]))
    assert np.all(np.isnan(bf16_cuda_to_f32(o_pk)[0, : Hq // Hkv, 0]))
    assert np.all(np.isnan(l_pk.cpu().numpy()[0, : Hq // Hkv, 0]))

    # HIGH-2: Tq == Hkv == 4 with q_layout="bhsd" and BHSD k_new/v_new matches reference exactly
    c_f = PagedKVCache.allocate(16, bs, Hkv, D, dtype="bfloat16")
    c_r = PagedKVCache.allocate(16, bs, Hkv, D, dtype="bfloat16")
    pt_np = np.array([[0, 1], [2, 3]], dtype=np.int32)
    pt2 = sleek.from_numpy(pt_np).to("cuda")
    kvl2 = sleek.from_numpy(np.array([2, 3], dtype=np.int32)).to("cuda")
    q4 = to_bf16_cuda((rng.standard_normal((B, Hq, Tq, D)) * 0.35).astype(np.float32))
    kn_bhsd = to_bf16_cuda((rng.standard_normal((B, Hkv, Tq, D)) * 0.4).astype(np.float32))
    vn_bhsd = to_bf16_cuda((rng.standard_normal((B, Hkv, Tq, D)) * 0.4).astype(np.float32))
    o_f = c_f.write_and_decode(q4, kn_bhsd, vn_bhsd, None, pt2, kvl2, q_layout="bhsd")
    slots = []
    for b in range(B):
        for t in range(Tq):
            pos = int([2, 3][b]) + t
            slots.append(int(pt_np[b, pos // bs]) * bs + (pos % bs))
    kn_np = bf16_cuda_to_f32(kn_bhsd).transpose(0, 2, 1, 3).reshape(B * Tq, Hkv, D)
    vn_np = bf16_cuda_to_f32(vn_bhsd).transpose(0, 2, 1, 3).reshape(B * Tq, Hkv, D)
    kn_t, vn_t = to_bf16_cuda(kn_np), to_bf16_cuda(vn_np)
    c_r.write_tokens(kn_t, vn_t, sleek.from_numpy(np.array(slots, dtype=np.int32)).to("cuda"))
    o_r = c_r.decode_attention(q4, pt2, sleek.from_numpy(np.array([2 + Tq, 3 + Tq], dtype=np.int32)).to("cuda"), q_layout="bhsd")
    sleek.cuda.synchronize()
    assert np.array_equal(c_f.k_cache.view(sleek.uint16).cpu().numpy(), c_r.k_cache.view(sleek.uint16).cpu().numpy())
    assert np.array_equal(c_f.v_cache.view(sleek.uint16).cpu().numpy(), c_r.v_cache.view(sleek.uint16).cpu().numpy())
    np.testing.assert_allclose(bf16_cuda_to_f32(o_f), bf16_cuda_to_f32(o_r), rtol=1.5e-2, atol=1.5e-2)
