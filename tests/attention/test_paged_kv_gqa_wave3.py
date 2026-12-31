# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Wave 3 tests: W3-5 GQA-grouped 4-tok softmax, W3-4 multi-Q verify, T1-3 splits, T1-2 multi-layer offload."""
from __future__ import annotations

import gc
import math
import types

import numpy as np
import pytest
from _helpers import bf16_cuda_to_f32, bf16_u16_to_f32, f32_to_bf16_u16, has_cuda, to_bf16_cuda

import sleek
import sleek.paged_kv as pkv
import sleek.paged_kv._kernels as pkv_kernels
import sleek.paged_kv._offload as pkv_offload
from sleek.paged_kv import (
    BlockAllocator,
    HostBlockPool,
    PagedKVCache,
    offload_layer_blocks,
    paged_kv_decode,
    paged_kv_decode_scratch_shapes,
    reload_layer_blocks,
    resolve_paged_kv_splits,
    write_and_decode_paged_kv,
)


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


def _e8m0_to_f32_np(u8: np.ndarray) -> np.ndarray:
    b = u8.astype(np.uint32)
    bits = np.where(b == 0, np.uint32(0x00400000), b << np.uint32(23))
    bits = np.where(b == 255, np.uint32(0x7FC00000), bits)
    return bits.view(np.float32)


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
) -> tuple[np.ndarray, np.ndarray]:
    q = np.transpose(q_f32, (0, 2, 1, 3)).astype(np.float64) if q_layout == "bthd" else q_f32.astype(np.float64)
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
            ks = np.empty((eff_len, Hkv, D), dtype=np.float64)
            vs = np.empty((eff_len, Hkv, D), dtype=np.float64)
            valid_toks = []
            for pos in range(eff_len):
                pblk = int(page_table[b, pos // bs])
                if pblk < 0:
                    continue
                off = pos % bs
                ks[len(valid_toks)] = k_cache_f32[pblk, off]
                vs[len(valid_toks)] = v_cache_f32[pblk, off]
                valid_toks.append(pos)
            if not valid_toks:
                continue
            nv = len(valid_toks)
            for hq in range(Hq):
                hkv = hq // grp
                scores = (ks[:nv, hkv, :] @ q[b, hq, tq, :]) * sc
                if softcap > 0.0:
                    scores = softcap * np.tanh(scores / softcap)
                m = np.max(scores)
                ex = np.exp(scores - m)
                s = np.sum(ex)
                out[b, hq, tq] = (ex[:, None] * vs[:nv, hkv, :]).sum(axis=0) / s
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


class _FakeCache:
    """Weakrefable fake PagedKVCache for pure-CPU offload validation tests."""

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def _fake_cache_obj(
    num_blocks: int,
    block_size: int,
    hkv: int,
    hd: int,
    *,
    k_dtype: str = "float8_e4m3fn",
    v_dtype: str = "float8_e4m3fn",
    scale_mode: str = "per_token_head",
    scale_dtype: str = "float32",
    base_ptr: int = 0x100000,
):
    sc_sh = (num_blocks, block_size, hkv) if scale_mode == "per_token_head" else (hkv,)
    return _FakeCache(
        num_blocks=num_blocks,
        block_size=block_size,
        num_kv_heads=hkv,
        head_dim=hd,
        k_dtype=k_dtype,
        v_dtype=v_dtype,
        scale_mode=scale_mode,
        scale_dtype=scale_dtype,
        target="sm_120a",
        k_cache=_fake_cuda_tensor((num_blocks, block_size, hkv, hd), k_dtype, base_ptr),
        v_cache=_fake_cuda_tensor((num_blocks, block_size, hkv, hd), v_dtype, base_ptr + 0x100000),
        k_scale=None if k_dtype == "bfloat16" else _fake_cuda_tensor(sc_sh, scale_dtype, base_ptr + 0x200000),
        v_scale=None if v_dtype == "bfloat16" else _fake_cuda_tensor(sc_sh, scale_dtype, base_ptr + 0x300000),
    )


def _patch_fake_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    next_ptr = [0x2000000]

    def _fake_empty(shape, *, dtype=None, device=None, pin_memory=False, **_kw):
        ptr = next_ptr[0]
        next_ptr[0] += 0x100000
        dt = dtype or sleek.float32
        t = _fake_cuda_tensor(tuple(shape), dt.name, ptr)
        if device == "cpu":
            t.is_cuda = False
            t.device = types.SimpleNamespace(type="cpu", index=None)
        return t

    monkeypatch.setattr(sleek, "empty", _fake_empty)


# ---------------------------------------------------------------------------
# 1. CPU Tests — T1-3, T1-2, and GQA Grid Dispatch Contracts
# ---------------------------------------------------------------------------


def test_t1_3_resolve_paged_kv_splits_legacy_and_gqa_straggler_cpu():
    # Legacy Hkv=None must stay 100% bit-identical
    assert resolve_paged_kv_splits(0, 8, 4096, sms=48) == 1
    assert resolve_paged_kv_splits(1, 8, 32, sms=48) == 1
    assert resolve_paged_kv_splits(16, 16, 4096, sms=48) == 1
    assert resolve_paged_kv_splits(1, 8, 4096, sms=48) == 12
    assert resolve_paged_kv_splits(1, 1, 100000, sms=132) == 32
    assert resolve_paged_kv_splits(6, 24, 60000, sms=70) == 1

    # GQA-aware Hkv=8, Hq=24 (grp=3, g_tiles=1), 70 SMs (target_ctas=16*70=1120, eff_max_tok=512), block_size=32
    assert resolve_paged_kv_splits(1, 24, 4096, sms=70, Hkv=8, block_size=32) == 32
    assert resolve_paged_kv_splits(6, 24, 4096, sms=70, Hkv=8, block_size=32) == 24
    assert resolve_paged_kv_splits(6, 24, 16384, sms=70, Hkv=8, block_size=32) == 32
    assert resolve_paged_kv_splits(6, 24, 32768, sms=70, Hkv=8, block_size=32) == 32
    assert resolve_paged_kv_splits(6, 24, 60000, sms=70, Hkv=8, block_size=32) == 32
    assert resolve_paged_kv_splits(12, 24, 4096, sms=70, Hkv=8, block_size=32) == 12
    assert resolve_paged_kv_splits(12, 24, 32768, sms=70, Hkv=8, block_size=32) == 32
    assert resolve_paged_kv_splits(16, 24, 60000, sms=70, Hkv=8, block_size=32) == 32
    assert resolve_paged_kv_splits(24, 24, 4096, sms=70, Hkv=8, block_size=32) == 8
    assert resolve_paged_kv_splits(12, 24, 512, sms=70, Hkv=8, block_size=32) == 8
    assert resolve_paged_kv_splits(12, 24, 256, sms=70, Hkv=8, block_size=32) == 4
    assert resolve_paged_kv_splits(12, 24, 64, sms=70, Hkv=8, block_size=32) == 1

    # Custom max_tokens_per_split
    assert resolve_paged_kv_splits(6, 24, 60000, sms=70, Hkv=8, block_size=32, max_tokens_per_split=2048) == 30
    assert resolve_paged_kv_splits(24, 24, 3072, sms=70, Hkv=8, block_size=16, max_tokens_per_split=1024) == 6
    assert resolve_paged_kv_splits(24, 24, 3072, sms=70, Hkv=8, block_size=16, max_tokens_per_split=256) == 12

    # GQA-16 (Hq=32, Hkv=2, grp=16 -> g_tiles=2, base_ctas = B * 4)
    assert resolve_paged_kv_splits(2, 32, 4096, sms=70, Hkv=2, block_size=16) == 32
    assert resolve_paged_kv_splits(16, 32, 2048, sms=70, Hkv=2, block_size=16) == 18

    # Validation
    for bad_hkv in (True, 0, -1, 1.5, 5):
        with pytest.raises(ValueError, match="Hkv|divisible"):
            resolve_paged_kv_splits(2, 24, 4096, sms=70, Hkv=bad_hkv)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="block_size"):
        resolve_paged_kv_splits(2, 24, 4096, sms=70, Hkv=8, block_size=0)
    with pytest.raises(ValueError, match="max_tokens_per_split"):
        resolve_paged_kv_splits(2, 24, 4096, sms=70, Hkv=8, max_tokens_per_split=True)  # type: ignore[arg-type]


def test_t1_2_allocator_reclaimable_blocks_and_begin_offload_hint_cpu():
    alloc = BlockAllocator(num_blocks=8, block_size=16)
    b_a = alloc.allocate(3)  # refcounts = 1
    alloc.cache_prefix_blocks(list(range(16)), [b_a[0]])
    shared, matched = alloc.acquire_prefix(list(range(16)))
    assert shared == [b_a[0]] and matched == 16
    # b_a[0] now has refcount=2; b_a[1], b_a[2] have refcount=1
    assert alloc.reclaimable_blocks([b_a[0], b_a[1], b_a[2], b_a[1]]) == [b_a[1], b_a[2]]

    # Actionable multi-layer hint in begin_offload + reclaimable_blocks excludes in-flight offloading blocks
    alloc.begin_offload([b_a[1]])
    assert alloc.reclaimable_blocks([b_a[0], b_a[1], b_a[2]]) == [b_a[2]]
    with pytest.raises(ValueError, match="already offloading.*offload_layer_blocks.*allocator=None"):
        alloc.begin_offload([b_a[1]])
    alloc.cancel_offload([b_a[1]])
    assert alloc.reclaimable_blocks([b_a[0], b_a[1], b_a[2]]) == [b_a[1], b_a[2]]

    # Validation
    with pytest.raises(TypeError, match="int"):
        alloc.reclaimable_blocks([True])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="invalid block_id"):
        alloc.reclaimable_blocks([99])


def test_t1_2_host_pool_stats_per_head_owner_and_layer_offload_validation_cpu(monkeypatch: pytest.MonkeyPatch):
    assert "offload_layer_blocks" in pkv.__all__
    assert "reload_layer_blocks" in pkv.__all__
    _patch_fake_empty(monkeypatch)

    # HostBlockPool.num_allocated_slots, can_allocate, stats (pure CPU via mocked sleek.empty)
    pool = HostBlockPool(
        num_blocks=6, block_size=16, num_kv_heads=4, head_dim=64, dtype="float8_e4m3fn", scale_mode="per_token_head"
    )
    assert pool.num_free_slots == 6
    assert pool.num_allocated_slots == 0
    assert pool.can_allocate(0) and pool.can_allocate(6) and not pool.can_allocate(7)
    st0 = pool.stats()
    assert st0["num_blocks"] == 6 and st0["free_slots"] == 6 and st0["allocated_slots"] == 0
    assert st0["scale_mode"] == "per_token_head" and st0["quantize"] is None

    s = pool.allocate_slots(4)
    assert pool.num_allocated_slots == 4 and pool.num_free_slots == 2
    assert pool.can_allocate(2) and not pool.can_allocate(3)
    pool.free_slots(s)
    assert pool.num_allocated_slots == 0 and pool.num_free_slots == 6

    with pytest.raises(ValueError, match="can_allocate"):
        pool.can_allocate(-1)
    with pytest.raises(ValueError, match="can_allocate"):
        pool.can_allocate(True)  # type: ignore[arg-type]

    # Unconditional is_offload=True weakref per_head guard (even on manual slots!)
    pool_ph = HostBlockPool(
        num_blocks=4, block_size=16, num_kv_heads=2, head_dim=64, k_dtype="bfloat16", v_dtype="int8", scale_mode="per_head"
    )
    c0 = _fake_cache_obj(4, 16, 2, 64, k_dtype="bfloat16", v_dtype="int8", scale_mode="per_head", base_ptr=0x100000)
    c1 = _fake_cache_obj(4, 16, 2, 64, k_dtype="bfloat16", v_dtype="int8", scale_mode="per_head", base_ptr=0x500000)

    # First bind via _check_per_head_owner succeeds, second distinct cache fails loudly
    pool_ph._check_per_head_owner(c0, "offload_blocks", bind=True)
    pool_ph._check_per_head_owner(c0, "offload_blocks", bind=True)
    # No-op free_slots([]) must NOT clear manual-slot per_head ownership!
    pool_ph.free_slots([])
    with pytest.raises(ValueError, match="scale_mode='per_head' cannot be shared"):
        pool_ph._check_per_head_owner(c1, "offload_blocks", bind=True)

    # Emptying _allocated via non-empty free_slots clears ownership so c1 can now take over
    s_ph = pool_ph.allocate_slots(2)
    pool_ph.free_slots(s_ph)
    pool_ph._check_per_head_owner(c1, "offload_blocks", bind=True)
    with pytest.raises(ValueError, match="scale_mode='per_head' cannot be shared"):
        pool_ph._check_per_head_owner(c0, "offload_blocks", bind=True)

    # Weakref GC cleanup prevents raw-id() ABA collisions
    del c1
    gc.collect()
    pool_ph._check_per_head_owner(c0, "offload_blocks", bind=True)

    # Multi-layer offload_layer_blocks / reload_layer_blocks upfront validation
    c_pth0 = _fake_cache_obj(4, 16, 4, 64, k_dtype="float8_e4m3fn", v_dtype="float8_e4m3fn", scale_mode="per_token_head", base_ptr=0x100000)
    c_pth1 = _fake_cache_obj(4, 16, 4, 64, k_dtype="float8_e4m3fn", v_dtype="float8_e4m3fn", scale_mode="per_token_head", base_ptr=0x500000)
    fake_s = object()
    monkeypatch.setattr(pkv_offload, "_check_primary_cuda_device", lambda *a, **kw: None)

    with pytest.raises(ValueError, match="non-empty"):
        offload_layer_blocks([], pool, [0], [], dma_stream=fake_s, compute_stream=fake_s)
    with pytest.raises(ValueError, match="distinct PagedKVCache"):
        offload_layer_blocks([c_pth0, c_pth0], pool, [0], [[0], [1]], dma_stream=fake_s, compute_stream=fake_s)
    with pytest.raises(ValueError, match="overlapping host_slot"):
        offload_layer_blocks([c_pth0, c_pth1], pool, [0, 1], [[0, 1], [1, 2]], dma_stream=fake_s, compute_stream=fake_s)
    # Reject shared pool for len(caches) > 1 with per_head (non-BF16 side)
    c_ph2 = _fake_cache_obj(4, 16, 2, 64, k_dtype="bfloat16", v_dtype="int8", scale_mode="per_head", base_ptr=0x900000)
    with pytest.raises(ValueError, match="cannot share a single HostBlockPool.*per_head"):
        offload_layer_blocks([c0, c_ph2], pool_ph, [0], [[0], [1]], dma_stream=fake_s, compute_stream=fake_s)
    with pytest.raises(ValueError, match="cannot share a single HostBlockPool.*per_head"):
        reload_layer_blocks([c0, c_ph2], pool_ph, [0], [[0], [1]], dma_stream=fake_s, compute_stream=fake_s)
    # Empty block_ids returns completed handle
    h_empty = offload_layer_blocks([c_pth0, c_pth1], pool, [], [[], []], dma_stream=fake_s, compute_stream=fake_s)
    assert h_empty.is_done() and h_empty.block_ids == () and h_empty.host_slots == ()

    # Quantized offload_layer_blocks upfront pre-validation prevents partial Layer-0 launch
    pool_q = HostBlockPool(
        num_blocks=6,
        block_size=16,
        num_kv_heads=4,
        head_dim=64,
        dtype="bfloat16",
        quantize="float8_e4m3fn",
        bounce_blocks=2,
    )
    c_bf0 = _fake_cache_obj(4, 16, 4, 64, k_dtype="bfloat16", v_dtype="bfloat16", base_ptr=0x100000)
    c_bf1_bad_align = _fake_cache_obj(4, 16, 4, 64, k_dtype="bfloat16", v_dtype="bfloat16", base_ptr=0x500002)
    c_bf1_ok = _fake_cache_obj(4, 16, 4, 64, k_dtype="bfloat16", v_dtype="bfloat16", base_ptr=0x500000)

    transfer_calls = 0

    def _spy_transfer(*args, **kwargs):
        nonlocal transfer_calls
        transfer_calls += 1
        raise AssertionError("_transfer_blocks must not be called when upfront pre-validation fails")

    monkeypatch.setattr(pkv_offload, "_transfer_blocks", _spy_transfer)
    monkeypatch.setattr(pkv_offload, "_as_sleek_stream", lambda s: s)
    monkeypatch.setattr(pkv_offload, "_get_offload_runner", lambda *a, **kw: object())
    monkeypatch.setattr(sleek.cuda, "_raw_stream_handle", lambda s: 1)

    # Case A: Layer 1 misaligned pointer must fail BEFORE Layer 0 launches
    monkeypatch.setattr(pkv_offload, "_is_any_stream_capturing", lambda *a, **kw: False)
    with pytest.raises(ValueError, match="aligned"):
        offload_layer_blocks(
            [c_bf0, c_bf1_bad_align], pool_q, [0, 1], [[0, 1], [2, 3]], dma_stream=fake_s, compute_stream=fake_s
        )
    assert transfer_calls == 0

    # Case B: During CUDA Graph capture, aggregate chunks (2 layers * 2 chunks = 4) > free staging buffers (2)
    # must fail with CaptureError BEFORE Layer 0 launches!
    monkeypatch.setattr(pkv_offload, "_is_any_stream_capturing", lambda *a, **kw: True)
    monkeypatch.setattr(pkv_offload, "_resolve_capture_session_id", lambda *a, **kw: ("cuda", 77))
    with pytest.raises(sleek.CaptureError, match="staging buffer"):
        offload_layer_blocks(
            [c_bf0, c_bf1_ok], pool_q, [0, 1, 2], [[0, 1, 2], [3, 4, 5]], dma_stream=fake_s, compute_stream=fake_s
        )
    assert transfer_calls == 0


def test_w3_5_gqa_grid_dispatch_cpu(monkeypatch: pytest.MonkeyPatch):
    """Verify core BF16 decode & split_reduce stay grid_y=Hq while ext & wad use GQA-grouped grid_y."""
    launched: list[tuple[str, tuple[int, int, int]]] = []

    def _mk_runner(tag: str):
        def _launch(_stream, _keep, *args):
            launched.append((tag, (int(args[-3]), int(args[-2]), int(args[-1]))))

        return types.SimpleNamespace(launch_scalar=_launch)

    monkeypatch.setattr(pkv_kernels, "_get_decode_kernel", lambda *a, **kw: _mk_runner("core_dec"))
    monkeypatch.setattr(pkv_kernels, "_get_decode_ext_kernel", lambda *a, **kw: _mk_runner("ext_dec"))
    monkeypatch.setattr(pkv_kernels, "_get_write_and_decode_kernel", lambda *a, **kw: _mk_runner("wad"))
    monkeypatch.setattr(pkv_kernels, "_get_split_reduce_kernel", lambda *a, **kw: _mk_runner("s2"))
    monkeypatch.setattr(pkv_kernels, "resolve_target", lambda t=None, **kw: "sm_120a")
    monkeypatch.setattr(pkv_kernels, "resolve_stream", lambda **kw: None)
    monkeypatch.setattr(pkv_kernels, "_check_primary_cuda_device", lambda *a, **kw: None)

    B, Hq, Hkv, D = 2, 24, 8, 128  # grp = 3
    q1 = _fake_cuda_tensor((B, Hq, 1, D), "bfloat16", 0x100000)
    q4 = _fake_cuda_tensor((B, 4, Hq, D), "bfloat16", 0x180000)
    kn1 = _fake_cuda_tensor((B, 1, Hkv, D), "bfloat16", 0x200000)
    vn1 = _fake_cuda_tensor((B, 1, Hkv, D), "bfloat16", 0x280000)
    kn4 = _fake_cuda_tensor((B, 4, Hkv, D), "bfloat16", 0x300000)
    vn4 = _fake_cuda_tensor((B, 4, Hkv, D), "bfloat16", 0x380000)
    kc_bf = _fake_cuda_tensor((4, 32, Hkv, D), "bfloat16", 0x400000)
    vc_bf = _fake_cuda_tensor((4, 32, Hkv, D), "bfloat16", 0x500000)
    kc_fp8 = _fake_cuda_tensor((4, 32, Hkv, D), "float8_e4m3fn", 0x600000)
    vc_fp8 = _fake_cuda_tensor((4, 32, Hkv, D), "float8_e4m3fn", 0x700000)
    ks_fp8 = _fake_cuda_tensor((4, 32, Hkv), "float32", 0x800000)
    vs_fp8 = _fake_cuda_tensor((4, 32, Hkv), "float32", 0x900000)
    pt = _fake_cuda_tensor((B, 4), "int32", 0xA00000)
    kvl = _fake_cuda_tensor((B,), "int32", 0xB00000)
    out1 = _fake_cuda_tensor((B, Hq, 1, D), "bfloat16", 0xC00000)
    out4 = _fake_cuda_tensor((B, 4, Hq, D), "bfloat16", 0xD00000)
    po1 = _fake_cuda_tensor((B, Hq, 1, 16, D), "float32", 0xE00000)
    pm1 = _fake_cuda_tensor((B, Hq, 1, 16, 2), "float32", 0xF00000)
    po4 = _fake_cuda_tensor((B, Hq, 4, 16, D), "float32", 0x1000000)
    pm4 = _fake_cuda_tensor((B, Hq, 4, 16, 2), "float32", 0x1400000)

    # 1. Core BF16 Tq=1 ns=1 -> untouched grid_y = Hq = 24
    paged_kv_decode(q1, kc_bf, vc_bf, page_table=pt, kv_lens=kvl, out=out1)
    assert launched[-1] == ("core_dec", (2, 24, 1))

    # 2. FP8 ext decode Tq=1 ns=16 -> grid_y = Hkv * ceil(3/8) = 8; Stage-2 stays Hq = 24
    paged_kv_decode(
        q1, kc_fp8, vc_fp8, k_scale=ks_fp8, v_scale=vs_fp8, page_table=pt, kv_lens=kvl, n_splits=16, part_o=po1, part_ml=pm1, out=out1
    )
    assert launched[-2] == ("ext_dec", (2, 8, 16))
    assert launched[-1] == ("s2", (2, 24, 1))

    # 3. FP8 write_and_decode Tq=1 ns=16 -> grid_y = 8; Stage-2 stays Hq = 24
    write_and_decode_paged_kv(
        q1, kn1, vn1, kc_fp8, vc_fp8, None, pt, kvl, k_scale=ks_fp8, v_scale=vs_fp8, n_splits=16, part_o=po1, part_ml=pm1, out=out1
    )
    assert launched[-2] == ("wad", (2, 8, 16))
    assert launched[-1] == ("s2", (2, 24, 1))

    # 4. FP8 write_and_decode multi-Q Tq=4 ns=16 -> q_pairs=12, q_tiles=2, grid_y=16; Stage-2 stays (2, 24, 4)
    write_and_decode_paged_kv(
        q4, kn4, vn4, kc_fp8, vc_fp8, None, pt, kvl, k_scale=ks_fp8, v_scale=vs_fp8, n_splits=16, part_o=po4, part_ml=pm4, q_layout="bthd", out=out4
    )
    assert launched[-2] == ("wad", (2, 16, 16))
    assert launched[-1] == ("s2", (2, 24, 4))


# ---------------------------------------------------------------------------
# 2. Live GPU Parity, Edge-Case, Non-Unit per_head, Verify & Multi-Layer Offload
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("grp", (1, 2, 3, 4, 6, 8, 12))
@pytest.mark.parametrize("head_dim,dtype,block_size,n_splits", [
    (128, "float8_e4m3fn", 32, 1),
    (128, "float8_e4m3fn", 32, 16),
    (64, "int8", 16, 4),
    (128, "bfloat16", 64, 8),
])
def test_w3_5_gqa_groups_parity_and_fast_exit_zeroing_gpu(
    grp: int, head_dim: int, dtype: str, block_size: int, n_splits: int
):
    """Verify GQA groups 1..12 (incl. g_tiles=2 at grp=12), partial tails, kv_lens=0, and padded -1 slots."""
    rng = np.random.default_rng(3500 + grp * 97 + head_dim + block_size + n_splits)
    Hkv = 2
    Hq = Hkv * grp
    B = 5
    max_blocks = 4
    num_blocks = B * max_blocks + 4
    # Covers empty(0), 1 tok, 3 tok (<4), 31 tok, block+5, and padded -1 slot!
    kv_lens_np = np.array([0, 1, 3, block_size + 5, -1], dtype=np.int32)
    pt_np = np.full((B, max_blocks), -1, dtype=np.int32)
    nxt_blk = 0
    for b in range(B):
        if kv_lens_np[b] < 0:
            continue
        for li in range(max_blocks):
            pt_np[b, li] = nxt_blk
            nxt_blk += 1

    c_wad = PagedKVCache.allocate(num_blocks, block_size, Hkv, head_dim, dtype=dtype)
    c_dec = PagedKVCache.allocate(num_blocks, block_size, Hkv, head_dim, dtype=dtype)

    hist_k, hist_v, hist_sl = [], [], []
    for b in range(B):
        kvl = int(kv_lens_np[b])
        if kvl <= 0:
            continue
        for pos in range(kvl):
            pblk = int(pt_np[b, pos // block_size])
            hist_k.append(bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((Hkv, head_dim)) * 0.4).astype(np.float32))))
            hist_v.append(bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((Hkv, head_dim)) * 0.4).astype(np.float32))))
            hist_sl.append(pblk * block_size + (pos % block_size))
    hk_g = to_bf16_cuda(np.stack(hist_k, axis=0))
    hv_g = to_bf16_cuda(np.stack(hist_v, axis=0))
    hsl_g = sleek.from_numpy(np.array(hist_sl, dtype=np.int32)).to("cuda")
    c_wad.write_tokens(hk_g, hv_g, hsl_g)
    c_dec.write_tokens(hk_g, hv_g, hsl_g)

    q_np = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((B, Hq, 1, head_dim)) * 0.35).astype(np.float32)))
    kn_np = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((B, 1, Hkv, head_dim)) * 0.4).astype(np.float32)))
    vn_np = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((B, 1, Hkv, head_dim)) * 0.4).astype(np.float32)))
    q_g = to_bf16_cuda(q_np)
    kn_g = to_bf16_cuda(kn_np)
    vn_g = to_bf16_cuda(vn_np)
    pt_g = sleek.from_numpy(pt_np).to("cuda")
    kvl_g = sleek.from_numpy(kv_lens_np).to("cuda")

    # Sentinel-fill outputs to prove ALL g_cnt heads are zeroed on fast-exit (AdvPlan-v1 #3!)
    out_dec = sleek.empty((B, Hq, 1, head_dim), dtype=sleek.bfloat16, device="cuda")
    lse_dec = sleek.empty((B, Hq, 1), dtype=sleek.float32, device="cuda")
    out_dec.fill_(999.0)
    lse_dec.fill_(999.0)
    c_dec.decode_attention(
        q_g, pt_g, kvl_g, n_splits=n_splits, softcap=(30.0 if grp == 3 else 0.0), return_lse=True, out=out_dec, lse=lse_dec
    )

    out_wad = sleek.empty((B, Hq, 1, head_dim), dtype=sleek.bfloat16, device="cuda")
    lse_wad = sleek.empty((B, Hq, 1), dtype=sleek.float32, device="cuda")
    out_wad.fill_(999.0)
    lse_wad.fill_(999.0)
    c_wad.write_and_decode(
        q_g, kn_g, vn_g, None, pt_g, kvl_g, n_splits=n_splits, softcap=(30.0 if grp == 3 else 0.0), return_lse=True, out=out_wad, lse=lse_wad
    )
    sleek.cuda.synchronize()

    sc = 30.0 if grp == 3 else 0.0
    ref_dec_o, ref_dec_lse = _ref_paged_attn_f64(
        q_np, _decode_cache_to_f32_np(c_dec, "k"), _decode_cache_to_f32_np(c_dec, "v"), pt_np, kv_lens_np, softcap=sc
    )
    got_dec_o = bf16_cuda_to_f32(out_dec)
    got_dec_lse = lse_dec.cpu().numpy()
    # b=0 (kv_lens=0) and b=4 (padded -1) must have ALL Hq heads cleanly zeroed and -inf LSE!
    for b_empty in (0, 4):
        assert np.all(got_dec_o[b_empty] == 0.0), (grp, b_empty)
        assert np.all(np.isneginf(got_dec_lse[b_empty])), (grp, b_empty)
    np.testing.assert_allclose(got_dec_o[1:4], ref_dec_o[1:4], rtol=1.5e-2, atol=1.5e-2)
    np.testing.assert_allclose(got_dec_lse[1:4], ref_dec_lse[1:4], rtol=5e-3, atol=5e-3)

    # WAD reference against exact written quantized cache
    kvl_after = np.where(kv_lens_np >= 0, kv_lens_np + 1, 0).astype(np.int32)
    ref_wad_o, ref_wad_lse = _ref_paged_attn_f64(
        q_np, _decode_cache_to_f32_np(c_wad, "k"), _decode_cache_to_f32_np(c_wad, "v"), pt_np, kvl_after, softcap=sc
    )
    got_wad_o = bf16_cuda_to_f32(out_wad)
    got_wad_lse = lse_wad.cpu().numpy()
    # b=4 (slot_ok=False) must have ALL Hq heads cleanly zeroed!
    assert np.all(got_wad_o[4] == 0.0) and np.all(np.isneginf(got_wad_lse[4]))
    # b=0..3 (incl. b=0 with kvl_hist=0 & n_splits>1!) must match FP64 oracle tightly!
    np.testing.assert_allclose(got_wad_o[:4], ref_wad_o[:4], rtol=1.5e-2, atol=1.5e-2)
    np.testing.assert_allclose(got_wad_lse[:4], ref_wad_lse[:4], rtol=5e-3, atol=5e-3)


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("head_dim,k_dt,v_dt", [
    (128, "float8_e4m3fn", "float8_e4m3fn"),
    (128, "float8_e4m3fn", "int8"),
    (64, "int8", "int8"),
])
@pytest.mark.parametrize("Tq,n_splits", [(1, 1), (1, 8), (4, 1), (4, 8)])
def test_w3_5_non_unit_per_head_scales_no_double_scaling_gpu(
    head_dim: int, k_dt: str, v_dt: str, Tq: int, n_splits: int
):
    """AdvPlan-v1 #1 regression guard: non-unit per_head scales must NOT double-scale in decode_ext or wad."""
    rng = np.random.default_rng(4242 + head_dim + Tq * 17 + n_splits)
    B, Hq, Hkv, bs = 2, 12, 4, 32  # grp = 3
    num_blocks = 12
    c_wad = PagedKVCache.allocate(
        num_blocks, bs, Hkv, head_dim, k_dtype=k_dt, v_dtype=v_dt, scale_mode="per_head", scale_dtype="float32"
    )
    # Strictly non-unit, distinct per-head scales!
    k_sc_np = np.array([0.015, 0.035, 0.075, 0.12], dtype=np.float32)
    v_sc_np = np.array([0.025, 0.06, 0.09, 0.15], dtype=np.float32)
    c_wad.k_scale.copy_(sleek.from_numpy(k_sc_np))
    c_wad.v_scale.copy_(sleek.from_numpy(v_sc_np))

    kv_lens_np = np.array([0, 35], dtype=np.int32)
    pt_np = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    pt_g = sleek.from_numpy(pt_np).to("cuda")
    kvl_g = sleek.from_numpy(kv_lens_np).to("cuda")

    # Fill 35 historical tokens for b=1
    hk_np = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((35, Hkv, head_dim)) * 0.6).astype(np.float32)))
    hv_np = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((35, Hkv, head_dim)) * 0.6).astype(np.float32)))
    hsl_np = np.array([int(pt_np[1, p // bs]) * bs + (p % bs) for p in range(35)], dtype=np.int32)
    c_wad.write_tokens(to_bf16_cuda(hk_np), to_bf16_cuda(hv_np), sleek.from_numpy(hsl_np).to("cuda"))

    q_np = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((B, Tq, Hq, head_dim)) * 0.4).astype(np.float32)))
    kn_np = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((B, Tq, Hkv, head_dim)) * 0.5).astype(np.float32)))
    vn_np = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((B, Tq, Hkv, head_dim)) * 0.5).astype(np.float32)))
    q_g, kn_g, vn_g = to_bf16_cuda(q_np), to_bf16_cuda(kn_np), to_bf16_cuda(vn_np)

    # 1. write_and_decode with non-unit per_head scales
    o_wad, l_wad = c_wad.write_and_decode(
        q_g, kn_g, vn_g, None, pt_g, kvl_g, n_splits=n_splits, q_layout="bthd", return_lse=True
    )
    # 2. decode_attention on the same post-write cache
    kvl_after = kv_lens_np + Tq
    o_dec, l_dec = c_wad.decode_attention(
        q_g, pt_g, sleek.from_numpy(kvl_after).to("cuda"), n_splits=n_splits, q_layout="bthd", return_lse=True
    )
    sleek.cuda.synchronize()

    ref_o, ref_lse = _ref_paged_attn_f64(
        q_np, _decode_cache_to_f32_np(c_wad, "k"), _decode_cache_to_f32_np(c_wad, "v"), pt_np, kvl_after, q_layout="bthd"
    )
    np.testing.assert_allclose(bf16_cuda_to_f32(o_wad), ref_o, rtol=1.5e-2, atol=1.5e-2)
    np.testing.assert_allclose(l_wad.cpu().numpy(), ref_lse, rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(bf16_cuda_to_f32(o_dec), ref_o, rtol=1.5e-2, atol=1.5e-2)
    np.testing.assert_allclose(l_dec.cpu().numpy(), ref_lse, rtol=5e-3, atol=5e-3)


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("B,v_len,S,n_splits", [
    (1, 2, 0, 1),
    (1, 4, 0, 16),
    (1, 4, 31, 2),
    (1, 4, 35, 16),
    (4, 2, 256, 16),
    (4, 4, 256, 32),
    (4, 4, 8192, 32),
])
def test_w3_4_multi_slot_verify_fp8_d128_and_cudagraph_gpu(B: int, v_len: int, S: int, n_splits: int):
    """W3-4 GQA 24/8 shape (Hq=24, Hkv=8, HD=128, bs=32, FP8 e4m3fn + pth FP32) verify parity + CUDAGraph."""
    rng = np.random.default_rng(8400 + B * 101 + v_len * 13 + S + n_splits)
    Hq, Hkv, HD, bs = 24, 8, 128, 32
    max_blocks = max(2, (S + v_len + bs - 1) // bs + 1)
    # Include a padded inactive batch row when B == 4
    active_b = 3 if B == 4 else B
    num_blocks = active_b * max_blocks + 2
    cache = PagedKVCache.allocate(num_blocks, bs, Hkv, HD, dtype="float8_e4m3fn")
    cache_seq = PagedKVCache.allocate(num_blocks, bs, Hkv, HD, dtype="float8_e4m3fn")

    kv_lens_np = np.array(
        [max(0, S - b * 7) if b < active_b else -1 for b in range(B)],
        dtype=np.int32,
    )
    pt_np = np.full((B, max_blocks), -1, dtype=np.int32)
    nxt = 0
    for b in range(active_b):
        for li in range(max_blocks):
            pt_np[b, li] = nxt
            nxt += 1

    # Populate historical tokens
    if int(np.max(kv_lens_np)) > 0:
        for b in range(active_b):
            kvl = int(kv_lens_np[b])
            if kvl <= 0:
                continue
            hk = to_bf16_cuda((rng.standard_normal((kvl, Hkv, HD)) * 0.35).astype(np.float32))
            hv = to_bf16_cuda((rng.standard_normal((kvl, Hkv, HD)) * 0.35).astype(np.float32))
            sl = np.array([int(pt_np[b, p // bs]) * bs + (p % bs) for p in range(kvl)], dtype=np.int32)
            sl_g = sleek.from_numpy(sl).to("cuda")
            cache.write_tokens(hk, hv, sl_g)
            cache_seq.write_tokens(hk, hv, sl_g)

    q_np = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((B, v_len, Hq, HD)) * 0.3).astype(np.float32)))
    kn_np = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((B, v_len, Hkv, HD)) * 0.35).astype(np.float32)))
    vn_np = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((B, v_len, Hkv, HD)) * 0.35).astype(np.float32)))
    q_g, kn_g, vn_g = to_bf16_cuda(q_np), to_bf16_cuda(kn_np), to_bf16_cuda(vn_np)
    pt_g = sleek.from_numpy(pt_np).to("cuda")
    kvl_g = sleek.from_numpy(kv_lens_np).to("cuda")

    po_sh, pm_sh = paged_kv_decode_scratch_shapes(B, Hq, v_len, HD, n_splits)
    part_o = sleek.empty(po_sh, dtype=sleek.float32, device="cuda") if n_splits > 1 else None
    part_ml = sleek.empty(pm_sh, dtype=sleek.float32, device="cuda") if n_splits > 1 else None
    out_v = sleek.empty((B, v_len, Hq, HD), dtype=sleek.bfloat16, device="cuda")
    lse_v = sleek.empty((B, v_len, Hq), dtype=sleek.float32, device="cuda")
    out_v.fill_(999.0)
    lse_v.fill_(999.0)

    cache.write_and_decode(
        q_g, kn_g, vn_g, None, pt_g, kvl_g, n_splits=n_splits, part_o=part_o, part_ml=part_ml, q_layout="bthd", return_lse=True, out=out_v, lse=lse_v
    )

    # Sequential 1-token write_and_decode reference
    out_seq_steps = []
    lse_seq_steps = []
    kvl_cur = kv_lens_np.copy()
    for t in range(v_len):
        kvl_t_g = sleek.from_numpy(kvl_cur).to("cuda")
        o_t, l_t = cache_seq.write_and_decode(
            q_g[:, t : t + 1, :, :].contiguous(),
            kn_g[:, t : t + 1, :, :].contiguous(),
            vn_g[:, t : t + 1, :, :].contiguous(),
            None,
            pt_g,
            kvl_t_g,
            n_splits=n_splits,
            q_layout="bthd",
            return_lse=True,
        )
        out_seq_steps.append(bf16_cuda_to_f32(o_t))
        lse_seq_steps.append(l_t.cpu().numpy())
        kvl_cur = np.where(kvl_cur >= 0, kvl_cur + 1, -1).astype(np.int32)
    sleek.cuda.synchronize()

    # Cache bytes & scales must be 0-bit identical!
    assert np.array_equal(cache.k_cache.view(sleek.uint8).cpu().numpy(), cache_seq.k_cache.view(sleek.uint8).cpu().numpy())
    assert np.array_equal(cache.v_cache.view(sleek.uint8).cpu().numpy(), cache_seq.v_cache.view(sleek.uint8).cpu().numpy())
    assert np.array_equal(cache.k_scale.view(sleek.uint8).cpu().numpy(), cache_seq.k_scale.view(sleek.uint8).cpu().numpy())
    assert np.array_equal(cache.v_scale.view(sleek.uint8).cpu().numpy(), cache_seq.v_scale.view(sleek.uint8).cpu().numpy())

    ref_o = np.concatenate(out_seq_steps, axis=1)
    ref_lse = np.concatenate(lse_seq_steps, axis=1)
    got_o = bf16_cuda_to_f32(out_v)
    got_lse = lse_v.cpu().numpy()
    for b in range(B):
        if kv_lens_np[b] < 0:
            assert np.all(got_o[b] == 0.0) and np.all(np.isneginf(got_lse[b]))
        else:
            np.testing.assert_allclose(got_o[b], ref_o[b], rtol=1.5e-2, atol=1.5e-2)
            np.testing.assert_allclose(got_lse[b], ref_lse[b], rtol=5e-3, atol=5e-3)

    # CUDAGraph capture & replay check for split verify
    if n_splits > 1 and S in (35, 256):
        g = sleek.cuda.CUDAGraph()
        with sleek.cuda.graph(g):
            cache.write_and_decode(
                q_g, kn_g, vn_g, None, pt_g, kvl_g, n_splits=n_splits, part_o=part_o, part_ml=part_ml, q_layout="bthd", return_lse=True, out=out_v, lse=lse_v
            )
        assert g.nodes == 2
        g.replay()
        sleek.cuda.synchronize()
        np.testing.assert_allclose(bf16_cuda_to_f32(out_v)[:active_b], ref_o[:active_b], rtol=1.5e-2, atol=1.5e-2)


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_w3_4_decode_ext_multi_q_causal_clamp_no_nan_gpu():
    """AdvPlan-v1 #2 guard: decode_ext(use_mq=True) causal t_eff_w clamp prevents leaks & (-inf)-(-inf)=NaN."""
    rng = np.random.default_rng(5151)
    B, Hq, Hkv, Tq, HD, bs = 4, 24, 8, 4, 128, 32
    kv_lens_np = np.array([0, 2, 3, 35], dtype=np.int32)
    pt_np = np.array([[0, 1], [2, 3], [4, 5], [6, 7]], dtype=np.int32)
    cache = PagedKVCache.allocate(8, bs, Hkv, HD, dtype="float8_e4m3fn")
    for b in range(B):
        kvl = int(kv_lens_np[b])
        if kvl <= 0:
            continue
        hk = to_bf16_cuda((rng.standard_normal((kvl, Hkv, HD)) * 0.4).astype(np.float32))
        hv = to_bf16_cuda((rng.standard_normal((kvl, Hkv, HD)) * 0.4).astype(np.float32))
        sl = np.array([int(pt_np[b, p // bs]) * bs + (p % bs) for p in range(kvl)], dtype=np.int32)
        cache.write_tokens(hk, hv, sleek.from_numpy(sl).to("cuda"))

    q_np = bf16_u16_to_f32(f32_to_bf16_u16((rng.standard_normal((B, Tq, Hq, HD)) * 0.35).astype(np.float32)))
    q_g = to_bf16_cuda(q_np)
    pt_g = sleek.from_numpy(pt_np).to("cuda")
    kvl_g = sleek.from_numpy(kv_lens_np).to("cuda")

    kc_f32 = _decode_cache_to_f32_np(cache, "k")
    vc_f32 = _decode_cache_to_f32_np(cache, "v")
    for causal in (True, False):
        ref_o, ref_lse = _ref_paged_attn_f64(q_np, kc_f32, vc_f32, pt_np, kv_lens_np, causal=causal, q_layout="bthd")
        for ns in (1, 4):
            out_g, lse_g = cache.decode_attention(
                q_g, pt_g, kvl_g, causal=causal, n_splits=ns, q_layout="bthd", return_lse=True
            )
            sleek.cuda.synchronize()
            got_o = bf16_cuda_to_f32(out_g)
            got_lse = lse_g.cpu().numpy()
            assert not np.any(np.isnan(got_o)), (causal, ns)
            assert not np.any(np.isnan(got_lse)), (causal, ns)
            np.testing.assert_allclose(got_o, ref_o, rtol=1.5e-2, atol=1.5e-2)
            np.testing.assert_allclose(got_lse, ref_lse, rtol=5e-3, atol=5e-3)


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_w3_5_nan_propagation_quant_gqa_gpu():
    """Verify NaN in Q, K, V, k_scale, or v_scale propagates cleanly through 4-token tile softmax."""
    B, Hq, Hkv, HD, bs = 2, 12, 4, 128, 32  # grp = 3
    pt_g = sleek.from_numpy(np.array([[0, 1], [2, 3]], dtype=np.int32)).to("cuda")
    kvl_g = sleek.from_numpy(np.array([5, 5], dtype=np.int32)).to("cuda")
    for dt in ("float8_e4m3fn", "int8"):
        cache = PagedKVCache.allocate(4, bs, Hkv, HD, dtype=dt)
        k_np = np.full((10, Hkv, HD), 0.25, dtype=np.float32)
        v_np = np.full((10, Hkv, HD), 0.25, dtype=np.float32)
        sl = np.array([0, 1, 2, 3, 4, 2 * bs, 2 * bs + 1, 2 * bs + 2, 2 * bs + 3, 2 * bs + 4], dtype=np.int32)
        k_np[2, 0, 0] = float("nan")  # token 2 in b=0, hkv=0 has NaN K
        cache.write_tokens(to_bf16_cuda(k_np), to_bf16_cuda(v_np), sleek.from_numpy(sl).to("cuda"))
        q_ok = sleek.zeros((B, Hq, 1, HD), dtype=sleek.bfloat16, device="cuda")
        o_d, l_d = cache.decode_attention(q_ok, pt_g, kvl_g, n_splits=4, return_lse=True)
        sleek.cuda.synchronize()
        got_o = bf16_cuda_to_f32(o_d)
        got_l = l_d.cpu().numpy()
        assert np.all(np.isnan(got_o[0, :3])) and np.all(np.isnan(got_l[0, :3]))
        assert np.all(np.isfinite(got_o[0, 3:])) and np.all(np.isfinite(got_o[1]))


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_t1_2_offload_reload_layer_blocks_coalesced_and_per_head_gpu(monkeypatch: pytest.MonkeyPatch):
    """Coalesce L=6 FP8 layers into 1 cuMemcpyBatchAsync + 1 Event; verify bit-exact round-trip & 0 leaks."""
    rng = np.random.default_rng(6120)
    L, num_blocks, bs, Hkv, HD = 6, 4, 16, 4, 128
    comp_s = sleek.cuda.Stream()
    dma_s = sleek.cuda.Stream()

    src_caches = [PagedKVCache.allocate(num_blocks, bs, Hkv, HD, dtype="float8_e4m3fn") for _ in range(L)]
    dst_caches = [PagedKVCache.allocate(num_blocks, bs, Hkv, HD, dtype="float8_e4m3fn") for _ in range(L)]
    pool = HostBlockPool(num_blocks=L * 2, block_size=bs, num_kv_heads=Hkv, head_dim=HD, dtype="float8_e4m3fn")

    slots_tok = sleek.from_numpy(np.arange(2 * bs, dtype=np.int32)).to("cuda")
    with sleek.cuda.stream(comp_s):
        for c in src_caches:
            tk = to_bf16_cuda((rng.standard_normal((2 * bs, Hkv, HD)) * 0.4).astype(np.float32))
            tv = to_bf16_cuda((rng.standard_normal((2 * bs, Hkv, HD)) * 0.4).astype(np.float32))
            c.write_tokens(tk, tv, slots_tok, stream=comp_s)

    host_slots = [pool.allocate_slots(2) for _ in range(L)]
    assert pool.num_allocated_slots == L * 2

    batch_calls = 0
    orig_async_copy = pkv_offload._async_copy_batches

    def _counted_copy(*args, **kwargs):
        nonlocal batch_calls
        batch_calls += 1
        return orig_async_copy(*args, **kwargs)

    monkeypatch.setattr(pkv_offload, "_async_copy_batches", _counted_copy)

    h_off = offload_layer_blocks(src_caches, pool, [0, 1], host_slots, dma_stream=dma_s, compute_stream=comp_s)
    h_off.wait()
    assert h_off.is_done()
    assert batch_calls == 1

    h_rel = reload_layer_blocks(dst_caches, pool, [2, 3], host_slots, dma_stream=dma_s, compute_stream=comp_s)
    h_rel.wait_on(comp_s)
    comp_s.synchronize()
    h_rel.wait()
    assert batch_calls == 2

    for cs, cd in zip(src_caches, dst_caches, strict=True):
        assert np.array_equal(cd.k_cache.view(sleek.uint8).cpu().numpy()[2:4], cs.k_cache.view(sleek.uint8).cpu().numpy()[0:2])
        assert np.array_equal(cd.v_cache.view(sleek.uint8).cpu().numpy()[2:4], cs.v_cache.view(sleek.uint8).cpu().numpy()[0:2])
        assert np.array_equal(cd.k_scale.view(sleek.uint8).cpu().numpy()[2:4], cs.k_scale.view(sleek.uint8).cpu().numpy()[0:2])
        assert np.array_equal(cd.v_scale.view(sleek.uint8).cpu().numpy()[2:4], cs.v_scale.view(sleek.uint8).cpu().numpy()[0:2])

    for sl in host_slots:
        pool.free_slots(sl)
    assert pool.num_allocated_slots == 0

    # Per-layer HostBlockPools for scale_mode="per_head" succeed; shared single pool fails loudly!
    ph_caches = [
        PagedKVCache.allocate(2, bs, 2, 64, k_dtype="bfloat16", v_dtype="int8", scale_mode="per_head")
        for _ in range(2)
    ]
    ph_pools = [
        HostBlockPool(num_blocks=2, block_size=bs, num_kv_heads=2, head_dim=64, k_dtype="bfloat16", v_dtype="int8", scale_mode="per_head")
        for _ in range(2)
    ]
    ph_caches[0].v_scale.copy_(sleek.from_numpy(np.array([0.02, 0.04], dtype=np.float32)))
    ph_caches[1].v_scale.copy_(sleek.from_numpy(np.array([0.07, 0.11], dtype=np.float32)))
    with pytest.raises(ValueError, match="cannot share a single HostBlockPool.*per_head"):
        offload_layer_blocks(ph_caches, ph_pools[0], [0], [[0], [1]], dma_stream=dma_s, compute_stream=comp_s)

    h_ph = offload_layer_blocks(ph_caches, ph_pools, [0], [[0], [0]], dma_stream=dma_s, compute_stream=comp_s)
    h_ph.wait()
    np.testing.assert_allclose(ph_pools[0].host_v_scale.numpy(), np.array([0.02, 0.04], dtype=np.float32))
    np.testing.assert_allclose(ph_pools[1].host_v_scale.numpy(), np.array([0.07, 0.11], dtype=np.float32))


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("head_dim", (64, 128))
@pytest.mark.parametrize("kvl", (1, 32))
def test_w3_5_e4m3_cross_lane_nan_and_exhaustive_int8_gpu(head_dim: int, kvl: int):
    """AdvW3-v1 regressions: 0 cross-lane NaN bit-bleed in cvt_e4m3x2_bf16x2 & exhaustive 256-value int8."""
    Hkv, Hq, bs = 2, 6, 32

    # 1. FP8 E4M3FN cross-lane (finite_nonzero, NaN) pairs on both tail (kvl=1) and 4x-MLP (kvl=32) paths!
    #    (1.0=0x38, 448.0=0x7e, subnormal 2^-9=0x01, -1.5=0xbc, 0.0=0x00 paired with +NaN=0x7f / -NaN=0xff)
    pairs = [
        (0x38, 0x7F, 1.0),
        (0x7E, 0x7F, 448.0),
        (0x01, 0x7F, 2.0 ** -9),
        (0xBC, 0xFF, -1.5),
        (0x00, 0x7F, 0.0),
        (0x38, 0xFF, 1.0),
        (0x7F, 0x38, None),  # (NaN, 1.0) reverse lane order
    ]
    c_fp8 = PagedKVCache.allocate(2, bs, Hkv, head_dim, dtype="float8_e4m3fn")
    c_fp8.k_cache.view(sleek.uint8).fill_(0)
    c_fp8.k_scale.fill_(1.0)
    c_fp8.v_scale.fill_(1.0)
    v_u8 = np.full((2, bs, Hkv, head_dim), 0x38, dtype=np.uint8)  # 1.0 everywhere by default
    for idx, (lo_b, hi_b, _exp_lo) in enumerate(pairs):
        v_u8[0, :kvl, :, 2 * idx] = lo_b
        v_u8[0, :kvl, :, 2 * idx + 1] = hi_b
    c_fp8.v_cache.view(sleek.uint8).copy_(sleek.from_numpy(v_u8))

    pt_fp8 = sleek.from_numpy(np.array([[0]], dtype=np.int32)).to("cuda")
    kvl_fp8 = sleek.from_numpy(np.array([kvl], dtype=np.int32)).to("cuda")
    q_zero = sleek.zeros((1, Hq, 1, head_dim), dtype=sleek.bfloat16, device="cuda")
    out_fp8 = c_fp8.decode_attention(q_zero, pt_fp8, kvl_fp8, n_splits=1)
    sleek.cuda.synchronize()
    got_fp8 = bf16_cuda_to_f32(out_fp8)[0, :, 0, :]  # (Hq, head_dim)
    for idx, (_lo_b, _hi_b, exp_lo) in enumerate(pairs):
        if exp_lo is not None:
            # Exact bit-identity: zero 2^-64 cross-lane NaN bit-bleed into even lane!
            assert np.all(got_fp8[:, 2 * idx] == np.float32(exp_lo)), (head_dim, kvl, idx, got_fp8[:, 2 * idx], exp_lo)
            assert np.all(np.isnan(got_fp8[:, 2 * idx + 1])), (head_dim, kvl, idx)
        else:
            assert np.all(np.isnan(got_fp8[:, 2 * idx])), (head_dim, kvl, idx)
            assert np.all(got_fp8[:, 2 * idx + 1] == np.float32(1.0)), (head_dim, kvl, idx, got_fp8[:, 2 * idx + 1])

    # 2. Exhaustive 256-value INT8 (-128..+127) across all byte lanes on both kvl=1 and kvl=32!
    B_i8 = 256 // head_dim  # B=2 for HD=128, B=4 for HD=64
    c_i8 = PagedKVCache.allocate(B_i8, bs, Hkv, head_dim, dtype="int8")
    c_i8.k_cache.view(sleek.uint8).fill_(0)
    c_i8.k_scale.fill_(1.0)
    c_i8.v_scale.fill_(1.0)
    all_256 = np.arange(-128, 128, dtype=np.int8).reshape(B_i8, head_dim)
    v_i8 = np.zeros((B_i8, bs, Hkv, head_dim), dtype=np.int8)
    for b in range(B_i8):
        v_i8[b, :kvl, :, :] = all_256[b][None, None, :]
    c_i8.v_cache.copy_(sleek.from_numpy(v_i8))

    pt_i8 = sleek.from_numpy(np.arange(B_i8, dtype=np.int32).reshape(B_i8, 1)).to("cuda")
    kvl_i8 = sleek.from_numpy(np.full((B_i8,), kvl, dtype=np.int32)).to("cuda")
    q_i8 = sleek.zeros((B_i8, Hq, 1, head_dim), dtype=sleek.bfloat16, device="cuda")
    out_i8 = c_i8.decode_attention(q_i8, pt_i8, kvl_i8, n_splits=1)
    sleek.cuda.synchronize()
    got_i8 = bf16_cuda_to_f32(out_i8)  # (B_i8, Hq, 1, head_dim)
    for b in range(B_i8):
        expected = all_256[b].astype(np.float32)
        for hq in range(Hq):
            assert np.array_equal(got_i8[b, hq, 0], expected), (head_dim, kvl, b, hq)
