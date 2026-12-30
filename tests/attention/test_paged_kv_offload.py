# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Phase 3 Stream 3A tests: Host-RAM KV offload/reload, BlockAllocator tiering, namespaces & pack/unpack kernels."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import struct
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _helpers import bf16_cuda_to_f32, has_cuda, to_bf16_cuda

import sleek
import sleek._capture as _capture
import sleek._native as _native
import sleek.aot as sleek_aot
import sleek.memory_plan as memory_plan
import sleek.paged_kv as pkv
import sleek.paged_kv._offload as pkv_offload
from sleek._aot import compile_cute_factory_aot
from sleek._errors import CaptureError
from sleek._hosted_launch import _header as _parse_aot_header
from sleek.paged_kv import (
    BlockAllocator,
    HostBlockPool,
    OffloadHandle,
    PagedKVCache,
    list_paged_kv_offload_aot_specs,
    offload_blocks,
    precompile_paged_kv_offload_kernels,
    reload_blocks,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OFFLOAD_CUTE_PATH = REPO_ROOT / "python" / "sleek" / "paged_kv" / "_offload_cute.py"
WARM_SCRIPT = REPO_ROOT / "scripts" / "warm_aot_cache.py"


def _fake_tensor(shape: tuple[int, ...], dt_name: str, ptr: int, *, is_cuda: bool = True):
    dt = getattr(sleek, dt_name)
    numel = 1
    for s in shape:
        numel *= s
    return types.SimpleNamespace(
        shape=shape,
        dtype=dt,
        is_cuda=is_cuda,
        _ro=False,
        device=types.SimpleNamespace(type="cuda" if is_cuda else "cpu", index=0 if is_cuda else None),
        is_contiguous=lambda: True,
        data_ptr=lambda: ptr,
        element_size=lambda: int(dt.itemsize),
        numel=lambda: numel,
        numpy=lambda: np.zeros(shape, dtype=dt.np),
    )


def _fake_stream(handle: int):
    waited: list[Any] = []

    class _FakeStream:
        def __init__(self, h: int) -> None:
            self.cuda_stream = h
            self.waited = waited

        def __int__(self) -> int:
            raise AssertionError("int(stream) must NEVER be called; use sleek.cuda._raw_stream_handle()")

        def wait_event(self, ev: Any) -> None:
            waited.append(ev)

    return _FakeStream(handle), waited


def _fake_cache(
    num_blocks: int = 8,
    block_size: int = 16,
    hkv: int = 2,
    head_dim: int = 64,
    *,
    k_dtype: str = "bfloat16",
    v_dtype: str = "bfloat16",
    scale_mode: str = "per_token_head",
    scale_dtype: str = "float32",
):
    sh = (num_blocks, block_size, hkv, head_dim)
    sc_sh = (num_blocks, block_size, hkv) if scale_mode == "per_token_head" else (hkv,)
    return types.SimpleNamespace(
        num_blocks=num_blocks,
        block_size=block_size,
        num_kv_heads=hkv,
        head_dim=head_dim,
        k_dtype=k_dtype,
        v_dtype=v_dtype,
        scale_mode=scale_mode,
        scale_dtype=scale_dtype,
        target=None,
        k_cache=_fake_tensor(sh, k_dtype, 0x100000),
        v_cache=_fake_tensor(sh, v_dtype, 0x200000),
        k_scale=None if k_dtype == "bfloat16" else _fake_tensor(sc_sh, scale_dtype, 0x300000),
        v_scale=None if v_dtype == "bfloat16" else _fake_tensor(sc_sh, scale_dtype, 0x310000),
    )


def _patch_fake_allocs(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, Any, bool]]:
    allocs: list[tuple[Any, Any, bool]] = []
    next_ptr = [0x1000000]

    def _fake_empty(shape, *, dtype=None, device=None, pin_memory=False, **_kw):
        ptr = next_ptr[0]
        next_ptr[0] += 0x100000
        allocs.append((tuple(shape), device, bool(pin_memory)))
        dt = dtype or sleek.float32
        return _fake_tensor(tuple(shape), dt.name, ptr, is_cuda=(device != "cpu"))

    monkeypatch.setattr(sleek, "empty", _fake_empty)
    return allocs


# ---------------------------------------------------------------------------
# 1. Static / Import Hygiene & Registry Wiring (CPU)
# ---------------------------------------------------------------------------


def test_offload_cute_no_future_annotations_and_clean_imports():
    src = OFFLOAD_CUTE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            assert all(a.name != "annotations" for a in node.names)
        if isinstance(node, (ast.Import, ast.ImportFrom)) and node.col_offset == 0:
            mod = node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
            assert not (mod or "").startswith(("cutlass", "cuda", "torch")), f"forbidden top-level import: {mod}"

    code = (
        "import sys\n"
        "import sleek.paged_kv._offload_cute\n"
        "import sleek.paged_kv._offload\n"
        "for bad in ('cutlass', 'cuda', 'torch'):\n"
        "    assert bad not in sys.modules, f'unexpected import: {bad}'\n"
        "print('ok')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env={"PATH": "/usr/bin:/bin", "SLEEK_DSL_BLOCK": "torch"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def test_registry_and_warm_script_wire_paged_kv_offload():
    entries = {e.name: e for e in sleek_aot.list_registered()}
    assert "paged_kv_offload" in entries
    entry = entries["paged_kv_offload"]
    assert entry.specs_attr == "list_paged_kv_offload_aot_specs"
    assert entry.precompile_attr == "precompile_paged_kv_offload_kernels"
    specs = sleek_aot.list_specs(names=["paged_kv_offload"], target="sm_120a")
    assert len(specs) == 8
    assert all(sp["family"] == "paged_kv_offload" and sp["allow_spill"] is False for sp in specs)

    mod_spec = importlib.util.spec_from_file_location("_test_warm_offload", WARM_SCRIPT)
    assert mod_spec is not None and mod_spec.loader is not None
    warm_mod = importlib.util.module_from_spec(mod_spec)
    sys.modules["_test_warm_offload"] = warm_mod
    mod_spec.loader.exec_module(warm_mod)
    assert "paged_kv_offload" in warm_mod.ALL_SUITES
    assert warm_mod.infer_suites_from_paths(["tests/attention/test_paged_kv_offload.py"]) == (
        "paged_kv",
        "paged_kv_offload",
    )
    assert len(warm_mod.collect_aot_specs(suites=("paged_kv_offload",), targets=("sm_120a", "sm_100f"))) == 16


# ---------------------------------------------------------------------------
# 2. BlockAllocator Tier State Machine, Namespaces & Invalidation (CPU)
# ---------------------------------------------------------------------------


def test_allocator_public_prefix_hashes_and_namespace_isolation():
    alloc = BlockAllocator(num_blocks=8, block_size=16)
    toks = list(range(32))

    # Default namespace=b"" matches legacy v1 SHA-256 seed bit-for-bit
    seed = hashlib.sha256(b"sleek_kv_prefix_v1:16").digest()
    h0 = hashlib.sha256(seed + struct.pack("<16i", *toks[:16])).digest()
    h1 = hashlib.sha256(h0 + struct.pack("<16i", *toks[16:])).digest()
    assert alloc.prefix_hashes(toks) == [h0, h1]
    assert alloc.prefix_hashes(toks, namespace=b"") == [h0, h1]
    assert alloc.first_block_hash(toks) == h0
    assert alloc.first_block_hash(toks[:10]) is None
    assert alloc.prefix_hashes(toks[:10]) == []

    # Distinct namespaces produce disjoint hashes (incl. 60/124/252-byte lengths!)
    ha = alloc.prefix_hashes(toks, namespace=b"tenant_a")
    hb = alloc.prefix_hashes(toks, namespace=b"tenant_b")
    assert ha != [h0, h1]
    assert ha != hb
    for bs in (16, 32, 64):
        a_bs = BlockAllocator(num_blocks=4, block_size=bs)
        toks_bs = list(range(bs))
        ns_len = (bs - 1) * 4  # 60, 124, 252 bytes
        # Construct the exact collision payload against legacy seed + b"\x00ns\x00"
        ns_payload = b"x" * ns_len
        assert a_bs.prefix_hashes(toks_bs, namespace=ns_payload) != a_bs.prefix_hashes(toks_bs, namespace=b"")
        # Also test exact suffix matching the first block minus prefix bytes
        packed_bs = struct.pack(f"<{bs}i", *toks_bs)
        assert a_bs.prefix_hashes(toks_bs, namespace=packed_bs[4:]) != a_bs.prefix_hashes(toks_bs, namespace=b"")
    assert alloc.first_block_hash(toks, namespace=b"tenant_a") == ha[0]
    with pytest.raises(TypeError, match="bytes-like"):
        alloc.prefix_hashes(toks, namespace="tenant_a")  # type: ignore[arg-type]

    blks = alloc.allocate(2)
    assert alloc.cache_prefix_blocks(toks, blks, namespace=b"tenant_a") == 2
    assert alloc.acquire_prefix(toks, namespace=b"tenant_b") == ([], 0)
    assert alloc.acquire_prefix(toks) == ([], 0)
    sh, matched = alloc.acquire_prefix(toks, namespace=b"tenant_a")
    assert sh == blks and matched == 32
    alloc.release(sh)
    alloc.release(blks)


def test_allocator_offload_state_machine_cow_release_and_invalidation():
    alloc = BlockAllocator(num_blocks=4, block_size=16)
    toks = list(range(32))
    b0, b1 = alloc.allocate(2)
    assert alloc.cache_prefix_blocks(toks, [b0, b1]) == 2
    assert alloc.num_free_blocks == 2

    # Atomic validation errors on begin_offload
    with pytest.raises(ValueError, match="duplicate"):
        alloc.begin_offload([b0, b0])
    with pytest.raises(TypeError, match="int"):
        alloc.begin_offload([True])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="free/unallocated"):
        alloc.begin_offload([b0, alloc._free[0]])
    assert alloc.stats()["offloading_blocks"] == 0

    # Active offload: CoW must NOT mutate in-place even at refcount==1; release defers recycling
    alloc.begin_offload([b0], handle="h0")
    assert alloc.stats()["offloading_blocks"] == 1
    with pytest.raises(ValueError, match="already offloading"):
        alloc.begin_offload([b0])
    new_b0, need_copy = alloc.cow_block(b0)
    assert need_copy is True and new_b0 != b0
    assert alloc.refcount(b0) == 0
    assert b0 not in alloc._free and b0 not in alloc._evictable
    # Cannot rehash offloading block to another hash
    alloc.release([new_b0])
    assert alloc.num_free_blocks == 2  # b0 still pinned in _offloading!

    # Complete offload with refcount==0 recycles b0 to _free and publishes host hash
    alloc.complete_offload([b0], [7])
    assert alloc.stats()["offloading_blocks"] == 0
    assert b0 in alloc._free
    assert alloc.num_free_blocks == 3
    assert alloc.stats()["host_cached_prefix_blocks"] == 1

    # Offload evictable block -> cancel_offload restores it to _evictable
    alloc.release([b1])
    assert b1 in alloc._evictable
    assert alloc.num_free_blocks == 4
    alloc.begin_offload([b1], handle="h1")
    assert b1 not in alloc._evictable
    assert alloc.num_free_blocks == 3
    alloc.cancel_offload([b1])
    assert b1 in alloc._evictable
    assert alloc.num_free_blocks == 4

    # Invalidate while in-flight bumps _prefix_epoch so complete_offload never publishes stale hash
    alloc.begin_offload([b1], handle="h2")
    epoch_before = alloc.stats()["prefix_epoch"]
    cleared = alloc.invalidate_prefix_cache()
    assert cleared >= 2  # b1 (GPU) + slot 7 (Host)
    assert alloc.stats()["prefix_epoch"] == epoch_before + 1
    assert alloc.stats()["cached_prefix_blocks"] == 0
    assert alloc.stats()["host_cached_prefix_blocks"] == 0
    alloc.complete_offload([b1], [8])
    assert alloc.stats()["host_cached_prefix_blocks"] == 0
    assert b1 in alloc._free
    assert alloc.num_free_blocks == 4

    # Host slot eviction/purge prevents stale hits on recycled slots
    b2, b3 = alloc.allocate(2)
    alloc.cache_prefix_blocks(toks, [b2, b3])
    alloc.begin_offload([b3], handle="h3")
    alloc.release([b3])
    alloc.complete_offload([b3], [3])
    gpu_blks, host_hits, matched = alloc.acquire_prefix_with_tier(toks)
    assert gpu_blks == [b2]
    assert host_hits == [(1, 3)]
    assert matched == 32
    alloc.release(gpu_blks)
    assert alloc.purge_host_slot(3) is not None
    gpu_blks2, host_hits2, matched2 = alloc.acquire_prefix_with_tier(toks)
    assert gpu_blks2 == [b2] and host_hits2 == [] and matched2 == 16
    assert "offloading=" in alloc.explain() and "host_prefix=" in alloc.explain()
    alloc.release(gpu_blks2)


def test_allocator_offload_refcount_gt_zero_and_cancel_after_invalidate():
    alloc = BlockAllocator(num_blocks=4, block_size=16)
    toks = list(range(16))
    (b0,) = alloc.allocate(1)
    alloc.cache_prefix_blocks(toks, [b0])
    # Active block completed while refcount==1 stays active on GPU AND publishes host hash
    alloc.begin_offload([b0], handle="h_active")
    alloc.complete_offload([b0], [1])
    assert alloc.refcount(b0) == 1
    assert b0 not in alloc._free
    assert alloc.stats()["host_cached_prefix_blocks"] == 1
    # Release & invalidate during cancel_offload sends block to _free (not _evictable)
    alloc.begin_offload([b0], handle="h_cancel")
    alloc.release([b0])
    alloc.invalidate_prefix_cache()
    alloc.cancel_offload([b0])
    assert b0 in alloc._free and b0 not in alloc._evictable


# ---------------------------------------------------------------------------
# 3. HostBlockPool, Async DMA Fallback, Capture Guards & Validation (CPU)
# ---------------------------------------------------------------------------


def test_host_pool_validation_memory_plan_and_slots(monkeypatch: pytest.MonkeyPatch):
    allocs = _patch_fake_allocs(monkeypatch)
    monkeypatch.setattr(memory_plan, "active", lambda: object())
    with pytest.raises(RuntimeError, match="memory_plan"):
        HostBlockPool(num_blocks=4, block_size=16, num_kv_heads=2, head_dim=64)
    monkeypatch.setattr(memory_plan, "active", lambda: None)

    for bad_kw in (
        {"num_blocks": True},
        {"num_blocks": 0},
        {"block_size": 8},
        {"num_kv_heads": False},
        {"num_kv_heads": 0},
        {"head_dim": 32},
        {"bounce_blocks": 0},
        {"bounce_blocks": True},
        {"dtype": "int8", "quantize": "int8"},
    ):
        kw = {
            "num_blocks": 4,
            "block_size": 16,
            "num_kv_heads": 2,
            "head_dim": 64,
            **bad_kw,
        }
        with pytest.raises(ValueError):
            HostBlockPool(**kw)

    pool = HostBlockPool(num_blocks=4, block_size=16, num_kv_heads=2, head_dim=64, quantize="int8", bounce_blocks=2)
    assert pool.num_free_slots == 4
    assert pool.host_k_dtype == "int8" and pool.host_v_dtype == "int8"
    # Pinned allocations were requested for host pools & staging ids
    assert any(dev == "cpu" and pin for _sh, dev, pin in allocs)
    slots = pool.allocate_slots(3)
    assert len(slots) == 3 and pool.num_free_slots == 1
    with pytest.raises(MemoryError, match="out of host slots"):
        pool.allocate_slots(2)
    with pytest.raises(ValueError, match="duplicate"):
        pool.free_slots([slots[0], slots[0]])
    with pytest.raises(ValueError, match="double free"):
        pool.free_slots([slots[0], next(i for i in range(4) if i not in slots)])
    pool.free_slots(slots)
    assert pool.num_free_slots == 4
    assert "HostBlockPool(" in pool.explain()


def test_offload_empty_validation_capture_guards_and_memcpy_paths(monkeypatch: pytest.MonkeyPatch):
    _patch_fake_allocs(monkeypatch)
    cache = _fake_cache(num_blocks=8, block_size=16, hkv=2, head_dim=64)
    pool = HostBlockPool(num_blocks=8, block_size=16, num_kv_heads=2, head_dim=64)
    dma_s, waited = _fake_stream(101)
    comp_s, comp_waited = _fake_stream(202)
    monkeypatch.setattr(pkv_offload, "_as_sleek_stream", lambda s: s)
    monkeypatch.setattr(_native, "is_initialized", lambda: False)
    monkeypatch.setattr(pkv_offload, "_stream_capture_id", lambda _raw: None)
    ev = types.SimpleNamespace(
        record=lambda _s: None,
        wait=lambda _s: None,
        query=lambda: False,
        synchronize=lambda: None,
    )

    # Empty block_ids returns completed handle with zero CUDA calls
    h_empty = offload_blocks(cache, pool, [], [], dma_stream=dma_s, wait_event=ev)
    assert isinstance(h_empty, OffloadHandle) and h_empty.is_done() is True and waited == []

    # Require compute_stream or wait_event
    with pytest.raises(ValueError, match="compute_stream or wait_event"):
        offload_blocks(cache, pool, [0], [0], dma_stream=dma_s)

    # Duplicate destination checks
    with pytest.raises(ValueError, match="duplicate destination host_slot"):
        offload_blocks(cache, pool, [0, 1], [2, 2], dma_stream=dma_s, wait_event=ev)
    with pytest.raises(ValueError, match="duplicate destination GPU block_id"):
        reload_blocks(cache, pool, [2, 2], [0, 1], dma_stream=dma_s, wait_event=ev)

    # Layout mismatch check + wait_on(None) + HostBlockPool capture/device guards
    bad_cache = _fake_cache(num_blocks=8, block_size=32, hkv=2, head_dim=64)
    with pytest.raises(ValueError, match="layout mismatch"):
        offload_blocks(bad_cache, pool, [0], [0], dma_stream=dma_s, wait_event=ev)
    with pytest.raises(ValueError, match="stream must not be None"):
        h_empty.wait_on(None)
    with pytest.raises(ValueError, match="CUDA device"):
        HostBlockPool(num_blocks=4, block_size=16, num_kv_heads=2, head_dim=64, quantize="int8", device="cpu")
    monkeypatch.setattr(_capture, "depth", 1)
    try:
        with pytest.raises(CaptureError):
            HostBlockPool(num_blocks=4, block_size=16, num_kv_heads=2, head_dim=64)
    finally:
        monkeypatch.setattr(_capture, "depth", 0)

    # Mock primary device ordinal for CPU validation tests
    monkeypatch.setattr(pkv_offload, "_check_primary_cuda_device", lambda *a, **kw: None)

    # MEDIUM-1: offload_blocks evicts destination host_slots before DMA
    alloc_m1 = BlockAllocator(num_blocks=8, block_size=16)
    blks_m1 = alloc_m1.allocate(1)
    alloc_m1.cache_prefix_blocks(list(range(16)), blks_m1)
    alloc_m1.begin_offload(blks_m1, handle="prev")
    alloc_m1.release(blks_m1)
    alloc_m1.complete_offload(blks_m1, [5])
    assert alloc_m1.stats()["host_cached_prefix_blocks"] == 1
    blks_m2 = alloc_m1.allocate(1)
    monkeypatch.setattr(sleek.cuda, "graph_capabilities", lambda: {"memcpy_batch": False})
    monkeypatch.setattr(sleek.cuda, "Event", lambda: ev)
    monkeypatch.setattr(_native, "memcpy", lambda *_a, **_kw: None)
    h_m2 = offload_blocks(cache, pool, blks_m2, [5], dma_stream=dma_s, wait_event=ev, allocator=alloc_m1)
    assert alloc_m1.stats()["host_cached_prefix_blocks"] == 0
    h_m2.wait()
    alloc_m1.release(blks_m2)
    alloc_m1.complete_offload(blks_m2, [5])

    # Fallback _native.memcpy path + _capture.keep + _raw_stream_handle (no int(stream)!)
    native_calls: list[tuple[int, int, int, bool, Any]] = []
    kept: list[Any] = []
    monkeypatch.setattr(sleek.cuda, "graph_capabilities", lambda: {"memcpy_batch": False})
    monkeypatch.setattr(sleek.cuda, "_native_stream", lambda s: s)
    monkeypatch.setattr(sleek.cuda, "Event", lambda: ev)
    monkeypatch.setattr(
        _native,
        "memcpy",
        lambda d, s, n, sync=False, stream=None: native_calls.append((d, s, n, sync, stream)),
    )
    monkeypatch.setattr(_capture, "keep", lambda *objs: kept.extend(objs))
    monkeypatch.setattr(_capture, "depth", 1)
    try:
        h = offload_blocks(cache, pool, [1, 3], [2, 5], dma_stream=dma_s, wait_event=ev)
        assert waited == [ev, ev]
        assert len(native_calls) == 4  # 2 blocks * (K, V)
        assert all(sync is False and st == 101 for _d, _s, _n, sync, st in native_calls)
        assert cache.k_cache in kept and pool.host_k_cache in kept
        # Capture-mode handle MUST raise CaptureError on is_done / wait during capture
        with pytest.raises(CaptureError):
            h.is_done()
        with pytest.raises(CaptureError):
            h.wait()
        # wait_on stays capture-safe
        h.wait_on(comp_s)
    finally:
        monkeypatch.setattr(_capture, "depth", 0)
    # Outside capture, captured handle finalizes cleanly without querying capture-only event
    assert h.is_done() is True

    # PyTorch capture guard + _retain_captured_ids when _capture.depth == 0 or keep() returns False
    fake_runner = types.SimpleNamespace(launch_scalar=lambda *_a, **_kw: None)
    pool_q_cpu = HostBlockPool(
        num_blocks=8, block_size=16, num_kv_heads=2, head_dim=64, quantize="int8", bounce_blocks=2
    )
    monkeypatch.setattr(pkv_offload, "_get_offload_runner", lambda *_a, **_kw: fake_runner)
    monkeypatch.setattr(sleek.cuda, "_active_graph", lambda: None)
    monkeypatch.setattr(_capture, "depth", 0)
    fake_torch_uninit = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_initialized=lambda: True,
            is_available=lambda: False,
            is_current_stream_capturing=lambda: (_ for _ in ()).throw(AssertionError("must not be called")),
        )
    )
    h_live = OffloadHandle(
        direction="offload", block_ids=(1,), host_slots=(2,), done_event=ev, dma_stream=dma_s
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_uninit)
    assert h_live.is_done() is False
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_initialized=lambda: True,
            is_available=lambda: True,
            is_current_stream_capturing=lambda: True,
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    with pytest.raises(CaptureError):
        h_live.is_done()
    with pytest.raises(CaptureError):
        h_live.wait()
    # External torch capture (_capture.depth == 0): borrowed ids_host MUST be retained in pool_q_cpu._ids_captured!
    h_ext = offload_blocks(cache, pool_q_cpu, [0, 1], [0, 1], dma_stream=dma_s, wait_event=ev)
    assert len(pool_q_cpu._ids_captured) == 1
    assert h_ext._captured is True
    # Cross-stream external torch capture must fail closed with CaptureError!
    with pytest.raises(CaptureError, match="external"):
        offload_blocks(cache, pool_q_cpu, [0, 1], [0, 1], dma_stream=comp_s, wait_event=ev)
    monkeypatch.delitem(sys.modules, "torch")
    assert h_ext.is_done() is True
    assert h_live.is_done() is False

    # Cross-thread Sleek capture (_capture.keep returns False): ids_host MUST also be retained in _ids_captured!
    pool_q_ct = HostBlockPool(
        num_blocks=8, block_size=16, num_kv_heads=2, head_dim=64, quantize="int8", bounce_blocks=2
    )
    monkeypatch.setattr(_capture, "depth", 1)
    monkeypatch.setattr(_capture, "keep", lambda *_objs: False)
    try:
        offload_blocks(cache, pool_q_ct, [0, 1], [0, 1], dma_stream=dma_s, wait_event=ev)
        assert len(pool_q_ct._ids_captured) == 1
    finally:
        monkeypatch.setattr(_capture, "depth", 0)

    # HIGH-1 + HIGH-2: wait_event-forked external capture (_active_graph() is None) where eff_dma starts
    # non-capturing pre-fork and acquires a real driver capture ID post-fork!
    pool_q_pf = HostBlockPool(
        num_blocks=8, block_size=16, num_kv_heads=2, head_dim=64, quantize="int8", bounce_blocks=2
    )
    pool_q_pf._cap_session_id = ("cuda", 77)
    pool_q_pf._cap_bounce_stream_h = 999  # different stream from prior session
    pool_q_pf._cap_bounce_event = ev
    fork_state = [None]
    monkeypatch.setattr(_native, "is_initialized", lambda: True)
    monkeypatch.setattr(pkv_offload, "_stream_capture_id", lambda _raw: fork_state[0])
    monkeypatch.setattr(
        pkv_offload,
        "_order_dma_after_producer",
        lambda *_a, **_kw: fork_state.__setitem__(0, 88),
    )
    h_pf = offload_blocks(cache, pool_q_pf, [0, 1], [0, 1], dma_stream=dma_s, wait_event=ev)
    assert h_pf._captured is True and pool_q_pf._cap_session_id == ("cuda", 88)
    with pytest.raises(CaptureError):
        h_pf.is_done()
    with pytest.raises(CaptureError):
        h_pf.wait()
    waited_before = len(comp_waited)
    h_pf.wait_on(comp_s)
    assert len(comp_waited) == waited_before + 1  # wait_on stayed live while dma_stream is capturing!
    fork_state[0] = None
    assert h_pf.is_done() is True

    # memcpy_batch path when capability is True
    batch_calls: list[tuple[list[int], list[int], list[int], Any]] = []
    monkeypatch.setattr(sleek.cuda, "graph_capabilities", lambda: {"memcpy_batch": True})
    monkeypatch.setattr(
        sleek.cuda,
        "memcpy_batch",
        lambda d, s, sz, stream=None: batch_calls.append((list(d), list(s), list(sz), stream)),
    )
    reload_blocks(cache, pool, [1, 3], [2, 5], dma_stream=dma_s, wait_event=ev)
    assert len(batch_calls) == 1 and len(batch_calls[0][0]) == 4 and batch_calls[0][3] is dma_s


# ---------------------------------------------------------------------------
# 4. Multi-Target Compile / 0 B Spills / sleek-ptx / Offline Parity
# ---------------------------------------------------------------------------


@pytest.mark.compile
@pytest.mark.parametrize("target", ["sm_120a", "sm_100f"])
def test_offload_kernels_zero_spill_abi_ptx_and_offline(target: str, monkeypatch: pytest.MonkeyPatch):
    from sleek_ptx import check_artifact, lint_text, pdl_lint_text

    arts = precompile_paged_kv_offload_kernels(target=target, pdl=True)
    assert len(arts) == 8
    for art in arts:
        assert type(art.stack_bytes) is int and art.stack_bytes == 0, f"{art.name} ({target}): stack={art.stack_bytes!r}"
        htxt = Path(art.header_path).read_text(encoding="utf-8")
        _entry, _init, _load, _structs, params = _parse_aot_header(htxt)
        got_types = tuple(" ".join(p.strip().split()[:-1]) for p in params)
        assert got_types == pkv_offload._OFFLOAD_EXPECTED_PARAMS, f"{art.name}: {got_types}"
        assert art.ptx_path is not None and Path(art.ptx_path).is_file(), f"missing ptx for {art.name}"
        ptx_text = Path(art.ptx_path).read_text(encoding="utf-8")
        rep = check_artifact(path=art.ptx_path, max_stack=0, strict=True, pdl_expected=True)
        assert rep["ok"], f"sleek-ptx failed for {art.name} ({target}): {rep}"
        bar_issues = [x for x in lint_text(ptx_text) if getattr(x, "severity", "") == "error"]
        assert not bar_issues, f"PTX lint failed for {art.name}: {bar_issues}"
        pdl_issues = [x for x in pdl_lint_text(ptx_text) if getattr(x, "severity", "") == "error"]
        assert not pdl_issues, f"PDL lint failed for {art.name}: {pdl_issues}"

    # Verify pdl=False compiles cleanly with 0 B spill on sm_120a
    if target == "sm_120a":
        art_nopdl = compile_cute_factory_aot(
            "sleek.paged_kv._offload_cute",
            "make_paged_kv_offload_pack_kernel",
            factory_kwargs={"head_dim": 64, "quant_dtype": "int8", "pdl": False},
            target="sm_120a",
            name="sleek_paged_kv_offload_pack_i8_d64_nopdl",
            allow_spill=False,
            mod_file=OFFLOAD_CUTE_PATH,
        )
        assert type(art_nopdl.stack_bytes) is int and art_nopdl.stack_bytes == 0

    # Verify SLEEK_AOT_OFFLINE=1 cache hit
    monkeypatch.setenv("SLEEK_AOT_OFFLINE", "1")
    offline_specs = list_paged_kv_offload_aot_specs(target, pdl=True)
    assert len(offline_specs) == 8
    arts_off = precompile_paged_kv_offload_kernels(target=target, pdl=True)
    assert len(arts_off) == 8 and all(a.cached for a in arts_off)


# ---------------------------------------------------------------------------
# 5. Live RTX 5070 Ti GPU Verification
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_offload_reload_raw_bf16_and_quantized_gpu():
    rng = np.random.default_rng(301)
    comp_s = sleek.cuda.Stream()
    dma_s = sleek.cuda.Stream()

    # Raw BF16 bit-exact round-trip via compute_stream + wait_event + cross-stream wait_on
    c = PagedKVCache.allocate(6, 16, 4, 128, dtype="bfloat16")
    pool = HostBlockPool(num_blocks=6, block_size=16, num_kv_heads=4, head_dim=128, dtype="bfloat16")
    k_np = rng.standard_normal((6, 16, 4, 128)).astype(np.float32)
    v_np = rng.standard_normal((6, 16, 4, 128)).astype(np.float32)
    k_g = to_bf16_cuda(k_np)
    v_g = to_bf16_cuda(v_np)
    with sleek.cuda.stream(comp_s):
        c.k_cache.copy_(k_g)
        c.v_cache.copy_(v_g)
    ev = sleek.cuda.Event()
    ev.record(comp_s)
    h_off = c.offload_blocks(pool, [1, 4, 2], [0, 3, 5], dma_stream=dma_s, wait_event=ev)
    h_off.wait()
    assert h_off.is_done()

    with sleek.cuda.stream(comp_s):
        c_dst = PagedKVCache.allocate(6, 16, 4, 128, dtype="bfloat16")
    h_rel = c_dst.reload_blocks(pool, [5, 0, 2], [0, 3, 5], dma_stream=dma_s, compute_stream=comp_s)
    h_rel.wait_on(comp_s)
    comp_s.synchronize()

    src_k_u16 = c.k_cache.view(sleek.uint16).cpu().numpy()
    src_v_u16 = c.v_cache.view(sleek.uint16).cpu().numpy()
    dst_k_u16 = c_dst.k_cache.view(sleek.uint16).cpu().numpy()
    dst_v_u16 = c_dst.v_cache.view(sleek.uint16).cpu().numpy()
    for s_blk, d_blk in ((1, 5), (4, 0), (2, 2)):
        assert np.array_equal(dst_k_u16[d_blk], src_k_u16[s_blk])
        assert np.array_equal(dst_v_u16[d_blk], src_v_u16[s_blk])

    # Already-quantized GPU cache raw copy (zero re-quantization, bit-exact data & scales!)
    for k_dt, v_dt, sm, sd in (
        ("int8", "int8", "per_token_head", "float32"),
        ("float8_e4m3fn", "float8_e4m3fn", "per_token_head", "float8_e8m0fnu"),
        ("bfloat16", "int8", "per_head", "float32"),
    ):
        pq = HostBlockPool(
            num_blocks=4, block_size=16, num_kv_heads=2, head_dim=64,
            k_dtype=k_dt, v_dtype=v_dt, scale_mode=sm, scale_dtype=sd,
        )
        with sleek.cuda.stream(comp_s):
            cq = PagedKVCache.allocate(4, 16, 2, 64, k_dtype=k_dt, v_dtype=v_dt, scale_mode=sm, scale_dtype=sd)
            toks_k = to_bf16_cuda((rng.standard_normal((32, 2, 64)) * 0.5).astype(np.float32))
            toks_v = to_bf16_cuda((rng.standard_normal((32, 2, 64)) * 0.5).astype(np.float32))
            slots = sleek.from_numpy(np.arange(32, dtype=np.int32)).to("cuda")
            cq.write_tokens(toks_k, toks_v, slots, stream=comp_s)
        h1 = cq.offload_blocks(pq, [0, 1], [3, 2], dma_stream=dma_s, compute_stream=comp_s)
        h1.wait()
        with sleek.cuda.stream(comp_s):
            cq2 = PagedKVCache.allocate(4, 16, 2, 64, k_dtype=k_dt, v_dtype=v_dt, scale_mode=sm, scale_dtype=sd)
        h2 = cq2.reload_blocks(pq, [2, 3], [3, 2], dma_stream=dma_s, compute_stream=comp_s)
        h2.wait()
        assert np.array_equal(
            cq2.k_cache.view(sleek.uint8).cpu().numpy()[2], cq.k_cache.view(sleek.uint8).cpu().numpy()[0]
        )
        assert np.array_equal(
            cq2.v_cache.view(sleek.uint8).cpu().numpy()[3], cq.v_cache.view(sleek.uint8).cpu().numpy()[1]
        )
        if sm == "per_token_head":
            if cq.k_scale is not None:
                assert np.array_equal(
                    cq2.k_scale.view(sleek.uint8).cpu().numpy()[2], cq.k_scale.view(sleek.uint8).cpu().numpy()[0]
                )
            if cq.v_scale is not None:
                assert np.array_equal(
                    cq2.v_scale.view(sleek.uint8).cpu().numpy()[3], cq.v_scale.view(sleek.uint8).cpu().numpy()[1]
                )
        else:
            if cq.v_scale is not None:
                assert np.array_equal(cq2.v_scale.cpu().numpy(), cq.v_scale.cpu().numpy())


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("quantize", ["int8", "float8_e4m3fn"])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_offload_quantized_chunking_cross_stream_and_nan_gpu(quantize: str, head_dim: int):
    rng = np.random.default_rng(701 + head_dim)
    stream_a = sleek.cuda.Stream()
    stream_b = sleek.cuda.Stream()
    comp_s = sleek.cuda.Stream()

    n_blocks, bs, hkv = 6, 16, 4
    c_src = PagedKVCache.allocate(n_blocks, bs, hkv, head_dim, dtype="bfloat16")
    c_dst = PagedKVCache.allocate(n_blocks, bs, hkv, head_dim, dtype="bfloat16")
    # bounce_blocks=2 < len(block_ids)=5 forces multi-chunk sequential DMA on same stream!
    pool = HostBlockPool(
        num_blocks=n_blocks, block_size=bs, num_kv_heads=hkv, head_dim=head_dim,
        dtype="bfloat16", quantize=quantize, bounce_blocks=2,
    )
    assert pool.host_k_cache.element_size() == 1
    assert pool.host_k_cache.element_size() * 2 == c_src.k_cache.element_size()

    k_np = (rng.standard_normal((n_blocks, bs, hkv, head_dim)) * 0.8).astype(np.float32)
    v_np = (rng.standard_normal((n_blocks, bs, hkv, head_dim)) * 0.8).astype(np.float32)
    # Inject NaN, exact zero, and extreme subnormal BF16 values in block 4
    k_np[4, 0, 0, 3] = float("nan")
    k_np[4, 1, 1, :] = 0.0
    k_np[4, 2, 2, :] = 1e-37
    v_np[4, 3, 3, 7] = float("nan")

    with sleek.cuda.stream(comp_s):
        c_src.k_cache.copy_(to_bf16_cuda(k_np))
        c_src.v_cache.copy_(to_bf16_cuda(v_np))

    src_blks = [5, 1, 4, 0, 2]
    h_slots = [4, 2, 5, 1, 0]
    dst_blks = [3, 0, 5, 2, 1]

    # Offload on stream_a, immediately enqueue reload on stream_b (no host wait between!)
    h_off = c_src.offload_blocks(pool, src_blks, h_slots, dma_stream=stream_a, compute_stream=comp_s)
    h_rel = c_dst.reload_blocks(pool, dst_blks, h_slots, dma_stream=stream_b, wait_event=h_off.done_event)
    h_rel.wait()
    h_off.wait()

    got_k = bf16_cuda_to_f32(c_dst.k_cache)
    got_v = bf16_cuda_to_f32(c_dst.v_cache)
    ref_k = bf16_cuda_to_f32(c_src.k_cache)
    ref_v = bf16_cuda_to_f32(c_src.v_cache)

    tol = 0.025 if quantize == "int8" else 0.14
    for s_b, d_b in zip(src_blks, dst_blks, strict=True):
        if s_b != 4:
            np.testing.assert_allclose(got_k[d_b], ref_k[s_b], rtol=tol, atol=tol)
            np.testing.assert_allclose(got_v[d_b], ref_v[s_b], rtol=tol, atol=tol)
        else:
            # NaN propagates cleanly (even for INT8 via per-token-head FP32 NaN scale!)
            assert np.all(np.isnan(got_k[d_b, 0, 0]))
            assert np.all(np.isnan(got_v[d_b, 3, 3]))
            # Zero row stays exact finite zero; extreme subnormal row stays finite without +inf overflow!
            assert np.all(got_k[d_b, 1, 1] == 0.0)
            assert np.all(np.isfinite(got_k[d_b, 2, 2]))
            # Finite rows in same block stay accurate
            np.testing.assert_allclose(got_k[d_b, 5], ref_k[s_b, 5], rtol=tol, atol=tol)


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_end_to_end_allocator_tier_offload_reload_gpu():
    alloc = BlockAllocator(num_blocks=4, block_size=16)
    cache = PagedKVCache.allocate(4, 16, 2, 64, dtype="bfloat16")
    pool = HostBlockPool(num_blocks=4, block_size=16, num_kv_heads=2, head_dim=64, quantize="int8")
    comp_s = sleek.cuda.Stream()
    dma_s = sleek.cuda.Stream()

    toks = list(range(32))
    b0, b1 = alloc.allocate(2)
    alloc.cache_prefix_blocks(toks, [b0, b1])
    k_ref = to_bf16_cuda((np.random.default_rng(9).standard_normal((32, 2, 64)) * 0.4).astype(np.float32))
    v_ref = to_bf16_cuda((np.random.default_rng(10).standard_normal((32, 2, 64)) * 0.4).astype(np.float32))
    slot_ids = sleek.from_numpy(np.array([b0 * 16 + i for i in range(16)] + [b1 * 16 + i for i in range(16)], dtype=np.int32)).to("cuda")
    cache.write_tokens(k_ref, v_ref, slot_ids, stream=comp_s)

    h_slots = pool.allocate_slots(1)
    h_off = cache.offload_blocks(pool, [b1], h_slots, dma_stream=dma_s, compute_stream=comp_s, allocator=alloc)
    alloc.release([b1])
    h_off.wait()
    alloc.complete_offload([b1], h_slots)

    gpu_blks, host_hits, matched = alloc.acquire_prefix_with_tier(toks)
    assert gpu_blks == [b0] and host_hits == [(1, h_slots[0])] and matched == 32
    (b_reload,) = alloc.allocate(1)
    h_rel = cache.reload_blocks(pool, [b_reload], [host_hits[0][1]], dma_stream=dma_s, compute_stream=comp_s)
    h_rel.wait()
    got_k = bf16_cuda_to_f32(cache.k_cache)[b_reload]
    ref_k_b1 = bf16_cuda_to_f32(k_ref)[16:]
    np.testing.assert_allclose(got_k, ref_k_b1, rtol=0.02, atol=0.02)
    alloc.release(gpu_blks + [b_reload])
    assert pkv.HostBlockPool is HostBlockPool


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_offload_drop_handle_after_wait_on_and_cudagraph_capture_gpu():
    rng = np.random.default_rng(1307)
    cap_s = sleek.cuda.Stream()
    other_s = sleek.cuda.Stream()

    # 1. CRITICAL-1 regression: drop OffloadHandle immediately after .wait_on(other_s) under quantize="int8"
    c_src = PagedKVCache.allocate(6, 16, 4, 64, dtype="bfloat16")
    c_dst = PagedKVCache.allocate(6, 16, 4, 64, dtype="bfloat16")
    pool_q = HostBlockPool(num_blocks=6, block_size=16, num_kv_heads=4, head_dim=64, quantize="int8", bounce_blocks=2)
    src_k = (rng.standard_normal((6, 16, 4, 64)) * 0.5).astype(np.float32)
    src_v = (rng.standard_normal((6, 16, 4, 64)) * 0.5).astype(np.float32)
    with sleek.cuda.stream(cap_s):
        c_src.k_cache.copy_(to_bf16_cuda(src_k))
        c_src.v_cache.copy_(to_bf16_cuda(src_v))
    # Immediately drop both OffloadHandles after wait_on without calling .wait()!
    blks5 = [4, 2, 0, 5, 1]
    slots5 = [0, 1, 2, 3, 4]
    c_src.offload_blocks(pool_q, blks5, slots5, dma_stream=cap_s, compute_stream=cap_s).wait_on(other_s)
    assert len(pool_q._ids_in_flight) == 1
    c_dst.reload_blocks(pool_q, blks5, slots5, dma_stream=other_s, compute_stream=cap_s).wait_on(cap_s)
    cap_s.synchronize()
    other_s.synchronize()
    # Reclaim happens cleanly on next borrow without UAF or permanent pool drain
    pool_q._reclaim_ids_host()
    assert len(pool_q._ids_in_flight) == 0
    assert len(pool_q._ids_host_free) >= 3
    np.testing.assert_allclose(bf16_cuda_to_f32(c_dst.k_cache)[blks5], bf16_cuda_to_f32(c_src.k_cache)[blks5], rtol=0.025, atol=0.025)

    # 2. CRITICAL-2 regression: live CUDAGraph capture for quantize=None
    c_raw_src = PagedKVCache.allocate(4, 16, 2, 64, dtype="bfloat16")
    c_raw_dst = PagedKVCache.allocate(4, 16, 2, 64, dtype="bfloat16")
    pool_raw = HostBlockPool(num_blocks=4, block_size=16, num_kv_heads=2, head_dim=64, dtype="bfloat16")
    raw_k = to_bf16_cuda(rng.standard_normal((4, 16, 2, 64)).astype(np.float32))
    c_raw_src.k_cache.copy_(raw_k)
    sleek.cuda.synchronize()
    g_raw = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g_raw, stream=cap_s):
        c_raw_src.offload_blocks(pool_raw, [0, 2], [1, 3], dma_stream=cap_s, compute_stream=cap_s)
        c_raw_dst.reload_blocks(pool_raw, [3, 1], [1, 3], dma_stream=cap_s, compute_stream=cap_s)
    g_raw.replay(stream=cap_s)
    cap_s.synchronize()
    rk_u16 = c_raw_src.k_cache.view(sleek.uint16).cpu().numpy()
    rd_u16 = c_raw_dst.k_cache.view(sleek.uint16).cpu().numpy()
    assert np.array_equal(rd_u16[3], rk_u16[0])
    assert np.array_equal(rd_u16[1], rk_u16[2])

    # 3. CRITICAL-2 regression: live CUDAGraph capture for quantize="int8" (multi-chunk len=5 > 2*bounce_blocks=4)
    # First confirm an un-waited cross-stream prior _bounce_event fails closed with CaptureError!
    h_inflight = c_src.offload_blocks(pool_q, blks5, slots5, dma_stream=other_s, compute_stream=cap_s)
    assert pool_q._bounce_stream is other_s and pool_q._bounce_event is not None
    g_bad = sleek.cuda.CUDAGraph()
    with pytest.raises(CaptureError, match="cross-stream"), sleek.cuda.graph(g_bad, stream=cap_s):
        c_src.offload_blocks(pool_q, blks5, slots5, dma_stream=cap_s, compute_stream=cap_s)
    # HIGH-3 regression: waiting on h_inflight clears _bounce_event so capturing on cap_s != other_s succeeds!
    h_inflight.wait()
    assert pool_q._bounce_event is None and pool_q._bounce_stream is None

    # Warm & align on other_s, wait(), then capture multi-chunk offload+reload on cap_s != other_s (6 staging buffers!)
    h_w = c_src.offload_blocks(pool_q, blks5, slots5, dma_stream=other_s, compute_stream=cap_s)
    c_cap_dst = PagedKVCache.allocate(6, 16, 4, 64, dtype="bfloat16")
    h_wr = c_cap_dst.reload_blocks(pool_q, [1, 3, 4, 0, 2], slots5, dma_stream=other_s, compute_stream=cap_s)
    h_w.wait()
    h_wr.wait()
    assert pool_q._bounce_event is None
    pool_q._reclaim_ids_host()
    while len(pool_q._ids_host_free) < 6:
        pool_q._ids_host_free.append(
            sleek.empty((pool_q.bounce_blocks,), dtype=sleek.int32, device="cpu", pin_memory=True)
        )
    free_before_cap = len(pool_q._ids_host_free)
    assert free_before_cap >= 6
    g_q = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g_q, stream=cap_s):
        h_cap = c_src.offload_blocks(pool_q, blks5, slots5, dma_stream=cap_s, compute_stream=cap_s)
        c_cap_dst.reload_blocks(pool_q, [1, 3, 4, 0, 2], slots5, dma_stream=cap_s, compute_stream=cap_s)
    # Captured ids_host buffers MUST NOT return to _ids_host_free on h_cap.wait()!
    h_cap.wait()
    assert len(pool_q._ids_host_free) == free_before_cap - 6
    assert len(pool_q._ids_in_flight) == 0

    # Run a completely different eager offload (different block_ids!) before g_q.replay()
    c_other = PagedKVCache.allocate(6, 16, 4, 64, dtype="bfloat16")
    c_other.k_cache.zero_()
    c_other.v_cache.zero_()
    h_eager = c_other.offload_blocks(pool_q, [0, 1, 2, 3, 4], [0, 1, 2, 3, 4], dma_stream=cap_s, compute_stream=cap_s)
    h_eager.wait()

    # Replay captured graph: must still copy exact originally-captured blks5 -> [1, 3, 4, 0, 2]!
    c_cap_dst.k_cache.zero_()
    c_cap_dst.v_cache.zero_()
    g_q.replay(stream=cap_s)
    cap_s.synchronize()
    got_q = bf16_cuda_to_f32(c_cap_dst.k_cache)
    ref_q = bf16_cuda_to_f32(c_src.k_cache)
    for s_b, d_b in zip(blks5, [1, 3, 4, 0, 2], strict=True):
        np.testing.assert_allclose(got_q[d_b], ref_q[s_b], rtol=0.025, atol=0.025)

    # 4. Fork/join multi-stream capture (dma_s != cap_s) + wait_event chaining + CaptureError inside capture
    dma_s = sleek.cuda.Stream()
    pool_fj = HostBlockPool(num_blocks=6, block_size=16, num_kv_heads=4, head_dim=64, quantize="int8", bounce_blocks=2)
    h_w1 = c_src.offload_blocks(pool_fj, blks5, slots5, dma_stream=dma_s, compute_stream=cap_s)
    h_w1.wait()
    while len(pool_fj._ids_host_free) < 6:
        pool_fj._ids_host_free.append(
            sleek.empty((pool_fj.bounce_blocks,), dtype=sleek.int32, device="cpu", pin_memory=True)
        )
    c_fj_dst = PagedKVCache.allocate(6, 16, 4, 64, dtype="bfloat16")
    c_fj_dst.k_cache.zero_()
    c_fj_dst.v_cache.zero_()
    g_fj = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g_fj, stream=cap_s):
        h_off_fj = c_src.offload_blocks(pool_fj, blks5, slots5, dma_stream=dma_s, compute_stream=cap_s)
        with pytest.raises(CaptureError):
            h_off_fj.is_done()
        with pytest.raises(CaptureError):
            h_off_fj.wait()
        h_rel_fj = c_fj_dst.reload_blocks(
            pool_fj, [2, 0, 4, 3, 1], slots5, dma_stream=dma_s, wait_event=h_off_fj.done_event
        )
        h_rel_fj.wait_on(cap_s)
    h_off_fj.wait()
    h_rel_fj.wait()
    g_fj.replay(stream=cap_s)
    cap_s.synchronize()
    got_fj = bf16_cuda_to_f32(c_fj_dst.k_cache)
    for s_b, d_b in zip(blks5, [2, 0, 4, 3, 1], strict=True):
        np.testing.assert_allclose(got_fj[d_b], ref_q[s_b], rtol=0.025, atol=0.025)

    # 5. Two-stream concurrent quantized capture sharing ONE fresh HostBlockPool(quantize="int8")
    # Zero private-field reset hacks! h_ws.wait() / h_wr2.wait() clear _bounce_event automatically.
    s1 = sleek.cuda.Stream()
    s2 = sleek.cuda.Stream()
    pool_2s = HostBlockPool(num_blocks=6, block_size=16, num_kv_heads=4, head_dim=64, quantize="int8", bounce_blocks=2)
    c_src2 = PagedKVCache.allocate(6, 16, 4, 64, dtype="bfloat16")
    c_src2.k_cache.copy_(to_bf16_cuda((rng.standard_normal((6, 16, 4, 64)) * 0.5).astype(np.float32)))
    c_src2.v_cache.copy_(to_bf16_cuda((rng.standard_normal((6, 16, 4, 64)) * 0.5).astype(np.float32)))
    c_2s_dst1 = PagedKVCache.allocate(6, 16, 4, 64, dtype="bfloat16")
    c_2s_dst2 = PagedKVCache.allocate(6, 16, 4, 64, dtype="bfloat16")
    h_ws = c_src.offload_blocks(pool_2s, [0, 1], [0, 1], dma_stream=s1, compute_stream=cap_s)
    h_ws.wait()
    h_wr2 = c_2s_dst1.reload_blocks(pool_2s, [0, 1], [0, 1], dma_stream=s1, compute_stream=cap_s)
    h_wr2.wait()
    assert pool_2s._bounce_event is None and pool_2s._bounce_stream is None
    while len(pool_2s._ids_host_free) < 8:
        pool_2s._ids_host_free.append(
            sleek.empty((pool_2s.bounce_blocks,), dtype=sleek.int32, device="cpu", pin_memory=True)
        )
    sleek.cuda.synchronize()
    g_2s = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g_2s, stream=cap_s):
        ha1 = c_src.offload_blocks(pool_2s, [0, 1], [0, 1], dma_stream=s1, compute_stream=cap_s)
        hb1 = c_src2.offload_blocks(pool_2s, [2, 3], [2, 3], dma_stream=s2, compute_stream=cap_s)
        ha2 = c_2s_dst1.reload_blocks(pool_2s, [4, 5], [0, 1], dma_stream=s1, wait_event=ha1.done_event)
        hb2 = c_2s_dst2.reload_blocks(pool_2s, [4, 5], [2, 3], dma_stream=s2, wait_event=hb1.done_event)
        ha2.wait_on(cap_s)
        hb2.wait_on(cap_s)
    c_2s_dst1.k_cache.zero_()
    c_2s_dst2.k_cache.zero_()
    g_2s.replay(stream=cap_s)
    cap_s.synchronize()
    ref_q2 = bf16_cuda_to_f32(c_src2.k_cache)
    np.testing.assert_allclose(bf16_cuda_to_f32(c_2s_dst1.k_cache)[[4, 5]], ref_q[[0, 1]], rtol=0.025, atol=0.025)
    np.testing.assert_allclose(bf16_cuda_to_f32(c_2s_dst2.k_cache)[[4, 5]], ref_q2[[2, 3]], rtol=0.025, atol=0.025)

    # 6. HIGH-1+2 regression: sequential captures on s1 then s2 (NO intervening eager transfer)
    # AND CUDAGraph.reset() re-capture on s2 != s1 (zero CUDA_ERROR_STREAM_CAPTURE_ISOLATION!)
    g_seq = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g_seq, stream=s1):
        c_src.offload_blocks(pool_2s, [0, 1], [0, 1], dma_stream=s1, compute_stream=s1)
    g_seq2 = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g_seq2, stream=s2):
        c_src2.offload_blocks(pool_2s, [2, 3], [2, 3], dma_stream=s2, compute_stream=s2)
    g_seq.reset()
    with sleek.cuda.graph(g_seq, stream=s2):
        c_2s_dst1.reload_blocks(pool_2s, [0, 1], [0, 1], dma_stream=s2, compute_stream=s2)
    c_2s_dst1.k_cache.zero_()
    g_seq.replay(stream=s2)
    s2.synchronize()
    np.testing.assert_allclose(bf16_cuda_to_f32(c_2s_dst1.k_cache)[[0, 1]], ref_q[[0, 1]], rtol=0.025, atol=0.025)
    # Verify _native.stream_capture_id returns None on idle stream & legacy stream 0 (no CUDA 906 error!),
    # and returns int during active capture.
    assert sleek._native.stream_capture_id(0) is None
    assert sleek._native.stream_capture_id(s1.cuda_stream) is None
    g_cid = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g_cid, stream=s1):
        cid = sleek._native.stream_capture_id(s1.cuda_stream)
        assert isinstance(cid, int) and cid >= 0
        assert sleek._native.stream_capture_id(0) is None
