# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU unit tests for refcounted prefix-cache block pinning on ``BlockAllocator``."""
from __future__ import annotations

import pytest

from sleek.paged_kv import BlockAllocator


def _assert_invariants(alloc: BlockAllocator) -> None:
    """Assert pool disjointness and zero-leak accounting across every allocator structure."""
    free_s = set(alloc._free)
    evict_s = set(alloc._evictable)
    pinned_ev_s = set(alloc._pinned_evictable)
    off_s = set(alloc._offloading)

    assert len(free_s) == len(alloc._free)
    assert free_s.isdisjoint(evict_s)
    assert free_s.isdisjoint(pinned_ev_s)
    assert evict_s.isdisjoint(pinned_ev_s)
    assert free_s.isdisjoint(off_s)
    assert evict_s.isdisjoint(off_s)
    assert pinned_ev_s.isdisjoint(off_s)

    active_s = {b for b, r in enumerate(alloc._refcounts) if r > 0}
    assert active_s.isdisjoint(free_s)
    assert active_s.isdisjoint(evict_s)
    assert active_s.isdisjoint(pinned_ev_s)

    assert active_s | free_s | evict_s | pinned_ev_s | off_s == set(range(alloc.num_blocks))

    for blk, cnt in alloc._pin_counts.items():
        assert cnt >= 1
        assert blk not in free_s
        assert blk not in evict_s
    for blk, h in alloc._pinned_evictable.items():
        assert alloc._refcounts[blk] == 0
        assert alloc._pin_counts.get(blk, 0) >= 1
        assert alloc._block_to_hash.get(blk) == h
        assert alloc._hash_to_block.get(h) == blk
    for blk, h in alloc._evictable.items():
        assert alloc._refcounts[blk] == 0
        assert blk not in alloc._pin_counts
        assert alloc._block_to_hash.get(blk) == h
        assert alloc._hash_to_block.get(h) == blk
    for blk in free_s:
        assert alloc._refcounts[blk] == 0
        assert blk not in alloc._block_to_hash
        assert blk not in alloc._pin_counts

    assert alloc.num_free_blocks == len(alloc._free) + len(alloc._evictable)
    assert alloc.pinned_blocks == len(alloc._pin_counts)
    st = alloc.stats()
    assert st["pinned_blocks"] == len(alloc._pin_counts)
    assert st["pinned_evictable_blocks"] == len(alloc._pinned_evictable)


def test_pin_unpin_refcounting_and_mru_return() -> None:
    alloc = BlockAllocator(num_blocks=4, block_size=16)
    b0, b1, b2 = alloc.allocate(3)
    t0 = list(range(16))
    t1 = list(range(100, 116))
    t2 = list(range(200, 216))
    alloc.cache_prefix_blocks(t0, [b0])
    alloc.cache_prefix_blocks(t1, [b1])
    alloc.cache_prefix_blocks(t2, [b2])
    alloc.release([b0, b1, b2])  # evictable order LRU->MRU: [b0, b1, b2]
    assert list(alloc._evictable) == [b0, b1, b2]
    assert alloc.num_free_blocks == 4

    # Double-pin b0 while zero-ref -> moves to _pinned_evictable, excluded from num_free_blocks.
    assert alloc.pin_blocks([b0]) == 1
    assert alloc.pin_blocks([b0]) == 1
    assert alloc.is_pinned(b0) is True
    assert alloc.pin_count(b0) == 2
    assert alloc.pinned_blocks == 1
    assert alloc.stats()["pinned_evictable_blocks"] == 1
    assert alloc.num_free_blocks == 3
    assert list(alloc._evictable) == [b1, b2]
    assert "pinned=1" in alloc.explain()
    _assert_invariants(alloc)

    # First unpin decrements 2 -> 1; still pinned and excluded from _evictable.
    assert alloc.unpin_blocks([b0]) == 0
    assert alloc.is_pinned(b0) is True
    assert alloc.pin_count(b0) == 1
    assert alloc.num_free_blocks == 3
    _assert_invariants(alloc)

    # Second unpin drops 1 -> 0; returns b0 to MRU end of _evictable ([b1, b2, b0]).
    assert alloc.unpin_blocks([b0]) == 1
    assert alloc.is_pinned(b0) is False
    assert alloc.pin_count(b0) == 0
    assert alloc.pinned_blocks == 0
    assert alloc.stats()["pinned_evictable_blocks"] == 0
    assert alloc.num_free_blocks == 4
    assert list(alloc._evictable) == [b1, b2, b0]
    _assert_invariants(alloc)


def test_pin_and_unpin_atomic_validation() -> None:
    alloc = BlockAllocator(num_blocks=4, block_size=16)
    b0, b1 = alloc.allocate(2)
    free_blk = alloc._free[-1]
    alloc.cache_prefix_blocks(list(range(16)), [b0])
    alloc.release([b0])

    # Mixing valid cached block with invalid/free-unhashed block must fail without mutating state.
    for bad_list in (
        [b0, free_blk],
        [b0, 4],
        [b0, -1],
    ):
        with pytest.raises(ValueError):
            alloc.pin_blocks(bad_list)
        assert alloc.pinned_blocks == 0
        assert alloc.num_free_blocks == 3
        assert b0 in alloc._evictable

    with pytest.raises(TypeError):
        alloc.pin_blocks([True])  # type: ignore[list-item]

    assert alloc.pin_blocks([b0, b1]) == 2
    assert alloc.pin_count(b0) == 1 and alloc.pin_count(b1) == 1

    # Duplicate ID in unpin_blocks exceeding pin count must raise atomically with zero mutation.
    with pytest.raises(ValueError, match="underflow"):
        alloc.unpin_blocks([b1, b0, b0])
    assert alloc.pin_count(b0) == 1 and alloc.pin_count(b1) == 1

    with pytest.raises(ValueError, match="underflow"):
        alloc.unpin_blocks([b0, free_blk])
    assert alloc.pin_count(b0) == 1 and alloc.pin_count(b1) == 1

    with pytest.raises(ValueError):
        alloc.is_pinned(4)
    with pytest.raises(ValueError):
        alloc.pin_count(4)
    _assert_invariants(alloc)


def test_evictable_bypass_and_memory_error() -> None:
    alloc = BlockAllocator(num_blocks=2, block_size=16)
    b0, b1 = alloc.allocate(2)
    alloc.cache_prefix_blocks(list(range(32)), [b0, b1])
    alloc.release([b0, b1])
    alloc.pin_blocks([b0, b1])
    assert alloc.num_free_blocks == 0
    assert alloc.can_allocate(1) is False
    with pytest.raises(MemoryError):
        alloc.allocate(1)
    assert alloc.unpin_blocks([b0]) == 1
    assert alloc.num_free_blocks == 1
    got = alloc.allocate(1)
    assert got == [b0]
    assert alloc.is_pinned(b1) is True
    _assert_invariants(alloc)


def test_pin_prefix_namespace_and_unpin_all() -> None:
    alloc = BlockAllocator(num_blocks=6, block_size=16)
    toks = list(range(48))
    b0, b1 = alloc.allocate(2)
    alloc.cache_prefix_blocks(toks[:32], [b0, b1], namespace=b"sysA")
    alloc.release([b0, b1])

    assert alloc.pin_prefix(toks[:10], namespace=b"sysA") == []
    assert alloc.pin_prefix(toks, namespace=b"sysB") == []
    assert alloc.pin_prefix(toks, namespace=b"sysA") == [b0, b1]
    assert alloc.pin_count(b0) == 1 and alloc.pin_count(b1) == 1

    # Second pin_prefix bumps refcount to 2.
    assert alloc.pin_prefix(toks[:16], namespace=b"sysA") == [b0]
    assert alloc.pin_count(b0) == 2 and alloc.pin_count(b1) == 1
    assert alloc.unpin_all() == 2
    assert alloc.unpin_all() == 0
    assert alloc.pinned_blocks == 0
    assert list(alloc._evictable) == [b0, b1]
    _assert_invariants(alloc)


def test_reclaimable_blocks_cow_and_rehash_protection() -> None:
    alloc = BlockAllocator(num_blocks=4, block_size=16)
    toks = list(range(16))
    b0, b1 = alloc.allocate(2)
    alloc.cache_prefix_blocks(toks, [b0])
    alloc.pin_blocks([b0])

    assert alloc.reclaimable_blocks([b0, b1]) == [b1]

    # Rehashing a pinned block must fail loudly.
    with pytest.raises(ValueError, match="pinned"):
        alloc.cache_prefix_blocks(list(range(100, 116)), [b0])

    # cow_block on uniquely owned pinned block MUST allocate a new block and preserve b0 in _pinned_evictable.
    new_blk, copied = alloc.cow_block(b0)
    assert copied is True
    assert new_blk != b0
    assert alloc.refcount(b0) == 0
    assert b0 in alloc._pinned_evictable
    assert b0 not in alloc._evictable
    assert alloc.is_pinned(b0) is True
    assert alloc.acquire_prefix(toks) == ([b0], 16)
    assert alloc.refcount(b0) == 1
    assert b0 not in alloc._pinned_evictable
    alloc.release([b0])
    assert b0 in alloc._pinned_evictable
    _assert_invariants(alloc)


def test_acquire_prefix_with_tier_rehit_on_pinned_block() -> None:
    alloc = BlockAllocator(num_blocks=4, block_size=16)
    toks = list(range(32))
    b0 = alloc.allocate(1)[0]
    alloc.cache_prefix_blocks(toks[:16], [b0])
    alloc.release([b0])
    alloc.pin_blocks([b0])
    assert b0 in alloc._pinned_evictable

    gpu_blks, host_hits, matched = alloc.acquire_prefix_with_tier(toks)
    assert gpu_blks == [b0] and host_hits == [] and matched == 16
    assert b0 not in alloc._pinned_evictable
    assert alloc.refcount(b0) == 1
    assert alloc.pin_count(b0) == 1

    alloc.release([b0])
    assert alloc.refcount(b0) == 0
    assert b0 in alloc._pinned_evictable
    assert alloc.pin_count(b0) == 1
    _assert_invariants(alloc)


def test_offload_interactions_and_invalidate_prefix_cache() -> None:
    alloc = BlockAllocator(num_blocks=4, block_size=16)
    toks0 = list(range(16))
    toks1 = list(range(16, 32))
    b0, b1, b2 = alloc.allocate(3)
    alloc.cache_prefix_blocks(toks0, [b0])
    alloc.cache_prefix_blocks(toks1, [b1])
    alloc.release([b0, b1])
    alloc.pin_blocks([b0, b1, b2])  # b2 is active & unhashed

    # Offload pinned zero-ref b0 and complete: must stay hashed in _pinned_evictable (never freed).
    alloc.begin_offload([b0], handle="h0")
    assert b0 not in alloc._pinned_evictable
    _assert_invariants(alloc)
    alloc.complete_offload([b0], [7])
    assert b0 in alloc._pinned_evictable
    assert alloc.is_pinned(b0) is True
    assert alloc._host_slot_to_hash[7] == alloc.prefix_hashes(toks0)[0]
    _assert_invariants(alloc)

    # Offload pinned zero-ref b1 and cancel: must return to _pinned_evictable.
    alloc.begin_offload([b1], handle="h1")
    assert b1 not in alloc._pinned_evictable
    alloc.cancel_offload([b1])
    assert b1 in alloc._pinned_evictable
    assert alloc.is_pinned(b1) is True
    _assert_invariants(alloc)

    # Release active unhashed pinned block b2: drops pin cleanly and appends to _free (zero leak).
    alloc.release([b2])
    assert b2 in alloc._free
    assert alloc.is_pinned(b2) is False
    _assert_invariants(alloc)

    # Invalidate while b0 offload is in-flight: clears pins and drains b1 to _free;
    # completing b0 afterward frees b0 cleanly with zero leak.
    alloc.begin_offload([b0], handle="h2")
    cleared = alloc.invalidate_prefix_cache()
    assert cleared >= 3  # b0, b1 on GPU + b0 on host
    assert alloc.pinned_blocks == 0
    assert alloc.stats()["pinned_evictable_blocks"] == 0
    assert b1 in alloc._free
    alloc.complete_offload([b0], [8])
    assert b0 in alloc._free
    assert 8 not in alloc._host_slot_to_hash
    assert alloc.num_free_blocks == 4
    _assert_invariants(alloc)


def test_offload_unhashed_pinned_active_block_drops_pin_on_settle() -> None:
    alloc = BlockAllocator(num_blocks=2, block_size=16)
    b0, b1 = alloc.allocate(2)
    alloc.pin_blocks([b0, b1])

    alloc.begin_offload([b0], handle="u0")
    alloc.release([b0])
    alloc.complete_offload([b0], [0])
    assert b0 in alloc._free and not alloc.is_pinned(b0)

    alloc.begin_offload([b1], handle="u1")
    alloc.release([b1])
    alloc.cancel_offload([b1])
    assert b1 in alloc._free and not alloc.is_pinned(b1)
    assert alloc.num_free_blocks == 2
    _assert_invariants(alloc)
