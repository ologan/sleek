# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Physical KV-block pool allocator with content-hashed prefix sharing, CoW, and LRU eviction."""
from __future__ import annotations

import hashlib
import struct
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

_BLOCK_SHIFT = {16: 4, 32: 5, 64: 6}


def _require_block_int(val: Any, name: str, *, allow_zero: bool = True) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an int, got {type(val).__name__}")
    iv = int(val)
    lo = 0 if allow_zero else 1
    if iv < lo:
        raise ValueError(f"{name} must be >= {lo}, got {iv}")
    return iv


def _validate_namespace(namespace: bytes) -> bytes:
    if not isinstance(namespace, (bytes, bytearray, memoryview)):
        raise TypeError(f"namespace must be bytes-like, got {type(namespace).__name__}")
    return bytes(namespace)


class BlockAllocator:
    """Physical KV-block pool with content-hashed, reference-counted prefix-block caching, CoW sharing, and offload tiering.

    Full blocks of ``block_size`` tokens are chained via SHA-256 over the full token prefix (optionally
    isolated by ``namespace: bytes``) so two requests share a physical block iff their entire preceding
    token histories and namespaces are identical. Released cached blocks remain in an LRU evictable pool
    until physical capacity is needed, allowing subsequent requests with matching system prompts to hit
    the cache with zero KV copies. In-flight GPU->Host offloads are tracked in ``_offloading`` so they
    cannot be recycled or mutated in-place until ``complete_offload()`` or ``cancel_offload()``.
    """

    def __init__(self, num_blocks: int, block_size: int) -> None:
        if isinstance(num_blocks, bool) or not isinstance(num_blocks, int) or num_blocks < 1:
            raise ValueError(f"BlockAllocator: num_blocks must be >= 1, got {num_blocks!r}")
        if isinstance(block_size, bool) or block_size not in _BLOCK_SHIFT:
            raise ValueError(f"BlockAllocator: block_size must be in (16, 32, 64), got {block_size!r}")
        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self._free: list[int] = list(range(self.num_blocks - 1, -1, -1))
        self._refcounts: list[int] = [0] * self.num_blocks
        self._hash_to_block: dict[bytes, int] = {}
        self._block_to_hash: dict[int, bytes] = {}
        self._evictable: OrderedDict[int, bytes] = OrderedDict()
        self._pin_counts: dict[int, int] = {}
        self._pinned_evictable: dict[int, bytes] = {}
        self._offloading: dict[int, Any] = {}
        self._offloading_meta: dict[int, tuple[bytes | None, int]] = {}
        self._host_hash_to_slot: dict[bytes, int] = {}
        self._host_slot_to_hash: dict[int, bytes] = {}
        self._prefix_epoch: int = 0
        self._seed = hashlib.sha256(f"sleek_kv_prefix_v1:{self.block_size}".encode("ascii")).digest()
        # Counters
        self._prefix_block_hits = 0
        self._host_prefix_block_hits = 0
        self._prefix_block_lookups = 0
        self._prefix_token_hits = 0
        self._total_allocations = 0
        self._total_evictions = 0

    def _seed_for_namespace(self, namespace: bytes = b"") -> bytes:
        ns = _validate_namespace(namespace)
        if not ns:
            return self._seed
        return hashlib.sha256(
            b"sleek_kv_prefix_ns_v1\x00" + struct.pack("<IQ", self.block_size, len(ns)) + ns
        ).digest()

    def prefix_hashes(self, token_ids: Sequence[int], *, namespace: bytes = b"") -> list[bytes]:
        """Return chained SHA-256 hashes for every full block of ``token_ids`` under ``namespace``."""
        seed = self._seed_for_namespace(namespace)
        n_full = len(token_ids) // self.block_size
        if n_full == 0:
            return []
        out: list[bytes] = []
        h = seed
        bs = self.block_size
        for bi in range(n_full):
            chunk = token_ids[bi * bs : (bi + 1) * bs]
            packed = struct.pack(f"<{bs}i", *(int(t) for t in chunk))
            h = hashlib.sha256(h + packed).digest()
            out.append(h)
        return out

    def _prefix_hashes(self, token_ids: Sequence[int], *, namespace: bytes = b"") -> list[bytes]:
        return self.prefix_hashes(token_ids, namespace=namespace)

    def first_block_hash(self, token_ids: Sequence[int], *, namespace: bytes = b"") -> bytes | None:
        """Content hash of the first full block of ``token_ids`` (or ``None`` if shorter than ``block_size``)."""
        seed = self._seed_for_namespace(namespace)
        if len(token_ids) < self.block_size:
            return None
        bs = self.block_size
        packed = struct.pack(f"<{bs}i", *(int(t) for t in token_ids[:bs]))
        return hashlib.sha256(seed + packed).digest()

    @property
    def num_free_blocks(self) -> int:
        return len(self._free) + len(self._evictable)

    def can_allocate(self, n: int) -> bool:
        return int(n) <= self.num_free_blocks

    def refcount(self, block_id: int) -> int:
        return self._refcounts[int(block_id)]

    def is_shared(self, block_id: int) -> bool:
        return self._refcounts[int(block_id)] > 1

    def is_pinned(self, block_id: int) -> bool:
        blk = _require_block_int(block_id, "BlockAllocator.is_pinned: block_id")
        if blk >= self.num_blocks:
            raise ValueError(
                f"BlockAllocator.is_pinned: invalid block_id {blk} (num_blocks={self.num_blocks})"
            )
        return blk in self._pin_counts

    def pin_count(self, block_id: int) -> int:
        blk = _require_block_int(block_id, "BlockAllocator.pin_count: block_id")
        if blk >= self.num_blocks:
            raise ValueError(
                f"BlockAllocator.pin_count: invalid block_id {blk} (num_blocks={self.num_blocks})"
            )
        return self._pin_counts.get(blk, 0)

    @property
    def pinned_blocks(self) -> int:
        return len(self._pin_counts)

    def pin_blocks(self, blocks: Sequence[int]) -> int:
        """Increment refcounted pins on ``blocks`` atomically so they resist eviction and in-place CoW.

        Every block ID must be active (``refcount > 0``), cached in the prefix pool, or hashed while
        offloading. Zero-ref cached blocks move from ``_evictable`` into ``_pinned_evictable`` so
        ``num_free_blocks`` excludes pinned capacity while ``allocate()`` stays O(1). Validates all
        IDs before mutating state. Returns the number of pin increments applied (``len(blocks)``).
        """
        validated: list[int] = []
        for raw_b in blocks:
            blk = _require_block_int(raw_b, "BlockAllocator.pin_blocks: block_id")
            if blk >= self.num_blocks:
                raise ValueError(
                    f"BlockAllocator.pin_blocks: invalid block_id {blk} (num_blocks={self.num_blocks})"
                )
            if (
                self._refcounts[blk] <= 0
                and blk not in self._evictable
                and blk not in self._pinned_evictable
                and not (blk in self._offloading and blk in self._block_to_hash)
            ):
                raise ValueError(
                    f"BlockAllocator.pin_blocks: block_id {blk} is free/unallocated and not prefix-cached"
                )
            validated.append(blk)
        for blk in validated:
            self._pin_counts[blk] = self._pin_counts.get(blk, 0) + 1
            h = self._evictable.pop(blk, None)
            if h is not None:
                self._pinned_evictable[blk] = h
        return len(validated)

    def unpin_blocks(self, blocks: Sequence[int]) -> int:
        """Decrement refcounted pins on ``blocks`` atomically.

        Validates all IDs and total decrements (including duplicates in ``blocks``) before mutating
        state, raising ``ValueError`` on out-of-range IDs or underflow. Zero-ref blocks whose pin
        count reaches ``0`` move back from ``_pinned_evictable`` to the MRU end of ``_evictable``.
        Returns the number of distinct blocks whose pin count reached ``0``.
        """
        decrements: dict[int, int] = {}
        for raw_b in blocks:
            blk = _require_block_int(raw_b, "BlockAllocator.unpin_blocks: block_id")
            if blk >= self.num_blocks:
                raise ValueError(
                    f"BlockAllocator.unpin_blocks: invalid block_id {blk} (num_blocks={self.num_blocks})"
                )
            decrements[blk] = decrements.get(blk, 0) + 1
        for blk, dec in decrements.items():
            cur = self._pin_counts.get(blk, 0)
            if cur < dec:
                raise ValueError(
                    f"BlockAllocator.unpin_blocks: pin count underflow on block_id {blk} "
                    f"(pinned={cur}, requested={dec})"
                )
        newly_unpinned = 0
        for blk, dec in decrements.items():
            rem = self._pin_counts[blk] - dec
            if rem == 0:
                del self._pin_counts[blk]
                h = self._pinned_evictable.pop(blk, None)
                if h is not None:
                    self._evictable[blk] = h  # MRU end
                newly_unpinned += 1
            else:
                self._pin_counts[blk] = rem
        return newly_unpinned

    def pin_prefix(self, token_ids: Sequence[int], *, namespace: bytes = b"") -> list[int]:
        """Pin the longest GPU-cached contiguous prefix of full blocks for ``token_ids`` and return their IDs."""
        hashes = self.prefix_hashes(token_ids, namespace=namespace)
        if not hashes:
            return []
        matched: list[int] = []
        for h in hashes:
            blk = self._hash_to_block.get(h)
            if blk is None:
                break
            matched.append(blk)
        if matched:
            self.pin_blocks(matched)
        return matched

    def unpin_all(self) -> int:
        """Clear all pins, returning zero-ref pinned blocks to the MRU end of ``_evictable``.

        Returns the number of distinct blocks unpinned.
        """
        count = len(self._pin_counts)
        self._pin_counts.clear()
        for blk, h in self._pinned_evictable.items():
            self._evictable[blk] = h  # MRU end
        self._pinned_evictable.clear()
        return count

    def reclaimable_blocks(self, block_ids: Sequence[int]) -> list[int]:
        """Return unique ``block_ids`` in input order with refcount == 1, not offloading, and not pinned."""
        out: list[int] = []
        seen: set[int] = set()
        for raw_b in block_ids:
            blk = _require_block_int(raw_b, "BlockAllocator.reclaimable_blocks: block_id")
            if blk >= self.num_blocks:
                raise ValueError(
                    f"BlockAllocator.reclaimable_blocks: invalid block_id {blk} (num_blocks={self.num_blocks})"
                )
            if blk in seen:
                continue
            seen.add(blk)
            if self._refcounts[blk] == 1 and blk not in self._offloading and blk not in self._pin_counts:
                out.append(blk)
        return out

    def allocate(self, n: int) -> list[int]:
        """Allocate ``n`` private physical blocks (``refcount = 1``), evicting LRU cached prefixes if needed."""
        cnt = int(n)
        if cnt < 0:
            raise ValueError(f"BlockAllocator.allocate: n must be >= 0, got {cnt}")
        if cnt == 0:
            return []
        if cnt > self.num_free_blocks:
            raise MemoryError(
                f"BlockAllocator out of KV blocks: requested {cnt}, available {self.num_free_blocks} "
                f"(free={len(self._free)}, evictable={len(self._evictable)}, total={self.num_blocks})"
            )
        blocks: list[int] = []
        while len(blocks) < cnt and self._free:
            blk = self._free.pop()
            self._refcounts[blk] = 1
            blocks.append(blk)
        while len(blocks) < cnt and self._evictable:
            blk, h = self._evictable.popitem(last=False)
            self._hash_to_block.pop(h, None)
            self._block_to_hash.pop(blk, None)
            self._refcounts[blk] = 1
            self._total_evictions += 1
            blocks.append(blk)
        self._total_allocations += cnt
        return blocks

    def acquire_prefix(self, token_ids: Sequence[int], *, namespace: bytes = b"") -> tuple[list[int], int]:
        """Match the longest GPU-cached contiguous prefix of full blocks, incrementing their refcounts.

        Returns ``(shared_blocks, matched_tokens)``.
        """
        hashes = self.prefix_hashes(token_ids, namespace=namespace)
        if not hashes:
            return [], 0
        self._prefix_block_lookups += len(hashes)
        matched: list[int] = []
        for h in hashes:
            blk = self._hash_to_block.get(h)
            if blk is None:
                break
            if blk in self._evictable:
                del self._evictable[blk]
            elif blk in self._pinned_evictable:
                del self._pinned_evictable[blk]
            self._refcounts[blk] += 1
            matched.append(blk)
        if matched:
            self._prefix_block_hits += len(matched)
            self._prefix_token_hits += len(matched) * self.block_size
        return matched, len(matched) * self.block_size

    def acquire_prefix_with_tier(
        self, token_ids: Sequence[int], *, namespace: bytes = b""
    ) -> tuple[list[int], list[tuple[int, int]], int]:
        """Match the longest contiguous prefix across GPU (``_hash_to_block``) and Host (``_host_hash_to_slot``) tiers.

        Phase 1 walks contiguous GPU blocks from index 0, pinning each matched GPU block (refcount += 1,
        removing from ``_evictable``). Phase 2 continues walking contiguous Host-tier matches immediately
        following the GPU prefix. Returns ``(gpu_blocks, host_hits, matched_tokens)`` where each element
        of ``host_hits`` is ``(logical_block_idx, host_slot)``.
        """
        hashes = self.prefix_hashes(token_ids, namespace=namespace)
        if not hashes:
            return [], [], 0
        self._prefix_block_lookups += len(hashes)
        gpu_blocks: list[int] = []
        host_hits: list[tuple[int, int]] = []
        idx = 0
        while idx < len(hashes):
            blk = self._hash_to_block.get(hashes[idx])
            if blk is None:
                break
            if blk in self._evictable:
                del self._evictable[blk]
            elif blk in self._pinned_evictable:
                del self._pinned_evictable[blk]
            self._refcounts[blk] += 1
            gpu_blocks.append(blk)
            idx += 1
        while idx < len(hashes):
            slot = self._host_hash_to_slot.get(hashes[idx])
            if slot is None:
                break
            host_hits.append((idx, slot))
            idx += 1
        if gpu_blocks:
            self._prefix_block_hits += len(gpu_blocks)
        if host_hits:
            self._host_prefix_block_hits += len(host_hits)
        total_blocks = len(gpu_blocks) + len(host_hits)
        matched_tokens = total_blocks * self.block_size
        if matched_tokens:
            self._prefix_token_hits += matched_tokens
        return gpu_blocks, host_hits, matched_tokens

    def invalidate_prefix_cache(self) -> int:
        """Invalidate all GPU (active, evictable, offloading) and Host prefix hashes and bump ``_prefix_epoch``.

        Zero-ref evictable blocks are returned to the free pool. In-flight offloads stay in ``_offloading``
        until ``complete_offload()`` / ``cancel_offload()``, and the bumped epoch prevents stale pre-invalidation
        hashes from being published into the Host tier upon completion. Returns total invalidated hash entries.
        """
        self._prefix_epoch += 1
        cleared_gpu = len(self._hash_to_block)
        cleared_host = len(self._host_hash_to_slot)
        self._hash_to_block.clear()
        self._block_to_hash.clear()
        self._pin_counts.clear()
        while self._evictable:
            blk, _h = self._evictable.popitem(last=False)
            if blk not in self._offloading and self._refcounts[blk] == 0:
                self._free.append(blk)
        for blk in self._pinned_evictable:
            if blk not in self._offloading and self._refcounts[blk] == 0:
                self._free.append(blk)
        self._pinned_evictable.clear()
        self._host_hash_to_slot.clear()
        self._host_slot_to_hash.clear()
        return cleared_gpu + cleared_host

    def evict_host_slot(self, slot: int) -> bytes | None:
        """Remove any cached prefix-hash mapping pointing to Host ``slot`` (prevents stale hits on reuse)."""
        s = _require_block_int(slot, "BlockAllocator.evict_host_slot: slot")
        h = self._host_slot_to_hash.pop(s, None)
        if h is not None and self._host_hash_to_slot.get(h) == s:
            self._host_hash_to_slot.pop(h, None)
        return h

    def purge_host_slot(self, slot: int) -> bytes | None:
        """Alias for ``evict_host_slot(slot)``."""
        return self.evict_host_slot(slot)

    def begin_offload(self, block_ids: Sequence[int], handle: Any = None) -> None:
        """Mark ``block_ids`` as in-flight GPU->Host offloads (excluded from free/evictable/in-place CoW)."""
        validated: list[int] = []
        seen: set[int] = set()
        for raw_b in block_ids:
            blk = _require_block_int(raw_b, "BlockAllocator.begin_offload: block_id")
            if blk >= self.num_blocks:
                raise ValueError(
                    f"BlockAllocator.begin_offload: invalid block_id {blk} (num_blocks={self.num_blocks})"
                )
            if blk in seen:
                raise ValueError(f"BlockAllocator.begin_offload: duplicate block_id {blk}")
            if blk in self._offloading:
                raise ValueError(
                    f"BlockAllocator.begin_offload: block_id {blk} is already offloading "
                    "(for multi-layer PagedKVCache pools sharing one BlockAllocator, use "
                    "offload_layer_blocks(...) or pass allocator=None per layer and manage allocator lifecycle once)"
                )
            if self._refcounts[blk] <= 0 and blk not in self._evictable and blk not in self._pinned_evictable:
                raise ValueError(f"BlockAllocator.begin_offload: block_id {blk} is free/unallocated")
            seen.add(blk)
            validated.append(blk)
        epoch = self._prefix_epoch
        for blk in validated:
            self._evictable.pop(blk, None)
            self._pinned_evictable.pop(blk, None)
            self._offloading[blk] = handle
            self._offloading_meta[blk] = (self._block_to_hash.get(blk), epoch)

    def complete_offload(self, block_ids: Sequence[int], host_slots: Sequence[int]) -> None:
        """Finalize in-flight offloads, publish non-stale prefix hashes to Host tier, and recycle zero-ref blocks."""
        if len(block_ids) != len(host_slots):
            raise ValueError(
                f"BlockAllocator.complete_offload: len(block_ids) ({len(block_ids)}) != len(host_slots) ({len(host_slots)})"
            )
        pairs: list[tuple[int, int]] = []
        seen_blks: set[int] = set()
        seen_slots: set[int] = set()
        for raw_b, raw_s in zip(block_ids, host_slots, strict=True):
            blk = _require_block_int(raw_b, "BlockAllocator.complete_offload: block_id")
            slot = _require_block_int(raw_s, "BlockAllocator.complete_offload: host_slot")
            if blk >= self.num_blocks:
                raise ValueError(
                    f"BlockAllocator.complete_offload: invalid block_id {blk} (num_blocks={self.num_blocks})"
                )
            if blk in seen_blks:
                raise ValueError(f"BlockAllocator.complete_offload: duplicate block_id {blk}")
            if slot in seen_slots:
                raise ValueError(f"BlockAllocator.complete_offload: duplicate host_slot {slot}")
            if blk not in self._offloading:
                raise ValueError(f"BlockAllocator.complete_offload: block_id {blk} is not offloading")
            seen_blks.add(blk)
            seen_slots.add(slot)
            pairs.append((blk, slot))

        for blk, slot in pairs:
            self._offloading.pop(blk, None)
            saved_hash, saved_epoch = self._offloading_meta.pop(blk, (None, -1))
            self.evict_host_slot(slot)
            if saved_hash is not None and saved_epoch == self._prefix_epoch:
                old_slot = self._host_hash_to_slot.get(saved_hash)
                if old_slot is not None and old_slot != slot:
                    self._host_slot_to_hash.pop(old_slot, None)
                self._host_hash_to_slot[saved_hash] = slot
                self._host_slot_to_hash[slot] = saved_hash
            if self._refcounts[blk] == 0:
                if blk in self._pin_counts:
                    h = self._block_to_hash.get(blk)
                    if h is not None:
                        self._pinned_evictable[blk] = h
                    else:
                        self._pin_counts.pop(blk, None)
                        self._free.append(blk)
                else:
                    old_h = self._block_to_hash.pop(blk, None)
                    if old_h is not None and self._hash_to_block.get(old_h) == blk:
                        self._hash_to_block.pop(old_h, None)
                    self._free.append(blk)

    def cancel_offload(self, block_ids: Sequence[int]) -> None:
        """Abort in-flight offloads and restore zero-ref blocks to ``_evictable`` (if still hashed) or ``_free``."""
        validated: list[int] = []
        seen: set[int] = set()
        for raw_b in block_ids:
            blk = _require_block_int(raw_b, "BlockAllocator.cancel_offload: block_id")
            if blk >= self.num_blocks:
                raise ValueError(
                    f"BlockAllocator.cancel_offload: invalid block_id {blk} (num_blocks={self.num_blocks})"
                )
            if blk in seen:
                raise ValueError(f"BlockAllocator.cancel_offload: duplicate block_id {blk}")
            if blk not in self._offloading:
                raise ValueError(f"BlockAllocator.cancel_offload: block_id {blk} is not offloading")
            seen.add(blk)
            validated.append(blk)

        for blk in validated:
            self._offloading.pop(blk, None)
            self._offloading_meta.pop(blk, None)
            if self._refcounts[blk] == 0:
                h = self._block_to_hash.get(blk)
                if h is not None:
                    if blk in self._pin_counts:
                        self._pinned_evictable[blk] = h
                    else:
                        self._evictable[blk] = h
                else:
                    self._pin_counts.pop(blk, None)
                    self._free.append(blk)

    def cache_prefix_blocks(
        self, token_ids: Sequence[int], blocks: Sequence[int], *, namespace: bytes = b""
    ) -> int:
        """Register full blocks of ``token_ids`` in the content-hashed prefix cache for future reuse."""
        hashes = self.prefix_hashes(token_ids, namespace=namespace)
        n_reg = min(len(hashes), len(blocks))
        newly = 0
        for i in range(n_reg):
            h = hashes[i]
            blk = _require_block_int(blocks[i], "BlockAllocator.cache_prefix_blocks: block_id")
            if blk >= self.num_blocks or self._refcounts[blk] <= 0:
                raise ValueError(f"BlockAllocator.cache_prefix_blocks: block {blk} is not actively allocated")
            existing = self._hash_to_block.get(h)
            if existing is not None:
                continue
            old_h = self._block_to_hash.get(blk)
            if old_h is not None and old_h != h:
                if self._refcounts[blk] > 1:
                    raise ValueError(
                        f"BlockAllocator.cache_prefix_blocks: cannot rehash shared block {blk} "
                        f"(refcount={self._refcounts[blk]})"
                    )
                if blk in self._offloading:
                    raise ValueError(
                        f"BlockAllocator.cache_prefix_blocks: cannot rehash offloading block {blk}"
                    )
                if blk in self._pin_counts:
                    raise ValueError(
                        f"BlockAllocator.cache_prefix_blocks: cannot rehash pinned block {blk} "
                        f"(pin_count={self._pin_counts[blk]})"
                    )
                self._hash_to_block.pop(old_h, None)
            self._hash_to_block[h] = blk
            self._block_to_hash[blk] = h
            newly += 1
        return newly

    def cow_block(self, block_id: int) -> tuple[int, bool]:
        """Copy-on-write guard before mutating a block.

        Returns ``(block_id, False)`` if already uniquely owned, unshared, and not offloading; otherwise
        allocates a fresh block, decrements the old refcount, and returns ``(new_block_id, True)`` so the
        caller copies KV.
        """
        blk = _require_block_int(block_id, "BlockAllocator.cow_block: block_id")
        if blk >= self.num_blocks or self._refcounts[blk] <= 0:
            raise ValueError(f"BlockAllocator.cow_block: block {blk} is not active")
        if blk not in self._offloading and blk not in self._pin_counts:
            if self._refcounts[blk] == 1 and blk not in self._block_to_hash:
                return blk, False
            if self._refcounts[blk] == 1 and blk in self._block_to_hash:
                # Sole owner of a cached prefix block: unhash before mutating in-place
                h = self._block_to_hash.pop(blk)
                self._hash_to_block.pop(h, None)
                return blk, False
        new_blk = self.allocate(1)[0]
        self.release([blk])
        return new_blk, True

    def release(self, blocks: Sequence[int]) -> None:
        """Decrement refcounts for ``blocks``; zero-ref offloading blocks defer recycling until offload settles."""
        for raw_b in blocks:
            blk = _require_block_int(raw_b, "BlockAllocator.release: block_id")
            if blk >= self.num_blocks:
                raise ValueError(f"BlockAllocator.release: invalid block_id {blk} (num_blocks={self.num_blocks})")
            if self._refcounts[blk] <= 0:
                raise ValueError(f"BlockAllocator.release: double free on block_id {blk}")
            self._refcounts[blk] -= 1
            if self._refcounts[blk] == 0:
                if blk in self._offloading:
                    continue
                h = self._block_to_hash.get(blk)
                if h is not None:
                    if blk in self._pin_counts:
                        self._pinned_evictable[blk] = h
                    else:
                        self._evictable[blk] = h
                else:
                    self._pin_counts.pop(blk, None)
                    self._free.append(blk)

    def free(self, blocks: Sequence[int]) -> None:
        """Alias for ``release(blocks)`` (decrements refcount and recycles unreferenced blocks)."""
        self.release(blocks)

    def stats(self) -> dict[str, Any]:
        active = sum(1 for r in self._refcounts if r > 0)
        shared = sum(1 for r in self._refcounts if r > 1)
        total_hits = self._prefix_block_hits + self._host_prefix_block_hits
        hit_ratio = float(total_hits) / float(self._prefix_block_lookups) if self._prefix_block_lookups > 0 else 0.0
        return {
            "num_blocks": self.num_blocks,
            "block_size": self.block_size,
            "free_blocks": len(self._free),
            "evictable_blocks": len(self._evictable),
            "pinned_blocks": len(self._pin_counts),
            "pinned_evictable_blocks": len(self._pinned_evictable),
            "offloading_blocks": len(self._offloading),
            "available_blocks": self.num_free_blocks,
            "active_blocks": active,
            "shared_blocks": shared,
            "cached_prefix_blocks": len(self._hash_to_block),
            "host_cached_prefix_blocks": len(self._host_hash_to_slot),
            "prefix_epoch": self._prefix_epoch,
            "prefix_block_hits": self._prefix_block_hits,
            "host_prefix_block_hits": self._host_prefix_block_hits,
            "prefix_block_lookups": self._prefix_block_lookups,
            "prefix_token_hits": self._prefix_token_hits,
            "prefix_hit_ratio": hit_ratio,
            "total_allocations": self._total_allocations,
            "total_evictions": self._total_evictions,
        }

    def explain(self) -> str:
        st = self.stats()
        return (
            f"BlockAllocator(blocks={st['num_blocks']}, block_size={st['block_size']}, "
            f"active={st['active_blocks']}, shared={st['shared_blocks']}, "
            f"free={st['free_blocks']}, evictable={st['evictable_blocks']}, "
            f"pinned={st['pinned_blocks']}, "
            f"offloading={st['offloading_blocks']}, "
            f"cached_prefix={st['cached_prefix_blocks']}, "
            f"host_prefix={st['host_cached_prefix_blocks']}, "
            f"prefix_hit_ratio={st['prefix_hit_ratio']:.1%} [{st['prefix_token_hits']} tok hits])"
        )

    def __repr__(self) -> str:
        return self.explain()
