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


class BlockAllocator:
    """Physical KV-block pool with content-hashed, reference-counted prefix-block caching & CoW sharing.

    Full blocks of ``block_size`` tokens are chained via SHA-256 over the full token prefix so two
    requests share a physical block iff their entire preceding token histories are identical.
    Released cached blocks remain in an LRU evictable pool until physical capacity is needed,
    allowing subsequent requests with matching system prompts to hit the cache with zero KV copies.
    """

    def __init__(self, num_blocks: int, block_size: int) -> None:
        if num_blocks < 1:
            raise ValueError(f"BlockAllocator: num_blocks must be >= 1, got {num_blocks}")
        if block_size not in _BLOCK_SHIFT:
            raise ValueError(f"BlockAllocator: block_size must be in (16, 32, 64), got {block_size}")
        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self._free: list[int] = list(range(self.num_blocks - 1, -1, -1))
        self._refcounts: list[int] = [0] * self.num_blocks
        self._hash_to_block: dict[bytes, int] = {}
        self._block_to_hash: dict[int, bytes] = {}
        self._evictable: OrderedDict[int, bytes] = OrderedDict()
        self._seed = hashlib.sha256(f"sleek_kv_prefix_v1:{self.block_size}".encode("ascii")).digest()
        # Counters
        self._prefix_block_hits = 0
        self._prefix_block_lookups = 0
        self._prefix_token_hits = 0
        self._total_allocations = 0
        self._total_evictions = 0

    def _prefix_hashes(self, token_ids: Sequence[int]) -> list[bytes]:
        n_full = len(token_ids) // self.block_size
        if n_full == 0:
            return []
        out: list[bytes] = []
        h = self._seed
        bs = self.block_size
        for bi in range(n_full):
            chunk = token_ids[bi * bs : (bi + 1) * bs]
            packed = struct.pack(f"<{bs}i", *(int(t) for t in chunk))
            h = hashlib.sha256(h + packed).digest()
            out.append(h)
        return out

    def first_block_hash(self, token_ids: Sequence[int]) -> bytes | None:
        """Content hash of the first full block of ``token_ids`` (or ``None`` if shorter than ``block_size``)."""
        if len(token_ids) < self.block_size:
            return None
        bs = self.block_size
        packed = struct.pack(f"<{bs}i", *(int(t) for t in token_ids[:bs]))
        return hashlib.sha256(self._seed + packed).digest()

    @property
    def num_free_blocks(self) -> int:
        return len(self._free) + len(self._evictable)

    def can_allocate(self, n: int) -> bool:
        return int(n) <= self.num_free_blocks

    def refcount(self, block_id: int) -> int:
        return self._refcounts[int(block_id)]

    def is_shared(self, block_id: int) -> bool:
        return self._refcounts[int(block_id)] > 1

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

    def acquire_prefix(self, token_ids: Sequence[int]) -> tuple[list[int], int]:
        """Match the longest cached contiguous prefix of full blocks, incrementing their refcounts.

        Returns ``(shared_blocks, matched_tokens)``.
        """
        hashes = self._prefix_hashes(token_ids)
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
            self._refcounts[blk] += 1
            matched.append(blk)
        if matched:
            self._prefix_block_hits += len(matched)
            self._prefix_token_hits += len(matched) * self.block_size
        return matched, len(matched) * self.block_size

    def cache_prefix_blocks(self, token_ids: Sequence[int], blocks: Sequence[int]) -> int:
        """Register full blocks of ``token_ids`` in the content-hashed prefix cache for future reuse."""
        hashes = self._prefix_hashes(token_ids)
        n_reg = min(len(hashes), len(blocks))
        newly = 0
        for i in range(n_reg):
            h = hashes[i]
            blk = int(blocks[i])
            if blk < 0 or blk >= self.num_blocks or self._refcounts[blk] <= 0:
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
                self._hash_to_block.pop(old_h, None)
            self._hash_to_block[h] = blk
            self._block_to_hash[blk] = h
            newly += 1
        return newly

    def cow_block(self, block_id: int) -> tuple[int, bool]:
        """Copy-on-write guard before mutating a block.

        Returns ``(block_id, False)`` if already uniquely owned and unshared, or allocates a fresh
        block, decrements the old refcount, and returns ``(new_block_id, True)`` so the caller copies KV.
        """
        blk = int(block_id)
        if blk < 0 or blk >= self.num_blocks or self._refcounts[blk] <= 0:
            raise ValueError(f"BlockAllocator.cow_block: block {blk} is not active")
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
        """Decrement refcounts for ``blocks``; zero-ref cached blocks enter LRU eviction, others return to free pool."""
        for raw_b in blocks:
            blk = int(raw_b)
            if blk < 0 or blk >= self.num_blocks:
                raise ValueError(f"BlockAllocator.release: invalid block_id {blk} (num_blocks={self.num_blocks})")
            if self._refcounts[blk] <= 0:
                raise ValueError(f"BlockAllocator.release: double free on block_id {blk}")
            self._refcounts[blk] -= 1
            if self._refcounts[blk] == 0:
                h = self._block_to_hash.get(blk)
                if h is not None:
                    self._evictable[blk] = h
                else:
                    self._free.append(blk)

    def free(self, blocks: Sequence[int]) -> None:
        """Alias for ``release(blocks)`` (decrements refcount and recycles unreferenced blocks)."""
        self.release(blocks)

    def stats(self) -> dict[str, Any]:
        active = sum(1 for r in self._refcounts if r > 0)
        shared = sum(1 for r in self._refcounts if r > 1)
        hit_ratio = (
            float(self._prefix_block_hits) / float(self._prefix_block_lookups)
            if self._prefix_block_lookups > 0
            else 0.0
        )
        return {
            "num_blocks": self.num_blocks,
            "block_size": self.block_size,
            "free_blocks": len(self._free),
            "evictable_blocks": len(self._evictable),
            "available_blocks": self.num_free_blocks,
            "active_blocks": active,
            "shared_blocks": shared,
            "cached_prefix_blocks": len(self._hash_to_block),
            "prefix_block_hits": self._prefix_block_hits,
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
            f"cached_prefix={st['cached_prefix_blocks']}, "
            f"prefix_hit_ratio={st['prefix_hit_ratio']:.1%} [{st['prefix_token_hits']} tok hits])"
        )

    def __repr__(self) -> str:
        return self.explain()
