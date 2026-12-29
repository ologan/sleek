# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pre-allocated paged KV block pool (``PagedKVCache``) with CUDA 13.5 locality co-location."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..ptx import resolve_stream, resolve_target
from ._allocator import _BLOCK_SHIFT, BlockAllocator
from ._kernels import (
    _check_cuda_tensor,
    _get_write_kernel,
    paged_kv_decode,
    paged_kv_prefill,
    rope_and_write_paged_kv,
)


def _validate_kv_layer_map(
    kv_layer_map: Sequence[int] | None,
    *,
    num_layers: int | None = None,
    require_contiguous: bool = False,
) -> tuple[int, ...] | None:
    """Validate an optional logical-to-physical KV layer indirection map."""
    if kv_layer_map is None:
        return None
    if isinstance(kv_layer_map, (str, bytes)):
        raise TypeError("kv_layer_map must be a sequence of non-negative integers, not str/bytes")
    out: list[int] = []
    for i, raw in enumerate(kv_layer_map):
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise TypeError(f"kv_layer_map[{i}] must be an int, got {type(raw).__name__}")
        if raw < 0:
            raise ValueError(f"kv_layer_map[{i}] must be >= 0, got {raw}")
        out.append(int(raw))
    if not out:
        raise ValueError("kv_layer_map must be non-empty when provided")
    if num_layers is not None and len(out) != int(num_layers):
        raise ValueError(f"kv_layer_map length ({len(out)}) != num_layers ({num_layers})")
    if require_contiguous:
        uniq = sorted(set(out))
        if uniq != list(range(len(uniq))):
            raise ValueError(
                f"kv_layer_map physical layer IDs must be contiguous 0..{len(uniq) - 1}, got {uniq}"
            )
    return tuple(out)


def resolve_kv_layer(logical_layer: int, kv_layer_map: Sequence[int] | None = None) -> int:
    """Map ``logical_layer`` to its physical KV pool index via optional ``kv_layer_map``.

    Enables looped transformers, YOCO, Cross-Layer Attention (CLA), and shared-KV topologies to
    alias multiple logical layers onto a smaller set of physical ``PagedKVCache`` pools without
    duplicating VRAM.
    """
    if isinstance(logical_layer, bool) or not isinstance(logical_layer, int):
        raise TypeError(f"resolve_kv_layer: logical_layer must be an int, got {type(logical_layer).__name__}")
    if logical_layer < 0:
        raise ValueError(f"resolve_kv_layer: logical_layer must be >= 0, got {logical_layer}")
    if kv_layer_map is None:
        return int(logical_layer)
    validated = _validate_kv_layer_map(kv_layer_map)
    assert validated is not None
    if logical_layer >= len(validated):
        raise IndexError(
            f"resolve_kv_layer: logical_layer {logical_layer} out of range for kv_layer_map of length {len(validated)}"
        )
    return int(validated[logical_layer])


def plan_kv_layer_vram(
    num_layers: int,
    num_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    kv_layer_map: Sequence[int] | None = None,
    dtype: str = "bfloat16",
) -> dict[str, Any]:
    """Pure-CPU VRAM planner for multi-layer ``PagedKVCache`` with optional ``kv_layer_map`` aliasing."""
    if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers < 1:
        raise ValueError(f"plan_kv_layer_vram: num_layers must be >= 1, got {num_layers!r}")
    if block_size not in _BLOCK_SHIFT:
        raise ValueError(f"plan_kv_layer_vram: block_size must be in (16, 32, 64), got {block_size}")
    if head_dim not in (64, 128):
        raise ValueError(f"plan_kv_layer_vram: head_dim must be 64 or 128, got {head_dim}")
    if num_blocks < 1 or num_kv_heads < 1:
        raise ValueError("plan_kv_layer_vram: num_blocks and num_kv_heads must be >= 1")
    if str(dtype) != "bfloat16":
        raise ValueError(f"plan_kv_layer_vram currently supports dtype='bfloat16', got {dtype!r}")
    vmap = _validate_kv_layer_map(kv_layer_map, num_layers=num_layers, require_contiguous=True)
    eff_map = tuple(range(num_layers)) if vmap is None else vmap
    num_phys = len(set(eff_map))
    per_layer_bytes = 2 * int(num_blocks) * int(block_size) * int(num_kv_heads) * int(head_dim) * 2
    phys_bytes = num_phys * per_layer_bytes
    unshared_bytes = int(num_layers) * per_layer_bytes
    return {
        "num_logical_layers": int(num_layers),
        "num_physical_layers": num_phys,
        "kv_layer_map": eff_map,
        "per_layer_bytes": per_layer_bytes,
        "physical_bytes": phys_bytes,
        "unshared_bytes": unshared_bytes,
        "saved_bytes": unshared_bytes - phys_bytes,
        "compression_ratio": float(num_layers) / float(num_phys),
    }


class PagedKVCache:
    """Zero-PyTorch pre-allocated paged KV block pool for Blackwell decode/prefill & ``CUDAGraph`` serving.

    Stores ``k_cache`` and ``v_cache`` in contiguous NHD paged layout
    ``(num_blocks, block_size, num_kv_heads, head_dim)`` with optional CUDA 13.5 ``locality_domain``
    co-location and zero-spill CuTe DSL Layer-2 AOT scatter/RoPE/prefill/decode kernels.
    """

    BlockAllocator = BlockAllocator

    def __init__(
        self,
        *,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: str = "bfloat16",
        device: str = "cuda",
        target: str | None = None,
        locality_domain: int | None = None,
        kv_layer_map: Sequence[int] | None = None,
    ) -> None:
        if block_size not in _BLOCK_SHIFT:
            raise ValueError(f"PagedKVCache: block_size must be in (16, 32, 64), got {block_size}")
        if head_dim not in (64, 128):
            raise ValueError(f"PagedKVCache: head_dim must be 64 or 128, got {head_dim}")
        if num_blocks < 1 or num_kv_heads < 1:
            raise ValueError("PagedKVCache: num_blocks and num_kv_heads must be >= 1")
        if str(dtype) != "bfloat16":
            raise ValueError(f"PagedKVCache currently supports dtype='bfloat16', got {dtype!r}")

        validated_map = _validate_kv_layer_map(kv_layer_map)

        import sleek

        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.dtype = "bfloat16"
        self.target = target
        self.locality_domain = int(locality_domain) if locality_domain is not None else None
        self.kv_layer_map: tuple[int, ...] | None = validated_map
        shape = (self.num_blocks, self.block_size, self.num_kv_heads, self.head_dim)
        if self.locality_domain is not None:
            self.k_cache = sleek.empty(shape, dtype=sleek.bfloat16, device=device, locality_domain=self.locality_domain)
            self.v_cache = sleek.empty(shape, dtype=sleek.bfloat16, device=device, locality_domain=self.locality_domain)
            self.k_cache.zero_()
            self.v_cache.zero_()
        else:
            self.k_cache = sleek.zeros(shape, dtype=sleek.bfloat16, device=device)
            self.v_cache = sleek.zeros(shape, dtype=sleek.bfloat16, device=device)

    @classmethod
    def allocate(
        cls,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        dtype: str = "bfloat16",
        device: str = "cuda",
        target: str | None = None,
        locality_domain: int | None = None,
        kv_layer_map: Sequence[int] | None = None,
    ) -> "PagedKVCache":
        """Allocate a zeroed ``PagedKVCache`` pool on GPU (optionally co-located on ``locality_domain``)."""
        return cls(
            num_blocks=num_blocks,
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            target=target,
            locality_domain=locality_domain,
            kv_layer_map=kv_layer_map,
        )

    @classmethod
    def allocate_layers(
        cls,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        kv_layer_map: Sequence[int] | None = None,
        dtype: str = "bfloat16",
        device: str = "cuda",
        target: str | None = None,
        locality_domain: int | None = None,
    ) -> tuple["PagedKVCache", ...]:
        """Allocate physical ``PagedKVCache`` pools and return a ``num_layers`` tuple aliasing shared layers.

        When ``kv_layer_map`` maps multiple logical layers to the same physical ID (e.g. looped
        transformers, YOCO, CLA), only ``len(set(kv_layer_map))`` physical pools are allocated and
        aliased logical layers share the exact same ``PagedKVCache`` instance (zero duplicated VRAM).
        """
        if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers < 1:
            raise ValueError(f"PagedKVCache.allocate_layers: num_layers must be >= 1, got {num_layers!r}")
        vmap = _validate_kv_layer_map(kv_layer_map, num_layers=num_layers, require_contiguous=True)
        eff_map = tuple(range(num_layers)) if vmap is None else vmap
        num_phys = len(set(eff_map))
        phys_pools = tuple(
            cls.allocate(
                num_blocks=num_blocks,
                block_size=block_size,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                dtype=dtype,
                device=device,
                target=target,
                locality_domain=locality_domain,
                kv_layer_map=eff_map,
            )
            for _ in range(num_phys)
        )
        return tuple(phys_pools[resolve_kv_layer(i, eff_map)] for i in range(num_layers))

    def resolve_kv_layer(self, logical_layer: int) -> int:
        """Resolve ``logical_layer`` through this cache's ``kv_layer_map`` (identity when unset)."""
        return resolve_kv_layer(logical_layer, self.kv_layer_map)

    @property
    def nbytes(self) -> int:
        return int(self.k_cache.numel()) * int(self.k_cache.element_size()) + int(self.v_cache.numel()) * int(
            self.v_cache.element_size()
        )

    def write_tokens(self, k: Any, v: Any, slot_mapping: Any, *, stream: int | None = None) -> None:
        """Scatter ``N`` incoming tokens ``k, v: (N, Hkv, D)`` into ``slot_mapping: (N,)`` int32 slots.

        Negative slot entries are skipped (padding-safe). Zero allocations — CUDAGraph-safe.
        """
        if len(k.shape) != 3 or tuple(k.shape) != tuple(v.shape):
            raise ValueError(
                f"PagedKVCache.write_tokens expects k, v of shape (N, Hkv={self.num_kv_heads}, D={self.head_dim}), "
                f"got k={tuple(k.shape)}, v={tuple(v.shape)}"
            )
        n_tok, hkv, d = (int(x) for x in k.shape)
        if hkv != self.num_kv_heads or d != self.head_dim:
            raise ValueError(
                f"PagedKVCache.write_tokens shape mismatch: expected (*, {self.num_kv_heads}, {self.head_dim}), "
                f"got {tuple(k.shape)}"
            )
        if len(slot_mapping.shape) != 1 or int(slot_mapping.shape[0]) != n_tok:
            raise ValueError(
                f"PagedKVCache.write_tokens: slot_mapping must have shape ({n_tok},), got {tuple(slot_mapping.shape)}"
            )
        _check_cuda_tensor("k", k, "bfloat16", "PagedKVCache.write_tokens")
        _check_cuda_tensor("v", v, "bfloat16", "PagedKVCache.write_tokens")
        _check_cuda_tensor("slot_mapping", slot_mapping, "int32", "PagedKVCache.write_tokens")
        if n_tok == 0:
            return

        eff_target = str(resolve_target(self.target))
        eff_stream = resolve_stream(ref=k, stream=stream)
        nk = _get_write_kernel(eff_target, self.head_dim, self.block_size)
        nk.launch(
            grid=(n_tok, self.num_kv_heads, 1),
            block=(32, 1, 1),
            args=[
                k,
                v,
                self.k_cache,
                self.v_cache,
                slot_mapping,
                int(self.num_kv_heads),
                int(self.num_blocks * self.block_size),
            ],
            stream=eff_stream,
        )

    def rope_and_write(
        self,
        q: Any,
        k: Any,
        v: Any,
        cos_sin: Any,
        positions: Any,
        slot_mapping: Any,
        *,
        interleaved: bool = False,
        q_out: Any = None,
        stream: int | None = None,
    ):
        """Fused RoPE(Q, K) + paged K/V cache write into this pool (zero allocations, CUDAGraph-safe)."""
        return rope_and_write_paged_kv(
            q,
            k,
            v,
            cos_sin,
            positions,
            self.k_cache,
            self.v_cache,
            slot_mapping,
            interleaved=interleaved,
            q_out=q_out,
            target=self.target,
            stream=stream,
        )

    def prefill_attention(
        self,
        q: Any,
        page_table: Any,
        q_lens: Any,
        kv_lens: Any,
        *,
        scale: float | None = None,
        softcap: float = 0.0,
        causal: bool = True,
        out: Any = None,
        return_lse: bool = False,
        lse: Any = None,
        stream: int | None = None,
    ):
        """Chunked causal paged-KV prefill attention over this pool."""
        return paged_kv_prefill(
            q,
            self.k_cache,
            self.v_cache,
            page_table,
            q_lens,
            kv_lens,
            scale=scale,
            softcap=softcap,
            causal=causal,
            out=out,
            return_lse=return_lse,
            lse=lse,
            target=self.target,
            stream=stream,
        )

    def decode_attention(
        self,
        q: Any,
        page_table: Any,
        kv_lens: Any,
        *,
        causal: bool = True,
        softcap: float = 0.0,
        scale: float | None = None,
        return_lse: bool = False,
        out: Any = None,
        lse: Any = None,
        stream: int | None = None,
    ):
        """Batched paged-KV decode attention over this pool."""
        return paged_kv_decode(
            q,
            self.k_cache,
            self.v_cache,
            page_table=page_table,
            kv_lens=kv_lens,
            causal=causal,
            softcap=softcap,
            scale=scale,
            return_lse=return_lse,
            out=out,
            lse=lse,
            target=self.target,
            stream=stream,
        )

    def explain(self) -> str:
        mib = self.nbytes / float(1 << 20)
        cap_tokens = self.num_blocks * self.block_size
        dom_s = f", locality_domain={self.locality_domain}" if self.locality_domain is not None else ""
        map_s = (
            f", kv_layer_map={len(self.kv_layer_map)}->{len(set(self.kv_layer_map))}"
            if self.kv_layer_map is not None
            else ""
        )
        return (
            f"PagedKVCache(blocks={self.num_blocks}, block_size={self.block_size}, "
            f"capacity={cap_tokens:,} tokens, Hkv={self.num_kv_heads}, D={self.head_dim}, "
            f"dtype={self.dtype}, vram={mib:.2f} MiB{dom_s}{map_s})"
        )

    def __repr__(self) -> str:
        return self.explain()
