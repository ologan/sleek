# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pre-allocated paged KV block pool (``PagedKVCache``) with FP8/INT8/asymmetric storage & CUDA 13.5 locality."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .._tensor_checks import (
    _allocation_stream,
    _bump_version,
    _check_primary_cuda_device,
    _check_same_cuda_device,
    _check_writable,
    _pick_stream_ref,
    _record_foreign_stream,
)
from ..ptx import resolve_stream, resolve_target, supports_pdl
from ._allocator import _BLOCK_SHIFT, BlockAllocator
from ._kernels import (
    _KV_ELEM_BYTES,
    _SUPPORTED_KV_DTYPES,
    _bf16_vec_align,
    _check_cuda_tensor,
    _check_grid_bounds,
    _check_no_overlap,
    _check_ptr_align,
    _get_write_kernel,
    _get_write_quant_kernel,
    _resolve_scale_side,
    gather_paged_kv,
    paged_kv_decode,
    paged_kv_prefill,
    rope_and_write_paged_kv,
    write_and_decode_paged_kv,
)

_SUPPORTED_SCALE_MODES: tuple[str, ...] = ("per_token_head", "per_head")
_SUPPORTED_SCALE_DTYPES: tuple[str, ...] = ("float32", "float8_e8m0fnu")


def _validate_kv_format(
    dtype: str,
    k_dtype: str | None,
    v_dtype: str | None,
    scale_mode: str,
    scale_dtype: str,
    caller: str,
) -> tuple[str, str, str, str]:
    base_dt = str(dtype)
    if base_dt not in _SUPPORTED_KV_DTYPES:
        raise ValueError(f"{caller}: dtype must be one of {_SUPPORTED_KV_DTYPES}, got {dtype!r}")
    eff_k = base_dt if k_dtype is None else str(k_dtype)
    eff_v = base_dt if v_dtype is None else str(v_dtype)
    if eff_k not in _SUPPORTED_KV_DTYPES:
        raise ValueError(f"{caller}: k_dtype must be one of {_SUPPORTED_KV_DTYPES}, got {k_dtype!r}")
    if eff_v not in _SUPPORTED_KV_DTYPES:
        raise ValueError(f"{caller}: v_dtype must be one of {_SUPPORTED_KV_DTYPES}, got {v_dtype!r}")
    eff_sm = str(scale_mode)
    if eff_sm not in _SUPPORTED_SCALE_MODES:
        raise ValueError(f"{caller}: scale_mode must be one of {_SUPPORTED_SCALE_MODES}, got {scale_mode!r}")
    eff_sd = str(scale_dtype)
    if eff_sd not in _SUPPORTED_SCALE_DTYPES:
        raise ValueError(f"{caller}: scale_dtype must be one of {_SUPPORTED_SCALE_DTYPES}, got {scale_dtype!r}")
    if eff_sm == "per_head" and eff_sd != "float32":
        raise ValueError(f"{caller}: scale_mode='per_head' requires scale_dtype='float32', got {scale_dtype!r}")
    return eff_k, eff_v, eff_sm, eff_sd


def _sleek_dtype(name: str):
    import sleek

    return getattr(sleek, name)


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
    """Map ``logical_layer`` to its physical KV pool index via optional ``kv_layer_map``."""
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
    k_dtype: str | None = None,
    v_dtype: str | None = None,
    scale_mode: str = "per_token_head",
    scale_dtype: str = "float32",
) -> dict[str, Any]:
    """Pure-CPU VRAM planner for multi-layer ``PagedKVCache`` (BF16/FP8/INT8/asymmetric + scale bytes)."""
    if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers < 1:
        raise ValueError(f"plan_kv_layer_vram: num_layers must be >= 1, got {num_layers!r}")
    if block_size not in _BLOCK_SHIFT:
        raise ValueError(f"plan_kv_layer_vram: block_size must be in (16, 32, 64), got {block_size}")
    if head_dim not in (64, 128):
        raise ValueError(f"plan_kv_layer_vram: head_dim must be 64 or 128, got {head_dim}")
    if (
        isinstance(num_blocks, bool)
        or not isinstance(num_blocks, int)
        or num_blocks < 1
        or isinstance(num_kv_heads, bool)
        or not isinstance(num_kv_heads, int)
        or num_kv_heads < 1
    ):
        raise ValueError("plan_kv_layer_vram: num_blocks and num_kv_heads must be >= 1")
    eff_k, eff_v, eff_sm, eff_sd = _validate_kv_format(
        dtype, k_dtype, v_dtype, scale_mode, scale_dtype, "plan_kv_layer_vram"
    )
    vmap = _validate_kv_layer_map(kv_layer_map, num_layers=num_layers, require_contiguous=True)
    eff_map = tuple(range(num_layers)) if vmap is None else vmap
    num_phys = len(set(eff_map))

    slots = int(num_blocks) * int(block_size)
    data_bytes = slots * int(num_kv_heads) * int(head_dim) * (_KV_ELEM_BYTES[eff_k] + _KV_ELEM_BYTES[eff_v])
    sc_eb = 4 if eff_sd == "float32" else 1
    scale_per_side = (slots * int(num_kv_heads) * sc_eb) if eff_sm == "per_token_head" else (int(num_kv_heads) * 4)
    scale_bytes = (0 if eff_k == "bfloat16" else scale_per_side) + (0 if eff_v == "bfloat16" else scale_per_side)
    per_layer_bytes = data_bytes + scale_bytes
    phys_bytes = num_phys * per_layer_bytes
    unshared_bytes = int(num_layers) * per_layer_bytes
    return {
        "num_logical_layers": int(num_layers),
        "num_physical_layers": num_phys,
        "kv_layer_map": eff_map,
        "k_dtype": eff_k,
        "v_dtype": eff_v,
        "scale_mode": eff_sm,
        "scale_dtype": eff_sd,
        "data_bytes_per_layer": data_bytes,
        "scale_bytes_per_layer": scale_bytes,
        "per_layer_bytes": per_layer_bytes,
        "physical_bytes": phys_bytes,
        "unshared_bytes": unshared_bytes,
        "saved_bytes": unshared_bytes - phys_bytes,
        "compression_ratio": float(num_layers) / float(num_phys),
    }


class PagedKVCache:
    """Zero-PyTorch pre-allocated paged KV block pool (BF16 / FP8 E4M3 / INT8 / asymmetric) for Blackwell."""

    BlockAllocator = BlockAllocator

    def __init__(
        self,
        *,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: str = "bfloat16",
        k_dtype: str | None = None,
        v_dtype: str | None = None,
        scale_mode: str = "per_token_head",
        scale_dtype: str = "float32",
        device: str = "cuda",
        target: str | None = None,
        locality_domain: int | None = None,
        kv_layer_map: Sequence[int] | None = None,
    ) -> None:
        if block_size not in _BLOCK_SHIFT:
            raise ValueError(f"PagedKVCache: block_size must be in (16, 32, 64), got {block_size}")
        if head_dim not in (64, 128):
            raise ValueError(f"PagedKVCache: head_dim must be 64 or 128, got {head_dim}")
        if (
            isinstance(num_blocks, bool)
            or not isinstance(num_blocks, int)
            or num_blocks < 1
            or isinstance(num_kv_heads, bool)
            or not isinstance(num_kv_heads, int)
            or num_kv_heads < 1
        ):
            raise ValueError("PagedKVCache: num_blocks and num_kv_heads must be >= 1")
        eff_k, eff_v, eff_sm, eff_sd = _validate_kv_format(
            dtype, k_dtype, v_dtype, scale_mode, scale_dtype, "PagedKVCache"
        )
        validated_map = _validate_kv_layer_map(kv_layer_map)

        import sleek

        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.k_dtype = eff_k
        self.v_dtype = eff_v
        self.dtype = eff_k if eff_k == eff_v else f"{eff_k}_{eff_v}"
        self.scale_mode = eff_sm
        self.scale_dtype = eff_sd
        self.target = target
        self.locality_domain = int(locality_domain) if locality_domain is not None else None
        self.kv_layer_map: tuple[int, ...] | None = validated_map
        shape = (self.num_blocks, self.block_size, self.num_kv_heads, self.head_dim)

        def _alloc(sh: tuple[int, ...], dt_name: str, *, ones: bool = False):
            dt = _sleek_dtype(dt_name)
            if self.locality_domain is not None:
                t = sleek.empty(sh, dtype=dt, device=device, locality_domain=self.locality_domain)
                if ones:
                    t.fill_(1.0)
                else:
                    t.zero_()
                return t
            if ones:
                t = sleek.empty(sh, dtype=dt, device=device)
                t.fill_(1.0)
                return t
            return sleek.zeros(sh, dtype=dt, device=device)

        self.k_cache = _alloc(shape, eff_k)
        self.v_cache = _alloc(shape, eff_v)

        sc_shape = (
            (self.num_blocks, self.block_size, self.num_kv_heads)
            if eff_sm == "per_token_head"
            else (self.num_kv_heads,)
        )
        sc_ones = eff_sm == "per_head"
        self.k_scale: Any = None if eff_k == "bfloat16" else _alloc(sc_shape, eff_sd, ones=sc_ones)
        self.v_scale: Any = None if eff_v == "bfloat16" else _alloc(sc_shape, eff_sd, ones=sc_ones)

    @classmethod
    def allocate(
        cls,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        dtype: str = "bfloat16",
        k_dtype: str | None = None,
        v_dtype: str | None = None,
        scale_mode: str = "per_token_head",
        scale_dtype: str = "float32",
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
            k_dtype=k_dtype,
            v_dtype=v_dtype,
            scale_mode=scale_mode,
            scale_dtype=scale_dtype,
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
        k_dtype: str | None = None,
        v_dtype: str | None = None,
        scale_mode: str = "per_token_head",
        scale_dtype: str = "float32",
        device: str = "cuda",
        target: str | None = None,
        locality_domain: int | None = None,
    ) -> tuple["PagedKVCache", ...]:
        """Allocate physical ``PagedKVCache`` pools and return a ``num_layers`` tuple aliasing shared layers."""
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
                k_dtype=k_dtype,
                v_dtype=v_dtype,
                scale_mode=scale_mode,
                scale_dtype=scale_dtype,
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
        total = int(self.k_cache.numel()) * int(self.k_cache.element_size()) + int(self.v_cache.numel()) * int(
            self.v_cache.element_size()
        )
        if self.k_scale is not None:
            total += int(self.k_scale.numel()) * int(self.k_scale.element_size())
        if self.v_scale is not None:
            total += int(self.v_scale.numel()) * int(self.v_scale.element_size())
        return total

    def write_tokens(
        self,
        k: Any,
        v: Any,
        slot_mapping: Any,
        *,
        stream: Any = None,
        pdl: bool = True,
    ) -> None:
        """Scatter ``N`` incoming BF16 tokens ``k, v: (N, Hkv, D)`` into ``slot_mapping: (N,)`` int32 slots."""
        fn = "PagedKVCache.write_tokens"
        if len(k.shape) != 3 or tuple(int(x) for x in k.shape) != tuple(int(x) for x in v.shape):
            raise ValueError(
                f"{fn} expects k, v of shape (N, Hkv={self.num_kv_heads}, D={self.head_dim}), "
                f"got k={tuple(k.shape)}, v={tuple(v.shape)}"
            )
        n_tok, hkv, d = (int(x) for x in k.shape)
        if hkv != self.num_kv_heads or d != self.head_dim:
            raise ValueError(
                f"{fn} shape mismatch: expected (*, {self.num_kv_heads}, {self.head_dim}), got {tuple(k.shape)}"
            )
        if len(slot_mapping.shape) != 1 or int(slot_mapping.shape[0]) != n_tok:
            raise ValueError(f"{fn}: slot_mapping must have shape ({n_tok},), got {tuple(slot_mapping.shape)}")
        _check_cuda_tensor("k", k, "bfloat16", fn)
        _check_cuda_tensor("v", v, "bfloat16", fn)
        _check_cuda_tensor("slot_mapping", slot_mapping, "int32", fn)
        al = _bf16_vec_align(d)
        _check_ptr_align("k", k, al, fn)
        _check_ptr_align("v", v, al, fn)
        k_al = (4 if self.k_dtype == "bfloat16" else 2) if d == 64 else (8 if self.k_dtype == "bfloat16" else 4)
        v_al = (4 if self.v_dtype == "bfloat16" else 2) if d == 64 else (8 if self.v_dtype == "bfloat16" else 4)
        _check_ptr_align("k_cache", self.k_cache, k_al, fn)
        _check_ptr_align("v_cache", self.v_cache, v_al, fn)
        _check_ptr_align("slot_mapping", slot_mapping, 4, fn)
        _check_writable("k_cache", self.k_cache, fn)
        _check_writable("v_cache", self.v_cache, fn)
        k_sk = _resolve_scale_side(
            "k", self.k_dtype, self.k_scale, self.num_blocks, self.block_size, self.num_kv_heads, fn, require_writable_pth=True
        )
        v_sk = _resolve_scale_side(
            "v", self.v_dtype, self.v_scale, self.num_blocks, self.block_size, self.num_kv_heads, fn, require_writable_pth=True
        )
        dev_items = (
            ("k", k),
            ("v", v),
            ("k_cache", self.k_cache),
            ("v_cache", self.v_cache),
            ("k_scale", self.k_scale),
            ("v_scale", self.v_scale),
            ("slot_mapping", slot_mapping),
        )
        dev_idx = _check_same_cuda_device(dev_items, fn)
        _check_primary_cuda_device(dev_idx, fn)
        wt_outs: list[tuple[str, Any]] = [("k_cache", self.k_cache), ("v_cache", self.v_cache)]
        wt_ins: list[tuple[str, Any]] = [("k", k), ("v", v), ("slot_mapping", slot_mapping)]
        if k_sk in (1, 2):
            wt_outs.append(("k_scale", self.k_scale))
        elif k_sk == 3:
            wt_ins.append(("k_scale", self.k_scale))
        if v_sk in (1, 2):
            wt_outs.append(("v_scale", self.v_scale))
        elif v_sk == 3:
            wt_ins.append(("v_scale", self.v_scale))
        _check_no_overlap(wt_outs, wt_ins, fn)
        if n_tok == 0:
            return
        _check_grid_bounds(n_tok, self.num_kv_heads, 1, fn)

        eff_target = str(resolve_target(self.target))
        eff_pdl = bool(pdl) and supports_pdl(eff_target)
        stream_ref = _pick_stream_ref(dev_items)
        eff_stream = resolve_stream(ref=stream_ref, stream=stream)
        keep = (k, v, self.k_cache, self.v_cache, self.k_scale, self.v_scale, slot_mapping)

        with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
            if self.k_dtype == "bfloat16" and self.v_dtype == "bfloat16":
                nk = _get_write_kernel(eff_target, self.head_dim, self.block_size, pdl=eff_pdl)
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
            else:
                runner = _get_write_quant_kernel(
                    eff_target, self.head_dim, self.k_dtype, self.v_dtype, k_sk, v_sk, pdl=eff_pdl
                )
                runner.launch_scalar(
                    eff_stream,
                    keep,
                    int(k.data_ptr()),
                    int(v.data_ptr()),
                    int(self.k_cache.data_ptr()),
                    int(self.v_cache.data_ptr()),
                    int(self.k_scale.data_ptr()) if self.k_scale is not None else 0,
                    int(self.v_scale.data_ptr()) if self.v_scale is not None else 0,
                    int(slot_mapping.data_ptr()),
                    int(self.num_kv_heads),
                    int(self.num_blocks * self.block_size),
                    int(n_tok),
                    int(self.num_kv_heads),
                )
            _bump_version(self.k_cache)
            _bump_version(self.v_cache)
            if k_sk in (1, 2):
                _bump_version(self.k_scale)
            if v_sk in (1, 2):
                _bump_version(self.v_scale)
            if foreign_ext is not None:
                for t in keep:
                    if t is not None:
                        _record_foreign_stream(t, foreign_ext)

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
        pdl: bool = True,
        stream: Any = None,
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
            k_scale=self.k_scale,
            v_scale=self.v_scale,
            interleaved=interleaved,
            q_out=q_out,
            pdl=pdl,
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
        q_layout: str = "bhsd",
        out: Any = None,
        return_lse: bool = False,
        lse: Any = None,
        pdl: bool = True,
        stream: Any = None,
    ):
        """Chunked causal paged-KV prefill attention over this pool."""
        return paged_kv_prefill(
            q,
            self.k_cache,
            self.v_cache,
            page_table,
            q_lens,
            kv_lens,
            k_scale=self.k_scale,
            v_scale=self.v_scale,
            scale=scale,
            softcap=softcap,
            causal=causal,
            q_layout=q_layout,
            out=out,
            return_lse=return_lse,
            lse=lse,
            pdl=pdl,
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
        n_splits: int = 1,
        part_o: Any = None,
        part_ml: Any = None,
        q_layout: str = "bhsd",
        return_lse: bool = False,
        out: Any = None,
        lse: Any = None,
        pdl: bool = True,
        stream: Any = None,
    ):
        """Batched paged-KV decode attention over this pool."""
        return paged_kv_decode(
            q,
            self.k_cache,
            self.v_cache,
            page_table=page_table,
            kv_lens=kv_lens,
            k_scale=self.k_scale,
            v_scale=self.v_scale,
            causal=causal,
            softcap=softcap,
            scale=scale,
            n_splits=n_splits,
            part_o=part_o,
            part_ml=part_ml,
            q_layout=q_layout,
            return_lse=return_lse,
            out=out,
            lse=lse,
            pdl=pdl,
            target=self.target,
            stream=stream,
        )

    def write_and_decode(
        self,
        q: Any,
        k_new: Any,
        v_new: Any,
        slot_mapping: Any,
        page_table: Any,
        kv_lens: Any,
        *,
        causal: bool = True,
        softcap: float = 0.0,
        scale: float | None = None,
        n_splits: int = 1,
        part_o: Any = None,
        part_ml: Any = None,
        q_layout: str = "bhsd",
        return_lse: bool = False,
        out: Any = None,
        lse: Any = None,
        pdl: bool = True,
        stream: Any = None,
    ):
        """Fused NoPE write + decode over this pool (supports ``Tq in 1..8``, ``slot_mapping=None``, Split-KV)."""
        return write_and_decode_paged_kv(
            q,
            k_new,
            v_new,
            self.k_cache,
            self.v_cache,
            slot_mapping,
            page_table,
            kv_lens,
            k_scale=self.k_scale,
            v_scale=self.v_scale,
            causal=causal,
            softcap=softcap,
            scale=scale,
            n_splits=n_splits,
            part_o=part_o,
            part_ml=part_ml,
            q_layout=q_layout,
            return_lse=return_lse,
            out=out,
            lse=lse,
            pdl=pdl,
            target=self.target,
            stream=stream,
        )

    def gather_tokens(
        self,
        page_table: Any,
        out_k: Any,
        out_v: Any,
        *,
        num_tokens: int,
        seq_idx: int = 0,
        pdl: bool = True,
        stream: Any = None,
    ) -> tuple[Any, Any]:
        """Dequant-gather ``[0:num_tokens]`` of sequence ``seq_idx`` into contiguous BF16 ``out_k, out_v``."""
        return gather_paged_kv(
            self.k_cache,
            self.v_cache,
            page_table,
            out_k,
            out_v,
            k_scale=self.k_scale,
            v_scale=self.v_scale,
            num_tokens=num_tokens,
            seq_idx=seq_idx,
            target=self.target,
            stream=stream,
            pdl=pdl,
        )

    def offload_blocks(
        self,
        host_pool: Any,
        block_ids: Sequence[int],
        host_slots: Sequence[int],
        *,
        dma_stream: Any,
        compute_stream: Any = None,
        wait_event: Any = None,
        allocator: BlockAllocator | None = None,
        pdl: bool = True,
    ) -> Any:
        """Asynchronously offload selected GPU ``block_ids`` from this pool into ``host_pool`` ``host_slots``."""
        from ._offload import offload_blocks as _offload_blocks

        return _offload_blocks(
            self,
            host_pool,
            block_ids,
            host_slots,
            dma_stream=dma_stream,
            compute_stream=compute_stream,
            wait_event=wait_event,
            allocator=allocator,
            pdl=pdl,
        )

    def reload_blocks(
        self,
        host_pool: Any,
        block_ids: Sequence[int],
        host_slots: Sequence[int],
        *,
        dma_stream: Any,
        compute_stream: Any = None,
        wait_event: Any = None,
        pdl: bool = True,
    ) -> Any:
        """Asynchronously reload ``host_pool`` ``host_slots`` back into selected GPU ``block_ids`` of this pool."""
        from ._offload import reload_blocks as _reload_blocks

        return _reload_blocks(
            self,
            host_pool,
            block_ids,
            host_slots,
            dma_stream=dma_stream,
            compute_stream=compute_stream,
            wait_event=wait_event,
            pdl=pdl,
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
        dt_s = (
            f"dtype={self.dtype}"
            if self.k_dtype == self.v_dtype
            else f"k_dtype={self.k_dtype}, v_dtype={self.v_dtype}"
        )
        sc_s = (
            f", scale={self.scale_mode}/{self.scale_dtype}"
            if (self.k_dtype != "bfloat16" or self.v_dtype != "bfloat16")
            else ""
        )
        return (
            f"PagedKVCache(blocks={self.num_blocks}, block_size={self.block_size}, "
            f"capacity={cap_tokens:,} tokens, Hkv={self.num_kv_heads}, D={self.head_dim}, "
            f"{dt_s}{sc_s}, vram={mib:.2f} MiB{dom_s}{map_s})"
        )

    def __repr__(self) -> str:
        return self.explain()
