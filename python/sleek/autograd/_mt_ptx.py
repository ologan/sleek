# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-Python multi-tensor descriptor-table packer for persistent CuTe DSL optimizer/autograd kernels.

Shared across multi-tensor autograd / optimizer kernels (``mt_grad_accum_f32``, ``mt_grad_scale_f32``,
``mt_grad_sumsq_s1``, and ``mt_adamw``) so descriptor layouts, monotonic chunk bounds, and SM-scaled
launch sizing stay 100% consistent and zero-duplication.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..ptx import resolve_sm_count

MT_CHUNK_ELEMS: int = 1024
MT_THREADS: int = 256
MT_MAX_BLOCKS: int = 512
MT_FLAG_BF16: int = 1
MT_FLAG_ALIGNED: int = 2
MT_FLAG_F16: int = 4
MT_MAX_NUMEL: int = 0xFFFFF000


@dataclass(frozen=True)
class MtDescriptorLayout:
    """Host-packed multi-tensor descriptor table and monotonic cumulative chunk ends.

    Layouts:
      - ``entry_bytes == 16`` (single-pointer): ``(uint64 ptr, uint32 numel, uint32 flags)`` -> ``(n_tensors, 4)`` u32
      - ``entry_bytes == 32`` (dual-pointer): ``(uint64 dst_ptr, uint64 src_ptr, uint32 numel, uint32 flags, uint64 0)``
        -> ``(n_tensors, 8)`` u32
    """

    desc_np: np.ndarray
    ends_np: np.ndarray
    n_tensors: int
    total_chunks: int
    entry_bytes: int
    num_blocks: int


def can_use_mt_descriptors(
    primary_tensors: Sequence[Any],
    secondary_tensors: Sequence[Any] | None = None,
    *,
    allowed_primary_dtypes: tuple[str, ...] = ("float32", "bfloat16", "float16"),
    allowed_secondary_dtypes: tuple[str, ...] = ("float32", "bfloat16", "float16"),
) -> bool:
    """Return True when all tensors are contiguous CUDA tensors within ``MT_MAX_NUMEL`` and allowed dtypes."""
    if not primary_tensors:
        return False
    if secondary_tensors is not None and len(secondary_tensors) != len(primary_tensors):
        return False
    for i, t0 in enumerate(primary_tensors):
        if (
            not bool(getattr(t0, "is_cuda", False))
            or not t0.is_contiguous()
            or str(t0.dtype.name) not in allowed_primary_dtypes
            or int(t0.numel()) > MT_MAX_NUMEL
        ):
            return False
        if secondary_tensors is not None:
            t1 = secondary_tensors[i]
            if (
                not bool(getattr(t1, "is_cuda", False))
                or not t1.is_contiguous()
                or str(t1.dtype.name) not in allowed_secondary_dtypes
                or int(t1.numel()) != int(t0.numel())
            ):
                return False
    return True


def pack_mt_descriptors(
    primary_tensors: Sequence[Any],
    secondary_tensors: Sequence[Any] | None = None,
    *,
    chunk_elems: int = MT_CHUNK_ELEMS,
    max_blocks: int = MT_MAX_BLOCKS,
    blocks_per_sm: int = 8,
    num_sms: int | None = None,
    target: str | None = None,
) -> MtDescriptorLayout:
    """Pack contiguous CUDA tensors into a 16B (single-ptr) or 32B (dual-ptr) descriptor table + ``ends_np``.

    Zero-element tensors are skipped cleanly; if all tensors are empty, returns a layout with ``n_tensors=0``
    and ``total_chunks=0``.
    """
    if secondary_tensors is not None and len(secondary_tensors) != len(primary_tensors):
        raise ValueError(
            f"pack_mt_descriptors length mismatch: {len(primary_tensors)} primary vs {len(secondary_tensors)} secondary"
        )
    c_elems = int(chunk_elems)
    if c_elems <= 0:
        raise ValueError(f"chunk_elems must be > 0, got {chunk_elems}")

    ends_list: list[int] = []
    running_chunks = 0
    if secondary_tensors is None:
        rows16: list[tuple[int, int, int]] = []
        for t0 in primary_tensors:
            numel = int(t0.numel())
            if numel <= 0:
                continue
            ptr = int(t0.data_ptr())
            dt0 = str(t0.dtype.name)
            dt_flag = MT_FLAG_BF16 if dt0 == "bfloat16" else (MT_FLAG_F16 if dt0 == "float16" else 0)
            align_req = 8 if dt_flag else 16
            aligned = MT_FLAG_ALIGNED if (ptr % align_req) == 0 else 0
            rows16.append((ptr, numel, dt_flag | aligned))
            running_chunks += (numel + c_elems - 1) // c_elems
            ends_list.append(running_chunks)
        n_active = len(rows16)
        desc_np = np.empty((n_active, 4), dtype=np.uint32)
        for idx, (ptr, numel, flags) in enumerate(rows16):
            desc_np[idx, 0] = ptr & 0xFFFFFFFF
            desc_np[idx, 1] = (ptr >> 32) & 0xFFFFFFFF
            desc_np[idx, 2] = numel
            desc_np[idx, 3] = flags
        entry_bytes = 16
    else:
        rows32: list[tuple[int, int, int, int]] = []
        for t0, t1 in zip(primary_tensors, secondary_tensors, strict=True):
            numel = int(t0.numel())
            if numel <= 0:
                continue
            dst_ptr = int(t0.data_ptr())
            src_ptr = int(t1.data_ptr())
            dt0 = str(t0.dtype.name)
            dt1 = str(t1.dtype.name)
            src_flag = MT_FLAG_BF16 if dt1 == "bfloat16" else (MT_FLAG_F16 if dt1 == "float16" else 0)
            dst_req = 8 if dt0 in ("bfloat16", "float16") else 16
            src_req = 8 if src_flag else 16
            aligned = MT_FLAG_ALIGNED if ((dst_ptr % dst_req) == 0 and (src_ptr % src_req) == 0) else 0
            rows32.append((dst_ptr, src_ptr, numel, src_flag | aligned))
            running_chunks += (numel + c_elems - 1) // c_elems
            ends_list.append(running_chunks)
        n_active = len(rows32)
        desc_np = np.zeros((n_active, 8), dtype=np.uint32)
        for idx, (dst_ptr, src_ptr, numel, flags) in enumerate(rows32):
            desc_np[idx, 0] = dst_ptr & 0xFFFFFFFF
            desc_np[idx, 1] = (dst_ptr >> 32) & 0xFFFFFFFF
            desc_np[idx, 2] = src_ptr & 0xFFFFFFFF
            desc_np[idx, 3] = (src_ptr >> 32) & 0xFFFFFFFF
            desc_np[idx, 4] = numel
            desc_np[idx, 5] = flags
        entry_bytes = 32

    ends_np = np.asarray(ends_list, dtype=np.uint32)
    eff_sms = resolve_sm_count(target=target, num_sms=num_sms)
    cap_blocks = min(int(max_blocks), max(1, int(blocks_per_sm) * int(eff_sms))) if eff_sms > 0 else int(max_blocks)
    num_blocks = min(running_chunks, cap_blocks) if running_chunks > 0 else 0
    return MtDescriptorLayout(
        desc_np=desc_np,
        ends_np=ends_np,
        n_tensors=n_active,
        total_chunks=running_chunks,
        entry_bytes=entry_bytes,
        num_blocks=num_blocks,
    )


def upload_mt_descriptors(
    layout: MtDescriptorLayout,
    *,
    locality_domain: int | None = None,
) -> tuple[Any, Any]:
    """Allocate and upload ``(desc_gpu, ends_gpu)`` from an :class:`MtDescriptorLayout` (zero-PyTorch)."""
    import sleek

    desc_gpu = sleek.empty(
        layout.desc_np.shape,
        dtype=sleek.uint32,
        device="cuda",
        locality_domain=locality_domain,
    )
    desc_gpu.copy_(sleek.from_numpy(layout.desc_np))
    ends_gpu = sleek.empty(
        layout.ends_np.shape,
        dtype=sleek.uint32,
        device="cuda",
        locality_domain=locality_domain,
    )
    ends_gpu.copy_(sleek.from_numpy(layout.ends_np))
    return desc_gpu, ends_gpu


__all__ = [
    "MT_CHUNK_ELEMS",
    "MT_FLAG_ALIGNED",
    "MT_FLAG_BF16",
    "MT_FLAG_F16",
    "MT_MAX_BLOCKS",
    "MT_MAX_NUMEL",
    "MT_THREADS",
    "MtDescriptorLayout",
    "can_use_mt_descriptors",
    "pack_mt_descriptors",
    "upload_mt_descriptors",
]
