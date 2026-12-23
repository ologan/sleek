# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Device-side dynamic CSR ``BlockMask`` workspace and pure-PTX 4-kernel launcher.

Standard-library only at import time (CUDA / PTX helpers are loaded lazily inside
constructors and launchers so ``sleek.dsl`` / ``sleek.dsl.block_mask`` stay pure-stdlib).
Pure-PTX emitters and NumPy CPU references live in :mod:`sleek.dsl._oracle.block_mask_gpu`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .._oracle.block_mask import BlockMask
from .._oracle.block_mask_gpu import (
    _make_doc_mask_mod,
    _normalize_target,
    _to_host_numpy,
    emit_doc_block_csr_bwd_pack_ptx,
    emit_doc_block_csr_bwd_rank_ptx,
    emit_doc_block_csr_fwd_ptx,
    emit_doc_block_state_ptx,
)


def _get_doc_block_mask_kernels(target: str | None) -> tuple[Any, Any, Any, Any]:
    """Compile (once, cached) and load the 4 pure-PTX kernels for ``target``."""
    from ...ptx import compile_ptx_to_cubin, get_native_kernel, resolve_target

    eff_target = _normalize_target(str(resolve_target(target, fallback="sm_100f")))
    specs = (
        ("doc_block_state", emit_doc_block_state_ptx),
        ("doc_block_csr_fwd", emit_doc_block_csr_fwd_ptx),
        ("doc_block_csr_bwd_rank", emit_doc_block_csr_bwd_rank_ptx),
        ("doc_block_csr_bwd_pack", emit_doc_block_csr_bwd_pack_ptx),
    )
    loaded = []
    for entry, emitter in specs:

        def _build(_emitter=emitter, _tgt=eff_target):
            cubin, _stats = compile_ptx_to_cubin(_emitter(_tgt), _tgt, allow_spill=False, lint=True)
            return cubin

        loaded.append(get_native_kernel("block_mask_gpu", (entry, eff_target), entry, _build))
    return loaded[0], loaded[1], loaded[2], loaded[3]


@dataclass
class GpuDocumentBlockMask:
    """Pre-allocated, ``CUDAGraph``-capturable GPU CSR ``BlockMask`` workspace.

    Direct attribute layout mirrors :class:`BlockMask` (``kv_num_blocks``, ``kv_indices``,
    ``q_num_blocks``, ``q_indices``, ``q_sem_ranks``, ``block_state``, ``doc_id``, ``mask_mod``,
    ``doc_causal``, ``doc_window``) with static worst-case CSR capacities (``NKV`` and ``NQ``)
    so :func:`build_document_block_mask_gpu` can update all buffers in-place on GPU with zero
    allocations and zero host synchronization.
    """

    batch_size: int
    num_heads: int
    q_len: int
    kv_len: int
    q_block_size: int
    kv_block_size: int
    kv_num_blocks: Any  # int32[B, 1, NQ]
    kv_indices: Any  # int32[B, 1, NQ, NKV]
    q_num_blocks: Any  # int32[B, 1, NKV]
    q_indices: Any  # int32[B, 1, NKV, NQ]
    q_sem_ranks: Any  # int32[B, 1, NKV, NQ]
    block_state: Any  # int8[B, 1, NQ, NKV]
    rank_grid: Any  # int32[B, 1, NQ, NKV] (scratch workspace for Pass A -> Pass B)
    mask_mod: Any = None
    doc_id: Any = None
    doc_causal: bool = True
    doc_window: int = 0
    _cached_block_mask: BlockMask | None = field(default=None, repr=False, compare=False)

    @property
    def n_q_blocks(self) -> int:
        return int(self.kv_num_blocks.shape[2])

    @property
    def n_kv_blocks(self) -> int:
        return int(self.q_num_blocks.shape[2])

    def _sync_cached_block_mask(self) -> None:
        bm = self._cached_block_mask
        if bm is not None:
            bm.mask_mod = self.mask_mod
            bm.doc_id = self.doc_id
            bm.doc_causal = self.doc_causal
            bm.doc_window = self.doc_window

    def to_block_mask(self, *, host: bool = False, trim: bool = False) -> BlockMask:
        """Return a :class:`BlockMask` view of this GPU workspace.

        - ``host=False`` (default): returns a **zero-copy, zero-sync, CUDAGraph-safe**
          ``BlockMask`` wrapping the live GPU buffers (reused across calls and directly accepted
          by ``sleek.attention(..., block_mask=...)`` and ``CompiledAttention.backward``).
        - ``host=True``: copies buffers to host NumPy arrays (synchronizing once) so host-side
          methods such as ``.sparsity``, ``.adapt(...)``, and ``.materialize_dense_mask()`` work.
          Set ``trim=True`` with ``host=True`` to shrink trailing CSR dims to ``max(1, max_active)``.
        """
        if not host:
            if self._cached_block_mask is None:
                self._cached_block_mask = BlockMask(
                    batch_size=self.batch_size,
                    num_heads=self.num_heads,
                    q_len=self.q_len,
                    kv_len=self.kv_len,
                    q_block_size=self.q_block_size,
                    kv_block_size=self.kv_block_size,
                    kv_num_blocks=self.kv_num_blocks,
                    kv_indices=self.kv_indices,
                    q_num_blocks=self.q_num_blocks,
                    q_indices=self.q_indices,
                    q_sem_ranks=self.q_sem_ranks,
                    block_state=self.block_state,
                    mask_mod=self.mask_mod,
                    doc_id=self.doc_id,
                    doc_causal=self.doc_causal,
                    doc_window=self.doc_window,
                )
            else:
                self._sync_cached_block_mask()
            return self._cached_block_mask

        kv_num = _to_host_numpy(self.kv_num_blocks)
        kv_idx = _to_host_numpy(self.kv_indices)
        q_num = _to_host_numpy(self.q_num_blocks)
        q_idx = _to_host_numpy(self.q_indices)
        q_sem = _to_host_numpy(self.q_sem_ranks)
        st = _to_host_numpy(self.block_state)
        did = _to_host_numpy(self.doc_id) if self.doc_id is not None else None
        if trim:
            max_kv = max(1, int(kv_num.max()))
            max_q = max(1, int(q_num.max()))
            kv_idx = kv_idx[:, :, :, :max_kv].copy()
            q_idx = q_idx[:, :, :, :max_q].copy()
            q_sem = q_sem[:, :, :, :max_q].copy()
        return BlockMask(
            batch_size=self.batch_size,
            num_heads=self.num_heads,
            q_len=self.q_len,
            kv_len=self.kv_len,
            q_block_size=self.q_block_size,
            kv_block_size=self.kv_block_size,
            kv_num_blocks=kv_num,
            kv_indices=kv_idx,
            q_num_blocks=q_num,
            q_indices=q_idx,
            q_sem_ranks=q_sem,
            block_state=st,
            mask_mod=self.mask_mod,
            doc_id=did,
            doc_causal=self.doc_causal,
            doc_window=self.doc_window,
        )

    def explain(self) -> str:
        """Render a zero-host-sync summary of workspace geometry, capacity, and mask mode."""
        doc_s = f"shape={tuple(int(x) for x in self.doc_id.shape)}" if self.doc_id is not None else "unbound"
        return (
            f"GpuDocumentBlockMask: B={self.batch_size}, H={self.num_heads}, "
            f"Q={self.q_len}, KV={self.kv_len} "
            f"[tile={self.q_block_size}x{self.kv_block_size}, "
            f"grid={self.n_q_blocks}x{self.n_kv_blocks}]\n"
            f"  csr_cap  : kv_indices={tuple(int(x) for x in self.kv_indices.shape)}, "
            f"q_indices={tuple(int(x) for x in self.q_indices.shape)} (CUDAGraph-safe static)\n"
            f"  semantics: doc_id({doc_s}, causal={self.doc_causal}, window={self.doc_window}, "
            f"doc_id<0 masked)"
        )

    def __str__(self) -> str:
        return self.explain()


def allocate_document_block_mask_gpu(
    batch_size: int,
    seq_len: int,
    *,
    q_block_size: int = 128,
    kv_block_size: int = 128,
    causal: bool = True,
    window: int = 0,
    device: str = "cuda",
    ref: Any = None,
) -> GpuDocumentBlockMask:
    """Pre-allocate static device buffers for GPU-side dynamic CSR ``BlockMask`` construction."""
    B = int(batch_size)
    L = int(seq_len)
    qb = int(q_block_size)
    kb = int(kv_block_size)
    win = int(window)
    if B <= 0 or L <= 0:
        raise ValueError(f"allocate_document_block_mask_gpu: batch_size and seq_len must be > 0, got ({B}, {L})")
    if qb <= 0 or kb <= 0:
        raise ValueError(
            f"allocate_document_block_mask_gpu: q_block_size and kv_block_size must be > 0, got ({qb}, {kb})"
        )
    if win < 0:
        raise ValueError(f"allocate_document_block_mask_gpu: window must be >= 0, got {win}")

    nq = (L + qb - 1) // qb
    nkv = (L + kb - 1) // kb

    if ref is not None:
        from ...ptx import alloc_like

        def _alloc(shape: tuple[int, ...], dt_name: str):
            return alloc_like(ref, shape, dt_name)
    else:
        from ...ptx import alloc_empty

        def _alloc(shape: tuple[int, ...], dt_name: str):
            return alloc_empty(shape, dt_name, device=device)

    return GpuDocumentBlockMask(
        batch_size=B,
        num_heads=1,
        q_len=L,
        kv_len=L,
        q_block_size=qb,
        kv_block_size=kb,
        kv_num_blocks=_alloc((B, 1, nq), "int32"),
        kv_indices=_alloc((B, 1, nq, nkv), "int32"),
        q_num_blocks=_alloc((B, 1, nkv), "int32"),
        q_indices=_alloc((B, 1, nkv, nq), "int32"),
        q_sem_ranks=_alloc((B, 1, nkv, nq), "int32"),
        block_state=_alloc((B, 1, nq, nkv), "int8"),
        rank_grid=_alloc((B, 1, nq, nkv), "int32"),
        mask_mod=_make_doc_mask_mod(bool(causal), win),
        doc_id=None,
        doc_causal=bool(causal),
        doc_window=win,
    )


def _validate_workspace_for_build(
    ws: GpuDocumentBlockMask,
    *,
    B: int,
    L: int,
    qb: int,
    kb: int,
) -> None:
    nq = (L + qb - 1) // qb
    nkv = (L + kb - 1) // kb
    if ws.batch_size != B or ws.q_len != L or ws.kv_len != L:
        raise ValueError(
            f"build_document_block_mask_gpu: workspace geometry (B={ws.batch_size}, Q={ws.q_len}, KV={ws.kv_len}) "
            f"does not match doc_id shape ({B}, {L})"
        )
    if ws.q_block_size != qb or ws.kv_block_size != kb:
        raise ValueError(
            f"build_document_block_mask_gpu: workspace tile ({ws.q_block_size}, {ws.kv_block_size}) "
            f"does not match requested ({qb}, {kb})"
        )
    expected_shapes = (
        ("kv_num_blocks", ws.kv_num_blocks, (B, 1, nq)),
        ("kv_indices", ws.kv_indices, (B, 1, nq, nkv)),
        ("q_num_blocks", ws.q_num_blocks, (B, 1, nkv)),
        ("q_indices", ws.q_indices, (B, 1, nkv, nq)),
        ("q_sem_ranks", ws.q_sem_ranks, (B, 1, nkv, nq)),
        ("block_state", ws.block_state, (B, 1, nq, nkv)),
        ("rank_grid", ws.rank_grid, (B, 1, nq, nkv)),
    )
    for name, buf, want in expected_shapes:
        got = tuple(int(x) for x in buf.shape)
        if got != want:
            raise ValueError(
                f"build_document_block_mask_gpu: workspace.{name} shape {got} != expected {want}"
            )
        if not getattr(buf, "is_cuda", False):
            raise TypeError(f"build_document_block_mask_gpu: workspace.{name} must be a CUDA tensor")
        if hasattr(buf, "is_contiguous") and callable(buf.is_contiguous) and not buf.is_contiguous():
            raise ValueError(f"build_document_block_mask_gpu: workspace.{name} must be contiguous")


def build_document_block_mask_gpu(
    doc_id: Any,
    *,
    workspace: GpuDocumentBlockMask | None = None,
    q_block_size: int = 128,
    kv_block_size: int = 128,
    causal: bool = True,
    window: int = 0,
    stream: Any = None,
    target: str | None = None,
) -> GpuDocumentBlockMask:
    """Populate a GPU CSR ``BlockMask`` directly from device ``doc_id: int32[B, L]`` (zero host sync).

    When a pre-allocated ``workspace`` (from :func:`allocate_document_block_mask_gpu`) is supplied,
    performs zero allocations and zero host-device synchronization, making the entire 4-kernel
    pipeline directly capturable inside ``sleek.cuda.CUDAGraph``.
    """
    from ...ptx import dtype_name

    if not getattr(doc_id, "is_cuda", False):
        raise TypeError(
            f"build_document_block_mask_gpu: doc_id must be a CUDA tensor, got {type(doc_id).__name__}"
        )
    dt = dtype_name(doc_id)
    if dt != "int32":
        raise TypeError(f"build_document_block_mask_gpu: doc_id must have dtype int32, got {dt!r}")
    if hasattr(doc_id, "is_contiguous") and callable(doc_id.is_contiguous) and not doc_id.is_contiguous():
        raise ValueError("build_document_block_mask_gpu: doc_id must be contiguous")

    shp = tuple(int(x) for x in doc_id.shape)
    if len(shp) == 1:
        B, L = 1, shp[0]
    elif len(shp) == 2:
        B, L = shp[0], shp[1]
    else:
        raise ValueError(f"build_document_block_mask_gpu: doc_id must be 1-D (L,) or 2-D (B, L), got shape {shp}")
    if B <= 0 or L <= 0:
        raise ValueError(f"build_document_block_mask_gpu: batch_size and seq_len must be > 0, got shape {shp}")

    qb = int(q_block_size)
    kb = int(kv_block_size)
    win = int(window)
    if qb <= 0 or kb <= 0:
        raise ValueError(f"build_document_block_mask_gpu: q_block_size and kv_block_size must be > 0, got ({qb}, {kb})")
    if win < 0:
        raise ValueError(f"build_document_block_mask_gpu: window must be >= 0, got {win}")

    if workspace is None:
        ws = allocate_document_block_mask_gpu(
            B,
            L,
            q_block_size=qb,
            kv_block_size=kb,
            causal=bool(causal),
            window=win,
            ref=doc_id,
        )
    else:
        if not isinstance(workspace, GpuDocumentBlockMask):
            raise TypeError(
                f"build_document_block_mask_gpu: workspace must be a GpuDocumentBlockMask, got {type(workspace).__name__}"
            )
        _validate_workspace_for_build(workspace, B=B, L=L, qb=qb, kb=kb)
        ws = workspace

    nq = (L + qb - 1) // qb
    nkv = (L + kb - 1) // kb
    k_state, k_fwd, k_rank, k_bwd = _get_doc_block_mask_kernels(target)

    # Kernel 1: tile classification (128-thread CTA per (b, qb, kb))
    k_state.launch(
        (nkv, nq, B),
        (128, 1, 1),
        [
            doc_id,
            ws.block_state,
            ("i32", L),
            ("i32", qb),
            ("i32", kb),
            ("i32", nq),
            ("i32", nkv),
            ("i32", 1 if causal else 0),
            ("i32", win),
        ],
        stream=stream,
    )

    grid_nq = ((nq + 127) // 128, B, 1)
    grid_nkv = ((nkv + 127) // 128, B, 1)

    # Kernel 2: forward CSR (kv_num_blocks, kv_indices)
    k_fwd.launch(
        grid_nq,
        (128, 1, 1),
        [
            ws.block_state,
            ws.kv_num_blocks,
            ws.kv_indices,
            ("i32", nq),
            ("i32", nkv),
        ],
        stream=stream,
    )

    # Kernel 3: backward exclusive prefix rank grid
    k_rank.launch(
        grid_nq,
        (128, 1, 1),
        [
            ws.block_state,
            ws.rank_grid,
            ("i32", nq),
            ("i32", nkv),
        ],
        stream=stream,
    )

    # Kernel 4: backward CSR + deterministic semaphore ranks (q_num_blocks, q_indices, q_sem_ranks)
    k_bwd.launch(
        grid_nkv,
        (128, 1, 1),
        [
            ws.block_state,
            ws.rank_grid,
            ws.q_num_blocks,
            ws.q_indices,
            ws.q_sem_ranks,
            ("i32", nq),
            ("i32", nkv),
        ],
        stream=stream,
    )

    ws.doc_id = doc_id
    ws.doc_causal = bool(causal)
    ws.doc_window = win
    ws.mask_mod = _make_doc_mask_mod(bool(causal), win)
    ws._sync_cached_block_mask()
    return ws


__all__ = [
    "GpuDocumentBlockMask",
    "allocate_document_block_mask_gpu",
    "build_document_block_mask_gpu",
]
