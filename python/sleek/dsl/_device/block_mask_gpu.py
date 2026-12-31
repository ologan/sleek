# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Device-side dynamic CSR ``BlockMask`` workspace and CuTe DSL 4-kernel AOT launcher.

Standard-library only at import time (CUDA / CuTe AOT helpers are loaded lazily inside
constructors and launchers so ``sleek.dsl`` / ``sleek.dsl.block_mask`` stay pure-stdlib).
NumPy CPU references live in :mod:`sleek.dsl._oracle.block_mask_gpu`.
"""
from __future__ import annotations

import ctypes
import functools
import threading
from dataclasses import dataclass, field
from typing import Any

from .._oracle.block_mask import BlockMask
from .._oracle.block_mask_gpu import (
    _make_doc_mask_mod,
    _to_host_numpy,
)

DOC_BLOCK_MASK_KERNELS: tuple[str, ...] = (
    "doc_block_state",
    "doc_block_csr_fwd",
    "doc_block_csr_bwd_rank",
    "doc_block_csr_bwd_pack",
)

_DOC_BLOCK_MASK_SPECS: tuple[tuple[str, str, tuple[type, ...]], ...] = (
    (
        "doc_block_state",
        "make_doc_block_state_kernel",
        (
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ),
    ),
    (
        "doc_block_csr_fwd",
        "make_doc_block_csr_fwd_kernel",
        (
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ),
    ),
    (
        "doc_block_csr_bwd_rank",
        "make_doc_block_csr_bwd_rank_kernel",
        (
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ),
    ),
    (
        "doc_block_csr_bwd_pack",
        "make_doc_block_csr_bwd_pack_kernel",
        (
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ),
    ),
)


class _BlockMaskLauncher:
    """Thread-safe zero-allocation C-ABI scalar caller for an exported CuTe AOT ``_CObject``."""

    __slots__ = ("_arg_types", "_cobj", "_entry", "_n_args", "_name", "_tls", "_capture", "_pdl_safe", "_pdl_reason")

    def __init__(self, cobj: Any, arg_types: tuple[type, ...], *, name: str) -> None:
        from ... import _capture

        self._cobj = cobj
        self._entry = cobj.entry
        self._arg_types = arg_types
        self._n_args = len(arg_types) + 2
        self._name = name
        self._tls = threading.local()
        self._capture = _capture
        self._pdl_safe, self._pdl_reason = _capture.pdl_verdict_for_cobject(cobj)

    def launch(self, stream_handle: int, *values: Any) -> None:
        tls = self._tls
        st = getattr(tls, "state", None)
        if st is None:
            slots = [ct(0) for ct in self._arg_types]
            stream_slot = ctypes.c_void_p(0)
            ret_slot = ctypes.c_int32(0)
            ptrs = [ctypes.addressof(s) for s in slots]
            ptrs.append(ctypes.addressof(stream_slot))
            ptrs.append(ctypes.addressof(ret_slot))
            arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
            st = (slots, stream_slot, ret_slot, arr, ctypes.addressof(arr))
            tls.state = st
        slots, stream_slot, ret_slot, _arr, arr_addr = st
        for slot, val in zip(slots, values, strict=True):
            slot.value = val
        st_h = int(stream_handle) if stream_handle else 0
        stream_slot.value = st_h
        ret_slot.value = 0
        self._entry(arr_addr, self._n_args)
        rc = int(ret_slot.value)
        if rc:
            raise RuntimeError(f"{self._name}: CuTe AOT launch failed (cudaError {rc})")
        cap = getattr(self, "_capture", None)
        if cap is None:
            from ... import _capture as cap
        if cap.depth > 0:
            cap.record_kernel_launch(
                self._name,
                pdl_safe=getattr(self, "_pdl_safe", False),
                reason=getattr(self, "_pdl_reason", "no pdl_lint metadata"),
                stream_handle=st_h,
            )


def _normalize_target(target: str) -> str:
    if not isinstance(target, str) or not target.strip():
        raise ValueError(f"target must be a non-empty SM architecture string, got {target!r}")
    return target.strip()


def precompile_document_block_mask_gpu(
    target: str | None = None,
    *,
    max_workers: int | None = None,
):
    """CPU-AOT precompile the 4 dynamic CuTe DSL kernels for ``build_document_block_mask_gpu``."""
    from ..._aot import precompile_cute_factories
    from ...ptx import resolve_target

    eff_target = _normalize_target(str(resolve_target(target, fallback="sm_100f")))
    specs = [
        {
            "mod_name": "sleek.dsl._device._block_mask_cute",
            "qualname": qualname,
            "factory_kwargs": {},
            "target": eff_target,
            "name": entry,
        }
        for entry, qualname, _arg_types in _DOC_BLOCK_MASK_SPECS
    ]
    return precompile_cute_factories(specs, max_workers=max_workers)


@functools.lru_cache(maxsize=None)
def _get_doc_block_mask_launchers(eff_target: str) -> tuple[_BlockMaskLauncher, ...]:
    """Compile (once, cached) and load the 4 CuTe DSL AOT launchers for ``eff_target``."""
    from ... import _capture, _errors
    from ..._aot import compile_cute_factory_aot, load_aot_cobject

    if _capture.depth > 0:
        raise _errors.CaptureError(
            f"build_document_block_mask_gpu: kernels for target={eff_target!r} were not warmed "
            "before CUDA Graph capture; warm up outside sleek.cuda.graph(...) first."
        )
    loaded: list[_BlockMaskLauncher] = []
    for entry, qualname, arg_types in _DOC_BLOCK_MASK_SPECS:
        art = compile_cute_factory_aot(
            "sleek.dsl._device._block_mask_cute",
            qualname,
            target=eff_target,
            name=entry,
        )
        loaded.append(_BlockMaskLauncher(load_aot_cobject(art), arg_types, name=entry))
    return tuple(loaded)


def _resolve_stream_handle(ref: Any, stream: Any) -> int:
    from ... import _native
    from ...ptx import resolve_stream

    eff = resolve_stream(ref=ref, stream=stream)
    if eff is None:
        return int(_native.current_stream_handle())
    cs = getattr(eff, "cuda_stream", None)
    if cs is not None:
        return int(cs)
    h = getattr(eff, "handle", None)
    return 0 if h is None else int(h)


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


_MAX_GRID_YZ = 65535
_MAX_INT32 = 0x7FFFFFFF


def _validate_block_mask_bounds(
    B: int,
    L: int,
    qb: int,
    kb: int,
    win: int,
    fn: str,
) -> tuple[int, int]:
    if B <= 0 or L <= 0:
        raise ValueError(f"{fn}: batch_size and seq_len must be > 0, got ({B}, {L})")
    if qb <= 0 or kb <= 0:
        raise ValueError(f"{fn}: q_block_size and kv_block_size must be > 0, got ({qb}, {kb})")
    if win < 0:
        raise ValueError(f"{fn}: window must be >= 0, got {win}")
    if B > _MAX_GRID_YZ:
        raise ValueError(f"{fn}: batch_size={B} exceeds CUDA 3D grid limit ({_MAX_GRID_YZ})")
    if L > _MAX_INT32:
        raise ValueError(f"{fn}: seq_len={L} exceeds Int32 limit ({_MAX_INT32})")
    if qb > _MAX_INT32 or kb > _MAX_INT32:
        raise ValueError(f"{fn}: block sizes ({qb}, {kb}) exceed Int32 limit ({_MAX_INT32})")
    if win > _MAX_INT32:
        raise ValueError(f"{fn}: window={win} exceeds Int32 limit ({_MAX_INT32})")
    nq = (L + qb - 1) // qb
    nkv = (L + kb - 1) // kb
    if nq > _MAX_GRID_YZ:
        raise ValueError(f"{fn}: n_q_blocks={nq} exceeds CUDA 3D grid.y limit ({_MAX_GRID_YZ})")
    if nkv > _MAX_INT32:
        raise ValueError(f"{fn}: n_kv_blocks={nkv} exceeds CUDA grid.x / Int32 limit ({_MAX_INT32})")
    return nq, nkv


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
    stream: Any = None,
) -> GpuDocumentBlockMask:
    """Pre-allocate static device buffers for GPU-side dynamic CSR ``BlockMask`` construction."""
    from ... import _capture, _errors, _tensor_checks
    from ...ptx import resolve_stream

    if _capture.depth > 0:
        raise _errors.CaptureError(
            "allocate_document_block_mask_gpu: cannot allocate GpuDocumentBlockMask workspace during "
            "CUDA Graph capture; pre-allocate outside sleek.cuda.graph(...)."
        )
    B = int(batch_size)
    L = int(seq_len)
    qb = int(q_block_size)
    kb = int(kv_block_size)
    win = int(window)
    nq, nkv = _validate_block_mask_bounds(B, L, qb, kb, win, "allocate_document_block_mask_gpu")

    if ref is not None:
        from ...ptx import alloc_like

        def _alloc(shape: tuple[int, ...], dt_name: str):
            return alloc_like(ref, shape, dt_name)
    else:
        from ...ptx import alloc_empty

        def _alloc(shape: tuple[int, ...], dt_name: str):
            return alloc_empty(shape, dt_name, device=device)

    eff_stream = resolve_stream(ref=ref, stream=stream)
    with _tensor_checks._allocation_stream(ref, eff_stream) as foreign_ext:
        kv_num_blocks = _alloc((B, 1, nq), "int32")
        kv_indices = _alloc((B, 1, nq, nkv), "int32")
        q_num_blocks = _alloc((B, 1, nkv), "int32")
        q_indices = _alloc((B, 1, nkv, nq), "int32")
        q_sem_ranks = _alloc((B, 1, nkv, nq), "int32")
        block_state = _alloc((B, 1, nq, nkv), "int8")
        rank_grid = _alloc((B, 1, nq, nkv), "int32")
        for buf in (kv_num_blocks, kv_indices, q_num_blocks, q_indices, q_sem_ranks, block_state, rank_grid):
            _tensor_checks._record_foreign_stream(buf, foreign_ext)

    return GpuDocumentBlockMask(
        batch_size=B,
        num_heads=1,
        q_len=L,
        kv_len=L,
        q_block_size=qb,
        kv_block_size=kb,
        kv_num_blocks=kv_num_blocks,
        kv_indices=kv_indices,
        q_num_blocks=q_num_blocks,
        q_indices=q_indices,
        q_sem_ranks=q_sem_ranks,
        block_state=block_state,
        rank_grid=rank_grid,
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
    doc_id: Any = None,
) -> None:
    from ... import _tensor_checks
    from ...ptx import dtype_name

    fn = "build_document_block_mask_gpu"
    nq = (L + qb - 1) // qb
    nkv = (L + kb - 1) // kb
    if ws.batch_size != B or ws.q_len != L or ws.kv_len != L:
        raise ValueError(
            f"{fn}: workspace geometry (B={ws.batch_size}, Q={ws.q_len}, KV={ws.kv_len}) "
            f"does not match doc_id shape ({B}, {L})"
        )
    if ws.q_block_size != qb or ws.kv_block_size != kb:
        raise ValueError(
            f"{fn}: workspace tile ({ws.q_block_size}, {ws.kv_block_size}) "
            f"does not match requested ({qb}, {kb})"
        )
    expected_specs = (
        ("kv_num_blocks", ws.kv_num_blocks, (B, 1, nq), "int32"),
        ("kv_indices", ws.kv_indices, (B, 1, nq, nkv), "int32"),
        ("q_num_blocks", ws.q_num_blocks, (B, 1, nkv), "int32"),
        ("q_indices", ws.q_indices, (B, 1, nkv, nq), "int32"),
        ("q_sem_ranks", ws.q_sem_ranks, (B, 1, nkv, nq), "int32"),
        ("block_state", ws.block_state, (B, 1, nq, nkv), "int8"),
        ("rank_grid", ws.rank_grid, (B, 1, nq, nkv), "int32"),
    )
    dev_items: list[tuple[str, Any]] = []
    if doc_id is not None:
        dev_items.append(("doc_id", doc_id))
    checked_bufs: list[tuple[str, Any]] = []
    for name, buf, want_shape, want_dt in expected_specs:
        got = tuple(int(x) for x in buf.shape)
        if got != want_shape:
            raise ValueError(
                f"{fn}: workspace.{name} shape {got} != expected {want_shape}"
            )
        if not getattr(buf, "is_cuda", False):
            raise TypeError(f"{fn}: workspace.{name} must be a CUDA tensor")
        got_dt = dtype_name(buf)
        if got_dt != want_dt:
            raise TypeError(f"{fn}: workspace.{name} must have dtype {want_dt}, got {got_dt!r}")
        if hasattr(buf, "is_contiguous") and callable(buf.is_contiguous) and not buf.is_contiguous():
            raise ValueError(f"{fn}: workspace.{name} must be contiguous")
        _tensor_checks._check_writable(f"workspace.{name}", buf, fn)
        if doc_id is not None and _tensor_checks._ranges_overlap(doc_id, buf):
            raise ValueError(f"{fn}: workspace.{name} must not overlap doc_id")
        for prev_name, prev_buf in checked_bufs:
            if _tensor_checks._ranges_overlap(prev_buf, buf):
                raise ValueError(f"{fn}: workspace.{name} must not overlap workspace.{prev_name}")
        checked_bufs.append((name, buf))
        dev_items.append((f"workspace.{name}", buf))
    dev_idx = _tensor_checks._check_same_cuda_device(dev_items, fn)
    _tensor_checks._check_primary_cuda_device(dev_idx, fn)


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
    from ... import _capture, _errors, _tensor_checks
    from ...ptx import dtype_name, resolve_stream, resolve_target

    fn = "build_document_block_mask_gpu"
    if not getattr(doc_id, "is_cuda", False):
        raise TypeError(
            f"{fn}: doc_id must be a CUDA tensor, got {type(doc_id).__name__}"
        )
    dt = dtype_name(doc_id)
    if dt != "int32":
        raise TypeError(f"{fn}: doc_id must have dtype int32, got {dt!r}")
    if hasattr(doc_id, "is_contiguous") and callable(doc_id.is_contiguous) and not doc_id.is_contiguous():
        raise ValueError(f"{fn}: doc_id must be contiguous")

    shp = tuple(int(x) for x in doc_id.shape)
    if len(shp) == 1:
        B, L = 1, shp[0]
    elif len(shp) == 2:
        B, L = shp[0], shp[1]
    else:
        raise ValueError(f"{fn}: doc_id must be 1-D (L,) or 2-D (B, L), got shape {shp}")
    qb = int(q_block_size)
    kb = int(kv_block_size)
    win = int(window)
    nq, nkv = _validate_block_mask_bounds(B, L, qb, kb, win, fn)

    if workspace is None:
        dev_idx = _tensor_checks._check_same_cuda_device([("doc_id", doc_id)], fn)
        _tensor_checks._check_primary_cuda_device(dev_idx, fn)
        if _capture.depth > 0:
            raise _errors.CaptureError(
                "build_document_block_mask_gpu: cannot allocate GpuDocumentBlockMask workspace during "
                "CUDA Graph capture; pre-allocate via allocate_document_block_mask_gpu(...) outside "
                "sleek.cuda.graph(...)."
            )
        eff_stream = resolve_stream(ref=doc_id, stream=stream)
        ws = allocate_document_block_mask_gpu(
            B,
            L,
            q_block_size=qb,
            kv_block_size=kb,
            causal=bool(causal),
            window=win,
            ref=doc_id,
            stream=eff_stream,
        )
        stream_ref = doc_id
    else:
        if not isinstance(workspace, GpuDocumentBlockMask):
            raise TypeError(
                f"{fn}: workspace must be a GpuDocumentBlockMask, got {type(workspace).__name__}"
            )
        _validate_workspace_for_build(workspace, B=B, L=L, qb=qb, kb=kb, doc_id=doc_id)
        ws = workspace
        stream_ref = _tensor_checks._pick_stream_ref(
            [
                ("doc_id", doc_id),
                ("kv_num_blocks", ws.kv_num_blocks),
                ("kv_indices", ws.kv_indices),
                ("q_num_blocks", ws.q_num_blocks),
                ("q_indices", ws.q_indices),
                ("q_sem_ranks", ws.q_sem_ranks),
                ("block_state", ws.block_state),
                ("rank_grid", ws.rank_grid),
            ]
        )
        eff_stream = resolve_stream(ref=stream_ref, stream=stream)

    eff_target = _normalize_target(str(resolve_target(target, fallback="sm_100f")))
    k_state, k_fwd, k_rank, k_bwd = _get_doc_block_mask_launchers(eff_target)

    out_bufs = (
        ws.block_state,
        ws.kv_num_blocks,
        ws.kv_indices,
        ws.rank_grid,
        ws.q_num_blocks,
        ws.q_indices,
        ws.q_sem_ranks,
    )
    if _capture.depth:
        _capture.keep(
            k_state._cobj,
            k_fwd._cobj,
            k_rank._cobj,
            k_bwd._cobj,
            doc_id,
            *out_bufs,
        )

    doc_ptr = int(doc_id.data_ptr())
    st_ptr = int(ws.block_state.data_ptr())
    rk_ptr = int(ws.rank_grid.data_ptr())

    with _tensor_checks._allocation_stream(stream_ref, eff_stream) as foreign_ext:
        sh = _resolve_stream_handle(None, eff_stream)
        # Kernel 1: tile classification (128-thread CTA per (b, qb, kb))
        k_state.launch(sh, doc_ptr, st_ptr, L, qb, kb, nq, nkv, 1 if causal else 0, win, B)

        # Kernel 2: forward CSR (kv_num_blocks, kv_indices)
        k_fwd.launch(sh, st_ptr, int(ws.kv_num_blocks.data_ptr()), int(ws.kv_indices.data_ptr()), nq, nkv, B)

        # Kernel 3: backward exclusive prefix rank grid
        k_rank.launch(sh, st_ptr, rk_ptr, nq, nkv, B)

        # Kernel 4: backward CSR + deterministic semaphore ranks (q_num_blocks, q_indices, q_sem_ranks)
        k_bwd.launch(
            sh,
            st_ptr,
            rk_ptr,
            int(ws.q_num_blocks.data_ptr()),
            int(ws.q_indices.data_ptr()),
            int(ws.q_sem_ranks.data_ptr()),
            nq,
            nkv,
            B,
        )

        _tensor_checks._record_foreign_stream(doc_id, foreign_ext)
        for buf in out_bufs:
            _tensor_checks._bump_version(buf)
            _tensor_checks._record_foreign_stream(buf, foreign_ext)

    ws.doc_id = doc_id
    ws.doc_causal = bool(causal)
    ws.doc_window = win
    ws.mask_mod = _make_doc_mask_mod(bool(causal), win)
    ws._sync_cached_block_mask()
    return ws


__all__ = [
    "DOC_BLOCK_MASK_KERNELS",
    "GpuDocumentBlockMask",
    "allocate_document_block_mask_gpu",
    "build_document_block_mask_gpu",
    "precompile_document_block_mask_gpu",
]
