# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CuTe DSL AOT Deterministic Atomic-Free Ragged Segment & Batched Row Primitives.

Provides zero-host-sync, zero-``atomicAdd``, ``CUDAGraph``-safe primitives for variable-rate
segmented compaction and expansion:

  - ``prefix_chunk_indices``: single-kernel deterministic per-batch scan converting a binary
    ``boundary_mask: int32[B, L]`` (with optional ``doc_id: int32[B, L]``) into:
      * ``chunk_idx: int32[B, L]`` (0-based owning chunk, or ``-1`` if masked / unstarted)
      * ``chunk_starts: int32[B, M_cap]`` (inclusive token start, ``0`` for inactive tail)
      * ``chunk_ends: int32[B, M_cap]`` (exclusive token end, ``0`` for inactive tail)
      * ``chunk_counts: int32[B]`` (active chunk count ``M_b <= M_cap``)
      * ``chunk_doc_id: int32[B, M_cap]`` (document ID for active chunks, ``-1`` for inactive tail)
      * ``selected_positions: int32[B, M_cap]`` (start position per chunk, ``-1`` for inactive tail)
  - ``segment_broadcast``: gathers ``out[b, t, d] = src[b, idx[b, t], d]`` (or ``0.0`` if OOB).
  - ``segment_reduce_add``: exact deterministic backward adjoint of ``segment_broadcast`` looping
    over ``[chunk_starts[b, j], chunk_ends[b, j])`` in FP32 with ZERO float atomics.
  - ``gather_rows_batched`` / ``scatter_rows_batched``: batched ``[B, L, D] <-> [B, M_cap, D]``
    compaction/expansion using ``selected_positions`` and ``chunk_counts`` (zero float atomics).

Overflow rule (deterministic, zero OOB):
  When a contiguous unmasked document produces more boundaries than ``M_cap`` while already inside
  chunk ``M_cap - 1``, excess boundary flags in that same document are treated as ``0`` so those
  tokens remain attached to chunk ``M_cap - 1`` (extending ``chunk_ends[b, M_cap - 1]``). Across a
  ``doc_id < 0`` mask gap or a new document after ``chunk_counts[b] == M_cap``, previous chunks
  close cleanly and further tokens receive ``chunk_idx = -1``. This guarantees:
    1. ``0 <= chunk_counts[b] <= M_cap`` and ``chunk_idx[b, t] in {-1} U [0, chunk_counts[b])``;
    2. Strict document isolation (no chunk ever spans two distinct ``doc_id``s or a ``< 0`` gap);
    3. Exact partition ``{t : chunk_idx[b, t] == j} == range(chunk_starts[b, j], chunk_ends[b, j])``
       so ``<segment_broadcast(src, chunk_idx), dy> == <src, segment_reduce_add(dy, ...)>`` holds
       identically.
"""
from __future__ import annotations

import ctypes
import functools
from typing import Any, NamedTuple

import numpy as np

from .. import _capture
from .._aot import (
    ScalarAotLauncher,
    compile_cute_factory_aot,
    dsl_ptx_for,
    load_aot_cobject,
    precompile_cute_factories,
    resolve_stream_handle,
)
from .._errors import CaptureError
from .._tensor_checks import (
    _allocation_stream as _allocation_stream,
    _bump_version as _bump_version,
    _check_cuda_tensor as _check_cuda_tensor,
    _check_not_capturing as _check_not_capturing_shared,
    _check_primary_cuda_device as _check_primary_cuda_device,
    _check_same_cuda_device as _check_same_cuda_device,
    _check_writable as _check_writable,
    _cuda_device_index as _cuda_device_index,
    _pick_stream_ref as _pick_stream_ref,
    _ranges_overlap as _ranges_overlap,
    _record_foreign_stream as _record_foreign_stream,
    _tensor_byte_range as _tensor_byte_range,
)
from ..ptx import (
    alloc_like,
    dtype_name,
    resolve_stream,
    resolve_target,
)

__all__ = [
    "ChunkIndices",
    "gather_rows_batched",
    "gather_rows_batched_numpy",
    "precompile_prefix_chunk_indices",
    "precompile_segment_kernels",
    "prefix_chunk_indices",
    "prefix_chunk_indices_numpy",
    "scatter_rows_batched",
    "scatter_rows_batched_numpy",
    "segment_broadcast",
    "segment_broadcast_numpy",
    "segment_reduce_add",
    "segment_reduce_add_numpy",
]

_FP32_OR_BF16 = ("float32", "bfloat16", "float16")
_CTA_D = 128
_MAX_GRID_X = (1 << 31) - 1
_MAX_I32 = (1 << 31) - 1


class ChunkIndices(NamedTuple):
    """Deterministic ragged chunk index metadata returned by ``prefix_chunk_indices``."""

    chunk_idx: Any
    chunk_starts: Any
    chunk_ends: Any
    chunk_counts: Any
    chunk_doc_id: Any
    selected_positions: Any

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            if key in self._fields:
                return getattr(self, key)
            raise KeyError(key)
        return tuple.__getitem__(self, key)

    def keys(self) -> tuple[str, ...]:
        return self._fields


def _validate_target(target: str) -> str:
    tgt = str(target).strip()
    if not tgt:
        raise ValueError("target must be a non-empty SM architecture string")
    return tgt


def _validate_f32_or_bf16(dt: Any, name: str, fn_name: str) -> str:
    norm = dtype_name(dt)
    if norm not in _FP32_OR_BF16:
        raise TypeError(f"{fn_name}: {name} must be float32, bfloat16, or float16, got {norm}")
    return norm


def _require_pos_int(val: Any, name: str, fn_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{fn_name}: {name} must be an integer, got {type(val).__name__} ({val!r})")
    iv = int(val)
    if iv <= 0 or iv > _MAX_I32:
        raise ValueError(f"{fn_name}: {name} must be in [1, {_MAX_I32}], got {iv}")
    return iv


def _validate_grid_x(grid_x: int, stage: str, fn_name: str) -> None:
    if grid_x <= 0 or grid_x > _MAX_GRID_X:
        raise ValueError(
            f"{fn_name}: {stage} launch gridDim.x={grid_x} exceeds CUDA limit {_MAX_GRID_X}"
        )


def _check_not_capturing(fn_name: str, what: str) -> None:
    _check_not_capturing_shared(
        f"sleek.algorithms.{fn_name}",
        what,
        hint="pre-allocate all outputs outside sleek.cuda.graph(...)",
    )


def _elem_bytes(dt: str) -> int:
    return 4 if dt == "float32" else 2


# ---------------------------------------------------------------------------
# 1. Layer-2 CuTe DSL AOT Compilation & Launchers (0 B spills, 0 float atomics)
# ---------------------------------------------------------------------------


def _compile_prefix_chunk_aot(target: str):
    tgt = _validate_target(target)
    return compile_cute_factory_aot(
        "sleek.algorithms._segment_cute",
        "make_prefix_chunk_indices_kernel",
        target=tgt,
        name="prefix_chunk_indices",
    )


def _compile_segment_broadcast_aot(target: str, dtype: str = "float32"):
    tgt = _validate_target(target)
    dt = _validate_f32_or_bf16(dtype, "dtype", "segment_broadcast")
    eb = _elem_bytes(dt)
    return compile_cute_factory_aot(
        "sleek.algorithms._segment_cute",
        "make_segment_broadcast_kernel",
        factory_kwargs={"elem_bytes": eb},
        target=tgt,
        name=f"segment_broadcast_b{eb * 8}",
    )


def _compile_segment_reduce_add_aot(target: str, dtype: str = "float32", out_dtype: str | None = None):
    tgt = _validate_target(target)
    dy_dt = _validate_f32_or_bf16(dtype, "dtype", "segment_reduce_add")
    o_dt = _validate_f32_or_bf16(dtype if out_dtype is None else out_dtype, "out_dtype", "segment_reduce_add")
    return compile_cute_factory_aot(
        "sleek.algorithms._segment_cute",
        "make_segment_reduce_add_kernel",
        factory_kwargs={"dtype": dy_dt, "out_dtype": o_dt},
        target=tgt,
        name=f"segment_reduce_add_{dy_dt}_{o_dt}",
    )


def _compile_gather_batched_aot(target: str, dtype: str = "float32"):
    tgt = _validate_target(target)
    dt = _validate_f32_or_bf16(dtype, "dtype", "gather_rows_batched")
    eb = _elem_bytes(dt)
    return compile_cute_factory_aot(
        "sleek.algorithms._segment_cute",
        "make_gather_rows_batched_kernel",
        factory_kwargs={"elem_bytes": eb},
        target=tgt,
        name=f"gather_rows_batched_b{eb * 8}",
    )


def _compile_scatter_batched_aot(target: str, dtype: str = "float32", accumulate: bool = False):
    tgt = _validate_target(target)
    dt = _validate_f32_or_bf16(dtype, "dtype", "scatter_rows_batched")
    acc = bool(accumulate)
    if not acc:
        eff_dt = "float32" if _elem_bytes(dt) == 4 else "bfloat16"
        kname = f"scatter_rows_batched_set_b{_elem_bytes(dt) * 8}"
    else:
        eff_dt = dt
        kname = f"scatter_rows_batched_acc_{dt}"
    return compile_cute_factory_aot(
        "sleek.algorithms._segment_cute",
        "make_scatter_rows_batched_kernel",
        factory_kwargs={"dtype": eff_dt, "accumulate": acc},
        target=tgt,
        name=kname,
    )


# Internal DSL-PTX helpers (for internal autograd precompile/plan lowering; not re-exported publicly).
def prefix_chunk_indices_ptx(target: str, *, force_first: bool = True) -> str:
    _ = force_first
    return dsl_ptx_for(_compile_prefix_chunk_aot(target))


def segment_broadcast_ptx(target: str, *, dtype: str = "float32") -> str:
    return dsl_ptx_for(_compile_segment_broadcast_aot(target, dtype=dtype))


def segment_reduce_add_ptx(
    target: str,
    *,
    dtype: str = "float32",
    out_dtype: str | None = None,
) -> str:
    return dsl_ptx_for(_compile_segment_reduce_add_aot(target, dtype=dtype, out_dtype=out_dtype))


def gather_rows_batched_ptx(target: str, *, dtype: str = "float32") -> str:
    return dsl_ptx_for(_compile_gather_batched_aot(target, dtype=dtype))


def scatter_rows_batched_ptx(
    target: str,
    *,
    dtype: str = "float32",
    accumulate: bool = False,
) -> str:
    return dsl_ptx_for(_compile_scatter_batched_aot(target, dtype=dtype, accumulate=accumulate))


def precompile_prefix_chunk_indices(target: str | None = None):
    """CPU-AOT precompile the single dynamic ``prefix_chunk_indices`` CuTe kernel."""
    eff_target = str(resolve_target(target))
    return _compile_prefix_chunk_aot(eff_target)


def precompile_segment_kernels(
    target: str | None = None,
    *,
    dtypes: tuple[str, ...] = ("float32", "bfloat16", "float16"),
    max_workers: int | None = None,
):
    """CPU-AOT precompile all segment & batched row CuTe kernels for ``target``."""
    eff_target = str(resolve_target(target))
    specs: list[dict[str, Any]] = [
        {
            "mod_name": "sleek.algorithms._segment_cute",
            "qualname": "make_prefix_chunk_indices_kernel",
            "factory_kwargs": {},
            "target": eff_target,
            "name": "prefix_chunk_indices",
        }
    ]
    seen_eb: set[int] = set()
    for dt in dtypes:
        _validate_f32_or_bf16(dt, "dtype", "precompile_segment_kernels")
        eb = _elem_bytes(dt)
        if eb not in seen_eb:
            seen_eb.add(eb)
            specs.append(
                {
                    "mod_name": "sleek.algorithms._segment_cute",
                    "qualname": "make_segment_broadcast_kernel",
                    "factory_kwargs": {"elem_bytes": eb},
                    "target": eff_target,
                    "name": f"segment_broadcast_b{eb * 8}",
                }
            )
            specs.append(
                {
                    "mod_name": "sleek.algorithms._segment_cute",
                    "qualname": "make_gather_rows_batched_kernel",
                    "factory_kwargs": {"elem_bytes": eb},
                    "target": eff_target,
                    "name": f"gather_rows_batched_b{eb * 8}",
                }
            )
            specs.append(
                {
                    "mod_name": "sleek.algorithms._segment_cute",
                    "qualname": "make_scatter_rows_batched_kernel",
                    "factory_kwargs": {"dtype": ("float32" if eb == 4 else "bfloat16"), "accumulate": False},
                    "target": eff_target,
                    "name": f"scatter_rows_batched_set_b{eb * 8}",
                }
            )
        specs.append(
            {
                "mod_name": "sleek.algorithms._segment_cute",
                "qualname": "make_scatter_rows_batched_kernel",
                "factory_kwargs": {"dtype": dt, "accumulate": True},
                "target": eff_target,
                "name": f"scatter_rows_batched_acc_{dt}",
            }
        )
        for out_dt in dtypes:
            specs.append(
                {
                    "mod_name": "sleek.algorithms._segment_cute",
                    "qualname": "make_segment_reduce_add_kernel",
                    "factory_kwargs": {"dtype": dt, "out_dtype": out_dt},
                    "target": eff_target,
                    "name": f"segment_reduce_add_{dt}_{out_dt}",
                }
            )
    return precompile_cute_factories(specs, max_workers=max_workers)


# ---------------------------------------------------------------------------
# 2. Cached CuTe AOT Launchers
# ---------------------------------------------------------------------------


def _check_kernel_warm(fn_name: str, what: str) -> None:
    if _capture.depth > 0:
        raise CaptureError(
            f"sleek.algorithms.{fn_name}: {what} was not warmed before CUDA Graph capture; "
            "warm up outside sleek.cuda.graph(...) first."
        )


@functools.lru_cache(maxsize=None)
def _get_prefix_chunk_kernel(target: str, force_first: bool = True) -> ScalarAotLauncher:
    _ = force_first
    _check_kernel_warm("prefix_chunk_indices", "prefix_chunk kernel")
    art = _compile_prefix_chunk_aot(target)
    cobj = load_aot_cobject(art)
    return ScalarAotLauncher(
        cobj,
        (
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ),
        name=art.name,
    )


@functools.lru_cache(maxsize=None)
def _get_segment_broadcast_kernel(target: str, dtype: str) -> ScalarAotLauncher:
    _check_kernel_warm("segment_broadcast", "segment_broadcast kernel")
    art = _compile_segment_broadcast_aot(target, dtype=dtype)
    cobj = load_aot_cobject(art)
    return ScalarAotLauncher(
        cobj,
        (
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ),
        name=art.name,
    )


@functools.lru_cache(maxsize=None)
def _get_segment_reduce_add_kernel(target: str, dtype: str, out_dtype: str) -> ScalarAotLauncher:
    _check_kernel_warm("segment_reduce_add", "segment_reduce_add kernel")
    art = _compile_segment_reduce_add_aot(target, dtype=dtype, out_dtype=out_dtype)
    cobj = load_aot_cobject(art)
    return ScalarAotLauncher(
        cobj,
        (
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ),
        name=art.name,
    )


@functools.lru_cache(maxsize=None)
def _get_gather_batched_kernel(target: str, dtype: str) -> ScalarAotLauncher:
    _check_kernel_warm("gather_rows_batched", "gather_rows_batched kernel")
    art = _compile_gather_batched_aot(target, dtype=dtype)
    cobj = load_aot_cobject(art)
    return ScalarAotLauncher(
        cobj,
        (
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ),
        name=art.name,
    )


@functools.lru_cache(maxsize=None)
def _get_scatter_batched_kernel(target: str, dtype: str, accumulate: bool) -> ScalarAotLauncher:
    _check_kernel_warm("scatter_rows_batched", "scatter_rows_batched kernel")
    art = _compile_scatter_batched_aot(target, dtype=dtype, accumulate=bool(accumulate))
    cobj = load_aot_cobject(art)
    return ScalarAotLauncher(
        cobj,
        (
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ),
        name=art.name,
    )


# ---------------------------------------------------------------------------
# 3. Public Runtime Entry Points (CUDAGraph-Safe, Zero Host Sync)
# ---------------------------------------------------------------------------


def prefix_chunk_indices(
    boundary_mask: Any,
    *,
    doc_id: Any = None,
    max_chunks: int | None = None,
    force_first: bool = True,
    chunk_idx: Any = None,
    chunk_starts: Any = None,
    chunk_ends: Any = None,
    chunk_counts: Any = None,
    chunk_doc_id: Any = None,
    selected_positions: Any = None,
    stream: Any = None,
    target: str | None = None,
) -> ChunkIndices:
    """Compute ragged per-batch chunk indices and segment metadata in one CuTe DSL Layer-2 AOT kernel."""
    fn = "prefix_chunk_indices"
    if len(boundary_mask.shape) != 2:
        raise ValueError(f"{fn}: boundary_mask must be 2-D [B, L], got {tuple(boundary_mask.shape)}")
    B = _require_pos_int(boundary_mask.shape[0], "B", fn)
    L = _require_pos_int(boundary_mask.shape[1], "L", fn)
    _check_cuda_tensor("boundary_mask", boundary_mask, ("int32",), fn)

    inputs: list[tuple[str, Any]] = [("boundary_mask", boundary_mask)]
    if doc_id is not None:
        _check_cuda_tensor("doc_id", doc_id, ("int32",), fn)
        if tuple(int(v) for v in doc_id.shape) != (B, L):
            raise ValueError(f"{fn}: doc_id must have shape {(B, L)}, got {tuple(doc_id.shape)}")
        inputs.append(("doc_id", doc_id))

    if max_chunks is not None:
        M_cap = _require_pos_int(max_chunks, "max_chunks", fn)
    else:
        inferred: int | None = None
        for pre in (chunk_starts, chunk_ends, chunk_doc_id, selected_positions):
            if pre is not None and len(pre.shape) == 2:
                inferred = int(pre.shape[1])
                break
        M_cap = _require_pos_int(L if inferred is None else inferred, "max_chunks", fn)
    if M_cap > _MAX_I32 - 31:
        raise ValueError(
            f"{fn}: max_chunks={M_cap} exceeds signed int32 warp-stride limit ({_MAX_I32 - 31})"
        )

    out_specs = (
        ("chunk_idx", chunk_idx, (B, L)),
        ("chunk_starts", chunk_starts, (B, M_cap)),
        ("chunk_ends", chunk_ends, (B, M_cap)),
        ("chunk_counts", chunk_counts, (B,)),
        ("chunk_doc_id", chunk_doc_id, (B, M_cap)),
        ("selected_positions", selected_positions, (B, M_cap)),
    )

    all_bufs: list[tuple[str, Any]] = list(inputs)
    for name, buf, want_shape in out_specs:
        if buf is not None:
            _check_cuda_tensor(name, buf, ("int32",), fn)
            _check_writable(name, buf, fn)
            if tuple(int(v) for v in buf.shape) != want_shape:
                raise ValueError(f"{fn}: {name} must have shape {want_shape}, got {tuple(buf.shape)}")
            all_bufs.append((name, buf))

    dev_idx = _check_same_cuda_device(all_bufs, fn)
    _check_primary_cuda_device(dev_idx, fn)

    stream_ref = _pick_stream_ref(all_bufs)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    eff_target = str(resolve_target(target))
    _validate_grid_x(B, "prefix_chunk_indices", fn)

    resolved: list[tuple[str, Any]] = []
    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        for name, buf, want_shape in out_specs:
            if buf is None:
                _check_not_capturing(fn, f"{name} tensor")
                buf = alloc_like(stream_ref, want_shape, dtype="int32")
            resolved.append((name, buf))

        for i in range(len(resolved)):
            o_name, o_buf = resolved[i]
            for j in range(i + 1, len(resolved)):
                if _ranges_overlap(o_buf, resolved[j][1]):
                    raise ValueError(f"{fn}: {o_name} and {resolved[j][0]} must not overlap")
            for in_name, in_buf in inputs:
                if _ranges_overlap(o_buf, in_buf):
                    raise ValueError(f"{fn}: {o_name} must not overlap {in_name}")

        c_idx, c_starts, c_ends, c_counts, c_doc, c_spos = (buf for _, buf in resolved)
        launcher = _get_prefix_chunk_kernel(eff_target, bool(force_first))
        sh = resolve_stream_handle(ref=None, stream=eff_stream)
        launcher.launch(
            sh,
            int(boundary_mask.data_ptr()),
            0 if doc_id is None else int(doc_id.data_ptr()),
            int(c_idx.data_ptr()),
            int(c_starts.data_ptr()),
            int(c_ends.data_ptr()),
            int(c_counts.data_ptr()),
            int(c_doc.data_ptr()),
            int(c_spos.data_ptr()),
            int(L),
            int(M_cap),
            1 if force_first else 0,
            int(B),
            keep_tensors=(boundary_mask, doc_id, c_idx, c_starts, c_ends, c_counts, c_doc, c_spos),
        )
        for _, o_buf in resolved:
            _bump_version(o_buf)
            _record_foreign_stream(o_buf, foreign_ext)
        if foreign_ext is not None:
            for _, in_buf in inputs:
                _record_foreign_stream(in_buf, foreign_ext)

    return ChunkIndices(
        chunk_idx=c_idx,
        chunk_starts=c_starts,
        chunk_ends=c_ends,
        chunk_counts=c_counts,
        chunk_doc_id=c_doc,
        selected_positions=c_spos,
    )


def segment_broadcast(
    src: Any,
    idx: Any,
    *,
    out: Any = None,
    stream: Any = None,
    target: str | None = None,
):
    """Broadcast chunk features ``src[B, M_cap, D]`` to token positions via ``idx[B, L]`` (OOB -> 0)."""
    fn = "segment_broadcast"
    if len(src.shape) != 3:
        raise ValueError(f"{fn}: src must be 3-D [B, M_cap, D], got {tuple(src.shape)}")
    if len(idx.shape) != 2:
        raise ValueError(f"{fn}: idx must be 2-D [B, L], got {tuple(idx.shape)}")
    B = _require_pos_int(src.shape[0], "B", fn)
    M_cap = _require_pos_int(src.shape[1], "M_cap", fn)
    D = _require_pos_int(src.shape[2], "D", fn)
    if int(idx.shape[0]) != B:
        raise ValueError(f"{fn}: idx batch size {idx.shape[0]} != src batch size {B}")
    L = _require_pos_int(idx.shape[1], "L", fn)

    src_dt = _check_cuda_tensor("src", src, _FP32_OR_BF16, fn)
    _check_cuda_tensor("idx", idx, ("int32",), fn)
    inputs: list[tuple[str, Any]] = [("src", src), ("idx", idx)]
    all_bufs: list[tuple[str, Any]] = list(inputs)
    if out is not None:
        out_dt = _check_cuda_tensor("out", out, _FP32_OR_BF16, fn)
        _check_writable("out", out, fn)
        if out_dt != src_dt or tuple(int(v) for v in out.shape) != (B, L, D):
            raise ValueError(
                f"{fn}: out shape/dtype {(tuple(out.shape), out_dt)} != expected {((B, L, D), src_dt)}"
            )
        all_bufs.append(("out", out))
    dev_idx = _check_same_cuda_device(all_bufs, fn)
    _check_primary_cuda_device(dev_idx, fn)
    if out is not None and (_ranges_overlap(src, out) or _ranges_overlap(idx, out)):
        raise ValueError(f"{fn}: out must not overlap src or idx")

    stream_ref = _pick_stream_ref(all_bufs)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    eff_target = str(resolve_target(target))

    n_d_tiles = (D + _CTA_D - 1) // _CTA_D
    grid_x = B * L * n_d_tiles
    _validate_grid_x(grid_x, "segment_broadcast", fn)

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if out is None:
            _check_not_capturing(fn, "output tensor")
            out = alloc_like(stream_ref, (B, L, D), dtype=src_dt)

        launcher = _get_segment_broadcast_kernel(eff_target, src_dt)
        sh = resolve_stream_handle(ref=None, stream=eff_stream)
        launcher.launch(
            sh,
            int(src.data_ptr()),
            int(idx.data_ptr()),
            int(out.data_ptr()),
            int(L),
            int(M_cap),
            int(D),
            int(n_d_tiles),
            int(grid_x),
            keep_tensors=(src, idx, out),
        )
        _bump_version(out)
        if foreign_ext is not None:
            _record_foreign_stream(out, foreign_ext)
            for _, in_buf in inputs:
                _record_foreign_stream(in_buf, foreign_ext)

    return out


def segment_reduce_add(
    dy: Any,
    chunk_starts: Any,
    chunk_ends: Any,
    chunk_counts: Any,
    *,
    out: Any = None,
    max_chunks: int | None = None,
    stream: Any = None,
    target: str | None = None,
):
    """Deterministic zero-atomic backward adjoint of ``segment_broadcast``: sums ``dy[b, s:e, d]``."""
    fn = "segment_reduce_add"
    if len(dy.shape) != 3:
        raise ValueError(f"{fn}: dy must be 3-D [B, L, D], got {tuple(dy.shape)}")
    if len(chunk_starts.shape) != 2 or len(chunk_ends.shape) != 2:
        raise ValueError(
            f"{fn}: chunk_starts and chunk_ends must be 2-D [B, M_cap], "
            f"got {tuple(chunk_starts.shape)} and {tuple(chunk_ends.shape)}"
        )
    B = _require_pos_int(dy.shape[0], "B", fn)
    L = _require_pos_int(dy.shape[1], "L", fn)
    D = _require_pos_int(dy.shape[2], "D", fn)
    M_cap = _require_pos_int(chunk_starts.shape[1], "M_cap", fn)
    if max_chunks is not None and _require_pos_int(max_chunks, "max_chunks", fn) != M_cap:
        raise ValueError(f"{fn}: max_chunks={max_chunks} != chunk_starts.shape[1]={M_cap}")
    if tuple(int(v) for v in chunk_starts.shape) != (B, M_cap):
        raise ValueError(f"{fn}: chunk_starts must have shape {(B, M_cap)}, got {tuple(chunk_starts.shape)}")
    if tuple(int(v) for v in chunk_ends.shape) != (B, M_cap):
        raise ValueError(f"{fn}: chunk_ends must have shape {(B, M_cap)}, got {tuple(chunk_ends.shape)}")
    if tuple(int(v) for v in chunk_counts.shape) != (B,):
        raise ValueError(f"{fn}: chunk_counts must have shape {(B,)}, got {tuple(chunk_counts.shape)}")

    dy_dt = _check_cuda_tensor("dy", dy, _FP32_OR_BF16, fn)
    _check_cuda_tensor("chunk_starts", chunk_starts, ("int32",), fn)
    _check_cuda_tensor("chunk_ends", chunk_ends, ("int32",), fn)
    _check_cuda_tensor("chunk_counts", chunk_counts, ("int32",), fn)

    inputs: list[tuple[str, Any]] = [
        ("dy", dy),
        ("chunk_starts", chunk_starts),
        ("chunk_ends", chunk_ends),
        ("chunk_counts", chunk_counts),
    ]
    all_bufs: list[tuple[str, Any]] = list(inputs)
    out_dt = dy_dt
    if out is not None:
        out_dt = _check_cuda_tensor("out", out, _FP32_OR_BF16, fn)
        _check_writable("out", out, fn)
        if tuple(int(v) for v in out.shape) != (B, M_cap, D):
            raise ValueError(f"{fn}: out must have shape {(B, M_cap, D)}, got {tuple(out.shape)}")
        all_bufs.append(("out", out))
    dev_idx = _check_same_cuda_device(all_bufs, fn)
    _check_primary_cuda_device(dev_idx, fn)
    if out is not None:
        for in_name, in_buf in inputs:
            if _ranges_overlap(out, in_buf):
                raise ValueError(f"{fn}: out must not overlap {in_name}")

    stream_ref = _pick_stream_ref(all_bufs)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    eff_target = str(resolve_target(target))

    n_d_tiles = (D + _CTA_D - 1) // _CTA_D
    grid_x = B * M_cap * n_d_tiles
    _validate_grid_x(grid_x, "segment_reduce_add", fn)

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if out is None:
            _check_not_capturing(fn, "output tensor")
            out = alloc_like(stream_ref, (B, M_cap, D), dtype=dy_dt)

        launcher = _get_segment_reduce_add_kernel(eff_target, dy_dt, out_dt)
        sh = resolve_stream_handle(ref=None, stream=eff_stream)
        launcher.launch(
            sh,
            int(dy.data_ptr()),
            int(chunk_starts.data_ptr()),
            int(chunk_ends.data_ptr()),
            int(chunk_counts.data_ptr()),
            int(out.data_ptr()),
            int(L),
            int(M_cap),
            int(D),
            int(n_d_tiles),
            int(grid_x),
            keep_tensors=(dy, chunk_starts, chunk_ends, chunk_counts, out),
        )
        _bump_version(out)
        if foreign_ext is not None:
            _record_foreign_stream(out, foreign_ext)
            for _, in_buf in inputs:
                _record_foreign_stream(in_buf, foreign_ext)

    return out


def gather_rows_batched(
    x: Any,
    positions: Any,
    counts: Any,
    *,
    out: Any = None,
    stream: Any = None,
    target: str | None = None,
):
    """Batched CUDAGraph-safe ragged gather ``out[b, j, d] = x[b, positions[b, j], d]`` (inactive -> 0)."""
    fn = "gather_rows_batched"
    if len(x.shape) != 3:
        raise ValueError(f"{fn}: x must be 3-D [B, L, D], got {tuple(x.shape)}")
    if len(positions.shape) != 2:
        raise ValueError(f"{fn}: positions must be 2-D [B, M_cap], got {tuple(positions.shape)}")
    B = _require_pos_int(x.shape[0], "B", fn)
    L = _require_pos_int(x.shape[1], "L", fn)
    D = _require_pos_int(x.shape[2], "D", fn)
    if int(positions.shape[0]) != B:
        raise ValueError(f"{fn}: positions batch size {positions.shape[0]} != x batch size {B}")
    M_cap = _require_pos_int(positions.shape[1], "M_cap", fn)
    if tuple(int(v) for v in counts.shape) != (B,):
        raise ValueError(f"{fn}: counts must have shape {(B,)}, got {tuple(counts.shape)}")

    x_dt = _check_cuda_tensor("x", x, _FP32_OR_BF16, fn)
    _check_cuda_tensor("positions", positions, ("int32",), fn)
    _check_cuda_tensor("counts", counts, ("int32",), fn)

    inputs: list[tuple[str, Any]] = [("x", x), ("positions", positions), ("counts", counts)]
    all_bufs: list[tuple[str, Any]] = list(inputs)
    if out is not None:
        out_dt = _check_cuda_tensor("out", out, _FP32_OR_BF16, fn)
        _check_writable("out", out, fn)
        if out_dt != x_dt or tuple(int(v) for v in out.shape) != (B, M_cap, D):
            raise ValueError(
                f"{fn}: out shape/dtype {(tuple(out.shape), out_dt)} != expected {((B, M_cap, D), x_dt)}"
            )
        all_bufs.append(("out", out))
    dev_idx = _check_same_cuda_device(all_bufs, fn)
    _check_primary_cuda_device(dev_idx, fn)
    if out is not None:
        for in_name, in_buf in inputs:
            if _ranges_overlap(out, in_buf):
                raise ValueError(f"{fn}: out must not overlap {in_name}")

    stream_ref = _pick_stream_ref(all_bufs)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    eff_target = str(resolve_target(target))

    n_d_tiles = (D + _CTA_D - 1) // _CTA_D
    grid_x = B * M_cap * n_d_tiles
    _validate_grid_x(grid_x, "gather_rows_batched", fn)

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if out is None:
            _check_not_capturing(fn, "output tensor")
            out = alloc_like(stream_ref, (B, M_cap, D), dtype=x_dt)

        launcher = _get_gather_batched_kernel(eff_target, x_dt)
        sh = resolve_stream_handle(ref=None, stream=eff_stream)
        launcher.launch(
            sh,
            int(x.data_ptr()),
            int(positions.data_ptr()),
            int(counts.data_ptr()),
            int(out.data_ptr()),
            int(L),
            int(M_cap),
            int(D),
            int(n_d_tiles),
            int(grid_x),
            keep_tensors=(x, positions, counts, out),
        )
        _bump_version(out)
        if foreign_ext is not None:
            _record_foreign_stream(out, foreign_ext)
            for _, in_buf in inputs:
                _record_foreign_stream(in_buf, foreign_ext)

    return out


def scatter_rows_batched(
    src: Any,
    positions: Any,
    counts: Any,
    L: int,
    *,
    out: Any = None,
    dst: Any = None,
    zero_dst: bool = True,
    accumulate: bool = False,
    stream: Any = None,
    target: str | None = None,
):
    """Batched deterministic zero-atomic scatter ``dst[b, positions[b, j], d] = src[b, j, d]``.

    When ``accumulate=False`` and ``zero_dst=True`` (default), zeroes ``dst[B, L, D]`` on-stream
    before scattering unique active positions ``j < counts[b]`` (exact adjoint of ``gather_rows_batched``).
    """
    fn = "scatter_rows_batched"
    if out is not None and dst is not None:
        raise ValueError(f"{fn}: pass at most one of out or dst")
    target_out = out if out is not None else dst

    if len(src.shape) != 3:
        raise ValueError(f"{fn}: src must be 3-D [B, M_cap, D], got {tuple(src.shape)}")
    if len(positions.shape) != 2:
        raise ValueError(f"{fn}: positions must be 2-D [B, M_cap], got {tuple(positions.shape)}")
    B = _require_pos_int(src.shape[0], "B", fn)
    M_cap = _require_pos_int(src.shape[1], "M_cap", fn)
    D = _require_pos_int(src.shape[2], "D", fn)
    L_int = _require_pos_int(L, "L", fn)
    if tuple(int(v) for v in positions.shape) != (B, M_cap):
        raise ValueError(f"{fn}: positions must have shape {(B, M_cap)}, got {tuple(positions.shape)}")
    if tuple(int(v) for v in counts.shape) != (B,):
        raise ValueError(f"{fn}: counts must have shape {(B,)}, got {tuple(counts.shape)}")

    src_dt = _check_cuda_tensor("src", src, _FP32_OR_BF16, fn)
    _check_cuda_tensor("positions", positions, ("int32",), fn)
    _check_cuda_tensor("counts", counts, ("int32",), fn)

    inputs: list[tuple[str, Any]] = [("src", src), ("positions", positions), ("counts", counts)]
    all_bufs: list[tuple[str, Any]] = list(inputs)
    allocated_new = target_out is None
    if not allocated_new:
        out_dt = _check_cuda_tensor("out", target_out, _FP32_OR_BF16, fn)
        _check_writable("out", target_out, fn)
        if out_dt != src_dt or tuple(int(v) for v in target_out.shape) != (B, L_int, D):
            raise ValueError(
                f"{fn}: out shape/dtype {(tuple(target_out.shape), out_dt)} != expected {((B, L_int, D), src_dt)}"
            )
        all_bufs.append(("out", target_out))

    dev_idx = _check_same_cuda_device(all_bufs, fn)
    _check_primary_cuda_device(dev_idx, fn)
    if not allocated_new:
        for in_name, in_buf in inputs:
            if _ranges_overlap(target_out, in_buf):
                raise ValueError(f"{fn}: out must not overlap {in_name}")

    stream_ref = _pick_stream_ref(all_bufs)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    eff_target = str(resolve_target(target))

    n_d_tiles = (D + _CTA_D - 1) // _CTA_D
    grid_x = B * M_cap * n_d_tiles
    _validate_grid_x(grid_x, "scatter_rows_batched", fn)

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if allocated_new:
            _check_not_capturing(fn, "output tensor")
            target_out = alloc_like(stream_ref, (B, L_int, D), dtype=src_dt)

        launcher = _get_scatter_batched_kernel(eff_target, src_dt, bool(accumulate))
        should_zero = allocated_new or (bool(zero_dst) and not bool(accumulate))
        if should_zero:
            with _allocation_stream(target_out, eff_stream):
                target_out.zero_()

        sh = resolve_stream_handle(ref=None, stream=eff_stream)
        launcher.launch(
            sh,
            int(target_out.data_ptr()),
            int(src.data_ptr()),
            int(positions.data_ptr()),
            int(counts.data_ptr()),
            int(L_int),
            int(M_cap),
            int(D),
            int(n_d_tiles),
            int(grid_x),
            keep_tensors=(target_out, src, positions, counts),
        )
        _bump_version(target_out)
        if foreign_ext is not None:
            _record_foreign_stream(target_out, foreign_ext)
            for _, in_buf in inputs:
                _record_foreign_stream(in_buf, foreign_ext)

    return target_out


# ---------------------------------------------------------------------------
# 4. Pure-NumPy CPU Reference Oracles
# ---------------------------------------------------------------------------


def prefix_chunk_indices_numpy(
    boundary_mask: np.ndarray,
    *,
    doc_id: np.ndarray | None = None,
    max_chunks: int | None = None,
    force_first: bool = True,
) -> ChunkIndices:
    """Exact pure-NumPy CPU oracle for ``prefix_chunk_indices``."""
    fn = "prefix_chunk_indices_numpy"
    mask_arr = np.asarray(boundary_mask, dtype=np.int32)
    if mask_arr.ndim != 2:
        raise ValueError(f"{fn}: boundary_mask must be 2-D [B, L], got {mask_arr.shape}")
    B, L = mask_arr.shape
    if B <= 0 or L <= 0:
        raise ValueError(f"{fn}: B and L must be positive, got {(B, L)}")
    M_cap = L if max_chunks is None else _require_pos_int(max_chunks, "max_chunks", fn)

    doc_arr = None if doc_id is None else np.asarray(doc_id, dtype=np.int32)
    if doc_arr is not None and doc_arr.shape != (B, L):
        raise ValueError(f"{fn}: doc_id must have shape {(B, L)}, got {doc_arr.shape}")

    chunk_idx = np.full((B, L), -1, dtype=np.int32)
    chunk_starts = np.zeros((B, M_cap), dtype=np.int32)
    chunk_ends = np.zeros((B, M_cap), dtype=np.int32)
    chunk_counts = np.zeros((B,), dtype=np.int32)
    chunk_doc_id = np.full((B, M_cap), -1, dtype=np.int32)
    selected_positions = np.full((B, M_cap), -1, dtype=np.int32)

    for b in range(B):
        cnt = 0
        cur = -1
        prev_doc = -1
        for t in range(L):
            if doc_arr is not None:
                cur_doc = int(doc_arr[b, t])
                if cur_doc < 0:
                    if cur >= 0:
                        chunk_ends[b, cur] = t
                        cur = -1
                    chunk_idx[b, t] = -1
                    prev_doc = cur_doc
                    continue
                if t == 0 or cur_doc != prev_doc:
                    if cur >= 0:
                        chunk_ends[b, cur] = t
                        cur = -1
            else:
                cur_doc = 0

            want_new = (int(mask_arr[b, t]) != 0) or (bool(force_first) and cur < 0)
            if want_new and cnt < M_cap:
                if cur >= 0:
                    chunk_ends[b, cur] = t
                cur = cnt
                cnt += 1
                chunk_starts[b, cur] = t
                selected_positions[b, cur] = t
                chunk_doc_id[b, cur] = cur_doc

            chunk_idx[b, t] = cur
            prev_doc = cur_doc

        if cur >= 0:
            chunk_ends[b, cur] = L
        chunk_counts[b] = cnt

    return ChunkIndices(
        chunk_idx=chunk_idx,
        chunk_starts=chunk_starts,
        chunk_ends=chunk_ends,
        chunk_counts=chunk_counts,
        chunk_doc_id=chunk_doc_id,
        selected_positions=selected_positions,
    )


def segment_broadcast_numpy(
    src: np.ndarray,
    idx: np.ndarray,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Exact pure-NumPy CPU oracle for ``segment_broadcast``."""
    fn = "segment_broadcast_numpy"
    src_arr = np.asarray(src)
    idx_arr = np.asarray(idx, dtype=np.int64)
    if src_arr.ndim != 3 or idx_arr.ndim != 2:
        raise ValueError(f"{fn}: expected src[B, M_cap, D] and idx[B, L], got {src_arr.shape}, {idx_arr.shape}")
    B, M_cap, D = src_arr.shape
    if idx_arr.shape[0] != B:
        raise ValueError(f"{fn}: batch mismatch src={B}, idx={idx_arr.shape[0]}")
    L = idx_arr.shape[1]
    res = np.zeros((B, L, D), dtype=src_arr.dtype) if out is None else out
    if res.shape != (B, L, D):
        raise ValueError(f"{fn}: out shape {res.shape} != expected {(B, L, D)}")

    for b in range(B):
        for t in range(L):
            j = int(idx_arr[b, t])
            if 0 <= j < M_cap:
                res[b, t, :] = src_arr[b, j, :]
            else:
                res[b, t, :] = 0
    return res


def segment_reduce_add_numpy(
    dy: np.ndarray,
    chunk_starts: np.ndarray,
    chunk_ends: np.ndarray,
    chunk_counts: np.ndarray,
    *,
    out: np.ndarray | None = None,
    max_chunks: int | None = None,
) -> np.ndarray:
    """Exact pure-NumPy CPU oracle for ``segment_reduce_add`` (accumulates in float64 when dy is float64)."""
    fn = "segment_reduce_add_numpy"
    dy_arr = np.asarray(dy)
    cs_arr = np.asarray(chunk_starts, dtype=np.int64)
    ce_arr = np.asarray(chunk_ends, dtype=np.int64)
    cc_arr = np.asarray(chunk_counts, dtype=np.int64)
    if dy_arr.ndim != 3 or cs_arr.ndim != 2 or ce_arr.ndim != 2 or cc_arr.ndim != 1:
        raise ValueError(f"{fn}: invalid ranks dy={dy_arr.shape}, starts={cs_arr.shape}, ends={ce_arr.shape}, counts={cc_arr.shape}")
    B, L, D = dy_arr.shape
    M_cap = cs_arr.shape[1]
    if max_chunks is not None and int(max_chunks) != M_cap:
        raise ValueError(f"{fn}: max_chunks={max_chunks} != chunk_starts.shape[1]={M_cap}")
    if cs_arr.shape != (B, M_cap) or ce_arr.shape != (B, M_cap) or cc_arr.shape != (B,):
        raise ValueError(f"{fn}: shape mismatch for B={B}, M_cap={M_cap}")

    acc_dt = np.float64 if dy_arr.dtype == np.float64 else np.float32
    res = np.zeros((B, M_cap, D), dtype=dy_arr.dtype) if out is None else out
    if res.shape != (B, M_cap, D):
        raise ValueError(f"{fn}: out shape {res.shape} != expected {(B, M_cap, D)}")

    for b in range(B):
        cnt = max(0, min(int(cc_arr[b]), M_cap))
        for j in range(M_cap):
            if j >= cnt:
                res[b, j, :] = 0
                continue
            s = max(0, min(int(cs_arr[b, j]), L))
            e = max(s, min(int(ce_arr[b, j]), L))
            acc = np.zeros((D,), dtype=acc_dt)
            for t in range(s, e):
                acc += dy_arr[b, t, :].astype(acc_dt)
            res[b, j, :] = acc.astype(res.dtype)
    return res


def gather_rows_batched_numpy(
    x: np.ndarray,
    positions: np.ndarray,
    counts: np.ndarray,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Exact pure-NumPy CPU oracle for ``gather_rows_batched``."""
    fn = "gather_rows_batched_numpy"
    x_arr = np.asarray(x)
    pos_arr = np.asarray(positions, dtype=np.int64)
    cnt_arr = np.asarray(counts, dtype=np.int64)
    if x_arr.ndim != 3 or pos_arr.ndim != 2 or cnt_arr.ndim != 1:
        raise ValueError(f"{fn}: invalid ranks x={x_arr.shape}, positions={pos_arr.shape}, counts={cnt_arr.shape}")
    B, L, D = x_arr.shape
    M_cap = pos_arr.shape[1]
    if pos_arr.shape != (B, M_cap) or cnt_arr.shape != (B,):
        raise ValueError(f"{fn}: batch/count shape mismatch")
    res = np.zeros((B, M_cap, D), dtype=x_arr.dtype) if out is None else out
    if res.shape != (B, M_cap, D):
        raise ValueError(f"{fn}: out shape {res.shape} != expected {(B, M_cap, D)}")

    for b in range(B):
        cnt = max(0, min(int(cnt_arr[b]), M_cap))
        for j in range(M_cap):
            if j >= cnt:
                res[b, j, :] = 0
                continue
            p = int(pos_arr[b, j])
            if 0 <= p < L:
                res[b, j, :] = x_arr[b, p, :]
            else:
                res[b, j, :] = 0
    return res


def scatter_rows_batched_numpy(
    src: np.ndarray,
    positions: np.ndarray,
    counts: np.ndarray,
    L: int,
    *,
    out: np.ndarray | None = None,
    zero_dst: bool = True,
    accumulate: bool = False,
) -> np.ndarray:
    """Exact pure-NumPy CPU oracle for ``scatter_rows_batched``."""
    fn = "scatter_rows_batched_numpy"
    src_arr = np.asarray(src)
    pos_arr = np.asarray(positions, dtype=np.int64)
    cnt_arr = np.asarray(counts, dtype=np.int64)
    if src_arr.ndim != 3 or pos_arr.ndim != 2 or cnt_arr.ndim != 1:
        raise ValueError(f"{fn}: invalid ranks src={src_arr.shape}, positions={pos_arr.shape}, counts={cnt_arr.shape}")
    B, M_cap, D = src_arr.shape
    L_int = _require_pos_int(L, "L", fn)
    if pos_arr.shape != (B, M_cap) or cnt_arr.shape != (B,):
        raise ValueError(f"{fn}: batch/count shape mismatch")

    if out is None:
        res = np.zeros((B, L_int, D), dtype=src_arr.dtype)
    else:
        res = out
        if res.shape != (B, L_int, D):
            raise ValueError(f"{fn}: out shape {res.shape} != expected {(B, L_int, D)}")
        if bool(zero_dst) and not bool(accumulate):
            res[...] = 0

    acc_dt = np.float64 if res.dtype == np.float64 else np.float32
    for b in range(B):
        cnt = max(0, min(int(cnt_arr[b]), M_cap))
        for j in range(cnt):
            p = int(pos_arr[b, j])
            if 0 <= p < L_int:
                if accumulate:
                    res[b, p, :] = (res[b, p, :].astype(acc_dt) + src_arr[b, j, :].astype(acc_dt)).astype(res.dtype)
                else:
                    res[b, p, :] = src_arr[b, j, :]
    return res
