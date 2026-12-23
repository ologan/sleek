# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX 8.8/9.5 Deterministic Atomic-Free Ragged Segment & Batched Row Primitives.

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

import contextlib
import sys
from typing import Any, NamedTuple

import numpy as np

from .. import _capture, cuda
from .._errors import CaptureError
from .._hosted_launch import _is_foreign_cuda_tensor
from ..ptx import (
    NativeKernel,
    alloc_like,
    compile_ptx_to_cubin,
    dtype_name,
    emit_ld_elem,
    emit_st_elem,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)

__all__ = [
    "ChunkIndices",
    "gather_rows_batched",
    "gather_rows_batched_numpy",
    "gather_rows_batched_ptx",
    "prefix_chunk_indices",
    "prefix_chunk_indices_numpy",
    "prefix_chunk_indices_ptx",
    "scatter_rows_batched",
    "scatter_rows_batched_numpy",
    "scatter_rows_batched_ptx",
    "segment_broadcast",
    "segment_broadcast_numpy",
    "segment_broadcast_ptx",
    "segment_reduce_add",
    "segment_reduce_add_numpy",
    "segment_reduce_add_ptx",
]

_FP32_OR_BF16 = ("float32", "bfloat16")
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


def _ptx_version(target: str) -> str:
    tgt = str(target).strip()
    if not tgt:
        raise ValueError("target must be a non-empty SM architecture string")
    return "9.5" if tgt.startswith(("sm_107", "sm_110")) else "8.8"


def _validate_target(target: str) -> str:
    tgt = str(target).strip()
    if not tgt:
        raise ValueError("target must be a non-empty SM architecture string")
    return tgt


def _validate_f32_or_bf16(dt: Any, name: str, fn_name: str) -> str:
    norm = dtype_name(dt)
    if norm not in _FP32_OR_BF16:
        raise TypeError(f"{fn_name}: {name} must be float32 or bfloat16, got {norm}")
    return norm


def _elem_shift(dt: str) -> int:
    return 2 if dt == "float32" else 1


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


def _cuda_device_index(t: Any) -> int:
    dev = getattr(t, "device", None)
    is_cuda_attr = getattr(t, "is_cuda", None)
    if is_cuda_attr is False:
        raise TypeError(f"tensor must live on CUDA, got device={dev!r}")
    dev_type = getattr(dev, "type", None)
    if dev_type is not None:
        if dev_type != "cuda":
            raise TypeError(f"tensor must live on CUDA, got device={dev!r}")
        idx = getattr(dev, "index", None)
        if idx is not None:
            return int(idx)
        return int(cuda.current_device()) if cuda.is_available() else 0
    if isinstance(dev, str):
        prefix, sep, idx_s = dev.strip().partition(":")
        if prefix != "cuda":
            raise TypeError(f"tensor must live on CUDA, got device={dev!r}")
        if sep and idx_s:
            return int(idx_s)
        return int(cuda.current_device()) if cuda.is_available() else 0
    if is_cuda_attr is True:
        return int(cuda.current_device()) if cuda.is_available() else 0
    raise TypeError(f"tensor must live on CUDA, got device={dev!r}")


def _check_primary_cuda_device(dev_idx: int, fn_name: str) -> None:
    if cuda.is_available():
        cur_dev = int(cuda.current_device())
        if dev_idx != cur_dev:
            raise ValueError(
                f"{fn_name}: tensors live on cuda:{dev_idx}, "
                f"but Sleek's active primary CUDA device is cuda:{cur_dev}"
            )


def _check_same_cuda_device(items: tuple[tuple[str, Any], ...] | list[tuple[str, Any]], fn_name: str) -> int:
    ref_name: str | None = None
    ref_idx: int | None = None
    for name, t in items:
        if t is None:
            continue
        idx = _cuda_device_index(t)
        if ref_idx is None:
            ref_name = name
            ref_idx = idx
        elif idx != ref_idx:
            raise ValueError(
                f"{fn_name}: all CUDA tensors must live on the same device "
                f"({ref_name} is on cuda:{ref_idx}, {name} is on cuda:{idx})"
            )
    return 0 if ref_idx is None else ref_idx


def _tensor_byte_range(t: Any) -> tuple[int, int]:
    nbytes = int(t.numel()) * int(t.element_size())
    if nbytes <= 0:
        return (0, 0)
    start = int(t.data_ptr())
    return (start, start + nbytes)


def _ranges_overlap(a: Any, b: Any) -> bool:
    a0, a1 = _tensor_byte_range(a)
    b0, b1 = _tensor_byte_range(b)
    if a0 == a1 or b0 == b1:
        return False
    return a0 < b1 and b0 < a1


def _check_writable(name: str, t: Any, fn_name: str) -> None:
    if getattr(t, "_ro", False):
        raise RuntimeError(f"{fn_name}: {name} is read-only and cannot be mutated")


def _bump_version(t: Any) -> None:
    base = getattr(t, "_base", None)
    if base is not None and isinstance(getattr(base, "version", None), int):
        base.version += 1


def _check_cuda_tensor(name: str, t: Any, want_dts: tuple[str, ...], fn_name: str) -> str:
    if not getattr(t, "is_cuda", False):
        raise TypeError(f"{fn_name}: {name} must live on CUDA")
    got_dt = dtype_name(t)
    if got_dt not in want_dts:
        raise TypeError(f"{fn_name}: {name} must have dtype in {want_dts}, got {got_dt}")
    if hasattr(t, "is_contiguous") and not t.is_contiguous():
        raise ValueError(f"{fn_name}: {name} must be contiguous")
    return got_dt


def _pick_stream_ref(items: list[tuple[str, Any]]) -> Any:
    for _, t in items:
        if t is not None and _is_foreign_cuda_tensor(t):
            return t
    for _, t in items:
        if t is not None:
            return t
    return None


@contextlib.contextmanager
def _allocation_stream(alloc_ref: Any, eff_stream: cuda.Stream | None):
    if eff_stream is None:
        yield None
        return
    if _is_foreign_cuda_tensor(alloc_ref):
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            raw_h = int(eff_stream.cuda_stream)
            dev = getattr(alloc_ref, "device", None)
            ext = (
                torch_mod.cuda.ExternalStream(raw_h, device=dev)
                if raw_h != 0
                else torch_mod.cuda.default_stream(dev)
            )
            with torch_mod.cuda.stream(ext):
                yield ext
            return
        yield None
        return
    with cuda.stream(eff_stream):
        yield None


def _record_foreign_stream(buf: Any, foreign_ext: Any) -> None:
    if foreign_ext is not None and buf is not None and hasattr(buf, "record_stream"):
        buf.record_stream(foreign_ext)


def _check_not_capturing(fn_name: str, what: str) -> None:
    if _capture.depth > 0:
        raise CaptureError(
            f"sleek.algorithms.{fn_name}: cannot allocate {what} during CUDA Graph capture; "
            "pre-allocate all outputs outside sleek.cuda.graph(...)"
        )


def _emit_raw_copy(dt: str, src_ptr: str, dst_ptr: str) -> tuple[str, list[str], list[str]]:
    """Return ``(reg_decl, copy_lines, zero_lines)`` for raw bit-exact FP32/BF16 load/store."""
    if dt == "float32":
        return (
            "    .reg .b32 %r_val;",
            [
                f"    ld.global.b32 %r_val, [{src_ptr}];",
                f"    st.global.b32 [{dst_ptr}], %r_val;",
            ],
            [
                "    mov.b32 %r_val, 0;",
                f"    st.global.b32 [{dst_ptr}], %r_val;",
            ],
        )
    return (
        "    .reg .u16 %h_val;",
        [
            f"    ld.global.u16 %h_val, [{src_ptr}];",
            f"    st.global.u16 [{dst_ptr}], %h_val;",
        ],
        [
            "    mov.u16 %h_val, 0;",
            f"    st.global.u16 [{dst_ptr}], %h_val;",
        ],
    )


# ---------------------------------------------------------------------------
# 1. Pure-PTX 8.8 / 9.5 Kernels (0 B spills, 0 float atomics)
# ---------------------------------------------------------------------------


def prefix_chunk_indices_ptx(target: str, *, force_first: bool = True) -> str:
    """Emit pure-PTX 8.8/9.5 zero-spill deterministic ragged chunk index scan kernel.

    Grid: ``(B, 1, 1)``, Block: ``(32, 1, 1)`` (1 warp per batch item).
    Lane 0 scans ``t = 0 .. L - 1`` in registers; all 32 lanes fill inactive tail slots
    ``j = chunk_counts[b] .. M_cap - 1`` in parallel with zero SMEM and zero host sync.
    """
    tgt = _validate_target(target)
    ptx_ver = _ptx_version(tgt)
    ff_tag = "ff1" if force_first else "ff0"
    kname = f"sleek_prefix_chunk_indices_{ff_tag}"

    force_lines = (
        [
            "    setp.lt.s32 %p_noc, %r_cur, 0;",
            "    or.pred %p_want, %p_want, %p_noc;",
        ]
        if force_first
        else []
    )

    lines = [
        f".version {ptx_ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_boundary_mask,",
        "    .param .u64 p_doc_id,",
        "    .param .u64 p_chunk_idx,",
        "    .param .u64 p_chunk_starts,",
        "    .param .u64 p_chunk_ends,",
        "    .param .u64 p_chunk_counts,",
        "    .param .u64 p_chunk_doc_id,",
        "    .param .u64 p_selected_pos,",
        "    .param .u32 p_L,",
        "    .param .u32 p_M_cap",
        ")",
        ".maxntid 32, 1, 1",
        "{",
        "    .reg .pred %p_has_doc, %p_l0, %p_done, %p_masked, %p_t0, %p_dchg;",
        "    .reg .pred %p_open, %p_want, %p_noc, %p_cap, %p_new;",
        "    .reg .u32 %r_b, %r_tid, %r_Lu, %r_Mu;",
        "    .reg .b32 %r_cnt_b;",
        "    .reg .s32 %r_L, %r_M, %r_cnt, %r_cur, %r_prev_doc, %r_t, %r_doc, %r_flag;",
        "    .reg .s32 %r_tid_s, %r_j, %r_zero, %r_neg1;",
        "    .reg .u64 %rd_bl0, %rd_bm0, %rd_off, %rd_ptr;",
        "    .reg .u64 %rd_mask, %rd_doc, %rd_cidx, %rd_starts, %rd_ends, %rd_cdoc, %rd_spos, %rd_ccnt;",
        "",
        "    mov.u32 %r_b, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    ld.param.u32 %r_Lu, [p_L];",
        "    ld.param.u32 %r_Mu, [p_M_cap];",
        "    cvt.s32.u32 %r_L, %r_Lu;",
        "    cvt.s32.u32 %r_M, %r_Mu;",
        "",
        "    mul.wide.u32 %rd_bl0, %r_b, %r_Lu;",
        "    shl.b64 %rd_bl0, %rd_bl0, 2;",
        "    mul.wide.u32 %rd_bm0, %r_b, %r_Mu;",
        "    shl.b64 %rd_bm0, %rd_bm0, 2;",
        "",
        "    ld.param.u64 %rd_mask, [p_boundary_mask];",
        "    add.u64 %rd_mask, %rd_mask, %rd_bl0;",
        "    ld.param.u64 %rd_doc, [p_doc_id];",
        "    setp.ne.u64 %p_has_doc, %rd_doc, 0;",
        "    add.u64 %rd_doc, %rd_doc, %rd_bl0;",
        "    ld.param.u64 %rd_cidx, [p_chunk_idx];",
        "    add.u64 %rd_cidx, %rd_cidx, %rd_bl0;",
        "    ld.param.u64 %rd_starts, [p_chunk_starts];",
        "    add.u64 %rd_starts, %rd_starts, %rd_bm0;",
        "    ld.param.u64 %rd_ends, [p_chunk_ends];",
        "    add.u64 %rd_ends, %rd_ends, %rd_bm0;",
        "    ld.param.u64 %rd_cdoc, [p_chunk_doc_id];",
        "    add.u64 %rd_cdoc, %rd_cdoc, %rd_bm0;",
        "    ld.param.u64 %rd_spos, [p_selected_pos];",
        "    add.u64 %rd_spos, %rd_spos, %rd_bm0;",
        "",
        "    mov.s32 %r_cnt, 0;",
        "    setp.eq.u32 %p_l0, %r_tid, 0;",
        "    @!%p_l0 bra AFTER_SCAN;",
        "",
        "    mov.s32 %r_cur, -1;",
        "    mov.s32 %r_prev_doc, -1;",
        "    mov.s32 %r_t, 0;",
        "",
        "LOOP_SCAN:",
        "    setp.ge.s32 %p_done, %r_t, %r_L;",
        "    @%p_done bra END_SCAN;",
        "",
        "    mov.s32 %r_doc, 0;",
        "    @!%p_has_doc bra AFTER_DOC;",
        "    ld.global.s32 %r_doc, [%rd_doc];",
        "    setp.lt.s32 %p_masked, %r_doc, 0;",
        "    @%p_masked bra HANDLE_MASKED;",
        "    setp.eq.s32 %p_t0, %r_t, 0;",
        "    setp.ne.s32 %p_dchg, %r_doc, %r_prev_doc;",
        "    or.pred %p_dchg, %p_dchg, %p_t0;",
        "    @!%p_dchg bra AFTER_DOC;",
        "    setp.ge.s32 %p_open, %r_cur, 0;",
        "    @!%p_open bra AFTER_DOC;",
        "    cvt.u64.s32 %rd_off, %r_cur;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_ptr, %rd_ends, %rd_off;",
        "    st.global.s32 [%rd_ptr], %r_t;",
        "    mov.s32 %r_cur, -1;",
        "AFTER_DOC:",
        "    ld.global.s32 %r_flag, [%rd_mask];",
        "    setp.ne.s32 %p_want, %r_flag, 0;",
        *force_lines,
        "    setp.lt.s32 %p_cap, %r_cnt, %r_M;",
        "    and.pred %p_new, %p_want, %p_cap;",
        "    @!%p_new bra STORE_IDX;",
        "",
        "    setp.ge.s32 %p_open, %r_cur, 0;",
        "    @!%p_open bra OPEN_CHUNK;",
        "    cvt.u64.s32 %rd_off, %r_cur;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_ptr, %rd_ends, %rd_off;",
        "    st.global.s32 [%rd_ptr], %r_t;",
        "OPEN_CHUNK:",
        "    mov.s32 %r_cur, %r_cnt;",
        "    add.s32 %r_cnt, %r_cnt, 1;",
        "    cvt.u64.s32 %rd_off, %r_cur;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_ptr, %rd_starts, %rd_off;",
        "    st.global.s32 [%rd_ptr], %r_t;",
        "    add.u64 %rd_ptr, %rd_spos, %rd_off;",
        "    st.global.s32 [%rd_ptr], %r_t;",
        "    add.u64 %rd_ptr, %rd_cdoc, %rd_off;",
        "    st.global.s32 [%rd_ptr], %r_doc;",
        "",
        "STORE_IDX:",
        "    st.global.s32 [%rd_cidx], %r_cur;",
        "    mov.s32 %r_prev_doc, %r_doc;",
        "    bra NEXT_T;",
        "",
        "HANDLE_MASKED:",
        "    setp.ge.s32 %p_open, %r_cur, 0;",
        "    @!%p_open bra MASKED_STORE;",
        "    cvt.u64.s32 %rd_off, %r_cur;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_ptr, %rd_ends, %rd_off;",
        "    st.global.s32 [%rd_ptr], %r_t;",
        "    mov.s32 %r_cur, -1;",
        "MASKED_STORE:",
        "    mov.s32 %r_neg1, -1;",
        "    st.global.s32 [%rd_cidx], %r_neg1;",
        "    mov.s32 %r_prev_doc, %r_doc;",
        "",
        "NEXT_T:",
        "    add.u64 %rd_mask, %rd_mask, 4;",
        "    add.u64 %rd_doc, %rd_doc, 4;",
        "    add.u64 %rd_cidx, %rd_cidx, 4;",
        "    add.s32 %r_t, %r_t, 1;",
        "    bra LOOP_SCAN;",
        "",
        "END_SCAN:",
        "    setp.ge.s32 %p_open, %r_cur, 0;",
        "    @!%p_open bra STORE_CNT;",
        "    cvt.u64.s32 %rd_off, %r_cur;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_ptr, %rd_ends, %rd_off;",
        "    st.global.s32 [%rd_ptr], %r_L;",
        "STORE_CNT:",
        "    ld.param.u64 %rd_ccnt, [p_chunk_counts];",
        "    mul.wide.u32 %rd_off, %r_b, 4;",
        "    add.u64 %rd_ptr, %rd_ccnt, %rd_off;",
        "    st.global.s32 [%rd_ptr], %r_cnt;",
        "",
        "AFTER_SCAN:",
        "    bar.warp.sync 0xffffffff;",
        "    mov.b32 %r_cnt_b, %r_cnt;",
        "    shfl.sync.idx.b32 %r_cnt_b, %r_cnt_b, 0, 31, 0xffffffff;",
        "    mov.b32 %r_cnt, %r_cnt_b;",
        "    cvt.s32.u32 %r_tid_s, %r_tid;",
        "    add.s32 %r_j, %r_cnt, %r_tid_s;",
        "    mov.s32 %r_zero, 0;",
        "    mov.s32 %r_neg1, -1;",
        "LOOP_TAIL:",
        "    setp.ge.s32 %p_done, %r_j, %r_M;",
        "    @%p_done bra DONE;",
        "    cvt.u64.s32 %rd_off, %r_j;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_ptr, %rd_starts, %rd_off;",
        "    st.global.s32 [%rd_ptr], %r_zero;",
        "    add.u64 %rd_ptr, %rd_ends, %rd_off;",
        "    st.global.s32 [%rd_ptr], %r_zero;",
        "    add.u64 %rd_ptr, %rd_spos, %rd_off;",
        "    st.global.s32 [%rd_ptr], %r_neg1;",
        "    add.u64 %rd_ptr, %rd_cdoc, %rd_off;",
        "    st.global.s32 [%rd_ptr], %r_neg1;",
        "    add.s32 %r_j, %r_j, 32;",
        "    bra LOOP_TAIL;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return "\n".join(lines)


def segment_broadcast_ptx(target: str, *, dtype: str = "float32") -> str:
    """Emit pure-PTX 8.8/9.5 zero-spill segment broadcast kernel: ``out[b, t, d] = src[b, idx[b, t], d]``.

    Writes ``0.0`` whenever ``idx[b, t] < 0`` or ``idx[b, t] >= M_cap``.
    Grid: ``(B * L * ceil(D / 128), 1, 1)``, Block: ``(128, 1, 1)``.
    """
    tgt = _validate_target(target)
    ptx_ver = _ptx_version(tgt)
    dt = _validate_f32_or_bf16(dtype, "dtype", "segment_broadcast_ptx")
    sh = _elem_shift(dt)
    kname = f"sleek_segment_broadcast_{dt}"
    val_decl, copy_lines, zero_lines = _emit_raw_copy(dt, "%rd_sptr", "%rd_dptr")

    lines = [
        f".version {ptx_ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_src,",
        "    .param .u64 p_idx,",
        "    .param .u64 p_out,",
        "    .param .u32 p_L,",
        "    .param .u32 p_M_cap,",
        "    .param .u32 p_D,",
        "    .param .u32 p_n_d_tiles",
        ")",
        ".maxntid 128, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_neg, %p_hi;",
        "    .reg .u32 %r_cta, %r_ntiles, %r_bt, %r_dtile, %r_b, %r_L, %r_M, %r_D, %r_tid, %r_d, %r_ju;",
        "    .reg .s32 %r_j;",
        "    .reg .u64 %rd_D64, %rd_d64, %rd_bt64, %rd_bj, %rd_off, %rd_idx, %rd_src, %rd_out, %rd_sptr, %rd_dptr;",
        val_decl,
        "",
        "    mov.u32 %r_cta, %ctaid.x;",
        "    ld.param.u32 %r_ntiles, [p_n_d_tiles];",
        "    div.u32 %r_bt, %r_cta, %r_ntiles;",
        "    rem.u32 %r_dtile, %r_cta, %r_ntiles;",
        "    shl.b32 %r_d, %r_dtile, 7;",
        "    mov.u32 %r_tid, %tid.x;",
        "    add.u32 %r_d, %r_d, %r_tid;",
        "    ld.param.u32 %r_D, [p_D];",
        "    setp.ge.u32 %p_oob, %r_d, %r_D;",
        "    @%p_oob bra DONE;",
        "",
        "    cvt.u64.u32 %rd_D64, %r_D;",
        "    cvt.u64.u32 %rd_d64, %r_d;",
        "    cvt.u64.u32 %rd_bt64, %r_bt;",
        "    mad.lo.u64 %rd_off, %rd_bt64, %rd_D64, %rd_d64;",
        f"    shl.b64 %rd_off, %rd_off, {sh};",
        "    ld.param.u64 %rd_out, [p_out];",
        "    add.u64 %rd_dptr, %rd_out, %rd_off;",
        "",
        "    ld.param.u64 %rd_idx, [p_idx];",
        "    shl.b64 %rd_off, %rd_bt64, 2;",
        "    add.u64 %rd_idx, %rd_idx, %rd_off;",
        "    ld.global.s32 %r_j, [%rd_idx];",
        "    setp.lt.s32 %p_neg, %r_j, 0;",
        "    @%p_neg bra WRITE_ZERO;",
        "    cvt.u32.s32 %r_ju, %r_j;",
        "    ld.param.u32 %r_M, [p_M_cap];",
        "    setp.ge.u32 %p_hi, %r_ju, %r_M;",
        "    @%p_hi bra WRITE_ZERO;",
        "",
        "    ld.param.u32 %r_L, [p_L];",
        "    div.u32 %r_b, %r_bt, %r_L;",
        "    mul.wide.u32 %rd_bj, %r_b, %r_M;",
        "    cvt.u64.u32 %rd_off, %r_ju;",
        "    add.u64 %rd_bj, %rd_bj, %rd_off;",
        "    mad.lo.u64 %rd_off, %rd_bj, %rd_D64, %rd_d64;",
        f"    shl.b64 %rd_off, %rd_off, {sh};",
        "    ld.param.u64 %rd_src, [p_src];",
        "    add.u64 %rd_sptr, %rd_src, %rd_off;",
        *copy_lines,
        "    bra DONE;",
        "",
        "WRITE_ZERO:",
        *zero_lines,
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return "\n".join(lines)


def segment_reduce_add_ptx(
    target: str,
    *,
    dtype: str = "float32",
    out_dtype: str | None = None,
) -> str:
    """Emit pure-PTX 8.8/9.5 deterministic zero-atomic backward adjoint of ``segment_broadcast``.

    Grid: ``(B * M_cap * ceil(D / 128), 1, 1)``, Block: ``(128, 1, 1)``.
    Each thread owns one destination ``(b, j, d)`` and accumulates ``dy[b, t, d]`` sequentially in
    FP32 over ``t in [chunk_starts[b, j], chunk_ends[b, j])`` (writes ``0.0`` if ``j >= count[b]``).
    """
    tgt = _validate_target(target)
    ptx_ver = _ptx_version(tgt)
    dy_dt = _validate_f32_or_bf16(dtype, "dtype", "segment_reduce_add_ptx")
    o_dt = _validate_f32_or_bf16(dtype if out_dtype is None else out_dtype, "out_dtype", "segment_reduce_add_ptx")
    dy_sh = _elem_shift(dy_dt)
    o_sh = _elem_shift(o_dt)
    need_h16 = "bfloat16" in (dy_dt, o_dt)
    kname = f"sleek_segment_reduce_add_{dy_dt}_{o_dt}"

    lines = [
        f".version {ptx_ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_dy,",
        "    .param .u64 p_starts,",
        "    .param .u64 p_ends,",
        "    .param .u64 p_counts,",
        "    .param .u64 p_out,",
        "    .param .u32 p_L,",
        "    .param .u32 p_M_cap,",
        "    .param .u32 p_D,",
        "    .param .u32 p_n_d_tiles",
        ")",
        ".maxntid 128, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_inact, %p_done;",
        "    .reg .u32 %r_cta, %r_ntiles, %r_bj, %r_dtile, %r_b, %r_j, %r_M, %r_Lu, %r_D, %r_tid, %r_d;",
        "    .reg .s32 %r_L, %r_Ms, %r_js, %r_cnt, %r_s, %r_e, %r_t;",
        "    .reg .u64 %rd_D64, %rd_d64, %rd_bj64, %rd_off, %rd_ptr;",
        "    .reg .u64 %rd_dy, %rd_dy_step, %rd_out, %rd_dptr, %rd_bt;",
        "    .reg .f32 %f_acc, %f_v;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    mov.u32 %r_cta, %ctaid.x;",
        "    ld.param.u32 %r_ntiles, [p_n_d_tiles];",
        "    div.u32 %r_bj, %r_cta, %r_ntiles;",
        "    rem.u32 %r_dtile, %r_cta, %r_ntiles;",
        "    shl.b32 %r_d, %r_dtile, 7;",
        "    mov.u32 %r_tid, %tid.x;",
        "    add.u32 %r_d, %r_d, %r_tid;",
        "    ld.param.u32 %r_D, [p_D];",
        "    setp.ge.u32 %p_oob, %r_d, %r_D;",
        "    @%p_oob bra DONE;",
        "",
        "    cvt.u64.u32 %rd_D64, %r_D;",
        "    cvt.u64.u32 %rd_d64, %r_d;",
        "    cvt.u64.u32 %rd_bj64, %r_bj;",
        "    mad.lo.u64 %rd_off, %rd_bj64, %rd_D64, %rd_d64;",
        f"    shl.b64 %rd_off, %rd_off, {o_sh};",
        "    ld.param.u64 %rd_out, [p_out];",
        "    add.u64 %rd_dptr, %rd_out, %rd_off;",
        "",
        "    ld.param.u32 %r_M, [p_M_cap];",
        "    cvt.s32.u32 %r_Ms, %r_M;",
        "    div.u32 %r_b, %r_bj, %r_M;",
        "    rem.u32 %r_j, %r_bj, %r_M;",
        "    cvt.s32.u32 %r_js, %r_j;",
        "",
        "    ld.param.u64 %rd_ptr, [p_counts];",
        "    mul.wide.u32 %rd_off, %r_b, 4;",
        "    add.u64 %rd_ptr, %rd_ptr, %rd_off;",
        "    ld.global.s32 %r_cnt, [%rd_ptr];",
        "    max.s32 %r_cnt, %r_cnt, 0;",
        "    min.s32 %r_cnt, %r_cnt, %r_Ms;",
        "    mov.f32 %f_acc, 0f00000000;",
        "    setp.ge.s32 %p_inact, %r_js, %r_cnt;",
        "    @%p_inact bra STORE_OUT;",
        "",
        "    shl.b64 %rd_off, %rd_bj64, 2;",
        "    ld.param.u64 %rd_ptr, [p_starts];",
        "    add.u64 %rd_ptr, %rd_ptr, %rd_off;",
        "    ld.global.s32 %r_s, [%rd_ptr];",
        "    ld.param.u64 %rd_ptr, [p_ends];",
        "    add.u64 %rd_ptr, %rd_ptr, %rd_off;",
        "    ld.global.s32 %r_e, [%rd_ptr];",
        "    ld.param.u32 %r_Lu, [p_L];",
        "    cvt.s32.u32 %r_L, %r_Lu;",
        "    max.s32 %r_s, %r_s, 0;",
        "    min.s32 %r_s, %r_s, %r_L;",
        "    max.s32 %r_e, %r_e, %r_s;",
        "    min.s32 %r_e, %r_e, %r_L;",
        "",
        "    mul.wide.u32 %rd_bt, %r_b, %r_Lu;",
        "    cvt.u64.s32 %rd_off, %r_s;",
        "    add.u64 %rd_bt, %rd_bt, %rd_off;",
        "    mad.lo.u64 %rd_off, %rd_bt, %rd_D64, %rd_d64;",
        f"    shl.b64 %rd_off, %rd_off, {dy_sh};",
        "    ld.param.u64 %rd_dy, [p_dy];",
        "    add.u64 %rd_dy, %rd_dy, %rd_off;",
        f"    shl.b64 %rd_dy_step, %rd_D64, {dy_sh};",
        "",
        "    mov.s32 %r_t, %r_s;",
        "LOOP_T:",
        "    setp.ge.s32 %p_done, %r_t, %r_e;",
        "    @%p_done bra STORE_OUT;",
        *emit_ld_elem(dy_dt, "%f_v", "%rd_dy", "%h0"),
        "    add.f32 %f_acc, %f_acc, %f_v;",
        "    add.u64 %rd_dy, %rd_dy, %rd_dy_step;",
        "    add.s32 %r_t, %r_t, 1;",
        "    bra LOOP_T;",
        "",
        "STORE_OUT:",
        *emit_st_elem(o_dt, "%f_acc", "%rd_dptr", "%h0"),
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return "\n".join(lines)


def gather_rows_batched_ptx(target: str, *, dtype: str = "float32") -> str:
    """Emit pure-PTX 8.8/9.5 zero-spill batched ragged row gather ``[B, L, D] -> [B, M_cap, D]``.

    Sets ``out[b, j, d] = x[b, positions[b, j], d]`` when ``j < counts[b]`` and ``0 <= pos < L``,
    else ``0.0``. Grid: ``(B * M_cap * ceil(D / 128), 1, 1)``, Block: ``(128, 1, 1)``.
    """
    tgt = _validate_target(target)
    ptx_ver = _ptx_version(tgt)
    dt = _validate_f32_or_bf16(dtype, "dtype", "gather_rows_batched_ptx")
    sh = _elem_shift(dt)
    kname = f"sleek_gather_rows_batched_{dt}"
    val_decl, copy_lines, zero_lines = _emit_raw_copy(dt, "%rd_sptr", "%rd_dptr")

    lines = [
        f".version {ptx_ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_positions,",
        "    .param .u64 p_counts,",
        "    .param .u64 p_out,",
        "    .param .u32 p_L,",
        "    .param .u32 p_M_cap,",
        "    .param .u32 p_D,",
        "    .param .u32 p_n_d_tiles",
        ")",
        ".maxntid 128, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_inact, %p_neg, %p_hi;",
        "    .reg .u32 %r_cta, %r_ntiles, %r_bj, %r_dtile, %r_b, %r_j, %r_M, %r_L, %r_D, %r_tid, %r_d, %r_posu;",
        "    .reg .s32 %r_Ms, %r_js, %r_cnt, %r_pos;",
        "    .reg .u64 %rd_D64, %rd_d64, %rd_bj64, %rd_bt, %rd_off, %rd_ptr, %rd_x, %rd_out, %rd_sptr, %rd_dptr;",
        val_decl,
        "",
        "    mov.u32 %r_cta, %ctaid.x;",
        "    ld.param.u32 %r_ntiles, [p_n_d_tiles];",
        "    div.u32 %r_bj, %r_cta, %r_ntiles;",
        "    rem.u32 %r_dtile, %r_cta, %r_ntiles;",
        "    shl.b32 %r_d, %r_dtile, 7;",
        "    mov.u32 %r_tid, %tid.x;",
        "    add.u32 %r_d, %r_d, %r_tid;",
        "    ld.param.u32 %r_D, [p_D];",
        "    setp.ge.u32 %p_oob, %r_d, %r_D;",
        "    @%p_oob bra DONE;",
        "",
        "    cvt.u64.u32 %rd_D64, %r_D;",
        "    cvt.u64.u32 %rd_d64, %r_d;",
        "    cvt.u64.u32 %rd_bj64, %r_bj;",
        "    mad.lo.u64 %rd_off, %rd_bj64, %rd_D64, %rd_d64;",
        f"    shl.b64 %rd_off, %rd_off, {sh};",
        "    ld.param.u64 %rd_out, [p_out];",
        "    add.u64 %rd_dptr, %rd_out, %rd_off;",
        "",
        "    ld.param.u32 %r_M, [p_M_cap];",
        "    cvt.s32.u32 %r_Ms, %r_M;",
        "    div.u32 %r_b, %r_bj, %r_M;",
        "    rem.u32 %r_j, %r_bj, %r_M;",
        "    cvt.s32.u32 %r_js, %r_j;",
        "    ld.param.u64 %rd_ptr, [p_counts];",
        "    mul.wide.u32 %rd_off, %r_b, 4;",
        "    add.u64 %rd_ptr, %rd_ptr, %rd_off;",
        "    ld.global.s32 %r_cnt, [%rd_ptr];",
        "    max.s32 %r_cnt, %r_cnt, 0;",
        "    min.s32 %r_cnt, %r_cnt, %r_Ms;",
        "    setp.ge.s32 %p_inact, %r_js, %r_cnt;",
        "    @%p_inact bra WRITE_ZERO;",
        "",
        "    ld.param.u64 %rd_ptr, [p_positions];",
        "    shl.b64 %rd_off, %rd_bj64, 2;",
        "    add.u64 %rd_ptr, %rd_ptr, %rd_off;",
        "    ld.global.s32 %r_pos, [%rd_ptr];",
        "    setp.lt.s32 %p_neg, %r_pos, 0;",
        "    @%p_neg bra WRITE_ZERO;",
        "    cvt.u32.s32 %r_posu, %r_pos;",
        "    ld.param.u32 %r_L, [p_L];",
        "    setp.ge.u32 %p_hi, %r_posu, %r_L;",
        "    @%p_hi bra WRITE_ZERO;",
        "",
        "    mul.wide.u32 %rd_bt, %r_b, %r_L;",
        "    cvt.u64.u32 %rd_off, %r_posu;",
        "    add.u64 %rd_bt, %rd_bt, %rd_off;",
        "    mad.lo.u64 %rd_off, %rd_bt, %rd_D64, %rd_d64;",
        f"    shl.b64 %rd_off, %rd_off, {sh};",
        "    ld.param.u64 %rd_x, [p_x];",
        "    add.u64 %rd_sptr, %rd_x, %rd_off;",
        *copy_lines,
        "    bra DONE;",
        "",
        "WRITE_ZERO:",
        *zero_lines,
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return "\n".join(lines)


def scatter_rows_batched_ptx(
    target: str,
    *,
    dtype: str = "float32",
    accumulate: bool = False,
) -> str:
    """Emit pure-PTX 8.8/9.5 zero-spill deterministic batched ragged row scatter ``[B, M_cap, D] -> [B, L, D]``.

    Writes ``dst[b, positions[b, j], d] = src[b, j, d]`` (or ``+=`` when ``accumulate=True``) for
    ``j < counts[b]`` and ``0 <= pos < L``. Zero float atomics (assumes unique active positions).
    Grid: ``(B * M_cap * ceil(D / 128), 1, 1)``, Block: ``(128, 1, 1)``.
    """
    tgt = _validate_target(target)
    ptx_ver = _ptx_version(tgt)
    dt = _validate_f32_or_bf16(dtype, "dtype", "scatter_rows_batched_ptx")
    sh = _elem_shift(dt)
    acc_tag = "acc" if accumulate else "set"
    kname = f"sleek_scatter_rows_batched_{acc_tag}_{dt}"

    if accumulate:
        extra_decls = [
            "    .reg .f32 %f_s, %f_d;",
            *(["    .reg .b16 %h0;"] if dt == "bfloat16" else []),
        ]
        op_lines = [
            *emit_ld_elem(dt, "%f_s", "%rd_sptr", "%h0"),
            *emit_ld_elem(dt, "%f_d", "%rd_dptr", "%h0"),
            "    add.f32 %f_d, %f_d, %f_s;",
            *emit_st_elem(dt, "%f_d", "%rd_dptr", "%h0"),
        ]
    else:
        val_decl, copy_lines, _ = _emit_raw_copy(dt, "%rd_sptr", "%rd_dptr")
        extra_decls = [val_decl]
        op_lines = copy_lines

    lines = [
        f".version {ptx_ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_dst,",
        "    .param .u64 p_src,",
        "    .param .u64 p_positions,",
        "    .param .u64 p_counts,",
        "    .param .u32 p_L,",
        "    .param .u32 p_M_cap,",
        "    .param .u32 p_D,",
        "    .param .u32 p_n_d_tiles",
        ")",
        ".maxntid 128, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_inact, %p_neg, %p_hi;",
        "    .reg .u32 %r_cta, %r_ntiles, %r_bj, %r_dtile, %r_b, %r_j, %r_M, %r_L, %r_D, %r_tid, %r_d, %r_posu;",
        "    .reg .s32 %r_Ms, %r_js, %r_cnt, %r_pos;",
        "    .reg .u64 %rd_D64, %rd_d64, %rd_bj64, %rd_bt, %rd_off, %rd_ptr, %rd_src, %rd_dst, %rd_sptr, %rd_dptr;",
        *extra_decls,
        "",
        "    mov.u32 %r_cta, %ctaid.x;",
        "    ld.param.u32 %r_ntiles, [p_n_d_tiles];",
        "    div.u32 %r_bj, %r_cta, %r_ntiles;",
        "    rem.u32 %r_dtile, %r_cta, %r_ntiles;",
        "    shl.b32 %r_d, %r_dtile, 7;",
        "    mov.u32 %r_tid, %tid.x;",
        "    add.u32 %r_d, %r_d, %r_tid;",
        "    ld.param.u32 %r_D, [p_D];",
        "    setp.ge.u32 %p_oob, %r_d, %r_D;",
        "    @%p_oob bra DONE;",
        "",
        "    ld.param.u32 %r_M, [p_M_cap];",
        "    cvt.s32.u32 %r_Ms, %r_M;",
        "    div.u32 %r_b, %r_bj, %r_M;",
        "    rem.u32 %r_j, %r_bj, %r_M;",
        "    cvt.s32.u32 %r_js, %r_j;",
        "    ld.param.u64 %rd_ptr, [p_counts];",
        "    mul.wide.u32 %rd_off, %r_b, 4;",
        "    add.u64 %rd_ptr, %rd_ptr, %rd_off;",
        "    ld.global.s32 %r_cnt, [%rd_ptr];",
        "    max.s32 %r_cnt, %r_cnt, 0;",
        "    min.s32 %r_cnt, %r_cnt, %r_Ms;",
        "    setp.ge.s32 %p_inact, %r_js, %r_cnt;",
        "    @%p_inact bra DONE;",
        "",
        "    cvt.u64.u32 %rd_bj64, %r_bj;",
        "    ld.param.u64 %rd_ptr, [p_positions];",
        "    shl.b64 %rd_off, %rd_bj64, 2;",
        "    add.u64 %rd_ptr, %rd_ptr, %rd_off;",
        "    ld.global.s32 %r_pos, [%rd_ptr];",
        "    setp.lt.s32 %p_neg, %r_pos, 0;",
        "    @%p_neg bra DONE;",
        "    cvt.u32.s32 %r_posu, %r_pos;",
        "    ld.param.u32 %r_L, [p_L];",
        "    setp.ge.u32 %p_hi, %r_posu, %r_L;",
        "    @%p_hi bra DONE;",
        "",
        "    cvt.u64.u32 %rd_D64, %r_D;",
        "    cvt.u64.u32 %rd_d64, %r_d;",
        "    mad.lo.u64 %rd_off, %rd_bj64, %rd_D64, %rd_d64;",
        f"    shl.b64 %rd_off, %rd_off, {sh};",
        "    ld.param.u64 %rd_src, [p_src];",
        "    add.u64 %rd_sptr, %rd_src, %rd_off;",
        "",
        "    mul.wide.u32 %rd_bt, %r_b, %r_L;",
        "    cvt.u64.u32 %rd_off, %r_posu;",
        "    add.u64 %rd_bt, %rd_bt, %rd_off;",
        "    mad.lo.u64 %rd_off, %rd_bt, %rd_D64, %rd_d64;",
        f"    shl.b64 %rd_off, %rd_off, {sh};",
        "    ld.param.u64 %rd_dst, [p_dst];",
        "    add.u64 %rd_dptr, %rd_dst, %rd_off;",
        *op_lines,
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Cached NativeKernel Loaders
# ---------------------------------------------------------------------------


def _get_prefix_chunk_kernel(target: str, force_first: bool) -> NativeKernel:
    ff_tag = "ff1" if force_first else "ff0"
    kname = f"sleek_prefix_chunk_indices_{ff_tag}"

    def _compile() -> bytes:
        ptx = prefix_chunk_indices_ptx(target, force_first=force_first)
        cubin, _ = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("algorithms_segment", ("prefix_chunk", target, bool(force_first)), kname, _compile)


def _get_segment_broadcast_kernel(target: str, dtype: str) -> NativeKernel:
    kname = f"sleek_segment_broadcast_{dtype}"

    def _compile() -> bytes:
        ptx = segment_broadcast_ptx(target, dtype=dtype)
        cubin, _ = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("algorithms_segment", ("broadcast", target, dtype), kname, _compile)


def _get_segment_reduce_add_kernel(target: str, dtype: str, out_dtype: str) -> NativeKernel:
    kname = f"sleek_segment_reduce_add_{dtype}_{out_dtype}"

    def _compile() -> bytes:
        ptx = segment_reduce_add_ptx(target, dtype=dtype, out_dtype=out_dtype)
        cubin, _ = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("algorithms_segment", ("reduce_add", target, dtype, out_dtype), kname, _compile)


def _get_gather_batched_kernel(target: str, dtype: str) -> NativeKernel:
    kname = f"sleek_gather_rows_batched_{dtype}"

    def _compile() -> bytes:
        ptx = gather_rows_batched_ptx(target, dtype=dtype)
        cubin, _ = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("algorithms_segment", ("gather_batched", target, dtype), kname, _compile)


def _get_scatter_batched_kernel(target: str, dtype: str, accumulate: bool) -> NativeKernel:
    acc_tag = "acc" if accumulate else "set"
    kname = f"sleek_scatter_rows_batched_{acc_tag}_{dtype}"

    def _compile() -> bytes:
        ptx = scatter_rows_batched_ptx(target, dtype=dtype, accumulate=accumulate)
        cubin, _ = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel(
        "algorithms_segment", ("scatter_batched", target, dtype, bool(accumulate)), kname, _compile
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
    """Compute ragged per-batch chunk indices and segment metadata in one pure-PTX kernel."""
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

    dev_idx = _check_same_cuda_device(inputs, fn)
    _check_primary_cuda_device(dev_idx, fn)

    stream_ref = _pick_stream_ref(inputs)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    eff_target = str(resolve_target(target))
    _validate_grid_x(B, "prefix_chunk_indices", fn)

    out_specs = (
        ("chunk_idx", chunk_idx, (B, L)),
        ("chunk_starts", chunk_starts, (B, M_cap)),
        ("chunk_ends", chunk_ends, (B, M_cap)),
        ("chunk_counts", chunk_counts, (B,)),
        ("chunk_doc_id", chunk_doc_id, (B, M_cap)),
        ("selected_positions", selected_positions, (B, M_cap)),
    )

    resolved: list[tuple[str, Any]] = []
    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        for name, buf, want_shape in out_specs:
            if buf is None:
                _check_not_capturing(fn, f"{name} tensor")
                buf = alloc_like(stream_ref, want_shape, dtype="int32")
            else:
                _check_cuda_tensor(name, buf, ("int32",), fn)
                _check_writable(name, buf, fn)
                if tuple(int(v) for v in buf.shape) != want_shape:
                    raise ValueError(f"{fn}: {name} must have shape {want_shape}, got {tuple(buf.shape)}")
                _check_same_cuda_device([("boundary_mask", boundary_mask), (name, buf)], fn)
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
        nk = _get_prefix_chunk_kernel(eff_target, bool(force_first))
        nk.launch(
            grid=(B, 1, 1),
            block=(32, 1, 1),
            args=[
                boundary_mask,
                ("u64", 0) if doc_id is None else doc_id,
                c_idx,
                c_starts,
                c_ends,
                c_counts,
                c_doc,
                c_spos,
                ("u32", L),
                ("u32", M_cap),
            ],
            stream=eff_stream,
        )
        for _, o_buf in resolved:
            _bump_version(o_buf)
            _record_foreign_stream(o_buf, foreign_ext)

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
    dev_idx = _check_same_cuda_device(inputs, fn)
    _check_primary_cuda_device(dev_idx, fn)

    stream_ref = _pick_stream_ref(inputs)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    eff_target = str(resolve_target(target))

    n_d_tiles = (D + _CTA_D - 1) // _CTA_D
    grid_x = B * L * n_d_tiles
    _validate_grid_x(grid_x, "segment_broadcast", fn)

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if out is None:
            _check_not_capturing(fn, "output tensor")
            out = alloc_like(stream_ref, (B, L, D), dtype=src_dt)
        else:
            out_dt = _check_cuda_tensor("out", out, _FP32_OR_BF16, fn)
            _check_writable("out", out, fn)
            if out_dt != src_dt or tuple(int(v) for v in out.shape) != (B, L, D):
                raise ValueError(
                    f"{fn}: out shape/dtype {(tuple(out.shape), out_dt)} != expected {((B, L, D), src_dt)}"
                )
            _check_same_cuda_device([("src", src), ("out", out)], fn)
            if _ranges_overlap(src, out) or _ranges_overlap(idx, out):
                raise ValueError(f"{fn}: out must not overlap src or idx")

        nk = _get_segment_broadcast_kernel(eff_target, src_dt)
        nk.launch(
            grid=(grid_x, 1, 1),
            block=(_CTA_D, 1, 1),
            args=[src, idx, out, ("u32", L), ("u32", M_cap), ("u32", D), ("u32", n_d_tiles)],
            stream=eff_stream,
        )
        _bump_version(out)
        _record_foreign_stream(out, foreign_ext)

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
    dev_idx = _check_same_cuda_device(inputs, fn)
    _check_primary_cuda_device(dev_idx, fn)

    stream_ref = _pick_stream_ref(inputs)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    eff_target = str(resolve_target(target))

    n_d_tiles = (D + _CTA_D - 1) // _CTA_D
    grid_x = B * M_cap * n_d_tiles
    _validate_grid_x(grid_x, "segment_reduce_add", fn)

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if out is None:
            _check_not_capturing(fn, "output tensor")
            out = alloc_like(stream_ref, (B, M_cap, D), dtype=dy_dt)
            out_dt = dy_dt
        else:
            out_dt = _check_cuda_tensor("out", out, _FP32_OR_BF16, fn)
            _check_writable("out", out, fn)
            if tuple(int(v) for v in out.shape) != (B, M_cap, D):
                raise ValueError(f"{fn}: out must have shape {(B, M_cap, D)}, got {tuple(out.shape)}")
            _check_same_cuda_device([("dy", dy), ("out", out)], fn)
            for in_name, in_buf in inputs:
                if _ranges_overlap(out, in_buf):
                    raise ValueError(f"{fn}: out must not overlap {in_name}")

        nk = _get_segment_reduce_add_kernel(eff_target, dy_dt, out_dt)
        nk.launch(
            grid=(grid_x, 1, 1),
            block=(_CTA_D, 1, 1),
            args=[
                dy,
                chunk_starts,
                chunk_ends,
                chunk_counts,
                out,
                ("u32", L),
                ("u32", M_cap),
                ("u32", D),
                ("u32", n_d_tiles),
            ],
            stream=eff_stream,
        )
        _bump_version(out)
        _record_foreign_stream(out, foreign_ext)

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
    dev_idx = _check_same_cuda_device(inputs, fn)
    _check_primary_cuda_device(dev_idx, fn)

    stream_ref = _pick_stream_ref(inputs)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    eff_target = str(resolve_target(target))

    n_d_tiles = (D + _CTA_D - 1) // _CTA_D
    grid_x = B * M_cap * n_d_tiles
    _validate_grid_x(grid_x, "gather_rows_batched", fn)

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if out is None:
            _check_not_capturing(fn, "output tensor")
            out = alloc_like(stream_ref, (B, M_cap, D), dtype=x_dt)
        else:
            out_dt = _check_cuda_tensor("out", out, _FP32_OR_BF16, fn)
            _check_writable("out", out, fn)
            if out_dt != x_dt or tuple(int(v) for v in out.shape) != (B, M_cap, D):
                raise ValueError(
                    f"{fn}: out shape/dtype {(tuple(out.shape), out_dt)} != expected {((B, M_cap, D), x_dt)}"
                )
            _check_same_cuda_device([("x", x), ("out", out)], fn)
            for in_name, in_buf in inputs:
                if _ranges_overlap(out, in_buf):
                    raise ValueError(f"{fn}: out must not overlap {in_name}")

        nk = _get_gather_batched_kernel(eff_target, x_dt)
        nk.launch(
            grid=(grid_x, 1, 1),
            block=(_CTA_D, 1, 1),
            args=[x, positions, counts, out, ("u32", L), ("u32", M_cap), ("u32", D), ("u32", n_d_tiles)],
            stream=eff_stream,
        )
        _bump_version(out)
        _record_foreign_stream(out, foreign_ext)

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
    dev_idx = _check_same_cuda_device(inputs, fn)
    _check_primary_cuda_device(dev_idx, fn)

    stream_ref = _pick_stream_ref(inputs)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    eff_target = str(resolve_target(target))

    n_d_tiles = (D + _CTA_D - 1) // _CTA_D
    grid_x = B * M_cap * n_d_tiles
    _validate_grid_x(grid_x, "scatter_rows_batched", fn)

    allocated_new = target_out is None
    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if allocated_new:
            _check_not_capturing(fn, "output tensor")
            target_out = alloc_like(stream_ref, (B, L_int, D), dtype=src_dt)
        else:
            out_dt = _check_cuda_tensor("out", target_out, _FP32_OR_BF16, fn)
            _check_writable("out", target_out, fn)
            if out_dt != src_dt or tuple(int(v) for v in target_out.shape) != (B, L_int, D):
                raise ValueError(
                    f"{fn}: out shape/dtype {(tuple(target_out.shape), out_dt)} != expected {((B, L_int, D), src_dt)}"
                )
            _check_same_cuda_device([("src", src), ("out", target_out)], fn)
            for in_name, in_buf in inputs:
                if _ranges_overlap(target_out, in_buf):
                    raise ValueError(f"{fn}: out must not overlap {in_name}")

        should_zero = allocated_new or (bool(zero_dst) and not bool(accumulate))
        if should_zero:
            target_out.zero_()

        nk = _get_scatter_batched_kernel(eff_target, src_dt, bool(accumulate))
        nk.launch(
            grid=(grid_x, 1, 1),
            block=(_CTA_D, 1, 1),
            args=[
                target_out,
                src,
                positions,
                counts,
                ("u32", L_int),
                ("u32", M_cap),
                ("u32", D),
                ("u32", n_d_tiles),
            ],
            stream=eff_stream,
        )
        _bump_version(target_out)
        _record_foreign_stream(target_out, foreign_ext)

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
