# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch static-slab DDP gradient bucketing, pure-PTX 8.8 pack/unpack kernels, and simulation helpers.

Supports:
  - ``sleek.dist.ProcessGroup`` (dynamic ``dlopen(libnccl)``),
  - ``sleek.dist.MulticastRank`` (NVLink 5 / NVSwitch ``multimem`` with ``graph_barrier=True``),
  - ``NoOpDDPGroup`` (single-GPU ``CUDAGraph`` capture verification),
  - ``SimulatedDDPTeam`` (multi-threaded CPU and single-GPU multi-rank verification),
  - Custom distributed groups exposing ``.rank``, ``.world_size``, and ``.all_reduce(...)``.
"""
from __future__ import annotations

import functools
import inspect
import threading
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from .. import _capture
from .._dtype import bf16_u16_to_f32, f32_to_bf16_u16
from ..arena import Arena, Layout
from ..ptx import (
    compile_ptx_to_cubin,
    dtype_name,
    emit_ld_elem,
    emit_st_elem,
    get_native_kernel,
    resolve_target,
)

_DDP_BLOCK_THREADS = 256
_DT_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}


# ------------------------------------------------------------------------------ Group Validation & Metadata


def validate_dist_group(dist_group: Any) -> tuple[int, int]:
    """Validate ``dist_group`` and return ``(rank, world_size)`` (``(0, 1)`` when ``None``)."""
    if dist_group is None:
        return 0, 1
    if not hasattr(dist_group, "rank") or not hasattr(dist_group, "world_size"):
        raise TypeError(
            f"dist_group must expose integer .rank and .world_size attributes, got {type(dist_group).__name__}"
        )
    raw_rank = dist_group.rank
    raw_ws = dist_group.world_size
    if isinstance(raw_rank, bool) or not isinstance(raw_rank, (int, np.integer)):
        raise TypeError(f"dist_group.rank must be an int, got {type(raw_rank).__name__}")
    if isinstance(raw_ws, bool) or not isinstance(raw_ws, (int, np.integer)):
        raise TypeError(f"dist_group.world_size must be an int, got {type(raw_ws).__name__}")
    rank = int(raw_rank)
    world_size = int(raw_ws)
    if world_size < 1:
        raise ValueError(f"dist_group.world_size must be >= 1, got {world_size}")
    if not (0 <= rank < world_size):
        raise ValueError(f"dist_group.rank must be in [0, {world_size}), got {rank}")
    if world_size > 1 and not (
        callable(getattr(dist_group, "all_reduce", None)) or callable(getattr(dist_group, "all_reduce_numpy", None))
    ):
        raise TypeError(
            f"dist_group with world_size={world_size} must provide .all_reduce(...) or .all_reduce_numpy(...)"
        )
    return rank, world_size


def is_multicast_group(dist_group: Any) -> bool:
    """Return ``True`` when ``dist_group`` is a ``sleek.dist.MulticastRank`` or compatible multimem group."""
    if dist_group is None:
        return False
    from ..dist import MulticastRank

    if isinstance(dist_group, MulticastRank):
        return True
    if callable(getattr(dist_group, "local_tensor", None)) and hasattr(dist_group, "nbytes"):
        if getattr(dist_group, "backend", None) == "multimem":
            return True
        fn = getattr(dist_group, "all_reduce", None)
        if callable(fn):
            try:
                sig = inspect.signature(fn)
                return "graph_barrier" in sig.parameters
            except (TypeError, ValueError):
                return False
    return False


def dist_backend_name(dist_group: Any) -> str | None:
    """Return canonical DDP backend identifier: ``'multimem'``, ``'nccl'``, ``'simulated'``, ``'custom'``, or ``None``."""
    if dist_group is None:
        return None
    if is_multicast_group(dist_group):
        return "multimem"
    from ..dist import ProcessGroup

    if isinstance(dist_group, ProcessGroup):
        return "nccl"
    if isinstance(dist_group, (SimulatedDDPRank, NoOpDDPGroup)):
        return "simulated"
    hint = getattr(dist_group, "backend", None)
    if hint in ("multimem", "nccl", "simulated", "custom"):
        return str(hint)
    return "custom"


# ------------------------------------------------------------------------------ Static Bucket Layout & Sizing


def build_ddp_layout(items: Sequence[tuple[str, tuple[int, ...]]]) -> Layout:
    """Build the canonical 16-element-aligned (64-byte FP32) ``sleek.arena.Layout`` for a DDP bucket."""
    norm = [(str(name), tuple(int(d) for d in shape)) for name, shape in items]
    return Layout([("ddp", norm)], align=16)


def estimate_ddp_bucket_bytes(
    sg_specs: dict[str, Any],
    wrt_names: Sequence[str],
    world_size: int,
) -> int:
    """Pure-CPU exact byte count of the static FP32 DDP gradient bucket (``0`` when ``world_size <= 1``)."""
    if int(world_size) <= 1 or not wrt_names:
        return 0
    items: list[tuple[str, tuple[int, ...]]] = []
    for wn in wrt_names:
        key = f"d_{wn}" if f"d_{wn}" in sg_specs else wn
        spec = sg_specs[key]
        shape = spec.shape if hasattr(spec, "shape") else spec[0]
        items.append((wn, tuple(int(d) for d in shape)))
    return int(build_ddp_layout(items).total) * 4


# ------------------------------------------------------------------------------ Pure-PTX 8.8 Pack / Unpack+Scale


def _norm_grad_dtype(dt_grad: str) -> str:
    norm = dtype_name(dt_grad)
    if norm not in _DT_BYTES:
        raise ValueError(f"DDP pack/unpack supports float32/bfloat16/float16 gradients, got {dt_grad!r}")
    return norm


def generate_pack_grad_to_f32_ptx(target: str, dt_grad: str) -> tuple[str, str]:
    """Generate clean-room PTX 8.8 copying ``src[i]`` (``dt_grad``) into FP32 ``dst[i]`` (0 B spills)."""
    norm = _norm_grad_dtype(dt_grad)
    elem_bytes = _DT_BYTES[norm]
    kname = f"sleek_ddp_pack_{norm}_to_f32"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_src,",
        "    .param .u64 p_dst,",
        "    .param .u32 p_numel",
        ") {",
        "    .reg .pred %p_ok;",
    ]
    if norm != "float32":
        lines.append("    .reg .b16 %h0;")
    lines.extend(
        [
            "    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %idx, %numel;",
            "    .reg .u64 %rd_src, %rd_dst, %off_src, %off_dst;",
            "    .reg .f32 %val;",
            "",
            "    mov.u32 %r_tid, %tid.x;",
            "    mov.u32 %r_ctaid, %ctaid.x;",
            "    mov.u32 %r_ntid, %ntid.x;",
            "    mad.lo.u32 %idx, %r_ctaid, %r_ntid, %r_tid;",
            "    ld.param.u32 %numel, [p_numel];",
            "    setp.lt.u32 %p_ok, %idx, %numel;",
            "    @!%p_ok bra EXIT;",
            "",
            "    ld.param.u64 %rd_src, [p_src];",
            "    ld.param.u64 %rd_dst, [p_dst];",
            f"    mul.wide.u32 %off_src, %idx, {elem_bytes};",
            "    add.u64 %rd_src, %rd_src, %off_src;",
            *emit_ld_elem(norm, "%val", "%rd_src", "%h0"),
            "    mul.wide.u32 %off_dst, %idx, 4;",
            "    add.u64 %rd_dst, %rd_dst, %off_dst;",
            "    st.global.f32 [%rd_dst], %val;",
            "EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


def generate_unpack_f32_scale_to_grad_ptx(target: str, dt_grad: str) -> tuple[str, str]:
    """Generate clean-room PTX 8.8 scaling FP32 ``src[i] * scale`` and storing to ``dst[i]`` (0 B spills)."""
    norm = _norm_grad_dtype(dt_grad)
    elem_bytes = _DT_BYTES[norm]
    kname = f"sleek_ddp_unpack_f32_scale_to_{norm}"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_src,",
        "    .param .u64 p_dst,",
        "    .param .u32 p_numel,",
        "    .param .f32 p_scale",
        ") {",
        "    .reg .pred %p_ok;",
    ]
    if norm != "float32":
        lines.append("    .reg .b16 %h0;")
    lines.extend(
        [
            "    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %idx, %numel;",
            "    .reg .u64 %rd_src, %rd_dst, %off_src, %off_dst;",
            "    .reg .f32 %val, %sc;",
            "",
            "    mov.u32 %r_tid, %tid.x;",
            "    mov.u32 %r_ctaid, %ctaid.x;",
            "    mov.u32 %r_ntid, %ntid.x;",
            "    mad.lo.u32 %idx, %r_ctaid, %r_ntid, %r_tid;",
            "    ld.param.u32 %numel, [p_numel];",
            "    setp.lt.u32 %p_ok, %idx, %numel;",
            "    @!%p_ok bra EXIT;",
            "",
            "    ld.param.u64 %rd_src, [p_src];",
            "    ld.param.u64 %rd_dst, [p_dst];",
            "    ld.param.f32 %sc, [p_scale];",
            "    mul.wide.u32 %off_src, %idx, 4;",
            "    add.u64 %rd_src, %rd_src, %off_src;",
            "    ld.global.f32 %val, [%rd_src];",
            "    mul.f32 %val, %val, %sc;",
            f"    mul.wide.u32 %off_dst, %idx, {elem_bytes};",
            "    add.u64 %rd_dst, %rd_dst, %off_dst;",
            *emit_st_elem(norm, "%val", "%rd_dst", "%h0"),
            "EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


@functools.lru_cache(maxsize=32)
def compile_pack_grad_to_f32_cubin(
    target: str,
    dt_grad: str,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    """Pure-CPU compile & 0-B spill-check the ``pack_grad_to_f32`` PTX kernel."""
    kname, ptx = generate_pack_grad_to_f32_ptx(target, dt_grad)
    cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill)
    return kname, cubin, stats, ptx


@functools.lru_cache(maxsize=32)
def compile_unpack_f32_scale_to_grad_cubin(
    target: str,
    dt_grad: str,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    """Pure-CPU compile & 0-B spill-check the ``unpack_f32_scale_to_grad`` PTX kernel."""
    kname, ptx = generate_unpack_f32_scale_to_grad_ptx(target, dt_grad)
    cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill)
    return kname, cubin, stats, ptx


def pack_grad_to_f32(
    src: Any,
    dst: Any,
    *,
    target: str | None = None,
    stream: Any = None,
    allow_spill: bool = False,
) -> None:
    """Launch ``pack_grad_to_f32`` copying contiguous GPU ``src`` (FP32/BF16/FP16) into FP32 ``dst``."""
    import sleek

    dt_src = _norm_grad_dtype(dtype_name(src))
    dt_dst = dtype_name(dst)
    if dt_dst != "float32":
        raise ValueError(f"pack_grad_to_f32 requires float32 dst, got {dt_dst!r}")
    if not src.is_contiguous() or not dst.is_contiguous():
        raise ValueError("pack_grad_to_f32 requires contiguous CUDA tensors")
    numel = int(src.numel())
    if numel != int(dst.numel()):
        raise ValueError(f"pack_grad_to_f32 numel mismatch: src={numel} vs dst={int(dst.numel())}")
    if numel == 0:
        return
    eff_target = str(resolve_target(target))
    dev = int(sleek.cuda.current_device())
    kname, cubin, _stats, _ptx = compile_pack_grad_to_f32_cubin(eff_target, dt_src, allow_spill=allow_spill)
    nk = get_native_kernel("sleek.autograd.ddp", (eff_target, kname, dev), kname, cubin)
    grid_x = (numel + _DDP_BLOCK_THREADS - 1) // _DDP_BLOCK_THREADS
    nk.launch((grid_x, 1, 1), (_DDP_BLOCK_THREADS, 1, 1), [src, dst, ("u32", numel)], stream=stream)


def unpack_f32_scale_to_grad(
    src: Any,
    dst: Any,
    scale: float,
    *,
    target: str | None = None,
    stream: Any = None,
    allow_spill: bool = False,
) -> None:
    """Launch ``unpack_f32_scale_to_grad`` scaling FP32 ``src * scale`` into contiguous GPU ``dst``."""
    import sleek

    dt_src = dtype_name(src)
    dt_dst = _norm_grad_dtype(dtype_name(dst))
    if dt_src != "float32":
        raise ValueError(f"unpack_f32_scale_to_grad requires float32 src, got {dt_src!r}")
    if not src.is_contiguous() or not dst.is_contiguous():
        raise ValueError("unpack_f32_scale_to_grad requires contiguous CUDA tensors")
    numel = int(src.numel())
    if numel != int(dst.numel()):
        raise ValueError(f"unpack_f32_scale_to_grad numel mismatch: src={numel} vs dst={int(dst.numel())}")
    if numel == 0:
        return
    eff_target = str(resolve_target(target))
    dev = int(sleek.cuda.current_device())
    kname, cubin, _stats, _ptx = compile_unpack_f32_scale_to_grad_cubin(eff_target, dt_dst, allow_spill=allow_spill)
    nk = get_native_kernel("sleek.autograd.ddp", (eff_target, kname, dev), kname, cubin)
    grid_x = (numel + _DDP_BLOCK_THREADS - 1) // _DDP_BLOCK_THREADS
    nk.launch(
        (grid_x, 1, 1),
        (_DDP_BLOCK_THREADS, 1, 1),
        [src, dst, ("u32", numel), ("f32", float(scale))],
        stream=stream,
    )


# ------------------------------------------------------------------------------ StaticDDPBucket (GPU)


class StaticDDPBucket:
    """Static, address-pinned FP32 DDP gradient bucket with zero-allocation ``CUDAGraph`` pack/allreduce/unpack."""

    def __init__(
        self,
        grads: dict[str, Any],
        wrt_names: Sequence[str],
        dist_group: Any,
        *,
        scale: float | None = None,
        locality_domain: int | None = None,
        target: str | None = None,
        allow_spill: bool = False,
    ) -> None:
        import sleek

        self.rank, self.world_size = validate_dist_group(dist_group)
        self.dist_group = dist_group
        self.backend = dist_backend_name(dist_group)
        self.wrt_names = tuple(wrt_names)
        if not self.wrt_names:
            raise ValueError("StaticDDPBucket requires at least one trainable parameter gradient")
        self.scale = (1.0 / float(self.world_size)) if scale is None else float(scale)

        items = [(wn, tuple(int(d) for d in grads[wn].shape)) for wn in self.wrt_names]
        self.layout = build_ddp_layout(items)
        self.total_elems = int(self.layout.total)
        self.nbytes = self.total_elems * 4
        self._is_multicast = is_multicast_group(dist_group)

        if self._is_multicast:
            avail = int(dist_group.nbytes)
            if self.nbytes > avail:
                raise ValueError(
                    f"StaticDDPBucket requires {self.nbytes} bytes ({self.total_elems} FP32 elems), "
                    f"exceeding MulticastRank payload nbytes={avail}. "
                    f"Allocate MulticastRank with nbytes >= {self.nbytes}."
                )
            self.arena: Arena | None = None
            self.bucket = dist_group.local_tensor((self.total_elems,), sleek.float32, offset=0)
            self.bucket.fill_(0.0)
            self.views: dict[str, Any] = {
                r.name: self.bucket[r.offset : r.offset + r.numel].view(r.shape) for r in self.layout.regions
            }
        else:
            self.arena = Arena(
                self.layout,
                {"ddp": sleek.float32},
                device="cuda",
                locality_domain=locality_domain,
            )
            self.bucket = self.arena.storage("ddp")
            self.bucket.pin_address()
            self.views = dict(self.arena.views("ddp"))

        self.target = str(resolve_target(target))
        dev = int(sleek.cuda.current_device())
        self._pack_ops: list[tuple[Any, int, list[Any]]] = []
        self._unpack_ops: list[tuple[Any, int, list[Any]]] = []
        for wn in self.wrt_names:
            g = grads[wn]
            v = self.views[wn]
            if not g.is_contiguous():
                raise ValueError(f"StaticDDPBucket: gradient {wn!r} must be contiguous on CUDA")
            numel = int(g.numel())
            if numel == 0:
                continue
            dt_g = _norm_grad_dtype(dtype_name(g))
            grid_x = (numel + _DDP_BLOCK_THREADS - 1) // _DDP_BLOCK_THREADS
            kp_name, kp_cubin, _sp, _pp = compile_pack_grad_to_f32_cubin(
                self.target, dt_g, allow_spill=allow_spill
            )
            ku_name, ku_cubin, _su, _pu = compile_unpack_f32_scale_to_grad_cubin(
                self.target, dt_g, allow_spill=allow_spill
            )
            nk_pack = get_native_kernel("sleek.autograd.ddp", (self.target, kp_name, dev), kp_name, kp_cubin)
            nk_unpack = get_native_kernel("sleek.autograd.ddp", (self.target, ku_name, dev), ku_name, ku_cubin)
            self._pack_ops.append((nk_pack, grid_x, [g, v, ("u32", numel)]))
            self._unpack_ops.append((nk_unpack, grid_x, [v, g, ("u32", numel), ("f32", self.scale)]))

    def run_pack(self, *, stream: Any = None) -> None:
        """Pack every parameter gradient into its 16-byte-aligned FP32 bucket slice (0 allocations)."""
        if _capture.depth:
            _capture.keep(self, self.bucket)
        for nk, grid_x, args in self._pack_ops:
            nk.launch((grid_x, 1, 1), (_DDP_BLOCK_THREADS, 1, 1), args, stream=stream)

    def enqueue_all_reduce(self, *, stream: Any = None) -> None:
        """Enqueue the FP32 bucket sum AllReduce across ranks (0 allocations, ``CUDAGraph``-capturable)."""
        if _capture.depth:
            _capture.keep(self, self.bucket, self.dist_group)
        if self._is_multicast:
            self.dist_group.all_reduce(
                self.total_elems,
                dtype="float32",
                offset=0,
                stream=stream,
                graph_barrier=True,
            )
        else:
            self.dist_group.all_reduce(self.bucket, op="sum", stream=stream)

    def run_collective(self, *, stream: Any = None) -> None:
        """Run the configured distributed collective over the static FP32 bucket."""
        self.enqueue_all_reduce(stream=stream)

    def run_unpack_avg(self, *, stream: Any = None) -> None:
        """Unpack and scale ``bucket * scale`` back into each parameter's gradient tensor (0 allocations)."""
        if _capture.depth:
            _capture.keep(self, self.bucket)
        for nk, grid_x, args in self._unpack_ops:
            nk.launch((grid_x, 1, 1), (_DDP_BLOCK_THREADS, 1, 1), args, stream=stream)


# ------------------------------------------------------------------------------ Single-GPU NoOp & Multi-Thread Sim


class NoOpDDPGroup:
    """Single-rank ``CUDAGraph``-capturable no-op DDP group for verifying DDP graph capture on 1 GPU.

    ``all_reduce`` leaves the FP32 bucket untouched (zero allocations, zero host syncs), so
    ``ddp_unpack_avg`` cleanly scales every gradient by ``1 / world_size`` inside the captured graph.
    """

    backend: str = "simulated"
    graph_capturable: bool = True

    def __init__(self, world_size: int = 2, *, rank: int = 0) -> None:
        ws = int(world_size)
        rk = int(rank)
        if isinstance(world_size, bool) or ws < 1:
            raise ValueError(f"NoOpDDPGroup world_size must be >= 1, got {world_size!r}")
        if isinstance(rank, bool) or not (0 <= rk < ws):
            raise ValueError(f"NoOpDDPGroup rank must be in [0, {ws}), got {rank!r}")
        self._world_size = ws
        self._rank = rk
        self.all_reduce_calls: int = 0
        self.broadcast_calls: int = 0

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    def all_reduce(self, tensor: Any, *, op: str = "sum", out: Any = None, stream: Any = None) -> Any:
        del op, stream
        self.all_reduce_calls += 1
        if out is not None and out is not tensor:
            out.copy_(tensor)
            return out
        return tensor

    def broadcast(self, tensor: Any, *, root: int = 0, out: Any = None, stream: Any = None) -> Any:
        del root, stream
        self.broadcast_calls += 1
        if out is not None and out is not tensor:
            out.copy_(tensor)
            return out
        return tensor

    def all_reduce_numpy(
        self,
        grads: dict[str, np.ndarray] | np.ndarray,
        *,
        op: str = "avg",
    ) -> dict[str, np.ndarray] | np.ndarray:
        scale = (1.0 / float(self._world_size)) if op in ("avg", "mean") else 1.0
        if isinstance(grads, dict):
            return {k: _scale_np_preserving_dtype(v, scale) for k, v in grads.items()}
        return _scale_np_preserving_dtype(grads, scale)


def _np_to_f64(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype == np.uint16:
        return bf16_u16_to_f32(a).astype(np.float64)
    return a.astype(np.float64, copy=False)


def _f64_to_orig_dtype(arr_f64: np.ndarray, orig_dtype: np.dtype) -> np.ndarray:
    if orig_dtype == np.uint16:
        return f32_to_bf16_u16(arr_f64.astype(np.float32))
    return arr_f64.astype(orig_dtype, copy=True)


def _scale_np_preserving_dtype(arr: np.ndarray, scale: float) -> np.ndarray:
    a = np.asarray(arr)
    return _f64_to_orig_dtype(_np_to_f64(a) * float(scale), a.dtype)


class SimulatedDDPRank:
    """One rank handle inside a :class:`SimulatedDDPTeam` (CPU and single-GPU multi-thread verification)."""

    backend: str = "simulated"
    graph_capturable: bool = False

    def __init__(self, team: "SimulatedDDPTeam", rank: int) -> None:
        self._team = team
        self._rank = int(rank)

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._team.world_size

    @property
    def _gpu_lock(self) -> threading.RLock:
        return self._team._gpu_lock

    def barrier(self) -> None:
        """Synchronize all simulated ranks."""
        self._team._barrier.wait()

    def all_reduce_numpy(
        self,
        grads: dict[str, np.ndarray] | np.ndarray,
        *,
        op: str = "avg",
    ) -> dict[str, np.ndarray] | np.ndarray:
        """Synchronize and reduce NumPy gradient dict/array across all ranks in deterministic rank order."""
        team = self._team
        if isinstance(grads, dict):
            keys = sorted(grads.keys())
            team._slots[self._rank] = {k: _np_to_f64(grads[k]) for k in keys}
            team._barrier.wait()
            if self._rank == 0:
                denom = float(team.world_size) if op in ("avg", "mean") else 1.0
                reduced: dict[str, np.ndarray] = {}
                for k in keys:
                    acc = np.zeros_like(team._slots[0][k], dtype=np.float64)
                    for r in range(team.world_size):
                        acc += team._slots[r][k]
                    if denom != 1.0:
                        acc /= denom
                    reduced[k] = acc
                team._result = reduced
            team._barrier.wait()
            out = {k: _f64_to_orig_dtype(team._result[k], np.asarray(grads[k]).dtype) for k in keys}
            team._barrier.wait()
            return out

        arr = np.asarray(grads)
        team._slots[self._rank] = _np_to_f64(arr)
        team._barrier.wait()
        if self._rank == 0:
            acc = np.zeros_like(team._slots[0], dtype=np.float64)
            for r in range(team.world_size):
                acc += team._slots[r]
            if op in ("avg", "mean"):
                acc /= float(team.world_size)
            team._result = acc
        team._barrier.wait()
        out_arr = _f64_to_orig_dtype(team._result, arr.dtype)
        team._barrier.wait()
        return out_arr

    def all_reduce(self, tensor: Any, *, op: str = "sum", out: Any = None, stream: Any = None) -> Any:
        """AllReduce a CUDA ``sleek.Tensor`` or NumPy array across all simulated ranks via host barrier."""
        del stream
        if isinstance(tensor, np.ndarray):
            res = self.all_reduce_numpy(tensor, op=op)
            dst = tensor if out is None else out
            dst[...] = res
            return dst

        import sleek

        dst = tensor if out is None else out
        team = self._team
        dt_nm = dtype_name(tensor)
        is_bf16 = dt_nm == "bfloat16"
        is_fp16 = dt_nm == "float16"
        with team._gpu_lock:
            sleek.cuda.synchronize()
            if is_bf16:
                raw = bf16_u16_to_f32(tensor.view(sleek.uint16).cpu().numpy()).astype(np.float64)
            else:
                raw = np.asarray(tensor.cpu().numpy(), dtype=np.float64)
        team._slots[self._rank] = raw
        team._barrier.wait()
        if self._rank == 0:
            acc = np.zeros_like(team._slots[0], dtype=np.float64)
            for r in range(team.world_size):
                acc += team._slots[r]
            if op in ("avg", "mean"):
                acc /= float(team.world_size)
            team._result = acc.astype(np.float32)
        team._barrier.wait()
        res_f32 = team._result
        with team._gpu_lock:
            if is_bf16:
                host = sleek.from_numpy(np.ascontiguousarray(f32_to_bf16_u16(res_f32), dtype=np.uint16))
                dst.view(sleek.uint16).copy_(host)
            elif is_fp16:
                host = sleek.from_numpy(np.ascontiguousarray(res_f32.astype(np.float16), dtype=np.float16))
                dst.copy_(host)
            else:
                host = sleek.from_numpy(np.ascontiguousarray(res_f32, dtype=np.float32))
                dst.copy_(host)
            sleek.cuda.synchronize()
        team._barrier.wait()
        return dst

    def broadcast(self, tensor: Any, *, root: int = 0, out: Any = None, stream: Any = None) -> Any:
        """Broadcast a CUDA ``sleek.Tensor`` or NumPy array from ``root`` to all simulated ranks."""
        del stream
        team = self._team
        root_r = int(root)
        if not (0 <= root_r < team.world_size):
            raise ValueError(f"broadcast root={root_r} out of range for world_size={team.world_size}")

        if isinstance(tensor, np.ndarray):
            dst = tensor if out is None else out
            if self._rank == root_r:
                team._bcast_buf = np.array(tensor, copy=True)
            team._barrier.wait()
            if self._rank != root_r or out is not None:
                dst[...] = team._bcast_buf
            team._barrier.wait()
            return dst

        import sleek

        dst = tensor if out is None else out
        is_bf16 = dtype_name(tensor) == "bfloat16"
        if self._rank == root_r:
            with team._gpu_lock:
                sleek.cuda.synchronize()
                if is_bf16:
                    team._bcast_buf = np.ascontiguousarray(tensor.view(sleek.uint16).cpu().numpy()).copy()
                else:
                    team._bcast_buf = np.ascontiguousarray(tensor.cpu().numpy()).copy()
        team._barrier.wait()
        if self._rank != root_r or out is not None:
            with team._gpu_lock:
                host = sleek.from_numpy(team._bcast_buf)
                if is_bf16:
                    dst.view(sleek.uint16).copy_(host)
                else:
                    dst.copy_(host)
                sleek.cuda.synchronize()
        team._barrier.wait()
        return dst


class SimulatedDDPTeam:
    """In-process ``world_size``-rank barrier team for $0.00 CPU and single-GPU multi-thread DDP tests."""

    def __init__(self, world_size: int = 2, *, timeout: float = 60.0) -> None:
        ws = int(world_size)
        if isinstance(world_size, bool) or ws < 1:
            raise ValueError(f"SimulatedDDPTeam world_size must be >= 1, got {world_size!r}")
        self.world_size = ws
        self._barrier = threading.Barrier(ws, timeout=float(timeout))
        self._gpu_lock = threading.RLock()
        self._slots: list[Any] = [None] * ws
        self._result: Any = None
        self._bcast_buf: Any = None
        self._ranks: tuple[SimulatedDDPRank, ...] = tuple(SimulatedDDPRank(self, r) for r in range(ws))

    @property
    def ranks(self) -> tuple[SimulatedDDPRank, ...]:
        return self._ranks

    def rank(self, r: int) -> SimulatedDDPRank:
        return self._ranks[int(r)]

    def __len__(self) -> int:
        return self.world_size

    def __getitem__(self, idx: int) -> SimulatedDDPRank:
        return self._ranks[idx]

    def __iter__(self) -> Iterator[SimulatedDDPRank]:
        return iter(self._ranks)

    def run(self, fn: Any) -> list[Any]:
        """Execute ``fn(rank, ddp_group)`` concurrently across all ranks and return per-rank results."""
        self._barrier.reset()
        results: list[Any] = [None] * self.world_size
        errors: list[BaseException | None] = [None] * self.world_size

        def _worker(r: int) -> None:
            try:
                results[r] = fn(r, self._ranks[r])
            except BaseException as exc:  # noqa: BLE001
                errors[r] = exc
                self._barrier.abort()

        threads = [threading.Thread(target=_worker, args=(r,), daemon=True) for r in range(self.world_size)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        for exc in errors:
            if exc is not None:
                raise exc
        return results


__all__ = [
    "NoOpDDPGroup",
    "SimulatedDDPRank",
    "SimulatedDDPTeam",
    "StaticDDPBucket",
    "build_ddp_layout",
    "compile_pack_grad_to_f32_cubin",
    "compile_unpack_f32_scale_to_grad_cubin",
    "dist_backend_name",
    "estimate_ddp_bucket_bytes",
    "generate_pack_grad_to_f32_ptx",
    "generate_unpack_f32_scale_to_grad_ptx",
    "is_multicast_group",
    "pack_grad_to_f32",
    "unpack_f32_scale_to_grad",
    "validate_dist_group",
]
