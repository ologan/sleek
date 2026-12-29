# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CUDA VMM Multicast engines (``MulticastArena``, ``MulticastRank``) and Unix-socket FD IPC."""
from __future__ import annotations

import array
import math
import os
import socket
import stat
import struct
import sys
import time
import weakref
from collections.abc import Callable, Sequence
from typing import Any

from .. import _capture, _dtype, _native, cuda
from .._errors import CaptureError
from .._tensor import Tensor, _from_foreign_cuda_ptr, zeros as _tensor_zeros
from ..ptx import dtype_name, get_native_kernel, resolve_target
from ._ptx import (
    _normalize_multimem_dtype,
    compile_multimem_all_reduce,
    compile_multimem_all_reduce_rms_norm,
)
from ._topology import _require_native

_MULTIMEM_BLOCK_THREADS = 256
_DEFAULT_MAX_BARRIER_CTAS = 64
_SIGNAL_REGION_BYTES = 256
_SIGNAL_ALIGN = 256


def _align_up_int(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def _signal_layout(nbytes: int, max_barrier_ctas: int) -> tuple[int, int]:
    return _align_up_int(nbytes, _SIGNAL_ALIGN), max(_SIGNAL_REGION_BYTES, _align_up_int(max_barrier_ctas * 8, _SIGNAL_ALIGN))


def _dist_attr(name: str, default: Any) -> Any:
    """Resolve package-level override when callers or tests monkeypatch ``sleek.dist.<name>``."""
    pkg = sys.modules.get(__package__ or "")
    return getattr(pkg, name, default) if pkg is not None else default


def _prepare_htod_bytes(data: Any, offset: int, payload_nbytes: int, signal_offset: int, who: str) -> tuple[int, bytes]:
    off = int(offset)
    raw = data.tobytes() if hasattr(data, "tobytes") and not isinstance(data, (bytes, bytearray)) else bytes(data)
    if off < 0 or off + len(raw) > payload_nbytes:
        raise ValueError(
            f"{who}.copy_htod range [{off}, {off + len(raw)}) exceeds payload "
            f"nbytes={payload_nbytes} (barrier signal region at offset {signal_offset} is protected)"
        )
    return off, raw


def _check_dtoh_args(nbytes: int | None, offset: int, default_nbytes: int, who: str) -> tuple[int, int]:
    off = int(offset)
    n = default_nbytes if nbytes is None else int(nbytes)
    if off < 0 or n < 0:
        raise ValueError(f"{who}.copy_dtoh requires non-negative offset and nbytes, got ({off}, {n})")
    return off, n


def _extract_aligned_ptr(
    obj: Any, label: str, *, allow_null: bool, expected_dtype: str | None = "bfloat16"
) -> tuple[int, Any | None]:
    """Validate and extract a 16-byte aligned CUDA device pointer from a tensor or integer."""
    if obj is None:
        if allow_null:
            return 0, None
        raise ValueError(f"{label} must be a non-null CUDA tensor or device pointer")
    if hasattr(obj, "data_ptr"):
        if getattr(obj, "is_cuda", True) is False:
            raise ValueError(f"{label} must reside on CUDA")
        if callable(getattr(obj, "is_contiguous", None)) and not obj.is_contiguous():
            raise ValueError(f"{label} must be contiguous")
        if expected_dtype is not None and dtype_name(obj) != expected_dtype:
            raise ValueError(f"{label} expects dtype={expected_dtype!r}, got {dtype_name(obj)!r}")
        p_int, keep = int(obj.data_ptr()), obj
    elif isinstance(obj, int) and not isinstance(obj, bool):
        p_int, keep = int(obj), None
    else:
        raise TypeError(f"{label} must be a CUDA tensor, int device pointer, or None; got {type(obj).__name__}")
    if p_int < 0 or (not allow_null and p_int == 0):
        raise ValueError(f"{label} must be a non-null device pointer, got {p_int:#x}")
    if (p_int & 0xF) != 0:
        raise ValueError(f"{label}={p_int:#x} is not 16-byte aligned (required for vectorized v4.bf16x2/v4.b32)")
    return p_int, keep


def _validate_local_tensor_view(
    base_ptr: int, payload_nbytes: int, shape: Sequence[int], dtype: Any, offset: int, owner: Any, *, who: str
) -> Tensor:
    off = int(offset)
    if off < 0 or (off & 0xF) != 0:
        raise ValueError(f"{who}.local_tensor: offset={off} must be non-negative and 16-byte aligned")
    if base_ptr == 0:
        raise RuntimeError(f"{who}.local_tensor: backing local pointer is null")
    ptr = base_ptr + off
    if (ptr & 0xF) != 0:
        raise ValueError(f"{who}.local_tensor: effective address {ptr:#x} is not 16-byte aligned")
    shape_t = tuple(int(s) for s in shape)
    if any(s < 0 for s in shape_t):
        raise ValueError(f"{who}.local_tensor: shape dimensions must be non-negative, got {shape_t}")
    dt = dtype if isinstance(dtype, _dtype.dtype) else _dtype.by_name(dtype)
    req_bytes = (math.prod(shape_t) if shape_t else 1) * dt.itemsize
    if off + req_bytes > payload_nbytes:
        raise ValueError(
            f"{who}.local_tensor: range [{off}, {off + req_bytes}) exceeds payload nbytes={payload_nbytes} "
            "(barrier signal region is protected)"
        )
    return _from_foreign_cuda_ptr(ptr, shape_t, dt, owner, address_pinned=True)


def _validate_all_reduce_params(
    n_elems: int, dtype: str, offset: int, payload_nbytes: int, world_size: int, max_barrier_ctas: int,
    grid_ctas: int | None, *, has_barrier: bool, who: str,
) -> tuple[str, int, int, int]:
    off = int(offset)
    if off < 0 or (off & 0xF) != 0:
        raise ValueError(f"{who}.all_reduce: offset={off} must be non-negative and 16-byte aligned")
    norm, n = _normalize_multimem_dtype(dtype), int(n_elems)
    if n < 0 or n > 0xFFFFFFFF:
        raise ValueError(f"n_elems must be in [0, 0xFFFFFFFF], got {n}")
    elem_bytes = 2 if norm == "bfloat16" else 4
    if norm == "bfloat16" and (n % 2 != 0):
        raise ValueError(f"multimem_all_reduce(bfloat16) requires even n_elems, got {n}")
    if off + n * elem_bytes > payload_nbytes:
        raise ValueError(f"offset={off} + n_elems={n} ({n * elem_bytes} B) exceeds payload nbytes={payload_nbytes}")
    vecs = max(1, (n + (7 if norm == "bfloat16" else 3)) // (8 if norm == "bfloat16" else 4))
    per_rank_vecs = max(1, (vecs + world_size - 1) // world_size)
    default_ctas = min(max_barrier_ctas, max(1, (per_rank_vecs + _MULTIMEM_BLOCK_THREADS - 1) // _MULTIMEM_BLOCK_THREADS))
    ctas = default_ctas if grid_ctas is None else int(grid_ctas)
    if ctas < 1 or ctas > 0xFFFFFFFF:
        raise ValueError(f"grid_ctas must be in [1, 0xFFFFFFFF], got {ctas}")
    if has_barrier and ctas > max_barrier_ctas:
        raise ValueError(f"grid_ctas={ctas} exceeds max_barrier_ctas={max_barrier_ctas}")
    return norm, n, off, ctas


def _validate_rms_norm_params(
    rows: int, cols: int, offset: int, payload_nbytes: int, max_barrier_ctas: int,
    grid_ctas: int | None, *, has_barrier: bool, who: str,
) -> tuple[int, int, int, int, int]:
    off = int(offset)
    if off < 0 or (off & 0xF) != 0:
        raise ValueError(f"{who}.all_reduce_rms_norm: offset={off} must be non-negative and 16-byte aligned")
    mi, di = int(rows), int(cols)
    if mi <= 0 or mi > 0xFFFFFFFF or di <= 0 or di > 0xFFFFFFFF or (di % 2 != 0):
        raise ValueError(f"all_reduce_rms_norm requires 1 <= m <= 0xFFFFFFFF and even d, got m={mi}, d={di}")
    if (mi >= 2 or di >= 8) and (di % 8 != 0):
        raise ValueError(f"all_reduce_rms_norm requires d % 8 == 0 when m >= 2 or d >= 8 (got m={mi}, d={di})")
    if off + mi * di * 2 > payload_nbytes:
        raise ValueError(f"offset={off} + [{mi}, {di}] BF16 ({mi * di * 2} B) exceeds payload nbytes={payload_nbytes}")
    ctas = min(mi, max_barrier_ctas) if grid_ctas is None else int(grid_ctas)
    if ctas < 1 or ctas > 0xFFFFFFFF:
        raise ValueError(f"grid_ctas must be in [1, 0xFFFFFFFF], got {ctas}")
    if has_barrier and ctas > max_barrier_ctas:
        raise ValueError(f"grid_ctas={ctas} exceeds max_barrier_ctas={max_barrier_ctas}")
    smem_bytes = di * 2
    if smem_bytes > 0xFFFFFFFF:
        raise ValueError(f"dynamic shared memory requirement {smem_bytes} B exceeds u32::MAX")
    return mi, di, off, ctas, smem_bytes


def _compile_multimem_cached(
    cache: dict[tuple[Any, ...], tuple[bytes, dict[str, int], str]],
    target: str, kind: str, norm_dtype: str | None, *, wb: bool, gb: bool,
) -> tuple[bytes, dict[str, int], str]:
    ck = (kind, norm_dtype, wb, gb)
    hit = cache.get(ck)
    if hit is not None:
        return hit
    if kind == "all_reduce":
        fn = _dist_attr("compile_multimem_all_reduce", compile_multimem_all_reduce)
        comp = (
            fn(target, dtype=norm_dtype or "bfloat16", with_barrier=False, graph_barrier=True)
            if gb
            else fn(target, dtype=norm_dtype or "bfloat16", with_barrier=wb)
        )
    else:
        fn = _dist_attr("compile_multimem_all_reduce_rms_norm", compile_multimem_all_reduce_rms_norm)
        comp = fn(target, with_barrier=False, graph_barrier=True) if gb else fn(target, with_barrier=wb)
    cache[ck] = comp
    return comp


def _resolve_arena_barrier_mode(with_barrier: bool | None, graph_barrier: bool, who: str) -> tuple[bool, bool]:
    gb = bool(graph_barrier)
    wb = (not gb) if with_barrier is None else bool(with_barrier)
    if wb and gb:
        raise ValueError(f"{who}: with_barrier=True and graph_barrier=True are mutually exclusive")
    if wb and _capture.depth > 0:
        raise CaptureError(
            f"{who}(with_barrier=True) cannot be captured into a CUDAGraph; "
            "pass graph_barrier=True or with_barrier=False."
        )
    return wb, gb


# ------------------------------------------------------------------------------ Unix Socket FD IPC (SCM_RIGHTS)


def _send_fd_with_meta(sock: socket.socket, fd: int, payload: bytes) -> None:
    if isinstance(fd, bool) or not isinstance(fd, int) or fd < 0:
        raise ValueError(f"send_fd_ipc: fd must be a non-negative int, got {fd!r}")
    data = bytes(payload)
    if not data:
        raise ValueError("send_fd_ipc: payload must be non-empty for SCM_RIGHTS")
    fds = array.array("i", [int(fd)])
    sock.sendmsg([data], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, fds.tobytes())])


def _recv_fd_with_meta(sock: socket.socket, max_payload: int = 64) -> tuple[int, bytes]:
    fds = array.array("i")
    cmsg_flags = int(getattr(socket, "MSG_CMSG_CLOEXEC", 0))
    msg, ancdata, flags, _addr = sock.recvmsg(max(1, int(max_payload)), socket.CMSG_SPACE(fds.itemsize), cmsg_flags)
    if not msg:
        raise EOFError("recv_fd_ipc: peer closed Unix domain socket before sending file descriptor")
    if flags & getattr(socket, "MSG_CTRUNC", 0):
        raise RuntimeError("recv_fd_ipc: ancillary control message truncated (MSG_CTRUNC)")
    for cmsg_level, cmsg_type, cmsg_data in ancdata:
        if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
            raw = cmsg_data[: len(cmsg_data) - (len(cmsg_data) % fds.itemsize)]
            fds.frombytes(raw)
    if not fds:
        raise RuntimeError("recv_fd_ipc: no SCM_RIGHTS file descriptor received")
    for extra in fds[1:]:
        os.close(extra)
    return int(fds[0]), msg


def send_fd_ipc(sock: socket.socket, fd: int) -> None:
    """Send a POSIX file descriptor over a connected Unix domain socket using ``SCM_RIGHTS``."""
    _send_fd_with_meta(sock, fd, b"\x00")


def recv_fd_ipc(sock: socket.socket) -> int:
    """Receive a POSIX file descriptor from a connected Unix domain socket using ``SCM_RIGHTS``."""
    return _recv_fd_with_meta(sock, max_payload=16)[0]


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("init_multicast_rank_ipc: unexpected EOF during rendezvous handshake")
        buf.extend(chunk)
    return bytes(buf)


def _close_quiet(*socks: socket.socket | None) -> None:
    for s in socks:
        if s is not None:
            try:
                s.close()
            except OSError:
                pass


# ------------------------------------------------------------------------------ MulticastRank (Cross-Process VMM)


def _resident_cta_cap(stream: Any, fallback: int) -> int:
    """Return a conservative co-resident CTA ceiling for ``graph_barrier=True`` (prevents wave-2 deadlocks)."""
    cap = int(fallback)
    if stream is not None:
        sm = getattr(stream, "sm_count", None)
        if isinstance(sm, int) and sm > 0:
            cap = min(cap, sm)
    try:
        dev_sms = int(cuda.get_device_properties().multi_processor_count)
        if dev_sms > 0:
            cap = min(cap, dev_sms)
    except Exception:
        pass
    return max(1, cap)


class MulticastRank:
    """Single-rank cross-process CUDA VMM Multicast arena with ``CUDAGraph``-replayable ``multimem`` collectives."""

    def __init__(
        self, _native_rank: Any, *, rank: int, nbytes: int, signal_offset: int, signal_bytes: int,
        max_barrier_ctas: int = _DEFAULT_MAX_BARRIER_CTAS, target: str | None = None,
    ) -> None:
        self._rank_obj, self._rank, self._requested_nbytes = _native_rank, int(rank), int(nbytes)
        self._signal_offset, self._signal_bytes = int(signal_offset), int(signal_bytes)
        self._max_barrier_ctas = int(max_barrier_ctas)
        self._epoch_tensor: Any | None = None
        self._compiled: dict[tuple[Any, ...], tuple[bytes, dict[str, int], str]] = {}
        self._captured_graphs: list[weakref.ref[Any]] = []
        self._closed = False
        try:
            self._target = _dist_attr("resolve_target", resolve_target)(target, fallback="sm_100f") or "sm_100f"
        except Exception:
            self.close()
            raise

    @classmethod
    def create_root(
        cls, world_size: int, nbytes: int, *, rank: int = 0, device: int | None = None,
        target: str | None = None, max_barrier_ctas: int = _DEFAULT_MAX_BARRIER_CTAS,
    ) -> "MulticastRank":
        """Root rank: create a shareable multicast object for ``world_size`` processes and add ``device``."""
        ws, rk, nb, mbc = int(world_size), int(rank), int(nbytes), int(max_barrier_ctas)
        if ws <= 0 or not (0 <= rk < ws) or nb <= 0 or mbc <= 0:
            raise ValueError(f"MulticastRank.create_root: invalid args (rank={rk}, world_size={ws}, nbytes={nb})")
        cur_dev = cuda.current_device()
        dev = cur_dev if device is None else int(device)
        if dev != cur_dev:
            raise ValueError(
                f"MulticastRank.create_root: device={dev} does not match process current_device()={cur_dev}; "
                f"set SLEEK_CUDA_DEVICE={dev} before importing sleek in this rank process"
            )
        sig_off, sig_bytes = _signal_layout(nb, mbc)
        native_rank = _require_native("MulticastRank").create_root(ws, sig_off + sig_bytes, dev)
        return cls(
            native_rank, rank=rk, nbytes=nb, signal_offset=sig_off, signal_bytes=sig_bytes,
            max_barrier_ctas=mbc, target=target,
        )

    @classmethod
    def import_peer(
        cls, fd: int, rank: int, world_size: int, nbytes: int, aligned_size: int, granularity: int, *,
        device: int | None = None, target: str | None = None, max_barrier_ctas: int = _DEFAULT_MAX_BARRIER_CTAS,
    ) -> "MulticastRank":
        """Peer rank: import the root's POSIX FD and add ``device`` (caller retains ownership of ``fd``)."""
        ws, rk, nb, mbc = int(world_size), int(rank), int(nbytes), int(max_barrier_ctas)
        if ws <= 0 or not (0 <= rk < ws) or nb <= 0 or mbc <= 0:
            raise ValueError(f"MulticastRank.import_peer: invalid args (rank={rk}, world_size={ws}, nbytes={nb})")
        sig_off, sig_bytes = _signal_layout(nb, mbc)
        if sig_off + sig_bytes > int(aligned_size):
            raise ValueError(f"MulticastRank.import_peer: payload + signal ({sig_off + sig_bytes} B) > {aligned_size}")
        cur_dev = cuda.current_device()
        dev = cur_dev if device is None else int(device)
        if dev != cur_dev:
            raise ValueError(
                f"MulticastRank.import_peer: device={dev} does not match process current_device()={cur_dev}; "
                f"set SLEEK_CUDA_DEVICE={dev} before importing sleek in this rank process"
            )
        native_rank = _require_native("MulticastRank").import_peer(int(fd), ws, int(aligned_size), int(granularity), dev)
        return cls(
            native_rank, rank=rk, nbytes=nb, signal_offset=sig_off, signal_bytes=sig_bytes,
            max_barrier_ctas=mbc, target=target,
        )

    def _alloc_epoch_tensor(self) -> Any:
        return _tensor_zeros((self._max_barrier_ctas,), dtype=_dtype.uint32, device="cuda", address_pinned=True)

    def export_fd(self) -> int:
        if self._closed:
            raise RuntimeError("MulticastRank has been closed")
        return int(self._rank_obj.export_fd())

    def bind_and_map(self) -> "MulticastRank":
        """Allocate local VMM memory, bind into ``mc_handle``, map ``mc_ptr``, and zero signal/epoch state."""
        if self._closed:
            raise RuntimeError("MulticastRank has been closed")
        self._rank_obj.bind_and_map()
        self._rank_obj.copy_htod(bytes(self._signal_bytes), self._signal_offset)
        if self._epoch_tensor is None:
            self._epoch_tensor = self._alloc_epoch_tensor()
            # Ensure async zero-init of _epoch_tensor on stream 0 completes before any non-blocking stream launches!
            st = cuda.current_stream()
            if hasattr(st, "synchronize"):
                st.synchronize()
        return self

    @property
    def rank(self) -> int: return self._rank
    @property
    def world_size(self) -> int: return int(self._rank_obj.world_size)
    @property
    def device(self) -> int: return int(self._rank_obj.device)
    @property
    def nbytes(self) -> int: return self._requested_nbytes
    @property
    def aligned_size(self) -> int: return int(self._rank_obj.aligned_size)
    @property
    def granularity(self) -> int: return int(self._rank_obj.granularity)
    @property
    def target(self) -> str: return self._target
    @property
    def signal_offset(self) -> int: return self._signal_offset
    @property
    def signal_bytes(self) -> int: return self._signal_bytes
    @property
    def max_barrier_ctas(self) -> int: return self._max_barrier_ctas
    @property
    def local_ptr(self) -> int: return int(self._rank_obj.local_ptr)
    @property
    def mc_ptr(self) -> int: return int(self._rank_obj.mc_ptr)
    @property
    def is_bound(self) -> bool: return (not self._closed) and bool(self._rank_obj.is_bound)

    def _require_bound(self) -> None:
        if self._closed:
            raise RuntimeError("MulticastRank has been closed")
        if not self.is_bound:
            raise RuntimeError("MulticastRank is not bound yet; call bind_and_map() first")

    def local_tensor(self, shape: Sequence[int], dtype: Any, offset: int = 0) -> Tensor:
        """Return a zero-copy ``address_pinned=True`` ``sleek.Tensor`` over ``local_ptr + offset``."""
        self._require_bound()
        return _validate_local_tensor_view(
            self.local_ptr, self._requested_nbytes, shape, dtype, offset, self, who="MulticastRank"
        )

    def copy_htod(self, data: Any, offset: int = 0) -> None:
        if self._closed:
            raise RuntimeError("MulticastRank has been closed")
        off, raw = _prepare_htod_bytes(data, offset, self._requested_nbytes, self._signal_offset, "MulticastRank")
        self._rank_obj.copy_htod(raw, off)

    def copy_dtoh(self, nbytes: int | None = None, offset: int = 0) -> bytes:
        if self._closed:
            raise RuntimeError("MulticastRank has been closed")
        off, n = _check_dtoh_args(nbytes, offset, self._requested_nbytes, "MulticastRank")
        return bytes(self._rank_obj.copy_dtoh(n, off))

    def _get_kernel(self, kind: str, norm_dtype: str | None, *, graph_barrier: bool) -> tuple[Any, dict[str, int]]:
        cubin, stats, kname = _compile_multimem_cached(
            self._compiled, self._target, kind, norm_dtype, wb=False, gb=bool(graph_barrier)
        )
        nk_fn = _dist_attr("get_native_kernel", get_native_kernel)
        nk = nk_fn("sleek.dist.multimem", (self._target, kname, self.device), kname, cubin)
        return nk, stats

    def _track_capture(self, *objs: Any) -> None:
        if not _capture.depth:
            return
        _capture.keep(*objs)
        active_g = cuda._active_graph()
        if active_g is not None:
            alive: list[weakref.ref[Any]] = []
            seen = False
            for ref in self._captured_graphs:
                g = ref()
                if g is not None:
                    alive.append(ref)
                    if g is active_g:
                        seen = True
            if not seen:
                alive.append(weakref.ref(active_g))
            self._captured_graphs = alive

    def all_reduce(
        self, n_elems: int, *, dtype: str = "bfloat16", offset: int = 0, stream: Any = None,
        graph_barrier: bool = True, grid_ctas: int | None = None,
    ) -> dict[str, int]:
        """Launch single-rank NVSwitch ``multimem`` AllReduce on ``stream`` (100% ``CUDAGraph``-capturable)."""
        self._require_bound()
        gb = bool(graph_barrier)
        eff_stream = cuda.current_stream() if stream is None else stream
        eff_cap = _resident_cta_cap(eff_stream, self._max_barrier_ctas) if gb else self._max_barrier_ctas
        norm, n, off, ctas = _validate_all_reduce_params(
            n_elems, dtype, offset, self._requested_nbytes, self.world_size, eff_cap, grid_ctas,
            has_barrier=gb, who="MulticastRank",
        )
        nk, stats = self._get_kernel("all_reduce", norm, graph_barrier=gb)
        mc_p = self.mc_ptr
        if gb:
            if self._epoch_tensor is None:
                raise RuntimeError("MulticastRank epoch buffer missing; call bind_and_map() first")
            args: list[tuple[str, Any]] = [
                ("u64", mc_p + off), ("u64", mc_p + self._signal_offset), ("u64", self.local_ptr + self._signal_offset),
                ("u64", int(self._epoch_tensor.data_ptr())), ("u32", n), ("u32", self._rank), ("u32", self.world_size),
            ]
        else:
            args = [("u64", mc_p + off), ("u32", n), ("u32", self._rank), ("u32", self.world_size)]
        self._track_capture(*((self, self._epoch_tensor, nk) if (gb and self._epoch_tensor is not None) else (self, nk)))
        nk.launch((ctas, 1, 1), (_MULTIMEM_BLOCK_THREADS, 1, 1), args, smem=0, stream=eff_stream)
        return stats

    def all_reduce_rms_norm(
        self, rows: int, cols: int, weight: Any, out: Any, *, residual: Any = None, residual_out: Any = None,
        eps: float = 1e-6, offset: int = 0, stream: Any = None, graph_barrier: bool = True,
        grid_ctas: int | None = None,
    ) -> dict[str, int]:
        """Launch 1-shot fused ``AllReduce + Residual + RMSNorm`` on ``stream`` (100% ``CUDAGraph``-capturable)."""
        self._require_bound()
        gb = bool(graph_barrier)
        eff_stream = cuda.current_stream() if stream is None else stream
        eff_cap = _resident_cta_cap(eff_stream, self._max_barrier_ctas) if gb else self._max_barrier_ctas
        mi, di, off, ctas, smem_bytes = _validate_rms_norm_params(
            rows, cols, offset, self._requested_nbytes, eff_cap, grid_ctas,
            has_barrier=gb, who="MulticastRank",
        )
        w_ptr, w_keep = _extract_aligned_ptr(weight, "weight", allow_null=False)
        o_ptr, o_keep = _extract_aligned_ptr(out, "out", allow_null=False)
        r_ptr, r_keep = _extract_aligned_ptr(residual, "residual", allow_null=True)
        ro_ptr, ro_keep = _extract_aligned_ptr(residual_out, "residual_out", allow_null=True)
        nk, stats = self._get_kernel("all_reduce_rms_norm", None, graph_barrier=gb)
        mc_p = self.mc_ptr
        if gb:
            if self._epoch_tensor is None:
                raise RuntimeError("MulticastRank epoch buffer missing; call bind_and_map() first")
            args: list[tuple[str, Any]] = [
                ("u64", mc_p + off), ("u64", r_ptr), ("u64", w_ptr), ("u64", o_ptr), ("u64", ro_ptr),
                ("u64", mc_p + self._signal_offset), ("u64", self.local_ptr + self._signal_offset),
                ("u64", int(self._epoch_tensor.data_ptr())), ("u32", mi), ("u32", di), ("f32", float(eps)),
                ("u32", self.world_size),
            ]
        else:
            args = [
                ("u64", mc_p + off), ("u64", r_ptr), ("u64", w_ptr), ("u64", o_ptr), ("u64", ro_ptr),
                ("u32", mi), ("u32", di), ("f32", float(eps)),
            ]
        keep = [self, nk, *[x for x in (w_keep, o_keep, r_keep, ro_keep) if x is not None]]
        if gb and self._epoch_tensor is not None:
            keep.append(self._epoch_tensor)
        self._track_capture(*keep)
        nk.launch((ctas, 1, 1), (_MULTIMEM_BLOCK_THREADS, 1, 1), args, smem=smem_bytes, stream=eff_stream)
        return stats

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self._rank, "world_size": self.world_size, "device": self.device, "target": self._target,
            "nbytes": self._requested_nbytes, "aligned_size": self.aligned_size, "granularity": self.granularity,
            "signal_offset": self._signal_offset, "signal_bytes": self._signal_bytes,
            "max_barrier_ctas": self._max_barrier_ctas, "is_bound": self.is_bound,
            "local_ptr": self.local_ptr if not self._closed else 0, "mc_ptr": self.mc_ptr if not self._closed else 0,
        }

    def explain(self) -> str:
        state = f"local_va={self.local_ptr:#x} | mc_va={self.mc_ptr:#x}" if self.is_bound else "unbound/closed"
        return (
            f"MulticastRank(rank={self._rank}/{self.world_size}, device=cuda:{self.device}, "
            f"target={self._target}, payload={self._requested_nbytes} B, aligned={self.aligned_size} B, "
            f"gran={self.granularity} B, {state})"
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        refs = self._captured_graphs
        self._captured_graphs = []
        live_graphs = [g for ref in refs if (g := ref()) is not None]
        if live_graphs:
            try:
                cuda.synchronize()
            except Exception:
                pass
            for g in live_graphs:
                try:
                    g.reset()
                except Exception:
                    pass
        self._epoch_tensor = None
        self._rank_obj.close()

    def __enter__(self) -> "MulticastRank": return self
    def __exit__(self, *_exc: object) -> None: self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __repr__(self) -> str:
        return (
            f"MulticastRank(rank={self._rank}, world_size={self.world_size}, device={self.device}, "
            f"nbytes={self._requested_nbytes}, aligned_size={self.aligned_size}, bound={self.is_bound})"
        )


def init_multicast_rank_ipc(
    rank: int, world_size: int, nbytes: int, *, device: int | None = None,
    sock_path: str | os.PathLike[str] | None = None, barrier: Callable[[], None] | None = None,
    target: str | None = None, max_barrier_ctas: int = _DEFAULT_MAX_BARRIER_CTAS, timeout: float = 30.0,
) -> MulticastRank:
    """Multi-process rendezvous creating and binding a :class:`MulticastRank` via Unix-socket ``SCM_RIGHTS``."""
    rk, ws = int(rank), int(world_size)
    if ws <= 0 or not (0 <= rk < ws):
        raise ValueError(f"init_multicast_rank_ipc: invalid rank={rk} for world_size={ws}")

    if ws == 1:
        mc = MulticastRank.create_root(1, nbytes, rank=0, device=device, target=target, max_barrier_ctas=max_barrier_ctas)
        try:
            if barrier is not None:
                barrier()
            return mc.bind_and_map()
        except Exception:
            mc.close()
            raise

    if sock_path is None or not str(sock_path).strip():
        raise ValueError("init_multicast_rank_ipc requires a non-empty sock_path when world_size > 1")
    sp, t_out = os.fspath(sock_path), float(timeout)
    if len(os.fsencode(sp)) > 107:
        raise ValueError(f"init_multicast_rank_ipc: AF_UNIX sock_path exceeds 107 bytes ({len(os.fsencode(sp))} B): {sp!r}")

    if rk == 0:
        mc = MulticastRank.create_root(ws, nbytes, rank=0, device=device, target=target, max_barrier_ctas=max_barrier_ctas)
        srv: socket.socket | None = None
        peers: list[socket.socket] = []
        bound_sock = False
        try:
            if os.path.lexists(sp):
                st_mode = os.lstat(sp).st_mode
                if not stat.S_ISSOCK(st_mode):
                    raise ValueError(f"init_multicast_rank_ipc: refusing to overwrite non-socket path {sp!r}")
                os.unlink(sp)
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.settimeout(t_out)
            srv.bind(sp)
            bound_sock = True
            srv.listen(ws)
            meta = struct.pack("<QQ", mc.aligned_size, mc.granularity)
            for _ in range(ws - 1):
                conn, _ = srv.accept()
                conn.settimeout(t_out)
                peers.append(conn)
                fd = mc.export_fd()
                try:
                    _send_fd_with_meta(conn, fd, meta)
                finally:
                    os.close(fd)
            for conn in peers:
                if _recv_exact(conn, 1) != b"R":
                    raise RuntimeError("init_multicast_rank_ipc: unexpected peer ACK in add phase")
            for conn in peers:
                conn.sendall(b"G")
            if barrier is not None:
                barrier()
            mc.bind_and_map()
            for conn in peers:
                if _recv_exact(conn, 1) != b"B":
                    raise RuntimeError("init_multicast_rank_ipc: unexpected peer ACK in bind phase")
            for conn in peers:
                conn.sendall(b"D")
            return mc
        except Exception:
            mc.close()
            raise
        finally:
            _close_quiet(*peers, srv)
            if bound_sock:
                try:
                    if os.path.lexists(sp):
                        os.unlink(sp)
                except OSError:
                    pass

    cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    cli.settimeout(t_out)
    deadline = time.monotonic() + t_out
    mc_peer: MulticastRank | None = None
    try:
        while True:
            try:
                cli.connect(sp)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"init_multicast_rank_ipc: timed out connecting to {sp!r}") from None
                time.sleep(0.005)
        fd, meta = _recv_fd_with_meta(cli, max_payload=64)
        try:
            if len(meta) != 16:
                raise RuntimeError(f"init_multicast_rank_ipc: expected 16-byte metadata, got {len(meta)} B")
            aligned_size, granularity = struct.unpack("<QQ", meta)
            mc_peer = MulticastRank.import_peer(
                fd, rk, ws, nbytes, aligned_size, granularity,
                device=device, target=target, max_barrier_ctas=max_barrier_ctas,
            )
        finally:
            os.close(fd)
        cli.sendall(b"R")
        if _recv_exact(cli, 1) != b"G":
            raise RuntimeError("init_multicast_rank_ipc: unexpected root signal before bind_and_map")
        if barrier is not None:
            barrier()
        mc_peer.bind_and_map()
        cli.sendall(b"B")
        if _recv_exact(cli, 1) != b"D":
            raise RuntimeError("init_multicast_rank_ipc: unexpected root signal after bind_and_map")
        return mc_peer
    except Exception:
        if mc_peer is not None:
            mc_peer.close()
        raise
    finally:
        _close_quiet(cli)


# ------------------------------------------------------------------------------ MulticastArena (Single-Process Multi-GPU)


class MulticastArena:
    """High-level single-process multi-GPU CUDA VMM Multicast arena + allowlisted PTX ``multimem`` engine."""

    def __init__(
        self, devices: Sequence[int], nbytes: int, *, target: str | None = None,
        max_barrier_ctas: int = _DEFAULT_MAX_BARRIER_CTAS, handle_types: int = 0,
    ) -> None:
        devs = [int(d) for d in devices]
        if not devs or int(nbytes) <= 0 or int(max_barrier_ctas) <= 0:
            raise ValueError("MulticastArena requires non-empty devices, positive nbytes, and positive max_barrier_ctas")

        self._devices = tuple(devs)
        self._requested_nbytes = int(nbytes)
        self._max_barrier_ctas = int(max_barrier_ctas)
        self._signal_offset, self._signal_bytes = _signal_layout(self._requested_nbytes, self._max_barrier_ctas)
        self._group = _require_native("MulticastGroup").create(
            devs, self._signal_offset + self._signal_bytes, int(handle_types)
        )
        self._target = ""
        self._streams: dict[int, int] = {}
        self._modules: dict[tuple[int, str], tuple[int, int]] = {}
        self._compiled: dict[tuple[Any, ...], tuple[bytes, dict[str, int], str]] = {}
        self._epoch_ptrs: dict[int, int] = {}
        self._barrier_expected = 0
        self._closed = False
        try:
            self._target = _dist_attr("resolve_target", resolve_target)(target, fallback="sm_100f") or "sm_100f"
            stream_create = _require_native("device_stream_create")
            for d in self._devices:
                self._streams[d] = int(stream_create(d, 0))
            self.reset_barrier()
        except Exception:
            self.close()
            raise

    @property
    def devices(self) -> tuple[int, ...]: return self._devices
    @property
    def world_size(self) -> int: return len(self._devices)
    @property
    def nbytes(self) -> int: return self._requested_nbytes
    @property
    def aligned_size(self) -> int: return int(self._group.aligned_size)
    @property
    def granularity(self) -> int: return int(self._group.granularity)
    @property
    def target(self) -> str: return self._target
    @property
    def signal_offset(self) -> int: return self._signal_offset
    @property
    def local_ptrs(self) -> list[int]: return [int(p) for p in self._group.local_ptrs]
    @property
    def mc_ptrs(self) -> list[int]: return [int(p) for p in self._group.mc_ptrs]
    def local_ptr(self, dev: int) -> int: return int(self._group.local_ptr(int(dev)))
    def mc_ptr(self, dev: int) -> int: return int(self._group.mc_ptr(int(dev)))
    def stream_handle(self, dev: int) -> int: return self._streams[int(dev)]

    def local_tensor(self, dev: int, shape: Sequence[int], dtype: Any, offset: int = 0) -> Tensor:
        """Return a zero-copy ``address_pinned=True`` ``sleek.Tensor`` over ``dev``'s local VMM buffer."""
        if self._closed:
            raise RuntimeError("MulticastArena has been closed")
        return _validate_local_tensor_view(
            self.local_ptr(dev), self._requested_nbytes, shape, dtype, offset, self, who="MulticastArena"
        )

    def _ensure_epoch_ptrs(self) -> dict[int, int]:
        if len(self._epoch_ptrs) == len(self._devices):
            return self._epoch_ptrs
        if _capture.depth > 0:
            raise CaptureError("MulticastArena graph_barrier epoch buffer must be allocated before CUDA graph capture")
        alloc_fn, htod_fn = _require_native("device_alloc"), _require_native("device_memcpy_htod")
        zeros = bytes(self._max_barrier_ctas * 4)
        for d in self._devices:
            if d not in self._epoch_ptrs:
                p = int(alloc_fn(d, len(zeros)))
                self._epoch_ptrs[d] = p
                htod_fn(d, p, zeros)
        return self._epoch_ptrs

    def init_graph_barrier(self) -> None:
        if self._closed:
            raise RuntimeError("MulticastArena has been closed")
        self._ensure_epoch_ptrs()

    def copy_htod(self, dev: int, data: Any, offset: int = 0) -> None:
        if self._closed:
            raise RuntimeError("MulticastArena has been closed")
        off, raw = _prepare_htod_bytes(data, offset, self._requested_nbytes, self._signal_offset, "MulticastArena")
        self._group.copy_htod(int(dev), raw, off)

    def copy_dtoh(self, dev: int, nbytes: int | None = None, offset: int = 0) -> bytes:
        if self._closed:
            raise RuntimeError("MulticastArena has been closed")
        off, n = _check_dtoh_args(nbytes, offset, self._requested_nbytes, "MulticastArena")
        return bytes(self._group.copy_dtoh(int(dev), n, off))

    def reset_barrier(self) -> None:
        if self._closed:
            raise RuntimeError("MulticastArena has been closed")
        zeros = bytes(self._signal_bytes)
        for d in self._devices:
            self._group.copy_htod(d, zeros, self._signal_offset)
        if self._epoch_ptrs:
            htod_fn, ep_zeros = _require_native("device_memcpy_htod"), bytes(self._max_barrier_ctas * 4)
            for d, p in self._epoch_ptrs.items():
                htod_fn(d, p, ep_zeros)
        self._barrier_expected = 0

    def _get_func(self, dev: int, key: str, cubin: bytes, kname: str) -> int:
        ck = (dev, key)
        hit = self._modules.get(ck)
        if hit is not None:
            return hit[1]
        mod = int(_require_native("device_module_load")(dev, cubin))
        try:
            func = int(_require_native("device_module_get_function")(dev, mod, kname))
        except Exception:
            mod_unload = getattr(_native, "device_module_unload", None)
            if mod_unload is not None:
                try:
                    mod_unload(dev, mod)
                except Exception:
                    pass
            raise
        self._modules[ck] = (mod, func)
        return func

    def _next_barrier_expected(self, ctas: int) -> int:
        nxt = self._barrier_expected + ctas * self.world_size
        if nxt > 0xFFFFFFFF:
            raise OverflowError(
                f"MulticastArena barrier counter overflow ({nxt} > 0xFFFFFFFF); call reset_barrier() first"
            )
        return nxt

    def all_reduce(
        self, n_elems: int, *, dtype: str = "bfloat16", streams: dict[int, int] | Sequence[int] | None = None,
        with_barrier: bool | None = None, graph_barrier: bool = False, grid_ctas: int | None = None, sync: bool = True,
    ) -> dict[str, int]:
        """Launch allowlisted PTX 8.8 1-shot NVSwitch ``multimem`` AllReduce across all devices in the arena."""
        if self._closed:
            raise RuntimeError("MulticastArena has been closed")
        wb, gb = _resolve_arena_barrier_mode(with_barrier, graph_barrier, "MulticastArena.all_reduce")
        norm, n, _, ctas = _validate_all_reduce_params(
            n_elems, dtype, 0, self._requested_nbytes, self.world_size, self._max_barrier_ctas, grid_ctas,
            has_barrier=(wb or gb), who="MulticastArena",
        )
        next_expected = self._next_barrier_expected(ctas) if wb else self._barrier_expected
        epoch_ptrs = self._ensure_epoch_ptrs() if gb else {}
        cubin, stats, kname = _compile_multimem_cached(self._compiled, self._target, "all_reduce", norm, wb=wb, gb=gb)

        launch = _require_native("device_launch_kernel")
        launch_plan: list[tuple[int, int, int, bytes]] = []
        for rank, dev in enumerate(self._devices):
            func = self._get_func(dev, f"{kname}@{self._target}", cubin, kname)
            s_h, mc_p = self._pick_stream(rank, dev, streams), self.mc_ptr(dev)
            if wb:
                arg_buf = struct.pack(
                    "<QQQIIII", mc_p, mc_p + self._signal_offset, self.local_ptr(dev) + self._signal_offset,
                    n, rank, self.world_size, next_expected,
                )
            elif gb:
                arg_buf = struct.pack(
                    "<QQQQIII", mc_p, mc_p + self._signal_offset, self.local_ptr(dev) + self._signal_offset,
                    epoch_ptrs[dev], n, rank, self.world_size,
                )
            else:
                arg_buf = struct.pack("<QIII", mc_p, n, rank, self.world_size)
            launch_plan.append((dev, func, s_h, arg_buf))

        if wb:
            self._barrier_expected = next_expected
        for dev, func, s_h, arg_buf in launch_plan:
            launch(dev, func, (ctas, 1, 1), (_MULTIMEM_BLOCK_THREADS, 1, 1), 0, s_h, arg_buf)
        if sync:
            self.synchronize(streams=streams)
        return stats

    def all_reduce_rms_norm(
        self, m: int, d: int, res_ptrs: Sequence[int] | None, weight_ptrs: Sequence[int], out_ptrs: Sequence[int], *,
        res_out_ptrs: Sequence[int] | None = None, eps: float = 1e-6,
        streams: dict[int, int] | Sequence[int] | None = None, with_barrier: bool | None = None,
        graph_barrier: bool = False, grid_ctas: int | None = None, sync: bool = True,
    ) -> dict[str, int]:
        """Launch 1-shot fused ``NVLink AllReduce + Residual Add + RMSNorm`` across all devices."""
        if self._closed:
            raise RuntimeError("MulticastArena has been closed")
        wb, gb = _resolve_arena_barrier_mode(with_barrier, graph_barrier, "MulticastArena.all_reduce_rms_norm")
        mi, di, _, ctas, smem_bytes = _validate_rms_norm_params(
            m, d, 0, self._requested_nbytes, self._max_barrier_ctas, grid_ctas,
            has_barrier=(wb or gb), who="MulticastArena",
        )
        checked: dict[str, list[int] | None] = {}
        for label, seq, allow_null in (
            ("weight_ptrs", weight_ptrs, False), ("out_ptrs", out_ptrs, False),
            ("res_ptrs", res_ptrs, True), ("res_out_ptrs", res_out_ptrs, True),
        ):
            if seq is None:
                checked[label] = None
                continue
            if len(seq) != self.world_size:
                raise ValueError(f"{label} must have length == world_size ({self.world_size}), got {len(seq)}")
            checked[label] = [
                _extract_aligned_ptr(int(p), f"{label}[{i}]", allow_null=allow_null, expected_dtype=None)[0]
                for i, p in enumerate(seq)
            ]

        next_expected = self._next_barrier_expected(ctas) if wb else self._barrier_expected
        epoch_ptrs = self._ensure_epoch_ptrs() if gb else {}
        cubin, stats, kname = _compile_multimem_cached(
            self._compiled, self._target, "all_reduce_rms_norm", None, wb=wb, gb=gb
        )

        launch = _require_native("device_launch_kernel")
        w_list, o_list, r_list, ro_list = checked["weight_ptrs"], checked["out_ptrs"], checked["res_ptrs"], checked["res_out_ptrs"]
        assert w_list is not None and o_list is not None
        launch_plan: list[tuple[int, int, int, bytes]] = []
        for rank, dev in enumerate(self._devices):
            func = self._get_func(dev, f"{kname}@{self._target}", cubin, kname)
            s_h, mc_p = self._pick_stream(rank, dev, streams), self.mc_ptr(dev)
            r_p, ro_p = (0 if r_list is None else r_list[rank]), (0 if ro_list is None else ro_list[rank])
            if wb:
                arg_buf = struct.pack(
                    "<QQQQQQQIIfI", mc_p, r_p, w_list[rank], o_list[rank], ro_p,
                    mc_p + self._signal_offset, self.local_ptr(dev) + self._signal_offset,
                    mi, di, float(eps), next_expected,
                )
            elif gb:
                arg_buf = struct.pack(
                    "<QQQQQQQQIIfI", mc_p, r_p, w_list[rank], o_list[rank], ro_p,
                    mc_p + self._signal_offset, self.local_ptr(dev) + self._signal_offset,
                    epoch_ptrs[dev], mi, di, float(eps), self.world_size,
                )
            else:
                arg_buf = struct.pack("<QQQQQIIf", mc_p, r_p, w_list[rank], o_list[rank], ro_p, mi, di, float(eps))
            launch_plan.append((dev, func, s_h, arg_buf))

        if wb:
            self._barrier_expected = next_expected
        for dev, func, s_h, arg_buf in launch_plan:
            launch(dev, func, (ctas, 1, 1), (_MULTIMEM_BLOCK_THREADS, 1, 1), smem_bytes, s_h, arg_buf)
        if sync:
            self.synchronize(streams=streams)
        return stats

    def _pick_stream(self, rank: int, dev: int, streams: dict[int, int] | Sequence[int] | None) -> int:
        if streams is None:
            return self._streams[dev]
        return int(streams[dev]) if isinstance(streams, dict) else int(streams[rank])

    def synchronize(self, *, streams: dict[int, int] | Sequence[int] | None = None) -> None:
        sync_fn = _require_native("device_stream_sync")
        for rank, dev in enumerate(self._devices):
            sync_fn(dev, self._pick_stream(rank, dev, streams))

    def to_dict(self) -> dict[str, Any]:
        return {
            "devices": list(self._devices), "world_size": self.world_size, "target": self._target,
            "nbytes": self._requested_nbytes, "aligned_size": self.aligned_size, "granularity": self.granularity,
            "signal_offset": self._signal_offset, "signal_bytes": self._signal_bytes,
            "local_ptrs": self.local_ptrs if not self._closed else [],
            "mc_ptrs": self.mc_ptrs if not self._closed else [],
        }

    def explain(self) -> str:
        lines = [
            f"MulticastArena(devices={list(self._devices)}, target={self._target}, "
            f"payload={self._requested_nbytes} B, aligned={self.aligned_size} B, gran={self.granularity} B)",
            f"  barrier region: offset={self._signal_offset} B, size={self._signal_bytes} B "
            f"(max_ctas={self._max_barrier_ctas}, expected={self._barrier_expected})",
        ]
        if not self._closed:
            for d, lptr, mptr in zip(self._devices, self.local_ptrs, self.mc_ptrs, strict=True):
                lines.append(f"  gpu {d}: local_va={lptr:#x} | mc_va={mptr:#x} | stream={self._streams.get(d, 0):#x}")
        else:
            lines.append("  state: closed")
        return "\n".join(lines)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for fn_name, items in (
            ("device_stream_sync", list(self._streams.items())),
            ("device_module_unload", [(dev, mod) for (dev, _), (mod, _) in self._modules.items()]),
            ("device_free", list(self._epoch_ptrs.items())),
            ("device_stream_destroy", list(self._streams.items())),
        ):
            fn = getattr(_native, fn_name, None)
            if fn is not None:
                for dev, handle in items:
                    try:
                        fn(dev, handle)
                    except Exception:
                        pass
        self._modules.clear()
        self._epoch_ptrs.clear()
        self._streams.clear()
        self._group.close()

    def __enter__(self) -> "MulticastArena": return self
    def __exit__(self, *_exc: object) -> None: self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __repr__(self) -> str:
        return (
            f"MulticastArena(devices={list(self._devices)}, nbytes={self._requested_nbytes}, "
            f"aligned_size={self.aligned_size}, target={self._target!r})"
        )
