# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Dynamic NCCL collectives (``ProcessGroup``, ``nccl_get_unique_id``, ``nccl_group``) for ``sleek.dist``."""
from __future__ import annotations

import contextlib
import weakref
from collections.abc import Iterator, Sequence
from typing import Any

from .. import _capture, _native, cuda
from ..ptx import dtype_name, resolve_stream
from ._topology import _require_native, nccl_version


def nccl_get_unique_id() -> bytes:
    """Generate a 128-byte ``ncclUniqueId`` for multi-process ``ProcessGroup.init_rank`` rendezvous."""
    return bytes(_require_native("nccl_get_unique_id")())


@contextlib.contextmanager
def nccl_group() -> Iterator[None]:
    """Context manager wrapping ``ncclGroupStart()`` / ``ncclGroupEnd()`` for batched/multi-GPU calls."""
    start = _require_native("nccl_group_start")
    end = _require_native("nccl_group_end")
    start()
    try:
        yield
    finally:
        end()


def _tensor_device_index(tensor: Any) -> int | None:
    """Return the CUDA device ordinal exposed by ``tensor``, or ``None`` if not exposed."""
    dev = getattr(tensor, "device", None)
    if dev is None:
        get_dev = getattr(tensor, "get_device", None)
        if callable(get_dev):
            idx = int(get_dev())
            return idx if idx >= 0 else None
        return None
    if isinstance(dev, int) and not isinstance(dev, bool):
        return int(dev)
    if isinstance(dev, str):
        s = dev.strip().lower()
        if s == "cuda":
            return int(_native.primary_device_ordinal()) if hasattr(_native, "primary_device_ordinal") else 0
        if s.startswith("cuda:"):
            return int(s.split(":", 1)[1])
        return None
    idx = getattr(dev, "index", None)
    if idx is not None:
        return int(idx)
    if getattr(dev, "type", None) == "cuda":
        return int(_native.primary_device_ordinal()) if hasattr(_native, "primary_device_ordinal") else 0
    return None


def _tensor_ptr_count_dtype(tensor: Any, *, expected_device: int | None = None) -> tuple[int, int, str]:
    """Extract ``(data_ptr, numel, canonical_dtype)`` from a ``sleek.Tensor`` or DLPack/CUDA tensor."""
    if not hasattr(tensor, "data_ptr"):
        raise TypeError(f"Expected a CUDA tensor with .data_ptr(), got {type(tensor).__name__}")
    is_cuda = getattr(tensor, "is_cuda", None)
    if is_cuda is False:
        raise ValueError("sleek.dist collective tensor must reside on CUDA")
    if expected_device is not None:
        # Note: Sleek's process-wide CUDA tensor singleton reports device=CUDA(index=0) even when
        # SLEEK_CUDA_DEVICE selects a non-zero primary ordinal; only reject explicit device mismatches.
        is_sleek_tensor = type(tensor).__module__.startswith("sleek")
        primary_ord = int(_native.primary_device_ordinal()) if hasattr(_native, "primary_device_ordinal") else 0
        t_dev = _tensor_device_index(tensor)
        if is_sleek_tensor and expected_device == primary_ord:
            t_dev = primary_ord
        if t_dev is not None and t_dev != expected_device:
            raise ValueError(
                f"sleek.dist collective tensor resides on cuda:{t_dev}, "
                f"but ProcessGroup is bound to cuda:{expected_device}"
            )
    if callable(getattr(tensor, "is_contiguous", None)) and not tensor.is_contiguous():
        raise ValueError("sleek.dist collective tensor must be contiguous")
    ptr = int(tensor.data_ptr())
    numel = int(tensor.numel()) if callable(getattr(tensor, "numel", None)) else int(tensor.size)
    dt = dtype_name(tensor)
    return ptr, numel, dt


def _resolve_raw_stream(ref: Any = None, stream: Any = None, *, device: int = 0) -> int:
    if isinstance(stream, int) and not isinstance(stream, bool):
        return int(stream)
    primary_ord = int(_native.primary_device_ordinal()) if hasattr(_native, "primary_device_ordinal") else 0
    if stream is None and device != primary_ord:
        # Sleek's thread-local current stream belongs to the primary device; use default stream (0) on other devices
        # unless an explicit stream for that device is supplied.
        return 0
    s = resolve_stream(ref=ref, stream=stream)
    if s is None:
        return int(_native.current_stream_handle()) if device == primary_ord else 0
    return int(s.cuda_stream)


class ProcessGroup:
    """High-level zero-PyTorch NCCL process group wrapping dynamically loaded ``sleek._native.NcclComm``.

    Accepts ``sleek.Tensor`` or any contiguous CUDA tensor exposing ``.data_ptr()`` / ``.numel()`` / ``.dtype``.
    All collective calls enqueue directly onto the provided CUDA stream without host synchronization and
    capture natively into ``sleek.cuda.CUDAGraph``.
    """

    __slots__ = ("_comm", "_captured_graphs")

    def __init__(self, _native_comm: Any) -> None:
        self._comm = _native_comm
        self._captured_graphs: list[weakref.ref[Any]] = []

    def _track_capture(self, *objs: Any) -> None:
        if not _capture.depth:
            return
        _capture.keep(*objs, self._comm)
        active_g = cuda._active_graph()
        if active_g is not None:
            # Prune dead refs and avoid duplicates for the same CUDAGraph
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

    @classmethod
    def init_all(cls, devices: Sequence[int] | None = None) -> list["ProcessGroup"]:
        """Initialize a single-process multi-GPU NCCL clique (``ncclCommInitAll``)."""
        comm_cls = _require_native("NcclComm")
        devs = None if devices is None else [int(d) for d in devices]
        return [cls(c) for c in comm_cls.init_all(devs)]

    @classmethod
    def init_rank(
        cls,
        nranks: int,
        unique_id: bytes,
        rank: int,
        *,
        device: int | None = None,
    ) -> "ProcessGroup":
        """Initialize one rank of a multi-process / multi-thread NCCL clique (``ncclCommInitRank``)."""
        comm_cls = _require_native("NcclComm")
        dev_arg = None if device is None else int(device)
        return cls(comm_cls.init_rank(int(nranks), bytes(unique_id), int(rank), dev_arg))

    @property
    def rank(self) -> int:
        return int(self._comm.rank)

    @property
    def world_size(self) -> int:
        return int(self._comm.world_size)

    @property
    def device(self) -> int:
        return int(self._comm.device)

    @property
    def handle(self) -> int:
        return int(self._comm.handle)

    def all_reduce(
        self,
        tensor: Any,
        *,
        op: str = "sum",
        out: Any = None,
        stream: Any = None,
    ) -> Any:
        """AllReduce ``tensor`` across the group (in-place when ``out is None``, else into ``out``)."""
        dst = tensor if out is None else out
        dev = self.device
        s_ptr, s_cnt, s_dt = _tensor_ptr_count_dtype(tensor, expected_device=dev)
        d_ptr, d_cnt, d_dt = _tensor_ptr_count_dtype(dst, expected_device=dev)
        if s_cnt != d_cnt or s_dt != d_dt:
            raise ValueError(
                f"all_reduce input/output mismatch: ({s_cnt}, {s_dt}) vs ({d_cnt}, {d_dt})"
            )
        raw_s = _resolve_raw_stream(ref=tensor, stream=stream, device=dev)
        self._track_capture(tensor, dst)
        self._comm.all_reduce(s_ptr, d_ptr, s_cnt, s_dt, op, raw_s)
        return dst

    def reduce_scatter(
        self,
        input_tensor: Any,
        output_tensor: Any,
        *,
        op: str = "sum",
        stream: Any = None,
    ) -> Any:
        """ReduceScatter ``input_tensor`` (size ``world_size * recvcount``) into ``output_tensor``."""
        dev = self.device
        s_ptr, s_cnt, s_dt = _tensor_ptr_count_dtype(input_tensor, expected_device=dev)
        d_ptr, d_cnt, d_dt = _tensor_ptr_count_dtype(output_tensor, expected_device=dev)
        if s_dt != d_dt or s_cnt != d_cnt * self.world_size:
            raise ValueError(
                f"reduce_scatter expects input numel == world_size * output numel and matching dtype, "
                f"got input=({s_cnt}, {s_dt}), output=({d_cnt}, {d_dt}), world_size={self.world_size}"
            )
        raw_s = _resolve_raw_stream(ref=input_tensor, stream=stream, device=dev)
        self._track_capture(input_tensor, output_tensor)
        self._comm.reduce_scatter(s_ptr, d_ptr, d_cnt, s_dt, op, raw_s)
        return output_tensor

    def all_gather(
        self,
        output_tensor: Any,
        input_tensor: Any,
        *,
        stream: Any = None,
    ) -> Any:
        """AllGather ``input_tensor`` (size ``sendcount``) into ``output_tensor`` (size ``world_size * sendcount``)."""
        dev = self.device
        s_ptr, s_cnt, s_dt = _tensor_ptr_count_dtype(input_tensor, expected_device=dev)
        d_ptr, d_cnt, d_dt = _tensor_ptr_count_dtype(output_tensor, expected_device=dev)
        if s_dt != d_dt or d_cnt != s_cnt * self.world_size:
            raise ValueError(
                f"all_gather expects output numel == world_size * input numel and matching dtype, "
                f"got input=({s_cnt}, {s_dt}), output=({d_cnt}, {d_dt}), world_size={self.world_size}"
            )
        raw_s = _resolve_raw_stream(ref=input_tensor, stream=stream, device=dev)
        self._track_capture(input_tensor, output_tensor)
        self._comm.all_gather(s_ptr, d_ptr, s_cnt, s_dt, raw_s)
        return output_tensor

    def broadcast(
        self,
        tensor: Any,
        *,
        root: int = 0,
        out: Any = None,
        stream: Any = None,
    ) -> Any:
        """Broadcast ``tensor`` from ``root`` rank to all ranks (in-place when ``out is None``)."""
        dst = tensor if out is None else out
        dev = self.device
        s_ptr, s_cnt, s_dt = _tensor_ptr_count_dtype(tensor, expected_device=dev)
        d_ptr, d_cnt, d_dt = _tensor_ptr_count_dtype(dst, expected_device=dev)
        if s_cnt != d_cnt or s_dt != d_dt:
            raise ValueError(
                f"broadcast input/output mismatch: ({s_cnt}, {s_dt}) vs ({d_cnt}, {d_dt})"
            )
        raw_s = _resolve_raw_stream(ref=tensor, stream=stream, device=dev)
        self._track_capture(tensor, dst)
        self._comm.broadcast(s_ptr, d_ptr, s_cnt, s_dt, int(root), raw_s)
        return dst

    def send(self, tensor: Any, dst: int, *, stream: Any = None) -> None:
        """Point-to-point send ``tensor`` to rank ``dst``."""
        dev = self.device
        s_ptr, s_cnt, s_dt = _tensor_ptr_count_dtype(tensor, expected_device=dev)
        raw_s = _resolve_raw_stream(ref=tensor, stream=stream, device=dev)
        self._track_capture(tensor)
        self._comm.send(s_ptr, s_cnt, s_dt, int(dst), raw_s)

    def recv(self, tensor: Any, src: int, *, stream: Any = None) -> Any:
        """Point-to-point receive into ``tensor`` from rank ``src``."""
        dev = self.device
        d_ptr, d_cnt, d_dt = _tensor_ptr_count_dtype(tensor, expected_device=dev)
        raw_s = _resolve_raw_stream(ref=tensor, stream=stream, device=dev)
        self._track_capture(tensor)
        self._comm.recv(d_ptr, d_cnt, d_dt, int(src), raw_s)
        return tensor

    def close(self) -> None:
        """Destroy any captured CUDA graphs referencing this communicator, then destroy ``ncclComm_t`` (idempotent).

        On NCCL >= 2.26, ``ncclCommDestroy`` waits for every ``CUgraph`` / ``CUgraphExec`` that captured
        a collective on this communicator to be destroyed first (``comm->localPersistentRefs == 0``).
        Resetting tracked captured graphs here prevents single-thread self-deadlock on ``with ProcessGroup:`` exit.
        """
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
        self._comm.close()

    def explain(self) -> str:
        return (
            f"ProcessGroup(rank={self.rank}/{self.world_size}, device=cuda:{self.device}, "
            f"handle={self.handle:#x}, nccl_version={nccl_version()})"
        )

    def __enter__(self) -> "ProcessGroup":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return repr(self._comm)
