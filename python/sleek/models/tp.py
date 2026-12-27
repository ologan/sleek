# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tensor-parallel collective adapters (``TPGroup``, ``SimulatedTPTeam``) for zero-PyTorch serving."""
from __future__ import annotations

from collections.abc import Callable, Iterator
import contextlib
import threading
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np

import sleek
from sleek import _capture, _dtype, cuda as sleek_cuda
import sleek.hosted as hosted

from . import layers as layers_mod
from .config import TransformerConfig
from .weights import Weights

if TYPE_CHECKING:
    from sleek.dist import MulticastRank, ProcessGroup

_T = TypeVar("_T")
_VALID_BACKENDS = frozenset({"multimem", "nccl", "simulated"})


def _check_rank_world(rank: int, world_size: int, who: str) -> tuple[int, int]:
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
        raise ValueError(f"{who}: world_size must be an int >= 1, got {world_size!r}")
    if isinstance(rank, bool) or not isinstance(rank, int) or not (0 <= rank < world_size):
        raise ValueError(f"{who}: rank must satisfy 0 <= rank < world_size ({world_size}), got {rank!r}")
    return int(rank), int(world_size)


def _check_fused_dims(max_tokens: int | None, hidden_size: int | None, who: str) -> tuple[int, int]:
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError(f"{who}: max_tokens must be an int >= 1, got {max_tokens!r}")
    if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size < 8:
        raise ValueError(f"{who}: hidden_size must be an int >= 8, got {hidden_size!r}")
    if hidden_size % 8 != 0:
        raise ValueError(
            f"{who}: hidden_size ({hidden_size}) must be divisible by 8 for vectorized multimem fused RMSNorm"
        )
    return int(max_tokens), int(hidden_size)


def _bf16_tensor_to_f32_np(t: sleek.Tensor) -> np.ndarray:
    if t.dtype is not sleek.bfloat16:
        raise TypeError(f"TPGroup simulated collective expects bfloat16 tensor, got {t.dtype}")
    if not t.is_contiguous():
        raise ValueError("TPGroup simulated collective expects a contiguous tensor")
    u16 = t.view(sleek.uint16).cpu().numpy() if t.is_cuda else t.numpy()
    return _dtype.bf16_u16_to_f32(u16).reshape(tuple(t.shape))


def _copy_bf16_u16_into(dst: sleek.Tensor, u16: np.ndarray) -> None:
    arr = np.ascontiguousarray(u16, dtype=np.uint16).reshape(tuple(dst.shape))
    dst.copy_(sleek.from_numpy(arr).view(sleek.bfloat16))


def _sync_stream_if_cuda(t: sleek.Tensor, stream: Any) -> None:
    if not t.is_cuda:
        return
    if stream is None:
        sleek_cuda.current_stream().synchronize()
    elif hasattr(stream, "synchronize"):
        stream.synchronize()
    else:
        sleek_cuda.synchronize()


class TPGroup:
    """Tensor-parallel collective adapter for ``ContinuousBatchEngine``.

    Supports three backends:
      - ``"multimem"``: NVSwitch hardware multicast via :class:`sleek.dist.MulticastRank` with
        zero-copy ``comm_buffer(n_tok)`` and 1-shot ``CUDAGraph``-capturable fused
        ``AllReduce + Residual + RMSNorm`` (``supports_fused_rms_norm=True``).
      - ``"nccl"``: Dynamic NCCL collectives via :class:`sleek.dist.ProcessGroup`
        (``supports_fused_rms_norm=False``, ``CUDAGraph``-capturable).
      - ``"simulated"``: Single-GPU / CPU exact verification collective created via
        :class:`SimulatedTPTeam` or :meth:`simulated_single_rank_graph`.
    """

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        backend: str,
        supports_fused_rms_norm: bool = False,
        mc_rank: MulticastRank | None = None,
        pg: ProcessGroup | None = None,
        mc_buf: sleek.Tensor | None = None,
        all_reduce_fn: Callable[[sleek.Tensor, Any], None] | None = None,
        all_reduce_rms_norm_fn: Callable[..., None] | None = None,
        max_tokens: int | None = None,
        hidden_size: int | None = None,
    ) -> None:
        rk, ws = _check_rank_world(rank, world_size, "TPGroup")
        b = str(backend).strip().lower()
        if b not in _VALID_BACKENDS:
            raise ValueError(f"TPGroup: backend must be one of {sorted(_VALID_BACKENDS)}, got {backend!r}")
        self._rank, self._world_size, self._backend = rk, ws, b
        self._supports_fused_rms_norm = bool(supports_fused_rms_norm)
        self._mc_rank, self._pg, self._mc_buf = mc_rank, pg, mc_buf
        self._all_reduce_fn, self._all_reduce_rms_norm_fn = all_reduce_fn, all_reduce_rms_norm_fn
        self._max_tokens = None if max_tokens is None else int(max_tokens)
        self._hidden_size = None if hidden_size is None else int(hidden_size)
        self._all_reduce_calls = 0
        self._fused_rms_norm_calls = 0

    @classmethod
    def from_multicast_rank(
        cls,
        mc_rank: MulticastRank,
        rank: int,
        *,
        max_tokens: int,
        hidden_size: int,
        dtype: str = "bfloat16",
    ) -> "TPGroup":
        """Build a fused NVSwitch ``multimem`` TP adapter backed by a bound :class:`MulticastRank`."""
        ws = int(mc_rank.world_size)
        rk, ws = _check_rank_world(rank, ws, "TPGroup.from_multicast_rank")
        if hasattr(mc_rank, "rank") and int(mc_rank.rank) != rk:
            raise ValueError(
                f"TPGroup.from_multicast_rank: rank ({rk}) does not match mc_rank.rank ({mc_rank.rank})"
            )
        mt, hs = _check_fused_dims(max_tokens, hidden_size, "TPGroup.from_multicast_rank")
        dt = _dtype.by_name(dtype)
        if dt is not sleek.bfloat16:
            raise ValueError(f"TPGroup.from_multicast_rank supports dtype='bfloat16' only, got {dtype!r}")
        req_bytes = mt * hs * dt.itemsize
        if req_bytes > int(mc_rank.nbytes):
            raise ValueError(
                f"TPGroup.from_multicast_rank: comm buffer [{mt}, {hs}] {dt.name} ({req_bytes} B) "
                f"exceeds mc_rank.nbytes ({mc_rank.nbytes} B)"
            )
        mc_buf = mc_rank.local_tensor((mt, hs), dt, offset=0)
        return cls(
            rank=rk, world_size=ws, backend="multimem", supports_fused_rms_norm=True,
            mc_rank=mc_rank, mc_buf=mc_buf, max_tokens=mt, hidden_size=hs,
        )

    @classmethod
    def from_process_group(cls, pg: ProcessGroup) -> "TPGroup":
        """Build an unfused dynamic-NCCL TP adapter backed by a :class:`ProcessGroup`."""
        return cls(
            rank=int(pg.rank), world_size=int(pg.world_size), backend="nccl",
            supports_fused_rms_norm=False, pg=pg,
        )

    @classmethod
    def simulated_single_rank_graph(
        cls,
        *,
        rank: int = 0,
        world_size: int = 2,
        fused_rms_norm: bool = False,
        max_tokens: int | None = None,
        hidden_size: int | None = None,
        device: str = "cuda",
    ) -> "TPGroup":
        """Create a single-rank ``CUDAGraph``-capturable simulated ``TPGroup`` for 1-GPU graph tests."""
        return SimulatedTPTeam(
            world_size=world_size, fused_rms_norm=fused_rms_norm, max_tokens=max_tokens,
            hidden_size=hidden_size, device=device, allow_single_rank_graph=True,
        )[rank]

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def supports_fused_rms_norm(self) -> bool:
        return self._supports_fused_rms_norm

    @property
    def collective_bytes(self) -> int:
        """Static collective communication buffer footprint in bytes (``0`` for in-place NCCL)."""
        return 0 if self._mc_buf is None else int(self._mc_buf.numel()) * int(self._mc_buf.element_size())

    @property
    def max_tokens(self) -> int | None:
        return self._max_tokens

    @property
    def hidden_size(self) -> int | None:
        return self._hidden_size

    def comm_buffer(self, n_tok: int) -> sleek.Tensor | None:
        """Return the zero-copy ``[n_tok, hidden_size]`` multicast/comm buffer slice, or ``None`` for NCCL."""
        if self._mc_buf is None:
            return None
        n = int(n_tok)
        if n < 1 or n > int(self._mc_buf.shape[0]):
            raise ValueError(f"TPGroup.comm_buffer: n_tok={n} out of range [1, {self._mc_buf.shape[0]}]")
        return self._mc_buf[:n]

    def _require_comm_buffer(self, buf: sleek.Tensor, caller: str) -> None:
        if self._mc_buf is None:
            raise RuntimeError(f"TPGroup.{caller}: no dedicated comm_buffer for backend={self._backend!r}")
        if int(buf.data_ptr()) != int(self._mc_buf.data_ptr()):
            raise ValueError(
                f"TPGroup.{caller}: input buffer ({buf.data_ptr():#x}) does not alias "
                f"comm_buffer ({self._mc_buf.data_ptr():#x}); write o_proj/down_proj directly into comm_buffer(n_tok)"
            )

    def all_reduce(self, buf: sleek.Tensor, *, stream: Any = None) -> None:
        """In-place sum AllReduce over ``buf`` (100% ``CUDAGraph``-capturable on ``multimem`` & ``nccl``)."""
        if self._world_size == 1 and self._all_reduce_fn is None and self._backend == "simulated":
            return
        self._all_reduce_calls += 1
        if self._backend == "multimem":
            assert self._mc_rank is not None
            self._require_comm_buffer(buf, "all_reduce")
            self._mc_rank.all_reduce(int(buf.numel()), dtype="bfloat16", offset=0, stream=stream, graph_barrier=True)
            return
        if self._backend == "nccl":
            assert self._pg is not None
            self._pg.all_reduce(buf, op="sum", stream=stream)
            return
        if self._all_reduce_fn is not None:
            self._all_reduce_fn(buf, stream)

    def all_reduce_rms_norm(
        self,
        buf: sleek.Tensor,
        *,
        residual: sleek.Tensor,
        weight: sleek.Tensor,
        out: sleek.Tensor,
        residual_out: sleek.Tensor,
        eps: float,
        stream: Any = None,
    ) -> None:
        """1-shot fused ``AllReduce(buf) + Residual + RMSNorm`` writing ``residual_out`` and ``out``."""
        if not self._supports_fused_rms_norm:
            raise RuntimeError(f"TPGroup(backend={self._backend!r}) does not support fused all_reduce_rms_norm")
        self._require_comm_buffer(buf, "all_reduce_rms_norm")
        if buf.ndim != 2:
            raise ValueError(f"TPGroup.all_reduce_rms_norm expects 2-D buf [rows, cols], got {tuple(buf.shape)}")
        rows, cols = int(buf.shape[0]), int(buf.shape[1])
        if cols % 8 != 0:
            raise ValueError(f"TPGroup.all_reduce_rms_norm requires cols % 8 == 0, got cols={cols}")
        if (
            tuple(residual.shape) != (rows, cols)
            or tuple(out.shape) != (rows, cols)
            or tuple(residual_out.shape) != (rows, cols)
        ):
            raise ValueError(
                f"TPGroup.all_reduce_rms_norm shape mismatch: buf={tuple(buf.shape)}, "
                f"residual={tuple(residual.shape)}, out={tuple(out.shape)}, residual_out={tuple(residual_out.shape)}"
            )
        if tuple(weight.shape) != (cols,):
            raise ValueError(f"TPGroup.all_reduce_rms_norm weight shape {tuple(weight.shape)} != ({cols},)")
        self._fused_rms_norm_calls += 1
        if self._backend == "multimem":
            assert self._mc_rank is not None
            self._mc_rank.all_reduce_rms_norm(
                rows=rows, cols=cols, weight=weight, out=out, residual=residual,
                residual_out=residual_out, eps=float(eps), offset=0, stream=stream, graph_barrier=True,
            )
            return
        if self._all_reduce_rms_norm_fn is None:
            raise RuntimeError("TPGroup(backend='simulated') missing all_reduce_rms_norm hook")
        self._all_reduce_rms_norm_fn(
            buf, residual=residual, weight=weight, out=out, residual_out=residual_out, eps=float(eps), stream=stream,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self._rank,
            "world_size": self._world_size,
            "backend": self._backend,
            "supports_fused_rms_norm": self._supports_fused_rms_norm,
            "collective_bytes": self.collective_bytes,
            "max_tokens": self._max_tokens,
            "hidden_size": self._hidden_size,
            "all_reduce_calls": self._all_reduce_calls,
            "fused_rms_norm_calls": self._fused_rms_norm_calls,
        }

    def explain(self) -> str:
        mode = "fused_rms_norm" if self._supports_fused_rms_norm else "unfused"
        buf_s = f", comm_buf={self.collective_bytes / float(1 << 20):.2f} MiB" if self.collective_bytes > 0 else ""
        return f"TPGroup(rank={self._rank}/{self._world_size}, backend={self._backend}, {mode}{buf_s})"

    def __repr__(self) -> str:
        return self.explain()


class SimulatedTPTeam:
    """Multi-thread / single-GPU exact tensor-parallel collective team for end-to-end TP verification.

    Spawns ``world_size`` :class:`TPGroup` instances synchronized via ``threading.Barrier(world_size)``.
    Each collective gathers all ranks' BF16 partial sums, sums them in FP32, rounds once to BF16
    (matching hardware ``multimem.ld_reduce.add.acc::f32.bf16x2`` / NCCL BF16 sum), and—when
    ``fused_rms_norm=True``—computes exact FP32 residual addition and RMSNorm matching
    ``multimem_all_reduce_rms_norm_ptx``.

    When ``allow_single_rank_graph=True``, each rank runs without host barriers so single-GPU
    ``ContinuousBatchEngine(..., use_graph=True)`` decode ``CUDAGraph`` capture and replay can be
    verified for both unfused and fused paths.
    """

    def __init__(
        self,
        world_size: int = 2,
        *,
        fused_rms_norm: bool = False,
        max_tokens: int | None = None,
        hidden_size: int | None = None,
        device: str = "cuda",
        allow_single_rank_graph: bool = False,
        timeout: float = 30.0,
    ) -> None:
        _, ws = _check_rank_world(0, world_size, "SimulatedTPTeam")
        self._world_size = ws
        self._fused_rms_norm = bool(fused_rms_norm)
        self._allow_single_rank_graph = bool(allow_single_rank_graph)
        self._timeout = float(timeout)
        self._device = device

        mt, hs = (
            _check_fused_dims(max_tokens, hidden_size, "SimulatedTPTeam(fused_rms_norm=True)")
            if self._fused_rms_norm
            else (None, None)
        )
        self._max_tokens, self._hidden_size = mt, hs
        self._io_lock = threading.Lock()
        self._partials: list[np.ndarray | None] = [None] * ws
        self._reduced_u16: np.ndarray | None = None
        self._barrier = threading.Barrier(ws, action=self._reduce_partials)
        self._graph_lcache = hosted.LaunchCache(limit=512) if self._allow_single_rank_graph else None

        groups: list[TPGroup] = []
        is_cuda_dev = str(device).startswith("cuda")
        for r in range(ws):
            mc_buf = (
                sleek.empty((mt, hs), dtype=sleek.bfloat16, device=device, address_pinned=is_cuda_dev)
                if (self._fused_rms_norm and mt is not None and hs is not None)
                else None
            )
            groups.append(
                TPGroup(
                    rank=r, world_size=ws, backend="simulated", supports_fused_rms_norm=self._fused_rms_norm,
                    mc_buf=mc_buf, all_reduce_fn=self._make_all_reduce_fn(r),
                    all_reduce_rms_norm_fn=self._make_all_reduce_rms_norm_fn(r) if self._fused_rms_norm else None,
                    max_tokens=mt, hidden_size=hs,
                )
            )
        self._groups: tuple[TPGroup, ...] = tuple(groups)

    def _reduce_partials(self) -> None:
        p0 = self._partials[0]
        if p0 is None:
            raise RuntimeError("SimulatedTPTeam barrier triggered with missing rank 0 partial")
        shape0 = p0.shape
        acc = np.zeros(shape0, dtype=np.float32)
        for r, arr in enumerate(self._partials):
            if arr is None:
                raise RuntimeError(f"SimulatedTPTeam barrier triggered with missing rank {r} partial")
            if arr.shape != shape0:
                raise ValueError(
                    f"SimulatedTPTeam shape mismatch across ranks: rank 0 has {shape0}, rank {r} has {arr.shape}"
                )
            acc += arr
        self._reduced_u16 = _dtype.f32_to_bf16_u16(acc)

    def _make_all_reduce_fn(self, rank: int) -> Callable[[sleek.Tensor, Any], None]:
        def _all_reduce(buf: sleek.Tensor, stream: Any) -> None:
            if self._allow_single_rank_graph:
                return
            if _capture.depth > 0:
                raise sleek.CaptureError(
                    "SimulatedTPTeam with host barrier cannot be captured into a CUDAGraph; "
                    "pass use_graph=False for multi-thread simulation or allow_single_rank_graph=True"
                )
            _sync_stream_if_cuda(buf, stream)
            with self._io_lock:
                self._partials[rank] = _bf16_tensor_to_f32_np(buf)
            self._barrier.wait(timeout=self._timeout)
            assert self._reduced_u16 is not None
            with self._io_lock:
                _copy_bf16_u16_into(buf, self._reduced_u16)

        return _all_reduce

    def _make_all_reduce_rms_norm_fn(self, rank: int) -> Callable[..., None]:
        def _fused_rn(
            buf: sleek.Tensor,
            *,
            residual: sleek.Tensor,
            weight: sleek.Tensor,
            out: sleek.Tensor,
            residual_out: sleek.Tensor,
            eps: float,
            stream: Any,
        ) -> None:
            rows, cols = int(buf.shape[0]), int(buf.shape[1])
            if self._allow_single_rank_graph:
                ctx = sleek_cuda.stream(stream) if stream is not None else contextlib.nullcontext()
                with ctx:
                    layers_mod.residual_add_bf16(
                        residual, buf, residual_out, t_len=rows, cols=cols, cache=self._graph_lcache,
                        tag=("sim_tp_add", rank, buf.data_ptr(), residual.data_ptr(), residual_out.data_ptr(), rows, cols),
                    )
                    layers_mod.rms_norm_infer(
                        residual_out, weight, out, eps=eps, t_len=rows, cols=cols, cache=self._graph_lcache,
                        tag=("sim_tp_rms", rank, residual_out.data_ptr(), weight.data_ptr(), out.data_ptr(), rows, cols),
                    )
                return
            if _capture.depth > 0:
                raise sleek.CaptureError(
                    "SimulatedTPTeam with host barrier cannot be captured into a CUDAGraph; "
                    "pass use_graph=False for multi-thread simulation or allow_single_rank_graph=True"
                )
            _sync_stream_if_cuda(buf, stream)
            with self._io_lock:
                self._partials[rank] = _bf16_tensor_to_f32_np(buf)
                res_f32 = _bf16_tensor_to_f32_np(residual)
                w_f32 = _bf16_tensor_to_f32_np(weight)
            self._barrier.wait(timeout=self._timeout)
            assert self._reduced_u16 is not None
            # Exact FP32 sequence matching multimem_all_reduce_rms_norm_ptx
            sum_f32 = _dtype.bf16_u16_to_f32(self._reduced_u16).reshape((rows, cols))
            h_f32 = sum_f32 + res_f32
            h_u16 = _dtype.f32_to_bf16_u16(h_f32)
            mean_sq = np.mean(h_f32 * h_f32, axis=-1, keepdims=True, dtype=np.float32)
            rstd = (np.float32(1.0) / np.sqrt(mean_sq + np.float32(eps))).astype(np.float32)
            out_u16 = _dtype.f32_to_bf16_u16(_dtype.bf16_u16_to_f32(h_u16).reshape((rows, cols)) * rstd * w_f32[None, :])
            with self._io_lock:
                _copy_bf16_u16_into(residual_out, h_u16)
                _copy_bf16_u16_into(out, out_u16)

        return _fused_rn

    @property
    def groups(self) -> tuple[TPGroup, ...]:
        return self._groups

    @property
    def world_size(self) -> int:
        return self._world_size

    def __len__(self) -> int:
        return self._world_size

    def __getitem__(self, rank: int) -> TPGroup:
        return self._groups[rank]

    def __iter__(self) -> Iterator[TPGroup]:
        return iter(self._groups)

    def run(self, fn: Callable[[int, TPGroup], _T]) -> list[_T]:
        """Run ``fn(rank, tp_group)`` concurrently across all simulated ranks and return per-rank results."""
        self._barrier.reset()
        results: list[Any] = [None] * self._world_size
        errors: list[BaseException | None] = [None] * self._world_size

        def _worker(r: int) -> None:
            try:
                results[r] = fn(r, self._groups[r])
            except BaseException as exc:  # noqa: BLE001
                errors[r] = exc
                self._barrier.abort()

        threads = [threading.Thread(target=_worker, args=(r,), daemon=True) for r in range(self._world_size)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        for exc in errors:
            if exc is not None:
                raise exc
        return results


# ------------------------------------------------------------------------------ Engine Integration Helpers


def validate_engine_tp_weights(cfg: TransformerConfig, weights: Weights, tp_group: TPGroup | None) -> None:
    """Fail loudly if ``ContinuousBatchEngine`` weights and ``tp_group`` sharding disagree."""
    w_tp_ws = int(getattr(weights, "tp_world_size", 1))
    w_tp_rk = int(getattr(weights, "tp_rank", 0))
    if tp_group is None:
        if w_tp_ws > 1:
            raise ValueError(
                f"ContinuousBatchEngine: weights are sharded for tp_world_size={w_tp_ws} "
                f"(tp_rank={w_tp_rk}) but tp_group=None was passed"
            )
        return
    if not isinstance(tp_group, TPGroup):
        raise TypeError(f"ContinuousBatchEngine: tp_group must be a TPGroup or None, got {type(tp_group).__name__}")
    if tp_group.world_size > 1:
        if w_tp_ws != tp_group.world_size or w_tp_rk != tp_group.rank:
            raise ValueError(
                f"ContinuousBatchEngine: TP sharding mismatch — weights have "
                f"(tp_rank={w_tp_rk}, tp_world_size={w_tp_ws}) but tp_group has "
                f"(rank={tp_group.rank}, world_size={tp_group.world_size}); "
                "shard weights with Weights.from_safetensors(..., tp_rank=..., tp_world_size=...) "
                "or Weights.shard_from(...)"
            )
    elif w_tp_ws != 1 or w_tp_rk != 0:
        raise ValueError(
            f"ContinuousBatchEngine: tp_group has world_size=1, expected unsharded weights "
            f"but got (tp_rank={w_tp_rk}, tp_world_size={w_tp_ws})"
        )
    if tp_group.supports_fused_rms_norm and cfg.hidden_size % 8 != 0:
        raise ValueError(
            f"ContinuousBatchEngine: fused TP RMSNorm requires hidden_size % 8 == 0, got {cfg.hidden_size}"
        )
    if tp_group.hidden_size is not None and tp_group.hidden_size != cfg.hidden_size:
        raise ValueError(
            f"ContinuousBatchEngine: tp_group hidden_size ({tp_group.hidden_size}) != "
            f"model cfg.hidden_size ({cfg.hidden_size})"
        )


def validate_engine_tp_workspace(cfg: TransformerConfig, ws: Any, tp_group: TPGroup | None) -> None:
    """Validate that ``tp_group``'s comm buffer covers ``PagedWorkspace``'s maximum token count."""
    if tp_group is None or not tp_group.supports_fused_rms_norm:
        return
    max_tok = max(int(ws.max_batch), int(ws.max_prefill_chunk))
    if tp_group.max_tokens is not None and tp_group.max_tokens < max_tok:
        raise ValueError(
            f"ContinuousBatchEngine: tp_group max_tokens ({tp_group.max_tokens}) < workspace "
            f"max_tokens ({max_tok} = max(max_batch={ws.max_batch}, max_prefill_chunk={ws.max_prefill_chunk}))"
        )
    if tp_group.hidden_size is not None and tp_group.hidden_size != cfg.hidden_size:
        raise ValueError(
            f"ContinuousBatchEngine: tp_group hidden_size ({tp_group.hidden_size}) != cfg.hidden_size ({cfg.hidden_size})"
        )


def format_tp_explain(tp_group: TPGroup | None) -> str:
    """Compact TP summary fragment for ``ContinuousBatchEngine.explain()``."""
    return tp_group.explain() if tp_group is not None else "none"


__all__ = [
    "SimulatedTPTeam",
    "TPGroup",
    "format_tp_explain",
    "validate_engine_tp_weights",
    "validate_engine_tp_workspace",
]
