# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Host-RAM Paged-KV offload/reload tiering with portable pinned pools and async DMA / on-the-fly quant."""
from __future__ import annotations

import contextlib
import sys
import threading
import weakref
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .. import _capture, _native
from .._aot import AotArtifact, compile_cute_factory_aot, load_aot_cobject, precompile_cute_factories
from .._dtype import CUDA, parse_device
from .._errors import CaptureError
from .._tensor_checks import (
    _bump_version,
    _check_primary_cuda_device,
    _check_same_cuda_device,
    _check_writable,
)
from ..ptx import resolve_target, supports_pdl
from ._allocator import _BLOCK_SHIFT, BlockAllocator
from ._cache import _sleek_dtype, _validate_kv_format
from ._kernels import (
    _KV_DTYPE_TAG,
    _KV_ELEM_BYTES,
    _check_grid_bounds,
    _check_ptr_align,
    _pdl_tag,
    _ScalarAotRunner,
    _verify_param_types,
)

_OFFLOAD_CUTE_MOD = "sleek.paged_kv._offload_cute"
_OFFLOAD_CUTE_FILE = Path(__file__).resolve().with_name("_offload_cute.py")
_OFFLOAD_QUANT_DTYPES: tuple[str, ...] = ("int8", "float8_e4m3fn")
_OFFLOAD_EXPECTED_PARAMS: tuple[str, ...] = (
    ("uint64_t",) * 7 + ("uint32_t",) * 4 + ("int32_t",) * 2 + ("cudaStream_t",)
)

_OFFLOAD_RUNNER_LOCK = threading.Lock()
_OFFLOAD_RUNNER_CACHE: dict[tuple[Any, ...], _ScalarAotRunner] = {}


def _require_pos_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an int >= 1, got {val!r}")
    iv = int(val)
    if iv < 1:
        raise ValueError(f"{name} must be >= 1, got {iv}")
    return iv


def _require_nonneg_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an int >= 0, got {val!r}")
    iv = int(val)
    if iv < 0:
        raise ValueError(f"{name} must be >= 0, got {iv}")
    return iv


def _stream_capture_id(raw_stream: int | None) -> int | None:
    if raw_stream is None:
        return None
    fn = getattr(_native, "stream_capture_id", None)
    if not callable(fn):
        return None
    cid = fn(int(raw_stream))
    return None if cid is None else int(cid)


def _torch_is_capturing() -> bool:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    torch_cuda = getattr(torch_mod, "cuda", None)
    if torch_cuda is None:
        return False
    is_cap = getattr(torch_cuda, "is_current_stream_capturing", None)
    if not callable(is_cap):
        return False
    is_init = getattr(torch_cuda, "is_initialized", None)
    is_avail = getattr(torch_cuda, "is_available", None)
    if (not callable(is_init) or is_init()) and (not callable(is_avail) or is_avail()):
        try:
            return bool(is_cap())
        except RuntimeError:
            return False
    return False


def _is_any_stream_capturing(stream: Any = None) -> bool:
    """Return True if ``stream`` (or current Sleek/PyTorch CUDA stream) is capturing (zero ``import torch``)."""
    from .. import cuda as _cuda

    if stream is not None and bool(getattr(_native, "is_initialized", lambda: False)()):
        raw_s = _cuda._raw_stream_handle(stream)
        if _stream_capture_id(raw_s) is not None:
            return True
        if _cuda._active_graph() is not None:
            return True
        return _torch_is_capturing()
    if _capture.depth > 0 or _cuda.is_capturing():
        return True
    return _torch_is_capturing()


def _resolve_capture_session_id(raw_stream: int | None) -> tuple[str, int] | None:
    from .. import cuda as _cuda

    cid = _stream_capture_id(raw_stream)
    if cid is not None:
        return ("cuda", cid)
    active_g = _cuda._active_graph()
    if active_g is not None:
        gen = int(getattr(active_g, "_capture_gen", 0) or 0)
        if gen > 0:
            return ("sleek", gen)
    return None


def _raise_if_capturing(op_name: str, *, stream: Any = None) -> None:
    if _is_any_stream_capturing() or (stream is not None and _is_any_stream_capturing(stream)):
        raise CaptureError(
            f"{op_name}: host event query/wait/synchronize is forbidden during CUDA Graph capture; "
            "use wait_on(stream) for stream-ordered dependencies inside capture."
        )


def _as_sleek_stream(stream: Any) -> Any:
    """Normalize a ``sleek.cuda.Stream``, ``_native.Stream``, raw ``int``, or foreign stream."""
    if stream is None:
        raise ValueError("stream must not be None")
    from .. import cuda as _cuda

    if isinstance(stream, _cuda.Stream):
        return stream
    ns = _cuda._native_stream(stream)
    if ns is None:
        return _cuda.default_stream()
    return _cuda.Stream(_native_stream=ns)


def _record_stream_event(stream: Any) -> Any:
    from .. import cuda as _cuda

    ev = _cuda.Event()
    ev.record(_as_sleek_stream(stream))
    return ev


def _check_contig(name: str, t: Any, fn_name: str) -> None:
    is_c = getattr(t, "is_contiguous", None)
    if callable(is_c) and not bool(is_c()):
        raise ValueError(f"{fn_name}: {name} must be contiguous")


def _get_offload_runner(
    kind: str,
    target: str,
    head_dim: int,
    quant_dtype: str,
    *,
    pdl: bool = True,
) -> _ScalarAotRunner:
    use_pdl = bool(pdl) and supports_pdl(target)
    dev_id = int(_native.primary_device_ordinal())
    key = (dev_id, kind, target, int(head_dim), str(quant_dtype), use_pdl)
    runner = _OFFLOAD_RUNNER_CACHE.get(key)
    if runner is not None:
        _verify_param_types(runner._cobj, _OFFLOAD_EXPECTED_PARAMS, runner._name)
        return runner
    if _is_any_stream_capturing():
        raise CaptureError(
            f"paged_kv offload kernel ({kind}, {quant_dtype}, d={head_dim}) was not warmed before CUDA Graph capture."
        )
    qualname = "make_paged_kv_offload_pack_kernel" if kind == "pack" else "make_paged_kv_offload_unpack_kernel"
    qtag = _KV_DTYPE_TAG[quant_dtype]
    export_name = f"sleek_paged_kv_offload_{kind}_{qtag}_d{int(head_dim)}{_pdl_tag(use_pdl)}"
    with _OFFLOAD_RUNNER_LOCK:
        runner = _OFFLOAD_RUNNER_CACHE.get(key)
        if runner is not None:
            _verify_param_types(runner._cobj, _OFFLOAD_EXPECTED_PARAMS, runner._name)
            return runner
        if _is_any_stream_capturing():
            raise CaptureError(
                f"paged_kv offload kernel {export_name!r} was not warmed before CUDA Graph capture."
            )
        art = compile_cute_factory_aot(
            _OFFLOAD_CUTE_MOD,
            qualname,
            factory_kwargs={"head_dim": int(head_dim), "quant_dtype": str(quant_dtype), "pdl": use_pdl},
            target=target,
            name=export_name,
            allow_spill=False,
            mod_file=_OFFLOAD_CUTE_FILE,
        )
        cobj = load_aot_cobject(art)
        _verify_param_types(cobj, _OFFLOAD_EXPECTED_PARAMS, export_name)
        runner = _ScalarAotRunner(cobj, export_name)
        _OFFLOAD_RUNNER_CACHE[key] = runner
        return runner


def list_paged_kv_offload_aot_specs(
    target: str | None = None,
    *,
    head_dims: Sequence[int] = (64, 128),
    quant_dtypes: Sequence[str] = _OFFLOAD_QUANT_DTYPES,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return Layer-2 CuTe AOT factory specs for host-RAM offload pack/unpack kernels on ``target``."""
    eff_target = str(resolve_target(target, fallback="sm_120a") or "sm_120a")
    eff_pdl = bool(pdl) and supports_pdl(eff_target)
    tag = _pdl_tag(eff_pdl)
    specs: list[dict[str, Any]] = []
    for raw_d in head_dims:
        hd = _require_pos_int(raw_d, "list_paged_kv_offload_aot_specs: head_dim")
        if hd not in (64, 128):
            raise ValueError(f"list_paged_kv_offload_aot_specs: head_dim must be 64 or 128, got {hd}")
        for raw_q in quant_dtypes:
            qd = str(raw_q)
            if qd not in _OFFLOAD_QUANT_DTYPES:
                raise ValueError(
                    f"list_paged_kv_offload_aot_specs: quant_dtype must be in {_OFFLOAD_QUANT_DTYPES}, got {qd!r}"
                )
            qtag = _KV_DTYPE_TAG[qd]
            for kind, qualname in (
                ("pack", "make_paged_kv_offload_pack_kernel"),
                ("unpack", "make_paged_kv_offload_unpack_kernel"),
            ):
                sp: dict[str, Any] = {
                    "mod_name": _OFFLOAD_CUTE_MOD,
                    "qualname": qualname,
                    "factory_kwargs": {"head_dim": hd, "quant_dtype": qd, "pdl": eff_pdl},
                    "target": eff_target,
                    "name": f"sleek_paged_kv_offload_{kind}_{qtag}_d{hd}{tag}",
                    "allow_spill": False,
                    "mod_file": _OFFLOAD_CUTE_FILE,
                }
                if cache_dir is not None:
                    sp["cache_dir"] = cache_dir
                specs.append(sp)
    return specs


def precompile_paged_kv_offload_kernels(
    target: str | None = None,
    *,
    head_dims: Sequence[int] = (64, 128),
    quant_dtypes: Sequence[str] = _OFFLOAD_QUANT_DTYPES,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
    max_workers: int | None = None,
) -> list[AotArtifact]:
    """Compile (or warm from disk cache) paged-KV offload pack/unpack kernels on CPU in parallel."""
    eff_target = str(resolve_target(target, fallback="sm_120a") or "sm_120a")
    specs = list_paged_kv_offload_aot_specs(
        eff_target, head_dims=head_dims, quant_dtypes=quant_dtypes, pdl=pdl, cache_dir=cache_dir
    )
    return precompile_cute_factories(specs, max_workers=max_workers)


class HostBlockPool:
    """Pre-allocated portable pinned host-RAM KV block pool with optional GPU quantize bounce buffers."""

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
        quantize: str | None = None,
        bounce_blocks: int = 8,
        device: str = "cuda",
        target: str | None = None,
    ) -> None:
        from .. import memory_plan

        if memory_plan.active() is not None:
            raise RuntimeError(
                "HostBlockPool cannot allocate portable pinned host memory while sleek.memory_plan is active "
                "(planning mode substitutes unpinned pageable host memory)."
            )
        if _is_any_stream_capturing():
            raise CaptureError(
                "HostBlockPool cannot allocate pinned host memory or GPU bounce buffers during CUDA Graph capture."
            )
        nb = _require_pos_int(num_blocks, "HostBlockPool: num_blocks")
        if isinstance(block_size, bool) or block_size not in _BLOCK_SHIFT:
            raise ValueError(f"HostBlockPool: block_size must be in (16, 32, 64), got {block_size!r}")
        bs = int(block_size)
        hkv = _require_pos_int(num_kv_heads, "HostBlockPool: num_kv_heads")
        if isinstance(head_dim, bool) or head_dim not in (64, 128):
            raise ValueError(f"HostBlockPool: head_dim must be 64 or 128, got {head_dim!r}")
        hd = int(head_dim)
        bb = _require_pos_int(bounce_blocks, "HostBlockPool: bounce_blocks")

        eff_k, eff_v, eff_sm, eff_sd = _validate_kv_format(
            dtype, k_dtype, v_dtype, scale_mode, scale_dtype, "HostBlockPool"
        )
        eff_q: str | None = None if quantize is None else str(quantize)
        if eff_q is not None:
            if eff_q not in _OFFLOAD_QUANT_DTYPES:
                raise ValueError(
                    f"HostBlockPool: quantize must be None or one of {_OFFLOAD_QUANT_DTYPES}, got {quantize!r}"
                )
            if eff_k != "bfloat16" or eff_v != "bfloat16":
                raise ValueError(
                    f"HostBlockPool: on-the-fly quantize={eff_q!r} requires a BF16 GPU cache layout, "
                    f"got k_dtype={eff_k!r}, v_dtype={eff_v!r} (leave quantize=None to copy already-quantized blocks directly)."
                )
            if parse_device(device) is not CUDA:
                raise ValueError(
                    f"HostBlockPool: on-the-fly quantize={eff_q!r} requires a CUDA device for GPU bounce buffers, got {device!r}"
                )

        import sleek

        self.num_blocks = nb
        self.block_size = bs
        self.num_kv_heads = hkv
        self.head_dim = hd
        self.k_dtype = eff_k
        self.v_dtype = eff_v
        self.dtype = eff_k if eff_k == eff_v else f"{eff_k}_{eff_v}"
        self.scale_mode = eff_sm
        self.scale_dtype = eff_sd
        self.quantize = eff_q
        self.host_k_dtype = eff_q if eff_q is not None else eff_k
        self.host_v_dtype = eff_q if eff_q is not None else eff_v
        self.host_scale_mode = "per_token_head" if eff_q is not None else eff_sm
        self.host_scale_dtype = "float32" if eff_q is not None else eff_sd
        self.bounce_blocks = bb
        self.device = device
        self.target = target

        self._free: list[int] = list(range(nb - 1, -1, -1))
        self._allocated: set[int] = set()
        self._per_head_owner_ref: weakref.ReferenceType[Any] | None = None
        # Lock order invariant: ALWAYS acquire _bounce_lock before _ids_lock.
        self._bounce_lock = threading.Lock()
        self._ids_lock = threading.Lock()
        self._ids_host_free: list[Any] = []
        self._ids_in_flight: deque[tuple[Any, tuple[Any, ...]]] = deque()
        self._ids_captured: list[Any] = []
        self._bounce_stream: Any = None
        self._bounce_event: Any = None
        self._cap_session_id: tuple[str, int] | None = None
        self._cap_bounce_stream_h: int | None = None
        self._cap_bounce_event: Any = None

        kv_shape = (nb, bs, hkv, hd)
        self.host_k_cache = sleek.empty(kv_shape, dtype=_sleek_dtype(self.host_k_dtype), device="cpu", pin_memory=True)
        self.host_v_cache = sleek.empty(kv_shape, dtype=_sleek_dtype(self.host_v_dtype), device="cpu", pin_memory=True)

        sc_shape = (nb, bs, hkv) if self.host_scale_mode == "per_token_head" else (hkv,)
        sc_dt = _sleek_dtype(self.host_scale_dtype)
        self.host_k_scale: Any = (
            None
            if self.host_k_dtype == "bfloat16"
            else sleek.empty(sc_shape, dtype=sc_dt, device="cpu", pin_memory=True)
        )
        self.host_v_scale: Any = (
            None
            if self.host_v_dtype == "bfloat16"
            else sleek.empty(sc_shape, dtype=sc_dt, device="cpu", pin_memory=True)
        )

        # Byte strides per host block
        self.k_block_bytes = bs * hkv * hd * _KV_ELEM_BYTES[self.host_k_dtype]
        self.v_block_bytes = bs * hkv * hd * _KV_ELEM_BYTES[self.host_v_dtype]
        sc_eb = 4 if self.host_scale_dtype == "float32" else 1
        self.k_scale_block_bytes = (
            bs * hkv * sc_eb if (self.host_k_scale is not None and self.host_scale_mode == "per_token_head") else 0
        )
        self.v_scale_block_bytes = (
            bs * hkv * sc_eb if (self.host_v_scale is not None and self.host_scale_mode == "per_token_head") else 0
        )
        self.bytes_per_block = (
            self.k_block_bytes + self.v_block_bytes + self.k_scale_block_bytes + self.v_scale_block_bytes
        )
        self.total_bytes = (
            int(self.host_k_cache.numel()) * int(self.host_k_cache.element_size())
            + int(self.host_v_cache.numel()) * int(self.host_v_cache.element_size())
            + (
                int(self.host_k_scale.numel()) * int(self.host_k_scale.element_size())
                if self.host_k_scale is not None
                else 0
            )
            + (
                int(self.host_v_scale.numel()) * int(self.host_v_scale.element_size())
                if self.host_v_scale is not None
                else 0
            )
        )

        # Optional GPU staging bounce buffers for on-the-fly quantize/dequantize
        if eff_q is not None:
            q_dt = _sleek_dtype(eff_q)
            b_shape = (bb, bs, hkv, hd)
            bs_shape = (bb, bs, hkv)
            self.bounce_k: Any = sleek.empty(b_shape, dtype=q_dt, device=device)
            self.bounce_v: Any = sleek.empty(b_shape, dtype=q_dt, device=device)
            self.bounce_k_scale: Any = sleek.empty(bs_shape, dtype=sleek.float32, device=device)
            self.bounce_v_scale: Any = sleek.empty(bs_shape, dtype=sleek.float32, device=device)
            self.bounce_block_ids_dev: Any = sleek.empty((bb,), dtype=sleek.int32, device=device)
            for _ in range(2):
                self._ids_host_free.append(sleek.empty((bb,), dtype=sleek.int32, device="cpu", pin_memory=True))
        else:
            self.bounce_k = None
            self.bounce_v = None
            self.bounce_k_scale = None
            self.bounce_v_scale = None
            self.bounce_block_ids_dev = None

    @property
    def num_free_slots(self) -> int:
        return len(self._free)

    @property
    def num_allocated_slots(self) -> int:
        return len(self._allocated)

    def can_allocate(self, n: int) -> bool:
        """Return True if at least ``n`` free host-RAM slots are available."""
        return _require_nonneg_int(n, "HostBlockPool.can_allocate: n") <= len(self._free)

    def stats(self) -> dict[str, Any]:
        """Return capacity and allocation statistics for this host-RAM pool."""
        return {
            "num_blocks": self.num_blocks,
            "free_slots": len(self._free),
            "allocated_slots": len(self._allocated),
            "bytes_per_block": self.bytes_per_block,
            "total_bytes": self.total_bytes,
            "scale_mode": self.scale_mode,
            "quantize": self.quantize,
        }

    def _check_per_head_owner(self, cache: Any, fn: str, *, bind: bool = True) -> None:
        """Guard against silently clobbering ``per_head`` scales across distinct ``PagedKVCache`` layers."""
        if (
            cache.scale_mode != "per_head"
            or self.quantize is not None
            or (cache.k_scale is None and cache.v_scale is None)
        ):
            return
        owner = self._per_head_owner_ref() if self._per_head_owner_ref is not None else None
        if owner is not None and owner is not cache:
            raise ValueError(
                f"{fn}: HostBlockPool with scale_mode='per_head' cannot be shared across distinct "
                "PagedKVCache layers (would silently overwrite per-head scales); allocate one "
                "HostBlockPool per layer or use scale_mode='per_token_head'."
            )
        if bind and owner is None:
            try:
                self._per_head_owner_ref = weakref.ref(cache)
            except TypeError:
                self._per_head_owner_ref = None

    def allocate_slots(self, n: int) -> list[int]:
        """Allocate ``n`` free host-RAM block slots."""
        cnt = _require_nonneg_int(n, "HostBlockPool.allocate_slots: n")
        if cnt == 0:
            return []
        if cnt > len(self._free):
            raise MemoryError(
                f"HostBlockPool out of host slots: requested {cnt}, available {len(self._free)}, total {self.num_blocks}"
            )
        slots: list[int] = []
        for _ in range(cnt):
            s = self._free.pop()
            self._allocated.add(s)
            slots.append(s)
        return slots

    def free_slots(self, slots: Sequence[int]) -> None:
        """Return previously allocated ``slots`` to the free host pool (validates bounds & double-free)."""
        validated: list[int] = []
        seen: set[int] = set()
        for raw_s in slots:
            s = _require_nonneg_int(raw_s, "HostBlockPool.free_slots: slot")
            if s >= self.num_blocks:
                raise ValueError(f"HostBlockPool.free_slots: invalid slot {s} (num_blocks={self.num_blocks})")
            if s in seen:
                raise ValueError(f"HostBlockPool.free_slots: duplicate slot {s}")
            if s not in self._allocated:
                raise ValueError(f"HostBlockPool.free_slots: double free or unallocated slot {s}")
            seen.add(s)
            validated.append(s)
        for s in validated:
            self._allocated.remove(s)
            self._free.append(s)
        if validated and not self._allocated:
            self._per_head_owner_ref = None

    def _clear_bounce_if_event(self, ev: Any) -> None:
        if ev is None:
            return
        with self._bounce_lock:
            if self._bounce_event is ev:
                self._bounce_event = None
                self._bounce_stream = None

    def _reclaim_ids_host(self, *, _holds_bounce_lock: bool = False) -> None:
        """Return completed in-flight pinned ``ids_host`` buffers to ``_ids_host_free`` (never call during capture)."""
        if _is_any_stream_capturing():
            return
        completed_evs: list[Any] = []
        try:
            with self._ids_lock:
                n_pending = len(self._ids_in_flight)
                for _ in range(n_pending):
                    entry = self._ids_in_flight.popleft()
                    ev, bufs = entry
                    if ev is None:
                        self._ids_in_flight.append(entry)
                        continue
                    try:
                        done = bool(ev.query())
                    except Exception:
                        self._ids_in_flight.appendleft(entry)
                        raise
                    if done:
                        self._ids_host_free.extend(bufs)
                        completed_evs.append(ev)
                    else:
                        self._ids_in_flight.append(entry)
        finally:
            if completed_evs:
                if _holds_bounce_lock:
                    if any(self._bounce_event is ev for ev in completed_evs):
                        self._bounce_event = None
                        self._bounce_stream = None
                else:
                    for ev in completed_evs:
                        self._clear_bounce_if_event(ev)

    def _borrow_ids_buffers(self, count: int, *, capturing: bool, _holds_bounce_lock: bool = False) -> list[Any]:
        """Atomically reserve ``count`` pinned ``(bounce_blocks,)`` int32 staging buffers before DMA enqueue."""
        if count <= 0:
            return []
        if not capturing:
            self._reclaim_ids_host(_holds_bounce_lock=_holds_bounce_lock)
        got: list[Any] = []
        with self._ids_lock:
            if capturing and len(self._ids_host_free) < count:
                avail = len(self._ids_host_free)
                raise CaptureError(
                    f"HostBlockPool: need {count} pre-allocated pinned block-id staging buffer(s) during CUDA Graph "
                    f"capture, but only {avail} free. Warm up this chunk count outside sleek.cuda.graph() first."
                )
            while len(got) < count and self._ids_host_free:
                got.append(self._ids_host_free.pop())
        missing = count - len(got)
        if missing <= 0:
            return got
        import sleek

        try:
            for _ in range(missing):
                got.append(sleek.empty((self.bounce_blocks,), dtype=sleek.int32, device="cpu", pin_memory=True))
        except Exception:
            with self._ids_lock:
                self._ids_host_free.extend(got)
            raise
        return got

    def _retain_captured_ids(self, bufs: Sequence[Any]) -> None:
        """Retain staging buffers referenced by an external or cross-thread captured CUDA Graph."""
        if not bufs:
            return
        with self._ids_lock:
            self._ids_captured.extend(bufs)

    def _release_ids_buffers(self, bufs: Sequence[Any]) -> None:
        if not bufs:
            return
        with self._ids_lock:
            self._ids_host_free.extend(bufs)

    def _track_ids_in_flight(self, done_event: Any, bufs: Sequence[Any]) -> tuple[Any, tuple[Any, ...]] | None:
        if not bufs:
            return None
        entry = (done_event, tuple(bufs))
        with self._ids_lock:
            self._ids_in_flight.append(entry)
        return entry

    def _finish_ids_entry(self, entry: tuple[Any, tuple[Any, ...]] | None) -> None:
        if entry is None:
            return
        with self._ids_lock:
            kept: deque[tuple[Any, tuple[Any, ...]]] = deque()
            found = False
            while self._ids_in_flight:
                cur = self._ids_in_flight.popleft()
                if cur is entry:
                    found = True
                else:
                    kept.append(cur)
            self._ids_in_flight = kept
            if found:
                self._ids_host_free.extend(entry[1])

    def _check_bounce_capture_safe(
        self,
        dma_stream: Any,
        *,
        capturing: bool,
        session_id: tuple[str, int] | None = None,
        check_session: bool = True,
    ) -> None:
        if not capturing:
            return
        from .. import cuda as _cuda

        cur_h = _cuda._raw_stream_handle(dma_stream)
        if self._bounce_event is not None and self._bounce_stream is not None:
            prev_h = _cuda._raw_stream_handle(self._bounce_stream)
            if prev_h != cur_h:
                raise CaptureError(
                    "HostBlockPool: cannot capture a cross-stream wait on a prior non-captured bounce event "
                    "(CUDA Graph external-event isolation). Wait on the prior transfer or capture on the same DMA stream."
                )
        if check_session and session_id is None and self._cap_bounce_stream_h is not None and self._cap_bounce_stream_h != cur_h:
            raise CaptureError(
                "HostBlockPool: cannot share one quantized HostBlockPool across multiple streams in external "
                "CUDA Graph capture without a driver capture session ID."
            )

    def _sync_bounce_stream(
        self, dma_stream: Any, *, capturing: bool = False, session_id: tuple[str, int] | None = None
    ) -> None:
        from .. import cuda as _cuda

        self._check_bounce_capture_safe(dma_stream, capturing=capturing, session_id=session_id)
        cur_h = _cuda._raw_stream_handle(dma_stream)
        if capturing:
            if (
                session_id is not None
                and self._cap_session_id == session_id
                and self._cap_bounce_stream_h is not None
                and self._cap_bounce_event is not None
                and self._cap_bounce_stream_h != cur_h
            ):
                dma_stream.wait_event(self._cap_bounce_event)
            elif session_id is not None and self._cap_session_id != session_id:
                self._cap_session_id = None
                self._cap_bounce_stream_h = None
                self._cap_bounce_event = None
            return
        self._cap_session_id = None
        self._cap_bounce_stream_h = None
        self._cap_bounce_event = None
        if self._bounce_event is not None and self._bounce_stream is not None:
            prev_h = _cuda._raw_stream_handle(self._bounce_stream)
            if prev_h != cur_h:
                dma_stream.wait_event(self._bounce_event)

    def explain(self) -> str:
        mib = self.total_bytes / float(1 << 20)
        q_s = f", quantize={self.quantize}" if self.quantize is not None else ""
        return (
            f"HostBlockPool(blocks={self.num_blocks}, free={self.num_free_slots}, "
            f"block_size={self.block_size}, Hkv={self.num_kv_heads}, D={self.head_dim}, "
            f"host_dtypes=({self.host_k_dtype},{self.host_v_dtype}){q_s}, "
            f"pinned_ram={mib:.2f} MiB, bounce_blocks={self.bounce_blocks})"
        )

    def __repr__(self) -> str:
        return self.explain()


class OffloadHandle:
    """Async DMA completion handle retaining strong references to all backing buffers until completion."""

    def __init__(
        self,
        *,
        direction: str,
        block_ids: tuple[int, ...],
        host_slots: tuple[int, ...],
        done_event: Any,
        dma_stream: Any,
        host_pool: HostBlockPool | None = None,
        ids_flight_entry: tuple[Any, tuple[Any, ...]] | None = None,
        keep: tuple[Any, ...] = (),
        completed: bool = False,
        captured: bool = False,
        sub_handles: tuple["OffloadHandle", ...] = (),
    ) -> None:
        self.direction = str(direction)
        self.block_ids = block_ids
        self.host_slots = host_slots
        self.done_event = done_event
        self.dma_stream = dma_stream
        self._host_pool = host_pool
        self._ids_flight_entry = ids_flight_entry
        self._keep: tuple[Any, ...] = keep
        self._done = bool(completed)
        self._captured = bool(captured)
        self._sub_handles: tuple[OffloadHandle, ...] = sub_handles

    def _finish(self) -> None:
        if self._done:
            return
        self._done = True
        # Strict lock order: _bounce_lock (via _clear_bounce_if_event) BEFORE _ids_lock (via _finish_ids_entry).
        if (not self._captured) and self._host_pool is not None and self.done_event is not None:
            self._host_pool._clear_bounce_if_event(self.done_event)
        if self._host_pool is not None and self._ids_flight_entry is not None:
            self._host_pool._finish_ids_entry(self._ids_flight_entry)
        self._ids_flight_entry = None
        for sh in self._sub_handles:
            sh._finish()
        self._sub_handles = ()
        self._keep = ()

    def is_done(self) -> bool:
        """Query whether the async transfer has completed (raises ``CaptureError`` during graph capture)."""
        if self._done:
            return True
        _raise_if_capturing("OffloadHandle.is_done", stream=self.dma_stream)
        if self._captured:
            self._finish()
            return True
        if self.done_event is None or bool(self.done_event.query()):
            self._finish()
            return True
        return False

    def wait(self) -> None:
        """Synchronize the host until the async transfer finishes (raises ``CaptureError`` during graph capture)."""
        if self._done:
            return
        _raise_if_capturing("OffloadHandle.wait", stream=self.dma_stream)
        if self._captured:
            self._finish()
            return
        if self.done_event is not None:
            self.done_event.synchronize()
        self._finish()

    def wait_on(self, stream: Any) -> None:
        """Enqueue a GPU-side stream wait on ``done_event`` (CUDAGraph capture-safe)."""
        if stream is None:
            raise ValueError("OffloadHandle.wait_on: stream must not be None")
        if self._done or self.done_event is None:
            return
        if self._captured and not (
            _is_any_stream_capturing(stream)
            or (self.dma_stream is not None and _is_any_stream_capturing(self.dma_stream))
        ):
            return
        _as_sleek_stream(stream).wait_event(self.done_event)

    def __repr__(self) -> str:
        return (
            f"OffloadHandle(direction={self.direction!r}, blocks={len(self.block_ids)}, "
            f"done={self._done})"
        )


def _async_copy_batches(
    dsts: list[int],
    srcs: list[int],
    sizes: list[int],
    dma_stream: Any,
    keep_objs: tuple[Any, ...],
) -> None:
    if not dsts:
        return
    from .. import cuda as _cuda

    eff_keep = tuple(o for o in keep_objs if o is not None)
    if _capture.depth > 0 and eff_keep:
        _capture.keep(*eff_keep)

    use_batch = False
    try:
        use_batch = bool(_cuda.graph_capabilities().get("memcpy_batch"))
    except (RuntimeError, AttributeError, KeyError):
        use_batch = False

    if use_batch:
        _cuda.memcpy_batch(dsts, srcs, sizes, stream=dma_stream)
        return

    raw_stream = _cuda._raw_stream_handle(dma_stream)
    for d_ptr, s_ptr, sz in zip(dsts, srcs, sizes, strict=True):
        if sz > 0:
            _native.memcpy(int(d_ptr), int(s_ptr), int(sz), sync=False, stream=raw_stream)


def _validate_transfer_args(
    cache: Any,
    host_pool: HostBlockPool,
    block_ids: Sequence[int],
    host_slots: Sequence[int],
    *,
    direction: str,
    dma_stream: Any,
    compute_stream: Any,
    wait_event: Any,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    fn = f"{direction}_blocks"
    if len(block_ids) != len(host_slots):
        raise ValueError(f"{fn}: len(block_ids) ({len(block_ids)}) != len(host_slots) ({len(host_slots)})")
    if compute_stream is None and wait_event is None:
        raise ValueError(f"{fn}: requires explicit compute_stream or wait_event ordering")
    if (
        cache.block_size != host_pool.block_size
        or cache.num_kv_heads != host_pool.num_kv_heads
        or cache.head_dim != host_pool.head_dim
        or cache.k_dtype != host_pool.k_dtype
        or cache.v_dtype != host_pool.v_dtype
        or cache.scale_mode != host_pool.scale_mode
        or cache.scale_dtype != host_pool.scale_dtype
    ):
        raise ValueError(
            f"{fn}: cache layout mismatch between PagedKVCache and HostBlockPool "
            f"(cache=({cache.block_size},{cache.num_kv_heads},{cache.head_dim},{cache.k_dtype},{cache.v_dtype},{cache.scale_mode},{cache.scale_dtype}), "
            f"pool=({host_pool.block_size},{host_pool.num_kv_heads},{host_pool.head_dim},{host_pool.k_dtype},{host_pool.v_dtype},{host_pool.scale_mode},{host_pool.scale_dtype}))"
        )
    if dma_stream is None:
        raise ValueError(f"{fn}: dma_stream must not be None")

    _check_contig("cache.k_cache", cache.k_cache, fn)
    _check_contig("cache.v_cache", cache.v_cache, fn)
    _check_contig("host_pool.host_k_cache", host_pool.host_k_cache, fn)
    _check_contig("host_pool.host_v_cache", host_pool.host_v_cache, fn)
    want_kv_shape = (cache.num_blocks, cache.block_size, cache.num_kv_heads, cache.head_dim)
    want_sc_shape = (
        (cache.num_blocks, cache.block_size, cache.num_kv_heads)
        if cache.scale_mode == "per_token_head"
        else (cache.num_kv_heads,)
    )
    gpu_items: list[tuple[str, Any]] = [("cache.k_cache", cache.k_cache), ("cache.v_cache", cache.v_cache)]
    for nm, t in (("cache.k_cache", cache.k_cache), ("cache.v_cache", cache.v_cache)):
        if not bool(getattr(t, "is_cuda", False)):
            raise ValueError(f"{fn}: {nm} must be a CUDA tensor")
        if tuple(int(x) for x in t.shape) != want_kv_shape:
            raise ValueError(f"{fn}: {nm} shape {tuple(t.shape)} != expected {want_kv_shape}")
        if direction == "reload":
            _check_writable(nm, t, fn)
    for nm, sc in (("cache.k_scale", cache.k_scale), ("cache.v_scale", cache.v_scale)):
        if sc is not None:
            _check_contig(nm, sc, fn)
            if not bool(getattr(sc, "is_cuda", False)):
                raise ValueError(f"{fn}: {nm} must be a CUDA tensor")
            if tuple(int(x) for x in sc.shape) != want_sc_shape:
                raise ValueError(f"{fn}: {nm} shape {tuple(sc.shape)} != expected {want_sc_shape}")
            if direction == "reload":
                _check_writable(nm, sc, fn)
            gpu_items.append((nm, sc))
    dev_idx = _check_same_cuda_device(gpu_items, fn)
    _check_primary_cuda_device(dev_idx, fn)
    if host_pool.host_k_scale is not None:
        _check_contig("host_pool.host_k_scale", host_pool.host_k_scale, fn)
    if host_pool.host_v_scale is not None:
        _check_contig("host_pool.host_v_scale", host_pool.host_v_scale, fn)

    blks: list[int] = []
    slots: list[int] = []
    seen_blks: set[int] = set()
    seen_slots: set[int] = set()
    for raw_b, raw_s in zip(block_ids, host_slots, strict=True):
        b = _require_nonneg_int(raw_b, f"{fn}: block_id")
        s = _require_nonneg_int(raw_s, f"{fn}: host_slot")
        if b >= cache.num_blocks:
            raise ValueError(f"{fn}: block_id {b} out of range (cache.num_blocks={cache.num_blocks})")
        if s >= host_pool.num_blocks:
            raise ValueError(f"{fn}: host_slot {s} out of range (host_pool.num_blocks={host_pool.num_blocks})")
        if direction == "reload" and b in seen_blks:
            raise ValueError(f"{fn}: duplicate destination GPU block_id {b}")
        if direction == "offload" and s in seen_slots:
            raise ValueError(f"{fn}: duplicate destination host_slot {s}")
        seen_blks.add(b)
        seen_slots.add(s)
        blks.append(b)
        slots.append(s)
    return tuple(blks), tuple(slots)


def _order_dma_after_producer(dma_stream: Any, compute_stream: Any, wait_event: Any) -> None:
    from .. import cuda as _cuda

    if wait_event is not None:
        dma_stream.wait_event(wait_event)
        return
    if compute_stream is not None:
        c_stream = _as_sleek_stream(compute_stream)
        if _cuda._raw_stream_handle(c_stream) != _cuda._raw_stream_handle(dma_stream):
            ev = _record_stream_event(c_stream)
            dma_stream.wait_event(ev)


def _transfer_blocks(
    cache: Any,
    host_pool: HostBlockPool,
    block_ids: Sequence[int],
    host_slots: Sequence[int],
    *,
    direction: str,
    dma_stream: Any,
    compute_stream: Any = None,
    wait_event: Any = None,
    allocator: BlockAllocator | None = None,
    pdl: bool = True,
) -> OffloadHandle:
    fn = f"{direction}_blocks"
    blks, slots = _validate_transfer_args(
        cache,
        host_pool,
        block_ids,
        host_slots,
        direction=direction,
        dma_stream=dma_stream,
        compute_stream=compute_stream,
        wait_event=wait_event,
    )
    if not blks:
        return OffloadHandle(
            direction=direction,
            block_ids=(),
            host_slots=(),
            done_event=None,
            dma_stream=dma_stream,
            completed=True,
        )

    eff_dma = _as_sleek_stream(dma_stream)
    eff_comp = _as_sleek_stream(compute_stream) if (wait_event is None and compute_stream is not None) else None
    is_offload = direction == "offload"
    if is_offload:
        host_pool._check_per_head_owner(cache, fn, bind=False)
    base_keep = (
        cache,
        cache.k_cache,
        cache.v_cache,
        cache.k_scale,
        cache.v_scale,
        host_pool,
        host_pool.host_k_cache,
        host_pool.host_v_cache,
        host_pool.host_k_scale,
        host_pool.host_v_scale,
    )

    from .. import cuda as _cuda

    raw_dma_pre = _cuda._raw_stream_handle(eff_dma)
    raw_comp_pre = _cuda._raw_stream_handle(eff_comp) if eff_comp is not None else None
    with contextlib.ExitStack() as stack:
        borrowed_ids: list[Any] = []
        capturing = _is_any_stream_capturing(eff_dma) or (
            eff_comp is not None and _is_any_stream_capturing(eff_comp)
        )
        pre_session_id: tuple[str, int] | None = None
        runner: _ScalarAotRunner | None = None
        if host_pool.quantize is not None:
            eff_target = str(resolve_target(host_pool.target or cache.target))
            eff_pdl = bool(pdl) and supports_pdl(eff_target)
            runner = _get_offload_runner(
                "pack" if is_offload else "unpack",
                eff_target,
                host_pool.head_dim,
                host_pool.quantize,
                pdl=eff_pdl,
            )
            bf16_al = 8 if host_pool.head_dim == 128 else 4
            q_al = 4 if host_pool.head_dim == 128 else 2
            _check_ptr_align("cache.k_cache", cache.k_cache, bf16_al, fn)
            _check_ptr_align("cache.v_cache", cache.v_cache, bf16_al, fn)
            _check_ptr_align("bounce_k", host_pool.bounce_k, q_al, fn)
            _check_ptr_align("bounce_v", host_pool.bounce_v, q_al, fn)
            _check_ptr_align("bounce_k_scale", host_pool.bounce_k_scale, 4, fn)
            _check_ptr_align("bounce_v_scale", host_pool.bounce_v_scale, 4, fn)
            _check_ptr_align("bounce_block_ids_dev", host_pool.bounce_block_ids_dev, 4, fn)
            bb = host_pool.bounce_blocks
            for start in range(0, len(blks), bb):
                clen = len(blks[start : start + bb])
                _check_grid_bounds(clen * host_pool.block_size, host_pool.num_kv_heads, 1, fn)

            stack.enter_context(host_pool._bounce_lock)
            capturing = _is_any_stream_capturing(eff_dma) or (
                eff_comp is not None and _is_any_stream_capturing(eff_comp)
            )
            if capturing:
                pre_session_id = _resolve_capture_session_id(raw_dma_pre)
                if pre_session_id is None and raw_comp_pre is not None:
                    pre_session_id = _resolve_capture_session_id(raw_comp_pre)
            host_pool._check_bounce_capture_safe(
                eff_dma, capturing=capturing, session_id=pre_session_id, check_session=False
            )
            n_chunks = (len(blks) + bb - 1) // bb
            borrowed_ids = host_pool._borrow_ids_buffers(n_chunks, capturing=capturing, _holds_bounce_lock=True)

        # All validation, kernel resolution, capture-isolation checks, and staging reservations succeeded.
        enqueued = False
        began_offload = False
        retained_captured = False
        session_id: tuple[str, int] | None = pre_session_id
        done_ev: Any = None
        flight_entry: tuple[Any, tuple[Any, ...]] | None = None
        try:
            if host_pool.quantize is not None:
                bb = host_pool.bounce_blocks
                for ci, start in enumerate(range(0, len(blks), bb)):
                    chunk_b = blks[start : start + bb]
                    ids_np = borrowed_ids[ci].numpy()
                    for i, bid in enumerate(chunk_b):
                        ids_np[i] = bid

            if is_offload and allocator is not None:
                allocator.begin_offload(blks, None)
                began_offload = True
                for s in slots:
                    allocator.evict_host_slot(s)

            _order_dma_after_producer(eff_dma, eff_comp, wait_event)
            post_cid = _stream_capture_id(raw_dma_pre)
            if post_cid is not None:
                capturing = True
                session_id = ("cuda", post_cid)
            elif capturing:
                session_id = _resolve_capture_session_id(raw_dma_pre) or pre_session_id

            if host_pool.quantize is None:
                # Direct raw copy (BF16 or already-quantized GPU cache with zero re-quantization!)
                dsts: list[int] = []
                srcs: list[int] = []
                sizes: list[int] = []
                gk_base = int(cache.k_cache.data_ptr())
                gv_base = int(cache.v_cache.data_ptr())
                hk_base = int(host_pool.host_k_cache.data_ptr())
                hv_base = int(host_pool.host_v_cache.data_ptr())
                kb = host_pool.k_block_bytes
                vb = host_pool.v_block_bytes

                def _add(g_ptr: int, h_ptr: int, nbytes: int) -> None:
                    if nbytes <= 0:
                        return
                    if is_offload:
                        dsts.append(h_ptr)
                        srcs.append(g_ptr)
                    else:
                        dsts.append(g_ptr)
                        srcs.append(h_ptr)
                    sizes.append(nbytes)

                for b, s in zip(blks, slots, strict=True):
                    _add(gk_base + b * kb, hk_base + s * kb, kb)
                    _add(gv_base + b * vb, hv_base + s * vb, vb)

                if cache.scale_mode == "per_token_head":
                    ksb = host_pool.k_scale_block_bytes
                    vsb = host_pool.v_scale_block_bytes
                    if cache.k_scale is not None and ksb > 0:
                        gks_base = int(cache.k_scale.data_ptr())
                        hks_base = int(host_pool.host_k_scale.data_ptr())
                        for b, s in zip(blks, slots, strict=True):
                            _add(gks_base + b * ksb, hks_base + s * ksb, ksb)
                    if cache.v_scale is not None and vsb > 0:
                        gvs_base = int(cache.v_scale.data_ptr())
                        hvs_base = int(host_pool.host_v_scale.data_ptr())
                        for b, s in zip(blks, slots, strict=True):
                            _add(gvs_base + b * vsb, hvs_base + s * vsb, vsb)
                else:
                    # per_head scales: copy shared [Hkv] vectors once per transfer
                    if cache.k_scale is not None and host_pool.host_k_scale is not None:
                        nbytes = int(cache.k_scale.numel()) * int(cache.k_scale.element_size())
                        _add(int(cache.k_scale.data_ptr()), int(host_pool.host_k_scale.data_ptr()), nbytes)
                    if cache.v_scale is not None and host_pool.host_v_scale is not None:
                        nbytes = int(cache.v_scale.numel()) * int(cache.v_scale.element_size())
                        _add(int(cache.v_scale.data_ptr()), int(host_pool.host_v_scale.data_ptr()), nbytes)

                enqueued = True
                _async_copy_batches(dsts, srcs, sizes, eff_dma, base_keep)
                if is_offload:
                    host_pool._check_per_head_owner(cache, fn, bind=True)
            else:
                assert runner is not None
                host_pool._sync_bounce_stream(eff_dma, capturing=capturing, session_id=session_id)
                bshift = _BLOCK_SHIFT[host_pool.block_size]
                bmask = host_pool.block_size - 1
                bk_base = int(host_pool.bounce_k.data_ptr())
                bv_base = int(host_pool.bounce_v.data_ptr())
                bks_base = int(host_pool.bounce_k_scale.data_ptr())
                bvs_base = int(host_pool.bounce_v_scale.data_ptr())
                hk_base = int(host_pool.host_k_cache.data_ptr())
                hv_base = int(host_pool.host_v_cache.data_ptr())
                hks_base = int(host_pool.host_k_scale.data_ptr())
                hvs_base = int(host_pool.host_v_scale.data_ptr())
                kb = host_pool.k_block_bytes
                vb = host_pool.v_block_bytes
                ksb = host_pool.k_scale_block_bytes
                vsb = host_pool.v_scale_block_bytes
                bb = host_pool.bounce_blocks

                raw_dma = raw_dma_pre
                if capturing and borrowed_ids:
                    kept_by_sleek = (_capture.depth > 0) and (_capture.keep(*borrowed_ids) is not False)
                    if not kept_by_sleek:
                        host_pool._retain_captured_ids(borrowed_ids)
                    retained_captured = True
                for ci, start in enumerate(range(0, len(blks), bb)):
                    chunk_b = blks[start : start + bb]
                    chunk_s = slots[start : start + bb]
                    clen = len(chunk_b)
                    gx = clen * host_pool.block_size
                    ids_host = borrowed_ids[ci]
                    chunk_keep = (
                        *base_keep,
                        host_pool.bounce_k,
                        host_pool.bounce_v,
                        host_pool.bounce_k_scale,
                        host_pool.bounce_v_scale,
                        host_pool.bounce_block_ids_dev,
                        ids_host,
                    )

                    # Async upload chunk block_ids from disjoint pinned host staging buffer -> bounce_block_ids_dev
                    if _capture.depth > 0:
                        _capture.keep(ids_host, host_pool.bounce_block_ids_dev)
                    enqueued = True
                    _native.memcpy(
                        int(host_pool.bounce_block_ids_dev.data_ptr()),
                        int(ids_host.data_ptr()),
                        clen * 4,
                        sync=False,
                        stream=raw_dma,
                    )

                    if is_offload:
                        runner.launch_scalar(
                            eff_dma,
                            chunk_keep,
                            int(cache.k_cache.data_ptr()),
                            int(cache.v_cache.data_ptr()),
                            int(host_pool.bounce_block_ids_dev.data_ptr()),
                            bk_base,
                            bv_base,
                            bks_base,
                            bvs_base,
                            int(host_pool.num_kv_heads),
                            int(bshift),
                            int(bmask),
                            int(cache.num_blocks),
                            int(gx),
                            int(host_pool.num_kv_heads),
                        )
                        dsts_c: list[int] = []
                        srcs_c: list[int] = []
                        sizes_c: list[int] = []
                        for i, s in enumerate(chunk_s):
                            dsts_c.extend((hk_base + s * kb, hv_base + s * vb, hks_base + s * ksb, hvs_base + s * vsb))
                            srcs_c.extend((bk_base + i * kb, bv_base + i * vb, bks_base + i * ksb, bvs_base + i * vsb))
                            sizes_c.extend((kb, vb, ksb, vsb))
                        _async_copy_batches(dsts_c, srcs_c, sizes_c, eff_dma, chunk_keep)
                    else:
                        dsts_c = []
                        srcs_c = []
                        sizes_c = []
                        for i, s in enumerate(chunk_s):
                            dsts_c.extend((bk_base + i * kb, bv_base + i * vb, bks_base + i * ksb, bvs_base + i * vsb))
                            srcs_c.extend((hk_base + s * kb, hv_base + s * vb, hks_base + s * ksb, hvs_base + s * vsb))
                            sizes_c.extend((kb, vb, ksb, vsb))
                        _async_copy_batches(dsts_c, srcs_c, sizes_c, eff_dma, chunk_keep)
                        runner.launch_scalar(
                            eff_dma,
                            chunk_keep,
                            bk_base,
                            bv_base,
                            bks_base,
                            bvs_base,
                            int(host_pool.bounce_block_ids_dev.data_ptr()),
                            int(cache.k_cache.data_ptr()),
                            int(cache.v_cache.data_ptr()),
                            int(host_pool.num_kv_heads),
                            int(bshift),
                            int(bmask),
                            int(cache.num_blocks),
                            int(gx),
                            int(host_pool.num_kv_heads),
                        )

            # Always record done_ev so wait_on(stream) joins capture forks properly.
            done_ev = _record_stream_event(eff_dma)
            if capturing:
                if _capture.depth > 0:
                    _capture.keep(done_ev)
                if host_pool.quantize is not None:
                    host_pool._cap_session_id = session_id
                    host_pool._cap_bounce_stream_h = raw_dma_pre
                    host_pool._cap_bounce_event = done_ev
            elif host_pool.quantize is not None:
                host_pool._bounce_stream = eff_dma
                host_pool._bounce_event = done_ev
                flight_entry = host_pool._track_ids_in_flight(done_ev, borrowed_ids)
            if not is_offload:
                _bump_version(cache.k_cache)
                _bump_version(cache.v_cache)
                if cache.k_scale is not None:
                    _bump_version(cache.k_scale)
                if cache.v_scale is not None:
                    _bump_version(cache.v_scale)
        except Exception:
            if not enqueued:
                if borrowed_ids and not retained_captured:
                    host_pool._release_ids_buffers(borrowed_ids)
                if began_offload and allocator is not None:
                    allocator.cancel_offload(blks)
            elif host_pool.quantize is not None and borrowed_ids:
                if capturing:
                    if not retained_captured:
                        host_pool._retain_captured_ids(borrowed_ids)
                elif flight_entry is None:
                    # Work already entered eff_dma: pin staging buffers behind a fence event instead of recycling early.
                    try:
                        fence_ev = _record_stream_event(eff_dma)
                        host_pool._bounce_stream = eff_dma
                        host_pool._bounce_event = fence_ev
                        host_pool._track_ids_in_flight(fence_ev, borrowed_ids)
                    except Exception:
                        host_pool._track_ids_in_flight(None, borrowed_ids)
            raise

    keep_all = base_keep + (
        (
            host_pool.bounce_k,
            host_pool.bounce_v,
            host_pool.bounce_k_scale,
            host_pool.bounce_v_scale,
            host_pool.bounce_block_ids_dev,
        )
        if host_pool.quantize is not None
        else ()
    ) + tuple(borrowed_ids)

    handle = OffloadHandle(
        direction=direction,
        block_ids=blks,
        host_slots=slots,
        done_event=done_ev,
        dma_stream=eff_dma,
        host_pool=host_pool,
        ids_flight_entry=flight_entry,
        keep=keep_all,
        completed=False,
        captured=capturing,
    )
    if is_offload and allocator is not None:
        allocator._offloading.update({b: handle for b in blks})
    return handle


def offload_blocks(
    cache: Any,
    host_pool: HostBlockPool,
    block_ids: Sequence[int],
    host_slots: Sequence[int],
    *,
    dma_stream: Any,
    compute_stream: Any = None,
    wait_event: Any = None,
    allocator: BlockAllocator | None = None,
    pdl: bool = True,
) -> OffloadHandle:
    """Asynchronously offload GPU ``block_ids`` from ``cache`` into ``host_pool`` ``host_slots``."""
    return _transfer_blocks(
        cache,
        host_pool,
        block_ids,
        host_slots,
        direction="offload",
        dma_stream=dma_stream,
        compute_stream=compute_stream,
        wait_event=wait_event,
        allocator=allocator,
        pdl=pdl,
    )


def reload_blocks(
    cache: Any,
    host_pool: HostBlockPool,
    block_ids: Sequence[int],
    host_slots: Sequence[int],
    *,
    dma_stream: Any,
    compute_stream: Any = None,
    wait_event: Any = None,
    pdl: bool = True,
) -> OffloadHandle:
    """Asynchronously reload ``host_pool`` ``host_slots`` into GPU ``block_ids`` of ``cache``."""
    return _transfer_blocks(
        cache,
        host_pool,
        block_ids,
        host_slots,
        direction="reload",
        dma_stream=dma_stream,
        compute_stream=compute_stream,
        wait_event=wait_event,
        pdl=pdl,
    )


def _transfer_layer_blocks(
    caches: Sequence[Any],
    host_pool: HostBlockPool | Sequence[HostBlockPool],
    block_ids: Sequence[int],
    host_slots_per_layer: Sequence[Sequence[int]],
    *,
    direction: str,
    dma_stream: Any,
    compute_stream: Any = None,
    wait_event: Any = None,
    pdl: bool = True,
) -> OffloadHandle:
    fn = f"{direction}_layer_blocks"
    if isinstance(caches, (str, bytes)) or not isinstance(caches, Sequence):
        raise TypeError(f"{fn}: caches must be a sequence of PagedKVCache objects")
    cache_list = list(caches)
    if not cache_list:
        raise ValueError(f"{fn}: caches must be non-empty")
    seen_cache_ids: set[int] = set()
    for i, c in enumerate(cache_list):
        cid = id(c)
        if cid in seen_cache_ids:
            raise ValueError(f"{fn}: caches must contain distinct PagedKVCache objects (duplicate at index {i})")
        seen_cache_ids.add(cid)

    if isinstance(host_slots_per_layer, (str, bytes)) or not isinstance(host_slots_per_layer, Sequence):
        raise TypeError(f"{fn}: host_slots_per_layer must be a sequence of per-layer slot sequences")
    slots_list = list(host_slots_per_layer)
    if len(slots_list) != len(cache_list):
        raise ValueError(
            f"{fn}: len(host_slots_per_layer) ({len(slots_list)}) != len(caches) ({len(cache_list)})"
        )

    if isinstance(host_pool, HostBlockPool):
        pool_list = [host_pool] * len(cache_list)
    elif isinstance(host_pool, Sequence) and not isinstance(host_pool, (str, bytes)):
        pool_list = list(host_pool)
        if len(pool_list) != len(cache_list):
            raise ValueError(f"{fn}: len(host_pool) ({len(pool_list)}) != len(caches) ({len(cache_list)})")
        for i, p in enumerate(pool_list):
            if not isinstance(p, HostBlockPool):
                raise TypeError(f"{fn}: host_pool[{i}] must be a HostBlockPool, got {type(p).__name__}")
    else:
        raise TypeError(f"{fn}: host_pool must be a HostBlockPool or sequence of HostBlockPool")

    is_offload = direction == "offload"
    pool_groups: dict[int, list[int]] = {}
    for i, p in enumerate(pool_list):
        pool_groups.setdefault(id(p), []).append(i)
    for idxs in pool_groups.values():
        if len(idxs) > 1:
            p0 = pool_list[idxs[0]]
            for i in idxs:
                c = cache_list[i]
                if (
                    c.scale_mode == "per_head"
                    and p0.quantize is None
                    and (c.k_scale is not None or c.v_scale is not None)
                ):
                    raise ValueError(
                        f"{fn}: cannot share a single HostBlockPool across {len(idxs)} distinct "
                        "PagedKVCache layers when scale_mode='per_head' (would silently overwrite "
                        "per-head scales); pass one HostBlockPool per layer or use scale_mode='per_token_head'."
                    )

    validated_layers: list[tuple[Any, HostBlockPool, tuple[int, ...], tuple[int, ...]]] = []
    used_slots_by_pool: dict[int, set[int]] = {}
    for i, (c, p, raw_slots) in enumerate(zip(cache_list, pool_list, slots_list, strict=True)):
        blks_i, slots_i = _validate_transfer_args(
            c,
            p,
            block_ids,
            raw_slots,
            direction=direction,
            dma_stream=dma_stream,
            compute_stream=compute_stream,
            wait_event=wait_event,
        )
        seen_pool_slots = used_slots_by_pool.setdefault(id(p), set())
        for s in slots_i:
            if s in seen_pool_slots:
                raise ValueError(
                    f"{fn}: overlapping host_slot {s} across layers sharing the same HostBlockPool (layer {i})"
                )
            seen_pool_slots.add(s)
        if is_offload and blks_i:
            p._check_per_head_owner(c, fn, bind=False)
        validated_layers.append((c, p, blks_i, slots_i))

    blks = validated_layers[0][2]
    if not blks:
        return OffloadHandle(
            direction=direction,
            block_ids=(),
            host_slots=(),
            done_event=None,
            dma_stream=dma_stream,
            completed=True,
        )

    eff_dma = _as_sleek_stream(dma_stream)
    eff_comp = _as_sleek_stream(compute_stream) if (wait_event is None and compute_stream is not None) else None
    all_slots_flat = tuple(s for _c, _p, _b, sl in validated_layers for s in sl)

    if all(p.quantize is None for p in pool_list):
        capturing = _is_any_stream_capturing(eff_dma) or (
            eff_comp is not None and _is_any_stream_capturing(eff_comp)
        )
        _order_dma_after_producer(eff_dma, eff_comp, wait_event)
        from .. import cuda as _cuda

        raw_dma_pre = _cuda._raw_stream_handle(eff_dma)
        if _stream_capture_id(raw_dma_pre) is not None:
            capturing = True

        dsts: list[int] = []
        srcs: list[int] = []
        sizes: list[int] = []
        keep_objs: list[Any] = []
        seen_keep: set[int] = set()

        def _add_keep(obj: Any) -> None:
            if obj is not None and id(obj) not in seen_keep:
                seen_keep.add(id(obj))
                keep_objs.append(obj)

        def _add(g_ptr: int, h_ptr: int, nbytes: int) -> None:
            if nbytes <= 0:
                return
            if is_offload:
                dsts.append(h_ptr)
                srcs.append(g_ptr)
            else:
                dsts.append(g_ptr)
                srcs.append(h_ptr)
            sizes.append(nbytes)

        for c, p, blks_i, slots_i in validated_layers:
            for o in (
                c,
                c.k_cache,
                c.v_cache,
                c.k_scale,
                c.v_scale,
                p,
                p.host_k_cache,
                p.host_v_cache,
                p.host_k_scale,
                p.host_v_scale,
            ):
                _add_keep(o)
            gk_base = int(c.k_cache.data_ptr())
            gv_base = int(c.v_cache.data_ptr())
            hk_base = int(p.host_k_cache.data_ptr())
            hv_base = int(p.host_v_cache.data_ptr())
            kb = p.k_block_bytes
            vb = p.v_block_bytes
            for b, s in zip(blks_i, slots_i, strict=True):
                _add(gk_base + b * kb, hk_base + s * kb, kb)
                _add(gv_base + b * vb, hv_base + s * vb, vb)
            if c.scale_mode == "per_token_head":
                ksb = p.k_scale_block_bytes
                vsb = p.v_scale_block_bytes
                if c.k_scale is not None and ksb > 0:
                    gks_base = int(c.k_scale.data_ptr())
                    hks_base = int(p.host_k_scale.data_ptr())
                    for b, s in zip(blks_i, slots_i, strict=True):
                        _add(gks_base + b * ksb, hks_base + s * ksb, ksb)
                if c.v_scale is not None and vsb > 0:
                    gvs_base = int(c.v_scale.data_ptr())
                    hvs_base = int(p.host_v_scale.data_ptr())
                    for b, s in zip(blks_i, slots_i, strict=True):
                        _add(gvs_base + b * vsb, hvs_base + s * vsb, vsb)
            else:
                if c.k_scale is not None and p.host_k_scale is not None:
                    nbytes = int(c.k_scale.numel()) * int(c.k_scale.element_size())
                    _add(int(c.k_scale.data_ptr()), int(p.host_k_scale.data_ptr()), nbytes)
                if c.v_scale is not None and p.host_v_scale is not None:
                    nbytes = int(c.v_scale.numel()) * int(c.v_scale.element_size())
                    _add(int(c.v_scale.data_ptr()), int(p.host_v_scale.data_ptr()), nbytes)

        keep_all = tuple(keep_objs)
        _async_copy_batches(dsts, srcs, sizes, eff_dma, keep_all)
        if is_offload:
            for c, p, _b, _sl in validated_layers:
                p._check_per_head_owner(c, fn, bind=True)
        done_ev = _record_stream_event(eff_dma)
        if capturing and _capture.depth > 0:
            _capture.keep(done_ev)
        if not is_offload:
            for c, _p, _b, _sl in validated_layers:
                _bump_version(c.k_cache)
                _bump_version(c.v_cache)
                if c.k_scale is not None:
                    _bump_version(c.k_scale)
                if c.v_scale is not None:
                    _bump_version(c.v_scale)
        return OffloadHandle(
            direction=direction,
            block_ids=blks,
            host_slots=all_slots_flat,
            done_event=done_ev,
            dma_stream=eff_dma,
            keep=keep_all,
            completed=False,
            captured=capturing,
        )

    # Quantized (or mixed) host_pool fallback: pre-validate ALL quantized layers upfront before
    # enqueuing Layer 0 so a later-layer failure never partially launches DMA/kernels or mutates state.
    from .. import cuda as _cuda

    capturing_pre = _is_any_stream_capturing(eff_dma) or (
        eff_comp is not None and _is_any_stream_capturing(eff_comp)
    )
    raw_dma_pre = _cuda._raw_stream_handle(eff_dma)
    raw_comp_pre = _cuda._raw_stream_handle(eff_comp) if eff_comp is not None else None
    pre_session_id: tuple[str, int] | None = None
    if capturing_pre:
        pre_session_id = _resolve_capture_session_id(raw_dma_pre)
        if pre_session_id is None and raw_comp_pre is not None:
            pre_session_id = _resolve_capture_session_id(raw_comp_pre)

    quant_pools: dict[int, HostBlockPool] = {}
    pool_chunks: dict[int, int] = {}
    for c, p, blks_i, _slots_i in validated_layers:
        if p.quantize is None:
            continue
        eff_target = str(resolve_target(p.target or c.target))
        eff_pdl = bool(pdl) and supports_pdl(eff_target)
        _get_offload_runner(
            "pack" if is_offload else "unpack",
            eff_target,
            p.head_dim,
            p.quantize,
            pdl=eff_pdl,
        )
        bf16_al = 8 if p.head_dim == 128 else 4
        q_al = 4 if p.head_dim == 128 else 2
        _check_ptr_align("cache.k_cache", c.k_cache, bf16_al, fn)
        _check_ptr_align("cache.v_cache", c.v_cache, bf16_al, fn)
        _check_ptr_align("bounce_k", p.bounce_k, q_al, fn)
        _check_ptr_align("bounce_v", p.bounce_v, q_al, fn)
        _check_ptr_align("bounce_k_scale", p.bounce_k_scale, 4, fn)
        _check_ptr_align("bounce_v_scale", p.bounce_v_scale, 4, fn)
        _check_ptr_align("bounce_block_ids_dev", p.bounce_block_ids_dev, 4, fn)
        bb = p.bounce_blocks
        for start in range(0, len(blks_i), bb):
            clen = len(blks_i[start : start + bb])
            _check_grid_bounds(clen * p.block_size, p.num_kv_heads, 1, fn)
        pid = id(p)
        quant_pools[pid] = p
        pool_chunks[pid] = pool_chunks.get(pid, 0) + (len(blks_i) + bb - 1) // bb

    for pid in sorted(quant_pools):
        p = quant_pools[pid]
        with p._bounce_lock:
            p._check_bounce_capture_safe(
                eff_dma, capturing=capturing_pre, session_id=pre_session_id, check_session=False
            )
            if capturing_pre:
                need = pool_chunks[pid]
                with p._ids_lock:
                    avail = len(p._ids_host_free)
                if avail < need:
                    raise CaptureError(
                        f"{fn}: HostBlockPool needs {need} pre-allocated pinned block-id staging buffer(s) "
                        f"across multi-layer CUDA Graph capture, but only {avail} free. Warm up outside "
                        "sleek.cuda.graph() first."
                    )

    sub_handles: list[OffloadHandle] = []
    try:
        for i, (c, p, blks_i, slots_i) in enumerate(validated_layers):
            sh = _transfer_blocks(
                c,
                p,
                blks_i,
                slots_i,
                direction=direction,
                dma_stream=eff_dma,
                compute_stream=(eff_comp if i == 0 else eff_dma),
                wait_event=(wait_event if i == 0 else None),
                allocator=None,
                pdl=pdl,
            )
            sub_handles.append(sh)
    except Exception:
        if sub_handles and not capturing_pre:
            try:
                eff_dma.synchronize()
            except Exception:
                pass
        raise
    last_h = sub_handles[-1]
    return OffloadHandle(
        direction=direction,
        block_ids=blks,
        host_slots=all_slots_flat,
        done_event=last_h.done_event,
        dma_stream=eff_dma,
        keep=tuple(sub_handles),
        completed=False,
        captured=last_h._captured,
        sub_handles=tuple(sub_handles),
    )


def offload_layer_blocks(
    caches: Sequence[Any],
    host_pool: HostBlockPool | Sequence[HostBlockPool],
    block_ids: Sequence[int],
    host_slots_per_layer: Sequence[Sequence[int]],
    *,
    dma_stream: Any,
    compute_stream: Any = None,
    wait_event: Any = None,
    pdl: bool = True,
) -> OffloadHandle:
    """Coalesce multi-layer GPU->Host block offloads into 1 ``cuMemcpyBatchAsync`` + 1 ``Event`` when unquantized."""
    return _transfer_layer_blocks(
        caches,
        host_pool,
        block_ids,
        host_slots_per_layer,
        direction="offload",
        dma_stream=dma_stream,
        compute_stream=compute_stream,
        wait_event=wait_event,
        pdl=pdl,
    )


def reload_layer_blocks(
    caches: Sequence[Any],
    host_pool: HostBlockPool | Sequence[HostBlockPool],
    block_ids: Sequence[int],
    host_slots_per_layer: Sequence[Sequence[int]],
    *,
    dma_stream: Any,
    compute_stream: Any = None,
    wait_event: Any = None,
    pdl: bool = True,
) -> OffloadHandle:
    """Coalesce multi-layer Host->GPU block reloads into 1 ``cuMemcpyBatchAsync`` + 1 ``Event`` when unquantized."""
    return _transfer_layer_blocks(
        caches,
        host_pool,
        block_ids,
        host_slots_per_layer,
        direction="reload",
        dma_stream=dma_stream,
        compute_stream=compute_stream,
        wait_event=wait_event,
        pdl=pdl,
    )


__all__ = [
    "HostBlockPool",
    "OffloadHandle",
    "list_paged_kv_offload_aot_specs",
    "offload_blocks",
    "offload_layer_blocks",
    "precompile_paged_kv_offload_kernels",
    "reload_blocks",
    "reload_layer_blocks",
]
