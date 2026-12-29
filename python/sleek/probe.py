# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``sleek.probe``: Graph-capturable, zero-sync in-graph numerics telescope.

Generalizes ``health_scan`` into a pre-allocated ring buffer recording per-tensor:
  - ``amax`` (max finite absolute value)
  - ``nan_count``, ``inf_count``, ``zero_count``, ``subnormal_count``
  - ``sat_count`` (saturation at target format max finite value: FP8 E4M3/E5M2, NVFP4)
  - ``underflow_count`` (nonzero magnitude below smallest normal of target format)
  - ``exp_hist`` (16-bin IEEE log2 exponent histogram)

Zero raw hand-written PTX and zero ``torch`` imports (Layer 5). The GPU path uses a precompiled
CuTe DSL AOT kernel (``sleek._probe_cute``) with zero host ``cutlass`` imports and full
``SLEEK_AOT_OFFLINE=1`` / ``CaptureError`` support.
"""
from __future__ import annotations

import ctypes
import dataclasses
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from . import _dtype as _dt
from ._tensor import Tensor
from .check import decode_to_f64

__all__ = [
    "EXP_HIST_BINS",
    "EXP_HIST_EDGES_LOG2",
    "FORMAT_LIMITS",
    "ProbeRing",
    "ProbeStats",
    "compute_tensor_stats_cpu",
    "load_npz",
    "probe",
    "save_npz",
    "show",
]

EXP_HIST_BINS = 16
# Log2 upper bounds for buckets 0..14 (bucket 15 is >= 2^16).
EXP_HIST_EDGES_LOG2: tuple[float, ...] = (
    -24.0, -16.0, -12.0, -8.0, -4.0, -2.0, 0.0, 1.0,
    2.0, 4.0, 6.0, 8.0, math.log2(448.0), 12.0, 16.0,
)

# (max_finite, smallest_normal) for target low-precision formats.
FORMAT_LIMITS: dict[str, tuple[float, float]] = {
    "float8_e4m3fn": (448.0, 2.0 ** -6),
    "e4m3": (448.0, 2.0 ** -6),
    "fp8_e4m3fn": (448.0, 2.0 ** -6),
    "float8_e5m2": (57344.0, 2.0 ** -14),
    "e5m2": (57344.0, 2.0 ** -14),
    "fp8_e5m2": (57344.0, 2.0 ** -14),
    "float4_e2m1fn_x2": (6.0, 1.0),
    "nvfp4": (6.0, 1.0),
    "fp4": (6.0, 1.0),
    "bfloat16": (3.38953139e38, 2.0 ** -126),
    "bf16": (3.38953139e38, 2.0 ** -126),
    "float16": (65504.0, 2.0 ** -14),
    "fp16": (65504.0, 2.0 ** -14),
    "float32": (3.402823466e38, 2.0 ** -126),
    "fp32": (3.402823466e38, 2.0 ** -126),
}


def _validate_target_format(target_format: str) -> str:
    key = str(target_format).strip().lower()
    if key not in FORMAT_LIMITS:
        raise ValueError(
            f"sleek.probe: unknown target_format {target_format!r}; "
            f"expected one of {sorted(FORMAT_LIMITS)}"
        )
    return key


@dataclasses.dataclass(frozen=True)
class ProbeStats:
    """Single-step numerics snapshot for one probed tensor."""

    step: int
    name: str
    dtype: str
    target_format: str
    numel: int
    amax: float
    nan_count: int
    inf_count: int
    zero_count: int
    subnormal_count: int
    sat_count: int
    underflow_count: int
    exp_hist: tuple[int, ...]

    @property
    def has_alert(self) -> bool:
        return bool(self.nan_count > 0 or self.inf_count > 0 or self.sat_count > 0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "name": self.name,
            "dtype": self.dtype,
            "target_format": self.target_format,
            "numel": self.numel,
            "amax": self.amax,
            "nan_count": self.nan_count,
            "inf_count": self.inf_count,
            "zero_count": self.zero_count,
            "subnormal_count": self.subnormal_count,
            "sat_count": self.sat_count,
            "underflow_count": self.underflow_count,
            "exp_hist": list(self.exp_hist),
        }


def compute_tensor_stats_cpu(
    x: Any,
    *,
    name: str = "",
    step: int = 0,
    dtype: str | _dt.dtype | None = None,
    target_format: str = "float8_e4m3fn",
) -> ProbeStats:
    """Compute exact per-tensor numerics statistics on CPU (reference path matching GPU kernel)."""
    if isinstance(x, Tensor):
        dname = _dt.by_name(dtype).name if dtype is not None else x.dtype.name
        arr = x.cpu().numpy() if x.is_cuda else x.numpy()
    else:
        arr = np.asarray(x)
        dname = _dt.by_name(dtype).name if dtype is not None else ("bool" if arr.dtype == np.bool_ else arr.dtype.name)

    vals = decode_to_f64(arr, dname).reshape(-1)
    numel = int(vals.size)
    if numel == 0:
        return ProbeStats(
            step=int(step),
            name=name,
            dtype=dname,
            target_format=target_format,
            numel=0,
            amax=0.0,
            nan_count=0,
            inf_count=0,
            zero_count=0,
            subnormal_count=0,
            sat_count=0,
            underflow_count=0,
            exp_hist=(0,) * EXP_HIST_BINS,
        )

    is_nan = np.isnan(vals)
    is_inf = np.isinf(vals)
    fin = ~(is_nan | is_inf)
    abs_fin = np.abs(vals[fin])
    is_zero = abs_fin == 0.0
    nz = abs_fin[~is_zero]

    amax = float(np.max(abs_fin)) if abs_fin.size > 0 else 0.0
    fmt_key = _validate_target_format(target_format)
    max_fin, min_norm = FORMAT_LIMITS[fmt_key]

    sat_count = int(np.sum(abs_fin >= max_fin)) if abs_fin.size > 0 else 0
    underflow_count = int(np.sum(nz < min_norm)) if nz.size > 0 else 0
    # FP32/BF16/FP16/FP8 native subnormal accounting
    sub_min = FORMAT_LIMITS.get(dname, (3.4e38, 2.0 ** -126))[1]
    subnormal_count = int(np.sum(nz < sub_min)) if nz.size > 0 else 0

    if nz.size > 0:
        log2_v = np.log2(nz)
        bins = np.searchsorted(np.asarray(EXP_HIST_EDGES_LOG2, dtype=np.float64), log2_v, side="right")
        hist = np.bincount(bins, minlength=EXP_HIST_BINS)[:EXP_HIST_BINS]
    else:
        hist = np.zeros(EXP_HIST_BINS, dtype=np.int64)

    return ProbeStats(
        step=int(step),
        name=name,
        dtype=dname,
        target_format=target_format,
        numel=numel,
        amax=amax,
        nan_count=int(np.sum(is_nan)),
        inf_count=int(np.sum(is_inf)),
        zero_count=int(np.sum(is_zero)),
        subnormal_count=subnormal_count,
        sat_count=sat_count,
        underflow_count=underflow_count,
        exp_hist=tuple(int(c) for c in hist),
    )


_PROBE_MOD = "sleek._probe_cute"
_PROBE_LAUNCHER_CACHE: dict[tuple[str, str, str], Any] = {}
_PROBE_ARG_TYPES: tuple[type, ...] = (
    ctypes.c_int64,  # x_ptr
    ctypes.c_int64,  # counts_ptr
    ctypes.c_int64,  # amax_ptr
    ctypes.c_int64,  # hist_ptr
    ctypes.c_int64,  # steps_ptr
    ctypes.c_int64,  # numels_ptr
    ctypes.c_int64,  # cursor_ptr
    ctypes.c_int32,  # slot_id
    ctypes.c_int32,  # max_tensors
    ctypes.c_int32,  # capacity
    ctypes.c_int64,  # n_elem
    ctypes.c_int32,  # advance_cursor
)


def _get_probe_launcher(dtype_name: str, target_format: str, target: str | None = None):
    """Fetch (or AOT-compile outside capture) the ``sleek._probe_cute`` ``ScalarAotLauncher``."""
    from . import _capture
    from ._aot import ScalarAotLauncher, compile_cute_factory_aot, load_aot_cobject
    from ._errors import CaptureError
    from .target import resolve_target

    if dtype_name not in ("float32", "bfloat16", "float16"):
        raise NotImplementedError(
            f"GPU ProbeRing kernel currently supports float32/bfloat16/float16, got {dtype_name!r}; "
            "use compute_tensor_stats_cpu(...) for raw FP8/FP4 tensors."
        )
    fmt_key = _validate_target_format(target_format)
    eff_target = str(resolve_target(target))
    key = (eff_target, dtype_name, fmt_key)
    cached = _PROBE_LAUNCHER_CACHE.get(key)
    if cached is not None:
        return cached
    if _capture.depth > 0:
        raise CaptureError(
            f"sleek.probe: kernel probe_{dtype_name}_{fmt_key} was not warmed before CUDA Graph capture; "
            "warm up outside sleek.cuda.graph(...) first"
        )
    art = compile_cute_factory_aot(
        _PROBE_MOD,
        "make_probe_kernel",
        factory_kwargs={"dtype_name": dtype_name, "target_format": fmt_key},
        target=eff_target,
        name=f"probe_{dtype_name}_{fmt_key}",
    )
    cobj = load_aot_cobject(art)
    launcher = ScalarAotLauncher(cobj, _PROBE_ARG_TYPES, name=art.name)
    _PROBE_LAUNCHER_CACHE[key] = launcher
    return launcher


class ProbeRing:
    """Fixed-capacity, pre-allocated ring buffer for zero-sync in-graph numerics probing.

    Pre-allocates static slabs once at construction time so repeated calls to :meth:`record`
    perform zero allocations and zero host synchronizations (CUDA Graph capturable on ``device="cuda"``).
    """

    def __init__(
        self,
        capacity: int = 64,
        *,
        names: list[str] | tuple[str, ...] = (),
        max_tensors: int | None = None,
        target_format: str = "float8_e4m3fn",
        device: str = "cpu",
    ) -> None:
        cap = int(capacity)
        if cap <= 0:
            raise ValueError(f"ProbeRing capacity must be > 0, got {capacity!r}")
        if device not in ("cpu", "cuda"):
            raise ValueError(f"ProbeRing device must be 'cpu' or 'cuda', got {device!r}")
        self.capacity = cap
        self.target_format = _validate_target_format(target_format)
        self.device = device
        self._slot_names: list[str] = list(names)
        self._name_to_slot: dict[str, int] = {n: i for i, n in enumerate(self._slot_names)}
        self.max_tensors = max(int(max_tensors or 0), len(self._slot_names), 16)
        if self.capacity * self.max_tensors * EXP_HIST_BINS > 0x7FFFFFFF:
            raise ValueError(
                f"ProbeRing ring dimensions too large: capacity={cap}, max_tensors={self.max_tensors}"
            )
        self._cursor: int = 0
        self._step_counter: int = 0

        # Static pre-allocated host arena slabs
        # counts layout: [nan, inf, zero, subnormal, sat, underflow]
        self._counts = np.zeros((cap, self.max_tensors, 6), dtype=np.uint32)
        self._amax = np.zeros((cap, self.max_tensors), dtype=np.float32)
        self._hist = np.zeros((cap, self.max_tensors, EXP_HIST_BINS), dtype=np.uint32)
        self._steps = np.full((cap,), -1, dtype=np.int64)
        self._numels = np.zeros((cap, self.max_tensors), dtype=np.uint64)
        self._present = np.zeros((cap, self.max_tensors), dtype=np.bool_)
        self._dtypes: list[str] = [""] * self.max_tensors
        self._formats: list[str] = [self.target_format] * self.max_tensors

        # Optional pre-allocated device slabs for CUDA Graph capture
        self._dev_counts: Tensor | None = None
        self._dev_amax: Tensor | None = None
        self._dev_hist: Tensor | None = None
        self._dev_steps: Tensor | None = None
        self._dev_numels: Tensor | None = None
        self._dev_cursor: Tensor | None = None
        if device == "cuda":
            import sleek

            self._dev_counts = sleek.zeros((cap, self.max_tensors, 6), dtype=sleek.int32, device="cuda")
            self._dev_amax = sleek.zeros((cap, self.max_tensors), dtype=sleek.float32, device="cuda")
            self._dev_hist = sleek.zeros((cap, self.max_tensors, EXP_HIST_BINS), dtype=sleek.int32, device="cuda")
            self._dev_steps = sleek.from_numpy(np.full((cap,), -1, dtype=np.int64)).to("cuda")
            self._dev_numels = sleek.from_numpy(np.full((cap, self.max_tensors), -1, dtype=np.int64)).to("cuda")
            self._dev_cursor = sleek.zeros((1,), dtype=sleek.int64, device="cuda")

    def register(self, name: str, *, target_format: str | None = None) -> int:
        """Register a named tensor slot prior to graph capture and return its slot index."""
        if name in self._name_to_slot:
            if target_format is not None:
                self._formats[self._name_to_slot[name]] = _validate_target_format(target_format)
            return self._name_to_slot[name]
        idx = len(self._slot_names)
        if idx >= self.max_tensors:
            raise ValueError(
                f"ProbeRing exceeded max_tensors={self.max_tensors}; construct with larger max_tensors="
            )
        self._slot_names.append(name)
        self._name_to_slot[name] = idx
        if target_format is not None:
            self._formats[idx] = _validate_target_format(target_format)
        return idx

    @property
    def slot_names(self) -> tuple[str, ...]:
        return tuple(self._slot_names)

    @property
    def total_steps_recorded(self) -> int:
        return self._step_counter

    def advance_step(self, step: int | None = None) -> int:
        """Advance the ring write cursor to the next step slot (zero allocation)."""
        row = self._cursor % self.capacity
        s_val = int(step) if step is not None else self._step_counter
        self._steps[row] = s_val
        self._present[row, :] = False
        self._counts[row, :, :] = 0
        self._amax[row, :] = 0.0
        self._hist[row, :, :] = 0
        self._numels[row, :] = 0
        self._cursor += 1
        self._step_counter = max(self._step_counter + 1, s_val + 1)
        return row

    def record(
        self,
        tensor: Any,
        name: str,
        *,
        step: int | None = None,
        dtype: str | _dt.dtype | None = None,
        target_format: str | None = None,
        advance_cursor: bool = False,
        target: str | None = None,
        stream: Any = None,
    ) -> ProbeStats | None:
        """Record ``tensor`` stats into the ring buffer without allocating new arena slabs."""
        slot = self.register(name, target_format=target_format)
        eff_fmt = _validate_target_format(target_format) if target_format is not None else self._formats[slot]
        is_cuda_tensor = hasattr(tensor, "data_ptr") and getattr(tensor, "is_cuda", False)
        if is_cuda_tensor and self.device != "cuda":
            raise ValueError(
                "ProbeRing.record: received a CUDA tensor on a CPU ProbeRing; "
                "construct ProbeRing(..., device='cuda') for zero-sync GPU probing."
            )
        if self.device == "cuda" and is_cuda_tensor:
            from .ptx._helpers import dtype_name as _dt_name

            # Zero-sync device CuTe AOT kernel launch (supports sleek.Tensor & CUDA torch.Tensor).
            self._dtypes[slot] = _dt.by_name(dtype).name if dtype is not None else _dt_name(tensor)
            self._formats[slot] = eff_fmt
            self._record_cuda_zero_sync(
                tensor, slot, eff_fmt, advance_cursor=bool(advance_cursor), target=target, stream=stream
            )
            return None

        if step is not None:
            s_val = int(step)
            matches = np.nonzero(self._steps == s_val)[0]
            if matches.size > 0:
                row = int(matches[0])
            else:
                row = self.advance_step(s_val)
        elif self._cursor == 0:
            row = self.advance_step(0)
        else:
            row = (self._cursor - 1) % self.capacity

        st = compute_tensor_stats_cpu(
            tensor, name=name, step=int(self._steps[row]), dtype=dtype, target_format=eff_fmt
        )
        self._dtypes[slot] = st.dtype
        self._formats[slot] = eff_fmt
        self._present[row, slot] = True
        self._numels[row, slot] = st.numel
        self._amax[row, slot] = st.amax
        self._counts[row, slot, 0] = st.nan_count
        self._counts[row, slot, 1] = st.inf_count
        self._counts[row, slot, 2] = st.zero_count
        self._counts[row, slot, 3] = st.subnormal_count
        self._counts[row, slot, 4] = st.sat_count
        self._counts[row, slot, 5] = st.underflow_count
        self._hist[row, slot, :] = np.asarray(st.exp_hist, dtype=np.uint32)
        return st

    def _record_cuda_zero_sync(
        self,
        tensor: Any,
        slot: int,
        target_format: str,
        *,
        advance_cursor: bool = False,
        target: str | None = None,
        stream: Any = None,
    ) -> None:
        from ._aot import resolve_stream_handle
        from ._tensor_checks import (
            _allocation_stream,
            _check_primary_cuda_device,
            _check_same_cuda_device,
            _pick_stream_ref,
            _ranges_overlap,
            _record_foreign_stream,
        )
        from .ptx._helpers import dtype_name as _dt_name, resolve_stream

        assert self._dev_counts is not None and self._dev_amax is not None
        assert self._dev_hist is not None and self._dev_steps is not None
        assert self._dev_numels is not None and self._dev_cursor is not None
        if slot < 0 or slot >= self.max_tensors:
            raise ValueError(f"ProbeRing.record: slot {slot} out of bounds [0, {self.max_tensors})")
        if hasattr(tensor, "is_contiguous") and not tensor.is_contiguous():
            raise ValueError(
                f"ProbeRing.record: GPU tensor must be contiguous, got strides {tuple(tensor.stride())}"
            )
        dev_idx = _check_same_cuda_device(
            (("tensor", tensor), ("dev_counts", self._dev_counts)), "ProbeRing.record"
        )
        _check_primary_cuda_device(dev_idx, "ProbeRing.record")
        for buf_name, buf in (
            ("dev_counts", self._dev_counts),
            ("dev_amax", self._dev_amax),
            ("dev_hist", self._dev_hist),
            ("dev_steps", self._dev_steps),
            ("dev_numels", self._dev_numels),
            ("dev_cursor", self._dev_cursor),
        ):
            if _ranges_overlap(tensor, buf):
                raise ValueError(f"ProbeRing.record: probed tensor overlaps internal ring buffer {buf_name}")
        dt_nm = _dt_name(tensor)
        n_elem = int(tensor.numel()) if callable(getattr(tensor, "numel", None)) else int(np.prod(tensor.shape))
        if n_elem < 0:
            raise ValueError(f"ProbeRing.record: invalid negative numel={n_elem}")
        launcher = _get_probe_launcher(dt_nm, target_format, target=target)
        s_ref = _pick_stream_ref((("tensor", tensor), ("dev_counts", self._dev_counts)))
        eff_stream = resolve_stream(ref=s_ref, stream=stream)
        eff_handle = resolve_stream_handle(ref=s_ref, stream=stream)
        keep = (
            tensor,
            self._dev_counts,
            self._dev_amax,
            self._dev_hist,
            self._dev_steps,
            self._dev_numels,
            self._dev_cursor,
        )
        with _allocation_stream(s_ref, eff_stream) as foreign_ext:
            launcher.launch(
                eff_handle,
                int(tensor.data_ptr()),
                int(self._dev_counts.data_ptr()),
                int(self._dev_amax.data_ptr()),
                int(self._dev_hist.data_ptr()),
                int(self._dev_steps.data_ptr()),
                int(self._dev_numels.data_ptr()),
                int(self._dev_cursor.data_ptr()),
                int(slot),
                int(self.max_tensors),
                int(self.capacity),
                n_elem,
                1 if advance_cursor else 0,
                keep_tensors=keep,
            )
            _record_foreign_stream(tensor, foreign_ext)

    def sync_from_device(self) -> None:
        """Explicitly copy device ring slabs to host arrays (NEVER called automatically during capture)."""
        if (
            self._dev_counts is None
            or self._dev_amax is None
            or self._dev_hist is None
            or self._dev_steps is None
            or self._dev_numels is None
            or self._dev_cursor is None
        ):
            return
        from . import _capture, cuda
        from ._errors import CaptureError

        if _capture.depth > 0:
            raise CaptureError(
                "ProbeRing.sync_from_device() cannot synchronize or copy DtoH during CUDA Graph capture"
            )
        cuda.synchronize()
        self._counts[:] = self._dev_counts.cpu().numpy().astype(np.uint32)
        self._amax[:] = self._dev_amax.cpu().numpy()
        self._hist[:] = self._dev_hist.cpu().numpy().astype(np.uint32)
        steps_i64 = self._dev_steps.cpu().numpy()
        numels_i64 = self._dev_numels.cpu().numpy()
        cursor_val = int(self._dev_cursor.cpu().numpy()[0])
        self._steps[:] = steps_i64
        self._present[:] = numels_i64 >= 0
        self._numels[:] = np.where(numels_i64 >= 0, numels_i64, 0).astype(np.uint64)
        self._cursor = cursor_val
        self._step_counter = max(self._step_counter, cursor_val)

    def records(self, *, tensor_name: str | None = None, only_alerts: bool = False) -> list[ProbeStats]:
        """Return ordered recorded :class:`ProbeStats` entries (oldest to newest valid ring slot)."""
        out: list[ProbeStats] = []
        valid_rows = [r for r in range(self.capacity) if self._steps[r] >= 0]
        valid_rows.sort(key=lambda r: int(self._steps[r]))
        for r in valid_rows:
            step_val = int(self._steps[r])
            for s, sname in enumerate(self._slot_names):
                if tensor_name is not None and sname != tensor_name:
                    continue
                if not self._present[r, s]:
                    continue
                st = ProbeStats(
                    step=step_val,
                    name=sname,
                    dtype=self._dtypes[s] or "unknown",
                    target_format=self._formats[s],
                    numel=int(self._numels[r, s]),
                    amax=float(self._amax[r, s]),
                    nan_count=int(self._counts[r, s, 0]),
                    inf_count=int(self._counts[r, s, 1]),
                    zero_count=int(self._counts[r, s, 2]),
                    subnormal_count=int(self._counts[r, s, 3]),
                    sat_count=int(self._counts[r, s, 4]),
                    underflow_count=int(self._counts[r, s, 5]),
                    exp_hist=tuple(int(v) for v in self._hist[r, s, :]),
                )
                if only_alerts and not st.has_alert:
                    continue
                out.append(st)
        return out

    def save_npz(self, path: str | Path) -> Path:
        return save_npz(self, path)

    @classmethod
    def load_npz(cls, path: str | Path) -> ProbeRing:
        return load_npz(path)

    def show(self, *, top: int = 20, tensor_name: str | None = None, only_alerts: bool = False) -> str:
        return show(self, top=top, tensor_name=tensor_name, only_alerts=only_alerts)


def probe(
    tensor: Any,
    name: str = "",
    *,
    ring: ProbeRing | None = None,
    step: int | None = None,
    dtype: str | _dt.dtype | None = None,
    target_format: str = "float8_e4m3fn",
) -> Any:
    """Drop-in numerics probe: records ``tensor`` into ``ring`` (if given) and returns ``tensor`` unchanged."""
    if ring is not None:
        ring.record(tensor, name or "tensor", step=step, dtype=dtype, target_format=target_format)
        return tensor
    return compute_tensor_stats_cpu(tensor, name=name or "tensor", step=int(step or 0), dtype=dtype, target_format=target_format)


def save_npz(ring: ProbeRing, path: str | Path) -> Path:
    """Atomically save a :class:`ProbeRing` snapshot to a compressed ``.npz`` file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if ring.device == "cuda":
        ring.sync_from_device()
    meta = {
        "version": 1,
        "capacity": ring.capacity,
        "max_tensors": ring.max_tensors,
        "target_format": ring.target_format,
        "cursor": ring._cursor,
        "step_counter": ring._step_counter,
        "slot_names": ring._slot_names,
        "dtypes": ring._dtypes,
        "formats": ring._formats,
    }
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out.stem}.", suffix=".tmp.npz", dir=str(out.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez_compressed(
                fh,
                meta=np.asarray(json.dumps(meta), dtype=np.str_),
                counts=ring._counts,
                amax=ring._amax,
                hist=ring._hist,
                steps=ring._steps,
                numels=ring._numels,
                present=ring._present,
            )
        os.replace(tmp_name, out)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return out


def load_npz(path: str | Path) -> ProbeRing:
    """Load a :class:`ProbeRing` snapshot saved by :func:`save_npz`."""
    p = Path(path)
    with np.load(p, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"].item()))
        ring = ProbeRing(
            capacity=int(meta["capacity"]),
            names=list(meta.get("slot_names", ())),
            max_tensors=int(meta.get("max_tensors", 16)),
            target_format=str(meta.get("target_format", "float8_e4m3fn")),
            device="cpu",
        )
        ring._cursor = int(meta.get("cursor", 0))
        ring._step_counter = int(meta.get("step_counter", 0))
        ring._dtypes = list(meta.get("dtypes", [""] * ring.max_tensors))
        ring._formats = list(meta.get("formats", [ring.target_format] * ring.max_tensors))
        ring._counts[:] = data["counts"]
        ring._amax[:] = data["amax"]
        ring._hist[:] = data["hist"]
        ring._steps[:] = data["steps"]
        ring._numels[:] = data["numels"]
        ring._present[:] = data["present"]
    return ring


def _mini_hist(hist: tuple[int, ...]) -> str:
    blocks = " .:-=+*#%@"
    mx = max(hist) if hist else 0
    if mx <= 0:
        return "." * len(hist)
    return "".join(blocks[min(len(blocks) - 1, int(round(v * (len(blocks) - 1) / mx)))] for v in hist)


def show(
    ring_or_path: ProbeRing | str | Path,
    *,
    top: int = 20,
    tensor_name: str | None = None,
    only_alerts: bool = False,
) -> str:
    """Render a terminal summary table of probed tensor statistics and exponent histograms."""
    ring = load_npz(ring_or_path) if isinstance(ring_or_path, (str, Path)) else ring_or_path
    recs = ring.records(tensor_name=tensor_name, only_alerts=only_alerts)
    if not recs:
        return f"ProbeRing(cap={ring.capacity}, slots={len(ring.slot_names)}, records=0)"
    shown = recs[-max(1, int(top)):]
    alerts = sum(1 for r in recs if r.has_alert)
    lines = [
        f"ProbeRing(cap={ring.capacity}, slots={len(ring.slot_names)}, records={len(recs)}, alerts={alerts})",
        f"  {'step':>4s}  {'tensor':<20s}  {'dtype':<10s}  {'amax':>10s}  "
        f"{'nan':>4s}  {'inf':>4s}  {'sat':>5s}  {'udf':>5s}  exp_hist",
    ]
    for r in shown:
        flag = " !" if r.has_alert else "  "
        lines.append(
            f"{flag}{r.step:4d}  {r.name[:20]:<20s}  {r.dtype[:10]:<10s}  {r.amax:10.3e}  "
            f"{r.nan_count:4d}  {r.inf_count:4d}  {r.sat_count:5d}  {r.underflow_count:5d}  "
            f"[{_mini_hist(r.exp_hist)}]"
        )
    return "\n".join(lines)
