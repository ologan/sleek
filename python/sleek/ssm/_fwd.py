# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell Mamba-2 Structured State Space Duality (SSD) Chunk-Scan & Recurrent Decode.

Implements exact Mamba-2 SSD chunked prefill and single-token recurrent decode via Unified CuTe DSL
(Layer-2 AOT) with ``0 B`` local-memory stack spills and ``sleek_ptx.fence_lint`` compliance across
``sm_120a``, ``sm_100f``, ``sm_103f``, and ``sm_107f``:

  - ``SSDWorkspace``: pre-allocated 4-buffer FP32 workspace (``dt_eff``, ``dA_cumsum``,
    ``chunk_states``, ``cb``) enabling zero-allocation, zero-host-sync ``CUDAGraph`` capture and
    replay of ``mamba2_ssd_chunk_scan``.
  - ``mamba2_ssd_chunk_scan(...)``: exact 4-stage Blackwell Tensor-Core
    (``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32``) Mamba-2 SSD chunked scan supporting
    arbitrary ``B >= 1``, arbitrary ``T >= 1`` (exact non-multiple-of-``chunk_size`` boundary
    handling), ``H % G == 0``, ``P in {32, 64, 128}``, ``N in {16, 32, 64, 128}``,
    ``chunk_size in {32, 64}``, ``dt``/``D``/``dt_bias`` in FP32 or BF16, numerically stable
    ``dt_softplus``, ``dt_limit``, optional ``D`` skip connection, optional ``z`` SiLU gate,
    optional ``initial_states``, and optional ``return_final_states``.
  - ``mamba2_ssd_step(...)``: single-kernel fused recurrent decode updating FP32
    ``state: [B, H, P, N]`` in-place and producing BF16 ``out: [B, H, P]`` with 0 dynamic
    allocations (when ``out`` is provided), 0-bit determinism, and full ``CUDAGraph`` capture.
  - ``mamba2_ssd_reference_f64(...)``: independent pure-NumPy ``float64`` unchunked sequential
    recurrence oracle verifying both ``mamba2_ssd_chunk_scan`` and ``mamba2_ssd_step``.
"""
from __future__ import annotations

import ctypes
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np

from .. import _capture, cuda
from .._aot import AotArtifact, compile_cute_factory_aot, load_aot_cobject
from .._errors import CaptureError
from .._hosted_launch import _is_foreign_cuda_tensor, _stream_handle_or_none
from .._tensor_checks import (
    _allocation_stream as _allocation_stream,
    _bump_version as _bump_version,
    _check_cuda_tensor as _check_cuda_tensor,
    _check_primary_cuda_device as _check_primary_cuda_device,
    _check_same_cuda_device as _check_same_cuda_device,
    _check_writable as _check_writable,
    _cuda_device_index as _cuda_device_index,
    _is_exact_same_buffer as _is_exact_same_buffer,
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
    supports_pdl,
)

__all__ = [
    "SSDWorkspace",
    "mamba2_ssd_chunk_scan",
    "mamba2_ssd_reference_f64",
    "mamba2_ssd_step",
]

_VALID_CHUNK_SIZES = (32, 64)
_VALID_HEADDIMS = (32, 64, 128)
_VALID_DSTATES = (16, 32, 64, 128)
_IO_DTYPES = ("bfloat16", "float16")
_FP32_OR_BF16 = ("float32", "bfloat16", "float16")
_MAX_GRID_X = (1 << 31) - 1
_MAX_SEQ_LEN = (1 << 31) - 64


def _validate_target(target: str) -> str:
    if not isinstance(target, str):
        raise TypeError(
            f"target must be a non-empty SM architecture string, got {type(target).__name__} ({target!r})"
        )
    tgt = target.strip()
    if not tgt:
        raise ValueError("target must be a non-empty SM architecture string")
    return tgt


def _require_int_dim(val: Any, name: str, fn_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{fn_name}: {name} must be an integer, got {type(val).__name__} ({val!r})")
    return int(val)


def _validate_chunk_size(chunk_size: int, fn_name: str) -> int:
    q = _require_int_dim(chunk_size, "chunk_size", fn_name)
    if q not in _VALID_CHUNK_SIZES:
        raise ValueError(f"{fn_name}: chunk_size must be in {_VALID_CHUNK_SIZES}, got {chunk_size!r}")
    return q


def _validate_headdim(headdim: int, fn_name: str) -> int:
    p = _require_int_dim(headdim, "headdim", fn_name)
    if p not in _VALID_HEADDIMS:
        raise ValueError(f"{fn_name}: headdim must be in {_VALID_HEADDIMS}, got {headdim!r}")
    return p


def _validate_dstate(dstate: int, fn_name: str) -> int:
    n = _require_int_dim(dstate, "dstate", fn_name)
    if n not in _VALID_DSTATES:
        raise ValueError(f"{fn_name}: dstate must be in {_VALID_DSTATES}, got {dstate!r}")
    return n


def _validate_grid_x(grid_x: int, stage: str, fn_name: str) -> None:
    if grid_x <= 0 or grid_x > _MAX_GRID_X:
        raise ValueError(
            f"{fn_name}: {stage} launch gridDim.x={grid_x} exceeds CUDA limit {_MAX_GRID_X}"
        )


def _validate_f32_or_bf16(dt: Any, name: str, fn_name: str) -> str:
    norm = dtype_name(dt)
    if norm not in _FP32_OR_BF16:
        raise TypeError(f"{fn_name}: {name} must be float32, bfloat16, or float16, got {norm}")
    return norm


def _validate_io_dtype(dt: Any, name: str, fn_name: str) -> str:
    norm = dtype_name(dt)
    if norm not in _IO_DTYPES:
        raise TypeError(f"{fn_name}: {name} must be bfloat16 or float16, got {norm}")
    return norm


def _dt_tag(dt_norm: str) -> str:
    if dt_norm == "float32":
        return "f"
    if dt_norm == "bfloat16":
        return "b"
    if dt_norm == "float16":
        return "h"
    return dt_norm[0]


def _io_tag(io_norm: str) -> str:
    return "_f16" if io_norm == "float16" else ""


def _validate_dt_limit(dt_limit: Any, fn_name: str) -> tuple[float, float, bool]:
    if not isinstance(dt_limit, (tuple, list)) or len(dt_limit) != 2:
        raise ValueError(f"{fn_name}: dt_limit must be a 2-tuple (lo, hi), got {dt_limit!r}")
    lo = float(dt_limit[0])
    hi = float(dt_limit[1])
    if math.isnan(lo) or math.isnan(hi) or lo > hi:
        raise ValueError(f"{fn_name}: dt_limit must satisfy lo <= hi with no NaNs, got {(lo, hi)!r}")
    if math.isinf(lo) and lo > 0.0:
        raise ValueError(f"{fn_name}: dt_limit lower bound cannot be +inf, got {(lo, hi)!r}")
    if math.isinf(hi) and hi < 0.0:
        raise ValueError(f"{fn_name}: dt_limit upper bound cannot be -inf, got {(lo, hi)!r}")
    with np.errstate(over="ignore"):
        lo_f32 = float(np.float32(lo))
        hi_f32 = float(np.float32(hi))
    if (math.isinf(lo_f32) and not math.isinf(lo)) or (math.isinf(hi_f32) and not math.isinf(hi)):
        raise ValueError(
            f"{fn_name}: finite dt_limit bounds overflow float32 range, got {(lo, hi)!r}"
        )
    if (math.isinf(lo_f32) and lo_f32 > 0.0) or (math.isinf(hi_f32) and hi_f32 < 0.0):
        raise ValueError(f"{fn_name}: dt_limit bounds out of range in float32, got {(lo, hi)!r}")
    has_limit = (lo != 0.0) or (hi != float("inf"))
    return lo, hi, has_limit


def _resolve_consistent_stream(stream_ref: Any, stream: Any) -> cuda.Stream | None:
    """Resolve a single concrete CUstream handle shared by allocations and every kernel stage."""
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    if eff_stream is None and cuda.is_available():
        has_foreign = stream_ref is not None and _is_foreign_cuda_tensor(stream_ref)
        if has_foreign or int(cuda.current_stream_handle()) != 0:
            eff_stream = cuda.current_stream() if stream is None else cuda.default_stream()
    return eff_stream


def _validate_doc_id_np(doc_id: Any, B: int, T: int, fn_name: str) -> np.ndarray | None:
    if doc_id is None:
        return None
    arr = np.asarray(doc_id)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"{fn_name}: doc_id must have an integer dtype, got {arr.dtype}")
    if arr.shape != (B, T):
        raise ValueError(f"{fn_name}: doc_id must have shape {(B, T)}, got {arr.shape}")
    return arr.astype(np.int64, copy=False)


# ---------------------------------------------------------------------------
# 1. Layer-2 CuTe DSL AOT Runtime & Zero-Alloc C-ABI Launcher
# ---------------------------------------------------------------------------

_SSD_CUTE_MOD = "sleek.ssm._ssd_cute"
_SSD_CUTE_FILE = Path(__file__).with_name("_ssd_cute.py")

_SSD_RUNNER_CACHE_LOCK = threading.Lock()
_SSD_RUNNER_CACHE: dict[tuple[Any, ...], "_SsdAotLauncher"] = {}

_PARAM_CTYPE: dict[str, type] = {
    "int64_t": ctypes.c_int64,
    "uint64_t": ctypes.c_uint64,
    "int32_t": ctypes.c_int32,
    "uint32_t": ctypes.c_uint32,
    "float": ctypes.c_float,
    "double": ctypes.c_double,
    "cudaStream_t": ctypes.c_void_p,
}


def _parse_param_kinds(params: list[str]) -> tuple[tuple[str, type], ...]:
    out: list[tuple[str, type]] = []
    for raw in params:
        tokens = raw.strip().split()
        if not tokens:
            continue
        c_ty = " ".join(tokens[:-1]) if len(tokens) > 1 else tokens[0]
        ct = _PARAM_CTYPE.get(c_ty)
        if ct is None:
            raise RuntimeError(f"Unsupported Layer-2 CuTe AOT C parameter type: {raw!r}")
        out.append((c_ty, ct))
    return tuple(out)


def _ptr_u64(val: Any) -> int:
    """Extract raw uint64 device address from a CUDA tensor, integer, ``('u64', x)`` tuple, or ``None``."""
    if val is None:
        return 0
    if isinstance(val, tuple) and len(val) == 2 and val[0] == "u64":
        return int(val[1])
    if isinstance(val, int) and not isinstance(val, bool):
        return int(val)
    return int(val.data_ptr())


def _stream_handle(eff_stream: Any) -> int:
    """Resolve an already-validated stream object into a raw ``CUstream`` integer handle."""
    if eff_stream is None:
        return int(cuda.current_stream_handle()) if cuda.is_available() else 0
    h = _stream_handle_or_none(eff_stream)
    return 0 if h is None else int(h)


class _SsdAotLauncher:
    """Zero-allocation thread-local C-ABI launcher for a Layer-2 CuTe-AOT compiled SSD kernel."""

    __slots__ = (
        "artifact",
        "name",
        "target",
        "_cobj",
        "_entry",
        "_param_specs",
        "_n_user_args",
        "_n_total_args",
        "_tls",
        "_pdl_safe",
        "_pdl_reason",
    )

    def __init__(self, artifact: AotArtifact, cobj: Any) -> None:
        self.artifact = artifact
        self.name = artifact.name
        self.target = artifact.target
        self._cobj = cobj
        self._entry = cobj.entry
        self._pdl_safe, self._pdl_reason = _capture.pdl_verdict_for_cobject(cobj, artifact)
        specs = _parse_param_kinds(list(cobj.params))
        if not specs or specs[-1][0] != "cudaStream_t":
            raise RuntimeError(f"Expected trailing cudaStream_t param in {artifact.name}, got {cobj.params!r}")
        self._param_specs = specs
        self._n_user_args = len(specs) - 1
        self._n_total_args = len(specs) + 1  # [&arg0, ..., &stream, &ret]
        self._tls = threading.local()

    def _get_tls_slot(self):
        slot = getattr(self._tls, "slot", None)
        if slot is not None:
            return slot
        holders = tuple(ct() for _, ct in self._param_specs)
        ret = ctypes.c_int32(0)
        n_total = self._n_total_args
        arr = (ctypes.c_void_p * n_total)()
        for i, h in enumerate(holders):
            arr[i] = ctypes.addressof(h)
        arr[n_total - 1] = ctypes.addressof(ret)
        addr = ctypes.addressof(arr)
        slot = (holders, ret, arr, addr)
        self._tls.slot = slot
        return slot

    def launch(
        self,
        stream_handle: int,
        *args: Any,
        keep_tensors: tuple[Any, ...] = (),
    ) -> None:
        """Invoke the compiled AOT wrapper on ``stream_handle`` with zero heap allocations."""
        if len(args) != self._n_user_args:
            raise TypeError(
                f"{self.name}: expected {self._n_user_args} arguments before stream, got {len(args)}"
            )
        if _capture.depth > 0:
            _capture.keep(self._cobj)
            for t in keep_tensors:
                if t is not None:
                    _capture.keep(t)
        holders, ret, _arr, addr = self._get_tls_slot()
        for i, val in enumerate(args):
            holders[i].value = val
        st_h = int(stream_handle) if stream_handle else 0
        holders[self._n_user_args].value = st_h
        ret.value = 0
        self._entry(addr, self._n_total_args)
        rc = int(ret.value)
        if rc:
            raise RuntimeError(f"CuTe AOT kernel {self.name} launch failed with cudaError {rc}")
        if _capture.depth > 0:
            _capture.record_kernel_launch(
                self.name,
                pdl_safe=getattr(self, "_pdl_safe", False),
                reason=getattr(self, "_pdl_reason", "no pdl_lint metadata"),
                stream_handle=st_h,
            )


def _get_ssd_runner(
    cache_key: tuple[Any, ...],
    mod_name: str,
    qualname: str,
    factory_kwargs: dict[str, Any],
    *,
    target: str,
    export_name: str,
    max_regs: int | None = None,
    mod_file: str | Path | None = None,
) -> _SsdAotLauncher:
    """Return a cached :class:`_SsdAotLauncher`, compiling via Layer-2 CuTe AOT on miss.

    Raises :class:`CaptureError` if an uncached kernel is requested during CUDA Graph capture.
    """
    runner = _SSD_RUNNER_CACHE.get(cache_key)
    if runner is not None:
        return runner
    if _capture.depth > 0:
        raise CaptureError(
            f"CuTe AOT kernel {export_name!r} ({target}) is not cached during CUDA Graph capture; "
            "warm up the kernel outside sleek.cuda.graph(...) first"
        )
    with _SSD_RUNNER_CACHE_LOCK:
        runner = _SSD_RUNNER_CACHE.get(cache_key)
        if runner is not None:
            return runner
        art = compile_cute_factory_aot(
            mod_name,
            qualname,
            factory_kwargs=factory_kwargs,
            target=target,
            name=export_name,
            max_regs=max_regs,
            allow_spill=False,
            mod_file=mod_file,
        )
        cobj = load_aot_cobject(art)
        runner = _SsdAotLauncher(art, cobj)
        _SSD_RUNNER_CACHE[cache_key] = runner
        return runner


# ---------------------------------------------------------------------------
# 2. CuTe DSL AOT Spec Helpers & Runner Lookups (0 B spills + PDL)
# ---------------------------------------------------------------------------


def _cumsum_spec(
    target: str,
    *,
    chunk_size: int = 64,
    dt_dtype: str = "float32",
    has_dt_bias: bool = False,
    dt_bias_dtype: str = "float32",
    dt_softplus: bool = False,
    has_dt_limit: bool = False,
    has_doc_id: bool = False,
    pdl: bool = True,
    fn_name: str = "ssd_aot_spec",
) -> tuple[str, str, dict[str, Any], tuple[Any, ...]]:
    tgt = _validate_target(target)
    Q = _validate_chunk_size(chunk_size, fn_name)
    dt_norm = _validate_f32_or_bf16(dt_dtype, "dt_dtype", fn_name)
    bias_norm = _validate_f32_or_bf16(dt_bias_dtype, "dt_bias_dtype", fn_name)
    hb = bool(has_dt_bias)
    eff_bias = bias_norm if hb else "float32"
    sp = bool(dt_softplus)
    lim = bool(has_dt_limit)
    doc = bool(has_doc_id)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    b_tag = f"_b{_dt_tag(eff_bias)}" if hb else ""
    sp_tag = "_sp" if sp else ""
    lim_tag = "_lim" if lim else ""
    doc_tag = "_doc" if doc else ""
    pdl_tag = "" if use_pdl else "_nopdl"
    export_name = f"sleek_ssd_chunk_cumsum_q{Q}_{dt_norm}{b_tag}{sp_tag}{lim_tag}{doc_tag}{pdl_tag}"
    fk = {
        "chunk_size": Q,
        "dt_dtype": dt_norm,
        "has_dt_bias": hb,
        "dt_bias_dtype": eff_bias,
        "dt_softplus": sp,
        "has_dt_limit": lim,
        "has_doc_id": doc,
        "pdl": use_pdl,
    }
    ckey = ("cumsum", tgt, Q, dt_norm, hb, eff_bias, sp, lim, doc, use_pdl)
    return tgt, export_name, fk, ckey


def _chunk_state_spec(
    target: str,
    *,
    chunk_size: int = 64,
    headdim: int = 64,
    dstate: int = 64,
    has_doc_id: bool = False,
    io_dtype: str = "bfloat16",
    pdl: bool = True,
    fn_name: str = "ssd_aot_spec",
) -> tuple[str, str, dict[str, Any], tuple[Any, ...]]:
    tgt = _validate_target(target)
    Q = _validate_chunk_size(chunk_size, fn_name)
    P = _validate_headdim(headdim, fn_name)
    N = _validate_dstate(dstate, fn_name)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn_name)
    doc = bool(has_doc_id)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    io_tag = _io_tag(io_norm)
    doc_tag = "_doc" if doc else ""
    pdl_tag = "" if use_pdl else "_nopdl"
    export_name = f"sleek_ssd_chunk_state_q{Q}_p{P}_n{N}{io_tag}{doc_tag}{pdl_tag}"
    fk = {
        "chunk_size": Q,
        "headdim": P,
        "dstate": N,
        "has_doc_id": doc,
        "io_dtype": io_norm,
        "pdl": use_pdl,
    }
    ckey = ("chunk_state", tgt, Q, P, N, doc, io_norm, use_pdl)
    return tgt, export_name, fk, ckey


def _state_passing_spec(
    target: str,
    *,
    has_doc_id: bool = False,
    pdl: bool = True,
) -> tuple[str, str, dict[str, Any], tuple[Any, ...]]:
    tgt = _validate_target(target)
    doc = bool(has_doc_id)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    doc_tag = "_doc" if doc else ""
    pdl_tag = "" if use_pdl else "_nopdl"
    export_name = f"sleek_ssd_state_passing_f32{doc_tag}{pdl_tag}"
    fk = {"has_doc_id": doc, "pdl": use_pdl}
    ckey = ("state_passing", tgt, doc, use_pdl)
    return tgt, export_name, fk, ckey


def _chunk_cb_spec(
    target: str,
    *,
    chunk_size: int = 64,
    dstate: int = 64,
    io_dtype: str = "bfloat16",
    pdl: bool = True,
    fn_name: str = "ssd_aot_spec",
) -> tuple[str, str, dict[str, Any], tuple[Any, ...]]:
    tgt = _validate_target(target)
    Q = _validate_chunk_size(chunk_size, fn_name)
    N = _validate_dstate(dstate, fn_name)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn_name)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    io_tag = _io_tag(io_norm)
    pdl_tag = "" if use_pdl else "_nopdl"
    export_name = f"sleek_ssd_chunk_cb_q{Q}_n{N}{io_tag}{pdl_tag}"
    fk = {"chunk_size": Q, "dstate": N, "io_dtype": io_norm, "pdl": use_pdl}
    ckey = ("chunk_cb", tgt, Q, N, io_norm, use_pdl)
    return tgt, export_name, fk, ckey


def _chunk_scan_out_spec(
    target: str,
    *,
    chunk_size: int = 64,
    headdim: int = 64,
    dstate: int = 64,
    has_D: bool = False,
    d_dtype: str = "float32",
    has_z: bool = False,
    has_doc_id: bool = False,
    io_dtype: str = "bfloat16",
    pdl: bool = True,
    fn_name: str = "ssd_aot_spec",
) -> tuple[str, str, dict[str, Any], tuple[Any, ...]]:
    tgt = _validate_target(target)
    Q = _validate_chunk_size(chunk_size, fn_name)
    P = _validate_headdim(headdim, fn_name)
    N = _validate_dstate(dstate, fn_name)
    d_norm = _validate_f32_or_bf16(d_dtype, "d_dtype", fn_name)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn_name)
    hd = bool(has_D)
    eff_d = d_norm if hd else "float32"
    hz = bool(has_z)
    doc = bool(has_doc_id)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    io_tag = _io_tag(io_norm)
    d_tag = f"_d{_dt_tag(eff_d)}" if hd else ""
    z_tag = "_z" if hz else ""
    doc_tag = "_doc" if doc else ""
    pdl_tag = "" if use_pdl else "_nopdl"
    export_name = f"sleek_ssd_chunk_scan_out_q{Q}_p{P}_n{N}{d_tag}{z_tag}{io_tag}{doc_tag}{pdl_tag}"
    fk = {
        "chunk_size": Q,
        "headdim": P,
        "dstate": N,
        "has_D": hd,
        "d_dtype": eff_d,
        "has_z": hz,
        "has_doc_id": doc,
        "io_dtype": io_norm,
        "pdl": use_pdl,
    }
    ckey = ("chunk_scan_out", tgt, Q, P, N, hd, eff_d, hz, doc, io_norm, use_pdl)
    return tgt, export_name, fk, ckey


def _step_spec(
    target: str,
    *,
    headdim: int = 64,
    dstate: int = 64,
    dt_dtype: str = "float32",
    has_dt_bias: bool = False,
    dt_bias_dtype: str = "float32",
    dt_softplus: bool = False,
    has_dt_limit: bool = False,
    has_D: bool = False,
    d_dtype: str = "float32",
    has_z: bool = False,
    io_dtype: str = "bfloat16",
    pdl: bool = True,
    fn_name: str = "ssd_aot_spec",
) -> tuple[str, str, dict[str, Any], tuple[Any, ...]]:
    tgt = _validate_target(target)
    P = _validate_headdim(headdim, fn_name)
    N = _validate_dstate(dstate, fn_name)
    dt_norm = _validate_f32_or_bf16(dt_dtype, "dt_dtype", fn_name)
    bias_norm = _validate_f32_or_bf16(dt_bias_dtype, "dt_bias_dtype", fn_name)
    d_norm = _validate_f32_or_bf16(d_dtype, "d_dtype", fn_name)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn_name)
    hb = bool(has_dt_bias)
    eff_bias = bias_norm if hb else "float32"
    sp = bool(dt_softplus)
    lim = bool(has_dt_limit)
    hd = bool(has_D)
    eff_d = d_norm if hd else "float32"
    hz = bool(has_z)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    io_tag = _io_tag(io_norm)
    b_tag = f"_b{_dt_tag(eff_bias)}" if hb else ""
    sp_tag = "_sp" if sp else ""
    lim_tag = "_lim" if lim else ""
    d_tag = f"_d{_dt_tag(eff_d)}" if hd else ""
    z_tag = "_z" if hz else ""
    pdl_tag = "" if use_pdl else "_nopdl"
    export_name = f"sleek_ssd_step_p{P}_n{N}_{dt_norm}{b_tag}{sp_tag}{lim_tag}{d_tag}{z_tag}{io_tag}{pdl_tag}"
    fk = {
        "headdim": P,
        "dstate": N,
        "dt_dtype": dt_norm,
        "has_dt_bias": hb,
        "dt_bias_dtype": eff_bias,
        "dt_softplus": sp,
        "has_dt_limit": lim,
        "has_D": hd,
        "d_dtype": eff_d,
        "has_z": hz,
        "io_dtype": io_norm,
        "pdl": use_pdl,
    }
    ckey = ("step", tgt, P, N, dt_norm, hb, eff_bias, sp, lim, hd, eff_d, hz, io_norm, use_pdl)
    return tgt, export_name, fk, ckey


def _get_cumsum_runner(
    target: str,
    chunk_size: int,
    dt_dtype: str,
    has_dt_bias: bool,
    dt_bias_dtype: str,
    dt_softplus: bool,
    has_dt_limit: bool,
    has_doc_id: bool = False,
) -> _SsdAotLauncher:
    tgt, export_name, fk, ckey = _cumsum_spec(
        target,
        chunk_size=chunk_size,
        dt_dtype=dt_dtype,
        has_dt_bias=has_dt_bias,
        dt_bias_dtype=dt_bias_dtype,
        dt_softplus=dt_softplus,
        has_dt_limit=has_dt_limit,
        has_doc_id=has_doc_id,
        fn_name="_get_cumsum_runner",
    )
    return _get_ssd_runner(
        ckey,
        _SSD_CUTE_MOD,
        "make_ssd_chunk_cumsum_kernel",
        fk,
        target=tgt,
        export_name=export_name,
        mod_file=_SSD_CUTE_FILE,
    )


def _get_chunk_state_runner(
    target: str,
    chunk_size: int,
    headdim: int,
    dstate: int,
    has_doc_id: bool = False,
    io_dtype: str = "bfloat16",
) -> _SsdAotLauncher:
    tgt, export_name, fk, ckey = _chunk_state_spec(
        target,
        chunk_size=chunk_size,
        headdim=headdim,
        dstate=dstate,
        has_doc_id=has_doc_id,
        io_dtype=io_dtype,
        fn_name="_get_chunk_state_runner",
    )
    return _get_ssd_runner(
        ckey,
        _SSD_CUTE_MOD,
        "make_ssd_chunk_state_kernel",
        fk,
        target=tgt,
        export_name=export_name,
        mod_file=_SSD_CUTE_FILE,
    )


def _get_state_passing_runner(target: str, has_doc_id: bool = False) -> _SsdAotLauncher:
    tgt, export_name, fk, ckey = _state_passing_spec(target, has_doc_id=has_doc_id)
    return _get_ssd_runner(
        ckey,
        _SSD_CUTE_MOD,
        "make_ssd_state_passing_kernel",
        fk,
        target=tgt,
        export_name=export_name,
        mod_file=_SSD_CUTE_FILE,
    )


def _get_chunk_cb_runner(
    target: str, chunk_size: int, dstate: int, io_dtype: str = "bfloat16"
) -> _SsdAotLauncher:
    tgt, export_name, fk, ckey = _chunk_cb_spec(
        target, chunk_size=chunk_size, dstate=dstate, io_dtype=io_dtype, fn_name="_get_chunk_cb_runner"
    )
    return _get_ssd_runner(
        ckey,
        _SSD_CUTE_MOD,
        "make_ssd_chunk_cb_kernel",
        fk,
        target=tgt,
        export_name=export_name,
        mod_file=_SSD_CUTE_FILE,
    )


def _get_chunk_scan_out_runner(
    target: str,
    chunk_size: int,
    headdim: int,
    dstate: int,
    has_D: bool,
    d_dtype: str,
    has_z: bool,
    has_doc_id: bool = False,
    io_dtype: str = "bfloat16",
) -> _SsdAotLauncher:
    tgt, export_name, fk, ckey = _chunk_scan_out_spec(
        target,
        chunk_size=chunk_size,
        headdim=headdim,
        dstate=dstate,
        has_D=has_D,
        d_dtype=d_dtype,
        has_z=has_z,
        has_doc_id=has_doc_id,
        io_dtype=io_dtype,
        fn_name="_get_chunk_scan_out_runner",
    )
    return _get_ssd_runner(
        ckey,
        _SSD_CUTE_MOD,
        "make_ssd_chunk_scan_output_kernel",
        fk,
        target=tgt,
        export_name=export_name,
        mod_file=_SSD_CUTE_FILE,
    )


def _get_step_runner(
    target: str,
    headdim: int,
    dstate: int,
    dt_dtype: str,
    has_dt_bias: bool,
    dt_bias_dtype: str,
    dt_softplus: bool,
    has_dt_limit: bool,
    has_D: bool,
    d_dtype: str,
    has_z: bool,
    io_dtype: str = "bfloat16",
) -> _SsdAotLauncher:
    tgt, export_name, fk, ckey = _step_spec(
        target,
        headdim=headdim,
        dstate=dstate,
        dt_dtype=dt_dtype,
        has_dt_bias=has_dt_bias,
        dt_bias_dtype=dt_bias_dtype,
        dt_softplus=dt_softplus,
        has_dt_limit=has_dt_limit,
        has_D=has_D,
        d_dtype=d_dtype,
        has_z=has_z,
        io_dtype=io_dtype,
        fn_name="_get_step_runner",
    )
    return _get_ssd_runner(
        ckey,
        _SSD_CUTE_MOD,
        "make_ssd_step_kernel",
        fk,
        target=tgt,
        export_name=export_name,
        mod_file=_SSD_CUTE_FILE,
    )


# ---------------------------------------------------------------------------
# 3. Pre-allocated CUDAGraph-Safe SSDWorkspace
# ---------------------------------------------------------------------------


def _validate_ssd_dims(
    batch_size: int,
    seq_len: int,
    nheads: int,
    ngroups: int,
    headdim: int,
    dstate: int,
    chunk_size: int,
    fn_name: str,
) -> tuple[int, int, int, int, int, int, int, int]:
    B = _require_int_dim(batch_size, "batch_size", fn_name)
    T = _require_int_dim(seq_len, "seq_len", fn_name)
    H = _require_int_dim(nheads, "nheads", fn_name)
    G = _require_int_dim(ngroups, "ngroups", fn_name)
    P = _validate_headdim(headdim, fn_name)
    N = _validate_dstate(dstate, fn_name)
    Q = _validate_chunk_size(chunk_size, fn_name)
    if B <= 0 or T <= 0 or H <= 0 or G <= 0:
        raise ValueError(f"{fn_name}: B, T, H, G must all be >= 1, got B={B}, T={T}, H={H}, G={G}")
    if T > _MAX_SEQ_LEN:
        raise ValueError(f"{fn_name}: seq_len ({T}) exceeds maximum supported length {_MAX_SEQ_LEN}")
    if (H % G) != 0:
        raise ValueError(f"{fn_name}: nheads ({H}) must be divisible by ngroups ({G})")
    nchunks = (T + Q - 1) // Q
    return B, T, H, G, P, N, Q, nchunks


class SSDWorkspace:
    """Pre-allocated FP32 intermediate workspace for zero-allocation ``mamba2_ssd_chunk_scan``.

    Holds the 4 intermediate FP32 buffers (``dt_eff``, ``dA_cumsum``, ``chunk_states``, ``cb``)
    so ``mamba2_ssd_chunk_scan(..., out=..., workspace=ws)`` performs 0 dynamic allocations and
    0 host syncs during ``sleek.cuda.CUDAGraph`` or ``torch.cuda.CUDAGraph`` capture and replay.
    """

    def __init__(
        self,
        *,
        batch_size: int,
        seq_len: int,
        nheads: int,
        ngroups: int,
        headdim: int,
        dstate: int,
        chunk_size: int,
        dt_eff: Any,
        dA_cumsum: Any,
        chunk_states: Any,
        cb: Any,
    ) -> None:
        B, T, H, G, P, N, Q, nchunks = _validate_ssd_dims(
            batch_size, seq_len, nheads, ngroups, headdim, dstate, chunk_size, "SSDWorkspace"
        )
        self.batch_size = B
        self.seq_len = T
        self.nheads = H
        self.ngroups = G
        self.headdim = P
        self.dstate = N
        self.chunk_size = Q
        self.nchunks = nchunks
        self.dt_eff = dt_eff
        self.dA_cumsum = dA_cumsum
        self.chunk_states = chunk_states
        self.cb = cb
        self.validate(B, T, H, G, P, N, chunk_size=Q)

    @classmethod
    def allocate(
        cls,
        batch_size: int,
        seq_len: int,
        nheads: int,
        ngroups: int,
        headdim: int,
        dstate: int,
        *,
        chunk_size: int = 64,
        ref: Any = None,
    ) -> "SSDWorkspace":
        """Allocate a fresh ``SSDWorkspace`` matching ``ref``'s framework (or ``sleek.Tensor`` if ``ref=None``)."""
        if _capture.depth:
            raise CaptureError(
                "SSDWorkspace.allocate: cannot allocate workspace buffers during CUDA Graph capture; "
                "pre-allocate SSDWorkspace outside sleek.cuda.graph(...)"
            )
        B, T, H, G, P, N, Q, nchunks = _validate_ssd_dims(
            batch_size, seq_len, nheads, ngroups, headdim, dstate, chunk_size, "SSDWorkspace.allocate"
        )
        if ref is None:
            from .._dtype import float32 as _f32
            from .._tensor import empty as _empty

            def _alloc(shape: tuple[int, ...]) -> Any:
                return _empty(shape, dtype=_f32, device="cuda")
        else:
            if not getattr(ref, "is_cuda", False):
                raise TypeError("SSDWorkspace.allocate: ref tensor must live on CUDA")
            ref_dev = _check_same_cuda_device([("ref", ref)], "SSDWorkspace.allocate")
            _check_primary_cuda_device(ref_dev, "SSDWorkspace.allocate")

            def _alloc(shape: tuple[int, ...]) -> Any:
                return alloc_like(ref, shape, dtype="float32")

        return cls(
            batch_size=B,
            seq_len=T,
            nheads=H,
            ngroups=G,
            headdim=P,
            dstate=N,
            chunk_size=Q,
            dt_eff=_alloc((B, nchunks, H, Q)),
            dA_cumsum=_alloc((B, nchunks, H, Q)),
            chunk_states=_alloc((B, nchunks, H, P, N)),
            cb=_alloc((B, nchunks, G, Q, Q)),
        )

    def validate(
        self,
        batch_size: int,
        seq_len: int,
        nheads: int,
        ngroups: int,
        headdim: int,
        dstate: int,
        *,
        chunk_size: int = 64,
    ) -> None:
        """Validate workspace buffer shapes, dtypes, CUDA residency, device match, writability, aliasing, and alignment."""
        B, _T, H, G, P, N, Q, nchunks = _validate_ssd_dims(
            batch_size, seq_len, nheads, ngroups, headdim, dstate, chunk_size, "SSDWorkspace.validate"
        )
        expected = (
            ("dt_eff", self.dt_eff, (B, nchunks, H, Q)),
            ("dA_cumsum", self.dA_cumsum, (B, nchunks, H, Q)),
            ("chunk_states", self.chunk_states, (B, nchunks, H, P, N)),
            ("cb", self.cb, (B, nchunks, G, Q, Q)),
        )
        for name, buf, want_shape in expected:
            _check_cuda_tensor(f"workspace.{name}", buf, ("float32",), "SSDWorkspace.validate")
            _check_writable(f"workspace.{name}", buf, "SSDWorkspace.validate")
            got_shape = tuple(int(x) for x in buf.shape)
            if got_shape != want_shape:
                raise ValueError(
                    f"SSDWorkspace.validate: workspace.{name} shape {got_shape} != expected {want_shape}"
                )
        ws_items = tuple((f"workspace.{name}", buf) for name, buf, _ in expected)
        ws_dev = _check_same_cuda_device(ws_items, "SSDWorkspace.validate")
        _check_primary_cuda_device(ws_dev, "SSDWorkspace.validate")
        for i in range(len(ws_items)):
            n1, b1 = ws_items[i]
            for j in range(i + 1, len(ws_items)):
                n2, b2 = ws_items[j]
                if _ranges_overlap(b1, b2):
                    raise ValueError(
                        f"SSDWorkspace.validate: {n1} and {n2} must not alias or overlap in memory"
                    )
        if (int(self.dt_eff.data_ptr()) % 4) != 0:
            raise ValueError("SSDWorkspace.validate: workspace.dt_eff pointer must be 4-byte aligned")
        if (int(self.dA_cumsum.data_ptr()) % 4) != 0:
            raise ValueError("SSDWorkspace.validate: workspace.dA_cumsum pointer must be 4-byte aligned")
        if (int(self.chunk_states.data_ptr()) % 16) != 0:
            raise ValueError("SSDWorkspace.validate: workspace.chunk_states pointer must be 16-byte aligned")
        if (int(self.cb.data_ptr()) % 8) != 0:
            raise ValueError("SSDWorkspace.validate: workspace.cb pointer must be 8-byte aligned")

    @property
    def nbytes(self) -> int:
        total = 0
        for buf in (self.dt_eff, self.dA_cumsum, self.chunk_states, self.cb):
            total += int(buf.numel()) * int(buf.element_size())
        return total

    def explain(self) -> str:
        mib = self.nbytes / float(1 << 20)
        return (
            f"SSDWorkspace(B={self.batch_size}, T={self.seq_len}, nchunks={self.nchunks}, "
            f"H={self.nheads}, G={self.ngroups}, P={self.headdim}, N={self.dstate}, "
            f"Q={self.chunk_size}, vram={mib:.2f} MiB)"
        )

    def __repr__(self) -> str:
        return self.explain()


# ---------------------------------------------------------------------------
# 4. Public Runtime Entry Points (Chunk-Scan Prefill & Recurrent Decode Step)
# ---------------------------------------------------------------------------


def mamba2_ssd_chunk_scan(
    x: Any,
    dt: Any,
    A: Any,
    B_ssm: Any,
    C_ssm: Any,
    *,
    chunk_size: int = 64,
    D: Any = None,
    z: Any = None,
    dt_bias: Any = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    initial_states: Any = None,
    doc_id: Any = None,
    return_final_states: bool = False,
    out: Any = None,
    final_states_out: Any = None,
    workspace: SSDWorkspace | None = None,
    target: str | None = None,
    stream: Any = None,
):
    """Run exact 4-stage Blackwell Tensor-Core Mamba-2 SSD chunked scan.

    Arguments:
      - ``x``: ``[B, T, H, P]`` (``bfloat16``) input sequence.
      - ``dt``: ``[B, T, H]`` (``float32`` or ``bfloat16``) discretization step sizes.
      - ``A``: ``[H]`` (``float32``) diagonal state transition parameters (typically negative).
      - ``B_ssm``: ``[B, T, G, N]`` (``bfloat16``) input projections (``H % G == 0``).
      - ``C_ssm``: ``[B, T, G, N]`` (``bfloat16``) output projections.
      - ``chunk_size``: SSD chunk length (``32`` or ``64``).
      - ``D``: optional ``[H]`` (``float32`` or ``bfloat16``) residual skip connection.
      - ``z``: optional ``[B, T, H, P]`` (``bfloat16``) SiLU output gate.
      - ``dt_bias``: optional ``[H]`` (``float32`` or ``bfloat16``) bias added before softplus/clamp.
      - ``dt_softplus``: apply numerically stable ``softplus`` to ``dt`` (after ``dt_bias``).
      - ``dt_limit``: ``(lo, hi)`` clamping bounds applied when ``dt_limit != (0.0, inf)``.
      - ``initial_states``: optional ``[B, H, P, N]`` (``float32``) entering recurrent state.
      - ``doc_id``: optional ``[B, T]`` (``int32``) packed document IDs; resets recurrent state
        to exact ``0.0`` at document boundaries and masks ``doc_id < 0`` padding positions to ``0.0``.
      - ``return_final_states``: when ``True``, returns ``(out, final_states)``.
      - ``out`` / ``final_states_out`` / ``workspace``: optional pre-allocated buffers for
        0-allocation ``CUDAGraph`` capture and replay.
    """
    fn = "mamba2_ssd_chunk_scan"
    if len(x.shape) != 4:
        raise ValueError(f"{fn}: x must be 4-D [B, T, H, P], got {tuple(x.shape)}")
    B, T, H, P = (int(v) for v in x.shape)
    if len(dt.shape) != 3 or tuple(int(v) for v in dt.shape) != (B, T, H):
        raise ValueError(f"{fn}: dt must have shape {(B, T, H)}, got {tuple(dt.shape)}")
    if len(A.shape) != 1 or int(A.shape[0]) != H:
        raise ValueError(f"{fn}: A must have shape ({H},), got {tuple(A.shape)}")
    if len(B_ssm.shape) != 4 or len(C_ssm.shape) != 4:
        raise ValueError(
            f"{fn}: B_ssm and C_ssm must be 4-D [B, T, G, N], got B={tuple(B_ssm.shape)}, C={tuple(C_ssm.shape)}"
        )
    Bb, Tb, G, N = (int(v) for v in B_ssm.shape)
    if (Bb, Tb) != (B, T) or tuple(int(v) for v in C_ssm.shape) != (B, T, G, N):
        raise ValueError(
            f"{fn}: B_ssm/C_ssm shape mismatch with x={(B, T, H, P)}: "
            f"B={tuple(B_ssm.shape)}, C={tuple(C_ssm.shape)}"
        )
    B, T, H, G, P, N, Q, nchunks = _validate_ssd_dims(B, T, H, G, P, N, chunk_size, fn)
    group_size = H // G

    p_tiles_cs = P // min(P, 64)
    n_tiles_cs = N // min(N, 64)
    pn = P * N
    if (pn % 512) != 0:
        raise ValueError(f"{fn}: P * N ({pn}) must be divisible by 512")
    pn_blocks = pn // 512
    cb_tiles = 1 if Q == 32 else 3
    m_tiles_out = Q // 32
    p_tiles_out = P // min(P, 64)

    grid_cumsum = B * nchunks * H
    grid_cstate = B * nchunks * H * p_tiles_cs * n_tiles_cs
    grid_spass = B * H * pn_blocks
    grid_cb = B * nchunks * G * cb_tiles
    grid_out = B * nchunks * H * m_tiles_out * p_tiles_out
    _validate_grid_x(grid_cumsum, "cumsum", fn)
    _validate_grid_x(grid_cstate, "chunk_state", fn)
    _validate_grid_x(grid_spass, "state_passing", fn)
    _validate_grid_x(grid_cb, "chunk_cb", fn)
    _validate_grid_x(grid_out, "chunk_scan_out", fn)

    io_dt = _check_cuda_tensor("x", x, _IO_DTYPES, fn)
    dt_dt = _check_cuda_tensor("dt", dt, _FP32_OR_BF16, fn)
    _check_cuda_tensor("A", A, ("float32",), fn)
    _check_cuda_tensor("B_ssm", B_ssm, (io_dt,), fn)
    _check_cuda_tensor("C_ssm", C_ssm, (io_dt,), fn)
    if (int(B_ssm.data_ptr()) % 4) != 0 or (int(C_ssm.data_ptr()) % 4) != 0:
        raise ValueError(f"{fn}: B_ssm and C_ssm pointers must be 4-byte aligned")

    dt_lo, dt_hi, has_dt_limit = _validate_dt_limit(dt_limit, fn)

    read_inputs: list[tuple[str, Any]] = [
        ("x", x),
        ("dt", dt),
        ("A", A),
        ("B_ssm", B_ssm),
        ("C_ssm", C_ssm),
    ]

    has_dt_bias = dt_bias is not None
    dt_bias_dt = "float32"
    if has_dt_bias:
        if len(dt_bias.shape) != 1 or int(dt_bias.shape[0]) != H:
            raise ValueError(f"{fn}: dt_bias must have shape ({H},), got {tuple(dt_bias.shape)}")
        dt_bias_dt = _check_cuda_tensor("dt_bias", dt_bias, _FP32_OR_BF16, fn)
        read_inputs.append(("dt_bias", dt_bias))

    has_D = D is not None
    d_dt = "float32"
    if has_D:
        if len(D.shape) != 1 or int(D.shape[0]) != H:
            raise ValueError(f"{fn}: D must have shape ({H},), got {tuple(D.shape)}")
        d_dt = _check_cuda_tensor("D", D, _FP32_OR_BF16, fn)
        read_inputs.append(("D", D))

    has_z = z is not None
    if has_z:
        if tuple(int(v) for v in z.shape) != (B, T, H, P):
            raise ValueError(f"{fn}: z must have shape {(B, T, H, P)}, got {tuple(z.shape)}")
        _check_cuda_tensor("z", z, (io_dt,), fn)
        if (int(z.data_ptr()) % 4) != 0:
            raise ValueError(f"{fn}: z pointer must be 4-byte aligned")
        read_inputs.append(("z", z))

    if initial_states is not None:
        if tuple(int(v) for v in initial_states.shape) != (B, H, P, N):
            raise ValueError(
                f"{fn}: initial_states must have shape {(B, H, P, N)}, got {tuple(initial_states.shape)}"
            )
        _check_cuda_tensor("initial_states", initial_states, ("float32",), fn)
        read_inputs.append(("initial_states", initial_states))

    has_doc_id = doc_id is not None
    if has_doc_id:
        if len(doc_id.shape) != 2 or tuple(int(v) for v in doc_id.shape) != (B, T):
            raise ValueError(f"{fn}: doc_id must have shape {(B, T)}, got {tuple(doc_id.shape)}")
        _check_cuda_tensor("doc_id", doc_id, ("int32",), fn)
        read_inputs.append(("doc_id", doc_id))

    # Validate caller-supplied outputs and workspace before any allocation or launch
    if out is not None:
        if tuple(int(v) for v in out.shape) != (B, T, H, P):
            raise ValueError(f"{fn}: out shape {tuple(out.shape)} != expected {(B, T, H, P)}")
        _check_cuda_tensor("out", out, (io_dt,), fn)
        _check_writable("out", out, fn)
        if (int(out.data_ptr()) % 4) != 0:
            raise ValueError(f"{fn}: out pointer must be 4-byte aligned")

    if final_states_out is not None:
        if tuple(int(v) for v in final_states_out.shape) != (B, H, P, N):
            raise ValueError(
                f"{fn}: final_states_out shape {tuple(final_states_out.shape)} != expected {(B, H, P, N)}"
            )
        _check_cuda_tensor("final_states_out", final_states_out, ("float32",), fn)
        _check_writable("final_states_out", final_states_out, fn)

    if workspace is not None:
        if not isinstance(workspace, SSDWorkspace):
            raise TypeError(f"{fn}: workspace must be an SSDWorkspace, got {type(workspace).__name__}")
        workspace.validate(B, T, H, G, P, N, chunk_size=Q)

    provided_written: list[tuple[str, Any]] = []
    if out is not None:
        provided_written.append(("out", out))
    if final_states_out is not None:
        provided_written.append(("final_states_out", final_states_out))
    if workspace is not None:
        provided_written.extend(
            [
                ("workspace.dt_eff", workspace.dt_eff),
                ("workspace.dA_cumsum", workspace.dA_cumsum),
                ("workspace.chunk_states", workspace.chunk_states),
                ("workspace.cb", workspace.cb),
            ]
        )

    dev_idx = _check_same_cuda_device([*read_inputs, *provided_written], fn)
    _check_primary_cuda_device(dev_idx, fn)

    for i in range(len(provided_written)):
        wn1, wb1 = provided_written[i]
        for j in range(i + 1, len(provided_written)):
            wn2, wb2 = provided_written[j]
            if _ranges_overlap(wb1, wb2):
                raise ValueError(f"{fn}: {wn1} and {wn2} must not alias or overlap in memory")
        for rn, rb in read_inputs:
            if _ranges_overlap(wb1, rb):
                if wn1 == "final_states_out" and rn == "initial_states" and _is_exact_same_buffer(wb1, rb):
                    continue
                raise ValueError(f"{fn}: {wn1} must not alias or overlap {rn} in memory")

    alloc_ref = _pick_stream_ref(read_inputs)
    stream_ref = _pick_stream_ref([*read_inputs, *provided_written])
    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(stream_ref, stream)

    need_out = out is None
    need_fin = final_states_out is None and return_final_states
    need_ws = workspace is None
    if need_out or need_fin or need_ws:
        if _capture.depth:
            if need_out:
                raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
            if need_fin:
                raise CaptureError(
                    f"{fn}: 'final_states_out' must be pre-allocated during CUDA Graph capture "
                    "when return_final_states=True"
                )
            raise CaptureError(f"{fn}: 'workspace' must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(alloc_ref, eff_stream) as foreign_ext:
            if need_out:
                out = alloc_like(alloc_ref, (B, T, H, P), dtype=io_dt)
                _record_foreign_stream(out, foreign_ext)
            if need_fin:
                final_states_out = alloc_like(alloc_ref, (B, H, P, N), dtype="float32")
                _record_foreign_stream(final_states_out, foreign_ext)
            if need_ws:
                workspace = SSDWorkspace.allocate(B, T, H, G, P, N, chunk_size=Q, ref=alloc_ref)
                for ws_b in (workspace.dt_eff, workspace.dA_cumsum, workspace.chunk_states, workspace.cb):
                    _record_foreign_stream(ws_b, foreign_ext)

    _launch_fwd_intermediates(
        x=x,
        dt=dt,
        A=A,
        B_ssm=B_ssm,
        C_ssm=C_ssm,
        workspace=workspace,
        B=B,
        T=T,
        H=H,
        G=G,
        P=P,
        N=N,
        Q=Q,
        nchunks=nchunks,
        dt_dt=dt_dt,
        dt_bias=dt_bias,
        dt_bias_dt=dt_bias_dt,
        dt_softplus=bool(dt_softplus),
        dt_lo=dt_lo,
        dt_hi=dt_hi,
        has_dt_limit=has_dt_limit,
        initial_states=initial_states,
        doc_id=doc_id,
        final_states_out=final_states_out,
        eff_target=eff_target,
        eff_stream=eff_stream,
        io_dtype=io_dt,
    )

    # Stage 4b: Fused inter + intra + D + SiLU(z) -> out (Tensor Core m16n8k16)
    r_out = _get_chunk_scan_out_runner(eff_target, Q, P, N, has_D, d_dt, has_z, has_doc_id, io_dtype=io_dt)
    stream_h = _stream_handle(eff_stream)
    r_out.launch(
        stream_h,
        _ptr_u64(x),
        _ptr_u64(C_ssm),
        _ptr_u64(workspace.dt_eff),
        _ptr_u64(workspace.dA_cumsum),
        _ptr_u64(workspace.chunk_states),
        _ptr_u64(workspace.cb),
        _ptr_u64(D) if has_D else 0,
        _ptr_u64(z) if has_z else 0,
        _ptr_u64(out),
        _ptr_u64(doc_id) if has_doc_id else 0,
        int(T),
        int(H),
        int(G),
        int(group_size),
        int(nchunks),
        int(grid_out),
        keep_tensors=(
            x,
            C_ssm,
            workspace.dt_eff,
            workspace.dA_cumsum,
            workspace.chunk_states,
            workspace.cb,
            D if has_D else None,
            z if has_z else None,
            out,
            doc_id if has_doc_id else None,
        ),
    )

    _bump_version(out)
    if final_states_out is not None:
        _bump_version(final_states_out)

    return (out, final_states_out) if return_final_states else out


def _launch_fwd_intermediates(
    *,
    x: Any,
    dt: Any,
    A: Any,
    B_ssm: Any,
    C_ssm: Any,
    workspace: SSDWorkspace,
    B: int,
    T: int,
    H: int,
    G: int,
    P: int,
    N: int,
    Q: int,
    nchunks: int,
    dt_dt: str,
    dt_bias: Any,
    dt_bias_dt: str,
    dt_softplus: bool,
    dt_lo: float,
    dt_hi: float,
    has_dt_limit: bool,
    initial_states: Any,
    doc_id: Any = None,
    final_states_out: Any,
    eff_target: str,
    eff_stream: Any,
    io_dtype: str = "bfloat16",
) -> None:
    """Launch forward Stages 1, 2, 3, 4a populating ``workspace`` (shared by forward and backward)."""
    group_size = H // G
    p_tiles_cs = P // min(P, 64)
    n_tiles_cs = N // min(N, 64)
    pn = P * N
    pn_blocks = pn // 512
    cb_tiles = 1 if Q == 32 else 3

    grid_cumsum = B * nchunks * H
    grid_cstate = B * nchunks * H * p_tiles_cs * n_tiles_cs
    grid_spass = B * H * pn_blocks
    grid_cb = B * nchunks * G * cb_tiles

    has_dt_bias = dt_bias is not None
    has_doc_id = doc_id is not None
    r_cumsum = _get_cumsum_runner(
        eff_target, Q, dt_dt, has_dt_bias, dt_bias_dt, dt_softplus, has_dt_limit, has_doc_id
    )
    r_cstate = _get_chunk_state_runner(eff_target, Q, P, N, has_doc_id, io_dtype=io_dtype)
    r_spass = _get_state_passing_runner(eff_target, has_doc_id)
    r_cb = _get_chunk_cb_runner(eff_target, Q, N, io_dtype=io_dtype)

    stream_h = _stream_handle(eff_stream)
    dt_bias_u64 = _ptr_u64(dt_bias) if has_dt_bias else 0
    init_u64 = _ptr_u64(initial_states) if initial_states is not None else 0
    final_u64 = _ptr_u64(final_states_out) if final_states_out is not None else 0
    doc_u64 = _ptr_u64(doc_id) if has_doc_id else 0

    # Stage 1: Chunk cumsum -> workspace.dt_eff, workspace.dA_cumsum
    r_cumsum.launch(
        stream_h,
        _ptr_u64(dt),
        _ptr_u64(A),
        dt_bias_u64,
        _ptr_u64(workspace.dt_eff),
        _ptr_u64(workspace.dA_cumsum),
        doc_u64,
        int(T),
        int(H),
        int(nchunks),
        float(dt_lo),
        float(dt_hi),
        int(grid_cumsum),
        keep_tensors=(
            dt,
            A,
            dt_bias if has_dt_bias else None,
            workspace.dt_eff,
            workspace.dA_cumsum,
            doc_id if has_doc_id else None,
        ),
    )

    # Stage 2: Local chunk states -> workspace.chunk_states (Tensor Core m16n8k16)
    r_cstate.launch(
        stream_h,
        _ptr_u64(x),
        _ptr_u64(B_ssm),
        _ptr_u64(workspace.dt_eff),
        _ptr_u64(workspace.dA_cumsum),
        _ptr_u64(workspace.chunk_states),
        doc_u64,
        int(T),
        int(H),
        int(G),
        int(group_size),
        int(nchunks),
        int(grid_cstate),
        keep_tensors=(
            x,
            B_ssm,
            workspace.dt_eff,
            workspace.dA_cumsum,
            workspace.chunk_states,
            doc_id if has_doc_id else None,
        ),
    )

    # Stage 3: Sequential FP32 inter-chunk state passing (in-place -> chunk_in_states + optional final_states)
    r_spass.launch(
        stream_h,
        _ptr_u64(workspace.chunk_states),
        _ptr_u64(workspace.dA_cumsum),
        init_u64,
        final_u64,
        doc_u64,
        int(nchunks),
        int(H),
        int(pn),
        int(Q),
        int(pn_blocks),
        int(T),
        int(grid_spass),
        keep_tensors=(
            workspace.chunk_states,
            workspace.dA_cumsum,
            initial_states,
            final_states_out,
            doc_id if has_doc_id else None,
        ),
    )

    # Stage 4a: Shared-across-group causal Gram CB = C @ B^T (Tensor Core m16n8k16)
    r_cb.launch(
        stream_h,
        _ptr_u64(C_ssm),
        _ptr_u64(B_ssm),
        _ptr_u64(workspace.cb),
        int(T),
        int(G),
        int(nchunks),
        int(grid_cb),
        keep_tensors=(C_ssm, B_ssm, workspace.cb),
    )

    _bump_version(workspace.dt_eff)
    _bump_version(workspace.dA_cumsum)
    _bump_version(workspace.chunk_states)
    _bump_version(workspace.cb)


def mamba2_ssd_step(
    x: Any,
    dt: Any,
    A: Any,
    B_ssm: Any,
    C_ssm: Any,
    state: Any,
    *,
    D: Any = None,
    z: Any = None,
    dt_bias: Any = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
):
    """Run single-token fused Mamba-2 SSD recurrent decode (updates ``state`` IN-PLACE).

    Arguments:
      - ``x``: ``[B, H, P]`` (``bfloat16``) current token input.
      - ``dt``: ``[B, H]`` (``float32`` or ``bfloat16``) current step size.
      - ``A``: ``[H]`` (``float32``) diagonal state transition parameters.
      - ``B_ssm``: ``[B, G, N]`` (``bfloat16``) input projection (``H % G == 0``).
      - ``C_ssm``: ``[B, G, N]`` (``bfloat16``) output projection.
      - ``state``: ``[B, H, P, N]`` (``float32``) recurrent hidden state (mutated IN-PLACE).
      - ``D``: optional ``[H]`` (``float32`` or ``bfloat16``) skip connection.
      - ``z``: optional ``[B, H, P]`` (``bfloat16``) SiLU output gate.
      - ``dt_bias``: optional ``[H]`` (``float32`` or ``bfloat16``) bias added before softplus/clamp.
      - ``dt_softplus``: apply numerically stable ``softplus`` to ``dt``.
      - ``dt_limit``: ``(lo, hi)`` clamping bounds applied when ``dt_limit != (0.0, inf)``.
      - ``out``: optional pre-allocated ``[B, H, P]`` (``bfloat16``) output (0 allocs -> CUDAGraph-safe).
    """
    fn = "mamba2_ssd_step"
    if len(x.shape) != 3:
        raise ValueError(f"{fn}: x must be 3-D [B, H, P], got {tuple(x.shape)}")
    B, H, P = (int(v) for v in x.shape)
    if len(dt.shape) != 2 or tuple(int(v) for v in dt.shape) != (B, H):
        raise ValueError(f"{fn}: dt must have shape {(B, H)}, got {tuple(dt.shape)}")
    if len(A.shape) != 1 or int(A.shape[0]) != H:
        raise ValueError(f"{fn}: A must have shape ({H},), got {tuple(A.shape)}")
    if len(B_ssm.shape) != 3 or len(C_ssm.shape) != 3:
        raise ValueError(
            f"{fn}: B_ssm and C_ssm must be 3-D [B, G, N], got B={tuple(B_ssm.shape)}, C={tuple(C_ssm.shape)}"
        )
    Bb, G, N = (int(v) for v in B_ssm.shape)
    if Bb != B or tuple(int(v) for v in C_ssm.shape) != (B, G, N):
        raise ValueError(
            f"{fn}: B_ssm/C_ssm shape mismatch with x={(B, H, P)}: B={tuple(B_ssm.shape)}, C={tuple(C_ssm.shape)}"
        )
    if len(state.shape) != 4 or tuple(int(v) for v in state.shape) != (B, H, P, N):
        raise ValueError(f"{fn}: state must have shape {(B, H, P, N)}, got {tuple(state.shape)}")
    B, _T, H, G, P, N, _Q, _nc = _validate_ssd_dims(B, 1, H, G, P, N, 64, fn)
    group_size = H // G
    p_chunks = P // 32
    grid_step = B * H * p_chunks
    _validate_grid_x(grid_step, "step", fn)

    io_dt = _check_cuda_tensor("x", x, _IO_DTYPES, fn)
    dt_dt = _check_cuda_tensor("dt", dt, _FP32_OR_BF16, fn)
    _check_cuda_tensor("A", A, ("float32",), fn)
    _check_cuda_tensor("B_ssm", B_ssm, (io_dt,), fn)
    _check_cuda_tensor("C_ssm", C_ssm, (io_dt,), fn)
    _check_cuda_tensor("state", state, ("float32",), fn)
    _check_writable("state", state, fn)

    dt_lo, dt_hi, has_dt_limit = _validate_dt_limit(dt_limit, fn)

    step_inputs: list[tuple[str, Any]] = [
        ("x", x),
        ("dt", dt),
        ("A", A),
        ("B_ssm", B_ssm),
        ("C_ssm", C_ssm),
    ]

    has_dt_bias = dt_bias is not None
    dt_bias_dt = "float32"
    if has_dt_bias:
        if len(dt_bias.shape) != 1 or int(dt_bias.shape[0]) != H:
            raise ValueError(f"{fn}: dt_bias must have shape ({H},), got {tuple(dt_bias.shape)}")
        dt_bias_dt = _check_cuda_tensor("dt_bias", dt_bias, _FP32_OR_BF16, fn)
        step_inputs.append(("dt_bias", dt_bias))

    has_D = D is not None
    d_dt = "float32"
    if has_D:
        if len(D.shape) != 1 or int(D.shape[0]) != H:
            raise ValueError(f"{fn}: D must have shape ({H},), got {tuple(D.shape)}")
        d_dt = _check_cuda_tensor("D", D, _FP32_OR_BF16, fn)
        step_inputs.append(("D", D))

    has_z = z is not None
    if has_z:
        if tuple(int(v) for v in z.shape) != (B, H, P):
            raise ValueError(f"{fn}: z must have shape {(B, H, P)}, got {tuple(z.shape)}")
        _check_cuda_tensor("z", z, (io_dt,), fn)
        step_inputs.append(("z", z))

    if out is not None:
        if tuple(int(v) for v in out.shape) != (B, H, P):
            raise ValueError(f"{fn}: out shape {tuple(out.shape)} != expected {(B, H, P)}")
        _check_cuda_tensor("out", out, (io_dt,), fn)
        _check_writable("out", out, fn)

    dev_items: list[tuple[str, Any]] = [*step_inputs, ("state", state)]
    if out is not None:
        dev_items.append(("out", out))
    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)

    for name, buf in step_inputs:
        if _ranges_overlap(state, buf):
            raise ValueError(f"{fn}: state must not alias or overlap {name} in memory")
    if out is not None:
        if _ranges_overlap(state, out):
            raise ValueError(f"{fn}: state and out must not alias or overlap in memory")
        for name, buf in step_inputs:
            if _ranges_overlap(out, buf):
                if name in ("x", "z") and _is_exact_same_buffer(out, buf):
                    continue
                raise ValueError(f"{fn}: out must not alias or partially overlap {name} in memory")

    alloc_ref = _pick_stream_ref(step_inputs)
    stream_ref = _pick_stream_ref(dev_items)
    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(stream_ref, stream)

    if out is None:
        if _capture.depth:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(alloc_ref, eff_stream) as foreign_ext:
            out = alloc_like(alloc_ref, (B, H, P), dtype=io_dt)
            _record_foreign_stream(out, foreign_ext)
    r_step = _get_step_runner(
        eff_target,
        P,
        N,
        dt_dt,
        has_dt_bias,
        dt_bias_dt,
        bool(dt_softplus),
        has_dt_limit,
        has_D,
        d_dt,
        has_z,
        io_dtype=io_dt,
    )
    stream_h = _stream_handle(eff_stream)
    r_step.launch(
        stream_h,
        _ptr_u64(x),
        _ptr_u64(dt),
        _ptr_u64(A),
        _ptr_u64(B_ssm),
        _ptr_u64(C_ssm),
        _ptr_u64(state),
        _ptr_u64(D) if has_D else 0,
        _ptr_u64(z) if has_z else 0,
        _ptr_u64(dt_bias) if has_dt_bias else 0,
        _ptr_u64(out),
        int(H),
        int(G),
        int(group_size),
        float(dt_lo),
        float(dt_hi),
        int(grid_step),
        keep_tensors=(
            x,
            dt,
            A,
            B_ssm,
            C_ssm,
            state,
            D if has_D else None,
            z if has_z else None,
            dt_bias if has_dt_bias else None,
            out,
        ),
    )
    _bump_version(state)
    _bump_version(out)
    return out


# ---------------------------------------------------------------------------
# 5. Independent Pure-NumPy Float64 Sequential Recurrence Reference Oracle
# ---------------------------------------------------------------------------


def mamba2_ssd_reference_f64(
    x: np.ndarray,
    dt: np.ndarray,
    A: np.ndarray,
    B_ssm: np.ndarray,
    C_ssm: np.ndarray,
    *,
    D: np.ndarray | None = None,
    z: np.ndarray | None = None,
    dt_bias: np.ndarray | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    initial_states: np.ndarray | None = None,
    doc_id: np.ndarray | None = None,
    return_final_states: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Exact unchunked ``float64`` sequential recurrence oracle for Mamba-2 SSD.

    Independently verifies both ``mamba2_ssd_chunk_scan`` (for arbitrary ``T >= 1``) and
    ``mamba2_ssd_step`` (for ``T == 1`` or repeated sequential steps) without using chunking.
    """
    fn = "mamba2_ssd_reference_f64"
    x_arr = np.asarray(x, dtype=np.float64)
    dt_arr = np.asarray(dt, dtype=np.float64)
    A_arr = np.asarray(A, dtype=np.float64)
    B_arr = np.asarray(B_ssm, dtype=np.float64)
    C_arr = np.asarray(C_ssm, dtype=np.float64)

    if x_arr.ndim != 4:
        raise ValueError(f"{fn}: x must be 4-D [B, T, H, P], got {x_arr.shape}")
    B, T, H, P = x_arr.shape
    if dt_arr.shape != (B, T, H):
        raise ValueError(f"{fn}: dt must have shape {(B, T, H)}, got {dt_arr.shape}")
    if A_arr.shape != (H,):
        raise ValueError(f"{fn}: A must have shape {(H,)}, got {A_arr.shape}")
    if B_arr.ndim != 4 or B_arr.shape[:2] != (B, T) or C_arr.shape != B_arr.shape:
        raise ValueError(f"{fn}: B_ssm/C_ssm shape mismatch: B={B_arr.shape}, C={C_arr.shape}")
    G, N = B_arr.shape[2], B_arr.shape[3]
    if B <= 0 or T <= 0 or H <= 0 or G <= 0 or P <= 0 or N <= 0 or (H % G) != 0:
        raise ValueError(
            f"{fn}: invalid dimensions B={B}, T={T}, H={H}, G={G}, P={P}, N={N} (H % G must be 0)"
        )
    doc_arr = _validate_doc_id_np(doc_id, B, T, fn)
    valid = (doc_arr >= 0) if doc_arr is not None else None

    dt_eff = dt_arr.copy()
    if valid is not None:
        dt_eff = np.where(valid[:, :, None], dt_eff, 0.0)
    if dt_bias is not None:
        bias_arr = np.asarray(dt_bias, dtype=np.float64)
        if bias_arr.shape != (H,):
            raise ValueError(f"{fn}: dt_bias must have shape {(H,)}, got {bias_arr.shape}")
        dt_eff = dt_eff + bias_arr[None, None, :]
    if dt_softplus:
        with np.errstate(over="ignore", invalid="ignore"):
            dt_eff = np.maximum(dt_eff, 0.0) + np.log1p(np.exp(-np.abs(dt_eff)))
    lo, hi, has_limit = _validate_dt_limit(dt_limit, fn)
    if has_limit:
        dt_eff = np.where(np.isnan(dt_eff), dt_eff, np.clip(dt_eff, lo, hi))
    if valid is not None:
        dt_eff = np.where(valid[:, :, None], dt_eff, 0.0)

    if initial_states is None:
        state = np.zeros((B, H, P, N), dtype=np.float64)
    else:
        state = np.asarray(initial_states, dtype=np.float64).copy()
        if state.shape != (B, H, P, N):
            raise ValueError(f"{fn}: initial_states must have shape {(B, H, P, N)}, got {state.shape}")
        if valid is not None:
            state = np.where(valid[:, 0, None, None, None], state, 0.0)

    group_size = H // G
    B_exp = np.repeat(B_arr, group_size, axis=2)  # [B, T, H, N]
    C_exp = np.repeat(C_arr, group_size, axis=2)  # [B, T, H, N]

    out = np.empty((B, T, H, P), dtype=np.float64)
    for t in range(T):
        dt_t = dt_eff[:, t, :]  # [B, H]
        if doc_arr is not None and valid is not None:
            v_t = valid[:, t]  # [B]
            carry_t = v_t if t == 0 else (v_t & (doc_arr[:, t] == doc_arr[:, t - 1]))
            state = np.where(carry_t[:, None, None, None], state, 0.0)
            dA_t = np.where(carry_t[:, None], dt_t * A_arr[None, :], 0.0)
            decay = np.exp(dA_t)
            x_t = np.where(v_t[:, None, None], x_arr[:, t, :, :], 0.0)
            B_t = np.where(v_t[:, None, None], B_exp[:, t, :, :], 0.0)
            C_t = np.where(v_t[:, None, None], C_exp[:, t, :, :], 0.0)
            dtx = dt_t[:, :, None] * x_t
            state = decay[:, :, None, None] * state + dtx[:, :, :, None] * B_t[:, :, None, :]
            state = np.where(v_t[:, None, None, None], state, 0.0)
            out[:, t, :, :] = np.where(
                v_t[:, None, None],
                np.einsum("bhpn,bhn->bhp", state, C_t),
                0.0,
            )
        else:
            decay = np.exp(dt_t * A_arr[None, :])  # [B, H]
            dtx = dt_t[:, :, None] * x_arr[:, t, :, :]  # [B, H, P]
            state = decay[:, :, None, None] * state + dtx[:, :, :, None] * B_exp[:, t, :, None, :]
            out[:, t, :, :] = np.einsum("bhpn,bhn->bhp", state, C_exp[:, t, :, :])

    if D is not None:
        D_arr = np.asarray(D, dtype=np.float64)
        if D_arr.shape != (H,):
            raise ValueError(f"{fn}: D must have shape {(H,)}, got {D_arr.shape}")
        if valid is not None:
            x_clean = np.where(valid[:, :, None, None], x_arr, 0.0)
            out = out + np.where(valid[:, :, None, None], x_clean * D_arr[None, None, :, None], 0.0)
        else:
            out = out + x_arr * D_arr[None, None, :, None]

    if z is not None:
        z_arr = np.asarray(z, dtype=np.float64)
        if z_arr.shape != (B, T, H, P):
            raise ValueError(f"{fn}: z must have shape {(B, T, H, P)}, got {z_arr.shape}")
        if valid is not None:
            z_clean = np.where(valid[:, :, None, None], z_arr, 0.0)
        else:
            z_clean = z_arr
        with np.errstate(over="ignore", invalid="ignore"):
            e = np.exp(-np.abs(z_clean))
            inv = 1.0 / (1.0 + e)
            sig = np.where(np.isnan(z_clean), z_clean, np.where(z_clean >= 0.0, inv, e * inv))
            silu_z = np.where(np.isneginf(z_clean), 0.0, z_clean * sig)
        if valid is not None:
            out = np.where(valid[:, :, None, None], out * silu_z, 0.0)
        else:
            out = out * silu_z

    return (out, state) if return_final_states else out
